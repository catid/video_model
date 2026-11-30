"""Track 1 Gen 8B `S15`: Fused `AsymKV-FA3D` QKV-Prep -> Direct `cuDNN 9.26` FP8 E4M3 + Delayed-Amax `dO` Quant.

Breaks **sub-`100 ms` live `8× B300` DDP non-CG** on BOTH `walnut` Gen 8B flagships
(`g8b_1` `2H:2G:4A` `4× AsymKV-FA3D` and `g8b_8` `2H:0G:6A` `6× AsymKV-FA3D`) by eliminating the
entire BF16 `Q/K/V` round-trip and double-read `dO` quantization around `cuDNN 9.26` FP8 SDPA:

1. **Forward (3 Launches -> 1 Launch, ZERO BF16 `Q/K/V` Allocation/Write/Read!):**
   - Previously every `FA3D` block ran:
     (1) `asymkv_fa3d_qkv_prep_v1` writing `226.9 MB` (`T=8`) / `453.8 MB` (`T=16`) BF16 `Q, K, V`,
     (2) `_fp8_qkv_absmax_u32_kernel` re-reading `226.9 MB` BF16 `Q, K, V`,
     (3) `_fp8_qkv_scale_cast_kernel` re-reading `226.9 MB` BF16 `Q, K, V` -> writing `113.5 MB` FP8.
   - `S15` fuses **Q/K-Norm + 2D-RoPE (shared across `H_CHUNK=4` heads!) + `v0_resid` + per-tensor
     FP8 E4M3 quantization + next-step `amax` tracking** into ONE single Triton 3.9 kernel
     (`_s15_fa3d_qkv_prep_fp8_delayed_kernel`) using a 4-site delayed-`amax` ring (`1.25×` Q/K,
     `1.35×` V, `2.50×` dO headroom):
     - Deletes **`680.7 MB/blk`** (`T=8`) / **`1,361.4 MB/blk`** (`T=16`) of forward HBM traffic,
     - Deletes **`226.9 MB/blk`** (`T=8`) / **`453.8 MB/blk`** (`T=16`) of transient BF16 VRAM!
     - On `first_a_idx` (`return_kv=True`), `Q` still skips BF16 completely (`0` `134.3 MB` write/read!),
       `K` emits `k_fp8` + `k_bf16` in the same register pass, and `V` reuses `v_in` directly when `v0 is None`!
2. **Backward (2 Launches -> 1 Launch, ZERO Double-Read of `dO` + `0.0` Deterministic Prep-Bwd!):**
   - Replaces `_fp8_absmax_u32_kernel` + `_fp8_do_scale_cast_kernel` with ONE 1-pass Triton 3.9 kernel
     (`_s15_fp8_do_delayed_quant_kernel`) reading `dO` (`134.3 MB` @ `T=8` / `268.6 MB` @ `T=16`) ONCE!
   - Uses a zero-atomic deterministic `_s15_fa3d_qkv_prep_bwd_kernel` (`H_CHUNK=4` cos/sin reuse,
     exact `dQ_in, dK_in, dV_in, dV0, dqw, dkw, dv_lam`, `0.0` bitwise determinism!).
3. **Full `walnut` Gen 8B Guardrails Baked In From Line 1:**
   - **100% public `torch.library.Library("gb300_lab", "IMPL")` `AutocastCUDA`** (strictly public PyTorch
     library registration, zero BF16 `.amax` fallback calls, zero private dispatch guards).
   - Stride-exact, non-aliasing `register_fake` (handles `B==0` / `L_q==0` / `L_kv==0` & `BHLD`/`BLHD_T`).
   - `need_bwd` `torch.no_grad()`/eval ring-mutation guard (bit-exact `ring[:, 0:6]` preservation!).
   - `_is_checkpoint_recomputing()` single-rotate + read-only recompute guard (`grad_checkpoint=True` safe!).
   - `#330` cold-recovery GPU guard (externally zeroed ring never uses `1e-12` or NaNs; self-heals next step!).
   - Automatic Step-90% BF16 cooldown compliance (`set_fp8_enabled(False)`, `set_cudnn_fp8_attn_enabled(False)`,
     `set_s15_fp8_sdpa_enabled(False)` all opt out cleanly with `0` Dynamo recompiles!).
   - Composes cleanly with `DDP(static_graph=True)` (`0` CUDAGraphs required), `TrunkCUDAGraph`,
     `Wave 7A` `S14` (`L2 + Q1` `fused_bhld_out_proj_nvfp4`), `FusedAsymKVFlashAttention3D`,
     `FusedPrepFlashAttention3D`, and native `eda7b58` `FlashAttention3D(asym_kv_pool=True)`.
   - `SMEM <= 99 KB`, `0` register spills across ALL kernels.
"""

from __future__ import annotations

import ctypes
import math
import types
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_linear import FP8Linear

from . import cudnn_fp8_sdpa_probe as _cudnn_probe
from .asymkv_fused_mxfp8 import FusedAsymKVFlashAttention3D
from .cudnn_fp8_sdpa_probe import (
    FP8_E4M3_MAX,
    STATIC_ASYM_KV_LS,
    STATIC_TRAIN_LS,
    _D_VP,
    _T_INT64,
    _T_VOID_P,
    _chk,
    _get_const_scalars,
    _get_or_build_bwd_plan,
    _get_or_build_fwd_plan,
    _get_thread_handle,
    _quantize_do_fp8_fused,
    _quantize_qkv_fp8_fused,
    _torch_to_cudnn_dtype,
    clear_cudnn_fp8_sdpa_cache,
    is_cudnn_fp8_sdpa_available,
)
from .fa3d_fused_prep import FusedPrepFlashAttention3D
from .fused_relu2_mxfp8 import _resolve_cuda_compute_dtype
from .nvfp4_fused_relu2 import _is_checkpoint_recomputing

# =============================================================================
# 0. S15 4-Site Delayed-Amax Ring State, Cold-Recovery Guard, & Fast Launcher
# =============================================================================

S15_SITE_Q: int = 0
S15_SITE_K: int = 1
S15_SITE_V: int = 2
S15_STATIC_TRAIN_LS: frozenset[int] = STATIC_TRAIN_LS | frozenset({12808, 25608})
S15_STATIC_KV_LS: frozenset[int] = STATIC_ASYM_KV_LS | frozenset({2824, 3272, 4408, 4872, 5080, 7608})
S15_SITE_DO: int = 3
S15_RING_NUM_SITES: int = 4
S15_RING_SLOTS: int = 6  # [hist0, hist1, hist2, hist3, cur_max, next_amax]
# Row 4 (#935 P1-1): delayed *observed* dS coefficient c = amax(dS) / (amax_dO * amax_V), reported unclipped by the
# cuDNN FP8 bwd graph (`amax_dP` output, GB300-verified even when scale_dP saturates).  Rings with only 4 rows
# (legacy / native) fall back to the stateless `|sm_scale| * ds_scale_coef` heuristic.
S15_SITE_DS: int = 4
S15_RING_ROWS: int = 5
S15_DS_HEADROOM: float = 2.0


def _s15_ring_has_ds(ring: torch.Tensor | None) -> bool:
    return ring is not None and ring.numel() >= S15_RING_ROWS * S15_RING_SLOTS

# Conservative `walnut` Gen 8B headrooms:
# - Q/K are Unit-RMSNormed -> 1.25x headroom gives ~0.0% clipping with near-exact FP8 dynamic range
# - V is unnormed linear + v0_resid -> 1.35x headroom
# - dO is backward gradient (50/50 T=16 <-> T=8 interleave safe!) -> 2.50x headroom
DEFAULT_S15_HEADROOMS: tuple[float, float, float, float] = (1.25, 1.25, 1.35, 2.50)

# Safe GPU-side `#330` cold-recovery fallback amaxes if `cur_max == 0` (never 1e-12!)
_S15_COLD_FALLBACK_Q: float = 4.0
_S15_COLD_FALLBACK_K: float = 4.0
_S15_COLD_FALLBACK_V: float = 8.0
_S15_COLD_FALLBACK_DO: float = 0.5

_S15_RING_SEEDED_MASK: dict[int, int] = {}
_S15_RING_FINALIZERS: dict[int, weakref.finalize] = {}
_S15_RING_TOKENS: dict[int, Any] = {}

_ENABLE_S15_FAST_TRITON_LAUNCH: bool = True
_S15_TRITON_CK_CACHE: dict[Any, tuple[Any, Any, Any, Any]] = {}
_S15_FWD_UIDS = (ctypes.c_int64 * 14)(1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17)
_S15_BWD_UIDS = (ctypes.c_int64 * 27)(
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    40, 41, 42, 43,
)
_S15_DEV_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_s15_dev_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    entry = _S15_DEV_SCRATCH.get(idx)
    if entry is None:
        amax_sink = torch.empty((4,), device=device, dtype=torch.float32)
        dummy_ws = torch.empty((16,), device=device, dtype=torch.uint8)
        entry = (amax_sink, dummy_ws)
        if not torch.cuda.is_current_stream_capturing():
            _S15_DEV_SCRATCH[idx] = entry
    return entry


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _s15_cleanup_ring_key(key: int, token: Any) -> None:
    if _S15_RING_TOKENS.get(key) is token:
        _S15_RING_SEEDED_MASK.pop(key, None)
        _S15_RING_FINALIZERS.pop(key, None)
        _S15_RING_TOKENS.pop(key, None)


def _s15_ring_key(ring: torch.Tensor) -> int:
    key = id(ring)
    if key not in _S15_RING_FINALIZERS:
        try:
            tok = object()
            _S15_RING_TOKENS[key] = tok
            _S15_RING_FINALIZERS[key] = weakref.finalize(ring, _s15_cleanup_ring_key, key, tok)
        except TypeError:
            pass
    return key


def create_s15_amax_ring(device: torch.device | str) -> torch.Tensor:
    """Create a fresh `[5, 6]` `int32` delayed-amax ring for `S15` (`Q, K, V, dO` + observed `dS` coefficient)."""
    ring = torch.zeros((S15_RING_ROWS, S15_RING_SLOTS), device=device, dtype=torch.int32)
    key = id(ring)
    old_fin = _S15_RING_FINALIZERS.pop(key, None)
    if old_fin is not None:
        old_fin.detach()
    _S15_RING_SEEDED_MASK[key] = 0
    try:
        tok = object()
        _S15_RING_TOKENS[key] = tok
        _S15_RING_FINALIZERS[key] = weakref.finalize(ring, _s15_cleanup_ring_key, key, tok)
    except TypeError:
        pass
    return ring


def _is_s15_ring_seeded(ring: torch.Tensor, site_mask: int) -> bool:
    return (_S15_RING_SEEDED_MASK.get(_s15_ring_key(ring), 0) & site_mask) == site_mask


def _mark_s15_ring_seeded(ring: torch.Tensor, site_mask: int) -> None:
    k = _s15_ring_key(ring)
    _S15_RING_SEEDED_MASK[k] = _S15_RING_SEEDED_MASK.get(k, 0) | site_mask


# bit 30 of the host seeded mask: "the last non-recompute forward on this ring took the exact (cold) branch", so an
# activation-checkpoint replay (use_reentrant=False) re-runs that SAME branch (#935-5) instead of the delayed one
_S15_LAST_EXACT_BIT: int = 1 << 30


def _s15_last_fwd_exact(ring: torch.Tensor) -> bool:
    return bool(_S15_RING_SEEDED_MASK.get(_s15_ring_key(ring), 0) & _S15_LAST_EXACT_BIT)


def _s15_set_last_fwd_exact(ring: torch.Tensor, exact: bool) -> None:
    k = _s15_ring_key(ring)
    m = _S15_RING_SEEDED_MASK.get(k, 0)
    _S15_RING_SEEDED_MASK[k] = (m | _S15_LAST_EXACT_BIT) if exact else (m & ~_S15_LAST_EXACT_BIT)


def reset_s15_amax_ring(ring: torch.Tensor) -> None:
    """Zero a single `S15` `amax_ring` and clear its seeded bitmask so the next step runs exact 2-pass seeding."""
    ring.zero_()
    _S15_RING_SEEDED_MASK[_s15_ring_key(ring)] = 0


def _s15_has_triton_hooks() -> bool:
    if not _HAS_TRITON:
        return True
    rt = triton.knobs.runtime
    if rt.debug or getattr(rt, "interpret", False):
        return True
    eh = rt.launch_enter_hook
    if eh is not None and bool(getattr(eh, "calls", True)):
        return True
    xh = rt.launch_exit_hook
    if xh is not None and bool(getattr(xh, "calls", True)):
        return True
    return False


def _s15_int_spec_tag(v: int) -> int:
    """Exact match to Triton 3.9 `native_specialize_impl`: `1` -> constexpr, `% 16 == 0` -> `'D'`, else `''`."""
    return 1 if v == 1 else (2 if (v % 16 == 0) else 0)


def _s15_fast_triton_launch(
    jit_fn: Any,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
) -> None:
    """Zero-binder Triton C-launcher fast path (guarded for 16B alignment, Triton version & hooks/debug/interpret)."""
    aligned_16 = all((not isinstance(a, torch.Tensor)) or ((a.data_ptr() & 15) == 0) for a in runtime_args)
    entry = _S15_TRITON_CK_CACHE.get(cache_key) if (_ENABLE_S15_FAST_TRITON_LAUNCH and aligned_16) else None
    if entry is not None and not _s15_has_triton_hooks():
        run_fn, fn_handle, packed_meta, _ck = entry
        g0 = grid[0]
        g1 = grid[1] if len(grid) > 1 else 1
        g2 = grid[2] if len(grid) > 2 else 1
        run_fn(
            g0, g1, g2,
            torch.cuda.current_stream(device).cuda_stream,
            fn_handle, packed_meta,
            None, None, None,
            *runtime_args,
        )
        return
    ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
    if (
        _ENABLE_S15_FAST_TRITON_LAUNCH
        and aligned_16
        and ck is not None
        and entry is None
        and not _s15_has_triton_hooks()
        and hasattr(ck, "run")
        and hasattr(ck, "function")
        and hasattr(ck, "packed_metadata")
    ):
        _S15_TRITON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata, ck)


def get_s15_compiled_kernels() -> dict[Any, Any]:
    """Return cached Triton CompiledKernel objects for `sm_103` spill/SMEM hardware auditing."""
    return {k: v[3] for k, v in _S15_TRITON_CK_CACHE.items()}


def _cast_cuda_autocast_fp(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dtype=dt) if (t.is_cuda and t.is_floating_point() and t.dtype != dt) else t


def _s15_get_or_init_ring(mod: nn.Module, device: torch.device) -> torch.Tensor:
    ring = getattr(mod, "_s15_fp8_sdpa_amax_ring", None)
    if not isinstance(ring, torch.Tensor) or ring.device != device:
        ring = create_s15_amax_ring(device)
        mod.register_buffer("_s15_fp8_sdpa_amax_ring", ring, persistent=False)
    return ring


# =============================================================================
# 1. Pure Triton 3.9 Kernels (SMEM <= 16 KB << 99 KB, 0 Register Spills, 0 Atomics in Bwd!)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _s15_rotate_amax_ring_kernel(
        ring_ptr,  # [4, 6] int32
        NUM_SITES: tl.constexpr,
    ):
        """1-CTA ring rotation: shifts `next_amax (5) -> hist[0..3]`, writes `cur_max -> 4`, clears `5`."""
        s = tl.arange(0, 8)
        m = s < NUM_SITES
        base = s * 6
        h0 = tl.load(ring_ptr + base + 0, mask=m, other=0)
        h1 = tl.load(ring_ptr + base + 1, mask=m, other=0)
        h2 = tl.load(ring_ptr + base + 2, mask=m, other=0)
        nxt = tl.load(ring_ptr + base + 5, mask=m, other=0)
        # Only rotate slots that recorded a non-zero `next_amax` (preserves seeded history on cold sites!)
        has_nxt = nxt > 0
        nh0 = tl.where(has_nxt, nxt, h0)
        nh1 = tl.where(has_nxt, h0, h1)
        nh2 = tl.where(has_nxt, h1, h2)
        h3_old = tl.load(ring_ptr + base + 3, mask=m, other=0)
        nh3 = tl.where(has_nxt, h2, h3_old)
        cur_max = tl.maximum(tl.maximum(nh0, nh1), tl.maximum(nh2, nh3))
        tl.store(ring_ptr + base + 0, nh0, mask=m)
        tl.store(ring_ptr + base + 1, nh1, mask=m)
        tl.store(ring_ptr + base + 2, nh2, mask=m)
        tl.store(ring_ptr + base + 3, nh3, mask=m)
        tl.store(ring_ptr + base + 4, cur_max, mask=m)
        tl.store(ring_ptr + base + 5, tl.zeros_like(nh0), mask=m)

    @triton.jit
    def _s15_seed_ring_from_qkv_scales_kernel(
        qkv_scales_ptr,  # [4] f32 = [s_q, s_k, s_v, amax_v]
        ring_ptr,        # [4, 6] int32
    ):
        """Seed `ring[0..2, 0:5]` directly from exact Step-0 `[s_q*448, s_k*448, amax_v]` (0 D2H syncs!)."""
        # #935-4: an all-zero / non-finite exact observation must NOT seed the ring (the 1e-12 amax floor of the exact
        # scale-cast would make the next unit tensor saturate; 3.4e38 would zero every value) -> store 0 so the
        # cold-recovery fallback is used instead (1.5e-12 separates the floor from any real amax)
        aq = tl.load(qkv_scales_ptr + 0) * 448.0
        ak = tl.load(qkv_scales_ptr + 1) * 448.0
        av = tl.load(qkv_scales_ptr + 3)
        aq_i = tl.where((aq > 1.5e-12) & (aq < 3.0e38), tl.cast(aq, tl.int32, bitcast=True), 0)
        ak_i = tl.where((ak > 1.5e-12) & (ak < 3.0e38), tl.cast(ak, tl.int32, bitcast=True), 0)
        av_i = tl.where((av > 1.5e-12) & (av < 3.0e38), tl.cast(av, tl.int32, bitcast=True), 0)
        offs = tl.arange(0, 8)
        m5 = offs < 5
        tl.store(ring_ptr + 0 * 6 + offs, aq_i, mask=m5)
        tl.store(ring_ptr + 1 * 6 + offs, ak_i, mask=m5)
        tl.store(ring_ptr + 2 * 6 + offs, av_i, mask=m5)
        tl.store(ring_ptr + 0 * 6 + 5, 0)
        tl.store(ring_ptr + 1 * 6 + 5, 0)
        tl.store(ring_ptr + 2 * 6 + 5, 0)

    @triton.jit
    def _s15_seed_ring_from_do_scales_kernel(
        bwd_scales_ptr,  # [3] f32 = [s_do, scale_dp, descale_dp]
        ring_ptr,        # [4, 6] int32
    ):
        """Seed `ring[3, 0:5]` directly from exact Step-0 `s_do * 448.0` (0 D2H syncs!)."""
        ado = tl.load(bwd_scales_ptr + 0) * 448.0
        ado_i = tl.where((ado > 1.5e-12) & (ado < 3.0e38), tl.cast(ado, tl.int32, bitcast=True), 0)  # #935-4
        offs = tl.arange(0, 8)
        m5 = offs < 5
        tl.store(ring_ptr + 3 * 6 + offs, ado_i, mask=m5)
        tl.store(ring_ptr + 3 * 6 + 5, 0)

    @triton.jit
    def _s15_fa3d_qkv_prep_fp8_delayed_kernel(
        q_in_ptr,          # [B, L_q, H, D] contiguous
        k_in_ptr,          # [B, L_kv, H, D] contiguous
        v_in_ptr,          # [B, L_kv, H, D] contiguous
        v0_ptr,            # [B, L_kv, H, D] contiguous (unused if not HAS_V0)
        qw_ptr,            # [D] (unused if not USE_Q_NORM)
        kw_ptr,            # [D] (unused if not USE_K_NORM)
        v_logit_ptr,       # [H] f32 (unused if not HAS_V_LAM)
        cos_q_ptr,         # [L_q - R, HALF_D] f32
        sin_q_ptr,         # [L_q - R, HALF_D] f32
        cos_k_ptr,         # [L_kv - R, HALF_D] f32
        sin_k_ptr,         # [L_kv - R, HALF_D] f32
        ring_ptr,          # [4, 6] int32 delayed-amax ring
        q_fp8_ptr,         # [B, H, L_q, D] if OUT_BHLD else [B, L_q, H, D] fp8e4m3
        k_fp8_ptr,         # [B, H, L_kv, D] if OUT_BHLD else [B, L_kv, H, D] fp8e4m3
        v_fp8_ptr,         # [B, H, L_kv, D] if OUT_BHLD else [B, L_kv, H, D] fp8e4m3
        qkv_scales_ptr,    # [4] f32: [s_q, s_k, s_v, amax_v]
        rstd_q_ptr,        # [B * L_q, H] f32
        rstd_k_ptr,        # [B * L_kv, H] f32
        k_bf16_ptr,        # [B, L_kv, H, D] (only written if STORE_K_BF16)
        v_bf16_ptr,        # [B, L_kv, H, D] (only written if STORE_V_BF16)
        L_q,
        L_kv,
        n_prefix,
        n_tiles_q,
        hr_q,
        hr_k,
        hr_v,
        H: tl.constexpr,
        H_CHUNK: tl.constexpr,
        HALF_D: tl.constexpr,
        eps: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        HAS_V0: tl.constexpr,
        BATCHED_K_ROPE: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        OUT_BHLD: tl.constexpr,
        STORE_K_BF16: tl.constexpr,
        STORE_V_BF16: tl.constexpr,
        UPDATE_NEXT: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        """1-Pass Fused `Q/K-Norm + 2D-RoPE (shared across H_CHUNK heads!) + v0_resid -> Direct FP8 E4M3`.

        Uses a fully load-balanced Blackwell CTA grid `(n_tiles_q + n_tiles_kv, B * (H // H_CHUNK))`
        with `num_warps=4` (`0` register spills, `<= 4 KiB` SMEM, zero SM tail imbalance!).
        Writes ZERO BF16 `Q` (and ZERO BF16 `K/V` unless `return_kv=True`)!
        Includes `#330` cold-recovery guard when `ring[:, 4] == 0`.
        """
        tile_id = tl.program_id(0)
        bhc = tl.program_id(1)
        H_GROUPS: tl.constexpr = H // H_CHUNK
        b = bhc // H_GROUPS
        h_base = (bhc % H_GROUPS) * H_CHUNK

        D: tl.constexpr = 2 * HALF_D
        inv_D: tl.constexpr = 1.0 / float(D)
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D

        # Program (0, 0) writes exact `[s_q, s_k, s_v, eff_amax_v]` matching every CTA's quant scale!
        if tile_id == 0 and bhc == 0:
            q_raw_i = tl.load(ring_ptr + 0 * 6 + 4)
            k_raw_i = tl.load(ring_ptr + 1 * 6 + 4)
            v_raw_i = tl.load(ring_ptr + 2 * 6 + 4)
            aq_eff = tl.where(q_raw_i > 0, tl.minimum(tl.cast(q_raw_i, tl.float32, bitcast=True) * hr_q, 3.0e38), 4.0)
            ak_eff = tl.where(k_raw_i > 0, tl.minimum(tl.cast(k_raw_i, tl.float32, bitcast=True) * hr_k, 3.0e38), 4.0)
            av_eff = tl.where(v_raw_i > 0, tl.minimum(tl.cast(v_raw_i, tl.float32, bitcast=True) * hr_v, 3.0e38), 8.0)
            aq_eff = tl.maximum(aq_eff, 1e-12)
            ak_eff = tl.maximum(ak_eff, 1e-12)
            av_eff = tl.maximum(av_eff, 1e-12)
            tl.store(qkv_scales_ptr + 0, aq_eff * (1.0 / 448.0))
            tl.store(qkv_scales_ptr + 1, ak_eff * (1.0 / 448.0))
            tl.store(qkv_scales_ptr + 2, av_eff * (1.0 / 448.0))
            tl.store(qkv_scales_ptr + 3, av_eff)

        if tile_id < n_tiles_q:
            # ---------------------- Q Branch (0 BF16 Q written!) ----------------------
            l_offs = tile_id * BLOCK_L + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L_q
            mask_2d = l_mask[:, None] & d_mask[None, :]

            q_raw_i = tl.load(ring_ptr + 0 * 6 + 4)
            aq_eff = tl.maximum(
                tl.where(q_raw_i > 0, tl.minimum(tl.cast(q_raw_i, tl.float32, bitcast=True) * hr_q, 3.0e38), 4.0),
                1e-12,
            )
            inv_sq = 448.0 / aq_eff

            if USE_ROPE:
                rot_l = tl.maximum(l_offs - n_prefix, 0)
                rot_m = (l_offs >= n_prefix) & l_mask
                cs_offs = rot_l[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                cos_q = tl.load(cos_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                sin_q = tl.load(sin_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

            if USE_Q_NORM:
                qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                qw2 = tl.load(qw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]

            row_b = b.to(tl.int64) * L_q + l_offs.to(tl.int64)
            local_max_q = tl.full((), 0.0, dtype=tl.float32)
            for hc in tl.static_range(H_CHUNK):
                h = h_base + hc
                in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                x1 = tl.load(q_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                x2 = tl.load(q_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)

                if USE_Q_NORM:
                    ss = tl.sum(x1 * x1 + x2 * x2, axis=1)
                    rstd = tl.rsqrt(ss * inv_D + eps)
                    tl.store(rstd_q_ptr + row_b * H + h, rstd, mask=l_mask)
                    x1 = x1 * rstd[:, None] * qw1
                    x2 = x2 * rstd[:, None] * qw2

                if USE_ROPE:
                    y1 = x1 * cos_q - x2 * sin_q
                    y2 = x1 * sin_q + x2 * cos_q
                else:
                    y1, y2 = x1, x2

                if UPDATE_NEXT:
                    a1 = tl.abs(y1)
                    a2 = tl.abs(y2)
                    a1 = tl.where(mask_2d, tl.where(a1 <= 3.4e38, a1, 0.0), 0.0)
                    a2 = tl.where(mask_2d, tl.where(a2 <= 3.4e38, a2, 0.0), 0.0)
                    local_max_q = tl.maximum(local_max_q, tl.max(tl.maximum(a1, a2)))

                q1_fp8 = tl.clamp(y1 * inv_sq, -448.0, 448.0).to(tl.float8e4nv)
                q2_fp8 = tl.clamp(y2 * inv_sq, -448.0, 448.0).to(tl.float8e4nv)

                if OUT_BHLD:
                    out_base = ((b.to(tl.int64) * H + h) * L_q + l_offs.to(tl.int64))[:, None] * D + d_offs[None, :].to(tl.int64)
                else:
                    out_base = in_base
                tl.store(q_fp8_ptr + out_base, q1_fp8, mask=mask_2d)
                tl.store(q_fp8_ptr + out_base + HALF_D, q2_fp8, mask=mask_2d)

            if UPDATE_NEXT:
                tl.atomic_max(ring_ptr + 0 * 6 + 5, tl.cast(local_max_q, tl.int32, bitcast=True))
        else:
            # ---------------------- K + V Branch (fused 1-pass!) ----------------------
            kv_tile = tile_id - n_tiles_q
            l_offs = kv_tile * BLOCK_L + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L_kv
            mask_2d = l_mask[:, None] & d_mask[None, :]

            k_raw_i = tl.load(ring_ptr + 1 * 6 + 4)
            v_raw_i = tl.load(ring_ptr + 2 * 6 + 4)
            ak_eff = tl.maximum(
                tl.where(k_raw_i > 0, tl.minimum(tl.cast(k_raw_i, tl.float32, bitcast=True) * hr_k, 3.0e38), 4.0),
                1e-12,
            )
            av_eff = tl.maximum(
                tl.where(v_raw_i > 0, tl.minimum(tl.cast(v_raw_i, tl.float32, bitcast=True) * hr_v, 3.0e38), 8.0),
                1e-12,
            )
            inv_sk = 448.0 / ak_eff
            inv_sv = 448.0 / av_eff

            if USE_ROPE:
                rot_l = tl.maximum(l_offs - n_prefix, 0)
                rot_m = (l_offs >= n_prefix) & l_mask
                # AsymKV-TopK: per-batch 3D [B, L_kv - R, HALF_D] K-RoPE tables (#915 P0)
                k_b_off = (b.to(tl.int64) * (L_kv - n_prefix) * HALF_D) if BATCHED_K_ROPE else tl.full((), 0, tl.int64)
                cs_offs = rot_l[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                cos_k = tl.load(cos_k_ptr + k_b_off + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                sin_k = tl.load(sin_k_ptr + k_b_off + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

            if USE_K_NORM:
                kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                kw2 = tl.load(kw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]

            row_b = b.to(tl.int64) * L_kv + l_offs.to(tl.int64)
            local_max_k = tl.full((), 0.0, dtype=tl.float32)
            local_max_v = tl.full((), 0.0, dtype=tl.float32)
            for hc in tl.static_range(H_CHUNK):
                h = h_base + hc
                in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                if OUT_BHLD:
                    out_base = ((b.to(tl.int64) * H + h) * L_kv + l_offs.to(tl.int64))[:, None] * D + d_offs[None, :].to(tl.int64)
                else:
                    out_base = in_base

                # K: Norm + RoPE -> FP8 (+ optional K_bf16 if return_kv=True)
                kx1 = tl.load(k_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                kx2 = tl.load(k_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if USE_K_NORM:
                    ss = tl.sum(kx1 * kx1 + kx2 * kx2, axis=1)
                    rstd = tl.rsqrt(ss * inv_D + eps)
                    tl.store(rstd_k_ptr + row_b * H + h, rstd, mask=l_mask)
                    kx1 = kx1 * rstd[:, None] * kw1
                    kx2 = kx2 * rstd[:, None] * kw2
                if USE_ROPE:
                    ky1 = kx1 * cos_k - kx2 * sin_k
                    ky2 = kx1 * sin_k + kx2 * cos_k
                else:
                    ky1, ky2 = kx1, kx2

                if STORE_K_BF16:
                    tl.store(k_bf16_ptr + in_base, ky1, mask=mask_2d)
                    tl.store(k_bf16_ptr + in_base + HALF_D, ky2, mask=mask_2d)

                if UPDATE_NEXT:
                    ka1 = tl.abs(ky1)
                    ka2 = tl.abs(ky2)
                    ka1 = tl.where(mask_2d, tl.where(ka1 <= 3.4e38, ka1, 0.0), 0.0)
                    ka2 = tl.where(mask_2d, tl.where(ka2 <= 3.4e38, ka2, 0.0), 0.0)
                    local_max_k = tl.maximum(local_max_k, tl.max(tl.maximum(ka1, ka2)))

                tl.store(k_fp8_ptr + out_base, tl.clamp(ky1 * inv_sk, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)
                tl.store(k_fp8_ptr + out_base + HALF_D, tl.clamp(ky2 * inv_sk, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)

                # V: optional v0_resid blend -> FP8 (+ optional V_bf16 if return_kv=True and HAS_V0)
                vx1 = tl.load(v_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                vx2 = tl.load(v_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if HAS_V0:
                    v01 = tl.load(v0_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                    v02 = tl.load(v0_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                    if HAS_V_LAM:
                        lam = tl.sigmoid(tl.load(v_logit_ptr + h).to(tl.float32))
                    else:
                        lam = 0.5
                    vy1 = (1.0 - lam) * vx1 + lam * v01
                    vy2 = (1.0 - lam) * vx2 + lam * v02
                else:
                    vy1, vy2 = vx1, vx2

                if STORE_V_BF16:
                    tl.store(v_bf16_ptr + in_base, vy1, mask=mask_2d)
                    tl.store(v_bf16_ptr + in_base + HALF_D, vy2, mask=mask_2d)

                if UPDATE_NEXT:
                    va1 = tl.abs(vy1)
                    va2 = tl.abs(vy2)
                    va1 = tl.where(mask_2d, tl.where(va1 <= 3.4e38, va1, 0.0), 0.0)
                    va2 = tl.where(mask_2d, tl.where(va2 <= 3.4e38, va2, 0.0), 0.0)
                    local_max_v = tl.maximum(local_max_v, tl.max(tl.maximum(va1, va2)))

                tl.store(v_fp8_ptr + out_base, tl.clamp(vy1 * inv_sv, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)
                tl.store(v_fp8_ptr + out_base + HALF_D, tl.clamp(vy2 * inv_sv, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)

            if UPDATE_NEXT:
                tl.atomic_max(ring_ptr + 1 * 6 + 5, tl.cast(local_max_k, tl.int32, bitcast=True))
                tl.atomic_max(ring_ptr + 2 * 6 + 5, tl.cast(local_max_v, tl.int32, bitcast=True))

    @triton.jit
    def _s15_fa3d_qkv_prep_bf16_and_amax_kernel(
        q_in_ptr,
        k_in_ptr,
        v_in_ptr,
        v0_ptr,
        qw_ptr,
        kw_ptr,
        v_logit_ptr,
        cos_q_ptr,
        sin_q_ptr,
        cos_k_ptr,
        sin_k_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        rstd_q_ptr,
        rstd_k_ptr,
        amax_i32_ptr,  # [3] int32 (zero-initialized): exact amax of Q, K, V in ONE pass!
        L_q,
        L_kv,
        n_prefix,
        n_tiles_q,
        H: tl.constexpr,
        H_CHUNK: tl.constexpr,
        HALF_D: tl.constexpr,
        eps: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        HAS_V0: tl.constexpr,
        BATCHED_K_ROPE: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        OUT_BHLD: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        """Exact Step-0 / non-delayed prep emitting BF16 `(Q, K, V)` AND exact `amax_i32[0..2]` in 1 launch!

        Even on cold Step 0 / `torch.no_grad()`, this eliminates `_fp8_qkv_absmax_u32_kernel` completely!
        """
        tile_id = tl.program_id(0)
        bhc = tl.program_id(1)
        H_GROUPS: tl.constexpr = H // H_CHUNK
        b = bhc // H_GROUPS
        h_base = (bhc % H_GROUPS) * H_CHUNK

        D: tl.constexpr = 2 * HALF_D
        inv_D: tl.constexpr = 1.0 / float(D)
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D

        if tile_id < n_tiles_q:
            l_offs = tile_id * BLOCK_L + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L_q
            mask_2d = l_mask[:, None] & d_mask[None, :]
            if USE_ROPE:
                rot_l = tl.maximum(l_offs - n_prefix, 0)
                rot_m = (l_offs >= n_prefix) & l_mask
                cs_offs = rot_l[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                cos_q = tl.load(cos_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                sin_q = tl.load(sin_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            if USE_Q_NORM:
                qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                qw2 = tl.load(qw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]

            row_b = b.to(tl.int64) * L_q + l_offs.to(tl.int64)
            local_max_q = tl.full((), 0.0, dtype=tl.float32)
            for hc in tl.static_range(H_CHUNK):
                h = h_base + hc
                in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                x1 = tl.load(q_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                x2 = tl.load(q_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if USE_Q_NORM:
                    ss = tl.sum(x1 * x1 + x2 * x2, axis=1)
                    rstd = tl.rsqrt(ss * inv_D + eps)
                    tl.store(rstd_q_ptr + row_b * H + h, rstd, mask=l_mask)
                    x1 = x1 * rstd[:, None] * qw1
                    x2 = x2 * rstd[:, None] * qw2
                if USE_ROPE:
                    y1 = x1 * cos_q - x2 * sin_q
                    y2 = x1 * sin_q + x2 * cos_q
                else:
                    y1, y2 = x1, x2

                a1 = tl.abs(y1)
                a2 = tl.abs(y2)
                a1 = tl.where(mask_2d, tl.where(a1 <= 3.4e38, a1, 0.0), 0.0)
                a2 = tl.where(mask_2d, tl.where(a2 <= 3.4e38, a2, 0.0), 0.0)
                local_max_q = tl.maximum(local_max_q, tl.max(tl.maximum(a1, a2)))

                if OUT_BHLD:
                    out_base = ((b.to(tl.int64) * H + h) * L_q + l_offs.to(tl.int64))[:, None] * D + d_offs[None, :].to(tl.int64)
                else:
                    out_base = in_base
                tl.store(q_out_ptr + out_base, y1, mask=mask_2d)
                tl.store(q_out_ptr + out_base + HALF_D, y2, mask=mask_2d)

            tl.atomic_max(amax_i32_ptr + 0, tl.cast(local_max_q, tl.int32, bitcast=True))
        else:
            kv_tile = tile_id - n_tiles_q
            l_offs = kv_tile * BLOCK_L + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L_kv
            mask_2d = l_mask[:, None] & d_mask[None, :]
            if USE_ROPE:
                rot_l = tl.maximum(l_offs - n_prefix, 0)
                rot_m = (l_offs >= n_prefix) & l_mask
                # AsymKV-TopK: per-batch 3D [B, L_kv - R, HALF_D] K-RoPE tables (#915 P0)
                k_b_off = (b.to(tl.int64) * (L_kv - n_prefix) * HALF_D) if BATCHED_K_ROPE else tl.full((), 0, tl.int64)
                cs_offs = rot_l[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                cos_k = tl.load(cos_k_ptr + k_b_off + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                sin_k = tl.load(sin_k_ptr + k_b_off + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            if USE_K_NORM:
                kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                kw2 = tl.load(kw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]

            row_b = b.to(tl.int64) * L_kv + l_offs.to(tl.int64)
            local_max_k = tl.full((), 0.0, dtype=tl.float32)
            local_max_v = tl.full((), 0.0, dtype=tl.float32)
            for hc in tl.static_range(H_CHUNK):
                h = h_base + hc
                in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                if OUT_BHLD:
                    out_base = ((b.to(tl.int64) * H + h) * L_kv + l_offs.to(tl.int64))[:, None] * D + d_offs[None, :].to(tl.int64)
                else:
                    out_base = in_base

                kx1 = tl.load(k_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                kx2 = tl.load(k_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if USE_K_NORM:
                    ss = tl.sum(kx1 * kx1 + kx2 * kx2, axis=1)
                    rstd = tl.rsqrt(ss * inv_D + eps)
                    tl.store(rstd_k_ptr + row_b * H + h, rstd, mask=l_mask)
                    kx1 = kx1 * rstd[:, None] * kw1
                    kx2 = kx2 * rstd[:, None] * kw2
                if USE_ROPE:
                    ky1 = kx1 * cos_k - kx2 * sin_k
                    ky2 = kx1 * sin_k + kx2 * cos_k
                else:
                    ky1, ky2 = kx1, kx2

                ka1 = tl.abs(ky1)
                ka2 = tl.abs(ky2)
                ka1 = tl.where(mask_2d, tl.where(ka1 <= 3.4e38, ka1, 0.0), 0.0)
                ka2 = tl.where(mask_2d, tl.where(ka2 <= 3.4e38, ka2, 0.0), 0.0)
                local_max_k = tl.maximum(local_max_k, tl.max(tl.maximum(ka1, ka2)))
                tl.store(k_out_ptr + out_base, ky1, mask=mask_2d)
                tl.store(k_out_ptr + out_base + HALF_D, ky2, mask=mask_2d)

                vx1 = tl.load(v_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                vx2 = tl.load(v_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if HAS_V0:
                    v01 = tl.load(v0_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                    v02 = tl.load(v0_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                    if HAS_V_LAM:
                        lam = tl.sigmoid(tl.load(v_logit_ptr + h).to(tl.float32))
                    else:
                        lam = 0.5
                    vy1 = (1.0 - lam) * vx1 + lam * v01
                    vy2 = (1.0 - lam) * vx2 + lam * v02
                else:
                    vy1, vy2 = vx1, vx2

                va1 = tl.abs(vy1)
                va2 = tl.abs(vy2)
                va1 = tl.where(mask_2d, tl.where(va1 <= 3.4e38, va1, 0.0), 0.0)
                va2 = tl.where(mask_2d, tl.where(va2 <= 3.4e38, va2, 0.0), 0.0)
                local_max_v = tl.maximum(local_max_v, tl.max(tl.maximum(va1, va2)))
                tl.store(v_out_ptr + out_base, vy1, mask=mask_2d)
                tl.store(v_out_ptr + out_base + HALF_D, vy2, mask=mask_2d)

            tl.atomic_max(amax_i32_ptr + 1, tl.cast(local_max_k, tl.int32, bitcast=True))
            tl.atomic_max(amax_i32_ptr + 2, tl.cast(local_max_v, tl.int32, bitcast=True))

    @triton.jit
    def _s15_fp8_do_delayed_quant_kernel(
        do_ptr,          # flat 1D [N] bf16/fp16 contiguous
        ring_ptr,        # [4, 6] int32 delayed-amax ring (reads slot 4, updates slot 5 of site 3!)
        qkv_scales_ptr,  # [4] f32 (`qkv_scales[3] == amax_v`, 16B-aligned base pointer!)
        out_fp8_ptr,     # flat 1D [N] fp8e4m3
        bwd_scales_ptr,  # [3] f32: [s_do, scale_dp, descale_dp]
        N,
        hr_do,
        sm_ds_coef,
        hr_ds,
        ds_lo_coef,
        ds_hi_coef,
        UPDATE_NEXT: tl.constexpr,
        BLOCK: tl.constexpr,
        HAS_DS: tl.constexpr,
    ):
        """1-Pass Delayed-Amax `dO -> FP8 E4M3` + `bwd_scales[0..2]` + `next_amax` (ZERO double-read of dO!)."""
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        offs = tl.arange(0, BLOCK).to(tl.int64)

        raw_i = tl.load(ring_ptr + 3 * 6 + 4)
        amax_do = tl.maximum(
            tl.where(raw_i > 0, tl.minimum(tl.cast(raw_i, tl.float32, bitcast=True) * hr_do, 3.0e38), 0.5),
            1e-12,
        )
        s_do = amax_do * (1.0 / 448.0)
        inv_scale = 448.0 / amax_do

        if pid == 0:
            amax_v = tl.load(qkv_scales_ptr + 3)
            c_ds = sm_ds_coef
            if HAS_DS:
                # delayed observed coefficient (max over 4 steps) x headroom, bounded by
                # [cold/64, 0.5 * D * |sm_scale|] (the latter is the provable |dS| bound: P(1-P) |dP_i - dP_j|)
                raw_ds = tl.load(ring_ptr + 4 * 6 + 4)
                c_obs = tl.minimum(tl.cast(raw_ds, tl.float32, bitcast=True) * hr_ds, 3.0e38)
                c_ds = tl.where(raw_ds > 0, tl.minimum(tl.maximum(c_obs, ds_lo_coef), ds_hi_coef), sm_ds_coef)
            est_ds = tl.clamp(amax_do * amax_v * c_ds, 1e-20, 1e20)
            tl.store(bwd_scales_ptr + 0, s_do)
            tl.store(bwd_scales_ptr + 1, 448.0 / est_ds)
            tl.store(bwd_scales_ptr + 2, est_ds * (1.0 / 448.0))

        local_max = tl.full((), 0.0, dtype=tl.float32)
        base = pid * BLOCK
        stride = n_progs * BLOCK
        while base < N64:
            idx = base + offs
            m = idx < N64
            xv = tl.load(do_ptr + idx, mask=m, other=0.0).to(tl.float32)
            if UPDATE_NEXT:
                ax = tl.abs(xv)
                ax = tl.where(m, tl.where(ax <= 3.4e38, ax, 0.0), 0.0)
                local_max = tl.maximum(local_max, tl.max(ax, axis=0))
            qv = tl.clamp(xv * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(out_fp8_ptr + idx, qv, mask=m)
            base += stride

        if UPDATE_NEXT:
            tl.atomic_max(ring_ptr + 3 * 6 + 5, tl.cast(local_max, tl.int32, bitcast=True))

    @triton.jit
    def _s15_fp8_do_delayed_quant_strided_kernel(
        do_ptr,          # [B, H, L_q, D] bf16/fp16 strided (stride(-1) == 1, e.g., BLHD-strided from wo bwd!)
        ring_ptr,        # [4, 6] int32 delayed-amax ring (site 3!)
        qkv_scales_ptr,  # [4] f32 (`qkv_scales[3] == amax_v`, 16B-aligned base pointer!)
        out_fp8_ptr,     # [B, H, L_q, D] fp8e4m3 strided (target BHLD or BLHD layout, stride(-1) == 1!)
        bwd_scales_ptr,  # [3] f32: [s_do, scale_dp, descale_dp]
        src_sb, src_sh, src_sl,
        dst_sb, dst_sh, dst_sl,
        B,
        H,
        L_q,
        n_tiles_l,
        hr_do,
        sm_ds_coef,
        hr_ds,
        ds_lo_coef,
        ds_hi_coef,
        D: tl.constexpr,
        BLOCK_L: tl.constexpr,
        UPDATE_NEXT: tl.constexpr,
        HAS_DS: tl.constexpr,
    ):
        """`S15b` Persistent Zero-Copy Strided 1-Pass Delayed-Amax `dO (BLHD <-> BHLD) -> FP8 E4M3`."""
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        H64 = tl.full((), H, tl.int64)
        L64 = tl.full((), L_q, tl.int64)
        ntl64 = tl.full((), n_tiles_l, tl.int64)
        total_tiles = tl.full((), B, tl.int64) * H64 * ntl64
        ssb = tl.full((), src_sb, tl.int64)
        ssh = tl.full((), src_sh, tl.int64)
        ssl = tl.full((), src_sl, tl.int64)
        dsb = tl.full((), dst_sb, tl.int64)
        dsh = tl.full((), dst_sh, tl.int64)
        dsl = tl.full((), dst_sl, tl.int64)

        raw_i = tl.load(ring_ptr + 3 * 6 + 4)
        amax_do = tl.maximum(
            tl.where(raw_i > 0, tl.minimum(tl.cast(raw_i, tl.float32, bitcast=True) * hr_do, 3.0e38), 0.5),
            1e-12,
        )
        s_do = amax_do * (1.0 / 448.0)
        inv_scale = 448.0 / amax_do

        if pid == 0:
            amax_v = tl.load(qkv_scales_ptr + 3)
            c_ds = sm_ds_coef
            if HAS_DS:
                # delayed observed coefficient (max over 4 steps) x headroom, bounded by
                # [cold/64, 0.5 * D * |sm_scale|] (the latter is the provable |dS| bound: P(1-P) |dP_i - dP_j|)
                raw_ds = tl.load(ring_ptr + 4 * 6 + 4)
                c_obs = tl.minimum(tl.cast(raw_ds, tl.float32, bitcast=True) * hr_ds, 3.0e38)
                c_ds = tl.where(raw_ds > 0, tl.minimum(tl.maximum(c_obs, ds_lo_coef), ds_hi_coef), sm_ds_coef)
            est_ds = tl.clamp(amax_do * amax_v * c_ds, 1e-20, 1e20)
            tl.store(bwd_scales_ptr + 0, s_do)
            tl.store(bwd_scales_ptr + 1, 448.0 / est_ds)
            tl.store(bwd_scales_ptr + 2, est_ds * (1.0 / 448.0))

        l_local = tl.arange(0, BLOCK_L).to(tl.int64)
        d_offs = tl.arange(0, D).to(tl.int64)
        local_max = tl.full((), 0.0, dtype=tl.float32)

        t_idx = pid
        while t_idx < total_tiles:
            bh = t_idx // ntl64
            tl_id = t_idx % ntl64
            b = bh // H64
            h = bh % H64
            l_offs = tl_id * BLOCK_L + l_local
            m = (l_offs < L64)[:, None]
            src_offs = b * ssb + h * ssh + l_offs[:, None] * ssl + d_offs[None, :]
            dst_offs = b * dsb + h * dsh + l_offs[:, None] * dsl + d_offs[None, :]
            xv = tl.load(do_ptr + src_offs, mask=m, other=0.0).to(tl.float32)
            if UPDATE_NEXT:
                ax = tl.abs(xv)
                ax = tl.where(m, tl.where(ax <= 3.4e38, ax, 0.0), 0.0)
                local_max = tl.maximum(local_max, tl.max(ax))
            qv = tl.clamp(xv * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(out_fp8_ptr + dst_offs, qv, mask=m)
            t_idx += n_progs

        if UPDATE_NEXT:
            tl.atomic_max(ring_ptr + 3 * 6 + 5, tl.cast(local_max, tl.int32, bitcast=True))

    @triton.jit
    def _s15_ds_observe_kernel(amax_dp_ptr, bwd_scales_ptr, qkv_scales_ptr, ring_ptr):
        """Record c = amax(dS) / (amax_dO * amax_V) of this backward into the dS row `next` slot (atomic max over
        micro-batches; non-finite / non-positive observations are dropped so they never poison the ring)."""
        a_ds = tl.load(amax_dp_ptr)
        denom = tl.load(bwd_scales_ptr) * 448.0 * tl.load(qkv_scales_ptr + 3)
        # reject NaN / zero / huge denominators and observations outright (#1119-2): a clamped denom would turn a
        # zero dO or V into a bogus huge finite c that passes the range test
        denom_ok = (denom == denom) & (denom > 1e-30) & (denom < 3.0e38)
        a_ok = (a_ds == a_ds) & (a_ds > 0.0) & (a_ds < 3.0e38)
        c = a_ds / tl.where(denom_ok, denom, 1.0)
        ok = denom_ok & a_ok & (c == c) & (c > 0.0) & (c < 3.0e38)
        tl.atomic_max(ring_ptr + 4 * 6 + 5, tl.cast(tl.where(ok, c, 0.0), tl.int32, bitcast=True), mask=ok)

    @triton.jit
    def _s15_fa3d_qkv_prep_bwd_kernel(
        q_in_ptr,          # [B, L_q, H, D] contiguous
        k_in_ptr,          # [B, L_kv, H, D] contiguous
        v_in_ptr,          # [B, L_kv, H, D] contiguous
        v0_ptr,            # [B, L_kv, H, D] contiguous
        qw_ptr,            # [D]
        kw_ptr,            # [D]
        v_logit_ptr,       # [H] f32
        rstd_q_ptr,        # [B * L_q, H] f32
        rstd_k_ptr,        # [B * L_kv, H] f32
        cos_q_ptr,         # [L_q - R, HALF_D] f32
        sin_q_ptr,         # [L_q - R, HALF_D] f32
        cos_k_ptr,         # [L_kv - R, HALF_D] f32
        sin_k_ptr,         # [L_kv - R, HALF_D] f32
        dq_out_ptr,        # [B, L_q, H, D] strided (last stride == 1)
        dk_out_ptr,        # [B, L_kv, H, D] strided (last stride == 1)
        dv_out_ptr,        # [B, L_kv, H, D] strided (last stride == 1)
        dq_in_ptr,         # [B, L_q, H, D] contiguous
        dk_in_ptr,         # [B, L_kv, H, D] contiguous
        dv_in_ptr,         # [B, L_kv, H, D] contiguous
        dv0_ptr,           # [B, L_kv, H, D] contiguous (unused if not HAS_V0)
        dqw_part_ptr,      # [n_tiles_q * B * H_GROUPS, D] f32 (deterministic zero-atomic!)
        dkw_part_ptr,      # [n_tiles_kv * B * H_GROUPS, D] f32
        dvlam_part_ptr,    # [n_tiles_kv * B, H] f32
        dqo_sb, dqo_sl, dqo_sh,
        dko_sb, dko_sl, dko_sh,
        dvo_sb, dvo_sl, dvo_sh,
        L_q,
        L_kv,
        n_prefix,
        n_tiles_q,
        n_tiles_kv,
        n_ctas_q,
        n_ctas_kv,
        H: tl.constexpr,
        H_CHUNK: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        HAS_V0: tl.constexpr,
        BATCHED_K_ROPE: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        SKIP_V: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        """Persistent, zero-atomic, bitwise-deterministic `Q/K-Norm + 2D-RoPE + v0_resid` backward.

        Supports safe in-place overwrite (`dq_in_ptr == dq_out_ptr`, etc. when contiguous BLHD) and
        `SKIP_V=True` (zero V read/write when `not HAS_V0`!).
        """
        cta_id = tl.program_id(0)
        bhc = tl.program_id(1)
        H_GROUPS: tl.constexpr = H // H_CHUNK
        b = bhc // H_GROUPS
        h_group = bhc % H_GROUPS
        h_base = h_group * H_CHUNK

        D: tl.constexpr = 2 * HALF_D
        inv_D: tl.constexpr = 1.0 / float(D)
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D

        if cta_id < n_ctas_q:
            if USE_Q_NORM:
                qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                qw2 = tl.load(qw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                dqw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
                dqw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

            t_idx = cta_id
            while t_idx < n_tiles_q:
                l_offs = t_idx * BLOCK_L + tl.arange(0, BLOCK_L)
                l_mask = l_offs < L_q
                mask_2d = l_mask[:, None] & d_mask[None, :]

                if USE_ROPE:
                    rot_l = tl.maximum(l_offs - n_prefix, 0)
                    rot_m = (l_offs >= n_prefix) & l_mask
                    cs_offs = rot_l[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                    cos_q = tl.load(cos_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                    sin_q = tl.load(sin_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

                row_b = b.to(tl.int64) * L_q + l_offs.to(tl.int64)
                for hc in tl.static_range(H_CHUNK):
                    h = h_base + hc
                    dqo_base = (
                        b.to(tl.int64) * dqo_sb
                        + l_offs[:, None].to(tl.int64) * dqo_sl
                        + h.to(tl.int64) * dqo_sh
                        + d_offs[None, :].to(tl.int64)
                    )
                    dy1 = tl.load(dq_out_ptr + dqo_base, mask=mask_2d, other=0.0).to(tl.float32)
                    dy2 = tl.load(dq_out_ptr + dqo_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)

                    if USE_ROPE:
                        dn1 = dy1 * cos_q + dy2 * sin_q
                        dn2 = -dy1 * sin_q + dy2 * cos_q
                    else:
                        dn1, dn2 = dy1, dy2

                    in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                    if USE_Q_NORM:
                        x1 = tl.load(q_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                        x2 = tl.load(q_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                        rstd = tl.load(rstd_q_ptr + row_b * H + h, mask=l_mask, other=0.0).to(tl.float32)[:, None]
                        xh1 = x1 * rstd
                        xh2 = x2 * rstd
                        dqw1_acc += tl.sum(dn1 * xh1, axis=0)
                        dqw2_acc += tl.sum(dn2 * xh2, axis=0)
                        u1 = dn1 * qw1
                        u2 = dn2 * qw2
                        c_rms = tl.sum(u1 * xh1 + u2 * xh2, axis=1)[:, None] * inv_D
                        dx1 = rstd * (u1 - xh1 * c_rms)
                        dx2 = rstd * (u2 - xh2 * c_rms)
                    else:
                        dx1, dx2 = dn1, dn2

                    tl.store(dq_in_ptr + in_base, dx1, mask=mask_2d)
                    tl.store(dq_in_ptr + in_base + HALF_D, dx2, mask=mask_2d)

                t_idx += n_ctas_q

            if USE_Q_NORM:
                p_row = (bhc.to(tl.int64) * n_ctas_q + cta_id.to(tl.int64)) * D
                tl.store(dqw_part_ptr + p_row + d_offs, dqw1_acc, mask=d_mask)
                tl.store(dqw_part_ptr + p_row + HALF_D + d_offs, dqw2_acc, mask=d_mask)
        else:
            kv_cta = cta_id - n_ctas_q
            if USE_K_NORM:
                kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                kw2 = tl.load(kw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                dkw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
                dkw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

            t_idx = kv_cta
            while t_idx < n_tiles_kv:
                l_offs = t_idx * BLOCK_L + tl.arange(0, BLOCK_L)
                l_mask = l_offs < L_kv
                mask_2d = l_mask[:, None] & d_mask[None, :]

                if USE_ROPE:
                    rot_l = tl.maximum(l_offs - n_prefix, 0)
                    rot_m = (l_offs >= n_prefix) & l_mask
                    # AsymKV-TopK: per-batch 3D [B, L_kv - R, HALF_D] K-RoPE tables (#915 P0)
                    k_b_off = (b.to(tl.int64) * (L_kv - n_prefix) * HALF_D) if BATCHED_K_ROPE else tl.full((), 0, tl.int64)
                    cs_offs = rot_l[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                    cos_k = tl.load(cos_k_ptr + k_b_off + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                    sin_k = tl.load(sin_k_ptr + k_b_off + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

                row_b = b.to(tl.int64) * L_kv + l_offs.to(tl.int64)
                for hc in tl.static_range(H_CHUNK):
                    h = h_base + hc
                    in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)

                    # K backward
                    dko_base = (
                        b.to(tl.int64) * dko_sb
                        + l_offs[:, None].to(tl.int64) * dko_sl
                        + h.to(tl.int64) * dko_sh
                        + d_offs[None, :].to(tl.int64)
                    )
                    dky1 = tl.load(dk_out_ptr + dko_base, mask=mask_2d, other=0.0).to(tl.float32)
                    dky2 = tl.load(dk_out_ptr + dko_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                    if USE_ROPE:
                        dkn1 = dky1 * cos_k + dky2 * sin_k
                        dkn2 = -dky1 * sin_k + dky2 * cos_k
                    else:
                        dkn1, dkn2 = dky1, dky2

                    if USE_K_NORM:
                        kx1 = tl.load(k_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                        kx2 = tl.load(k_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                        rstd = tl.load(rstd_k_ptr + row_b * H + h, mask=l_mask, other=0.0).to(tl.float32)[:, None]
                        kxh1 = kx1 * rstd
                        kxh2 = kx2 * rstd
                        dkw1_acc += tl.sum(dkn1 * kxh1, axis=0)
                        dkw2_acc += tl.sum(dkn2 * kxh2, axis=0)
                        ku1 = dkn1 * kw1
                        ku2 = dkn2 * kw2
                        kc_rms = tl.sum(ku1 * kxh1 + ku2 * kxh2, axis=1)[:, None] * inv_D
                        dkx1 = rstd * (ku1 - kxh1 * kc_rms)
                        dkx2 = rstd * (ku2 - kxh2 * kc_rms)
                    else:
                        dkx1, dkx2 = dkn1, dkn2

                    tl.store(dk_in_ptr + in_base, dkx1, mask=mask_2d)
                    tl.store(dk_in_ptr + in_base + HALF_D, dkx2, mask=mask_2d)

                    # V backward (+ optional v0_resid & v_logit grad; skipped completely if SKIP_V!)
                    if not SKIP_V:
                        dvo_base = (
                            b.to(tl.int64) * dvo_sb
                            + l_offs[:, None].to(tl.int64) * dvo_sl
                            + h.to(tl.int64) * dvo_sh
                            + d_offs[None, :].to(tl.int64)
                        )
                        dvy1 = tl.load(dv_out_ptr + dvo_base, mask=mask_2d, other=0.0).to(tl.float32)
                        dvy2 = tl.load(dv_out_ptr + dvo_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                        if HAS_V0:
                            if HAS_V_LAM:
                                lam = tl.sigmoid(tl.load(v_logit_ptr + h).to(tl.float32))
                                vx1 = tl.load(v_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                                vx2 = tl.load(v_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                                v01 = tl.load(v0_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                                v02 = tl.load(v0_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                                dl_sum = tl.sum(dvy1 * (v01 - vx1) + dvy2 * (v02 - vx2)) * lam * (1.0 - lam)
                                vlam_idx = (b.to(tl.int64) * n_ctas_kv + kv_cta.to(tl.int64)) * H + h
                                prev_dl = tl.load(dvlam_part_ptr + vlam_idx, mask=(t_idx > kv_cta), other=0.0)
                                tl.store(dvlam_part_ptr + vlam_idx, prev_dl + dl_sum)
                            else:
                                lam = 0.5
                            tl.store(dv_in_ptr + in_base, (1.0 - lam) * dvy1, mask=mask_2d)
                            tl.store(dv_in_ptr + in_base + HALF_D, (1.0 - lam) * dvy2, mask=mask_2d)
                            tl.store(dv0_ptr + in_base, lam * dvy1, mask=mask_2d)
                            tl.store(dv0_ptr + in_base + HALF_D, lam * dvy2, mask=mask_2d)
                        else:
                            tl.store(dv_in_ptr + in_base, dvy1, mask=mask_2d)
                            tl.store(dv_in_ptr + in_base + HALF_D, dvy2, mask=mask_2d)

                t_idx += n_ctas_kv

            if USE_K_NORM:
                p_row = (bhc.to(tl.int64) * n_ctas_kv + kv_cta.to(tl.int64)) * D
                tl.store(dkw_part_ptr + p_row + d_offs, dkw1_acc, mask=d_mask)
                tl.store(dkw_part_ptr + p_row + HALF_D + d_offs, dkw2_acc, mask=d_mask)

    @triton.jit
    def _s15_reduce_bwd_parts_kernel(
        dqw_part_ptr,    # [n_rows_q, D] f32
        dkw_part_ptr,    # [n_rows_k, D] f32
        dvlam_part_ptr,  # [n_rows_v, H] f32
        dqw_out_ptr,     # [D] f32
        dkw_out_ptr,     # [D] f32
        dvlam_out_ptr,   # [H] f32
        n_rows_q,
        n_rows_k,
        n_rows_v,
        D: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_R: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
    ):
        """1-launch 3-CTA 2D-tiled deterministic reduction for `(dqw, dkw, dv_lam)` (replaces 3 `aten::sum` kernels!)."""
        pid = tl.program_id(0)
        r_tile = tl.arange(0, BLOCK_R)
        if pid == 0 and USE_Q_NORM:
            d_offs = tl.arange(0, D)
            acc = tl.zeros((D,), dtype=tl.float32)
            r = 0
            while r < n_rows_q:
                rows = r + r_tile
                rm = rows < n_rows_q
                vals = tl.load(dqw_part_ptr + rows[:, None] * D + d_offs[None, :], mask=rm[:, None], other=0.0)
                acc += tl.sum(vals, axis=0)
                r += BLOCK_R
            tl.store(dqw_out_ptr + d_offs, acc)
        elif pid == 1 and USE_K_NORM:
            d_offs = tl.arange(0, D)
            acc = tl.zeros((D,), dtype=tl.float32)
            r = 0
            while r < n_rows_k:
                rows = r + r_tile
                rm = rows < n_rows_k
                vals = tl.load(dkw_part_ptr + rows[:, None] * D + d_offs[None, :], mask=rm[:, None], other=0.0)
                acc += tl.sum(vals, axis=0)
                r += BLOCK_R
            tl.store(dkw_out_ptr + d_offs, acc)
        elif pid == 2 and HAS_V_LAM:
            h_offs = tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            r = 0
            while r < n_rows_v:
                rows = r + r_tile
                rm = rows < n_rows_v
                vals = tl.load(
                    dvlam_part_ptr + rows[:, None] * H + h_offs[None, :],
                    mask=rm[:, None] & h_mask[None, :],
                    other=0.0,
                )
                acc += tl.sum(vals, axis=0)
                r += BLOCK_R
            tl.store(dvlam_out_ptr + h_offs, acc, mask=h_mask)


# =============================================================================
# 2. Public `torch.library` Custom Ops + Stride-Exact Fake + Public AutocastCUDA
# =============================================================================

_GB300_LAB_S15_AUTOCAST_LIB = torch.library.Library("gb300_lab", "IMPL")


def _alloc_fp8_sdpa_tensor(
    B: int, H: int, L: int, D: int, device: torch.device, out_bhld: bool
) -> torch.Tensor:
    if out_bhld:
        return torch.empty((B, H, L, D), device=device, dtype=torch.float8_e4m3fn)
    return torch.empty((B, L, H, D), device=device, dtype=torch.float8_e4m3fn).transpose(1, 2)


def _alloc_bf_sdpa_tensor(
    B: int, H: int, L: int, D: int, device: torch.device, dtype: torch.dtype, out_bhld: bool
) -> torch.Tensor:
    if out_bhld:
        return torch.empty((B, H, L, D), device=device, dtype=dtype)
    return torch.empty((B, L, H, D), device=device, dtype=dtype).transpose(1, 2)


def _s15_cudnn_fp8_exec_fwd(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    qkv_scales: torch.Tensor,
    sm_scale: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute `cuDNN 9.26` FP8 SDPA forward directly on pre-quantized `(q_fp8, k_fp8, v_fp8, qkv_scales)`."""
    B, H, Lq, D = q_fp8.shape
    Lkv = int(k_fp8.shape[2])
    q_is_blhd = (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous()
    o = _alloc_bf_sdpa_tensor(B, H, Lq, D, q_fp8.device, out_dtype, out_bhld=(not q_is_blhd))
    stats = torch.empty((B, H, Lq, 1), device=q_fp8.device, dtype=torch.float32)

    if B == 0 or Lq == 0 or Lkv == 0:
        if Lq > 0:
            o.zero_()
            stats.zero_()
        return o, stats

    o_dt = _torch_to_cudnn_dtype(out_dtype)
    dev_idx = q_fp8.device.index if q_fp8.device.index is not None else torch.cuda.current_device()
    handle = _get_thread_handle(q_fp8.device)
    q_s = tuple(int(s) for s in q_fp8.stride())
    k_s = tuple(int(s) for s in k_fp8.stride())
    plan, ws_bytes = _get_or_build_fwd_plan(handle, dev_idx, B, H, Lq, Lkv, D, q_s, k_s, o_dt)

    const_sc = _get_const_scalars(q_fp8.device)
    amax_sink, dummy_ws = _get_s15_dev_scratch(q_fp8.device)
    ws = dummy_ws if ws_bytes == 0 else torch.empty(ws_bytes, device=q_fp8.device, dtype=torch.uint8)
    sm_c = ctypes.c_float(float(sm_scale))

    c_vp = ctypes.c_void_p
    base_s = qkv_scales.data_ptr()
    base_c = const_sc.data_ptr()
    base_a = amax_sink.data_ptr()
    ptrs = (c_vp * 14)(
        q_fp8.data_ptr(),
        k_fp8.data_ptr(),
        v_fp8.data_ptr(),
        o.data_ptr(),
        stats.data_ptr(),
        ctypes.addressof(sm_c),
        base_s + 0,
        base_s + 4,
        base_s + 8,
        base_c + 0,
        base_c + 4,
        base_c + 8,
        base_a + 0,
        base_a + 4,
    )
    lib_graph = _cudnn_probe._LIB_GRAPH
    vp = c_vp()
    _chk(lib_graph.cudnnBackendCreateDescriptor(_D_VP, ctypes.byref(vp)), "s15 fwd vp")
    try:
        _chk(lib_graph.cudnnBackendSetAttribute(vp, 1000, _T_INT64, 14, _S15_FWD_UIDS), "s15 fwd vp u")
        _chk(lib_graph.cudnnBackendSetAttribute(vp, 1001, _T_VOID_P, 14, ptrs), "s15 fwd vp p")
        ws_p = c_vp(ws.data_ptr())
        _chk(lib_graph.cudnnBackendSetAttribute(vp, 1003, _T_VOID_P, 1, ctypes.byref(ws_p)), "s15 fwd vp ws")
        _chk(lib_graph.cudnnBackendFinalize(vp), "s15 fwd vp fin")
        _chk(lib_graph.cudnnBackendExecute(handle, plan, vp), "s15 fwd exec")
    finally:
        lib_graph.cudnnBackendDestroyDescriptor(vp)
        if ws_bytes > 0:
            del ws
    return o, stats


def _s15_cudnn_fp8_exec_bwd(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o_c: torch.Tensor,
    do_fp8: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    bwd_scales: torch.Tensor,
    sm_scale: float,
    out_dtype: torch.dtype,
    amax_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute `cuDNN 9.26` FP8 SDPA backward directly on pre-quantized `do_fp8` & `bwd_scales`.

    ``amax_out`` (optional ``[4]`` f32) receives cuDNN's ``[amax_dS, amax_dQ, amax_dK, amax_dV]``."""
    B, H, Lq, D = q_fp8.shape
    Lkv = int(k_fp8.shape[2])
    q_is_blhd = (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous()
    k_is_blhd = (not k_fp8.is_contiguous()) and k_fp8.transpose(1, 2).is_contiguous()
    dq = _alloc_bf_sdpa_tensor(B, H, Lq, D, q_fp8.device, out_dtype, out_bhld=(not q_is_blhd))
    dk = _alloc_bf_sdpa_tensor(B, H, Lkv, D, k_fp8.device, out_dtype, out_bhld=(not k_is_blhd))
    dv = _alloc_bf_sdpa_tensor(B, H, Lkv, D, k_fp8.device, out_dtype, out_bhld=(not k_is_blhd))

    if B == 0 or Lq == 0 or Lkv == 0:
        if dq.numel() > 0:
            dq.zero_()
        if dk.numel() > 0:
            dk.zero_()
        if dv.numel() > 0:
            dv.zero_()
        return dq, dk, dv

    o_dt = _torch_to_cudnn_dtype(out_dtype)
    dev_idx = q_fp8.device.index if q_fp8.device.index is not None else torch.cuda.current_device()
    handle = _get_thread_handle(q_fp8.device)
    q_s = tuple(int(s) for s in q_fp8.stride())
    k_s = tuple(int(s) for s in k_fp8.stride())
    plan, ws_bytes = _get_or_build_bwd_plan(handle, dev_idx, B, H, Lq, Lkv, D, q_s, k_s, o_dt)

    const_sc = _get_const_scalars(q_fp8.device)
    amax_sink, dummy_ws = _get_s15_dev_scratch(q_fp8.device)
    if amax_out is not None:
        amax_sink = amax_out
    ws = dummy_ws if ws_bytes == 0 else torch.empty(ws_bytes, device=q_fp8.device, dtype=torch.uint8)
    sm_c = ctypes.c_float(float(sm_scale))

    c_vp = ctypes.c_void_p
    base_s = qkv_scales.data_ptr()
    base_b = bwd_scales.data_ptr()
    base_c = const_sc.data_ptr()
    base_a = amax_sink.data_ptr()
    ptrs = (c_vp * 27)(
        q_fp8.data_ptr(),
        k_fp8.data_ptr(),
        k_fp8.data_ptr(),
        v_fp8.data_ptr(),
        o_c.data_ptr(),
        do_fp8.data_ptr(),
        stats.data_ptr(),
        dq.data_ptr(),
        dk.data_ptr(),
        dv.data_ptr(),
        ctypes.addressof(sm_c),
        base_s + 0,
        base_s + 4,
        base_s + 8,
        base_b + 0,
        base_c + 0,
        base_b + 8,
        base_c + 4,
        base_b + 4,
        base_c + 8,
        base_c + 8,
        base_c + 8,
        base_c + 8,
        base_a + 0,
        base_a + 4,
        base_a + 8,
        base_a + 12,
    )
    lib_graph = _cudnn_probe._LIB_GRAPH
    vp = c_vp()
    _chk(lib_graph.cudnnBackendCreateDescriptor(_D_VP, ctypes.byref(vp)), "s15 bwd vp")
    try:
        _chk(lib_graph.cudnnBackendSetAttribute(vp, 1000, _T_INT64, 27, _S15_BWD_UIDS), "s15 bwd vp u")
        _chk(lib_graph.cudnnBackendSetAttribute(vp, 1001, _T_VOID_P, 27, ptrs), "s15 bwd vp p")
        ws_p = c_vp(ws.data_ptr())
        _chk(lib_graph.cudnnBackendSetAttribute(vp, 1003, _T_VOID_P, 1, ctypes.byref(ws_p)), "s15 bwd vp ws")
        _chk(lib_graph.cudnnBackendFinalize(vp), "s15 bwd vp fin")
        _chk(lib_graph.cudnnBackendExecute(handle, plan, vp), "s15 bwd exec")
    finally:
        lib_graph.cudnnBackendDestroyDescriptor(vp)
        if ws_bytes > 0:
            del ws
    return dq, dk, dv


def _s15_norm_k_rope(ck: torch.Tensor, sk: torch.Tensor, use_rope: bool, B: int, L_kv: int, n_prefix: int,
                     half_d: int) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Normalize K-RoPE tables: 2D shared ``[L_kv - R, D/2]`` or 3D per-batch ``[B, L_kv - R, D/2]``
    (``FlashAttention3D.build_asym_kv_topk``: each batch item gathers distinct top-K tokens, #915 P0).
    ``[1, L, D/2]`` is squeezed to the shared layout.  Returns ``(ck, sk, batched_k_rope)``."""
    if not use_rope:
        return ck, sk, False
    n_rot = max(int(L_kv) - int(n_prefix), 0)
    if tuple(ck.shape) != tuple(sk.shape):
        raise ValueError(f"cos_k / sin_k shapes differ: {tuple(ck.shape)} vs {tuple(sk.shape)}")
    if ck.ndim == 3 and ck.shape[0] == 1:
        ck, sk = ck[0], sk[0]
    if ck.ndim == 3:
        if tuple(ck.shape) != (B, n_rot, half_d) or tuple(sk.shape) != (B, n_rot, half_d):
            raise ValueError(f"per-batch K-RoPE tables must be [B={B}, L_kv-R={n_rot}, D/2={half_d}], got "
                             f"{tuple(ck.shape)} / {tuple(sk.shape)}")
        return ck.contiguous(), sk.contiguous(), B > 1
    if tuple(ck.shape) != (n_rot, half_d) or tuple(sk.shape) != (n_rot, half_d):
        raise ValueError(f"K-RoPE tables must be [L_kv-R={n_rot}, D/2={half_d}] or [B, L_kv-R, D/2], got "
                         f"{tuple(ck.shape)} / {tuple(sk.shape)}")
    return ck.contiguous(), sk.contiguous(), False


@torch.library.custom_op("gb300_lab::s15_rotate_amax_ring_v1", mutates_args=("amax_ring",))
def _s15_rotate_amax_ring_v1(amax_ring: torch.Tensor) -> None:
    if _HAS_TRITON and amax_ring.is_cuda:
        n_rot_sites = S15_RING_ROWS if _s15_ring_has_ds(amax_ring) else S15_RING_NUM_SITES
        key = ("s15_rot", amax_ring.device.index, n_rot_sites)
        _s15_fast_triton_launch(
            _s15_rotate_amax_ring_kernel,
            key,
            (1,),
            (amax_ring,),
            {"NUM_SITES": n_rot_sites, "num_warps": 1},
            amax_ring.device,
        )
        return
    nxt = amax_ring[:, 5].clone()
    has_n = nxt > 0
    h0, h1, h2, h3 = amax_ring[:, 0].clone(), amax_ring[:, 1].clone(), amax_ring[:, 2].clone(), amax_ring[:, 3].clone()
    nh0 = torch.where(has_n, nxt, h0)
    nh1 = torch.where(has_n, h0, h1)
    nh2 = torch.where(has_n, h1, h2)
    nh3 = torch.where(has_n, h2, h3)
    amax_ring[:, 0] = nh0
    amax_ring[:, 1] = nh1
    amax_ring[:, 2] = nh2
    amax_ring[:, 3] = nh3
    amax_ring[:, 4] = torch.maximum(torch.maximum(nh0, nh1), torch.maximum(nh2, nh3))
    amax_ring[:, 5] = 0


@_s15_rotate_amax_ring_v1.register_fake
def _(amax_ring: torch.Tensor) -> None:
    return None


@torch.library.custom_op("gb300_lab::s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1", mutates_args=("amax_ring",))
def _s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1(
    q: torch.Tensor,            # [B, L_q, H, D]
    k: torch.Tensor,            # [B, L_kv, H, D]
    v: torch.Tensor,            # [B, L_kv, H, D]
    v0: torch.Tensor,           # [B, L_kv, H, D] or empty
    q_norm_w: torch.Tensor,     # [D] or empty
    k_norm_w: torch.Tensor,     # [D] or empty
    v_logit: torch.Tensor,      # [H] f32 or empty
    cos_q: torch.Tensor,        # [L_q - R, D//2] or empty
    sin_q: torch.Tensor,        # [L_q - R, D//2] or empty
    cos_k: torch.Tensor,        # [L_kv - R, D//2] or empty
    sin_k: torch.Tensor,        # [L_kv - R, D//2] or empty
    amax_ring: torch.Tensor,    # [4, 6] int32 or empty
    eps: float,
    sm_scale: float,
    n_prefix: int,
    hr_q: float,
    hr_k: float,
    hr_v: float,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    has_v0: bool,
    has_v_lam: bool,
    out_bhld: bool,
    return_kv: bool,
    rotate_ring: bool,
    use_delayed_fast: bool,
    seed_ring_from_exact: bool,
    update_next: bool,
    need_bwd: bool,
) -> tuple[
    torch.Tensor,  # o          [B, H, L_q, D] (BHLD or BLHD_T)
    torch.Tensor,  # stats      [B, H, L_q, 1] f32
    torch.Tensor,  # q_fp8      [B, H, L_q, D] fp8e4m3 (or (0,) if not need_bwd)
    torch.Tensor,  # k_fp8      [B, H, L_kv, D] fp8e4m3 (or (0,) if not need_bwd)
    torch.Tensor,  # v_fp8      [B, H, L_kv, D] fp8e4m3 (or (0,) if not need_bwd)
    torch.Tensor,  # qkv_scales [4] f32 (or (0,) if not need_bwd)
    torch.Tensor,  # rstd_q     [B*L_q, H] f32 (or (0,))
    torch.Tensor,  # rstd_k     [B*L_kv, H] f32 (or (0,))
    torch.Tensor,  # k_ret      [B, L_kv, H, D] (or (0,) if not return_kv)
    torch.Tensor,  # v_ret      [B, L_kv, H, D] (or (0,) if not return_kv)
]:
    """Fused `Q/K-Norm + 2D-RoPE + v0_resid -> Direct FP8 E4M3 -> cuDNN 9.26 FP8 SDPA` forward."""
    out_dtype = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    qc = q if (q.dtype == out_dtype and q.is_contiguous()) else q.to(dtype=out_dtype).contiguous()
    kc = k if (k.dtype == out_dtype and k.is_contiguous()) else k.to(dtype=out_dtype).contiguous()
    vc = v if (v.dtype == out_dtype and v.is_contiguous()) else v.to(dtype=out_dtype).contiguous()
    B, L_q, H, D = qc.shape
    _, L_kv, H_kv, _ = kc.shape
    if H != H_kv or D != 128 or kc.shape[3] != D or tuple(vc.shape) != tuple(kc.shape) or kc.shape[0] != B:
        raise ValueError(f"S15 requires H_Q==H_KV, D==128 and K/V == [B, L_kv, H, 128]; got Q={qc.shape}, "
                         f"K={kc.shape}, V={vc.shape}")
    half_d = D // 2
    dev = qc.device
    if return_kv and L_q == 0 and L_kv > 0:
        raise ValueError("S15 fwd: return_kv=True with L_q == 0 and L_kv > 0 is unsupported (#935-6c / #1126-3)")
    # #1154: validate every shape BEFORE any ring rotation / update, so a failing call never mutates warm history
    if use_q_norm and q_norm_w.numel() != D:
        raise ValueError(f"q_norm_w must have {D} elements, got {tuple(q_norm_w.shape)}")
    if use_k_norm and k_norm_w.numel() != D:
        raise ValueError(f"k_norm_w must have {D} elements, got {tuple(k_norm_w.shape)}")
    if use_rope and L_q > 0 and (tuple(cos_q.shape) != (max(L_q - int(n_prefix), 0), half_d)
                                 or tuple(sin_q.shape) != tuple(cos_q.shape)):
        raise ValueError(f"cos_q/sin_q must be [L_q-R={L_q - int(n_prefix)}, {half_d}], got "
                         f"{tuple(cos_q.shape)} / {tuple(sin_q.shape)}")

    if B == 0 or L_q == 0 or L_kv == 0 or H == 0:
        o_e = _alloc_bf_sdpa_tensor(B, H, L_q, D, dev, out_dtype, out_bhld)
        st_e = torch.empty((B, H, L_q, 1), device=dev, dtype=torch.float32)
        if o_e.numel() > 0:
            o_e.zero_()
            st_e.zero_()
        q8_e = _alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        k8_e = _alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        v8_e = _alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        sc_e = torch.ones((4,), device=dev, dtype=torch.float32) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float32)
        rq_e = torch.empty((B * L_q, H), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        rk_e = torch.empty((B * L_kv, H), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        kr_e = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dtype) if return_kv else torch.empty((0,), device=dev, dtype=out_dtype)
        vr_e = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dtype) if return_kv else torch.empty((0,), device=dev, dtype=out_dtype)
        return o_e, st_e, q8_e, k8_e, v8_e, sc_e, rq_e, rk_e, kr_e, vr_e

    v0c = (v0 if (v0.dtype == out_dtype and v0.is_contiguous()) else v0.to(dtype=out_dtype).contiguous()) if has_v0 else vc
    qwc = (q_norm_w if q_norm_w.is_contiguous() else q_norm_w.contiguous()) if use_q_norm else qc
    kwc = (k_norm_w if k_norm_w.is_contiguous() else k_norm_w.contiguous()) if use_k_norm else kc
    vlc = (v_logit if (v_logit.dtype == torch.float32 and v_logit.is_contiguous()) else v_logit.float().contiguous()) if (has_v0 and has_v_lam) else qc
    cq = (cos_q if (cos_q.dtype == torch.float32 and cos_q.is_contiguous()) else cos_q.float().contiguous()) if use_rope else qc
    sq = (sin_q if (sin_q.dtype == torch.float32 and sin_q.is_contiguous()) else sin_q.float().contiguous()) if use_rope else qc
    ck = (cos_k if (cos_k.dtype == torch.float32 and cos_k.is_contiguous()) else cos_k.float().contiguous()) if use_rope else kc
    sk = (sin_k if (sin_k.dtype == torch.float32 and sin_k.is_contiguous()) else sin_k.float().contiguous()) if use_rope else kc
    ck, sk, batched_k_rope = _s15_norm_k_rope(ck, sk, use_rope, B, L_kv, int(n_prefix), half_d)

    rstd_q = torch.empty((B * L_q, H), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    rstd_k = torch.empty((B * L_kv, H), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)

    if _HAS_TRITON and qc.is_cuda and is_cudnn_fp8_sdpa_available(dev):
        # Inline 1-CTA ring rotation directly inside this custom op (eliminates separate custom_op dispatch!)
        if rotate_ring and amax_ring.numel() >= S15_RING_NUM_SITES * S15_RING_SLOTS:
            n_rot_sites = S15_RING_ROWS if _s15_ring_has_ds(amax_ring) else S15_RING_NUM_SITES
            _s15_fast_triton_launch(
                _s15_rotate_amax_ring_kernel,
                ("s15_rot", dev.index, n_rot_sites),
                (1,),
                (amax_ring,),
                {"NUM_SITES": n_rot_sites, "num_warps": 1},
                dev,
            )

        h_chunk = 4 if (H % 4 == 0) else (2 if (H % 2 == 0) else 1)
        h_groups = H // h_chunk
        block_l = 32
        block_hd = 64
        n_tiles_q = _ceil_div(L_q, block_l)
        n_tiles_kv = _ceil_div(L_kv, block_l)
        n_bhc = B * h_groups
        grid = (n_tiles_q + n_tiles_kv, n_bhc)

        if use_delayed_fast:
            # --- STEADY-STATE S15 1-PASS LOAD-BALANCED ZERO-BF16-ROUNDTRIP PATH! ---
            q_fp8 = _alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld)
            k_fp8 = _alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld)
            v_fp8 = _alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld)
            qkv_scales = torch.empty((4,), device=dev, dtype=torch.float32)
            store_k_bf = bool(return_kv)
            store_v_bf = bool(return_kv and has_v0)
            k_ret = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dtype) if store_k_bf else torch.empty((0,), device=dev, dtype=out_dtype)
            v_ret = (
                torch.empty((B, L_kv, H, D), device=dev, dtype=out_dtype)
                if store_v_bf
                else (vc.clone() if return_kv else torch.empty((0,), device=dev, dtype=out_dtype))
            )
            q_fp8_base = q_fp8 if out_bhld else q_fp8.transpose(1, 2)
            k_fp8_base = k_fp8 if out_bhld else k_fp8.transpose(1, 2)
            v_fp8_base = v_fp8 if out_bhld else v_fp8.transpose(1, 2)

            ck_key = (
                "s15_fwd_del", dev.index, qc.dtype, qwc.dtype, kwc.dtype,
                H, h_chunk, half_d, float(eps), bool(use_q_norm), bool(use_k_norm), bool(use_rope),
                bool(has_v0), bool(has_v_lam), bool(out_bhld), store_k_bf, store_v_bf, bool(update_next), bool(batched_k_rope),
                _s15_int_spec_tag(L_q), _s15_int_spec_tag(L_kv), _s15_int_spec_tag(int(n_prefix)),
                _s15_int_spec_tag(n_tiles_q),
            )
            r_args = (
                qc, kc, vc, v0c, qwc, kwc, vlc,
                cq, sq, ck, sk, amax_ring,
                q_fp8_base, k_fp8_base, v_fp8_base, qkv_scales,
                rstd_q, rstd_k, k_ret, v_ret,
                int(L_q), int(L_kv), int(n_prefix), int(n_tiles_q),
                float(hr_q), float(hr_k), float(hr_v),
            )
            c_kw = {
                "H": H, "H_CHUNK": h_chunk, "HALF_D": half_d, "eps": float(eps),
                "USE_Q_NORM": bool(use_q_norm), "USE_K_NORM": bool(use_k_norm), "USE_ROPE": bool(use_rope),
                "HAS_V0": bool(has_v0), "HAS_V_LAM": bool(has_v_lam), "OUT_BHLD": bool(out_bhld),
                "BATCHED_K_ROPE": bool(batched_k_rope),
                "STORE_K_BF16": store_k_bf, "STORE_V_BF16": store_v_bf, "UPDATE_NEXT": bool(update_next),
                "BLOCK_L": block_l, "BLOCK_HD": block_hd, "num_warps": 4, "num_stages": 2,
            }
            _s15_fast_triton_launch(_s15_fa3d_qkv_prep_fp8_delayed_kernel, ck_key, grid, r_args, c_kw, dev)
        else:
            # --- EXACT STEP-0 / NO-GRAD PATH (fused prep+amax -> 1-launch scale_cast; seeds ring if requested!) ---
            q_bf = _alloc_bf_sdpa_tensor(B, H, L_q, D, dev, out_dtype, out_bhld)
            k_bf = _alloc_bf_sdpa_tensor(B, H, L_kv, D, dev, out_dtype, out_bhld)
            v_bf = _alloc_bf_sdpa_tensor(B, H, L_kv, D, dev, out_dtype, out_bhld)
            q_bf_base = q_bf if out_bhld else q_bf.transpose(1, 2)
            k_bf_base = k_bf if out_bhld else k_bf.transpose(1, 2)
            v_bf_base = v_bf if out_bhld else v_bf.transpose(1, 2)
            amax_i32 = torch.zeros((3,), device=dev, dtype=torch.int32)

            _s15_fa3d_qkv_prep_bf16_and_amax_kernel[grid](
                qc, kc, vc, v0c, qwc, kwc, vlc,
                cq, sq, ck, sk,
                q_bf_base, k_bf_base, v_bf_base, rstd_q, rstd_k, amax_i32,
                int(L_q), int(L_kv), int(n_prefix), int(n_tiles_q),
                H=H, H_CHUNK=h_chunk, HALF_D=half_d, eps=float(eps),
                USE_Q_NORM=bool(use_q_norm), USE_K_NORM=bool(use_k_norm), USE_ROPE=bool(use_rope),
                HAS_V0=bool(has_v0), HAS_V_LAM=bool(has_v_lam), OUT_BHLD=bool(out_bhld), BATCHED_K_ROPE=bool(batched_k_rope),
                BLOCK_L=block_l, BLOCK_HD=block_hd, num_warps=4, num_stages=2,
            )
            # 1-launch cast using the exact amax_i32 already computed during prep (skips _fp8_qkv_absmax_u32_kernel!)
            from .cudnn_fp8_sdpa_probe import _flat_and_fp8_out, _fp8_qkv_scale_cast_kernel

            q_src, q_dst, q_fp8 = _flat_and_fp8_out(q_bf)
            k_src, k_dst, k_fp8 = _flat_and_fp8_out(k_bf)
            v_src, v_dst, v_fp8 = _flat_and_fp8_out(v_bf)
            qkv_scales = torch.empty((4,), device=dev, dtype=torch.float32)
            N_q, N_kv = int(q_src.numel()), int(k_src.numel())
            n_b = min(triton.cdiv(max(N_q, N_kv), 8192), 256)
            _fp8_qkv_scale_cast_kernel[(n_b, 3)](
                q_src, k_src, v_src, amax_i32, q_dst, k_dst, v_dst, qkv_scales, N_q, N_kv, BLOCK=8192, num_warps=8
            )
            if seed_ring_from_exact and amax_ring.numel() >= S15_RING_NUM_SITES * S15_RING_SLOTS:
                _s15_seed_ring_from_qkv_scales_kernel[(1,)](qkv_scales, amax_ring, num_warps=1)

            if return_kv:
                k_ret = k_bf.transpose(1, 2).contiguous() if out_bhld else k_bf.transpose(1, 2)
                v_ret = v_bf.transpose(1, 2).contiguous() if out_bhld else v_bf.transpose(1, 2)
            else:
                k_ret = torch.empty((0,), device=dev, dtype=out_dtype)
                v_ret = torch.empty((0,), device=dev, dtype=out_dtype)
            del q_bf, k_bf, v_bf, amax_i32

        o, stats = _s15_cudnn_fp8_exec_fwd(q_fp8, k_fp8, v_fp8, qkv_scales, float(sm_scale), out_dtype)
        if not need_bwd:
            return (
                o, stats,
                torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                torch.empty((0,), device=dev, dtype=torch.float32),
                rstd_q, rstd_k, k_ret, v_ret,
            )
        return o, stats, q_fp8, k_fp8, v_fp8, qkv_scales, rstd_q, rstd_k, k_ret, v_ret

    # Pure PyTorch fallback (CPU / non-Blackwell unit tests)
    if rotate_ring and amax_ring.numel() >= S15_RING_NUM_SITES * S15_RING_SLOTS:
        _s15_rotate_amax_ring_v1(amax_ring)
    qf = qc.float()
    if use_q_norm:
        rstd_q = torch.rsqrt(qf.square().mean(dim=-1) + float(eps)).reshape(B * L_q, H)
        qf = qf * rstd_q.view(B, L_q, H, 1) * q_norm_w.float().view(1, 1, 1, D)
    kf = kc.float()
    if use_k_norm:
        rstd_k = torch.rsqrt(kf.square().mean(dim=-1) + float(eps)).reshape(B * L_kv, H)
        kf = kf * rstd_k.view(B, L_kv, H, 1) * k_norm_w.float().view(1, 1, 1, D)
    if use_rope:
        def _rot_pt(t: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            pre = t[:, :n_prefix] if n_prefix > 0 else None
            p = t[:, n_prefix:] if n_prefix > 0 else t
            p1, p2 = p[..., :half_d], p[..., half_d:]
            nb = c.shape[0] if c.ndim == 3 else 1  # 3D per-batch AsymKV-TopK K tables (#915 P0)
            c4, s4 = c.reshape(nb, p.shape[1], 1, half_d), s.reshape(nb, p.shape[1], 1, half_d)
            pr = torch.cat([p1 * c4 - p2 * s4, p1 * s4 + p2 * c4], dim=-1)
            return torch.cat([pre, pr], dim=1) if pre is not None else pr
        qf = _rot_pt(qf, cq, sq)
        kf = _rot_pt(kf, ck, sk)
    vf = vc.float()
    if has_v0:
        lam = torch.sigmoid(vlc).view(1, 1, H, 1) if has_v_lam else 0.5
        vf = (1.0 - lam) * vf + lam * v0c.float()
    q_sd = qf.to(dtype=out_dtype).transpose(1, 2)
    k_sd = kf.to(dtype=out_dtype).transpose(1, 2)
    v_sd = vf.to(dtype=out_dtype).transpose(1, 2)
    if out_bhld:
        q_sd, k_sd, v_sd = q_sd.contiguous(), k_sd.contiguous(), v_sd.contiguous()
    o = F.scaled_dot_product_attention(q_sd, k_sd, v_sd, scale=float(sm_scale))
    if not out_bhld:
        o = o.transpose(1, 2).contiguous().transpose(1, 2)
    stats = torch.zeros((B, H, L_q, 1), device=dev, dtype=torch.float32)
    k_ret = kf.to(dtype=out_dtype).contiguous() if return_kv else torch.empty((0,), device=dev, dtype=out_dtype)
    v_ret = vf.to(dtype=out_dtype).contiguous() if return_kv else torch.empty((0,), device=dev, dtype=out_dtype)
    if not need_bwd:
        return (
            o, stats,
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float32),
            rstd_q, rstd_k, k_ret, v_ret,
        )
    q8 = _alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld)
    k8 = _alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld)
    v8 = _alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld)
    qsc = torch.ones((4,), device=dev, dtype=torch.float32)
    return o, stats, q8, k8, v8, qsc, rstd_q, rstd_k, k_ret, v_ret


@_s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1.register_fake
def _(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    amax_ring: torch.Tensor,
    eps: float, sm_scale: float, n_prefix: int, hr_q: float, hr_k: float, hr_v: float,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    out_bhld: bool, return_kv: bool, rotate_ring: bool, use_delayed_fast: bool, seed_ring_from_exact: bool,
    update_next: bool, need_bwd: bool,
):
    B, L_q, H, D = q.shape
    if k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"S15 expects 4D K/V [B, L_kv, H, D], got K={tuple(k.shape)}, V={tuple(v.shape)}")
    L_kv = k.shape[1]
    if H != k.shape[2] or D != 128 or k.shape[3] != D or tuple(v.shape) != tuple(k.shape) or k.shape[0] != B:
        raise ValueError(f"S15 requires H_Q==H_KV, D==128 and K/V == [B, L_kv, H, 128]; got Q={tuple(q.shape)}, "
                         f"K={tuple(k.shape)}, V={tuple(v.shape)}")
    if return_kv and L_q == 0 and L_kv > 0:
        raise ValueError("S15 fwd: return_kv=True with L_q == 0 and L_kv > 0 is unsupported (#935-6c / #1126-3)")
    dev = q.device
    out_dt = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    o = _alloc_bf_sdpa_tensor(B, H, L_q, D, dev, out_dt, out_bhld)
    stats = torch.empty((B, H, L_q, 1), device=dev, dtype=torch.float32)
    rstd_q = torch.empty((B * L_q, H), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    rstd_k = torch.empty((B * L_kv, H), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    k_ret = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt) if return_kv else torch.empty((0,), device=dev, dtype=out_dt)
    v_ret = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt) if return_kv else torch.empty((0,), device=dev, dtype=out_dt)
    if not need_bwd:
        return (
            o, stats,
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float32),
            rstd_q, rstd_k, k_ret, v_ret,
        )
    q_fp8 = _alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld)
    k_fp8 = _alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld)
    v_fp8 = _alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld)
    qkv_scales = torch.empty((4,), device=dev, dtype=torch.float32)
    return o, stats, q_fp8, k_fp8, v_fp8, qkv_scales, rstd_q, rstd_k, k_ret, v_ret


def _s15_fwd_autocast_cuda(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    amax_ring: torch.Tensor,
    eps: float, sm_scale: float, n_prefix: int, hr_q: float, hr_k: float, hr_v: float,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    out_bhld: bool, return_kv: bool, rotate_ring: bool, use_delayed_fast: bool, seed_ring_from_exact: bool,
    update_next: bool, need_bwd: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1(
            _cast_cuda_autocast_fp(q, dt),
            _cast_cuda_autocast_fp(k, dt),
            _cast_cuda_autocast_fp(v, dt),
            _cast_cuda_autocast_fp(v0, dt) if has_v0 else v0,
            q_norm_w, k_norm_w, v_logit,
            cos_q, sin_q, cos_k, sin_k, amax_ring,
            eps, sm_scale, n_prefix, hr_q, hr_k, hr_v,
            use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
            out_bhld, return_kv, rotate_ring, use_delayed_fast, seed_ring_from_exact, update_next, need_bwd,
        )


_GB300_LAB_S15_AUTOCAST_LIB.impl("s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1", _s15_fwd_autocast_cuda, "AutocastCUDA")


@torch.library.custom_op("gb300_lab::s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1", mutates_args=("amax_ring",))
def _s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1(
    q_in: torch.Tensor,         # [B, L_q, H, D]
    k_in: torch.Tensor,         # [B, L_kv, H, D]
    v_in: torch.Tensor,         # [B, L_kv, H, D]
    v0: torch.Tensor,           # [B, L_kv, H, D] or empty
    q_norm_w: torch.Tensor,     # [D] or empty
    k_norm_w: torch.Tensor,     # [D] or empty
    v_logit: torch.Tensor,      # [H] f32 or empty
    rstd_q: torch.Tensor,       # [B*L_q, H] f32 or empty
    rstd_k: torch.Tensor,       # [B*L_kv, H] f32 or empty
    cos_q: torch.Tensor,        # [L_q - R, D//2] or empty
    sin_q: torch.Tensor,        # [L_q - R, D//2] or empty
    cos_k: torch.Tensor,        # [L_kv - R, D//2] or empty
    sin_k: torch.Tensor,        # [L_kv - R, D//2] or empty
    q_fp8: torch.Tensor,        # [B, H, L_q, D] fp8e4m3
    k_fp8: torch.Tensor,        # [B, H, L_kv, D] fp8e4m3
    v_fp8: torch.Tensor,        # [B, H, L_kv, D] fp8e4m3
    o: torch.Tensor,            # [B, H, L_q, D]
    do: torch.Tensor,           # [B, H, L_q, D]
    dk_ext: torch.Tensor,       # [B, L_kv, H, D] or empty (from return_kv)
    dv_ext: torch.Tensor,       # [B, L_kv, H, D] or empty (from return_kv)
    stats: torch.Tensor,        # [B, H, L_q, 1] f32
    qkv_scales: torch.Tensor,   # [4] f32
    amax_ring: torch.Tensor,    # [4, 6] int32 or empty
    sm_scale: float,
    ds_scale_coef: float,
    hr_do: float,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    has_v0: bool,
    has_v_lam: bool,
    has_dk_ext: bool,
    has_dv_ext: bool,
    use_delayed_do: bool,
    seed_do_ring: bool,
    update_next_do: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 1-Pass Delayed-Amax `dO -> FP8` + `cuDNN 9.26` FP8 SDPA Bwd + Deterministic Prep Bwd."""
    out_dtype = o.dtype if o.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    B, L_q, H, D = q_in.shape
    L_kv = int(k_in.shape[1])
    half_d = D // 2
    dev = q_in.device

    if B == 0 or L_q == 0 or L_kv == 0 or H == 0:
        dq_in = torch.zeros((B, L_q, H, D), device=dev, dtype=out_dtype)
        dk_in = torch.zeros((B, L_kv, H, D), device=dev, dtype=out_dtype)
        dv_in = torch.zeros((B, L_kv, H, D), device=dev, dtype=out_dtype)
        dv0 = torch.zeros((B, L_kv, H, D), device=dev, dtype=out_dtype) if has_v0 else torch.empty((0,), device=dev, dtype=out_dtype)
        dqw = torch.zeros((D,), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dkw = torch.zeros((D,), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dv_lam = torch.zeros((H,), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32)
        return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam

    q_is_blhd = (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous()
    o_c = o.to(dtype=out_dtype) if o.dtype != out_dtype else o
    if o_c.stride() != q_fp8.stride():
        o_c = o_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else o_c.contiguous()
    do_c = do.to(dtype=out_dtype) if do.dtype != out_dtype else do

    qkv_sc = qkv_scales.contiguous()
    stats_c = stats.contiguous()
    sm_ds_coef = abs(float(sm_scale)) * float(ds_scale_coef)
    has_ds = _s15_ring_has_ds(amax_ring)
    ds_hi_coef = 0.5 * float(D) * abs(float(sm_scale))
    ds_lo_coef = sm_ds_coef / 64.0

    # 1. 1-Pass Delayed-Amax `dO -> FP8` (ZERO double-read + S15b ZERO-COPY strided BLHD<->BHLD!) or Step-0 seed
    if _HAS_TRITON and q_in.is_cuda and is_cudnn_fp8_sdpa_available(dev):
        if use_delayed_do:
            do_fp8 = _alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld=(not q_is_blhd))
            bwd_scales = torch.empty((3,), device=dev, dtype=torch.float32)
            if do_c.stride() == q_fp8.stride():
                do_src = (do_c.transpose(1, 2) if q_is_blhd else do_c).reshape(-1)
                do_dst = (do_fp8.transpose(1, 2) if q_is_blhd else do_fp8).reshape(-1)
                N_do = int(do_src.numel())
                BLOCK_DO = 8192
                n_b_do = min(triton.cdiv(N_do, BLOCK_DO), 320)
                ck_do = ("s15_do_del", dev.index, do_src.dtype, bool(update_next_do), bool(has_ds), _s15_int_spec_tag(N_do))
                _s15_fast_triton_launch(
                    _s15_fp8_do_delayed_quant_kernel,
                    ck_do,
                    (n_b_do,),
                    (do_src, amax_ring, qkv_sc, do_dst, bwd_scales, N_do, float(hr_do), sm_ds_coef,
                     S15_DS_HEADROOM, ds_lo_coef, ds_hi_coef),
                    {"UPDATE_NEXT": bool(update_next_do), "BLOCK": BLOCK_DO, "HAS_DS": bool(has_ds), "num_warps": 8},
                    dev,
                )
            elif do_c.stride(-1) == 1 and D in (64, 128, 256):
                # S15b: Persistent strided 1-pass quant reading BLHD/BHLD `dO` directly into `do_fp8` (ZERO .contiguous()!)
                src_sb, src_sh, src_sl, _ = do_c.stride()
                dst_sb, dst_sh, dst_sl, _ = do_fp8.stride()
                BLOCK_L = 32
                n_tiles_l = triton.cdiv(L_q, BLOCK_L)
                n_progs_do = min(B * H * n_tiles_l, 512)
                ck_dos = (
                    "s15_do_strided",
                    dev.index,
                    do_c.dtype,
                    D,
                    bool(update_next_do),
                    bool(has_ds),
                    _s15_int_spec_tag(src_sb),
                    _s15_int_spec_tag(src_sh),
                    _s15_int_spec_tag(src_sl),
                    _s15_int_spec_tag(dst_sb),
                    _s15_int_spec_tag(dst_sh),
                    _s15_int_spec_tag(dst_sl),
                    _s15_int_spec_tag(B),
                    _s15_int_spec_tag(H),
                    _s15_int_spec_tag(L_q),
                    _s15_int_spec_tag(n_tiles_l),
                )
                _s15_fast_triton_launch(
                    _s15_fp8_do_delayed_quant_strided_kernel,
                    ck_dos,
                    (n_progs_do,),
                    (
                        do_c, amax_ring, qkv_sc, do_fp8, bwd_scales,
                        src_sb, src_sh, src_sl, dst_sb, dst_sh, dst_sl,
                        B, H, L_q, n_tiles_l, float(hr_do), sm_ds_coef,
                        S15_DS_HEADROOM, ds_lo_coef, ds_hi_coef,
                    ),
                    {"D": D, "BLOCK_L": BLOCK_L, "UPDATE_NEXT": bool(update_next_do), "HAS_DS": bool(has_ds),
                     "num_warps": 4},
                    dev,
                )
            else:
                do_m = do_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else do_c.contiguous()
                do_src = (do_m.transpose(1, 2) if q_is_blhd else do_m).reshape(-1)
                do_dst = (do_fp8.transpose(1, 2) if q_is_blhd else do_fp8).reshape(-1)
                N_do = int(do_src.numel())
                BLOCK_DO = 8192
                n_b_do = min(triton.cdiv(N_do, BLOCK_DO), 320)
                ck_do = ("s15_do_del", dev.index, do_src.dtype, bool(update_next_do), bool(has_ds), _s15_int_spec_tag(N_do))
                _s15_fast_triton_launch(
                    _s15_fp8_do_delayed_quant_kernel,
                    ck_do,
                    (n_b_do,),
                    (do_src, amax_ring, qkv_sc, do_dst, bwd_scales, N_do, float(hr_do), sm_ds_coef,
                     S15_DS_HEADROOM, ds_lo_coef, ds_hi_coef),
                    {"UPDATE_NEXT": bool(update_next_do), "BLOCK": BLOCK_DO, "HAS_DS": bool(has_ds), "num_warps": 8},
                    dev,
                )
        else:
            if do_c.stride() != q_fp8.stride():
                do_c = do_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else do_c.contiguous()
            do_fp8, bwd_scales = _quantize_do_fp8_fused(do_c, qkv_sc.narrow(0, 3, 1), sm_ds_coef)
            if seed_do_ring and amax_ring.numel() >= S15_RING_NUM_SITES * S15_RING_SLOTS:
                _s15_seed_ring_from_do_scales_kernel[(1,)](bwd_scales, amax_ring, num_warps=1)

        # 2. Native `cuDNN 9.26` Blackwell FP8 SDPA backward
        ds_amax = torch.empty((4,), device=dev, dtype=torch.float32) if has_ds else None
        dq_sdpa, dk_sdpa, dv_sdpa = _s15_cudnn_fp8_exec_bwd(
            q_fp8, k_fp8, v_fp8, o_c, do_fp8, stats_c, qkv_sc, bwd_scales, float(sm_scale), out_dtype,
            amax_out=ds_amax,
        )
        if has_ds:
            # record the observed dS coefficient for the next step's delayed scale_dP (#935 P1-1)
            _s15_fast_triton_launch(_s15_ds_observe_kernel, ("s15_ds_obs", dev.index), (1,),
                                    (ds_amax, bwd_scales, qkv_sc, amax_ring), {"num_warps": 1}, dev)
        del do_fp8, bwd_scales

        # 3. Convert [B, H, L, D] -> [B, L, H, D] view (ZERO copy!) & accumulate optional return_kv grads IN-PLACE!
        dq_blhd = dq_sdpa.transpose(1, 2)
        dk_blhd = dk_sdpa.transpose(1, 2)
        dv_blhd = dv_sdpa.transpose(1, 2)
        if has_dk_ext:
            dk_blhd.add_(dk_ext.to(dtype=out_dtype) if dk_ext.dtype != out_dtype else dk_ext)
        if has_dv_ext:
            dv_blhd.add_(dv_ext.to(dtype=out_dtype) if dv_ext.dtype != out_dtype else dv_ext)

        # 4. Persistent zero-atomic deterministic Q/K-Norm + 2D-RoPE + v0_resid backward:
        #    - Writes `dq_in`, `dk_in`, `dv_in` IN-PLACE into fresh contiguous `dq_blhd`/`dk_blhd`/`dv_blhd`
        #      (deletes 227–454 MiB peak VRAM + 3 allocator churns per block!).
        #    - Sets `SKIP_V=True` when `not has_v0` (0 V reads/writes!).
        qc = q_in if (q_in.dtype == out_dtype and q_in.is_contiguous()) else q_in.to(dtype=out_dtype).contiguous()
        kc = k_in if (k_in.dtype == out_dtype and k_in.is_contiguous()) else k_in.to(dtype=out_dtype).contiguous()
        vc = (v_in if (v_in.dtype == out_dtype and v_in.is_contiguous()) else v_in.to(dtype=out_dtype).contiguous()) if has_v0 else kc
        v0c = (v0 if (v0.dtype == out_dtype and v0.is_contiguous()) else v0.to(dtype=out_dtype).contiguous()) if has_v0 else kc
        qwc = (q_norm_w if q_norm_w.is_contiguous() else q_norm_w.contiguous()) if use_q_norm else qc
        kwc = (k_norm_w if k_norm_w.is_contiguous() else k_norm_w.contiguous()) if use_k_norm else kc
        vlc = (v_logit if (v_logit.dtype == torch.float32 and v_logit.is_contiguous()) else v_logit.float().contiguous()) if (has_v0 and has_v_lam) else qc
        rq = (rstd_q if (rstd_q.dtype == torch.float32 and rstd_q.is_contiguous()) else rstd_q.float().contiguous()) if use_q_norm else qc
        rk = (rstd_k if (rstd_k.dtype == torch.float32 and rstd_k.is_contiguous()) else rstd_k.float().contiguous()) if use_k_norm else kc
        cq = (cos_q if (cos_q.dtype == torch.float32 and cos_q.is_contiguous()) else cos_q.float().contiguous()) if use_rope else qc
        sq = (sin_q if (sin_q.dtype == torch.float32 and sin_q.is_contiguous()) else sin_q.float().contiguous()) if use_rope else qc
        ck = (cos_k if (cos_k.dtype == torch.float32 and cos_k.is_contiguous()) else cos_k.float().contiguous()) if use_rope else kc
        sk = (sin_k if (sin_k.dtype == torch.float32 and sin_k.is_contiguous()) else sin_k.float().contiguous()) if use_rope else kc
        ck, sk, batched_k_rope = _s15_norm_k_rope(ck, sk, use_rope, B, L_kv, int(n_prefix), half_d)
        dqo = dq_blhd if dq_blhd.stride(-1) == 1 else dq_blhd.contiguous()
        dko = dk_blhd if dk_blhd.stride(-1) == 1 else dk_blhd.contiguous()
        dvo = dv_blhd if dv_blhd.stride(-1) == 1 else dv_blhd.contiguous()

        dq_in = dqo if dqo.is_contiguous() else torch.empty_like(qc)
        dk_in = dko if dko.is_contiguous() else torch.empty_like(kc)
        skip_v = not bool(has_v0)
        if skip_v:
            dv_in = dvo if dvo.is_contiguous() else dvo.contiguous()
            dv0 = torch.empty((0,), device=dev, dtype=out_dtype)
        else:
            dv_in = dvo if dvo.is_contiguous() else torch.empty_like(vc)
            dv0 = torch.empty_like(v0c)

        h_chunk = 4 if (H % 4 == 0) else (2 if (H % 2 == 0) else 1)
        h_groups = H // h_chunk
        n_bhc = B * h_groups
        block_l = 32
        block_hd = 64
        n_tiles_q = _ceil_div(L_q, block_l)
        n_tiles_kv = _ceil_div(L_kv, block_l)
        n_ctas_q = min(n_tiles_q, max(1, _ceil_div(1024, n_bhc)))
        n_ctas_kv = min(n_tiles_kv, max(1, _ceil_div(512, n_bhc)))

        n_rows_q = n_bhc * n_ctas_q
        n_rows_k = n_bhc * n_ctas_kv
        n_rows_v = B * n_ctas_kv
        dqw_part = torch.empty((n_rows_q, D), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dkw_part = torch.empty((n_rows_k, D), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dvlam_part = torch.empty((n_rows_v, H), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32)

        ck_bwd = (
            "s15_bwd_prep_p", dev.index, qc.dtype, qwc.dtype, kwc.dtype,
            H, h_chunk, half_d, bool(use_q_norm), bool(use_k_norm), bool(use_rope),
            bool(has_v0), bool(has_v_lam), bool(skip_v), bool(batched_k_rope),
            _s15_int_spec_tag(dqo.stride(0)), _s15_int_spec_tag(dqo.stride(1)), _s15_int_spec_tag(dqo.stride(2)),
            _s15_int_spec_tag(dko.stride(0)), _s15_int_spec_tag(dko.stride(1)), _s15_int_spec_tag(dko.stride(2)),
            _s15_int_spec_tag(dvo.stride(0)), _s15_int_spec_tag(dvo.stride(1)), _s15_int_spec_tag(dvo.stride(2)),
            _s15_int_spec_tag(L_q), _s15_int_spec_tag(L_kv), _s15_int_spec_tag(int(n_prefix)),
            _s15_int_spec_tag(n_tiles_q), _s15_int_spec_tag(n_tiles_kv),
            _s15_int_spec_tag(n_ctas_q), _s15_int_spec_tag(n_ctas_kv),
        )
        r_args_b = (
            qc, kc, vc, v0c, qwc, kwc, vlc, rq, rk,
            cq, sq, ck, sk,
            dqo, dko, dvo,
            dq_in, dk_in, dv_in, dv0,
            dqw_part, dkw_part, dvlam_part,
            dqo.stride(0), dqo.stride(1), dqo.stride(2),
            dko.stride(0), dko.stride(1), dko.stride(2),
            dvo.stride(0), dvo.stride(1), dvo.stride(2),
            int(L_q), int(L_kv), int(n_prefix),
            int(n_tiles_q), int(n_tiles_kv), int(n_ctas_q), int(n_ctas_kv),
        )
        c_kw_b = {
            "H": H, "H_CHUNK": h_chunk, "HALF_D": half_d,
            "USE_Q_NORM": bool(use_q_norm), "USE_K_NORM": bool(use_k_norm), "USE_ROPE": bool(use_rope),
            "HAS_V0": bool(has_v0), "HAS_V_LAM": bool(has_v_lam), "SKIP_V": bool(skip_v), "BATCHED_K_ROPE": bool(batched_k_rope),
            "BLOCK_L": block_l, "BLOCK_HD": block_hd, "num_warps": 4, "num_stages": 2,
        }
        _s15_fast_triton_launch(
            _s15_fa3d_qkv_prep_bwd_kernel, ck_bwd, (n_ctas_q + n_ctas_kv, n_bhc), r_args_b, c_kw_b, dev
        )

        # 5. Single 3-CTA 2D-tiled deterministic reduction for `(dqw, dkw, dv_lam)` (L2-resident, < 5 us!)
        dqw = torch.empty((D,), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dkw = torch.empty((D,), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dv_lam = torch.empty((H,), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32)
        if use_q_norm or use_k_norm or (has_v0 and has_v_lam):
            block_h = max(16, 1 << (H - 1).bit_length())
            block_r = 32
            ck_red = (
                "s15_red_bwd2", dev.index, D, H, block_h, block_r,
                bool(use_q_norm), bool(use_k_norm), bool(has_v0 and has_v_lam),
                _s15_int_spec_tag(n_rows_q), _s15_int_spec_tag(n_rows_k), _s15_int_spec_tag(n_rows_v),
            )
            _s15_fast_triton_launch(
                _s15_reduce_bwd_parts_kernel,
                ck_red,
                (3,),
                (dqw_part, dkw_part, dvlam_part, dqw, dkw, dv_lam, int(n_rows_q), int(n_rows_k), int(n_rows_v)),
                {
                    "D": D, "H": H, "BLOCK_H": block_h, "BLOCK_R": block_r,
                    "USE_Q_NORM": bool(use_q_norm), "USE_K_NORM": bool(use_k_norm),
                    "HAS_V_LAM": bool(has_v0 and has_v_lam), "num_warps": 8,
                },
                dev,
            )
        return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam

    # Pure analytical PyTorch fallback (CPU / non-Blackwell unit tests; zero nested autograd!)
    def _rot_pt_b(t: torch.Tensor, c: torch.Tensor, s: torch.Tensor, inv: bool = False) -> torch.Tensor:
        pre = t[:, :n_prefix] if n_prefix > 0 else None
        p = t[:, n_prefix:] if n_prefix > 0 else t
        p1, p2 = p[..., :half_d], p[..., half_d:]
        nb = c.shape[0] if c.ndim == 3 else 1  # 3D per-batch AsymKV-TopK K tables (#915 P0)
        c4 = c.float().reshape(nb, p.shape[1], 1, half_d)
        s4 = s.float().reshape(nb, p.shape[1], 1, half_d)
        if not inv:
            pr = torch.cat([p1 * c4 - p2 * s4, p1 * s4 + p2 * c4], dim=-1)
        else:
            pr = torch.cat([p1 * c4 + p2 * s4, -p1 * s4 + p2 * c4], dim=-1)
        return torch.cat([pre, pr], dim=1) if pre is not None else pr

    qt = q_in.float()
    kt = k_in.float()
    vt = v_in.float()
    xh_q = qt * rstd_q.float().view(B, L_q, H, 1) if use_q_norm else qt
    qf = xh_q * q_norm_w.float().view(1, 1, 1, D) if use_q_norm else qt
    xh_k = kt * rstd_k.float().view(B, L_kv, H, 1) if use_k_norm else kt
    kf = xh_k * k_norm_w.float().view(1, 1, 1, D) if use_k_norm else kt
    if use_rope:
        qf = _rot_pt_b(qf, cos_q, sin_q, inv=False)
        kf = _rot_pt_b(kf, cos_k, sin_k, inv=False)
    if has_v0:
        lam = torch.sigmoid(v_logit.float()).view(1, 1, H, 1) if has_v_lam else 0.5
        vf = (1.0 - lam) * vt + lam * v0.float()
    else:
        lam = 0.5
        vf = vt

    # #935-6d: the fallback forward feeds SDPA `qf/kf/vf.to(out_dtype)` -> differentiate those same rounded operands
    Q_b, K_b, V_b = (t_.to(dtype=out_dtype).float().transpose(1, 2) for t_ in (qf, kf, vf))
    S_b = torch.matmul(Q_b, K_b.transpose(-1, -2)) * float(sm_scale)
    P_b = torch.softmax(S_b, dim=-1)
    O_b = torch.matmul(P_b, V_b)
    dO_b = do.float()
    dV_b = torch.matmul(P_b.transpose(-1, -2), dO_b)
    dP_b = torch.matmul(dO_b, V_b.transpose(-1, -2))
    D_s = (dO_b * O_b).sum(dim=-1, keepdim=True)
    dS_b = P_b * (dP_b - D_s) * float(sm_scale)
    dQ_b = torch.matmul(dS_b, K_b)
    dK_b = torch.matmul(dS_b.transpose(-1, -2), Q_b)

    dq_y = dQ_b.transpose(1, 2)
    dk_y = dK_b.transpose(1, 2) + (dk_ext.float() if has_dk_ext else 0.0)
    dv_y = dV_b.transpose(1, 2) + (dv_ext.float() if has_dv_ext else 0.0)

    if use_rope:
        dq_n = _rot_pt_b(dq_y, cos_q, sin_q, inv=True)
        dk_n = _rot_pt_b(dk_y, cos_k, sin_k, inv=True)
    else:
        dq_n, dk_n = dq_y, dk_y

    if use_q_norm:
        dqw = (dq_n * xh_q).sum(dim=(0, 1, 2))
        u_q = dq_n * q_norm_w.float().view(1, 1, 1, D)
        c_q = (u_q * xh_q).mean(dim=-1, keepdim=True)
        dq_in = (rstd_q.float().view(B, L_q, H, 1) * (u_q - xh_q * c_q)).to(dtype=out_dtype)
    else:
        dqw = torch.empty((0,), device=dev, dtype=torch.float32)
        dq_in = dq_n.to(dtype=out_dtype)

    if use_k_norm:
        dkw = (dk_n * xh_k).sum(dim=(0, 1, 2))
        u_k = dk_n * k_norm_w.float().view(1, 1, 1, D)
        c_k = (u_k * xh_k).mean(dim=-1, keepdim=True)
        dk_in = (rstd_k.float().view(B, L_kv, H, 1) * (u_k - xh_k * c_k)).to(dtype=out_dtype)
    else:
        dkw = torch.empty((0,), device=dev, dtype=torch.float32)
        dk_in = dk_n.to(dtype=out_dtype)

    if has_v0:
        dv_in = ((1.0 - lam) * dv_y).to(dtype=out_dtype)
        dv0 = (lam * dv_y).to(dtype=out_dtype)
        if has_v_lam:
            lam_1d = torch.sigmoid(v_logit.float())
            dv_lam = (dv_y * (v0.float() - vt)).sum(dim=(0, 1, 3)) * lam_1d * (1.0 - lam_1d)
        else:
            dv_lam = torch.empty((0,), device=dev, dtype=torch.float32)
    else:
        dv_in = dv_y.to(dtype=out_dtype)
        dv0 = torch.empty((0,), device=dev, dtype=out_dtype)
        dv_lam = torch.empty((0,), device=dev, dtype=torch.float32)
    # #981-6: contiguous BLHD exactly like `register_fake` (the transposed SDPA grads were (768,128,384,1)-strided)
    return dq_in.contiguous(), dk_in.contiguous(), dv_in.contiguous(), dv0.contiguous(), dqw, dkw, dv_lam


@_s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1.register_fake
def _(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    rstd_q: torch.Tensor, rstd_k: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    q_fp8: torch.Tensor, k_fp8: torch.Tensor, v_fp8: torch.Tensor,
    o: torch.Tensor, do: torch.Tensor, dk_ext: torch.Tensor, dv_ext: torch.Tensor,
    stats: torch.Tensor, qkv_scales: torch.Tensor, amax_ring: torch.Tensor,
    sm_scale: float, ds_scale_coef: float, hr_do: float, n_prefix: int,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    has_dk_ext: bool, has_dv_ext: bool, use_delayed_do: bool, seed_do_ring: bool, update_next_do: bool,
):
    B, L_q, H, D = q_in.shape
    L_kv = k_in.shape[1]
    dev = q_in.device
    out_dt = o.dtype if o.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    dq_in = torch.empty((B, L_q, H, D), device=dev, dtype=out_dt)
    dk_in = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt)
    dv_in = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt)
    dv0 = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt) if has_v0 else torch.empty((0,), device=dev, dtype=out_dt)
    dqw = torch.empty((D,), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    dkw = torch.empty((D,), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    dv_lam = torch.empty((H,), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32)
    return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam


def _s15_bwd_autocast_cuda(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    rstd_q: torch.Tensor, rstd_k: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    q_fp8: torch.Tensor, k_fp8: torch.Tensor, v_fp8: torch.Tensor,
    o: torch.Tensor, do: torch.Tensor, dk_ext: torch.Tensor, dv_ext: torch.Tensor,
    stats: torch.Tensor, qkv_scales: torch.Tensor, amax_ring: torch.Tensor,
    sm_scale: float, ds_scale_coef: float, hr_do: float, n_prefix: int,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    has_dk_ext: bool, has_dv_ext: bool, use_delayed_do: bool, seed_do_ring: bool, update_next_do: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1(
            _cast_cuda_autocast_fp(q_in, dt),
            _cast_cuda_autocast_fp(k_in, dt),
            _cast_cuda_autocast_fp(v_in, dt),
            _cast_cuda_autocast_fp(v0, dt) if has_v0 else v0,
            q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k,
            cos_q, sin_q, cos_k, sin_k,
            q_fp8, k_fp8, v_fp8,
            _cast_cuda_autocast_fp(o, dt),
            _cast_cuda_autocast_fp(do, dt),
            _cast_cuda_autocast_fp(dk_ext, dt) if has_dk_ext else dk_ext,
            _cast_cuda_autocast_fp(dv_ext, dt) if has_dv_ext else dv_ext,
            stats, qkv_scales, amax_ring,
            sm_scale, ds_scale_coef, hr_do, n_prefix,
            use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
            has_dk_ext, has_dv_ext, use_delayed_do, seed_do_ring, update_next_do,
        )


_GB300_LAB_S15_AUTOCAST_LIB.impl("s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1", _s15_bwd_autocast_cuda, "AutocastCUDA")


# =============================================================================
# 3. Autograd Function & Direct Public Functional API
# =============================================================================


class _S15FA3DFusedFP8SDPAFn(torch.autograd.Function):
    """End-to-end `Q/K-Norm + 2D-RoPE + v0_resid -> Direct FP8 E4M3 -> cuDNN 9.26 FP8 SDPA` autograd."""

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v0: torch.Tensor | None,
        q_norm_w: torch.Tensor | None,
        k_norm_w: torch.Tensor | None,
        v_logit: torch.Tensor | None,
        cos_q: torch.Tensor | None,
        sin_q: torch.Tensor | None,
        cos_k: torch.Tensor | None,
        sin_k: torch.Tensor | None,
        amax_ring: torch.Tensor | None,
        eps: float,
        sm_scale: float,
        ds_scale_coef: float,
        n_prefix: int,
        out_bhld: bool,
        return_kv: bool,
        use_delayed_amax: bool,
        headrooms: tuple[float, float, float, float],
        need_bwd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        dev = q.device
        empty_f = q.new_empty((0,))
        empty_f32 = torch.empty((0,), device=dev, dtype=torch.float32)
        empty_i32 = torch.empty((0,), device=dev, dtype=torch.int32)

        use_q_norm = q_norm_w is not None
        use_k_norm = k_norm_w is not None
        use_rope = (cos_q is not None) and (sin_q is not None)
        ck_eff = cos_k if cos_k is not None else cos_q
        sk_eff = sin_k if sin_k is not None else sin_q
        has_v0 = v0 is not None
        has_v_lam = has_v0 and (v_logit is not None)

        # `[P1-1]` Strict `need_bwd` guard: `torch.no_grad()`/eval NEVER mutates `amax_ring`!
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)
        recomp = _is_checkpoint_recomputing()
        qkv_mask = (1 << S15_SITE_Q) | (1 << S15_SITE_K) | (1 << S15_SITE_V)
        qkv_seeded = bool(delayed and amax_ring is not None and _is_s15_ring_seeded(amax_ring, qkv_mask))
        replay_exact = bool(recomp and delayed and amax_ring is not None and _s15_last_fwd_exact(amax_ring))
        use_delayed_fast = bool(delayed and qkv_seeded and (not replay_exact))
        empty_shape = bool(q.shape[0] == 0 or q.shape[1] == 0 or q.shape[2] == 0 or k.shape[1] == 0)
        seed_ring_from_exact = bool(delayed and (not qkv_seeded) and (not recomp) and (not empty_shape))
        update_next = bool(use_delayed_fast and (not recomp))

        ring_arg = amax_ring if (amax_ring is not None and delayed) else empty_i32
        rotate_ring = bool(delayed and qkv_seeded and (not recomp))
        with torch.amp.autocast("cuda", enabled=False):
            o, stats, q_fp8, k_fp8, v_fp8, qkv_scales, rstd_q, rstd_k, k_ret, v_ret = (
                _s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1(
                    q, k, v,
                    v0 if has_v0 else empty_f,
                    q_norm_w if use_q_norm else empty_f32,
                    k_norm_w if use_k_norm else empty_f32,
                    v_logit if has_v_lam else empty_f32,
                    cos_q if use_rope else empty_f32,
                    sin_q if use_rope else empty_f32,
                    ck_eff if use_rope else empty_f32,
                    sk_eff if use_rope else empty_f32,
                    ring_arg,
                    float(eps),
                    float(sm_scale),
                    int(n_prefix),
                    float(headrooms[S15_SITE_Q]),
                    float(headrooms[S15_SITE_K]),
                    float(headrooms[S15_SITE_V]),
                    use_q_norm,
                    use_k_norm,
                    use_rope,
                    has_v0,
                    has_v_lam,
                    bool(out_bhld),
                    bool(return_kv),
                    rotate_ring,
                    use_delayed_fast,
                    seed_ring_from_exact,
                    update_next,
                    bool(need_bwd),
                )
            )
            # NOTE: the host seeded-mask / last-branch bookkeeping happens in `s15_fa3d_qkv_prep_fp8_sdpa` OUTSIDE
            # this autograd.Function (Dynamo forbids global-dict side effects inside the HOP, #1053-1)

        if need_bwd:
            ctx.save_for_backward(
                q, k, v,
                v0 if has_v0 else empty_f,
                q_norm_w if use_q_norm else empty_f32,
                k_norm_w if use_k_norm else empty_f32,
                v_logit if has_v_lam else empty_f32,
                rstd_q, rstd_k,
                cos_q if use_rope else empty_f32,
                sin_q if use_rope else empty_f32,
                ck_eff if use_rope else empty_f32,
                sk_eff if use_rope else empty_f32,
                q_fp8, k_fp8, v_fp8, o, stats, qkv_scales,
            )
            ctx.amax_ring = amax_ring if delayed else None
            ctx.meta = (
                float(sm_scale),
                float(ds_scale_coef),
                float(headrooms[S15_SITE_DO]),
                int(n_prefix),
                use_q_norm,
                use_k_norm,
                use_rope,
                has_v0,
                has_v_lam,
                bool(delayed),
                q.dtype,
                k.dtype,
                v.dtype,
                v0.dtype if has_v0 and v0 is not None else v.dtype,
                q_norm_w.dtype if use_q_norm and q_norm_w is not None else torch.float32,
                k_norm_w.dtype if use_k_norm and k_norm_w is not None else torch.float32,
                v_logit.dtype if has_v_lam and v_logit is not None else torch.float32,
            )
        return o, k_ret, v_ret

    @staticmethod
    def backward(
        ctx: Any,
        grad_o: torch.Tensor | None,
        grad_k_ret: torch.Tensor | None,
        grad_v_ret: torch.Tensor | None,
    ):
        if grad_o is None and grad_k_ret is None and grad_v_ret is None:
            return (None,) * 21
        need_any = any(ctx.needs_input_grad[i] for i in range(7))
        if not need_any:
            return (None,) * 21

        (
            q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
            rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
            q_fp8, k_fp8, v_fp8, o, stats, qkv_scales,
        ) = ctx.saved_tensors
        (
            sm_scale, ds_scale_coef, hr_do, n_prefix,
            use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam, delayed,
            q_dt, k_dt, v_dt, v0_dt, qw_dt, kw_dt, vl_dt,
        ) = ctx.meta
        amax_ring = ctx.amax_ring

        dev = q_in.device
        empty_f = q_in.new_empty((0,))
        empty_i32 = torch.empty((0,), device=dev, dtype=torch.int32)
        do_eff = grad_o if grad_o is not None else torch.zeros_like(o)
        has_dk_ext = (grad_k_ret is not None) and (grad_k_ret.numel() > 0)
        has_dv_ext = (grad_v_ret is not None) and (grad_v_ret.numel() > 0)

        do_mask = 1 << S15_SITE_DO
        do_seeded = bool(delayed and amax_ring is not None and _is_s15_ring_seeded(amax_ring, do_mask))
        use_delayed_do = bool(delayed and do_seeded)
        empty_bwd = bool(q_in.shape[0] == 0 or q_in.shape[1] == 0 or q_in.shape[2] == 0 or k_in.shape[1] == 0)
        seed_do_ring = bool(delayed and (not do_seeded) and (not empty_bwd))  # empty bwd seeds nothing (#1119-1)
        update_next_do = bool(use_delayed_do)
        ring_arg = amax_ring if (amax_ring is not None and delayed) else empty_i32

        with torch.amp.autocast("cuda", enabled=False):
            dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam = _s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1(
                q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
                rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
                q_fp8, k_fp8, v_fp8, o, do_eff,
                grad_k_ret if has_dk_ext else empty_f,
                grad_v_ret if has_dv_ext else empty_f,
                stats, qkv_scales, ring_arg,
                sm_scale, ds_scale_coef, hr_do, n_prefix,
                use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
                has_dk_ext, has_dv_ext, use_delayed_do, seed_do_ring, update_next_do,
            )
            if seed_do_ring and amax_ring is not None:
                _mark_s15_ring_seeded(amax_ring, do_mask)

        g_q = (dq_in.to(dtype=q_dt) if dq_in.dtype != q_dt else dq_in) if ctx.needs_input_grad[0] else None
        g_k = (dk_in.to(dtype=k_dt) if dk_in.dtype != k_dt else dk_in) if ctx.needs_input_grad[1] else None
        g_v = (dv_in.to(dtype=v_dt) if dv_in.dtype != v_dt else dv_in) if ctx.needs_input_grad[2] else None
        g_v0 = (dv0.to(dtype=v0_dt) if dv0.dtype != v0_dt else dv0) if (has_v0 and ctx.needs_input_grad[3]) else None
        g_qw = (dqw.to(dtype=qw_dt) if dqw.dtype != qw_dt else dqw) if (use_q_norm and ctx.needs_input_grad[4]) else None
        g_kw = (dkw.to(dtype=kw_dt) if dkw.dtype != kw_dt else dkw) if (use_k_norm and ctx.needs_input_grad[5]) else None
        g_vl = (dv_lam.to(dtype=vl_dt) if dv_lam.dtype != vl_dt else dv_lam) if (has_v_lam and ctx.needs_input_grad[6]) else None
        return (g_q, g_k, g_v, g_v0, g_qw, g_kw, g_vl) + (None,) * 14


def s15_fa3d_qkv_prep_fp8_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_norm_w: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    cos_q: torch.Tensor | None = None,
    sin_q: torch.Tensor | None = None,
    cos_k: torch.Tensor | None = None,
    sin_k: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    amax_ring: torch.Tensor | None = None,
    eps: float = 1e-6,
    sm_scale: float | None = None,
    ds_scale_coef: float = 0.25,
    n_prefix_tokens: int = 0,
    out_bhld: bool = False,
    return_kv: bool = False,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, float, float, float] = DEFAULT_S15_HEADROOMS,
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Execute fused `Q/K-Norm + 2D-RoPE + v0_resid -> Direct FP8 E4M3 -> cuDNN 9.26 FP8 SDPA` (`S15`)."""
    D = int(q.shape[-1])
    scale = (1.0 / math.sqrt(float(D))) if sm_scale is None else float(sm_scale)
    if return_kv and q.ndim == 4 and k.ndim == 4 and int(q.shape[1]) == 0 and int(k.shape[1]) > 0:
        # #935-6c: the empty-query fast exit cannot produce the prepped K/V (nor route their grads) -> refuse loudly
        raise ValueError("s15_fa3d_qkv_prep_fp8_sdpa: return_kv=True with L_q == 0 and L_kv > 0 is unsupported")
    target_dtype = _resolve_cuda_compute_dtype(q)
    if target_dtype not in (torch.bfloat16, torch.float16):
        target_dtype = torch.bfloat16
    ac = q.is_cuda and torch.is_autocast_enabled("cuda")
    q_in = q.to(dtype=target_dtype) if (ac and q.dtype != target_dtype) else q
    k_in = k.to(dtype=target_dtype) if (ac and k.dtype != target_dtype) else k
    v_in = v.to(dtype=target_dtype) if (ac and v.dtype != target_dtype) else v
    v0_in = (
        (v0_resid.to(dtype=target_dtype) if (ac and v0_resid.dtype != target_dtype) else v0_resid)
        if v0_resid is not None
        else None
    )
    v_logit: torch.Tensor | None = None
    if v0_in is not None and v_resid_lambda is not None:
        H_kv = int(k_in.shape[2])
        if isinstance(v_resid_lambda, torch.Tensor):
            lf = v_resid_lambda.float()
            if lf.ndim == 0:
                v_logit = lf.expand(H_kv)
            elif lf.ndim == 1:
                if lf.shape[0] == H_kv:
                    v_logit = lf
                elif lf.shape[0] == 1:
                    v_logit = lf.expand(H_kv)
                else:
                    raise ValueError(f"v_resid_lambda 1D length {lf.shape[0]} must be 1 or H_kv={H_kv}")
            else:
                raise ValueError(f"Expected 0D or 1D v_resid_lambda, got shape {tuple(lf.shape)}")
        else:
            # Match `second_opt.vos.attention_3d` 1:1: float `v_resid_lambda` is a logit (`lam = sigmoid(logit)`).
            f_logit = float(v_resid_lambda)
            if f_logit != 0.0:
                v_logit = torch.full((H_kv,), f_logit, device=q_in.device, dtype=torch.float32)

    need_bwd = bool(
        torch.is_grad_enabled()
        and any(
            t is not None and t.requires_grad
            for t in (q_in, k_in, v_in, v0_in, q_norm_w, k_norm_w, v_logit)
        )
    )
    hr = tuple(float(h) for h in headrooms)
    if len(hr) != S15_RING_NUM_SITES:
        raise ValueError(f"Expected {S15_RING_NUM_SITES} S15 headrooms, got {len(hr)}")
    if amax_ring is not None and (
        amax_ring.dtype != torch.int32 or amax_ring.numel() < S15_RING_NUM_SITES * S15_RING_SLOTS
        or not amax_ring.is_contiguous()
    ):
        # #981 P1-6: an undersized ring was skipped by the seeding kernels yet marked seeded on the host,
        # sending step 1 down the delayed path against an all-zero ring (and OOB slot reads).
        raise ValueError(f"amax_ring must be a contiguous int32 tensor with >= {S15_RING_NUM_SITES * S15_RING_SLOTS} "
                         f"elements (create_s15_amax_ring); got {tuple(amax_ring.shape)} {amax_ring.dtype}")

    # Avoid duplicate tensor inputs to `autograd.Function.apply` (Dynamo fullgraph compatibility on dense FA3D!)
    cos_k_arg = None if (cos_k is cos_q) else cos_k
    sin_k_arg = None if (sin_k is sin_q) else sin_k

    qkv_mask = (1 << S15_SITE_Q) | (1 << S15_SITE_K) | (1 << S15_SITE_V)
    delayed_w = bool(use_delayed_amax and amax_ring is not None and need_bwd)
    recomp_w = _is_checkpoint_recomputing()
    empty_w = bool(q_in.shape[0] == 0 or q_in.shape[1] == 0 or q_in.shape[2] == 0 or k_in.shape[1] == 0)
    exact_now = bool(delayed_w and (not recomp_w) and (not _is_s15_ring_seeded(amax_ring, qkv_mask)))
    o, k_ret, v_ret = _S15FA3DFusedFP8SDPAFn.apply(
        q_in, k_in, v_in, v0_in, q_norm_w, k_norm_w, v_logit,
        cos_q, sin_q, cos_k_arg, sin_k_arg, amax_ring,
        float(eps), scale, float(ds_scale_coef), int(n_prefix_tokens),
        bool(out_bhld), bool(return_kv), bool(use_delayed_amax), hr, need_bwd,
    )
    if delayed_w and (not recomp_w) and (not empty_w) and _s15_last_fwd_exact(amax_ring) != exact_now:
        _s15_set_last_fwd_exact(amax_ring, exact_now)  # #935-5: a checkpoint replay must reuse this branch
    if exact_now and (not empty_w):
        # the forward just ran the exact seeding kernels -> mark (empty shapes seed nothing, #1053-2)
        _mark_s15_ring_seeded(amax_ring, qkv_mask)
    if return_kv:
        return o, (k_ret, v_ret)
    return o


# =============================================================================
# 4. Drop-In Composable Patcher / Toggles / Ring Reset / Clean Unpatch
# =============================================================================


def _can_use_s15_on_fa3d(
    mod: FlashAttention3D,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    v0_resid: torch.Tensor | None,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
) -> bool:
    """Strict static-shape + cooldown + Blackwell guard for `S15` fused QKV-prep->FP8 SDPA."""
    if not bool(getattr(mod, "s15_fp8_sdpa_active", True)):
        return False
    if getattr(mod, "backend", None) == "pytorch":  # #935-3: an explicit eager-PyTorch backend request wins
        return False
    if hasattr(mod, "use_fp8_sdpa") and not bool(getattr(mod, "use_fp8_sdpa")):
        return False
    if hasattr(mod, "cudnn_fp8_attn_active") and not bool(getattr(mod, "cudnn_fp8_attn_active")):
        return False
    wo = getattr(mod, "wo", None)
    if isinstance(wo, FP8Linear) and not wo.fp8_enabled:
        return False
    if not mod.training or not q.is_cuda:
        return False
    if attn_mask is not None or is_causal or getattr(mod, "enable_gqa", False):
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    B, L_q, H_q, D = q.shape
    if D != 128 or k.shape[0] != B or k.shape[2] != H_q or k.shape[3] != D or v.shape != k.shape:
        return False
    L_kv = int(k.shape[1])
    static_ls: frozenset[int] = getattr(mod, "_s15_static_ls", STATIC_TRAIN_LS)
    static_kv_ls: frozenset[int] = getattr(mod, "_s15_static_kv_ls", STATIC_ASYM_KV_LS)
    if L_q not in static_ls or (L_kv != L_q and L_kv not in static_kv_ls):
        return False
    if v0_resid is not None and v0_resid.shape != v.shape:
        return False
    eff_dt = _resolve_cuda_compute_dtype(q)
    if eff_dt not in (torch.bfloat16, torch.float16):
        return False
    return is_cudnn_fp8_sdpa_available(q.device)


def _s15_asym_forward_from_qkv(
    self: FusedAsymKVFlashAttention3D,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    B: int,
    L_q: int,
    thw: tuple[int, int, int],
    kv_hw: tuple[int, int],
    is_5d: bool,
    n_prefix_tokens: int = 0,
    return_kv: bool = False,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    bhld_wo_fn: Any = None,
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """`S15` fused `FusedAsymKVFlashAttention3D._forward_from_asym_qkv` (ZERO BF16 `Q/K/V` round-trip!)."""
    if _can_use_s15_on_fa3d(self, q, k, v, v0_resid=v0_resid, attn_mask=None, is_causal=False):
        cos_q = sin_q = cos_k = sin_k = None
        if self.use_3d_rope:
            cos_q, sin_q = self._get_rope(thw, q.device, t_offset=0)
            cos_k, sin_k = self._get_asym_kv_rope(thw, kv_hw, q.device)
        use_delayed = bool(getattr(self, "_s15_use_delayed_amax", True))
        ring = _s15_get_or_init_ring(self, q.device) if use_delayed else None
        res = s15_fa3d_qkv_prep_fp8_sdpa(
            q, k, v,
            q_norm_w=self.q_norm_w if self.use_qk_norm else None,
            k_norm_w=self.k_norm_w if self.use_qk_norm else None,
            cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
            v0_resid=v0_resid, v_resid_lambda=v_resid_lambda,
            amax_ring=ring,
            eps=float(self.rms_norm_eps),
            ds_scale_coef=float(getattr(self, "_s15_ds_scale_coef", 0.25)),
            n_prefix_tokens=int(n_prefix_tokens),
            out_bhld=bool(getattr(self, "_prefer_bhld_prep", False)),
            return_kv=bool(return_kv),
            use_delayed_amax=use_delayed,
            headrooms=tuple(getattr(self, "_s15_headrooms", DEFAULT_S15_HEADROOMS)),
        )
        if return_kv:
            attn_out, kv_ret = res
        else:
            attn_out, kv_ret = res, None
        if bhld_wo_fn is not None and self.wo is not None:
            out = bhld_wo_fn(attn_out)
        else:
            out = self._run_out_proj(attn_out, B, L_q)
        if is_5d:
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.view(B, thw[0], thw[1], thw[2], out_dim)
        if return_kv:
            assert kv_ret is not None
            return out, kv_ret
        return out

    orig_fn = getattr(self, "_orig_s15_forward_from_asym_qkv")
    extra_kw = {"bhld_wo_fn": bhld_wo_fn} if bhld_wo_fn is not None else {}
    return orig_fn(
        q, k, v,
        B=B, L_q=L_q, thw=thw, kv_hw=kv_hw, is_5d=is_5d,
        n_prefix_tokens=n_prefix_tokens, return_kv=return_kv,
        v0_resid=v0_resid, v_resid_lambda=v_resid_lambda,
        **extra_kw,
    )


def _s15_generic_forward_from_qkv(
    self: FlashAttention3D,
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    *,
    B: int,
    L: int,
    thw: tuple[int, int, int] | None,
    is_5d: bool,
    is_causal: bool | None = None,
    attn_mask: torch.Tensor | None = None,
    n_prefix_tokens: int = 0,
    return_kv: bool = False,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    kv_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    bhld_wo_fn: Any = None,
    salience_map: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """`S15` fused `FlashAttention3D._forward_from_qkv` supporting BOTH 3D `[B,L,C]` (native `1716a62`/`eda7b58`)
    and 4D `[B,L,H,D]` (`FusedPrepFlashAttention3D`) callers, dense AND native `asym_kv_pool=True` + `bhld_wo_fn`!"""
    is_4d = (q_in.ndim == 4)
    L_kv = int(k_in.shape[1])
    q4 = q_in if is_4d else q_in.view(B, L, self.n_heads, self.head_dim)
    k4 = k_in if is_4d else k_in.view(B, L_kv, self.n_kv_heads, self.head_dim)
    v4 = v_in if is_4d else v_in.view(B, L_kv, self.n_kv_heads, self.head_dim)
    causal_flag = (self.is_causal if is_causal is None else bool(is_causal)) and (attn_mask is None) and (L == L_kv)
    rope_ok = (not self.use_3d_rope) or (L == L_kv) or (kv_cos_sin is not None)

    if rope_ok and _can_use_s15_on_fa3d(
        self, q4, k4, v4, v0_resid=v0_resid, attn_mask=attn_mask, is_causal=causal_flag
    ):
        cos_q = sin_q = cos_k = sin_k = None
        if self.use_3d_rope:
            assert thw is not None
            cos_q, sin_q = self._get_rope(thw, q4.device, t_offset=0)
            if kv_cos_sin is not None:
                cos_k, sin_k = kv_cos_sin
            else:
                cos_k, sin_k = cos_q, sin_q
        use_delayed = bool(getattr(self, "_s15_use_delayed_amax", True))
        ring = _s15_get_or_init_ring(self, q4.device) if use_delayed else None
        res = s15_fa3d_qkv_prep_fp8_sdpa(
            q4, k4, v4,
            q_norm_w=self.q_norm_w if self.use_qk_norm else None,
            k_norm_w=self.k_norm_w if self.use_qk_norm else None,
            cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
            v0_resid=v0_resid, v_resid_lambda=v_resid_lambda,
            amax_ring=ring,
            eps=float(self.rms_norm_eps),
            ds_scale_coef=float(getattr(self, "_s15_ds_scale_coef", 0.25)),
            n_prefix_tokens=int(n_prefix_tokens),
            out_bhld=bool(getattr(self, "_prefer_bhld_prep", False)),
            return_kv=bool(return_kv),
            use_delayed_amax=use_delayed,
            headrooms=tuple(getattr(self, "_s15_headrooms", DEFAULT_S15_HEADROOMS)),
        )
        if return_kv:
            attn_out, kv_ret = res
        else:
            attn_out, kv_ret = res, None
        if bhld_wo_fn is not None and self.wo is not None:
            out = bhld_wo_fn(attn_out)
        elif hasattr(self, "_run_out_proj"):
            out = self._run_out_proj(attn_out, B, L)
        else:
            out = attn_out.transpose(1, 2).reshape(B, L, self.d_attn)
            if self.wo is not None:
                out = self.wo(out)
        if is_5d:
            assert thw is not None
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.view(B, thw[0], thw[1], thw[2], out_dim)
        if return_kv:
            assert kv_ret is not None
            return out, kv_ret
        return out

    extra_kw: dict[str, Any] = {"bhld_wo_fn": bhld_wo_fn} if bhld_wo_fn is not None else {}
    if salience_map is not None:
        extra_kw["salience_map"] = salience_map
    if not is_4d and isinstance(self, FusedPrepFlashAttention3D):
        return FlashAttention3D._forward_from_qkv(
            self, q_in, k_in, v_in,
            B=B, L=L, thw=thw, is_5d=is_5d, is_causal=is_causal,
            attn_mask=attn_mask, n_prefix_tokens=n_prefix_tokens,
            return_kv=return_kv, v0_resid=v0_resid, v_resid_lambda=v_resid_lambda,
            kv_cos_sin=kv_cos_sin, **extra_kw,
        )
    orig_fn = getattr(self, "_orig_s15_forward_from_qkv")
    if is_4d and kv_cos_sin is None:
        return orig_fn(
            q_in, k_in, v_in,
            B=B, L=L, thw=thw, is_5d=is_5d, is_causal=is_causal,
            attn_mask=attn_mask, n_prefix_tokens=n_prefix_tokens,
            return_kv=return_kv, v0_resid=v0_resid, v_resid_lambda=v_resid_lambda,
            **extra_kw,
        )
    return orig_fn(
        q_in, k_in, v_in,
        B=B, L=L, thw=thw, is_5d=is_5d, is_causal=is_causal,
        attn_mask=attn_mask, n_prefix_tokens=n_prefix_tokens,
        return_kv=return_kv, v0_resid=v0_resid, v_resid_lambda=v_resid_lambda,
        kv_cos_sin=kv_cos_sin, **extra_kw,
    )


_S15_ATTR_MISSING = object()
_S15_MANAGED_ATTRS: tuple[str, ...] = (
    "_s15_static_ls",
    "_s15_static_kv_ls",
    "_s15_use_delayed_amax",
    "_s15_headrooms",
    "_s15_ds_scale_coef",
    "s15_fp8_sdpa_active",
)


def patch_fa3d_fused_fp8_sdpa(
    model: nn.Module,
    *,
    static_train_ls: frozenset[int] | set[int] | tuple[int, ...] = S15_STATIC_TRAIN_LS,
    static_kv_ls: frozenset[int] | set[int] | tuple[int, ...] = S15_STATIC_KV_LS,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, float, float, float] = DEFAULT_S15_HEADROOMS,
    ds_scale_coef: float = 0.25,
) -> dict[str, int]:
    """Patch all eligible `FlashAttention3D` modules with `S15` Fused QKV-Prep -> Direct `cuDNN 9.26` FP8 SDPA.

    - Composes in ANY call order with `FusedAsymKVFlashAttention3D`, `FusedPrepFlashAttention3D`,
      native `eda7b58` `FlashAttention3D(asym_kv_pool=True)`, `Wave 7A` `S14` (`L2 + Q1`),
      `TrunkCUDAGraph`, and `DDP(static_graph=True)` (`0` CUDAGraphs required!).
    - Auto-respects `set_fp8_enabled(model, False)`, `set_cudnn_fp8_attn_enabled(model, False)`,
      `set_s15_fp8_sdpa_enabled(model, False)`, `eval()`, and odd-aspect val shapes with `0` recompiles!
    - Preserves `state_dict()`, parameter IDs, `17/17` `GroupNorm`, and `48/48` MXFP8 untouched.
    """
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod  # no eager getattr (DDP-safe)

    ls_frozen = frozenset(int(x) for x in static_train_ls)
    kv_frozen = frozenset(int(x) for x in static_kv_ls)
    hr = tuple(float(h) for h in headrooms)
    if len(hr) != S15_RING_NUM_SITES:
        raise ValueError(f"Expected {S15_RING_NUM_SITES} S15 headrooms, got {len(hr)}")

    patched = 0
    asym_patched = 0
    seen: set[int] = set()
    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        if not isinstance(orig, FlashAttention3D):
            continue
        if orig.head_dim != 128 or orig.n_heads != orig.n_kv_heads:
            continue
        if not hasattr(orig, "_orig_s15_saved_attrs"):
            orig._orig_s15_saved_attrs = {  # type: ignore[attr-defined]
                a: (orig.__dict__[a] if a in orig.__dict__ else _S15_ATTR_MISSING)
                for a in _S15_MANAGED_ATTRS
            }
            orig._orig_s15_had_ring = "_s15_fp8_sdpa_amax_ring" in orig._buffers  # type: ignore[attr-defined]
            orig._orig_s15_prev_ring = orig._buffers.get("_s15_fp8_sdpa_amax_ring", None)  # type: ignore[attr-defined]
        orig._s15_static_ls = ls_frozen  # type: ignore[attr-defined]
        orig._s15_static_kv_ls = kv_frozen  # type: ignore[attr-defined]
        orig._s15_use_delayed_amax = bool(use_delayed_amax)  # type: ignore[attr-defined]
        orig._s15_headrooms = hr  # type: ignore[attr-defined]
        orig._s15_ds_scale_coef = float(ds_scale_coef)  # type: ignore[attr-defined]
        orig.s15_fp8_sdpa_active = True  # type: ignore[attr-defined]
        if hasattr(orig, "use_fp8_sdpa"):
            if not hasattr(orig, "_orig_s15_use_fp8_sdpa"):
                orig._orig_s15_use_fp8_sdpa = bool(orig.use_fp8_sdpa)  # type: ignore[attr-defined]
            orig.use_fp8_sdpa = True
        if use_delayed_amax:
            dev = next(orig.parameters()).device
            _s15_get_or_init_ring(orig, dev)

        if isinstance(orig, FusedAsymKVFlashAttention3D):
            if not getattr(orig, "_s15_asym_patched", False):
                orig._orig_s15_forward_from_asym_qkv = orig._forward_from_asym_qkv  # type: ignore[attr-defined]
                orig._forward_from_asym_qkv = types.MethodType(_s15_asym_forward_from_qkv, orig)  # type: ignore[method-assign]
                orig._s15_asym_patched = True  # type: ignore[attr-defined]
            asym_patched += 1

        if not getattr(orig, "_s15_generic_patched", False):
            orig._orig_s15_forward_from_qkv = orig._forward_from_qkv  # type: ignore[attr-defined]
            orig._forward_from_qkv = types.MethodType(_s15_generic_forward_from_qkv, orig)  # type: ignore[method-assign]
            orig._s15_generic_patched = True  # type: ignore[attr-defined]

        patched += 1

    return {"patched": patched, "asym_patched": asym_patched}


def set_s15_fp8_sdpa_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle `S15` fused FP8 SDPA on/off (e.g. Step-90% BF16 cooldown); auto-resets rings on re-enable."""
    count = 0
    en = bool(enabled)
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        if hasattr(orig, "s15_fp8_sdpa_active"):
            was_en = bool(getattr(orig, "s15_fp8_sdpa_active", True))
            orig.s15_fp8_sdpa_active = en  # type: ignore[attr-defined]
            if hasattr(orig, "_orig_s15_use_fp8_sdpa"):
                # #983-5: the patcher forces `use_fp8_sdpa=True`; on disable restore the pre-patch value so the
                # fallback path is the module's own (BF16 when it was BF16) instead of native FP8 SDPA
                orig.use_fp8_sdpa = True if en else bool(orig._orig_s15_use_fp8_sdpa)  # type: ignore[attr-defined]
            if en and (not was_en):
                ring = getattr(orig, "_s15_fp8_sdpa_amax_ring", None)
                if isinstance(ring, torch.Tensor):
                    reset_s15_amax_ring(ring)
            count += 1
    return count


def reset_s15_amax_rings(model: nn.Module) -> int:
    """Reset all `S15` `amax_ring` buffers (e.g. on ProgRes resolution switch or checkpoint reload)."""
    count = 0
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        ring = getattr(orig, "_s15_fp8_sdpa_amax_ring", None)
        if isinstance(ring, torch.Tensor):
            reset_s15_amax_ring(ring)
            count += 1
    return count


def unpatch_fa3d_fused_fp8_sdpa(model: nn.Module) -> dict[str, int]:
    """Cleanly restore all `S15`-patched `FlashAttention3D` modules and drop non-persistent ring buffers."""
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod  # no eager getattr (DDP-safe)

    restored = 0
    seen: set[int] = set()
    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        touched = False
        if getattr(orig, "_s15_asym_patched", False):
            orig._forward_from_asym_qkv = orig._orig_s15_forward_from_asym_qkv  # type: ignore[attr-defined]
            delattr(orig, "_orig_s15_forward_from_asym_qkv")
            delattr(orig, "_s15_asym_patched")
            touched = True
        if getattr(orig, "_s15_generic_patched", False):
            orig._forward_from_qkv = orig._orig_s15_forward_from_qkv  # type: ignore[attr-defined]
            delattr(orig, "_orig_s15_forward_from_qkv")
            delattr(orig, "_s15_generic_patched")
            touched = True
        if touched:
            if hasattr(orig, "_orig_s15_use_fp8_sdpa"):
                orig.use_fp8_sdpa = orig._orig_s15_use_fp8_sdpa
                delattr(orig, "_orig_s15_use_fp8_sdpa")
            ring = orig._buffers.get("_s15_fp8_sdpa_amax_ring", None)
            if isinstance(ring, torch.Tensor):
                _S15_RING_SEEDED_MASK.pop(_s15_ring_key(ring), None)
            if getattr(orig, "_orig_s15_had_ring", False):
                orig._buffers["_s15_fp8_sdpa_amax_ring"] = getattr(orig, "_orig_s15_prev_ring", None)
            else:
                orig._buffers.pop("_s15_fp8_sdpa_amax_ring", None)
            saved_attrs = getattr(orig, "_orig_s15_saved_attrs", None)
            for attr in _S15_MANAGED_ATTRS:
                prev_val = saved_attrs.get(attr, _S15_ATTR_MISSING) if isinstance(saved_attrs, dict) else _S15_ATTR_MISSING
                if prev_val is _S15_ATTR_MISSING:
                    if attr in orig.__dict__:
                        delattr(orig, attr)
                else:
                    setattr(orig, attr, prev_val)
            for meta_attr in ("_orig_s15_saved_attrs", "_orig_s15_had_ring", "_orig_s15_prev_ring"):
                if meta_attr in orig.__dict__:
                    delattr(orig, meta_attr)
            restored += 1
    return {"restored": restored}


__all__ = [
    "DEFAULT_S15_HEADROOMS",
    "S15_RING_NUM_SITES",
    "S15_RING_SLOTS",
    "S15_SITE_DO",
    "S15_SITE_K",
    "S15_SITE_Q",
    "S15_SITE_V",
    "clear_cudnn_fp8_sdpa_cache",
    "create_s15_amax_ring",
    "patch_fa3d_fused_fp8_sdpa",
    "reset_s15_amax_ring",
    "reset_s15_amax_rings",
    "s15_fa3d_qkv_prep_fp8_sdpa",
    "set_s15_fp8_sdpa_enabled",
    "unpatch_fa3d_fused_fp8_sdpa",
]
