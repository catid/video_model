"""Track 1 Wave 6A: Single-Load `128x128` Dual-Axis `NVFP4` (`ReLU^2` + `d(ReLU^2)` + `w1`/`w2`/`dY`)
with `uint32` Coalesced `SWIZZLE_32_4_4` Scale Packing & Zero-`amax` 4-Step Sliding-Window GPU `amax_ring`.

Targets the dominant remaining bottleneck inside the `ult2`/`ult3`/`ult5` `blocks[0..6]` `NVFP4` MLPs:
  - Profiling on `NVIDIA GB300 (sm_103)` (`512^2 T=8 M=32800` & `T=16 M=65568`, `K=2048, H=7680`) showed
    that ALL 6 `NVFP4` GEMMs (`F.scaled_mm`) take only `0.984 ms/blk` (`5,700-6,130 TF`), while the 5
    per-block `NVFP4` quantizers (`w1, a=relu2(h_pre), w2, dy, dh=d_relu2(h_pre, da)`) took `1.570 ms/blk`
    (`10.99 ms/step` x7 @ `T=8`; `19.34 ms/step` x7 @ `T=16`) — **1.6x slower than all 6 GEMMs combined**!
  - Why `_nvfp4_quant_dual_v1` was HBM-bound:
      1. Separate `_nvfp4_fused_amax_kernel` launch read every operand an extra time (+5 launches/blk,
         +35 launches/step, +18 GB/step @ `T=8` / +36 GB/step @ `T=16`).
      2. Dual-pass `128x64` kernel loaded every tensor TWICE (Pass 1 row-axis, Pass 2 col-axis) and
         recomputed `ReLU^2` / `d(ReLU^2)` TWICE.
      3. Wrote `SWIZZLE_32_4_4` scales via 1-byte `uint8` scatter stores instead of coalesced `uint32`.

Wave 6A Kernel & Systems Architecture (ZERO edits to frozen `nvfp4_mlp.py` / `nvfp4_fused_rmsnorm.py`):
  1. **Single-Load `128x128` Dual-Axis Triton 3.9 Kernel (`_nvfp4_single_load_128x128_kernel`):**
     - Non-persistent `(cdiv(R_pad, 128), cdiv(C, 128))` grid saturating all 148 GB300 SMs cleanly.
     - Loads `[128, 128]` (`2x 128x64` slabs) **EXACTLY ONCE**, computes `ReLU^2` / `d(ReLU^2)` **ONCE**,
       runs `128x64` `tcgen05` `tl.dot(..., Q64)` for Row 0 & Row 1, transposes in-register, runs
       `128x64` `tcgen05` `tl.dot(..., Q64)` for Col 0 & Col 1, packs 4 `float8_e4m3fn` scales into
       **1 coalesced `uint32` `SWIZZLE_32_4_4` vector store** (4x fewer store transactions!).
     - Asymmetric warp scheduling (`num_warps=4` for `FUSE_MODE in (0, 1)`, `num_warps=8` for `FUSE_MODE=2`)
       keeps **0 register spills** and `SMEM << 99 KB` on `sm_103`!
     - Runtime `scale_mult` (`do_not_specialize=("sr_seed", "scale_mult")`) shares compiled binaries across
       `w1`, `w2`, `x`, and `dy`.
  2. **Zero-`amax` 4-Step Sliding-Window GPU `amax_ring` (`[8, 6]` `int32` = `192 B/block`, CUDAGraph-Safe):**
     - Inside `_nvfp4_single_load_128x128_kernel`, we ALREADY hold the exact post-RHT block amaxes
       (`bm0, bm1, bmc0, bmc1`). Accumulating `bm_acc` in registers + ONE final reduction + predicated
       check-before-atomic (`tl.atomic_max(..., mask=max_i32 > cur_i32)`) eliminates 99.9%+ of atomic
       contention AND drops the conservative `2.5x` pre-RHT fudge factor!
     - A 1-CTA `_rotate_amax_ring_kernel` (`~2 us`, 100% CUDAGraph-safe) maintains a 4-step sliding max
       with per-site headroom (`1.25x` for `w1/w2`, `1.50x` for `a/x`, `2.00x` for `dy/dh`).
     - Step 0 automatically runs exact 2-pass seeding (bit-exact vs `_nvfp4_quant_dual_v1`) and seeds the
       ring on GPU with zero CPU-GPU syncs; Steps 1..N run 1-pass zero-`amax` inside `TrunkCUDAGraph`!
  3. **Drop-In Composable Patcher (`patch_nvfp4_fused_relu2_wave6`):**
     - Upgrades `NVFP4ReLU2MLP` -> `Wave6NVFP4ReLU2MLP`, `FusedNorm2NVFP4HybridBlock` ->
       `Wave6FusedNorm2NVFP4HybridBlock`, and `FusedAsymKVHybridBlock` (incl.
       `_FusedAsymKVNorm2NVFP4HybridBlock`) -> `Wave6FusedAsymKVNorm2NVFP4HybridBlock`.
     - Composes cleanly with `ult2`, `ult3`, `ult4`, `ult5`, `SPRINT-VOS`, `TrunkCUDAGraph`,
       `DeltaTok-v5-Active`, and Step-90% BF16 cooldown (`set_nvfp4_enabled(False)` / `set_fp8_enabled(False)`)
       while keeping `state_dict()`, `nn.Parameter` IDs, and `FP8Linear` modules 100% untouched!
"""

from __future__ import annotations

import math
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.fp8_linear import _ceil_div, _pad_up
from second_opt.vos.models import VOSHybridBlock, VOSMLP, _drop_path

try:
    from second_opt.vos import nvfp4_mlp as _native_nvfp4_mod
except Exception:  # pragma: no cover
    _native_nvfp4_mod = None  # type: ignore[assignment]

from .asymkv_fused_mxfp8 import FusedAsymKVHybridBlock
from .fused_relu2_mxfp8 import _has_module_hooks, _resolve_cuda_compute_dtype, fused_relu2_mxfp8_mlp
from .fused_rmsnorm_qkv_mxfp8 import FusedRMSNormMXFP8HybridBlock, _rmsnorm_bwd_multi_v1
from .nvfp4_fused_rmsnorm import FusedNorm2NVFP4HybridBlock, _fused_rmsnorm_nvfp4_quant_v1
from .nvfp4_mlp import (
    NVFP4_MAX_PRODUCT,
    NVFP4ReLU2MLP,
    _is_blackwell_cuda,
    _nvfp4_scaled_mm,
    _quantize_e2m1_rtn_pytorch,
    _quantize_e2m1_sr_pytorch,
    _to_blocked_e4m3_reference,
    get_rht16_matrix,
    get_rht64_block_diag_bf16,
)

try:
    import triton
    import triton.language as tl
    from .nvfp4_mlp import _nvfp4_fused_amax_kernel, _quant_e2m1_pack64_u16

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _nvfp4_fused_amax_kernel = None  # type: ignore[assignment]
    _quant_e2m1_pack64_u16 = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# 0. 4-Step Sliding-Window GPU `amax_ring` Constants & GC-Safe Seeding Tracker
# =============================================================================

NVFP4_RING_NUM_SITES: int = 8  # Power-of-2 for 1-CTA vectorized rotate (8x6 int32 = 192 B/blk)
NVFP4_RING_SLOTS: int = 6      # [0..3]=4-step history, 4=active max(h0..h3), 5=next_accum

SITE_W1: int = 0
SITE_W2: int = 1
SITE_A: int = 2
SITE_DY: int = 3
SITE_DH: int = 4
SITE_X: int = 5

# Post-RHT sliding-window safety headrooms (applied directly to exact post-RHT amax, NO 2.5x fudge!)
# 2.50x on backward grads (SITE_DY, SITE_DH) eliminates scale clipping across `T=16 <-> T=8` interleave (`g7b_8`).
DEFAULT_SITE_HEADROOMS: tuple[float, ...] = (
    1.25,  # SITE_W1: weights change slowly step-to-step
    1.25,  # SITE_W2: weights change slowly step-to-step
    1.50,  # SITE_A:  forward ReLU^2 activation
    2.50,  # SITE_DY: backward output gradient (T=16 -> T=8 interleave-safe!)
    2.50,  # SITE_DH: backward d(ReLU^2) gradient (T=16 -> T=8 interleave-safe!)
    1.50,  # SITE_X:  standalone MLP input x
    1.50,  # reserved
    1.50,  # reserved
)

# GC-safe per-ring-storage bitmask tracking which sites have completed Step-0 exact seeding.
# Keyed by `(device.type, device.index, data_ptr)` with `weakref.finalize` attached to the owning
# ring tensor (never transient AOTAutograd views), so:
#   - 0 GPU->CPU syncs, 0 Dynamo guards/recompiles (lives inside opaque custom_op),
#   - 100% consistent across eager, TrunkCUDAGraph, AND AOTAutograd/torch.compile views,
#   - 0 `data_ptr` reuse collisions (cleared immediately when the owning tensor is GC'd)!
_RingKey = tuple[str, int | None, int]
_RING_SEEDED_MASK: dict[_RingKey, int] = {}
_RING_FINALIZERS: dict[_RingKey, weakref.finalize] = {}
_RING_TOKENS: dict[_RingKey, object] = {}


def _ring_key(amax_ring: torch.Tensor) -> _RingKey:
    return (amax_ring.device.type, amax_ring.device.index, int(amax_ring.data_ptr()))


def _cleanup_ring_key(key: _RingKey, token: object) -> None:
    if _RING_TOKENS.get(key) is token:
        _RING_TOKENS.pop(key, None)
        _RING_SEEDED_MASK.pop(key, None)
        _RING_FINALIZERS.pop(key, None)


def _attach_ring_finalizer(amax_ring: torch.Tensor, key: _RingKey) -> None:
    if key not in _RING_FINALIZERS:
        owner = amax_ring._base if amax_ring._base is not None else amax_ring
        token = object()
        _RING_TOKENS[key] = token
        _RING_FINALIZERS[key] = weakref.finalize(owner, _cleanup_ring_key, key, token)


def _is_ring_site_seeded(amax_ring: torch.Tensor, site_idx: int) -> bool:
    return bool(_RING_SEEDED_MASK.get(_ring_key(amax_ring), 0) & (1 << int(site_idx)))


def _mark_ring_site_seeded(amax_ring: torch.Tensor, site_idx: int) -> None:
    key = _ring_key(amax_ring)
    _attach_ring_finalizer(amax_ring, key)
    _RING_SEEDED_MASK[key] = _RING_SEEDED_MASK.get(key, 0) | (1 << int(site_idx))


def mark_nvfp4_amax_ring_seeded(amax_ring: torch.Tensor, site_mask: int = 0xFF) -> None:
    """Explicitly mark bitmask of sites on `amax_ring` as already seeded (e.g. after manual init)."""
    key = _ring_key(amax_ring)
    _attach_ring_finalizer(amax_ring, key)
    _RING_SEEDED_MASK[key] = int(site_mask)


def create_nvfp4_amax_ring(device: torch.device | str) -> torch.Tensor:
    """Allocate a fresh zeroed `[8, 6]` `int32` GPU `amax_ring` buffer (`192` bytes)."""
    ring = torch.zeros((NVFP4_RING_NUM_SITES, NVFP4_RING_SLOTS), device=device, dtype=torch.int32)
    key = _ring_key(ring)
    old_fin = _RING_FINALIZERS.pop(key, None)
    if old_fin is not None:
        old_fin.detach()
    _RING_SEEDED_MASK.pop(key, None)
    token = object()
    _RING_TOKENS[key] = token
    _RING_FINALIZERS[key] = weakref.finalize(ring, _cleanup_ring_key, key, token)
    return ring


def reset_nvfp4_amax_ring(amax_ring: torch.Tensor) -> None:
    """Zero a single `amax_ring` buffer and clear its seeded bitmask so next call re-seeds exact."""
    amax_ring.zero_()
    _RING_SEEDED_MASK.pop(_ring_key(amax_ring), None)


# Per-rank independent backward SR PRNG state (unified with `second_opt.vos.nvfp4_mlp` when available!)
_WAVE6_SR_STEP_COUNTER: int = 1337
_WAVE6_SR_RANK_SEEDED: bool = False
_NVFP4_FP32_WGRAD_MM_SUPPORTED: bool | None = None


def _is_checkpoint_recomputing() -> bool:
    """True iff executing inside non-reentrant `torch.utils.checkpoint` backward recomputation.

    Paired with `need_bwd` this guarantees `amax_ring` rotates **EXACTLY ONCE** per step across:
    - normal training (`need_bwd=True`, recomputing=`False` -> 1x),
    - `torch.no_grad()` / `eval()` (`need_bwd=False` -> 0x),
    - `checkpoint(..., use_reentrant=False)` (pass 1 -> 1x, pass 2 recompute -> 0x),
    - `checkpoint(..., use_reentrant=True)` (pass 1 `no_grad` -> 0x, pass 2 -> 1x)!
    """
    if torch.compiler.is_compiling():
        return False
    tid_fn = getattr(torch._C, "_current_graph_task_id", None)
    if tid_fn is None or int(tid_fn()) < 0:
        return False
    top_fn = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
    if callable(top_fn):
        try:
            top = top_fn(True)
            if top is not None and len(top) >= 1 and getattr(top[0], "_checkpoint_internal", False):
                return True
        except Exception:
            pass
    fn = getattr(torch.utils.checkpoint, "_is_recomputing", None)
    return bool(fn()) if callable(fn) else False


def seed_nvfp4_sr_rank(rank: int, base_seed: int = 42) -> int:
    """Seed backward stochastic-rounding PRNG independently per rank (unified with `second_opt.vos.nvfp4_mlp`)."""
    global _WAVE6_SR_STEP_COUNTER, _WAVE6_SR_RANK_SEEDED
    if _native_nvfp4_mod is not None and hasattr(_native_nvfp4_mod, "seed_nvfp4_sr_rank"):
        val = int(_native_nvfp4_mod.seed_nvfp4_sr_rank(int(rank), int(base_seed)))
        _WAVE6_SR_STEP_COUNTER = val
        _WAVE6_SR_RANK_SEEDED = True
        return val
    h = (
        1337
        ^ ((int(base_seed) * 2654435761) & 0x7FFFFFFF)
        ^ (((int(rank) + 1) * 0x9E3779B9) & 0x7FFFFFFF)
    ) & 0x7FFFFFFF
    _WAVE6_SR_STEP_COUNTER = h if h != 0 else 1337
    _WAVE6_SR_RANK_SEEDED = True
    return _WAVE6_SR_STEP_COUNTER


def _next_wave6_sr_seed() -> int:
    global _WAVE6_SR_STEP_COUNTER, _WAVE6_SR_RANK_SEEDED
    if _native_nvfp4_mod is not None and hasattr(_native_nvfp4_mod, "_next_sr_seed"):
        if not _WAVE6_SR_RANK_SEEDED:
            _WAVE6_SR_RANK_SEEDED = True
            # Respect any prior `second_opt.vos.nvfp4_mlp.seed_nvfp4_sr_rank(rank, args.seed)` call!
            if (
                int(getattr(_native_nvfp4_mod, "_SR_STEP_COUNTER", 1337)) == 1337
                and torch.distributed.is_available()
                and torch.distributed.is_initialized()
            ):
                try:
                    _native_nvfp4_mod.seed_nvfp4_sr_rank(torch.distributed.get_rank(), 42)
                except Exception:
                    pass
        val = int(_native_nvfp4_mod._next_sr_seed())
        _WAVE6_SR_STEP_COUNTER = val
        return val
    if not _WAVE6_SR_RANK_SEEDED:
        _WAVE6_SR_RANK_SEEDED = True
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            try:
                seed_nvfp4_sr_rank(torch.distributed.get_rank(), 42)
            except Exception:
                pass
    _WAVE6_SR_STEP_COUNTER = (_WAVE6_SR_STEP_COUNTER * 1664525 + 1013904223) & 0x7FFFFFFF
    return _WAVE6_SR_STEP_COUNTER


_HAS_SCALED_MM_V2: bool = hasattr(torch, "_scaled_mm_v2")
_NVFP4_RECIPE_INTS: list[int] = [F.ScalingType.BlockWise1x16.value, F.ScalingType.TensorWise.value]
_NVFP4_SWIZ_INTS: list[int] = [F.SwizzleType.SWIZZLE_32_4_4.value, F.SwizzleType.NO_SWIZZLE.value]


def _nvfp4_scaled_mm_fast(
    a_fp4: torch.Tensor,
    sa_blk: torch.Tensor,
    sa_glob: torch.Tensor,
    b_fp4_t: torch.Tensor,
    sb_blk: torch.Tensor,
    sb_glob: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fast `torch._scaled_mm_v2` NVFP4 dispatch (`gen8b_s14_q1_dropin_plan.md` `[P1-2]`) w/ `F.scaled_mm` fallback."""
    if _HAS_SCALED_MM_V2:
        return torch._scaled_mm_v2(
            a_fp4, b_fp4_t, [sa_blk, sa_glob], _NVFP4_RECIPE_INTS, _NVFP4_SWIZ_INTS,
            [sb_blk, sb_glob], _NVFP4_RECIPE_INTS, _NVFP4_SWIZ_INTS, None, output_dtype, (), False,
        )
    return _nvfp4_scaled_mm(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, output_dtype=output_dtype)


def _nvfp4_wgrad_scaled_mm(
    a_fp4: torch.Tensor,
    sa_blk: torch.Tensor,
    sa_glob: torch.Tensor,
    b_fp4_t: torch.Tensor,
    sb_blk: torch.Tensor,
    sb_glob: torch.Tensor,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """Direct `output_dtype=target_dtype` NVFP4 weight-gradient GEMM (`gen7b_nvfp4_horizon_law_spec.md` §3.1).

    When master weights are FP32 (`target_dtype == torch.float32`), emits FP32 directly from the
    Blackwell FP32 Tensor-Core accumulators (ZERO extra FLOPs, eliminates 7-bit BF16 mantissa
    truncation on late-cosine & `T=16` `M=65k` weight gradients, and drops the BF16->FP32 cast kernel!).
    Cleanly falls back to BF16->FP32 if a backend ever rejects FP32 `scaled_mm` output.
    """
    global _NVFP4_FP32_WGRAD_MM_SUPPORTED
    if target_dtype == torch.float32:
        if _NVFP4_FP32_WGRAD_MM_SUPPORTED is True or torch.compiler.is_compiling():
            return _nvfp4_scaled_mm_fast(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, output_dtype=torch.float32)
        if _NVFP4_FP32_WGRAD_MM_SUPPORTED is None:
            try:
                out = _nvfp4_scaled_mm_fast(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, output_dtype=torch.float32)
                _NVFP4_FP32_WGRAD_MM_SUPPORTED = True
                return out
            except (RuntimeError, NotImplementedError):
                _NVFP4_FP32_WGRAD_MM_SUPPORTED = False
    out_bf16 = _nvfp4_scaled_mm_fast(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, output_dtype=torch.bfloat16)
    return out_bf16.to(dtype=target_dtype) if out_bf16.dtype != target_dtype else out_bf16


def reset_nvfp4_amax_rings(model: nn.Module) -> int:
    """Reset all Wave 6A `amax_ring` buffers across `model` (e.g. on checkpoint load / cooldown exit)."""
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
        ring = getattr(orig, "_nvfp4_wave6_amax_ring", None)
        if isinstance(ring, torch.Tensor):
            reset_nvfp4_amax_ring(ring)
            count += 1
    return count


# =============================================================================
# 1. Triton 3.9 Single-Load 128x128 Dual-Axis NVFP4 + uint32 Scale Pack + Ring
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _pack128x4_fp8_to_u32(s_blk_fp8):
        """Pack `[128, 4]` `float8_e4m3fn` scales into `[128]` `uint32` for coalesced `SWIZZLE_32_4_4` store."""
        su = tl.cast(s_blk_fp8, tl.uint8, bitcast=True).to(tl.uint32)
        ev, od = tl.split(tl.reshape(su, (128, 2, 2)))
        b0, b2 = tl.split(ev)
        b1, b3 = tl.split(od)
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)

    @triton.jit(do_not_specialize=("sr_seed", "scale_mult"))
    def _nvfp4_single_load_128x128_kernel(
        x_ptr,                  # [R, C] bf16/fp32 contiguous
        da_ptr,                 # [R, C] bf16/fp32 contiguous (only used when FUSE_MODE == 2)
        q64_ptr,                # [64, 64] bf16 block_diag(Q16, Q16, Q16, Q16) (unused if not USE_RHT)
        amax_i32_ptr,           # [1] int32 bitcast of positive fp32 amax
        next_amax_i32_ptr,      # [1] int32 accumulator for next step's post-RHT amax (unused if not TRACK_NEXT_AMAX)
        s_global_ptr,           # [1] fp32 output global decoding scale
        q_row_u16_ptr,          # [R_pad, C // 4] uint16 (unused if not NEED_ROW)
        s_row_u32_ptr,          # flat uint32 view of [num_r_tiles*128, num_c_atoms*4] uint8 (unused if not NEED_ROW)
        q_col_u16_ptr,          # [C, R_pad // 4] uint16 (unused if not NEED_COL)
        s_col_u32_ptr,          # flat uint32 view of [num_c_tiles*128, num_r_atoms*4] uint8 (unused if not NEED_COL)
        R, R_pad, C,
        nc_atoms,               # ceil(C / 64)
        nr_atoms,               # R_pad // 64 (when NEED_COL)
        sr_seed,
        scale_mult,             # float: (2.5/2688 or 1/2688) for pre-RHT exact, (headroom/2688) for post-RHT delayed
        FUSE_MODE: tl.constexpr,        # 0=plain, 1=relu2_fwd, 2=relu2_bwd
        USE_RHT: tl.constexpr,
        USE_SR: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        TRACK_NEXT_AMAX: tl.constexpr,
        IS_DELAYED: tl.constexpr = False,
    ):
        """Single-load `128x128` Dual-Axis NVFP4 quantizer (`sm_103` `tcgen05` Q64 RHT + `uint32` scale stores).

        Reads `[128, 128]` from HBM **EXACTLY ONCE**, computes `ReLU^2` / `d(ReLU^2)` **ONCE**,
        quantizes both Row-axis (`[128, 64]` x2) and Col-axis (`[128, 64]` x2 via in-register transpose),
        writes `SWIZZLE_32_4_4` scales via 1-instruction `uint32` coalesced stores, and optionally updates
        `next_amax_i32_ptr` via 1 final block reduction + zero-contention predicated check-before-atomic!
        """
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nc64 = tl.full((), nc_atoms, tl.int64)
        nr64 = tl.full((), nr_atoms, tl.int64)
        sr_u32 = tl.full((), sr_seed, tl.uint32)
        sr_col_u32 = sr_u32 ^ tl.full((), 0x5A5A5A5A, tl.uint32)

        amax_raw = tl.cast(tl.load(amax_i32_ptr), tl.float32, bitcast=True)
        if IS_DELAYED:
            # Cold-recovery guard: if a delayed ring slot is 0 (e.g. Step-0 was all-zero or
            # reset_nvfp4_amax_rings() ran before CUDAGraph replay), use s_glob = 1/6 (inv_6_sglob = 1.0)
            # so E4M3 block scales span [~2e-3, 448.0] cleanly while slot 5 captures the true post-RHT amax!
            s_glob = tl.where(amax_raw > 0.0, tl.maximum(amax_raw * scale_mult, 1e-12), 1.0 / 6.0)
        else:
            s_glob = tl.maximum(amax_raw * scale_mult, 1e-12)
        if tile_r == 0 and tile_c == 0:
            tl.store(s_global_ptr, s_glob)
        inv_6_sglob = 1.0 / (6.0 * s_glob)

        idx64 = tl.arange(0, 64).to(tl.int64)
        if USE_RHT:
            Q64 = tl.load(q64_ptr + idx64[:, None] * 64 + idx64[None, :]).to(tl.bfloat16)

        outer128 = tl.arange(0, 128).to(tl.int64)
        swiz_u32 = (outer128 % 32) * 4 + (outer128 // 32)
        c_u16_stride = C64 // 4
        r_u16_stride = R_pad64 // 4

        r128 = tile_r * 128 + outer128
        c128 = tile_c * 128 + outer128
        r_mask = r128 < R64
        r_out_mask = r128 < R_pad64
        c_mask = c128 < C64

        ca0 = tile_c * 2
        ca1 = tile_c * 2 + 1
        c64_0 = ca0 * 64 + idx64
        c64_1 = ca1 * 64 + idx64
        m0 = r_mask[:, None] & (c64_0[None, :] < C64)
        m1 = r_mask[:, None] & (c64_1[None, :] < C64)
        off0 = r128[:, None] * C64 + c64_0[None, :]
        off1 = r128[:, None] * C64 + c64_1[None, :]

        # --- SINGLE HBM LOAD of [128, 128] (`2x 128x64` coalesced slabs) ---
        val0 = tl.load(x_ptr + off0, mask=m0, other=0.0)
        val1 = tl.load(x_ptr + off1, mask=m1, other=0.0)
        if FUSE_MODE == 1:
            r0 = tl.maximum(val0.to(tl.float32), 0.0)
            r1 = tl.maximum(val1.to(tl.float32), 0.0)
            v0_f = r0 * r0
            v1_f = r1 * r1
            v0_src = v0_f.to(tl.bfloat16) if USE_RHT else v0_f
            v1_src = v1_f.to(tl.bfloat16) if USE_RHT else v1_f
        elif FUSE_MODE == 2:
            f0 = val0.to(tl.float32)
            f1 = val1.to(tl.float32)
            d0 = tl.load(da_ptr + off0, mask=m0, other=0.0).to(tl.float32)
            d1 = tl.load(da_ptr + off1, mask=m1, other=0.0).to(tl.float32)
            v0_f = tl.where(f0 > 0.0, d0 * (2.0 * f0), 0.0)
            v1_f = tl.where(f1 > 0.0, d1 * (2.0 * f1), 0.0)
            v0_src = v0_f.to(tl.bfloat16) if USE_RHT else v0_f
            v1_src = v1_f.to(tl.bfloat16) if USE_RHT else v1_f
        else:
            v0_src = val0.to(tl.bfloat16) if USE_RHT else val0.to(tl.float32)
            v1_src = val1.to(tl.bfloat16) if USE_RHT else val1.to(tl.float32)

        bm_acc = tl.zeros((128, 4), dtype=tl.float32)

        # --- Row-axis 1x16 NVFP4 (two 128x64 atoms) ---
        if NEED_ROW:
            vr0 = tl.dot(v0_src, Q64, out_dtype=tl.float32) if USE_RHT else v0_src
            v3d0 = tl.reshape(vr0, (128, 4, 16))
            bm0 = tl.max(tl.abs(v3d0), axis=2)
            if TRACK_NEXT_AMAX:
                bm_acc = tl.maximum(bm_acc, tl.where((bm0 == bm0) & (bm0 < 3.4e38), bm0, 0.0))
            sb0 = tl.clamp(bm0 * inv_6_sglob, 0.0, 448.0).to(tl.float8e4nv)
            se0 = sb0.to(tl.float32) * s_glob
            ie0 = tl.where(se0 > 0.0, 1.0 / se0, 0.0)
            c16_0 = ca0 * 16 + tl.arange(0, 16).to(tl.int64)
            offs_r0 = (r128[:, None] * c_u16_stride + c16_0[None, :]).to(tl.uint32)
            tl.store(
                q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_0[None, :],
                _quant_e2m1_pack64_u16(
                    tl.reshape(v3d0 * ie0[:, :, None], (128, 64)),
                    sr_u32, offs_r0, USE_SR=USE_SR, USE_PTX=USE_PTX,
                ),
                mask=r_out_mask[:, None] & (c16_0[None, :] < c_u16_stride),
            )
            tl.store(s_row_u32_ptr + (tile_r * nc64 + ca0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb0))

            if ca1 < nc64:
                vr1 = tl.dot(v1_src, Q64, out_dtype=tl.float32) if USE_RHT else v1_src
                v3d1 = tl.reshape(vr1, (128, 4, 16))
                bm1 = tl.max(tl.abs(v3d1), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, tl.where((bm1 == bm1) & (bm1 < 3.4e38), bm1, 0.0))
                sb1 = tl.clamp(bm1 * inv_6_sglob, 0.0, 448.0).to(tl.float8e4nv)
                se1 = sb1.to(tl.float32) * s_glob
                ie1 = tl.where(se1 > 0.0, 1.0 / se1, 0.0)
                c16_1 = ca1 * 16 + tl.arange(0, 16).to(tl.int64)
                offs_r1 = (r128[:, None] * c_u16_stride + c16_1[None, :]).to(tl.uint32)
                tl.store(
                    q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(v3d1 * ie1[:, :, None], (128, 64)),
                        sr_u32, offs_r1, USE_SR=USE_SR, USE_PTX=USE_PTX,
                    ),
                    mask=r_out_mask[:, None] & (c16_1[None, :] < c_u16_stride),
                )
                tl.store(s_row_u32_ptr + (tile_r * nc64 + ca1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb1))

        # --- Col-axis 16x1 NVFP4 via in-register transpose (ZERO second HBM read!) ---
        if NEED_COL:
            v0_top, v0_bot = tl.split(tl.permute(tl.reshape(v0_src, (2, 64, 64)), (1, 2, 0)))
            v1_top, v1_bot = tl.split(tl.permute(tl.reshape(v1_src, (2, 64, 64)), (1, 2, 0)))
            vt_top = tl.reshape(tl.permute(tl.join(tl.trans(v0_top), tl.trans(v1_top)), (2, 0, 1)), (128, 64))
            vt_bot = tl.reshape(tl.permute(tl.join(tl.trans(v0_bot), tl.trans(v1_bot)), (2, 0, 1)), (128, 64))

            ra0 = tile_r * 2
            if ra0 < nr64:
                vc0 = tl.dot(vt_top, Q64, out_dtype=tl.float32) if USE_RHT else vt_top
                c3d0 = tl.reshape(vc0, (128, 4, 16))
                bmc0 = tl.max(tl.abs(c3d0), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, tl.where((bmc0 == bmc0) & (bmc0 < 3.4e38), bmc0, 0.0))
                sbc0 = tl.clamp(bmc0 * inv_6_sglob, 0.0, 448.0).to(tl.float8e4nv)
                sec0 = sbc0.to(tl.float32) * s_glob
                iec0 = tl.where(sec0 > 0.0, 1.0 / sec0, 0.0)
                r16_0 = ra0 * 16 + tl.arange(0, 16).to(tl.int64)
                offs_c0 = (c128[:, None] * r_u16_stride + r16_0[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_0[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d0 * iec0[:, :, None], (128, 64)),
                        sr_col_u32, offs_c0, USE_SR=USE_SR, USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_0[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

            ra1 = tile_r * 2 + 1
            if ra1 < nr64:
                vc1 = tl.dot(vt_bot, Q64, out_dtype=tl.float32) if USE_RHT else vt_bot
                c3d1 = tl.reshape(vc1, (128, 4, 16))
                bmc1 = tl.max(tl.abs(c3d1), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, tl.where((bmc1 == bmc1) & (bmc1 < 3.4e38), bmc1, 0.0))
                sbc1 = tl.clamp(bmc1 * inv_6_sglob, 0.0, 448.0).to(tl.float8e4nv)
                sec1 = sbc1.to(tl.float32) * s_glob
                iec1 = tl.where(sec1 > 0.0, 1.0 / sec1, 0.0)
                r16_1 = ra1 * 16 + tl.arange(0, 16).to(tl.int64)
                offs_c1 = (c128[:, None] * r_u16_stride + r16_1[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d1 * iec1[:, :, None], (128, 64)),
                        sr_col_u32, offs_c1, USE_SR=USE_SR, USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_1[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc1))

        # --- Single final post-RHT amax reduction + zero-contention predicated atomic_max ---
        if TRACK_NEXT_AMAX:
            tmax = tl.max(tl.max(bm_acc, axis=1), axis=0)
            safe_max = tl.where((tmax == tmax) & (tmax < 3.4e38), tmax, 0.0)
            max_i32 = tl.cast(safe_max, tl.int32, bitcast=True)
            cur_i32 = tl.load(next_amax_i32_ptr)
            tl.atomic_max(next_amax_i32_ptr, max_i32, mask=max_i32 > cur_i32)

    @triton.jit
    def _rotate_amax_ring_kernel(ring_ptr, N_SITES: tl.constexpr):
        """1-CTA CUDAGraph-safe 4-step sliding-window GPU `amax_ring` rotator (`~2 us`).

        Layout of `ring_ptr` `[N_SITES, 6]` `int32`:
          - `slots 0..3`: 4-step history of positive FP32 post-RHT amaxes (IEEE-754 order-preserving `int32`)
          - `slot 4`: active sliding max `max(h0, h1, h2, h3)`
          - `slot 5`: next-step accumulator (reset to `0` after rotation)
        Sites with `nxt == 0` (e.g. skipped backward during `eval()`/`no_grad()` or zero batch)
        cleanly retain their previous valid `h0..h3` history!
        """
        s = tl.arange(0, N_SITES)
        base = s * 6
        h0 = tl.load(ring_ptr + base + 0)
        h1 = tl.load(ring_ptr + base + 1)
        h2 = tl.load(ring_ptr + base + 2)
        h3 = tl.load(ring_ptr + base + 3)
        nxt = tl.load(ring_ptr + base + 5)

        has_nxt = nxt > 0
        is_init = h0 == 0
        nh0 = tl.where(has_nxt, nxt, h0)
        nh1 = tl.where(has_nxt, tl.where(is_init, nxt, h0), h1)
        nh2 = tl.where(has_nxt, tl.where(is_init, nxt, h1), h2)
        nh3 = tl.where(has_nxt, tl.where(is_init, nxt, h2), h3)
        cur = tl.maximum(tl.maximum(nh0, nh1), tl.maximum(nh2, nh3))

        tl.store(ring_ptr + base + 0, nh0)
        tl.store(ring_ptr + base + 1, nh1)
        tl.store(ring_ptr + base + 2, nh2)
        tl.store(ring_ptr + base + 3, nh3)
        tl.store(ring_ptr + base + 4, cur)
        tl.store(ring_ptr + base + 5, tl.zeros([N_SITES], dtype=tl.int32))

    @triton.jit
    def _add_rmsnorm_stats_kernel(
        x_ptr,                  # [R, D] bf16/fp32 contiguous
        res_ptr,                # [R, D] (unused if not HAS_RESIDUAL)
        w_ptr,                  # [D] fp32/bf16 RMSNorm weight
        x_sum_out_ptr,          # [R, D] bf16/fp32
        rstd_out_ptr,           # [R] fp32
        s_global_row_ptr,       # [1] fp32
        s_global_col_ptr,       # [1] fp32
        R,
        eps: tl.constexpr,
        D: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SQRT_D_OVER_MAX: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        USE_RHT: tl.constexpr,
    ):
        """Stage 1 of Wave 6A Fused `(Add+)RMSNorm + NVFP4`: 100%-coalesced `x_sum` + `rstd` + zero-pass `s_global`."""
        pid = tl.program_id(0).to(tl.int64)
        R64 = tl.full((), R, tl.int64)
        D64 = tl.full((), D, tl.int64)
        r_offs = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        r_mask = r_offs < R64
        d_mask = d_offs < D64
        m = r_mask[:, None] & d_mask[None, :]
        offs = r_offs[:, None] * D64 + d_offs[None, :]

        xv = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        if HAS_RESIDUAL:
            xv = xv + tl.load(res_ptr + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(x_sum_out_ptr + offs, xv, mask=m)
        sum_sq = tl.sum(xv * xv, axis=1)
        rstd = tl.where(r_mask, tl.math.rsqrt(sum_sq * (1.0 / D) + eps), 0.0)
        tl.store(rstd_out_ptr + r_offs, rstd, mask=r_mask)

        if pid == 0:
            wv = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w_amax = tl.max(tl.abs(wv), axis=0)
            s_glob_row = tl.maximum(w_amax * SQRT_D_OVER_MAX, 1e-12)
            s_glob_col = tl.maximum(w_amax * ((4.0 * SQRT_D_OVER_MAX) if USE_RHT else SQRT_D_OVER_MAX), 1e-12)
            tl.store(s_global_row_ptr, s_glob_row)
            tl.store(s_global_col_ptr, s_glob_col)

    @triton.jit
    def _rmsnorm_nvfp4_single_load_128x128_kernel(
        x_sum_ptr,              # [R, D] bf16/fp32 contiguous (L2-hot from Stage 1!)
        rstd_ptr,               # [R] fp32
        w_ptr,                  # [D] fp32/bf16
        q64_ptr,                # [64, 64] bf16 block_diag(Q16 x4)
        s_global_row_ptr,       # [1] fp32
        s_global_col_ptr,       # [1] fp32
        q_row_u16_ptr,          # [R_pad, D // 4] uint16
        s_row_u32_ptr,          # flat uint32 view of [num_r_tiles*128, num_c_atoms*4] uint8
        q_col_u16_ptr,          # [D, R_pad // 4] uint16
        s_col_u32_ptr,          # flat uint32 view of [num_c_tiles*128, num_r_atoms*4] uint8
        R, R_pad, D,
        nc_atoms,               # D // 64
        nr_atoms,               # R_pad // 64
        USE_RHT: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
    ):
        """Stage 2 of Wave 6A Fused `(Add+)RMSNorm + NVFP4`: `128x128` single-load `tcgen05` `Q64` + `uint32` scale stores!"""
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        D64 = tl.full((), D, tl.int64)
        nc64 = tl.full((), nc_atoms, tl.int64)
        nr64 = tl.full((), nr_atoms, tl.int64)

        s_glob_row = tl.load(s_global_row_ptr)
        s_glob_col = tl.load(s_global_col_ptr)
        inv_6s_row = 1.0 / (6.0 * s_glob_row)
        inv_6s_col = 1.0 / (6.0 * s_glob_col)

        idx64 = tl.arange(0, 64).to(tl.int64)
        if USE_RHT:
            Q64 = tl.load(q64_ptr + idx64[:, None] * 64 + idx64[None, :]).to(tl.bfloat16)

        outer128 = tl.arange(0, 128).to(tl.int64)
        swiz_u32 = (outer128 % 32) * 4 + (outer128 // 32)
        c_u16_stride = D64 // 4
        r_u16_stride = R_pad64 // 4

        r128 = tile_r * 128 + outer128
        c128 = tile_c * 128 + outer128
        r_mask = r128 < R64
        r_out_mask = r128 < R_pad64
        c_mask = c128 < D64

        ca0 = tile_c * 2
        ca1 = tile_c * 2 + 1
        c64_0 = ca0 * 64 + idx64
        c64_1 = ca1 * 64 + idx64
        m0 = r_mask[:, None] & (c64_0[None, :] < D64)
        m1 = r_mask[:, None] & (c64_1[None, :] < D64)

        rstd128 = tl.load(rstd_ptr + r128, mask=r_mask, other=0.0)
        w0 = tl.load(w_ptr + c64_0, mask=c64_0 < D64, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + c64_1, mask=c64_1 < D64, other=0.0).to(tl.float32)

        val0 = tl.load(x_sum_ptr + r128[:, None] * D64 + c64_0[None, :], mask=m0, other=0.0).to(tl.float32)
        val1 = tl.load(x_sum_ptr + r128[:, None] * D64 + c64_1[None, :], mask=m1, other=0.0).to(tl.float32)
        y0_f = (val0 * rstd128[:, None]) * w0[None, :]
        y1_f = (val1 * rstd128[:, None]) * w1[None, :]
        v0_src = y0_f.to(tl.bfloat16) if USE_RHT else y0_f
        v1_src = y1_f.to(tl.bfloat16) if USE_RHT else y1_f
        z_u32 = tl.full((), 0, tl.uint32)

        if NEED_ROW:
            vr0 = tl.dot(v0_src, Q64, out_dtype=tl.float32) if USE_RHT else v0_src
            v3d0 = tl.reshape(vr0, (128, 4, 16))
            bm0 = tl.max(tl.abs(v3d0), axis=2)
            sb0 = tl.clamp(bm0 * inv_6s_row, 0.0, 448.0).to(tl.float8e4nv)
            se0 = sb0.to(tl.float32) * s_glob_row
            ie0 = tl.where(se0 > 0.0, 1.0 / se0, 0.0)
            c16_0 = ca0 * 16 + tl.arange(0, 16).to(tl.int64)
            tl.store(
                q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_0[None, :],
                _quant_e2m1_pack64_u16(
                    tl.reshape(v3d0 * ie0[:, :, None], (128, 64)),
                    z_u32, z_u32, USE_SR=False, USE_PTX=USE_PTX,
                ),
                mask=r_out_mask[:, None] & (c16_0[None, :] < c_u16_stride),
            )
            tl.store(s_row_u32_ptr + (tile_r * nc64 + ca0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb0))

            if ca1 < nc64:
                vr1 = tl.dot(v1_src, Q64, out_dtype=tl.float32) if USE_RHT else v1_src
                v3d1 = tl.reshape(vr1, (128, 4, 16))
                bm1 = tl.max(tl.abs(v3d1), axis=2)
                sb1 = tl.clamp(bm1 * inv_6s_row, 0.0, 448.0).to(tl.float8e4nv)
                se1 = sb1.to(tl.float32) * s_glob_row
                ie1 = tl.where(se1 > 0.0, 1.0 / se1, 0.0)
                c16_1 = ca1 * 16 + tl.arange(0, 16).to(tl.int64)
                tl.store(
                    q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(v3d1 * ie1[:, :, None], (128, 64)),
                        z_u32, z_u32, USE_SR=False, USE_PTX=USE_PTX,
                    ),
                    mask=r_out_mask[:, None] & (c16_1[None, :] < c_u16_stride),
                )
                tl.store(s_row_u32_ptr + (tile_r * nc64 + ca1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb1))

        if NEED_COL:
            v0_top, v0_bot = tl.split(tl.permute(tl.reshape(v0_src, (2, 64, 64)), (1, 2, 0)))
            v1_top, v1_bot = tl.split(tl.permute(tl.reshape(v1_src, (2, 64, 64)), (1, 2, 0)))
            vt_top = tl.reshape(tl.permute(tl.join(tl.trans(v0_top), tl.trans(v1_top)), (2, 0, 1)), (128, 64))
            vt_bot = tl.reshape(tl.permute(tl.join(tl.trans(v0_bot), tl.trans(v1_bot)), (2, 0, 1)), (128, 64))

            ra0 = tile_r * 2
            if ra0 < nr64:
                vc0 = tl.dot(vt_top, Q64, out_dtype=tl.float32) if USE_RHT else vt_top
                c3d0 = tl.reshape(vc0, (128, 4, 16))
                bmc0 = tl.max(tl.abs(c3d0), axis=2)
                sbc0 = tl.clamp(bmc0 * inv_6s_col, 0.0, 448.0).to(tl.float8e4nv)
                sec0 = sbc0.to(tl.float32) * s_glob_col
                iec0 = tl.where(sec0 > 0.0, 1.0 / sec0, 0.0)
                r16_0 = ra0 * 16 + tl.arange(0, 16).to(tl.int64)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_0[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d0 * iec0[:, :, None], (128, 64)),
                        z_u32, z_u32, USE_SR=False, USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_0[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

            ra1 = tile_r * 2 + 1
            if ra1 < nr64:
                vc1 = tl.dot(vt_bot, Q64, out_dtype=tl.float32) if USE_RHT else vt_bot
                c3d1 = tl.reshape(vc1, (128, 4, 16))
                bmc1 = tl.max(tl.abs(c3d1), axis=2)
                sbc1 = tl.clamp(bmc1 * inv_6s_col, 0.0, 448.0).to(tl.float8e4nv)
                sec1 = sbc1.to(tl.float32) * s_glob_col
                iec1 = tl.where(sec1 > 0.0, 1.0 / sec1, 0.0)
                r16_1 = ra1 * 16 + tl.arange(0, 16).to(tl.int64)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d1 * iec1[:, :, None], (128, 64)),
                        z_u32, z_u32, USE_SR=False, USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_1[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc1))


# =============================================================================
# 2. Pure PyTorch Reference Helpers (CPU / Fallback / Unit Testing)
# =============================================================================


def _float_to_pos_i32(val: float) -> int:
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        return 0
    t = torch.tensor(min(f, 3.4e38), dtype=torch.float32)
    return int(t.view(torch.int32).item())


def _safe_finite_max_scalar(t: torch.Tensor) -> float:
    if t.numel() == 0:
        return 0.0
    fin = torch.where(torch.isfinite(t), t, torch.zeros_like(t))
    return float(fin.max().item())


def _nvfp4_single_load_pytorch_impl(
    xc: torch.Tensor,
    dac: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    *,
    s_global_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Pure PyTorch reference returning `(q_row, s_row, q_col, s_col, s_global, post_rht_amax)`."""
    R, C = xc.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)

    xf = xc.float()
    if fuse_mode == 1:
        xf = F.relu(xf).square()
    elif fuse_mode == 2:
        xf = torch.where(xf > 0.0, dac.float() * (2.0 * xf), torch.zeros_like(xf))

    if s_global_override is not None:
        s_global = s_global_override.reshape(1).to(device=xc.device, dtype=torch.float32)
    else:
        pre_amax = xf.abs().max() if xf.numel() > 0 else torch.zeros((), device=xc.device, dtype=torch.float32)
        if use_rht:
            pre_amax = pre_amax * 2.5
        s_global = torch.clamp(pre_amax / NVFP4_MAX_PRODUCT, min=1e-12).reshape(1).to(dtype=torch.float32)

    x_pad = F.pad(xf, (0, 0, 0, R_pad - R)) if R_pad != R else xf
    post_rht_max = 0.0

    if need_row:
        x_blk = x_pad.view(R_pad, C // 16, 16)
        if use_rht:
            x_blk = x_blk @ get_rht16_matrix(xc.device)
        blk_amax = x_blk.abs().max(dim=-1).values
        post_rht_max = max(post_rht_max, _safe_finite_max_scalar(blk_amax))
        s_blk_fp8 = torch.clamp(blk_amax / (6.0 * s_global), 0.0, 448.0).to(torch.float8_e4m3fn)
        s_eff = s_blk_fp8.float() * s_global
        inv_eff = torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff))
        u = x_blk * inv_eff.unsqueeze(-1)
        if use_sr:
            gen = torch.Generator(device=xc.device).manual_seed(int(sr_seed) & 0x7FFFFFFF)
            nib = _quantize_e2m1_sr_pytorch(u, torch.rand(u.shape, device=xc.device, generator=gen))
        else:
            nib = _quantize_e2m1_rtn_pytorch(u)
        nib_2 = nib.view(R_pad, C // 2, 2)
        q_row = ((nib_2[..., 0] & 0x0F) | ((nib_2[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
        s_row = _to_blocked_e4m3_reference(s_blk_fp8)
    else:
        q_row = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
        s_row = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)

    if need_col:
        xt_blk = x_pad.t().contiguous().view(C, R_pad // 16, 16)
        if use_rht:
            xt_blk = xt_blk @ get_rht16_matrix(xc.device)
        blk_amax = xt_blk.abs().max(dim=-1).values
        post_rht_max = max(post_rht_max, _safe_finite_max_scalar(blk_amax))
        s_blk_fp8 = torch.clamp(blk_amax / (6.0 * s_global), 0.0, 448.0).to(torch.float8_e4m3fn)
        s_eff = s_blk_fp8.float() * s_global
        inv_eff = torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff))
        u = xt_blk * inv_eff.unsqueeze(-1)
        if use_sr:
            gen = torch.Generator(device=xc.device).manual_seed((int(sr_seed) ^ 0x5A5A5A5A) & 0x7FFFFFFF)
            nib = _quantize_e2m1_sr_pytorch(u, torch.rand(u.shape, device=xc.device, generator=gen))
        else:
            nib = _quantize_e2m1_rtn_pytorch(u)
        nib_2 = nib.view(C, R_pad // 2, 2)
        q_col = ((nib_2[..., 0] & 0x0F) | ((nib_2[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
        s_col = _to_blocked_e4m3_reference(s_blk_fp8)
    else:
        q_col = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
        s_col = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)

    return q_row, s_row, q_col, s_col, s_global, post_rht_max


def _launch_single_load_cuda(
    xc: torch.Tensor,
    dac: torch.Tensor,
    amax_i32_ptr: torch.Tensor,
    next_amax_i32_ptr: torch.Tensor,
    scale_mult: float,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    track_next_amax: bool,
    is_delayed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    R, C = xc.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    num_c_atoms = _ceil_div(C, 64)
    num_r_atoms = R_pad // 64 if need_col else 1

    s_global = torch.empty((1,), device=xc.device, dtype=torch.float32)
    if need_row:
        q_row_u8 = torch.empty((R_pad, C // 2), device=xc.device, dtype=torch.uint8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=xc.device, dtype=torch.uint8)
    else:
        q_row_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)
        s_row_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

    if need_col:
        q_col_u8 = torch.empty((C, R_pad // 2), device=xc.device, dtype=torch.uint8)
        s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=xc.device, dtype=torch.uint8)
    else:
        q_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)
        s_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

    q64_mat = get_rht64_block_diag_bf16(xc.device) if use_rht else xc
    use_ptx = _is_blackwell_cuda(xc.device)
    # Asymmetric warp count on sm_103: nw=4 for plain/relu2_fwd (168 regs, 0 spills),
    # nw=8 for relu2_bwd (116 regs, 0 spills, 1.57x faster than REF!).
    nw = 8 if int(fuse_mode) == 2 else 4

    q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
    s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
    q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u8.view(torch.uint16)
    s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u8.view(-1).view(torch.uint32)

    _nvfp4_single_load_128x128_kernel[(num_r_tiles, num_c_tiles)](
        xc,
        dac,
        q64_mat,
        amax_i32_ptr,
        next_amax_i32_ptr,
        s_global,
        q_row_u16,
        s_row_u32,
        q_col_u16,
        s_col_u32,
        R,
        R_pad,
        C,
        num_c_atoms,
        num_r_atoms,
        int(sr_seed) & 0x7FFFFFFF,
        float(scale_mult),
        FUSE_MODE=int(fuse_mode),
        USE_RHT=bool(use_rht),
        USE_SR=bool(use_sr),
        USE_PTX=use_ptx,
        NEED_ROW=bool(need_row),
        NEED_COL=bool(need_col),
        TRACK_NEXT_AMAX=bool(track_next_amax),
        IS_DELAYED=bool(is_delayed),
        num_warps=nw,
    )
    return (
        q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
        s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
        q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
        s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
        s_global,
    )


# =============================================================================
# 3. torch.library.custom_op Registrations (AutocastCUDA + Non-Aliasing Fake)
# =============================================================================


@torch.library.custom_op("gb300_lab::nvfp4_single_load_dual_v1", mutates_args=())
def _nvfp4_single_load_dual_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 2-pass single-load Dual-Axis NVFP4 quantizer (100% bit-exact vs `_nvfp4_quant_dual_v1`)."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    dac = (
        (da.to(dtype=target_dtype) if da.dtype != target_dtype else da).contiguous()
        if int(fuse_mode) == 2
        else xc
    )
    R, C = xc.shape
    if need_row and (C % 64 != 0):
        raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C}")
    if need_col and (C % 16 != 0):
        raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C}")
    if not need_row and not need_col:
        return (
            torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            torch.full((1,), 1e-12, device=xc.device, dtype=torch.float32),
        )

    if _HAS_TRITON and xc.is_cuda and R > 0 and C > 0:
        N = R * C
        amax_i32 = torch.zeros((1,), device=xc.device, dtype=torch.int32)
        n_amax_progs = min(max(1, _ceil_div(N, 8192)), 592)
        _nvfp4_fused_amax_kernel[(n_amax_progs,)](
            xc, dac, amax_i32, N,
            FUSE_MODE=int(fuse_mode),
            BLOCK=8192,
            num_warps=8,
        )
        scale_mult = (2.5 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
        return _launch_single_load_cuda(
            xc, dac, amax_i32, amax_i32, scale_mult,
            int(fuse_mode), bool(use_rht), bool(use_sr), int(sr_seed),
            bool(need_row), bool(need_col), False,
        )

    q_row, s_row, q_col, s_col, s_global, _ = _nvfp4_single_load_pytorch_impl(
        xc, dac, int(fuse_mode), bool(use_rht), bool(use_sr), int(sr_seed), bool(need_row), bool(need_col),
    )
    return q_row, s_row, q_col, s_col, s_global


@_nvfp4_single_load_dual_v1.register_fake
def _(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
):
    R, C = x.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    num_c_atoms = _ceil_div(C, 64)
    num_r_atoms = R_pad // 64 if need_col else 1
    q_row = torch.empty((R_pad, C // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((C, R_pad // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    s_global = torch.empty((1,), device=x.device, dtype=torch.float32)
    return q_row, s_row, q_col, s_col, s_global


_GB300_LAB_W6_AUTOCAST_LIB = torch.library.Library("gb300_lab", "IMPL")


def _nvfp4_single_load_dual_autocast_cuda(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    x_c = x.to(dtype=dt) if (x.is_cuda and x.is_floating_point() and x.dtype != dt) else x
    da_c = (
        da.to(dtype=dt)
        if (int(fuse_mode) == 2 and da.is_cuda and da.is_floating_point() and da.dtype != dt)
        else da
    )
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_single_load_dual_v1(
            x_c, da_c, fuse_mode, use_rht, use_sr, sr_seed, need_row, need_col
        )


_GB300_LAB_W6_AUTOCAST_LIB.impl(
    "nvfp4_single_load_dual_v1",
    _nvfp4_single_load_dual_autocast_cuda,
    "AutocastCUDA",
)


@torch.library.custom_op("gb300_lab::nvfp4_rotate_amax_ring_v1", mutates_args=("amax_ring",))
def _nvfp4_rotate_amax_ring_v1(amax_ring: torch.Tensor) -> None:
    """In-place 1-CTA rotation of `[N_SITES, 6]` `int32` 4-step sliding-window GPU `amax_ring`."""
    if amax_ring.ndim != 2 or amax_ring.shape[1] != NVFP4_RING_SLOTS or amax_ring.dtype != torch.int32:
        raise ValueError(
            f"Expected amax_ring [N_SITES, {NVFP4_RING_SLOTS}] int32, got {tuple(amax_ring.shape)} {amax_ring.dtype}"
        )
    if not amax_ring.is_contiguous():
        raise ValueError("amax_ring must be contiguous")
    n_sites = int(amax_ring.shape[0])
    if _HAS_TRITON and amax_ring.is_cuda and (n_sites & (n_sites - 1) == 0) and n_sites > 0:
        _rotate_amax_ring_kernel[(1,)](amax_ring, N_SITES=n_sites, num_warps=1)
        return

    # Pure PyTorch fallback (CPU or non-power-of-2 N_SITES)
    nxt = amax_ring[:, 5].clone()
    has_nxt = nxt > 0
    h0 = amax_ring[:, 0].clone()
    h1 = amax_ring[:, 1].clone()
    h2 = amax_ring[:, 2].clone()
    h3 = amax_ring[:, 3].clone()
    is_init = h0 == 0
    nh0 = torch.where(has_nxt, nxt, h0)
    nh1 = torch.where(has_nxt, torch.where(is_init, nxt, h0), h1)
    nh2 = torch.where(has_nxt, torch.where(is_init, nxt, h1), h2)
    nh3 = torch.where(has_nxt, torch.where(is_init, nxt, h2), h3)
    cur = torch.maximum(torch.maximum(nh0, nh1), torch.maximum(nh2, nh3))
    amax_ring[:, 0] = nh0
    amax_ring[:, 1] = nh1
    amax_ring[:, 2] = nh2
    amax_ring[:, 3] = nh3
    amax_ring[:, 4] = cur
    amax_ring[:, 5].zero_()


@_nvfp4_rotate_amax_ring_v1.register_fake
def _(amax_ring: torch.Tensor) -> None:
    return None


@torch.library.custom_op("gb300_lab::nvfp4_single_load_delayed_v1", mutates_args=("amax_ring",))
def _nvfp4_single_load_delayed_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass zero-`amax` single-load Dual-Axis NVFP4 quantizer backed by 4-step GPU `amax_ring`.

    - First call for `(amax_ring, site_idx)` (or `force_exact_amax=True`) runs exact 2-pass
      seeding (`_nvfp4_fused_amax_kernel` + `NP128(TRACK_NEXT_AMAX=True)`) and initializes
      `amax_ring[site_idx, :5]` with the exact post-RHT amax on GPU (0 CPU-GPU syncs!).
    - Subsequent calls (including `TrunkCUDAGraph` replay & `torch.compile(fullgraph=True)`) run
      in **1 single pass** reading `amax_ring[site_idx, 4]` and updating `amax_ring[site_idx, 5]`
      via predicated check-before-atomic!
    """
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    if amax_ring.ndim != 2 or amax_ring.shape[1] != NVFP4_RING_SLOTS or amax_ring.dtype != torch.int32:
        raise ValueError(
            f"Expected amax_ring [N_SITES, {NVFP4_RING_SLOTS}] int32, got {tuple(amax_ring.shape)} {amax_ring.dtype}"
        )
    s_idx = int(site_idx)
    if s_idx < 0 or s_idx >= int(amax_ring.shape[0]):
        raise ValueError(f"site_idx={s_idx} out of range for amax_ring.shape[0]={amax_ring.shape[0]}")

    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    dac = (
        (da.to(dtype=target_dtype) if da.dtype != target_dtype else da).contiguous()
        if int(fuse_mode) == 2
        else xc
    )
    R, C = xc.shape
    if need_row and (C % 64 != 0):
        raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C}")
    if need_col and (C % 16 != 0):
        raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C}")
    if not need_row and not need_col:
        return (
            torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            torch.full((1,), 1e-12, device=xc.device, dtype=torch.float32),
        )

    eff_seed = _next_wave6_sr_seed() if (use_sr and auto_sr) else int(sr_seed)
    seeded = _is_ring_site_seeded(amax_ring, s_idx)
    use_exact_path = bool(force_exact_amax) or (not seeded)

    if _HAS_TRITON and xc.is_cuda and R > 0 and C > 0:
        if use_exact_path:
            N = R * C
            amax_i32 = torch.zeros((1,), device=xc.device, dtype=torch.int32)
            n_amax_progs = min(max(1, _ceil_div(N, 8192)), 592)
            _nvfp4_fused_amax_kernel[(n_amax_progs,)](
                xc, dac, amax_i32, N,
                FUSE_MODE=int(fuse_mode),
                BLOCK=8192,
                num_warps=8,
            )
            scale_mult = (2.5 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
            # Write exact post-RHT max into slot 5 during Step-0 seed!
            if not force_exact_amax:
                amax_ring[s_idx, 5:6].zero_()
            res = _launch_single_load_cuda(
                xc, dac, amax_i32, amax_ring[s_idx, 5:6], scale_mult,
                int(fuse_mode), bool(use_rht), bool(use_sr), eff_seed,
                bool(need_row), bool(need_col), not bool(force_exact_amax),
            )
            if not force_exact_amax:
                # Immediately broadcast exact Step-0 post-RHT amax into slots 0..4 (0 CPU-GPU syncs!)
                # so even two back-to-back calls without an intervening rotate read valid Step-0 scale!
                amax_ring[s_idx, :5].copy_(amax_ring[s_idx, 5:6].expand(5))
                amax_ring[s_idx, 5:6].zero_()
                if not torch.cuda.is_current_stream_capturing():
                    _mark_ring_site_seeded(amax_ring, s_idx)
            return res

        # 1-PASS ZERO-`amax` FAST PATH (CUDAGraph & torch.compile safe!)
        scale_mult = float(headroom) / NVFP4_MAX_PRODUCT
        return _launch_single_load_cuda(
            xc, dac, amax_ring[s_idx, 4:5], amax_ring[s_idx, 5:6], scale_mult,
            int(fuse_mode), bool(use_rht), bool(use_sr), eff_seed,
            bool(need_row), bool(need_col), True, is_delayed=True,
        )

    # Pure PyTorch reference fallback (CPU or R == 0)
    if use_exact_path:
        q_row, s_row, q_col, s_col, s_global, post_max = _nvfp4_single_load_pytorch_impl(
            xc, dac, int(fuse_mode), bool(use_rht), bool(use_sr), eff_seed, bool(need_row), bool(need_col),
            s_global_override=None,
        )
        if not force_exact_amax:
            amax_ring[s_idx, :5] = _float_to_pos_i32(post_max)
            amax_ring[s_idx, 5] = 0
            if post_max > 0.0:
                _mark_ring_site_seeded(amax_ring, s_idx)
        return q_row, s_row, q_col, s_col, s_global

    active_f32 = amax_ring[s_idx, 4:5].view(torch.float32).to(device=xc.device)
    s_glob_override = torch.where(
        active_f32 > 0.0,
        torch.clamp(active_f32 * (float(headroom) / NVFP4_MAX_PRODUCT), min=1e-12),
        torch.full_like(active_f32, 1.0 / 6.0),
    )
    q_row, s_row, q_col, s_col, s_global, post_max = _nvfp4_single_load_pytorch_impl(
        xc, dac, int(fuse_mode), bool(use_rht), bool(use_sr), eff_seed, bool(need_row), bool(need_col),
        s_global_override=s_glob_override,
    )
    post_i32 = _float_to_pos_i32(post_max)
    cur_nxt = int(amax_ring[s_idx, 5].item())
    if post_i32 > cur_nxt:
        amax_ring[s_idx, 5] = post_i32
    return q_row, s_row, q_col, s_col, s_global


@_nvfp4_single_load_delayed_v1.register_fake
def _(
    x: torch.Tensor,
    da: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
):
    R, C = x.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    num_c_atoms = _ceil_div(C, 64)
    num_r_atoms = R_pad // 64 if need_col else 1
    q_row = torch.empty((R_pad, C // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((C, R_pad // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    s_global = torch.empty((1,), device=x.device, dtype=torch.float32)
    return q_row, s_row, q_col, s_col, s_global


def _nvfp4_single_load_delayed_autocast_cuda(
    x: torch.Tensor,
    da: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    x_c = x.to(dtype=dt) if (x.is_cuda and x.is_floating_point() and x.dtype != dt) else x
    da_c = (
        da.to(dtype=dt)
        if (int(fuse_mode) == 2 and da.is_cuda and da.is_floating_point() and da.dtype != dt)
        else da
    )
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_single_load_delayed_v1(
            x_c, da_c, amax_ring, site_idx, headroom, fuse_mode,
            use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax,
        )


_GB300_LAB_W6_AUTOCAST_LIB.impl(
    "nvfp4_single_load_delayed_v1",
    _nvfp4_single_load_delayed_autocast_cuda,
    "AutocastCUDA",
)


def nvfp4_single_load_quant_dual(
    x: torch.Tensor,
    da: torch.Tensor | None = None,
    *,
    fuse_mode: int = 0,
    use_rht: bool = True,
    use_sr: bool = False,
    sr_seed: int = 0,
    need_row: bool = True,
    need_col: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Public exact 2-pass single-load Dual-Axis NVFP4 quantizer (`torch.equal` parity vs `_nvfp4_quant_dual_v1`)."""
    da_arg = da if (da is not None and int(fuse_mode) == 2) else x.new_empty((0,))
    return _nvfp4_single_load_dual_v1(
        x, da_arg, int(fuse_mode), bool(use_rht), bool(use_sr), int(sr_seed), bool(need_row), bool(need_col)
    )


def nvfp4_single_load_quant_delayed(
    x: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    *,
    da: torch.Tensor | None = None,
    headroom: float = 1.5,
    fuse_mode: int = 0,
    use_rht: bool = True,
    use_sr: bool = False,
    auto_sr: bool = False,
    sr_seed: int = 0,
    need_row: bool = True,
    need_col: bool = True,
    force_exact_amax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Public 1-pass zero-`amax` single-load Dual-Axis NVFP4 quantizer backed by GPU `amax_ring`."""
    da_arg = da if (da is not None and int(fuse_mode) == 2) else x.new_empty((0,))
    return _nvfp4_single_load_delayed_v1(
        x, da_arg, amax_ring, int(site_idx), float(headroom), int(fuse_mode),
        bool(use_rht), bool(use_sr), bool(auto_sr), int(sr_seed),
        bool(need_row), bool(need_col), bool(force_exact_amax),
    )


@torch.library.custom_op("gb300_lab::wave6_fused_rmsnorm_nvfp4_quant_v1", mutates_args=())
def _wave6_fused_rmsnorm_nvfp4_quant_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wave 6A 2-stage coalesced `128x128` `tcgen05` + `uint32` `(Add+)RMSNorm + Q64 RHT + Dual-Axis NVFP4`."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    rc = (
        (residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual).contiguous()
        if has_residual
        else xc
    )
    wc = weight.contiguous()
    R, D = xc.shape
    if D % 64 != 0:
        raise ValueError(f"Wave 6A Fused RMSNorm+NVFP4 requires D % 64 == 0, got D={D}")

    if not (_HAS_TRITON and xc.is_cuda and D <= 4096 and R > 0 and (need_row or need_col)):
        return _fused_rmsnorm_nvfp4_quant_v1(
            xc, rc, wc, float(eps),
            bool(has_residual), bool(store_x_sum), bool(store_rstd),
            bool(use_rht), bool(need_row), bool(need_col),
        )

    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    num_c_atoms = D // 64
    num_r_atoms = R_pad // 64 if need_col else 1

    # Stage 1: 100%-coalesced Add+RMSNorm stats -> x_sum, rstd, s_global_row, s_global_col (ZERO atomics!)
    x_sum_buf = torch.empty((R, D), device=xc.device, dtype=target_dtype)
    rstd_buf = torch.empty((R,), device=xc.device, dtype=torch.float32)
    s_global_row = torch.empty((1,), device=xc.device, dtype=torch.float32)
    s_global_col = torch.empty((1,), device=xc.device, dtype=torch.float32)

    block_d = triton.next_power_of_2(D)
    block_r = 2 if block_d >= 4096 else 4
    nw_s1 = 8 if block_d >= 2048 else 4
    _add_rmsnorm_stats_kernel[(_ceil_div(R, block_r),)](
        xc, rc, wc, x_sum_buf, rstd_buf, s_global_row, s_global_col,
        R,
        eps=float(eps),
        D=D,
        BLOCK_R=block_r,
        BLOCK_D=block_d,
        SQRT_D_OVER_MAX=math.sqrt(float(D)) / NVFP4_MAX_PRODUCT,
        HAS_RESIDUAL=bool(has_residual),
        USE_RHT=bool(use_rht),
        num_warps=nw_s1,
    )

    # Stage 2: L2-hot 128x128 single-load tcgen05 Q64 RHT + coalesced uint32 SWIZZLE_32_4_4 scale stores!
    if need_row:
        q_row_u8 = torch.empty((R_pad, D // 2), device=xc.device, dtype=torch.uint8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=xc.device, dtype=torch.uint8)
    else:
        q_row_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)
        s_row_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

    if need_col:
        q_col_u8 = torch.empty((D, R_pad // 2), device=xc.device, dtype=torch.uint8)
        s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=xc.device, dtype=torch.uint8)
    else:
        q_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)
        s_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

    q64_mat = get_rht64_block_diag_bf16(xc.device) if use_rht else xc
    use_ptx = _is_blackwell_cuda(xc.device)
    q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
    s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
    q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u8.view(torch.uint16)
    s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u8.view(-1).view(torch.uint32)

    _rmsnorm_nvfp4_single_load_128x128_kernel[(num_r_tiles, num_c_tiles)](
        x_sum_buf, rstd_buf, wc, q64_mat, s_global_row, s_global_col,
        q_row_u16, s_row_u32, q_col_u16, s_col_u32,
        R, R_pad, D, num_c_atoms, num_r_atoms,
        USE_RHT=bool(use_rht),
        USE_PTX=use_ptx,
        NEED_ROW=bool(need_row),
        NEED_COL=bool(need_col),
        num_warps=4,
    )
    return (
        x_sum_buf if store_x_sum else torch.empty((0,), device=xc.device, dtype=target_dtype),
        rstd_buf if store_rstd else torch.empty((0,), device=xc.device, dtype=torch.float32),
        q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
        s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
        q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
        s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
        s_global_row,
        s_global_col,
    )


@_wave6_fused_rmsnorm_nvfp4_quant_v1.register_fake
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
):
    R, D = x.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    num_c_atoms = D // 64
    num_r_atoms = R_pad // 64 if need_col else 1
    out_dt = _resolve_cuda_compute_dtype(x)
    x_sum = torch.empty((R, D), device=x.device, dtype=out_dt) if store_x_sum else torch.empty((0,), device=x.device, dtype=out_dt)
    rstd = torch.empty((R,), device=x.device, dtype=torch.float32) if store_rstd else torch.empty((0,), device=x.device, dtype=torch.float32)
    q_row = torch.empty((R_pad, D // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((D, R_pad // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    s_global_row = torch.empty((1,), device=x.device, dtype=torch.float32)
    s_global_col = torch.empty((1,), device=x.device, dtype=torch.float32)
    return x_sum, rstd, q_row, s_row, q_col, s_col, s_global_row, s_global_col


def _wave6_fused_rmsnorm_nvfp4_autocast_cuda(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    x_c = x.to(dtype=dt) if (x.is_cuda and x.is_floating_point() and x.dtype != dt) else x
    r_c = (
        residual.to(dtype=dt)
        if (has_residual and residual.is_cuda and residual.is_floating_point() and residual.dtype != dt)
        else residual
    )
    # Keep RMSNorm `weight` in original precision (FP32)!
    with torch.amp.autocast("cuda", enabled=False):
        return _wave6_fused_rmsnorm_nvfp4_quant_v1(
            x_c, r_c, weight, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col
        )


_GB300_LAB_W6_AUTOCAST_LIB.impl(
    "wave6_fused_rmsnorm_nvfp4_quant_v1",
    _wave6_fused_rmsnorm_nvfp4_autocast_cuda,
    "AutocastCUDA",
)


def wave6_fused_add_rmsnorm_nvfp4_quant(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    store_x_sum: bool = True,
    store_rstd: bool = True,
    use_rht: bool = True,
    need_row: bool = True,
    need_col: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Public entrypoint for Wave 6A 2-stage coalesced `128x128` `uint32` `(Add+)RMSNorm + Q64 RHT + Dual-Axis NVFP4`."""
    has_res = residual is not None
    res_arg = residual if has_res else x.new_empty((0,))
    return _wave6_fused_rmsnorm_nvfp4_quant_v1(
        x, res_arg, weight, float(eps), has_res,
        bool(store_x_sum), bool(store_rstd), bool(use_rht), bool(need_row), bool(need_col),
    )


# =============================================================================
# 4. Autograd Functions: Wave 6A Fused (Add+RMSNorm) + NVFP4 ReLU^2 MLP
# =============================================================================


class _Wave6FusedAddRMSNormNVFP4ReLU2MLPFn(torch.autograd.Function):
    """Fuses `(Add+RMSNorm) + Single-Load Zero-amax NVFP4 ReLU^2 MLP` (`fwd+bwd`, 0 BF16 `h2`/`a`/`dh` writes!)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,           # [M, K] bf16/fp32
        res_2d: torch.Tensor,         # [M, K] bf16/fp32
        nw: torch.Tensor,             # [K] fp32 RMSNorm weight
        w1: torch.Tensor,             # [H, K] fp32/bf16
        w2: torch.Tensor,             # [K, H] fp32/bf16
        amax_ring: torch.Tensor | None,
        eps: float,
        use_rht: bool,
        use_bwd_sr: bool,
        use_delayed_amax: bool,
        headrooms: tuple[float, ...],
        need_dx: bool,
        need_dres: bool,
        need_dnw: bool,
        need_dw1: bool,
        need_dw2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        need_norm_bwd = bool(need_dx or need_dres or need_dnw)
        need_dh = bool(need_norm_bwd or need_dw1)
        need_bwd = bool(need_dh or need_dw2)
        empty = x_2d.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            if delayed and (not _is_checkpoint_recomputing()):
                assert amax_ring is not None
                _nvfp4_rotate_amax_ring_v1(amax_ring)

            # 1. Wave 6A 2-stage coalesced 128x128 uint32 Add+RMSNorm + Q64 RHT + Dual-Axis NVFP4 (ZERO h2 BF16 write, ZERO amax!)
            x_sum, rstd, h2_row, sh2_row, h2_col_t, sh2_col, sh2_g_row, sh2_g_col = _wave6_fused_rmsnorm_nvfp4_quant_v1(
                x_2d, res_2d, nw, float(eps),
                True, True, need_norm_bwd, bool(use_rht), True, bool(need_dw1),
            )

            # 2. Single-load Dual-Axis NVFP4 for w1
            if delayed:
                assert amax_ring is not None
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_single_load_delayed_v1(
                    w1, empty, amax_ring, SITE_W1, float(headrooms[SITE_W1]), 0,
                    bool(use_rht), False, False, 0, True, need_norm_bwd, False,
                )
            else:
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_single_load_dual_v1(
                    w1, empty, 0, bool(use_rht), False, 0, True, need_norm_bwd,
                )
            h_pre_pad = _nvfp4_scaled_mm_fast(h2_row, sh2_row, sh2_g_row, w1_row.t(), sw1_row, sw1_g)
            del h2_row, sh2_row, sh2_g_row, w1_row, sw1_row
            h_pre = h_pre_pad.narrow(0, 0, M) if h_pre_pad.shape[0] != M else h_pre_pad

            # 3. Single-load Fused ReLU^2 + Q64 RHT + Dual-Axis NVFP4 for h_pre & w2
            if delayed:
                assert amax_ring is not None
                a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_single_load_delayed_v1(
                    h_pre, empty, amax_ring, SITE_A, float(headrooms[SITE_A]), 1,
                    bool(use_rht), False, False, 0, True, bool(need_dw2), False,
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_single_load_delayed_v1(
                    w2, empty, amax_ring, SITE_W2, float(headrooms[SITE_W2]), 0,
                    bool(use_rht), False, False, 0, True, need_dh, False,
                )
            else:
                a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_single_load_dual_v1(
                    h_pre, empty, 1, bool(use_rht), False, 0, True, bool(need_dw2),
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_single_load_dual_v1(
                    w2, empty, 0, bool(use_rht), False, 0, True, need_dh,
                )
            mlp_out = _nvfp4_scaled_mm_fast(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g)
            del a_row, sa_row, w2_row, sw2_row
            if mlp_out.shape[0] != M:
                mlp_out = mlp_out.narrow(0, 0, M)

        if need_bwd:
            ctx.save_for_backward(
                x_sum if need_norm_bwd else empty,
                rstd if need_norm_bwd else empty,
                nw if need_norm_bwd else empty,
                h_pre if need_dh else empty,
                h2_col_t, sh2_col, sh2_g_col,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
            )
            # Keep non-differentiable mutated `amax_ring` off `save_for_backward` (avoids version counter errors!)
            ctx.amax_ring = amax_ring
            ctx.meta = (
                M, bool(use_rht), bool(use_bwd_sr), delayed, headrooms,
                x_2d.dtype, res_2d.dtype, nw.dtype, w1.dtype, w2.dtype,
            )
        return x_sum, mlp_out

    @staticmethod
    def backward(ctx: Any, grad_x_sum: torch.Tensor | None, grad_mlp_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dres = bool(ctx.needs_input_grad[1])
        need_dnw = bool(ctx.needs_input_grad[2])
        need_dw1 = bool(ctx.needs_input_grad[3])
        need_dw2 = bool(ctx.needs_input_grad[4])
        need_norm_bwd = need_dx or need_dres or need_dnw
        need_dh = need_norm_bwd or need_dw1
        if not (need_dh or need_dw2):
            return (None,) * 16

        (
            x_sum, rstd, nw, h_pre,
            h2_col_t, sh2_col, sh2_g,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
        ) = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        M, use_rht, use_bwd_sr, delayed, headrooms, x_dtype, res_dtype, nw_dtype, w1_dtype, w2_dtype = ctx.meta

        if grad_mlp_out is None:
            dx_in = grad_x_sum.to(dtype=x_dtype) if (need_dx and grad_x_sum is not None) else None
            dr_in = grad_x_sum.to(dtype=res_dtype) if (need_dres and grad_x_sum is not None) else None
            dnw = torch.zeros_like(nw, dtype=nw_dtype) if need_dnw else None
            return (dx_in, dr_in, dnw, None, None) + (None,) * 11

        dy = grad_mlp_out.contiguous()
        empty = dy.new_empty((0,))

        dx_out = None
        dres_out = None
        dnw_out = None
        dw1_out = None
        dw2_out = None

        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_single_load_delayed_v1(
                    dy, empty, amax_ring, SITE_DY, float(headrooms[SITE_DY]), 0,
                    use_rht, use_bwd_sr, True, 0, need_dh, need_dw2, False,
                )
            else:
                seed_dy = _next_wave6_sr_seed() if use_bwd_sr else 0
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_single_load_dual_v1(
                    dy, empty, 0, use_rht, use_bwd_sr, seed_dy, need_dh, need_dw2,
                )

            if need_dw2:
                dw2_out = _nvfp4_wgrad_scaled_mm(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, w2_dtype)
            del dy_col_t, sdy_col

            if need_dh:
                da_pad = _nvfp4_scaled_mm_fast(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                del dy_row, sdy_row
                da = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad

                if delayed:
                    assert amax_ring is not None
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_single_load_delayed_v1(
                        h_pre, da, amax_ring, SITE_DH, float(headrooms[SITE_DH]), 2,
                        use_rht, use_bwd_sr, True, 0, need_norm_bwd, need_dw1, False,
                    )
                else:
                    seed_dh = _next_wave6_sr_seed() if use_bwd_sr else 0
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_single_load_dual_v1(
                        h_pre, da, 2, use_rht, use_bwd_sr, seed_dh, need_norm_bwd, need_dw1,
                    )
                del da, da_pad

                if need_dw1:
                    dw1_out = _nvfp4_wgrad_scaled_mm(dh_col_t, sdh_col, sdh_g, h2_col_t.t(), sh2_col, sh2_g, w1_dtype)
                del dh_col_t, sdh_col

                if need_norm_bwd:
                    dh2_pad = _nvfp4_scaled_mm_fast(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    del dh_row, sdh_row
                    dh2 = dh2_pad.narrow(0, 0, M) if dh2_pad.shape[0] != M else dh2_pad
                    has_gx = grad_x_sum is not None
                    gx_arg = (
                        (grad_x_sum.to(dtype=dh2.dtype) if grad_x_sum.dtype != dh2.dtype else grad_x_sum).contiguous()
                        if has_gx
                        else dh2
                    )
                    dx_sum, dnw_raw = _rmsnorm_bwd_multi_v1(
                        x_sum, nw, dh2, dh2, dh2, dh2, gx_arg, rstd,
                        False, False, False, has_gx,
                    )
                    del dh2, dh2_pad
                    if need_dx:
                        dx_out = dx_sum.to(dtype=x_dtype) if dx_sum.dtype != x_dtype else dx_sum
                    if need_dres:
                        dres_out = dx_sum.to(dtype=res_dtype) if dx_sum.dtype != res_dtype else dx_sum
                    if need_dnw:
                        dnw_out = dnw_raw.to(dtype=nw_dtype) if dnw_raw.dtype != nw_dtype else dnw_raw

        return (dx_out, dres_out, dnw_out, dw1_out, dw2_out) + (None,) * 11


class _Wave6NVFP4ReLU2MLPFn(torch.autograd.Function):
    """Standalone Wave 6A single-load NVFP4 `w2(relu^2(w1(x)))` (used when `norm2` is not fused)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        amax_ring: torch.Tensor | None,
        use_rht: bool,
        use_bwd_sr: bool,
        use_delayed_amax: bool,
        headrooms: tuple[float, ...],
        need_dx: bool,
        need_dw1: bool,
        need_dw2: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        need_dh = bool(need_dx or need_dw1)
        need_bwd = bool(need_dh or need_dw2)
        empty = x_2d.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                if not _is_checkpoint_recomputing():
                    _nvfp4_rotate_amax_ring_v1(amax_ring)
                x_row, sx_row, x_col_t, sx_col, sx_g = _nvfp4_single_load_delayed_v1(
                    x_2d, empty, amax_ring, SITE_X, float(headrooms[SITE_X]), 0,
                    bool(use_rht), False, False, 0, True, bool(need_dw1), False,
                )
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_single_load_delayed_v1(
                    w1, empty, amax_ring, SITE_W1, float(headrooms[SITE_W1]), 0,
                    bool(use_rht), False, False, 0, True, bool(need_dx), False,
                )
            else:
                x_row, sx_row, x_col_t, sx_col, sx_g = _nvfp4_single_load_dual_v1(
                    x_2d, empty, 0, bool(use_rht), False, 0, True, bool(need_dw1),
                )
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_single_load_dual_v1(
                    w1, empty, 0, bool(use_rht), False, 0, True, bool(need_dx),
                )
            h_pre_pad = _nvfp4_scaled_mm_fast(x_row, sx_row, sx_g, w1_row.t(), sw1_row, sw1_g)
            del x_row, sx_row, w1_row, sw1_row
            h_pre = h_pre_pad.narrow(0, 0, M) if h_pre_pad.shape[0] != M else h_pre_pad

            if delayed:
                assert amax_ring is not None
                a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_single_load_delayed_v1(
                    h_pre, empty, amax_ring, SITE_A, float(headrooms[SITE_A]), 1,
                    bool(use_rht), False, False, 0, True, bool(need_dw2), False,
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_single_load_delayed_v1(
                    w2, empty, amax_ring, SITE_W2, float(headrooms[SITE_W2]), 0,
                    bool(use_rht), False, False, 0, True, need_dh, False,
                )
            else:
                a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_single_load_dual_v1(
                    h_pre, empty, 1, bool(use_rht), False, 0, True, bool(need_dw2),
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_single_load_dual_v1(
                    w2, empty, 0, bool(use_rht), False, 0, True, need_dh,
                )
            y = _nvfp4_scaled_mm_fast(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g)
            del a_row, sa_row, w2_row, sw2_row
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)

        if need_bwd:
            ctx.save_for_backward(
                h_pre if need_dh else empty,
                x_col_t, sx_col, sx_g,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
            )
            ctx.amax_ring = amax_ring
            ctx.meta = (M, bool(use_rht), bool(use_bwd_sr), delayed, headrooms, x_2d.dtype, w1.dtype, w2.dtype)
        return y

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw1 = bool(ctx.needs_input_grad[1])
        need_dw2 = bool(ctx.needs_input_grad[2])
        need_dh = need_dx or need_dw1
        if grad_out is None or not (need_dh or need_dw2):
            return (None,) * 11

        (
            h_pre,
            x_col_t, sx_col, sx_g,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
        ) = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        M, use_rht, use_bwd_sr, delayed, headrooms, x_dtype, w1_dtype, w2_dtype = ctx.meta
        dy = grad_out.contiguous()
        empty = dy.new_empty((0,))

        dx = None
        dw1 = None
        dw2 = None
        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_single_load_delayed_v1(
                    dy, empty, amax_ring, SITE_DY, float(headrooms[SITE_DY]), 0,
                    use_rht, use_bwd_sr, True, 0, need_dh, need_dw2, False,
                )
            else:
                seed_dy = _next_wave6_sr_seed() if use_bwd_sr else 0
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_single_load_dual_v1(
                    dy, empty, 0, use_rht, use_bwd_sr, seed_dy, need_dh, need_dw2,
                )

            if need_dw2:
                dw2 = _nvfp4_wgrad_scaled_mm(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, w2_dtype)
            del dy_col_t, sdy_col

            if need_dh:
                da_pad = _nvfp4_scaled_mm_fast(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                del dy_row, sdy_row
                da = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad

                if delayed:
                    assert amax_ring is not None
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_single_load_delayed_v1(
                        h_pre, da, amax_ring, SITE_DH, float(headrooms[SITE_DH]), 2,
                        use_rht, use_bwd_sr, True, 0, need_dx, need_dw1, False,
                    )
                else:
                    seed_dh = _next_wave6_sr_seed() if use_bwd_sr else 0
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_single_load_dual_v1(
                        h_pre, da, 2, use_rht, use_bwd_sr, seed_dh, need_dx, need_dw1,
                    )
                del da, da_pad

                if need_dx:
                    dx_pad = _nvfp4_scaled_mm_fast(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    dx = dx_pad.narrow(0, 0, M) if dx_pad.shape[0] != M else dx_pad
                    if dx.dtype != x_dtype:
                        dx = dx.to(dtype=x_dtype)
                del dh_row, sdh_row

                if need_dw1:
                    dw1 = _nvfp4_wgrad_scaled_mm(dh_col_t, sdh_col, sdh_g, x_col_t.t(), sx_col, sx_g, w1_dtype)
                del dh_col_t, sdh_col

        return (dx, dw1, dw2) + (None,) * 8


def fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    amax_ring: torch.Tensor | None = None,
    eps: float = 1e-6,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, ...] = DEFAULT_SITE_HEADROOMS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wave 6A functional fused `(Add+RMSNorm) + Single-Load Zero-amax NVFP4 ReLU^2 MLP`."""
    orig_shape = x.shape
    D = orig_shape[-1]
    M = x.numel() // D
    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
    r_in = residual.to(dtype=x_in.dtype) if residual.dtype != x_in.dtype else residual
    x_2d = x_in.reshape(M, D).contiguous()
    r_2d = r_in.reshape(M, D).contiguous()
    nwc = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    w1c = w1 if w1.is_contiguous() else w1.contiguous()
    w2c = w2 if w2.is_contiguous() else w2.contiguous()
    grad_en = torch.is_grad_enabled()
    x_sum_2d, mlp_2d = _Wave6FusedAddRMSNormNVFP4ReLU2MLPFn.apply(
        x_2d, r_2d, nwc, w1c, w2c,
        amax_ring,
        float(eps),
        bool(use_rht),
        bool(use_bwd_sr),
        bool(use_delayed_amax and amax_ring is not None),
        tuple(float(h) for h in headrooms),
        bool(grad_en and x_2d.requires_grad),
        bool(grad_en and r_2d.requires_grad),
        bool(grad_en and nwc.requires_grad),
        bool(grad_en and w1c.requires_grad),
        bool(grad_en and w2c.requires_grad),
    )
    return x_sum_2d.view(orig_shape), mlp_2d.view(*orig_shape[:-1], w2c.shape[0])


def nvfp4_relu2_mlp_wave6(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    amax_ring: torch.Tensor | None = None,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, ...] = DEFAULT_SITE_HEADROOMS,
) -> torch.Tensor:
    """Wave 6A standalone functional single-load NVFP4 `w2(relu^2(w1(x)))`."""
    orig_shape = x.shape
    K = orig_shape[-1]
    M = x.numel() // K
    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
    x_2d = x_in.reshape(M, K).contiguous()
    w1c = w1 if w1.is_contiguous() else w1.contiguous()
    w2c = w2 if w2.is_contiguous() else w2.contiguous()
    grad_en = torch.is_grad_enabled()
    y_2d = _Wave6NVFP4ReLU2MLPFn.apply(
        x_2d, w1c, w2c,
        amax_ring,
        bool(use_rht),
        bool(use_bwd_sr),
        bool(use_delayed_amax and amax_ring is not None),
        tuple(float(h) for h in headrooms),
        bool(grad_en and x_2d.requires_grad),
        bool(grad_en and w1c.requires_grad),
        bool(grad_en and w2c.requires_grad),
    )
    return y_2d.view(*orig_shape[:-1], w2c.shape[0])


# =============================================================================
# 5. Drop-In Composable Subclasses & Opt-In Patcher (Zero Edits to Frozen Files!)
# =============================================================================


class Wave6NVFP4ReLU2MLP(NVFP4ReLU2MLP):
    """Subclasses `NVFP4ReLU2MLP` to run Wave 6A single-load `NP128` + 4-step GPU `amax_ring`.

    - Non-persistent `_nvfp4_wave6_amax_ring` buffer (`persistent=False`) keeps `state_dict()` 100% identical!
    - Preserves `w1/w2` `FP8Linear`, `set_nvfp4_enabled(False)`, `set_fp8_enabled(False)`, `eval()`,
      and `M < nvfp4_min_m` MXFP8 fallback identically to `NVFP4ReLU2MLP`.
    """

    nvfp4_wave6_delayed_amax: bool = True
    nvfp4_wave6_headrooms: tuple[float, ...] = DEFAULT_SITE_HEADROOMS

    def _get_or_init_amax_ring(self, device: torch.device) -> torch.Tensor:
        ring = getattr(self, "_nvfp4_wave6_amax_ring", None)
        if not isinstance(ring, torch.Tensor) or ring.device != device:
            ring = create_nvfp4_amax_ring(device)
            self.register_buffer("_nvfp4_wave6_amax_ring", ring, persistent=False)
        return ring

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.w3 is not None:
            return super().forward(x)
        if not getattr(self, "nvfp4_active", True) or not getattr(self, "fp8_active", True):
            return super().forward(x)
        K = x.shape[-1]
        M = x.numel() // K
        if not self._can_use_nvfp4(x, M):
            return super().forward(x)
        ring = self._get_or_init_amax_ring(x.device) if getattr(self, "nvfp4_wave6_delayed_amax", True) else None
        return nvfp4_relu2_mlp_wave6(
            x,
            self.w1.weight,
            self.w2.weight,
            amax_ring=ring,
            use_rht=bool(getattr(self, "nvfp4_use_rht", True)),
            use_bwd_sr=bool(getattr(self, "nvfp4_use_bwd_sr", True)),
            use_delayed_amax=bool(getattr(self, "nvfp4_wave6_delayed_amax", True)),
            headrooms=tuple(getattr(self, "nvfp4_wave6_headrooms", DEFAULT_SITE_HEADROOMS)),
        )


class Wave6FusedNorm2NVFP4HybridBlock(FusedNorm2NVFP4HybridBlock):
    """Upgrades `FusedNorm2NVFP4HybridBlock` `_run_norm2_mlp` to Wave 6A single-load zero-`amax` NVFP4!

    Composes cleanly with `TrunkCUDAGraph`, `SPRINT-VOS`, `DeltaTok-v5-Active`, `ult2`/`ult4`,
    and Step-90% BF16 cooldown (`super()._run_norm2_mlp` handles `M < min_m` MXFP8 & BF16 fallback!).
    """

    def _run_norm2_mlp(self, x_res: torch.Tensor, mix_out: torch.Tensor) -> torch.Tensor:
        orig_shape = x_res.shape
        D = orig_shape[-1]
        M = x_res.numel() // D
        if self._can_use_fused_norm2_nvfp4(x_res, M) and isinstance(self.mlp, Wave6NVFP4ReLU2MLP):
            use_delayed = bool(getattr(self.mlp, "nvfp4_wave6_delayed_amax", True))
            ring = self.mlp._get_or_init_amax_ring(x_res.device) if use_delayed else None
            x_sum, mlp_out = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
                x_res,
                mix_out,
                self.norm2.weight,
                self.mlp.w1.weight,
                self.mlp.w2.weight,
                amax_ring=ring,
                eps=float(self.norm2.eps),
                use_rht=bool(getattr(self.mlp, "nvfp4_use_rht", True)),
                use_bwd_sr=bool(getattr(self.mlp, "nvfp4_use_bwd_sr", True)),
                use_delayed_amax=use_delayed,
                headrooms=tuple(getattr(self.mlp, "nvfp4_wave6_headrooms", DEFAULT_SITE_HEADROOMS)),
            )
            return x_sum + _drop_path(mlp_out, self.drop_path, self.training)
        return super()._run_norm2_mlp(x_res, mix_out)


class Wave6FusedAsymKVNorm2NVFP4HybridBlock(FusedAsymKVHybridBlock, Wave6FusedNorm2NVFP4HybridBlock):
    """Composes `FusedAsymKVHybridBlock` (`norm1+AsymKV MXFP8`) + `Wave6FusedNorm2NVFP4HybridBlock` (`ult3`/`ult5`).

    Preserves `isinstance` for `FusedAsymKVHybridBlock`, `FusedNorm2NVFP4HybridBlock`,
    `FusedRMSNormMXFP8HybridBlock`, and `VOSHybridBlock` simultaneously!
    """

    _run_norm2_mlp = Wave6FusedNorm2NVFP4HybridBlock._run_norm2_mlp


class Wave6NativeNVFP4VOSMLP(VOSMLP):
    """Upgrades `060f16e` native zero-subclass `VOSMLP` (`_nvfp4_enabled=True`) to Wave 6A single-load NVFP4."""

    nvfp4_wave6_delayed_amax: bool = True
    nvfp4_wave6_headrooms: tuple[float, ...] = DEFAULT_SITE_HEADROOMS

    def _get_or_init_amax_ring(self, device: torch.device) -> torch.Tensor:
        ring = getattr(self, "_nvfp4_wave6_amax_ring", None)
        if not isinstance(ring, torch.Tensor) or ring.device != device:
            ring = create_nvfp4_amax_ring(device)
            self.register_buffer("_nvfp4_wave6_amax_ring", ring, persistent=False)
        return ring

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.w3 is None and _native_nvfp4_mod is not None and _native_nvfp4_mod.can_use_nvfp4_relu2_mlp(self, x):
            use_delayed = bool(getattr(self, "nvfp4_wave6_delayed_amax", True))
            ring = self._get_or_init_amax_ring(x.device) if use_delayed else None
            return nvfp4_relu2_mlp_wave6(
                x,
                self.w1.weight,
                self.w2.weight,
                amax_ring=ring,
                use_rht=bool(getattr(self, "_nvfp4_use_rht", True)),
                use_bwd_sr=bool(getattr(self, "_nvfp4_use_bwd_sr", True)),
                use_delayed_amax=use_delayed,
                headrooms=tuple(getattr(self, "nvfp4_wave6_headrooms", DEFAULT_SITE_HEADROOMS)),
            )
        return super().forward(x)


class Wave6NativeNVFP4HybridBlock(VOSHybridBlock):
    """Upgrades `060f16e` native `VOSHybridBlock._apply_norm2_mlp` (`second_opt.vos.nvfp4_mlp`) to Wave 6A!

    Preserves `second_opt.vos.nvfp4_mlp.set_nvfp4_enabled`, `set_fp8_enabled`, `eval()`,
    `min_m=10000` MXFP8 fallback, `AsymKV`, `SPRINT-VOS`, `GDN2-M3`, and `state_dict()` invariance!
    """

    def _apply_norm2_mlp(
        self,
        x_base: torch.Tensor,
        mix_delta: torch.Tensor,
        dp: float,
    ) -> torch.Tensor:
        if (
            isinstance(self.mlp, Wave6NativeNVFP4VOSMLP)
            and _native_nvfp4_mod is not None
            and _native_nvfp4_mod.can_use_fused_add_rmsnorm_nvfp4_mlp(self.norm2, self.mlp, x_base)
        ):
            use_delayed = bool(getattr(self.mlp, "nvfp4_wave6_delayed_amax", True))
            ring = self.mlp._get_or_init_amax_ring(x_base.device) if use_delayed else None
            x_sum, mlp_out = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
                x_base,
                mix_delta,
                self.norm2.weight,
                self.mlp.w1.weight,
                self.mlp.w2.weight,
                amax_ring=ring,
                eps=float(self.norm2.eps),
                use_rht=bool(getattr(self.mlp, "_nvfp4_use_rht", True)),
                use_bwd_sr=bool(getattr(self.mlp, "_nvfp4_use_bwd_sr", True)),
                use_delayed_amax=use_delayed,
                headrooms=tuple(getattr(self.mlp, "nvfp4_wave6_headrooms", DEFAULT_SITE_HEADROOMS)),
            )
            return x_sum + _drop_path(mlp_out, dp, self.training)
        return super()._apply_norm2_mlp(x_base, mix_delta, dp)


def patch_nvfp4_fused_relu2_wave6(
    model: nn.Module,
    *,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, ...] = DEFAULT_SITE_HEADROOMS,
    fuse_norm2: bool = True,
) -> dict[str, int]:
    """Opt-in Wave 6A composer upgrading ALL NVFP4 MLPs (`gb300_speedup_lab` AND `060f16e` native `second_opt`) in place.

    - Supports BOTH:
        1. `gb300_speedup_lab/fp8_trunk/nvfp4_mlp.py` (`NVFP4ReLU2MLP` + `FusedNorm2NVFP4HybridBlock` /
           `FusedAsymKVHybridBlock` / `_FusedAsymKVNorm2NVFP4HybridBlock` in `ult2`/`ult3`/`ult4`/`ult5`).
        2. `060f16e` native `second_opt/vos/nvfp4_mlp.py` (`VOSMLP._nvfp4_enabled=True` + `VOSHybridBlock._apply_norm2_mlp`).
    - Leaves `block 7` (MXFP8 MLP), `17/17` `GroupNorm`, `FP8Linear`, `state_dict()`, and all optimizer
      parameter references 100% untouched. Idempotent across repeated calls!
    """
    if len(headrooms) != NVFP4_RING_NUM_SITES:
        raise ValueError(f"Expected {NVFP4_RING_NUM_SITES} headrooms, got {len(headrooms)}")

    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod  # no eager getattr (DDP-safe)

    mlps_upgraded = 0
    norm2_blocks_upgraded = 0
    asymkv_blocks_upgraded = 0
    skipped = 0
    hr_tuple = tuple(float(h) for h in headrooms)

    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, NVFP4ReLU2MLP):
            if not isinstance(orig, Wave6NVFP4ReLU2MLP):
                orig._orig_wave6_mlp_cls = orig.__class__  # type: ignore[attr-defined]
                orig.__class__ = Wave6NVFP4ReLU2MLP
            orig.nvfp4_wave6_delayed_amax = bool(use_delayed_amax)
            orig.nvfp4_wave6_headrooms = hr_tuple
            dev = orig.w1.weight.device
            if use_delayed_amax:
                orig._get_or_init_amax_ring(dev)
            mlps_upgraded += 1
        elif isinstance(orig, VOSMLP) and getattr(orig, "_nvfp4_enabled", False):
            if not isinstance(orig, Wave6NativeNVFP4VOSMLP):
                orig._orig_wave6_mlp_cls = orig.__class__  # type: ignore[attr-defined]
                orig.__class__ = Wave6NativeNVFP4VOSMLP
            orig.nvfp4_wave6_delayed_amax = bool(use_delayed_amax)
            orig.nvfp4_wave6_headrooms = hr_tuple
            dev = orig.w1.weight.device
            if use_delayed_amax:
                orig._get_or_init_amax_ring(dev)
            mlps_upgraded += 1

    if fuse_norm2:
        for mod in raw.modules():
            orig = getattr(mod, "_orig_mod", mod)
            if isinstance(orig, FusedRMSNormMXFP8HybridBlock):
                if isinstance(getattr(orig, "mlp", None), Wave6NVFP4ReLU2MLP):
                    if isinstance(orig, FusedAsymKVHybridBlock):
                        if not isinstance(orig, Wave6FusedAsymKVNorm2NVFP4HybridBlock):
                            orig._orig_wave6_blk_cls = orig.__class__  # type: ignore[attr-defined]
                            orig.__class__ = Wave6FusedAsymKVNorm2NVFP4HybridBlock
                        asymkv_blocks_upgraded += 1
                    else:
                        if not isinstance(orig, Wave6FusedNorm2NVFP4HybridBlock):
                            orig._orig_wave6_blk_cls = orig.__class__  # type: ignore[attr-defined]
                            orig.__class__ = Wave6FusedNorm2NVFP4HybridBlock
                        norm2_blocks_upgraded += 1
                else:
                    skipped += 1
            elif type(orig) in (VOSHybridBlock, Wave6NativeNVFP4HybridBlock):
                if isinstance(getattr(orig, "mlp", None), Wave6NativeNVFP4VOSMLP):
                    if not isinstance(orig, Wave6NativeNVFP4HybridBlock):
                        orig._orig_wave6_blk_cls = orig.__class__  # type: ignore[attr-defined]
                        orig.__class__ = Wave6NativeNVFP4HybridBlock
                    norm2_blocks_upgraded += 1
                else:
                    skipped += 1

    return {
        "mlps_upgraded": mlps_upgraded,
        "norm2_blocks_upgraded": norm2_blocks_upgraded,
        "asymkv_blocks_upgraded": asymkv_blocks_upgraded,
        "skipped": skipped,
    }


def unpatch_nvfp4_fused_relu2_wave6(model: nn.Module) -> dict[str, int]:
    """Restore all Wave 6A blocks & MLPs back to their exact pre-patch classes and remove `amax_ring` buffers."""
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod  # no eager getattr (DDP-safe)

    blocks_restored = 0
    mlps_restored = 0

    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, (Wave6FusedNorm2NVFP4HybridBlock, Wave6NativeNVFP4HybridBlock)):
            default_cls = FusedNorm2NVFP4HybridBlock if isinstance(orig, Wave6FusedNorm2NVFP4HybridBlock) else VOSHybridBlock
            prev_cls = getattr(orig, "_orig_wave6_blk_cls", default_cls)
            orig.__class__ = prev_cls
            if hasattr(orig, "_orig_wave6_blk_cls"):
                delattr(orig, "_orig_wave6_blk_cls")
            blocks_restored += 1

    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, (Wave6NVFP4ReLU2MLP, Wave6NativeNVFP4VOSMLP)):
            ring = orig._buffers.pop("_nvfp4_wave6_amax_ring", None)
            if isinstance(ring, torch.Tensor):
                _RING_SEEDED_MASK.pop(_ring_key(ring), None)
            default_cls = NVFP4ReLU2MLP if isinstance(orig, Wave6NVFP4ReLU2MLP) else VOSMLP
            prev_cls = getattr(orig, "_orig_wave6_mlp_cls", default_cls)
            orig.__class__ = prev_cls
            for attr in ("_orig_wave6_mlp_cls", "nvfp4_wave6_delayed_amax", "nvfp4_wave6_headrooms"):
                if hasattr(orig, attr):
                    delattr(orig, attr)
            mlps_restored += 1

    return {"blocks_restored": blocks_restored, "mlps_restored": mlps_restored}


__all__ = [
    "DEFAULT_SITE_HEADROOMS",
    "NVFP4_RING_NUM_SITES",
    "NVFP4_RING_SLOTS",
    "SITE_A",
    "SITE_DH",
    "SITE_DY",
    "SITE_W1",
    "SITE_W2",
    "SITE_X",
    "Wave6FusedAsymKVNorm2NVFP4HybridBlock",
    "Wave6FusedNorm2NVFP4HybridBlock",
    "Wave6NVFP4ReLU2MLP",
    "Wave6NativeNVFP4HybridBlock",
    "Wave6NativeNVFP4VOSMLP",
    "create_nvfp4_amax_ring",
    "fused_add_rmsnorm_nvfp4_relu2_mlp_wave6",
    "mark_nvfp4_amax_ring_seeded",
    "nvfp4_relu2_mlp_wave6",
    "nvfp4_single_load_quant_delayed",
    "nvfp4_single_load_quant_dual",
    "patch_nvfp4_fused_relu2_wave6",
    "reset_nvfp4_amax_ring",
    "reset_nvfp4_amax_rings",
    "seed_nvfp4_sr_rank",
    "unpatch_nvfp4_fused_relu2_wave6",
    "wave6_fused_add_rmsnorm_nvfp4_quant",
]
