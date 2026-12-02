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

import collections
import contextlib
import ctypes
import inspect
import itertools
import math
import sys
import types
import weakref
from typing import Any

import torch
import torch.fx.node as _fx_node
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as _ckpt_mod
from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

import second_opt.vos.attention_3d as _a3d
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
from .nvfp4_fused_relu2 import _is_checkpoint_recomputing


def _resolve_cuda_compute_dtype(x: torch.Tensor) -> torch.dtype:
    """`LowerPrecisionFp` autocast guard (`#1704-2`, `#1732-1`): cast fp16/bf16/fp32 under CUDA autocast; preserve fp64."""
    if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16, torch.float32) and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype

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
# Delayed *observed* dS coefficient c = amax(dS) / (amax_dO * amax_V), reported unclipped by the cuDNN FP8 bwd graph
# (`amax_dP` output).  Canonical rings (`create_s15_amax_ring`) are `[4, 6]` `int32` paired with a `(6,)` `int32`
# side-table in `_S15_DS_RINGS` (shared 1:1 with `second_opt.vos.attention_3d.export_s15_state` / `restore_s15_state`,
# #1615-B2-6).  Explicit 5-row `[5, 6]` rings continue to work via inline row `S15_SITE_DS = 4`.
S15_SITE_DS: int = 4
S15_RING_ROWS: int = 5
S15_DS_HEADROOM: float = 2.0


def _s15_ring_has_ds(ring: torch.Tensor | None) -> bool:
    """Return True iff `ring` carries an *inline* 5th `dS` row (`numel() >= 30`; kept strict for `S15b` callers)."""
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
_S15_F32_POS_INF_BITS: int = 0x7F800000

_S15RingKey = tuple[str, int | None, int]

# Share S15 ring side-tables directly with `second_opt.vos.attention_3d` so `export_s15_state` / `restore_s15_state`
# round-trip `[4, 6]` `amax_ring`, `seeded_mask`, and `(6,)` `ds_ring` seamlessly across native & lab S15 (#1615-B2-6).
_a3d_seeded = getattr(_a3d, "_S15_RING_SEEDED_MASK", None)
_S15_RING_SEEDED_MASK: dict[Any, int] = _a3d_seeded if isinstance(_a3d_seeded, dict) else {}
_a3d_fins = getattr(_a3d, "_S15_RING_FINALIZERS", None)
_S15_RING_FINALIZERS: dict[Any, weakref.finalize] = _a3d_fins if isinstance(_a3d_fins, dict) else {}
_a3d_toks = getattr(_a3d, "_S15_RING_TOKENS", None)
_S15_RING_TOKENS: dict[Any, Any] = _a3d_toks if isinstance(_a3d_toks, dict) else {}
_a3d_ds = getattr(_a3d, "_S15_DS_RINGS", None)
_S15_DS_RINGS: dict[Any, torch.Tensor] = _a3d_ds if isinstance(_a3d_ds, dict) else {}

_S15_RING_ID_GEN = itertools.count(1)
_S15_KEY_TO_RID: dict[_S15RingKey, int] = {}
_S15_LIVE_RINGS: dict[
    int,
    tuple[
        weakref.ReferenceType[torch.Tensor],
        weakref.ReferenceType[Any],
        torch.dtype,
        int,
        tuple[int, ...],
        tuple[int, ...],
    ],
] = {}

_ENABLE_S15_FAST_TRITON_LAUNCH: bool = True
_S15_TRITON_CK_CACHE: dict[Any, tuple[Any, Any, Any, Any]] = {}
_S15_FWD_UIDS = (ctypes.c_int64 * 14)(1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17)
_S15_BWD_UIDS = (ctypes.c_int64 * 27)(
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    40, 41, 42, 43,
)
_S15_DEV_SCRATCH: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
_S15_CONST_SCALARS: dict[tuple[str, int], torch.Tensor] = {}
_S15_RING_SEEDED_VERSION: dict[Any, int] = {}
_S15_RING_PENDING_VERIFY: dict[Any, int] = {}
_S15_RING_SPANS: dict[Any, tuple[str, int | None, int, int]] = {}


def _s15_safe_ring_version(ring: torch.Tensor) -> int:
    if getattr(ring, "_s15_synth_view", False):
        return -1
    if (not torch.compiler.is_compiling()) and (not _s15_is_fake_or_meta(ring)) and ring.is_inference():
        return -1
    return int(ring._version)


def _s15_is_fake_or_meta(t: torch.Tensor) -> bool:
    return bool(t.is_meta or torch._is_functional_tensor(t) or isinstance(t, torch._subclasses.FakeTensor))


def _s15_is_capturing(device: torch.device) -> bool:
    if device.type != "cuda" or not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return False
    if device.index is not None and (device.index < 0 or device.index >= torch.cuda.device_count()):
        return False
    with torch.cuda.device(device):
        return bool(torch.cuda.is_current_stream_capturing())


def _get_s15_const_scalars(device: torch.device) -> torch.Tensor:
    """Capture-safe & `inference_mode`-safe `[1/448, 448, 1.0]` f32 device constants (`0` pageable H2D memcpy!)."""
    idx = device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else -1)
    norm_dev = torch.device("cuda", int(idx)) if (device.type == "cuda" and int(idx) >= 0) else device
    key = (device.type, int(idx))
    t = _S15_CONST_SCALARS.get(key)
    if t is not None and t.device == norm_dev:
        return t
    with torch.inference_mode(False):
        t = torch.empty((3,), device=device, dtype=torch.float32)
        t[0].fill_(1.0 / 448.0)
        t[1].fill_(448.0)
        t[2].fill_(1.0)
    if not _s15_is_capturing(device):
        _S15_CONST_SCALARS[key] = t
    return t


def _get_s15_dev_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else -1)
    key = (device.type, int(idx))
    entry = _S15_DEV_SCRATCH.get(key)
    if entry is None:
        with torch.inference_mode(False):
            amax_sink = torch.empty((4,), device=device, dtype=torch.float32)
            dummy_ws = torch.empty((16,), device=device, dtype=torch.uint8)
        entry = (amax_sink, dummy_ws)
        if not _s15_is_capturing(device):
            _S15_DEV_SCRATCH[key] = entry
    return entry


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _s15_ring_key(ring: torch.Tensor) -> _S15RingKey:
    return (ring.device.type, ring.device.index, int(ring.data_ptr()))


def _s15_ring_byte_span(ring: torch.Tensor) -> tuple[str, int | None, int, int]:
    lo = int(ring.data_ptr())
    if ring.numel() == 0:
        return (ring.device.type, ring.device.index, lo, lo)
    max_elem_off = sum((int(d) - 1) * abs(int(st)) for d, st in zip(ring.shape, ring.stride()) if int(d) > 1)
    hi = lo + (max_elem_off + 1) * ring.element_size()
    return (ring.device.type, ring.device.index, lo, hi)


def _s15_cleanup_ring_key(key: _S15RingKey, token: Any) -> None:
    if _S15_RING_TOKENS.get(key) is token:
        _S15_RING_SEEDED_MASK.pop(key, None)
        _S15_RING_SEEDED_VERSION.pop(key, None)
        _S15_RING_PENDING_VERIFY.pop(key, None)
        _S15_RING_SPANS.pop(key, None)
        _S15_RING_FINALIZERS.pop(key, None)
        _S15_RING_TOKENS.pop(key, None)
        _S15_DS_RINGS.pop(key, None)
        rid = _S15_KEY_TO_RID.pop(key, None)
        if rid is not None:
            _S15_LIVE_RINGS.pop(rid, None)


def _s15_attach_ring_finalizer(ring: torch.Tensor, key: _S15RingKey) -> None:
    _S15_RING_SPANS[key] = _s15_ring_byte_span(ring)
    if key not in _S15_RING_FINALIZERS and not _s15_is_fake_or_meta(ring):
        try:
            owner_st = ring.untyped_storage()
            tok = object()
            _S15_RING_TOKENS[key] = tok
            _S15_RING_FINALIZERS[key] = weakref.finalize(owner_st, _s15_cleanup_ring_key, key, tok)
        except TypeError:
            pass


def _s15_register_live_ring(ring: torch.Tensor) -> int:
    if _s15_is_fake_or_meta(ring):
        return 0
    key = _s15_ring_key(ring)
    _s15_attach_ring_finalizer(ring, key)
    rid = _S15_KEY_TO_RID.get(key)
    if rid is None:
        rid = next(_S15_RING_ID_GEN)
        _S15_KEY_TO_RID[key] = rid
    base = ring._base if ring._base is not None else ring
    st = ring.untyped_storage()
    _S15_LIVE_RINGS[rid] = (
        weakref.ref(base),
        weakref.ref(st),
        ring.dtype,
        int(ring.storage_offset()),
        tuple(ring.shape),
        tuple(ring.stride()),
    )
    return rid


def _s15_lookup_live_ring(rid: int) -> torch.Tensor | None:
    if rid <= 0:
        return None
    rec = _S15_LIVE_RINGS.get(rid)
    if rec is None:
        return None
    base_ref, st_ref, dt, offset, shape, stride = rec
    base = base_ref()
    if base is not None:
        if offset == 0 and tuple(base.shape) == shape and tuple(base.stride()) == stride:
            return base
        with torch.inference_mode(False):
            return base.as_strided(shape, stride, offset)
    st = st_ref()
    if st is None:
        _S15_LIVE_RINGS.pop(rid, None)
        return None
    with torch.inference_mode(False):
        t_rec = torch.empty((0,), dtype=dt, device=st.device).set_(st, offset, shape, stride)
        t_rec._s15_synth_view = True  # type: ignore[attr-defined]
        return t_rec


def _s15_get_ds_ring(ring: torch.Tensor) -> torch.Tensor:
    """Return or allocate the `(6,)` `int32` delayed-`dS` side-table tensor for `[4, 6]` `ring`."""
    if _s15_ring_has_ds(ring):
        return ring[S15_SITE_DS]
    if _s15_is_fake_or_meta(ring):
        return torch.zeros((S15_RING_SLOTS,), device=ring.device, dtype=torch.int32)
    key = _s15_ring_key(ring)
    ds = _S15_DS_RINGS.get(key)
    if ds is None or ds.device != ring.device or tuple(ds.shape) != (S15_RING_SLOTS,):
        with torch.inference_mode(False):
            ds = torch.zeros((S15_RING_SLOTS,), device=ring.device, dtype=torch.int32)
        if not _s15_is_capturing(ring.device):
            _S15_DS_RINGS[key] = ds
            _s15_attach_ring_finalizer(ring, key)
    return ds


def _s15_resolve_ds_ring(ring: torch.Tensor | None) -> torch.Tensor | None:
    """Return `(6,)` `int32` `dS` ring view/side-table if active on `ring`, else `None`."""
    if ring is None or ring.numel() < S15_RING_NUM_SITES * S15_RING_SLOTS:
        return None
    if _s15_ring_has_ds(ring):
        return ring[S15_SITE_DS]
    if not bool(getattr(_a3d, "_S15_DS_DELAYED_SCALE", True)):
        return None
    return _s15_get_ds_ring(ring)


def create_s15_amax_ring(device: torch.device | str) -> torch.Tensor:
    """Create a fresh `[4, 6]` `int32` delayed-amax ring (`Q, K, V, dO`) + `(6,)` `dS` side-table (`#1615-B2-6`, `#1673-2a`)."""
    if torch.compiler.is_compiling():
        return torch.zeros((S15_RING_NUM_SITES, S15_RING_SLOTS), device=device, dtype=torch.int32)
    with torch.inference_mode(False):
        ring = torch.zeros((S15_RING_NUM_SITES, S15_RING_SLOTS), device=device, dtype=torch.int32)
        if _s15_is_fake_or_meta(ring):
            return ring
        ds = torch.zeros((S15_RING_SLOTS,), device=ring.device, dtype=torch.int32)
    if ring.is_cuda and not _s15_is_capturing(ring.device):
        _get_s15_const_scalars(ring.device)
        _get_s15_dev_scratch(ring.device)
    key = _s15_ring_key(ring)
    old_fin = _S15_RING_FINALIZERS.pop(key, None)
    if old_fin is not None:
        old_fin.detach()
    old_rid = _S15_KEY_TO_RID.pop(key, None)
    if old_rid is not None:
        _S15_LIVE_RINGS.pop(old_rid, None)
    _S15_RING_SEEDED_MASK[key] = 0
    _S15_RING_SEEDED_VERSION[key] = _s15_safe_ring_version(ring)
    _S15_RING_PENDING_VERIFY.pop(key, None)
    if not _s15_is_capturing(ring.device):
        _S15_DS_RINGS[key] = ds
        _s15_attach_ring_finalizer(ring, key)
    return ring


def _s15_reconcile_ring_seeded_mask(
    ring: torch.Tensor, key: _S15RingKey, cur_mask: int, *, check_pending: bool = True
) -> int:
    """Detect external `ring.zero_()` (`ring._version`) AND unverified Step-0 `#935-4` zero seeds (`0` steady-state GPU syncs!)."""
    site_bits = cur_mask & 0xF
    if site_bits == 0:
        if check_pending:
            _S15_RING_PENDING_VERIFY.pop(key, None)
        return cur_mask
    if _s15_is_fake_or_meta(ring) or (ring.is_cuda and _s15_is_capturing(ring.device)):
        return cur_mask
    cur_ver = _s15_safe_ring_version(ring)
    saved_ver = _S15_RING_SEEDED_VERSION.get(key)
    pend = (_S15_RING_PENDING_VERIFY.get(key, 0) & site_bits) if check_pending else 0
    if getattr(ring, "_s15_synth_view", False) and saved_ver is not None and pend == 0:
        # #1886-4: Reconstructed storage view after `amax_ring=r.detach(); gc.collect()` — `0` D2H `.tolist()` syncs!
        return cur_mask
    if saved_ver is None and pend == 0 and cur_ver >= 0:
        # Populated externally (e.g. `a3d.restore_s15_state`) -> adopt current version
        _S15_RING_SEEDED_VERSION[key] = cur_ver
        return cur_mask
    ver_changed = (cur_ver < 0) or (saved_ver is None) or (cur_ver != saved_ver)
    if (not ver_changed) and pend == 0:
        return cur_mask
    r2d = ring.view(-1, S15_RING_SLOTS) if ring.ndim == 1 else ring
    n_rows = min(S15_RING_NUM_SITES, int(r2d.shape[0]))
    slot4_vals = [int(v) for v in r2d[:n_rows, 4].tolist()] if n_rows > 0 else []
    new_mask = cur_mask
    for site in range(n_rows):
        bit = 1 << site
        if not (site_bits & bit):
            continue
        if (pend & bit) != 0:
            is_unseeded = slot4_vals[site] <= 0
        elif ver_changed:
            is_unseeded = (slot4_vals[site] <= 0) and (not bool(r2d[site, :5].any().item()))
        else:
            is_unseeded = False
        if is_unseeded:
            new_mask &= ~bit
            if site == S15_SITE_DO:
                ds = _S15_DS_RINGS.get(key)
                if ds is not None and not _s15_is_fake_or_meta(ds):
                    if (not torch.compiler.is_compiling()) and ds.is_inference():
                        with torch.inference_mode():
                            ds.zero_()
                    else:
                        ds.zero_()
    if check_pending and pend != 0:
        rem_pend = _S15_RING_PENDING_VERIFY.get(key, 0) & ~site_bits
        if rem_pend:
            _S15_RING_PENDING_VERIFY[key] = rem_pend
        else:
            _S15_RING_PENDING_VERIFY.pop(key, None)
    if (new_mask & 0xF) == 0:
        new_mask = 0
    _S15_RING_SEEDED_MASK[key] = new_mask
    if cur_ver >= 0:
        _S15_RING_SEEDED_VERSION[key] = cur_ver
    return new_mask


def _is_s15_ring_seeded(ring: torch.Tensor, site_mask: int) -> bool:
    if _s15_is_fake_or_meta(ring):
        return False
    key = _s15_ring_key(ring)
    cur_mask = _S15_RING_SEEDED_MASK.get(key, 0)
    if (cur_mask & site_mask) != site_mask:
        return False
    cur_mask = _s15_reconcile_ring_seeded_mask(ring, key, cur_mask, check_pending=True)
    return (cur_mask & site_mask) == site_mask


def _mark_s15_ring_seeded(ring: torch.Tensor, site_mask: int) -> None:
    if _s15_is_fake_or_meta(ring):
        return
    k = _s15_ring_key(ring)
    _s15_attach_ring_finalizer(ring, k)
    rem_p = _S15_RING_PENDING_VERIFY.get(k, 0) & ~(site_mask & 0xF)
    if rem_p:
        _S15_RING_PENDING_VERIFY[k] = rem_p
    else:
        _S15_RING_PENDING_VERIFY.pop(k, None)
    cur_m = _s15_reconcile_ring_seeded_mask(ring, k, _S15_RING_SEEDED_MASK.get(k, 0), check_pending=False)
    _S15_RING_SEEDED_MASK[k] = cur_m | site_mask
    v_cur = _s15_safe_ring_version(ring)
    if v_cur >= 0 or k not in _S15_RING_SEEDED_VERSION:
        _S15_RING_SEEDED_VERSION[k] = v_cur


def _mark_s15_ring_seeded_after_step0(ring: torch.Tensor, site_mask: int) -> None:
    """Record Step-0 calibration seed while honoring `#935-4` (`slot 4 == 0` stays unseeded; `0` mid-step GPU syncs!)."""
    if _s15_is_fake_or_meta(ring):
        return
    bits = site_mask & 0xF
    if bits == 0:
        return
    if ring.device.type == "cpu":
        r2d = ring.view(-1, S15_RING_SLOTS) if ring.ndim == 1 else ring
        n_rows = min(S15_RING_NUM_SITES, int(r2d.shape[0]))
        valid = 0
        for s in range(n_rows):
            if (bits & (1 << s)) and int(r2d[s, 4].item()) > 0:
                valid |= 1 << s
        if valid != 0:
            _mark_s15_ring_seeded(ring, valid)
        return
    k = _s15_ring_key(ring)
    _s15_attach_ring_finalizer(ring, k)
    cur_m = _s15_reconcile_ring_seeded_mask(ring, k, _S15_RING_SEEDED_MASK.get(k, 0), check_pending=False)
    _S15_RING_SEEDED_MASK[k] = cur_m | bits
    _S15_RING_PENDING_VERIFY[k] = _S15_RING_PENDING_VERIFY.get(k, 0) | bits
    v_cur = _s15_safe_ring_version(ring)
    if v_cur >= 0 or k not in _S15_RING_SEEDED_VERSION:
        _S15_RING_SEEDED_VERSION[k] = v_cur


# bit 30 of the host seeded mask: retained for backward compatibility with direct callers
_S15_LAST_EXACT_BIT: int = 1 << 30


def _s15_last_fwd_exact(ring: torch.Tensor) -> bool:
    if _s15_is_fake_or_meta(ring):
        return False
    return bool(_S15_RING_SEEDED_MASK.get(_s15_ring_key(ring), 0) & _S15_LAST_EXACT_BIT)


def _s15_set_last_fwd_exact(ring: torch.Tensor, exact: bool) -> None:
    if _s15_is_fake_or_meta(ring):
        return
    k = _s15_ring_key(ring)
    _s15_attach_ring_finalizer(ring, k)
    m = _s15_reconcile_ring_seeded_mask(ring, k, _S15_RING_SEEDED_MASK.get(k, 0), check_pending=False)
    _S15_RING_SEEDED_MASK[k] = (m | _S15_LAST_EXACT_BIT) if exact else (m & ~_S15_LAST_EXACT_BIT)
    v_cur = _s15_safe_ring_version(ring)
    if v_cur >= 0 or k not in _S15_RING_SEEDED_VERSION:
        _S15_RING_SEEDED_VERSION[k] = v_cur


def _s15_clear_overlapping_ring_host_state(ring: torch.Tensor) -> None:
    key = _s15_ring_key(ring)
    _s15_attach_ring_finalizer(ring, key)
    dt, di, lo, hi = _s15_ring_byte_span(ring)
    hit_keys: list[Any] = [key]
    for cand_k in list(_S15_RING_SEEDED_MASK.keys()):
        if cand_k == key or not isinstance(cand_k, tuple) or len(cand_k) != 3:
            continue
        c_dt, c_di, c_ptr = cand_k
        if c_dt != dt or c_di != di:
            continue
        span = _S15_RING_SPANS.get(cand_k)
        c_lo, c_hi = (span[2], span[3]) if span is not None else (int(c_ptr), int(c_ptr) + 96)
        if lo < c_hi and c_lo < hi:
            hit_keys.append(cand_k)
    cur_ver = _s15_safe_ring_version(ring)
    for hk in hit_keys:
        _S15_RING_SEEDED_MASK[hk] = 0
        _S15_RING_SEEDED_VERSION[hk] = cur_ver
        _S15_RING_PENDING_VERIFY.pop(hk, None)
        ds = _S15_DS_RINGS.get(hk)
        if ds is not None and not _s15_is_fake_or_meta(ds):
            if (not torch.compiler.is_compiling()) and ds.is_inference():
                with torch.inference_mode():
                    ds.zero_()
            else:
                ds.zero_()


@torch.library.custom_op("gb300_lab::s15_reset_amax_ring_v1", mutates_args=("ring",))
def _s15_reset_amax_ring_v1(ring: torch.Tensor) -> None:
    if (not torch.compiler.is_compiling()) and (not _s15_is_fake_or_meta(ring)) and ring.is_inference():
        with torch.inference_mode():
            ring.zero_()
    else:
        ring.zero_()
    if not _s15_is_fake_or_meta(ring):
        _s15_clear_overlapping_ring_host_state(ring)


@_s15_reset_amax_ring_v1.register_fake
def _(ring: torch.Tensor) -> None:
    return None


_register_effectful_op(torch.ops.gb300_lab.s15_reset_amax_ring_v1.default, _EffectType.ORDERED)


def reset_s15_amax_ring(ring: torch.Tensor) -> None:
    """Zero a single `S15` `amax_ring` (+ its `dS` side-table) and clear its seeded bitmask (`FakeTensor`/`compile`-safe!)."""
    if torch.compiler.is_compiling():
        _s15_reset_amax_ring_v1(ring)
        return
    if (not _s15_is_fake_or_meta(ring)) and ring.is_inference():
        with torch.inference_mode():
            ring.zero_()
    else:
        ring.zero_()
    if not _s15_is_fake_or_meta(ring):
        _s15_clear_overlapping_ring_host_state(ring)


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
    """Exact match to Triton 3.9 `mangle_type` (`i32` vs `i64`) + `native_specialize_impl` (`== 1`, `% 16 == 0`)."""
    iv = int(v)
    if iv == 0:
        return 0
    if iv == 1:
        return 1
    in_i32 = -(1 << 31) <= iv < (1 << 31)
    if (iv & 15) == 0:
        return 2 if in_i32 else 4
    return 3 if in_i32 else 5


def _s15_fast_triton_launch(
    jit_fn: Any,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
) -> None:
    """Zero-binder Triton C-launcher fast path (guarded for 16B alignment, device ctx, & hooks/debug/interpret)."""
    aligned_16 = all((not isinstance(a, torch.Tensor)) or ((a.data_ptr() & 15) == 0) for a in runtime_args)
    entry = _S15_TRITON_CK_CACHE.get(cache_key) if (_ENABLE_S15_FAST_TRITON_LAUNCH and aligned_16) else None
    if entry is not None and not _s15_has_triton_hooks():
        run_fn, fn_handle, packed_meta, _ck = entry
        g0 = grid[0]
        g1 = grid[1] if len(grid) > 1 else 1
        g2 = grid[2] if len(grid) > 2 else 1
        with torch.cuda.device(device):
            run_fn(
                g0, g1, g2,
                torch.cuda.current_stream(device).cuda_stream,
                fn_handle, packed_meta,
                None, None, None,
                *runtime_args,
            )
        return
    with torch.cuda.device(device):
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
    return t.to(dtype=dt) if (t.is_cuda and t.dtype in (torch.float16, torch.bfloat16, torch.float32) and t.dtype != dt) else t


def _s15_clone_ring_with_side_state(
    ring: torch.Tensor,
    device: torch.device | None = None,
    *,
    side_src: torch.Tensor | None = None,
) -> torch.Tensor:
    """Detach-clone `ring` onto `device` along with seeded-mask & `(6,)` `dS` side-table (`#1869-1`, `#1869-2`)."""
    dev = device if device is not None else ring.device
    if _s15_is_fake_or_meta(ring):
        return torch.zeros(ring.shape, device=dev, dtype=ring.dtype)
    meta_ring = side_src if (isinstance(side_src, torch.Tensor) and not _s15_is_fake_or_meta(side_src)) else ring
    with torch.inference_mode(False):
        new_ring = torch.zeros(ring.shape, device=dev, dtype=ring.dtype)
        new_ring.copy_(ring.detach().to(device=dev))
        old_k = _s15_ring_key(meta_ring)
        old_ds = _S15_DS_RINGS.get(old_k)
        has_old_mask = old_k in _S15_RING_SEEDED_MASK
        old_mask = _S15_RING_SEEDED_MASK.get(old_k, 0)
        has_old_pend = old_k in _S15_RING_PENDING_VERIFY
        old_pend = _S15_RING_PENDING_VERIFY.get(old_k, 0)

        new_k = _s15_ring_key(new_ring)
        old_fin = _S15_RING_FINALIZERS.pop(new_k, None)
        if old_fin is not None:
            old_fin.detach()
        old_rid = _S15_KEY_TO_RID.pop(new_k, None)
        if old_rid is not None:
            _S15_LIVE_RINGS.pop(old_rid, None)
        _S15_RING_SEEDED_MASK.pop(new_k, None)
        _S15_RING_SEEDED_VERSION.pop(new_k, None)
        _S15_RING_PENDING_VERIFY.pop(new_k, None)
        _S15_DS_RINGS.pop(new_k, None)
        _s15_attach_ring_finalizer(new_ring, new_k)

        if isinstance(old_ds, torch.Tensor) and not _s15_is_fake_or_meta(old_ds):
            new_ds = torch.zeros(old_ds.shape, device=new_ring.device, dtype=old_ds.dtype)
            new_ds.copy_(old_ds.detach().to(device=new_ring.device))
            _S15_DS_RINGS[new_k] = new_ds
        elif not _s15_ring_has_ds(new_ring):
            _S15_DS_RINGS[new_k] = torch.zeros((S15_RING_SLOTS,), device=new_ring.device, dtype=torch.int32)
        if has_old_mask:
            _S15_RING_SEEDED_MASK[new_k] = old_mask
            _S15_RING_SEEDED_VERSION[new_k] = _s15_safe_ring_version(new_ring)
        if has_old_pend:
            _S15_RING_PENDING_VERIFY[new_k] = old_pend
    return new_ring


class _S15ReplicaBufferDict(collections.OrderedDict):
    """Detach-clones `_s15_fp8_sdpa_amax_ring` (+ `dS` side-table) on `replicate()` post-hook assignment (`#1869-1`)."""

    def __setitem__(self, key: str, value: Any) -> None:
        if key == "_s15_fp8_sdpa_amax_ring" and isinstance(value, torch.Tensor) and not torch.compiler.is_compiling():
            prev_r = self.get("_s15_fp8_sdpa_amax_ring", None)
            val_k = _s15_ring_key(value) if not _s15_is_fake_or_meta(value) else None
            side_src = (
                prev_r
                if (
                    isinstance(prev_r, torch.Tensor)
                    and not _s15_is_fake_or_meta(prev_r)
                    and val_k is not None
                    and val_k not in _S15_RING_SEEDED_MASK
                    and val_k not in _S15_DS_RINGS
                )
                else None
            )
            value = _s15_clone_ring_with_side_state(value, side_src=side_src)
        super().__setitem__(key, value)


def _s15_get_or_init_ring(mod: nn.Module, device: torch.device) -> torch.Tensor:
    if isinstance(device, str):
        device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        dev_idx = torch.cuda.current_device() if (torch.cuda.is_available() and torch.cuda.is_initialized()) else 0
        device = torch.device("cuda", int(dev_idx))
    ring = getattr(mod, "_s15_fp8_sdpa_amax_ring", None)
    is_dp_dict_ring = (
        isinstance(ring, torch.Tensor)
        and getattr(mod, "_is_replica", False)
        and ("_s15_fp8_sdpa_amax_ring" in mod.__dict__)
        and ("_s15_fp8_sdpa_amax_ring" not in mod._buffers)
        and (not torch.compiler.is_compiling())
    )
    is_inf = (
        isinstance(ring, torch.Tensor)
        and (not torch.compiler.is_compiling())
        and (not _s15_is_fake_or_meta(ring))
        and ring.is_inference()
    )
    if not isinstance(ring, torch.Tensor) or ring.device != device or is_inf or is_dp_dict_ring:
        if (is_inf or is_dp_dict_ring) and isinstance(ring, torch.Tensor) and not _s15_is_fake_or_meta(ring):
            new_ring = _s15_clone_ring_with_side_state(ring, device=device)
        else:
            new_ring = create_s15_amax_ring(device)
        if "_s15_fp8_sdpa_amax_ring" not in mod._buffers:
            mod.__dict__.pop("_s15_fp8_sdpa_amax_ring", None)
        mod.register_buffer("_s15_fp8_sdpa_amax_ring", new_ring, persistent=False)
        ring = mod._buffers.get("_s15_fp8_sdpa_amax_ring", new_ring)
        assert isinstance(ring, torch.Tensor)
    elif not _s15_ring_has_ds(ring):
        _s15_get_ds_ring(ring)
    return ring


# =============================================================================
# 1. Pure Triton 3.9 Kernels (SMEM <= 16 KB << 99 KB, 0 Register Spills, 0 Atomics in Bwd!)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _s15_rotate_amax_ring_kernel(
        ring_ptr,  # [4, 6] or [5, 6] int32
        NUM_SITES: tl.constexpr,
    ):
        """1-CTA ring rotation: shifts `next_amax (5) -> hist[0..3]`, writes `cur_max -> 4`, clears `5`."""
        s = tl.arange(0, 8)
        m = s < NUM_SITES
        base = s * 6
        h0_r = tl.load(ring_ptr + base + 0, mask=m, other=0)
        h1_r = tl.load(ring_ptr + base + 1, mask=m, other=0)
        h2_r = tl.load(ring_ptr + base + 2, mask=m, other=0)
        h3_r = tl.load(ring_ptr + base + 3, mask=m, other=0)
        nxt = tl.load(ring_ptr + base + 5, mask=m, other=0)
        # Sanitize corrupted >= +Inf/NaN bit patterns (`0x7f800000`) and preserve seeded history when `nxt == 0`
        h0 = tl.where((h0_r > 0) & (h0_r < 0x7F800000), h0_r, 0)
        h1 = tl.where((h1_r > 0) & (h1_r < 0x7F800000), h1_r, 0)
        h2 = tl.where((h2_r > 0) & (h2_r < 0x7F800000), h2_r, 0)
        h3_old = tl.where((h3_r > 0) & (h3_r < 0x7F800000), h3_r, 0)
        has_nxt = (nxt > 0) & (nxt < 0x7F800000)
        nh0 = tl.where(has_nxt, nxt, h0)
        nh1 = tl.where(has_nxt, h0, h1)
        nh2 = tl.where(has_nxt, h1, h2)
        nh3 = tl.where(has_nxt, h2, h3_old)
        cur_max = tl.maximum(tl.maximum(nh0, nh1), tl.maximum(nh2, nh3))
        tl.store(ring_ptr + base + 0, nh0, mask=m)
        tl.store(ring_ptr + base + 1, nh1, mask=m)
        tl.store(ring_ptr + base + 2, nh2, mask=m)
        tl.store(ring_ptr + base + 3, nh3, mask=m)
        tl.store(ring_ptr + base + 4, cur_max, mask=m)
        tl.store(ring_ptr + base + 5, tl.zeros_like(nh0), mask=m)

    @triton.jit
    def _s15_rotate_amax_and_ds_ring_kernel(
        ring_ptr,     # [4, 6] int32
        ds_ring_ptr,  # [6] int32 side-table
        NUM_SITES: tl.constexpr,
    ):
        """1-CTA fused rotation of `[4, 6]` `amax_ring` AND `(6,)` side-table `ds_ring` (`#1615-B2-6`)."""
        s = tl.arange(0, 8)
        m = s < NUM_SITES
        base = s * 6
        h0_r = tl.load(ring_ptr + base + 0, mask=m, other=0)
        h1_r = tl.load(ring_ptr + base + 1, mask=m, other=0)
        h2_r = tl.load(ring_ptr + base + 2, mask=m, other=0)
        h3_r = tl.load(ring_ptr + base + 3, mask=m, other=0)
        nxt = tl.load(ring_ptr + base + 5, mask=m, other=0)
        h0 = tl.where((h0_r > 0) & (h0_r < 0x7F800000), h0_r, 0)
        h1 = tl.where((h1_r > 0) & (h1_r < 0x7F800000), h1_r, 0)
        h2 = tl.where((h2_r > 0) & (h2_r < 0x7F800000), h2_r, 0)
        h3_old = tl.where((h3_r > 0) & (h3_r < 0x7F800000), h3_r, 0)
        has_nxt = (nxt > 0) & (nxt < 0x7F800000)
        nh0 = tl.where(has_nxt, nxt, h0)
        nh1 = tl.where(has_nxt, h0, h1)
        nh2 = tl.where(has_nxt, h1, h2)
        nh3 = tl.where(has_nxt, h2, h3_old)
        cur_max = tl.maximum(tl.maximum(nh0, nh1), tl.maximum(nh2, nh3))
        tl.store(ring_ptr + base + 0, nh0, mask=m)
        tl.store(ring_ptr + base + 1, nh1, mask=m)
        tl.store(ring_ptr + base + 2, nh2, mask=m)
        tl.store(ring_ptr + base + 3, nh3, mask=m)
        tl.store(ring_ptr + base + 4, cur_max, mask=m)
        tl.store(ring_ptr + base + 5, tl.zeros_like(nh0), mask=m)

        dh0_r = tl.load(ds_ring_ptr + 0)
        dh1_r = tl.load(ds_ring_ptr + 1)
        dh2_r = tl.load(ds_ring_ptr + 2)
        dh3_r = tl.load(ds_ring_ptr + 3)
        dnxt = tl.load(ds_ring_ptr + 5)
        dh0 = tl.where((dh0_r > 0) & (dh0_r < 0x7F800000), dh0_r, 0)
        dh1 = tl.where((dh1_r > 0) & (dh1_r < 0x7F800000), dh1_r, 0)
        dh2 = tl.where((dh2_r > 0) & (dh2_r < 0x7F800000), dh2_r, 0)
        dh3_old = tl.where((dh3_r > 0) & (dh3_r < 0x7F800000), dh3_r, 0)
        dhas = (dnxt > 0) & (dnxt < 0x7F800000)
        dnh0 = tl.where(dhas, dnxt, dh0)
        dnh1 = tl.where(dhas, dh0, dh1)
        dnh2 = tl.where(dhas, dh1, dh2)
        dnh3 = tl.where(dhas, dh2, dh3_old)
        dcur = tl.maximum(tl.maximum(dnh0, dnh1), tl.maximum(dnh2, dnh3))
        tl.store(ds_ring_ptr + 0, dnh0)
        tl.store(ds_ring_ptr + 1, dnh1)
        tl.store(ds_ring_ptr + 2, dnh2)
        tl.store(ds_ring_ptr + 3, dnh3)
        tl.store(ds_ring_ptr + 4, dcur)
        tl.store(ds_ring_ptr + 5, 0)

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
        tile_id = tl.program_id(0) + (n_tiles_q * 0)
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
            aq_eff = tl.where(
                (q_raw_i > 0) & (q_raw_i < 0x7F800000),
                tl.minimum(tl.cast(q_raw_i, tl.float32, bitcast=True) * hr_q, 3.0e38),
                4.0,
            )
            ak_eff = tl.where(
                (k_raw_i > 0) & (k_raw_i < 0x7F800000),
                tl.minimum(tl.cast(k_raw_i, tl.float32, bitcast=True) * hr_k, 3.0e38),
                4.0,
            )
            av_eff = tl.where(
                (v_raw_i > 0) & (v_raw_i < 0x7F800000),
                tl.minimum(tl.cast(v_raw_i, tl.float32, bitcast=True) * hr_v, 3.0e38),
                8.0,
            )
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
                tl.where(
                    (q_raw_i > 0) & (q_raw_i < 0x7F800000),
                    tl.minimum(tl.cast(q_raw_i, tl.float32, bitcast=True) * hr_q, 3.0e38),
                    4.0,
                ),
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
                tl.where(
                    (k_raw_i > 0) & (k_raw_i < 0x7F800000),
                    tl.minimum(tl.cast(k_raw_i, tl.float32, bitcast=True) * hr_k, 3.0e38),
                    4.0,
                ),
                1e-12,
            )
            av_eff = tl.maximum(
                tl.where(
                    (v_raw_i > 0) & (v_raw_i < 0x7F800000),
                    tl.minimum(tl.cast(v_raw_i, tl.float32, bitcast=True) * hr_v, 3.0e38),
                    8.0,
                ),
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
        tile_id = tl.program_id(0) + (n_tiles_q * 0)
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
        ring_ptr,        # [4, 6] or [5, 6] int32 delayed-amax ring (reads slot 4, updates slot 5 of site 3!)
        qkv_scales_ptr,  # [4] f32 (`qkv_scales[3] == amax_v`, 16B-aligned base pointer!)
        out_fp8_ptr,     # flat 1D [N] fp8e4m3
        bwd_scales_ptr,  # [3] f32: [s_do, scale_dp, descale_dp]
        N,
        hr_do,
        sm_ds_coef,
        hr_ds=None,
        ds_lo_coef=None,
        ds_hi_coef=None,
        *,
        UPDATE_NEXT: tl.constexpr = True,
        BLOCK: tl.constexpr = 8192,
        HAS_DS: tl.constexpr = False,
    ):
        """1-Pass Delayed-Amax `dO -> FP8 E4M3` + `bwd_scales[0..2]` + `next_amax` (ZERO double-read of dO!)."""
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        offs = tl.arange(0, BLOCK).to(tl.int64)

        raw_i = tl.load(ring_ptr + 3 * 6 + 4)
        amax_do = tl.maximum(
            tl.where(
                (raw_i > 0) & (raw_i < 0x7F800000),
                tl.minimum(tl.cast(raw_i, tl.float32, bitcast=True) * hr_do, 3.0e38),
                0.5,
            ),
            1e-12,
        )
        s_do = amax_do * (1.0 / 448.0)
        inv_scale = 448.0 / amax_do

        if pid == 0:
            amax_v = tl.load(qkv_scales_ptr + 3)
            c_ds = sm_ds_coef
            if HAS_DS:
                raw_ds = tl.load(ring_ptr + 4 * 6 + 4)
                c_obs = tl.minimum(tl.cast(raw_ds, tl.float32, bitcast=True) * hr_ds, 3.0e38)
                c_ds = tl.where(
                    (raw_ds > 0) & (raw_ds < 0x7F800000),
                    tl.minimum(tl.maximum(c_obs, ds_lo_coef), ds_hi_coef),
                    sm_ds_coef,
                )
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
    def _s15_fp8_do_delayed_quant_ds_ptr_kernel(
        do_ptr,          # flat 1D [N] bf16/fp16 contiguous
        ring_ptr,        # [4, 6] int32 delayed-amax snapshot/ring (reads slot 4 of site 3!)
        ds_ring_ptr,     # [6] int32 delayed-dS snapshot/side-table (reads slot 4!)
        next_ring_ptr,   # [4, 6] int32 live ring receiving atomic_max into slot 5 of site 3!
        qkv_scales_ptr,  # [4] f32 (`qkv_scales[3] == amax_v`)
        out_fp8_ptr,     # flat 1D [N] fp8e4m3
        bwd_scales_ptr,  # [3] f32: [s_do, scale_dp, descale_dp]
        N,
        hr_do,
        sm_ds_coef,
        hr_ds,
        ds_lo_coef,
        ds_hi_coef,
        *,
        UPDATE_NEXT: tl.constexpr = True,
        BLOCK: tl.constexpr = 8192,
        HAS_DS: tl.constexpr = False,
    ):
        """1-Pass Delayed-Amax `dO -> FP8 E4M3` reading side-table `ds_ring_ptr` (`#1615-B2-6`)."""
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        offs = tl.arange(0, BLOCK).to(tl.int64)

        raw_i = tl.load(ring_ptr + 3 * 6 + 4)
        amax_do = tl.maximum(
            tl.where(
                (raw_i > 0) & (raw_i < 0x7F800000),
                tl.minimum(tl.cast(raw_i, tl.float32, bitcast=True) * hr_do, 3.0e38),
                0.5,
            ),
            1e-12,
        )
        s_do = amax_do * (1.0 / 448.0)
        inv_scale = 448.0 / amax_do

        if pid == 0:
            amax_v = tl.load(qkv_scales_ptr + 3)
            c_ds = sm_ds_coef
            if HAS_DS:
                raw_ds = tl.load(ds_ring_ptr + 4)
                c_obs = tl.minimum(tl.cast(raw_ds, tl.float32, bitcast=True) * hr_ds, 3.0e38)
                c_ds = tl.where(
                    (raw_ds > 0) & (raw_ds < 0x7F800000),
                    tl.minimum(tl.maximum(c_obs, ds_lo_coef), ds_hi_coef),
                    sm_ds_coef,
                )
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
            tl.atomic_max(next_ring_ptr + 3 * 6 + 5, tl.cast(local_max, tl.int32, bitcast=True))

    @triton.jit
    def _s15_fp8_do_delayed_quant_strided_kernel(
        do_ptr,          # [B, H, L_q, D] bf16/fp16 strided (stride(-1) == 1, e.g., BLHD-strided from wo bwd!)
        ring_ptr,        # [4, 6] or [5, 6] int32 delayed-amax ring (site 3!)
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
        hr_ds=None,
        ds_lo_coef=None,
        ds_hi_coef=None,
        *,
        D: tl.constexpr = 128,
        BLOCK_L: tl.constexpr = 32,
        UPDATE_NEXT: tl.constexpr = True,
        HAS_DS: tl.constexpr = False,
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
            tl.where(
                (raw_i > 0) & (raw_i < 0x7F800000),
                tl.minimum(tl.cast(raw_i, tl.float32, bitcast=True) * hr_do, 3.0e38),
                0.5,
            ),
            1e-12,
        )
        s_do = amax_do * (1.0 / 448.0)
        inv_scale = 448.0 / amax_do

        if pid == 0:
            amax_v = tl.load(qkv_scales_ptr + 3)
            c_ds = sm_ds_coef
            if HAS_DS:
                raw_ds = tl.load(ring_ptr + 4 * 6 + 4)
                c_obs = tl.minimum(tl.cast(raw_ds, tl.float32, bitcast=True) * hr_ds, 3.0e38)
                c_ds = tl.where(
                    (raw_ds > 0) & (raw_ds < 0x7F800000),
                    tl.minimum(tl.maximum(c_obs, ds_lo_coef), ds_hi_coef),
                    sm_ds_coef,
                )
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
    def _s15_fp8_do_delayed_quant_strided_ds_ptr_kernel(
        do_ptr,          # [B, H, L_q, D] bf16/fp16 strided (stride(-1) == 1)
        ring_ptr,        # [4, 6] int32 delayed-amax snapshot/ring (reads slot 4 of site 3!)
        ds_ring_ptr,     # [6] int32 delayed-dS snapshot/side-table (reads slot 4!)
        next_ring_ptr,   # [4, 6] int32 live ring receiving atomic_max into slot 5 of site 3!
        qkv_scales_ptr,  # [4] f32 (`qkv_scales[3] == amax_v`)
        out_fp8_ptr,     # [B, H, L_q, D] fp8e4m3 strided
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
        *,
        D: tl.constexpr = 128,
        BLOCK_L: tl.constexpr = 32,
        UPDATE_NEXT: tl.constexpr = True,
        HAS_DS: tl.constexpr = False,
    ):
        """Persistent Strided 1-Pass Delayed-Amax `dO -> FP8 E4M3` reading `ds_ring_ptr` (`#1615-B2-6`)."""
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
            tl.where(
                (raw_i > 0) & (raw_i < 0x7F800000),
                tl.minimum(tl.cast(raw_i, tl.float32, bitcast=True) * hr_do, 3.0e38),
                0.5,
            ),
            1e-12,
        )
        s_do = amax_do * (1.0 / 448.0)
        inv_scale = 448.0 / amax_do

        if pid == 0:
            amax_v = tl.load(qkv_scales_ptr + 3)
            c_ds = sm_ds_coef
            if HAS_DS:
                raw_ds = tl.load(ds_ring_ptr + 4)
                c_obs = tl.minimum(tl.cast(raw_ds, tl.float32, bitcast=True) * hr_ds, 3.0e38)
                c_ds = tl.where(
                    (raw_ds > 0) & (raw_ds < 0x7F800000),
                    tl.minimum(tl.maximum(c_obs, ds_lo_coef), ds_hi_coef),
                    sm_ds_coef,
                )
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
            tl.atomic_max(next_ring_ptr + 3 * 6 + 5, tl.cast(local_max, tl.int32, bitcast=True))

    def _install_s15_do_positional_guards() -> None:
        """Prevent legacy positional `(UPDATE_NEXT, BLOCK)` / `(D, BLOCK_L, UPDATE_NEXT)` calls from silently binding
        into optional `hr_ds, ds_lo_coef, ds_hi_coef` parameters (`#1615-B2-7`)."""
        orig_flat_run = _s15_fp8_do_delayed_quant_kernel.run
        orig_strided_run = _s15_fp8_do_delayed_quant_strided_kernel.run

        def _flat_run(self: Any, *args: Any, grid: Any, warmup: bool = False, **kwargs: Any) -> Any:
            n = len(args)
            if n in (9, 10):
                if isinstance(args[8], bool) and "UPDATE_NEXT" not in kwargs and "HAS_DS" not in kwargs:
                    kwargs["UPDATE_NEXT"] = args[8]
                    if n == 10:
                        if "BLOCK" in kwargs:
                            raise TypeError("Duplicate BLOCK argument in _s15_fp8_do_delayed_quant_kernel")
                        kwargs["BLOCK"] = args[9]
                    args = args[:8]
                else:
                    raise TypeError(
                        "_s15_fp8_do_delayed_quant_kernel expects 8 or 11 positional runtime arguments "
                        "(pass UPDATE_NEXT/BLOCK/HAS_DS as keyword arguments)"
                    )
            elif n > 11:
                for kw_name, val in zip(("UPDATE_NEXT", "BLOCK", "HAS_DS"), args[11:]):
                    if kw_name in kwargs:
                        raise TypeError(f"Duplicate {kw_name} argument in _s15_fp8_do_delayed_quant_kernel")
                    kwargs[kw_name] = val
                if n > 14:
                    raise TypeError(f"Too many positional arguments ({n}) for _s15_fp8_do_delayed_quant_kernel")
                args = args[:11]
            return orig_flat_run(*args, grid=grid, warmup=warmup, **kwargs)

        def _strided_run(self: Any, *args: Any, grid: Any, warmup: bool = False, **kwargs: Any) -> Any:
            n = len(args)
            if n in (18, 19, 20):
                is_legacy = (
                    "D" not in kwargs
                    and "HAS_DS" not in kwargs
                    and type(args[17]) is int
                    and (n < 19 or type(args[18]) is int)
                    and (n < 20 or isinstance(args[19], bool))
                )
                if is_legacy:
                    for kw_name, val in zip(("D", "BLOCK_L", "UPDATE_NEXT"), args[17:]):
                        if kw_name in kwargs:
                            raise TypeError(f"Duplicate {kw_name} argument in _s15_fp8_do_delayed_quant_strided_kernel")
                        kwargs[kw_name] = val
                    args = args[:17]
                elif n != 20:
                    raise TypeError(
                        "_s15_fp8_do_delayed_quant_strided_kernel expects 17 or 20 positional runtime arguments "
                        "(pass D/BLOCK_L/UPDATE_NEXT/HAS_DS as keyword arguments)"
                    )
            elif n > 20:
                for kw_name, val in zip(("D", "BLOCK_L", "UPDATE_NEXT", "HAS_DS"), args[20:]):
                    if kw_name in kwargs:
                        raise TypeError(f"Duplicate {kw_name} argument in _s15_fp8_do_delayed_quant_strided_kernel")
                    kwargs[kw_name] = val
                if n > 24:
                    raise TypeError(
                        f"Too many positional arguments ({n}) for _s15_fp8_do_delayed_quant_strided_kernel"
                    )
                args = args[:20]
            return orig_strided_run(*args, grid=grid, warmup=warmup, **kwargs)

        _s15_fp8_do_delayed_quant_kernel.run = types.MethodType(_flat_run, _s15_fp8_do_delayed_quant_kernel)
        _s15_fp8_do_delayed_quant_strided_kernel.run = types.MethodType(
            _strided_run, _s15_fp8_do_delayed_quant_strided_kernel
        )

    _install_s15_do_positional_guards()

    @triton.jit
    def _s15_ds_observe_kernel(amax_dp_ptr, bwd_scales_ptr, qkv_scales_ptr, ring_ptr):
        """Record c = amax(dS) / (amax_dO * amax_V) of this backward into inline row 4 `next` slot (atomic max over
        micro-batches; non-finite / non-positive observations are dropped so they never poison the ring)."""
        a_ds = tl.load(amax_dp_ptr)
        denom = tl.load(bwd_scales_ptr) * 448.0 * tl.load(qkv_scales_ptr + 3)
        denom_ok = (denom == denom) & (denom > 1e-30) & (denom < 3.0e38)
        a_ok = (a_ds == a_ds) & (a_ds > 0.0) & (a_ds < 3.0e38)
        c = a_ds / tl.where(denom_ok, denom, 1.0)
        ok = denom_ok & a_ok & (c == c) & (c > 0.0) & (c < 3.0e38)
        tl.atomic_max(ring_ptr + 4 * 6 + 5, tl.cast(tl.where(ok, c, 0.0), tl.int32, bitcast=True), mask=ok)

    @triton.jit
    def _s15_ds_observe_ptr_kernel(amax_dp_ptr, bwd_scales_ptr, qkv_scales_ptr, ds_ring_ptr):
        """Record c = amax(dS) / (amax_dO * amax_V) into `(6,)` `ds_ring_ptr + 5` (`#1615-B2-6`)."""
        a_ds = tl.load(amax_dp_ptr)
        denom = tl.load(bwd_scales_ptr) * 448.0 * tl.load(qkv_scales_ptr + 3)
        denom_ok = (denom == denom) & (denom > 1e-30) & (denom < 3.0e38)
        a_ok = (a_ds == a_ds) & (a_ds > 0.0) & (a_ds < 3.0e38)
        c = a_ds / tl.where(denom_ok, denom, 1.0)
        ok = denom_ok & a_ok & (c == c) & (c > 0.0) & (c < 3.0e38)
        tl.atomic_max(ds_ring_ptr + 5, tl.cast(tl.where(ok, c, 0.0), tl.int32, bitcast=True), mask=ok)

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
        cta_id = tl.program_id(0) + (n_ctas_q * 0)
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

            t_idx = cta_id + (n_ctas_q * 0)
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

            t_idx = kv_cta + (n_ctas_kv * 0)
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
            d_offs = tl.arange(0, D).to(tl.int64)
            acc = tl.zeros((D,), dtype=tl.float32)
            r = n_rows_q * 0
            while r < n_rows_q:
                rows = r + r_tile
                rm = rows < n_rows_q
                vals = tl.load(dqw_part_ptr + rows.to(tl.int64)[:, None] * D + d_offs[None, :], mask=rm[:, None], other=0.0)
                acc += tl.sum(vals, axis=0)
                r += BLOCK_R
            tl.store(dqw_out_ptr + d_offs, acc)
        elif pid == 1 and USE_K_NORM:
            d_offs = tl.arange(0, D).to(tl.int64)
            acc = tl.zeros((D,), dtype=tl.float32)
            r = n_rows_k * 0
            while r < n_rows_k:
                rows = r + r_tile
                rm = rows < n_rows_k
                vals = tl.load(dkw_part_ptr + rows.to(tl.int64)[:, None] * D + d_offs[None, :], mask=rm[:, None], other=0.0)
                acc += tl.sum(vals, axis=0)
                r += BLOCK_R
            tl.store(dkw_out_ptr + d_offs, acc)
        elif pid == 2 and HAS_V_LAM:
            h_offs = tl.arange(0, BLOCK_H).to(tl.int64)
            h_mask = h_offs < H
            acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            r = n_rows_v * 0
            while r < n_rows_v:
                rows = r + r_tile
                rm = rows < n_rows_v
                vals = tl.load(
                    dvlam_part_ptr + rows.to(tl.int64)[:, None] * H + h_offs[None, :],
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


def _s15_contig(t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Resolve `is_conj`/`is_neg`, optionally cast `dtype`, and return a contiguous tensor (`#1712-4`, `#1733-5`)."""
    if t.is_conj() or t.is_neg():
        t = t.resolve_conj().resolve_neg()
    if dtype is not None and t.dtype != dtype:
        return t.to(dtype=dtype).contiguous()
    return t if t.is_contiguous() else t.contiguous()


def _s15_align_sdpa_tensor(t: torch.Tensor, want_blhd: bool, dtype: torch.dtype) -> torch.Tensor:
    """Materialize `is_neg`/`is_conj`, enforce BHLD vs BLHD strides, cast `dtype`, and guarantee 16B CUDA alignment (`#1694-3`, `#1712-4`)."""
    if t.is_conj() or t.is_neg():
        t = t.resolve_conj().resolve_neg()
    if want_blhd:
        base = t.transpose(1, 2)
        if (
            (not base.is_contiguous())
            or t.dtype != dtype
            or (base.is_cuda and not _s15_is_fake_or_meta(base) and base.numel() > 0 and (base.data_ptr() & 15) != 0)
        ):
            base = (base.to(dtype=dtype) if base.dtype != dtype else base).clone(memory_format=torch.contiguous_format)
        return base.transpose(1, 2)
    if (
        (not t.is_contiguous())
        or t.dtype != dtype
        or (t.is_cuda and not _s15_is_fake_or_meta(t) and t.numel() > 0 and (t.data_ptr() & 15) != 0)
    ):
        return (t.to(dtype=dtype) if t.dtype != dtype else t).clone(memory_format=torch.contiguous_format)
    return t


def _s15_cast_sdpa_preserve_layout(t: torch.Tensor, want_blhd: bool, dtype: torch.dtype) -> torch.Tensor:
    if t.dtype == dtype:
        return t
    if want_blhd:
        return t.transpose(1, 2).to(dtype=dtype).transpose(1, 2)
    return t.to(dtype=dtype)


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
    stats = torch.empty((B, H, Lq, 1), device=q_fp8.device, dtype=torch.float32)

    if B == 0 or Lq == 0 or Lkv == 0:
        o_emp = _alloc_bf_sdpa_tensor(B, H, Lq, D, q_fp8.device, out_dtype, out_bhld=(not q_is_blhd))
        if Lq > 0:
            o_emp.zero_()
            stats.zero_()
        return o_emp, stats

    k_is_blhd = (not k_fp8.is_contiguous()) and k_fp8.transpose(1, 2).is_contiguous()
    q_ex = _s15_align_sdpa_tensor(q_fp8, q_is_blhd, torch.float8_e4m3fn)
    k_ex = _s15_align_sdpa_tensor(k_fp8, k_is_blhd, torch.float8_e4m3fn)
    v_ex = _s15_align_sdpa_tensor(v_fp8, k_is_blhd, torch.float8_e4m3fn)
    sc_ex = _s15_align_sdpa_tensor(qkv_scales, False, torch.float32)
    # #1697-1: cuDNN 9.26 Blackwell FP8 SDPA (`_DT_FP8_E4M3`) only finalizes `_DT_BF16` O/dQ/dK/dV plans!
    exec_dt = torch.bfloat16
    o_exec = _alloc_bf_sdpa_tensor(B, H, Lq, D, q_fp8.device, exec_dt, out_bhld=(not q_is_blhd))
    o_dt = _torch_to_cudnn_dtype(exec_dt)

    with torch.cuda.device(q_fp8.device):
        dev_idx = q_fp8.device.index if q_fp8.device.index is not None else torch.cuda.current_device()
        handle = _get_thread_handle(q_fp8.device)
        q_s = tuple(int(s) for s in q_ex.stride())
        k_s = tuple(int(s) for s in k_ex.stride())
        plan, ws_bytes = _get_or_build_fwd_plan(handle, dev_idx, B, H, Lq, Lkv, D, q_s, k_s, o_dt)

        const_sc = _get_s15_const_scalars(q_fp8.device)
        amax_sink, dummy_ws = _get_s15_dev_scratch(q_fp8.device)
        ws = dummy_ws if ws_bytes == 0 else torch.empty(ws_bytes, device=q_fp8.device, dtype=torch.uint8)
        sm_c = ctypes.c_float(float(sm_scale))

        c_vp = ctypes.c_void_p
        base_s = sc_ex.data_ptr()
        base_c = const_sc.data_ptr()
        base_a = amax_sink.data_ptr()
        ptrs = (c_vp * 14)(
            q_ex.data_ptr(),
            k_ex.data_ptr(),
            v_ex.data_ptr(),
            o_exec.data_ptr(),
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
    return _s15_cast_sdpa_preserve_layout(o_exec, q_is_blhd, out_dtype), stats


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

    if B == 0 or Lq == 0 or Lkv == 0:
        dq_0 = _alloc_bf_sdpa_tensor(B, H, Lq, D, q_fp8.device, out_dtype, out_bhld=(not q_is_blhd))
        dk_0 = _alloc_bf_sdpa_tensor(B, H, Lkv, D, k_fp8.device, out_dtype, out_bhld=(not k_is_blhd))
        dv_0 = _alloc_bf_sdpa_tensor(B, H, Lkv, D, k_fp8.device, out_dtype, out_bhld=(not k_is_blhd))
        if dq_0.numel() > 0:
            dq_0.zero_()
        if dk_0.numel() > 0:
            dk_0.zero_()
        if dv_0.numel() > 0:
            dv_0.zero_()
        return dq_0, dk_0, dv_0

    # #1697-1 + #1694-3: Execute cuDNN 9.26 FP8 SDPA bwd in `_DT_BF16` with 16B-aligned BHLD/BLHD tensors!
    exec_dt = torch.bfloat16
    q_ex = _s15_align_sdpa_tensor(q_fp8, q_is_blhd, torch.float8_e4m3fn)
    k_ex = _s15_align_sdpa_tensor(k_fp8, k_is_blhd, torch.float8_e4m3fn)
    v_ex = _s15_align_sdpa_tensor(v_fp8, k_is_blhd, torch.float8_e4m3fn)
    o_ex = _s15_align_sdpa_tensor(o_c, q_is_blhd, exec_dt)
    do_ex = _s15_align_sdpa_tensor(do_fp8, q_is_blhd, torch.float8_e4m3fn)
    st_ex = _s15_align_sdpa_tensor(stats, False, torch.float32)
    qs_ex = _s15_align_sdpa_tensor(qkv_scales, False, torch.float32)
    bs_ex = _s15_align_sdpa_tensor(bwd_scales, False, torch.float32)

    dq_ex = _alloc_bf_sdpa_tensor(B, H, Lq, D, q_fp8.device, exec_dt, out_bhld=(not q_is_blhd))
    dk_ex = _alloc_bf_sdpa_tensor(B, H, Lkv, D, k_fp8.device, exec_dt, out_bhld=(not k_is_blhd))
    dv_ex = _alloc_bf_sdpa_tensor(B, H, Lkv, D, k_fp8.device, exec_dt, out_bhld=(not k_is_blhd))
    o_dt = _torch_to_cudnn_dtype(exec_dt)

    with torch.cuda.device(q_fp8.device):
        dev_idx = q_fp8.device.index if q_fp8.device.index is not None else torch.cuda.current_device()
        handle = _get_thread_handle(q_fp8.device)
        q_s = tuple(int(s) for s in q_ex.stride())
        k_s = tuple(int(s) for s in k_ex.stride())
        plan, ws_bytes = _get_or_build_bwd_plan(handle, dev_idx, B, H, Lq, Lkv, D, q_s, k_s, o_dt)

        const_sc = _get_s15_const_scalars(q_fp8.device)
        amax_sink, dummy_ws = _get_s15_dev_scratch(q_fp8.device)
        if amax_out is not None:
            amax_sink = amax_out
        ws = dummy_ws if ws_bytes == 0 else torch.empty(ws_bytes, device=q_fp8.device, dtype=torch.uint8)
        sm_c = ctypes.c_float(float(sm_scale))

        c_vp = ctypes.c_void_p
        base_s = qs_ex.data_ptr()
        base_b = bs_ex.data_ptr()
        base_c = const_sc.data_ptr()
        base_a = amax_sink.data_ptr()
        ptrs = (c_vp * 27)(
            q_ex.data_ptr(),
            k_ex.data_ptr(),
            k_ex.data_ptr(),
            v_ex.data_ptr(),
            o_ex.data_ptr(),
            do_ex.data_ptr(),
            st_ex.data_ptr(),
            dq_ex.data_ptr(),
            dk_ex.data_ptr(),
            dv_ex.data_ptr(),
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
    return (
        _s15_cast_sdpa_preserve_layout(dq_ex, q_is_blhd, out_dtype),
        _s15_cast_sdpa_preserve_layout(dk_ex, k_is_blhd, out_dtype),
        _s15_cast_sdpa_preserve_layout(dv_ex, k_is_blhd, out_dtype),
    )


def _is_broadcastable_to(src_shape: tuple[Any, ...], dst_shape: tuple[Any, ...]) -> bool:
    if len(src_shape) > len(dst_shape):
        return False
    padded = (1,) * (len(dst_shape) - len(src_shape)) + tuple(src_shape)
    for s, d in zip(padded, dst_shape):
        if s != d and s != 1:
            return False
    return True


def _check_broadcastable_to(src_shape: tuple[Any, ...], dst_shape: tuple[Any, ...], name: str) -> None:
    if not _is_broadcastable_to(src_shape, dst_shape):
        raise ValueError(f"{name} shape {tuple(src_shape)} is not broadcastable to {tuple(dst_shape)}")


def _reduce_grad_to_shape(
    grad: torch.Tensor, target_shape: tuple[Any, ...], out_dtype: torch.dtype
) -> torch.Tensor:
    if tuple(grad.shape) == tuple(target_shape):
        return (grad.to(dtype=out_dtype) if grad.dtype != out_dtype else grad).contiguous()
    nd_diff = grad.ndim - len(target_shape)
    padded = (1,) * nd_diff + tuple(target_shape)
    red_dims = tuple(i for i, (gs, ts) in enumerate(zip(grad.shape, padded)) if ts == 1 and gs != 1)
    gf = grad.float()
    if red_dims:
        gf = gf.sum(dim=red_dims, keepdim=True)
    if nd_diff > 0:
        gf = gf.reshape(target_shape)
    return gf.to(dtype=out_dtype).contiguous()


def _s15_norm_k_rope(
    ck: torch.Tensor,
    sk: torch.Tensor,
    use_rope: bool,
    B: Any,
    L_kv: Any,
    n_prefix: int,
    half_d: int,
    *,
    materialize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Normalize K-RoPE tables: 2D shared ``[L_kv - R, D/2]`` or 3D per-batch ``[B, L_kv - R, D/2]``
    (``FlashAttention3D.build_asym_kv_topk``: each batch item gathers distinct top-K tokens, #915 P0).
    ``[1, L, D/2]`` is squeezed to the shared layout.  Returns ``(ck, sk, batched_k_rope)``."""
    if not use_rope:
        return ck, sk, False
    raw_rot = L_kv - int(n_prefix)
    n_rot = raw_rot if isinstance(raw_rot, torch.SymInt) else max(int(raw_rot), 0)
    if tuple(ck.shape) != tuple(sk.shape):
        raise ValueError(f"cos_k / sin_k shapes differ: {tuple(ck.shape)} vs {tuple(sk.shape)}")
    if ck.ndim == 3 and ck.shape[0] == 1:
        ck, sk = ck.select(0, 0), sk.select(0, 0)
    if ck.ndim == 3:
        if ck.shape[0] != B or ck.shape[1] != n_rot or ck.shape[2] != half_d:
            raise ValueError(
                f"per-batch K-RoPE tables must be [B={B}, L_kv-R={n_rot}, D/2={half_d}], got "
                f"{tuple(ck.shape)} / {tuple(sk.shape)}"
            )
        if not materialize:
            return ck, sk, bool(B > 1)
        return _s15_contig(ck), _s15_contig(sk), bool(B > 1)
    if ck.ndim != 2 or ck.shape[0] != n_rot or ck.shape[1] != half_d:
        raise ValueError(
            f"K-RoPE tables must be [L_kv-R={n_rot}, D/2={half_d}] or [B, L_kv-R, D/2], got "
            f"{tuple(ck.shape)} / {tuple(sk.shape)}"
        )
    if not materialize:
        return ck, sk, False
    return _s15_contig(ck), _s15_contig(sk), False


def _validate_s15_ring_arg(amax_ring: torch.Tensor, dev: torch.device) -> None:
    if amax_ring.numel() == 0:
        return
    if amax_ring.device != dev:
        raise ValueError(f"amax_ring device {amax_ring.device} does not match Q device {dev}")
    if (
        amax_ring.dtype != torch.int32
        or not amax_ring.is_contiguous()
        or amax_ring.ndim != 2
        or amax_ring.shape[1] != S15_RING_SLOTS
        or amax_ring.shape[0] < S15_RING_NUM_SITES
    ):
        raise ValueError(
            f"amax_ring must be a contiguous 2D int32 tensor of shape [>=4, 6] (create_s15_amax_ring); "
            f"got {tuple(amax_ring.shape)} {amax_ring.dtype} contiguous={amax_ring.is_contiguous()}"
        )


def _validate_s15_fwd_inputs(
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
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    has_v0: bool,
    has_v_lam: bool,
    return_kv: bool,
) -> None:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"S15 expects 4D Q/K/V [B, L, H, D], got Q={tuple(q.shape)}, K={tuple(k.shape)}, V={tuple(v.shape)}"
        )
    for t_nm, t_chk in (("q", q), ("k", k), ("v", v)):
        if t_chk.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"S15 {t_nm} must be fp16/bf16/fp32, got {t_chk.dtype}")
    dev = q.device
    if k.device != dev or v.device != dev:
        raise ValueError(f"Q/K/V must share the same device; got {dev}, {k.device}, {v.device}")
    B, L_q, H, D = q.shape
    L_kv = k.shape[1]
    if D != 128 or k.shape[0] != B or k.shape[2] != H or k.shape[3] != D or tuple(v.shape) != tuple(k.shape):
        raise ValueError(
            f"S15 requires H_Q==H_KV, D==128 and K/V == [B, L_kv, H, 128]; got Q={tuple(q.shape)}, "
            f"K={tuple(k.shape)}, V={tuple(v.shape)}"
        )
    if int(n_prefix) < 0:
        raise ValueError(f"n_prefix must be >= 0, got {n_prefix}")
    if return_kv and L_q == 0 and L_kv > 0:
        raise ValueError("S15 fwd: return_kv=True with L_q == 0 and L_kv > 0 is unsupported (#935-6c / #1126-3)")
    if use_q_norm:
        if (
            q_norm_w is None
            or q_norm_w.device != dev
            or q_norm_w.numel() != D
            or q_norm_w.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        ):
            raise ValueError(
                f"q_norm_w must have {D} floating-point elements on {dev}, got "
                f"{None if q_norm_w is None else (tuple(q_norm_w.shape), q_norm_w.dtype, q_norm_w.device)}"
            )
    if use_k_norm:
        if (
            k_norm_w is None
            or k_norm_w.device != dev
            or k_norm_w.numel() != D
            or k_norm_w.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        ):
            raise ValueError(
                f"k_norm_w must have {D} floating-point elements on {dev}, got "
                f"{None if k_norm_w is None else (tuple(k_norm_w.shape), k_norm_w.dtype, k_norm_w.device)}"
            )
    if has_v0:
        if v0 is None or v0.device != dev or v0.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"v0 must be fp16/bf16/fp32 on {dev}")
        _check_broadcastable_to(tuple(v0.shape), (B, L_kv, H, D), "v0")
        if has_v_lam:
            if v_logit is None or v_logit.device != dev or v_logit.ndim != 1 or v_logit.shape[0] != H:
                raise ValueError(
                    f"v_logit must be [H={H}] on {dev}, got "
                    f"{None if v_logit is None else (tuple(v_logit.shape), v_logit.device)}"
                )
    if use_rope:
        half_d = D // 2
        if cos_q is None or sin_q is None or cos_k is None or sin_k is None:
            raise ValueError("use_rope=True requires non-None cos_q, sin_q, cos_k, sin_k")
        if cos_q.device != dev or sin_q.device != dev or cos_k.device != dev or sin_k.device != dev:
            raise ValueError("RoPE cos/sin tables must reside on Q device")
        if tuple(cos_q.shape) != tuple(sin_q.shape):
            raise ValueError(f"cos_q / sin_q shapes differ: {tuple(cos_q.shape)} vs {tuple(sin_q.shape)}")
        if L_q > 0:
            raw_rq = L_q - int(n_prefix)
            n_rq = raw_rq if isinstance(raw_rq, torch.SymInt) else max(int(raw_rq), 0)
            if cos_q.ndim != 2 or cos_q.shape[0] != n_rq or cos_q.shape[1] != half_d:
                raise ValueError(
                    f"cos_q/sin_q must be [L_q-R={n_rq}, {half_d}], got {tuple(cos_q.shape)} / {tuple(sin_q.shape)}"
                )
        if L_kv > 0:
            _s15_norm_k_rope(cos_k, sin_k, True, B, L_kv, int(n_prefix), half_d, materialize=False)
        elif tuple(cos_k.shape) != tuple(sin_k.shape):
            raise ValueError(f"cos_k / sin_k shapes differ: {tuple(cos_k.shape)} vs {tuple(sin_k.shape)}")
    if amax_ring is not None:
        _validate_s15_ring_arg(amax_ring, dev)


def _validate_s15_bwd_inputs(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    dk_ext: torch.Tensor,
    dv_ext: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    amax_ring: torch.Tensor,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    has_v0: bool,
    has_v_lam: bool,
    has_dk_ext: bool,
    has_dv_ext: bool,
) -> None:
    if q_in.ndim != 4 or k_in.ndim != 4 or v_in.ndim != 4:
        raise ValueError("S15 bwd expects 4D q_in/k_in/v_in")
    dev = q_in.device
    if k_in.device != dev or v_in.device != dev:
        raise ValueError("S15 bwd q_in/k_in/v_in device mismatch")
    B, L_q, H, D = q_in.shape
    L_kv = k_in.shape[1]
    if D != 128 or k_in.shape[0] != B or k_in.shape[2] != H or k_in.shape[3] != D or tuple(v_in.shape) != tuple(k_in.shape):
        raise ValueError(f"S15 bwd shape mismatch: Q={tuple(q_in.shape)}, K={tuple(k_in.shape)}, V={tuple(v_in.shape)}")
    if o.device != dev or do.device != dev or tuple(o.shape) != (B, H, L_q, D) or tuple(do.shape) != (B, H, L_q, D):
        raise ValueError(f"S15 bwd o/do must be [B, H, L_q, D]={(B, H, L_q, D)} on {dev}, got {tuple(o.shape)}, {tuple(do.shape)}")
    if has_v0:
        if v0.device != dev:
            raise ValueError("S15 bwd v0 device mismatch")
        _check_broadcastable_to(tuple(v0.shape), (B, L_kv, H, D), "v0")
        if has_v_lam and (v_logit.device != dev or v_logit.numel() != H):
            raise ValueError(f"S15 bwd v_logit must have {H} elements on {dev}")
    if use_q_norm and (q_norm_w.device != dev or q_norm_w.numel() != D):
        raise ValueError(f"S15 bwd q_norm_w must have {D} elements on {dev}")
    if use_k_norm and (k_norm_w.device != dev or k_norm_w.numel() != D):
        raise ValueError(f"S15 bwd k_norm_w must have {D} elements on {dev}")
    if has_dk_ext and (dk_ext.device != dev or tuple(dk_ext.shape) != (B, L_kv, H, D)):
        raise ValueError(f"S15 bwd dk_ext must be {(B, L_kv, H, D)} on {dev}, got {tuple(dk_ext.shape)}")
    if has_dv_ext and (dv_ext.device != dev or tuple(dv_ext.shape) != (B, L_kv, H, D)):
        raise ValueError(f"S15 bwd dv_ext must be {(B, L_kv, H, D)} on {dev}, got {tuple(dv_ext.shape)}")
    _validate_s15_ring_arg(amax_ring, dev)
    if B > 0 and L_q > 0 and L_kv > 0 and H > 0:
        if use_q_norm and (rstd_q.device != dev or rstd_q.numel() != B * L_q * H):
            raise ValueError(f"S15 bwd rstd_q size mismatch: expected {B * L_q * H}, got {tuple(rstd_q.shape)}")
        if use_k_norm and (rstd_k.device != dev or rstd_k.numel() != B * L_kv * H):
            raise ValueError(f"S15 bwd rstd_k size mismatch: expected {B * L_kv * H}, got {tuple(rstd_k.shape)}")
        if use_rope:
            half_d = D // 2
            raw_rq = L_q - int(n_prefix)
            n_rq = raw_rq if isinstance(raw_rq, torch.SymInt) else max(int(raw_rq), 0)
            if (
                cos_q.device != dev
                or sin_q.device != dev
                or cos_k.device != dev
                or sin_k.device != dev
                or cos_q.ndim != 2
                or cos_q.shape[0] != n_rq
                or cos_q.shape[1] != half_d
                or tuple(sin_q.shape) != tuple(cos_q.shape)
            ):
                raise ValueError("S15 bwd cos_q/sin_q shape or device mismatch")
            _s15_norm_k_rope(cos_k, sin_k, True, B, L_kv, int(n_prefix), half_d, materialize=False)
        if q_fp8.numel() > 0 or (q_in.is_cuda and is_cudnn_fp8_sdpa_available(dev)):
            if (
                q_fp8.device != dev
                or k_fp8.device != dev
                or v_fp8.device != dev
                or stats.device != dev
                or qkv_scales.device != dev
                or tuple(q_fp8.shape) != (B, H, L_q, D)
                or tuple(k_fp8.shape) != (B, H, L_kv, D)
                or tuple(v_fp8.shape) != (B, H, L_kv, D)
                or tuple(stats.shape) != (B, H, L_q, 1)
                or qkv_scales.numel() < 4
            ):
                raise ValueError("S15 bwd saved FP8 SDPA tensor shape/device mismatch")


def _s15_rotate_cpu_2d_no_version(arr_t: torch.Tensor) -> None:
    """Rotate a 1D `(6,)` or 2D `(N, 6)` CPU `int32` ring via `.numpy()` view (`0` autograd `_version` bumps!)."""
    np_view = arr_t.detach().numpy()
    r2 = np_view.reshape(-1, S15_RING_SLOTS)
    h0 = r2[:, 0].copy()
    h1 = r2[:, 1].copy()
    h2 = r2[:, 2].copy()
    h3 = r2[:, 3].copy()
    nxt = r2[:, 5].copy()
    h0 = h0 * ((h0 > 0) & (h0 < _S15_F32_POS_INF_BITS))
    h1 = h1 * ((h1 > 0) & (h1 < _S15_F32_POS_INF_BITS))
    h2 = h2 * ((h2 > 0) & (h2 < _S15_F32_POS_INF_BITS))
    h3 = h3 * ((h3 > 0) & (h3 < _S15_F32_POS_INF_BITS))
    has_n = (nxt > 0) & (nxt < _S15_F32_POS_INF_BITS)
    nh0 = h0 * (~has_n) + nxt * has_n
    nh1 = h1 * (~has_n) + h0 * has_n
    nh2 = h2 * (~has_n) + h1 * has_n
    nh3 = h3 * (~has_n) + h2 * has_n
    r2[:, 0] = nh0
    r2[:, 1] = nh1
    r2[:, 2] = nh2
    r2[:, 3] = nh3
    c01 = nh0 * (nh0 >= nh1) + nh1 * (nh1 > nh0)
    c23 = nh2 * (nh2 >= nh3) + nh3 * (nh3 > nh2)
    r2[:, 4] = c01 * (c01 >= c23) + c23 * (c23 > c01)
    r2[:, 5] = 0


def _s15_rotate_ring_and_ds_inplace(amax_ring: torch.Tensor) -> None:
    """Rotate `amax_ring` (and its `(6,)` `dS` side-table if `[4, 6]`) in 1 GPU launch or 0-version-bump CPU op."""
    if amax_ring.numel() < S15_RING_NUM_SITES * S15_RING_SLOTS:
        return
    has_inline_ds = _s15_ring_has_ds(amax_ring)
    ext_ds = None if has_inline_ds else _s15_resolve_ds_ring(amax_ring)
    if _HAS_TRITON and amax_ring.is_cuda:
        if ext_ds is not None:
            _s15_fast_triton_launch(
                _s15_rotate_amax_and_ds_ring_kernel,
                ("s15_rot_ds", amax_ring.device.index, S15_RING_NUM_SITES),
                (1,),
                (amax_ring, ext_ds),
                {"NUM_SITES": S15_RING_NUM_SITES, "num_warps": 1},
                amax_ring.device,
            )
        else:
            n_rot_sites = S15_RING_ROWS if has_inline_ds else S15_RING_NUM_SITES
            _s15_fast_triton_launch(
                _s15_rotate_amax_ring_kernel,
                ("s15_rot", amax_ring.device.index, n_rot_sites),
                (1,),
                (amax_ring,),
                {"NUM_SITES": n_rot_sites, "num_warps": 1},
                amax_ring.device,
            )
        return
    if amax_ring.device.type == "cpu":
        _s15_rotate_cpu_2d_no_version(amax_ring)
        if ext_ds is not None and ext_ds.device.type == "cpu":
            _s15_rotate_cpu_2d_no_version(ext_ds)
        return
    # Generic non-CPU / non-Triton fallback
    for t_rot in ((amax_ring, ext_ds.unsqueeze(0)) if ext_ds is not None else (amax_ring,)):
        h0 = torch.where((t_rot[:, 0] > 0) & (t_rot[:, 0] < _S15_F32_POS_INF_BITS), t_rot[:, 0], 0)
        h1 = torch.where((t_rot[:, 1] > 0) & (t_rot[:, 1] < _S15_F32_POS_INF_BITS), t_rot[:, 1], 0)
        h2 = torch.where((t_rot[:, 2] > 0) & (t_rot[:, 2] < _S15_F32_POS_INF_BITS), t_rot[:, 2], 0)
        h3 = torch.where((t_rot[:, 3] > 0) & (t_rot[:, 3] < _S15_F32_POS_INF_BITS), t_rot[:, 3], 0)
        nxt = t_rot[:, 5].clone()
        has_n = (nxt > 0) & (nxt < _S15_F32_POS_INF_BITS)
        nh0 = torch.where(has_n, nxt, h0)
        nh1 = torch.where(has_n, h0, h1)
        nh2 = torch.where(has_n, h1, h2)
        nh3 = torch.where(has_n, h2, h3)
        t_rot[:, 0] = nh0
        t_rot[:, 1] = nh1
        t_rot[:, 2] = nh2
        t_rot[:, 3] = nh3
        t_rot[:, 4] = torch.maximum(torch.maximum(nh0, nh1), torch.maximum(nh2, nh3))
        t_rot[:, 5] = 0


@torch.library.custom_op("gb300_lab::s15_rotate_amax_ring_v1", mutates_args=("amax_ring",))
def _s15_rotate_amax_ring_v1(amax_ring: torch.Tensor) -> None:
    _validate_s15_ring_arg(amax_ring, amax_ring.device)
    _s15_rotate_ring_and_ds_inplace(amax_ring)


@_s15_rotate_amax_ring_v1.register_fake
def _(amax_ring: torch.Tensor) -> None:
    _validate_s15_ring_arg(amax_ring, amax_ring.device)
    return None


def _s15_cpu_float_to_ring_bits(val: float) -> int:
    if not math.isfinite(val) or val <= 1.5e-12 or val >= 3.0e38:
        return 0
    return int(torch.tensor(val, dtype=torch.float32).view(torch.int32).item())


def _s15_run_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    scale_ring: torch.Tensor,
    live_ring: torch.Tensor | None,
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
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    _validate_s15_fwd_inputs(
        q, k, v,
        v0 if has_v0 else None,
        q_norm_w if use_q_norm else None,
        k_norm_w if use_k_norm else None,
        v_logit if (has_v0 and has_v_lam) else None,
        cos_q if use_rope else None,
        sin_q if use_rope else None,
        cos_k if use_rope else None,
        sin_k if use_rope else None,
        scale_ring,
        n_prefix,
        use_q_norm,
        use_k_norm,
        use_rope,
        has_v0,
        has_v_lam,
        return_kv,
    )
    if live_ring is not None and live_ring is not scale_ring:
        _validate_s15_ring_arg(live_ring, q.device)

    out_dtype = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    qc = _s15_contig(q, out_dtype)
    kc = _s15_contig(k, out_dtype)
    vc = _s15_contig(v, out_dtype)
    B, L_q, H, D = qc.shape
    L_kv = int(kc.shape[1])
    half_d = D // 2
    dev = qc.device

    if B == 0 or L_q == 0 or L_kv == 0 or H == 0:
        o_e = _alloc_bf_sdpa_tensor(B, H, L_q, D, dev, out_dtype, out_bhld)
        st_e = torch.empty((B, H, L_q, 1), device=dev, dtype=torch.float32)
        if o_e.numel() > 0:
            o_e.zero_()
            st_e.zero_()
        q8_e = _alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        k8_e = _alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        v8_e = _alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        if q8_e.numel() > 0:
            q8_e.zero_()
        if k8_e.numel() > 0:
            k8_e.zero_()
        if v8_e.numel() > 0:
            v8_e.zero_()
        sc_e = torch.ones((4,), device=dev, dtype=torch.float32) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float32)
        rq_e = torch.empty((B * L_q, H), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        rk_e = torch.empty((B * L_kv, H), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        kr_e = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dtype) if return_kv else torch.empty((0,), device=dev, dtype=out_dtype)
        vr_e = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dtype) if return_kv else torch.empty((0,), device=dev, dtype=out_dtype)
        return o_e, st_e, q8_e, k8_e, v8_e, sc_e, rq_e, rk_e, kr_e, vr_e

    if has_v0:
        v0_exp = v0 if tuple(v0.shape) == (B, L_kv, H, D) else v0.expand(B, L_kv, H, D)
        v0c = _s15_contig(v0_exp, out_dtype)
    else:
        v0c = vc
    if use_q_norm:
        qwc = _s15_contig(q_norm_w, torch.float32 if q_norm_w.dtype == torch.float64 else None)
    else:
        qwc = qc
    if use_k_norm:
        kwc = _s15_contig(k_norm_w, torch.float32 if k_norm_w.dtype == torch.float64 else None)
    else:
        kwc = kc
    vlc = _s15_contig(v_logit, torch.float32) if (has_v0 and has_v_lam) else qc
    cq = _s15_contig(cos_q, torch.float32) if use_rope else qc
    sq = _s15_contig(sin_q, torch.float32) if use_rope else qc
    ck = _s15_contig(cos_k, torch.float32) if use_rope else kc
    sk = _s15_contig(sin_k, torch.float32) if use_rope else kc
    ck, sk, batched_k_rope = _s15_norm_k_rope(ck, sk, use_rope, B, L_kv, int(n_prefix), half_d)

    rstd_q = torch.empty((B * L_q, H), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    rstd_k = torch.empty((B * L_kv, H), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    mut_ring: torch.Tensor | None = live_ring
    can_mut = mut_ring is not None and mut_ring.numel() >= S15_RING_NUM_SITES * S15_RING_SLOTS

    if _HAS_TRITON and qc.is_cuda and is_cudnn_fp8_sdpa_available(dev):
        if rotate_ring and can_mut and mut_ring is not None:
            _s15_rotate_ring_and_ds_inplace(mut_ring)

        h_chunk = 4 if (H % 4 == 0) else (2 if (H % 2 == 0) else 1)
        h_groups = H // h_chunk
        block_l = 32
        block_hd = 64
        n_tiles_q = _ceil_div(L_q, block_l)
        n_tiles_kv = _ceil_div(L_kv, block_l)
        n_bhc = B * h_groups
        grid = (n_tiles_q + n_tiles_kv, n_bhc)

        if use_delayed_fast:
            # When `eff_upd_next=True`, `mut_ring[:, 4]` matches `scale_ring[:, 4]` and receives `next_amax` in slot 5.
            # When `eff_upd_next=False` (checkpoint replay / no_grad / read-only `ring_snap`), `scale_ring` is read-only!
            eff_upd_next = bool(update_next and can_mut)
            kern_ring = mut_ring if (eff_upd_next and mut_ring is not None) else scale_ring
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
                "s15_fwd_del", dev.index, qc.dtype, kc.dtype, vc.dtype, v0c.dtype, qwc.dtype, kwc.dtype,
                H, h_chunk, half_d, float(eps), bool(use_q_norm), bool(use_k_norm), bool(use_rope),
                bool(has_v0), bool(has_v_lam), bool(out_bhld), store_k_bf, store_v_bf, eff_upd_next, bool(batched_k_rope),
                _s15_int_spec_tag(L_q), _s15_int_spec_tag(L_kv), _s15_int_spec_tag(int(n_prefix)),
                _s15_int_spec_tag(n_tiles_q),
            )
            r_args = (
                qc, kc, vc, v0c, qwc, kwc, vlc,
                cq, sq, ck, sk, kern_ring,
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
                "STORE_K_BF16": store_k_bf, "STORE_V_BF16": store_v_bf, "UPDATE_NEXT": eff_upd_next,
                "BLOCK_L": block_l, "BLOCK_HD": block_hd, "num_warps": 4, "num_stages": 2,
            }
            _s15_fast_triton_launch(_s15_fa3d_qkv_prep_fp8_delayed_kernel, ck_key, grid, r_args, c_kw, dev)
        else:
            q_bf = _alloc_bf_sdpa_tensor(B, H, L_q, D, dev, out_dtype, out_bhld)
            k_bf = _alloc_bf_sdpa_tensor(B, H, L_kv, D, dev, out_dtype, out_bhld)
            v_bf = _alloc_bf_sdpa_tensor(B, H, L_kv, D, dev, out_dtype, out_bhld)
            q_bf_base = q_bf if out_bhld else q_bf.transpose(1, 2)
            k_bf_base = k_bf if out_bhld else k_bf.transpose(1, 2)
            v_bf_base = v_bf if out_bhld else v_bf.transpose(1, 2)
            amax_i32 = torch.zeros((3,), device=dev, dtype=torch.int32)

            with torch.cuda.device(dev):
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
                if seed_ring_from_exact and can_mut and mut_ring is not None:
                    _s15_seed_ring_from_qkv_scales_kernel[(1,)](qkv_scales, mut_ring, num_warps=1)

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

    # Pure PyTorch fallback (CPU / non-Blackwell unit tests; guard against CPU FP16 autocast `#1672-5c`)
    with torch.amp.autocast("cpu", enabled=False), torch.amp.autocast("cuda", enabled=False):
        if rotate_ring and can_mut and mut_ring is not None:
            _s15_rotate_ring_and_ds_inplace(mut_ring)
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
                if p.shape[1] == 0:
                    return t
                p1, p2 = p[..., :half_d], p[..., half_d:]
                nb = c.shape[0] if c.ndim == 3 else 1
                c4, s4 = c.reshape(nb, p.shape[1], 1, half_d), s.reshape(nb, p.shape[1], 1, half_d)
                pr = torch.cat([p1 * c4 - p2 * s4, p1 * s4 + p2 * c4], dim=-1)
                return torch.cat([pre, pr], dim=1) if pre is not None else pr
            qf = _rot_pt(qf, cq, sq)
            kf = _rot_pt(kf, ck, sk)
        vf = vc.float()
        if has_v0:
            lam = torch.sigmoid(vlc).view(1, 1, H, 1) if has_v_lam else 0.5
            vf = (1.0 - lam) * vf + lam * v0c.float()
        if can_mut and mut_ring is not None and mut_ring.device.type == "cpu":
            if seed_ring_from_exact:
                np_m = mut_ring.detach().numpy()
                for site_idx, t_f in ((S15_SITE_Q, qf), (S15_SITE_K, kf), (S15_SITE_V, vf)):
                    finite_m = torch.isfinite(t_f)
                    mx = float(t_f.detach().abs().masked_fill(~finite_m, 0.0).max().item()) if bool(finite_m.all()) else 0.0
                    np_m[site_idx, :5] = _s15_cpu_float_to_ring_bits(mx)
                    np_m[site_idx, 5] = 0
            elif update_next:
                np_m = mut_ring.detach().numpy()
                for site_idx, t_f in ((S15_SITE_Q, qf), (S15_SITE_K, kf), (S15_SITE_V, vf)):
                    finite_m = torch.isfinite(t_f)
                    mx = float(t_f.detach().abs().masked_fill(~finite_m, 0.0).max().item())
                    ib = _s15_cpu_float_to_ring_bits(mx)
                    if ib > int(np_m[site_idx, 5]):
                        np_m[site_idx, 5] = ib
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
    q8.zero_()
    k8.zero_()
    v8.zero_()
    qsc = torch.ones((4,), device=dev, dtype=torch.float32)
    return o, stats, q8, k8, v8, qsc, rstd_q, rstd_k, k_ret, v_ret


def _s15_fwd_fake_impl(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    amax_ring: torch.Tensor,
    n_prefix: int, use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    out_bhld: bool, return_kv: bool, need_bwd: bool,
):
    _validate_s15_fwd_inputs(
        q, k, v,
        v0 if has_v0 else None,
        q_norm_w if use_q_norm else None,
        k_norm_w if use_k_norm else None,
        v_logit if (has_v0 and has_v_lam) else None,
        cos_q if use_rope else None,
        sin_q if use_rope else None,
        cos_k if use_rope else None,
        sin_k if use_rope else None,
        amax_ring,
        n_prefix,
        use_q_norm,
        use_k_norm,
        use_rope,
        has_v0,
        has_v_lam,
        return_kv,
    )
    B, L_q, H, D = q.shape
    L_kv = k.shape[1]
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


@torch.library.custom_op("gb300_lab::s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1", mutates_args=("amax_ring",))
def _s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    amax_ring: torch.Tensor,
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
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Fused `Q/K-Norm + 2D-RoPE + v0_resid -> Direct FP8 E4M3 -> cuDNN 9.26 FP8 SDPA` forward."""
    return _s15_run_fwd_impl(
        q, k, v, v0, q_norm_w, k_norm_w, v_logit,
        cos_q, sin_q, cos_k, sin_k,
        amax_ring, amax_ring,
        eps, sm_scale, n_prefix, hr_q, hr_k, hr_v,
        use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
        out_bhld, return_kv, rotate_ring, use_delayed_fast, seed_ring_from_exact, update_next, need_bwd,
    )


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
    return _s15_fwd_fake_impl(
        q, k, v, v0, q_norm_w, k_norm_w, v_logit, cos_q, sin_q, cos_k, sin_k, amax_ring,
        n_prefix, use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam, out_bhld, return_kv, need_bwd,
    )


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


def _s15_run_bwd_impl(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    dk_ext: torch.Tensor,
    dv_ext: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    amax_ring: torch.Tensor,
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
    scale_ring_override: torch.Tensor | None = None,
    ds_snap_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    eff_val_ring = scale_ring_override if (scale_ring_override is not None and scale_ring_override.numel() >= S15_RING_NUM_SITES * S15_RING_SLOTS) else amax_ring
    _validate_s15_bwd_inputs(
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
        rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
        q_fp8, k_fp8, v_fp8, o, do, dk_ext, dv_ext, stats, qkv_scales, eff_val_ring,
        n_prefix, use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam, has_dk_ext, has_dv_ext,
    )
    out_dtype = o.dtype if o.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    B, L_q, H, D = q_in.shape
    L_kv = int(k_in.shape[1])
    half_d = D // 2
    dev = q_in.device
    v0_orig_shape = tuple(v0.shape) if has_v0 else ()

    if B == 0 or L_q == 0 or L_kv == 0 or H == 0:
        dq_in = torch.zeros((B, L_q, H, D), device=dev, dtype=out_dtype)
        dk_in = torch.zeros((B, L_kv, H, D), device=dev, dtype=out_dtype)
        dv_in = torch.zeros((B, L_kv, H, D), device=dev, dtype=out_dtype)
        dv0 = torch.zeros(v0_orig_shape, device=dev, dtype=out_dtype) if has_v0 else torch.empty((0,), device=dev, dtype=out_dtype)
        dqw = torch.zeros((D,), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dkw = torch.zeros((D,), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dv_lam = torch.zeros((H,), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32)
        return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam

    q_is_blhd = (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous()
    o_r = o.resolve_conj().resolve_neg() if (o.is_conj() or o.is_neg()) else o
    o_c = o_r.to(dtype=out_dtype) if o_r.dtype != out_dtype else o_r
    if o_c.stride() != q_fp8.stride():
        o_c = o_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else o_c.contiguous()
    do_r = do.resolve_conj().resolve_neg() if (do.is_conj() or do.is_neg()) else do
    do_c = do_r.to(dtype=out_dtype) if do_r.dtype != out_dtype else do_r

    qkv_sc = _s15_contig(qkv_scales)
    stats_c = _s15_contig(stats)
    sm_ds_coef = abs(float(sm_scale)) * float(ds_scale_coef)
    sc_ring = eff_val_ring
    has_live_bwd_ring = amax_ring.numel() >= S15_RING_NUM_SITES * S15_RING_SLOTS
    eff_upd_next_do = bool(update_next_do and has_live_bwd_ring)
    next_ring = amax_ring if has_live_bwd_ring else sc_ring
    ds_live = _s15_resolve_ds_ring(amax_ring) if has_live_bwd_ring else None
    if ds_snap_override is not None and ds_snap_override.numel() >= S15_RING_SLOTS:
        ds_sc = ds_snap_override if (ds_live is not None or _s15_ring_has_ds(sc_ring)) else None
    else:
        ds_sc = _s15_resolve_ds_ring(sc_ring) if sc_ring.numel() >= S15_RING_NUM_SITES * S15_RING_SLOTS else None
    has_ds = ds_sc is not None
    ds_ptr_arg = ds_sc if ds_sc is not None else sc_ring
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
                ck_do = ("s15_do_del", dev.index, do_src.dtype, eff_upd_next_do, bool(has_ds), _s15_int_spec_tag(N_do))
                _s15_fast_triton_launch(
                    _s15_fp8_do_delayed_quant_ds_ptr_kernel,
                    ck_do,
                    (n_b_do,),
                    (do_src, sc_ring, ds_ptr_arg, next_ring, qkv_sc, do_dst, bwd_scales, N_do, float(hr_do), sm_ds_coef,
                     S15_DS_HEADROOM, ds_lo_coef, ds_hi_coef),
                    {"UPDATE_NEXT": eff_upd_next_do, "BLOCK": BLOCK_DO, "HAS_DS": bool(has_ds), "num_warps": 8},
                    dev,
                )
            elif do_c.stride(-1) == 1 and D in (64, 128, 256):
                src_sb, src_sh, src_sl, _ = do_c.stride()
                dst_sb, dst_sh, dst_sl, _ = do_fp8.stride()
                BLOCK_L = 32
                n_tiles_l = triton.cdiv(L_q, BLOCK_L)
                n_progs_do = min(B * H * n_tiles_l, 512)
                ck_dos = (
                    "s15_do_strided_p",
                    dev.index,
                    do_c.dtype,
                    D,
                    eff_upd_next_do,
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
                    _s15_fp8_do_delayed_quant_strided_ds_ptr_kernel,
                    ck_dos,
                    (n_progs_do,),
                    (
                        do_c, sc_ring, ds_ptr_arg, next_ring, qkv_sc, do_fp8, bwd_scales,
                        src_sb, src_sh, src_sl, dst_sb, dst_sh, dst_sl,
                        B, H, L_q, n_tiles_l, float(hr_do), sm_ds_coef,
                        S15_DS_HEADROOM, ds_lo_coef, ds_hi_coef,
                    ),
                    {"D": D, "BLOCK_L": BLOCK_L, "UPDATE_NEXT": eff_upd_next_do, "HAS_DS": bool(has_ds),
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
                ck_do = ("s15_do_del", dev.index, do_src.dtype, eff_upd_next_do, bool(has_ds), _s15_int_spec_tag(N_do))
                _s15_fast_triton_launch(
                    _s15_fp8_do_delayed_quant_ds_ptr_kernel,
                    ck_do,
                    (n_b_do,),
                    (do_src, sc_ring, ds_ptr_arg, next_ring, qkv_sc, do_dst, bwd_scales, N_do, float(hr_do), sm_ds_coef,
                     S15_DS_HEADROOM, ds_lo_coef, ds_hi_coef),
                    {"UPDATE_NEXT": eff_upd_next_do, "BLOCK": BLOCK_DO, "HAS_DS": bool(has_ds), "num_warps": 8},
                    dev,
                )
        else:
            if do_c.stride() != q_fp8.stride():
                do_c = do_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else do_c.contiguous()
            do_fp8, bwd_scales = _quantize_do_fp8_fused(do_c, qkv_sc.narrow(0, 3, 1), sm_ds_coef)
            if seed_do_ring and amax_ring.numel() >= S15_RING_NUM_SITES * S15_RING_SLOTS:
                with torch.cuda.device(dev):
                    _s15_seed_ring_from_do_scales_kernel[(1,)](bwd_scales, amax_ring, num_warps=1)
            elif eff_upd_next_do:
                with torch.inference_mode(False):
                    ado = bwd_scales[0] * 448.0
                    ado_i = torch.where(
                        (ado > 1.5e-12) & (ado < 3.0e38),
                        ado.view(torch.int32),
                        amax_ring.new_zeros(()),
                    ).to(torch.int32)
                    amax_ring[S15_SITE_DO, 5] = torch.maximum(amax_ring[S15_SITE_DO, 5], ado_i)

        # 2. Native `cuDNN 9.26` Blackwell FP8 SDPA backward
        obs_ds_flag = ds_live is not None
        ds_amax = torch.empty((4,), device=dev, dtype=torch.float32) if obs_ds_flag else None
        dq_sdpa, dk_sdpa, dv_sdpa = _s15_cudnn_fp8_exec_bwd(
            q_fp8, k_fp8, v_fp8, o_c, do_fp8, stats_c, qkv_sc, bwd_scales, float(sm_scale), out_dtype,
            amax_out=ds_amax,
        )
        if obs_ds_flag and ds_live is not None:
            _s15_fast_triton_launch(
                _s15_ds_observe_ptr_kernel,
                ("s15_ds_obs_p", dev.index),
                (1,),
                (ds_amax, bwd_scales, qkv_sc, ds_live),
                {"num_warps": 1},
                dev,
            )
        del do_fp8, bwd_scales

        # 3. Convert [B, H, L, D] -> [B, L, H, D] view (ZERO copy!) & accumulate optional return_kv grads IN-PLACE!
        dq_blhd = dq_sdpa.transpose(1, 2)
        dk_blhd = dk_sdpa.transpose(1, 2)
        dv_blhd = dv_sdpa.transpose(1, 2)
        if has_dk_ext:
            dk_blhd.add_(dk_ext.to(dtype=out_dtype) if dk_ext.dtype != out_dtype else dk_ext)
        if has_dv_ext:
            dv_blhd.add_(dv_ext.to(dtype=out_dtype) if dv_ext.dtype != out_dtype else dv_ext)

        # 4. Persistent zero-atomic deterministic Q/K-Norm + 2D-RoPE + v0_resid backward
        qc = _s15_contig(q_in, out_dtype)
        kc = _s15_contig(k_in, out_dtype)
        vc = _s15_contig(v_in, out_dtype) if has_v0 else kc
        if has_v0:
            v0_exp = v0 if v0_orig_shape == (B, L_kv, H, D) else v0.expand(B, L_kv, H, D)
            v0c = _s15_contig(v0_exp, out_dtype)
        else:
            v0c = kc
        if use_q_norm:
            qwc = _s15_contig(q_norm_w, torch.float32 if q_norm_w.dtype == torch.float64 else None)
        else:
            qwc = qc
        if use_k_norm:
            kwc = _s15_contig(k_norm_w, torch.float32 if k_norm_w.dtype == torch.float64 else None)
        else:
            kwc = kc
        vlc = _s15_contig(v_logit, torch.float32) if (has_v0 and has_v_lam) else qc
        rq = _s15_contig(rstd_q, torch.float32) if use_q_norm else qc
        rk = _s15_contig(rstd_k, torch.float32) if use_k_norm else kc
        cq = _s15_contig(cos_q, torch.float32) if use_rope else qc
        sq = _s15_contig(sin_q, torch.float32) if use_rope else qc
        ck = _s15_contig(cos_k, torch.float32) if use_rope else kc
        sk = _s15_contig(sin_k, torch.float32) if use_rope else kc
        ck, sk, batched_k_rope = _s15_norm_k_rope(ck, sk, use_rope, B, L_kv, int(n_prefix), half_d)
        dqo = dq_blhd if dq_blhd.stride(-1) == 1 else dq_blhd.contiguous()
        dko = dk_blhd if dk_blhd.stride(-1) == 1 else dk_blhd.contiguous()
        dvo = dv_blhd if dv_blhd.stride(-1) == 1 else dv_blhd.contiguous()

        dq_in = dqo if dqo.is_contiguous() else torch.empty_like(qc)
        dk_in = dko if dko.is_contiguous() else torch.empty_like(kc)
        skip_v = not bool(has_v0)
        if skip_v:
            dv_in = dvo if dvo.is_contiguous() else dvo.contiguous()
            dv0_full = torch.empty((0,), device=dev, dtype=out_dtype)
        else:
            dv_in = dvo if dvo.is_contiguous() else torch.empty_like(vc)
            dv0_full = torch.empty_like(v0c)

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
            "s15_bwd_prep_p", dev.index, qc.dtype, kc.dtype, vc.dtype, v0c.dtype, qwc.dtype, kwc.dtype,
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
            dq_in, dk_in, dv_in, dv0_full,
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

        # 5. Single 3-CTA 2D-tiled deterministic reduction for `(dqw, dkw, dv_lam)`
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
        dv0_ret = _reduce_grad_to_shape(dv0_full, v0_orig_shape, out_dtype) if has_v0 else dv0_full
        return dq_in, dk_in, dv_in, dv0_ret, dqw, dkw, dv_lam

    # Pure analytical PyTorch fallback (CPU / non-Blackwell unit tests; zero nested autograd!)
    def _rot_pt_b(t: torch.Tensor, c: torch.Tensor, s: torch.Tensor, inv: bool = False) -> torch.Tensor:
        pre = t[:, :n_prefix] if n_prefix > 0 else None
        p = t[:, n_prefix:] if n_prefix > 0 else t
        if p.shape[1] == 0:
            return t
        p1, p2 = p[..., :half_d], p[..., half_d:]
        nb = c.shape[0] if c.ndim == 3 else 1
        c4 = c.float().reshape(nb, p.shape[1], 1, half_d)
        s4 = s.float().reshape(nb, p.shape[1], 1, half_d)
        if not inv:
            pr = torch.cat([p1 * c4 - p2 * s4, p1 * s4 + p2 * c4], dim=-1)
        else:
            pr = torch.cat([p1 * c4 + p2 * s4, -p1 * s4 + p2 * c4], dim=-1)
        return torch.cat([pre, pr], dim=1) if pre is not None else pr

    # [P2-5] Match forward's `qc/kc/vc/v0c = to(out_dtype)` rounding on FP32 inputs; guard CPU autocast (`#1672-5c`)
    with torch.amp.autocast("cpu", enabled=False), torch.amp.autocast("cuda", enabled=False):
        qt = q_in.to(dtype=out_dtype).float()
        kt = k_in.to(dtype=out_dtype).float()
        vt = v_in.to(dtype=out_dtype).float()
        xh_q = qt * rstd_q.float().view(B, L_q, H, 1) if use_q_norm else qt
        qf = xh_q * q_norm_w.float().view(1, 1, 1, D) if use_q_norm else qt
        xh_k = kt * rstd_k.float().view(B, L_kv, H, 1) if use_k_norm else kt
        kf = xh_k * k_norm_w.float().view(1, 1, 1, D) if use_k_norm else kt
        if use_rope:
            qf = _rot_pt_b(qf, cos_q, sin_q, inv=False)
            kf = _rot_pt_b(kf, cos_k, sin_k, inv=False)
        if has_v0:
            v0t = (v0 if v0_orig_shape == (B, L_kv, H, D) else v0.expand(B, L_kv, H, D)).to(dtype=out_dtype).float()
            lam = torch.sigmoid(v_logit.float()).view(1, 1, H, 1) if has_v_lam else 0.5
            vf = (1.0 - lam) * vt + lam * v0t
        else:
            v0t = vt
            lam = 0.5
            vf = vt

        Q_b, K_b, V_b = (t_.to(dtype=out_dtype).float().transpose(1, 2) for t_ in (qf, kf, vf))
        S_b = torch.matmul(Q_b, K_b.transpose(-1, -2)) * float(sm_scale)
        P_b = torch.softmax(S_b, dim=-1)
        O_b = torch.matmul(P_b, V_b)
        dO_b = do.to(dtype=out_dtype).float()
        dV_b = torch.matmul(P_b.transpose(-1, -2), dO_b)
        dP_b = torch.matmul(dO_b, V_b.transpose(-1, -2))
        D_s = (dO_b * O_b).sum(dim=-1, keepdim=True)
        dS_b = P_b * (dP_b - D_s) * float(sm_scale)
        dQ_b = torch.matmul(dS_b, K_b)
        dK_b = torch.matmul(dS_b.transpose(-1, -2), Q_b)

    if amax_ring.device.type == "cpu" and has_live_bwd_ring:
        fin_do = torch.isfinite(dO_b)
        mx_do = float(dO_b.detach().abs().masked_fill(~fin_do, 0.0).max().item())
        np_r = amax_ring.detach().numpy()
        if seed_do_ring and not use_delayed_do:
            np_r[S15_SITE_DO, :5] = _s15_cpu_float_to_ring_bits(mx_do if bool(fin_do.all()) else 0.0)
            np_r[S15_SITE_DO, 5] = 0
        elif eff_upd_next_do:
            ib_do = _s15_cpu_float_to_ring_bits(mx_do)
            if ib_do > int(np_r[S15_SITE_DO, 5]):
                np_r[S15_SITE_DO, 5] = ib_do
        if ds_live is not None and ds_live.device.type == "cpu":
            fin_v = torch.isfinite(V_b)
            mx_v = float(V_b.detach().abs().masked_fill(~fin_v, 0.0).max().item())
            fin_ds = torch.isfinite(dS_b)
            mx_ds = float(dS_b.detach().abs().masked_fill(~fin_ds, 0.0).max().item())
            denom_pt = mx_do * mx_v
            if (
                bool(fin_do.all() and fin_v.all() and fin_ds.all())
                and 1e-30 < denom_pt < 3.0e38
                and 0.0 < mx_ds < 3.0e38
            ):
                c_pt = mx_ds / denom_pt
                ib_ds = _s15_cpu_float_to_ring_bits(c_pt)
                np_ds = ds_live.detach().numpy()
                if ib_ds > int(np_ds[5]):
                    np_ds[5] = ib_ds

    dq_y = dQ_b.transpose(1, 2)
    dk_y = dK_b.transpose(1, 2) + (dk_ext.to(dtype=out_dtype).float() if has_dk_ext else 0.0)
    dv_y = dV_b.transpose(1, 2) + (dv_ext.to(dtype=out_dtype).float() if has_dv_ext else 0.0)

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
        dv0 = _reduce_grad_to_shape(lam * dv_y, v0_orig_shape, out_dtype)
        if has_v_lam:
            lam_1d = torch.sigmoid(v_logit.float())
            dv_lam = (dv_y * (v0t - vt)).sum(dim=(0, 1, 3)) * lam_1d * (1.0 - lam_1d)
        else:
            dv_lam = torch.empty((0,), device=dev, dtype=torch.float32)
    else:
        dv_in = dv_y.to(dtype=out_dtype)
        dv0 = torch.empty((0,), device=dev, dtype=out_dtype)
        dv_lam = torch.empty((0,), device=dev, dtype=torch.float32)
    return dq_in.contiguous(), dk_in.contiguous(), dv_in.contiguous(), dv0.contiguous(), dqw, dkw, dv_lam


def _s15_bwd_fake_impl(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    rstd_q: torch.Tensor, rstd_k: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    q_fp8: torch.Tensor, k_fp8: torch.Tensor, v_fp8: torch.Tensor,
    o: torch.Tensor, do: torch.Tensor, dk_ext: torch.Tensor, dv_ext: torch.Tensor,
    stats: torch.Tensor, qkv_scales: torch.Tensor, amax_ring: torch.Tensor,
    n_prefix: int, use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    has_dk_ext: bool, has_dv_ext: bool,
):
    _validate_s15_bwd_inputs(
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
        rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
        q_fp8, k_fp8, v_fp8, o, do, dk_ext, dv_ext, stats, qkv_scales, amax_ring,
        n_prefix, use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam, has_dk_ext, has_dv_ext,
    )
    B, L_q, H, D = q_in.shape
    L_kv = k_in.shape[1]
    dev = q_in.device
    out_dt = o.dtype if o.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    dq_in = torch.empty((B, L_q, H, D), device=dev, dtype=out_dt)
    dk_in = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt)
    dv_in = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt)
    dv0 = torch.empty(v0.shape, device=dev, dtype=out_dt) if has_v0 else torch.empty((0,), device=dev, dtype=out_dt)
    dqw = torch.empty((D,), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    dkw = torch.empty((D,), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    dv_lam = torch.empty((H,), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32)
    return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam


@torch.library.custom_op("gb300_lab::s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1", mutates_args=("amax_ring",))
def _s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    dk_ext: torch.Tensor,
    dv_ext: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    amax_ring: torch.Tensor,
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
    return _s15_run_bwd_impl(
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
        rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
        q_fp8, k_fp8, v_fp8, o, do, dk_ext, dv_ext, stats, qkv_scales, amax_ring,
        sm_scale, ds_scale_coef, hr_do, n_prefix,
        use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
        has_dk_ext, has_dv_ext, use_delayed_do, seed_do_ring, update_next_do,
    )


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
    return _s15_bwd_fake_impl(
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
        rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
        q_fp8, k_fp8, v_fp8, o, do, dk_ext, dv_ext, stats, qkv_scales, amax_ring,
        n_prefix, use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam, has_dk_ext, has_dv_ext,
    )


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
    with torch.amp.autocast("cuda", enabled=False):
        return _s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1(
            q_in, k_in, v_in, v0,
            q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k,
            cos_q, sin_q, cos_k, sin_k,
            q_fp8, k_fp8, v_fp8,
            o, do, dk_ext, dv_ext,
            stats, qkv_scales, amax_ring,
            sm_scale, ds_scale_coef, hr_do, n_prefix,
            use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
            has_dk_ext, has_dv_ext, use_delayed_do, seed_do_ring, update_next_do,
        )


_GB300_LAB_S15_AUTOCAST_LIB.impl("s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1", _s15_bwd_autocast_cuda, "AutocastCUDA")


# =============================================================================
# 2b. Effect-Ordered Compile & Checkpoint-FIFO V2 Ops (#1615-B2-1 / B2-2 / B2-3)
# =============================================================================

_CODE_NR_IMPL = _ckpt_mod._checkpoint_impl.__code__
_CODE_RE_FWD = _ckpt_mod.CheckpointFunction.forward.__code__
_CODE_RE_BWD = _ckpt_mod.CheckpointFunction.backward.__code__
_CKPT_FRAME_CLS = getattr(_ckpt_mod, "_CheckpointFrame", ())
_SAC_CACHING_CLS = getattr(_ckpt_mod, "_CachingTorchDispatchMode", ())
_SAC_CACHED_CLS = getattr(_ckpt_mod, "_CachedTorchDispatchMode", ())
_SAC_STORAGE_KEY_FN = getattr(_ckpt_mod, "_sac_storage_key", None)
_SAC_IGNORED_OPS = getattr(_ckpt_mod, "SAC_IGNORED_OPS", ())
_SAC_CONSUMED = getattr(_ckpt_mod, "_CONSUMED", object())
_SAC_RECOMPUTE = getattr(_ckpt_mod, "_RECOMPUTE", object())

_S15InnerSacRefs = tuple[tuple[Any, Any, int], ...]
_S15CkptEntry = tuple[tuple[Any, int] | None, int, torch.Tensor, torch.Tensor, int, int, _S15InnerSacRefs]
_S15_CKPT_QUEUES: dict[int, list[_S15CkptEntry]] = {}
_S15_CKPT_TOKENS: dict[int, Any] = {}
_S15_CKPT_SAC_RECOMP: dict[int, weakref.ReferenceType[Any]] = {}
_S15_CKPT_IS_SAC: set[int] = set()
_S15_CKPT_NR_PASS: dict[int, list[int]] = {}
_S15_CKPT_NR_SAC_LAG: dict[int, dict[Any, int]] = {}
_S15_CKPT_NR_PRE_CONSUMED: dict[int, set[tuple[int, Any, int]]] = {}
_S15_CKPT_RE_PASS: dict[int, list[int]] = {}
_S15_CKPT_RE_PRE_CONSUMED_CUR: dict[int, set[tuple[int, Any, int]]] = {}
_S15_CKPT_RE_CURSORS: collections.OrderedDict[tuple[int, int], int] = collections.OrderedDict()
_S15_CKPT_RE_PRE_CONSUMED: collections.OrderedDict[tuple[int, int], set[tuple[int, Any, int]]] = collections.OrderedDict()
_S15_CKPT_RE_CTX_REFS: dict[int, weakref.ReferenceType[Any]] = {}
_S15_SEQ_GEN = itertools.count(1)
_S15_EXEC_FWD_SEEN: collections.OrderedDict[int, None] = collections.OrderedDict()
_S15_PLAN_STORAGE_MAP: weakref.WeakKeyDictionary[Any, list[Any]] = weakref.WeakKeyDictionary()
_S15_PLAN_STORAGE_VER: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()

_S15_PLAN_INPLACE_SPECIAL: frozenset[str] = frozenset({
    "__iadd__",
    "__isub__",
    "__imul__",
    "__idiv__",
    "__itruediv__",
    "__ifloordiv__",
    "__imod__",
    "__ipow__",
    "__ilshift__",
    "__irshift__",
    "__iand__",
    "__ixor__",
    "__ior__",
    "__imatmul__",
    "__setitem__",
    "__set__",
    "set_",
    "_coalesced_",
    "_philox_normal_",
    "_philox_randint_",
    "_philox_uniform_",
})

_S15_PLAN_FACTORY_OPS: frozenset[str] = frozenset({
    "empty_like",
    "zeros_like",
    "ones_like",
    "full_like",
    "rand_like",
    "randn_like",
    "randint_like",
    "new_empty",
    "new_zeros",
    "new_ones",
    "new_full",
    "new_tensor",
    "empty_strided",
})

_S15_PLAN_UNARY_PRED_OPS: frozenset[str] = frozenset({
    "isnan",
    "isinf",
    "isfinite",
    "isposinf",
    "isneginf",
    "isreal",
})

_S15_PLAN_COMPARE_OPS: frozenset[str] = frozenset({
    "equal",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "isclose",
    "allclose",
    "__eq__",
    "__ne__",
    "__lt__",
    "__le__",
    "__gt__",
    "__ge__",
})

_S15_PLAN_IDENTITY_OPS: frozenset[str] = frozenset({
    "clone",
    "detach",
    "_to_copy",
    "to",
    "cpu",
    "cuda",
    "pin_memory",
    "contiguous",
    "alias",
    "view",
    "view_as",
    "reshape",
    "expand",
    "narrow",
    "slice",
    "cat",
    "add",
    "radd",
    "sub",
})

_S15_PLAN_VIEW_OPS: frozenset[str] = frozenset({
    "alias",
    "view",
    "_unsafe_view",
    "view_as",
    "reshape",
    "reshape_as",
    "expand",
    "expand_as",
    "narrow",
    "slice",
    "select",
    "squeeze",
    "unsqueeze",
    "transpose",
    "permute",
    "movedim",
    "moveaxis",
    "swapaxes",
    "swapdims",
    "t",
    "flatten",
    "ravel",
    "unflatten",
    "as_strided",
    "diagonal",
    "split",
    "unsafe_split",
    "split_with_sizes",
    "chunk",
    "unbind",
    "_neg_view",
    "conj",
    "__getitem__",
})

_S15_PLAN_INTROSPECT_OPS: frozenset[str] = frozenset({
    "size",
    "stride",
    "numel",
    "dim",
    "ndimension",
    "storage_offset",
    "is_contiguous",
    "is_pinned",
    "is_quantized",
    "is_meta",
    "is_cuda",
    "is_cpu",
    "is_sparse",
    "is_sparse_csr",
    "is_mkldnn",
    "is_nested",
    "is_conj",
    "is_neg",
    "data_ptr",
    "untyped_storage",
    "storage",
    "element_size",
    "get_device",
    "is_floating_point",
    "is_complex",
    "is_signed",
    "is_inference",
    "has_names",
    "__hash__",
    "__len__",
    "__repr__",
    "__str__",
})


def _s15_owns_full_plan_storage(t: torch.Tensor) -> bool:
    if _s15_is_fake_or_meta(t) or t.dtype != torch.int64 or tuple(t.shape) != (7,):
        return False
    if int(t.storage_offset()) != 0 or tuple(t.stride()) != (1,) or t.is_neg() or t.is_conj():
        return False
    return int(t.untyped_storage().nbytes()) == 7 * 8


def _s15_has_plan_storage(t: torch.Tensor) -> bool:
    if _s15_is_fake_or_meta(t):
        return False
    return int(t.untyped_storage().nbytes()) == 7 * 8


def _s15_downgrade_plan_tensor_inplace(t: torch.Tensor, *, materialize_vals: bool) -> None:
    """Strip `_S15PlanMetaTensor` wrapper & storage-map entry in-place (`#1867-1`, `#1881-1a,b`, `#1886-2`)."""
    with torch._C.DisableTorchFunctionSubclass():
        if isinstance(t, _S15PlanMetaTensor):
            rec = _s15_get_plan_rec(t)
            if not _s15_is_fake_or_meta(t):
                st = t.untyped_storage()
                if materialize_vals and isinstance(rec, list) and int(st.nbytes()) == 7 * 8:
                    base_i64 = torch.empty((0,), dtype=torch.int64, device=t.device).set_(st, 0, (7,), (1,))
                    vals = [int(x) for x in base_i64.tolist()]
                    if vals[0] == 0 and vals[1] == 0:
                        base_i64[0] = int(rec[0])
                        base_i64[1] = int(rec[1])
                _S15_PLAN_STORAGE_MAP.pop(st, None)
                _S15_PLAN_STORAGE_VER.pop(st, None)
            for attr_del in ("_s15_plan_rec", "_s15_ver_snap"):
                if hasattr(t, attr_del):
                    delattr(t, attr_del)
            t.__class__ = torch.Tensor


def _s15_evict_plain_plan_storage_inplace(t: torch.Tensor) -> None:
    """Materialize & evict `_S15_PLAN_STORAGE_MAP` when a plain `torch.Tensor` aliasing `pm`'s storage is mutated (`#1910-2c`)."""
    with torch._C.DisableTorchFunctionSubclass():
        if not _s15_is_fake_or_meta(t):
            st = t.untyped_storage()
            rec = _S15_PLAN_STORAGE_MAP.pop(st, None)
            _S15_PLAN_STORAGE_VER.pop(st, None)
            if isinstance(rec, list) and int(st.nbytes()) == 7 * 8:
                base_i64 = torch.empty((0,), dtype=torch.int64, device=t.device).set_(st, 0, (7,), (1,))
                vals = [int(x) for x in base_i64.tolist()]
                if vals[0] == 0 and vals[1] == 0:
                    base_i64[0] = int(rec[0])
                    base_i64[1] = int(rec[1])


def _s15_downgrade_out_kwarg_inplace(out_obj: Any) -> None:
    if isinstance(out_obj, _S15PlanMetaTensor):
        _s15_downgrade_plan_tensor_inplace(out_obj, materialize_vals=True)
    elif isinstance(out_obj, torch.Tensor):
        _s15_evict_plain_plan_storage_inplace(out_obj)
    elif isinstance(out_obj, (tuple, list)):
        for item in out_obj:
            _s15_downgrade_out_kwarg_inplace(item)


def _s15_find_plan_tensor(obj: Any) -> "_S15PlanMetaTensor | None":
    if isinstance(obj, _S15PlanMetaTensor):
        if _s15_get_plan_rec(obj) is not None:
            return obj
        _s15_downgrade_plan_tensor_inplace(obj, materialize_vals=False)
        return None
    if isinstance(obj, (tuple, list)):
        for item in obj:
            found = _s15_find_plan_tensor(item)
            if found is not None:
                return found
    elif isinstance(obj, dict):
        for item in obj.values():
            found = _s15_find_plan_tensor(item)
            if found is not None:
                return found
    return None


def _s15_count_plan_tensors(obj: Any) -> tuple[int, int]:
    """Return `(total_plan_tensors, full_non_neg_plan_tensors)` (`#1910-2b`, `#1930-1`)."""
    if isinstance(obj, _S15PlanMetaTensor):
        if _s15_get_plan_rec(obj) is not None:
            return (1, 1 if _s15_owns_full_plan_storage(obj) else 0)
        _s15_downgrade_plan_tensor_inplace(obj, materialize_vals=False)
        return (0, 0)
    if isinstance(obj, (tuple, list)):
        tot, full = 0, 0
        for x in obj:
            t_i, f_i = _s15_count_plan_tensors(x)
            tot += t_i
            full += f_i
        return (tot, full)
    if isinstance(obj, dict):
        tot, full = 0, 0
        for x in obj.values():
            t_i, f_i = _s15_count_plan_tensors(x)
            tot += t_i
            full += f_i
        return (tot, full)
    return (0, 0)


def _s15_subst_materialized_plan(obj: Any) -> Any:
    if isinstance(obj, _S15PlanMetaTensor):
        return obj._materialized_plain_tensor()
    if isinstance(obj, tuple):
        return tuple(_s15_subst_materialized_plan(x) for x in obj)
    if isinstance(obj, list):
        return [_s15_subst_materialized_plan(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _s15_subst_materialized_plan(v) for k, v in obj.items()}
    return obj


class _S15PlanMetaTensor(torch.Tensor):
    """Tiny `int64` `plan_meta` subclass propagating shared `[rid, seq_id, seen_exec]` across arbitrary
    `saved_tensors_hooks` (`clone`, `aten.*` overloads, shared-slab `copy_`, byte/shape/dtype views, NumPy `__array__`,
    `tolist`/pickle) (`#1798-2a`, `#1838-1`, `#1850-3`, `#1852-2`, `#1881-1`) while keeping raw `[0, 0]` for `opcheck` parity."""

    @staticmethod
    def _wrap(t: torch.Tensor, rec: list[Any]) -> torch.Tensor:
        if _s15_is_fake_or_meta(t):
            return t
        with torch._C.DisableTorchFunctionSubclass():
            out = t if isinstance(t, _S15PlanMetaTensor) else torch.Tensor._make_subclass(_S15PlanMetaTensor, t, False)
            if _s15_has_plan_storage(out):
                st = out.untyped_storage()
                if len(rec) < 4:
                    base_i64 = torch.empty((0,), dtype=torch.int64, device=out.device).set_(st, 0, (7,), (1,))
                    rec = [int(rec[0]), int(rec[1]), bool(rec[2]), tuple(int(x) for x in base_i64[2:].tolist())]
                _S15_PLAN_STORAGE_MAP[st] = rec
                cur_st_v = _S15_PLAN_STORAGE_VER.get(st)
                if cur_st_v is None:
                    cur_st_v = int(out._version)
                    _S15_PLAN_STORAGE_VER[st] = cur_st_v
                out._s15_ver_snap = (int(out._version), cur_st_v)  # type: ignore[attr-defined]
            out._s15_plan_rec = rec  # type: ignore[attr-defined]
        return out

    def _materialized_plain_tensor(self) -> torch.Tensor:
        rec = _s15_get_plan_rec(self)
        with torch._C.DisableTorchFunctionSubclass():
            if _s15_is_fake_or_meta(self):
                return self.as_subclass(torch.Tensor)
            with torch.utils._python_dispatch._disable_current_modes():
                if isinstance(rec, list) and _s15_owns_full_plan_storage(self):
                    vals = [int(x) for x in self.tolist()]
                    if vals[0] == 0 and vals[1] == 0:
                        vals[0] = int(rec[0])
                        vals[1] = int(rec[1])
                    return torch.tensor(vals, dtype=torch.int64, device=self.device)
                if isinstance(rec, list) and _s15_has_plan_storage(self):
                    st = self.untyped_storage()
                    base_i64 = torch.empty((0,), dtype=torch.int64, device=self.device).set_(st, 0, (7,), (1,))
                    vals = [int(x) for x in base_i64.tolist()]
                    if vals[0] == 0 and vals[1] == 0:
                        vals[0] = int(rec[0])
                        vals[1] = int(rec[1])
                    mat_base = torch.tensor(vals, dtype=torch.int64, device=self.device)
                    mat_v = torch.empty((0,), dtype=self.dtype, device=self.device).set_(
                        mat_base.untyped_storage(), int(self.storage_offset()), tuple(self.shape), tuple(self.stride())
                    )
                    if self.is_conj():
                        mat_v = mat_v.conj()
                    if self.is_neg():
                        mat_v = mat_v._neg_view()
                    if mat_v.is_conj() or mat_v.is_neg():
                        mat_v = mat_v.resolve_conj().resolve_neg()
                    return mat_v
                plain = self.as_subclass(torch.Tensor)
                if plain.is_conj() or plain.is_neg():
                    return plain.resolve_conj().resolve_neg().clone()
                return plain.clone()

    def __int__(self) -> int:
        return int(self._materialized_plain_tensor().item())

    def __index__(self) -> int:
        return int(self._materialized_plain_tensor().item())

    def __float__(self) -> float:
        return float(self._materialized_plain_tensor().item())

    def __bool__(self) -> bool:
        return bool(self._materialized_plain_tensor().item())

    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        arr = self._materialized_plain_tensor().detach().cpu().numpy()
        if dtype is not None:
            return arr.astype(dtype, copy=bool(copy) if copy is not None else False)
        if copy:
            return arr.copy()
        return arr

    def __deepcopy__(self, memo: Any) -> torch.Tensor:
        if id(self) in memo:
            return memo[id(self)]
        rec = _s15_get_plan_rec(self)
        with torch._C.DisableTorchFunctionSubclass():
            if isinstance(rec, list) and _s15_owns_full_plan_storage(self):
                cloned = self.clone()
                out = _S15PlanMetaTensor._wrap(cloned, rec)
                memo[id(self)] = out
                return out
        out_mat = self._materialized_plain_tensor()
        memo[id(self)] = out_mat
        return out_mat

    def __reduce_ex__(self, proto: Any) -> Any:
        if not _s15_owns_full_plan_storage(self):
            return self._materialized_plain_tensor().__reduce_ex__(proto)
        rec = _s15_get_plan_rec(self)
        with torch._C.DisableTorchFunctionSubclass():
            vals = [int(x) for x in self.tolist()]
            dev_str = str(self.device)
        if isinstance(rec, list) and len(vals) == 7 and vals[0] == 0 and vals[1] == 0:
            vals[0] = int(rec[0])
            vals[1] = int(rec[1])
        return (_s15_rebuild_plan_meta_tensor, (vals, dev_str))

    @classmethod
    def __torch_function__(cls, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        if kwargs is None:
            kwargs = {}
        fname_base = getattr(func, "__name__", "").split(".", 1)[0]

        with torch._C.DisableTorchFunctionSubclass():
            # Fast-path C++ property descriptors (`is_meta`, `is_quantized`, `dtype`, `shape`, `device`, `_version`, ...):
            is_prop_view = False
            if fname_base == "__get__":
                prop_nm = getattr(getattr(func, "__self__", None), "__name__", "")
                if prop_nm not in ("T", "H", "mT", "mH", "real", "imag", "data"):
                    return func(*args, **kwargs)
                is_prop_view = True
            pm_src = _s15_find_plan_tensor(args)
            if pm_src is None and kwargs:
                pm_src = _s15_find_plan_tensor(kwargs)
            rec = _s15_get_plan_rec(pm_src) if pm_src is not None else None
            if not isinstance(rec, list) or pm_src is None or _s15_is_fake_or_meta(pm_src):
                return func(*args, **kwargs)

            # 0. Internal `gb300_lab::s15_*` ops unpack `plan_meta` natively — run ONCE with `_S15PlanMetaTensor` intact:
            op_qname = getattr(func, "_qualname", "") or getattr(getattr(func, "_schema", None), "name", "")
            if str(op_qname).startswith("gb300_lab::") or fname_base.startswith(("s15_", "_s15_")):
                return func(*args, **kwargs)

            # 1. Factory / allocation ops (`zeros_like`, `empty_like`, `new_zeros`, ...) NEVER inherit `rec` (`#1850-3a`)!
            if fname_base in _S15_PLAN_FACTORY_OPS:
                return func(*args, **kwargs)

            # 2. Pure introspection / unary predicates, & `opcheck` binary comparisons across two `plan_meta`s (`#1910-2b`):
            if (
                (fname_base in _S15_PLAN_INTROSPECT_OPS or fname_base in _S15_PLAN_UNARY_PRED_OPS)
                and kwargs.get("out") is None
            ):
                return func(*args, **kwargs)
            if (
                (fname_base in _S15_PLAN_COMPARE_OPS or fname_base in ("sub", "rsub"))
                and kwargs.get("out") is None
            ):
                tot_a, full_a = _s15_count_plan_tensors(args)
                tot_k, full_k = _s15_count_plan_tensors(kwargs) if kwargs else (0, 0)
                if (full_a + full_k) >= 2 and (tot_a + tot_k) == (full_a + full_k):
                    return func(*args, **kwargs)

            # 3. `dst.copy_(src)` (`#1852-2a`, `#1867-1a`, `#1881-1b`, `#1910-2c`): resolve `src` from `args[1:]` / `kwargs`!
            if fname_base == "copy_" and len(args) >= 1 and isinstance(args[0], torch.Tensor):
                dst = args[0]
                src_pm = _s15_find_plan_tensor(args[1:])
                if src_pm is None and kwargs:
                    src_pm = _s15_find_plan_tensor(kwargs)
                src_rec = _s15_get_plan_rec(src_pm) if src_pm is not None else None
                if isinstance(dst, _S15PlanMetaTensor):
                    if isinstance(src_rec, list) and _s15_owns_full_plan_storage(dst) and _s15_owns_full_plan_storage(src_pm):  # type: ignore[arg-type]
                        ret_cp = func(*args, **kwargs)
                        dst_st = dst.untyped_storage()
                        new_st_v = _S15_PLAN_STORAGE_VER.get(dst_st, 0) + 1
                        _S15_PLAN_STORAGE_VER[dst_st] = new_st_v
                        dst._s15_plan_rec = src_rec  # type: ignore[attr-defined]
                        dst._s15_ver_snap = (int(dst._version), new_st_v)  # type: ignore[attr-defined]
                        _S15_PLAN_STORAGE_MAP[dst_st] = src_rec
                        return ret_cp
                    _s15_downgrade_plan_tensor_inplace(dst, materialize_vals=True)
                    mat_args = (dst, *(_s15_subst_materialized_plan(x) for x in args[1:]))
                    mat_kwargs = _s15_subst_materialized_plan(kwargs) if kwargs else {}
                    return func(*mat_args, **mat_kwargs)
                _s15_evict_plain_plan_storage_inplace(dst)
                mat_args = (dst, *(_s15_subst_materialized_plan(x) for x in args[1:]))
                mat_kwargs = _s15_subst_materialized_plan(kwargs) if kwargs else {}
                return func(*mat_args, **mat_kwargs)

            # 4. In-place ops & `out=` keyword mutation (`#1867-1b`, `#1881-1a`, `#1910-2c`, `#1929-1a`):
            if fname_base in ("record_stream", "requires_grad_", "pin_memory_", "detach_"):
                return func(*args, **kwargs)
            if kwargs.get("out") is not None:
                out_kw = kwargs["out"]
                mat_args_out = _s15_subst_materialized_plan(args)
                mat_kwargs_out = {k: _s15_subst_materialized_plan(v) for k, v in kwargs.items() if k != "out"}
                _s15_downgrade_out_kwarg_inplace(out_kw)
                mat_kwargs_out["out"] = out_kw
                return func(*mat_args_out, **mat_kwargs_out)
            is_public_inplace = (
                not fname_base.startswith("_")
                and not fname_base.endswith("__")
                and fname_base.endswith("_")
            ) or (fname_base in _S15_PLAN_INPLACE_SPECIAL)
            if is_public_inplace:
                if len(args) >= 1 and isinstance(args[0], _S15PlanMetaTensor):
                    _s15_downgrade_plan_tensor_inplace(args[0], materialize_vals=True)
                elif len(args) >= 1 and isinstance(args[0], torch.Tensor):
                    _s15_evict_plain_plan_storage_inplace(args[0])
                mat_args_ip = (args[0], *(_s15_subst_materialized_plan(x) for x in args[1:])) if args else ()
                mat_kwargs_ip = _s15_subst_materialized_plan(kwargs) if kwargs else {}
                return func(*mat_args_ip, **mat_kwargs_ip)

            # 5. Pure identity-candidate `aten` ops (`clone`, `detach`, `_to_copy`, `cat([pm])`, `pm + 0`, ...) stay
            # wrapped as `_S15PlanMetaTensor` (`[0, 0]` raw for `opcheck`) when `(7,)` `int64` `[0, 0, ...]` is preserved;
            # non-`(7,) int64` storage-aliasing views (`pm.view(uint8)`, `pm.view(1, 7)`, `pm[2:]`, `pm.data`, `pm.T`, `#1886-2`, `#1910-2a`)
            # wrap aliasing views so `.copy_(...)`/`.zero_()` mutate `pm_src` with `0` read-only `_version` bumps!
            if fname_base in _S15_PLAN_IDENTITY_OPS or fname_base in _S15_PLAN_VIEW_OPS or is_prop_view:
                src_raw = (
                    [int(x) for x in pm_src.tolist()]
                    if _s15_owns_full_plan_storage(pm_src)
                    else None
                )
                ret = func(*args, **kwargs)
                if (
                    src_raw is not None
                    and isinstance(ret, torch.Tensor)
                    and not _s15_is_fake_or_meta(ret)
                    and ret.dtype == torch.int64
                    and tuple(ret.shape) == (7,)
                    and not ret.is_neg()
                    and not ret.is_conj()
                ):
                    ret_vals = [int(x) for x in ret.tolist()]
                    if ret_vals[:2] == [0, 0] and ret_vals[2:] == src_raw[2:]:
                        return _S15PlanMetaTensor._wrap(ret, rec)
                if _s15_has_plan_storage(pm_src):
                    src_cdata = pm_src.untyped_storage()._cdata
                    if isinstance(ret, torch.Tensor) and not _s15_is_fake_or_meta(ret) and ret.untyped_storage()._cdata == src_cdata:
                        return _S15PlanMetaTensor._wrap(ret, rec)
                    if isinstance(ret, (tuple, list)) and any(
                        isinstance(el, torch.Tensor)
                        and not _s15_is_fake_or_meta(el)
                        and el.untyped_storage()._cdata == src_cdata
                        for el in ret
                    ):
                        wrapped_seq = [
                            _S15PlanMetaTensor._wrap(el, rec)
                            if (isinstance(el, torch.Tensor) and not _s15_is_fake_or_meta(el) and el.untyped_storage()._cdata == src_cdata)
                            else el
                            for el in ret
                        ]
                        return tuple(wrapped_seq) if isinstance(ret, tuple) else wrapped_seq

            mat_args = _s15_subst_materialized_plan(args)
            mat_kwargs = _s15_subst_materialized_plan(kwargs) if kwargs else {}
            return func(*mat_args, **mat_kwargs)


def _s15_rebuild_plan_meta_tensor(vals: list[int], dev_str: str) -> torch.Tensor:
    return torch.tensor(vals, dtype=torch.int64, device=dev_str)


def _s15_get_plan_rec(plan_meta: torch.Tensor) -> list[Any] | None:
    with torch._C.DisableTorchFunctionSubclass():
        if _s15_is_fake_or_meta(plan_meta):
            rec_f = getattr(plan_meta, "_s15_plan_rec", None)
            return rec_f if isinstance(rec_f, list) else None
        if not _s15_has_plan_storage(plan_meta):
            return None
        st = plan_meta.untyped_storage()
        st_rec = _S15_PLAN_STORAGE_MAP.get(st)
        if not isinstance(st_rec, list):
            return None
        ver_snap = getattr(plan_meta, "_s15_ver_snap", None)
        if isinstance(ver_snap, tuple) and len(ver_snap) == 2:
            snap_v, snap_st_v = int(ver_snap[0]), int(ver_snap[1])
            cur_st_v = int(_S15_PLAN_STORAGE_VER.get(st, snap_st_v))
            if int(plan_meta._version) > snap_v + max(0, cur_st_v - snap_st_v):
                _S15_PLAN_STORAGE_MAP.pop(st, None)
                _S15_PLAN_STORAGE_VER.pop(st, None)
                return None
        with torch.utils._python_dispatch._disable_current_modes():
            base_i64 = torch.empty((0,), dtype=torch.int64, device=plan_meta.device).set_(st, 0, (7,), (1,))
            b_vals = [int(x) for x in base_i64.tolist()]
        if b_vals[0] != 0 or b_vals[1] != 0 or (len(st_rec) >= 4 and tuple(b_vals[2:]) != st_rec[3]):
            _S15_PLAN_STORAGE_MAP.pop(st, None)
            _S15_PLAN_STORAGE_VER.pop(st, None)
            return None
        return st_rec


def _s15_make_plan_meta(
    rid: int,
    seq_id: int,
    use_del_fast: int,
    seed_qkv: int,
    upd_next: int,
    delayed: int,
    do_seeded_fwd: int,
) -> torch.Tensor:
    tail_t = (int(use_del_fast), int(seed_qkv), int(upd_next), int(delayed), int(do_seeded_fwd))
    plan_meta = torch.tensor([0, 0, *tail_t], dtype=torch.int64, device="cpu")
    if _s15_is_fake_or_meta(plan_meta):
        return plan_meta
    rec: list[Any] = [int(rid), int(seq_id), False, tail_t]
    return _S15PlanMetaTensor._wrap(plan_meta, rec)


def _s15_unpack_plan_meta(plan_meta: torch.Tensor) -> tuple[int, int, int, int, int, int, int]:
    with torch._C.DisableTorchFunctionSubclass():
        is_neg_pm = bool(plan_meta.is_neg())
        rid_t, seq_t, use_del_i, seed_qkv_i, upd_next_i, delayed_i, do_seeded_i = (int(x) for x in plan_meta.tolist())
    if rid_t == 0 and seq_t == 0:
        rec = _s15_get_plan_rec(plan_meta)
        if rec is not None:
            sgn = -1 if is_neg_pm else 1
            rid_t, seq_t = sgn * int(rec[0]), sgn * int(rec[1])
    return rid_t, seq_t, use_del_i, seed_qkv_i, upd_next_i, delayed_i, do_seeded_i


def _s15_cleanup_ckpt_oid(oid: int, tok: Any = None) -> None:
    if tok is not None and _S15_CKPT_TOKENS.get(oid) is not tok:
        return
    q_rem = _S15_CKPT_QUEUES.pop(oid, None)
    if q_rem is not None:
        q_rem.clear()
    _S15_CKPT_TOKENS.pop(oid, None)
    _S15_CKPT_SAC_RECOMP.pop(oid, None)
    _S15_CKPT_IS_SAC.discard(oid)
    _S15_CKPT_NR_PASS.pop(oid, None)
    _S15_CKPT_NR_SAC_LAG.pop(oid, None)
    _S15_CKPT_NR_PRE_CONSUMED.pop(oid, None)
    _S15_CKPT_RE_PASS.pop(oid, None)
    _S15_CKPT_RE_PRE_CONSUMED_CUR.pop(oid, None)
    _S15_CKPT_RE_CTX_REFS.pop(oid, None)
    for rk in [rk for rk in _S15_CKPT_RE_CURSORS if rk[0] == oid]:
        _S15_CKPT_RE_CURSORS.pop(rk, None)
        _S15_CKPT_RE_PRE_CONSUMED.pop(rk, None)


def _s15_sweep_freed_re_ckpts(skip_oid: int = 0) -> None:
    if not _S15_CKPT_RE_CTX_REFS:
        return
    for oid, cref in list(_S15_CKPT_RE_CTX_REFS.items()):
        if oid == skip_oid:
            continue
        ctx = cref()
        if ctx is None:
            _s15_cleanup_ckpt_oid(oid)
            continue
        try:
            _ = ctx._raw_saved_tensors
        except RuntimeError:
            _s15_cleanup_ckpt_oid(oid)


def _s15_get_ckpt_queue(
    frame_obj: Any,
) -> list[_S15CkptEntry]:
    _s15_sweep_freed_re_ckpts(skip_oid=id(frame_obj))
    oid = id(frame_obj)
    q = _S15_CKPT_QUEUES.get(oid)
    if q is None:
        q = []
        _S15_CKPT_QUEUES[oid] = q
        tok = object()

        def _cleanup(k: int = oid, t: Any = tok) -> None:
            _s15_cleanup_ckpt_oid(k, t)

        _S15_CKPT_TOKENS[oid] = tok
        try:
            weakref.finalize(frame_obj, _cleanup)
        except TypeError:
            pass
    return q


def _s15_snapshot_pre_consumed_sac_refs(oid: int) -> set[tuple[int, Any, int]]:
    """Snapshot inner SAC refs already `_SAC_CONSUMED` before `oid` starts Pass 2 (`#1917-1`, `#1930-2`)."""
    pre: set[tuple[int, Any, int]] = set()
    q = _S15_CKPT_QUEUES.get(oid)
    if q:
        for ent in q:
            for st, s_key, s_idx in ent[6]:
                if isinstance(st, dict):
                    fs = st.get(s_key)
                    if isinstance(fs, dict) and fs.get(s_idx) is _SAC_CONSUMED:
                        pre.add((id(st), s_key, s_idx))
    return pre


def _s15_wrap_re_run_function(ctx: Any) -> None:
    """Snapshot pre-consumed SAC refs right before `CheckpointFunction.backward` invokes `ctx.run_function` (`#1930-2`)."""
    if getattr(ctx, "_s15_wrapped_run_fn", False) or not hasattr(ctx, "run_function"):
        return
    oid = id(ctx)
    orig_run_fn = ctx.run_function

    def _s15_re_run_wrapper(*args: Any, **kwargs: Any) -> Any:
        _S15_CKPT_RE_PASS[oid] = [0]
        _S15_CKPT_RE_PRE_CONSUMED_CUR[oid] = _s15_snapshot_pre_consumed_sac_refs(oid)
        try:
            return orig_run_fn(*args, **kwargs)
        finally:
            _S15_CKPT_RE_PASS.pop(oid, None)
            _S15_CKPT_RE_PRE_CONSUMED_CUR.pop(oid, None)

    ctx.run_function = _s15_re_run_wrapper
    ctx._s15_wrapped_run_fn = True


def _s15_wrap_nr_recompute_fn(nf: Any) -> None:
    """Per-pass replay cursor + cycle-free weakref cleanup for `retain_graph=False` & nested SAC (`#1801-2`, `#1850-1b`)."""
    if getattr(nf, "_s15_wrapped_recomp_fn", False) or not hasattr(nf, "recompute_fn"):
        return
    oid = id(nf)
    orig_recomp = nf.recompute_fn
    nf_wref = weakref.ref(nf)

    def _s15_recomp_wrapper(*args: Any, **kwargs: Any) -> Any:
        tok = _S15_CKPT_TOKENS.get(oid)
        cur_box = [0]
        _S15_CKPT_NR_PASS[oid] = cur_box
        _S15_CKPT_NR_SAC_LAG[oid] = {}
        _S15_CKPT_NR_PRE_CONSUMED[oid] = _s15_snapshot_pre_consumed_sac_refs(oid)
        try:
            return orig_recomp(*args, **kwargs)
        finally:
            _S15_CKPT_NR_PASS.pop(oid, None)
            _S15_CKPT_NR_SAC_LAG.pop(oid, None)
            _S15_CKPT_NR_PRE_CONSUMED.pop(oid, None)
            c_rec_ref = _S15_CKPT_SAC_RECOMP.get(oid)
            c_rec_live = c_rec_ref() if c_rec_ref is not None else None
            st_rc_live = getattr(c_rec_live, "storage", None)
            has_sac_saved = isinstance(st_rc_live, dict) and any(
                val is not _SAC_RECOMPUTE
                for v_d in st_rc_live.values()
                for val in (v_d.values() if isinstance(v_d, dict) else ())
            )
            if has_sac_saved:
                _s15_cleanup_ckpt_oid(oid, tok)
            else:
                nf_cur = nf_wref()
                w_holders = getattr(nf_cur, "weak_holders", None) if nf_cur is not None else None
                alive_holders = (
                    [ch for wh in w_holders if callable(wh) and (ch := wh()) is not None]
                    if isinstance(w_holders, list)
                    else []
                )
                if not alive_holders:
                    _s15_cleanup_ckpt_oid(oid, tok)
                elif nf_cur is not None and not getattr(nf_cur, "_s15_holder_fin_attached", False):
                    nf_cur._s15_holder_fin_attached = True

                    def _maybe_cleanup_nr(_oid: int = oid, _tok: Any = tok, _nf_ref: Any = nf_wref) -> None:
                        nf_live = _nf_ref()
                        if nf_live is not None:
                            whs = getattr(nf_live, "weak_holders", ())
                            for wh_chk in whs:
                                if callable(wh_chk) and wh_chk() is not None:
                                    return
                        _s15_cleanup_ckpt_oid(_oid, _tok)
                        if nf_live is not None:
                            for p_ref in getattr(nf_live, "_s15_parent_nr_refs", ()):
                                p_nf = p_ref() if callable(p_ref) else None
                                if p_nf is None or id(p_nf) not in _S15_CKPT_QUEUES:
                                    continue
                                ch_refs = getattr(p_nf, "_s15_child_nr_refs", ())
                                if any(
                                    callable(cr) and (c_nf := cr()) is not None and id(c_nf) in _S15_CKPT_QUEUES
                                    for cr in ch_refs
                                ):
                                    continue
                                pinned_by_dead_children = 0
                                for cr in ch_refs:
                                    c_nf = cr() if callable(cr) else None
                                    if c_nf is not None:
                                        s_args = getattr(c_nf, "saved_args", ())
                                        pinned_by_dead_children += sum(
                                            1 for sa in s_args if type(sa).__name__ == "SavedTensor"
                                        )
                                p_whs = getattr(p_nf, "weak_holders", ())
                                p_alive = sum(1 for wh_p in p_whs if callable(wh_p) and wh_p() is not None)
                                if p_alive <= pinned_by_dead_children:
                                    _s15_cleanup_ckpt_oid(id(p_nf))

                    for ch in alive_holders:
                        weakref.finalize(ch, _maybe_cleanup_nr)

    nf.recompute_fn = _s15_recomp_wrapper
    nf._s15_wrapped_recomp_fn = True


def _s15_sac_counter_key(func: Any, args: Any) -> Any:
    if callable(_SAC_STORAGE_KEY_FN):
        try:
            k = _SAC_STORAGE_KEY_FN(func, args)
            if k is not None:
                return k
        except Exception:
            pass
    return func


def _s15_find_sac_mode_in_ctx(ctx: Any, target_cls: Any, _depth: int = 0, _seen: set[int] | None = None) -> Any:
    if ctx is None or not target_cls or isinstance(ctx, contextlib.nullcontext) or _depth > 5:
        return None
    if isinstance(ctx, target_cls):
        return ctx
    if isinstance(ctx, (torch.Tensor, nn.Module, type, types.ModuleType, str, bytes, int, float, bool)):
        return None
    if _seen is None:
        _seen = set()
    cid = id(ctx)
    if cid in _seen:
        return None
    _seen.add(cid)

    exit_cbs = getattr(ctx, "_exit_callbacks", None)
    if exit_cbs is not None:
        # Reverse `_exit_callbacks` so the innermost entered SAC mode wins when multiple SAC modes share 1 frame (`#1867-2`)!
        for item in reversed(list(exit_cbs)):
            cb = item[1] if isinstance(item, tuple) and len(item) >= 2 else item
            found = _s15_find_sac_mode_in_ctx(getattr(cb, "__self__", None), target_cls, _depth + 1, _seen)
            if found is not None:
                return found
            for a_cb in reversed(list(getattr(cb, "args", ()) or ())):
                found = _s15_find_sac_mode_in_ctx(a_cb, target_cls, _depth + 1, _seen)
                if found is not None:
                    return found

    gen = getattr(ctx, "gen", None)
    if gen is not None and getattr(gen, "gi_frame", None) is not None:
        for v_loc in reversed(list(gen.gi_frame.f_locals.values())):
            found = _s15_find_sac_mode_in_ctx(v_loc, target_cls, _depth + 1, _seen)
            if found is not None:
                return found

    for a_item in reversed(list(getattr(ctx, "args", None) or ())):
        found = _s15_find_sac_mode_in_ctx(a_item, target_cls, _depth + 1, _seen)
        if found is not None:
            return found

    kwds = getattr(ctx, "kwds", None)
    if isinstance(kwds, dict):
        for v_kw in reversed(list(kwds.values())):
            found = _s15_find_sac_mode_in_ctx(v_kw, target_cls, _depth + 1, _seen)
            if found is not None:
                return found

    fn_c = getattr(ctx, "func", None)
    for cell in reversed(list(getattr(fn_c, "__closure__", None) or ())):
        try:
            cv = cell.cell_contents
        except ValueError:
            continue
        found = _s15_find_sac_mode_in_ctx(cv, target_cls, _depth + 1, _seen)
        if found is not None:
            return found

    if isinstance(ctx, (tuple, list)):
        for v_seq in reversed(ctx):
            found = _s15_find_sac_mode_in_ctx(v_seq, target_cls, _depth + 1, _seen)
            if found is not None:
                return found
    else:
        if hasattr(ctx, "__dict__"):
            for v_d in reversed(list(ctx.__dict__.values())):
                found = _s15_find_sac_mode_in_ctx(v_d, target_cls, _depth + 1, _seen)
                if found is not None:
                    return found
        for cls_s in type(ctx).__mro__:
            slots_s = getattr(cls_s, "__slots__", ())
            if isinstance(slots_s, str):
                slots_s = (slots_s,)
            for s_nm in reversed(tuple(slots_s)):
                if s_nm not in ("__dict__", "__weakref__") and hasattr(ctx, s_nm):
                    found = _s15_find_sac_mode_in_ctx(getattr(ctx, s_nm), target_cls, _depth + 1, _seen)
                    if found is not None:
                        return found
    return None


def _s15_is_sac_entry_consumed_by_inner(
    inner_refs: _S15InnerSacRefs,
    pre_consumed: set[tuple[int, Any, int]] | None = None,
) -> bool:
    """Return True iff an inner `_CachedTorchDispatchMode` served this op during the CURRENT Pass 2 (`#1872-1c`, `#1917-1`)."""
    for st, s_key, s_idx in inner_refs:
        if isinstance(st, dict):
            if pre_consumed and (id(st), s_key, s_idx) in pre_consumed:
                continue
            fs = st.get(s_key)
            if isinstance(fs, dict) and fs.get(s_idx) is _SAC_CONSUMED:
                return True
    return False


def _s15_inspect_ckpt_stack_ex() -> tuple[
    list[tuple[str, Any, tuple[Any, int] | None, _S15InnerSacRefs]],
    dict[int, tuple[Any, int]],
]:
    """Return `(ckpt_frames_outer_to_inner, sac_recomp_pos_by_storage_id)`, attaching SAC modes directly to their
    owning `_CheckpointFrame` (`ExitStack`, `@contextmanager`, nested SAC + plain checkpoints) and tracking any
    enclosing SAC-dispatched op `(sac_key, call_idx)` + inner SAC storage refs (`#1838-2`, `#1850-1`, `#1867-2`, `#1872-1c`)."""
    out: list[tuple[str, Any, tuple[Any, int] | None, _S15InnerSacRefs]] = []
    # #1886-1: Within one C++ op dispatch chain, LIFO `TorchDispatchMode` frames walk `[OUTER, ..., INNER]`, whereas
    # separate enclosing `@custom_op` (`backend_impl`) / op chains up `f_back` walk `[CALLEE_CHAIN, ..., CALLER_CHAIN]`.
    # Group per-op chains and reverse the chain list so the flattened sequence is strictly `[OUTERMOST, ..., INNERMOST]`!
    caching_chains: list[list[tuple[int, Any, Any, int]]] = []
    cur_c_chain: list[tuple[int, Any, Any, int]] = []
    cur_c_func: Any = None
    recomp_chains: list[list[tuple[int, Any, int]]] = []
    cur_r_chain: list[tuple[int, Any, int]] = []
    cur_r_func: Any = None
    f: Any = sys._getframe(1)
    while f is not None:
        co = f.f_code
        if co.co_name == "backend_impl":
            if cur_c_chain:
                caching_chains.append(cur_c_chain)
                cur_c_chain = []
                cur_c_func = None
            if cur_r_chain:
                recomp_chains.append(cur_r_chain)
                cur_r_chain = []
                cur_r_func = None
        elif co.co_name == "__torch_dispatch__":
            m_self = f.f_locals.get("self")
            d_func = f.f_locals.get("func")
            if m_self is not None and d_func is not None and d_func not in _SAC_IGNORED_OPS:
                st_obj = getattr(m_self, "storage", None)
                fc_map = getattr(m_self, "func_counter", None)
                if st_obj is not None and isinstance(fc_map, dict):
                    sid = id(st_obj)
                    s_key = _s15_sac_counter_key(d_func, f.f_locals.get("args", ()))
                    if _SAC_CACHING_CLS and isinstance(m_self, _SAC_CACHING_CLS):
                        if cur_c_chain and d_func is not cur_c_func:
                            caching_chains.append(cur_c_chain)
                            cur_c_chain = []
                        cur_c_func = d_func
                        cur_c_chain.append((sid, st_obj, s_key, int(fc_map.get(s_key, 0))))
                    elif _SAC_CACHED_CLS and isinstance(m_self, _SAC_CACHED_CLS):
                        if cur_r_chain and d_func is not cur_r_func:
                            recomp_chains.append(cur_r_chain)
                            cur_r_chain = []
                        cur_r_func = d_func
                        loc_key = f.f_locals.get("key", s_key)
                        loc_idx = (
                            int(f.f_locals["idx"])
                            if "idx" in f.f_locals
                            else int(fc_map.get(loc_key, 1)) - 1
                        )
                        cur_r_chain.append((sid, loc_key, loc_idx))
        elif co is _CODE_NR_IMPL:
            gen = f.f_locals.get("gen")
            if gen is not None and gen.gi_frame is not None:
                gl = gen.gi_frame.f_locals
                nf = gl.get("new_frame")
                if nf is not None:
                    fwd_ctx = gl.get("forward_context")
                    recomp_ctx = gl.get("recompute_context")
                    nf._s15_is_null_fwd_ctx = isinstance(fwd_ctx, contextlib.nullcontext)
                    c_fwd = _s15_find_sac_mode_in_ctx(fwd_ctx, _SAC_CACHING_CLS)
                    c_rec = _s15_find_sac_mode_in_ctx(recomp_ctx, _SAC_CACHED_CLS)
                    if c_fwd is not None:
                        st_direct = getattr(c_fwd, "storage", None)
                        if st_direct is not None:
                            nf._s15_sac_sid = id(st_direct)
                        _S15_CKPT_IS_SAC.add(id(nf))
                    if c_rec is not None:
                        st_rc = getattr(c_rec, "storage", None)
                        if st_rc is not None:
                            nf._s15_sac_sid = id(st_rc)
                        _S15_CKPT_IS_SAC.add(id(nf))
                        _S15_CKPT_SAC_RECOMP[id(nf)] = weakref.ref(c_rec)
                    _s15_wrap_nr_recompute_fn(nf)
                    out.append(("p1", nf, None, ()))
        elif co.co_name == "unpack_hook":
            fr = f.f_locals.get("frame")
            if _CKPT_FRAME_CLS and isinstance(fr, _CKPT_FRAME_CLS):
                out.append(("p2", fr, None, ()))
        elif co is _CODE_RE_FWD:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and bool(getattr(ctx, "next_functions", ())):
                _s15_wrap_re_run_function(ctx)
                out.append(("re_p1", ctx, None, ()))
        elif co is _CODE_RE_BWD:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and ("outputs" not in f.f_locals) and ("outputs_with_grad" not in f.f_locals):
                out.append(("p2", ctx, None, ()))
        f = f.f_back
    if cur_c_chain:
        caching_chains.append(cur_c_chain)
    if cur_r_chain:
        recomp_chains.append(cur_r_chain)
    caching_sac_order: list[int] = []
    caching_sac_frames: list[tuple[int, Any, Any, int]] = []
    caching_sac_by_sid: dict[int, tuple[Any, int]] = {}
    for c_ch in reversed(caching_chains):
        for sid_c, st_c, sk_c, idx_c in c_ch:
            if sid_c not in caching_sac_by_sid:
                caching_sac_order.append(sid_c)
                caching_sac_frames.append((sid_c, st_c, sk_c, idx_c))
                caching_sac_by_sid[sid_c] = (sk_c, idx_c)
    recomp_sac_by_sid: dict[int, tuple[Any, int]] = {}
    for r_ch in reversed(recomp_chains):
        for sid_r, lk_r, li_r in r_ch:
            if sid_r not in recomp_sac_by_sid:
                recomp_sac_by_sid[sid_r] = (lk_r, li_r)
    out.reverse()
    sid_to_frame_pos = {s_id: idx_s for idx_s, (s_id, _, _, _) in enumerate(caching_sac_frames)}
    if caching_sac_by_sid:
        claimed_sids = {
            getattr(f_obj, "_s15_sac_sid", None)
            for m_k, f_obj, _, _ in out
            if m_k == "p1" and getattr(f_obj, "_s15_sac_sid", None) is not None
        }
        # `caching_sac_order` is `[OUTER, ..., INNER]`, so `.pop()` yields `INNER` first for `out[-1]` (innermost frame)!
        unclaimed = [sid for sid in caching_sac_order if sid not in claimed_sids]
        for idx_o in range(len(out) - 1, -1, -1):
            m_k, f_obj, _, _ = out[idx_o]
            if m_k != "p1":
                continue
            sid_nf = getattr(f_obj, "_s15_sac_sid", None)
            if sid_nf is None and unclaimed and not getattr(f_obj, "_s15_is_null_fwd_ctx", False):
                sid_nf = unclaimed.pop()
                f_obj._s15_sac_sid = sid_nf
        frame_sids = {
            getattr(f_obj, "_s15_sac_sid", None)
            for m_k, f_obj, _, _ in out
            if m_k == "p1" and getattr(f_obj, "_s15_sac_sid", None) is not None
        }
        last_anc_pos = -1
        for idx_o in range(len(out)):
            m_k, f_obj, _, _ = out[idx_o]
            if m_k not in ("p1", "re_p1"):
                continue
            sid_nf = getattr(f_obj, "_s15_sac_sid", None) if m_k == "p1" else None
            if sid_nf is not None and sid_nf in caching_sac_by_sid:
                _S15_CKPT_IS_SAC.add(id(f_obj))
                pos_s = sid_to_frame_pos.get(sid_nf, last_anc_pos)
                last_anc_pos = max(last_anc_pos, pos_s)
                sac_pos_val: tuple[Any, int] | None = caching_sac_by_sid[sid_nf]
            else:
                pos_s = last_anc_pos
                sac_pos_val = None
            more_inner: _S15InnerSacRefs = tuple(
                (st_r, sk, si)
                for (s_id, st_r, sk, si) in caching_sac_frames[pos_s + 1 :]
                if s_id not in frame_sids
            )
            out[idx_o] = (m_k, f_obj, sac_pos_val, more_inner)
    p1_nrs: list[Any] = []
    for m_k, f_obj, _, _ in out:
        if m_k == "p1":
            if p1_nrs:
                existing = list(getattr(f_obj, "_s15_parent_nr_refs", ()))
                seen_ids = {id(pr()) for pr in existing if callable(pr) and pr() is not None}
                for p_nf in reversed(p1_nrs):
                    if id(p_nf) not in seen_ids:
                        existing.append(weakref.ref(p_nf))
                f_obj._s15_parent_nr_refs = tuple(existing)
                imm_parent = p1_nrs[-1]
                ch_existing = list(getattr(imm_parent, "_s15_child_nr_refs", ()))
                ch_seen = {id(cr()) for cr in ch_existing if callable(cr) and cr() is not None}
                if id(f_obj) not in ch_seen:
                    ch_existing.append(weakref.ref(f_obj))
                    imm_parent._s15_child_nr_refs = tuple(ch_existing)
            p1_nrs.append(f_obj)
    return out, recomp_sac_by_sid


def _s15_inspect_ckpt_stack() -> tuple[list[tuple[str, Any, tuple[Any, int] | None]], dict[int, tuple[Any, int]]]:
    out_ex, recomp = _s15_inspect_ckpt_stack_ex()
    return [(m_k, f_obj, sac_pos) for m_k, f_obj, sac_pos, _ in out_ex], recomp


@torch.library.custom_op("gb300_lab::s15_begin_fwd_v2", mutates_args=())
def _s15_begin_fwd_v2(
    amax_ring: torch.Tensor,
    use_delayed_amax: bool,
    need_bwd: bool,
    empty_shape: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Effect-ordered step planner: handles `torch.compile(fullgraph=True)` (`0` Dynamo side effects, `0` `amax_ring`
    version bumps across `grad_accum>=2`) AND per-checkpoint FIFO branch+scale replay across outstanding & nested
    reentrant / non-reentrant / SAC / `retain_graph=True` activation checkpoints (`#1615-B2-1..3`, `#1801-2`, `#1850-1`)."""
    has_ring = amax_ring.numel() >= S15_RING_NUM_SITES * S15_RING_SLOTS
    rid = _s15_register_live_ring(amax_ring) if has_ring else 0
    ckpt_stack, recomp_sac_by_sid = _s15_inspect_ckpt_stack_ex()
    any_p2 = any(m == "p2" for m, _, _, _ in ckpt_stack)

    if any_p2:
        p2_idx = max(i for i, (m, _, _, _) in enumerate(ckpt_stack) if m == "p2")
        p2_obj = ckpt_stack[p2_idx][1]
        p2_oid = id(p2_obj)
        _s15_sweep_freed_re_ckpts(skip_oid=p2_oid)
        q_target = _s15_CKPT_QUEUES_GET(p2_oid)
        entry: _S15CkptEntry | None = None
        if q_target:
            cur_box = _S15_CKPT_NR_PASS.get(p2_oid)
            if cur_box is not None:
                cur_i = cur_box[0]
                pre_nr = _S15_CKPT_NR_PRE_CONSUMED.get(p2_oid)
                sid_p2 = getattr(p2_obj, "_s15_sac_sid", None)
                is_sac_p2 = (p2_oid in _S15_CKPT_IS_SAC) or (sid_p2 is not None)
                if is_sac_p2:
                    cur_sac_pos = recomp_sac_by_sid.get(sid_p2) if sid_p2 is not None else None
                    lag_map = _S15_CKPT_NR_SAC_LAG.get(p2_oid)
                    lag_cur = (
                        lag_map.get(cur_sac_pos[0], 0)
                        if (cur_sac_pos is not None and lag_map is not None)
                        else 0
                    )
                    short_circuited_outer: set[tuple[int, Any, int]] = set()
                    if cur_sac_pos is not None:
                        loc_key, _ = cur_sac_pos
                        for m_prev in range(min(cur_i, len(q_target))):
                            for st_m, sk_m, si_m in q_target[m_prev][6]:
                                if sk_m == loc_key and isinstance(st_m, dict):
                                    if pre_nr and (id(st_m), sk_m, si_m) in pre_nr:
                                        continue
                                    fs_m = st_m.get(sk_m)
                                    if isinstance(fs_m, dict) and fs_m.get(si_m) is _SAC_CONSUMED:
                                        short_circuited_outer.add((id(st_m), sk_m, si_m))
                    j_match = cur_i
                    fallback_j: int | None = None
                    fallback_eff_idx = 0
                    fallback_cand_idx = 0
                    while j_match < len(q_target):
                        cand_pos = q_target[j_match][0]
                        if _s15_is_sac_entry_consumed_by_inner(q_target[j_match][6], pre_nr):
                            if cur_sac_pos is not None:
                                lk_cur = cur_sac_pos[0]
                                for st_m, sk_m, si_m in q_target[j_match][6]:
                                    if sk_m == lk_cur and isinstance(st_m, dict):
                                        if pre_nr and (id(st_m), sk_m, si_m) in pre_nr:
                                            continue
                                        fs_m = st_m.get(sk_m)
                                        if isinstance(fs_m, dict) and fs_m.get(si_m) is _SAC_CONSUMED:
                                            short_circuited_outer.add((id(st_m), sk_m, si_m))
                            j_match += 1
                            continue
                        eff_idx_now = (
                            cur_sac_pos[1] + len(short_circuited_outer) + lag_cur
                            if cur_sac_pos is not None
                            else 0
                        )
                        eff_pos = (cur_sac_pos[0], eff_idx_now) if cur_sac_pos is not None else None
                        if cand_pos == eff_pos:
                            entry = q_target[j_match]
                            cur_box[0] = j_match + 1
                            break
                        if (
                            fallback_j is None
                            and cur_sac_pos is not None
                            and cand_pos is not None
                            and cand_pos[0] == cur_sac_pos[0]
                            and cand_pos[1] > eff_idx_now
                        ):
                            fallback_j = j_match
                            fallback_eff_idx = eff_idx_now
                            fallback_cand_idx = cand_pos[1]
                        j_match += 1
                    if entry is None and fallback_j is not None:
                        if lag_map is not None and cur_sac_pos is not None:
                            lag_map[cur_sac_pos[0]] = lag_cur + (fallback_cand_idx - fallback_eff_idx)
                        entry = q_target[fallback_j]
                        cur_box[0] = fallback_j + 1
                else:
                    while cur_i < len(q_target) and _s15_is_sac_entry_consumed_by_inner(q_target[cur_i][6], pre_nr):
                        cur_i += 1
                    if cur_i < len(q_target):
                        entry = q_target[cur_i]
                        cur_box[0] = cur_i + 1
            else:
                re_box = _S15_CKPT_RE_PASS.get(p2_oid)
                if re_box is not None:
                    pre_re = _S15_CKPT_RE_PRE_CONSUMED_CUR.get(p2_oid)
                    cur_i = re_box[0]
                    while cur_i < len(q_target) and _s15_is_sac_entry_consumed_by_inner(q_target[cur_i][6], pre_re):
                        cur_i += 1
                    if cur_i < len(q_target):
                        entry = q_target[cur_i]
                        re_box[0] = cur_i + 1
                        try:
                            _S15_CKPT_RE_CTX_REFS[p2_oid] = weakref.ref(p2_obj)
                        except TypeError:
                            pass
                else:
                    gid = int(torch._C._current_graph_task_id())
                    rkey = (p2_oid, gid)
                    if rkey not in _S15_CKPT_RE_CURSORS:
                        _S15_CKPT_RE_PRE_CONSUMED[rkey] = _s15_snapshot_pre_consumed_sac_refs(p2_oid)
                        if len(_S15_CKPT_RE_PRE_CONSUMED) > 4096:
                            _S15_CKPT_RE_PRE_CONSUMED.popitem(last=False)
                    pre_re = _S15_CKPT_RE_PRE_CONSUMED.get(rkey)
                    cur_i = _S15_CKPT_RE_CURSORS.get(rkey, 0)
                    while cur_i < len(q_target) and _s15_is_sac_entry_consumed_by_inner(q_target[cur_i][6], pre_re):
                        cur_i += 1
                    if cur_i < len(q_target):
                        entry = q_target[cur_i]
                        _S15_CKPT_RE_CURSORS[rkey] = cur_i + 1
                        if len(_S15_CKPT_RE_CURSORS) > 4096:
                            _S15_CKPT_RE_CURSORS.popitem(last=False)
                        try:
                            _S15_CKPT_RE_CTX_REFS[p2_oid] = weakref.ref(p2_obj)
                        except TypeError:
                            pass
        if entry is not None:
            _, use_del_fast, saved_snap, saved_ds_snap, delayed_flag, do_seeded_fwd, _ = entry
            if p2_idx != len(ckpt_stack) - 1:
                for _, trailing_obj, tr_sac_idx, tr_inner_refs in ckpt_stack[p2_idx + 1 :]:
                    _s15_get_ckpt_queue(trailing_obj).append(
                        (tr_sac_idx, use_del_fast, saved_snap, saved_ds_snap, delayed_flag, do_seeded_fwd, tr_inner_refs)
                    )
            with torch.inference_mode(False):
                ring_snap = (
                    saved_snap.contiguous()
                    if tuple(saved_snap.shape) == tuple(amax_ring.shape)
                    else torch.zeros(amax_ring.shape, device=amax_ring.device, dtype=amax_ring.dtype)
                )
                ds_snap = (
                    saved_ds_snap.contiguous()
                    if tuple(saved_ds_snap.shape) == (S15_RING_SLOTS,)
                    else torch.zeros((S15_RING_SLOTS,), device=amax_ring.device, dtype=torch.int32)
                )
                seq_id = next(_S15_SEQ_GEN)
                plan_meta = _s15_make_plan_meta(rid, seq_id, int(use_del_fast), 0, 0, int(delayed_flag), int(do_seeded_fwd))
            return plan_meta, ring_snap, ds_snap

    _s15_sweep_freed_re_ckpts()
    in_re_p1 = any(m == "re_p1" for m, _, _, _ in ckpt_stack)
    will_bwd = bool(need_bwd or in_re_p1)
    delayed = bool(use_delayed_amax and has_ring and will_bwd)
    qkv_mask = (1 << S15_SITE_Q) | (1 << S15_SITE_K) | (1 << S15_SITE_V)
    qkv_seeded = bool(delayed and _is_s15_ring_seeded(amax_ring, qkv_mask))
    do_seeded_fwd = int(delayed and _is_s15_ring_seeded(amax_ring, 1 << S15_SITE_DO))

    if delayed and (qkv_seeded or bool(do_seeded_fwd)) and (not empty_shape):
        _s15_rotate_ring_and_ds_inplace(amax_ring)

    use_del_fast = int(delayed and qkv_seeded)
    seed_qkv = int(delayed and (not qkv_seeded) and (not empty_shape))
    upd_next = int(use_del_fast and (not empty_shape))

    if delayed and (not empty_shape):
        exact_now = not qkv_seeded
        if _s15_last_fwd_exact(amax_ring) != exact_now:
            _s15_set_last_fwd_exact(amax_ring, exact_now)

    with torch.inference_mode(False):
        ring_snap = (
            amax_ring.clone(memory_format=torch.contiguous_format)
            if (use_del_fast or do_seeded_fwd)
            else torch.zeros(amax_ring.shape, device=amax_ring.device, dtype=amax_ring.dtype)
        )
        ds_live = _s15_resolve_ds_ring(amax_ring) if do_seeded_fwd else None
        ds_snap = (
            ds_live.clone(memory_format=torch.contiguous_format)
            if (ds_live is not None and ds_live.numel() >= S15_RING_SLOTS)
            else torch.zeros((S15_RING_SLOTS,), device=amax_ring.device, dtype=torch.int32)
        )
        if ckpt_stack:
            for _, c_obj, c_sac_idx, c_inner_refs in ckpt_stack:
                _s15_get_ckpt_queue(c_obj).append(
                    (c_sac_idx, use_del_fast, ring_snap, ds_snap, int(delayed), do_seeded_fwd, c_inner_refs)
                )
        seq_id = next(_S15_SEQ_GEN)
        plan_meta = _s15_make_plan_meta(rid, seq_id, use_del_fast, seed_qkv, upd_next, int(delayed), do_seeded_fwd)
    return plan_meta, ring_snap, ds_snap


def _s15_CKPT_QUEUES_GET(
    oid: int,
) -> list[_S15CkptEntry] | None:
    return _S15_CKPT_QUEUES.get(oid)


@_s15_begin_fwd_v2.register_fake
def _(
    amax_ring: torch.Tensor,
    use_delayed_amax: bool,
    need_bwd: bool,
    empty_shape: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty((7,), dtype=torch.int64, device="cpu"),
        torch.empty(amax_ring.shape, device=amax_ring.device, dtype=amax_ring.dtype),
        torch.empty((S15_RING_SLOTS,), device=amax_ring.device, dtype=torch.int32),
    )


_register_effectful_op(torch.ops.gb300_lab.s15_begin_fwd_v2.default, _EffectType.ORDERED)


@torch.library.custom_op("gb300_lab::s15_exec_fwd_v2", mutates_args=())
def _s15_exec_fwd_v2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    ring_snap: torch.Tensor,
    plan_meta: torch.Tensor,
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
    need_bwd: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    rid, seq_id, use_del_i, seed_qkv_i, upd_next_i, _, _ = _s15_unpack_plan_meta(plan_meta)
    is_sac_reexec = False
    if not _s15_is_fake_or_meta(plan_meta):
        rec = _s15_get_plan_rec(plan_meta)
        if rec is not None:
            is_sac_reexec = bool(rec[2]) or (seq_id > 0 and seq_id in _S15_EXEC_FWD_SEEN)
            rec[2] = True
            if seq_id > 0:
                _S15_EXEC_FWD_SEEN[seq_id] = None
                if len(_S15_EXEC_FWD_SEEN) > 8192:
                    _S15_EXEC_FWD_SEEN.popitem(last=False)
        elif seq_id > 0:
            is_sac_reexec = seq_id in _S15_EXEC_FWD_SEEN
            _S15_EXEC_FWD_SEEN[seq_id] = None
            if len(_S15_EXEC_FWD_SEEN) > 8192:
                _S15_EXEC_FWD_SEEN.popitem(last=False)
            if _s15_owns_full_plan_storage(plan_meta):
                with torch._C.DisableTorchFunctionSubclass():
                    tail_pm = tuple(int(x) for x in plan_meta.tolist()[2:])
                _S15_PLAN_STORAGE_MAP[plan_meta.untyped_storage()] = [rid, seq_id, True, tail_pm]

    want_ring = (bool(seed_qkv_i) or bool(upd_next_i)) and (not is_sac_reexec) and (rid > 0)
    live_ring = _s15_lookup_live_ring(rid) if want_ring else None
    if (
        live_ring is not None
        and not _s15_is_fake_or_meta(live_ring)
        and not _s15_is_fake_or_meta(ring_snap)
        and ring_snap.numel() > 0
        and live_ring.device == ring_snap.device
        and live_ring.untyped_storage().data_ptr() == ring_snap.untyped_storage().data_ptr()
    ):
        live_ring = None
    seed_qkv = bool(seed_qkv_i) and (not is_sac_reexec) and (live_ring is not None)
    upd_next = bool(upd_next_i) and (not is_sac_reexec) and (live_ring is not None)
    ring_snap_c = ring_snap.contiguous() if not ring_snap.is_contiguous() else ring_snap
    outs = _s15_run_fwd_impl(
        q, k, v, v0, q_norm_w, k_norm_w, v_logit,
        cos_q, sin_q, cos_k, sin_k,
        ring_snap_c, live_ring,
        eps, sm_scale, n_prefix, hr_q, hr_k, hr_v,
        use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
        out_bhld, return_kv,
        rotate_ring=False,
        use_delayed_fast=bool(use_del_i),
        seed_ring_from_exact=seed_qkv,
        update_next=upd_next,
        need_bwd=need_bwd,
    )
    if seed_qkv and live_ring is not None:
        qkv_mask = (1 << S15_SITE_Q) | (1 << S15_SITE_K) | (1 << S15_SITE_V)
        _mark_s15_ring_seeded_after_step0(live_ring, qkv_mask)
    return outs


@_s15_exec_fwd_v2.register_fake
def _(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    ring_snap: torch.Tensor, plan_meta: torch.Tensor,
    eps: float, sm_scale: float, n_prefix: int, hr_q: float, hr_k: float, hr_v: float,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    out_bhld: bool, return_kv: bool, need_bwd: bool,
):
    return _s15_fwd_fake_impl(
        q, k, v, v0, q_norm_w, k_norm_w, v_logit, cos_q, sin_q, cos_k, sin_k, ring_snap,
        n_prefix, use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam, out_bhld, return_kv, need_bwd,
    )


def _s15_exec_fwd_v2_autocast_cuda(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    ring_snap: torch.Tensor, plan_meta: torch.Tensor,
    eps: float, sm_scale: float, n_prefix: int, hr_q: float, hr_k: float, hr_v: float,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    out_bhld: bool, return_kv: bool, need_bwd: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _s15_exec_fwd_v2(
            _cast_cuda_autocast_fp(q, dt),
            _cast_cuda_autocast_fp(k, dt),
            _cast_cuda_autocast_fp(v, dt),
            _cast_cuda_autocast_fp(v0, dt) if has_v0 else v0,
            q_norm_w, k_norm_w, v_logit,
            cos_q, sin_q, cos_k, sin_k, ring_snap, plan_meta,
            eps, sm_scale, n_prefix, hr_q, hr_k, hr_v,
            use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
            out_bhld, return_kv, need_bwd,
        )


_GB300_LAB_S15_AUTOCAST_LIB.impl("s15_exec_fwd_v2", _s15_exec_fwd_v2_autocast_cuda, "AutocastCUDA")
_fx_node._side_effectful_functions.update(
    {
        torch.ops.gb300_lab.s15_exec_fwd_v2,
        torch.ops.gb300_lab.s15_exec_fwd_v2.default,
    }
)


@torch.library.custom_op("gb300_lab::s15_exec_bwd_v2", mutates_args=())
def _s15_exec_bwd_v2(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    dk_ext: torch.Tensor,
    dv_ext: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    ring_snap: torch.Tensor,
    ds_snap: torch.Tensor,
    plan_meta: torch.Tensor,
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rid, _, _, _, _, delayed_i, do_seeded_i = _s15_unpack_plan_meta(plan_meta)
    delayed = bool(delayed_i)
    do_seeded_at_fwd = bool(do_seeded_i)
    live_ring = _s15_lookup_live_ring(rid) if (delayed and rid > 0) else None
    if (
        live_ring is not None
        and not _s15_is_fake_or_meta(live_ring)
        and not _s15_is_fake_or_meta(ring_snap)
        and ring_snap.numel() > 0
        and live_ring.device == ring_snap.device
        and live_ring.untyped_storage().data_ptr() == ring_snap.untyped_storage().data_ptr()
    ):
        live_ring = None
    dev = q_in.device
    empty_bwd = bool(q_in.shape[0] == 0 or q_in.shape[1] == 0 or q_in.shape[2] == 0 or k_in.shape[1] == 0)
    do_mask = 1 << S15_SITE_DO
    has_snap = ring_snap.numel() >= S15_RING_NUM_SITES * S15_RING_SLOTS
    use_delayed_do = bool(delayed and do_seeded_at_fwd and has_snap)
    already_do_seeded = bool(live_ring is not None and _is_s15_ring_seeded(live_ring, do_mask))
    seed_do_ring = bool(delayed and (not use_delayed_do) and live_ring is not None and (not already_do_seeded) and (not empty_bwd))
    update_next_do = bool((use_delayed_do or already_do_seeded) and delayed and live_ring is not None and (not empty_bwd))
    ring_arg = live_ring if (live_ring is not None and delayed) else torch.empty((0,), device=dev, dtype=torch.int32)
    ring_snap_bwd = (
        ring_snap.contiguous() if (use_delayed_do and not ring_snap.is_contiguous()) else ring_snap
    )
    ds_snap_bwd = (
        ds_snap.contiguous() if (use_delayed_do and not ds_snap.is_contiguous()) else ds_snap
    )
    outs = _s15_run_bwd_impl(
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
        rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
        q_fp8, k_fp8, v_fp8, o, do, dk_ext, dv_ext, stats, qkv_scales, ring_arg,
        sm_scale, ds_scale_coef, hr_do, n_prefix,
        use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
        has_dk_ext, has_dv_ext, use_delayed_do, seed_do_ring, update_next_do,
        scale_ring_override=ring_snap_bwd if use_delayed_do else None,
        ds_snap_override=ds_snap_bwd if use_delayed_do else None,
    )
    if seed_do_ring and live_ring is not None:
        _mark_s15_ring_seeded_after_step0(live_ring, do_mask)
    return outs


@_s15_exec_bwd_v2.register_fake
def _(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    rstd_q: torch.Tensor, rstd_k: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    q_fp8: torch.Tensor, k_fp8: torch.Tensor, v_fp8: torch.Tensor,
    o: torch.Tensor, do: torch.Tensor, dk_ext: torch.Tensor, dv_ext: torch.Tensor,
    stats: torch.Tensor, qkv_scales: torch.Tensor, ring_snap: torch.Tensor, ds_snap: torch.Tensor,
    plan_meta: torch.Tensor,
    sm_scale: float, ds_scale_coef: float, hr_do: float, n_prefix: int,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    has_dk_ext: bool, has_dv_ext: bool,
):
    empty_ring = torch.empty((0,), device=q_in.device, dtype=torch.int32)
    return _s15_bwd_fake_impl(
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
        rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
        q_fp8, k_fp8, v_fp8, o, do, dk_ext, dv_ext, stats, qkv_scales, empty_ring,
        n_prefix, use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam, has_dk_ext, has_dv_ext,
    )


def _s15_exec_bwd_v2_autocast_cuda(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    rstd_q: torch.Tensor, rstd_k: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    q_fp8: torch.Tensor, k_fp8: torch.Tensor, v_fp8: torch.Tensor,
    o: torch.Tensor, do: torch.Tensor, dk_ext: torch.Tensor, dv_ext: torch.Tensor,
    stats: torch.Tensor, qkv_scales: torch.Tensor, ring_snap: torch.Tensor, ds_snap: torch.Tensor,
    plan_meta: torch.Tensor,
    sm_scale: float, ds_scale_coef: float, hr_do: float, n_prefix: int,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    has_dk_ext: bool, has_dv_ext: bool,
):
    with torch.amp.autocast("cuda", enabled=False):
        return _s15_exec_bwd_v2(
            q_in, k_in, v_in, v0,
            q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k,
            cos_q, sin_q, cos_k, sin_k,
            q_fp8, k_fp8, v_fp8,
            o, do, dk_ext, dv_ext,
            stats, qkv_scales, ring_snap, ds_snap, plan_meta,
            sm_scale, ds_scale_coef, hr_do, n_prefix,
            use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
            has_dk_ext, has_dv_ext,
        )


_GB300_LAB_S15_AUTOCAST_LIB.impl("s15_exec_bwd_v2", _s15_exec_bwd_v2_autocast_cuda, "AutocastCUDA")
_fx_node._side_effectful_functions.update(
    {
        torch.ops.gb300_lab.s15_exec_bwd_v2,
        torch.ops.gb300_lab.s15_exec_bwd_v2.default,
    }
)


@torch.library.custom_op("gb300_lab::s15_fence_ring_exec_v2", mutates_args=())
def _s15_fence_ring_exec_v2(dep: torch.Tensor) -> torch.Tensor:
    return torch.empty((0,), device=dep.device, dtype=torch.int32)


@_s15_fence_ring_exec_v2.register_fake
def _(dep: torch.Tensor) -> torch.Tensor:
    return torch.empty((0,), device=dep.device, dtype=torch.int32)


_register_effectful_op(torch.ops.gb300_lab.s15_fence_ring_exec_v2.default, _EffectType.ORDERED)


# =============================================================================
# 3. Autograd Function & Direct Public Functional API
# =============================================================================


def _s15_is_tracing_or_compiling() -> bool:
    return bool(
        torch.compiler.is_compiling()
        or torch.fx.experimental.proxy_tensor.get_proxy_mode() is not None
    )


def _s15_has_invalid_live_cuda_ordinal(*tensors: Any) -> bool:
    if _s15_is_tracing_or_compiling() or not torch.cuda.is_initialized():
        return False
    n_dev = torch.cuda.device_count()
    for t in tensors:
        if isinstance(t, torch._subclasses.FakeTensor) and t.device.type == "cuda":
            idx = t.device.index
            if idx is not None and (idx < 0 or idx >= n_dev):
                return True
    return False


def _s15_prep_fake_grad_arg(t: torch.Tensor, want_grad: bool) -> torch.Tensor:
    tc = t.clone() if t.is_inference() else t
    return tc if want_grad else tc.detach()


class _S15FA3DFusedFP8SDPAFn:
    """Non-`Function` proxy avoiding Python 3.13 Dynamo `LOAD_SUPER_ATTR` (`super().apply`) crash (`#1952`)
    while bypassing C++ `THPFunction_apply` / `AccumulateGrad` on standalone `FakeTensor`s (`#1891`, `#1929-4`)."""

    @staticmethod
    def apply(*args: Any):
        if (not _s15_is_tracing_or_compiling()) and any(
            isinstance(a, torch._subclasses.FakeTensor) for a in args if isinstance(a, torch.Tensor)
        ):
            (
                q, k, v, v0, q_norm_w, k_norm_w, v_logit,
                cos_q, sin_q, cos_k, sin_k, _ring_snap, _ds_snap, _plan_meta,
                eps, sm_scale, _ds_scale_coef, n_prefix, out_bhld, return_kv, _headrooms, need_bwd,
            ) = args
            B, L_q, H, D = q.shape
            L_kv = k.shape[1]
            dev = q.device
            out_dt = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
            if _s15_has_invalid_live_cuda_ordinal(*args):
                with torch.no_grad():
                    o_oob = (
                        q.new_empty((B, H, L_q, D), dtype=out_dt)
                        if bool(out_bhld)
                        else q.new_empty((B, L_q, H, D), dtype=out_dt).transpose(1, 2)
                    )
                    k_oob = q.new_empty((B, L_kv, H, D), dtype=out_dt) if bool(return_kv) else q.new_empty((0,), dtype=out_dt)
                    v_oob = q.new_empty((B, L_kv, H, D), dtype=out_dt) if bool(return_kv) else q.new_empty((0,), dtype=out_dt)
                    return o_oob, k_oob, v_oob
            want_g = bool(need_bwd and torch.is_grad_enabled())
            grad_ctx = contextlib.nullcontext() if want_g else torch.no_grad()
            with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False), grad_ctx:
                half_d = D // 2
                qf = _s15_prep_fake_grad_arg(q, want_g and bool(q.requires_grad)).float()
                kf = _s15_prep_fake_grad_arg(k, want_g and bool(k.requires_grad)).float()
                vf = _s15_prep_fake_grad_arg(v, want_g and bool(v.requires_grad)).float()
                if q_norm_w is not None:
                    qwf = _s15_prep_fake_grad_arg(q_norm_w, want_g and bool(q_norm_w.requires_grad)).float()
                    qf = qf * torch.rsqrt(qf.square().mean(dim=-1, keepdim=True) + float(eps)) * qwf.view(1, 1, 1, D)
                if k_norm_w is not None:
                    kwf = _s15_prep_fake_grad_arg(k_norm_w, want_g and bool(k_norm_w.requires_grad)).float()
                    kf = kf * torch.rsqrt(kf.square().mean(dim=-1, keepdim=True) + float(eps)) * kwf.view(1, 1, 1, D)
                if cos_q is not None and sin_q is not None:
                    ck_f = (cos_k if cos_k is not None else cos_q).detach().float()
                    sk_f = (sin_k if sin_k is not None else sin_q).detach().float()
                    cq_f = cos_q.detach().float()
                    sq_f = sin_q.detach().float()
                    n_pre = int(n_prefix)

                    def _rot_fk(t_in: torch.Tensor, ct: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
                        t_len = int(t_in.shape[1])
                        pre = t_in.narrow(1, 0, min(n_pre, t_len)) if n_pre > 0 else None
                        p = t_in.narrow(1, min(n_pre, t_len), max(t_len - n_pre, 0)) if n_pre > 0 else t_in
                        if p.shape[1] == 0:
                            return t_in
                        p1, p2 = p.narrow(-1, 0, half_d), p.narrow(-1, half_d, half_d)
                        nb = ct.shape[0] if ct.ndim == 3 else 1
                        c4, s4 = ct.reshape(nb, p.shape[1], 1, half_d), st.reshape(nb, p.shape[1], 1, half_d)
                        pr = torch.cat([p1 * c4 - p2 * s4, p1 * s4 + p2 * c4], dim=-1)
                        return torch.cat([pre, pr], dim=1) if pre is not None else pr

                    qf = _rot_fk(qf, cq_f, sq_f)
                    kf = _rot_fk(kf, ck_f, sk_f)
                if v0 is not None:
                    v0f = _s15_prep_fake_grad_arg(v0, want_g and bool(v0.requires_grad)).float()
                    v0e = v0f if tuple(v0f.shape) == (B, L_kv, H, D) else v0f.expand(B, L_kv, H, D)
                    if v_logit is not None:
                        vlf = _s15_prep_fake_grad_arg(v_logit, want_g and bool(v_logit.requires_grad)).float()
                        lam = torch.sigmoid(vlf).reshape(1, 1, -1, 1)
                        vf = (1.0 - lam) * vf + lam * v0e
                    else:
                        vf = 0.5 * vf + 0.5 * v0e
                if B == 0 or L_q == 0 or L_kv == 0:
                    z_tie = (qf.sum() + kf.sum() + vf.sum()) * 0.0
                    o_f = torch.zeros((B, H, L_q, D), device=dev, dtype=torch.float32) + z_tie
                else:
                    q_sd = qf.transpose(1, 2)
                    k_sd = kf.transpose(1, 2)
                    v_sd = vf.transpose(1, 2)
                    scores = torch.matmul(q_sd, k_sd.transpose(-2, -1)) * float(sm_scale)
                    o_f = torch.matmul(torch.softmax(scores, dim=-1), v_sd)
                o_cast = o_f.to(dtype=out_dt)
                o = o_cast.contiguous() if bool(out_bhld) else o_cast.transpose(1, 2).contiguous().transpose(1, 2)
                k_ret = kf.to(dtype=out_dt).contiguous() if bool(return_kv) else torch.empty((0,), device=dev, dtype=out_dt)
                v_ret = vf.to(dtype=out_dt).contiguous() if bool(return_kv) else torch.empty((0,), device=dev, dtype=out_dt)
                return o, k_ret, v_ret
        return _S15FA3DFusedFP8SDPAFnImpl.apply(*args)


class _S15FA3DFusedFP8SDPAFnImpl(torch.autograd.Function):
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
        ring_snap: torch.Tensor,
        ds_snap: torch.Tensor,
        plan_meta: torch.Tensor,
        eps: float,
        sm_scale: float,
        ds_scale_coef: float,
        n_prefix: int,
        out_bhld: bool,
        return_kv: bool,
        headrooms: tuple[float, float, float, float],
        need_bwd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        dev = q.device
        empty_f = q.new_empty((0,))
        empty_f32 = torch.empty((0,), device=dev, dtype=torch.float32)

        use_q_norm = q_norm_w is not None
        use_k_norm = k_norm_w is not None
        use_rope = (cos_q is not None) and (sin_q is not None)
        ck_eff = cos_k if cos_k is not None else cos_q
        sk_eff = sin_k if sin_k is not None else sin_q
        has_v0 = v0 is not None
        has_v_lam = has_v0 and (v_logit is not None)

        if not torch.compiler.is_compiling() and not _s15_is_fake_or_meta(plan_meta):
            rec_pre = _s15_get_plan_rec(plan_meta)
            _, seq_pre, use_del_pre, _, _, del_pre, do_seed_pre = _s15_unpack_plan_meta(plan_meta)
            was_cached_sac = bool(rec_pre[2]) if rec_pre is not None else (seq_pre > 0 and seq_pre in _S15_EXEC_FWD_SEEN)
            if was_cached_sac:
                c_stk, _ = _s15_inspect_ckpt_stack_ex()
                if any(m == "p2" for m, _, _, _ in c_stk):
                    p2_i = max(i for i, (m, _, _, _) in enumerate(c_stk) if m == "p2")
                    if p2_i != len(c_stk) - 1:
                        for _, tr_obj, tr_pos, tr_in_refs in c_stk[p2_i + 1 :]:
                            _s15_get_ckpt_queue(tr_obj).append(
                                (tr_pos, int(use_del_pre), ring_snap, ds_snap, int(del_pre), int(do_seed_pre), tr_in_refs)
                            )

        with torch.amp.autocast("cuda", enabled=False):
            o, stats, q_fp8, k_fp8, v_fp8, qkv_scales, rstd_q, rstd_k, k_ret, v_ret = _s15_exec_fwd_v2(
                q, k, v,
                v0 if has_v0 else empty_f,
                q_norm_w if use_q_norm else empty_f32,
                k_norm_w if use_k_norm else empty_f32,
                v_logit if has_v_lam else empty_f32,
                cos_q if use_rope else empty_f32,
                sin_q if use_rope else empty_f32,
                ck_eff if use_rope else empty_f32,
                sk_eff if use_rope else empty_f32,
                ring_snap,
                plan_meta,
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
                bool(need_bwd),
            )
            if torch.compiler.is_compiling():
                _ = _s15_fence_ring_exec_v2(o)

        if need_bwd:
            if not torch.compiler.is_compiling():
                # 3-int scalar list [rid, seq_id, seen_exec] only (zero Tensor/CUDA/lease strong ref)
                ctx._s15_plan_rec = _s15_get_plan_rec(plan_meta)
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
                q_fp8, k_fp8, v_fp8, o, stats, qkv_scales, ring_snap, ds_snap, plan_meta,
            )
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
            return (None,) * 22
        need_any = False
        for i in range(7):
            if ctx.needs_input_grad[i]:
                need_any = True
                break
        if not need_any:
            return (None,) * 22

        (
            q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
            rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
            q_fp8, k_fp8, v_fp8, o, stats, qkv_scales, ring_snap, ds_snap, plan_meta,
        ) = ctx.saved_tensors
        (
            sm_scale, ds_scale_coef, hr_do, n_prefix,
            use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
            q_dt, k_dt, v_dt, v0_dt, qw_dt, kw_dt, vl_dt,
        ) = ctx.meta

        empty_f = q_in.new_empty((0,))
        do_eff = grad_o if grad_o is not None else torch.zeros_like(o)
        has_dk_ext = (grad_k_ret is not None) and (grad_k_ret.numel() > 0)
        has_dv_ext = (grad_v_ret is not None) and (grad_v_ret.numel() > 0)
        if not torch.compiler.is_compiling():
            saved_rec = getattr(ctx, "_s15_plan_rec", None)
            if isinstance(saved_rec, list) and _s15_get_plan_rec(plan_meta) is None and not _s15_is_fake_or_meta(plan_meta):
                plan_meta = _S15PlanMetaTensor._wrap(plan_meta, saved_rec)

        with torch.amp.autocast("cuda", enabled=False):
            dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam = _s15_exec_bwd_v2(
                q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
                rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
                q_fp8, k_fp8, v_fp8, o, do_eff,
                grad_k_ret if has_dk_ext else empty_f,
                grad_v_ret if has_dv_ext else empty_f,
                stats, qkv_scales, ring_snap, ds_snap, plan_meta,
                sm_scale, ds_scale_coef, hr_do, n_prefix,
                use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
                has_dk_ext, has_dv_ext,
            )
            if torch.compiler.is_compiling():
                _ = _s15_fence_ring_exec_v2(dq_in)

        g_q = (dq_in.to(dtype=q_dt) if dq_in.dtype != q_dt else dq_in) if ctx.needs_input_grad[0] else None
        g_k = (dk_in.to(dtype=k_dt) if dk_in.dtype != k_dt else dk_in) if ctx.needs_input_grad[1] else None
        g_v = (dv_in.to(dtype=v_dt) if dv_in.dtype != v_dt else dv_in) if ctx.needs_input_grad[2] else None
        g_v0 = (dv0.to(dtype=v0_dt) if dv0.dtype != v0_dt else dv0) if (has_v0 and ctx.needs_input_grad[3]) else None
        g_qw = (dqw.to(dtype=qw_dt) if dqw.dtype != qw_dt else dqw) if (use_q_norm and ctx.needs_input_grad[4]) else None
        g_kw = (dkw.to(dtype=kw_dt) if dkw.dtype != kw_dt else dkw) if (use_k_norm and ctx.needs_input_grad[5]) else None
        g_vl = (dv_lam.to(dtype=vl_dt) if dv_lam.dtype != vl_dt else dv_lam) if (has_v_lam and ctx.needs_input_grad[6]) else None
        return (g_q, g_k, g_v, g_v0, g_qw, g_kw, g_vl) + (None,) * 15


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
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"s15_fa3d_qkv_prep_fp8_sdpa expects 4D Q/K/V [B, L, H, D], got "
            f"Q={tuple(q.shape)}, K={tuple(k.shape)}, V={tuple(v.shape)}"
        )
    for t_nm, t_chk in (("q", q), ("k", k), ("v", v)):
        if t_chk.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"s15_fa3d_qkv_prep_fp8_sdpa expects fp16/bf16/fp32 {t_nm}, got {t_chk.dtype}")
    if v0_resid is not None and v0_resid.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"s15_fa3d_qkv_prep_fp8_sdpa expects fp16/bf16/fp32 v0_resid, got {v0_resid.dtype}")
    D = int(q.shape[-1])
    if D != 128:
        raise ValueError(f"s15_fa3d_qkv_prep_fp8_sdpa requires head_dim D == 128, got D={D}")
    scale = (1.0 / math.sqrt(float(D))) if sm_scale is None else float(sm_scale)
    oob_fake_cuda = _s15_has_invalid_live_cuda_ordinal(q, k, v, v0_resid, q_norm_w, k_norm_w, v_resid_lambda)
    q_src = q.detach() if oob_fake_cuda else q
    k_src = k.detach() if oob_fake_cuda else k
    v_src = v.detach() if oob_fake_cuda else v
    v0_src = v0_resid.detach() if (oob_fake_cuda and v0_resid is not None) else v0_resid
    qnw_eff = q_norm_w.detach() if (oob_fake_cuda and q_norm_w is not None) else q_norm_w
    knw_eff = k_norm_w.detach() if (oob_fake_cuda and k_norm_w is not None) else k_norm_w
    vlam_src = (
        v_resid_lambda.detach()
        if (oob_fake_cuda and isinstance(v_resid_lambda, torch.Tensor))
        else v_resid_lambda
    )
    target_dtype = _resolve_cuda_compute_dtype(q_src)
    if target_dtype not in (torch.bfloat16, torch.float16):
        target_dtype = torch.bfloat16
    ac = q_src.is_cuda and torch.is_autocast_enabled("cuda")
    q_in = q_src.to(dtype=target_dtype) if (ac and q_src.dtype != target_dtype) else q_src
    k_in = k_src.to(dtype=target_dtype) if (ac and k_src.dtype != target_dtype) else k_src
    v_in = v_src.to(dtype=target_dtype) if (ac and v_src.dtype != target_dtype) else v_src
    v0_in = (
        (v0_src.to(dtype=target_dtype) if (ac and v0_src.dtype != target_dtype) else v0_src)
        if v0_src is not None
        else None
    )
    v_logit: torch.Tensor | None = None
    if v0_in is not None and vlam_src is not None:
        H_kv = k_in.shape[2]
        if isinstance(vlam_src, torch.Tensor):
            if vlam_src.device != q_in.device:
                raise ValueError(f"v_resid_lambda device {vlam_src.device} does not match Q device {q_in.device}")
            lf = vlam_src.float()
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
            f_logit = float(vlam_src)
            if f_logit != 0.0:
                v_logit = torch.full((H_kv,), f_logit, device=q_in.device, dtype=torch.float32)

    hr_list: list[float] = []
    for h_raw in headrooms:
        hr_list.append(float(h_raw))
    hr: tuple[float, ...] = tuple(hr_list)
    if len(hr) != S15_RING_NUM_SITES:
        raise ValueError(f"Expected {S15_RING_NUM_SITES} positive finite S15 headrooms, got {hr}")
    for h_val in hr:
        if not (0.0 < h_val < float("inf")):
            raise ValueError(f"Expected {S15_RING_NUM_SITES} positive finite S15 headrooms, got {hr}")
    if (cos_q is None) != (sin_q is None):
        raise ValueError("cos_q and sin_q must both be provided or both be None")
    if (cos_k is None) != (sin_k is None):
        raise ValueError("cos_k and sin_k must both be provided or both be None")
    use_rope = (cos_q is not None) and (sin_q is not None)
    ck_check = cos_k if cos_k is not None else cos_q
    sk_check = sin_k if sin_k is not None else sin_q
    if amax_ring is not None and amax_ring.numel() == 0:
        raise ValueError("amax_ring must have >= 24 int32 elements when provided (got 0 elements)")

    # Validate ALL shapes & devices BEFORE `_s15_begin_fwd_v2` so a failing call NEVER rotates warm history (#1154)
    _validate_s15_fwd_inputs(
        q_in, k_in, v_in, v0_in, qnw_eff, knw_eff, v_logit,
        cos_q, sin_q, ck_check, sk_check, amax_ring,
        int(n_prefix_tokens),
        qnw_eff is not None,
        knw_eff is not None,
        use_rope,
        v0_in is not None,
        (v0_in is not None) and (v_logit is not None),
        bool(return_kv),
    )

    any_req_grad = False
    if torch.is_grad_enabled() and not oob_fake_cuda:
        for t_chk in (q, k, v, v0_resid, q_in, k_in, v_in, v0_in, qnw_eff, knw_eff, v_logit):
            if t_chk is not None and t_chk.requires_grad:
                any_req_grad = True
                break
    need_bwd = any_req_grad
    empty_shape = bool(q_in.shape[0] == 0 or q_in.shape[1] == 0 or q_in.shape[2] == 0 or k_in.shape[1] == 0)
    ring_arg = amax_ring if amax_ring is not None else torch.empty((0,), device=q_in.device, dtype=torch.int32)
    plan_meta, ring_snap, ds_snap = _s15_begin_fwd_v2(ring_arg, bool(use_delayed_amax), need_bwd, empty_shape)

    cos_k_arg = None if (cos_k is cos_q) else cos_k
    sin_k_arg = None if (sin_k is sin_q) else sin_k
    if torch.compiler.is_compiling():
        if k_in is q_in:
            k_in = k_in.view_as(k_in)
        if v_in is q_in or v_in is k_in:
            v_in = v_in.view_as(v_in)
        if v0_in is not None and (v0_in is q_in or v0_in is k_in or v0_in is v_in):
            v0_in = v0_in.view_as(v0_in)
        if knw_eff is not None and knw_eff is qnw_eff:
            knw_eff = knw_eff.view_as(knw_eff)
        if sin_q is not None and sin_q is cos_q:
            sin_q = sin_q.view_as(sin_q)
        if cos_k_arg is not None and (cos_k_arg is cos_q or cos_k_arg is sin_q):
            cos_k_arg = cos_k_arg.view_as(cos_k_arg)
        if sin_k_arg is not None and (sin_k_arg is cos_q or sin_k_arg is sin_q or sin_k_arg is cos_k_arg):
            sin_k_arg = sin_k_arg.view_as(sin_k_arg)
    o, k_ret, v_ret = _S15FA3DFusedFP8SDPAFn.apply(
        q_in, k_in, v_in, v0_in, qnw_eff, knw_eff, v_logit,
        cos_q, sin_q, cos_k_arg, sin_k_arg, ring_snap, ds_snap, plan_meta,
        float(eps), scale, float(ds_scale_coef), int(n_prefix_tokens),
        bool(out_bhld), bool(return_kv), hr, need_bwd,
    )
    if return_kv:
        return o, (k_ret, v_ret)
    return o


# =============================================================================
# 4. Drop-In Composable Patcher / Toggles / Ring Reset / Clean Unpatch
# =============================================================================


def _s15_has_module_hooks(mod: nn.Module) -> bool:
    """Check both module-local AND `nn.modules.module._global_*` forward/backward hooks (`#1672-6c`)."""
    return bool(
        getattr(mod, "_forward_pre_hooks", None)
        or getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_backward_hooks", None)
        or getattr(mod, "_backward_pre_hooks", None)
        or getattr(nn.modules.module, "_global_forward_pre_hooks", None)
        or getattr(nn.modules.module, "_global_forward_hooks", None)
        or getattr(nn.modules.module, "_global_backward_pre_hooks", None)
        or getattr(nn.modules.module, "_global_backward_hooks", None)
    )


def _s15_run_out_proj_safe(
    self: FlashAttention3D,
    attn_out: torch.Tensor,
    B: int,
    L: int,
    bhld_wo_fn: Any = None,
) -> torch.Tensor:
    wo = getattr(self, "wo", None)
    if bhld_wo_fn is not None and wo is not None:
        return bhld_wo_fn(attn_out)
    if isinstance(wo, nn.Module) and (
        _s15_has_module_hooks(wo)
        or ("forward" in wo.__dict__)
        or (isinstance(wo, FP8Linear) and type(wo).forward is not FP8Linear.forward)
    ):
        return wo(attn_out.transpose(1, 2).reshape(B, L, self.d_attn))
    if hasattr(self, "_run_out_proj"):
        return self._run_out_proj(attn_out, B, L)
    out = attn_out.transpose(1, 2).reshape(B, L, self.d_attn)
    return wo(out) if wo is not None else out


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
    if getattr(mod, "_sdpa_override", None) is not None:  # #1615-B2-5b: explicit SDPA override hook wins
        return False
    if getattr(mod, "backend", None) == "pytorch":  # #935-3: an explicit eager-PyTorch backend request wins
        return False
    if hasattr(mod, "use_fp8_sdpa") and not bool(getattr(mod, "use_fp8_sdpa")):
        return False
    if hasattr(mod, "cudnn_fp8_attn_active") and not bool(getattr(mod, "cudnn_fp8_attn_active")):
        return False
    for sub_nm in ("q_norm", "k_norm"):
        sub_m = getattr(mod, sub_nm, None)
        if isinstance(sub_m, nn.Module) and (
            _s15_has_module_hooks(sub_m) or "forward" in sub_m.__dict__
        ):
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
    if v0_resid is not None and (
        v0_resid.device != q.device or not _is_broadcastable_to(tuple(v0_resid.shape), tuple(v.shape))
    ):
        return False
    eff_dt = _resolve_cuda_compute_dtype(q)
    if eff_dt not in (torch.bfloat16, torch.float16):
        return False
    return is_cudnn_fp8_sdpa_available(q.device)


def _callable_accepts_kwarg(fn: Any, kw: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kw in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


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
    salience_map: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """`S15` fused `FusedAsymKVFlashAttention3D._forward_from_asym_qkv` (ZERO BF16 `Q/K/V` round-trip!)."""
    need_salience_topk = salience_map is not None and int(getattr(self, "asym_kv_topk_k", 0) or 0) > 0
    if (not need_salience_topk) and _can_use_s15_on_fa3d(
        self, q, k, v, v0_resid=v0_resid, attn_mask=None, is_causal=False
    ):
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
        out = _s15_run_out_proj_safe(self, attn_out, B, L_q, bhld_wo_fn=bhld_wo_fn)
        if is_5d:
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.view(B, thw[0], thw[1], thw[2], out_dim)
        if return_kv:
            assert kv_ret is not None
            return out, kv_ret
        return out

    orig_fn = getattr(self, "_orig_s15_forward_from_asym_qkv")
    extra_kw: dict[str, Any] = {"bhld_wo_fn": bhld_wo_fn} if bhld_wo_fn is not None else {}
    if salience_map is not None and _callable_accepts_kwarg(orig_fn, "salience_map"):
        extra_kw["salience_map"] = salience_map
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
        out = _s15_run_out_proj_safe(self, attn_out, B, L, bhld_wo_fn=bhld_wo_fn)
        if is_5d:
            assert thw is not None
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.view(B, thw[0], thw[1], thw[2], out_dim)
        if return_kv:
            assert kv_ret is not None
            return out, kv_ret
        return out

    extra_kw: dict[str, Any] = {"bhld_wo_fn": bhld_wo_fn} if bhld_wo_fn is not None else {}
    orig_fn = getattr(self, "_orig_s15_forward_from_qkv")
    if not is_4d and isinstance(self, FusedPrepFlashAttention3D):
        if salience_map is not None and _callable_accepts_kwarg(FlashAttention3D._forward_from_qkv, "salience_map"):
            extra_kw["salience_map"] = salience_map
        return FlashAttention3D._forward_from_qkv(
            self, q_in, k_in, v_in,
            B=B, L=L, thw=thw, is_5d=is_5d, is_causal=is_causal,
            attn_mask=attn_mask, n_prefix_tokens=n_prefix_tokens,
            return_kv=return_kv, v0_resid=v0_resid, v_resid_lambda=v_resid_lambda,
            kv_cos_sin=kv_cos_sin, **extra_kw,
        )
    if salience_map is not None and _callable_accepts_kwarg(orig_fn, "salience_map"):
        extra_kw["salience_map"] = salience_map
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


class _S15AttrMissingType:
    """Picklable & deepcopy-identity-preserving missing-attribute sentinel (#1506-P0-4)."""

    def __reduce__(self) -> tuple[Any, tuple[()]]:
        return (_get_s15_attr_missing, ())

    def __deepcopy__(self, memo: Any) -> "_S15AttrMissingType":
        return _S15_ATTR_MISSING


_S15_ATTR_MISSING = _S15AttrMissingType()


def _get_s15_attr_missing() -> _S15AttrMissingType:
    return _S15_ATTR_MISSING


class _S15Bound:
    """Picklable, disarmable bound-method replacement (`types.MethodType` on `nn.Module` cannot be pickled;
    `#1506-P0-4`, `#1615-B2-4a`, `#1615-B2-5a`)."""

    __slots__ = ("_fn", "_owner_ref", "_fallback", "_active", "__weakref__")

    def __init__(self, fn: Any, owner: nn.Module, fallback: Any = None, active: bool = True) -> None:
        self._fn = fn
        self._owner_ref = _S15OwnerRef(owner)
        self._fallback = fallback
        self._active = bool(active)

    def _disarm(self, fallback: Any) -> None:
        self._fallback = fallback
        self._active = False

    @property
    def __func__(self) -> Any:
        return self._fn

    @property
    def __self__(self) -> nn.Module:
        mod = self._owner_ref()
        if mod is None:
            raise RuntimeError("S15 bound method called after owning module was garbage-collected")
        return mod

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not self._active and self._fallback is not None:
            return self._fallback(*args, **kwargs)
        return self._fn(self.__self__, *args, **kwargs)


class _S15OwnerRef:
    """Weakref wrapper that pickles via direct reference so module graph serialization succeeds."""

    __slots__ = ("_ref",)

    def __init__(self, mod: nn.Module) -> None:
        self._ref = weakref.ref(mod)

    def __call__(self) -> nn.Module | None:
        return self._ref()

    def __reduce__(self) -> tuple[Any, tuple[Any]]:
        mod = self._ref()
        if mod is None:
            raise RuntimeError("Cannot pickle dead _S15OwnerRef")
        return (_S15OwnerRef, (mod,))

    def __deepcopy__(self, memo: dict[int, Any]) -> "_S15OwnerRef":
        mod = self._ref()
        if mod is None:
            raise RuntimeError("Cannot deepcopy dead _S15OwnerRef")
        import copy as _copy
        return _S15OwnerRef(_copy.deepcopy(mod, memo))


class _S15ClassMethodRef:
    """Picklable reference to a class-level method when no prior instance override was in `mod.__dict__`."""

    __slots__ = ("_owner_ref", "_name")

    def __init__(self, owner: nn.Module, name: str) -> None:
        self._owner_ref = _S15OwnerRef(owner)
        self._name = name

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        owner = self._owner_ref()
        if owner is None:
            raise RuntimeError("Dead _S15ClassMethodRef")
        cls_o = type(owner)
        for anc in cls_o.__mro__:
            if self._name in anc.__dict__:
                raw_d = anc.__dict__[self._name]
                if hasattr(raw_d, "__get__"):
                    return raw_d.__get__(owner, cls_o)(*args, **kwargs)
                return raw_d(owner, *args, **kwargs)
        return getattr(cls_o, self._name)(owner, *args, **kwargs)


def _s15_retarget_saved_callable(mod: nn.Module, name: str, saved: Any) -> Any:
    """Retarget a foreign-owned or disarmed `_S15ClassMethodRef` / `_S15Bound` after a shallow `__dict__` copy."""
    cur = saved
    while isinstance(cur, _S15Bound) and (cur._owner_ref() is not mod or not cur._active):
        cur = cur._fallback
    if cur is None or isinstance(cur, _S15ClassMethodRef):
        return _S15ClassMethodRef(mod, name)
    return cur


def _s15_save_method(mod: nn.Module, name: str) -> Any:
    if name in mod.__dict__:
        existing = mod.__dict__[name]
        if isinstance(existing, _S15Bound) and (existing._owner_ref() is not mod or not existing._active):
            return _s15_retarget_saved_callable(mod, name, existing._fallback)
        return existing
    return _S15ClassMethodRef(mod, name)


def _s15_restore_method(mod: nn.Module, name: str, saved: Any, expected_bound: Any = None) -> None:
    if isinstance(expected_bound, _S15Bound):
        # #1869-2: Only disarm `expected_bound` if `mod` actually owns it (never disarm source on `unpatch(copy.copy(mod))`)!
        if expected_bound._owner_ref() is mod:
            expected_bound._disarm(saved)
            if mod.__dict__.get(name) is not expected_bound:
                # #1615-B2-5a: a foreign wrapper was installed ON TOP of `expected_bound` -> keep the foreign wrapper
                # installed on `mod`; its saved delegate (`expected_bound`) is now disarmed to forward straight to `saved`!
                return
        elif mod.__dict__.get(name) is not expected_bound:
            return
    if isinstance(saved, _S15ClassMethodRef):
        if name in mod.__dict__:
            delattr(mod, name)
    else:
        setattr(mod, name, saved)


_S15_REPLICA_BOUNDS: dict[int, list[weakref.ref[_S15Bound]]] = {}
_S15_REPLICA_ROOT: dict[int, weakref.ref[nn.Module]] = {}
_S15_REPLICA_TOKENS: dict[int, object] = {}


def _s15_register_replica_owner_cleanup(mod: nn.Module) -> int:
    oid = id(mod)
    if oid not in _S15_REPLICA_TOKENS:
        tok = object()
        _S15_REPLICA_TOKENS[oid] = tok

        def _clean(k: int = oid, t: object = tok) -> None:
            if _S15_REPLICA_TOKENS.get(k) is t:
                _S15_REPLICA_BOUNDS.pop(k, None)
                _S15_REPLICA_ROOT.pop(k, None)
                _S15_REPLICA_TOKENS.pop(k, None)

        try:
            weakref.finalize(mod, _clean)
        except TypeError:
            pass
    return oid


def _s15_retarget_module_bounds_inplace(target: nn.Module, src_mod: nn.Module, *, register_dp_owners: list[int] | None = None) -> None:
    """Retarget all `_S15Bound` & `_S15ClassMethodRef` slots on `target` away from `src_mod` (`#1869-2`)."""
    for mname, orig_key, bound_key, fn in (
        ("_forward_from_qkv", "_orig_s15_forward_from_qkv", "_s15_generic_bound", _s15_generic_forward_from_qkv),
        ("_forward_from_asym_qkv", "_orig_s15_forward_from_asym_qkv", "_s15_asym_bound", _s15_asym_forward_from_qkv),
        ("_replicate_for_data_parallel", "_orig_s15_replicate", "_s15_rep_bound", _s15_replicate_for_data_parallel),
        ("__reduce_ex__", "_orig_s15_reduce_ex", "_s15_red_bound", _s15_reduce_ex_for_copy),
    ):
        src_b = getattr(src_mod, bound_key, None)
        if isinstance(src_b, _S15Bound):
            cur_b = getattr(target, bound_key, None)
            if not isinstance(cur_b, _S15Bound) or cur_b._owner_ref() is not target:
                retargeted = _s15_retarget_saved_callable(target, mname, getattr(src_mod, orig_key, None))
                new_b = _S15Bound(fn, target, fallback=retargeted, active=src_b._active)
                setattr(target, orig_key, retargeted)
                setattr(target, bound_key, new_b)
                if target.__dict__.get(mname) is src_b or target.__dict__.get(mname) is cur_b:
                    setattr(target, mname, new_b)
                if register_dp_owners:
                    b_ref = weakref.ref(new_b)
                    for oid in register_dp_owners:
                        lst = _S15_REPLICA_BOUNDS.setdefault(oid, [])
                        if len(lst) >= 64:
                            lst[:] = [r for r in lst if r() is not None]
                        lst.append(b_ref)


def _s15_isolate_shallow_copied_module(y: nn.Module, orig_buffers_id: int = 0) -> bool:
    """Isolate shallow-copied `FlashAttention3D` dicts, `amax_ring` + `dS`, and `_S15Bound`s (`#1869-2`, `#1881-2`, `#1930-3`)."""
    is_shallow = (orig_buffers_id != 0 and hasattr(y, "_buffers") and id(y._buffers) == orig_buffers_id) or any(
        isinstance(getattr(y, bk, None), _S15Bound) and getattr(y, bk)._owner_ref() is not y
        for bk in ("_s15_generic_bound", "_s15_asym_bound", "_s15_rep_bound", "_s15_red_bound")
    )
    if is_shallow:
        if hasattr(y, "_modules"):
            y._modules = collections.OrderedDict(y._modules)
        if hasattr(y, "_parameters"):
            y._parameters = collections.OrderedDict(y._parameters)
        if hasattr(y, "_buffers"):
            new_bufs: collections.OrderedDict[str, Any] = collections.OrderedDict(y._buffers)
            r_old = new_bufs.get("_s15_fp8_sdpa_amax_ring", None)
            if isinstance(r_old, torch.Tensor):
                new_bufs["_s15_fp8_sdpa_amax_ring"] = _s15_clone_ring_with_side_state(r_old)
            y._buffers = new_bufs
        if hasattr(y, "_non_persistent_buffers_set"):
            y._non_persistent_buffers_set = set(y._non_persistent_buffers_set)
        if isinstance(y.__dict__.get("_s15_fp8_sdpa_amax_ring"), torch.Tensor):
            y.__dict__["_s15_fp8_sdpa_amax_ring"] = _s15_clone_ring_with_side_state(y.__dict__["_s15_fp8_sdpa_amax_ring"])
        if isinstance(getattr(y, "_orig_s15_saved_attrs", None), dict):
            y._orig_s15_saved_attrs = dict(y._orig_s15_saved_attrs)
        _s15_retarget_module_bounds_inplace(y, y, register_dp_owners=None)
    return is_shallow


def _s15_finalize_copied_module(
    y: nn.Module,
    orig_buffers_id: int,
    ring_side_meta: tuple[bool, int, int, tuple[int, ...] | None] | None,
) -> None:
    if not _s15_isolate_shallow_copied_module(y, orig_buffers_id):
        if hasattr(y, "_buffers") and isinstance(y._buffers, _S15ReplicaBufferDict):
            y._buffers = collections.OrderedDict(y._buffers)
        _s15_restore_deserialized_ring_side_state(y, ring_side_meta)
    if getattr(y, "_s15_generic_patched", False) or getattr(y, "_s15_asym_patched", False):
        _s15_register_subclass_copy_owner(y)


def _s15_restore_deserialized_ring_side_state(
    y: nn.Module, ring_side_meta: tuple[bool, int, int, tuple[int, ...] | None] | None
) -> None:
    """Restore `_S15_RING_SEEDED_MASK` & `_S15_DS_RINGS` on `deepcopy` / `pickle` (`#1886-3a`)."""
    if ring_side_meta is None:
        return
    r_new = getattr(y, "_s15_fp8_sdpa_amax_ring", None)
    if not isinstance(r_new, torch.Tensor) or _s15_is_fake_or_meta(r_new):
        return
    nk = _s15_ring_key(r_new)
    _s15_attach_ring_finalizer(r_new, nk)
    has_mask, seeded_mask, pend_mask, ds_vals = ring_side_meta
    with torch.inference_mode(False):
        if ds_vals is not None:
            _S15_DS_RINGS[nk] = torch.tensor(list(ds_vals), device=r_new.device, dtype=torch.int32)
        elif not _s15_ring_has_ds(r_new):
            _S15_DS_RINGS[nk] = torch.zeros((S15_RING_SLOTS,), device=r_new.device, dtype=torch.int32)
    if has_mask:
        _S15_RING_SEEDED_MASK[nk] = int(seeded_mask)
        _S15_RING_SEEDED_VERSION[nk] = _s15_safe_ring_version(r_new)
    if pend_mask:
        _S15_RING_PENDING_VERIFY[nk] = int(pend_mask)


def _s15_reconstruct_copied_module(
    rec_fn: Any,
    rec_args: tuple[Any, ...],
    orig_buffers_id: int = 0,
    has_state: bool = True,
    ring_side_meta: tuple[bool, int, int, tuple[int, ...] | None] | None = None,
) -> nn.Module:
    y = rec_fn(*rec_args)
    if not has_state:
        _s15_finalize_copied_module(y, orig_buffers_id, ring_side_meta)
        return y

    def _post_setstate(state: Any) -> None:
        y.__dict__.pop("__setstate__", None)
        if hasattr(type(y), "__setstate__"):
            type(y).__setstate__(y, state)
        elif isinstance(state, dict):
            y.__dict__.update(state)
        _s15_finalize_copied_module(y, orig_buffers_id, ring_side_meta)

    y.__dict__["__setstate__"] = _post_setstate
    return y


def _s15_reduce_ex_for_copy(self: nn.Module, proto: int = 4) -> Any:
    """Support shallow `copy.copy(mod)` + `deepcopy`/`pickle` warm ring side-state (`#1869-2`, `#1881-2`, `#1886-3a`)."""
    ring_side_meta: tuple[bool, int, int, tuple[int, ...] | None] | None = None
    r_cur = getattr(self, "_s15_fp8_sdpa_amax_ring", None)
    if isinstance(r_cur, torch.Tensor) and not _s15_is_fake_or_meta(r_cur):
        rk = _s15_ring_key(r_cur)
        ds_cur = _S15_DS_RINGS.get(rk)
        ds_vals = (
            tuple(int(v) for v in ds_cur.detach().cpu().tolist())
            if (isinstance(ds_cur, torch.Tensor) and not _s15_is_fake_or_meta(ds_cur))
            else None
        )
        ring_side_meta = (
            rk in _S15_RING_SEEDED_MASK,
            int(_S15_RING_SEEDED_MASK.get(rk, 0)),
            int(_S15_RING_PENDING_VERIFY.get(rk, 0)),
            ds_vals,
        )
    orig_red = getattr(self, "_orig_s15_reduce_ex", None)
    rv = orig_red(proto) if orig_red is not None else object.__reduce_ex__(self, proto)
    if isinstance(rv, tuple) and len(rv) >= 2:
        has_state = len(rv) >= 3 and rv[2] is not None
        buf_id = id(self._buffers) if hasattr(self, "_buffers") else 0
        return (_s15_reconstruct_copied_module, (rv[0], rv[1], buf_id, has_state, ring_side_meta), *rv[2:])
    return rv


import copy as _py_copy

# cls_m -> [dispatch_fn, prev_dispatch_fn, dict[int, weakref.ref[nn.Module]]]
_S15_SUBCLASS_COPY_HOOKS: dict[type, list[Any]] = {}


def _s15_has_custom_copy_method(mod: nn.Module) -> bool:
    cls_m = type(mod)
    if cls_m in _py_copy._copy_dispatch:  # type: ignore[attr-defined]
        return True
    for cls_anc in cls_m.__mro__:
        if cls_anc is nn.Module or cls_anc is object:
            break
        if "__copy__" in cls_anc.__dict__:
            return True
    return False


def _s15_prune_subclass_copy_hook(cls_m: type, drop_oid: int = 0) -> None:
    ent = _S15_SUBCLASS_COPY_HOOKS.get(cls_m)
    if ent is None:
        return
    disp_fn, prev_disp, owners = ent
    if drop_oid:
        owners.pop(drop_oid, None)
    for k_id, wref in list(owners.items()):
        m_live = wref()
        if m_live is None or not (
            getattr(m_live, "_s15_generic_patched", False) or getattr(m_live, "_s15_asym_patched", False)
        ):
            owners.pop(k_id, None)
    if not owners:
        _S15_SUBCLASS_COPY_HOOKS.pop(cls_m, None)
        if _py_copy._copy_dispatch.get(cls_m) is disp_fn:  # type: ignore[attr-defined]
            if prev_disp is not None:
                _py_copy._copy_dispatch[cls_m] = prev_disp  # type: ignore[attr-defined]
            else:
                _py_copy._copy_dispatch.pop(cls_m, None)  # type: ignore[attr-defined]


def _s15_register_subclass_copy_owner(mod: nn.Module) -> None:
    if not _s15_has_custom_copy_method(mod):
        return
    cls_m = type(mod)
    ent = _S15_SUBCLASS_COPY_HOOKS.get(cls_m)
    if ent is None or _py_copy._copy_dispatch.get(cls_m) is not ent[0]:  # type: ignore[attr-defined]
        prev_disp = _py_copy._copy_dispatch.get(cls_m)  # type: ignore[attr-defined]
        owners_new: dict[int, weakref.ref[nn.Module]] = ent[2] if ent is not None else {}

        def _s15_dispatch_copy(
            x: Any,
            _prev: Any = prev_disp,
            _owners: dict[int, weakref.ref[nn.Module]] = owners_new,
        ) -> Any:
            buf_id = id(x._buffers) if hasattr(x, "_buffers") else 0
            if _prev is not None:
                y = _prev(x)
            else:
                copier = getattr(type(x), "__copy__", None)
                if copier is not None:
                    y = copier(x)
                else:
                    rv = x.__reduce_ex__(4)
                    y = _py_copy._reconstruct(x, None, *rv) if isinstance(rv, tuple) else x  # type: ignore[attr-defined]
            if (
                isinstance(y, nn.Module)
                and id(x) in _owners
                and (getattr(x, "_s15_generic_patched", False) or getattr(x, "_s15_asym_patched", False))
            ):
                _s15_isolate_shallow_copied_module(y, buf_id)
                _s15_register_subclass_copy_owner(y)
            return y

        _py_copy._copy_dispatch[cls_m] = _s15_dispatch_copy  # type: ignore[attr-defined]
        ent = [_s15_dispatch_copy, prev_disp, owners_new]
        _S15_SUBCLASS_COPY_HOOKS[cls_m] = ent

    oid = id(mod)
    if oid not in ent[2]:
        try:
            ent[2][oid] = weakref.ref(mod)
            weakref.finalize(mod, _s15_prune_subclass_copy_hook, cls_m, oid)
        except TypeError:
            pass


def _s15_unregister_subclass_copy_owner(mod: nn.Module) -> None:
    cls_m = type(mod)
    if cls_m in _S15_SUBCLASS_COPY_HOOKS:
        _s15_prune_subclass_copy_hook(cls_m, id(mod))


def _s15_replicate_for_data_parallel(self: nn.Module) -> nn.Module:
    """Retarget `_S15Bound` & `_S15ClassMethodRef` owners + isolate Replica-0 `amax_ring` (`#1733-6`, `#1748`, `#1869-1`)."""
    orig_rep = getattr(self, "_orig_s15_replicate", None)
    replica = (
        orig_rep()
        if orig_rep is not None
        else nn.Module._replicate_for_data_parallel(self)
    )
    new_bufs = _S15ReplicaBufferDict()
    for bk, bv in replica._buffers.items():
        if bk == "_s15_fp8_sdpa_amax_ring" and isinstance(bv, torch.Tensor):
            collections.OrderedDict.__setitem__(new_bufs, bk, _s15_clone_ring_with_side_state(bv))
        else:
            collections.OrderedDict.__setitem__(new_bufs, bk, bv)
    replica._buffers = new_bufs
    sid = _s15_register_replica_owner_cleanup(self)
    rid = _s15_register_replica_owner_cleanup(replica)
    root_ref = _S15_REPLICA_ROOT.get(sid)
    root = root_ref() if root_ref is not None else self
    if root is not None:
        _S15_REPLICA_ROOT[rid] = weakref.ref(root)
    owner_ids = [sid] if (root is None or root is self) else [sid, _s15_register_replica_owner_cleanup(root)]
    _s15_retarget_module_bounds_inplace(replica, self, register_dp_owners=owner_ids)
    _s15_register_subclass_copy_owner(replica)
    return replica


def _unwrap_s15_root_module(model: nn.Module) -> nn.Module:
    """Unwrap `OptimizedModule` (`_orig_mod`) and `DDP`/`DataParallel` without skipping user `.module` children (`[P2-2]`)."""
    raw: Any = model
    while True:
        if hasattr(raw, "_orig_mod") and isinstance(raw._orig_mod, nn.Module):
            raw = raw._orig_mod
        elif isinstance(raw, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
            raw = raw.module
        elif not isinstance(raw, nn.Module) and hasattr(raw, "module") and isinstance(raw.module, nn.Module):
            raw = raw.module
        else:
            break
    return raw


def _s15_walk_modules(root: nn.Module) -> list[nn.Module]:
    """`id()`-visited DFS over `nn.Module._modules` so unhashable `nn.Module` (`__hash__ = None`) never raises (`#1712-6`)."""
    out: list[nn.Module] = []
    visited: set[int] = set()
    stack: list[nn.Module] = [root]
    while stack:
        m = stack.pop()
        mid = id(m)
        if mid in visited:
            continue
        visited.add(mid)
        out.append(m)
        children = list(getattr(m, "_modules", {}).values())
        for ch in reversed(children):
            if isinstance(ch, nn.Module):
                stack.append(ch)
    return out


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
    """Patch all eligible `FlashAttention3D` modules with `S15` Fused QKV-Prep -> Direct `cuDNN 9.26` FP8 SDPA."""
    raw = _unwrap_s15_root_module(model)

    ls_frozen = frozenset(int(x) for x in static_train_ls)
    kv_frozen = frozenset(int(x) for x in static_kv_ls)
    hr = tuple(float(h) for h in headrooms)
    if len(hr) != S15_RING_NUM_SITES or not all(math.isfinite(h) and h > 0.0 for h in hr):
        raise ValueError(f"Expected {S15_RING_NUM_SITES} positive finite S15 headrooms, got {hr}")

    patched = 0
    asym_patched = 0
    seen: set[int] = set()
    for mod in _s15_walk_modules(raw):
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
        # #1869-3: Re-root independently patched replicas (`patch_fa3d_fused_fp8_sdpa(rep1)`) out of ancestor DP lists!
        _S15_REPLICA_ROOT.pop(oid, None)
        for anc_id in list(_S15_REPLICA_BOUNDS.keys()):
            if anc_id != oid:
                _S15_REPLICA_BOUNDS[anc_id] = [
                    r for r in _S15_REPLICA_BOUNDS[anc_id]
                    if (b_live := r()) is not None and b_live._owner_ref() is not orig
                ]
        if not hasattr(orig, "_orig_s15_saved_attrs"):
            orig._orig_s15_saved_attrs = {  # type: ignore[attr-defined]
                a: (orig.__dict__[a] if a in orig.__dict__ else _S15_ATTR_MISSING)
                for a in _S15_MANAGED_ATTRS
            }
            had_prev_ring = "_s15_fp8_sdpa_amax_ring" in orig._buffers
            orig._orig_s15_had_ring = had_prev_ring  # type: ignore[attr-defined]
            orig._orig_s15_prev_ring_persistent = (  # type: ignore[attr-defined]
                "_s15_fp8_sdpa_amax_ring" not in getattr(orig, "_non_persistent_buffers_set", set())
            )
            # #1886-3c + #1910-3c: Pop caller's pre-existing `_s15_fp8_sdpa_amax_ring` from both `_buffers` and `__dict__`!
            orig._orig_s15_prev_ring = orig._buffers.pop("_s15_fp8_sdpa_amax_ring", None)  # type: ignore[attr-defined]
            if hasattr(orig, "_non_persistent_buffers_set"):
                orig._non_persistent_buffers_set.discard("_s15_fp8_sdpa_amax_ring")
            orig._orig_s15_had_ring_attr = "_s15_fp8_sdpa_amax_ring" in orig.__dict__  # type: ignore[attr-defined]
            orig._orig_s15_prev_ring_attr = orig.__dict__.pop("_s15_fp8_sdpa_amax_ring", None)  # type: ignore[attr-defined]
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
            t_ref = next(orig.parameters(), None)
            if t_ref is None:
                t_ref = next(orig.buffers(), None)
            dev = t_ref.device if t_ref is not None else torch.device("cpu")
            _s15_get_or_init_ring(orig, dev)

        if isinstance(orig, FusedAsymKVFlashAttention3D):
            asym_b = getattr(orig, "_s15_asym_bound", None)
            asym_live = (
                bool(getattr(orig, "_s15_asym_patched", False))
                and isinstance(asym_b, _S15Bound)
                and asym_b._owner_ref() is orig
                and asym_b._active
                and orig.__dict__.get("_forward_from_asym_qkv") is asym_b
            )
            if not asym_live:
                if isinstance(asym_b, _S15Bound) and asym_b._owner_ref() is orig and asym_b._active:
                    asym_b._disarm(getattr(orig, "_orig_s15_forward_from_asym_qkv", _S15ClassMethodRef(orig, "_forward_from_asym_qkv")))
                saved_asym = _s15_save_method(orig, "_forward_from_asym_qkv")
                new_asym_b = _S15Bound(_s15_asym_forward_from_qkv, orig, fallback=saved_asym)
                orig._orig_s15_forward_from_asym_qkv = saved_asym  # type: ignore[attr-defined]
                orig._s15_asym_bound = new_asym_b  # type: ignore[attr-defined]
                orig._forward_from_asym_qkv = new_asym_b  # type: ignore[method-assign]
                orig._s15_asym_patched = True  # type: ignore[attr-defined]
            asym_patched += 1

        gen_b = getattr(orig, "_s15_generic_bound", None)
        gen_live = (
            bool(getattr(orig, "_s15_generic_patched", False))
            and isinstance(gen_b, _S15Bound)
            and gen_b._owner_ref() is orig
            and gen_b._active
            and orig.__dict__.get("_forward_from_qkv") is gen_b
        )
        if not gen_live:
            if isinstance(gen_b, _S15Bound) and gen_b._owner_ref() is orig and gen_b._active:
                gen_b._disarm(getattr(orig, "_orig_s15_forward_from_qkv", _S15ClassMethodRef(orig, "_forward_from_qkv")))
            saved_gen = _s15_save_method(orig, "_forward_from_qkv")
            new_gen_b = _S15Bound(_s15_generic_forward_from_qkv, orig, fallback=saved_gen)
            orig._orig_s15_forward_from_qkv = saved_gen  # type: ignore[attr-defined]
            orig._s15_generic_bound = new_gen_b  # type: ignore[attr-defined]
            orig._forward_from_qkv = new_gen_b  # type: ignore[method-assign]
            orig._s15_generic_patched = True  # type: ignore[attr-defined]

        rep_b = getattr(orig, "_s15_rep_bound", None)
        rep_live = (
            bool(getattr(orig, "_s15_rep_patched", False))
            and isinstance(rep_b, _S15Bound)
            and rep_b._owner_ref() is orig
            and rep_b._active
            and orig.__dict__.get("_replicate_for_data_parallel") is rep_b
        )
        if not rep_live:
            if isinstance(rep_b, _S15Bound) and rep_b._owner_ref() is orig and rep_b._active:
                rep_b._disarm(getattr(orig, "_orig_s15_replicate", _S15ClassMethodRef(orig, "_replicate_for_data_parallel")))
            saved_rep = _s15_save_method(orig, "_replicate_for_data_parallel")
            new_rep_b = _S15Bound(_s15_replicate_for_data_parallel, orig, fallback=saved_rep)
            orig._orig_s15_replicate = saved_rep  # type: ignore[attr-defined]
            orig._s15_rep_bound = new_rep_b  # type: ignore[attr-defined]
            orig._replicate_for_data_parallel = new_rep_b  # type: ignore[method-assign]
            orig._s15_rep_patched = True  # type: ignore[attr-defined]

        red_b = getattr(orig, "_s15_red_bound", None)
        red_live = (
            bool(getattr(orig, "_s15_red_patched", False))
            and isinstance(red_b, _S15Bound)
            and red_b._owner_ref() is orig
            and red_b._active
            and orig.__dict__.get("__reduce_ex__") is red_b
        )
        if not red_live:
            if isinstance(red_b, _S15Bound) and red_b._owner_ref() is orig and red_b._active:
                red_b._disarm(getattr(orig, "_orig_s15_reduce_ex", _S15ClassMethodRef(orig, "__reduce_ex__")))
            saved_red = _s15_save_method(orig, "__reduce_ex__")
            new_red_b = _S15Bound(_s15_reduce_ex_for_copy, orig, fallback=saved_red)
            orig._orig_s15_reduce_ex = saved_red  # type: ignore[attr-defined]
            orig._s15_red_bound = new_red_b  # type: ignore[attr-defined]
            orig.__reduce_ex__ = new_red_b  # type: ignore[method-assign]
            orig._s15_red_patched = True  # type: ignore[attr-defined]

        _s15_register_subclass_copy_owner(orig)

        patched += 1

    return {"patched": patched, "asym_patched": asym_patched}


def _s15_owns_delayed_amax_ring(mod: nn.Module) -> bool:
    """Return True iff `mod` is S15-patched with `use_delayed_amax=True` (`#1886-3c`, `#1917-2`)."""
    return bool(getattr(mod, "_s15_use_delayed_amax", False)) and (
        bool(getattr(mod, "_s15_generic_patched", False))
        or bool(getattr(mod, "_s15_asym_patched", False))
    )


def set_s15_fp8_sdpa_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle `S15` fused FP8 SDPA on/off (e.g. Step-90% BF16 cooldown); auto-resets rings on re-enable."""
    raw = _unwrap_s15_root_module(model)
    count = 0
    en = bool(enabled)
    seen: set[int] = set()
    for mod in _s15_walk_modules(raw):
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        if hasattr(orig, "s15_fp8_sdpa_active"):
            was_en = bool(getattr(orig, "s15_fp8_sdpa_active", True))
            if en and (not was_en) and _s15_owns_delayed_amax_ring(orig):
                ring = getattr(orig, "_s15_fp8_sdpa_amax_ring", None)
                if isinstance(ring, torch.Tensor):
                    reset_s15_amax_ring(ring)
            orig.s15_fp8_sdpa_active = en  # type: ignore[attr-defined]
            if hasattr(orig, "_orig_s15_use_fp8_sdpa"):
                orig.use_fp8_sdpa = True if en else bool(orig._orig_s15_use_fp8_sdpa)  # type: ignore[attr-defined]
            count += 1
    return count


def reset_s15_amax_rings(model: nn.Module) -> int:
    """Reset all `S15` `amax_ring` buffers (e.g. on ProgRes resolution switch or checkpoint reload)."""
    raw = _unwrap_s15_root_module(model)
    count = 0
    seen: set[int] = set()
    for mod in _s15_walk_modules(raw):
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        if not _s15_owns_delayed_amax_ring(orig):
            continue
        ring = getattr(orig, "_s15_fp8_sdpa_amax_ring", None)
        if isinstance(ring, torch.Tensor):
            reset_s15_amax_ring(ring)
            count += 1
    return count


def unpatch_fa3d_fused_fp8_sdpa(model: nn.Module) -> dict[str, int]:
    """Cleanly restore all `S15`-patched `FlashAttention3D` modules and drop non-persistent ring buffers."""
    raw = _unwrap_s15_root_module(model)

    restored = 0
    seen: set[int] = set()
    for mod in _s15_walk_modules(raw):
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        touched = False
        asym_b_cur = getattr(orig, "_s15_asym_bound", None)
        if getattr(orig, "_s15_asym_patched", False) or (
            isinstance(asym_b_cur, _S15Bound) and orig.__dict__.get("_forward_from_asym_qkv") is asym_b_cur
        ):
            was_asym_patched = bool(getattr(orig, "_s15_asym_patched", False))
            saved_asym_fn = getattr(orig, "_orig_s15_forward_from_asym_qkv", _S15ClassMethodRef(orig, "_forward_from_asym_qkv"))
            owns_asym_slot = orig.__dict__.get("_forward_from_asym_qkv") is asym_b_cur
            _s15_restore_method(orig, "_forward_from_asym_qkv", saved_asym_fn, asym_b_cur)
            if owns_asym_slot or asym_b_cur is None:
                for k_del in ("_orig_s15_forward_from_asym_qkv", "_s15_asym_bound", "_s15_asym_patched"):
                    if k_del in orig.__dict__:
                        delattr(orig, k_del)
            else:
                # #1672-6d: Foreign wrapper still sits on `_forward_from_asym_qkv` -> disarm S15, keep `_orig_s15_*` alive!
                orig._s15_asym_patched = False  # type: ignore[attr-defined]
            touched = touched or was_asym_patched or owns_asym_slot

        gen_b_cur = getattr(orig, "_s15_generic_bound", None)
        if getattr(orig, "_s15_generic_patched", False) or (
            isinstance(gen_b_cur, _S15Bound) and orig.__dict__.get("_forward_from_qkv") is gen_b_cur
        ):
            was_gen_patched = bool(getattr(orig, "_s15_generic_patched", False))
            saved_gen_fn = getattr(orig, "_orig_s15_forward_from_qkv", _S15ClassMethodRef(orig, "_forward_from_qkv"))
            owns_gen_slot = orig.__dict__.get("_forward_from_qkv") is gen_b_cur
            _s15_restore_method(orig, "_forward_from_qkv", saved_gen_fn, gen_b_cur)
            if owns_gen_slot or gen_b_cur is None:
                for k_del in ("_orig_s15_forward_from_qkv", "_s15_generic_bound", "_s15_generic_patched"):
                    if k_del in orig.__dict__:
                        delattr(orig, k_del)
            else:
                # #1672-6d: Foreign wrapper still sits on `_forward_from_qkv` -> disarm S15, keep `_orig_s15_*` alive!
                orig._s15_generic_patched = False  # type: ignore[attr-defined]
            touched = touched or was_gen_patched or owns_gen_slot

        rep_b_cur = getattr(orig, "_s15_rep_bound", None)
        if getattr(orig, "_s15_rep_patched", False) or (
            isinstance(rep_b_cur, _S15Bound) and orig.__dict__.get("_replicate_for_data_parallel") is rep_b_cur
        ):
            saved_rep_fn = getattr(orig, "_orig_s15_replicate", _S15ClassMethodRef(orig, "_replicate_for_data_parallel"))
            owns_rep_slot = orig.__dict__.get("_replicate_for_data_parallel") is rep_b_cur
            _s15_restore_method(orig, "_replicate_for_data_parallel", saved_rep_fn, rep_b_cur)
            if owns_rep_slot or rep_b_cur is None:
                for k_del in ("_orig_s15_replicate", "_s15_rep_bound", "_s15_rep_patched"):
                    if k_del in orig.__dict__:
                        delattr(orig, k_del)
            else:
                orig._s15_rep_patched = False  # type: ignore[attr-defined]

        red_b_cur = getattr(orig, "_s15_red_bound", None)
        if getattr(orig, "_s15_red_patched", False) or (
            isinstance(red_b_cur, _S15Bound) and orig.__dict__.get("__reduce_ex__") is red_b_cur
        ):
            saved_red_fn = getattr(orig, "_orig_s15_reduce_ex", _S15ClassMethodRef(orig, "__reduce_ex__"))
            owns_red_slot = orig.__dict__.get("__reduce_ex__") is red_b_cur
            _s15_restore_method(orig, "__reduce_ex__", saved_red_fn, red_b_cur)
            if owns_red_slot or red_b_cur is None:
                for k_del in ("_orig_s15_reduce_ex", "_s15_red_bound", "_s15_red_patched"):
                    if k_del in orig.__dict__:
                        delattr(orig, k_del)
            else:
                orig._s15_red_patched = False  # type: ignore[attr-defined]

        if isinstance(orig._buffers, _S15ReplicaBufferDict):
            orig._buffers = collections.OrderedDict(orig._buffers)

        if touched:
            for rb_ref in _S15_REPLICA_BOUNDS.pop(oid, ()):
                rb = rb_ref()
                if rb is not None:
                    rb._active = False
                    rep_mod = rb._owner_ref()
                    if rep_mod is not None and rep_mod is not orig:
                        rep_mod.s15_fp8_sdpa_active = False  # type: ignore[attr-defined]
                        rep_mod._s15_generic_patched = False  # type: ignore[attr-defined]
                        rep_mod._s15_asym_patched = False  # type: ignore[attr-defined]
                        if hasattr(rep_mod, "_orig_s15_use_fp8_sdpa"):
                            rep_mod.use_fp8_sdpa = rep_mod._orig_s15_use_fp8_sdpa  # type: ignore[attr-defined]
                        _s15_unregister_subclass_copy_owner(rep_mod)

        if touched and ("_orig_s15_saved_attrs" in orig.__dict__ or "_orig_s15_use_fp8_sdpa" in orig.__dict__ or "_s15_fp8_sdpa_amax_ring" in orig._buffers):
            if hasattr(orig, "_orig_s15_use_fp8_sdpa"):
                orig.use_fp8_sdpa = orig._orig_s15_use_fp8_sdpa
                delattr(orig, "_orig_s15_use_fp8_sdpa")
            ring = orig._buffers.pop("_s15_fp8_sdpa_amax_ring", None)
            ring_d = orig.__dict__.pop("_s15_fp8_sdpa_amax_ring", None)
            if hasattr(orig, "_non_persistent_buffers_set"):
                orig._non_persistent_buffers_set.discard("_s15_fp8_sdpa_amax_ring")
            for r_clean in (ring, ring_d):
                if isinstance(r_clean, torch.Tensor) and not _s15_is_fake_or_meta(r_clean):
                    rkey = _s15_ring_key(r_clean)
                    _S15_RING_SEEDED_MASK.pop(rkey, None)
                    _S15_RING_SEEDED_VERSION.pop(rkey, None)
                    _S15_RING_PENDING_VERIFY.pop(rkey, None)
                    _S15_RING_SPANS.pop(rkey, None)
                    _S15_DS_RINGS.pop(rkey, None)
            if getattr(orig, "_orig_s15_had_ring", False):
                orig.register_buffer(
                    "_s15_fp8_sdpa_amax_ring",
                    getattr(orig, "_orig_s15_prev_ring", None),
                    persistent=bool(getattr(orig, "_orig_s15_prev_ring_persistent", True)),
                )
            if getattr(orig, "_orig_s15_had_ring_attr", False):
                orig.__dict__["_s15_fp8_sdpa_amax_ring"] = getattr(orig, "_orig_s15_prev_ring_attr", None)
            saved_attrs = getattr(orig, "_orig_s15_saved_attrs", None)
            for attr in _S15_MANAGED_ATTRS:
                prev_val = saved_attrs.get(attr, _S15_ATTR_MISSING) if isinstance(saved_attrs, dict) else _S15_ATTR_MISSING
                if prev_val is _S15_ATTR_MISSING:
                    if attr in orig.__dict__:
                        delattr(orig, attr)
                else:
                    setattr(orig, attr, prev_val)
            for meta_attr in (
                "_orig_s15_saved_attrs",
                "_orig_s15_had_ring",
                "_orig_s15_prev_ring",
                "_orig_s15_prev_ring_persistent",
                "_orig_s15_had_ring_attr",
                "_orig_s15_prev_ring_attr",
            ):
                if meta_attr in orig.__dict__:
                    delattr(orig, meta_attr)
            _s15_unregister_subclass_copy_owner(orig)
            restored += 1
        elif touched:
            _s15_unregister_subclass_copy_owner(orig)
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
