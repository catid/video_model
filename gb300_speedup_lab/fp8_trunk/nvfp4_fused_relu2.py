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

import contextlib
import dis
import inspect
import itertools
import math
import opcode
import sys
import weakref
from typing import Any

import torch
import torch.fx as _torch_fx
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as _torch_ckpt
from torch.utils import _python_dispatch as _torch_py_disp
from torch._higher_order_ops.effects import _EffectType, _register_effectful_op
from torch._library.custom_ops import CustomOpDef

from second_opt.vos.fp8_linear import _ceil_div, _pad_up
from second_opt.vos.models import VOSHybridBlock, VOSMLP, _drop_path

try:
    from second_opt.vos import nvfp4_mlp as _native_nvfp4_mod
except Exception:  # pragma: no cover
    _native_nvfp4_mod = None  # type: ignore[assignment]

from .asymkv_fused_mxfp8 import FusedAsymKVFlashAttention3D, FusedAsymKVHybridBlock
from .fused_relu2_mxfp8 import _has_module_hooks, fused_relu2_mxfp8_mlp
from .fused_rmsnorm_qkv_mxfp8 import (
    FusedRMSNormMXFP8HybridBlock,
    _finalize_oob_fake_out_m1,
    _find_oob_initialized_cuda_fake_m1,
    _has_oob_initialized_cuda_fake_m1,
    _make_oob_fake_out_m1,
    _prep_fake_grad_arg_m1,
    _resolve_cuda_compute_dtype,
    _rmsnorm_bwd_multi_v1,
    _split_autograd_proxy_m1,
)
from .nvfp4_fused_rmsnorm import FusedNorm2NVFP4HybridBlock, _fused_rmsnorm_nvfp4_quant_v1
from .nvfp4_mlp import (
    NVFP4_MAX_PRODUCT,
    NVFP4ReLU2MLP,
    _ceil_e4m3_torch,
    _is_blackwell_cuda,
    _lab_advance_gpu_sr_seed,
    _lab_gpu_sr_seed_buf,
    _lab_is_capturing,
    _maybe_advance_gpu_sr_seed_in_capture,
    reset_lab_gpu_sr_seed_bufs,
    _nvfp4_scaled_mm,
    _quantize_e2m1_rtn_pytorch,
    _quantize_e2m1_sr_pytorch,
    _to_blocked_e4m3_reference,
    dequantize_nvfp4_reference,
    get_rht16_matrix,
    get_rht64_block_diag_bf16,
)

_HAS_UPSTREAM_GPU_SR_SEED: bool = callable(getattr(_native_nvfp4_mod, "_get_gpu_sr_seed_buf", None))

try:
    import triton
    import triton.language as tl
    from .nvfp4_mlp import _e4m3_ceil, _nvfp4_fused_amax_kernel, _quant_e2m1_pack64_u16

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
# IEEE-754 `-0.0f` as signed int32: `!= 0` (marks site seeded in tensor storage across AOT auto_functionalize
# copybacks & 4-step all-zero aging, #1615-B1-2d / #1672-P2) while bitcasting to `-0.0f` (`amax_raw > 0.0` is False ->
# `s_glob = 1/6`, bit-identical to `+0.0f` on all-zero tensors!).
_RING_ZERO_SEEDED_SENTINEL: int = -2147483648

# Weakref-backed live handle tables (#1672-1 / #1672-2): allow `_EffectType.ORDERED` (`CheckpointPolicy.MUST_SAVE`)
# planners & pure recomputable `*_exec_v1` custom ops to keep `amax_ring._version == 0` and `sr_seed_buf._version == 0`
# across 2+ compiled/checkpointed forwards sharing one ring/seed buffer while remaining 100% `opcheck` clean.
_W6_HANDLE_GEN = itertools.count(1)
_W6_KEY_TO_RING_HID: dict[_RingKey, int] = {}
_W6_LIVE_RINGS: dict[int, tuple[weakref.ReferenceType[torch.Tensor], int, tuple[int, ...], tuple[int, ...]]] = {}
_W6_KEY_TO_SEED_HID: dict[_RingKey, int] = {}
_W6_LIVE_SEED_BUFS: dict[int, tuple[weakref.ReferenceType[torch.Tensor], int, tuple[int, ...], tuple[int, ...]]] = {}

# Per-allocated `seed_pkt` / `tok` storage metadata (`[rid, sid, use_exact, write_ring, exec_count]`), keyed directly
# by `pkt.untyped_storage()` via `WeakKeyDictionary` (#1704-3: survives `SavedVariable` unpack, auto-freed on storage
# GC, 0 `data_ptr()` reuse collisions, 0 leaks, 0 GPU->CPU syncs!).
_W6_PKT_PLAN_META: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()


def _sym_pad_up(n: Any, mult: int) -> Any:
    return n + ((-n) % mult)


def _sym_ceil_div(n: Any, d: int) -> Any:
    return (n + (d - 1)) // d


def _narrow_rows_owned(t: torch.Tensor, m: Any) -> torch.Tensor:
    """Narrow leading row dim to `m`; clone when tracing so AOT `collect_metadata_analysis` never guards `m == R_pad`."""
    out = t.narrow(0, 0, m)
    return out.clone() if torch.compiler.is_compiling() else out


def _narrow_2d_owned(t: torch.Tensor, m: Any, n: Any) -> torch.Tensor:
    """Narrow 2D GEMM output to `[m, n]`, handling non-mult-64 `w2` output widths (`#1790-6a`)."""
    if t.shape[1] != n:
        return t.narrow(0, 0, m).narrow(1, 0, n).contiguous()
    return _narrow_rows_owned(t, m)


def _walk_modules_by_id(root: nn.Module):
    """Yield every module in `root`'s subtree using `id()` deduplication (safe for `__hash__ = None`; `#1787-5`)."""
    seen: set[int] = set()
    stack: list[nn.Module] = [root]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen:
            continue
        seen.add(cid)
        yield cur
        sub_mods = getattr(cur, "_modules", None)
        if sub_mods:
            children = [m for m in sub_mods.values() if isinstance(m, nn.Module)]
            for ch in reversed(children):
                stack.append(ch)


@contextlib.contextmanager
def _preserve_vc_safe(t: torch.Tensor):
    """Mutate `t` in place without bumping `_version` on normal tensors OR crashing on `inference_mode()` tensors (`#1790-4d`)."""
    if (not torch.compiler.is_compiling()) and t.is_inference():
        with torch.inference_mode(True):
            yield
    else:
        with torch.inference_mode(False):
            with torch.autograd._unsafe_preserve_version_counter(t):
                yield


def _unwrap_root_wrapper(model: nn.Module) -> nn.Module:
    """Unwrap recognized wrapper containers (`DDP`, `DataParallel`, `FSDP`, `OptimizedModule`) ONLY — never an ordinary
    child attribute named `.module` (`#1672-6b`)."""
    raw: nn.Module = model
    while True:
        if hasattr(raw, "_orig_mod") and isinstance(getattr(raw, "_orig_mod"), nn.Module):
            raw = getattr(raw, "_orig_mod")
        elif isinstance(raw, (nn.parallel.DistributedDataParallel, nn.DataParallel)):
            raw = raw.module
        elif hasattr(raw, "_fsdp_wrapped_module") and isinstance(getattr(raw, "_fsdp_wrapped_module"), nn.Module):
            raw = getattr(raw, "_fsdp_wrapped_module")
        else:
            break
    return raw


def _w6_has_global_module_hooks() -> bool:
    """True iff any PyTorch global `nn.Module` forward/backward hook is registered (`#1672-6c`)."""
    mod_ns = nn.modules.module
    return bool(
        getattr(mod_ns, "_global_forward_pre_hooks", None)
        or getattr(mod_ns, "_global_forward_hooks", None)
        or getattr(mod_ns, "_global_backward_pre_hooks", None)
        or getattr(mod_ns, "_global_backward_hooks", None)
    )


def _w6_has_any_hooks(mod: nn.Module | None) -> bool:
    """True iff `mod` has local OR global `nn.Module` forward/backward hooks."""
    if mod is None:
        return False
    return bool(_has_module_hooks(mod) or _w6_has_global_module_hooks())


def _ring_key(amax_ring: torch.Tensor) -> _RingKey:
    elem_sz = int(amax_ring.element_size())
    s_off = int(amax_ring.storage_offset())
    base_ptr = int(amax_ring.data_ptr()) - s_off * elem_sz
    rem = (
        (s_off % NVFP4_RING_SLOTS)
        if (amax_ring.ndim == 2 and amax_ring.shape[1] == NVFP4_RING_SLOTS and amax_ring.dtype == torch.int32)
        else 0
    )
    return (amax_ring.device.type, amax_ring.device.index, base_ptr + rem * elem_sz)


def _ring_ver_safe(t: torch.Tensor) -> int:
    return -1 if t.is_inference() else int(t._version)


_RING_SEEDED_VER: dict[_RingKey, int] = {}
_RING_ROT_EPOCH: dict[_RingKey, int] = {}
_SITE_ROT_EPOCH: dict[tuple[_RingKey, int], int] = {}
_SITE_SEEDED_ROT_EPOCH: dict[tuple[_RingKey, int], int] = {}
_W6_VIEW_TO_RING_HID: dict[tuple[_RingKey, int, tuple[int, ...], tuple[int, ...]], int] = {}
_W6_VIEW_TO_SEED_HID: dict[tuple[_RingKey, int, tuple[int, ...], tuple[int, ...]], int] = {}
_W6_SNAP_HDR_CACHE: dict[tuple[torch.device, int, int], torch.Tensor] = {}


def _bump_ring_rot_epoch(amax_ring: torch.Tensor) -> None:
    if not _is_real_eager_tensor(amax_ring):
        return
    base, off = _resolve_base_ring_and_offset(amax_ring)
    bkey = _ring_key(base)
    _RING_ROT_EPOCH[bkey] = _RING_ROT_EPOCH.get(bkey, 0) + 1
    if amax_ring.ndim == 2 and amax_ring.shape[1] == NVFP4_RING_SLOTS:
        n_s = int(amax_ring.shape[0])
        if amax_ring.device.type == "cpu":
            for s_i in range(n_s):
                if int(amax_ring[s_i, 4].item()) != 0 or int(amax_ring[s_i, 5].item()) != 0:
                    sk = (bkey, off + s_i)
                    _SITE_ROT_EPOCH[sk] = _SITE_ROT_EPOCH.get(sk, 0) + 1
        else:
            smask = _get_live_ring_seeded_mask(base, bkey)
            for s_i in range(n_s):
                if smask & (1 << (off + s_i)):
                    sk = (bkey, off + s_i)
                    _SITE_ROT_EPOCH[sk] = _SITE_ROT_EPOCH.get(sk, 0) + 1


def _bump_expected_ring_ver(amax_ring: torch.Tensor) -> None:
    """Account for PyTorch `ADInplaceOrView` `+1` `_version` bump on return from `mutates_args=('amax_ring',)` custom ops."""
    if not _is_real_eager_tensor(amax_ring):
        return
    base, _ = _resolve_base_ring_and_offset(amax_ring)
    bkey = _ring_key(base)
    if bkey in _RING_SEEDED_VER and not base.is_inference():
        _RING_SEEDED_VER[bkey] = _ring_ver_safe(base) + 1


def _cleanup_ring_key(key: _RingKey, token: object) -> None:
    if _RING_TOKENS.get(key) is token:
        _RING_TOKENS.pop(key, None)
        _RING_SEEDED_MASK.pop(key, None)
        _RING_SEEDED_VER.pop(key, None)
        _RING_ROT_EPOCH.pop(key, None)
        for rk in [k for k in _SITE_ROT_EPOCH if k[0] == key]:
            _SITE_ROT_EPOCH.pop(rk, None)
        for sk in [k for k in _SITE_SEEDED_ROT_EPOCH if k[0] == key]:
            _SITE_SEEDED_ROT_EPOCH.pop(sk, None)
        _RING_FINALIZERS.pop(key, None)
        dead_rids: list[int] = []
        rid0 = _W6_KEY_TO_RING_HID.pop(key, None)
        if rid0 is not None:
            dead_rids.append(rid0)
        for vk in [k for k in _W6_VIEW_TO_RING_HID if k[0] == key]:
            dead_rids.append(_W6_VIEW_TO_RING_HID.pop(vk))
        for rid in dead_rids:
            _W6_LIVE_RINGS.pop(rid, None)
            for hk in [k for k in _W6_SNAP_HDR_CACHE if k[1] == rid]:
                _W6_SNAP_HDR_CACHE.pop(hk, None)
        dead_sids: list[int] = []
        sid = _W6_KEY_TO_SEED_HID.pop(key, None)
        if sid is not None:
            dead_sids.append(sid)
        for svk in [k for k in _W6_VIEW_TO_SEED_HID if k[0] == key]:
            dead_sids.append(_W6_VIEW_TO_SEED_HID.pop(svk))
        for dsid in dead_sids:
            _W6_LIVE_SEED_BUFS.pop(dsid, None)


def _attach_ring_finalizer(amax_ring: torch.Tensor, key: _RingKey) -> None:
    if key not in _RING_FINALIZERS:
        st = amax_ring.untyped_storage()
        token = object()
        _RING_TOKENS[key] = token
        _RING_FINALIZERS[key] = weakref.finalize(st, _cleanup_ring_key, key, token)


_SNAP_BWD_MAGIC: int = -1463173719  # -0x57364257: marks cloned `ring_bwd` header in cols 0..3 (#1790-1c)


def _pkt_owns_full_storage(pkt: torch.Tensor) -> bool:
    if int(pkt.storage_offset()) != 0 or not pkt.is_contiguous():
        return False
    return int(pkt.untyped_storage().nbytes()) == int(pkt.numel()) * int(pkt.element_size())


def _attach_pkt_plan_meta(pkt: torch.Tensor, meta: dict[str, Any]) -> None:
    if not _is_real_eager_tensor(pkt):
        return
    ver = _ring_ver_safe(pkt)
    entry = (ver, meta)
    try:
        pkt._w6_pkt_meta = entry  # type: ignore[attr-defined]
    except Exception:
        pass
    if _pkt_owns_full_storage(pkt):
        _W6_PKT_PLAN_META[pkt.untyped_storage()] = entry


def _get_pkt_plan_meta(pkt: torch.Tensor | None) -> dict[str, Any] | None:
    if pkt is None or not (type(pkt) is torch.Tensor or type(pkt) is nn.Parameter) or torch.compiler.is_compiling() or pkt.is_neg():
        return None
    cur_ver = _ring_ver_safe(pkt)
    if cur_ver >= 0:
        d = getattr(pkt, "__dict__", None)
        if d and "_w6_pkt_meta" in d:
            c_ver, c_meta = d["_w6_pkt_meta"]
            if c_ver == cur_ver:
                return c_meta
    if pkt._base is None and int(pkt.storage_offset()) == 0 and (pkt.device.type, pkt.device.index, int(pkt.data_ptr())) in _RING_TOKENS:
        return None
    if cur_ver >= 0 and _pkt_owns_full_storage(pkt):
        st_entry = _W6_PKT_PLAN_META.get(pkt.untyped_storage())
        if st_entry is not None and st_entry[0] == cur_ver:
            return st_entry[1]
    # #1790-1c / #1852-2a / #1859-2a: if `saved_tensors_hooks` (`t.clone()`, `save_on_cpu()`, shared-slab `slab[slot].copy_(t)`,
    # or reused pool `pool[0].copy_(t)`) moved `ring_bwd` onto user-managed storage, recover `(live_rid, seeded_mask)` directly
    # from `pkt[0, :4]` (`slot 4` untouched!) WITHOUT caching on user-managed tensors/slabs/pools. Live rings incur 0 syncs.
    if (
        pkt.dtype == torch.int32
        and pkt.ndim == 2
        and pkt.shape[0] >= 1
        and pkt.shape[1] == NVFP4_RING_SLOTS
        and not _w6_is_capturing(pkt.device)
    ):
        base, _ = _resolve_base_ring_and_offset(pkt)
        bkey = _ring_key(base)
        if bkey not in _W6_KEY_TO_RING_HID and bkey not in _RING_TOKENS:
            hdr = pkt[0, :4].tolist()
            if int(hdr[0]) == _SNAP_BWD_MAGIC:
                rid = (int(hdr[1]) & 0x7FFFFFFF) | ((int(hdr[2]) & 0x7FFFFFFF) << 31)
                smask = int(hdr[3]) & 0x7FFFFFFF
                return {"live_rid": rid, "seeded_mask": smask}
    return None


def _w6_peek_live_ring_rid(amax_ring: torch.Tensor) -> int:
    if not _is_real_eager_tensor(amax_ring):
        return 0
    bkey = _ring_key(amax_ring)
    vkey = (bkey, int(amax_ring.storage_offset()), tuple(amax_ring.shape), tuple(amax_ring.stride()))
    return int(_W6_VIEW_TO_RING_HID.get(vkey, 0))


def _w6_register_live_ring(amax_ring: torch.Tensor) -> int:
    if not _is_real_eager_tensor(amax_ring):
        return 0
    bkey = _ring_key(amax_ring)
    _attach_ring_finalizer(amax_ring, bkey)
    vkey = (bkey, int(amax_ring.storage_offset()), tuple(amax_ring.shape), tuple(amax_ring.stride()))
    rid = _W6_VIEW_TO_RING_HID.get(vkey)
    if rid is None:
        rid = next(_W6_HANDLE_GEN)
        _W6_VIEW_TO_RING_HID[vkey] = rid
        _W6_KEY_TO_RING_HID.setdefault(bkey, rid)
    prev_rec = _W6_LIVE_RINGS.get(rid)
    keep_t_ref = (
        prev_rec[0]
        if (prev_rec is not None and prev_rec[0]() is not None)
        else weakref.ref(amax_ring)
    )
    _W6_LIVE_RINGS[rid] = (
        keep_t_ref,
        weakref.ref(amax_ring.untyped_storage()),
        amax_ring.dtype,
        amax_ring.device,
        int(amax_ring.storage_offset()),
        tuple(amax_ring.shape),
        tuple(amax_ring.stride()),
    )
    return rid


def _w6_lookup_live_ring(rid: int) -> torch.Tensor | None:
    if rid <= 0:
        return None
    rec = _W6_LIVE_RINGS.get(rid)
    if rec is None:
        return None
    t_ref, st_ref, dt, dev, offset, shape, stride = rec
    t = t_ref()
    if t is not None:
        return t
    st = st_ref()
    if st is None:
        _W6_LIVE_RINGS.pop(rid, None)
        return None
    with torch.inference_mode(False):
        return torch.empty((0,), dtype=dt, device=dev).set_(st, offset, shape, stride)


def _w6_resolve_live_ring_opt(ring: torch.Tensor) -> torch.Tensor | None:
    """Resolve a backward `ring_bwd` snapshot to its owning live `amax_ring` (or `None` if unmapped; `#1790-1a,1c`)."""
    if not _is_real_eager_tensor(ring):
        return None
    meta = _get_pkt_plan_meta(ring)
    if meta is not None and "live_rid" in meta:
        return _w6_lookup_live_ring(int(meta["live_rid"]))
    base, _ = _resolve_base_ring_and_offset(ring)
    if _ring_key(base) in _W6_KEY_TO_RING_HID or _ring_key(base) in _RING_TOKENS:
        return ring
    return None


def _w6_resolve_live_ring(ring: torch.Tensor) -> torch.Tensor:
    """Resolve a backward `ring_bwd` snapshot back to its owning live `amax_ring` (`#1694-2a`)."""
    lr = _w6_resolve_live_ring_opt(ring)
    return lr if lr is not None else ring


def _w6_register_live_seed_buf(sbuf: torch.Tensor) -> int:
    if not _is_real_eager_tensor(sbuf):
        return 0
    key = _ring_key(sbuf)
    _attach_ring_finalizer(sbuf, key)
    vkey = (key, int(sbuf.storage_offset()), tuple(sbuf.shape), tuple(sbuf.stride()))
    sid = _W6_VIEW_TO_SEED_HID.get(vkey)
    if sid is None:
        sid = next(_W6_HANDLE_GEN)
        _W6_VIEW_TO_SEED_HID[vkey] = sid
        if int(sbuf.storage_offset()) == 0:
            _W6_KEY_TO_SEED_HID.setdefault(key, sid)
    prev_rec = _W6_LIVE_SEED_BUFS.get(sid)
    keep_t_ref = (
        prev_rec[0]
        if (prev_rec is not None and prev_rec[0]() is not None)
        else weakref.ref(sbuf)
    )
    _W6_LIVE_SEED_BUFS[sid] = (
        keep_t_ref,
        weakref.ref(sbuf.untyped_storage()),
        sbuf.dtype,
        sbuf.device,
        int(sbuf.storage_offset()),
        tuple(sbuf.shape),
        tuple(sbuf.stride()),
    )
    return sid


def _w6_lookup_live_seed_buf(sid: int) -> torch.Tensor | None:
    if sid <= 0:
        return None
    rec = _W6_LIVE_SEED_BUFS.get(sid)
    if rec is None:
        return None
    t_ref, st_ref, dt, dev, offset, shape, stride = rec
    t = t_ref()
    if t is not None:
        return t
    st = st_ref()
    if st is None:
        _W6_LIVE_SEED_BUFS.pop(sid, None)
        return None
    with torch.inference_mode(False):
        return torch.empty((0,), dtype=dt, device=dev).set_(st, offset, shape, stride)


def _is_real_eager_tensor(t: torch.Tensor) -> bool:
    """True iff `t` is a concrete eager Tensor/Parameter (never FakeTensor/FunctionalTensor/compiling)."""
    return (not torch.compiler.is_compiling()) and (type(t) is torch.Tensor or type(t) is nn.Parameter)


def _validate_amax_ring(
    amax_ring: torch.Tensor,
    min_sites: int = 1,
    ref_device: torch.device | None = None,
) -> None:
    """Strict shape, dtype, contiguity, site-bound, and device validation for `[N_SITES, 6]` `int32` `amax_ring`."""
    if amax_ring.ndim != 2 or amax_ring.shape[1] != NVFP4_RING_SLOTS or amax_ring.dtype != torch.int32:
        raise ValueError(
            f"Expected amax_ring [N_SITES, {NVFP4_RING_SLOTS}] int32, got {tuple(amax_ring.shape)} {amax_ring.dtype}"
        )
    if not amax_ring.is_contiguous():
        raise ValueError("amax_ring must be contiguous")
    if int(min_sites) < 1 or int(amax_ring.shape[0]) < int(min_sites):
        raise ValueError(
            f"amax_ring has {amax_ring.shape[0]} sites, requires at least {min_sites}"
        )
    if ref_device is not None and amax_ring.device != ref_device:
        raise ValueError(f"amax_ring device {amax_ring.device} != operand device {ref_device}")


def _seed_ring_from_slot5(amax_ring: torch.Tensor, s_idx: int) -> None:
    """Broadcast Step-0 post-RHT amax from slot 5 into slots 0..4, writing `-0.0f` (`-2147483648`) when 0 so
    in-tensor slot 4 is non-zero whenever seeded (0 host syncs; `amax_ring._version` preserved; `#1830-2b` max-merge!)."""
    already_seeded = _is_ring_site_seeded(amax_ring, s_idx) if _is_real_eager_tensor(amax_ring) else False
    with _preserve_vc_safe(amax_ring):
        nxt = amax_ring[s_idx, 5:6]
        seeded_val = torch.where(nxt == 0, torch.full_like(nxt, _RING_ZERO_SEEDED_SENTINEL), nxt)
        if already_seeded:
            cur5 = amax_ring[s_idx, :5]
            amax_ring[s_idx, :5].copy_(torch.where(nxt > 0, torch.maximum(cur5, seeded_val.expand(5)), cur5))
        else:
            amax_ring[s_idx, :5].copy_(seeded_val.expand(5))
        amax_ring[s_idx, 5:6].zero_()


def _resolve_base_ring_and_offset(amax_ring: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Canonicalize contiguous row-slice views (`ring[s0:s1]`, 3D slabs, `.detach()`, & shifted views) onto storage base (`#1904-2`, `#1905-2d`)."""
    if not _is_real_eager_tensor(amax_ring):
        return amax_ring, 0
    if (
        amax_ring.dtype == torch.int32
        and amax_ring.ndim == 2
        and amax_ring.shape[1] == NVFP4_RING_SLOTS
        and amax_ring.is_contiguous()
    ):
        s_off = int(amax_ring.storage_offset())
        off = s_off // NVFP4_RING_SLOTS
        base = amax_ring
        while base._base is not None and base._base.dtype == torch.int32:
            base = base._base
        if (
            base is not amax_ring
            and base.ndim == 2
            and base.shape[1] == NVFP4_RING_SLOTS
            and base.is_contiguous()
            and (int(base.storage_offset()) % NVFP4_RING_SLOTS) == (s_off % NVFP4_RING_SLOTS)
        ):
            return base, off
        return amax_ring, off
    return amax_ring, 0


def _get_live_ring_seeded_mask(base: torch.Tensor, bkey: _RingKey) -> int:
    """Return cached `_RING_SEEDED_MASK[bkey]`, invalidating automatically if user mutated `base` (e.g. `ring.zero_()`)."""
    cur_ver = _ring_ver_safe(base)
    if bkey in _RING_SEEDED_VER and _RING_SEEDED_VER[bkey] != cur_ver:
        _RING_SEEDED_MASK.pop(bkey, None)
        _RING_SEEDED_VER.pop(bkey, None)
        return 0
    return _RING_SEEDED_MASK.get(bkey, 0)


def _is_ring_site_seeded(amax_ring: torch.Tensor, site_idx: int) -> bool:
    if not _is_real_eager_tensor(amax_ring):
        return False
    s_i = int(site_idx)
    if s_i < 0 or s_i >= int(amax_ring.shape[0]):
        return False
    meta = _get_pkt_plan_meta(amax_ring)
    if meta is not None and "seeded_mask" in meta and amax_ring.device.type != "cpu":
        return bool(int(meta["seeded_mask"]) & (1 << s_i))
    # On CPU, reading `slot 4` directly costs 0 GPU syncs and immediately reflects raw `ring.zero_()` / slice views (#1672-3a)!
    if amax_ring.device.type == "cpu":
        seeded_cpu = int(amax_ring[s_i, 4].item()) != 0
        if meta is not None and "live_rid" in meta:
            meta["seeded_mask"] = (int(meta.get("seeded_mask", 0)) | (1 << s_i)) if seeded_cpu else (int(meta.get("seeded_mask", 0)) & ~(1 << s_i))
            return seeded_cpu
        base, off = _resolve_base_ring_and_offset(amax_ring)
        bkey = _ring_key(base)
        if bkey in _RING_TOKENS or bkey in _W6_KEY_TO_RING_HID:
            bit = 1 << (off + s_i)
            cur_m = _get_live_ring_seeded_mask(base, bkey)
            _RING_SEEDED_MASK[bkey] = (cur_m | bit) if seeded_cpu else (cur_m & ~bit)
            _RING_SEEDED_VER[bkey] = _ring_ver_safe(base)
        return seeded_cpu
    base, off = _resolve_base_ring_and_offset(amax_ring)
    bkey = _ring_key(base)
    bit = 1 << (off + s_i)
    cur_ver = _ring_ver_safe(base)
    if _get_live_ring_seeded_mask(base, bkey) & bit:
        return True
    # Fresh `create_nvfp4_amax_ring` at `_version == 0` with no seeded bits is guaranteed all-zeros (0 GPU syncs!).
    if bkey in _RING_TOKENS and cur_ver == 0 and bkey not in _RING_SEEDED_VER:
        return False
    # #1615-B1-2d: on L1 dict miss after external mutation (`cur_ver != 0` or external tensor), recover from `slot 4 != 0`.
    # #1790-1b & #1860-1b: NEVER promote an unmapped/orphaned `ring_bwd` snapshot into `_RING_TOKENS`!
    if not _w6_is_capturing(amax_ring.device):
        if int(amax_ring[s_i, 4].item()) != 0:
            if meta is not None and "live_rid" in meta:
                meta["seeded_mask"] = int(meta.get("seeded_mask", 0)) | (1 << s_i)
            elif bkey in _RING_TOKENS or bkey in _W6_KEY_TO_RING_HID:
                _RING_SEEDED_MASK[bkey] = _RING_SEEDED_MASK.get(bkey, 0) | bit
                _RING_SEEDED_VER[bkey] = cur_ver
            return True
    return False


def _mark_ring_site_seeded(amax_ring: torch.Tensor, site_idx: int) -> None:
    if not _is_real_eager_tensor(amax_ring):
        return
    s_i = int(site_idx)
    if s_i < 0 or s_i >= int(amax_ring.shape[0]):
        return
    if not _w6_is_capturing(amax_ring.device):
        with _preserve_vc_safe(amax_ring):
            cur5 = amax_ring[s_i, :5]
            amax_ring[s_i, :5].copy_(torch.where(cur5 == 0, torch.full_like(cur5, _RING_ZERO_SEEDED_SENTINEL), cur5))
    base, off = _resolve_base_ring_and_offset(amax_ring)
    bkey = _ring_key(base)
    _attach_ring_finalizer(base, bkey)
    cur_m = _get_live_ring_seeded_mask(base, bkey)
    _RING_SEEDED_MASK[bkey] = cur_m | (1 << (off + s_i))
    _RING_SEEDED_VER[bkey] = _ring_ver_safe(base)
    sk_cur = (bkey, off + s_i)
    _SITE_SEEDED_ROT_EPOCH[sk_cur] = _SITE_ROT_EPOCH.get(sk_cur, 0)


def mark_nvfp4_amax_ring_seeded(amax_ring: torch.Tensor, site_mask: int = 0xFF) -> None:
    """Explicitly mark bitmask of sites on `amax_ring` as seeded (`slots 0..4` non-zero) and clear unmarked sites (`#1672-P2`)."""
    if not _is_real_eager_tensor(amax_ring):
        return
    m = int(site_mask)
    n_s = int(amax_ring.shape[0])
    if not _w6_is_capturing(amax_ring.device):
        with _preserve_vc_safe(amax_ring):
            for s_i in range(n_s):
                if m & (1 << s_i):
                    cur5 = amax_ring[s_i, :5]
                    amax_ring[s_i, :5].copy_(torch.where(cur5 == 0, torch.full_like(cur5, _RING_ZERO_SEEDED_SENTINEL), cur5))
                else:
                    amax_ring[s_i, :].zero_()
    base, off = _resolve_base_ring_and_offset(amax_ring)
    bkey = _ring_key(base)
    _attach_ring_finalizer(base, bkey)
    span_mask = ((1 << n_s) - 1) << off
    masked_in = (m & ((1 << n_s) - 1)) << off
    cur_m = _get_live_ring_seeded_mask(base, bkey)
    _RING_SEEDED_MASK[bkey] = (cur_m & ~span_mask) | masked_in
    _RING_SEEDED_VER[bkey] = _ring_ver_safe(base)
    for s_i in range(n_s):
        sk_i = (bkey, off + s_i)
        new_ep = _SITE_ROT_EPOCH.get(sk_i, 0) + 1
        _SITE_ROT_EPOCH[sk_i] = new_ep
        if m & (1 << s_i):
            _SITE_SEEDED_ROT_EPOCH[sk_i] = new_ep
        else:
            _SITE_SEEDED_ROT_EPOCH.pop(sk_i, None)


def create_nvfp4_amax_ring(device: torch.device | str) -> torch.Tensor:
    """Allocate a fresh zeroed `[8, 6]` `int32` GPU `amax_ring` buffer (`192` bytes; compile & `inference_mode` safe)."""
    if torch.compiler.is_compiling():
        return torch.zeros((NVFP4_RING_NUM_SITES, NVFP4_RING_SLOTS), device=device, dtype=torch.int32)
    with torch.inference_mode(False):
        ring = torch.zeros((NVFP4_RING_NUM_SITES, NVFP4_RING_SLOTS), device=device, dtype=torch.int32)
    if _is_real_eager_tensor(ring):
        key = _ring_key(ring)
        old_fin = _RING_FINALIZERS.pop(key, None)
        if old_fin is not None:
            old_fin.detach()
        _RING_SEEDED_MASK.pop(key, None)
        _RING_SEEDED_VER.pop(key, None)
        _RING_ROT_EPOCH.pop(key, None)
        for rk in [k for k in _SITE_ROT_EPOCH if k[0] == key]:
            _SITE_ROT_EPOCH.pop(rk, None)
        for sk in [k for k in _SITE_SEEDED_ROT_EPOCH if k[0] == key]:
            _SITE_SEEDED_ROT_EPOCH.pop(sk, None)
        token = object()
        _RING_TOKENS[key] = token
        _RING_FINALIZERS[key] = weakref.finalize(ring.untyped_storage(), _cleanup_ring_key, key, token)
    return ring


def _clear_ring_seeded_cache_for_view(amax_ring: torch.Tensor) -> None:
    if not _is_real_eager_tensor(amax_ring):
        return
    base, off = _resolve_base_ring_and_offset(amax_ring)
    bkey = _ring_key(base)
    if amax_ring.ndim == 2 and amax_ring.shape[1] == NVFP4_RING_SLOTS:
        n_s = int(amax_ring.shape[0])
        for s_i in range(n_s):
            sk_i = (bkey, off + s_i)
            _SITE_ROT_EPOCH[sk_i] = _SITE_ROT_EPOCH.get(sk_i, 0) + 1
            _SITE_SEEDED_ROT_EPOCH.pop(sk_i, None)
        span_mask = ((1 << n_s) - 1) << off
        if bkey in _RING_SEEDED_MASK:
            new_m = _RING_SEEDED_MASK[bkey] & ~span_mask
            if new_m == 0:
                _RING_SEEDED_MASK.pop(bkey, None)
                _RING_SEEDED_VER.pop(bkey, None)
            else:
                _RING_SEEDED_MASK[bkey] = new_m
                _RING_SEEDED_VER[bkey] = _ring_ver_safe(base)
    else:
        _RING_ROT_EPOCH[bkey] = _RING_ROT_EPOCH.get(bkey, 0) + 1
        for rk in [k for k in _SITE_ROT_EPOCH if k[0] == bkey]:
            _SITE_ROT_EPOCH[rk] = _SITE_ROT_EPOCH[rk] + 1
        for sk in [k for k in _SITE_SEEDED_ROT_EPOCH if k[0] == bkey]:
            _SITE_SEEDED_ROT_EPOCH.pop(sk, None)
        _RING_SEEDED_MASK.pop(bkey, None)
        _RING_SEEDED_VER.pop(bkey, None)


@torch.library.custom_op("gb300_lab::nvfp4_reset_amax_ring_v1", mutates_args=("amax_ring",))
def _nvfp4_reset_amax_ring_v1(amax_ring: torch.Tensor) -> None:
    """Compile-aware ring reset clearing BOTH tensor storage and `_RING_SEEDED_MASK` (incl. slice views; `#1672-3a`)."""
    with _preserve_vc_safe(amax_ring):
        amax_ring.zero_()
    _clear_ring_seeded_cache_for_view(amax_ring)
    _bump_expected_ring_ver(amax_ring)


@_nvfp4_reset_amax_ring_v1.register_fake
def _(amax_ring: torch.Tensor) -> None:
    return None


def reset_nvfp4_amax_ring(amax_ring: torch.Tensor) -> None:
    """Zero a single `amax_ring` buffer (or row-slice view) and clear its seeded bitmask (`#1672-3a`, `#1790-4d`)."""
    if torch.compiler.is_compiling():
        _nvfp4_reset_amax_ring_v1(amax_ring)
        return
    with _preserve_vc_safe(amax_ring):
        amax_ring.zero_()
    _clear_ring_seeded_cache_for_view(amax_ring)


# Per-rank independent backward SR PRNG state (unified with `second_opt.vos.nvfp4_mlp` when available!)
_WAVE6_SR_STEP_COUNTER: int = 1337
_WAVE6_SR_RANK_SEEDED: bool = False
_NVFP4_FP32_WGRAD_MM_SUPPORTED: bool | None = None
_CKPT_IMPL_CODE = getattr(getattr(_torch_ckpt, "_checkpoint_impl", None), "__code__", None)
_CKPT_RE_CLS = getattr(_torch_ckpt, "CheckpointFunction", None)
_CKPT_RE_FWD_CODE = getattr(getattr(_CKPT_RE_CLS, "forward", None), "__code__", None)
_CKPT_RE_BWD_CODE = getattr(getattr(_CKPT_RE_CLS, "backward", None), "__code__", None)
_SAC_CACHING_CLS = getattr(_torch_ckpt, "_CachingTorchDispatchMode", None)
_SAC_CACHED_CLS = getattr(_torch_ckpt, "_CachedTorchDispatchMode", None)
_SAC_KEY_FN = getattr(_torch_ckpt, "_sac_storage_key", None)
_GET_DISP_MODE_STACK = getattr(_torch_py_disp, "_get_current_dispatch_mode_stack", None)
_OP_BEFORE_WITH: int = opcode.opmap.get("BEFORE_WITH", -1)


def _get_ckpt_frame_stack() -> list[tuple[Any, bool]]:
    """Return active checkpoint frames ordered outer -> inner as `(frame_or_ctx, is_recomputing)` (#1615-B1-2a, #1680-2, #1790-2c).

    Supports BOTH `checkpoint(..., use_reentrant=False)` (`_CheckpointFrame`) AND `checkpoint(..., use_reentrant=True)`
    (`CheckpointFunction` `ctx`, including inner `with torch.enable_grad():` blocks during Pass 1).
    """
    if torch.compiler.is_compiling() or torch.is_inference_mode_enabled():
        return []
    tid_fn = getattr(torch._C, "_current_graph_task_id", None)
    in_bwd_task = callable(tid_fn) and int(tid_fn()) >= 0
    hooks_on = torch._C._autograd._top_saved_tensors_default_hooks(True) is not None
    if torch.is_grad_enabled() and (not in_bwd_task) and (not hooks_on):
        # Fast O(depth) C-pointer scan (`~0.5 us`, 0 string ops / 0 `f_locals` proxies!): only `CheckpointFunction.forward`
        # with an inner `with torch.enable_grad():` (`#1790-2c`) can exist when `grad_enabled and not in_bwd and not hooks_on`.
        if _CKPT_RE_FWD_CODE is None:
            return []
        f0 = sys._getframe(1)
        found_re = False
        while f0 is not None:
            if f0.f_code is _CKPT_RE_FWD_CODE:
                found_re = True
                break
            f0 = f0.f_back
        if not found_re:
            return []
    out: list[tuple[Any, bool]] = []
    f = sys._getframe(1)
    while f is not None:
        c = f.f_code
        if _CKPT_IMPL_CODE is not None and c is _CKPT_IMPL_CODE:
            gen = f.f_locals.get("gen")
            gf = getattr(gen, "gi_frame", None)
            nf = gf.f_locals.get("new_frame") if gf is not None else None
            if nf is not None:
                out.append((nf, False))
        elif c.co_name == "unpack_hook" and "checkpoint.py" in c.co_filename:
            fr = f.f_locals.get("frame")
            if fr is not None and type(fr).__name__ == "_CheckpointFrame":
                out.append((fr, True))
        elif _CKPT_RE_FWD_CODE is not None and c is _CKPT_RE_FWD_CODE:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and bool(getattr(ctx, "next_functions", ())):
                out.append((ctx, False))
        elif _CKPT_RE_BWD_CODE is not None and c is _CKPT_RE_BWD_CODE:
            if ("outputs" not in f.f_locals) and ("outputs_with_grad" not in f.f_locals):
                ctx = f.f_locals.get("ctx")
                if ctx is not None:
                    out.append((ctx, True))
        f = f.f_back
    out.reverse()
    return out


def _in_reentrant_ckpt_grad_fwd() -> bool:
    """True iff inside Pass-1 `no_grad` forward of an active `checkpoint(..., use_reentrant=True)` (#1680-2)."""
    if torch.is_grad_enabled() or torch.compiler.is_compiling() or torch.is_inference_mode_enabled():
        return False
    f = sys._getframe(1)
    while f is not None:
        if _CKPT_RE_FWD_CODE is not None and f.f_code is _CKPT_RE_FWD_CODE:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and bool(getattr(ctx, "next_functions", ())):
                return True
        f = f.f_back
    return False


def _reentrant_ckpt_grad_state() -> tuple[bool, set[int], set[int]]:
    """Return `(eff_grad, non_grad_leaf_ids, non_grad_leaf_ptrs)` across normal & reentrant Pass-1 `no_grad` (#1680-2)."""
    if torch.is_grad_enabled():
        return True, set(), set()
    if torch.compiler.is_compiling() or torch.is_inference_mode_enabled():
        return False, set(), set()
    f = sys._getframe(1)
    active_re_fwd = False
    ng_ids: set[int] = set()
    ng_ptrs: set[int] = set()
    g_ptrs: set[int] = set()
    while f is not None:
        if _CKPT_RE_FWD_CODE is not None and f.f_code is _CKPT_RE_FWD_CODE:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and bool(getattr(ctx, "next_functions", ())):
                active_re_fwd = True
                for a in f.f_locals.get("args", ()):
                    if isinstance(a, torch.Tensor):
                        if a.requires_grad:
                            if a.numel() > 0 and _is_real_eager_tensor(a):
                                g_ptrs.add(a.data_ptr())
                        else:
                            ng_ids.add(id(a))
                            if a.numel() > 0 and _is_real_eager_tensor(a):
                                ng_ptrs.add(a.data_ptr())
                break
        f = f.f_back
    if not active_re_fwd:
        return False, set(), set()
    ng_ptrs.difference_update(g_ptrs)
    return True, ng_ids, ng_ptrs


def _ckpt_act_needs_grad(t: torch.Tensor, eff_grad: bool, ng_ids: set[int], ng_ptrs: set[int]) -> bool:
    """True iff activation tensor `t` requires grad in eager OR will require grad on Pass 2 of `use_reentrant=True`."""
    if not eff_grad or not t.is_floating_point():
        return False
    if torch.is_grad_enabled():
        return bool(t.requires_grad)
    if t.requires_grad:
        return True
    if isinstance(t, nn.Parameter) or (id(t) in ng_ids) or (t.numel() > 0 and _is_real_eager_tensor(t) and t.data_ptr() in ng_ptrs):
        return False
    return True


def _is_checkpoint_recomputing() -> bool:
    """True iff ANY enclosing non-reentrant `torch.utils.checkpoint` frame is currently recomputing."""
    stack = _get_ckpt_frame_stack()
    if stack:
        return any(rec for _, rec in stack)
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


def _is_checkpoint_first_pass() -> bool:
    """True iff inside initial forward Pass 1 of `checkpoint(..., use_reentrant=False)` (not recomputing)."""
    stack = _get_ckpt_frame_stack()
    if stack:
        return not any(rec for _, rec in stack)
    if torch.compiler.is_compiling() or _is_checkpoint_recomputing():
        return False
    top_fn = getattr(getattr(torch._C, "_autograd", None), "_top_saved_tensors_default_hooks", None)
    if callable(top_fn):
        try:
            hooks = top_fn(False)
            if hooks is not None and len(hooks) >= 1 and getattr(hooks[0], "_checkpoint_internal", False):
                return True
        except Exception:
            pass
    return False


# [#1505-2 / #1524-3 / #1535-2 / #1615-B1-2] Sequential per-`_CheckpointFrame` FIFO replay (`WeakKeyDictionary`,
# zero address keys & zero leaks) supporting arbitrary nested checkpoints, shared weights/rings, strided norm weights,
# stream-ordered GPU SR seed snapshots, AND stream-ordered warm `amax_ring` slot-4 snapshots!
_W6_FRAME_REPLAY: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()


def _snap_gpu_sr_seed_async(dev: torch.device) -> torch.Tensor:
    """16B-aligned stream-ordered async copy of `_lab_gpu_sr_seed_buf(dev)` (0 host-GPU syncs!)."""
    with torch.inference_mode(False):
        snap = torch.empty((4,), device=dev, dtype=torch.int32)
        snap[:1].copy_(_lab_gpu_sr_seed_buf(dev))
    return snap


_SAC_RECOMPUTE: Any = getattr(_torch_ckpt, "_RECOMPUTE", None)
_SAC_CONSUMED: Any = getattr(_torch_ckpt, "_CONSUMED", None)
_SacGuardTuple = tuple[tuple[Any, Any, int], ...]


def _all_sac_guards_recompute(guards: _SacGuardTuple) -> bool:
    """True iff NO SAC dispatch frame in `guards` served a cached output (`_CONSUMED`) on Pass 2."""
    if not guards or _SAC_RECOMPUTE is None:
        return True
    for st_j, sk_j, idx_j in guards:
        fs = st_j.get(sk_j) if isinstance(st_j, dict) else None
        if fs is not None and idx_j in fs:
            ent = fs[idx_j]
            if _SAC_CONSUMED is not None:
                if ent is _SAC_CONSUMED:
                    return False
            elif ent is not _SAC_RECOMPUTE:
                return False
    return True


def _extract_sac_mode_sids(
    obj: Any,
    out_sids: set[int],
    _seen: set[int] | None = None,
    _depth: int = 0,
) -> None:
    if (
        obj is None
        or _depth > 4
        or isinstance(obj, weakref.ProxyTypes)
        or inspect.ismodule(obj)
        or inspect.isroutine(obj)
        or isinstance(obj, (torch.Tensor, type, int, float, str, bytes, bool))
    ):
        return
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return
    _seen.add(oid)
    if (_SAC_CACHING_CLS is not None and isinstance(obj, _SAC_CACHING_CLS)) or (
        _SAC_CACHED_CLS is not None and isinstance(obj, _SAC_CACHED_CLS)
    ):
        st = inspect.getattr_static(obj, "storage", None)
        if st is not None:
            out_sids.add(id(st))
        return
    if isinstance(obj, (tuple, list, set, frozenset)):
        for it in obj:
            _extract_sac_mode_sids(it, out_sids, _seen, _depth + 1)
        return
    if isinstance(obj, dict):
        for it in obj.values():
            _extract_sac_mode_sids(it, out_sids, _seen, _depth + 1)
        return
    if isinstance(obj, contextlib.ExitStack):
        cbs = getattr(obj, "_exit_callbacks", None)
        if cbs is not None:
            for entry in list(cbs):
                cb = entry[1] if (isinstance(entry, tuple) and len(entry) >= 2) else entry
                _extract_sac_mode_sids(getattr(cb, "__self__", cb), out_sids, _seen, _depth + 1)
        return
    gen = inspect.getattr_static(obj, "gen", None)
    gf = gen.gi_frame if inspect.isgenerator(gen) else None
    if gf is not None:
        for lv in gf.f_locals.values():
            _extract_sac_mode_sids(lv, out_sids, _seen, _depth + 1)
        return
    cls_o = type(obj)
    if (
        not issubclass(cls_o, nn.Module)
        and inspect.getattr_static(cls_o, "__enter__", None) is not None
        and inspect.getattr_static(cls_o, "__exit__", None) is not None
    ):
        try:
            d = object.__getattribute__(obj, "__dict__")
        except Exception:
            d = None
        if isinstance(d, dict):
            for lv in d.values():
                _extract_sac_mode_sids(lv, out_sids, _seen, _depth + 1)
        for base_c in cls_o.__mro__:
            sl = getattr(base_c, "__slots__", ())
            if isinstance(sl, str):
                sl = (sl,)
            for s_nm in sl:
                if s_nm not in ("__dict__", "__weakref__"):
                    try:
                        sv = object.__getattribute__(obj, s_nm)
                    except Exception:
                        continue
                    _extract_sac_mode_sids(sv, out_sids, _seen, _depth + 1)


def _is_internal_sac_stack_frame(f: Any) -> bool:
    co = f.f_code
    if co.co_name == "__torch_dispatch__":
        return True
    f_glob = f.f_globals
    if isinstance(f_glob, dict) and f_glob.get("__package__") == "gb300_speedup_lab.fp8_trunk":
        return True
    fn_norm = co.co_filename.replace("\\", "/")
    return (
        "/site-packages/torch/" in fn_norm
        or "/torch/_" in fn_norm
        or "/torch/utils/" in fn_norm
        or "/torch/autograd/" in fn_norm
        or "/torch/nn/modules/" in fn_norm
        or fn_norm.endswith("/contextlib.py")
    )


def _scan_roots_for_sac_sids(roots: list[Any], names: tuple[str, ...], target_sids: set[int]) -> set[int]:
    found: set[int] = set()
    seen: set[int] = set()
    for r in roots:
        if r is None or isinstance(r, weakref.ProxyTypes) or inspect.ismodule(r):
            continue
        _extract_sac_mode_sids(r, found, seen, 0)
        if not inspect.isroutine(r) and not isinstance(r, (torch.Tensor, type, int, float, str, bytes, bool)):
            for nm in names:
                av = inspect.getattr_static(r, nm, None)
                if av is not None:
                    _extract_sac_mode_sids(av, found, seen, 1)
    return found & target_sids


_OP_WITH_EXCEPT_START: int = opcode.opmap.get("WITH_EXCEPT_START", -1)
_WITH_RANGES_CACHE: weakref.WeakKeyDictionary[Any, tuple[tuple[int, int], ...]] = weakref.WeakKeyDictionary()


def _frame_in_active_with(f: Any) -> bool:
    co = f.f_code
    parse_et = getattr(dis, "_parse_exception_table", None)
    if callable(parse_et) and _OP_WITH_EXCEPT_START >= 0:
        ranges = _WITH_RANGES_CACHE.get(co)
        if ranges is None:
            r_list: list[tuple[int, int]] = []
            for ent in parse_et(co):
                if _OP_WITH_EXCEPT_START in co.co_code[ent.target : ent.target + 16 : 2]:
                    r_list.append((int(ent.start), int(ent.end)))
            ranges = tuple(r_list)
            try:
                _WITH_RANGES_CACHE[co] = ranges
            except TypeError:
                pass
        lasti = int(f.f_lasti)
        return any(s <= lasti < e for s, e in ranges)
    return bool(_OP_BEFORE_WITH >= 0 and _OP_BEFORE_WITH in co.co_code[0::2])


def _scan_user_frame_locals_for_sac_sids(f: Any, target_sids: set[int]) -> set[int]:
    if f.f_locals is f.f_globals:
        return set()
    return _scan_roots_for_sac_sids(list(f.f_locals.values()), f.f_code.co_names, target_sids)


def _scan_user_frame_globals_for_sac_sids(f: Any, target_sids: set[int]) -> set[int]:
    f_glob = f.f_globals
    if not isinstance(f_glob, dict):
        return set()
    names = f.f_code.co_names
    roots = [f_glob[nm] for nm in names if nm in f_glob]
    return _scan_roots_for_sac_sids(roots, names, target_sids)


def _frame_refs_sac_factory(f: Any) -> bool:
    names = f.f_code.co_names
    if "create_selective_checkpoint_contexts" in names:
        return True
    f_loc = f.f_locals
    f_glob = f.f_globals if isinstance(f.f_globals, dict) else {}
    for nm in names:
        val = f_loc.get(nm, f_glob.get(nm))
        if val is None or isinstance(val, weakref.ProxyTypes) or inspect.ismodule(val):
            continue
        w = inspect.getattr_static(val, "__wrapped__", None)
        if callable(w):
            w_names = getattr(getattr(w, "__code__", None), "co_names", ())
            if "create_selective_checkpoint_contexts" in w_names or "ExitStack" in w_names:
                return True
    return False


def _map_sac_sids_to_ckpt_idx(stack_frames: list[Any], target_sids: set[int]) -> dict[int, int]:
    """Map each active SAC `storage` ID to its immediately enclosing checkpoint frame index `m_idx`
    (`-1` if entered outside `stack_frames[0]`, `0 .. len(stack_frames)-1` otherwise; `#1904-3`, `#1905-1`, `#1926-1`)."""
    if not target_sids:
        return {}
    if not stack_frames:
        return {s: -1 for s in target_sids}
    frame_id_to_idx: dict[int, int] = {id(fr): idx for idx, fr in enumerate(stack_frames)}
    auth_sid_to_idx: dict[int, int] = {}
    with_frames: list[tuple[Any, int]] = []
    other_frames: list[tuple[Any, int]] = []
    cur_ckpt_idx = len(stack_frames) - 1
    pending_recomp_ctx: Any = None
    f = sys._getframe(2)
    while f is not None:
        co = f.f_code
        if _CKPT_IMPL_CODE is not None and co is _CKPT_IMPL_CODE:
            gen = f.f_locals.get("gen")
            gf = getattr(gen, "gi_frame", None)
            nf = gf.f_locals.get("new_frame") if gf is not None else None
            if nf is not None and id(nf) in frame_id_to_idx:
                f_idx = frame_id_to_idx[id(nf)]
                c_sids: set[int] = set()
                if gf is not None:
                    _extract_sac_mode_sids(gf.f_locals.get("forward_context"), c_sids)
                    _extract_sac_mode_sids(gf.f_locals.get("recompute_context"), c_sids)
                for s in c_sids & target_sids:
                    auth_sid_to_idx[s] = f_idx
                cur_ckpt_idx = f_idx - 1
        elif co.co_name == "recompute_fn" and "checkpoint.py" in co.co_filename:
            pending_recomp_ctx = f.f_locals.get("recompute_context")
        elif co.co_name == "unpack_hook" and "checkpoint.py" in co.co_filename:
            fr = f.f_locals.get("frame")
            if fr is not None and id(fr) in frame_id_to_idx:
                f_idx = frame_id_to_idx[id(fr)]
                if pending_recomp_ctx is not None:
                    r_sids: set[int] = set()
                    _extract_sac_mode_sids(pending_recomp_ctx, r_sids)
                    for s in r_sids & target_sids:
                        auth_sid_to_idx[s] = f_idx
                    pending_recomp_ctx = None
                cur_ckpt_idx = f_idx - 1
        elif _CKPT_RE_FWD_CODE is not None and co is _CKPT_RE_FWD_CODE:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and id(ctx) in frame_id_to_idx:
                cur_ckpt_idx = frame_id_to_idx[id(ctx)] - 1
        elif _CKPT_RE_BWD_CODE is not None and co is _CKPT_RE_BWD_CODE:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and id(ctx) in frame_id_to_idx:
                cur_ckpt_idx = frame_id_to_idx[id(ctx)] - 1
        elif not _is_internal_sac_stack_frame(f):
            if _frame_in_active_with(f):
                with_frames.append((f, cur_ckpt_idx))
            else:
                other_frames.append((f, cur_ckpt_idx))
        f = f.f_back

    sid_to_idx: dict[int, int] = dict(auth_sid_to_idx)
    if len(sid_to_idx) < len(target_sids):
        for uf, u_idx in with_frames:
            for s in _scan_user_frame_locals_for_sac_sids(uf, target_sids):
                sid_to_idx.setdefault(s, u_idx)
            if len(sid_to_idx) >= len(target_sids):
                break
    if len(sid_to_idx) < len(target_sids):
        for uf, u_idx in reversed(with_frames):
            for s in _scan_user_frame_globals_for_sac_sids(uf, target_sids):
                sid_to_idx.setdefault(s, u_idx)
            if len(sid_to_idx) >= len(target_sids):
                break
    if len(sid_to_idx) < len(target_sids):
        for uf, u_idx in other_frames:
            for s in _scan_user_frame_locals_for_sac_sids(uf, target_sids):
                sid_to_idx.setdefault(s, u_idx)
            if len(sid_to_idx) >= len(target_sids):
                break
    if len(sid_to_idx) < len(target_sids):
        for uf, u_idx in reversed(other_frames):
            for s in _scan_user_frame_globals_for_sac_sids(uf, target_sids):
                sid_to_idx.setdefault(s, u_idx)
            if len(sid_to_idx) >= len(target_sids):
                break
    if len(sid_to_idx) < len(target_sids):
        fac_frames = [u_idx for (uf, u_idx) in with_frames if _frame_refs_sac_factory(uf)]
        default_idx = fac_frames[0] if fac_frames else (with_frames[0][1] if with_frames else (len(stack_frames) - 1))
        for s in target_sids:
            sid_to_idx.setdefault(s, default_idx)
    return sid_to_idx


def _ckpt_fifo_push_raw(
    frame: Any, val: Any, queue_tag: Any = "default", plain_guards: _SacGuardTuple = ()
) -> int:
    state = _W6_FRAME_REPLAY.get(frame)
    if state is None:
        state = {"queues": {}, "cursors": {}}
        _W6_FRAME_REPLAY[frame] = state
    q = state["queues"].setdefault(queue_tag, [])
    item_idx = len(q)
    q.append((val, plain_guards))
    return item_idx


def _ckpt_fifo_pop_raw(frame: Any, queue_tag: Any = "default") -> tuple[bool, Any]:
    state = _W6_FRAME_REPLAY.get(frame)
    if state is None:
        return False, None
    items = state["queues"].get(queue_tag)
    if not items:
        return False, None
    tid_fn = getattr(torch._C, "_current_graph_task_id", None)
    gid = int(tid_fn()) if callable(tid_fn) else -1
    ck = (queue_tag, gid)
    idx = state["cursors"].get(ck, 0)
    # #1884-3b: skip entries whose inner SAC mode cached (`MUST_SAVE`) on an outer plain checkpoint!
    while idx < len(items):
        entry = items[idx]
        if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], tuple):
            ev, eg = entry
            if not _all_sac_guards_recompute(eg):
                idx += 1
                continue
            state["cursors"][ck] = idx + 1
            return True, ev
        state["cursors"][ck] = idx + 1
        return True, entry
    state["cursors"][ck] = idx
    return False, None


def _resolve_sac_p1_idx(state: dict[str, Any], sid: int, sac_k: Any, p2_idx: int) -> int:
    """Map Pass-2 `func_counter[sac_k]` (`p2_idx`) back to Pass-1 `sac_i` past inner/parent `MUST_SAVE` hits (`#1872-1c`)."""
    cg_all = state.get("sac_call_guards")
    if not cg_all:
        return int(p2_idx)
    cg = cg_all.get((sid, sac_k))
    if not cg:
        return int(p2_idx)
    short_circuited = sorted(k for k, g in cg.items() if not _all_sac_guards_recompute(g))
    eff = int(p2_idx)
    for k_saved in short_circuited:
        if k_saved <= eff:
            eff += 1
        else:
            break
    return eff


def _get_sac_dispatch_keys(stack: list[tuple[Any, bool]]) -> tuple[
    list[list[tuple[int, Any, Any, int, bool]]],
    list[tuple[int, Any, int]],
    list[int],
    list[int],
    dict[int, int],
]:
    """Inspect active PyTorch SAC `_CachingTorchDispatchMode` / `_CachedTorchDispatchMode` frames & mode stack
    (`#1790-2b`, `#1850-1`, `#1851-2`, `#1860-2b`, `#1872-1b`, `#1872-1c`, `#1884-3b`, `#1886-1`, `#1904-3`, `#1905-1`)."""
    if _SAC_CACHING_CLS is None and _SAC_CACHED_CLS is None:
        return [], [], [], [], {}
    chains: list[list[tuple[int, Any, Any, int, bool]]] = [[]]
    cached_chains: list[list[tuple[int, Any, int]]] = [[]]
    seen_storages: set[int] = set()
    f = sys._getframe(1)
    while f is not None:
        cname = f.f_code.co_name
        if cname == "backend_impl":
            if chains[-1]:
                chains.append([])
            if cached_chains[-1]:
                cached_chains.append([])
        elif cname == "__torch_dispatch__":
            mode = f.f_locals.get("self")
            if _SAC_CACHED_CLS is not None and isinstance(mode, _SAC_CACHED_CLS):
                storage = getattr(mode, "storage", None)
                if storage is not None and "key" in f.f_locals and "idx" in f.f_locals and id(storage) not in seen_storages:
                    seen_storages.add(id(storage))
                    cached_chains[-1].append((id(storage), f.f_locals["key"], int(f.f_locals["idx"])))
            elif _SAC_CACHING_CLS is not None and isinstance(mode, _SAC_CACHING_CLS):
                storage = getattr(mode, "storage", None)
                fc = getattr(mode, "func_counter", None)
                if storage is not None and fc is not None and "func" in f.f_locals:
                    func = f.f_locals["func"]
                    args = f.f_locals.get("args", ())
                    k0 = _SAC_KEY_FN(func, args) if callable(_SAC_KEY_FN) else func
                    i0 = int(fc.get(k0, 0))
                    is_first_sid = id(storage) not in seen_storages
                    if is_first_sid:
                        seen_storages.add(id(storage))
                    chains[-1].append((id(storage), storage, k0, i0, is_first_sid))
        f = f.f_back
    if not chains[-1]:
        chains.pop()
    if not cached_chains[-1]:
        cached_chains.pop()
    # Within each C++ op chain, `f_back` walks outer -> inner mode, so `reversed(ch_c)` puts innermost mode first;
    # across C++ op chains, `cached_chains[0]` is the innermost (callee) op chain (#1886-1).
    cached_candidates: list[tuple[int, Any, int]] = [
        ck for ch_c in cached_chains for ck in reversed(ch_c)
    ]
    py_caching_sids: list[int] = []
    py_cached_sids: list[int] = []
    if callable(_GET_DISP_MODE_STACK):
        for m in reversed(_GET_DISP_MODE_STACK()):
            if _SAC_CACHING_CLS is not None and isinstance(m, _SAC_CACHING_CLS):
                st = getattr(m, "storage", None)
                if st is not None and id(st) not in seen_storages:
                    seen_storages.add(id(st))
                    py_caching_sids.append(id(st))
            elif _SAC_CACHED_CLS is not None and isinstance(m, _SAC_CACHED_CLS):
                st = getattr(m, "storage", None)
                if st is not None and id(st) not in seen_storages:
                    seen_storages.add(id(st))
                    py_cached_sids.append(id(st))
    py_caching_sids.reverse()
    sid_to_idx = _map_sac_sids_to_ckpt_idx([fr for fr, _ in stack], seen_storages)
    return chains, cached_candidates, py_caching_sids, py_cached_sids, sid_to_idx


def _filter_sac_for_ckpt_depth(
    chains: list[list[tuple[int, Any, Any, int, bool]]],
    py_caching_sids: list[int],
    sid_to_idx: dict[int, int],
    target_idx: int,
) -> tuple[
    list[tuple[int, Any, int, _SacGuardTuple]],
    list[int],
    list[tuple[int, Any, int, _SacGuardTuple]],
    _SacGuardTuple,
]:
    """Filter active SAC modes strictly to `sid_to_idx[sid] == target_idx` (`#1904-3` & `#1905-1`)."""
    if not chains and not py_caching_sids:
        return [], [], [], ()
    plain_list: list[tuple[Any, Any, int]] = [
        (st_j, k_j, i_j)
        for ch in chains
        for (sid_j, st_j, k_j, i_j, _) in ch
        if sid_to_idx.get(sid_j, -1) == target_idx
    ]
    plain_guards: _SacGuardTuple = tuple(plain_list) if plain_list else ()
    caching_keys: list[tuple[int, Any, int, _SacGuardTuple]] = []
    call_guards: list[tuple[int, Any, int, _SacGuardTuple]] = []
    for c_idx, ch in enumerate(chains):
        callee_g: list[tuple[Any, Any, int]] = [
            (st_j, k_j, i_j)
            for prev_ch in chains[:c_idx]
            for (sid_j, st_j, k_j, i_j, _) in prev_ch
            if sid_to_idx.get(sid_j, -1) == target_idx
        ]
        caller_g: list[tuple[Any, Any, int]] = [
            (st_j, k_j, i_j)
            for next_ch in chains[c_idx + 1 :]
            for (sid_j, st_j, k_j, i_j, _) in next_ch
            if sid_to_idx.get(sid_j, -1) == target_idx
        ]
        for p_in_ch, (sid0, _st0, k0, i0, is_first_sid) in enumerate(ch):
            if is_first_sid and sid_to_idx.get(sid0, -1) == target_idx:
                sub_g: _SacGuardTuple = tuple(callee_g) if callee_g else ()
                caching_keys.append((sid0, k0, i0, sub_g))
                same_chain_inner = [
                    (st_j, k_j, i_j)
                    for (sid_j, st_j, k_j, i_j, _) in ch[p_in_ch + 1 :]
                    if sid_to_idx.get(sid_j, -1) == target_idx
                ]
                cg_list = same_chain_inner + caller_g
                if cg_list:
                    call_guards.append((sid0, k0, i0, tuple(cg_list)))
    py_sids_j = [sid for sid in py_caching_sids if sid_to_idx.get(sid, -1) == target_idx]
    return caching_keys, py_sids_j, call_guards, plain_guards


def _record_sac_call_guards_on_frame(
    fr: Any,
    call_guards: list[tuple[int, Any, int, _SacGuardTuple]],
) -> None:
    if not call_guards:
        return
    state = _W6_FRAME_REPLAY.get(fr)
    if state is None:
        state = {"queues": {}, "cursors": {}}
        _W6_FRAME_REPLAY[fr] = state
    cg_all = state.setdefault("sac_call_guards", {})
    for sid, sac_k, sac_i, guards in call_guards:
        cg_all.setdefault((sid, sac_k), {})[sac_i] = guards


def _record_sac_keys_on_frame(
    fr: Any,
    caching_keys: list[tuple[int, Any, int, _SacGuardTuple]],
    py_caching_sids: list[int],
    call_guards: list[tuple[int, Any, int, _SacGuardTuple]],
    queue_tag: Any,
    item_idx: int,
    val: Any,
) -> None:
    if not caching_keys and not py_caching_sids and not call_guards:
        return
    state = _W6_FRAME_REPLAY.get(fr)
    if state is None:
        state = {"queues": {}, "cursors": {}}
        _W6_FRAME_REPLAY[fr] = state
    sids = state.setdefault("sac_sids", set())
    if caching_keys:
        smap = state.setdefault("sac_map", {})
        scnt = state.setdefault("sac_rec_counts", {})
        p1_idxs = state.setdefault("sac_p1_indices", {})
        for sid, sac_k, sac_i, sub_g in caching_keys:
            sids.add(sid)
            idx_list = p1_idxs.setdefault((sid, sac_k), [])
            if not idx_list or idx_list[-1] != int(sac_i):
                if int(sac_i) not in idx_list:
                    idx_list.append(int(sac_i))
                    idx_list.sort()
            rc_key = (sid, sac_k, sac_i, queue_tag)
            sub_idx = scnt.get(rc_key, 0)
            scnt[rc_key] = sub_idx + 1
            smap[(sid, sac_k, sac_i, queue_tag, sub_idx)] = (int(item_idx), val, sub_g)
    if call_guards:
        cg_all = state.setdefault("sac_call_guards", {})
        for sid, sac_k, sac_i, guards in call_guards:
            cg_all.setdefault((sid, sac_k), {})[sac_i] = guards
    if py_caching_sids:
        py_q = state.setdefault("sac_py_queues", {})
        for sid in py_caching_sids:
            sids.add(sid)
            py_q.setdefault((sid, queue_tag), []).append((int(item_idx), val))


def _w6_note_sac_noop_if_ckpt() -> None:
    """Record nested SAC/op `call_guards` even on `draw=False` / `any_auto=False` Pass-1 op invocations (`#1872-1c`)."""
    stack = _get_ckpt_frame_stack()
    if not stack:
        return
    chains, _, py_caching_sids, _, sid_to_idx = _get_sac_dispatch_keys(stack)
    if not chains:
        return
    last_rec_idx = -1
    for i, (_, rec) in enumerate(stack):
        if rec:
            last_rec_idx = i
    start = (last_rec_idx + 1) if last_rec_idx >= 0 else 0
    for j in range(start, len(stack)):
        if not stack[j][1]:
            _, _, cg_j, _ = _filter_sac_for_ckpt_depth(chains, py_caching_sids, sid_to_idx, j)
            _record_sac_call_guards_on_frame(stack[j][0], cg_j)


def _w6_ckpt_fifo_step(compute_fn: Any, queue_tag: Any = "default") -> tuple[bool, Any]:
    """Execute `compute_fn()` on normal / Pass-1 calls, or replay typed FIFO across arbitrarily nested checkpoints.

    Keyed per `queue_tag` (`#1672-1c`), exact SAC `(storage_id, sac_key, sac_idx)` (`#1790-2b`, `#1850-1`), nested SAC/op
    short-circuit guards (`#1860-2b`, `#1872-1b`, `#1872-1c`, `#1884-3b`, `#1886-1`, `#1904-3`, `#1905-1`), AND disjoint un-enclosed SAC Python queues (`#1851-2`).
    """
    stack = _get_ckpt_frame_stack()
    if not stack:
        return False, compute_fn()
    chains, cached_candidates, py_caching_sids, py_cached_sids, sid_to_idx = _get_sac_dispatch_keys(stack)
    tid_fn = getattr(torch._C, "_current_graph_task_id", None)
    gid = int(tid_fn()) if callable(tid_fn) else -1
    last_rec_idx = -1
    for i, (_, rec) in enumerate(stack):
        if rec:
            last_rec_idx = i
    if last_rec_idx >= 0:
        r_frame = stack[last_rec_idx][0]
        ok = False
        val = None
        state = _W6_FRAME_REPLAY.get(r_frame)
        sac_sids = state.get("sac_sids", ()) if state is not None else ()
        cached_key = next((ck for ck in cached_candidates if ck[0] in sac_sids), None)
        py_cached_sid = next((ps for ps in py_cached_sids if ps in sac_sids), None)
        if cached_key is not None and state is not None and "sac_map" in state:
            sid, sac_k, sac_i = cached_key
            lag_map = state.setdefault("sac_lag", {})
            lag_key = (sid, sac_k, gid)
            lag = int(lag_map.get(lag_key, 0))
            eff_sac_i = _resolve_sac_p1_idx(state, sid, sac_k, int(sac_i) + lag)
            p1_idxs = state.get("sac_p1_indices", {}).get((sid, sac_k))
            if p1_idxs:
                max_p1_i = p1_idxs[-1]
                while eff_sac_i not in p1_idxs and eff_sac_i < max_p1_i:
                    lag += 1
                    eff_sac_i = _resolve_sac_p1_idx(state, sid, sac_k, int(sac_i) + lag)
                lag_map[lag_key] = lag
            sub_ck = (sid, sac_k, eff_sac_i, queue_tag, gid)
            sub_idx = state.setdefault("sac_cursors", {}).get(sub_ck, 0)
            smap = state["sac_map"]
            while (sid, sac_k, eff_sac_i, queue_tag, sub_idx) in smap:
                ent_s = smap[(sid, sac_k, eff_sac_i, queue_tag, sub_idx)]
                sub_idx += 1
                if len(ent_s) == 3 and not _all_sac_guards_recompute(ent_s[2]):
                    continue
                state["sac_cursors"][sub_ck] = sub_idx
                item_idx, val = ent_s[0], ent_s[1]
                ck_raw = (queue_tag, gid)
                state["cursors"][ck_raw] = max(state["cursors"].get(ck_raw, 0), int(item_idx) + 1)
                ok = True
                break
        elif py_cached_sid is not None and state is not None and "sac_py_queues" in state:
            py_items = state["sac_py_queues"].get((py_cached_sid, queue_tag))
            if py_items:
                py_ck = (py_cached_sid, queue_tag, gid)
                py_idx = state.setdefault("sac_py_cursors", {}).get(py_ck, 0)
                if py_idx < len(py_items):
                    state["sac_py_cursors"][py_ck] = py_idx + 1
                    item_idx, val = py_items[py_idx]
                    ck_raw = (queue_tag, gid)
                    state["cursors"][ck_raw] = max(state["cursors"].get(ck_raw, 0), int(item_idx) + 1)
                    ok = True
        if not ok:
            ok, val = _ckpt_fifo_pop_raw(r_frame, queue_tag)
        if not ok:
            val = compute_fn()
        for j in range(last_rec_idx + 1, len(stack)):
            if not stack[j][1]:
                ck_j, pys_j, cg_j, pg_j = _filter_sac_for_ckpt_depth(chains, py_caching_sids, sid_to_idx, j)
                i_idx = _ckpt_fifo_push_raw(stack[j][0], val, queue_tag, pg_j)
                _record_sac_keys_on_frame(stack[j][0], ck_j, pys_j, cg_j, queue_tag, i_idx, val)
        return True, val
    val = compute_fn()
    for j, (fr, rec) in enumerate(stack):
        if not rec:
            ck_j, pys_j, cg_j, pg_j = _filter_sac_for_ckpt_depth(chains, py_caching_sids, sid_to_idx, j)
            i_idx = _ckpt_fifo_push_raw(fr, val, queue_tag, pg_j)
            _record_sac_keys_on_frame(fr, ck_j, pys_j, cg_j, queue_tag, i_idx, val)
    return False, val


def _w6_ckpt_decision_record_or_replay(compute_bool_fn: Any) -> bool:
    """Record a boolean branch choice (e.g. `packed_w` on Shared-QKV) on Pass 1 and replay identically on Pass 2."""
    _, val = _w6_ckpt_fifo_step(compute_bool_fn, queue_tag="dec")
    return bool(val)


def _w6_ckpt_ring_record_or_replay(
    amax_ring: torch.Tensor,
    s_idx: int,
    force_exact_amax: bool,
    any_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    use_gpu_seed: bool,
    dev: torch.device | None,
) -> tuple[bool, int, bool, torch.Tensor | None, torch.Tensor | None]:
    """Return `(use_exact_path, eff_seed, suppress_ring_update, sr_seed_buf_override, ring_snap_override)`."""
    stack = _get_ckpt_frame_stack()
    if not stack:
        eff_seed = _next_wave6_sr_seed() if (any_sr and auto_sr) else int(sr_seed)
        seeded = _is_ring_site_seeded(amax_ring, s_idx)
        use_exact_path = bool(force_exact_amax) or (not seeded)
        return use_exact_path, eff_seed, False, None, None

    def _make_record() -> tuple[bool, int, torch.Tensor | None, torch.Tensor | None]:
        eff = _next_wave6_sr_seed() if (any_sr and auto_sr) else int(sr_seed)
        seeded = _is_ring_site_seeded(amax_ring, s_idx)
        use_ex = bool(force_exact_amax) or (not seeded)
        s_snap = (
            _snap_gpu_sr_seed_async(dev)
            if (use_gpu_seed and dev is not None and dev.type == "cuda")
            else None
        )
        # #1615-B1-2b: snapshot the active ring (`192-384 B`, 16B-aligned, 0 host syncs) on Pass 1 so warm delayed
        # replay uses the exact Pass-1 slot-4 scale even if a shared ring was rotated before backward!
        with torch.inference_mode(False):
            r_snap = amax_ring.clone() if (not use_ex and _is_real_eager_tensor(amax_ring)) else None
        return bool(use_ex), int(eff), s_snap, r_snap

    replayed, (was_exact, eff_seed, seed_snap, ring_snap) = _w6_ckpt_fifo_step(_make_record, queue_tag=("ring", int(s_idx)))
    if replayed:
        return bool(was_exact), int(eff_seed), True, seed_snap, ring_snap
    return bool(was_exact), int(eff_seed), False, None, None


def _w6_ckpt_col_seed_and_buf(
    key: Any,
    draw: bool,
    use_gpu_seed: bool,
    dev: torch.device,
) -> tuple[int, torch.Tensor]:
    """Return `(col_seed, sr_seed_buf)` with nested-`_CheckpointFrame` FIFO + GPU-seed snapshot replay."""
    default_buf = _lab_gpu_sr_seed_buf(dev) if (use_gpu_seed and dev.type == "cuda") else torch.empty((0,), device=dev, dtype=torch.int32)
    if not draw:
        _w6_note_sac_noop_if_ckpt()
        return 0, default_buf
    if not _get_ckpt_frame_stack():
        return (_next_wave6_sr_seed() & 0x7FFFFFFF), default_buf

    def _make_col() -> tuple[int, torch.Tensor | None]:
        s = _next_wave6_sr_seed() & 0x7FFFFFFF
        snap = _snap_gpu_sr_seed_async(dev) if (use_gpu_seed and dev.type == "cuda") else None
        return s, snap

    replayed, (saved_seed, seed_snap) = _w6_ckpt_fifo_step(_make_col, queue_tag=("col", key))
    if replayed and use_gpu_seed and seed_snap is not None:
        return int(saved_seed), seed_snap
    return int(saved_seed), default_buf


def _w6_ckpt_auto_seed_and_buf(
    key: Any,
    any_auto: bool,
    sr_seed: int,
    use_gpu_seed: bool,
    dev: torch.device,
) -> tuple[int, torch.Tensor | None]:
    """Return `(eff_seed, sr_seed_buf_override)` for ring-less `auto_sr` quantizers under grad checkpointing."""
    if not any_auto:
        _w6_note_sac_noop_if_ckpt()
        return int(sr_seed), None
    if not _get_ckpt_frame_stack():
        return _next_wave6_sr_seed(), None

    def _make_auto() -> tuple[int, torch.Tensor | None]:
        s = _next_wave6_sr_seed()
        snap = _snap_gpu_sr_seed_async(dev) if (use_gpu_seed and dev.type == "cuda") else None
        return s, snap

    replayed, (saved_seed, seed_snap) = _w6_ckpt_fifo_step(_make_auto, queue_tag=("auto", key))
    return int(saved_seed), (seed_snap if (replayed and use_gpu_seed) else None)


def _w6_ckpt_col_seed(key: Any, draw: bool) -> int:
    """Fresh fwd col-SR seed on normal / ckpt-pass-1 calls, the recorded one on ckpt recompute."""
    if not draw:
        _w6_note_sac_noop_if_ckpt()
        return 0
    _, s = _w6_ckpt_fifo_step(lambda: _next_wave6_sr_seed() & 0x7FFFFFFF, queue_tag=("col_s", key))
    return int(s)


def seed_nvfp4_sr_rank(rank: int, base_seed: int = 42) -> int:
    """Seed backward stochastic-rounding PRNG independently per rank (unified with `second_opt.vos.nvfp4_mlp`)."""
    global _WAVE6_SR_STEP_COUNTER, _WAVE6_SR_RANK_SEEDED
    if _native_nvfp4_mod is not None and hasattr(_native_nvfp4_mod, "seed_nvfp4_sr_rank"):
        val = int(_native_nvfp4_mod.seed_nvfp4_sr_rank(int(rank), int(base_seed)))
        _WAVE6_SR_STEP_COUNTER = val
        _WAVE6_SR_RANK_SEEDED = True
        reset_lab_gpu_sr_seed_bufs()  # #1506: lab-owned GPU SR seed buffers restart with the host stream
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            _lab_gpu_sr_seed_buf(torch.device("cuda", torch.cuda.current_device()))
        return val
    h = (
        1337
        ^ ((int(base_seed) * 2654435761) & 0x7FFFFFFF)
        ^ (((int(rank) + 1) * 0x9E3779B9) & 0x7FFFFFFF)
    ) & 0x7FFFFFFF
    _WAVE6_SR_STEP_COUNTER = h if h != 0 else 1337
    _WAVE6_SR_RANK_SEEDED = True
    reset_lab_gpu_sr_seed_bufs()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        _lab_gpu_sr_seed_buf(torch.device("cuda", torch.cuda.current_device()))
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
    """Fast `torch._scaled_mm_v2` NVFP4 dispatch (`gen8b_s14_q1_dropin_plan.md` `[P1-2]`) w/ CPU & `F.scaled_mm` fallback."""
    if not a_fp4.is_cuda:
        with torch.amp.autocast("cpu", enabled=False):
            a_dq = dequantize_nvfp4_reference(a_fp4, sa_blk, sa_glob, use_rht=False)
            b_dq = dequantize_nvfp4_reference(b_fp4_t.t().contiguous(), sb_blk, sb_glob, use_rht=False)
            return (a_dq @ b_dq.t()).to(dtype=output_dtype)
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

    Emits FP32 directly from FP32 Tensor-Core accumulators when `target_dtype in (float32, float16)` so FP32 master
    weights avoid BF16 truncation and FP16 weights avoid `FP32 -> BF16 -> FP16` double-rounding (`#1672-P2`).
    """
    global _NVFP4_FP32_WGRAD_MM_SUPPORTED
    if not a_fp4.is_cuda:
        return _nvfp4_scaled_mm_fast(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, output_dtype=target_dtype)
    if target_dtype in (torch.float32, torch.float16):
        if _NVFP4_FP32_WGRAD_MM_SUPPORTED is True or torch.compiler.is_compiling():
            out = _nvfp4_scaled_mm_fast(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, output_dtype=torch.float32)
            return out.to(dtype=target_dtype) if out.dtype != target_dtype else out
        if _NVFP4_FP32_WGRAD_MM_SUPPORTED is None:
            try:
                out = _nvfp4_scaled_mm_fast(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, output_dtype=torch.float32)
                _NVFP4_FP32_WGRAD_MM_SUPPORTED = True
                return out.to(dtype=target_dtype) if out.dtype != target_dtype else out
            except (RuntimeError, NotImplementedError):
                _NVFP4_FP32_WGRAD_MM_SUPPORTED = False
    out_bf16 = _nvfp4_scaled_mm_fast(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, output_dtype=torch.bfloat16)
    return out_bf16.to(dtype=target_dtype) if out_bf16.dtype != target_dtype else out_bf16


def _materialize_non_inference_ring_view(
    ring: torch.Tensor,
    remapped_inf: dict[Any, Any],
    kept_inf: list[torch.Tensor],
) -> torch.Tensor:
    """Materialize a non-inference `Tensor` view preserving exact `id(ring)` co-owners AND shared `UntypedStorage`
    across `ring.detach()` / sliced views (`#1859-4`, `#1860-4a`, `#1872-5b`)."""
    kept_inf.append(ring)
    id_key = ("id", id(ring))
    hit = remapped_inf.get(id_key)
    if isinstance(hit, torch.Tensor):
        return hit
    with torch.inference_mode(False):
        st = ring.untyped_storage()
        nbytes = int(st.nbytes())
        if nbytes == 0:
            new_r = torch.empty(ring.shape, dtype=ring.dtype, device=ring.device)
        else:
            st_key = ("st", ring.device.type, ring.device.index or 0, int(st.data_ptr()), nbytes)
            base_u8 = remapped_inf.get(st_key)
            if base_u8 is None:
                tmp_u8 = torch.empty(0, dtype=torch.uint8, device=ring.device)
                tmp_u8.set_(st)
                base_u8 = tmp_u8.clone()
                remapped_inf[st_key] = base_u8
            elem_sz = int(ring.element_size())
            if elem_sz > 0 and (nbytes % elem_sz == 0) and (int(base_u8.data_ptr()) % elem_sz == 0):
                new_r = base_u8.view(ring.dtype).as_strided(
                    tuple(ring.shape), tuple(ring.stride()), int(ring.storage_offset())
                )
            else:
                new_r = torch.empty(0, dtype=ring.dtype, device=ring.device).set_(
                    base_u8.untyped_storage(), int(ring.storage_offset()), tuple(ring.shape), tuple(ring.stride())
                )
            if ring.is_conj():
                new_r = new_r.conj()
            if ring.is_neg():
                new_r = torch._neg_view(new_r)
    remapped_inf[id_key] = new_r
    return new_r


def reset_nvfp4_amax_rings(model: nn.Module) -> int:
    """Reset all Wave 6A `amax_ring` buffers across `model` (e.g. on checkpoint load / cooldown exit; `#1787-5`, `#1828-5a`, `#1872-5a,5b`)."""
    count = 0
    seen: set[int] = set()
    remapped_inf: dict[Any, Any] = {}
    kept_inf: list[torch.Tensor] = []
    for mod in _walk_modules_by_id(model):
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        ring = getattr(orig, "_nvfp4_wave6_amax_ring", None)
        if isinstance(ring, torch.Tensor):
            if (not torch.compiler.is_compiling()) and ring.is_inference() and not torch.is_inference_mode_enabled():
                old_ring = ring
                _clear_ring_seeded_cache_for_view(old_ring)
                new_r = _materialize_non_inference_ring_view(old_ring, remapped_inf, kept_inf)
                if "_nvfp4_wave6_amax_ring" in orig._buffers:
                    orig.register_buffer("_nvfp4_wave6_amax_ring", new_r, persistent=False)
                else:
                    setattr(orig, "_nvfp4_wave6_amax_ring", new_r)
                ring = new_r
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
        sr_seed_ptr,            # [1] int32 GPU SR seed buffer (read when USE_GPU_SEED=True)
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
        SR_COL: tl.constexpr = False,   # CroissAttn Gap #1: SR on col (backward-consumed) operand even when row is RTN
        IS_WEIGHT: tl.constexpr = False,
        USE_GPU_SEED: tl.constexpr = False,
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
        if USE_GPU_SEED:
            sr_u32 = sr_u32 ^ tl.load(sr_seed_ptr).to(tl.uint32)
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
            # [A01 / GB-P2-1] Round FP32 weights (ZeRO-1 owner master weights) to BF16 in-register even when
            # USE_RHT=False so owner & peers (BF16 all-gather) produce bit-identical scales/codes/amax, while
            # keeping FP32 activations and grads unrounded when IS_WEIGHT=False (b6a1e0c mirror).
            v0_src = val0.to(tl.bfloat16) if (USE_RHT or (IS_WEIGHT and val0.dtype == tl.float32)) else val0
            v1_src = val1.to(tl.bfloat16) if (USE_RHT or (IS_WEIGHT and val1.dtype == tl.float32)) else val1

        bm_acc = tl.zeros((128, 4), dtype=tl.float32)

        # --- Row-axis 1x16 NVFP4 (two 128x64 atoms) ---
        if NEED_ROW:
            vr0 = tl.dot(v0_src, Q64, out_dtype=tl.float32) if USE_RHT else v0_src.to(tl.float32)
            v3d0 = tl.reshape(vr0, (128, 4, 16))
            bm0 = tl.max(tl.abs(v3d0), axis=2)
            if TRACK_NEXT_AMAX:
                bm_acc = tl.maximum(bm_acc, tl.where((bm0 == bm0) & (bm0 < 3.4e38), bm0, 0.0))
            sb0 = _e4m3_ceil(tl.clamp(bm0 * inv_6_sglob, 0.0, 448.0))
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
                vr1 = tl.dot(v1_src, Q64, out_dtype=tl.float32) if USE_RHT else v1_src.to(tl.float32)
                v3d1 = tl.reshape(vr1, (128, 4, 16))
                bm1 = tl.max(tl.abs(v3d1), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, tl.where((bm1 == bm1) & (bm1 < 3.4e38), bm1, 0.0))
                sb1 = _e4m3_ceil(tl.clamp(bm1 * inv_6_sglob, 0.0, 448.0))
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
                vc0 = tl.dot(vt_top, Q64, out_dtype=tl.float32) if USE_RHT else vt_top.to(tl.float32)
                c3d0 = tl.reshape(vc0, (128, 4, 16))
                bmc0 = tl.max(tl.abs(c3d0), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, tl.where((bmc0 == bmc0) & (bmc0 < 3.4e38), bmc0, 0.0))
                sbc0 = _e4m3_ceil(tl.clamp(bmc0 * inv_6_sglob, 0.0, 448.0))
                sec0 = sbc0.to(tl.float32) * s_glob
                iec0 = tl.where(sec0 > 0.0, 1.0 / sec0, 0.0)
                r16_0 = ra0 * 16 + tl.arange(0, 16).to(tl.int64)
                offs_c0 = (c128[:, None] * r_u16_stride + r16_0[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_0[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d0 * iec0[:, :, None], (128, 64)),
                        sr_col_u32, offs_c0, USE_SR=(USE_SR or SR_COL), USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_0[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

            ra1 = tile_r * 2 + 1
            if ra1 < nr64:
                vc1 = tl.dot(vt_bot, Q64, out_dtype=tl.float32) if USE_RHT else vt_bot.to(tl.float32)
                c3d1 = tl.reshape(vc1, (128, 4, 16))
                bmc1 = tl.max(tl.abs(c3d1), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, tl.where((bmc1 == bmc1) & (bmc1 < 3.4e38), bmc1, 0.0))
                sbc1 = _e4m3_ceil(tl.clamp(bmc1 * inv_6_sglob, 0.0, 448.0))
                sec1 = sbc1.to(tl.float32) * s_glob
                iec1 = tl.where(sec1 > 0.0, 1.0 / sec1, 0.0)
                r16_1 = ra1 * 16 + tl.arange(0, 16).to(tl.int64)
                offs_c1 = (c128[:, None] * r_u16_stride + r16_1[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d1 * iec1[:, :, None], (128, 64)),
                        sr_col_u32, offs_c1, USE_SR=(USE_SR or SR_COL), USE_PTX=USE_PTX,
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
            if max_i32 > 0:
                tl.atomic_max(next_amax_i32_ptr, max_i32, mask=max_i32 > cur_i32)
            elif cur_i32 == 0:
                # #1672-P2: mark real all-zero `R > 0` batches with `-0.0f` (`-2147483648 < 0`) so 4 consecutive
                # all-zero steps age out stale positive history while untouched sites (`nxt == 0`) keep history!
                tl.atomic_cas(next_amax_i32_ptr, 0, -2147483648)

    @triton.jit
    def _rotate_amax_ring_kernel(
        ring_ptr,
        sr_seed_ptr,
        N_SITES: tl.constexpr,
        BLOCK_S: tl.constexpr,
        ADVANCE_SR_SEED: tl.constexpr = False,
    ):
        """1-CTA CUDAGraph-safe 4-step sliding-window GPU `amax_ring` rotator (`~2 us`).

        Layout of `ring_ptr` `[N_SITES, 6]` `int32`:
          - `slots 0..3`: 4-step history of positive FP32 post-RHT amaxes (`-2147483648` `-0.0f` on all-zero batches)
          - `slot 4`: active sliding max `max(h0, h1, h2, h3)`
          - `slot 5`: next-step accumulator (reset to `0` after rotation)
        Sites with `nxt == 0` (skipped backward during `eval()`/`no_grad()` or `R == 0` empty batch) retain history,
        while real all-zero batches (`nxt == -2147483648`) shift `-0.0f` into `h0..h3` and age out prior peaks in 4 steps!
        """
        s = tl.arange(0, BLOCK_S)
        m = s < N_SITES
        base = s * 6
        h0 = tl.load(ring_ptr + base + 0, mask=m, other=0)
        h1 = tl.load(ring_ptr + base + 1, mask=m, other=0)
        h2 = tl.load(ring_ptr + base + 2, mask=m, other=0)
        h3 = tl.load(ring_ptr + base + 3, mask=m, other=0)
        nxt = tl.load(ring_ptr + base + 5, mask=m, other=0)

        has_nxt = nxt != 0
        is_init = (h0 == 0) & (h1 == 0) & (h2 == 0) & (h3 == 0)
        nh0 = tl.where(has_nxt, nxt, h0)
        nh1 = tl.where(has_nxt, tl.where(is_init, nxt, h0), h1)
        nh2 = tl.where(has_nxt, tl.where(is_init, nxt, h1), h2)
        nh3 = tl.where(has_nxt, tl.where(is_init, nxt, h2), h3)
        cur = tl.maximum(tl.maximum(nh0, nh1), tl.maximum(nh2, nh3))

        tl.store(ring_ptr + base + 0, nh0, mask=m)
        tl.store(ring_ptr + base + 1, nh1, mask=m)
        tl.store(ring_ptr + base + 2, nh2, mask=m)
        tl.store(ring_ptr + base + 3, nh3, mask=m)
        tl.store(ring_ptr + base + 4, cur, mask=m)
        tl.store(ring_ptr + base + 5, tl.zeros([BLOCK_S], dtype=tl.int32), mask=m)
        if ADVANCE_SR_SEED:
            # b6a1e0c mirror: advance the per-device GPU SR seed in-kernel (0 extra launches, CUDA-Graph safe).
            sr_u32 = tl.load(sr_seed_ptr).to(tl.uint32)
            sr_nxt = ((sr_u32 * tl.full((), 1664525, tl.uint32)) + tl.full((), 1013904223, tl.uint32)) & tl.full(
                (), 0x7FFFFFFF, tl.uint32
            )
            tl.store(sr_seed_ptr, sr_nxt.to(tl.int32))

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
        s_out = xv.to(x_sum_out_ptr.dtype.element_ty)
        tl.store(x_sum_out_ptr + offs, s_out, mask=m)
        xv = s_out.to(tl.float32)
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

    @triton.jit(do_not_specialize=("sr_seed",))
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
        sr_seed_ptr,            # [1] int32 GPU SR seed buffer (read when USE_GPU_SEED=True)
        R, R_pad, D,
        nc_atoms,               # D // 64
        nr_atoms,               # R_pad // 64
        sr_seed,                # int32 SR seed for the col (backward-consumed) operand (CroissAttn Gap #1)
        USE_RHT: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        SR_COL: tl.constexpr = False,
        USE_GPU_SEED: tl.constexpr = False,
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
        eff_sr_u32 = tl.full((), sr_seed, tl.uint32)
        if USE_GPU_SEED:
            eff_sr_u32 = eff_sr_u32 ^ tl.load(sr_seed_ptr).to(tl.uint32)
        sr_col_u32 = eff_sr_u32 ^ tl.full((), 0x5A5A5A5A, tl.uint32)

        if NEED_ROW:
            vr0 = tl.dot(v0_src, Q64, out_dtype=tl.float32) if USE_RHT else v0_src
            v3d0 = tl.reshape(vr0, (128, 4, 16))
            bm0 = tl.max(tl.abs(v3d0), axis=2)
            sb0 = _e4m3_ceil(tl.clamp(bm0 * inv_6s_row, 0.0, 448.0))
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
                sb1 = _e4m3_ceil(tl.clamp(bm1 * inv_6s_row, 0.0, 448.0))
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
                sbc0 = _e4m3_ceil(tl.clamp(bmc0 * inv_6s_col, 0.0, 448.0))
                sec0 = sbc0.to(tl.float32) * s_glob_col
                iec0 = tl.where(sec0 > 0.0, 1.0 / sec0, 0.0)
                r16_0 = ra0 * 16 + tl.arange(0, 16).to(tl.int64)
                offs_c0 = (c128[:, None] * r_u16_stride + r16_0[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_0[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d0 * iec0[:, :, None], (128, 64)),
                        sr_col_u32, offs_c0, USE_SR=SR_COL, USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_0[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

            ra1 = tile_r * 2 + 1
            if ra1 < nr64:
                vc1 = tl.dot(vt_bot, Q64, out_dtype=tl.float32) if USE_RHT else vt_bot
                c3d1 = tl.reshape(vc1, (128, 4, 16))
                bmc1 = tl.max(tl.abs(c3d1), axis=2)
                sbc1 = _e4m3_ceil(tl.clamp(bmc1 * inv_6s_col, 0.0, 448.0))
                sec1 = sbc1.to(tl.float32) * s_glob_col
                iec1 = tl.where(sec1 > 0.0, 1.0 / sec1, 0.0)
                r16_1 = ra1 * 16 + tl.arange(0, 16).to(tl.int64)
                offs_c1 = (c128[:, None] * r_u16_stride + r16_1[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d1 * iec1[:, :, None], (128, 64)),
                        sr_col_u32, offs_c1, USE_SR=SR_COL, USE_PTX=USE_PTX,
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


_W6_RHT16_ZERO_SYNC_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}
_W6_RHT64_ZERO_SYNC_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}
_W6_RHT16_NEG_MASK: int = (1 << 1) | (1 << 4) | (1 << 6) | (1 << 7) | (1 << 10) | (1 << 12) | (1 << 13) | (1 << 14)


def _norm_w6_dev(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _get_rht16_zero_sync(device: torch.device) -> torch.Tensor:
    """Pure on-device `16x16` RHT `Q16` (`0` H2D host syncs on cold cache under `sync_debug_mode='error'`, `#1672-P2`)."""
    dev = _norm_w6_dev(device)
    key = (dev.type, dev.index)
    compiling = torch.compiler.is_compiling()
    mat = _W6_RHT16_ZERO_SYNC_CACHE.get(key)
    if mat is None or (not compiling and mat.is_inference()):
        def _make() -> torch.Tensor:
            ctx_mgr = torch.cuda.device(dev) if dev.type == "cuda" else torch.amp.autocast("cpu", enabled=False)
            with ctx_mgr:
                idx = torch.arange(16, device=dev, dtype=torch.int32)
                signs = torch.where(((_W6_RHT16_NEG_MASK >> idx) & 1) != 0, -1.0, 1.0)
                rc = idx[:, None] & idx[None, :]
                pop = ((rc & 1) + ((rc >> 1) & 1) + ((rc >> 2) & 1) + ((rc >> 3) & 1)) & 1
                h16 = torch.where(pop != 0, -0.25, 0.25)
                return (signs[:, None] * h16).to(dtype=torch.float32).contiguous()

        if compiling:
            return _make()
        with torch.inference_mode(False):
            mat = _make()
        _W6_RHT16_ZERO_SYNC_CACHE[key] = mat
    return mat


def _get_rht64_zero_sync(device: torch.device) -> torch.Tensor:
    """Pure on-device `64x64` BF16 `block_diag(Q16, Q16, Q16, Q16)` (`0` H2D host syncs on cold cache, `#1672-P2`)."""
    dev = _norm_w6_dev(device)
    key = (dev.type, dev.index)
    compiling = torch.compiler.is_compiling()
    mat = _W6_RHT64_ZERO_SYNC_CACHE.get(key)
    if mat is None or (not compiling and mat.is_inference()):
        def _make64() -> torch.Tensor:
            ctx_mgr = torch.cuda.device(dev) if dev.type == "cuda" else torch.amp.autocast("cpu", enabled=False)
            with ctx_mgr:
                idx64 = torch.arange(64, device=dev, dtype=torch.int32)
                i16 = idx64 & 15
                same_blk = (idx64[:, None] >> 4) == (idx64[None, :] >> 4)
                signs = torch.where(((_W6_RHT16_NEG_MASK >> i16) & 1) != 0, -1.0, 1.0)
                rc = i16[:, None] & i16[None, :]
                pop = ((rc & 1) + ((rc >> 1) & 1) + ((rc >> 2) & 1) + ((rc >> 3) & 1)) & 1
                h = torch.where(pop != 0, -0.25, 0.25)
                q = torch.where(same_blk, signs[:, None] * h, 0.0)
                return q.to(dtype=torch.bfloat16).contiguous()

        if compiling:
            return _make64()
        with torch.inference_mode(False):
            mat = _make64()
        _W6_RHT64_ZERO_SYNC_CACHE[key] = mat
    return mat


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
    use_sr_col: bool = False,
    is_weight: bool = False,
    compute_post_max: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Pure PyTorch reference returning `(q_row, s_row, q_col, s_col, s_global, post_rht_amax)`."""
    R, C = xc.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)

    # #1672-5c: disable CPU FP16/BF16 autocast around FP32 RHT matmuls so BF16 `65536.0` weights never overflow FP16!
    with torch.amp.autocast("cpu", enabled=False):
        # [A01 / GB-P2-1] Round FP32 weights to BF16 before amax/quant (owner == peers bit-for-bit; b6a1e0c mirror).
        xf = xc.to(torch.bfloat16).float() if (is_weight and fuse_mode == 0 and xc.dtype == torch.float32) else xc.float()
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
                x_blk = x_blk @ _get_rht16_zero_sync(xc.device)
            blk_amax = x_blk.abs().max(dim=-1).values
            if compute_post_max and R > 0:
                post_rht_max = max(post_rht_max, _safe_finite_max_scalar(blk_amax))
            s_blk_fp8 = _ceil_e4m3_torch(torch.clamp(blk_amax / (6.0 * s_global), 0.0, 448.0))
            s_eff = s_blk_fp8.float() * s_global
            inv_eff = torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff))
            u = x_blk * inv_eff.unsqueeze(-1)
            if use_sr and u.numel() > 0:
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
                xt_blk = xt_blk @ _get_rht16_zero_sync(xc.device)
            blk_amax = xt_blk.abs().max(dim=-1).values
            if compute_post_max and R > 0:
                post_rht_max = max(post_rht_max, _safe_finite_max_scalar(blk_amax))
            s_blk_fp8 = _ceil_e4m3_torch(torch.clamp(blk_amax / (6.0 * s_global), 0.0, 448.0))
            s_eff = s_blk_fp8.float() * s_global
            inv_eff = torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff))
            u = xt_blk * inv_eff.unsqueeze(-1)
            if (use_sr or use_sr_col) and u.numel() > 0:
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


def _w6_fwd_col_sr(use_bwd_sr: bool) -> bool:
    """Upstream bb0530a `_fwd_col_sr(use_bwd_sr)` (honours `set_nvfp4_fwd_col_sr` / `SECOND_OPT_NVFP4_FWD_COL_SR`)."""
    fn = getattr(_native_nvfp4_mod, "_fwd_col_sr", None) if _native_nvfp4_mod is not None else None
    return bool(fn(bool(use_bwd_sr))) if fn is not None else False


def _contig16(t: torch.Tensor) -> torch.Tensor:
    """Return a 16-byte-aligned contiguous tensor on CUDA so Triton `tt.divisibility=16` holds (0 spills; #1541)."""
    if (type(t) is torch.Tensor or type(t) is nn.Parameter) and (not torch.compiler.is_compiling()):
        if t.is_neg():
            t = t.resolve_neg()
        if t.is_conj():
            t = t.resolve_conj()
        tc = t if t.is_contiguous() else t.contiguous()
        if tc.is_cuda and (tc.data_ptr() & 15) != 0:
            return tc.clone(memory_format=torch.contiguous_format)
        return tc
    if torch.compiler.is_compiling():
        return t.resolve_neg().resolve_conj().contiguous()
    if t.is_neg():
        t = t.resolve_neg()
    if t.is_conj():
        t = t.resolve_conj()
    return t if t.is_contiguous() else t.contiguous()


def _w6_rtn_occupancy_kw(
    num_warps: int,
    any_sr: bool,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """`#1787-3`: Under Triton 3.9 `make_cubin` (`-lineinfo --regAllocOptLevel=2 --gpu-name=sm_103a`), forcing
    `maxnreg=168` spills 16/16 B in `_nvfp4_single_load_128x128_kernel` / `_wave7_nvfp4_bhld_single_load_128x128_kernel`,
    whereas `{}` compiles to 0/0 B spills AND the exact same 168 registers!"""
    del num_warps, any_sr, dtype
    return {}


def _w6_is_capturing(device: torch.device | None = None) -> bool:
    """Operand-device-scoped CUDA-Graph capture check (safe on CPU/meta/uninitialized & Dynamo fullgraph)."""
    if not torch.cuda._initialized or torch.compiler.is_compiling():
        return False
    if device is None:
        return bool(torch._C._cuda_isCurrentStreamCapturing())
    if device.type != "cuda":
        return False
    d_idx = device.index
    if d_idx is None or d_idx == torch._C._cuda_getDevice():
        return bool(torch._C._cuda_isCurrentStreamCapturing())
    return _lab_is_capturing(device)


def _w6_use_gpu_seed(any_sr: bool, device: torch.device | None = None) -> bool:
    """S14 / nv4q capture-only policy: XOR the per-device GPU seed only while CUDA-Graph capturing."""
    return bool(any_sr) and _w6_is_capturing(device)


def _w6_use_gpu_seed_nv4m(any_auto_sr: bool, device: torch.device | None = None) -> bool:
    """`nv4m` policy (#1506): on `b6a1e0c` (`_get_gpu_sr_seed_buf` present), `auto_sr` delayed/w6-rmsnorm paths XOR the
    per-device GPU seed in BOTH eager and capture (while explicit `auto_sr=False` NEVER does); on `bb0530a`, XOR only
    during CUDA-Graph capture so eager stays 100% bit-identical to upstream `bb0530a`."""
    if not bool(any_auto_sr):
        return False
    if device is not None and device.type != "cuda":
        return False
    if _HAS_UPSTREAM_GPU_SR_SEED:
        return bool(torch.cuda.is_available())
    return _w6_is_capturing(device)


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
    use_sr_col: bool = False,
    is_weight: bool = False,
    use_gpu_seed: bool = False,
    sr_seed_buf_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    R, C = xc.shape
    use_sr_col = bool(use_sr_col and need_col)  # #1505-4: no col operand -> no col SR / keep RTN occupancy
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

    q64_mat = _get_rht64_zero_sync(xc.device) if use_rht else xc
    use_ptx = _is_blackwell_cuda(xc.device)
    # Asymmetric warp count on sm_103 (bb0530a mirror): nw=4 for plain/relu2_fwd (0 spills), nw=8 for relu2_bwd.
    # Non-RHT keeps the whole [128,128] tile live without the Q64 dot (255 regs at nw=4) -> nw=8 for 0 spills.
    nw = 8 if (int(fuse_mode) == 2 or not use_rht) else 4

    q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
    s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
    q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u8.view(torch.uint16)
    s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u8.view(-1).view(torch.uint32)

    gpu_sr_on = bool(use_gpu_seed and (use_sr or use_sr_col))
    if gpu_sr_on:
        sr_seed_buf = sr_seed_buf_override if sr_seed_buf_override is not None else _lab_gpu_sr_seed_buf(xc.device)
    else:
        sr_seed_buf = amax_i32_ptr
    with torch.cuda.device(xc.device):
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
            sr_seed_buf,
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
            SR_COL=bool(use_sr_col),
            IS_WEIGHT=bool(is_weight),
            USE_GPU_SEED=gpu_sr_on,
            num_warps=nw,
            **_w6_rtn_occupancy_kw(nw, bool(use_sr) or bool(use_sr_col), xc.dtype),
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

with torch.inference_mode(False):
    _CPU_ZERO_SEED_BUF: torch.Tensor = torch.zeros((1,), device="cpu", dtype=torch.int32)


def _sanitize_persistent_sr_seed_bufs() -> None:
    """Pre-warm & sanitize persistent per-device CUDA SR seed buffers outside `inference_mode` (`#1672-2b`, `#1675`).

    Registered via `torch.cuda._lazy_call` (never initializes CUDA on CPU-only runs!) and invoked on `patch_*` so:
      1) Cold `torch.compile` CUDA traces ALWAYS find a real persistent `int32[1]` tensor in `up_dict`/`lab_dict`
         (0 ephemeral `torch.zeros` baked into FX graphs, 0 dict writes inside `checkpoint` `wrap_body_0`!).
      2) Any inference-contaminated entry (`is_inference() == True` from an earlier `with torch.inference_mode():` call
         into upstream `b6a1e0c` `_get_gpu_sr_seed_buf`) is replaced with a normal non-inference tensor!
    """
    global _CPU_ZERO_SEED_BUF
    if torch.compiler.is_compiling():
        return
    with torch.inference_mode(False):
        if _CPU_ZERO_SEED_BUF.is_inference():
            _CPU_ZERO_SEED_BUF = torch.zeros((1,), device="cpu", dtype=torch.int32)
        if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return
        from . import nvfp4_mlp as _lab_nv4m
        n_dev = torch.cuda.device_count()
        up_dict = getattr(_native_nvfp4_mod, "_GPU_SR_SEED_BUFS", None)
        lab_dict = getattr(_lab_nv4m, "_LAB_GPU_SR_SEED_BUFS", None)
        for idx in range(n_dev):
            dev = torch.device("cuda", idx)
            if isinstance(up_dict, dict):
                for k in (idx, dev):
                    cur = up_dict.get(k)
                    if cur is not None and cur.is_inference():
                        val = cur.detach().clone()
                        up_dict[k] = val
            if isinstance(lab_dict, dict):
                cur_l = lab_dict.get(idx)
                if cur_l is not None and cur_l.is_inference():
                    lab_dict[idx] = cur_l.detach().clone()
            # Ensure at least the persistent buffer for `dev` is materialized now (capture-safe via `_lab_gpu_sr_seed_buf`)
            buf = _lab_gpu_sr_seed_buf(dev)
            if isinstance(lab_dict, dict) and idx not in lab_dict and not buf.is_inference():
                lab_dict[idx] = buf


if hasattr(torch.cuda, "_lazy_call"):
    torch.cuda._lazy_call(_sanitize_persistent_sr_seed_bufs)


def _w6_gpu_seed_buf_for_op(ref: torch.Tensor) -> torch.Tensor:
    """Return the persistent non-inference `int32[1]` GPU SR seed buffer on CUDA (or `_CPU_ZERO_SEED_BUF` on CPU)."""
    if (not torch.compiler.is_compiling()) and not (type(ref) is torch.Tensor or type(ref) is nn.Parameter):
        return torch.empty((1,), device=ref.device, dtype=torch.int32)
    dev = ref.device
    if dev.type == "cpu":
        if not torch.compiler.is_compiling() and _CPU_ZERO_SEED_BUF.is_inference():
            _sanitize_persistent_sr_seed_bufs()
        return _CPU_ZERO_SEED_BUF
    if dev.type == "cuda":
        if torch.compiler.is_compiling():
            from . import nvfp4_mlp as _lab_nv4m
            idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
            norm_dev = torch.device("cuda", idx)
            up_dict = getattr(_native_nvfp4_mod, "_GPU_SR_SEED_BUFS", None)
            if isinstance(up_dict, dict):
                if idx in up_dict:
                    return up_dict[idx]
                if norm_dev in up_dict:
                    return up_dict[norm_dev]
            lab_dict = getattr(_lab_nv4m, "_LAB_GPU_SR_SEED_BUFS", None)
            if isinstance(lab_dict, dict) and idx in lab_dict:
                return lab_dict[idx]
            return torch.zeros((1,), device=norm_dev, dtype=torch.int32)
        _sanitize_persistent_sr_seed_bufs()
        return _lab_gpu_sr_seed_buf(dev)
    return torch.zeros((1,), device=dev, dtype=torch.int32)


@torch.library.custom_op("gb300_lab::w6_bind_ring_handle_v1", mutates_args=())
def _w6_bind_ring_handle_v1(amax_ring: torch.Tensor, sr_seed_buf: torch.Tensor) -> torch.Tensor:
    """Read-only handle binder (`opcheck` clean, `mutates_args=()`) attaching live `(rid, sid)` to an `int32[4]` token."""
    rid = _w6_register_live_ring(amax_ring) if amax_ring.numel() >= NVFP4_RING_SLOTS else 0
    sid = _w6_register_live_seed_buf(sr_seed_buf) if sr_seed_buf.numel() >= 1 else 0
    with torch.inference_mode(False):
        tok = torch.zeros((4,), device=sr_seed_buf.device, dtype=torch.int32)
    _attach_pkt_plan_meta(tok, {"rid": rid, "sid": sid, "rot_done": False, "adv_done": False})
    return tok


@_w6_bind_ring_handle_v1.register_fake
def _(amax_ring: torch.Tensor, sr_seed_buf: torch.Tensor) -> torch.Tensor:
    return torch.empty((4,), device=sr_seed_buf.device, dtype=torch.int32)


@torch.library.custom_op("gb300_lab::w6_rotate_bound_ring_v1", mutates_args=())
def _w6_rotate_bound_ring_v1(handle: torch.Tensor, advance_seed: bool) -> torch.Tensor:
    """Ordered effectful (`MUST_SAVE`) ring+seed rotator keeping `amax_ring._version == 0` & `sbuf._version == 0`."""
    meta = _get_pkt_plan_meta(handle)
    if meta is not None and (not meta.get("rot_done", False)) and (not _is_checkpoint_recomputing()):
        meta["rot_done"] = True
        ring = _w6_lookup_live_ring(int(meta.get("rid", 0)))
        sbuf = _w6_lookup_live_seed_buf(int(meta.get("sid", 0)))
        if ring is not None:
            eff_sbuf = sbuf if (bool(advance_seed) and sbuf is not None) else torch.empty((0,), device=ring.device, dtype=torch.int32)
            _rotate_amax_ring_impl(ring, eff_sbuf)
    with torch.inference_mode(False):
        out = handle.clone()
    if meta is not None:
        _attach_pkt_plan_meta(out, meta)
    return out


@_w6_rotate_bound_ring_v1.register_fake
def _(handle: torch.Tensor, advance_seed: bool) -> torch.Tensor:
    return torch.empty_like(handle)


_register_effectful_op(torch.ops.gb300_lab.w6_rotate_bound_ring_v1.default, _EffectType.ORDERED)


@torch.library.custom_op("gb300_lab::w6_advance_bound_seed_v1", mutates_args=())
def _w6_advance_bound_seed_v1(handle: torch.Tensor) -> torch.Tensor:
    """Ordered effectful (`MUST_SAVE`) capture-gated GPU SR seed advance keeping `sbuf._version == 0` (`#1672-2a`)."""
    meta = _get_pkt_plan_meta(handle)
    if meta is not None and (not meta.get("adv_done", False)) and (not _is_checkpoint_recomputing()):
        meta["adv_done"] = True
        sbuf = _w6_lookup_live_seed_buf(int(meta.get("sid", 0)))
        if sbuf is not None and sbuf.is_cuda and _w6_is_capturing(sbuf.device):
            with _preserve_vc_safe(sbuf):
                torch.ops.gb300_lab.lab_advance_gpu_sr_seed_if_capturing(sbuf)
    with torch.inference_mode(False):
        out = handle.clone()
    if meta is not None:
        _attach_pkt_plan_meta(out, meta)
    return out


@_w6_advance_bound_seed_v1.register_fake
def _(handle: torch.Tensor) -> torch.Tensor:
    return torch.empty(handle.shape, device=handle.device, dtype=handle.dtype)


_register_effectful_op(torch.ops.gb300_lab.w6_advance_bound_seed_v1.default, _EffectType.ORDERED)


def _w6_maybe_advance_gpu_seed(ref: torch.Tensor, use_bwd_sr: bool, need_bwd: bool = True) -> torch.Tensor:
    """Compile- & multi-MLP-safe (`sbuf._version == 0`, `0` dict mutations inside `checkpoint`) GPU SR seed advance."""
    buf = _w6_gpu_seed_buf_for_op(ref)
    if bool(need_bwd) and bool(use_bwd_sr):
        if torch.compiler.is_compiling():
            tok = _w6_bind_ring_handle_v1(_CPU_ZERO_SEED_BUF, buf)
            _w6_advance_bound_seed_v1(tok)
        elif buf.is_cuda and _w6_is_capturing(buf.device) and not _is_checkpoint_recomputing():
            with _preserve_vc_safe(buf):
                torch.ops.gb300_lab.lab_advance_gpu_sr_seed_if_capturing(buf)
    return buf


def _build_seed_pkt_tensor(
    gpu_seed_buf: torch.Tensor,
    host_seed: int,
    gpu_on: bool,
    seed_snap: torch.Tensor | None = None,
) -> torch.Tensor:
    dev = gpu_seed_buf.device
    with torch.inference_mode(False):
        out = torch.empty((4,), device=dev, dtype=torch.int32)
        src = seed_snap[:1] if (seed_snap is not None and seed_snap.numel() > 0) else gpu_seed_buf[:1]
        if dev.type == "cuda":
            with torch.cuda.device(dev):
                if gpu_on and src.numel() > 0:
                    torch.bitwise_xor(src, int(host_seed) & 0x7FFFFFFF, out=out[:1])
                else:
                    out[:1].fill_(int(host_seed) & 0x7FFFFFFF)
            return out
        out.zero_()
        out[0] = ((int(host_seed) ^ int(src[0].item())) & 0x7FFFFFFF) if (gpu_on and src.numel() > 0) else (int(host_seed) & 0x7FFFFFFF)
        return out


@torch.library.custom_op(
    "gb300_lab::w6_draw_sr_seed_pkt_v1", mutates_args=(), tags=(torch.Tag.nondeterministic_seeded,)
)
def _w6_draw_sr_seed_pkt_v1(
    gpu_seed_buf: torch.Tensor,
    draw: bool,
    gpu_policy: int,
    explicit_seed: int,
) -> torch.Tensor:
    """Ordered effectful `int32[4]` SR seed packet (`#1615-B1-1`, `#1615-B1-3b`, `#1672-1b`):
      - `_EffectType.ORDERED` marks this 16B `int32[4]` output `CheckpointPolicy.MUST_SAVE` under compiled `checkpoint`.
      - Participates in `_w6_ckpt_fifo_step(..., queue_tag='pkt')` so EAGER `checkpoint` wrapping a `torch.compile`d
        inner function ALSO replays the exact Pass-1 seed (`#1672-1b`)!
    """
    dev = gpu_seed_buf.device
    pol = int(gpu_policy)
    gpu_on = (
        _w6_use_gpu_seed_nv4m(True, dev)
        if pol == 2
        else (_w6_is_capturing(dev) if pol == 1 else False)
    )
    if not bool(draw):
        return _build_seed_pkt_tensor(gpu_seed_buf, int(explicit_seed) & 0x7FFFFFFF, gpu_on, None)

    def _draw_one() -> tuple[int, torch.Tensor | None]:
        hs = _next_wave6_sr_seed() & 0x7FFFFFFF
        snap = None
        if gpu_on and dev.type == "cuda" and gpu_seed_buf.numel() > 0 and _get_ckpt_frame_stack():
            with torch.inference_mode(False), torch.cuda.device(dev):
                snap = gpu_seed_buf[:1].clone()
        return hs, snap

    replayed, (host_seed, seed_snap) = _w6_ckpt_fifo_step(_draw_one, queue_tag="pkt")
    return _build_seed_pkt_tensor(gpu_seed_buf, int(host_seed), gpu_on, seed_snap if replayed else None)


@_w6_draw_sr_seed_pkt_v1.register_fake
def _(gpu_seed_buf: torch.Tensor, draw: bool, gpu_policy: int, explicit_seed: int) -> torch.Tensor:
    return torch.empty((4,), device=gpu_seed_buf.device, dtype=torch.int32)


_register_effectful_op(torch.ops.gb300_lab.w6_draw_sr_seed_pkt_v1.default, _EffectType.ORDERED)


@torch.library.custom_op(
    "gb300_lab::w6_plan_delayed_v1", mutates_args=(), tags=(torch.Tag.nondeterministic_seeded,)
)
def _w6_plan_delayed_v1(
    amax_ring: torch.Tensor,
    gpu_seed_buf: torch.Tensor,
    site_idx: int,
    num_sites: int,
    force_exact_amax: bool,
    any_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    gpu_policy: int,
    is_bwd_snap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ordered effectful (`MUST_SAVE`, `opcheck`-clean `mutates_args=()`) delayed-ring + SR planner (`#1672-1a..1c`, `#1860-1b`):
      - Runs ONCE on Pass 1 under compiled `checkpoint(use_reentrant=False)`: snapshots `ring_snap = amax_ring.clone()`
        on-stream, records Pass-1 `use_exact` & `rid` on `seed_pkt`, and saves ONLY `(seed_pkt, ring_snap)`.
      - When `is_bwd_snap=True`, resolves `amax_ring` via `_w6_resolve_live_ring_opt` so unmapped / GC'd `ring_bwd`
        NEVER falls back to mutating read-only `ring_bwd` (`rid=0, write_ring=False`).
    """
    s_idx = int(site_idx)
    n_s = max(1, int(num_sites))
    _validate_amax_ring(amax_ring, s_idx + n_s, None)
    dev = amax_ring.device
    pol = int(gpu_policy)
    gpu_on = bool(
        any_sr
        and (
            _w6_use_gpu_seed_nv4m(True, dev)
            if pol == 2
            else (_w6_is_capturing(dev) if pol == 1 else False)
        )
    )
    if is_bwd_snap:
        live_r = _w6_resolve_live_ring_opt(amax_ring)
        rid = _w6_register_live_ring(live_r) if live_r is not None else 0
    else:
        live_r = _w6_resolve_live_ring(amax_ring)
        rid = _w6_register_live_ring(live_r)

    def _plan_one() -> tuple[bool, int, torch.Tensor | None, torch.Tensor]:
        hs = (_next_wave6_sr_seed() & 0x7FFFFFFF) if (any_sr and auto_sr) else (int(sr_seed) & 0x7FFFFFFF)
        all_seeded = all(_is_ring_site_seeded(amax_ring, s_idx + k) for k in range(n_s))
        use_ex = bool(force_exact_amax) or (not all_seeded)
        with torch.inference_mode(False):
            r_snap = amax_ring.clone()
            s_snap = (
                gpu_seed_buf[:1].clone()
                if (gpu_on and dev.type == "cuda" and gpu_seed_buf.numel() > 0 and _get_ckpt_frame_stack())
                else None
            )
        return use_ex, hs, s_snap, r_snap

    replayed, (use_ex, host_seed, seed_snap, ring_snap) = _w6_ckpt_fifo_step(_plan_one, queue_tag=("plan", int(s_idx), int(n_s)))
    seed_pkt = _build_seed_pkt_tensor(gpu_seed_buf, int(host_seed), gpu_on, seed_snap if replayed else None)
    with torch.inference_mode(False):
        ring_snap_out = ring_snap.clone() if replayed else ring_snap
    _attach_pkt_plan_meta(
        seed_pkt,
        {
            "rid": rid,
            "use_exact": bool(use_ex),
            "write_ring": (rid > 0) and (not bool(force_exact_amax)) and (not replayed),
            "exec_count": 0,
        },
    )
    return seed_pkt, ring_snap_out


@_w6_plan_delayed_v1.register_fake
def _(
    amax_ring: torch.Tensor,
    gpu_seed_buf: torch.Tensor,
    site_idx: int,
    num_sites: int,
    force_exact_amax: bool,
    any_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    gpu_policy: int,
    is_bwd_snap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_amax_ring(amax_ring, int(site_idx) + max(1, int(num_sites)), None)
    return (
        torch.empty((4,), device=amax_ring.device, dtype=torch.int32),
        torch.empty(amax_ring.shape, device=amax_ring.device, dtype=amax_ring.dtype),
    )


_register_effectful_op(torch.ops.gb300_lab.w6_plan_delayed_v1.default, _EffectType.ORDERED)


@torch.library.custom_op("gb300_lab::w6_bind_seed_pkt_v1", mutates_args=())
def _w6_bind_seed_pkt_v1(seed_pkt: torch.Tensor, pkt_plan: torch.Tensor) -> torch.Tensor:
    """#1860-1a: Runtime-executed `ORDERED` binder copying `pkt_plan`'s runtime plan metadata onto explicit `seed_pkt`!"""
    with (torch.inference_mode(False) if torch.is_inference_mode_enabled() else contextlib.nullcontext()):
        out = seed_pkt.clone()
    meta = _get_pkt_plan_meta(pkt_plan)
    if meta is not None:
        _attach_pkt_plan_meta(out, dict(meta))
    return out


@_w6_bind_seed_pkt_v1.register_fake
def _(seed_pkt: torch.Tensor, pkt_plan: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(seed_pkt)


_register_effectful_op(torch.ops.gb300_lab.w6_bind_seed_pkt_v1.default, _EffectType.ORDERED)


def _stamp_snap_bwd_header_zero_sync(snap: torch.Tensor, rid: int, seeded_mask: int) -> None:
    if rid <= 0 or not _is_real_eager_tensor(snap) or _w6_is_capturing(snap.device):
        return
    hkey = (snap.device, int(rid), int(seeded_mask))
    hdr = _W6_SNAP_HDR_CACHE.get(hkey)
    if hdr is None:
        if len(_W6_SNAP_HDR_CACHE) > 4096:
            _W6_SNAP_HDR_CACHE.clear()
        with torch.inference_mode(False):
            # Scalar `fill_()` passes `int32` by value in kernel args -> ZERO pageable H2D `cudaMemcpy` syncs even under `sync_debug_mode!=0`!
            hdr = torch.empty((4,), dtype=torch.int32, device=snap.device)
            hdr[0].fill_(_SNAP_BWD_MAGIC)
            hdr[1].fill_(int(rid) & 0x7FFFFFFF)
            hdr[2].fill_((int(rid) >> 31) & 0x7FFFFFFF)
            hdr[3].fill_(int(seeded_mask) & 0x7FFFFFFF)
        _W6_SNAP_HDR_CACHE[hkey] = hdr
    with (torch.inference_mode(False) if torch.is_inference_mode_enabled() else contextlib.nullcontext()):
        snap[0, :4].copy_(hdr)


def _impl_w6_snap_bwd_ring(amax_ring: torch.Tensor, *, _allow_auto_reg_hdr: bool = False) -> torch.Tensor:
    _validate_amax_ring(amax_ring, 1, None)
    pre_rid = _w6_peek_live_ring_rid(amax_ring)

    def _capture_snap() -> tuple[torch.Tensor, int, int, int, tuple[int, ...], bool]:
        live_r = _w6_resolve_live_ring(amax_ring)
        lb_pre, _ = _resolve_base_ring_and_offset(live_r)
        existed = (
            pre_rid > 0
            or (_w6_peek_live_ring_rid(live_r) > 0)
            or (_is_real_eager_tensor(live_r) and _ring_key(lb_pre) in _RING_TOKENS)
        )
        rid = _w6_register_live_ring(live_r)
        seeded_mask = 0
        rot_ep = 0
        site_eps: tuple[int, ...] = ()
        if _is_real_eager_tensor(live_r):
            if live_r.device.type == "cpu":
                lb_c, loff_c = _resolve_base_ring_and_offset(live_r)
                lb_ck = _ring_key(lb_c)
                rot_ep = _RING_ROT_EPOCH.get(lb_ck, 0)
                n_s = int(amax_ring.shape[0])
                site_eps = tuple(int(_SITE_ROT_EPOCH.get((lb_ck, loff_c + k), 0)) for k in range(n_s))
                for k in range(n_s):
                    if int(amax_ring[k, 4].item()) != 0:
                        seeded_mask |= (1 << k)
            else:
                lb, loff = _resolve_base_ring_and_offset(live_r)
                lb_key = _ring_key(lb)
                rot_ep = _RING_ROT_EPOCH.get(lb_key, 0)
                n_s = int(amax_ring.shape[0])
                site_eps = tuple(int(_SITE_ROT_EPOCH.get((lb_key, loff + k), 0)) for k in range(n_s))
                span_mask = (1 << n_s) - 1
                seeded_mask = (_get_live_ring_seeded_mask(lb, lb_key) >> loff) & span_mask
                if seeded_mask == 0 and (lb_key not in _RING_TOKENS or _ring_ver_safe(lb) != 0) and not _w6_is_capturing(live_r.device):
                    for k in range(n_s):
                        if int(amax_ring[k, 4].item()) != 0:
                            seeded_mask |= (1 << k)
                    if seeded_mask:
                        _attach_ring_finalizer(lb, lb_key)
                        _RING_SEEDED_MASK[lb_key] = _RING_SEEDED_MASK.get(lb_key, 0) | (seeded_mask << loff)
                        _RING_SEEDED_VER[lb_key] = _ring_ver_safe(lb)
        with (torch.inference_mode(False) if torch.is_inference_mode_enabled() else contextlib.nullcontext()):
            snap_raw = amax_ring.clone()
        return snap_raw, int(rid), int(seeded_mask), int(rot_ep), site_eps, bool(existed)

    # #1790-2a / #1859-2b / #1860-1c: replay Pass-1 snapshot on recompute (`use_reentrant=False|True` & SAC), and stamp
    # `_SNAP_BWD_MAGIC` AFTER `snap_base.clone()` ONLY for pre-registered rings (or `_exec_snap_bwd_ring`), keeping
    # unregistered `opcheck` clones 100% pure & identical while supporting `use_reentrant=True` + `save_on_cpu()`!
    replayed, (snap_base, rid, seeded_mask, rot_ep, site_eps, existed) = _w6_ckpt_fifo_step(_capture_snap, queue_tag="snap_bwd_ring")
    with (torch.inference_mode(False) if torch.is_inference_mode_enabled() else contextlib.nullcontext()):
        snap = snap_base.clone() if replayed else snap_base
    hooks_active = torch._C._autograd._top_saved_tensors_default_hooks(True) is not None
    if hooks_active and (existed or _allow_auto_reg_hdr):
        _stamp_snap_bwd_header_zero_sync(snap, int(rid), int(seeded_mask))
    _attach_pkt_plan_meta(
        snap,
        {
            "live_rid": int(rid),
            "seeded_mask": int(seeded_mask),
            "rot_epoch": int(rot_ep),
            "site_rot_epochs": site_eps,
        },
    )
    return snap


@torch.library.custom_op("gb300_lab::w6_snap_bwd_ring_v1", mutates_args=())
def _w6_snap_bwd_ring_v1(amax_ring: torch.Tensor) -> torch.Tensor:
    """`ORDERED` immutable `144-384 B` snapshot of `amax_ring` for `ctx.save_for_backward` (`#1694-2a`, `#1860-1c`)."""
    return _impl_w6_snap_bwd_ring(amax_ring, _allow_auto_reg_hdr=False)


@_w6_snap_bwd_ring_v1.register_fake
def _(amax_ring: torch.Tensor) -> torch.Tensor:
    _validate_amax_ring(amax_ring, 1, None)
    return torch.empty(amax_ring.shape, device=amax_ring.device, dtype=amax_ring.dtype)


_register_effectful_op(torch.ops.gb300_lab.w6_snap_bwd_ring_v1.default, _EffectType.ORDERED)


@torch.library.custom_op("gb300_lab::w6_fence_ring_exec_v1", mutates_args=())
def _w6_fence_ring_exec_v1(dep: torch.Tensor) -> torch.Tensor:
    """#1830-1: `0`-byte `ORDERED` fence chaining `*_delayed_exec_v1` outputs into Inductor's `with_effects` token stream
    so Inductor NEVER hoists subsequent ring planners/rotators/snapshots ahead of delayed calibration writes (`0 B` SAC save!)."""
    return dep.new_empty((0,), dtype=torch.int32)


@_w6_fence_ring_exec_v1.register_fake
def _(dep: torch.Tensor) -> torch.Tensor:
    return dep.new_empty((0,), dtype=torch.int32)


_register_effectful_op(torch.ops.gb300_lab.w6_fence_ring_exec_v1.default, _EffectType.ORDERED)


def _exec_snap_bwd_ring(amax_ring: torch.Tensor) -> torch.Tensor:
    if not torch.compiler.is_compiling():
        if _is_real_eager_tensor(amax_ring):
            _w6_register_live_ring(_w6_resolve_live_ring(amax_ring))
        if (
            type(amax_ring) is torch.Tensor
            and torch._C._len_torch_dispatch_stack() == 0
            and not torch._C._is_torch_function_mode_enabled()
        ):
            return _impl_w6_snap_bwd_ring(amax_ring, _allow_auto_reg_hdr=True)
    return _w6_snap_bwd_ring_v1(amax_ring)


class _W6SeededCustomOpDef(CustomOpDef):
    """`CustomOpDef` subclass (`isinstance(op, CustomOpDef) == True` for `opcheck`!) that redirects `torch.compile`
    calls into `MUST_SAVE` `_EffectType.ORDERED` seed/ring planners + pure recomputable `*_exec_v1` ops (`#1672-1`)."""

    _w6_compiled_fn: Any = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        cfn = getattr(self, "_w6_compiled_fn", None)
        if cfn is not None and torch.compiler.is_compiling():
            return cfn(*args, **kwargs)
        return super().__call__(*args, **kwargs)


def _bind_seeded_custom_op(op: CustomOpDef, compiled_fn: Any) -> CustomOpDef:
    op.__class__ = _W6SeededCustomOpDef
    op._w6_compiled_fn = compiled_fn  # type: ignore[attr-defined]
    return op


def _impl_nvfp4_single_load_dual_core(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    auto_sr: bool = False,
    is_weight: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    if int(fuse_mode) == 2:
        if da.shape != x.shape:
            raise ValueError(f"da shape {tuple(da.shape)} != x shape {tuple(x.shape)} for fuse_mode=2")
        if da.device != x.device:
            raise ValueError(f"da device {da.device} != x device {x.device}")
        # #1792-2a: never narrow `h_pre` (`x`) or `da` via autocast on `relu2_bwd` (`7e4` overflows FP16, `1e-8` underflows)!
        prom_dt = torch.promote_types(x.dtype, da.dtype)
        target_dtype = torch.float32 if (x.is_cuda and prom_dt == torch.float64 and _HAS_TRITON) else prom_dt
    else:
        target_dtype = x.dtype if (bool(is_weight) and int(fuse_mode) == 0) else _resolve_cuda_compute_dtype(x)
    xc = _contig16(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
    dac = (
        _contig16(da.to(dtype=target_dtype) if da.dtype != target_dtype else da)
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

    use_sr_col = bool(use_sr_col and need_col)
    any_sr = bool(use_sr or use_sr_col)
    if seed_pkt is not None:
        eff_seed = 0 if xc.is_cuda else (int(seed_pkt[0].item()) if any_sr else 0)
        use_gpu_seed = bool(any_sr and xc.is_cuda)
        sr_seed_snap = seed_pkt if use_gpu_seed else None
    else:
        any_auto = bool(any_sr and auto_sr)
        use_gpu_seed = _w6_use_gpu_seed(any_auto, xc.device)
        eff_seed, sr_seed_snap = _w6_ckpt_auto_seed_and_buf(
            ("w6_dual", xc.device.type, xc.device.index), any_auto, int(sr_seed), use_gpu_seed, xc.device
        )
    if _HAS_TRITON and xc.is_cuda and R > 0 and C > 0 and xc.dtype in (torch.float16, torch.bfloat16, torch.float32):
        N = R * C
        amax_i32 = torch.zeros((1,), device=xc.device, dtype=torch.int32)
        n_amax_progs = min(max(1, _ceil_div(N, 8192)), 592)
        with torch.cuda.device(xc.device):
            _nvfp4_fused_amax_kernel[(n_amax_progs,)](
                xc, dac, amax_i32, N,
                FUSE_MODE=int(fuse_mode),
                BLOCK=8192,
                IS_WEIGHT=bool(is_weight),
                num_warps=8,
            )
        scale_mult = (2.5 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
        return _launch_single_load_cuda(
            xc, dac, amax_i32, amax_i32, scale_mult,
            int(fuse_mode), bool(use_rht), bool(use_sr), eff_seed,
            bool(need_row), bool(need_col), False,
            use_sr_col=bool(use_sr_col), is_weight=bool(is_weight),
            use_gpu_seed=use_gpu_seed, sr_seed_buf_override=sr_seed_snap,
        )

    q_row, s_row, q_col, s_col, s_global, _ = _nvfp4_single_load_pytorch_impl(
        xc, dac, int(fuse_mode), bool(use_rht), bool(use_sr), eff_seed, bool(need_row), bool(need_col),
        use_sr_col=bool(use_sr_col), is_weight=bool(is_weight), compute_post_max=False,
    )
    return q_row, s_row, q_col, s_col, s_global


def _fake_single_load_outputs(x: torch.Tensor, need_row: bool, need_col: bool):
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    R, C = x.shape
    if need_row and (C % 64 != 0):
        raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C}")
    if need_col and (C % 16 != 0):
        raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C}")
    R_pad = _sym_pad_up(R, 64) if need_col else _sym_pad_up(R, 16)
    num_r_tiles = _sym_ceil_div(R_pad, 128)
    num_c_tiles = _sym_ceil_div(C, 128)
    num_c_atoms = _sym_ceil_div(C, 64)
    num_r_atoms = R_pad // 64 if need_col else 1
    q_row = torch.empty((R_pad, C // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((C, R_pad // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    s_global = torch.empty((1,), device=x.device, dtype=torch.float32)
    return q_row, s_row, q_col, s_col, s_global


@torch.library.custom_op("gb300_lab::nvfp4_single_load_dual_exec_v1", mutates_args=())
def _nvfp4_single_load_dual_exec_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    seed_pkt: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure deterministic Dual-Axis NVFP4 quantizer (`mutates_args=()`) consuming explicit `MUST_SAVE` `seed_pkt`."""
    return _impl_nvfp4_single_load_dual_core(
        x, da, fuse_mode, use_rht, use_sr, 0, need_row, need_col, use_sr_col, False, is_weight, seed_pkt
    )


@_nvfp4_single_load_dual_exec_v1.register_fake
def _(
    x: torch.Tensor, da: torch.Tensor, seed_pkt: torch.Tensor, fuse_mode: int,
    use_rht: bool, use_sr: bool, need_row: bool, need_col: bool, use_sr_col: bool = False, is_weight: bool = False,
):
    return _fake_single_load_outputs(x, need_row, need_col)


@torch.library.custom_op("gb300_lab::nvfp4_single_load_dual_v1", mutates_args=(), tags=(torch.Tag.nondeterministic_seeded,))
def _nvfp4_single_load_dual_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    auto_sr: bool = False,
    is_weight: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 2-pass single-load Dual-Axis NVFP4 quantizer (100% bit-exact vs `_nvfp4_quant_dual_v1`)."""
    return _impl_nvfp4_single_load_dual_core(
        x, da, fuse_mode, use_rht, use_sr, sr_seed, need_row, need_col, use_sr_col, auto_sr, is_weight, seed_pkt
    )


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
    use_sr_col: bool = False,
    auto_sr: bool = False,
    is_weight: bool = False,
    seed_pkt: torch.Tensor | None = None,
):
    return _fake_single_load_outputs(x, need_row, need_col)


# Register direct `torch.ops.gb300_lab.nvfp4_single_load_dual_v1` as ORDERED so raw-op callers in compiled `checkpoint`
# save outputs rather than redrawing SR (#1672-1b); Python callers redirect to `w6_draw_sr_seed_pkt_v1` + `*_exec_v1`!
_register_effectful_op(torch.ops.gb300_lab.nvfp4_single_load_dual_v1.default, _EffectType.ORDERED)


def _compiled_single_load_dual(
    x: torch.Tensor, da: torch.Tensor, fuse_mode: int, use_rht: bool, use_sr: bool, sr_seed: int,
    need_row: bool, need_col: bool, use_sr_col: bool = False, auto_sr: bool = False, is_weight: bool = False,
    seed_pkt: torch.Tensor | None = None,
):
    if seed_pkt is None:
        sr_col_eff = bool(use_sr_col and need_col)
        any_sr = bool(use_sr or sr_col_eff)
        any_auto = bool(any_sr and auto_sr)
        pol = 1 if any_auto else 0
        seed_pkt = _w6_draw_sr_seed_pkt_v1(_w6_gpu_seed_buf_for_op(x), any_auto, pol, int(sr_seed))
    return _nvfp4_single_load_dual_exec_v1(
        x, da, seed_pkt, fuse_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight
    )


_bind_seeded_custom_op(_nvfp4_single_load_dual_v1, _compiled_single_load_dual)

_GB300_LAB_W6_AUTOCAST_LIB = torch.library.Library("gb300_lab", "IMPL")


def _w6_cast_cuda_autocast_fp(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if t.is_cuda and t.dtype in (torch.float16, torch.bfloat16, torch.float32) and t.dtype != dt:
        return t.to(dtype=dt)
    return t


def _nvfp4_single_load_dual_exec_autocast_cuda(
    x: torch.Tensor, da: torch.Tensor, seed_pkt: torch.Tensor, fuse_mode: int,
    use_rht: bool, use_sr: bool, need_row: bool, need_col: bool, use_sr_col: bool = False, is_weight: bool = False,
):
    dt = torch.get_autocast_dtype("cuda")
    no_cast = (bool(is_weight) and int(fuse_mode) == 0) or (int(fuse_mode) == 2)
    x_c = x if no_cast else _w6_cast_cuda_autocast_fp(x, dt)
    da_c = da
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_single_load_dual_exec_v1._opoverload(
            x_c, da_c, seed_pkt, fuse_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight
        )


def _nvfp4_single_load_dual_autocast_cuda(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    auto_sr: bool = False,
    is_weight: bool = False,
    seed_pkt: torch.Tensor | None = None,
):
    dt = torch.get_autocast_dtype("cuda")
    no_cast = (bool(is_weight) and int(fuse_mode) == 0) or (int(fuse_mode) == 2)
    x_c = x if no_cast else _w6_cast_cuda_autocast_fp(x, dt)
    da_c = da
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_single_load_dual_v1._opoverload(
            x_c, da_c, fuse_mode, use_rht, use_sr, sr_seed, need_row, need_col, use_sr_col, auto_sr, is_weight, seed_pkt
        )


_GB300_LAB_W6_AUTOCAST_LIB.impl(
    "nvfp4_single_load_dual_exec_v1",
    _nvfp4_single_load_dual_exec_autocast_cuda,
    "AutocastCUDA",
)
_GB300_LAB_W6_AUTOCAST_LIB.impl(
    "nvfp4_single_load_dual_v1",
    _nvfp4_single_load_dual_autocast_cuda,
    "AutocastCUDA",
)


def _rotate_amax_ring_impl(amax_ring: torch.Tensor, sr_seed_buf: torch.Tensor) -> None:
    _validate_amax_ring(amax_ring, 1, None)
    n_sites = int(amax_ring.shape[0])
    adv = bool(sr_seed_buf.numel() > 0)
    if _HAS_TRITON and amax_ring.is_cuda and n_sites > 0:
        block_s = max(1, triton.next_power_of_2(n_sites))
        s_ptr = sr_seed_buf if adv else amax_ring
        with torch.cuda.device(amax_ring.device):
            _rotate_amax_ring_kernel[(1,)](
                amax_ring, s_ptr, N_SITES=n_sites, BLOCK_S=block_s, ADVANCE_SR_SEED=adv, num_warps=1
            )
        _bump_ring_rot_epoch(amax_ring)
        return

    # Pure PyTorch fallback (CPU or no-Triton; #1672-2d: mutates explicit `sr_seed_buf` and preserves `_version`!)
    with _preserve_vc_safe(amax_ring):
        nxt = amax_ring[:, 5].clone()
        has_nxt = nxt != 0
        h0 = amax_ring[:, 0].clone()
        h1 = amax_ring[:, 1].clone()
        h2 = amax_ring[:, 2].clone()
        h3 = amax_ring[:, 3].clone()
        is_init = (h0 == 0) & (h1 == 0) & (h2 == 0) & (h3 == 0)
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
    if adv:
        if sr_seed_buf.dtype != torch.int32:
            raise ValueError(f"Expected int32 sr_seed_buf, got {sr_seed_buf.dtype}")
        ctx_dev = torch.cuda.device(amax_ring.device) if amax_ring.is_cuda else contextlib.nullcontext()
        with ctx_dev, _preserve_vc_safe(sr_seed_buf):
            b0 = sr_seed_buf.as_strided((1,), (1,), int(sr_seed_buf.storage_offset()))
            b0.copy_(((b0.to(torch.int64) * 1664525 + 1013904223) & 0x7FFFFFFF).to(torch.int32))
    _bump_ring_rot_epoch(amax_ring)


@torch.library.custom_op("gb300_lab::nvfp4_rotate_amax_ring_and_seed_v1", mutates_args=("amax_ring", "sr_seed_buf"))
def _nvfp4_rotate_amax_ring_and_seed_v1(amax_ring: torch.Tensor, sr_seed_buf: torch.Tensor) -> None:
    """Compile-aware ring + GPU-seed rotator declaring BOTH `amax_ring` and `sr_seed_buf` mutations (`#1615-B1-3b`)."""
    _rotate_amax_ring_impl(amax_ring, sr_seed_buf)
    _bump_expected_ring_ver(amax_ring)


@_nvfp4_rotate_amax_ring_and_seed_v1.register_fake
def _(amax_ring: torch.Tensor, sr_seed_buf: torch.Tensor) -> None:
    _validate_amax_ring(amax_ring, 1, None)
    return None


@torch.library.custom_op("gb300_lab::nvfp4_rotate_amax_ring_v1", mutates_args=("amax_ring",))
def _nvfp4_rotate_amax_ring_v1(amax_ring: torch.Tensor) -> None:
    """In-place 1-CTA rotation of `[N_SITES, 6]` `int32` 4-step sliding-window GPU `amax_ring` (`#1680-3`: mutates ONLY `amax_ring`)."""
    _rotate_amax_ring_impl(amax_ring, torch.empty((0,), device=amax_ring.device, dtype=torch.int32))
    _bump_expected_ring_ver(amax_ring)


@_nvfp4_rotate_amax_ring_v1.register_fake
def _(amax_ring: torch.Tensor) -> None:
    _validate_amax_ring(amax_ring, 1, None)
    return None


def _compiled_rotate_ring(amax_ring: torch.Tensor) -> None:
    tok = _w6_bind_ring_handle_v1(amax_ring, _w6_gpu_seed_buf_for_op(amax_ring))
    _w6_rotate_bound_ring_v1(tok, True)
    return None


class _W6RotateRingCustomOpDef(CustomOpDef):
    def __call__(self, amax_ring: torch.Tensor) -> None:
        if torch.compiler.is_compiling():
            return _compiled_rotate_ring(amax_ring)
        return _nvfp4_rotate_amax_ring_and_seed_v1(amax_ring, _w6_gpu_seed_buf_for_op(amax_ring))


_nvfp4_rotate_amax_ring_v1.__class__ = _W6RotateRingCustomOpDef


def _impl_nvfp4_single_load_delayed_core(
    x: torch.Tensor,
    da: torch.Tensor,
    ring_read: torch.Tensor,
    live_ring: torch.Tensor | None,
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
    use_sr_col: bool = False,
    is_weight: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    s_idx = int(site_idx)
    if s_idx < 0:
        raise ValueError(f"site_idx={s_idx} must be >= 0")
    _validate_amax_ring(ring_read, s_idx + 1, x.device)
    if int(fuse_mode) == 2:
        if da.shape != x.shape:
            raise ValueError(f"da shape {tuple(da.shape)} != x shape {tuple(x.shape)} for fuse_mode=2")
        if da.device != x.device:
            raise ValueError(f"da device {da.device} != x device {x.device}")
        prom_dt = torch.promote_types(x.dtype, da.dtype)
        target_dtype = torch.float32 if (x.is_cuda and prom_dt == torch.float64 and _HAS_TRITON) else prom_dt
    else:
        target_dtype = x.dtype if (bool(is_weight) and int(fuse_mode) == 0) else _resolve_cuda_compute_dtype(x)
    xc = _contig16(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
    dac = (
        _contig16(da.to(dtype=target_dtype) if da.dtype != target_dtype else da)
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

    use_sr_col = bool(use_sr_col and need_col)
    any_sr = bool(use_sr or use_sr_col)
    pkt_meta = _get_pkt_plan_meta(seed_pkt)
    if pkt_meta is not None:
        is_reexec = int(pkt_meta.get("exec_count", 0)) > 0
        pkt_meta["exec_count"] = int(pkt_meta.get("exec_count", 0)) + 1
        use_exact_path = bool(pkt_meta["use_exact"])
        suppress_ring_update = is_reexec or (not bool(pkt_meta.get("write_ring", True)))
        eff_live_ring = _w6_lookup_live_ring(int(pkt_meta.get("rid", 0))) if not suppress_ring_update else None
        eff_seed = 0 if xc.is_cuda else (int(seed_pkt[0].item()) if (seed_pkt is not None and any_sr) else 0)
        use_gpu_seed = bool(any_sr and xc.is_cuda)
        sr_seed_snap = seed_pkt if use_gpu_seed else None
    elif seed_pkt is not None:
        eff_live_ring = live_ring
        # #1790-1b: decide cold-vs-delayed strictly from `ring_read` (never `eff_live_ring`, which may have been reset)!
        seeded_now = _is_ring_site_seeded(ring_read, s_idx)
        use_exact_path = bool(force_exact_amax) or (not seeded_now)
        suppress_ring_update = _is_checkpoint_recomputing() or (eff_live_ring is None)
        eff_seed = 0 if xc.is_cuda else (int(seed_pkt[0].item()) if any_sr else 0)
        use_gpu_seed = bool(any_sr and xc.is_cuda)
        sr_seed_snap = seed_pkt if use_gpu_seed else None
    else:
        eff_live_ring = live_ring
        use_gpu_seed = _w6_use_gpu_seed_nv4m(bool(auto_sr) and any_sr, xc.device)
        use_exact_path, eff_seed, suppress_ring_update, sr_seed_snap, snap_ov = _w6_ckpt_ring_record_or_replay(
            ring_read, s_idx, force_exact_amax, any_sr, bool(auto_sr), int(sr_seed), use_gpu_seed, xc.device
        )
        if snap_ov is not None:
            ring_read = snap_ov
        if eff_live_ring is None:
            suppress_ring_update = True

    if _HAS_TRITON and xc.is_cuda and R > 0 and C > 0 and xc.dtype in (torch.float16, torch.bfloat16, torch.float32):
        if use_exact_path:
            N = R * C
            amax_i32 = torch.zeros((1,), device=xc.device, dtype=torch.int32)
            n_amax_progs = min(max(1, _ceil_div(N, 8192)), 592)
            with torch.cuda.device(xc.device):
                _nvfp4_fused_amax_kernel[(n_amax_progs,)](
                    xc, dac, amax_i32, N,
                    FUSE_MODE=int(fuse_mode),
                    BLOCK=8192,
                    IS_WEIGHT=bool(is_weight),
                    num_warps=8,
                )
            scale_mult = (2.5 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
            write_ring = (not bool(force_exact_amax)) and (not suppress_ring_update) and (eff_live_ring is not None)
            if write_ring and eff_live_ring is not None:
                with _preserve_vc_safe(eff_live_ring):
                    eff_live_ring[s_idx, 5:6].zero_()
                nxt_ptr = eff_live_ring[s_idx, 5:6]
            else:
                nxt_ptr = amax_i32
            res = _launch_single_load_cuda(
                xc, dac, amax_i32, nxt_ptr, scale_mult,
                int(fuse_mode), bool(use_rht), bool(use_sr), eff_seed,
                bool(need_row), bool(need_col), write_ring,
                use_sr_col=bool(use_sr_col), is_weight=bool(is_weight),
                use_gpu_seed=use_gpu_seed, sr_seed_buf_override=sr_seed_snap,
            )
            if write_ring and eff_live_ring is not None:
                _seed_ring_from_slot5(eff_live_ring, s_idx)
                if not _w6_is_capturing(xc.device):
                    _mark_ring_site_seeded(eff_live_ring, s_idx)
            return res

        scale_mult = float(headroom) / NVFP4_MAX_PRODUCT
        track_nxt = (not suppress_ring_update) and (eff_live_ring is not None)
        nxt_ptr_d = eff_live_ring[s_idx, 5:6] if (track_nxt and eff_live_ring is not None) else ring_read[s_idx, 4:5]
        return _launch_single_load_cuda(
            xc, dac, ring_read[s_idx, 4:5], nxt_ptr_d, scale_mult,
            int(fuse_mode), bool(use_rht), bool(use_sr), eff_seed,
            bool(need_row), bool(need_col), track_nxt, is_delayed=True, use_sr_col=bool(use_sr_col),
            is_weight=bool(is_weight), use_gpu_seed=use_gpu_seed, sr_seed_buf_override=sr_seed_snap,
        )

    # Pure PyTorch reference fallback (CPU or R == 0; #1672-3b: cold empty `R == 0` NEVER seeds/burns calibration!)
    if use_exact_path:
        want_pm = (not force_exact_amax) and (not suppress_ring_update) and (eff_live_ring is not None) and (R > 0 and C > 0)
        q_row, s_row, q_col, s_col, s_global, post_max = _nvfp4_single_load_pytorch_impl(
            xc, dac, int(fuse_mode), bool(use_rht), bool(use_sr), eff_seed, bool(need_row), bool(need_col),
            s_global_override=None, use_sr_col=bool(use_sr_col), is_weight=bool(is_weight), compute_post_max=want_pm,
        )
        if want_pm and eff_live_ring is not None:
            pm_i32 = _float_to_pos_i32(post_max)
            val_i32 = pm_i32 if pm_i32 != 0 else _RING_ZERO_SEEDED_SENTINEL
            already_seeded = _is_ring_site_seeded(eff_live_ring, s_idx) or (int(eff_live_ring[s_idx, 4].item()) != 0)
            with _preserve_vc_safe(eff_live_ring):
                if already_seeded:
                    if pm_i32 > 0:
                        cur5 = eff_live_ring[s_idx, :5]
                        eff_live_ring[s_idx, :5].copy_(torch.clamp_min(cur5, pm_i32))
                else:
                    eff_live_ring[s_idx, :5] = val_i32
                    eff_live_ring[s_idx, 5] = 0
            if not _w6_is_capturing(xc.device):
                _mark_ring_site_seeded(eff_live_ring, s_idx)
        return q_row, s_row, q_col, s_col, s_global

    active_f32 = ring_read[s_idx, 4:5].view(torch.float32).to(device=xc.device)
    s_glob_override = torch.where(
        active_f32 > 0.0,
        torch.clamp(active_f32 * (float(headroom) / NVFP4_MAX_PRODUCT), min=1e-12),
        torch.full_like(active_f32, 1.0 / 6.0),
    )
    want_pm = (not suppress_ring_update) and (eff_live_ring is not None) and (R > 0 and C > 0)
    q_row, s_row, q_col, s_col, s_global, post_max = _nvfp4_single_load_pytorch_impl(
        xc, dac, int(fuse_mode), bool(use_rht), bool(use_sr), eff_seed, bool(need_row), bool(need_col),
        s_global_override=s_glob_override, use_sr_col=bool(use_sr_col), is_weight=bool(is_weight), compute_post_max=want_pm,
    )
    if want_pm and eff_live_ring is not None:
        with _preserve_vc_safe(eff_live_ring):
            if post_max > 0.0:
                post_i32 = _float_to_pos_i32(post_max)
                torch.clamp_min_(eff_live_ring[s_idx, 5:6], post_i32)
            else:
                cur5 = eff_live_ring[s_idx, 5:6]
                eff_live_ring[s_idx, 5:6].copy_(torch.where(cur5 == 0, torch.full_like(cur5, _RING_ZERO_SEEDED_SENTINEL), cur5))
    return q_row, s_row, q_col, s_col, s_global


@torch.library.custom_op("gb300_lab::nvfp4_single_load_delayed_exec_v1", mutates_args=())
def _nvfp4_single_load_delayed_exec_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    ring_snap: torch.Tensor,
    seed_pkt: torch.Tensor,
    site_idx: int,
    headroom: float,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recomputable delayed NVFP4 quantizer (`mutates_args=()`) consuming `MUST_SAVE` `(seed_pkt, ring_snap)`."""
    return _impl_nvfp4_single_load_delayed_core(
        x, da, ring_snap, None, site_idx, headroom, fuse_mode, use_rht, use_sr, False, 0,
        need_row, need_col, force_exact_amax, use_sr_col, is_weight, seed_pkt,
    )


@_nvfp4_single_load_delayed_exec_v1.register_fake
def _(
    x: torch.Tensor, da: torch.Tensor, ring_snap: torch.Tensor, seed_pkt: torch.Tensor,
    site_idx: int, headroom: float, fuse_mode: int, use_rht: bool, use_sr: bool,
    need_row: bool, need_col: bool, force_exact_amax: bool, use_sr_col: bool = False, is_weight: bool = False,
):
    _validate_amax_ring(ring_snap, int(site_idx) + 1, x.device)
    return _fake_single_load_outputs(x, need_row, need_col)


# #1790-1d: mark `nvfp4_single_load_delayed_exec_v1` impure for FX DCE (`Graph.eliminate_dead_code()` & Inductor)
# WITHOUT setting `_EffectType.ORDERED` (so SAC `PREFER_RECOMPUTE` still recomputes quantized activations!).
_torch_fx.node.has_side_effect(torch.ops.gb300_lab.nvfp4_single_load_delayed_exec_v1)
_torch_fx.node.has_side_effect(torch.ops.gb300_lab.nvfp4_single_load_delayed_exec_v1.default)


def _contig_bwd_snap_ring(ring_bwd: torch.Tensor) -> torch.Tensor:
    """#1882-2c: materialize a contiguous copy if `saved_tensors_hooks` unpacked a non-contiguous `ring_bwd` view."""
    if ring_bwd.is_contiguous():
        return ring_bwd
    meta = _get_pkt_plan_meta(ring_bwd)
    with torch.inference_mode(False):
        rc = ring_bwd.contiguous()
    if meta is not None:
        _attach_pkt_plan_meta(rc, dict(meta))
    return rc


@torch.library.custom_op(
    "gb300_lab::nvfp4_single_load_bwd_snap_v1", mutates_args=(), tags=(torch.Tag.nondeterministic_seeded,)
)
def _nvfp4_single_load_bwd_snap_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    ring_bwd: torch.Tensor,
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
    use_sr_col: bool = False,
    is_weight: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read-only `ring_bwd` backward quantizer (`#1790-1a`: `mutates_args=()`, `ring_bwd._version == 0` across
    `retain_graph=True` 2nd+ backward while redirecting calibration writes to resolved `live_ring`!)."""
    rb = _contig_bwd_snap_ring(ring_bwd)
    return _impl_nvfp4_single_load_delayed_core(
        x, da, rb, _w6_resolve_live_ring_opt(rb), site_idx, headroom, fuse_mode,
        use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col, is_weight, seed_pkt,
    )


@_nvfp4_single_load_bwd_snap_v1.register_fake
def _(
    x: torch.Tensor, da: torch.Tensor, ring_bwd: torch.Tensor, site_idx: int, headroom: float,
    fuse_mode: int, use_rht: bool, use_sr: bool, auto_sr: bool, sr_seed: int,
    need_row: bool, need_col: bool, force_exact_amax: bool, use_sr_col: bool = False, is_weight: bool = False,
    seed_pkt: torch.Tensor | None = None,
):
    if ring_bwd.ndim != 2 or ring_bwd.shape[1] != NVFP4_RING_SLOTS or ring_bwd.dtype != torch.int32:
        raise ValueError(f"Expected ring_bwd [N_SITES, {NVFP4_RING_SLOTS}] int32, got {tuple(ring_bwd.shape)} {ring_bwd.dtype}")
    if int(ring_bwd.shape[0]) < int(site_idx) + 1 or ring_bwd.device != x.device:
        _validate_amax_ring(ring_bwd.contiguous(), int(site_idx) + 1, x.device)
    return _fake_single_load_outputs(x, need_row, need_col)


_torch_fx.node.has_side_effect(torch.ops.gb300_lab.nvfp4_single_load_bwd_snap_v1)
_torch_fx.node.has_side_effect(torch.ops.gb300_lab.nvfp4_single_load_bwd_snap_v1.default)


@torch.library.custom_op("gb300_lab::nvfp4_single_load_delayed_v1", mutates_args=("amax_ring",), tags=(torch.Tag.nondeterministic_seeded,))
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
    use_sr_col: bool = False,
    is_weight: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass zero-`amax` single-load Dual-Axis NVFP4 quantizer backed by 4-step GPU `amax_ring`."""
    res = _impl_nvfp4_single_load_delayed_core(
        x, da, amax_ring, _w6_resolve_live_ring(amax_ring), site_idx, headroom, fuse_mode, use_rht, use_sr, auto_sr, sr_seed,
        need_row, need_col, force_exact_amax, use_sr_col, is_weight, seed_pkt,
    )
    _bump_expected_ring_ver(amax_ring)
    return res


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
    use_sr_col: bool = False,
    is_weight: bool = False,
    seed_pkt: torch.Tensor | None = None,
):
    _validate_amax_ring(amax_ring, int(site_idx) + 1, x.device)
    return _fake_single_load_outputs(x, need_row, need_col)


def _compiled_single_load_delayed(
    x: torch.Tensor, da: torch.Tensor, amax_ring: torch.Tensor, site_idx: int, headroom: float,
    fuse_mode: int, use_rht: bool, use_sr: bool, auto_sr: bool, sr_seed: int,
    need_row: bool, need_col: bool, force_exact_amax: bool, use_sr_col: bool = False, is_weight: bool = False,
    seed_pkt: torch.Tensor | None = None,
):
    sr_col_eff = bool(use_sr_col and need_col)
    any_sr = bool((use_sr or sr_col_eff) and (need_row or need_col))
    pol = 2 if bool(auto_sr) else 0
    pkt_plan, ring_snap = _w6_plan_delayed_v1(
        amax_ring, _w6_gpu_seed_buf_for_op(x), int(site_idx), 1,
        bool(force_exact_amax), any_sr, bool(auto_sr), int(sr_seed), pol, False,
    )
    eff_pkt = _w6_bind_seed_pkt_v1(seed_pkt, pkt_plan) if seed_pkt is not None else pkt_plan
    outs = _nvfp4_single_load_delayed_exec_v1(
        x, da, ring_snap, eff_pkt, int(site_idx), float(headroom), int(fuse_mode),
        bool(use_rht), bool(use_sr), bool(need_row), bool(need_col),
        bool(force_exact_amax), bool(use_sr_col), bool(is_weight),
    )
    _ = _w6_fence_ring_exec_v1(outs[4])
    return outs


def _compiled_single_load_bwd_snap(
    x: torch.Tensor, da: torch.Tensor, ring_bwd: torch.Tensor, site_idx: int, headroom: float,
    fuse_mode: int, use_rht: bool, use_sr: bool, auto_sr: bool, sr_seed: int,
    need_row: bool, need_col: bool, force_exact_amax: bool, use_sr_col: bool = False, is_weight: bool = False,
    seed_pkt: torch.Tensor | None = None,
):
    sr_col_eff = bool(use_sr_col and need_col)
    any_sr = bool((use_sr or sr_col_eff) and (need_row or need_col))
    pol = 2 if bool(auto_sr) else 0
    pkt_plan, ring_snap = _w6_plan_delayed_v1(
        ring_bwd, _w6_gpu_seed_buf_for_op(x), int(site_idx), 1,
        bool(force_exact_amax), any_sr, bool(auto_sr), int(sr_seed), pol, True,
    )
    eff_pkt = _w6_bind_seed_pkt_v1(seed_pkt, pkt_plan) if seed_pkt is not None else pkt_plan
    outs = _nvfp4_single_load_delayed_exec_v1(
        x, da, ring_snap, eff_pkt, int(site_idx), float(headroom), int(fuse_mode),
        bool(use_rht), bool(use_sr), bool(need_row), bool(need_col),
        bool(force_exact_amax), bool(use_sr_col), bool(is_weight),
    )
    _ = _w6_fence_ring_exec_v1(outs[4])
    return outs


_bind_seeded_custom_op(_nvfp4_single_load_delayed_v1, _compiled_single_load_delayed)
_bind_seeded_custom_op(_nvfp4_single_load_bwd_snap_v1, _compiled_single_load_bwd_snap)


def _nvfp4_single_load_delayed_exec_autocast_cuda(
    x: torch.Tensor, da: torch.Tensor, ring_snap: torch.Tensor, seed_pkt: torch.Tensor,
    site_idx: int, headroom: float, fuse_mode: int, use_rht: bool, use_sr: bool,
    need_row: bool, need_col: bool, force_exact_amax: bool, use_sr_col: bool = False, is_weight: bool = False,
):
    dt = torch.get_autocast_dtype("cuda")
    no_cast = (bool(is_weight) and int(fuse_mode) == 0) or (int(fuse_mode) == 2)
    x_c = x if no_cast else _w6_cast_cuda_autocast_fp(x, dt)
    da_c = da
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_single_load_delayed_exec_v1._opoverload(
            x_c, da_c, ring_snap, seed_pkt, site_idx, headroom, fuse_mode,
            use_rht, use_sr, need_row, need_col, force_exact_amax, use_sr_col, is_weight,
        )


def _nvfp4_single_load_bwd_snap_autocast_cuda(
    x: torch.Tensor, da: torch.Tensor, ring_bwd: torch.Tensor,
    site_idx: int, headroom: float, fuse_mode: int, use_rht: bool, use_sr: bool,
    auto_sr: bool, sr_seed: int, need_row: bool, need_col: bool,
    force_exact_amax: bool, use_sr_col: bool = False, is_weight: bool = False,
    seed_pkt: torch.Tensor | None = None,
):
    dt = torch.get_autocast_dtype("cuda")
    no_cast = (bool(is_weight) and int(fuse_mode) == 0) or (int(fuse_mode) == 2)
    x_c = x if no_cast else _w6_cast_cuda_autocast_fp(x, dt)
    da_c = da
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_single_load_bwd_snap_v1._opoverload(
            x_c, da_c, ring_bwd, site_idx, headroom, fuse_mode,
            use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col, is_weight, seed_pkt,
        )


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
    use_sr_col: bool = False,
    is_weight: bool = False,
    seed_pkt: torch.Tensor | None = None,
):
    dt = torch.get_autocast_dtype("cuda")
    no_cast = (bool(is_weight) and int(fuse_mode) == 0) or (int(fuse_mode) == 2)
    x_c = x if no_cast else _w6_cast_cuda_autocast_fp(x, dt)
    da_c = da
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_single_load_delayed_v1._opoverload(
            x_c, da_c, amax_ring, site_idx, headroom, fuse_mode,
            use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col, is_weight, seed_pkt,
        )


_GB300_LAB_W6_AUTOCAST_LIB.impl(
    "nvfp4_single_load_bwd_snap_v1",
    _nvfp4_single_load_bwd_snap_autocast_cuda,
    "AutocastCUDA",
)


_GB300_LAB_W6_AUTOCAST_LIB.impl(
    "nvfp4_single_load_delayed_exec_v1",
    _nvfp4_single_load_delayed_exec_autocast_cuda,
    "AutocastCUDA",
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
    use_sr_col: bool = False,
    auto_sr: bool = False,
    is_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Public exact 2-pass single-load Dual-Axis NVFP4 quantizer (`torch.equal` parity vs `_nvfp4_quant_dual_v1`)."""
    da_arg = da if (da is not None and int(fuse_mode) == 2) else x.new_empty((0,))
    return _nvfp4_single_load_dual_v1(
        x, da_arg, int(fuse_mode), bool(use_rht), bool(use_sr), int(sr_seed), bool(need_row), bool(need_col),
        bool(use_sr_col), bool(auto_sr), bool(is_weight),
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
    use_sr_col: bool = False,
    is_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Public 1-pass zero-`amax` single-load Dual-Axis NVFP4 quantizer backed by GPU `amax_ring`."""
    da_arg = da if (da is not None and int(fuse_mode) == 2) else x.new_empty((0,))
    return _nvfp4_single_load_delayed_v1(
        x, da_arg, amax_ring, int(site_idx), float(headroom), int(fuse_mode),
        bool(use_rht), bool(use_sr), bool(auto_sr), int(sr_seed),
        bool(need_row), bool(need_col), bool(force_exact_amax), bool(use_sr_col), bool(is_weight),
    )


def _impl_wave6_fused_rmsnorm_nvfp4_core(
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
    use_sr_col: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    R, D = x.shape
    if D <= 0 or (D % 64 != 0):
        raise ValueError(f"Wave 6A Fused RMSNorm+NVFP4 requires D > 0 and D % 64 == 0, got D={D}")
    if has_residual:
        if residual.shape != x.shape:
            raise ValueError(f"residual shape {tuple(residual.shape)} != x shape {tuple(x.shape)}")
        if residual.device != x.device:
            raise ValueError(f"residual device {residual.device} != x device {x.device}")
    if weight.ndim != 1 or weight.shape[0] != D:
        raise ValueError(f"Expected 1D RMSNorm weight of shape ({D},), got {tuple(weight.shape)}")
    if weight.device != x.device:
        raise ValueError(f"weight device {weight.device} != x device {x.device}")
    # #1790-3a & #330: residual highway `x_sum = x + residual` widens `fp16 -> bf16` under `bf16` autocast, NEVER narrows `fp32`/`fp64`!
    if has_residual:
        x_dt_eff = (
            torch.bfloat16
            if (x.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16 and x.dtype == torch.float16)
            else x.dtype
        )
        r_dt_eff = (
            torch.bfloat16
            if (residual.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16 and residual.dtype == torch.float16)
            else residual.dtype
        )
        target_dtype = torch.promote_types(x_dt_eff, r_dt_eff)
    else:
        target_dtype = _resolve_cuda_compute_dtype(x)
    xc = _contig16(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
    rc = (
        _contig16(residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual)
        if has_residual
        else xc
    )
    wc = _contig16(weight)
    sr_col_on = bool(use_sr_col and need_col)
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    triton_fp = (torch.float16, torch.bfloat16, torch.float32)

    if not (_HAS_TRITON and xc.is_cuda and D <= 4096 and R > 0 and (need_row or need_col) and xc.dtype in triton_fp and wc.dtype in triton_fp):
        if need_row or need_col:
            if seed_pkt is not None:
                col_seed = (int(seed_pkt[0].item()) if sr_col_on else 0) if not xc.is_cuda else 0
                use_gpu_fb = bool(sr_col_on and xc.is_cuda)
                sr_buf_fb = seed_pkt if use_gpu_fb else None
            else:
                use_gpu_fb = _w6_use_gpu_seed_nv4m(sr_col_on, xc.device)
                col_seed, sr_buf_fb = _w6_ckpt_col_seed_and_buf(None, sr_col_on, use_gpu_fb, xc.device)
        else:
            col_seed = 0
            use_gpu_fb = False
            sr_buf_fb = None
        w_amax = wc.float().abs().max() if D > 0 else torch.zeros((), device=xc.device, dtype=torch.float32)
        sg_row = torch.clamp(w_amax * (math.sqrt(float(D)) / NVFP4_MAX_PRODUCT), min=1e-12).reshape(1)
        sg_col = torch.clamp(
            w_amax * ((4.0 if use_rht else 1.0) * math.sqrt(float(D)) / NVFP4_MAX_PRODUCT), min=1e-12
        ).reshape(1)
        if R == 0:
            num_c_tiles = _ceil_div(D, 128)
            num_c_atoms = D // 64
            return (
                torch.empty((0, D), device=xc.device, dtype=target_dtype) if store_x_sum else torch.empty((0,), device=xc.device, dtype=target_dtype),
                torch.empty((0,), device=xc.device, dtype=torch.float32),
                torch.empty((0, D // 2), device=xc.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
                torch.empty((0, num_c_atoms * 4), device=xc.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
                torch.empty((D, 0), device=xc.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
                torch.empty((num_c_tiles * 128, 0), device=xc.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
                sg_row,
                sg_col,
            )
        with contextlib.ExitStack() as _ac_off:
            _ac_off.enter_context(torch.amp.autocast("cpu", enabled=False))
            if xc.is_cuda:
                _ac_off.enter_context(torch.amp.autocast("cuda", enabled=False))
            acc_dt = torch.float64 if (target_dtype == torch.float64 or wc.dtype == torch.float64) else torch.float32
            if has_residual:
                x_sum_fb = (xc.to(dtype=acc_dt) + rc.to(dtype=acc_dt)).to(dtype=target_dtype)
                s_acc = x_sum_fb.to(dtype=acc_dt)
            else:
                # #1672-4d: NEVER return an alias of custom_op input `x` (`opcheck` + AOT alias check)!
                x_sum_fb = xc.clone() if store_x_sum else xc
                s_acc = xc.to(dtype=acc_dt)
            rstd_acc = torch.rsqrt(s_acc.square().mean(dim=-1) + float(eps))
            rstd_fb = rstd_acc.to(dtype=torch.float32)
            yf = (s_acc * rstd_acc.unsqueeze(-1) * wc.to(dtype=acc_dt).unsqueeze(0)).float()
        if not need_row and not need_col:
            return (
                x_sum_fb if store_x_sum else torch.empty((0,), device=xc.device, dtype=target_dtype),
                rstd_fb if store_rstd else torch.empty((0,), device=xc.device, dtype=torch.float32),
                torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
                torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
                torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
                torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
                sg_row,
                sg_col,
            )
        # #1672-4d & #1672-P2: pad `yf` to `R_pad` (`_pad_up(R, 64)` when `need_col=True`) so `qr.shape == (R_pad, D//2)`
        # matches `register_fake` & Triton kernel; keep FP32 `yf` on wide-CUDA (`D > 4096`) to prevent FP16 overflow!
        yf_pad = F.pad(yf, (0, 0, 0, R_pad - R)) if R_pad != R else yf
        if _HAS_TRITON and xc.is_cuda and xc.dtype in triton_fp:
            yc_f32 = _contig16(yf_pad)
            sg_row_i32 = sg_row.view(torch.int32)
            sg_col_i32 = sg_col.view(torch.int32)
            qr, sr, _, _, _ = _launch_single_load_cuda(
                yc_f32, yc_f32, sg_row_i32, sg_row_i32, 1.0, 0, bool(use_rht), False, 0, bool(need_row), False, False
            )
            yc_orig = _contig16(yf)
            _, _, qc, sc, _ = _launch_single_load_cuda(
                yc_orig, yc_orig, sg_col_i32, sg_col_i32, 1.0, 0, bool(use_rht), False, col_seed, False, bool(need_col), False,
                use_sr_col=sr_col_on, use_gpu_seed=use_gpu_fb, sr_seed_buf_override=sr_buf_fb,
            )
        else:
            qr, sr, _, _, _, _ = _nvfp4_single_load_pytorch_impl(
                yf_pad, yf_pad, 0, bool(use_rht), False, 0, bool(need_row), False, s_global_override=sg_row, compute_post_max=False
            )
            _, _, qc, sc, _, _ = _nvfp4_single_load_pytorch_impl(
                yf, yf, 0, bool(use_rht), False, col_seed, False, bool(need_col), s_global_override=sg_col,
                use_sr_col=sr_col_on, compute_post_max=False,
            )
        return (
            x_sum_fb if store_x_sum else torch.empty((0,), device=xc.device, dtype=target_dtype),
            rstd_fb if store_rstd else torch.empty((0,), device=xc.device, dtype=torch.float32),
            qr,
            sr,
            qc,
            sc,
            sg_row,
            sg_col,
        )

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
    with torch.cuda.device(xc.device):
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
            maxnreg=255,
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

    q64_mat = _get_rht64_zero_sync(xc.device) if use_rht else xc
    use_ptx = _is_blackwell_cuda(xc.device)
    q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
    s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
    q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u8.view(torch.uint16)
    s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u8.view(-1).view(torch.uint32)

    sr_col_on = bool(use_sr_col and need_col)
    if seed_pkt is not None:
        col_seed = 0
        use_gpu_seed_rn = sr_col_on
        sr_seed_buf_rn = seed_pkt if sr_col_on else s_global_row
    else:
        use_gpu_seed_rn = _w6_use_gpu_seed_nv4m(sr_col_on, xc.device)
        col_seed, sr_seed_buf_rn = _w6_ckpt_col_seed_and_buf("w6_rn", sr_col_on, use_gpu_seed_rn, xc.device)
    with torch.cuda.device(xc.device):
        _rmsnorm_nvfp4_single_load_128x128_kernel[(num_r_tiles, num_c_tiles)](
            x_sum_buf, rstd_buf, wc, q64_mat, s_global_row, s_global_col,
            q_row_u16, s_row_u32, q_col_u16, s_col_u32,
            sr_seed_buf_rn if use_gpu_seed_rn else s_global_row,
            R, R_pad, D, num_c_atoms, num_r_atoms, col_seed,
            USE_RHT=bool(use_rht),
            USE_PTX=use_ptx,
            NEED_ROW=bool(need_row),
            NEED_COL=bool(need_col),
            SR_COL=sr_col_on,
            USE_GPU_SEED=use_gpu_seed_rn,
            num_warps=4 if use_rht else 8,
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


def _fake_w6_rmsnorm_outputs(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
    has_residual: bool, store_x_sum: bool, store_rstd: bool, need_row: bool, need_col: bool,
):
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    R, D = x.shape
    if D <= 0 or (D % 64 != 0):
        raise ValueError(f"Wave 6A Fused RMSNorm+NVFP4 requires D > 0 and D % 64 == 0, got D={D}")
    if has_residual and (residual.shape != x.shape or residual.device != x.device):
        raise ValueError(f"residual mismatch: {tuple(residual.shape)} on {residual.device} vs {tuple(x.shape)} on {x.device}")
    if weight.ndim != 1 or weight.shape[0] != D or weight.device != x.device:
        raise ValueError(f"weight mismatch: {tuple(weight.shape)} on {weight.device} vs ({D},) on {x.device}")
    R_pad = _sym_pad_up(R, 64) if need_col else _sym_pad_up(R, 16)
    num_r_tiles = _sym_ceil_div(R_pad, 128)
    num_c_tiles = _sym_ceil_div(D, 128)
    num_c_atoms = D // 64
    num_r_atoms = R_pad // 64 if need_col else 1
    if has_residual:
        x_dt_eff = (
            torch.bfloat16
            if (x.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16 and x.dtype == torch.float16)
            else x.dtype
        )
        r_dt_eff = (
            torch.bfloat16
            if (residual.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16 and residual.dtype == torch.float16)
            else residual.dtype
        )
        out_dt = torch.promote_types(x_dt_eff, r_dt_eff)
    else:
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


@torch.library.custom_op("gb300_lab::wave6_fused_rmsnorm_nvfp4_quant_exec_v1", mutates_args=())
def _wave6_fused_rmsnorm_nvfp4_quant_exec_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    seed_pkt: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure recomputable Wave-6 RMSNorm+NVFP4 quantizer (`mutates_args=()`) consuming `MUST_SAVE` `seed_pkt`."""
    return _impl_wave6_fused_rmsnorm_nvfp4_core(
        x, residual, weight, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col, use_sr_col, seed_pkt
    )


@_wave6_fused_rmsnorm_nvfp4_quant_exec_v1.register_fake
def _(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, seed_pkt: torch.Tensor, eps: float,
    has_residual: bool, store_x_sum: bool, store_rstd: bool, use_rht: bool,
    need_row: bool, need_col: bool, use_sr_col: bool = False,
):
    return _fake_w6_rmsnorm_outputs(x, residual, weight, has_residual, store_x_sum, store_rstd, need_row, need_col)


@torch.library.custom_op("gb300_lab::wave6_fused_rmsnorm_nvfp4_quant_v1", mutates_args=(), tags=(torch.Tag.nondeterministic_seeded,))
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
    use_sr_col: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wave 6A 2-stage coalesced `128x128` `tcgen05` + `uint32` `(Add+)RMSNorm + Q64 RHT + Dual-Axis NVFP4`."""
    return _impl_wave6_fused_rmsnorm_nvfp4_core(
        x, residual, weight, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col, use_sr_col, seed_pkt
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
    use_sr_col: bool = False,
    seed_pkt: torch.Tensor | None = None,
):
    return _fake_w6_rmsnorm_outputs(x, residual, weight, has_residual, store_x_sum, store_rstd, need_row, need_col)


_register_effectful_op(torch.ops.gb300_lab.wave6_fused_rmsnorm_nvfp4_quant_v1.default, _EffectType.ORDERED)


def _compiled_w6_rmsnorm_nvfp4(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float,
    has_residual: bool, store_x_sum: bool, store_rstd: bool, use_rht: bool,
    need_row: bool, need_col: bool, use_sr_col: bool = False, seed_pkt: torch.Tensor | None = None,
):
    if seed_pkt is None:
        sr_on = bool(use_sr_col and need_col) and (need_row or need_col)
        seed_pkt = _w6_draw_sr_seed_pkt_v1(_w6_gpu_seed_buf_for_op(x), sr_on, 2 if sr_on else 0, 0)
    return _wave6_fused_rmsnorm_nvfp4_quant_exec_v1(
        x, residual, weight, seed_pkt, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col, use_sr_col
    )


_bind_seeded_custom_op(_wave6_fused_rmsnorm_nvfp4_quant_v1, _compiled_w6_rmsnorm_nvfp4)


def _wave6_fused_rmsnorm_nvfp4_exec_autocast_cuda(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, seed_pkt: torch.Tensor, eps: float,
    has_residual: bool, store_x_sum: bool, store_rstd: bool, use_rht: bool,
    need_row: bool, need_col: bool, use_sr_col: bool = False,
):
    # #1790-3a & #330: widen `fp16 -> bf16` under `bf16` autocast, NEVER downcast `fp32`/`fp64` residual highway!
    dt = torch.get_autocast_dtype("cuda")
    if has_residual:
        x_c = x.to(dtype=dt) if (dt == torch.bfloat16 and x.dtype == torch.float16) else x
        r_c = residual.to(dtype=dt) if (dt == torch.bfloat16 and residual.dtype == torch.float16) else residual
    else:
        x_c = _w6_cast_cuda_autocast_fp(x, dt)
        r_c = residual
    with torch.amp.autocast("cuda", enabled=False):
        return _wave6_fused_rmsnorm_nvfp4_quant_exec_v1._opoverload(
            x_c, r_c, weight, seed_pkt, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col, use_sr_col
        )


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
    use_sr_col: bool = False,
    seed_pkt: torch.Tensor | None = None,
):
    # #1790-3a & #330: widen `fp16 -> bf16` under `bf16` autocast, NEVER downcast `fp32`/`fp64` residual highway!
    dt = torch.get_autocast_dtype("cuda")
    if has_residual:
        x_c = x.to(dtype=dt) if (dt == torch.bfloat16 and x.dtype == torch.float16) else x
        r_c = residual.to(dtype=dt) if (dt == torch.bfloat16 and residual.dtype == torch.float16) else residual
    else:
        x_c = _w6_cast_cuda_autocast_fp(x, dt)
        r_c = residual
    with torch.amp.autocast("cuda", enabled=False):
        return _wave6_fused_rmsnorm_nvfp4_quant_v1._opoverload(
            x_c, r_c, weight, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col, use_sr_col, seed_pkt
        )


_GB300_LAB_W6_AUTOCAST_LIB.impl(
    "wave6_fused_rmsnorm_nvfp4_quant_exec_v1",
    _wave6_fused_rmsnorm_nvfp4_exec_autocast_cuda,
    "AutocastCUDA",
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
    use_sr_col: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Public entrypoint for Wave 6A 2-stage coalesced `128x128` `uint32` `(Add+)RMSNorm + Q64 RHT + Dual-Axis NVFP4`."""
    has_res = residual is not None
    res_arg = residual if has_res else x.new_empty((0,))
    sr_on = bool(use_sr_col and need_col and (need_row or need_col))
    if sr_on and x.is_cuda and (torch.compiler.is_compiling() or x.shape[0] > 0):
        _w6_maybe_advance_gpu_seed(x, True, True)
    return _wave6_fused_rmsnorm_nvfp4_quant_v1(
        x, res_arg, weight, float(eps), has_res,
        bool(store_x_sum), bool(store_rstd), bool(use_rht), bool(need_row), bool(need_col), bool(use_sr_col),
    )


# =============================================================================
# 4. Autograd Functions: Wave 6A Fused (Add+RMSNorm) + NVFP4 ReLU^2 MLP
# =============================================================================


def _fake_w6_add_rmsnorm_nvfp4_relu2_mlp(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    nw: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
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
    ac_dt: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, K, N = int(x_2d.shape[0]), int(x_2d.shape[1]), int(w2.shape[0])
    x_dt_e = torch.bfloat16 if (ac_dt == torch.bfloat16 and x_2d.dtype == torch.float16) else x_2d.dtype
    r_dt_e = torch.bfloat16 if (ac_dt == torch.bfloat16 and res_2d.dtype == torch.float16) else res_2d.dtype
    sum_dt = torch.promote_types(x_dt_e, r_dt_e)
    mm_dt = ac_dt if ac_dt in (torch.float16, torch.bfloat16) else (sum_dt if sum_dt in (torch.float16, torch.bfloat16) else torch.bfloat16)
    any_bwd = bool(need_dx or need_dres or need_dnw or need_dw1 or need_dw2)
    oob = _find_oob_initialized_cuda_fake_m1(x_2d, res_2d, nw, w1, w2, amax_ring)
    if oob is not None:
        return (
            _make_oob_fake_out_m1(oob, (M, K), sum_dt, bool(need_dx or need_dres)),
            _make_oob_fake_out_m1(oob, (M, N), mm_dt, any_bwd),
        )
    grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False), grad_ctx:
        xd = _prep_fake_grad_arg_m1(x_2d, bool(need_dx))
        rd = _prep_fake_grad_arg_m1(res_2d, bool(need_dres))
        nwd = _prep_fake_grad_arg_m1(nw, bool(need_dnw))
        w1d = _prep_fake_grad_arg_m1(w1, bool(need_dw1))
        w2d = _prep_fake_grad_arg_m1(w2, bool(need_dw2))
        acc_dt = torch.float64 if any(t.dtype == torch.float64 for t in (xd, rd, nwd, w1d, w2d)) else torch.float32
        x_sum = (xd.to(acc_dt) + rd.to(acc_dt)).to(dtype=sum_dt).clone()
        xf = x_sum.to(acc_dt)
        h2 = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps)) * nwd.to(acc_dt)
        a = torch.relu(F.linear(h2, w1d.to(acc_dt))).square()
        return x_sum, F.linear(a, w2d.to(acc_dt)).to(dtype=mm_dt)


@_split_autograd_proxy_m1(_fake_w6_add_rmsnorm_nvfp4_relu2_mlp)
class _Wave6FusedAddRMSNormNVFP4ReLU2MLPFn:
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
        ac_dt: torch.dtype | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        need_norm_bwd = bool(need_dx or need_dres or need_dnw)
        need_dh = bool(need_norm_bwd or need_dw1)
        need_bwd = bool(need_dh or need_dw2)
        empty = x_2d.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            # #1672-5b, #1790-3a & #330: widen `fp16 -> bf16` under `bf16` autocast, NEVER downcast `fp32`/`fp64`!
            x_dt_e = torch.bfloat16 if (ac_dt == torch.bfloat16 and x_2d.dtype == torch.float16) else x_2d.dtype
            r_dt_e = torch.bfloat16 if (ac_dt == torch.bfloat16 and res_2d.dtype == torch.float16) else res_2d.dtype
            sum_dt = torch.promote_types(x_dt_e, r_dt_e)
            x_c = x_2d.to(dtype=sum_dt) if x_2d.dtype != sum_dt else x_2d
            r_c = res_2d.to(dtype=sum_dt) if res_2d.dtype != sum_dt else res_2d
            mm_out_dt = (
                ac_dt
                if ac_dt in (torch.float16, torch.bfloat16)
                else (x_2d.dtype if x_2d.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16)
            )
            if delayed and (not _is_checkpoint_recomputing()):
                assert amax_ring is not None
                _nvfp4_rotate_amax_ring_v1(amax_ring)
            elif (not delayed) and need_bwd:
                _w6_maybe_advance_gpu_seed(x_c, bool(use_bwd_sr), True)

            # 1. Wave 6A 2-stage coalesced 128x128 uint32 Add+RMSNorm + Q64 RHT + Dual-Axis NVFP4 (ZERO h2 BF16 write, ZERO amax!)
            x_sum, rstd, h2_row, sh2_row, h2_col_t, sh2_col, sh2_g_row, sh2_g_col = _wave6_fused_rmsnorm_nvfp4_quant_v1(
                x_c, r_c, nw, float(eps),
                True, True, need_norm_bwd, bool(use_rht), True, bool(need_dw1),
                use_sr_col=_w6_fwd_col_sr(use_bwd_sr),
            )

            # 2. Single-load Dual-Axis NVFP4 for w1
            if delayed:
                assert amax_ring is not None
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_single_load_delayed_v1(
                    w1, empty, amax_ring, SITE_W1, float(headrooms[SITE_W1]), 0,
                    bool(use_rht), False, True, 0, True, need_norm_bwd, False,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                )
            else:
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_single_load_dual_v1(
                    w1, empty, 0, bool(use_rht), False, 0, True, need_norm_bwd,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), auto_sr=True, is_weight=True,
                )
            h_pre_pad = _nvfp4_scaled_mm_fast(h2_row, sh2_row, sh2_g_row, w1_row.t(), sw1_row, sw1_g)
            del h2_row, sh2_row, sh2_g_row, w1_row, sw1_row
            h_pre = _narrow_rows_owned(h_pre_pad, M)
            del h_pre_pad

            # 3. Single-load Fused ReLU^2 + Q64 RHT + Dual-Axis NVFP4 for h_pre & w2
            w2_n = w2.shape[0]
            w2_eff = F.pad(w2, (0, 0, 0, _pad_up(w2_n, 64) - w2_n)) if (w2_n % 64 != 0) else w2
            if delayed:
                assert amax_ring is not None
                a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_single_load_delayed_v1(
                    h_pre, empty, amax_ring, SITE_A, float(headrooms[SITE_A]), 1,
                    bool(use_rht), False, True, 0, True, bool(need_dw2), False,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr),
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_single_load_delayed_v1(
                    w2_eff, empty, amax_ring, SITE_W2, float(headrooms[SITE_W2]), 0,
                    bool(use_rht), False, True, 0, True, need_dh, False,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                )
            else:
                a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_single_load_dual_v1(
                    h_pre, empty, 1, bool(use_rht), False, 0, True, bool(need_dw2),
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), auto_sr=True,
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_single_load_dual_v1(
                    w2_eff, empty, 0, bool(use_rht), False, 0, True, need_dh,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), auto_sr=True, is_weight=True,
                )
            mlp_out_pad = _nvfp4_scaled_mm_fast(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g, output_dtype=mm_out_dt)
            del a_row, sa_row, w2_row, sw2_row
            mlp_out = _narrow_2d_owned(mlp_out_pad, M, w2_n)
            del mlp_out_pad

        if need_bwd:
            ring_bwd = _exec_snap_bwd_ring(amax_ring) if (delayed and amax_ring is not None) else empty
            ctx.save_for_backward(
                x_sum if need_norm_bwd else empty,
                rstd if need_norm_bwd else empty,
                nw if need_norm_bwd else empty,
                h_pre if need_dh else empty,
                h2_col_t, sh2_col, sh2_g_col,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
                ring_bwd,
            )
            ctx.meta = (
                M, w2_n, bool(use_rht), bool(use_bwd_sr), delayed, headrooms,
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
            return (None,) * 17

        (
            x_sum, rstd, nw, h_pre,
            h2_col_t, sh2_col, sh2_g,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
            ring_bwd,
        ) = ctx.saved_tensors
        M, w2_n, use_rht, use_bwd_sr, delayed, headrooms, x_dtype, res_dtype, nw_dtype, w1_dtype, w2_dtype = ctx.meta
        amax_ring = ring_bwd if delayed else None

        if grad_mlp_out is None:
            dx_in = grad_x_sum.to(dtype=x_dtype) if (need_dx and grad_x_sum is not None) else None
            dr_in = grad_x_sum.to(dtype=res_dtype) if (need_dres and grad_x_sum is not None) else None
            dnw = torch.zeros_like(nw, dtype=nw_dtype) if need_dnw else None
            return (dx_in, dr_in, dnw, None, None) + (None,) * 12

        dy_raw = _contig16(grad_mlp_out)
        dy = (
            _contig16(F.pad(dy_raw, (0, _pad_up(dy_raw.shape[1], 64) - dy_raw.shape[1])))
            if (dy_raw.shape[1] % 64 != 0)
            else dy_raw
        )
        empty = dy.new_empty((0,))

        dx_out = None
        dres_out = None
        dnw_out = None
        dw1_out = None
        dw2_out = None

        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_single_load_bwd_snap_v1(
                    dy, empty, amax_ring, SITE_DY, float(headrooms[SITE_DY]), 0,
                    use_rht, use_bwd_sr, True, 0, need_dh, need_dw2, False,
                )
            else:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_single_load_dual_v1(
                    dy, empty, 0, use_rht, use_bwd_sr, 0, need_dh, need_dw2, False, True,
                )

            if need_dw2:
                dw2_raw = _nvfp4_wgrad_scaled_mm(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, w2_dtype)
                dw2_out = _narrow_rows_owned(dw2_raw, w2_n) if dw2_raw.shape[0] != w2_n else dw2_raw
            del dy_col_t, sdy_col

            if need_dh:
                da_pad = _nvfp4_scaled_mm_fast(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                del dy_row, sdy_row
                da = _narrow_rows_owned(da_pad, M)
                del da_pad

                if delayed:
                    assert amax_ring is not None
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_single_load_bwd_snap_v1(
                        h_pre, da, amax_ring, SITE_DH, float(headrooms[SITE_DH]), 2,
                        use_rht, use_bwd_sr, True, 0, need_norm_bwd, need_dw1, False,
                    )
                else:
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_single_load_dual_v1(
                        h_pre, da, 2, use_rht, use_bwd_sr, 0, need_norm_bwd, need_dw1, False, True,
                    )
                del da

                if need_dw1:
                    dw1_out = _nvfp4_wgrad_scaled_mm(dh_col_t, sdh_col, sdh_g, h2_col_t.t(), sh2_col, sh2_g, w1_dtype)
                del dh_col_t, sdh_col

                if need_norm_bwd:
                    dh2_pad = _nvfp4_scaled_mm_fast(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    del dh_row, sdh_row
                    dh2 = _narrow_rows_owned(dh2_pad, M)
                    del dh2_pad
                    triton_fp = (torch.float16, torch.bfloat16, torch.float32)
                    has_gx = bool(grad_x_sum is not None and grad_x_sum.numel() > 0)
                    fuse_gx = bool(
                        has_gx
                        and grad_x_sum is not None
                        and x_sum.dtype in triton_fp
                        and grad_x_sum.dtype in triton_fp
                    )
                    gx_arg = _contig16(grad_x_sum) if (fuse_gx and grad_x_sum is not None) else dh2
                    need_fp32_dx = bool(
                        not fuse_gx
                        and x_sum.dtype in (torch.float16, torch.bfloat16)
                        and (
                            x_dtype in (torch.float32, torch.float64)
                            or res_dtype in (torch.float32, torch.float64)
                            or (has_gx and grad_x_sum is not None and grad_x_sum.dtype in (torch.float32, torch.float64))
                        )
                    )
                    x_sum_bwd = x_sum.float() if need_fp32_dx else x_sum
                    dx_sum, dnw_raw = _rmsnorm_bwd_multi_v1(
                        x_sum_bwd, nw, dh2, dh2, dh2, dh2, gx_arg, rstd,
                        False, False, False, fuse_gx,
                    )
                    del dh2
                    if has_gx and (not fuse_gx) and grad_x_sum is not None:
                        acc_dt = (
                            torch.float64
                            if (
                                dx_sum.dtype == torch.float64
                                or grad_x_sum.dtype == torch.float64
                                or x_dtype == torch.float64
                                or res_dtype == torch.float64
                            )
                            else torch.float32
                        )
                        dx_comb = dx_sum.to(dtype=acc_dt) + grad_x_sum.to(dtype=acc_dt)
                        if need_dx:
                            dx_out = dx_comb.to(dtype=x_dtype) if dx_comb.dtype != x_dtype else dx_comb
                        if need_dres:
                            dres_out = dx_comb.to(dtype=res_dtype) if dx_comb.dtype != res_dtype else dx_comb
                    else:
                        if need_dx:
                            dx_out = dx_sum.to(dtype=x_dtype) if dx_sum.dtype != x_dtype else dx_sum
                        if need_dres:
                            dres_out = dx_sum.to(dtype=res_dtype) if dx_sum.dtype != res_dtype else dx_sum
                    if need_dnw:
                        dnw_out = dnw_raw.to(dtype=nw_dtype) if dnw_raw.dtype != nw_dtype else dnw_raw

        return (dx_out, dres_out, dnw_out, dw1_out, dw2_out) + (None,) * 12


def _fake_w6_nvfp4_relu2_mlp(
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
    ac_dt: torch.dtype | None,
) -> torch.Tensor:
    M, N = int(x_2d.shape[0]), int(w2.shape[0])
    mm_dt = ac_dt if ac_dt in (torch.float16, torch.bfloat16) else (x_2d.dtype if x_2d.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16)
    any_bwd = bool(need_dx or need_dw1 or need_dw2)
    oob = _find_oob_initialized_cuda_fake_m1(x_2d, w1, w2, amax_ring)
    if oob is not None:
        return _make_oob_fake_out_m1(oob, (M, N), mm_dt, any_bwd)
    grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False), grad_ctx:
        xd = _prep_fake_grad_arg_m1(x_2d, bool(need_dx))
        w1d = _prep_fake_grad_arg_m1(w1, bool(need_dw1))
        w2d = _prep_fake_grad_arg_m1(w2, bool(need_dw2))
        acc_dt = torch.float64 if any(t.dtype == torch.float64 for t in (xd, w1d, w2d)) else torch.float32
        a = torch.relu(F.linear(xd.to(acc_dt), w1d.to(acc_dt))).square()
        return F.linear(a, w2d.to(acc_dt)).to(dtype=mm_dt)


@_split_autograd_proxy_m1(_fake_w6_nvfp4_relu2_mlp)
class _Wave6NVFP4ReLU2MLPFn:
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
        ac_dt: torch.dtype | None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        need_dh = bool(need_dx or need_dw1)
        need_bwd = bool(need_dh or need_dw2)
        empty = x_2d.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            x_c = (
                x_2d.to(dtype=ac_dt)
                if (ac_dt is not None and x_2d.dtype in (torch.float16, torch.bfloat16, torch.float32) and x_2d.dtype != ac_dt)
                else x_2d
            )
            if (not delayed) and need_bwd:
                _w6_maybe_advance_gpu_seed(x_c, bool(use_bwd_sr), True)
            if delayed:
                assert amax_ring is not None
                if not _is_checkpoint_recomputing():
                    _nvfp4_rotate_amax_ring_v1(amax_ring)
                x_row, sx_row, x_col_t, sx_col, sx_g = _nvfp4_single_load_delayed_v1(
                    x_c, empty, amax_ring, SITE_X, float(headrooms[SITE_X]), 0,
                    bool(use_rht), False, True, 0, True, bool(need_dw1), False,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr),
                )
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_single_load_delayed_v1(
                    w1, empty, amax_ring, SITE_W1, float(headrooms[SITE_W1]), 0,
                    bool(use_rht), False, True, 0, True, bool(need_dx), False,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                )
            else:
                x_row, sx_row, x_col_t, sx_col, sx_g = _nvfp4_single_load_dual_v1(
                    x_c, empty, 0, bool(use_rht), False, 0, True, bool(need_dw1),
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), auto_sr=True,
                )
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_single_load_dual_v1(
                    w1, empty, 0, bool(use_rht), False, 0, True, bool(need_dx),
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), auto_sr=True, is_weight=True,
                )
            h_pre_pad = _nvfp4_scaled_mm_fast(x_row, sx_row, sx_g, w1_row.t(), sw1_row, sw1_g)
            del x_row, sx_row, w1_row, sw1_row
            h_pre = _narrow_rows_owned(h_pre_pad, M)
            del h_pre_pad

            w2_n = w2.shape[0]
            w2_eff = F.pad(w2, (0, 0, 0, _pad_up(w2_n, 64) - w2_n)) if (w2_n % 64 != 0) else w2
            if delayed:
                assert amax_ring is not None
                a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_single_load_delayed_v1(
                    h_pre, empty, amax_ring, SITE_A, float(headrooms[SITE_A]), 1,
                    bool(use_rht), False, True, 0, True, bool(need_dw2), False,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr),
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_single_load_delayed_v1(
                    w2_eff, empty, amax_ring, SITE_W2, float(headrooms[SITE_W2]), 0,
                    bool(use_rht), False, True, 0, True, need_dh, False,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                )
            else:
                a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_single_load_dual_v1(
                    h_pre, empty, 1, bool(use_rht), False, 0, True, bool(need_dw2),
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), auto_sr=True,
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_single_load_dual_v1(
                    w2_eff, empty, 0, bool(use_rht), False, 0, True, need_dh,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), auto_sr=True, is_weight=True,
                )
            y_pad = _nvfp4_scaled_mm_fast(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g)
            del a_row, sa_row, w2_row, sw2_row
            y = _narrow_2d_owned(y_pad, M, w2_n)
            del y_pad

        if need_bwd:
            ring_bwd = _exec_snap_bwd_ring(amax_ring) if (delayed and amax_ring is not None) else empty
            ctx.save_for_backward(
                h_pre if need_dh else empty,
                x_col_t, sx_col, sx_g,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
                ring_bwd,
            )
            ctx.meta = (M, w2_n, bool(use_rht), bool(use_bwd_sr), delayed, headrooms, x_2d.dtype, w1.dtype, w2.dtype)
        return y

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw1 = bool(ctx.needs_input_grad[1])
        need_dw2 = bool(ctx.needs_input_grad[2])
        need_dh = need_dx or need_dw1
        if grad_out is None or not (need_dh or need_dw2):
            return (None,) * 12

        (
            h_pre,
            x_col_t, sx_col, sx_g,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
            ring_bwd,
        ) = ctx.saved_tensors
        M, w2_n, use_rht, use_bwd_sr, delayed, headrooms, x_dtype, w1_dtype, w2_dtype = ctx.meta
        amax_ring = ring_bwd if delayed else None
        dy_raw = _contig16(grad_out)
        dy = (
            _contig16(F.pad(dy_raw, (0, _pad_up(dy_raw.shape[1], 64) - dy_raw.shape[1])))
            if (dy_raw.shape[1] % 64 != 0)
            else dy_raw
        )
        empty = dy.new_empty((0,))

        dx = None
        dw1 = None
        dw2 = None
        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_single_load_bwd_snap_v1(
                    dy, empty, amax_ring, SITE_DY, float(headrooms[SITE_DY]), 0,
                    use_rht, use_bwd_sr, True, 0, need_dh, need_dw2, False,
                )
            else:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_single_load_dual_v1(
                    dy, empty, 0, use_rht, use_bwd_sr, 0, need_dh, need_dw2, False, True,
                )

            if need_dw2:
                dw2_raw = _nvfp4_wgrad_scaled_mm(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, w2_dtype)
                dw2 = _narrow_rows_owned(dw2_raw, w2_n) if dw2_raw.shape[0] != w2_n else dw2_raw
            del dy_col_t, sdy_col

            if need_dh:
                da_pad = _nvfp4_scaled_mm_fast(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                del dy_row, sdy_row
                da = _narrow_rows_owned(da_pad, M)
                del da_pad

                if delayed:
                    assert amax_ring is not None
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_single_load_bwd_snap_v1(
                        h_pre, da, amax_ring, SITE_DH, float(headrooms[SITE_DH]), 2,
                        use_rht, use_bwd_sr, True, 0, need_dx, need_dw1, False,
                    )
                else:
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_single_load_dual_v1(
                        h_pre, da, 2, use_rht, use_bwd_sr, 0, need_dx, need_dw1, False, True,
                    )
                del da

                if need_dx:
                    dx_pad = _nvfp4_scaled_mm_fast(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    dx = _narrow_rows_owned(dx_pad, M)
                    del dx_pad
                    if dx.dtype != x_dtype:
                        dx = dx.to(dtype=x_dtype)
                del dh_row, sdh_row

                if need_dw1:
                    dw1 = _nvfp4_wgrad_scaled_mm(dh_col_t, sdh_col, sdh_g, x_col_t.t(), sx_col, sx_g, w1_dtype)
                del dh_col_t, sdh_col

        return (dx, dw1, dw2) + (None,) * 9


def _validate_w6_headrooms(headrooms: tuple[float, ...] | list[float]) -> tuple[float, ...]:
    if len(headrooms) != NVFP4_RING_NUM_SITES:
        raise ValueError(f"Expected {NVFP4_RING_NUM_SITES} headrooms, got {len(headrooms)}")
    hr = tuple(float(h) for h in headrooms)
    if not all(math.isfinite(h) and h > 0.0 for h in hr):
        raise ValueError(f"All Wave-6 headrooms must be finite and > 0, got {hr}")
    return hr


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
    hr_tuple = _validate_w6_headrooms(headrooms)
    orig_shape = x.shape
    D = orig_shape[-1]
    M = x.numel() // D
    eff_grad, ng_ids, ng_ptrs = _reentrant_ckpt_grad_state()
    need_dx = _ckpt_act_needs_grad(x, eff_grad, ng_ids, ng_ptrs)
    need_dres = _ckpt_act_needs_grad(residual, eff_grad, ng_ids, ng_ptrs)
    # #1790-2c: read `.requires_grad` BEFORE `.contiguous()` / `_contig16` (under `use_reentrant=True` Pass-1 `no_grad`,
    # `.contiguous()` on a non-contiguous trainable `Parameter` produces a copy with `requires_grad == False`!).
    need_dnw = bool(eff_grad and norm_weight.requires_grad)
    need_dw1 = bool(eff_grad and w1.requires_grad)
    need_dw2 = bool(eff_grad and w2.requires_grad)
    ac_dt = torch.get_autocast_dtype("cuda") if (x.is_cuda and torch.is_autocast_enabled("cuda")) else None
    oob_fake = _has_oob_initialized_cuda_fake_m1(x, residual, norm_weight, w1, w2, amax_ring)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        x_2d = _contig16(x.reshape(M, D))
        r_src = residual.clone() if residual is x else residual
        r_2d = _contig16(r_src.reshape(M, D))
        nwc = _contig16(norm_weight)
        w1c = _contig16(w1)
        w2_src = w2.clone() if w2 is w1 else w2
        w2c = _contig16(w2_src)
        x_sum_2d, mlp_2d = _Wave6FusedAddRMSNormNVFP4ReLU2MLPFn.apply(
            x_2d, r_2d, nwc, w1c, w2c,
            amax_ring,
            float(eps),
            bool(use_rht),
            bool(use_bwd_sr),
            bool(use_delayed_amax and amax_ring is not None),
            hr_tuple,
            need_dx,
            need_dres,
            need_dnw,
            need_dw1,
            need_dw2,
            ac_dt,
        )
        x_sum_o = x_sum_2d.view(orig_shape)
        mlp_o = mlp_2d.view(*orig_shape[:-1], w2c.shape[0])
    if oob_fake:
        x_sum_o = _finalize_oob_fake_out_m1(x_sum_o, bool(need_dx or need_dres))
        mlp_o = _finalize_oob_fake_out_m1(mlp_o, bool(need_dx or need_dres or need_dnw or need_dw1 or need_dw2))
    return x_sum_o, mlp_o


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
    hr_tuple = _validate_w6_headrooms(headrooms)
    orig_shape = x.shape
    K = orig_shape[-1]
    M = x.numel() // K
    eff_grad, ng_ids, ng_ptrs = _reentrant_ckpt_grad_state()
    need_dx = _ckpt_act_needs_grad(x, eff_grad, ng_ids, ng_ptrs)
    need_dw1 = bool(eff_grad and w1.requires_grad)
    need_dw2 = bool(eff_grad and w2.requires_grad)
    ac_dt = torch.get_autocast_dtype("cuda") if (x.is_cuda and torch.is_autocast_enabled("cuda")) else None
    oob_fake = _has_oob_initialized_cuda_fake_m1(x, w1, w2, amax_ring)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        x_2d = _contig16(x.reshape(M, K))
        w1c = _contig16(w1)
        w2_src = w2.clone() if w2 is w1 else w2
        w2c = _contig16(w2_src)
        y_2d = _Wave6NVFP4ReLU2MLPFn.apply(
            x_2d, w1c, w2c,
            amax_ring,
            bool(use_rht),
            bool(use_bwd_sr),
            bool(use_delayed_amax and amax_ring is not None),
            hr_tuple,
            need_dx,
            need_dw1,
            need_dw2,
            ac_dt,
        )
        y_o = y_2d.view(*orig_shape[:-1], w2c.shape[0])
    if oob_fake:
        y_o = _finalize_oob_fake_out_m1(y_o, bool(need_dx or need_dw1 or need_dw2))
    return y_o


# =============================================================================
# 5. Drop-In Composable Subclasses & Opt-In Patcher (Zero Edits to Frozen Files!)
# =============================================================================


_W6_DP_RING_ATTRS: frozenset[str] = frozenset(
    (
        "_nvfp4_wave6_amax_ring",
        "_nvfp4_amax_ring",
        "_wave7_qkv_amax_ring",
        "_wave7_salience_wq_amax_ring",
        "_nvfp4_qkv_amax_ring",
        "_nvfp4_salience_wq_amax_ring",
    )
)
_W6_DP_REPLICAS: weakref.WeakKeyDictionary[nn.Module, weakref.WeakSet[nn.Module]] = weakref.WeakKeyDictionary()
_W6_DP_REPLICA_TO_ROOT: dict[int, tuple[object, weakref.ReferenceType[nn.Module] | None, Any]] = {}


def _cleanup_w6_dp_rep(rep_id: int, tok: object) -> None:
    cur = _W6_DP_REPLICA_TO_ROOT.get(rep_id)
    if cur is not None and cur[0] is tok:
        _W6_DP_REPLICA_TO_ROOT.pop(rep_id, None)


def _pop_w6_dp_rep_entry(mod: Any) -> weakref.ReferenceType[nn.Module] | None:
    ent = _W6_DP_REPLICA_TO_ROOT.pop(id(mod), None)
    if ent is not None:
        if ent[2] is not None:
            ent[2].detach()
        return ent[1]
    return None


def _w6_clone_dp_ring_buf(src_r: torch.Tensor) -> torch.Tensor:
    """Clone an NVFP4 `amax_ring` buffer for a `DataParallel` replica (`#1825-4c`, `#1828-2b`, `#1905-2a`) preserving slice seeded state."""
    if not _is_real_eager_tensor(src_r) or torch.compiler.is_compiling():
        return src_r
    base, off = _resolve_base_ring_and_offset(src_r)
    bkey = _ring_key(base)
    old_mask = _get_live_ring_seeded_mask(base, bkey)
    n_s = int(src_r.shape[0]) if src_r.ndim >= 1 else 0
    slice_mask = ((old_mask >> off) & ((1 << n_s) - 1)) if n_s > 0 else old_mask
    old_ep = _RING_ROT_EPOCH.get(bkey, 0)
    with torch.inference_mode(False):
        cloned_r = src_r.clone()
    ckey = _ring_key(cloned_r)
    _attach_ring_finalizer(cloned_r, ckey)
    if slice_mask:
        _RING_SEEDED_MASK[ckey] = slice_mask
        _RING_SEEDED_VER[ckey] = _ring_ver_safe(cloned_r)
    if old_ep:
        _RING_ROT_EPOCH[ckey] = old_ep
    for s_i in range(n_s):
        sr_ep = _SITE_ROT_EPOCH.get((bkey, off + s_i))
        if sr_ep is not None:
            _SITE_ROT_EPOCH[(ckey, s_i)] = sr_ep
        ss_ep = _SITE_SEEDED_ROT_EPOCH.get((bkey, off + s_i))
        if ss_ep is not None:
            _SITE_SEEDED_ROT_EPOCH[(ckey, s_i)] = ss_ep
    return cloned_r


def _w6_track_dp_replica(src: nn.Module, rep: nn.Module) -> nn.Module:
    for r_attr in _W6_DP_RING_ATTRS:
        cur_r = rep._buffers.get(r_attr)
        if isinstance(cur_r, torch.Tensor) and _is_real_eager_tensor(cur_r):
            rep._buffers[r_attr] = _w6_clone_dp_ring_buf(cur_r)
    src_ent = _W6_DP_REPLICA_TO_ROOT.get(id(src))
    src_root_ref = src_ent[1] if src_ent is not None else None
    root = src_root_ref() if callable(src_root_ref) else src
    root_wref: weakref.ReferenceType[nn.Module] | None = None
    if root is not None:
        try:
            root_wref = weakref.ref(root)
        except TypeError:
            root_wref = None
        try:
            s = _W6_DP_REPLICAS.get(root)
            if s is None:
                s = weakref.WeakSet()
                _W6_DP_REPLICAS[root] = s
            s.add(rep)
        except TypeError:
            pass
    prev_ent = _W6_DP_REPLICA_TO_ROOT.pop(id(rep), None)
    if prev_ent is not None and prev_ent[2] is not None:
        prev_ent[2].detach()
    tok = object()
    try:
        fin = weakref.finalize(rep, _cleanup_w6_dp_rep, id(rep), tok)
    except TypeError:
        fin = None
    _W6_DP_REPLICA_TO_ROOT[id(rep)] = (tok, root_wref, fin)
    return rep


def _w6_detach_dp_root_on_patch(mod: nn.Module) -> None:
    """#1860-5b, #1904-1, #1905-3: detach independently patched DP replica `mod` from `orig`'s replica set."""
    root_ref = _pop_w6_dp_rep_entry(mod)
    mod.__dict__.pop("_w6_dp_root_ref", None)
    mod.__dict__.pop("_w6_is_dp_replica", None)
    if callable(root_ref):
        old_root = root_ref()
        if old_root is not None:
            try:
                s = _W6_DP_REPLICAS.get(old_root)
                if s is not None:
                    s.discard(mod)
            except TypeError:
                pass


def _w6_shallow_copy_mod(src: nn.Module) -> nn.Module:
    cls = src.__class__
    cp = cls.__new__(cls)
    cp.__dict__.update(src.__dict__)
    cp._parameters = dict(src._parameters)
    cp._buffers = dict(src._buffers)
    cp._modules = dict(src._modules)
    if "_non_persistent_buffers_set" in cp.__dict__:
        cp._non_persistent_buffers_set = set(cp._non_persistent_buffers_set)
    for r_attr in _W6_DP_RING_ATTRS:
        cur_r = cp._buffers.get(r_attr)
        if isinstance(cur_r, torch.Tensor) and _is_real_eager_tensor(cur_r):
            cp._buffers[r_attr] = _w6_clone_dp_ring_buf(cur_r)
    return cp


class Wave6NVFP4ReLU2MLP(NVFP4ReLU2MLP):
    """Subclasses `NVFP4ReLU2MLP` to run Wave 6A single-load `NP128` + 4-step GPU `amax_ring`.

    - Non-persistent `_nvfp4_wave6_amax_ring` buffer (`persistent=False`) keeps `state_dict()` 100% identical!
    - Automatically resets `_nvfp4_wave6_amax_ring` on `False -> True` cooldown/re-enable transitions (`#1672-3c`).
    - Honors module & global PyTorch forward/backward hooks on `w1`/`w2` (`#1672-6c`).
    """

    nvfp4_wave6_delayed_amax: bool = True
    nvfp4_wave6_headrooms: tuple[float, ...] = DEFAULT_SITE_HEADROOMS

    def __setattr__(self, name: str, value: Any) -> None:
        if (
            name in _W6_DP_RING_ATTRS
            and isinstance(value, torch.Tensor)
            and (id(self) in _W6_DP_REPLICA_TO_ROOT)
            and not torch.compiler.is_compiling()
        ):
            value = _w6_clone_dp_ring_buf(value)
        super().__setattr__(name, value)

    def _replicate_for_data_parallel(self) -> nn.Module:
        return _w6_track_dp_replica(self, super()._replicate_for_data_parallel())

    def __copy__(self) -> nn.Module:
        return _w6_shallow_copy_mod(self)

    def _reset_wave6_ring_if_present(self) -> None:
        ring = self._buffers.get("_nvfp4_wave6_amax_ring", None) if hasattr(self, "_buffers") else None
        if isinstance(ring, torch.Tensor):
            reset_nvfp4_amax_ring(ring)

    @property
    def nvfp4_active(self) -> bool:  # type: ignore[override]
        return bool(self.__dict__.get("nvfp4_active", True))

    @nvfp4_active.setter
    def nvfp4_active(self, value: bool) -> None:
        prev = bool(self.__dict__.get("nvfp4_active", True))
        nxt = bool(value)
        self.__dict__["nvfp4_active"] = nxt
        if (not prev) and nxt:
            self._reset_wave6_ring_if_present()

    @property
    def fp8_active(self) -> bool:  # type: ignore[override]
        return bool(self.__dict__.get("fp8_active", True))

    @fp8_active.setter
    def fp8_active(self, value: bool) -> None:
        prev = bool(self.__dict__.get("fp8_active", True))
        nxt = bool(value)
        self.__dict__["fp8_active"] = nxt
        if (not prev) and nxt:
            self._reset_wave6_ring_if_present()

    def _get_or_init_amax_ring(self, device: torch.device) -> torch.Tensor:
        ring = getattr(self, "_nvfp4_wave6_amax_ring", None)
        if (
            not isinstance(ring, torch.Tensor)
            or ring.device != device
            or ((not torch.compiler.is_compiling()) and ring.is_inference() and not torch.is_inference_mode_enabled())
        ):
            ring = create_nvfp4_amax_ring(device)
            self.register_buffer("_nvfp4_wave6_amax_ring", ring, persistent=False)
        return ring

    def _w6_check_sublayer_fp8_transition(self) -> bool:
        w1_fp8 = bool(getattr(self.w1, "fp8_enabled", True) and getattr(self.w1, "fp8_active", True))
        w2_fp8 = bool(getattr(self.w2, "fp8_enabled", True) and getattr(self.w2, "fp8_active", True))
        both_on = w1_fp8 and w2_fp8
        was_off = bool(self.__dict__.get("_w6_sub_fp8_was_off", False))
        if not both_on:
            self.__dict__["_w6_sub_fp8_was_off"] = True
            return False
        if was_off:
            self.__dict__["_w6_sub_fp8_was_off"] = False
            self._reset_wave6_ring_if_present()
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.w3 is not None:
            return super().forward(x)
        if not getattr(self, "nvfp4_active", True) or not getattr(self, "fp8_active", True):
            return super().forward(x)
        if not self._w6_check_sublayer_fp8_transition():
            return super().forward(x)
        if _w6_has_any_hooks(self.w1) or _w6_has_any_hooks(self.w2):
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

    def _replicate_for_data_parallel(self) -> nn.Module:
        return _w6_track_dp_replica(self, super()._replicate_for_data_parallel())

    def __copy__(self) -> nn.Module:
        return _w6_shallow_copy_mod(self)

    def _has_custom_norm2_or_mlp(self) -> bool:
        return bool(
            _w6_has_any_hooks(self.norm2)
            or _w6_has_any_hooks(self.mlp)
            or ("forward" in self.norm2.__dict__)
            or ("add_norm" in self.norm2.__dict__)
            or ("forward" in self.mlp.__dict__)
            or (type(self.mlp).forward not in (NVFP4ReLU2MLP.forward, Wave6NVFP4ReLU2MLP.forward))
        )

    def _w6_lab_norm2_mlp_pair(
        self,
        x_res: torch.Tensor,
        mix_out: torch.Tensor,
        dp: float,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        orig_shape = x_res.shape
        D = orig_shape[-1]
        M = x_res.numel() // D
        if (
            self._can_use_fused_norm2_nvfp4(x_res, M)
            and isinstance(self.mlp, Wave6NVFP4ReLU2MLP)
            and self.mlp._w6_check_sublayer_fp8_transition()
            and not _w6_has_any_hooks(self.norm2)
            and not _w6_has_any_hooks(self.mlp)
            and not _w6_has_any_hooks(self.mlp.w1)
            and not _w6_has_any_hooks(self.mlp.w2)
        ):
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
            return x_sum, _drop_path(mlp_out, dp, self.training)
        return None

    def _run_norm2_mlp(self, x_res: torch.Tensor, mix_out: torch.Tensor) -> torch.Tensor:
        pair = self._w6_lab_norm2_mlp_pair(x_res, mix_out, self.drop_path)
        if pair is not None:
            return pair[0] + pair[1]
        return super()._run_norm2_mlp(x_res, mix_out)

    def _apply_norm2_mlp_pair(
        self,
        x_base: torch.Tensor,
        mix_delta: torch.Tensor,
        dp: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self._w6_lab_norm2_mlp_pair(x_base, mix_delta, dp)
        if pair is not None:
            return pair
        return super()._apply_norm2_mlp_pair(x_base, mix_delta, dp)  # type: ignore[misc]

    def _apply_norm2_mlp(
        self,
        x_base: torch.Tensor,
        mix_delta: torch.Tensor,
        dp: float,
    ) -> torch.Tensor:
        pair = self._w6_lab_norm2_mlp_pair(x_base, mix_delta, dp)
        if pair is not None:
            return pair[0] + pair[1]
        return super()._apply_norm2_mlp(x_base, mix_delta, dp)


class Wave6FusedAsymKVNorm2NVFP4HybridBlock(FusedAsymKVHybridBlock, Wave6FusedNorm2NVFP4HybridBlock):
    """Composes `FusedAsymKVHybridBlock` (`norm1+AsymKV MXFP8`) + `Wave6FusedNorm2NVFP4HybridBlock` (`ult3`/`ult5`).

    Preserves `isinstance` for `FusedAsymKVHybridBlock`, `FusedNorm2NVFP4HybridBlock`,
    `FusedRMSNormMXFP8HybridBlock`, and `VOSHybridBlock` simultaneously!
    """

    _run_norm2_mlp = Wave6FusedNorm2NVFP4HybridBlock._run_norm2_mlp
    _apply_norm2_mlp_pair = Wave6FusedNorm2NVFP4HybridBlock._apply_norm2_mlp_pair
    _apply_norm2_mlp = Wave6FusedNorm2NVFP4HybridBlock._apply_norm2_mlp


class Wave6NativeNVFP4VOSMLP(VOSMLP):
    """Upgrades `060f16e` native zero-subclass `VOSMLP` (`_nvfp4_enabled=True`) to Wave 6A single-load NVFP4."""

    nvfp4_wave6_delayed_amax: bool = True
    nvfp4_wave6_headrooms: tuple[float, ...] = DEFAULT_SITE_HEADROOMS

    def __setattr__(self, name: str, value: Any) -> None:
        if (
            name in _W6_DP_RING_ATTRS
            and isinstance(value, torch.Tensor)
            and (id(self) in _W6_DP_REPLICA_TO_ROOT)
            and not torch.compiler.is_compiling()
        ):
            value = _w6_clone_dp_ring_buf(value)
        super().__setattr__(name, value)

    def _replicate_for_data_parallel(self) -> nn.Module:
        return _w6_track_dp_replica(self, super()._replicate_for_data_parallel())

    def __copy__(self) -> nn.Module:
        return _w6_shallow_copy_mod(self)

    def _reset_wave6_ring_if_present(self) -> None:
        ring = self._buffers.get("_nvfp4_wave6_amax_ring", None) if hasattr(self, "_buffers") else None
        if isinstance(ring, torch.Tensor):
            reset_nvfp4_amax_ring(ring)

    @property
    def _nvfp4_enabled(self) -> bool:
        return bool(self.__dict__.get("_nvfp4_enabled", False))

    @_nvfp4_enabled.setter
    def _nvfp4_enabled(self, value: bool) -> None:
        prev = bool(self.__dict__.get("_nvfp4_enabled", False))
        nxt = bool(value)
        self.__dict__["_nvfp4_enabled"] = nxt
        if (not prev) and nxt and bool(self.__dict__.get("_nvfp4_active", True)):
            self._reset_wave6_ring_if_present()

    @property
    def _nvfp4_active(self) -> bool:
        return bool(self.__dict__.get("_nvfp4_active", False))

    @_nvfp4_active.setter
    def _nvfp4_active(self, value: bool) -> None:
        prev = bool(self.__dict__.get("_nvfp4_active", False))
        nxt = bool(value)
        self.__dict__["_nvfp4_active"] = nxt
        if (not prev) and nxt and bool(self.__dict__.get("_nvfp4_enabled", False)):
            self._reset_wave6_ring_if_present()

    def _w6_check_sublayer_fp8_transition(self) -> bool:
        w1_fp8 = bool(getattr(self.w1, "fp8_enabled", True) and getattr(self.w1, "fp8_active", True))
        w2_fp8 = bool(getattr(self.w2, "fp8_enabled", True) and getattr(self.w2, "fp8_active", True))
        both_on = w1_fp8 and w2_fp8
        was_off = bool(self.__dict__.get("_w6_sub_fp8_was_off", False))
        if not both_on:
            self.__dict__["_w6_sub_fp8_was_off"] = True
            return False
        if was_off:
            self.__dict__["_w6_sub_fp8_was_off"] = False
            self._reset_wave6_ring_if_present()
        return True

    def _get_or_init_amax_ring(self, device: torch.device) -> torch.Tensor:
        ring = getattr(self, "_nvfp4_wave6_amax_ring", None)
        if (
            not isinstance(ring, torch.Tensor)
            or ring.device != device
            or ((not torch.compiler.is_compiling()) and ring.is_inference() and not torch.is_inference_mode_enabled())
        ):
            ring = create_nvfp4_amax_ring(device)
            self.register_buffer("_nvfp4_wave6_amax_ring", ring, persistent=False)
        return ring

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.w3 is None
            and _native_nvfp4_mod is not None
            and self._w6_check_sublayer_fp8_transition()
            and not _w6_has_any_hooks(self.w1)
            and not _w6_has_any_hooks(self.w2)
            and _native_nvfp4_mod.can_use_nvfp4_relu2_mlp(self, x)
        ):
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
    bb0530a+ upstream dispatches norm2+MLP through `_apply_norm2_mlp_pair` (deferred `(x_sum, mlp_delta)` for the
    cross-block L2 fusion), so both entry points are overridden (#1506).
    """

    def _replicate_for_data_parallel(self) -> nn.Module:
        return _w6_track_dp_replica(self, super()._replicate_for_data_parallel())

    def __copy__(self) -> nn.Module:
        return _w6_shallow_copy_mod(self)

    def _w6_native_pair(
        self,
        x_base: torch.Tensor,
        mix_delta: torch.Tensor,
        dp: float,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not (
            isinstance(self.mlp, Wave6NativeNVFP4VOSMLP)
            and _native_nvfp4_mod is not None
            and self.mlp._w6_check_sublayer_fp8_transition()
            and not _w6_has_any_hooks(self.norm2)
            and not _w6_has_any_hooks(self.mlp)
            and not _w6_has_any_hooks(self.mlp.w1)
            and not _w6_has_any_hooks(self.mlp.w2)
            and _native_nvfp4_mod.can_use_fused_add_rmsnorm_nvfp4_mlp(self.norm2, self.mlp, x_base)
        ):
            return None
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
        return x_sum, _drop_path(mlp_out, dp, self.training)

    def _apply_norm2_mlp_pair(
        self,
        x_base: torch.Tensor,
        mix_delta: torch.Tensor,
        dp: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self._w6_native_pair(x_base, mix_delta, dp)
        if pair is not None:
            return pair
        return super()._apply_norm2_mlp_pair(x_base, mix_delta, dp)  # type: ignore[misc]

    def _apply_norm2_mlp(
        self,
        x_base: torch.Tensor,
        mix_delta: torch.Tensor,
        dp: float,
    ) -> torch.Tensor:
        pair = self._w6_native_pair(x_base, mix_delta, dp)
        if pair is not None:
            return pair[0] + pair[1]
        return super()._apply_norm2_mlp(x_base, mix_delta, dp)


def _iter_unique_orig_modules(root: nn.Module):
    """Yield unique unwrapped (`_orig_mod` chain) modules under `root` (`#1672-6a`, `#1787-5`)."""
    seen: set[int] = set()
    for mod in _walk_modules_by_id(root):
        orig = mod
        while hasattr(orig, "_orig_mod"):
            orig = orig._orig_mod
        oid = id(orig)
        if oid not in seen:
            seen.add(oid)
            yield orig


def patch_nvfp4_fused_relu2_wave6(
    model: nn.Module,
    *,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, ...] = DEFAULT_SITE_HEADROOMS,
    fuse_norm2: bool = True,
) -> dict[str, int]:
    """Opt-in Wave 6A composer upgrading ALL NVFP4 MLPs (`gb300_speedup_lab` AND `060f16e` native `second_opt`) in place."""
    hr_tuple = _validate_w6_headrooms(headrooms)
    _sanitize_persistent_sr_seed_bufs()
    raw = _unwrap_root_wrapper(model)

    mlps_upgraded = 0
    norm2_blocks_upgraded = 0
    asymkv_blocks_upgraded = 0
    skipped = 0

    for orig in _iter_unique_orig_modules(raw):
        if type(orig) in (NVFP4ReLU2MLP, Wave6NVFP4ReLU2MLP) and ("forward" not in orig.__dict__):
            _w6_detach_dp_root_on_patch(orig)
            if not isinstance(orig, Wave6NVFP4ReLU2MLP):
                orig._orig_wave6_mlp_state = {  # type: ignore[attr-defined]
                    "had_ring": "_nvfp4_wave6_amax_ring" in orig._buffers,
                    "prev_ring": orig._buffers.get("_nvfp4_wave6_amax_ring", None),
                    "had_delayed": "nvfp4_wave6_delayed_amax" in orig.__dict__,
                    "prev_delayed": orig.__dict__.get("nvfp4_wave6_delayed_amax", None),
                    "had_hr": "nvfp4_wave6_headrooms" in orig.__dict__,
                    "prev_hr": orig.__dict__.get("nvfp4_wave6_headrooms", None),
                }
                orig._orig_wave6_mlp_cls = orig.__class__  # type: ignore[attr-defined]
                orig.__class__ = Wave6NVFP4ReLU2MLP
            orig.nvfp4_wave6_delayed_amax = bool(use_delayed_amax)
            orig.nvfp4_wave6_headrooms = hr_tuple
            dev = orig.w1.weight.device
            if use_delayed_amax:
                orig._get_or_init_amax_ring(dev)
            mlps_upgraded += 1
        elif (
            type(orig) in (VOSMLP, Wave6NativeNVFP4VOSMLP)
            and getattr(orig, "_nvfp4_enabled", False)
            and ("forward" not in orig.__dict__)
        ):
            _w6_detach_dp_root_on_patch(orig)
            if not isinstance(orig, Wave6NativeNVFP4VOSMLP):
                orig._orig_wave6_mlp_state = {  # type: ignore[attr-defined]
                    "had_ring": "_nvfp4_wave6_amax_ring" in orig._buffers,
                    "prev_ring": orig._buffers.get("_nvfp4_wave6_amax_ring", None),
                    "had_delayed": "nvfp4_wave6_delayed_amax" in orig.__dict__,
                    "prev_delayed": orig.__dict__.get("nvfp4_wave6_delayed_amax", None),
                    "had_hr": "nvfp4_wave6_headrooms" in orig.__dict__,
                    "prev_hr": orig.__dict__.get("nvfp4_wave6_headrooms", None),
                }
                orig._orig_wave6_mlp_cls = orig.__class__  # type: ignore[attr-defined]
                orig.__class__ = Wave6NativeNVFP4VOSMLP
            orig.nvfp4_wave6_delayed_amax = bool(use_delayed_amax)
            orig.nvfp4_wave6_headrooms = hr_tuple
            dev = orig.w1.weight.device
            if use_delayed_amax:
                orig._get_or_init_amax_ring(dev)
            mlps_upgraded += 1

    known_asym_mods = {
        FusedAsymKVHybridBlock.__module__,
        FusedNorm2NVFP4HybridBlock.__module__,
        __name__,
    }
    if fuse_norm2:
        for orig in _iter_unique_orig_modules(raw):
            if isinstance(orig, FusedRMSNormMXFP8HybridBlock):
                has_inst_override = ("forward" in orig.__dict__) or ("_run_norm2_mlp" in orig.__dict__)
                if isinstance(getattr(orig, "mlp", None), Wave6NVFP4ReLU2MLP) and not has_inst_override:
                    is_asym_blk = isinstance(orig, FusedAsymKVHybridBlock) or (
                        type(orig) in (
                            FusedRMSNormMXFP8HybridBlock,
                            FusedNorm2NVFP4HybridBlock,
                            Wave6FusedNorm2NVFP4HybridBlock,
                        )
                        and isinstance(getattr(orig, "mixer", None), FusedAsymKVFlashAttention3D)
                    )
                    if is_asym_blk:
                        if type(orig).__module__ not in known_asym_mods:
                            skipped += 1
                            continue
                        _w6_detach_dp_root_on_patch(orig)
                        if not isinstance(orig, Wave6FusedAsymKVNorm2NVFP4HybridBlock):
                            orig._orig_wave6_blk_cls = orig.__class__  # type: ignore[attr-defined]
                            orig.__class__ = Wave6FusedAsymKVNorm2NVFP4HybridBlock
                        asymkv_blocks_upgraded += 1
                    elif type(orig) in (
                        FusedRMSNormMXFP8HybridBlock,
                        FusedNorm2NVFP4HybridBlock,
                        Wave6FusedNorm2NVFP4HybridBlock,
                    ):
                        _w6_detach_dp_root_on_patch(orig)
                        if not isinstance(orig, Wave6FusedNorm2NVFP4HybridBlock):
                            orig._orig_wave6_blk_cls = orig.__class__  # type: ignore[attr-defined]
                            orig.__class__ = Wave6FusedNorm2NVFP4HybridBlock
                        norm2_blocks_upgraded += 1
                    else:
                        skipped += 1
                else:
                    skipped += 1
            elif type(orig) in (VOSHybridBlock, Wave6NativeNVFP4HybridBlock):
                has_inst_override = (
                    ("forward" in orig.__dict__)
                    or ("_apply_norm2_mlp" in orig.__dict__)
                    or ("_apply_norm2_mlp_pair" in orig.__dict__)
                )
                if isinstance(getattr(orig, "mlp", None), Wave6NativeNVFP4VOSMLP) and not has_inst_override:
                    _w6_detach_dp_root_on_patch(orig)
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
    """Restore all Wave 6A blocks & MLPs patched by `patch_nvfp4_fused_relu2_wave6` back to exact pre-patch state."""
    raw = _unwrap_root_wrapper(model)

    blocks_restored = 0
    mlps_restored = 0

    primary_mods = list(_iter_unique_orig_modules(raw))
    primary_ids = {id(m) for m in primary_mods}
    all_mods = list(primary_mods)
    seen_ids = set(primary_ids)
    queue = list(primary_mods)
    while queue:
        cur = queue.pop()
        try:
            reps = _W6_DP_REPLICAS.pop(cur, None)
        except TypeError:
            reps = None
        if reps is not None:
            for r in list(reps):
                if id(r) not in seen_ids:
                    seen_ids.add(id(r))
                    all_mods.append(r)
                    queue.append(r)

    for orig in all_mods:
        if "_orig_wave6_blk_cls" in orig.__dict__ and type(orig) in (
            Wave6FusedNorm2NVFP4HybridBlock,
            Wave6FusedAsymKVNorm2NVFP4HybridBlock,
            Wave6NativeNVFP4HybridBlock,
        ):
            prev_cls = orig.__dict__.pop("_orig_wave6_blk_cls")
            _pop_w6_dp_rep_entry(orig)
            orig.__dict__.pop("_w6_is_dp_replica", None)
            orig.__dict__.pop("_w6_dp_root_ref", None)
            orig.__class__ = prev_cls
            if id(orig) in primary_ids:
                blocks_restored += 1

    for orig in all_mods:
        if "_orig_wave6_mlp_cls" in orig.__dict__ and type(orig) in (
            Wave6NVFP4ReLU2MLP,
            Wave6NativeNVFP4VOSMLP,
        ):
            st = orig.__dict__.pop("_orig_wave6_mlp_state", {})
            ring = orig._buffers.pop("_nvfp4_wave6_amax_ring", None)
            if isinstance(ring, torch.Tensor):
                _clear_ring_seeded_cache_for_view(ring)
            if st.get("had_ring", False) and isinstance(st.get("prev_ring", None), torch.Tensor):
                orig.register_buffer("_nvfp4_wave6_amax_ring", st["prev_ring"], persistent=False)
            prev_cls = orig.__dict__.pop("_orig_wave6_mlp_cls")
            _pop_w6_dp_rep_entry(orig)
            orig.__dict__.pop("_w6_is_dp_replica", None)
            orig.__dict__.pop("_w6_dp_root_ref", None)
            orig.__class__ = prev_cls
            orig.__dict__.pop("_w6_sub_fp8_was_off", None)
            if st.get("had_delayed", False):
                orig.__dict__["nvfp4_wave6_delayed_amax"] = st["prev_delayed"]
            else:
                orig.__dict__.pop("nvfp4_wave6_delayed_amax", None)
            if st.get("had_hr", False):
                orig.__dict__["nvfp4_wave6_headrooms"] = st["prev_hr"]
            else:
                orig.__dict__.pop("nvfp4_wave6_headrooms", None)
            if id(orig) in primary_ids:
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
