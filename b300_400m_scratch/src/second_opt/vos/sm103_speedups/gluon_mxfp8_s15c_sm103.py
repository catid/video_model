"""Wave-13 Blackwell `sm_103` Trunk `MXFP8` + `RMSNorm` + C-Cached Host-Dispatch Accelerator.

Ships strictly inside a brand-new disjoint file
(`gb300_speedup_lab/fp8_trunk/gluon_mxfp8_s15c_sm103.py`), composing cleanly on top of
`gluon_nvfp4_fp8_hpre_opt2.py` (`e4f7ebb`), `gluon_nvfp4_hyena_sm103.py` (`79a303c`),
`gen9_q1_v2_mxfp8_fast.py` (`5a85930`/`dca44d8`), `fa3d_fused_fp8_sdpa.py` (`S15b`),
`s17_stem_gdn2_640_fast.py` (`5f39943`), `s18_corr_loss_640_fast.py` (`2a665dc`), and native
`second_opt` with **ZERO edits to any committed/peer file** and **`0.000000` Step-0 parity**:

1. **Pillar 1 — Blackwell `sm_103` `48 KiB` (BF16) / `80 KiB` (direct `FP32` master weight)
   Persistent `4xSM`/`2xSM` Gluon TMA `128x128` Dual-Axis `SWIZZLE_32_4_4` MXFP8 Quantizers
   (`0` spills, `64` regs, `1.42x - 2.04x` faster than `32x128`, `100.0%` bit-exact!):**
   - `gb300_w13_sm103::mxfp8_quant_tma_v1`: Replaces `32x128` (which suffered 32B partial L2
     sector writes on `q_col_t`) with single-load `128x128` hardware `tma.async_load` + 4x
     thread-local `[32, 128]` slices (`BlockedLayout([1,32],[32,1],[1,4])` -> `0` warp shuffles!)
     + `128B` hardware `tma.async_store` on BOTH `q_row` and `q_col_t`!
   - `gb300_w13_sm103::mxfp8_quant_packed2_tma_v1`: Zero-concatenation TMA packed-2 `[wk; wv]`
     (`pack_axis=0`) and `[dk, dv]` (`pack_axis=1`) Dual-Axis MXFP8 quantizer.
   - `gb300_w13_sm103::mxfp8_bhld_to_blc_tma_v1`: Zero-copy `BLHD`-strided fast path directly
     into `48 KiB` `4xSM` 2D TMA (`2.04x`!), cleanly falling back to `gen9` `32x128` on
     non-BLHD strided layouts.

2. **Pillar 2 — Single-Load `48 KiB` FWD / `80 KiB` BWD Gluon TMA `128x128` Dual-Axis MXFP8
   `ReLU^2` (`blocks[7]` MLP: `1.59x` FWD, `1.30x` BWD, `0` spills, `59-65` regs, `100.0%` bit-exact!):**
   - `gb300_w13_sm103::mxfp8_relu2_fwd_tma_v1` & `gb300_w13_sm103::mxfp8_relu2_bwd_tma_v1`:
     Eliminates the 2nd full HBM pass of `h_pre` & `da` (`-1.0 GB` @ `512^2`, `-1.57 GB` @ `640^2`)
     and all 32B partial L2 sector writes!

3. **Pillar 3 — Exact-BF16-Rounding `BLOCK_R=4` `Add+RMSNorm Stats` + `48 KiB` `4xSM` Gluon TMA
   `128x128` Norm-Apply Dual-Axis MXFP8 (`6x`/step: `1.31x - 1.35x`, `0` spills, `100` regs, bit-exact!):**
   - `gb300_w13_sm103::add_rmsnorm_mxfp8_tma_v1`: Rounds `x_sum` to output dtype before variance
     summation (matching `_wave7_rmsnorm_mxfp8_1stage_u32_kernel` bit-for-bit!) and quantizes
     both axes via `48 KiB` `4xSM` hardware TMA with `0` partial L2 sectors.

4. **Pillar 4 — Persistent `2xSM` Multi-Row (`BLOCK_R=4/2`, `nw=8`, `evict_first`, `0` atomics!)
   RMSNorm Backward (`12x`: `1.26x - 1.29x`) & Fast `int32`-Indexed `AsymKV` Unpool Backward
   (`4x`: `1.52x - 1.55x`, `0` spills!):**
   - `gb300_w13_sm103::rmsnorm_bwd_multi_fast_v1` & `gb300_w13_sm103::rmsnorm_bwd_asym_kv_dsum_fast_v1`:
     Shrinks `dw_part` `3.5x - 5.3x`, overlaps `BLOCK_R=4` vectorized rows per iteration, and
     replaces 10 `int64` divisions/row in AsymKV unpool with fast `int32` spatial math.

5. **Pillar 5 — Zero-Overhead C-Cached `ck.run` Host Dispatch for `FP32` Master-Weight NVFP4
   Quant (`~30x`/step) & `2-Stage Add+RMSNorm+NVFP4` (`~10x`/step) (`-2.10+ ms` CPU wall time saved,
   `0.000000` bit-exact!):**
   - Eliminates `~50x` PyTorch `torch.ops` + Triton Python binder calls inside patched trunk blocks
     while preserving exact pointer-alignment specialization, `equal_to_1` / `i32` / live-hook /
     CUDAGraph capture guards, and seamless composition with `e4f7ebb` Option-2 FP8 `h_pos` save!

6. **Pillar 6 — `64B` Hardware TMA-Store `[128, 32]` `uint16` NVFP4 Quantizers (`0` spills,
   `48-80 KiB` SMEM, `100.0%` bit-exact!):**
   - Eliminates `32`-row-strided L2 write amplification (`4x` RMW!) in `BlockedLayout([1,16],[32,1],[4,1])`
     by staging `[128, 32]` `uint16` (`8 KiB`) in SMEM and issuing hardware `64B` `tma.async_store`:
     - `NV4-TMAStore48K` (`48 KiB`, `4xSM`, `1.72x-1.85x`),
     - `Opt2-FWD-TMAStore64K` (`64 KiB`, `3xSM`, `1.31x-1.33x`) & `Opt2-BWD-TMAStore64K` (`64 KiB`, `3xSM`, `1.16x-1.17x`),
     - `FM2-TMAStore80K` (`80 KiB`, `2xSM`) & `Batched3-TMAStore48K` (`48 KiB`, `4xSM`, `dq/dk/dv`).

All custom ops live under the disjoint `gb300_w13_sm103::*` namespace with public
`torch.library.Library("gb300_w13_sm103", "IMPL")` `AutocastCUDA` (`float64`-preserving),
non-aliasing stride-exact `register_fake` (incl. `R==0`/`C==0`), direct `FP32` master-weight
quantization (zero `.to(bf16)` double-quant), Step-90% BF16 cooldown & eval compliance,
`grad_checkpoint=True` single-rotation safety, separate `wq/wk/wv` preserved for `NorOKLS(2048)`,
`0` spills, `SMEM <= 80.5 KiB <= 99 KiB`, `0` CUDAGraphs required.
"""

from __future__ import annotations

from collections import defaultdict
import contextlib
import copy as _py_copy
import math
import sys
import types
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as _torch_ckpt
try:
    from torch._higher_order_ops.effects import _EffectType, _register_effectful_op
except Exception:  # pragma: no cover
    _EffectType = None  # type: ignore[assignment]
    _register_effectful_op = None  # type: ignore[assignment]

from second_opt.model import RMSNorm as _VOSRMSNorm
from second_opt.vos import fp8_fused as _so_fp8f
from second_opt.vos import nvfp4_mlp as _so_nv4m
from second_opt.vos import nvfp4_qkv as _so_nv4q
from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_linear import FP8Linear, _ceil_div, _pad_up
from second_opt.vos.models import VOSHybridBlock, VOSMLP as _VOSMLP

from second_opt.vos.sm103_speedups import fused_relu2_mxfp8 as _fr2
from second_opt.vos.sm103_speedups import gen9_q1_v2_mxfp8_fast as _g9
from second_opt.vos.sm103_speedups import gluon_nvfp4_fp8_hpre_opt2 as _opt2
from second_opt.vos.sm103_speedups import gluon_nvfp4_hyena_sm103 as _g_sm103

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as ttgl
    from triton.experimental.gluon.language.nvidia.blackwell import (
        allocate_tensor_memory,
        fence_async_shared,
        mbarrier,
        tcgen05_mma,
        tma,
    )
    from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor

    _HAS_GLUON = True
except Exception:  # pragma: no cover
    gluon = None  # type: ignore[assignment]
    ttgl = None  # type: ignore[assignment]
    allocate_tensor_memory = None  # type: ignore[assignment]
    fence_async_shared = None  # type: ignore[assignment]
    mbarrier = None  # type: ignore[assignment]
    tcgen05_mma = None  # type: ignore[assignment]
    tma = None  # type: ignore[assignment]
    TensorDescriptor = None  # type: ignore[assignment]
    _HAS_GLUON = False


FP8_E4M3_MAX: float = 448.0
NVFP4_MAX_PRODUCT: float = _so_nv4m.NVFP4_MAX_PRODUCT
# Exact (`force_exact_amax`) NVFP4 global-scale multiplier on the PRE-RHT amax: the normalized 16-point RHT can grow
# |x|_inf by at most sqrt(16) = 4x, so 4.0 never clips (matches the lab's 4x worst-case cold scale, #935-8).
_W13_EXACT_RHT_MULT: float = 4.0

_W13_ENABLE_FAST_LAUNCH: bool = True
_W13_CK_CACHE: dict[Any, tuple[Any, Any, Any, Any]] = {}
_W13_COMPILED_AUDIT: dict[Any, Any] = {}
_W13_EMPTY_SENTINELS: dict[tuple[str, int | None, torch.dtype], torch.Tensor] = {}
_W13_SM_COUNT_CACHE: dict[int | None, int] = {}
_W13_BLACKWELL_CACHE: dict[int | None, bool] = {}

_W13_LAY128_BF16: Any = (
    ttgl.NVMMASharedLayout.get_default_for([128, 128], ttgl.bfloat16) if _HAS_GLUON else None
)
_W13_LAY128_FP32: Any = (
    ttgl.NVMMASharedLayout.get_default_for([128, 128], ttgl.float32) if _HAS_GLUON else None
)
_W13_LAY128_FP8: Any = (
    ttgl.NVMMASharedLayout.get_default_for([128, 128], ttgl.float8e4nv) if _HAS_GLUON else None
)
# Upstream API drift guard: `second_opt` `bb0530a` appended a runtime `sr_seed` arg to the stage-2 kernel.
_W13_S2_HAS_SR_SEED: bool = bool(
    _HAS_TRITON
    and getattr(_so_nv4m, "_rmsnorm_nvfp4_single_load_128x128_kernel", None) is not None
    and "sr_seed" in getattr(_so_nv4m._rmsnorm_nvfp4_single_load_128x128_kernel, "arg_names", ())
)

_W13_LAY32_U16: Any = (
    ttgl.NVMMASharedLayout.get_default_for([128, 32], ttgl.uint16) if _HAS_GLUON else None
)


# =============================================================================
# 0. Guards, Zero-Overhead Launchers, & Audit Helpers
# =============================================================================

def _w13_is_capturing(device: torch.device | torch.Tensor) -> bool:
    """CUDA-graph capture probe that never touches the CUDA runtime for CPU/meta/FakeTensor/OOB ordinals (#962-4, #1882-5a)."""
    if torch.compiler.is_compiling() or _g_sm103._gluon_in_fake_tensor_mode():
        return False
    if isinstance(device, torch.Tensor):
        if (not device.is_cuda) or _g_sm103._gluon_is_fake_tensor(device) or (not torch.cuda.is_available()):
            return False
        dev = _w13_norm_cuda_device(device.device)
    else:
        if device.type != "cuda" or not torch.cuda.is_available():
            return False
        dev = _w13_norm_cuda_device(device)
    if dev.index is not None and (dev.index < 0 or dev.index >= int(torch.cuda.device_count())):
        return False
    with torch.cuda.device(dev):
        return bool(torch.cuda.is_current_stream_capturing())


def _w13_norm_cuda_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None and torch.cuda.is_available() and not _g_sm103._gluon_in_fake_tensor_mode():
        return torch.device("cuda", torch.cuda.current_device())
    return device


def is_wave13_mxfp8_sm103_available(device: torch.device | None = None) -> bool:
    """Return True iff Blackwell (`sm_100+`) CUDA + Triton 3.9 Gluon TMA is available."""
    if (not _HAS_TRITON) or (not _HAS_GLUON) or _g_sm103._gluon_in_fake_tensor_mode():
        return False
    if device is not None:
        if device.type != "cuda" or not torch.cuda.is_available():
            return False
        dev = _w13_norm_cuda_device(device)
        idx = dev.index
        if idx is None or idx < 0 or idx >= int(torch.cuda.device_count()):
            return False
        cached = _W13_BLACKWELL_CACHE.get(idx)
        if cached is not None:
            return cached
        ok = bool(_so_nv4m._is_blackwell_cuda(dev))
        if not _w13_is_capturing(dev):
            _W13_BLACKWELL_CACHE[idx] = ok
            if ok:
                _w13_up_gpu_sr_seed_buf(dev)
        return ok
    if not torch.cuda.is_available():
        return False
    ndev = int(torch.cuda.device_count())
    if ndev <= 0:
        return False
    dev = torch.device("cuda", torch.cuda.current_device())
    idx = dev.index
    if idx is None or idx < 0 or idx >= ndev:
        return False
    cached = _W13_BLACKWELL_CACHE.get(idx)
    if cached is not None:
        return cached
    ok = bool(_so_nv4m._is_blackwell_cuda(dev))
    if not _w13_is_capturing(dev):
        _W13_BLACKWELL_CACHE[idx] = ok
        if ok:
            _w13_up_gpu_sr_seed_buf(dev)
    return ok


def _w13_num_sms(device: torch.device) -> int:
    dev = _w13_norm_cuda_device(device)
    idx = dev.index
    n = _W13_SM_COUNT_CACHE.get(idx)
    if n is None:
        n = int(torch.cuda.get_device_properties(dev).multi_processor_count)
        if not _w13_is_capturing(dev):
            _W13_SM_COUNT_CACHE[idx] = n
    return n


def _w13_empty_sentinel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if torch.compiler.is_compiling() or _g_sm103._gluon_in_fake_tensor_mode():
        return torch.empty((0,), device=device, dtype=dtype)
    dev = _w13_norm_cuda_device(device)
    if dev.type == "cuda":
        if (not torch.cuda.is_available()) or (
            dev.index is not None and (dev.index < 0 or dev.index >= int(torch.cuda.device_count()))
        ):
            return torch.empty((0,), device=device, dtype=dtype)
        if _w13_is_capturing(dev):
            with torch.inference_mode(False):
                return torch.empty((0,), device=dev, dtype=dtype)
    key = (dev.type, dev.index, dtype)
    t = _W13_EMPTY_SENTINELS.get(key)
    if t is None or _g_sm103._gluon_is_fake_tensor(t) or t.device != dev or t.is_inference():
        with torch.inference_mode(False):
            t = torch.empty((0,), device=dev, dtype=dtype)
        _W13_EMPTY_SENTINELS[key] = t
    return t


def _w13_has_triton_hooks() -> bool:
    """Live post-warmup check for Triton debug/interpret mode or active launch hooks."""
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


def _w13_int_spec_tag(v: int) -> int:
    """Match Triton 3.9 `native_specialize_impl` (`1` -> constexpr, `% 16 == 0` -> `'D'`, else `''`) + `i32`/`i64` width."""
    iv = int(v)
    base = 1 if iv == 1 else (2 if (iv % 16 == 0) else 0)
    return base if (-2147483648 <= iv <= 2147483647) else (base + 4)


def _w13_fwd_col_sr(use_bwd_sr: bool) -> bool:
    """Upstream Gen-10 (`bb0530a`, CroissAttn Gap #1): SR on forward-saved NVFP4 COL operands whenever
    `use_bwd_sr` (kill switch `SECOND_OPT_NVFP4_FWD_COL_SR=0` / `set_nvfp4_fwd_col_sr(False)`). The Wave-13
    intercepts must honor it like the native MLP/QKV/linear (#1266 guardrail). False on pre-Gen-10 upstream."""
    fn = getattr(_so_nv4m, "_fwd_col_sr", None)
    return bool(fn(bool(use_bwd_sr))) if callable(fn) else False


def _w13_up_sr_col_kw(use_sr_col: bool) -> dict[str, Any]:
    """`use_sr_col=True` kwarg for upstream/lab ops only when requested (keeps pre-Gen-10 upstream callable)."""
    return {"use_sr_col": True} if use_sr_col else {}


_W13_ARG_PROBE_CACHE: dict[tuple[int, str], tuple[Any, bool]] = {}


def _w13_callable_has_arg(fn: Any, name: str) -> bool:
    """Feature-detect upstream API drift (`b6a1e0c` `is_weight`, ...): `torch.library` CustomOpDef schema, Triton
    `JITFunction.arg_names`, or a plain Python signature. Cached per (callable, name); the cache pins `fn` so a
    recycled `id()` (e.g. a GC'd monkeypatched callable) can never return a stale answer."""
    key = (id(fn), name)
    hit = _W13_ARG_PROBE_CACHE.get(key)
    if hit is not None and hit[0] is fn:
        return hit[1]
    ok = False
    try:
        if hasattr(fn, "arg_names") and getattr(fn, "arg_names") is not None:
            ok = name in tuple(fn.arg_names or ())
        elif hasattr(fn, "fn") and hasattr(fn.fn, "arg_names") and getattr(fn.fn, "arg_names") is not None:
            ok = name in tuple(fn.fn.arg_names or ())
        elif hasattr(fn, "_opoverload"):
            ok = any(a.name == name for a in fn._opoverload._schema.arguments)
        elif hasattr(fn, "_init_fn") and callable(fn._init_fn):
            import inspect as _inspect

            ok = name in _inspect.signature(fn._init_fn).parameters
        elif callable(fn):
            import inspect as _inspect

            ok = name in _inspect.signature(fn).parameters
    except (TypeError, ValueError, AttributeError):
        ok = False
    _W13_ARG_PROBE_CACHE[key] = (fn, bool(ok))
    return bool(ok)


def _w13_is_weight_kw(fn: Any, is_weight: bool) -> dict[str, Any]:
    """`is_weight=True` (upstream `b6a1e0c` Guardrail #1 / [A01]: FP32 master weights round to BF16 before amax &
    quant) only when requested AND accepted by `fn` (keeps pre-`b6a1e0c` upstream / lab callables working)."""
    return {"is_weight": True} if (is_weight and _w13_callable_has_arg(fn, "is_weight")) else {}


def _w13_up_gpu_sr_seed_buf(device: torch.device) -> torch.Tensor | None:
    """Upstream `b6a1e0c` per-device `int32[1]` CUDA-graph-safe GPU SR seed (advanced in-ring by
    `_rotate_amax_ring_kernel(ADVANCE_SR_SEED=True)`); kernels use `host_seed ^ load(buf)`. `None` pre-`b6a1e0c`."""
    fn = getattr(_so_nv4m, "_get_gpu_sr_seed_buf", None)
    if not callable(fn) or device.type != "cuda" or (not torch.cuda.is_available()) or _g_sm103._gluon_in_fake_tensor_mode():
        return None
    dev = _w13_norm_cuda_device(device)
    if dev.index is None or dev.index < 0 or dev.index >= int(torch.cuda.device_count()):
        return None
    buf_map = getattr(_so_nv4m, "_GPU_SR_SEED_BUFS", None)
    if _g_sm103._gluon_is_tracing_or_compiling():
        if isinstance(buf_map, dict) and dev.index is not None:
            existing = buf_map.get(int(dev.index))
            if existing is not None and (not _g_sm103._gluon_is_fake_tensor(existing)) and existing.device == dev:
                return existing
        return None
    if isinstance(buf_map, dict) and dev.index is not None:
        existing = buf_map.get(int(dev.index))
        if existing is not None and (not _g_sm103._gluon_is_fake_tensor(existing)) and existing.device == dev and (not existing.is_inference()):
            return existing
        if _w13_is_capturing(dev):
            # Cold manual CUDAGraph capture: `torch.empty` records 0 `cudaMemsetAsync` nodes so replays never reset seed!
            with torch.inference_mode(False), torch.cuda.device(dev):
                buf = torch.empty((1,), device=dev, dtype=torch.int32)
            buf_map[int(dev.index)] = buf
            return buf
    with torch.inference_mode(False):
        return fn(dev)


def _w13_contig_16b(t: torch.Tensor) -> torch.Tensor:
    """Return a contiguous tensor whose CUDA data pointer is 16-byte aligned (#1541: avoids unaligned spill variants)."""
    t = t.resolve_neg().resolve_conj()
    c = t if t.is_contiguous() else t.contiguous()
    if (
        c.is_cuda
        and (not torch.compiler.is_compiling())
        and (not isinstance(c, torch._subclasses.FakeTensor))
        and c.numel() > 0
        and ((c.data_ptr() & 15) != 0)
    ):
        return c.clone(memory_format=torch.contiguous_format)
    return c


def _w13_ckpt_replay_begin(amax_ring: torch.Tensor, s_idx: int) -> tuple[Any, tuple[bool, int] | None, bool]:
    """Upstream `b6a1e0c` [GB-P1-4] checkpoint replay: returns `(replay_key, replay, first_pass)`. During
    `checkpoint(use_reentrant=False)` recompute `replay = (was_exact, seed)` recorded by the original forward (the
    recompute must reuse mode + SR seed and must not touch the ring / SR counter); `None` on pre-`b6a1e0c`."""
    reg = getattr(_so_nv4m, "_RING_CKPT_REPLAY", None)
    first_fn = getattr(_so_nv4m, "_is_checkpoint_first_pass", None)
    ring_key_fn = getattr(_so_nv4m, "_ring_key", None)
    if reg is None or not callable(first_fn) or not callable(ring_key_fn):
        return None, None, False
    rkey = (ring_key_fn(amax_ring), int(s_idx))
    if _so_nv4m._is_checkpoint_recomputing():
        return rkey, reg.get(rkey), False
    return rkey, None, bool(first_fn())


def _w13_rtn_occupancy_kw(num_warps: int, any_sr: bool, *, dtype: torch.dtype | None = None) -> dict[str, Any]:
    """Mirror upstream `_rtn_occupancy_kw` (RTN 4-warp single-load capped at 168 regs, 0 spills), skipping FP16 (#1541)."""
    if dtype == torch.float16:
        return {}
    fn = getattr(_so_nv4m, "_rtn_occupancy_kw", None)
    return dict(fn(int(num_warps), bool(any_sr))) if callable(fn) else {}


def _w13_validate_amax_ring(
    amax_ring: torch.Tensor,
    site_idx: int,
    *,
    min_sites: int = 1,
    dev: torch.device | None = None,
) -> None:
    """Strict 2D contiguous `int32[S, 6]` `amax_ring` validation (#1524-7)."""
    s_idx = int(site_idx)
    slots = int(_so_nv4m.NVFP4_RING_SLOTS)
    if (
        not isinstance(amax_ring, torch.Tensor)
        or amax_ring.dtype != torch.int32
        or amax_ring.ndim != 2
        or amax_ring.shape[1] != slots
    ):
        got_shape = tuple(amax_ring.shape) if isinstance(amax_ring, torch.Tensor) else type(amax_ring).__name__
        got_dt = getattr(amax_ring, "dtype", None)
        raise ValueError(f"amax_ring must be 2D int32 [S, {slots}], got {got_shape} {got_dt}")
    if not amax_ring.is_contiguous():
        raise ValueError("amax_ring must be contiguous")
    if dev is not None and amax_ring.device != dev:
        raise ValueError(f"amax_ring device {amax_ring.device} != operand device {dev}")
    need_sites = max(s_idx + 1, int(min_sites))
    if s_idx < 0 or amax_ring.shape[0] < need_sites:
        raise ValueError(
            f"amax_ring shape {tuple(amax_ring.shape)} too small for site_idx={s_idx} "
            f"(need [>= {need_sites}, {slots}])"
        )


def _w13_validate_rmsnorm_weight(
    weight: torch.Tensor,
    D: int,
    dev: torch.device,
    *,
    prefix: str = "",
) -> None:
    """Strict 1D `(D,)` + matching-device RMSNorm weight validation (#1524-7)."""
    pfx = f"{prefix}: " if prefix else ""
    if weight.ndim != 1 or weight.shape[0] != D:
        raise ValueError(f"{pfx}RMSNorm weight shape {tuple(weight.shape)} != ({int(D)},)")
    if weight.device != dev:
        raise ValueError(f"{pfx}RMSNorm weight device {weight.device} != operand device {dev}")


def _w13_validate_da(da: torch.Tensor, x: torch.Tensor) -> None:
    """Strict `da` shape + device validation for `fuse_mode == 2` (#1524-7)."""
    if da.shape != x.shape:
        raise ValueError(f"fuse_mode=2 requires da.shape == x.shape, got {tuple(da.shape)} vs {tuple(x.shape)}")
    if da.device != x.device:
        raise ValueError(f"fuse_mode=2 requires da.device == x.device, got {da.device} vs {x.device}")


# ---- #1694-2a + #1867-3: Storage-anchored shared-ring handle table (survives `amax_ring=r.detach()` GC!) ----
_W13_RING_HANDLE_NEXT: int = 1
_W13_RING_HANDLES: dict[int, tuple[Any, ...]] = {}
_W13_STORAGE_TO_RING_HANDLE: weakref.WeakKeyDictionary[Any, dict[tuple[Any, ...], int]] = weakref.WeakKeyDictionary()
_W13_FUNC_RING_ALIAS: weakref.WeakKeyDictionary[Any, dict[tuple[Any, ...], int]] = weakref.WeakKeyDictionary()
_W13_COMMIT_SEED_DQKV: int = 1 << 28
_W13_COMMIT_SEED_WQKV: int = 1 << 29


def _w13_prune_dead_ring_handles() -> None:
    for h in [k for k, v in _W13_RING_HANDLES.items() if v[0]() is None]:
        _W13_RING_HANDLES.pop(h, None)


def _w13_register_ring_handle(amax_ring: torch.Tensor | None) -> int:
    """Return a monotonic Python `int` handle (`0` when `None`/`FakeTensor`) resolving functionalized aliases &
    temporary `r.detach()` views via `(UntypedStorage, view_key)` without storing a mutable Tensor on `ctx` (#1694-2a, #1867-3, #1882-2a)."""
    global _W13_RING_HANDLE_NEXT
    if amax_ring is None or _g_sm103._gluon_is_fake_tensor(amax_ring) or amax_ring.ndim == 0 or amax_ring.shape[0] == 0:
        return 0
    st = amax_ring.untyped_storage()
    info = _g_sm103._gluon_make_ring_info(amax_ring)
    view_key = info[1:6]
    als_map = _W13_FUNC_RING_ALIAS.get(st)
    if isinstance(als_map, dict):
        als_h = als_map.get(view_key)
        if als_h is not None and als_h in _W13_RING_HANDLES and _W13_RING_HANDLES[als_h][0]() is not None:
            return int(als_h)
    by_view = _W13_STORAGE_TO_RING_HANDLE.get(st)
    if by_view is None:
        by_view = {}
        _W13_STORAGE_TO_RING_HANDLE[st] = by_view
    h_existing = by_view.get(view_key)
    if h_existing is not None and h_existing in _W13_RING_HANDLES:
        _W13_RING_HANDLES[h_existing] = info
        return int(h_existing)
    if len(_W13_RING_HANDLES) >= 256:
        _w13_prune_dead_ring_handles()
    _W13_RING_HANDLE_NEXT = (_W13_RING_HANDLE_NEXT % 0x7FFFFFFE) + 1
    h = int(_W13_RING_HANDLE_NEXT)
    _W13_RING_HANDLES[h] = info
    by_view[view_key] = h
    return h


def _w13_resolve_ring_handle(ring_handle: int) -> torch.Tensor | None:
    if int(ring_handle) <= 0:
        return None
    entry = _W13_RING_HANDLES.get(int(ring_handle))
    return _g_sm103._gluon_reconstruct_ring_from_info(entry)


_W13_WORK_SEEDED_MASK: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
_W13_SNAP_SEEDED_MASK: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()


def _impl_w13_prepare_bwd_ring_work(
    bwd_ring_snap: torch.Tensor,
    eager_seeded_mask: int,
    ring_h_int: int = 0,
    ring_h_t: torch.Tensor | None = None,
) -> torch.Tensor:
    with torch.inference_mode(False), torch.no_grad():
        work = bwd_ring_snap.clone(memory_format=torch.contiguous_format)
        if work.ndim == 2 and int(work.shape[1]) >= 6 and int(work.shape[0]) > 0:
            work[:, 5].zero_()
    if _g_sm103._gluon_is_fake_tensor(work) or _g_sm103._gluon_is_fake_tensor(bwd_ring_snap):
        return work
    eff_mask: int | None = int(eager_seeded_mask) if int(eager_seeded_mask) >= 0 else None
    if eff_mask is None:
        eff_mask = _W13_SNAP_SEEDED_MASK.get(bwd_ring_snap.untyped_storage())
    if eff_mask is None:
        h_val = int(ring_h_int) if int(ring_h_int) > 0 else (
            _g_sm103._gluon_extract_handle_id(ring_h_t) if ring_h_t is not None else 0
        )
        if h_val <= 0 and bwd_ring_snap.ndim > 0 and int(bwd_ring_snap.shape[0]) > 0:
            als_map = _W13_FUNC_RING_ALIAS.get(bwd_ring_snap.untyped_storage())
            if isinstance(als_map, dict):
                h_val = int(als_map.get(_g_sm103._gluon_make_ring_info(bwd_ring_snap)[1:6], 0))
        live_r = _w13_resolve_ring_handle(h_val) if h_val > 0 else None
        if live_r is not None:
            eff_mask = int(_so_nv4m._RING_SEEDED_MASK.get(_so_nv4m._ring_key(live_r), 0))
        elif not _w13_is_capturing(work):
            n_s = int(work.shape[0]) if work.ndim == 2 else 0
            eff_mask = sum((1 << s_i) for s_i in range(n_s) if _g_sm103._gluon_is_ring_site_seeded(bwd_ring_snap, s_i))
        else:
            eff_mask = 0
    _W13_WORK_SEEDED_MASK[work.untyped_storage()] = int(eff_mask)
    if int(eff_mask) > 0 and work.ndim == 2:
        n_s = int(work.shape[0])
        for s_i in range(n_s):
            if int(eff_mask) & (1 << s_i):
                _g_sm103._gluon_mark_ring_seeded_safe(work, s_i, allow_during_capture=True)
    return work


def _w13_prepare_bwd_ring_work(
    bwd_ring_snap: torch.Tensor,
    eager_seeded_mask: int,
    ring_h_int: int = 0,
    ring_h_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Clone contiguous `bwd_ring_snap` with zeroed `slot 5` and propagate seeded-site mask (`0` CG host syncs, `#1992-P1-3`)."""
    if _g_sm103._gluon_is_tracing_or_compiling():
        eff_h_t = (
            ring_h_t
            if (ring_h_t is not None and ring_h_t.numel() > 0)
            else _g_sm103._gluon_make_handle_tensor(int(ring_h_int))
        )
        return _w13_prepare_bwd_ring_work_op(bwd_ring_snap, eff_h_t, int(eager_seeded_mask))
    return _impl_w13_prepare_bwd_ring_work(bwd_ring_snap, int(eager_seeded_mask), int(ring_h_int), ring_h_t)


# ---- #1524-3 & #1694-2c: Invocation-local `_CheckpointFrame` / reentrant `CheckpointFunction` FIFO replay ----
_W13_CKPT_FRAME_CLS: Any = getattr(_torch_ckpt, "_CheckpointFrame", None)
_W13_CKPT_FILE: str = str(getattr(_torch_ckpt, "__file__", ""))
_W13_CKPT_FRAME_TAPES: weakref.WeakKeyDictionary[Any, dict[Any, Any]] = weakref.WeakKeyDictionary()


def _w13_find_enclosing_ckpt_frames() -> list[Any]:
    """Return active checkpoint frames from innermost to outermost on the Python stack (invoked only inside ckpt)."""
    found: list[Any] = []
    g_stack = _g_sm103._gluon_active_ckpt_stack()
    if g_stack:
        return [fr for fr, _, _ in reversed(g_stack)]
    if _W13_CKPT_FRAME_CLS is None:
        return found
    seen_ids: set[int] = set()

    def _add(v: Any) -> None:
        cand = v() if isinstance(v, weakref.ReferenceType) else v
        if isinstance(cand, _W13_CKPT_FRAME_CLS) and id(cand) not in seen_ids:
            seen_ids.add(id(cand))
            found.append(cand)

    try:
        f: Any = sys._getframe(1)
    except Exception:
        return found
    while f is not None:
        if f.f_code.co_filename == _W13_CKPT_FILE:
            for v in f.f_locals.values():
                _add(v)
                gf = getattr(v, "gi_frame", None) or getattr(getattr(v, "gen", None), "gi_frame", None)
                if gf is not None:
                    for gv in gf.f_locals.values():
                        _add(gv)
        f = f.f_back
    return found


def _w13_active_ckpt_stack() -> list[tuple[Any, bool, Any]]:
    """Return outer-to-inner `[(frame, is_recomputing, gid_key), ...]` across nested reentrant & non-reentrant ckpts."""
    if torch.compiler.is_compiling():
        return []
    g_stack = _g_sm103._gluon_active_ckpt_stack()
    if g_stack:
        return list(g_stack)
    if _W13_CKPT_FRAME_CLS is None:
        return []
    top_fn = getattr(getattr(torch._C, "_autograd", None), "_top_saved_tensors_default_hooks", None)
    if not callable(top_fn):
        return []
    try:
        top = top_fn(True)
    except Exception:
        return []
    if not top or not getattr(top[0], "_checkpoint_internal", False):
        return []
    pack_fn = getattr(top[0], "__wrapped__", top[0])
    cells = getattr(pack_fn, "__closure__", None) or ()
    frame_pass1: Any | None = None
    frame_recomp: Any | None = None
    gid_val: Any = None
    for cell in cells:
        try:
            v = cell.cell_contents
        except ValueError:
            continue
        if isinstance(v, _W13_CKPT_FRAME_CLS):
            frame_pass1 = v
        elif isinstance(v, weakref.ReferenceType):
            deref = v()
            if isinstance(deref, _W13_CKPT_FRAME_CLS):
                frame_recomp = deref
        elif gid_val is None and not isinstance(v, bool):
            gid_val = v
    tid_fn = getattr(torch._C, "_current_graph_task_id", None)
    tid = int(tid_fn()) if callable(tid_fn) else -1
    if frame_recomp is not None:
        return [(frame_recomp, True, tid if gid_val is None else gid_val)]
    if frame_pass1 is not None:
        frames = _w13_find_enclosing_ckpt_frames()
        if frame_pass1 not in frames:
            frames.insert(0, frame_pass1)
        out_stack: list[tuple[Any, bool, Any]] = []
        for fr in reversed(frames):
            is_r = (fr is not frame_pass1) and (fr in _W13_CKPT_FRAME_TAPES) and (tid != -1)
            out_stack.append((fr, is_r, tid if is_r else -1))
        return out_stack
    return []


def _w13_active_ckpt_frame_and_mode() -> tuple[Any | None, bool, Any]:
    """Return `(checkpoint_frame, is_recomputing, gid_key)` for both `use_reentrant=False` and `use_reentrant=True`."""
    stack = _w13_active_ckpt_stack()
    if stack:
        for idx_s in range(len(stack) - 1, -1, -1):
            if stack[idx_s][1]:
                return stack[idx_s]
        return stack[-1]
    if torch.compiler.is_compiling():
        return None, False, -1
    return None, bool(_so_nv4m._is_checkpoint_recomputing()), -1


def _w13_is_checkpoint_recomputing() -> bool:
    if torch.compiler.is_compiling():
        return False
    for _, recomp, _ in _w13_active_ckpt_stack():
        if recomp:
            return True
    return bool(_so_nv4m._is_checkpoint_recomputing())


def _w13_frame_tape_get_or_create(frame: Any, bucket: Any) -> tuple[list[Any], defaultdict[Any, int], dict[Any, Any]]:
    tape = _W13_CKPT_FRAME_TAPES.get(frame)
    if tape is None:
        tape = {}
        _W13_CKPT_FRAME_TAPES[frame] = tape
    entry = tape.get(bucket)
    if entry is None:
        entry = ([], defaultdict(int), {})
        tape[bucket] = entry
    elif len(entry) == 2:
        entry = (entry[0], entry[1], {})
        tape[bucket] = entry
    return entry


def _w13_snapshot_pre_consumed(records: list[Any]) -> set[tuple[int, Any, int]]:
    out: set[tuple[int, Any, int]] = set()
    sent = _g_sm103._SAC_CONSUMED_SENTINEL
    if sent is None:
        return out
    for rec in records:
        rec_sac = rec[1] if (isinstance(rec, tuple) and len(rec) == 2 and isinstance(rec[1], tuple)) else ()
        for st, k_op, i_op in rec_sac:
            f_st = st.get(k_op) if isinstance(st, dict) else None
            if isinstance(f_st, dict) and (f_st.get(i_op) is sent):
                out.add((id(st), k_op, i_op))
    return out


def _w13_ckpt_tape_step_stack(
    stack: list[tuple[Any, bool, Any]],
    bucket: Any,
    make_val_fn: Any,
) -> tuple[Any, bool]:
    """Record on pass 1 across all enclosing Pass-1 frames and replay from the nearest recomputing frame on pass 2+,
    skipping SAC-saved entries (`#1883-3b`, `#1886-1`, `#1904-3`, `#1905-1`) and propagating into inner Pass-1 frames."""
    recomp_idx: int | None = None
    for idx_s in range(len(stack) - 1, -1, -1):
        if stack[idx_s][1]:
            recomp_idx = idx_s
            break
    if recomp_idx is not None:
        r_frame, _, r_gid = stack[recomp_idx]
        records, cursors, pre_map = _w13_frame_tape_get_or_create(r_frame, bucket)
        cur = int(cursors[r_gid])
        if cur == 0:
            pre_c = _w13_snapshot_pre_consumed(records)
            pre_map[r_gid] = pre_c
        else:
            pre_c = pre_map.get(r_gid)
        while cur < len(records):
            raw_rec = records[cur]
            cur += 1
            cursors[r_gid] = cur
            if cur >= len(records):
                pre_map.pop(r_gid, None)
            if isinstance(raw_rec, tuple) and len(raw_rec) == 2 and isinstance(raw_rec[1], tuple):
                val, rec_sac = raw_rec
            else:
                val, rec_sac = raw_rec, ()
            if _g_sm103._gluon_is_sac_consumed(rec_sac, pre_c):
                for k_in in range(recomp_idx + 1, len(stack)):
                    inner_frame, inner_recomp, _ = stack[k_in]
                    if (not inner_recomp) and (
                        _W13_CKPT_FRAME_CLS is None or not isinstance(inner_frame, _W13_CKPT_FRAME_CLS)
                    ):
                        _w13_frame_tape_get_or_create(inner_frame, bucket)[0].append((val, ()))
                continue
            live_sac_by_fr = _g_sm103._gluon_capture_sac_tags_by_frame(stack) if (recomp_idx + 1 < len(stack)) else None
            for k_in in range(recomp_idx + 1, len(stack)):
                inner_frame, inner_recomp, _ = stack[k_in]
                if not inner_recomp:
                    in_sac = live_sac_by_fr[k_in] if live_sac_by_fr is not None else ()
                    _w13_frame_tape_get_or_create(inner_frame, bucket)[0].append((val, in_sac))
            return val, True
        val_fb = make_val_fn(True)
        live_sac_fb = _g_sm103._gluon_capture_sac_tags_by_frame(stack) if (recomp_idx + 1 < len(stack)) else None
        for k_in in range(recomp_idx + 1, len(stack)):
            inner_frame, inner_recomp, _ = stack[k_in]
            if not inner_recomp:
                in_sac = live_sac_fb[k_in] if live_sac_fb is not None else ()
                _w13_frame_tape_get_or_create(inner_frame, bucket)[0].append((val_fb, in_sac))
        return val_fb, True

    val = make_val_fn(False)
    sac_by_fr = _g_sm103._gluon_capture_sac_tags_by_frame(stack) if stack else ()
    for idx_p, (p1_frame, p1_recomp, _) in enumerate(stack):
        if not p1_recomp:
            p_sac = sac_by_fr[idx_p] if idx_p < len(sac_by_fr) else ()
            _w13_frame_tape_get_or_create(p1_frame, bucket)[0].append((val, p_sac))
    return val, False


def _w13_ckpt_tape_step(frame: Any, is_recomp: bool, gid: Any, bucket: Any, make_val_fn: Any) -> tuple[Any, bool]:
    """Compat wrapper delegating to `_w13_ckpt_tape_step_stack` when an active checkpoint stack is present."""
    stack = _w13_active_ckpt_stack()
    if stack and any(fr is frame for fr, _, _ in stack):
        return _w13_ckpt_tape_step_stack(stack, bucket, make_val_fn)
    return _w13_ckpt_tape_step_stack([(frame, bool(is_recomp), gid)], bucket, make_val_fn)


def _w13_ckpt_draw_or_replay(
    any_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    gpu_seed_dev: torch.device | None,
    *,
    was_exact: bool = False,
    extra_state: Any = None,
    amax_ring: torch.Tensor | None = None,
    s_idx: int | None = None,
    rmsnorm_weight: torch.Tensor | None = None,
    site_tag: Any = None,
) -> tuple[int, torch.Tensor | None, bool, bool, Any]:
    """Draw `(eff_seed, gpu_seed_buf, is_recomputing, was_exact, extra_state)` on pass 1 (cloning the 4-byte GPU seed
    on the issuing CUDA stream) and replay it in exact site-keyed FIFO order on pass 2 without advancing `_SR_STEP_COUNTER`."""
    stack = _w13_active_ckpt_stack()
    if stack:
        eff_bucket = (
            site_tag
            if site_tag is not None
            else (
                ("quant", int(s_idx))
                if s_idx is not None
                else (("rn", int(rmsnorm_weight.numel())) if rmsnorm_weight is not None else ("quant", -1))
            )
        )

        def _make_quant_rec(recomputing_fallback: bool) -> tuple[int, torch.Tensor | None, bool, Any]:
            eff_s = int(_so_nv4m._next_sr_seed()) if (any_sr and auto_sr and (not recomputing_fallback)) else int(sr_seed)
            gbuf = (
                _w13_up_gpu_sr_seed_buf(gpu_seed_dev)
                if (gpu_seed_dev is not None and gpu_seed_dev.type == "cuda")
                else None
            )
            with torch.inference_mode(False):
                gsnap = (gbuf.clone() if (gbuf is not None and not recomputing_fallback) else gbuf)
            return eff_s, gsnap, bool(was_exact), extra_state

        (rec_seed, rec_gpu_snap, rec_was_ex, rec_extra), did_recomp = _w13_ckpt_tape_step_stack(
            stack, eff_bucket, _make_quant_rec
        )
        return int(rec_seed), rec_gpu_snap, bool(did_recomp), bool(rec_was_ex), rec_extra

    # Fallback when no `_CheckpointFrame` hook is active (normal eager or mocked unit tests).
    if amax_ring is not None and s_idx is not None:
        rkey, replay, ckpt_first = _w13_ckpt_replay_begin(amax_ring, int(s_idx))
        if replay is not None:
            rec_was_ex, rec_seed = replay
            gpu_buf = (
                _w13_up_gpu_sr_seed_buf(gpu_seed_dev)
                if (gpu_seed_dev is not None and gpu_seed_dev.type == "cuda")
                else None
            )
            return int(rec_seed), gpu_buf, True, bool(rec_was_ex), extra_state
        eff_seed = int(_so_nv4m._next_sr_seed()) if (any_sr and auto_sr) else int(sr_seed)
        if ckpt_first and rkey is not None:
            _so_nv4m._RING_CKPT_REPLAY[rkey] = (bool(was_exact), eff_seed)
        gpu_buf = (
            _w13_up_gpu_sr_seed_buf(gpu_seed_dev)
            if (gpu_seed_dev is not None and gpu_seed_dev.type == "cuda")
            else None
        )
        return eff_seed, gpu_buf, False, bool(was_exact), extra_state

    if rmsnorm_weight is not None and any_sr and auto_sr:
        eff_seed = int(_w13_rmsnorm_col_seed(rmsnorm_weight))
        recomp_fb = bool(_so_nv4m._is_checkpoint_recomputing())
        gpu_buf = (
            _w13_up_gpu_sr_seed_buf(gpu_seed_dev)
            if (gpu_seed_dev is not None and gpu_seed_dev.type == "cuda")
            else None
        )
        return eff_seed, gpu_buf, recomp_fb, bool(was_exact), extra_state

    recomp_fb = bool(_so_nv4m._is_checkpoint_recomputing())
    eff_seed = int(_so_nv4m._next_sr_seed()) if (any_sr and auto_sr and (not recomp_fb)) else int(sr_seed)
    gpu_buf = (
        _w13_up_gpu_sr_seed_buf(gpu_seed_dev)
        if (gpu_seed_dev is not None and gpu_seed_dev.type == "cuda")
        else None
    )
    return eff_seed, gpu_buf, recomp_fb, bool(was_exact), extra_state


def _w13_ck_runtime_args_unspecialized(ck: Any, n_runtime: int) -> bool:
    """True iff NONE of the first `n_runtime` (positional, runtime) kernel args were constexpr-specialized (#981-1).

    Triton 3.9 specializes any runtime `int == 1` to `('constexpr', 1)` unless the param is in
    `do_not_specialize`; such a `CompiledKernel` has that arg baked in (and dropped from its ABI), so caching it
    under a key that omits the arg value would silently replay the baked value for every later call.
    """
    src = getattr(ck, "src", None)
    sig = getattr(src, "signature", None)
    if not isinstance(sig, dict) or len(sig) < n_runtime:
        return False
    vals = list(sig.values())
    for i in range(n_runtime):
        if isinstance(vals[i], str) and vals[i] == "constexpr":
            return False
    consts = getattr(src, "constants", None) or {}
    for k in consts:
        if isinstance(k, tuple) and len(k) > 0 and isinstance(k[0], int) and k[0] < n_runtime:
            return False
    return True


# ---- #962-3c: `grad_checkpoint(use_reentrant=False)` recompute must replay the ORIGINAL fwd's exact/delayed choice ----
# Bitmask (per ring storage) of sites that were still UNSEEDED (=> exact 2-pass cold path, which seeds the ring as a
# side effect) during the most recent ORIGINAL (non-recompute) forward that used them. Every original forward rewrites
# the bits of the sites it uses (set if cold, cleared if already seeded), so the mask is self-clearing from step 1 on.
# During checkpoint recompute those sites are forced through `force_exact_amax=True`, which is bit-identical to the
# cold exact path but leaves the (already seeded) ring untouched.
_W13_CKPT_COLD_MASK: dict[Any, tuple[Any, int]] = {}  # ring_key -> (weakref(owning ring tensor), site bitmask)


def _w13_ckpt_mask_get(amax_ring: torch.Tensor, key: Any) -> int:
    entry = _W13_CKPT_COLD_MASK.get(key)
    if entry is None:
        return 0
    owner = amax_ring._base if amax_ring._base is not None else amax_ring
    if entry[0]() is not owner:  # stale entry of a GC'd ring whose storage address got reused
        _W13_CKPT_COLD_MASK.pop(key, None)
        return 0
    return entry[1]


def _w13_ckpt_exact_site_mask(amax_ring: torch.Tensor | None, sites: tuple[int, ...], active: bool) -> int:
    """Return the bitmask of `sites` that must be forced exact in THIS forward call (non-zero only in recompute)."""
    if (
        (not active)
        or amax_ring is None
        or _g_sm103._gluon_is_tracing_or_compiling()
        or _g_sm103._gluon_is_fake_tensor(amax_ring)
    ):
        return 0
    _g_sm103._gluon_reconcile_preseeded_ring_once(amax_ring)
    site_key = tuple(int(s) for s in sites)
    want = 0
    for s in site_key:
        want |= 1 << s
    stack = _w13_active_ckpt_stack()
    if stack:
        def _make_cold_mask(recomputing_fallback: bool) -> int:
            if recomputing_fallback:
                return 0
            c_mask = 0
            for s in site_key:
                if not _so_nv4m._is_ring_site_seeded(amax_ring, s):
                    c_mask |= 1 << s
            return c_mask

        rec_mask, did_recomp = _w13_ckpt_tape_step_stack(stack, ("cold_mask", site_key), _make_cold_mask)
        return (int(rec_mask) & want) if did_recomp else 0

    key = _so_nv4m._ring_key(amax_ring)
    if _so_nv4m._is_checkpoint_recomputing():
        return _w13_ckpt_mask_get(amax_ring, key) & want
    if _w13_is_capturing(amax_ring):
        return 0
    cold = 0
    for s in site_key:
        if not _so_nv4m._is_ring_site_seeded(amax_ring, s):
            cold |= 1 << s
    new_mask = (_w13_ckpt_mask_get(amax_ring, key) & ~want) | cold
    if new_mask:
        owner = amax_ring._base if amax_ring._base is not None else amax_ring
        _W13_CKPT_COLD_MASK[key] = (weakref.ref(owner), new_mask)
    else:
        _W13_CKPT_COLD_MASK.pop(key, None)
    return 0


def _w13_resolve_cuda_compute_dtype(x: torch.Tensor, *, is_weight: bool = False) -> torch.dtype:
    if is_weight:
        return x.dtype
    if x.is_cuda and x.dtype in (torch.float32, torch.bfloat16, torch.float16) and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _w13_resolve_cuda_sum_dtype(
    x: torch.Tensor, residual: torch.Tensor | None, has_residual: bool
) -> torch.dtype:
    """Resolve `x + residual` compute/output dtype (#1694-5e): promote mixed `(bf16/fp16, fp32)` to `float32`
    (even under CUDA autocast) so `x_sum` is never narrowed to `bf16` before returning."""
    if has_residual and residual is not None:
        raw_sum_dt = torch.promote_types(x.dtype, residual.dtype)
        if raw_sum_dt == torch.float64:
            return torch.float64
        if x.dtype != residual.dtype and raw_sum_dt == torch.float32:
            return torch.float32
    if x.is_cuda and x.dtype in (torch.float32, torch.bfloat16, torch.float16) and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    if has_residual and residual is not None and residual.dtype != x.dtype:
        return torch.promote_types(x.dtype, residual.dtype)
    return x.dtype


def _w13_resolve_cuda_out_dtype(x: torch.Tensor, sum_dt: torch.dtype) -> torch.dtype:
    if sum_dt == torch.float64:
        return torch.float64
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return sum_dt


def _w13_cast_cuda_autocast_fp(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return (
        t.to(dtype=dt)
        if (t.is_cuda and t.dtype in (torch.float32, torch.bfloat16, torch.float16) and t.dtype != dt)
        else t
    )


def _w13_use_eager_fastpath(x: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and x.is_cuda
        and (not _g_sm103._gluon_is_tracing_or_compiling())
        and (not isinstance(x, torch._subclasses.FakeTensor))
    )


def _w13_can_use_tma_2d(x: torch.Tensor, R: int, C: int) -> bool:
    return (
        _HAS_GLUON
        and x.is_cuda  # #1053-8: never probe the CUDA runtime (capture state) for CPU tensors
        and is_wave13_mxfp8_sm103_available(x.device)
        and x.dtype in (torch.bfloat16, torch.float32)
        and (not x.is_neg())
        and (not x.is_conj())
        and x.is_contiguous()
        and R >= 128
        and C >= 128
        and (C % 32 == 0)
        and ((x.data_ptr() & 15) == 0)
    )


def _w13_tma_layout_for(dtype: torch.dtype) -> Any:
    if dtype == torch.bfloat16:
        return _W13_LAY128_BF16
    if dtype == torch.float32:
        return _W13_LAY128_FP32
    raise ValueError(f"Unsupported Wave-13 TMA input dtype: {dtype}")


def _w13_call_jit_on_device(jit_fn: Any, grid: tuple[int, ...], runtime_args: tuple[Any, ...], constexpr_kwargs: dict[str, Any], device: torch.device) -> Any:
    if device.type == "cuda" and torch.cuda.is_available():
        with torch.cuda.device(device):
            return jit_fn[grid](*runtime_args, **constexpr_kwargs)
    return jit_fn[grid](*runtime_args, **constexpr_kwargs)


def _w13_fast_tma_launch(
    jit_fn: Any,
    cache_key: Any,
    audit_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_vals: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
    *,
    skip_align_indices: tuple[int, ...] = (),
    skip_eq1_indices: tuple[int, ...] = (),
) -> None:
    """Zero-binder C++ `ck.run` launcher for Gluon TMA kernels with strict safety guards."""
    if _w13_has_triton_hooks():
        _w13_call_jit_on_device(jit_fn, grid, runtime_args, constexpr_kwargs, device)
        return
    can_cache = _W13_ENABLE_FAST_LAUNCH and (not torch.compiler.is_compiling())
    if can_cache:
        for idx, a in enumerate(runtime_args):
            ta = type(a)
            if ta is int:
                if (a == 1 and idx not in skip_eq1_indices) or a < -2147483648 or a > 2147483647:
                    can_cache = False
                    break
            elif isinstance(a, torch.Tensor):
                if idx not in skip_align_indices and a.numel() > 0 and ((a.data_ptr() & 15) != 0):
                    can_cache = False
                    break
    entry = _W13_CK_CACHE.get(cache_key) if can_cache else None
    if entry is not None:
        run_fn, fn_handle, packed_meta, _ck = entry
        g0 = grid[0]
        g1 = grid[1] if len(grid) > 1 else 1
        g2 = grid[2] if len(grid) > 2 else 1
        if device.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(device):
                run_fn(
                    g0, g1, g2,
                    torch.cuda.current_stream(device).cuda_stream,
                    fn_handle, packed_meta,
                    None, None, None,
                    *runtime_args,
                    *constexpr_vals,
                )
        else:
            run_fn(
                g0, g1, g2,
                0,
                fn_handle, packed_meta,
                None, None, None,
                *runtime_args,
                *constexpr_vals,
            )
        return
    ck = _w13_call_jit_on_device(jit_fn, grid, runtime_args, constexpr_kwargs, device)
    if ck is not None and not _w13_is_capturing(device):
        _W13_COMPILED_AUDIT[audit_key] = ck
    if (
        can_cache
        and ck is not None
        and (not _w13_is_capturing(device))
        and hasattr(ck, "run")
        and hasattr(ck, "function")
        and hasattr(ck, "packed_metadata")
        and hasattr(ck, "src")
        and len(ck.src.signature) == len(runtime_args) + len(constexpr_vals)
        and _w13_ck_runtime_args_unspecialized(ck, len(runtime_args))
    ):
        _W13_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata, ck)


def _w13_fast_triton_launch(
    jit_fn: Any,
    cache_key: Any,
    audit_key: Any | None,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
    *,
    skip_align_indices: tuple[int, ...] = (),
    skip_eq1_indices: tuple[int, ...] = (),
) -> None:
    """Zero-binder C++ `ck.run` launcher for Triton 3.9 non-TMA kernels."""
    if _w13_has_triton_hooks():
        _w13_call_jit_on_device(jit_fn, grid, runtime_args, constexpr_kwargs, device)
        return
    can_cache = _W13_ENABLE_FAST_LAUNCH and (not torch.compiler.is_compiling())
    if can_cache:
        for idx, a in enumerate(runtime_args):
            ta = type(a)
            if ta is int:
                if (a == 1 and idx not in skip_eq1_indices) or a < -2147483648 or a > 2147483647:
                    can_cache = False
                    break
            elif isinstance(a, torch.Tensor):
                if idx not in skip_align_indices and a.numel() > 0 and ((a.data_ptr() & 15) != 0):
                    can_cache = False
                    break
    entry = _W13_CK_CACHE.get(cache_key) if can_cache else None
    if entry is not None:
        run_fn, fn_handle, packed_meta, _ck = entry
        g0 = grid[0]
        g1 = grid[1] if len(grid) > 1 else 1
        g2 = grid[2] if len(grid) > 2 else 1
        if device.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(device):
                run_fn(
                    g0, g1, g2,
                    torch.cuda.current_stream(device).cuda_stream,
                    fn_handle, packed_meta,
                    None, None, None,
                    *runtime_args,
                )
        else:
            run_fn(
                g0, g1, g2,
                0,
                fn_handle, packed_meta,
                None, None, None,
                *runtime_args,
            )
        return
    ck = _w13_call_jit_on_device(jit_fn, grid, runtime_args, constexpr_kwargs, device)
    if audit_key is not None and ck is not None and not _w13_is_capturing(device):
        _W13_COMPILED_AUDIT[audit_key] = ck
    if (
        can_cache
        and ck is not None
        and (not _w13_is_capturing(device))
        and hasattr(ck, "run")
        and hasattr(ck, "function")
        and hasattr(ck, "packed_metadata")
        and _w13_ck_runtime_args_unspecialized(ck, len(runtime_args))
    ):
        _W13_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata, ck)


def get_wave13_compiled_kernels() -> dict[Any, Any]:
    """Return cached Wave-13 `CompiledKernel` objects for `sm_103` `0`-spill & `<= 99 KiB` SMEM auditing."""
    return dict(_W13_COMPILED_AUDIT)


def clear_wave13_caches() -> None:
    """Clear all internal Wave-13 launcher, audit, and sentinel caches."""
    _W13_CK_CACHE.clear()
    _W13_COMPILED_AUDIT.clear()
    _W13_EMPTY_SENTINELS.clear()
    _W13_CKPT_COLD_MASK.clear()
    _W13_CKPT_FRAME_TAPES.clear()
    _W13_ARG_PROBE_CACHE.clear()
    _w13_prune_dead_ring_handles()


# =============================================================================
# 1. Blackwell `sm_103` Gluon TMA MXFP8 Kernels (Pillars 1, 2, 3 — 0 Spills!)
# =============================================================================

if _HAS_GLUON:

    @gluon.jit
    def _w13_e8m0_from_amax(amax, FP8_MAX: ttgl.constexpr):
        """Round-up E8M0 scale exponent; NaN amax -> `255` (native E8M0 NaN encoding, #981-7), finite/inf clamp to 254."""
        ratio = amax / FP8_MAX
        bits = ratio.to(ttgl.int32, bitcast=True)
        exp = (bits >> 23) & 0xFF
        frac = (bits & 0x7FFFFF) != 0
        s = ttgl.minimum(exp + ttgl.where(frac, 1, 0), 254)
        return ttgl.where(amax != amax, 255, s).to(ttgl.uint8)

    @gluon.jit
    def _w13_e8m0_to_f32(s_u8):
        """Normal (never-subnormal) quantization divisor for E8M0 byte `s_u8`: `2^(max(s,1)-127)`.

        Native E8M0 decodes `0 -> 2^-127`; `_w13_mxfp8_quant_32x128_slice` applies the extra `x2` for `s == 0`
        after dividing, so no subnormal divisor is ever fed to the (possibly FTZ) `fp32` divide (#981-7).
        """
        return (ttgl.maximum(s_u8.to(ttgl.int32), 1) << 23).to(ttgl.float32, bitcast=True)

    @gluon.jit
    def _w13_mxfp8_quant_32x128_slice(x_f32, FP8_MAX: ttgl.constexpr):
        """Thread-local `[32, 128]` FP32 (`[1,32]x[32,1]x[1,4]`) -> `[32, 128]` FP8 + `[32, 4]` E8M0 (`0` shuffles!)."""
        x3 = ttgl.reshape(x_f32, [32, 4, 32])
        amax = ttgl.max(ttgl.abs(x3), axis=2)  # [32, 4]
        s_u8 = _w13_e8m0_from_amax(amax, FP8_MAX)
        s_f32 = _w13_e8m0_to_f32(s_u8)
        xs = x3 / s_f32[:, :, None]
        # Native E8M0 byte 0 decodes to 2^-127 (the GEMM dequantizes with it): quantize against the same scale.
        xs = ttgl.where((s_u8 == 0)[:, :, None], xs * 2.0, xs)
        q = ttgl.reshape(ttgl.clamp(xs, -FP8_MAX, FP8_MAX).to(ttgl.float8e4nv), [32, 128])
        return q, s_u8

    # NOTE (upstream `bb0530a` [ASTRA-P1-9], mirrored by gen9): FP32 inputs (ZeRO-1 owner master weights) are rounded
    # to BF16 in-register before E8M0/E4M3 quantization so owner & BF16-all-gather peers emit identical MXFP8
    # (`.to(bfloat16)` is a no-op for BF16 inputs).
    @gluon.jit
    def _w13_mxfp8_quant_tma_kernel(
        x_desc,             # [R, C] bf16 (32 KiB) or fp32 (64 KiB), block [128, 128]
        q_row_desc,         # [R_pad, C] float8e4nv, block [128, 128] (16 KiB) -> 48/80 KiB total!
        q_col_desc,         # [C, R_pad] float8e4nv, block [128, 128]
        s_row_u8_ptr,       # flat uint8 [num_r * num_c * 512]
        s_col_u8_ptr,       # flat uint8 [num_c * num_r * 512]
        num_r,
        num_c,
        FP8_MAX: ttgl.constexpr,
        NEED_ROW: ttgl.constexpr,
        NEED_COL: ttgl.constexpr,
        RELU2_FWD: ttgl.constexpr,
    ):
        """`48 KiB` (BF16 `4xSM`) / `80 KiB` (FP32 `2xSM`) Persistent Dual-Axis TMA MXFP8 (`0` spills, `~64` regs)."""
        x_smem = ttgl.allocate_shared_memory(x_desc.dtype, [128, 128], x_desc.layout)
        q_smem = ttgl.allocate_shared_memory(ttgl.float8e4nv, [128, 128], q_row_desc.layout)
        bar_tma = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_tma, count=1)
        ttgl.barrier()

        lay_s: ttgl.constexpr = ttgl.BlockedLayout([1, 32], [32, 1], [1, 4], [1, 0])
        s_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [32, 1], [1, 4], [1, 0])
        r32_lay: ttgl.constexpr = ttgl.SliceLayout(1, s_lay)
        c4_lay: ttgl.constexpr = ttgl.SliceLayout(0, s_lay)
        r32 = ttgl.arange(0, 32, layout=r32_lay).to(ttgl.int64)
        c4 = ttgl.arange(0, 4, layout=c4_lay).to(ttgl.int64)
        swiz_r32 = r32[:, None] * 16 + c4[None, :]

        nr64 = ttgl.full((), num_r, ttgl.int64)
        nc64 = ttgl.full((), num_c, ttgl.int64)
        total_tiles = num_r * num_c
        tile_id = ttgl.program_id(0)
        tma_phase = 0

        while tile_id < total_tiles:
            tile_r = tile_id // num_c
            tile_c = tile_id % num_c
            tr64 = tile_r.to(ttgl.int64)
            tc64 = tile_c.to(ttgl.int64)

            mbarrier.expect(bar_tma, x_desc.block_type.nbytes)
            tma.async_load(x_desc, [tile_r * 128, tile_c * 128], bar_tma, x_smem)
            mbarrier.wait(bar_tma, tma_phase)
            tma_phase ^= 1

            if NEED_ROW:
                tma.store_wait(0)
                ttgl.barrier()
                r_base = (tr64 * nc64 + tc64) * 512
                for s in ttgl.static_range(4):
                    xr = x_smem.slice(s * 32, 32, dim=0).load(lay_s)
                    if not RELU2_FWD:  # ReLU^2 inputs are activations: keep exact FP32 (matches `fused_relu2_mxfp8`)
                        xr = xr.to(ttgl.bfloat16)
                    xv = xr.to(ttgl.float32)
                    if RELU2_FWD:
                        hp = ttgl.maximum(xv, 0.0)
                        xv = hp * hp
                    q, su8 = _w13_mxfp8_quant_32x128_slice(xv, FP8_MAX)
                    q_smem.slice(s * 32, 32, dim=0).store(q)
                    ttgl.store(s_row_u8_ptr + r_base + swiz_r32 + s * 4, ttgl.convert_layout(su8, s_lay))
                fence_async_shared()
                ttgl.barrier()
                tma.async_store(q_row_desc, [tile_r * 128, tile_c * 128], q_smem)

            if NEED_COL:
                tma.store_wait(0)
                ttgl.barrier()
                c_base = (tc64 * nr64 + tr64) * 512
                xt_smem = x_smem.permute((1, 0))
                for s in ttgl.static_range(4):
                    xr = xt_smem.slice(s * 32, 32, dim=0).load(lay_s)
                    if not RELU2_FWD:  # ReLU^2 inputs are activations: keep exact FP32 (matches `fused_relu2_mxfp8`)
                        xr = xr.to(ttgl.bfloat16)
                    xv = xr.to(ttgl.float32)
                    if RELU2_FWD:
                        hp = ttgl.maximum(xv, 0.0)
                        xv = hp * hp
                    q, su8 = _w13_mxfp8_quant_32x128_slice(xv, FP8_MAX)
                    q_smem.slice(s * 32, 32, dim=0).store(q)
                    ttgl.store(s_col_u8_ptr + c_base + swiz_r32 + s * 4, ttgl.convert_layout(su8, s_lay))
                fence_async_shared()
                ttgl.barrier()
                tma.async_store(q_col_desc, [tile_c * 128, tile_r * 128], q_smem)

            ttgl.barrier()
            tile_id += ttgl.num_programs(0)

        tma.store_wait(0)
        ttgl.barrier()
        mbarrier.invalidate(bar_tma)



    @gluon.jit
    def _w13_mxfp8_quant_packed2_tma_kernel(
        x0_desc,            # [R0, C0] bf16/fp32, block [128, 128]
        x1_desc,            # [R0, C0] bf16/fp32, block [128, 128]
        q_row_desc,         # [R_tot_pad, C_tot] float8e4nv, block [128, 128]
        q_col_desc,         # [C_tot, R_tot_pad] float8e4nv, block [128, 128]
        s_row_u8_ptr,
        s_col_u8_ptr,
        num_r,
        num_c,
        half_tiles,         # num_r // 2 when PACK_AXIS == 0, else num_c // 2
        FP8_MAX: ttgl.constexpr,
        PACK_AXIS: ttgl.constexpr,
        NEED_ROW: ttgl.constexpr,
        NEED_COL: ttgl.constexpr,
    ):
        """Zero-concatenation Persistent TMA Packed-2 `[x0; x1]` (axis 0 or 1) Dual-Axis MXFP8 (`0` spills!)."""
        x_smem = ttgl.allocate_shared_memory(x0_desc.dtype, [128, 128], x0_desc.layout)
        q_smem = ttgl.allocate_shared_memory(ttgl.float8e4nv, [128, 128], q_row_desc.layout)
        bar_tma = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_tma, count=1)
        ttgl.barrier()

        lay_s: ttgl.constexpr = ttgl.BlockedLayout([1, 32], [32, 1], [1, 4], [1, 0])
        s_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [32, 1], [1, 4], [1, 0])
        r32_lay: ttgl.constexpr = ttgl.SliceLayout(1, s_lay)
        c4_lay: ttgl.constexpr = ttgl.SliceLayout(0, s_lay)
        r32 = ttgl.arange(0, 32, layout=r32_lay).to(ttgl.int64)
        c4 = ttgl.arange(0, 4, layout=c4_lay).to(ttgl.int64)
        swiz_r32 = r32[:, None] * 16 + c4[None, :]

        nr64 = ttgl.full((), num_r, ttgl.int64)
        nc64 = ttgl.full((), num_c, ttgl.int64)
        total_tiles = num_r * num_c
        tile_id = ttgl.program_id(0)
        tma_phase = 0

        while tile_id < total_tiles:
            tile_r = tile_id // num_c
            tile_c = tile_id % num_c
            tr64 = tile_r.to(ttgl.int64)
            tc64 = tile_c.to(ttgl.int64)

            mbarrier.expect(bar_tma, x0_desc.block_type.nbytes)
            if PACK_AXIS == 0:
                if tile_r < half_tiles:
                    tma.async_load(x0_desc, [tile_r * 128, tile_c * 128], bar_tma, x_smem)
                else:
                    tma.async_load(x1_desc, [(tile_r - half_tiles) * 128, tile_c * 128], bar_tma, x_smem)
            else:
                if tile_c < half_tiles:
                    tma.async_load(x0_desc, [tile_r * 128, tile_c * 128], bar_tma, x_smem)
                else:
                    tma.async_load(x1_desc, [tile_r * 128, (tile_c - half_tiles) * 128], bar_tma, x_smem)
            mbarrier.wait(bar_tma, tma_phase)
            tma_phase ^= 1

            if NEED_ROW:
                tma.store_wait(0)
                ttgl.barrier()
                r_base = (tr64 * nc64 + tc64) * 512
                for s in ttgl.static_range(4):
                    xv = x_smem.slice(s * 32, 32, dim=0).load(lay_s).to(ttgl.bfloat16).to(ttgl.float32)
                    q, su8 = _w13_mxfp8_quant_32x128_slice(xv, FP8_MAX)
                    q_smem.slice(s * 32, 32, dim=0).store(q)
                    ttgl.store(s_row_u8_ptr + r_base + swiz_r32 + s * 4, ttgl.convert_layout(su8, s_lay))
                fence_async_shared()
                ttgl.barrier()
                tma.async_store(q_row_desc, [tile_r * 128, tile_c * 128], q_smem)

            if NEED_COL:
                tma.store_wait(0)
                ttgl.barrier()
                c_base = (tc64 * nr64 + tr64) * 512
                xt_smem = x_smem.permute((1, 0))
                for s in ttgl.static_range(4):
                    xv = xt_smem.slice(s * 32, 32, dim=0).load(lay_s).to(ttgl.bfloat16).to(ttgl.float32)
                    q, su8 = _w13_mxfp8_quant_32x128_slice(xv, FP8_MAX)
                    q_smem.slice(s * 32, 32, dim=0).store(q)
                    ttgl.store(s_col_u8_ptr + c_base + swiz_r32 + s * 4, ttgl.convert_layout(su8, s_lay))
                fence_async_shared()
                ttgl.barrier()
                tma.async_store(q_col_desc, [tile_c * 128, tile_r * 128], q_smem)

            ttgl.barrier()
            tile_id += ttgl.num_programs(0)

        tma.store_wait(0)
        ttgl.barrier()
        mbarrier.invalidate(bar_tma)



    @gluon.jit
    def _w13_mxfp8_relu2_bwd_tma_80k_kernel(
        h_desc,             # [R, C] bf16, block [128, 128] (32 KiB)
        da_desc,            # [R, C] bf16, block [128, 128] (32 KiB)
        q_row_desc,         # [R_pad, C] float8e4nv, block [128, 128] (16 KiB) -> 80 KiB total!
        q_col_desc,         # [C, R_pad] float8e4nv, block [128, 128]
        s_row_u8_ptr,
        s_col_u8_ptr,
        num_r,
        num_c,
        FP8_MAX: ttgl.constexpr,
        DUAL_AXIS: ttgl.constexpr,
    ):
        """`80 KiB` (`2xSM`) Single-Load Dual-TMA MXFP8 `d(ReLU^2)` (`0` spills, `65` regs, `1.30x`!)."""
        h_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [128, 128], h_desc.layout)
        da_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [128, 128], da_desc.layout)
        q_smem = ttgl.allocate_shared_memory(ttgl.float8e4nv, [128, 128], q_row_desc.layout)
        bar_tma = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_tma, count=1)
        ttgl.barrier()

        lay_s: ttgl.constexpr = ttgl.BlockedLayout([1, 32], [32, 1], [1, 4], [1, 0])
        s_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [32, 1], [1, 4], [1, 0])
        r32_lay: ttgl.constexpr = ttgl.SliceLayout(1, s_lay)
        c4_lay: ttgl.constexpr = ttgl.SliceLayout(0, s_lay)
        r32 = ttgl.arange(0, 32, layout=r32_lay).to(ttgl.int64)
        c4 = ttgl.arange(0, 4, layout=c4_lay).to(ttgl.int64)
        swiz_r32 = r32[:, None] * 16 + c4[None, :]

        nr64 = ttgl.full((), num_r, ttgl.int64)
        nc64 = ttgl.full((), num_c, ttgl.int64)
        total_tiles = num_r * num_c
        tile_id = ttgl.program_id(0)
        tma_phase = 0

        while tile_id < total_tiles:
            tile_r = tile_id // num_c
            tile_c = tile_id % num_c
            tr64 = tile_r.to(ttgl.int64)
            tc64 = tile_c.to(ttgl.int64)

            mbarrier.expect(bar_tma, h_desc.block_type.nbytes + da_desc.block_type.nbytes)
            tma.async_load(h_desc, [tile_r * 128, tile_c * 128], bar_tma, h_smem)
            tma.async_load(da_desc, [tile_r * 128, tile_c * 128], bar_tma, da_smem)
            mbarrier.wait(bar_tma, tma_phase)
            tma_phase ^= 1

            tma.store_wait(0)
            ttgl.barrier()
            r_base = (tr64 * nc64 + tc64) * 512
            for s in ttgl.static_range(4):
                hv = h_smem.slice(s * 32, 32, dim=0).load(lay_s).to(ttgl.float32)
                dv = da_smem.slice(s * 32, 32, dim=0).load(lay_s).to(ttgl.float32)
                dh = ttgl.where(hv > 0.0, dv * (2.0 * hv), 0.0)
                q, su8 = _w13_mxfp8_quant_32x128_slice(dh, FP8_MAX)
                q_smem.slice(s * 32, 32, dim=0).store(q)
                ttgl.store(s_row_u8_ptr + r_base + swiz_r32 + s * 4, ttgl.convert_layout(su8, s_lay))
            fence_async_shared()
            ttgl.barrier()
            tma.async_store(q_row_desc, [tile_r * 128, tile_c * 128], q_smem)

            if DUAL_AXIS:
                tma.store_wait(0)
                ttgl.barrier()
                c_base = (tc64 * nr64 + tr64) * 512
                ht_smem = h_smem.permute((1, 0))
                dat_smem = da_smem.permute((1, 0))
                for s in ttgl.static_range(4):
                    hv = ht_smem.slice(s * 32, 32, dim=0).load(lay_s).to(ttgl.float32)
                    dv = dat_smem.slice(s * 32, 32, dim=0).load(lay_s).to(ttgl.float32)
                    dh = ttgl.where(hv > 0.0, dv * (2.0 * hv), 0.0)
                    q, su8 = _w13_mxfp8_quant_32x128_slice(dh, FP8_MAX)
                    q_smem.slice(s * 32, 32, dim=0).store(q)
                    ttgl.store(s_col_u8_ptr + c_base + swiz_r32 + s * 4, ttgl.convert_layout(su8, s_lay))
                fence_async_shared()
                ttgl.barrier()
                tma.async_store(q_col_desc, [tile_c * 128, tile_r * 128], q_smem)

            ttgl.barrier()
            tile_id += ttgl.num_programs(0)

        tma.store_wait(0)
        ttgl.barrier()
        mbarrier.invalidate(bar_tma)



    @gluon.jit
    def _w13_rmsnorm_apply_mxfp8_tma_48k_kernel(
        x_desc,             # [R, D] bf16, block [128, 128] (32 KiB)
        q_row_desc,         # [R_pad, D] float8e4nv, block [128, 128] (16 KiB) -> 48 KiB total!
        q_col_desc,         # [D, R_pad] float8e4nv, block [128, 128]
        rstd_ptr,           # [R] fp32
        w_ptr,              # [D] fp32/bf16
        s_row_u8_ptr,
        s_col_u8_ptr,
        R,
        num_r,
        num_c,
        FP8_MAX: ttgl.constexpr,
        DUAL_AXIS: ttgl.constexpr,
    ):
        """`48 KiB` (`4xSM`) Persistent Gluon TMA RMSNorm-Apply -> Dual-Axis MXFP8 (`0` spills, `100` regs)."""
        x_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [128, 128], x_desc.layout)
        q_smem = ttgl.allocate_shared_memory(ttgl.float8e4nv, [128, 128], q_row_desc.layout)
        bar_tma = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_tma, count=1)
        ttgl.barrier()

        lay_s: ttgl.constexpr = ttgl.BlockedLayout([1, 32], [32, 1], [1, 4], [1, 0])
        r_slice_lay: ttgl.constexpr = ttgl.SliceLayout(1, lay_s)
        c_slice_lay: ttgl.constexpr = ttgl.SliceLayout(0, lay_s)
        s_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [32, 1], [1, 4], [1, 0])
        r32_lay: ttgl.constexpr = ttgl.SliceLayout(1, s_lay)
        c4_lay: ttgl.constexpr = ttgl.SliceLayout(0, s_lay)

        r32_q = ttgl.arange(0, 32, layout=r_slice_lay).to(ttgl.int64)
        c128_q = ttgl.arange(0, 128, layout=c_slice_lay).to(ttgl.int64)
        r32_s = ttgl.arange(0, 32, layout=r32_lay).to(ttgl.int64)
        c4_s = ttgl.arange(0, 4, layout=c4_lay).to(ttgl.int64)
        swiz_r32 = r32_s[:, None] * 16 + c4_s[None, :]

        R64 = ttgl.full((), R, ttgl.int64)
        nr64 = ttgl.full((), num_r, ttgl.int64)
        nc64 = ttgl.full((), num_c, ttgl.int64)
        total_tiles = num_r * num_c
        tile_id = ttgl.program_id(0)
        tma_phase = 0

        while tile_id < total_tiles:
            tile_r = tile_id // num_c
            tile_c = tile_id % num_c
            tr64 = tile_r.to(ttgl.int64)
            tc64 = tile_c.to(ttgl.int64)

            mbarrier.expect(bar_tma, x_desc.block_type.nbytes)
            tma.async_load(x_desc, [tile_r * 128, tile_c * 128], bar_tma, x_smem)
            mbarrier.wait(bar_tma, tma_phase)
            tma_phase ^= 1

            wv_row = ttgl.load(w_ptr + tc64 * 128 + c128_q).to(ttgl.float32)

            tma.store_wait(0)
            ttgl.barrier()
            r_base = (tr64 * nc64 + tc64) * 512
            for s in ttgl.static_range(4):
                r_idx = tr64 * 128 + s * 32 + r32_q
                rs = ttgl.load(rstd_ptr + r_idx, mask=r_idx < R64, other=0.0).to(ttgl.float32)
                xv = x_smem.slice(s * 32, 32, dim=0).load(lay_s).to(ttgl.float32)
                yv = xv * rs[:, None] * wv_row[None, :]
                q, su8 = _w13_mxfp8_quant_32x128_slice(yv, FP8_MAX)
                q_smem.slice(s * 32, 32, dim=0).store(q)
                ttgl.store(s_row_u8_ptr + r_base + swiz_r32 + s * 4, ttgl.convert_layout(su8, s_lay))
            fence_async_shared()
            ttgl.barrier()
            tma.async_store(q_row_desc, [tile_r * 128, tile_c * 128], q_smem)

            if DUAL_AXIS:
                r128_idx = tr64 * 128 + c128_q
                rs_col = ttgl.load(rstd_ptr + r128_idx, mask=r128_idx < R64, other=0.0).to(ttgl.float32)
                tma.store_wait(0)
                ttgl.barrier()
                c_base = (tc64 * nr64 + tr64) * 512
                xt_smem = x_smem.permute((1, 0))
                for s in ttgl.static_range(4):
                    c_idx = tc64 * 128 + s * 32 + r32_q
                    ws = ttgl.load(w_ptr + c_idx).to(ttgl.float32)
                    xv = xt_smem.slice(s * 32, 32, dim=0).load(lay_s).to(ttgl.float32)
                    yv = (xv * rs_col[None, :]) * ws[:, None]
                    q, su8 = _w13_mxfp8_quant_32x128_slice(yv, FP8_MAX)
                    q_smem.slice(s * 32, 32, dim=0).store(q)
                    ttgl.store(s_col_u8_ptr + c_base + swiz_r32 + s * 4, ttgl.convert_layout(su8, s_lay))
                fence_async_shared()
                ttgl.barrier()
                tma.async_store(q_col_desc, [tile_c * 128, tile_r * 128], q_smem)

            ttgl.barrier()
            tile_id += ttgl.num_programs(0)

        tma.store_wait(0)
        ttgl.barrier()
        mbarrier.invalidate(bar_tma)

    # ---- Pillar 6: `64B` Hardware TMA-Store NVFP4 Quantizers (eliminates 32-row-strided L2 RMW!) ----

    # #981-1: never constexpr-specialize runtime ints that may legitimately equal 1 (SR seed / site index).
    @gluon.jit(do_not_specialize=("sr_seed_u32",))
    def _w13_nvfp4_tmastore_48k_kernel(
        x_desc,                 # [R, C] bf16, block [128, 128] (32 KiB)
        q_row_desc,             # [R_pad, C // 4] uint16, block [128, 32] (8 KiB)
        q_col_desc,             # [C, R_pad // 4] uint16, block [128, 32]
        q64_desc,               # [64, 64] bf16 (8 KiB) -> 48 KiB total (`4 CTAs/SM`!)
        amax_i32_ptr,
        next_amax_i32_ptr,
        s_glob_out_ptr,
        s_row_u32_ptr,
        s_col_u32_ptr,
        R_pad,
        C,
        num_r,
        num_c,
        nc_atoms,
        nr_atoms,
        sr_seed_u32,
        scale_mult,
        sr_seed_ptr,            # [1] int32 GPU SR seed (upstream b6a1e0c `_get_gpu_sr_seed_buf`; read iff USE_GPU_SEED)
        USE_SR: ttgl.constexpr,
        NEED_ROW: ttgl.constexpr,
        NEED_COL: ttgl.constexpr,
        TRACK_NEXT_AMAX: ttgl.constexpr,
        USE_GPU_SEED: ttgl.constexpr = False,
    ):
        """`48 KiB` (`4xSM`) `64B` TMA-Store Dual-Axis `Q64` NVFP4 (`112` regs, `0` spills, `1.72x - 1.85x`!)."""
        a_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [128, 128], x_desc.layout)
        q_out_smem = ttgl.allocate_shared_memory(ttgl.uint16, [128, 32], q_row_desc.layout)
        q64_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [64, 64], q64_desc.layout)

        tmem_lay: ttgl.constexpr = ttgl.nvidia.blackwell.TensorMemoryLayout([128, 64], col_stride=1)
        rht0_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay)
        rht1_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay)

        bar_tma = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_m0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_m1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_tma, count=1)
        mbarrier.init(bar_m0, count=1)
        mbarrier.init(bar_m1, count=1)
        ttgl.barrier()

        mbarrier.expect(bar_tma, q64_desc.block_type.nbytes)
        tma.async_load(q64_desc, [0, 0], bar_tma, q64_smem)
        mbarrier.wait(bar_tma, 0)
        ttgl.barrier()

        amax_val = ttgl.load(amax_i32_ptr).to(ttgl.float32, bitcast=True)
        s_glob = ttgl.where(amax_val > 0.0, ttgl.maximum(amax_val * scale_mult, 1e-12), 1.0 / 6.0)
        if ttgl.program_id(0) == 0:
            ttgl.store(s_glob_out_ptr, s_glob)
        inv_6_sglob = 1.0 / (6.0 * s_glob)

        lay64: ttgl.constexpr = ttgl.BlockedLayout([1, 64], [32, 1], [4, 1], [1, 0])
        r1d_lay: ttgl.constexpr = ttgl.SliceLayout(1, lay64)
        lay16: ttgl.constexpr = ttgl.BlockedLayout([1, 16], [32, 1], [4, 1], [1, 0])
        r16_lay: ttgl.constexpr = ttgl.SliceLayout(1, lay16)
        c16_lay: ttgl.constexpr = ttgl.SliceLayout(0, lay16)
        bm_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])

        r_loc = ttgl.arange(0, 128, layout=r1d_lay).to(ttgl.int64)
        r_loc16 = ttgl.arange(0, 128, layout=r16_lay).to(ttgl.int64)
        c_loc16 = ttgl.arange(0, 16, layout=c16_lay).to(ttgl.int64)
        swiz_u32 = (r_loc % 32) * 4 + (r_loc // 32)

        Rp64 = ttgl.full((), R_pad, ttgl.int64)
        C64 = ttgl.full((), C, ttgl.int64)
        nc64 = ttgl.full((), nc_atoms, ttgl.int64)
        nr64 = ttgl.full((), nr_atoms, ttgl.int64)
        c_u16_stride = C64 // 4
        r_u16_stride = Rp64 // 4
        sr_eff_u32 = sr_seed_u32.to(ttgl.uint32)
        if USE_GPU_SEED:  # b6a1e0c CUDA-graph-safe SR: eff seed = host seed ^ load(sr_seed_ptr)
            sr_eff_u32 = sr_eff_u32 ^ ttgl.load(sr_seed_ptr).to(ttgl.uint32)
        sr_col_seed = sr_eff_u32 ^ ttgl.full((), 0x5A5A5A5A, ttgl.uint32)

        cta_bm_max = ttgl.zeros([128, 4], dtype=ttgl.float32, layout=bm_lay)
        tma_phase = 1
        m0_phase = 0
        m1_phase = 0
        total_tiles = num_r * num_c
        tile_id = ttgl.program_id(0)

        while tile_id < total_tiles:
            tile_r = tile_id // num_c
            tile_c = tile_id % num_c
            tr64 = tile_r.to(ttgl.int64)
            tc64 = tile_c.to(ttgl.int64)

            mbarrier.expect(bar_tma, x_desc.block_type.nbytes)
            tma.async_load(x_desc, [tile_r * 128, tile_c * 128], bar_tma, a_smem)
            mbarrier.wait(bar_tma, tma_phase)
            tma_phase ^= 1

            if NEED_ROW:
                tcgen05_mma(a_smem.slice(0, 64, dim=1), q64_smem, rht0_tmem, use_acc=False, mbarriers=[bar_m0])
                tcgen05_mma(a_smem.slice(64, 64, dim=1), q64_smem, rht1_tmem, use_acc=False, mbarriers=[bar_m1])
                r128_16 = tr64 * 128 + r_loc16

                mbarrier.wait(bar_m0, m0_phase)
                m0_phase ^= 1
                vr0 = ttgl.convert_layout(rht0_tmem.load(), lay64)
                if NEED_COL:
                    ttgl.barrier()
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(0, 64, dim=1), q64_smem, rht0_tmem, use_acc=False, mbarriers=[bar_m0]
                    )
                ca0 = tc64 * 2
                c16_0 = ca0 * 16 + c_loc16
                offs_r0 = (r128_16[:, None] * c_u16_stride + c16_0[None, :]).to(ttgl.uint32)
                qr0, sr0, bm0 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(
                    vr0, s_glob, inv_6_sglob, sr_eff_u32, offs_r0, r1d_lay, USE_SR
                )
                if TRACK_NEXT_AMAX:
                    cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bm0, bm_lay))
                tma.store_wait(0)
                ttgl.barrier()
                q_out_smem.slice(0, 16, dim=1).store(ttgl.convert_layout(qr0, lay16))
                ttgl.store(s_row_u32_ptr + (tr64 * nc64 + ca0) * 128 + swiz_u32, sr0)

                mbarrier.wait(bar_m1, m1_phase)
                m1_phase ^= 1
                vr1 = ttgl.convert_layout(rht1_tmem.load(), lay64)
                if NEED_COL:
                    ttgl.barrier()
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(64, 64, dim=1), q64_smem, rht1_tmem, use_acc=False, mbarriers=[bar_m1]
                    )
                ca1 = ca0 + 1
                if ca1 < nc64:
                    c16_1 = ca1 * 16 + c_loc16
                    offs_r1 = (r128_16[:, None] * c_u16_stride + c16_1[None, :]).to(ttgl.uint32)
                    qr1, sr1, bm1 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(
                        vr1, s_glob, inv_6_sglob, sr_eff_u32, offs_r1, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bm1, bm_lay))
                    q_out_smem.slice(16, 16, dim=1).store(ttgl.convert_layout(qr1, lay16))
                    ttgl.store(s_row_u32_ptr + (tr64 * nc64 + ca1) * 128 + swiz_u32, sr1)
                fence_async_shared()
                ttgl.barrier()
                tma.async_store(q_row_desc, [tile_r * 128, tile_c * 32], q_out_smem)

            if NEED_COL:
                if not NEED_ROW:
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(0, 64, dim=1), q64_smem, rht0_tmem, use_acc=False, mbarriers=[bar_m0]
                    )
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(64, 64, dim=1), q64_smem, rht1_tmem, use_acc=False, mbarriers=[bar_m1]
                    )
                c128_16 = tc64 * 128 + r_loc16
                ra0 = tr64 * 2
                ra1 = ra0 + 1

                mbarrier.wait(bar_m0, m0_phase)
                m0_phase ^= 1
                vc0 = ttgl.convert_layout(rht0_tmem.load(), lay64)
                tma.store_wait(0)
                ttgl.barrier()
                if ra0 < nr64:
                    r16_0 = ra0 * 16 + c_loc16
                    offs_c0 = (c128_16[:, None] * r_u16_stride + r16_0[None, :]).to(ttgl.uint32)
                    qc0, sc0, bmc0 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(
                        vc0, s_glob, inv_6_sglob, sr_col_seed, offs_c0, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bmc0, bm_lay))
                    q_out_smem.slice(0, 16, dim=1).store(ttgl.convert_layout(qc0, lay16))
                    ttgl.store(s_col_u32_ptr + (tc64 * nr64 + ra0) * 128 + swiz_u32, sc0)

                mbarrier.wait(bar_m1, m1_phase)
                m1_phase ^= 1
                vc1 = ttgl.convert_layout(rht1_tmem.load(), lay64)
                if ra1 < nr64:
                    r16_1 = ra1 * 16 + c_loc16
                    offs_c1 = (c128_16[:, None] * r_u16_stride + r16_1[None, :]).to(ttgl.uint32)
                    qc1, sc1, bmc1 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(
                        vc1, s_glob, inv_6_sglob, sr_col_seed, offs_c1, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bmc1, bm_lay))
                    q_out_smem.slice(16, 16, dim=1).store(ttgl.convert_layout(qc1, lay16))
                    ttgl.store(s_col_u32_ptr + (tc64 * nr64 + ra1) * 128 + swiz_u32, sc1)
                fence_async_shared()
                ttgl.barrier()
                tma.async_store(q_col_desc, [tile_c * 128, tile_r * 32], q_out_smem)

            ttgl.barrier()
            tile_id += ttgl.num_programs(0)

        tma.store_wait(0)
        ttgl.barrier()
        mbarrier.invalidate(bar_tma)
        mbarrier.invalidate(bar_m0)
        mbarrier.invalidate(bar_m1)

        if TRACK_NEXT_AMAX:
            tmax = ttgl.max(ttgl.max(cta_bm_max, axis=1), axis=0)
            safe = ttgl.where((tmax == tmax) & (tmax < 3.4e38), tmax, 0.0)
            ttgl.atomic_max(next_amax_i32_ptr, safe.to(ttgl.int32, bitcast=True))

    @gluon.jit
    def _w13_nvfp4_relu2_fwd_tmastore_kernel(
        h_desc,                 # [R, C] bf16, block [128, 128] (32 KiB)
        hpos_desc,              # [R, C] fp8, block [128, 128] (16 KiB if SAVE_HPOS else dummy)
        q_row_desc,             # [R_pad, C // 4] u16, block [128, 32] (8 KiB)
        q_col_desc,             # [C, R_pad // 4] u16, block [128, 32]
        q64_desc,               # [64, 64] bf16 (8 KiB) -> 64 KiB (`3xSM`) or 48 KiB (`4xSM`)!
        amax_a_i32_ptr,
        next_amax_a_i32_ptr,
        s_a_out_ptr,
        s_hpos_out_ptr,
        hmax_ptr,               # 0-dim CURRENT `h_pre.amax()` (h_pre dtype; read only when SAVE_HPOS)
        s_row_u32_ptr,
        s_col_u32_ptr,
        num_r,
        num_c,
        nc_atoms,
        nr_atoms,
        scale_mult_a,
        scale_mult_hpos,
        NEED_ROW: ttgl.constexpr,
        NEED_COL: ttgl.constexpr,
        SAVE_HPOS: ttgl.constexpr,
        TRACK_NEXT_AMAX: ttgl.constexpr,
    ):
        """`64 KiB` (`SAVE_HPOS=True`, `3xSM`) / `48 KiB` (`SAVE_HPOS=False`, `4xSM`) `64B` TMA-Store `ReLU^2` FWD (`1.33x`, `0` spills!)."""
        a_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [128, 128], h_desc.layout)
        if SAVE_HPOS:
            hpos_smem = ttgl.allocate_shared_memory(ttgl.float8e4nv, [128, 128], hpos_desc.layout)
        q_out_smem = ttgl.allocate_shared_memory(ttgl.uint16, [128, 32], q_row_desc.layout)
        q64_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [64, 64], q64_desc.layout)

        tmem_lay: ttgl.constexpr = ttgl.nvidia.blackwell.TensorMemoryLayout([128, 64], col_stride=1)
        rht0_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay)
        rht1_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay)

        bar_tma = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_m0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_m1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_tma, count=1)
        mbarrier.init(bar_m0, count=1)
        mbarrier.init(bar_m1, count=1)
        ttgl.barrier()

        mbarrier.expect(bar_tma, q64_desc.block_type.nbytes)
        tma.async_load(q64_desc, [0, 0], bar_tma, q64_smem)
        mbarrier.wait(bar_tma, 0)
        ttgl.barrier()

        amax_a = ttgl.load(amax_a_i32_ptr).to(ttgl.float32, bitcast=True)
        s_a = ttgl.where(amax_a > 0.0, ttgl.maximum(amax_a * scale_mult_a, 1e-12), 1.0 / 6.0)
        amax_a_nn = ttgl.maximum(amax_a, 0.0)
        s_h = ttgl.where(amax_a > 0.0, ttgl.maximum(ttgl.sqrt(amax_a_nn) * scale_mult_hpos, 1e-12), 1.0 / 64.0)
        if SAVE_HPOS:
            # #962-3c: clamp the historical h_pos scale from below by the CURRENT h_pre amax so a spike never
            # saturates FP8 h_pos (which would clip dh = 2 * h_pos * da). Bit-identical whenever no clip would occur;
            # same expression/order as `gluon_nvfp4_fp8_hpre_opt2` (#1059/#1064): the payload is encoded with the
            # FINITE scale, while the STORED decode scale is NaN iff h_pre holds NaN/+Inf (so dh goes non-finite
            # and the nonfinite-step guards fire instead of silently training on a clipped h_pos; #1053-7).
            hm = ttgl.load(hmax_ptr).to(ttgl.float32)
            hm_ok = (hm == hm) & (ttgl.abs(hm) <= 3.4028234663852886e38)
            s_h = ttgl.maximum(s_h, ttgl.where(hm_ok, hm, 0.0) / 448.0)
            s_h_store = ttgl.where(hm_ok, s_h, float("nan"))
        if ttgl.program_id(0) == 0:
            ttgl.store(s_a_out_ptr, s_a)
            if SAVE_HPOS:
                ttgl.store(s_hpos_out_ptr, s_h_store)
        inv_6_sa = 1.0 / (6.0 * s_a)
        inv_sh = 1.0 / s_h

        lay64: ttgl.constexpr = ttgl.BlockedLayout([1, 64], [32, 1], [4, 1], [1, 0])
        r1d_lay: ttgl.constexpr = ttgl.SliceLayout(1, lay64)
        lay16: ttgl.constexpr = ttgl.BlockedLayout([1, 16], [32, 1], [4, 1], [1, 0])
        bm_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])

        r_loc = ttgl.arange(0, 128, layout=r1d_lay).to(ttgl.int64)
        swiz_u32 = (r_loc % 32) * 4 + (r_loc // 32)

        nc64 = ttgl.full((), nc_atoms, ttgl.int64)
        nr64 = ttgl.full((), nr_atoms, ttgl.int64)
        z_u32 = ttgl.full((), 0, ttgl.uint32)

        cta_bm_max = ttgl.zeros([128, 4], dtype=ttgl.float32, layout=bm_lay)
        tma_phase = 1
        m0_phase = 0
        m1_phase = 0
        total_tiles = num_r * num_c
        tile_id = ttgl.program_id(0)

        while tile_id < total_tiles:
            tile_r = tile_id // num_c
            tile_c = tile_id % num_c
            tr64 = tile_r.to(ttgl.int64)
            tc64 = tile_c.to(ttgl.int64)

            mbarrier.expect(bar_tma, h_desc.block_type.nbytes)
            tma.async_load(h_desc, [tile_r * 128, tile_c * 128], bar_tma, a_smem)
            mbarrier.wait(bar_tma, tma_phase)
            tma_phase ^= 1

            tma.store_wait(0)
            ttgl.barrier()

            h0 = a_smem.slice(0, 64, dim=1).load(lay64).to(ttgl.float32)
            r0 = ttgl.maximum(h0, 0.0)
            if SAVE_HPOS:
                hpos_smem.slice(0, 64, dim=1).store(ttgl.clamp(r0 * inv_sh, 0.0, 448.0).to(ttgl.float8e4nv))
            a0 = (r0 * r0).to(ttgl.bfloat16)
            ttgl.barrier()
            a_smem.slice(0, 64, dim=1).store(a0)

            h1 = a_smem.slice(64, 64, dim=1).load(lay64).to(ttgl.float32)
            r1 = ttgl.maximum(h1, 0.0)
            if SAVE_HPOS:
                hpos_smem.slice(64, 64, dim=1).store(ttgl.clamp(r1 * inv_sh, 0.0, 448.0).to(ttgl.float8e4nv))
            a1 = (r1 * r1).to(ttgl.bfloat16)
            ttgl.barrier()
            a_smem.slice(64, 64, dim=1).store(a1)

            fence_async_shared()
            ttgl.barrier()
            if SAVE_HPOS:
                tma.async_store(hpos_desc, [tile_r * 128, tile_c * 128], hpos_smem)

            if NEED_ROW:
                tcgen05_mma(a_smem.slice(0, 64, dim=1), q64_smem, rht0_tmem, use_acc=False, mbarriers=[bar_m0])
                tcgen05_mma(a_smem.slice(64, 64, dim=1), q64_smem, rht1_tmem, use_acc=False, mbarriers=[bar_m1])

                mbarrier.wait(bar_m0, m0_phase)
                m0_phase ^= 1
                vr0 = ttgl.convert_layout(rht0_tmem.load(), lay64)
                if NEED_COL:
                    ttgl.barrier()
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(0, 64, dim=1), q64_smem, rht0_tmem, use_acc=False, mbarriers=[bar_m0]
                    )
                ca0 = tc64 * 2
                qr0, sr0, bm0 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(vr0, s_a, inv_6_sa, z_u32, z_u32, r1d_lay, False)
                if TRACK_NEXT_AMAX:
                    cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bm0, bm_lay))
                q_out_smem.slice(0, 16, dim=1).store(ttgl.convert_layout(qr0, lay16))
                ttgl.store(s_row_u32_ptr + (tr64 * nc64 + ca0) * 128 + swiz_u32, sr0)

                mbarrier.wait(bar_m1, m1_phase)
                m1_phase ^= 1
                vr1 = ttgl.convert_layout(rht1_tmem.load(), lay64)
                if NEED_COL:
                    ttgl.barrier()
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(64, 64, dim=1), q64_smem, rht1_tmem, use_acc=False, mbarriers=[bar_m1]
                    )
                ca1 = ca0 + 1
                if ca1 < nc64:
                    qr1, sr1, bm1 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(vr1, s_a, inv_6_sa, z_u32, z_u32, r1d_lay, False)
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bm1, bm_lay))
                    q_out_smem.slice(16, 16, dim=1).store(ttgl.convert_layout(qr1, lay16))
                    ttgl.store(s_row_u32_ptr + (tr64 * nc64 + ca1) * 128 + swiz_u32, sr1)
                fence_async_shared()
                ttgl.barrier()
                tma.async_store(q_row_desc, [tile_r * 128, tile_c * 32], q_out_smem)

            if NEED_COL:
                if not NEED_ROW:
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(0, 64, dim=1), q64_smem, rht0_tmem, use_acc=False, mbarriers=[bar_m0]
                    )
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(64, 64, dim=1), q64_smem, rht1_tmem, use_acc=False, mbarriers=[bar_m1]
                    )
                ra0 = tr64 * 2
                ra1 = ra0 + 1
                mbarrier.wait(bar_m0, m0_phase)
                m0_phase ^= 1
                vc0 = ttgl.convert_layout(rht0_tmem.load(), lay64)
                tma.store_wait(0)
                ttgl.barrier()
                if ra0 < nr64:
                    qc0, sc0, bmc0 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(vc0, s_a, inv_6_sa, z_u32, z_u32, r1d_lay, False)
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bmc0, bm_lay))
                    q_out_smem.slice(0, 16, dim=1).store(ttgl.convert_layout(qc0, lay16))
                    ttgl.store(s_col_u32_ptr + (tc64 * nr64 + ra0) * 128 + swiz_u32, sc0)

                mbarrier.wait(bar_m1, m1_phase)
                m1_phase ^= 1
                vc1 = ttgl.convert_layout(rht1_tmem.load(), lay64)
                if ra1 < nr64:
                    qc1, sc1, bmc1 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(vc1, s_a, inv_6_sa, z_u32, z_u32, r1d_lay, False)
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bmc1, bm_lay))
                    q_out_smem.slice(16, 16, dim=1).store(ttgl.convert_layout(qc1, lay16))
                    ttgl.store(s_col_u32_ptr + (tc64 * nr64 + ra1) * 128 + swiz_u32, sc1)
                fence_async_shared()
                ttgl.barrier()
                tma.async_store(q_col_desc, [tile_c * 128, tile_r * 32], q_out_smem)

            ttgl.barrier()
            tile_id += ttgl.num_programs(0)

        tma.store_wait(0)
        ttgl.barrier()
        mbarrier.invalidate(bar_tma)
        mbarrier.invalidate(bar_m0)
        mbarrier.invalidate(bar_m1)

        if TRACK_NEXT_AMAX:
            tmax = ttgl.max(ttgl.max(cta_bm_max, axis=1), axis=0)
            safe = ttgl.where((tmax == tmax) & (tmax < 3.4e38), tmax, 0.0)
            ttgl.atomic_max(next_amax_a_i32_ptr, safe.to(ttgl.int32, bitcast=True))

    # #981-1: never constexpr-specialize runtime ints that may legitimately equal 1 (SR seed / site index).
    @gluon.jit(do_not_specialize=("sr_seed_u32",))
    def _w13_nvfp4_dh_bwd_tmastore_kernel(
        h_desc,                 # [R, C] fp8 (16 KiB Opt-2) OR bf16 (32 KiB Opt-1)
        da_desc,                # [R, C] bf16 (32 KiB)
        q_row_desc,             # [R_pad, C // 4] u16 (8 KiB)
        q_col_desc,             # [C, R_pad // 4] u16
        q64_desc,               # [64, 64] bf16 (8 KiB) -> 64 KiB (`3xSM` Opt-2) / 80 KiB (`2xSM` Opt-1)!
        s_hpos_ptr,             # scalar fp32 (used only when IS_FP8_HPOS)
        amax_i32_ptr,
        next_amax_i32_ptr,
        s_glob_out_ptr,
        s_row_u32_ptr,
        s_col_u32_ptr,
        R_pad,
        C,
        num_r,
        num_c,
        nc_atoms,
        nr_atoms,
        sr_seed_u32,
        scale_mult,
        sr_seed_ptr,            # [1] int32 GPU SR seed (upstream b6a1e0c `_get_gpu_sr_seed_buf`; read iff USE_GPU_SEED)
        IS_FP8_HPOS: ttgl.constexpr,
        USE_SR: ttgl.constexpr,
        NEED_ROW: ttgl.constexpr,
        NEED_COL: ttgl.constexpr,
        TRACK_NEXT_AMAX: ttgl.constexpr,
        USE_GPU_SEED: ttgl.constexpr = False,
    ):
        """`64 KiB` (Opt-2 FP8 `h_pos`) / `80 KiB` (Opt-1 BF16 `h_pre`) `64B` TMA-Store `d(ReLU^2)` BWD (`0` spills!)."""
        h_smem = ttgl.allocate_shared_memory(h_desc.dtype, [128, 128], h_desc.layout)
        da_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [128, 128], da_desc.layout)
        q_out_smem = ttgl.allocate_shared_memory(ttgl.uint16, [128, 32], q_row_desc.layout)
        q64_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [64, 64], q64_desc.layout)

        tmem_lay: ttgl.constexpr = ttgl.nvidia.blackwell.TensorMemoryLayout([128, 64], col_stride=1)
        rht0_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay)
        rht1_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay)

        bar_tma = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_m0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_m1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_tma, count=1)
        mbarrier.init(bar_m0, count=1)
        mbarrier.init(bar_m1, count=1)
        ttgl.barrier()

        mbarrier.expect(bar_tma, q64_desc.block_type.nbytes)
        tma.async_load(q64_desc, [0, 0], bar_tma, q64_smem)
        mbarrier.wait(bar_tma, 0)
        ttgl.barrier()

        amax_val = ttgl.load(amax_i32_ptr).to(ttgl.float32, bitcast=True)
        s_glob = ttgl.where(amax_val > 0.0, ttgl.maximum(amax_val * scale_mult, 1e-12), 1.0 / 6.0)
        if ttgl.program_id(0) == 0:
            ttgl.store(s_glob_out_ptr, s_glob)
        inv_6_sglob = 1.0 / (6.0 * s_glob)
        two_mult = (2.0 * ttgl.load(s_hpos_ptr)) if IS_FP8_HPOS else ttgl.full((), 2.0, ttgl.float32)

        lay64: ttgl.constexpr = ttgl.BlockedLayout([1, 64], [32, 1], [4, 1], [1, 0])
        r1d_lay: ttgl.constexpr = ttgl.SliceLayout(1, lay64)
        lay16: ttgl.constexpr = ttgl.BlockedLayout([1, 16], [32, 1], [4, 1], [1, 0])
        r16_lay: ttgl.constexpr = ttgl.SliceLayout(1, lay16)
        c16_lay: ttgl.constexpr = ttgl.SliceLayout(0, lay16)
        bm_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])

        r_loc = ttgl.arange(0, 128, layout=r1d_lay).to(ttgl.int64)
        r_loc16 = ttgl.arange(0, 128, layout=r16_lay).to(ttgl.int64)
        c_loc16 = ttgl.arange(0, 16, layout=c16_lay).to(ttgl.int64)
        swiz_u32 = (r_loc % 32) * 4 + (r_loc // 32)

        Rp64 = ttgl.full((), R_pad, ttgl.int64)
        C64 = ttgl.full((), C, ttgl.int64)
        nc64 = ttgl.full((), nc_atoms, ttgl.int64)
        nr64 = ttgl.full((), nr_atoms, ttgl.int64)
        c_u16_stride = C64 // 4
        r_u16_stride = Rp64 // 4
        sr_eff_u32 = sr_seed_u32.to(ttgl.uint32)
        if USE_GPU_SEED:  # b6a1e0c CUDA-graph-safe SR: eff seed = host seed ^ load(sr_seed_ptr)
            sr_eff_u32 = sr_eff_u32 ^ ttgl.load(sr_seed_ptr).to(ttgl.uint32)
        sr_col_seed = sr_eff_u32 ^ ttgl.full((), 0x5A5A5A5A, ttgl.uint32)

        cta_bm_max = ttgl.zeros([128, 4], dtype=ttgl.float32, layout=bm_lay)
        tma_phase = 1
        m0_phase = 0
        m1_phase = 0
        total_tiles = num_r * num_c
        tile_id = ttgl.program_id(0)

        while tile_id < total_tiles:
            tile_r = tile_id // num_c
            tile_c = tile_id % num_c
            tr64 = tile_r.to(ttgl.int64)
            tc64 = tile_c.to(ttgl.int64)

            mbarrier.expect(bar_tma, h_desc.block_type.nbytes + da_desc.block_type.nbytes)
            tma.async_load(h_desc, [tile_r * 128, tile_c * 128], bar_tma, h_smem)
            tma.async_load(da_desc, [tile_r * 128, tile_c * 128], bar_tma, da_smem)
            mbarrier.wait(bar_tma, tma_phase)
            tma_phase ^= 1

            h0 = h_smem.slice(0, 64, dim=1).load(lay64).to(ttgl.float32)
            d0 = da_smem.slice(0, 64, dim=1).load(lay64).to(ttgl.float32)
            v0 = ttgl.where(h0 > 0.0, d0 * (two_mult * h0), 0.0).to(ttgl.bfloat16)
            ttgl.barrier()
            da_smem.slice(0, 64, dim=1).store(v0)

            h1 = h_smem.slice(64, 64, dim=1).load(lay64).to(ttgl.float32)
            d1 = da_smem.slice(64, 64, dim=1).load(lay64).to(ttgl.float32)
            v1 = ttgl.where(h1 > 0.0, d1 * (two_mult * h1), 0.0).to(ttgl.bfloat16)
            ttgl.barrier()
            da_smem.slice(64, 64, dim=1).store(v1)
            fence_async_shared()
            ttgl.barrier()

            if NEED_ROW:
                tcgen05_mma(da_smem.slice(0, 64, dim=1), q64_smem, rht0_tmem, use_acc=False, mbarriers=[bar_m0])
                tcgen05_mma(da_smem.slice(64, 64, dim=1), q64_smem, rht1_tmem, use_acc=False, mbarriers=[bar_m1])
                r128_16 = tr64 * 128 + r_loc16

                mbarrier.wait(bar_m0, m0_phase)
                m0_phase ^= 1
                vr0 = ttgl.convert_layout(rht0_tmem.load(), lay64)
                if NEED_COL:
                    ttgl.barrier()
                    tcgen05_mma(
                        da_smem.permute((1, 0)).slice(0, 64, dim=1), q64_smem, rht0_tmem, use_acc=False, mbarriers=[bar_m0]
                    )
                ca0 = tc64 * 2
                c16_0 = ca0 * 16 + c_loc16
                offs_r0 = (r128_16[:, None] * c_u16_stride + c16_0[None, :]).to(ttgl.uint32)
                qr0, sr0, bm0 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(
                    vr0, s_glob, inv_6_sglob, sr_eff_u32, offs_r0, r1d_lay, USE_SR
                )
                if TRACK_NEXT_AMAX:
                    cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bm0, bm_lay))
                tma.store_wait(0)
                ttgl.barrier()
                q_out_smem.slice(0, 16, dim=1).store(ttgl.convert_layout(qr0, lay16))
                ttgl.store(s_row_u32_ptr + (tr64 * nc64 + ca0) * 128 + swiz_u32, sr0)

                mbarrier.wait(bar_m1, m1_phase)
                m1_phase ^= 1
                vr1 = ttgl.convert_layout(rht1_tmem.load(), lay64)
                if NEED_COL:
                    ttgl.barrier()
                    tcgen05_mma(
                        da_smem.permute((1, 0)).slice(64, 64, dim=1), q64_smem, rht1_tmem, use_acc=False, mbarriers=[bar_m1]
                    )
                ca1 = ca0 + 1
                if ca1 < nc64:
                    c16_1 = ca1 * 16 + c_loc16
                    offs_r1 = (r128_16[:, None] * c_u16_stride + c16_1[None, :]).to(ttgl.uint32)
                    qr1, sr1, bm1 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(
                        vr1, s_glob, inv_6_sglob, sr_eff_u32, offs_r1, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bm1, bm_lay))
                    q_out_smem.slice(16, 16, dim=1).store(ttgl.convert_layout(qr1, lay16))
                    ttgl.store(s_row_u32_ptr + (tr64 * nc64 + ca1) * 128 + swiz_u32, sr1)
                fence_async_shared()
                ttgl.barrier()
                tma.async_store(q_row_desc, [tile_r * 128, tile_c * 32], q_out_smem)

            if NEED_COL:
                if not NEED_ROW:
                    tcgen05_mma(
                        da_smem.permute((1, 0)).slice(0, 64, dim=1), q64_smem, rht0_tmem, use_acc=False, mbarriers=[bar_m0]
                    )
                    tcgen05_mma(
                        da_smem.permute((1, 0)).slice(64, 64, dim=1), q64_smem, rht1_tmem, use_acc=False, mbarriers=[bar_m1]
                    )
                c128_16 = tc64 * 128 + r_loc16
                ra0 = tr64 * 2
                ra1 = ra0 + 1
                mbarrier.wait(bar_m0, m0_phase)
                m0_phase ^= 1
                vc0 = ttgl.convert_layout(rht0_tmem.load(), lay64)
                tma.store_wait(0)
                ttgl.barrier()
                if ra0 < nr64:
                    r16_0 = ra0 * 16 + c_loc16
                    offs_c0 = (c128_16[:, None] * r_u16_stride + r16_0[None, :]).to(ttgl.uint32)
                    qc0, sc0, bmc0 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(
                        vc0, s_glob, inv_6_sglob, sr_col_seed, offs_c0, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bmc0, bm_lay))
                    q_out_smem.slice(0, 16, dim=1).store(ttgl.convert_layout(qc0, lay16))
                    ttgl.store(s_col_u32_ptr + (tc64 * nr64 + ra0) * 128 + swiz_u32, sc0)

                mbarrier.wait(bar_m1, m1_phase)
                m1_phase ^= 1
                vc1 = ttgl.convert_layout(rht1_tmem.load(), lay64)
                if ra1 < nr64:
                    r16_1 = ra1 * 16 + c_loc16
                    offs_c1 = (c128_16[:, None] * r_u16_stride + r16_1[None, :]).to(ttgl.uint32)
                    qc1, sc1, bmc1 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(
                        vc1, s_glob, inv_6_sglob, sr_col_seed, offs_c1, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bmc1, bm_lay))
                    q_out_smem.slice(16, 16, dim=1).store(ttgl.convert_layout(qc1, lay16))
                    ttgl.store(s_col_u32_ptr + (tc64 * nr64 + ra1) * 128 + swiz_u32, sc1)
                fence_async_shared()
                ttgl.barrier()
                tma.async_store(q_col_desc, [tile_c * 128, tile_r * 32], q_out_smem)

            ttgl.barrier()
            tile_id += ttgl.num_programs(0)

        tma.store_wait(0)
        ttgl.barrier()
        mbarrier.invalidate(bar_tma)
        mbarrier.invalidate(bar_m0)
        mbarrier.invalidate(bar_m1)

        if TRACK_NEXT_AMAX:
            tmax = ttgl.max(ttgl.max(cta_bm_max, axis=1), axis=0)
            safe = ttgl.where((tmax == tmax) & (tmax < 3.4e38), tmax, 0.0)
            ttgl.atomic_max(next_amax_i32_ptr, safe.to(ttgl.int32, bitcast=True))

    # #981-1: never constexpr-specialize runtime ints that may legitimately equal 1 (SR seed / site index).
    @gluon.jit(do_not_specialize=("site_idx", "sr_seed_u32"))
    def _w13_nvfp4_batched3_tmastore_48k_kernel(
        x0_desc,                # [R, C] bf16
        x1_desc,                # [R, C] bf16
        x2_desc,                # [R, C] bf16
        q_row_desc,             # [R_pad, (3 * C) // 4] uint16, block [128, 32] (8 KiB)
        q_col_desc,             # [3 * C, R_pad // 4] uint16, block [128, 32]
        q64_desc,               # [64, 64] bf16 (8 KiB) -> 48 KiB total (`4 CTAs/SM`!)
        amax_ring_ptr,          # [N_SITES, 6] int32
        s_glob_out_ptr,
        s_row_u32_ptr,
        s_col_u32_ptr,
        R_pad,
        C,
        num_r,
        num_c,
        nc_atoms,
        nr_atoms,
        site_idx,
        sr_seed_u32,
        scale_mult,
        sr_seed_ptr,            # [1] int32 GPU SR seed (upstream b6a1e0c `_get_gpu_sr_seed_buf`; read iff USE_GPU_SEED)
        USE_SR: ttgl.constexpr,
        NEED_ROW: ttgl.constexpr,
        NEED_COL: ttgl.constexpr,
        TRACK_NEXT_AMAX: ttgl.constexpr,
        USE_GPU_SEED: ttgl.constexpr = False,
    ):
        """`48 KiB` (`4xSM`) `64B` TMA-Store Batched-3 (`PACK_MODE=1`, `dq/dk/dv`) NVFP4 (`0` spills!)."""
        a_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [128, 128], x0_desc.layout)
        q_out_smem = ttgl.allocate_shared_memory(ttgl.uint16, [128, 32], q_row_desc.layout)
        q64_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [64, 64], q64_desc.layout)

        tmem_lay: ttgl.constexpr = ttgl.nvidia.blackwell.TensorMemoryLayout([128, 64], col_stride=1)
        rht0_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay)
        rht1_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay)

        bar_tma = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_m0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_m1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_tma, count=1)
        mbarrier.init(bar_m0, count=1)
        mbarrier.init(bar_m1, count=1)
        ttgl.barrier()

        mbarrier.expect(bar_tma, q64_desc.block_type.nbytes)
        tma.async_load(q64_desc, [0, 0], bar_tma, q64_smem)
        mbarrier.wait(bar_tma, 0)
        ttgl.barrier()

        s_off = ttgl.full((), site_idx, ttgl.int64) * 6
        amax_val = ttgl.load(amax_ring_ptr + s_off + 4).to(ttgl.float32, bitcast=True)
        next_amax_ptr = amax_ring_ptr + s_off + 5
        s_glob = ttgl.where(amax_val > 0.0, ttgl.maximum(amax_val * scale_mult, 1e-12), 1.0 / 6.0)
        if ttgl.program_id(0) == 0:
            ttgl.store(s_glob_out_ptr, s_glob)
        inv_6_sglob = 1.0 / (6.0 * s_glob)

        lay64: ttgl.constexpr = ttgl.BlockedLayout([1, 64], [32, 1], [4, 1], [1, 0])
        r1d_lay: ttgl.constexpr = ttgl.SliceLayout(1, lay64)
        lay16: ttgl.constexpr = ttgl.BlockedLayout([1, 16], [32, 1], [4, 1], [1, 0])
        r16_lay: ttgl.constexpr = ttgl.SliceLayout(1, lay16)
        c16_lay: ttgl.constexpr = ttgl.SliceLayout(0, lay16)
        bm_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])

        r_loc = ttgl.arange(0, 128, layout=r1d_lay).to(ttgl.int64)
        r_loc16 = ttgl.arange(0, 128, layout=r16_lay).to(ttgl.int64)
        c_loc16 = ttgl.arange(0, 16, layout=c16_lay).to(ttgl.int64)
        swiz_u32 = (r_loc % 32) * 4 + (r_loc // 32)

        Rp64 = ttgl.full((), R_pad, ttgl.int64)
        C64 = ttgl.full((), C, ttgl.int64)
        nct64 = ttgl.full((), num_c, ttgl.int64)
        nc64 = ttgl.full((), nc_atoms, ttgl.int64)
        nr64 = ttgl.full((), nr_atoms, ttgl.int64)
        c_u16_stride = (3 * C64) // 4
        r_u16_stride = Rp64 // 4
        nc_out = 3 * nc64

        cta_bm_max = ttgl.zeros([128, 4], dtype=ttgl.float32, layout=bm_lay)
        tma_phase = 1
        m0_phase = 0
        m1_phase = 0
        tiles_per_m = num_r * num_c
        total_tiles = 3 * tiles_per_m
        tile_id = ttgl.program_id(0)

        sr_base_u32 = sr_seed_u32.to(ttgl.uint32)
        if USE_GPU_SEED:  # b6a1e0c CUDA-graph-safe SR: eff seed = host seed ^ load(sr_seed_ptr)
            sr_base_u32 = sr_base_u32 ^ ttgl.load(sr_seed_ptr).to(ttgl.uint32)
        while tile_id < total_tiles:
            m_id = tile_id // tiles_per_m
            rem = tile_id % tiles_per_m
            tile_r = rem // num_c
            tile_c = rem % num_c
            m_id64 = m_id.to(ttgl.int64)
            tr64 = tile_r.to(ttgl.int64)
            tc64 = tile_c.to(ttgl.int64)

            sr_u32 = sr_base_u32 ^ (m_id.to(ttgl.uint32) * ttgl.full((), 0x9E3779B9, ttgl.uint32))
            sr_col_u32 = sr_u32 ^ ttgl.full((), 0x5A5A5A5A, ttgl.uint32)

            mbarrier.expect(bar_tma, x0_desc.block_type.nbytes)
            if m_id == 0:
                tma.async_load(x0_desc, [tile_r * 128, tile_c * 128], bar_tma, a_smem)
            elif m_id == 1:
                tma.async_load(x1_desc, [tile_r * 128, tile_c * 128], bar_tma, a_smem)
            else:
                tma.async_load(x2_desc, [tile_r * 128, tile_c * 128], bar_tma, a_smem)
            mbarrier.wait(bar_tma, tma_phase)
            tma_phase ^= 1

            if NEED_ROW:
                tcgen05_mma(a_smem.slice(0, 64, dim=1), q64_smem, rht0_tmem, use_acc=False, mbarriers=[bar_m0])
                tcgen05_mma(a_smem.slice(64, 64, dim=1), q64_smem, rht1_tmem, use_acc=False, mbarriers=[bar_m1])
                r128_16 = tr64 * 128 + r_loc16
                ca_off = m_id64 * nc64

                mbarrier.wait(bar_m0, m0_phase)
                m0_phase ^= 1
                vr0 = ttgl.convert_layout(rht0_tmem.load(), lay64)
                if NEED_COL:
                    ttgl.barrier()
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(0, 64, dim=1), q64_smem, rht0_tmem, use_acc=False, mbarriers=[bar_m0]
                    )
                ca0_g = ca_off + tc64 * 2
                c16_0 = ca0_g * 16 + c_loc16
                offs_r0 = (r128_16[:, None] * c_u16_stride + c16_0[None, :]).to(ttgl.uint32)
                qr0, sr0, bm0 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(
                    vr0, s_glob, inv_6_sglob, sr_u32, offs_r0, r1d_lay, USE_SR
                )
                if TRACK_NEXT_AMAX:
                    cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bm0, bm_lay))
                tma.store_wait(0)
                ttgl.barrier()
                q_out_smem.slice(0, 16, dim=1).store(ttgl.convert_layout(qr0, lay16))
                ttgl.store(s_row_u32_ptr + (tr64 * nc_out + ca0_g) * 128 + swiz_u32, sr0)

                mbarrier.wait(bar_m1, m1_phase)
                m1_phase ^= 1
                vr1 = ttgl.convert_layout(rht1_tmem.load(), lay64)
                if NEED_COL:
                    ttgl.barrier()
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(64, 64, dim=1), q64_smem, rht1_tmem, use_acc=False, mbarriers=[bar_m1]
                    )
                ca1 = tc64 * 2 + 1
                if ca1 < nc64:
                    ca1_g = ca_off + ca1
                    c16_1 = ca1_g * 16 + c_loc16
                    offs_r1 = (r128_16[:, None] * c_u16_stride + c16_1[None, :]).to(ttgl.uint32)
                    qr1, sr1, bm1 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(
                        vr1, s_glob, inv_6_sglob, sr_u32, offs_r1, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bm1, bm_lay))
                    q_out_smem.slice(16, 16, dim=1).store(ttgl.convert_layout(qr1, lay16))
                    ttgl.store(s_row_u32_ptr + (tr64 * nc_out + ca1_g) * 128 + swiz_u32, sr1)
                fence_async_shared()
                ttgl.barrier()
                tma.async_store(q_row_desc, [tile_r * 128, (m_id * num_c + tile_c) * 32], q_out_smem)

            if NEED_COL:
                if not NEED_ROW:
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(0, 64, dim=1), q64_smem, rht0_tmem, use_acc=False, mbarriers=[bar_m0]
                    )
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(64, 64, dim=1), q64_smem, rht1_tmem, use_acc=False, mbarriers=[bar_m1]
                    )
                c128_out = m_id64 * C64 + tc64 * 128 + r_loc16
                tc_out = m_id64 * nct64 + tc64
                ra0 = tr64 * 2
                ra1 = ra0 + 1

                mbarrier.wait(bar_m0, m0_phase)
                m0_phase ^= 1
                vc0 = ttgl.convert_layout(rht0_tmem.load(), lay64)
                tma.store_wait(0)
                ttgl.barrier()
                if ra0 < nr64:
                    r16_0 = ra0 * 16 + c_loc16
                    offs_c0 = (c128_out[:, None] * r_u16_stride + r16_0[None, :]).to(ttgl.uint32)
                    qc0, sc0, bmc0 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(
                        vc0, s_glob, inv_6_sglob, sr_col_u32, offs_c0, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bmc0, bm_lay))
                    q_out_smem.slice(0, 16, dim=1).store(ttgl.convert_layout(qc0, lay16))
                    ttgl.store(s_col_u32_ptr + (tc_out * nr64 + ra0) * 128 + swiz_u32, sc0)

                mbarrier.wait(bar_m1, m1_phase)
                m1_phase ^= 1
                vc1 = ttgl.convert_layout(rht1_tmem.load(), lay64)
                if ra1 < nr64:
                    r16_1 = ra1 * 16 + c_loc16
                    offs_c1 = (c128_out[:, None] * r_u16_stride + r16_1[None, :]).to(ttgl.uint32)
                    qc1, sc1, bmc1 = _opt2._gluon_opt2_quant_128x64_nvfp4_u16(
                        vc1, s_glob, inv_6_sglob, sr_col_u32, offs_c1, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bmc1, bm_lay))
                    q_out_smem.slice(16, 16, dim=1).store(ttgl.convert_layout(qc1, lay16))
                    ttgl.store(s_col_u32_ptr + (tc_out * nr64 + ra1) * 128 + swiz_u32, sc1)
                fence_async_shared()
                ttgl.barrier()
                tma.async_store(q_col_desc, [(m_id * num_c + tile_c) * 128, tile_r * 32], q_out_smem)

            ttgl.barrier()
            tile_id += ttgl.num_programs(0)

        tma.store_wait(0)
        ttgl.barrier()
        mbarrier.invalidate(bar_tma)
        mbarrier.invalidate(bar_m0)
        mbarrier.invalidate(bar_m1)

        if TRACK_NEXT_AMAX:
            tmax = ttgl.max(ttgl.max(cta_bm_max, axis=1), axis=0)
            safe = ttgl.where((tmax == tmax) & (tmax < 3.4e38), tmax, 0.0)
            ttgl.atomic_max(next_amax_ptr, safe.to(ttgl.int32, bitcast=True))

    @gluon.jit(do_not_specialize=("num_c_tiles",))
    def _w13_add_rmsnorm_stats_exact_kernel(
        x_ptr,                  # [R, D] bf16/fp32
        res_ptr,                # [R, D] (unused if not HAS_RESIDUAL)
        x_sum_out_ptr,          # [R, D] (unused if not HAS_RESIDUAL)
        rstd_out_ptr,           # [R] fp32
        R,
        D,
        num_c_tiles,
        eps: ttgl.constexpr,
        HAS_RESIDUAL: ttgl.constexpr,
    ):
        """Exact-BF16-rounding `Add+RMSNorm Stats` with explicit `BlockedLayout([1,16],[4,8],[4,1],[1,0])` + runtime `D`
        and `num_c_tiles` (`#1520-4`/`#1521`: 100.0% PTX-identical `rstd` w/ `_wave7_rmsnorm_mxfp8_1stage_u32_kernel`!).
        """
        lay: ttgl.constexpr = ttgl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
        r_lay: ttgl.constexpr = ttgl.SliceLayout(1, lay)
        c_lay: ttgl.constexpr = ttgl.SliceLayout(0, lay)

        pid = ttgl.program_id(0).to(ttgl.int64)
        R64 = ttgl.full((), R, ttgl.int64)
        D64 = ttgl.full((), D, ttgl.int64)
        r_offs = pid * 32 + ttgl.arange(0, 32, layout=r_lay).to(ttgl.int64)
        outer_c = ttgl.arange(0, 128, layout=c_lay).to(ttgl.int64)
        r_mask = r_offs < R64

        sq_acc = ttgl.zeros([32], dtype=ttgl.float32, layout=r_lay)
        for tc in range(0, num_c_tiles):
            tc64 = ttgl.full((), 1, ttgl.int64) * tc
            c_offs = tc64 * 128 + outer_c
            c_mask = c_offs < D64
            m = r_mask[:, None] & c_mask[None, :]
            offs = r_offs[:, None] * D64 + c_offs[None, :]
            xv = ttgl.load(x_ptr + offs, mask=m, other=0.0, eviction_policy="evict_first").to(ttgl.float32)
            if HAS_RESIDUAL:
                rv = ttgl.load(res_ptr + offs, mask=m, other=0.0, eviction_policy="evict_first").to(ttgl.float32)
                s_out = (xv + rv).to(x_sum_out_ptr.dtype.element_ty)
                ttgl.store(x_sum_out_ptr + offs, s_out, mask=m)
                sv = s_out.to(ttgl.float32)
            else:
                sv = xv
            sq_acc += ttgl.sum(sv * sv, axis=1)

        rstd = ttgl.where(r_mask, ttgl.rsqrt(sq_acc * (1.0 / D) + eps), 0.0)
        ttgl.store(rstd_out_ptr + r_offs, rstd, mask=r_mask)


# =============================================================================
# 2. Triton 3.9 Persistent Multi-Row RMSNorm Bwd (Pillar 4)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _w13_rmsnorm_bwd_multi_br_kernel(
        x_ptr,
        w_ptr,
        dy1_ptr,
        dy2_ptr,
        dy3_ptr,
        dy4_ptr,
        dsum_ptr,
        rstd_ptr,
        dx_ptr,
        dw_part_ptr,
        N,
        D: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_DY2: tl.constexpr,
        HAS_DY3: tl.constexpr,
        HAS_DY4: tl.constexpr,
        HAS_DSUM: tl.constexpr,
    ):
        """Persistent `2xSM` Multi-Row (`BLOCK_R=4/2`, `0` atomics, `0` spills) RMSNorm Backward (`1.26x - 1.29x`)."""
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        c_mask = cols < D
        w = tl.load(w_ptr + cols, mask=c_mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        r_loc = tl.arange(0, BLOCK_R).to(tl.int64)

        r_base = pid * BLOCK_R
        stride = n_progs * BLOCK_R
        while r_base < N64:
            rows = r_base + r_loc
            rm = rows < N64
            m2 = rm[:, None] & c_mask[None, :]
            offs = rows[:, None] * D + cols[None, :]
            x = tl.load(x_ptr + offs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dy = tl.load(dy1_ptr + offs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if HAS_DY2:
                dy = dy + tl.load(dy2_ptr + offs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if HAS_DY3:
                dy = dy + tl.load(dy3_ptr + offs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if HAS_DY4:
                dy = dy + tl.load(dy4_ptr + offs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.load(rstd_ptr + rows, mask=rm, other=0.0).to(tl.float32)[:, None]
            xhat = x * rstd
            dw_acc += tl.sum(dy * xhat, axis=0)
            wdy = dy * w[None, :]
            c = tl.sum(wdy * xhat, axis=1)[:, None] / D
            dx = (wdy - xhat * c) * rstd
            if HAS_DSUM:
                dx = dx + tl.load(dsum_ptr + offs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(dx_ptr + offs, dx, mask=m2, eviction_policy="evict_first")
            r_base += stride

        tl.store(dw_part_ptr + pid * D + cols, dw_acc, mask=c_mask)

    @triton.jit
    def _w13_rmsnorm_bwd_asym_kv_br_kernel(
        x_ptr,
        w_ptr,
        rstd_ptr,
        dh_q_ptr,
        dh_kv_k_ptr,
        dh_kv_v_ptr,
        dsum_ptr,
        dx_ptr,
        dw_part_ptr,
        M,
        L,
        L_kv,
        R_pre,
        H,
        W,
        H_k,
        W_k,
        D: tl.constexpr,
        STRIDE: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_Q: tl.constexpr,
        HAS_K: tl.constexpr,
        HAS_V: tl.constexpr,
        HAS_DSUM: tl.constexpr,
    ):
        """Persistent `2xSM` Multi-Row (`BLOCK_R=4`, fast `int32` spatial index, `0` atomics!) AsymKV Bwd (`1.52x - 1.55x`)."""
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        HW = H * W
        HKWK = H_k * W_k
        FULL_CUT = R_pre + HW

        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        c_mask = cols < D
        w = tl.load(w_ptr + cols, mask=c_mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        r_loc = tl.arange(0, BLOCK_R).to(tl.int64)
        M64 = tl.full((), M, tl.int64)

        # #981-8: `int64` persistent loop counter (an `int32` `r_base += stride` wraps negative near M = 2^31);
        # the spatial unpool math stays `int32` on rows < M (< 2^31, enforced by the host dispatcher).
        r_base = pid * BLOCK_R
        stride = n_progs * BLOCK_R
        while r_base < M64:
            rows = r_base + r_loc
            rm = rows < M64
            rows_i = rows.to(tl.int32)
            m2 = rm[:, None] & c_mask[None, :]
            offs = rows[:, None] * D + cols[None, :]

            x = tl.load(x_ptr + offs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if HAS_Q:
                dy = tl.load(dh_q_ptr + offs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
            else:
                dy = tl.zeros((BLOCK_R, BLOCK_D), dtype=tl.float32)

            if HAS_K or HAS_V:
                b = rows_i // L
                l = rows_i % L
                is_full = l < FULL_CUT
                idx = tl.maximum(l - FULL_CUT, 0)
                t = 1 + idx // HW
                rem = idx % HW
                y_pos = rem // W
                x_pos = rem % W
                hy = y_pos // STRIDE
                wx = x_pos // STRIDE
                cnt_y = tl.minimum(STRIDE, H - hy * STRIDE)
                cnt_x = tl.minimum(STRIDE, W - wx * STRIDE)
                kv_row = tl.where(
                    is_full,
                    b * L_kv + l,
                    b * L_kv + FULL_CUT + (t - 1) * HKWK + hy * W_k + wx,
                ).to(tl.int64)
                inv_cnt = tl.where(is_full, 1.0, 1.0 / tl.maximum((cnt_y * cnt_x).to(tl.float32), 1.0))[:, None]
                kv_offs = kv_row[:, None] * D + cols[None, :]
                dkv = tl.zeros((BLOCK_R, BLOCK_D), dtype=tl.float32)
                if HAS_K:
                    dkv += tl.load(dh_kv_k_ptr + kv_offs, mask=m2, other=0.0).to(tl.float32)
                if HAS_V:
                    dkv += tl.load(dh_kv_v_ptr + kv_offs, mask=m2, other=0.0).to(tl.float32)
                dy = dy + dkv * inv_cnt

            rstd = tl.load(rstd_ptr + rows, mask=rm, other=0.0).to(tl.float32)[:, None]
            xhat = x * rstd
            dw_acc += tl.sum(dy * xhat, axis=0)
            wdy = dy * w[None, :]
            c = tl.sum(wdy * xhat, axis=1)[:, None] / D
            dx = (wdy - xhat * c) * rstd
            if HAS_DSUM:
                dx = dx + tl.load(dsum_ptr + offs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(dx_ptr + offs, dx, mask=m2, eviction_policy="evict_first")
            r_base += stride

        tl.store(dw_part_ptr + pid * D + cols, dw_acc, mask=c_mask)


# =============================================================================
# 3. Core Implementations + Disjoint Custom Ops (`gb300_w13_sm103::*`) + Public AutocastCUDA
# =============================================================================

def _w13_quantize_mxfp8_axis_native_torch(x_2d: torch.Tensor, out_is_e5m2: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch twin of `_w13_mxfp8_quant_32x128_slice` (#1053-5 / #981-7 native E8M0 semantics):
    NaN-ignoring block amax (PTX `max.f32`; all-NaN block -> NaN), NaN amax -> byte 255, and byte 0 quantizes
    against its native decode `2^-127`. Same `[R_pad, C]` + `SWIZZLE_32_4_4` layout as gen9's reference."""
    R_pad, C = x_2d.shape
    fp8_max = 57344.0 if out_is_e5m2 else FP8_E4M3_MAX
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    # FP32 inputs are rounded to BF16 first, exactly like the Gluon kernels (upstream `bb0530a` [ASTRA-P1-9]).
    xf = (x_2d.to(torch.bfloat16) if x_2d.dtype == torch.float32 else x_2d).float().reshape(R_pad, C // 32, 32)
    ax = xf.abs()
    is_nan = torch.isnan(ax)
    amax = torch.where(is_nan, torch.full_like(ax, float("-inf")), ax).amax(dim=-1)
    amax = torch.where(is_nan.all(dim=-1), torch.full_like(amax, float("nan")), amax)
    i32 = (amax / fp8_max).to(torch.float32).contiguous().view(torch.int32)
    s_i = torch.clamp(((i32 >> 23) & 0xFF) + ((i32 & 0x7FFFFF) != 0).to(torch.int32), max=254)
    s_i = torch.where(torch.isnan(amax), torch.full_like(s_i, 255), s_i)
    s_div = (torch.clamp(s_i, min=1) << 23).view(torch.float32)
    xs = xf / s_div.unsqueeze(-1)
    xs = torch.where((s_i == 0).unsqueeze(-1), xs * 2.0, xs)
    q = torch.clamp(xs, -fp8_max, fp8_max).to(out_dt).reshape(R_pad, C)
    return q, _g9._swizzle_32_4_4_torch(s_i.to(torch.uint8))


def _w13_mxfp8_quant_native_torch(xc: torch.Tensor, out_is_e5m2: bool, need_row: bool, need_col: bool):
    R, C = int(xc.shape[0]), int(xc.shape[1])
    if C % 32 != 0:
        raise ValueError(f"MXFP8 requires C % 32 == 0, got C={C}")
    dev = xc.device
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    R_pad = _pad_up(R, 32)
    x_pad = torch.nn.functional.pad(xc, (0, 0, 0, R_pad - R)) if R_pad != R else xc
    e_q = torch.empty((0,), device=dev, dtype=out_dt)
    e_s = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
    q_row, s_row = _w13_quantize_mxfp8_axis_native_torch(x_pad, out_is_e5m2) if need_row else (e_q, e_s)
    q_col_t, s_col = _w13_quantize_mxfp8_axis_native_torch(x_pad.t().contiguous(), out_is_e5m2) if need_col else (e_q, e_s)
    return q_row, s_row, q_col_t, s_col


def _w13_mxfp8_quant_packed2_native_torch(
    c0: torch.Tensor, c1: torch.Tensor, pa: int, out_is_e5m2: bool, need_row: bool, need_col: bool
):
    R, C = int(c0.shape[0]), int(c0.shape[1])
    if pa == 0 and (R % 128 != 0 or C % 32 != 0):
        raise ValueError(f"pack_axis=0 requires R % 128 == 0 and C % 32 == 0, got {(R, C)}")
    if pa == 1 and (C % 128 != 0):
        raise ValueError(f"pack_axis=1 requires C % 128 == 0, got {(R, C)}")
    dev = c0.device
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    R_pad = _pad_up(R, 32)
    x_cat = torch.cat([c0, c1], dim=pa)
    if pa == 1 and R_pad != R:
        x_cat = torch.nn.functional.pad(x_cat, (0, 0, 0, R_pad - R))
    e_q = torch.empty((0,), device=dev, dtype=out_dt)
    e_s = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
    q_row, s_row = _w13_quantize_mxfp8_axis_native_torch(x_cat, out_is_e5m2) if need_row else (e_q, e_s)
    q_col_t, s_col = _w13_quantize_mxfp8_axis_native_torch(x_cat.t().contiguous(), out_is_e5m2) if need_col else (e_q, e_s)
    return q_row, s_row, q_col_t, s_col


def _impl_w13_mxfp8_quant_tma(
    x: torch.Tensor,
    out_is_e5m2: bool,
    need_row: bool,
    need_col: bool,
    is_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    R, C = int(x.shape[0]), int(x.shape[1])
    dev = x.device
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    if R == 0 or C == 0 or (not need_row and not need_col):
        return (
            torch.empty((0, C) if need_row else (0,), device=dev, dtype=out_dt),
            torch.empty((0, _ceil_div(C, 128) * 4) if need_row else (0,), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((C, 0) if need_col else (0,), device=dev, dtype=out_dt),
            torch.empty((_ceil_div(C, 128) * 128, 0) if need_col else (0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    if C % 32 != 0:
        raise ValueError(f"MXFP8 requires C % 32 == 0, got C={C}")

    # Direct FP32/BF16 master-weight quantization (never narrowed to FP16 when `is_weight=True` under FP16 autocast!)
    target_dtype = _w13_resolve_cuda_compute_dtype(x, is_weight=bool(is_weight))
    xc = _w13_contig_16b(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)

    if (not out_is_e5m2) and _w13_can_use_tma_2d(xc, R, C):
        R_pad = _pad_up(R, 32)
        num_r = _ceil_div(R_pad, 128)
        num_c = _ceil_div(C, 128)
        if need_row:
            q_row = torch.empty((R_pad, C), device=dev, dtype=torch.float8_e4m3fn)
            s_row_u8 = torch.empty((num_r * 128, num_c * 4), device=dev, dtype=torch.uint8)
        else:
            q_row = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
            s_row_u8 = torch.empty((0,), device=dev, dtype=torch.uint8)
        if need_col:
            q_col_t = torch.empty((C, R_pad), device=dev, dtype=torch.float8_e4m3fn)
            s_col_u8 = torch.empty((num_c * 128, num_r * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
            s_col_u8 = torch.empty((0,), device=dev, dtype=torch.uint8)

        x_desc = TensorDescriptor.from_tensor(xc, [128, 128], _w13_tma_layout_for(xc.dtype))
        qr_desc = TensorDescriptor.from_tensor(q_row, [128, 128], _W13_LAY128_FP8) if need_row else TensorDescriptor.from_tensor(q_col_t, [128, 128], _W13_LAY128_FP8)
        qc_desc = TensorDescriptor.from_tensor(q_col_t, [128, 128], _W13_LAY128_FP8) if need_col else qr_desc
        sr_arg = s_row_u8.view(-1) if need_row else s_col_u8.view(-1)
        sc_arg = s_col_u8.view(-1) if need_col else sr_arg

        mult = 2 if xc.dtype == torch.float32 else 4
        n_ctas = min(num_r * num_c, _w13_num_sms(dev) * mult)
        r_args = (x_desc, qr_desc, qc_desc, sr_arg, sc_arg, num_r, num_c)
        ce_vals = (FP8_E4M3_MAX, bool(need_row), bool(need_col), False)
        kw = {
            "FP8_MAX": FP8_E4M3_MAX,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "RELU2_FWD": False,
            "num_warps": 4,
        }
        ck_key = (
            "w13_mxfp8_tma", dev.index, xc.dtype, bool(need_row), bool(need_col),
            _w13_int_spec_tag(num_r), _w13_int_spec_tag(num_c),
        )
        audit_key = ("w13_mxfp8_tma", dev.index, xc.dtype, bool(need_row), bool(need_col))
        _w13_fast_tma_launch(
            _w13_mxfp8_quant_tma_kernel, ck_key, audit_key, (n_ctas,), r_args, ce_vals, kw, dev,
        )
        return (
            q_row,
            s_row_u8.view(torch.float8_e8m0fnu) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            q_col_t,
            s_col_u8.view(torch.float8_e8m0fnu) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )

    if not xc.is_cuda:
        return _w13_mxfp8_quant_native_torch(xc, out_is_e5m2, need_row, need_col)
    return _g9._exec_gen9_mxfp8_quant_u32(xc, out_is_e5m2, need_row, need_col)


def _impl_w13_mxfp8_quant_packed2_tma(
    x0: torch.Tensor,
    x1: torch.Tensor,
    pack_axis: int,
    out_is_e5m2: bool,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x0.ndim != 2 or x1.ndim != 2 or x0.shape != x1.shape:
        raise ValueError(f"Expected matching 2D shapes, got {tuple(x0.shape)} vs {tuple(x1.shape)}")
    if x0.device != x1.device:
        raise ValueError(f"x0.device {x0.device} != x1.device {x1.device}")
    pa = int(pack_axis)
    if pa not in (0, 1):
        raise ValueError(f"pack_axis must be 0 or 1, got {pa}")
    R0, C0 = int(x0.shape[0]), int(x0.shape[1])
    R_tot = 2 * R0 if pa == 0 else R0
    C_tot = C0 if pa == 0 else 2 * C0
    dev = x0.device
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    if R_tot == 0 or C_tot == 0 or (not need_row and not need_col):
        return (
            torch.empty((0, C_tot) if need_row else (0,), device=dev, dtype=out_dt),
            torch.empty((0, _ceil_div(C_tot, 128) * 4) if need_row else (0,), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((C_tot, 0) if need_col else (0,), device=dev, dtype=out_dt),
            torch.empty((_ceil_div(C_tot, 128) * 128, 0) if need_col else (0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    if C_tot % 32 != 0:
        raise ValueError(f"MXFP8 requires C_tot % 32 == 0, got C_tot={C_tot}")

    if pa == 0:
        target_dtype = torch.promote_types(x0.dtype, x1.dtype) if x0.dtype != x1.dtype else x0.dtype
    elif x0.dtype == torch.float64 or x1.dtype == torch.float64:
        target_dtype = torch.float64
    elif (
        x0.is_cuda
        and torch.is_autocast_enabled("cuda")
        and x0.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x1.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        target_dtype = torch.get_autocast_dtype("cuda")
    else:
        target_dtype = torch.promote_types(x0.dtype, x1.dtype) if x0.dtype != x1.dtype else x0.dtype
    c0 = _w13_contig_16b(x0.to(dtype=target_dtype) if x0.dtype != target_dtype else x0)
    c1 = _w13_contig_16b(x1.to(dtype=target_dtype) if x1.dtype != target_dtype else x1)

    split_dim = R0 if pa == 0 else C0
    if (
        (not out_is_e5m2)
        and (split_dim % 128 == 0)
        and _w13_can_use_tma_2d(c0, R0, C0)
        and _w13_can_use_tma_2d(c1, R0, C0)
    ):
        R_pad = _pad_up(R_tot, 32)
        num_r = _ceil_div(R_pad, 128)
        num_c = _ceil_div(C_tot, 128)
        half_tiles = R0 // 128 if pa == 0 else C0 // 128
        if need_row:
            q_row = torch.empty((R_pad, C_tot), device=dev, dtype=torch.float8_e4m3fn)
            s_row_u8 = torch.empty((num_r * 128, num_c * 4), device=dev, dtype=torch.uint8)
        else:
            q_row = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
            s_row_u8 = torch.empty((0,), device=dev, dtype=torch.uint8)
        if need_col:
            q_col_t = torch.empty((C_tot, R_pad), device=dev, dtype=torch.float8_e4m3fn)
            s_col_u8 = torch.empty((num_c * 128, num_r * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
            s_col_u8 = torch.empty((0,), device=dev, dtype=torch.uint8)

        lay_in = _w13_tma_layout_for(c0.dtype)
        x0_desc = TensorDescriptor.from_tensor(c0, [128, 128], lay_in)
        x1_desc = TensorDescriptor.from_tensor(c1, [128, 128], lay_in)
        qr_desc = TensorDescriptor.from_tensor(q_row, [128, 128], _W13_LAY128_FP8) if need_row else TensorDescriptor.from_tensor(q_col_t, [128, 128], _W13_LAY128_FP8)
        qc_desc = TensorDescriptor.from_tensor(q_col_t, [128, 128], _W13_LAY128_FP8) if need_col else qr_desc
        sr_arg = s_row_u8.view(-1) if need_row else s_col_u8.view(-1)
        sc_arg = s_col_u8.view(-1) if need_col else sr_arg

        mult = 2 if c0.dtype == torch.float32 else 4
        n_ctas = min(num_r * num_c, _w13_num_sms(dev) * mult)
        r_args = (x0_desc, x1_desc, qr_desc, qc_desc, sr_arg, sc_arg, num_r, num_c, half_tiles)
        ce_vals = (FP8_E4M3_MAX, pa, bool(need_row), bool(need_col))
        kw = {
            "FP8_MAX": FP8_E4M3_MAX,
            "PACK_AXIS": pa,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "num_warps": 4,
        }
        ck_key = (
            "w13_mxfp8_pack2_tma", dev.index, c0.dtype, pa, bool(need_row), bool(need_col),
            _w13_int_spec_tag(num_r), _w13_int_spec_tag(num_c), _w13_int_spec_tag(half_tiles),
        )
        audit_key = ("w13_mxfp8_pack2_tma", dev.index, c0.dtype, pa, bool(need_row), bool(need_col))
        _w13_fast_tma_launch(
            _w13_mxfp8_quant_packed2_tma_kernel, ck_key, audit_key, (n_ctas,), r_args, ce_vals, kw, dev,
        )
        return (
            q_row,
            s_row_u8.view(torch.float8_e8m0fnu) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            q_col_t,
            s_col_u8.view(torch.float8_e8m0fnu) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )

    if not c0.is_cuda:
        return _w13_mxfp8_quant_packed2_native_torch(c0, c1, pa, out_is_e5m2, need_row, need_col)
    return _g9._exec_gen9_mxfp8_quant_packed2_u32(c0, c1, pa, out_is_e5m2, need_row, need_col)


def _impl_w13_mxfp8_bhld_to_blc_tma(
    x_bhld: torch.Tensor,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x_bhld.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, L, D] tensor, got {tuple(x_bhld.shape)}")
    B, H, L, D = [int(v) for v in x_bhld.shape]
    R, C = B * L, H * D
    dev = x_bhld.device
    if R == 0 or C == 0:
        return (
            torch.empty((0, C), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0, _ceil_div(C, 128) * 4), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((C, 0) if dual_axis else (0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((_ceil_div(C, 128) * 128, 0) if dual_axis else (0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    if x_bhld.is_neg():
        x_bhld = x_bhld.resolve_neg()
    if x_bhld.is_conj():
        x_bhld = x_bhld.resolve_conj()
    # Zero-copy BLHD-strided view -> direct 48 KiB 4xSM 2D TMA (`2.04x`!)
    x_blhd = x_bhld.transpose(1, 2)
    if x_blhd.is_contiguous():
        target_dtype = _w13_resolve_cuda_compute_dtype(x_bhld)
        x_2d = x_blhd.reshape(R, C)
        x_2d = _w13_contig_16b(x_2d.to(dtype=target_dtype) if x_2d.dtype != target_dtype else x_2d)
        if _w13_can_use_tma_2d(x_2d, R, C):
            return _impl_w13_mxfp8_quant_tma(x_2d, False, True, bool(dual_axis))
    return _g9._gen9_exec_mxfp8_bhld_to_blc(x_bhld, bool(dual_axis))


def _impl_w13_mxfp8_relu2_fwd_tma(
    h_pre: torch.Tensor,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if h_pre.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(h_pre.shape)}")
    R, C = int(h_pre.shape[0]), int(h_pre.shape[1])
    dev = h_pre.device
    if R == 0 or C == 0:
        return (
            torch.empty((0, C), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0, _ceil_div(C, 128) * 4), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((C, 0) if dual_axis else (0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((_ceil_div(C, 128) * 128, 0) if dual_axis else (0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    if C % 32 != 0:
        raise ValueError(f"MXFP8 requires C % 32 == 0, got C={C}")

    target_dtype = _w13_resolve_cuda_compute_dtype(h_pre)
    hc = _w13_contig_16b(h_pre.to(dtype=target_dtype) if h_pre.dtype != target_dtype else h_pre)

    if _w13_can_use_tma_2d(hc, R, C):
        R_pad = _pad_up(R, 32)
        num_r = _ceil_div(R_pad, 128)
        num_c = _ceil_div(C, 128)
        q_row = torch.empty((R_pad, C), device=dev, dtype=torch.float8_e4m3fn)
        s_row_u8 = torch.empty((num_r * 128, num_c * 4), device=dev, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, R_pad), device=dev, dtype=torch.float8_e4m3fn)
            s_col_u8 = torch.empty((num_c * 128, num_r * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
            s_col_u8 = torch.empty((0,), device=dev, dtype=torch.uint8)

        h_desc = TensorDescriptor.from_tensor(hc, [128, 128], _w13_tma_layout_for(hc.dtype))
        qr_desc = TensorDescriptor.from_tensor(q_row, [128, 128], _W13_LAY128_FP8)
        qc_desc = TensorDescriptor.from_tensor(q_col_t, [128, 128], _W13_LAY128_FP8) if dual_axis else qr_desc
        sc_arg = s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1)

        mult = 2 if hc.dtype == torch.float32 else 4
        n_ctas = min(num_r * num_c, _w13_num_sms(dev) * mult)
        r_args = (h_desc, qr_desc, qc_desc, s_row_u8.view(-1), sc_arg, num_r, num_c)
        ce_vals = (FP8_E4M3_MAX, True, bool(dual_axis), True)
        kw = {
            "FP8_MAX": FP8_E4M3_MAX,
            "NEED_ROW": True,
            "NEED_COL": bool(dual_axis),
            "RELU2_FWD": True,
            "num_warps": 4,
        }
        ck_key = (
            "w13_relu2_fwd_tma", dev.index, hc.dtype, bool(dual_axis),
            _w13_int_spec_tag(num_r), _w13_int_spec_tag(num_c),
        )
        audit_key = ("w13_relu2_fwd_tma", dev.index, hc.dtype, bool(dual_axis))
        _w13_fast_tma_launch(
            _w13_mxfp8_quant_tma_kernel, ck_key, audit_key, (n_ctas,), r_args, ce_vals, kw, dev,
        )
        return (
            q_row,
            s_row_u8.view(torch.float8_e8m0fnu),
            q_col_t,
            s_col_u8.view(torch.float8_e8m0fnu) if dual_axis else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )

    with torch.amp.autocast("cuda", enabled=False):
        return _fr2._mxfp8_relu2_fwd_quant_v1(hc, bool(dual_axis))


def _impl_w13_mxfp8_relu2_bwd_tma(
    h_pre: torch.Tensor,
    da: torch.Tensor,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if h_pre.ndim != 2 or da.shape != h_pre.shape:
        raise ValueError(f"Expected matching 2D [R, C] tensors, got {tuple(h_pre.shape)} vs {tuple(da.shape)}")
    if da.device != h_pre.device:
        raise ValueError(f"da.device {da.device} != h_pre.device {h_pre.device}")
    R, C = int(h_pre.shape[0]), int(h_pre.shape[1])
    dev = h_pre.device
    if R == 0 or C == 0:
        return (
            torch.empty((0, C), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0, _ceil_div(C, 128) * 4), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((C, 0) if dual_axis else (0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((_ceil_div(C, 128) * 128, 0) if dual_axis else (0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    if C % 32 != 0:
        raise ValueError(f"MXFP8 requires C % 32 == 0, got C={C}")

    # #1704-2 & #1733-4: backward never downcasts saved FP32 `h_pre` OR incoming FP32 `da` under ambient CUDA autocast.
    bwd_dt = torch.promote_types(h_pre.dtype, da.dtype) if h_pre.dtype != da.dtype else h_pre.dtype
    hc = _w13_contig_16b(h_pre.to(dtype=bwd_dt) if h_pre.dtype != bwd_dt else h_pre)
    dac = _w13_contig_16b(da.to(dtype=bwd_dt) if da.dtype != bwd_dt else da)

    if (
        hc.dtype == torch.bfloat16
        and dac.dtype == torch.bfloat16
        and _w13_can_use_tma_2d(hc, R, C)
        and _w13_can_use_tma_2d(dac, R, C)
    ):
        R_pad = _pad_up(R, 32)
        num_r = _ceil_div(R_pad, 128)
        num_c = _ceil_div(C, 128)
        q_row = torch.empty((R_pad, C), device=dev, dtype=torch.float8_e4m3fn)
        s_row_u8 = torch.empty((num_r * 128, num_c * 4), device=dev, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, R_pad), device=dev, dtype=torch.float8_e4m3fn)
            s_col_u8 = torch.empty((num_c * 128, num_r * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
            s_col_u8 = torch.empty((0,), device=dev, dtype=torch.uint8)

        h_desc = TensorDescriptor.from_tensor(hc, [128, 128], _W13_LAY128_BF16)
        da_desc = TensorDescriptor.from_tensor(dac, [128, 128], _W13_LAY128_BF16)
        qr_desc = TensorDescriptor.from_tensor(q_row, [128, 128], _W13_LAY128_FP8)
        qc_desc = TensorDescriptor.from_tensor(q_col_t, [128, 128], _W13_LAY128_FP8) if dual_axis else qr_desc
        sc_arg = s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1)

        n_ctas = min(num_r * num_c, _w13_num_sms(dev) * 2)
        r_args = (h_desc, da_desc, qr_desc, qc_desc, s_row_u8.view(-1), sc_arg, num_r, num_c)
        ce_vals = (FP8_E4M3_MAX, bool(dual_axis))
        kw = {"FP8_MAX": FP8_E4M3_MAX, "DUAL_AXIS": bool(dual_axis), "num_warps": 4}
        ck_key = (
            "w13_relu2_bwd_tma80k", dev.index, bool(dual_axis),
            _w13_int_spec_tag(num_r), _w13_int_spec_tag(num_c),
        )
        audit_key = ("w13_relu2_bwd_tma80k", dev.index, bool(dual_axis))
        _w13_fast_tma_launch(
            _w13_mxfp8_relu2_bwd_tma_80k_kernel, ck_key, audit_key, (n_ctas,), r_args, ce_vals, kw, dev,
        )
        return (
            q_row,
            s_row_u8.view(torch.float8_e8m0fnu),
            q_col_t,
            s_col_u8.view(torch.float8_e8m0fnu) if dual_axis else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )

    with torch.amp.autocast("cuda", enabled=False):
        return _fr2._mxfp8_relu2_bwd_quant_v1(hc, dac, bool(dual_axis))


def _impl_w13_add_rmsnorm_mxfp8_tma(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    R, D = int(x.shape[0]), int(x.shape[1])
    dev = x.device
    # #981-2 & #1524-7: validate `residual` and `weight` shape + device BEFORE any early return or TMA dispatch.
    if has_residual:
        if tuple(residual.shape) != tuple(x.shape):
            raise ValueError(f"residual shape {tuple(residual.shape)} != x shape {tuple(x.shape)}")
        if residual.device != dev:
            raise ValueError(f"residual device {residual.device} != x device {dev}")
    _w13_validate_rmsnorm_weight(weight, D, dev)
    target_dtype = _w13_resolve_cuda_sum_dtype(x, residual if has_residual else None, bool(has_residual))
    if R == 0 or D == 0:
        return (
            torch.empty((0, D) if has_residual else (0,), device=dev, dtype=target_dtype),
            torch.empty((0, D) if write_y else (0,), device=dev, dtype=target_dtype),
            torch.empty((0,), device=dev, dtype=torch.float32),
            torch.empty((0, D), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0, _ceil_div(D, 128) * 4), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((D, 0) if dual_axis else (0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((_ceil_div(D, 128) * 128, 0) if dual_axis else (0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    if D % 32 != 0:
        raise ValueError(f"MXFP8 requires D % 32 == 0, got D={D}")

    xc = _w13_contig_16b(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
    rc = (
        _w13_contig_16b(residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual)
        if has_residual
        else xc
    )
    wc = _w13_contig_16b(weight)

    # Exact-BF16-rounding 2-stage TMA 48K path (100% bit-exact with _wave7_rmsnorm_mxfp8_1stage_u32_kernel!)
    if (
        (not write_y)
        and xc.dtype == torch.bfloat16
        and D <= 8192
        and (D % 128 == 0)
        and _w13_can_use_tma_2d(xc, R, D)
        and ((not has_residual) or ((rc.data_ptr() & 15) == 0))
        and ((wc.data_ptr() & 15) == 0)
    ):
        R_pad = _pad_up(R, 32)
        num_r = _ceil_div(R_pad, 128)
        num_c = _ceil_div(D, 128)
        x_sum = torch.empty((R, D), device=dev, dtype=torch.bfloat16) if has_residual else torch.empty((0,), device=dev, dtype=torch.bfloat16)
        x_eff = x_sum if has_residual else xc
        rstd = torch.empty((R,), device=dev, dtype=torch.float32)

        BLOCK_R = 32
        n_s1 = triton.cdiv(R, BLOCK_R)
        s1_args = (xc, rc, x_eff, rstd, R, D, num_c)
        s1_ce = (float(eps), bool(has_residual))
        s1_kw = {
            "eps": float(eps),
            "HAS_RESIDUAL": bool(has_residual),
            "num_warps": 4,
        }
        s1_ck = (
            "w13_rn_stats", dev.index, xc.dtype, rc.dtype, bool(has_residual), float(eps),
            _w13_int_spec_tag(R), _w13_int_spec_tag(D), _w13_int_spec_tag(num_c),
        )
        s1_aud = ("w13_rn_stats", dev.index, bool(has_residual))
        _w13_fast_tma_launch(
            _w13_add_rmsnorm_stats_exact_kernel, s1_ck, s1_aud, (n_s1,), s1_args, s1_ce, s1_kw, dev,
            skip_eq1_indices=(6,),
        )

        q_row = torch.empty((R_pad, D), device=dev, dtype=torch.float8_e4m3fn)
        s_row_u8 = torch.empty((num_r * 128, num_c * 4), device=dev, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((D, R_pad), device=dev, dtype=torch.float8_e4m3fn)
            s_col_u8 = torch.empty((num_c * 128, num_r * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
            s_col_u8 = torch.empty((0,), device=dev, dtype=torch.uint8)

        xe_desc = TensorDescriptor.from_tensor(x_eff, [128, 128], _W13_LAY128_BF16)
        qr_desc = TensorDescriptor.from_tensor(q_row, [128, 128], _W13_LAY128_FP8)
        qc_desc = TensorDescriptor.from_tensor(q_col_t, [128, 128], _W13_LAY128_FP8) if dual_axis else qr_desc
        sc_arg = s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1)
        n_ctas = min(num_r * num_c, _w13_num_sms(dev) * 4)

        s2_args = (xe_desc, qr_desc, qc_desc, rstd, wc, s_row_u8.view(-1), sc_arg, R, num_r, num_c)
        s2_ce = (FP8_E4M3_MAX, bool(dual_axis))
        s2_kw = {"FP8_MAX": FP8_E4M3_MAX, "DUAL_AXIS": bool(dual_axis), "num_warps": 4, "maxnreg": 128}
        s2_ck = (
            "w13_rn_mxfp8_tma48k", dev.index, wc.dtype, bool(dual_axis),
            _w13_int_spec_tag(R), _w13_int_spec_tag(num_r), _w13_int_spec_tag(num_c),
        )
        s2_aud = ("w13_rn_mxfp8_tma48k", dev.index, wc.dtype, bool(dual_axis))
        _w13_fast_tma_launch(
            _w13_rmsnorm_apply_mxfp8_tma_48k_kernel, s2_ck, s2_aud, (n_ctas,), s2_args, s2_ce, s2_kw, dev,
        )
        return (
            x_sum,
            torch.empty((0,), device=dev, dtype=target_dtype),
            rstd,
            q_row,
            s_row_u8.view(torch.float8_e8m0fnu),
            q_col_t,
            s_col_u8.view(torch.float8_e8m0fnu) if dual_axis else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )

    if target_dtype == torch.float64:
        with torch.amp.autocast("cuda", enabled=False):
            x_eff_f64 = (xc + rc) if has_residual else xc
            x_sum_out = x_eff_f64 if has_residual else torch.empty((0,), device=dev, dtype=target_dtype)
            rstd_f64, xhat_f64, _ = _g_sm103._gluon_f64_rmsnorm_stats_and_scaled(x_eff_f64, float(eps))
            y_f64 = xhat_f64 * wc.to(torch.float64)
            y_out = y_f64.contiguous() if write_y else torch.empty((0,), device=dev, dtype=target_dtype)
            y_q_in = y_f64.clamp(-3.4e38, 3.4e38).to(torch.float32).contiguous()
            q_row, s_row, q_col_t, s_col = _exec_w13_mxfp8_quant(y_q_in, False, True, bool(dual_axis))
            return x_sum_out, y_out, rstd_f64.reshape(-1).to(torch.float32).contiguous(), q_row, s_row, q_col_t, s_col

    with torch.amp.autocast("cuda", enabled=False):
        return _so_nv4q._exec_rmsnorm_mxfp8_quant(xc, rc, wc, float(eps), has_residual, write_y, dual_axis)


def _impl_w13_rmsnorm_bwd_multi_fast(
    x: torch.Tensor,
    weight: torch.Tensor,
    dy1: torch.Tensor,
    dy2: torch.Tensor,
    dy3: torch.Tensor,
    dy4: torch.Tensor,
    dsum: torch.Tensor,
    rstd: torch.Tensor,
    has_dy2: bool,
    has_dy3: bool,
    has_dy4: bool,
    has_dsum: bool,
    out_fp32: bool = False,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [N, D] tensor, got {tuple(x.shape)}")
    N, D = int(x.shape[0]), int(x.shape[1])
    dev = x.device
    # #1704-2 & #1787-1: backward preserves forward's saved `x.dtype` AND `float64` `dsum` (`1e12 + 1.0`).
    target_dtype = x.dtype
    dsum_f64 = bool(has_dsum) and dsum.dtype == torch.float64
    ret_dtype = (
        torch.float64
        if (target_dtype == torch.float64 or dsum_f64)
        else (torch.float32 if bool(out_fp32) else target_dtype)
    )
    _w13_validate_rmsnorm_weight(weight, D, dev)
    if rstd.ndim != 1 or int(rstd.shape[0]) != N or rstd.device != dev:
        raise ValueError(f"RMSNorm bwd: rstd {tuple(rstd.shape)} on {rstd.device} != ({N},) on {dev}")
    active_tensors = [
        ("dy1", dy1, True),
        ("dy2", dy2, bool(has_dy2)),
        ("dy3", dy3, bool(has_dy3)),
        ("dy4", dy4, bool(has_dy4)),
        ("dsum", dsum, bool(has_dsum)),
    ]
    any_fp64 = target_dtype == torch.float64 or weight.dtype == torch.float64 or rstd.dtype == torch.float64
    any_hp_grad = False
    for nm, t, active in active_tensors:
        if active:
            if tuple(t.shape) != (N, D):
                raise ValueError(f"RMSNorm bwd: {nm} shape {tuple(t.shape)} != {(N, D)}")
            if t.device != dev:
                raise ValueError(f"RMSNorm bwd: {nm} device {t.device} != {dev}")
            if t.dtype == torch.float64:
                any_fp64 = True
            elif t.dtype == torch.float32 and target_dtype in (torch.bfloat16, torch.float16):
                any_hp_grad = True
    if N == 0 or D == 0:
        return (
            torch.empty((N, D), device=dev, dtype=ret_dtype),
            torch.zeros((D,), device=dev, dtype=weight.dtype),
        )
    if not (_HAS_TRITON and x.is_cuda and (not any_fp64) and D <= 4096 and N >= 128):
        xf = x.to(torch.float64)
        wf = weight.to(torch.float64)
        if target_dtype == torch.float64 and rstd.dtype != torch.float64:
            rstd64, xhat, _ = _g_sm103._gluon_f64_rmsnorm_stats_and_scaled(xf, float(eps))
            rs = rstd64.unsqueeze(-1)
        else:
            rs = rstd.to(torch.float64).unsqueeze(-1)
            xhat = xf * rs
        dy = dy1.to(torch.float64)
        if has_dy2:
            dy = dy + dy2.to(torch.float64)
        if has_dy3:
            dy = dy + dy3.to(torch.float64)
        if has_dy4:
            dy = dy + dy4.to(torch.float64)
        dw = (dy * xhat).sum(dim=0).to(dtype=weight.dtype)
        wdy = dy * wf
        c = (wdy * xhat).mean(dim=-1, keepdim=True)
        dx = (wdy - xhat * c) * rs
        if has_dsum:
            dx = dx + dsum.to(torch.float64)
        return dx.to(dtype=ret_dtype).contiguous(), dw.contiguous()

    # #1694-5e: when any incoming `dy_i`/`dsum` is FP32 (or `out_fp32=True`) while `x` is BF16/FP16, execute the
    # homogeneous `*fp32` `0`-spill Triton kernel so `dx + dsum` happens in exact FP32 before a single final round!
    kern_dtype = torch.float32 if (any_hp_grad or bool(out_fp32)) else target_dtype
    k_has_dsum = bool(has_dsum)
    xc = _w13_contig_16b(x.to(dtype=kern_dtype) if x.dtype != kern_dtype else x)
    wc = _w13_contig_16b(weight)
    dy1c = _w13_contig_16b(dy1.to(dtype=kern_dtype) if dy1.dtype != kern_dtype else dy1)
    dy2c = _w13_contig_16b(dy2.to(dtype=kern_dtype) if dy2.dtype != kern_dtype else dy2) if has_dy2 else dy1c
    dy3c = _w13_contig_16b(dy3.to(dtype=kern_dtype) if dy3.dtype != kern_dtype else dy3) if has_dy3 else dy1c
    dy4c = _w13_contig_16b(dy4.to(dtype=kern_dtype) if dy4.dtype != kern_dtype else dy4) if has_dy4 else dy1c
    dsumc = _w13_contig_16b(dsum.to(dtype=kern_dtype) if dsum.dtype != kern_dtype else dsum) if k_has_dsum else dy1c
    rstdc = _w13_contig_16b(rstd)

    BLOCK_D = triton.next_power_of_2(D)
    n_dy = 1 + int(has_dy2) + int(has_dy3) + int(has_dy4)
    # Keep peak live regs <= 128 (0 spills!): BLOCK_R=4 for 1-way/2-way, BLOCK_R=2 for 3-way/4-way AND for
    # BLOCK_D >= 4096 (#1053-4: D=4096 with BLOCK_R=4 spilled 12-24 B on sm_103a).
    BLOCK_R = 2 if (n_dy > 2 or BLOCK_D >= 4096) else 4
    nw = 8 if BLOCK_D >= 1024 else 4
    n_progs = min(triton.cdiv(N, BLOCK_R), _w13_num_sms(dev) * 2)
    dx = torch.empty((N, D), device=dev, dtype=kern_dtype)
    dw_part = torch.empty((n_progs, D), device=dev, dtype=torch.float32)

    rb_args = (xc, wc, dy1c, dy2c, dy3c, dy4c, dsumc, rstdc, dx, dw_part, N)
    rb_kw = {
        "D": D,
        "BLOCK_R": BLOCK_R,
        "BLOCK_D": BLOCK_D,
        "HAS_DY2": bool(has_dy2),
        "HAS_DY3": bool(has_dy3),
        "HAS_DY4": bool(has_dy4),
        "HAS_DSUM": k_has_dsum,
        "num_warps": nw,
    }
    rb_ck = (
        "w13_rnbwd_br", dev.index, xc.dtype, wc.dtype, rstdc.dtype,
        dy1c.dtype, dy2c.dtype, dy3c.dtype, dy4c.dtype, dsumc.dtype,
        D, BLOCK_R, BLOCK_D, bool(has_dy2), bool(has_dy3), bool(has_dy4), k_has_dsum, nw,
        _w13_int_spec_tag(N),
    )
    rb_aud = ("w13_rnbwd_br", dev.index, xc.dtype, D, BLOCK_R, bool(has_dy2), bool(has_dy3), k_has_dsum)
    _w13_fast_triton_launch(_w13_rmsnorm_bwd_multi_br_kernel, rb_ck, rb_aud, (n_progs,), rb_args, rb_kw, dev)
    dx_ret = dx.to(dtype=ret_dtype) if dx.dtype != ret_dtype else dx
    return dx_ret, dw_part.sum(dim=0).to(dtype=wc.dtype)


def _impl_w13_rmsnorm_bwd_asym_kv_dsum_fast(
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dh_q: torch.Tensor,
    dh_kv_k: torch.Tensor,
    dh_kv_v: torch.Tensor,
    dsum: torch.Tensor,
    has_q: bool,
    has_k: bool,
    has_v: bool,
    has_dsum: bool,
    B: int,
    L: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
    out_fp32: bool = False,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [M, D] tensor, got {tuple(x.shape)}")
    M, D = int(x.shape[0]), int(x.shape[1])
    dev = x.device
    target_dtype = x.dtype
    dsum_f64 = bool(has_dsum) and dsum.dtype == torch.float64
    ret_dtype = (
        torch.float64
        if (target_dtype == torch.float64 or dsum_f64)
        else (torch.float32 if bool(out_fp32) else target_dtype)
    )
    _w13_validate_rmsnorm_weight(weight, D, dev, prefix="AsymKV bwd")
    t_i, h_i, w_i, n_pre_i, l_i, b_i = int(T), int(H), int(W), int(n_prefix), int(L), int(B)
    # #962-5, #1524-7, & #1699-[P2]: validate AsymKV geometry (`T >= 1` OR `T == 0, n_prefix >= 1, L == n_prefix`).
    if l_i < 1 or n_pre_i < 0 or t_i < 0 or h_i < 0 or w_i < 0:
        raise ValueError(
            f"AsymKV bwd needs L >= 1 and T, H, W, n_prefix >= 0, got B={B} L={L} T={T} H={H} W={W} n_prefix={n_prefix}"
        )
    if t_i == 0:
        if n_pre_i < 1 or l_i != n_pre_i:
            raise ValueError(
                f"AsymKV bwd T=0 prefix-only mode requires n_prefix >= 1 and L == n_prefix, got L={L} n_prefix={n_prefix}"
            )
    else:
        if h_i < 1 or w_i < 1 or l_i != n_pre_i + t_i * h_i * w_i:
            raise ValueError(
                f"AsymKV bwd needs H, W >= 1 and L == n_prefix + T*H*W, got B={B} L={L} T={T} H={H} W={W} n_prefix={n_prefix}"
            )
    if M == 0 or D == 0:
        if M != 0 or (M == 0 and D > 0 and b_i != 0):
            raise ValueError(f"AsymKV bwd: x rows M={M} != B*L={b_i * l_i}")
        return (
            torch.empty((M, D), device=dev, dtype=ret_dtype),
            torch.zeros((D,), device=dev, dtype=weight.dtype),
        )
    if b_i < 1 or M != b_i * l_i:
        raise ValueError(f"AsymKV bwd: B={B} >= 1 and x rows M={M} == B*L={b_i * l_i} required")
    s = max(1, int(stride))
    H_k, W_k = _ceil_div(h_i, s), _ceil_div(w_i, s)
    L_kv = n_pre_i if t_i == 0 else (n_pre_i + h_i * w_i + max(0, t_i - 1) * H_k * W_k)
    M_kv = b_i * L_kv
    if has_q and (tuple(dh_q.shape) != (M, D) or dh_q.device != dev):
        raise ValueError(f"AsymKV bwd: dh_q {tuple(dh_q.shape)} on {dh_q.device} != {(M, D)} on {dev}")
    if has_k and (tuple(dh_kv_k.shape) != (M_kv, D) or dh_kv_k.device != dev):
        raise ValueError(f"AsymKV bwd: dh_kv_k {tuple(dh_kv_k.shape)} on {dh_kv_k.device} != {(M_kv, D)} on {dev}")
    if has_v and (tuple(dh_kv_v.shape) != (M_kv, D) or dh_kv_v.device != dev):
        raise ValueError(f"AsymKV bwd: dh_kv_v {tuple(dh_kv_v.shape)} on {dh_kv_v.device} != {(M_kv, D)} on {dev}")
    if has_dsum and (dsum.numel() != M * D or dsum.device != dev):
        raise ValueError(f"AsymKV bwd: dsum numel {dsum.numel()} on {dsum.device} != M*D={M * D} on {dev}")
    if rstd.ndim != 1 or int(rstd.shape[0]) != M or rstd.device != dev:
        raise ValueError(f"AsymKV bwd: rstd {tuple(rstd.shape)} on {rstd.device} != ({M},) on {dev}")

    # Prefix-only `T == 0` (`L_kv == L == n_prefix`, `M_kv == M`): delegate to multi-way RMSNorm bwd (`0` spatial div!).
    if t_i == 0 and (has_q or has_k or has_v):
        dys_p = [g for g, flag in ((dh_q, bool(has_q)), (dh_kv_k, bool(has_k)), (dh_kv_v, bool(has_v))) if flag]
        d_pad = dys_p[0]
        while len(dys_p) < 4:
            dys_p.append(d_pad)
        n_act = int(bool(has_q)) + int(bool(has_k)) + int(bool(has_v))
        dsum_2d = dsum.reshape(M, D) if has_dsum else d_pad
        return _impl_w13_rmsnorm_bwd_multi_fast(
            x, weight, dys_p[0], dys_p[1], dys_p[2], dys_p[3], dsum_2d, rstd,
            n_act >= 2, n_act >= 3, False, bool(has_dsum), out_fp32=bool(out_fp32), eps=float(eps),
        )

    any_fp64 = target_dtype == torch.float64 or weight.dtype == torch.float64 or rstd.dtype == torch.float64
    any_hp_grad = False
    for g_t, flag in ((dh_q, bool(has_q)), (dh_kv_k, bool(has_k)), (dh_kv_v, bool(has_v)), (dsum, bool(has_dsum))):
        if flag:
            if g_t.dtype == torch.float64:
                any_fp64 = True
            elif g_t.dtype == torch.float32 and target_dtype in (torch.bfloat16, torch.float16):
                any_hp_grad = True

    use_triton_akv = (
        _HAS_TRITON
        and x.is_cuda
        and (not any_fp64)
        and t_i >= 1
        and D <= 4096
        and M >= 128
        and M == b_i * l_i
        and M + 8 < 2147483647  # int32 spatial math on rows (incl. masked BLOCK_R tail) and kv rows (M_kv <= M)
        and M_kv + 8 < 2147483647
    )
    if not use_triton_akv:
        xf = x.to(torch.float64)
        wf = weight.to(torch.float64)
        if target_dtype == torch.float64 and rstd.dtype != torch.float64:
            rstd64, xhat, _ = _g_sm103._gluon_f64_rmsnorm_stats_and_scaled(xf, float(eps))
            rs = rstd64.unsqueeze(-1)
        else:
            rs = rstd.to(torch.float64).unsqueeze(-1)
            xhat = xf * rs
        # #1694-5d: `.clone()` unconditionally so an FP64 `dh_q` is NEVER mutated in place by `dy_3d[:, :full_cut]`!
        dy = dh_q.to(torch.float64).clone() if has_q else torch.zeros_like(xf)
        if has_k or has_v:
            dkv = (dh_kv_k.to(torch.float64) if has_k else 0.0) + (dh_kv_v.to(torch.float64) if has_v else 0.0)
            dkv_3d = dkv.view(b_i, L_kv, D)
            dy_3d = dy.view(b_i, l_i, D)
            full_cut = n_pre_i + (h_i * w_i if t_i > 0 else 0)
            dy_3d[:, :full_cut, :] = dy_3d[:, :full_cut, :] + dkv_3d[:, :full_cut, :]
            if t_i > 1:
                tail_k = dkv_3d[:, full_cut:, :].view(b_i, t_i - 1, H_k, W_k, D)
                y_idx = torch.arange(h_i, device=dev) // s
                x_idx = torch.arange(w_i, device=dev) // s
                cnt_y = torch.clamp(h_i - y_idx * s, max=s)
                cnt_x = torch.clamp(w_i - x_idx * s, max=s)
                inv = 1.0 / (cnt_y[:, None] * cnt_x[None, :]).to(torch.float64).unsqueeze(-1)
                unp = tail_k[:, :, y_idx[:, None], x_idx[None, :], :] * inv
                dy_3d[:, full_cut:, :] = dy_3d[:, full_cut:, :] + unp.reshape(b_i, (t_i - 1) * h_i * w_i, D)
            dy = dy_3d.reshape(M, D)
        dw = (dy * xhat).sum(dim=0).to(dtype=weight.dtype)
        wdy = dy * wf
        c = (wdy * xhat).mean(dim=-1, keepdim=True)
        dx = (wdy - xhat * c) * rs
        if has_dsum:
            dx = dx + dsum.reshape(M, D).to(torch.float64)
        return dx.to(dtype=ret_dtype).contiguous(), dw.contiguous()

    # #1694-5e: promote to homogeneous `*fp32` `0`-spill Triton kernel when any incoming grad/`dsum` is FP32!
    kern_dtype = torch.float32 if (any_hp_grad or bool(out_fp32)) else target_dtype
    k_has_dsum = bool(has_dsum)
    xc = _w13_contig_16b(x.to(dtype=kern_dtype) if x.dtype != kern_dtype else x)
    wc = _w13_contig_16b(weight)
    rstdc = _w13_contig_16b(rstd)
    dhqc = _w13_contig_16b(dh_q.to(dtype=kern_dtype) if dh_q.dtype != kern_dtype else dh_q) if has_q else xc
    dhkc = _w13_contig_16b(dh_kv_k.to(dtype=kern_dtype) if dh_kv_k.dtype != kern_dtype else dh_kv_k) if has_k else xc
    dhvc = _w13_contig_16b(dh_kv_v.to(dtype=kern_dtype) if dh_kv_v.dtype != kern_dtype else dh_kv_v) if has_v else xc
    dsumr = dsum.reshape(M, D) if has_dsum else xc
    dsumc = _w13_contig_16b(dsumr.to(dtype=kern_dtype) if dsumr.dtype != kern_dtype else dsumr) if k_has_dsum else xc

    BLOCK_D = triton.next_power_of_2(D)
    # #1739-2: `BLOCK_R=2` at `BLOCK_D >= 2048` keeps `ptxas-blackwell` at `94-96` regs (`2xSM`, `0/0 B` spills on `*bf16`/`*fp16`/`*fp32` `w_ptr`!).
    BLOCK_R = 2 if BLOCK_D >= 2048 else 4
    nw = 8 if BLOCK_D >= 1024 else 4
    n_progs = min(triton.cdiv(M, BLOCK_R), _w13_num_sms(dev) * 2)
    dx = torch.empty((M, D), device=dev, dtype=kern_dtype)
    dw_part = torch.empty((n_progs, D), device=dev, dtype=torch.float32)

    ab_args = (xc, wc, rstdc, dhqc, dhkc, dhvc, dsumc, dx, dw_part, M, l_i, L_kv, n_pre_i, h_i, w_i, H_k, W_k)
    ab_kw = {
        "D": D,
        "STRIDE": s,
        "BLOCK_R": BLOCK_R,
        "BLOCK_D": BLOCK_D,
        "HAS_Q": bool(has_q),
        "HAS_K": bool(has_k),
        "HAS_V": bool(has_v),
        "HAS_DSUM": k_has_dsum,
        "num_warps": nw,
    }
    ab_ck = (
        "w13_asymkv_bwd_br", dev.index, xc.dtype, wc.dtype, rstdc.dtype,
        dhqc.dtype, dhkc.dtype, dhvc.dtype, dsumc.dtype,
        D, s, BLOCK_R, BLOCK_D, bool(has_q), bool(has_k), bool(has_v), k_has_dsum, nw,
        _w13_int_spec_tag(M), _w13_int_spec_tag(l_i), _w13_int_spec_tag(L_kv),
        _w13_int_spec_tag(n_pre_i), _w13_int_spec_tag(h_i), _w13_int_spec_tag(w_i),
        _w13_int_spec_tag(H_k), _w13_int_spec_tag(W_k),
    )
    ab_aud = ("w13_asymkv_bwd_br", dev.index, xc.dtype, D, s, bool(has_q), bool(has_k), bool(has_v), k_has_dsum)
    _w13_fast_triton_launch(_w13_rmsnorm_bwd_asym_kv_br_kernel, ab_ck, ab_aud, (n_progs,), ab_args, ab_kw, dev)
    dx_ret = dx.to(dtype=ret_dtype) if dx.dtype != ret_dtype else dx
    return dx_ret, dw_part.sum(dim=0).to(dtype=wc.dtype)


# --- Custom Op Registrations (`gb300_w13_sm103::*`) ---

@torch.library.custom_op("gb300_w13_sm103::mxfp8_quant_tma_v1", mutates_args=())
def _w13_mxfp8_quant_tma_op(
    x: torch.Tensor, out_is_e5m2: bool, need_row: bool, need_col: bool, is_weight: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_w13_mxfp8_quant_tma(x, out_is_e5m2, need_row, need_col, is_weight)


@_w13_mxfp8_quant_tma_op.register_fake
def _w13_mxfp8_quant_tma_fake(
    x: torch.Tensor, out_is_e5m2: bool, need_row: bool, need_col: bool, is_weight: bool = False
):
    R, C = x.shape[0], x.shape[1]
    dev = x.device
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    if R == 0 or C == 0 or (not need_row and not need_col):
        return (
            torch.empty((0, C) if need_row else (0,), device=dev, dtype=out_dt),
            torch.empty((0, _ceil_div(C, 128) * 4) if need_row else (0,), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((C, 0) if need_col else (0,), device=dev, dtype=out_dt),
            torch.empty((_ceil_div(C, 128) * 128, 0) if need_col else (0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    R_pad = _pad_up(R, 32)
    num_r = _ceil_div(R_pad, 128)
    num_c = _ceil_div(C, 128)
    return (
        torch.empty((R_pad, C) if need_row else (0,), device=dev, dtype=out_dt),
        torch.empty((num_r * 128, num_c * 4) if need_row else (0,), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((C, R_pad) if need_col else (0,), device=dev, dtype=out_dt),
        torch.empty((num_c * 128, num_r * 4) if need_col else (0,), device=dev, dtype=torch.float8_e8m0fnu),
    )


@torch.library.custom_op("gb300_w13_sm103::mxfp8_quant_packed2_tma_v1", mutates_args=())
def _w13_mxfp8_quant_packed2_tma_op(
    x0: torch.Tensor, x1: torch.Tensor, pack_axis: int, out_is_e5m2: bool, need_row: bool, need_col: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_w13_mxfp8_quant_packed2_tma(x0, x1, pack_axis, out_is_e5m2, need_row, need_col)


@_w13_mxfp8_quant_packed2_tma_op.register_fake
def _w13_mxfp8_quant_packed2_tma_fake(
    x0: torch.Tensor, x1: torch.Tensor, pack_axis: int, out_is_e5m2: bool, need_row: bool, need_col: bool
):
    R0, C0 = x0.shape[0], x0.shape[1]
    R_tot = 2 * R0 if pack_axis == 0 else R0
    C_tot = C0 if pack_axis == 0 else 2 * C0
    dev = x0.device
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    if R_tot == 0 or C_tot == 0 or (not need_row and not need_col):
        return (
            torch.empty((0, C_tot) if need_row else (0,), device=dev, dtype=out_dt),
            torch.empty((0, _ceil_div(C_tot, 128) * 4) if need_row else (0,), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((C_tot, 0) if need_col else (0,), device=dev, dtype=out_dt),
            torch.empty((_ceil_div(C_tot, 128) * 128, 0) if need_col else (0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    R_pad = _pad_up(R_tot, 32)
    num_r = _ceil_div(R_pad, 128)
    num_c = _ceil_div(C_tot, 128)
    return (
        torch.empty((R_pad, C_tot) if need_row else (0,), device=dev, dtype=out_dt),
        torch.empty((num_r * 128, num_c * 4) if need_row else (0,), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((C_tot, R_pad) if need_col else (0,), device=dev, dtype=out_dt),
        torch.empty((num_c * 128, num_r * 4) if need_col else (0,), device=dev, dtype=torch.float8_e8m0fnu),
    )


@torch.library.custom_op("gb300_w13_sm103::mxfp8_bhld_to_blc_tma_v1", mutates_args=())
def _w13_mxfp8_bhld_to_blc_tma_op(
    x_bhld: torch.Tensor, dual_axis: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_w13_mxfp8_bhld_to_blc_tma(x_bhld, dual_axis)


@_w13_mxfp8_bhld_to_blc_tma_op.register_fake
def _w13_mxfp8_bhld_to_blc_tma_fake(x_bhld: torch.Tensor, dual_axis: bool):
    B, H, L, D = x_bhld.shape
    R, C = B * L, H * D
    dev = x_bhld.device
    if R == 0 or C == 0:
        return (
            torch.empty((0, C), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0, _ceil_div(C, 128) * 4), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((C, 0) if dual_axis else (0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((_ceil_div(C, 128) * 128, 0) if dual_axis else (0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    R_pad = _pad_up(R, 32)
    num_r = _ceil_div(R_pad, 128)
    num_c = _ceil_div(C, 128)
    return (
        torch.empty((R_pad, C), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((num_r * 128, num_c * 4), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((C, R_pad) if dual_axis else (0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((num_c * 128, num_r * 4) if dual_axis else (0,), device=dev, dtype=torch.float8_e8m0fnu),
    )


@torch.library.custom_op("gb300_w13_sm103::mxfp8_relu2_fwd_tma_v1", mutates_args=())
def _w13_mxfp8_relu2_fwd_tma_op(
    h_pre: torch.Tensor, dual_axis: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_w13_mxfp8_relu2_fwd_tma(h_pre, dual_axis)


@_w13_mxfp8_relu2_fwd_tma_op.register_fake
def _w13_mxfp8_relu2_fwd_tma_fake(h_pre: torch.Tensor, dual_axis: bool):
    R, C = h_pre.shape[0], h_pre.shape[1]
    dev = h_pre.device
    if R == 0 or C == 0:
        return (
            torch.empty((0, C), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0, _ceil_div(C, 128) * 4), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((C, 0) if dual_axis else (0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((_ceil_div(C, 128) * 128, 0) if dual_axis else (0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    R_pad = _pad_up(R, 32)
    num_r = _ceil_div(R_pad, 128)
    num_c = _ceil_div(C, 128)
    return (
        torch.empty((R_pad, C), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((num_r * 128, num_c * 4), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((C, R_pad) if dual_axis else (0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((num_c * 128, num_r * 4) if dual_axis else (0,), device=dev, dtype=torch.float8_e8m0fnu),
    )


@torch.library.custom_op("gb300_w13_sm103::mxfp8_relu2_bwd_tma_v1", mutates_args=())
def _w13_mxfp8_relu2_bwd_tma_op(
    h_pre: torch.Tensor, da: torch.Tensor, dual_axis: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_w13_mxfp8_relu2_bwd_tma(h_pre, da, dual_axis)


@_w13_mxfp8_relu2_bwd_tma_op.register_fake
def _w13_mxfp8_relu2_bwd_tma_fake(h_pre: torch.Tensor, da: torch.Tensor, dual_axis: bool):
    if h_pre.ndim != 2 or tuple(da.shape) != tuple(h_pre.shape) or da.device != h_pre.device:
        raise ValueError(f"Expected matching 2D [R, C] tensors on same device, got {tuple(h_pre.shape)} ({h_pre.device}) vs {tuple(da.shape)} ({da.device})")
    return _w13_mxfp8_relu2_fwd_tma_fake(h_pre, dual_axis)


@torch.library.custom_op("gb300_w13_sm103::add_rmsnorm_mxfp8_tma_v1", mutates_args=())
def _w13_add_rmsnorm_mxfp8_tma_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_w13_add_rmsnorm_mxfp8_tma(x, residual, weight, eps, has_residual, write_y, dual_axis)


@_w13_add_rmsnorm_mxfp8_tma_op.register_fake
def _w13_add_rmsnorm_mxfp8_tma_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    dual_axis: bool,
):
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    R, D = x.shape[0], x.shape[1]
    dev = x.device
    if has_residual and (residual.shape != x.shape or residual.device != dev):
        raise ValueError(f"residual {tuple(residual.shape)} ({residual.device}) != x {tuple(x.shape)} ({dev})")
    _w13_validate_rmsnorm_weight(weight, D, dev)
    dt = _w13_resolve_cuda_sum_dtype(x, residual if has_residual else None, bool(has_residual))
    if R == 0 or D == 0:
        return (
            torch.empty((0, D) if has_residual else (0,), device=dev, dtype=dt),
            torch.empty((0, D) if write_y else (0,), device=dev, dtype=dt),
            torch.empty((0,), device=dev, dtype=torch.float32),
            torch.empty((0, D), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0, _ceil_div(D, 128) * 4), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((D, 0) if dual_axis else (0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((_ceil_div(D, 128) * 128, 0) if dual_axis else (0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    R_pad = _pad_up(R, 32)
    num_r = _ceil_div(R_pad, 128)
    num_c = _ceil_div(D, 128)
    return (
        torch.empty((R, D) if has_residual else (0,), device=dev, dtype=dt),
        torch.empty((R, D) if write_y else (0,), device=dev, dtype=dt),
        torch.empty((R,), device=dev, dtype=torch.float32),
        torch.empty((R_pad, D), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((num_r * 128, num_c * 4), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((D, R_pad) if dual_axis else (0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((num_c * 128, num_r * 4) if dual_axis else (0,), device=dev, dtype=torch.float8_e8m0fnu),
    )


@torch.library.custom_op("gb300_w13_sm103::rmsnorm_bwd_multi_fast_v1", mutates_args=())
def _w13_rmsnorm_bwd_multi_fast_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    dy1: torch.Tensor,
    dy2: torch.Tensor,
    dy3: torch.Tensor,
    dy4: torch.Tensor,
    dsum: torch.Tensor,
    rstd: torch.Tensor,
    has_dy2: bool,
    has_dy3: bool,
    has_dy4: bool,
    has_dsum: bool,
    out_fp32: bool = False,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _impl_w13_rmsnorm_bwd_multi_fast(
        x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum, out_fp32, eps
    )


@_w13_rmsnorm_bwd_multi_fast_op.register_fake
def _w13_rmsnorm_bwd_multi_fast_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    dy1: torch.Tensor,
    dy2: torch.Tensor,
    dy3: torch.Tensor,
    dy4: torch.Tensor,
    dsum: torch.Tensor,
    rstd: torch.Tensor,
    has_dy2: bool,
    has_dy3: bool,
    has_dy4: bool,
    has_dsum: bool,
    out_fp32: bool = False,
    eps: float = 1e-6,
):
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [N, D] tensor, got {tuple(x.shape)}")
    _w13_validate_rmsnorm_weight(weight, x.shape[1], x.device)
    dsum_f64 = bool(has_dsum) and dsum.dtype == torch.float64
    ret_dt = (
        torch.float64
        if (x.dtype == torch.float64 or dsum_f64)
        else (torch.float32 if bool(out_fp32) else x.dtype)
    )
    return (
        torch.empty(x.shape, device=x.device, dtype=ret_dt),
        torch.empty(weight.shape, device=weight.device, dtype=weight.dtype),
    )


@torch.library.custom_op("gb300_w13_sm103::rmsnorm_bwd_asym_kv_dsum_fast_v1", mutates_args=())
def _w13_rmsnorm_bwd_asym_kv_dsum_fast_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dh_q: torch.Tensor,
    dh_kv_k: torch.Tensor,
    dh_kv_v: torch.Tensor,
    dsum: torch.Tensor,
    has_q: bool,
    has_k: bool,
    has_v: bool,
    has_dsum: bool,
    B: int,
    L: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
    out_fp32: bool = False,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _impl_w13_rmsnorm_bwd_asym_kv_dsum_fast(
        x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride, out_fp32, eps
    )


@_w13_rmsnorm_bwd_asym_kv_dsum_fast_op.register_fake
def _w13_rmsnorm_bwd_asym_kv_dsum_fast_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dh_q: torch.Tensor,
    dh_kv_k: torch.Tensor,
    dh_kv_v: torch.Tensor,
    dsum: torch.Tensor,
    has_q: bool,
    has_k: bool,
    has_v: bool,
    has_dsum: bool,
    B: int,
    L: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
    out_fp32: bool = False,
    eps: float = 1e-6,
):
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [M, D] tensor, got {tuple(x.shape)}")
    _w13_validate_rmsnorm_weight(weight, x.shape[1], x.device, prefix="AsymKV bwd")
    dsum_f64 = bool(has_dsum) and dsum.dtype == torch.float64
    ret_dt = (
        torch.float64
        if (x.dtype == torch.float64 or dsum_f64)
        else (torch.float32 if bool(out_fp32) else x.dtype)
    )
    return (
        torch.empty(x.shape, device=x.device, dtype=ret_dt),
        torch.empty(weight.shape, device=weight.device, dtype=weight.dtype),
    )


# Public `AutocastCUDA` registrations (`float64`-preserving on fwd, saved-`fp32`-preserving on bwd per #1704-2!)
_W13_AUTOCAST_LIB = torch.library.Library("gb300_w13_sm103", "IMPL")


def _ac_w13_mxfp8_quant(x, out_is_e5m2, need_row, need_col, is_weight=False):
    dt = torch.get_autocast_dtype("cuda")
    xc = x if bool(is_weight) else _w13_cast_cuda_autocast_fp(x, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_mxfp8_quant_tma_op(xc, out_is_e5m2, need_row, need_col, is_weight)


def _ac_w13_mxfp8_quant_packed2(x0, x1, pack_axis, out_is_e5m2, need_row, need_col):
    if int(pack_axis) == 0 or x0.dtype == torch.float64 or x1.dtype == torch.float64:
        c0, c1 = x0, x1
    else:
        dt = torch.get_autocast_dtype("cuda")
        c0 = _w13_cast_cuda_autocast_fp(x0, dt)
        c1 = _w13_cast_cuda_autocast_fp(x1, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_mxfp8_quant_packed2_tma_op(c0, c1, pack_axis, out_is_e5m2, need_row, need_col)


def _ac_w13_mxfp8_bhld_to_blc(x_bhld, dual_axis):
    dt = torch.get_autocast_dtype("cuda")
    xc = _w13_cast_cuda_autocast_fp(x_bhld, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_mxfp8_bhld_to_blc_tma_op(xc, dual_axis)


def _ac_w13_mxfp8_relu2_fwd(h_pre, dual_axis):
    dt = torch.get_autocast_dtype("cuda")
    hc = _w13_cast_cuda_autocast_fp(h_pre, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_mxfp8_relu2_fwd_tma_op(hc, dual_axis)


def _ac_w13_mxfp8_relu2_bwd(h_pre, da, dual_axis):
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_mxfp8_relu2_bwd_tma_op(h_pre, da, dual_axis)


def _ac_w13_add_rmsnorm_mxfp8(x, residual, weight, eps, has_residual, write_y, dual_axis):
    if has_residual and (
        x.dtype == torch.float64
        or residual.dtype == torch.float64
        or (x.dtype != residual.dtype and torch.promote_types(x.dtype, residual.dtype) == torch.float32)
    ):
        xc, rc = x, residual
    else:
        dt = torch.get_autocast_dtype("cuda")
        xc = _w13_cast_cuda_autocast_fp(x, dt)
        rc = _w13_cast_cuda_autocast_fp(residual, dt) if has_residual else residual
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_add_rmsnorm_mxfp8_tma_op(xc, rc, weight, eps, has_residual, write_y, dual_axis)


def _ac_w13_rmsnorm_bwd_multi(
    x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum, out_fp32=False, eps=1e-6
):
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_rmsnorm_bwd_multi_fast_op(
            x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum, out_fp32, eps
        )


def _ac_w13_rmsnorm_bwd_asym_kv(
    x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride, out_fp32=False, eps=1e-6
):
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_rmsnorm_bwd_asym_kv_dsum_fast_op(
            x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride, out_fp32, eps
        )


_W13_AUTOCAST_LIB.impl("mxfp8_quant_tma_v1", _ac_w13_mxfp8_quant, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("mxfp8_quant_packed2_tma_v1", _ac_w13_mxfp8_quant_packed2, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("mxfp8_bhld_to_blc_tma_v1", _ac_w13_mxfp8_bhld_to_blc, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("mxfp8_relu2_fwd_tma_v1", _ac_w13_mxfp8_relu2_fwd, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("mxfp8_relu2_bwd_tma_v1", _ac_w13_mxfp8_relu2_bwd, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("add_rmsnorm_mxfp8_tma_v1", _ac_w13_add_rmsnorm_mxfp8, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("rmsnorm_bwd_multi_fast_v1", _ac_w13_rmsnorm_bwd_multi, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("rmsnorm_bwd_asym_kv_dsum_fast_v1", _ac_w13_rmsnorm_bwd_asym_kv, "AutocastCUDA")


def _exec_w13_mxfp8_quant(
    x: torch.Tensor, out_is_e5m2: bool, need_row: bool, need_col: bool, *, is_weight: bool = False
):
    if _w13_use_eager_fastpath(x):
        return _impl_w13_mxfp8_quant_tma(x, out_is_e5m2, need_row, need_col, is_weight)
    return _w13_mxfp8_quant_tma_op(x, out_is_e5m2, need_row, need_col, is_weight)


def _exec_w13_mxfp8_quant_packed2(
    x0: torch.Tensor, x1: torch.Tensor, pack_axis: int, out_is_e5m2: bool, need_row: bool, need_col: bool
):
    if _w13_use_eager_fastpath(x0) and _w13_use_eager_fastpath(x1):
        return _impl_w13_mxfp8_quant_packed2_tma(x0, x1, pack_axis, out_is_e5m2, need_row, need_col)
    return _w13_mxfp8_quant_packed2_tma_op(x0, x1, pack_axis, out_is_e5m2, need_row, need_col)


def _exec_w13_mxfp8_bhld_to_blc(x_bhld: torch.Tensor, dual_axis: bool):
    if _w13_use_eager_fastpath(x_bhld):
        return _impl_w13_mxfp8_bhld_to_blc_tma(x_bhld, dual_axis)
    return _w13_mxfp8_bhld_to_blc_tma_op(x_bhld, dual_axis)


def _exec_w13_mxfp8_relu2_fwd(h_pre: torch.Tensor, dual_axis: bool):
    if _w13_use_eager_fastpath(h_pre):
        return _impl_w13_mxfp8_relu2_fwd_tma(h_pre, dual_axis)
    return _w13_mxfp8_relu2_fwd_tma_op(h_pre, dual_axis)


def _exec_w13_mxfp8_relu2_bwd(h_pre: torch.Tensor, da: torch.Tensor, dual_axis: bool):
    if _w13_use_eager_fastpath(h_pre) and _w13_use_eager_fastpath(da):
        return _impl_w13_mxfp8_relu2_bwd_tma(h_pre, da, dual_axis)
    return _w13_mxfp8_relu2_bwd_tma_op(h_pre, da, dual_axis)


def _exec_w13_add_rmsnorm_mxfp8(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, has_residual: bool, write_y: bool, dual_axis: bool
):
    if _w13_use_eager_fastpath(x):
        return _impl_w13_add_rmsnorm_mxfp8_tma(x, residual, weight, eps, has_residual, write_y, dual_axis)
    return _w13_add_rmsnorm_mxfp8_tma_op(x, residual, weight, eps, has_residual, write_y, dual_axis)


def _exec_w13_rmsnorm_bwd_multi(
    x: torch.Tensor, weight: torch.Tensor, dy1: torch.Tensor, dy2: torch.Tensor, dy3: torch.Tensor, dy4: torch.Tensor,
    dsum: torch.Tensor, rstd: torch.Tensor, has_dy2: bool, has_dy3: bool, has_dy4: bool, has_dsum: bool,
    *, out_fp32: bool = False, eps: float = 1e-6,
):
    if _w13_use_eager_fastpath(x):
        return _impl_w13_rmsnorm_bwd_multi_fast(
            x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum, out_fp32, float(eps)
        )
    return _w13_rmsnorm_bwd_multi_fast_op(
        x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum, out_fp32, float(eps)
    )


def _exec_w13_rmsnorm_bwd_asym_kv_dsum(
    x: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor, dh_q: torch.Tensor, dh_kv_k: torch.Tensor,
    dh_kv_v: torch.Tensor, dsum: torch.Tensor, has_q: bool, has_k: bool, has_v: bool, has_dsum: bool,
    B: int, L: int, n_prefix: int, T: int, H: int, W: int, stride: int,
    *, out_fp32: bool = False, eps: float = 1e-6,
):
    if _w13_use_eager_fastpath(x):
        return _impl_w13_rmsnorm_bwd_asym_kv_dsum_fast(
            x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride, out_fp32, float(eps)
        )
    return _w13_rmsnorm_bwd_asym_kv_dsum_fast_op(
        x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride, out_fp32, float(eps)
    )


# =============================================================================
# 4. Pillars 5 & 6: `64B` Hardware TMA-Store NVFP4 + Zero-Overhead C-Cached Dispatch
# =============================================================================

def _w13_can_use_nvfp4_tmastore(x: torch.Tensor, R: int, C: int, use_rht: bool) -> bool:
    return (
        _HAS_GLUON
        and bool(use_rht)
        and x.is_cuda
        and is_wave13_mxfp8_sm103_available(x.device)
        and x.dtype == torch.bfloat16
        and (not x.is_neg())
        and (not x.is_conj())
        and x.is_contiguous()
        and R >= 128
        and C >= 128
        and (C % 64 == 0)
        and ((x.data_ptr() & 15) == 0)
    )


W13_FORCE_LEGACY_IS_WEIGHT_BF16: bool = True


def _w13_nvfp4_kernels_have_is_weight() -> bool:
    amax_k = getattr(_so_nv4m, "_nvfp4_fused_amax_kernel", None)
    sl_k = getattr(_so_nv4m, "_nvfp4_single_load_128x128_kernel", None)
    return bool(
        amax_k is not None
        and sl_k is not None
        and _w13_callable_has_arg(amax_k, "IS_WEIGHT")
        and _w13_callable_has_arg(sl_k, "IS_WEIGHT")
    )


def _w13_launch_up_amax_cuda(
    xc: torch.Tensor,
    dac: torch.Tensor,
    fm: int,
    *,
    is_weight: bool,
) -> torch.Tensor:
    dev = xc.device
    N = int(xc.numel())
    amax_i32 = torch.zeros((1,), device=dev, dtype=torch.int32)
    n_amax_progs = min(max(1, _ceil_div(N, 8192)), 592)
    amax_k = _so_nv4m._nvfp4_fused_amax_kernel
    k_iw = bool(is_weight and _w13_callable_has_arg(amax_k, "IS_WEIGHT"))
    dac_arg = dac if (fm == 2 and dac.numel() > 0) else xc
    kw = {
        "FUSE_MODE": int(fm),
        "BLOCK": 8192,
        "num_warps": 8,
        **({"IS_WEIGHT": True} if k_iw else {}),
    }
    ck_key = (
        "w13_so_nv4_amax",
        dev.index,
        xc.dtype,
        dac_arg.dtype,
        int(fm),
        k_iw,
        (amax_i32.data_ptr() & 15) == 0,
        _w13_int_spec_tag(N),
    )
    aud_key = ("w13_so_nv4_amax", dev.index, xc.dtype, int(fm), k_iw)
    _w13_fast_triton_launch(
        amax_k, ck_key, aud_key, (n_amax_progs,), (xc, dac_arg, amax_i32, N), kw, dev,
        skip_align_indices=(2,),
    )
    return amax_i32


def _w13_launch_up_single_load_cuda(
    xc: torch.Tensor,
    dac: torch.Tensor,
    amax_slot: torch.Tensor,
    next_slot: torch.Tensor,
    scale_mult: float,
    fm: int,
    use_rht: bool,
    use_sr: bool,
    eff_seed: int,
    need_row: bool,
    need_col: bool,
    track_next_amax: bool,
    *,
    is_delayed: bool,
    col_sr_on: bool,
    is_weight: bool,
    seed_buf_override: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    R, C = int(xc.shape[0]), int(xc.shape[1])
    dev = xc.device
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    num_c_atoms = _ceil_div(C, 64)
    num_r_atoms = R_pad // 64 if need_col else 1

    s_global = torch.empty((1,), device=dev, dtype=torch.float32)
    if need_row:
        q_row_u8 = torch.empty((R_pad, C // 2), device=dev, dtype=torch.uint8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8)
    else:
        q_row_u8 = _w13_empty_sentinel(dev, torch.uint8)
        s_row_u8 = _w13_empty_sentinel(dev, torch.uint8)
    if need_col:
        q_col_u8 = torch.empty((C, R_pad // 2), device=dev, dtype=torch.uint8)
        s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8)
    else:
        q_col_u8 = _w13_empty_sentinel(dev, torch.uint8)
        s_col_u8 = _w13_empty_sentinel(dev, torch.uint8)

    q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
    s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
    q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
    s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

    any_sr = bool(use_sr) or bool(col_sr_on)
    eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if any_sr else 0
    q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else xc
    use_ptx = is_wave13_mxfp8_sm103_available(dev)
    dac_arg = dac if (fm == 2 and dac.numel() > 0) else xc
    nw = 8 if (fm == 2 or not use_rht) else 4

    sl_kernel = _so_nv4m._nvfp4_single_load_128x128_kernel
    k_gpu_seed = _w13_callable_has_arg(sl_kernel, "sr_seed_ptr")
    k_is_weight = bool(is_weight and _w13_callable_has_arg(sl_kernel, "IS_WEIGHT"))
    sl_gpu_on = bool(any_sr and k_gpu_seed and seed_buf_override is not None)
    seed_arg = seed_buf_override if (sl_gpu_on and seed_buf_override is not None) else amax_slot
    slot_align_tag = (
        (amax_slot.data_ptr() & 15) == 0,
        (next_slot.data_ptr() & 15) == 0,
        (seed_arg.data_ptr() & 15) == 0 if k_gpu_seed else False,
    )
    r_args = (
        xc, dac_arg, q64_mat, amax_slot, next_slot, s_global,
        q_row_u16, s_row_u32, q_col_u16, s_col_u32,
        *((seed_arg,) if k_gpu_seed else ()),
        R, R_pad, C, num_c_atoms, num_r_atoms, eff_seed_i, float(scale_mult),
    )
    kw = {
        "FUSE_MODE": int(fm),
        "USE_RHT": bool(use_rht),
        "USE_SR": bool(use_sr),
        "USE_PTX": use_ptx,
        "NEED_ROW": bool(need_row),
        "NEED_COL": bool(need_col),
        "TRACK_NEXT_AMAX": bool(track_next_amax),
        "IS_DELAYED": bool(is_delayed),
        "num_warps": nw,
        **({"SR_COL": True} if col_sr_on else {}),
        **({"IS_WEIGHT": True} if k_is_weight else {}),
        **({"USE_GPU_SEED": True} if sl_gpu_on else {}),
        **_w13_rtn_occupancy_kw(nw, any_sr, dtype=xc.dtype),
    }
    ck_key = (
        "w13_so_nv4_sl",
        dev.index,
        xc.dtype,
        dac_arg.dtype,
        int(fm),
        bool(use_rht),
        bool(use_sr),
        bool(col_sr_on),
        any_sr,
        use_ptx,
        bool(need_row),
        bool(need_col),
        nw,
        slot_align_tag,
        k_gpu_seed,
        sl_gpu_on,
        k_is_weight,
        bool(track_next_amax),
        bool(is_delayed),
        _w13_int_spec_tag(R),
        _w13_int_spec_tag(R_pad),
        _w13_int_spec_tag(C),
        _w13_int_spec_tag(num_c_atoms),
        _w13_int_spec_tag(num_r_atoms),
    )
    aud_key = (
        "w13_so_nv4_sl",
        dev.index,
        xc.dtype,
        int(fm),
        bool(use_rht),
        bool(use_sr),
        bool(col_sr_on),
        nw,
        bool(need_row),
        bool(need_col),
        sl_gpu_on,
        k_is_weight,
        bool(is_delayed),
    )
    _w13_fast_triton_launch(
        sl_kernel,
        ck_key,
        aud_key,
        (num_r_tiles, num_c_tiles),
        r_args,
        kw,
        dev,
        skip_align_indices=(3, 4, 10) if k_gpu_seed else (3, 4),
        skip_eq1_indices=(16,) if k_gpu_seed else (15,),
    )
    return (
        q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        s_global,
    )


def _w13_nvfp4_pytorch_ref(
    xc: torch.Tensor,
    dac: torch.Tensor,
    fm: int,
    use_rht: bool,
    use_sr: bool,
    eff_seed: int,
    need_row: bool,
    need_col: bool,
    *,
    s_global_override: torch.Tensor | None = None,
    col_sr_on: bool = False,
    is_weight: bool = False,
    rht_amax_mult: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    pt_fn = _so_nv4m._nvfp4_single_load_pytorch_impl
    sg_ov = s_global_override
    if sg_ov is None and use_rht and float(rht_amax_mult) != 2.5:
        xf = xc.float()
        if fm == 1:
            xf = torch.relu(xf).square()
        elif fm == 2:
            xf = torch.where(xf > 0.0, dac.float() * (2.0 * xf), torch.zeros_like(xf))
        finite = torch.where(torch.isfinite(xf), xf.abs(), torch.zeros_like(xf))
        pre_amax = finite.max() if finite.numel() > 0 else torch.zeros((), device=xc.device, dtype=torch.float32)
        sg_ov = torch.clamp(pre_amax * (float(rht_amax_mult) / NVFP4_MAX_PRODUCT), min=1e-12).reshape(1)
    with torch.amp.autocast("cpu", enabled=False):
        return pt_fn(
            xc,
            dac,
            int(fm),
            bool(use_rht),
            bool(use_sr),
            int(eff_seed) & 0x7FFFFFFF,
            bool(need_row),
            bool(need_col),
            s_global_override=sg_ov,
            **_w13_up_sr_col_kw(col_sr_on),
            **_w13_is_weight_kw(pt_fn, is_weight),
        )


def _impl_w13_nvfp4_quant_dual_auto_sr(
    x: torch.Tensor,
    aux: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
    sr_seed_t: torch.Tensor | None = None,
    gpu_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wave-13 ring-less Dual-Axis NVFP4 quantizer with CUDA-Graph GPU SR seed + `_CheckpointFrame` seed replay."""
    fm = int(act_mode)
    if fm not in (0, 1, 2):
        raise ValueError(f"Expected act_mode in (0, 1, 2), got {fm}")
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    if fm == 2:
        _w13_validate_da(aux, x)
    R, C = x.shape[0], x.shape[1]
    if need_row and (C % 64 != 0):
        raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C}")
    if need_col and (C % 16 != 0):
        raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C}")

    is_w = bool(is_weight and fm == 0)
    if fm == 2:
        # #1704-2 & #1733-4: ReLU^2 backward (`act_mode == 2`) never downcasts saved FP32 `h_pre` (`x`) or FP32 `aux`.
        target_dtype = torch.promote_types(x.dtype, aux.dtype) if x.dtype != aux.dtype else x.dtype
    else:
        target_dtype = _w13_resolve_cuda_compute_dtype(x, is_weight=is_w)
    xc = x.to(dtype=target_dtype) if x.dtype != target_dtype else x
    both_iw = _w13_nvfp4_kernels_have_is_weight()
    if is_w and xc.dtype == torch.float32 and (
        (not xc.is_cuda) or ((not both_iw) and W13_FORCE_LEGACY_IS_WEIGHT_BF16)
    ):
        xc = xc.to(dtype=torch.bfloat16)
    xc = _w13_contig_16b(xc)
    dac = _w13_contig_16b(aux.to(dtype=target_dtype) if aux.dtype != target_dtype else aux) if fm == 2 else xc

    if not need_row and not need_col:
        dev = xc.device
        return (
            torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.full((1,), 1e-12, device=dev, dtype=torch.float32),
        )

    col_sr_on = bool(use_sr_col and need_col)
    any_sr = bool(use_sr) or col_sr_on
    want_gpu_seed = bool(any_sr and xc.is_cuda and _w13_is_capturing(xc))
    if sr_seed_t is not None:
        if sr_seed_t.numel() >= 3:
            eff_seed, seed_snap, _, _, _, _ = _g_sm103._gluon_consume_compiled_seed_buf(
                sr_seed_t, any_sr=any_sr, fallback_was_exact=True
            )
            want_gpu_seed = bool(seed_snap is not None)
        else:
            eff_seed = int(sr_seed_t.item()) if any_sr else 0
            seed_snap = (
                gpu_seed_buf
                if (want_gpu_seed and gpu_seed_buf is not None)
                else (_w13_up_gpu_sr_seed_buf(xc.device) if want_gpu_seed else None)
            )
    else:
        eff_seed, seed_snap, _, _, _ = _w13_ckpt_draw_or_replay(
            any_sr, True, 0, xc.device if want_gpu_seed else None,
            site_tag=("quant_auto_sr", fm, is_w, (int(R), int(C))),
        )
        if want_gpu_seed and gpu_seed_buf is not None and seed_snap is None:
            seed_snap = gpu_seed_buf

    if _HAS_TRITON and xc.is_cuda and R > 0 and C > 0:
        amax_i32 = _w13_launch_up_amax_cuda(xc, dac, fm, is_weight=(is_w and both_iw))
        scale_mult = (2.5 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
        return _w13_launch_up_single_load_cuda(
            xc, dac, amax_i32, amax_i32, scale_mult, fm, use_rht, use_sr, eff_seed,
            need_row, need_col, False,
            is_delayed=False, col_sr_on=col_sr_on, is_weight=(is_w and both_iw),
            seed_buf_override=seed_snap if want_gpu_seed else None,
        )

    q_row, s_row, q_col, s_col, s_global, _ = _w13_nvfp4_pytorch_ref(
        xc, dac, fm, use_rht, use_sr, eff_seed, need_row, need_col,
        col_sr_on=col_sr_on, is_weight=is_w, rht_amax_mult=2.5,
    )
    return q_row, s_row, q_col, s_col, s_global


def _impl_w13_nvfp4_quant_delayed(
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
    use_gluon_v2: bool = False,
    use_sr_col: bool = False,
    is_weight: bool = False,
    sr_seed_t: torch.Tensor | None = None,
    gpu_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`64B` Hardware TMA-Store NVFP4 (`48K` `4xSM` / `80K` `2xSM`) + C-cached direct weight dispatch + `_CheckpointFrame` replay."""
    fm = int(fuse_mode)
    if fm not in (0, 1, 2):
        raise ValueError(f"Expected fuse_mode in (0, 1, 2), got {fm}")
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    s_idx = int(site_idx)
    _w13_validate_amax_ring(amax_ring, s_idx, dev=x.device)
    if fm == 2:
        _w13_validate_da(da, x)
    R, C = x.shape[0], x.shape[1]
    if need_row and (C % 64 != 0):
        raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C}")
    if need_col and (C % 16 != 0):
        raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C}")

    is_w = bool(is_weight and fm == 0)
    if fm == 2:
        # #1704-2 & #1733-4: ReLU^2 backward (`fuse_mode == 2`) never downcasts saved FP32 `h_pre` (`x`) or FP32 `da`.
        target_dtype = torch.promote_types(x.dtype, da.dtype) if x.dtype != da.dtype else x.dtype
    else:
        target_dtype = _w13_resolve_cuda_compute_dtype(x, is_weight=is_w)
    xc = x.to(dtype=target_dtype) if x.dtype != target_dtype else x
    both_iw = _w13_nvfp4_kernels_have_is_weight()
    if is_w and xc.dtype == torch.float32 and (
        (not xc.is_cuda) or ((not both_iw) and W13_FORCE_LEGACY_IS_WEIGHT_BF16)
    ):
        xc = xc.to(dtype=torch.bfloat16)
    xc = _w13_contig_16b(xc)
    dac = _w13_contig_16b(da.to(dtype=target_dtype) if da.dtype != target_dtype else da) if fm == 2 else xc

    if not need_row and not need_col:
        dev = xc.device
        return (
            torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.full((1,), 1e-12, device=dev, dtype=torch.float32),
        )

    col_sr_on = bool(use_sr_col and need_col)
    any_sr = bool(use_sr) or col_sr_on
    seeded_now = _g_sm103._gluon_is_ring_site_seeded(amax_ring, s_idx)
    want_exact_p1 = bool(force_exact_amax) or (not seeded_now)
    amax_snap_p1 = None if want_exact_p1 else amax_ring[s_idx, 4:5].clone()
    want_gpu_seed = bool(any_sr and auto_sr and xc.is_cuda)
    if sr_seed_t is not None:
        if sr_seed_t.numel() >= 3:
            eff_seed, seed_snap, is_recomp, use_exact_path, rec_amax_snap, _ = _g_sm103._gluon_consume_compiled_seed_buf(
                sr_seed_t, any_sr=bool(any_sr and auto_sr), fallback_was_exact=want_exact_p1
            )
            if not (any_sr and auto_sr):
                eff_seed = int(sr_seed)
            want_gpu_seed = bool(seed_snap is not None)
        else:
            eff_seed = int(sr_seed_t.item()) if (any_sr and auto_sr) else int(sr_seed)
            seed_snap = (
                gpu_seed_buf
                if (want_gpu_seed and gpu_seed_buf is not None)
                else (_w13_up_gpu_sr_seed_buf(xc.device) if want_gpu_seed else None)
            )
            is_recomp = False
            use_exact_path = want_exact_p1
            rec_amax_snap = None
    else:
        eff_seed, seed_snap, is_recomp, use_exact_path, rec_amax_snap = _w13_ckpt_draw_or_replay(
            any_sr,
            bool(auto_sr),
            int(sr_seed),
            xc.device if want_gpu_seed else None,
            was_exact=want_exact_p1,
            extra_state=amax_snap_p1,
            amax_ring=amax_ring,
            s_idx=s_idx,
            site_tag=("quant_delayed", s_idx, fm),
        )
        if want_gpu_seed and gpu_seed_buf is not None and seed_snap is None:
            seed_snap = gpu_seed_buf
    suppress_ring_update = bool(is_recomp)
    rht_exact_mult = _W13_EXACT_RHT_MULT if use_gluon_v2 else 2.5

    if _HAS_TRITON and xc.is_cuda and R > 0 and C > 0:
        dev = xc.device
        if use_exact_path:
            amax_i32 = _w13_launch_up_amax_cuda(xc, dac, fm, is_weight=(is_w and both_iw))
            scale_mult = (rht_exact_mult if use_rht else 1.0) / NVFP4_MAX_PRODUCT
            write_ring = (not bool(force_exact_amax)) and (not suppress_ring_update)
            if write_ring:
                amax_ring[s_idx, 5:6].zero_()
            next_slot = amax_ring[s_idx, 5:6] if write_ring else amax_i32
            res = _w13_launch_up_single_load_cuda(
                xc, dac, amax_i32, next_slot, scale_mult, fm, use_rht, use_sr, eff_seed,
                need_row, need_col, write_ring,
                is_delayed=False, col_sr_on=col_sr_on, is_weight=(is_w and both_iw),
                seed_buf_override=seed_snap if want_gpu_seed else None,
            )
            if write_ring:
                torch.maximum(
                    amax_ring[s_idx, :5],
                    amax_ring[s_idx, 5:6].clamp_min(0).expand(5),
                    out=amax_ring[s_idx, :5],
                )
                amax_ring[s_idx, 5:6].zero_()
                if (not _w13_is_capturing(amax_ring)) and int(amax_ring[s_idx, 4].item()) > 0:
                    _so_nv4m._mark_ring_site_seeded(amax_ring, s_idx)
            return res

        amax_slot = (
            rec_amax_snap
            if (suppress_ring_update and isinstance(rec_amax_snap, torch.Tensor))
            else amax_ring[s_idx, 4:5]
        )
        next_slot = amax_ring[s_idx, 5:6]
        scale_mult = float(headroom) / NVFP4_MAX_PRODUCT

        # Pillar 6 Fast Path: `64B` Hardware TMA-Store BF16 NVFP4 (`1.72x - 1.85x`, `100%` bit-exact!)
        if (
            (bool(use_sr) or not col_sr_on)
            and not (fm == 1 and any_sr)
            and (not suppress_ring_update)
            and (C % 64 == 0)
            and _w13_can_use_nvfp4_tmastore(xc, R, C, use_rht)
            and (fm != 2 or _w13_can_use_nvfp4_tmastore(dac, R, C, use_rht))
        ):
            R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
            num_r_tiles = _ceil_div(R_pad, 128)
            num_c_tiles = _ceil_div(C, 128)
            num_c_atoms = _ceil_div(C, 64)
            num_r_atoms = R_pad // 64 if need_col else 1
            s_global = torch.empty((1,), device=dev, dtype=torch.float32)
            if need_row:
                q_row_u8 = torch.empty((R_pad, C // 2), device=dev, dtype=torch.uint8)
                s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8)
            else:
                q_row_u8 = _w13_empty_sentinel(dev, torch.uint8)
                s_row_u8 = _w13_empty_sentinel(dev, torch.uint8)
            if need_col:
                q_col_u8 = torch.empty((C, R_pad // 2), device=dev, dtype=torch.uint8)
                s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8)
            else:
                q_col_u8 = _w13_empty_sentinel(dev, torch.uint8)
                s_col_u8 = _w13_empty_sentinel(dev, torch.uint8)

            q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
            s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
            q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
            s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

            eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if any_sr else 0
            gpu_sr_on = bool(want_gpu_seed and seed_snap is not None)
            seed_buf = seed_snap if (gpu_sr_on and seed_snap is not None) else amax_slot
            slot_align_tag = (
                (amax_slot.data_ptr() & 15) == 0,
                (next_slot.data_ptr() & 15) == 0,
                (seed_buf.data_ptr() & 15) == 0,
            )

            q64_desc = _g_sm103._get_q64_tma_desc(dev)
            x_desc = TensorDescriptor.from_tensor(xc, [128, 128], _W13_LAY128_BF16)
            qr_desc = TensorDescriptor.from_tensor(q_row_u16, [128, 32], _W13_LAY32_U16) if need_row else TensorDescriptor.from_tensor(q_col_u16, [128, 32], _W13_LAY32_U16)
            qc_desc = TensorDescriptor.from_tensor(q_col_u16, [128, 32], _W13_LAY32_U16) if need_col else qr_desc

            if fm == 0:
                n_ctas = min(num_r_tiles * num_c_tiles, _w13_num_sms(dev) * 4)
                r_args = (
                    x_desc, qr_desc, qc_desc, q64_desc, amax_slot, next_slot, s_global, s_row_u32, s_col_u32,
                    R_pad, C, num_r_tiles, num_c_tiles, num_c_atoms, num_r_atoms, eff_seed_i, scale_mult, seed_buf,
                )
                ce_vals = (bool(use_sr), bool(need_row), bool(need_col), True, gpu_sr_on)
                kw = {
                    "USE_SR": bool(use_sr), "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
                    "TRACK_NEXT_AMAX": True, "USE_GPU_SEED": gpu_sr_on, "num_warps": 4, "maxnreg": 128,
                }
                ck_key = (
                    "w13_nv4_tmas48k", dev.index, bool(use_sr), bool(need_row), bool(need_col), slot_align_tag, gpu_sr_on,
                    _w13_int_spec_tag(R_pad), _w13_int_spec_tag(C),
                    _w13_int_spec_tag(num_r_tiles), _w13_int_spec_tag(num_c_tiles),
                    _w13_int_spec_tag(num_c_atoms), _w13_int_spec_tag(num_r_atoms),
                )
                aud_key = ("w13_nv4_tmas48k", dev.index, bool(use_sr), bool(need_row), bool(need_col), gpu_sr_on)
                _w13_fast_tma_launch(
                    _w13_nvfp4_tmastore_48k_kernel, ck_key, aud_key, (n_ctas,), r_args, ce_vals, kw, dev,
                    skip_align_indices=(4, 5, 17), skip_eq1_indices=(15,),
                )
            elif fm == 1:
                n_ctas = min(num_r_tiles * num_c_tiles, _w13_num_sms(dev) * 4)
                r_args = (
                    x_desc, x_desc, qr_desc, qc_desc, q64_desc, amax_slot, next_slot, s_global, s_global, s_global,
                    s_row_u32, s_col_u32, num_r_tiles, num_c_tiles, num_c_atoms, num_r_atoms, scale_mult, 1.0,
                )
                ce_vals = (bool(need_row), bool(need_col), False, True)
                kw = {
                    "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col), "SAVE_HPOS": False,
                    "TRACK_NEXT_AMAX": True, "num_warps": 4, "maxnreg": 128,
                }
                ck_key = (
                    "w13_nv4_r2_tmas48k", dev.index, bool(need_row), bool(need_col), slot_align_tag[:2],
                    _w13_int_spec_tag(num_r_tiles), _w13_int_spec_tag(num_c_tiles),
                    _w13_int_spec_tag(num_c_atoms), _w13_int_spec_tag(num_r_atoms),
                )
                aud_key = ("w13_nv4_r2_tmas48k", dev.index, bool(need_row), bool(need_col))
                _w13_fast_tma_launch(
                    _w13_nvfp4_relu2_fwd_tmastore_kernel, ck_key, aud_key, (n_ctas,), r_args, ce_vals, kw, dev,
                    skip_align_indices=(5, 6),
                )
            else:
                da_desc = TensorDescriptor.from_tensor(dac, [128, 128], _W13_LAY128_BF16)
                n_ctas = min(num_r_tiles * num_c_tiles, _w13_num_sms(dev) * 2)
                r_args = (
                    x_desc, da_desc, qr_desc, qc_desc, q64_desc, s_global, amax_slot, next_slot, s_global,
                    s_row_u32, s_col_u32, R_pad, C, num_r_tiles, num_c_tiles, num_c_atoms, num_r_atoms,
                    eff_seed_i, scale_mult, seed_buf,
                )
                ce_vals = (False, bool(use_sr), bool(need_row), bool(need_col), True, gpu_sr_on)
                kw = {
                    "IS_FP8_HPOS": False, "USE_SR": bool(use_sr), "NEED_ROW": bool(need_row),
                    "NEED_COL": bool(need_col), "TRACK_NEXT_AMAX": True, "USE_GPU_SEED": gpu_sr_on,
                    "num_warps": 4, "maxnreg": 128,
                }
                ck_key = (
                    "w13_nv4_fm2_tmas80k", dev.index, bool(use_sr), bool(need_row), bool(need_col), slot_align_tag,
                    gpu_sr_on,
                    _w13_int_spec_tag(R_pad), _w13_int_spec_tag(C),
                    _w13_int_spec_tag(num_r_tiles), _w13_int_spec_tag(num_c_tiles),
                    _w13_int_spec_tag(num_c_atoms), _w13_int_spec_tag(num_r_atoms),
                )
                aud_key = ("w13_nv4_fm2_tmas80k", dev.index, bool(use_sr), bool(need_row), bool(need_col), gpu_sr_on)
                _w13_fast_tma_launch(
                    _w13_nvfp4_dh_bwd_tmastore_kernel, ck_key, aud_key, (n_ctas,), r_args, ce_vals, kw, dev,
                    skip_align_indices=(6, 7, 19), skip_eq1_indices=(17,),
                )
            return (
                q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
                s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
                s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                s_global,
            )

        return _w13_launch_up_single_load_cuda(
            xc, dac, amax_slot, next_slot, scale_mult, fm, use_rht, use_sr, eff_seed,
            need_row, need_col, not suppress_ring_update,
            is_delayed=True, col_sr_on=col_sr_on, is_weight=(is_w and both_iw),
            seed_buf_override=seed_snap if want_gpu_seed else None,
        )

    # Pure PyTorch reference fallback (CPU or R == 0)
    if use_exact_path:
        q_row, s_row, q_col, s_col, s_global, post_max = _w13_nvfp4_pytorch_ref(
            xc, dac, fm, use_rht, use_sr, eff_seed, need_row, need_col,
            col_sr_on=col_sr_on, is_weight=is_w, rht_amax_mult=rht_exact_mult,
        )
        if (not force_exact_amax) and (not suppress_ring_update):
            amax_ring[s_idx, :5].clamp_min_(_so_nv4m._float_to_pos_i32(post_max))
            amax_ring[s_idx, 5] = 0
            if post_max > 0.0:
                _so_nv4m._mark_ring_site_seeded(amax_ring, s_idx)
        return q_row, s_row, q_col, s_col, s_global

    active_src = (
        rec_amax_snap
        if (suppress_ring_update and isinstance(rec_amax_snap, torch.Tensor))
        else amax_ring[s_idx, 4:5]
    )
    active_f32 = active_src.view(torch.float32).to(device=xc.device)
    s_glob_override = torch.where(
        active_f32 > 0.0,
        torch.clamp(active_f32 * (float(headroom) / NVFP4_MAX_PRODUCT), min=1e-12),
        torch.full_like(active_f32, 1.0 / 6.0),
    )
    q_row, s_row, q_col, s_col, s_global, post_max = _w13_nvfp4_pytorch_ref(
        xc, dac, fm, use_rht, use_sr, eff_seed, need_row, need_col,
        s_global_override=s_glob_override, col_sr_on=col_sr_on, is_weight=is_w,
    )
    if not suppress_ring_update:
        post_i32 = _so_nv4m._float_to_pos_i32(post_max)
        cur_nxt = int(amax_ring[s_idx, 5].item())
        if post_i32 > cur_nxt:
            amax_ring[s_idx, 5] = post_i32
    return q_row, s_row, q_col, s_col, s_global


@torch.library.custom_op("gb300_w13_sm103::draw_sr_seed_v1", mutates_args=())
def _w13_draw_sr_seed_op(any_sr: bool) -> torch.Tensor:
    s = (int(_so_nv4m._next_sr_seed()) & 0x7FFFFFFF) if bool(any_sr) else 0
    with torch.inference_mode(False):
        return torch.tensor([s], dtype=torch.int32, device="cpu")


@_w13_draw_sr_seed_op.register_fake
def _(any_sr: bool) -> torch.Tensor:
    return torch.empty((1,), dtype=torch.int32, device="cpu")


@torch.library.custom_op("gb300_w13_sm103::advance_gpu_sr_seed_if_capturing_v1", mutates_args=("seed_buf",))
def _w13_advance_gpu_sr_seed_if_capturing_op(seed_buf: torch.Tensor) -> None:
    if (
        seed_buf.is_cuda
        and seed_buf.numel() >= 1
        and _w13_is_capturing(seed_buf)
        and callable(getattr(_so_nv4m, "_advance_gpu_sr_seed", None))
    ):
        dev = _w13_norm_cuda_device(seed_buf.device)
        with torch.cuda.device(dev):
            _so_nv4m._advance_gpu_sr_seed(dev)


@_w13_advance_gpu_sr_seed_if_capturing_op.register_fake
def _(seed_buf: torch.Tensor) -> None:
    return None


if callable(_register_effectful_op) and _EffectType is not None:
    _register_effectful_op(torch.ops.gb300_w13_sm103.draw_sr_seed_v1.default, _EffectType.ORDERED)


@torch.library.custom_op("gb300_w13_sm103::capture_ring_handle_v1", mutates_args=())
def _w13_capture_ring_handle_op(amax_ring: torch.Tensor) -> torch.Tensor:
    if _g_sm103._gluon_is_fake_tensor(amax_ring):
        return torch.zeros((1,), dtype=torch.int64, device="cpu")
    _g_sm103._gluon_reconcile_preseeded_ring_once(amax_ring)
    h = _w13_register_ring_handle(amax_ring)
    return _g_sm103._gluon_make_handle_tensor(int(h))


@_w13_capture_ring_handle_op.register_fake
def _(amax_ring: torch.Tensor) -> torch.Tensor:
    return torch.zeros((1,), dtype=torch.int64, device="cpu")


@torch.library.custom_op("gb300_w13_sm103::begin_fwd_ring_v1", mutates_args=())
def _w13_begin_fwd_ring_op(
    ring_outer: torch.Tensor,
    h_t: torch.Tensor,
    do_rotate: bool,
    advance_gpu_sr: bool,
) -> torch.Tensor:
    with torch.inference_mode(False), torch.no_grad():
        if _g_sm103._gluon_is_fake_tensor(ring_outer):
            return torch.empty_like(ring_outer)
        h_val = _g_sm103._gluon_extract_handle_id(h_t) if not _g_sm103._gluon_is_fake_tensor(h_t) else 0
        live_ring = _w13_resolve_ring_handle(h_val) if h_val > 0 else None
        if live_ring is not None and not (
            _g_sm103._gluon_in_schema_check_mode()
            and live_ring.untyped_storage().data_ptr() == ring_outer.untyped_storage().data_ptr()
        ):
            _g_sm103._gluon_reconcile_preseeded_ring_once(live_ring)
            if bool(do_rotate):
                _g_sm103._rotate_amax_ring_only_sm103_v1(live_ring, bool(advance_gpu_sr))
            work_init = live_ring.detach().clone(memory_format=torch.contiguous_format)
            _g_sm103._gluon_copy_seeded_mask_between_rings(live_ring, work_init)
            return work_init
        _g_sm103._gluon_reconcile_preseeded_ring_once(ring_outer)
        work_init = ring_outer.detach().clone(memory_format=torch.contiguous_format)
        _g_sm103._gluon_copy_seeded_mask_between_rings(ring_outer, work_init)
        if bool(do_rotate):
            _g_sm103._rotate_amax_ring_only_sm103_v1(work_init, bool(advance_gpu_sr))
        return work_init


@_w13_begin_fwd_ring_op.register_fake
def _(
    ring_outer: torch.Tensor,
    h_t: torch.Tensor,
    do_rotate: bool,
    advance_gpu_sr: bool,
) -> torch.Tensor:
    return torch.empty_like(ring_outer)


@torch.library.custom_op("gb300_w13_sm103::snapshot_ring_v1", mutates_args=())
def _w13_snapshot_ring_op(amax_ring: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode(False), torch.no_grad():
        snap = amax_ring.detach().contiguous().clone()
        if (not _g_sm103._gluon_is_fake_tensor(amax_ring)) and amax_ring.ndim > 0 and amax_ring.shape[0] > 0:
            h_val = _g_sm103._gluon_extract_handle_id(h_t) if not _g_sm103._gluon_is_fake_tensor(h_t) else 0
            live_ring = _w13_resolve_ring_handle(h_val) if h_val > 0 else None
            n_l = (
                int(live_ring.shape[0])
                if (live_ring is not None and (not _g_sm103._gluon_is_fake_tensor(live_ring)) and live_ring.ndim > 0)
                else 0
            )
            snap_mask = sum(
                (1 << s_i)
                for s_i in range(int(amax_ring.shape[0]))
                if (
                    _so_nv4m._is_ring_site_seeded(amax_ring, s_i)
                    or (live_ring is not None and s_i < n_l and _so_nv4m._is_ring_site_seeded(live_ring, s_i))
                )
            )
            _W13_SNAP_SEEDED_MASK[snap.untyped_storage()] = int(snap_mask)
            if h_val > 0:
                if (
                    live_ring is not None
                    and (not _g_sm103._gluon_is_fake_tensor(live_ring))
                    and live_ring.shape == amax_ring.shape
                    and not (
                        _g_sm103._gluon_in_schema_check_mode()
                        and live_ring.untyped_storage().data_ptr() == amax_ring.untyped_storage().data_ptr()
                    )
                ):
                    live_ring.copy_(amax_ring)
                    _g_sm103._gluon_copy_seeded_mask_between_rings(amax_ring, live_ring)
                for st_t in (amax_ring, snap):
                    st = st_t.untyped_storage()
                    vkey = _g_sm103._gluon_make_ring_info(st_t)[1:6]
                    als_map = _W13_FUNC_RING_ALIAS.get(st)
                    if als_map is None:
                        als_map = {}
                        _W13_FUNC_RING_ALIAS[st] = als_map
                    als_map[vkey] = h_val
        return snap


@_w13_snapshot_ring_op.register_fake
def _(amax_ring: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
    return torch.empty(amax_ring.shape, dtype=amax_ring.dtype, device=amax_ring.device)


@torch.library.custom_op("gb300_w13_sm103::prepare_bwd_ring_work_v1", mutates_args=())
def _w13_prepare_bwd_ring_work_op(
    bwd_ring_snap: torch.Tensor,
    h_t: torch.Tensor,
    eager_seeded_mask: int = -1,
) -> torch.Tensor:
    return _impl_w13_prepare_bwd_ring_work(bwd_ring_snap, int(eager_seeded_mask), 0, h_t)


@_w13_prepare_bwd_ring_work_op.register_fake
def _(
    bwd_ring_snap: torch.Tensor,
    h_t: torch.Tensor,
    eager_seeded_mask: int = -1,
) -> torch.Tensor:
    return torch.empty_like(bwd_ring_snap, memory_format=torch.contiguous_format)


def _impl_w13_commit_bwd_ring(
    ring_handle: int,
    ring_before: torch.Tensor,
    ring_after: torch.Tensor,
    site_mask: int,
    eager_seeded_mask: int = -1,
) -> None:
    try:
        if _g_sm103._gluon_is_fake_tensor(ring_before) or _g_sm103._gluon_is_fake_tensor(ring_after):
            return
        live_ring = _w13_resolve_ring_handle(int(ring_handle))
        if live_ring is None or _g_sm103._gluon_is_fake_tensor(live_ring):
            return
        if _g_sm103._gluon_in_schema_check_mode() and (
            live_ring.untyped_storage().data_ptr() == ring_before.untyped_storage().data_ptr()
            or live_ring.untyped_storage().data_ptr() == ring_after.untyped_storage().data_ptr()
        ):
            return
        capturing = _w13_is_capturing(live_ring)
        low_mask = int(site_mask) & ((1 << 28) - 1)
        n_live = int(live_ring.shape[0])
        n_after = int(ring_after.shape[0])
        work_init_mask = _W13_WORK_SEEDED_MASK.get(ring_after.untyped_storage())
        with torch.inference_mode(False), torch.no_grad():
            bef_l = ring_before.to(device=live_ring.device) if ring_before.device != live_ring.device else ring_before
            aft_l = ring_after.to(device=live_ring.device) if ring_after.device != live_ring.device else ring_after
            m = low_mask
            while m:
                lsb = m & -m
                s = lsb.bit_length() - 1
                m ^= lsb
                if s < 0 or s >= n_live or s >= n_after:
                    continue
                live_seeded = _g_sm103._gluon_is_ring_site_seeded(live_ring, s)
                if work_init_mask is not None:
                    work_was_warm = bool((int(work_init_mask) >> s) & 1)
                elif int(eager_seeded_mask) >= 0:
                    work_was_warm = bool((int(eager_seeded_mask) >> s) & 1)
                elif capturing:
                    work_was_warm = live_seeded
                else:
                    work_was_warm = int(bef_l[s, 4].item()) > 0
                if live_seeded:
                    if work_was_warm:
                        s5_upd = torch.where(aft_l[s, 5:6] > 0, torch.maximum(live_ring[s, 5:6], aft_l[s, 5:6]), live_ring[s, 5:6])
                        live_ring[s, 5:6].copy_(s5_upd)
                    else:
                        live_ring[s, :5].copy_(torch.maximum(live_ring[s, :5], aft_l[s, :5]))
                else:
                    if work_was_warm:
                        s5_upd = torch.where(aft_l[s, 5:6] > 0, torch.maximum(live_ring[s, 5:6], aft_l[s, 5:6]), live_ring[s, 5:6])
                        live_ring[s, 5:6].copy_(s5_upd)
                    else:
                        live_ring[s, :5].copy_(torch.maximum(live_ring[s, :5], aft_l[s, :5]))
                        s5_upd = torch.where(aft_l[s, 5:6] > 0, torch.maximum(live_ring[s, 5:6], aft_l[s, 5:6]), live_ring[s, 5:6])
                        live_ring[s, 5:6].copy_(s5_upd)
                        if (not capturing) and (
                            _g_sm103._gluon_is_ring_site_seeded(ring_after, s) or int(live_ring[s, 4].item()) > 0
                        ):
                            _g_sm103._gluon_mark_ring_seeded_safe(live_ring, s)

            if (
                (not capturing)
                and bool(int(site_mask) & _W13_COMMIT_SEED_DQKV)
                and n_live > _so_nv4q.QKV_SITE_DQKV
                and all(
                    _g_sm103._gluon_is_ring_site_seeded(live_ring, s_d)
                    for s_d in (_so_nv4q.QKV_SITE_DQ, _so_nv4q.QKV_SITE_DK, _so_nv4q.QKV_SITE_DV)
                )
            ):
                dqkv_was_seeded = _g_sm103._gluon_is_ring_site_seeded(live_ring, _so_nv4q.QKV_SITE_DQKV)
                dqkv_comp = torch.maximum(
                    live_ring[_so_nv4q.QKV_SITE_DQ, :5],
                    torch.maximum(live_ring[_so_nv4q.QKV_SITE_DK, :5], live_ring[_so_nv4q.QKV_SITE_DV, :5]),
                )
                live_ring[_so_nv4q.QKV_SITE_DQKV, :5].copy_(
                    torch.maximum(live_ring[_so_nv4q.QKV_SITE_DQKV, :5], dqkv_comp)
                )
                if not dqkv_was_seeded:
                    live_ring[_so_nv4q.QKV_SITE_DQKV, 5:6].zero_()
                    _g_sm103._gluon_mark_ring_seeded_safe(live_ring, _so_nv4q.QKV_SITE_DQKV)

            if (
                (not capturing)
                and bool(int(site_mask) & _W13_COMMIT_SEED_WQKV)
                and n_live > _so_nv4q.QKV_SITE_WQKV
                and all(
                    _g_sm103._gluon_is_ring_site_seeded(live_ring, s_w)
                    for s_w in (_so_nv4q.QKV_SITE_WQ, _so_nv4q.QKV_SITE_WK, _so_nv4q.QKV_SITE_WV)
                )
            ):
                wqkv_was_seeded = _g_sm103._gluon_is_ring_site_seeded(live_ring, _so_nv4q.QKV_SITE_WQKV)
                wqkv_comp = torch.maximum(
                    live_ring[_so_nv4q.QKV_SITE_WQ, :5],
                    torch.maximum(live_ring[_so_nv4q.QKV_SITE_WK, :5], live_ring[_so_nv4q.QKV_SITE_WV, :5]),
                )
                live_ring[_so_nv4q.QKV_SITE_WQKV, :5].copy_(
                    torch.maximum(live_ring[_so_nv4q.QKV_SITE_WQKV, :5], wqkv_comp)
                )
                if not wqkv_was_seeded:
                    live_ring[_so_nv4q.QKV_SITE_WQKV, 5:6].zero_()
                    _g_sm103._gluon_mark_ring_seeded_safe(live_ring, _so_nv4q.QKV_SITE_WQKV)
    finally:
        if not _g_sm103._gluon_is_fake_tensor(ring_after):
            _W13_WORK_SEEDED_MASK.pop(ring_after.untyped_storage(), None)
            _g_sm103._gluon_clear_work_ring_seeded_cache(ring_after)


@torch.library.custom_op("gb300_w13_sm103::commit_bwd_ring_v1", mutates_args=())
def _w13_commit_bwd_ring_op(
    anchor_t: torch.Tensor,
    h_t: torch.Tensor,
    ring_before: torch.Tensor,
    ring_after: torch.Tensor,
    site_mask: int,
    eager_seeded_mask: int = -1,
) -> torch.Tensor:
    h_val = _g_sm103._gluon_extract_handle_id(h_t)
    _impl_w13_commit_bwd_ring(h_val, ring_before, ring_after, int(site_mask), int(eager_seeded_mask))
    with torch.inference_mode(False):
        return anchor_t.contiguous().clone()


@_w13_commit_bwd_ring_op.register_fake
def _(
    anchor_t: torch.Tensor,
    h_t: torch.Tensor,
    ring_before: torch.Tensor,
    ring_after: torch.Tensor,
    site_mask: int,
    eager_seeded_mask: int = -1,
) -> torch.Tensor:
    return torch.empty(anchor_t.shape, device=anchor_t.device, dtype=anchor_t.dtype)


if callable(_register_effectful_op) and _EffectType is not None:
    _register_effectful_op(torch.ops.gb300_w13_sm103.capture_ring_handle_v1.default, _EffectType.ORDERED)
    _register_effectful_op(torch.ops.gb300_w13_sm103.begin_fwd_ring_v1.default, _EffectType.ORDERED)
    _register_effectful_op(torch.ops.gb300_w13_sm103.snapshot_ring_v1.default, _EffectType.ORDERED)
    _register_effectful_op(torch.ops.gb300_w13_sm103.prepare_bwd_ring_work_v1.default, _EffectType.ORDERED)
    _register_effectful_op(torch.ops.gb300_w13_sm103.commit_bwd_ring_v1.default, _EffectType.ORDERED)


def _ac_w13_capture_ring_handle(amax_ring):
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_capture_ring_handle_op(amax_ring)


def _ac_w13_begin_fwd_ring(ring_outer, h_t, do_rotate, advance_gpu_sr):
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_begin_fwd_ring_op(ring_outer, h_t, do_rotate, advance_gpu_sr)


def _ac_w13_snapshot_ring(amax_ring, h_t):
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_snapshot_ring_op(amax_ring, h_t)


def _ac_w13_prepare_bwd_ring_work(bwd_ring_snap, h_t, eager_seeded_mask=-1):
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_prepare_bwd_ring_work_op(bwd_ring_snap, h_t, eager_seeded_mask)


def _ac_w13_commit_bwd_ring(anchor_t, h_t, ring_before, ring_after, site_mask, eager_seeded_mask=-1):
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_commit_bwd_ring_op(anchor_t, h_t, ring_before, ring_after, site_mask, eager_seeded_mask)


_W13_AUTOCAST_LIB.impl("capture_ring_handle_v1", _ac_w13_capture_ring_handle, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("begin_fwd_ring_v1", _ac_w13_begin_fwd_ring, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("snapshot_ring_v1", _ac_w13_snapshot_ring, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("prepare_bwd_ring_work_v1", _ac_w13_prepare_bwd_ring_work, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("commit_bwd_ring_v1", _ac_w13_commit_bwd_ring, "AutocastCUDA")


def _w13_exec_capture_ring_handle(amax_ring: torch.Tensor | None, use_ring: bool) -> tuple[int, torch.Tensor, int]:
    """Capture a weakref handle + eager seeded-site mask BEFORE any forward ring mutation (#1694-2a, #1882-2b)."""
    cpu_empty = _w13_empty_sentinel(torch.device("cpu"), torch.int64)
    if (not use_ring) or amax_ring is None:
        return 0, cpu_empty, 0
    if (not _g_sm103._gluon_is_tracing_or_compiling()) and (not _g_sm103._gluon_is_fake_tensor(amax_ring)):
        _g_sm103._gluon_reconcile_preseeded_ring_once(amax_ring)
        h_int = _w13_register_ring_handle(amax_ring)
        seeded_mask = int(_so_nv4m._RING_SEEDED_MASK.get(_so_nv4m._ring_key(amax_ring), 0))
        return h_int, cpu_empty, seeded_mask
    return 0, _w13_capture_ring_handle_op(amax_ring), -1


def _w13_exec_snapshot_ring(
    amax_ring: torch.Tensor | None,
    use_ring: bool,
    h_int: int,
    h_t: torch.Tensor,
    eager_seeded_mask: int,
    ref_dev: torch.device,
) -> tuple[torch.Tensor, int]:
    """Snapshot `(amax_ring, eager_seeded_mask)` AFTER forward quantizers:
    - Under `torch.compile`, uses an opaque custom op so AOTAutograd never folds the clone back into `amax_ring` (#1694-2a).
    - Under eager activation checkpointing, records Pass-1's `(snap, mask)` on the checkpoint tape and replays it on
      Pass 2+ so downstream backwards mutating `amax_ring` before an upstream block recomputes never perturb it (#1524-3)."""
    if (not use_ring) or amax_ring is None:
        return _w13_empty_sentinel(ref_dev, torch.int32), 0
    if h_int > 0 and (not _g_sm103._gluon_is_tracing_or_compiling()) and (not _g_sm103._gluon_is_fake_tensor(amax_ring)):
        cur_mask = int(_so_nv4m._RING_SEEDED_MASK.get(_so_nv4m._ring_key(amax_ring), eager_seeded_mask))
        ckpt_stack = _w13_active_ckpt_stack()
        if ckpt_stack:
            def _make_bwd_snap(_recomp_fb: bool) -> tuple[torch.Tensor, int]:
                with torch.inference_mode(False):
                    return amax_ring.detach().clone(memory_format=torch.contiguous_format), cur_mask

            (rec_snap, rec_mask), _ = _w13_ckpt_tape_step_stack(ckpt_stack, ("bwd_ring_snap", int(h_int)), _make_bwd_snap)
            with torch.inference_mode(False):
                return rec_snap.detach().clone(memory_format=torch.contiguous_format), int(rec_mask)
        with torch.inference_mode(False):
            return amax_ring.detach().clone(memory_format=torch.contiguous_format), cur_mask
    return _w13_snapshot_ring_op(amax_ring, h_t), int(eager_seeded_mask)


def _w13_exec_commit_bwd_ring_grads(
    grads: list[torch.Tensor | None],
    h_int: int,
    h_t: torch.Tensor,
    ring_before: torch.Tensor,
    ring_after: torch.Tensor,
    site_mask: int,
    eager_seeded_mask: int,
) -> None:
    """Publish backward `slot 5` / cold-seed updates to the live `amax_ring` (`0` host syncs in CG, ordered in AOT)."""
    if int(site_mask) == 0:
        if not _g_sm103._gluon_is_fake_tensor(ring_after):
            _W13_WORK_SEEDED_MASK.pop(ring_after.untyped_storage(), None)
            _g_sm103._gluon_clear_work_ring_seeded_cache(ring_after)
        return
    if h_int > 0 and (not _g_sm103._gluon_is_tracing_or_compiling()) and (not _g_sm103._gluon_is_fake_tensor(ring_after)):
        _impl_w13_commit_bwd_ring(h_int, ring_before, ring_after, int(site_mask), int(eager_seeded_mask))
        return
    eff_h_t = h_t if h_t.numel() > 0 else _g_sm103._gluon_make_handle_tensor(int(h_int))
    for idx_g, g in enumerate(grads):
        if g is not None:
            orig_sh = g.shape
            g_committed = _w13_commit_bwd_ring_op(
                g.contiguous(), eff_h_t, ring_before, ring_after, int(site_mask), int(eager_seeded_mask)
            )
            grads[idx_g] = g_committed.view(orig_sh)
            return
    _ = _w13_commit_bwd_ring_op(ring_after.narrow(0, 0, 0), eff_h_t, ring_before, ring_after, int(site_mask), int(eager_seeded_mask))


@torch.library.custom_op(
    "gb300_w13_sm103::nvfp4_quant_dual_auto_sr_v1",
    mutates_args=(),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _w13_nvfp4_quant_dual_auto_sr_op(
    x: torch.Tensor,
    aux: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
    sr_seed_t: torch.Tensor | None = None,
    gpu_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_w13_nvfp4_quant_dual_auto_sr(
        x, aux, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight, sr_seed_t, gpu_seed_buf
    )


@_w13_nvfp4_quant_dual_auto_sr_op.register_fake
def _(
    x: torch.Tensor,
    aux: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
    sr_seed_t: torch.Tensor | None = None,
    gpu_seed_buf: torch.Tensor | None = None,
):
    fm = int(act_mode)
    if fm not in (0, 1, 2):
        raise ValueError(f"Expected act_mode in (0, 1, 2), got {fm}")
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    if fm == 2:
        _w13_validate_da(aux, x)
    R, C = x.shape[0], x.shape[1]
    if need_row and (C % 64 != 0):
        raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C}")
    if need_col and (C % 16 != 0):
        raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C}")
    dev = x.device
    if not need_row and not need_col:
        return (
            torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((1,), device=dev, dtype=torch.float32),
        )
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    nr = _ceil_div(R_pad, 128)
    nc = _ceil_div(C, 128)
    nca = _ceil_div(C, 64)
    nra = R_pad // 64 if need_col else 0
    return (
        torch.empty((R_pad, C // 2) if need_row else (0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty((nr * 128, nca * 4) if need_row else (0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((C, R_pad // 2) if need_col else (0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty((nc * 128, nra * 4) if need_col else (0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((1,), device=dev, dtype=torch.float32),
    )


@torch.library.custom_op(
    "gb300_w13_sm103::nvfp4_quant_delayed_v1",
    mutates_args=("amax_ring",),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _w13_nvfp4_quant_delayed_op(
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
    use_gluon_v2: bool = False,
    use_sr_col: bool = False,
    is_weight: bool = False,
    sr_seed_t: torch.Tensor | None = None,
    gpu_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _g_sm103._gluon_recover_autofunc_seeded_mask(amax_ring, _W13_WORK_SEEDED_MASK)
    return _impl_w13_nvfp4_quant_delayed(
        x, da, amax_ring, site_idx, headroom, fuse_mode, use_rht, use_sr, auto_sr, sr_seed,
        need_row, need_col, force_exact_amax, use_gluon_v2, use_sr_col, is_weight, sr_seed_t, gpu_seed_buf,
    )


@_w13_nvfp4_quant_delayed_op.register_fake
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
    use_gluon_v2: bool = False,
    use_sr_col: bool = False,
    is_weight: bool = False,
    sr_seed_t: torch.Tensor | None = None,
    gpu_seed_buf: torch.Tensor | None = None,
):
    fm = int(fuse_mode)
    if fm not in (0, 1, 2):
        raise ValueError(f"Expected fuse_mode in (0, 1, 2), got {fm}")
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    _w13_validate_amax_ring(amax_ring, int(site_idx), dev=x.device)
    if fm == 2:
        _w13_validate_da(da, x)
    R, C = x.shape[0], x.shape[1]
    if need_row and (C % 64 != 0):
        raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C}")
    if need_col and (C % 16 != 0):
        raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C}")
    dev = x.device
    if not need_row and not need_col:
        return (
            torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((1,), device=dev, dtype=torch.float32),
        )
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    nr = _ceil_div(R_pad, 128)
    nc = _ceil_div(C, 128)
    nca = _ceil_div(C, 64)
    nra = R_pad // 64 if need_col else 0
    return (
        torch.empty((R_pad, C // 2) if need_row else (0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty((nr * 128, nca * 4) if need_row else (0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((C, R_pad // 2) if need_col else (0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty((nc * 128, nra * 4) if need_col else (0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((1,), device=dev, dtype=torch.float32),
    )


def _w13_exec_nvfp4_quant_dual_auto_sr(
    x: torch.Tensor,
    aux: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    *,
    use_sr_col: bool = False,
    is_weight: bool = False,
    _compile_adv_gpu_mode: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _w13_use_eager_fastpath(x):
        return _impl_w13_nvfp4_quant_dual_auto_sr(
            x, aux, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight
        )
    any_sr = (bool(use_sr) or bool(use_sr_col and need_col)) and bool(need_row or need_col)
    seed_t: torch.Tensor | None = None
    if _g_sm103._gluon_is_tracing_or_compiling() and (any_sr or int(_compile_adv_gpu_mode) != 0):
        seed_t = _g_sm103._gluon_compiled_draw_seed(
            x, None, 0, False, True, any_sr, True, 0, bool(any_sr and x.is_cuda), int(_compile_adv_gpu_mode)
        )
    return _w13_nvfp4_quant_dual_auto_sr_op(
        x, aux, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight, seed_t, None
    )


def _w13_exec_nvfp4_quant_delayed_fast(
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
    *,
    use_gluon_v2: bool = False,
    use_sr_col: bool = False,
    is_weight: bool = False,
    _compile_adv_gpu_mode: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _w13_use_eager_fastpath(x):
        return _impl_w13_nvfp4_quant_delayed(
            x, da, amax_ring, site_idx, headroom, fuse_mode, use_rht, use_sr, auto_sr, sr_seed,
            need_row, need_col, force_exact_amax, use_gluon_v2, use_sr_col, is_weight,
        )
    any_sr = (bool(use_sr) or bool(use_sr_col and need_col)) and bool(need_row or need_col)
    seed_t: torch.Tensor | None = None
    if _g_sm103._gluon_is_tracing_or_compiling():
        seed_t = _g_sm103._gluon_compiled_draw_seed(
            x, amax_ring, int(site_idx), True, bool(force_exact_amax),
            any_sr, bool(auto_sr), int(sr_seed), bool(any_sr and auto_sr and x.is_cuda), int(_compile_adv_gpu_mode),
        )
    return _w13_nvfp4_quant_delayed_op(
        x, da, amax_ring, site_idx, headroom, fuse_mode, use_rht, use_sr, auto_sr, sr_seed,
        need_row, need_col, force_exact_amax, use_gluon_v2, use_sr_col, is_weight, seed_t, None,
    )


def _w13_exec_opt2_relu2_fwd_tmastore(
    h_pre: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom_a: float,
    headroom_hpos: float,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    save_hpos: bool,
    force_exact_amax: bool,
    use_sr_col: bool = False,
):
    """`64 KiB` (`3xSM`) `64B` TMA-Store Opt-2 `ReLU^2` + FP8 `h_pos` Save FWD (`1.31x-1.33x`, `100%` bit-exact!)."""
    s_idx = int(site_idx)
    _w13_validate_amax_ring(amax_ring, s_idx, dev=h_pre.device)
    col_sr_on = bool(use_sr_col and need_col)
    if (
        _g_sm103._gluon_is_tracing_or_compiling()
        or isinstance(h_pre, torch._subclasses.FakeTensor)
        or isinstance(amax_ring, torch._subclasses.FakeTensor)
    ):
        return _opt2._exec_opt2_relu2_save_fp8_hpos(
            h_pre, amax_ring, s_idx, headroom_a, headroom_hpos,
            use_rht, need_row, need_col, save_hpos, bool(force_exact_amax),
            **_w13_up_sr_col_kw(col_sr_on),
        )
    seeded_now = _g_sm103._gluon_is_ring_site_seeded(amax_ring, s_idx)
    want_exact_p1 = bool(force_exact_amax) or (not seeded_now)
    is_recomp = False
    use_exact_path = want_exact_p1
    rec_amax_snap: torch.Tensor | None = None
    if (need_row or need_col) and (not torch.compiler.is_compiling()) and bool(_w13_active_ckpt_stack()):
        amax_snap_p1 = None if want_exact_p1 else amax_ring[s_idx, 4:5].clone()
        _, _, is_recomp, use_exact_path, rec_amax_snap = _w13_ckpt_draw_or_replay(
            False,
            False,
            0,
            None,
            was_exact=want_exact_p1,
            extra_state=amax_snap_p1,
            amax_ring=amax_ring,
            s_idx=s_idx,
            site_tag=("opt2_relu2_fwd", s_idx),
        )
    else:
        is_recomp = _w13_is_checkpoint_recomputing()
    if (
        _w13_use_eager_fastpath(h_pre)
        and (not use_exact_path)
        and (not col_sr_on)
        and h_pre.ndim == 2
        and _w13_can_use_nvfp4_tmastore(h_pre, int(h_pre.shape[0]), int(h_pre.shape[1]), use_rht)
        and seeded_now
        and (need_row or need_col)
    ):
        R, C = int(h_pre.shape[0]), int(h_pre.shape[1])
        dev = h_pre.device
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        nr, nc = _ceil_div(R_pad, 128), _ceil_div(C, 128)
        nca, nra = _ceil_div(C, 64), (R_pad // 64 if need_col else 1)

        s_a = torch.empty((1,), device=dev, dtype=torch.float32)
        s_h = torch.empty((1,), device=dev, dtype=torch.float32) if save_hpos else _w13_empty_sentinel(dev, torch.float32)
        hpos = torch.empty((R, C), device=dev, dtype=torch.float8_e4m3fn) if save_hpos else _w13_empty_sentinel(dev, torch.float8_e4m3fn)
        if need_row:
            q_row_u8 = torch.empty((R_pad, C // 2), device=dev, dtype=torch.uint8)
            s_row_u8 = torch.empty((nr * 128, nca * 4), device=dev, dtype=torch.uint8)
        else:
            q_row_u8 = _w13_empty_sentinel(dev, torch.uint8)
            s_row_u8 = _w13_empty_sentinel(dev, torch.uint8)
        if need_col:
            q_col_u8 = torch.empty((C, R_pad // 2), device=dev, dtype=torch.uint8)
            s_col_u8 = torch.empty((nc * 128, nra * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_u8 = _w13_empty_sentinel(dev, torch.uint8)
            s_col_u8 = _w13_empty_sentinel(dev, torch.uint8)

        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

        track_next = not bool(is_recomp)
        amax_slot = (
            rec_amax_snap
            if (bool(is_recomp) and isinstance(rec_amax_snap, torch.Tensor))
            else amax_ring[s_idx, 4:5]
        )
        next_slot = amax_ring[s_idx, 5:6]
        slot_align_tag = ((amax_slot.data_ptr() & 15) == 0, (next_slot.data_ptr() & 15) == 0)

        h_desc = TensorDescriptor.from_tensor(h_pre, [128, 128], _W13_LAY128_BF16)
        hp_desc = TensorDescriptor.from_tensor(hpos, [128, 128], _W13_LAY128_FP8) if save_hpos else h_desc
        qr_desc = TensorDescriptor.from_tensor(q_row_u16, [128, 32], _W13_LAY32_U16) if need_row else TensorDescriptor.from_tensor(q_col_u16, [128, 32], _W13_LAY32_U16)
        qc_desc = TensorDescriptor.from_tensor(q_col_u16, [128, 32], _W13_LAY32_U16) if need_col else qr_desc
        q64_desc = _g_sm103._get_q64_tma_desc(dev)

        mult = 3 if save_hpos else 4
        n_ctas = min(nr * nc, _w13_num_sms(dev) * mult)
        hmax = h_pre.amax() if save_hpos else h_pre
        r_args = (
            h_desc, hp_desc, qr_desc, qc_desc, q64_desc, amax_slot, next_slot,
            s_a, s_h if save_hpos else s_a, hmax, s_row_u32, s_col_u32,
            nr, nc, nca, nra, float(headroom_a) / NVFP4_MAX_PRODUCT, float(headroom_hpos) / FP8_E4M3_MAX,
        )
        ce_vals = (bool(need_row), bool(need_col), bool(save_hpos), track_next)
        kw = {
            "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col), "SAVE_HPOS": bool(save_hpos),
            "TRACK_NEXT_AMAX": track_next, "num_warps": 4, "maxnreg": 128,
        }
        ck_key = (
            "w13_opt2_fwd_tmas64k", dev.index, bool(need_row), bool(need_col), bool(save_hpos), track_next, slot_align_tag,
            _w13_int_spec_tag(nr), _w13_int_spec_tag(nc), _w13_int_spec_tag(nca), _w13_int_spec_tag(nra),
        )
        aud_key = ("w13_opt2_fwd_tmas64k", dev.index, bool(need_row), bool(need_col), bool(save_hpos), track_next)
        _w13_fast_tma_launch(
            _w13_nvfp4_relu2_fwd_tmastore_kernel, ck_key, aud_key, (n_ctas,), r_args, ce_vals, kw, dev,
            skip_align_indices=(5, 6),
        )
        return (
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_a,
            hpos,
            s_h,
        )

    ring_fb = amax_ring
    s_fb = s_idx
    if bool(is_recomp) and (not use_exact_path) and isinstance(rec_amax_snap, torch.Tensor):
        ring_fb = torch.zeros((max(s_idx + 1, int(amax_ring.shape[0])), _so_nv4m.NVFP4_RING_SLOTS), device=amax_ring.device, dtype=torch.int32)
        ring_fb[s_idx, :5].copy_(rec_amax_snap.expand(5))
        _so_nv4m._mark_ring_site_seeded(ring_fb, s_idx)
    try:
        return _opt2._exec_opt2_relu2_save_fp8_hpos(
            h_pre, ring_fb, s_fb, headroom_a, headroom_hpos, use_rht, need_row, need_col, save_hpos,
            bool(force_exact_amax or (is_recomp and use_exact_path)),
            **_w13_up_sr_col_kw(col_sr_on),
        )
    finally:
        if ring_fb is not amax_ring and (not isinstance(ring_fb, torch._subclasses.FakeTensor)):
            _so_nv4m._RING_SEEDED_MASK.pop(_so_nv4m._ring_key(ring_fb), None)


def _w13_exec_opt2_dh_bwd_tmastore(
    hpos_fp8: torch.Tensor,
    s_hpos: torch.Tensor,
    da: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
):
    """`64 KiB` (`3xSM`) `64B` TMA-Store Opt-2 `dh` BWD (`1.16x-1.17x`, `100%` bit-exact!)."""
    s_idx = int(site_idx)
    _w13_validate_amax_ring(amax_ring, s_idx, dev=da.device)
    _w13_validate_da(da, hpos_fp8)
    if (
        _w13_use_eager_fastpath(da)
        and (not force_exact_amax)
        and hpos_fp8.ndim == 2
        and hpos_fp8.dtype == torch.float8_e4m3fn
        and hpos_fp8.is_contiguous()
        and ((hpos_fp8.data_ptr() & 15) == 0)
        and _w13_can_use_nvfp4_tmastore(da, int(da.shape[0]), int(da.shape[1]), use_rht)
        and _g_sm103._gluon_is_ring_site_seeded(amax_ring, s_idx)
        and (need_row or need_col)
    ):
        R, C = int(da.shape[0]), int(da.shape[1])
        dev = da.device
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        nr, nc = _ceil_div(R_pad, 128), _ceil_div(C, 128)
        nca, nra = _ceil_div(C, 64), (R_pad // 64 if need_col else 1)

        s_glob = torch.empty((1,), device=dev, dtype=torch.float32)
        if need_row:
            q_row_u8 = torch.empty((R_pad, C // 2), device=dev, dtype=torch.uint8)
            s_row_u8 = torch.empty((nr * 128, nca * 4), device=dev, dtype=torch.uint8)
        else:
            q_row_u8 = _w13_empty_sentinel(dev, torch.uint8)
            s_row_u8 = _w13_empty_sentinel(dev, torch.uint8)
        if need_col:
            q_col_u8 = torch.empty((C, R_pad // 2), device=dev, dtype=torch.uint8)
            s_col_u8 = torch.empty((nc * 128, nra * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_u8 = _w13_empty_sentinel(dev, torch.uint8)
            s_col_u8 = _w13_empty_sentinel(dev, torch.uint8)

        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

        eff_seed = _so_nv4m._next_sr_seed() if (use_sr and auto_sr) else int(sr_seed)
        eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if use_sr else 0
        amax_slot = amax_ring[s_idx, 4:5]
        next_slot = amax_ring[s_idx, 5:6]
        gpu_buf = _w13_up_gpu_sr_seed_buf(dev) if (use_sr and auto_sr) else None
        gpu_sr_on = gpu_buf is not None
        seed_buf = gpu_buf if gpu_sr_on else amax_slot
        s_hpos_c = s_hpos.resolve_neg().resolve_conj().to(device=dev, dtype=torch.float32).contiguous()
        slot_align_tag = (
            (s_hpos_c.data_ptr() & 15) == 0,
            (amax_slot.data_ptr() & 15) == 0,
            (next_slot.data_ptr() & 15) == 0,
            (seed_buf.data_ptr() & 15) == 0,
        )

        hp_desc = TensorDescriptor.from_tensor(hpos_fp8, [128, 128], _W13_LAY128_FP8)
        da_desc = TensorDescriptor.from_tensor(da, [128, 128], _W13_LAY128_BF16)
        qr_desc = TensorDescriptor.from_tensor(q_row_u16, [128, 32], _W13_LAY32_U16) if need_row else TensorDescriptor.from_tensor(q_col_u16, [128, 32], _W13_LAY32_U16)
        qc_desc = TensorDescriptor.from_tensor(q_col_u16, [128, 32], _W13_LAY32_U16) if need_col else qr_desc
        q64_desc = _g_sm103._get_q64_tma_desc(dev)

        n_ctas = min(nr * nc, _w13_num_sms(dev) * 3)
        r_args = (
            hp_desc, da_desc, qr_desc, qc_desc, q64_desc, s_hpos_c, amax_slot, next_slot, s_glob,
            s_row_u32, s_col_u32, R_pad, C, nr, nc, nca, nra, eff_seed_i, float(headroom) / NVFP4_MAX_PRODUCT,
            seed_buf,
        )
        ce_vals = (True, bool(use_sr), bool(need_row), bool(need_col), True, gpu_sr_on)
        kw = {
            "IS_FP8_HPOS": True, "USE_SR": bool(use_sr), "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col), "TRACK_NEXT_AMAX": True, "USE_GPU_SEED": gpu_sr_on,
            "num_warps": 4, "maxnreg": 128,
        }
        ck_key = (
            "w13_opt2_bwd_tmas64k", dev.index, bool(use_sr), bool(need_row), bool(need_col), slot_align_tag, gpu_sr_on,
            _w13_int_spec_tag(R_pad), _w13_int_spec_tag(C),
            _w13_int_spec_tag(nr), _w13_int_spec_tag(nc), _w13_int_spec_tag(nca), _w13_int_spec_tag(nra),
        )
        aud_key = ("w13_opt2_bwd_tmas64k", dev.index, bool(use_sr), bool(need_row), bool(need_col), gpu_sr_on)
        _w13_fast_tma_launch(
            _w13_nvfp4_dh_bwd_tmastore_kernel, ck_key, aud_key, (n_ctas,), r_args, ce_vals, kw, dev,
            skip_align_indices=(5, 6, 7, 19), skip_eq1_indices=(17,),
        )
        return (
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_glob,
        )

    return _opt2._exec_opt2_dh_fp8_hpos(
        hpos_fp8, s_hpos, da, amax_ring, s_idx, headroom, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax
    )


def _impl_w13_nvfp4_batched3_delayed(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    pack_mode: int,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
    use_gluon_v2: bool = False,
    use_sr_col: bool = False,
    sr_seed_t: torch.Tensor | None = None,
    gpu_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`48 KiB` (`4xSM`) `64B` TMA-Store Batched-3 `dq/dk/dv` + `0`-spill `nw_b3` Triton `pm==0/1` + `_CheckpointFrame` replay."""
    pm = int(pack_mode)
    if pm not in (0, 1):
        raise ValueError(f"Expected pack_mode in (0, 1), got {pm}")
    if x0.ndim != 2 or tuple(x1.shape) != tuple(x0.shape) or tuple(x2.shape) != tuple(x0.shape):
        raise ValueError(f"Expected 3 identical 2D shapes, got {tuple(x0.shape)}, {tuple(x1.shape)}, {tuple(x2.shape)}")
    if x1.device != x0.device or x2.device != x0.device:
        raise ValueError(f"Expected matching devices, got {x0.device}, {x1.device}, {x2.device}")
    s_idx = int(site_idx)
    _w13_validate_amax_ring(amax_ring, s_idx, dev=x0.device)
    R, C = int(x0.shape[0]), int(x0.shape[1])
    if pm == 0 and (R % 128 != 0 or C % 64 != 0):
        raise ValueError(f"pack_mode=0 requires R % 128 == 0 and C % 64 == 0, got {(R, C)}")
    if pm == 1 and (C % 128 != 0):
        raise ValueError(f"pack_mode=1 requires C % 128 == 0, got {(R, C)}")

    is_w = pm == 0
    if is_w:
        target_dtype = torch.promote_types(torch.promote_types(x0.dtype, x1.dtype), x2.dtype)
    elif x0.dtype == torch.float64 or x1.dtype == torch.float64 or x2.dtype == torch.float64:
        target_dtype = torch.float64
    elif (
        x0.is_cuda
        and torch.is_autocast_enabled("cuda")
        and x0.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x1.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x2.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        target_dtype = torch.get_autocast_dtype("cuda")
    else:
        target_dtype = torch.promote_types(torch.promote_types(x0.dtype, x1.dtype), x2.dtype)
    b3_kernel = getattr(_so_nv4q, "_wave7_nvfp4_batched3_128x128_kernel", None)
    b3_has_gpu_seed = bool(b3_kernel is not None and _w13_callable_has_arg(b3_kernel, "sr_seed_ptr"))

    if force_exact_amax:
        # #981-3 + #1524-5: exact joint amax of x0/x1/x2 (after BF16 rounding when pm==0 & FP32) -> private 1-row scratch
        # ring (caller's ring and seeded-mask untouched).
        parts = []
        round_f32_w = is_w and ((not x0.is_cuda) or b3_has_gpu_seed or W13_FORCE_LEGACY_IS_WEIGHT_BF16)
        for t in (x0, x1, x2):
            tc = t.to(dtype=torch.bfloat16) if (round_f32_w and t.dtype == torch.float32) else (
                t.to(dtype=target_dtype) if t.dtype != target_dtype else t
            )
            parts.append(tc.abs().amax().float() if tc.numel() > 0 else tc.new_zeros((), dtype=torch.float32))
        amax = torch.stack(parts).amax()
        amax = torch.where(torch.isfinite(amax), amax, torch.zeros_like(amax))
        scratch = torch.zeros((1, _so_nv4m.NVFP4_RING_SLOTS), device=x0.device, dtype=torch.int32)
        scratch[0, 4:5].copy_(amax.reshape(1).view(torch.int32))
        _g_sm103._gluon_mark_ring_seeded_safe(scratch, 0)
        rht_mult = _W13_EXACT_RHT_MULT if use_rht else 1.0
        try:
            return _impl_w13_nvfp4_batched3_delayed(
                x0, x1, x2, scratch, 0, rht_mult, pm,
                use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, False,
                use_gluon_v2=use_gluon_v2, use_sr_col=use_sr_col, sr_seed_t=sr_seed_t, gpu_seed_buf=gpu_seed_buf,
            )
        finally:
            _so_nv4m._RING_SEEDED_MASK.pop(_so_nv4m._ring_key(scratch), None)

    def _prep_b3(t: torch.Tensor) -> torch.Tensor:
        tc = t.to(dtype=target_dtype) if t.dtype != target_dtype else t
        # #1524-5: `b6a1e0c` `_wave7_nvfp4_batched3_128x128_kernel` (has `sr_seed_ptr`) rounds FP32 -> BF16 when
        # `PACK_MODE == 0` in-kernel; `bb0530a` (no `sr_seed_ptr`) and CPU fallback need explicit BF16 conversion.
        if is_w and tc.dtype == torch.float32 and (
            (not tc.is_cuda) or ((not b3_has_gpu_seed) and W13_FORCE_LEGACY_IS_WEIGHT_BF16)
        ):
            tc = tc.to(dtype=torch.bfloat16)
        return _w13_contig_16b(tc)

    c0 = _prep_b3(x0)
    c1 = _prep_b3(x1)
    c2 = _prep_b3(x2)

    col_sr_on = bool(use_sr_col and need_col)
    any_sr = bool(use_sr) or col_sr_on
    want_gpu_seed = bool(any_sr and auto_sr and c0.is_cuda and _w13_is_capturing(c0))
    amax_snap_p1 = amax_ring[s_idx, 4:5].clone()
    if sr_seed_t is not None:
        if sr_seed_t.numel() >= 3:
            eff_seed, seed_snap, is_recomp, _, rec_amax_snap, _ = _g_sm103._gluon_consume_compiled_seed_buf(
                sr_seed_t, any_sr=bool(any_sr and auto_sr), fallback_was_exact=False
            )
            if not (any_sr and auto_sr):
                eff_seed = int(sr_seed)
            want_gpu_seed = bool(seed_snap is not None and _w13_is_capturing(c0))
        else:
            eff_seed = int(sr_seed_t.item()) if (any_sr and auto_sr) else int(sr_seed)
            seed_snap = (
                gpu_seed_buf
                if (want_gpu_seed and gpu_seed_buf is not None)
                else (_w13_up_gpu_sr_seed_buf(c0.device) if want_gpu_seed else None)
            )
            is_recomp = False
            rec_amax_snap = None
    else:
        eff_seed, seed_snap, is_recomp, _, rec_amax_snap = _w13_ckpt_draw_or_replay(
            any_sr,
            bool(auto_sr),
            int(sr_seed),
            c0.device if want_gpu_seed else None,
            was_exact=False,
            extra_state=amax_snap_p1,
            amax_ring=amax_ring,
            s_idx=s_idx,
            site_tag=("batched3", s_idx, pm),
        )
        if want_gpu_seed and gpu_seed_buf is not None and seed_snap is None:
            seed_snap = gpu_seed_buf
    track_next_amax = not bool(is_recomp)
    if (not track_next_amax) and isinstance(rec_amax_snap, torch.Tensor):
        ring_eff = torch.zeros((1, _so_nv4m.NVFP4_RING_SLOTS), device=c0.device, dtype=torch.int32)
        ring_eff[0, 4:5].copy_(rec_amax_snap)
        s_eff = 0
    else:
        ring_eff = amax_ring
        s_eff = s_idx

    if _HAS_TRITON and c0.is_cuda and R > 0 and C > 0 and (need_row or need_col):
        dev = c0.device
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        nr, nc = _ceil_div(R_pad, 128), _ceil_div(C, 128)
        nca, nra = _ceil_div(C, 64), (R_pad // 64 if need_col else 1)

        s_glob = torch.empty((1,), device=dev, dtype=torch.float32)
        if need_row:
            if pm == 0:
                q_row_u8 = torch.empty((3, R_pad, C // 2), device=dev, dtype=torch.uint8)
                s_row_u8 = torch.empty((3, nr * 128, nca * 4), device=dev, dtype=torch.uint8)
            else:
                q_row_u8 = torch.empty((R_pad, (3 * C) // 2), device=dev, dtype=torch.uint8)
                s_row_u8 = torch.empty((nr * 128, (3 * nca) * 4), device=dev, dtype=torch.uint8)
        else:
            q_row_u8 = _w13_empty_sentinel(dev, torch.uint8)
            s_row_u8 = _w13_empty_sentinel(dev, torch.uint8)

        if need_col:
            if pm == 0:
                q_col_u8 = torch.empty((C, (3 * R_pad) // 2), device=dev, dtype=torch.uint8)
                s_col_u8 = torch.empty((nc * 128, (3 * nra) * 4), device=dev, dtype=torch.uint8)
            else:
                q_col_u8 = torch.empty((3 * C, R_pad // 2), device=dev, dtype=torch.uint8)
                s_col_u8 = torch.empty(((3 * nc) * 128, nra * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_u8 = _w13_empty_sentinel(dev, torch.uint8)
            s_col_u8 = _w13_empty_sentinel(dev, torch.uint8)

        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

        eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if any_sr else 0
        tma_gpu_sr_on = bool(want_gpu_seed and seed_snap is not None)
        up_gpu_sr_on = bool(tma_gpu_sr_on and b3_has_gpu_seed)

        if (
            pm == 1
            and (bool(use_sr) or not col_sr_on)
            and track_next_amax
            and _w13_can_use_nvfp4_tmastore(c0, R, C, use_rht)
            and _w13_can_use_nvfp4_tmastore(c1, R, C, use_rht)
            and _w13_can_use_nvfp4_tmastore(c2, R, C, use_rht)
            and _g_sm103._gluon_is_ring_site_seeded(ring_eff, s_eff)
        ):
            d0 = TensorDescriptor.from_tensor(c0, [128, 128], _W13_LAY128_BF16)
            d1 = TensorDescriptor.from_tensor(c1, [128, 128], _W13_LAY128_BF16)
            d2 = TensorDescriptor.from_tensor(c2, [128, 128], _W13_LAY128_BF16)
            qr_desc = TensorDescriptor.from_tensor(q_row_u16, [128, 32], _W13_LAY32_U16) if need_row else TensorDescriptor.from_tensor(q_col_u16, [128, 32], _W13_LAY32_U16)
            qc_desc = TensorDescriptor.from_tensor(q_col_u16, [128, 32], _W13_LAY32_U16) if need_col else qr_desc
            q64_desc = _g_sm103._get_q64_tma_desc(dev)

            seed_buf = seed_snap if (tma_gpu_sr_on and seed_snap is not None) else ring_eff
            n_ctas = min(3 * nr * nc, _w13_num_sms(dev) * 4)
            r_args = (
                d0, d1, d2, qr_desc, qc_desc, q64_desc, ring_eff, s_glob, s_row_u32, s_col_u32,
                R_pad, C, nr, nc, nca, nra, s_eff, eff_seed_i, float(headroom) / NVFP4_MAX_PRODUCT,
                seed_buf,
            )
            ce_vals = (bool(use_sr), bool(need_row), bool(need_col), True, tma_gpu_sr_on)
            kw = {
                "USE_SR": bool(use_sr), "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
                "TRACK_NEXT_AMAX": True, "USE_GPU_SEED": tma_gpu_sr_on, "num_warps": 4, "maxnreg": 128,
            }
            ck_key = (
                "w13_nv4_b3_tmas48k", dev.index, bool(use_sr), bool(need_row), bool(need_col), tma_gpu_sr_on,
                (seed_buf.data_ptr() & 15) == 0,
                _w13_int_spec_tag(R_pad), _w13_int_spec_tag(C),
                _w13_int_spec_tag(nr), _w13_int_spec_tag(nc), _w13_int_spec_tag(nca), _w13_int_spec_tag(nra),
            )
            aud_key = ("w13_nv4_b3_tmas48k", dev.index, bool(use_sr), bool(need_row), bool(need_col), tma_gpu_sr_on)
            _w13_fast_tma_launch(
                _w13_nvfp4_batched3_tmastore_48k_kernel, ck_key, aud_key, (n_ctas,), r_args, ce_vals, kw, dev,
                skip_align_indices=(19,), skip_eq1_indices=(16, 17),
            )
        else:
            q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else c0
            use_ptx = is_wave13_mxfp8_sm103_available(dev)
            nw_b3 = 4 if use_rht else 8
            seed_arg = seed_snap if (up_gpu_sr_on and seed_snap is not None) else ring_eff
            r_args = (
                c0, c1, c2, q64_mat, ring_eff, s_glob,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32,
                *((seed_arg,) if b3_has_gpu_seed else ()),
                R, R_pad, C, nr, nc, nca, nra, s_eff, eff_seed_i, float(headroom) / NVFP4_MAX_PRODUCT,
            )
            _b3_dt = torch.float16 if (torch.float16 in (c0.dtype, c1.dtype, c2.dtype)) else c0.dtype
            kw = {
                "PACK_MODE": pm,
                "USE_RHT": bool(use_rht),
                "USE_SR": bool(use_sr),
                "USE_PTX": use_ptx,
                "NEED_ROW": bool(need_row),
                "NEED_COL": bool(need_col),
                "TRACK_NEXT_AMAX": track_next_amax,
                "IS_DELAYED": True,
                "num_warps": nw_b3,
                **({"SR_COL": True} if col_sr_on else {}),
                **({"USE_GPU_SEED": True} if up_gpu_sr_on else {}),
                # #1524-1 + #1505-1 + #1541 + #1882-1: cap at 168 regs ONLY when PACK_MODE == 0, RTN, and NO FP16 operand.
                **_w13_rtn_occupancy_kw(nw_b3, (pm != 0) or any_sr, dtype=_b3_dt),
            }
            ck_key = (
                "w13_so_nv4_b3",
                dev.index,
                c0.dtype,
                c1.dtype,
                c2.dtype,
                pm,
                bool(use_rht),
                bool(use_sr),
                col_sr_on,
                use_ptx,
                bool(need_row),
                bool(need_col),
                track_next_amax,
                nw_b3,
                b3_has_gpu_seed,
                up_gpu_sr_on,
                (ring_eff.data_ptr() & 15) == 0,
                (seed_arg.data_ptr() & 15) == 0 if b3_has_gpu_seed else False,
                _w13_int_spec_tag(R),
                _w13_int_spec_tag(R_pad),
                _w13_int_spec_tag(C),
                _w13_int_spec_tag(nr),
                _w13_int_spec_tag(nc),
                _w13_int_spec_tag(nca),
                _w13_int_spec_tag(nra),
            )
            aud_key = (
                "w13_so_nv4_b3",
                dev.index,
                c0.dtype,
                pm,
                bool(use_rht),
                bool(use_sr),
                col_sr_on,
                nw_b3,
                bool(need_row),
                bool(need_col),
                up_gpu_sr_on,
            )
            _w13_fast_triton_launch(
                b3_kernel,
                ck_key,
                aud_key,
                (nr, nc, 3),
                r_args,
                kw,
                dev,
                skip_align_indices=(4, 10) if b3_has_gpu_seed else (4,),
                skip_eq1_indices=(18, 19) if b3_has_gpu_seed else (17, 18),
            )

        return (
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_glob,
        )

    # Pure PyTorch reference fallback (CPU, R == 0, or need_row == need_col == False)
    active_f32 = ring_eff[s_eff, 4:5].view(torch.float32).to(device=c0.device)
    sg_ov = torch.where(
        active_f32 > 0.0,
        torch.clamp(active_f32 * (float(headroom) / NVFP4_MAX_PRODUCT), min=1e-12),
        torch.full_like(active_f32, 1.0 / 6.0),
    )
    if not need_row and not need_col:
        return (
            torch.empty((0,), device=c0.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=c0.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=c0.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=c0.device, dtype=torch.float8_e4m3fn),
            sg_ov,
        )
    if pm == 0:
        qrs, srs, post_max = [], [], 0.0
        for m_id, cm in enumerate((c0, c1, c2)):
            m_seed = (int(eff_seed) ^ ((m_id * 0x9E3779B9) & 0xFFFFFFFF)) & 0x7FFFFFFF
            qr_m, sr_m, _, _, _, pm_r = _w13_nvfp4_pytorch_ref(
                cm, cm, 0, use_rht, use_sr, m_seed, need_row, False,
                s_global_override=sg_ov, is_weight=True,
            )
            qrs.append(qr_m)
            srs.append(sr_m)
            post_max = max(post_max, pm_r)
        qr_out = torch.stack(qrs, dim=0) if need_row else torch.empty((0,), device=c0.device, dtype=torch.float4_e2m1fn_x2)
        sr_out = torch.stack(srs, dim=0) if need_row else torch.empty((0,), device=c0.device, dtype=torch.float8_e4m3fn)
        if need_col:
            w_cat = torch.cat([c0, c1, c2], dim=0)
            _, _, qc_out, sc_out, _, pm_c = _w13_nvfp4_pytorch_ref(
                w_cat, w_cat, 0, use_rht, use_sr, int(eff_seed) & 0x7FFFFFFF, False, True,
                s_global_override=sg_ov, col_sr_on=col_sr_on, is_weight=True,
            )
            post_max = max(post_max, pm_c)
        else:
            qc_out = torch.empty((0,), device=c0.device, dtype=torch.float4_e2m1fn_x2)
            sc_out = torch.empty((0,), device=c0.device, dtype=torch.float8_e4m3fn)
    else:
        g_cat = torch.cat([c0, c1, c2], dim=1)
        qr_out, sr_out, qc_out, sc_out, _, post_max = _w13_nvfp4_pytorch_ref(
            g_cat, g_cat, 0, use_rht, use_sr, int(eff_seed) & 0x7FFFFFFF, need_row, need_col,
            s_global_override=sg_ov, col_sr_on=col_sr_on, is_weight=False,
        )
    if track_next_amax:
        post_i32 = _so_nv4m._float_to_pos_i32(post_max)
        if post_i32 > int(amax_ring[s_idx, 5].item()):
            amax_ring[s_idx, 5] = post_i32
    return qr_out, sr_out, qc_out, sc_out, sg_ov


@torch.library.custom_op(
    "gb300_w13_sm103::nvfp4_batched3_delayed_v1",
    mutates_args=("amax_ring",),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _w13_nvfp4_batched3_delayed_op(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    pack_mode: int,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
    use_gluon_v2: bool = False,
    use_sr_col: bool = False,
    sr_seed_t: torch.Tensor | None = None,
    gpu_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _g_sm103._gluon_recover_autofunc_seeded_mask(amax_ring, _W13_WORK_SEEDED_MASK)
    return _impl_w13_nvfp4_batched3_delayed(
        x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
        need_row, need_col, force_exact_amax, use_gluon_v2, use_sr_col, sr_seed_t, gpu_seed_buf,
    )


@_w13_nvfp4_batched3_delayed_op.register_fake
def _(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    pack_mode: int,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
    use_gluon_v2: bool = False,
    use_sr_col: bool = False,
    sr_seed_t: torch.Tensor | None = None,
    gpu_seed_buf: torch.Tensor | None = None,
):
    pm = int(pack_mode)
    if pm not in (0, 1):
        raise ValueError(f"Expected pack_mode in (0, 1), got {pm}")
    if x0.ndim != 2 or x1.shape != x0.shape or x2.shape != x0.shape:
        raise ValueError(f"Expected 3 identical 2D shapes, got {tuple(x0.shape)}, {tuple(x1.shape)}, {tuple(x2.shape)}")
    if x1.device != x0.device or x2.device != x0.device:
        raise ValueError(f"Expected matching devices, got {x0.device}, {x1.device}, {x2.device}")
    _w13_validate_amax_ring(amax_ring, int(site_idx), dev=x0.device)
    R, C = x0.shape[0], x0.shape[1]
    if pm == 0 and (R % 128 != 0 or C % 64 != 0):
        raise ValueError(f"pack_mode=0 requires R % 128 == 0 and C % 64 == 0, got {(R, C)}")
    if pm == 1 and (C % 128 != 0):
        raise ValueError(f"pack_mode=1 requires C % 128 == 0, got {(R, C)}")
    dev = x0.device
    if not need_row and not need_col:
        return (
            torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((1,), device=dev, dtype=torch.float32),
        )
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    nr, nc = _ceil_div(R_pad, 128), _ceil_div(C, 128)
    nca, nra = _ceil_div(C, 64), (R_pad // 64 if need_col else 0)
    if pm == 0:
        qr_sh = (3, R_pad, C // 2) if need_row else (0,)
        sr_sh = (3, nr * 128, nca * 4) if need_row else (0,)
        qc_sh = (C, (3 * R_pad) // 2) if need_col else (0,)
        sc_sh = (nc * 128, (3 * nra) * 4) if need_col else (0,)
    else:
        qr_sh = (R_pad, (3 * C) // 2) if need_row else (0,)
        sr_sh = (nr * 128, (3 * nca) * 4) if need_row else (0,)
        qc_sh = (3 * C, R_pad // 2) if need_col else (0,)
        sc_sh = ((3 * nc) * 128, nra * 4) if need_col else (0,)
    return (
        torch.empty(qr_sh, device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty(sr_sh, device=dev, dtype=torch.float8_e4m3fn),
        torch.empty(qc_sh, device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty(sc_sh, device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((1,), device=dev, dtype=torch.float32),
    )


def _ac_w13_nvfp4_quant_dual_auto_sr(
    x, aux, act_mode, use_rht, use_sr, need_row, need_col,
    use_sr_col=False, is_weight=False, sr_seed_t=None, gpu_seed_buf=None,
):
    if int(act_mode) == 2 or (bool(is_weight) and int(act_mode) == 0):
        xc, ac = x, aux
    else:
        dt = torch.get_autocast_dtype("cuda")
        xc = _w13_cast_cuda_autocast_fp(x, dt)
        ac = aux
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_nvfp4_quant_dual_auto_sr_op(
            xc, ac, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight, sr_seed_t, gpu_seed_buf
        )


def _ac_w13_nvfp4_quant_delayed(
    x, da, amax_ring, site_idx, headroom, fuse_mode, use_rht, use_sr, auto_sr, sr_seed,
    need_row, need_col, force_exact_amax, use_gluon_v2=False, use_sr_col=False, is_weight=False,
    sr_seed_t=None, gpu_seed_buf=None,
):
    if int(fuse_mode) == 2 or (bool(is_weight) and int(fuse_mode) == 0):
        xc, dac = x, da
    else:
        dt = torch.get_autocast_dtype("cuda")
        xc = _w13_cast_cuda_autocast_fp(x, dt)
        dac = da
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_nvfp4_quant_delayed_op(
            xc, dac, amax_ring, site_idx, headroom, fuse_mode, use_rht, use_sr, auto_sr, sr_seed,
            need_row, need_col, force_exact_amax, use_gluon_v2, use_sr_col, is_weight, sr_seed_t, gpu_seed_buf,
        )


def _ac_w13_nvfp4_batched3_delayed(
    x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
    need_row, need_col, force_exact_amax, use_gluon_v2=False, use_sr_col=False,
    sr_seed_t=None, gpu_seed_buf=None,
):
    if int(pack_mode) == 0 or x0.dtype == torch.float64 or x1.dtype == torch.float64 or x2.dtype == torch.float64:
        c0, c1, c2 = x0, x1, x2
    else:
        dt = torch.get_autocast_dtype("cuda")
        c0 = _w13_cast_cuda_autocast_fp(x0, dt)
        c1 = _w13_cast_cuda_autocast_fp(x1, dt)
        c2 = _w13_cast_cuda_autocast_fp(x2, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_nvfp4_batched3_delayed_op(
            c0, c1, c2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
            need_row, need_col, force_exact_amax, use_gluon_v2, use_sr_col, sr_seed_t, gpu_seed_buf,
        )


_W13_AUTOCAST_LIB.impl("nvfp4_quant_dual_auto_sr_v1", _ac_w13_nvfp4_quant_dual_auto_sr, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("nvfp4_quant_delayed_v1", _ac_w13_nvfp4_quant_delayed, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("nvfp4_batched3_delayed_v1", _ac_w13_nvfp4_batched3_delayed, "AutocastCUDA")


def _w13_exec_nvfp4_batched3_tmastore(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    pack_mode: int,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
    *,
    use_gluon_v2: bool = False,
    use_sr_col: bool = False,
):
    if _w13_use_eager_fastpath(x0) and _w13_use_eager_fastpath(x1) and _w13_use_eager_fastpath(x2):
        return _impl_w13_nvfp4_batched3_delayed(
            x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
            need_row, need_col, force_exact_amax, use_gluon_v2, use_sr_col,
        )
    any_sr = (bool(use_sr) or bool(use_sr_col and need_col)) and bool(need_row or need_col)
    seed_t: torch.Tensor | None = None
    if _g_sm103._gluon_is_tracing_or_compiling():
        seed_t = _g_sm103._gluon_compiled_draw_seed(
            x0, amax_ring, int(site_idx), True, bool(force_exact_amax),
            any_sr, bool(auto_sr), int(sr_seed), bool(any_sr and auto_sr and x0.is_cuda), 0,
        )
    return _w13_nvfp4_batched3_delayed_op(
        x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
        need_row, need_col, force_exact_amax, use_gluon_v2, use_sr_col, seed_t, None,
    )


def _w13_rmsnorm_col_seed(weight: torch.Tensor) -> int:
    """Stage-2 col SR seed fallback when no `_CheckpointFrame` is active (`_next_sr_seed() & 0x7FFFFFFF`, replaying
    `_RMSNORM_CKPT_SEED_REPLAY` on `b6a1e0c` unit tests)."""
    reg = getattr(_so_nv4m, "_RMSNORM_CKPT_SEED_REPLAY", None)
    first_fn = getattr(_so_nv4m, "_is_checkpoint_first_pass", None)
    if reg is None or not callable(first_fn) or _g_sm103._gluon_is_fake_tensor(weight):
        return _so_nv4m._next_sr_seed() & 0x7FFFFFFF
    w_key = int(weight.data_ptr())
    if _so_nv4m._is_checkpoint_recomputing() and w_key in reg:
        return int(reg[w_key])
    seed = _so_nv4m._next_sr_seed() & 0x7FFFFFFF
    if first_fn():
        reg[w_key] = seed
    return seed


def _w13_exec_add_rmsnorm_nvfp4_2stage_fast(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    need_row: bool,
    use_rht: bool,
    need_col: bool,
    use_gluon_v2: bool = False,
    use_sr_col: bool = False,
    *,
    _compile_adv_gpu_mode: int = 0,
):
    """C-cached `ck.run` dispatch for `second_opt` 2-stage `(Add+)RMSNorm + NVFP4` (`0` spills, `_CheckpointFrame` replay!)."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    R_in, D_in = x.shape[0], x.shape[1]
    if has_residual:
        if residual.shape != x.shape:
            raise ValueError(f"residual shape {tuple(residual.shape)} != x shape {tuple(x.shape)}")
        if residual.device != x.device:
            raise ValueError(f"residual device {residual.device} != x device {x.device}")
    _w13_validate_rmsnorm_weight(weight, D_in, x.device)
    if D_in % 64 != 0:
        raise ValueError(f"NVFP4 RMSNorm requires D % 64 == 0, got D={D_in}")

    sr_col_on = bool(use_sr_col and need_col and _W13_S2_HAS_SR_SEED)
    target_dtype = _w13_resolve_cuda_sum_dtype(x, residual if has_residual else None, bool(has_residual))
    if (
        _w13_use_eager_fastpath(x)
        and target_dtype != torch.float64
        and R_in > 0
        and D_in > 0
        and D_in <= 4096
        and (need_row or need_col)
    ):
        xc = _w13_contig_16b(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
        rc = (
            _w13_contig_16b(residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual)
            if has_residual
            else xc
        )
        wc = _w13_contig_16b(weight)
        R, D = int(xc.shape[0]), int(xc.shape[1])
        dev = xc.device
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(D, 128)
        num_c_atoms = _ceil_div(D, 64)
        num_r_atoms = R_pad // 64 if need_col else 1

        x_sum = torch.empty((R, D), device=dev, dtype=xc.dtype) if has_residual else xc
        rstd = torch.empty((R,), device=dev, dtype=torch.float32)
        s_glob_row = torch.empty((1,), device=dev, dtype=torch.float32)
        s_glob_col = torch.empty((1,), device=dev, dtype=torch.float32)

        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_R = 2 if BLOCK_D >= 4096 else 4
        nw_s1 = 8 if BLOCK_D >= 2048 else 4
        sqrt_d_over_max = (float(D) ** 0.5) / NVFP4_MAX_PRODUCT
        s1_args = (xc, rc, wc, x_sum, rstd, s_glob_row, s_glob_col, R)
        s1_kw = {
            "eps": float(eps),
            "D": D,
            "BLOCK_R": BLOCK_R,
            "BLOCK_D": BLOCK_D,
            "SQRT_D_OVER_MAX": sqrt_d_over_max,
            "HAS_RESIDUAL": bool(has_residual),
            "USE_RHT": bool(use_rht),
            "num_warps": nw_s1,
        }
        stats_kernel = (
            getattr(_g_sm103, "_GLUON_RMSNORM_STATS_KERNEL", None) if use_gluon_v2 else None
        ) or _so_nv4m._add_rmsnorm_stats_kernel
        s1_ck = (
            "w13_so_nv4_stats", id(stats_kernel), dev.index, xc.dtype, wc.dtype, D, BLOCK_R, BLOCK_D, nw_s1,
            bool(has_residual), bool(use_rht), float(eps), _w13_int_spec_tag(R),
        )
        _w13_fast_triton_launch(
            stats_kernel, s1_ck, ("w13_so_nv4_stats", dev.index, id(stats_kernel), xc.dtype, wc.dtype, D, BLOCK_R, bool(has_residual)),
            (triton.cdiv(R, BLOCK_R),), s1_args, s1_kw, dev,
        )

        if need_row:
            q_row_u8 = torch.empty((R_pad, D // 2), device=dev, dtype=torch.uint8)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8)
        else:
            q_row_u8 = _w13_empty_sentinel(dev, torch.uint8)
            s_row_u8 = _w13_empty_sentinel(dev, torch.uint8)
        if need_col:
            q_col_u8 = torch.empty((D, R_pad // 2), device=dev, dtype=torch.uint8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_u8 = _w13_empty_sentinel(dev, torch.uint8)
            s_col_u8 = _w13_empty_sentinel(dev, torch.uint8)

        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
        q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else x_sum
        use_ptx = is_wave13_mxfp8_sm103_available(dev)

        s2_kernel = _so_nv4m._rmsnorm_nvfp4_single_load_128x128_kernel
        s2_has_gpu_seed = _w13_callable_has_arg(s2_kernel, "sr_seed_ptr")
        eff_seed, seed_snap, _, _, _ = _w13_ckpt_draw_or_replay(
            sr_col_on, True, 0, dev if (sr_col_on and s2_has_gpu_seed) else None,
            rmsnorm_weight=weight, site_tag=("rn_2stage", int(D)),
        )
        col_seed = (int(eff_seed) & 0x7FFFFFFF) if sr_col_on else 0
        s2_gpu_on = bool(sr_col_on and s2_has_gpu_seed and seed_snap is not None)
        s2_seed_arg = seed_snap if (s2_gpu_on and seed_snap is not None) else s_glob_row.view(torch.int32)
        s2_args = (
            x_sum, rstd, wc, q64_mat, s_glob_row, s_glob_col,
            q_row_u16, s_row_u32, q_col_u16, s_col_u32,
            *((s2_seed_arg,) if s2_has_gpu_seed else ()),
            R, R_pad, D, num_c_atoms, num_r_atoms,
        )
        if _W13_S2_HAS_SR_SEED:
            s2_args = s2_args + (col_seed,)
        # #1276 + #1524-1: non-RHT stage 2 uses 8 warps; NEVER apply `_w13_rtn_occupancy_kw` (`maxnreg=168` spilled 4/4 B on FP32).
        s2_nw = 8 if not use_rht else 4
        s2_kw = {
            "USE_RHT": bool(use_rht),
            "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "num_warps": s2_nw,
            **({"SR_COL": True} if sr_col_on else {}),
            **({"USE_GPU_SEED": True} if s2_gpu_on else {}),
        }
        s2_ck = (
            "w13_so_rn_nv4_sl",
            dev.index,
            x_sum.dtype,
            wc.dtype,
            s2_nw,
            bool(use_rht),
            use_ptx,
            bool(need_row),
            bool(need_col),
            sr_col_on,
            s2_has_gpu_seed,
            s2_gpu_on,
            (s2_seed_arg.data_ptr() & 15) == 0 if s2_has_gpu_seed else False,
            _w13_int_spec_tag(R),
            _w13_int_spec_tag(R_pad),
            _w13_int_spec_tag(D),
            _w13_int_spec_tag(num_c_atoms),
            _w13_int_spec_tag(num_r_atoms),
        )
        _w13_fast_triton_launch(
            s2_kernel,
            s2_ck,
            ("w13_so_rn_nv4_sl", dev.index, x_sum.dtype, wc.dtype, s2_nw, bool(use_rht), bool(need_col), sr_col_on, s2_gpu_on),
            (num_r_tiles, num_c_tiles),
            s2_args,
            s2_kw,
            dev,
            skip_align_indices=(10,) if s2_has_gpu_seed else (),
            skip_eq1_indices=((16,) if s2_has_gpu_seed else (15,)) if _W13_S2_HAS_SR_SEED else (),
        )
        return (
            x_sum,
            rstd,
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_glob_row,
            s_glob_col,
        )

    x_fb = x.to(dtype=target_dtype) if (has_residual and x.dtype != target_dtype) else x
    res_fb = residual.to(dtype=target_dtype) if (has_residual and residual.dtype != target_dtype) else residual
    return _g_sm103._exec_add_rmsnorm_nvfp4_2stage(
        x_fb, res_fb, weight, eps, has_residual, need_row, use_rht, need_col,
        **({"_compile_adv_gpu_mode": int(_compile_adv_gpu_mode)} if _compile_adv_gpu_mode else {}),
        **_w13_up_sr_col_kw(sr_col_on),
    )


def _w13_exec_qkv_rmsnorm_nvfp4_fast(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    *,
    use_sr_col: bool = False,
    _compile_adv_gpu_mode: int = 0,
):
    """Wave-13 Shared-QKV `(Add+)RMSNorm + NVFP4` (`0` spills across RHT/non-RHT + `_CheckpointFrame` seed/GPU-seed replay)."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    R_in, D_in = x.shape[0], x.shape[1]
    if has_residual:
        if residual.shape != x.shape:
            raise ValueError(f"residual shape {tuple(residual.shape)} != x shape {tuple(x.shape)}")
        if residual.device != x.device:
            raise ValueError(f"residual device {residual.device} != x device {x.device}")
    _w13_validate_rmsnorm_weight(weight, D_in, x.device)
    if D_in % 64 != 0:
        raise ValueError(f"NVFP4 RMSNorm requires D % 64 == 0, got D={D_in}")

    up_fn = _so_nv4q._exec_rmsnorm_nvfp4_quant
    is_mocked = getattr(up_fn, "__module__", "") != _so_nv4q.__name__
    sr_col_on = bool(use_sr_col and need_col)
    target_dtype = _w13_resolve_cuda_sum_dtype(x, residual if has_residual else None, bool(has_residual))

    if (
        (not is_mocked)
        and _w13_use_eager_fastpath(x)
        and target_dtype != torch.float64
        and R_in > 0
        and D_in > 0
        and D_in <= 4096
    ):
        xc = _w13_contig_16b(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
        rc = (
            _w13_contig_16b(residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual)
            if has_residual
            else xc
        )
        wc = _w13_contig_16b(weight)
        R, D = int(xc.shape[0]), int(xc.shape[1])
        dev = xc.device
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(D, 128)
        num_c_atoms = D // 64
        num_r_atoms = R_pad // 64 if need_col else 1

        x_sum = torch.empty((R, D), device=dev, dtype=target_dtype) if has_residual else torch.empty((0,), device=dev, dtype=target_dtype)
        y_out = torch.empty((R, D), device=dev, dtype=target_dtype) if write_y else torch.empty((0,), device=dev, dtype=target_dtype)
        rstd = torch.empty((R,), device=dev, dtype=torch.float32)
        s_glob_row = torch.empty((1,), device=dev, dtype=torch.float32)
        s_glob_col = torch.empty((1,), device=dev, dtype=torch.float32)

        q_row_u8 = torch.empty((R_pad, D // 2), device=dev, dtype=torch.uint8) if need_row else _w13_empty_sentinel(dev, torch.uint8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8) if need_row else _w13_empty_sentinel(dev, torch.uint8)
        q_col_u8 = torch.empty((D, R_pad // 2), device=dev, dtype=torch.uint8) if need_col else _w13_empty_sentinel(dev, torch.uint8)
        s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8) if need_col else _w13_empty_sentinel(dev, torch.uint8)

        s1_kernel = _so_nv4q._wave7_add_rmsnorm_stats_kernel
        block_d = min(4096, triton.next_power_of_2(D))
        block_r = 2 if block_d >= 4096 else (4 if block_d >= 1024 else 8)
        nw1 = 8 if block_d >= 1024 else 4
        s1_args = (xc, rc, wc, x_sum if has_residual else xc, rstd, s_glob_row, s_glob_col, R)
        s1_kw = {
            "eps": float(eps),
            "D": D,
            "BLOCK_R": block_r,
            "BLOCK_D": block_d,
            "SQRT_D_OVER_MAX": float(math.sqrt(float(D)) / NVFP4_MAX_PRODUCT),
            "HAS_RESIDUAL": bool(has_residual),
            "STORE_X_SUM": bool(has_residual),
            "COMPUTE_NVFP4_SGLOB": True,
            "USE_RHT": bool(use_rht),
            "num_warps": nw1,
        }
        s1_ck = (
            "w13_qkv_rn_s1", dev.index, xc.dtype, wc.dtype, float(eps), D, block_r, block_d,
            bool(has_residual), bool(use_rht), nw1, _w13_int_spec_tag(R),
        )
        _w13_fast_triton_launch(
            s1_kernel, s1_ck, ("w13_qkv_rn_s1", dev.index, xc.dtype, wc.dtype, D, block_r, bool(has_residual)),
            (_ceil_div(R, block_r),), s1_args, s1_kw, dev,
        )

        if need_row or need_col or write_y:
            qkv_s2 = _so_nv4q._wave7_rmsnorm_nvfp4_128x128_kernel
            qkv_has_gpu_seed = _w13_callable_has_arg(qkv_s2, "sr_seed_ptr")
            want_gpu_seed = bool(sr_col_on and qkv_has_gpu_seed and _w13_is_capturing(xc))
            eff_seed, seed_snap, _, _, _ = _w13_ckpt_draw_or_replay(
                sr_col_on, True, 0, dev if want_gpu_seed else None,
                rmsnorm_weight=weight, site_tag=("rn_qkv", int(D)),
            )
            col_seed = (int(eff_seed) & 0x7FFFFFFF) if sr_col_on else 0
            qkv_gpu_on = bool(want_gpu_seed and seed_snap is not None)
            seed_arg = seed_snap if (qkv_gpu_on and seed_snap is not None) else s_glob_row.view(torch.int32)

            q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else xc
            use_ptx = is_wave13_mxfp8_sm103_available(dev)
            q_row_u16 = q_row_u8.view(torch.uint16) if need_row else (q_col_u8.view(torch.uint16) if need_col else xc)
            s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else (s_col_u8.view(-1).view(torch.uint32) if need_col else rstd)
            q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
            s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
            s2_args = (
                x_sum if has_residual else xc,
                rstd,
                wc,
                q64_mat,
                s_glob_row,
                s_glob_col,
                y_out if write_y else xc,
                q_row_u16,
                s_row_u32,
                q_col_u16,
                s_col_u32,
                *((seed_arg,) if qkv_has_gpu_seed else ()),
                R,
                R_pad,
                D,
                num_c_atoms,
                num_r_atoms,
                col_seed,
            )
            # `nw=8` when `use_rht=False` eliminates the 8/12 B spill at 4 warps on `sm_103a`.
            s2_nw = 8 if not use_rht else 4
            s2_kw = {
                "USE_RHT": bool(use_rht),
                "USE_PTX": use_ptx,
                "WRITE_Y": bool(write_y),
                "NEED_ROW": bool(need_row),
                "NEED_COL": bool(need_col),
                "SR_COL": sr_col_on,
                "num_warps": s2_nw,
                **({"USE_GPU_SEED": True} if qkv_gpu_on else {}),
            }
            s2_ck = (
                "w13_qkv_rn_s2",
                dev.index,
                xc.dtype,
                wc.dtype,
                s2_nw,
                bool(use_rht),
                use_ptx,
                bool(write_y),
                bool(need_row),
                bool(need_col),
                sr_col_on,
                qkv_has_gpu_seed,
                qkv_gpu_on,
                (seed_arg.data_ptr() & 15) == 0 if qkv_has_gpu_seed else False,
                _w13_int_spec_tag(R),
                _w13_int_spec_tag(R_pad),
                _w13_int_spec_tag(D),
                _w13_int_spec_tag(num_c_atoms),
                _w13_int_spec_tag(num_r_atoms),
            )
            _w13_fast_triton_launch(
                qkv_s2,
                s2_ck,
                ("w13_qkv_rn_s2", dev.index, xc.dtype, wc.dtype, s2_nw, bool(use_rht), bool(write_y), bool(need_col), sr_col_on, qkv_gpu_on),
                (num_r_tiles, num_c_tiles),
                s2_args,
                s2_kw,
                dev,
                skip_align_indices=(11,) if qkv_has_gpu_seed else (),
                skip_eq1_indices=(17,) if qkv_has_gpu_seed else (16,),
            )

        return (
            x_sum,
            y_out,
            rstd,
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_glob_row,
            s_glob_col,
        )

    # CPU / compile / mocked-spy fallback (preserves `#1266` spy kwarg `use_sr_col=bool(use_sr_col)` AND `_CheckpointFrame` seed replay).
    x_fb = x.to(dtype=target_dtype) if (has_residual and x.dtype != target_dtype) else x
    res_fb = residual.to(dtype=target_dtype) if (has_residual and residual.dtype != target_dtype) else residual
    if (not is_mocked) and _g_sm103._gluon_is_tracing_or_compiling():
        st_qkv = _g_sm103._gluon_compiled_draw_seed(
            x_fb, None, 0, False, True, sr_col_on, True, 0, bool(sr_col_on and x_fb.is_cuda), int(_compile_adv_gpu_mode)
        )
        return _g_sm103._qkv_rmsnorm_nvfp4_sm103_v1(
            x_fb, res_fb, weight, float(eps), bool(has_residual), bool(write_y),
            bool(use_rht), bool(need_row), bool(need_col), bool(use_sr_col), st_qkv,
        )
    if (not is_mocked) and sr_col_on and bool(_w13_active_ckpt_stack()):
        # #1694-2c: NEVER set `_SR_STEP_COUNTER = eff_seed - 1` (which double-hashes `_SR_STEP_COUNTER` on Pass 1!).
        # Snapshot `ctr_now` before Pass 1 so `up_fn` hashes once identically to outside checkpoint, and restore
        # `saved_ctr` (+ `qkv_gpu_snap`) ONLY during checkpoint replay (`rn_is_recomp == True`).
        ctr_now = int(getattr(_so_nv4m, "_SR_STEP_COUNTER", 1337))
        want_qkv_gpu = bool(x_fb.is_cuda and _g_sm103._gluon_has_up_gpu_sr_seed())
        _, qkv_gpu_snap, rn_is_recomp, _, saved_ctr = _w13_ckpt_draw_or_replay(
            False,
            False,
            0,
            x_fb.device if want_qkv_gpu else None,
            extra_state=ctr_now,
            site_tag=("rn_qkv_fb", int(D_in)),
        )
        if rn_is_recomp:
            reg = getattr(_so_nv4m, "_RMSNORM_CKPT_SEED_REPLAY", None)
            w_key = int(weight.data_ptr()) if not isinstance(weight, torch._subclasses.FakeTensor) else -1
            had_prev = isinstance(reg, dict) and (w_key in reg)
            prev_val = reg.pop(w_key, None) if had_prev else None
            up_bufs = getattr(_so_nv4m, "_GPU_SR_SEED_BUFS", None)
            dev_idx = 0 if x_fb.device.index is None else int(x_fb.device.index)
            had_gpu_b = isinstance(up_bufs, dict) and (dev_idx in up_bufs)
            old_gpu_b = up_bufs.get(dev_idx) if isinstance(up_bufs, dict) else None
            if x_fb.is_cuda and isinstance(up_bufs, dict) and qkv_gpu_snap is not None:
                up_bufs[dev_idx] = qkv_gpu_snap
            _so_nv4m._SR_STEP_COUNTER = int(saved_ctr)
            try:
                return up_fn(
                    x_fb, res_fb, weight, eps, has_residual, write_y, use_rht, need_row, need_col,
                    **_w13_up_sr_col_kw(bool(use_sr_col)),
                )
            finally:
                _so_nv4m._SR_STEP_COUNTER = ctr_now
                if had_prev and isinstance(reg, dict):
                    reg[w_key] = prev_val
                if isinstance(up_bufs, dict):
                    if had_gpu_b and old_gpu_b is not None:
                        up_bufs[dev_idx] = old_gpu_b
                    else:
                        up_bufs.pop(dev_idx, None)

    return up_fn(
        x_fb, res_fb, weight, eps, has_residual, write_y, use_rht, need_row, need_col,
        **_w13_up_sr_col_kw(bool(use_sr_col)),
    )


def _w13_exec_rotate_amax_ring(
    amax_ring: torch.Tensor,
    *,
    use_bwd_sr: bool = True,
    _defer_gpu_sr_advance: bool = False,
) -> int:
    """Validate and rotate `[S, 6]` `int32` `amax_ring` (advancing the GPU SR seed on pow2 AND non-pow2 CG paths)."""
    _w13_validate_amax_ring(amax_ring, 0, min_sites=1)
    n_sites = int(amax_ring.shape[0])
    is_pow2 = n_sites > 0 and ((n_sites & (n_sites - 1)) == 0)
    if (
        _w13_use_eager_fastpath(amax_ring)
        and is_pow2
        and ((amax_ring.data_ptr() & 15) == 0)
    ):
        dev = amax_ring.device
        rot_k = _so_nv4m._rotate_amax_ring_kernel
        k_gpu_seed = _w13_callable_has_arg(rot_k, "sr_seed_ptr")
        gbuf = _w13_up_gpu_sr_seed_buf(dev) if k_gpu_seed else None
        adv_on = gbuf is not None
        r_args = (amax_ring, gbuf) if adv_on else (amax_ring,)
        kw = {"N_SITES": n_sites, "num_warps": 1, **({"ADVANCE_SR_SEED": True} if adv_on else {})}
        ck_key = ("w13_so_nv4_rot", dev.index, n_sites, adv_on, (gbuf.data_ptr() & 15) == 0 if adv_on and gbuf is not None else False)
        aud_key = ("w13_so_nv4_rot", dev.index, n_sites, adv_on)
        _w13_fast_triton_launch(
            rot_k, ck_key, aud_key, (1,), r_args, kw, dev,
            skip_align_indices=(1,) if adv_on else (),
        )
        return 0

    if _g_sm103._gluon_is_tracing_or_compiling():
        has_gpu_sr = bool(amax_ring.is_cuda and _g_sm103._gluon_has_up_gpu_sr_seed() and use_bwd_sr)
        _g_sm103._rotate_amax_ring_only_sm103_v1(amax_ring, bool(has_gpu_sr and (not _defer_gpu_sr_advance)))
        return 1 if (has_gpu_sr and _defer_gpu_sr_advance) else 0

    _so_nv4m._nvfp4_rotate_amax_ring_v1(amax_ring)
    if (not is_pow2) and bool(use_bwd_sr) and amax_ring.is_cuda:
        if _w13_is_capturing(amax_ring) and callable(getattr(_so_nv4m, "_advance_gpu_sr_seed", None)):
            dev_idx = _w13_norm_cuda_device(amax_ring.device)
            _w13_up_gpu_sr_seed_buf(dev_idx)
            with torch.cuda.device(dev_idx):
                _so_nv4m._advance_gpu_sr_seed(dev_idx)
    return 0


def _w13_rotate_ring_or_advance_sr(
    x_ref: torch.Tensor,
    amax_ring: torch.Tensor | None,
    *,
    use_ring: bool,
    rotate_ring: bool,
    need_bwd: bool,
    use_bwd_sr: bool,
    _defer_gpu_sr_advance: bool = False,
) -> int:
    """Step-level ring rotation or ring-less CUDA-Graph GPU SR seed refresh (`#1524-4`)."""
    if (not rotate_ring) or (not need_bwd) or _w13_is_checkpoint_recomputing():
        return 0
    if use_ring and amax_ring is not None:
        return _w13_exec_rotate_amax_ring(
            amax_ring, use_bwd_sr=bool(use_bwd_sr), _defer_gpu_sr_advance=_defer_gpu_sr_advance
        )
    if (not use_ring) and bool(use_bwd_sr) and x_ref.is_cuda:
        if _g_sm103._gluon_is_tracing_or_compiling():
            return 2 if (_defer_gpu_sr_advance and _g_sm103._gluon_has_up_gpu_sr_seed()) else 0
        if _w13_is_capturing(x_ref) and callable(getattr(_so_nv4m, "_advance_gpu_sr_seed", None)):
            dev_idx = _w13_norm_cuda_device(x_ref.device)
            _w13_up_gpu_sr_seed_buf(dev_idx)
            with torch.cuda.device(dev_idx):
                _so_nv4m._advance_gpu_sr_seed(dev_idx)
    return 0


def _w13_enter_fwd_ring_or_sr(
    x_ref: torch.Tensor,
    amax_ring: torch.Tensor | None,
    *,
    use_ring: bool,
    rotate_ring: bool,
    need_bwd: bool,
    use_bwd_sr: bool,
) -> tuple[int, torch.Tensor, int, torch.Tensor | None, int]:
    """Enter forward ring scope without any in-graph `mutates_args` on `amax_ring` when compiled/traced (`#1992-P1-3`),
    so AOTAutograd Functionalization never clones/frees `amax_ring` before backward resolves `ring_h_t`."""
    if use_ring and amax_ring is not None and _g_sm103._gluon_is_tracing_or_compiling():
        if need_bwd:
            ring_h_int, ring_h_t, eager_seeded_mask = _w13_exec_capture_ring_handle(amax_ring, True)
            has_gpu_sr = bool(rotate_ring and amax_ring.is_cuda and _g_sm103._gluon_has_up_gpu_sr_seed() and use_bwd_sr)
            fwd_init = _w13_begin_fwd_ring_op(amax_ring, ring_h_t, bool(rotate_ring), False)
            return ring_h_int, ring_h_t, eager_seeded_mask, fwd_init, (1 if has_gpu_sr else 0)
        cpu_empty = _w13_empty_sentinel(torch.device("cpu"), torch.int64)
        return 0, cpu_empty, 0, _g_sm103._clone_work_ring_sm103_v1(amax_ring), 0

    ring_h_int, ring_h_t, eager_seeded_mask = _w13_exec_capture_ring_handle(
        amax_ring, bool(need_bwd and use_ring)
    )
    adv_gpu = _w13_rotate_ring_or_advance_sr(
        x_ref,
        amax_ring,
        use_ring=use_ring,
        rotate_ring=bool(rotate_ring),
        need_bwd=need_bwd,
        use_bwd_sr=bool(use_bwd_sr),
        _defer_gpu_sr_advance=True,
    )
    return ring_h_int, ring_h_t, eager_seeded_mask, amax_ring, adv_gpu


# =============================================================================
# 5. Composable Differentiable Autograd Primitives (MXFP8 TMA + Fast NVFP4 Dispatch)
# =============================================================================

class _W13AddRMSNormMXFP8ReLU2MLPFnImpl(torch.autograd.Function):
    """Wave-13 `blocks[7]` MXFP8 `(Add+RMSNorm2) + ReLU^2 MLP` (Pillars 1+2+3+4 TMA + Persistent Bwd!)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_base: torch.Tensor,
        mix_delta: torch.Tensor,
        norm_w: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        eps: float,
        grad_enabled: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        orig_shape = x_base.shape
        if tuple(mix_delta.shape) != tuple(orig_shape) or mix_delta.device != x_base.device:
            raise ValueError(
                f"mix_delta {tuple(mix_delta.shape)}@{mix_delta.device} != x_base {tuple(orig_shape)}@{x_base.device}"
            )
        D = int(orig_shape[-1])
        _w13_validate_rmsnorm_weight(norm_w, D, x_base.device)
        M = x_base.numel() // D
        target_dtype = _w13_resolve_cuda_sum_dtype(x_base, mix_delta, True)
        out_dtype = _w13_resolve_cuda_out_dtype(x_base, target_dtype)
        mm_dtype = torch.float32 if out_dtype == torch.float64 else out_dtype
        x_2d = (x_base.to(dtype=target_dtype) if x_base.dtype != target_dtype else x_base).reshape(M, D).contiguous()
        res_2d = (mix_delta.to(dtype=target_dtype) if mix_delta.dtype != target_dtype else mix_delta).reshape(M, D).contiguous()

        x_req = x_base.requires_grad or mix_delta.requires_grad or norm_w.requires_grad
        w1_req = w1.requires_grad
        w2_req = w2.requires_grad
        need_bwd = bool(grad_enabled) and (x_req or w1_req or w2_req)
        empty = _w13_empty_sentinel(x_2d.device, mm_dtype)

        with torch.amp.autocast("cuda", enabled=False):
            x_sum_2d, _, rstd, x_row, sx_row, x_col_t, sx_col = _exec_w13_add_rmsnorm_mxfp8(
                x_2d, res_2d, norm_w, float(eps), True, False, bool(need_bwd and w1_req)
            )
            w1_row, sw1_row, w1_col_t, sw1_col = _exec_w13_mxfp8_quant(w1, False, True, bool(need_bwd and x_req), is_weight=True)
            h_pad = _g9._mxfp8_scaled_mm_v2(x_row, sx_row, w1_row.t(), sw1_row, output_dtype=mm_dtype)
            del x_row, sx_row, w1_row, sw1_row
            h_2d = h_pad.narrow(0, 0, M) if h_pad.shape[0] != M else h_pad

            a_row, sa_row, a_col_t, sa_col = _exec_w13_mxfp8_relu2_fwd(h_2d, bool(need_bwd and w2_req))
            w2_row, sw2_row, w2_col_t, sw2_col = _exec_w13_mxfp8_quant(
                w2, False, True, bool(need_bwd and (x_req or w1_req)), is_weight=True
            )
            y_pad = _g9._mxfp8_scaled_mm_v2(a_row, sa_row, w2_row.t(), sw2_row, output_dtype=mm_dtype)
            del a_row, sa_row, w2_row, sw2_row
            y_2d = y_pad.narrow(0, 0, M) if y_pad.shape[0] != M else y_pad

        if need_bwd:
            _g_sm103._gluon_save_for_bwd(
                ctx,
                x_sum_2d if x_req else empty,
                rstd if x_req else empty,
                norm_w if x_req else empty,
                h_2d if (x_req or w1_req) else empty,
                x_col_t if w1_req else empty,
                sx_col if w1_req else empty,
                w1_col_t if x_req else empty,
                sw1_col if x_req else empty,
                a_col_t if w2_req else empty,
                sa_col if w2_req else empty,
                w2_col_t if (x_req or w1_req) else empty,
                sw2_col if (x_req or w1_req) else empty,
            )
            ctx.meta = (
                orig_shape, M, D, mm_dtype, x_base.dtype, mix_delta.dtype, w1.dtype, w2.dtype,
                x_req, w1_req, w2_req, float(eps),
            )
        y_out_2d = y_2d.to(dtype=out_dtype) if y_2d.dtype != out_dtype else y_2d
        return x_sum_2d.view(orig_shape), y_out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, grad_x_sum: torch.Tensor | None, grad_y: torch.Tensor | None):
        (
            x_sum_2d, rstd, norm_w, h_2d,
            x_col_t, sx_col, w1_col_t, sw1_col,
            a_col_t, sa_col, w2_col_t, sw2_col,
        ) = ctx.saved_tensors
        orig_shape, M, D, tdt, x_dt, res_dt, w1_dt, w2_dt, x_req, w1_req, w2_req, eps = ctx.meta
        empty = _w13_empty_sentinel(x_sum_2d.device, tdt)

        if grad_y is None:
            dx_sum = grad_x_sum.reshape(orig_shape) if grad_x_sum is not None else None
            return (
                dx_sum.to(x_dt) if (dx_sum is not None and ctx.needs_input_grad[0]) else None,
                dx_sum.to(res_dt) if (dx_sum is not None and ctx.needs_input_grad[1]) else None,
                None, None, None, None, None,
            )

        dy_2d = (grad_y.to(dtype=tdt) if grad_y.dtype != tdt else grad_y).reshape(M, D).contiguous()
        need_dx = bool(x_req)
        need_dw1 = bool(w1_req)
        need_dw2 = bool(w2_req)
        dw1 = dw2 = dx_out = dnorm_w = None

        with torch.amp.autocast("cuda", enabled=False):
            dy_row, sdy_row, dy_col_t, sdy_col = _exec_w13_mxfp8_quant(dy_2d, False, need_dx or need_dw1, need_dw2)
            if need_dw2:
                dw2 = _g9._mxfp8_wgrad_mm_v2(dy_col_t, sdy_col, a_col_t, sa_col, w2_dt)
            del dy_col_t, sdy_col

            if need_dx or need_dw1:
                da_pad = _g9._mxfp8_scaled_mm_v2(dy_row, sdy_row, w2_col_t.t(), sw2_col, output_dtype=tdt)
                del dy_row, sdy_row
                da_2d = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad
                dh_row, sdh_row, dh_col_t, sdh_col = _exec_w13_mxfp8_relu2_bwd(h_2d, da_2d, need_dw1)
                del da_pad, da_2d

                if need_dw1:
                    dw1 = _g9._mxfp8_wgrad_mm_v2(dh_col_t, sdh_col, x_col_t, sx_col, w1_dt)
                del dh_col_t, sdh_col
                if need_dx:
                    dy_norm_pad = _g9._mxfp8_scaled_mm_v2(dh_row, sdh_row, w1_col_t.t(), sw1_col, output_dtype=tdt)
                    del dh_row, sdh_row
                    dy_norm = dy_norm_pad.narrow(0, 0, M) if dy_norm_pad.shape[0] != M else dy_norm_pad
                    has_dsum = grad_x_sum is not None
                    hp_dsum = has_dsum and (
                        grad_x_sum.dtype == torch.float64
                        or (grad_x_sum.dtype == torch.float32 and x_sum_2d.dtype in (torch.bfloat16, torch.float16))
                    )
                    dsum_dt = grad_x_sum.dtype if hp_dsum else x_sum_2d.dtype
                    dsum_2d = (
                        (grad_x_sum.to(dtype=dsum_dt) if grad_x_sum.dtype != dsum_dt else grad_x_sum).reshape(M, D).contiguous()
                        if has_dsum
                        else empty
                    )
                    out_fp32 = bool(hp_dsum or x_dt in (torch.float32, torch.float64) or res_dt in (torch.float32, torch.float64))
                    dx_2d, dnorm_w = _exec_w13_rmsnorm_bwd_multi(
                        x_sum_2d, norm_w, dy_norm, empty, empty, empty, dsum_2d, rstd,
                        False, False, False, bool(has_dsum), out_fp32=out_fp32, eps=float(eps),
                    )
                    dx_out = dx_2d.view(orig_shape)

        gx = dx_out.to(x_dt) if (dx_out is not None and ctx.needs_input_grad[0]) else None
        gr = dx_out.to(res_dt) if (dx_out is not None and ctx.needs_input_grad[1]) else None
        gw = dnorm_w if ctx.needs_input_grad[2] else None
        return gx, gr, gw, dw1, dw2, None, None


_W13AddRMSNormMXFP8ReLU2MLPFnImpl.__name__ = "_W13AddRMSNormMXFP8ReLU2MLPFn"


class _W13AddRMSNormMXFP8ReLU2MLPFn:
    forward = staticmethod(_W13AddRMSNormMXFP8ReLU2MLPFnImpl.forward)
    backward = staticmethod(_W13AddRMSNormMXFP8ReLU2MLPFnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if _g_sm103._gluon_has_oob_fake_cuda(*args):
            x_base, mix_delta, norm_w, w1, w2, eps, _grad_en = args
            return _g_sm103._gluon_fake_add_rmsnorm_relu2_mlp(x_base, mix_delta, norm_w, w1, w2, float(eps))
        with (torch.no_grad() if _g_sm103._gluon_has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _W13AddRMSNormMXFP8ReLU2MLPFnImpl.apply(*args)


class _W13AsymKVMXFP8FnImpl(torch.autograd.Function):
    """Wave-13 Attention `(Add+)RMSNorm1 + AsymKV` MXFP8 (Pillars 1+3+4 TMA + Fast AsymKV Bwd!)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        res_2d: torch.Tensor | None,
        norm_w: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        B: int,
        L: int,
        n_prefix: int,
        T: int,
        H: int,
        W: int,
        stride: int,
        eps: float,
        use_packed_kv_fwd: bool,
        need_dx: bool,
        need_dres: bool,
        need_dnw: bool,
        need_dwq: bool,
        need_dwk: bool,
        need_dwv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        if x_2d.ndim != 2:
            raise ValueError(f"Expected 2D x_2d, got {tuple(x_2d.shape)}")
        M, D = x_2d.shape[0], x_2d.shape[1]
        has_res = res_2d is not None
        if has_res and res_2d is not None:
            if res_2d.shape != x_2d.shape or res_2d.device != x_2d.device:
                raise ValueError(f"res_2d {tuple(res_2d.shape)}@{res_2d.device} != x_2d {tuple(x_2d.shape)}@{x_2d.device}")
        _w13_validate_rmsnorm_weight(norm_w, D, x_2d.device)
        if B < 1 or L < 1 or T < 1 or H < 1 or W < 1 or n_prefix < 0:
            raise ValueError(
                f"AsymKV fwd needs B, L, T, H, W >= 1 and n_prefix >= 0, got B={B} L={L} T={T} H={H} W={W} n_prefix={n_prefix}"
            )
        if L != int(n_prefix) + int(T) * int(H) * int(W) or M != B * L:
            raise ValueError(f"AsymKV fwd geometry mismatch: M={M}, B={B}, L={L}, n_prefix={n_prefix}, THW={(T, H, W)}")
        for w_nm, w_t in (("wq", wq), ("wk", wk), ("wv", wv)):
            if w_t.ndim != 2 or w_t.shape[1] != D or w_t.device != x_2d.device:
                raise ValueError(f"AsymKV fwd {w_nm} {tuple(w_t.shape)}@{w_t.device} incompatible with D={D}@{x_2d.device}")
        s = max(1, int(stride))
        H_k, W_k = _ceil_div(H, s), _ceil_div(W, s)
        L_kv = int(n_prefix) + int(H) * int(W) + max(0, int(T) - 1) * H_k * W_k
        M_kv = B * L_kv
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_dw_kv = bool(need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_dwq or need_dw_kv)
        sum_dt = _w13_resolve_cuda_sum_dtype(x_2d, res_2d, has_res)
        xc_2d = _w13_contig_16b(x_2d.to(dtype=sum_dt) if x_2d.dtype != sum_dt else x_2d)
        rc_2d = (
            _w13_contig_16b(res_2d.to(dtype=sum_dt) if res_2d.dtype != sum_dt else res_2d)
            if has_res and res_2d is not None
            else None
        )
        empty = _w13_empty_sentinel(xc_2d.device, xc_2d.dtype)
        can_pack_kv = bool(
            wk.shape == wv.shape and wk.dtype == wv.dtype and (wk.shape[0] % 128 == 0) and (wk.shape[1] % 32 == 0)
        )

        with torch.amp.autocast("cuda", enabled=False):
            x_sum_raw, _, rstd, h_row, sh_row, h_col_t, sh_col = _exec_w13_add_rmsnorm_mxfp8(
                xc_2d, rc_2d if has_res and rc_2d is not None else empty, norm_w,
                float(eps), has_res, False, bool(need_dwq),
            )
            x_eff = x_sum_raw if has_res else xc_2d
            hkv_row, shkv_row, hkv_col_t, shkv_col = _g9._gen9_exec_asym_kv_pool_mxfp8(
                x_eff, rstd, norm_w, B, L, n_prefix, T, H, W, s, need_dw_kv
            )

            wq_row, swq_row, wq_col_t, swq_col = _exec_w13_mxfp8_quant(wq, False, True, need_dh, is_weight=True)
            q = _g9._mxfp8_scaled_mm_v2(h_row, sh_row, wq_row.t(), swq_row)
            del h_row, sh_row, wq_row, swq_row
            if q.shape[0] != M:
                q = q.narrow(0, 0, M)

            if can_pack_kv:
                wkv_row, swkv_row, wkv_col_t, swkv_col = _exec_w13_mxfp8_quant_packed2(
                    wk, wv, 0, False, True, need_dh
                )
                if use_packed_kv_fwd:
                    kv_pad = _g9._mxfp8_scaled_mm_v2(hkv_row, shkv_row, wkv_row.t(), swkv_row)
                    del hkv_row, shkv_row, wkv_row, swkv_row
                    kv_m = kv_pad.narrow(0, 0, M_kv) if kv_pad.shape[0] != M_kv else kv_pad
                    k, v = _g9._exec_gen9_split2_bf16(kv_m)
                    del kv_pad, kv_m
                else:
                    N_kv = int(wk.shape[0])
                    sr_half = int(swkv_row.shape[0]) // 2
                    k = _g9._mxfp8_scaled_mm_v2(hkv_row, shkv_row, wkv_row[:N_kv].t(), swkv_row[:sr_half])
                    v = _g9._mxfp8_scaled_mm_v2(hkv_row, shkv_row, wkv_row[N_kv:].t(), swkv_row[sr_half:])
                    del hkv_row, shkv_row, wkv_row, swkv_row
                    if k.shape[0] != M_kv:
                        k = k.narrow(0, 0, M_kv)
                        v = v.narrow(0, 0, M_kv)
                wv_col_t = swv_col = empty
            else:
                wk_row, swk_row, wkv_col_t, swkv_col = _exec_w13_mxfp8_quant(wk, False, True, need_dh, is_weight=True)
                wv_row, swv_row, wv_col_t, swv_col = _exec_w13_mxfp8_quant(wv, False, True, need_dh, is_weight=True)
                k = _g9._mxfp8_scaled_mm_v2(hkv_row, shkv_row, wk_row.t(), swk_row)
                v = _g9._mxfp8_scaled_mm_v2(hkv_row, shkv_row, wv_row.t(), swv_row)
                del hkv_row, shkv_row, wk_row, swk_row, wv_row, swv_row
                if k.shape[0] != M_kv:
                    k = k.narrow(0, 0, M_kv)
                    v = v.narrow(0, 0, M_kv)

        if not has_res:
            ctx.mark_non_differentiable(x_sum_raw)

        if need_bwd:
            _g_sm103._gluon_save_for_bwd(
                ctx,
                x_eff if need_dh else empty,
                norm_w if need_dh else empty,
                rstd if need_dh else empty,
                h_col_t if need_dwq else empty,
                sh_col if need_dwq else empty,
                hkv_col_t if need_dw_kv else empty,
                shkv_col if need_dw_kv else empty,
                wq_col_t if need_dh else empty,
                swq_col if need_dh else empty,
                wkv_col_t if need_dh else empty,
                swkv_col if need_dh else empty,
                wv_col_t if (need_dh and not can_pack_kv) else empty,
                swv_col if (need_dh and not can_pack_kv) else empty,
            )
            ctx.meta = (
                M, M_kv, B, L, n_prefix, T, H, W, s, has_res, can_pack_kv, int(wk.shape[0]),
                x_2d.dtype, res_2d.dtype if has_res and res_2d is not None else x_2d.dtype,
                norm_w.dtype, wq.dtype, wk.dtype, wv.dtype, float(eps),
            )
        akv_out_dt = _w13_resolve_cuda_out_dtype(x_2d, sum_dt)
        if akv_out_dt == torch.float64:
            q = q.to(dtype=akv_out_dt)
            k = k.to(dtype=akv_out_dt)
            v = v.to(dtype=akv_out_dt)
        return x_sum_raw, q, k, v

    @staticmethod
    def backward(ctx: Any, grad_x_sum, grad_q, grad_k, grad_v):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dres = bool(ctx.needs_input_grad[1])
        need_dnw = bool(ctx.needs_input_grad[2])
        need_dwq = bool(ctx.needs_input_grad[3])
        need_dwk = bool(ctx.needs_input_grad[4])
        need_dwv = bool(ctx.needs_input_grad[5])
        need_dh = need_dx or need_dres or need_dnw
        if not (need_dh or need_dwq or need_dwk or need_dwv):
            return (None,) * 21

        (
            x_eff, norm_w, rstd, h_col_t, sh_col, hkv_col_t, shkv_col,
            wq_col_t, swq_col, wkv_col_t, swkv_col, wv_col_t, swv_col,
        ) = ctx.saved_tensors
        (
            M, M_kv, B, L, n_prefix, T, H, W, s, has_res, can_pack_kv, N_kv,
            x_dt, res_dt, nw_dt, wq_dt, wk_dt, wv_dt, eps,
        ) = ctx.meta
        dx = dres = dnw = dwq = dwk = dwv = None
        dh_q = dh_kv_k = dh_kv_v = None

        with torch.amp.autocast("cuda", enabled=False):
            if grad_q is not None and (need_dh or need_dwq):
                dq_r, sdq_r, dq_c, sdq_c = _exec_w13_mxfp8_quant(grad_q.contiguous(), False, need_dh, need_dwq)
                if need_dwq:
                    dwq = _g9._mxfp8_wgrad_mm_v2(dq_c, sdq_c, h_col_t, sh_col, wq_dt)
                if need_dh:
                    dh_q = _g9._mxfp8_scaled_mm_v2(dq_r, sdq_r, wq_col_t.t(), swq_col)
                    if dh_q.shape[0] != M:
                        dh_q = dh_q.narrow(0, 0, M)

            if (
                can_pack_kv
                and grad_k is not None
                and grad_v is not None
                and (need_dh or need_dwk or need_dwv)
                and wk_dt == wv_dt
            ):
                need_dw_kv = bool(need_dwk or need_dwv)
                dkv_r, sdkv_r, dkv_c, sdkv_c = _exec_w13_mxfp8_quant_packed2(
                    grad_k.contiguous(), grad_v.contiguous(), 1, False, need_dh, need_dw_kv
                )
                if need_dh:
                    dh_kv_k = _g9._mxfp8_scaled_mm_v2(dkv_r, sdkv_r, wkv_col_t.t(), swkv_col)
                    if dh_kv_k.shape[0] != M_kv:
                        dh_kv_k = dh_kv_k.narrow(0, 0, M_kv)
                if need_dw_kv:
                    dw_kv = _g9._mxfp8_wgrad_mm_v2(dkv_c, sdkv_c, hkv_col_t, shkv_col, wk_dt)
                    if need_dwk:
                        dwk = dw_kv[:N_kv]
                    if need_dwv:
                        dwv = dw_kv[N_kv:]
            else:
                if can_pack_kv and need_dh:
                    num_c_t = swkv_col.shape[0] // 128
                    nr_t = swkv_col.shape[1] // 8  # total cols = 2 * nr_t * 4
                    sw_5d = swkv_col.view(torch.uint8).view(num_c_t, 2, nr_t, 128, 4)
                    wk_c_eff = wkv_col_t[:, :N_kv].contiguous()
                    swk_c_eff = sw_5d[:, 0].contiguous().view(num_c_t * 128, nr_t * 4).view(torch.float8_e8m0fnu)
                    wv_c_eff = wkv_col_t[:, N_kv:].contiguous()
                    swv_c_eff = sw_5d[:, 1].contiguous().view(num_c_t * 128, nr_t * 4).view(torch.float8_e8m0fnu)
                else:
                    wk_c_eff, swk_c_eff, wv_c_eff, swv_c_eff = wkv_col_t, swkv_col, wv_col_t, swv_col
                if grad_k is not None and (need_dh or need_dwk):
                    dk_r, sdk_r, dk_c, sdk_c = _exec_w13_mxfp8_quant(grad_k.contiguous(), False, need_dh, need_dwk)
                    if need_dwk:
                        dwk = _g9._mxfp8_wgrad_mm_v2(dk_c, sdk_c, hkv_col_t, shkv_col, wk_dt)
                    if need_dh:
                        dh_kv_k = _g9._mxfp8_scaled_mm_v2(dk_r, sdk_r, wk_c_eff.t(), swk_c_eff)
                        if dh_kv_k.shape[0] != M_kv:
                            dh_kv_k = dh_kv_k.narrow(0, 0, M_kv)
                if grad_v is not None and (need_dh or need_dwv):
                    dv_r, sdv_r, dv_c, sdv_c = _exec_w13_mxfp8_quant(grad_v.contiguous(), False, need_dh, need_dwv)
                    if need_dwv:
                        dwv = _g9._mxfp8_wgrad_mm_v2(dv_c, sdv_c, hkv_col_t, shkv_col, wv_dt)
                    if need_dh:
                        dh_kv_v = _g9._mxfp8_scaled_mm_v2(dv_r, sdv_r, wv_c_eff.t(), swv_c_eff)
                        if dh_kv_v.shape[0] != M_kv:
                            dh_kv_v = dh_kv_v.narrow(0, 0, M_kv)

            if need_dh:
                empty = _w13_empty_sentinel(x_eff.device, x_eff.dtype)
                has_dsum = bool(has_res and grad_x_sum is not None and grad_x_sum.numel() > 0)
                hp_dsum = has_dsum and (
                    grad_x_sum.dtype == torch.float64
                    or (grad_x_sum.dtype == torch.float32 and x_eff.dtype in (torch.bfloat16, torch.float16))
                )
                dsum_dt = grad_x_sum.dtype if hp_dsum else x_eff.dtype
                dsum_2d = (
                    (grad_x_sum.to(dtype=dsum_dt) if grad_x_sum.dtype != dsum_dt else grad_x_sum).reshape(M, x_eff.shape[-1]).contiguous()
                    if has_dsum
                    else empty
                )
                out_fp32 = bool(
                    hp_dsum
                    or x_dt in (torch.float32, torch.float64)
                    or (has_res and res_dt in (torch.float32, torch.float64))
                )
                has_q = dh_q is not None
                has_k = dh_kv_k is not None
                has_v = dh_kv_v is not None
                if has_q or has_k or has_v:
                    dx_tot, dnw_raw = _exec_w13_rmsnorm_bwd_asym_kv_dsum(
                        x_eff, norm_w, rstd,
                        dh_q if has_q else empty,
                        dh_kv_k if has_k else empty,
                        dh_kv_v if has_v else empty,
                        dsum_2d, has_q, has_k, has_v, bool(has_dsum),
                        B, L, n_prefix, T, H, W, s,
                        out_fp32=out_fp32, eps=float(eps),
                    )
                else:
                    dx_tot = grad_x_sum.reshape(M, x_eff.shape[-1]) if has_dsum else torch.zeros_like(x_eff)
                    dnw_raw = torch.zeros_like(norm_w)
                if need_dx:
                    dx = dx_tot.to(dtype=x_dt) if dx_tot.dtype != x_dt else dx_tot
                if need_dres and has_res:
                    dres = dx_tot.to(dtype=res_dt) if dx_tot.dtype != res_dt else dx_tot
                if need_dnw:
                    dnw = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 15


_W13AsymKVMXFP8FnImpl.__name__ = "_W13AsymKVMXFP8Fn"


class _W13AsymKVMXFP8Fn:
    forward = staticmethod(_W13AsymKVMXFP8FnImpl.forward)
    backward = staticmethod(_W13AsymKVMXFP8FnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if (not torch.compiler.is_compiling()) and _g_sm103._gluon_has_oob_fake_cuda(*args):
            (
                x_2d_in, res_2d_in, norm_w_in, wq_in, wk_in, wv_in,
                B, L, n_prefix, T, H, W, stride, eps, *_rest,
            ) = args
            has_res = res_2d_in is not None
            sum_dt = _w13_resolve_cuda_sum_dtype(x_2d_in, res_2d_in, has_res)
            out_dt = _w13_resolve_cuda_out_dtype(x_2d_in, sum_dt)
            ret_qkv_dt = torch.float64 if out_dt == torch.float64 else torch.bfloat16
            s = max(1, int(stride))
            if _g_sm103._gluon_has_oob_initialized_cuda_fake(x_2d_in, res_2d_in, norm_w_in, wq_in, wk_in, wv_in):
                ge = torch.is_grad_enabled()
                want_xs = bool(ge and (x_2d_in.requires_grad or (has_res and res_2d_in is not None and res_2d_in.requires_grad)))
                want_h = bool(want_xs or (ge and norm_w_in.requires_grad))
                l_kv = int(n_prefix) + int(H) * int(W) + max(0, int(T) - 1) * _ceil_div(int(H), s) * _ceil_div(int(W), s)
                m_q = int(x_2d_in.shape[0])
                m_kv = int(B) * l_kv if int(T) > 1 else m_q
                x_sum_o = (
                    _g_sm103._gluon_make_oob_fake_out(tuple(x_2d_in.shape), x_2d_in.device, sum_dt, want_xs, x_2d_in)
                    if has_res
                    else _g_sm103._gluon_make_oob_fake_out((0,), x_2d_in.device, sum_dt, False, x_2d_in)
                )
                return (
                    x_sum_o,
                    _g_sm103._gluon_make_oob_fake_out((m_q, int(wq_in.shape[0])), x_2d_in.device, ret_qkv_dt, bool(want_h or (ge and wq_in.requires_grad)), x_2d_in),
                    _g_sm103._gluon_make_oob_fake_out((m_kv, int(wk_in.shape[0])), x_2d_in.device, ret_qkv_dt, bool(want_h or (ge and wk_in.requires_grad)), x_2d_in),
                    _g_sm103._gluon_make_oob_fake_out((m_kv, int(wv_in.shape[0])), x_2d_in.device, ret_qkv_dt, bool(want_h or (ge and wv_in.requires_grad)), x_2d_in),
                )
            with _g_sm103._gluon_fake_mode_ctx(x_2d_in, res_2d_in, norm_w_in, wq_in, wk_in, wv_in):
                x_2d = _g_sm103._gluon_clone_if_inf(x_2d_in)
                res_2d = _g_sm103._gluon_clone_if_inf(res_2d_in) if res_2d_in is not None else None
                norm_w = _g_sm103._gluon_clone_if_inf(norm_w_in)
                wq = _g_sm103._gluon_clone_if_inf(wq_in)
                wk = _g_sm103._gluon_clone_if_inf(wk_in)
                wv = _g_sm103._gluon_clone_if_inf(wv_in)
                x_eff = (x_2d.to(sum_dt) + res_2d.to(sum_dt)) if (has_res and res_2d is not None) else x_2d.to(sum_dt)
                if sum_dt == torch.float64:
                    _, xh, _ = _g_sm103._gluon_f64_rmsnorm_stats_and_scaled(x_eff.to(torch.float64), float(eps))
                else:
                    xh = x_eff.float() * torch.rsqrt(x_eff.float().pow(2).mean(dim=-1, keepdim=True) + float(eps))
                h_q = (xh * norm_w.to(xh.dtype)).to(torch.float32)
                x_3d = x_eff.view(int(B), int(L), int(x_2d.shape[1]))
                cut = int(n_prefix) + int(H) * int(W)
                if int(T) > 1:
                    tail = x_3d[:, cut:].view(int(B), int(T) - 1, int(H), int(W), int(x_2d.shape[1]))
                    H_k, W_k = _ceil_div(int(H), s), _ceil_div(int(W), s)
                    pad_h, pad_w = H_k * s - int(H), W_k * s - int(W)
                    tail_f = tail.float()
                    if pad_h > 0 or pad_w > 0:
                        msk = x_2d.new_ones((1, 1, int(H), int(W), 1), dtype=torch.float32)
                        tail_p = F.pad(tail_f, (0, 0, 0, pad_w, 0, pad_h))
                        msk_p = F.pad(msk, (0, 0, 0, pad_w, 0, pad_h))
                        num = tail_p.view(int(B), int(T) - 1, H_k, s, W_k, s, -1).sum(dim=(3, 5))
                        den = msk_p.view(1, 1, H_k, s, W_k, s, 1).sum(dim=(3, 5)).clamp_min(1.0)
                        pooled = (num / den).reshape(int(B), (int(T) - 1) * H_k * W_k, -1)
                    else:
                        pooled = tail_f.view(int(B), int(T) - 1, H_k, s, W_k, s, -1).mean(dim=(3, 5)).reshape(int(B), (int(T) - 1) * H_k * W_k, -1)
                    x_kv = torch.cat([x_3d[:, :cut].float(), pooled], dim=1).reshape(-1, int(x_2d.shape[1]))
                else:
                    x_kv = x_3d.float().reshape(-1, int(x_2d.shape[1]))
                h_kv = x_kv * torch.rsqrt(x_kv.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * norm_w.float()
                q_o = F.linear(h_q, wq.float()).to(ret_qkv_dt)
                k_o = F.linear(h_kv, wk.float()).to(ret_qkv_dt)
                v_o = F.linear(h_kv, wv.float()).to(ret_qkv_dt)
                x_sum_o = x_eff if has_res else x_2d.new_empty((0,), dtype=sum_dt)
                return x_sum_o, q_o, k_o, v_o
        with (torch.no_grad() if _g_sm103._gluon_has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _W13AsymKVMXFP8FnImpl.apply(*args)


class _W13SharedQKVMXFP8FnImpl(torch.autograd.Function):
    """Wave-13 `blocks[0]` MXFP8 `(Add+)RMSNorm1 + Shared QKV` (Pillars 1+3+4 TMA + Persistent Bwd!)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_in: torch.Tensor,
        res_in: torch.Tensor | None,
        norm_w: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        eps: float,
        return_y: bool,
        grad_enabled: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        orig_shape = x_in.shape
        D = int(orig_shape[-1])
        M = x_in.numel() // D
        has_res = res_in is not None
        if has_res and res_in is not None:
            if tuple(res_in.shape) != tuple(orig_shape) or res_in.device != x_in.device:
                raise ValueError(f"res_in {tuple(res_in.shape)}@{res_in.device} != x_in {tuple(orig_shape)}@{x_in.device}")
        _w13_validate_rmsnorm_weight(norm_w, D, x_in.device)
        target_dtype = _w13_resolve_cuda_sum_dtype(x_in, res_in, has_res)
        out_dtype = _w13_resolve_cuda_out_dtype(x_in, target_dtype)
        mm_dtype = torch.float32 if out_dtype == torch.float64 else out_dtype
        x_2d = (x_in.to(dtype=target_dtype) if x_in.dtype != target_dtype else x_in).reshape(M, D).contiguous()
        res_2d = (
            (res_in.to(dtype=target_dtype) if res_in.dtype != target_dtype else res_in).reshape(M, D).contiguous()
            if has_res and res_in is not None
            else None
        )
        x_req = x_in.requires_grad or (has_res and res_in.requires_grad) or norm_w.requires_grad
        wq_req = wq.requires_grad
        wk_req = wk.requires_grad
        wv_req = wv.requires_grad
        need_dw_any = wq_req or wk_req or wv_req
        need_bwd = bool(grad_enabled) and (x_req or need_dw_any)
        empty = _w13_empty_sentinel(x_2d.device, mm_dtype)

        with torch.amp.autocast("cuda", enabled=False):
            x_sum_2d, y_2d, rstd, h_row, sh_row, h_col_t, sh_col = _exec_w13_add_rmsnorm_mxfp8(
                x_2d, res_2d if has_res and res_2d is not None else empty, norm_w,
                float(eps), has_res, bool(return_y), bool(need_bwd and need_dw_any),
            )
            x_eff = x_sum_2d if has_res else x_2d
            wq_r, swq_r, wq_c, swq_c = _exec_w13_mxfp8_quant(wq, False, True, bool(need_bwd and x_req), is_weight=True)
            wk_r, swk_r, wk_c, swk_c = _exec_w13_mxfp8_quant(wk, False, True, bool(need_bwd and x_req), is_weight=True)
            wv_r, swv_r, wv_c, swv_c = _exec_w13_mxfp8_quant(wv, False, True, bool(need_bwd and x_req), is_weight=True)

            q = _g9._mxfp8_scaled_mm_v2(h_row, sh_row, wq_r.t(), swq_r, output_dtype=mm_dtype)
            k = _g9._mxfp8_scaled_mm_v2(h_row, sh_row, wk_r.t(), swk_r, output_dtype=mm_dtype)
            v = _g9._mxfp8_scaled_mm_v2(h_row, sh_row, wv_r.t(), swv_r, output_dtype=mm_dtype)
            del h_row, sh_row, wq_r, swq_r, wk_r, swk_r, wv_r, swv_r
            if q.shape[0] != M:
                q = q.narrow(0, 0, M)
                k = k.narrow(0, 0, M)
                v = v.narrow(0, 0, M)

        if not has_res:
            ctx.mark_non_differentiable(x_sum_2d)
        if not return_y:
            ctx.mark_non_differentiable(y_2d)

        if need_bwd:
            _g_sm103._gluon_save_for_bwd(
                ctx,
                x_eff if x_req else empty,
                norm_w if x_req else empty,
                rstd if x_req else empty,
                h_col_t if need_dw_any else empty,
                sh_col if need_dw_any else empty,
                wq_c if x_req else empty, swq_c if x_req else empty,
                wk_c if x_req else empty, swk_c if x_req else empty,
                wv_c if x_req else empty, swv_c if x_req else empty,
            )
            ctx.meta = (
                orig_shape, M, D, has_res, bool(return_y), mm_dtype,
                x_in.dtype, res_in.dtype if has_res and res_in is not None else x_in.dtype,
                norm_w.dtype, wq.dtype, wk.dtype, wv.dtype,
                x_req, wq_req, wk_req, wv_req, float(eps),
            )

        q_ret = (q.to(dtype=out_dtype) if q.dtype != out_dtype else q).view((*orig_shape[:-1], int(wq.shape[0])))
        k_ret = (k.to(dtype=out_dtype) if k.dtype != out_dtype else k).view((*orig_shape[:-1], int(wk.shape[0])))
        v_ret = (v.to(dtype=out_dtype) if v.dtype != out_dtype else v).view((*orig_shape[:-1], int(wv.shape[0])))
        return (
            x_sum_2d.view(orig_shape) if has_res else x_sum_2d,
            (y_2d.to(dtype=out_dtype) if y_2d.dtype != out_dtype else y_2d).view(orig_shape) if return_y else y_2d,
            q_ret,
            k_ret,
            v_ret,
        )

    @staticmethod
    def backward(ctx: Any, gx_sum, gy_opt, gq, gk, gv):
        (
            x_eff, norm_w, rstd, h_col_t, sh_col,
            wq_c, swq_c, wk_c, swk_c, wv_c, swv_c,
        ) = ctx.saved_tensors
        (
            orig_shape, M, D, has_res, return_y, tdt, x_dt, res_dt, nw_dt, wq_dt, wk_dt, wv_dt,
            x_req, wq_req, wk_req, wv_req, eps,
        ) = ctx.meta
        empty = _w13_empty_sentinel(x_eff.device, tdt)
        dwq = dwk = dwv = None
        dhs: list[torch.Tensor] = []

        with torch.amp.autocast("cuda", enabled=False):
            for g_i, w_c, sw_c, w_req, w_dt, idx in (
                (gq, wq_c, swq_c, wq_req, wq_dt, 0),
                (gk, wk_c, swk_c, wk_req, wk_dt, 1),
                (gv, wv_c, swv_c, wv_req, wv_dt, 2),
            ):
                if g_i is None or not (x_req or w_req):
                    continue
                g_2d = (g_i.to(dtype=tdt) if g_i.dtype != tdt else g_i).reshape(M, g_i.shape[-1]).contiguous()
                gr, sgr, gc, sgc = _exec_w13_mxfp8_quant(g_2d, False, x_req, w_req)
                if w_req:
                    dw = _g9._mxfp8_wgrad_mm_v2(gc, sgc, h_col_t, sh_col, w_dt)
                    if idx == 0:
                        dwq = dw
                    elif idx == 1:
                        dwk = dw
                    else:
                        dwv = dw
                if x_req:
                    dh = _g9._mxfp8_scaled_mm_v2(gr, sgr, w_c.t(), sw_c, output_dtype=tdt)
                    if dh.shape[0] != M:
                        dh = dh.narrow(0, 0, M)
                    dhs.append(dh)

            if x_req and return_y and gy_opt is not None and gy_opt.numel() > 0:
                gy_dt = gy_opt.dtype if gy_opt.dtype in (torch.float32, torch.float64) else tdt
                dhs.append((gy_opt.to(dtype=gy_dt) if gy_opt.dtype != gy_dt else gy_opt).reshape(M, D).contiguous())

            dx = dres = dnw = None
            if x_req:
                has_dsum = bool(has_res and gx_sum is not None and gx_sum.numel() > 0)
                hp_dsum = has_dsum and (
                    gx_sum.dtype == torch.float64
                    or (gx_sum.dtype == torch.float32 and x_eff.dtype in (torch.bfloat16, torch.float16))
                )
                dsum_dt = gx_sum.dtype if hp_dsum else x_eff.dtype
                dsum_2d = (
                    (gx_sum.to(dtype=dsum_dt) if gx_sum.dtype != dsum_dt else gx_sum).reshape(M, D).contiguous()
                    if has_dsum
                    else empty
                )
                out_fp32 = bool(
                    hp_dsum
                    or any(dh_i.dtype in (torch.float32, torch.float64) for dh_i in dhs)
                    or x_dt in (torch.float32, torch.float64)
                    or (has_res and res_dt in (torch.float32, torch.float64))
                )
                if dhs:
                    n_dy = len(dhs)
                    while len(dhs) < 4:
                        dhs.append(empty)
                    dx_2d, dnw_raw = _exec_w13_rmsnorm_bwd_multi(
                        x_eff, norm_w, dhs[0], dhs[1], dhs[2], dhs[3], dsum_2d, rstd,
                        n_dy >= 2, n_dy >= 3, n_dy >= 4, bool(has_dsum), out_fp32=out_fp32, eps=float(eps),
                    )
                else:
                    dx_2d = gx_sum.reshape(M, D) if has_dsum else torch.zeros_like(x_eff)
                    dnw_raw = torch.zeros_like(norm_w)
                if ctx.needs_input_grad[0]:
                    dx = dx_2d.view(orig_shape).to(dtype=x_dt) if dx_2d.dtype != x_dt else dx_2d.view(orig_shape)
                if has_res and ctx.needs_input_grad[1]:
                    dres = dx_2d.view(orig_shape).to(dtype=res_dt) if dx_2d.dtype != res_dt else dx_2d.view(orig_shape)
                if ctx.needs_input_grad[2]:
                    dnw = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return dx, dres, dnw, dwq, dwk, dwv, None, None, None


_W13SharedQKVMXFP8FnImpl.__name__ = "_W13SharedQKVMXFP8Fn"


class _W13SharedQKVMXFP8Fn:
    forward = staticmethod(_W13SharedQKVMXFP8FnImpl.forward)
    backward = staticmethod(_W13SharedQKVMXFP8FnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if _g_sm103._gluon_has_oob_fake_cuda(*args):
            x_in, res_in, norm_w, wq, wk, wv, eps, return_y, _grad_en = args
            return _g_sm103._gluon_fake_shared_qkv(x_in, res_in, norm_w, wq, wk, wv, float(eps), bool(return_y))
        with (torch.no_grad() if _g_sm103._gluon_has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _W13SharedQKVMXFP8FnImpl.apply(*args)


class _W13MXFP8LinearFnImpl(torch.autograd.Function):
    """Wave-13 standalone MXFP8 `FP8Linear` using `48K`/`80K` Gluon TMA (`2.04x` BF16 / `1.67x` FP32!)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_in: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None,
        need_dx: bool,
        need_dw: bool,
        need_db: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        orig_shape = x_in.shape
        K = int(orig_shape[-1])
        M = x_in.numel() // K
        x_2d = x_in.reshape(M, K).contiguous()
        need_bwd = bool(need_dx or need_dw or need_db)
        empty = _w13_empty_sentinel(x_2d.device, x_2d.dtype)

        with torch.amp.autocast("cuda", enabled=False):
            x_row, sx_row, x_col_t, sx_col = _exec_w13_mxfp8_quant(x_2d, False, True, bool(need_dw))
            w_row, sw_row, w_col_t, sw_col = _exec_w13_mxfp8_quant(w, False, True, bool(need_dx), is_weight=True)
            y = _g9._mxfp8_scaled_mm_v2(x_row, sx_row, w_row.t(), sw_row)
            del x_row, sx_row, w_row, sw_row
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)
            y_out = y.view(*orig_shape[:-1], int(w.shape[0]))
            if bias is not None:
                y_out = y_out + bias.to(dtype=y_out.dtype)

        if need_bwd:
            _g_sm103._gluon_save_for_bwd(
                ctx,
                x_col_t if need_dw else empty,
                sx_col if need_dw else empty,
                w_col_t if need_dx else empty,
                sw_col if need_dx else empty,
            )
            ctx.meta = (orig_shape, M, x_in.dtype, w.dtype, bias.dtype if bias is not None else None)
        return y_out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_db = bool(ctx.needs_input_grad[2])
        if grad_out is None or not (need_dx or need_dw or need_db):
            return None, None, None, None, None, None

        x_col_t, sx_col, w_col_t, sw_col = ctx.saved_tensors
        orig_shape, M, x_dt, w_dt, b_dt = ctx.meta
        dy_2d = grad_out.reshape(M, grad_out.shape[-1]).contiguous()
        dx = dw = db = None

        with torch.amp.autocast("cuda", enabled=False):
            if need_dx or need_dw:
                dy_row, sdy_row, dy_col_t, sdy_col = _exec_w13_mxfp8_quant(dy_2d, False, need_dx, need_dw)
                if need_dx:
                    dx_2d = _g9._mxfp8_scaled_mm_v2(dy_row, sdy_row, w_col_t.t(), sw_col)
                    if dx_2d.shape[0] != M:
                        dx_2d = dx_2d.narrow(0, 0, M)
                    if dx_2d.dtype != x_dt:
                        dx_2d = dx_2d.to(dtype=x_dt)
                    dx = dx_2d.view(orig_shape)
                if need_dw:
                    dw = _g9._mxfp8_wgrad_mm_v2(dy_col_t, sdy_col, x_col_t, sx_col, w_dt)
            if need_db and b_dt is not None:
                db = dy_2d.float().sum(dim=0).to(dtype=b_dt)

        return dx, dw, db, None, None, None


_W13MXFP8LinearFnImpl.__name__ = "_W13MXFP8LinearFn"


class _W13MXFP8LinearFn:
    forward = staticmethod(_W13MXFP8LinearFnImpl.forward)
    backward = staticmethod(_W13MXFP8LinearFnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if (not _g_sm103._gluon_is_tracing_or_compiling()) and _g_sm103._gluon_has_oob_fake_cuda(*args):
            x_in, w, bias, *_rest = args
            if _g_sm103._gluon_has_oob_initialized_cuda_fake(x_in, w, bias):
                want_g = bool(torch.is_grad_enabled() and (x_in.requires_grad or w.requires_grad or (bias is not None and bias.requires_grad)))
                return _g_sm103._gluon_make_oob_fake_out((*x_in.shape[:-1], int(w.shape[0])), x_in.device, torch.bfloat16, want_g, x_in)
            with _g_sm103._gluon_fake_mode_ctx(x_in, w, bias):
                xc, wc = _g_sm103._gluon_clone_if_inf(x_in), _g_sm103._gluon_clone_if_inf(w)
                bc = _g_sm103._gluon_clone_if_inf(bias).float() if bias is not None else None
                return F.linear(xc.float(), wc.float(), bc).to(dtype=torch.bfloat16)
        with (torch.no_grad() if _g_sm103._gluon_has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _W13MXFP8LinearFnImpl.apply(*args)


class _W13BHLDOutProjMXFP8FnImpl(torch.autograd.Function):
    """Wave-13 Attention `wo` MXFP8 using zero-copy BLHD -> 48K 4xSM TMA (`2.04x`!)."""

    @staticmethod
    def forward(ctx: Any, attn_bhld: torch.Tensor, wo: torch.Tensor, need_dx: bool, need_dw: bool) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        B, H, L, D = attn_bhld.shape
        M = B * L
        need_bwd = bool(need_dx or need_dw)
        empty = _w13_empty_sentinel(attn_bhld.device, attn_bhld.dtype)

        with torch.amp.autocast("cuda", enabled=False):
            a_row, sa_row, a_col_t, sa_col = _exec_w13_mxfp8_bhld_to_blc(attn_bhld, bool(need_dw))
            w_row, sw_row, w_col_t, sw_col = _exec_w13_mxfp8_quant(wo, False, True, bool(need_dx), is_weight=True)
            y = _g9._mxfp8_scaled_mm_v2(a_row, sa_row, w_row.t(), sw_row)
            del a_row, sa_row, w_row, sw_row
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)
            y_blc = y.view(B, L, int(wo.shape[0]))

        if need_bwd:
            _g_sm103._gluon_save_for_bwd(
                ctx,
                a_col_t if need_dw else empty,
                sa_col if need_dw else empty,
                w_col_t if need_dx else empty,
                sw_col if need_dx else empty,
            )
            ctx.meta = (B, H, L, D, attn_bhld.dtype, wo.dtype)
        return y_blc

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if grad_out is None or not (need_dx or need_dw):
            return None, None, None, None

        a_col_t, sa_col, w_col_t, sw_col = ctx.saved_tensors
        B, H, L, D, x_dt, w_dt = ctx.meta
        M = B * L
        dy_2d = grad_out.reshape(M, grad_out.shape[-1]).contiguous()
        dx = dw = None

        with torch.amp.autocast("cuda", enabled=False):
            dy_row, sdy_row, dy_col_t, sdy_col = _exec_w13_mxfp8_quant(dy_2d, False, need_dx, need_dw)
            if need_dx:
                dx_2d = _g9._mxfp8_scaled_mm_v2(dy_row, sdy_row, w_col_t.t(), sw_col)
                if dx_2d.shape[0] != M:
                    dx_2d = dx_2d.narrow(0, 0, M)
                if dx_2d.dtype != x_dt:
                    dx_2d = dx_2d.to(dtype=x_dt)
                dx = dx_2d.view(B, L, H, D).transpose(1, 2)
            if need_dw:
                dw = _g9._mxfp8_wgrad_mm_v2(dy_col_t, sdy_col, a_col_t, sa_col, w_dt)

        return dx, dw, None, None


_W13BHLDOutProjMXFP8FnImpl.__name__ = "_W13BHLDOutProjMXFP8Fn"


class _W13BHLDOutProjMXFP8Fn:
    forward = staticmethod(_W13BHLDOutProjMXFP8FnImpl.forward)
    backward = staticmethod(_W13BHLDOutProjMXFP8FnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if (not _g_sm103._gluon_is_tracing_or_compiling()) and _g_sm103._gluon_has_oob_fake_cuda(*args):
            attn_bhld, wo, *_rest = args
            B_i, H_i, L_i, D_i = attn_bhld.shape
            if _g_sm103._gluon_has_oob_initialized_cuda_fake(attn_bhld, wo):
                want_g = bool(torch.is_grad_enabled() and (attn_bhld.requires_grad or wo.requires_grad))
                return _g_sm103._gluon_make_oob_fake_out((int(B_i), int(L_i), int(wo.shape[0])), attn_bhld.device, torch.bfloat16, want_g, attn_bhld)
            with _g_sm103._gluon_fake_mode_ctx(attn_bhld, wo):
                ac, wc = _g_sm103._gluon_clone_if_inf(attn_bhld), _g_sm103._gluon_clone_if_inf(wo)
                x_2d = ac.transpose(1, 2).reshape(B_i * L_i, H_i * D_i).float()
                return F.linear(x_2d, wc.float()).to(dtype=torch.bfloat16).view(B_i, L_i, int(wc.shape[0]))
        with (torch.no_grad() if _g_sm103._gluon_has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _W13BHLDOutProjMXFP8FnImpl.apply(*args)


class _W13FastNVFP4MLPFnImpl(torch.autograd.Function):
    """Wave-13 NVFP4 `(Add+RMSNorm2) + ReLU^2 MLP`: C-cached dispatch + Persistent RMSNorm Bwd (Pillar 4)
    composing seamlessly with pure-lossless `second_opt` OR `79a303c` Gluon v2 OR `e4f7ebb` Option-2 FP8 `h_pos`!"""

    @staticmethod
    def forward(
        ctx: Any,
        x_base: torch.Tensor,
        mix_delta: torch.Tensor,
        norm_w: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        amax_ring: torch.Tensor | None,
        eps: float,
        use_rht: bool,
        use_bwd_sr: bool,
        use_gluon_v2: bool,
        use_opt2_fp8_hpos: bool,
        headroom_hpos: float,
        grad_enabled: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        orig_shape = x_base.shape
        if tuple(mix_delta.shape) != tuple(orig_shape) or mix_delta.device != x_base.device:
            raise ValueError(
                f"mix_delta {tuple(mix_delta.shape)}@{mix_delta.device} != x_base {tuple(orig_shape)}@{x_base.device}"
            )
        D = int(orig_shape[-1])
        _w13_validate_rmsnorm_weight(norm_w, D, x_base.device)
        M = x_base.numel() // D
        target_dtype = _w13_resolve_cuda_sum_dtype(x_base, mix_delta, True)
        out_dtype = _w13_resolve_cuda_out_dtype(x_base, target_dtype)
        mm_dtype = torch.float32 if out_dtype == torch.float64 else out_dtype
        x_2d = (x_base.to(dtype=target_dtype) if x_base.dtype != target_dtype else x_base).reshape(M, D).contiguous()
        res_2d = (mix_delta.to(dtype=target_dtype) if mix_delta.dtype != target_dtype else mix_delta).reshape(M, D).contiguous()

        x_req = x_base.requires_grad or mix_delta.requires_grad or norm_w.requires_grad
        w1_req = w1.requires_grad
        w2_req = w2.requires_grad
        eff_grad = _g_sm103._gluon_grad_or_reentrant_fwd(bool(grad_enabled))
        need_bwd = eff_grad and (x_req or w1_req or w2_req)
        save_bwd = bool(grad_enabled) and need_bwd
        save_h = bool(save_bwd and (x_req or w1_req))
        if amax_ring is not None:
            _w13_validate_amax_ring(
                amax_ring,
                _so_nv4m.SITE_DH,
                min_sites=_so_nv4m.NVFP4_RING_NUM_SITES,
                dev=x_base.device,
            )
        use_ring = amax_ring is not None
        force_exact = not need_bwd
        empty = _w13_empty_sentinel(x_2d.device, mm_dtype)
        # #962-3c: checkpoint recompute replays the original fwd's cold-exact choice per site (computed BEFORE any
        # quant call, since the cold exact path seeds the ring).
        ck_exact = _w13_ckpt_exact_site_mask(
            amax_ring, (_so_nv4m.SITE_W1, _so_nv4m.SITE_A, _so_nv4m.SITE_W2), use_ring and (not force_exact)
        )
        fx_w1 = force_exact or bool((ck_exact >> _so_nv4m.SITE_W1) & 1)
        fx_a = force_exact or bool((ck_exact >> _so_nv4m.SITE_A) & 1)
        fx_w2 = force_exact or bool((ck_exact >> _so_nv4m.SITE_W2) & 1)
        # #1266: honor upstream Gen-10 SR on forward-saved col operands (same sites & seed order as native/Gluon).
        sr_col = bool(need_bwd) and _w13_fwd_col_sr(use_bwd_sr)

        with torch.amp.autocast("cuda", enabled=False):
            ring_h_int, ring_h_t, eager_seeded_mask, fwd_ring, adv_gpu = _w13_enter_fwd_ring_or_sr(
                x_2d,
                amax_ring,
                use_ring=use_ring,
                rotate_ring=True,
                need_bwd=need_bwd,
                use_bwd_sr=bool(use_bwd_sr),
            )

            x_sum_2d, rstd, x_row, sx_row, x_col_t, sx_col, sx_gr, sx_gc = _w13_exec_add_rmsnorm_nvfp4_2stage_fast(
                x_2d, res_2d, norm_w, float(eps), True, True, bool(use_rht), bool(need_bwd and w1_req),
                use_gluon_v2=bool(use_gluon_v2), use_sr_col=sr_col,
                **({"_compile_adv_gpu_mode": adv_gpu} if adv_gpu else {}),
            )
            ring_arg = (
                fwd_ring
                if use_ring
                else (
                    torch.zeros((_so_nv4m.NVFP4_RING_NUM_SITES, _so_nv4m.NVFP4_RING_SLOTS), device=x_2d.device, dtype=torch.int32)
                    if use_opt2_fp8_hpos
                    else _w13_empty_sentinel(x_2d.device, torch.int32)
                )
            )
            if use_ring:
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _w13_exec_nvfp4_quant_delayed_fast(
                    w1, empty, fwd_ring, _so_nv4m.SITE_W1, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_W1],  # type: ignore[arg-type]
                    0, bool(use_rht), False, True, 0, True, bool(need_bwd and x_req), fx_w1,
                    use_gluon_v2=bool(use_gluon_v2), use_sr_col=sr_col, is_weight=True,
                )
            else:
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _w13_exec_nvfp4_quant_dual_auto_sr(
                    w1, empty, 0, bool(use_rht), False, True, bool(need_bwd and x_req),
                    use_sr_col=sr_col, is_weight=True,
                )

            h_pad = _g_sm103._nvfp4_scaled_mm_fast(x_row, sx_row, sx_gr, w1_row.t(), sw1_row, sw1_g, output_dtype=mm_dtype)
            del x_row, sx_row, sx_gr, w1_row, sw1_row
            h_2d = h_pad.narrow(0, 0, M) if h_pad.shape[0] != M else h_pad

            if use_opt2_fp8_hpos:
                a_row, sa_row, a_col_t, sa_col, sa_g, h_saved, s_hpos = _w13_exec_opt2_relu2_fwd_tmastore(
                    h_2d, ring_arg, _so_nv4m.SITE_A, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_A],  # type: ignore[arg-type]
                    float(headroom_hpos), bool(use_rht), True, bool(need_bwd and w2_req),
                    save_h, fx_a or (not use_ring), use_sr_col=sr_col,
                )
                del h_pad, h_2d
            else:
                if use_ring:
                    a_row, sa_row, a_col_t, sa_col, sa_g = _w13_exec_nvfp4_quant_delayed_fast(
                        h_2d, empty, fwd_ring, _so_nv4m.SITE_A, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_A],  # type: ignore[arg-type]
                        1, bool(use_rht), False, True, 0, True, bool(need_bwd and w2_req), fx_a,
                        use_gluon_v2=bool(use_gluon_v2), use_sr_col=sr_col,
                    )
                else:
                    a_row, sa_row, a_col_t, sa_col, sa_g = _w13_exec_nvfp4_quant_dual_auto_sr(
                        h_2d, empty, 1, bool(use_rht), False, True, bool(need_bwd and w2_req),
                        use_sr_col=sr_col,
                    )
                h_saved = h_2d if save_h else empty
                s_hpos = _w13_empty_sentinel(x_2d.device, torch.float32)

            if use_ring:
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _w13_exec_nvfp4_quant_delayed_fast(
                    w2, empty, fwd_ring, _so_nv4m.SITE_W2, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_W2],  # type: ignore[arg-type]
                    0, bool(use_rht), False, True, 0, True, bool(need_bwd and (x_req or w1_req)), fx_w2,
                    use_gluon_v2=bool(use_gluon_v2), use_sr_col=sr_col, is_weight=True,
                )
            else:
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _w13_exec_nvfp4_quant_dual_auto_sr(
                    w2, empty, 0, bool(use_rht), False, True, bool(need_bwd and (x_req or w1_req)),
                    use_sr_col=sr_col, is_weight=True,
                )

            y_pad = _g_sm103._nvfp4_scaled_mm_fast(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g, output_dtype=mm_dtype)
            del a_row, sa_row, w2_row, sw2_row
            y_2d = y_pad.narrow(0, 0, M) if y_pad.shape[0] != M else y_pad
            bwd_ring_snap, eager_seeded_mask = _w13_exec_snapshot_ring(
                fwd_ring, bool(need_bwd and use_ring), ring_h_int, ring_h_t, eager_seeded_mask, x_2d.device
            )

        if save_bwd:
            _g_sm103._gluon_save_for_bwd(
                ctx,
                x_sum_2d, rstd, norm_w, h_saved, s_hpos,
                x_col_t, sx_col, sx_gc,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
                ring_h_t, bwd_ring_snap,
            )
            ctx.meta = (
                orig_shape, M, D, use_ring, ring_h_int, eager_seeded_mask,
                bool(use_rht), bool(use_bwd_sr),
                bool(use_gluon_v2), bool(use_opt2_fp8_hpos),
                mm_dtype, x_base.dtype, mix_delta.dtype, w1.dtype, w2.dtype,
                x_req, w1_req, w2_req, float(eps),
            )

        y_out_2d = y_2d.to(dtype=out_dtype) if y_2d.dtype != out_dtype else y_2d
        return x_sum_2d.view(orig_shape), y_out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, grad_x_sum: torch.Tensor | None, grad_y: torch.Tensor | None):
        (
            x_sum_2d, rstd, norm_w, h_saved, s_hpos,
            x_col_t, sx_col, sx_gc,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
            ring_h_t, bwd_ring_snap,
        ) = ctx.saved_tensors
        (
            orig_shape, M, D, use_ring, ring_h_int, eager_seeded_mask,
            use_rht, use_bwd_sr, use_gluon_v2, use_opt2_fp8_hpos,
            tdt, x_dt, res_dt, w1_dt, w2_dt, x_req, w1_req, w2_req, eps,
        ) = ctx.meta
        empty = _w13_empty_sentinel(x_sum_2d.device, tdt)

        if grad_y is None:
            dx_sum = grad_x_sum.reshape(orig_shape) if grad_x_sum is not None else None
            return (
                dx_sum.to(x_dt) if (dx_sum is not None and ctx.needs_input_grad[0]) else None,
                dx_sum.to(res_dt) if (dx_sum is not None and ctx.needs_input_grad[1]) else None,
                None, None, None, None, None, None, None, None, None, None, None,
            )

        dy_2d = (grad_y.to(dtype=tdt) if grad_y.dtype != tdt else grad_y).reshape(M, D).contiguous()
        need_dx = bool(x_req)
        need_dw1 = bool(w1_req)
        need_dw2 = bool(w2_req)
        dw1 = dx_out = dnorm_w = None
        touched_mask = 0

        with torch.amp.autocast("cuda", enabled=False):
            bwd_ring_work = _w13_prepare_bwd_ring_work(bwd_ring_snap, eager_seeded_mask, ring_h_int, ring_h_t) if use_ring else bwd_ring_snap
            if use_ring:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _w13_exec_nvfp4_quant_delayed_fast(
                    dy_2d, empty, bwd_ring_work, _so_nv4m.SITE_DY, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_DY],
                    0, use_rht, use_bwd_sr, True, 0, bool(need_dx or need_dw1), need_dw2, False,
                    use_gluon_v2=use_gluon_v2,
                )
                if need_dx or need_dw1 or need_dw2:
                    touched_mask |= 1 << _so_nv4m.SITE_DY
            else:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _w13_exec_nvfp4_quant_dual_auto_sr(
                    dy_2d, empty, 0, use_rht, use_bwd_sr, bool(need_dx or need_dw1), need_dw2
                )

            dw2 = (
                _g_sm103._nvfp4_wgrad_scaled_mm_fast(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, w2_dt)
                if need_dw2
                else None
            )
            del dy_col_t, sdy_col

            if need_dx or need_dw1:
                da_pad = _g_sm103._nvfp4_scaled_mm_fast(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g, output_dtype=tdt)
                del dy_row, sdy_row
                da_2d = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad

                ring_arg = (
                    bwd_ring_work
                    if use_ring
                    else (
                        torch.zeros((_so_nv4m.NVFP4_RING_NUM_SITES, _so_nv4m.NVFP4_RING_SLOTS), device=x_sum_2d.device, dtype=torch.int32)
                        if use_opt2_fp8_hpos
                        else _w13_empty_sentinel(x_sum_2d.device, torch.int32)
                    )
                )
                if use_opt2_fp8_hpos:
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _w13_exec_opt2_dh_bwd_tmastore(
                        h_saved, s_hpos, da_2d, ring_arg,
                        _so_nv4m.SITE_DH, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_DH],
                        use_rht, use_bwd_sr, True, 0, need_dx, need_dw1, not use_ring,
                    )
                    if use_ring:
                        touched_mask |= 1 << _so_nv4m.SITE_DH
                elif use_ring:
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _w13_exec_nvfp4_quant_delayed_fast(
                        h_saved, da_2d, bwd_ring_work,
                        _so_nv4m.SITE_DH, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_DH],
                        2, use_rht, use_bwd_sr, True, 0, need_dx, need_dw1, False,
                        use_gluon_v2=use_gluon_v2,
                    )
                    touched_mask |= 1 << _so_nv4m.SITE_DH
                else:
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _w13_exec_nvfp4_quant_dual_auto_sr(
                        h_saved, da_2d, 2, use_rht, use_bwd_sr, need_dx, need_dw1
                    )
                del da_pad, da_2d

                if need_dw1:
                    dw1 = _g_sm103._nvfp4_wgrad_scaled_mm_fast(dh_col_t, sdh_col, sdh_g, x_col_t.t(), sx_col, sx_gc, w1_dt)
                del dh_col_t, sdh_col
                if need_dx:
                    dy_norm_pad = _g_sm103._nvfp4_scaled_mm_fast(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g, output_dtype=tdt)
                    del dh_row, sdh_row
                    dy_norm = dy_norm_pad.narrow(0, 0, M) if dy_norm_pad.shape[0] != M else dy_norm_pad
                    has_dsum = grad_x_sum is not None
                    hp_dsum = has_dsum and (
                        grad_x_sum.dtype == torch.float64
                        or (grad_x_sum.dtype == torch.float32 and x_sum_2d.dtype in (torch.bfloat16, torch.float16))
                    )
                    dsum_dt = grad_x_sum.dtype if hp_dsum else x_sum_2d.dtype
                    dsum_2d = (
                        (grad_x_sum.to(dtype=dsum_dt) if grad_x_sum.dtype != dsum_dt else grad_x_sum).reshape(M, D).contiguous()
                        if has_dsum
                        else empty
                    )
                    out_fp32 = bool(hp_dsum or x_dt in (torch.float32, torch.float64) or res_dt in (torch.float32, torch.float64))
                    dx_2d, dnorm_w = _exec_w13_rmsnorm_bwd_multi(
                        x_sum_2d, norm_w, dy_norm, empty, empty, empty, dsum_2d, rstd,
                        False, False, False, bool(has_dsum), out_fp32=out_fp32, eps=float(eps),
                    )
                    dx_out = dx_2d.view(orig_shape)

            gx = dx_out.to(x_dt) if (dx_out is not None and ctx.needs_input_grad[0]) else None
            gr = dx_out.to(res_dt) if (dx_out is not None and ctx.needs_input_grad[1]) else None
            gw = dnorm_w if ctx.needs_input_grad[2] else None
            out_grads: list[torch.Tensor | None] = [gx, gr, gw, dw1, dw2]
            if use_ring:
                _w13_exec_commit_bwd_ring_grads(
                    out_grads, ring_h_int, ring_h_t, bwd_ring_snap, bwd_ring_work, touched_mask, eager_seeded_mask
                )

        return (out_grads[0], out_grads[1], out_grads[2], out_grads[3], out_grads[4], None, None, None, None, None, None, None, None)


_W13FastNVFP4MLPFnImpl.__name__ = "_W13FastNVFP4MLPFn"


class _W13FastNVFP4MLPFn:
    forward = staticmethod(_W13FastNVFP4MLPFnImpl.forward)
    backward = staticmethod(_W13FastNVFP4MLPFnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if _g_sm103._gluon_has_oob_fake_cuda(*args):
            x_base, mix_delta, norm_w, w1, w2, _ring, eps, *_rest = args
            return _g_sm103._gluon_fake_add_rmsnorm_relu2_mlp(x_base, mix_delta, norm_w, w1, w2, float(eps))
        with (torch.no_grad() if _g_sm103._gluon_has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _W13FastNVFP4MLPFnImpl.apply(*args)


class _W13FastSharedQKVNVFP4FnImpl(torch.autograd.Function):
    """Wave-13 NVFP4 `(Add+)RMSNorm1 + Shared QKV`: Persistent RMSNorm Bwd (Pillar 4) + pure-lossless/Gluon v2 parity!"""

    @staticmethod
    def forward(
        ctx: Any,
        x_in: torch.Tensor,
        res_in: torch.Tensor | None,
        norm_w: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        amax_ring: torch.Tensor | None,
        eps: float,
        return_y: bool,
        use_rht: bool,
        use_bwd_sr: bool,
        use_delayed_amax: bool,
        use_packed_fwd: bool,
        use_gluon_v2: bool,
        grad_enabled: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        orig_shape = x_in.shape
        D = int(orig_shape[-1])
        M = x_in.numel() // D
        has_res = res_in is not None
        if has_res and res_in is not None:
            if tuple(res_in.shape) != tuple(orig_shape) or res_in.device != x_in.device:
                raise ValueError(f"res_in {tuple(res_in.shape)}@{res_in.device} != x_in {tuple(orig_shape)}@{x_in.device}")
        _w13_validate_rmsnorm_weight(norm_w, D, x_in.device)
        if bool(use_delayed_amax) and amax_ring is not None:
            _w13_validate_amax_ring(
                amax_ring,
                _so_nv4q.QKV_SITE_DQKV,
                min_sites=_so_nv4q.NVFP4_QKV_RING_NUM_SITES,
                dev=x_in.device,
            )
        target_dtype = _w13_resolve_cuda_sum_dtype(x_in, res_in, has_res)
        out_dtype = _w13_resolve_cuda_out_dtype(x_in, target_dtype)
        mm_dtype = torch.float32 if out_dtype == torch.float64 else out_dtype
        x_2d = (x_in.to(dtype=target_dtype) if x_in.dtype != target_dtype else x_in).reshape(M, D).contiguous()
        res_2d = (
            (res_in.to(dtype=target_dtype) if res_in.dtype != target_dtype else res_in).reshape(M, D).contiguous()
            if has_res and res_in is not None
            else x_2d
        )
        eff_grad = _g_sm103._gluon_grad_or_reentrant_fwd(bool(grad_enabled))
        need_dh = eff_grad and any(t is not None and t.requires_grad for t in (x_in, res_in, norm_w))
        need_any_dw = eff_grad and any(t.requires_grad for t in (wq, wk, wv))
        need_bwd = need_dh or need_any_dw
        save_bwd = bool(grad_enabled) and need_bwd
        use_ring = bool(use_delayed_amax and amax_ring is not None)
        force_exact = not need_bwd
        empty = _w13_empty_sentinel(x_2d.device, mm_dtype)
        # #962-3c: replay the original fwd's per-site cold-exact choice (and packed-vs-separate layout) in recompute.
        ck_exact = _w13_ckpt_exact_site_mask(
            amax_ring,
            (_so_nv4q.QKV_SITE_WQ, _so_nv4q.QKV_SITE_WK, _so_nv4q.QKV_SITE_WV, _so_nv4q.QKV_SITE_WQKV),
            use_ring and (not force_exact),
        )
        fx_wq = force_exact or bool((ck_exact >> _so_nv4q.QKV_SITE_WQ) & 1)
        fx_wk = force_exact or bool((ck_exact >> _so_nv4q.QKV_SITE_WK) & 1)
        fx_wv = force_exact or bool((ck_exact >> _so_nv4q.QKV_SITE_WV) & 1)
        ck_wqkv_cold = bool((ck_exact >> _so_nv4q.QKV_SITE_WQKV) & 1)
        # #1266: honor upstream Gen-10 SR on forward-saved col operands (same sites & seed order as native/Gluon).
        sr_col = bool(need_bwd) and _w13_fwd_col_sr(use_bwd_sr)

        with torch.amp.autocast("cuda", enabled=False):
            ring_h_int, ring_h_t, eager_seeded_mask, fwd_ring, adv_gpu = _w13_enter_fwd_ring_or_sr(
                x_2d,
                amax_ring,
                use_ring=use_ring,
                rotate_ring=True,
                need_bwd=need_bwd,
                use_bwd_sr=bool(use_bwd_sr),
            )

            x_sum_opt, y_2d, rstd, h_row, sh_row, h_col_t, sh_col, sh_gr, sh_gc = _w13_exec_qkv_rmsnorm_nvfp4_fast(
                x_2d, res_2d, norm_w, float(eps), has_res, bool(return_y), bool(use_rht), True, need_any_dw,
                use_sr_col=sr_col,
                **({"_compile_adv_gpu_mode": adv_gpu} if adv_gpu else {}),
            )
            x_sum_2d = x_sum_opt if has_res else x_2d

            same_qkv = (
                wq.shape == wk.shape == wv.shape
                and wq.dtype == wk.dtype == wv.dtype
                and (wq.shape[0] % 128 == 0)
                and (wq.shape[1] % 64 == 0)
            )
            packed_w = bool(
                use_ring
                and (not force_exact)
                and same_qkv
                and (not ck_wqkv_cold)
                and (not _g_sm103._gluon_is_tracing_or_compiling())
                and _g_sm103._gluon_is_ring_site_seeded(fwd_ring, _so_nv4q.QKV_SITE_WQKV)  # type: ignore[arg-type]
            )
            seed_wqkv_on_bwd = False

            if packed_w:
                wqkv_r, swqkv_r, wqkv_c, swqkv_c, swqkv_g = _w13_exec_nvfp4_batched3_tmastore(
                    wq, wk, wv, fwd_ring, _so_nv4q.QKV_SITE_WQKV,  # type: ignore[arg-type]
                    _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WQKV],
                    0, bool(use_rht), False, True, 0, True, need_dh, False,
                    use_gluon_v2=bool(use_gluon_v2), use_sr_col=sr_col,
                )
                if use_packed_fwd:
                    N_out = int(wq.shape[0])
                    w_cat = wqkv_r.view(3 * N_out, wqkv_r.shape[2])
                    sw_cat = swqkv_r.view(3 * swqkv_r.shape[1], swqkv_r.shape[2])
                    qkv_pad = _g_sm103._nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, w_cat.t(), sw_cat, swqkv_g, output_dtype=mm_dtype)
                    qkv_m = qkv_pad.narrow(0, 0, M) if qkv_pad.shape[0] != M else qkv_pad
                    q_2d, k_2d, v_2d = _g_sm103._gluon_split3_2d(qkv_m)
                else:
                    q_pad = _g_sm103._nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wqkv_r.select(0, 0).t(), swqkv_r.select(0, 0), swqkv_g, output_dtype=mm_dtype)
                    k_pad = _g_sm103._nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wqkv_r.select(0, 1).t(), swqkv_r.select(0, 1), swqkv_g, output_dtype=mm_dtype)
                    v_pad = _g_sm103._nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wqkv_r.select(0, 2).t(), swqkv_r.select(0, 2), swqkv_g, output_dtype=mm_dtype)
                    q_2d = q_pad.narrow(0, 0, M) if q_pad.shape[0] != M else q_pad
                    k_2d = k_pad.narrow(0, 0, M) if k_pad.shape[0] != M else k_pad
                    v_2d = v_pad.narrow(0, 0, M) if v_pad.shape[0] != M else v_pad
                q_out = (q_2d.to(dtype=out_dtype) if q_2d.dtype != out_dtype else q_2d).view(*orig_shape[:-1], int(wq.shape[0]))
                k_out = (k_2d.to(dtype=out_dtype) if k_2d.dtype != out_dtype else k_2d).view(*orig_shape[:-1], int(wk.shape[0]))
                v_out = (v_2d.to(dtype=out_dtype) if v_2d.dtype != out_dtype else v_2d).view(*orig_shape[:-1], int(wv.shape[0]))
                bwd_ring_snap, eager_seeded_mask = _w13_exec_snapshot_ring(
                    fwd_ring, bool(need_bwd and use_ring), ring_h_int, ring_h_t, eager_seeded_mask, x_2d.device
                )
                if save_bwd:
                    _g_sm103._gluon_save_for_bwd(
                        ctx,
                        x_sum_2d, rstd, norm_w,
                        h_col_t, sh_col, sh_gc,
                        wqkv_c, swqkv_c, swqkv_g,
                        ring_h_t, bwd_ring_snap,
                    )
            else:
                if use_ring:
                    wq_r, swq_r, wq_c, swq_c, swq_g = _w13_exec_nvfp4_quant_delayed_fast(
                        wq, empty, fwd_ring, _so_nv4q.QKV_SITE_WQ, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WQ],  # type: ignore[arg-type]
                        0, bool(use_rht), False, True, 0, True, need_dh, fx_wq, use_gluon_v2=bool(use_gluon_v2),
                        use_sr_col=sr_col, is_weight=True,
                    )
                    wk_r, swk_r, wk_c, swk_c, swk_g = _w13_exec_nvfp4_quant_delayed_fast(
                        wk, empty, fwd_ring, _so_nv4q.QKV_SITE_WK, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WK],  # type: ignore[arg-type]
                        0, bool(use_rht), False, True, 0, True, need_dh, fx_wk, use_gluon_v2=bool(use_gluon_v2),
                        use_sr_col=sr_col, is_weight=True,
                    )
                    wv_r, swv_r, wv_c, swv_c, swv_g = _w13_exec_nvfp4_quant_delayed_fast(
                        wv, empty, fwd_ring, _so_nv4q.QKV_SITE_WV, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WV],  # type: ignore[arg-type]
                        0, bool(use_rht), False, True, 0, True, need_dh, fx_wv, use_gluon_v2=bool(use_gluon_v2),
                        use_sr_col=sr_col, is_weight=True,
                    )
                    if (not force_exact) and same_qkv and (not _w13_is_capturing(x_2d)):
                        seed_wqkv_on_bwd = True
                else:
                    wq_r, swq_r, wq_c, swq_c, swq_g = _w13_exec_nvfp4_quant_dual_auto_sr(
                        wq, empty, 0, bool(use_rht), False, True, need_dh, use_sr_col=sr_col, is_weight=True
                    )
                    wk_r, swk_r, wk_c, swk_c, swk_g = _w13_exec_nvfp4_quant_dual_auto_sr(
                        wk, empty, 0, bool(use_rht), False, True, need_dh, use_sr_col=sr_col, is_weight=True
                    )
                    wv_r, swv_r, wv_c, swv_c, swv_g = _w13_exec_nvfp4_quant_dual_auto_sr(
                        wv, empty, 0, bool(use_rht), False, True, need_dh, use_sr_col=sr_col, is_weight=True
                    )
                q_pad = _g_sm103._nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wq_r.t(), swq_r, swq_g, output_dtype=mm_dtype)
                k_pad = _g_sm103._nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wk_r.t(), swk_r, swk_g, output_dtype=mm_dtype)
                v_pad = _g_sm103._nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wv_r.t(), swv_r, swv_g, output_dtype=mm_dtype)
                q_2d_u = q_pad.narrow(0, 0, M) if q_pad.shape[0] != M else q_pad
                k_2d_u = k_pad.narrow(0, 0, M) if k_pad.shape[0] != M else k_pad
                v_2d_u = v_pad.narrow(0, 0, M) if v_pad.shape[0] != M else v_pad
                q_out = (q_2d_u.to(dtype=out_dtype) if q_2d_u.dtype != out_dtype else q_2d_u).view(*orig_shape[:-1], int(wq.shape[0]))
                k_out = (k_2d_u.to(dtype=out_dtype) if k_2d_u.dtype != out_dtype else k_2d_u).view(*orig_shape[:-1], int(wk.shape[0]))
                v_out = (v_2d_u.to(dtype=out_dtype) if v_2d_u.dtype != out_dtype else v_2d_u).view(*orig_shape[:-1], int(wv.shape[0]))
                bwd_ring_snap, eager_seeded_mask = _w13_exec_snapshot_ring(
                    fwd_ring, bool(need_bwd and use_ring), ring_h_int, ring_h_t, eager_seeded_mask, x_2d.device
                )
                if save_bwd:
                    _g_sm103._gluon_save_for_bwd(
                        ctx,
                        x_sum_2d, rstd, norm_w,
                        h_col_t, sh_col, sh_gc,
                        wq_c, swq_c, swq_g,
                        wk_c, swk_c, swk_g,
                        wv_c, swv_c, swv_g,
                        ring_h_t, bwd_ring_snap,
                    )

        if save_bwd:
            ctx.meta = (
                orig_shape, M, D, has_res, bool(return_y), use_ring, ring_h_int, eager_seeded_mask,
                packed_w, seed_wqkv_on_bwd,
                bool(use_rht), bool(use_bwd_sr), bool(use_gluon_v2), mm_dtype,
                x_in.dtype, res_in.dtype if has_res and res_in is not None else x_in.dtype,
                wq.dtype, wk.dtype, wv.dtype, int(wq.shape[0]), float(eps),
            )

        x_sum_ret = x_sum_2d.view(orig_shape) if has_res else _w13_empty_sentinel(x_2d.device, target_dtype)
        y_ret = (
            (y_2d.to(dtype=out_dtype) if y_2d.dtype != out_dtype else y_2d).view(orig_shape)
            if return_y
            else _w13_empty_sentinel(x_2d.device, out_dtype)
        )
        if not return_y:
            ctx.mark_non_differentiable(y_ret)
        if not has_res:
            ctx.mark_non_differentiable(x_sum_ret)
        return x_sum_ret, y_ret, q_out, k_out, v_out

    @staticmethod
    def backward(ctx: Any, gx_sum, gy_opt, gq, gk, gv):
        (
            orig_shape, M, D, has_res, return_y, use_ring, ring_h_int, eager_seeded_mask,
            packed_w, seed_wqkv_on_bwd,
            use_rht, use_bwd_sr, use_gluon_v2, tdt,
            x_dt, res_dt, wq_dt, wk_dt, wv_dt, Dq, eps,
        ) = ctx.meta
        *saved, ring_h_t, bwd_ring_snap = ctx.saved_tensors
        empty = _w13_empty_sentinel(saved[0].device, tdt)
        need_dx = any(ctx.needs_input_grad[:3])
        touched_mask = 0

        with torch.amp.autocast("cuda", enabled=False):
            bwd_ring_work = _w13_prepare_bwd_ring_work(bwd_ring_snap, eager_seeded_mask, ring_h_int, ring_h_t) if use_ring else bwd_ring_snap
            use_packed3_dg = (
                packed_w
                and use_ring
                and gq is not None
                and gk is not None
                and gv is not None
                and (Dq % 128 == 0)
                and (not _g_sm103._gluon_is_tracing_or_compiling())
                and _g_sm103._gluon_is_ring_site_seeded(bwd_ring_work, _so_nv4q.QKV_SITE_DQKV)
            )

            if use_packed3_dg:
                x_sum_2d, rstd, norm_w, h_col_t, sh_col, sh_gc, wqkv_c, swqkv_c, swqkv_g = saved
                dq_2d = (gq.to(dtype=tdt) if gq.dtype != tdt else gq).reshape(M, Dq).contiguous()
                dk_2d = (gk.to(dtype=tdt) if gk.dtype != tdt else gk).reshape(M, Dq).contiguous()
                dv_2d = (gv.to(dtype=tdt) if gv.dtype != tdt else gv).reshape(M, Dq).contiguous()
                need_dw = any(ctx.needs_input_grad[3:6])
                dqkv_r, sdqkv_r, dqkv_c, sdqkv_c, sdqkv_g = _w13_exec_nvfp4_batched3_tmastore(
                    dq_2d, dk_2d, dv_2d, bwd_ring_work, _so_nv4q.QKV_SITE_DQKV,
                    _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_DQKV],
                    1, use_rht, use_bwd_sr, True, 0, need_dx, need_dw, False,
                    use_gluon_v2=use_gluon_v2,
                )
                if need_dx or need_dw:
                    touched_mask |= 1 << _so_nv4q.QKV_SITE_DQKV
                dwq = dwk = dwv = None
                if need_dw:
                    dwqkv = _g_sm103._nvfp4_wgrad_scaled_mm_fast(dqkv_c, sdqkv_c, sdqkv_g, h_col_t.t(), sh_col, sh_gc, wq_dt)
                    dwq = dwqkv.narrow(0, 0, Dq).contiguous() if ctx.needs_input_grad[3] else None
                    dwk = dwqkv.narrow(0, Dq, Dq).contiguous().to(wk_dt) if ctx.needs_input_grad[4] else None
                    dwv = dwqkv.narrow(0, 2 * Dq, Dq).contiguous().to(wv_dt) if ctx.needs_input_grad[5] else None
                dx_out = dnorm_w = None
                if need_dx:
                    dh_pad = _g_sm103._nvfp4_scaled_mm_fast(dqkv_r, sdqkv_r, sdqkv_g, wqkv_c.t(), swqkv_c, swqkv_g, output_dtype=tdt)
                    dh = dh_pad.narrow(0, 0, M) if dh_pad.shape[0] != M else dh_pad
                    has_y = return_y and gy_opt is not None and gy_opt.numel() > 0
                    gy_dt = gy_opt.dtype if (has_y and gy_opt.dtype in (torch.float32, torch.float64)) else tdt
                    dy_opt_2d = (gy_opt.to(dtype=gy_dt) if gy_opt.dtype != gy_dt else gy_opt).reshape(M, D).contiguous() if has_y else empty
                    has_dsum = bool(has_res and gx_sum is not None)
                    hp_dsum = has_dsum and (
                        gx_sum.dtype == torch.float64
                        or (gx_sum.dtype == torch.float32 and x_sum_2d.dtype in (torch.bfloat16, torch.float16))
                    )
                    dsum_dt = gx_sum.dtype if hp_dsum else x_sum_2d.dtype
                    dsum_2d = (gx_sum.to(dtype=dsum_dt) if gx_sum.dtype != dsum_dt else gx_sum).reshape(M, D).contiguous() if has_dsum else empty
                    out_fp32 = bool(
                        hp_dsum
                        or (has_y and dy_opt_2d.dtype in (torch.float32, torch.float64))
                        or x_dt in (torch.float32, torch.float64)
                        or (has_res and res_dt in (torch.float32, torch.float64))
                    )
                    dx_2d, dnorm_w = _exec_w13_rmsnorm_bwd_multi(
                        x_sum_2d, norm_w, dh, dy_opt_2d if has_y else empty, empty, empty, dsum_2d, rstd,
                        has_y, False, False, bool(has_dsum), out_fp32=out_fp32, eps=float(eps),
                    )
                    dx_out = dx_2d.view(orig_shape)
            else:
                if packed_w:
                    x_sum_2d, rstd, norm_w, h_col_t, sh_col, sh_gc, wqkv_c, swqkv_c, swqkv_g = saved
                    if need_dx:
                        D_in, n3_half = wqkv_c.shape
                        n_half = n3_half // 3
                        num_c_t = _ceil_div(D_in, 128)
                        nr_a = swqkv_c.shape[1] // 12
                        sw_5d = swqkv_c.view(torch.uint8).view(num_c_t, 3, nr_a, 128, 4)
                        wq_c = wqkv_c.narrow(1, 0, n_half).contiguous()
                        wk_c = wqkv_c.narrow(1, n_half, n_half).contiguous()
                        wv_c = wqkv_c.narrow(1, 2 * n_half, n_half).contiguous()
                        swq_c = sw_5d.select(1, 0).contiguous().view(num_c_t * 128, nr_a * 4).view(torch.float8_e4m3fn)
                        swk_c = sw_5d.select(1, 1).contiguous().view(num_c_t * 128, nr_a * 4).view(torch.float8_e4m3fn)
                        swv_c = sw_5d.select(1, 2).contiguous().view(num_c_t * 128, nr_a * 4).view(torch.float8_e4m3fn)
                    else:
                        # #962-3a/#983-2: frozen input/norm (need_dx=False) -> fwd saved a 1-D `(0,)` col-major packed
                        # weight (need_col=False); it is never read without dx, so never unpack it.
                        wq_c = wk_c = wv_c = swq_c = swk_c = swv_c = empty
                    swq_g = swk_g = swv_g = swqkv_g
                else:
                    x_sum_2d, rstd, norm_w, h_col_t, sh_col, sh_gc, wq_c, swq_c, swq_g, wk_c, swk_c, swk_g, wv_c, swv_c, swv_g = saved
                dhs: list[torch.Tensor] = []
                dws: list[torch.Tensor | None] = []
                for idx_w, (g_i, wc_i, swc_i, swg_i, site_d, w_dt) in enumerate((
                    (gq, wq_c, swq_c, swq_g, _so_nv4q.QKV_SITE_DQ, wq_dt),
                    (gk, wk_c, swk_c, swk_g, _so_nv4q.QKV_SITE_DK, wk_dt),
                    (gv, wv_c, swv_c, swv_g, _so_nv4q.QKV_SITE_DV, wv_dt),
                )):
                    need_w_i = bool(ctx.needs_input_grad[3 + idx_w])
                    if g_i is None or not (need_dx or need_w_i):
                        dws.append(None)
                        continue
                    g_2d = (g_i.to(dtype=tdt) if g_i.dtype != tdt else g_i).reshape(M, g_i.shape[-1]).contiguous()
                    if use_ring:
                        gr, sgr, gc, sgc, sgg = _w13_exec_nvfp4_quant_delayed_fast(
                            g_2d, empty, bwd_ring_work, site_d, _so_nv4q.DEFAULT_QKV_HEADROOMS[site_d],
                            0, use_rht, use_bwd_sr, True, 0, need_dx, need_w_i, False,
                            use_gluon_v2=use_gluon_v2,
                        )
                        touched_mask |= 1 << site_d
                    else:
                        gr, sgr, gc, sgc, sgg = _w13_exec_nvfp4_quant_dual_auto_sr(
                            g_2d, empty, 0, use_rht, use_bwd_sr, need_dx, need_w_i
                        )
                    dws.append(
                        _g_sm103._nvfp4_wgrad_scaled_mm_fast(gc, sgc, sgg, h_col_t.t(), sh_col, sh_gc, w_dt) if need_w_i else None
                    )
                    if need_dx:
                        dh_p = _g_sm103._nvfp4_scaled_mm_fast(gr, sgr, sgg, wc_i.t(), swc_i, swg_i, output_dtype=tdt)
                        dhs.append(dh_p.narrow(0, 0, M) if dh_p.shape[0] != M else dh_p)
                dwq, dwk, dwv = dws
                if return_y and gy_opt is not None and gy_opt.numel() > 0:
                    gy_dt = gy_opt.dtype if gy_opt.dtype in (torch.float32, torch.float64) else tdt
                    dhs.append((gy_opt.to(dtype=gy_dt) if gy_opt.dtype != gy_dt else gy_opt).reshape(M, D).contiguous())
                dx_out = dnorm_w = None
                if need_dx:
                    has_dsum = bool(has_res and gx_sum is not None)
                    hp_dsum = has_dsum and (
                        gx_sum.dtype == torch.float64
                        or (gx_sum.dtype == torch.float32 and x_sum_2d.dtype in (torch.bfloat16, torch.float16))
                    )
                    dsum_dt = gx_sum.dtype if hp_dsum else x_sum_2d.dtype
                    dsum_2d = (gx_sum.to(dtype=dsum_dt) if gx_sum.dtype != dsum_dt else gx_sum).reshape(M, D).contiguous() if has_dsum else empty
                    out_fp32 = bool(
                        hp_dsum
                        or any(dh_i.dtype in (torch.float32, torch.float64) for dh_i in dhs)
                        or x_dt in (torch.float32, torch.float64)
                        or (has_res and res_dt in (torch.float32, torch.float64))
                    )
                    if len(dhs) == 0:
                        dx_out = gx_sum.reshape(orig_shape) if has_dsum else None
                    else:
                        n_dy = min(len(dhs), 4)
                        while len(dhs) < 4:
                            dhs.append(empty)
                        dx_2d, dnorm_w = _exec_w13_rmsnorm_bwd_multi(
                            x_sum_2d, norm_w, dhs[0], dhs[1], dhs[2], dhs[3], dsum_2d, rstd,
                            n_dy >= 2, n_dy >= 3, n_dy >= 4, bool(has_dsum), out_fp32=out_fp32, eps=float(eps),
                        )
                        dx_out = dx_2d.view(orig_shape)

                all3_mask = (1 << _so_nv4q.QKV_SITE_DQ) | (1 << _so_nv4q.QKV_SITE_DK) | (1 << _so_nv4q.QKV_SITE_DV)
                if use_ring and (Dq % 128 == 0) and ((touched_mask & all3_mask) == all3_mask):
                    touched_mask |= _W13_COMMIT_SEED_DQKV

            if seed_wqkv_on_bwd and use_ring:
                touched_mask |= _W13_COMMIT_SEED_WQKV

            gx = dx_out.to(x_dt) if (dx_out is not None and ctx.needs_input_grad[0]) else None
            gr = dx_out.to(res_dt) if (dx_out is not None and has_res and ctx.needs_input_grad[1]) else None
            gw = dnorm_w if ctx.needs_input_grad[2] else None
            out_grads: list[torch.Tensor | None] = [gx, gr, gw, dwq, dwk, dwv]
            if use_ring:
                _w13_exec_commit_bwd_ring_grads(
                    out_grads, ring_h_int, ring_h_t, bwd_ring_snap, bwd_ring_work, touched_mask, eager_seeded_mask
                )

        return (out_grads[0], out_grads[1], out_grads[2], out_grads[3], out_grads[4], out_grads[5], None, None, None, None, None, None, None, None, None)


_W13FastSharedQKVNVFP4FnImpl.__name__ = "_W13FastSharedQKVNVFP4Fn"


class _W13FastSharedQKVNVFP4Fn:
    forward = staticmethod(_W13FastSharedQKVNVFP4FnImpl.forward)
    backward = staticmethod(_W13FastSharedQKVNVFP4FnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if _g_sm103._gluon_has_oob_fake_cuda(*args):
            x_in, res_in, norm_w, wq, wk, wv, _ring, eps, return_y, *_rest = args
            return _g_sm103._gluon_fake_shared_qkv(x_in, res_in, norm_w, wq, wk, wv, float(eps), bool(return_y))
        with (torch.no_grad() if _g_sm103._gluon_has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _W13FastSharedQKVNVFP4FnImpl.apply(*args)


class _W13FastNVFP4LinearFnImpl(torch.autograd.Function):
    """Wave-13 NVFP4 `wo` projection backed by `48 KiB` `4xSM` `64B` TMA-store (`1.72x-1.85x` BF16!) + direct `FP32` weight."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        amax_ring: torch.Tensor | None,
        site_x: int,
        site_w: int,
        site_dy: int,
        use_rht: bool,
        use_bwd_sr: bool,
        use_delayed_amax: bool,
        rotate_ring: bool,
        use_gluon_v2: bool,
        grad_enabled: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        orig_shape = x.shape
        K = int(orig_shape[-1])
        M = x.numel() // K
        N = int(weight.shape[0])
        if bool(use_delayed_amax) and amax_ring is not None:
            for s_chk in (int(site_x), int(site_w), int(site_dy)):
                _w13_validate_amax_ring(amax_ring, s_chk, dev=x.device)
        target_dtype = _w13_resolve_cuda_compute_dtype(x)
        x_2d = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).reshape(M, K).contiguous()
        x_req = x.requires_grad
        w_req = weight.requires_grad
        eff_grad = _g_sm103._gluon_grad_or_reentrant_fwd(bool(grad_enabled))
        need_bwd = eff_grad and (x_req or w_req)
        save_bwd = bool(grad_enabled) and need_bwd
        use_ring = bool(use_delayed_amax and amax_ring is not None)
        force_exact = not need_bwd
        empty = _w13_empty_sentinel(x_2d.device, target_dtype)
        # #962-3c: replay the original fwd's per-site cold-exact choice in checkpoint recompute.
        ck_exact = _w13_ckpt_exact_site_mask(amax_ring, (int(site_x), int(site_w)), use_ring and (not force_exact))
        fx_x = force_exact or bool((ck_exact >> int(site_x)) & 1)
        fx_w = force_exact or bool((ck_exact >> int(site_w)) & 1)
        # #1266: honor upstream Gen-10 SR on forward-saved col operands.
        sr_col = bool(need_bwd) and _w13_fwd_col_sr(use_bwd_sr)

        with torch.amp.autocast("cuda", enabled=False):
            ring_h_int, ring_h_t, eager_seeded_mask, fwd_ring, adv_gpu = _w13_enter_fwd_ring_or_sr(
                x_2d,
                amax_ring,
                use_ring=use_ring,
                rotate_ring=bool(rotate_ring),
                need_bwd=need_bwd,
                use_bwd_sr=bool(use_bwd_sr),
            )

            hr_x = _so_nv4q.DEFAULT_QKV_HEADROOMS[int(site_x)] if int(site_x) < len(_so_nv4q.DEFAULT_QKV_HEADROOMS) else 1.5
            hr_w = _so_nv4q.DEFAULT_QKV_HEADROOMS[int(site_w)] if int(site_w) < len(_so_nv4q.DEFAULT_QKV_HEADROOMS) else 1.25
            if use_ring:
                xr, sxr, xc, sxc, sxg = _w13_exec_nvfp4_quant_delayed_fast(
                    x_2d, empty, fwd_ring, int(site_x), hr_x, 0, bool(use_rht), False, True, 0,  # type: ignore[arg-type]
                    True, bool(need_bwd and w_req), fx_x, use_gluon_v2=bool(use_gluon_v2), use_sr_col=sr_col,
                    **({"_compile_adv_gpu_mode": adv_gpu} if adv_gpu else {}),
                )
                wr, swr, wc, swc, swg = _w13_exec_nvfp4_quant_delayed_fast(
                    weight, empty, fwd_ring, int(site_w), hr_w, 0, bool(use_rht), False, True, 0,  # type: ignore[arg-type]
                    True, bool(need_bwd and x_req), fx_w, use_gluon_v2=bool(use_gluon_v2), use_sr_col=sr_col, is_weight=True,
                )
            else:
                xr, sxr, xc, sxc, sxg = _w13_exec_nvfp4_quant_dual_auto_sr(
                    x_2d, empty, 0, bool(use_rht), False, True, bool(need_bwd and w_req),
                    use_sr_col=sr_col,
                    **({"_compile_adv_gpu_mode": adv_gpu} if adv_gpu else {}),
                )
                wr, swr, wc, swc, swg = _w13_exec_nvfp4_quant_dual_auto_sr(
                    weight, empty, 0, bool(use_rht), False, True, bool(need_bwd and x_req),
                    use_sr_col=sr_col, is_weight=True,
                )

            mm_dtype = torch.float32 if target_dtype == torch.float64 else target_dtype
            y_pad = _g_sm103._nvfp4_scaled_mm_fast(xr, sxr, sxg, wr.t(), swr, swg, output_dtype=mm_dtype)
            del xr, sxr, wr, swr
            y_2d = y_pad.narrow(0, 0, M) if y_pad.shape[0] != M else y_pad
            if y_2d.dtype != target_dtype:
                y_2d = y_2d.to(dtype=target_dtype)
            bwd_ring_snap, eager_seeded_mask = _w13_exec_snapshot_ring(
                fwd_ring, bool(need_bwd and use_ring), ring_h_int, ring_h_t, eager_seeded_mask, x_2d.device
            )

        if save_bwd:
            _g_sm103._gluon_save_for_bwd(
                ctx,
                xc if w_req else empty,
                sxc if w_req else empty,
                sxg if w_req else empty,
                wc if x_req else empty,
                swc if x_req else empty,
                swg if x_req else empty,
                ring_h_t, bwd_ring_snap,
            )
            ctx.meta = (
                orig_shape, M, N, use_ring, ring_h_int, eager_seeded_mask,
                int(site_dy), bool(use_rht), bool(use_bwd_sr),
                bool(use_gluon_v2), mm_dtype, x.dtype, weight.dtype, x_req, w_req,
            )
        return y_2d.view(*orig_shape[:-1], N)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        if grad_out is None:
            return (None,) * 12
        xc, sxc, sxg, wc, swc, swg, ring_h_t, bwd_ring_snap = ctx.saved_tensors
        (
            orig_shape, M, N, use_ring, ring_h_int, eager_seeded_mask,
            site_dy, use_rht, use_bwd_sr, use_gluon_v2, tdt, x_dt, w_dt, x_req, w_req,
        ) = ctx.meta
        need_dx = bool(ctx.needs_input_grad[0]) and x_req
        need_dw = bool(ctx.needs_input_grad[1]) and w_req
        if not (need_dx or need_dw):
            return (None,) * 12
        empty = _w13_empty_sentinel(grad_out.device, tdt)
        dy_2d = (grad_out.to(dtype=tdt) if grad_out.dtype != tdt else grad_out).reshape(M, N).contiguous()
        hr_dy = _so_nv4q.DEFAULT_QKV_HEADROOMS[site_dy] if site_dy < len(_so_nv4q.DEFAULT_QKV_HEADROOMS) else 2.5
        touched_mask = 0

        with torch.amp.autocast("cuda", enabled=False):
            bwd_ring_work = _w13_prepare_bwd_ring_work(bwd_ring_snap, eager_seeded_mask, ring_h_int, ring_h_t) if use_ring else bwd_ring_snap
            if use_ring:
                dyr, sdyr, dyc, sdyc, sdyg = _w13_exec_nvfp4_quant_delayed_fast(
                    dy_2d, empty, bwd_ring_work, site_dy, hr_dy, 0, use_rht, use_bwd_sr, True, 0, need_dx, need_dw, False,
                    use_gluon_v2=use_gluon_v2,
                )
                touched_mask |= 1 << site_dy
            else:
                dyr, sdyr, dyc, sdyc, sdyg = _w13_exec_nvfp4_quant_dual_auto_sr(
                    dy_2d, empty, 0, use_rht, use_bwd_sr, need_dx, need_dw
                )
            dx = None
            if need_dx:
                dx_pad = _g_sm103._nvfp4_scaled_mm_fast(dyr, sdyr, sdyg, wc.t(), swc, swg, output_dtype=tdt)
                dx = (dx_pad.narrow(0, 0, M) if dx_pad.shape[0] != M else dx_pad).view(orig_shape).to(dtype=x_dt)
            dw = _g_sm103._nvfp4_wgrad_scaled_mm_fast(dyc, sdyc, sdyg, xc.t(), sxc, sxg, w_dt) if need_dw else None
            out_grads: list[torch.Tensor | None] = [dx, dw]
            if use_ring:
                _w13_exec_commit_bwd_ring_grads(
                    out_grads, ring_h_int, ring_h_t, bwd_ring_snap, bwd_ring_work, touched_mask, eager_seeded_mask
                )
        return (out_grads[0], out_grads[1], None, None, None, None, None, None, None, None, None, None)


_W13FastNVFP4LinearFnImpl.__name__ = "_W13FastNVFP4LinearFn"


class _W13FastNVFP4LinearFn:
    forward = staticmethod(_W13FastNVFP4LinearFnImpl.forward)
    backward = staticmethod(_W13FastNVFP4LinearFnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if (not _g_sm103._gluon_is_tracing_or_compiling()) and _g_sm103._gluon_has_oob_fake_cuda(*args):
            x, weight, *_rest = args
            tdt = _w13_resolve_cuda_compute_dtype(x)
            if _g_sm103._gluon_has_oob_initialized_cuda_fake(x, weight):
                want_g = bool(torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
                return _g_sm103._gluon_make_oob_fake_out((*x.shape[:-1], int(weight.shape[0])), x.device, tdt, want_g, x)
            with _g_sm103._gluon_fake_mode_ctx(x, weight):
                xc, wc = _g_sm103._gluon_clone_if_inf(x), _g_sm103._gluon_clone_if_inf(weight)
                acc = torch.float64 if tdt == torch.float64 else torch.float32
                return F.linear(xc.to(acc), wc.to(acc)).to(dtype=tdt)
        with (torch.no_grad() if _g_sm103._gluon_has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _W13FastNVFP4LinearFnImpl.apply(*args)


# =============================================================================
# 6. Composable Opt-In Patcher (`patch / unpatch / set_enabled`)
# =============================================================================

_W13_LAB_BOUND_WRAPPER_NAMES: frozenset[str] = frozenset(
    ("_W13BoundMethod", "_Gen9BoundMethod", "_GluonBoundMethod")
)


def _w13_get_container_wrapper_types() -> tuple[type, ...]:
    types_list: list[type] = [nn.parallel.DataParallel, nn.parallel.DistributedDataParallel]
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as _FSDP

        types_list.append(_FSDP)
    except Exception:
        pass
    return tuple(types_list)


_W13_CONTAINER_WRAPPER_TYPES: tuple[type, ...] = _w13_get_container_wrapper_types()


def _w13_unwrap_module(mod: nn.Module) -> nn.Module:
    """Unwrap `torch.compile` (`OptimizedModule._orig_mod`) and true parallel wrappers (`DDP`/`DP`/`FSDP`) without
    unwrapping ordinary user modules that happen to own a `.module` or `._orig_mod` child attribute (#1694 [P2])."""
    opt_mod_cls = getattr(getattr(torch, "_dynamo", None), "OptimizedModule", None) or getattr(
        getattr(getattr(torch, "_dynamo", None), "eval_frame", None), "OptimizedModule", ()
    )
    cur: Any = mod
    seen_ids: set[int] = set()
    while isinstance(cur, nn.Module) and id(cur) not in seen_ids:
        seen_ids.add(id(cur))
        orig_cand = cur.__dict__.get("_orig_mod")
        if not isinstance(orig_cand, nn.Module):
            mods_d = getattr(cur, "_modules", None)
            if isinstance(mods_d, dict):
                orig_cand = mods_d.get("_orig_mod")
        if (isinstance(cur, opt_mod_cls) or type(cur).__name__ == "OptimizedModule") and isinstance(orig_cand, nn.Module):
            cur = orig_cand
            continue
        if isinstance(cur, _W13_CONTAINER_WRAPPER_TYPES) and isinstance(getattr(cur, "module", None), nn.Module):
            cur = cur.module
            continue
        break
    return cur


def _w13_iter_unique_modules(root: nn.Module):
    """`id()`-visited module walk (safe even when a child `nn.Module` sets `__hash__ = None`) yielding unwrapped targets."""
    raw_seen: set[int] = set()
    orig_seen: set[int] = set()
    stack: list[nn.Module] = [root]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in raw_seen:
            continue
        raw_seen.add(cid)
        orig = _w13_unwrap_module(cur)
        oid = id(orig)
        if oid not in orig_seen:
            orig_seen.add(oid)
            yield orig
        children = getattr(cur, "_modules", None)
        if isinstance(children, dict):
            for ch in reversed(list(children.values())):
                if isinstance(ch, nn.Module):
                    stack.append(ch)
        if orig is not cur:
            o_children = getattr(orig, "_modules", None)
            if isinstance(o_children, dict):
                for ch in reversed(list(o_children.values())):
                    if isinstance(ch, nn.Module):
                        stack.append(ch)


def _w13_has_custom_forward(mod: Any, cls_fwd: Any) -> bool:
    """Return True iff `mod` is an `nn.Module` whose class or instance `forward` overrides `cls_fwd` (ignoring
    stacked lab `_W13BoundMethod`/`_Gen9BoundMethod`/`_GluonBoundMethod` wrappers, #1694-6)."""
    if cls_fwd is None or not isinstance(mod, nn.Module):
        return False
    if type(mod).forward is not cls_fwd:
        return True
    if "forward" not in mod.__dict__:
        return False
    cur: Any = mod.__dict__["forward"]
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        cname = type(cur).__name__
        if isinstance(cur, _W13BoundMethod):
            if cur._had_instance_attr:
                cur = cur._orig_fn
                continue
            return False
        if cname == "_Gen9BoundMethod" and hasattr(cur, "orig_callable"):
            cur = cur.orig_callable
            continue
        if cname == "_Gen9OrigMethodRef" and getattr(cur, "name", "") == "forward":
            return False
        if getattr(cur, "_is_bound_patch_method", False) and hasattr(cur, "prev_ref"):
            pref = cur.prev_ref
            if bool(getattr(pref, "had_dict_entry", False)) and hasattr(pref, "restore_raw"):
                cur = pref.restore_raw()
                continue
            return False
        if getattr(getattr(cur, "__func__", cur), "__module__", "").startswith(("gb300_speedup_lab.", "second_opt.vos.sm103_speedups.")):
            if hasattr(cur, "orig_fn"):
                cur = cur.orig_fn
                continue
            fname = getattr(getattr(cur, "__func__", cur), "__name__", "")
            if fname == "_gen9_fp8_linear_forward" and "_orig_gen9_fp8_linear_forward" in mod.__dict__:
                cur = mod.__dict__["_orig_gen9_fp8_linear_forward"]
                continue
            if fname == "_w13_fp8_linear_forward" and "_orig_w13_fp8_linear_forward" in mod.__dict__:
                cur = mod.__dict__["_orig_w13_fp8_linear_forward"]
                continue
        break
    if cur is None:
        return False
    if getattr(cur, "__self__", None) is mod and getattr(cur, "__func__", None) is cls_fwd:
        return False
    return True


def _w13_has_hooks_or_custom_fwd(mod: Any, cls_fwd: Any = None) -> bool:
    """Return True iff `mod` has local or global forward/pre/backward/pre hooks OR a custom `forward` (#1694-6)."""
    if mod is None:
        return False
    if isinstance(mod, nn.Module):
        if (
            bool(getattr(nn.modules.module, "_global_forward_pre_hooks", None))
            or bool(getattr(nn.modules.module, "_global_forward_hooks", None))
            or bool(getattr(nn.modules.module, "_global_backward_pre_hooks", None))
            or bool(getattr(nn.modules.module, "_global_backward_hooks", None))
        ):
            return True
    if (
        bool(getattr(mod, "_forward_pre_hooks", None))
        or bool(getattr(mod, "_forward_hooks", None))
        or bool(getattr(mod, "_backward_pre_hooks", None))
        or bool(getattr(mod, "_backward_hooks", None))
        or _g9._has_module_hooks(mod)
    ):
        return True
    return _w13_has_custom_forward(mod, cls_fwd)


def _w13_linear_cls_fwd(lin: Any) -> Any:
    if isinstance(lin, FP8Linear):
        return FP8Linear.forward
    if isinstance(lin, nn.Linear):
        return nn.Linear.forward
    return None


def _w13_block_can_use_nvfp4_qkv(blk: VOSHybridBlock, x_ref: torch.Tensor, M: int, *, require_qkv: bool) -> bool:
    skip_kinds = getattr(blk, "_gen9_nvfp4_qkv_skip_kinds", ())
    if skip_kinds and getattr(blk, "kind", "") in skip_kinds:
        if (
            require_qkv
            or (not bool(getattr(blk, "_gen9_q1_v2_patched", False)))
            or (not _g_sm103._gluon_gen9_allows_wo_on_skip_kinds())
        ):
            return False
    return _so_nv4q.can_use_nvfp4_qkv(blk, x_ref, M, require_qkv=require_qkv)


def _w13_call_orig_blk(self: VOSHybridBlock, orig_slot: str, *args: Any, **kwargs: Any) -> Any:
    """Temporarily reveal underlying `_Gen9BoundMethod` / class `forward` on child `FP8Linear`s while delegating
    to `_orig_w13_*` so `fp8k_gen9` `_gen9_has_custom_forward` never misclassifies `_W13BoundMethod` as a user hook."""
    saved_lins: list[tuple[nn.Module, Any]] = []
    mlp = getattr(self, "mlp", None)
    mixer = getattr(self, "mixer", None)
    for lin in (
        getattr(mlp, "w1", None),
        getattr(mlp, "w2", None),
        getattr(mixer, "wq", None),
        getattr(mixer, "wk", None),
        getattr(mixer, "wv", None),
        getattr(mixer, "wo", None),
    ):
        if isinstance(lin, nn.Module):
            wb = getattr(lin, "_w13_bound_fp8_linear_forward", None)
            if wb is not None and lin.__dict__.get("forward") is wb:
                saved_lins.append((lin, wb))
                pref = wb.prev_ref
                if pref.had_dict_entry:
                    lin.__dict__["forward"] = pref.restore_raw()
                else:
                    lin.__dict__.pop("forward", None)
    try:
        return getattr(self, orig_slot)(*args, **kwargs)
    finally:
        for lin, wb in saved_lins:
            lin.__dict__["forward"] = wb


def _w13_apply_norm2_mlp_pair(
    self: VOSHybridBlock,
    x_base: torch.Tensor,
    mix_delta: torch.Tensor,
    dp: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from second_opt.vos.models import _drop_path

    _g_sm103._gluon_ensure_dp_replica_rings(self)

    w1_mod = getattr(self.mlp, "w1", None)
    w2_mod = getattr(self.mlp, "w2", None)
    has_n2_mlp_hooks = (
        _w13_has_hooks_or_custom_fwd(self.norm2, _VOSRMSNorm.forward)
        or (isinstance(self.norm2, nn.Module) and getattr(type(self.norm2), "add_norm", None) is not _VOSRMSNorm.add_norm)
        or (isinstance(self.norm2, nn.Module) and "add_norm" in getattr(self.norm2, "__dict__", {}))
        or _w13_has_hooks_or_custom_fwd(self.mlp, _VOSMLP.forward)
        or _w13_has_hooks_or_custom_fwd(w1_mod, _w13_linear_cls_fwd(w1_mod))
        or _w13_has_hooks_or_custom_fwd(w2_mod, _w13_linear_cls_fwd(w2_mod))
    )
    if (
        getattr(self, "_w13_mxfp8_enabled", True)
        and is_wave13_mxfp8_sm103_available(x_base.device if x_base.is_cuda else None)
        and (not has_n2_mlp_hooks)
        and (not isinstance(self, nn.Module) or not _g_sm103._gluon_has_custom_method(self, "_apply_norm2_mlp_pair", VOSHybridBlock))
    ):
        # Path A: NVFP4 MLP (blocks[0..6]) -> Pillar 4 persistent RMSNorm Bwd + C-cached dispatch
        # Composes seamlessly with pure-lossless `second_opt`, `79a303c` Gluon v2, AND `e4f7ebb` Option-2!
        if (
            _so_nv4m.can_use_fused_add_rmsnorm_nvfp4_mlp(self.norm2, self.mlp, x_base)
            # #1270-2/#1348: never override walnut's explicit upstream Gluon-fwd / FP8-h_pre MLP selection
            # (same guard as `gluon_nvfp4_hyena_sm103` / `gluon_nvfp4_fp8_hpre_opt2`).
            and not bool(getattr(self.mlp, "_nvfp4_use_gluon_fwd", False))
            and not bool(getattr(self.mlp, "_nvfp4_save_hpre_fp8", False))
        ):
            use_gluon_v2 = bool(
                getattr(self, "_gluon_sm103_blk_patched", False)
                and getattr(self, "_gluon_nvfp4_enabled", True)
            )
            use_opt2 = bool(
                getattr(self, "_gluon_opt2_blk_patched", False)
                and getattr(self, "_gluon_opt2_fp8_hpre_enabled", True)
            )
            headroom_hpos = float(getattr(self, "_gluon_opt2_headroom_hpos", _opt2.DEFAULT_HEADROOM_HPOS))
            x_sum, mlp_out = _W13FastNVFP4MLPFn.apply(
                x_base,
                mix_delta,
                self.norm2.weight,
                self.mlp.w1.weight,
                self.mlp.w2.weight,
                getattr(self.mlp, "_nvfp4_amax_ring", None),
                float(self.norm2.eps),
                bool(getattr(self.mlp, "_nvfp4_use_rht", True)),
                bool(getattr(self.mlp, "_nvfp4_use_bwd_sr", True)),
                use_gluon_v2,
                use_opt2,
                headroom_hpos,
                bool(torch.is_grad_enabled()),
            )
            return x_sum, _drop_path(mlp_out, dp, self.training)

        # Path B: MXFP8 MLP (blocks[7]) -> Gluon TMA Pillars 1+2+3+4 (`0.000000` bit-exact!)
        _, can_full_mxfp8 = _so_fp8f.can_use_fused_add_rmsnorm_mlp(self.norm2, self.mlp, x_base)
        if can_full_mxfp8:
            x_sum, mlp_out = _W13AddRMSNormMXFP8ReLU2MLPFn.apply(
                x_base,
                mix_delta,
                self.norm2.weight,
                self.mlp.w1.weight,
                self.mlp.w2.weight,
                float(self.norm2.eps),
                bool(torch.is_grad_enabled()),
            )
            return x_sum, _drop_path(mlp_out, dp, self.training)

    if (
        has_n2_mlp_hooks
        and isinstance(self, nn.Module)
        and getattr(self, "_w13_mxfp8_enabled", True)
        and (not _g_sm103._gluon_has_custom_method(self, "_apply_norm2_mlp_pair", VOSHybridBlock))
    ):
        return _g_sm103._gluon_run_unfused_norm2_mlp(self, x_base, mix_delta, dp)
    return _w13_call_orig_blk(self, "_orig_w13_apply_norm2_mlp_pair", x_base, mix_delta, dp)


def _w13_run_norm1_qkv_pending(
    self: VOSHybridBlock,
    x_base: torch.Tensor,
    pending_res: torch.Tensor | None,
    *,
    thw: tuple[int, int, int] | None,
    n_prefix_tokens: int,
    return_y: bool,
    attn_mask: torch.Tensor | None,
    salience_map: torch.Tensor | None = None,
):
    _g_sm103._gluon_ensure_dp_replica_rings(self)
    wq_mod = getattr(self.mixer, "wq", None)
    wk_mod = getattr(self.mixer, "wk", None)
    wv_mod = getattr(self.mixer, "wv", None)
    can_topk_sal = getattr(self, "_can_run_asym_topk_salience", None)
    topk_sal_active = (
        bool(can_topk_sal(thw, n_prefix_tokens, attn_mask, salience_map))
        if callable(can_topk_sal)
        else bool(self.kind == "A" and salience_map is not None and getattr(self, "_fa_accepts_salience", False))
    )
    if (
        getattr(self, "_w13_mxfp8_enabled", True)
        and (not topk_sal_active)
        and is_wave13_mxfp8_sm103_available(x_base.device if x_base.is_cuda else None)
        and (not _w13_has_hooks_or_custom_fwd(self.norm1, _VOSRMSNorm.forward))
        and (not _w13_has_hooks_or_custom_fwd(wq_mod, _w13_linear_cls_fwd(wq_mod)))
        and (not _w13_has_hooks_or_custom_fwd(wk_mod, _w13_linear_cls_fwd(wk_mod)))
        and (not _w13_has_hooks_or_custom_fwd(wv_mod, _w13_linear_cls_fwd(wv_mod)))
    ):
        M = x_base.numel() // max(x_base.shape[-1], 1)
        use_gluon_v2 = bool(
            getattr(self, "_gluon_sm103_blk_patched", False)
            and getattr(self, "_gluon_nvfp4_enabled", True)
        )
        use_packed_shared = bool(getattr(self, "_gen9_use_packed_shared_qkv_fwd", False))
        use_packed_asym = bool(getattr(self, "_gen9_use_packed_asym_kv_fwd", False))

        # Case 1: Attention (`kind == "A"`) AsymKV MXFP8 -> Pillars 1 + 3 + 4!
        if (
            self.kind == "A"
            and thw is not None
            and _so_nv4q.can_use_l2_rmsnorm_asym_qkv(
                self.norm1, self.mixer, x_base, thw=thw, n_prefix_tokens=n_prefix_tokens, attn_mask=attn_mask
            )
        ):
            B, L, D = (
                x_base.shape
                if x_base.ndim == 3
                else (x_base.shape[0], int(thw[0]) * int(thw[1]) * int(thw[2]), x_base.shape[-1])
            )
            oob_fk = _g_sm103._gluon_has_oob_initialized_cuda_fake(x_base, pending_res)
            xb_src = x_base.detach() if oob_fk else x_base
            pr_src = (pending_res.detach() if oob_fk else pending_res) if pending_res is not None else None
            x_3d = xb_src if xb_src.ndim == 3 else xb_src.reshape(B, L, D)
            if not _w13_block_can_use_nvfp4_qkv(self, x_3d, M, require_qkv=True):
                self._nvfp4_qkv_ring_rotated_this_step = False
                r_3d = (
                    (pr_src if pr_src.ndim == 3 else pr_src.reshape(B, L, D))
                    if pr_src is not None
                    else None
                )
                asym_stride = int(getattr(self.mixer, "asym_kv_stride", 2))
                T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
                s = max(1, asym_stride)
                L_kv = int(n_prefix_tokens) + H * W + max(0, T - 1) * _ceil_div(H, s) * _ceil_div(W, s)
                sum_dt = _w13_resolve_cuda_sum_dtype(x_3d, r_3d, r_3d is not None)
                x_2d = (x_3d.to(dtype=sum_dt) if x_3d.dtype != sum_dt else x_3d).reshape(B * L, D).contiguous()
                res_2d = (
                    (r_3d.to(dtype=sum_dt) if r_3d.dtype != sum_dt else r_3d).reshape(B * L, D).contiguous()
                    if r_3d is not None
                    else None
                )
                if oob_fk:
                    x_2d = x_2d.requires_grad_(bool(x_base.requires_grad))
                    if res_2d is not None and pending_res is not None:
                        res_2d = res_2d.requires_grad_(bool(pending_res.requires_grad))
                grad_en = torch.is_grad_enabled()
                x_sum_2d, q_2d, k_2d, v_2d = _W13AsymKVMXFP8Fn.apply(
                    x_2d, res_2d, self.norm1.weight,
                    self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                    B, L, int(n_prefix_tokens), T, H, W, s,
                    float(self.norm1.eps), use_packed_asym,
                    grad_en and x_base.requires_grad,
                    grad_en and (pending_res is not None and pending_res.requires_grad),
                    grad_en and self.norm1.weight.requires_grad,
                    grad_en and self.mixer.wq.weight.requires_grad,
                    grad_en and self.mixer.wk.weight.requires_grad,
                    grad_en and self.mixer.wv.weight.requires_grad,
                )
                x_sum_3d = x_sum_2d.view(B, L, D) if r_3d is not None else x_3d
                x_sum = x_sum_3d if x_base.ndim == 3 else x_sum_3d.view(x_base.shape)
                return (
                    x_sum,
                    None,
                    q_2d.view(B, L, int(self.mixer.wq.out_features)),
                    k_2d.view(B, L_kv, int(self.mixer.wk.out_features)),
                    v_2d.view(B, L_kv, int(self.mixer.wv.out_features)),
                    True,
                )

        # Case 2: Shared QKV (`H`/`G` blocks: NVFP4 on blocks[1,4,5], MXFP8 on blocks[0])
        elif _so_nv4q.can_use_l2_rmsnorm_qkv(self.norm1, self.mixer, x_base, thw=thw):
            if _w13_block_can_use_nvfp4_qkv(self, x_base, M, require_qkv=True):
                use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
                ring = getattr(self, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
                self._nvfp4_qkv_ring_rotated_this_step = True
                x_sum_ret, y_ret, q, k, v = _W13FastSharedQKVNVFP4Fn.apply(
                    x_base, pending_res, self.norm1.weight,
                    self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                    ring, float(self.norm1.eps), bool(return_y),
                    bool(getattr(self, "_nvfp4_qkv_use_rht", True)),
                    bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True)),
                    use_delayed, use_packed_shared, use_gluon_v2, bool(torch.is_grad_enabled()),
                )
                x_sum = x_sum_ret if pending_res is not None else x_base
                h_opt = y_ret if return_y else None
                return x_sum, h_opt, q, k, v, False
            else:
                self._nvfp4_qkv_ring_rotated_this_step = False
                x_sum_ret, y_ret, q, k, v = _W13SharedQKVMXFP8Fn.apply(
                    x_base, pending_res, self.norm1.weight,
                    self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                    float(self.norm1.eps), bool(return_y), bool(torch.is_grad_enabled()),
                )
                x_sum = x_sum_ret if pending_res is not None else x_base
                h_opt = y_ret if return_y else None
                return x_sum, h_opt, q, k, v, False

    extra_kw = {"salience_map": salience_map} if salience_map is not None else {}
    return _w13_call_orig_blk(
        self,
        "_orig_w13_run_norm1_qkv_pending",
        x_base, pending_res, thw=thw, n_prefix_tokens=n_prefix_tokens, return_y=return_y, attn_mask=attn_mask,
        **extra_kw,
    )


def _w13_forward_fa_asym_topk(self: VOSHybridBlock, *args: Any, **kwargs: Any) -> Any:
    """#1739-1: honor `_gen9_nvfp4_qkv_skip_kinds` inside `_forward_fa_asym_topk` so `'A'` blocks keep MXFP8 `wq`."""
    skip_kinds = getattr(self, "_gen9_nvfp4_qkv_skip_kinds", ())
    if (
        getattr(self, "_w13_mxfp8_enabled", True)
        and skip_kinds
        and getattr(self, "kind", "") in skip_kinds
        and bool(getattr(self, "_nvfp4_qkv_enabled", False))
    ):
        had_attr = "_nvfp4_qkv_enabled" in self.__dict__
        prev_val = getattr(self, "_nvfp4_qkv_enabled", False)
        self._nvfp4_qkv_enabled = False  # type: ignore[attr-defined]
        try:
            return _w13_call_orig_blk(self, "_orig_w13_forward_fa_asym_topk", *args, **kwargs)
        finally:
            if had_attr:
                self._nvfp4_qkv_enabled = prev_val  # type: ignore[attr-defined]
            elif "_nvfp4_qkv_enabled" in self.__dict__:
                delattr(self, "_nvfp4_qkv_enabled")
    return _w13_call_orig_blk(self, "_orig_w13_forward_fa_asym_topk", *args, **kwargs)


def _w13_make_q1_wo_fn(self: VOSHybridBlock, x_ref: torch.Tensor, M: int) -> Any:
    _g_sm103._gluon_ensure_dp_replica_rings(self)
    if not _w13_block_can_use_nvfp4_qkv(self, x_ref, M, require_qkv=False):
        return None
    wo = getattr(self.mixer, "wo", None)
    if getattr(self, "_w13_mxfp8_enabled", True) and wo is not None and _w13_has_hooks_or_custom_fwd(wo, _w13_linear_cls_fwd(wo)):
        return None
    if (
        getattr(self, "_w13_mxfp8_enabled", True)
        and is_wave13_mxfp8_sm103_available(x_ref.device if x_ref.is_cuda else None)
        and wo is not None
        and wo.bias is None
    ):
        use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
        ring = getattr(self, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
        use_rht = bool(getattr(self, "_nvfp4_qkv_use_rht", True))
        use_sr = bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True))
        use_gluon_v2 = bool(
            getattr(self, "_gluon_sm103_blk_patched", False)
            and getattr(self, "_gluon_nvfp4_enabled", True)
        )
        rotate_here = not bool(getattr(self, "_nvfp4_qkv_ring_rotated_this_step", False))
        self._nvfp4_qkv_ring_rotated_this_step = True

        def _wo_fn(y_in: torch.Tensor) -> torch.Tensor:
            return _W13FastNVFP4LinearFn.apply(
                y_in, wo.weight, ring,
                _so_nv4q.QKV_SITE_O_IN, _so_nv4q.QKV_SITE_WO, _so_nv4q.QKV_SITE_DO,
                use_rht, use_sr, use_delayed, rotate_here, use_gluon_v2, bool(torch.is_grad_enabled()),
            )

        return _wo_fn
    return _w13_call_orig_blk(self, "_orig_w13_make_q1_wo_fn", x_ref, M)


def _w13_make_q1_bhld_wo_fn(self: VOSHybridBlock, x_ref: torch.Tensor, M: int) -> Any:
    _g_sm103._gluon_ensure_dp_replica_rings(self)
    if not _w13_block_can_use_nvfp4_qkv(self, x_ref, M, require_qkv=False):
        return None
    wo = getattr(self.mixer, "wo", None)
    if getattr(self, "_w13_mxfp8_enabled", True) and wo is not None and _w13_has_hooks_or_custom_fwd(wo, _w13_linear_cls_fwd(wo)):
        return None
    return _w13_call_orig_blk(self, "_orig_w13_make_q1_bhld_wo_fn", x_ref, M)


def _w13_fa3d_run_out_proj(
    self: FlashAttention3D,
    attn_out: torch.Tensor,
    B: int,
    L: int,
    *,
    bhld_wo_fn: Any = None,
) -> torch.Tensor:
    if self.wo is None:
        return attn_out.transpose(1, 2).reshape(B, L, self.d_attn)
    if bhld_wo_fn is not None:
        return bhld_wo_fn(attn_out)
    has_wo_hooks = _w13_has_hooks_or_custom_fwd(self.wo, _w13_linear_cls_fwd(self.wo))
    M = B * L
    if (
        getattr(self, "_w13_mxfp8_enabled", True)
        and is_wave13_mxfp8_sm103_available(attn_out.device if attn_out.is_cuda else None)
        and hasattr(self, "_can_use_fused_wo_mxfp8")
        and self._can_use_fused_wo_mxfp8(attn_out, M)
        and (not has_wo_hooks)
    ):
        target_dtype = _w13_resolve_cuda_compute_dtype(attn_out)
        a_in = (
            attn_out.to(dtype=target_dtype)
            if (attn_out.is_cuda and attn_out.dtype != target_dtype and torch.is_autocast_enabled("cuda"))
            else attn_out
        )
        grad_en = torch.is_grad_enabled()
        return _W13BHLDOutProjMXFP8Fn.apply(
            a_in,
            self.wo.weight,
            grad_en and a_in.requires_grad,
            grad_en and self.wo.weight.requires_grad,
        )
    if (
        has_wo_hooks
        and getattr(self, "_w13_mxfp8_enabled", True)
        and (not _g_sm103._gluon_has_custom_method(self, "_run_out_proj", FlashAttention3D))
    ):
        return self.wo(attn_out.transpose(1, 2).reshape(B, L, self.d_attn))
    return getattr(self, "_orig_w13_fa3d_run_out_proj")(attn_out, B, L, bhld_wo_fn=bhld_wo_fn)


def _w13_fp8_linear_forward(self: FP8Linear, x: torch.Tensor) -> torch.Tensor:
    M = x.numel() // max(int(x.shape[-1]), 1)
    if (
        getattr(self, "_w13_mxfp8_enabled", True)
        and is_wave13_mxfp8_sm103_available(x.device if x.is_cuda else None)
        and self.fp8_cfg.recipe == "mxfp8"
        and (self.in_features % 32 == 0)
        and (self.out_features % 32 == 0)
        and (not _w13_has_hooks_or_custom_fwd(self, FP8Linear.forward))
        and self._can_use_fp8(x, M)
    ):
        target_dtype = _w13_resolve_cuda_compute_dtype(x)
        x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
        grad_en = torch.is_grad_enabled()
        return _W13MXFP8LinearFn.apply(
            x_in,
            self.weight,
            self.bias,
            grad_en and x_in.requires_grad,
            grad_en and self.weight.requires_grad,
            grad_en and (self.bias is not None and self.bias.requires_grad),
        )
    return getattr(self, "_orig_w13_fp8_linear_forward")(x)


_W13_REPLICA_BOUNDS: dict[int, dict[int, weakref.ref[Any]]] = {}


def _w13_register_replica_bm_link(root_uid: int, rbm: "_W13BoundMethod") -> None:
    bucket = _W13_REPLICA_BOUNDS.get(root_uid)
    if bucket is None:
        bucket = {}
        _W13_REPLICA_BOUNDS[root_uid] = bucket
    b_uid = int(rbm._w13_bm_uid)

    def _evict(_r: Any, _ruid: int = root_uid, _buid: int = b_uid) -> None:
        b = _W13_REPLICA_BOUNDS.get(_ruid)
        if b is not None:
            b.pop(_buid, None)
            if not b:
                _W13_REPLICA_BOUNDS.pop(_ruid, None)

    bucket[b_uid] = weakref.ref(rbm, _evict)


def _w13_rebind_prev_for_replica(
    orig: Any,
    replica: Any,
    attr_name: str,
    prev_fn: Any,
    had_inst: bool,
    memo: dict[int, Any] | None = None,
) -> Any:
    if not had_inst:
        return getattr(type(replica), attr_name).__get__(replica, type(replica))
    shared_memo: dict[int, Any] = {} if memo is None else memo
    rebind_fn = getattr(prev_fn, "rebind_for_replica", None)
    if callable(rebind_fn):
        return rebind_fn(orig, replica, shared_memo)
    if getattr(prev_fn, "__self__", None) is orig and getattr(prev_fn, "__func__", None) is not None and isinstance(prev_fn, types.MethodType):
        return prev_fn.__func__.__get__(replica, type(replica))
    return _g_sm103._gluon_rebind_callable_for_replica(prev_fn, orig, replica, shared_memo)


class _W13BoundMethod:
    """Picklable bound method wrapper (`types.MethodType` fails `pickle.dumps` on top-level functions)
    supporting LIFO & non-LIFO `unpatch` chain splicing, `DataParallel` (#1882-6c), & `copy.copy` (#1883-5a/b)."""

    _is_bound_patch_method: bool = True

    def __init__(
        self,
        fn: Any,
        obj: Any,
        orig_fn: Any,
        had_instance_attr: bool,
        method_name: str = "forward",
        orig_slot: str = "",
    ) -> None:
        self._fn = fn
        self._obj = obj
        self._orig_fn = orig_fn
        self._had_instance_attr = bool(had_instance_attr)
        self._active = True
        self.method_name = method_name
        self.orig_slot = orig_slot
        self._w13_bm_uid: int = next(_g_sm103._GLUON_BM_SEQ)
        self._w13_dp_root_uid: int | None = None
        self._prev_ref = _g_sm103._GluonPrevMethodRef(
            obj, method_name, orig_fn if had_instance_attr else None, bool(had_instance_attr)
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._w13_bm_uid = next(_g_sm103._GLUON_BM_SEQ)
        self._w13_dp_root_uid = None
        if isinstance(getattr(self, "_obj", None), nn.Module):
            _g_sm103._gluon_ensure_cls_copy_hook(self._obj)

    def rebind_for_replica(self, orig_obj: Any, replica: Any, memo: dict[int, Any]) -> "_W13BoundMethod":
        existing = memo.get(id(self))
        if existing is not None:
            return existing
        clone = object.__new__(_W13BoundMethod)
        memo[id(self)] = clone
        clone._fn = self._fn
        clone._obj = replica if self._obj is orig_obj else self._obj
        clone._had_instance_attr = self._had_instance_attr
        clone._active = self._active
        clone.method_name = self.method_name
        clone.orig_slot = self.orig_slot
        clone._w13_bm_uid = next(_g_sm103._GLUON_BM_SEQ)
        clone._w13_dp_root_uid = self._w13_dp_root_uid
        clone._orig_fn = _w13_rebind_prev_for_replica(
            orig_obj, replica, self.method_name, self._orig_fn, self._had_instance_attr, memo
        )
        clone._prev_ref = self._prev_ref.rebind_for_replica(orig_obj, replica, memo)
        return clone

    def _register_w13_dp_replica_bm(self, new_bm: Any) -> None:
        if isinstance(new_bm, _W13BoundMethod):
            root_uid = int(self._w13_dp_root_uid if self._w13_dp_root_uid is not None else self._w13_bm_uid)
            new_bm._w13_dp_root_uid = root_uid
            _w13_register_replica_bm_link(root_uid, new_bm)

    @property
    def _disarmed(self) -> bool:
        return not self._active

    @property
    def active(self) -> bool:
        return self._active

    @active.setter
    def active(self, val: bool) -> None:
        self._active = bool(val)

    @property
    def prev_ref(self) -> Any:
        return self._prev_ref

    @prev_ref.setter
    def prev_ref(self, val: Any) -> None:
        self._prev_ref = val
        had = bool(getattr(val, "had_dict_entry", False))
        self._had_instance_attr = had
        new_orig = (
            val.restore_raw()
            if (had and hasattr(val, "restore_raw"))
            else getattr(type(self._obj), self.method_name).__get__(self._obj, type(self._obj))
        )
        self._orig_fn = new_orig
        if self.orig_slot and hasattr(self._obj, self.orig_slot):
            setattr(self._obj, self.orig_slot, new_orig)

    @property
    def __func__(self) -> Any:
        return self._fn if self._active else getattr(self._orig_fn, "__func__", self._orig_fn)

    @property
    def __self__(self) -> Any:
        return self._obj

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not self._active:
            return self._orig_fn(*args, **kwargs)
        return self._fn(self._obj, *args, **kwargs)


def _w13_detach_independent_root(
    orig: nn.Module,
    bm_rollback: list[tuple[_W13BoundMethod, int | None, bool]] | None = None,
) -> None:
    """Detach an independently re-patched DP replica from its ancestor's `_W13_REPLICA_BOUNDS` bucket (#1869-3, #1882-6c/7b)."""
    _g_sm103._GLUON_DP_REPLICA_MODS.pop(id(orig), None)
    specs = orig.__dict__.get("_w13_installed_methods")
    if isinstance(specs, dict):
        for _, (_, bound_slot, _, _) in specs.items():
            bm = orig.__dict__.get(bound_slot, None)
            if isinstance(bm, _W13BoundMethod) and (bm._w13_dp_root_uid is not None or not bm._active):
                prev_ruid = bm._w13_dp_root_uid
                prev_act = bool(bm._active)
                if bm_rollback is not None:
                    bm_rollback.append((bm, prev_ruid, prev_act))
                if prev_ruid is not None:
                    rbucket = _W13_REPLICA_BOUNDS.get(int(prev_ruid))
                    if rbucket is not None:
                        rbucket.pop(int(bm._w13_bm_uid), None)
                        if not rbucket:
                            _W13_REPLICA_BOUNDS.pop(int(prev_ruid), None)
                bm._w13_dp_root_uid = None
                bm._active = True


def _w13_rollback_bm_detaches(bm_rollback: list[tuple[_W13BoundMethod, int | None, bool]]) -> None:
    for bm, prev_ruid, prev_act in reversed(bm_rollback):
        bm._w13_dp_root_uid = prev_ruid
        bm._active = prev_act
        if prev_ruid is not None:
            _w13_register_replica_bm_link(int(prev_ruid), bm)


def _w13_install_method(orig: nn.Module, attr_name: str, orig_slot: str, bound_slot: str, fn: Any) -> None:
    _g_sm103._gluon_ensure_copy_and_dp_hooks(orig)
    had_inst = attr_name in orig.__dict__
    prev = orig.__dict__[attr_name] if had_inst else getattr(orig, attr_name)
    bound = _W13BoundMethod(fn, orig, prev, had_inst, attr_name, orig_slot)
    setattr(orig, orig_slot, prev)
    setattr(orig, bound_slot, bound)
    setattr(orig, attr_name, bound)
    specs = orig.__dict__.get("_w13_installed_methods")
    if not isinstance(specs, dict):
        specs = {}
        setattr(orig, "_w13_installed_methods", specs)
    specs[attr_name] = (orig_slot, bound_slot, fn, had_inst)


def _w13_restore_single_method(orig: nn.Module, attr_name: str, orig_slot: str, bound_slot: str) -> None:
    bound = getattr(orig, bound_slot, None)
    prev = getattr(orig, orig_slot, None)
    cur = orig.__dict__.get(attr_name, None)
    keep_orig_slot = False
    if isinstance(bound, _W13BoundMethod):
        if bound._obj is orig:
            bound._active = False
            rbucket = _W13_REPLICA_BOUNDS.pop(int(bound._w13_bm_uid), None)
            if rbucket:
                for rref in list(rbucket.values()):
                    rbm = rref()
                    if rbm is not None:
                        rbm._active = False
        if cur is bound:
            c_iter: Any = bound
            while getattr(c_iter, "_is_bound_patch_method", False) and (not getattr(c_iter, "active", True)):
                pref = getattr(c_iter, "prev_ref", None)
                if pref is None or (not getattr(pref, "had_dict_entry", False)):
                    if attr_name in orig.__dict__:
                        delattr(orig, attr_name)
                    break
                nxt = pref.restore_raw()
                if getattr(nxt, "_is_bound_patch_method", False) and (not getattr(nxt, "active", True)):
                    c_iter = nxt
                    continue
                setattr(orig, attr_name, nxt)
                break
        else:
            # Splice `bound` cleanly out of any outer `_is_bound_patch_method` chain; otherwise keep `orig_slot`
            # intact so any unchained foreign wrapper reading `getattr(orig, orig_slot)` never fails (#1694 [P2]).
            spliced = False
            parent: Any = cur
            seen_p: set[int] = set()
            while parent is not None and getattr(parent, "_is_bound_patch_method", False) and id(parent) not in seen_p:
                seen_p.add(id(parent))
                pref_p = getattr(parent, "prev_ref", None)
                nxt_p = pref_p.restore_raw() if (pref_p is not None and hasattr(pref_p, "restore_raw")) else None
                if nxt_p is bound:
                    parent.prev_ref = bound.prev_ref
                    spliced = True
                    break
                parent = nxt_p
            if not spliced:
                keep_orig_slot = True
    elif prev is not None and (cur is None or getattr(cur, "__func__", None) in (
        _w13_apply_norm2_mlp_pair,
        _w13_run_norm1_qkv_pending,
        _w13_forward_fa_asym_topk,
        _w13_make_q1_wo_fn,
        _w13_make_q1_bhld_wo_fn,
        _w13_fa3d_run_out_proj,
        _w13_fp8_linear_forward,
    )):
        setattr(orig, attr_name, prev)
    if hasattr(orig, bound_slot):
        delattr(orig, bound_slot)
    if (not keep_orig_slot) and hasattr(orig, orig_slot):
        delattr(orig, orig_slot)


def _w13_restore_method(orig: nn.Module, attr_name: str, orig_slot: str, bound_slot: str) -> None:
    _w13_restore_single_method(orig, attr_name, orig_slot, bound_slot)
    specs = orig.__dict__.get("_w13_installed_methods")
    if isinstance(specs, dict):
        specs.pop(attr_name, None)
        if not specs:
            delattr(orig, "_w13_installed_methods")
            _g_sm103._gluon_maybe_cleanup_replicate_hook(orig)


def patch_trunk_wave13_mxfp8_sm103(
    model: nn.Module,
    *,
    enabled: bool = True,
    patch_fp8_linears: bool = True,
) -> dict[str, int]:
    """Attach Wave-13 Blackwell `sm_103` MXFP8 TMA + Persistent RMSNorm Bwd + Fast NVFP4 Dispatch.

    - Idempotent & cleanly reversible via `unpatch_trunk_wave13_mxfp8_sm103(model)`.
    - Composes cleanly on top of BOTH pure-lossless (`S17 + S18 + gen9_q1_v2`, `0` HOLD Gluon!)
      AND `79a303c` (`patch_trunk_gluon_sm103`) + `e4f7ebb` (`patch_trunk_gluon_opt2_fp8_hpre`)!
    - Preserves all parameter IDs, `FP8Linear` classes, separate `wq/wk/wv` weights (`NorOKLS(2048)`),
      `state_dict()` keys, `pickle.dumps`, BF16 cooldown (`set_fp8_enabled(False)` / `set_nvfp4_enabled(False)`),
      and `model.eval()` automatically.
    """
    blocks_patched = 0
    fa3d_patched = 0
    fp8_linears_patched = 0
    raw_root = _w13_unwrap_module(model)
    mods = list(_w13_iter_unique_modules(model))
    journal: list[tuple[nn.Module, dict[str, Any]]] = []
    bm_rollback: list[tuple[_W13BoundMethod, int | None, bool]] = []
    root_tok: _g_sm103._GluonOwnerToken | None = None

    def _get_tok() -> _g_sm103._GluonOwnerToken:
        nonlocal root_tok
        if root_tok is None:
            root_tok = _g_sm103._gluon_acquire_root_token(
                raw_root, "_w13_root_anchor", "_w13_unpatched_self_root", journal
            )
        return root_tok

    try:
        for orig in mods:
            if isinstance(orig, VOSHybridBlock) and hasattr(orig, "_run_norm1_qkv_pending"):
                tok = _get_tok()
                _g_sm103._gluon_snapshot_module_dict(orig, journal)
                if not getattr(orig, "_w13_blk_patched", False):
                    _w13_install_method(
                        orig, "_apply_norm2_mlp_pair", "_orig_w13_apply_norm2_mlp_pair",
                        "_w13_bound_apply_norm2_mlp_pair", _w13_apply_norm2_mlp_pair,
                    )
                    _w13_install_method(
                        orig, "_run_norm1_qkv_pending", "_orig_w13_run_norm1_qkv_pending",
                        "_w13_bound_run_norm1_qkv_pending", _w13_run_norm1_qkv_pending,
                    )
                    _w13_install_method(
                        orig, "_make_q1_wo_fn", "_orig_w13_make_q1_wo_fn",
                        "_w13_bound_make_q1_wo_fn", _w13_make_q1_wo_fn,
                    )
                    if hasattr(orig, "_make_q1_bhld_wo_fn"):
                        _w13_install_method(
                            orig, "_make_q1_bhld_wo_fn", "_orig_w13_make_q1_bhld_wo_fn",
                            "_w13_bound_make_q1_bhld_wo_fn", _w13_make_q1_bhld_wo_fn,
                        )
                    if hasattr(orig, "_forward_fa_asym_topk"):
                        _w13_install_method(
                            orig, "_forward_fa_asym_topk", "_orig_w13_forward_fa_asym_topk",
                            "_w13_bound_forward_fa_asym_topk", _w13_forward_fa_asym_topk,
                        )
                    orig._w13_blk_patched = True  # type: ignore[attr-defined]
                _w13_detach_independent_root(orig, bm_rollback=bm_rollback)
                owners_b = _g_sm103._gluon_prune_owner_set(orig.__dict__.get("_w13_blk_owners", ()))
                owners_b.add(tok)
                orig._w13_blk_owners = owners_b  # type: ignore[attr-defined]
                orig._w13_mxfp8_enabled = bool(enabled)  # type: ignore[attr-defined]
                blocks_patched += 1

            elif isinstance(orig, FlashAttention3D) and hasattr(orig, "_run_out_proj"):
                tok = _get_tok()
                _g_sm103._gluon_snapshot_module_dict(orig, journal)
                if not getattr(orig, "_w13_fa3d_patched", False):
                    _w13_install_method(
                        orig, "_run_out_proj", "_orig_w13_fa3d_run_out_proj",
                        "_w13_bound_fa3d_run_out_proj", _w13_fa3d_run_out_proj,
                    )
                    orig._w13_fa3d_patched = True  # type: ignore[attr-defined]
                _w13_detach_independent_root(orig, bm_rollback=bm_rollback)
                owners_f = _g_sm103._gluon_prune_owner_set(orig.__dict__.get("_w13_fa3d_owners", ()))
                owners_f.add(tok)
                orig._w13_fa3d_owners = owners_f  # type: ignore[attr-defined]
                orig._w13_mxfp8_enabled = bool(enabled)  # type: ignore[attr-defined]
                fa3d_patched += 1

            elif patch_fp8_linears and isinstance(orig, FP8Linear):
                if _w13_has_custom_forward(orig, FP8Linear.forward):
                    continue
                tok = _get_tok()
                _g_sm103._gluon_snapshot_module_dict(orig, journal)
                if not getattr(orig, "_w13_fp8_linear_patched", False):
                    _w13_install_method(
                        orig, "forward", "_orig_w13_fp8_linear_forward",
                        "_w13_bound_fp8_linear_forward", _w13_fp8_linear_forward,
                    )
                    orig._w13_fp8_linear_patched = True  # type: ignore[attr-defined]
                _w13_detach_independent_root(orig, bm_rollback=bm_rollback)
                owners_l = _g_sm103._gluon_prune_owner_set(orig.__dict__.get("_w13_fp8_linear_owners", ()))
                owners_l.add(tok)
                orig._w13_fp8_linear_owners = owners_l  # type: ignore[attr-defined]
                orig._w13_mxfp8_enabled = bool(enabled)  # type: ignore[attr-defined]
                fp8_linears_patched += 1
    except BaseException:
        _w13_rollback_bm_detaches(bm_rollback)
        _g_sm103._gluon_rollback_module_dicts(journal)
        if root_tok is not None and raw_root.__dict__.get("_w13_root_anchor") is None:
            root_tok.alive = False
        raise

    return {
        "blocks_patched": blocks_patched,
        "fa3d_patched": fa3d_patched,
        "fp8_linears_patched": fp8_linears_patched,
    }


def unpatch_trunk_wave13_mxfp8_sm103(model: nn.Module) -> dict[str, int]:
    """Restore all Wave-13 method hooks cleanly without disturbing inner `e4f7ebb` / `79a303c` / `gen9` layers
    or clobbering outer foreign wrappers installed after Wave-13."""
    blocks_unpatched = 0
    fa3d_unpatched = 0
    fp8_linears_unpatched = 0
    raw_root = _w13_unwrap_module(model)
    anc = raw_root.__dict__.get("_w13_root_anchor")
    root_tok: _g_sm103._GluonOwnerToken | None = (
        anc.tok if (isinstance(anc, _g_sm103._GluonRootAnchor) and anc.matches_root(raw_root)) else None
    )
    for orig in _w13_iter_unique_modules(model):
        if getattr(orig, "_w13_blk_patched", False):
            act_b, owners_b = _g_sm103._gluon_classify_unpatch_action(
                orig, "_w13_blk_owners", root_tok, raw_root, "_w13_unpatched_self_root"
            )
            if act_b == "drop_owner" and root_tok is not None:
                owners_b.discard(root_tok)
                orig._w13_blk_owners = owners_b  # type: ignore[attr-defined]
                if orig is raw_root:
                    raw_root._w13_unpatched_self_root = True  # type: ignore[attr-defined]
            elif act_b == "restore":
                _w13_restore_method(orig, "_apply_norm2_mlp_pair", "_orig_w13_apply_norm2_mlp_pair", "_w13_bound_apply_norm2_mlp_pair")
                _w13_restore_method(orig, "_run_norm1_qkv_pending", "_orig_w13_run_norm1_qkv_pending", "_w13_bound_run_norm1_qkv_pending")
                _w13_restore_method(orig, "_make_q1_wo_fn", "_orig_w13_make_q1_wo_fn", "_w13_bound_make_q1_wo_fn")
                if hasattr(orig, "_w13_bound_make_q1_bhld_wo_fn") or hasattr(orig, "_orig_w13_make_q1_bhld_wo_fn"):
                    _w13_restore_method(
                        orig, "_make_q1_bhld_wo_fn", "_orig_w13_make_q1_bhld_wo_fn", "_w13_bound_make_q1_bhld_wo_fn"
                    )
                if hasattr(orig, "_w13_bound_forward_fa_asym_topk") or hasattr(orig, "_orig_w13_forward_fa_asym_topk"):
                    _w13_restore_method(
                        orig, "_forward_fa_asym_topk", "_orig_w13_forward_fa_asym_topk", "_w13_bound_forward_fa_asym_topk"
                    )
                for attr in ("_w13_blk_patched", "_w13_blk_owners", "_w13_mxfp8_enabled", "_w13_unpatched_self_root"):
                    orig.__dict__.pop(attr, None)
                blocks_unpatched += 1

        if getattr(orig, "_w13_fa3d_patched", False):
            act_f, owners_f = _g_sm103._gluon_classify_unpatch_action(
                orig, "_w13_fa3d_owners", root_tok, raw_root, "_w13_unpatched_self_root"
            )
            if act_f == "drop_owner" and root_tok is not None:
                owners_f.discard(root_tok)
                orig._w13_fa3d_owners = owners_f  # type: ignore[attr-defined]
                if orig is raw_root:
                    raw_root._w13_unpatched_self_root = True  # type: ignore[attr-defined]
            elif act_f == "restore":
                _w13_restore_method(orig, "_run_out_proj", "_orig_w13_fa3d_run_out_proj", "_w13_bound_fa3d_run_out_proj")
                for attr in ("_w13_fa3d_patched", "_w13_fa3d_owners", "_w13_mxfp8_enabled", "_w13_unpatched_self_root"):
                    orig.__dict__.pop(attr, None)
                fa3d_unpatched += 1

        if getattr(orig, "_w13_fp8_linear_patched", False):
            act_l, owners_l = _g_sm103._gluon_classify_unpatch_action(
                orig, "_w13_fp8_linear_owners", root_tok, raw_root, "_w13_unpatched_self_root"
            )
            if act_l == "drop_owner" and root_tok is not None:
                owners_l.discard(root_tok)
                orig._w13_fp8_linear_owners = owners_l  # type: ignore[attr-defined]
                if orig is raw_root:
                    raw_root._w13_unpatched_self_root = True  # type: ignore[attr-defined]
            elif act_l == "restore":
                _w13_restore_method(orig, "forward", "_orig_w13_fp8_linear_forward", "_w13_bound_fp8_linear_forward")
                for attr in ("_w13_fp8_linear_patched", "_w13_fp8_linear_owners", "_w13_mxfp8_enabled", "_w13_unpatched_self_root"):
                    orig.__dict__.pop(attr, None)
                fp8_linears_unpatched += 1

    if root_tok is not None:
        root_tok.alive = False
        raw_root.__dict__.pop("_w13_root_anchor", None)

    return {
        "blocks_unpatched": blocks_unpatched,
        "fa3d_unpatched": fa3d_unpatched,
        "fp8_linears_unpatched": fp8_linears_unpatched,
    }


def set_wave13_mxfp8_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle Wave-13 MXFP8 TMA + fast dispatch on all patched modules without unpatching."""
    n = 0
    for orig in _w13_iter_unique_modules(model):
        if (
            getattr(orig, "_w13_blk_patched", False)
            or getattr(orig, "_w13_fa3d_patched", False)
            or getattr(orig, "_w13_fp8_linear_patched", False)
        ):
            orig._w13_mxfp8_enabled = bool(enabled)  # type: ignore[attr-defined]
            n += 1
    return n


__all__ = [
    "is_wave13_mxfp8_sm103_available",
    "get_wave13_compiled_kernels",
    "clear_wave13_caches",
    "patch_trunk_wave13_mxfp8_sm103",
    "unpatch_trunk_wave13_mxfp8_sm103",
    "set_wave13_mxfp8_enabled",
]
