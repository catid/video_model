"""Track 1 Gen 9A `fp8_trunk` Speedup Pack: `B1` (`_scaled_mm_v2` + `nvfp4_mlp` `_fast_triton_launch`)
+ `B2` (`Q1-v2` Packed 1-GEMM Shared-QKV & AsymKV MXFP8 + Single-Read AsymKV Norm + `Q1-v2` Hybrid knob)
+ `C1` (`1-Stage u32` Dual-Axis `SWIZZLE_32_4_4` MXFP8 Quantizers + `nvfp4_min_m=8000` `256²` unlock).

Directly executes `b300_400m_scratch/docs/gen9_q1_regression_and_sub85ms.md` (§1.3, §4 `B1`/`B2`/`C1`, §5 Lane 2)
and `docs/gen9_sub95ms_8gpu_roadmap.md` (`G9-K1` + `G9-K3`) as a zero-math-change drop-in on live `1716a62`
`VOSHybridBlock` models (`g8b_1` `2H:2G:4A`, `g8b_8` `2H:0G:6A`, `256²/384²/512²/640²`, `T=8/T=16`), with:
- **Zero edits to `b300_400m_scratch/`**, **separate `wq/wk/wv` weights preserved for `NorOKLS(2048)`**,
- **100% public `torch.library.Library("gb300_lab", "IMPL")` `AutocastCUDA`** + exact non-aliasing `register_fake`,
- **`0` register spills**, **`SMEM <= 48 KiB << 99 KiB`**, **16B pointer alignment guard** on cached Triton launchers,
- **Cold `CUDAGraph` safety**, **`need_bwd` no-grad/eval ring preservation**, **`_is_checkpoint_recomputing()`** guard,
- **BF16 cooldown compliance** (`fp8_active=False` / `_nvfp4_active=False` / `_nvfp4_qkv_active=False`).
"""

from __future__ import annotations

import collections
import contextlib
import copy
import ctypes
import functools
import inspect
import itertools
import math
import sys
import types
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._higher_order_ops.effects import _EffectType, _register_effectful_op
from torch._library.custom_ops import CustomOpDef
from torch._subclasses.fake_tensor import FakeTensor

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

from second_opt.vos import attention_3d as _so_a3d
from second_opt.vos import fp8_fused as _so_fp8f
from second_opt.vos import nvfp4_mlp as _so_nv4m
from second_opt.vos import nvfp4_qkv as _so_nv4q
from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_linear import FP8Linear
from second_opt.vos.models import VOSHybridBlock, VOSMLP

_TRITON_FP_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16, torch.float32)


def _resolve_cuda_compute_dtype(x: torch.Tensor) -> torch.dtype:
    """LowerPrecisionFp autocast guard: cast {fp16, bf16, fp32} to CUDA autocast dtype while preserving float64 (#1704-2)."""
    if x.is_cuda and torch.is_autocast_enabled("cuda") and x.dtype in _TRITON_FP_DTYPES:
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _resolve_cpu_compute_dtype(x: torch.Tensor) -> torch.dtype:
    """LowerPrecisionFp CPU autocast guard: cast {fp16, bf16, fp32} to CPU autocast dtype while preserving float64/int/bool."""
    if (not x.is_cuda) and x.device.type == "cpu" and torch.is_autocast_enabled("cpu") and x.dtype in _TRITON_FP_DTYPES:
        return torch.get_autocast_dtype("cpu")
    return x.dtype

FP8_E4M3_MAX: float = 448.0
FP8_E5M2_MAX: float = 57344.0
NVFP4_MAX_PRODUCT: float = 6.0 * 448.0

# =============================================================================
# 0. Fast Dispatch Helpers (`_scaled_mm_v2`, `_gen9_fast_triton_launch`, Sentinels)
# =============================================================================

try:
    _HAS_SCALED_MM_V2: bool = hasattr(torch, "_scaled_mm_v2")
    _HAS_SCALED_MM_V2_OUT: bool = (
        hasattr(torch.ops, "aten")
        and hasattr(torch.ops.aten, "_scaled_mm_v2")
        and hasattr(torch.ops.aten._scaled_mm_v2, "out")
    )
    _MXFP8_RECIPE_INTS: list[int] = [int(F.ScalingType.BlockWise1x32)]
    _MXFP8_SWIZ_INTS: list[int] = [int(F.SwizzleType.SWIZZLE_32_4_4)]
    _NVFP4_RECIPE_INTS: list[int] = [
        int(F.ScalingType.BlockWise1x16),
        int(F.ScalingType.TensorWise),
    ]
    _NVFP4_SWIZ_INTS: list[int] = [
        int(F.SwizzleType.SWIZZLE_32_4_4),
        int(F.SwizzleType.NO_SWIZZLE),
    ]
except Exception:  # pragma: no cover
    _HAS_SCALED_MM_V2 = False
    _HAS_SCALED_MM_V2_OUT = False
    _MXFP8_RECIPE_INTS = []
    _MXFP8_SWIZ_INTS = []
    _NVFP4_RECIPE_INTS = []
    _NVFP4_SWIZ_INTS = []


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _pad_up(a: int, m: int) -> int:
    return ((a + m - 1) // m) * m


def _gen9_sym_pad_up(a: Any, m: int) -> Any:
    return a + ((-a) % m)


def _gen9_sym_ceil_div(a: Any, d: int) -> Any:
    return (a + (d - 1)) // d


def _gen9_narrow_rows(t: torch.Tensor, m: Any) -> torch.Tensor:
    """Narrow leading row dimension to `m`; clone when tracing so AOTAutograd `collect_metadata_analysis`
    (`o._base` `has_same_metadata`, pytorch#191449) never guards `m == R_pad` on multiple-of-tile inputs."""
    out = t.narrow(0, 0, m)
    return out.clone() if torch.compiler.is_compiling() else out


def _cast_cuda_autocast_fp(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if t.is_cuda and t.dtype in _TRITON_FP_DTYPES and t.dtype != dt:
        return t.to(dtype=dt)
    return t


def _cast_cpu_autocast_fp(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if (not t.is_cuda) and t.device.type == "cpu" and t.dtype in _TRITON_FP_DTYPES and t.dtype != dt:
        return t.to(dtype=dt)
    return t


def _gen9_align16_cuda(t: torch.Tensor) -> torch.Tensor:
    """Contiguous + 16B-aligned + resolved neg/conj on CUDA so Triton always compiles the `tt.divisibility=16` path
    (0/0 B spills, #1541, #1712-4). Never inspects `data_ptr()` during `torch.compile` or on `FakeTensor`/`FunctionalTensor`."""
    if t.is_neg():
        t = t.resolve_neg()
    if t.is_conj():
        t = t.resolve_conj()
    tc = t if t.is_contiguous() else t.contiguous()
    if (
        tc.is_cuda
        and (not torch.compiler.is_compiling())
        and (type(tc) is torch.Tensor or type(tc) is nn.Parameter)
        and (tc.data_ptr() & 15) != 0
    ):
        return tc.clone(memory_format=torch.contiguous_format)
    return tc


def _mxfp8_scaled_mm_v2(
    a_fp8: torch.Tensor,
    sa: torch.Tensor,
    b_fp8_t: torch.Tensor,
    sb: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-identical zero-wrapper MXFP8 `torch._scaled_mm_v2` (optional `.out` pre-allocated buffer)."""
    if out_buf is not None and _HAS_SCALED_MM_V2_OUT and (not torch.compiler.is_compiling()):
        return torch.ops.aten._scaled_mm_v2.out(
            a_fp8,
            b_fp8_t,
            [sa],
            _MXFP8_RECIPE_INTS,
            _MXFP8_SWIZ_INTS,
            [sb],
            _MXFP8_RECIPE_INTS,
            _MXFP8_SWIZ_INTS,
            None,
            output_dtype,
            (),
            False,
            out=out_buf,
        )
    if _HAS_SCALED_MM_V2:
        return torch._scaled_mm_v2(
            a_fp8,
            b_fp8_t,
            [sa],
            _MXFP8_RECIPE_INTS,
            _MXFP8_SWIZ_INTS,
            [sb],
            _MXFP8_RECIPE_INTS,
            _MXFP8_SWIZ_INTS,
            None,
            output_dtype,
            (),
            False,
        )
    return F.scaled_mm(
        a_fp8,
        b_fp8_t,
        sa,
        F.ScalingType.BlockWise1x32,
        sb,
        F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
        output_dtype=output_dtype,
        use_fast_accum=False,
    )


def _mxfp8_wgrad_mm_v2(
    dy_col_t: torch.Tensor,
    sdy_col: torch.Tensor,
    x_col_t: torch.Tensor,
    sx_col: torch.Tensor,
    w_dtype: torch.dtype,
) -> torch.Tensor:
    out_dt = torch.float32 if w_dtype != torch.bfloat16 else torch.bfloat16
    dw = _mxfp8_scaled_mm_v2(dy_col_t, sdy_col, x_col_t.t(), sx_col, output_dtype=out_dt)
    return dw.to(dtype=w_dtype) if dw.dtype != w_dtype else dw


def _nvfp4_scaled_mm_v2(
    a_fp4: torch.Tensor,
    sa_blk: torch.Tensor,
    sa_glob: torch.Tensor,
    b_fp4_t: torch.Tensor,
    sb_blk: torch.Tensor,
    sb_glob: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if _HAS_SCALED_MM_V2:
        return torch._scaled_mm_v2(
            a_fp4,
            b_fp4_t,
            [sa_blk, sa_glob],
            _NVFP4_RECIPE_INTS,
            _NVFP4_SWIZ_INTS,
            [sb_blk, sb_glob],
            _NVFP4_RECIPE_INTS,
            _NVFP4_SWIZ_INTS,
            None,
            output_dtype,
            (),
            False,
        )
    return F.scaled_mm(
        a_fp4,
        b_fp4_t,
        [sa_blk, sa_glob],
        [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        [sb_blk, sb_glob],
        [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        output_dtype=output_dtype,
        use_fast_accum=False,
    )


def _nvfp4_wgrad_mm_v2(
    dy_col_t: torch.Tensor,
    sdy_col: torch.Tensor,
    sdy_g: torch.Tensor,
    x_col: torch.Tensor,
    sx_col: torch.Tensor,
    sx_g: torch.Tensor,
    w_dtype: torch.dtype,
) -> torch.Tensor:
    out_dt = torch.float32 if w_dtype != torch.bfloat16 else torch.bfloat16
    dw = _nvfp4_scaled_mm_v2(dy_col_t, sdy_col, sdy_g, x_col, sx_col, sx_g, output_dtype=out_dt)
    return dw.to(dtype=w_dtype) if dw.dtype != w_dtype else dw


_GEN9_EMPTY_SENTINELS: dict[tuple[str, int | None, torch.dtype], torch.Tensor] = {}


def _gen9_has_valid_real_cuda_ordinal(dev: torch.device) -> bool:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    idx = 0 if dev.index is None else int(dev.index)
    return 0 <= idx < int(torch.cuda.device_count())


def _gen9_safe_cuda_device_ctx(dev: torch.device, t_ref: torch.Tensor | None = None) -> Any:
    if (
        torch.compiler.is_compiling()
        or (t_ref is not None and isinstance(t_ref, FakeTensor))
        or torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is not None
        or not _gen9_has_valid_real_cuda_ordinal(dev)
    ):
        return contextlib.nullcontext()
    return torch.cuda.device(dev)


def _gen9_empty_sentinel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Zero-element `(0,)` sentinel (cold-CUDAGraph, `inference_mode`, & `torch.compile` safe)."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device() if torch.cuda.is_available() else 0)
    compiling = torch.compiler.is_compiling()
    key = (dev.type, dev.index, dtype)
    if compiling:
        t_c = _GEN9_EMPTY_SENTINELS.get(key)
        if t_c is not None and t_c.device == dev:
            return t_c
        return torch.empty((0,), device=dev, dtype=dtype)
    if torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is not None:
        return torch.empty((0,), device=dev, dtype=dtype)
    if _gen9_has_valid_real_cuda_ordinal(dev):
        with torch.cuda.device(dev):
            if torch.cuda.is_current_stream_capturing():
                with torch.inference_mode(False):
                    return torch.empty((0,), device=dev, dtype=dtype)
    t = _GEN9_EMPTY_SENTINELS.get(key)
    if t is None or t.device != dev or t.is_inference():
        with torch.inference_mode(False):
            t = torch.empty((0,), device=dev, dtype=dtype)
        _GEN9_EMPTY_SENTINELS[key] = t
    return t


_GEN9_ENABLE_FAST_LAUNCH: bool = True
_GEN9_TRITON_CK_CACHE: dict[Any, tuple[Any, Any, Any, Any]] = {}


def _gen9_has_triton_hooks() -> bool:
    if not _HAS_TRITON or triton is None:
        return True
    try:
        knobs = getattr(triton, "knobs", None)
        rt = getattr(knobs, "runtime", None) if knobs is not None else None
        if rt is None:
            return True
        if getattr(rt, "debug", False) or getattr(rt, "interpret", False):
            return True
        eh = getattr(rt, "launch_enter_hook", None)
        if eh is not None and bool(getattr(eh, "calls", True)):
            return True
        xh = getattr(rt, "launch_exit_hook", None)
        if xh is not None and bool(getattr(xh, "calls", True)):
            return True
    except Exception:
        return True
    return False


def _gen9_int_spec_tag(v: int) -> int:
    """Triton 3.9 integer specialization tag matching `mangle_type` (`i32` vs `i64`) + `% 16 == 0` / `== 1`."""
    iv = int(v)
    if iv == 1:
        return 0
    if -(1 << 31) <= iv < (1 << 31):
        return 1 if (iv % 16 == 0) else 2
    return 3 if (iv % 16 == 0) else 4


def _gen9_fast_triton_launch(
    jit_fn: Any,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
) -> None:
    """Zero-overhead Triton 3.9 cached launcher with strict 16B alignment, device context, & hook guards."""
    with torch.cuda.device(device):
        if _GEN9_ENABLE_FAST_LAUNCH and (not torch.compiler.is_compiling()):
            aligned_16 = True
            for a in runtime_args:
                if isinstance(a, torch.Tensor) and a.numel() > 0 and ((a.data_ptr() & 15) != 0):
                    aligned_16 = False
                    break
            if aligned_16 and (not _gen9_has_triton_hooks()):
                entry = _GEN9_TRITON_CK_CACHE.get(cache_key)
                if entry is not None:
                    run_fn, fn_handle, packed_meta, _ck = entry
                    gx = int(grid[0])
                    gy = int(grid[1]) if len(grid) > 1 else 1
                    gz = int(grid[2]) if len(grid) > 2 else 1
                    stream = torch.cuda.current_stream(device).cuda_stream
                    run_fn(gx, gy, gz, stream, fn_handle, packed_meta, None, None, None, *runtime_args)
                    return
                ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
                if (
                    ck is not None
                    and hasattr(ck, "run")
                    and hasattr(ck, "function")
                    and hasattr(ck, "packed_metadata")
                ):
                    _GEN9_TRITON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata, ck)
                return
        jit_fn[grid](*runtime_args, **constexpr_kwargs)


def get_gen9_compiled_kernels() -> dict[Any, Any]:
    """Return cached Triton CompiledKernel objects for spill/SMEM hardware auditing."""
    return {k: v[3] for k, v in _GEN9_TRITON_CK_CACHE.items()}


def clear_gen9_kernel_cache() -> None:
    _GEN9_TRITON_CK_CACHE.clear()
    _GEN9_EMPTY_SENTINELS.clear()


def _no_active_torch_modes() -> bool:
    """False whenever a `TorchDispatchMode` (e.g. non-reentrant SAC `CachingTorchDispatchMode`) or `TorchFunctionMode`
    is active, so all `_exec_*` helpers route through `@torch.library.custom_op` instead of raw `_impl_*` (#1733-2)."""
    return (
        torch._C._len_torch_dispatch_stack() == 0
        and not torch.overrides._is_torch_function_mode_enabled()
    )


def _gen9_write_trailer_words_int32(dst: torch.Tensor, src_meta: dict[str, Any]) -> None:
    """Write `(w0, rid, rep, w3, w4, w5)` into `dst[-1, :]` ONLY when `dst` is a valid `[>=2, 6]` `int32` tensor
    (supporting both contiguous and non-contiguous `int32` views on CPU & CUDA; #1884-1, #1880-1b, #1915-2c)."""
    if (
        not _gen9_is_real_storage_tensor(dst)
        or dst.dtype != torch.int32
        or dst.ndim != 2
        or int(dst.shape[1]) != 6
        or int(dst.shape[0]) < 2
        or dst.is_neg()
        or dst.is_conj()
    ):
        return
    rid = int(src_meta.get("live_ring_id", 0)) & 0x7FFFFFFF
    rep = int(src_meta.get("snap_rot_epoch", 0)) & 0x7FFFFFFF
    smask = int(src_meta.get("snap_seeded_mask", 0))
    w0 = _GEN9_TRAILER_MAGIC_0
    w3 = smask & 0x7FFFFFFF
    w4 = ((smask >> 31) & 0x1FFFFFFF) | (1 << 29) | (1 << 30 if bool(src_meta.get("is_bwd_snap", True)) else 0)
    w5 = _GEN9_TRAILER_MAGIC_5
    t_row = int(dst.shape[0]) - 1
    with torch.inference_mode(False):
        if dst.device.type == "cpu" and (not dst.is_neg()):
            s0, s1 = int(dst.stride(0)), int(dst.stride(1))
            st_nbytes = int(dst.untyped_storage().nbytes())
            base_off_b = int(dst.storage_offset()) * 4
            base_ptr = int(dst.data_ptr())
            vals = (w0, rid, rep, w3, w4, w5)
            if s0 >= 0 and s1 >= 0 and base_off_b + (t_row * s0 + 5 * s1 + 1) * 4 <= st_nbytes:
                for j in range(6):
                    ctypes.c_int32.from_address(base_ptr + (t_row * s0 + j * s1) * 4).value = int(vals[j])
            elif not dst.is_inference():
                with _gen9_preserve_ring_version(dst):
                    dst[t_row].copy_(torch.tensor(vals, device="cpu", dtype=torch.int32))
        elif _HAS_TRITON and dst.is_cuda and dst.is_contiguous() and (not dst.is_neg()):
            with torch.cuda.device(dst.device):
                _gen9_fast_triton_launch(
                    _gen9_write_trailer_kernel,
                    ("g9_wtrail", dst.device.index),
                    (1,),
                    (dst, t_row, w0, rid, rep, w3, w4, w5),
                    {"num_warps": 1},
                    dst.device,
                )
        elif not dst.is_inference():
            dev_ctx = torch.cuda.device(dst.device) if (dst.is_cuda and torch.cuda.is_available()) else contextlib.nullcontext()
            with dev_ctx, _gen9_preserve_ring_version(dst):
                dst[t_row].copy_(torch.tensor([w0, rid, rep, w3, w4, w5], device=dst.device, dtype=torch.int32))


def _gen9_subst_materialized_snap_tree(obj: Any) -> Any:
    if type(obj) is _Gen9SnapTensor:
        return obj._materialized_plain_tensor()
    if isinstance(obj, tuple):
        return tuple(_gen9_subst_materialized_snap_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_gen9_subst_materialized_snap_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _gen9_subst_materialized_snap_tree(v) for k, v in obj.items()}
    return obj


def _gen9_unwrap_snap_tree_plain(obj: Any) -> Any:
    if type(obj) is _Gen9SnapTensor:
        return obj.as_subclass(torch.Tensor)
    if isinstance(obj, tuple):
        return tuple(_gen9_unwrap_snap_tree_plain(x) for x in obj)
    if isinstance(obj, list):
        return [_gen9_unwrap_snap_tree_plain(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _gen9_unwrap_snap_tree_plain(v) for k, v in obj.items()}
    return obj


_GEN9_SNAP_COPY_TRANSPORT_FUNCS: set[Any] = {
    x
    for x in (
        torch.Tensor.clone,
        torch.clone,
        torch.ops.aten.clone.default,
        torch.Tensor.to,
        getattr(torch, "_to_copy", None),
        torch.ops.aten._to_copy.default,
        torch.Tensor.cpu,
        torch.Tensor.cuda,
        torch.Tensor.contiguous,
        torch.Tensor.pin_memory,
    )
    if x is not None
}

_GEN9_SNAP_VIEW_TRANSPORT_FUNCS: set[Any] = {
    x
    for x in (
        torch.Tensor.detach,
        torch.detach,
        torch.ops.aten.detach.default,
        torch.Tensor.__getitem__,
        torch.Tensor.view,
        torch.ops.aten.view.default,
        torch.ops.aten._unsafe_view.default,
        torch.Tensor.reshape,
        torch.reshape,
        getattr(getattr(torch.Tensor, "data", None), "__get__", None),
        getattr(getattr(torch.Tensor, "real", None), "__get__", None),
    )
    if x is not None
}

_GEN9_SNAP_INPLACE_DUNDER_NAMES: frozenset[str] = frozenset(
    {
        "__iadd__",
        "__isub__",
        "__imul__",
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
    }
)

_GEN9_SNAP_VIEW_PROP_GETTERS: set[Any] = {
    g
    for g in (
        getattr(getattr(torch.Tensor, pname, None), "__get__", None)
        for pname in ("T", "H", "mT", "mH", "real", "imag", "data")
    )
    if g is not None
}

_GEN9_SNAP_POTENTIAL_VIEW_FUNCS: set[Any] = _GEN9_SNAP_VIEW_TRANSPORT_FUNCS | {
    x
    for x in (
        torch.Tensor.unsqueeze,
        torch.unsqueeze,
        torch.ops.aten.unsqueeze.default,
        torch.Tensor.squeeze,
        torch.squeeze,
        torch.Tensor.flatten,
        torch.flatten,
        torch.Tensor.as_strided,
        torch.as_strided,
        torch.Tensor.narrow,
        torch.narrow,
        torch.Tensor.select,
        torch.select,
        torch.Tensor.slice_scatter if hasattr(torch.Tensor, "slice_scatter") else None,
        torch.Tensor.transpose,
        torch.transpose,
        torch.Tensor.t,
        torch.t,
        torch.Tensor.permute,
        torch.permute,
        torch.Tensor.movedim,
        torch.movedim,
        torch.Tensor.swapaxes,
        torch.swapaxes,
        torch.Tensor.swapdims,
        torch.swapdims,
        torch.Tensor.expand,
        torch.Tensor.expand_as,
        torch.unbind,
        torch.Tensor.unbind,
        torch.split,
        torch.Tensor.split,
        torch.chunk,
        torch.Tensor.chunk,
        torch.tensor_split,
        torch.Tensor.tensor_split,
        getattr(torch, "_neg_view", None),
        torch.Tensor.conj,
        torch.conj,
        torch.Tensor.view_as,
    )
    if x is not None
}

_GEN9_SNAP_OPCHECK_UNARY_FUNCS: set[Any] = {
    x
    for x in (
        torch.isfinite,
        torch.isnan,
        torch.isinf,
        torch.all,
        torch.any,
        torch.Tensor.all,
        torch.Tensor.any,
        torch.Tensor.__bool__,
        torch.Tensor.item,
    )
    if x is not None
}

_GEN9_SNAP_OPCHECK_BINARY_FUNCS: set[Any] = {
    x
    for x in (
        torch.isclose,
        torch.allclose,
        torch.equal,
        torch.eq,
        torch.ne,
        torch.Tensor.eq,
        torch.Tensor.ne,
        torch.Tensor.__eq__,
        torch.Tensor.__ne__,
        torch.sub,
        torch.Tensor.sub,
        torch.Tensor.__sub__,
    )
    if x is not None
}


def _gen9_count_snap_tensors(obj: Any) -> int:
    if type(obj) is _Gen9SnapTensor:
        return 1
    if isinstance(obj, (tuple, list)):
        return sum(_gen9_count_snap_tensors(x) for x in obj)
    if isinstance(obj, dict):
        return sum(_gen9_count_snap_tensors(v) for v in obj.values())
    return 0


def _gen9_ret_aliases_storage(ret: Any, st_cdata: int) -> bool:
    if isinstance(ret, torch.Tensor):
        return _gen9_is_real_storage_tensor(ret) and ret.untyped_storage()._cdata == st_cdata
    if isinstance(ret, (tuple, list)):
        return any(isinstance(x, torch.Tensor) and _gen9_is_real_storage_tensor(x) and x.untyped_storage()._cdata == st_cdata for x in ret)
    return False


class _Gen9SnapTensor(torch.Tensor):
    """Deterministic-value ring snapshot tensor resolving live-ring metadata via `_GEN9_SNAP_META[(st, vk)]`,
    materializing `(rid, rot_epoch)` into `int32` destination/packed trailer rows while keeping its own `int32`
    payload `100%` deterministic (`w1=0, w2=0`) for `torch.library.opcheck` (#1857-1a,1b, #1858-2, #1880-1, #1884-1,2, #1886-2, #1915-2)."""

    @staticmethod
    def _wrap(t: torch.Tensor, _meta: dict[str, Any] | None = None) -> "_Gen9SnapTensor":
        return t if type(t) is _Gen9SnapTensor else t.as_subclass(_Gen9SnapTensor)

    def _materialized_plain_tensor(self) -> torch.Tensor:
        with torch.inference_mode(False):
            plain = self.as_subclass(torch.Tensor).detach().clone(memory_format=torch.contiguous_format)
        meta = _gen9_get_snap_meta(self)
        if isinstance(meta, dict):
            _gen9_write_trailer_words_int32(plain, meta)
        return plain

    def _materialized_plain_cpu(self) -> torch.Tensor:
        return self._materialized_plain_tensor().cpu()

    def numpy(self, *args: Any, **kwargs: Any) -> Any:
        return self._materialized_plain_cpu().numpy(*args, **kwargs)

    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        arr = self._materialized_plain_cpu().numpy()
        return arr.astype(dtype) if dtype is not None else arr

    def __deepcopy__(self, memo: dict[int, Any]) -> torch.Tensor:
        meta = _gen9_get_snap_meta(self)
        with torch.inference_mode(False):
            c = self.as_subclass(torch.Tensor).detach().clone(memory_format=torch.contiguous_format)
        if isinstance(meta, dict):
            m_cp = dict(meta)
            m_cp["trailer_materialized"] = False
            res: torch.Tensor = _Gen9SnapTensor._wrap(c)
            _gen9_set_snap_meta(res, m_cp)
        else:
            res = c
        memo[id(self)] = res
        return res

    def __reduce_ex__(self, proto: int) -> Any:
        return self._materialized_plain_tensor().__reduce_ex__(proto)

    @classmethod
    def __torch_function__(cls, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        if kwargs is None:
            kwargs = {}
        fname = getattr(func, "__name__", "")
        if (
            (fname == "__get__" and func not in _GEN9_SNAP_VIEW_PROP_GETTERS)
            or (
                isinstance(fname, str)
                and (
                    fname.startswith(("is_", "_is_"))
                    or fname
                    in (
                        "untyped_storage",
                        "storage",
                        "storage_offset",
                        "stride",
                        "size",
                        "dim",
                        "ndimension",
                        "numel",
                        "nelement",
                        "element_size",
                        "data_ptr",
                        "get_device",
                        "has_names",
                        "_has_symbolic_sizes_strides",
                    )
                )
            )
            or (
                torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is not None
                and len(args) >= 1
                and isinstance(args[0], torch.Tensor)
                and not isinstance(args[0], FakeTensor)
            )
        ):
            return super().__torch_function__(func, types, args, kwargs)

        _aten_rs = getattr(torch.ops.aten, "record_stream", None)
        if fname in ("record_stream", "record_stream.default") or (
            _aten_rs is not None and func in (_aten_rs, getattr(_aten_rs, "default", None))
        ):
            return func(*_gen9_unwrap_snap_tree_plain(args), **_gen9_unwrap_snap_tree_plain(kwargs))

        # 1. `out=` kwarg (#1884-2 + #1915-2a): materialize `_Gen9SnapTensor` inputs BEFORE invalidating & downgrading `out`!
        out_kw = kwargs.get("out")
        if out_kw is not None:
            mat_args = _gen9_subst_materialized_snap_tree(args)
            mat_kw = {k: (v if k == "out" else _gen9_subst_materialized_snap_tree(v)) for k, v in kwargs.items()}
            out_seq = out_kw if isinstance(out_kw, (tuple, list)) else (out_kw,)
            for ot in out_seq:
                if isinstance(ot, torch.Tensor):
                    _gen9_invalidate_snap_meta_overlapping(ot)
                    if type(ot) is _Gen9SnapTensor:
                        ot.__class__ = torch.Tensor
            mat_kw["out"] = _gen9_unwrap_snap_tree_plain(out_kw)
            return _gen9_unwrap_snap_tree_plain(func(*mat_args, **mat_kw))

        # 2. `dst.copy_(src)` (#1884-1,2 + #1880-1a,1b + #1915-2c + #1954-2b + #1974-P2-1 `other=`/`src=` kwargs):
        _aten_cp = getattr(torch.ops.aten, "copy_", None)
        if (
            func in (torch.Tensor.copy_, getattr(_aten_cp, "default", None), _aten_cp)
            and len(args) >= 1
            and (len(args) >= 2 or "other" in kwargs or "src" in kwargs)
        ):
            dst = args[0]
            has_pos_src = len(args) >= 2
            src_kw_key = "" if has_pos_src else ("other" if "other" in kwargs else "src")
            src = args[1] if has_pos_src else kwargs[src_kw_key]
            src_meta = _gen9_get_snap_meta(src) if type(src) is _Gen9SnapTensor else None
            is_valid_snap_dst = (
                isinstance(src_meta, dict)
                and isinstance(dst, torch.Tensor)
                and _gen9_is_real_storage_tensor(dst)
                and dst.dtype == torch.int32
                and dst.ndim == 2
                and tuple(dst.shape) == tuple(src.shape)
                and int(dst.shape[1]) == 6
                and int(dst.shape[0]) >= 2
                and (not dst.is_neg())
                and (not dst.is_conj())
            )
            if isinstance(dst, torch.Tensor):
                _gen9_invalidate_snap_meta_overlapping(dst)
                if type(dst) is _Gen9SnapTensor:
                    dst.__class__ = torch.Tensor
            p_dst = dst.as_subclass(torch.Tensor) if type(dst) is _Gen9SnapTensor else dst
            p_src = (
                src._materialized_plain_tensor()
                if (is_valid_snap_dst and type(src) is _Gen9SnapTensor and src.device != p_dst.device)
                else (src.as_subclass(torch.Tensor) if type(src) is _Gen9SnapTensor else src)
            )
            if has_pos_src:
                ret = func(p_dst, p_src, *_gen9_unwrap_snap_tree_plain(args[2:]), **_gen9_unwrap_snap_tree_plain(kwargs))
            else:
                kw_cp = _gen9_unwrap_snap_tree_plain(kwargs)
                kw_cp[src_kw_key] = p_src
                ret = func(p_dst, *_gen9_unwrap_snap_tree_plain(args[1:]), **kw_cp)
            if is_valid_snap_dst and isinstance(src_meta, dict):
                if p_dst.device == src.device:
                    _gen9_write_trailer_words_int32(dst, src_meta)
                dst_m = dict(src_meta)
                dst_m["trailer_materialized"] = True
                _gen9_set_snap_meta(dst, dst_m)
            return ret.as_subclass(torch.Tensor) if type(ret) is _Gen9SnapTensor else ret

        # 3. `dst[idx] = val` (`__setitem__`, #1880-1a,1b + #1884-2 `saved_tensors_hooks(buf[0] = t)`):
        if func is torch.Tensor.__setitem__ and len(args) >= 3:
            dst, idx, val = args[0], args[1], args[2]
            if isinstance(dst, torch.Tensor):
                _gen9_invalidate_snap_meta_overlapping(dst)
                if type(dst) is _Gen9SnapTensor:
                    dst.__class__ = torch.Tensor
            val_eff = val._materialized_plain_tensor() if type(val) is _Gen9SnapTensor else _gen9_unwrap_snap_tree_plain(val)
            return torch.Tensor.__setitem__(dst, _gen9_unwrap_snap_tree_plain(idx), val_eff)

        # 4. Any other in-place mutation (`zero_`, `fill_`, `add_`, `set_`, `&=`, `^=`, `+=`, ...; #1880-1a, #1922-1b):
        if isinstance(fname, str) and (
            fname in _GEN9_SNAP_INPLACE_DUNDER_NAMES
            or (
                fname.endswith("_")
                and not fname.startswith("__")
                and fname not in ("pin_memory_", "requires_grad_", "record_stream")
            )
        ):
            t0_ip = args[0] if (len(args) >= 1 and isinstance(args[0], torch.Tensor)) else None
            if t0_ip is not None:
                _gen9_invalidate_snap_meta_overlapping(t0_ip)
                if type(t0_ip) is _Gen9SnapTensor:
                    t0_ip.__class__ = torch.Tensor
            ret_ip = func(*_gen9_unwrap_snap_tree_plain(args), **_gen9_unwrap_snap_tree_plain(kwargs))
            if t0_ip is not None and fname in ("set_", "resize_"):
                _gen9_invalidate_snap_meta_overlapping(t0_ip)
            return ret_ip.as_subclass(torch.Tensor) if type(ret_ip) is _Gen9SnapTensor else ret_ip

        # 5. Deterministic 2-snap `opcheck` comparison (`count >= 2`) & unary finiteness vs 1-snap comparison (#1915-P2-2):
        if func in _GEN9_SNAP_OPCHECK_UNARY_FUNCS or (
            func in _GEN9_SNAP_OPCHECK_BINARY_FUNCS
            and (_gen9_count_snap_tensors(args) + _gen9_count_snap_tensors(kwargs)) >= 2
        ):
            ret_cmp = func(*_gen9_unwrap_snap_tree_plain(args), **_gen9_unwrap_snap_tree_plain(kwargs))
            return _gen9_unwrap_snap_tree_plain(ret_cmp)

        # 6. Whole-snapshot transport ops (`clone`, `detach`, `to`, `s[:]`) & storage-aliasing views (`s.view(uint8)`, `s.T`, `s.data`):
        src0 = args[0] if len(args) >= 1 else None
        src_m = _gen9_get_snap_meta(src0) if type(src0) is _Gen9SnapTensor else None
        if (
            isinstance(src_m, dict)
            and type(src0) is _Gen9SnapTensor
            and (
                func in _GEN9_SNAP_COPY_TRANSPORT_FUNCS
                or func in _GEN9_SNAP_POTENTIAL_VIEW_FUNCS
                or func in _GEN9_SNAP_VIEW_PROP_GETTERS
            )
        ):
            ret = super().__torch_function__(func, types, args, kwargs)
            same_view = (
                isinstance(ret, torch.Tensor)
                and _gen9_is_real_storage_tensor(src0)
                and _gen9_is_real_storage_tensor(ret)
                and ret.untyped_storage()._cdata == src0.untyped_storage()._cdata
                and ret.dtype == torch.int32
                and _gen9_tensor_view_key(ret) == _gen9_tensor_view_key(src0)
            )
            is_copy_transport = (
                func in _GEN9_SNAP_COPY_TRANSPORT_FUNCS
                and isinstance(ret, torch.Tensor)
                and ret.dtype == torch.int32
                and tuple(ret.shape) == tuple(src0.shape)
                and (not ret.is_neg())
                and (not ret.is_conj())
            )
            if is_copy_transport or (func in _GEN9_SNAP_VIEW_TRANSPORT_FUNCS and same_view):
                w_ret = _Gen9SnapTensor._wrap(ret)
                m_next = dict(src_m)
                if not same_view:
                    m_next["trailer_materialized"] = False
                _gen9_set_snap_meta(w_ret, m_next, preserve_existing_vers=same_view)
                return w_ret
            if _gen9_is_real_storage_tensor(src0) and _gen9_ret_aliases_storage(ret, src0.untyped_storage()._cdata):
                src0_plain = src0.as_subclass(torch.Tensor)
                _gen9_write_trailer_words_int32(src0_plain, src_m)
                _gen9_invalidate_snap_meta_overlapping(src0_plain)
                src0.__class__ = torch.Tensor
                return _gen9_unwrap_snap_tree_plain(ret)

        # 6b. Internal `gb300_lab::gen9_*` ops (direct + AOTAutograd `with_effects` HOP, #1954-1): pass storage-sharing
        # plain aliases (`0` clones, `0` D2H syncs, `O(1)` `_GEN9_SNAP_META` hit in eager, `torch.compile`, & CUDAGraph)!
        gb_qn, gb_fn, gb_off = _gen9_get_gb300_op_qualname(func, args)
        if gb_qn:
            schema = getattr(gb_fn, "_schema", None)
            for i_s, s_arg in enumerate(getattr(schema, "arguments", ())):
                idx_a = gb_off + i_s
                if getattr(s_arg, "is_write", False) and idx_a < len(args) and isinstance(args[idx_a], torch.Tensor):
                    _gen9_invalidate_snap_meta_overlapping(args[idx_a])
                    if type(args[idx_a]) is _Gen9SnapTensor:
                        args[idx_a].__class__ = torch.Tensor
            ret_gb = func(*_gen9_unwrap_snap_tree_plain(args), **_gen9_unwrap_snap_tree_plain(kwargs))
            if gb_qn.startswith("gb300_lab::gen9_snap_bwd_ring_v1"):
                return ret_gb
            return _gen9_unwrap_snap_tree_plain(ret_gb)

        # 7. Default fallback: materialize `_Gen9SnapTensor` inputs for ALL export/read/1-snap-compare ops
        # (`stack`, `cat`, `index_select`, `repeat`, `tile`, `tolist`, `torch.equal(s, plain)`, `s + 0`, ...; #1915-2b,P2-2):
        ret_m = func(*_gen9_subst_materialized_snap_tree(args), **_gen9_subst_materialized_snap_tree(kwargs))
        return _gen9_unwrap_snap_tree_plain(ret_m)


def _gen9_get_gb300_op_qualname(func: Any, args: Any = ()) -> tuple[str, Any, int]:
    qn = getattr(func, "_qualname", None) or getattr(func, "_qualified_op_name", None)
    if isinstance(qn, str) and qn.startswith("gb300_lab::gen9_"):
        return qn, func, 0
    nm_fn = getattr(func, "name", None)
    if callable(nm_fn):
        try:
            nm = nm_fn()
            if isinstance(nm, str) and nm.startswith("gb300_lab::gen9_"):
                return nm, func, 0
        except Exception:
            pass
    if len(args) >= 2 and (getattr(func, "name", None) == "with_effects" or type(func).__name__ == "WithEffects"):
        sub_qn, sub_fn, _ = _gen9_get_gb300_op_qualname(args[1], ())
        if sub_qn:
            return sub_qn, sub_fn, 2
    return "", None, 0


def _is_native_gen9_tensor_type(t: Any) -> bool:
    tp = type(t)
    return (tp is torch.Tensor or tp is nn.Parameter or tp is _Gen9SnapTensor) and (not torch._is_functional_tensor(t))


def _use_eager_fastpath(t: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and t.is_cuda
        and (not torch.compiler.is_compiling())
        and _is_native_gen9_tensor_type(t)
        and _no_active_torch_modes()
    )


def _is_plain_eager_tensor(t: torch.Tensor) -> bool:
    return (
        (not torch.compiler.is_compiling())
        and t.device.type != "meta"
        and _is_native_gen9_tensor_type(t)
        and _no_active_torch_modes()
    )


@contextlib.contextmanager
def _gen9_no_autocast():
    """Disable both CUDA and CPU AMP autocast so BF16 `65536.0` weights and FP32 master-weight ops never narrow to FP16
    inside custom-op / reference matmuls (#1672-5c)."""
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
        yield


def _resolve_gen9_input_dtype(x: torch.Tensor, *, allow_autocast: bool = True) -> torch.dtype:
    if allow_autocast:
        if x.is_cuda:
            return _resolve_cuda_compute_dtype(x)
        if x.device.type == "cpu":
            return _resolve_cpu_compute_dtype(x)
    return x.dtype


def _gen9_promote_fp_dtype(dt0: torch.dtype, dt1: torch.dtype | None = None) -> torch.dtype:
    """Promote `(dt0, dt1)` to a floating-point `torch.dtype` with ZERO `TorchDispatchMode` entries."""
    if dt1 is None or dt0 == dt1:
        if dt0 in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            return dt0
        from torch.utils._mode_utils import no_dispatch

        with no_dispatch():
            return dt0 if dt0.is_floating_point else torch.promote_types(dt0, torch.float32)
    if dt0 == torch.float64 or dt1 == torch.float64:
        return torch.float64
    if dt0 == torch.float32 or dt1 == torch.float32:
        return torch.float32
    if (dt0 == torch.float16 and dt1 == torch.bfloat16) or (dt0 == torch.bfloat16 and dt1 == torch.float16):
        return torch.float32
    from torch.utils._mode_utils import no_dispatch

    with no_dispatch():
        prom = torch.promote_types(dt0, dt1)
        return prom if prom.is_floating_point else torch.promote_types(prom, torch.float32)


def _resolve_gen9_add_sum_dtype(x: torch.Tensor, residual: torch.Tensor | None) -> torch.dtype:
    """Resolve `x + residual` compute/output dtype (#1535-4, #1672-5b, #1704-2, #1733-4, #1736-2, #1825-3a):
    - `float64` on either operand is ALWAYS preserved.
    - On CPU (`not x.is_cuda`), `x + residual` ALWAYS promotes via `_gen9_promote_fp_dtype` without narrowing `FP32`
      under `torch.amp.autocast("cpu", ...)` (matching upstream `second_opt` & PyTorch `aten::add`, #1825-3a).
    - On CUDA, mixed floating-point `(bf16/fp16, fp32)` ALWAYS promotes to `torch.float32` (preserving FP32 trunk
      residual highways `1 + 2^-10`), while homogeneous CUDA `LowerPrecisionFp` operands follow active CUDA autocast
      (`_resolve_cuda_compute_dtype`, matching upstream `fp8_fused` / `nvfp4_mlp` / `nvfp4_qkv`, #1535-4)."""
    if x.dtype == torch.float64 or (residual is not None and residual.dtype == torch.float64):
        return torch.float64
    if not x.is_cuda:
        return _gen9_promote_fp_dtype(x.dtype, residual.dtype if residual is not None else None)
    if residual is not None and residual.dtype != x.dtype:
        prom = _gen9_promote_fp_dtype(x.dtype, residual.dtype)
        if prom in (torch.float32, torch.float64):
            return prom
    return _gen9_promote_fp_dtype(_resolve_cuda_compute_dtype(x))


def _has_module_hooks(mod: nn.Module) -> bool:
    mod_ns = nn.modules.module
    return bool(
        getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_forward_pre_hooks", None)
        or getattr(mod, "_backward_hooks", None)
        or getattr(mod, "_backward_pre_hooks", None)
        or getattr(mod, "_full_backward_hooks", None)
        or getattr(mod, "_full_backward_pre_hooks", None)
        or getattr(mod_ns, "_global_forward_hooks", None)
        or getattr(mod_ns, "_global_forward_pre_hooks", None)
        or getattr(mod_ns, "_global_backward_hooks", None)
        or getattr(mod_ns, "_global_backward_pre_hooks", None)
    )


_GEN9_WRAPPER_CLS_NAMES: frozenset[str] = frozenset(
    {
        "DistributedDataParallel",
        "DataParallel",
        "FullyShardedDataParallel",
    }
)


def _is_dynamo_optimized_module(mod: Any) -> bool:
    return (
        isinstance(mod, nn.Module)
        and type(mod).__name__ == "OptimizedModule"
        and type(mod).__module__.startswith("torch._dynamo")
        and isinstance(getattr(mod, "_orig_mod", None), nn.Module)
    )


def _unwrap_gen9_module(mod: nn.Module) -> nn.Module:
    """Unwrap `torch.compile` (`OptimizedModule._orig_mod`) and recognized distributed wrappers ONLY — never unwrap an
    ordinary `nn.Module` that happens to own a `self.module` or `self._orig_mod` child (#1672-6b, #1733-6)."""
    cur: Any = mod
    seen_ids: set[int] = set()
    while isinstance(cur, nn.Module) and id(cur) not in seen_ids:
        seen_ids.add(id(cur))
        if _is_dynamo_optimized_module(cur):
            nxt = getattr(cur, "_orig_mod", None)
            if isinstance(nxt, nn.Module) and nxt is not cur:
                cur = nxt
                continue
        if type(cur).__name__ in _GEN9_WRAPPER_CLS_NAMES:
            nxt_m = getattr(cur, "module", None)
            if isinstance(nxt_m, nn.Module) and nxt_m is not cur:
                cur = nxt_m
                continue
        break
    return cur


def _iter_gen9_modules_by_id(root: nn.Module) -> list[nn.Module]:
    """Traverse module tree keyed strictly by `id(mod)` so unhashable `nn.Module` subclasses (`__hash__ = None`) work (#1733-6)."""
    out: list[nn.Module] = []
    visited: set[int] = set()
    stack: list[nn.Module] = [root]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in visited:
            continue
        visited.add(cid)
        out.append(cur)
        children: list[nn.Module] = []
        if _is_dynamo_optimized_module(cur):
            om = getattr(cur, "_orig_mod", None)
            if isinstance(om, nn.Module):
                children.append(om)
        mods = getattr(cur, "_modules", None)
        if isinstance(mods, dict):
            for c in mods.values():
                if isinstance(c, nn.Module):
                    children.append(c)
        stack.extend(reversed(children))
    return out


# =============================================================================
# 1. Pure Triton 3.9 Kernels (`0` Register Spills, `SMEM <= 48 KiB << 99 KiB`)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _gen9_max_nan_combine(a, b):
        return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)

    @triton.jit
    def _gen9_max_nan(x, axis: tl.constexpr):
        return tl.reduce(x, axis, _gen9_max_nan_combine)

    @triton.jit
    def _e8m0_from_amax(amax, FP8_MAX: tl.constexpr):
        i32 = tl.cast(amax / FP8_MAX, tl.int32, bitcast=True)
        exp = (i32 >> 23) & 0xFF
        frac = (i32 & 0x7FFFFF) != 0
        return tl.minimum(exp + tl.where(frac, 1, 0), 254).to(tl.uint8)

    @triton.jit
    def _e8m0_to_f32(s_u8):
        return tl.cast(tl.maximum(s_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)

    @triton.jit
    def _gen9_mxfp8_quant_32x128_u32_kernel(
        x_ptr,              # [R, C] bf16/fp16/fp32 contiguous
        q_row_ptr,          # [R_pad, C] fp8 (unused if not NEED_ROW)
        s_row_u32_ptr,      # flat u32 view of [num_r_tiles*128, num_c_tiles*4] u8
        q_col_t_ptr,        # [C, R_pad] fp8 (unused if not NEED_COL)
        s_col_u8_ptr,       # flat u8 view of [num_c_tiles*128, num_r_tiles*4] u8
        R,
        R_pad,
        C,
        num_r_tiles,
        num_c_tiles,
        FP8_MAX: tl.constexpr,
        OUT_E5M2: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        ROUND_FP32: tl.constexpr = True,
    ):
        """High-occupancy single-load `32×128` Dual-Axis MXFP8 quantizer w/ `uint32` `SWIZZLE_32_4_4` row scales."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        tc = tl.program_id(1).to(tl.int64)
        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nr64 = tl.full((), num_r_tiles, tl.int64)
        nc64 = tl.full((), num_c_tiles, tl.int64)

        tr = pid_r32 // 4
        r_sub = pid_r32 % 4
        r_local = tl.arange(0, 32).to(tl.int64)
        c_local = tl.arange(0, 128).to(tl.int64)
        col_swiz_base = (c_local % 32) * 16 + (c_local // 32) * 4

        if pid_r32 * 32 >= R_pad64:
            if NEED_ROW:
                tl.store(
                    s_row_u32_ptr + (tr * nc64 + tc) * 128 + r_local * 4 + r_sub,
                    tl.zeros((32,), dtype=tl.uint32),
                )
            if NEED_COL:
                tl.store(
                    s_col_u8_ptr + (tc * nr64 + tr) * 512 + col_swiz_base + r_sub,
                    tl.zeros((128,), dtype=tl.uint8),
                )
            return

        r_offs = pid_r32 * 32 + r_local
        c_offs = tc * 128 + c_local
        r_in_m = r_offs < R64
        r_out_m = r_offs < R_pad64
        c_m = c_offs < C64
        m_in = r_in_m[:, None] & c_m[None, :]
        m_out = r_out_m[:, None] & c_m[None, :]

        x_raw = tl.load(x_ptr + r_offs[:, None] * C64 + c_offs[None, :], mask=m_in, other=0.0)
        # mirror upstream bb0530a [ASTRA-P1-9]: FP32 inputs are rounded to BF16 in-register (ZeRO-1 owner == peer
        # parity) before the E8M0/E4M3 quantization -> keeps gen9 bit-exact vs `_mxfp8_quant_swizzled_kernel`
        x_f32 = (x_raw.to(tl.bfloat16) if (ROUND_FP32 and x_raw.dtype == tl.float32) else x_raw).to(tl.float32)

        if NEED_ROW:
            x_r3d = tl.reshape(x_f32, (32, 4, 32))
            s_r_u8 = _e8m0_from_amax(_gen9_max_nan(tl.abs(x_r3d), 2), FP8_MAX)  # [32, 4]
            s_r_f = _e8m0_to_f32(s_r_u8)
            q_r_f = tl.clamp(x_r3d / s_r_f[:, :, None], -FP8_MAX, FP8_MAX, propagate_nan=tl.PropagateNan.ALL)
            q_r = tl.reshape(q_r_f.to(tl.float8e5 if OUT_E5M2 else tl.float8e4nv), (32, 128))
            tl.store(q_row_ptr + r_offs[:, None] * C64 + c_offs[None, :], q_r, mask=m_out)
            ev, od = tl.split(tl.reshape(s_r_u8.to(tl.uint32), (32, 2, 2)))
            b0, b2 = tl.split(ev)
            b1, b3 = tl.split(od)
            packed_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
            tl.store(s_row_u32_ptr + (tr * nc64 + tc) * 128 + r_local * 4 + r_sub, packed_u32)

        if NEED_COL:
            xt_f32 = tl.trans(x_f32)  # [128, 32]
            s_c_u8 = _e8m0_from_amax(_gen9_max_nan(tl.abs(xt_f32), 1), FP8_MAX)  # [128]
            s_c_f = _e8m0_to_f32(s_c_u8)
            q_c_f = tl.clamp(xt_f32 / s_c_f[:, None], -FP8_MAX, FP8_MAX, propagate_nan=tl.PropagateNan.ALL)
            q_c = q_c_f.to(tl.float8e5 if OUT_E5M2 else tl.float8e4nv)
            m_col_out = c_m[:, None] & r_out_m[None, :]
            tl.store(q_col_t_ptr + c_offs[:, None] * R_pad64 + r_offs[None, :], q_c, mask=m_col_out)
            tl.store(s_col_u8_ptr + (tc * nr64 + tr) * 512 + col_swiz_base + r_sub, s_c_u8)

    @triton.jit
    def _gen9_mxfp8_quant_packed2_32x128_u32_kernel(
        x0_ptr,             # [R, C] bf16/fp16/fp32 contiguous
        x1_ptr,             # [R, C] bf16/fp16/fp32 contiguous
        q_row_ptr,          # PACK_AXIS=0: [2*R_pad, C]; PACK_AXIS=1: [R_pad, 2*C]
        s_row_u32_ptr,      # flat u32 SWIZZLE_32_4_4
        q_col_t_ptr,        # PACK_AXIS=0: [C, 2*R_pad]; PACK_AXIS=1: [2*C, R_pad]
        s_col_u8_ptr,       # flat u8 SWIZZLE_32_4_4
        R,
        R_pad,
        C,
        num_r_tiles,        # per input tensor
        num_c_tiles,        # per input tensor
        FP8_MAX: tl.constexpr,
        OUT_E5M2: tl.constexpr,
        PACK_AXIS: tl.constexpr,   # 0: vertical cat [x0; x1] (R % 128 == 0); 1: horizontal cat [x0, x1] (C % 128 == 0)
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
    ):
        """High-occupancy 1-launch packed-2 `32×128` Dual-Axis MXFP8 quantizer (ZERO `torch.cat`, `u32` row scales!)."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        tc = tl.program_id(1).to(tl.int64)
        pid_z = tl.program_id(2).to(tl.int64)  # 0 -> x0, 1 -> x1

        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nr64 = tl.full((), num_r_tiles, tl.int64)
        nc64 = tl.full((), num_c_tiles, tl.int64)

        tr = pid_r32 // 4
        r_sub = pid_r32 % 4
        r_local = tl.arange(0, 32).to(tl.int64)
        c_local = tl.arange(0, 128).to(tl.int64)
        col_swiz_base = (c_local % 32) * 16 + (c_local // 32) * 4

        if pid_r32 * 32 >= R_pad64:
            if PACK_AXIS == 0:
                dst_tr = pid_z * nr64 + tr
                dst_nr = 2 * nr64
                if NEED_ROW:
                    tl.store(
                        s_row_u32_ptr + (dst_tr * nc64 + tc) * 128 + r_local * 4 + r_sub,
                        tl.zeros((32,), dtype=tl.uint32),
                    )
                if NEED_COL:
                    tl.store(
                        s_col_u8_ptr + (tc * dst_nr + dst_tr) * 512 + col_swiz_base + r_sub,
                        tl.zeros((128,), dtype=tl.uint8),
                    )
            else:
                dst_tc = pid_z * nc64 + tc
                dst_nc = 2 * nc64
                if NEED_ROW:
                    tl.store(
                        s_row_u32_ptr + (tr * dst_nc + dst_tc) * 128 + r_local * 4 + r_sub,
                        tl.zeros((32,), dtype=tl.uint32),
                    )
                if NEED_COL:
                    tl.store(
                        s_col_u8_ptr + (dst_tc * nr64 + tr) * 512 + col_swiz_base + r_sub,
                        tl.zeros((128,), dtype=tl.uint8),
                    )
            return

        r_offs = pid_r32 * 32 + r_local
        c_offs = tc * 128 + c_local
        r_in_m = r_offs < R64
        r_out_m = r_offs < R_pad64
        c_m = c_offs < C64
        m_in = r_in_m[:, None] & c_m[None, :]
        m_out = r_out_m[:, None] & c_m[None, :]

        src_ptr = x0_ptr if pid_z == 0 else x1_ptr
        x_raw = tl.load(src_ptr + r_offs[:, None] * C64 + c_offs[None, :], mask=m_in, other=0.0)
        # mirror upstream `_impl_s14_mxfp8_quant_packed2`: weight mode (`PACK_AXIS == 0`) rounds FP32 -> BF16
        # (ZeRO-1 owner == peer parity); grad mode (`PACK_AXIS == 1`) keeps FP32 unrounded (#1535).
        x_f32 = (x_raw.to(tl.bfloat16) if (PACK_AXIS == 0 and x_raw.dtype == tl.float32) else x_raw).to(tl.float32)

        if PACK_AXIS == 0:
            dst_tr = pid_z * nr64 + tr
            dst_nr = 2 * nr64
            dst_r_offs = pid_z * R_pad64 + r_offs
            if NEED_ROW:
                x_r3d = tl.reshape(x_f32, (32, 4, 32))
                s_r_u8 = _e8m0_from_amax(_gen9_max_nan(tl.abs(x_r3d), 2), FP8_MAX)
                s_r_f = _e8m0_to_f32(s_r_u8)
                q_r_f = tl.clamp(x_r3d / s_r_f[:, :, None], -FP8_MAX, FP8_MAX, propagate_nan=tl.PropagateNan.ALL)
                q_r = tl.reshape(q_r_f.to(tl.float8e5 if OUT_E5M2 else tl.float8e4nv), (32, 128))
                tl.store(q_row_ptr + dst_r_offs[:, None] * C64 + c_offs[None, :], q_r, mask=m_out)
                ev, od = tl.split(tl.reshape(s_r_u8.to(tl.uint32), (32, 2, 2)))
                b0, b2 = tl.split(ev)
                b1, b3 = tl.split(od)
                packed_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                tl.store(s_row_u32_ptr + (dst_tr * nc64 + tc) * 128 + r_local * 4 + r_sub, packed_u32)
            if NEED_COL:
                xt_f32 = tl.trans(x_f32)
                s_c_u8 = _e8m0_from_amax(_gen9_max_nan(tl.abs(xt_f32), 1), FP8_MAX)
                s_c_f = _e8m0_to_f32(s_c_u8)
                q_c_f = tl.clamp(xt_f32 / s_c_f[:, None], -FP8_MAX, FP8_MAX, propagate_nan=tl.PropagateNan.ALL)
                q_c = q_c_f.to(tl.float8e5 if OUT_E5M2 else tl.float8e4nv)
                m_col_out = c_m[:, None] & r_out_m[None, :]
                tl.store(q_col_t_ptr + c_offs[:, None] * (2 * R_pad64) + dst_r_offs[None, :], q_c, mask=m_col_out)
                tl.store(s_col_u8_ptr + (tc * dst_nr + dst_tr) * 512 + col_swiz_base + r_sub, s_c_u8)
        else:
            dst_tc = pid_z * nc64 + tc
            dst_nc = 2 * nc64
            dst_c_offs = pid_z * C64 + c_offs
            if NEED_ROW:
                x_r3d = tl.reshape(x_f32, (32, 4, 32))
                s_r_u8 = _e8m0_from_amax(_gen9_max_nan(tl.abs(x_r3d), 2), FP8_MAX)
                s_r_f = _e8m0_to_f32(s_r_u8)
                q_r_f = tl.clamp(x_r3d / s_r_f[:, :, None], -FP8_MAX, FP8_MAX, propagate_nan=tl.PropagateNan.ALL)
                q_r = tl.reshape(q_r_f.to(tl.float8e5 if OUT_E5M2 else tl.float8e4nv), (32, 128))
                tl.store(q_row_ptr + r_offs[:, None] * (2 * C64) + dst_c_offs[None, :], q_r, mask=m_out)
                ev, od = tl.split(tl.reshape(s_r_u8.to(tl.uint32), (32, 2, 2)))
                b0, b2 = tl.split(ev)
                b1, b3 = tl.split(od)
                packed_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                tl.store(s_row_u32_ptr + (tr * dst_nc + dst_tc) * 128 + r_local * 4 + r_sub, packed_u32)
            if NEED_COL:
                xt_f32 = tl.trans(x_f32)
                s_c_u8 = _e8m0_from_amax(_gen9_max_nan(tl.abs(xt_f32), 1), FP8_MAX)
                s_c_f = _e8m0_to_f32(s_c_u8)
                q_c_f = tl.clamp(xt_f32 / s_c_f[:, None], -FP8_MAX, FP8_MAX, propagate_nan=tl.PropagateNan.ALL)
                q_c = q_c_f.to(tl.float8e5 if OUT_E5M2 else tl.float8e4nv)
                m_col_out = c_m[:, None] & r_out_m[None, :]
                tl.store(q_col_t_ptr + dst_c_offs[:, None] * R_pad64 + r_offs[None, :], q_c, mask=m_col_out)
                tl.store(s_col_u8_ptr + (dst_tc * nr64 + tr) * 512 + col_swiz_base + r_sub, s_c_u8)

    @triton.jit
    def _gen9_mxfp8_quant_bhld_to_blc_32x128_u32_kernel(
        x_ptr,              # [B, H, L, D] arbitrary strides (sb, sh, sl, 1)
        q_row_ptr,          # [R_pad, H * D] float8_e4m3fn
        s_row_u32_ptr,      # flat u32 view of [num_r_tiles*128, num_c_tiles*4] u8
        q_col_t_ptr,        # [H * D, R_pad] float8_e4m3fn (unused if not DUAL_AXIS)
        s_col_u8_ptr,       # flat u8 view of [num_c_tiles*128, num_r_tiles*4] u8
        sb,
        sh,
        sl,
        L,
        R,
        R_pad,
        C,
        num_r_tiles,
        num_c_tiles,
        D: tl.constexpr,
        FP8_MAX: tl.constexpr,
        DUAL_AXIS: tl.constexpr,
    ):
        """High-occupancy single-load `32×128` BHLD->BLC MXFP8 quantizer w/ `uint32` `SWIZZLE_32_4_4` row scales."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        tc = tl.program_id(1).to(tl.int64)
        sb64 = tl.full((), sb, tl.int64)
        sh64 = tl.full((), sh, tl.int64)
        sl64 = tl.full((), sl, tl.int64)
        L64 = tl.full((), L, tl.int64)
        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nr64 = tl.full((), num_r_tiles, tl.int64)
        nc64 = tl.full((), num_c_tiles, tl.int64)

        tr = pid_r32 // 4
        r_sub = pid_r32 % 4
        r_local = tl.arange(0, 32).to(tl.int64)
        c_local = tl.arange(0, 128).to(tl.int64)
        col_swiz_base = (c_local % 32) * 16 + (c_local // 32) * 4

        if pid_r32 * 32 >= R_pad64:
            tl.store(
                s_row_u32_ptr + (tr * nc64 + tc) * 128 + r_local * 4 + r_sub,
                tl.zeros((32,), dtype=tl.uint32),
            )
            if DUAL_AXIS:
                tl.store(
                    s_col_u8_ptr + (tc * nr64 + tr) * 512 + col_swiz_base + r_sub,
                    tl.zeros((128,), dtype=tl.uint8),
                )
            return

        r_offs = pid_r32 * 32 + r_local
        c_offs = tc * 128 + c_local
        r_in_m = r_offs < R64
        r_out_m = r_offs < R_pad64
        c_m = c_offs < C64

        b_r = r_offs // L64
        l_r = r_offs % L64
        r_src = b_r * sb64 + l_r * sl64
        h_c = c_offs // D
        d_c = c_offs % D
        c_src = h_c * sh64 + d_c

        m_in = r_in_m[:, None] & c_m[None, :]
        m_out = r_out_m[:, None] & c_m[None, :]
        x_f32 = tl.load(x_ptr + r_src[:, None] + c_src[None, :], mask=m_in, other=0.0).to(tl.float32)

        x_r3d = tl.reshape(x_f32, (32, 4, 32))
        s_r_u8 = _e8m0_from_amax(_gen9_max_nan(tl.abs(x_r3d), 2), FP8_MAX)
        s_r_f = _e8m0_to_f32(s_r_u8)
        q_r = tl.reshape(
            tl.clamp(x_r3d / s_r_f[:, :, None], -FP8_MAX, FP8_MAX, propagate_nan=tl.PropagateNan.ALL).to(tl.float8e4nv),
            (32, 128),
        )
        tl.store(q_row_ptr + r_offs[:, None] * C64 + c_offs[None, :], q_r, mask=m_out)
        ev, od = tl.split(tl.reshape(s_r_u8.to(tl.uint32), (32, 2, 2)))
        b0, b2 = tl.split(ev)
        b1, b3 = tl.split(od)
        packed_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        tl.store(s_row_u32_ptr + (tr * nc64 + tc) * 128 + r_local * 4 + r_sub, packed_u32)

        if DUAL_AXIS:
            xt_f32 = tl.trans(x_f32)  # [128, 32]
            s_c_u8 = _e8m0_from_amax(_gen9_max_nan(tl.abs(xt_f32), 1), FP8_MAX)
            s_c_f = _e8m0_to_f32(s_c_u8)
            q_c = tl.clamp(xt_f32 / s_c_f[:, None], -FP8_MAX, FP8_MAX, propagate_nan=tl.PropagateNan.ALL).to(tl.float8e4nv)
            m_col_out = c_m[:, None] & r_out_m[None, :]
            tl.store(q_col_t_ptr + c_offs[:, None] * R_pad64 + r_offs[None, :], q_c, mask=m_col_out)
            tl.store(s_col_u8_ptr + (tc * nr64 + tr) * 512 + col_swiz_base + r_sub, s_c_u8)

    @triton.jit
    def _gen9_add_rmsnorm_asym_pool_stats_kernel(
        x_ptr,                  # [B*L, D] bf16/fp16/fp32 contiguous
        res_ptr,                # [B*L, D] (unused if not HAS_RESIDUAL)
        w_ptr,                  # [D] RMSNorm weight
        x_sum_out_ptr,          # [B*L, D] (unused if not STORE_X_SUM)
        rstd_out_ptr,           # [B*L] fp32
        h_kv_out_ptr,           # [B*L_kv, D] bf16/fp16/fp32 pooled normalized KV input!
        s_global_row_ptr,       # [1] fp32 (unused if not COMPUTE_NVFP4_SGLOB)
        s_global_col_ptr,       # [1] fp32 (unused if not COMPUTE_NVFP4_SGLOB)
        L,
        L_kv,
        n_prefix,
        H,
        W,
        H_k,
        W_k,
        eps: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        STRIDE: tl.constexpr,
        SQRT_D_OVER_MAX: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        STORE_X_SUM: tl.constexpr,
        COMPUTE_NVFP4_SGLOB: tl.constexpr,
        USE_RHT: tl.constexpr,
    ):
        """TRUE Single-Read `(Add+)RMSNorm + AsymKV s×s Pool`!

        Grid: `(B * L_kv,)` — partitions all `B * L` tokens into disjoint KV cells (`1` token for prefix/`t=0`,
        `<= s×s` spatial tokens for `t >= 1`), reading `x` (+ `res`) ONCE, writing `x_sum`, `rstd`, optional
        zero-pass NVFP4 `s_global_{row,col}`, AND exact normalized pooled `h_kv [B*L_kv, D]` (`46 MB` vs `134 MB`)
        while multiplying by `nw` ONCE per KV token!
        """
        pid = tl.program_id(0).to(tl.int64)
        L64 = tl.full((), L, tl.int64)
        L_kv64 = tl.full((), L_kv, tl.int64)
        D64 = tl.full((), D, tl.int64)
        R_pre64 = tl.full((), n_prefix, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        HW64 = H64 * W64
        Hk64 = tl.full((), H_k, tl.int64)
        Wk64 = tl.full((), W_k, tl.int64)
        HWk64 = Hk64 * Wk64
        cut64 = R_pre64 + HW64

        b = pid // L_kv64
        l_kv = pid % L_kv64

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_m = d_offs < D64
        wv = tl.load(w_ptr + d_offs, mask=d_m, other=0.0).to(tl.float32)

        if COMPUTE_NVFP4_SGLOB and pid == 0:
            w_amax = _gen9_max_nan(tl.abs(wv), 0)
            s_glob_row = tl.maximum(w_amax * SQRT_D_OVER_MAX, 1e-12, propagate_nan=tl.PropagateNan.ALL)
            s_glob_col = tl.maximum(
                w_amax * ((4.0 * SQRT_D_OVER_MAX) if USE_RHT else SQRT_D_OVER_MAX),
                1e-12,
                propagate_nan=tl.PropagateNan.ALL,
            )
            tl.store(s_global_row_ptr, s_glob_row)
            tl.store(s_global_col_ptr, s_glob_col)

        if l_kv < cut64:
            src_row = b * L64 + l_kv
            off = src_row * D64 + d_offs
            xv = tl.load(x_ptr + off, mask=d_m, other=0.0).to(tl.float32)
            if HAS_RESIDUAL:
                xv = xv + tl.load(res_ptr + off, mask=d_m, other=0.0).to(tl.float32)
                if STORE_X_SUM:
                    s_out = xv.to(x_sum_out_ptr.dtype.element_ty)
                    tl.store(x_sum_out_ptr + off, s_out, mask=d_m)
                    xv = s_out.to(tl.float32)
                else:
                    xv = xv.to(x_ptr.dtype.element_ty).to(tl.float32)
            elif STORE_X_SUM:
                s_out = xv.to(x_sum_out_ptr.dtype.element_ty)
                tl.store(x_sum_out_ptr + off, s_out, mask=d_m)
                xv = s_out.to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(xv * xv, axis=0) * (1.0 / D) + eps)
            tl.store(rstd_out_ptr + src_row, rstd)
            h_val = (xv * rstd) * wv
            tl.store(h_kv_out_ptr + pid * D64 + d_offs, h_val.to(h_kv_out_ptr.dtype.element_ty), mask=d_m)
        else:
            rem = l_kv - cut64
            t_idx = rem // HWk64 + 1
            sp = rem % HWk64
            hk = sp // Wk64
            wk = sp % Wk64
            hy0 = hk * STRIDE
            wx0 = wk * STRIDE
            frame_base = b * L64 + R_pre64 + t_idx * HW64

            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            cnt = tl.full((), 0.0, dtype=tl.float32)
            for dy in tl.static_range(0, STRIDE):
                hy = hy0 + dy
                if hy < H64:
                    row_base = frame_base + hy * W64
                    for dx in tl.static_range(0, STRIDE):
                        wx = wx0 + dx
                        if wx < W64:
                            src_row = row_base + wx
                            off = src_row * D64 + d_offs
                            xv = tl.load(x_ptr + off, mask=d_m, other=0.0).to(tl.float32)
                            if HAS_RESIDUAL:
                                xv = xv + tl.load(res_ptr + off, mask=d_m, other=0.0).to(tl.float32)
                                if STORE_X_SUM:
                                    s_out = xv.to(x_sum_out_ptr.dtype.element_ty)
                                    tl.store(x_sum_out_ptr + off, s_out, mask=d_m)
                                    xv = s_out.to(tl.float32)
                                else:
                                    xv = xv.to(x_ptr.dtype.element_ty).to(tl.float32)
                            elif STORE_X_SUM:
                                s_out = xv.to(x_sum_out_ptr.dtype.element_ty)
                                tl.store(x_sum_out_ptr + off, s_out, mask=d_m)
                                xv = s_out.to(tl.float32)
                            rstd = tl.math.rsqrt(tl.sum(xv * xv, axis=0) * (1.0 / D) + eps)
                            tl.store(rstd_out_ptr + src_row, rstd)
                            acc += xv * rstd
                            cnt += 1.0
            inv_cnt = tl.where(cnt > 0.0, 1.0 / cnt, 0.0)
            h_pool = acc * (wv * inv_cnt)
            tl.store(h_kv_out_ptr + pid * D64 + d_offs, h_pool.to(h_kv_out_ptr.dtype.element_ty), mask=d_m)

    @triton.jit
    def _gen9_split2_bf16_kernel(
        src_ptr,        # [M, 2*N] contiguous
        a_ptr,          # [M, N] contiguous
        b_ptr,          # [M, N] contiguous
        M,
        N,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-launch coalesced de-interleave `[M, 2*N] -> (a[M, N], b[M, N])`."""
        pr = tl.program_id(0).to(tl.int64)
        pc = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        N64 = tl.full((), N, tl.int64)
        r_offs = pr * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        c_offs = pc * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        m = (r_offs < M64)[:, None] & (c_offs < N64)[None, :]
        src_row = r_offs[:, None] * (2 * N64) + c_offs[None, :]
        dst_off = r_offs[:, None] * N64 + c_offs[None, :]
        va = tl.load(src_ptr + src_row, mask=m)
        vb = tl.load(src_ptr + src_row + N64, mask=m)
        tl.store(a_ptr + dst_off, va, mask=m)
        tl.store(b_ptr + dst_off, vb, mask=m)

    @triton.jit
    def _gen9_split3_bf16_kernel(
        src_ptr,        # [M, 3*N] contiguous
        a_ptr,          # [M, N] contiguous
        b_ptr,          # [M, N] contiguous
        c_ptr,          # [M, N] contiguous
        M,
        N,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-launch coalesced de-interleave `[M, 3*N] -> (a, b, c)`."""
        pr = tl.program_id(0).to(tl.int64)
        pc = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        N64 = tl.full((), N, tl.int64)
        r_offs = pr * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        c_offs = pc * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        m = (r_offs < M64)[:, None] & (c_offs < N64)[None, :]
        src_row = r_offs[:, None] * (3 * N64) + c_offs[None, :]
        dst_off = r_offs[:, None] * N64 + c_offs[None, :]
        va = tl.load(src_ptr + src_row, mask=m)
        vb = tl.load(src_ptr + src_row + N64, mask=m)
        vc = tl.load(src_ptr + src_row + 2 * N64, mask=m)
        tl.store(a_ptr + dst_off, va, mask=m)
        tl.store(b_ptr + dst_off, vb, mask=m)
        tl.store(c_ptr + dst_off, vc, mask=m)


# =============================================================================
# 2. Pure-PyTorch Exact Reference Helpers (CPU + Edge Shapes)
# =============================================================================

def _e8m0_from_amax_torch(amax: torch.Tensor, fp8_max: float) -> torch.Tensor:
    i32 = (amax / fp8_max).to(torch.float32).view(torch.int32)
    exp = (i32 >> 23) & 0xFF
    frac = (i32 & 0x7FFFFF) != 0
    return torch.clamp(exp + frac.to(torch.int32), max=254).to(torch.uint8)


def _swizzle_32_4_4_torch(scales_u8: torch.Tensor) -> torch.Tensor:
    """Reference `SWIZZLE_32_4_4` for `[R_pad, C_blks]` uint8 E8M0 scales."""
    R_pad, C_blks = scales_u8.shape
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C_blks, 4)
    r_full = num_r_tiles * 128
    c_full = num_c_tiles * 4
    if r_full != R_pad or c_full != C_blks:
        s = F.pad(scales_u8, (0, c_full - C_blks, 0, r_full - R_pad))
    else:
        s = scales_u8
    # [num_r_tiles, 4(r_sub), 32(r_local), num_c_tiles, 4(k_sub)] -> [num_r_tiles, num_c_tiles, 32, 4, 4]
    sw = s.view(num_r_tiles, 4, 32, num_c_tiles, 4).permute(0, 3, 2, 1, 4).contiguous()
    return sw.view(r_full, c_full).view(torch.float8_e8m0fnu)


def _gen9_round_fp32_to_bf16(x: torch.Tensor) -> torch.Tensor:
    """FP32 inputs are rounded to BF16 before MXFP8 quantization (upstream ``_mxfp8_quant_swizzled_v2``)."""
    return x.to(torch.bfloat16).float() if x.dtype == torch.float32 else x.float()


def _quantize_mxfp8_axis_pytorch(
    x_2d: torch.Tensor,
    *,
    out_is_e5m2: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    R_pad, C = x_2d.shape
    fp8_max = FP8_E5M2_MAX if out_is_e5m2 else FP8_E4M3_MAX
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    xf = x_2d.float().view(R_pad, C // 32, 32)
    s_u8 = _e8m0_from_amax_torch(xf.abs().max(dim=-1).values, fp8_max)
    s_f32 = (torch.clamp(s_u8.to(torch.int32), min=1) << 23).view(torch.float32)
    q = torch.clamp(xf / s_f32.unsqueeze(-1), -fp8_max, fp8_max).to(out_dt).view(R_pad, C)
    return q, _swizzle_32_4_4_torch(s_u8)


# =============================================================================
# 3. Kernel Launch Implementations + `gb300_lab::gen9_*` Custom Ops + AutocastCUDA
# =============================================================================

def _impl_gen9_mxfp8_quant_u32(
    x: torch.Tensor,
    out_is_e5m2: bool,
    need_row: bool,
    need_col: bool,
    round_fp32: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``round_fp32``: True mirrors upstream ``_mxfp8_quant_swizzled_kernel`` (bb0530a FP32->BF16 in-register, the
    weight / FP8Linear quantizer); False mirrors raw activation quantizers (``fp8_fused`` pooled K/V, #1270-3)."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    raw_dt = x.dtype if bool(round_fp32) else _resolve_gen9_input_dtype(x, allow_autocast=True)
    target_dtype = raw_dt if raw_dt.is_floating_point else torch.promote_types(raw_dt, torch.float32)
    xc = _gen9_align16_cuda(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
    R, C = xc.shape
    if C % 32 != 0:
        raise ValueError(f"MXFP8 requires C % 32 == 0, got C={C}")
    R_pad = _pad_up(R, 32)
    dev = xc.device
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    fp8_max = FP8_E5M2_MAX if out_is_e5m2 else FP8_E4M3_MAX
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)

    if R == 0 or C == 0 or (not need_row and not need_col):
        nonempty = R > 0 and C > 0
        return (
            torch.empty((R_pad if nonempty else 0, C), device=dev, dtype=out_dt) if need_row else torch.empty((0,), device=dev, dtype=out_dt),
            torch.empty((num_r_tiles * 128 if nonempty else 0, num_c_tiles * 4), device=dev, dtype=torch.float8_e8m0fnu) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((C, R_pad if nonempty else 0), device=dev, dtype=out_dt) if need_col else torch.empty((0,), device=dev, dtype=out_dt),
            torch.empty((num_c_tiles * 128, num_r_tiles * 4 if nonempty else 0), device=dev, dtype=torch.float8_e8m0fnu) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )

    if _HAS_TRITON and xc.is_cuda and xc.dtype in _TRITON_FP_DTYPES:
        if need_row:
            q_row = torch.empty((R_pad, C), device=dev, dtype=out_dt)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=dev, dtype=torch.uint8)
        else:
            q_row = _gen9_empty_sentinel(dev, out_dt)
            s_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        if need_col:
            q_col_t = torch.empty((C, R_pad), device=dev, dtype=out_dt)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = _gen9_empty_sentinel(dev, out_dt)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)

        sr_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        sc_u8 = s_col_u8.view(-1) if need_col else s_row_u8.view(-1)
        r_args = (
            xc,
            q_row if need_row else q_col_t,
            sr_u32,
            q_col_t if need_col else q_row,
            sc_u8,
            R,
            R_pad,
            C,
            num_r_tiles,
            num_c_tiles,
        )
        kw = {
            "FP8_MAX": fp8_max,
            "OUT_E5M2": bool(out_is_e5m2),
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "ROUND_FP32": bool(round_fp32),
            "num_warps": 4,
        }
        ck_key = (
            "mxfp8_u32_32",
            dev.index,
            xc.dtype,
            bool(round_fp32),
            bool(out_is_e5m2),
            bool(need_row),
            bool(need_col),
            _gen9_int_spec_tag(R),
            _gen9_int_spec_tag(R_pad),
            _gen9_int_spec_tag(C),
            _gen9_int_spec_tag(num_r_tiles),
            _gen9_int_spec_tag(num_c_tiles),
        )
        _gen9_fast_triton_launch(
            _gen9_mxfp8_quant_32x128_u32_kernel, ck_key, (num_r_tiles * 4, num_c_tiles), r_args, kw, dev
        )
        return (
            q_row if need_row else torch.empty((0,), device=dev, dtype=out_dt),
            s_row_u8.view(torch.float8_e8m0fnu) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            q_col_t if need_col else torch.empty((0,), device=dev, dtype=out_dt),
            s_col_u8.view(torch.float8_e8m0fnu) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )

    # Pure PyTorch reference fallback (FP32 -> BF16 rounding mirrors upstream bb0530a [ASTRA-P1-9], like the kernel)
    with _gen9_no_autocast():
        xr = _gen9_round_fp32_to_bf16(xc) if round_fp32 else xc.float()
        x_pad = F.pad(xr, (0, 0, 0, R_pad - R)) if R_pad != R else xr
        if need_row:
            q_row, s_row = _quantize_mxfp8_axis_pytorch(x_pad, out_is_e5m2=out_is_e5m2)
        else:
            q_row = torch.empty((0,), device=dev, dtype=out_dt)
            s_row = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
        if need_col:
            q_col_t, s_col = _quantize_mxfp8_axis_pytorch(x_pad.t().contiguous(), out_is_e5m2=out_is_e5m2)
        else:
            q_col_t = torch.empty((0,), device=dev, dtype=out_dt)
            s_col = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


def _impl_gen9_mxfp8_quant_packed2_u32(
    x0: torch.Tensor,
    x1: torch.Tensor,
    pack_axis: int,
    out_is_e5m2: bool,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x0.ndim != 2 or x1.shape != x0.shape or x1.device != x0.device:
        raise ValueError(f"Expected equal 2D tensors on same device, got {tuple(x0.shape)}@{x0.device} and {tuple(x1.shape)}@{x1.device}")
    pa = int(pack_axis)
    if pa not in (0, 1):
        raise ValueError(f"pack_axis must be 0 or 1, got {pa}")
    # promote mixed input dtypes (an FP16 x0 must not truncate an FP32 x1 before the FP32->BF16 rounding, #1270 P2;
    # INT32/BOOL + FP32 under autocast promotes cleanly to floating-point without INT32 truncation, #1733-4);
    # for `pa == 0` (weights), keep FP32 uncast to FP16 so the kernel rounds FP32 -> BF16 (Walnut Guardrail #1)
    dt0 = _resolve_gen9_input_dtype(x0, allow_autocast=(pa != 0))
    dt1 = _resolve_gen9_input_dtype(x1, allow_autocast=(pa != 0))
    prom_dt = torch.promote_types(dt0, dt1)
    target_dtype = prom_dt if prom_dt.is_floating_point else torch.promote_types(prom_dt, torch.float32)
    c0 = _gen9_align16_cuda(x0.to(dtype=target_dtype) if x0.dtype != target_dtype else x0)
    c1 = _gen9_align16_cuda(x1.to(dtype=target_dtype) if x1.dtype != target_dtype else x1)
    R, C = c0.shape
    if pa == 0 and (R % 128 != 0 or C % 32 != 0):
        raise ValueError(f"pack_axis=0 requires R % 128 == 0 and C % 32 == 0, got {(R, C)}")
    if pa == 1 and (C % 128 != 0):
        raise ValueError(f"pack_axis=1 requires C % 128 == 0, got {(R, C)}")
    R_pad = _pad_up(R, 32)
    dev = c0.device
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    fp8_max = FP8_E5M2_MAX if out_is_e5m2 else FP8_E4M3_MAX
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    out_R = 2 * R_pad if pa == 0 else R_pad
    out_C = C if pa == 0 else 2 * C
    out_nr = 2 * num_r_tiles if pa == 0 else num_r_tiles
    out_nc = num_c_tiles if pa == 0 else 2 * num_c_tiles

    if R == 0 or C == 0 or (not need_row and not need_col):
        nonempty = R > 0 and C > 0
        return (
            torch.empty((out_R if nonempty else 0, out_C), device=dev, dtype=out_dt) if need_row else torch.empty((0,), device=dev, dtype=out_dt),
            torch.empty((out_nr * 128 if nonempty else 0, out_nc * 4), device=dev, dtype=torch.float8_e8m0fnu) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((out_C, out_R if nonempty else 0), device=dev, dtype=out_dt) if need_col else torch.empty((0,), device=dev, dtype=out_dt),
            torch.empty((out_nc * 128, out_nr * 4 if nonempty else 0), device=dev, dtype=torch.float8_e8m0fnu) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )

    if _HAS_TRITON and c0.is_cuda and c0.dtype in _TRITON_FP_DTYPES:
        if need_row:
            q_row = torch.empty((out_R, out_C), device=dev, dtype=out_dt)
            s_row_u8 = torch.empty((out_nr * 128, out_nc * 4), device=dev, dtype=torch.uint8)
        else:
            q_row = _gen9_empty_sentinel(dev, out_dt)
            s_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        if need_col:
            q_col_t = torch.empty((out_C, out_R), device=dev, dtype=out_dt)
            s_col_u8 = torch.empty((out_nc * 128, out_nr * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = _gen9_empty_sentinel(dev, out_dt)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)

        sr_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        sc_u8 = s_col_u8.view(-1) if need_col else s_row_u8.view(-1)
        r_args = (
            c0,
            c1,
            q_row if need_row else q_col_t,
            sr_u32,
            q_col_t if need_col else q_row,
            sc_u8,
            R,
            R_pad,
            C,
            num_r_tiles,
            num_c_tiles,
        )
        kw = {
            "FP8_MAX": fp8_max,
            "OUT_E5M2": bool(out_is_e5m2),
            "PACK_AXIS": pa,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "num_warps": 4,
        }
        ck_key = (
            "mxfp8_p2_u32_32",
            dev.index,
            c0.dtype,
            pa,
            bool(out_is_e5m2),
            bool(need_row),
            bool(need_col),
            _gen9_int_spec_tag(R),
            _gen9_int_spec_tag(R_pad),
            _gen9_int_spec_tag(C),
            _gen9_int_spec_tag(num_r_tiles),
            _gen9_int_spec_tag(num_c_tiles),
        )
        _gen9_fast_triton_launch(
            _gen9_mxfp8_quant_packed2_32x128_u32_kernel, ck_key, (num_r_tiles * 4, num_c_tiles, 2), r_args, kw, dev
        )
        return (
            q_row if need_row else torch.empty((0,), device=dev, dtype=out_dt),
            s_row_u8.view(torch.float8_e8m0fnu) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            q_col_t if need_col else torch.empty((0,), device=dev, dtype=out_dt),
            s_col_u8.view(torch.float8_e8m0fnu) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )

    # Pure PyTorch reference fallback: weight mode (`pa == 0`) rounds FP32 -> BF16; grad mode (`pa == 1`) keeps FP32 (#1535)
    with _gen9_no_autocast():
        c0_f = _gen9_round_fp32_to_bf16(c0) if pa == 0 else c0.float()
        c1_f = _gen9_round_fp32_to_bf16(c1) if pa == 0 else c1.float()
        x_cat = torch.cat([c0_f, c1_f], dim=pa)
        if pa == 1 and R_pad != R:
            x_cat = F.pad(x_cat, (0, 0, 0, R_pad - R))
        if need_row:
            q_row, s_row = _quantize_mxfp8_axis_pytorch(x_cat, out_is_e5m2=out_is_e5m2)
        else:
            q_row = torch.empty((0,), device=dev, dtype=out_dt)
            s_row = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
        if need_col:
            q_col_t, s_col = _quantize_mxfp8_axis_pytorch(x_cat.t().contiguous(), out_is_e5m2=out_is_e5m2)
        else:
            q_col_t = torch.empty((0,), device=dev, dtype=out_dt)
            s_col = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


def _gen9_asym_l_kv(n_prefix: Any, T: Any, H: Any, W: Any, s: int) -> Any:
    if T == 0:
        return n_prefix
    H_k = _gen9_sym_ceil_div(H, s)
    W_k = _gen9_sym_ceil_div(W, s)
    return n_prefix + H * W + (T - 1) * H_k * W_k


def _validate_gen9_asym_pool_args(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    has_residual: bool,
    B: Any,
    L: Any,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
) -> tuple[Any, int]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [B*L, D] tensor, got {tuple(x.shape)}")
    M, D = x.shape
    D = int(D)
    n_pre = int(n_prefix)
    t_i, h_i, w_i = int(T), int(H), int(W)
    if B < 0 or n_pre < 0 or t_i < 0 or h_i < 0 or w_i < 0:
        raise ValueError(f"Negative geometry {(B, n_pre, t_i, h_i, w_i)}")
    if t_i == 0 and (h_i * w_i > 0):
        raise ValueError(f"Zero-frame AsymKV requires H*W == 0 when T == 0, got T={t_i}, H={h_i}, W={w_i}")
    exp_L = n_pre + t_i * h_i * w_i
    if L != exp_L:
        raise ValueError(f"L={L} != n_prefix + T*H*W = {exp_L} for {(n_pre, t_i, h_i, w_i)}")
    if M != B * L:
        raise ValueError(f"M={M} != B*L={B * L}")
    if weight.ndim != 1 or int(weight.shape[0]) != D or weight.device != x.device:
        raise ValueError(f"Expected 1D weight ({D},) on {x.device}, got {tuple(weight.shape)} on {weight.device}")
    if has_residual and (residual.shape != x.shape or residual.device != x.device):
        raise ValueError(f"residual {tuple(residual.shape)}@{residual.device} != x {tuple(x.shape)}@{x.device}")
    return M, D


def _impl_gen9_add_rmsnorm_asym_pool(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    compute_nvfp4_sglob: bool,
    use_rht: bool,
    B: int,
    L: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-Read `(Add+)RMSNorm + AsymKV s×s Pool` returning `(x_sum, rstd, h_kv, s_glob_row, s_glob_col)`
    with unrounded FP32 `h_kv` so Hybrid Asym-Q MXFP8 quantization retains full FP32 pooling precision (#1617-6)."""
    M, D = _validate_gen9_asym_pool_args(x, residual, weight, has_residual, B, L, n_prefix, T, H, W)
    target_dtype = _resolve_gen9_add_sum_dtype(x, residual if has_residual else None)
    xc = _gen9_align16_cuda(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
    rc = _gen9_align16_cuda(residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual) if has_residual else xc
    wc = _gen9_align16_cuda(weight)
    s = max(1, int(stride))
    H_k = _ceil_div(int(H), s)
    W_k = _ceil_div(int(W), s)
    L_kv = int(_gen9_asym_l_kv(int(n_prefix), int(T), int(H), int(W), s))
    M_kv = int(B) * L_kv
    dev = xc.device

    if int(M) == 0 or D == 0 or M_kv == 0:
        x_sum = torch.empty((M, D), device=dev, dtype=target_dtype) if store_x_sum else torch.empty((0,), device=dev, dtype=target_dtype)
        rstd = (
            torch.full((M,), float(eps) ** -0.5, device=dev, dtype=torch.float32)
            if int(M) > 0
            else torch.empty((0,), device=dev, dtype=torch.float32)
        )
        h_kv = torch.zeros((M_kv, D), device=dev, dtype=torch.float32)
        sg_r = torch.ones((1,), device=dev, dtype=torch.float32) if compute_nvfp4_sglob else torch.empty((0,), device=dev, dtype=torch.float32)
        sg_c = torch.ones((1,), device=dev, dtype=torch.float32) if compute_nvfp4_sglob else torch.empty((0,), device=dev, dtype=torch.float32)
        return x_sum, rstd, h_kv, sg_r, sg_c

    if _HAS_TRITON and xc.is_cuda and D <= 4096 and s in (1, 2, 3, 4) and xc.dtype in _TRITON_FP_DTYPES and wc.dtype in _TRITON_FP_DTYPES:
        x_sum = torch.empty((M, D), device=dev, dtype=target_dtype) if store_x_sum else torch.empty((0,), device=dev, dtype=target_dtype)
        rstd = torch.empty((M,), device=dev, dtype=torch.float32)
        h_kv = torch.empty((M_kv, D), device=dev, dtype=torch.float32)
        if compute_nvfp4_sglob:
            sg_r = torch.empty((1,), device=dev, dtype=torch.float32)
            sg_c = torch.empty((1,), device=dev, dtype=torch.float32)
        else:
            sg_r = torch.empty((0,), device=dev, dtype=torch.float32)
            sg_c = torch.empty((0,), device=dev, dtype=torch.float32)

        block_d = triton.next_power_of_2(D)
        nw = 8 if block_d >= 2048 else 4
        r_args = (
            xc,
            rc,
            wc,
            x_sum if store_x_sum else xc,
            rstd,
            h_kv,
            sg_r if compute_nvfp4_sglob else rstd,
            sg_c if compute_nvfp4_sglob else rstd,
            int(L),
            L_kv,
            int(n_prefix),
            int(H),
            int(W),
            H_k,
            W_k,
        )
        kw = {
            "eps": float(eps),
            "D": D,
            "BLOCK_D": block_d,
            "STRIDE": s,
            "SQRT_D_OVER_MAX": math.sqrt(float(D)) / NVFP4_MAX_PRODUCT,
            "HAS_RESIDUAL": bool(has_residual),
            "STORE_X_SUM": bool(store_x_sum),
            "COMPUTE_NVFP4_SGLOB": bool(compute_nvfp4_sglob),
            "USE_RHT": bool(use_rht),
            "num_warps": nw,
            **({"maxnreg": 255} if block_d >= 2048 else {}),
        }
        ck_key = (
            "add_rn_asym_pool",
            dev.index,
            xc.dtype,
            wc.dtype,
            h_kv.dtype,
            D,
            s,
            float(eps),
            bool(has_residual),
            bool(store_x_sum),
            bool(compute_nvfp4_sglob),
            bool(use_rht),
            nw,
            255 if block_d >= 2048 else 0,
            _gen9_int_spec_tag(int(L)),
            _gen9_int_spec_tag(L_kv),
            _gen9_int_spec_tag(int(n_prefix)),
            _gen9_int_spec_tag(int(H)),
            _gen9_int_spec_tag(int(W)),
            _gen9_int_spec_tag(H_k),
            _gen9_int_spec_tag(W_k),
        )
        _gen9_fast_triton_launch(
            _gen9_add_rmsnorm_asym_pool_stats_kernel, ck_key, (M_kv,), r_args, kw, dev
        )
        return x_sum, rstd, h_kv, sg_r, sg_c

    # Pure PyTorch exact reference fallback (partial cells match kernel `sum * (weight / count)`)
    acc_dt = torch.float64 if (target_dtype == torch.float64 or wc.dtype == torch.float64) else torch.float32
    with _gen9_no_autocast():
        if has_residual:
            x_sum_t = (
                (xc.double() + rc.double())
                if target_dtype == torch.float64
                else (xc.float() + rc.float()).to(dtype=target_dtype)
            )
            s_acc = x_sum_t.to(acc_dt)
        else:
            x_sum_t = xc.clone() if store_x_sum else torch.empty((0,), device=dev, dtype=target_dtype)
            s_acc = xc.to(acc_dt)
        rstd_acc = torch.rsqrt(s_acc.square().mean(dim=-1) + float(eps))
        normed = (s_acc * rstd_acc.unsqueeze(-1)).view(int(B), int(L), D)
        w_acc = wc.to(acc_dt)
        if int(T) > 1 and s > 1 and int(H) > 0 and int(W) > 0:
            cut = int(n_prefix) + int(H) * int(W)
            h_full = normed[:, :cut].reshape(int(B) * cut, D) * w_acc.unsqueeze(0)
            n_rest = normed[:, cut:].reshape(int(B) * (int(T) - 1), int(H), int(W), D).permute(0, 3, 1, 2).contiguous()
            ones_hw = torch.ones((1, 1, int(H), int(W)), device=dev, dtype=acc_dt)
            cnt_hw = F.avg_pool2d(ones_hw, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=True) * float(s * s)
            sum_hw = F.avg_pool2d(n_rest, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=True) * float(s * s)
            sum_flat = sum_hw.permute(0, 2, 3, 1).reshape(int(B), (int(T) - 1) * H_k * W_k, D)
            cnt_flat = cnt_hw.permute(0, 2, 3, 1).reshape(1, H_k * W_k, 1).repeat(1, int(T) - 1, 1)
            h_pool = (sum_flat * (w_acc.view(1, 1, D) / cnt_flat)).reshape(int(B) * (int(T) - 1) * H_k * W_k, D)
            h_kv = torch.cat([h_full.view(int(B), cut, D), h_pool.view(int(B), -1, D)], dim=1).reshape(M_kv, D).float()
        else:
            h_kv = (normed.reshape(M_kv, D) * w_acc.unsqueeze(0)).float()
        rstd = rstd_acc.float()
        if compute_nvfp4_sglob:
            w_amax = w_acc.abs().max().clamp(min=0.0).float()
            sq_m = math.sqrt(float(D)) / NVFP4_MAX_PRODUCT
            sg_r = torch.clamp(w_amax * sq_m, min=1e-12).view(1)
            sg_c = torch.clamp(w_amax * ((4.0 * sq_m) if use_rht else sq_m), min=1e-12).view(1)
        else:
            sg_r = torch.empty((0,), device=dev, dtype=torch.float32)
            sg_c = torch.empty((0,), device=dev, dtype=torch.float32)
    return (x_sum_t if store_x_sum else torch.empty((0,), device=dev, dtype=target_dtype)), rstd, h_kv, sg_r, sg_c


def _impl_gen9_split2_bf16(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if src.ndim != 2 or (src.shape[1] % 2 != 0):
        raise ValueError(f"Expected 2D [M, 2*N] tensor, got {tuple(src.shape)}")
    target_dtype = _resolve_gen9_input_dtype(src, allow_autocast=True)
    sc = _gen9_align16_cuda(src.to(dtype=target_dtype) if src.dtype != target_dtype else src)
    M, N2 = sc.shape
    N = N2 // 2
    if M == 0 or N == 0:
        return torch.empty((M, N), device=sc.device, dtype=sc.dtype), torch.empty((M, N), device=sc.device, dtype=sc.dtype)
    if _HAS_TRITON and sc.is_cuda and sc.dtype in _TRITON_FP_DTYPES:
        a = torch.empty((M, N), device=sc.device, dtype=sc.dtype)
        b = torch.empty((M, N), device=sc.device, dtype=sc.dtype)
        BR, BC = 32, 128
        grid = (_ceil_div(M, BR), _ceil_div(N, BC))
        ck_key = ("split2", sc.device.index, sc.dtype, _gen9_int_spec_tag(M), _gen9_int_spec_tag(N))
        _gen9_fast_triton_launch(
            _gen9_split2_bf16_kernel, ck_key, grid, (sc, a, b, M, N),
            {"BLOCK_R": BR, "BLOCK_C": BC, "num_warps": 4}, sc.device,
        )
        return a, b
    return sc[:, :N].clone(memory_format=torch.contiguous_format), sc[:, N:].clone(memory_format=torch.contiguous_format)


def _impl_gen9_split3_bf16(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if src.ndim != 2 or (src.shape[1] % 3 != 0):
        raise ValueError(f"Expected 2D [M, 3*N] tensor, got {tuple(src.shape)}")
    target_dtype = _resolve_gen9_input_dtype(src, allow_autocast=True)
    sc = _gen9_align16_cuda(src.to(dtype=target_dtype) if src.dtype != target_dtype else src)
    M, N3 = sc.shape
    N = N3 // 3
    if M == 0 or N == 0:
        return (
            torch.empty((M, N), device=sc.device, dtype=sc.dtype),
            torch.empty((M, N), device=sc.device, dtype=sc.dtype),
            torch.empty((M, N), device=sc.device, dtype=sc.dtype),
        )
    if _HAS_TRITON and sc.is_cuda and sc.dtype in _TRITON_FP_DTYPES:
        a = torch.empty((M, N), device=sc.device, dtype=sc.dtype)
        b = torch.empty((M, N), device=sc.device, dtype=sc.dtype)
        c = torch.empty((M, N), device=sc.device, dtype=sc.dtype)
        BR, BC = 32, 128
        grid = (_ceil_div(M, BR), _ceil_div(N, BC))
        ck_key = ("split3", sc.device.index, sc.dtype, _gen9_int_spec_tag(M), _gen9_int_spec_tag(N))
        _gen9_fast_triton_launch(
            _gen9_split3_bf16_kernel, ck_key, grid, (sc, a, b, c, M, N),
            {"BLOCK_R": BR, "BLOCK_C": BC, "num_warps": 4}, sc.device,
        )
        return a, b, c
    return (
        sc[:, :N].clone(memory_format=torch.contiguous_format),
        sc[:, N : 2 * N].clone(memory_format=torch.contiguous_format),
        sc[:, 2 * N :].clone(memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("gb300_lab::gen9_mxfp8_quant_u32_v1", mutates_args=())
def _gen9_mxfp8_quant_u32_v1(
    x: torch.Tensor, out_is_e5m2: bool, need_row: bool, need_col: bool, round_fp32: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_mxfp8_quant_u32(x, out_is_e5m2, need_row, need_col, round_fp32)


@_gen9_mxfp8_quant_u32_v1.register_fake
def _(x: torch.Tensor, out_is_e5m2: bool, need_row: bool, need_col: bool, round_fp32: bool = True):
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    R, C = x.shape
    C = int(C)
    if C % 32 != 0:
        raise ValueError(f"MXFP8 requires C % 32 == 0, got C={C}")
    nc = _ceil_div(C, 128)
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    dev = x.device
    if C == 0 or (isinstance(R, int) and R == 0) or (not need_row and not need_col):
        return (
            torch.empty((0, C), device=dev, dtype=out_dt) if need_row else torch.empty((0,), device=dev, dtype=out_dt),
            torch.empty((0, nc * 4), device=dev, dtype=torch.float8_e8m0fnu) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((C, 0), device=dev, dtype=out_dt) if need_col else torch.empty((0,), device=dev, dtype=out_dt),
            torch.empty((nc * 128, 0), device=dev, dtype=torch.float8_e8m0fnu) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    R_pad = _gen9_sym_pad_up(R, 32)
    nr = _gen9_sym_ceil_div(R_pad, 128)
    return (
        torch.empty((R_pad, C), device=dev, dtype=out_dt) if need_row else torch.empty((0,), device=dev, dtype=out_dt),
        torch.empty((nr * 128, nc * 4), device=dev, dtype=torch.float8_e8m0fnu) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((C, R_pad), device=dev, dtype=out_dt) if need_col else torch.empty((0,), device=dev, dtype=out_dt),
        torch.empty((nc * 128, nr * 4), device=dev, dtype=torch.float8_e8m0fnu) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
    )


@torch.library.custom_op("gb300_lab::gen9_mxfp8_quant_packed2_u32_v1", mutates_args=())
def _gen9_mxfp8_quant_packed2_u32_v1(
    x0: torch.Tensor, x1: torch.Tensor, pack_axis: int, out_is_e5m2: bool, need_row: bool, need_col: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_mxfp8_quant_packed2_u32(x0, x1, pack_axis, out_is_e5m2, need_row, need_col)


@_gen9_mxfp8_quant_packed2_u32_v1.register_fake
def _(x0: torch.Tensor, x1: torch.Tensor, pack_axis: int, out_is_e5m2: bool, need_row: bool, need_col: bool):
    if x0.ndim != 2 or x1.shape != x0.shape or x1.device != x0.device:
        raise ValueError(f"Expected equal 2D tensors on same device, got {tuple(x0.shape)}@{x0.device} and {tuple(x1.shape)}@{x1.device}")
    pa = int(pack_axis)
    if pa not in (0, 1):
        raise ValueError(f"pack_axis must be 0 or 1, got {pa}")
    R, C = x0.shape
    C = int(C)
    if pa == 0:
        R = int(R)
        if R % 128 != 0 or C % 32 != 0:
            raise ValueError(f"pack_axis=0 requires R % 128 == 0 and C % 32 == 0, got {(R, C)}")
    elif C % 128 != 0:
        raise ValueError(f"pack_axis=1 requires C % 128 == 0, got {(R, C)}")
    nc = _ceil_div(C, 128)
    out_C = C if pa == 0 else 2 * C
    out_nc = nc if pa == 0 else 2 * nc
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    dev = x0.device
    if C == 0 or (isinstance(R, int) and R == 0) or (not need_row and not need_col):
        return (
            torch.empty((0, out_C), device=dev, dtype=out_dt) if need_row else torch.empty((0,), device=dev, dtype=out_dt),
            torch.empty((0, out_nc * 4), device=dev, dtype=torch.float8_e8m0fnu) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((out_C, 0), device=dev, dtype=out_dt) if need_col else torch.empty((0,), device=dev, dtype=out_dt),
            torch.empty((out_nc * 128, 0), device=dev, dtype=torch.float8_e8m0fnu) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    R_pad = _gen9_sym_pad_up(R, 32)
    nr = _gen9_sym_ceil_div(R_pad, 128)
    out_R = 2 * R_pad if pa == 0 else R_pad
    out_nr = 2 * nr if pa == 0 else nr
    return (
        torch.empty((out_R, out_C), device=dev, dtype=out_dt) if need_row else torch.empty((0,), device=dev, dtype=out_dt),
        torch.empty((out_nr * 128, out_nc * 4), device=dev, dtype=torch.float8_e8m0fnu) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((out_C, out_R), device=dev, dtype=out_dt) if need_col else torch.empty((0,), device=dev, dtype=out_dt),
        torch.empty((out_nc * 128, out_nr * 4), device=dev, dtype=torch.float8_e8m0fnu) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
    )


@torch.library.custom_op("gb300_lab::gen9_add_rmsnorm_asym_pool_v1", mutates_args=())
def _gen9_add_rmsnorm_asym_pool_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    compute_nvfp4_sglob: bool,
    use_rht: bool,
    B: int,
    L: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_add_rmsnorm_asym_pool(
        x, residual, weight, eps, has_residual, store_x_sum, compute_nvfp4_sglob, use_rht,
        B, L, n_prefix, T, H, W, stride,
    )


@_gen9_add_rmsnorm_asym_pool_v1.register_fake
def _(
    x, residual, weight, eps, has_residual, store_x_sum, compute_nvfp4_sglob, use_rht,
    B, L, n_prefix, T, H, W, stride,
):
    M, D = _validate_gen9_asym_pool_args(x, residual, weight, has_residual, B, L, n_prefix, T, H, W)
    s = max(1, int(stride))
    M_kv = B * _gen9_asym_l_kv(int(n_prefix), int(T), int(H), int(W), s)
    dt = _resolve_gen9_add_sum_dtype(x, residual if bool(has_residual) else None)
    dev = x.device
    return (
        torch.empty((M, D), device=dev, dtype=dt) if store_x_sum else torch.empty((0,), device=dev, dtype=dt),
        torch.empty((M,), device=dev, dtype=torch.float32),
        torch.empty((M_kv, D), device=dev, dtype=torch.float32),
        torch.empty((1,), device=dev, dtype=torch.float32) if compute_nvfp4_sglob else torch.empty((0,), device=dev, dtype=torch.float32),
        torch.empty((1,), device=dev, dtype=torch.float32) if compute_nvfp4_sglob else torch.empty((0,), device=dev, dtype=torch.float32),
    )


@torch.library.custom_op("gb300_lab::gen9_split2_bf16_v1", mutates_args=())
def _gen9_split2_bf16_v1(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _impl_gen9_split2_bf16(src)


@_gen9_split2_bf16_v1.register_fake
def _(src: torch.Tensor):
    if src.ndim != 2 or (src.shape[1] % 2 != 0):
        raise ValueError(f"Expected 2D [M, 2*N] tensor, got {tuple(src.shape)}")
    M, N2 = src.shape
    dt = _resolve_gen9_input_dtype(src, allow_autocast=True)
    return torch.empty((M, N2 // 2), device=src.device, dtype=dt), torch.empty((M, N2 // 2), device=src.device, dtype=dt)


@torch.library.custom_op("gb300_lab::gen9_split3_bf16_v1", mutates_args=())
def _gen9_split3_bf16_v1(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_split3_bf16(src)


@_gen9_split3_bf16_v1.register_fake
def _(src: torch.Tensor):
    if src.ndim != 2 or (src.shape[1] % 3 != 0):
        raise ValueError(f"Expected 2D [M, 3*N] tensor, got {tuple(src.shape)}")
    M, N3 = src.shape
    N = N3 // 3
    dt = _resolve_gen9_input_dtype(src, allow_autocast=True)
    return (
        torch.empty((M, N), device=src.device, dtype=dt),
        torch.empty((M, N), device=src.device, dtype=dt),
        torch.empty((M, N), device=src.device, dtype=dt),
    )


# Public `torch.library.Library("gb300_lab", "IMPL")` `AutocastCUDA` + `AutocastCPU` registrations
_GEN9_AUTOCAST_LIB = torch.library.Library("gb300_lab", "IMPL")


def _ac_gen9_mxfp8_quant_u32(x, out_is_e5m2, need_row, need_col, round_fp32=True):
    dt = torch.get_autocast_dtype("cuda")
    # #1631-2: `round_fp32=True` is the weight/FP8Linear contract — exempt ALL weight dtypes (`fp32` AND `bf16` 65536).
    xc = x if bool(round_fp32) else _cast_cuda_autocast_fp(x, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _gen9_mxfp8_quant_u32_v1(xc, out_is_e5m2, need_row, need_col, round_fp32)


def _ac_cpu_gen9_mxfp8_quant_u32(x, out_is_e5m2, need_row, need_col, round_fp32=True):
    dt = torch.get_autocast_dtype("cpu")
    xc = x if bool(round_fp32) else _cast_cpu_autocast_fp(x, dt)
    with torch.amp.autocast("cpu", enabled=False):
        return _gen9_mxfp8_quant_u32_v1(xc, out_is_e5m2, need_row, need_col, round_fp32)


def _ac_gen9_mxfp8_quant_packed2_u32(x0, x1, pack_axis, out_is_e5m2, need_row, need_col):
    dt = torch.get_autocast_dtype("cuda")
    is_w = int(pack_axis) == 0
    c0 = x0 if is_w else _cast_cuda_autocast_fp(x0, dt)
    c1 = x1 if is_w else _cast_cuda_autocast_fp(x1, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _gen9_mxfp8_quant_packed2_u32_v1(c0, c1, pack_axis, out_is_e5m2, need_row, need_col)


def _ac_cpu_gen9_mxfp8_quant_packed2_u32(x0, x1, pack_axis, out_is_e5m2, need_row, need_col):
    dt = torch.get_autocast_dtype("cpu")
    is_w = int(pack_axis) == 0
    c0 = x0 if is_w else _cast_cpu_autocast_fp(x0, dt)
    c1 = x1 if is_w else _cast_cpu_autocast_fp(x1, dt)
    with torch.amp.autocast("cpu", enabled=False):
        return _gen9_mxfp8_quant_packed2_u32_v1(c0, c1, pack_axis, out_is_e5m2, need_row, need_col)


def _ac_gen9_add_rmsnorm_asym_pool(
    x, residual, weight, eps, has_residual, store_x_sum, compute_nvfp4_sglob, use_rht,
    B, L, n_prefix, T, H, W, stride,
):
    dt = _resolve_gen9_add_sum_dtype(x, residual if bool(has_residual) else None)
    xc = x.to(dtype=dt) if x.dtype != dt else x
    rc = (residual.to(dtype=dt) if residual.dtype != dt else residual) if has_residual else residual
    with torch.amp.autocast("cuda", enabled=False):
        return _gen9_add_rmsnorm_asym_pool_v1(
            xc, rc, weight, eps, has_residual, store_x_sum, compute_nvfp4_sglob, use_rht,
            B, L, n_prefix, T, H, W, stride,
        )


def _ac_cpu_gen9_add_rmsnorm_asym_pool(
    x, residual, weight, eps, has_residual, store_x_sum, compute_nvfp4_sglob, use_rht,
    B, L, n_prefix, T, H, W, stride,
):
    dt = _resolve_gen9_add_sum_dtype(x, residual if bool(has_residual) else None)
    xc = x.to(dtype=dt) if x.dtype != dt else x
    rc = (residual.to(dtype=dt) if residual.dtype != dt else residual) if has_residual else residual
    with torch.amp.autocast("cpu", enabled=False):
        return _gen9_add_rmsnorm_asym_pool_v1(
            xc, rc, weight, eps, has_residual, store_x_sum, compute_nvfp4_sglob, use_rht,
            B, L, n_prefix, T, H, W, stride,
        )


def _ac_gen9_split2_bf16(src):
    dt = torch.get_autocast_dtype("cuda")
    sc = _cast_cuda_autocast_fp(src, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _gen9_split2_bf16_v1(sc)


def _ac_cpu_gen9_split2_bf16(src):
    dt = torch.get_autocast_dtype("cpu")
    sc = _cast_cpu_autocast_fp(src, dt)
    with torch.amp.autocast("cpu", enabled=False):
        return _gen9_split2_bf16_v1(sc)


def _ac_gen9_split3_bf16(src):
    dt = torch.get_autocast_dtype("cuda")
    sc = _cast_cuda_autocast_fp(src, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _gen9_split3_bf16_v1(sc)


def _ac_cpu_gen9_split3_bf16(src):
    dt = torch.get_autocast_dtype("cpu")
    sc = _cast_cpu_autocast_fp(src, dt)
    with torch.amp.autocast("cpu", enabled=False):
        return _gen9_split3_bf16_v1(sc)


_GEN9_AUTOCAST_LIB.impl("gen9_mxfp8_quant_u32_v1", _ac_gen9_mxfp8_quant_u32, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_mxfp8_quant_u32_v1", _ac_cpu_gen9_mxfp8_quant_u32, "AutocastCPU")
_GEN9_AUTOCAST_LIB.impl("gen9_mxfp8_quant_packed2_u32_v1", _ac_gen9_mxfp8_quant_packed2_u32, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_mxfp8_quant_packed2_u32_v1", _ac_cpu_gen9_mxfp8_quant_packed2_u32, "AutocastCPU")
_GEN9_AUTOCAST_LIB.impl("gen9_add_rmsnorm_asym_pool_v1", _ac_gen9_add_rmsnorm_asym_pool, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_add_rmsnorm_asym_pool_v1", _ac_cpu_gen9_add_rmsnorm_asym_pool, "AutocastCPU")
_GEN9_AUTOCAST_LIB.impl("gen9_split2_bf16_v1", _ac_gen9_split2_bf16, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_split2_bf16_v1", _ac_cpu_gen9_split2_bf16, "AutocastCPU")
_GEN9_AUTOCAST_LIB.impl("gen9_split3_bf16_v1", _ac_gen9_split3_bf16, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_split3_bf16_v1", _ac_cpu_gen9_split3_bf16, "AutocastCPU")


def _exec_gen9_mxfp8_quant_u32(
    x: torch.Tensor, out_is_e5m2: bool = False, need_row: bool = True, need_col: bool = True,
    round_fp32: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(x):
        return _impl_gen9_mxfp8_quant_u32(x, out_is_e5m2, need_row, need_col, round_fp32)
    return _gen9_mxfp8_quant_u32_v1(x, out_is_e5m2, need_row, need_col, round_fp32)


def _exec_gen9_mxfp8_quant_packed2_u32(
    x0: torch.Tensor,
    x1: torch.Tensor,
    pack_axis: int,
    out_is_e5m2: bool = False,
    need_row: bool = True,
    need_col: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(x0) and _use_eager_fastpath(x1):
        return _impl_gen9_mxfp8_quant_packed2_u32(x0, x1, pack_axis, out_is_e5m2, need_row, need_col)
    return _gen9_mxfp8_quant_packed2_u32_v1(x0, x1, pack_axis, out_is_e5m2, need_row, need_col)


def _exec_gen9_add_rmsnorm_asym_pool(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    compute_nvfp4_sglob: bool,
    use_rht: bool,
    B: int,
    L: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(x):
        return _impl_gen9_add_rmsnorm_asym_pool(
            x, residual, weight, eps, has_residual, store_x_sum, compute_nvfp4_sglob, use_rht,
            B, L, n_prefix, T, H, W, stride,
        )
    return _gen9_add_rmsnorm_asym_pool_v1(
        x, residual, weight, eps, has_residual, store_x_sum, compute_nvfp4_sglob, use_rht,
        B, L, n_prefix, T, H, W, stride,
    )


def _exec_gen9_split2_bf16(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(src):
        return _impl_gen9_split2_bf16(src)
    return _gen9_split2_bf16_v1(src)


def _exec_gen9_split3_bf16(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(src):
        return _impl_gen9_split3_bf16(src)
    return _gen9_split3_bf16_v1(src)


# =============================================================================
# 4. `B1`: Eager `_gen9_fast_triton_launch` Helpers & `b6a1e0c` SR/Checkpoint Ops
# =============================================================================

def _gen9_kernel_has_arg(kernel: Any, name: str) -> bool:
    return name in (getattr(kernel, "arg_names", ()) or ())


# -----------------------------------------------------------------------------
# Upstream `b6a1e0c` compatibility (feature-detected; 100% inert on `bb0530a`):
#   - `sr_seed_ptr` runtime arg + `USE_GPU_SEED` / `IS_WEIGHT` constexprs on single-load / Stage-2 / batched-3 kernels,
#     `sr_seed_ptr` + `ADVANCE_SR_SEED` on `_rotate_amax_ring_kernel`, and 1-CTA LCG advance for ring-less CUDAGraphs,
#   - `is_weight` (Guardrail #1 / [A01]: FP32 master weights round to BF16 before amax/quant) on weight sites,
#   - Per-`_CheckpointFrame` FIFO replay (`_GEN9_CKPT_REPLAY`) snapshotting mode, host SR seed, GPU SR seed buffer, and
#     delayed ring slot so Pass 2 is bit-identical even across cross-layer ring rotations or shared rings/norm weights.
# -----------------------------------------------------------------------------
_GEN9_ARG_PROBE_CACHE: dict[tuple[int, str], tuple[Any, bool]] = {}


def _gen9_callable_has_arg(fn: Any, name: str) -> bool:
    """Feature-detect upstream API drift on a Triton `JITFunction` (`arg_names`), a `torch.library` `CustomOpDef`
    (its wrapped `_init_fn` signature) or a plain Python callable. Cached per (callable, name); the cache pins `fn`
    so a recycled `id()` (e.g. a GC'd monkeypatched callable) can never return a stale answer."""
    key = (id(fn), name)
    hit = _GEN9_ARG_PROBE_CACHE.get(key)
    if hit is not None and hit[0] is fn:
        return hit[1]
    ok = False
    try:
        if hasattr(fn, "arg_names"):
            ok = name in tuple(fn.arg_names or ())
        elif callable(fn):
            ok = name in inspect.signature(getattr(fn, "_init_fn", fn)).parameters
    except (TypeError, ValueError, AttributeError):
        ok = False
    _GEN9_ARG_PROBE_CACHE[key] = (fn, bool(ok))
    return bool(ok)


def _gen9_is_weight_kw(fn: Any, is_weight: bool) -> dict[str, Any]:
    """`is_weight=True` only when requested AND accepted by `fn` (keeps pre-`b6a1e0c` upstream callables working)."""
    return {"is_weight": True} if (is_weight and _gen9_callable_has_arg(fn, "is_weight")) else {}


def _gen9_norm_cuda_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device() if torch.cuda.is_available() else 0)
    return dev


_GEN9_CUDART_EXCHANGE_CAPTURE_FN: Any = None
_GEN9_FALLBACK_GPU_SR_SEED_BUFS: dict[int, torch.Tensor] = {}
with torch.inference_mode(False):
    _GEN9_CPU_SR_SEED_BUF: torch.Tensor = torch.zeros((1,), device="cpu", dtype=torch.int32)


@contextlib.contextmanager
def _gen9_relaxed_cuda_capture_mode():
    """Temporarily set thread stream-capture mode to `cudaStreamCaptureModeRelaxed` (`2`) so cold-start persistent
    seed-buffer initialization on a side stream never invalidates `capture_error_mode='global'`."""
    global _GEN9_CUDART_EXCHANGE_CAPTURE_FN
    if _GEN9_CUDART_EXCHANGE_CAPTURE_FN is None:
        fn = False
        for soname in ("libcudart.so", "libcudart.so.12", "libcudart.so.13"):
            try:
                fn = ctypes.CDLL(soname).cudaThreadExchangeStreamCaptureMode
                break
            except OSError:
                continue
        _GEN9_CUDART_EXCHANGE_CAPTURE_FN = fn
    fn = _GEN9_CUDART_EXCHANGE_CAPTURE_FN
    if not fn:
        yield
        return
    mode = ctypes.c_int(2)
    rc = int(fn(ctypes.byref(mode)))
    try:
        yield
    finally:
        if rc == 0:
            fn(ctypes.byref(mode))


def _gen9_alloc_zero_sr_seed_buf(dev: torch.device) -> torch.Tensor:
    if torch.compiler.is_compiling():
        return torch.zeros((1,), device=dev, dtype=torch.int32)
    with torch.inference_mode(False):
        if dev.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(dev):
                if torch.cuda.is_current_stream_capturing():
                    with _gen9_relaxed_cuda_capture_mode():
                        s_init = torch.cuda.Stream(device=dev)
                        with torch.cuda.stream(s_init):
                            buf = torch.zeros((1,), device=dev, dtype=torch.int32)
                        s_init.synchronize()
                    return buf
                return torch.zeros((1,), device=dev, dtype=torch.int32)
        return torch.zeros((1,), device=dev, dtype=torch.int32)


def _gen9_sanitize_sr_seed_caches() -> None:
    """Replace any `inference_mode`-contaminated SR seed buffers in upstream `_GPU_SR_SEED_BUFS` and local caches with
    non-inference clones so subsequent autograd / `torch.compile` / `seed_nvfp4_sr_rank` calls never hit
    `RuntimeError: Inplace update to inference tensor outside InferenceMode is not allowed` (#1675)."""
    global _GEN9_CPU_SR_SEED_BUF
    if torch.compiler.is_compiling():
        return
    with torch.inference_mode(False):
        if _GEN9_CPU_SR_SEED_BUF.is_inference():
            _GEN9_CPU_SR_SEED_BUF = _GEN9_CPU_SR_SEED_BUF.detach().clone()
        for d_map in (getattr(_so_nv4m, "_GPU_SR_SEED_BUFS", None), _GEN9_FALLBACK_GPU_SR_SEED_BUFS):
            if not isinstance(d_map, dict):
                continue
            for k, v in list(d_map.items()):
                if isinstance(v, torch.Tensor) and v.is_inference():
                    if v.is_cuda and torch.cuda.is_available():
                        with torch.cuda.device(v.device):
                            if torch.cuda.is_current_stream_capturing():
                                with _gen9_relaxed_cuda_capture_mode():
                                    s_init = torch.cuda.Stream(device=v.device)
                                    with torch.cuda.stream(s_init):
                                        d_map[k] = v.detach().clone()
                                    s_init.synchronize()
                            else:
                                d_map[k] = v.detach().clone()
                    else:
                        d_map[k] = v.detach().clone()


def _gen9_next_sr_seed() -> int:
    _gen9_sanitize_sr_seed_caches()
    return int(_so_nv4m._next_sr_seed())


def _gen9_up_gpu_sr_seed_buf(device: torch.device) -> torch.Tensor | None:
    """Upstream `b6a1e0c` per-device `int32[1]` GPU SR seed (normalized to indexed `cuda:N`, cold-CUDAGraph &
    `inference_mode`-safe); `None` pre-`b6a1e0c` / CPU."""
    fn = getattr(_so_nv4m, "_get_gpu_sr_seed_buf", None)
    if not callable(fn) or device.type != "cuda":
        return None
    dev = _gen9_norm_cuda_device(device)
    dev_idx = 0 if dev.index is None else int(dev.index)
    up_dict = getattr(_so_nv4m, "_GPU_SR_SEED_BUFS", None)
    if torch.compiler.is_compiling():
        if isinstance(up_dict, dict):
            cur_c = up_dict.get(dev_idx)
            if cur_c is not None and cur_c.device == dev:
                return cur_c
        return torch.zeros((1,), device=dev, dtype=torch.int32)
    if not torch.cuda.is_available():
        return torch.zeros((1,), device=dev, dtype=torch.int32)
    with torch.inference_mode(False), torch.cuda.device(dev):
        if isinstance(up_dict, dict):
            cur = up_dict.get(dev_idx)
            if cur is not None and cur.is_inference():
                if torch.cuda.is_current_stream_capturing():
                    with _gen9_relaxed_cuda_capture_mode():
                        s_init = torch.cuda.Stream(device=dev)
                        with torch.cuda.stream(s_init):
                            cur = cur.detach().clone()
                        s_init.synchronize()
                else:
                    cur = cur.detach().clone()
                up_dict[dev_idx] = cur
            if (cur is None or cur.device != dev) and torch.cuda.is_current_stream_capturing():
                with _gen9_relaxed_cuda_capture_mode():
                    s_init = torch.cuda.Stream(device=dev)
                    with torch.cuda.stream(s_init):
                        buf_up = fn(dev)
                    s_init.synchronize()
                return buf_up
        return fn(dev)


def _gen9_sr_seed_buf_for_tensor(t: torch.Tensor) -> torch.Tensor:
    """Return persistent `int32[1]` SR seed buffer on `t.device` (uses upstream `_GPU_SR_SEED_BUFS` on `b6a1e0c` and
    a local fallback buffer on `bb0530a`/CPU; standalone `FakeTensorMode`, `inference_mode`, & `torch.compile` safe)."""
    global _GEN9_CPU_SR_SEED_BUF
    compiling = torch.compiler.is_compiling()
    if compiling:
        return t.new_zeros((1,), dtype=torch.int32)
    if not _is_native_gen9_tensor_type(t):
        return torch.zeros((1,), device=t.device, dtype=torch.int32)
    dev = _gen9_norm_cuda_device(t.device)
    if dev.type == "cpu":
        if _GEN9_CPU_SR_SEED_BUF.is_inference():
            with torch.inference_mode(False):
                _GEN9_CPU_SR_SEED_BUF = _GEN9_CPU_SR_SEED_BUF.detach().clone()
        return _GEN9_CPU_SR_SEED_BUF
    if dev.type == "cuda":
        up_b = _gen9_up_gpu_sr_seed_buf(dev)
        if up_b is not None:
            return up_b
        dev_idx = 0 if dev.index is None else int(dev.index)
        fb = _GEN9_FALLBACK_GPU_SR_SEED_BUFS.get(dev_idx)
        if fb is None or fb.device != dev or fb.is_inference():
            fb_new = _gen9_alloc_zero_sr_seed_buf(dev)
            _GEN9_FALLBACK_GPU_SR_SEED_BUFS[dev_idx] = fb_new
            return fb_new
        return fb
    return _gen9_alloc_zero_sr_seed_buf(dev)


def _gen9_is_capturing(t_or_dev: torch.Tensor | torch.device) -> bool:
    """CUDA-graph capture probe on the operand's own device (never touches CUDA runtime for CPU/meta/compiling/OOB fake)."""
    if torch.compiler.is_compiling() or torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is not None:
        return False
    if isinstance(t_or_dev, torch.Tensor) and not _is_native_gen9_tensor_type(t_or_dev):
        return False
    dev = t_or_dev.device if isinstance(t_or_dev, torch.Tensor) else torch.device(t_or_dev)
    if not _gen9_has_valid_real_cuda_ordinal(dev):
        return False
    with torch.cuda.device(dev):
        return bool(torch.cuda.is_current_stream_capturing())


_GEN9_CKPT_REPLAY: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()
_GEN9_CKPT_IMPL_CODE: Any = getattr(getattr(torch.utils.checkpoint, "_checkpoint_impl", None), "__code__", None)
_GEN9_CKPT_MOD_FILE: str = getattr(_GEN9_CKPT_IMPL_CODE, "co_filename", "")
_GEN9_RE_CKPT_CLS: Any = getattr(torch.utils.checkpoint, "CheckpointFunction", None)
_GEN9_RE_FWD_CODE: Any = getattr(getattr(_GEN9_RE_CKPT_CLS, "forward", None), "__code__", None)
_GEN9_RE_BWD_CODE: Any = getattr(getattr(_GEN9_RE_CKPT_CLS, "backward", None), "__code__", None)


def _gen9_is_reentrant_bwd_recomputing(f: Any) -> bool:
    """True ONLY while `CheckpointFunction.backward` is actively executing `outputs = ctx.run_function(...)`
    (BEFORE `outputs` / `outputs_with_grad` are bound and `torch.autograd.backward(...)` starts; #1733-2, #1736-3)."""
    return (
        _GEN9_RE_BWD_CODE is not None
        and f.f_code is _GEN9_RE_BWD_CODE
        and ("outputs" not in f.f_locals)
        and ("outputs_with_grad" not in f.f_locals)
    )


def _gen9_in_reentrant_ckpt_pass1() -> bool:
    """True when inside `CheckpointFunction.forward` (`use_reentrant=True`) whose inputs require backward (#1680-2)."""
    if torch.compiler.is_compiling() or _GEN9_RE_FWD_CODE is None:
        return False
    f = sys._getframe(1)
    while f is not None:
        co = f.f_code
        if co is _GEN9_RE_FWD_CODE:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and bool(getattr(ctx, "next_functions", ())):
                return True
        if _gen9_is_reentrant_bwd_recomputing(f):
            return False
        f = f.f_back
    return False


def _gen9_is_ckpt_recomputing() -> bool:
    if torch.compiler.is_compiling():
        return False
    if _GEN9_RE_BWD_CODE is not None:
        f = sys._getframe(1)
        while f is not None:
            if _gen9_is_reentrant_bwd_recomputing(f):
                return True
            f = f.f_back
    ck_fn = getattr(getattr(torch.utils, "checkpoint", None), "_is_recomputing", None)
    if callable(ck_fn) and bool(ck_fn()):
        return True
    get_tid = getattr(torch._C, "_current_graph_task_id", None)
    if not callable(get_tid) or int(get_tid()) < 0:
        return False
    top_fn = getattr(getattr(torch._C, "_autograd", None), "_top_saved_tensors_default_hooks", None)
    if callable(top_fn):
        hooks = top_fn(False)
        if hooks is not None and getattr(hooks[0], "_checkpoint_internal", False):
            return True
    return False


def _gen9_ckpt_frame_stack() -> list[tuple[Any, bool, int]]:
    """Return active checkpoint frames (`_CheckpointFrame` & reentrant `CheckpointFunctionBackward`) ordered
    outer -> inner as `(frame, is_recomputing, gid)` (#1672-1, #1680-2, #1736-3)."""
    if torch.compiler.is_compiling():
        return []
    top_fn = getattr(getattr(torch._C, "_autograd", None), "_top_saved_tensors_default_hooks", None)
    has_nr_hooks = callable(top_fn) and (top_fn(True) is not None)
    entries: list[tuple[Any, bool, int]] = []
    seen_ids: set[int] = set()
    get_tid = getattr(torch._C, "_current_graph_task_id", None)
    f = sys._getframe(1)
    while f is not None:
        code = f.f_code
        if has_nr_hooks and _GEN9_CKPT_IMPL_CODE is not None and code is _GEN9_CKPT_IMPL_CODE:
            gen = f.f_locals.get("gen")
            gf = getattr(gen, "gi_frame", None) if gen is not None else None
            nf = gf.f_locals.get("new_frame") if gf is not None else None
            if nf is not None and type(nf).__name__ == "_CheckpointFrame" and id(nf) not in seen_ids:
                seen_ids.add(id(nf))
                entries.append((nf, False, -1))
        elif has_nr_hooks and code.co_name == "unpack_hook" and (not _GEN9_CKPT_MOD_FILE or code.co_filename == _GEN9_CKPT_MOD_FILE):
            uf = f.f_locals.get("frame")
            if uf is not None and type(uf).__name__ == "_CheckpointFrame" and id(uf) not in seen_ids:
                seen_ids.add(id(uf))
                gid = int(get_tid()) if callable(get_tid) else 0
                entries.append((uf, True, gid))
        elif _GEN9_RE_FWD_CODE is not None and code is _GEN9_RE_FWD_CODE:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and bool(getattr(ctx, "next_functions", ())) and id(ctx) not in seen_ids:
                seen_ids.add(id(ctx))
                entries.append((ctx, False, -1))
        elif _gen9_is_reentrant_bwd_recomputing(f):
            ctx = f.f_locals.get("ctx")
            if ctx is not None and id(ctx) not in seen_ids:
                seen_ids.add(id(ctx))
                gid = int(get_tid()) if callable(get_tid) else 0
                entries.append((ctx, True, gid))
        f = f.f_back
    if not entries and has_nr_hooks and callable(top_fn):
        hooks = top_fn(True)
        if hooks is not None and getattr(hooks[0], "_checkpoint_internal", False):
            pack = getattr(hooks[0], "__wrapped__", hooks[0])
            for cell in getattr(pack, "__closure__", None) or ():
                try:
                    obj = cell.cell_contents
                except ValueError:
                    continue
                cand = obj() if isinstance(obj, weakref.ReferenceType) else obj
                if cand is not None and type(cand).__name__ == "_CheckpointFrame":
                    recomp = _gen9_is_ckpt_recomputing()
                    gid = int(get_tid()) if (recomp and callable(get_tid)) else 0
                    entries.append((cand, recomp, gid))
                    break
    entries.reverse()
    return entries


def _gen9_active_ckpt_frame() -> Any | None:
    stack = _gen9_ckpt_frame_stack()
    return stack[-1][0] if stack else None


_GEN9_SAC_CONSUMED_SENTINEL: Any = getattr(getattr(torch.utils, "checkpoint", None), "_CONSUMED", None)


def _gen9_find_sac_dispatch_slots(
    stop_frame: Any = None,
) -> tuple[dict[int, tuple[Any, int]], dict[int, tuple[Any, int, tuple[tuple[Any, Any, int], ...]]], set[int]]:
    """Detect all active SAC `_CachedTorchDispatchMode` / `_CachingTorchDispatchMode` `(k, idx)` slots keyed by
    shared `id(mode.storage)` across single SAC, `ExitStack(SAC)` + inner plain `checkpoint`, nested `SAC` + `SAC`,
    nested custom ops `parent_op -> child_op`, and inner `MUST_SAVE` SAC followed by outer `MUST_RECOMPUTE` SAC
    (#1790-2b, #1825-1a, #1850-1a,b,c, #1857-2a, #1872-1a,b,c)."""
    if torch.compiler.is_compiling():
        return {}, {}, set()
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

    ck_mod = getattr(torch.utils, "checkpoint", None)
    sac_key_fn = getattr(ck_mod, "_sac_storage_key", None)
    stack_sids: list[int] = []
    active_sids: set[int] = set()
    for m in _get_current_dispatch_mode_stack():
        m_cls = type(m).__name__
        if m_cls in ("_CachingTorchDispatchMode", "_CachedTorchDispatchMode") and hasattr(m, "storage"):
            sid_m = id(m.storage)
            if sid_m not in active_sids:
                stack_sids.append(sid_m)
            active_sids.add(sid_m)
    # Group `__torch_dispatch__` frames per C++ op dispatch (#1886-1): within a single C++ op's dispatch unwind,
    # C++ popped the innermost mode FIRST (outer Python frame) and outermost mode LAST (inner Python frame), whereas
    # across an enclosing composite custom-op boundary (`parent_op` -> `with M_inner:` -> `child_op`), `child_op`'s
    # group is strictly more inner than `parent_op`'s group!
    td_frames: list[Any] = []
    td_groups: list[list[Any]] = []
    cur_group: list[Any] = []
    f = sys._getframe(2)
    while f is not None and f is not stop_frame:
        if f.f_code.co_name == "__torch_dispatch__":
            td_frames.append(f)
            cur_group.append(f)
        elif cur_group and not f.f_code.co_filename.endswith(("_ops.py", "_python_dispatch.py", "checkpoint.py")):
            td_groups.append(cur_group)
            cur_group = []
        f = f.f_back
    if cur_group:
        td_groups.append(cur_group)
    raw_cached: dict[int, tuple[Any, int]] = {}
    p1_frames: list[tuple[int, Any, Any, int]] = []
    for tf in td_frames:
        self_obj = tf.f_locals.get("self")
        cls_name = type(self_obj).__name__ if self_obj is not None else ""
        if cls_name == "_CachedTorchDispatchMode" and hasattr(self_obj, "storage"):
            sid = id(self_obj.storage)
            active_sids.add(sid)
            if sid not in raw_cached:
                k = tf.f_locals.get("key")
                idx = tf.f_locals.get("idx")
                if k is not None and isinstance(idx, int):
                    raw_cached[sid] = (k, int(idx))
        elif cls_name == "_CachingTorchDispatchMode" and hasattr(self_obj, "storage") and callable(sac_key_fn):
            sid = id(self_obj.storage)
            active_sids.add(sid)
            func = tf.f_locals.get("func")
            args = tf.f_locals.get("args", ())
            fc = getattr(self_obj, "func_counter", None)
            if func is not None and fc is not None:
                try:
                    k = sac_key_fn(func, args)
                    p1_frames.append((sid, self_obj.storage, k, int(fc[k])))
                except Exception:
                    pass
    ordered_inner_to_outer: list[int] = []
    seen_ord: set[int] = set()
    for sid_s in reversed(stack_sids):
        if sid_s not in seen_ord:
            seen_ord.add(sid_s)
            ordered_inner_to_outer.append(sid_s)
    for grp in td_groups:
        for tf_g in reversed(grp):
            so_g = tf_g.f_locals.get("self")
            if so_g is not None and type(so_g).__name__ in ("_CachingTorchDispatchMode", "_CachedTorchDispatchMode") and hasattr(so_g, "storage"):
                sid_g = id(so_g.storage)
                if sid_g not in seen_ord:
                    seen_ord.add(sid_g)
                    ordered_inner_to_outer.append(sid_g)
    raw_caching: dict[int, tuple[Any, Any, int, tuple[tuple[Any, Any, int], ...]]] = {}
    for i, (sid, st_i, k_i, idx_i) in enumerate(p1_frames):
        if sid not in raw_caching:
            enclosing = tuple((st_j, k_j, idx_j) for (_sid_j, st_j, k_j, idx_j) in p1_frames[i + 1 :])
            raw_caching[sid] = (st_i, k_i, idx_i, enclosing)
    # Order both maps strictly from innermost-entered SAC mode -> outermost (#1857-2a, #1886-1):
    cached_slots: dict[int, tuple[Any, int]] = {
        sid: raw_cached[sid] for sid in ordered_inner_to_outer if sid in raw_cached
    }
    caching_slots: dict[int, tuple[Any, Any, int, tuple[tuple[Any, Any, int], ...]]] = {
        sid: raw_caching[sid] for sid in ordered_inner_to_outer if sid in raw_caching
    }
    return cached_slots, caching_slots, active_sids


def _gen9_is_enclosing_sac_consumed(
    enclosing: tuple[tuple[Any, Any, int], ...],
    pre_consumed: set[tuple[int, Any, int]] | None = None,
) -> bool:
    if not enclosing or _GEN9_SAC_CONSUMED_SENTINEL is None:
        return False
    for st_ab, k_ab, idx_ab in enclosing:
        if pre_consumed and (id(st_ab), k_ab, idx_ab) in pre_consumed:
            continue
        fs_ab = st_ab.get(k_ab) if isinstance(st_ab, dict) else None
        if isinstance(fs_ab, dict) and (fs_ab.get(idx_ab) is _GEN9_SAC_CONSUMED_SENTINEL):
            return True
    return False


def _gen9_snapshot_pre_consumed_links(rec: dict[str, Any]) -> set[tuple[int, Any, int]]:
    """Snapshot `(id(st), k, idx)` slots that were ALREADY `_CONSUMED` before this Pass-2 recomputation began (#1917-1)."""
    out: set[tuple[int, Any, int]] = set()
    if _GEN9_SAC_CONSUMED_SENTINEL is None:
        return out

    def _scan_enc(enc: Any) -> None:
        for st_ab, k_ab, idx_ab in enc or ():
            fs_ab = st_ab.get(k_ab) if isinstance(st_ab, dict) else None
            if isinstance(fs_ab, dict) and (fs_ab.get(idx_ab) is _GEN9_SAC_CONSUMED_SENTINEL):
                out.add((id(st_ab), k_ab, idx_ab))

    for lst in rec.get("items_links", {}).values():
        for enc in lst:
            _scan_enc(enc)
    for lst in rec.get("sac_plain_links", {}).values():
        for enc in lst:
            _scan_enc(enc)
    for idx_map in rec.get("sac_links", {}).values():
        if isinstance(idx_map, dict):
            for enc in idx_map.values():
                _scan_enc(enc)
    return out


def _gen9_sac_map_pass2_idx(
    rec: dict[str, Any],
    sid: int,
    k: Any,
    idx_pass2: int,
    pre_consumed: set[tuple[int, Any, int]] | None = None,
) -> int:
    """Map Pass-2 `SAC` dispatch counter `idx_pass2` back to Pass-1 `raw_idx` by skipping Pass-1 calls whose
    enclosing SAC mode / `MUST_SAVE` parent op already served from cache (`entry is _CONSUMED`) in Pass 2 (#1872-1b,c, #1884-3a)."""
    links_by_sk = rec.get("sac_links")
    if not isinstance(links_by_sk, dict) or _GEN9_SAC_CONSUMED_SENTINEL is None:
        return idx_pass2
    idx_map = links_by_sk.get((sid, k))
    if not idx_map or not any(idx_map.values()):
        return idx_pass2
    kept: list[int] = []
    for p1_idx in range(max(idx_map) + 1):
        if not _gen9_is_enclosing_sac_consumed(idx_map.get(p1_idx, ()), pre_consumed):
            kept.append(p1_idx)
    if 0 <= idx_pass2 < len(kept):
        return kept[idx_pass2]
    return idx_pass2


def _gen9_extract_sac_sids_recursive(obj: Any, depth: int = 0, seen: set[int] | None = None) -> set[int]:
    if obj is None or depth > 8 or type(obj) in weakref.ProxyTypes:
        return set()
    if isinstance(obj, (int, float, bool, str, bytes, torch.Tensor, nn.Module, type, types.ModuleType)):
        return set()
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return set()
    seen.add(oid)
    cls_o = type(obj)
    cls_n = cls_o.__name__
    if cls_n in ("_CachingTorchDispatchMode", "_CachedTorchDispatchMode") and hasattr(obj, "storage"):
        return {id(obj.storage)}
    out: set[int] = set()
    if isinstance(obj, (tuple, list, set, frozenset)):
        for x in obj:
            out.update(_gen9_extract_sac_sids_recursive(x, depth + 1, seen))
        return out
    if isinstance(obj, dict):
        for v in list(obj.values()):
            out.update(_gen9_extract_sac_sids_recursive(v, depth + 1, seen))
        if cls_o is dict:
            return out
    for cell in getattr(obj, "__closure__", None) or ():
        try:
            out.update(_gen9_extract_sac_sids_recursive(cell.cell_contents, depth + 1, seen))
        except ValueError:
            pass
    fn_attr = getattr(obj, "func", None)
    if fn_attr is not None:
        out.update(_gen9_extract_sac_sids_recursive(fn_attr, depth + 1, seen))
    gen_attr = getattr(obj, "gen", None)
    gf_attr = getattr(gen_attr, "gi_frame", None) if gen_attr is not None else None
    if gf_attr is not None:
        for lv in list(gf_attr.f_locals.values()):
            out.update(_gen9_extract_sac_sids_recursive(lv, depth + 1, seen))
    cbs = getattr(obj, "_exit_callbacks", None)
    if cbs:
        for item in list(cbs):
            cb = item[1] if isinstance(item, tuple) and len(item) >= 2 else item
            out.update(_gen9_extract_sac_sids_recursive(getattr(cb, "__self__", None), depth + 1, seen))
    # #1915-3: Also walk custom context-manager wrapper attributes (`__dict__` and `__slots__`, e.g. `WrapCM._inner`)!
    inst_d = getattr(obj, "__dict__", None)
    if isinstance(inst_d, dict):
        for av in list(inst_d.values()):
            out.update(_gen9_extract_sac_sids_recursive(av, depth + 1, seen))
    for base_c in cls_o.__mro__:
        sl = getattr(base_c, "__slots__", ())
        if isinstance(sl, str):
            sl = (sl,)
        for s_name in sl:
            if s_name in ("__dict__", "__weakref__"):
                continue
            try:
                sv = getattr(obj, s_name)
            except AttributeError:
                continue
            out.update(_gen9_extract_sac_sids_recursive(sv, depth + 1, seen))
    return out


def _gen9_extract_ckpt_frame_sac_sids(ckpt_frame: Any) -> set[int]:
    rfn = getattr(ckpt_frame, "recompute_fn", None)
    return _gen9_extract_sac_sids_recursive(rfn) if rfn is not None else set()


def _gen9_resolve_sac_sid_owners(stack: list[tuple[Any, bool, int]], target_sids: set[int]) -> dict[int, int]:
    """Map every active/dispatching SAC `sid` to its immediately enclosing checkpoint frame index `m_idx` (`0..K-1`, or `-1`),
    handling `context_fn` (incl. `WrapCM`) AND manual `with M_out:` blocks across nested checkpoints (#1904-3, #1905-1, #1915-3)."""
    owners: dict[int, int] = {}
    if not stack or not target_sids:
        return owners
    for j, (fr, _, _) in enumerate(stack):
        for sid in _gen9_extract_ckpt_frame_sac_sids(fr):
            owners[sid] = j
    rem = target_sids - set(owners)
    if not rem:
        return owners
    seen_ck_ids: set[int] = set()
    cur_j = len(stack) - 1
    top_fn = getattr(getattr(torch._C, "_autograd", None), "_top_saved_tensors_default_hooks", None)
    has_nr_hooks = callable(top_fn) and (top_fn(True) is not None)
    this_file = __file__
    f = sys._getframe(2)
    while f is not None and rem:
        code = f.f_code
        crossed = False
        if has_nr_hooks and _GEN9_CKPT_IMPL_CODE is not None and code is _GEN9_CKPT_IMPL_CODE:
            gen = f.f_locals.get("gen")
            gf = getattr(gen, "gi_frame", None) if gen is not None else None
            nf = gf.f_locals.get("new_frame") if gf is not None else None
            if nf is not None and type(nf).__name__ == "_CheckpointFrame" and id(nf) not in seen_ck_ids:
                seen_ck_ids.add(id(nf))
                crossed = True
        elif has_nr_hooks and code.co_name == "unpack_hook" and (not _GEN9_CKPT_MOD_FILE or code.co_filename == _GEN9_CKPT_MOD_FILE):
            uf = f.f_locals.get("frame")
            if uf is not None and type(uf).__name__ == "_CheckpointFrame" and id(uf) not in seen_ck_ids:
                seen_ck_ids.add(id(uf))
                crossed = True
        elif _GEN9_RE_FWD_CODE is not None and code is _GEN9_RE_FWD_CODE:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and bool(getattr(ctx, "next_functions", ())) and id(ctx) not in seen_ck_ids:
                seen_ck_ids.add(id(ctx))
                crossed = True
        elif _gen9_is_reentrant_bwd_recomputing(f):
            ctx = f.f_locals.get("ctx")
            if ctx is not None and id(ctx) not in seen_ck_ids:
                seen_ck_ids.add(id(ctx))
                crossed = True
        if crossed:
            cur_j -= 1
            f = f.f_back
            continue
        fn_norm = code.co_filename.replace("\\", "/")
        if code.co_filename != this_file and "/torch/" not in fn_norm and not fn_norm.endswith("/contextlib.py"):
            found_here: set[int] = set()
            for lv in list(f.f_locals.values()):
                found_here.update(_gen9_extract_sac_sids_recursive(lv, 0))
            for sid_f in found_here & rem:
                owners[sid_f] = cur_j
                rem.discard(sid_f)
        f = f.f_back
    return owners


def _gen9_filter_outer_sac_slots(
    caching_slots: dict[int, tuple[Any, Any, int, tuple[tuple[Any, Any, int], ...]]],
    active_sids: set[int],
    outer_sids: set[int],
) -> tuple[dict[int, tuple[Any, Any, int, tuple[tuple[Any, Any, int], ...]]], set[int]]:
    if not outer_sids:
        return caching_slots, active_sids
    filt_caching = {
        sid: (st_i, k_i, idx_i, tuple(e for e in enc if id(e[0]) not in outer_sids))
        for sid, (st_i, k_i, idx_i, enc) in caching_slots.items()
        if sid not in outer_sids
    }
    return filt_caching, (active_sids - outer_sids)


def _gen9_ensure_recompute_pre_snap_hook(frame: Any, rec: dict[str, Any]) -> None:
    """Wrap `frame.recompute_fn` / `ctx.run_function` once so `pre_consumed` is snapshotted at exact Pass-2 entry
    (BEFORE any inner `MUST_SAVE` cache hit executes during Pass 2; #1917-1, #1930-2)."""
    if rec.get("pre_hook_installed"):
        return
    for attr_fn in ("recompute_fn", "run_function"):
        orig_fn = getattr(frame, attr_fn, None)
        if callable(orig_fn):
            def _wrapped_recompute(*args: Any, _orig: Any = orig_fn, _rec: dict[str, Any] = rec, **kwargs: Any) -> Any:
                get_tid = getattr(torch._C, "_current_graph_task_id", None)
                gk = int(get_tid()) if callable(get_tid) else 0
                pmap: collections.OrderedDict[int, set[tuple[int, Any, int]]] = _rec.setdefault(
                    "pre_consumed", collections.OrderedDict()
                )
                if gk not in pmap:
                    pmap[gk] = _gen9_snapshot_pre_consumed_links(_rec)
                    while len(pmap) > 32:
                        pmap.popitem(last=False)
                return _orig(*args, **kwargs)

            try:
                setattr(frame, attr_fn, _wrapped_recompute)
                rec["pre_hook_installed"] = True
            except Exception:
                pass
            break


def _gen9_note_sac_pass1_links_only() -> None:
    """Record Pass-1 SAC enclosing links on no-op (`draw=False` / `record_ckpt=False`) invocations (#1884-3a, #1915-3)."""
    if torch.compiler.is_compiling() or _gen9_is_ckpt_recomputing():
        return
    stack = _gen9_ckpt_frame_stack()
    if not stack:
        return
    _, all_caching, all_sids = _gen9_find_sac_dispatch_slots()
    if not all_caching:
        return
    sid_owners = _gen9_resolve_sac_sid_owners(stack, all_sids | set(all_caching))
    for idx_s, (p_frame, is_rec, _) in enumerate(stack):
        if is_rec:
            continue
        other_sids = {sid for sid, own_j in sid_owners.items() if own_j != idx_s}
        p_caching, _ = _gen9_filter_outer_sac_slots(all_caching, all_sids, other_sids)
        if not p_caching:
            continue
        rec = _GEN9_CKPT_REPLAY.get(p_frame)
        if rec is None:
            rec = {
                "items": {},
                "items_links": {},
                "cursors": collections.OrderedDict(),
                "sac": {},
                "sac_plain": {},
                "sac_plain_links": {},
                "sac_links": {},
                "known_sids": set(),
                "sac_cursors": collections.OrderedDict(),
                "pre_consumed": collections.OrderedDict(),
            }
            _GEN9_CKPT_REPLAY[p_frame] = rec
        _gen9_ensure_recompute_pre_snap_hook(p_frame, rec)
        slinks = rec.setdefault("sac_links", {})
        for sid, (_st_i, k, raw_idx, enclosing) in p_caching.items():
            slinks.setdefault((sid, k), {}).setdefault(raw_idx, enclosing)


def _gen9_ckpt_push(
    frame: Any,
    tag: str,
    payload: Any,
    caching_slots: dict[int, tuple[Any, Any, int, tuple[tuple[Any, Any, int], ...]]] | None = None,
    active_sids: set[int] | None = None,
) -> None:
    rec = _GEN9_CKPT_REPLAY.get(frame)
    if rec is None:
        rec = {
            "items": {},
            "items_links": {},
            "cursors": collections.OrderedDict(),
            "sac": {},
            "sac_plain": {},
            "sac_plain_links": {},
            "sac_links": {},
            "known_sids": set(),
            "sac_cursors": collections.OrderedDict(),
            "pre_consumed": collections.OrderedDict(),
        }
        _GEN9_CKPT_REPLAY[frame] = rec
    _gen9_ensure_recompute_pre_snap_hook(frame, rec)
    all_sac_enc = (
        tuple((st_i, k_i, idx_i) for (_sid, (st_i, k_i, idx_i, _enc)) in caching_slots.items())
        if caching_slots
        else ()
    )
    rec["items"].setdefault(tag, []).append(payload)
    rec.setdefault("items_links", {}).setdefault(tag, []).append(all_sac_enc)
    if caching_slots:
        sac_map = rec.setdefault("sac", {})
        slinks = rec.setdefault("sac_links", {})
        known = rec.setdefault("known_sids", set())
        for sid, (_st_i, k, idx, enclosing) in caching_slots.items():
            known.add(sid)
            slinks.setdefault((sid, k), {}).setdefault(idx, enclosing)
            sac_map.setdefault((sid, tag, k, idx), []).append(payload)
    if active_sids:
        sac_plain = rec.setdefault("sac_plain", {})
        sac_plain_links = rec.setdefault("sac_plain_links", {})
        known = rec.setdefault("known_sids", set())
        for sid in active_sids:
            if not caching_slots or sid not in caching_slots:
                known.add(sid)
                sac_plain.setdefault((sid, tag), []).append(payload)
                sac_plain_links.setdefault((sid, tag), []).append(all_sac_enc)


def _gen9_ckpt_pop(
    frame: Any,
    tag: str,
    gid: int | None = None,
    cached_slots: dict[int, tuple[Any, int]] | None = None,
    active_sids: set[int] | None = None,
) -> Any | None:
    rec = _GEN9_CKPT_REPLAY.get(frame)
    if rec is None:
        return None
    if gid is None:
        get_tid = getattr(torch._C, "_current_graph_task_id", None)
        gid = int(get_tid()) if callable(get_tid) else 0
    gk = int(gid)
    pre_map: collections.OrderedDict[int, set[tuple[int, Any, int]]] = rec.setdefault(
        "pre_consumed", collections.OrderedDict()
    )
    pre_c = pre_map.get(gk) or set()
    sac_map = rec.get("sac")
    if cached_slots and isinstance(sac_map, dict):
        for sid, (k, idx) in cached_slots.items():
            eff_idx = _gen9_sac_map_pass2_idx(rec, sid, k, idx, pre_c)
            sac_key = (sid, tag, k, eff_idx)
            if sac_key in sac_map:
                s_items = sac_map[sac_key]
                if s_items:
                    scurs: collections.OrderedDict[int, dict[Any, int]] = rec.setdefault(
                        "sac_cursors", collections.OrderedDict()
                    )
                    per_sg = scurs.get(gk)
                    if per_sg is None:
                        per_sg = {}
                        scurs[gk] = per_sg
                    scurs.move_to_end(gk)
                    while len(scurs) > 32:
                        scurs.popitem(last=False)
                    s_sub = int(per_sg.get(sac_key, 0))
                    if s_sub < len(s_items):
                        per_sg[sac_key] = s_sub + 1
                        return s_items[s_sub]
                    return s_items[-1]
    known_sids: set[int] = rec.get("known_sids", set())
    if active_sids and known_sids:
        sac_plain = rec.get("sac_plain", {})
        sac_plain_links = rec.get("sac_plain_links", {})
        for sid in active_sids:
            if sid in known_sids and (not cached_slots or sid not in cached_slots):
                p_items = sac_plain.get((sid, tag))
                if not p_items:
                    return None
                p_links = sac_plain_links.get((sid, tag), ())
                cursors_sp: collections.OrderedDict[Any, dict[Any, int]] = rec["cursors"]
                per_g_sp = cursors_sp.get(gk)
                if per_g_sp is None:
                    per_g_sp = {}
                    cursors_sp[gk] = per_g_sp
                cursors_sp.move_to_end(gk)
                while len(cursors_sp) > 32:
                    cursors_sp.popitem(last=False)
                sp_key = ("__sac_plain__", sid, tag)
                p_idx = int(per_g_sp.get(sp_key, 0))
                while p_idx < len(p_items) and p_idx < len(p_links) and _gen9_is_enclosing_sac_consumed(p_links[p_idx], pre_c):
                    p_idx += 1
                if p_idx < len(p_items):
                    per_g_sp[sp_key] = p_idx + 1
                    return p_items[p_idx]
                return None
    items = rec["items"].get(tag)
    if not items:
        return None
    items_links = rec.get("items_links", {}).get(tag, ())
    cursors: collections.OrderedDict[int, dict[Any, int]] = rec["cursors"]
    per_gid = cursors.get(gk)
    if per_gid is None:
        per_gid = {}
        cursors[gk] = per_gid
    cursors.move_to_end(gk)
    while len(cursors) > 32:
        cursors.popitem(last=False)
    idx_f = int(per_gid.get(tag, 0))
    # #1884-3b: Advance past entries already served from cache by an inner `MUST_SAVE` SAC block!
    while idx_f < len(items) and idx_f < len(items_links) and _gen9_is_enclosing_sac_consumed(items_links[idx_f], pre_c):
        idx_f += 1
    if idx_f < len(items):
        per_gid[tag] = idx_f + 1
        return items[idx_f]
    return None


def _gen9_ckpt_replay_or_record(tag: str, build_fn: Any) -> tuple[Any, bool]:
    """Nested, reentrant, & SAC-mixed (`MUST_SAVE` + `MUST_RECOMPUTE`) checkpoint-safe replay (#1672-1, #1680-2, #1790-2b, #1825-1a, #1850-1, #1857-2a, #1884-3, #1915-3)."""
    stack = _gen9_ckpt_frame_stack()
    if not stack:
        return build_fn(), False
    all_cached, all_caching, all_sids = _gen9_find_sac_dispatch_slots()
    sid_owners = _gen9_resolve_sac_sid_owners(stack, all_sids | set(all_cached) | set(all_caching))
    recomp_idx = -1
    for i, (_fr, is_rec, _gid) in enumerate(stack):
        if is_rec:
            recomp_idx = i
    if recomp_idx >= 0:
        r_frame, _, r_gid = stack[recomp_idx]
        r_other_sids = {sid for sid, own_j in sid_owners.items() if own_j != recomp_idx}
        cached_slots = {sid: kv for sid, kv in all_cached.items() if sid not in r_other_sids} if r_other_sids else all_cached
        active_sids = (all_sids - r_other_sids) if r_other_sids else all_sids
        rep = _gen9_ckpt_pop(r_frame, tag, r_gid, cached_slots=cached_slots, active_sids=active_sids)
        if rep is not None:
            for idx_p in range(recomp_idx + 1, len(stack)):
                p_fr, is_rec, _ = stack[idx_p]
                if not is_rec:
                    other_sids = {sid for sid, own_j in sid_owners.items() if own_j != idx_p}
                    p_caching, p_sids = _gen9_filter_outer_sac_slots(all_caching, all_sids, other_sids)
                    _gen9_ckpt_push(p_fr, tag, rep, caching_slots=p_caching, active_sids=p_sids)
            return rep, True
    payload = build_fn()
    for idx_p, (p_fr, is_rec, _) in enumerate(stack):
        if not is_rec:
            other_sids = {sid for sid, own_j in sid_owners.items() if own_j != idx_p}
            p_caching, p_sids = _gen9_filter_outer_sac_slots(all_caching, all_sids, other_sids)
            _gen9_ckpt_push(p_fr, tag, payload, caching_slots=p_caching, active_sids=p_sids)
    return payload, False


def _gen9_draw_or_replay_col_seed(
    draw: bool,
    dev: torch.device,
    gpu_want: bool,
    *,
    tag: str = "rn_s2",
    gpu_seed_buf: torch.Tensor | None = None,
    record_ckpt: bool = True,
) -> tuple[int, torch.Tensor | None]:
    if not draw:
        if record_ckpt:
            _gen9_note_sac_pass1_links_only()
        return 0, None
    has_stack = bool(record_ckpt and _gen9_ckpt_frame_stack())

    def _build():
        seed = _gen9_next_sr_seed() & 0x7FFFFFFF
        buf = gpu_seed_buf if gpu_seed_buf is not None else (_gen9_up_gpu_sr_seed_buf(dev) if gpu_want else None)
        snap = buf.reshape(-1)[:1].clone() if (has_stack and gpu_want and buf is not None) else None
        return (seed, snap)

    if not record_ckpt:
        seed, snap = _build()
        return int(seed), snap
    (seed, snap), _ = _gen9_ckpt_replay_or_record(tag, _build)
    return int(seed), snap


def _gen9_register_sac_effect_op(op_overload: Any) -> None:
    _register_effectful_op(op_overload, _EffectType.ORDERED)


def _gen9_mark_fx_impure_recomputable(op_name: str) -> None:
    """Mark a `mutates_args=()` executor impure for FX DCE (`eliminate_dead_code`) while keeping it SAC-recomputable (#1790-1d)."""
    from torch.fx.node import _side_effectful_functions

    pkt = getattr(torch.ops.gb300_lab, op_name, None)
    if pkt is not None:
        _side_effectful_functions.add(pkt)
        ovl = getattr(pkt, "default", None)
        if ovl is not None:
            _side_effectful_functions.add(ovl)


# Per-`(UntypedStorage, view_key)` snapshot metadata & version caches (#1825-2a,b,c, #1857-1a,1b,1c, #1858-2):
_GEN9_SNAP_META: weakref.WeakKeyDictionary[
    Any, dict[tuple[int, tuple[int, ...], tuple[int, ...]], tuple[int, bool, dict[str, Any]]]
] = weakref.WeakKeyDictionary()
# Two distinct negative int32 trailer discriminators (impossible in non-negative IEEE-754 amax / zeroed ring slots, #1825-2c):
_GEN9_TRAILER_MAGIC_0: int = -0x29C6ACB2
_GEN9_TRAILER_MAGIC_5: int = -0x1597531F
_GEN9_RING_REG_SEQ = itertools.count(1)
_GEN9_LIVE_RING_IDS_BY_STORAGE: weakref.WeakKeyDictionary[
    Any, dict[tuple[int, tuple[int, ...], tuple[int, ...]], int]
] = weakref.WeakKeyDictionary()
_GEN9_LIVE_RING_SPEC_BY_ID: dict[int, Any] = {}
_GEN9_RING_ROT_EPOCH_BY_ID: dict[int, int] = {}
_GEN9_SNAP_ROW_COUNTS_CREATED: set[int] = set()
_GEN9_KNOWN_NON_SNAP_VER: weakref.WeakKeyDictionary[
    Any, dict[tuple[int, tuple[int, ...], tuple[int, ...]], int]
] = weakref.WeakKeyDictionary()
_GEN9_KNOWN_LIVE_RING_VIEWS: weakref.WeakKeyDictionary[
    Any, set[tuple[int, tuple[int, ...], tuple[int, ...]]]
] = weakref.WeakKeyDictionary()


def _gen9_tensor_view_key(t: torch.Tensor) -> tuple[int, tuple[int, ...], tuple[int, ...], bool, bool]:
    return (
        int(t.storage_offset()),
        tuple(int(s) for s in t.shape),
        tuple(int(s) for s in t.stride()),
        bool(t.is_neg()),
        bool(t.is_conj()),
    )


def _gen9_tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    if int(t.numel()) <= 0:
        off_b = int(t.storage_offset()) * int(t.element_size())
        return off_b, off_b
    lo = hi = int(t.storage_offset())
    for sz, st_i in zip(t.shape, t.stride()):
        sp = (int(sz) - 1) * int(st_i)
        if sp >= 0:
            hi += sp
        else:
            lo += sp
    esz = int(t.element_size())
    return lo * esz, (hi + 1) * esz


def _gen9_views_overlap(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    """True iff `a` and `b` share `UntypedStorage` AND have overlapping byte spans (#1857-1b)."""
    if a is None or b is None or not (_gen9_is_real_storage_tensor(a) and _gen9_is_real_storage_tensor(b)):
        return False
    if a.untyped_storage() is not b.untyped_storage():
        return False
    na = int(a.numel())
    nb = int(b.numel())
    if na <= 0 or nb <= 0:
        return False
    alo, ahi = _gen9_tensor_byte_span(a)
    blo, bhi = _gen9_tensor_byte_span(b)
    return max(alo, blo) < min(ahi, bhi)


def _gen9_note_live_ring_input(ring: torch.Tensor | None) -> None:
    if ring is not None and _gen9_is_real_storage_tensor(ring):
        st = ring.untyped_storage()
        vk = _gen9_tensor_view_key(ring)
        by_vk = _GEN9_SNAP_META.get(st)
        if by_vk is None or vk not in by_vk:
            vset = _GEN9_KNOWN_LIVE_RING_VIEWS.get(st)
            if vset is None:
                vset = set()
                _GEN9_KNOWN_LIVE_RING_VIEWS[st] = vset
            vset.add(vk)


def _gen9_cleanup_live_ring_ids(rids: list[int]) -> None:
    for r in rids:
        _GEN9_LIVE_RING_SPEC_BY_ID.pop(r, None)
        _GEN9_RING_ROT_EPOCH_BY_ID.pop(r, None)


def _gen9_is_real_storage_tensor(t: Any) -> bool:
    return (not torch.compiler.is_compiling()) and _is_native_gen9_tensor_type(t) and t.device.type != "meta"


def _gen9_invalidate_snap_meta_overlapping(t: torch.Tensor) -> None:
    """Clear any cached `_GEN9_SNAP_META` / `_GEN9_KNOWN_NON_SNAP_VER` entries overlapping `t` (#1880-1a, #1884-2)."""
    if type(t) is _Gen9SnapTensor:
        t = t.as_subclass(torch.Tensor)
    if not _gen9_is_real_storage_tensor(t):
        return
    st = t.untyped_storage()
    _GEN9_KNOWN_NON_SNAP_VER.pop(st, None)
    by_vk = _GEN9_SNAP_META.get(st)
    if not by_vk:
        return
    t_lo, t_hi = _gen9_tensor_byte_span(t)
    el_sz = int(t.element_size())
    dead_keys: list[Any] = []
    for vk2 in list(by_vk):
        off2, shp2, str2 = vk2[:3]
        if not shp2 or any(s <= 0 for s in shp2):
            lo2, hi2 = off2 * 4, off2 * 4
        else:
            min_e2 = off2
            max_e2 = off2
            for sz2, st2 in zip(shp2, str2):
                d2 = (sz2 - 1) * st2
                if d2 < 0:
                    min_e2 += d2
                else:
                    max_e2 += d2
            # Snapshot entries are `int32` (`4` bytes/elem); handle `el_sz` conservatively
            lo2 = min(min_e2 * 4, min_e2 * el_sz)
            hi2 = max((max_e2 + 1) * 4, (max_e2 + 1) * el_sz)
        if max(t_lo, lo2) < min(t_hi, hi2) or vk2 == _gen9_tensor_view_key(t):
            dead_keys.append(vk2)
    for dk in dead_keys:
        by_vk.pop(dk, None)


def _gen9_set_snap_meta(
    t: torch.Tensor,
    meta: dict[str, Any],
    *,
    from_trailer: bool = False,
    preserve_existing_vers: bool = False,
) -> None:
    if type(t) is _Gen9SnapTensor:
        t = t.as_subclass(torch.Tensor)
    if _gen9_is_real_storage_tensor(t) and (not t.is_neg()) and (not t.is_conj()):
        st = t.untyped_storage()
        vk = _gen9_tensor_view_key(t)
        vset = _GEN9_KNOWN_LIVE_RING_VIEWS.get(st)
        if vset is not None:
            vset.discard(vk)
        non_snap = _GEN9_KNOWN_NON_SNAP_VER.get(st)
        if non_snap is not None:
            non_snap.pop(vk, None)
        by_vk = _GEN9_SNAP_META.get(st)
        if by_vk is None:
            by_vk = {}
            _GEN9_SNAP_META[st] = by_vk
        ver_t = _gen9_safe_tensor_version(t)
        if preserve_existing_vers and vk in by_vk:
            prev_vers, prev_tr, _ = by_vk[vk]
            vers_set = set(prev_vers) if isinstance(prev_vers, set) else {int(prev_vers)}
            vers_set.add(ver_t)
            by_vk[vk] = (vers_set, bool(prev_tr or from_trailer), meta)
        else:
            by_vk[vk] = ({ver_t}, bool(from_trailer), meta)


def _gen9_register_live_ring_id(ring: torch.Tensor | None) -> int:
    """Register an immutable per-`(storage, offset, shape, stride)` live-ring view ID (#1825-2a, #1857-1b,1c)."""
    if ring is None or not _gen9_is_real_storage_tensor(ring):
        return 0
    st = ring.untyped_storage()
    view_key = _gen9_tensor_view_key(ring)
    smeta_vk = _GEN9_SNAP_META.get(st)
    if smeta_vk is None or view_key not in smeta_vk:
        vset = _GEN9_KNOWN_LIVE_RING_VIEWS.get(st)
        if vset is None:
            vset = set()
            _GEN9_KNOWN_LIVE_RING_VIEWS[st] = vset
        vset.add(view_key)
    by_view = _GEN9_LIVE_RING_IDS_BY_STORAGE.get(st)
    if by_view is None:
        by_view = {}
        _GEN9_LIVE_RING_IDS_BY_STORAGE[st] = by_view
        rids_holder: list[int] = []
        by_view[(-1, (), (), False, False)] = rids_holder  # type: ignore[assignment]
        weakref.finalize(st, _gen9_cleanup_live_ring_ids, rids_holder)
    rid = by_view.get(view_key)
    if rid is None:
        rid = next(_GEN9_RING_REG_SEQ)
        by_view[view_key] = rid
        _GEN9_LIVE_RING_SPEC_BY_ID[rid] = _gen9_make_live_ring_spec(ring)
        _GEN9_RING_ROT_EPOCH_BY_ID.setdefault(rid, 0)
        holder = by_view.get((-1, (), (), False, False))
        if isinstance(holder, list):
            holder.append(rid)
    else:
        # Refresh `base_ref` if previous wrapper was a temporary `.detach()` (#1857-1c)
        cur_spec = _GEN9_LIVE_RING_SPEC_BY_ID.get(rid)
        if cur_spec is None or cur_spec[0]() is None:
            _GEN9_LIVE_RING_SPEC_BY_ID[rid] = _gen9_make_live_ring_spec(ring)
    return int(rid)


def _gen9_read_trailer_row_words(t_plain: torch.Tensor, st: Any) -> tuple[int, int, int, int, int, int] | None:
    if (
        t_plain.ndim != 2
        or t_plain.dtype != torch.int32
        or int(t_plain.shape[1]) != 6
        or int(t_plain.shape[0]) < 2
        or t_plain.is_neg()
    ):
        return None
    if t_plain.device.type == "cpu":
        s0, s1 = int(t_plain.stride(0)), int(t_plain.stride(1))
        t_row = int(t_plain.shape[0]) - 1
        st_nb = int(st.nbytes())
        b_off = int(t_plain.storage_offset()) * 4
        if s0 >= 0 and s1 >= 0 and b_off + (t_row * s0 + 5 * s1 + 1) * 4 <= st_nb:
            b_ptr = int(t_plain.data_ptr())
            w0, w1, w2, w3, w4, w5 = (
                int(ctypes.c_int32.from_address(b_ptr + (t_row * s0 + j * s1) * 4).value) for j in range(6)
            )
            return (w0, w1, w2, w3, w4, w5)
        row = t_plain[-1].detach().tolist()
        return (int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4]), int(row[5]))
    if not _gen9_is_capturing(t_plain):
        row = t_plain[-1].detach().cpu().tolist()
        return (int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4]), int(row[5]))
    return None


def _gen9_get_snap_meta(t: torch.Tensor | None) -> dict[str, Any] | None:
    if t is None:
        return None
    if type(t) is _Gen9SnapTensor:
        t = t.as_subclass(torch.Tensor)
    if (not _gen9_is_real_storage_tensor(t)) or t.is_neg() or t.is_conj():
        return None
    st = t.untyped_storage()
    vk = _gen9_tensor_view_key(t)
    t_ver = _gen9_safe_tensor_version(t)
    t_inf = t.is_inference()
    by_vk = _GEN9_SNAP_META.get(st)
    if by_vk is not None:
        cached = by_vk.get(vk)
        if cached is not None:
            c_vers, from_tr, c_meta = cached
            is_mat = bool(from_tr or c_meta.get("trailer_materialized", False))
            has_tr = bool(c_meta.get("has_trailer", False))
            # #1922-1c: Re-verify trailer magic across version-less `.data` / `.set_(st, ...)` alias mutations!
            if (not _gen9_is_capturing(t)) and ((t.device.type == "cpu" and has_tr) or (is_mat and t.is_cuda)):
                tr_w = _gen9_read_trailer_row_words(t, st)
                tr_ok = (
                    tr_w is not None
                    and tr_w[0] == _GEN9_TRAILER_MAGIC_0
                    and tr_w[5] == _GEN9_TRAILER_MAGIC_5
                    and (
                        not is_mat
                        or (
                            bool((tr_w[4] >> 29) & 1)
                            and (tr_w[1] & 0x7FFFFFFF) == (int(c_meta.get("live_ring_id", 0)) & 0x7FFFFFFF)
                            and (tr_w[2] & 0x7FFFFFFF) == (int(c_meta.get("snap_rot_epoch", 0)) & 0x7FFFFFFF)
                        )
                    )
                )
                if not tr_ok:
                    by_vk.pop(vk, None)
                    cached = None
            if cached is not None:
                vers_ok = (t_ver in c_vers) if isinstance(c_vers, set) else (t_ver == c_vers)
                if (not t_inf) and vers_ok:
                    return c_meta
                if t_inf and (not is_mat):
                    return c_meta
            # `_version` changed (`slab[slot].copy_(snap_step_k)`) or inference slab view -> re-parse trailer (#1858-2)!
    live_vset = _GEN9_KNOWN_LIVE_RING_VIEWS.get(st)
    if live_vset is not None and vk in live_vset:
        return None
    # #1790-1c + #1825-2b,2c + #1857-1b + #1858-2 + #1880-1b: Recover snapshot metadata from negative trailer row per `(st, vk)`
    # across both contiguous and non-contiguous `int32` views while executing ZERO `.tolist()`/`.item()` GPU syncs on live rings!
    if (
        t.ndim == 2
        and t.dtype == torch.int32
        and int(t.shape[1]) == 6
        and int(t.shape[0]) >= 2
        and int(t.shape[0]) in _GEN9_SNAP_ROW_COUNTS_CREATED
        and (not t.is_neg())
    ):
        non_snap_vk = _GEN9_KNOWN_NON_SNAP_VER.get(st)
        if (not t_inf) and non_snap_vk is not None and non_snap_vk.get(vk) == t_ver:
            return None
        ring_tokens = getattr(_so_nv4m, "_RING_TOKENS", None)
        if isinstance(ring_tokens, dict) and int(t.data_ptr()) in ring_tokens:
            if not t_inf:
                if non_snap_vk is None:
                    non_snap_vk = {}
                    _GEN9_KNOWN_NON_SNAP_VER[st] = non_snap_vk
                non_snap_vk[vk] = t_ver
            return None
        tr_words = _gen9_read_trailer_row_words(t, st)
        if tr_words is None:
            return None
        w0, w1, w2, w3, w4, w5 = tr_words
        if w0 == _GEN9_TRAILER_MAGIC_0 and w5 == _GEN9_TRAILER_MAGIC_5 and bool((w4 >> 29) & 1):
            rid = w1 & 0x7FFFFFFF
            snap_rot_ep = w2 & 0x7FFFFFFF
            smask = (w3 & 0x7FFFFFFF) | ((w4 & 0x1FFFFFFF) << 31)
            is_bwd = bool((w4 >> 30) & 1)
            spec = _GEN9_LIVE_RING_SPEC_BY_ID.get(rid) if rid > 0 else None
            cur_ep = (_GEN9_RING_ROT_EPOCH_BY_ID.get(rid, 0) & 0x7FFFFFFF) if rid > 0 else -1
            already_rot = bool(rid > 0 and cur_ep != snap_rot_ep)
            rec_meta: dict[str, Any] = {
                "live_ring_spec": spec,
                "live_ring_id": int(rid),
                "snap_rot_epoch": int(snap_rot_ep),
                "rot_done": already_rot,
                "is_bwd_snap": is_bwd,
                "has_trailer": True,
                "trailer_materialized": True,
                "snap_seeded_mask": int(smask),
                "snap_ring_ver": -1,
                "n_sites": int(t.shape[0]) - 1,
                "shared_state": None,
            }
            _gen9_set_snap_meta(t, rec_meta, from_trailer=True)
            return rec_meta
        if not t_inf:
            if non_snap_vk is None:
                non_snap_vk = {}
                _GEN9_KNOWN_NON_SNAP_VER[st] = non_snap_vk
            non_snap_vk[vk] = t_ver
    return None


def _gen9_strip_ring_trailer(t: torch.Tensor) -> torch.Tensor:
    t_plain = t.as_subclass(torch.Tensor) if type(t) is _Gen9SnapTensor else t
    meta = _gen9_get_snap_meta(t_plain)
    if meta is not None and bool(meta.get("has_trailer", False)) and int(t_plain.shape[0]) >= 2:
        n_s = int(meta.get("n_sites", int(t_plain.shape[0]) - 1))
        n_s = max(1, min(n_s, int(t_plain.shape[0]) - 1))
        return t_plain[:n_s]
    return t_plain


def _gen9_make_live_ring_spec(
    ring: torch.Tensor,
) -> tuple[Any, Any, torch.device, torch.dtype, int, tuple[int, ...], tuple[int, ...]] | None:
    if not _gen9_is_real_storage_tensor(ring):
        return None
    base = ring._base if ring._base is not None else ring
    st = ring.untyped_storage()
    return (
        weakref.ref(base),
        weakref.ref(st),
        ring.device,
        ring.dtype,
        int(ring.storage_offset()),
        tuple(int(s) for s in ring.shape),
        tuple(int(s) for s in ring.stride()),
    )


def _gen9_lookup_live_ring_spec(spec: Any) -> torch.Tensor | None:
    if spec is None:
        return None
    base_ref, st_ref, dev, dt, offset, shape, stride = spec
    base = base_ref()
    if base is not None:
        if offset == int(base.storage_offset()) and tuple(base.shape) == shape and tuple(base.stride()) == stride:
            return base
        with torch.inference_mode(False):
            return base.as_strided(shape, stride, offset)
    # #1857-1c: `ring.detach()` creates a shallow wrapper (`_base is None`) that may die while the caller's
    # backing `UntypedStorage` is still alive; reconstruct a live view directly over `st`!
    st = st_ref()
    if st is None:
        return None
    with torch.inference_mode(False):
        dev_ctx = torch.cuda.device(dev) if (dev.type == "cuda" and torch.cuda.is_available()) else contextlib.nullcontext()
        with dev_ctx:
            return torch.empty((0,), dtype=dt, device=dev).set_(st, offset, shape, stride)


def _gen9_resolve_live_ring(ring_or_snap: torch.Tensor) -> torch.Tensor | None:
    """Resolve a snapshot tensor (`ring_bwd` / `rot_snap`) back to its live `amax_ring` (or `None` if live ring was GC'd)."""
    meta = _gen9_get_snap_meta(ring_or_snap)
    if meta is not None and "live_ring_spec" in meta:
        return _gen9_lookup_live_ring_spec(meta["live_ring_spec"])
    return ring_or_snap


def _gen9_make_host_seed_buf(seed_val: int, dev: torch.device) -> torch.Tensor:
    sv = int(seed_val) & 0x7FFFFFFF
    with torch.inference_mode(False):
        if dev.type == "cuda" and (not torch.compiler.is_compiling()) and _gen9_has_valid_real_cuda_ordinal(dev) and torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is None:
            with torch.cuda.device(dev):
                t = torch.full((1,), sv, device=dev, dtype=torch.int32)
        else:
            t = torch.full((1,), sv, device=dev, dtype=torch.int32)
    _gen9_set_snap_meta(t, {"host_seed": sv})
    return t


def _gen9_extract_eff_seed_int(eff_seed_buf: torch.Tensor | None, active: bool) -> int:
    """Extract scalar `int` SR seed for legacy (`sr_seed_ptr`-less) kernels without GPU `.item()` sync (#1733-5)."""
    if not active or eff_seed_buf is None:
        return 0
    meta = _gen9_get_snap_meta(eff_seed_buf)
    if meta is not None and "host_seed" in meta:
        return int(meta["host_seed"]) & 0x7FFFFFFF
    if eff_seed_buf.device.type == "cpu" and _gen9_is_real_storage_tensor(eff_seed_buf):
        return int(eff_seed_buf.reshape(-1)[0].item()) & 0x7FFFFFFF
    if (not _gen9_is_real_storage_tensor(eff_seed_buf)) or _gen9_is_capturing(eff_seed_buf):
        return 0
    return int(eff_seed_buf.reshape(-1)[0].item()) & 0x7FFFFFFF


def _gen9_draw_eff_sr_seed_impl(
    gpu_seed_buf: torch.Tensor,
    draw: bool,
    use_gpu_seed_eager: bool = False,
    *,
    record_ckpt: bool = True,
) -> torch.Tensor:
    dev = gpu_seed_buf.device
    with torch.inference_mode(False):
        if not draw:
            if record_ckpt:
                _gen9_note_sac_pass1_links_only()
            if dev.type == "cuda":
                with torch.cuda.device(dev):
                    z = torch.bitwise_and(gpu_seed_buf.reshape(-1)[:1], 0)
            else:
                z = torch.zeros((1,), device=dev, dtype=torch.int32)
            _gen9_set_snap_meta(z, {"host_seed": 0})
            return z
        use_gpu = bool(
            callable(getattr(_so_nv4m, "_get_gpu_sr_seed_buf", None))
            and dev.type == "cuda"
            and (use_gpu_seed_eager or _gen9_is_capturing(dev))
        )
        seed, snap = _gen9_draw_or_replay_col_seed(
            True, dev, use_gpu, tag="eff_sr", gpu_seed_buf=gpu_seed_buf, record_ckpt=record_ckpt
        )
        src = snap if snap is not None else (gpu_seed_buf.reshape(-1)[:1] if use_gpu else None)
        if src is not None:
            if dev.type == "cuda":
                with torch.cuda.device(dev):
                    out = torch.bitwise_and(torch.bitwise_xor(src, int(seed)), 0x7FFFFFFF)
            else:
                out = torch.bitwise_and(torch.bitwise_xor(src, int(seed)), 0x7FFFFFFF)
            _gen9_set_snap_meta(out, {"host_seed": int(seed) & 0x7FFFFFFF})
            return out
        return _gen9_make_host_seed_buf(int(seed), dev)


@torch.library.custom_op(
    "gb300_lab::gen9_draw_eff_sr_seed_v1",
    mutates_args=(),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _gen9_draw_eff_sr_seed_v1(
    gpu_seed_buf: torch.Tensor,
    draw: bool,
    use_gpu_seed_eager: bool = False,
) -> torch.Tensor:
    """Draw/replay an `int32[1]` effective SR seed tensor from explicit `gpu_seed_buf` (#1617-7)."""
    if gpu_seed_buf.dtype != torch.int32 or gpu_seed_buf.numel() < 1:
        raise ValueError(f"Expected int32[>=1] gpu_seed_buf, got {gpu_seed_buf.dtype} {tuple(gpu_seed_buf.shape)}")
    return _gen9_draw_eff_sr_seed_impl(gpu_seed_buf, bool(draw), bool(use_gpu_seed_eager))


@_gen9_draw_eff_sr_seed_v1.register_fake
def _(gpu_seed_buf: torch.Tensor, draw: bool, use_gpu_seed_eager: bool = False) -> torch.Tensor:
    if gpu_seed_buf.dtype != torch.int32 or gpu_seed_buf.numel() < 1:
        raise ValueError(f"Expected int32[>=1] gpu_seed_buf, got {gpu_seed_buf.dtype} {tuple(gpu_seed_buf.shape)}")
    return torch.empty((1,), device=gpu_seed_buf.device, dtype=torch.int32)


_gen9_register_sac_effect_op(torch.ops.gb300_lab.gen9_draw_eff_sr_seed_v1.default)


@torch.library.custom_op(
    "gb300_lab::gen9_draw_eff_sr_seed_dev_v1",
    mutates_args=(),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _gen9_draw_eff_sr_seed_dev_v1(
    ref: torch.Tensor,
    draw: bool,
    use_gpu_seed_eager: bool = False,
) -> torch.Tensor:
    """Device-resolved `_EffectType.ORDERED` SR seed draw: resolves & sanitizes the persistent device seed buffer at
    runtime (never baking ephemeral `zeros` during cold `torch.compile` and never saving mutable `sbuf` in autograd,
    #1672-2a, #1672-2b, #1675)."""
    sbuf = _gen9_sr_seed_buf_for_tensor(ref)
    return _gen9_draw_eff_sr_seed_impl(sbuf, bool(draw), bool(use_gpu_seed_eager))


@_gen9_draw_eff_sr_seed_dev_v1.register_fake
def _(ref: torch.Tensor, draw: bool, use_gpu_seed_eager: bool = False) -> torch.Tensor:
    return torch.empty((1,), device=ref.device, dtype=torch.int32)


_gen9_register_sac_effect_op(torch.ops.gb300_lab.gen9_draw_eff_sr_seed_dev_v1.default)


def _gen9_fwd_col_sr(use_bwd_sr: bool) -> bool:
    """Mirror upstream ``bb0530a`` CroissAttn Gap #1: SR on the forward-saved (backward-consumed) column operands
    whenever ``use_bwd_sr`` (``_fwd_col_sr``; honours ``set_nvfp4_fwd_col_sr`` / env).  Older upstream -> False."""
    f = getattr(_so_nv4m, "_fwd_col_sr", None)
    return bool(f(bool(use_bwd_sr))) if callable(f) else False


def _gen9_sr_col_kw(sr_col: bool) -> dict[str, Any]:
    """``use_sr_col`` kwarg for upstream quantizers -- passed only when on (older upstream lacks the parameter)."""
    return {"use_sr_col": True} if sr_col else {}


def _gen9_occupancy_kw(num_warps: int, any_sr: bool, x_dtype: torch.dtype | None = None) -> dict[str, Any]:
    # #1541 + #1787-3: Under Triton 3.9's exact `make_cubin` flags (`ptxas-blackwell -lineinfo -v --regAllocOptLevel=2`),
    # `.maxnreg 168` spills 16/16 B on `bf16` delayed-amax RHT (`4/4 B` on `fp32` / non-delayed) and 12/12 B on `fp16`,
    # whereas omitting `maxnreg` on `bf16`/`fp16` compiles to `0/0 B` spills AND `<= 168` registers (3 blocks/SM occupancy),
    # and `.maxnreg 255` on 4-warp RTN `fp32` eliminates `ptxas` `-O3` self-capping `4/4 B` spills on `r0c1`!
    if num_warps == 4 and (not any_sr) and x_dtype == torch.float32:
        return {"maxnreg": 255}
    return {}


_GEN9_RING_SEEDED_VER: dict[tuple[int, int], int] = {}
_GEN9_RING_CHECKED_VER: dict[tuple[int, int], tuple[int, bool]] = {}


def _gen9_safe_tensor_version(t: torch.Tensor) -> int:
    return 0 if t.is_inference() else int(t._version)


def _gen9_mark_ring_site_seeded(amax_ring: torch.Tensor, site_idx: int) -> None:
    if not _gen9_is_real_storage_tensor(amax_ring):
        return
    s_idx = int(site_idx)
    _so_nv4m._mark_ring_site_seeded(amax_ring, s_idx)
    if (not torch.compiler.is_compiling()) and (type(amax_ring) is torch.Tensor):
        ptr = int(amax_ring.data_ptr())
        ver = _gen9_safe_tensor_version(amax_ring)
        _GEN9_RING_SEEDED_VER[(ptr, s_idx)] = ver
        _GEN9_RING_CHECKED_VER[(ptr, s_idx)] = (ver, True)
        if len(_GEN9_RING_SEEDED_VER) > 8192:
            _GEN9_RING_SEEDED_VER.pop(next(iter(_GEN9_RING_SEEDED_VER)))
        if len(_GEN9_RING_CHECKED_VER) > 8192:
            _GEN9_RING_CHECKED_VER.pop(next(iter(_GEN9_RING_CHECKED_VER)))


def _gen9_unmark_ring_site_seeded(amax_ring: torch.Tensor, site_idx: int) -> None:
    if not _gen9_is_real_storage_tensor(amax_ring):
        return
    s_idx = int(site_idx)
    mask_dict = getattr(_so_nv4m, "_RING_SEEDED_MASK", None)
    if (not torch.compiler.is_compiling()) and (type(amax_ring) is torch.Tensor):
        ptr = int(amax_ring.data_ptr())
        _GEN9_RING_SEEDED_VER.pop((ptr, s_idx), None)
        _GEN9_RING_CHECKED_VER.pop((ptr, s_idx), None)
        if isinstance(mask_dict, dict):
            cur_m = int(mask_dict.get(ptr, 0))
            if cur_m & (1 << s_idx):
                nxt_m = cur_m & ~(1 << s_idx)
                if nxt_m:
                    mask_dict[ptr] = nxt_m
                else:
                    mask_dict.pop(ptr, None)


def _gen9_is_ring_site_seeded_runtime(amax_ring: torch.Tensor, site_idx: int) -> bool:
    """Reconcile upstream `_RING_SEEDED_MASK` with in-tensor `amax_ring[site_idx, 4] > 0` across AOT functionalization,
    slice-view `ring[:].zero_()`, and compiled `reset_nvfp4_amax_ring` with ZERO GPU->host syncs on cold or steady-state
    CUDA steps (#1617-7, #1672-3a, #1733-2, #1825-2c, #1857-3c)."""
    if not _gen9_is_real_storage_tensor(amax_ring):
        return False
    s_idx = int(site_idx)
    mask_hit = bool(_so_nv4m._is_ring_site_seeded(amax_ring, s_idx))
    if torch.compiler.is_compiling() or (type(amax_ring) is not torch.Tensor) or _gen9_is_capturing(amax_ring):
        return mask_hit
    if amax_ring.device.type == "cpu" and amax_ring.is_contiguous() and (not amax_ring.is_neg()):
        arr = (ctypes.c_int32 * int(amax_ring.numel())).from_address(int(amax_ring.data_ptr()))
        has_pos = int(arr[s_idx * 6 + 4]) > 0
        if has_pos:
            _gen9_mark_ring_site_seeded(amax_ring, s_idx)
            return True
        if mask_hit:
            _gen9_unmark_ring_site_seeded(amax_ring, s_idx)
        return False
    ptr = int(amax_ring.data_ptr())
    is_inf = amax_ring.is_inference()
    ver = _gen9_safe_tensor_version(amax_ring)
    if mask_hit and amax_ring.is_cuda and (not is_inf) and _GEN9_RING_SEEDED_VER.get((ptr, s_idx)) == ver:
        return True
    if (not mask_hit) and amax_ring.is_cuda and (not is_inf):
        if ver == 0:
            return False
        chk = _GEN9_RING_CHECKED_VER.get((ptr, s_idx))
        if chk is not None and chk[0] == ver:
            return bool(chk[1])
    has_pos = int(amax_ring[s_idx, 4].item()) > 0
    if not is_inf:
        _GEN9_RING_CHECKED_VER[(ptr, s_idx)] = (ver, has_pos)
        if len(_GEN9_RING_CHECKED_VER) > 8192:
            _GEN9_RING_CHECKED_VER.pop(next(iter(_GEN9_RING_CHECKED_VER)))
    if has_pos:
        _gen9_mark_ring_site_seeded(amax_ring, s_idx)
        return True
    if mask_hit:
        _gen9_unmark_ring_site_seeded(amax_ring, s_idx)
    return False


def _gen9_safe_is_ring_site_seeded(amax_ring: torch.Tensor, site_idx: int) -> bool:
    if torch.compiler.is_compiling() or not _gen9_is_real_storage_tensor(amax_ring):
        return False
    # #1858-1: Backward snapshots (`is_bwd_snap == True`) MUST consult their frozen Pass-1 `snap_seeded_mask`
    # even while `live_r` is alive (preventing `retain_graph=True` / 2-fwd shared-ring `SharedQKV` `DQKV` flip)!
    bmeta = _gen9_get_snap_meta(amax_ring)
    if bmeta is not None and bool(bmeta.get("is_bwd_snap", False)) and "snap_seeded_mask" in bmeta:
        return bool(int(bmeta["snap_seeded_mask"]) & (1 << int(site_idx)))
    live_r = _gen9_resolve_live_ring(amax_ring)
    if live_r is None:
        if bmeta is not None and "snap_seeded_mask" in bmeta:
            return bool(int(bmeta["snap_seeded_mask"]) & (1 << int(site_idx)))
        return False
    return _gen9_is_ring_site_seeded_runtime(live_r, int(site_idx))


def _gen9_validate_amax_ring(
    amax_ring: torch.Tensor,
    *,
    ref_device: torch.device | None = None,
    site_idx: int | None = None,
    min_sites: int = 1,
) -> int:
    if not isinstance(amax_ring, torch.Tensor):
        raise ValueError(f"Expected Tensor amax_ring, got {type(amax_ring)}")
    if amax_ring.ndim != 2 or int(amax_ring.shape[1]) != 6 or amax_ring.dtype != torch.int32:
        raise ValueError(
            f"Expected amax_ring [N_SITES, 6] int32, got {tuple(amax_ring.shape)} {amax_ring.dtype}"
        )
    if not amax_ring.is_contiguous():
        raise ValueError("amax_ring must be contiguous")
    n_sites = int(amax_ring.shape[0])
    if n_sites < int(min_sites):
        raise ValueError(f"Expected amax_ring.shape[0] >= {min_sites}, got {n_sites}")
    if ref_device is not None and amax_ring.device != ref_device:
        raise ValueError(f"amax_ring device {amax_ring.device} != operand device {ref_device}")
    if site_idx is not None:
        s_idx = int(site_idx)
        if s_idx < 0 or s_idx >= n_sites:
            raise ValueError(f"site_idx={s_idx} out of range for amax_ring.shape[0]={n_sites}")
    return n_sites


def _gen9_validate_rmsnorm_args(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    has_residual: bool,
    *,
    req_d_mult: int = 64,
) -> tuple[Any, int]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    R = x.shape[0]
    D = int(x.shape[1])
    if D <= 0 or (D % int(req_d_mult) != 0):
        raise ValueError(f"Expected D > 0 and D % {req_d_mult} == 0, got D={D}")
    if weight.ndim != 1 or int(weight.shape[0]) != D or weight.device != x.device:
        raise ValueError(f"Expected 1D weight ({D},) on {x.device}, got {tuple(weight.shape)} on {weight.device}")
    if has_residual and (residual.shape != x.shape or residual.device != x.device):
        raise ValueError(f"residual {tuple(residual.shape)}@{residual.device} != x {tuple(x.shape)}@{x.device}")
    return R, D


def _gen9_validate_nvfp4_quant_args(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    need_row: bool,
    need_col: bool,
) -> tuple[Any, int, int]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    fm = int(fuse_mode)
    if fm not in (0, 1, 2):
        raise ValueError(f"Expected fuse_mode in (0, 1, 2), got {fm}")
    if fm == 2 and (da.shape != x.shape or da.device != x.device):
        raise ValueError(f"da {tuple(da.shape)}@{da.device} != x {tuple(x.shape)}@{x.device} for fuse_mode=2")
    R = x.shape[0]
    C = int(x.shape[1])
    if need_row and (C % 64 != 0):
        raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C}")
    if need_col and (C % 16 != 0):
        raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C}")
    return R, C, fm


if _HAS_TRITON:

    @triton.jit
    def _gen9_advance_gpu_sr_seed_kernel(sr_seed_ptr):
        """1-CTA CUDA-graph-safe LCG advance of the per-device GPU SR seed (matches upstream b6a1e0c)."""
        s_u32 = tl.load(sr_seed_ptr).to(tl.uint32)
        s_nxt = ((s_u32 * tl.full((), 1664525, tl.uint32)) + tl.full((), 1013904223, tl.uint32)) & tl.full(
            (), 0x7FFFFFFF, tl.uint32
        )
        tl.store(sr_seed_ptr, s_nxt.to(tl.int32))

    @triton.jit(do_not_specialize=("n_sites",))
    def _gen9_rotate_ring_any_sites_kernel(
        ring_ptr,
        sr_seed_ptr,
        n_sites,
        BLOCK_S: tl.constexpr,
        ADVANCE_SR_SEED: tl.constexpr,
    ):
        """1-CTA ring rotator supporting ANY `n_sites >= 1` (incl. non-pow2 `3`/`6`) + optional `sr_seed_ptr` LCG (#1857-3a)."""
        s = tl.arange(0, BLOCK_S)
        smask = s < n_sites
        base = s.to(tl.int64) * 6
        h0 = tl.load(ring_ptr + base + 0, mask=smask, other=0)
        h1 = tl.load(ring_ptr + base + 1, mask=smask, other=0)
        h2 = tl.load(ring_ptr + base + 2, mask=smask, other=0)
        h3 = tl.load(ring_ptr + base + 3, mask=smask, other=0)
        nxt = tl.load(ring_ptr + base + 5, mask=smask, other=0)

        has_nxt = nxt > 0
        is_init = h0 == 0
        nh0 = tl.where(has_nxt, nxt, h0)
        nh1 = tl.where(has_nxt, tl.where(is_init, nxt, h0), h1)
        nh2 = tl.where(has_nxt, tl.where(is_init, nxt, h1), h2)
        nh3 = tl.where(has_nxt, tl.where(is_init, nxt, h2), h3)
        cur = tl.maximum(tl.maximum(nh0, nh1), tl.maximum(nh2, nh3))

        tl.store(ring_ptr + base + 0, nh0, mask=smask)
        tl.store(ring_ptr + base + 1, nh1, mask=smask)
        tl.store(ring_ptr + base + 2, nh2, mask=smask)
        tl.store(ring_ptr + base + 3, nh3, mask=smask)
        tl.store(ring_ptr + base + 4, cur, mask=smask)
        tl.store(ring_ptr + base + 5, tl.zeros([BLOCK_S], dtype=tl.int32), mask=smask)
        if ADVANCE_SR_SEED:
            sr_u32 = tl.load(sr_seed_ptr).to(tl.uint32)
            sr_nxt = ((sr_u32 * tl.full((), 1664525, tl.uint32)) + tl.full((), 1013904223, tl.uint32)) & tl.full(
                (), 0x7FFFFFFF, tl.uint32
            )
            tl.store(sr_seed_ptr, sr_nxt.to(tl.int32))

    @triton.jit(do_not_specialize=("site_idx", "s0", "s1", "s2"))
    def _gen9_ring_ops_kernel(
        ring_ptr,
        aux_ptr,
        site_idx,
        s0,
        s1,
        s2,
        OP_MODE: tl.constexpr,
    ):
        """1-CTA version-free `amax_ring` update (#1825-1c,2e, #1830-2b, #1857-2c):
        - `OP_MODE=0`: zero `ring[site_idx, 5]`
        - `OP_MODE=1`: seed `0..4` if unseeded (`cur4 <= 0`); else accumulate `v` into `slot 5` via `atomic_max` (#1857-2c)
        - `OP_MODE=2`: seed packed `dst` iff `cur4 <= 0` AND all 3 source sites (`s0, s1, s2`) have positive `slot4 > 0`
        - `OP_MODE=3`: merge scratch `aux_ptr[site_idx, 5]` into `ring[site_idx, 5]` via `atomic_max`
        """
        offs = tl.arange(0, 8)
        m5 = offs < 5
        m6 = offs < 6
        base = tl.full((), site_idx, tl.int64) * 6
        if OP_MODE == 0:
            tl.store(ring_ptr + base + 5, 0)
        elif OP_MODE == 1:
            v = tl.maximum(tl.load(aux_ptr), 1)
            cur4 = tl.load(ring_ptr + base + 4)
            if cur4 <= 0:
                tl.store(ring_ptr + base + offs, tl.where(m5, v, 0), mask=m6)
            else:
                cur5 = tl.load(ring_ptr + base + 5)
                tl.atomic_max(ring_ptr + base + 5, v, mask=v > cur5)
        elif OP_MODE == 2:
            cur4 = tl.load(ring_ptr + base + 4)
            b0 = tl.full((), s0, tl.int64) * 6
            b1 = tl.full((), s1, tl.int64) * 6
            b2 = tl.full((), s2, tl.int64) * 6
            ok0 = tl.load(ring_ptr + b0 + 4) > 0
            ok1 = tl.load(ring_ptr + b1 + 4) > 0
            ok2 = tl.load(ring_ptr + b2 + 4) > 0
            if (cur4 <= 0) & ok0 & ok1 & ok2:
                v0 = tl.load(ring_ptr + b0 + offs, mask=m5, other=0)
                v1 = tl.load(ring_ptr + b1 + offs, mask=m5, other=0)
                v2 = tl.load(ring_ptr + b2 + offs, mask=m5, other=0)
                vmax = tl.maximum(tl.maximum(tl.maximum(v0, v1), v2), 1)
                tl.store(ring_ptr + base + offs, tl.where(m5, vmax, 0), mask=m6)
        else:
            v5 = tl.load(aux_ptr + base + 5)
            cur5 = tl.load(ring_ptr + base + 5)
            tl.atomic_max(ring_ptr + base + 5, v5, mask=v5 > cur5)

    @triton.jit(do_not_specialize=("live_site", "exact_over_headroom"))
    def _gen9_cg_delayed_helper_kernel(
        slot_src_ptr,
        live_ring_ptr,
        exact_amax_ptr,
        eff_amax_ptr,
        was_cold_ptr,
        cg_nxt_ptr,
        live_site,
        exact_over_headroom,
        WRITE_LIVE: tl.constexpr,
        PHASE: tl.constexpr,
    ):
        """1-CTA dynamic cold->warm CUDA-graph selector/committer using private `cg_nxt_ptr` (#1825-2e, #1857-2c,3c):
        - `PHASE=0`: zero private `cg_nxt_ptr[0]`; if `slot_src_ptr[0] > 0`, use warm delayed `slot4`, else scale exact amax.
        - `PHASE=1`: merge private `cg_nxt_ptr[0]` into `live_ring`: seed `0..4` if unseeded, else `atomic_max` into `slot 5`."""
        offs = tl.arange(0, 8)
        m5 = offs < 5
        m6 = offs < 6
        lbase = tl.full((), live_site, tl.int64) * 6
        if PHASE == 0:
            tl.store(cg_nxt_ptr, 0)
            cur4 = tl.load(slot_src_ptr)
            if cur4 > 0:
                tl.store(eff_amax_ptr, cur4)
                tl.store(was_cold_ptr, 0)
            else:
                ex_f = tl.cast(tl.load(exact_amax_ptr), tl.float32, bitcast=True)
                scaled_f = tl.maximum(ex_f * exact_over_headroom, 1e-12)
                tl.store(eff_amax_ptr, tl.cast(scaled_f, tl.int32, bitcast=True))
                tl.store(was_cold_ptr, 1)
        else:
            if WRITE_LIVE:
                wc = tl.load(was_cold_ptr)
                v_raw = tl.load(cg_nxt_ptr)
                if wc == 0:
                    cur5 = tl.load(live_ring_ptr + lbase + 5)
                    tl.atomic_max(live_ring_ptr + lbase + 5, v_raw, mask=v_raw > cur5)
                else:
                    v = tl.maximum(v_raw, 1)
                    lcur4 = tl.load(live_ring_ptr + lbase + 4)
                    if lcur4 <= 0:
                        tl.store(live_ring_ptr + lbase + offs, tl.where(m5, v, 0), mask=m6)
                    else:
                        cur5 = tl.load(live_ring_ptr + lbase + 5)
                        tl.atomic_max(live_ring_ptr + lbase + 5, v, mask=v > cur5)

    @triton.jit(do_not_specialize=("row_idx", "w0", "w1", "w2", "w3", "w4", "w5"))
    def _gen9_write_trailer_kernel(snap_ptr, row_idx, w0, w1, w2, w3, w4, w5):
        """1-CTA capture-safe trailer writer (zero H2D sync inside CUDA graph capture, #1825-2e)."""
        base = tl.full((), row_idx, tl.int64) * 6
        tl.store(snap_ptr + base + 0, w0)
        tl.store(snap_ptr + base + 1, w1)
        tl.store(snap_ptr + base + 2, w2)
        tl.store(snap_ptr + base + 3, w3)
        tl.store(snap_ptr + base + 4, w4)
        tl.store(snap_ptr + base + 5, w5)

else:  # pragma: no cover
    _gen9_advance_gpu_sr_seed_kernel = None  # type: ignore[assignment]
    _gen9_rotate_ring_any_sites_kernel = None  # type: ignore[assignment]
    _gen9_ring_ops_kernel = None  # type: ignore[assignment]
    _gen9_cg_delayed_helper_kernel = None  # type: ignore[assignment]
    _gen9_write_trailer_kernel = None  # type: ignore[assignment]


def _gen9_cpu_ring_arr(amax_ring: torch.Tensor) -> Any:
    return (ctypes.c_int32 * int(amax_ring.numel())).from_address(int(amax_ring.data_ptr()))


def _gen9_advance_sr_seed_buf_host(buf: torch.Tensor) -> None:
    if buf.device.type == "cpu" and type(buf) is torch.Tensor and buf.is_contiguous() and (not buf.is_neg()):
        arr = (ctypes.c_int32 * 1).from_address(int(buf.data_ptr()))
        cur_u32 = int(arr[0]) & 0xFFFFFFFF
        arr[0] = ((cur_u32 * 1664525) + 1013904223) & 0x7FFFFFFF
    else:
        dev_ctx = torch.cuda.device(buf.device) if (buf.is_cuda and torch.cuda.is_available()) else contextlib.nullcontext()
        with torch.inference_mode(False), dev_ctx, _gen9_preserve_ring_version(buf):
            # #1884-4: `as_strided((1,), (1,), storage_offset)` mutates element 0 in-place even on 2D non-contig `buf.t()`!
            b0 = buf.as_strided((1,), (1,), int(buf.storage_offset()))
            b0.copy_(((b0.to(torch.int64) & 0xFFFFFFFF) * 1664525 + 1013904223) & 0x7FFFFFFF)


@contextlib.contextmanager
def _gen9_preserve_ring_version(t: torch.Tensor):
    if (not torch.compiler.is_compiling()) and (type(t) is torch.Tensor) and t.is_inference():
        yield
    else:
        with torch.autograd._unsafe_preserve_version_counter(t):
            yield


def _gen9_ring_zero_slot5(amax_ring: torch.Tensor, site_idx: int) -> None:
    s_idx = int(site_idx)
    if _HAS_TRITON and amax_ring.is_cuda:
        _gen9_fast_triton_launch(
            _gen9_ring_ops_kernel,
            ("g9_ring_op", amax_ring.device.index, 0, _gen9_int_spec_tag(s_idx)),
            (1,),
            (amax_ring, amax_ring, s_idx, 0, 0, 0),
            {"OP_MODE": 0, "num_warps": 1},
            amax_ring.device,
        )
    elif amax_ring.device.type == "cpu" and type(amax_ring) is torch.Tensor:
        _gen9_cpu_ring_arr(amax_ring)[s_idx * 6 + 5] = 0
    else:
        with _gen9_preserve_ring_version(amax_ring):
            amax_ring[s_idx, 5:6].zero_()


def _gen9_ring_commit_exact_cuda(amax_ring: torch.Tensor, site_idx: int, post_amax_i32: torch.Tensor) -> None:
    s_idx = int(site_idx)
    if _HAS_TRITON and amax_ring.is_cuda:
        _gen9_fast_triton_launch(
            _gen9_ring_ops_kernel,
            ("g9_ring_op", amax_ring.device.index, 1, _gen9_int_spec_tag(s_idx)),
            (1,),
            (amax_ring, post_amax_i32, s_idx, 0, 0, 0),
            {"OP_MODE": 1, "num_warps": 1},
            amax_ring.device,
        )
    else:
        dev_ctx = torch.cuda.device(amax_ring.device) if (amax_ring.is_cuda and torch.cuda.is_available()) else contextlib.nullcontext()
        with dev_ctx, _gen9_preserve_ring_version(amax_ring):
            v1 = torch.clamp_min(post_amax_i32.reshape(1), 1)
            unseeded = amax_ring[s_idx, 4:5] <= 0
            amax_ring[s_idx, :5].copy_(torch.where(unseeded, v1.expand(5), amax_ring[s_idx, :5]))
            amax_ring[s_idx, 5:6].copy_(
                torch.where(unseeded, torch.zeros_like(amax_ring[s_idx, 5:6]), torch.maximum(amax_ring[s_idx, 5:6], v1))
            )


def _gen9_ring_merge_slot5_cuda(live_ring: torch.Tensor, scratch_ring: torch.Tensor, site_idx: int) -> None:
    s_idx = int(site_idx)
    if _HAS_TRITON and live_ring.is_cuda:
        _gen9_fast_triton_launch(
            _gen9_ring_ops_kernel,
            ("g9_ring_op", live_ring.device.index, 3, _gen9_int_spec_tag(s_idx)),
            (1,),
            (live_ring, scratch_ring, s_idx, 0, 0, 0),
            {"OP_MODE": 3, "num_warps": 1},
            live_ring.device,
        )
    else:
        dev_ctx = torch.cuda.device(live_ring.device) if (live_ring.is_cuda and torch.cuda.is_available()) else contextlib.nullcontext()
        with dev_ctx, _gen9_preserve_ring_version(live_ring):
            live_ring[s_idx, 5:6].copy_(torch.maximum(live_ring[s_idx, 5:6], scratch_ring[s_idx, 5:6]))


def _gen9_ring_commit_exact_cpu(amax_ring: torch.Tensor, site_idx: int, v_i32: int) -> None:
    s_idx = int(site_idx)
    val = max(1, int(v_i32))
    if amax_ring.device.type == "cpu" and type(amax_ring) is torch.Tensor:
        arr = _gen9_cpu_ring_arr(amax_ring)
        base = s_idx * 6
        if int(arr[base + 4]) <= 0:
            for j in range(5):
                arr[base + j] = val
            arr[base + 5] = 0
        else:
            # #1857-2c: Preserve already-seeded `0..4` history and accumulate `val` into `slot 5` via `max`!
            if val > int(arr[base + 5]):
                arr[base + 5] = val
    else:
        with _gen9_preserve_ring_version(amax_ring):
            if int(amax_ring[s_idx, 4].item()) <= 0:
                amax_ring[s_idx, :5] = val
                amax_ring[s_idx, 5] = 0
            else:
                amax_ring[s_idx, 5:6].copy_(torch.clamp_min(amax_ring[s_idx, 5:6], val))


def _gen9_ring_update_slot5_cpu(amax_ring: torch.Tensor, site_idx: int, post_i32: int) -> None:
    s_idx = int(site_idx)
    pv = int(post_i32)
    if amax_ring.device.type == "cpu" and type(amax_ring) is torch.Tensor:
        arr = _gen9_cpu_ring_arr(amax_ring)
        idx5 = s_idx * 6 + 5
        if pv > int(arr[idx5]):
            arr[idx5] = pv
    elif pv > int(amax_ring[s_idx, 5].item()):
        with _gen9_preserve_ring_version(amax_ring):
            amax_ring[s_idx, 5] = pv


def _gen9_ring_seed_packed_impl(amax_ring: torch.Tensor, dst_site: int, s0: int, s1: int, s2: int) -> bool:
    dst, i0, i1, i2 = int(dst_site), int(s0), int(s1), int(s2)
    if _HAS_TRITON and amax_ring.is_cuda:
        _gen9_fast_triton_launch(
            _gen9_ring_ops_kernel,
            (
                "g9_ring_op",
                amax_ring.device.index,
                2,
                _gen9_int_spec_tag(dst),
                _gen9_int_spec_tag(i0),
                _gen9_int_spec_tag(i1),
                _gen9_int_spec_tag(i2),
            ),
            (1,),
            (amax_ring, amax_ring, dst, i0, i1, i2),
            {"OP_MODE": 2, "num_warps": 1},
            amax_ring.device,
        )
        return True
    if amax_ring.device.type == "cpu" and type(amax_ring) is torch.Tensor:
        arr = _gen9_cpu_ring_arr(amax_ring)
        db = dst * 6
        if int(arr[i0 * 6 + 4]) <= 0 or int(arr[i1 * 6 + 4]) <= 0 or int(arr[i2 * 6 + 4]) <= 0:
            return int(arr[db + 4]) > 0
        if int(arr[db + 4]) <= 0:
            for j in range(5):
                arr[db + j] = max(1, int(arr[i0 * 6 + j]), int(arr[i1 * 6 + j]), int(arr[i2 * 6 + j]))
            arr[db + 5] = 0
        return True
    with _gen9_preserve_ring_version(amax_ring):
        src_ok = (amax_ring[i0, 4:5] > 0) & (amax_ring[i1, 4:5] > 0) & (amax_ring[i2, 4:5] > 0)
        do_seed = (amax_ring[dst, 4:5] <= 0) & src_ok
        m3 = torch.clamp_min(
            torch.maximum(amax_ring[i0, :5], torch.maximum(amax_ring[i1, :5], amax_ring[i2, :5])),
            1,
        )
        amax_ring[dst, :5].copy_(torch.where(do_seed, m3, amax_ring[dst, :5]))
        amax_ring[dst, 5:6].copy_(torch.where(do_seed, torch.zeros_like(amax_ring[dst, 5:6]), amax_ring[dst, 5:6]))
    if (not torch.compiler.is_compiling()) and (not _gen9_is_capturing(amax_ring)):
        return int(amax_ring[dst, 4].item()) > 0
    return False


def _gen9_cpu_rotate_ring_inplace(amax_ring: torch.Tensor, n_sites: int) -> None:
    arr = _gen9_cpu_ring_arr(amax_ring)
    for s in range(int(n_sites)):
        b = s * 6
        nxt = int(arr[b + 5])
        h0, h1, h2, h3 = int(arr[b]), int(arr[b + 1]), int(arr[b + 2]), int(arr[b + 3])
        if nxt > 0:
            is_init = h0 == 0
            nh0 = nxt
            nh1 = nxt if is_init else h0
            nh2 = nxt if is_init else h1
            nh3 = nxt if is_init else h2
        else:
            nh0, nh1, nh2, nh3 = h0, h1, h2, h3
        arr[b] = nh0
        arr[b + 1] = nh1
        arr[b + 2] = nh2
        arr[b + 3] = nh3
        arr[b + 4] = max(nh0, nh1, nh2, nh3)
        arr[b + 5] = 0


def _impl_gen9_advance_gpu_sr_seed_if_capturing(buf: torch.Tensor) -> None:
    if buf.dtype != torch.int32 or buf.numel() < 1:
        raise ValueError(f"Expected int32[>=1] GPU SR seed buffer, got {buf.dtype} {tuple(buf.shape)}")
    if buf.is_cuda and _gen9_is_capturing(buf) and (not _gen9_is_ckpt_recomputing()):
        with torch.cuda.device(buf.device):
            if _HAS_TRITON:
                _gen9_fast_triton_launch(
                    _gen9_advance_gpu_sr_seed_kernel,
                    ("gen9_adv_sr", buf.device.index),
                    (1,),
                    (buf,),
                    {"num_warps": 1},
                    buf.device,
                )
            else:  # pragma: no cover
                buf.copy_((buf.to(torch.int64) * 1664525 + 1013904223) & 0x7FFFFFFF)


@torch.library.custom_op("gb300_lab::gen9_advance_gpu_sr_seed_if_capturing", mutates_args=("buf",))
def _gen9_advance_gpu_sr_seed_if_capturing(buf: torch.Tensor) -> None:
    _impl_gen9_advance_gpu_sr_seed_if_capturing(buf)


@_gen9_advance_gpu_sr_seed_if_capturing.register_fake
def _(buf: torch.Tensor) -> None:
    if buf.dtype != torch.int32 or buf.numel() < 1:
        raise ValueError(f"Expected int32[>=1] GPU SR seed buffer, got {buf.dtype} {tuple(buf.shape)}")
    return None


@torch.library.custom_op("gb300_lab::gen9_advance_sr_seed_dev_v1", mutates_args=())
def _gen9_advance_sr_seed_dev_v1(ref: torch.Tensor) -> None:
    if ref.is_cuda and ref.numel() > 0:
        buf = _gen9_up_gpu_sr_seed_buf(ref.device)
        if buf is not None:
            _impl_gen9_advance_gpu_sr_seed_if_capturing(buf)


@_gen9_advance_sr_seed_dev_v1.register_fake
def _(ref: torch.Tensor) -> None:
    return None


_gen9_register_sac_effect_op(torch.ops.gb300_lab.gen9_advance_sr_seed_dev_v1.default)


def _gen9_maybe_advance_gpu_sr_seed_in_capture(
    x: torch.Tensor, any_sr: bool, sr_seed_buf: torch.Tensor | None = None
) -> None:
    """Advance the upstream `b6a1e0c` GPU SR seed once per captured ring-less forward whenever `any_sr` (`use_bwd_sr`),
    including bwd-only SR when `set_nvfp4_fwd_col_sr(False)` (#1535-3, #1539, #1617-7, #1672-2a,2b)."""
    if not (any_sr and x.is_cuda):
        return
    if not callable(getattr(_so_nv4m, "_get_gpu_sr_seed_buf", None)):
        return
    if not _is_plain_eager_tensor(x):
        _gen9_advance_sr_seed_dev_v1(x)
        return
    if x.numel() == 0 or not _gen9_is_capturing(x):
        return
    buf = sr_seed_buf if sr_seed_buf is not None else _gen9_up_gpu_sr_seed_buf(x.device)
    if buf is not None:
        _impl_gen9_advance_gpu_sr_seed_if_capturing(buf)


def _impl_gen9_nvfp4_rotate_ring(
    amax_ring: torch.Tensor,
    sr_seed_buf: torch.Tensor | None = None,
    *,
    advance_seed: bool = True,
) -> None:
    n_sites = _gen9_validate_amax_ring(amax_ring, min_sites=1)
    if sr_seed_buf is not None and (sr_seed_buf.dtype != torch.int32 or sr_seed_buf.numel() < 1 or sr_seed_buf.device != amax_ring.device):
        raise ValueError(f"Expected int32[>=1] sr_seed_buf on {amax_ring.device}, got {sr_seed_buf.dtype} {tuple(sr_seed_buf.shape)} on {sr_seed_buf.device}")
    if _gen9_is_ckpt_recomputing():
        return
    if _gen9_is_real_storage_tensor(amax_ring):
        rid_rot = _gen9_register_live_ring_id(amax_ring)
        if rid_rot > 0:
            _GEN9_RING_ROT_EPOCH_BY_ID[rid_rot] = _GEN9_RING_ROT_EPOCH_BY_ID.get(rid_rot, 0) + 1
    if _HAS_TRITON and amax_ring.is_cuda:
        rot_kernel = _so_nv4m._rotate_amax_ring_kernel
        up_has_sr = _gen9_kernel_has_arg(rot_kernel, "sr_seed_ptr")
        up_has_adv = _gen9_kernel_has_arg(rot_kernel, "ADVANCE_SR_SEED")
        sr_buf = sr_seed_buf if sr_seed_buf is not None else (_gen9_up_gpu_sr_seed_buf(amax_ring.device) if up_has_sr else None)
        is_pow2 = (n_sites & (n_sites - 1)) == 0
        # #1857-3a: Dispatch non-pow2 rings (`3`/`6` sites) OR explicit `sr_seed_buf` on legacy `bb0530a` through
        # `_gen9_rotate_ring_any_sites_kernel` so `sr_seed_buf` ALWAYS advances in 1 CTA!
        if is_pow2 and (sr_seed_buf is None or (up_has_sr and up_has_adv)):
            rot_args: tuple[Any, ...] = (amax_ring,)
            rot_kw: dict[str, Any] = {"N_SITES": n_sites, "num_warps": 1}
            ck_key: Any = ("nv4m_rot", amax_ring.device.index, n_sites)
            if up_has_sr:
                if sr_buf is None:
                    raise RuntimeError("upstream ring kernel takes sr_seed_ptr but _get_gpu_sr_seed_buf is unavailable")
                adv_val = bool(advance_seed)
                rot_args = (amax_ring, sr_buf)
                if up_has_adv:
                    rot_kw["ADVANCE_SR_SEED"] = adv_val
                ck_key = ("nv4m_rot", amax_ring.device.index, n_sites, True, up_has_adv, adv_val)
            _gen9_fast_triton_launch(rot_kernel, ck_key, (1,), rot_args, rot_kw, amax_ring.device)
            return
        block_s = max(1, triton.next_power_of_2(n_sites))
        adv_any = bool(advance_seed and sr_buf is not None)
        sr_ptr_arg = sr_buf if (adv_any and sr_buf is not None) else amax_ring
        any_key = ("g9_rot_any", amax_ring.device.index, block_s, adv_any, _gen9_int_spec_tag(n_sites))
        _gen9_fast_triton_launch(
            _gen9_rotate_ring_any_sites_kernel,
            any_key,
            (1,),
            (amax_ring, sr_ptr_arg, n_sites),
            {"BLOCK_S": block_s, "ADVANCE_SR_SEED": adv_any, "num_warps": 1},
            amax_ring.device,
        )
        return
    if amax_ring.device.type == "cpu" and type(amax_ring) is torch.Tensor:
        _gen9_cpu_rotate_ring_inplace(amax_ring, n_sites)
        if advance_seed and sr_seed_buf is not None:
            _gen9_advance_sr_seed_buf_host(sr_seed_buf)
        return
    _so_nv4m._nvfp4_rotate_amax_ring_v1(amax_ring)
    if advance_seed and sr_seed_buf is not None:
        _gen9_advance_sr_seed_buf_host(sr_seed_buf)


@torch.library.custom_op("gb300_lab::gen9_nvfp4_rotate_ring_v1", mutates_args=("amax_ring",))
def _gen9_nvfp4_rotate_ring_v1(amax_ring: torch.Tensor) -> None:
    # #1680-3: 1-arg schema declares only `amax_ring` mutation -> never mutate undeclared `sr_seed_buf`!
    _impl_gen9_nvfp4_rotate_ring(amax_ring, None, advance_seed=False)


@_gen9_nvfp4_rotate_ring_v1.register_fake
def _(amax_ring: torch.Tensor) -> None:
    _gen9_validate_amax_ring(amax_ring, min_sites=1)
    return None


@torch.library.custom_op(
    "gb300_lab::gen9_nvfp4_rotate_ring_seeded_v1", mutates_args=("amax_ring", "sr_seed_buf")
)
def _gen9_nvfp4_rotate_ring_seeded_v1(amax_ring: torch.Tensor, sr_seed_buf: torch.Tensor) -> None:
    _impl_gen9_nvfp4_rotate_ring(amax_ring, sr_seed_buf, advance_seed=True)


@_gen9_nvfp4_rotate_ring_seeded_v1.register_fake
def _(amax_ring: torch.Tensor, sr_seed_buf: torch.Tensor) -> None:
    _gen9_validate_amax_ring(amax_ring, min_sites=1)
    if sr_seed_buf.dtype != torch.int32 or sr_seed_buf.numel() < 1 or sr_seed_buf.device != amax_ring.device:
        raise ValueError(f"Expected int32[>=1] sr_seed_buf on {amax_ring.device}, got {sr_seed_buf.dtype} {tuple(sr_seed_buf.shape)} on {sr_seed_buf.device}")
    return None


class _Gen9CompiledRedirectCustomOpDef(CustomOpDef):
    """`CustomOpDef` subclass (`isinstance(op, CustomOpDef) == True` for `opcheck`!) redirecting `torch.compile`
    calls to `mutates_args=()` handle/snapshot ops so `amax_ring._version` stays `0` (#1732-2, #1733-2)."""

    _gen9_compiled_fn: Any = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        cfn = getattr(self, "_gen9_compiled_fn", None)
        if cfn is not None and torch.compiler.is_compiling():
            return cfn(*args, **kwargs)
        return super().__call__(*args, **kwargs)


def _gen9_bind_compiled_redirect(op: CustomOpDef, compiled_fn: Any) -> CustomOpDef:
    op.__class__ = _Gen9CompiledRedirectCustomOpDef
    op._gen9_compiled_fn = compiled_fn  # type: ignore[attr-defined]
    return op


def _impl_gen9_snap_bwd_ring(amax_ring: torch.Tensor, record_ckpt: bool = True) -> torch.Tensor:
    _gen9_validate_amax_ring(amax_ring, min_sites=1)
    in_meta = _gen9_get_snap_meta(amax_ring)
    in_is_snap = bool(in_meta is not None and in_meta.get("has_trailer", False))
    live_r = _gen9_resolve_live_ring(amax_ring)
    src_r = _gen9_strip_ring_trailer(amax_ring if (in_is_snap or live_r is None) else live_r)
    s_rows = int(src_r.shape[0])
    out_rows = int(amax_ring.shape[0]) + 1
    trailer_row = out_rows - 1

    def _build_snap_bwd():
        if in_is_snap and in_meta is not None and "snap_seeded_mask" in in_meta:
            seeded_mask = int(in_meta["snap_seeded_mask"])
        else:
            seeded_mask = 0
            if _gen9_is_real_storage_tensor(src_r):
                n_s = min(s_rows, 60)
                for k in range(n_s):
                    if _gen9_is_ring_site_seeded_runtime(src_r, k):
                        seeded_mask |= (1 << k)
        sver = _gen9_safe_tensor_version(live_r) if (live_r is not None and _gen9_is_real_storage_tensor(live_r)) else -1
        rid = _gen9_register_live_ring_id(live_r)
        # #1857-1a: Keep `w1=0, w2=0` in `_Gen9SnapTensor`'s own payload so `gen9_snap_bwd_ring_v1` is 100% pure/deterministic
        # across `opcheck` (`copy_inputs=True`!), while `_Gen9SnapTensor` carries `(rid, rot_ep)` and materializes them
        # into `slab[slot]` / `numpy` exports!
        rot_ep = int(_GEN9_RING_ROT_EPOCH_BY_ID.get(rid, 0)) if rid > 0 else 0
        shared_state: dict[str, Any] = {
            "rot_done": False,
            "is_bwd_snap": True,
            "snap_seeded_mask": int(seeded_mask),
            "snap_ring_ver": int(sver),
            "n_sites": int(s_rows),
        }
        w0 = _GEN9_TRAILER_MAGIC_0
        w1 = 0
        w2 = 0
        w3 = int(seeded_mask) & 0x7FFFFFFF
        w4 = ((int(seeded_mask) >> 31) & 0x1FFFFFFF) | (1 << 30)
        w5 = _GEN9_TRAILER_MAGIC_5
        with torch.inference_mode(False):
            dev_ctx = torch.cuda.device(amax_ring.device) if (amax_ring.is_cuda and torch.cuda.is_available()) else contextlib.nullcontext()
            with dev_ctx:
                snap_t = torch.empty((out_rows, 6), device=amax_ring.device, dtype=torch.int32)
                copy_rows = min(s_rows, trailer_row)
                snap_t[:copy_rows].copy_(src_r[:copy_rows])
                if copy_rows < trailer_row:
                    snap_t[copy_rows:trailer_row].zero_()
                if _gen9_is_real_storage_tensor(snap_t):
                    _GEN9_SNAP_ROW_COUNTS_CREATED.add(out_rows)
                    if snap_t.device.type == "cpu":
                        arr = _gen9_cpu_ring_arr(snap_t)
                        base = trailer_row * 6
                        arr[base] = w0
                        arr[base + 1] = w1
                        arr[base + 2] = w2
                        arr[base + 3] = w3
                        arr[base + 4] = w4
                        arr[base + 5] = w5
                    elif _HAS_TRITON and snap_t.is_cuda:
                        _gen9_fast_triton_launch(
                            _gen9_write_trailer_kernel,
                            ("g9_wtrail", snap_t.device.index),
                            (1,),
                            (snap_t, trailer_row, w0, w1, w2, w3, w4, w5),
                            {"num_warps": 1},
                            snap_t.device,
                        )
                    elif not _gen9_is_capturing(snap_t):
                        tr = torch.tensor([w0, w1, w2, w3, w4, w5], dtype=torch.int32, device=snap_t.device)
                        snap_t[trailer_row].copy_(tr)
                    else:
                        snap_t[trailer_row].zero_()
                else:
                    snap_t[trailer_row].zero_()
        return (snap_t, int(seeded_mask), int(sver), int(rid), int(rot_ep), shared_state)

    if record_ckpt:
        (snap, seeded_mask, sver, rid, rot_ep, shared_state), replayed = _gen9_ckpt_replay_or_record("snap_bwd", _build_snap_bwd)
        if replayed:
            with torch.inference_mode(False):
                snap = snap.clone()
    else:
        _gen9_note_sac_pass1_links_only()
        snap, seeded_mask, sver, rid, rot_ep, shared_state = _build_snap_bwd()

    snap_meta_dict: dict[str, Any] = {
        "live_ring_spec": _gen9_make_live_ring_spec(live_r) if live_r is not None else None,
        "live_ring_id": int(rid),
        "snap_rot_epoch": int(rot_ep) & 0x7FFFFFFF,
        "is_bwd_snap": True,
        "has_trailer": True,
        "trailer_materialized": False,
        "snap_seeded_mask": int(seeded_mask),
        "snap_ring_ver": int(sver),
        "n_sites": int(s_rows),
        "shared_state": shared_state,
    }
    snap_out = _Gen9SnapTensor._wrap(snap) if _gen9_is_real_storage_tensor(snap) else snap
    _gen9_set_snap_meta(snap_out, snap_meta_dict)
    return snap_out


@torch.library.custom_op("gb300_lab::gen9_snap_bwd_ring_v1", mutates_args=())
def _gen9_snap_bwd_ring_v1(amax_ring: torch.Tensor, record_ckpt: bool = True) -> torch.Tensor:
    """`ORDERED` `mutates_args=()` snapshot of `amax_ring` for `ctx.save_for_backward` (#1732-2, #1733-2, #1790-1c,2a, #1825-2, #1857-1a)."""
    return _impl_gen9_snap_bwd_ring(amax_ring, bool(record_ckpt))


@_gen9_snap_bwd_ring_v1.register_fake
def _(amax_ring: torch.Tensor, record_ckpt: bool = True) -> torch.Tensor:
    _gen9_validate_amax_ring(amax_ring, min_sites=1)
    return torch.empty((amax_ring.shape[0] + 1, 6), device=amax_ring.device, dtype=torch.int32)


_gen9_register_sac_effect_op(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1.default)


@torch.library.custom_op("gb300_lab::gen9_fence_ring_exec_v1", mutates_args=())
def _gen9_fence_ring_exec_v1(dep: torch.Tensor) -> torch.Tensor:
    """`0`-byte `_EffectType.ORDERED` fence binding recomputable `gen9_exec_*_snap_v1` outputs into Inductor's
    `with_effects` token chain so subsequent `ORDERED` ring ops NEVER hoist ahead of live-ring updates (#1830-1)."""
    return torch.empty((0,), device=dep.device, dtype=torch.int32)


@_gen9_fence_ring_exec_v1.register_fake
def _(dep: torch.Tensor) -> torch.Tensor:
    return torch.empty((0,), device=dep.device, dtype=torch.int32)


_gen9_register_sac_effect_op(torch.ops.gb300_lab.gen9_fence_ring_exec_v1.default)


def _gen9_exec_snap_bwd_ring(amax_ring: torch.Tensor) -> torch.Tensor:
    if _is_plain_eager_tensor(amax_ring):
        return _impl_gen9_snap_bwd_ring(amax_ring, True)
    return _gen9_snap_bwd_ring_v1(amax_ring, True)


@torch.library.custom_op("gb300_lab::gen9_rotate_ring_snap_v1", mutates_args=())
def _gen9_rotate_ring_snap_v1(ring_snap: torch.Tensor, act_ref: torch.Tensor, active: bool = True) -> torch.Tensor:
    """`ORDERED` `mutates_args=()` Pass-1-only ring rotator (`amax_ring._version == 0`, shared `rot_epoch` across clones/slabs, #1733-2, #1825-2b, #1857-1a,1b)."""
    _gen9_validate_amax_ring(ring_snap, min_sites=1)
    _, replayed = _gen9_ckpt_replay_or_record("rot_ring", lambda: True)
    meta = _gen9_get_snap_meta(ring_snap)
    sstate = meta.get("shared_state") if meta is not None else None
    rid = int(meta.get("live_ring_id", 0)) if meta is not None else 0
    snap_ep = int(meta.get("snap_rot_epoch", -1)) if meta is not None else -1
    ep_mismatch = bool(rid > 0 and snap_ep >= 0 and (_GEN9_RING_ROT_EPOCH_BY_ID.get(rid, 0) & 0x7FFFFFFF) != snap_ep)
    rot_already = (
        ep_mismatch
        or (bool(sstate.get("rot_done", False)) if isinstance(sstate, dict) else False)
        or (bool(meta.get("rot_done", False)) if meta is not None else True)
    )
    if (
        active
        and int(act_ref.numel()) > 0
        and (not replayed)
        and (not _gen9_is_ckpt_recomputing())
        and meta is not None
        and (not rot_already)
    ):
        if isinstance(sstate, dict):
            sstate["rot_done"] = True
        meta["rot_done"] = True
        live_r = _gen9_lookup_live_ring_spec(meta.get("live_ring_spec"))
        if live_r is not None and (not _gen9_views_overlap(live_r, ring_snap)):
            sbuf = _gen9_up_gpu_sr_seed_buf(live_r.device) if live_r.is_cuda else None
            _impl_gen9_nvfp4_rotate_ring(live_r, sbuf, advance_seed=True)
    return torch.empty((0,), device=ring_snap.device, dtype=torch.int32)


@_gen9_rotate_ring_snap_v1.register_fake
def _(ring_snap: torch.Tensor, act_ref: torch.Tensor, active: bool = True) -> torch.Tensor:
    _gen9_validate_amax_ring(ring_snap, min_sites=1)
    return torch.empty((0,), device=ring_snap.device, dtype=torch.int32)


_gen9_register_sac_effect_op(torch.ops.gb300_lab.gen9_rotate_ring_snap_v1.default)


@torch.library.custom_op("gb300_lab::gen9_rotate_ring_ordered_v1", mutates_args=("amax_ring",))
def _gen9_rotate_ring_ordered_v1(amax_ring: torch.Tensor, act_ref: torch.Tensor, active: bool = True) -> torch.Tensor:
    _gen9_validate_amax_ring(amax_ring, min_sites=1)
    _, replayed = _gen9_ckpt_replay_or_record("rot_ring_ord", lambda: True)
    if active and int(act_ref.numel()) > 0 and (not replayed) and (not _gen9_is_ckpt_recomputing()):
        sbuf = _gen9_up_gpu_sr_seed_buf(amax_ring.device) if amax_ring.is_cuda else None
        _impl_gen9_nvfp4_rotate_ring(amax_ring, sbuf, advance_seed=True)
    return torch.empty((0,), device=amax_ring.device, dtype=torch.int32)


@_gen9_rotate_ring_ordered_v1.register_fake
def _(amax_ring: torch.Tensor, act_ref: torch.Tensor, active: bool = True) -> torch.Tensor:
    _gen9_validate_amax_ring(amax_ring, min_sites=1)
    return torch.empty((0,), device=amax_ring.device, dtype=torch.int32)


_gen9_register_sac_effect_op(torch.ops.gb300_lab.gen9_rotate_ring_ordered_v1.default)


def _compiled_rotate_ring_ordered(amax_ring: torch.Tensor, act_ref: torch.Tensor, active: bool = True) -> torch.Tensor:
    rsnap = _gen9_snap_bwd_ring_v1(amax_ring, False)
    return _gen9_rotate_ring_snap_v1(rsnap, act_ref, bool(active))


_gen9_bind_compiled_redirect(_gen9_rotate_ring_ordered_v1, _compiled_rotate_ring_ordered)


def _gen9_exec_nvfp4_mlp_rotate_ring(
    amax_ring: torch.Tensor,
    sr_seed_buf: torch.Tensor | None = None,
    *,
    gpu_seed_buf: torch.Tensor | None = None,
    act_ref: torch.Tensor | None = None,
    active: bool = True,
) -> None:
    _gen9_validate_amax_ring(amax_ring, min_sites=1)
    if not active:
        return
    ref = act_ref if act_ref is not None else amax_ring
    eff_buf = gpu_seed_buf if gpu_seed_buf is not None else sr_seed_buf
    if _is_plain_eager_tensor(amax_ring) and _is_plain_eager_tensor(ref) and (eff_buf is None or _is_plain_eager_tensor(eff_buf)):
        if int(ref.numel()) == 0:
            return
        _, replayed = _gen9_ckpt_replay_or_record("rot_ring", lambda: True)
        if replayed or _gen9_is_ckpt_recomputing():
            return
        live_r = _gen9_resolve_live_ring(amax_ring)
        if live_r is not None:
            _impl_gen9_nvfp4_rotate_ring(live_r, eff_buf, advance_seed=True)
        return
    rsnap = _gen9_snap_bwd_ring_v1(amax_ring, False)
    _gen9_rotate_ring_snap_v1(rsnap, ref, bool(active))


def _gen9_exec_nvfp4_qkv_rotate_ring(
    amax_ring: torch.Tensor,
    need_bwd: bool = True,
    sr_seed_buf: torch.Tensor | None = None,
    *,
    gpu_seed_buf: torch.Tensor | None = None,
    act_ref: torch.Tensor | None = None,
    active: bool = True,
) -> None:
    _gen9_validate_amax_ring(amax_ring, min_sites=1)
    if not need_bwd or not active:
        return
    _gen9_exec_nvfp4_mlp_rotate_ring(
        amax_ring,
        gpu_seed_buf if gpu_seed_buf is not None else sr_seed_buf,
        act_ref=act_ref,
        active=bool(active),
    )


def _gen9_nvfp4_empty_quant_outputs(
    dev: torch.device, R: Any, C: int, need_row: bool, need_col: bool, *, empty_s_global: float | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    C_i = int(C)
    num_c_tiles = _ceil_div(C_i, 128)
    num_c_atoms = _ceil_div(C_i, 64)
    sg = (
        torch.empty((1,), device=dev, dtype=torch.float32)
        if empty_s_global is None
        else torch.full((1,), float(empty_s_global), device=dev, dtype=torch.float32)
    )
    if not need_row and not need_col:
        return (
            torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            sg,
        )
    R_pad = _gen9_sym_pad_up(R, 64) if need_col else _gen9_sym_pad_up(R, 16)
    num_r_tiles = _gen9_sym_ceil_div(R_pad, 128)
    num_r_atoms = R_pad // 64 if need_col else 1
    qr = torch.empty((R_pad, C_i // 2), device=dev, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
    sr = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
    qc = torch.empty((C_i, R_pad // 2), device=dev, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
    sc = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
    return qr, sr, qc, sc, sg


def _gen9_launch_nvfp4_amax_cuda(
    xc: torch.Tensor, dac: torch.Tensor, fm: int, is_weight: bool
) -> torch.Tensor:
    dev = xc.device
    N = int(xc.shape[0]) * int(xc.shape[1])
    amax_i32 = torch.zeros((1,), device=dev, dtype=torch.int32)
    n_progs = min(max(1, _ceil_div(N, 8192)), 592)
    amax_k = _so_nv4m._nvfp4_fused_amax_kernel
    k_iw = bool(is_weight) and _gen9_kernel_has_arg(amax_k, "IS_WEIGHT")
    amax_kw: dict[str, Any] = {
        "FUSE_MODE": int(fm),
        "BLOCK": 8192,
        "num_warps": 8,
        **({"IS_WEIGHT": True} if k_iw else {}),
    }
    ck_key = ("nv4m_amax", dev.index, xc.dtype, dac.dtype, int(fm), k_iw, _gen9_int_spec_tag(N))
    _gen9_fast_triton_launch(amax_k, ck_key, (n_progs,), (xc, dac, amax_i32, N), amax_kw, dev)
    return amax_i32


def _gen9_launch_nvfp4_single_load_cuda(
    xc: torch.Tensor,
    dac: torch.Tensor,
    amax_slot: torch.Tensor,
    next_slot: torch.Tensor,
    scale_mult: float,
    fm: int,
    use_rht: bool,
    use_sr: bool,
    sr_col_on: bool,
    eff_seed: int,
    need_row: bool,
    need_col: bool,
    track_next_amax: bool,
    is_delayed: bool,
    is_weight: bool,
    sr_buf_arg: torch.Tensor | None,
    gpu_sr_on: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    R, C = xc.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    num_c_atoms = _ceil_div(C, 64)
    num_r_atoms = R_pad // 64 if need_col else 1
    dev = xc.device

    s_global = torch.empty((1,), device=dev, dtype=torch.float32)
    if need_row:
        q_row_u8 = torch.empty((R_pad, C // 2), device=dev, dtype=torch.uint8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8)
    else:
        q_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        s_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
    if need_col:
        q_col_u8 = torch.empty((C, R_pad // 2), device=dev, dtype=torch.uint8)
        s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8)
    else:
        q_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)

    q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else xc
    use_ptx = _so_nv4m._is_blackwell_cuda(dev)
    nw = 8 if (fm == 2 or not use_rht) else 4
    q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
    s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
    q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
    s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

    any_sr = bool(use_sr) or bool(sr_col_on)
    sl_kernel = _so_nv4m._nvfp4_single_load_128x128_kernel
    if sr_col_on and not _gen9_kernel_has_arg(sl_kernel, "SR_COL"):
        raise RuntimeError("installed second_opt NVFP4 single-load kernel has no SR_COL support")
    k_gpu_seed = _gen9_kernel_has_arg(sl_kernel, "sr_seed_ptr")
    k_is_weight = bool(is_weight) and _gen9_kernel_has_arg(sl_kernel, "IS_WEIGHT")
    if k_gpu_seed and sr_buf_arg is None:
        raise RuntimeError("upstream single-load kernel takes sr_seed_ptr but GPU SR seed buffer is unavailable")
    eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if any_sr else 0

    r_args = (
        xc,
        dac,
        q64_mat,
        amax_slot,
        next_slot,
        s_global,
        q_row_u16,
        s_row_u32,
        q_col_u16,
        s_col_u32,
        *((sr_buf_arg,) if k_gpu_seed else ()),
        R,
        R_pad,
        C,
        num_c_atoms,
        num_r_atoms,
        eff_seed_i,
        float(scale_mult),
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
        **({"SR_COL": True} if sr_col_on else {}),
        **({"IS_WEIGHT": True} if k_is_weight else {}),
        **({"USE_GPU_SEED": True} if (k_gpu_seed and gpu_sr_on) else {}),
        **_gen9_occupancy_kw(nw, any_sr, xc.dtype),
    }
    slot_align_tag = (((amax_slot.data_ptr() & 15) == 0), ((next_slot.data_ptr() & 15) == 0))
    ck_key = (
        "nv4m_sl",
        dev.index,
        xc.dtype,
        int(fm),
        bool(use_rht),
        bool(use_sr),
        use_ptx,
        bool(need_row),
        bool(need_col),
        bool(track_next_amax),
        bool(is_delayed),
        slot_align_tag,
        _gen9_int_spec_tag(R),
        _gen9_int_spec_tag(R_pad),
        _gen9_int_spec_tag(C),
        _gen9_int_spec_tag(num_c_atoms),
        _gen9_int_spec_tag(num_r_atoms),
        bool(sr_col_on),
        k_gpu_seed,
        bool(k_gpu_seed and gpu_sr_on),
        k_is_weight,
    )
    other_aligned = all(
        (a.numel() == 0) or ((a.data_ptr() & 15) == 0)
        for a in (xc, dac, q64_mat, s_global, q_row_u16, s_row_u32, q_col_u16, s_col_u32)
        + ((sr_buf_arg,) if (k_gpu_seed and sr_buf_arg is not None) else ())
    )
    with torch.cuda.device(dev):
        if _GEN9_ENABLE_FAST_LAUNCH and (not torch.compiler.is_compiling()) and other_aligned and (not _gen9_has_triton_hooks()):
            entry = _GEN9_TRITON_CK_CACHE.get(ck_key)
            if entry is not None:
                run_fn, fn_handle, packed_meta, _ck = entry
                stream = torch.cuda.current_stream(dev).cuda_stream
                run_fn(num_r_tiles, num_c_tiles, 1, stream, fn_handle, packed_meta, None, None, None, *r_args)
            else:
                ck = sl_kernel[(num_r_tiles, num_c_tiles)](*r_args, **kw)
                if ck is not None and hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
                    _GEN9_TRITON_CK_CACHE[ck_key] = (ck.run, ck.function, ck.packed_metadata, ck)
        else:
            sl_kernel[(num_r_tiles, num_c_tiles)](*r_args, **kw)

    return (
        q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        s_global,
    )


def _gen9_validate_opt_eff_seed_buf(eff_seed_buf: torch.Tensor | None, ref_device: torch.device) -> None:
    if eff_seed_buf is not None:
        if eff_seed_buf.dtype != torch.int32 or eff_seed_buf.numel() < 1 or eff_seed_buf.device != ref_device:
            raise ValueError(
                f"Expected int32[>=1] eff_seed_buf on {ref_device}, got {eff_seed_buf.dtype} {tuple(eff_seed_buf.shape)} on {eff_seed_buf.device}"
            )


_GEN9_PLAN_SEQ = itertools.count(1)
_GEN9_PLAN_SEEN: collections.OrderedDict[int, bool] = collections.OrderedDict()


def _gen9_consume_plan_seq(seq_id: int) -> bool:
    """Return True iff `seq_id > 0` was ALREADY executed in Pass 1 (so this call is `TagActivationCheckpoint` Pass 2)."""
    sid = int(seq_id)
    if sid <= 0:
        return False
    if sid in _GEN9_PLAN_SEEN:
        return True
    _GEN9_PLAN_SEEN[sid] = True
    while len(_GEN9_PLAN_SEEN) > 4096:
        _GEN9_PLAN_SEEN.popitem(last=False)
    return False


def _impl_gen9_nvfp4_single_load_delayed(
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
    eff_seed_buf: torch.Tensor | None = None,
    *,
    plan_use_exact: bool | None = None,
    plan_slot_snap: torch.Tensor | None = None,
    plan_suppress: bool | None = None,
    act_empty: bool = False,
    live_ring_override: torch.Tensor | None = None,
    has_live_override: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s_idx = int(site_idx)
    R, C, fm = _gen9_validate_nvfp4_quant_args(x, da, fuse_mode, need_row, need_col)
    R = int(R)
    if not has_live_override:
        _gen9_validate_amax_ring(amax_ring, ref_device=x.device, site_idx=s_idx, min_sites=1)
    elif live_ring_override is not None:
        _gen9_validate_amax_ring(live_ring_override, ref_device=x.device, site_idx=s_idx, min_sites=1)
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x.device)
    if R == 0 or C == 0 or (not need_row and not need_col):
        return _gen9_nvfp4_empty_quant_outputs(x.device, R, C, need_row, need_col, empty_s_global=1e-12)

    if fm == 2:
        # #1733-4: Backward dReLU² (`fuse_mode=2`) preserves native operand precision (never downcasting saved FP32 `h_pre`/`da`).
        prom_bwd = torch.promote_types(x.dtype, da.dtype)
        target_dtype = prom_bwd if prom_bwd.is_floating_point else torch.promote_types(prom_bwd, torch.float32)
    elif bool(is_weight):
        target_dtype = x.dtype if x.dtype.is_floating_point else torch.promote_types(x.dtype, torch.float32)
    else:
        in_dt = _resolve_gen9_input_dtype(x, allow_autocast=True)
        target_dtype = in_dt if in_dt.is_floating_point else torch.promote_types(in_dt, torch.float32)
    xc = _gen9_align16_cuda(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
    dac = _gen9_align16_cuda(da.to(dtype=target_dtype) if da.dtype != target_dtype else da) if fm == 2 else xc
    dev = xc.device

    bmeta = None if has_live_override else _gen9_get_snap_meta(amax_ring)
    is_bwd_snap = bool(bmeta is not None and bmeta.get("is_bwd_snap", False))
    snap_seeded_mask = int(bmeta.get("snap_seeded_mask", 0)) if bmeta is not None else 0
    live_r = live_ring_override if has_live_override else _gen9_resolve_live_ring(amax_ring)
    # #1790-1b + #1825-1b + #1830-2: Backward snapshots (`is_bwd_snap`) ALWAYS read their frozen forward-time snapshot
    # (`amax_ring` + `snap_seeded_mask`) regardless of subsequent `retain_graph=True`, `ring.zero_()`, `is_inference()`,
    # or multi-forward shared-ring sibling backward commits!
    read_ring = _gen9_strip_ring_trailer(amax_ring) if (live_r is None or is_bwd_snap) else live_r

    sr_col_on = bool(use_sr_col) and bool(need_col)
    any_sr = bool(use_sr) or sr_col_on
    sl_kernel = _so_nv4m._nvfp4_single_load_128x128_kernel
    k_gpu_seed = _gen9_kernel_has_arg(sl_kernel, "sr_seed_ptr")
    seed_buf = _gen9_up_gpu_sr_seed_buf(dev) if (k_gpu_seed and xc.is_cuda) else None
    gpu_sr_want = bool(k_gpu_seed and xc.is_cuda and any_sr and auto_sr)
    has_stack = bool(_gen9_ckpt_frame_stack())

    if eff_seed_buf is not None:
        if plan_use_exact is not None:
            use_exact_path = bool(plan_use_exact)
            suppress = bool(act_empty) or (live_r is None) or (
                bool(plan_suppress) if plan_suppress is not None else _gen9_is_ckpt_recomputing()
            )
            amax_snap: torch.Tensor | None = plan_slot_snap
        else:
            def _build_sl_del_ebuf():
                sd = (
                    bool(snap_seeded_mask & (1 << s_idx))
                    if (live_r is None or is_bwd_snap)
                    else _gen9_is_ring_site_seeded_runtime(live_r, s_idx)
                )
                ux = bool(force_exact_amax) or (not sd)
                asnap = read_ring[s_idx, 4:5].clone() if (has_stack and not ux) else None
                return (bool(ux), asnap)

            (use_exact_path, amax_snap), replayed = _gen9_ckpt_replay_or_record("sl_del_ebuf", _build_sl_del_ebuf)
            if plan_slot_snap is not None:
                amax_snap = plan_slot_snap
            suppress = bool(act_empty) or (live_r is None) or (
                bool(plan_suppress) if plan_suppress is not None else (True if replayed else _gen9_is_ckpt_recomputing())
            )
        if xc.is_cuda and k_gpu_seed:
            eff_seed = 0
            sr_buf_arg: torch.Tensor | None = eff_seed_buf
            gpu_sr_on = any_sr
        else:
            eff_seed = _gen9_extract_eff_seed_int(eff_seed_buf, any_sr)
            sr_buf_arg = seed_buf
            gpu_sr_on = False
    else:
        def _build_sl_del():
            es = _gen9_next_sr_seed() if (any_sr and auto_sr) else int(sr_seed)
            sd = (
                bool(snap_seeded_mask & (1 << s_idx))
                if (live_r is None or is_bwd_snap)
                else _gen9_is_ring_site_seeded_runtime(live_r, s_idx)
            )
            ux = bool(force_exact_amax) or (not sd)
            ss = seed_buf.clone() if (has_stack and gpu_sr_want and seed_buf is not None) else None
            asnap = read_ring[s_idx, 4:5].clone() if (has_stack and not ux) else None
            return (bool(ux), int(es), ss, asnap)

        (use_exact_path, eff_seed, seed_snap, amax_snap), replayed = _gen9_ckpt_replay_or_record("sl_del", _build_sl_del)
        suppress = bool(act_empty) or (live_r is None) or (True if replayed else _gen9_is_ckpt_recomputing())
        sr_buf_arg = seed_snap if seed_snap is not None else seed_buf
        gpu_sr_on = bool(k_gpu_seed and ((seed_snap is not None) or gpu_sr_want))

    if _HAS_TRITON and xc.is_cuda and xc.dtype in _TRITON_FP_DTYPES:
        # #1825-2e + #1857-3c: During CUDA graph capture (for BOTH forward live rings AND backward `snap_bwd` snapshots!),
        # dynamically branch on-device from `slot4` using private `cg_nxt_i32` scratch (never clearing warm `live_r[s_idx, 5]`):
        # Replay 0 uses exact amax & seeds `0..4`, while Replays `1..N` transition to 1-pass delayed `slot4`!
        if _gen9_is_capturing(xc) and (not bool(force_exact_amax)):
            slot_src = amax_snap if amax_snap is not None else read_ring[s_idx, 4:5]
            exact_i32 = _gen9_launch_nvfp4_amax_cuda(xc, dac, fm, bool(is_weight))
            with torch.inference_mode(False), torch.cuda.device(dev):
                eff_amax_i32 = torch.empty((1,), device=dev, dtype=torch.int32)
                was_cold_i32 = torch.empty((1,), device=dev, dtype=torch.int32)
                cg_nxt_i32 = torch.empty((1,), device=dev, dtype=torch.int32)
            write_live = (not suppress) and (live_r is not None)
            live_arg = live_r if (write_live and live_r is not None) else eff_amax_i32
            live_site_arg = s_idx if (write_live and live_r is not None) else 0
            hr_eff = max(float(headroom), 1e-12)
            ex_over_hr = (2.5 if use_rht else 1.0) / hr_eff
            _gen9_fast_triton_launch(
                _gen9_cg_delayed_helper_kernel,
                ("g9_cg_del", dev.index, write_live, 0),
                (1,),
                (slot_src, live_arg, exact_i32, eff_amax_i32, was_cold_i32, cg_nxt_i32, live_site_arg, ex_over_hr),
                {"WRITE_LIVE": write_live, "PHASE": 0, "num_warps": 1},
                dev,
            )
            res_cg = _gen9_launch_nvfp4_single_load_cuda(
                xc, dac, eff_amax_i32, cg_nxt_i32, hr_eff / NVFP4_MAX_PRODUCT, fm,
                bool(use_rht), bool(use_sr), sr_col_on, eff_seed,
                bool(need_row), bool(need_col), write_live, True, bool(is_weight),
                sr_buf_arg, gpu_sr_on,
            )
            if write_live and live_r is not None:
                _gen9_fast_triton_launch(
                    _gen9_cg_delayed_helper_kernel,
                    ("g9_cg_del", dev.index, True, 1),
                    (1,),
                    (slot_src, live_r, exact_i32, eff_amax_i32, was_cold_i32, cg_nxt_i32, s_idx, ex_over_hr),
                    {"WRITE_LIVE": True, "PHASE": 1, "num_warps": 1},
                    dev,
                )
            return res_cg

        if use_exact_path:
            amax_i32 = _gen9_launch_nvfp4_amax_cuda(xc, dac, fm, bool(is_weight))
            scale_mult = (2.5 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
            write_ring = (not bool(force_exact_amax)) and (not suppress) and (live_r is not None)
            with torch.inference_mode(False), torch.cuda.device(dev):
                post_amax_i32 = torch.zeros((1,), device=dev, dtype=torch.int32) if write_ring else amax_i32
            res = _gen9_launch_nvfp4_single_load_cuda(
                xc, dac, amax_i32, post_amax_i32, scale_mult, fm,
                bool(use_rht), bool(use_sr), sr_col_on, eff_seed,
                bool(need_row), bool(need_col), write_ring, False, bool(is_weight),
                sr_buf_arg, gpu_sr_on,
            )
            if write_ring and live_r is not None:
                _gen9_ring_commit_exact_cuda(live_r, s_idx, post_amax_i32)
                _gen9_mark_ring_site_seeded(live_r, s_idx)
            return res

        slot_in = amax_snap if amax_snap is not None else read_ring[s_idx, 4:5]
        nxt_in = slot_in if (suppress or live_r is None) else live_r[s_idx, 5:6]
        return _gen9_launch_nvfp4_single_load_cuda(
            xc, dac, slot_in, nxt_in, float(headroom) / NVFP4_MAX_PRODUCT, fm,
            bool(use_rht), bool(use_sr), sr_col_on, eff_seed,
            bool(need_row), bool(need_col), (not suppress) and (live_r is not None), True, bool(is_weight),
            sr_buf_arg, gpu_sr_on,
        )

    # Pure PyTorch reference fallback (CPU or float64)
    py_fn = _so_nv4m._nvfp4_single_load_pytorch_impl
    iw_kw = _gen9_is_weight_kw(py_fn, bool(is_weight))
    with _gen9_no_autocast():
        xc_py = xc.float() if xc.dtype == torch.float64 else xc
        dac_py = dac.float() if dac.dtype == torch.float64 else dac
        if use_exact_path:
            q_row, s_row, q_col, s_col, s_global, post_max = py_fn(
                xc_py, dac_py, fm, bool(use_rht), bool(use_sr), int(eff_seed) & 0x7FFFFFFF,
                bool(need_row), bool(need_col), s_global_override=None,
                **_gen9_sr_col_kw(sr_col_on), **iw_kw,
            )
            if (not force_exact_amax) and (not suppress) and (live_r is not None):
                v_i32 = max(1, _so_nv4m._float_to_pos_i32(post_max))
                _gen9_ring_commit_exact_cpu(live_r, s_idx, v_i32)
                _gen9_mark_ring_site_seeded(live_r, s_idx)
            return q_row, s_row, q_col, s_col, s_global

        slot_cpu = (amax_snap if amax_snap is not None else read_ring[s_idx, 4:5]).view(torch.float32).to(device=dev)
        sg_ov = torch.where(
            slot_cpu > 0.0,
            torch.clamp(slot_cpu * (float(headroom) / NVFP4_MAX_PRODUCT), min=1e-12),
            torch.full_like(slot_cpu, 1.0 / 6.0),
        )
        q_row, s_row, q_col, s_col, s_global, post_max = py_fn(
            xc_py, dac_py, fm, bool(use_rht), bool(use_sr), int(eff_seed) & 0x7FFFFFFF,
            bool(need_row), bool(need_col), s_global_override=sg_ov,
            **_gen9_sr_col_kw(sr_col_on), **iw_kw,
        )
        if (not suppress) and (live_r is not None):
            post_i32 = _so_nv4m._float_to_pos_i32(post_max)
            _gen9_ring_update_slot5_cpu(live_r, s_idx, post_i32)
    return q_row, s_row, q_col, s_col, s_global


@torch.library.custom_op(
    "gb300_lab::gen9_nvfp4_single_load_delayed_v1",
    mutates_args=("amax_ring",),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _gen9_nvfp4_single_load_delayed_v1(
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
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_nvfp4_single_load_delayed(
        x, da, amax_ring, site_idx, headroom, fuse_mode, use_rht, use_sr, auto_sr, sr_seed,
        need_row, need_col, force_exact_amax, use_sr_col, is_weight, eff_seed_buf,
    )


@_gen9_nvfp4_single_load_delayed_v1.register_fake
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
    eff_seed_buf: torch.Tensor | None = None,
):
    R, C, _ = _gen9_validate_nvfp4_quant_args(x, da, fuse_mode, need_row, need_col)
    _gen9_validate_amax_ring(amax_ring, ref_device=x.device, site_idx=int(site_idx), min_sites=1)
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x.device)
    return _gen9_nvfp4_empty_quant_outputs(x.device, R, C, need_row, need_col)


_gen9_register_sac_effect_op(torch.ops.gb300_lab.gen9_nvfp4_single_load_delayed_v1.default)


def _ac_gen9_nvfp4_single_load_delayed(
    x, da, amax_ring, site_idx, headroom, fuse_mode, use_rht, use_sr, auto_sr, sr_seed,
    need_row, need_col, force_exact_amax, use_sr_col=False, is_weight=False, eff_seed_buf=None,
):
    is_bwd = int(fuse_mode) == 2
    dt = torch.get_autocast_dtype("cuda")
    xc = x if (is_bwd or bool(is_weight)) else _cast_cuda_autocast_fp(x, dt)
    dac = da
    with _gen9_no_autocast():
        return torch.ops.gb300_lab.gen9_nvfp4_single_load_delayed_v1.default(
            xc, dac, amax_ring, site_idx, headroom, fuse_mode, use_rht, use_sr, auto_sr, sr_seed,
            need_row, need_col, force_exact_amax, use_sr_col, is_weight, eff_seed_buf,
        )


def _ac_cpu_gen9_nvfp4_single_load_delayed(
    x, da, amax_ring, site_idx, headroom, fuse_mode, use_rht, use_sr, auto_sr, sr_seed,
    need_row, need_col, force_exact_amax, use_sr_col=False, is_weight=False, eff_seed_buf=None,
):
    is_bwd = int(fuse_mode) == 2
    dt = torch.get_autocast_dtype("cpu")
    xc = x if (is_bwd or bool(is_weight)) else _cast_cpu_autocast_fp(x, dt)
    dac = da
    with _gen9_no_autocast():
        return torch.ops.gb300_lab.gen9_nvfp4_single_load_delayed_v1.default(
            xc, dac, amax_ring, site_idx, headroom, fuse_mode, use_rht, use_sr, auto_sr, sr_seed,
            need_row, need_col, force_exact_amax, use_sr_col, is_weight, eff_seed_buf,
        )


_GEN9_AUTOCAST_LIB.impl("gen9_nvfp4_single_load_delayed_v1", _ac_gen9_nvfp4_single_load_delayed, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_nvfp4_single_load_delayed_v1", _ac_cpu_gen9_nvfp4_single_load_delayed, "AutocastCPU")


@torch.library.custom_op(
    "gb300_lab::gen9_begin_delayed_site_v1",
    mutates_args=(),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _gen9_begin_delayed_site_v1(
    amax_ring: torch.Tensor,
    act_ref: torch.Tensor,
    site_idx: int,
    force_exact_amax: bool,
    draw_sr: bool,
    use_gpu_seed_eager: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pass-1 `_EffectType.ORDERED` (`MUST_SAVE`) planner (#1672-1, #1733-2): captures Pass-1 exact/delayed decision,
    `4B` `slot_snap` (carrying GC-safe `live_ring_spec` + `"consumed"` flag), and `4B` `eff_seed_buf`."""
    s_idx = int(site_idx)
    _gen9_validate_amax_ring(amax_ring, site_idx=s_idx, min_sites=1)
    bmeta = _gen9_get_snap_meta(amax_ring)
    is_bwd_snap = bool(bmeta is not None and bmeta.get("is_bwd_snap", False))
    snap_seeded_mask = int(bmeta.get("snap_seeded_mask", 0)) if bmeta is not None else 0
    live_r = _gen9_resolve_live_ring(amax_ring)
    read_src = _gen9_strip_ring_trailer(amax_ring) if (live_r is None or is_bwd_snap) else live_r
    if s_idx >= int(read_src.shape[0]):
        raise ValueError(f"site_idx={s_idx} out of range for logical ring sites={int(read_src.shape[0])}")

    def _build_plan():
        sd = (
            bool(snap_seeded_mask & (1 << s_idx))
            if (live_r is None or is_bwd_snap)
            else _gen9_is_ring_site_seeded_runtime(live_r, s_idx)
        )
        ux = bool(force_exact_amax) or (not sd)
        with torch.inference_mode(False):
            ssnap = read_src[s_idx, 4:5].clone()
        sbuf = _gen9_sr_seed_buf_for_tensor(amax_ring)
        # #1857-2b: `plan_del` already records/replays `ebuf`; never push a nested unread `"eff_sr"` record!
        ebuf = _gen9_draw_eff_sr_seed_impl(sbuf, bool(draw_sr), bool(use_gpu_seed_eager), record_ckpt=False)
        return (bool(ux), ssnap, ebuf)

    (ux, ssnap, ebuf), replayed = _gen9_ckpt_replay_or_record("plan_del", _build_plan)
    if replayed:
        with torch.inference_mode(False):
            ssnap = ssnap.clone()
    act_empty = int(act_ref.numel()) == 0
    pre_sup = bool(replayed or act_empty or (live_r is None) or _gen9_is_ckpt_recomputing())
    _gen9_set_snap_meta(
        ssnap,
        {
            "live_ring_spec": _gen9_make_live_ring_spec(live_r) if (live_r is not None and not pre_sup) else None,
            "consumed": bool(pre_sup),
        },
    )
    seq_id = 0 if pre_sup else next(_GEN9_PLAN_SEQ)
    with torch.inference_mode(False):
        meta = torch.tensor(
            [int(seq_id), int(ux), int(pre_sup)],
            device="cpu",
            dtype=torch.int64,
        )
    return meta, ssnap, ebuf


@_gen9_begin_delayed_site_v1.register_fake
def _(
    amax_ring: torch.Tensor,
    act_ref: torch.Tensor,
    site_idx: int,
    force_exact_amax: bool,
    draw_sr: bool,
    use_gpu_seed_eager: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _gen9_validate_amax_ring(amax_ring, site_idx=int(site_idx), min_sites=1)
    return (
        torch.empty((3,), device="cpu", dtype=torch.int64),
        torch.empty((1,), device=amax_ring.device, dtype=torch.int32),
        torch.empty((1,), device=amax_ring.device, dtype=torch.int32),
    )


_gen9_register_sac_effect_op(torch.ops.gb300_lab.gen9_begin_delayed_site_v1.default)


@torch.library.custom_op(
    "gb300_lab::gen9_exec_delayed_snap_v1",
    mutates_args=(),
)
def _gen9_exec_delayed_snap_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    plan_meta: torch.Tensor,
    slot_snap: torch.Tensor,
    eff_seed_buf: torch.Tensor,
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
    target_ring_snap: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`mutates_args=()` recomputable delayed NVFP4 executor (`amax_ring._version == 0`, GC-bound `"consumed"` flag,
    plus optional `target_ring_snap` so compiled `gen9_exec_delayed_planned_v1` redirects mutate caller's ring B, #1825-2e, #1857-1d)."""
    if plan_meta.device.type != "cpu" or plan_meta.dtype != torch.int64 or plan_meta.numel() < 3:
        raise ValueError(f"Expected cpu int64[>=3] plan_meta, got {plan_meta.dtype} {tuple(plan_meta.shape)}@{plan_meta.device}")
    if slot_snap.dtype != torch.int32 or slot_snap.numel() < 1 or slot_snap.device != x.device:
        raise ValueError(f"Expected int32[>=1] slot_snap on {x.device}, got {slot_snap.dtype} {tuple(slot_snap.shape)}@{slot_snap.device}")
    if target_ring_snap is not None:
        _gen9_validate_amax_ring(target_ring_snap, ref_device=x.device, site_idx=int(site_idx), min_sites=1)
    seq_id = int(plan_meta[0].item())
    ux = bool(int(plan_meta[1].item()))
    pre_sup = bool(int(plan_meta[2].item()))
    # #1857-1d: Consume `seq_id` uniformly on BOTH original and cloned `slot_snap` so clone replay never commits twice!
    seq_consumed = _gen9_consume_plan_seq(seq_id) if seq_id > 0 else True
    smeta = _gen9_get_snap_meta(slot_snap)
    if smeta is not None:
        was_consumed = bool(seq_consumed or smeta.get("consumed", False))
        smeta["consumed"] = True
        if target_ring_snap is not None:
            tmeta = _gen9_get_snap_meta(target_ring_snap)
            live_r = (
                _gen9_lookup_live_ring_spec(tmeta.get("live_ring_spec"))
                if (tmeta is not None and not was_consumed and not pre_sup)
                else None
            )
            if live_r is not None and _gen9_views_overlap(live_r, target_ring_snap):
                live_r = None
        else:
            live_r = _gen9_lookup_live_ring_spec(smeta.get("live_ring_spec")) if (not was_consumed and not pre_sup) else None
        if live_r is not None and _gen9_views_overlap(live_r, slot_snap):
            live_r = None
    elif target_ring_snap is not None:
        was_consumed = bool(seq_consumed)
        tmeta = _gen9_get_snap_meta(target_ring_snap)
        live_r = (
            _gen9_lookup_live_ring_spec(tmeta.get("live_ring_spec"))
            if (tmeta is not None and not was_consumed and not pre_sup)
            else None
        )
        if live_r is not None and _gen9_views_overlap(live_r, target_ring_snap):
            live_r = None
    else:
        was_consumed = True
        live_r = None
    return _impl_gen9_nvfp4_single_load_delayed(
        x, da, slot_snap, site_idx, headroom, fuse_mode, use_rht, use_sr, False, 0,
        need_row, need_col, force_exact_amax, use_sr_col, is_weight, eff_seed_buf,
        plan_use_exact=ux,
        plan_slot_snap=slot_snap,
        plan_suppress=(pre_sup or was_consumed or (live_r is None) or _gen9_is_ckpt_recomputing()),
        live_ring_override=live_r,
        has_live_override=True,
    )


@_gen9_exec_delayed_snap_v1.register_fake
def _(
    x, da, plan_meta, slot_snap, eff_seed_buf, site_idx, headroom, fuse_mode,
    use_rht, use_sr, need_row, need_col, force_exact_amax, use_sr_col=False, is_weight=False, target_ring_snap=None,
):
    R, C, _ = _gen9_validate_nvfp4_quant_args(x, da, fuse_mode, need_row, need_col)
    if int(site_idx) < 0:
        raise ValueError(f"site_idx={site_idx} must be >= 0")
    if plan_meta.device.type != "cpu" or plan_meta.dtype != torch.int64 or plan_meta.numel() < 3:
        raise ValueError("Invalid plan_meta")
    if slot_snap.dtype != torch.int32 or slot_snap.numel() < 1 or slot_snap.device != x.device:
        raise ValueError("Invalid slot_snap")
    if target_ring_snap is not None:
        _gen9_validate_amax_ring(target_ring_snap, ref_device=x.device, site_idx=int(site_idx), min_sites=1)
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x.device)
    return _gen9_nvfp4_empty_quant_outputs(x.device, R, C, need_row, need_col)


def _ac_gen9_exec_delayed_snap(
    x, da, plan_meta, slot_snap, eff_seed_buf, site_idx, headroom, fuse_mode,
    use_rht, use_sr, need_row, need_col, force_exact_amax, use_sr_col=False, is_weight=False, target_ring_snap=None,
):
    is_bwd = int(fuse_mode) == 2
    dt = torch.get_autocast_dtype("cuda")
    xc = x if (is_bwd or bool(is_weight)) else _cast_cuda_autocast_fp(x, dt)
    dac = da
    with _gen9_no_autocast():
        return _gen9_exec_delayed_snap_v1(
            xc, dac, plan_meta, slot_snap, eff_seed_buf, site_idx, headroom, fuse_mode,
            use_rht, use_sr, need_row, need_col, force_exact_amax, use_sr_col, is_weight, target_ring_snap,
        )


def _ac_cpu_gen9_exec_delayed_snap(
    x, da, plan_meta, slot_snap, eff_seed_buf, site_idx, headroom, fuse_mode,
    use_rht, use_sr, need_row, need_col, force_exact_amax, use_sr_col=False, is_weight=False, target_ring_snap=None,
):
    is_bwd = int(fuse_mode) == 2
    dt = torch.get_autocast_dtype("cpu")
    xc = x if (is_bwd or bool(is_weight)) else _cast_cpu_autocast_fp(x, dt)
    dac = da
    with _gen9_no_autocast():
        return _gen9_exec_delayed_snap_v1(
            xc, dac, plan_meta, slot_snap, eff_seed_buf, site_idx, headroom, fuse_mode,
            use_rht, use_sr, need_row, need_col, force_exact_amax, use_sr_col, is_weight, target_ring_snap,
        )


_GEN9_AUTOCAST_LIB.impl("gen9_exec_delayed_snap_v1", _ac_gen9_exec_delayed_snap, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_exec_delayed_snap_v1", _ac_cpu_gen9_exec_delayed_snap, "AutocastCPU")
_gen9_mark_fx_impure_recomputable("gen9_exec_delayed_snap_v1")


@torch.library.custom_op(
    "gb300_lab::gen9_exec_delayed_planned_v1",
    mutates_args=("amax_ring",),
)
def _gen9_exec_delayed_planned_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    amax_ring: torch.Tensor,
    plan_meta: torch.Tensor,
    slot_snap: torch.Tensor,
    eff_seed_buf: torch.Tensor,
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
    if plan_meta.device.type != "cpu" or plan_meta.dtype != torch.int64 or plan_meta.numel() < 3:
        raise ValueError(f"Expected cpu int64[>=3] plan_meta, got {plan_meta.dtype} {tuple(plan_meta.shape)}@{plan_meta.device}")
    if slot_snap.dtype != torch.int32 or slot_snap.numel() < 1 or slot_snap.device != x.device:
        raise ValueError(f"Expected int32[>=1] slot_snap on {x.device}, got {slot_snap.dtype} {tuple(slot_snap.shape)}@{slot_snap.device}")
    ux = bool(int(plan_meta[1].item()))
    pre_sup = bool(int(plan_meta[2].item()))
    smeta = _gen9_get_snap_meta(slot_snap)
    if smeta is not None:
        is_recomp = bool(smeta.get("consumed", False))
        smeta["consumed"] = True
    else:
        seq_id = int(plan_meta[0].item())
        is_recomp = _gen9_consume_plan_seq(seq_id)
    return _impl_gen9_nvfp4_single_load_delayed(
        x, da, amax_ring, site_idx, headroom, fuse_mode, use_rht, use_sr, False, 0,
        need_row, need_col, force_exact_amax, use_sr_col, is_weight, eff_seed_buf,
        plan_use_exact=ux,
        plan_slot_snap=slot_snap,
        plan_suppress=(pre_sup or is_recomp or _gen9_is_ckpt_recomputing()),
    )


@_gen9_exec_delayed_planned_v1.register_fake
def _(
    x, da, amax_ring, plan_meta, slot_snap, eff_seed_buf, site_idx, headroom, fuse_mode,
    use_rht, use_sr, need_row, need_col, force_exact_amax, use_sr_col=False, is_weight=False,
):
    R, C, _ = _gen9_validate_nvfp4_quant_args(x, da, fuse_mode, need_row, need_col)
    _gen9_validate_amax_ring(amax_ring, ref_device=x.device, site_idx=int(site_idx), min_sites=1)
    if plan_meta.device.type != "cpu" or plan_meta.dtype != torch.int64 or plan_meta.numel() < 3:
        raise ValueError("Invalid plan_meta")
    if slot_snap.dtype != torch.int32 or slot_snap.numel() < 1 or slot_snap.device != x.device:
        raise ValueError("Invalid slot_snap")
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x.device)
    return _gen9_nvfp4_empty_quant_outputs(x.device, R, C, need_row, need_col)


def _ac_gen9_exec_delayed_planned(
    x, da, amax_ring, plan_meta, slot_snap, eff_seed_buf, site_idx, headroom, fuse_mode,
    use_rht, use_sr, need_row, need_col, force_exact_amax, use_sr_col=False, is_weight=False,
):
    is_bwd = int(fuse_mode) == 2
    dt = torch.get_autocast_dtype("cuda")
    xc = x if (is_bwd or bool(is_weight)) else _cast_cuda_autocast_fp(x, dt)
    dac = da
    with _gen9_no_autocast():
        return torch.ops.gb300_lab.gen9_exec_delayed_planned_v1.default(
            xc, dac, amax_ring, plan_meta, slot_snap, eff_seed_buf, site_idx, headroom, fuse_mode,
            use_rht, use_sr, need_row, need_col, force_exact_amax, use_sr_col, is_weight,
        )


def _ac_cpu_gen9_exec_delayed_planned(
    x, da, amax_ring, plan_meta, slot_snap, eff_seed_buf, site_idx, headroom, fuse_mode,
    use_rht, use_sr, need_row, need_col, force_exact_amax, use_sr_col=False, is_weight=False,
):
    is_bwd = int(fuse_mode) == 2
    dt = torch.get_autocast_dtype("cpu")
    xc = x if (is_bwd or bool(is_weight)) else _cast_cpu_autocast_fp(x, dt)
    dac = da
    with _gen9_no_autocast():
        return torch.ops.gb300_lab.gen9_exec_delayed_planned_v1.default(
            xc, dac, amax_ring, plan_meta, slot_snap, eff_seed_buf, site_idx, headroom, fuse_mode,
            use_rht, use_sr, need_row, need_col, force_exact_amax, use_sr_col, is_weight,
        )


_GEN9_AUTOCAST_LIB.impl("gen9_exec_delayed_planned_v1", _ac_gen9_exec_delayed_planned, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_exec_delayed_planned_v1", _ac_cpu_gen9_exec_delayed_planned, "AutocastCPU")


def _compiled_exec_delayed_planned(
    x, da, amax_ring, plan_meta, slot_snap, eff_seed_buf, site_idx, headroom, fuse_mode,
    use_rht, use_sr, need_row, need_col, force_exact_amax, use_sr_col=False, is_weight=False,
):
    _gen9_validate_amax_ring(amax_ring, ref_device=x.device, site_idx=int(site_idx), min_sites=1)
    target_snap = _gen9_snap_bwd_ring_v1(amax_ring, False)
    res = _gen9_exec_delayed_snap_v1(
        x, da, plan_meta, slot_snap, eff_seed_buf, int(site_idx), float(headroom), int(fuse_mode),
        bool(use_rht), bool(use_sr), bool(need_row), bool(need_col), bool(force_exact_amax),
        bool(use_sr_col), bool(is_weight), target_snap,
    )
    _gen9_fence_ring_exec_v1(res[4])
    return res


def _compiled_nvfp4_single_load_delayed(
    x, da, amax_ring, site_idx, headroom, fuse_mode, use_rht, use_sr, auto_sr, sr_seed,
    need_row, need_col, force_exact_amax, use_sr_col=False, is_weight=False, eff_seed_buf=None,
):
    draw = bool(auto_sr and eff_seed_buf is None and (use_sr or (use_sr_col and need_col)))
    plan_meta, slot_snap, eff_buf = _gen9_begin_delayed_site_v1(
        amax_ring, x, int(site_idx), bool(force_exact_amax), draw, True
    )
    if eff_seed_buf is not None:
        _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x.device)
        eff_buf = eff_seed_buf
    elif not auto_sr:
        eff_buf = _gen9_make_host_seed_buf(int(sr_seed), x.device)
    res = _gen9_exec_delayed_snap_v1(
        x, da, plan_meta, slot_snap, eff_buf, int(site_idx), float(headroom), int(fuse_mode),
        bool(use_rht), bool(use_sr), bool(need_row), bool(need_col), bool(force_exact_amax),
        bool(use_sr_col), bool(is_weight),
    )
    _gen9_fence_ring_exec_v1(res[4])
    return res


_gen9_bind_compiled_redirect(_gen9_exec_delayed_planned_v1, _compiled_exec_delayed_planned)
_gen9_bind_compiled_redirect(_gen9_nvfp4_single_load_delayed_v1, _compiled_nvfp4_single_load_delayed)


def _gen9_exec_nvfp4_mlp_single_load_delayed(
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
    *,
    gpu_seed_buf: torch.Tensor | None = None,
    act_ref: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ref = act_ref if act_ref is not None else x
    if (
        _is_plain_eager_tensor(x)
        and _is_plain_eager_tensor(amax_ring)
        and _is_plain_eager_tensor(ref)
        and (int(fuse_mode) != 2 or _is_plain_eager_tensor(da))
    ):
        return _impl_gen9_nvfp4_single_load_delayed(
            x, da, amax_ring, site_idx, headroom, fuse_mode, use_rht, use_sr, auto_sr, sr_seed,
            need_row, need_col, force_exact_amax, use_sr_col, is_weight,
            act_empty=(int(ref.numel()) == 0),
        )
    draw = bool(auto_sr and (use_sr or (use_sr_col and need_col)))
    plan_meta, slot_snap, eff_buf = _gen9_begin_delayed_site_v1(
        amax_ring, ref, int(site_idx), bool(force_exact_amax), draw, True
    )
    if not auto_sr:
        eff_buf = _gen9_make_host_seed_buf(int(sr_seed), x.device)
    res = _gen9_exec_delayed_snap_v1(
        x, da, plan_meta, slot_snap, eff_buf, int(site_idx), float(headroom), int(fuse_mode),
        bool(use_rht), bool(use_sr), bool(need_row), bool(need_col), bool(force_exact_amax),
        bool(use_sr_col), bool(is_weight),
    )
    _gen9_fence_ring_exec_v1(res[4])
    return res


def _impl_gen9_nvfp4_single_load_dual(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ring-less exact 2-pass NVFP4 quantizer with capture-gated `USE_GPU_SEED`, `_CheckpointFrame` FIFO replay,
    `nondeterministic_seeded` AOT safety, 16B pointer alignment, and FP16 spill-free launch kwargs."""
    R, C, fm = _gen9_validate_nvfp4_quant_args(x, da, fuse_mode, need_row, need_col)
    R = int(R)
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x.device)
    if R == 0 or C == 0 or (not need_row and not need_col):
        return _gen9_nvfp4_empty_quant_outputs(x.device, R, C, need_row, need_col, empty_s_global=1e-12)

    if fm == 2:
        prom_bwd = torch.promote_types(x.dtype, da.dtype)
        target_dtype = prom_bwd if prom_bwd.is_floating_point else torch.promote_types(prom_bwd, torch.float32)
    elif bool(is_weight):
        target_dtype = x.dtype if x.dtype.is_floating_point else torch.promote_types(x.dtype, torch.float32)
    else:
        in_dt = _resolve_gen9_input_dtype(x, allow_autocast=True)
        target_dtype = in_dt if in_dt.is_floating_point else torch.promote_types(in_dt, torch.float32)
    xc = _gen9_align16_cuda(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
    dac = _gen9_align16_cuda(da.to(dtype=target_dtype) if da.dtype != target_dtype else da) if fm == 2 else xc
    dev = xc.device

    sr_col_on = bool(use_sr_col) and bool(need_col)
    any_sr = bool(use_sr) or sr_col_on
    sl_kernel = _so_nv4m._nvfp4_single_load_128x128_kernel
    k_gpu_seed = _gen9_kernel_has_arg(sl_kernel, "sr_seed_ptr")
    seed_buf = _gen9_up_gpu_sr_seed_buf(dev) if (k_gpu_seed and xc.is_cuda) else None
    gpu_sr_want = bool(k_gpu_seed and xc.is_cuda and any_sr and auto_sr and _gen9_is_capturing(xc))
    has_stack = bool(_gen9_ckpt_frame_stack())

    if eff_seed_buf is not None:
        if xc.is_cuda and k_gpu_seed:
            eff_seed = 0
            sr_buf_arg: torch.Tensor | None = eff_seed_buf
            gpu_sr_on = any_sr
        else:
            eff_seed = _gen9_extract_eff_seed_int(eff_seed_buf, any_sr)
            sr_buf_arg = seed_buf
            gpu_sr_on = False
    else:
        def _build_sl_dual():
            es = _gen9_next_sr_seed() if (any_sr and auto_sr) else int(sr_seed)
            ss = seed_buf.clone() if (has_stack and gpu_sr_want and seed_buf is not None) else None
            return (int(es), ss)

        (eff_seed, seed_snap), _ = _gen9_ckpt_replay_or_record("sl_dual", _build_sl_dual)
        sr_buf_arg = seed_snap if seed_snap is not None else seed_buf
        gpu_sr_on = bool(k_gpu_seed and ((seed_snap is not None) or gpu_sr_want))

    if _HAS_TRITON and xc.is_cuda and xc.dtype in _TRITON_FP_DTYPES:
        amax_i32 = _gen9_launch_nvfp4_amax_cuda(xc, dac, fm, bool(is_weight))
        scale_mult = (2.5 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
        return _gen9_launch_nvfp4_single_load_cuda(
            xc, dac, amax_i32, amax_i32, scale_mult, fm,
            bool(use_rht), bool(use_sr), sr_col_on, eff_seed,
            bool(need_row), bool(need_col), False, False, bool(is_weight),
            sr_buf_arg, gpu_sr_on,
        )

    py_fn = _so_nv4m._nvfp4_single_load_pytorch_impl
    iw_kw = _gen9_is_weight_kw(py_fn, bool(is_weight))
    with _gen9_no_autocast():
        xc_py = xc.float() if xc.dtype == torch.float64 else xc
        dac_py = dac.float() if dac.dtype == torch.float64 else dac
        q_row, s_row, q_col, s_col, s_global, _ = py_fn(
            xc_py, dac_py, fm, bool(use_rht), bool(use_sr), int(eff_seed) & 0x7FFFFFFF,
            bool(need_row), bool(need_col), s_global_override=None,
            **_gen9_sr_col_kw(sr_col_on), **iw_kw,
        )
    return q_row, s_row, q_col, s_col, s_global


@torch.library.custom_op(
    "gb300_lab::gen9_nvfp4_single_load_dual_v1",
    mutates_args=(),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _gen9_nvfp4_single_load_dual_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_nvfp4_single_load_dual(
        x, da, fuse_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col, is_weight, eff_seed_buf
    )


@_gen9_nvfp4_single_load_dual_v1.register_fake
def _(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
):
    R, C, _ = _gen9_validate_nvfp4_quant_args(x, da, fuse_mode, need_row, need_col)
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x.device)
    return _gen9_nvfp4_empty_quant_outputs(x.device, R, C, need_row, need_col)


# Direct calls to `gen9_nvfp4_single_load_dual_v1` (with `eff_seed_buf=None`) inside `torch.compile(checkpoint(...))`
# are `MUST_SAVE` + `_EffectType.ORDERED` so direct custom_op callers never redraw SR on Pass 2 (#1672-1);
# `_gen9_exec_nvfp4_single_load_dual` routes `4B` `eff_seed_buf` through pure recomputable `gen9_exec_dual_seeded_v1`.
_gen9_register_sac_effect_op(torch.ops.gb300_lab.gen9_nvfp4_single_load_dual_v1.default)


def _ac_gen9_nvfp4_single_load_dual(
    x, da, fuse_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col,
    use_sr_col=False, is_weight=False, eff_seed_buf=None,
):
    is_bwd = int(fuse_mode) == 2
    dt = torch.get_autocast_dtype("cuda")
    xc = x if (is_bwd or bool(is_weight)) else _cast_cuda_autocast_fp(x, dt)
    dac = da
    with _gen9_no_autocast():
        return torch.ops.gb300_lab.gen9_nvfp4_single_load_dual_v1.default(
            xc, dac, fuse_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col,
            use_sr_col, is_weight, eff_seed_buf,
        )


def _ac_cpu_gen9_nvfp4_single_load_dual(
    x, da, fuse_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col,
    use_sr_col=False, is_weight=False, eff_seed_buf=None,
):
    is_bwd = int(fuse_mode) == 2
    dt = torch.get_autocast_dtype("cpu")
    xc = x if (is_bwd or bool(is_weight)) else _cast_cpu_autocast_fp(x, dt)
    dac = da
    with _gen9_no_autocast():
        return torch.ops.gb300_lab.gen9_nvfp4_single_load_dual_v1.default(
            xc, dac, fuse_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col,
            use_sr_col, is_weight, eff_seed_buf,
        )


_GEN9_AUTOCAST_LIB.impl("gen9_nvfp4_single_load_dual_v1", _ac_gen9_nvfp4_single_load_dual, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_nvfp4_single_load_dual_v1", _ac_cpu_gen9_nvfp4_single_load_dual, "AutocastCPU")


@torch.library.custom_op(
    "gb300_lab::gen9_exec_dual_seeded_v1",
    mutates_args=(),
)
def _gen9_exec_dual_seeded_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    eff_seed_buf: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_nvfp4_single_load_dual(
        x, da, fuse_mode, use_rht, use_sr, False, 0, need_row, need_col, use_sr_col, is_weight, eff_seed_buf
    )


@_gen9_exec_dual_seeded_v1.register_fake
def _(
    x, da, eff_seed_buf, fuse_mode, use_rht, use_sr, need_row, need_col, use_sr_col=False, is_weight=False
):
    R, C, _ = _gen9_validate_nvfp4_quant_args(x, da, fuse_mode, need_row, need_col)
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x.device)
    return _gen9_nvfp4_empty_quant_outputs(x.device, R, C, need_row, need_col)


def _ac_gen9_exec_dual_seeded(
    x, da, eff_seed_buf, fuse_mode, use_rht, use_sr, need_row, need_col, use_sr_col=False, is_weight=False
):
    is_bwd = int(fuse_mode) == 2
    dt = torch.get_autocast_dtype("cuda")
    xc = x if (is_bwd or bool(is_weight)) else _cast_cuda_autocast_fp(x, dt)
    dac = da
    with _gen9_no_autocast():
        return _gen9_exec_dual_seeded_v1(
            xc, dac, eff_seed_buf, fuse_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight
        )


def _ac_cpu_gen9_exec_dual_seeded(
    x, da, eff_seed_buf, fuse_mode, use_rht, use_sr, need_row, need_col, use_sr_col=False, is_weight=False
):
    is_bwd = int(fuse_mode) == 2
    dt = torch.get_autocast_dtype("cpu")
    xc = x if (is_bwd or bool(is_weight)) else _cast_cpu_autocast_fp(x, dt)
    dac = da
    with _gen9_no_autocast():
        return _gen9_exec_dual_seeded_v1(
            xc, dac, eff_seed_buf, fuse_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight
        )


_GEN9_AUTOCAST_LIB.impl("gen9_exec_dual_seeded_v1", _ac_gen9_exec_dual_seeded, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_exec_dual_seeded_v1", _ac_cpu_gen9_exec_dual_seeded, "AutocastCPU")


def _gen9_exec_nvfp4_single_load_dual(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    *,
    auto_sr: bool = True,
    sr_seed: int = 0,
    use_sr_col: bool = False,
    is_weight: bool = False,
    gpu_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _is_plain_eager_tensor(x) and (int(fuse_mode) != 2 or _is_plain_eager_tensor(da)):
        return _impl_gen9_nvfp4_single_load_dual(
            x, da, fuse_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col, is_weight
        )
    draw = bool(auto_sr and (use_sr or (use_sr_col and need_col)))
    if auto_sr:
        eff_buf = _gen9_draw_eff_sr_seed_dev_v1(x, draw, False)
    else:
        eff_buf = _gen9_make_host_seed_buf(int(sr_seed), x.device)
    return _gen9_exec_dual_seeded_v1(
        x, da, eff_buf, int(fuse_mode), bool(use_rht), bool(use_sr),
        bool(need_row), bool(need_col), bool(use_sr_col), bool(is_weight),
    )


def _gen9_s2_sr_tail(
    sr_col_on: bool,
    dev: torch.device,
    gpu_seed_capture_only: bool,
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[tuple[Any, ...], tuple[int, ...], dict[str, Any], tuple[Any, ...]]:
    """Upstream stage-2 ``_rmsnorm_nvfp4_single_load_128x128`` SR plumbing -> ``(mid_args, seed_tail, kw, key_extra)``."""
    k = getattr(_so_nv4m, "_rmsnorm_nvfp4_single_load_128x128_kernel", None)
    if not _gen9_kernel_has_arg(k, "sr_seed"):
        if sr_col_on:
            raise RuntimeError("installed second_opt stage-2 NVFP4 kernel has no sr_seed / SR_COL support")
        return (), (), {}, (False, False)
    k_gpu = _gen9_kernel_has_arg(k, "sr_seed_ptr")
    kw: dict[str, Any] = {"SR_COL": True} if sr_col_on else {}
    if eff_seed_buf is not None:
        if k_gpu and dev.type == "cuda":
            gpu_on = bool(sr_col_on)
            if gpu_on:
                kw["USE_GPU_SEED"] = True
            return (eff_seed_buf,), (0,), kw, (k_gpu, gpu_on)
        seed_ov = _gen9_extract_eff_seed_int(eff_seed_buf, sr_col_on)
        if k_gpu:
            buf0 = _gen9_up_gpu_sr_seed_buf(dev)
            if buf0 is None:
                raise RuntimeError("upstream stage-2 kernel takes sr_seed_ptr but _get_gpu_sr_seed_buf is unavailable")
            return (buf0,), (seed_ov,), kw, (k_gpu, False)
        return (), (seed_ov,), kw, (False, False)

    gpu_want = bool(k_gpu and dev.type == "cuda" and sr_col_on and (_gen9_is_capturing(dev) if gpu_seed_capture_only else True))
    seed, snap = _gen9_draw_or_replay_col_seed(sr_col_on, dev, gpu_want, tag="rn_s2")
    mid: tuple[Any, ...] = ()
    gpu_on = False
    if k_gpu:
        buf = snap if snap is not None else _gen9_up_gpu_sr_seed_buf(dev)
        if buf is None:
            raise RuntimeError("upstream stage-2 kernel takes sr_seed_ptr but _get_gpu_sr_seed_buf is unavailable")
        mid = (buf,)
        gpu_on = bool((snap is not None) or gpu_want)
        if gpu_on:
            kw["USE_GPU_SEED"] = True
    return mid, (seed,), kw, (k_gpu, gpu_on)


def _gen9_rmsnorm_nvfp4_pytorch_ref(
    hf: torch.Tensor,
    s_global_row: torch.Tensor,
    s_global_col: torch.Tensor,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    sr_col_on: bool,
    col_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    R, D = hf.shape
    dev = hf.device
    if R == 0 or (not need_row and not need_col):
        qr, sr, qc, sc, _ = _gen9_nvfp4_empty_quant_outputs(dev, R, D, need_row, need_col)
        return qr, sr, qc, sc
    with _gen9_no_autocast():
        if need_row:
            qr, sr, _, _, _, _ = _so_nv4m._nvfp4_single_load_pytorch_impl(
                hf, hf, 0, bool(use_rht), False, int(col_seed) & 0x7FFFFFFF,
                True, False, s_global_override=s_global_row,
            )
            # #1857-3b: When `need_col=True`, CUDA & FakeTensor pad `qr` rows to `_pad_up(R, 64)` (vs `16` when `need_col=False`)!
            if need_col:
                r_pad = _pad_up(int(R), 64)
                if int(qr.shape[0]) < r_pad:
                    qr_u8 = torch.zeros((r_pad, int(D) // 2), device=dev, dtype=torch.uint8)
                    qr_u8[: int(qr.shape[0])].copy_(qr.view(torch.uint8))
                    qr = qr_u8.view(torch.float4_e2m1fn_x2)
        else:
            qr = torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
            sr = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        if need_col:
            # #1825-3b: Always honour explicit `s_global_col` on column quantization even when `use_rht=False`!
            _, _, qc, sc, _, _ = _so_nv4m._nvfp4_single_load_pytorch_impl(
                hf, hf, 0, bool(use_rht), False, int(col_seed) & 0x7FFFFFFF,
                False, True, s_global_override=s_global_col,
                **_gen9_sr_col_kw(sr_col_on),
            )
        else:
            qc = torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
            sc = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
    return qr, sr, qc, sc


def _impl_gen9_nvfp4_rmsnorm_w6(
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
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    R, D = _gen9_validate_rmsnorm_args(x, residual, weight, has_residual, req_d_mult=64)
    R = int(R)
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x.device)
    target_dtype = _resolve_gen9_add_sum_dtype(x, residual if has_residual else None)
    xc = _gen9_align16_cuda(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
    rc = _gen9_align16_cuda(residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual) if has_residual else xc
    wc = _gen9_align16_cuda(weight)
    dev = xc.device

    if (
        _HAS_TRITON
        and xc.is_cuda
        and xc.dtype in _TRITON_FP_DTYPES
        and wc.dtype in _TRITON_FP_DTYPES
        and D <= 4096
        and R > 0
        and (need_row or need_col)
    ):
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(D, 128)
        num_c_atoms = D // 64
        num_r_atoms = R_pad // 64 if need_col else 1

        x_sum_buf = torch.empty((R, D), device=dev, dtype=target_dtype)
        rstd_buf = torch.empty((R,), device=dev, dtype=torch.float32)
        s_global_row = torch.empty((1,), device=dev, dtype=torch.float32)
        s_global_col = torch.empty((1,), device=dev, dtype=torch.float32)

        block_d = triton.next_power_of_2(D)
        block_r = 2 if block_d >= 4096 else 4
        nw_s1 = 8 if block_d >= 2048 else 4
        s1_args = (xc, rc, wc, x_sum_buf, rstd_buf, s_global_row, s_global_col, R)
        s1_kw = {
            "eps": float(eps),
            "D": D,
            "BLOCK_R": block_r,
            "BLOCK_D": block_d,
            "SQRT_D_OVER_MAX": math.sqrt(float(D)) / NVFP4_MAX_PRODUCT,
            "HAS_RESIDUAL": bool(has_residual),
            "USE_RHT": bool(use_rht),
            "num_warps": nw_s1,
        }
        s1_key = ("nv4m_rn_s1", dev.index, xc.dtype, wc.dtype, D, float(eps), bool(has_residual), bool(use_rht), _gen9_int_spec_tag(R))
        _gen9_fast_triton_launch(_so_nv4m._add_rmsnorm_stats_kernel, s1_key, (_ceil_div(R, block_r),), s1_args, s1_kw, dev)

        if need_row:
            q_row_u8 = torch.empty((R_pad, D // 2), device=dev, dtype=torch.uint8)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8)
        else:
            q_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
            s_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        if need_col:
            q_col_u8 = torch.empty((D, R_pad // 2), device=dev, dtype=torch.uint8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)

        q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else xc
        use_ptx = _so_nv4m._is_blackwell_cuda(dev)
        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

        s2_col_sr = bool(use_sr_col) and bool(need_col)
        s2_mid, s2_seed_tail, s2_sr_kw, s2_key_extra = _gen9_s2_sr_tail(s2_col_sr, dev, False, eff_seed_buf)
        s2_nw = 8 if not use_rht else 4
        s2_args = (
            x_sum_buf, rstd_buf, wc, q64_mat, s_global_row, s_global_col,
            q_row_u16, s_row_u32, q_col_u16, s_col_u32,
        ) + s2_mid + (
            R, R_pad, D, num_c_atoms, num_r_atoms,
        ) + s2_seed_tail
        s2_kw = {
            "USE_RHT": bool(use_rht),
            "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "num_warps": s2_nw,
            **s2_sr_kw,
        }
        s2_key = (
            "nv4m_rn_s2",
            s2_col_sr,
            s2_key_extra,
            s2_nw,
            dev.index,
            xc.dtype,
            rstd_buf.dtype,
            wc.dtype,
            s_global_row.dtype,
            s_global_col.dtype,
            bool(use_rht),
            use_ptx,
            bool(need_row),
            bool(need_col),
            _gen9_int_spec_tag(R),
            _gen9_int_spec_tag(R_pad),
            _gen9_int_spec_tag(D),
            _gen9_int_spec_tag(num_c_atoms),
            _gen9_int_spec_tag(num_r_atoms),
        )
        _gen9_fast_triton_launch(
            _so_nv4m._rmsnorm_nvfp4_single_load_128x128_kernel, s2_key, (num_r_tiles, num_c_tiles), s2_args, s2_kw, dev
        )
        return (
            x_sum_buf if store_x_sum else torch.empty((0,), device=dev, dtype=target_dtype),
            rstd_buf if store_rstd else torch.empty((0,), device=dev, dtype=torch.float32),
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_global_row,
            s_global_col,
        )

    if (
        _HAS_TRITON
        and xc.is_cuda
        and xc.dtype in _TRITON_FP_DTYPES
        and wc.dtype in _TRITON_FP_DTYPES
        and D > 4096
        and R > 0
        and (need_row or need_col)
    ):
        # #1825-3c: When `use_sr_col=True` and `need_col=True` at `D > 4096`, legacy `_fused_rmsnorm_nvfp4_quant_v1`
        # is pure RTN and would drop `use_sr_col=True`; compute stats on GPU and dispatch through Stage-2 `SR_COL`!
        if bool(use_sr_col) and bool(need_col):
            with torch.cuda.device(dev), _gen9_no_autocast():
                x_sum_w = (xc.float() + rc.float()).to(dtype=target_dtype) if has_residual else xc
                rstd_w = torch.rsqrt(x_sum_w.float().square().mean(dim=-1) + float(eps))
                w_amax_w = wc.float().abs().max()
                sq_w = math.sqrt(float(D)) / NVFP4_MAX_PRODUCT
                sg_r_w = torch.clamp(w_amax_w * sq_w, min=1e-12).reshape(1)
                sg_c_w = torch.clamp(w_amax_w * ((4.0 if use_rht else 1.0) * sq_w), min=1e-12).reshape(1)
                qr_w, sr_w, qc_w, sc_w = _impl_gen9_nvfp4_rmsnorm_stage2_from_xsum(
                    x_sum_w, rstd_w, wc, sg_r_w, sg_c_w, bool(use_rht), bool(need_row), bool(need_col),
                    True, eff_seed_buf,
                )
                return (
                    (x_sum_w.clone() if (not has_residual) else x_sum_w)
                    if store_x_sum
                    else torch.empty((0,), device=dev, dtype=target_dtype),
                    rstd_w if store_rstd else torch.empty((0,), device=dev, dtype=torch.float32),
                    qr_w, sr_w, qc_w, sc_w, sg_r_w, sg_c_w,
                )
        # Wide-D (>4096) RTN CUDA fallback matches upstream `_fused_rmsnorm_nvfp4_w6_v1`
        with _gen9_no_autocast():
            return _so_nv4m._fused_rmsnorm_nvfp4_quant_v1(
                xc, rc, wc, float(eps),
                bool(has_residual), bool(store_x_sum), bool(store_rstd),
                bool(use_rht), bool(need_row), bool(need_col),
            )

    # Pure PyTorch reference fallback (CPU, float64, R == 0, or need_row == need_col == False): honours `use_sr_col` & ckpt replay!
    acc_dt = torch.float64 if (target_dtype == torch.float64 or wc.dtype == torch.float64) else torch.float32
    with _gen9_no_autocast():
        w_acc = wc.to(acc_dt)
        w_amax = w_acc.abs().max().float()
        sq = math.sqrt(float(D)) / NVFP4_MAX_PRODUCT
        s_global_row = torch.clamp(w_amax * sq, min=1e-12).reshape(1)
        s_global_col = torch.clamp(w_amax * ((4.0 if use_rht else 1.0) * sq), min=1e-12).reshape(1)
        if R == 0:
            qr, sr, qc, sc, _ = _gen9_nvfp4_empty_quant_outputs(dev, 0, D, need_row, need_col)
            return (
                torch.empty((0, D), device=dev, dtype=target_dtype) if store_x_sum else torch.empty((0,), device=dev, dtype=target_dtype),
                torch.empty((0,), device=dev, dtype=torch.float32) if store_rstd else torch.empty((0,), device=dev, dtype=torch.float32),
                qr, sr, qc, sc, s_global_row, s_global_col,
            )
        if has_residual:
            x_sum_t = (
                (xc.double() + rc.double())
                if target_dtype == torch.float64
                else (xc.float() + rc.float()).to(dtype=target_dtype)
            )
            s_acc = x_sum_t.to(acc_dt)
        else:
            x_sum_t = xc.clone() if store_x_sum else torch.empty((0,), device=dev, dtype=target_dtype)
            s_acc = xc.to(acc_dt)
        rstd_acc = torch.rsqrt(s_acc.square().mean(dim=-1) + float(eps))
        rstd_t = rstd_acc.float()
        hf = (s_acc * rstd_acc.unsqueeze(-1) * w_acc.unsqueeze(0)).float()
    s2_col_sr = bool(use_sr_col) and bool(need_col) and (need_row or need_col)
    if eff_seed_buf is not None:
        col_seed = _gen9_extract_eff_seed_int(eff_seed_buf, s2_col_sr)
    else:
        col_seed, _ = _gen9_draw_or_replay_col_seed(s2_col_sr, dev, False, tag="rn_s2")
    qr, sr, qc, sc = _gen9_rmsnorm_nvfp4_pytorch_ref(
        hf, s_global_row, s_global_col, bool(use_rht), bool(need_row), bool(need_col), s2_col_sr, col_seed
    )
    return (
        x_sum_t if store_x_sum else torch.empty((0,), device=dev, dtype=target_dtype),
        rstd_t if store_rstd else torch.empty((0,), device=dev, dtype=torch.float32),
        qr, sr, qc, sc, s_global_row, s_global_col,
    )


@torch.library.custom_op(
    "gb300_lab::gen9_nvfp4_rmsnorm_w6_v1",
    mutates_args=(),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _gen9_nvfp4_rmsnorm_w6_v1(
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
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_nvfp4_rmsnorm_w6(
        x, residual, weight, eps, has_residual, store_x_sum, store_rstd, use_rht,
        need_row, need_col, use_sr_col, eff_seed_buf,
    )


@_gen9_nvfp4_rmsnorm_w6_v1.register_fake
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
    eff_seed_buf: torch.Tensor | None = None,
):
    R, D = _gen9_validate_rmsnorm_args(x, residual, weight, has_residual, req_d_mult=64)
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x.device)
    out_dt = _resolve_gen9_add_sum_dtype(x, residual if has_residual else None)
    dev = x.device
    qr, sr, qc, sc, _ = _gen9_nvfp4_empty_quant_outputs(dev, R, D, need_row, need_col)
    return (
        torch.empty((R, D), device=dev, dtype=out_dt) if store_x_sum else torch.empty((0,), device=dev, dtype=out_dt),
        torch.empty((R,), device=dev, dtype=torch.float32) if store_rstd else torch.empty((0,), device=dev, dtype=torch.float32),
        qr, sr, qc, sc,
        torch.empty((1,), device=dev, dtype=torch.float32),
        torch.empty((1,), device=dev, dtype=torch.float32),
    )


def _ac_gen9_nvfp4_rmsnorm_w6(
    x, residual, weight, eps, has_residual, store_x_sum, store_rstd, use_rht,
    need_row, need_col, use_sr_col=False, eff_seed_buf=None,
):
    dt = _resolve_gen9_add_sum_dtype(x, residual if has_residual else None)
    xc = x.to(dtype=dt) if x.dtype != dt else x
    rc = (residual.to(dtype=dt) if residual.dtype != dt else residual) if has_residual else residual
    with _gen9_no_autocast():
        return _gen9_nvfp4_rmsnorm_w6_v1(
            xc, rc, weight, eps, has_residual, store_x_sum, store_rstd, use_rht,
            need_row, need_col, use_sr_col, eff_seed_buf,
        )


def _ac_cpu_gen9_nvfp4_rmsnorm_w6(
    x, residual, weight, eps, has_residual, store_x_sum, store_rstd, use_rht,
    need_row, need_col, use_sr_col=False, eff_seed_buf=None,
):
    dt = _resolve_gen9_add_sum_dtype(x, residual if has_residual else None)
    xc = x.to(dtype=dt) if x.dtype != dt else x
    rc = (residual.to(dtype=dt) if residual.dtype != dt else residual) if has_residual else residual
    with _gen9_no_autocast():
        return _gen9_nvfp4_rmsnorm_w6_v1(
            xc, rc, weight, eps, has_residual, store_x_sum, store_rstd, use_rht,
            need_row, need_col, use_sr_col, eff_seed_buf,
        )


_GEN9_AUTOCAST_LIB.impl("gen9_nvfp4_rmsnorm_w6_v1", _ac_gen9_nvfp4_rmsnorm_w6, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_nvfp4_rmsnorm_w6_v1", _ac_cpu_gen9_nvfp4_rmsnorm_w6, "AutocastCPU")


def _gen9_exec_nvfp4_mlp_rmsnorm_w6(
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
    *,
    gpu_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _is_plain_eager_tensor(x) and (not has_residual or _is_plain_eager_tensor(residual)) and _is_plain_eager_tensor(weight):
        return _impl_gen9_nvfp4_rmsnorm_w6(
            x, residual, weight, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col, use_sr_col
        )
    draw = bool(use_sr_col and need_col and (need_row or need_col))
    eff_buf = _gen9_draw_eff_sr_seed_dev_v1(x, draw, True)
    return _gen9_nvfp4_rmsnorm_w6_v1(
        x, residual, weight, float(eps),
        bool(has_residual), bool(store_x_sum), bool(store_rstd),
        bool(use_rht), bool(need_row), bool(need_col), bool(use_sr_col), eff_buf,
    )


def _validate_gen9_stage2_args(
    x_sum: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    s_global_row: torch.Tensor,
    s_global_col: torch.Tensor,
) -> tuple[Any, int]:
    if x_sum.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] x_sum, got {tuple(x_sum.shape)}")
    R = x_sum.shape[0]
    D = int(x_sum.shape[1])
    if D <= 0 or (D % 64 != 0):
        raise ValueError(f"Expected D > 0 and D % 64 == 0, got D={D}")
    dev = x_sum.device
    if rstd.ndim != 1 or rstd.shape[0] != R or rstd.device != dev or rstd.dtype != torch.float32:
        raise ValueError(f"Expected float32 rstd ({R},) on {dev}, got {rstd.dtype} {tuple(rstd.shape)} on {rstd.device}")
    if weight.ndim != 1 or int(weight.shape[0]) != D or weight.device != dev:
        raise ValueError(f"Expected weight ({D},) on {dev}, got {tuple(weight.shape)} on {weight.device}")
    if (
        s_global_row.numel() != 1
        or s_global_row.device != dev
        or s_global_row.dtype != torch.float32
        or s_global_col.numel() != 1
        or s_global_col.device != dev
        or s_global_col.dtype != torch.float32
    ):
        raise ValueError("Expected float32 1-element s_global_row / s_global_col on x_sum.device")
    return R, D


def _impl_gen9_nvfp4_rmsnorm_stage2_from_xsum(
    x_sum: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    s_global_row: torch.Tensor,
    s_global_col: torch.Tensor,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    R, D = _validate_gen9_stage2_args(x_sum, rstd, weight, s_global_row, s_global_col)
    R = int(R)
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x_sum.device)
    in_dt = _resolve_gen9_input_dtype(x_sum, allow_autocast=True)
    target_dtype = in_dt if in_dt.is_floating_point else torch.promote_types(in_dt, torch.float32)
    xc = _gen9_align16_cuda(x_sum.to(dtype=target_dtype) if x_sum.dtype != target_dtype else x_sum)
    rstdc = _gen9_align16_cuda(rstd)
    wc = _gen9_align16_cuda(weight)
    sgr = _gen9_align16_cuda(s_global_row)
    sgc = _gen9_align16_cuda(s_global_col)
    dev = xc.device

    if (
        _HAS_TRITON
        and xc.is_cuda
        and xc.dtype in _TRITON_FP_DTYPES
        and wc.dtype in _TRITON_FP_DTYPES
        and R > 0
        and (need_row or need_col)
    ):
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(D, 128)
        num_c_atoms = D // 64
        num_r_atoms = R_pad // 64 if need_col else 1
        if need_row:
            q_row_u8 = torch.empty((R_pad, D // 2), device=dev, dtype=torch.uint8)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8)
        else:
            q_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
            s_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        if need_col:
            q_col_u8 = torch.empty((D, R_pad // 2), device=dev, dtype=torch.uint8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else xc
        use_ptx = _so_nv4m._is_blackwell_cuda(dev)
        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
        s2_col_sr = bool(use_sr_col) and bool(need_col)
        s2_mid, s2_seed_tail, s2_sr_kw, s2_key_extra = _gen9_s2_sr_tail(s2_col_sr, dev, True, eff_seed_buf)
        s2_nw = 8 if not use_rht else 4
        s2_args = (
            xc, rstdc, wc, q64_mat, sgr, sgc,
            q_row_u16, s_row_u32, q_col_u16, s_col_u32,
        ) + s2_mid + (
            R, R_pad, D, num_c_atoms, num_r_atoms,
        ) + s2_seed_tail
        s2_kw = {
            "USE_RHT": bool(use_rht),
            "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "num_warps": s2_nw,
            **s2_sr_kw,
        }
        s2_key = (
            "nv4m_rn_s2",
            s2_col_sr,
            s2_key_extra,
            s2_nw,
            dev.index,
            xc.dtype,
            rstdc.dtype,
            wc.dtype,
            sgr.dtype,
            sgc.dtype,
            bool(use_rht),
            use_ptx,
            bool(need_row),
            bool(need_col),
            _gen9_int_spec_tag(R),
            _gen9_int_spec_tag(R_pad),
            _gen9_int_spec_tag(D),
            _gen9_int_spec_tag(num_c_atoms),
            _gen9_int_spec_tag(num_r_atoms),
        )
        _gen9_fast_triton_launch(
            _so_nv4m._rmsnorm_nvfp4_single_load_128x128_kernel, s2_key, (num_r_tiles, num_c_tiles), s2_args, s2_kw, dev
        )
        return (
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        )

    if R == 0 or (not need_row and not need_col):
        qr, sr, qc, sc, _ = _gen9_nvfp4_empty_quant_outputs(dev, R, D, need_row, need_col)
        return qr, sr, qc, sc
    # Keep `hf` in FP32 matching the CUDA Stage-2 kernel (`y_f32`), accumulating in FP64 when any input is FP64 (#1884-5)
    acc_dt = (
        torch.float64
        if (xc.dtype == torch.float64 or rstdc.dtype == torch.float64 or wc.dtype == torch.float64)
        else torch.float32
    )
    with _gen9_no_autocast():
        hf = (xc.to(acc_dt) * rstdc.to(acc_dt).unsqueeze(-1) * wc.to(acc_dt).unsqueeze(0)).float()
    sr_col_fb = bool(use_sr_col) and bool(need_col)
    if eff_seed_buf is not None:
        seed_fb = _gen9_extract_eff_seed_int(eff_seed_buf, sr_col_fb)
    else:
        seed_fb, _ = _gen9_draw_or_replay_col_seed(sr_col_fb, dev, False, tag="rn_s2")
    return _gen9_rmsnorm_nvfp4_pytorch_ref(hf, sgr, sgc, bool(use_rht), bool(need_row), bool(need_col), sr_col_fb, seed_fb)


@torch.library.custom_op(
    "gb300_lab::gen9_nvfp4_rmsnorm_stage2_v1",
    mutates_args=(),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _gen9_nvfp4_rmsnorm_stage2_v1(
    x_sum: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    s_global_row: torch.Tensor,
    s_global_col: torch.Tensor,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_nvfp4_rmsnorm_stage2_from_xsum(
        x_sum, rstd, weight, s_global_row, s_global_col, use_rht, need_row, need_col, use_sr_col, eff_seed_buf
    )


@_gen9_nvfp4_rmsnorm_stage2_v1.register_fake
def _(
    x_sum, rstd, weight, s_global_row, s_global_col, use_rht,
    need_row, need_col, use_sr_col=False, eff_seed_buf=None,
):
    R, D = _validate_gen9_stage2_args(x_sum, rstd, weight, s_global_row, s_global_col)
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x_sum.device)
    qr, sr, qc, sc, _ = _gen9_nvfp4_empty_quant_outputs(x_sum.device, R, D, need_row, need_col)
    return qr, sr, qc, sc


def _ac_gen9_nvfp4_rmsnorm_stage2(
    x_sum, rstd, weight, s_global_row, s_global_col, use_rht,
    need_row, need_col, use_sr_col=False, eff_seed_buf=None,
):
    dt = torch.get_autocast_dtype("cuda")
    xc = _cast_cuda_autocast_fp(x_sum, dt)
    with _gen9_no_autocast():
        return _gen9_nvfp4_rmsnorm_stage2_v1(
            xc, rstd, weight, s_global_row, s_global_col, use_rht, need_row, need_col, use_sr_col, eff_seed_buf
        )


def _ac_cpu_gen9_nvfp4_rmsnorm_stage2(
    x_sum, rstd, weight, s_global_row, s_global_col, use_rht,
    need_row, need_col, use_sr_col=False, eff_seed_buf=None,
):
    dt = torch.get_autocast_dtype("cpu")
    xc = _cast_cpu_autocast_fp(x_sum, dt)
    with _gen9_no_autocast():
        return _gen9_nvfp4_rmsnorm_stage2_v1(
            xc, rstd, weight, s_global_row, s_global_col, use_rht, need_row, need_col, use_sr_col, eff_seed_buf
        )


_GEN9_AUTOCAST_LIB.impl("gen9_nvfp4_rmsnorm_stage2_v1", _ac_gen9_nvfp4_rmsnorm_stage2, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_nvfp4_rmsnorm_stage2_v1", _ac_cpu_gen9_nvfp4_rmsnorm_stage2, "AutocastCPU")


def _gen9_exec_nvfp4_rmsnorm_stage2_from_xsum(
    x_sum: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    s_global_row: torch.Tensor,
    s_global_col: torch.Tensor,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    *,
    gpu_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        _is_plain_eager_tensor(x_sum)
        and _is_plain_eager_tensor(rstd)
        and _is_plain_eager_tensor(weight)
        and _is_plain_eager_tensor(s_global_row)
        and _is_plain_eager_tensor(s_global_col)
    ):
        return _impl_gen9_nvfp4_rmsnorm_stage2_from_xsum(
            x_sum, rstd, weight, s_global_row, s_global_col, use_rht, need_row, need_col, use_sr_col
        )
    draw = bool(use_sr_col and need_col and (need_row or need_col))
    eff_buf = _gen9_draw_eff_sr_seed_dev_v1(x_sum, draw, False)
    return _gen9_nvfp4_rmsnorm_stage2_v1(
        x_sum, rstd, weight, s_global_row, s_global_col,
        bool(use_rht), bool(need_row), bool(need_col), bool(use_sr_col), eff_buf,
    )


def _impl_gen9_qkv_rmsnorm_nvfp4_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Checkpoint-FIFO-safe, 16B-aligned, `nondeterministic_seeded` wrapper for `nvfp4_qkv` `(Add+)RMSNorm -> NVFP4`."""
    R, D = _gen9_validate_rmsnorm_args(x, residual, weight, has_residual, req_d_mult=64)
    R = int(R)
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x.device)
    target_dtype = _resolve_gen9_add_sum_dtype(x, residual if has_residual else None)
    xc = _gen9_align16_cuda(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
    rc = _gen9_align16_cuda(residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual) if has_residual else xc
    wc = _gen9_align16_cuda(weight)
    dev = xc.device

    sr_col_on = bool(use_sr_col and need_col and R > 0)
    s2_k = getattr(_so_nv4q, "_wave7_rmsnorm_nvfp4_128x128_kernel", None)
    k_gpu = _gen9_kernel_has_arg(s2_k, "sr_seed_ptr")
    use_triton_qkv = bool(
        _HAS_TRITON
        and xc.is_cuda
        and xc.dtype in _TRITON_FP_DTYPES
        and wc.dtype in _TRITON_FP_DTYPES
        and R > 0
        and D > 0
    )
    gpu_want = bool(k_gpu and use_triton_qkv and sr_col_on and _gen9_is_capturing(xc))
    if eff_seed_buf is not None:
        if use_triton_qkv and k_gpu:
            col_seed = 0
            snap = eff_seed_buf
        else:
            col_seed = _gen9_extract_eff_seed_int(eff_seed_buf, sr_col_on)
            snap = None
    else:
        col_seed, snap = _gen9_draw_or_replay_col_seed(sr_col_on, dev, gpu_want, tag="qkv_rn")

    if use_triton_qkv:
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(D, 128)
        num_c_atoms = D // 64
        num_r_atoms = R_pad // 64 if need_col else 1

        x_sum = torch.empty((R, D), device=dev, dtype=target_dtype) if has_residual else torch.empty((0,), device=dev, dtype=target_dtype)
        y_out = torch.empty((R, D), device=dev, dtype=target_dtype) if write_y else torch.empty((0,), device=dev, dtype=target_dtype)
        rstd = torch.empty((R,), device=dev, dtype=torch.float32)
        s_global_row = torch.empty((1,), device=dev, dtype=torch.float32)
        s_global_col = torch.empty((1,), device=dev, dtype=torch.float32)

        q_row_u8 = torch.empty((R_pad, D // 2), device=dev, dtype=torch.uint8) if need_row else _gen9_empty_sentinel(dev, torch.uint8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8) if need_row else _gen9_empty_sentinel(dev, torch.uint8)
        q_col_u8 = torch.empty((D, R_pad // 2), device=dev, dtype=torch.uint8) if need_col else _gen9_empty_sentinel(dev, torch.uint8)
        s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8) if need_col else _gen9_empty_sentinel(dev, torch.uint8)

        block_d = min(4096, triton.next_power_of_2(D))
        block_r = 4 if block_d >= 1024 else 8
        nw1 = 8 if block_d >= 1024 else 4
        s1_args = (xc, rc, wc, x_sum if has_residual else xc, rstd, s_global_row, s_global_col, R)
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
        s1_key = ("qkv_rn_s1", dev.index, xc.dtype, wc.dtype, float(eps), D, block_r, block_d, bool(has_residual), bool(use_rht), nw1, _gen9_int_spec_tag(R))
        _gen9_fast_triton_launch(_so_nv4q._wave7_add_rmsnorm_stats_kernel, s1_key, (_ceil_div(R, block_r),), s1_args, s1_kw, dev)

        if need_row or need_col or write_y:
            q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else xc
            use_ptx = _so_nv4m._is_blackwell_cuda(dev)
            q_row_u16 = q_row_u8.view(torch.uint16) if need_row else (q_col_u8.view(torch.uint16) if need_col else xc)
            s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else (s_col_u8.view(-1).view(torch.uint32) if need_col else rstd)
            q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
            s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
            mid_args: tuple[Any, ...] = ()
            gpu_on = False
            if k_gpu:
                buf = snap if snap is not None else _gen9_up_gpu_sr_seed_buf(dev)
                if buf is None:
                    raise RuntimeError("upstream wave7 stage-2 kernel takes sr_seed_ptr but _get_gpu_sr_seed_buf is unavailable")
                mid_args = (buf,)
                gpu_on = bool(sr_col_on) if eff_seed_buf is not None else bool((snap is not None) or gpu_want)
            s2_nw = 8 if not use_rht else 4
            s2_args = (
                x_sum if has_residual else xc,
                rstd,
                wc,
                q64_mat,
                s_global_row,
                s_global_col,
                y_out if write_y else xc,
                q_row_u16,
                s_row_u32,
                q_col_u16,
                s_col_u32,
            ) + mid_args + (
                R,
                R_pad,
                D,
                num_c_atoms,
                num_r_atoms,
                col_seed,
            )
            s2_kw: dict[str, Any] = {
                "USE_RHT": bool(use_rht),
                "USE_PTX": use_ptx,
                "WRITE_Y": bool(write_y),
                "NEED_ROW": bool(need_row),
                "NEED_COL": bool(need_col),
                "SR_COL": sr_col_on,
                "num_warps": s2_nw,
                **({"USE_GPU_SEED": gpu_on} if k_gpu else {}),
            }
            s2_key = (
                "qkv_rn_s2", dev.index, xc.dtype, rstd.dtype, wc.dtype, bool(use_rht), use_ptx,
                bool(write_y), bool(need_row), bool(need_col), sr_col_on, k_gpu, gpu_on, s2_nw,
                _gen9_int_spec_tag(R), _gen9_int_spec_tag(R_pad), _gen9_int_spec_tag(D),
                _gen9_int_spec_tag(num_c_atoms), _gen9_int_spec_tag(num_r_atoms),
            )
            _gen9_fast_triton_launch(s2_k, s2_key, (num_r_tiles, num_c_tiles), s2_args, s2_kw, dev)
        return (
            x_sum,
            y_out,
            rstd,
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_global_row,
            s_global_col,
        )

    acc_dt = torch.float64 if (target_dtype == torch.float64 or wc.dtype == torch.float64) else torch.float32
    with _gen9_no_autocast():
        w_acc = wc.to(acc_dt)
        w_amax = w_acc.abs().max().float()
        sq = math.sqrt(float(D)) / NVFP4_MAX_PRODUCT
        s_global_row = torch.clamp(w_amax * sq, min=1e-12).reshape(1)
        s_global_col = torch.clamp(w_amax * ((4.0 if use_rht else 1.0) * sq), min=1e-12).reshape(1)
        if R == 0:
            qr, sr, qc, sc, _ = _gen9_nvfp4_empty_quant_outputs(dev, 0, D, need_row, need_col)
            return (
                torch.empty((0, D), device=dev, dtype=target_dtype) if has_residual else torch.empty((0,), device=dev, dtype=target_dtype),
                torch.empty((0, D), device=dev, dtype=target_dtype) if write_y else torch.empty((0,), device=dev, dtype=target_dtype),
                torch.empty((0,), device=dev, dtype=torch.float32),
                qr, sr, qc, sc, s_global_row, s_global_col,
            )
        if has_residual:
            x_sum = (
                (xc.double() + rc.double())
                if target_dtype == torch.float64
                else (xc.float() + rc.float()).to(dtype=target_dtype)
            )
            s_acc = x_sum.to(acc_dt)
        else:
            s_acc = xc.to(acc_dt)
            x_sum = torch.empty((0,), device=dev, dtype=target_dtype)
        rstd_acc = torch.rsqrt(s_acc.square().mean(dim=-1) + float(eps))
        rstd = rstd_acc.float()
        y_acc = s_acc * rstd_acc.unsqueeze(-1) * w_acc.unsqueeze(0)
        yf = y_acc.float()
        y_out = y_acc.to(dtype=target_dtype) if write_y else torch.empty((0,), device=dev, dtype=target_dtype)
    qr, sr, qc, sc = _gen9_rmsnorm_nvfp4_pytorch_ref(
        yf, s_global_row, s_global_col, bool(use_rht), bool(need_row), bool(need_col), sr_col_on, col_seed
    )
    return x_sum, y_out, rstd, qr, sr, qc, sc, s_global_row, s_global_col


@torch.library.custom_op(
    "gb300_lab::gen9_qkv_rmsnorm_nvfp4_v1",
    mutates_args=(),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _gen9_qkv_rmsnorm_nvfp4_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_qkv_rmsnorm_nvfp4_quant(
        x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col, eff_seed_buf
    )


@_gen9_qkv_rmsnorm_nvfp4_v1.register_fake
def _(x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col=False, eff_seed_buf=None):
    R, D = _gen9_validate_rmsnorm_args(x, residual, weight, has_residual, req_d_mult=64)
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x.device)
    out_dt = _resolve_gen9_add_sum_dtype(x, residual if has_residual else None)
    dev = x.device
    qr, sr, qc, sc, _ = _gen9_nvfp4_empty_quant_outputs(dev, R, D, need_row, need_col)
    return (
        torch.empty((R, D), device=dev, dtype=out_dt) if has_residual else torch.empty((0,), device=dev, dtype=out_dt),
        torch.empty((R, D), device=dev, dtype=out_dt) if write_y else torch.empty((0,), device=dev, dtype=out_dt),
        torch.empty((R,), device=dev, dtype=torch.float32),
        qr, sr, qc, sc,
        torch.empty((1,), device=dev, dtype=torch.float32),
        torch.empty((1,), device=dev, dtype=torch.float32),
    )


def _ac_gen9_qkv_rmsnorm_nvfp4(
    x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col=False, eff_seed_buf=None
):
    dt = _resolve_gen9_add_sum_dtype(x, residual if has_residual else None)
    xc = _cast_cuda_autocast_fp(x, dt)
    rc = _cast_cuda_autocast_fp(residual, dt) if has_residual else residual
    with _gen9_no_autocast():
        return _gen9_qkv_rmsnorm_nvfp4_v1(
            xc, rc, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col, eff_seed_buf
        )


def _ac_cpu_gen9_qkv_rmsnorm_nvfp4(
    x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col=False, eff_seed_buf=None
):
    dt = _resolve_gen9_add_sum_dtype(x, residual if has_residual else None)
    xc = _cast_cpu_autocast_fp(x, dt)
    rc = _cast_cpu_autocast_fp(residual, dt) if has_residual else residual
    with _gen9_no_autocast():
        return _gen9_qkv_rmsnorm_nvfp4_v1(
            xc, rc, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col, eff_seed_buf
        )


_GEN9_AUTOCAST_LIB.impl("gen9_qkv_rmsnorm_nvfp4_v1", _ac_gen9_qkv_rmsnorm_nvfp4, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_qkv_rmsnorm_nvfp4_v1", _ac_cpu_gen9_qkv_rmsnorm_nvfp4, "AutocastCPU")


def _gen9_exec_qkv_rmsnorm_nvfp4_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    *,
    gpu_seed_buf: torch.Tensor | None = None,
):
    if _is_plain_eager_tensor(x) and (not has_residual or _is_plain_eager_tensor(residual)) and _is_plain_eager_tensor(weight):
        return _impl_gen9_qkv_rmsnorm_nvfp4_quant(
            x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col
        )
    draw = bool(use_sr_col and need_col)
    eff_buf = _gen9_draw_eff_sr_seed_dev_v1(x, draw, False)
    return _gen9_qkv_rmsnorm_nvfp4_v1(
        x, residual, weight, float(eps), bool(has_residual), bool(write_y),
        bool(use_rht), bool(need_row), bool(need_col), bool(use_sr_col), eff_buf,
    )


def _validate_gen9_batched3_args(
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, pack_mode: int
) -> tuple[Any, int, int]:
    if x0.ndim != 2 or x1.shape != x0.shape or x2.shape != x0.shape:
        raise ValueError(f"Expected 3 identical 2D shapes, got {tuple(x0.shape)}, {tuple(x1.shape)}, {tuple(x2.shape)}")
    if x1.device != x0.device or x2.device != x0.device:
        raise ValueError("Expected x0, x1, x2 on the same device")
    pm = int(pack_mode)
    if pm not in (0, 1):
        raise ValueError(f"Expected pack_mode in (0, 1), got {pm}")
    R = x0.shape[0]
    C = int(x0.shape[1])
    if pm == 0:
        R = int(R)
        if R % 128 != 0 or C % 64 != 0:
            raise ValueError(f"pack_mode=0 requires R % 128 == 0 and C % 64 == 0, got {(R, C)}")
    elif C % 128 != 0:
        raise ValueError(f"pack_mode=1 requires C % 128 == 0, got {(R, C)}")
    return R, C, pm


def _gen9_batched3_shape_outputs(
    dev: torch.device,
    R: Any,
    C: int,
    pm: int,
    need_row: bool,
    need_col: bool,
    sg: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    C_i = int(C)
    num_c_tiles = _ceil_div(C_i, 128)
    num_c_atoms = _ceil_div(C_i, 64)
    sg_out = torch.empty((1,), device=dev, dtype=torch.float32) if sg is None else sg
    if not need_row and not need_col:
        return (
            torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            sg_out,
        )
    R_pad = _gen9_sym_pad_up(R, 64) if need_col else _gen9_sym_pad_up(R, 16)
    num_r_tiles = _gen9_sym_ceil_div(R_pad, 128)
    num_r_atoms = R_pad // 64 if need_col else 1
    if need_row:
        if pm == 0:
            qr = torch.empty((3, R_pad, C_i // 2), device=dev, dtype=torch.float4_e2m1fn_x2)
            sr = torch.empty((3, num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.float8_e4m3fn)
        else:
            qr = torch.empty((R_pad, (3 * C_i) // 2), device=dev, dtype=torch.float4_e2m1fn_x2)
            sr = torch.empty((num_r_tiles * 128, (3 * num_c_atoms) * 4), device=dev, dtype=torch.float8_e4m3fn)
    else:
        qr = torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
        sr = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
    if need_col:
        if pm == 0:
            qc = torch.empty((C_i, (3 * R_pad) // 2), device=dev, dtype=torch.float4_e2m1fn_x2)
            sc = torch.empty((num_c_tiles * 128, (3 * num_r_atoms) * 4), device=dev, dtype=torch.float8_e4m3fn)
        else:
            qc = torch.empty((3 * C_i, R_pad // 2), device=dev, dtype=torch.float4_e2m1fn_x2)
            sc = torch.empty(((3 * num_c_tiles) * 128, num_r_atoms * 4), device=dev, dtype=torch.float8_e4m3fn)
    else:
        qc = torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
        sc = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
    return qr, sr, qc, sc, sg_out


def _impl_gen9_qkv_batched3_delayed(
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
    use_sr_col: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
    *,
    plan_ring_snap: torch.Tensor | None = None,
    plan_recompute: bool = False,
    act_empty: bool = False,
    live_ring_override: torch.Tensor | None = None,
    has_live_override: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s_idx = int(site_idx)
    R, C, pm = _validate_gen9_batched3_args(x0, x1, x2, pack_mode)
    R = int(R)
    if not has_live_override:
        _gen9_validate_amax_ring(amax_ring, ref_device=x0.device, site_idx=s_idx, min_sites=1)
    elif live_ring_override is not None:
        _gen9_validate_amax_ring(live_ring_override, ref_device=x0.device, site_idx=s_idx, min_sites=1)
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x0.device)
    # `pm == 0` is weight mode (Walnut Guardrail #1 / #1631-2: preserve FP32 & BF16 weights)
    if pm == 0:
        prom = torch.promote_types(torch.promote_types(x0.dtype, x1.dtype), x2.dtype)
        target_dtype = prom if prom.is_floating_point else torch.promote_types(prom, torch.float32)
    else:
        in_dt = _resolve_gen9_input_dtype(x0, allow_autocast=True)
        target_dtype = in_dt if in_dt.is_floating_point else torch.promote_types(in_dt, torch.float32)
    c0 = _gen9_align16_cuda(x0.to(dtype=target_dtype) if x0.dtype != target_dtype else x0)
    c1 = _gen9_align16_cuda(x1.to(dtype=target_dtype) if x1.dtype != target_dtype else x1)
    c2 = _gen9_align16_cuda(x2.to(dtype=target_dtype) if x2.dtype != target_dtype else x2)
    dev = c0.device

    bmeta = None if has_live_override else _gen9_get_snap_meta(amax_ring)
    is_bwd_snap = bool(bmeta is not None and bmeta.get("is_bwd_snap", False))
    live_r = live_ring_override if has_live_override else _gen9_resolve_live_ring(amax_ring)
    read_ring = _gen9_strip_ring_trailer(amax_ring) if (live_r is None or is_bwd_snap) else live_r

    sr_col_on = bool(use_sr_col) and bool(need_col)
    any_sr = bool(use_sr or sr_col_on)
    b3_k = getattr(_so_nv4q, "_wave7_nvfp4_batched3_128x128_kernel", None)
    k_gpu = _gen9_kernel_has_arg(b3_k, "sr_seed_ptr")
    use_triton_b3 = bool(_HAS_TRITON and c0.is_cuda and c0.dtype in _TRITON_FP_DTYPES and (need_row or need_col))
    seed_buf = _gen9_up_gpu_sr_seed_buf(dev) if (k_gpu and use_triton_b3) else None
    gpu_want = bool(k_gpu and use_triton_b3 and any_sr and auto_sr and _gen9_is_capturing(c0))
    has_stack = bool(_gen9_ckpt_frame_stack())

    replayed = bool(plan_recompute)
    ring_snap: torch.Tensor | None = plan_ring_snap
    seed_snap: torch.Tensor | None = None
    if eff_seed_buf is not None:
        if ring_snap is None and has_stack:
            ring_snap, rep_eb = _gen9_ckpt_replay_or_record("qkv_b3_ebuf", lambda: read_ring.clone())
            replayed = replayed or rep_eb
        suppress = bool(act_empty or replayed or (live_r is None) or _gen9_is_ckpt_recomputing())
        if use_triton_b3 and k_gpu:
            eff_seed = 0
            seed_snap = eff_seed_buf
        else:
            eff_seed = _gen9_extract_eff_seed_int(eff_seed_buf, bool(any_sr and R > 0 and C > 0))
    else:
        def _build_b3():
            es = _gen9_next_sr_seed() if (any_sr and auto_sr) else int(sr_seed)
            ss = seed_buf.clone() if (has_stack and gpu_want and seed_buf is not None) else None
            rs = read_ring.clone() if has_stack else None
            return (int(es), ss, rs)

        (eff_seed, seed_snap, ring_snap), replayed = _gen9_ckpt_replay_or_record("qkv_b3", _build_b3)
        suppress = bool(act_empty) or (live_r is None) or (True if replayed else _gen9_is_ckpt_recomputing())

    # #1825-1c (:5423): ALWAYS read `slot 4` from `ring_snap` on BOTH first-exec AND replay (so an intervening live-ring
    # update between `begin_batched3_site` and `exec_batched3_snap` NEVER drifts first-exec vs replay scale!), and merge
    # `slot 5` into `live_r` separately when `not suppress`!
    ring_read_src = ring_snap if ring_snap is not None else read_ring
    track_live = (not suppress) and (live_r is not None)

    if R == 0 or C == 0 or (not need_row and not need_col):
        active_f32_e = ring_read_src[s_idx, 4:5].view(torch.float32).to(device=dev)
        sg_e = torch.where(
            active_f32_e > 0.0,
            torch.clamp(active_f32_e * (float(headroom) / NVFP4_MAX_PRODUCT), min=1e-12),
            torch.full_like(active_f32_e, 1.0 / 6.0),
        )
        return _gen9_batched3_shape_outputs(dev, R, C, pm, bool(need_row), bool(need_col), sg_e)

    if use_triton_b3:
        if track_live and live_r is not None and ring_read_src.data_ptr() != live_r.data_ptr():
            with torch.inference_mode(False), torch.cuda.device(dev):
                work_ring = ring_read_src.clone()
            _gen9_ring_zero_slot5(work_ring, s_idx)
            ring_arg = work_ring
            need_slot5_merge = True
        else:
            ring_arg = live_r if (track_live and live_r is not None) else ring_read_src
            need_slot5_merge = False
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(C, 128)
        num_c_atoms = _ceil_div(C, 64)
        num_r_atoms = R_pad // 64 if need_col else 1

        s_glob = torch.empty((1,), device=dev, dtype=torch.float32)
        if need_row:
            if pm == 0:
                qr_u8 = torch.empty((3, R_pad, C // 2), device=dev, dtype=torch.uint8)
                sr_u8 = torch.empty((3, num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8)
            else:
                qr_u8 = torch.empty((R_pad, (3 * C) // 2), device=dev, dtype=torch.uint8)
                sr_u8 = torch.empty((num_r_tiles * 128, (3 * num_c_atoms) * 4), device=dev, dtype=torch.uint8)
        else:
            qr_u8 = _gen9_empty_sentinel(dev, torch.uint8)
            sr_u8 = _gen9_empty_sentinel(dev, torch.uint8)

        if need_col:
            if pm == 0:
                qc_u8 = torch.empty((C, (3 * R_pad) // 2), device=dev, dtype=torch.uint8)
                sc_u8 = torch.empty((num_c_tiles * 128, (3 * num_r_atoms) * 4), device=dev, dtype=torch.uint8)
            else:
                qc_u8 = torch.empty((3 * C, R_pad // 2), device=dev, dtype=torch.uint8)
                sc_u8 = torch.empty(((3 * num_c_tiles) * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8)
        else:
            qc_u8 = _gen9_empty_sentinel(dev, torch.uint8)
            sc_u8 = _gen9_empty_sentinel(dev, torch.uint8)

        q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else c0
        use_ptx = _so_nv4m._is_blackwell_cuda(dev)
        qr_u16 = qr_u8.view(torch.uint16) if need_row else qc_u8.view(torch.uint16)
        sr_u32 = sr_u8.view(-1).view(torch.uint32) if need_row else sc_u8.view(-1).view(torch.uint32)
        qc_u16 = qc_u8.view(torch.uint16) if need_col else qr_u16
        sc_u32 = sc_u8.view(-1).view(torch.uint32) if need_col else sr_u32

        eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if any_sr else 0
        mid_args: tuple[Any, ...] = ()
        gpu_on = False
        if k_gpu:
            buf = seed_snap if seed_snap is not None else seed_buf
            if buf is None:
                raise RuntimeError("upstream batched3 kernel takes sr_seed_ptr but _get_gpu_sr_seed_buf is unavailable")
            mid_args = (buf,)
            gpu_on = any_sr if eff_seed_buf is not None else bool((seed_snap is not None) or gpu_want)

        r_args = (
            c0, c1, c2, q64_mat, ring_arg, s_glob,
            qr_u16, sr_u32, qc_u16, sc_u32,
        ) + mid_args + (
            R, R_pad, C, num_r_tiles, num_c_tiles, num_c_atoms, num_r_atoms,
            s_idx, eff_seed_i, float(headroom) / NVFP4_MAX_PRODUCT,
        )
        nw_b3 = 4 if use_rht else 8
        b3_occ = {} if (pm == 1 and need_row and need_col) else _gen9_occupancy_kw(
            nw_b3, any_sr, c0.dtype
        )
        kw: dict[str, Any] = {
            "PACK_MODE": pm,
            "USE_RHT": bool(use_rht),
            "USE_SR": bool(use_sr),
            "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "TRACK_NEXT_AMAX": not suppress,
            "IS_DELAYED": True,
            "SR_COL": sr_col_on,
            "num_warps": nw_b3,
            **({"USE_GPU_SEED": gpu_on} if k_gpu else {}),
            **b3_occ,
        }
        ck_key = (
            "qkv_b3", dev.index, c0.dtype, pm, bool(use_rht), bool(use_sr), use_ptx,
            bool(need_row), bool(need_col), not suppress, sr_col_on, k_gpu, gpu_on,
            _gen9_int_spec_tag(R), _gen9_int_spec_tag(R_pad), _gen9_int_spec_tag(C),
            _gen9_int_spec_tag(num_r_tiles), _gen9_int_spec_tag(num_c_tiles),
            _gen9_int_spec_tag(num_c_atoms), _gen9_int_spec_tag(num_r_atoms),
            _gen9_int_spec_tag(s_idx), _gen9_int_spec_tag(eff_seed_i),
        )
        _gen9_fast_triton_launch(b3_k, ck_key, (num_r_tiles, num_c_tiles, 3), r_args, kw, dev)
        if need_slot5_merge and live_r is not None:
            _gen9_ring_merge_slot5_cuda(live_r, ring_arg, s_idx)
        return (
            qr_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            sr_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            qc_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            sc_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_glob,
        )

    # Pure PyTorch reference fallback (CPU or float64)
    active_f32 = ring_read_src[s_idx, 4:5].view(torch.float32).to(device=dev)
    sg_ov = torch.where(
        active_f32 > 0.0,
        torch.clamp(active_f32 * (float(headroom) / NVFP4_MAX_PRODUCT), min=1e-12),
        torch.full_like(active_f32, 1.0 / 6.0),
    )
    py_fn = _so_nv4m._nvfp4_single_load_pytorch_impl
    iw_w = _gen9_is_weight_kw(py_fn, True)
    with _gen9_no_autocast():
        c0_py = c0.float() if c0.dtype == torch.float64 else c0
        c1_py = c1.float() if c1.dtype == torch.float64 else c1
        c2_py = c2.float() if c2.dtype == torch.float64 else c2
        if pm == 0:
            qrs, srs, post_max = [], [], 0.0
            for m_id, cm in enumerate((c0_py, c1_py, c2_py)):
                m_seed = (int(eff_seed) ^ ((m_id * 0x9E3779B9) & 0xFFFFFFFF)) & 0x7FFFFFFF
                qr_m, sr_m, _, _, _, pm_r = py_fn(
                    cm, cm, 0, bool(use_rht), bool(use_sr), m_seed, bool(need_row), False,
                    s_global_override=sg_ov, **iw_w,
                )
                qrs.append(qr_m)
                srs.append(sr_m)
                post_max = max(post_max, pm_r)
            qr_out = torch.stack(qrs, dim=0) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
            sr_out = torch.stack(srs, dim=0) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
            if need_col:
                w_cat = torch.cat([c0_py, c1_py, c2_py], dim=0)
                _, _, qc_out, sc_out, _, pm_c = py_fn(
                    w_cat, w_cat, 0, bool(use_rht), bool(use_sr), int(eff_seed) & 0x7FFFFFFF,
                    False, True, s_global_override=sg_ov, **_gen9_sr_col_kw(sr_col_on), **iw_w,
                )
                post_max = max(post_max, pm_c)
            else:
                qc_out = torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
                sc_out = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        else:
            g_cat = torch.cat([c0_py, c1_py, c2_py], dim=1)
            qr_out, sr_out, qc_out, sc_out, _, post_max = py_fn(
                g_cat, g_cat, 0, bool(use_rht), bool(use_sr), int(eff_seed) & 0x7FFFFFFF,
                bool(need_row), bool(need_col), s_global_override=sg_ov,
                **_gen9_sr_col_kw(sr_col_on),
            )
        if (not suppress) and (live_r is not None):
            post_i32 = _so_nv4m._float_to_pos_i32(post_max)
            _gen9_ring_update_slot5_cpu(live_r, s_idx, post_i32)
    return qr_out, sr_out, qc_out, sc_out, sg_ov


@torch.library.custom_op(
    "gb300_lab::gen9_qkv_batched3_delayed_v1",
    mutates_args=("amax_ring",),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _gen9_qkv_batched3_delayed_v1(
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
    use_sr_col: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_qkv_batched3_delayed(
        x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
        need_row, need_col, use_sr_col, eff_seed_buf,
    )


@_gen9_qkv_batched3_delayed_v1.register_fake
def _(
    x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
    need_row, need_col, use_sr_col=False, eff_seed_buf=None,
):
    R, C, pm = _validate_gen9_batched3_args(x0, x1, x2, pack_mode)
    _gen9_validate_amax_ring(amax_ring, ref_device=x0.device, site_idx=int(site_idx), min_sites=1)
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x0.device)
    return _gen9_batched3_shape_outputs(x0.device, R, C, pm, bool(need_row), bool(need_col), None)


_gen9_register_sac_effect_op(torch.ops.gb300_lab.gen9_qkv_batched3_delayed_v1.default)


def _ac_gen9_qkv_batched3_delayed(
    x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
    need_row, need_col, use_sr_col=False, eff_seed_buf=None,
):
    dt = torch.get_autocast_dtype("cuda")
    is_w = int(pack_mode) == 0
    c0 = x0 if is_w else _cast_cuda_autocast_fp(x0, dt)
    c1 = x1 if is_w else _cast_cuda_autocast_fp(x1, dt)
    c2 = x2 if is_w else _cast_cuda_autocast_fp(x2, dt)
    with _gen9_no_autocast():
        return torch.ops.gb300_lab.gen9_qkv_batched3_delayed_v1.default(
            c0, c1, c2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
            need_row, need_col, use_sr_col, eff_seed_buf,
        )


def _ac_cpu_gen9_qkv_batched3_delayed(
    x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
    need_row, need_col, use_sr_col=False, eff_seed_buf=None,
):
    dt = torch.get_autocast_dtype("cpu")
    is_w = int(pack_mode) == 0
    c0 = x0 if is_w else _cast_cpu_autocast_fp(x0, dt)
    c1 = x1 if is_w else _cast_cpu_autocast_fp(x1, dt)
    c2 = x2 if is_w else _cast_cpu_autocast_fp(x2, dt)
    with _gen9_no_autocast():
        return torch.ops.gb300_lab.gen9_qkv_batched3_delayed_v1.default(
            c0, c1, c2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
            need_row, need_col, use_sr_col, eff_seed_buf,
        )


_GEN9_AUTOCAST_LIB.impl("gen9_qkv_batched3_delayed_v1", _ac_gen9_qkv_batched3_delayed, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_qkv_batched3_delayed_v1", _ac_cpu_gen9_qkv_batched3_delayed, "AutocastCPU")


@torch.library.custom_op(
    "gb300_lab::gen9_begin_batched3_site_v1",
    mutates_args=(),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _gen9_begin_batched3_site_v1(
    amax_ring: torch.Tensor,
    act_ref: torch.Tensor,
    site_idx: int,
    draw_sr: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    s_idx = int(site_idx)
    _gen9_validate_amax_ring(amax_ring, site_idx=s_idx, min_sites=1)
    bmeta = _gen9_get_snap_meta(amax_ring)
    is_bwd_snap = bool(bmeta is not None and bmeta.get("is_bwd_snap", False))
    live_r = _gen9_resolve_live_ring(amax_ring)
    read_src = _gen9_strip_ring_trailer(amax_ring) if (live_r is None or is_bwd_snap) else live_r
    if s_idx >= int(read_src.shape[0]):
        raise ValueError(f"site_idx={s_idx} out of range for logical ring sites={int(read_src.shape[0])}")
    out_rows = int(amax_ring.shape[0])

    def _build_b3_plan():
        with torch.inference_mode(False):
            dev_ctx = torch.cuda.device(amax_ring.device) if (amax_ring.is_cuda and torch.cuda.is_available()) else contextlib.nullcontext()
            with dev_ctx:
                # #1825-2d (:2438, :5717): ALWAYS match `torch.empty_like(amax_ring)` (`out_rows == amax_ring.shape[0]`)
                # so real & FakeTensor return identical shapes even when `amax_ring` is a `(n_sites+1, 6)` snapshot!
                if int(read_src.shape[0]) == out_rows:
                    rsnap = read_src.clone()
                else:
                    rsnap = torch.empty((out_rows, 6), device=amax_ring.device, dtype=torch.int32)
                    c_rows = min(int(read_src.shape[0]), out_rows)
                    rsnap[:c_rows].copy_(read_src[:c_rows])
                    if c_rows < out_rows:
                        rsnap[c_rows:].zero_()
        sbuf = _gen9_sr_seed_buf_for_tensor(amax_ring)
        # #1857-2b: `plan_b3` already records/replays `ebuf`; never push a nested unread `"eff_sr"` record!
        ebuf = _gen9_draw_eff_sr_seed_impl(sbuf, bool(draw_sr), False, record_ckpt=False)
        return (rsnap, ebuf)

    (rsnap, ebuf), replayed = _gen9_ckpt_replay_or_record("plan_b3", _build_b3_plan)
    if replayed:
        with torch.inference_mode(False):
            rsnap = rsnap.clone()
    act_empty = int(act_ref.numel()) == 0
    pre_sup = bool(replayed or act_empty or (live_r is None) or _gen9_is_ckpt_recomputing())
    _gen9_set_snap_meta(
        rsnap,
        {
            "live_ring_spec": _gen9_make_live_ring_spec(live_r) if (live_r is not None and not pre_sup) else None,
            "consumed": bool(pre_sup),
        },
    )
    seq_id = 0 if pre_sup else next(_GEN9_PLAN_SEQ)
    with torch.inference_mode(False):
        meta = torch.tensor(
            [int(seq_id), int(pre_sup), int(act_empty)],
            device="cpu",
            dtype=torch.int64,
        )
    return meta, rsnap, ebuf


@_gen9_begin_batched3_site_v1.register_fake
def _(amax_ring: torch.Tensor, act_ref: torch.Tensor, site_idx: int, draw_sr: bool):
    _gen9_validate_amax_ring(amax_ring, site_idx=int(site_idx), min_sites=1)
    return (
        torch.empty((3,), device="cpu", dtype=torch.int64),
        torch.empty_like(amax_ring),
        torch.empty((1,), device=amax_ring.device, dtype=torch.int32),
    )


_gen9_register_sac_effect_op(torch.ops.gb300_lab.gen9_begin_batched3_site_v1.default)


@torch.library.custom_op(
    "gb300_lab::gen9_exec_batched3_snap_v1",
    mutates_args=(),
)
def _gen9_exec_batched3_snap_v1(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    plan_meta: torch.Tensor,
    ring_snap: torch.Tensor,
    eff_seed_buf: torch.Tensor,
    site_idx: int,
    headroom: float,
    pack_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    target_ring_snap: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if plan_meta.device.type != "cpu" or plan_meta.dtype != torch.int64 or plan_meta.numel() < 3:
        raise ValueError("Invalid plan_meta")
    _gen9_validate_amax_ring(ring_snap, ref_device=x0.device, site_idx=int(site_idx), min_sites=1)
    if target_ring_snap is not None:
        _gen9_validate_amax_ring(target_ring_snap, ref_device=x0.device, site_idx=int(site_idx), min_sites=1)
    seq_id = int(plan_meta[0].item())
    pre_sup = bool(int(plan_meta[1].item()))
    act_empty = bool(int(plan_meta[2].item()))
    # #1857-1d: Consume `seq_id` uniformly on BOTH original and cloned `ring_snap` so clone replay never commits twice!
    seq_consumed = _gen9_consume_plan_seq(seq_id) if seq_id > 0 else True
    rmeta = _gen9_get_snap_meta(ring_snap)
    if rmeta is not None:
        was_consumed = bool(seq_consumed or rmeta.get("consumed", False))
        rmeta["consumed"] = True
        if target_ring_snap is not None:
            tmeta = _gen9_get_snap_meta(target_ring_snap)
            live_r = (
                _gen9_lookup_live_ring_spec(tmeta.get("live_ring_spec"))
                if (tmeta is not None and not was_consumed and not pre_sup)
                else None
            )
            if live_r is not None and _gen9_views_overlap(live_r, target_ring_snap):
                live_r = None
        else:
            live_r = _gen9_lookup_live_ring_spec(rmeta.get("live_ring_spec")) if (not was_consumed and not pre_sup) else None
        if live_r is not None and _gen9_views_overlap(live_r, ring_snap):
            live_r = None
    elif target_ring_snap is not None:
        was_consumed = bool(seq_consumed)
        tmeta = _gen9_get_snap_meta(target_ring_snap)
        live_r = (
            _gen9_lookup_live_ring_spec(tmeta.get("live_ring_spec"))
            if (tmeta is not None and not was_consumed and not pre_sup)
            else None
        )
        if live_r is not None and _gen9_views_overlap(live_r, target_ring_snap):
            live_r = None
    else:
        was_consumed = True
        live_r = None
    return _impl_gen9_qkv_batched3_delayed(
        x0, x1, x2, ring_snap, site_idx, headroom, pack_mode, use_rht, use_sr, False, 0,
        need_row, need_col, use_sr_col, eff_seed_buf,
        plan_ring_snap=ring_snap,
        plan_recompute=(pre_sup or was_consumed or (live_r is None) or _gen9_is_ckpt_recomputing()),
        act_empty=act_empty,
        live_ring_override=live_r,
        has_live_override=True,
    )


@_gen9_exec_batched3_snap_v1.register_fake
def _(
    x0, x1, x2, plan_meta, ring_snap, eff_seed_buf, site_idx, headroom, pack_mode,
    use_rht, use_sr, need_row, need_col, use_sr_col=False, target_ring_snap=None,
):
    R, C, pm = _validate_gen9_batched3_args(x0, x1, x2, pack_mode)
    _gen9_validate_amax_ring(ring_snap, ref_device=x0.device, site_idx=int(site_idx), min_sites=1)
    if target_ring_snap is not None:
        _gen9_validate_amax_ring(target_ring_snap, ref_device=x0.device, site_idx=int(site_idx), min_sites=1)
    if plan_meta.device.type != "cpu" or plan_meta.dtype != torch.int64 or plan_meta.numel() < 3:
        raise ValueError("Invalid plan_meta")
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x0.device)
    return _gen9_batched3_shape_outputs(x0.device, R, C, pm, bool(need_row), bool(need_col), None)


def _ac_gen9_exec_batched3_snap(
    x0, x1, x2, plan_meta, ring_snap, eff_seed_buf, site_idx, headroom, pack_mode,
    use_rht, use_sr, need_row, need_col, use_sr_col=False, target_ring_snap=None,
):
    dt = torch.get_autocast_dtype("cuda")
    is_w = int(pack_mode) == 0
    c0 = x0 if is_w else _cast_cuda_autocast_fp(x0, dt)
    c1 = x1 if is_w else _cast_cuda_autocast_fp(x1, dt)
    c2 = x2 if is_w else _cast_cuda_autocast_fp(x2, dt)
    with _gen9_no_autocast():
        return _gen9_exec_batched3_snap_v1(
            c0, c1, c2, plan_meta, ring_snap, eff_seed_buf, site_idx, headroom, pack_mode,
            use_rht, use_sr, need_row, need_col, use_sr_col, target_ring_snap,
        )


def _ac_cpu_gen9_exec_batched3_snap(
    x0, x1, x2, plan_meta, ring_snap, eff_seed_buf, site_idx, headroom, pack_mode,
    use_rht, use_sr, need_row, need_col, use_sr_col=False, target_ring_snap=None,
):
    dt = torch.get_autocast_dtype("cpu")
    is_w = int(pack_mode) == 0
    c0 = x0 if is_w else _cast_cpu_autocast_fp(x0, dt)
    c1 = x1 if is_w else _cast_cpu_autocast_fp(x1, dt)
    c2 = x2 if is_w else _cast_cpu_autocast_fp(x2, dt)
    with _gen9_no_autocast():
        return _gen9_exec_batched3_snap_v1(
            c0, c1, c2, plan_meta, ring_snap, eff_seed_buf, site_idx, headroom, pack_mode,
            use_rht, use_sr, need_row, need_col, use_sr_col, target_ring_snap,
        )


_GEN9_AUTOCAST_LIB.impl("gen9_exec_batched3_snap_v1", _ac_gen9_exec_batched3_snap, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_exec_batched3_snap_v1", _ac_cpu_gen9_exec_batched3_snap, "AutocastCPU")
_gen9_mark_fx_impure_recomputable("gen9_exec_batched3_snap_v1")


@torch.library.custom_op(
    "gb300_lab::gen9_exec_batched3_planned_v1",
    mutates_args=("amax_ring",),
)
def _gen9_exec_batched3_planned_v1(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    amax_ring: torch.Tensor,
    plan_meta: torch.Tensor,
    ring_snap: torch.Tensor,
    eff_seed_buf: torch.Tensor,
    site_idx: int,
    headroom: float,
    pack_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if plan_meta.device.type != "cpu" or plan_meta.dtype != torch.int64 or plan_meta.numel() < 3:
        raise ValueError("Invalid plan_meta")
    _gen9_validate_amax_ring(ring_snap, ref_device=x0.device, site_idx=int(site_idx), min_sites=1)
    pre_rep = bool(int(plan_meta[1].item()))
    act_empty = bool(int(plan_meta[2].item()))
    rmeta = _gen9_get_snap_meta(ring_snap)
    if rmeta is not None:
        is_recomp = pre_rep or bool(rmeta.get("consumed", False))
        rmeta["consumed"] = True
    else:
        seq_id = int(plan_meta[0].item())
        is_recomp = pre_rep or _gen9_consume_plan_seq(seq_id)
    return _impl_gen9_qkv_batched3_delayed(
        x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, False, 0,
        need_row, need_col, use_sr_col, eff_seed_buf,
        plan_ring_snap=ring_snap,
        plan_recompute=is_recomp,
        act_empty=act_empty,
    )


@_gen9_exec_batched3_planned_v1.register_fake
def _(
    x0, x1, x2, amax_ring, plan_meta, ring_snap, eff_seed_buf, site_idx, headroom, pack_mode,
    use_rht, use_sr, need_row, need_col, use_sr_col=False,
):
    R, C, pm = _validate_gen9_batched3_args(x0, x1, x2, pack_mode)
    _gen9_validate_amax_ring(amax_ring, ref_device=x0.device, site_idx=int(site_idx), min_sites=1)
    _gen9_validate_amax_ring(ring_snap, ref_device=x0.device, site_idx=int(site_idx), min_sites=1)
    if plan_meta.device.type != "cpu" or plan_meta.dtype != torch.int64 or plan_meta.numel() < 3:
        raise ValueError("Invalid plan_meta")
    _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x0.device)
    return _gen9_batched3_shape_outputs(x0.device, R, C, pm, bool(need_row), bool(need_col), None)


def _ac_gen9_exec_batched3_planned(
    x0, x1, x2, amax_ring, plan_meta, ring_snap, eff_seed_buf, site_idx, headroom, pack_mode,
    use_rht, use_sr, need_row, need_col, use_sr_col=False,
):
    dt = torch.get_autocast_dtype("cuda")
    is_w = int(pack_mode) == 0
    c0 = x0 if is_w else _cast_cuda_autocast_fp(x0, dt)
    c1 = x1 if is_w else _cast_cuda_autocast_fp(x1, dt)
    c2 = x2 if is_w else _cast_cuda_autocast_fp(x2, dt)
    with _gen9_no_autocast():
        return torch.ops.gb300_lab.gen9_exec_batched3_planned_v1.default(
            c0, c1, c2, amax_ring, plan_meta, ring_snap, eff_seed_buf, site_idx, headroom, pack_mode,
            use_rht, use_sr, need_row, need_col, use_sr_col,
        )


def _ac_cpu_gen9_exec_batched3_planned(
    x0, x1, x2, amax_ring, plan_meta, ring_snap, eff_seed_buf, site_idx, headroom, pack_mode,
    use_rht, use_sr, need_row, need_col, use_sr_col=False,
):
    dt = torch.get_autocast_dtype("cpu")
    is_w = int(pack_mode) == 0
    c0 = x0 if is_w else _cast_cpu_autocast_fp(x0, dt)
    c1 = x1 if is_w else _cast_cpu_autocast_fp(x1, dt)
    c2 = x2 if is_w else _cast_cpu_autocast_fp(x2, dt)
    with _gen9_no_autocast():
        return torch.ops.gb300_lab.gen9_exec_batched3_planned_v1.default(
            c0, c1, c2, amax_ring, plan_meta, ring_snap, eff_seed_buf, site_idx, headroom, pack_mode,
            use_rht, use_sr, need_row, need_col, use_sr_col,
        )


_GEN9_AUTOCAST_LIB.impl("gen9_exec_batched3_planned_v1", _ac_gen9_exec_batched3_planned, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_exec_batched3_planned_v1", _ac_cpu_gen9_exec_batched3_planned, "AutocastCPU")


def _compiled_exec_batched3_planned(
    x0, x1, x2, amax_ring, plan_meta, ring_snap, eff_seed_buf, site_idx, headroom, pack_mode,
    use_rht, use_sr, need_row, need_col, use_sr_col=False,
):
    _gen9_validate_amax_ring(amax_ring, ref_device=x0.device, site_idx=int(site_idx), min_sites=1)
    target_snap = _gen9_snap_bwd_ring_v1(amax_ring, False)
    res = _gen9_exec_batched3_snap_v1(
        x0, x1, x2, plan_meta, ring_snap, eff_seed_buf, int(site_idx), float(headroom), int(pack_mode),
        bool(use_rht), bool(use_sr), bool(need_row), bool(need_col), bool(use_sr_col), target_snap,
    )
    _gen9_fence_ring_exec_v1(res[4])
    return res


def _compiled_qkv_batched3_delayed(
    x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
    need_row, need_col, use_sr_col=False, eff_seed_buf=None,
):
    draw = bool(auto_sr and eff_seed_buf is None and (use_sr or (use_sr_col and need_col)))
    plan_meta, rsnap, eff_buf = _gen9_begin_batched3_site_v1(amax_ring, x0, int(site_idx), draw)
    if eff_seed_buf is not None:
        _gen9_validate_opt_eff_seed_buf(eff_seed_buf, x0.device)
        eff_buf = eff_seed_buf
    elif not auto_sr:
        eff_buf = _gen9_make_host_seed_buf(int(sr_seed), x0.device)
    res = _gen9_exec_batched3_snap_v1(
        x0, x1, x2, plan_meta, rsnap, eff_buf, int(site_idx), float(headroom), int(pack_mode),
        bool(use_rht), bool(use_sr), bool(need_row), bool(need_col), bool(use_sr_col),
    )
    _gen9_fence_ring_exec_v1(res[4])
    return res


_gen9_bind_compiled_redirect(_gen9_exec_batched3_planned_v1, _compiled_exec_batched3_planned)
_gen9_bind_compiled_redirect(_gen9_qkv_batched3_delayed_v1, _compiled_qkv_batched3_delayed)


def _gen9_exec_qkv_batched3_delayed(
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
    use_sr_col: bool = False,
    *,
    gpu_seed_buf: torch.Tensor | None = None,
    act_ref: torch.Tensor | None = None,
):
    ref = act_ref if act_ref is not None else x0
    if (
        _is_plain_eager_tensor(x0)
        and _is_plain_eager_tensor(x1)
        and _is_plain_eager_tensor(x2)
        and _is_plain_eager_tensor(amax_ring)
        and _is_plain_eager_tensor(ref)
    ):
        return _impl_gen9_qkv_batched3_delayed(
            x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
            need_row, need_col, use_sr_col, act_empty=(int(ref.numel()) == 0),
        )
    draw = bool(auto_sr and (use_sr or (use_sr_col and need_col)))
    plan_meta, rsnap, eff_buf = _gen9_begin_batched3_site_v1(amax_ring, ref, int(site_idx), draw)
    if not auto_sr:
        eff_buf = _gen9_make_host_seed_buf(int(sr_seed), x0.device)
    res = _gen9_exec_batched3_snap_v1(
        x0, x1, x2, plan_meta, rsnap, eff_buf, int(site_idx), float(headroom), int(pack_mode),
        bool(use_rht), bool(use_sr), bool(need_row), bool(need_col), bool(use_sr_col),
    )
    _gen9_fence_ring_exec_v1(res[4])
    return res


def _gen9_exec_mxfp8_relu2_fwd(h_pre: torch.Tensor, dual_axis: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if h_pre.ndim != 2 or (int(h_pre.shape[1]) % 32 != 0):
        raise ValueError(f"Expected 2D [R, C] h_pre with C % 32 == 0, got {tuple(h_pre.shape)}")
    in_dt = _resolve_gen9_input_dtype(h_pre, allow_autocast=True)
    target_dtype = in_dt if in_dt.is_floating_point else torch.promote_types(in_dt, torch.float32)
    if _use_eager_fastpath(h_pre) and int(h_pre.shape[0]) > 0 and target_dtype in _TRITON_FP_DTYPES:
        hc = _gen9_align16_cuda(h_pre.to(dtype=target_dtype) if h_pre.dtype != target_dtype else h_pre)
        R, C = hc.shape
        R_pad = _pad_up(R, 32)
        nr, nc = _ceil_div(R_pad, 128), _ceil_div(C, 128)
        dev = hc.device
        out_dt = torch.float8_e4m3fn
        q_row = torch.empty((R_pad, C), device=dev, dtype=out_dt)
        s_row_u8 = torch.empty((nr * 128, nc * 4), device=dev, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, R_pad), device=dev, dtype=out_dt)
            s_col_u8 = torch.empty((nc * 128, nr * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = _gen9_empty_sentinel(dev, out_dt)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        ck_key = ("m8_r2_fwd", dev.index, hc.dtype, bool(dual_axis), _gen9_int_spec_tag(R), _gen9_int_spec_tag(R_pad), _gen9_int_spec_tag(C), _gen9_int_spec_tag(nr), _gen9_int_spec_tag(nc))
        _gen9_fast_triton_launch(
            _so_fp8f._mxfp8_relu2_fwd_quant_kernel, ck_key, (nr, nc),
            (hc, q_row, s_row_u8.view(-1), q_col_t if dual_axis else q_row, s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1), R, R_pad, C, nr, nc),
            {"FP8_MAX": FP8_E4M3_MAX, "DUAL_AXIS": bool(dual_axis), "num_warps": 4}, dev,
        )
        return q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu) if dual_axis else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu)
    h_in = h_pre.to(dtype=target_dtype) if h_pre.dtype != target_dtype else h_pre
    with _gen9_no_autocast():
        return _so_fp8f._mxfp8_relu2_fwd_quant_v1(h_in, bool(dual_axis))


def _gen9_exec_mxfp8_relu2_bwd(h_pre: torch.Tensor, da: torch.Tensor, dual_axis: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if h_pre.ndim != 2 or (int(h_pre.shape[1]) % 32 != 0):
        raise ValueError(f"Expected 2D [R, C] h_pre with C % 32 == 0, got {tuple(h_pre.shape)}")
    if da.shape != h_pre.shape or da.device != h_pre.device:
        raise ValueError(f"da {tuple(da.shape)}@{da.device} != h_pre {tuple(h_pre.shape)}@{h_pre.device}")
    # #1733-4: Backward dReLU² NEVER downcasts saved FP32 `h_pre`/`da` under ambient CUDA/CPU autocast!
    prom_bwd = torch.promote_types(h_pre.dtype, da.dtype)
    target_dtype = prom_bwd if prom_bwd.is_floating_point else torch.promote_types(prom_bwd, torch.float32)
    if _use_eager_fastpath(h_pre) and _use_eager_fastpath(da) and int(h_pre.shape[0]) > 0 and target_dtype in _TRITON_FP_DTYPES:
        hc = _gen9_align16_cuda(h_pre.to(dtype=target_dtype) if h_pre.dtype != target_dtype else h_pre)
        dac = _gen9_align16_cuda(da.to(dtype=target_dtype) if da.dtype != target_dtype else da)
        R, C = hc.shape
        R_pad = _pad_up(R, 32)
        nr, nc = _ceil_div(R_pad, 128), _ceil_div(C, 128)
        dev = hc.device
        out_dt = torch.float8_e4m3fn
        q_row = torch.empty((R_pad, C), device=dev, dtype=out_dt)
        s_row_u8 = torch.empty((nr * 128, nc * 4), device=dev, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, R_pad), device=dev, dtype=out_dt)
            s_col_u8 = torch.empty((nc * 128, nr * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = _gen9_empty_sentinel(dev, out_dt)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        ck_key = ("m8_r2_bwd", dev.index, hc.dtype, bool(dual_axis), _gen9_int_spec_tag(R), _gen9_int_spec_tag(R_pad), _gen9_int_spec_tag(C), _gen9_int_spec_tag(nr), _gen9_int_spec_tag(nc))
        _gen9_fast_triton_launch(
            _so_fp8f._mxfp8_relu2_bwd_quant_kernel, ck_key, (nr, nc),
            (hc, dac, q_row, s_row_u8.view(-1), q_col_t if dual_axis else q_row, s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1), R, R_pad, C, nr, nc),
            {"FP8_MAX": FP8_E4M3_MAX, "DUAL_AXIS": bool(dual_axis), "num_warps": 4}, dev,
        )
        return q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu) if dual_axis else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu)
    h_in = h_pre.to(dtype=target_dtype) if h_pre.dtype != target_dtype else h_pre
    da_in = da.to(dtype=target_dtype) if da.dtype != target_dtype else da
    with _gen9_no_autocast():
        return _so_fp8f._mxfp8_relu2_bwd_quant_v1(h_in, da_in, bool(dual_axis))


def _gen9_exec_mxfp8_bhld_to_blc(attn_bhld: torch.Tensor, dual_axis: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if attn_bhld.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, L, D] attn_bhld, got {tuple(attn_bhld.shape)}")
    B_in, H_in, L_in, D_in = attn_bhld.shape
    if int(D_in) <= 0 or (int(D_in) % 32 != 0) or ((int(H_in) * int(D_in)) % 32 != 0):
        raise ValueError(f"Expected attn_bhld D > 0, D % 32 == 0, and (H*D) % 32 == 0, got {tuple(attn_bhld.shape)}")
    in_dt = _resolve_gen9_input_dtype(attn_bhld, allow_autocast=True)
    target_dtype = in_dt if in_dt.is_floating_point else torch.promote_types(in_dt, torch.float32)
    if _use_eager_fastpath(attn_bhld) and int(B_in) > 0 and int(L_in) > 0 and target_dtype in _TRITON_FP_DTYPES:
        xc = attn_bhld.to(dtype=target_dtype) if attn_bhld.dtype != target_dtype else attn_bhld
        # #1733-5: Materialize `_neg_view()` / `_conj()` tensors (`is_neg()` / `is_conj()`) before raw Triton pointer launch!
        if xc.is_neg() or xc.is_conj() or xc.stride(-1) != 1 or ((xc.data_ptr() & 15) != 0):
            xc = _gen9_align16_cuda(xc)
        B, H, L, D = xc.shape
        C = H * D
        R = B * L
        R_pad = _pad_up(R, 32)
        nr, nc = _ceil_div(R_pad, 128), _ceil_div(C, 128)
        dev = xc.device
        out_dt = torch.float8_e4m3fn
        q_row = torch.empty((R_pad, C), device=dev, dtype=out_dt)
        s_row_u8 = torch.empty((nr * 128, nc * 4), device=dev, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, R_pad), device=dev, dtype=out_dt)
            s_col_u8 = torch.empty((nc * 128, nr * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = _gen9_empty_sentinel(dev, out_dt)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        sb, sh, sl, _ = xc.stride()
        ck_key = (
            "m8_bhld_32", dev.index, xc.dtype, D, bool(dual_axis),
            _gen9_int_spec_tag(sb), _gen9_int_spec_tag(sh), _gen9_int_spec_tag(sl),
            _gen9_int_spec_tag(L), _gen9_int_spec_tag(R), _gen9_int_spec_tag(R_pad),
            _gen9_int_spec_tag(C), _gen9_int_spec_tag(nr), _gen9_int_spec_tag(nc),
        )
        _gen9_fast_triton_launch(
            _gen9_mxfp8_quant_bhld_to_blc_32x128_u32_kernel,
            ck_key,
            (nr * 4, nc),
            (
                xc,
                q_row,
                s_row_u8.view(-1).view(torch.uint32),
                q_col_t if dual_axis else q_row,
                s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
                sb, sh, sl,
                L, R, R_pad, C,
                nr, nc,
            ),
            {"D": D, "FP8_MAX": FP8_E4M3_MAX, "DUAL_AXIS": bool(dual_axis), "num_warps": 4},
            dev,
        )
        return q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu) if dual_axis else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu)
    a_in = (attn_bhld.to(dtype=target_dtype) if attn_bhld.dtype != target_dtype else attn_bhld).resolve_conj().resolve_neg()
    with _gen9_no_autocast():
        return _so_a3d._mxfp8_quant_bhld_to_blc_v1(a_in, bool(dual_axis))


def _gen9_exec_rmsnorm_mxfp8_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    dual_axis: bool,
):
    _gen9_validate_rmsnorm_args(x, residual, weight, bool(has_residual), req_d_mult=32)
    dev_ctx = _gen9_safe_cuda_device_ctx(x.device, x)
    # #1733-4: Resolve canonical sum dtype (`fp64` preserved, mixed `(fp16/bf16, fp32)` -> `fp32`) identically on eager & compiled!
    target_dtype = _resolve_gen9_add_sum_dtype(x, residual if has_residual else None)
    x_dt = x.to(dtype=target_dtype) if x.dtype != target_dtype else x
    r_dt = (residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual) if has_residual else x_dt
    if target_dtype == torch.float64 or weight.dtype == torch.float64:
        with dev_ctx, _gen9_no_autocast():
            sd = (x_dt.double() + r_dt.double()) if has_residual else x_dt.double()
            x_sum_d = sd.to(dtype=target_dtype) if has_residual else torch.empty((0,), device=x.device, dtype=target_dtype)
            rstd_d = torch.rsqrt(sd.square().mean(dim=-1) + float(eps))
            yd = sd * rstd_d.unsqueeze(-1) * weight.double().unsqueeze(0)
            y_out_d = yd.to(dtype=target_dtype) if write_y else torch.empty((0,), device=x.device, dtype=target_dtype)
            qr, sr, qc, sc = _gen9_mxfp8_quant_u32_v1(yd.float(), False, True, bool(dual_axis), False)
            return x_sum_d, y_out_d, rstd_d.float(), qr, sr, qc, sc
    if _use_eager_fastpath(x) and (not has_residual or _use_eager_fastpath(residual)) and _is_plain_eager_tensor(weight):
        R, D = int(x.shape[0]), int(x.shape[1])
        if (
            _HAS_TRITON
            and R > 0
            and D > 0
            and target_dtype in _TRITON_FP_DTYPES
            and weight.dtype in _TRITON_FP_DTYPES
            and getattr(_so_nv4q, "_wave7_rmsnorm_mxfp8_1stage_u32_kernel", None) is not None
        ):
            xc = _gen9_align16_cuda(x_dt)
            rc = _gen9_align16_cuda(r_dt) if has_residual else xc
            wc = _gen9_align16_cuda(weight)
            R_pad = _pad_up(R, 32)
            num_r_tiles = _ceil_div(R_pad, 128)
            num_c_tiles = _ceil_div(D, 128)
            dev = xc.device
            out_fp8 = torch.float8_e4m3fn
            x_sum = torch.empty((R, D), device=dev, dtype=target_dtype) if has_residual else _gen9_empty_sentinel(dev, target_dtype)
            y_out = torch.empty((R, D), device=dev, dtype=target_dtype) if write_y else _gen9_empty_sentinel(dev, target_dtype)
            rstd = torch.empty((R,), device=dev, dtype=torch.float32)
            q_row = torch.empty((R_pad, D), device=dev, dtype=out_fp8)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=dev, dtype=torch.uint8)
            if dual_axis:
                q_col_t = torch.empty((D, R_pad), device=dev, dtype=out_fp8)
                s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=dev, dtype=torch.uint8)
            else:
                q_col_t = _gen9_empty_sentinel(dev, out_fp8)
                s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
            m8_args = (
                xc, rc, wc,
                x_sum if has_residual else xc,
                y_out if write_y else xc,
                rstd, q_row, s_row_u8.view(-1).view(torch.uint32),
                q_col_t if dual_axis else q_row,
                s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
                R, R_pad, D, num_r_tiles, num_c_tiles,
            )
            m8_kw = {
                "eps": float(eps),
                "FP8_MAX": FP8_E4M3_MAX,
                "HAS_RESIDUAL": bool(has_residual),
                "WRITE_Y": bool(write_y),
                "DUAL_AXIS": bool(dual_axis),
                "num_warps": 4,
                **({"maxnreg": 128} if not dual_axis else {}),
            }
            m8_key = (
                "g9_rn_mxfp8", dev.index, xc.dtype, rc.dtype, wc.dtype, float(eps),
                bool(has_residual), bool(write_y), bool(dual_axis),
                _gen9_int_spec_tag(R), _gen9_int_spec_tag(R_pad), _gen9_int_spec_tag(D),
                _gen9_int_spec_tag(num_r_tiles), _gen9_int_spec_tag(num_c_tiles),
            )
            _gen9_fast_triton_launch(
                _so_nv4q._wave7_rmsnorm_mxfp8_1stage_u32_kernel, m8_key, (num_r_tiles * 4,), m8_args, m8_kw, dev
            )
            return (
                x_sum, y_out, rstd, q_row, s_row_u8.view(torch.float8_e8m0fnu),
                q_col_t, s_col_u8.view(torch.float8_e8m0fnu) if dual_axis else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu),
            )
        xa = _gen9_align16_cuda(x_dt)
        ra = _gen9_align16_cuda(r_dt) if has_residual else r_dt
        wa = _gen9_align16_cuda(weight)
        with dev_ctx, _gen9_no_autocast():
            return _so_nv4q._exec_rmsnorm_mxfp8_quant(xa, ra, wa, float(eps), bool(has_residual), bool(write_y), bool(dual_axis))
    with dev_ctx, _gen9_no_autocast():
        return _so_nv4q._exec_rmsnorm_mxfp8_quant(x_dt, r_dt, weight, float(eps), bool(has_residual), bool(write_y), bool(dual_axis))


def _impl_gen9_rmsnorm_bwd_multi(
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
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [N, D] tensor for RMSNorm bwd, got {tuple(x.shape)}")
    N = int(x.shape[0])
    D = int(x.shape[1])
    if D <= 0:
        raise ValueError(f"Expected D > 0 for RMSNorm bwd, got D={D}")
    if weight.ndim != 1 or int(weight.shape[0]) != D or weight.device != x.device:
        raise ValueError(f"RMSNorm bwd weight mismatch: {tuple(weight.shape)}@{weight.device} vs ({D},)@{x.device}")
    if rstd.ndim != 1 or int(rstd.shape[0]) != N or rstd.device != x.device or rstd.dtype != torch.float32:
        raise ValueError(f"RMSNorm bwd rstd mismatch: {tuple(rstd.shape)} {rstd.dtype}@{rstd.device} vs ({N},) float32@{x.device}")
    for nm, flag, t in (("dy1", True, dy1), ("dy2", has_dy2, dy2), ("dy3", has_dy3, dy3), ("dy4", has_dy4, dy4), ("dsum", has_dsum, dsum)):
        if flag and (t.shape != x.shape or t.device != x.device):
            raise ValueError(f"RMSNorm bwd {nm} mismatch: {tuple(t.shape)}@{t.device} vs {tuple(x.shape)}@{x.device}")
    # #1704-2: Backward preserves forward's saved `x.dtype` (never downcasting saved FP32 `x` under ambient autocast!)
    target_dtype = x.dtype
    out_dt = torch.float32 if bool(out_fp32) else target_dtype
    if N == 0:
        return torch.empty((0, D), device=x.device, dtype=out_dt), torch.zeros((D,), device=x.device, dtype=weight.dtype)

    rb_kern = getattr(_so_nv4q, "_rmsnorm_bwd_multi_kernel", None)
    triton_ok = (
        _HAS_TRITON
        and x.is_cuda
        and rb_kern is not None
        and D <= 8192
        and target_dtype in _TRITON_FP_DTYPES
        and weight.dtype in _TRITON_FP_DTYPES
        and dy1.dtype in _TRITON_FP_DTYPES
        and (not has_dy2 or dy2.dtype in _TRITON_FP_DTYPES)
        and (not has_dy3 or dy3.dtype in _TRITON_FP_DTYPES)
        and (not has_dy4 or dy4.dtype in _TRITON_FP_DTYPES)
        and (not has_dsum or dsum.dtype in _TRITON_FP_DTYPES)
    )
    if triton_ok:
        xc = _gen9_align16_cuda(x)
        wc = _gen9_align16_cuda(weight)
        dy1c = _gen9_align16_cuda(dy1)
        dy2c = _gen9_align16_cuda(dy2) if has_dy2 else dy1c
        dy3c = _gen9_align16_cuda(dy3) if has_dy3 else dy1c
        dy4c = _gen9_align16_cuda(dy4) if has_dy4 else dy1c
        # Keep `dsum` in its FULL native dtype (e.g. FP32) so `dx_val + dsum` never rounds `dsum` before cancellation (#1672-5a)!
        dsumc = _gen9_align16_cuda(dsum) if has_dsum else dy1c
        rstdc = _gen9_align16_cuda(rstd)
        dx = torch.empty((N, D), device=xc.device, dtype=out_dt)
        BLOCK_D = triton.next_power_of_2(D)
        # #1680-1 + #1736-1 + #1739-2 + #1741-2: Zero-spill launch schedule across ALL `(D <= 8192, xc/wc/dy/dsum/dx)`
        # combinations under both `-O3` and `--regAllocOptLevel=2`:
        # - `BLOCK_D <= 1024`: `nw=4`
        # - `2048 <= BLOCK_D <= 4096`: `nw=8, maxnreg=255`
        # - `BLOCK_D > 4096` with ANY FP32 operand (`xc/wc/out_dt/dy1..4/dsum`): `nw=8, maxnreg=255, ROWS_PER_PROG=1`
        # - `BLOCK_D > 4096` pure FP16/BF16: `nw=16, maxnreg=128`
        any_fp32 = bool(
            xc.dtype == torch.float32
            or wc.dtype == torch.float32
            or out_dt == torch.float32
            or dy1c.dtype == torch.float32
            or (bool(has_dy2) and dy2c.dtype == torch.float32)
            or (bool(has_dy3) and dy3c.dtype == torch.float32)
            or (bool(has_dy4) and dy4c.dtype == torch.float32)
            or (bool(has_dsum) and dsumc.dtype == torch.float32)
        )
        nw = 4 if (BLOCK_D < 1024 or (BLOCK_D == 1024 and not any_fp32)) else (8 if (BLOCK_D <= 4096 or any_fp32) else 16)
        rpp = (
            1
            if (BLOCK_D > 4096 and any_fp32)
            else (max(1, N // 128) if N < 4096 else (16 if N <= 32768 else 32))
        )
        n_progs = triton.cdiv(N, rpp)
        dw_part = torch.empty((n_progs, D), device=xc.device, dtype=torch.float32)
        maxnreg = 255 if nw == 8 else (128 if nw == 16 else None)
        rb_args = (xc, wc, dy1c, dy2c, dy3c, dy4c, dsumc, rstdc, dx, dw_part, N)
        rb_kw = {
            "D": D, "ROWS_PER_PROG": rpp, "BLOCK_D": BLOCK_D,
            "HAS_DY2": bool(has_dy2), "HAS_DY3": bool(has_dy3), "HAS_DY4": bool(has_dy4), "HAS_DSUM": bool(has_dsum),
            "num_warps": nw,
            **({"maxnreg": maxnreg} if maxnreg is not None else {}),
        }
        rb_key = (
            "g9_rnbwd", xc.device.index, xc.dtype, wc.dtype, dy1c.dtype, dy2c.dtype, dy3c.dtype, dy4c.dtype, dsumc.dtype, rstdc.dtype, dx.dtype,
            _gen9_int_spec_tag(N), D, rpp, BLOCK_D, bool(has_dy2), bool(has_dy3), bool(has_dy4), bool(has_dsum), nw, maxnreg,
        )
        _gen9_fast_triton_launch(rb_kern, rb_key, (n_progs,), rb_args, rb_kw, xc.device)
        return dx, dw_part.sum(dim=0).to(dtype=wc.dtype)

    with _gen9_no_autocast():
        use_f64 = bool(
            target_dtype == torch.float64
            or weight.dtype == torch.float64
            or dy1.dtype == torch.float64
            or (has_dy2 and dy2.dtype == torch.float64)
            or (has_dy3 and dy3.dtype == torch.float64)
            or (has_dy4 and dy4.dtype == torch.float64)
            or (has_dsum and dsum.dtype == torch.float64)
        )
        acc_dt = torch.float64 if use_f64 else torch.float32
        xf = x.to(dtype=acc_dt)
        dy_f = dy1.to(dtype=acc_dt)
        if has_dy2:
            dy_f = dy_f + dy2.to(dtype=acc_dt)
        if has_dy3:
            dy_f = dy_f + dy3.to(dtype=acc_dt)
        if has_dy4:
            dy_f = dy_f + dy4.to(dtype=acc_dt)
        rf = rstd.to(dtype=acc_dt).unsqueeze(-1)
        xhat = xf * rf
        dw = (dy_f * xhat).sum(dim=0).to(dtype=weight.dtype).contiguous()
        wdy = dy_f * weight.to(dtype=acc_dt).unsqueeze(0)
        c = (wdy * xhat).mean(dim=-1, keepdim=True)
        dx_f = (wdy - xhat * c) * rf
        if has_dsum:
            dx_f = dx_f + dsum.to(dtype=acc_dt)
        return dx_f.to(dtype=out_dt).contiguous(), dw


@torch.library.custom_op("gb300_lab::gen9_rmsnorm_bwd_multi_v1", mutates_args=())
def _gen9_rmsnorm_bwd_multi_v1(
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
) -> tuple[torch.Tensor, torch.Tensor]:
    return _impl_gen9_rmsnorm_bwd_multi(
        x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum, out_fp32
    )


@_gen9_rmsnorm_bwd_multi_v1.register_fake
def _(
    x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum, out_fp32=False
):
    if x.ndim != 2 or int(x.shape[1]) <= 0:
        raise ValueError(f"Expected 2D [N, D>0] x, got {tuple(x.shape)}")
    D = int(x.shape[1])
    if weight.ndim != 1 or int(weight.shape[0]) != D or weight.device != x.device:
        raise ValueError("RMSNorm bwd weight mismatch")
    if rstd.ndim != 1 or rstd.shape[0] != x.shape[0] or rstd.device != x.device or rstd.dtype != torch.float32:
        raise ValueError("RMSNorm bwd rstd mismatch")
    for nm, flag, t in (("dy1", True, dy1), ("dy2", has_dy2, dy2), ("dy3", has_dy3, dy3), ("dy4", has_dy4, dy4), ("dsum", has_dsum, dsum)):
        if flag and (t.shape != x.shape or t.device != x.device):
            raise ValueError(f"RMSNorm bwd {nm} mismatch")
    out_dt = torch.float32 if bool(out_fp32) else x.dtype
    # #1733-3: Always return contiguous `[N, D]` / `[D]` fake tensors (matching Triton `torch.empty((N, D))` even for strided/transposed `x`).
    return torch.empty((x.shape[0], D), device=x.device, dtype=out_dt), torch.empty((D,), device=weight.device, dtype=weight.dtype)


def _gen9_exec_rmsnorm_bwd_multi(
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
    *,
    out_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        _is_plain_eager_tensor(x)
        and _is_plain_eager_tensor(weight)
        and _is_plain_eager_tensor(rstd)
        and _is_plain_eager_tensor(dy1)
        and (not has_dy2 or _is_plain_eager_tensor(dy2))
        and (not has_dy3 or _is_plain_eager_tensor(dy3))
        and (not has_dy4 or _is_plain_eager_tensor(dy4))
        and (not has_dsum or _is_plain_eager_tensor(dsum))
    ):
        return _impl_gen9_rmsnorm_bwd_multi(
            x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum, out_fp32
        )
    return _gen9_rmsnorm_bwd_multi_v1(
        x, weight, dy1, dy2, dy3, dy4, dsum, rstd,
        bool(has_dy2), bool(has_dy3), bool(has_dy4), bool(has_dsum), bool(out_fp32),
    )


def _impl_gen9_rmsnorm_bwd_asym_kv_dsum(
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
) -> tuple[torch.Tensor, torch.Tensor]:
    M, D = _validate_gen9_asym_pool_args(x, x, weight, False, B, L, n_prefix, T, H, W)
    M_i = int(M)
    if D <= 0:
        raise ValueError(f"Expected D > 0, got D={D}")
    if rstd.ndim != 1 or int(rstd.shape[0]) != M_i or rstd.device != x.device or rstd.dtype != torch.float32:
        raise ValueError(f"Expected float32 rstd ({M_i},) on {x.device}, got {rstd.dtype} {tuple(rstd.shape)} on {rstd.device}")
    s = max(1, int(stride))
    L_kv = int(_gen9_asym_l_kv(int(n_prefix), int(T), int(H), int(W), s))
    M_kv = int(B) * L_kv
    if has_q and (dh_q.shape != (M_i, D) or dh_q.device != x.device):
        raise ValueError(f"AsymKV dh_q mismatch: {tuple(dh_q.shape)}@{dh_q.device} vs {(M_i, D)}@{x.device}")
    if has_k and (dh_kv_k.shape != (M_kv, D) or dh_kv_k.device != x.device):
        raise ValueError(f"AsymKV dh_kv_k mismatch: {tuple(dh_kv_k.shape)}@{dh_kv_k.device} vs {(M_kv, D)}@{x.device}")
    if has_v and (dh_kv_v.shape != (M_kv, D) or dh_kv_v.device != x.device):
        raise ValueError(f"AsymKV dh_kv_v mismatch: {tuple(dh_kv_v.shape)}@{dh_kv_v.device} vs {(M_kv, D)}@{x.device}")
    if has_dsum and (dsum.shape != (M_i, D) or dsum.device != x.device):
        raise ValueError(f"AsymKV dsum mismatch: {tuple(dsum.shape)}@{dsum.device} vs {(M_i, D)}@{x.device}")

    target_dtype = x.dtype
    out_dt = torch.float32 if bool(out_fp32) else target_dtype
    # #1672-4c: Gate empty return strictly on `M == 0` (NEVER on `T == 0`, so `T == 0, n_prefix > 0` preserves prefix grads!)
    if M_i == 0:
        return torch.empty((0, D), device=x.device, dtype=out_dt), torch.zeros((D,), device=x.device, dtype=weight.dtype)

    asym_k = getattr(_so_nv4q, "_wave7_rmsnorm_bwd_asym_kv_dsum_kernel", None)
    triton_ok = (
        _HAS_TRITON
        and x.is_cuda
        and asym_k is not None
        and D <= 8192
        and int(T) > 1
        and int(H) > 0
        and int(W) > 0
        and s in (2, 3, 4)
        and target_dtype in _TRITON_FP_DTYPES
        and weight.dtype in _TRITON_FP_DTYPES
        and (not has_q or dh_q.dtype in _TRITON_FP_DTYPES)
        and (not has_k or dh_kv_k.dtype in _TRITON_FP_DTYPES)
        and (not has_v or dh_kv_v.dtype in _TRITON_FP_DTYPES)
        and (not has_dsum or dsum.dtype in _TRITON_FP_DTYPES)
    )
    if triton_ok:
        xc = _gen9_align16_cuda(x)
        wc = _gen9_align16_cuda(weight)
        rstdc = _gen9_align16_cuda(rstd)
        qa = _gen9_align16_cuda(dh_q) if has_q else xc
        ka = _gen9_align16_cuda(dh_kv_k) if has_k else xc
        va = _gen9_align16_cuda(dh_kv_v) if has_v else xc
        # #1672-5a: Keep `dsum` in native dtype (do NOT downcast FP32 `dsum` to BF16 before adding `dx_val`!)
        dsa = _gen9_align16_cuda(dsum) if has_dsum else xc
        dx = torch.empty((M_i, D), device=xc.device, dtype=out_dt)
        H_k = _ceil_div(int(H), s)
        W_k = _ceil_div(int(W), s)
        BLOCK_D = triton.next_power_of_2(D)
        # #1736-1 + #1739-2 + #1741-2: Zero-spill launch schedule across ALL `(D <= 8192, xc/wc/qa/ka/va/dsa/dx)`
        # combinations under both `-O3` and `--regAllocOptLevel=2`.
        any_fp32 = bool(
            xc.dtype == torch.float32
            or wc.dtype == torch.float32
            or out_dt == torch.float32
            or (bool(has_q) and qa.dtype == torch.float32)
            or (bool(has_k) and ka.dtype == torch.float32)
            or (bool(has_v) and va.dtype == torch.float32)
            or (bool(has_dsum) and dsa.dtype == torch.float32)
        )
        nw = 4 if (BLOCK_D < 1024 or (BLOCK_D == 1024 and not any_fp32)) else (8 if (BLOCK_D <= 4096 or any_fp32) else 16)
        rpp = (
            1
            if (BLOCK_D > 4096 and any_fp32)
            else (max(1, M_i // 128) if M_i < 4096 else (16 if M_i <= 32768 else 32))
        )
        n_progs = triton.cdiv(M_i, rpp)
        dw_part = torch.empty((n_progs, D), device=xc.device, dtype=torch.float32)
        maxnreg = 255 if nw == 8 else (128 if nw == 16 else None)
        ak_args = (
            xc, wc, rstdc, qa, ka, va, dsa, dx, dw_part,
            M_i, int(L), L_kv, int(n_prefix), int(H), int(W), H_k, W_k,
        )
        ak_kw = {
            "D": D, "STRIDE": s, "ROWS_PER_PROG": rpp, "BLOCK_D": BLOCK_D,
            "HAS_Q": bool(has_q), "HAS_K": bool(has_k), "HAS_V": bool(has_v), "HAS_DSUM": bool(has_dsum),
            "num_warps": nw,
            **({"maxnreg": maxnreg} if maxnreg is not None else {}),
        }
        ak_key = (
            "g9_asym_rnbwd", xc.device.index, xc.dtype, wc.dtype, qa.dtype, ka.dtype, va.dtype, dsa.dtype, dx.dtype,
            _gen9_int_spec_tag(M_i), _gen9_int_spec_tag(int(L)), _gen9_int_spec_tag(L_kv), _gen9_int_spec_tag(int(n_prefix)),
            _gen9_int_spec_tag(int(H)), _gen9_int_spec_tag(int(W)), _gen9_int_spec_tag(H_k), _gen9_int_spec_tag(W_k),
            D, s, rpp, BLOCK_D, bool(has_q), bool(has_k), bool(has_v), bool(has_dsum), nw, maxnreg,
        )
        _gen9_fast_triton_launch(asym_k, ak_key, (n_progs,), ak_args, ak_kw, xc.device)
        return dx, dw_part.sum(dim=0).to(dtype=wc.dtype)

    with _gen9_no_autocast():
        use_f64 = bool(
            target_dtype == torch.float64
            or weight.dtype == torch.float64
            or (has_q and dh_q.dtype == torch.float64)
            or (has_k and dh_kv_k.dtype == torch.float64)
            or (has_v and dh_kv_v.dtype == torch.float64)
            or (has_dsum and dsum.dtype == torch.float64)
        )
        acc_dt = torch.float64 if use_f64 else torch.float32
        xf = x.to(dtype=acc_dt)
        dy_tot = dh_q.to(dtype=acc_dt) if has_q else torch.zeros((M_i, D), device=x.device, dtype=acc_dt)
        if has_k or has_v:
            dkv = torch.zeros((M_kv, D), device=x.device, dtype=acc_dt)
            if has_k:
                dkv = dkv + dh_kv_k.to(dtype=acc_dt)
            if has_v:
                dkv = dkv + dh_kv_v.to(dtype=acc_dt)
            dkv_3d = dkv.view(int(B), L_kv, D)
            dy_3d = dy_tot.view(int(B), int(L), D).clone()
            # #1733-1: When `T <= 1` OR `s <= 1` (`stride == 1`) OR `H == 0` / `W == 0`, `L_kv == L` and ALL tokens
            # (`0..L-1`, including frames `1..T-1` at `s == 1`) map 1:1 without pooling!
            if int(T) <= 1 or s <= 1 or int(H) == 0 or int(W) == 0:
                dy_3d = dy_3d + dkv_3d
            else:
                cut = int(n_prefix) + int(H) * int(W)
                dy_3d[:, :cut] = dy_3d[:, :cut] + dkv_3d[:, :cut]
                H_k = _ceil_div(int(H), s)
                W_k = _ceil_div(int(W), s)
                dkv_rest = dkv_3d[:, cut:].reshape(int(B) * (int(T) - 1), H_k, W_k, D)
                yy = torch.arange(int(H), device=x.device)
                xx = torch.arange(int(W), device=x.device)
                hy = yy // s
                wx = xx // s
                cnt_y = torch.minimum(torch.full_like(hy, s), int(H) - hy * s).to(dtype=acc_dt)
                cnt_x = torch.minimum(torch.full_like(wx, s), int(W) - wx * s).to(dtype=acc_dt)
                inv_cnt = (1.0 / (cnt_y[:, None] * cnt_x[None, :])).view(1, int(H), int(W), 1)
                unpool = dkv_rest[:, hy][:, :, wx] * inv_cnt
                dy_3d[:, cut:] = dy_3d[:, cut:] + unpool.reshape(int(B), (int(T) - 1) * int(H) * int(W), D)
            dy_tot = dy_3d.reshape(M_i, D)
        rf = rstd.to(dtype=acc_dt).unsqueeze(-1)
        xhat = xf * rf
        dw = (dy_tot * xhat).sum(dim=0).to(dtype=weight.dtype).contiguous()
        wdy = dy_tot * weight.to(dtype=acc_dt).unsqueeze(0)
        c = (wdy * xhat).mean(dim=-1, keepdim=True)
        dx_f = (wdy - xhat * c) * rf
        if has_dsum:
            # #1672-5a: Add `dsum` in FP32/FP64 BEFORE casting to `out_dt` so near-cancellation never collapses to 0!
            dx_f = dx_f + dsum.to(dtype=acc_dt)
        return dx_f.to(dtype=out_dt).contiguous(), dw


@torch.library.custom_op("gb300_lab::gen9_rmsnorm_bwd_asym_kv_dsum_v1", mutates_args=())
def _gen9_rmsnorm_bwd_asym_kv_dsum_v1(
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
) -> tuple[torch.Tensor, torch.Tensor]:
    return _impl_gen9_rmsnorm_bwd_asym_kv_dsum(
        x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum,
        has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride, out_fp32,
    )


@_gen9_rmsnorm_bwd_asym_kv_dsum_v1.register_fake
def _(
    x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum,
    has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride, out_fp32=False,
):
    M, D = _validate_gen9_asym_pool_args(x, x, weight, False, B, L, n_prefix, T, H, W)
    if D <= 0:
        raise ValueError(f"Expected D > 0, got D={D}")
    if rstd.ndim != 1 or rstd.shape[0] != M or rstd.device != x.device or rstd.dtype != torch.float32:
        raise ValueError("Invalid rstd")
    s = max(1, int(stride))
    M_kv = B * _gen9_asym_l_kv(int(n_prefix), int(T), int(H), int(W), s)
    if has_q and (dh_q.shape != (M, D) or dh_q.device != x.device):
        raise ValueError("Invalid dh_q")
    if has_k and (dh_kv_k.shape != (M_kv, D) or dh_kv_k.device != x.device):
        raise ValueError("Invalid dh_kv_k")
    if has_v and (dh_kv_v.shape != (M_kv, D) or dh_kv_v.device != x.device):
        raise ValueError("Invalid dh_kv_v")
    if has_dsum and (dsum.shape != (M, D) or dsum.device != x.device):
        raise ValueError("Invalid dsum")
    out_dt = torch.float32 if bool(out_fp32) else x.dtype
    # #1733-3: Always return contiguous `[M, D]` / `[D]` fake tensors (matching Triton `torch.empty((M, D))` even for strided `x`).
    return torch.empty((M, D), device=x.device, dtype=out_dt), torch.empty((D,), device=weight.device, dtype=weight.dtype)


def _gen9_exec_rmsnorm_bwd_asym_kv_dsum(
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
    *,
    out_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        _is_plain_eager_tensor(x)
        and _is_plain_eager_tensor(weight)
        and _is_plain_eager_tensor(rstd)
        and (not has_q or _is_plain_eager_tensor(dh_q))
        and (not has_k or _is_plain_eager_tensor(dh_kv_k))
        and (not has_v or _is_plain_eager_tensor(dh_kv_v))
        and (not has_dsum or _is_plain_eager_tensor(dsum))
    ):
        return _impl_gen9_rmsnorm_bwd_asym_kv_dsum(
            x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum,
            has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride, out_fp32,
        )
    return _gen9_rmsnorm_bwd_asym_kv_dsum_v1(
        x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum,
        bool(has_q), bool(has_k), bool(has_v), bool(has_dsum),
        int(B), int(L), int(n_prefix), int(T), int(H), int(W), int(stride), bool(out_fp32),
    )


def _impl_gen9_seed_packed_site(
    amax_ring: torch.Tensor,
    dst_site: int,
    s0: int,
    s1: int,
    s2: int,
    *,
    act_empty: bool = False,
    live_ring_override: torch.Tensor | None = None,
    has_live_override: bool = False,
) -> None:
    dst = int(dst_site)
    i0, i1, i2 = int(s0), int(s1), int(s2)
    req = max(dst, i0, i1, i2) + 1
    if not has_live_override:
        _gen9_validate_amax_ring(amax_ring, min_sites=req)
    elif live_ring_override is not None:
        _gen9_validate_amax_ring(live_ring_override, min_sites=req)
    for idx in (dst, i0, i1, i2):
        if idx < 0:
            raise ValueError(f"Expected non-negative site index, got {idx}")
    live_r = live_ring_override if has_live_override else _gen9_resolve_live_ring(amax_ring)
    if act_empty or (live_r is None) or _gen9_is_ckpt_recomputing():
        return
    capturing = _gen9_is_capturing(live_r)
    if not capturing:
        if _gen9_is_ring_site_seeded_runtime(live_r, dst):
            return
        # #1790-1b: Never seed `dst` (`WQKV`/`DQKV`) from cleared/unseeded source sites (`ring.zero_()` / `reset_nvfp4_amax_ring`)!
        if not (
            _gen9_is_ring_site_seeded_runtime(live_r, i0)
            and _gen9_is_ring_site_seeded_runtime(live_r, i1)
            and _gen9_is_ring_site_seeded_runtime(live_r, i2)
        ):
            return
    did_seed = _gen9_ring_seed_packed_impl(live_r, dst, i0, i1, i2)
    if did_seed and (not capturing):
        _gen9_mark_ring_site_seeded(live_r, dst)


@torch.library.custom_op("gb300_lab::gen9_qkv_seed_packed_site_v1", mutates_args=("amax_ring",))
def _gen9_qkv_seed_packed_site_v1(amax_ring: torch.Tensor, dst_site: int, s0: int, s1: int, s2: int) -> None:
    _impl_gen9_seed_packed_site(amax_ring, dst_site, s0, s1, s2)


@_gen9_qkv_seed_packed_site_v1.register_fake
def _(amax_ring: torch.Tensor, dst_site: int, s0: int, s1: int, s2: int) -> None:
    dst, i0, i1, i2 = int(dst_site), int(s0), int(s1), int(s2)
    _gen9_validate_amax_ring(amax_ring, min_sites=max(dst, i0, i1, i2) + 1)
    for idx in (dst, i0, i1, i2):
        if idx < 0:
            raise ValueError(f"Expected non-negative site index, got {idx}")
    return None


@torch.library.custom_op("gb300_lab::gen9_seed_packed_snap_ordered_v1", mutates_args=())
def _gen9_seed_packed_snap_ordered_v1(
    ring_snap: torch.Tensor, act_ref: torch.Tensor, dst_site: int, s0: int, s1: int, s2: int
) -> torch.Tensor:
    dst, i0, i1, i2 = int(dst_site), int(s0), int(s1), int(s2)
    _gen9_validate_amax_ring(ring_snap, min_sites=max(dst, i0, i1, i2) + 1)
    for idx in (dst, i0, i1, i2):
        if idx < 0:
            raise ValueError(f"Expected non-negative site index, got {idx}")
    meta = _gen9_get_snap_meta(ring_snap)
    live_r = _gen9_lookup_live_ring_spec(meta.get("live_ring_spec")) if meta is not None else None
    if live_r is not None and _gen9_is_real_storage_tensor(ring_snap) and live_r.untyped_storage() is ring_snap.untyped_storage():
        live_r = None
    _impl_gen9_seed_packed_site(
        ring_snap, dst, i0, i1, i2,
        act_empty=(int(act_ref.numel()) == 0),
        live_ring_override=live_r,
        has_live_override=True,
    )
    return torch.empty((0,), device=ring_snap.device, dtype=torch.int32)


@_gen9_seed_packed_snap_ordered_v1.register_fake
def _(ring_snap: torch.Tensor, act_ref: torch.Tensor, dst_site: int, s0: int, s1: int, s2: int) -> torch.Tensor:
    dst, i0, i1, i2 = int(dst_site), int(s0), int(s1), int(s2)
    _gen9_validate_amax_ring(ring_snap, min_sites=max(dst, i0, i1, i2) + 1)
    for idx in (dst, i0, i1, i2):
        if idx < 0:
            raise ValueError(f"Expected non-negative site index, got {idx}")
    return torch.empty((0,), device=ring_snap.device, dtype=torch.int32)


_gen9_register_sac_effect_op(torch.ops.gb300_lab.gen9_seed_packed_snap_ordered_v1.default)


@torch.library.custom_op("gb300_lab::gen9_seed_packed_site_ordered_v1", mutates_args=("amax_ring",))
def _gen9_seed_packed_site_ordered_v1(
    amax_ring: torch.Tensor, act_ref: torch.Tensor, dst_site: int, s0: int, s1: int, s2: int
) -> torch.Tensor:
    _impl_gen9_seed_packed_site(amax_ring, dst_site, s0, s1, s2, act_empty=(int(act_ref.numel()) == 0))
    return torch.empty((0,), device=amax_ring.device, dtype=torch.int32)


@_gen9_seed_packed_site_ordered_v1.register_fake
def _(amax_ring: torch.Tensor, act_ref: torch.Tensor, dst_site: int, s0: int, s1: int, s2: int) -> torch.Tensor:
    dst, i0, i1, i2 = int(dst_site), int(s0), int(s1), int(s2)
    _gen9_validate_amax_ring(amax_ring, min_sites=max(dst, i0, i1, i2) + 1)
    for idx in (dst, i0, i1, i2):
        if idx < 0:
            raise ValueError(f"Expected non-negative site index, got {idx}")
    return torch.empty((0,), device=amax_ring.device, dtype=torch.int32)


_gen9_register_sac_effect_op(torch.ops.gb300_lab.gen9_seed_packed_site_ordered_v1.default)


def _compiled_seed_packed_site_ordered(
    amax_ring: torch.Tensor, act_ref: torch.Tensor, dst_site: int, s0: int, s1: int, s2: int
) -> torch.Tensor:
    rsnap = _gen9_snap_bwd_ring_v1(amax_ring, False)
    return _gen9_seed_packed_snap_ordered_v1(rsnap, act_ref, int(dst_site), int(s0), int(s1), int(s2))


_gen9_bind_compiled_redirect(_gen9_seed_packed_site_ordered_v1, _compiled_seed_packed_site_ordered)


def _gen9_exec_qkv_seed_packed_site(
    amax_ring: torch.Tensor, dst_site: int, s0: int, s1: int, s2: int, *, act_ref: torch.Tensor | None = None
) -> None:
    ref = act_ref if act_ref is not None else amax_ring
    if _is_plain_eager_tensor(amax_ring) and _is_plain_eager_tensor(ref):
        _impl_gen9_seed_packed_site(amax_ring, int(dst_site), int(s0), int(s1), int(s2), act_empty=(int(ref.numel()) == 0))
        return
    rsnap = amax_ring if (_gen9_get_snap_meta(amax_ring) is not None) else _gen9_snap_bwd_ring_v1(amax_ring, False)
    _gen9_seed_packed_snap_ordered_v1(rsnap, ref, int(dst_site), int(s0), int(s1), int(s2))


def _impl_gen9_asym_kv_pool_mxfp8(
    x: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    B: int,
    L: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, D = _validate_gen9_asym_pool_args(x, x, weight, False, B, L, n_prefix, T, H, W)
    M_i = int(M)
    if D <= 0 or (D % 32 != 0):
        raise ValueError(f"Expected D > 0 and D % 32 == 0, got D={D}")
    if rstd.ndim != 1 or int(rstd.shape[0]) != M_i or rstd.device != x.device or rstd.dtype != torch.float32:
        raise ValueError(f"Expected float32 rstd ({M_i},) on {x.device}, got {rstd.dtype} {tuple(rstd.shape)} on {rstd.device}")
    s = max(1, int(stride))
    H_k, W_k = _ceil_div(int(H), s), _ceil_div(int(W), s)
    L_kv = int(_gen9_asym_l_kv(int(n_prefix), int(T), int(H), int(W), s))
    M_kv = int(B) * L_kv
    out_dt = torch.float8_e4m3fn
    dev = x.device
    if M_i == 0 or M_kv == 0:
        nc = _ceil_div(D, 128)
        return (
            torch.empty((0, D), device=dev, dtype=out_dt),
            torch.empty((0, nc * 4), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((D, 0), device=dev, dtype=out_dt) if dual_axis else torch.empty((0,), device=dev, dtype=out_dt),
            torch.empty((nc * 128, 0), device=dev, dtype=torch.float8_e8m0fnu) if dual_axis else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    in_dt = _resolve_gen9_input_dtype(x, allow_autocast=True)
    target_dtype = in_dt if in_dt.is_floating_point else torch.promote_types(in_dt, torch.float32)
    if (
        _HAS_TRITON
        and x.is_cuda
        and int(T) > 1
        and int(H) > 0
        and int(W) > 0
        and s in (2, 3, 4)
        and target_dtype in _TRITON_FP_DTYPES
        and weight.dtype in _TRITON_FP_DTYPES
    ):
        if s >= 4 and target_dtype == torch.float32:
            # #1541 + #1617-2: Avoid 16x unrolled FP32 register spill in upstream `_asym_kv_pool_mxfp8_quant_kernel`,
            # matching kernel's exact `sum * (weight / count)` ordering on partial pooling cells and `round_fp32=False`.
            xf = (x.float() * rstd.float().unsqueeze(-1)).view(int(B), int(L), D)
            wf = weight.float()
            cut = int(n_prefix) + int(H) * int(W)
            y_full = xf[:, :cut] * wf.view(1, 1, D)
            x_rest = xf[:, cut:].reshape(int(B) * (int(T) - 1), int(H), int(W), D).permute(0, 3, 1, 2).contiguous()
            ones_hw = torch.ones((1, 1, int(H), int(W)), device=dev, dtype=torch.float32)
            cnt_hw = F.avg_pool2d(ones_hw, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=True) * float(s * s)
            sum_hw = F.avg_pool2d(x_rest, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=True) * float(s * s)
            sum_flat = sum_hw.permute(0, 2, 3, 1).reshape(int(B), (int(T) - 1) * H_k * W_k, D)
            cnt_flat = cnt_hw.permute(0, 2, 3, 1).reshape(1, H_k * W_k, 1).repeat(1, int(T) - 1, 1)
            y_pool = sum_flat * (wf.view(1, 1, D) / cnt_flat)
            y_kv = torch.cat([y_full, y_pool], dim=1).reshape(M_kv, D)
            return _impl_gen9_mxfp8_quant_u32(y_kv, False, True, bool(dual_axis), round_fp32=False)
        xc = _gen9_align16_cuda(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
        rstdc = _gen9_align16_cuda(rstd)
        wc = _gen9_align16_cuda(weight)
        M_kv_pad = _pad_up(M_kv, 32)
        nr, nc = _ceil_div(M_kv_pad, 128), _ceil_div(D, 128)
        q_row = torch.empty((M_kv_pad, D), device=dev, dtype=out_dt)
        s_row_u8 = torch.empty((nr * 128, nc * 4), device=dev, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((D, M_kv_pad), device=dev, dtype=out_dt)
            s_col_u8 = torch.empty((nc * 128, nr * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = _gen9_empty_sentinel(dev, out_dt)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        nw_asym = 8 if s >= 3 else 4
        ck_key = (
            "m8_asym_pool", dev.index, xc.dtype, rstdc.dtype, wc.dtype, s, bool(dual_axis), nw_asym,
            _gen9_int_spec_tag(M_kv), _gen9_int_spec_tag(M_kv_pad), _gen9_int_spec_tag(D),
            _gen9_int_spec_tag(int(L)), _gen9_int_spec_tag(L_kv), _gen9_int_spec_tag(int(n_prefix)),
            _gen9_int_spec_tag(int(H)), _gen9_int_spec_tag(int(W)), _gen9_int_spec_tag(H_k), _gen9_int_spec_tag(W_k),
            _gen9_int_spec_tag(nr), _gen9_int_spec_tag(nc),
        )
        _gen9_fast_triton_launch(
            _so_fp8f._asym_kv_pool_mxfp8_quant_kernel, ck_key, (nr * 4, nc),
            (
                xc, rstdc, wc, q_row, s_row_u8.view(-1),
                q_col_t if dual_axis else q_row, s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
                M_kv, M_kv_pad, D, int(L), L_kv, int(n_prefix), int(H), int(W), H_k, W_k, nr, nc,
            ),
            {"STRIDE": s, "FP8_MAX": FP8_E4M3_MAX, "DUAL_AXIS": bool(dual_axis), "num_warps": nw_asym}, dev,
        )
        return q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu) if dual_axis else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu)

    with _gen9_no_autocast():
        acc_dt = (
            torch.float64
            if (target_dtype == torch.float64 or rstd.dtype == torch.float64 or weight.dtype == torch.float64)
            else torch.float32
        )
        xc_acc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).to(acc_dt)
        normed = (xc_acc * rstd.to(acc_dt).unsqueeze(-1)).view(int(B), int(L), D)
        wf = weight.to(acc_dt).view(1, 1, D)
        if int(T) > 1 and s > 1 and int(H) > 0 and int(W) > 0:
            cut = int(n_prefix) + int(H) * int(W)
            y_full = normed[:, :cut] * wf
            n_rest = normed[:, cut:].reshape(int(B) * (int(T) - 1), int(H), int(W), D).permute(0, 3, 1, 2).contiguous()
            ones_hw = torch.ones((1, 1, int(H), int(W)), device=dev, dtype=acc_dt)
            cnt_hw = F.avg_pool2d(ones_hw, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=True) * float(s * s)
            sum_hw = F.avg_pool2d(n_rest, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=True) * float(s * s)
            sum_flat = sum_hw.permute(0, 2, 3, 1).reshape(int(B), (int(T) - 1) * H_k * W_k, D)
            cnt_flat = cnt_hw.permute(0, 2, 3, 1).reshape(1, H_k * W_k, 1).repeat(1, int(T) - 1, 1)
            y_pool = sum_flat * (wf / cnt_flat)
            h_kv = torch.cat([y_full, y_pool], dim=1).reshape(M_kv, D).float()
        else:
            h_kv = (normed * wf).reshape(M_kv, D).float()
        return _impl_gen9_mxfp8_quant_u32(h_kv, False, True, bool(dual_axis), round_fp32=False)


@torch.library.custom_op("gb300_lab::gen9_asym_kv_pool_mxfp8_v1", mutates_args=())
def _gen9_asym_kv_pool_mxfp8_v1(
    x: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    B: int,
    L: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_asym_kv_pool_mxfp8(x, rstd, weight, B, L, n_prefix, T, H, W, stride, dual_axis)


@_gen9_asym_kv_pool_mxfp8_v1.register_fake
def _(x, rstd, weight, B, L, n_prefix, T, H, W, stride, dual_axis):
    M, D = _validate_gen9_asym_pool_args(x, x, weight, False, B, L, n_prefix, T, H, W)
    if D <= 0 or (D % 32 != 0):
        raise ValueError(f"Expected D > 0 and D % 32 == 0, got D={D}")
    if rstd.ndim != 1 or rstd.shape[0] != M or rstd.device != x.device or rstd.dtype != torch.float32:
        raise ValueError("Invalid rstd")
    s = max(1, int(stride))
    M_kv = B * _gen9_asym_l_kv(int(n_prefix), int(T), int(H), int(W), s)
    nc = _ceil_div(D, 128)
    out_dt = torch.float8_e4m3fn
    dev = x.device
    if isinstance(M_kv, int) and M_kv == 0:
        return (
            torch.empty((0, D), device=dev, dtype=out_dt),
            torch.empty((0, nc * 4), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((D, 0), device=dev, dtype=out_dt) if dual_axis else torch.empty((0,), device=dev, dtype=out_dt),
            torch.empty((nc * 128, 0), device=dev, dtype=torch.float8_e8m0fnu) if dual_axis else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    M_kv_pad = _gen9_sym_pad_up(M_kv, 32)
    nr = _gen9_sym_ceil_div(M_kv_pad, 128)
    return (
        torch.empty((M_kv_pad, D), device=dev, dtype=out_dt),
        torch.empty((nr * 128, nc * 4), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((D, M_kv_pad), device=dev, dtype=out_dt) if dual_axis else torch.empty((0,), device=dev, dtype=out_dt),
        torch.empty((nc * 128, nr * 4), device=dev, dtype=torch.float8_e8m0fnu) if dual_axis else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
    )


def _ac_gen9_asym_kv_pool_mxfp8(x, rstd, weight, B, L, n_prefix, T, H, W, stride, dual_axis):
    dt = torch.get_autocast_dtype("cuda")
    xc = _cast_cuda_autocast_fp(x, dt)
    with _gen9_no_autocast():
        return _gen9_asym_kv_pool_mxfp8_v1(xc, rstd, weight, B, L, n_prefix, T, H, W, stride, dual_axis)


def _ac_cpu_gen9_asym_kv_pool_mxfp8(x, rstd, weight, B, L, n_prefix, T, H, W, stride, dual_axis):
    dt = torch.get_autocast_dtype("cpu")
    xc = _cast_cpu_autocast_fp(x, dt)
    with _gen9_no_autocast():
        return _gen9_asym_kv_pool_mxfp8_v1(xc, rstd, weight, B, L, n_prefix, T, H, W, stride, dual_axis)


def _ac_gen9_rmsnorm_bwd_multi(x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum, out_fp32=False):
    # #1704-2: Never downcast saved forward `x` (e.g. FP32) when `.backward()` or direct bwd runs under CUDA/CPU autocast!
    with _gen9_no_autocast():
        return _gen9_rmsnorm_bwd_multi_v1(
            x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum, out_fp32
        )


def _ac_gen9_rmsnorm_bwd_asym_kv_dsum(
    x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride, out_fp32=False
):
    with _gen9_no_autocast():
        return _gen9_rmsnorm_bwd_asym_kv_dsum_v1(
            x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum,
            has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride, out_fp32,
        )


_GEN9_AUTOCAST_LIB.impl("gen9_asym_kv_pool_mxfp8_v1", _ac_gen9_asym_kv_pool_mxfp8, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_asym_kv_pool_mxfp8_v1", _ac_cpu_gen9_asym_kv_pool_mxfp8, "AutocastCPU")
_GEN9_AUTOCAST_LIB.impl("gen9_rmsnorm_bwd_multi_v1", _ac_gen9_rmsnorm_bwd_multi, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_rmsnorm_bwd_multi_v1", _ac_gen9_rmsnorm_bwd_multi, "AutocastCPU")
_GEN9_AUTOCAST_LIB.impl("gen9_rmsnorm_bwd_asym_kv_dsum_v1", _ac_gen9_rmsnorm_bwd_asym_kv_dsum, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_rmsnorm_bwd_asym_kv_dsum_v1", _ac_gen9_rmsnorm_bwd_asym_kv_dsum, "AutocastCPU")
for _gen9_ft_op in (
    "gen9_draw_eff_sr_seed_v1",
    "gen9_draw_eff_sr_seed_dev_v1",
    "gen9_advance_gpu_sr_seed_if_capturing",
    "gen9_advance_sr_seed_dev_v1",
    "gen9_snap_bwd_ring_v1",
    "gen9_nvfp4_rotate_ring_v1",
    "gen9_nvfp4_rotate_ring_seeded_v1",
    "gen9_rotate_ring_ordered_v1",
    "gen9_rotate_ring_snap_v1",
    "gen9_begin_delayed_site_v1",
    "gen9_begin_batched3_site_v1",
    "gen9_qkv_seed_packed_site_v1",
    "gen9_seed_packed_snap_ordered_v1",
    "gen9_seed_packed_site_ordered_v1",
):
    _GEN9_AUTOCAST_LIB.impl(_gen9_ft_op, torch.library.fallthrough_kernel, "AutocastCUDA")
    _GEN9_AUTOCAST_LIB.impl(_gen9_ft_op, torch.library.fallthrough_kernel, "AutocastCPU")


def _gen9_exec_asym_kv_pool_mxfp8(
    x: torch.Tensor, rstd: torch.Tensor, weight: torch.Tensor,
    B: int, L: int, n_prefix: int, T: int, H: int, W: int, stride: int, dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _is_plain_eager_tensor(x) and _is_plain_eager_tensor(rstd) and _is_plain_eager_tensor(weight):
        return _impl_gen9_asym_kv_pool_mxfp8(x, rstd, weight, B, L, n_prefix, T, H, W, stride, dual_axis)
    return _gen9_asym_kv_pool_mxfp8_v1(
        x, rstd, weight, int(B), int(L), int(n_prefix), int(T), int(H), int(W), int(stride), bool(dual_axis)
    )


# =============================================================================
# 5. Autograd Functions (`B1`, `B2` Q1-v2, `C1` Fast MXFP8)
# =============================================================================


def _gen9_has_active_fx_proxy_mode() -> bool:
    try:
        from torch.fx.experimental.proxy_tensor import get_proxy_mode

        return get_proxy_mode() is not None
    except Exception:
        return False


def _gen9_is_standalone_fake(*tensors: torch.Tensor | None) -> bool:
    """True when outside `torch.compile` / `make_fx` proxy tracing and any tensor arg is a `FakeTensor`
    (bypasses C++ `THPFunction_apply` `c10::cuda::getCurrentCUDAStream(1)` `SIGABRT` on 1-GPU workers; #1891, #1922-4, #1954-3)."""
    if torch.compiler.is_compiling() or _gen9_has_active_fx_proxy_mode():
        return False
    return any(isinstance(t, FakeTensor) for t in tensors if t is not None)


def _gen9_has_oob_initialized_cuda_fake(*tensors: torch.Tensor | None) -> bool:
    """True when CUDA is initialized (`device_count() == N`) and any `FakeTensor` arg (standalone or `make_fx`)
    has `cuda:idx` with `idx < 0` or `idx >= N`, where ANY C++ autograd `Node` constructor (`set_input_metadata`)
    would call `c10::cuda::getCurrentCUDAStream(idx)` -> `TORCH_INTERNAL_ASSERT` `SIGABRT` (#1891, #1922-4, #1974-2)."""
    if torch.compiler.is_compiling() or not torch.cuda.is_initialized():
        return False
    n_dev = int(torch.cuda.device_count())
    for t in tensors:
        if t is not None and isinstance(t, FakeTensor) and t.device.type == "cuda":
            idx = 0 if t.device.index is None else int(t.device.index)
            if idx < 0 or idx >= n_dev:
                return True
    return False


def _gen9_finalize_oob_fake_out(t: torch.Tensor, want_grad: bool) -> torch.Tensor:
    if _gen9_has_active_fx_proxy_mode():
        return t
    if not want_grad:
        return t.detach()
    return _gen9_make_oob_fake_out(tuple(t.shape), t.device, t.dtype, True, ref_fake=t)


def _gen9_make_oob_fake_out(
    shape: tuple[int, ...],
    dev: torch.device,
    dtype: torch.dtype,
    want_grad: bool,
    ref_fake: torch.Tensor | None = None,
) -> torch.Tensor:
    fmode = getattr(ref_fake, "fake_mode", None) if ref_fake is not None else None
    active_fm = torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE)
    fm_ctx = fmode if (fmode is not None and active_fm is None) else contextlib.nullcontext()
    with torch.no_grad(), fm_ctx:
        return torch.empty(shape, device=dev, dtype=dtype, requires_grad=bool(want_grad))


def _rebind_gen9_autograd_fn_name(orig_name: str) -> Callable[[type], Any]:
    """Build a `torch.autograd.Function` subclass with `0` custom `apply` override (`0` Python 3.13 `LOAD_SUPER_ATTR`
    Dynamo crashes; #1952, #1953) while preserving exact `<orig_name>Backward` C++ node names."""

    def _dec(raw_cls: type) -> Any:
        return type(
            orig_name,
            (torch.autograd.Function,),
            {
                "__module__": raw_cls.__module__,
                "__doc__": raw_cls.__doc__,
                "forward": raw_cls.__dict__["forward"],
                "backward": raw_cls.__dict__["backward"],
            },
        )

    return _dec


def _gen9_prep_fake_grad_arg(t: torch.Tensor, want_grad: bool) -> torch.Tensor:
    tc = t.clone() if t.is_inference() else t
    return tc if want_grad else tc.detach()


def _gen9_fake_add_rmsnorm_relu2_mlp(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor | None,
    nw: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    eps: float,
    need_dx: bool,
    need_dres: bool,
    need_dnw: bool,
    need_dw1: bool,
    need_dw2: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    has_res = res_2d is not None
    any_bwd = bool(need_dx or (need_dres and has_res) or need_dnw or need_dw1 or need_dw2)
    if _gen9_has_oob_initialized_cuda_fake(x_2d, res_2d, nw, w1, w2):
        return (
            _gen9_make_oob_fake_out(tuple(x_2d.shape), x_2d.device, x_2d.dtype, bool(need_dx or (need_dres and has_res)), ref_fake=x_2d),
            _gen9_make_oob_fake_out((int(x_2d.shape[0]), int(w2.shape[0])), x_2d.device, torch.bfloat16, any_bwd, ref_fake=x_2d),
        )
    grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
    with _gen9_no_autocast(), grad_ctx:
        xd = _gen9_prep_fake_grad_arg(x_2d, bool(need_dx))
        nwd = _gen9_prep_fake_grad_arg(nw, bool(need_dnw))
        w1d = _gen9_prep_fake_grad_arg(w1, bool(need_dw1))
        w2d = _gen9_prep_fake_grad_arg(w2, bool(need_dw2))
        acc_dt = (
            torch.float64
            if any(t.dtype == torch.float64 for t in (xd, nwd, w1d, w2d))
            or (res_2d is not None and res_2d.dtype == torch.float64)
            else torch.float32
        )
        if has_res and res_2d is not None:
            rd = _gen9_prep_fake_grad_arg(res_2d, bool(need_dres))
            x_eff = (xd.to(acc_dt) + rd.to(acc_dt)).to(dtype=xd.dtype)
        else:
            x_eff = xd.clone()
        xf = x_eff.to(acc_dt)
        h2 = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps)) * nwd.to(acc_dt)
        a = torch.relu(F.linear(h2, w1d.to(acc_dt))).square()
        mlp_out = F.linear(a, w2d.to(acc_dt)).to(dtype=torch.bfloat16)
        return x_eff, mlp_out


def _gen9_fake_asym_qkv(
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
    need_dx: bool,
    need_dres: bool,
    need_dnw: bool,
    need_dwq: bool,
    need_dwk: bool,
    need_dwv: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    has_res = res_2d is not None
    need_dh = bool(need_dx or (need_dres and has_res) or need_dnw)
    any_bwd = bool(need_dh or need_dwq or need_dwk or need_dwv)
    s = max(1, int(stride))
    L_kv = int(_gen9_asym_l_kv(int(n_prefix), int(T), int(H), int(W), s))
    M_kv = int(B) * L_kv
    D = int(x_2d.shape[1])
    if _gen9_has_oob_initialized_cuda_fake(x_2d, res_2d, norm_w, wq, wk, wv):
        x_sum_oob = (
            _gen9_make_oob_fake_out(tuple(x_2d.shape), x_2d.device, x_2d.dtype, bool(need_dx or need_dres), ref_fake=x_2d)
            if has_res
            else _gen9_make_oob_fake_out((0,), x_2d.device, x_2d.dtype, False, ref_fake=x_2d)
        )
        return (
            x_sum_oob,
            _gen9_make_oob_fake_out((int(x_2d.shape[0]), int(wq.shape[0])), x_2d.device, torch.bfloat16, bool(need_dh or need_dwq), ref_fake=x_2d),
            _gen9_make_oob_fake_out((M_kv, int(wk.shape[0])), x_2d.device, torch.bfloat16, bool(need_dh or need_dwk), ref_fake=x_2d),
            _gen9_make_oob_fake_out((M_kv, int(wv.shape[0])), x_2d.device, torch.bfloat16, bool(need_dh or need_dwv), ref_fake=x_2d),
        )
    grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
    with _gen9_no_autocast(), grad_ctx:
        xd = _gen9_prep_fake_grad_arg(x_2d, bool(need_dx))
        nwd = _gen9_prep_fake_grad_arg(norm_w, bool(need_dnw))
        wqd = _gen9_prep_fake_grad_arg(wq, bool(need_dwq))
        wkd = _gen9_prep_fake_grad_arg(wk, bool(need_dwk))
        wvd = _gen9_prep_fake_grad_arg(wv, bool(need_dwv))
        acc_dt = (
            torch.float64
            if any(t.dtype == torch.float64 for t in (xd, nwd, wqd, wkd, wvd))
            or (res_2d is not None and res_2d.dtype == torch.float64)
            else torch.float32
        )
        if has_res and res_2d is not None:
            rd = _gen9_prep_fake_grad_arg(res_2d, bool(need_dres))
            x_eff = (xd.to(acc_dt) + rd.to(acc_dt)).to(dtype=xd.dtype)
            x_sum_raw = x_eff
        else:
            x_eff = xd
            x_sum_raw = xd.new_empty((0,))
        xf = x_eff.to(acc_dt)
        normed_2d = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
        wf = nwd.to(acc_dt)
        h_q = normed_2d * wf
        if int(B) > 0 and int(T) > 1 and s > 1 and int(H) > 0 and int(W) > 0:
            H_k = _ceil_div(int(H), s)
            W_k = _ceil_div(int(W), s)
            normed_3d = normed_2d.view(int(B), int(L), D)
            cut = int(n_prefix) + int(H) * int(W)
            h_full = normed_3d[:, :cut].reshape(int(B) * cut, D) * wf.unsqueeze(0)
            n_rest = normed_3d[:, cut:].reshape(int(B) * (int(T) - 1), int(H), int(W), D).permute(0, 3, 1, 2).contiguous()
            ones_hw = torch.ones((1, 1, int(H), int(W)), device=xd.device, dtype=acc_dt)
            cnt_hw = F.avg_pool2d(ones_hw, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=True) * float(s * s)
            sum_hw = F.avg_pool2d(n_rest, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=True) * float(s * s)
            sum_flat = sum_hw.permute(0, 2, 3, 1).reshape(int(B), (int(T) - 1) * H_k * W_k, D)
            cnt_flat = cnt_hw.permute(0, 2, 3, 1).reshape(1, H_k * W_k, 1).repeat(1, int(T) - 1, 1)
            h_pool = (sum_flat * (wf.view(1, 1, D) / cnt_flat)).reshape(int(B) * (int(T) - 1) * H_k * W_k, D)
            h_kv = torch.cat([h_full.view(int(B), cut, D), h_pool.view(int(B), -1, D)], dim=1).reshape(M_kv, D)
        elif M_kv == int(xd.shape[0]):
            h_kv = h_q
        else:
            h_kv = h_q[:0] * wf.unsqueeze(0)
        q = F.linear(h_q, wqd.to(acc_dt)).to(dtype=torch.bfloat16)
        k = F.linear(h_kv, wkd.to(acc_dt)).to(dtype=torch.bfloat16)
        v = F.linear(h_kv, wvd.to(acc_dt)).to(dtype=torch.bfloat16)
        return x_sum_raw, q, k, v


@_rebind_gen9_autograd_fn_name("_Gen9AddRMSNormNVFP4MLPFastFn")
class _RawGen9AddRMSNormNVFP4MLPFastFn:
    """`B1`: Exact `1716a62` `nvfp4_mlp` `Add+RMSNorm2 + ReLU² MLP` with `_gen9_fast_triton_launch` (`42` launches/step)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        res_2d: torch.Tensor | None,
        nw: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        amax_ring: torch.Tensor | None,
        eps: float,
        use_rht: bool,
        use_bwd_sr: bool,
        headrooms: tuple[float, ...],
        need_dx: bool,
        need_dres: bool,
        need_dnw: bool,
        need_dw1: bool,
        need_dw2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        has_res = res_2d is not None
        need_norm_bwd = bool(need_dx or (need_dres and has_res) or need_dnw)
        need_dh = bool(need_norm_bwd or need_dw1)
        need_bwd = bool(need_dh or need_dw2)
        empty = _gen9_empty_sentinel(x_2d.device, x_2d.dtype) if _use_eager_fastpath(x_2d) else x_2d.new_empty((0,))
        delayed = bool(amax_ring is not None and need_bwd)

        with _gen9_no_autocast():
            # bb0530a CroissAttn Gap #1 parity: SR on every forward-saved col operand iff `_fwd_col_sr(use_bwd_sr)`
            sr_col = _gen9_fwd_col_sr(use_bwd_sr)
            if delayed:
                assert amax_ring is not None
                _gen9_exec_nvfp4_mlp_rotate_ring(amax_ring, act_ref=x_2d)
            else:
                # #1535-3 + #1539: gate ring-less capture GPU-seed advance on `bool(use_bwd_sr)` (NOT `sr_col`),
                # so bwd-only SR (`set_nvfp4_fwd_col_sr(False)`) also refreshes on every CUDAGraph replay!
                _gen9_maybe_advance_gpu_sr_seed_in_capture(x_2d, bool(use_bwd_sr))
            x_sum_raw, rstd, h2_row, sh2_row, h2_col_t, sh2_col, sh2_g_row, sh2_g_col = _gen9_exec_nvfp4_mlp_rmsnorm_w6(
                x_2d, res_2d if (has_res and res_2d is not None) else x_2d, nw, float(eps),
                has_res, has_res, need_norm_bwd, bool(use_rht), True, bool(need_dw1),
                use_sr_col=sr_col,
            )
            x_eff = x_sum_raw if has_res else x_2d
            if delayed:
                assert amax_ring is not None
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _gen9_exec_nvfp4_mlp_single_load_delayed(
                    w1, empty, amax_ring, _so_nv4m.SITE_W1, float(headrooms[_so_nv4m.SITE_W1]), 0,
                    bool(use_rht), False, True, 0, True, need_norm_bwd, False,
                    use_sr_col=sr_col, is_weight=True, act_ref=x_2d,
                )
            else:
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _gen9_exec_nvfp4_single_load_dual(
                    w1, empty, 0, bool(use_rht), False, True, need_norm_bwd,
                    use_sr_col=sr_col, is_weight=True,
                )
            h_pre_pad = _nvfp4_scaled_mm_v2(h2_row, sh2_row, sh2_g_row, w1_row.t(), sw1_row, sw1_g)
            del h2_row, sh2_row, sh2_g_row, w1_row, sw1_row
            h_pre = _gen9_narrow_rows(h_pre_pad, M)

            if delayed:
                assert amax_ring is not None
                a_row, sa_row, a_col_t, sa_col, sa_g = _gen9_exec_nvfp4_mlp_single_load_delayed(
                    h_pre, empty, amax_ring, _so_nv4m.SITE_A, float(headrooms[_so_nv4m.SITE_A]), 1,
                    bool(use_rht), False, True, 0, True, bool(need_dw2), False,
                    use_sr_col=sr_col, act_ref=x_2d,
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _gen9_exec_nvfp4_mlp_single_load_delayed(
                    w2, empty, amax_ring, _so_nv4m.SITE_W2, float(headrooms[_so_nv4m.SITE_W2]), 0,
                    bool(use_rht), False, True, 0, True, need_dh, False,
                    use_sr_col=sr_col, is_weight=True, act_ref=x_2d,
                )
            else:
                a_row, sa_row, a_col_t, sa_col, sa_g = _gen9_exec_nvfp4_single_load_dual(
                    h_pre, empty, 1, bool(use_rht), False, True, bool(need_dw2),
                    use_sr_col=sr_col,
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _gen9_exec_nvfp4_single_load_dual(
                    w2, empty, 0, bool(use_rht), False, True, need_dh,
                    use_sr_col=sr_col, is_weight=True,
                )
            mlp_out_pad = _nvfp4_scaled_mm_v2(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g)
            del a_row, sa_row, w2_row, sw2_row
            mlp_out = _gen9_narrow_rows(mlp_out_pad, M)
            if mlp_out.shape[1] != w2.shape[0]:
                mlp_out = mlp_out[:, : w2.shape[0]].contiguous()
            del mlp_out_pad
            # #1790-2a: Snapshot `ring_bwd` unconditionally whenever `delayed` so BOTH non-reentrant AND reentrant
            # (`no_grad` Pass-1) checkpoints record Pass-1's pre-subsequent-rotation `ring_bwd`!
            ring_bwd = _gen9_exec_snap_bwd_ring(amax_ring) if (delayed and amax_ring is not None) else empty

        if need_bwd and any(ctx.needs_input_grad[:5]):
            ctx.save_for_backward(
                x_eff if need_norm_bwd else empty,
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
                M, has_res, bool(use_rht), bool(use_bwd_sr), delayed, headrooms,
                x_2d.dtype, res_2d.dtype if (has_res and res_2d is not None) else x_2d.dtype,
                nw.dtype, w1.dtype, w2.dtype,
            )
        return x_eff, mlp_out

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
            return (None,) * 15

        (
            x_sum, rstd, nw, h_pre,
            h2_col_t, sh2_col, sh2_g,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
            ring_bwd,
        ) = ctx.saved_tensors
        M, has_res, use_rht, use_bwd_sr, delayed, headrooms, x_dtype, res_dtype, nw_dtype, w1_dtype, w2_dtype = ctx.meta
        amax_ring = ring_bwd if delayed else None

        if grad_mlp_out is None:
            dx_in = grad_x_sum.to(dtype=x_dtype) if (need_dx and grad_x_sum is not None) else None
            dr_in = grad_x_sum.to(dtype=res_dtype) if (need_dres and has_res and grad_x_sum is not None) else None
            dnw = torch.zeros_like(nw, dtype=nw_dtype) if need_dnw else None
            return (dx_in, dr_in, dnw, None, None) + (None,) * 10

        dy = grad_mlp_out.contiguous()
        empty = _gen9_empty_sentinel(dy.device, dy.dtype) if _use_eager_fastpath(dy) else dy.new_empty((0,))
        dx_out = dres_out = dnw_out = dw1_out = dw2_out = None

        with _gen9_no_autocast():
            if delayed:
                assert amax_ring is not None
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _gen9_exec_nvfp4_mlp_single_load_delayed(
                    dy, empty, amax_ring, _so_nv4m.SITE_DY, float(headrooms[_so_nv4m.SITE_DY]), 0,
                    use_rht, use_bwd_sr, True, 0, need_dh, need_dw2, False, act_ref=dy,
                )
            else:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _gen9_exec_nvfp4_single_load_dual(
                    dy, empty, 0, use_rht, use_bwd_sr, need_dh, need_dw2,
                )
            if need_dw2:
                dw2_out = _nvfp4_wgrad_mm_v2(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, w2_dtype)
            del dy_col_t, sdy_col

            if need_dh:
                da_pad = _nvfp4_scaled_mm_v2(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                del dy_row, sdy_row
                da = _gen9_narrow_rows(da_pad, M)
                if delayed:
                    assert amax_ring is not None
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _gen9_exec_nvfp4_mlp_single_load_delayed(
                        h_pre, da, amax_ring, _so_nv4m.SITE_DH, float(headrooms[_so_nv4m.SITE_DH]), 2,
                        use_rht, use_bwd_sr, True, 0, need_norm_bwd, need_dw1, False, act_ref=dy,
                    )
                else:
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _gen9_exec_nvfp4_single_load_dual(
                        h_pre, da, 2, use_rht, use_bwd_sr, need_norm_bwd, need_dw1,
                    )
                del da, da_pad
                if need_dw1:
                    dw1_out = _nvfp4_wgrad_mm_v2(dh_col_t, sdh_col, sdh_g, h2_col_t.t(), sh2_col, sh2_g, w1_dtype)
                del dh_col_t, sdh_col
                if need_norm_bwd:
                    dh2_pad = _nvfp4_scaled_mm_v2(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    del dh_row, sdh_row
                    dh2 = _gen9_narrow_rows(dh2_pad, M)
                    del dh2_pad
                    has_gx = grad_x_sum is not None and grad_x_sum.numel() > 0
                    want_fp32 = bool(
                        x_sum.dtype != torch.float64
                        and (
                            (need_dx and x_dtype == torch.float32)
                            or (need_dres and has_res and res_dtype == torch.float32)
                            or (has_gx and grad_x_sum is not None and grad_x_sum.dtype == torch.float32)
                        )
                    )
                    gx_arg = grad_x_sum.contiguous() if (has_gx and grad_x_sum is not None) else dh2
                    dx_sum, dnw_raw = _gen9_exec_rmsnorm_bwd_multi(
                        x_sum, nw, dh2, dh2, dh2, dh2, gx_arg, rstd,
                        False, False, False, has_gx, out_fp32=want_fp32,
                    )
                    if need_dx:
                        dx_out = dx_sum.to(dtype=x_dtype) if dx_sum.dtype != x_dtype else dx_sum
                    if need_dres and has_res:
                        dres_out = dx_sum.to(dtype=res_dtype) if dx_sum.dtype != res_dtype else dx_sum
                    if need_dnw:
                        dnw_out = dnw_raw.to(dtype=nw_dtype) if dnw_raw.dtype != nw_dtype else dnw_raw

        return (dx_out, dres_out, dnw_out, dw1_out, dw2_out) + (None,) * 10


class _Gen9AddRMSNormNVFP4MLPFastFn:
    forward = staticmethod(_RawGen9AddRMSNormNVFP4MLPFastFn.forward)
    backward = staticmethod(_RawGen9AddRMSNormNVFP4MLPFastFn.backward)

    @staticmethod
    def apply(
        x_2d: torch.Tensor,
        res_2d: torch.Tensor | None,
        nw: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        amax_ring: torch.Tensor | None,
        eps: float,
        use_rht: bool,
        use_bwd_sr: bool,
        headrooms: tuple[float, ...],
        need_dx: bool,
        need_dres: bool,
        need_dnw: bool,
        need_dw1: bool,
        need_dw2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if _gen9_is_standalone_fake(x_2d, res_2d, nw, w1, w2, amax_ring):
            return _gen9_fake_add_rmsnorm_relu2_mlp(
                x_2d, res_2d, nw, w1, w2, eps, need_dx, need_dres, need_dnw, need_dw1, need_dw2
            )
        with (torch.no_grad() if _gen9_has_oob_initialized_cuda_fake(x_2d, res_2d, nw, w1, w2, amax_ring) else contextlib.nullcontext()):
            return _RawGen9AddRMSNormNVFP4MLPFastFn.apply(
                x_2d, res_2d, nw, w1, w2, amax_ring, eps, use_rht, use_bwd_sr, headrooms,
                need_dx, need_dres, need_dnw, need_dw1, need_dw2,
            )


def gen9_add_rmsnorm_nvfp4_relu2_mlp(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    amax_ring: torch.Tensor | None = None,
    eps: float = 1e-6,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    headrooms: tuple[float, ...] = _so_nv4m.DEFAULT_SITE_HEADROOMS,
) -> tuple[torch.Tensor, torch.Tensor]:
    min_hr = int(getattr(_so_nv4m, "NVFP4_RING_NUM_SITES", len(_so_nv4m.DEFAULT_SITE_HEADROOMS)))
    if len(headrooms) < min_hr:
        raise ValueError(f"Expected at least {min_hr} headrooms, got {len(headrooms)}")
    _gen9_note_live_ring_input(amax_ring)
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1, got {tuple(x.shape)}")
    if residual is not None and (residual.shape != x.shape or residual.device != x.device):
        raise ValueError(f"residual {tuple(residual.shape)}@{residual.device} != x {tuple(x.shape)}@{x.device}")
    orig_shape = x.shape
    D = int(orig_shape[-1])
    if D <= 0 or (D % 64 != 0):
        raise ValueError(f"Expected D > 0 and D % 64 == 0, got D={D}")
    if norm_weight.ndim != 1 or int(norm_weight.shape[0]) != D or norm_weight.device != x.device:
        raise ValueError(f"norm_weight {tuple(norm_weight.shape)}@{norm_weight.device} != ({D},)@{x.device}")
    if (
        w1.ndim != 2
        or w2.ndim != 2
        or int(w1.shape[1]) != D
        or int(w2.shape[1]) != int(w1.shape[0])
        or (int(w1.shape[0]) % 64 != 0)
        or (int(w2.shape[0]) <= 0)
        or (int(w2.shape[0]) % 64 != 0)
        or w1.device != x.device
        or w2.device != x.device
    ):
        raise ValueError(
            f"Invalid NVFP4 MLP weights w1={tuple(w1.shape)}@{w1.device}, w2={tuple(w2.shape)}@{w2.device} for D={D}@{x.device}"
        )
    if amax_ring is not None:
        _gen9_validate_amax_ring(amax_ring, ref_device=x.device, min_sites=min_hr)
    M = x.numel() // D
    sum_dt = _resolve_gen9_add_sum_dtype(x, residual)
    grad_en = torch.is_grad_enabled() or _gen9_in_reentrant_ckpt_pass1()
    need_dx = grad_en and bool(x.requires_grad)
    need_dres = grad_en and (residual is not None and bool(residual.requires_grad))
    need_dnw = grad_en and bool(norm_weight.requires_grad)
    need_dw1 = grad_en and bool(w1.requires_grad)
    need_dw2 = grad_en and bool(w2.requires_grad)
    oob_fake = _gen9_has_oob_initialized_cuda_fake(x, residual, norm_weight, w1, w2, amax_ring)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        x_in = x.to(dtype=sum_dt) if x.dtype != sum_dt else x
        if residual is not None:
            r_src = residual.clone() if residual is x else residual
            r_in = r_src.to(dtype=sum_dt) if r_src.dtype != sum_dt else r_src
            res_2d: torch.Tensor | None = r_in.reshape(M, D)
        else:
            res_2d = None
        w2_eff = w2.clone() if w2 is w1 else w2
        x_2d = x_in.reshape(M, D)
        x_sum_2d, out_2d = _Gen9AddRMSNormNVFP4MLPFastFn.apply(
            x_2d, res_2d, norm_weight, w1, w2_eff, amax_ring, float(eps),
            bool(use_rht), bool(use_bwd_sr), tuple(float(h) for h in headrooms),
            need_dx, need_dres, need_dnw, need_dw1, need_dw2,
        )
        y_x = x_sum_2d.view(orig_shape) if residual is not None else x
        y_m = out_2d.view(*orig_shape[:-1], w2.shape[0])
        if oob_fake:
            if residual is not None:
                y_x = _gen9_finalize_oob_fake_out(y_x, bool(need_dx or need_dres))
            y_m = _gen9_finalize_oob_fake_out(y_m, bool(need_dx or need_dres or need_dnw or need_dw1 or need_dw2))
        return y_x, y_m


@_rebind_gen9_autograd_fn_name("_Gen9AddRMSNormMXFP8MLPFastFn")
class _RawGen9AddRMSNormMXFP8MLPFastFn:
    """`B1` + `C1`: Fast `Add+RMSNorm2 + ReLU² MXFP8 MLP` using `_mxfp8_scaled_mm_v2` + `u32` scales (zero `F.scaled_mm`)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        res_2d: torch.Tensor | None,
        nw: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        eps: float,
        need_dx: bool,
        need_dres: bool,
        need_dnw: bool,
        need_dw1: bool,
        need_dw2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        has_res = res_2d is not None
        need_norm_bwd = bool(need_dx or (need_dres and has_res) or need_dnw)
        need_dh = bool(need_norm_bwd or need_dw1)
        need_bwd = bool(need_dh or need_dw2)
        empty = _gen9_empty_sentinel(x_2d.device, x_2d.dtype) if _use_eager_fastpath(x_2d) else x_2d.new_empty((0,))

        with _gen9_no_autocast():
            x_sum_raw, _, rstd, h2_r, sh2_r, h2_c, sh2_c = _gen9_exec_rmsnorm_mxfp8_quant(
                x_2d, res_2d if (has_res and res_2d is not None) else x_2d, nw, float(eps), has_res, False, bool(need_dw1),
            )
            x_eff = x_sum_raw if has_res else x_2d
            w1_r, sw1_r, w1_c, sw1_c = _exec_gen9_mxfp8_quant_u32(w1, False, True, need_norm_bwd)
            h_pre_pad = _mxfp8_scaled_mm_v2(h2_r, sh2_r, w1_r.t(), sw1_r)
            del h2_r, sh2_r, w1_r, sw1_r
            h_pre = _gen9_narrow_rows(h_pre_pad, M)

            a_r, sa_r, a_c, sa_c = _gen9_exec_mxfp8_relu2_fwd(h_pre, bool(need_dw2))
            w2_r, sw2_r, w2_c, sw2_c = _exec_gen9_mxfp8_quant_u32(w2, False, True, need_dh)
            mlp_out_pad = _mxfp8_scaled_mm_v2(a_r, sa_r, w2_r.t(), sw2_r)
            del a_r, sa_r, w2_r, sw2_r
            mlp_out = _gen9_narrow_rows(mlp_out_pad, M)
            del mlp_out_pad

        if need_bwd and any(ctx.needs_input_grad[:5]):
            ctx.save_for_backward(
                x_eff if need_norm_bwd else empty,
                rstd if need_norm_bwd else empty,
                nw if need_norm_bwd else empty,
                h_pre if need_dh else empty,
                h2_c if need_dw1 else empty,
                sh2_c if need_dw1 else empty,
                w1_c if need_norm_bwd else empty,
                sw1_c if need_norm_bwd else empty,
                a_c if need_dw2 else empty,
                sa_c if need_dw2 else empty,
                w2_c if need_dh else empty,
                sw2_c if need_dh else empty,
            )
            ctx.meta = (
                M, has_res, x_2d.dtype,
                res_2d.dtype if (has_res and res_2d is not None) else x_2d.dtype,
                nw.dtype, w1.dtype, w2.dtype,
            )
        return x_eff, mlp_out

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
            return (None,) * 11

        x_sum, rstd, nw, h_pre, h2_c, sh2_c, w1_c, sw1_c, a_c, sa_c, w2_c, sw2_c = ctx.saved_tensors
        M, has_res, x_dt, res_dt, nw_dt, w1_dt, w2_dt = ctx.meta

        if grad_mlp_out is None:
            dx_in = grad_x_sum.to(dtype=x_dt) if (need_dx and grad_x_sum is not None) else None
            dr_in = grad_x_sum.to(dtype=res_dt) if (need_dres and has_res and grad_x_sum is not None) else None
            dnw = torch.zeros_like(nw, dtype=nw_dt) if need_dnw else None
            return (dx_in, dr_in, dnw, None, None) + (None,) * 6

        dy = grad_mlp_out.contiguous()
        dx_out = dres_out = dnw_out = dw1_out = dw2_out = None

        with _gen9_no_autocast():
            dy_r, sdy_r, dy_c, sdy_c = _exec_gen9_mxfp8_quant_u32(dy, False, need_dh, need_dw2, round_fp32=False)
            if need_dw2:
                dw2_out = _mxfp8_wgrad_mm_v2(dy_c, sdy_c, a_c, sa_c, w2_dt)
            del dy_c, sdy_c
            if need_dh:
                da_pad = _mxfp8_scaled_mm_v2(dy_r, sdy_r, w2_c.t(), sw2_c)
                del dy_r, sdy_r
                da = _gen9_narrow_rows(da_pad, M)
                dh_r, sdh_r, dh_c, sdh_c = _gen9_exec_mxfp8_relu2_bwd(h_pre, da, bool(need_dw1))
                del da, da_pad
                if need_dw1:
                    dw1_out = _mxfp8_wgrad_mm_v2(dh_c, sdh_c, h2_c, sh2_c, w1_dt)
                del dh_c, sdh_c
                if need_norm_bwd:
                    dh2_pad = _mxfp8_scaled_mm_v2(dh_r, sdh_r, w1_c.t(), sw1_c)
                    del dh_r, sdh_r
                    dh2 = _gen9_narrow_rows(dh2_pad, M)
                    del dh2_pad
                    has_gx = grad_x_sum is not None and grad_x_sum.numel() > 0
                    want_fp32 = bool(
                        x_sum.dtype != torch.float64
                        and (
                            (need_dx and x_dt == torch.float32)
                            or (need_dres and has_res and res_dt == torch.float32)
                            or (has_gx and grad_x_sum is not None and grad_x_sum.dtype == torch.float32)
                        )
                    )
                    gx_arg = grad_x_sum.contiguous() if (has_gx and grad_x_sum is not None) else dh2
                    dx_sum, dnw_raw = _gen9_exec_rmsnorm_bwd_multi(
                        x_sum, nw, dh2, dh2, dh2, dh2, gx_arg, rstd,
                        False, False, False, has_gx, out_fp32=want_fp32,
                    )
                    if need_dx:
                        dx_out = dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum
                    if need_dres and has_res:
                        dres_out = dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum
                    if need_dnw:
                        dnw_out = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return (dx_out, dres_out, dnw_out, dw1_out, dw2_out) + (None,) * 6


class _Gen9AddRMSNormMXFP8MLPFastFn:
    forward = staticmethod(_RawGen9AddRMSNormMXFP8MLPFastFn.forward)
    backward = staticmethod(_RawGen9AddRMSNormMXFP8MLPFastFn.backward)

    @staticmethod
    def apply(
        x_2d: torch.Tensor,
        res_2d: torch.Tensor | None,
        nw: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        eps: float,
        need_dx: bool,
        need_dres: bool,
        need_dnw: bool,
        need_dw1: bool,
        need_dw2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if _gen9_is_standalone_fake(x_2d, res_2d, nw, w1, w2):
            return _gen9_fake_add_rmsnorm_relu2_mlp(
                x_2d, res_2d, nw, w1, w2, eps, need_dx, need_dres, need_dnw, need_dw1, need_dw2
            )
        with (torch.no_grad() if _gen9_has_oob_initialized_cuda_fake(x_2d, res_2d, nw, w1, w2) else contextlib.nullcontext()):
            return _RawGen9AddRMSNormMXFP8MLPFastFn.apply(
                x_2d, res_2d, nw, w1, w2, eps, need_dx, need_dres, need_dnw, need_dw1, need_dw2
            )


def gen9_add_rmsnorm_mxfp8_relu2_mlp(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1, got {tuple(x.shape)}")
    if residual is not None and (residual.shape != x.shape or residual.device != x.device):
        raise ValueError(f"residual {tuple(residual.shape)}@{residual.device} != x {tuple(x.shape)}@{x.device}")
    orig_shape = x.shape
    D = int(orig_shape[-1])
    if D <= 0 or (D % 32 != 0):
        raise ValueError(f"Expected D > 0 and D % 32 == 0, got D={D}")
    if norm_weight.ndim != 1 or int(norm_weight.shape[0]) != D or norm_weight.device != x.device:
        raise ValueError(f"norm_weight {tuple(norm_weight.shape)}@{norm_weight.device} != ({D},)@{x.device}")
    if (
        w1.ndim != 2
        or w2.ndim != 2
        or int(w1.shape[1]) != D
        or int(w2.shape[1]) != int(w1.shape[0])
        or (int(w1.shape[0]) % 32 != 0)
        or (int(w2.shape[0]) % 32 != 0)
        or w1.device != x.device
        or w2.device != x.device
    ):
        raise ValueError(
            f"Invalid MXFP8 MLP weights w1={tuple(w1.shape)}@{w1.device}, w2={tuple(w2.shape)}@{w2.device} for D={D}@{x.device}"
        )
    M = x.numel() // D
    sum_dt = _resolve_gen9_add_sum_dtype(x, residual)
    grad_en = torch.is_grad_enabled() or _gen9_in_reentrant_ckpt_pass1()
    need_dx = grad_en and bool(x.requires_grad)
    need_dres = grad_en and (residual is not None and bool(residual.requires_grad))
    need_dnw = grad_en and bool(norm_weight.requires_grad)
    need_dw1 = grad_en and bool(w1.requires_grad)
    need_dw2 = grad_en and bool(w2.requires_grad)
    oob_fake = _gen9_has_oob_initialized_cuda_fake(x, residual, norm_weight, w1, w2)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        x_in = x.to(dtype=sum_dt) if x.dtype != sum_dt else x
        if residual is not None:
            r_src = residual.clone() if residual is x else residual
            r_in = r_src.to(dtype=sum_dt) if r_src.dtype != sum_dt else r_src
            res_2d: torch.Tensor | None = r_in.reshape(M, D)
        else:
            res_2d = None
        w2_eff = w2.clone() if w2 is w1 else w2
        x_2d = x_in.reshape(M, D)
        x_sum_2d, out_2d = _Gen9AddRMSNormMXFP8MLPFastFn.apply(
            x_2d, res_2d, norm_weight, w1, w2_eff, float(eps),
            need_dx, need_dres, need_dnw, need_dw1, need_dw2,
        )
        y_x = x_sum_2d.view(orig_shape) if residual is not None else x
        y_m = out_2d.view(*orig_shape[:-1], w2.shape[0])
        if oob_fake:
            if residual is not None:
                y_x = _gen9_finalize_oob_fake_out(y_x, bool(need_dx or need_dres))
            y_m = _gen9_finalize_oob_fake_out(y_m, bool(need_dx or need_dres or need_dnw or need_dw1 or need_dw2))
        return y_x, y_m


@_rebind_gen9_autograd_fn_name("_Gen9MXFP8LinearFn")
class _RawGen9MXFP8LinearFn:
    """`B1` + `C1`: Fast standalone MXFP8 Linear using `u32` quantizer + `_mxfp8_scaled_mm_v2` (zero `F.scaled_mm`)."""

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
        K = orig_shape[-1]
        M = x_in.numel() // K
        need_bwd = bool(need_dx or need_dw or need_db)
        empty = _gen9_empty_sentinel(x_in.device, x_in.dtype) if _use_eager_fastpath(x_in) else x_in.new_empty((0,))

        with _gen9_no_autocast():
            x_2d = x_in.reshape(M, K).contiguous()
            x_r, sx_r, x_c, sx_c = _exec_gen9_mxfp8_quant_u32(x_2d, False, True, bool(need_dw))
            w_r, sw_r, w_c, sw_c = _exec_gen9_mxfp8_quant_u32(w, False, True, bool(need_dx))
            y_pad = _mxfp8_scaled_mm_v2(x_r, sx_r, w_r.t(), sw_r)
            del x_r, sx_r, w_r, sw_r
            y = _gen9_narrow_rows(y_pad, M)
            del y_pad
            if bias is not None:
                y = y + bias.to(dtype=y.dtype)
            y_out = y.view(*orig_shape[:-1], w.shape[0])

        if need_bwd and any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(
                x_c if need_dw else empty,
                sx_c if need_dw else empty,
                w_c if need_dx else empty,
                sw_c if need_dx else empty,
            )
            ctx.meta = (orig_shape, M, x_in.dtype, w.dtype, bias.dtype if bias is not None else None)
        return y_out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_db = bool(ctx.needs_input_grad[2])
        if grad_out is None or not (need_dx or need_dw or need_db):
            return (None,) * 6

        x_c, sx_c, w_c, sw_c = ctx.saved_tensors
        orig_shape, M, x_dt, w_dt, b_dt = ctx.meta
        dy_2d = grad_out.reshape(M, grad_out.shape[-1]).contiguous()
        dx = dw = db = None

        with _gen9_no_autocast():
            if need_dx or need_dw:
                dy_r, sdy_r, dy_c, sdy_c = _exec_gen9_mxfp8_quant_u32(dy_2d, False, need_dx, need_dw, round_fp32=False)
                if need_dw:
                    dw = _mxfp8_wgrad_mm_v2(dy_c, sdy_c, x_c, sx_c, w_dt)
                if need_dx:
                    dx_pad = _mxfp8_scaled_mm_v2(dy_r, sdy_r, w_c.t(), sw_c)
                    dx_2d = _gen9_narrow_rows(dx_pad, M)
                    del dx_pad
                    if dx_2d.dtype != x_dt:
                        dx_2d = dx_2d.to(dtype=x_dt)
                    dx = dx_2d.view(orig_shape)
            if need_db and b_dt is not None:
                db = dy_2d.float().sum(dim=0).to(dtype=b_dt)

        return dx, dw, db, None, None, None


class _Gen9MXFP8LinearFn:
    forward = staticmethod(_RawGen9MXFP8LinearFn.forward)
    backward = staticmethod(_RawGen9MXFP8LinearFn.backward)

    @staticmethod
    def apply(
        x_in: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None,
        need_dx: bool,
        need_dw: bool,
        need_db: bool,
    ) -> torch.Tensor:
        if _gen9_is_standalone_fake(x_in, w, bias):
            any_bwd = bool(need_dx or need_dw or (need_db and bias is not None))
            if _gen9_has_oob_initialized_cuda_fake(x_in, w, bias):
                return _gen9_make_oob_fake_out((*x_in.shape[:-1], int(w.shape[0])), x_in.device, torch.bfloat16, any_bwd, ref_fake=x_in)
            grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
            with _gen9_no_autocast(), grad_ctx:
                xd = _gen9_prep_fake_grad_arg(x_in, bool(need_dx))
                wd = _gen9_prep_fake_grad_arg(w, bool(need_dw))
                acc_dt = (
                    torch.float64
                    if xd.dtype == torch.float64 or wd.dtype == torch.float64
                    else torch.float32
                )
                y = F.linear(xd.to(acc_dt), wd.to(acc_dt)).to(dtype=torch.bfloat16)
                if bias is not None:
                    bd = _gen9_prep_fake_grad_arg(bias, bool(need_db))
                    y = y + bd.to(dtype=torch.bfloat16)
                return y
        with (torch.no_grad() if _gen9_has_oob_initialized_cuda_fake(x_in, w, bias) else contextlib.nullcontext()):
            return _RawGen9MXFP8LinearFn.apply(x_in, w, bias, need_dx, need_dw, need_db)


def gen9_mxfp8_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1, got {tuple(x.shape)}")
    K = int(x.shape[-1])
    if K <= 0 or (K % 32 != 0):
        raise ValueError(f"Expected K > 0 and K % 32 == 0, got K={K}")
    if weight.ndim != 2 or int(weight.shape[1]) != K or (int(weight.shape[0]) % 32 != 0) or weight.device != x.device:
        raise ValueError(f"Invalid MXFP8 Linear weight {tuple(weight.shape)}@{weight.device} for K={K}@{x.device}")
    if bias is not None and (bias.ndim != 1 or int(bias.shape[0]) != int(weight.shape[0]) or bias.device != x.device):
        raise ValueError(f"Invalid MXFP8 Linear bias {tuple(bias.shape)}@{bias.device} for N={weight.shape[0]}@{x.device}")
    target_dtype = _resolve_gen9_input_dtype(x, allow_autocast=True)
    grad_en = torch.is_grad_enabled() or _gen9_in_reentrant_ckpt_pass1()
    need_dx = grad_en and bool(x.requires_grad)
    need_dw = grad_en and bool(weight.requires_grad)
    need_db = grad_en and (bias is not None) and bool(bias.requires_grad)
    oob_fake = _gen9_has_oob_initialized_cuda_fake(x, weight, bias)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        x_in = x.to(dtype=target_dtype) if x.dtype != target_dtype else x
        w_eff = weight.clone() if weight is x_in else weight
        return _Gen9MXFP8LinearFn.apply(x_in, w_eff, bias, need_dx, need_dw, need_db)


@_rebind_gen9_autograd_fn_name("_Gen9BHLDOutProjMXFP8Fn")
class _RawGen9BHLDOutProjMXFP8Fn:
    """`B1` + `C1`: Fast `[B, H, L, D]` strided MXFP8 `wo` using `_mxfp8_scaled_mm_v2` + `u32` quant (zero `F.scaled_mm`)."""

    @staticmethod
    def forward(
        ctx: Any,
        attn_bhld: torch.Tensor,
        wo: torch.Tensor,
        need_dx: bool,
        need_dw: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        B, H, L, D = attn_bhld.shape
        M = B * L
        need_bwd = bool(need_dx or need_dw)
        empty = _gen9_empty_sentinel(attn_bhld.device, attn_bhld.dtype) if _use_eager_fastpath(attn_bhld) else attn_bhld.new_empty((0,))

        with _gen9_no_autocast():
            a_row, sa_row, a_col_t, sa_col = _gen9_exec_mxfp8_bhld_to_blc(attn_bhld, bool(need_dw))
            w_row, sw_row, w_col_t, sw_col = _exec_gen9_mxfp8_quant_u32(wo, False, True, bool(need_dx))
            y_pad = _mxfp8_scaled_mm_v2(a_row, sa_row, w_row.t(), sw_row)
            del a_row, sa_row, w_row, sw_row
            y = _gen9_narrow_rows(y_pad, M)
            del y_pad
            y_blc = y.view(B, L, wo.shape[0])

        if need_bwd and any(ctx.needs_input_grad[:2]):
            ctx.save_for_backward(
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

        with _gen9_no_autocast():
            dy_row, sdy_row, dy_col_t, sdy_col = _exec_gen9_mxfp8_quant_u32(dy_2d, False, need_dx, need_dw, round_fp32=False)
            if need_dx:
                dx_pad = _mxfp8_scaled_mm_v2(dy_row, sdy_row, w_col_t.t(), sw_col)
                dx_2d = _gen9_narrow_rows(dx_pad, M)
                del dx_pad
                if dx_2d.dtype != x_dt:
                    dx_2d = dx_2d.to(dtype=x_dt)
                dx = dx_2d.view(B, L, H, D).transpose(1, 2)
            if need_dw:
                dw = _mxfp8_wgrad_mm_v2(dy_col_t, sdy_col, a_col_t, sa_col, w_dt)

        return dx, dw, None, None


class _Gen9BHLDOutProjMXFP8Fn:
    forward = staticmethod(_RawGen9BHLDOutProjMXFP8Fn.forward)
    backward = staticmethod(_RawGen9BHLDOutProjMXFP8Fn.backward)

    @staticmethod
    def apply(
        attn_bhld: torch.Tensor,
        wo: torch.Tensor,
        need_dx: bool,
        need_dw: bool,
    ) -> torch.Tensor:
        if _gen9_is_standalone_fake(attn_bhld, wo):
            any_bwd = bool(need_dx or need_dw)
            if _gen9_has_oob_initialized_cuda_fake(attn_bhld, wo):
                B_o, _, L_o, _ = attn_bhld.shape
                return _gen9_make_oob_fake_out((int(B_o), int(L_o), int(wo.shape[0])), attn_bhld.device, torch.bfloat16, any_bwd, ref_fake=attn_bhld)
            grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
            with _gen9_no_autocast(), grad_ctx:
                ad = _gen9_prep_fake_grad_arg(attn_bhld, bool(need_dx))
                wd = _gen9_prep_fake_grad_arg(wo, bool(need_dw))
                B, H, L, D = ad.shape
                acc_dt = torch.float64 if (ad.dtype == torch.float64 or wd.dtype == torch.float64) else torch.float32
                a_blc = ad.transpose(1, 2).reshape(B, L, H * D)
                return F.linear(a_blc.to(acc_dt), wd.to(acc_dt)).to(dtype=torch.bfloat16)
        with (torch.no_grad() if _gen9_has_oob_initialized_cuda_fake(attn_bhld, wo) else contextlib.nullcontext()):
            return _RawGen9BHLDOutProjMXFP8Fn.apply(attn_bhld, wo, need_dx, need_dw)


def gen9_bhld_out_proj_mxfp8(attn_bhld: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
    if attn_bhld.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, L, D] attn_bhld, got {tuple(attn_bhld.shape)}")
    _, H, _, D = attn_bhld.shape
    C = int(H) * int(D)
    if int(D) <= 0 or (int(D) % 32 != 0) or (C % 32 != 0):
        raise ValueError(f"Expected D > 0, D % 32 == 0, and (H*D) % 32 == 0, got {tuple(attn_bhld.shape)}")
    if wo.ndim != 2 or int(wo.shape[1]) != C or (int(wo.shape[0]) % 32 != 0) or wo.device != attn_bhld.device:
        raise ValueError(f"Invalid MXFP8 wo {tuple(wo.shape)}@{wo.device} for C={C}@{attn_bhld.device}")
    target_dtype = _resolve_gen9_input_dtype(attn_bhld, allow_autocast=True)
    grad_en = torch.is_grad_enabled() or _gen9_in_reentrant_ckpt_pass1()
    need_dx = grad_en and bool(attn_bhld.requires_grad)
    need_dw = grad_en and bool(wo.requires_grad)
    oob_fake = _gen9_has_oob_initialized_cuda_fake(attn_bhld, wo)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        a_in = attn_bhld.to(dtype=target_dtype) if attn_bhld.dtype != target_dtype else attn_bhld
        return _Gen9BHLDOutProjMXFP8Fn.apply(a_in, wo, need_dx, need_dw)


@_rebind_gen9_autograd_fn_name("_Gen9Q1V2SharedQKVNVFP4Fn")
class _RawGen9Q1V2SharedQKVNVFP4Fn:
    """`B2` `Q1-v2a`: Shared `(Add+)RMSNorm1 -> QKV` NVFP4 with optional **1-GEMM packed `[M, 6144]` forward**
    (zero extra quant launch, separate `wq/wk/wv` preserved for `NorOKLS(2048)`!)."""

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
        headrooms: tuple[float, ...],
        need_dx: bool,
        need_dres: bool,
        need_dnw: bool,
        need_dwq: bool,
        need_dwk: bool,
        need_dwv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        orig_shape = x_in.shape
        D = orig_shape[-1]
        prefix = orig_shape[:-1]
        M = x_in.numel() // D
        has_res = res_in is not None
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_any_dw = bool(need_dwq or need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_any_dw)
        empty = _gen9_empty_sentinel(x_in.device, x_in.dtype) if _use_eager_fastpath(x_in) else x_in.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)
        packed_w = False
        seed_wqkv_on_bwd = False

        with _gen9_no_autocast():
            x_2d = x_in.reshape(M, D).contiguous()
            res_2d = res_in.reshape(M, D).contiguous() if has_res and res_in is not None else empty

            if delayed:
                assert amax_ring is not None
                _gen9_exec_nvfp4_qkv_rotate_ring(amax_ring, need_bwd, act_ref=x_2d)
            else:
                _gen9_maybe_advance_gpu_sr_seed_in_capture(x_2d, bool(use_bwd_sr))

            sr_col = _gen9_fwd_col_sr(use_bwd_sr)  # bb0530a CroissAttn Gap #1 parity (forward col operands)
            x_sum_raw, y_out, rstd, h_row, sh_row, h_col_t, sh_col, sh_g_row, sh_g_col = _gen9_exec_qkv_rmsnorm_nvfp4_quant(
                x_2d, res_2d, norm_w, float(eps), has_res, bool(return_y), bool(use_rht), True, need_any_dw,
                use_sr_col=sr_col,
            )

            if delayed:
                assert amax_ring is not None
                can_pack_w, _ = _gen9_ckpt_replay_or_record(
                    "qkv_pw",
                    lambda: bool(
                        wq.shape == wk.shape == wv.shape
                        and wq.dtype == wk.dtype == wv.dtype
                        and (wq.shape[0] % 128 == 0)
                        and (wq.shape[1] % 64 == 0)
                        and _gen9_safe_is_ring_site_seeded(amax_ring, _so_nv4q.QKV_SITE_WQKV)
                    ),
                )
                if can_pack_w:
                    packed_w = True
                    w_row_all, sw_row_all, wq_col_t, swq_col, swq_g = _gen9_exec_qkv_batched3_delayed(
                        wq, wk, wv, amax_ring, _so_nv4q.QKV_SITE_WQKV, float(headrooms[_so_nv4q.QKV_SITE_WQKV]),
                        0, bool(use_rht), False, True, 0, True, need_dh,
                        use_sr_col=sr_col, act_ref=x_2d,
                    )
                    swk_g = swv_g = swq_g
                    wk_col_t = swk_col = wv_col_t = swv_col = empty
                else:
                    wq_row, swq_row, wq_col_t, swq_col, swq_g = _gen9_exec_nvfp4_mlp_single_load_delayed(
                        wq, empty, amax_ring, _so_nv4q.QKV_SITE_WQ, float(headrooms[_so_nv4q.QKV_SITE_WQ]), 0,
                        bool(use_rht), False, True, 0, True, need_dh, False,
                        use_sr_col=sr_col, is_weight=True, act_ref=x_2d,
                    )
                    wk_row, swk_row, wk_col_t, swk_col, swk_g = _gen9_exec_nvfp4_mlp_single_load_delayed(
                        wk, empty, amax_ring, _so_nv4q.QKV_SITE_WK, float(headrooms[_so_nv4q.QKV_SITE_WK]), 0,
                        bool(use_rht), False, True, 0, True, need_dh, False,
                        use_sr_col=sr_col, is_weight=True, act_ref=x_2d,
                    )
                    wv_row, swv_row, wv_col_t, swv_col, swv_g = _gen9_exec_nvfp4_mlp_single_load_delayed(
                        wv, empty, amax_ring, _so_nv4q.QKV_SITE_WV, float(headrooms[_so_nv4q.QKV_SITE_WV]), 0,
                        bool(use_rht), False, True, 0, True, need_dh, False,
                        use_sr_col=sr_col, is_weight=True, act_ref=x_2d,
                    )
                    # #1736-3: Set `seed_wqkv_on_bwd` unconditionally whenever unpacked `WQ/WK/WV` run in forward
                    # (including during reentrant checkpoint Pass-2 recomputation, where Pass-1 ran under `no_grad`!);
                    # `_impl_gen9_seed_packed_site` already no-ops during recompute and seeds on actual backward!
                    if (
                        wq.shape == wk.shape == wv.shape
                        and (wq.shape[0] % 128 == 0)
                        and (wq.shape[1] % 64 == 0)
                    ):
                        seed_wqkv_on_bwd = True
            else:
                wq_row, swq_row, wq_col_t, swq_col, swq_g = _gen9_exec_nvfp4_single_load_dual(
                    wq, empty, 0, bool(use_rht), False, True, need_dh,
                    use_sr_col=sr_col, is_weight=True,
                )
                wk_row, swk_row, wk_col_t, swk_col, swk_g = _gen9_exec_nvfp4_single_load_dual(
                    wk, empty, 0, bool(use_rht), False, True, need_dh,
                    use_sr_col=sr_col, is_weight=True,
                )
                wv_row, swv_row, wv_col_t, swv_col, swv_g = _gen9_exec_nvfp4_single_load_dual(
                    wv, empty, 0, bool(use_rht), False, True, need_dh,
                    use_sr_col=sr_col, is_weight=True,
                )

            if packed_w and use_packed_fwd:
                N_out = wq.shape[0]
                K_half = w_row_all.shape[2]
                w_cat = w_row_all.view(3 * N_out, K_half)
                sw_cat = sw_row_all.view(3 * sw_row_all.shape[1], sw_row_all.shape[2])
                qkv_pad = _nvfp4_scaled_mm_v2(h_row, sh_row, sh_g_row, w_cat.t(), sw_cat, swq_g)
                del h_row, sh_row, w_row_all, sw_row_all
                qkv_m = _gen9_narrow_rows(qkv_pad, M)
                q, k, v = _exec_gen9_split3_bf16(qkv_m)
                del qkv_pad, qkv_m
            else:
                if packed_w:
                    wq_row, wk_row, wv_row = w_row_all[0], w_row_all[1], w_row_all[2]
                    swq_row, swk_row, swv_row = sw_row_all[0], sw_row_all[1], sw_row_all[2]
                    del w_row_all, sw_row_all
                q_pad = _nvfp4_scaled_mm_v2(h_row, sh_row, sh_g_row, wq_row.t(), swq_row, swq_g)
                k_pad = _nvfp4_scaled_mm_v2(h_row, sh_row, sh_g_row, wk_row.t(), swk_row, swk_g)
                v_pad = _nvfp4_scaled_mm_v2(h_row, sh_row, sh_g_row, wv_row.t(), swv_row, swv_g)
                del h_row, sh_row, wq_row, swq_row, wk_row, swk_row, wv_row, swv_row
                q = _gen9_narrow_rows(q_pad, M)
                k = _gen9_narrow_rows(k_pad, M)
                v = _gen9_narrow_rows(v_pad, M)
                del q_pad, k_pad, v_pad

            x_sum_v = x_sum_raw.view(orig_shape) if has_res else x_sum_raw
            y_out_v = y_out.view(orig_shape) if return_y else y_out
            if q.shape[1] != wq.shape[0]:
                q = q[:, : wq.shape[0]].contiguous()
            if k.shape[1] != wk.shape[0]:
                k = k[:, : wk.shape[0]].contiguous()
            if v.shape[1] != wv.shape[0]:
                v = v[:, : wv.shape[0]].contiguous()
            q_v = q.view(*prefix, wq.shape[0])
            k_v = k.view(*prefix, wk.shape[0])
            v_v = v.view(*prefix, wv.shape[0])
            ring_bwd = _gen9_exec_snap_bwd_ring(amax_ring) if (delayed and amax_ring is not None) else empty

        non_diff: list[torch.Tensor] = []
        if not return_y:
            non_diff.append(y_out_v)
        if not has_res:
            non_diff.append(x_sum_v)
        if non_diff:
            ctx.mark_non_differentiable(*non_diff)

        if need_bwd and any(ctx.needs_input_grad[:6]):
            # Save direct HOP input `x_in` when `not has_res` (avoids Dynamo HOP view-aliasing error on `x_2d`, #1535)
            x_save = (x_sum_raw if has_res else x_in) if need_dh else empty
            ctx.save_for_backward(
                x_save,
                norm_w if need_dh else empty,
                rstd if need_dh else empty,
                h_col_t if need_any_dw else empty,
                sh_col if need_any_dw else empty,
                sh_g_col if need_any_dw else empty,
                wq_col_t if need_dh else empty,
                swq_col if need_dh else empty,
                swq_g if need_dh else empty,
                wk_col_t if (need_dh and not packed_w) else empty,
                swk_col if (need_dh and not packed_w) else empty,
                swk_g if (need_dh and not packed_w) else empty,
                wv_col_t if (need_dh and not packed_w) else empty,
                swv_col if (need_dh and not packed_w) else empty,
                swv_g if (need_dh and not packed_w) else empty,
                ring_bwd,
            )
            ctx.meta = (
                orig_shape, M, has_res, bool(return_y), bool(use_rht), bool(use_bwd_sr),
                delayed, packed_w, seed_wqkv_on_bwd, headrooms,
                x_in.dtype, res_in.dtype if has_res and res_in is not None else x_in.dtype,
                norm_w.dtype, wq.dtype, wk.dtype, wv.dtype,
            )
        return x_sum_v, y_out_v, q_v, k_v, v_v

    @staticmethod
    def backward(ctx: Any, grad_x_sum, grad_y, grad_q, grad_k, grad_v):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dres = bool(ctx.needs_input_grad[1])
        need_dnw = bool(ctx.needs_input_grad[2])
        need_dwq = bool(ctx.needs_input_grad[3])
        need_dwk = bool(ctx.needs_input_grad[4])
        need_dwv = bool(ctx.needs_input_grad[5])
        need_dh = need_dx or need_dres or need_dnw
        if not (need_dh or need_dwq or need_dwk or need_dwv):
            return (None,) * 20

        (
            x_saved, norm_w, rstd, h_col_t, sh_col, sh_g_col,
            wq_col_t, swq_col, swq_g, wk_col_t, swk_col, swk_g, wv_col_t, swv_col, swv_g,
            ring_bwd,
        ) = ctx.saved_tensors
        (
            orig_shape, M, has_res, return_y, use_rht, use_bwd_sr,
            delayed, packed_w, seed_wqkv_on_bwd, headrooms,
            x_dt, res_dt, nw_dt, wq_dt, wk_dt, wv_dt,
        ) = ctx.meta
        amax_ring = ring_bwd if delayed else None
        empty = _gen9_empty_sentinel(x_saved.device, x_saved.dtype) if _use_eager_fastpath(x_saved) else x_saved.new_empty((0,))

        dx = dres = dnw = dwq = dwk = dwv = None
        dh_terms: list[torch.Tensor] = []

        def _quant_dg(g_t: torch.Tensor, site: int, need_c: bool):
            gc = g_t.contiguous()
            if delayed:
                assert amax_ring is not None
                return _gen9_exec_nvfp4_mlp_single_load_delayed(
                    gc, empty, amax_ring, site, float(headrooms[site]), 0,
                    use_rht, use_bwd_sr, True, 0, need_dh, need_c, False, act_ref=gc,
                )
            return _gen9_exec_nvfp4_single_load_dual(
                gc, empty, 0, use_rht, use_bwd_sr, need_dh, need_c,
            )

        with _gen9_no_autocast():
            gq_2d = grad_q.reshape(M, grad_q.shape[-1]) if grad_q is not None else None
            gk_2d = grad_k.reshape(M, grad_k.shape[-1]) if grad_k is not None else None
            gv_2d = grad_v.reshape(M, grad_v.shape[-1]) if grad_v is not None else None
            use_packed3_dg = bool(
                delayed
                and packed_w
                and amax_ring is not None
                and gq_2d is not None
                and gk_2d is not None
                and gv_2d is not None
                and gq_2d.shape == gk_2d.shape == gv_2d.shape
                and gq_2d.dtype == gk_2d.dtype == gv_2d.dtype
                and (gq_2d.shape[1] % 128 == 0)
                and (need_dwq == need_dwk == need_dwv)
                and (wq_dt == wk_dt == wv_dt)
                and (need_dh or need_dwq)
                and _gen9_safe_is_ring_site_seeded(amax_ring, _so_nv4q.QKV_SITE_DQKV)
            )
            if use_packed3_dg:
                assert amax_ring is not None
                assert gq_2d is not None and gk_2d is not None and gv_2d is not None
                dg_row, sdg_row, dg_col, sdg_col, sdg_g = _gen9_exec_qkv_batched3_delayed(
                    gq_2d, gk_2d, gv_2d, amax_ring, _so_nv4q.QKV_SITE_DQKV,
                    float(headrooms[_so_nv4q.QKV_SITE_DQKV]), 1, use_rht, use_bwd_sr, True, 0,
                    need_dh, need_dwq, act_ref=gq_2d,
                )
                if need_dwq:
                    dw_all = _nvfp4_wgrad_mm_v2(dg_col, sdg_col, sdg_g, h_col_t.t(), sh_col, sh_g_col, wq_dt)
                    dwq, dwk, dwv = dw_all.chunk(3, dim=0)
                if need_dh:
                    dh_all = _nvfp4_scaled_mm_v2(dg_row, sdg_row, sdg_g, wq_col_t.t(), swq_col, swq_g)
                    dh_terms.append(_gen9_narrow_rows(dh_all, M))
                del dg_row, sdg_row, dg_col, sdg_col
            else:
                if packed_w and need_dh:
                    raw_wq_col = wq_col_t
                    D_in, n3_half = raw_wq_col.shape
                    n_half = n3_half // 3
                    num_c_t = _ceil_div(D_in, 128)
                    nr_a = swq_col.shape[1] // 12
                    sw_5d = swq_col.view(torch.uint8).view(num_c_t, 3, nr_a, 128, 4)
                    wq_col_t = raw_wq_col[:, 0:n_half].contiguous()
                    wk_col_t = raw_wq_col[:, n_half : 2 * n_half].contiguous()
                    wv_col_t = raw_wq_col[:, 2 * n_half : 3 * n_half].contiguous()
                    swq_col = sw_5d[:, 0].contiguous().view(num_c_t * 128, nr_a * 4).view(torch.float8_e4m3fn)
                    swk_col = sw_5d[:, 1].contiguous().view(num_c_t * 128, nr_a * 4).view(torch.float8_e4m3fn)
                    swv_col = sw_5d[:, 2].contiguous().view(num_c_t * 128, nr_a * 4).view(torch.float8_e4m3fn)
                    swk_g = swv_g = swq_g

                if gq_2d is not None and (need_dh or need_dwq):
                    dq_r, sdq_r, dq_c, sdq_c, sdq_g = _quant_dg(gq_2d, _so_nv4q.QKV_SITE_DQ, need_dwq)
                    if need_dwq:
                        dwq = _nvfp4_wgrad_mm_v2(dq_c, sdq_c, sdq_g, h_col_t.t(), sh_col, sh_g_col, wq_dt)
                    if need_dh:
                        dh_q = _nvfp4_scaled_mm_v2(dq_r, sdq_r, sdq_g, wq_col_t.t(), swq_col, swq_g)
                        dh_terms.append(_gen9_narrow_rows(dh_q, M))
                if gk_2d is not None and (need_dh or need_dwk):
                    dk_r, sdk_r, dk_c, sdk_c, sdk_g = _quant_dg(gk_2d, _so_nv4q.QKV_SITE_DK, need_dwk)
                    if need_dwk:
                        dwk = _nvfp4_wgrad_mm_v2(dk_c, sdk_c, sdk_g, h_col_t.t(), sh_col, sh_g_col, wk_dt)
                    if need_dh:
                        dh_k = _nvfp4_scaled_mm_v2(dk_r, sdk_r, sdk_g, wk_col_t.t(), swk_col, swk_g)
                        dh_terms.append(_gen9_narrow_rows(dh_k, M))
                if gv_2d is not None and (need_dh or need_dwv):
                    dv_r, sdv_r, dv_c, sdv_c, sdv_g = _quant_dg(gv_2d, _so_nv4q.QKV_SITE_DV, need_dwv)
                    if need_dwv:
                        dwv = _nvfp4_wgrad_mm_v2(dv_c, sdv_c, sdv_g, h_col_t.t(), sh_col, sh_g_col, wv_dt)
                    if need_dh:
                        dh_v = _nvfp4_scaled_mm_v2(dv_r, sdv_r, sdv_g, wv_col_t.t(), swv_col, swv_g)
                        dh_terms.append(_gen9_narrow_rows(dh_v, M))

                if (
                    delayed
                    and amax_ring is not None
                    and gq_2d is not None
                    and gk_2d is not None
                    and gv_2d is not None
                    and gq_2d.shape == gk_2d.shape == gv_2d.shape
                    and (gq_2d.shape[1] % 128 == 0)
                ):
                    _gen9_exec_qkv_seed_packed_site(
                        amax_ring,
                        _so_nv4q.QKV_SITE_DQKV,
                        _so_nv4q.QKV_SITE_DQ,
                        _so_nv4q.QKV_SITE_DK,
                        _so_nv4q.QKV_SITE_DV,
                        act_ref=gq_2d,
                    )

            if seed_wqkv_on_bwd and delayed and amax_ring is not None:
                act_seed_ref = gq_2d if gq_2d is not None else (gk_2d if gk_2d is not None else (gv_2d if gv_2d is not None else x_saved))
                _gen9_exec_qkv_seed_packed_site(
                    amax_ring,
                    _so_nv4q.QKV_SITE_WQKV,
                    _so_nv4q.QKV_SITE_WQ,
                    _so_nv4q.QKV_SITE_WK,
                    _so_nv4q.QKV_SITE_WV,
                    act_ref=act_seed_ref,
                )

            D_norm = int(norm_w.shape[0])
            if need_dh and return_y and grad_y is not None and grad_y.numel() > 0:
                dh_terms.append(grad_y.reshape(M, D_norm).contiguous())

            if need_dh:
                x_eff = x_saved.reshape(M, D_norm)
                has_gx = bool(has_res and grad_x_sum is not None and grad_x_sum.numel() > 0)
                gx_2d = grad_x_sum.reshape(M, D_norm) if has_gx and grad_x_sum is not None else None
                if len(dh_terms) > 0:
                    dy1 = dh_terms[0]
                    dy2 = dh_terms[1] if len(dh_terms) > 1 else dy1
                    dy3 = dh_terms[2] if len(dh_terms) > 2 else dy1
                    dy4 = dh_terms[3] if len(dh_terms) > 3 else dy1
                    want_fp32 = bool(
                        x_eff.dtype != torch.float64
                        and (
                            (need_dx and x_dt == torch.float32)
                            or (need_dres and has_res and res_dt == torch.float32)
                            or (has_gx and gx_2d is not None and gx_2d.dtype == torch.float32)
                        )
                    )
                    gx_arg = gx_2d.contiguous() if (has_gx and gx_2d is not None) else dy1
                    dx_sum, dnw_raw = _gen9_exec_rmsnorm_bwd_multi(
                        x_eff, norm_w, dy1, dy2, dy3, dy4, gx_arg, rstd,
                        len(dh_terms) > 1, len(dh_terms) > 2, len(dh_terms) > 3, has_gx, out_fp32=want_fp32,
                    )
                    if need_dx:
                        dx = (dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum).view(orig_shape)
                    if need_dres and has_res:
                        dres = (dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum).view(orig_shape)
                else:
                    dx_sum = gx_2d.contiguous() if gx_2d is not None else torch.zeros_like(x_eff)
                    dnw_raw = torch.zeros_like(norm_w)
                    if need_dx:
                        dx = (dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum).view(orig_shape)
                    if need_dres and has_res:
                        dres = (dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum).view(orig_shape)

                if need_dnw:
                    dnw = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 14


class _Gen9Q1V2SharedQKVNVFP4Fn:
    forward = staticmethod(_RawGen9Q1V2SharedQKVNVFP4Fn.forward)
    backward = staticmethod(_RawGen9Q1V2SharedQKVNVFP4Fn.backward)

    @staticmethod
    def apply(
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
        headrooms: tuple[float, ...],
        need_dx: bool,
        need_dres: bool,
        need_dnw: bool,
        need_dwq: bool,
        need_dwk: bool,
        need_dwv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if _gen9_is_standalone_fake(x_in, res_in, norm_w, wq, wk, wv, amax_ring):
            has_res = res_in is not None
            need_dh = bool(need_dx or (need_dres and has_res) or need_dnw)
            any_bwd = bool(need_dh or need_dwq or need_dwk or need_dwv)
            if _gen9_has_oob_initialized_cuda_fake(x_in, res_in, norm_w, wq, wk, wv, amax_ring):
                prefix = x_in.shape[:-1]
                return (
                    _gen9_make_oob_fake_out(tuple(x_in.shape), x_in.device, x_in.dtype, bool(need_dx or need_dres), ref_fake=x_in)
                    if has_res
                    else _gen9_make_oob_fake_out((0,), x_in.device, x_in.dtype, False, ref_fake=x_in),
                    _gen9_make_oob_fake_out(tuple(x_in.shape), x_in.device, x_in.dtype, need_dh, ref_fake=x_in)
                    if bool(return_y)
                    else _gen9_make_oob_fake_out((0,), x_in.device, x_in.dtype, False, ref_fake=x_in),
                    _gen9_make_oob_fake_out((*prefix, int(wq.shape[0])), x_in.device, torch.bfloat16, bool(need_dh or need_dwq), ref_fake=x_in),
                    _gen9_make_oob_fake_out((*prefix, int(wk.shape[0])), x_in.device, torch.bfloat16, bool(need_dh or need_dwk), ref_fake=x_in),
                    _gen9_make_oob_fake_out((*prefix, int(wv.shape[0])), x_in.device, torch.bfloat16, bool(need_dh or need_dwv), ref_fake=x_in),
                )
            grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
            with _gen9_no_autocast(), grad_ctx:
                xd = _gen9_prep_fake_grad_arg(x_in, bool(need_dx))
                nwd = _gen9_prep_fake_grad_arg(norm_w, bool(need_dnw))
                wqd = _gen9_prep_fake_grad_arg(wq, bool(need_dwq))
                wkd = _gen9_prep_fake_grad_arg(wk, bool(need_dwk))
                wvd = _gen9_prep_fake_grad_arg(wv, bool(need_dwv))
                acc_dt = (
                    torch.float64
                    if any(t.dtype == torch.float64 for t in (xd, nwd, wqd, wkd, wvd))
                    or (res_in is not None and res_in.dtype == torch.float64)
                    else torch.float32
                )
                if has_res and res_in is not None:
                    rd = _gen9_prep_fake_grad_arg(res_in, bool(need_dres))
                    x_eff = (xd.to(acc_dt) + rd.to(acc_dt)).to(dtype=xd.dtype)
                    x_sum_v = x_eff
                else:
                    x_eff = xd
                    x_sum_v = xd.new_empty((0,))
                xf = x_eff.to(acc_dt)
                hf = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps)) * nwd.to(acc_dt)
                y_out_v = hf.to(dtype=x_eff.dtype) if bool(return_y) else xd.new_empty((0,))
                q_v = F.linear(hf, wqd.to(acc_dt)).to(dtype=torch.bfloat16)
                k_v = F.linear(hf, wkd.to(acc_dt)).to(dtype=torch.bfloat16)
                v_v = F.linear(hf, wvd.to(acc_dt)).to(dtype=torch.bfloat16)
                return x_sum_v, y_out_v, q_v, k_v, v_v
        with (torch.no_grad() if _gen9_has_oob_initialized_cuda_fake(x_in, res_in, norm_w, wq, wk, wv, amax_ring) else contextlib.nullcontext()):
            return _RawGen9Q1V2SharedQKVNVFP4Fn.apply(
                x_in, res_in, norm_w, wq, wk, wv, amax_ring, eps, return_y, use_rht, use_bwd_sr,
                use_delayed_amax, use_packed_fwd, headrooms, need_dx, need_dres, need_dnw, need_dwq, need_dwk, need_dwv,
            )


def gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    *,
    amax_ring: torch.Tensor | None = None,
    eps: float = 1e-6,
    return_y: bool = False,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_delayed_amax: bool = True,
    use_packed_fwd: bool = True,
    headrooms: tuple[float, ...] = _so_nv4q.DEFAULT_QKV_HEADROOMS,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    min_hr = int(getattr(_so_nv4q, "NVFP4_QKV_RING_NUM_SITES", len(_so_nv4q.DEFAULT_QKV_HEADROOMS)))
    if len(headrooms) < min_hr:
        raise ValueError(f"Expected at least {min_hr} QKV headrooms, got {len(headrooms)}")
    _gen9_note_live_ring_input(amax_ring)
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1, got {tuple(x.shape)}")
    if residual is not None and (residual.shape != x.shape or residual.device != x.device):
        raise ValueError(f"residual {tuple(residual.shape)}@{residual.device} != x {tuple(x.shape)}@{x.device}")
    D = int(x.shape[-1])
    if D <= 0 or (D % 64 != 0):
        raise ValueError(f"Expected D > 0 and D % 64 == 0, got D={D}")
    if norm_weight.ndim != 1 or int(norm_weight.shape[0]) != D or norm_weight.device != x.device:
        raise ValueError(f"norm_weight {tuple(norm_weight.shape)}@{norm_weight.device} != ({D},)@{x.device}")
    for wn, wt in (("wq", wq), ("wk", wk), ("wv", wv)):
        if wt.ndim != 2 or int(wt.shape[1]) != D or int(wt.shape[0]) <= 0 or (int(wt.shape[0]) % 64 != 0) or wt.device != x.device:
            raise ValueError(f"Invalid {wn}={tuple(wt.shape)}@{wt.device} for D={D}@{x.device}")
    if use_delayed_amax and amax_ring is not None:
        _gen9_validate_amax_ring(amax_ring, ref_device=x.device, min_sites=min_hr)
    sum_dt = _resolve_gen9_add_sum_dtype(x, residual)
    grad_en = torch.is_grad_enabled() or _gen9_in_reentrant_ckpt_pass1()
    need_dx = grad_en and bool(x.requires_grad)
    need_dres = grad_en and (residual is not None and bool(residual.requires_grad))
    need_dnw = grad_en and bool(norm_weight.requires_grad)
    need_dwq = grad_en and bool(wq.requires_grad)
    need_dwk = grad_en and bool(wk.requires_grad)
    need_dwv = grad_en and bool(wv.requires_grad)
    oob_fake = _gen9_has_oob_initialized_cuda_fake(x, residual, norm_weight, wq, wk, wv, amax_ring)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        x_in = x.to(dtype=sum_dt) if x.dtype != sum_dt else x
        if residual is not None:
            r_src = residual.clone() if residual is x else residual
            r_in: torch.Tensor | None = r_src.to(dtype=sum_dt) if r_src.dtype != sum_dt else r_src
        else:
            r_in = None
        wk_eff = wk.clone() if wk is wq else wk
        wv_eff = wv.clone() if (wv is wq or wv is wk_eff) else wv
        x_sum, y_out, q, k, v = _Gen9Q1V2SharedQKVNVFP4Fn.apply(
            x_in, r_in, norm_weight, wq, wk_eff, wv_eff, amax_ring, float(eps),
            bool(return_y), bool(use_rht), bool(use_bwd_sr),
            bool(use_delayed_amax and amax_ring is not None), bool(use_packed_fwd),
            tuple(float(h) for h in headrooms),
            need_dx, need_dres, need_dnw, need_dwq, need_dwk, need_dwv,
        )
        return (x_sum if residual is not None else x), (y_out if return_y else None), q, k, v


@_rebind_gen9_autograd_fn_name("_Gen9Q1V2AsymQNVFP4KVMXFP8Fn")
class _RawGen9Q1V2AsymQNVFP4KVMXFP8Fn:
    """`B2` `Q1-v2b` `AsymKV-FA3D`: Single-Read `(Add+)RMSNorm + AsymKV Pool` -> `Q(NVFP4)` + Packed-2 `[wk; wv]` MXFP8!"""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        res_2d: torch.Tensor | None,
        norm_w: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        amax_ring: torch.Tensor | None,
        B: int,
        L: int,
        n_prefix: int,
        T: int,
        H: int,
        W: int,
        stride: int,
        eps: float,
        use_rht: bool,
        use_bwd_sr: bool,
        use_delayed_amax: bool,
        use_packed_kv_fwd: bool,
        headrooms: tuple[float, ...],
        need_dx: bool,
        need_dres: bool,
        need_dnw: bool,
        need_dwq: bool,
        need_dwk: bool,
        need_dwv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        has_res = res_2d is not None
        s = max(1, int(stride))
        L_kv = _gen9_asym_l_kv(n_prefix, T, H, W, s)
        M_kv = B * L_kv
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_dw_kv = bool(need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_dwq or need_dw_kv)
        empty = _gen9_empty_sentinel(x_2d.device, x_2d.dtype) if _use_eager_fastpath(x_2d) else x_2d.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)
        can_pack_kv = bool(
            wk.shape == wv.shape
            and wk.dtype == wv.dtype
            and (wk.shape[0] % 128 == 0)
            and (wk.shape[1] % 32 == 0)
        )

        with _gen9_no_autocast():
            if delayed:
                assert amax_ring is not None
                _gen9_exec_nvfp4_qkv_rotate_ring(amax_ring, need_bwd, act_ref=x_2d)
            else:
                _gen9_maybe_advance_gpu_sr_seed_in_capture(x_2d, bool(use_bwd_sr))

            # 1. Single-Read `(Add+)RMSNorm + AsymKV Pool` -> (x_sum, rstd, h_kv, s_glob_row, s_glob_col)
            x_sum_raw, rstd, h_kv, sh_g_row, sh_g_col = _exec_gen9_add_rmsnorm_asym_pool(
                x_2d, res_2d if has_res and res_2d is not None else empty, norm_w,
                float(eps), has_res, has_res, True, bool(use_rht),
                B, L, n_prefix, T, H, W, s,
            )
            x_eff = x_sum_raw if has_res else x_2d

            # 2. Full-res Q NVFP4 Stage-2 quant (from L2-hot x_eff + rstd + analytical s_global)
            sr_col = _gen9_fwd_col_sr(use_bwd_sr)  # bb0530a CroissAttn Gap #1 parity (forward col operands)
            h_row, sh_row, h_col_t, sh_col = _gen9_exec_nvfp4_rmsnorm_stage2_from_xsum(
                x_eff, rstd, norm_w, sh_g_row, sh_g_col, bool(use_rht), True, bool(need_dwq),
                use_sr_col=sr_col,
            )

            # 3. Coalesced `u32` MXFP8 quant on FP32 L2-hot `h_kv` (`round_fp32=False` preserves unrounded FP32 pool, #1617-6)
            hkv_row, shkv_row, hkv_col_t, shkv_col = _exec_gen9_mxfp8_quant_u32(
                h_kv, False, True, need_dw_kv, round_fp32=False
            )
            del h_kv

            # 4. Quantize `wq` (NVFP4) and `[wk; wv]` (1-launch packed-2 `u32` MXFP8!)
            if delayed:
                assert amax_ring is not None
                wq_row, swq_row, wq_col_t, swq_col, swq_g = _gen9_exec_nvfp4_mlp_single_load_delayed(
                    wq, empty, amax_ring, _so_nv4q.QKV_SITE_WQ, float(headrooms[_so_nv4q.QKV_SITE_WQ]), 0,
                    bool(use_rht), False, True, 0, True, need_dh, False,
                    use_sr_col=sr_col, is_weight=True, act_ref=x_2d,
                )
            else:
                wq_row, swq_row, wq_col_t, swq_col, swq_g = _gen9_exec_nvfp4_single_load_dual(
                    wq, empty, 0, bool(use_rht), False, True, need_dh,
                    use_sr_col=sr_col, is_weight=True,
                )

            q_pad = _nvfp4_scaled_mm_v2(h_row, sh_row, sh_g_row, wq_row.t(), swq_row, swq_g)
            del h_row, sh_row, wq_row, swq_row
            q = _gen9_narrow_rows(q_pad, M)
            del q_pad

            if can_pack_kv:
                wkv_row, swkv_row, wkv_col_t, swkv_col = _exec_gen9_mxfp8_quant_packed2_u32(
                    wk, wv, 0, False, True, need_dh
                )
                if use_packed_kv_fwd:
                    kv_pad = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wkv_row.t(), swkv_row)
                    del hkv_row, shkv_row, wkv_row, swkv_row
                    kv_m = _gen9_narrow_rows(kv_pad, M_kv)
                    k, v = _exec_gen9_split2_bf16(kv_m)
                    del kv_pad, kv_m
                else:
                    N_kv = wk.shape[0]
                    sr_half = swkv_row.shape[0] // 2
                    k_pad = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wkv_row[:N_kv].t(), swkv_row[:sr_half])
                    v_pad = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wkv_row[N_kv:].t(), swkv_row[sr_half:])
                    del hkv_row, shkv_row, wkv_row, swkv_row
                    k = _gen9_narrow_rows(k_pad, M_kv)
                    v = _gen9_narrow_rows(v_pad, M_kv)
                    del k_pad, v_pad
                wv_col_t = swv_col = empty
            else:
                wk_row, swk_row, wkv_col_t, swkv_col = _exec_gen9_mxfp8_quant_u32(wk, False, True, need_dh)
                wv_row, swv_row, wv_col_t, swv_col = _exec_gen9_mxfp8_quant_u32(wv, False, True, need_dh)
                k_pad = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wk_row.t(), swk_row)
                v_pad = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wv_row.t(), swv_row)
                del hkv_row, shkv_row, wk_row, swk_row, wv_row, swv_row
                k = _gen9_narrow_rows(k_pad, M_kv)
                v = _gen9_narrow_rows(v_pad, M_kv)
                del k_pad, v_pad

            if q.shape[1] != wq.shape[0]:
                q = q[:, : wq.shape[0]].contiguous()
            ring_bwd = _gen9_exec_snap_bwd_ring(amax_ring) if (delayed and amax_ring is not None) else empty

        if not has_res:
            ctx.mark_non_differentiable(x_sum_raw)

        if need_bwd and any(ctx.needs_input_grad[:6]):
            ctx.save_for_backward(
                x_eff if need_dh else empty,
                norm_w if need_dh else empty,
                rstd if need_dh else empty,
                h_col_t if need_dwq else empty,
                sh_col if need_dwq else empty,
                sh_g_col if need_dwq else empty,
                hkv_col_t if need_dw_kv else empty,
                shkv_col if need_dw_kv else empty,
                wq_col_t if need_dh else empty,
                swq_col if need_dh else empty,
                swq_g if need_dh else empty,
                wkv_col_t if need_dh else empty,
                swkv_col if need_dh else empty,
                wv_col_t if (need_dh and not can_pack_kv) else empty,
                swv_col if (need_dh and not can_pack_kv) else empty,
                ring_bwd,
            )
            ctx.meta = (
                M, M_kv, B, L, n_prefix, T, H, W, s, has_res, can_pack_kv, wk.shape[0],
                bool(use_rht), bool(use_bwd_sr), delayed, headrooms,
                x_2d.dtype, res_2d.dtype if has_res and res_2d is not None else x_2d.dtype,
                norm_w.dtype, wq.dtype, wk.dtype, wv.dtype,
            )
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
            return (None,) * 26

        (
            x_eff, norm_w, rstd, h_col_t, sh_col, sh_g_col, hkv_col_t, shkv_col,
            wq_col_t, swq_col, swq_g, wkv_col_t, swkv_col, wv_col_t, swv_col,
            ring_bwd,
        ) = ctx.saved_tensors
        (
            M, M_kv, B, L, n_prefix, T, H, W, s, has_res, can_pack_kv, N_kv,
            use_rht, use_bwd_sr, delayed, headrooms,
            x_dt, res_dt, nw_dt, wq_dt, wk_dt, wv_dt,
        ) = ctx.meta
        amax_ring = ring_bwd if delayed else None
        empty = _gen9_empty_sentinel(x_eff.device, x_eff.dtype) if _use_eager_fastpath(x_eff) else x_eff.new_empty((0,))

        dx = dres = dnw = dwq = dwk = dwv = None
        dh_q = dh_kv_k = dh_kv_v = None

        with _gen9_no_autocast():
            if grad_q is not None and (need_dh or need_dwq):
                dqc = grad_q.contiguous()
                if delayed:
                    assert amax_ring is not None
                    dq_r, sdq_r, dq_c, sdq_c, sdq_g = _gen9_exec_nvfp4_mlp_single_load_delayed(
                        dqc, empty, amax_ring, _so_nv4q.QKV_SITE_DQ, float(headrooms[_so_nv4q.QKV_SITE_DQ]), 0,
                        use_rht, use_bwd_sr, True, 0, need_dh, need_dwq, False, act_ref=dqc,
                    )
                else:
                    dq_r, sdq_r, dq_c, sdq_c, sdq_g = _gen9_exec_nvfp4_single_load_dual(
                        dqc, empty, 0, use_rht, use_bwd_sr, need_dh, need_dwq,
                    )
                if need_dwq:
                    dwq = _nvfp4_wgrad_mm_v2(dq_c, sdq_c, sdq_g, h_col_t.t(), sh_col, sh_g_col, wq_dt)
                if need_dh:
                    dh_q_pad = _nvfp4_scaled_mm_v2(dq_r, sdq_r, sdq_g, wq_col_t.t(), swq_col, swq_g)
                    dh_q = _gen9_narrow_rows(dh_q_pad, M)
                    del dh_q_pad

            if (
                can_pack_kv
                and grad_k is not None
                and grad_v is not None
                and (need_dh or need_dwk or need_dwv)
                and wk_dt == wv_dt
            ):
                need_dw_kv = bool(need_dwk or need_dwv)
                dkv_r, sdkv_r, dkv_c, sdkv_c = _exec_gen9_mxfp8_quant_packed2_u32(
                    grad_k.contiguous(), grad_v.contiguous(), 1, False, need_dh, need_dw_kv
                )
                if need_dh:
                    dh_kv_pad = _mxfp8_scaled_mm_v2(dkv_r, sdkv_r, wkv_col_t.t(), swkv_col)
                    dh_kv_k = _gen9_narrow_rows(dh_kv_pad, M_kv)
                    del dh_kv_pad
                if need_dw_kv:
                    dw_kv = _mxfp8_wgrad_mm_v2(dkv_c, sdkv_c, hkv_col_t, shkv_col, wk_dt)
                    if need_dwk:
                        dwk = dw_kv[:N_kv]
                    if need_dwv:
                        dwv = dw_kv[N_kv:]
            else:
                if can_pack_kv and need_dh:
                    num_c_t = swkv_col.shape[0] // 128
                    nr_t = swkv_col.shape[1] // 8
                    sw_5d = swkv_col.view(torch.uint8).view(num_c_t, 2, nr_t, 128, 4)
                    wk_c_eff = wkv_col_t[:, :N_kv].contiguous()
                    swk_c_eff = sw_5d[:, 0].contiguous().view(num_c_t * 128, nr_t * 4).view(torch.float8_e8m0fnu)
                    wv_c_eff = wkv_col_t[:, N_kv:].contiguous()
                    swv_c_eff = sw_5d[:, 1].contiguous().view(num_c_t * 128, nr_t * 4).view(torch.float8_e8m0fnu)
                else:
                    wk_c_eff, swk_c_eff, wv_c_eff, swv_c_eff = wkv_col_t, swkv_col, wv_col_t, swv_col
                if grad_k is not None and (need_dh or need_dwk):
                    dk_r, sdk_r, dk_c, sdk_c = _exec_gen9_mxfp8_quant_u32(
                        grad_k.contiguous(), False, need_dh, need_dwk, round_fp32=False
                    )
                    if need_dh:
                        dh_k_pad = _mxfp8_scaled_mm_v2(dk_r, sdk_r, wk_c_eff.t(), swk_c_eff)
                        dh_kv_k = _gen9_narrow_rows(dh_k_pad, M_kv)
                        del dh_k_pad
                    if need_dwk:
                        dwk = _mxfp8_wgrad_mm_v2(dk_c, sdk_c, hkv_col_t, shkv_col, wk_dt)
                if grad_v is not None and (need_dh or need_dwv):
                    dv_r, sdv_r, dv_c, sdv_c = _exec_gen9_mxfp8_quant_u32(
                        grad_v.contiguous(), False, need_dh, need_dwv, round_fp32=False
                    )
                    if need_dh:
                        dh_v_pad = _mxfp8_scaled_mm_v2(dv_r, sdv_r, wv_c_eff.t(), swv_c_eff)
                        dh_kv_v = _gen9_narrow_rows(dh_v_pad, M_kv)
                        del dh_v_pad
                    if need_dwv:
                        dwv = _mxfp8_wgrad_mm_v2(dv_c, sdv_c, hkv_col_t, shkv_col, wv_dt)

            if need_dh:
                has_gx = bool(has_res and grad_x_sum is not None and grad_x_sum.numel() > 0)
                if dh_q is not None or dh_kv_k is not None or dh_kv_v is not None:
                    want_fp32 = bool(
                        x_eff.dtype != torch.float64
                        and (
                            (need_dx and x_dt == torch.float32)
                            or (need_dres and has_res and res_dt == torch.float32)
                            or (has_gx and grad_x_sum is not None and grad_x_sum.dtype == torch.float32)
                        )
                    )
                    dx_sum, dnw_raw = _gen9_exec_rmsnorm_bwd_asym_kv_dsum(
                        x_eff, norm_w, rstd,
                        dh_q if dh_q is not None else x_eff,
                        dh_kv_k if dh_kv_k is not None else x_eff,
                        dh_kv_v if dh_kv_v is not None else x_eff,
                        grad_x_sum.contiguous() if (has_gx and grad_x_sum is not None) else x_eff,
                        dh_q is not None, dh_kv_k is not None, dh_kv_v is not None, has_gx,
                        B, L, n_prefix, T, H, W, s, out_fp32=want_fp32,
                    )
                    if need_dx:
                        dx = dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum
                    if need_dres and has_res:
                        dres = dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum
                else:
                    dx_sum = grad_x_sum.contiguous() if has_gx and grad_x_sum is not None else torch.zeros_like(x_eff)
                    dnw_raw = torch.zeros_like(norm_w)
                    if need_dx:
                        dx = dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum
                    if need_dres and has_res:
                        dres = dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum
                if need_dnw:
                    dnw = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 20


class _Gen9Q1V2AsymQNVFP4KVMXFP8Fn:
    forward = staticmethod(_RawGen9Q1V2AsymQNVFP4KVMXFP8Fn.forward)
    backward = staticmethod(_RawGen9Q1V2AsymQNVFP4KVMXFP8Fn.backward)

    @staticmethod
    def apply(
        x_2d: torch.Tensor,
        res_2d: torch.Tensor | None,
        norm_w: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        amax_ring: torch.Tensor | None,
        B: int,
        L: int,
        n_prefix: int,
        T: int,
        H: int,
        W: int,
        stride: int,
        eps: float,
        use_rht: bool,
        use_bwd_sr: bool,
        use_delayed_amax: bool,
        use_packed_kv_fwd: bool,
        headrooms: tuple[float, ...],
        need_dx: bool,
        need_dres: bool,
        need_dnw: bool,
        need_dwq: bool,
        need_dwk: bool,
        need_dwv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if _gen9_is_standalone_fake(x_2d, res_2d, norm_w, wq, wk, wv, amax_ring):
            return _gen9_fake_asym_qkv(
                x_2d, res_2d, norm_w, wq, wk, wv, B, L, n_prefix, T, H, W, stride, eps,
                need_dx, need_dres, need_dnw, need_dwq, need_dwk, need_dwv,
            )
        with (torch.no_grad() if _gen9_has_oob_initialized_cuda_fake(x_2d, res_2d, norm_w, wq, wk, wv, amax_ring) else contextlib.nullcontext()):
            return _RawGen9Q1V2AsymQNVFP4KVMXFP8Fn.apply(
                x_2d, res_2d, norm_w, wq, wk, wv, amax_ring, B, L, n_prefix, T, H, W, stride, eps,
                use_rht, use_bwd_sr, use_delayed_amax, use_packed_kv_fwd, headrooms,
                need_dx, need_dres, need_dnw, need_dwq, need_dwk, need_dwv,
            )


_GEN9_UNSET: Any = object()


def _gen9_resolve_asym_x_res_args(
    x_3d: torch.Tensor | None,
    res_3d: Any,
    x: torch.Tensor | None,
    residual: Any,
    fn_name: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if x_3d is not None and x is not None:
        raise TypeError(f"{fn_name}() got multiple values for input ('x_3d' and 'x')")
    x_eff = x_3d if x_3d is not None else x
    if x_eff is None:
        raise TypeError(f"{fn_name}() missing required argument 'x_3d' (or 'x')")
    if res_3d is not _GEN9_UNSET and residual is not _GEN9_UNSET:
        raise TypeError(f"{fn_name}() got multiple values for residual ('res_3d' and 'residual')")
    if res_3d is not _GEN9_UNSET:
        r_eff: torch.Tensor | None = res_3d
    elif residual is not _GEN9_UNSET:
        r_eff = residual
    else:
        r_eff = None
    return x_eff, r_eff


def gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
    x_3d: torch.Tensor | None = None,
    res_3d: Any = _GEN9_UNSET,
    norm_weight: torch.Tensor = None,  # type: ignore[assignment]
    wq: torch.Tensor = None,  # type: ignore[assignment]
    wk: torch.Tensor = None,  # type: ignore[assignment]
    wv: torch.Tensor = None,  # type: ignore[assignment]
    *,
    x: torch.Tensor | None = None,
    residual: Any = _GEN9_UNSET,
    thw: tuple[int, int, int],
    n_prefix_tokens: int = 0,
    stride: int = 2,
    amax_ring: torch.Tensor | None = None,
    eps: float = 1e-6,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_delayed_amax: bool = True,
    use_packed_kv_fwd: bool = True,
    headrooms: tuple[float, ...] = _so_nv4q.DEFAULT_QKV_HEADROOMS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_3d, res_3d = _gen9_resolve_asym_x_res_args(
        x_3d, res_3d, x, residual, "gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8"
    )
    if norm_weight is None or wq is None or wk is None or wv is None:
        raise TypeError("gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8() missing required weight argument(s)")
    _gen9_note_live_ring_input(amax_ring)
    min_hr = int(getattr(_so_nv4q, "NVFP4_QKV_RING_NUM_SITES", len(_so_nv4q.DEFAULT_QKV_HEADROOMS)))
    if len(headrooms) < min_hr:
        raise ValueError(f"Expected at least {min_hr} QKV headrooms, got {len(headrooms)}")
    _gen9_note_live_ring_input(amax_ring)
    if x_3d.ndim != 3:
        raise ValueError(f"Expected 3D [B, L, D] x_3d, got {tuple(x_3d.shape)}")
    if res_3d is not None and (res_3d.shape != x_3d.shape or res_3d.device != x_3d.device):
        raise ValueError(f"res_3d {tuple(res_3d.shape)}@{res_3d.device} != x_3d {tuple(x_3d.shape)}@{x_3d.device}")
    B, L, D = x_3d.shape
    D_i = int(D)
    if D_i <= 0 or (D_i % 64 != 0):
        raise ValueError(f"Expected D > 0 and D % 64 == 0, got D={D_i}")
    if norm_weight.ndim != 1 or int(norm_weight.shape[0]) != D_i or norm_weight.device != x_3d.device:
        raise ValueError(f"norm_weight {tuple(norm_weight.shape)}@{norm_weight.device} != ({D_i},)@{x_3d.device}")
    if wq.ndim != 2 or int(wq.shape[1]) != D_i or int(wq.shape[0]) <= 0 or (int(wq.shape[0]) % 64 != 0) or wq.device != x_3d.device:
        raise ValueError(f"Invalid wq={tuple(wq.shape)}@{wq.device} for D={D_i}@{x_3d.device}")
    for wn, wt in (("wk", wk), ("wv", wv)):
        if wt.ndim != 2 or int(wt.shape[1]) != D_i or int(wt.shape[0]) <= 0 or (int(wt.shape[0]) % 32 != 0) or wt.device != x_3d.device:
            raise ValueError(f"Invalid {wn}={tuple(wt.shape)}@{wt.device} for D={D_i}@{x_3d.device}")
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    n_pre = int(n_prefix_tokens)
    if B < 0 or n_pre < 0 or T < 0 or H < 0 or W < 0 or (T == 0 and (H * W) > 0) or L != n_pre + T * H * W:
        raise ValueError(f"Invalid AsymKV geometry B={B}, L={L}, n_prefix={n_pre}, thw={(T, H, W)}")
    if use_delayed_amax and amax_ring is not None:
        _gen9_validate_amax_ring(amax_ring, ref_device=x_3d.device, min_sites=min_hr)
    s = max(1, int(stride))
    L_kv = _gen9_asym_l_kv(n_pre, T, H, W, s)
    sum_dt = _resolve_gen9_add_sum_dtype(x_3d, res_3d)
    grad_en = torch.is_grad_enabled() or _gen9_in_reentrant_ckpt_pass1()
    need_dx = grad_en and bool(x_3d.requires_grad)
    need_dres = grad_en and (res_3d is not None and bool(res_3d.requires_grad))
    need_dnw = grad_en and bool(norm_weight.requires_grad)
    need_dwq = grad_en and bool(wq.requires_grad)
    need_dwk = grad_en and bool(wk.requires_grad)
    need_dwv = grad_en and bool(wv.requires_grad)
    oob_fake = _gen9_has_oob_initialized_cuda_fake(x_3d, res_3d, norm_weight, wq, wk, wv, amax_ring)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        x_in = x_3d.to(dtype=sum_dt) if x_3d.dtype != sum_dt else x_3d
        if res_3d is not None:
            r_src = res_3d.clone() if res_3d is x_3d else res_3d
            r_in: torch.Tensor | None = r_src.to(dtype=sum_dt) if r_src.dtype != sum_dt else r_src
        else:
            r_in = None
        wk_eff = wk.clone() if wk is wq else wk
        wv_eff = wv.clone() if (wv is wq or wv is wk_eff) else wv
        x_2d = x_in.reshape(B * L, D_i).contiguous()
        res_2d = r_in.reshape(B * L, D_i).contiguous() if r_in is not None else None
        x_sum_2d, q_2d, k_2d, v_2d = _Gen9Q1V2AsymQNVFP4KVMXFP8Fn.apply(
            x_2d, res_2d, norm_weight, wq, wk_eff, wv_eff, amax_ring,
            B, L, n_pre, T, H, W, s, float(eps),
            bool(use_rht), bool(use_bwd_sr), bool(use_delayed_amax and amax_ring is not None), bool(use_packed_kv_fwd),
            tuple(float(h) for h in headrooms),
            need_dx, need_dres, need_dnw, need_dwq, need_dwk, need_dwv,
        )
        x_sum_3d = x_sum_2d.view(B, L, D_i) if res_3d is not None else x_3d
        q_3d = q_2d.view(B, L, wq.shape[0])
        k_3d = k_2d.view(B, L_kv, wk.shape[0])
        v_3d = v_2d.view(B, L_kv, wv.shape[0])
        if oob_fake:
            need_dh = bool(need_dx or need_dres or need_dnw)
            if res_3d is not None:
                x_sum_3d = _gen9_finalize_oob_fake_out(x_sum_3d, bool(need_dx or need_dres))
            q_3d = _gen9_finalize_oob_fake_out(q_3d, bool(need_dh or need_dwq))
            k_3d = _gen9_finalize_oob_fake_out(k_3d, bool(need_dh or need_dwk))
            v_3d = _gen9_finalize_oob_fake_out(v_3d, bool(need_dh or need_dwv))
        return x_sum_3d, q_3d, k_3d, v_3d


@_rebind_gen9_autograd_fn_name("_Gen9Q1V2AsymKVMXFP8Fn")
class _RawGen9Q1V2AsymKVMXFP8Fn:
    """`B2` `Q1-v2c` (`nvfp4_qkv_skip_kinds=('A',)` Hybrid & Block 7): Single-Read `(Add+)RMSNorm + AsymKV Pool`
    -> `Q(MXFP8 u32)` + Packed-2 `[wk; wv]` MXFP8 (`1` quant, `1` fwd / `2` bwd GEMMs, `_mxfp8_scaled_mm_v2`!)."""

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
        M = x_2d.shape[0]
        has_res = res_2d is not None
        s = max(1, int(stride))
        L_kv = _gen9_asym_l_kv(n_prefix, T, H, W, s)
        M_kv = B * L_kv
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_dw_kv = bool(need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_dwq or need_dw_kv)
        empty = _gen9_empty_sentinel(x_2d.device, x_2d.dtype) if _use_eager_fastpath(x_2d) else x_2d.new_empty((0,))
        can_pack_kv = bool(
            wk.shape == wv.shape and wk.dtype == wv.dtype and (wk.shape[0] % 128 == 0) and (wk.shape[1] % 32 == 0)
        )

        with _gen9_no_autocast():
            x_sum_raw, _, rstd, h_row, sh_row, h_col_t, sh_col = _gen9_exec_rmsnorm_mxfp8_quant(
                x_2d, res_2d if has_res and res_2d is not None else empty, norm_w,
                float(eps), has_res, False, bool(need_dwq),
            )
            x_eff = x_sum_raw if has_res else x_2d
            hkv_row, shkv_row, hkv_col_t, shkv_col = _gen9_exec_asym_kv_pool_mxfp8(
                x_eff, rstd, norm_w, B, L, n_prefix, T, H, W, s, need_dw_kv
            )

            wq_row, swq_row, wq_col_t, swq_col = _exec_gen9_mxfp8_quant_u32(wq, False, True, need_dh)
            q_pad = _mxfp8_scaled_mm_v2(h_row, sh_row, wq_row.t(), swq_row)
            del h_row, sh_row, wq_row, swq_row
            q = _gen9_narrow_rows(q_pad, M)
            del q_pad

            if can_pack_kv:
                wkv_row, swkv_row, wkv_col_t, swkv_col = _exec_gen9_mxfp8_quant_packed2_u32(
                    wk, wv, 0, False, True, need_dh
                )
                if use_packed_kv_fwd:
                    kv_pad = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wkv_row.t(), swkv_row)
                    del hkv_row, shkv_row, wkv_row, swkv_row
                    kv_m = _gen9_narrow_rows(kv_pad, M_kv)
                    k, v = _exec_gen9_split2_bf16(kv_m)
                    del kv_pad, kv_m
                else:
                    N_kv = wk.shape[0]
                    sr_half = swkv_row.shape[0] // 2
                    k_pad = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wkv_row[:N_kv].t(), swkv_row[:sr_half])
                    v_pad = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wkv_row[N_kv:].t(), swkv_row[sr_half:])
                    del hkv_row, shkv_row, wkv_row, swkv_row
                    k = _gen9_narrow_rows(k_pad, M_kv)
                    v = _gen9_narrow_rows(v_pad, M_kv)
                    del k_pad, v_pad
                wv_col_t = swv_col = empty
            else:
                wk_row, swk_row, wkv_col_t, swkv_col = _exec_gen9_mxfp8_quant_u32(wk, False, True, need_dh)
                wv_row, swv_row, wv_col_t, swv_col = _exec_gen9_mxfp8_quant_u32(wv, False, True, need_dh)
                k_pad = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wk_row.t(), swk_row)
                v_pad = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wv_row.t(), swv_row)
                del hkv_row, shkv_row, wk_row, swk_row, wv_row, swv_row
                k = _gen9_narrow_rows(k_pad, M_kv)
                v = _gen9_narrow_rows(v_pad, M_kv)
                del k_pad, v_pad

        if not has_res:
            ctx.mark_non_differentiable(x_sum_raw)

        if need_bwd and any(ctx.needs_input_grad[:6]):
            ctx.save_for_backward(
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
                M, M_kv, B, L, n_prefix, T, H, W, s, has_res, can_pack_kv, wk.shape[0],
                x_2d.dtype, res_2d.dtype if has_res and res_2d is not None else x_2d.dtype,
                norm_w.dtype, wq.dtype, wk.dtype, wv.dtype,
            )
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
            x_dt, res_dt, nw_dt, wq_dt, wk_dt, wv_dt,
        ) = ctx.meta
        dx = dres = dnw = dwq = dwk = dwv = None
        dh_q = dh_kv_k = dh_kv_v = None

        with _gen9_no_autocast():
            if grad_q is not None and (need_dh or need_dwq):
                dq_r, sdq_r, dq_c, sdq_c = _exec_gen9_mxfp8_quant_u32(
                    grad_q.contiguous(), False, need_dh, need_dwq, round_fp32=False
                )
                if need_dwq:
                    dwq = _mxfp8_wgrad_mm_v2(dq_c, sdq_c, h_col_t, sh_col, wq_dt)
                if need_dh:
                    dh_q_pad = _mxfp8_scaled_mm_v2(dq_r, sdq_r, wq_col_t.t(), swq_col)
                    dh_q = _gen9_narrow_rows(dh_q_pad, M)
                    del dh_q_pad

            if (
                can_pack_kv
                and grad_k is not None
                and grad_v is not None
                and (need_dh or need_dwk or need_dwv)
                and wk_dt == wv_dt
            ):
                need_dw_kv = bool(need_dwk or need_dwv)
                dkv_r, sdkv_r, dkv_c, sdkv_c = _exec_gen9_mxfp8_quant_packed2_u32(
                    grad_k.contiguous(), grad_v.contiguous(), 1, False, need_dh, need_dw_kv
                )
                if need_dh:
                    dh_kv_pad = _mxfp8_scaled_mm_v2(dkv_r, sdkv_r, wkv_col_t.t(), swkv_col)
                    dh_kv_k = _gen9_narrow_rows(dh_kv_pad, M_kv)
                    del dh_kv_pad
                if need_dw_kv:
                    dw_kv = _mxfp8_wgrad_mm_v2(dkv_c, sdkv_c, hkv_col_t, shkv_col, wk_dt)
                    if need_dwk:
                        dwk = dw_kv[:N_kv]
                    if need_dwv:
                        dwv = dw_kv[N_kv:]
            else:
                if can_pack_kv and need_dh:
                    num_c_t = swkv_col.shape[0] // 128
                    nr_t = swkv_col.shape[1] // 8
                    sw_5d = swkv_col.view(torch.uint8).view(num_c_t, 2, nr_t, 128, 4)
                    wk_c_eff = wkv_col_t[:, :N_kv].contiguous()
                    swk_c_eff = sw_5d[:, 0].contiguous().view(num_c_t * 128, nr_t * 4).view(torch.float8_e8m0fnu)
                    wv_c_eff = wkv_col_t[:, N_kv:].contiguous()
                    swv_c_eff = sw_5d[:, 1].contiguous().view(num_c_t * 128, nr_t * 4).view(torch.float8_e8m0fnu)
                else:
                    wk_c_eff, swk_c_eff, wv_c_eff, swv_c_eff = wkv_col_t, swkv_col, wv_col_t, swv_col
                if grad_k is not None and (need_dh or need_dwk):
                    dk_r, sdk_r, dk_c, sdk_c = _exec_gen9_mxfp8_quant_u32(
                        grad_k.contiguous(), False, need_dh, need_dwk, round_fp32=False
                    )
                    if need_dh:
                        dh_k_pad = _mxfp8_scaled_mm_v2(dk_r, sdk_r, wk_c_eff.t(), swk_c_eff)
                        dh_kv_k = _gen9_narrow_rows(dh_k_pad, M_kv)
                        del dh_k_pad
                    if need_dwk:
                        dwk = _mxfp8_wgrad_mm_v2(dk_c, sdk_c, hkv_col_t, shkv_col, wk_dt)
                if grad_v is not None and (need_dh or need_dwv):
                    dv_r, sdv_r, dv_c, sdv_c = _exec_gen9_mxfp8_quant_u32(
                        grad_v.contiguous(), False, need_dh, need_dwv, round_fp32=False
                    )
                    if need_dh:
                        dh_v_pad = _mxfp8_scaled_mm_v2(dv_r, sdv_r, wv_c_eff.t(), swv_c_eff)
                        dh_kv_v = _gen9_narrow_rows(dh_v_pad, M_kv)
                        del dh_v_pad
                    if need_dwv:
                        dwv = _mxfp8_wgrad_mm_v2(dv_c, sdv_c, hkv_col_t, shkv_col, wv_dt)

            if need_dh:
                has_gx = bool(has_res and grad_x_sum is not None and grad_x_sum.numel() > 0)
                if dh_q is not None or dh_kv_k is not None or dh_kv_v is not None:
                    want_fp32 = bool(
                        x_eff.dtype != torch.float64
                        and (
                            (need_dx and x_dt == torch.float32)
                            or (need_dres and has_res and res_dt == torch.float32)
                            or (has_gx and grad_x_sum is not None and grad_x_sum.dtype == torch.float32)
                        )
                    )
                    dx_sum, dnw_raw = _gen9_exec_rmsnorm_bwd_asym_kv_dsum(
                        x_eff, norm_w, rstd,
                        dh_q if dh_q is not None else x_eff,
                        dh_kv_k if dh_kv_k is not None else x_eff,
                        dh_kv_v if dh_kv_v is not None else x_eff,
                        grad_x_sum.contiguous() if (has_gx and grad_x_sum is not None) else x_eff,
                        dh_q is not None, dh_kv_k is not None, dh_kv_v is not None, has_gx,
                        B, L, n_prefix, T, H, W, s, out_fp32=want_fp32,
                    )
                    if need_dx:
                        dx = dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum
                    if need_dres and has_res:
                        dres = dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum
                else:
                    dx_sum = grad_x_sum.contiguous() if has_gx and grad_x_sum is not None else torch.zeros_like(x_eff)
                    dnw_raw = torch.zeros_like(norm_w)
                    if need_dx:
                        dx = dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum
                    if need_dres and has_res:
                        dres = dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum
                if need_dnw:
                    dnw = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 15


class _Gen9Q1V2AsymKVMXFP8Fn:
    forward = staticmethod(_RawGen9Q1V2AsymKVMXFP8Fn.forward)
    backward = staticmethod(_RawGen9Q1V2AsymKVMXFP8Fn.backward)

    @staticmethod
    def apply(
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
        if _gen9_is_standalone_fake(x_2d, res_2d, norm_w, wq, wk, wv):
            return _gen9_fake_asym_qkv(
                x_2d, res_2d, norm_w, wq, wk, wv, B, L, n_prefix, T, H, W, stride, eps,
                need_dx, need_dres, need_dnw, need_dwq, need_dwk, need_dwv,
            )
        with (torch.no_grad() if _gen9_has_oob_initialized_cuda_fake(x_2d, res_2d, norm_w, wq, wk, wv) else contextlib.nullcontext()):
            return _RawGen9Q1V2AsymKVMXFP8Fn.apply(
                x_2d, res_2d, norm_w, wq, wk, wv, B, L, n_prefix, T, H, W, stride, eps, use_packed_kv_fwd,
                need_dx, need_dres, need_dnw, need_dwq, need_dwk, need_dwv,
            )


def gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(
    x_3d: torch.Tensor | None = None,
    res_3d: Any = _GEN9_UNSET,
    norm_weight: torch.Tensor = None,  # type: ignore[assignment]
    wq: torch.Tensor = None,  # type: ignore[assignment]
    wk: torch.Tensor = None,  # type: ignore[assignment]
    wv: torch.Tensor = None,  # type: ignore[assignment]
    *,
    x: torch.Tensor | None = None,
    residual: Any = _GEN9_UNSET,
    thw: tuple[int, int, int],
    n_prefix_tokens: int = 0,
    stride: int = 2,
    eps: float = 1e-6,
    use_packed_kv_fwd: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_3d, res_3d = _gen9_resolve_asym_x_res_args(
        x_3d, res_3d, x, residual, "gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8"
    )
    if norm_weight is None or wq is None or wk is None or wv is None:
        raise TypeError("gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8() missing required weight argument(s)")
    if x_3d.ndim != 3:
        raise ValueError(f"Expected 3D [B, L, D] x_3d, got {tuple(x_3d.shape)}")
    if res_3d is not None and (res_3d.shape != x_3d.shape or res_3d.device != x_3d.device):
        raise ValueError(f"res_3d {tuple(res_3d.shape)}@{res_3d.device} != x_3d {tuple(x_3d.shape)}@{x_3d.device}")
    B, L, D = x_3d.shape
    D_i = int(D)
    if D_i <= 0 or (D_i % 32 != 0):
        raise ValueError(f"Expected D > 0 and D % 32 == 0, got D={D_i}")
    if norm_weight.ndim != 1 or int(norm_weight.shape[0]) != D_i or norm_weight.device != x_3d.device:
        raise ValueError(f"norm_weight {tuple(norm_weight.shape)}@{norm_weight.device} != ({D_i},)@{x_3d.device}")
    for wn, wt in (("wq", wq), ("wk", wk), ("wv", wv)):
        if wt.ndim != 2 or int(wt.shape[1]) != D_i or int(wt.shape[0]) <= 0 or (int(wt.shape[0]) % 32 != 0) or wt.device != x_3d.device:
            raise ValueError(f"Invalid {wn}={tuple(wt.shape)}@{wt.device} for D={D_i}@{x_3d.device}")
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    n_pre = int(n_prefix_tokens)
    if B < 0 or n_pre < 0 or T < 0 or H < 0 or W < 0 or (T == 0 and (H * W) > 0) or L != n_pre + T * H * W:
        raise ValueError(f"Invalid AsymKV geometry B={B}, L={L}, n_prefix={n_pre}, thw={(T, H, W)}")
    s = max(1, int(stride))
    L_kv = _gen9_asym_l_kv(n_pre, T, H, W, s)
    sum_dt = _resolve_gen9_add_sum_dtype(x_3d, res_3d)
    grad_en = torch.is_grad_enabled() or _gen9_in_reentrant_ckpt_pass1()
    need_dx = grad_en and bool(x_3d.requires_grad)
    need_dres = grad_en and (res_3d is not None and bool(res_3d.requires_grad))
    need_dnw = grad_en and bool(norm_weight.requires_grad)
    need_dwq = grad_en and bool(wq.requires_grad)
    need_dwk = grad_en and bool(wk.requires_grad)
    need_dwv = grad_en and bool(wv.requires_grad)
    oob_fake = _gen9_has_oob_initialized_cuda_fake(x_3d, res_3d, norm_weight, wq, wk, wv)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        x_in = x_3d.to(dtype=sum_dt) if x_3d.dtype != sum_dt else x_3d
        if res_3d is not None:
            r_src = res_3d.clone() if res_3d is x_3d else res_3d
            r_in: torch.Tensor | None = r_src.to(dtype=sum_dt) if r_src.dtype != sum_dt else r_src
        else:
            r_in = None
        wk_eff = wk.clone() if wk is wq else wk
        wv_eff = wv.clone() if (wv is wq or wv is wk_eff) else wv
        x_2d = x_in.reshape(B * L, D_i).contiguous()
        res_2d = r_in.reshape(B * L, D_i).contiguous() if r_in is not None else None
        x_sum_2d, q_2d, k_2d, v_2d = _Gen9Q1V2AsymKVMXFP8Fn.apply(
            x_2d, res_2d, norm_weight, wq, wk_eff, wv_eff,
            B, L, n_pre, T, H, W, s, float(eps), bool(use_packed_kv_fwd),
            need_dx, need_dres, need_dnw, need_dwq, need_dwk, need_dwv,
        )
        x_sum_3d = x_sum_2d.view(B, L, D_i) if res_3d is not None else x_3d
        q_3d = q_2d.view(B, L, wq.shape[0])
        k_3d = k_2d.view(B, L_kv, wk.shape[0])
        v_3d = v_2d.view(B, L_kv, wv.shape[0])
        if oob_fake:
            need_dh = bool(need_dx or need_dres or need_dnw)
            if res_3d is not None:
                x_sum_3d = _gen9_finalize_oob_fake_out(x_sum_3d, bool(need_dx or need_dres))
            q_3d = _gen9_finalize_oob_fake_out(q_3d, bool(need_dh or need_dwq))
            k_3d = _gen9_finalize_oob_fake_out(k_3d, bool(need_dh or need_dwk))
            v_3d = _gen9_finalize_oob_fake_out(v_3d, bool(need_dh or need_dwv))
        return x_sum_3d, q_3d, k_3d, v_3d


# =============================================================================
# 6. Drop-In Patcher & Unpatcher for Live `1716a62` `VOSHybridBlock` & `FP8Linear`
# =============================================================================


class _Gen9OrigMethodRef:
    """Picklable + deepcopy-safe + cycle-free reference to an unpatched class method `type(obj).name(obj, ...)` (#1617-6).

    Saving a Python bound method `(cls.name, obj)` directly would pickle as `(getattr, (obj, name))`, which on
    unpickling resolves to the installed patch in `obj.__dict__[name]` (infinite recursion!). Resolving via `type(obj)`
    with a `weakref.ref` avoids both pickle recursion and `gc.disable()` reference cycles.
    """

    __slots__ = ("_ref", "name")

    def __init__(self, obj: Any, name: str) -> None:
        self._ref = weakref.ref(obj) if obj is not None else None
        self.name = str(name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        obj = self._ref() if self._ref is not None else None
        if obj is None:
            raise RuntimeError(f"Patched module for {self.name} was garbage-collected")
        return getattr(type(obj), self.name)(obj, *args, **kwargs)

    def __deepcopy__(self, memo: dict[int, Any]) -> "_Gen9OrigMethodRef":
        obj = self._ref() if self._ref is not None else None
        new_obj = memo.get(id(obj), obj) if obj is not None else None
        res = _Gen9OrigMethodRef(new_obj, self.name)
        memo[id(self)] = res
        return res

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        obj = self._ref() if self._ref is not None else None
        return (_Gen9OrigMethodRef, (obj, self.name))


class _Gen9BoundMethod:
    """Picklable + deepcopy-safe + foreign-wrapper-safe bound patch `func(obj, *a, orig_fn=..., **kw)` (#1617-6, #1673-1).

    - Replaces unpicklable bound-method assignment so `pickle.dumps(patched_module)` and `copy.deepcopy(patched_module)` work.
    - Passes `orig_fn=self.orig_callable` by KEYWORD so direct callers (e.g. `test_fa3d_fused_fp8_sdpa.py:1229`) can invoke
      `_gen9_run_norm1_qkv_pending(blk, x_base, pending_res, ...)` with exact upstream positional signature (#1673-1).
    - Uses `weakref.ref(obj)` so `obj.__dict__[attr] -> _Gen9BoundMethod` creates zero reference cycles (`gc.disable()`).
    - Carries `active: bool`: if a foreign wrapper is installed on top of `obj.<attr>` after Gen9 patching and
      `unpatch_trunk_gen9_q1_v2` runs, Gen9 leaves the foreign wrapper intact on `obj.<attr>` and sets `active = False`
      so calls delegated through the foreign wrapper pass straight through to `orig_callable`.
    """

    __slots__ = ("func", "_ref", "orig_callable", "active")

    def __init__(self, func: Any, obj: Any, orig_callable: Any, active: bool = True) -> None:
        self.func = func
        self._ref = weakref.ref(obj) if obj is not None else None
        self.orig_callable = orig_callable
        self.active = bool(active)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        obj = self._ref() if self._ref is not None else None
        if not self.active or obj is None:
            return self.orig_callable(*args, **kwargs)
        if "orig_fn" not in kwargs:
            return self.func(obj, *args, orig_fn=self.orig_callable, **kwargs)
        return self.func(obj, *args, **kwargs)

    def __deepcopy__(self, memo: dict[int, Any]) -> "_Gen9BoundMethod":
        obj = self._ref() if self._ref is not None else None
        new_obj = memo.get(id(obj), obj) if obj is not None else None
        new_orig = copy.deepcopy(self.orig_callable, memo)
        res = _Gen9BoundMethod(self.func, new_obj, new_orig, self.active)
        memo[id(self)] = res
        return res

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        obj = self._ref() if self._ref is not None else None
        return (_Gen9BoundMethod, (self.func, obj, self.orig_callable, self.active))

    @property
    def __func__(self) -> Any:
        return self.func

    @property
    def __self__(self) -> Any:
        return self._ref() if self._ref is not None else None


_GEN9_REPLICA_BOUNDS_BY_ID: dict[int, list[weakref.ReferenceType[nn.Module]]] = {}
_GEN9_REPLICA_SRC_BY_ID: dict[int, weakref.ReferenceType[nn.Module]] = {}
_GEN9_MODULE_OWNERS: dict[int, list[weakref.ReferenceType[nn.Module]]] = {}
_GEN9_BLOCK_OWNER_CFG_STACK: dict[int, list[tuple[weakref.ReferenceType[nn.Module], dict[str, Any]]]] = {}
_GEN9_MLP_OWNER_MIN_M_STACK: dict[
    int, list[tuple[weakref.ReferenceType[nn.Module], weakref.ReferenceType[nn.Module], int | None]]
] = {}
_GEN9_NEXT_CFG_PRIO: int = 1
_GEN9_MLP_ENTRY_PRIO: dict[tuple[int, int, int], int] = {}


def _gen9_alloc_cfg_prio(min_exclusive: int = 0) -> int:
    global _GEN9_NEXT_CFG_PRIO
    p = max(_GEN9_NEXT_CFG_PRIO, int(min_exclusive) + 1)
    _GEN9_NEXT_CFG_PRIO = p + 1
    return p


def _gen9_note_restored_prio(prio_val: int) -> None:
    global _GEN9_NEXT_CFG_PRIO
    pv = int(prio_val)
    if pv >= _GEN9_NEXT_CFG_PRIO:
        _GEN9_NEXT_CFG_PRIO = pv + 1


def _gen9_rebind_callable_for_replica(fn: Any, old_obj: Any, new_obj: Any, memo: dict[int, Any]) -> Any:
    fid = id(fn)
    if fid in memo:
        return memo[fid]
    if isinstance(fn, _Gen9OrigMethodRef):
        cur = fn._ref() if fn._ref is not None else None
        rebound: Any = _Gen9OrigMethodRef(new_obj if cur is old_obj else cur, fn.name)
        memo[fid] = rebound
        return rebound
    if isinstance(fn, _Gen9BoundMethod):
        cur = fn._ref() if fn._ref is not None else None
        new_orig = _gen9_rebind_callable_for_replica(fn.orig_callable, old_obj, new_obj, memo)
        rebound = _Gen9BoundMethod(fn.func, new_obj if cur is old_obj else cur, new_orig, fn.active)
        memo[fid] = rebound
        return rebound
    if isinstance(fn, _Gen9ReplicateBound):
        cur = fn._ref() if fn._ref is not None else None
        cur_r = fn._root_ref() if fn._root_ref is not None else None
        new_orig = _gen9_rebind_callable_for_replica(fn.orig_callable, old_obj, new_obj, memo)
        rebound = _Gen9ReplicateBound(
            new_obj if cur is old_obj else cur,
            new_orig,
            fn.active,
            new_obj if cur_r is old_obj else cur_r,
        )
        memo[fid] = rebound
        return rebound
    if isinstance(fn, _Gen9ReduceExBound):
        cur = fn._ref() if fn._ref is not None else None
        new_orig = (
            _gen9_rebind_callable_for_replica(fn.orig_rex, old_obj, new_obj, memo)
            if fn.orig_rex is not None
            else None
        )
        rebound = _Gen9ReduceExBound(new_obj if cur is old_obj else cur, new_orig, fn.active)
        memo[fid] = rebound
        return rebound
    if isinstance(fn, types.MethodType) and fn.__self__ is old_obj:
        rebound = types.MethodType(fn.__func__, new_obj)
        memo[fid] = rebound
        return rebound
    if isinstance(fn, functools.partial):
        new_f = _gen9_rebind_callable_for_replica(fn.func, old_obj, new_obj, memo)
        new_args = tuple(_gen9_rebind_callable_for_replica(a, old_obj, new_obj, memo) for a in fn.args)
        orig_kw = fn.keywords
        if orig_kw:
            new_kw = {k: _gen9_rebind_callable_for_replica(v, old_obj, new_obj, memo) for k, v in orig_kw.items()}
            kw_changed = any(new_kw[k] is not orig_kw[k] for k in orig_kw)
        else:
            new_kw = None
            kw_changed = False
        if (new_f is not fn.func) or any(na is not oa for na, oa in zip(new_args, fn.args)) or kw_changed:
            rebound = functools.partial(new_f, *new_args, **(new_kw or {}))
            memo[fid] = rebound
            return rebound
    if isinstance(fn, tuple):
        reb_t = tuple(_gen9_rebind_callable_for_replica(x, old_obj, new_obj, memo) for x in fn)
        if any(nx is not ox for nx, ox in zip(reb_t, fn)):
            memo[fid] = reb_t
            return reb_t
    return fn


def _gen9_clone_isolated_ring(old_r: torch.Tensor) -> torch.Tensor:
    dev_ctx = _gen9_safe_cuda_device_ctx(old_r.device, old_r)
    with torch.inference_mode(False), dev_ctx:
        new_r = old_r.detach().clone()
    for s_i in range(min(int(old_r.shape[0]), 32)):
        if _gen9_safe_is_ring_site_seeded(old_r, s_i):
            _gen9_mark_ring_site_seeded(new_r, s_i)
    return new_r


class _Gen9ReplicaBufferDict(collections.OrderedDict):
    """`OrderedDict` wrapper on DP replica `_buffers` that detach-clones mutable NVFP4 amax rings even when
    `torch.nn.parallel.replicate()` overwrites `setattr(replica, key, broadcast_buf)` AFTER `_replicate_for_data_parallel` (#1825-4c)."""

    _RING_KEYS: frozenset[str] = frozenset({"_nvfp4_amax_ring", "_nvfp4_qkv_amax_ring"})

    def __setitem__(self, key: Any, value: Any) -> None:
        if key in self._RING_KEYS and isinstance(value, torch.Tensor):
            value = _gen9_clone_isolated_ring(value)
        super().__setitem__(key, value)

    def __copy__(self) -> "_Gen9ReplicaBufferDict":
        res = _Gen9ReplicaBufferDict()
        for k, v in self.items():
            res[k] = v
        return res

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (collections.OrderedDict, (list(self.items()),))


def _gen9_record_replica_child(track_m: nn.Module | None, replica: nn.Module) -> None:
    if track_m is None or track_m is replica:
        return
    tid = id(track_m)
    lst = _GEN9_REPLICA_BOUNDS_BY_ID.get(tid)
    if lst is None:
        lst = []
        _GEN9_REPLICA_BOUNDS_BY_ID[tid] = lst
        weakref.finalize(track_m, _GEN9_REPLICA_BOUNDS_BY_ID.pop, tid, None)
    lst[:] = [r for r in lst if (m := r()) is not None and m is not replica]
    lst.append(weakref.ref(replica))


def _gen9_rebind_replica_methods(
    src_obj: nn.Module, replica: nn.Module, *, wrap_replica_buffers: bool = True
) -> None:
    """Rebind all `_Gen9BoundMethod` / `_Gen9OrigMethodRef` / `functools.partial` entries AND isolate mutable NVFP4
    amax rings across `DataParallel._replicate_for_data_parallel`, shallow `copy.copy`, + post-hook `replicate()` (`#1733-6`, `#1748`, `#1825-4c`, `#1858-3`, `#1915-5`)."""
    rid = id(replica)
    if rid not in _GEN9_REPLICA_SRC_BY_ID:
        weakref.finalize(replica, _GEN9_REPLICA_SRC_BY_ID.pop, rid, None)
    _GEN9_REPLICA_SRC_BY_ID[rid] = weakref.ref(src_obj)
    memo: dict[int, Any] = {}
    rd = getattr(replica, "__dict__", {})
    rd.pop("_gen9_root_ticket", None)
    rd.pop("_gen9_child_ticket", None)
    rd.pop("_gen9_wrap_replicate", None)
    rd.pop("_gen9_wrap_reduce_ex", None)
    for k, v in list(rd.items()):
        if k in ("_replicate_for_data_parallel", "__reduce_ex__"):
            continue
        nv = _gen9_rebind_callable_for_replica(v, src_obj, replica, memo)
        if nv is not v:
            rd[k] = nv
    rbufs = rd.get("_buffers")
    if isinstance(rbufs, dict):
        if wrap_replica_buffers:
            wrapped_bufs: collections.OrderedDict[Any, Any] = _Gen9ReplicaBufferDict()
            for bk, bv in rbufs.items():
                wrapped_bufs[bk] = bv
            rd["_buffers"] = wrapped_bufs
        else:
            plain_bufs: collections.OrderedDict[Any, Any] = collections.OrderedDict()
            for bk, bv in rbufs.items():
                if bk in _Gen9ReplicaBufferDict._RING_KEYS and isinstance(bv, torch.Tensor):
                    plain_bufs[bk] = _gen9_clone_isolated_ring(bv)
                else:
                    plain_bufs[bk] = bv
            rd["_buffers"] = plain_bufs
    for rname in ("_nvfp4_amax_ring", "_nvfp4_qkv_amax_ring"):
        if isinstance(rd.get(rname), torch.Tensor):
            rd[rname] = _gen9_clone_isolated_ring(rd[rname])


def _gen9_shallow_copy_mlp_chain(src_mlp: nn.Module) -> nn.Module:
    """Shallow-copy `src_mlp`, recursively cloning any `torch.compile` `OptimizedModule._orig_mod` wrapper chain
    AND rebinding `cp_mlp.forward` via `dynamo_ctx` so `copy.copy(blk)` never runs on `in_orig` (`#1880-3`, `#1915-1`)."""
    cp_mlp = copy.copy(src_mlp)
    orig_inner = getattr(src_mlp, "_orig_mod", None)
    if isinstance(orig_inner, nn.Module) and orig_inner is not src_mlp:
        cp_d = getattr(cp_mlp, "__dict__", {})
        for cname_m in ("_parameters", "_buffers", "_modules"):
            cv_m = cp_d.get(cname_m)
            if isinstance(cv_m, dict):
                cp_d[cname_m] = collections.OrderedDict(cv_m)
        if isinstance(cp_d.get("_non_persistent_buffers_set"), set):
            cp_d["_non_persistent_buffers_set"] = set(cp_d["_non_persistent_buffers_set"])
        cp_inner = _gen9_shallow_copy_mlp_chain(orig_inner)
        if "_orig_mod" in cp_d:
            cp_d["_orig_mod"] = cp_inner
        cp_mods = cp_d.get("_modules")
        if isinstance(cp_mods, dict) and "_orig_mod" in cp_mods:
            cp_mods["_orig_mod"] = cp_inner
        init_fn = getattr(cp_mlp, "_initialize", None)
        if callable(init_fn):
            init_fn()
        else:
            dyn_ctx = getattr(cp_mlp, "dynamo_ctx", None)
            if callable(dyn_ctx):
                cp_mlp.forward = dyn_ctx(cp_inner.forward)  # type: ignore[method-assign]
    return cp_mlp


_GEN9_CUSTOM_COPY_META_BY_CLS: weakref.WeakKeyDictionary[
    type, tuple[bool, Any, Any, dict[int, weakref.ReferenceType[Any]]]
] = weakref.WeakKeyDictionary()


def _gen9_maybe_prune_custom_cls_copy(cls: type, dead_oid: int | None = None) -> None:
    entry = _GEN9_CUSTOM_COPY_META_BY_CLS.get(cls)
    if entry is None:
        return
    had_own, orig_fn, wrapper_fn, active_objs = entry
    if dead_oid is not None:
        r_cur = active_objs.get(dead_oid)
        if r_cur is not None and r_cur() is None:
            active_objs.pop(dead_oid, None)
    for k_id in [k for k, r in active_objs.items() if r() is None]:
        active_objs.pop(k_id, None)
    if not active_objs:
        _GEN9_CUSTOM_COPY_META_BY_CLS.pop(cls, None)
        if cls.__dict__.get("__copy__") is wrapper_fn:
            if had_own:
                type.__setattr__(cls, "__copy__", orig_fn)
            else:
                type.__delattr__(cls, "__copy__")


def _gen9_unregister_custom_cls_copy(obj: nn.Module) -> None:
    cls = type(obj)
    entry = _GEN9_CUSTOM_COPY_META_BY_CLS.get(cls)
    if entry is None:
        return
    r_cur = entry[3].get(id(obj))
    if r_cur is None or r_cur() is obj:
        entry[3].pop(id(obj), None)
    _gen9_maybe_prune_custom_cls_copy(cls)


def _gen9_register_custom_cls_copy(obj: nn.Module) -> bool:
    cls = type(obj)
    if getattr(cls, "__copy__", None) is None:
        return False
    entry = _GEN9_CUSTOM_COPY_META_BY_CLS.get(cls)
    if entry is None:
        had_own = "__copy__" in cls.__dict__
        orig_fn = cls.__dict__["__copy__"] if had_own else getattr(cls, "__copy__")
        active_objs: dict[int, weakref.ReferenceType[Any]] = {}

        def _cls_copy_wrap(self_inst: Any) -> Any:
            y = orig_fn.__get__(None, type(self_inst))(self_inst) if hasattr(orig_fn, "__get__") else orig_fn(self_inst)
            r_inst = active_objs.get(id(self_inst))
            if (
                r_inst is not None
                and r_inst() is self_inst
                and isinstance(self_inst, nn.Module)
                and isinstance(y, nn.Module)
                and y is not self_inst
            ):
                return _gen9_postprocess_shallow_copy_obj(self_inst, y)
            return y

        entry = (had_own, orig_fn, _cls_copy_wrap, active_objs)
        _GEN9_CUSTOM_COPY_META_BY_CLS[cls] = entry
        type.__setattr__(cls, "__copy__", _cls_copy_wrap)
    oid = id(obj)
    r_prev = entry[3].get(oid)
    if r_prev is None or r_prev() is not obj:
        entry[3][oid] = weakref.ref(obj)
        weakref.finalize(obj, _gen9_maybe_prune_custom_cls_copy, cls, oid)
        return True
    return False


def _gen9_infer_patched_role(mod: nn.Module) -> str | None:
    if getattr(mod, "_gen9_q1_v2_patched", False) and isinstance(mod, VOSHybridBlock):
        return "block"
    if getattr(mod, "_gen9_fa3d_wo_patched", False):
        return "fa3d"
    if getattr(mod, "_gen9_fp8_linear_patched", False):
        return "linear"
    return None


def _gen9_postprocess_shallow_copy_obj(src_obj: nn.Module, y: nn.Module) -> nn.Module:
    yd = getattr(y, "__dict__", {})
    for cname in ("_parameters", "_buffers", "_modules"):
        c_val = yd.get(cname)
        if isinstance(c_val, dict):
            yd[cname] = collections.OrderedDict(c_val)
    if isinstance(yd.get("_non_persistent_buffers_set"), set):
        yd["_non_persistent_buffers_set"] = set(yd["_non_persistent_buffers_set"])
    if isinstance(y, VOSHybridBlock):
        src_mlp = getattr(src_obj, "mlp", None)
        if isinstance(src_mlp, nn.Module) and getattr(y, "mlp", None) is src_mlp:
            ymods = yd.get("_modules")
            cp_mlp = _gen9_shallow_copy_mlp_chain(src_mlp)
            if isinstance(ymods, dict) and "mlp" in ymods:
                ymods["mlp"] = cp_mlp
            else:
                y.mlp = cp_mlp  # type: ignore[assignment]
    _gen9_rebind_replica_methods(src_obj, y, wrap_replica_buffers=False)
    src_d = getattr(src_obj, "__dict__", {})
    cur_rep = src_d.get("_replicate_for_data_parallel")
    src_rep_hs = src_d.get("_gen9_wrap_replicate", ())
    src_rep_tup = src_rep_hs if isinstance(src_rep_hs, tuple) else ((src_rep_hs,) if isinstance(src_rep_hs, _Gen9ReplicateBound) else ())
    if isinstance(cur_rep, _Gen9ReplicateBound):
        rep_orig = _gen9_rebind_callable_for_replica(cur_rep.orig_callable, src_obj, y, {})
        root_obj = src_obj if _gen9_has_live_module_owners(src_obj) else (cur_rep._root_ref() if cur_rep._root_ref is not None else src_obj)
        rep_new = _Gen9ReplicateBound(y, rep_orig, cur_rep.active, root_obj)
        setattr(y, "_replicate_for_data_parallel", rep_new)
        setattr(y, "_gen9_wrap_replicate", (rep_new,))
        _gen9_record_replica_child(root_obj, y)
    elif any(h.active for h in src_rep_tup):
        h0_rep = src_rep_tup[0]
        rep_orig = _gen9_rebind_callable_for_replica(h0_rep.orig_callable, src_obj, y, {})
        root_obj = src_obj if _gen9_has_live_module_owners(src_obj) else (h0_rep._root_ref() if h0_rep._root_ref is not None else src_obj)
        rep_new = _Gen9ReplicateBound(y, rep_orig, True, root_obj)
        setattr(y, "_replicate_for_data_parallel", rep_new)
        setattr(y, "_gen9_wrap_replicate", (rep_new,))
        _gen9_record_replica_child(root_obj, y)
    cur_rex = src_d.get("__reduce_ex__")
    src_rex_hs = src_d.get("_gen9_wrap_reduce_ex", ())
    src_rex_tup = src_rex_hs if isinstance(src_rex_hs, tuple) else ((src_rex_hs,) if isinstance(src_rex_hs, _Gen9ReduceExBound) else ())
    if isinstance(cur_rex, _Gen9ReduceExBound):
        rex_orig = _gen9_rebind_callable_for_replica(cur_rex.orig_rex, src_obj, y, {}) if cur_rex.orig_rex is not None else None
        rex_new = _Gen9ReduceExBound(y, rex_orig, cur_rex.active)
        setattr(y, "__reduce_ex__", rex_new)
        setattr(y, "_gen9_wrap_reduce_ex", (rex_new,))
    elif any(h.active for h in src_rex_tup):
        h0_rex = src_rex_tup[0]
        rex_orig = _gen9_rebind_callable_for_replica(h0_rex.orig_rex, src_obj, y, {}) if h0_rex.orig_rex is not None else None
        rex_new = _Gen9ReduceExBound(y, rex_orig, True)
        setattr(y, "__reduce_ex__", rex_new)
        setattr(y, "_gen9_wrap_reduce_ex", (rex_new,))
    _gen9_register_custom_cls_copy(y)
    role_y = _gen9_infer_patched_role(y)
    if role_y is not None:
        setattr(y, "_gen9_child_ticket", _Gen9ChildTicket(y, role_y))
    _gen9_record_replica_child(src_obj, y)
    return y


def _gen9_finish_shallow_copy(src_obj: nn.Module, base_rv: tuple[Any, ...]) -> nn.Module:
    """Complete `copy.copy(patched_mod)` with isolated `_parameters`/`_buffers`/`_modules`, rebound methods, & cloned rings (#1858-3, #1880-3, #1904-4)."""
    y = copy._reconstruct(src_obj, None, *base_rv)  # type: ignore[attr-defined]
    return _gen9_postprocess_shallow_copy_obj(src_obj, y)


class _Gen9ReduceExBound:
    """Instance `__reduce_ex__` hook intercepting `copy.copy(mod)` (including through foreign `__reduce_ex__` wrappers,
    `#1922-2a`) while preserving `copy.deepcopy`, `pickle`, and subclass `__reduce_ex__` / `__reduce__` overrides (#1858-3, #1884-6a)."""

    __slots__ = ("_ref", "orig_rex", "active")

    def __init__(self, obj: Any, orig_rex: Any = None, active: bool = True) -> None:
        self._ref = weakref.ref(obj) if obj is not None else None
        self.orig_rex = orig_rex
        self.active = bool(active)

    def __call__(self, proto: int = 4) -> Any:
        obj = self._ref() if self._ref is not None else None
        if obj is None:
            raise RuntimeError("Patched module was garbage-collected")
        if self.orig_rex is not None:
            base_rv = self.orig_rex(proto)
        else:
            cls = type(obj)
            if cls.__reduce_ex__ is not object.__reduce_ex__:
                base_rv = cls.__reduce_ex__(obj, proto)
            elif cls.__reduce__ is not object.__reduce__ or "__reduce__" in getattr(obj, "__dict__", {}):
                base_rv = obj.__reduce__()
            else:
                base_rv = object.__reduce_ex__(obj, proto)
        if self.active:
            f = sys._getframe(1)
            cp_code = copy.copy.__code__
            dp_code = copy.deepcopy.__code__
            for _ in range(8):
                if f is None or f.f_code is dp_code:
                    break
                if f.f_code is cp_code and f.f_locals.get("x") is obj:
                    return (_gen9_finish_shallow_copy, (obj, base_rv))
                f = f.f_back
        return base_rv

    def __deepcopy__(self, memo: dict[int, Any]) -> "_Gen9ReduceExBound":
        obj = self._ref() if self._ref is not None else None
        new_obj = memo.get(id(obj), obj) if obj is not None else None
        new_orig = copy.deepcopy(self.orig_rex, memo) if self.orig_rex is not None else None
        res = _Gen9ReduceExBound(new_obj, new_orig, self.active)
        memo[id(self)] = res
        return res

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        obj = self._ref() if self._ref is not None else None
        return (_Gen9ReduceExBound, (obj, self.orig_rex, self.active))


class _Gen9ReplicateBound:
    """Picklable + deepcopy-safe `_replicate_for_data_parallel` hook that rebinds Gen9 wrappers per replica and
    tracks live replicas (including chained `rep2 = rep1._replicate_for_data_parallel()` even if `rep1` is GC'd)
    for clean disarm on `unpatch_trunk_gen9_q1_v2` (#1733-6, #1748, #1830-3, #1857-5a, #1922-2b)."""

    __slots__ = ("_ref", "orig_callable", "active", "_root_ref")

    def __init__(self, obj: Any, orig_callable: Any, active: bool = True, root_obj: Any = None) -> None:
        self._ref = weakref.ref(obj) if obj is not None else None
        self.orig_callable = orig_callable
        self.active = bool(active)
        eff_root = root_obj if root_obj is not None else obj
        self._root_ref = weakref.ref(eff_root) if eff_root is not None else None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        obj = self._ref() if self._ref is not None else None
        replica = self.orig_callable(*args, **kwargs)
        if not self.active or obj is None or not isinstance(replica, nn.Module):
            return replica
        _gen9_rebind_replica_methods(obj, replica)
        rep_orig = _gen9_rebind_callable_for_replica(self.orig_callable, obj, replica, {})
        # #1857-5a: If `obj` was independently patched (`_gen9_has_live_module_owners(obj)`), root descendants at `obj`!
        root_obj = obj if _gen9_has_live_module_owners(obj) else (self._root_ref() if self._root_ref is not None else obj)
        rep_new = _Gen9ReplicateBound(replica, rep_orig, True, root_obj)
        setattr(replica, "_replicate_for_data_parallel", rep_new)
        setattr(replica, "_gen9_wrap_replicate", (rep_new,))
        obj_d = getattr(obj, "__dict__", {})
        cur_rex = obj_d.get("__reduce_ex__")
        obj_rex_hs = obj_d.get("_gen9_wrap_reduce_ex", ())
        obj_rex_tup = obj_rex_hs if isinstance(obj_rex_hs, tuple) else ((obj_rex_hs,) if isinstance(obj_rex_hs, _Gen9ReduceExBound) else ())
        if isinstance(cur_rex, _Gen9ReduceExBound):
            rex_orig = _gen9_rebind_callable_for_replica(cur_rex.orig_rex, obj, replica, {}) if cur_rex.orig_rex is not None else None
            rex_new = _Gen9ReduceExBound(replica, rex_orig, True)
            setattr(replica, "__reduce_ex__", rex_new)
            setattr(replica, "_gen9_wrap_reduce_ex", (rex_new,))
        elif any(h.active for h in obj_rex_tup):
            h0_rex = obj_rex_tup[0]
            rex_orig = _gen9_rebind_callable_for_replica(h0_rex.orig_rex, obj, replica, {}) if h0_rex.orig_rex is not None else None
            rex_new = _Gen9ReduceExBound(replica, rex_orig, True)
            setattr(replica, "__reduce_ex__", rex_new)
            setattr(replica, "_gen9_wrap_reduce_ex", (rex_new,))
        _gen9_register_custom_cls_copy(replica)
        _gen9_record_replica_child(obj, replica)
        if root_obj is not obj:
            _gen9_record_replica_child(root_obj, replica)
        return replica

    def __deepcopy__(self, memo: dict[int, Any]) -> "_Gen9ReplicateBound":
        obj = self._ref() if self._ref is not None else None
        new_obj = memo.get(id(obj), obj) if obj is not None else None
        new_orig = copy.deepcopy(self.orig_callable, memo)
        res = _Gen9ReplicateBound(new_obj, new_orig, self.active, new_obj)
        memo[id(self)] = res
        return res

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        obj = self._ref() if self._ref is not None else None
        return (_Gen9ReplicateBound, (obj, self.orig_callable, self.active, obj))


def _gen9_install_replicate_hook(obj: nn.Module) -> None:
    d = getattr(obj, "__dict__", {})
    prev_hs = d.get("_gen9_wrap_replicate", ())
    hs_tup = tuple(
        h for h in (prev_hs if isinstance(prev_hs, tuple) else ((prev_hs,) if prev_hs is not None else ()))
        if isinstance(h, _Gen9ReplicateBound)
    )
    cur = d.get("_replicate_for_data_parallel")
    if isinstance(cur, _Gen9ReplicateBound) and (cur._ref is None or cur._ref() is obj):
        cur.active = True
        cur._root_ref = weakref.ref(obj)
        setattr(obj, "_gen9_wrap_replicate", hs_tup if cur in hs_tup else (*hs_tup, cur))
        return
    for h in hs_tup:
        if h._ref is None or h._ref() is obj:
            h.active = False
    orig_rep = cur if cur is not None else _Gen9OrigMethodRef(obj, "_replicate_for_data_parallel")
    rep_b = _Gen9ReplicateBound(obj, orig_rep, True, obj)
    setattr(obj, "_replicate_for_data_parallel", rep_b)
    setattr(obj, "_gen9_wrap_replicate", (*hs_tup, rep_b))


def _gen9_restore_replicate_hook(obj: nn.Module) -> None:
    d = getattr(obj, "__dict__", {})
    hs = d.get("_gen9_wrap_replicate", ())
    for h in (hs if isinstance(hs, tuple) else (hs,)):
        if isinstance(h, _Gen9ReplicateBound) and (h._ref is None or h._ref() is obj):
            h.active = False
    cur = d.get("_replicate_for_data_parallel")
    if isinstance(cur, _Gen9ReplicateBound):
        if cur._ref is None or cur._ref() is obj:
            cur.active = False
        if isinstance(cur.orig_callable, _Gen9OrigMethodRef) or cur.orig_callable is None:
            delattr(obj, "_replicate_for_data_parallel")
        else:
            setattr(obj, "_replicate_for_data_parallel", cur.orig_callable)
    if "_gen9_wrap_replicate" in d:
        delattr(obj, "_gen9_wrap_replicate")


def _gen9_restore_copy_hook(obj: nn.Module) -> None:
    _gen9_unregister_custom_cls_copy(obj)
    d = getattr(obj, "__dict__", {})
    hs = d.get("_gen9_wrap_reduce_ex", ())
    for h in (hs if isinstance(hs, tuple) else (hs,)):
        if isinstance(h, _Gen9ReduceExBound) and (h._ref is None or h._ref() is obj):
            h.active = False
    cur = d.get("__reduce_ex__")
    if isinstance(cur, _Gen9ReduceExBound):
        if cur._ref is None or cur._ref() is obj:
            cur.active = False
        if cur.orig_rex is None:
            delattr(obj, "__reduce_ex__")
        else:
            setattr(obj, "__reduce_ex__", cur.orig_rex)
    if "_gen9_wrap_reduce_ex" in d:
        delattr(obj, "_gen9_wrap_reduce_ex")


def _gen9_add_module_owner(orig: nn.Module, root: nn.Module) -> None:
    oid = id(orig)
    lst = _GEN9_MODULE_OWNERS.get(oid)
    if lst is None:
        lst = []
        _GEN9_MODULE_OWNERS[oid] = lst
        weakref.finalize(orig, _GEN9_MODULE_OWNERS.pop, oid, None)
    alive = [r for r in lst if (m := r()) is not None and m is not root]
    alive.append(weakref.ref(root))
    lst[:] = alive


def _gen9_remove_module_owner_is_empty(orig: nn.Module, root: nn.Module) -> bool:
    oid = id(orig)
    lst = _GEN9_MODULE_OWNERS.get(oid)
    if lst is None:
        return True
    alive = [r for r in lst if (m := r()) is not None and m is not root]
    if alive:
        lst[:] = alive
        return False
    _GEN9_MODULE_OWNERS.pop(oid, None)
    return True


def _gen9_install_method(obj: Any, attr: str, func: Any, *, orig_alias: str | None = None) -> _Gen9BoundMethod:
    d = getattr(obj, "__dict__", {})
    orig_callable = d[attr] if attr in d else _Gen9OrigMethodRef(obj, attr)
    bound = _Gen9BoundMethod(func, obj, orig_callable, True)
    setattr(obj, attr, bound)
    if orig_alias and not hasattr(obj, orig_alias):
        setattr(obj, orig_alias, orig_callable)
    return bound


def _gen9_restore_method(obj: Any, attr: str, wrapper: Any, *, orig_alias: str | None = None) -> bool:
    """Restore `obj.<attr>` iff `wrapper` is still the top-level installed callable (#1672-6d, #1858-3); returns True if owned."""
    if not isinstance(wrapper, _Gen9BoundMethod):
        return False
    owns_wrapper = wrapper._ref is None or wrapper._ref() is obj
    d = getattr(obj, "__dict__", {})
    if d.get(attr) is wrapper:
        if owns_wrapper:
            wrapper.active = False
        if isinstance(wrapper.orig_callable, _Gen9OrigMethodRef):
            delattr(obj, attr)
        else:
            setattr(obj, attr, wrapper.orig_callable)
        if orig_alias and d.get(orig_alias) is wrapper.orig_callable:
            delattr(obj, orig_alias)
        return True
    # Foreign wrapper was installed on top of `wrapper` after Gen9 -> disarm `wrapper` in place iff bound to `obj` (#1858-3)!
    if owns_wrapper:
        wrapper.active = False
    return False


def _gen9_resolve_orig_fn(obj: Any, orig_fn: Any, orig_alias: str, method_name: str) -> Any:
    if orig_fn is not None:
        return orig_fn
    saved = getattr(obj, orig_alias, None)
    if callable(saved):
        return saved
    return _Gen9OrigMethodRef(obj, method_name)


def _gen9_has_custom_forward(mod: nn.Module, expected_cls: type) -> bool:
    if type(mod).forward is not expected_cls.forward:
        return True
    inst_fwd = getattr(mod, "__dict__", {}).get("forward")
    if inst_fwd is not None and not isinstance(inst_fwd, _Gen9BoundMethod):
        return True
    return False


def _gen9_norm_has_hooks_or_custom(norm: Any) -> bool:
    if not isinstance(norm, nn.Module):
        return False
    from second_opt.vos.models import RMSNorm

    return _has_module_hooks(norm) or (not isinstance(norm, RMSNorm)) or _gen9_has_custom_forward(norm, RMSNorm)


def _gen9_linear_has_hooks_or_custom(lin: Any) -> bool:
    if not isinstance(lin, nn.Module):
        return False
    if _has_module_hooks(lin):
        return True
    if isinstance(lin, FP8Linear):
        return _gen9_has_custom_forward(lin, FP8Linear)
    if isinstance(lin, nn.Linear):
        return _gen9_has_custom_forward(lin, nn.Linear)
    return True


def _gen9_callable_accepts_kwarg(fn: Any, kw_name: str) -> bool:
    """Return True if `fn` accepts keyword `kw_name` either explicitly or via `**kwargs` (`VAR_KEYWORD`, #1825-5)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if p.name == kw_name and p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


_GEN9_STD_MIXER_CLASSES_CACHE: tuple[type, ...] | None = None


def _gen9_get_std_mixer_classes() -> tuple[type, ...]:
    global _GEN9_STD_MIXER_CLASSES_CACHE
    if _GEN9_STD_MIXER_CLASSES_CACHE is not None:
        return _GEN9_STD_MIXER_CLASSES_CACHE
    classes: list[type] = [FlashAttention3D]
    for mod_path, cls_name in (
        ("second_opt.vos.gdn2", "FrameChunkGatedDeltaNet2"),
        ("second_opt.vos.hyena_nd", "HyenaND3D"),
        ("second_opt.vos.yaad_ettt", "YaadETTTMemoryBlock"),
        ("gb300_speedup_lab.fp8_trunk.fa3d_fused_prep", "FusedPrepFlashAttention3D"),
        ("gb300_speedup_lab.compile_stem.arch_speedups", "AsymKVFlashAttention3D"),
        ("gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8", "FusedAsymKVFlashAttention3D"),
    ):
        try:
            m = __import__(mod_path, fromlist=[cls_name])
            c = getattr(m, cls_name, None)
            if isinstance(c, type) and c not in classes:
                classes.append(c)
        except Exception:
            pass
    _GEN9_STD_MIXER_CLASSES_CACHE = tuple(classes)
    return _GEN9_STD_MIXER_CLASSES_CACHE


def _gen9_mixer_has_hooks_or_custom_instance_fwd(mixer: Any) -> bool:
    if not isinstance(mixer, nn.Module):
        return False
    if _has_module_hooks(mixer):
        return True
    inst_fwd = getattr(mixer, "__dict__", {}).get("forward")
    if inst_fwd is not None and not isinstance(inst_fwd, _Gen9BoundMethod):
        return True
    # #1825-5 + #1857-4b: Match ONLY explicitly supported base attention classes (`FlashAttention3D` /
    # `FusedPrepFlashAttention3D` / `AsymKVFlashAttention3D` / `FusedAsymKVFlashAttention3D`), never an arbitrary
    # `second_opt.*` subclass with its own `forward` override!
    m_fwd = type(mixer).forward
    if not any(m_fwd is std_cls.forward for std_cls in _gen9_get_std_mixer_classes()):
        return True
    return False


def _gen9_block_can_use_nvfp4_qkv(
    blk: VOSHybridBlock, x_ref: torch.Tensor, M: int, *, require_qkv: bool = True
) -> bool:
    skip_kinds = getattr(blk, "_gen9_nvfp4_qkv_skip_kinds", ())
    if require_qkv and skip_kinds and getattr(blk, "kind", "") in skip_kinds:
        return False
    mixer = getattr(blk, "mixer", None)
    if _gen9_mixer_has_hooks_or_custom_instance_fwd(mixer):
        return False
    if require_qkv:
        if _gen9_norm_has_hooks_or_custom(getattr(blk, "norm1", None)):
            return False
        if any(_gen9_linear_has_hooks_or_custom(getattr(mixer, r, None)) for r in ("wq", "wk", "wv")):
            return False
    else:
        if _gen9_linear_has_hooks_or_custom(getattr(mixer, "wo", None)):
            return False
    return _so_nv4q.can_use_nvfp4_qkv(blk, x_ref, M, require_qkv=require_qkv)


def _gen9_upstream_gluon_mlp_selected(mlp: nn.Module) -> bool:
    """True when the installed upstream fused NVFP4 MLP supports Gluon / FP8-h_pre and the block selects any of them
    (same attribute defaults as upstream ``VOSHybridBlock._apply_norm2_mlp_pair``)."""
    params = getattr(_so_nv4m, "_gen9_fused_mlp_sig_params", None)
    if params is None:
        params = frozenset(inspect.signature(_so_nv4m.fused_add_rmsnorm_nvfp4_relu2_mlp).parameters)
        _so_nv4m._gen9_fused_mlp_sig_params = params  # type: ignore[attr-defined]
    return bool(
        ("use_gluon_bwd" in params and bool(getattr(mlp, "_nvfp4_use_gluon_bwd", True)))
        or ("use_gluon_fwd" in params and bool(getattr(mlp, "_nvfp4_use_gluon_fwd", False)))
        or ("save_hpre_fp8" in params and bool(getattr(mlp, "_nvfp4_save_hpre_fp8", False)))
    )


def _gen9_apply_norm2_mlp_pair(
    self: VOSHybridBlock,
    x_base: torch.Tensor,
    mix_delta: torch.Tensor,
    dp: float,
    *,
    orig_fn: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from second_opt.vos.models import _drop_path

    orig_c = _gen9_resolve_orig_fn(self, orig_fn, "_orig_gen9_apply_norm2_mlp_pair", "_apply_norm2_mlp_pair")
    norm2_hc = _gen9_norm_has_hooks_or_custom(self.norm2)
    w1_mod = getattr(self.mlp, "w1", None)
    w2_mod = getattr(self.mlp, "w2", None)
    w3_mod = getattr(self.mlp, "w3", None)
    mlp_custom = (not isinstance(self.mlp, VOSMLP)) or _gen9_has_custom_forward(self.mlp, VOSMLP)
    mlp_hc = (
        _has_module_hooks(self.mlp)
        or mlp_custom
        or _gen9_linear_has_hooks_or_custom(w1_mod)
        or _gen9_linear_has_hooks_or_custom(w2_mod)
        or (w3_mod is not None and _gen9_linear_has_hooks_or_custom(w3_mod))
    )
    if norm2_hc or mlp_hc:
        # #1733-6: Upstream `RMSNorm.add_norm` skips `norm2.__call__` hooks, and `VOSMLP.forward` skips custom `w1/w2`
        # forwards & `_full_backward_hooks`/global hooks! Execute `nn.Module.__call__` directly when any hook/custom fwd exists.
        if norm2_hc:
            sum_dt = _gen9_promote_fp_dtype(x_base.dtype, mix_delta.dtype)
            xb = x_base.to(dtype=sum_dt) if x_base.dtype != sum_dt else x_base
            md = mix_delta.to(dtype=sum_dt) if mix_delta.dtype != sum_dt else mix_delta
            x_sum = xb + md
            h2 = self.norm2(x_sum)
        else:
            x_sum, h2 = self.norm2.add_norm(x_base, mix_delta)
        if mlp_custom:
            mlp_out = self.mlp(h2)
        else:
            from second_opt.vos.models import _relu2, _swiglu

            def _unfused_mlp_body(z: torch.Tensor) -> torch.Tensor:
                if getattr(self.mlp, "w3", None) is not None:
                    return self.mlp.w2(_swiglu(self.mlp.w1(z), self.mlp.w3(z)))  # type: ignore[misc]
                return self.mlp.w2(_relu2(self.mlp.w1(z)))

            if _has_module_hooks(self.mlp):
                had_inst_fwd = "forward" in self.mlp.__dict__
                prev_inst_fwd = self.mlp.__dict__.get("forward")
                self.mlp.forward = _unfused_mlp_body  # type: ignore[method-assign]
                try:
                    mlp_out = self.mlp(h2)
                finally:
                    if had_inst_fwd:
                        self.mlp.forward = prev_inst_fwd  # type: ignore[method-assign]
                    else:
                        self.mlp.__dict__.pop("forward", None)
            else:
                mlp_out = _unfused_mlp_body(h2)
        return x_sum, _drop_path(mlp_out, dp, self.training)

    if getattr(self, "_gen9_patch_nvfp4_mlp_fast", True) and _so_nv4m.can_use_fused_add_rmsnorm_nvfp4_mlp(
        self.norm2, self.mlp, x_base
    ):
        if _gen9_upstream_gluon_mlp_selected(self.mlp):
            # #1270-2: upstream bb0530a routes this block through its Gluon sm_103 fwd/bwd (or FP8 h_pre save) by
            # policy (`_nvfp4_use_gluon_bwd` defaults True) -> never silently override walnut's selection
            return orig_c(x_base, mix_delta, dp)
        amax_ring = getattr(self.mlp, "_nvfp4_amax_ring", None)
        x_sum, mlp_out = gen9_add_rmsnorm_nvfp4_relu2_mlp(
            x_base,
            mix_delta,
            self.norm2.weight,
            self.mlp.w1.weight,
            self.mlp.w2.weight,
            amax_ring=amax_ring,
            eps=float(self.norm2.eps),
            use_rht=bool(getattr(self.mlp, "_nvfp4_use_rht", True)),
            use_bwd_sr=bool(getattr(self.mlp, "_nvfp4_use_bwd_sr", True)),
        )
        return x_sum, _drop_path(mlp_out, dp, self.training)

    if getattr(self, "_gen9_patch_mxfp8_v2", True):
        _, can_full = _so_fp8f.can_use_fused_add_rmsnorm_mlp(self.norm2, self.mlp, x_base)
        if can_full:
            x_sum, mlp_out = gen9_add_rmsnorm_mxfp8_relu2_mlp(
                x_base,
                mix_delta,
                self.norm2.weight,
                self.mlp.w1.weight,
                self.mlp.w2.weight,
                eps=float(self.norm2.eps),
            )
            return x_sum, _drop_path(mlp_out, dp, self.training)

    return orig_c(x_base, mix_delta, dp)


def _gen9_make_q1_wo_fn(self: VOSHybridBlock, x_ref: torch.Tensor, M: int, *, orig_fn: Any = None) -> Any:
    orig_c = _gen9_resolve_orig_fn(self, orig_fn, "_orig_gen9_make_q1_wo_fn", "_make_q1_wo_fn")
    if not _gen9_block_can_use_nvfp4_qkv(self, x_ref, M, require_qkv=False):
        return None
    return orig_c(x_ref, M)


def _gen9_make_q1_bhld_wo_fn(self: VOSHybridBlock, x_ref: torch.Tensor, M: int, *, orig_fn: Any = None) -> Any:
    orig_c = _gen9_resolve_orig_fn(self, orig_fn, "_orig_gen9_make_q1_bhld_wo_fn", "_make_q1_bhld_wo_fn")
    if not _gen9_block_can_use_nvfp4_qkv(self, x_ref, M, require_qkv=False):
        return None
    return orig_c(x_ref, M)


def _gen9_forward_fa_asym_topk(
    self: VOSHybridBlock,
    h_flat: torch.Tensor,
    x_sum_ref: torch.Tensor,
    *,
    orig_fn: Any = None,
    **kwargs: Any,
) -> Any:
    """Enforce `_gen9_nvfp4_qkv_skip_kinds` (e.g. `("A",)` Hybrid MXFP8 Q) AND `mixer` / `wq` hook & custom-forward
    guards inside `VOSHybridBlock._forward_fa_asym_topk` at `384²` (`#1739-1`, `#1741-1`, `#1733-6`)."""
    orig_c = _gen9_resolve_orig_fn(self, orig_fn, "_orig_gen9_forward_fa_asym_topk", "_forward_fa_asym_topk")
    mixer = getattr(self, "mixer", None)
    if _gen9_mixer_has_hooks_or_custom_instance_fwd(mixer):
        B = int(kwargs["B"])
        L = int(kwargs["L"])
        thw = kwargs["thw"]
        is_5d = bool(kwargs.get("is_5d", False))
        x_in = (
            h_flat.view(B, int(thw[0]), int(thw[1]), int(thw[2]), h_flat.shape[-1])
            if is_5d
            else h_flat.view(B, L, h_flat.shape[-1])
        )
        m_kw: dict[str, Any] = {
            "grid_thw": thw,
            "attn_mask": kwargs.get("attn_mask"),
            "n_prefix_tokens": int(kwargs.get("n_prefix_tokens", 0)),
            "return_kv": bool(kwargs.get("return_kv", False)),
            "v0_resid": kwargs.get("v0_resid"),
            "v_resid_lambda": kwargs.get("v_resid_lambda"),
        }
        # #1857-4a: Forward `salience_map`, `occ_logit`, and any other extra kwargs accepted by `mixer.forward`!
        for k_ex, v_ex in kwargs.items():
            if k_ex in ("B", "L", "thw", "is_5d") or k_ex in m_kw:
                continue
            if v_ex is not None and _gen9_callable_accepts_kwarg(mixer.forward, k_ex):
                m_kw[k_ex] = v_ex
        return mixer(x_in, **m_kw)

    skip_kinds = getattr(self, "_gen9_nvfp4_qkv_skip_kinds", ())
    skip_nv4_wq = (
        (bool(skip_kinds) and getattr(self, "kind", "") in skip_kinds)
        or _gen9_linear_has_hooks_or_custom(getattr(mixer, "wq", None))
    )
    if skip_nv4_wq:
        d = self.__dict__
        had_qkv_en = "_nvfp4_qkv_qkv_enabled" in d
        prev_qkv_en = d.get("_nvfp4_qkv_qkv_enabled")
        self._nvfp4_qkv_qkv_enabled = False  # type: ignore[attr-defined]
        try:
            return orig_c(h_flat, x_sum_ref, **kwargs)
        finally:
            if had_qkv_en:
                self._nvfp4_qkv_qkv_enabled = prev_qkv_en  # type: ignore[attr-defined]
            else:
                d.pop("_nvfp4_qkv_qkv_enabled", None)
    return orig_c(h_flat, x_sum_ref, **kwargs)


def _gen9_compute_unfused_norm1(
    blk: VOSHybridBlock, x_base: torch.Tensor, pending_res: torch.Tensor | None, norm1_hc: bool
) -> tuple[torch.Tensor, torch.Tensor, None, None, None, bool]:
    if norm1_hc:
        if pending_res is not None:
            sum_dt = _gen9_promote_fp_dtype(x_base.dtype, pending_res.dtype)
            xb = x_base.to(dtype=sum_dt) if x_base.dtype != sum_dt else x_base
            pr = pending_res.to(dtype=sum_dt) if pending_res.dtype != sum_dt else pending_res
            x_sum = xb + pr
        else:
            x_sum = x_base
        h = blk.norm1(x_sum)
    else:
        if pending_res is not None:
            x_sum, h = blk.norm1.add_norm(x_base, pending_res)
        else:
            x_sum = x_base
            h = blk.norm1(x_base)
    return x_sum, h, None, None, None, False


def _gen9_run_norm1_qkv_pending(
    self: VOSHybridBlock,
    x_base: torch.Tensor,
    pending_res: torch.Tensor | None,
    *,
    thw: tuple[int, int, int] | None,
    n_prefix_tokens: int,
    return_y: bool,
    attn_mask: torch.Tensor | None = None,
    salience_map: torch.Tensor | None = None,
    orig_fn: Any = None,
):
    orig_c = _gen9_resolve_orig_fn(self, orig_fn, "_orig_gen9_run_norm1_qkv_pending", "_run_norm1_qkv_pending")
    self._nvfp4_qkv_ring_rotated_this_step = False
    norm1_mod = getattr(self, "norm1", None)
    mixer_mod = getattr(self, "mixer", None)
    norm1_hc = _gen9_norm_has_hooks_or_custom(norm1_mod)

    # #1739-1 + #1741-1 + #1792-1: Gate `salience_map` AsymKV-TopK bailout strictly on `_can_run_asym_topk_salience`
    # when present (so `256²` `(2,16,16)` with `salience_map != None` stays on Gen9 Q1-v2 Hybrid MXFP8 QKV instead of
    # delegating to upstream NVFP4 QKV!), while preserving mock/legacy fallback when `_can_run_asym_topk_salience` is absent.
    if getattr(self, "kind", "") == "A" and salience_map is not None:
        if hasattr(self, "_can_run_asym_topk_salience"):
            can_topk = bool(
                self._can_run_asym_topk_salience(thw, n_prefix_tokens, attn_mask, salience_map)
                and hasattr(mixer_mod, "build_asym_kv_topk")
            )
        else:
            can_topk = bool(getattr(self, "_fa_accepts_salience", False))
        if can_topk:
            if norm1_hc and norm1_mod is not None:
                return _gen9_compute_unfused_norm1(self, x_base, pending_res, True)
            return orig_c(
                x_base, pending_res, thw=thw, n_prefix_tokens=n_prefix_tokens,
                return_y=return_y, attn_mask=attn_mask, salience_map=salience_map,
            )

    qkv_hc = (
        norm1_hc
        or _gen9_mixer_has_hooks_or_custom_instance_fwd(mixer_mod)
        or any(_gen9_linear_has_hooks_or_custom(getattr(mixer_mod, wn, None)) for wn in ("wq", "wk", "wv"))
    )
    if qkv_hc and norm1_mod is not None:
        return _gen9_compute_unfused_norm1(self, x_base, pending_res, norm1_hc)

    M = int(x_base.numel() // max(int(x_base.shape[-1]), 1))
    use_packed_shared = bool(getattr(self, "_gen9_use_packed_shared_qkv_fwd", True))
    use_packed_asym = bool(getattr(self, "_gen9_use_packed_asym_kv_fwd", True))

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
        x_3d = x_base if x_base.ndim == 3 else x_base.reshape(B, L, D)
        r_3d = (
            (pending_res if pending_res.ndim == 3 else pending_res.reshape(B, L, D))
            if pending_res is not None
            else None
        )
        asym_stride = int(getattr(self.mixer, "asym_kv_stride", 2))
        if _gen9_block_can_use_nvfp4_qkv(self, x_3d, M, require_qkv=True):
            use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
            ring = getattr(self, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
            self._nvfp4_qkv_ring_rotated_this_step = bool(use_delayed and ring is not None and M > 0)
            x_sum_3d, q, k, v = gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
                x_3d, r_3d, self.norm1.weight,
                self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                thw=thw, n_prefix_tokens=n_prefix_tokens, stride=asym_stride,
                amax_ring=ring, eps=float(self.norm1.eps),
                use_rht=bool(getattr(self, "_nvfp4_qkv_use_rht", True)),
                use_bwd_sr=bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True)),
                use_delayed_amax=use_delayed,
                use_packed_kv_fwd=use_packed_asym,
            )
        else:
            x_sum_3d, q, k, v = gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(
                x_3d, r_3d, self.norm1.weight,
                self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                thw=thw, n_prefix_tokens=n_prefix_tokens, stride=asym_stride,
                eps=float(self.norm1.eps),
                use_packed_kv_fwd=use_packed_asym,
            )
        x_sum = x_sum_3d if x_base.ndim == 3 else x_sum_3d.view(x_base.shape)
        return x_sum, None, q, k, v, True

    if _so_nv4q.can_use_l2_rmsnorm_qkv(self.norm1, self.mixer, x_base, thw=thw):
        if _gen9_block_can_use_nvfp4_qkv(self, x_base, M, require_qkv=True):
            use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
            ring = getattr(self, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
            self._nvfp4_qkv_ring_rotated_this_step = bool(use_delayed and ring is not None and M > 0)
            x_sum, h_opt, q, k, v = gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
                x_base, pending_res, self.norm1.weight,
                self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                amax_ring=ring, eps=float(self.norm1.eps), return_y=return_y,
                use_rht=bool(getattr(self, "_nvfp4_qkv_use_rht", True)),
                use_bwd_sr=bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True)),
                use_delayed_amax=use_delayed,
                use_packed_fwd=use_packed_shared,
            )
            return x_sum, h_opt, q, k, v, False
        # #1617-6 + #1825-3a (:9463): When skipped by `_gen9_nvfp4_qkv_skip_kinds` (or `_nvfp4_qkv_enabled=False` / `M < min_m`),
        # form `x_sum` in the promoted `(x_base, pending_res)` dtype BEFORE calling upstream MXFP8 QKV so FP32/FP64
        # residual streams are never narrowed to BF16/FP16 under `x_base.dtype` or active autocast!
        if pending_res is not None:
            sum_dt_s = _resolve_gen9_add_sum_dtype(x_base, pending_res)
            if sum_dt_s == torch.float64:
                x_sum_s = x_base.double() + pending_res.double()
            else:
                xb_s = x_base.to(dtype=sum_dt_s) if x_base.dtype != sum_dt_s else x_base
                pr_s = pending_res.to(dtype=sum_dt_s) if pending_res.dtype != sum_dt_s else pending_res
                x_sum_s = xb_s + pr_s
            qkv_in = x_sum_s.float() if sum_dt_s == torch.float64 else x_sum_s
            with _gen9_no_autocast():
                _, h_opt, q, k, v = _so_nv4q.fused_add_rmsnorm_shared_qkv_mxfp8(
                    qkv_in, None, self.norm1.weight,
                    self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                    eps=float(self.norm1.eps), return_y=return_y,
                )
            if return_y and h_opt is not None and sum_dt_s == torch.float64:
                h_opt = h_opt.to(dtype=torch.float64)
            return x_sum_s, h_opt, q, k, v, False
        if x_base.dtype == torch.float64:
            with _gen9_no_autocast():
                _, h_opt, q, k, v = _so_nv4q.fused_add_rmsnorm_shared_qkv_mxfp8(
                    x_base.float(),
                    None,
                    self.norm1.weight,
                    self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                    eps=float(self.norm1.eps), return_y=return_y,
                )
            if return_y and h_opt is not None:
                h_opt = h_opt.to(dtype=torch.float64)
            return x_base, h_opt, q, k, v, False
        x_sum, h_opt, q, k, v = _so_nv4q.fused_add_rmsnorm_shared_qkv_mxfp8(
            x_base,
            None,
            self.norm1.weight,
            self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
            eps=float(self.norm1.eps), return_y=return_y,
        )
        return x_sum, h_opt, q, k, v, False

    extra_kw = (
        {"salience_map": salience_map}
        if (salience_map is not None and _gen9_callable_accepts_kwarg(orig_c, "salience_map"))
        else {}
    )
    return orig_c(
        x_base, pending_res, thw=thw, n_prefix_tokens=n_prefix_tokens, return_y=return_y, attn_mask=attn_mask,
        **extra_kw,
    )


def _gen9_fa3d_run_out_proj(
    self: FlashAttention3D,
    attn_out: torch.Tensor,
    B: int,
    L: int,
    *,
    bhld_wo_fn: Any = None,
    orig_fn: Any = None,
) -> torch.Tensor:
    orig_c = _gen9_resolve_orig_fn(self, orig_fn, "_orig_gen9_fa3d_run_out_proj", "_run_out_proj")
    if self.wo is None:
        return attn_out.transpose(1, 2).reshape(B, L, self.d_attn)
    # #1733-6: Check hooks / custom `forward` on `self.wo` BEFORE `bhld_wo_fn` so direct `_run_out_proj` callers
    # never bypass `wo` local/global hooks or custom `forward`!
    if _gen9_linear_has_hooks_or_custom(self.wo):
        return self.wo(attn_out.transpose(1, 2).reshape(B, L, self.d_attn))
    if bhld_wo_fn is not None:
        return bhld_wo_fn(attn_out)
    M = B * L
    if (
        isinstance(self.wo, FP8Linear)
        and getattr(self.wo, "fp8_cfg", None) is not None
        and self.wo.fp8_cfg.recipe == "mxfp8"
        and getattr(self.wo, "_wave7_nvfp4_override", None) is None
        and hasattr(self, "_can_use_fused_wo_mxfp8")
        and self._can_use_fused_wo_mxfp8(attn_out, M)
    ):
        target_dtype = _resolve_gen9_input_dtype(attn_out, allow_autocast=True)
        a_in = attn_out.to(dtype=target_dtype) if attn_out.dtype != target_dtype else attn_out
        return gen9_bhld_out_proj_mxfp8(a_in, self.wo.weight)
    return orig_c(attn_out, B, L, bhld_wo_fn=bhld_wo_fn)


def _gen9_fp8_linear_forward(self: FP8Linear, x: torch.Tensor, *, orig_fn: Any = None) -> torch.Tensor:
    orig_c = _gen9_resolve_orig_fn(self, orig_fn, "_orig_gen9_fp8_linear_forward", "forward")
    M = x.numel() // max(int(x.shape[-1]), 1)
    if (
        self.fp8_cfg.recipe == "mxfp8"
        and (self.in_features % 32 == 0)
        and (self.out_features % 32 == 0)
        and (not _has_module_hooks(self))
        and (not _gen9_has_custom_forward(self, FP8Linear))
        and getattr(self, "_wave7_nvfp4_override", None) is None
        and self._can_use_fp8(x, M)
    ):
        target_dtype = _resolve_gen9_input_dtype(x, allow_autocast=True)
        x_in = x.to(dtype=target_dtype) if x.dtype != target_dtype else x
        return gen9_mxfp8_linear(x_in, self.weight, self.bias)
    return orig_c(x)


def _gen9_journal_set_attr(obj: Any, name: str, val: Any, undo_log: list[Any]) -> None:
    d = getattr(obj, "__dict__", {})
    had = name in d
    prev = d.get(name)
    setattr(obj, name, val)

    def _undo() -> None:
        if had:
            setattr(obj, name, prev)
        elif name in getattr(obj, "__dict__", {}):
            delattr(obj, name)

    undo_log.append(_undo)


def _gen9_journal_del_attr(obj: Any, name: str, undo_log: list[Any]) -> None:
    d = getattr(obj, "__dict__", {})
    if name not in d:
        return
    prev = d[name]
    delattr(obj, name)
    undo_log.append(lambda: setattr(obj, name, prev))


def _gen9_journal_install_method(
    obj: Any, attr: str, func: Any, *, orig_alias: str | None = None, undo_log: list[Any]
) -> _Gen9BoundMethod:
    d = getattr(obj, "__dict__", {})
    had_attr = attr in d
    prev_attr = d.get(attr)
    orig_callable = prev_attr if had_attr else _Gen9OrigMethodRef(obj, attr)
    bound = _Gen9BoundMethod(func, obj, orig_callable, True)
    setattr(obj, attr, bound)
    had_alias = bool(orig_alias and orig_alias in d)
    prev_alias = d.get(orig_alias) if orig_alias else None
    if orig_alias and not hasattr(obj, orig_alias):
        setattr(obj, orig_alias, orig_callable)

    def _undo() -> None:
        bound.active = False
        cur_d = getattr(obj, "__dict__", {})
        if cur_d.get(attr) is bound:
            if had_attr:
                setattr(obj, attr, prev_attr)
            else:
                delattr(obj, attr)
        if orig_alias:
            if had_alias:
                setattr(obj, orig_alias, prev_alias)
            elif cur_d.get(orig_alias) is orig_callable:
                delattr(obj, orig_alias)

    undo_log.append(_undo)
    return bound


def _gen9_journal_install_replicate_hook(obj: nn.Module, undo_log: list[Any]) -> None:
    d = getattr(obj, "__dict__", {})
    had_hs = "_gen9_wrap_replicate" in d
    prev_hs = d.get("_gen9_wrap_replicate")
    hs_tup = tuple(
        h for h in (prev_hs if isinstance(prev_hs, tuple) else ((prev_hs,) if prev_hs is not None else ()))
        if isinstance(h, _Gen9ReplicateBound)
    )
    cur = d.get("_replicate_for_data_parallel")
    if isinstance(cur, _Gen9ReplicateBound) and (cur._ref is None or cur._ref() is obj):
        prev_active = bool(cur.active)
        prev_root_ref = cur._root_ref
        cur.active = True
        cur._root_ref = weakref.ref(obj)
        new_hs = hs_tup if cur in hs_tup else (*hs_tup, cur)
        setattr(obj, "_gen9_wrap_replicate", new_hs)

        def _undo_existing() -> None:
            cur.active = prev_active
            cur._root_ref = prev_root_ref
            cur_d = getattr(obj, "__dict__", {})
            if had_hs:
                setattr(obj, "_gen9_wrap_replicate", prev_hs)
            elif cur_d.get("_gen9_wrap_replicate") is new_hs:
                delattr(obj, "_gen9_wrap_replicate")

        undo_log.append(_undo_existing)
        return
    saved_h_acts = [(h, bool(h.active)) for h in hs_tup if h._ref is None or h._ref() is obj]
    for h, _ in saved_h_acts:
        h.active = False
    had = "_replicate_for_data_parallel" in d
    orig_rep = cur if cur is not None else _Gen9OrigMethodRef(obj, "_replicate_for_data_parallel")
    rep_b = _Gen9ReplicateBound(obj, orig_rep, True, obj)
    new_hs = (*hs_tup, rep_b)
    setattr(obj, "_replicate_for_data_parallel", rep_b)
    setattr(obj, "_gen9_wrap_replicate", new_hs)

    def _undo() -> None:
        rep_b.active = False
        for h, p_a in saved_h_acts:
            h.active = p_a
        cur_d = getattr(obj, "__dict__", {})
        if cur_d.get("_replicate_for_data_parallel") is rep_b:
            if had:
                setattr(obj, "_replicate_for_data_parallel", cur)
            else:
                delattr(obj, "_replicate_for_data_parallel")
        if had_hs:
            setattr(obj, "_gen9_wrap_replicate", prev_hs)
        elif cur_d.get("_gen9_wrap_replicate") is new_hs:
            delattr(obj, "_gen9_wrap_replicate")

    undo_log.append(_undo)


def _gen9_journal_install_copy_hook(obj: nn.Module, undo_log: list[Any]) -> None:
    added_cls_cp = _gen9_register_custom_cls_copy(obj)
    if added_cls_cp:
        undo_log.append(lambda m_o=obj: _gen9_unregister_custom_cls_copy(m_o))
    d = getattr(obj, "__dict__", {})
    had_hs = "_gen9_wrap_reduce_ex" in d
    prev_hs = d.get("_gen9_wrap_reduce_ex")
    hs_tup = tuple(
        h for h in (prev_hs if isinstance(prev_hs, tuple) else ((prev_hs,) if prev_hs is not None else ()))
        if isinstance(h, _Gen9ReduceExBound)
    )
    cur = d.get("__reduce_ex__")
    if isinstance(cur, _Gen9ReduceExBound) and (cur._ref is None or cur._ref() is obj):
        prev_active = bool(cur.active)
        cur.active = True
        new_hs = hs_tup if cur in hs_tup else (*hs_tup, cur)
        setattr(obj, "_gen9_wrap_reduce_ex", new_hs)

        def _undo_existing() -> None:
            cur.active = prev_active
            cur_d = getattr(obj, "__dict__", {})
            if had_hs:
                setattr(obj, "_gen9_wrap_reduce_ex", prev_hs)
            elif cur_d.get("_gen9_wrap_reduce_ex") is new_hs:
                delattr(obj, "_gen9_wrap_reduce_ex")

        undo_log.append(_undo_existing)
        return
    saved_h_acts = [(h, bool(h.active)) for h in hs_tup if h._ref is None or h._ref() is obj]
    for h, _ in saved_h_acts:
        h.active = False
    had = "__reduce_ex__" in d
    rex_b = _Gen9ReduceExBound(obj, cur if had else None, True)
    new_hs = (*hs_tup, rex_b)
    setattr(obj, "__reduce_ex__", rex_b)
    setattr(obj, "_gen9_wrap_reduce_ex", new_hs)

    def _undo() -> None:
        rex_b.active = False
        for h, p_a in saved_h_acts:
            h.active = p_a
        cur_d = getattr(obj, "__dict__", {})
        if cur_d.get("__reduce_ex__") is rex_b:
            if had:
                setattr(obj, "__reduce_ex__", cur)
            else:
                delattr(obj, "__reduce_ex__")
        if had_hs:
            setattr(obj, "_gen9_wrap_reduce_ex", prev_hs)
        elif cur_d.get("_gen9_wrap_reduce_ex") is new_hs:
            delattr(obj, "_gen9_wrap_reduce_ex")

    undo_log.append(_undo)


def _gen9_cleanup_mlp_prio(mid: int) -> None:
    _GEN9_MLP_OWNER_MIN_M_STACK.pop(mid, None)
    for k_p in [k for k in _GEN9_MLP_ENTRY_PRIO if k[0] == mid]:
        _GEN9_MLP_ENTRY_PRIO.pop(k_p, None)


def _gen9_on_root_owner_gc(
    entries: list[tuple[weakref.ReferenceType[nn.Module], weakref.ReferenceType[nn.Module] | None, str, dict[str, Any] | None]],
) -> None:
    """When a patched root is GC'd without `unpatch()`, prune its config layer & re-apply surviving owner's config (#1857-5c)."""
    for item in list(entries):
        mod_ref, mlp_ref, role, _ = item if len(item) == 4 else (item[0], None, item[1], item[2])  # type: ignore[misc]
        m = mod_ref()
        if m is None:
            continue
        if role == "block" and isinstance(m, VOSHybridBlock) and getattr(m, "_gen9_q1_v2_patched", False):
            _gen9_apply_block_owner_cfg(m)
            mlp_m = (mlp_ref() if mlp_ref is not None else None) or _unwrap_gen9_module(getattr(m, "mlp", None))
            if isinstance(mlp_m, VOSMLP):
                _gen9_apply_mlp_owner_min_m(mlp_m)


_GEN9_PROVISIONAL_SELF_OWNER_IDS: dict[int, weakref.ReferenceType[nn.Module]] = {}


def _gen9_mark_provisional_self_owner(mod: nn.Module) -> None:
    mid = id(mod)
    _GEN9_PROVISIONAL_SELF_OWNER_IDS[mid] = weakref.ref(mod)
    weakref.finalize(mod, _GEN9_PROVISIONAL_SELF_OWNER_IDS.pop, mid, None)


def _gen9_pop_provisional_self_owner(mod: nn.Module) -> bool:
    r = _GEN9_PROVISIONAL_SELF_OWNER_IDS.get(id(mod))
    if r is not None and r() is mod:
        _GEN9_PROVISIONAL_SELF_OWNER_IDS.pop(id(mod), None)
        return True
    return False


def _gen9_snapshot_active_child_cfg(orig: nn.Module, role: str) -> dict[str, Any] | None:
    if role != "block" or not isinstance(orig, VOSHybridBlock):
        return None
    alive = [(rr, c) for (rr, c) in _GEN9_BLOCK_OWNER_CFG_STACK.get(id(orig), ()) if rr() is not None]
    if alive:
        cfg_cp = dict(alive[-1][1])
        cfg_cp.pop("prio", None)
        return cfg_cp
    return {
        "skip_kinds": tuple(getattr(orig, "_gen9_nvfp4_qkv_skip_kinds", ("A",))),
        "packed_shared": bool(getattr(orig, "_gen9_use_packed_shared_qkv_fwd", False)),
        "packed_asym": bool(getattr(orig, "_gen9_use_packed_asym_kv_fwd", False)),
        "patch_nvfp4_mlp": bool(getattr(orig, "_gen9_patch_nvfp4_mlp_fast", True)),
        "patch_mxfp8": bool(getattr(orig, "_gen9_patch_mxfp8_v2", True)),
        "min_m": getattr(orig, "_gen9_set_nvfp4_qkv_min_m", None),
    }


def _gen9_collect_shared_owner_child_descendants(
    orig: nn.Module,
    memo: dict[int, Any] | None = None,
) -> list[tuple[nn.Module, nn.Module | None, str, dict[str, Any] | None]]:
    orig_owners = {id(ow) for r in _GEN9_MODULE_OWNERS.get(id(orig), ()) if (ow := r()) is not None}
    out: list[tuple[nn.Module, nn.Module | None, str, dict[str, Any] | None]] = []
    for sub in orig.modules():
        if sub is orig:
            continue
        ct = getattr(sub, "__dict__", {}).get("_gen9_child_ticket")
        if not isinstance(ct, _Gen9ChildTicket):
            continue
        shares_owner = (not orig_owners) or any(
            (ow := r()) is not None and id(ow) in orig_owners for r in _GEN9_MODULE_OWNERS.get(id(sub), ())
        )
        if not shares_owner:
            continue
        sub_mlp = _unwrap_gen9_module(getattr(sub, "mlp", None))
        sub_cfg = _gen9_snapshot_active_child_cfg(sub, ct.role)
        if memo is not None:
            new_sub = memo.get(id(sub))
            if new_sub is None:
                new_sub = copy.deepcopy(sub, memo)
            new_sub_mlp = None
            if isinstance(sub_mlp, VOSMLP):
                new_sub_mlp = memo.get(id(sub_mlp))
                if new_sub_mlp is None:
                    new_sub_mlp = copy.deepcopy(sub_mlp, memo)
            if isinstance(new_sub, nn.Module):
                out.append(
                    (
                        new_sub,
                        new_sub_mlp if isinstance(new_sub_mlp, VOSMLP) else None,
                        ct.role,
                        copy.deepcopy(sub_cfg, memo) if sub_cfg is not None else None,
                    )
                )
        else:
            out.append((sub, sub_mlp if isinstance(sub_mlp, VOSMLP) else None, ct.role, sub_cfg))
    return out


def _gen9_restore_provisional_child_ticket(
    new_obj: nn.Module | None,
    new_mlp: nn.Module | None,
    role: str,
    cfg: dict[str, Any] | None,
    skip_provisional: bool = False,
    desc_entries: list[tuple[nn.Module, nn.Module | None, str, dict[str, Any] | None]] | None = None,
) -> "_Gen9ChildTicket":
    if not isinstance(new_obj, nn.Module):
        return _Gen9ChildTicket(None, role)
    _gen9_register_custom_cls_copy(new_obj)
    if isinstance(new_mlp, VOSMLP):
        _gen9_register_custom_cls_copy(new_mlp)
    if (
        (not skip_provisional)
        and (not _gen9_has_live_module_owners(new_obj))
        and ("_gen9_root_ticket" not in getattr(new_obj, "__dict__", {}))
    ):
        _gen9_mark_provisional_self_owner(new_obj)
        entries_all: list[Any] = [(new_obj, new_mlp, role, cfg)]
        if desc_entries:
            entries_all.extend(desc_entries)
        rtkt = _gen9_register_root_ticket_ownership(new_obj, entries_all)
        setattr(new_obj, "_gen9_root_ticket", rtkt)
    return _Gen9ChildTicket(new_obj, role)


class _Gen9ChildTicket:
    """Zero-cycle weakref ticket on patched child modules so direct `copy.deepcopy(submod)` / `pickle.loads(pickle.dumps(submod))`
    preserves standalone ownership & block/`VOSMLP`/child-projection config stacks without duplicating owners on container copy/pickle (#1922-3, #1954-4)."""

    __slots__ = ("_ref", "role")

    def __init__(self, obj: nn.Module | None, role: str) -> None:
        self._ref = weakref.ref(obj) if obj is not None else None
        self.role = str(role)

    def __deepcopy__(self, memo: dict[int, Any]) -> "_Gen9ChildTicket":
        orig = self._ref() if self._ref is not None else None
        if orig is None:
            res = _Gen9ChildTicket(None, self.role)
            memo[id(self)] = res
            return res
        new_obj = memo.get(id(orig))
        if new_obj is None:
            new_obj = copy.deepcopy(orig, memo)
        has_copied_owner = ("_gen9_root_ticket" in getattr(orig, "__dict__", {})) or any(
            (ow := r()) is not None and id(ow) in memo for r in _GEN9_MODULE_OWNERS.get(id(orig), ())
        )
        mlp_m = _unwrap_gen9_module(getattr(orig, "mlp", None))
        new_mlp: nn.Module | None = None
        if isinstance(mlp_m, VOSMLP):
            new_mlp = memo.get(id(mlp_m))
            if new_mlp is None:
                new_mlp = copy.deepcopy(mlp_m, memo)
        cfg = _gen9_snapshot_active_child_cfg(orig, self.role) if not has_copied_owner else None
        desc_e = _gen9_collect_shared_owner_child_descendants(orig, memo=memo) if not has_copied_owner else None
        res = _gen9_restore_provisional_child_ticket(
            new_obj if isinstance(new_obj, nn.Module) else None,
            new_mlp,
            self.role,
            copy.deepcopy(cfg, memo) if cfg is not None else None,
            skip_provisional=has_copied_owner,
            desc_entries=desc_e,
        )
        memo[id(self)] = res
        return res

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        orig = self._ref() if self._ref is not None else None
        has_own_rtkt = bool(orig is not None and "_gen9_root_ticket" in getattr(orig, "__dict__", {}))
        mlp_m = _unwrap_gen9_module(getattr(orig, "mlp", None)) if orig is not None else None
        cfg = _gen9_snapshot_active_child_cfg(orig, self.role) if (orig is not None and not has_own_rtkt) else None
        desc_e = _gen9_collect_shared_owner_child_descendants(orig, memo=None) if (orig is not None and not has_own_rtkt) else None
        return (
            _gen9_restore_provisional_child_ticket,
            (orig, mlp_m if isinstance(mlp_m, VOSMLP) else None, self.role, cfg, has_own_rtkt, desc_e),
        )


def _gen9_register_root_ticket_ownership(
    root: nn.Module,
    entries_strong: list[Any],
    *,
    _from_provisional: bool = False,
) -> "_Gen9RootTicket":
    tkt = _Gen9RootTicket(root)
    for item in entries_strong:
        if len(item) == 4:
            orig, mlp_hint, role, cfg = item
        else:
            orig, role, cfg = item
            mlp_hint = None
        if not isinstance(orig, nn.Module):
            continue
        _gen9_register_custom_cls_copy(orig)
        if (not _from_provisional) and (root is not orig) and _gen9_pop_provisional_self_owner(orig):
            old_rtkt = getattr(orig, "__dict__", {}).get("_gen9_root_ticket")
            if isinstance(old_rtkt, _Gen9RootTicket):
                for sub_item in list(old_rtkt._entries):
                    sub_m = sub_item[0]()
                    if sub_m is not None:
                        _gen9_remove_module_owner_is_empty(sub_m, orig)
                delattr(orig, "_gen9_root_ticket")
            else:
                _gen9_remove_module_owner_is_empty(orig, orig)
            if isinstance(orig, VOSHybridBlock):
                prev_bs = _GEN9_BLOCK_OWNER_CFG_STACK.get(id(orig), ())
                _gen9_set_block_owner_cfg_stack(orig, [(rr, c) for (rr, c) in prev_bs if (m := rr()) is not None and m is not orig])
                mlp_prv = mlp_hint if isinstance(mlp_hint, VOSMLP) else _unwrap_gen9_module(getattr(orig, "mlp", None))
                if isinstance(mlp_prv, VOSMLP):
                    prev_ms = _GEN9_MLP_OWNER_MIN_M_STACK.get(id(mlp_prv), ())
                    _gen9_set_mlp_owner_min_m_stack(
                        mlp_prv,
                        [(br, rr, mm) for (br, rr, mm) in prev_ms if br() is not None and rr() is not None and not (br() is orig and rr() is orig)],
                    )
                    _GEN9_MLP_ENTRY_PRIO.pop((id(mlp_prv), id(orig), id(orig)), None)
        _gen9_add_module_owner(orig, root)
        mlp_c: nn.Module | None = None
        if role == "block" and isinstance(orig, VOSHybridBlock) and cfg is not None:
            cfg_d = dict(cfg)
            if "prio" not in cfg_d:
                cfg_d["prio"] = _gen9_alloc_cfg_prio()
            else:
                _gen9_note_restored_prio(int(cfg_d["prio"]))
            prio_val = int(cfg_d["prio"])
            prev_b = [
                (rr, c) for (rr, c) in _GEN9_BLOCK_OWNER_CFG_STACK.get(id(orig), ()) if (m := rr()) is not None and m is not root
            ]
            next_b = prev_b + [(weakref.ref(root), cfg_d)]
            next_b.sort(key=lambda pair: int(pair[1].get("prio", 0)))
            _gen9_set_block_owner_cfg_stack(orig, next_b)
            _gen9_apply_block_owner_cfg(orig)
            # #1880-2: During `copy.deepcopy(blk)` / `pickle.loads`, `orig.__dict__` may still be `{}` when
            # `_Gen9RootTicket` reconstructs; use explicit `mlp_hint` so `mlp_c` ownership + `min_m` stack ALWAYS register!
            mlp_c = mlp_hint if isinstance(mlp_hint, VOSMLP) else _unwrap_gen9_module(getattr(orig, "mlp", None))
            if isinstance(mlp_c, VOSMLP):
                _gen9_register_custom_cls_copy(mlp_c)
                _gen9_add_module_owner(mlp_c, orig)
                _GEN9_MLP_ENTRY_PRIO[(id(mlp_c), id(orig), id(root))] = prio_val
                prev_m = [
                    (br, rr, mm)
                    for (br, rr, mm) in _GEN9_MLP_OWNER_MIN_M_STACK.get(id(mlp_c), ())
                    if br() is not None and rr() is not None and not (br() is orig and rr() is root)
                ]
                next_m = prev_m + [(weakref.ref(orig), weakref.ref(root), cfg_d.get("min_m"))]
                next_m.sort(
                    key=lambda tri: _GEN9_MLP_ENTRY_PRIO.get(
                        (id(mlp_c), id(tri[0]()), id(tri[1]())), 0
                    )
                )
                _gen9_set_mlp_owner_min_m_stack(mlp_c, next_m)
                _gen9_apply_mlp_owner_min_m(mlp_c)
            cfg = cfg_d
        tkt.upsert(orig, role, cfg, mlp_orig=mlp_c if isinstance(mlp_c, VOSMLP) else None)
    return tkt


class _Gen9RootTicket:
    """Zero-cycle weakref ticket on `root_owner._gen9_root_ticket` that preserves shared multi-root ownership, `VOSMLP`
    child ownership, and chronological config stack order across `copy.deepcopy` & `pickle` (#1857-5c,5f, #1880-2, #1884-6b)."""

    __slots__ = ("_root_ref", "_entries")

    def __init__(self, root: nn.Module | None) -> None:
        self._root_ref = weakref.ref(root) if root is not None else None
        self._entries: list[
            tuple[weakref.ReferenceType[nn.Module], weakref.ReferenceType[nn.Module] | None, str, dict[str, Any] | None]
        ] = []
        if root is not None:
            weakref.finalize(root, _gen9_on_root_owner_gc, self._entries)

    def upsert(
        self,
        orig: nn.Module,
        role: str,
        cfg: dict[str, Any] | None,
        *,
        mlp_orig: nn.Module | None = None,
    ) -> None:
        eff_mlp = mlp_orig if isinstance(mlp_orig, VOSMLP) else _unwrap_gen9_module(getattr(orig, "mlp", None))
        mlp_ref = weakref.ref(eff_mlp) if isinstance(eff_mlp, VOSMLP) else None
        self._entries[:] = [(mr, mlr, rl, c) for (mr, mlr, rl, c) in self._entries if (m := mr()) is not None and m is not orig]
        self._entries.append((weakref.ref(orig), mlp_ref, str(role), dict(cfg) if cfg is not None else None))

    def remove(self, orig: nn.Module) -> None:
        self._entries[:] = [(mr, mlr, rl, c) for (mr, mlr, rl, c) in self._entries if (m := mr()) is not None and m is not orig]

    def __deepcopy__(self, memo: dict[int, Any]) -> "_Gen9RootTicket":
        root = self._root_ref() if self._root_ref is not None else None
        new_root = memo.get(id(root)) if root is not None else None
        if new_root is None and root is not None:
            new_root = copy.deepcopy(root, memo)
        strong_cp: list[tuple[nn.Module, nn.Module | None, str, dict[str, Any] | None]] = []
        for mr, mlr, rl, c in list(self._entries):
            orig = mr()
            if orig is None:
                continue
            new_orig = memo.get(id(orig))
            if new_orig is None:
                new_orig = copy.deepcopy(orig, memo)
            mlp_m = mlr() if mlr is not None else None
            new_mlp: nn.Module | None = None
            if mlp_m is not None:
                new_mlp = memo.get(id(mlp_m))
                if new_mlp is None:
                    new_mlp = copy.deepcopy(mlp_m, memo)
            strong_cp.append((new_orig, new_mlp, rl, copy.deepcopy(c, memo) if c is not None else None))
        res = _gen9_register_root_ticket_ownership(new_root, strong_cp) if isinstance(new_root, nn.Module) else _Gen9RootTicket(None)
        memo[id(self)] = res
        return res

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        root = self._root_ref() if self._root_ref is not None else None
        strong = [
            (m, mlr() if mlr is not None else None, rl, c)
            for (mr, mlr, rl, c) in self._entries
            if (m := mr()) is not None
        ]
        return (_gen9_register_root_ticket_ownership, (root, strong))


def _gen9_journal_add_owner(orig: nn.Module, owner: nn.Module, undo_log: list[Any]) -> None:
    oid = id(orig)
    prev_lst = _GEN9_MODULE_OWNERS.get(oid)
    snap_refs = list(prev_lst) if prev_lst is not None else None
    _gen9_add_module_owner(orig, owner)

    def _undo() -> None:
        if snap_refs is None:
            _GEN9_MODULE_OWNERS.pop(oid, None)
        else:
            alive = [r for r in snap_refs if r() is not None]
            if alive:
                _GEN9_MODULE_OWNERS[oid] = alive
            else:
                _GEN9_MODULE_OWNERS.pop(oid, None)

    undo_log.append(_undo)


def _gen9_journal_release_disabled_feature(
    orig: nn.Module,
    root_owner: nn.Module,
    ticket: _Gen9RootTicket,
    undo_log: list[Any],
) -> None:
    """Release `root_owner`'s claim on `orig` when re-patching with `patch_mxfp8_v2=False` / `patch_fp8_linears=False`,
    restoring `orig` if unowned while supporting full rollback (including live unowned replicas) on later exception (#1857-5e, #1825-4a, #1880-P2-1)."""
    oid = id(orig)
    prev_owners = list(_GEN9_MODULE_OWNERS.get(oid, ()))
    prev_tkt = list(ticket._entries)
    tracked_keys = (
        "_gen9_fa3d_wo_patched",
        "_gen9_wrap_fa3d_run_out_proj",
        "_run_out_proj",
        "_orig_gen9_fa3d_run_out_proj",
        "_gen9_fp8_linear_patched",
        "_gen9_wrap_fp8_linear_forward",
        "forward",
        "_orig_gen9_fp8_linear_forward",
        "_replicate_for_data_parallel",
        "_gen9_wrap_replicate",
        "__reduce_ex__",
        "_gen9_wrap_reduce_ex",
        "_gen9_child_ticket",
        "_buffers",
    )
    ticket.remove(orig)
    will_unpatch = _gen9_remove_module_owner_is_empty(orig, root_owner)
    tgt_snaps: list[tuple[nn.Module, dict[str, Any], list[tuple[Any, bool]], bool]] = []
    rep_bounds_snap: dict[int, list[weakref.ReferenceType[nn.Module]]] = {}
    if will_unpatch:
        live_reps = _gen9_peek_live_unowned_replicas(oid)
        for tid in (oid, *(id(r) for r in live_reps)):
            if tid in _GEN9_REPLICA_BOUNDS_BY_ID:
                rep_bounds_snap[tid] = list(_GEN9_REPLICA_BOUNDS_BY_ID[tid])
        for tgt in (orig, *live_reps):
            td = getattr(tgt, "__dict__", {})
            s_d = {k: td[k] for k in tracked_keys if k in td}
            p_acts: list[tuple[Any, bool]] = []
            for v in s_d.values():
                for sub_v in (v if isinstance(v, tuple) else (v,)):
                    if hasattr(sub_v, "active"):
                        p_acts.append((sub_v, bool(sub_v.active)))
            cls_meta = _GEN9_CUSTOM_COPY_META_BY_CLS.get(type(tgt))
            r_ccp = cls_meta[3].get(id(tgt)) if cls_meta is not None else None
            had_ccp = bool(r_ccp is not None and r_ccp() is tgt)
            tgt_snaps.append((tgt, s_d, p_acts, had_ccp))
        _gen9_unpatch_single_module(orig, root_owner=root_owner)

    def _undo() -> None:
        for tgt, s_d, p_acts, had_ccp in tgt_snaps:
            cur_d = getattr(tgt, "__dict__", {})
            for k in tracked_keys:
                if k in s_d:
                    cur_d[k] = s_d[k]
                else:
                    cur_d.pop(k, None)
            for v_obj, p_act in p_acts:
                v_obj.active = p_act
            if had_ccp:
                _gen9_register_custom_cls_copy(tgt)
        for tid, b_lst in rep_bounds_snap.items():
            alive_b = [r for r in b_lst if r() is not None]
            if alive_b:
                _GEN9_REPLICA_BOUNDS_BY_ID[tid] = alive_b
        alive_o = [r for r in prev_owners if r() is not None]
        if alive_o:
            _GEN9_MODULE_OWNERS[oid] = alive_o
        else:
            _GEN9_MODULE_OWNERS.pop(oid, None)
        ticket._entries[:] = prev_tkt

    undo_log.append(_undo)


def _gen9_set_block_owner_cfg_stack(
    blk: VOSHybridBlock,
    entries: list[tuple[weakref.ReferenceType[nn.Module], dict[str, Any]]],
) -> None:
    bid = id(blk)
    if not entries:
        _GEN9_BLOCK_OWNER_CFG_STACK.pop(bid, None)
        return
    if bid not in _GEN9_BLOCK_OWNER_CFG_STACK:
        weakref.finalize(blk, _GEN9_BLOCK_OWNER_CFG_STACK.pop, bid, None)
    _GEN9_BLOCK_OWNER_CFG_STACK[bid] = entries


def _gen9_set_mlp_owner_min_m_stack(
    mlp: VOSMLP,
    entries: list[tuple[weakref.ReferenceType[nn.Module], weakref.ReferenceType[nn.Module], int | None]],
) -> None:
    mid = id(mlp)
    if not entries:
        _gen9_cleanup_mlp_prio(mid)
        return
    if mid not in _GEN9_MLP_OWNER_MIN_M_STACK:
        weakref.finalize(mlp, _gen9_cleanup_mlp_prio, mid)
    _GEN9_MLP_OWNER_MIN_M_STACK[mid] = entries


def _gen9_apply_mlp_min_m_to_target(mt: VOSMLP, top_mm: int | None) -> None:
    if not hasattr(mt, "_nvfp4_min_m"):
        return
    if top_mm is not None:
        if not hasattr(mt, "_orig_gen9_nvfp4_min_m"):
            mt._orig_gen9_nvfp4_min_m = int(getattr(mt, "_nvfp4_min_m"))  # type: ignore[attr-defined]
        mt._nvfp4_min_m = int(top_mm)  # type: ignore[attr-defined]
        mt._gen9_set_nvfp4_min_m = int(top_mm)  # type: ignore[attr-defined]
    else:
        if hasattr(mt, "_orig_gen9_nvfp4_min_m"):
            if getattr(mt, "_nvfp4_min_m", None) == getattr(mt, "_gen9_set_nvfp4_min_m", None):
                mt._nvfp4_min_m = int(getattr(mt, "_orig_gen9_nvfp4_min_m"))  # type: ignore[attr-defined]
        if hasattr(mt, "_gen9_set_nvfp4_min_m"):
            delattr(mt, "_gen9_set_nvfp4_min_m")


def _gen9_peek_live_unowned_replicas(root_id: int) -> list[nn.Module]:
    out: list[nn.Module] = []
    q: list[int] = [root_id]
    seen_ids: set[int] = {root_id}
    while q:
        cid = q.pop()
        for r in _GEN9_REPLICA_BOUNDS_BY_ID.get(cid, ()):
            m = r()
            if m is not None and id(m) not in seen_ids and not _gen9_has_live_module_owners(m):
                seen_ids.add(id(m))
                out.append(m)
                q.append(id(m))
    return out


def _gen9_apply_mlp_owner_min_m(mlp: VOSMLP) -> None:
    stack = _GEN9_MLP_OWNER_MIN_M_STACK.get(id(mlp), [])
    alive = [(br, rr, mm) for (br, rr, mm) in stack if br() is not None and rr() is not None]
    _gen9_set_mlp_owner_min_m_stack(mlp, alive)
    if not alive or not hasattr(mlp, "_nvfp4_min_m"):
        return
    top_mm = alive[-1][2]
    _gen9_apply_mlp_min_m_to_target(mlp, top_mm)
    for rep_m in _gen9_peek_live_unowned_replicas(id(mlp)):
        if isinstance(rep_m, VOSMLP):
            _gen9_apply_mlp_min_m_to_target(rep_m, top_mm)


def _gen9_apply_block_owner_cfg(blk: VOSHybridBlock) -> None:
    stack = _GEN9_BLOCK_OWNER_CFG_STACK.get(id(blk), [])
    alive = [(rr, cfg) for (rr, cfg) in stack if rr() is not None]
    _gen9_set_block_owner_cfg_stack(blk, alive)
    if not alive:
        return
    cfg = alive[-1][1]
    blk._gen9_nvfp4_qkv_skip_kinds = cfg["skip_kinds"]  # type: ignore[attr-defined]
    blk._gen9_use_packed_shared_qkv_fwd = cfg["packed_shared"]  # type: ignore[attr-defined]
    blk._gen9_use_packed_asym_kv_fwd = cfg["packed_asym"]  # type: ignore[attr-defined]
    blk._gen9_patch_nvfp4_mlp_fast = cfg["patch_nvfp4_mlp"]  # type: ignore[attr-defined]
    blk._gen9_patch_mxfp8_v2 = cfg["patch_mxfp8"]  # type: ignore[attr-defined]
    if hasattr(blk, "_nvfp4_qkv_min_m"):
        top_mm = cfg["min_m"]
        if top_mm is not None:
            blk._nvfp4_qkv_min_m = int(top_mm)  # type: ignore[attr-defined]
            blk._gen9_set_nvfp4_qkv_min_m = int(top_mm)  # type: ignore[attr-defined]
        else:
            if hasattr(blk, "_orig_gen9_nvfp4_qkv_min_m"):
                if getattr(blk, "_nvfp4_qkv_min_m", None) == getattr(blk, "_gen9_set_nvfp4_qkv_min_m", None):
                    blk._nvfp4_qkv_min_m = int(getattr(blk, "_orig_gen9_nvfp4_qkv_min_m"))  # type: ignore[attr-defined]
            if hasattr(blk, "_gen9_set_nvfp4_qkv_min_m"):
                delattr(blk, "_gen9_set_nvfp4_qkv_min_m")


def _gen9_collect_transitive_replicas(root_id: int) -> list[nn.Module]:
    """Pop `_GEN9_REPLICA_BOUNDS_BY_ID` transitively across unowned replicas, stopping at independently patched
    descendants (`rep1` after `patch(rep1)`) so `unpatch(orig)` NEVER disarms `rep1` or `rep1`'s replicas (#1830-3, #1857-5a)."""
    replicas: list[nn.Module] = []
    q_ids: list[int] = [root_id]
    seen_ids: set[int] = {root_id}
    while q_ids:
        cid = q_ids.pop()
        kept_owned: list[weakref.ReferenceType[nn.Module]] = []
        for r in _GEN9_REPLICA_BOUNDS_BY_ID.pop(cid, ()):
            m = r()
            if m is None:
                continue
            if _gen9_has_live_module_owners(m):
                kept_owned.append(r)
                continue
            if id(m) not in seen_ids:
                seen_ids.add(id(m))
                replicas.append(m)
                q_ids.append(id(m))
        if kept_owned:
            _GEN9_REPLICA_BOUNDS_BY_ID[cid] = kept_owned
    return replicas


def _gen9_has_live_module_owners(mod: nn.Module) -> bool:
    return any(r() is not None for r in _GEN9_MODULE_OWNERS.get(id(mod), ()))


def _gen9_has_live_or_source_owners(mod: nn.Module) -> bool:
    """True if `mod` OR any ancestor source module in `_GEN9_REPLICA_SRC_BY_ID` still has live owners (#1857-5b)."""
    cur: nn.Module | None = mod
    seen_s: set[int] = set()
    while cur is not None and id(cur) not in seen_s:
        seen_s.add(id(cur))
        if _gen9_has_live_module_owners(cur):
            return True
        sref = _GEN9_REPLICA_SRC_BY_ID.get(id(cur))
        cur = sref() if sref is not None else None
    return False


def _gen9_unpatch_mlp_if_unowned(mlp: VOSMLP, blk: VOSHybridBlock, root_owner: nn.Module | None) -> None:
    prev_st = list(_GEN9_MLP_OWNER_MIN_M_STACK.get(id(mlp), ()))
    if prev_st:
        next_st = [
            (br, rr, mm)
            for (br, rr, mm) in prev_st
            if br() is not None
            and rr() is not None
            and not (br() is blk and (root_owner is None or rr() is root_owner))
        ]
        _gen9_set_mlp_owner_min_m_stack(mlp, next_st)
    still_has_blk_entries = any(
        br() is blk and rr() is not None for (br, rr, _) in _GEN9_MLP_OWNER_MIN_M_STACK.get(id(mlp), ())
    )
    if still_has_blk_entries:
        _gen9_apply_mlp_owner_min_m(mlp)
        return
    if not _gen9_remove_module_owner_is_empty(mlp, blk):
        _gen9_apply_mlp_owner_min_m(mlp)
        return
    _GEN9_MLP_OWNER_MIN_M_STACK.pop(id(mlp), None)
    mlp_reps = _gen9_collect_transitive_replicas(id(mlp))
    for mt in (mlp, *mlp_reps):
        if mt is not mlp and _gen9_has_live_module_owners(mt):
            continue
        _gen9_restore_replicate_hook(mt)
        _gen9_restore_copy_hook(mt)
        mt_bufs = getattr(mt, "__dict__", {}).get("_buffers")
        if isinstance(mt_bufs, _Gen9ReplicaBufferDict):
            mt.__dict__["_buffers"] = collections.OrderedDict(mt_bufs)
        if hasattr(mt, "_orig_gen9_nvfp4_min_m"):
            if getattr(mt, "_nvfp4_min_m", None) == getattr(mt, "_gen9_set_nvfp4_min_m", None):
                mt._nvfp4_min_m = getattr(mt, "_orig_gen9_nvfp4_min_m")  # type: ignore[attr-defined]
            delattr(mt, "_orig_gen9_nvfp4_min_m")
        if hasattr(mt, "_gen9_set_nvfp4_min_m"):
            delattr(mt, "_gen9_set_nvfp4_min_m")


def _gen9_unpatch_single_module(orig: nn.Module, *, root_owner: nn.Module | None = None) -> tuple[int, int, int]:
    """Restore a single unowned module AND transitively disarm all live unowned `DataParallel` / shallow replicas
    (#1733-6, #1741-3, #1825-4b, #1830-3, #1857-5a,5b,5d, #1858-3)."""
    b_r = f_r = l_r = 0
    _GEN9_BLOCK_OWNER_CFG_STACK.pop(id(orig), None)
    replicas = _gen9_collect_transitive_replicas(id(orig))

    for tgt in (orig, *replicas):
        is_src = tgt is orig
        if (not is_src) and _gen9_has_live_module_owners(tgt):
            continue
        tgt_bufs = getattr(tgt, "__dict__", {}).get("_buffers")
        if isinstance(tgt_bufs, _Gen9ReplicaBufferDict):
            tgt.__dict__["_buffers"] = collections.OrderedDict(tgt_bufs)

        if getattr(tgt, "_gen9_q1_v2_patched", False):
            _gen9_restore_method(
                tgt, "_apply_norm2_mlp_pair", getattr(tgt, "_gen9_wrap_apply_norm2_mlp_pair", None),
                orig_alias="_orig_gen9_apply_norm2_mlp_pair",
            )
            _gen9_restore_method(
                tgt, "_run_norm1_qkv_pending", getattr(tgt, "_gen9_wrap_run_norm1_qkv_pending", None),
                orig_alias="_orig_gen9_run_norm1_qkv_pending",
            )
            _gen9_restore_method(
                tgt, "_make_q1_wo_fn", getattr(tgt, "_gen9_wrap_make_q1_wo_fn", None),
                orig_alias="_orig_gen9_make_q1_wo_fn",
            )
            _gen9_restore_method(
                tgt, "_make_q1_bhld_wo_fn", getattr(tgt, "_gen9_wrap_make_q1_bhld_wo_fn", None),
                orig_alias="_orig_gen9_make_q1_bhld_wo_fn",
            )
            if hasattr(tgt, "_gen9_wrap_forward_fa_asym_topk"):
                _gen9_restore_method(
                    tgt, "_forward_fa_asym_topk", getattr(tgt, "_gen9_wrap_forward_fa_asym_topk", None),
                    orig_alias="_orig_gen9_forward_fa_asym_topk",
                )
            _gen9_restore_replicate_hook(tgt)
            _gen9_restore_copy_hook(tgt)
            mlp = _unwrap_gen9_module(getattr(tgt, "mlp", None))
            if isinstance(mlp, VOSMLP):
                if is_src:
                    _gen9_unpatch_mlp_if_unowned(mlp, orig, root_owner)  # type: ignore[arg-type]
                elif not _gen9_has_live_or_source_owners(mlp):
                    _gen9_restore_replicate_hook(mlp)
                    _gen9_restore_copy_hook(mlp)
                    m_bufs = getattr(mlp, "__dict__", {}).get("_buffers")
                    if isinstance(m_bufs, _Gen9ReplicaBufferDict):
                        mlp.__dict__["_buffers"] = collections.OrderedDict(m_bufs)
                    if hasattr(mlp, "_orig_gen9_nvfp4_min_m"):
                        if getattr(mlp, "_nvfp4_min_m", None) == getattr(mlp, "_gen9_set_nvfp4_min_m", None):
                            mlp._nvfp4_min_m = getattr(mlp, "_orig_gen9_nvfp4_min_m")  # type: ignore[attr-defined]
                        delattr(mlp, "_orig_gen9_nvfp4_min_m")
                    if hasattr(mlp, "_gen9_set_nvfp4_min_m"):
                        delattr(mlp, "_gen9_set_nvfp4_min_m")
            if hasattr(tgt, "_orig_gen9_nvfp4_qkv_min_m"):
                if getattr(tgt, "_nvfp4_qkv_min_m", None) == getattr(tgt, "_gen9_set_nvfp4_qkv_min_m", None):
                    tgt._nvfp4_qkv_min_m = getattr(tgt, "_orig_gen9_nvfp4_qkv_min_m")  # type: ignore[attr-defined]
                delattr(tgt, "_orig_gen9_nvfp4_qkv_min_m")
            if hasattr(tgt, "_gen9_set_nvfp4_qkv_min_m"):
                delattr(tgt, "_gen9_set_nvfp4_qkv_min_m")
            for attr in (
                "_gen9_wrap_apply_norm2_mlp_pair",
                "_gen9_wrap_run_norm1_qkv_pending",
                "_gen9_wrap_make_q1_wo_fn",
                "_gen9_wrap_make_q1_bhld_wo_fn",
                "_gen9_wrap_forward_fa_asym_topk",
                "_gen9_q1_v2_patched",
                "_gen9_nvfp4_qkv_skip_kinds",
                "_gen9_use_packed_shared_qkv_fwd",
                "_gen9_use_packed_asym_kv_fwd",
                "_gen9_patch_nvfp4_mlp_fast",
                "_gen9_patch_mxfp8_v2",
                "_gen9_child_ticket",
            ):
                if hasattr(tgt, attr):
                    delattr(tgt, attr)
            if is_src:
                b_r += 1

        if getattr(tgt, "_gen9_fa3d_wo_patched", False):
            _gen9_restore_method(
                tgt, "_run_out_proj", getattr(tgt, "_gen9_wrap_fa3d_run_out_proj", None),
                orig_alias="_orig_gen9_fa3d_run_out_proj",
            )
            _gen9_restore_replicate_hook(tgt)
            _gen9_restore_copy_hook(tgt)
            for attr_f in ("_gen9_wrap_fa3d_run_out_proj", "_gen9_child_ticket"):
                if hasattr(tgt, attr_f):
                    delattr(tgt, attr_f)
            delattr(tgt, "_gen9_fa3d_wo_patched")
            if is_src:
                f_r += 1

        if getattr(tgt, "_gen9_fp8_linear_patched", False):
            _gen9_restore_method(
                tgt, "forward", getattr(tgt, "_gen9_wrap_fp8_linear_forward", None),
                orig_alias="_orig_gen9_fp8_linear_forward",
            )
            _gen9_restore_replicate_hook(tgt)
            _gen9_restore_copy_hook(tgt)
            for attr_l in ("_gen9_wrap_fp8_linear_forward", "_gen9_child_ticket"):
                if hasattr(tgt, attr_l):
                    delattr(tgt, attr_l)
            delattr(tgt, "_gen9_fp8_linear_patched")
            if is_src:
                l_r += 1

    return b_r, f_r, l_r


def patch_trunk_gen9_q1_v2(
    model: nn.Module,
    *,
    nvfp4_min_m: int | None = None,
    nvfp4_qkv_skip_kinds: tuple[str, ...] = ("A",),
    use_packed_shared_qkv_fwd: bool = False,
    use_packed_asym_kv_fwd: bool = False,
    patch_nvfp4_mlp_fast: bool = True,
    patch_mxfp8_v2: bool = True,
    patch_fp8_linears: bool = True,
) -> dict[str, int]:
    """Attach Gen 9A `B1 + B2 + C1` speedups cleanly to a live `1716a62` `VOSHybridBlock` model.

    - Preserves `wq/wk/wv` as separate `FP8Linear` weights for `NorOKLS(2048)`.
    - Optionally lowers `nvfp4_min_m` (e.g., `8000` for `256²` Stage-1 `M=8,192` unlock per `G9-K3`).
    - Defaults to `nvfp4_qkv_skip_kinds=("A",)` (**`Q1-v2 Hybrid`**: `H/G` NVFP4 + `A` packed MXFP8),
      which is both faster on GB300 (`-0.24 ms/blk` vs `Q-NV4`) and strictly higher precision on Attention Q.
      Pass `nvfp4_qkv_skip_kinds=()` to enable NVFP4 Q on `A` blocks as well.
    """
    _gen9_sanitize_sr_seed_caches()
    blocks_patched = 0
    fp8_linears_patched = 0
    fa3d_wo_patched = 0
    min_m_updated = 0
    skip_kinds_t = tuple(str(k) for k in nvfp4_qkv_skip_kinds)
    min_m_opt = int(nvfp4_min_m) if nvfp4_min_m is not None else None
    root_owner = _unwrap_gen9_module(model)

    seen: set[int] = set()
    undo_log: list[Any] = []
    root_d = getattr(root_owner, "__dict__", {})
    had_tkt = "_gen9_root_ticket" in root_d and isinstance(root_d.get("_gen9_root_ticket"), _Gen9RootTicket)
    if had_tkt:
        ticket: _Gen9RootTicket = root_d["_gen9_root_ticket"]
        prev_tkt_entries = list(ticket._entries)
        undo_log.append(lambda: ticket._entries.__setitem__(slice(None), prev_tkt_entries))
    else:
        ticket = _Gen9RootTicket(root_owner)
        setattr(root_owner, "_gen9_root_ticket", ticket)
        undo_log.append(
            lambda: delattr(root_owner, "_gen9_root_ticket")
            if getattr(root_owner, "__dict__", {}).get("_gen9_root_ticket") is ticket
            else None
        )

    try:
        for mod in _iter_gen9_modules_by_id(model):
            orig = _unwrap_gen9_module(mod)
            oid = id(orig)
            if oid in seen:
                continue
            seen.add(oid)

            if isinstance(orig, VOSHybridBlock) and hasattr(orig, "_run_norm1_qkv_pending"):
                mlp_orig = _unwrap_gen9_module(getattr(orig, "mlp", None))
                if not getattr(orig, "_gen9_q1_v2_patched", False):
                    w_m2 = _gen9_journal_install_method(
                        orig, "_apply_norm2_mlp_pair", _gen9_apply_norm2_mlp_pair,
                        orig_alias="_orig_gen9_apply_norm2_mlp_pair", undo_log=undo_log,
                    )
                    _gen9_journal_set_attr(orig, "_gen9_wrap_apply_norm2_mlp_pair", w_m2, undo_log)
                    w_q1 = _gen9_journal_install_method(
                        orig, "_run_norm1_qkv_pending", _gen9_run_norm1_qkv_pending,
                        orig_alias="_orig_gen9_run_norm1_qkv_pending", undo_log=undo_log,
                    )
                    _gen9_journal_set_attr(orig, "_gen9_wrap_run_norm1_qkv_pending", w_q1, undo_log)
                    w_wo = _gen9_journal_install_method(
                        orig, "_make_q1_wo_fn", _gen9_make_q1_wo_fn,
                        orig_alias="_orig_gen9_make_q1_wo_fn", undo_log=undo_log,
                    )
                    _gen9_journal_set_attr(orig, "_gen9_wrap_make_q1_wo_fn", w_wo, undo_log)
                    w_bwo = _gen9_journal_install_method(
                        orig, "_make_q1_bhld_wo_fn", _gen9_make_q1_bhld_wo_fn,
                        orig_alias="_orig_gen9_make_q1_bhld_wo_fn", undo_log=undo_log,
                    )
                    _gen9_journal_set_attr(orig, "_gen9_wrap_make_q1_bhld_wo_fn", w_bwo, undo_log)
                    if hasattr(orig, "_forward_fa_asym_topk"):
                        w_tk = _gen9_journal_install_method(
                            orig, "_forward_fa_asym_topk", _gen9_forward_fa_asym_topk,
                            orig_alias="_orig_gen9_forward_fa_asym_topk", undo_log=undo_log,
                        )
                        _gen9_journal_set_attr(orig, "_gen9_wrap_forward_fa_asym_topk", w_tk, undo_log)
                    _gen9_journal_set_attr(orig, "_gen9_q1_v2_patched", True, undo_log)
                if _gen9_pop_provisional_self_owner(orig):
                    undo_log.append(lambda m_o=orig: _gen9_mark_provisional_self_owner(m_o))
                if not isinstance(getattr(orig, "__dict__", {}).get("_gen9_child_ticket"), _Gen9ChildTicket):
                    _gen9_journal_set_attr(orig, "_gen9_child_ticket", _Gen9ChildTicket(orig, "block"), undo_log)
                _gen9_journal_install_replicate_hook(orig, undo_log)
                _gen9_journal_install_copy_hook(orig, undo_log)

                if hasattr(orig, "_nvfp4_qkv_min_m") and not hasattr(orig, "_orig_gen9_nvfp4_qkv_min_m"):
                    _gen9_journal_set_attr(orig, "_orig_gen9_nvfp4_qkv_min_m", int(getattr(orig, "_nvfp4_qkv_min_m")), undo_log)

                _gen9_journal_add_owner(orig, root_owner, undo_log)
                prev_cfg_st = list(_GEN9_BLOCK_OWNER_CFG_STACK.get(id(orig), ()))
                max_prev_p = max((int(c.get("prio", 0)) for (_, c) in prev_cfg_st), default=0)
                if isinstance(mlp_orig, VOSMLP):
                    mid_o = id(mlp_orig)
                    max_prev_p = max(
                        max_prev_p,
                        max((v for (m_i, _, _), v in _GEN9_MLP_ENTRY_PRIO.items() if m_i == mid_o), default=0),
                    )
                cfg_prio = _gen9_alloc_cfg_prio(max_prev_p)
                new_cfg_entry = {
                    "skip_kinds": skip_kinds_t,
                    "packed_shared": bool(use_packed_shared_qkv_fwd),
                    "packed_asym": bool(use_packed_asym_kv_fwd),
                    "patch_nvfp4_mlp": bool(patch_nvfp4_mlp_fast),
                    "patch_mxfp8": bool(patch_mxfp8_v2),
                    "min_m": min_m_opt,
                    "prio": cfg_prio,
                }
                ticket.upsert(orig, "block", new_cfg_entry, mlp_orig=mlp_orig if isinstance(mlp_orig, VOSMLP) else None)
                next_cfg_st = [
                    (rr, c) for (rr, c) in prev_cfg_st if (m := rr()) is not None and m is not root_owner
                ] + [(weakref.ref(root_owner), new_cfg_entry)]
                _gen9_set_block_owner_cfg_stack(orig, next_cfg_st)
                undo_log.append(lambda o=orig, p_st=prev_cfg_st: _gen9_set_block_owner_cfg_stack(o, p_st))

                # Snapshot block config & `min_m` attrs into `undo_log` before applying `new_cfg_entry`:
                for cfg_attr in (
                    "_gen9_nvfp4_qkv_skip_kinds",
                    "_gen9_use_packed_shared_qkv_fwd",
                    "_gen9_use_packed_asym_kv_fwd",
                    "_gen9_patch_nvfp4_mlp_fast",
                    "_gen9_patch_mxfp8_v2",
                ):
                    _gen9_journal_set_attr(orig, cfg_attr, getattr(orig, cfg_attr, None), undo_log)
                if hasattr(orig, "_nvfp4_qkv_min_m"):
                    _gen9_journal_set_attr(orig, "_nvfp4_qkv_min_m", int(getattr(orig, "_nvfp4_qkv_min_m")), undo_log)
                    if hasattr(orig, "_gen9_set_nvfp4_qkv_min_m"):
                        _gen9_journal_set_attr(orig, "_gen9_set_nvfp4_qkv_min_m", getattr(orig, "_gen9_set_nvfp4_qkv_min_m"), undo_log)
                    else:
                        undo_log.append(lambda o=orig: delattr(o, "_gen9_set_nvfp4_qkv_min_m") if hasattr(o, "_gen9_set_nvfp4_qkv_min_m") else None)
                    if min_m_opt is not None:
                        min_m_updated += 1
                _gen9_apply_block_owner_cfg(orig)

                if isinstance(mlp_orig, VOSMLP):
                    _gen9_journal_install_replicate_hook(mlp_orig, undo_log)
                    _gen9_journal_install_copy_hook(mlp_orig, undo_log)
                    _gen9_journal_add_owner(mlp_orig, orig, undo_log)
                    if hasattr(mlp_orig, "_nvfp4_min_m"):
                        if not hasattr(mlp_orig, "_orig_gen9_nvfp4_min_m"):
                            _gen9_journal_set_attr(mlp_orig, "_orig_gen9_nvfp4_min_m", int(getattr(mlp_orig, "_nvfp4_min_m")), undo_log)
                        _gen9_journal_set_attr(mlp_orig, "_nvfp4_min_m", int(getattr(mlp_orig, "_nvfp4_min_m")), undo_log)
                        if hasattr(mlp_orig, "_gen9_set_nvfp4_min_m"):
                            _gen9_journal_set_attr(mlp_orig, "_gen9_set_nvfp4_min_m", getattr(mlp_orig, "_gen9_set_nvfp4_min_m"), undo_log)
                        else:
                            undo_log.append(lambda m_o=mlp_orig: delattr(m_o, "_gen9_set_nvfp4_min_m") if hasattr(m_o, "_gen9_set_nvfp4_min_m") else None)
                        if min_m_opt is not None:
                            min_m_updated += 1
                    mlp_pk = (id(mlp_orig), id(orig), id(root_owner))
                    prev_mlp_prio = _GEN9_MLP_ENTRY_PRIO.get(mlp_pk)
                    _GEN9_MLP_ENTRY_PRIO[mlp_pk] = cfg_prio
                    undo_log.append(
                        lambda pk=mlp_pk, pp=prev_mlp_prio: (
                            _GEN9_MLP_ENTRY_PRIO.__setitem__(pk, pp) if pp is not None else _GEN9_MLP_ENTRY_PRIO.pop(pk, None)
                        )
                    )
                    prev_mlp_st = list(_GEN9_MLP_OWNER_MIN_M_STACK.get(id(mlp_orig), ()))
                    next_mlp_st = [
                        (br, rr, mm)
                        for (br, rr, mm) in prev_mlp_st
                        if br() is not None and rr() is not None and not (br() is orig and rr() is root_owner)
                    ] + [(weakref.ref(orig), weakref.ref(root_owner), min_m_opt)]
                    _gen9_set_mlp_owner_min_m_stack(mlp_orig, next_mlp_st)
                    undo_log.append(lambda m_o=mlp_orig, p_mst=prev_mlp_st: _gen9_set_mlp_owner_min_m_stack(m_o, p_mst))
                    _gen9_apply_mlp_owner_min_m(mlp_orig)

                blocks_patched += 1

            elif isinstance(orig, FlashAttention3D) and hasattr(orig, "_run_out_proj"):
                if patch_mxfp8_v2:
                    if not getattr(orig, "_gen9_fa3d_wo_patched", False):
                        w_fa = _gen9_journal_install_method(
                            orig, "_run_out_proj", _gen9_fa3d_run_out_proj,
                            orig_alias="_orig_gen9_fa3d_run_out_proj", undo_log=undo_log,
                        )
                        _gen9_journal_set_attr(orig, "_gen9_wrap_fa3d_run_out_proj", w_fa, undo_log)
                        _gen9_journal_set_attr(orig, "_gen9_fa3d_wo_patched", True, undo_log)
                    if _gen9_pop_provisional_self_owner(orig):
                        undo_log.append(lambda m_o=orig: _gen9_mark_provisional_self_owner(m_o))
                    if not isinstance(getattr(orig, "__dict__", {}).get("_gen9_child_ticket"), _Gen9ChildTicket):
                        _gen9_journal_set_attr(orig, "_gen9_child_ticket", _Gen9ChildTicket(orig, "fa3d"), undo_log)
                    _gen9_journal_install_replicate_hook(orig, undo_log)
                    _gen9_journal_install_copy_hook(orig, undo_log)
                    _gen9_journal_add_owner(orig, root_owner, undo_log)
                    ticket.upsert(orig, "fa3d", None)
                    fa3d_wo_patched += 1
                elif getattr(orig, "_gen9_fa3d_wo_patched", False):
                    _gen9_journal_release_disabled_feature(orig, root_owner, ticket, undo_log)

            elif isinstance(orig, FP8Linear):
                if patch_fp8_linears and patch_mxfp8_v2:
                    if not getattr(orig, "_gen9_fp8_linear_patched", False) and not _gen9_has_custom_forward(orig, FP8Linear):
                        w_lin = _gen9_journal_install_method(
                            orig, "forward", _gen9_fp8_linear_forward,
                            orig_alias="_orig_gen9_fp8_linear_forward", undo_log=undo_log,
                        )
                        _gen9_journal_set_attr(orig, "_gen9_wrap_fp8_linear_forward", w_lin, undo_log)
                        if _gen9_pop_provisional_self_owner(orig):
                            undo_log.append(lambda m_o=orig: _gen9_mark_provisional_self_owner(m_o))
                        if not isinstance(getattr(orig, "__dict__", {}).get("_gen9_child_ticket"), _Gen9ChildTicket):
                            _gen9_journal_set_attr(orig, "_gen9_child_ticket", _Gen9ChildTicket(orig, "linear"), undo_log)
                        _gen9_journal_install_replicate_hook(orig, undo_log)
                        _gen9_journal_install_copy_hook(orig, undo_log)
                        _gen9_journal_set_attr(orig, "_gen9_fp8_linear_patched", True, undo_log)
                        _gen9_journal_add_owner(orig, root_owner, undo_log)
                        ticket.upsert(orig, "linear", None)
                        fp8_linears_patched += 1
                    elif getattr(orig, "_gen9_fp8_linear_patched", False):
                        if _gen9_pop_provisional_self_owner(orig):
                            undo_log.append(lambda m_o=orig: _gen9_mark_provisional_self_owner(m_o))
                        if not isinstance(getattr(orig, "__dict__", {}).get("_gen9_child_ticket"), _Gen9ChildTicket):
                            _gen9_journal_set_attr(orig, "_gen9_child_ticket", _Gen9ChildTicket(orig, "linear"), undo_log)
                        _gen9_journal_install_replicate_hook(orig, undo_log)
                        _gen9_journal_install_copy_hook(orig, undo_log)
                        _gen9_journal_add_owner(orig, root_owner, undo_log)
                        ticket.upsert(orig, "linear", None)
                        fp8_linears_patched += 1
                elif getattr(orig, "_gen9_fp8_linear_patched", False):
                    _gen9_journal_release_disabled_feature(orig, root_owner, ticket, undo_log)
    except BaseException:
        for undo_fn in reversed(undo_log):
            undo_fn()
        raise

    if not ticket._entries and getattr(root_owner, "__dict__", {}).get("_gen9_root_ticket") is ticket:
        delattr(root_owner, "_gen9_root_ticket")

    return {
        "blocks_patched": blocks_patched,
        "fp8_linears_patched": fp8_linears_patched,
        "fa3d_wo_patched": fa3d_wo_patched,
        "min_m_updated": min_m_updated,
    }


def unpatch_trunk_gen9_q1_v2(model: nn.Module) -> dict[str, int]:
    """Restore all `VOSHybridBlock`, `FlashAttention3D`, and `FP8Linear` modules to exact pre-patch state
    without clobbering foreign wrappers installed after Gen9 or submodules/shared-MLPs still owned by another
    patched root (#1617-P2, #1672-6d, #1733-6, #1741-3, #1825-4a,4b, #1830-3, #1857-5, #1858-3)."""
    blocks_restored = 0
    fp8_linears_restored = 0
    fa3d_wo_restored = 0
    root_owner = _unwrap_gen9_module(model)
    if hasattr(root_owner, "_gen9_root_ticket"):
        delattr(root_owner, "_gen9_root_ticket")
    seen: set[int] = set()
    for mod in _iter_gen9_modules_by_id(model):
        orig = _unwrap_gen9_module(mod)
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        if not (
            getattr(orig, "_gen9_q1_v2_patched", False)
            or getattr(orig, "_gen9_fa3d_wo_patched", False)
            or getattr(orig, "_gen9_fp8_linear_patched", False)
        ):
            continue
        if not _gen9_remove_module_owner_is_empty(orig, root_owner):
            # Still owned by another active root -> pop `root_owner`'s config layer and re-apply remaining top owner's config!
            if isinstance(orig, VOSHybridBlock) and getattr(orig, "_gen9_q1_v2_patched", False):
                prev_b_st = _GEN9_BLOCK_OWNER_CFG_STACK.get(id(orig))
                if prev_b_st is not None:
                    _gen9_set_block_owner_cfg_stack(
                        orig,
                        [(rr, c) for (rr, c) in prev_b_st if (m := rr()) is not None and m is not root_owner],
                    )
                    _gen9_apply_block_owner_cfg(orig)
                mlp_sh = _unwrap_gen9_module(getattr(orig, "mlp", None))
                if isinstance(mlp_sh, VOSMLP):
                    _gen9_unpatch_mlp_if_unowned(mlp_sh, orig, root_owner)
            continue
        b_r, f_r, l_r = _gen9_unpatch_single_module(orig, root_owner=root_owner)
        blocks_restored += b_r
        fa3d_wo_restored += f_r
        fp8_linears_restored += l_r

    return {
        "blocks_restored": blocks_restored,
        "fp8_linears_restored": fp8_linears_restored,
        "fa3d_wo_restored": fa3d_wo_restored,
    }


__all__ = [
    "_mxfp8_scaled_mm_v2",
    "_mxfp8_wgrad_mm_v2",
    "_nvfp4_scaled_mm_v2",
    "_nvfp4_wgrad_mm_v2",
    "clear_gen9_kernel_cache",
    "gen9_add_rmsnorm_mxfp8_relu2_mlp",
    "gen9_add_rmsnorm_nvfp4_relu2_mlp",
    "gen9_bhld_out_proj_mxfp8",
    "gen9_mxfp8_linear",
    "gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8",
    "gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8",
    "gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4",
    "get_gen9_compiled_kernels",
    "patch_trunk_gen9_q1_v2",
    "unpatch_trunk_gen9_q1_v2",
]
