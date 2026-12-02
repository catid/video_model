"""Blackwell `sm_103` Fused Residual-Add Epilogues & Micro-Memset Eliminator (Priority 5b).

Targets Walnut `8x B300` CUPTI Roadmap Priority 5b (`#1267`):
  1. Eliminates `CUDAFunctor_add<c10::BFloat16>` (`5.36-5.44 ms/step`, `~8.26 GB` out = `~24.8 GB`
     HBM R+W @ `512^2 T=8 mbs=8`) across stem, ConvNeXt2D, trunk `S14` null-residual `norm1_qkv`,
     `GDN2` `x_pool + salience_proj`, and `DualPathS4PromptSkip` / `SobelBoundaryConvexUpsample2x`.
  2. Eliminates `~2.9+ GB/step` and `~130+` launches/step of redundant `cudaMemsetAsync`
     (`Memset (Device)`): `hyena_fftconv2d_v3_fwd` non-differentiable spectral caches (`2.22 GB`),
     `SliceBackward0` `t=0` stem/patch-embed memsets (`1.07 GB`), `add_rmsnorm` unused `dsum`
     (`268.7 MB`) + `_drstd`, `fused_gn_gelu` `_dmean/_drstd` (`32` launches), `AnchorCV2` /
     `MFBank` / `GDN2GluonCore` unmaterialized output grads, and `16B`-aligned step-batched NVFP4
     `amax_i32` / Gluon `dummy_i32` slabs (`~35+` 4-byte memsets -> `1`).

Strict lossless invariants:
  - `100%` original `nn.GroupNorm` (`17/17`), `0` new parameters or module buffers,
  - `1.0000x` `partition_vos_model` & ZeRO-1 parity, `has_blk_hooks == False`,
  - Exact `channels_last` DDP parameter `.grad.stride() == param.stride()` (`0` `reducer.cpp:337`),
  - Full `torch.compile(fullgraph=True)`, `FakeTensorMode`, `CUDAGraph`, and `copy.deepcopy` safety,
  - `0 B / 0 B` register spills and `SMEM <= 99 KiB` on `ptxas-blackwell --gpu-name=sm_103a`.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import copy
import copyreg
import inspect
import itertools
import math
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import types
from typing import Any, Callable, Iterator
import weakref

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


# Matches `second_opt.vos.fused_gn_gelu._DTYPE_TO_CODE` 1:1 on `{fp32: 0, bf16: 1, fp16: 2}`!
_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
    torch.float64: 3,
}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}

_AMP_ELIGIBLE_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16, torch.float32)

_GELU_NONE = 0
_GELU_EXACT = 1
_GELU_TANH = 2

_GB300_5B_AUTOCAST_LIB = torch.library.Library("gb300_5b", "IMPL")

_PATCHED_SCOPE = threading.local()
_MOD_PKG = torch.nn.modules.module


class _PatchedScopeGuard:
    __slots__ = ()

    def __enter__(self) -> None:
        _PATCHED_SCOPE.explicit_depth = int(getattr(_PATCHED_SCOPE, "explicit_depth", 0)) + 1
        _PATCHED_SCOPE.slab_reset_depth = int(getattr(_PATCHED_SCOPE, "slab_reset_depth", 0)) + 1
        cfg_stack = getattr(_PATCHED_SCOPE, "cfg_stack", None)
        if cfg_stack is None:
            cfg_stack = []
            _PATCHED_SCOPE.cfg_stack = cfg_stack
        cfg_stack.append((0, None, None))

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        d = int(getattr(_PATCHED_SCOPE, "explicit_depth", 1)) - 1
        _PATCHED_SCOPE.explicit_depth = d if d > 0 else 0
        sd = int(getattr(_PATCHED_SCOPE, "slab_reset_depth", 1)) - 1
        _PATCHED_SCOPE.slab_reset_depth = sd if sd > 0 else 0
        cfg_stack = getattr(_PATCHED_SCOPE, "cfg_stack", None)
        if cfg_stack:
            cfg_stack.pop()
        return False


_PATCHED_SCOPE_GUARD = _PatchedScopeGuard()


def _in_patched_scope() -> bool:
    return int(getattr(_PATCHED_SCOPE, "explicit_depth", 0)) > 0


def _in_slab_reset_scope() -> bool:
    return int(getattr(_PATCHED_SCOPE, "slab_reset_depth", 0)) > 0


def patched_execution_scope() -> _PatchedScopeGuard:
    """Zero-allocation thread-local execution scope entered explicitly by callers."""
    return _PATCHED_SCOPE_GUARD


def _resolve_direct_submodule_entry(mod: nn.Module) -> tuple[int, Any] | None:
    smap = _SUBMODULE_OWNERS.get(id(mod))
    if smap:
        live_entries: list[tuple[int, Any]] = []
        for rid, rref in list(smap.items()):
            if rref() is not None:
                rcfg = _ROOT_CONFIGS.get(rid)
                if rcfg is not None:
                    live_entries.append((rid, rcfg))
        if len(live_entries) == 1:
            return live_entries[0]
        if len(live_entries) > 1:
            merged = FusedResidMemsetConfig(
                enable_stem_patch_slice_add=any(c.enable_stem_patch_slice_add for _, c in live_entries),
                enable_convnext_epilogues=any(c.enable_convnext_epilogues for _, c in live_entries),
                enable_s14_null_resid_dsum=any(c.enable_s14_null_resid_dsum for _, c in live_entries),
                enable_gdn2_xpool_salience=any(c.enable_gdn2_xpool_salience for _, c in live_entries),
                enable_rmsnorm_zero_memset=any(c.enable_rmsnorm_zero_memset for _, c in live_entries),
                enable_decoder_epilogues=any(c.enable_decoder_epilogues for _, c in live_entries),
                enable_memset_eliminators=any(c.enable_memset_eliminators for _, c in live_entries),
                override_foreign_forwards=any(c.override_foreign_forwards for _, c in live_entries),
            )
            return (-1, merged)
    # Check replica/detached-copy's own snapshotted config BEFORE `replica_origin_id` (`#1919-6a`)!
    rep_cfg = mod.__dict__.get("_gb300_5b_replica_cfg", None)
    if rep_cfg is not None:
        return (-1, rep_cfg)
    if "_gb300_5b_replica_origin_id" in mod.__dict__:
        smap_orig = _SUBMODULE_OWNERS.get(int(mod.__dict__["_gb300_5b_replica_origin_id"]))
        if smap_orig:
            live_orig: list[tuple[int, Any]] = []
            for rid, rref in list(smap_orig.items()):
                if rref() is not None:
                    rcfg = _ROOT_CONFIGS.get(rid)
                    if rcfg is not None:
                        live_orig.append((rid, rcfg))
            if len(live_orig) == 1:
                return live_orig[0]
            if len(live_orig) > 1:
                merged_orig = FusedResidMemsetConfig(
                    enable_stem_patch_slice_add=any(c.enable_stem_patch_slice_add for _, c in live_orig),
                    enable_convnext_epilogues=any(c.enable_convnext_epilogues for _, c in live_orig),
                    enable_s14_null_resid_dsum=any(c.enable_s14_null_resid_dsum for _, c in live_orig),
                    enable_gdn2_xpool_salience=any(c.enable_gdn2_xpool_salience for _, c in live_orig),
                    enable_rmsnorm_zero_memset=any(c.enable_rmsnorm_zero_memset for _, c in live_orig),
                    enable_decoder_epilogues=any(c.enable_decoder_epilogues for _, c in live_orig),
                    enable_memset_eliminators=any(c.enable_memset_eliminators for _, c in live_orig),
                    override_foreign_forwards=any(c.override_foreign_forwards for _, c in live_orig),
                )
                return (-1, merged_orig)
    return None


@contextmanager
def _module_execution_scope(
    mod: nn.Module,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
) -> Iterator[None]:
    is_root = bool(mod.__dict__.get("_gb300_5b_is_root", False))
    root_cfg = mod.__dict__.get("_gb300_5b_root_cfg", None)
    did_slab = False
    cfg_stack: list[tuple[int, Any, Any]] | None = getattr(_PATCHED_SCOPE, "cfg_stack", None)
    pushed_cfg = False
    try:
        if is_root and int(getattr(_PATCHED_SCOPE, "slab_reset_depth", 0)) == 0:
            _reset_slab_for_root_call(mod, args, kwargs or {})
            _PATCHED_SCOPE.slab_reset_depth = 1
            did_slab = True
        if root_cfg is not None:
            if cfg_stack is None:
                cfg_stack = []
                _PATCHED_SCOPE.cfg_stack = cfg_stack
            origin_id = int(mod.__dict__.get("_gb300_5b_replica_origin_id", id(mod)))
            cfg_stack.append((origin_id, root_cfg, weakref.ref(mod)))
            pushed_cfg = True
        elif not cfg_stack or cfg_stack[-1][0] == 0:
            sub_entry = _resolve_direct_submodule_entry(mod)
            if sub_entry is not None:
                if cfg_stack is None:
                    cfg_stack = []
                    _PATCHED_SCOPE.cfg_stack = cfg_stack
                cfg_stack.append((sub_entry[0], sub_entry[1], weakref.ref(mod)))
                pushed_cfg = True
                if int(getattr(_PATCHED_SCOPE, "slab_reset_depth", 0)) == 0 and bool(
                    getattr(sub_entry[1], "enable_memset_eliminators", False)
                ):
                    _reset_slab_for_root_call(mod, args, kwargs or {})
                    _PATCHED_SCOPE.slab_reset_depth = 1
                    did_slab = True
        yield
    finally:
        if pushed_cfg and cfg_stack is not None:
            cfg_stack.pop()
        if did_slab:
            sd = int(getattr(_PATCHED_SCOPE, "slab_reset_depth", 1)) - 1
            _PATCHED_SCOPE.slab_reset_depth = sd if sd > 0 else 0


def _cuda_device_guard(dev: torch.device, *tensors: Any):
    if _is_fake_or_compiling(*tensors) or not torch.cuda.is_available() or dev.type != "cuda":
        return nullcontext()
    return torch.cuda.device(dev)


def _is_fake_tensor(t: Any) -> bool:
    if not isinstance(t, torch.Tensor):
        return False
    if t.is_meta:
        return True
    tp = type(t)
    if tp is torch.Tensor or tp is nn.Parameter:
        return False
    if tp.__name__ == "FakeTensor":
        return True
    return bool(torch._subclasses.fake_tensor.is_fake(t))


def _is_fake_or_compiling(*tensors: Any) -> bool:
    if torch.compiler.is_compiling():
        return True
    if torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is not None:
        return True
    for t in tensors:
        if t is not None and _is_fake_tensor(t):
            return True
    return False


def _can_use_fast_eager(*tensors: Any) -> bool:
    """True when standard C++ eager autograd can run directly without `CustomOpDef` boxing."""
    if (
        torch.compiler.is_compiling()
        or torch._C._len_torch_dispatch_stack() > 0
        or torch._C._len_torch_function_stack() > 0
        or torch._C._functorch.peek_interpreter_stack() is not None
    ):
        return False
    for t in tensors:
        if t is not None and (
            (type(t) is not torch.Tensor and type(t) is not nn.Parameter) or t.is_meta
        ):
            return False
    return True


def _any_requires_grad(*tensors: torch.Tensor | None) -> bool:
    if not torch.is_grad_enabled():
        return False
    for t in tensors:
        if t is not None and t.requires_grad:
            return True
    return False


def _call_without_autocast(dev_type: str, fn: Callable[..., Any], *args: Any) -> Any:
    if dev_type in ("cuda", "cpu") and torch.is_autocast_enabled(dev_type):
        torch.set_autocast_enabled(dev_type, False)
        try:
            return fn(*args)
        finally:
            torch.set_autocast_enabled(dev_type, True)
    return fn(*args)


def _rebind_autograd_fn_name(orig_name: str) -> Callable[[type], Any]:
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


def _make_fast_eager_autograd_fn(
    raw_fwd_fn: Callable[..., Any],
    setup_fn: Callable[..., Any],
    bwd_fn: Callable[..., Any],
    custom_op: Callable[..., Any] | None = None,
) -> Any:
    class _FastEagerOpFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, *args: Any) -> Any:
            dev_t = args[0].device.type if (args and isinstance(args[0], torch.Tensor)) else "cuda"
            out = _call_without_autocast(dev_t, raw_fwd_fn, *args)
            setup_fn(ctx, args, out)
            return out

        @staticmethod
        def backward(ctx: Any, *grad_outputs: Any) -> Any:
            return bwd_fn(ctx, *grad_outputs)

    class _FastEagerOpProxy:
        forward = staticmethod(_FastEagerOpFn.forward)
        backward = staticmethod(_FastEagerOpFn.backward)

        @staticmethod
        def apply(*args: Any) -> Any:
            if custom_op is not None and _is_fake_or_compiling(
                *(a for a in args if isinstance(a, torch.Tensor))
            ):
                return custom_op(*args)
            return _FastEagerOpFn.apply(*args)

    return _FastEagerOpProxy


def _has_any_module_hooks(*mods: nn.Module | None) -> bool:
    if (
        _MOD_PKG._global_forward_pre_hooks
        or _MOD_PKG._global_forward_hooks
        or _MOD_PKG._global_backward_pre_hooks
        or _MOD_PKG._global_backward_hooks
    ):
        return True
    for m in mods:
        if m is not None and (
            m._forward_pre_hooks
            or m._forward_hooks
            or m._backward_pre_hooks
            or m._backward_hooks
        ):
            return True
    return False


def _resolve_cuda_index(device: torch.device) -> int:
    return int(torch.cuda.current_device()) if device.index is None else int(device.index)


def _is_strict_channels_last_4d(t: torch.Tensor) -> bool:
    if t.ndim != 4:
        return False
    if not t.is_contiguous(memory_format=torch.channels_last):
        return False
    # Disambiguate C==1 or H==W==1 where both contiguous & channels_last return True (keep SymInt-safe!)
    _, c, h, w = t.shape
    if c > 1:
        if h > 1 or w > 1:
            return t.stride(1) == 1
        return t.stride(1) == 1 and t.stride(3) == c
    return t.stride(1) == 1 and (w <= 1 or t.stride(3) == c)


def _resolve_neg(t: torch.Tensor) -> torch.Tensor:
    return torch.resolve_neg(torch.resolve_conj(t))


def _contig(t: torch.Tensor) -> torch.Tensor:
    t = _resolve_neg(t)
    return t if t.is_contiguous() else t.contiguous()


def _is_vanilla_module(mod: Any, expected_cls: type[nn.Module]) -> bool:
    ok = (
        isinstance(mod, expected_cls)
        and getattr(type(mod), "forward", None) is getattr(expected_cls, "forward", None)
        and "forward" not in mod.__dict__
        and not _has_any_module_hooks(mod)
    )
    if ok and expected_cls is nn.Conv2d:
        ok = getattr(type(mod), "_conv_forward", None) is nn.Conv2d._conv_forward and "_conv_forward" not in mod.__dict__
    return ok


def _unwrap_compiled_mod(mod: nn.Module) -> nn.Module:
    if isinstance(mod, torch._dynamo.eval_frame.OptimizedModule):
        inner = getattr(mod, "_orig_mod", None)
        if isinstance(inner, nn.Module):
            return inner
    return mod


def _to_nhwc_contiguous_4d(t: torch.Tensor) -> torch.Tensor:
    t = _resolve_neg(t)
    nhwc = t.permute(0, 2, 3, 1)
    return nhwc if nhwc.is_contiguous() else nhwc.contiguous()


def _model_autocast_dtype(x: torch.Tensor) -> torch.dtype:
    """Matches `second_opt.vos.models._autocast_compute_dtype(x)` (CUDA autocast only, preserves FP64)."""
    if x.dtype not in _AMP_ELIGIBLE_DTYPES:
        return x.dtype
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _resolve_compute_dtype(x: torch.Tensor) -> torch.dtype:
    """Matches PyTorch `Conv2d`/`Linear` AMP compute dtype (CUDA & CPU autocast, never downcasts FP64)."""
    if x.dtype not in _AMP_ELIGIBLE_DTYPES:
        return x.dtype
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    if x.device.type == "cpu" and torch.is_autocast_enabled("cpu"):
        return torch.get_autocast_dtype("cpu")
    return x.dtype


def _cast_fp_if_needed(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if dt != torch.float64 and t.dtype == torch.float64:
        return t
    if t.is_floating_point() and t.dtype != dt:
        return t.to(dtype=dt)
    return t


def _canonical_4d_strides(shape: tuple[Any, Any, Any, Any], *, channels_last: bool) -> tuple[Any, Any, Any, Any]:
    _, c, h, w = shape
    c_m = torch.sym_max(1, c)
    h_m = torch.sym_max(1, h)
    w_m = torch.sym_max(1, w)
    if channels_last:
        s_w = c_m
        s_h = w_m * s_w
        s_n = h_m * s_h
        return (s_n, 1, s_h, s_w)
    s_h = w_m
    s_c = h_m * s_h
    s_n = c_m * s_c
    return (s_n, s_c, s_h, 1)


def _alloc_4d_layout(
    shape: tuple[Any, Any, Any, Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
    channels_last: bool,
) -> torch.Tensor:
    n, c, h, w = shape
    if channels_last:
        return torch.empty((n, h, w, c), device=device, dtype=dtype).permute(0, 3, 1, 2)
    return torch.empty((n, c, h, w), device=device, dtype=dtype, memory_format=torch.contiguous_format)


def _enforce_exact_4d_layout(t: torch.Tensor, *, channels_last: bool) -> torch.Tensor:
    if t.is_neg():
        t = t.resolve_neg()
    shape = (t.shape[0], t.shape[1], t.shape[2], t.shape[3])
    target_strides = _canonical_4d_strides(shape, channels_last=channels_last)
    if t.stride() == target_strides:
        return t
    if t.numel() == 0:
        return _alloc_4d_layout(shape, device=t.device, dtype=t.dtype, channels_last=channels_last)
    if channels_last:
        nhwc = _to_nhwc_contiguous_4d(t)
        return nhwc.permute(0, 3, 1, 2).as_strided(shape, target_strides)
    if t.is_contiguous():
        return t.as_strided(shape, target_strides)
    return t.contiguous().as_strided(shape, target_strides)


def _enforce_exact_contiguous_nd(t: torch.Tensor) -> torch.Tensor:
    if t.is_neg():
        t = t.resolve_neg()
    ndim = t.ndim
    if ndim == 0:
        return t
    s: Any = 1
    st_list: list[Any] = [0] * ndim
    for i in range(ndim - 1, -1, -1):
        st_list[i] = s
        s = s * torch.sym_max(1, t.shape[i])
    target_strides = tuple(st_list)
    if t.stride() == target_strides:
        return t
    if t.numel() == 0:
        return torch.empty(t.shape, device=t.device, dtype=t.dtype, memory_format=torch.contiguous_format)
    return (t if t.is_contiguous() else t.contiguous()).as_strided(t.shape, target_strides)


def _check_dtype_code(code: int) -> torch.dtype:
    dt = _CODE_TO_DTYPE.get(int(code))
    if dt is None:
        raise ValueError(f"Unsupported dtype code {code}; expected one of {sorted(_CODE_TO_DTYPE)}")
    return dt


def _check_supported_fp_tensors(*tensors: torch.Tensor | None) -> None:
    for t in tensors:
        if t is not None and t.dtype not in _DTYPE_TO_CODE:
            raise ValueError(f"Unsupported tensor dtype {t.dtype}; expected one of {tuple(_DTYPE_TO_CODE)}")


def _has_non_overlapping_strides(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    if len(shape) != len(strides):
        return False
    pairs: list[tuple[int, int]] = []
    for sz, st in zip(shape, strides):
        s_i = int(sz)
        st_i = int(st)
        if s_i <= 1:
            continue
        if st_i <= 0:
            return False
        pairs.append((st_i, s_i))
    pairs.sort(key=lambda p: p[0])
    min_next = 1
    for st_i, s_i in pairs:
        if st_i < min_next:
            return False
        min_next = st_i * s_i
    return True


def _view_weight_grad_matching_param(grad_2d: torch.Tensor, param_w: torch.Tensor) -> torch.Tensor:
    """Return `grad_2d` `[Out, In]` with exact shape, dtype, and non-overlapping stride of 4D `1x1` `param_w`."""
    g = grad_2d.to(dtype=param_w.dtype) if grad_2d.dtype != param_w.dtype else grad_2d
    if not g.is_contiguous():
        g = g.contiguous()
    if param_w.ndim == 4 and param_w.shape[2:] == (1, 1):
        out_c, in_c = param_w.shape[0], param_w.shape[1]
        ps = param_w.stride()
        if not (isinstance(out_c, int) and isinstance(in_c, int) and all(isinstance(s, int) for s in ps)):
            return g.view(param_w.shape)
        if not _has_non_overlapping_strides(tuple(int(d) for d in param_w.shape), tuple(int(s) for s in ps)):
            return g.view(param_w.shape)
        if ps[0] == in_c and ps[1] == 1:
            return g.as_strided(param_w.shape, ps)
        out = torch.empty_strided(param_w.shape, ps, device=g.device, dtype=param_w.dtype)
        out.copy_(g.view(out_c, in_c, 1, 1))
        return out
    return g.view(param_w.shape)


# =============================================================================
# Read-Only Zero Buffers & 16-Byte-Aligned Step Amax Slab (Zero Micro-Memsets)
# =============================================================================

_RO_ZERO_BYTES_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_RO_ZERO_LOCK = threading.Lock()


def _get_readonly_zeros(
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a contiguous zero tensor view backed by a persistent `(dev_idx, stream_id)` zero slab.

    Strictly ONLY for read-only kernel inputs (never mutated in-place). Keyed per CUDA stream so
    another stream never reads an asynchronously zeroed slab before its init `cudaMemsetAsync` completes.
    """
    numel = 1
    for s in shape:
        numel *= int(s)
    if (
        numel == 0
        or device.type != "cuda"
        or (device.index is None and not torch.cuda.is_available())
        or _is_fake_or_compiling()
    ):
        return torch.zeros(shape, device=device, dtype=dtype)
    elem_bytes = torch.tensor([], dtype=dtype).element_size()
    need_bytes = max(16, ((numel * elem_bytes + 15) // 16) * 16)
    dev_idx = _resolve_cuda_index(device)
    eff_dev = torch.device("cuda", dev_idx)
    with torch.cuda.device(eff_dev), torch.inference_mode(False):
        if torch.cuda.is_current_stream_capturing():
            return torch.zeros(shape, device=eff_dev, dtype=dtype)
        s_id = int(torch.cuda.current_stream(eff_dev).cuda_stream)
        key = (dev_idx, s_id)
        with _RO_ZERO_LOCK:
            buf = _RO_ZERO_BYTES_CACHE.get(key)
            if buf is None or buf.numel() < need_bytes:
                alloc_bytes = max(need_bytes, 256 * 1024)  # 256 KiB persistent zero slab (grows on demand)
                buf = torch.zeros((alloc_bytes,), device=eff_dev, dtype=torch.uint8)
                _RO_ZERO_BYTES_CACHE[key] = buf
    return buf[: numel * elem_bytes].view(dtype).view(shape)


class _StepAlignedAmaxSlab:
    """Stream-scoped, multi-chunk 16B-aligned `int32` slab batching 4-byte `amax_i32` memsets into 1.

    Invariants:
      - Enters `with torch.cuda.device(eff_dev):` BEFORE checking `torch.cuda.is_current_stream_capturing()`
        so multi-GPU `cuda:k` graph capture never inspects ambient `cuda:0`!
      - Keyed by `(dev_idx, stream_id)` so concurrent CUDA streams never clobber each other.
      - Grows by appending fresh slab chunks mid-step (`0` mid-step `buf.zero_()`!), and coalesces
        multi-chunk growth into a single contiguous slab on the next `reset_device` (`<= 1` `zero_()`/step!).
    """

    SLOTS: int = 256
    STRIDE_I32: int = 4  # 4 * 4B = 16-byte alignment per slot (`(ptr & 15) == 0`)

    def __init__(self) -> None:
        self._chunks: dict[tuple[int, int], list[torch.Tensor]] = {}
        self._cursor: dict[tuple[int, int], tuple[int, int]] = {}  # (chunk_idx, slot_idx)
        self._lock = threading.Lock()

    def reset_device(self, device: torch.device) -> None:
        if (
            device.type != "cuda"
            or (device.index is None and not torch.cuda.is_available())
            or _is_fake_or_compiling()
        ):
            return
        idx = _resolve_cuda_index(device)
        eff_dev = torch.device("cuda", idx)
        with torch.cuda.device(eff_dev), torch.inference_mode(False):
            if torch.cuda.is_current_stream_capturing():
                return
            s_id = int(torch.cuda.current_stream(eff_dev).cuda_stream)
            key = (idx, s_id)
            with self._lock:
                chunks = self._chunks.get(key)
                if not chunks:
                    chunks = [torch.zeros((self.SLOTS * self.STRIDE_I32,), device=eff_dev, dtype=torch.int32)]
                    self._chunks[key] = chunks
                    self._cursor[key] = (0, 0)
                elif len(chunks) > 1:
                    tot_i32 = sum(int(ch.numel()) for ch in chunks)
                    self._chunks[key] = [torch.zeros((tot_i32,), device=eff_dev, dtype=torch.int32)]
                    self._cursor[key] = (0, 0)
                else:
                    c_idx, s_idx = self._cursor.get(key, (0, 0))
                    if c_idx > 0:
                        chunks[0].zero_()
                    elif s_idx > 0:
                        chunks[0][: s_idx * self.STRIDE_I32].zero_()
                    self._cursor[key] = (0, 0)

    def alloc_zero_i32(self, device: torch.device) -> torch.Tensor:
        if (
            device.type != "cuda"
            or (device.index is None and not torch.cuda.is_available())
            or _is_fake_or_compiling()
        ):
            return torch.zeros((1,), device=device, dtype=torch.int32)
        idx = _resolve_cuda_index(device)
        eff_dev = torch.device("cuda", idx)
        with torch.cuda.device(eff_dev):
            if torch.cuda.is_current_stream_capturing():
                with torch.inference_mode(False):
                    return torch.zeros((1,), device=eff_dev, dtype=torch.int32)
            s_id = int(torch.cuda.current_stream(eff_dev).cuda_stream)
            key = (idx, s_id)
            if not torch.is_inference_mode_enabled():
                with self._lock:
                    chunks = self._chunks.get(key)
                    if chunks is not None:
                        c_idx, s_idx = self._cursor[key]
                        if c_idx < len(chunks) and s_idx < (chunks[c_idx].numel() // self.STRIDE_I32):
                            self._cursor[key] = (c_idx, s_idx + 1)
                            off = s_idx * self.STRIDE_I32
                            return chunks[c_idx][off : off + 1]
            with torch.inference_mode(False):
                with self._lock:
                    chunks = self._chunks.get(key)
                    if not chunks:
                        chunks = [torch.zeros((self.SLOTS * self.STRIDE_I32,), device=eff_dev, dtype=torch.int32)]
                        self._chunks[key] = chunks
                        c_idx, s_idx = 0, 0
                    else:
                        c_idx, s_idx = self._cursor.get(key, (0, 0))
                        cur_cap = chunks[c_idx].numel() // self.STRIDE_I32 if c_idx < len(chunks) else 0
                        if s_idx >= cur_cap:
                            c_idx += 1
                            s_idx = 0
                            if c_idx >= len(chunks):
                                chunks.append(
                                    torch.zeros((self.SLOTS * self.STRIDE_I32,), device=eff_dev, dtype=torch.int32)
                                )
                    self._cursor[key] = (c_idx, s_idx + 1)
                    off = s_idx * self.STRIDE_I32
                    return chunks[c_idx][off : off + 1]


_AMAX_SLAB = _StepAlignedAmaxSlab()
_TRITON_CK_CACHE: dict[Any, tuple[Any, Any, Any]] = {}
_TRITON_RT_KNOBS = getattr(getattr(triton, "knobs", None), "runtime", None) if _HAS_TRITON else None


def _has_triton_hooks() -> bool:
    rt = _TRITON_RT_KNOBS
    if rt is None:
        return False
    if rt.interpret or rt.debug:
        return True
    eh = rt.launch_enter_hook
    if eh is not None and bool(getattr(eh, "calls", True)):
        return True
    xh = rt.launch_exit_hook
    if xh is not None and bool(getattr(xh, "calls", True)):
        return True
    return False


def _triton_int_spec_tag(v: int) -> int:
    i64 = 4 if (v >= (1 << 31) or v < -(1 << 31)) else 0
    if v == 1:
        return i64 | 1
    if (v % 16) == 0:
        return i64 | 2
    return i64


def _fast_triton_launch(
    jit_fn: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
) -> None:
    """Zero-binder Triton C-launcher fast path with automatic complete specialization keying."""
    g0 = int(grid[0])
    g1 = int(grid[1]) if len(grid) > 1 else 1
    g2 = int(grid[2]) if len(grid) > 2 else 1
    if g0 <= 0 or g1 <= 0 or g2 <= 0:
        return
    if device.type != "cuda":
        jit_fn[(g0, g1, g2)](*runtime_args, **constexpr_kwargs)
        return
    cur_idx = int(torch.cuda.current_device())
    dev_idx = cur_idx if device.index is None else int(device.index)
    if (not _is_fake_or_compiling()) and (not _has_triton_hooks()):
        arg_sig = tuple(
            (a.dtype, (a.data_ptr() & 15) == 0)
            if isinstance(a, torch.Tensor)
            else (("b", a) if isinstance(a, bool) else (_triton_int_spec_tag(a) if isinstance(a, int) else "f"))
            for a in runtime_args
        )
        cache_key = (id(jit_fn), dev_idx, arg_sig, tuple(constexpr_kwargs.items()))
        entry = _TRITON_CK_CACHE.get(cache_key)
        if entry is not None:
            run_fn, fn_handle, packed_meta = entry
            stream_h = torch.cuda.current_stream(dev_idx).cuda_stream
            if dev_idx != cur_idx:
                with torch.cuda.device(dev_idx):
                    run_fn(
                        g0, g1, g2, stream_h, fn_handle, packed_meta, None, None, None, *runtime_args
                    )
            else:
                run_fn(
                    g0, g1, g2, stream_h, fn_handle, packed_meta, None, None, None, *runtime_args
                )
            return
        with torch.cuda.device(dev_idx):
            ck = jit_fn[(g0, g1, g2)](*runtime_args, **constexpr_kwargs)
        if (
            ck is not None
            and hasattr(ck, "run")
            and hasattr(ck, "function")
            and hasattr(ck, "packed_metadata")
        ):
            _TRITON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata)
        return
    with torch.cuda.device(dev_idx):
        jit_fn[(g0, g1, g2)](*runtime_args, **constexpr_kwargs)


# =============================================================================
# Triton Kernels (`sm_103a` Zero-Spill, `SMEM <= 99 KiB`)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _stem_t0_slice_add_fwd_kernel(
        f4_ptr,     # [B * T, S] contiguous
        p4_ptr,     # [B, S] contiguous
        out_ptr,    # [B * T, S] contiguous
        S,
        T,
        BLOCK_S: tl.constexpr,
    ):
        pid_bt = tl.program_id(0).to(tl.int64)  # B*T on axis 0 (2^31-1 limit; axis 1 grid-strided <= 65535)
        pid_s = tl.program_id(1).to(tl.int64)
        grid_s = tl.num_programs(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        t = pid_bt % T64
        b = pid_bt // T64

        lane = tl.arange(0, BLOCK_S).to(tl.int64)
        s_base = pid_s * BLOCK_S
        s_step = grid_s * BLOCK_S
        out_ty = out_ptr.dtype.element_ty
        while s_base < S64:
            offs = s_base + lane
            mask = offs < S64
            f_val = tl.load(f4_ptr + pid_bt * S64 + offs, mask=mask, other=0.0)
            if t == 0:
                p_val = tl.load(p4_ptr + b * S64 + offs, mask=mask, other=0.0)
                out_val = (f_val.to(tl.float32) + p_val.to(tl.float32)).to(out_ty)
            else:
                out_val = f_val.to(out_ty)
            tl.store(out_ptr + pid_bt * S64 + offs, out_val, mask=mask)
            s_base += s_step

    @triton.jit
    def _patch_embed_frame_add_fwd_kernel(
        x_ptr,          # [B, T, N, D] contiguous
        pm_ptr,         # [B, N, D] contiguous
        prompt_ptr,     # [D] contiguous
        prop_ptr,       # [D] contiguous
        out_ptr,        # [B, T, N, D] contiguous
        N,
        T,
        D,
        BLOCK_D: tl.constexpr,
    ):
        pid_btn = tl.program_id(0).to(tl.int64)  # B*T*N on axis 0 (2^31-1 limit; axis 1 grid-strided <= 65535)
        pid_d = tl.program_id(1).to(tl.int64)
        grid_d = tl.num_programs(1).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        T64 = tl.full((), T, tl.int64)
        D64 = tl.full((), D, tl.int64)

        n = pid_btn % N64
        bt = pid_btn // N64
        t = bt % T64
        b = bt // T64

        lane = tl.arange(0, BLOCK_D).to(tl.int64)
        d_base = pid_d * BLOCK_D
        d_step = grid_d * BLOCK_D
        out_ty = out_ptr.dtype.element_ty
        while d_base < D64:
            d_offs = d_base + lane
            mask = d_offs < D64
            x_off = pid_btn * D64 + d_offs
            xv = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(out_ty)
            if t == 0:
                pmv = tl.load(pm_ptr + (b * N64 + n) * D64 + d_offs, mask=mask, other=0.0).to(out_ty)
                pev = tl.load(prompt_ptr + d_offs, mask=mask, other=0.0).to(out_ty)
                # Match exact left-to-right `(x + pm) + prompt_emb` rounding in out_ty
                s0 = (xv.to(tl.float32) + pmv.to(tl.float32)).to(out_ty)
                yv = (s0.to(tl.float32) + pev.to(tl.float32)).to(out_ty)
            else:
                prv = tl.load(prop_ptr + d_offs, mask=mask, other=0.0).to(out_ty)
                yv = (xv.to(tl.float32) + prv.to(tl.float32)).to(out_ty)
            tl.store(out_ptr + x_off, yv, mask=mask)
            d_base += d_step

    @triton.jit
    def _gelu_act_and_bwd_kernel(
        z_ptr,          # [E]
        da_ptr,         # [E]
        a_out_ptr,      # [E] (written if WRITE_A)
        dz_out_ptr,     # [E] (written if WRITE_DZ)
        E,
        TANH_APPROX: tl.constexpr,
        WRITE_A: tl.constexpr,
        WRITE_DZ: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        mask = offs < tl.full((), E, tl.int64)
        z_raw = tl.load(z_ptr + offs, mask=mask, other=0.0)
        z = z_raw.to(tl.float32)

        if TANH_APPROX:
            k0: tl.constexpr = 0.7978845608028654  # sqrt(2 / pi)
            k1: tl.constexpr = 0.044715
            z2 = z * z
            u = k0 * (z + k1 * z * z2)
            th = tl.extra.cuda.libdevice.tanh(u)
            half_z = 0.5 * z
            a_f = half_z * (1.0 + th)
            if WRITE_A:
                tl.store(a_out_ptr + offs, a_f.to(z_raw.dtype), mask=mask)
            if WRITE_DZ:
                da = tl.load(da_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                du = k0 * (1.0 + 3.0 * k1 * z2)
                grad = 0.5 * (1.0 + th) + half_z * (1.0 - th * th) * du
                tl.store(dz_out_ptr + offs, (da * grad).to(z_raw.dtype), mask=mask)
        else:
            inv_sqrt2: tl.constexpr = 0.7071067811865476
            inv_sqrt2pi: tl.constexpr = 0.3989422804014327
            cdf = 0.5 * (1.0 + tl.math.erf(z * inv_sqrt2))
            a_f = z * cdf
            if WRITE_A:
                tl.store(a_out_ptr + offs, a_f.to(z_raw.dtype), mask=mask)
            if WRITE_DZ:
                da = tl.load(da_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                pdf = inv_sqrt2pi * tl.math.exp(-0.5 * z * z)
                tl.store(dz_out_ptr + offs, (da * (cdf + z * pdf)).to(z_raw.dtype), mask=mask)

    @triton.jit
    def _nhwc_dw3x3_bwd_dx_dresid_kernel(
        dhdw_ptr,       # [N, H, W, C] grad w.r.t. h_dw
        dw_w_ptr,       # [C, 9] float32
        dresid_ptr,     # [N, H, W, C] optional skip grad dy
        dx_ptr,         # [N, H, W, C] output grad dx = dx_dw3x3 + dresid
        H,
        W,
        C,
        HAS_DRESID: tl.constexpr,
        SPLIT_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-spill 64-bit-indexed NHWC 3x3 DWConv `dx` backward fused with ConvNeXt `dresid` add."""
        pid_w = tl.program_id(0).to(tl.int64)
        pid_sh = tl.program_id(1).to(tl.int64)
        pid_nc = tl.program_id(2).to(tl.int64)
        n_ct = tl.cdiv(tl.full((), C, tl.int64), BLOCK_C)
        n = pid_nc // n_ct
        pid_c = (pid_nc % n_ct).to(tl.int32)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        row_s64 = W64 * C64
        n_off = n * H64 * row_s64

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        wb = c_offs.to(tl.int64) * 9
        w0 = tl.load(dw_w_ptr + wb + 0, mask=c_mask, other=0.0)
        w1 = tl.load(dw_w_ptr + wb + 1, mask=c_mask, other=0.0)
        w2 = tl.load(dw_w_ptr + wb + 2, mask=c_mask, other=0.0)
        w3 = tl.load(dw_w_ptr + wb + 3, mask=c_mask, other=0.0)
        w4 = tl.load(dw_w_ptr + wb + 4, mask=c_mask, other=0.0)
        w5 = tl.load(dw_w_ptr + wb + 5, mask=c_mask, other=0.0)
        w6 = tl.load(dw_w_ptr + wb + 6, mask=c_mask, other=0.0)
        w7 = tl.load(dw_w_ptr + wb + 7, mask=c_mask, other=0.0)
        w8 = tl.load(dw_w_ptr + wb + 8, mask=c_mask, other=0.0)

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
        wm = w_offs < W64
        w_m1 = w_offs - 1
        w_p1 = w_offs + 1
        m_m1 = ((w_m1 >= 0) & (w_m1 < W64))[:, None] & c_mask[None, :]
        m_0 = wm[:, None] & c_mask[None, :]
        m_p1 = ((w_p1 >= 0) & (w_p1 < W64))[:, None] & c_mask[None, :]
        c_offs64 = c_offs.to(tl.int64)[None, :]
        o_m1 = w_m1[:, None] * C64 + c_offs64
        o_0 = w_offs[:, None] * C64 + c_offs64
        o_p1 = w_p1[:, None] * C64 + c_offs64

        rows_per = tl.cdiv(H64, SPLIT_H)
        h_start = pid_sh * rows_per
        h_end = tl.minimum(h_start + rows_per, H64)

        dhdw_n = dhdw_ptr + n_off
        dres_n = dresid_ptr + n_off
        dx_n = dx_ptr + n_off
        dx_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        dx_curr = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        out_ty = dx_ptr.dtype.element_ty

        if h_start < h_end:
            for r in range(h_start - 1, h_end + 1):
                r_ok = (r >= 0) & (r < H64)
                r_off = r * row_s64
                dl = tl.load(dhdw_n + r_off + o_m1, mask=m_m1 & r_ok, other=0.0).to(tl.float32)
                dc = tl.load(dhdw_n + r_off + o_0, mask=m_0 & r_ok, other=0.0).to(tl.float32)
                dr = tl.load(dhdw_n + r_off + o_p1, mask=m_p1 & r_ok, other=0.0).to(tl.float32)
                c_bot = w2[None, :] * dl + w1[None, :] * dc + w0[None, :] * dr
                c_mid = w5[None, :] * dl + w4[None, :] * dc + w3[None, :] * dr
                c_top = w8[None, :] * dl + w7[None, :] * dc + w6[None, :] * dr
                emit_h = r - 1
                if (emit_h >= h_start) & (emit_h < h_end):
                    emit_off = emit_h * row_s64 + o_0
                    # Round branch grad to out_ty before adding skip grad (exact FP16/BF16 overflow parity!)
                    val = (dx_prev + c_bot).to(out_ty)
                    if HAS_DRESID:
                        dres = tl.load(dres_n + emit_off, mask=m_0, other=0.0).to(out_ty)
                        val = (val.to(tl.float32) + dres.to(tl.float32)).to(out_ty)
                    tl.store(dx_n + emit_off, val, mask=m_0, eviction_policy="evict_first")
                dx_prev = dx_curr + c_mid
                dx_curr = c_top

    @triton.jit
    def _gdn2_xpool_salience_bwd_dx_kernel(
        dsal_ptr,       # [B, L, H] contiguous
        sal_w_ptr,      # [H, D] contiguous
        dpool_ptr,      # [B, T, D] contiguous
        dx_ptr,         # [B, L, D] contiguous
        B,
        L,
        R,
        T,
        N,
        H,
        D,
        inv_N,
        HAS_DSAL: tl.constexpr,
        HAS_DPOOL: tl.constexpr,
        H_PAD: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """1-pass Tensor-Core `dsal @ sal_w + broadcast(dpool / N)` (`0` `dx_pool` HBM, `0` add!)."""
        pid_l = tl.program_id(0)
        pid_d = tl.program_id(1)
        pid_b = tl.program_id(2).to(tl.int64)

        L32 = tl.full((), L, tl.int32)
        D32 = tl.full((), D, tl.int32)
        H32 = tl.full((), H, tl.int32)
        T32 = tl.full((), T, tl.int32)
        R32 = tl.full((), R, tl.int32)
        N32 = tl.full((), N, tl.int32)
        L64 = L32.to(tl.int64)
        D64 = D32.to(tl.int64)
        H64 = H32.to(tl.int64)
        T64 = T32.to(tl.int64)

        l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        l_mask = l_offs < L32
        d_mask = d_offs < D32
        out_mask = l_mask[:, None] & d_mask[None, :]
        out_ty = dx_ptr.dtype.element_ty

        acc = tl.zeros((BLOCK_L, BLOCK_D), dtype=tl.float32)

        if HAS_DSAL:
            h_offs = tl.arange(0, H_PAD)
            h_mask = h_offs < H32
            ds_row_base = dsal_ptr + (pid_b * L64 + l_offs.to(tl.int64))[:, None] * H64
            w_row_base = sal_w_ptr + h_offs.to(tl.int64)[:, None] * D64
            ds_tile = tl.load(
                ds_row_base + h_offs.to(tl.int64)[None, :], mask=l_mask[:, None] & h_mask[None, :], other=0.0
            )
            w_tile = tl.load(
                w_row_base + d_offs.to(tl.int64)[None, :], mask=h_mask[:, None] & d_mask[None, :], other=0.0
            )
            if ds_tile.dtype == tl.float32:
                mm = tl.dot(ds_tile, w_tile.to(tl.float32), input_precision="ieee")
            else:
                mm = tl.dot(ds_tile, w_tile.to(ds_tile.dtype)).to(ds_tile.dtype).to(tl.float32)
            acc = mm.to(out_ty).to(tl.float32)

        if HAS_DPOOL:
            is_spatial = l_offs >= R32
            rel = tl.maximum(l_offs - R32, 0)
            t_idx = rel // N32
            in_t = is_spatial & (t_idx < T32) & l_mask
            dp_row_base = dpool_ptr + (pid_b * T64 + t_idx.to(tl.int64))[:, None] * D64
            dp_val = tl.load(
                dp_row_base + d_offs.to(tl.int64)[None, :], mask=in_t[:, None] & d_mask[None, :], other=0.0
            ).to(tl.float32)
            dp_scaled = (dp_val * inv_N).to(out_ty).to(tl.float32)
            acc = acc + dp_scaled

        out_row_base = dx_ptr + (pid_b * L64 + l_offs.to(tl.int64))[:, None] * D64
        tl.store(out_row_base + d_offs.to(tl.int64)[None, :], acc.to(out_ty), mask=out_mask)

    @triton.jit
    def _add_rmsnorm_exact_fwd_kernel(
        x_ptr,
        r_ptr,
        w_ptr,
        s_ptr,
        y_ptr,
        rstd_ptr,
        D: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Exact `s = round_to_out_ty(x + r); y = rmsnorm(s)` forward so saved `s` matches `rstd` & `y` 1:1."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = cols < D
        off = row * D + cols
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(r_ptr + off, mask=mask, other=0.0).to(tl.float32)
        s_round = (x + r).to(s_ptr.dtype.element_ty)
        tl.store(s_ptr + off, s_round, mask=mask)
        sf = s_round.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(sf * sf, axis=0) * (1.0 / D) + eps)
        tl.store(rstd_ptr + row, rstd)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + off, (sf * rstd * w).to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _add_rmsnorm_opt_dsum_bwd_kernel(
        sum_ptr,
        w_ptr,
        dsum_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        dw_part_ptr,
        N,
        HAS_DSUM: tl.constexpr,
        D: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-memset `add_rmsnorm` backward skipping `268.7 MB` `dsum` HBM read when `dsum is None`."""
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = cols < D
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        start_row = pid * ROWS_PER_PROG
        end_row = tl.minimum(start_row + ROWS_PER_PROG, tl.full((), N, tl.int64))
        row = start_row
        while row < end_row:
            off = row * D + cols
            rstd = tl.load(rstd_ptr + row)
            s = tl.load(sum_ptr + off, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + off, mask=mask, other=0.0).to(tl.float32)
            xhat = s * rstd
            dw_acc += dy * xhat
            wdy = dy * w
            c = tl.sum(wdy * xhat, axis=0) * (1.0 / D)
            dx_val = (wdy - xhat * c) * rstd
            if HAS_DSUM:
                ds = tl.load(dsum_ptr + off, mask=mask, other=0.0).to(tl.float32)
                dx_val = dx_val + ds
            tl.store(dx_ptr + off, dx_val, mask=mask)
            row += 1
        tl.store(dw_part_ptr + pid * D + cols, dw_acc, mask=mask)


# =============================================================================
# Pillar 1 Custom Ops: `stem_t0_slice_add` & `patch_embed_frame_add`
# =============================================================================


def _validate_stem_t0_slice_add(
    f4: torch.Tensor, p4: torch.Tensor, T: int
) -> tuple[Any, Any, Any, Any, Any, int, torch.dtype]:
    _check_supported_fp_tensors(f4, p4)
    if f4.ndim != 4 or p4.ndim != 4:
        raise ValueError(f"Expected 4D (BT, C, H, W) f4 and (B, C, H, W) p4, got {f4.ndim}D and {p4.ndim}D")
    if f4.device != p4.device:
        raise ValueError(f"Device mismatch: f4 on {f4.device} vs p4 on {p4.device}")
    T_i = int(T)
    if T_i < 0:
        raise ValueError(f"Expected T >= 0, got T={T_i}")
    bt, c4, h4, w4 = f4.shape
    b = p4.shape[0]
    if bt != b * T_i:
        raise ValueError(f"f4.shape[0]={bt} does not match p4.shape[0]*T={b}*{T_i}")
    if p4.shape[1:] != (c4, h4, w4):
        raise ValueError(f"p4.shape={tuple(p4.shape)} does not match expected {(b, c4, h4, w4)}")
    out_dt = torch.promote_types(f4.dtype, p4.dtype)
    return bt, b, c4, h4, w4, T_i, out_dt


@torch.library.custom_op("gb300_5b::stem_t0_slice_add_fwd", mutates_args=())
def _stem_t0_slice_add_fwd_op(
    f4: torch.Tensor,
    p4: torch.Tensor,
    T: int,
    out_channels_last: bool,
) -> torch.Tensor:
    bt, B, c4, h4, w4, T_i, out_dt = _validate_stem_t0_slice_add(f4, p4, T)
    if bt == 0 or T_i == 0 or c4 == 0 or h4 == 0 or w4 == 0:
        return _alloc_4d_layout((bt, c4, h4, w4), device=f4.device, dtype=out_dt, channels_last=out_channels_last)

    f4_c = f4.to(dtype=out_dt) if f4.dtype != out_dt else f4
    p4_c = p4.to(dtype=out_dt) if p4.dtype != out_dt else p4
    S = int(c4 * h4 * w4)
    bt_i = int(B * T_i)
    if (
        _HAS_TRITON
        and f4.is_cuda
        and not _is_fake_or_compiling(f4, p4)
        and out_dt in (torch.bfloat16, torch.float16, torch.float32)
        and bt_i <= (1 << 31) - 1
    ):
        if out_channels_last:
            f4_flat = _to_nhwc_contiguous_4d(f4_c).view(bt_i, S)
            p4_flat = _to_nhwc_contiguous_4d(p4_c).view(B, S)
            out_nhwc = torch.empty((bt_i, h4, w4, c4), device=f4.device, dtype=out_dt)
            out_flat = out_nhwc.view(bt_i, S)
        else:
            f4_flat = _contig(f4_c).view(bt_i, S)
            p4_flat = _contig(p4_c).view(B, S)
            out_nchw = torch.empty((bt_i, c4, h4, w4), device=f4.device, dtype=out_dt)
            out_flat = out_nchw.view(bt_i, S)

        BLOCK_S = 1024
        grid = (bt_i, min(triton.cdiv(S, BLOCK_S), 65535))
        with torch.cuda.device(f4.device):
            _fast_triton_launch(
                _stem_t0_slice_add_fwd_kernel,
                grid,
                (f4_flat, p4_flat, out_flat, S, T_i),
                {"BLOCK_S": BLOCK_S, "num_warps": 4},
                f4.device,
            )
        out = out_nhwc.permute(0, 3, 1, 2) if out_channels_last else out_nchw
        return _enforce_exact_4d_layout(out, channels_last=out_channels_last)

    # Exact PyTorch reference (CPU / FP64 gradcheck / >2^31 batch fallback)
    if out_channels_last:
        f4_nhwc = _to_nhwc_contiguous_4d(f4_c).view(B, T_i, h4, w4, c4)
        p4_nhwc = _to_nhwc_contiguous_4d(p4_c).unsqueeze(1)
        f4_t0 = f4_nhwc[:, :1] + p4_nhwc
        f4_cat = torch.cat([f4_t0, f4_nhwc[:, 1:]], dim=1) if T_i > 1 else f4_t0
        out = f4_cat.reshape(bt_i, h4, w4, c4).permute(0, 3, 1, 2)
        return _enforce_exact_4d_layout(out, channels_last=True)
    f4_5d = _contig(f4_c).view(B, T_i, c4, h4, w4)
    f4_t0 = f4_5d[:, :1] + _contig(p4_c).unsqueeze(1)
    f4_cat = torch.cat([f4_t0, f4_5d[:, 1:]], dim=1) if T_i > 1 else f4_t0
    return _enforce_exact_4d_layout(f4_cat.reshape(bt_i, c4, h4, w4), channels_last=False)


@_stem_t0_slice_add_fwd_op.register_fake
def _(f4: torch.Tensor, p4: torch.Tensor, T: int, out_channels_last: bool) -> torch.Tensor:
    bt, _b, c4, h4, w4, _t, out_dt = _validate_stem_t0_slice_add(f4, p4, T)
    return _alloc_4d_layout((bt, c4, h4, w4), device=f4.device, dtype=out_dt, channels_last=out_channels_last)


def _stem_t0_slice_add_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    f4, p4, T, _out_cl = inputs
    ctx.set_materialize_grads(False)
    ctx.T = int(T)
    ctx.B = p4.shape[0]
    ctx.f4_dtype = f4.dtype
    ctx.f4_cl = _is_strict_channels_last_4d(f4)
    ctx.p4_dtype = p4.dtype
    ctx.p4_cl = _is_strict_channels_last_4d(p4)


def _stem_t0_slice_add_bwd(ctx: Any, grad_out: torch.Tensor | None):
    if grad_out is None:
        return None, None, None, None
    T = ctx.T
    B = ctx.B
    _bt, c4, h4, w4 = grad_out.shape
    need_df4 = bool(ctx.needs_input_grad[0])
    need_dp4 = bool(ctx.needs_input_grad[1])

    df4 = None
    if need_df4:
        df4 = grad_out.to(dtype=ctx.f4_dtype) if grad_out.dtype != ctx.f4_dtype else grad_out
        df4 = _enforce_exact_4d_layout(df4, channels_last=ctx.f4_cl)

    dp4 = None
    if need_dp4:
        if T == 0:
            dp4 = _alloc_4d_layout((B, c4, h4, w4), device=grad_out.device, dtype=ctx.p4_dtype, channels_last=ctx.p4_cl)
            dp4.zero_()
        else:
            if T == 1:
                g0 = grad_out
            elif _is_strict_channels_last_4d(grad_out):
                g0 = grad_out.permute(0, 2, 3, 1).reshape(B, T, h4, w4, c4)[:, 0].permute(0, 3, 1, 2)
            else:
                g0 = grad_out.contiguous().reshape(B, T, c4, h4, w4)[:, 0]
            dp4 = g0.to(dtype=ctx.p4_dtype) if g0.dtype != ctx.p4_dtype else g0
            dp4 = _enforce_exact_4d_layout(dp4, channels_last=ctx.p4_cl)

    return df4, dp4, None, None


_stem_t0_slice_add_fwd_op.register_autograd(
    _stem_t0_slice_add_bwd, setup_context=_stem_t0_slice_add_setup_ctx
)


def _stem_t0_slice_add_autocast_cuda(
    f4: torch.Tensor, p4: torch.Tensor, T: int, out_channels_last: bool
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _stem_t0_slice_add_fwd_op(f4, p4, T, out_channels_last)


def _stem_t0_slice_add_autocast_cpu(
    f4: torch.Tensor, p4: torch.Tensor, T: int, out_channels_last: bool
) -> torch.Tensor:
    with torch.amp.autocast("cpu", enabled=False):
        return _stem_t0_slice_add_fwd_op(f4, p4, T, out_channels_last)


_GB300_5B_AUTOCAST_LIB.impl("stem_t0_slice_add_fwd", _stem_t0_slice_add_autocast_cuda, "AutocastCUDA")
_GB300_5B_AUTOCAST_LIB.impl("stem_t0_slice_add_fwd", _stem_t0_slice_add_autocast_cpu, "AutocastCPU")


_EagerStemT0SliceAddFn = _make_fast_eager_autograd_fn(
    _stem_t0_slice_add_fwd_op._init_fn,
    _stem_t0_slice_add_setup_ctx,
    _stem_t0_slice_add_bwd,
    _stem_t0_slice_add_fwd_op,
)


def stem_t0_slice_add(f4: torch.Tensor, p4: torch.Tensor, B: Any, T: int) -> torch.Tensor:
    """Zero-memset, zero-`cat` `t=0` stem slice-add preserving `channels_last` or NCHW strides."""
    T_i = int(T)
    if T_i < 0 or (isinstance(B, int) and B < 0):
        raise ValueError(f"Expected B >= 0 and T >= 0, got B={B}, T={T_i}")
    if p4.ndim == 4 and p4.shape[0] != B:
        raise ValueError(f"p4.shape[0]={p4.shape[0]} does not match B={B}")
    out_cl = _is_strict_channels_last_4d(f4)
    if _can_use_fast_eager(f4, p4):
        if not _any_requires_grad(f4, p4):
            with torch.no_grad():
                return _call_without_autocast(
                    f4.device.type, _stem_t0_slice_add_fwd_op._init_fn, f4, p4, T_i, out_cl
                )
        return _EagerStemT0SliceAddFn.apply(f4, p4, T_i, out_cl)
    return _stem_t0_slice_add_fwd_op(f4, p4, T_i, out_cl)


def _validate_patch_embed_frame_add(
    x: torch.Tensor,
    pm: torch.Tensor,
    prompt_frame_emb: torch.Tensor,
    prop_frame_emb: torch.Tensor,
) -> tuple[Any, Any, Any, Any, Any, torch.dtype]:
    _check_supported_fp_tensors(x, pm, prompt_frame_emb, prop_frame_emb)
    if x.ndim != 5 or pm.ndim != 4:
        raise ValueError(f"Expected 5D x [B, T, Hp, Wp, D] and 4D pm [B, Hp, Wp, D], got {x.ndim}D and {pm.ndim}D")
    dev = x.device
    if pm.device != dev or prompt_frame_emb.device != dev or prop_frame_emb.device != dev:
        raise ValueError(
            f"Device mismatch: x={dev}, pm={pm.device}, prompt={prompt_frame_emb.device}, prop={prop_frame_emb.device}"
        )
    B, T, Hp, Wp, D = x.shape
    if pm.shape != (B, Hp, Wp, D):
        raise ValueError(f"pm.shape={tuple(pm.shape)} does not match expected {(B, Hp, Wp, D)}")
    if prompt_frame_emb.numel() != D or prop_frame_emb.numel() != D:
        raise ValueError(
            f"Expected frame embeddings of numel D={D}, got prompt={prompt_frame_emb.numel()}, prop={prop_frame_emb.numel()}"
        )
    out_dt = torch.promote_types(x.dtype, pm.dtype)
    return B, T, Hp, Wp, D, out_dt


@torch.library.custom_op("gb300_5b::patch_embed_frame_add_fwd", mutates_args=())
def _patch_embed_frame_add_fwd_op(
    x: torch.Tensor,
    pm: torch.Tensor,
    prompt_frame_emb: torch.Tensor,
    prop_frame_emb: torch.Tensor,
) -> torch.Tensor:
    B, T, Hp, Wp, D, out_dt = _validate_patch_embed_frame_add(x, pm, prompt_frame_emb, prop_frame_emb)
    N = Hp * Wp
    if B == 0 or T == 0 or N == 0 or D == 0:
        return torch.empty(x.shape, device=x.device, dtype=out_dt, memory_format=torch.contiguous_format)

    btn_i = int(B * T * N)
    d_i = int(D)
    if (
        _HAS_TRITON
        and x.is_cuda
        and not _is_fake_or_compiling(x, pm, prompt_frame_emb, prop_frame_emb)
        and x.dtype == pm.dtype
        and out_dt in (torch.bfloat16, torch.float16, torch.float32)
        and btn_i <= (1 << 31) - 1
    ):
        xc = _contig(x)
        pmc = _contig(pm)
        pe_c = _contig(_resolve_neg(prompt_frame_emb).reshape(d_i))
        pr_c = _contig(_resolve_neg(prop_frame_emb).reshape(d_i))
        out = torch.empty(xc.shape, device=x.device, dtype=out_dt, memory_format=torch.contiguous_format)
        BLOCK_D = min(1024, triton.next_power_of_2(max(16, d_i)))
        grid = (btn_i, min(triton.cdiv(d_i, BLOCK_D), 65535))
        with torch.cuda.device(x.device):
            _fast_triton_launch(
                _patch_embed_frame_add_fwd_kernel,
                grid,
                (xc, pmc, pe_c, pr_c, out, int(N), int(T), d_i),
                {"BLOCK_D": BLOCK_D, "num_warps": 4},
                x.device,
            )
        return out

    x_r = _resolve_neg(x)
    pm_r = _resolve_neg(pm)
    pe = _resolve_neg(prompt_frame_emb).reshape(1, 1, 1, 1, d_i).to(dtype=x.dtype)
    t0 = (x_r[:, :1] + pm_r.unsqueeze(1)) + pe
    if T > 1:
        pr = _resolve_neg(prop_frame_emb).reshape(1, 1, 1, 1, d_i).to(dtype=x.dtype)
        t_rest = x_r[:, 1:] + pr
        return _contig(torch.cat([t0, t_rest.to(dtype=out_dt) if t_rest.dtype != out_dt else t_rest], dim=1))
    return _contig(t0.to(dtype=out_dt) if t0.dtype != out_dt else t0)


@_patch_embed_frame_add_fwd_op.register_fake
def _(
    x: torch.Tensor,
    pm: torch.Tensor,
    prompt_frame_emb: torch.Tensor,
    prop_frame_emb: torch.Tensor,
) -> torch.Tensor:
    _B, _T, _Hp, _Wp, _D, out_dt = _validate_patch_embed_frame_add(x, pm, prompt_frame_emb, prop_frame_emb)
    return torch.empty(x.shape, device=x.device, dtype=out_dt, memory_format=torch.contiguous_format)


def _patch_embed_frame_add_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    x, pm, prompt_frame_emb, prop_frame_emb = inputs
    ctx.set_materialize_grads(False)
    ctx.x_dtype = x.dtype
    ctx.pm_dtype = pm.dtype
    ctx.out_dtype = output.dtype
    ctx.pe_shape = tuple(prompt_frame_emb.shape)
    ctx.pe_dtype = prompt_frame_emb.dtype
    ctx.pr_shape = tuple(prop_frame_emb.shape)
    ctx.pr_dtype = prop_frame_emb.dtype


def _patch_embed_frame_add_bwd(ctx: Any, grad_out: torch.Tensor | None):
    if grad_out is None:
        return None, None, None, None
    B, T, Hp, Wp, D = grad_out.shape
    dx = None
    if ctx.needs_input_grad[0]:
        if T > 1 and ctx.x_dtype != ctx.out_dtype:
            dx0 = grad_out[:, :1].to(dtype=ctx.x_dtype)
            dxr = grad_out[:, 1:].to(dtype=ctx.x_dtype)
            dx = torch.cat([dx0, dxr], dim=1)
        else:
            dx = grad_out.to(dtype=ctx.x_dtype) if grad_out.dtype != ctx.x_dtype else grad_out
    dpm = None
    if ctx.needs_input_grad[1]:
        if T == 0:
            dpm = torch.zeros((B, Hp, Wp, D), device=grad_out.device, dtype=ctx.pm_dtype)
        else:
            g0 = grad_out[:, 0].contiguous()
            dpm = g0.to(dtype=ctx.pm_dtype) if g0.dtype != ctx.pm_dtype else g0
    d_pe = None
    if ctx.needs_input_grad[2]:
        if T == 0:
            d_pe = torch.zeros(ctx.pe_shape, device=grad_out.device, dtype=ctx.pe_dtype)
        else:
            # `pe` was cast `.to(dtype=x.dtype)` then broadcast-added into `t0` (`out_dtype`):
            g_pe = grad_out[:, :1].to(dtype=ctx.out_dtype) if grad_out.dtype != ctx.out_dtype else grad_out[:, :1]
            d_pe_x = g_pe.sum(dim=(0, 1, 2, 3)).to(dtype=ctx.x_dtype)
            d_pe = d_pe_x.reshape(ctx.pe_shape).to(dtype=ctx.pe_dtype)
    d_pr = None
    if ctx.needs_input_grad[3] and T > 1:
        # `t_rest = x[:, 1:] + pr.to(dtype=x.dtype)` was computed in `x.dtype` then cast to `out_dtype`:
        g_pr = grad_out[:, 1:].to(dtype=ctx.x_dtype) if grad_out.dtype != ctx.x_dtype else grad_out[:, 1:]
        d_pr = g_pr.sum(dim=(0, 1, 2, 3)).reshape(ctx.pr_shape).to(dtype=ctx.pr_dtype)
    return dx, dpm, d_pe, d_pr


_patch_embed_frame_add_fwd_op.register_autograd(
    _patch_embed_frame_add_bwd, setup_context=_patch_embed_frame_add_setup_ctx
)


def _patch_embed_frame_add_autocast_cuda(
    x: torch.Tensor,
    pm: torch.Tensor,
    prompt_frame_emb: torch.Tensor,
    prop_frame_emb: torch.Tensor,
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _patch_embed_frame_add_fwd_op(x, pm, prompt_frame_emb, prop_frame_emb)


def _patch_embed_frame_add_autocast_cpu(
    x: torch.Tensor,
    pm: torch.Tensor,
    prompt_frame_emb: torch.Tensor,
    prop_frame_emb: torch.Tensor,
) -> torch.Tensor:
    with torch.amp.autocast("cpu", enabled=False):
        return _patch_embed_frame_add_fwd_op(x, pm, prompt_frame_emb, prop_frame_emb)


_GB300_5B_AUTOCAST_LIB.impl(
    "patch_embed_frame_add_fwd", _patch_embed_frame_add_autocast_cuda, "AutocastCUDA"
)
_GB300_5B_AUTOCAST_LIB.impl(
    "patch_embed_frame_add_fwd", _patch_embed_frame_add_autocast_cpu, "AutocastCPU"
)


_EagerPatchEmbedFrameAddFn = _make_fast_eager_autograd_fn(
    _patch_embed_frame_add_fwd_op._init_fn,
    _patch_embed_frame_add_setup_ctx,
    _patch_embed_frame_add_bwd,
    _patch_embed_frame_add_fwd_op,
)


def patch_embed_frame_add(
    x: torch.Tensor,
    pm: torch.Tensor,
    prompt_frame_emb: torch.Tensor,
    prop_frame_emb: torch.Tensor,
) -> torch.Tensor:
    """Zero-memset, zero-`cat` `PromptPatchEmbed` `t=0 / t>0` frame-indicator & prompt injection."""
    eff_prop = prop_frame_emb if (x.ndim != 5 or x.shape[1] > 1) else prop_frame_emb.detach()
    if _can_use_fast_eager(x, pm, prompt_frame_emb, eff_prop):
        if not _any_requires_grad(x, pm, prompt_frame_emb, eff_prop):
            with torch.no_grad():
                return _call_without_autocast(
                    x.device.type,
                    _patch_embed_frame_add_fwd_op._init_fn,
                    x,
                    pm,
                    prompt_frame_emb,
                    eff_prop,
                )
        return _EagerPatchEmbedFrameAddFn.apply(x, pm, prompt_frame_emb, eff_prop)
    return _patch_embed_frame_add_fwd_op(x, pm, prompt_frame_emb, eff_prop)


# =============================================================================
# Pillar 2 Custom Ops: Unified `ConvNeXtBlock2D` (`cuBLASLt` beta=1 + `dw3x3` dresid)
# =============================================================================


def _run_dw3x3_gn_nhwc_fwd(
    x_nhwc: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    num_groups: int,
    eps: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from second_opt.vos import fused_gn_gelu as fgn

    N, H, W, C = x_nhwc.shape
    G = int(num_groups)
    C_per_G = C // G
    HW = H * W
    dw_w_f32 = _contig(_resolve_neg(dw_w).reshape(C, 9).to(dtype=torch.float32))
    y_nhwc = torch.empty((N, H, W, C), device=x_nhwc.device, dtype=out_dtype)
    mean_out = torch.empty((N, G), device=x_nhwc.device, dtype=torch.float32)
    rstd_out = torch.empty((N, G), device=x_nhwc.device, dtype=torch.float32)

    BLOCK_C = fgn._choose_block_c(C)
    BLOCK_W = 8 if BLOCK_C <= 64 else 4
    BLOCK_HW = fgn._choose_block_hw(BLOCK_C)
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    n_chunk = fgn._choose_gn_n_chunk(
        N, HW, C, max(x_nhwc.element_size(), y_nhwc.element_size()), is_bwd=False, extra_tensors=1
    )
    n_chunk = max(1, min(n_chunk, 65535 // max(1, n_c_tiles)))
    n_w_tiles = triton.cdiv(W, BLOCK_W)
    SPLIT_H = min(H, 4 if n_w_tiles >= 8 else 8)
    tot_s = SPLIT_H * n_w_tiles
    SPLIT_PAD = triton.next_power_of_2(tot_s)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_warps = fgn._choose_num_warps(BLOCK_C)
    n_hw_tiles = triton.cdiv(HW, BLOCK_HW)

    hdw_buf = torch.empty((n_chunk, H, W, C), device=x_nhwc.device, dtype=out_dtype)
    part_cnt = torch.empty((n_chunk, tot_s), device=x_nhwc.device, dtype=torch.float32)
    part_mean = torch.empty((n_chunk, tot_s, C), device=x_nhwc.device, dtype=torch.float32)
    part_m2 = torch.empty((n_chunk, tot_s, C), device=x_nhwc.device, dtype=torch.float32)

    has_w = gn_w is not None
    has_b = gn_b is not None
    w_arg = _contig(gn_w) if has_w else mean_out
    b_arg = _contig(gn_b) if has_b else mean_out
    eps_f = float(eps)

    merge_warps = fgn._choose_merge_warps(SPLIT_PAD, D_PAD)
    dev = x_nhwc.device
    for n0 in range(0, N, n_chunk):
        n1 = min(n0 + n_chunk, N)
        cn = n1 - n0
        hdw_sl = hdw_buf[:cn]
        pc_sl = part_cnt[:cn]
        pm_sl = part_mean[:cn]
        p2_sl = part_m2[:cn]
        m_sl = mean_out[n0:n1]
        r_sl = rstd_out[n0:n1]

        _fast_triton_launch(
            fgn._nhwc_dw3x3_gn_pass1_kernel,
            (n_w_tiles, SPLIT_H, cn * n_c_tiles),
            (x_nhwc[n0:n1], dw_w_f32, hdw_sl, pc_sl, pm_sl, p2_sl, H, W, C),
            {"N_W_TILES": n_w_tiles, "SPLIT_H": SPLIT_H, "BLOCK_W": BLOCK_W, "BLOCK_C": BLOCK_C, "num_warps": n_warps, "num_stages": 1},
            dev,
        )
        _fast_triton_launch(
            fgn._nhwc_gn_stats_merge_kernel,
            (cn, G),
            (pc_sl, pm_sl, p2_sl, m_sl, r_sl, C, G, C_per_G, eps_f),
            {"SPLIT_HW": tot_s, "SPLIT_PAD": SPLIT_PAD, "D_PAD": D_PAD, "num_warps": merge_warps},
            dev,
        )
        _fast_triton_launch(
            fgn._nhwc_gn_fwd_pass2_kernel,
            (n_hw_tiles, cn, n_c_tiles),
            (hdw_sl, w_arg, b_arg, m_sl, r_sl, y_nhwc[n0:n1], HW, C, G, C_per_G),
            {"HAS_WEIGHT": has_w, "HAS_BIAS": has_b, "GELU_MODE": _GELU_NONE, "BLOCK_HW": BLOCK_HW, "BLOCK_C": BLOCK_C, "num_warps": n_warps},
            dev,
        )

    return y_nhwc, mean_out, rstd_out


def _run_dw3x3_gn_nhwc_bwd_with_dresid(
    dh_nhwc: torch.Tensor,
    dresid_nhwc: torch.Tensor | None,
    x_nhwc: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    needs_dx: bool,
    needs_ddw: bool,
    needs_dgnw: bool,
    needs_dgnb: bool,
    dx_dtype: torch.dtype,
    dx_channels_last: bool,
    dw_w_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from second_opt.vos import fused_gn_gelu as fgn

    N, H, W, C = x_nhwc.shape
    G = int(num_groups)
    C_per_G = C // G
    HW = H * W
    dw_w_f32 = _contig(_resolve_neg(dw_w).reshape(C, 9).to(dtype=torch.float32))
    has_w = gn_w is not None
    has_b = gn_b is not None
    mean_c = _contig(mean)
    rstd_c = _contig(rstd)
    w_arg = _contig(gn_w) if has_w else mean_c
    b_arg = _contig(gn_b) if has_b else mean_c

    BLOCK_C = fgn._choose_block_c(C)
    BLOCK_W = 8 if BLOCK_C <= 64 else 4
    BLOCK_HW = fgn._choose_block_hw(BLOCK_C)
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    n_chunk = fgn._choose_gn_n_chunk(
        N, HW, C, max(x_nhwc.element_size(), dh_nhwc.element_size()), is_bwd=True, extra_tensors=1
    )
    n_chunk = max(1, min(n_chunk, 65535 // max(1, n_c_tiles)))
    n_w_tiles = triton.cdiv(W, BLOCK_W)
    SPLIT_H = min(H, 4 if n_w_tiles >= 8 else 8)
    tot_s = SPLIT_H * n_w_tiles
    SPLIT_PAD = triton.next_power_of_2(tot_s)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_warps = fgn._choose_num_warps(BLOCK_C)
    dw_bwd_warps = 2 if BLOCK_C <= 64 else (4 if BLOCK_C <= 128 else 8)
    n_hw_tiles = triton.cdiv(HW, BLOCK_HW)

    hdw_buf = torch.empty((n_chunk, H, W, C), device=x_nhwc.device, dtype=dh_nhwc.dtype)
    part_ds = torch.empty((n_chunk, tot_s, C), device=x_nhwc.device, dtype=torch.float32)
    part_db = torch.empty((n_chunk, tot_s, C), device=x_nhwc.device, dtype=torch.float32)
    ds_nc = torch.empty((N, C), device=x_nhwc.device, dtype=torch.float32)
    db_nc = torch.empty((N, C), device=x_nhwc.device, dtype=torch.float32)
    c1 = torch.empty((n_chunk, G), device=x_nhwc.device, dtype=torch.float32)
    c2 = torch.empty((n_chunk, G), device=x_nhwc.device, dtype=torch.float32)

    dx_nhwc = torch.empty((N, H, W, C), device=x_nhwc.device, dtype=dx_dtype) if needs_dx else None
    dw_part = torch.empty((N, tot_s, C, 9), device=x_nhwc.device, dtype=torch.float32) if needs_ddw else None
    has_dres = dresid_nhwc is not None

    merge_warps = fgn._choose_merge_warps(SPLIT_PAD, D_PAD)
    dev = x_nhwc.device
    for n0 in range(0, N, n_chunk):
        n1 = min(n0 + n_chunk, N)
        cn = n1 - n0
        x_sl = x_nhwc[n0:n1]
        dh_sl = dh_nhwc[n0:n1]
        hdw_sl = hdw_buf[:cn]
        m_sl = mean_c[n0:n1]
        r_sl = rstd_c[n0:n1]
        pds_sl = part_ds[:cn]
        pdb_sl = part_db[:cn]
        c1_sl = c1[:cn]
        c2_sl = c2[:cn]

        _fast_triton_launch(
            fgn._nhwc_dw3x3_gn_bwd_pass1_kernel,
            (n_w_tiles, SPLIT_H, cn * n_c_tiles),
            (dh_sl, x_sl, dw_w_f32, m_sl, r_sl, hdw_sl, pds_sl, pdb_sl, H, W, C, G, C_per_G),
            {"N_W_TILES": n_w_tiles, "SPLIT_H": SPLIT_H, "BLOCK_W": BLOCK_W, "BLOCK_C": BLOCK_C, "num_warps": n_warps, "num_stages": 1},
            dev,
        )
        _fast_triton_launch(
            fgn._nhwc_gn_bwd_reduce_c1c2_kernel,
            (cn, G),
            (pds_sl, pdb_sl, w_arg, ds_nc[n0:n1], db_nc[n0:n1], c1_sl, c2_sl, HW, C, G, C_per_G),
            {"HAS_WEIGHT": has_w, "SPLIT_HW": tot_s, "SPLIT_PAD": SPLIT_PAD, "D_PAD": D_PAD, "num_warps": merge_warps},
            dev,
        )
        if needs_dx or needs_ddw:
            _fast_triton_launch(
                fgn._nhwc_gn_bwd_pass2_dx_kernel,
                (n_hw_tiles, cn, n_c_tiles),
                (dh_sl, hdw_sl, w_arg, b_arg, m_sl, r_sl, c1_sl, c2_sl, hdw_sl, HW, C, G, C_per_G),
                {"HAS_WEIGHT": has_w, "HAS_BIAS": has_b, "GELU_MODE": _GELU_NONE, "BLOCK_HW": BLOCK_HW, "BLOCK_C": BLOCK_C, "STREAM_OUT": False, "num_warps": n_warps},
                dev,
            )
            if dx_nhwc is not None:
                dres_sl = dresid_nhwc[n0:n1] if dresid_nhwc is not None else hdw_sl
                _fast_triton_launch(
                    _nhwc_dw3x3_bwd_dx_dresid_kernel,
                    (n_w_tiles, SPLIT_H, cn * n_c_tiles),
                    (hdw_sl, dw_w_f32, dres_sl, dx_nhwc[n0:n1], H, W, C),
                    {"HAS_DRESID": has_dres, "SPLIT_H": SPLIT_H, "BLOCK_W": BLOCK_W, "BLOCK_C": BLOCK_C, "num_warps": dw_bwd_warps, "num_stages": 1},
                    dev,
                )
            if dw_part is not None:
                _fast_triton_launch(
                    fgn._nhwc_dw3x3_bwd_ddw_kernel,
                    (n_w_tiles, SPLIT_H, cn * n_c_tiles),
                    (hdw_sl, x_sl, dw_part[n0:n1], H, W, C),
                    {"N_W_TILES": n_w_tiles, "SPLIT_H": SPLIT_H, "BLOCK_W": BLOCK_W, "BLOCK_C": BLOCK_C, "num_warps": n_warps, "num_stages": 1},
                    dev,
                )

    eff_dgnw = bool(needs_dgnw and has_w)
    eff_dgnb = bool(needs_dgnb and has_b)
    if eff_dgnw or eff_dgnb:
        dgnw_out = torch.empty((C,), device=dev, dtype=gn_w.dtype) if eff_dgnw else torch.empty((0,), device=dev, dtype=torch.float32)
        dgnb_out = torch.empty((C,), device=dev, dtype=gn_b.dtype) if eff_dgnb else torch.empty((0,), device=dev, dtype=torch.float32)
        _fast_triton_launch(
            fgn._nhwc_gn_bwd_dwdb_kernel,
            (triton.cdiv(C, 64),),
            (ds_nc, db_nc, dgnw_out if eff_dgnw else mean_c, dgnb_out if eff_dgnb else mean_c, N, C),
            {"NEEDS_DW": eff_dgnw, "NEEDS_DB": eff_dgnb, "BLOCK_C": 64, "num_warps": 2},
            dev,
        )
    else:
        dgnw_out = torch.empty((0,), device=x_nhwc.device, dtype=torch.float32)
        dgnb_out = torch.empty((0,), device=x_nhwc.device, dtype=torch.float32)

    if dw_part is not None:
        ddw_sum = dw_part.sum(dim=(0, 1))
        ddw_out = _alloc_4d_layout(
            (int(dw_w.shape[0]), int(dw_w.shape[1]), int(dw_w.shape[2]), int(dw_w.shape[3])),
            device=dw_w.device,
            dtype=dw_w.dtype,
            channels_last=dw_w_channels_last,
        )
        ddw_out.view(C, 9).copy_(ddw_sum)
    else:
        ddw_out = torch.empty((0,), device=dw_w.device, dtype=dw_w.dtype)

    if dx_nhwc is not None:
        dx_out = _enforce_exact_4d_layout(dx_nhwc.permute(0, 3, 1, 2), channels_last=dx_channels_last)
    else:
        dx_out = torch.empty((0,), device=x_nhwc.device, dtype=dx_dtype)

    return dx_out, ddw_out, dgnw_out, dgnb_out


def _validate_convnext_fwd(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    pw1_w: torch.Tensor,
    pw2_w: torch.Tensor,
    num_groups: int,
    comp_dtype_code: int,
) -> tuple[Any, Any, Any, Any, Any, torch.dtype, torch.dtype]:
    _check_supported_fp_tensors(x, dw_w, gn_w, gn_b, pw1_w, pw2_w)
    if x.ndim != 4 or dw_w.ndim != 4 or pw1_w.ndim != 4 or pw2_w.ndim != 4:
        raise ValueError("Expected 4D tensors for x, dw_w, pw1_w, and pw2_w")
    dev = x.device
    for name, t in (("dw_w", dw_w), ("gn_w", gn_w), ("gn_b", gn_b), ("pw1_w", pw1_w), ("pw2_w", pw2_w)):
        if t is not None and t.device != dev:
            raise ValueError(f"Device mismatch: x on {dev} vs {name} on {t.device}")
    N, C, H, W = x.shape
    G = int(num_groups)
    if C <= 0 or G <= 0 or (C % G) != 0:
        raise ValueError(f"Invalid channels/groups: C={C}, num_groups={G}")
    if dw_w.shape != (C, 1, 3, 3):
        raise ValueError(f"Expected dw_w shape {(C, 1, 3, 3)}, got {tuple(dw_w.shape)}")
    if gn_w is not None and gn_w.shape != (C,):
        raise ValueError(f"Expected gn_w shape {(C,)}, got {tuple(gn_w.shape)}")
    if gn_b is not None and gn_b.shape != (C,):
        raise ValueError(f"Expected gn_b shape {(C,)}, got {tuple(gn_b.shape)}")
    M_mid = pw1_w.shape[0]
    if M_mid <= 0 or pw1_w.shape[1:] != (C, 1, 1) or pw2_w.shape != (C, M_mid, 1, 1):
        raise ValueError(
            f"Invalid pw1_w/pw2_w shapes for C={C}: pw1_w={tuple(pw1_w.shape)}, pw2_w={tuple(pw2_w.shape)}"
        )
    comp_dt = _check_dtype_code(comp_dtype_code)
    # On CUDA, `ConvNeXtBlock2D` calls `fgn.fused_convnext_pw_mlp_resid` returning `comp_dt`;
    # on CPU, `ConvNeXtBlock2D` returns `x + pw2_out` (`torch.promote_types(x.dtype, comp_dt)`).
    out_dt = comp_dt if x.device.type == "cuda" else torch.promote_types(x.dtype, comp_dt)
    return N, C, H, W, M_mid, comp_dt, out_dt


def _convnext_can_use_triton_dw(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    pw1_w: torch.Tensor,
    pw2_w: torch.Tensor,
    C: Any,
    H: Any,
    W: Any,
    comp_dt: torch.dtype,
) -> bool:
    return bool(
        _HAS_TRITON
        and x.is_cuda
        and x.dtype in _AMP_ELIGIBLE_DTYPES
        and dw_w.dtype in _AMP_ELIGIBLE_DTYPES
        and pw1_w.dtype in _AMP_ELIGIBLE_DTYPES
        and pw2_w.dtype in _AMP_ELIGIBLE_DTYPES
        and (gn_w is None or gn_w.dtype in _AMP_ELIGIBLE_DTYPES)
        and (gn_b is None or gn_b.dtype in _AMP_ELIGIBLE_DTYPES)
        and comp_dt in _AMP_ELIGIBLE_DTYPES
        and (H * W * C <= (1 << 31) - 1)
        and (((W + 3) // 4) <= (1 << 31) - 1)
    )


def _convnext_uses_triton_pw(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    pw1_w: torch.Tensor,
    pw2_w: torch.Tensor,
    N: Any,
    C: Any,
    H: Any,
    W: Any,
    M_mid: Any,
    comp_dt: torch.dtype,
) -> bool:
    if not _convnext_can_use_triton_dw(x, dw_w, gn_w, gn_b, pw1_w, pw2_w, C, H, W, comp_dt):
        return False
    from second_opt.vos import fused_gn_gelu as fgn

    return bool(
        C in fgn._CONVNEXT_PW_SUPPORTED_C
        and C <= 64
        and 16 <= M_mid <= 512
        and (M_mid % 16 == 0)
        and N > 0
        and H > 0
        and W > 0
        and ((N * H * W) % 16 == 0)
    )


@torch.library.custom_op("gb300_5b::convnext_block2d_fwd", mutates_args=())
def _convnext_block2d_fwd_op(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    pw1_w: torch.Tensor,
    pw2_w: torch.Tensor,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    comp_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W, M_mid, comp_dt, out_dt = _validate_convnext_fwd(
        x, dw_w, gn_w, gn_b, pw1_w, pw2_w, num_groups, comp_dtype_code
    )
    M = N * H * W
    approx_str = "tanh" if int(gelu_mode) == _GELU_TANH else "none"
    use_triton_pw = _convnext_uses_triton_pw(x, dw_w, gn_w, gn_b, pw1_w, pw2_w, N, C, H, W, M_mid, comp_dt)

    if N == 0 or H == 0 or W == 0:
        return (
            _alloc_4d_layout((N, C, H, W), device=x.device, dtype=out_dt, channels_last=out_channels_last),
            _alloc_4d_layout((N, C, H, W), device=x.device, dtype=comp_dt, channels_last=True),
            torch.empty((0, M_mid), device=x.device, dtype=comp_dt),
            torch.zeros((N, int(num_groups)), device=x.device, dtype=torch.float32),
            torch.zeros((N, int(num_groups)), device=x.device, dtype=torch.float32),
        )

    if (
        not _is_fake_or_compiling(x, dw_w, gn_w, gn_b, pw1_w, pw2_w)
        and _convnext_can_use_triton_dw(x, dw_w, gn_w, gn_b, pw1_w, pw2_w, C, H, W, comp_dt)
    ):
        from second_opt.vos import fused_gn_gelu as fgn

        with torch.cuda.device(x.device):
            x_raw_r = _resolve_neg(x)
            dw_c = _resolve_neg(dw_w)
            pw1_c_in = _resolve_neg(pw1_w)
            pw2_c_in = _resolve_neg(pw2_w)
            x_raw_nhwc = _to_nhwc_contiguous_4d(x_raw_r)
            h_nhwc, mean, rstd = _run_dw3x3_gn_nhwc_fwd(x_raw_nhwc, dw_c, gn_w, gn_b, num_groups, eps, comp_dt)
            h_4d_cl = _enforce_exact_4d_layout(h_nhwc.permute(0, 3, 1, 2), channels_last=True)

            if use_triton_pw:
                xc = x_raw_r if x_raw_r.dtype == comp_dt else x_raw_r.to(dtype=comp_dt)
                eff_gm = _GELU_EXACT if int(gelu_mode) == _GELU_NONE else int(gelu_mode)
                pw_fwd_fn = (
                    getattr(fgn._convnext_pw_mlp_resid_fwd_op, "_init_fn", fgn._convnext_pw_mlp_resid_fwd_op)
                    if _can_use_fast_eager(h_4d_cl, xc, pw1_c_in, pw2_c_in)
                    else fgn._convnext_pw_mlp_resid_fwd_op
                )
                y_out = pw_fwd_fn(
                    h_4d_cl, xc, pw1_c_in, pw2_c_in, eff_gm, fgn._DTYPE_TO_CODE[comp_dt], out_channels_last
                )
                y_out = _enforce_exact_4d_layout(y_out, channels_last=out_channels_last)
                return y_out, h_4d_cl, torch.empty((0, M_mid), device=x.device, dtype=comp_dt), mean, rstd

            # C > 64: NHWC Tensor-Core cuBLASLt `addmm(beta=1.0)` epilogue (0 `pw2_out` HBM, 0 add kernel!)
            w1_2d = _contig((pw1_c_in if pw1_c_in.dtype == comp_dt else pw1_c_in.to(dtype=comp_dt)).reshape(M_mid, C))
            w2_2d = _contig((pw2_c_in if pw2_c_in.dtype == comp_dt else pw2_c_in.to(dtype=comp_dt)).reshape(C, M_mid))

            h_2d = h_nhwc.view(M, C)
            x_nhwc_comp = x_raw_nhwc if x_raw_nhwc.dtype == comp_dt else x_raw_nhwc.to(dtype=comp_dt)
            x_2d = x_nhwc_comp.view(M, C)
            z_2d = torch.mm(h_2d, w1_2d.t())
            a_2d = F.gelu(z_2d, approximate=approx_str)
            y_2d = torch.addmm(x_2d, a_2d, w2_2d.t(), beta=1.0, alpha=1.0)
            y_out = _enforce_exact_4d_layout(y_2d.view(N, H, W, C).permute(0, 3, 1, 2), channels_last=out_channels_last)
            return y_out, h_4d_cl, z_2d, mean, rstd

    # CPU / FP64 / >2^31 reference fallback: matches `ConvNeXtBlock2D.forward` AMP compute dtypes 1:1!
    gn_dt = torch.float64 if comp_dt == torch.float64 else torch.float32
    dw_dt = torch.float64 if comp_dt == torch.float64 else (torch.float32 if x.device.type == "cuda" else comp_dt)
    h_dw = F.conv2d(_cast_fp_if_needed(_resolve_neg(x), dw_dt), _cast_fp_if_needed(_resolve_neg(dw_w), dw_dt), None, stride=1, padding=1, groups=C)
    gn_wf = _resolve_neg(gn_w).to(gn_dt) if gn_w is not None else None
    gn_bf = _resolve_neg(gn_b).to(gn_dt) if gn_b is not None else None
    h_gn, mean_gn, rstd_gn = torch.ops.aten.native_group_norm(
        _contig(h_dw.to(gn_dt)), gn_wf, gn_bf, int(N), int(C), int(H * W), int(num_groups), float(eps)
    )
    h = h_gn.to(dtype=comp_dt)
    w1c = _cast_fp_if_needed(_resolve_neg(pw1_w), comp_dt)
    w2c = _cast_fp_if_needed(_resolve_neg(pw2_w), comp_dt)
    z = F.conv2d(h, w1c)
    pw2_out = F.conv2d(F.gelu(z, approximate=approx_str), w2c)
    x_resid_base = _resolve_neg(x)
    if x.device.type == "cuda" and x_resid_base.dtype != comp_dt:
        x_resid_base = x_resid_base.to(dtype=comp_dt)
    x_add = x_resid_base.to(dtype=out_dt) if x_resid_base.dtype != out_dt else x_resid_base
    y = x_add + (pw2_out.to(dtype=out_dt) if pw2_out.dtype != out_dt else pw2_out)
    return (
        _enforce_exact_4d_layout(y, channels_last=out_channels_last),
        _enforce_exact_4d_layout(h, channels_last=True),
        _to_nhwc_contiguous_4d(z).view(M, M_mid),
        mean_gn.to(dtype=torch.float32),
        rstd_gn.to(dtype=torch.float32),
    )


@_convnext_block2d_fwd_op.register_fake
def _(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    pw1_w: torch.Tensor,
    pw2_w: torch.Tensor,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    comp_dtype_code: int,
    out_channels_last: bool,
):
    N, C, H, W, M_mid, comp_dt, out_dt = _validate_convnext_fwd(
        x, dw_w, gn_w, gn_b, pw1_w, pw2_w, num_groups, comp_dtype_code
    )
    use_triton_pw = _convnext_uses_triton_pw(x, dw_w, gn_w, gn_b, pw1_w, pw2_w, N, C, H, W, M_mid, comp_dt)
    z_rows = 0 if use_triton_pw else (N * H * W)
    return (
        _alloc_4d_layout((N, C, H, W), device=x.device, dtype=out_dt, channels_last=out_channels_last),
        _alloc_4d_layout((N, C, H, W), device=x.device, dtype=comp_dt, channels_last=True),
        torch.empty((z_rows, M_mid), device=x.device, dtype=comp_dt),
        torch.empty((N, int(num_groups)), device=x.device, dtype=torch.float32),
        torch.empty((N, int(num_groups)), device=x.device, dtype=torch.float32),
    )


def _validate_convnext_bwd(
    dy: torch.Tensor,
    x: torch.Tensor | None,
    h_saved: torch.Tensor,
    z_saved: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    pw1_w: torch.Tensor,
    pw2_w: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    comp_dtype_code: int,
    x_dtype_code: int,
) -> tuple[Any, Any, Any, Any, Any, torch.dtype, torch.dtype]:
    x_ref = x if x is not None else h_saved
    N, C, H, W, M_mid, comp_dt, _out_dt = _validate_convnext_fwd(
        x_ref, dw_w, gn_w, gn_b, pw1_w, pw2_w, num_groups, comp_dtype_code
    )
    x_dt = x.dtype if x is not None else _check_dtype_code(x_dtype_code)
    dev = h_saved.device
    if x is not None and (x.device != dev or x.shape != h_saved.shape):
        raise ValueError(f"x shape/device {tuple(x.shape)} on {x.device} does not match h_saved {tuple(h_saved.shape)} on {dev}")
    for name, t in (("dy", dy), ("h_saved", h_saved), ("z_saved", z_saved), ("mean", mean), ("rstd", rstd)):
        if t.device != dev:
            raise ValueError(f"Device mismatch: h_saved on {dev} vs {name} on {t.device}")
    if dy.shape != (N, C, H, W):
        raise ValueError(f"dy.shape={tuple(dy.shape)} does not match {(N, C, H, W)}")
    if h_saved.shape != (N, C, H, W):
        raise ValueError(f"h_saved.shape={tuple(h_saved.shape)} does not match {(N, C, H, W)}")
    if mean.shape != (N, int(num_groups)) or rstd.shape != (N, int(num_groups)):
        raise ValueError(
            f"Invalid GroupNorm stats shapes: mean={tuple(mean.shape)}, rstd={tuple(rstd.shape)}, expected {(N, int(num_groups))}"
        )
    M = N * H * W
    if z_saved.ndim == 2:
        if z_saved.shape[1] != M_mid or (z_saved.shape[0] != 0 and z_saved.shape[0] != M):
            raise ValueError(f"Invalid z_saved shape {tuple(z_saved.shape)} vs expected (0 | {M}, {M_mid})")
    elif z_saved.numel() != 0:
        raise ValueError(f"Invalid z_saved shape {tuple(z_saved.shape)}")
    return N, C, H, W, M_mid, comp_dt, x_dt


def _differentiable_gn_bwd_core(
    dy_gn: torch.Tensor,
    h_in: torch.Tensor,
    w_f: torch.Tensor | None,
    b_f: torch.Tensor | None,
    G: int,
    eps: float,
    needs_dh: bool,
    needs_dw: bool,
    needs_db: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    N, C, H, W = h_in.shape
    M_g = (C // int(G)) * H * W
    h_g = h_in.reshape(N, int(G), M_g)
    mean_g = h_g.mean(dim=-1, keepdim=True)
    diff_g = h_g - mean_g
    rstd_g = torch.rsqrt((diff_g * diff_g).mean(dim=-1, keepdim=True) + float(eps))
    x_hat_g = diff_g * rstd_g
    x_hat = x_hat_g.reshape(N, C, H, W)
    dw_f = (dy_gn * x_hat).sum(dim=(0, 2, 3)) if (needs_dw and w_f is not None) else None
    db_f = dy_gn.sum(dim=(0, 2, 3)) if (needs_db and b_f is not None) else None
    if needs_dh:
        dy_hat = (dy_gn * w_f.view(1, C, 1, 1)) if w_f is not None else dy_gn
        dy_hat_g = dy_hat.reshape(N, int(G), M_g)
        c1 = dy_hat_g.mean(dim=-1, keepdim=True)
        c2 = (dy_hat_g * x_hat_g).mean(dim=-1, keepdim=True)
        dh_f = (rstd_g * (dy_hat_g - c1 - x_hat_g * c2)).reshape(N, C, H, W)
    else:
        dh_f = None
    return dh_f, dw_f, db_f


@torch.library.custom_op("gb300_5b::convnext_block2d_bwd", mutates_args=())
def _convnext_block2d_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor | None,
    h_saved: torch.Tensor,
    z_saved: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    pw1_w: torch.Tensor,
    pw2_w: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    comp_dtype_code: int,
    x_dtype_code: int,
    needs_dx: bool,
    needs_ddw: bool,
    needs_dgnw: bool,
    needs_dgnb: bool,
    needs_dpw1: bool,
    needs_dpw2: bool,
    dx_channels_last: bool,
    dw_w_channels_last: bool,
    pw1_channels_last: bool,
    pw2_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W, M_mid, comp_dt, x_dt = _validate_convnext_bwd(
        dy, x, h_saved, z_saved, dw_w, gn_w, gn_b, pw1_w, pw2_w, mean, rstd, num_groups, comp_dtype_code, x_dtype_code
    )
    M = N * H * W
    dev = h_saved.device

    if N == 0 or H == 0 or W == 0:
        dx = (
            _alloc_4d_layout((N, C, H, W), device=dev, dtype=x_dt, channels_last=dx_channels_last).zero_()
            if needs_dx
            else torch.empty((0,), device=dev, dtype=x_dt)
        )
        ddw = (
            _alloc_4d_layout(
                (int(dw_w.shape[0]), int(dw_w.shape[1]), int(dw_w.shape[2]), int(dw_w.shape[3])),
                device=dw_w.device,
                dtype=dw_w.dtype,
                channels_last=dw_w_channels_last,
            ).zero_()
            if needs_ddw
            else torch.empty((0,), device=dw_w.device, dtype=dw_w.dtype)
        )
        dgnw = torch.zeros_like(gn_w) if (needs_dgnw and gn_w is not None) else torch.empty((0,), device=dev, dtype=torch.float32)
        dgnb = torch.zeros_like(gn_b) if (needs_dgnb and gn_b is not None) else torch.empty((0,), device=dev, dtype=torch.float32)
        dpw1 = _view_weight_grad_matching_param(torch.zeros((M_mid, C), device=pw1_w.device, dtype=pw1_w.dtype), pw1_w) if needs_dpw1 else torch.empty((0,), device=pw1_w.device, dtype=pw1_w.dtype)
        dpw2 = _view_weight_grad_matching_param(torch.zeros((C, M_mid), device=pw2_w.device, dtype=pw2_w.dtype), pw2_w) if needs_dpw2 else torch.empty((0,), device=pw2_w.device, dtype=pw2_w.dtype)
        return dx, ddw, dgnw, dgnb, dpw1, dpw2

    needs_dh = bool(needs_dx or needs_ddw or needs_dgnw or needs_dgnb)
    if needs_dh and x is None:
        raise ValueError("ConvNeXt backward requires `x` when `needs_dh` is True")

    if (
        not torch.is_grad_enabled()
        and not _is_fake_or_compiling(dy, x, h_saved, z_saved, dw_w, gn_w, gn_b, pw1_w, pw2_w, mean, rstd)
        and _convnext_can_use_triton_dw(
            x if x is not None else h_saved, dw_w, gn_w, gn_b, pw1_w, pw2_w, C, H, W, comp_dt
        )
    ):
        from second_opt.vos import fused_gn_gelu as fgn

        with torch.cuda.device(dev):
            dy_comp = _resolve_neg(dy if dy.dtype == comp_dt else dy.to(dtype=comp_dt))
            dy_nhwc = _to_nhwc_contiguous_4d(dy_comp)
            dy_4d_cl = dy_nhwc.permute(0, 3, 1, 2)
            h_sav_r = _resolve_neg(h_saved)
            pw1_r = _resolve_neg(pw1_w)
            pw2_r = _resolve_neg(pw2_w)

            if z_saved.numel() == 0:
                eff_gm = _GELU_EXACT if int(gelu_mode) == _GELU_NONE else int(gelu_mode)
                pw_bwd_fn = (
                    getattr(fgn._convnext_pw_mlp_resid_bwd_op, "_init_fn", fgn._convnext_pw_mlp_resid_bwd_op)
                    if _can_use_fast_eager(dy_4d_cl, h_sav_r, pw1_r, pw2_r)
                    else fgn._convnext_pw_mlp_resid_bwd_op
                )
                dh_4d, dpw1_raw, dpw2_raw = pw_bwd_fn(
                    dy_4d_cl, h_sav_r, pw1_r, pw2_r, eff_gm, fgn._DTYPE_TO_CODE[comp_dt],
                    needs_dh, needs_dpw1, needs_dpw2, True, pw1_channels_last, pw2_channels_last,
                )
                dh_nhwc = _to_nhwc_contiguous_4d(dh_4d) if needs_dh else dy_nhwc
                dpw1_out = _view_weight_grad_matching_param(dpw1_raw.reshape(M_mid, C), pw1_w) if needs_dpw1 else dpw1_raw
                dpw2_out = _view_weight_grad_matching_param(dpw2_raw.reshape(C, M_mid), pw2_w) if needs_dpw2 else dpw2_raw
            else:
                dy_2d = dy_nhwc.view(M, C)
                h_2d = _to_nhwc_contiguous_4d(h_sav_r).view(M, C)
                w1_2d = _contig((pw1_r if pw1_r.dtype == comp_dt else pw1_r.to(dtype=comp_dt)).reshape(M_mid, C))
                w2_2d = _contig((pw2_r if pw2_r.dtype == comp_dt else pw2_r.to(dtype=comp_dt)).reshape(C, M_mid))
                z_sav_c = _contig(z_saved)

                need_dz = bool(needs_dh or needs_dpw1)
                da_2d = torch.mm(dy_2d, w2_2d) if need_dz else z_sav_c
                a_2d = torch.empty_like(z_sav_c) if needs_dpw2 else z_sav_c
                dz_2d = torch.empty_like(z_sav_c) if need_dz else z_sav_c

                if needs_dpw2 or need_dz:
                    E = int(M * M_mid)
                    BLOCK_E = 1024
                    _fast_triton_launch(
                        _gelu_act_and_bwd_kernel,
                        (triton.cdiv(E, BLOCK_E),),
                        (z_sav_c, da_2d, a_2d, dz_2d, E),
                        {
                            "TANH_APPROX": (int(gelu_mode) == _GELU_TANH),
                            "WRITE_A": needs_dpw2,
                            "WRITE_DZ": need_dz,
                            "BLOCK_E": BLOCK_E,
                            "num_warps": 4,
                        },
                        dev,
                    )

                if needs_dpw2:
                    dpw2_2d = torch.mm(dy_2d.t(), a_2d)
                    dpw2_out = _view_weight_grad_matching_param(dpw2_2d, pw2_w)
                else:
                    dpw2_out = torch.empty((0,), device=pw2_w.device, dtype=pw2_w.dtype)

                if needs_dpw1:
                    dpw1_2d = torch.mm(dz_2d.t(), h_2d)
                    dpw1_out = _view_weight_grad_matching_param(dpw1_2d, pw1_w)
                else:
                    dpw1_out = torch.empty((0,), device=pw1_w.device, dtype=pw1_w.dtype)

                dh_nhwc = torch.mm(dz_2d, w1_2d).view(N, H, W, C) if needs_dh else dy_nhwc

            if needs_dh:
                assert x is not None
                x_raw_nhwc = _to_nhwc_contiguous_4d(_resolve_neg(x))
                dres_nhwc = (dy_nhwc if dy_nhwc.dtype == x_dt else dy_nhwc.to(dtype=x_dt)) if needs_dx else None
                dx_out, ddw_out, dgnw_out, dgnb_out = _run_dw3x3_gn_nhwc_bwd_with_dresid(
                    dh_nhwc, dres_nhwc, x_raw_nhwc, dw_w, gn_w, gn_b, mean, rstd,
                    num_groups, needs_dx, needs_ddw, needs_dgnw, needs_dgnb,
                    x_dt, dx_channels_last, dw_w_channels_last,
                )
            else:
                dx_out = torch.empty((0,), device=dev, dtype=x_dt)
                ddw_out = torch.empty((0,), device=dw_w.device, dtype=dw_w.dtype)
                dgnw_out = torch.empty((0,), device=dev, dtype=torch.float32)
                dgnb_out = torch.empty((0,), device=dev, dtype=torch.float32)

            return dx_out, ddw_out, dgnw_out, dgnb_out, dpw1_out, dpw2_out

    # Exact analytical backward fallback (CPU / FP64 gradcheck — matches `ConvNeXtBlock2D` AMP dtypes 1:1!)
    approx_str = "tanh" if int(gelu_mode) == _GELU_TANH else "none"
    gn_dt = torch.float64 if comp_dt == torch.float64 else torch.float32
    dw_dt = torch.float64 if comp_dt == torch.float64 else (torch.float32 if dev.type == "cuda" else comp_dt)
    pw1_c = _cast_fp_if_needed(_resolve_neg(pw1_w), comp_dt)
    pw2_c = _cast_fp_if_needed(_resolve_neg(pw2_w), comp_dt)
    dy_c = _cast_fp_if_needed(_resolve_neg(dy), comp_dt)

    if needs_dh:
        assert x is not None
        x_c = _cast_fp_if_needed(_resolve_neg(x), dw_dt)
        dw_c = _cast_fp_if_needed(_resolve_neg(dw_w), dw_dt)
        gnw_f = _resolve_neg(gn_w).to(gn_dt) if gn_w is not None else None
        gnb_f = _resolve_neg(gn_b).to(gn_dt) if gn_b is not None else None
        raw_hdw_c = F.conv2d(x_c, dw_c, None, stride=1, padding=1, groups=C)
        raw_hdw_gn = _contig(raw_hdw_c.to(gn_dt))
        h_gn_f, mean_ref, rstd_ref = torch.ops.aten.native_group_norm(
            raw_hdw_gn, gnw_f, gnb_f, N, C, H * W, int(num_groups), float(eps)
        )
        h_gn_c = h_gn_f.to(comp_dt)
    else:
        x_c = dw_c = gnw_f = gnb_f = raw_hdw_gn = mean_ref = rstd_ref = None
        h_gn_c = _resolve_neg(h_saved).to(comp_dt) if h_saved.dtype != comp_dt else _resolve_neg(h_saved)

    z_c = F.conv2d(h_gn_c, pw1_c)
    a_c = F.gelu(z_c, approximate=approx_str)

    da_c, dpw2_raw, _ = torch.ops.aten.convolution_backward(
        dy_c, a_c, pw2_c, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1,
        [bool(needs_dh or needs_dpw1), needs_dpw2, False],
    )
    if needs_dh or needs_dpw1:
        dz_c = torch.ops.aten.gelu_backward(da_c, z_c, approximate=approx_str)
        dh_gn_c, dpw1_raw, _ = torch.ops.aten.convolution_backward(
            dz_c, h_gn_c, pw1_c, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1,
            [needs_dh, needs_dpw1, False],
        )
    else:
        dh_gn_c = None
        dpw1_raw = None

    if needs_dh and dh_gn_c is not None:
        assert raw_hdw_gn is not None and mean_ref is not None and rstd_ref is not None and x_c is not None and dw_c is not None
        if torch.is_grad_enabled():
            dhdw_gn, dgnw_f, dgnb_f = _differentiable_gn_bwd_core(
                dh_gn_c.to(gn_dt),
                raw_hdw_gn,
                gnw_f,
                gnb_f,
                int(num_groups),
                float(eps),
                bool(needs_dx or needs_ddw),
                bool(needs_dgnw and gnw_f is not None),
                bool(needs_dgnb and gnb_f is not None),
            )
        else:
            dhdw_gn, dgnw_f, dgnb_f = torch.ops.aten.native_group_norm_backward(
                _contig(dh_gn_c.to(gn_dt)), raw_hdw_gn, mean_ref, rstd_ref, gnw_f,
                N, C, H * W, int(num_groups),
                [bool(needs_dx or needs_ddw), bool(needs_dgnw and gnw_f is not None), bool(needs_dgnb and gnb_f is not None)],
            )
        if needs_dx or needs_ddw:
            assert dhdw_gn is not None
            dx_dw_c, ddw_c, _ = torch.ops.aten.convolution_backward(
                dhdw_gn.to(dw_dt), x_c, dw_c, None, [1, 1], [1, 1], [1, 1], False, [0, 0], C,
                [needs_dx, needs_ddw, False],
            )
        else:
            dx_dw_c, ddw_c = None, None
    else:
        dx_dw_c = ddw_c = dgnw_f = dgnb_f = None

    if needs_dx:
        dy_base = dy_c if dev.type == "cuda" else _resolve_neg(dy)
        dy_x = dy_base.to(dtype=x_dt) if dy_base.dtype != x_dt else dy_base
        if dx_dw_c is not None:
            dx_dw_x = dx_dw_c.to(dtype=x_dt) if dx_dw_c.dtype != x_dt else dx_dw_c
            dx_tot = dx_dw_x + dy_x
        else:
            dx_tot = dy_x
        dx = _enforce_exact_4d_layout(dx_tot, channels_last=dx_channels_last)
    else:
        dx = torch.empty((0,), device=dev, dtype=x_dt)
    ddw = (
        _enforce_exact_4d_layout(ddw_c.to(dtype=dw_w.dtype), channels_last=dw_w_channels_last)
        if (needs_ddw and ddw_c is not None)
        else torch.empty((0,), device=dw_w.device, dtype=dw_w.dtype)
    )
    dgnw = dgnw_f.to(dtype=gn_w.dtype) if (needs_dgnw and gn_w is not None and dgnw_f is not None) else torch.empty((0,), device=dev, dtype=torch.float32)
    dgnb = dgnb_f.to(dtype=gn_b.dtype) if (needs_dgnb and gn_b is not None and dgnb_f is not None) else torch.empty((0,), device=dev, dtype=torch.float32)
    dpw1 = _view_weight_grad_matching_param(dpw1_raw.reshape(M_mid, C), pw1_w) if (needs_dpw1 and dpw1_raw is not None) else torch.empty((0,), device=pw1_w.device, dtype=pw1_w.dtype)
    dpw2 = _view_weight_grad_matching_param(dpw2_raw.reshape(C, M_mid), pw2_w) if (needs_dpw2 and dpw2_raw is not None) else torch.empty((0,), device=pw2_w.device, dtype=pw2_w.dtype)
    return dx, ddw, dgnw, dgnb, dpw1, dpw2


@_convnext_block2d_bwd_op.register_fake
def _(
    dy: torch.Tensor,
    x: torch.Tensor | None,
    h_saved: torch.Tensor,
    z_saved: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    pw1_w: torch.Tensor,
    pw2_w: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    comp_dtype_code: int,
    x_dtype_code: int,
    needs_dx: bool,
    needs_ddw: bool,
    needs_dgnw: bool,
    needs_dgnb: bool,
    needs_dpw1: bool,
    needs_dpw2: bool,
    dx_channels_last: bool,
    dw_w_channels_last: bool,
    pw1_channels_last: bool,
    pw2_channels_last: bool,
):
    N, C, H, W, M_mid, _comp_dt, x_dt = _validate_convnext_bwd(
        dy, x, h_saved, z_saved, dw_w, gn_w, gn_b, pw1_w, pw2_w, mean, rstd, num_groups, comp_dtype_code, x_dtype_code
    )
    dev = h_saved.device
    dx = (
        _alloc_4d_layout((N, C, H, W), device=dev, dtype=x_dt, channels_last=dx_channels_last)
        if needs_dx
        else torch.empty((0,), device=dev, dtype=x_dt)
    )
    ddw = (
        _alloc_4d_layout(
            (dw_w.shape[0], dw_w.shape[1], dw_w.shape[2], dw_w.shape[3]),
            device=dw_w.device,
            dtype=dw_w.dtype,
            channels_last=dw_w_channels_last,
        )
        if needs_ddw
        else torch.empty((0,), device=dw_w.device, dtype=dw_w.dtype)
    )
    dgnw = torch.empty_like(gn_w) if (needs_dgnw and gn_w is not None) else torch.empty((0,), device=dev, dtype=torch.float32)
    dgnb = torch.empty_like(gn_b) if (needs_dgnb and gn_b is not None) else torch.empty((0,), device=dev, dtype=torch.float32)
    dpw1 = _view_weight_grad_matching_param(torch.empty((M_mid, C), device=pw1_w.device, dtype=pw1_w.dtype), pw1_w) if needs_dpw1 else torch.empty((0,), device=pw1_w.device, dtype=pw1_w.dtype)
    dpw2 = _view_weight_grad_matching_param(torch.empty((C, M_mid), device=pw2_w.device, dtype=pw2_w.dtype), pw2_w) if needs_dpw2 else torch.empty((0,), device=pw2_w.device, dtype=pw2_w.dtype)
    return dx, ddw, dgnw, dgnb, dpw1, dpw2


def _convnext_block2d_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x, dw_w, gn_w, gn_b, pw1_w, pw2_w, num_groups, eps, gelu_mode, comp_dtype_code, _out_cl = inputs
    _y, h_saved, z_saved, mean, rstd = output
    ctx.mark_non_differentiable(h_saved, z_saved, mean, rstd)
    ctx.set_materialize_grads(False)
    needs_dh = bool(
        ctx.needs_input_grad[0]
        or ctx.needs_input_grad[1]
        or (ctx.needs_input_grad[2] and gn_w is not None)
        or (ctx.needs_input_grad[3] and gn_b is not None)
    )
    # Only save `x` when `needs_dh` is True so post-forward `x.add_(1.0)` on pw-only bwd never trips version checks!
    ctx.save_for_backward(x if needs_dh else None, h_saved, z_saved, dw_w, gn_w, gn_b, pw1_w, pw2_w, mean, rstd)
    ctx.num_groups = int(num_groups)
    ctx.eps = float(eps)
    ctx.gelu_mode = int(gelu_mode)
    ctx.comp_dtype_code = int(comp_dtype_code)
    ctx.x_dtype_code = _DTYPE_TO_CODE[x.dtype]
    ctx.dx_cl = _is_strict_channels_last_4d(x)
    ctx.dw_cl = _is_strict_channels_last_4d(dw_w)
    ctx.pw1_cl = _is_strict_channels_last_4d(pw1_w)
    ctx.pw2_cl = _is_strict_channels_last_4d(pw2_w)


def _convnext_block2d_bwd_wrapper(
    ctx: Any,
    dy: torch.Tensor | None,
    _dh: torch.Tensor | None,
    _dz: torch.Tensor | None,
    _dm: torch.Tensor | None,
    _dr: torch.Tensor | None,
):
    if dy is None:
        return (None,) * 11
    x, h_saved, z_saved, dw_w, gn_w, gn_b, pw1_w, pw2_w, mean, rstd = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_ddw = bool(ctx.needs_input_grad[1])
    needs_dgnw = bool(ctx.needs_input_grad[2] and gn_w is not None)
    needs_dgnb = bool(ctx.needs_input_grad[3] and gn_b is not None)
    needs_dpw1 = bool(ctx.needs_input_grad[4])
    needs_dpw2 = bool(ctx.needs_input_grad[5])

    if (
        _can_use_fast_eager(dy, x, h_saved, z_saved, dw_w, gn_w, gn_b, pw1_w, pw2_w, mean, rstd)
        or torch.is_grad_enabled()
    ):
        dx, ddw, dgnw, dgnb, dpw1, dpw2 = _call_without_autocast(
            dy.device.type,
            _convnext_block2d_bwd_op._init_fn,
            dy, x, h_saved, z_saved, dw_w, gn_w, gn_b, pw1_w, pw2_w, mean, rstd,
            ctx.num_groups, ctx.eps, ctx.gelu_mode, ctx.comp_dtype_code, ctx.x_dtype_code,
            needs_dx, needs_ddw, needs_dgnw, needs_dgnb, needs_dpw1, needs_dpw2,
            ctx.dx_cl, ctx.dw_cl, ctx.pw1_cl, ctx.pw2_cl,
        )
    else:
        dx, ddw, dgnw, dgnb, dpw1, dpw2 = _convnext_block2d_bwd_op(
            dy, x, h_saved, z_saved, dw_w, gn_w, gn_b, pw1_w, pw2_w, mean, rstd,
            ctx.num_groups, ctx.eps, ctx.gelu_mode, ctx.comp_dtype_code, ctx.x_dtype_code,
            needs_dx, needs_ddw, needs_dgnw, needs_dgnb, needs_dpw1, needs_dpw2,
            ctx.dx_cl, ctx.dw_cl, ctx.pw1_cl, ctx.pw2_cl,
        )
    return (
        dx if needs_dx else None,
        ddw if needs_ddw else None,
        dgnw if needs_dgnw else None,
        dgnb if needs_dgnb else None,
        dpw1 if needs_dpw1 else None,
        dpw2 if needs_dpw2 else None,
        None,
        None,
        None,
        None,
        None,
    )


_convnext_block2d_fwd_op.register_autograd(
    _convnext_block2d_bwd_wrapper, setup_context=_convnext_block2d_setup_ctx
)


def _convnext_block2d_fwd_autocast_cuda(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    pw1_w: torch.Tensor,
    pw2_w: torch.Tensor,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    comp_dtype_code: int,
    out_channels_last: bool,
):
    with torch.amp.autocast("cuda", enabled=False):
        return _convnext_block2d_fwd_op(
            x, dw_w, gn_w, gn_b, pw1_w, pw2_w,
            num_groups, eps, gelu_mode, comp_dtype_code, out_channels_last,
        )


def _convnext_block2d_bwd_autocast_cuda(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _convnext_block2d_bwd_op(*args)


def _convnext_block2d_fwd_autocast_cpu(*args: Any):
    with torch.amp.autocast("cpu", enabled=False):
        return _convnext_block2d_fwd_op(*args)


def _convnext_block2d_bwd_autocast_cpu(*args: Any):
    with torch.amp.autocast("cpu", enabled=False):
        return _convnext_block2d_bwd_op(*args)


_GB300_5B_AUTOCAST_LIB.impl("convnext_block2d_fwd", _convnext_block2d_fwd_autocast_cuda, "AutocastCUDA")
_GB300_5B_AUTOCAST_LIB.impl("convnext_block2d_bwd", _convnext_block2d_bwd_autocast_cuda, "AutocastCUDA")
_GB300_5B_AUTOCAST_LIB.impl("convnext_block2d_fwd", _convnext_block2d_fwd_autocast_cpu, "AutocastCPU")
_GB300_5B_AUTOCAST_LIB.impl("convnext_block2d_bwd", _convnext_block2d_bwd_autocast_cpu, "AutocastCPU")


_EagerConvNeXtBlock2DFn = _make_fast_eager_autograd_fn(
    _convnext_block2d_fwd_op._init_fn,
    _convnext_block2d_setup_ctx,
    _convnext_block2d_bwd_wrapper,
    _convnext_block2d_fwd_op,
)


def fused_convnext_block2d(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    pw1_w: torch.Tensor,
    pw2_w: torch.Tensor,
    *,
    num_groups: int,
    eps: float = 1e-5,
    gelu_approximate: str = "none",
) -> torch.Tensor:
    all_t = (x, dw_w, gn_w, gn_b, pw1_w, pw2_w)
    any_fp64 = any(isinstance(t, torch.Tensor) and t.dtype == torch.float64 for t in all_t)
    all_fp64 = all(t is None or (isinstance(t, torch.Tensor) and t.dtype == torch.float64) for t in all_t)
    if any_fp64 and not all_fp64:
        approx_str = "tanh" if str(gelu_approximate).lower() == "tanh" else "none"
        h = F.conv2d(x, dw_w, None, stride=1, padding=1, groups=int(x.shape[1]))
        h = F.group_norm(h, int(num_groups), gn_w, gn_b, float(eps))
        h = F.conv2d(h, pw1_w)
        h = F.gelu(h, approximate=approx_str)
        return x + F.conv2d(h, pw2_w)
    comp_dt = _resolve_compute_dtype(x)
    if comp_dt not in _DTYPE_TO_CODE:
        comp_dt = x.dtype
    gmode = _GELU_TANH if str(gelu_approximate).lower() == "tanh" else _GELU_EXACT
    out_cl = _is_strict_channels_last_4d(x)
    code = _DTYPE_TO_CODE[comp_dt]
    if _can_use_fast_eager(x, dw_w, gn_w, gn_b, pw1_w, pw2_w):
        if not _any_requires_grad(x, dw_w, gn_w, gn_b, pw1_w, pw2_w):
            with torch.no_grad():
                return _call_without_autocast(
                    x.device.type,
                    _convnext_block2d_fwd_op._init_fn,
                    x, dw_w, gn_w, gn_b, pw1_w, pw2_w,
                    int(num_groups), float(eps), gmode, code, out_cl,
                )[0]
        return _EagerConvNeXtBlock2DFn.apply(
            x, dw_w, gn_w, gn_b, pw1_w, pw2_w,
            int(num_groups), float(eps), gmode, code, out_cl,
        )[0]
    y, _h, _z, _m, _r = _convnext_block2d_fwd_op(
        x, dw_w, gn_w, gn_b, pw1_w, pw2_w,
        int(num_groups), float(eps), gmode, code, out_cl,
    )
    return y


# =============================================================================
# Pillar 3: `S14` `norm1_qkv` `residual=None` Single-Function `grad_x_sum` Router
# =============================================================================

_TLS_NORM1_BWD = threading.local()


def _norm1_bwd_stack() -> list[list[Any]]:
    stk = getattr(_TLS_NORM1_BWD, "stack", None)
    if stk is None:
        stk = []
        _TLS_NORM1_BWD.stack = stk
    return stk


def _pop_active_norm1_bwd_gx(M: int, D: int, target_dtype: torch.dtype) -> torch.Tensor | None:
    stk = getattr(_TLS_NORM1_BWD, "stack", None)
    if not stk:
        return None
    frame = stk[-1]
    gx = frame[0]
    if gx is None or frame[1]:
        return None
    # Never narrow a higher-precision `grad_x_sum` (e.g. FP32 `1.003` -> BF16 `1.0`) before RMSNorm bwd!
    if gx.dtype != target_dtype:
        return None
    frame[1] = True
    if M == 0 or D == 0 or gx.numel() == 0:
        return None
    return _contig(_resolve_neg(gx).reshape(M, D))


class _S14NullResidSharedQKVFn(torch.autograd.Function):
    """Single-node multi-output wrapper routing `grad_x_sum` into `_exec_rmsnorm_bwd_multi` (`0` side-channel state!)."""

    @staticmethod
    def forward(ctx: Any, *args: Any):
        orig_fn_cls = args[-1]
        return_y = bool(args[-2])
        fn_args = tuple(_resolve_neg(a) if isinstance(a, torch.Tensor) else a for a in args[:-2])
        x_in = fn_args[0]
        _, y_out, q, k, v = orig_fn_cls.forward(ctx, *fn_args)
        ctx._gb300_orig_fn_cls = orig_fn_cls
        ctx._gb300_x_dt = x_in.dtype
        ctx._gb300_return_y = return_y
        return x_in.view_as(x_in), y_out, q, k, v

    @staticmethod
    def backward(ctx: Any, grad_x_sum, grad_y_aux, grad_q, grad_k, grad_v):
        n_total = len(ctx.needs_input_grad)
        need_dx = bool(ctx.needs_input_grad[0])
        ret_y = bool(ctx._gb300_return_y)
        grad_x_sum = _resolve_neg(grad_x_sum) if grad_x_sum is not None else None
        grad_y_aux = _resolve_neg(grad_y_aux) if grad_y_aux is not None else None
        grad_q = _resolve_neg(grad_q) if grad_q is not None else None
        grad_k = _resolve_neg(grad_k) if grad_k is not None else None
        grad_v = _resolve_neg(grad_v) if grad_v is not None else None
        has_branch = (
            grad_q is not None
            or grad_k is not None
            or grad_v is not None
            or (ret_y and grad_y_aux is not None and grad_y_aux.numel() > 0)
        )
        if not has_branch:
            if need_dx and grad_x_sum is not None:
                dx = grad_x_sum.to(dtype=ctx._gb300_x_dt) if grad_x_sum.dtype != ctx._gb300_x_dt else grad_x_sum
                return (dx,) + (None,) * (n_total - 1)
            return (None,) * n_total

        stk = _norm1_bwd_stack()
        frame = [grad_x_sum, False]
        stk.append(frame)
        try:
            res = ctx._gb300_orig_fn_cls.backward(ctx, None, grad_y_aux, grad_q, grad_k, grad_v)
        finally:
            stk.pop()

        if grad_x_sum is not None and not frame[1] and need_dx:
            if res[0] is None:
                dx0 = grad_x_sum.to(dtype=ctx._gb300_x_dt) if grad_x_sum.dtype != ctx._gb300_x_dt else grad_x_sum
            elif grad_x_sum.dtype != res[0].dtype:
                acc_dt = torch.promote_types(res[0].dtype, grad_x_sum.dtype)
                dx0 = (res[0].to(dtype=acc_dt) + grad_x_sum.to(dtype=acc_dt)).to(dtype=ctx._gb300_x_dt)
            else:
                dx0 = (res[0] + grad_x_sum).to(dtype=ctx._gb300_x_dt)
            res = (dx0,) + res[1:]
        return res + (None, None)


class _S14NullResidAsymQKVFn(torch.autograd.Function):
    """Single-node multi-output wrapper routing `grad_x_sum` into `_exec_rmsnorm_bwd_asym_kv_dsum` (`0` side-channel state!)."""

    @staticmethod
    def forward(ctx: Any, *args: Any):
        orig_fn_cls = args[-1]
        fn_args = tuple(_resolve_neg(a) if isinstance(a, torch.Tensor) else a for a in args[:-1])
        x_2d = fn_args[0]
        _, q_2d, k_2d, v_2d = orig_fn_cls.forward(ctx, *fn_args)
        ctx._gb300_orig_fn_cls = orig_fn_cls
        ctx._gb300_x_dt = x_2d.dtype
        return x_2d.view_as(x_2d), q_2d, k_2d, v_2d

    @staticmethod
    def backward(ctx: Any, grad_x_sum, grad_q, grad_k, grad_v):
        n_total = len(ctx.needs_input_grad)
        need_dx = bool(ctx.needs_input_grad[0])
        grad_x_sum = _resolve_neg(grad_x_sum) if grad_x_sum is not None else None
        grad_q = _resolve_neg(grad_q) if grad_q is not None else None
        grad_k = _resolve_neg(grad_k) if grad_k is not None else None
        grad_v = _resolve_neg(grad_v) if grad_v is not None else None
        has_branch = (grad_q is not None) or (grad_k is not None) or (grad_v is not None)
        if not has_branch:
            if need_dx and grad_x_sum is not None:
                dx = grad_x_sum.to(dtype=ctx._gb300_x_dt) if grad_x_sum.dtype != ctx._gb300_x_dt else grad_x_sum
                return (dx,) + (None,) * (n_total - 1)
            return (None,) * n_total

        stk = _norm1_bwd_stack()
        frame = [grad_x_sum, False]
        stk.append(frame)
        try:
            res = ctx._gb300_orig_fn_cls.backward(ctx, None, grad_q, grad_k, grad_v)
        finally:
            stk.pop()

        if grad_x_sum is not None and not frame[1] and need_dx:
            if res[0] is None:
                dx0 = grad_x_sum.to(dtype=ctx._gb300_x_dt) if grad_x_sum.dtype != ctx._gb300_x_dt else grad_x_sum
            elif grad_x_sum.dtype != res[0].dtype:
                acc_dt = torch.promote_types(res[0].dtype, grad_x_sum.dtype)
                dx0 = (res[0].to(dtype=acc_dt) + grad_x_sum.to(dtype=acc_dt)).to(dtype=ctx._gb300_x_dt)
            else:
                dx0 = (res[0] + grad_x_sum).to(dtype=ctx._gb300_x_dt)
            res = (dx0,) + res[1:]
        return res + (None,)


# =============================================================================
# Pillar 4: `GDN2` `x_pool + salience_proj` 1-Pass Fused Backward
# =============================================================================


def _validate_gdn2_xpool_salience_bwd(
    dsal: torch.Tensor,
    sal_w: torch.Tensor,
    dpool: torch.Tensor,
    has_dsal: bool,
    has_dpool: bool,
    B: int,
    L: int,
    R: int,
    T: int,
    N: int,
    out_dtype_code: int,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, torch.dtype]:
    if sal_w.ndim != 2:
        raise ValueError(f"Expected 2D sal_w [H, D], got {tuple(sal_w.shape)}")
    _check_supported_fp_tensors(sal_w, dsal if has_dsal else None, dpool if has_dpool else None)
    H, D = sal_w.shape[0], sal_w.shape[1]
    if B < 0 or L < 0 or R < 0 or T < 0 or N < 0:
        raise ValueError(f"Expected non-negative (B, L, R, T, N), got {(B, L, R, T, N)}")
    if T > 0 and N > 0 and L > 0 and (R + T * N > L):
        raise ValueError(f"Invalid spatial span R + T*N = {R + T * N} > L = {L}")
    dev = sal_w.device
    if has_dsal:
        if dsal.device != dev or dsal.ndim != 3 or dsal.shape != (B, L, H):
            raise ValueError(f"Invalid dsal shape/device {tuple(dsal.shape)} on {dsal.device}; expected {(B, L, H)} on {dev}")
    if has_dpool:
        if dpool.device != dev or dpool.ndim != 3 or dpool.shape != (B, T, D):
            raise ValueError(f"Invalid dpool shape/device {tuple(dpool.shape)} on {dpool.device}; expected {(B, T, D)} on {dev}")
    out_dt = _check_dtype_code(out_dtype_code)
    return B, L, R, T, N, H, D, out_dt


@torch.library.custom_op("gb300_5b::gdn2_xpool_salience_bwd_dx", mutates_args=())
def _gdn2_xpool_salience_bwd_dx_op(
    dsal: torch.Tensor,
    sal_w: torch.Tensor,
    dpool: torch.Tensor,
    has_dsal: bool,
    has_dpool: bool,
    B: int,
    L: int,
    R: int,
    T: int,
    N: int,
    out_dtype_code: int,
) -> torch.Tensor:
    B, L, R, T, N, H, D, out_dt = _validate_gdn2_xpool_salience_bwd(
        dsal, sal_w, dpool, has_dsal, has_dpool, B, L, R, T, N, out_dtype_code
    )
    if B == 0 or L == 0 or D == 0 or (not has_dsal and not has_dpool):
        return torch.zeros((B, L, D), device=sal_w.device, dtype=out_dt)

    B_i, L_i, R_i, T_i, N_i, H_i, D_i = int(B), int(L), int(R), int(T), int(N), int(H), int(D)
    BLOCK_L = 64
    BLOCK_D = 64
    if (
        _HAS_TRITON
        and sal_w.is_cuda
        and not _is_fake_or_compiling(dsal, sal_w, dpool)
        and out_dt in (torch.bfloat16, torch.float16)
        and (not has_dsal or (dsal.dtype == sal_w.dtype and sal_w.dtype in (torch.bfloat16, torch.float16) and sal_w.dtype == out_dt))
        and H_i > 0
        and H_i <= 32
        and D_i >= 16
        and N_i > 0
        and B_i <= 65535
        and max(L_i, R_i, T_i, N_i, D_i) <= (1 << 31) - 1
        and triton.cdiv(D_i, BLOCK_D) <= 65535
    ):
        with torch.cuda.device(sal_w.device):
            ds_c = _contig(dsal) if has_dsal else _contig(sal_w)
            sw_c = _contig(sal_w) if has_dsal else _contig(_resolve_neg(sal_w).to(dtype=out_dt))
            dp_c = _contig(dpool) if has_dpool else sw_c
            dx = torch.empty((B_i, L_i, D_i), device=sal_w.device, dtype=out_dt)
            H_PAD = max(16, triton.next_power_of_2(H_i))
            grid = (triton.cdiv(L_i, BLOCK_L), triton.cdiv(D_i, BLOCK_D), B_i)
            _fast_triton_launch(
                _gdn2_xpool_salience_bwd_dx_kernel,
                grid,
                (ds_c, sw_c, dp_c, dx, B_i, L_i, R_i, T_i, N_i, H_i, D_i, 1.0 / float(N_i)),
                {
                    "HAS_DSAL": bool(has_dsal),
                    "HAS_DPOOL": bool(has_dpool),
                    "H_PAD": H_PAD,
                    "BLOCK_L": BLOCK_L,
                    "BLOCK_D": BLOCK_D,
                    "num_warps": 4,
                },
                sal_w.device,
            )
            return dx

    # Exact AMP-preserving fallback: compute matmul in `sal_w.dtype` (never overflow BF16 `sal_w` via FP16 cast
    # and never hide FP16 matmul overflow via premature FP32 promotion!), cast each branch to `out_dt`, then sum!
    dx_out = torch.zeros((B_i, L_i, D_i), device=sal_w.device, dtype=out_dt)
    if has_dsal and H_i > 0:
        lin_dt = sal_w.dtype
        ds_lin = _resolve_neg(dsal).to(dtype=lin_dt) if dsal.dtype != lin_dt else _resolve_neg(dsal)
        dx_sal = torch.matmul(ds_lin, _resolve_neg(sal_w))
        dx_out = dx_sal.to(dtype=out_dt) if dx_sal.dtype != out_dt else dx_sal.clone()
    if has_dpool and T_i > 0 and N_i > 0:
        pool_calc_dt = torch.float64 if (dpool.dtype == torch.float64 or out_dt == torch.float64) else torch.float32
        dp_b = (_resolve_neg(dpool).to(pool_calc_dt) / float(N_i)).to(dtype=out_dt).unsqueeze(2).expand(B_i, T_i, N_i, D_i).reshape(B_i, T_i * N_i, D_i)
        if has_dsal and H_i > 0:
            dx_out = dx_out.clone()
            dx_out[:, R_i : R_i + T_i * N_i] = dx_out[:, R_i : R_i + T_i * N_i] + dp_b
        else:
            dx_out[:, R_i : R_i + T_i * N_i] = dp_b
    return dx_out


@_gdn2_xpool_salience_bwd_dx_op.register_fake
def _(
    dsal: torch.Tensor,
    sal_w: torch.Tensor,
    dpool: torch.Tensor,
    has_dsal: bool,
    has_dpool: bool,
    B: int,
    L: int,
    R: int,
    T: int,
    N: int,
    out_dtype_code: int,
) -> torch.Tensor:
    B_v, L_v, _R, _T, _N, _H, D_v, out_dt = _validate_gdn2_xpool_salience_bwd(
        dsal, sal_w, dpool, has_dsal, has_dpool, B, L, R, T, N, out_dtype_code
    )
    return torch.empty((B_v, L_v, D_v), device=sal_w.device, dtype=out_dt)


def _gdn2_xpool_salience_bwd_dx_autocast(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _gdn2_xpool_salience_bwd_dx_op(*args)


def _gdn2_xpool_salience_bwd_dx_autocast_cpu(*args: Any):
    with torch.amp.autocast("cpu", enabled=False):
        return _gdn2_xpool_salience_bwd_dx_op(*args)


_GB300_5B_AUTOCAST_LIB.impl(
    "gdn2_xpool_salience_bwd_dx", _gdn2_xpool_salience_bwd_dx_autocast, "AutocastCUDA"
)
_GB300_5B_AUTOCAST_LIB.impl(
    "gdn2_xpool_salience_bwd_dx", _gdn2_xpool_salience_bwd_dx_autocast_cpu, "AutocastCPU"
)


_TLS_GDN2 = threading.local()


def _gdn2_fwd_stack() -> list[dict[str, Any]]:
    stk = getattr(_TLS_GDN2, "stack", None)
    if stk is None:
        stk = []
        _TLS_GDN2.stack = stk
    return stk


def _clone_if_inference(t: torch.Tensor | None) -> torch.Tensor | None:
    if t is not None and not torch.compiler.is_compiling() and t.is_inference():
        with torch.inference_mode(False):
            return t.clone()
    return t


def _aten_gdn2_xpool(x_in: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
    B_c, _L_c, D_c = x_in.shape
    T_c, N_c, R_c = int(T), int(N), int(R)
    if B_c == 0 or T_c <= 0 or N_c <= 0 or D_c == 0:
        out_shape = (B_c, max(0, T_c), D_c)
        if x_in.requires_grad and torch.is_grad_enabled():
            x_safe = _clone_if_inference(x_in)
            assert x_safe is not None
            return (x_safe[:, :0, :0].sum() * 0.0).reshape(1, 1, 1).expand(out_shape).clone()
        return torch.zeros(out_shape, device=x_in.device, dtype=x_in.dtype)
    calc_dt = torch.float64 if x_in.dtype == torch.float64 else torch.float32
    return (
        x_in[:, R_c : R_c + T_c * N_c]
        .reshape(B_c, T_c, N_c, D_c)
        .to(calc_dt)
        .mean(dim=2)
        .to(dtype=x_in.dtype)
    )


def _compute_gdn2_xpool_fwd_no_grad(x_in: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
    from second_opt.vos import gdn2

    if x_in.shape[0] == 0 or int(T) <= 0 or int(N) <= 0 or x_in.shape[2] == 0:
        return torch.zeros((x_in.shape[0], max(0, int(T)), x_in.shape[2]), device=x_in.device, dtype=x_in.dtype)
    if _HAS_TRITON and x_in.is_cuda and x_in.dtype in _AMP_ELIGIBLE_DTYPES:
        if hasattr(gdn2, "_gdn2_x_pool_fwd_op"):
            if _can_use_fast_eager(x_in):
                xpool_fn = getattr(gdn2._gdn2_x_pool_fwd_op, "_init_fn", gdn2._gdn2_x_pool_fwd_op)
                with torch.cuda.device(x_in.device):
                    return _call_without_autocast(x_in.device.type, xpool_fn, x_in, int(R), int(T), int(N))
            with _cuda_device_guard(x_in.device, x_in):
                return gdn2._gdn2_x_pool_fwd_op(x_in, int(R), int(T), int(N))
        if hasattr(gdn2, "_gdn2_x_pool_fwd_impl") and not _is_fake_or_compiling(x_in):
            with _cuda_device_guard(x_in.device, x_in):
                return gdn2._gdn2_x_pool_fwd_impl(x_in, int(R), int(T), int(N))
    return _aten_gdn2_xpool(x_in, R, T, N)


def _differentiable_gdn2_xpool_salience_dx(
    dsal: torch.Tensor | None,
    sal_w: torch.Tensor | None,
    dpool: torch.Tensor | None,
    B: Any,
    L: Any,
    R: int,
    T: int,
    N: int,
    D: Any,
    out_dt: torch.dtype,
    dev: torch.device,
) -> torch.Tensor:
    dx_sal: torch.Tensor | None = None
    if dsal is not None and sal_w is not None and sal_w.shape[0] > 0:
        ds_lin = _cast_fp_if_needed(dsal, sal_w.dtype)
        dx_s = torch.matmul(ds_lin, sal_w)
        dx_sal = dx_s.to(dtype=out_dt) if dx_s.dtype != out_dt else dx_s
    dx_pool: torch.Tensor | None = None
    if dpool is not None and T > 0 and N > 0:
        pool_dt = torch.float64 if (dpool.dtype == torch.float64 or out_dt == torch.float64) else torch.float32
        dp_mid = (
            (dpool.to(pool_dt) / float(N))
            .to(dtype=out_dt)
            .unsqueeze(2)
            .expand(B, T, N, D)
            .reshape(B, T * N, D)
        )
        pad_right = L - R - T * N
        dx_pool = F.pad(dp_mid, (0, 0, R, pad_right))
    if dx_sal is not None and dx_pool is not None:
        return dx_sal + dx_pool
    if dx_sal is not None:
        return dx_sal
    if dx_pool is not None:
        return dx_pool
    return torch.zeros((B, L, D), device=dev, dtype=out_dt)


@_rebind_autograd_fn_name("_GDN2XPoolAndSalienceFn")
class _RawGDN2XPoolAndSalienceFn:
    """Single-node fused `(x_pool, salience_proj)` autograd Function (`0` side-channel, `100%` hook/AMP/higher-order safe!)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_flat: torch.Tensor,
        sal_w: torch.Tensor,
        sal_b: torch.Tensor | None,
        R: int,
        T: int,
        N: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        x_in = _resolve_neg(x_flat)
        dev_type = x_in.device.type
        is_amp = (x_in.is_cuda and torch.is_autocast_enabled("cuda")) or (
            dev_type == "cpu" and torch.is_autocast_enabled("cpu")
        )
        if is_amp:
            comp_dt = _resolve_compute_dtype(x_in)
            xc = _cast_fp_if_needed(x_in, comp_dt)
            wc = _cast_fp_if_needed(_resolve_neg(sal_w), comp_dt)
            bc = _cast_fp_if_needed(_resolve_neg(sal_b), comp_dt) if sal_b is not None else None
        else:
            xc = x_in
            wc = _resolve_neg(sal_w)
            bc = _resolve_neg(sal_b) if sal_b is not None else None
        with torch.no_grad():
            x_pool = _compute_gdn2_xpool_fwd_no_grad(x_in, R, T, N)
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                sal_all = F.linear(xc, wc, bc)
        ctx.save_for_backward(
            _clone_if_inference(x_flat) if ctx.needs_input_grad[1] else None,
            _clone_if_inference(sal_w) if ctx.needs_input_grad[0] else None,
        )
        ctx.B = x_in.shape[0]
        ctx.L = x_in.shape[1]
        ctx.D = x_in.shape[2]
        ctx.R = int(R)
        ctx.T = int(T)
        ctx.N = int(N)
        ctx.x_dtype = x_in.dtype
        ctx.xc_dtype = xc.dtype
        ctx.w_dtype = sal_w.dtype
        ctx.has_bias = sal_b is not None
        ctx.b_dtype = sal_b.dtype if sal_b is not None else sal_w.dtype
        ctx.dev = x_in.device
        return x_pool, sal_all

    @staticmethod
    def backward(ctx: Any, d_x_pool: torch.Tensor | None, d_sal: torch.Tensor | None):
        if d_x_pool is None and d_sal is None:
            return None, None, None, None, None, None
        x_saved, w_saved = ctx.saved_tensors
        dx = None
        dw = None
        db = None
        with torch.amp.autocast(device_type=ctx.dev.type, enabled=False):
            xc = _cast_fp_if_needed(_resolve_neg(x_saved), ctx.xc_dtype) if x_saved is not None else None
            wc = _cast_fp_if_needed(_resolve_neg(w_saved), ctx.xc_dtype) if w_saved is not None else None
            ds_c: torch.Tensor | None = None
            if d_sal is not None:
                ds_c = _cast_fp_if_needed(_resolve_neg(d_sal), ctx.xc_dtype)
                M = ctx.B * ctx.L
                H = ds_c.shape[-1]
                ds_2d = _contig(ds_c).reshape(M, H)
                if ctx.needs_input_grad[1]:
                    assert xc is not None
                    dw_raw = torch.matmul(ds_2d.t(), _contig(xc).reshape(M, ctx.D))
                    dw = dw_raw.to(dtype=ctx.w_dtype) if dw_raw.dtype != ctx.w_dtype else dw_raw
                if ctx.has_bias and ctx.needs_input_grad[2]:
                    db = ds_2d.sum(dim=0).to(dtype=ctx.b_dtype)

            if ctx.needs_input_grad[0]:
                dp_r = _resolve_neg(d_x_pool) if d_x_pool is not None else None
                if torch.is_grad_enabled():
                    dx = _differentiable_gdn2_xpool_salience_dx(
                        ds_c, wc, dp_r, ctx.B, ctx.L, ctx.R, ctx.T, ctx.N, ctx.D, ctx.x_dtype, ctx.dev
                    )
                else:
                    has_dsal = (ds_c is not None) and (wc is not None)
                    has_dpool = dp_r is not None
                    eff_w = (
                        _contig(wc)
                        if (has_dsal and wc is not None)
                        else torch.empty((1, ctx.D), device=ctx.dev, dtype=ctx.x_dtype)
                    )
                    eff_ds = _contig(ds_c) if (has_dsal and ds_c is not None) else eff_w
                    eff_dp = dp_r if dp_r is not None else eff_w
                    dt_code = _DTYPE_TO_CODE.get(ctx.x_dtype, 1)
                    if _can_use_fast_eager(eff_ds, eff_w, eff_dp):
                        dx = _call_without_autocast(
                            eff_w.device.type,
                            _gdn2_xpool_salience_bwd_dx_op._init_fn,
                            eff_ds, eff_w, eff_dp,
                            has_dsal, has_dpool,
                            int(ctx.B), int(ctx.L), ctx.R, ctx.T, ctx.N, dt_code,
                        )
                    else:
                        dx = _gdn2_xpool_salience_bwd_dx_op(
                            eff_ds, eff_w, eff_dp,
                            has_dsal, has_dpool,
                            int(ctx.B), int(ctx.L), ctx.R, ctx.T, ctx.N, dt_code,
                        )
        return dx, dw, db, None, None, None


class _GDN2XPoolAndSalienceFn:
    forward = staticmethod(_RawGDN2XPoolAndSalienceFn.forward)
    backward = staticmethod(_RawGDN2XPoolAndSalienceFn.backward)

    @staticmethod
    def apply(
        x_flat: torch.Tensor,
        sal_w: torch.Tensor,
        sal_b: torch.Tensor | None,
        R: int,
        T: int,
        N: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Plain wrapper callable outside `Function` so Dynamo never bypasses `.apply`, and FakeTensor never enters `THPFunction_apply`.
        if _is_fake_or_compiling(x_flat, sal_w, sal_b):
            x_safe = _clone_if_inference(_resolve_neg(x_flat))
            w_safe = _clone_if_inference(_resolve_neg(sal_w))
            b_safe = _clone_if_inference(_resolve_neg(sal_b)) if sal_b is not None else None
            assert x_safe is not None and w_safe is not None
            dev_type = x_safe.device.type
            is_amp = (x_safe.is_cuda and torch.is_autocast_enabled("cuda")) or (
                dev_type == "cpu" and torch.is_autocast_enabled("cpu")
            )
            if is_amp:
                comp_dt = _resolve_compute_dtype(x_safe)
                xc = _cast_fp_if_needed(x_safe, comp_dt)
                wc = _cast_fp_if_needed(w_safe, comp_dt)
                bc = _cast_fp_if_needed(b_safe, comp_dt) if b_safe is not None else None
            else:
                xc = x_safe
                wc = w_safe
                bc = b_safe
            x_pool = _aten_gdn2_xpool(x_safe, R, T, N)
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                sal_all = F.linear(xc, wc, bc)
            return x_pool, sal_all
        return _RawGDN2XPoolAndSalienceFn.apply(x_flat, sal_w, sal_b, R, T, N)


@_rebind_autograd_fn_name("_GDN2XPoolFusedFn")
class _RawGDN2XPoolFusedFn:
    """Hook-, multi-consumer-, and mixed-dtype-safe `x_pool` wrapper using consumer-keyed deferred slot."""

    @staticmethod
    def forward(
        ctx: Any, x_flat: torch.Tensor, R: int, T: int, N: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        x_in = _resolve_neg(x_flat)
        with torch.no_grad():
            out = _compute_gdn2_xpool_fwd_no_grad(x_in, R, T, N)
        is_traced = _is_fake_or_compiling(x_in)
        slot: dict[object, tuple[torch.Tensor, torch.Tensor]] | None = None if is_traced else {}
        ctx._sal_slot = slot
        ctx.B = int(x_in.shape[0])
        ctx.L = int(x_in.shape[1])
        ctx.D = int(x_in.shape[2])
        ctx.R = int(R)
        ctx.T = int(T)
        ctx.N = int(N)
        ctx.x_dtype = x_in.dtype
        ctx.dev = x_in.device
        tok_dep = x_in.new_empty((0,))
        if slot is not None:
            tok_dep._gb300_sal_slot = slot  # type: ignore[attr-defined]
        return out, tok_dep

    @staticmethod
    def backward(ctx: Any, d_x_pool: torch.Tensor | None, d_tok: torch.Tensor | None):
        slot: dict[object, tuple[torch.Tensor, torch.Tensor]] | None = ctx._sal_slot
        if slot is None or _is_fake_or_compiling():
            items: list[tuple[torch.Tensor, torch.Tensor]] = []
        elif d_tok is None:
            slot.clear()
            items = []
        else:
            items = list(slot.values())
            slot.clear()
            legacy_payload = getattr(d_tok, "_gb300_sal_bwd", None)
            if legacy_payload is not None and not items:
                items.append(legacy_payload)

        if not ctx.needs_input_grad[0]:
            return None, None, None, None

        has_dsal = len(items) > 0
        has_dpool = d_x_pool is not None
        if not has_dsal and not has_dpool:
            return None, None, None, None

        dp_r = _resolve_neg(d_x_pool) if d_x_pool is not None else None
        if torch.is_grad_enabled():
            ds0, w0 = items[0] if has_dsal else (None, None)
            dx = _differentiable_gdn2_xpool_salience_dx(
                ds0, w0, dp_r, ctx.B, ctx.L, ctx.R, ctx.T, ctx.N, ctx.D, ctx.x_dtype, ctx.dev
            )
            for ds_extra, w_extra in items[1:]:
                dx = dx + _differentiable_gdn2_xpool_salience_dx(
                    ds_extra, w_extra, None, ctx.B, ctx.L, ctx.R, ctx.T, ctx.N, ctx.D, ctx.x_dtype, ctx.dev
                )
            return dx, None, None, None

        dsal, sal_w = items[0] if has_dsal else (None, None)
        eff_w = sal_w if (has_dsal and sal_w is not None) else torch.empty((1, ctx.D), device=ctx.dev, dtype=ctx.x_dtype)
        eff_ds = dsal if (has_dsal and dsal is not None) else eff_w
        eff_dp = dp_r if dp_r is not None else eff_w
        dt_code = _DTYPE_TO_CODE.get(ctx.x_dtype, 1)
        if _can_use_fast_eager(eff_ds, eff_w, eff_dp):
            dx = _call_without_autocast(
                eff_w.device.type,
                _gdn2_xpool_salience_bwd_dx_op._init_fn,
                eff_ds, eff_w, eff_dp,
                has_dsal, has_dpool,
                ctx.B, ctx.L, ctx.R, ctx.T, ctx.N, dt_code,
            )
        else:
            dx = _gdn2_xpool_salience_bwd_dx_op(
                eff_ds, eff_w, eff_dp,
                has_dsal, has_dpool,
                ctx.B, ctx.L, ctx.R, ctx.T, ctx.N, dt_code,
            )
        if len(items) > 1:
            with torch.amp.autocast(device_type=ctx.dev.type, enabled=False):
                for ds_extra, w_extra in items[1:]:
                    dx_ex = torch.matmul(_cast_fp_if_needed(ds_extra, w_extra.dtype), w_extra)
                    dx = dx + (dx_ex.to(dtype=ctx.x_dtype) if dx_ex.dtype != ctx.x_dtype else dx_ex)
        return dx, None, None, None


class _GDN2XPoolFusedFn:
    forward = staticmethod(_RawGDN2XPoolFusedFn.forward)
    backward = staticmethod(_RawGDN2XPoolFusedFn.backward)

    @staticmethod
    def apply(x_flat: torch.Tensor, R: int, T: int, N: int) -> tuple[torch.Tensor, torch.Tensor]:
        if _is_fake_or_compiling(x_flat):
            x_safe = _clone_if_inference(_resolve_neg(x_flat))
            assert x_safe is not None
            out = _aten_gdn2_xpool(x_safe, R, T, N)
            tok_dep = (
                (x_safe.reshape(-1)[:0] * 0.0)
                if (x_safe.requires_grad and torch.is_grad_enabled())
                else x_safe.new_empty((0,))
            )
            return out, tok_dep
        return _RawGDN2XPoolFusedFn.apply(x_flat, R, T, N)


@_rebind_autograd_fn_name("_GDN2SalienceDeferDxFn")
class _RawGDN2SalienceDeferDxFn:
    """Hook-, multi-consumer-, mixed-dtype-, and `create_graph`-safe deferred salience backward."""

    @staticmethod
    def forward(
        ctx: Any,
        x_flat: torch.Tensor,
        sal_w: torch.Tensor,
        sal_b: torch.Tensor | None,
        tok_dep: torch.Tensor,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        dev_type = x_flat.device.type
        is_amp = (x_flat.is_cuda and torch.is_autocast_enabled("cuda")) or (
            dev_type == "cpu" and torch.is_autocast_enabled("cpu")
        )
        if is_amp:
            comp_dt = _resolve_compute_dtype(x_flat)
            xc = _cast_fp_if_needed(x_flat, comp_dt)
            wc = _cast_fp_if_needed(sal_w, comp_dt)
            bc = _cast_fp_if_needed(sal_b, comp_dt) if sal_b is not None else None
        else:
            xc = x_flat
            wc = sal_w
            bc = sal_b
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            out = F.linear(xc, wc, bc)
        ctx.save_for_backward(
            _clone_if_inference(x_flat) if ctx.needs_input_grad[1] else None,
            _clone_if_inference(sal_w) if ctx.needs_input_grad[0] else None,
        )
        ctx.xc_dtype = xc.dtype
        ctx.L_dim = x_flat.shape[0] * x_flat.shape[1]
        ctx.D_dim = x_flat.shape[2]
        ctx.has_bias = sal_b is not None
        ctx.w_dtype = sal_w.dtype
        ctx.b_dtype = sal_b.dtype if sal_b is not None else sal_w.dtype
        ctx.x_dtype = x_flat.dtype
        ctx.tok_dtype = tok_dep.dtype
        ctx.tok_dev = tok_dep.device
        return out

    @staticmethod
    def backward(ctx: Any, d_sal: torch.Tensor | None):
        if d_sal is None:
            return None, None, None, None
        x_saved, w_saved = ctx.saved_tensors
        M = ctx.L_dim
        with torch.amp.autocast(device_type=d_sal.device.type, enabled=False):
            xc = _cast_fp_if_needed(_resolve_neg(x_saved), ctx.xc_dtype) if x_saved is not None else None
            wc = _cast_fp_if_needed(_resolve_neg(w_saved), ctx.xc_dtype) if w_saved is not None else None
            ds_cast = _cast_fp_if_needed(_resolve_neg(d_sal), ctx.xc_dtype)
            ds_c = _contig(ds_cast)
            H = ds_c.shape[-1]
            ds_2d = ds_c.view(M, H)

            dw = None
            if ctx.needs_input_grad[1]:
                assert xc is not None
                dw_raw = torch.matmul(ds_2d.t(), _contig(xc).view(M, ctx.D_dim))
                dw = dw_raw.to(dtype=ctx.w_dtype) if dw_raw.dtype != ctx.w_dtype else dw_raw

            db = None
            if ctx.has_bias and ctx.needs_input_grad[2]:
                db = ds_2d.sum(dim=0).to(dtype=ctx.b_dtype)

            dx_direct = None
            if ctx.needs_input_grad[0]:
                assert wc is not None
                dx_lin = torch.matmul(_cast_fp_if_needed(ds_cast, wc.dtype), wc)
                dx_direct = dx_lin.to(dtype=ctx.x_dtype) if dx_lin.dtype != ctx.x_dtype else dx_lin

            d_tok = torch.zeros((0,), device=ctx.tok_dev, dtype=ctx.tok_dtype) if ctx.needs_input_grad[3] else None

        return dx_direct, dw, db, d_tok


class _GDN2SalienceDeferDxFn:
    forward = staticmethod(_RawGDN2SalienceDeferDxFn.forward)
    backward = staticmethod(_RawGDN2SalienceDeferDxFn.backward)

    @staticmethod
    def apply(
        x_flat: torch.Tensor,
        sal_w: torch.Tensor,
        sal_b: torch.Tensor | None,
        tok_dep: torch.Tensor,
    ) -> torch.Tensor:
        if _is_fake_or_compiling(x_flat, sal_w, sal_b, tok_dep):
            x_safe = _clone_if_inference(_resolve_neg(x_flat))
            w_safe = _clone_if_inference(_resolve_neg(sal_w))
            b_safe = _clone_if_inference(_resolve_neg(sal_b)) if sal_b is not None else None
            assert x_safe is not None and w_safe is not None
            dev_type = x_safe.device.type
            is_amp = (x_safe.is_cuda and torch.is_autocast_enabled("cuda")) or (
                dev_type == "cpu" and torch.is_autocast_enabled("cpu")
            )
            if is_amp:
                comp_dt = _resolve_compute_dtype(x_safe)
                xc = _cast_fp_if_needed(x_safe, comp_dt)
                wc = _cast_fp_if_needed(w_safe, comp_dt)
                bc = _cast_fp_if_needed(b_safe, comp_dt) if b_safe is not None else None
            else:
                xc = x_safe
                wc = w_safe
                bc = b_safe
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                out = F.linear(xc, wc, bc)
                if isinstance(tok_dep, torch.Tensor) and tok_dep.requires_grad and torch.is_grad_enabled():
                    tok_safe = _clone_if_inference(tok_dep)
                    assert tok_safe is not None
                    out = out + (tok_safe.reshape(-1)[:0].sum() * 0.0).to(dtype=out.dtype)
            return out
        return _RawGDN2SalienceDeferDxFn.apply(x_flat, sal_w, sal_b, tok_dep)


# =============================================================================
# Pillar 5: Zero-Memset `RMSNorm` & `add_rmsnorm` (`HAS_DSUM`, `0` `_drstd`)
# =============================================================================


def _validate_rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> tuple[Any, Any]:
    _check_supported_fp_tensors(x, weight)
    if x.ndim < 1 or weight.ndim != 1:
        raise ValueError(f"Expected x.ndim >= 1 and 1D weight, got x={tuple(x.shape)}, weight={tuple(weight.shape)}")
    if x.device != weight.device:
        raise ValueError(f"Device mismatch: x on {x.device} vs weight on {weight.device}")
    D = x.shape[-1]
    if weight.shape[0] != D:
        raise ValueError(f"weight.shape[0]={weight.shape[0]} does not match x.shape[-1]={D}")
    N = 0 if D == 0 else (x.numel() // D)
    return N, D


def _fast_rmsnorm_fwd_cuda(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    from second_opt import model as sm

    orig_shape = x.shape
    D = int(orig_shape[-1])
    x_2d = _contig(x).view(-1, D)
    N = int(x_2d.shape[0])
    if N <= (1 << 31) - 1 and hasattr(sm, "_rmsnorm_fwd_kernel"):
        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty((N,), device=x.device, dtype=torch.float32)
        BLOCK_D = triton.next_power_of_2(D)
        nw = 4 if BLOCK_D <= 2048 else 8
        with torch.cuda.device(x.device):
            _fast_triton_launch(
                sm._rmsnorm_fwd_kernel,
                (N,),
                (x_2d, _contig(weight), y_2d, rstd),
                {"D": D, "eps": float(eps), "BLOCK_D": BLOCK_D, "num_warps": nw},
                x.device,
            )
        return _enforce_exact_contiguous_nd(y_2d.view(orig_shape)), rstd
    raw_fn = getattr(sm._rmsnorm_fwd_op, "_init_fn", sm._rmsnorm_fwd_op)
    y_out, rstd_out = raw_fn(_resolve_neg(x), _resolve_neg(weight), float(eps))
    return _enforce_exact_contiguous_nd(y_out), rstd_out


def _fast_rmsnorm_bwd_cuda(
    x: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor, rstd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    from second_opt import model as sm

    orig_shape = x.shape
    D = int(orig_shape[-1])
    x_2d = _contig(x).view(-1, D)
    N = int(x_2d.shape[0])
    if hasattr(sm, "_rmsnorm_bwd_kernel"):
        dy_2d = _contig(dy.to(dtype=x.dtype) if dy.dtype != x.dtype else dy).view(-1, D)
        dx_2d = torch.empty_like(x_2d)
        BLOCK_D = triton.next_power_of_2(D)
        rpp = max(1, N // 128) if N < 4096 else (16 if N <= 32768 else 32)
        n_progs = triton.cdiv(N, rpp)
        if n_progs <= (1 << 31) - 1:
            dw_part = torch.empty((n_progs, D), device=x.device, dtype=torch.float32)
            nw = 4 if BLOCK_D <= 4096 else 16
            with torch.cuda.device(x.device):
                _fast_triton_launch(
                    sm._rmsnorm_bwd_kernel,
                    (n_progs,),
                    (x_2d, _contig(weight), dy_2d, _contig(rstd), dx_2d, dw_part, N),
                    {"D": D, "ROWS_PER_PROG": rpp, "BLOCK_D": BLOCK_D, "num_warps": nw},
                    x.device,
                )
            dw = dw_part.sum(dim=0).to(weight.dtype)
            return _enforce_exact_contiguous_nd(dx_2d.view(orig_shape)), dw
    raw_fn = getattr(sm._rmsnorm_bwd_op, "_init_fn", sm._rmsnorm_bwd_op)
    dx_out, dw_out = raw_fn(_resolve_neg(x), _resolve_neg(weight), _resolve_neg(dy), _resolve_neg(rstd))
    return _enforce_exact_contiguous_nd(dx_out), dw_out


def _fast_add_rmsnorm_fwd_cuda(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from second_opt import model as sm

    orig_shape = x.shape
    D = int(orig_shape[-1])
    x_2d = _contig(x).view(-1, D)
    r_2d = _contig(residual).view(-1, D)
    N = int(x_2d.shape[0])
    if N <= (1 << 31) - 1 and _HAS_TRITON:
        s_2d = torch.empty_like(x_2d)
        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty((N,), device=x.device, dtype=torch.float32)
        BLOCK_D = triton.next_power_of_2(D)
        nw = 4 if BLOCK_D <= 2048 else 8
        with torch.cuda.device(x.device):
            _fast_triton_launch(
                _add_rmsnorm_exact_fwd_kernel,
                (N,),
                (x_2d, r_2d, _contig(weight), s_2d, y_2d, rstd),
                {"D": D, "eps": float(eps), "BLOCK_D": BLOCK_D, "num_warps": nw},
                x.device,
            )
        return (
            _enforce_exact_contiguous_nd(s_2d.view(orig_shape)),
            _enforce_exact_contiguous_nd(y_2d.view(orig_shape)),
            rstd,
        )
    raw_fn = getattr(sm._add_rmsnorm_fwd_op, "_init_fn", sm._add_rmsnorm_fwd_op)
    s_out, y_out, rstd_out = raw_fn(_resolve_neg(x), _resolve_neg(residual), _resolve_neg(weight), float(eps))
    return (
        _enforce_exact_contiguous_nd(s_out),
        _enforce_exact_contiguous_nd(y_out),
        rstd_out,
    )


def _fast_add_rmsnorm_bwd_cuda(
    x_sum: torch.Tensor,
    weight: torch.Tensor,
    dsum: torch.Tensor,
    dy: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    from second_opt import model as sm

    orig_shape = x_sum.shape
    D = int(orig_shape[-1])
    s_2d = _contig(x_sum).view(-1, D)
    N = int(s_2d.shape[0])
    if hasattr(sm, "_add_rmsnorm_bwd_kernel"):
        ds_2d = _contig(dsum.to(dtype=x_sum.dtype) if dsum.dtype != x_sum.dtype else dsum).view(-1, D)
        dy_2d = _contig(dy.to(dtype=x_sum.dtype) if dy.dtype != x_sum.dtype else dy).view(-1, D)
        dx_2d = torch.empty_like(s_2d)
        BLOCK_D = triton.next_power_of_2(D)
        rpp = max(1, N // 128) if N < 4096 else (16 if N <= 32768 else 32)
        nw = 4 if BLOCK_D <= 4096 else 16
        n_progs = triton.cdiv(N, rpp)
        if n_progs <= (1 << 31) - 1:
            dw_part = torch.empty((n_progs, D), device=x_sum.device, dtype=torch.float32)
            with torch.cuda.device(x_sum.device):
                _fast_triton_launch(
                    sm._add_rmsnorm_bwd_kernel,
                    (n_progs,),
                    (s_2d, _contig(weight), ds_2d, dy_2d, _contig(rstd), dx_2d, dw_part, N),
                    {"D": D, "ROWS_PER_PROG": rpp, "BLOCK_D": BLOCK_D, "num_warps": nw},
                    x_sum.device,
                )
            dw = dw_part.sum(dim=0).to(weight.dtype)
            return _enforce_exact_contiguous_nd(dx_2d.view(orig_shape)), dw
    raw_fn = getattr(sm._add_rmsnorm_bwd_op, "_init_fn", sm._add_rmsnorm_bwd_op)
    dx_out, dw_out = raw_fn(
        _resolve_neg(x_sum), _resolve_neg(weight), _resolve_neg(dsum), _resolve_neg(dy), _resolve_neg(rstd)
    )
    return _enforce_exact_contiguous_nd(dx_out), dw_out


def _differentiable_rmsnorm_bwd(
    x_in: torch.Tensor,
    weight: torch.Tensor,
    dy: torch.Tensor,
    dsum: torch.Tensor | None,
    eps: float,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    D = x_in.shape[-1]
    calc_dt = torch.float64 if x_in.dtype == torch.float64 else torch.float32
    xf = _contig(x_in).to(calc_dt).reshape(-1, D)
    dyf = _contig(dy).to(calc_dt).reshape(-1, D)
    wf = _resolve_neg(weight).to(calc_dt)
    rf = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
    xhat = xf * rf
    dw = (dyf * xhat).sum(dim=0).to(dtype=weight.dtype) if need_dw else None
    dx = None
    if need_dx:
        wdy = dyf * wf
        dx_f = (wdy - xhat * (wdy * xhat).mean(dim=-1, keepdim=True)) * rf
        if dsum is not None:
            ds_in = _contig(dsum.to(dtype=x_in.dtype) if dsum.dtype != x_in.dtype else dsum).reshape(-1, D)
            dx_f = dx_f + ds_in.to(calc_dt)
        dx = _enforce_exact_contiguous_nd(dx_f.view(x_in.shape).to(dtype=x_in.dtype))
    return dx, dw


@_rebind_autograd_fn_name("_EagerRMSNormZmFn")
class _RawEagerRMSNormZmFn:
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        ctx.eps = float(eps)
        D = int(x.shape[-1])
        N = 0 if D == 0 else (x.numel() // D)
        if N == 0 or D == 0:
            rstd_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
            rstd = torch.empty((N,), device=x.device, dtype=rstd_dt)
            ctx.save_for_backward(x, weight, rstd)
            return torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format)
        if (
            _HAS_TRITON
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and D <= 8192
        ):
            y, rstd = _fast_rmsnorm_fwd_cuda(x, weight, float(eps))
        else:
            y, rstd = _rmsnorm_zero_memset_fwd_op._init_fn(x, weight, float(eps))
        ctx.save_for_backward(x, weight, rstd)
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor | None):
        if dy is None:
            return None, None, None
        x, weight, rstd = ctx.saved_tensors
        D = int(x.shape[-1])
        if x.numel() == 0 or D == 0:
            return (
                torch.zeros(x.shape, device=x.device, dtype=x.dtype) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(weight) if ctx.needs_input_grad[1] else None,
                None,
            )
        if (
            torch.is_grad_enabled()
            or not _HAS_TRITON
            or not x.is_cuda
            or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or D > 8192
        ):
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                dx, dw = _differentiable_rmsnorm_bwd(
                    x, weight, dy, None, ctx.eps, bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
                )
            return dx, dw, None
        dx, dw = _fast_rmsnorm_bwd_cuda(x, weight, dy, rstd)
        return (
            dx if ctx.needs_input_grad[0] else None,
            dw if ctx.needs_input_grad[1] else None,
            None,
        )


class _EagerRMSNormZmFn:
    forward = staticmethod(_RawEagerRMSNormZmFn.forward)
    backward = staticmethod(_RawEagerRMSNormZmFn.backward)

    @staticmethod
    def apply(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        if _is_fake_or_compiling(x, weight):
            return _rmsnorm_zero_memset_fwd_op(x, weight, float(eps))[0]
        return _RawEagerRMSNormZmFn.apply(x, weight, eps)


@_rebind_autograd_fn_name("_EagerAddRMSNormZmFn")
class _RawEagerAddRMSNormZmFn:
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        ctx.eps = float(eps)
        D = int(x.shape[-1])
        N = 0 if D == 0 else (x.numel() // D)
        out_dt = torch.promote_types(x.dtype, residual.dtype)
        if N == 0 or D == 0:
            rstd_dt = torch.float64 if out_dt == torch.float64 else torch.float32
            s_e = torch.empty(x.shape, device=x.device, dtype=out_dt, memory_format=torch.contiguous_format)
            y_e = torch.empty(x.shape, device=x.device, dtype=out_dt, memory_format=torch.contiguous_format)
            rstd = torch.empty((N,), device=x.device, dtype=rstd_dt)
            ctx.save_for_backward(s_e, weight, rstd)
            ctx.x_dtype = x.dtype
            ctx.res_dtype = residual.dtype
            return s_e, y_e
        if (
            _HAS_TRITON
            and x.is_cuda
            and x.dtype == residual.dtype
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and D <= 8192
        ):
            s, y, rstd = _fast_add_rmsnorm_fwd_cuda(x, residual, weight, float(eps))
        else:
            s, y, rstd = _add_rmsnorm_zero_memset_fwd_op._init_fn(x, residual, weight, float(eps))
        ctx.save_for_backward(s, weight, rstd)
        ctx.x_dtype = x.dtype
        ctx.res_dtype = residual.dtype
        return s, y

    @staticmethod
    def backward(ctx: Any, dsum: torch.Tensor | None, dy: torch.Tensor | None):
        x_sum, weight, rstd = ctx.saved_tensors
        D = int(x_sum.shape[-1])
        if dy is None:
            if dsum is None:
                return None, None, None, None
            dx = dsum.to(dtype=ctx.x_dtype) if ctx.needs_input_grad[0] else None
            dr = dsum.to(dtype=ctx.res_dtype) if ctx.needs_input_grad[1] else None
            dw = torch.zeros_like(weight) if ctx.needs_input_grad[2] else None
            return dx, dr, dw, None
        if x_sum.numel() == 0 or D == 0:
            dx_z = torch.zeros(x_sum.shape, device=x_sum.device, dtype=ctx.x_dtype) if ctx.needs_input_grad[0] else None
            dr_z = torch.zeros(x_sum.shape, device=x_sum.device, dtype=ctx.res_dtype) if ctx.needs_input_grad[1] else None
            dw_z = torch.zeros_like(weight) if ctx.needs_input_grad[2] else None
            return dx_z, dr_z, dw_z, None
        if (
            torch.is_grad_enabled()
            or not _HAS_TRITON
            or not x_sum.is_cuda
            or x_sum.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or D > 8192
        ):
            need_s = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
            with torch.amp.autocast(device_type=x_sum.device.type, enabled=False):
                dx_s, dw = _differentiable_rmsnorm_bwd(
                    x_sum, weight, dy, dsum, ctx.eps, need_s, bool(ctx.needs_input_grad[2])
                )
            return (
                (dx_s.to(dtype=ctx.x_dtype) if (dx_s is not None and dx_s.dtype != ctx.x_dtype) else dx_s)
                if ctx.needs_input_grad[0]
                else None,
                (dx_s.to(dtype=ctx.res_dtype) if (dx_s is not None and dx_s.dtype != ctx.res_dtype) else dx_s)
                if ctx.needs_input_grad[1]
                else None,
                dw if ctx.needs_input_grad[2] else None,
                None,
            )
        if dsum is None:
            dx_s, dw = _fast_rmsnorm_bwd_cuda(x_sum, weight, dy, rstd)
        else:
            dx_s, dw = _fast_add_rmsnorm_bwd_cuda(x_sum, weight, dsum, dy, rstd)
        return (
            (dx_s.to(dtype=ctx.x_dtype) if dx_s.dtype != ctx.x_dtype else dx_s) if ctx.needs_input_grad[0] else None,
            (dx_s.to(dtype=ctx.res_dtype) if dx_s.dtype != ctx.res_dtype else dx_s) if ctx.needs_input_grad[1] else None,
            dw if ctx.needs_input_grad[2] else None,
            None,
        )


class _EagerAddRMSNormZmFn:
    forward = staticmethod(_RawEagerAddRMSNormZmFn.forward)
    backward = staticmethod(_RawEagerAddRMSNormZmFn.backward)

    @staticmethod
    def apply(
        x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if _is_fake_or_compiling(x, residual, weight):
            s, y, _ = _add_rmsnorm_zero_memset_fwd_op(x, residual, weight, float(eps))
            return s, y
        return _RawEagerAddRMSNormZmFn.apply(x, residual, weight, eps)


@torch.library.custom_op("gb300_5b::rmsnorm_fwd", mutates_args=())
def _rmsnorm_zero_memset_fwd_op(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    from second_opt import model as sm

    N, D = _validate_rmsnorm(x, weight)
    rstd_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    if N == 0 or D == 0:
        return (
            torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format),
            torch.empty((N,), device=x.device, dtype=rstd_dt),
        )
    if (
        _HAS_TRITON
        and x.is_cuda
        and not _is_fake_or_compiling(x, weight)
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and D <= 8192
        and hasattr(sm, "_rmsnorm_fwd_op")
    ):
        with torch.no_grad():
            return _fast_rmsnorm_fwd_cuda(x, weight, float(eps))
    calc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = _contig(x).to(calc_dt)
    rstd = torch.rsqrt(xf.square().mean(dim=-1) + float(eps))
    y = _enforce_exact_contiguous_nd((xf * rstd.unsqueeze(-1) * _resolve_neg(weight).to(calc_dt)).to(dtype=x.dtype))
    return y, rstd.reshape(-1).to(dtype=rstd_dt)


@_rmsnorm_zero_memset_fwd_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, eps: float):
    N, _D = _validate_rmsnorm(x, weight)
    rstd_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    return (
        torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format),
        torch.empty((N,), device=x.device, dtype=rstd_dt),
    )


def _rmsnorm_zero_memset_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x, weight, eps = inputs
    _y, rstd = output
    ctx.mark_non_differentiable(rstd)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, weight, rstd)
    ctx.eps = float(eps)


def _rmsnorm_zero_memset_bwd(ctx: Any, dy: torch.Tensor | None, _drstd: torch.Tensor | None):
    if dy is None:
        return None, None, None
    from second_opt import model as sm

    x, weight, rstd = ctx.saved_tensors
    D = x.shape[-1]
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        if x.numel() == 0 or D == 0:
            return (
                torch.zeros(x.shape, device=x.device, dtype=x.dtype)
                if ctx.needs_input_grad[0]
                else None,
                torch.zeros_like(weight) if ctx.needs_input_grad[1] else None,
                None,
            )
        if (
            _HAS_TRITON
            and not torch.is_grad_enabled()
            and x.is_cuda
            and not _is_fake_or_compiling(x, weight, dy, rstd)
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and D <= 8192
            and hasattr(sm, "_rmsnorm_bwd_op")
        ):
            dx, dw = _fast_rmsnorm_bwd_cuda(x, weight, dy, rstd)
            return (
                dx if ctx.needs_input_grad[0] else None,
                dw if ctx.needs_input_grad[1] else None,
                None,
            )
        calc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        xf = _contig(x).to(calc_dt).reshape(-1, D)
        dyf = _contig(dy).to(calc_dt).reshape(-1, D)
        wf = _resolve_neg(weight).to(calc_dt)
        rf = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + ctx.eps)
        xhat = xf * rf
        dw = (dyf * xhat).sum(dim=0).to(dtype=weight.dtype) if ctx.needs_input_grad[1] else None
        wdy = dyf * wf
        dx = (
            _enforce_exact_contiguous_nd(((wdy - xhat * (wdy * xhat).mean(dim=-1, keepdim=True)) * rf).view(x.shape).to(dtype=x.dtype))
            if ctx.needs_input_grad[0]
            else None
        )
        return dx, dw, None


_rmsnorm_zero_memset_fwd_op.register_autograd(
    _rmsnorm_zero_memset_bwd, setup_context=_rmsnorm_zero_memset_setup_ctx
)


def _rmsnorm_zm_autocast(x: torch.Tensor, weight: torch.Tensor, eps: float):
    with torch.amp.autocast("cuda", enabled=False):
        return _rmsnorm_zero_memset_fwd_op(x, weight, eps)


def _rmsnorm_zm_autocast_cpu(x: torch.Tensor, weight: torch.Tensor, eps: float):
    with torch.amp.autocast("cpu", enabled=False):
        return _rmsnorm_zero_memset_fwd_op(x, weight, eps)


_GB300_5B_AUTOCAST_LIB.impl("rmsnorm_fwd", _rmsnorm_zm_autocast, "AutocastCUDA")
_GB300_5B_AUTOCAST_LIB.impl("rmsnorm_fwd", _rmsnorm_zm_autocast_cpu, "AutocastCPU")


def _validate_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> tuple[Any, Any, torch.dtype]:
    _check_supported_fp_tensors(residual)
    N, D = _validate_rmsnorm(x, weight)
    if residual.device != x.device or residual.shape != x.shape:
        raise ValueError(
            f"Expected residual matching x shape/device {tuple(x.shape)} on {x.device}, got {tuple(residual.shape)} on {residual.device}"
        )
    out_dt = torch.promote_types(x.dtype, residual.dtype)
    return N, D, out_dt


@torch.library.custom_op("gb300_5b::add_rmsnorm_fwd", mutates_args=())
def _add_rmsnorm_zero_memset_fwd_op(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, D, out_dt = _validate_add_rmsnorm(x, residual, weight)
    rstd_dt = torch.float64 if out_dt == torch.float64 else torch.float32
    if N == 0 or D == 0:
        return (
            torch.empty(x.shape, device=x.device, dtype=out_dt, memory_format=torch.contiguous_format),
            torch.empty(x.shape, device=x.device, dtype=out_dt, memory_format=torch.contiguous_format),
            torch.empty((N,), device=x.device, dtype=rstd_dt),
        )
    if (
        _HAS_TRITON
        and x.is_cuda
        and not _is_fake_or_compiling(x, residual, weight)
        and x.dtype == residual.dtype
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and D <= 8192
    ):
        with torch.no_grad():
            return _fast_add_rmsnorm_fwd_cuda(x, residual, weight, float(eps))
    calc_dt = torch.float64 if out_dt == torch.float64 else torch.float32
    s = _enforce_exact_contiguous_nd(_contig(x).to(dtype=out_dt) + _contig(residual).to(dtype=out_dt))
    sf = s.to(calc_dt)
    rstd = torch.rsqrt(sf.square().mean(dim=-1) + float(eps))
    y = _enforce_exact_contiguous_nd((sf * rstd.unsqueeze(-1) * _resolve_neg(weight).to(calc_dt)).to(dtype=out_dt))
    return s, y, rstd.reshape(-1).to(dtype=rstd_dt)


@_add_rmsnorm_zero_memset_fwd_op.register_fake
def _(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
    N, _D, out_dt = _validate_add_rmsnorm(x, residual, weight)
    rstd_dt = torch.float64 if out_dt == torch.float64 else torch.float32
    return (
        torch.empty(x.shape, device=x.device, dtype=out_dt, memory_format=torch.contiguous_format),
        torch.empty(x.shape, device=x.device, dtype=out_dt, memory_format=torch.contiguous_format),
        torch.empty((N,), device=x.device, dtype=rstd_dt),
    )


def _validate_add_rmsnorm_bwd(
    x_sum: torch.Tensor,
    weight: torch.Tensor,
    dsum: torch.Tensor,
    dy: torch.Tensor,
    rstd: torch.Tensor,
    has_dsum: bool,
) -> tuple[Any, Any]:
    N, D = _validate_rmsnorm(x_sum, weight)
    dev = x_sum.device
    if dy.device != dev or dy.shape != x_sum.shape:
        raise ValueError(f"dy shape/device {tuple(dy.shape)} on {dy.device} does not match x_sum {tuple(x_sum.shape)} on {dev}")
    if rstd.device != dev or rstd.numel() != N:
        raise ValueError(f"rstd numel/device {rstd.numel()} on {rstd.device} does not match N={N} on {dev}")
    if has_dsum and (dsum.device != dev or dsum.shape != x_sum.shape):
        raise ValueError(f"dsum shape/device {tuple(dsum.shape)} on {dsum.device} does not match x_sum {tuple(x_sum.shape)} on {dev}")
    return N, D


@torch.library.custom_op("gb300_5b::add_rmsnorm_bwd", mutates_args=())
def _add_rmsnorm_zero_memset_bwd_op(
    x_sum: torch.Tensor,
    weight: torch.Tensor,
    dsum: torch.Tensor,
    dy: torch.Tensor,
    rstd: torch.Tensor,
    has_dsum: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    from second_opt import model as sm

    N, D = _validate_add_rmsnorm_bwd(x_sum, weight, dsum, dy, rstd, has_dsum)
    if N == 0 or D == 0:
        return (
            torch.zeros(x_sum.shape, device=x_sum.device, dtype=x_sum.dtype),
            torch.zeros_like(weight),
        )

    if (
        _HAS_TRITON
        and x_sum.is_cuda
        and not _is_fake_or_compiling(x_sum, weight, dsum, dy, rstd)
        and x_sum.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        with torch.cuda.device(x_sum.device), torch.no_grad():
            if not has_dsum and D <= 8192 and hasattr(sm, "_rmsnorm_bwd_op"):
                return _fast_rmsnorm_bwd_cuda(x_sum, weight, dy, rstd)
            if has_dsum and D <= 8192 and hasattr(sm, "_add_rmsnorm_bwd_op"):
                return _fast_add_rmsnorm_bwd_cuda(x_sum, weight, dsum, dy, rstd)
            if D <= 4096:
                orig_shape = x_sum.shape
                s_2d = _contig(x_sum).view(-1, D)
                dy_2d = _contig(dy).view(-1, D)
                ds_2d = _contig(dsum.to(dtype=x_sum.dtype) if dsum.dtype != x_sum.dtype else dsum).view(-1, D) if has_dsum else dy_2d
                w_f32 = _contig(_resolve_neg(weight).float())
                dx = torch.empty_like(s_2d)
                BLOCK_D = triton.next_power_of_2(D)
                rpp = max(2, N // 128) if N < 4096 else (16 if N <= 32768 else 32)
                nw = 4 if BLOCK_D <= 1024 else (8 if BLOCK_D <= 2048 else 16)
                n_progs = triton.cdiv(N, rpp)
                dw_part = torch.empty((n_progs, D), device=x_sum.device, dtype=torch.float32)
                _fast_triton_launch(
                    _add_rmsnorm_opt_dsum_bwd_kernel,
                    (n_progs,),
                    (s_2d, w_f32, ds_2d, dy_2d, _contig(rstd), dx, dw_part, N),
                    {"HAS_DSUM": bool(has_dsum), "D": D, "ROWS_PER_PROG": rpp, "BLOCK_D": BLOCK_D, "num_warps": nw},
                    x_sum.device,
                )
                dw = dw_part.sum(dim=0).to(weight.dtype)
                return _enforce_exact_contiguous_nd(dx.view(orig_shape)), dw

    orig_shape = x_sum.shape
    s_2d = _contig(x_sum).view(-1, D)
    dy_2d = _contig(dy).view(-1, D)
    ds_2d = (
        _contig(dsum.to(dtype=x_sum.dtype) if dsum.dtype != x_sum.dtype else dsum).view(-1, D)
        if has_dsum
        else dy_2d
    )
    calc_dt = torch.float64 if x_sum.dtype == torch.float64 else torch.float32
    sf = s_2d.to(calc_dt)
    dyf = dy_2d.to(calc_dt)
    wf = _resolve_neg(weight).to(calc_dt)
    rf = _contig(rstd).reshape(N, 1).to(calc_dt)
    xhat = sf * rf
    dw = (dyf * xhat).sum(dim=0).to(dtype=weight.dtype)
    wdy = dyf * wf
    dx_f = (wdy - xhat * (wdy * xhat).mean(dim=-1, keepdim=True)) * rf
    if has_dsum:
        dx_f = dx_f + ds_2d.to(calc_dt)
    return _enforce_exact_contiguous_nd(dx_f.to(dtype=x_sum.dtype).view(orig_shape)), dw


@_add_rmsnorm_zero_memset_bwd_op.register_fake
def _(
    x_sum: torch.Tensor,
    weight: torch.Tensor,
    dsum: torch.Tensor,
    dy: torch.Tensor,
    rstd: torch.Tensor,
    has_dsum: bool,
):
    _validate_add_rmsnorm_bwd(x_sum, weight, dsum, dy, rstd, has_dsum)
    return (
        torch.empty(x_sum.shape, device=x_sum.device, dtype=x_sum.dtype, memory_format=torch.contiguous_format),
        torch.empty_like(weight),
    )


def _add_rmsnorm_zero_memset_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x, res, weight, eps = inputs
    x_sum, _y, rstd = output
    ctx.mark_non_differentiable(rstd)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x_sum, weight, rstd)
    ctx.eps = float(eps)
    ctx.x_dtype = x.dtype
    ctx.res_dtype = res.dtype


def _add_rmsnorm_zero_memset_bwd_wrapper(
    ctx: Any, dsum: torch.Tensor | None, dy: torch.Tensor | None, _drstd: torch.Tensor | None
):
    x_sum, weight, rstd = ctx.saved_tensors
    if dy is None:
        if dsum is None:
            return None, None, None, None
        dx = dsum.to(dtype=ctx.x_dtype) if ctx.needs_input_grad[0] else None
        dr = dsum.to(dtype=ctx.res_dtype) if ctx.needs_input_grad[1] else None
        dw = torch.zeros_like(weight) if ctx.needs_input_grad[2] else None
        return dx, dr, dw, None

    if torch.is_grad_enabled():
        need_s = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        with torch.amp.autocast(device_type=x_sum.device.type, enabled=False):
            if x_sum.numel() == 0 or x_sum.shape[-1] == 0:
                dx_s = torch.zeros(x_sum.shape, device=x_sum.device, dtype=x_sum.dtype) if need_s else None
                dw = torch.zeros_like(weight) if ctx.needs_input_grad[2] else None
            else:
                dx_s, dw = _differentiable_rmsnorm_bwd(
                    x_sum, weight, dy, dsum, ctx.eps, need_s, bool(ctx.needs_input_grad[2])
                )
        return (
            (dx_s.to(dtype=ctx.x_dtype) if (dx_s is not None and dx_s.dtype != ctx.x_dtype) else dx_s)
            if ctx.needs_input_grad[0]
            else None,
            (dx_s.to(dtype=ctx.res_dtype) if (dx_s is not None and dx_s.dtype != ctx.res_dtype) else dx_s)
            if ctx.needs_input_grad[1]
            else None,
            dw if ctx.needs_input_grad[2] else None,
            None,
        )

    has_ds = dsum is not None
    ds_arg = dsum if has_ds else dy
    dx_s, dw = _add_rmsnorm_zero_memset_bwd_op(x_sum, weight, ds_arg, dy, rstd, has_ds)
    return (
        (dx_s.to(dtype=ctx.x_dtype) if dx_s.dtype != ctx.x_dtype else dx_s) if ctx.needs_input_grad[0] else None,
        (dx_s.to(dtype=ctx.res_dtype) if dx_s.dtype != ctx.res_dtype else dx_s) if ctx.needs_input_grad[1] else None,
        dw if ctx.needs_input_grad[2] else None,
        None,
    )


_add_rmsnorm_zero_memset_fwd_op.register_autograd(
    _add_rmsnorm_zero_memset_bwd_wrapper, setup_context=_add_rmsnorm_zero_memset_setup_ctx
)


def _add_rmsnorm_zm_fwd_autocast(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
    with torch.amp.autocast("cuda", enabled=False):
        return _add_rmsnorm_zero_memset_fwd_op(x, residual, weight, eps)


def _add_rmsnorm_zm_bwd_autocast(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _add_rmsnorm_zero_memset_bwd_op(*args)


def _add_rmsnorm_zm_fwd_autocast_cpu(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
    with torch.amp.autocast("cpu", enabled=False):
        return _add_rmsnorm_zero_memset_fwd_op(x, residual, weight, eps)


def _add_rmsnorm_zm_bwd_autocast_cpu(*args: Any):
    with torch.amp.autocast("cpu", enabled=False):
        return _add_rmsnorm_zero_memset_bwd_op(*args)


_GB300_5B_AUTOCAST_LIB.impl("add_rmsnorm_fwd", _add_rmsnorm_zm_fwd_autocast, "AutocastCUDA")
_GB300_5B_AUTOCAST_LIB.impl("add_rmsnorm_bwd", _add_rmsnorm_zm_bwd_autocast, "AutocastCUDA")
_GB300_5B_AUTOCAST_LIB.impl("add_rmsnorm_fwd", _add_rmsnorm_zm_fwd_autocast_cpu, "AutocastCPU")
_GB300_5B_AUTOCAST_LIB.impl("add_rmsnorm_bwd", _add_rmsnorm_zm_bwd_autocast_cpu, "AutocastCPU")


# =============================================================================
# Pillar 6 Custom Ops: Decoder `DualPathS4PromptSkip` & `SobelBoundaryConvexUpsample2x`
# =============================================================================


def _validate_pw1x1_conv_resid_add(
    h: torch.Tensor,
    resid: torch.Tensor,
    w: torch.Tensor,
    comp_dtype_code: int,
    out_dtype_code: int,
) -> tuple[Any, Any, Any, Any, Any, torch.dtype, torch.dtype]:
    _check_supported_fp_tensors(h, resid, w)
    if h.ndim != 4 or resid.ndim != 4 or w.ndim != 4:
        raise ValueError(f"Expected 4D h, resid, w, got {h.ndim}D, {resid.ndim}D, {w.ndim}D")
    dev = h.device
    if resid.device != dev or w.device != dev:
        raise ValueError(f"Device mismatch: h={dev}, resid={resid.device}, w={w.device}")
    N, C_in, H, W = h.shape
    C_out = w.shape[0]
    if C_in <= 0 or C_out <= 0 or w.shape != (C_out, C_in, 1, 1):
        raise ValueError(f"Expected 1x1 conv weight {(C_out, C_in, 1, 1)}, got {tuple(w.shape)}")
    if resid.shape != (N, C_out, H, W):
        raise ValueError(f"Expected resid shape {(N, C_out, H, W)}, got {tuple(resid.shape)}")
    comp_dt = _check_dtype_code(comp_dtype_code)
    out_dt = _check_dtype_code(out_dtype_code)
    return N, C_in, C_out, H, W, comp_dt, out_dt


@torch.library.custom_op("gb300_5b::pw1x1_conv_resid_add_fwd", mutates_args=())
def _pw1x1_conv_resid_add_fwd_op(
    h: torch.Tensor,
    resid: torch.Tensor,
    w: torch.Tensor,
    comp_dtype_code: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> torch.Tensor:
    N, C_in, C_out, H, W, comp_dt, out_dt = _validate_pw1x1_conv_resid_add(
        h, resid, w, comp_dtype_code, out_dtype_code
    )
    M = N * H * W
    if M == 0:
        return _alloc_4d_layout((N, C_out, H, W), device=h.device, dtype=out_dt, channels_last=out_channels_last)

    # Only fuse `addmm(beta=1.0)` in `comp_dt` when `resid.dtype == comp_dt == out_dt` (never narrow FP32 `resid`!)
    if (
        h.is_cuda
        and not _is_fake_or_compiling(h, resid, w)
        and out_channels_last
        and comp_dt in (torch.bfloat16, torch.float16, torch.float32)
        and resid.dtype == comp_dt
        and out_dt == comp_dt
    ):
        with torch.cuda.device(h.device):
            h_2d = _to_nhwc_contiguous_4d(_cast_fp_if_needed(h, comp_dt)).view(M, C_in)
            r_2d = _to_nhwc_contiguous_4d(resid).view(M, C_out)
            w_2d = _contig(_cast_fp_if_needed(_resolve_neg(w), comp_dt).reshape(C_out, C_in))
            y_2d = torch.addmm(r_2d, h_2d, w_2d.t(), beta=1.0, alpha=1.0)
            y_4d = y_2d.view(N, H, W, C_out).permute(0, 3, 1, 2)
            return _enforce_exact_4d_layout(y_4d, channels_last=True)

    hc = _resolve_neg(h).to(dtype=comp_dt) if h.dtype != comp_dt else _resolve_neg(h)
    wc = _resolve_neg(w).to(dtype=comp_dt) if w.dtype != comp_dt else _resolve_neg(w)
    rc = _resolve_neg(resid)
    y = rc + F.conv2d(hc, wc).to(dtype=rc.dtype)
    y = y.to(dtype=out_dt) if y.dtype != out_dt else y
    return _enforce_exact_4d_layout(y, channels_last=out_channels_last)


@_pw1x1_conv_resid_add_fwd_op.register_fake
def _(
    h: torch.Tensor,
    resid: torch.Tensor,
    w: torch.Tensor,
    comp_dtype_code: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> torch.Tensor:
    N, _C_in, C_out, H, W, _comp_dt, out_dt = _validate_pw1x1_conv_resid_add(
        h, resid, w, comp_dtype_code, out_dtype_code
    )
    return _alloc_4d_layout((N, C_out, H, W), device=resid.device, dtype=out_dt, channels_last=out_channels_last)


def _pw1x1_conv_resid_add_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    h, resid, w, comp_dtype_code, _out_dt, _out_cl = inputs
    ctx.set_materialize_grads(False)
    need_dh = bool(ctx.needs_input_grad[0])
    need_dw = bool(ctx.needs_input_grad[2])
    ctx.save_for_backward(h if need_dw else None, w if (need_dh or need_dw) else None)
    ctx.comp_dt = _CODE_TO_DTYPE[int(comp_dtype_code)]
    ctx.h_dtype = h.dtype
    ctx.h_cl = _is_strict_channels_last_4d(h)
    ctx.r_dtype = resid.dtype
    ctx.r_cl = _is_strict_channels_last_4d(resid)


def _pw1x1_conv_resid_add_bwd(ctx: Any, dy: torch.Tensor | None):
    if dy is None:
        return None, None, None, None, None, None
    h, w = ctx.saved_tensors
    comp_dt = ctx.comp_dt

    d_resid = None
    if ctx.needs_input_grad[1]:
        d_resid = dy.to(dtype=ctx.r_dtype) if dy.dtype != ctx.r_dtype else dy
        d_resid = _enforce_exact_4d_layout(d_resid, channels_last=ctx.r_cl)

    need_dh = bool(ctx.needs_input_grad[0])
    need_dw = bool(ctx.needs_input_grad[2])
    dh = None
    dw = None
    if need_dh or need_dw:
        assert w is not None
        N, C_out, H, W = dy.shape
        C_in = w.shape[1]
        M = N * H * W
        is_empty = isinstance(M, int) and M == 0
        with torch.amp.autocast(device_type=dy.device.type, enabled=False):
            dy_r = _resolve_neg(dy)
            if dy_r.dtype != ctx.r_dtype:
                dy_r = dy_r.to(dtype=ctx.r_dtype)
            dy_comp = dy_r.to(dtype=comp_dt) if dy_r.dtype != comp_dt else dy_r
            dy_2d = _to_nhwc_contiguous_4d(dy_comp).view(M, C_out)
            if need_dw:
                assert h is not None
                h_r = _resolve_neg(h)
                h_c = h_r.to(dtype=comp_dt) if h_r.dtype != comp_dt else h_r
                h_2d = _to_nhwc_contiguous_4d(h_c).view(M, C_in)
                dw_2d = torch.zeros((C_out, C_in), device=w.device, dtype=comp_dt) if is_empty else torch.mm(dy_2d.t(), h_2d)
                dw = _view_weight_grad_matching_param(dw_2d, w)
            if need_dh:
                w_r = _resolve_neg(w)
                w_c = w_r.to(dtype=comp_dt) if w_r.dtype != comp_dt else w_r
                w_2d = _contig(w_c.reshape(C_out, C_in))
                dh_2d = torch.zeros((M, C_in), device=dy.device, dtype=comp_dt) if is_empty else torch.mm(dy_2d, w_2d)
                dh_4d = dh_2d.view(N, H, W, C_in).permute(0, 3, 1, 2)
                dh_4d = dh_4d.to(dtype=ctx.h_dtype) if dh_4d.dtype != ctx.h_dtype else dh_4d
                dh = _enforce_exact_4d_layout(dh_4d, channels_last=ctx.h_cl)

    return dh, d_resid, dw, None, None, None


_pw1x1_conv_resid_add_fwd_op.register_autograd(
    _pw1x1_conv_resid_add_bwd, setup_context=_pw1x1_conv_resid_add_setup_ctx
)


def _pw1x1_conv_resid_add_autocast_cuda(
    h: torch.Tensor,
    resid: torch.Tensor,
    w: torch.Tensor,
    comp_dtype_code: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _pw1x1_conv_resid_add_fwd_op(h, resid, w, comp_dtype_code, out_dtype_code, out_channels_last)


def _pw1x1_conv_resid_add_autocast_cpu(
    h: torch.Tensor,
    resid: torch.Tensor,
    w: torch.Tensor,
    comp_dtype_code: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> torch.Tensor:
    with torch.amp.autocast("cpu", enabled=False):
        return _pw1x1_conv_resid_add_fwd_op(h, resid, w, comp_dtype_code, out_dtype_code, out_channels_last)


_GB300_5B_AUTOCAST_LIB.impl(
    "pw1x1_conv_resid_add_fwd", _pw1x1_conv_resid_add_autocast_cuda, "AutocastCUDA"
)
_GB300_5B_AUTOCAST_LIB.impl(
    "pw1x1_conv_resid_add_fwd", _pw1x1_conv_resid_add_autocast_cpu, "AutocastCPU"
)

_EagerPW1x1ConvResidAddFn = _make_fast_eager_autograd_fn(
    _pw1x1_conv_resid_add_fwd_op._init_fn,
    _pw1x1_conv_resid_add_setup_ctx,
    _pw1x1_conv_resid_add_bwd,
    _pw1x1_conv_resid_add_fwd_op,
)


def _dispatch_pw1x1_conv_resid_add(
    h: torch.Tensor,
    resid: torch.Tensor,
    w: torch.Tensor,
    comp_code: int,
    ret_code: int,
    is_cl: bool,
) -> torch.Tensor:
    if _can_use_fast_eager(h, resid, w):
        if not _any_requires_grad(h, resid, w):
            with torch.no_grad():
                return _call_without_autocast(
                    h.device.type,
                    _pw1x1_conv_resid_add_fwd_op._init_fn,
                    h, resid, w, comp_code, ret_code, is_cl,
                )
        return _EagerPW1x1ConvResidAddFn.apply(h, resid, w, comp_code, ret_code, is_cl)
    return _pw1x1_conv_resid_add_fwd_op(h, resid, w, comp_code, ret_code, is_cl)


def _validate_sobel_shared_f2_conv(
    f2: torch.Tensor,
    w_3x3: torch.Tensor,
    w_1x1: torch.Tensor,
    b_1x1: torch.Tensor | None,
    comp_dtype_code: int,
) -> tuple[Any, Any, Any, Any, Any, Any, torch.dtype]:
    _check_supported_fp_tensors(f2, w_3x3, w_1x1, b_1x1)
    if f2.ndim != 4 or w_3x3.ndim != 4 or w_1x1.ndim != 4:
        raise ValueError("Expected 4D f2, w_3x3, and w_1x1")
    dev = f2.device
    for name, t in (("w_3x3", w_3x3), ("w_1x1", w_1x1), ("b_1x1", b_1x1)):
        if t is not None and t.device != dev:
            raise ValueError(f"Device mismatch: f2 on {dev} vs {name} on {t.device}")
    N, C_in, H, W = f2.shape
    C_3 = w_3x3.shape[0]
    C_1 = w_1x1.shape[0]
    if C_in <= 0 or C_3 <= 0 or C_1 <= 0:
        raise ValueError(f"Expected positive channels, got C_in={C_in}, C_3={C_3}, C_1={C_1}")
    if w_3x3.shape[1:] != (C_in, 3, 3):
        raise ValueError(f"Expected w_3x3 shape {(C_3, C_in, 3, 3)}, got {tuple(w_3x3.shape)}")
    if w_1x1.shape[1:] != (C_in, 1, 1):
        raise ValueError(f"Expected w_1x1 shape {(C_1, C_in, 1, 1)}, got {tuple(w_1x1.shape)}")
    if b_1x1 is not None and b_1x1.shape != (C_1,):
        raise ValueError(f"Expected b_1x1 shape {(C_1,)}, got {tuple(b_1x1.shape)}")
    comp_dt = _check_dtype_code(comp_dtype_code)
    return N, C_in, C_3, C_1, H, W, comp_dt


@torch.library.custom_op("gb300_5b::sobel_shared_f2_conv_fwd", mutates_args=())
def _sobel_shared_f2_conv_fwd_op(
    f2: torch.Tensor,
    w_3x3: torch.Tensor,
    w_1x1: torch.Tensor,
    b_1x1: torch.Tensor | None,
    comp_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, _C_in, C_3, C_1, H, W, comp_dt = _validate_sobel_shared_f2_conv(f2, w_3x3, w_1x1, b_1x1, comp_dtype_code)
    out_cl = _is_strict_channels_last_4d(f2)
    if N == 0 or H == 0 or W == 0:
        return (
            _alloc_4d_layout((N, C_3, H, W), device=f2.device, dtype=comp_dt, channels_last=out_cl),
            _alloc_4d_layout((N, C_1, H, W), device=f2.device, dtype=comp_dt, channels_last=out_cl),
        )
    f2_c = _cast_fp_if_needed(_resolve_neg(f2), comp_dt)
    w3_c = _cast_fp_if_needed(_resolve_neg(w_3x3), comp_dt)
    w1_c = _cast_fp_if_needed(_resolve_neg(w_1x1), comp_dt)
    b1_c = _cast_fp_if_needed(_resolve_neg(b_1x1), comp_dt) if b_1x1 is not None else None
    ha = F.conv2d(f2_c, w3_c, None, stride=1, padding=1)
    logits_s2 = F.conv2d(f2_c, w1_c, b1_c, stride=1, padding=0)
    return (
        _enforce_exact_4d_layout(ha, channels_last=out_cl),
        _enforce_exact_4d_layout(logits_s2, channels_last=out_cl),
    )


@_sobel_shared_f2_conv_fwd_op.register_fake
def _(
    f2: torch.Tensor,
    w_3x3: torch.Tensor,
    w_1x1: torch.Tensor,
    b_1x1: torch.Tensor | None,
    comp_dtype_code: int,
):
    N, _C_in, C_3, C_1, H, W, comp_dt = _validate_sobel_shared_f2_conv(f2, w_3x3, w_1x1, b_1x1, comp_dtype_code)
    out_cl = _is_strict_channels_last_4d(f2)
    return (
        _alloc_4d_layout((N, C_3, H, W), device=f2.device, dtype=comp_dt, channels_last=out_cl),
        _alloc_4d_layout((N, C_1, H, W), device=f2.device, dtype=comp_dt, channels_last=out_cl),
    )


def _safe_tensor_version(t: torch.Tensor) -> int:
    return -1 if t.is_inference() else int(t._version)


def _pack_lazy_saved(t: torch.Tensor) -> tuple[torch.Tensor, int]:
    if t.is_inference():
        with torch.inference_mode(False):
            t_snap = t.clone()
        return (t_snap, _safe_tensor_version(t_snap))
    return (t, int(t._version))


def _unpack_lazy_saved(entry: tuple[torch.Tensor, int] | None) -> torch.Tensor | None:
    if entry is None:
        return None
    t_saved, ver = entry
    cur_ver = _safe_tensor_version(t_saved)
    if (
        not getattr(torch.autograd.graph, "_allow_mutation_on_saved_tensors_enabled", False)
        and cur_ver != ver
    ):
        raise RuntimeError(
            f"one of the variables needed for gradient computation has been modified by an inplace operation: "
            f"[{t_saved.type()} {list(t_saved.shape)}] is at version {cur_ver}; expected version {ver} instead."
        )
    return t_saved


def _sobel_shared_f2_conv_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    f2, w_3x3, w_1x1, b_1x1, comp_dtype_code = inputs
    ctx.set_materialize_grads(False)
    need_df2 = bool(ctx.needs_input_grad[0])
    need_dw3 = bool(ctx.needs_input_grad[1])
    need_dw1 = bool(ctx.needs_input_grad[2])
    has_st_hooks = torch._C._autograd._top_saved_tensors_default_hooks(True) is not None
    if _is_fake_or_compiling(f2, w_3x3, w_1x1) or has_st_hooks:
        ctx._use_ctx_saved = True
        ctx.save_for_backward(
            _clone_if_inference(f2) if (need_dw3 or need_dw1) else None,
            _clone_if_inference(w_3x3) if (need_df2 or need_dw3) else None,
            _clone_if_inference(w_1x1) if (need_df2 or need_dw1) else None,
        )
    else:
        # Per-branch lazy version check (preserving `requires_grad` for `create_graph=True` & snapshotting
        # inference tensors so subsequent `inference_mode()` weight mutations cannot corrupt `f2.grad`!).
        ctx._use_ctx_saved = False
        ctx._lazy_f2 = _pack_lazy_saved(f2) if (need_dw3 or need_dw1) else None
        ctx._lazy_w3 = _pack_lazy_saved(w_3x3) if (need_df2 or need_dw3) else None
        ctx._lazy_w1 = _pack_lazy_saved(w_1x1) if (need_df2 or need_dw1) else None
    ctx.dev = f2.device
    ctx.f2_shape = (f2.shape[0], f2.shape[1], f2.shape[2], f2.shape[3])
    ctx.w3_shape = tuple(w_3x3.shape)
    ctx.w3_dtype = w_3x3.dtype
    ctx.w1_shape = tuple(w_1x1.shape)
    ctx.w1_strides = tuple(w_1x1.stride())
    ctx.w1_dtype = w_1x1.dtype
    ctx.has_b1 = b_1x1 is not None
    ctx.b1_dtype = b_1x1.dtype if b_1x1 is not None else w_1x1.dtype
    ctx.comp_dt = _CODE_TO_DTYPE[int(comp_dtype_code)]
    ctx.f2_dtype = f2.dtype
    ctx.f2_cl = _is_strict_channels_last_4d(f2)
    ctx.w3_cl = _is_strict_channels_last_4d(w_3x3)


def _sobel_shared_f2_conv_bwd(
    ctx: Any, dha: torch.Tensor | None, dlogits: torch.Tensor | None
):
    if dha is None and dlogits is None:
        return None, None, None, None, None
    need_df2 = bool(ctx.needs_input_grad[0])
    need_dw3 = bool(ctx.needs_input_grad[1])
    need_dw1 = bool(ctx.needs_input_grad[2])
    need_db1 = bool(ctx.has_b1 and ctx.needs_input_grad[3])

    if ctx._use_ctx_saved:
        f2, w_3x3, w_1x1 = ctx.saved_tensors
    else:
        need_f2_now = (dha is not None and need_dw3) or (dlogits is not None and need_dw1)
        f2 = _unpack_lazy_saved(ctx._lazy_f2) if need_f2_now else None
        w_3x3 = _unpack_lazy_saved(ctx._lazy_w3) if (dha is not None and (need_df2 or need_dw3)) else None
        w_1x1 = _unpack_lazy_saved(ctx._lazy_w1) if (dlogits is not None and (need_df2 or need_dw1)) else None

    N, C_in, H, W = ctx.f2_shape
    C_m = ctx.w1_shape[0]
    M = N * H * W
    is_empty = (
        (isinstance(N, int) and N == 0)
        or (isinstance(H, int) and H == 0)
        or (isinstance(W, int) and W == 0)
        or (isinstance(M, int) and M == 0)
    )
    comp_dt = ctx.comp_dt
    dev = ctx.dev

    if is_empty:
        df2_z = (
            _alloc_4d_layout((N, C_in, H, W), device=dev, dtype=ctx.f2_dtype, channels_last=ctx.f2_cl).zero_()
            if (need_df2 and (dha is not None or dlogits is not None))
            else None
        )
        dw3_z = (
            _alloc_4d_layout(ctx.w3_shape, device=dev, dtype=ctx.w3_dtype, channels_last=ctx.w3_cl).zero_()
            if (need_dw3 and dha is not None)
            else None
        )
        dw1_z = (
            (
                torch.empty_strided(ctx.w1_shape, ctx.w1_strides, device=dev, dtype=ctx.w1_dtype).zero_()
                if (
                    all(isinstance(d, int) for d in ctx.w1_shape)
                    and all(isinstance(s, int) for s in ctx.w1_strides)
                    and _has_non_overlapping_strides(ctx.w1_shape, ctx.w1_strides)
                )
                else torch.zeros(ctx.w1_shape, device=dev, dtype=ctx.w1_dtype)
            )
            if (need_dw1 and dlogits is not None)
            else None
        )
        db1_z = (
            torch.zeros((C_m,), device=dev, dtype=ctx.b1_dtype)
            if (need_db1 and dlogits is not None)
            else None
        )
        return df2_z, dw3_z, dw1_z, db1_z, None

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        f2_c = _cast_fp_if_needed(_resolve_neg(f2), comp_dt) if f2 is not None else None
        w3_c = _cast_fp_if_needed(_resolve_neg(w_3x3), comp_dt) if w_3x3 is not None else None
        w1_c = _cast_fp_if_needed(_resolve_neg(w_1x1), comp_dt) if w_1x1 is not None else None

        acc_dt = torch.promote_types(ctx.f2_dtype, comp_dt)
        df2_acc = None
        dw3 = None
        if dha is not None and (need_df2 or need_dw3):
            assert w3_c is not None
            dha_c = _cast_fp_if_needed(_resolve_neg(dha), comp_dt)
            f2_conv_in = f2_c if f2_c is not None else torch.empty((N, C_in, H, W), device=dev, dtype=comp_dt)
            dx_3, dw_3, _ = torch.ops.aten.convolution_backward(
                dha_c, f2_conv_in, w3_c, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1,
                [need_df2, need_dw3, False],
            )
            if need_df2 and dx_3 is not None:
                df2_acc = dx_3.to(dtype=acc_dt) if dx_3.dtype != acc_dt else dx_3
            if need_dw3 and dw_3 is not None and w_3x3 is not None:
                dw3 = _enforce_exact_4d_layout(dw_3.to(dtype=w_3x3.dtype), channels_last=ctx.w3_cl)

        dw1 = None
        db1 = None
        if dlogits is not None and (need_df2 or need_dw1 or need_db1):
            dl_c = _cast_fp_if_needed(_resolve_neg(dlogits), comp_dt)
            dl_2d = _to_nhwc_contiguous_4d(dl_c).view(M, C_m)
            if need_db1:
                db1 = dl_2d.sum(dim=0).to(dtype=ctx.b1_dtype)
            if need_dw1:
                assert f2_c is not None and w_1x1 is not None
                f2_2d = _to_nhwc_contiguous_4d(f2_c).view(M, C_in)
                dw1_2d = torch.mm(dl_2d.t(), f2_2d)
                dw1 = _view_weight_grad_matching_param(dw1_2d, w_1x1)
            if need_df2:
                assert w1_c is not None
                w1_2d = _contig(w1_c.reshape(C_m, C_in))
                if (
                    df2_acc is not None
                    and df2_acc.is_cuda
                    and not torch.is_grad_enabled()
                    and comp_dt == acc_dt
                    and comp_dt in (torch.bfloat16, torch.float32)
                    and _is_strict_channels_last_4d(df2_acc)
                ):
                    # Accumulate directly into freshly allocated `df2_acc` in `comp_dt` (`0` 402.7 MB alloc, `0` add kernel!)
                    df2_acc.permute(0, 2, 3, 1).view(M, C_in).addmm_(dl_2d, w1_2d, beta=1.0, alpha=1.0)
                else:
                    dx1_2d = torch.mm(dl_2d, w1_2d)
                    dx1_4d = dx1_2d.view(N, H, W, C_in).permute(0, 3, 1, 2)
                    if not ctx.f2_cl:
                        dx1_4d = dx1_4d.contiguous()
                    if dx1_4d.dtype != acc_dt:
                        dx1_4d = dx1_4d.to(dtype=acc_dt)
                    df2_acc = (df2_acc + dx1_4d) if df2_acc is not None else dx1_4d

        df2 = None
        if df2_acc is not None:
            df2 = _enforce_exact_4d_layout(
                df2_acc.to(dtype=ctx.f2_dtype) if df2_acc.dtype != ctx.f2_dtype else df2_acc,
                channels_last=ctx.f2_cl,
            )
            df2 = _enforce_exact_4d_layout(df2, channels_last=ctx.f2_cl)

    return df2, dw3, dw1, db1, None


_sobel_shared_f2_conv_fwd_op.register_autograd(
    _sobel_shared_f2_conv_bwd, setup_context=_sobel_shared_f2_conv_setup_ctx
)


def _sobel_shared_f2_conv_autocast_cuda(
    f2: torch.Tensor,
    w_3x3: torch.Tensor,
    w_1x1: torch.Tensor,
    b_1x1: torch.Tensor | None,
    comp_dtype_code: int,
):
    with torch.amp.autocast("cuda", enabled=False):
        return _sobel_shared_f2_conv_fwd_op(f2, w_3x3, w_1x1, b_1x1, comp_dtype_code)


def _sobel_shared_f2_conv_autocast_cpu(
    f2: torch.Tensor,
    w_3x3: torch.Tensor,
    w_1x1: torch.Tensor,
    b_1x1: torch.Tensor | None,
    comp_dtype_code: int,
):
    with torch.amp.autocast("cpu", enabled=False):
        return _sobel_shared_f2_conv_fwd_op(f2, w_3x3, w_1x1, b_1x1, comp_dtype_code)


_GB300_5B_AUTOCAST_LIB.impl(
    "sobel_shared_f2_conv_fwd", _sobel_shared_f2_conv_autocast_cuda, "AutocastCUDA"
)
_GB300_5B_AUTOCAST_LIB.impl(
    "sobel_shared_f2_conv_fwd", _sobel_shared_f2_conv_autocast_cpu, "AutocastCPU"
)

_EagerSobelSharedF2ConvFn = _make_fast_eager_autograd_fn(
    _sobel_shared_f2_conv_fwd_op._init_fn,
    _sobel_shared_f2_conv_setup_ctx,
    _sobel_shared_f2_conv_bwd,
    _sobel_shared_f2_conv_fwd_op,
)


def _dispatch_sobel_shared_f2_conv(
    f2: torch.Tensor,
    w_3x3: torch.Tensor,
    w_1x1: torch.Tensor,
    b_1x1: torch.Tensor | None,
    comp_code: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _can_use_fast_eager(f2, w_3x3, w_1x1, b_1x1):
        if not _any_requires_grad(f2, w_3x3, w_1x1, b_1x1):
            with torch.no_grad():
                return _call_without_autocast(
                    f2.device.type,
                    _sobel_shared_f2_conv_fwd_op._init_fn,
                    f2, w_3x3, w_1x1, b_1x1, comp_code,
                )
        return _EagerSobelSharedF2ConvFn.apply(f2, w_3x3, w_1x1, b_1x1, comp_code)
    return _sobel_shared_f2_conv_fwd_op(f2, w_3x3, w_1x1, b_1x1, comp_code)


# =============================================================================
# Pillar 7 Custom Ops: Non-Differentiable Output Grad Memset Eliminators
# =============================================================================


def _hyena_fftconv2d_cpu_expr(
    x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int
) -> torch.Tensor:
    _B, C, _T, H, W = x.shape
    _Bk, C_k, _KH, _KW = k.shape
    g_sz = C // C_k
    acc_dt = (
        torch.float64
        if (x.dtype == torch.float64 or k.dtype == torch.float64 or shortcut.dtype == torch.float64)
        else torch.float32
    )
    k_exp = k if g_sz == 1 else k.repeat_interleave(g_sz, dim=1)
    fft_hw = (2 * int(H), 2 * int(W))
    fx = torch.fft.rfft2(x.to(acc_dt), s=fft_hw, dim=(3, 4))
    fk = torch.fft.rfft2(k_exp.to(acc_dt), s=fft_hw, dim=(2, 3)).unsqueeze(2)
    h_full = torch.fft.irfft2(fx * fk, s=fft_hw, dim=(3, 4))
    ch, cw = int(crop_h), int(crop_w)
    y = (
        h_full[:, :, :, ch : ch + int(H), cw : cw + int(W)]
        + shortcut.to(acc_dt).view(1, int(C), 1, 1, 1) * x.to(acc_dt)
    ).to(dtype=x.dtype)
    return _enforce_exact_contiguous_nd(y)


def _hyena_fftconv2d_cpu_build_caches(
    x_r: torch.Tensor, k_r: torch.Tensor, fake_outs: tuple[Any, ...]
) -> tuple[torch.Tensor, ...]:
    B, C, T, H, W = x_r.shape
    Bk, C_k, KH, KW = k_r.shape
    N_frames = B * C * T
    BkCk = Bk * C_k
    t_xr, t_xi, t_xnr, t_xni, t_kr, t_ki, t_knr, t_kni = fake_outs[1:9]
    z = lambda t: torch.empty(0, device=x_r.device, dtype=t.dtype)
    if t_kr.ndim == 3 and t_kr.shape[-1] == 32 and t_kr.shape[-2] == 64:
        fk64 = torch.fft.rfft2(k_r.float().reshape(BkCk, KH, KW), s=(64, 64), dim=(1, 2))
        Kr = fk64.real[:, :, :32].contiguous().to(dtype=t_kr.dtype)
        Ki = fk64.imag[:, :, :32].contiguous().to(dtype=t_ki.dtype)
        Knr = fk64.real[:, :, 32].contiguous().to(dtype=t_knr.dtype) if t_knr.numel() > 0 else z(t_knr)
        Kni = fk64.imag[:, :, 32].contiguous().to(dtype=t_kni.dtype) if t_kni.numel() > 0 else z(t_kni)
        if t_xr.numel() > 0:
            fx64 = torch.fft.rfft2(x_r.float().reshape(N_frames, H, W), s=(64, 64), dim=(1, 2))
            Xr = fx64.real[:, :, :32].contiguous().to(dtype=t_xr.dtype)
            Xi = fx64.imag[:, :, :32].contiguous().to(dtype=t_xi.dtype)
            Xnr = fx64.real[:, :, 32].contiguous().to(dtype=t_xnr.dtype) if t_xnr.numel() > 0 else z(t_xnr)
            Xni = fx64.imag[:, :, 32].contiguous().to(dtype=t_xni.dtype) if t_xni.numel() > 0 else z(t_xni)
        else:
            Xr, Xi, Xnr, Xni = z(t_xr), z(t_xi), z(t_xnr), z(t_xni)
        return (Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni)
    FH, FW = 2 * int(H), 2 * int(W)
    if t_kr.ndim == 3 and t_kr.numel() > 0:
        fk_s = torch.fft.rfft2(k_r.float().reshape(BkCk, KH, KW), s=(FH, FW), dim=(1, 2))
        Kr = fk_s.real.contiguous().to(dtype=t_kr.dtype)
        Ki = fk_s.imag.contiguous().to(dtype=t_ki.dtype)
        if t_xr.numel() > 0:
            fx_s = torch.fft.rfft2(x_r.float().reshape(N_frames, H, W), s=(FH, FW), dim=(1, 2))
            Xr = fx_s.real.contiguous().to(dtype=t_xr.dtype)
            Xi = fx_s.imag.contiguous().to(dtype=t_xi.dtype)
        else:
            Xr, Xi = z(t_xr), z(t_xi)
        return (Xr, Xi, z(t_xnr), z(t_xni), Kr, Ki, z(t_knr), z(t_kni))
    if t_kr.ndim == 5 and t_kr.numel() > 0:
        ks_ri = torch.view_as_real(torch.fft.rfft2(k_r.float(), s=(FH, FW), dim=(2, 3))).contiguous().to(dtype=t_kr.dtype)
        if t_xr.numel() > 0:
            xs_ri = torch.view_as_real(torch.fft.rfft2(x_r.float(), s=(FH, FW), dim=(3, 4))).contiguous().to(dtype=t_xr.dtype)
        else:
            xs_ri = z(t_xr)
        return (xs_ri, z(t_xnr), z(t_xnr), z(t_xnr), ks_ri, z(t_knr), z(t_knr), z(t_knr))
    return tuple(torch.zeros(t.shape, device=x_r.device, dtype=t.dtype) for t in fake_outs[1:])


def _hyena_fftconv2d_cpu_bwd_aten(
    dy: torch.Tensor,
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    need_dx: bool,
    need_dk: bool,
    need_ds: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    B, C, _T, H, W = x.shape
    Bk, C_k, KH, KW = k.shape
    g_sz = C // C_k
    acc_dt = (
        torch.float64
        if (
            dy.dtype == torch.float64
            or x.dtype == torch.float64
            or k.dtype == torch.float64
            or shortcut.dtype == torch.float64
        )
        else torch.float32
    )
    fft_hw = (2 * int(H), 2 * int(W))
    ch, cw = int(crop_h), int(crop_w)
    dy_f = dy.to(acc_dt)
    x_f = x.to(acc_dt)
    dx_c: torch.Tensor | None = None
    dk_c: torch.Tensor | None = None
    ds_c: torch.Tensor | None = None
    if need_dx or need_dk:
        h_rng = range(2 * int(H))[ch : ch + int(H)]
        w_rng = range(2 * int(W))[cw : cw + int(W)]
        eff_h = len(h_rng)
        eff_w = len(w_rng)
        if eff_h == 0 or eff_w == 0:
            if need_dx:
                dx_c = _enforce_exact_contiguous_nd(
                    (shortcut.to(acc_dt).view(1, int(C), 1, 1, 1) * dy_f).to(dtype=x.dtype)
                )
            if need_dk:
                dk_c = torch.zeros_like(k)
        else:
            dy_crop = dy_f.sum_to_size((int(B), int(C), int(_T), eff_h, eff_w))
            pad_top = int(h_rng.start)
            pad_bot = max(0, 2 * int(H) - int(h_rng.stop))
            pad_left = int(w_rng.start)
            pad_right = max(0, 2 * int(W) - int(w_rng.stop))
            dh_full = F.pad(dy_crop, (pad_left, pad_right, pad_top, pad_bot))
            fg = torch.fft.rfft2(dh_full, s=fft_hw, dim=(3, 4))
            if need_dx:
                k_f = k.to(acc_dt)
                k_exp = k_f if g_sz == 1 else k_f.repeat_interleave(g_sz, dim=1)
                fk = torch.fft.rfft2(k_exp, s=fft_hw, dim=(2, 3)).unsqueeze(2)
                dx_conv = torch.fft.irfft2(fg * fk.conj(), s=fft_hw, dim=(3, 4))[:, :, :, : int(H), : int(W)]
                dx_c = _enforce_exact_contiguous_nd(
                    (dx_conv + shortcut.to(acc_dt).view(1, int(C), 1, 1, 1) * dy_f).to(dtype=x.dtype)
                )
            if need_dk:
                fx = torch.fft.rfft2(x_f, s=fft_hw, dim=(3, 4))
                dk_freq = (fg * fx.conj()).sum(dim=2)
                if int(Bk) == 1 and int(B) > 1:
                    dk_freq = dk_freq.sum(dim=0, keepdim=True)
                if g_sz > 1:
                    dk_freq = dk_freq.reshape(int(Bk), int(C_k), g_sz, dk_freq.shape[-2], dk_freq.shape[-1]).sum(dim=2)
                dk_ir = torch.fft.irfft2(dk_freq, s=fft_hw, dim=(2, 3))[:, :, : int(KH), : int(KW)]
                if dk_ir.shape[-2] < int(KH) or dk_ir.shape[-1] < int(KW):
                    dk_ir = F.pad(
                        dk_ir,
                        (0, max(0, int(KW) - int(dk_ir.shape[-1])), 0, max(0, int(KH) - int(dk_ir.shape[-2]))),
                    )
                dk_c = dk_ir.to(dtype=k.dtype)
    if need_ds:
        ds_c = (dy_f * x_f).sum(dim=(0, 2, 3, 4)).to(dtype=shortcut.dtype)
    return dx_c, dk_c, ds_c


@torch.library.custom_op("gb300_5b::hyena_fftconv2d_v3_fwd", mutates_args=())
def _hyena_fftconv2d_zero_memset_fwd_op(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    save_cache: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    from second_opt.vos import hyena_nd

    if x.numel() == 0:
        return (
            torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format),
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
        )
    x_r = _resolve_neg(x)
    k_r = _resolve_neg(k)
    s_r = _resolve_neg(shortcut)
    with torch.no_grad():
        if not x_r.is_cuda and not _is_fake_or_compiling(x_r, k_r, s_r):
            y_cpu = _hyena_fftconv2d_cpu_expr(x_r, k_r, s_r, crop_h, crop_w)
            fake_outs = hyena_nd._hyena_fftconv2d_v2_fwd_op._abstract_fn(
                x_r, k_r, s_r, crop_h, crop_w, save_cache
            )
            caches_cpu = _hyena_fftconv2d_cpu_build_caches(x_r, k_r, fake_outs)
            return (y_cpu, *caches_cpu)
        if _can_use_fast_eager(x_r, k_r, s_r):
            raw_fwd = getattr(hyena_nd._hyena_fftconv2d_v2_fwd_op, "_init_fn", hyena_nd._hyena_fftconv2d_v2_fwd_op)
            with torch.cuda.device(x_r.device):
                outs = _call_without_autocast(x_r.device.type, raw_fwd, x_r, k_r, s_r, crop_h, crop_w, save_cache)
        elif x_r.is_cuda:
            with _cuda_device_guard(x_r.device, x_r, k_r, s_r):
                outs = hyena_nd._hyena_fftconv2d_v2_fwd_op(x_r, k_r, s_r, crop_h, crop_w, save_cache)
        else:
            outs = hyena_nd._hyena_fftconv2d_v2_fwd_op(x_r, k_r, s_r, crop_h, crop_w, save_cache)
        return (_enforce_exact_contiguous_nd(outs[0]), *outs[1:])


@_hyena_fftconv2d_zero_memset_fwd_op.register_fake
def _(x, k, shortcut, crop_h, crop_w, save_cache):
    from second_opt.vos import hyena_nd

    if x.numel() == 0:
        y_f = torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format)
        return (
            y_f,
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
        )
    outs = hyena_nd._hyena_fftconv2d_v2_fwd_op._abstract_fn(x, k, shortcut, crop_h, crop_w, save_cache)
    y_f = torch.empty(x.shape, device=x.device, dtype=outs[0].dtype, memory_format=torch.contiguous_format)
    return (y_f, *outs[1:])


def _hyena_fftconv2d_zero_memset_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x, k, shortcut, crop_h, crop_w, _save_cache = inputs
    _y, Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni = output
    ctx.mark_non_differentiable(Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, k, shortcut, Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni)
    ctx.meta = (int(crop_h), int(crop_w))


def _hyena_fftconv2d_zero_memset_bwd(
    ctx: Any, dy: torch.Tensor | None, *_unused: Any
):
    if dy is None:
        return None, None, None, None, None, None
    from second_opt.vos import hyena_nd

    x, k, shortcut, Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni = ctx.saved_tensors
    if x.numel() == 0:
        return (
            torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format).zero_()
            if ctx.needs_input_grad[0]
            else None,
            torch.zeros_like(k) if ctx.needs_input_grad[1] else None,
            torch.zeros_like(shortcut) if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
        )
    crop_h, crop_w = ctx.meta
    x_r = _resolve_neg(x)
    k_r = _resolve_neg(k)
    s_r = _resolve_neg(shortcut)
    dy_r = _resolve_neg(dy)
    Xr_r, Xi_r, Xnr_r, Xni_r, Kr_r, Ki_r, Knr_r, Kni_r = (
        _resolve_neg(t) for t in (Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni)
    )
    if not dy_r.is_cuda or torch.is_grad_enabled():
        need_dx = bool(ctx.needs_input_grad[0])
        need_dk = bool(ctx.needs_input_grad[1])
        need_ds = bool(ctx.needs_input_grad[2])
        if not (need_dx or need_dk or need_ds):
            return None, None, None, None, None, None
        with torch.amp.autocast(device_type=dy_r.device.type, enabled=False):
            dx_c, dk_c, ds_c = _hyena_fftconv2d_cpu_bwd_aten(
                dy_r, x_r, k_r, s_r, crop_h, crop_w, need_dx, need_dk, need_ds
            )
        return (dx_c, dk_c, ds_c, None, None, None)
    if _can_use_fast_eager(dy_r, x_r, k_r, s_r, Xr_r):
        raw_bwd = getattr(hyena_nd._hyena_fftconv2d_v2_bwd_op, "_init_fn", hyena_nd._hyena_fftconv2d_v2_bwd_op)
        with torch.cuda.device(dy_r.device):
            dx, dk, ds = _call_without_autocast(
                dy_r.device.type, raw_bwd, x_r, k_r, s_r, dy_r, Xr_r, Xi_r, Xnr_r, Xni_r, Kr_r, Ki_r, Knr_r, Kni_r, crop_h, crop_w
            )
    elif dy_r.is_cuda:
        with _cuda_device_guard(dy_r.device, dy_r, x_r, k_r, s_r, Xr_r):
            dx, dk, ds = hyena_nd._hyena_fftconv2d_v2_bwd_op(
                x_r, k_r, s_r, dy_r, Xr_r, Xi_r, Xnr_r, Xni_r, Kr_r, Ki_r, Knr_r, Kni_r, crop_h, crop_w
            )
    else:
        dx, dk, ds = hyena_nd._hyena_fftconv2d_v2_bwd_op(
            x_r, k_r, s_r, dy_r, Xr_r, Xi_r, Xnr_r, Xni_r, Kr_r, Ki_r, Knr_r, Kni_r, crop_h, crop_w
        )
    return (
        _enforce_exact_contiguous_nd(dx) if ctx.needs_input_grad[0] else None,
        dk if ctx.needs_input_grad[1] else None,
        ds if ctx.needs_input_grad[2] else None,
        None,
        None,
        None,
    )


_hyena_fftconv2d_zero_memset_fwd_op.register_autograd(
    _hyena_fftconv2d_zero_memset_bwd, setup_context=_hyena_fftconv2d_zero_memset_setup_ctx
)


@_rebind_autograd_fn_name("_EagerHyenaFFTConv2dZmFn")
class _RawEagerHyenaFFTConv2dZmFn:
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        k: torch.Tensor,
        shortcut: torch.Tensor,
        crop_h: int,
        crop_w: int,
        save_cache: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        y, Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni = _call_without_autocast(
            x.device.type,
            _hyena_fftconv2d_zero_memset_fwd_op._init_fn,
            x, k, shortcut, int(crop_h), int(crop_w), bool(save_cache),
        )
        ctx.save_for_backward(x, k, shortcut, Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni)
        ctx.meta = (int(crop_h), int(crop_w))
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor | None):
        return _hyena_fftconv2d_zero_memset_bwd(ctx, dy)


class _EagerHyenaFFTConv2dZmFn:
    forward = staticmethod(_RawEagerHyenaFFTConv2dZmFn.forward)
    backward = staticmethod(_RawEagerHyenaFFTConv2dZmFn.backward)

    @staticmethod
    def apply(
        x: torch.Tensor,
        k: torch.Tensor,
        shortcut: torch.Tensor,
        crop_h: int,
        crop_w: int,
        save_cache: bool,
    ) -> torch.Tensor:
        if _is_fake_or_compiling(x, k, shortcut):
            return _hyena_fftconv2d_zero_memset_fwd_op(
                x, k, shortcut, int(crop_h), int(crop_w), bool(save_cache)
            )[0]
        return _RawEagerHyenaFFTConv2dZmFn.apply(x, k, shortcut, crop_h, crop_w, save_cache)


def _hyena_fftconv2d_zm_autocast(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_fftconv2d_zero_memset_fwd_op(*args)


def _hyena_fftconv2d_zm_autocast_cpu(*args: Any):
    with torch.amp.autocast("cpu", enabled=False):
        return _hyena_fftconv2d_zero_memset_fwd_op(*args)


_GB300_5B_AUTOCAST_LIB.impl("hyena_fftconv2d_v3_fwd", _hyena_fftconv2d_zm_autocast, "AutocastCUDA")
_GB300_5B_AUTOCAST_LIB.impl("hyena_fftconv2d_v3_fwd", _hyena_fftconv2d_zm_autocast_cpu, "AutocastCPU")


def _validate_fgn_dtype_code(out_dtype_code: int) -> tuple[torch.dtype, int]:
    from second_opt.vos import fused_gn_gelu as fgn

    code_i = int(out_dtype_code)
    out_dt = fgn._CODE_TO_DTYPE.get(code_i)
    if out_dt is None:
        raise ValueError(f"Unsupported GroupNorm out_dtype_code={out_dtype_code}; expected one of {sorted(fgn._CODE_TO_DTYPE)}")
    return out_dt, fgn._DTYPE_TO_CODE[out_dt]


def _validate_fgn_common_4d(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    out_dtype_code: int,
) -> tuple[Any, Any, Any, Any, int, torch.dtype, int]:
    from second_opt.vos import fused_gn_gelu as fgn

    if x.ndim != 4:
        raise ValueError(f"Expected 4D input, got {tuple(x.shape)}")
    if x.dtype not in fgn._DTYPE_TO_CODE:
        raise ValueError(f"Unsupported GroupNorm input dtype {x.dtype}")
    N, C, H, W = x.shape
    G = int(num_groups)
    if C <= 0 or G <= 0 or (C % G) != 0:
        raise ValueError(f"Invalid GroupNorm channels/groups: C={C}, num_groups={G}")
    if weight is not None and (weight.device != x.device or weight.shape != (C,)):
        raise ValueError(f"Invalid GroupNorm weight shape/device {tuple(weight.shape)} on {weight.device} vs {(C,)} on {x.device}")
    if bias is not None and (bias.device != x.device or bias.shape != (C,)):
        raise ValueError(f"Invalid GroupNorm bias shape/device {tuple(bias.shape)} on {bias.device} vs {(C,)} on {x.device}")
    out_dt, fgn_code = _validate_fgn_dtype_code(out_dtype_code)
    return N, C, H, W, G, out_dt, fgn_code


def _validate_fgn_ps2(
    up_ps: torch.Tensor,
    skip: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    out_dtype_code: int,
) -> tuple[Any, Any, Any, Any, int, torch.dtype, int]:
    from second_opt.vos import fused_gn_gelu as fgn

    if up_ps.ndim != 4 or up_ps.shape[1] <= 0 or (up_ps.shape[1] % 4) != 0:
        raise ValueError(f"Expected up_ps [N, 4*C, H4, W4], got {tuple(up_ps.shape)}")
    if up_ps.dtype not in fgn._DTYPE_TO_CODE:
        raise ValueError(f"Unsupported up_ps dtype {up_ps.dtype}")
    N, C4, H4, W4 = up_ps.shape
    C = C4 // 4
    G = int(num_groups)
    if G <= 0 or (C % G) != 0:
        raise ValueError(f"C={C} not divisible by num_groups={G}")
    if skip is not None:
        if skip.ndim != 4:
            raise ValueError(f"Expected 4D skip {(N, C, H4 * 2, W4 * 2)}, got {tuple(skip.shape)}")
        if skip.device != up_ps.device:
            raise ValueError(f"Device mismatch: up_ps on {up_ps.device} vs skip on {skip.device}")
        if skip.dtype not in fgn._DTYPE_TO_CODE:
            raise ValueError(f"Unsupported skip dtype {skip.dtype}")
        if skip.shape != (N, C, H4 * 2, W4 * 2):
            raise ValueError(f"Expected skip {(N, C, H4 * 2, W4 * 2)}, got {tuple(skip.shape)}")
    if weight is not None and (weight.device != up_ps.device or weight.shape != (C,)):
        raise ValueError(f"Invalid GroupNorm weight shape/device {tuple(weight.shape)} on {weight.device}")
    if bias is not None and (bias.device != up_ps.device or bias.shape != (C,)):
        raise ValueError(f"Invalid GroupNorm bias shape/device {tuple(bias.shape)} on {bias.device}")
    out_dt, fgn_code = _validate_fgn_dtype_code(out_dtype_code)
    return N, C, H4, W4, G, out_dt, fgn_code


def _fgn_cpu_gn_core_fwd(
    h_in_f: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    G: int,
    eps: float,
    gelu_mode: int,
    out_dt: torch.dtype,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = h_in_f.shape
    w_f = _resolve_neg(weight).float() if weight is not None else None
    b_f = _resolve_neg(bias).float() if bias is not None else None
    y_gn, mean, rstd = torch.ops.aten.native_group_norm(
        _contig(h_in_f), w_f, b_f, int(N), int(C), int(H * W), int(G), float(eps)
    )
    if int(gelu_mode) != _GELU_NONE:
        approx = "tanh" if int(gelu_mode) == _GELU_TANH else "none"
        y_gn = F.gelu(y_gn, approximate=approx)
    return (
        _enforce_exact_4d_layout(y_gn.to(dtype=out_dt), channels_last=bool(out_channels_last)),
        mean.to(dtype=torch.float32),
        rstd.to(dtype=torch.float32),
    )


def _fgn_cpu_gn_core_bwd(
    dy: torch.Tensor,
    h_in_f: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    G: int,
    gelu_mode: int,
    needs_dh: bool,
    needs_dw: bool,
    needs_db: bool,
    eps: float = 1e-5,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    N, C, H, W = h_in_f.shape
    dy_f = _resolve_neg(dy).float()
    w_f = _resolve_neg(weight).float() if weight is not None else None
    b_f = _resolve_neg(bias).float() if bias is not None else None
    if torch.is_grad_enabled():
        if int(gelu_mode) != _GELU_NONE:
            M_g = (C // int(G)) * H * W
            h_g = h_in_f.reshape(N, int(G), M_g)
            mean_g = h_g.mean(dim=-1, keepdim=True)
            diff_g = h_g - mean_g
            rstd_g = torch.rsqrt((diff_g * diff_g).mean(dim=-1, keepdim=True) + float(eps))
            z_gn = (diff_g * rstd_g).reshape(N, C, H, W)
            if w_f is not None:
                z_gn = z_gn * w_f.view(1, C, 1, 1)
            if b_f is not None:
                z_gn = z_gn + b_f.view(1, C, 1, 1)
            approx = "tanh" if int(gelu_mode) == _GELU_TANH else "none"
            dy_gn = torch.ops.aten.gelu_backward(dy_f, z_gn, approximate=approx)
        else:
            dy_gn = dy_f
        dh_f, dw_f, db_f = _differentiable_gn_bwd_core(
            dy_gn,
            h_in_f,
            w_f,
            b_f,
            int(G),
            float(eps),
            bool(needs_dh),
            bool(needs_dw and w_f is not None),
            bool(needs_db and b_f is not None),
        )
    else:
        m_f = _resolve_neg(mean).float()
        r_f = _resolve_neg(rstd).float()
        if int(gelu_mode) != _GELU_NONE:
            z_gn = ((h_in_f.view(N, G, C // G, H, W) - m_f.view(N, G, 1, 1, 1)) * r_f.view(N, G, 1, 1, 1)).view(N, C, H, W)
            if w_f is not None:
                z_gn = z_gn * w_f.view(1, C, 1, 1)
            if b_f is not None:
                z_gn = z_gn + b_f.view(1, C, 1, 1)
            approx = "tanh" if int(gelu_mode) == _GELU_TANH else "none"
            dy_gn = torch.ops.aten.gelu_backward(dy_f, z_gn, approximate=approx)
        else:
            dy_gn = dy_f
        dh_f, dw_f, db_f = torch.ops.aten.native_group_norm_backward(
            _contig(dy_gn),
            _contig(h_in_f),
            m_f,
            r_f,
            w_f,
            int(N),
            int(C),
            int(H * W),
            int(G),
            [bool(needs_dh), bool(needs_dw and w_f is not None), bool(needs_db and b_f is not None)],
        )
    dw_out = dw_f.to(dtype=weight.dtype) if (needs_dw and weight is not None and dw_f is not None) else None
    db_out = db_f.to(dtype=bias.dtype) if (needs_db and bias is not None and db_f is not None) else None
    return (dh_f if needs_dh else None), dw_out, db_out


def _fgn_raw_gn_gelu_fwd(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    G: int,
    eps: float,
    gelu_mode: int,
    fgn_code: int,
    out_channels_last: bool,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], bool]:
    from second_opt.vos import fused_gn_gelu as fgn

    x_r = _resolve_neg(x)
    w_r = _resolve_neg(weight) if weight is not None else None
    b_r = _resolve_neg(bias) if bias is not None else None
    if not x_r.is_cuda and not _is_fake_or_compiling(x_r, w_r, b_r):
        out_dt = fgn._CODE_TO_DTYPE[int(fgn_code)]
        return _fgn_cpu_gn_core_fwd(x_r.float(), w_r, b_r, G, eps, gelu_mode, out_dt, out_channels_last), False
    use_l2 = bool(
        isinstance(x_r.shape[0], int)
        and getattr(fgn, "_D3_L2_CHUNK_GN_ENABLED", False)
        and fgn._can_use_d3_l2_gn(x_r.shape[0], x_r.shape[1], x_r.shape[2], x_r.shape[3])
    )
    fwd_op = fgn._fused_gn_gelu_l2_fwd_op if use_l2 else fgn._fused_gn_gelu_fwd_op
    if _can_use_fast_eager(x_r, w_r, b_r):
        raw_fn = getattr(fwd_op, "_init_fn", fwd_op)
        with torch.cuda.device(x_r.device):
            y, m, r = _call_without_autocast(
                x_r.device.type, raw_fn, x_r, w_r, b_r, G, eps, gelu_mode, fgn_code, out_channels_last
            )
    elif x_r.is_cuda:
        with _cuda_device_guard(x_r.device, x_r, w_r, b_r):
            y, m, r = fwd_op(x_r, w_r, b_r, G, eps, gelu_mode, fgn_code, out_channels_last)
    else:
        y, m, r = fwd_op(x_r, w_r, b_r, G, eps, gelu_mode, fgn_code, out_channels_last)
    return (_enforce_exact_4d_layout(y, channels_last=bool(out_channels_last)), m, r), use_l2


@torch.library.custom_op("gb300_5b::fused_gn_gelu_fwd", mutates_args=())
def _fgn_gn_gelu_zm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W, G, out_dt, fgn_code = _validate_fgn_common_4d(x, weight, bias, num_groups, out_dtype_code)
    if N == 0 or H == 0 or W == 0:
        return (
            _alloc_4d_layout((N, C, H, W), device=x.device, dtype=out_dt, channels_last=bool(out_channels_last)),
            torch.zeros((N, G), device=x.device, dtype=torch.float32),
            torch.ones((N, G), device=x.device, dtype=torch.float32),
        )
    with torch.no_grad():
        outs, _ = _fgn_raw_gn_gelu_fwd(x, weight, bias, G, eps, gelu_mode, fgn_code, out_channels_last)
        return outs


@_fgn_gn_gelu_zm_fwd.register_fake
def _(x, weight, bias, num_groups, eps, gelu_mode, out_dtype_code, out_channels_last):
    N, C, H, W, G, out_dt, _fgn_code = _validate_fgn_common_4d(x, weight, bias, num_groups, out_dtype_code)
    return (
        _alloc_4d_layout((N, C, H, W), device=x.device, dtype=out_dt, channels_last=bool(out_channels_last)),
        torch.empty((N, G), device=x.device, dtype=torch.float32),
        torch.empty((N, G), device=x.device, dtype=torch.float32),
    )


def _fgn_gn_gelu_zm_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    from second_opt.vos import fused_gn_gelu as fgn

    x = inputs[0]
    _y, mean, rstd = output
    ctx.mark_non_differentiable(mean, rstd)
    ctx.set_materialize_grads(False)
    use_l2 = bool(
        x.is_cuda
        and isinstance(x.shape[0], int)
        and getattr(fgn, "_D3_L2_CHUNK_GN_ENABLED", False)
        and fgn._can_use_d3_l2_gn(x.shape[0], x.shape[1], x.shape[2], x.shape[3])
    )
    ctx._use_l2 = use_l2
    if use_l2:
        fgn._fused_gn_gelu_l2_setup_context(ctx, inputs, output)
    else:
        fgn._fused_gn_gelu_setup_context(ctx, inputs, output)
    ctx.eps = float(inputs[4])
    ctx.dx_channels_last = _is_strict_channels_last_4d(x)


def _fgn_gn_gelu_zm_bwd(ctx: Any, dy: torch.Tensor | None, _dm: Any = None, _dr: Any = None):
    if dy is None:
        return (None,) * 8
    from second_opt.vos import fused_gn_gelu as fgn

    x, weight, bias, mean, rstd = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dw = bool(ctx.needs_input_grad[1] and weight is not None)
    needs_db = bool(ctx.needs_input_grad[2] and bias is not None)
    N, C, H, W = x.shape
    if N == 0 or H == 0 or W == 0:
        return (
            _alloc_4d_layout((N, C, H, W), device=x.device, dtype=x.dtype, channels_last=bool(ctx.dx_channels_last)).zero_()
            if needs_dx
            else None,
            torch.zeros_like(weight) if needs_dw else None,
            torch.zeros_like(bias) if needs_db else None,
            None, None, None, None, None,
        )
    dy_r = _resolve_neg(dy)
    x_r = _resolve_neg(x)
    w_r = _resolve_neg(weight) if weight is not None else None
    b_r = _resolve_neg(bias) if bias is not None else None
    mean_r = _resolve_neg(mean)
    rstd_r = _resolve_neg(rstd)
    if not dy_r.is_cuda or torch.is_grad_enabled():
        with torch.amp.autocast(device_type=dy_r.device.type, enabled=False):
            dh_f, dw_c, db_c = _fgn_cpu_gn_core_bwd(
                dy_r, x_r.float(), w_r, b_r, mean_r, rstd_r, ctx.num_groups, ctx.gelu_mode, needs_dx, needs_dw, needs_db,
                eps=getattr(ctx, "eps", 1e-5),
            )
            dx_c = (
                _enforce_exact_4d_layout(dh_f.to(dtype=x_r.dtype), channels_last=bool(ctx.dx_channels_last))
                if (needs_dx and dh_f is not None)
                else None
            )
        return (dx_c, dw_c, db_c, None, None, None, None, None)

    bwd_op = fgn._fused_gn_gelu_l2_bwd_op if getattr(ctx, "_use_l2", False) else fgn._fused_gn_gelu_bwd_op
    if _can_use_fast_eager(dy_r, x_r, w_r, b_r, mean_r, rstd_r):
        raw_bwd = getattr(bwd_op, "_init_fn", bwd_op)
        with torch.cuda.device(dy_r.device):
            dx, dw, db = _call_without_autocast(
                dy_r.device.type,
                raw_bwd,
                dy_r, x_r, w_r, b_r, mean_r, rstd_r,
                ctx.num_groups, ctx.gelu_mode,
                needs_dx, needs_dw, needs_db, ctx.dx_channels_last,
            )
    elif dy_r.is_cuda:
        with _cuda_device_guard(dy_r.device, dy_r, x_r, w_r, b_r, mean_r, rstd_r):
            dx, dw, db = bwd_op(
                dy_r, x_r, w_r, b_r, mean_r, rstd_r,
                ctx.num_groups, ctx.gelu_mode,
                needs_dx, needs_dw, needs_db, ctx.dx_channels_last,
            )
    else:
        dx, dw, db = bwd_op(
            dy_r, x_r, w_r, b_r, mean_r, rstd_r,
            ctx.num_groups, ctx.gelu_mode,
            needs_dx, needs_dw, needs_db, ctx.dx_channels_last,
        )
    return (
        _enforce_exact_4d_layout(dx, channels_last=bool(ctx.dx_channels_last)) if needs_dx else None,
        dw if needs_dw else None,
        db if needs_db else None,
        None, None, None, None, None,
    )


_fgn_gn_gelu_zm_fwd.register_autograd(_fgn_gn_gelu_zm_bwd, setup_context=_fgn_gn_gelu_zm_setup)


@_rebind_autograd_fn_name("_EagerFGNGNGeluZmFn")
class _RawEagerFGNGNGeluZmFn:
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        G: int,
        eps: float,
        gelu_mode: int,
        fgn_code: int,
        out_cl: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        (y, mean, rstd), use_l2 = _fgn_raw_gn_gelu_fwd(
            x, weight, bias, G, eps, gelu_mode, fgn_code, out_cl
        )
        ctx._use_l2 = use_l2
        ctx.save_for_backward(x, weight, bias, mean, rstd)
        ctx.num_groups = int(G)
        ctx.eps = float(eps)
        ctx.gelu_mode = int(gelu_mode)
        ctx.dx_channels_last = _is_strict_channels_last_4d(x)
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor | None):
        return _fgn_gn_gelu_zm_bwd(ctx, dy)


class _EagerFGNGNGeluZmFn:
    forward = staticmethod(_RawEagerFGNGNGeluZmFn.forward)
    backward = staticmethod(_RawEagerFGNGNGeluZmFn.backward)

    @staticmethod
    def apply(
        x: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        G: int,
        eps: float,
        gelu_mode: int,
        fgn_code: int,
        out_cl: bool,
    ) -> torch.Tensor:
        if _is_fake_or_compiling(x, weight, bias):
            return _fgn_gn_gelu_zm_fwd(x, weight, bias, int(G), float(eps), int(gelu_mode), int(fgn_code), bool(out_cl))[0]
        return _RawEagerFGNGNGeluZmFn.apply(x, weight, bias, G, eps, gelu_mode, fgn_code, out_cl)


def _fgn_gn_gelu_zm_autocast(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _fgn_gn_gelu_zm_fwd(*args)


def _fgn_gn_gelu_zm_autocast_cpu(*args: Any):
    with torch.amp.autocast("cpu", enabled=False):
        return _fgn_gn_gelu_zm_fwd(*args)


_GB300_5B_AUTOCAST_LIB.impl("fused_gn_gelu_fwd", _fgn_gn_gelu_zm_autocast, "AutocastCUDA")
_GB300_5B_AUTOCAST_LIB.impl("fused_gn_gelu_fwd", _fgn_gn_gelu_zm_autocast_cpu, "AutocastCPU")


@torch.library.custom_op("gb300_5b::fused_ps2_add_gn_gelu_fwd", mutates_args=())
def _fgn_ps2_add_gn_gelu_zm_fwd(
    up_ps: torch.Tensor,
    skip: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from second_opt.vos import fused_gn_gelu as fgn

    N, C, H4, W4, G, out_dt, fgn_code = _validate_fgn_ps2(
        up_ps, skip, weight, bias, num_groups, out_dtype_code
    )
    if N == 0 or H4 == 0 or W4 == 0:
        return (
            _alloc_4d_layout((N, C, H4 * 2, W4 * 2), device=up_ps.device, dtype=out_dt, channels_last=bool(out_channels_last)),
            torch.zeros((N, G), device=up_ps.device, dtype=torch.float32),
            torch.ones((N, G), device=up_ps.device, dtype=torch.float32),
        )
    up_r = _resolve_neg(up_ps)
    sk_r = _resolve_neg(skip) if skip is not None else None
    w_r = _resolve_neg(weight) if weight is not None else None
    b_r = _resolve_neg(bias) if bias is not None else None
    with torch.no_grad():
        if not up_r.is_cuda and not _is_fake_or_compiling(up_r, sk_r, w_r, b_r):
            h_f = up_r.float().reshape(N, 2, 2, C, H4, W4).permute(0, 3, 4, 1, 5, 2).reshape(N, C, H4 * 2, W4 * 2)
            if sk_r is not None:
                h_f = h_f + sk_r.float()
            return _fgn_cpu_gn_core_fwd(h_f, w_r, b_r, G, eps, gelu_mode, out_dt, out_channels_last)
        if _can_use_fast_eager(up_r, sk_r, w_r, b_r):
            raw_ps2 = getattr(fgn._fused_ps2_add_gn_gelu_fwd_op, "_init_fn", fgn._fused_ps2_add_gn_gelu_fwd_op)
            with torch.cuda.device(up_r.device):
                y, m, r = _call_without_autocast(
                    up_r.device.type, raw_ps2, up_r, sk_r, w_r, b_r, G, eps, gelu_mode, fgn_code, out_channels_last
                )
        elif up_r.is_cuda:
            with _cuda_device_guard(up_r.device, up_r, sk_r, w_r, b_r):
                y, m, r = fgn._fused_ps2_add_gn_gelu_fwd_op(
                    up_r, sk_r, w_r, b_r, G, eps, gelu_mode, fgn_code, out_channels_last
                )
        else:
            y, m, r = fgn._fused_ps2_add_gn_gelu_fwd_op(
                up_r, sk_r, w_r, b_r, G, eps, gelu_mode, fgn_code, out_channels_last
            )
        return (_enforce_exact_4d_layout(y, channels_last=bool(out_channels_last)), m, r)


@_fgn_ps2_add_gn_gelu_zm_fwd.register_fake
def _(up_ps, skip, weight, bias, num_groups, eps, gelu_mode, out_dtype_code, out_channels_last):
    N, C, H4, W4, G, out_dt, _fgn_code = _validate_fgn_ps2(
        up_ps, skip, weight, bias, num_groups, out_dtype_code
    )
    return (
        _alloc_4d_layout((N, C, H4 * 2, W4 * 2), device=up_ps.device, dtype=out_dt, channels_last=bool(out_channels_last)),
        torch.empty((N, G), device=up_ps.device, dtype=torch.float32),
        torch.empty((N, G), device=up_ps.device, dtype=torch.float32),
    )


def _fgn_ps2_zm_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    from second_opt.vos import fused_gn_gelu as fgn

    _y, mean, rstd = output
    ctx.mark_non_differentiable(mean, rstd)
    ctx.set_materialize_grads(False)
    fgn._fused_ps2_add_gn_gelu_setup_ctx(ctx, inputs, output)
    ctx.eps = float(inputs[5])


def _fgn_ps2_zm_bwd(ctx: Any, dy: torch.Tensor | None, _dm: Any = None, _dr: Any = None):
    if dy is None:
        return (None,) * 9
    from second_opt.vos import fused_gn_gelu as fgn

    up_ps, skip, weight, bias, mean, rstd = ctx.saved_tensors
    needs_dup = bool(ctx.needs_input_grad[0])
    needs_dskip = bool(ctx.needs_input_grad[1] and skip is not None)
    needs_dw = bool(ctx.needs_input_grad[2] and weight is not None)
    needs_db = bool(ctx.needs_input_grad[3] and bias is not None)
    N, C4, H4, W4 = up_ps.shape
    if N == 0 or H4 == 0 or W4 == 0:
        return (
            _alloc_4d_layout((N, C4, H4, W4), device=up_ps.device, dtype=up_ps.dtype, channels_last=bool(ctx.dup_cl)).zero_()
            if needs_dup
            else None,
            _alloc_4d_layout((N, C4 // 4, H4 * 2, W4 * 2), device=skip.device, dtype=skip.dtype, channels_last=bool(ctx.dskip_cl)).zero_()
            if (needs_dskip and skip is not None)
            else None,
            torch.zeros_like(weight) if needs_dw else None,
            torch.zeros_like(bias) if needs_db else None,
            None, None, None, None, None,
        )
    dy_r = _resolve_neg(dy)
    up_r = _resolve_neg(up_ps)
    sk_r = _resolve_neg(skip) if skip is not None else None
    w_r = _resolve_neg(weight) if weight is not None else None
    b_r = _resolve_neg(bias) if bias is not None else None
    mean_r = _resolve_neg(mean)
    rstd_r = _resolve_neg(rstd)
    if not dy_r.is_cuda or torch.is_grad_enabled():
        C = C4 // 4
        with torch.amp.autocast(device_type=dy_r.device.type, enabled=False):
            h_f = up_r.float().reshape(N, 2, 2, C, H4, W4).permute(0, 3, 4, 1, 5, 2).reshape(N, C, H4 * 2, W4 * 2)
            if sk_r is not None:
                h_f = h_f + sk_r.float()
            dh_f, dw_c, db_c = _fgn_cpu_gn_core_bwd(
                dy_r, h_f, w_r, b_r, mean_r, rstd_r, ctx.num_groups, ctx.gelu_mode,
                bool(needs_dup or needs_dskip), needs_dw, needs_db,
                eps=getattr(ctx, "eps", 1e-5),
            )
            dup_c = (
                _enforce_exact_4d_layout(
                    dh_f.reshape(N, C, H4, 2, W4, 2).permute(0, 3, 5, 1, 2, 4).reshape(N, C4, H4, W4).to(dtype=up_r.dtype),
                    channels_last=bool(ctx.dup_cl),
                )
                if (needs_dup and dh_f is not None)
                else None
            )
            dsk_c = (
                _enforce_exact_4d_layout(dh_f.to(dtype=sk_r.dtype), channels_last=bool(ctx.dskip_cl))
                if (needs_dskip and sk_r is not None and dh_f is not None)
                else None
            )
        return (dup_c, dsk_c, dw_c, db_c, None, None, None, None, None)

    bwd_op = fgn._fused_ps2_add_gn_gelu_bwd_op
    if _can_use_fast_eager(dy_r, up_r, sk_r, w_r, b_r, mean_r, rstd_r):
        raw_bwd = getattr(bwd_op, "_init_fn", bwd_op)
        with torch.cuda.device(dy_r.device):
            dup, dsk, dw, db = _call_without_autocast(
                dy_r.device.type,
                raw_bwd,
                dy_r, up_r, sk_r, w_r, b_r, mean_r, rstd_r,
                ctx.num_groups, ctx.gelu_mode,
                needs_dup, needs_dskip, needs_dw, needs_db,
                ctx.dup_cl, ctx.dskip_cl,
            )
    elif dy_r.is_cuda:
        with _cuda_device_guard(dy_r.device, dy_r, up_r, sk_r, w_r, b_r, mean_r, rstd_r):
            dup, dsk, dw, db = bwd_op(
                dy_r, up_r, sk_r, w_r, b_r, mean_r, rstd_r,
                ctx.num_groups, ctx.gelu_mode,
                needs_dup, needs_dskip, needs_dw, needs_db,
                ctx.dup_cl, ctx.dskip_cl,
            )
    else:
        dup, dsk, dw, db = bwd_op(
            dy_r, up_r, sk_r, w_r, b_r, mean_r, rstd_r,
            ctx.num_groups, ctx.gelu_mode,
            needs_dup, needs_dskip, needs_dw, needs_db,
            ctx.dup_cl, ctx.dskip_cl,
        )
    return (
        _enforce_exact_4d_layout(dup, channels_last=bool(ctx.dup_cl)) if needs_dup else None,
        _enforce_exact_4d_layout(dsk, channels_last=bool(ctx.dskip_cl)) if needs_dskip else None,
        dw if needs_dw else None,
        db if needs_db else None,
        None, None, None, None, None,
    )


_fgn_ps2_add_gn_gelu_zm_fwd.register_autograd(_fgn_ps2_zm_bwd, setup_context=_fgn_ps2_zm_setup)


@_rebind_autograd_fn_name("_EagerFGNPS2ZmFn")
class _RawEagerFGNPS2ZmFn:
    @staticmethod
    def forward(
        ctx: Any,
        up_ps: torch.Tensor,
        skip: torch.Tensor | None,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        G: int,
        eps: float,
        gelu_mode: int,
        fgn_code: int,
        out_cl: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        y, mean, rstd = _call_without_autocast(
            up_ps.device.type,
            _fgn_ps2_add_gn_gelu_zm_fwd._init_fn,
            up_ps, skip, weight, bias, G, eps, gelu_mode, fgn_code, out_cl,
        )
        ctx.save_for_backward(up_ps, skip, weight, bias, mean, rstd)
        ctx.num_groups = int(G)
        ctx.eps = float(eps)
        ctx.gelu_mode = int(gelu_mode)
        ctx.dup_cl = _is_strict_channels_last_4d(up_ps)
        ctx.dskip_cl = _is_strict_channels_last_4d(skip) if skip is not None else False
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor | None):
        return _fgn_ps2_zm_bwd(ctx, dy)


class _EagerFGNPS2ZmFn:
    forward = staticmethod(_RawEagerFGNPS2ZmFn.forward)
    backward = staticmethod(_RawEagerFGNPS2ZmFn.backward)

    @staticmethod
    def apply(
        up_ps: torch.Tensor,
        skip: torch.Tensor | None,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        G: int,
        eps: float,
        gelu_mode: int,
        fgn_code: int,
        out_cl: bool,
    ) -> torch.Tensor:
        if _is_fake_or_compiling(up_ps, skip, weight, bias):
            return _fgn_ps2_add_gn_gelu_zm_fwd(
                up_ps, skip, weight, bias, int(G), float(eps), int(gelu_mode), int(fgn_code), bool(out_cl)
            )[0]
        return _RawEagerFGNPS2ZmFn.apply(up_ps, skip, weight, bias, G, eps, gelu_mode, fgn_code, out_cl)


def _fgn_ps2_zm_autocast(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _fgn_ps2_add_gn_gelu_zm_fwd(*args)


def _fgn_ps2_zm_autocast_cpu(*args: Any):
    with torch.amp.autocast("cpu", enabled=False):
        return _fgn_ps2_add_gn_gelu_zm_fwd(*args)


_GB300_5B_AUTOCAST_LIB.impl("fused_ps2_add_gn_gelu_fwd", _fgn_ps2_zm_autocast, "AutocastCUDA")
_GB300_5B_AUTOCAST_LIB.impl("fused_ps2_add_gn_gelu_fwd", _fgn_ps2_zm_autocast_cpu, "AutocastCPU")


@torch.library.custom_op("gb300_5b::fused_add_gn_gelu_fwd", mutates_args=())
def _fgn_add_gn_gelu_zm_fwd(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from second_opt.vos import fused_gn_gelu as fgn

    N, C, H, W, G, out_dt, fgn_code = _validate_fgn_common_4d(a, weight, bias, num_groups, out_dtype_code)
    if b.ndim != 4 or b.device != a.device or b.shape != (N, C, H, W) or b.dtype not in fgn._DTYPE_TO_CODE:
        raise ValueError(f"Invalid GroupNorm addend b: {tuple(b.shape)} {b.dtype} on {b.device}")
    if N == 0 or H == 0 or W == 0:
        return (
            _alloc_4d_layout((N, C, H, W), device=a.device, dtype=out_dt, channels_last=bool(out_channels_last)),
            torch.zeros((N, G), device=a.device, dtype=torch.float32),
            torch.ones((N, G), device=a.device, dtype=torch.float32),
        )
    a_r = _resolve_neg(a)
    b_r = _resolve_neg(b)
    w_r = _resolve_neg(weight) if weight is not None else None
    bi_r = _resolve_neg(bias) if bias is not None else None
    with torch.no_grad():
        if not a_r.is_cuda and not _is_fake_or_compiling(a_r, b_r, w_r, bi_r):
            return _fgn_cpu_gn_core_fwd(a_r.float() + b_r.float(), w_r, bi_r, G, eps, gelu_mode, out_dt, out_channels_last)
        if _can_use_fast_eager(a_r, b_r, w_r, bi_r):
            raw_add = getattr(fgn._fused_add_gn_gelu_fwd_op, "_init_fn", fgn._fused_add_gn_gelu_fwd_op)
            with torch.cuda.device(a_r.device):
                y, m, r = _call_without_autocast(
                    a_r.device.type, raw_add, a_r, b_r, w_r, bi_r, G, eps, gelu_mode, fgn_code, out_channels_last
                )
        elif a_r.is_cuda:
            with _cuda_device_guard(a_r.device, a_r, b_r, w_r, bi_r):
                y, m, r = fgn._fused_add_gn_gelu_fwd_op(
                    a_r, b_r, w_r, bi_r, G, eps, gelu_mode, fgn_code, out_channels_last
                )
        else:
            y, m, r = fgn._fused_add_gn_gelu_fwd_op(
                a_r, b_r, w_r, bi_r, G, eps, gelu_mode, fgn_code, out_channels_last
            )
        return (_enforce_exact_4d_layout(y, channels_last=bool(out_channels_last)), m, r)


@_fgn_add_gn_gelu_zm_fwd.register_fake
def _(a, b, weight, bias, num_groups, eps, gelu_mode, out_dtype_code, out_channels_last):
    from second_opt.vos import fused_gn_gelu as fgn

    N, C, H, W, G, out_dt, _fgn_code = _validate_fgn_common_4d(a, weight, bias, num_groups, out_dtype_code)
    if b.ndim != 4 or b.device != a.device or b.shape != (N, C, H, W) or b.dtype not in fgn._DTYPE_TO_CODE:
        raise ValueError(f"Invalid GroupNorm addend b: {tuple(b.shape)} {b.dtype} on {b.device}")
    return (
        _alloc_4d_layout((N, C, H, W), device=a.device, dtype=out_dt, channels_last=bool(out_channels_last)),
        torch.empty((N, G), device=a.device, dtype=torch.float32),
        torch.empty((N, G), device=a.device, dtype=torch.float32),
    )


def _fgn_add_zm_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    from second_opt.vos import fused_gn_gelu as fgn

    _y, mean, rstd = output
    ctx.mark_non_differentiable(mean, rstd)
    ctx.set_materialize_grads(False)
    fgn._fused_add_gn_gelu_setup_ctx(ctx, inputs, output)
    ctx.eps = float(inputs[5])


def _fgn_add_zm_bwd(ctx: Any, dy: torch.Tensor | None, _dm: Any = None, _dr: Any = None):
    if dy is None:
        return (None,) * 9
    from second_opt.vos import fused_gn_gelu as fgn

    a, b, weight, bias, mean, rstd = ctx.saved_tensors
    needs_da = bool(ctx.needs_input_grad[0])
    needs_db_in = bool(ctx.needs_input_grad[1])
    needs_dh = bool(needs_da or needs_db_in)
    needs_dw = bool(ctx.needs_input_grad[2] and weight is not None)
    needs_db_p = bool(ctx.needs_input_grad[3] and bias is not None)
    N, C, H, W = a.shape
    if N == 0 or H == 0 or W == 0:
        return (
            _alloc_4d_layout((N, C, H, W), device=a.device, dtype=a.dtype, channels_last=bool(ctx.da_cl)).zero_()
            if needs_da
            else None,
            _alloc_4d_layout((N, C, H, W), device=b.device, dtype=ctx.b_dtype, channels_last=bool(ctx.db_cl)).zero_()
            if needs_db_in
            else None,
            torch.zeros_like(weight) if needs_dw else None,
            torch.zeros_like(bias) if needs_db_p else None,
            None, None, None, None, None,
        )
    dy_r = _resolve_neg(dy)
    a_r = _resolve_neg(a)
    b_r = _resolve_neg(b)
    w_r = _resolve_neg(weight) if weight is not None else None
    bi_r = _resolve_neg(bias) if bias is not None else None
    mean_r = _resolve_neg(mean)
    rstd_r = _resolve_neg(rstd)
    if not dy_r.is_cuda or torch.is_grad_enabled():
        with torch.amp.autocast(device_type=dy_r.device.type, enabled=False):
            dh_f, dw_c, db_p_c = _fgn_cpu_gn_core_bwd(
                dy_r, a_r.float() + b_r.float(), w_r, bi_r, mean_r, rstd_r,
                ctx.num_groups, ctx.gelu_mode, needs_dh, needs_dw, needs_db_p,
                eps=getattr(ctx, "eps", 1e-5),
            )
            da_c = (
                _enforce_exact_4d_layout(dh_f.to(dtype=a_r.dtype), channels_last=bool(ctx.da_cl))
                if (needs_da and dh_f is not None)
                else None
            )
            db_in_c = (
                _enforce_exact_4d_layout(dh_f.to(dtype=ctx.b_dtype), channels_last=bool(ctx.db_cl))
                if (needs_db_in and dh_f is not None)
                else None
            )
        return (da_c, db_in_c, dw_c, db_p_c, None, None, None, None, None)

    bwd_op = fgn._fused_add_gn_gelu_bwd_op
    if _can_use_fast_eager(dy_r, a_r, b_r, w_r, bi_r, mean_r, rstd_r):
        raw_bwd = getattr(bwd_op, "_init_fn", bwd_op)
        with torch.cuda.device(dy_r.device):
            dh, dw, db_p = _call_without_autocast(
                dy_r.device.type,
                raw_bwd,
                dy_r, a_r, b_r, w_r, bi_r, mean_r, rstd_r,
                ctx.num_groups, ctx.gelu_mode,
                needs_dh, needs_dw, needs_db_p, ctx.da_cl,
            )
    elif dy_r.is_cuda:
        with _cuda_device_guard(dy_r.device, dy_r, a_r, b_r, w_r, bi_r, mean_r, rstd_r):
            dh, dw, db_p = bwd_op(
                dy_r, a_r, b_r, w_r, bi_r, mean_r, rstd_r,
                ctx.num_groups, ctx.gelu_mode,
                needs_dh, needs_dw, needs_db_p, ctx.da_cl,
            )
    else:
        dh, dw, db_p = bwd_op(
            dy_r, a_r, b_r, w_r, bi_r, mean_r, rstd_r,
            ctx.num_groups, ctx.gelu_mode,
            needs_dh, needs_dw, needs_db_p, ctx.da_cl,
        )
    da = _enforce_exact_4d_layout(dh, channels_last=bool(ctx.da_cl)) if needs_da else None
    if needs_db_in:
        dh_b = dh.to(dtype=ctx.b_dtype) if dh.dtype != ctx.b_dtype else dh
        db_in = _enforce_exact_4d_layout(dh_b, channels_last=bool(ctx.db_cl))
    else:
        db_in = None
    return (
        da,
        db_in,
        dw if needs_dw else None,
        db_p if needs_db_p else None,
        None, None, None, None, None,
    )


_fgn_add_gn_gelu_zm_fwd.register_autograd(_fgn_add_zm_bwd, setup_context=_fgn_add_zm_setup)


@_rebind_autograd_fn_name("_EagerFGNAddZmFn")
class _RawEagerFGNAddZmFn:
    @staticmethod
    def forward(
        ctx: Any,
        a: torch.Tensor,
        b: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        G: int,
        eps: float,
        gelu_mode: int,
        fgn_code: int,
        out_cl: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        y, mean, rstd = _call_without_autocast(
            a.device.type,
            _fgn_add_gn_gelu_zm_fwd._init_fn,
            a, b, weight, bias, G, eps, gelu_mode, fgn_code, out_cl,
        )
        ctx.save_for_backward(a, b, weight, bias, mean, rstd)
        ctx.num_groups = int(G)
        ctx.eps = float(eps)
        ctx.gelu_mode = int(gelu_mode)
        ctx.da_cl = _is_strict_channels_last_4d(a)
        ctx.db_cl = _is_strict_channels_last_4d(b)
        ctx.b_dtype = b.dtype
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor | None):
        return _fgn_add_zm_bwd(ctx, dy)


class _EagerFGNAddZmFn:
    forward = staticmethod(_RawEagerFGNAddZmFn.forward)
    backward = staticmethod(_RawEagerFGNAddZmFn.backward)

    @staticmethod
    def apply(
        a: torch.Tensor,
        b: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        G: int,
        eps: float,
        gelu_mode: int,
        fgn_code: int,
        out_cl: bool,
    ) -> torch.Tensor:
        if _is_fake_or_compiling(a, b, weight, bias):
            return _fgn_add_gn_gelu_zm_fwd(
                a, b, weight, bias, int(G), float(eps), int(gelu_mode), int(fgn_code), bool(out_cl)
            )[0]
        return _RawEagerFGNAddZmFn.apply(a, b, weight, bias, G, eps, gelu_mode, fgn_code, out_cl)


def _fgn_add_zm_autocast(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _fgn_add_gn_gelu_zm_fwd(*args)


def _fgn_add_zm_autocast_cpu(*args: Any):
    with torch.amp.autocast("cpu", enabled=False):
        return _fgn_add_gn_gelu_zm_fwd(*args)


_GB300_5B_AUTOCAST_LIB.impl("fused_add_gn_gelu_fwd", _fgn_add_zm_autocast, "AutocastCUDA")
_GB300_5B_AUTOCAST_LIB.impl("fused_add_gn_gelu_fwd", _fgn_add_zm_autocast_cpu, "AutocastCPU")


@torch.library.custom_op("gb300_5b::fused_dw3x3_gn_fwd", mutates_args=())
def _fgn_dw3x3_gn_zm_fwd(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    num_groups: int,
    eps: float,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from second_opt.vos import fused_gn_gelu as fgn

    N, C, H, W, G, out_dt, fgn_code = _validate_fgn_common_4d(x, gn_w, gn_b, num_groups, out_dtype_code)
    if dw_w.ndim != 4 or dw_w.device != x.device or dw_w.shape != (C, 1, 3, 3) or dw_w.dtype not in fgn._DTYPE_TO_CODE:
        raise ValueError(f"Invalid dw_w {tuple(dw_w.shape)} {dw_w.dtype} on {dw_w.device}")
    if N == 0 or H == 0 or W == 0:
        return (
            _alloc_4d_layout((N, C, H, W), device=x.device, dtype=out_dt, channels_last=bool(out_channels_last)),
            torch.zeros((N, G), device=x.device, dtype=torch.float32),
            torch.ones((N, G), device=x.device, dtype=torch.float32),
        )
    x_r = _resolve_neg(x)
    dw_r = _resolve_neg(dw_w)
    gw_r = _resolve_neg(gn_w) if gn_w is not None else None
    gb_r = _resolve_neg(gn_b) if gn_b is not None else None
    with torch.no_grad():
        if not x_r.is_cuda and not _is_fake_or_compiling(x_r, dw_r, gw_r, gb_r):
            h_dw_f = F.conv2d(x_r.float(), dw_r.float(), None, stride=1, padding=1, groups=int(C))
            return _fgn_cpu_gn_core_fwd(h_dw_f, gw_r, gb_r, G, eps, _GELU_NONE, out_dt, out_channels_last)
        if _can_use_fast_eager(x_r, dw_r, gw_r, gb_r):
            raw_dw = getattr(fgn._fused_dw3x3_gn_fwd_op, "_init_fn", fgn._fused_dw3x3_gn_fwd_op)
            with torch.cuda.device(x_r.device):
                y, m, r = _call_without_autocast(
                    x_r.device.type, raw_dw, x_r, dw_r, gw_r, gb_r, G, eps, fgn_code, out_channels_last
                )
        elif x_r.is_cuda:
            with _cuda_device_guard(x_r.device, x_r, dw_r, gw_r, gb_r):
                y, m, r = fgn._fused_dw3x3_gn_fwd_op(
                    x_r, dw_r, gw_r, gb_r, G, eps, fgn_code, out_channels_last
                )
        else:
            y, m, r = fgn._fused_dw3x3_gn_fwd_op(
                x_r, dw_r, gw_r, gb_r, G, eps, fgn_code, out_channels_last
            )
        return (_enforce_exact_4d_layout(y, channels_last=bool(out_channels_last)), m, r)


@_fgn_dw3x3_gn_zm_fwd.register_fake
def _(x, dw_w, gn_w, gn_b, num_groups, eps, out_dtype_code, out_channels_last):
    from second_opt.vos import fused_gn_gelu as fgn

    N, C, H, W, G, out_dt, _fgn_code = _validate_fgn_common_4d(x, gn_w, gn_b, num_groups, out_dtype_code)
    if dw_w.ndim != 4 or dw_w.device != x.device or dw_w.shape != (C, 1, 3, 3) or dw_w.dtype not in fgn._DTYPE_TO_CODE:
        raise ValueError(f"Invalid dw_w {tuple(dw_w.shape)} {dw_w.dtype} on {dw_w.device}")
    return (
        _alloc_4d_layout((N, C, H, W), device=x.device, dtype=out_dt, channels_last=bool(out_channels_last)),
        torch.empty((N, G), device=x.device, dtype=torch.float32),
        torch.empty((N, G), device=x.device, dtype=torch.float32),
    )


def _fgn_dw3x3_zm_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    from second_opt.vos import fused_gn_gelu as fgn

    _y, mean, rstd = output
    ctx.mark_non_differentiable(mean, rstd)
    ctx.set_materialize_grads(False)
    fgn._fused_dw3x3_gn_setup_ctx(ctx, inputs, output)
    ctx.eps = float(inputs[5])


def _fgn_dw3x3_zm_bwd(ctx: Any, dy: torch.Tensor | None, _dm: Any = None, _dr: Any = None):
    if dy is None:
        return (None,) * 8
    from second_opt.vos import fused_gn_gelu as fgn

    x, dw_w, gn_w, gn_b, mean, rstd = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_ddw = bool(ctx.needs_input_grad[1])
    needs_dgnw = bool(ctx.needs_input_grad[2] and gn_w is not None)
    needs_dgnb = bool(ctx.needs_input_grad[3] and gn_b is not None)
    N, C, H, W = x.shape
    if N == 0 or H == 0 or W == 0:
        return (
            _alloc_4d_layout((N, C, H, W), device=x.device, dtype=x.dtype, channels_last=bool(ctx.dx_cl)).zero_()
            if needs_dx
            else None,
            _alloc_4d_layout(
                (int(dw_w.shape[0]), int(dw_w.shape[1]), int(dw_w.shape[2]), int(dw_w.shape[3])),
                device=dw_w.device,
                dtype=dw_w.dtype,
                channels_last=bool(ctx.dw_w_cl),
            ).zero_()
            if needs_ddw
            else None,
            torch.zeros_like(gn_w) if needs_dgnw else None,
            torch.zeros_like(gn_b) if needs_dgnb else None,
            None, None, None, None,
        )
    dy_r = _resolve_neg(dy)
    x_r = _resolve_neg(x)
    dw_r = _resolve_neg(dw_w)
    gw_r = _resolve_neg(gn_w) if gn_w is not None else None
    gb_r = _resolve_neg(gn_b) if gn_b is not None else None
    mean_r = _resolve_neg(mean)
    rstd_r = _resolve_neg(rstd)
    if not dy_r.is_cuda or torch.is_grad_enabled():
        with torch.amp.autocast(device_type=dy_r.device.type, enabled=False):
            x_f = x_r.float()
            dw_f = dw_r.float()
            h_dw_f = F.conv2d(x_f, dw_f, None, stride=1, padding=1, groups=int(C))
            dh_f, dgnw_c, dgnb_c = _fgn_cpu_gn_core_bwd(
                dy_r, h_dw_f, gw_r, gb_r, mean_r, rstd_r,
                ctx.num_groups, _GELU_NONE, bool(needs_dx or needs_ddw), needs_dgnw, needs_dgnb,
                eps=getattr(ctx, "eps", 1e-5),
            )
            dx_c = None
            ddw_c = None
            if (needs_dx or needs_ddw) and dh_f is not None:
                dx_f, ddw_f, _ = torch.ops.aten.convolution_backward(
                    dh_f, x_f, dw_f, None, [1, 1], [1, 1], [1, 1], False, [0, 0], int(C),
                    [needs_dx, needs_ddw, False],
                )
                if needs_dx and dx_f is not None:
                    dx_c = _enforce_exact_4d_layout(dx_f.to(dtype=x_r.dtype), channels_last=bool(ctx.dx_cl))
                if needs_ddw and ddw_f is not None:
                    ddw_c = _enforce_exact_4d_layout(ddw_f.to(dtype=dw_r.dtype), channels_last=bool(ctx.dw_w_cl))
        return (dx_c, ddw_c, dgnw_c, dgnb_c, None, None, None, None)

    bwd_op = fgn._fused_dw3x3_gn_bwd_op
    if _can_use_fast_eager(dy_r, x_r, dw_r, gw_r, gb_r, mean_r, rstd_r):
        raw_bwd = getattr(bwd_op, "_init_fn", bwd_op)
        with torch.cuda.device(dy_r.device):
            dx, ddw, dgnw, dgnb = _call_without_autocast(
                dy_r.device.type,
                raw_bwd,
                dy_r, x_r, dw_r, gw_r, gb_r, mean_r, rstd_r, ctx.num_groups,
                needs_dx, needs_ddw, needs_dgnw, needs_dgnb,
                ctx.dx_cl, ctx.dw_w_cl,
            )
    elif dy_r.is_cuda:
        with _cuda_device_guard(dy_r.device, dy_r, x_r, dw_r, gw_r, gb_r, mean_r, rstd_r):
            dx, ddw, dgnw, dgnb = bwd_op(
                dy_r, x_r, dw_r, gw_r, gb_r, mean_r, rstd_r, ctx.num_groups,
                needs_dx, needs_ddw, needs_dgnw, needs_dgnb,
                ctx.dx_cl, ctx.dw_w_cl,
            )
    else:
        dx, ddw, dgnw, dgnb = bwd_op(
            dy_r, x_r, dw_r, gw_r, gb_r, mean_r, rstd_r, ctx.num_groups,
            needs_dx, needs_ddw, needs_dgnw, needs_dgnb,
            ctx.dx_cl, ctx.dw_w_cl,
        )
    return (
        _enforce_exact_4d_layout(dx, channels_last=bool(ctx.dx_cl)) if needs_dx else None,
        _enforce_exact_4d_layout(ddw, channels_last=bool(ctx.dw_w_cl)) if needs_ddw else None,
        dgnw if needs_dgnw else None,
        dgnb if needs_dgnb else None,
        None, None, None, None,
    )


_fgn_dw3x3_gn_zm_fwd.register_autograd(_fgn_dw3x3_zm_bwd, setup_context=_fgn_dw3x3_zm_setup)


@_rebind_autograd_fn_name("_EagerFGNDW3x3ZmFn")
class _RawEagerFGNDW3x3ZmFn:
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        dw_w: torch.Tensor,
        gn_w: torch.Tensor | None,
        gn_b: torch.Tensor | None,
        G: int,
        eps: float,
        fgn_code: int,
        out_cl: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        y, mean, rstd = _call_without_autocast(
            x.device.type,
            _fgn_dw3x3_gn_zm_fwd._init_fn,
            x, dw_w, gn_w, gn_b, G, eps, fgn_code, out_cl,
        )
        ctx.save_for_backward(x, dw_w, gn_w, gn_b, mean, rstd)
        ctx.num_groups = int(G)
        ctx.eps = float(eps)
        ctx.dx_cl = _is_strict_channels_last_4d(x)
        ctx.dw_w_cl = _is_strict_channels_last_4d(dw_w)
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor | None):
        return _fgn_dw3x3_zm_bwd(ctx, dy)


class _EagerFGNDW3x3ZmFn:
    forward = staticmethod(_RawEagerFGNDW3x3ZmFn.forward)
    backward = staticmethod(_RawEagerFGNDW3x3ZmFn.backward)

    @staticmethod
    def apply(
        x: torch.Tensor,
        dw_w: torch.Tensor,
        gn_w: torch.Tensor | None,
        gn_b: torch.Tensor | None,
        G: int,
        eps: float,
        fgn_code: int,
        out_cl: bool,
    ) -> torch.Tensor:
        if _is_fake_or_compiling(x, dw_w, gn_w, gn_b):
            return _fgn_dw3x3_gn_zm_fwd(
                x, dw_w, gn_w, gn_b, int(G), float(eps), int(fgn_code), bool(out_cl)
            )[0]
        return _RawEagerFGNDW3x3ZmFn.apply(x, dw_w, gn_w, gn_b, G, eps, fgn_code, out_cl)


def _fgn_dw3x3_zm_autocast(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _fgn_dw3x3_gn_zm_fwd(*args)


def _fgn_dw3x3_zm_autocast_cpu(*args: Any):
    with torch.amp.autocast("cpu", enabled=False):
        return _fgn_dw3x3_gn_zm_fwd(*args)


_GB300_5B_AUTOCAST_LIB.impl("fused_dw3x3_gn_fwd", _fgn_dw3x3_zm_autocast, "AutocastCUDA")
_GB300_5B_AUTOCAST_LIB.impl("fused_dw3x3_gn_fwd", _fgn_dw3x3_zm_autocast_cpu, "AutocastCPU")


# =============================================================================
# Picklable Bound-Method Descriptor, Scope Registry, & Stateless Module Shims
# =============================================================================

_PATCHED_PARAM_OWNERS: dict[int, set[int]] = {}
_ROOT_CONFIGS: dict[int, Any] = {}
_ORIG_FGN_CONVNEXT_PW_BY_MOD: dict[int, Any] = {}
_ORIG_HYENA_V1_BY_MOD: dict[int, Any] = {}
_DEAD_ROOT_QUEUE: deque[tuple[int, list[weakref.ref[nn.Module]]]] = deque()


def _try_drain_dead_roots() -> None:
    if not _DEAD_ROOT_QUEUE:
        return
    if _GLOBAL_LOCK.acquire(blocking=False):
        try:
            _drain_dead_roots_locked()
        finally:
            _GLOBAL_LOCK.release()


def _is_patched_call(*tensors: Any) -> bool:
    if _DEAD_ROOT_QUEUE:
        _try_drain_dead_roots()
    if _in_patched_scope():
        return True
    if not _PATCHED_PARAM_OWNERS:
        return False
    for t in tensors:
        if t is not None and id(t) in _PATCHED_PARAM_OWNERS:
            return True
    return False


def _is_feature_enabled_for_call(feat_attr: str, *tensors: Any) -> bool:
    if _DEAD_ROOT_QUEUE:
        _try_drain_dead_roots()
    cfg_stack = getattr(_PATCHED_SCOPE, "cfg_stack", None)

    param_tensors = [t for t in tensors if isinstance(t, nn.Parameter)]
    if param_tensors:
        param_owners: set[int] = set()
        if _PATCHED_PARAM_OWNERS:
            for p in param_tensors:
                owners = _PATCHED_PARAM_OWNERS.get(id(p))
                if owners:
                    param_owners.update(owners)
        if not param_owners:
            if cfg_stack:
                top_ent = cfg_stack[-1]
                active_rid, active_cfg = top_ent[0], top_ent[1]
                active_root_ref = top_ent[2] if len(top_ent) > 2 else None
                if active_rid == 0:
                    return True
                if active_cfg is not None and active_root_ref is not None:
                    active_root = active_root_ref()
                    if active_root is not None and any(
                        any(p is rp for p in param_tensors) for rp in _iter_parameters_by_id(active_root)
                    ):
                        return bool(getattr(active_cfg, feat_attr, False))
            # Unpatched foreign module's `nn.Parameter` called inside an active patched root must NOT bleed!
            return bool(_in_patched_scope())
        if cfg_stack:
            top_ent = cfg_stack[-1]
            active_rid, active_cfg = top_ent[0], top_ent[1]
            active_root_ref = top_ent[2] if len(top_ent) > 2 else None
            if active_rid == 0:
                return True
            if active_cfg is not None:
                if active_rid > 0 and active_rid in param_owners:
                    return bool(getattr(active_cfg, feat_attr, False))
                # `#1894-2` & `#1921-1`: Direct call on shallow copy / DP replica / multi-owner submodule (`active_rid == -1`)
                # or surviving DP replica after original root GC (`active_rid not in _ROOT_CONFIGS`)!
                if (active_rid == -1 or active_rid not in _ROOT_CONFIGS) and active_root_ref is not None:
                    active_root = active_root_ref()
                    if active_root is not None and any(
                        any(p is rp for p in param_tensors) for rp in _iter_parameters_by_id(active_root)
                    ):
                        return bool(getattr(active_cfg, feat_attr, False))
        for rid in param_owners:
            rcfg = _ROOT_CONFIGS.get(rid)
            if rcfg is not None and bool(getattr(rcfg, feat_attr, False)):
                return True
        return False

    if cfg_stack:
        top_ent = cfg_stack[-1]
        active_rid, active_cfg = top_ent[0], top_ent[1]
        if active_rid == 0:
            return True
        if active_cfg is not None:
            return bool(getattr(active_cfg, feat_attr, False))
    if _in_patched_scope():
        return True
    if not _PATCHED_PARAM_OWNERS:
        return False
    for t in tensors:
        if t is not None:
            owners = _PATCHED_PARAM_OWNERS.get(id(t))
            if owners:
                for rid in owners:
                    rcfg = _ROOT_CONFIGS.get(rid)
                    if rcfg is not None and bool(getattr(rcfg, feat_attr, False)):
                        return True
    return False


def _is_our_installed_bound_method(mod: nn.Module, method_name: str, cand: Any) -> bool:
    installed = mod.__dict__.get("_gb300_5b_installed_methods", None)
    if isinstance(installed, dict) and method_name in installed:
        exp_m = installed[method_name]
        if cand is exp_m:
            return True
        if (
            isinstance(cand, _BoundPatchedMethod)
            and isinstance(exp_m, _BoundPatchedMethod)
            and cand._token == exp_m._token
            and cand._fn is exp_m._fn
            and cand.__self__ is mod
        ):
            return True
        return False
    return False


def _mod_has_saved_or_class_foreign(
    mod: nn.Module,
    method_name: str,
    expected_cls: type[nn.Module] | None = None,
) -> bool:
    if expected_cls is not None and getattr(type(mod), method_name, None) is not getattr(expected_cls, method_name, None):
        return True
    if method_name in mod.__dict__:
        cur_m = mod.__dict__[method_name]
        if not _is_our_installed_bound_method(mod, method_name, cur_m):
            return True
    saved = mod.__dict__.get("_gb300_5b_orig_methods", None)
    if isinstance(saved, dict) and method_name in saved:
        return saved[method_name] is not None
    return False


def _should_run_patched_module(
    mod: nn.Module,
    feat_attr: str,
    method_name: str = "forward",
    expected_cls: type[nn.Module] | None = None,
) -> bool:
    if _DEAD_ROOT_QUEUE:
        _try_drain_dead_roots()
    cfg_stack = getattr(_PATCHED_SCOPE, "cfg_stack", None)
    enabled: bool | None = None
    allow_foreign: bool | None = None
    if cfg_stack:
        top_ent = cfg_stack[-1]
        active_rid, active_cfg = top_ent[0], top_ent[1]
        active_root_ref = top_ent[2] if len(top_ent) > 2 else None
        if active_rid == 0:
            # Ambient `patched_execution_scope()` (`active_rid == 0`) must NEVER override an explicit root/owner policy (`#1919-6b`)!
            if (
                not mod.__dict__.get("_gb300_5b_is_root", False)
                and _resolve_direct_submodule_entry(mod) is None
                and mod.__dict__.get("_gb300_5b_replica_cfg", None) is None
            ):
                enabled = True
                allow_foreign = False
        elif active_cfg is not None:
            desc = _ROOT_DESCENDANT_MODS.get(active_rid)
            orig_mid = int(mod.__dict__.get("_gb300_5b_replica_origin_id", id(mod)))
            if desc is not None:
                in_desc = (
                    ((r_m := desc.get(id(mod))) is not None and r_m() is mod)
                    or (orig_mid != id(mod) and (r_o := desc.get(orig_mid)) is not None and r_o() is not None)
                )
                if not in_desc and active_root_ref is not None and (active_root := active_root_ref()) is not None:
                    # Lazy discovery for children appended after `BUILD` (e.g. `ListItemsSeq` `#1919-4b`)!
                    if any(dm is mod or _unwrap_compiled_mod(dm) is mod for dm in _iter_modules_by_id(active_root)):
                        desc[id(mod)] = weakref.ref(mod)
                        in_desc = True
            elif active_root_ref is not None and (active_root := active_root_ref()) is not None:
                # `#1894-2`: Original root `r_off` GC'd while live DP replica `active_root` executes
                in_desc = any(dm is mod or _unwrap_compiled_mod(dm) is mod for dm in _iter_modules_by_id(active_root))
            else:
                in_desc = False
            smap = _SUBMODULE_OWNERS.get(id(mod))
            smap_orig = _SUBMODULE_OWNERS.get(orig_mid) if orig_mid != id(mod) else smap
            in_smap = (smap is not None and active_rid in smap) or (
                smap_orig is not None and active_rid in smap_orig
            )
            if active_rid == -1 or in_desc or (not smap and not smap_orig and desc is None) or in_smap:
                enabled = bool(getattr(active_cfg, feat_attr, False))
                allow_foreign = bool(getattr(active_cfg, "override_foreign_forwards", False))
    if enabled is None:
        if mod.__dict__.get("_gb300_5b_is_root", False):
            rcfg = mod.__dict__.get("_gb300_5b_root_cfg", None)
            enabled = True if rcfg is None else bool(getattr(rcfg, feat_attr, True))
            allow_foreign = False if rcfg is None else bool(getattr(rcfg, "override_foreign_forwards", False))
        else:
            sub_entry = _resolve_direct_submodule_entry(mod)
            if sub_entry is not None:
                enabled = bool(getattr(sub_entry[1], feat_attr, False))
                allow_foreign = bool(getattr(sub_entry[1], "override_foreign_forwards", False))
            else:
                rcfg = mod.__dict__.get("_gb300_5b_replica_cfg", None)
                enabled = True if rcfg is None else bool(getattr(rcfg, feat_attr, True))
                allow_foreign = False if rcfg is None else bool(getattr(rcfg, "override_foreign_forwards", False))
    if not enabled:
        return False
    if not allow_foreign and _mod_has_saved_or_class_foreign(mod, method_name, expected_cls):
        return False
    return True


def _call_unpatched_method(mod: nn.Module, method_name: str, *args: Any, **kwargs: Any) -> Any:
    saved = mod.__dict__.get("_gb300_5b_orig_methods", None)
    if isinstance(saved, dict):
        prev = saved.get(method_name, None)
        if callable(prev):
            return prev(*args, **kwargs)
    return getattr(type(mod), method_name)(mod, *args, **kwargs)


def _is_genuine_fn(fn: Any, expected_name: str, expected_path_suffix: str) -> bool:
    code = getattr(fn, "__code__", None)
    return (
        isinstance(fn, types.FunctionType)
        and not hasattr(fn, "__wrapped__")
        and code is not None
        and getattr(code, "co_name", "") == expected_name
        and os.path.normpath(getattr(code, "co_filename", "")).endswith(expected_path_suffix)
    )


def _is_stock_custom_op_backend(fn: Any, init_fn: Any) -> bool:
    """Detect stock `CustomOpDef.register_kernel` dispatch wrappers around `init_fn` (`#1868-1`)."""
    if init_fn is None or fn is None:
        return False
    if fn is init_fn:
        return True
    seen: set[int] = set()
    stack: list[Any] = [fn]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen:
            continue
        seen.add(cid)
        if cur is init_fn:
            return True
        mod_name = getattr(cur, "__module__", "") or ""
        code = getattr(cur, "__code__", None)
        fn_file = os.path.normpath(getattr(code, "co_filename", "")) if code is not None else ""
        is_pt_dispatch_wrapper = (
            mod_name.startswith("torch._library")
            or mod_name.startswith("torch._dynamo")
            or mod_name == "torch._compile"
            or fn_file.endswith("torch/_compile.py")
            or fn_file.endswith("torch/_library/custom_ops.py")
        )
        if not is_pt_dispatch_wrapper:
            continue
        w = getattr(cur, "__wrapped__", None)
        if w is not None:
            stack.append(w)
        closure = getattr(cur, "__closure__", None)
        if closure:
            for cell in closure:
                try:
                    val = cell.cell_contents
                except ValueError:
                    continue
                if callable(val):
                    stack.append(val)
    return False


def _is_genuine_fgn_convnext_pw(fn: Any) -> bool:
    return _is_genuine_fn(fn, "fused_convnext_pw_mlp_resid", "second_opt/vos/fused_gn_gelu.py")


def _get_orig_fgn_convnext_pw(fgn: Any) -> Any:
    fid = id(fgn)
    cached = _ORIG_FGN_CONVNEXT_PW_BY_MOD.get(fid)
    if cached is not None:
        return cached
    imp_orig = None
    for mpath in (
        "second_opt.vos.sm103_speedups.convnext_pw_mlp_resid_sm103",
        "gb300_speedup_lab.loss_corr.convnext_pw_mlp_resid_sm103",
    ):
        cnx_mod = sys.modules.get(mpath)
        cand_imp = getattr(cnx_mod, "_IMPORT_ORIG_FUSED", None) if cnx_mod is not None else None
        if cand_imp is not None and _is_genuine_fgn_convnext_pw(cand_imp):
            imp_orig = cand_imp
            break
    cand = imp_orig if imp_orig is not None else getattr(fgn, "fused_convnext_pw_mlp_resid", None)
    if cand is not None and _is_genuine_fgn_convnext_pw(cand):
        _ORIG_FGN_CONVNEXT_PW_BY_MOD[fid] = cand
        return cand
    return None


def _is_genuine_toeplitz_dispatch(fn: Any) -> bool:
    code = getattr(fn, "__code__", None)
    return (
        isinstance(fn, types.FunctionType)
        and not hasattr(fn, "__wrapped__")
        and hasattr(fn, "_toep_orig_v1")
        and code is not None
        and getattr(code, "co_name", "") == "_toep_v1_dispatch"
        and os.path.normpath(getattr(code, "co_filename", "")).endswith("hyena_tc_fft64_shortconv_sm103.py")
    )


def _get_orig_hyena_v1(hyena_nd: Any) -> Any:
    hid = id(hyena_nd)
    cached = _ORIG_HYENA_V1_BY_MOD.get(hid)
    if cached is not None:
        return cached
    cur = getattr(hyena_nd, "_hyena_fftconv2d_v1_fwd_op", None)
    while cur is not None and _is_genuine_toeplitz_dispatch(cur):
        cur = cur._toep_orig_v1
    if cur is None:
        return None
    if not isinstance(cur, types.FunctionType) and hasattr(cur, "_opoverload"):
        _ORIG_HYENA_V1_BY_MOD[hid] = cur
        return cur
    code = getattr(cur, "__code__", None)
    if (
        isinstance(cur, types.FunctionType)
        and not hasattr(cur, "__wrapped__")
        and code is not None
        and getattr(code, "co_name", "") == "_hyena_fftconv2d_v1_fwd_op"
        and os.path.normpath(getattr(code, "co_filename", "")).endswith("second_opt/vos/hyena_nd.py")
    ):
        _ORIG_HYENA_V1_BY_MOD[hid] = cur
        return cur
    return None


def _make_bound_signature(unbound_fn: Callable[..., Any] | None) -> inspect.Signature | None:
    if unbound_fn is None:
        return None
    try:
        sig = inspect.signature(unbound_fn)
        params = list(sig.parameters.values())
        if params:
            params = params[1:]
        return sig.replace(parameters=params)
    except Exception:
        return None


_NEXT_BM_TOKEN = itertools.count(1)


def _reconstruct_detached_bound_method(
    fn: Callable[..., Any],
    mod: nn.Module | None,
    sig: inspect.Signature | None,
    token: int,
    method_name: str,
    prev_orig: Any,
) -> "_BoundPatchedMethod":
    if mod is None:
        b = _BoundPatchedMethod.__new__(_BoundPatchedMethod)
        b._fn = fn
        b._mod_ref = lambda: None  # type: ignore[assignment]
        b._sig = sig if sig is not None else _make_bound_signature(fn)
        b._strong_mod = None
        b._token = int(token)
        b._method_name = str(method_name)
        b._prev_orig = prev_orig
        return b
    # Independent detached handle (`pickle(m.forward)`, `pickle((m, m.forward))`, `pickle((m.forward, m))`)
    # holds a strong reference to `mod` while `mod.__dict__` holds a SEPARATE weak wrapper (`0` ref cycles `#1919-2`)!
    return _BoundPatchedMethod(
        fn,
        mod,
        sig=sig,
        strong_mod=mod,
        token=int(token),
        method_name=str(method_name),
        prev_orig=prev_orig,
    )


class _BoundPatchedMethod:
    """Cycle-free, tokenized, picklable, deepcopy/DataParallel-safe bound method preserving `inspect.signature`."""

    __slots__ = ("_fn", "_mod_ref", "_sig", "_strong_mod", "_token", "_method_name", "_prev_orig")

    def __init__(
        self,
        fn: Callable[..., Any],
        mod: nn.Module,
        *,
        sig: inspect.Signature | None = None,
        strong_mod: nn.Module | None = None,
        token: int | None = None,
        method_name: str = "",
        prev_orig: Any = None,
    ) -> None:
        self._fn = fn
        self._mod_ref = weakref.ref(mod)
        self._sig = sig if sig is not None else _make_bound_signature(fn)
        self._strong_mod = strong_mod
        self._token = int(token) if token is not None else next(_NEXT_BM_TOKEN)
        self._method_name = str(method_name)
        self._prev_orig = prev_orig

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        mod = self._strong_mod if self._strong_mod is not None else self._mod_ref()
        if mod is None:
            raise RuntimeError("Bound patched module has been garbage-collected")
        if self._method_name:
            inst_map = mod.__dict__.get("_gb300_5b_installed_methods", None)
            active_bm = inst_map.get(self._method_name, None) if isinstance(inst_map, dict) else None
            if not (
                isinstance(active_bm, _BoundPatchedMethod)
                and active_bm._token == self._token
                and active_bm.__self__ is mod
            ):
                # Superseded (`#1919-5a`) or unbound (`#1921-2a,2b`): delegate directly to `_prev_orig` / class unbound!
                if callable(self._prev_orig):
                    return self._prev_orig(*args, **kwargs)
                return getattr(type(mod), self._method_name)(mod, *args, **kwargs)
        return self._fn(mod, *args, **kwargs)

    @property
    def __signature__(self) -> inspect.Signature:
        if self._sig is not None:
            return self._sig
        s = _make_bound_signature(self._fn)
        return s if s is not None else inspect.Signature()

    @property
    def __func__(self) -> Callable[..., Any]:
        return self._fn

    @property
    def __self__(self) -> nn.Module | None:
        sm = getattr(self, "_strong_mod", None)
        if sm is not None:
            return sm
        mr = getattr(self, "_mod_ref", None)
        return mr() if mr is not None else None

    def __reduce_ex__(self, proto: int = 4) -> tuple[Any, ...]:
        prev_o = self._prev_orig
        if self._method_name == "__reduce_ex__" and prev_o is not None:
            try:
                pickle.dumps(prev_o, protocol=proto)
            except Exception:
                prev_o = None
        return (
            _reconstruct_detached_bound_method,
            (self._fn, self.__self__, self._sig, self._token, self._method_name, prev_o),
        )

    def __copy__(self) -> "_BoundPatchedMethod":
        mod = self.__self__
        if mod is None:
            raise RuntimeError("Cannot copy garbage-collected bound module")
        return _BoundPatchedMethod(
            self._fn,
            mod,
            sig=self._sig,
            strong_mod=mod,
            token=self._token,
            method_name=self._method_name,
            prev_orig=self._prev_orig,
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> "_BoundPatchedMethod":
        mod = self.__self__
        if mod is None:
            raise RuntimeError("Cannot deepcopy garbage-collected bound module")
        b = _BoundPatchedMethod.__new__(_BoundPatchedMethod)
        memo[id(self)] = b
        mod_cp = copy.deepcopy(mod, memo)
        prev_cp = copy.deepcopy(self._prev_orig, memo) if self._prev_orig is not None else None
        b._fn = self._fn
        b._mod_ref = weakref.ref(mod_cp)
        b._sig = self._sig
        b._strong_mod = mod_cp
        b._token = self._token
        b._method_name = self._method_name
        b._prev_orig = prev_cp
        return b


_REPLICA_REFS_BY_MOD: dict[int, list[weakref.ref[nn.Module]]] = {}
_ALL_LIVE_REPLICA_ROOTS: dict[int, weakref.ref[nn.Module]] = {}
_PREV_USER_METHOD_KEYS: tuple[str, ...] = (
    "_gb300_5b_prev_user_root_fwd",
    "_gb300_5b_prev_user_gdn2_fwd",
    "_gb300_5b_prev_user_gdn2_qkv",
    "_gb300_5b_prev_user_flat_regs",
    "_gb300_5b_prev_user_flat_regs_pending",
)


def _rebind_callable_to_replica(fn: Any, src: nn.Module, dst: nn.Module) -> Any:
    if isinstance(fn, _BoundPatchedMethod) and fn.__self__ is src:
        return _BoundPatchedMethod(
            fn._fn,
            dst,
            sig=fn._sig,
            strong_mod=None,
            token=fn._token,
            method_name=fn._method_name,
            prev_orig=_rebind_callable_to_replica(fn._prev_orig, src, dst),
        )
    if isinstance(fn, types.MethodType) and fn.__self__ is src:
        return types.MethodType(fn.__func__, dst)
    return fn


def _iter_modules_by_id(root: nn.Module):
    """Identity-based DFS module iterator safe on unhashable (`__hash__ = None`) `nn.Module`s."""
    seen_mids: set[int] = set()
    stack: list[nn.Module] = [root]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen_mids:
            continue
        seen_mids.add(cid)
        yield cur
        sub_dict = cur.__dict__.get("_modules", None)
        if sub_dict:
            children = [c for c in sub_dict.values() if c is not None]
            stack.extend(reversed(children))


def _iter_parameters_by_id(root: nn.Module):
    """Identity-based parameter iterator safe on unhashable (`__hash__ = None`) `nn.Module`s."""
    seen_pids: set[int] = set()
    for m in _iter_modules_by_id(root):
        p_dict = m.__dict__.get("_parameters", None)
        if p_dict:
            for p in p_dict.values():
                if p is not None:
                    pid = id(p)
                    if pid not in seen_pids:
                        seen_pids.add(pid)
                        yield p


class _ReplicaLazyTracker:
    """Zero-allocation tracker on transient DataParallel replicas; registers only on deepcopy/pickle."""

    __slots__ = ("_root_ref", "_sub_refs", "_desc_refs", "_cfg")

    def __init__(self, root_mod: nn.Module, cfg: Any) -> None:
        self._root_ref = weakref.ref(root_mod)
        self._sub_refs: list[weakref.ref[nn.Module]] = []
        self._desc_refs: list[weakref.ref[nn.Module]] = []
        self._cfg = cfg

    def __getstate__(self) -> tuple[nn.Module | None, list[nn.Module], list[nn.Module], list[torch.Tensor], Any]:
        root_mod = self._root_ref()
        if root_mod is None:
            return (None, [], [], [], self._cfg)
        desc_mods = list(_iter_modules_by_id(root_mod))
        subs = [s for s in desc_mods if "_gb300_5b_orig_methods" in s.__dict__]
        for sr in self._sub_refs:
            s_ex = sr()
            if s_ex is not None and all(s_ex is not cur for cur in subs):
                subs.append(s_ex)
        for dr in self._desc_refs:
            d_ex = dr()
            if d_ex is not None and all(d_ex is not cur for cur in desc_mods):
                desc_mods.append(d_ex)
        params = list(_iter_parameters_by_id(root_mod))
        return (root_mod, subs, desc_mods, params, self._cfg)

    def __setstate__(
        self, state: tuple[Any, ...]
    ) -> None:
        if len(state) == 5:
            root_mod, subs, desc_mods, params, cfg = state
        else:
            root_mod, subs, params, cfg = state
            desc_mods = list(subs)
        self._root_ref = weakref.ref(root_mod) if root_mod is not None else (lambda: None)  # type: ignore[assignment]
        self._sub_refs = [weakref.ref(s) for s in subs if s is not None]
        self._desc_refs = [weakref.ref(d) for d in desc_mods if d is not None]
        self._cfg = cfg
        if root_mod is not None and cfg is not None:
            for m_clr in (root_mod, *desc_mods, *subs):
                if m_clr is not None:
                    m_clr.__dict__.pop("_gb300_5b_replica_origin_id", None)
                    m_clr.__dict__.pop("_gb300_5b_replica_cfg", None)
                    _clear_module_bound_method_cycles(m_clr)
            with _GLOBAL_LOCK:
                _register_root_ownership_locked(root_mod, subs, params, cfg, desc_mods=desc_mods)

    def __deepcopy__(self, memo: dict[int, Any]) -> "_ReplicaLazyTracker":
        t = _ReplicaLazyTracker.__new__(_ReplicaLazyTracker)
        memo[id(self)] = t
        root_mod = self._root_ref()
        if root_mod is None:
            t.__setstate__((None, [], [], [], self._cfg))
            return t
        src_desc = list(_iter_modules_by_id(root_mod))
        src_subs = [s for s in src_desc if "_gb300_5b_orig_methods" in s.__dict__]
        for sr in self._sub_refs:
            s_ex = sr()
            if s_ex is not None and all(s_ex is not cur for cur in src_subs):
                src_subs.append(s_ex)
        src_params = list(_iter_parameters_by_id(root_mod))
        r_cp = copy.deepcopy(root_mod, memo)
        d_cp = [copy.deepcopy(d, memo) for d in src_desc]
        s_cp = [copy.deepcopy(s, memo) for s in src_subs]
        p_cp = [copy.deepcopy(p, memo) for p in src_params]
        t.__setstate__((r_cp, s_cp, d_cp, p_cp, self._cfg))
        return t


def _patched_replicate_for_data_parallel(self: nn.Module) -> nn.Module:
    with _GLOBAL_LOCK:
        orig_map = self.__dict__.get("_gb300_5b_orig_methods", None)
        if orig_map is None and not self.__dict__.get("_gb300_5b_is_root", False):
            return type(self)._replicate_for_data_parallel(self)
        prev_rep = orig_map.get("_replicate_for_data_parallel", None) if isinstance(orig_map, dict) else None
        if prev_rep is not None:
            replica = prev_rep()
        else:
            replica = type(self)._replicate_for_data_parallel(self)
        if "_gb300_5b_orig_methods" not in self.__dict__ and not self.__dict__.get("_gb300_5b_is_root", False):
            # Concurrent `unpatch(self)` completed before publication: strip any copied 5b state cleanly!
            replica.__dict__.pop("_gb300_5b_orig_methods", None)
            replica.__dict__.pop("_gb300_5b_installed_methods", None)
            _clear_replica_attrs(replica)
            return replica
        if isinstance(orig_map, dict):
            replica.__dict__["_gb300_5b_orig_methods"] = {
                mk: _rebind_callable_to_replica(mv, self, replica) for mk, mv in orig_map.items()
            }
        src_inst = self.__dict__.get("_gb300_5b_installed_methods", None)
        if isinstance(src_inst, dict):
            new_installed: dict[str, Any] = {}
            for mk, mv in src_inst.items():
                if isinstance(mv, _BoundPatchedMethod):
                    reb = _BoundPatchedMethod(
                        mv._fn,
                        replica,
                        sig=mv._sig,
                        strong_mod=None,
                        token=mv._token,
                        method_name=mv._method_name or mk,
                        prev_orig=_rebind_callable_to_replica(mv._prev_orig, self, replica),
                    )
                    new_installed[mk] = reb
                    cur_v = replica.__dict__.get(mk, None)
                    if cur_v is mv or (
                        isinstance(cur_v, _BoundPatchedMethod)
                        and cur_v.__self__ is self
                        and cur_v._token == mv._token
                    ):
                        replica.__dict__[mk] = reb
                else:
                    new_installed[mk] = mv
            replica.__dict__["_gb300_5b_installed_methods"] = new_installed
        origin_id = int(self.__dict__.get("_gb300_5b_replica_origin_id", id(self)))
        replica.__dict__["_gb300_5b_replica_origin_id"] = origin_id
        if "_gb300_5b_replica_cfg" not in replica.__dict__:
            if "_gb300_5b_root_cfg" in self.__dict__:
                replica.__dict__["_gb300_5b_replica_cfg"] = self.__dict__["_gb300_5b_root_cfg"]
            else:
                sub_ent = _resolve_direct_submodule_entry(self)
                if sub_ent is not None:
                    replica.__dict__["_gb300_5b_replica_cfg"] = sub_ent[1]
        if "_gb300_5b_tracker" in replica.__dict__:
            replica.__dict__["_gb300_5b_tracker"] = _ReplicaLazyTracker(
                replica, replica.__dict__.get("_gb300_5b_root_cfg", None)
            )
        _register_patched_instance_for_copy_protocols_locked(replica)
        if "_gb300_5b_patched" in replica.__dict__ or "_gb300_5b_is_root" in replica.__dict__:
            rep_id = id(replica)
            _ALL_LIVE_REPLICA_ROOTS[rep_id] = weakref.ref(
                replica, lambda _r, _rid=rep_id: _cleanup_dead_root_id(_rid, None)
            )
        mid = id(self)
        rlist = _REPLICA_REFS_BY_MOD.get(mid)
        if rlist is None:
            rlist = []
            _REPLICA_REFS_BY_MOD[mid] = rlist
            weakref.finalize(self, _REPLICA_REFS_BY_MOD.pop, mid, None)
        else:
            rlist[:] = [rr for rr in rlist if rr() is not None]
        rlist.append(weakref.ref(replica))
        if origin_id != mid:
            orig_rlist = _REPLICA_REFS_BY_MOD.get(origin_id)
            if orig_rlist is not None:
                orig_rlist[:] = [rr for rr in orig_rlist if rr() is not None]
                orig_rlist.append(weakref.ref(replica))
        return replica


@torch._dynamo.assume_constant_result
def _has_b6_amp_fix() -> bool:
    from second_opt.vos import models as vm

    return hasattr(vm, "GEN11_ATTNRES_PRESETS")


def _can_use_patch_linear_conv2d(conv: nn.Conv2d, p: int, H: int, W: int) -> bool:
    return (
        _is_vanilla_module(conv, nn.Conv2d)
        and conv.padding_mode == "zeros"
        and H >= p
        and W >= p
        and conv.kernel_size == (p, p)
        and conv.stride == (p, p)
        and conv.padding == (0, 0)
        and conv.dilation == (1, 1)
        and conv.groups == 1
    )


def _patch_conv2d_linear_nhwc_safe(conv: nn.Conv2d, x_4d: torch.Tensor, p: int) -> torch.Tensor:
    """Zero-copy non-overlapping `Conv2d(C, D, k=p, s=p)` -> `F.linear` preserving NHWC/NCHW grad strides."""
    N, C, H, W = x_4d.shape
    Hp, Wp = H // p, W // p
    x_eff = x_4d if (H == Hp * p and W == Wp * p) else x_4d[:, :, : Hp * p, : Wp * p]
    w = conv.weight
    D = int(conv.out_channels)
    is_nhwc_w = (w.stride(1) == 1) and (w.stride(1) != w.stride(0))
    if is_nhwc_w:
        w_perm = w.permute(0, 2, 3, 1)
        w_flat = w_perm.view(D, -1) if w_perm.is_contiguous() else w_perm.reshape(D, -1)
        x_patches = (
            x_eff.reshape(N, C, Hp, p, Wp, p)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(N * Hp * Wp, p * p * C)
        )
    else:
        w_flat = w.view(D, -1) if w.is_contiguous() else w.reshape(D, -1)
        x_patches = (
            x_eff.reshape(N, C, Hp, p, Wp, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(N * Hp * Wp, C * p * p)
        )
    return F.linear(x_patches, w_flat, conv.bias).view(N, Hp, Wp, D)


def _unpack_highres_stem_args(
    frames: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    id_emb_s4: torch.Tensor | None = None,
    valid_objects: torch.Tensor | None = None,
    id_gamma_s4: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    return frames, prompt_mask, id_emb_s4, valid_objects, id_gamma_s4


def _unpack_prompt_patch_embed_args(
    frames: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    id_emb_s16: torch.Tensor | None = None,
    id_emb_s16_max: torch.Tensor | None = None,
    valid_objects: torch.Tensor | None = None,
    id_gamma_s16: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    return frames, prompt_mask, id_emb_s16, id_emb_s16_max, valid_objects, id_gamma_s16


def _unpack_single_x_arg(x: torch.Tensor) -> torch.Tensor:
    return x


def _unpack_add_norm_args(x: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x, residual


def _unpack_dual_path_s4_args(
    f_s4: torch.Tensor, prompt_mask: torch.Tensor, B: int, T: int
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    return f_s4, prompt_mask, B, T


def _unpack_sobel_upsample_args(
    f2: torch.Tensor,
    out_hw: tuple[int, int],
    frames_rgb: torch.Tensor | None = None,
    *,
    logits_s2_bias: torch.Tensor | None = None,
    return_sobel_mag: bool = False,
    repeat_k: int = 1,
    batch_size: int | None = None,
    num_frames: int | None = None,
) -> tuple[
    torch.Tensor,
    tuple[int, int],
    torch.Tensor | None,
    torch.Tensor | None,
    bool,
    int,
    int | None,
    int | None,
]:
    return f2, out_hw, frames_rgb, logits_s2_bias, return_sobel_mag, repeat_k, batch_size, num_frames


def _unpack_salience_arg(input: torch.Tensor) -> torch.Tensor:
    return input


def _patched_highres_stem_forward(
    self: nn.Module,
    *args: Any,
    **kwargs: Any,
) -> Any:
    from second_opt.vos import models as vm

    if not _should_run_patched_module(self, "enable_stem_patch_slice_add", "forward", vm.HighResBoundaryStem):
        return _call_unpatched_method(self, "forward", *args, **kwargs)
    try:
        frames, prompt_mask, id_emb_s4, valid_objects, id_gamma_s4 = _unpack_highres_stem_args(*args, **kwargs)
    except TypeError:
        return _call_unpatched_method(self, "forward", *args, **kwargs)
    if (
        not isinstance(frames, torch.Tensor)
        or not isinstance(prompt_mask, torch.Tensor)
        or _is_fake_or_compiling(frames, prompt_mask)
        or frames.ndim != 5
        or prompt_mask.ndim != 4
        or prompt_mask.shape[0] != frames.shape[0]
        or _has_any_module_hooks(self.s2_in, self.s2_blk, self.s4_in, self.s4_blk, self.prompt_s4)
    ):
        return _call_unpatched_method(self, "forward", *args, **kwargs)
    with _module_execution_scope(self, args, kwargs):
        B, T, C, H, W = frames.shape
        x = frames.reshape(B * T, C, H, W)
        if getattr(self, "_channels_last_input", False) and T > 0:
            x = x.to(memory_format=torch.channels_last)
        f2 = self.s2_blk(self.s2_in(x))
        f4 = self.s4_blk(self.s4_in(f2))
        c4, h4, w4 = f4.shape[1], f4.shape[2], f4.shape[3]
        K_pm = prompt_mask.shape[1]
        if K_pm > 1 or valid_objects is not None:
            v_mask = (
                valid_objects.to(device=prompt_mask.device, dtype=prompt_mask.dtype)[:, :, None, None]
                if valid_objects is not None
                else None
            )
            pm_masked = (prompt_mask * v_mask) if v_mask is not None else prompt_mask
            pm_union = pm_masked.amax(dim=1, keepdim=True)
        else:
            pm_masked = prompt_mask
            pm_union = prompt_mask

        pm_in = pm_union.to(dtype=_model_autocast_dtype(f4))
        if getattr(self, "_channels_last_input", False):
            pm_in = pm_in.to(memory_format=torch.channels_last)
        p4 = self.prompt_s4(pm_in).to(dtype=f4.dtype)
        if id_emb_s4 is not None:
            m0_s4 = F.interpolate(pm_masked.float(), size=(h4, w4), mode="area")
            if _has_b6_amp_fix():
                with torch.amp.autocast(device_type=f4.device.type, enabled=False):
                    p4_id = torch.einsum("bkhw,bkc->bchw", m0_s4, id_emb_s4.float()).to(dtype=f4.dtype)
            else:
                p4_id = torch.einsum("bkhw,bkc->bchw", m0_s4, id_emb_s4.float()).to(dtype=f4.dtype)
            if id_gamma_s4 is not None:
                p4_id = p4_id * torch.tanh(id_gamma_s4.to(dtype=f4.dtype))
            p4 = p4 + p4_id
        if p4.shape == (B, c4, h4, w4):
            f4_out = stem_t0_slice_add(f4, p4, B, T)
        elif f4.is_contiguous(memory_format=torch.channels_last):
            f4_nhwc = f4.permute(0, 2, 3, 1).view(B, T, h4, w4, c4)
            p4_nhwc = p4.permute(0, 2, 3, 1).unsqueeze(1)
            f4_t0 = f4_nhwc[:, :1] + p4_nhwc
            f4_cat = torch.cat([f4_t0, f4_nhwc[:, 1:]], dim=1) if T > 1 else f4_t0
            f4_out = f4_cat.reshape(B * T, h4, w4, c4).permute(0, 3, 1, 2)
        else:
            f4_5d = f4.view(B, T, c4, h4, w4)
            f4_t0 = f4_5d[:, :1] + p4.unsqueeze(1)
            f4_out = (torch.cat([f4_t0, f4_5d[:, 1:]], dim=1) if T > 1 else f4_t0).reshape(B * T, c4, h4, w4)
        return f2, f4_out


def _patched_prompt_patch_embed_forward(
    self: nn.Module,
    *args: Any,
    **kwargs: Any,
) -> Any:
    from second_opt.vos import models as vm

    if not _should_run_patched_module(self, "enable_stem_patch_slice_add", "forward", vm.PromptPatchEmbed):
        return _call_unpatched_method(self, "forward", *args, **kwargs)
    try:
        frames, prompt_mask, id_emb_s16, id_emb_s16_max, valid_objects, id_gamma_s16 = _unpack_prompt_patch_embed_args(
            *args, **kwargs
        )
    except TypeError:
        return _call_unpatched_method(self, "forward", *args, **kwargs)
    if (
        not isinstance(frames, torch.Tensor)
        or not isinstance(prompt_mask, torch.Tensor)
        or _is_fake_or_compiling(frames, prompt_mask)
        or frames.ndim != 5
        or prompt_mask.ndim != 4
        or prompt_mask.shape[0] != frames.shape[0]
        or frames.shape[1] <= 0
        or not isinstance(self.rgb_proj, nn.Conv2d)
        or not isinstance(self.prompt_proj, nn.Conv2d)
        or (self.prompt_max_proj is not None and not isinstance(self.prompt_max_proj, nn.Conv2d))
        or _has_any_module_hooks(self.rgb_proj, self.prompt_proj, self.prompt_max_proj)
    ):
        return _call_unpatched_method(self, "forward", *args, **kwargs)
    with _module_execution_scope(self, args, kwargs):
        B, T, C, H, W = frames.shape
        p = self.patch_size
        has_b6_amp_fix = _has_b6_amp_fix()
        has_tree_patch_lin = hasattr(self, "_can_use_patch_linear") and hasattr(self, "_patch_conv2d_linear")

        if (
            has_tree_patch_lin
            and _is_vanilla_module(self.rgb_proj, nn.Conv2d)
            and self.rgb_proj.padding_mode == "zeros"
            and self._can_use_patch_linear(self.rgb_proj, p, H, W)
        ):
            Hp, Wp = H // p, W // p
            x = self._patch_conv2d_linear(self.rgb_proj, frames.reshape(B * T, C, H, W), p).view(
                B, T, Hp, Wp, self.rgb_proj.out_channels
            )
        else:
            x = self.rgb_proj(frames.reshape(B * T, C, H, W))
            Hp, Wp = x.shape[-2], x.shape[-1]
            x = x.view(B, T, -1, Hp, Wp).permute(0, 1, 3, 4, 2).contiguous()

        K_pm = prompt_mask.shape[1]
        if K_pm > 1 or valid_objects is not None:
            v_mask = (
                valid_objects.to(device=prompt_mask.device, dtype=prompt_mask.dtype)[:, :, None, None]
                if valid_objects is not None
                else None
            )
            pm_masked = (prompt_mask * v_mask) if v_mask is not None else prompt_mask
            pm_union = pm_masked.amax(dim=1, keepdim=True)
        else:
            pm_masked = prompt_mask
            pm_union = prompt_mask

        pm_in = pm_union.to(dtype=x.dtype)
        pm_h, pm_w = pm_in.shape[-2], pm_in.shape[-1]
        pm_w_nhwc = (self.prompt_proj.weight.stride(1) == 1) and (
            self.prompt_proj.weight.stride(1) != self.prompt_proj.weight.stride(0)
        )
        if (
            has_tree_patch_lin
            and _is_vanilla_module(self.prompt_proj, nn.Conv2d)
            and self.prompt_proj.padding_mode == "zeros"
            and self._can_use_patch_linear(self.prompt_proj, p, pm_h, pm_w)
            and (pm_h // p == Hp)
            and (pm_w // p == Wp)
        ):
            pm = self._patch_conv2d_linear(self.prompt_proj, pm_in, p)
            if self.prompt_max_proj is not None:
                if pm_h % Hp == 0 and pm_w % Wp == 0:
                    pm_max = F.max_pool2d(pm_in.float(), kernel_size=(pm_h // Hp, pm_w // Wp), stride=(pm_h // Hp, pm_w // Wp))
                else:
                    pm_max = F.adaptive_max_pool2d(pm_in.float(), (Hp, Wp))
                pm = pm + self.prompt_max_proj(pm_max.to(dtype=x.dtype)).permute(0, 2, 3, 1)
            if not pm.is_contiguous():
                pm = pm.contiguous()
        elif (
            not has_tree_patch_lin
            and pm_w_nhwc
            and _can_use_patch_linear_conv2d(self.prompt_proj, p, pm_h, pm_w)
            and pm_h == H
            and pm_w == W
            and (pm_h // p == Hp)
            and (pm_w // p == Wp)
        ):
            pm = _patch_conv2d_linear_nhwc_safe(self.prompt_proj, pm_in, p)
            if self.prompt_max_proj is not None:
                if H % Hp == 0 and W % Wp == 0:
                    pm_max = F.max_pool2d(pm_in.float(), kernel_size=(H // Hp, W // Wp), stride=(H // Hp, W // Wp))
                else:
                    pm_max = F.adaptive_max_pool2d(pm_in.float(), (Hp, Wp))
                pm = pm + self.prompt_max_proj(pm_max.to(dtype=x.dtype)).permute(0, 2, 3, 1)
            if not pm.is_contiguous():
                pm = pm.contiguous()
        else:
            pm_map = self.prompt_proj(pm_in)
            if pm_map.shape[-2:] != (Hp, Wp):
                pm_map = F.interpolate(pm_map, size=(Hp, Wp), mode="bilinear", align_corners=False)
            if self.prompt_max_proj is not None:
                if H % Hp == 0 and W % Wp == 0:
                    pm_max = F.max_pool2d(pm_in.float(), kernel_size=(H // Hp, W // Wp), stride=(H // Hp, W // Wp))
                else:
                    pm_max = F.adaptive_max_pool2d(pm_in.float(), (Hp, Wp))
                pm_map = pm_map + self.prompt_max_proj(pm_max.to(dtype=x.dtype))
            pm = pm_map.permute(0, 2, 3, 1).contiguous()
        if id_emb_s16 is not None:
            pm_f = pm_masked.float()
            m0_area = F.interpolate(pm_f, size=(Hp, Wp), mode="area")
            if H % Hp == 0 and W % Wp == 0:
                m0_max = F.max_pool2d(pm_f, kernel_size=(H // Hp, W // Wp), stride=(H // Hp, W // Wp))
            else:
                m0_max = F.adaptive_max_pool2d(pm_f, (Hp, Wp))
            if has_b6_amp_fix:
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    pm_id = torch.einsum("bkhw,bkd->bhwd", m0_area, id_emb_s16.float())
                    if id_emb_s16_max is not None:
                        pm_id = pm_id + torch.einsum("bkhw,bkd->bhwd", m0_max, id_emb_s16_max.float())
            else:
                pm_id = torch.einsum("bkhw,bkd->bhwd", m0_area, id_emb_s16.float())
                if id_emb_s16_max is not None:
                    pm_id = pm_id + torch.einsum("bkhw,bkd->bhwd", m0_max, id_emb_s16_max.float())
            pm_id = pm_id.to(dtype=x.dtype)
            if id_gamma_s16 is not None:
                pm_id = pm_id * torch.tanh(id_gamma_s16.to(dtype=x.dtype))
            pm = pm + pm_id
        return patch_embed_frame_add(x, pm, self.prompt_frame_emb, self.prop_frame_emb)


def _patched_convnext_block2d_forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
    from second_opt.vos import models as vm

    if not _should_run_patched_module(self, "enable_convnext_epilogues", "forward", vm.ConvNeXtBlock2D):
        return _call_unpatched_method(self, "forward", *args, **kwargs)
    try:
        x = _unpack_single_x_arg(*args, **kwargs)
    except TypeError:
        return _call_unpatched_method(self, "forward", *args, **kwargs)
    if not isinstance(x, torch.Tensor) or _is_fake_or_compiling(x):
        return _call_unpatched_method(self, "forward", *args, **kwargs)

    fgn = vm._get_fused_gn() if getattr(self, "_use_fused_gn_gelu", True) else None
    has_foreign_cnx_pw = (
        fgn is not None
        and hasattr(fgn, "fused_convnext_pw_mlp_resid")
        and fgn.fused_convnext_pw_mlp_resid is not _get_orig_fgn_convnext_pw(fgn)
    )
    cur_dw_gn = getattr(fgn, "fused_dw3x3_gn", None) if fgn is not None else None
    if cur_dw_gn is not None and cur_dw_gn is _GLOBAL_INSTALLED.get((fgn, "fused_dw3x3_gn")):
        cur_dw_gn = _GLOBAL_ORIGINALS.get((fgn, "fused_dw3x3_gn"), cur_dw_gn)
    has_foreign_dw_gn = cur_dw_gn is not None and not _is_genuine_fn(
        cur_dw_gn, "fused_dw3x3_gn", "second_opt/vos/fused_gn_gelu.py"
    )
    if (
        not has_foreign_cnx_pw
        and not has_foreign_dw_gn
        and getattr(self, "_use_fused_gn_gelu", True)
        and getattr(self, "_use_fused_convnext_pw", True)
        and x.is_cuda
        and x.dtype in _AMP_ELIGIBLE_DTYPES
        and _is_vanilla_module(self.dwconv, nn.Conv2d)
        and _is_vanilla_module(self.norm, nn.GroupNorm)
        and _is_vanilla_module(self.act, nn.GELU)
        and _is_vanilla_module(self.pw1, nn.Conv2d)
        and _is_vanilla_module(self.pw2, nn.Conv2d)
        and self.dwconv.padding_mode == "zeros"
        and self.pw1.padding_mode == "zeros"
        and self.pw2.padding_mode == "zeros"
        and self.dwconv.weight.dtype in _AMP_ELIGIBLE_DTYPES
        and self.pw1.weight.dtype in _AMP_ELIGIBLE_DTYPES
        and self.pw2.weight.dtype in _AMP_ELIGIBLE_DTYPES
        and (self.norm.weight is None or self.norm.weight.dtype in _AMP_ELIGIBLE_DTYPES)
        and (self.norm.bias is None or self.norm.bias.dtype in _AMP_ELIGIBLE_DTYPES)
        and self.dwconv.kernel_size == (3, 3)
        and self.dwconv.stride == (1, 1)
        and self.dwconv.padding == (1, 1)
        and self.dwconv.dilation == (1, 1)
        and self.dwconv.groups == self.dwconv.in_channels
        and self.dwconv.bias is None
        and self.pw1.kernel_size == (1, 1)
        and self.pw1.stride == (1, 1)
        and self.pw1.padding == (0, 0)
        and self.pw1.dilation == (1, 1)
        and self.pw1.groups == 1
        and self.pw1.bias is None
        and self.pw2.kernel_size == (1, 1)
        and self.pw2.stride == (1, 1)
        and self.pw2.padding == (0, 0)
        and self.pw2.dilation == (1, 1)
        and self.pw2.groups == 1
        and self.pw2.bias is None
    ):
        with _module_execution_scope(self, args, kwargs):
            return fused_convnext_block2d(
                x,
                self.dwconv.weight,
                self.norm.weight,
                self.norm.bias,
                self.pw1.weight,
                self.pw2.weight,
                num_groups=self.norm.num_groups,
                eps=self.norm.eps,
                gelu_approximate=getattr(self.act, "approximate", "none"),
            )
    with _module_execution_scope(self, args, kwargs):
        return _call_unpatched_method(self, "forward", *args, **kwargs)


def _patched_rmsnorm_forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
    from second_opt import model as sm

    scope_cm = _module_execution_scope(self, args, kwargs) if self.__dict__.get("_gb300_5b_is_root", False) else nullcontext()
    with scope_cm:
        if not _should_run_patched_module(self, "enable_rmsnorm_zero_memset", "forward", sm.RMSNorm):
            return _call_unpatched_method(self, "forward", *args, **kwargs)
        try:
            x = _unpack_single_x_arg(*args, **kwargs)
        except TypeError:
            return _call_unpatched_method(self, "forward", *args, **kwargs)
        if (
            isinstance(x, torch.Tensor)
            and _HAS_TRITON
            and x.is_cuda
            and not _is_fake_or_compiling(x, self.weight)
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and int(self.dim) <= 8192
            and x.ndim >= 1
            and x.shape[-1] == int(self.dim)
        ):
            if _can_use_fast_eager(x, self.weight):
                if not _any_requires_grad(x, self.weight):
                    if int(self.dim) == 0 or x.numel() == 0:
                        return torch.empty(
                            x.shape, device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format
                        )
                    with torch.no_grad():
                        return _fast_rmsnorm_fwd_cuda(x, self.weight, float(self.eps))[0]
                return _EagerRMSNormZmFn.apply(x, self.weight, float(self.eps))
            y, _ = _rmsnorm_zero_memset_fwd_op(x, self.weight, float(self.eps))
            return y
        return _call_unpatched_method(self, "forward", *args, **kwargs)


def _patched_rmsnorm_add_norm(
    self: nn.Module, *args: Any, **kwargs: Any
) -> Any:
    from second_opt import model as sm

    scope_cm = _module_execution_scope(self, args, kwargs) if self.__dict__.get("_gb300_5b_is_root", False) else nullcontext()
    with scope_cm:
        if not _should_run_patched_module(self, "enable_rmsnorm_zero_memset", "add_norm", sm.RMSNorm):
            return _call_unpatched_method(self, "add_norm", *args, **kwargs)
        try:
            x, residual = _unpack_add_norm_args(*args, **kwargs)
        except TypeError:
            return _call_unpatched_method(self, "add_norm", *args, **kwargs)
        if (
            isinstance(x, torch.Tensor)
            and isinstance(residual, torch.Tensor)
            and _HAS_TRITON
            and x.is_cuda
            and residual.is_cuda
            and not _is_fake_or_compiling(x, residual, self.weight)
            and x.device == residual.device
            and x.dtype == residual.dtype
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and int(self.dim) <= 8192
            and x.ndim >= 1
            and x.shape[-1] == int(self.dim)
            and residual.shape == x.shape
        ):
            if _can_use_fast_eager(x, residual, self.weight):
                if not _any_requires_grad(x, residual, self.weight):
                    if int(self.dim) == 0 or x.numel() == 0:
                        return (
                            torch.empty(
                                x.shape, device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format
                            ),
                            torch.empty(
                                x.shape, device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format
                            ),
                        )
                    with torch.no_grad():
                        s_o, y_o, _ = _fast_add_rmsnorm_fwd_cuda(x, residual, self.weight, float(self.eps))
                        return s_o, y_o
                return _EagerAddRMSNormZmFn.apply(x, residual, self.weight, float(self.eps))
            s, y, _ = _add_rmsnorm_zero_memset_fwd_op(x, residual, self.weight, float(self.eps))
            return s, y
        return _call_unpatched_method(self, "add_norm", *args, **kwargs)


def _patched_dual_path_s4_forward(
    self: nn.Module, *args: Any, **kwargs: Any
) -> Any:
    from second_opt.vos import models as vm

    if not _should_run_patched_module(self, "enable_decoder_epilogues", "forward", vm.DualPathS4PromptSkip):
        return _call_unpatched_method(self, "forward", *args, **kwargs)
    try:
        f_s4, prompt_mask, B, T = _unpack_dual_path_s4_args(*args, **kwargs)
    except TypeError:
        return _call_unpatched_method(self, "forward", *args, **kwargs)
    if (
        not isinstance(f_s4, torch.Tensor)
        or not isinstance(prompt_mask, torch.Tensor)
        or _is_fake_or_compiling(f_s4, prompt_mask)
        or not _is_vanilla_module(self.aff_fuse, nn.Sequential)
        or len(self.aff_fuse) != 2
        or not _is_vanilla_module(self.aff_fuse[1], nn.Conv2d)
        or self.aff_fuse[1].padding_mode != "zeros"
        or self.aff_fuse[1].kernel_size != (1, 1)
        or self.aff_fuse[1].stride != (1, 1)
        or self.aff_fuse[1].padding != (0, 0)
        or self.aff_fuse[1].dilation != (1, 1)
        or self.aff_fuse[1].groups != 1
        or self.aff_fuse[1].bias is not None
        or _has_any_module_hooks(self.sim_proj, self.aff_fuse[0])
    ):
        return _call_unpatched_method(self, "forward", *args, **kwargs)

    with _module_execution_scope(self, args, kwargs):
        H4, W4 = f_s4.shape[-2], f_s4.shape[-1]
        out_dtype = _model_autocast_dtype(f_s4)
        is_cl = _is_strict_channels_last_4d(f_s4)
        m_fg, m_bg = vm._extract_s4_fg_bg_masks(prompt_mask, H4, W4)

        emb_raw = self.sim_proj(f_s4).to(dtype=out_dtype)
        sim_dim = emb_raw.shape[1]
        emb_nhwc = _to_nhwc_contiguous_4d(emb_raw)

        inv_sqrt_d = 1.0 / math.sqrt(float(sim_dim))
        with torch.amp.autocast(device_type=emb_nhwc.device.type, enabled=False):
            emb_norm = F.rms_norm(emb_nhwc, (sim_dim,), None, 1e-12 / float(sim_dim)) * inv_sqrt_d
        emb_5d = emb_norm.view(B, T, H4, W4, sim_dim)

        if _has_b6_amp_fix():
            with torch.amp.autocast(device_type=f_s4.device.type, enabled=False):
                e_f = emb_5d.float()
                e0_f = e_f[:, 0]
                m_fg_hw = m_fg[:, 0].unsqueeze(-1)
                m_bg_hw = m_bg[:, 0].unsqueeze(-1)
                fg_proto = (e0_f * m_fg_hw).sum(dim=(1, 2)) / m_fg_hw.sum(dim=(1, 2)).clamp_min(1e-4)
                bg_proto = (e0_f * m_bg_hw).sum(dim=(1, 2)) / m_bg_hw.sum(dim=(1, 2)).clamp_min(1e-4)
                fg_proto = F.normalize(fg_proto, p=2.0, dim=-1, eps=1e-6)
                bg_proto = F.normalize(bg_proto, p=2.0, dim=-1, eps=1e-6)

                sim_fg = torch.einsum("bthwc,bc->bthw", e_f, fg_proto)
                sim_bg = torch.einsum("bthwc,bc->bthw", e_f, bg_proto)
                sim_diff = sim_fg - sim_bg
                if is_cl:
                    aff = (
                        torch.stack([sim_fg, sim_bg, sim_diff], dim=-1)
                        .reshape(B * T, H4, W4, 3)
                        .permute(0, 3, 1, 2)
                        .to(dtype=out_dtype)
                    )
                else:
                    aff = torch.stack([sim_fg, sim_bg, sim_diff], dim=2).reshape(B * T, 3, H4, W4).to(dtype=out_dtype)
            h_aff = self.aff_fuse[0](aff)
        else:
            e0_f = emb_5d[:, 0].float()
            m_fg_hw = m_fg[:, 0].unsqueeze(-1)
            m_bg_hw = m_bg[:, 0].unsqueeze(-1)
            fg_proto = (e0_f * m_fg_hw).sum(dim=(1, 2)) / m_fg_hw.sum(dim=(1, 2)).clamp_min(1e-4)
            bg_proto = (e0_f * m_bg_hw).sum(dim=(1, 2)) / m_bg_hw.sum(dim=(1, 2)).clamp_min(1e-4)
            fg_proto = F.normalize(fg_proto, p=2.0, dim=-1, eps=1e-6).to(dtype=out_dtype)
            bg_proto = F.normalize(bg_proto, p=2.0, dim=-1, eps=1e-6).to(dtype=out_dtype)

            sim_fg = torch.einsum("bthwc,bc->bthw", emb_5d, fg_proto)
            sim_bg = torch.einsum("bthwc,bc->bthw", emb_5d, bg_proto)
            sim_diff = sim_fg - sim_bg
            if is_cl:
                aff = torch.stack([sim_fg, sim_bg, sim_diff], dim=-1).reshape(B * T, H4, W4, 3).permute(0, 3, 1, 2)
            else:
                aff = torch.stack([sim_fg, sim_bg, sim_diff], dim=2).reshape(B * T, 3, H4, W4)
            h_aff = self.aff_fuse[0](aff.to(dtype=out_dtype))

        aff_comp_dt = _resolve_compute_dtype(h_aff)
        comp_code = _DTYPE_TO_CODE.get(aff_comp_dt, 1)
        ret_dt = f_s4.dtype
        ret_code = _DTYPE_TO_CODE.get(ret_dt, comp_code)
        return _dispatch_pw1x1_conv_resid_add(
            h_aff, f_s4, self.aff_fuse[1].weight, comp_code, ret_code, is_cl
        )


def _patched_sobel_upsample_forward(
    self: nn.Module,
    *args: Any,
    **kwargs: Any,
) -> Any:
    from second_opt.vos import models as vm

    if not _should_run_patched_module(self, "enable_decoder_epilogues", "forward", vm.SobelBoundaryConvexUpsample2x):
        return _call_unpatched_method(self, "forward", *args, **kwargs)
    try:
        (
            f2,
            out_hw,
            frames_rgb,
            logits_s2_bias,
            return_sobel_mag,
            repeat_k,
            batch_size,
            num_frames,
        ) = _unpack_sobel_upsample_args(*args, **kwargs)
    except TypeError:
        return _call_unpatched_method(self, "forward", *args, **kwargs)
    wn = self.weight_net
    if (
        not isinstance(f2, torch.Tensor)
        or _is_fake_or_compiling(f2, frames_rgb)
        or f2.dtype not in _DTYPE_TO_CODE
        or not _is_vanilla_module(wn, vm.FastSplitConvGNAct)
        or getattr(type(wn), "forward_zero_cat", None) is not getattr(vm.FastSplitConvGNAct, "forward_zero_cat", None)
        or "forward_zero_cat" in wn.__dict__
        or getattr(type(wn), "_apply_norm_act", None) is not getattr(vm.FastSplitConvGNAct, "_apply_norm_act", None)
        or "_apply_norm_act" in wn.__dict__
        or not _is_vanilla_module(wn.conv_a, nn.Conv2d)
        or not _is_vanilla_module(self.mask_head_s2, nn.Conv2d)
        or wn.conv_a.padding_mode != "zeros"
        or self.mask_head_s2.padding_mode != "zeros"
        or wn.conv_a.kernel_size != (3, 3)
        or wn.conv_a.stride != (1, 1)
        or wn.conv_a.padding != (1, 1)
        or wn.conv_a.dilation != (1, 1)
        or wn.conv_a.groups != 1
        or wn.conv_a.bias is not None
        or self.mask_head_s2.kernel_size != (1, 1)
        or self.mask_head_s2.stride != (1, 1)
        or self.mask_head_s2.padding != (0, 0)
        or self.mask_head_s2.dilation != (1, 1)
        or self.mask_head_s2.groups != 1
        or _has_any_module_hooks(
            wn.conv_b,
            wn.norm,
            wn.act,
            self.we_head,
            self.weight_head,
            self.edge_head,
        )
    ):
        return _call_unpatched_method(self, "forward", *args, **kwargs)

    with _module_execution_scope(self, args, kwargs):
        N, _, H2, W2 = f2.shape
        s = self.scale
        hoist_k = bool(
            repeat_k > 1
            and frames_rgb is not None
            and batch_size is not None
            and num_frames is not None
            and frames_rgb.shape[0] == batch_size
            and N == batch_size * repeat_k * num_frames
        )
        comp_dt = _resolve_compute_dtype(f2)
        comp_code = _DTYPE_TO_CODE.get(comp_dt, 1)

        if hoist_k:
            assert batch_size is not None and num_frames is not None
            edges_s2_1x, sobel_mag_1x = self._compute_edges_s2(
                frames_rgb, batch_size * num_frames, H2, W2, f2, return_mag=return_sobel_mag
            )
            f2_in = f2 if f2.dtype == edges_s2_1x.dtype else f2.to(dtype=edges_s2_1x.dtype)
            edge_dt = _model_autocast_dtype(f2_in)
            e_in = edges_s2_1x if edges_s2_1x.dtype == edge_dt else edges_s2_1x.to(dtype=edge_dt)
            hb_1x = wn.conv_b(e_in)
            hb = vm._repeat_b_k_t_4d(hb_1x, batch_size, repeat_k, num_frames)
            sobel_mag = (
                vm._repeat_b_k_t_4d(sobel_mag_1x, batch_size, repeat_k, num_frames)
                if (return_sobel_mag and sobel_mag_1x is not None)
                else None
            )
        else:
            edges_s2, sobel_mag = self._compute_edges_s2(
                frames_rgb, N, H2, W2, f2, return_mag=return_sobel_mag
            )
            f2_in = f2 if f2.dtype == edges_s2.dtype else f2.to(dtype=edges_s2.dtype)
            edge_dt = _model_autocast_dtype(f2_in)
            e_in = edges_s2 if edges_s2.dtype == edge_dt else edges_s2.to(dtype=edge_dt)
            hb = wn.conv_b(e_in)

        ha, logits_s2 = _dispatch_sobel_shared_f2_conv(
            f2_in, wn.conv_a.weight, self.mask_head_s2.weight, self.mask_head_s2.bias, comp_code
        )
        if logits_s2_bias is not None:
            logits_s2 = logits_s2 + logits_s2_bias.to(dtype=logits_s2.dtype)

        if hb.dtype != ha.dtype:
            hb = hb.to(dtype=ha.dtype)

        fgn = vm._get_fused_gn()
        if (
            getattr(wn, "_use_fused_gn_gelu", True)
            and _is_vanilla_module(wn.norm, nn.GroupNorm)
            and _is_vanilla_module(wn.act, nn.GELU)
            and ha.is_cuda
            and fgn is not None
            and hasattr(fgn, "fused_add_groupnorm_gelu")
        ):
            shared_feat = fgn.fused_add_groupnorm_gelu(
                ha,
                hb,
                wn.norm.weight,
                wn.norm.bias,
                num_groups=wn.norm.num_groups,
                eps=wn.norm.eps,
                gelu_approximate=getattr(wn.act, "approximate", "none"),
            )
        else:
            shared_feat = wn._apply_norm_act(ha + hb)

        ck = vm._get_corr_kernels()
        sobel_v3 = getattr(fgn, "triton_sobel_convex_upsample_2x_v3", None) if fgn is not None else None
        sobel_v1 = getattr(ck, "triton_sobel_convex_upsample_2x", None) if ck is not None else None
        sobel_kern = sobel_v3 if sobel_v3 is not None else sobel_v1

        can_cat_heads = (
            self.weight_head is not None
            and self.edge_head is not None
            and _is_vanilla_module(self.weight_head, nn.Conv2d)
            and _is_vanilla_module(self.edge_head, nn.Conv2d)
            and self.weight_head.padding_mode == "zeros"
            and self.edge_head.padding_mode == "zeros"
            and self.weight_head.kernel_size == (1, 1)
            and self.weight_head.stride == (1, 1)
            and self.weight_head.padding != (-1, -1)
            and self.weight_head.padding == (0, 0)
            and self.weight_head.dilation == (1, 1)
            and self.weight_head.groups == 1
            and self.edge_head.kernel_size == (1, 1)
            and self.edge_head.stride == (1, 1)
            and self.edge_head.padding == (0, 0)
            and self.edge_head.dilation == (1, 1)
            and self.edge_head.groups == 1
        )

        if self.we_head is not None:
            we_logits = self.we_head(shared_feat)
            if sobel_kern is not None and f2.is_cuda and s == 2 and logits_s2.shape[1] == 1:
                up = sobel_kern(logits_s2, we_logits, self.gamma_edge)
            else:
                s2 = s * s
                w_logits = we_logits[:, : 9 * s2]
                e_logits = we_logits[:, 9 * s2 :]
                w = torch.softmax(w_logits.view(N, 9, s, s, H2, W2).float(), dim=1).to(dtype=f2.dtype)
                unfolded = F.unfold(logits_s2, kernel_size=3, padding=1).view(N, 9, 1, 1, H2, W2)
                up = (w * unfolded).sum(dim=1).permute(0, 3, 1, 4, 2).reshape(N, 1, H2 * s, W2 * s)
                up = up + torch.tanh(self.gamma_edge.to(dtype=up.dtype)) * F.pixel_shuffle(e_logits, s)
        elif can_cat_heads and sobel_kern is not None and f2.is_cuda and s == 2 and logits_s2.shape[1] == 1:
            assert self.weight_head is not None and self.edge_head is not None
            w_cat = torch.cat([self.weight_head.weight, self.edge_head.weight], dim=0)
            if self.weight_head.bias is not None and self.edge_head.bias is not None:
                b_cat: torch.Tensor | None = torch.cat([self.weight_head.bias, self.edge_head.bias], dim=0)
            elif self.weight_head.bias is None and self.edge_head.bias is None:
                b_cat = None
            else:
                wb = (
                    self.weight_head.bias
                    if self.weight_head.bias is not None
                    else w_cat.new_zeros(self.weight_head.out_channels)
                )
                eb = (
                    self.edge_head.bias
                    if self.edge_head.bias is not None
                    else w_cat.new_zeros(self.edge_head.out_channels)
                )
                b_cat = torch.cat([wb, eb], dim=0)
            if not (shared_feat.is_cuda and torch.is_autocast_enabled("cuda")):
                w_cat = _cast_fp_if_needed(w_cat, shared_feat.dtype)
                if b_cat is not None:
                    b_cat = _cast_fp_if_needed(b_cat, shared_feat.dtype)
            we_logits = F.conv2d(shared_feat, w_cat, b_cat)
            up = sobel_kern(logits_s2, we_logits, self.gamma_edge)
        else:
            assert self.weight_head is not None and self.edge_head is not None
            w_logits = self.weight_head(shared_feat)
            if ck is not None and hasattr(ck, "triton_convex_upsample_2x") and f2.is_cuda and s == 2:
                up = ck.triton_convex_upsample_2x(logits_s2, w_logits)
            else:
                w = torch.softmax(w_logits.view(N, 9, s, s, H2, W2).float(), dim=1).to(dtype=f2.dtype)
                unfolded = F.unfold(logits_s2, kernel_size=3, padding=1).view(N, 9, 1, 1, H2, W2)
                up = (w * unfolded).sum(dim=1).permute(0, 3, 1, 4, 2).reshape(N, 1, H2 * s, W2 * s)
            edge_delta = F.pixel_shuffle(self.edge_head(shared_feat), s)
            up = up + torch.tanh(self.gamma_edge.to(dtype=up.dtype)) * edge_delta

        if up.shape[-2:] != out_hw:
            up = vm._bilinear_keep_dtype(up, size=out_hw)
        if return_sobel_mag:
            if sobel_mag is not None and sobel_mag.shape[-2:] != out_hw:
                sobel_mag = vm._bilinear_keep_dtype(sobel_mag, size=out_hw)
            return up, sobel_mag
        return up


def _patched_gdn2_mixer_forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
    stk = _gdn2_fwd_stack()
    frame: dict[str, Any] = {"mixer": self, "entry": None}
    stk.append(frame)
    try:
        with _module_execution_scope(self, args, kwargs):
            return _call_unpatched_method(self, "forward", *args, **kwargs)
    finally:
        stk.pop()
        frame.clear()


def _patched_gdn2_mixer_forward_from_qkv(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
    stk = _gdn2_fwd_stack()
    already_in_self = bool(stk and stk[-1].get("mixer", None) is self)
    if already_in_self:
        return _call_unpatched_method(self, "_forward_from_qkv", *args, **kwargs)
    frame: dict[str, Any] = {"mixer": self, "entry": None}
    stk.append(frame)
    try:
        with _module_execution_scope(self, args, kwargs):
            return _call_unpatched_method(self, "_forward_from_qkv", *args, **kwargs)
    finally:
        stk.pop()
        frame.clear()


def _patched_gdn2_salience_forward(self: nn.Linear, *args: Any, **kwargs: Any) -> Any:
    stk = getattr(_TLS_GDN2, "stack", None)
    entry = None
    if stk:
        top = stk[-1]
        if getattr(top.get("mixer", None), "salience_proj", None) is self:
            entry = top.get("entry", None)
            top["entry"] = None
    if not _should_run_patched_module(self, "enable_gdn2_xpool_salience", "forward", nn.Linear):
        return _call_unpatched_method(self, "forward", *args, **kwargs)
    try:
        input_t = _unpack_salience_arg(*args, **kwargs)
    except TypeError:
        return _call_unpatched_method(self, "forward", *args, **kwargs)
    if (
        entry is not None
        and isinstance(input_t, torch.Tensor)
        and getattr(type(self), "forward", None) is nn.Linear.forward
        and input_t.is_cuda
        and input_t.ndim == 3
        and torch.is_grad_enabled()
        and input_t.requires_grad
        and not _is_fake_or_compiling(input_t, self.weight)
        and not _has_any_module_hooks(self)
    ):
        x_ref, x_ver, w_ref, w_ver, b_ref, b_ver, sal_all = entry
        bias_ok = (b_ref is None and self.bias is None) or (
            b_ref is not None
            and self.bias is not None
            and b_ref() is self.bias
            and _safe_tensor_version(self.bias) == b_ver
        )
        if (
            x_ref() is input_t
            and _safe_tensor_version(input_t) == x_ver
            and w_ref() is self.weight
            and _safe_tensor_version(self.weight) == w_ver
            and bias_ok
        ):
            return sal_all
    return _call_unpatched_method(self, "forward", *args, **kwargs)


def _iter_real_cuda_devices_in_obj(obj: Any, seen_devs: set[torch.device]) -> None:
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda and not _is_fake_tensor(obj) and obj.device not in seen_devs:
            seen_devs.add(obj.device)
            _AMAX_SLAB.reset_device(obj.device)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _iter_real_cuda_devices_in_obj(item, seen_devs)
    elif isinstance(obj, dict):
        for item in obj.values():
            _iter_real_cuda_devices_in_obj(item, seen_devs)


def _reset_slab_for_root_call(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    if not torch.cuda.is_available() or _is_fake_or_compiling():
        return
    rcfg = mod.__dict__.get("_gb300_5b_root_cfg", None)
    if rcfg is not None and not bool(getattr(rcfg, "enable_memset_eliminators", True)):
        return
    seen_devs: set[torch.device] = set()
    _iter_real_cuda_devices_in_obj(args, seen_devs)
    _iter_real_cuda_devices_in_obj(kwargs, seen_devs)
    for m in _iter_modules_by_id(mod):
        p_dict = m.__dict__.get("_parameters", None)
        if p_dict:
            for p in p_dict.values():
                if p is not None and p.is_cuda and not _is_fake_tensor(p) and p.device not in seen_devs:
                    seen_devs.add(p.device)
                    _AMAX_SLAB.reset_device(p.device)
        b_dict = m.__dict__.get("_buffers", None)
        if b_dict:
            for b in b_dict.values():
                if b is not None and b.is_cuda and not _is_fake_tensor(b) and b.device not in seen_devs:
                    seen_devs.add(b.device)
                    _AMAX_SLAB.reset_device(b.device)


def _patched_root_forward_reset_slab(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
    with _module_execution_scope(self, args, kwargs):
        return _call_unpatched_method(self, "forward", *args, **kwargs)


def _patched_blk_root_flat_registers(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
    with _module_execution_scope(self, args, kwargs):
        return _call_unpatched_method(self, "forward_flat_registers", *args, **kwargs)


def _patched_blk_root_flat_registers_pending(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
    with _module_execution_scope(self, args, kwargs):
        return _call_unpatched_method(self, "forward_flat_registers_pending", *args, **kwargs)


# =============================================================================
# Global Module Function Interceptors (Reference-Counted & Cleanly Reversible)
# =============================================================================

_GLOBAL_ORIGINALS: dict[tuple[Any, str], Any] = {}
_GLOBAL_INSTALLED: dict[tuple[Any, str], Any] = {}
_GLOBAL_DISARMERS: dict[tuple[Any, str], list[bool]] = {}
_GLOBAL_FEATURE_GROUP: dict[tuple[Any, str], str] = {}
_GLOBAL_BACKEND_FN_ORIGINALS: dict[int, tuple[Any, Any]] = {}
_GLOBAL_BACKEND_FN_INSTALLED: dict[int, Any] = {}
_GLOBAL_BACKEND_FN_GROUP: dict[int, str] = {}
_GLOBAL_LOCK = threading.RLock()
_PATCHED_MODEL_REFS: dict[int, weakref.ref[nn.Module]] = {}
_ACTIVE_TX_JOURNAL: list[tuple[Any, ...]] | None = None

_ALL_GLOBAL_FEATURES: tuple[str, ...] = (
    "enable_s14_null_resid_dsum",
    "enable_gdn2_xpool_salience",
    "enable_memset_eliminators",
)


def _record_tx_attr_write_locked(mod: Any, attr: str, prev_val: Any, new_val: Any) -> None:
    if _ACTIVE_TX_JOURNAL is not None:
        _ACTIVE_TX_JOURNAL.append(("attr", mod, attr, prev_val, new_val))


def _record_tx_toep_write_locked(toep_fn: Any, prev_inner: Any, new_inner: Any) -> None:
    if _ACTIVE_TX_JOURNAL is not None:
        _ACTIVE_TX_JOURNAL.append(("toep", toep_fn, prev_inner, new_inner))


def _record_tx_bfn_write_locked(op_def: Any, prev_bfn: Any, new_bfn: Any) -> None:
    if _ACTIVE_TX_JOURNAL is not None:
        _ACTIVE_TX_JOURNAL.append(("bfn", op_def, prev_bfn, new_bfn))


def _replay_tx_journal_rollback_locked(journal: list[tuple[Any, ...]]) -> None:
    for entry in reversed(journal):
        kind = entry[0]
        try:
            if kind == "attr":
                _, mod, attr, prev_val, new_val = entry
                if getattr(mod, attr, None) is new_val:
                    setattr(mod, attr, prev_val)
            elif kind == "toep":
                _, toep_fn, prev_inner, new_inner = entry
                if getattr(toep_fn, "_toep_orig_v1", None) is new_inner:
                    toep_fn._toep_orig_v1 = prev_inner
            elif kind == "bfn":
                _, op_def, prev_bfn, new_bfn = entry
                if op_def._backend_fns.get(None) is new_bfn:
                    op_def._backend_fns[None] = prev_bfn
        except Exception:
            pass


def _install_global_attr(
    mod: Any,
    attr: str,
    new_fn: Any,
    *,
    feature_group: str,
    active_box: list[bool] | None = None,
) -> None:
    key = (mod, attr)
    prev_live = getattr(mod, attr)
    if key not in _GLOBAL_ORIGINALS:
        _GLOBAL_ORIGINALS[key] = prev_live
    _record_tx_attr_write_locked(mod, attr, prev_live, new_fn)
    setattr(mod, attr, new_fn)
    _GLOBAL_INSTALLED[key] = new_fn
    _GLOBAL_FEATURE_GROUP[key] = feature_group
    if active_box is not None:
        _GLOBAL_DISARMERS[key] = active_box


def _install_custom_op_backend_fn(
    op_def: Any,
    new_backend_fn: Callable[..., Any],
    *,
    feature_group: str,
) -> None:
    oid = id(op_def)
    prev_bfn = op_def._backend_fns[None]
    if oid not in _GLOBAL_BACKEND_FN_ORIGINALS:
        _GLOBAL_BACKEND_FN_ORIGINALS[oid] = (op_def, prev_bfn)
    _record_tx_bfn_write_locked(op_def, prev_bfn, new_backend_fn)
    op_def._backend_fns[None] = new_backend_fn
    _GLOBAL_BACKEND_FN_INSTALLED[oid] = new_backend_fn
    _GLOBAL_BACKEND_FN_GROUP[oid] = feature_group


def _needed_global_feature_groups_locked(exclude_root_ids: set[int] | None = None) -> set[str]:
    excl = exclude_root_ids or set()
    dead_rids = [rid for rid, r in _PATCHED_MODEL_REFS.items() if r() is None]
    for rid in dead_rids:
        _PATCHED_MODEL_REFS.pop(rid, None)
        _ROOT_CONFIGS.pop(rid, None)
    needed: set[str] = set()
    for rid, r in _PATCHED_MODEL_REFS.items():
        if rid in excl or r() is None:
            continue
        rcfg = _ROOT_CONFIGS.get(rid)
        if rcfg is not None:
            for feat in _ALL_GLOBAL_FEATURES:
                if bool(getattr(rcfg, feat, False)):
                    needed.add(feat)
    for rrid in list(_ALL_LIVE_REPLICA_ROOTS):
        rref = _ALL_LIVE_REPLICA_ROOTS.get(rrid)
        ro = rref() if rref is not None else None
        if ro is None or ("_gb300_5b_patched" not in ro.__dict__ and "_gb300_5b_is_root" not in ro.__dict__):
            _ALL_LIVE_REPLICA_ROOTS.pop(rrid, None)
            continue
        orig_id = ro.__dict__.get("_gb300_5b_replica_origin_id", None)
        if rrid in excl or (orig_id is not None and int(orig_id) in excl):
            continue
        rcfg_rep = ro.__dict__.get("_gb300_5b_root_cfg", None) or ro.__dict__.get("_gb300_5b_replica_cfg", None)
        if rcfg_rep is not None:
            for feat in _ALL_GLOBAL_FEATURES:
                if bool(getattr(rcfg_rep, feat, False)):
                    needed.add(feat)
    return needed


def _check_globals_can_restore(features_to_restore: set[str]) -> None:
    for (mod, attr), exp_fn in _GLOBAL_INSTALLED.items():
        if _GLOBAL_FEATURE_GROUP.get((mod, attr)) not in features_to_restore:
            continue
        cur_fn = getattr(mod, attr, None)
        if cur_fn is exp_fn:
            continue
        if _is_genuine_toeplitz_dispatch(cur_fn) and getattr(cur_fn, "_toep_orig_v1", None) is exp_fn:
            continue
        raise RuntimeError(
            f"Cannot unpatch {getattr(mod, '__name__', mod)}.{attr}: re-patched by another wrapper after Priority 5b"
        )
    for oid, exp_bfn in _GLOBAL_BACKEND_FN_INSTALLED.items():
        if _GLOBAL_BACKEND_FN_GROUP.get(oid) not in features_to_restore:
            continue
        op_def, _orig_bfn = _GLOBAL_BACKEND_FN_ORIGINALS[oid]
        if op_def._backend_fns.get(None) is not exp_bfn:
            raise RuntimeError(
                f"Cannot unpatch {getattr(op_def, '_name', op_def)} backend_fn: re-patched by another wrapper after Priority 5b"
            )


def _restore_unused_globals_locked(*, strict: bool = False) -> None:
    _cleanup_dead_copy_protocol_instances_locked()
    needed = _needed_global_feature_groups_locked()
    present = set(_GLOBAL_FEATURE_GROUP.values()) | set(_GLOBAL_BACKEND_FN_GROUP.values())
    to_restore = present - needed
    if not to_restore:
        return
    if strict:
        _check_globals_can_restore(to_restore)
    for (mod, attr), orig in list(_GLOBAL_ORIGINALS.items()):
        key = (mod, attr)
        if _GLOBAL_FEATURE_GROUP.get(key) not in to_restore:
            continue
        exp_fn = _GLOBAL_INSTALLED.get(key)
        box = _GLOBAL_DISARMERS.pop(key, None)
        if box is not None:
            box[0] = False
        cur_fn = getattr(mod, attr, None)
        if cur_fn is exp_fn:
            eff_orig = orig
            if _is_genuine_toeplitz_dispatch(eff_orig) and not getattr(eff_orig, "_is_hyena_toeplitz", False):
                eff_orig = eff_orig._toep_orig_v1
            _record_tx_attr_write_locked(mod, attr, cur_fn, eff_orig)
            setattr(mod, attr, eff_orig)
            _GLOBAL_ORIGINALS.pop(key, None)
            _GLOBAL_INSTALLED.pop(key, None)
            _GLOBAL_FEATURE_GROUP.pop(key, None)
        elif _is_genuine_toeplitz_dispatch(cur_fn) and getattr(cur_fn, "_toep_orig_v1", None) is exp_fn:
            _record_tx_toep_write_locked(cur_fn, cur_fn._toep_orig_v1, orig)
            cur_fn._toep_orig_v1 = orig
            _GLOBAL_ORIGINALS.pop(key, None)
            _GLOBAL_INSTALLED.pop(key, None)
            _GLOBAL_FEATURE_GROUP.pop(key, None)
        elif not strict:
            # GC cleanup after foreign overwrite: keep foreign `cur_fn` intact, drop stale 5b tracking!
            _GLOBAL_ORIGINALS.pop(key, None)
            _GLOBAL_INSTALLED.pop(key, None)
            _GLOBAL_FEATURE_GROUP.pop(key, None)
    for oid, (op_def, orig_bfn) in list(_GLOBAL_BACKEND_FN_ORIGINALS.items()):
        if _GLOBAL_BACKEND_FN_GROUP.get(oid) not in to_restore:
            continue
        exp_bfn = _GLOBAL_BACKEND_FN_INSTALLED.get(oid)
        cur_bfn = op_def._backend_fns.get(None)
        if cur_bfn is exp_bfn:
            _record_tx_bfn_write_locked(op_def, cur_bfn, orig_bfn)
            op_def._backend_fns[None] = orig_bfn
            _GLOBAL_BACKEND_FN_ORIGINALS.pop(oid, None)
            _GLOBAL_BACKEND_FN_INSTALLED.pop(oid, None)
            _GLOBAL_BACKEND_FN_GROUP.pop(oid, None)
        elif not strict:
            _GLOBAL_BACKEND_FN_ORIGINALS.pop(oid, None)
            _GLOBAL_BACKEND_FN_INSTALLED.pop(oid, None)
            _GLOBAL_BACKEND_FN_GROUP.pop(oid, None)


def _install_global_interceptors(cfg: "FusedResidMemsetConfig") -> dict[str, bool]:
    installed: dict[str, bool] = {}

    if cfg.enable_s14_null_resid_dsum:
        from second_opt.vos import nvfp4_qkv as nv4q

        fg_s14 = "enable_s14_null_resid_dsum"

        if (nv4q, "_exec_rmsnorm_bwd_multi") not in _GLOBAL_ORIGINALS:
            orig_bwd_multi = nv4q._exec_rmsnorm_bwd_multi
            is_vanilla_bwd_multi = _is_genuine_fn(
                orig_bwd_multi, "_exec_rmsnorm_bwd_multi", "second_opt/vos/nvfp4_qkv.py"
            )
            if is_vanilla_bwd_multi:
                def _wrapped_exec_rmsnorm_bwd_multi(
                    x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum, *extra_args, **extra_kwargs
                ):
                    if not extra_args and not extra_kwargs and not has_dsum:
                        gx_c = _pop_active_norm1_bwd_gx(x.shape[0], x.shape[-1], dy1.dtype)
                        if gx_c is not None:
                            return orig_bwd_multi(
                                x, weight, dy1, dy2, dy3, dy4, gx_c, rstd, has_dy2, has_dy3, has_dy4, True
                            )
                    return orig_bwd_multi(
                        x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum, *extra_args, **extra_kwargs
                    )

                _install_global_attr(nv4q, "_exec_rmsnorm_bwd_multi", _wrapped_exec_rmsnorm_bwd_multi, feature_group=fg_s14)

        if (nv4q, "_exec_rmsnorm_bwd_asym_kv_dsum") not in _GLOBAL_ORIGINALS:
            orig_bwd_asym = nv4q._exec_rmsnorm_bwd_asym_kv_dsum
            is_vanilla_bwd_asym = _is_genuine_fn(
                orig_bwd_asym, "_exec_rmsnorm_bwd_asym_kv_dsum", "second_opt/vos/nvfp4_qkv.py"
            )
            if is_vanilla_bwd_asym:
                def _wrapped_exec_rmsnorm_bwd_asym(
                    x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride, *extra_args, **extra_kwargs
                ):
                    if not extra_args and not extra_kwargs and not has_dsum:
                        gx_c = _pop_active_norm1_bwd_gx(x.shape[0], x.shape[-1], x.dtype)
                        if gx_c is not None:
                            return orig_bwd_asym(
                                x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, gx_c, has_q, has_k, has_v, True, B, L, n_prefix, T, H, W, stride
                            )
                    return orig_bwd_asym(
                        x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride, *extra_args, **extra_kwargs
                    )

                _install_global_attr(nv4q, "_exec_rmsnorm_bwd_asym_kv_dsum", _wrapped_exec_rmsnorm_bwd_asym, feature_group=fg_s14)

        if (nv4q, "fused_add_rmsnorm_shared_qkv_nvfp4") not in _GLOBAL_ORIGINALS:
            orig_shared_nvfp4 = nv4q.fused_add_rmsnorm_shared_qkv_nvfp4
            is_vanilla_shared_nvfp4 = _is_genuine_fn(
                orig_shared_nvfp4, "fused_add_rmsnorm_shared_qkv_nvfp4", "second_opt/vos/nvfp4_qkv.py"
            )
            if is_vanilla_shared_nvfp4:
                def _wrapped_shared_qkv_nvfp4(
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
                    headrooms: tuple[float, ...] = nv4q.DEFAULT_QKV_HEADROOMS,
                    **extra_kwargs: Any,
                ):
                    if not extra_kwargs and _is_feature_enabled_for_call(fg_s14, norm_weight, wq, wk, wv):
                        x_r = _resolve_neg(x)
                        res_r = _resolve_neg(residual) if residual is not None else None
                        nw_r = _resolve_neg(norm_weight)
                        wq_r = _resolve_neg(wq)
                        wk_r = _resolve_neg(wk)
                        wv_r = _resolve_neg(wv)
                        outs = orig_shared_nvfp4(
                            x_r,
                            res_r,
                            nw_r,
                            wq_r,
                            wk_r,
                            wv_r,
                            amax_ring=amax_ring,
                            eps=eps,
                            return_y=return_y,
                            use_rht=use_rht,
                            use_bwd_sr=use_bwd_sr,
                            use_delayed_amax=use_delayed_amax,
                            headrooms=headrooms,
                        )
                        if residual is None:
                            return (x, *outs[1:])
                        return outs
                    return orig_shared_nvfp4(
                        x,
                        residual,
                        norm_weight,
                        wq,
                        wk,
                        wv,
                        amax_ring=amax_ring,
                        eps=eps,
                        return_y=return_y,
                        use_rht=use_rht,
                        use_bwd_sr=use_bwd_sr,
                        use_delayed_amax=use_delayed_amax,
                        headrooms=headrooms,
                        **extra_kwargs,
                    )

                _install_global_attr(nv4q, "fused_add_rmsnorm_shared_qkv_nvfp4", _wrapped_shared_qkv_nvfp4, feature_group=fg_s14)

        if (nv4q, "fused_add_rmsnorm_shared_qkv_mxfp8") not in _GLOBAL_ORIGINALS:
            orig_shared_mxfp8 = nv4q.fused_add_rmsnorm_shared_qkv_mxfp8
            is_vanilla_shared_mxfp8 = _is_genuine_fn(
                orig_shared_mxfp8, "fused_add_rmsnorm_shared_qkv_mxfp8", "second_opt/vos/nvfp4_qkv.py"
            )
            if is_vanilla_shared_mxfp8:
                def _wrapped_shared_qkv_mxfp8(
                    x: torch.Tensor,
                    residual: torch.Tensor | None,
                    norm_weight: torch.Tensor,
                    wq: torch.Tensor,
                    wk: torch.Tensor,
                    wv: torch.Tensor,
                    *,
                    eps: float = 1e-6,
                    return_y: bool = False,
                    **extra_kwargs: Any,
                ):
                    if not extra_kwargs and _is_feature_enabled_for_call(fg_s14, norm_weight, wq, wk, wv):
                        x_r = _resolve_neg(x)
                        res_r = _resolve_neg(residual) if residual is not None else None
                        nw_r = _resolve_neg(norm_weight)
                        wq_r = _resolve_neg(wq)
                        wk_r = _resolve_neg(wk)
                        wv_r = _resolve_neg(wv)
                        outs = orig_shared_mxfp8(
                            x_r, res_r, nw_r, wq_r, wk_r, wv_r, eps=eps, return_y=return_y
                        )
                        if residual is None:
                            return (x, *outs[1:])
                        return outs
                    return orig_shared_mxfp8(
                        x, residual, norm_weight, wq, wk, wv, eps=eps, return_y=return_y, **extra_kwargs
                    )

                _install_global_attr(nv4q, "fused_add_rmsnorm_shared_qkv_mxfp8", _wrapped_shared_qkv_mxfp8, feature_group=fg_s14)

        if (nv4q, "fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8") not in _GLOBAL_ORIGINALS:
            orig_asym_nvfp4 = nv4q.fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8
            is_vanilla_asym_nvfp4 = _is_genuine_fn(
                orig_asym_nvfp4, "fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8", "second_opt/vos/nvfp4_qkv.py"
            )
            if is_vanilla_asym_nvfp4:
                has_asym_nvfp4_packed_kv = "use_packed_kv_fwd" in inspect.signature(orig_asym_nvfp4).parameters

                def _wrapped_asym_q_nvfp4_kv_mxfp8(
                    x: torch.Tensor,
                    residual: torch.Tensor | None,
                    norm_weight: torch.Tensor,
                    wq: torch.Tensor,
                    wk: torch.Tensor,
                    wv: torch.Tensor,
                    *,
                    thw: tuple[int, int, int],
                    n_prefix_tokens: int = 0,
                    stride: int = 2,
                    amax_ring: torch.Tensor | None = None,
                    eps: float = 1e-6,
                    use_rht: bool = True,
                    use_bwd_sr: bool = True,
                    use_delayed_amax: bool = True,
                    headrooms: tuple[float, ...] = nv4q.DEFAULT_QKV_HEADROOMS,
                    use_packed_kv_fwd: bool = False,
                    **extra_kwargs: Any,
                ):
                    extra_kw = {"use_packed_kv_fwd": use_packed_kv_fwd} if has_asym_nvfp4_packed_kv else {}
                    if not extra_kwargs and _is_feature_enabled_for_call(fg_s14, norm_weight, wq, wk, wv):
                        x_r = _resolve_neg(x)
                        res_r = _resolve_neg(residual) if residual is not None else None
                        nw_r = _resolve_neg(norm_weight)
                        wq_r = _resolve_neg(wq)
                        wk_r = _resolve_neg(wk)
                        wv_r = _resolve_neg(wv)
                        outs = orig_asym_nvfp4(
                            x_r,
                            res_r,
                            nw_r,
                            wq_r,
                            wk_r,
                            wv_r,
                            thw=thw,
                            n_prefix_tokens=n_prefix_tokens,
                            stride=stride,
                            amax_ring=amax_ring,
                            eps=eps,
                            use_rht=use_rht,
                            use_bwd_sr=use_bwd_sr,
                            use_delayed_amax=use_delayed_amax,
                            headrooms=headrooms,
                            **extra_kw,
                        )
                        if residual is None:
                            return (x, *outs[1:])
                        return outs
                    return orig_asym_nvfp4(
                        x,
                        residual,
                        norm_weight,
                        wq,
                        wk,
                        wv,
                        thw=thw,
                        n_prefix_tokens=n_prefix_tokens,
                        stride=stride,
                        amax_ring=amax_ring,
                        eps=eps,
                        use_rht=use_rht,
                        use_bwd_sr=use_bwd_sr,
                        use_delayed_amax=use_delayed_amax,
                        headrooms=headrooms,
                        **extra_kw,
                        **extra_kwargs,
                    )

                _install_global_attr(nv4q, "fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8", _wrapped_asym_q_nvfp4_kv_mxfp8, feature_group=fg_s14)

        if (nv4q, "fused_add_rmsnorm_asym_kv_qkv_mxfp8") not in _GLOBAL_ORIGINALS:
            orig_asym_mxfp8 = nv4q.fused_add_rmsnorm_asym_kv_qkv_mxfp8
            is_vanilla_asym_mxfp8 = _is_genuine_fn(
                orig_asym_mxfp8, "fused_add_rmsnorm_asym_kv_qkv_mxfp8", "second_opt/vos/nvfp4_qkv.py"
            )
            if is_vanilla_asym_mxfp8:
                has_asym_mxfp8_packed_kv = "use_packed_kv_fwd" in inspect.signature(orig_asym_mxfp8).parameters

                def _wrapped_asym_kv_qkv_mxfp8(
                    x: torch.Tensor,
                    residual: torch.Tensor | None,
                    norm_weight: torch.Tensor,
                    wq: torch.Tensor,
                    wk: torch.Tensor,
                    wv: torch.Tensor,
                    *,
                    thw: tuple[int, int, int],
                    n_prefix_tokens: int = 0,
                    stride: int = 2,
                    eps: float = 1e-6,
                    use_packed_kv_fwd: bool = False,
                    **extra_kwargs: Any,
                ):
                    extra_kw = {"use_packed_kv_fwd": use_packed_kv_fwd} if has_asym_mxfp8_packed_kv else {}
                    if not extra_kwargs and _is_feature_enabled_for_call(fg_s14, norm_weight, wq, wk, wv):
                        x_r = _resolve_neg(x)
                        res_r = _resolve_neg(residual) if residual is not None else None
                        nw_r = _resolve_neg(norm_weight)
                        wq_r = _resolve_neg(wq)
                        wk_r = _resolve_neg(wk)
                        wv_r = _resolve_neg(wv)
                        outs = orig_asym_mxfp8(
                            x_r,
                            res_r,
                            nw_r,
                            wq_r,
                            wk_r,
                            wv_r,
                            thw=thw,
                            n_prefix_tokens=n_prefix_tokens,
                            stride=stride,
                            eps=eps,
                            **extra_kw,
                        )
                        if residual is None:
                            return (x, *outs[1:])
                        return outs
                    return orig_asym_mxfp8(
                        x,
                        residual,
                        norm_weight,
                        wq,
                        wk,
                        wv,
                        thw=thw,
                        n_prefix_tokens=n_prefix_tokens,
                        stride=stride,
                        eps=eps,
                        **extra_kw,
                        **extra_kwargs,
                    )

                _install_global_attr(nv4q, "fused_add_rmsnorm_asym_kv_qkv_mxfp8", _wrapped_asym_kv_qkv_mxfp8, feature_group=fg_s14)

        # Single-contiguous `_fused_add_cat_prefix_bwd` (eliminates duplicate 268.4 MB copy in H0/H4 MLP bwd!)
        if hasattr(nv4q._s14_fused_add_cat_prefix_v1, "_opoverload"):
            if (nv4q, "fused_add_cat_prefix") not in _GLOBAL_ORIGINALS:
                orig_facp = nv4q.fused_add_cat_prefix
                is_vanilla_facp = _is_genuine_fn(
                    orig_facp, "fused_add_cat_prefix", "second_opt/vos/nvfp4_qkv.py"
                )
                if is_vanilla_facp:
                    class _FusedAddCatPrefixSingleContigFn(torch.autograd.Function):
                        @staticmethod
                        def forward(ctx: Any, regs: torch.Tensor, x_tok: torch.Tensor, res_tok: torch.Tensor) -> torch.Tensor:
                            ctx.set_materialize_grads(False)
                            ctx.R = int(regs.shape[1])
                            ctx.dtypes = (regs.dtype, x_tok.dtype, res_tok.dtype)
                            with torch.no_grad():
                                return orig_facp(regs, x_tok, res_tok)

                        @staticmethod
                        def backward(ctx: Any, grad_out: torch.Tensor | None):
                            if grad_out is None:
                                return None, None, None
                            R = ctx.R
                            rdt, xdt, sdt = ctx.dtypes
                            d_reg = None
                            if ctx.needs_input_grad[0]:
                                g_reg = grad_out[:, :R]
                                d_reg = g_reg.to(dtype=rdt) if g_reg.dtype != rdt else g_reg
                            need_x = bool(ctx.needs_input_grad[1])
                            need_s = bool(ctx.needs_input_grad[2])
                            d_x = None
                            d_res = None
                            if need_x or need_s:
                                g_tok = grad_out[:, R:]
                                if need_x and need_s and (g_tok.is_neg() or not g_tok.is_contiguous()):
                                    g_tok = _contig(g_tok)
                                if need_x:
                                    d_x = g_tok.to(dtype=xdt) if g_tok.dtype != xdt else g_tok
                                if need_s:
                                    d_res = g_tok.to(dtype=sdt) if g_tok.dtype != sdt else g_tok
                            return d_reg, d_x, d_res

                    def _wrapped_facp(regs: torch.Tensor, x_tok: torch.Tensor, res_tok: torch.Tensor, *extra_args: Any, **extra_kwargs: Any) -> torch.Tensor:
                        if (
                            extra_args
                            or extra_kwargs
                            or not _is_feature_enabled_for_call(fg_s14, regs)
                            or _is_fake_or_compiling(regs, x_tok, res_tok)
                        ):
                            return orig_facp(regs, x_tok, res_tok, *extra_args, **extra_kwargs)
                        return _FusedAddCatPrefixSingleContigFn.apply(regs, x_tok, res_tok)

                    _install_global_attr(nv4q, "fused_add_cat_prefix", _wrapped_facp, feature_group=fg_s14)

        installed["s14_null_resid_dsum"] = True

    if cfg.enable_gdn2_xpool_salience:
        from second_opt.vos import gdn2

        fg_gdn = "enable_gdn2_xpool_salience"
        if hasattr(gdn2, "_GDN2XPoolFn") and (gdn2, "_GDN2XPoolFn") not in _GLOBAL_ORIGINALS:
            orig_xpool_cls = gdn2._GDN2XPoolFn
            is_vanilla_xpool = (
                isinstance(orig_xpool_cls, type)
                and getattr(orig_xpool_cls, "__module__", "") == gdn2.__name__
                and getattr(orig_xpool_cls, "__name__", "") == "_GDN2XPoolFn"
            )

            class _PatchedGDN2XPoolProxy:
                @staticmethod
                def apply(x_flat: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
                    if not is_vanilla_xpool:
                        return orig_xpool_cls.apply(x_flat, R, T, N)
                    if _is_fake_or_compiling(x_flat):
                        b_sz, _, c_sz = x_flat.shape
                        r_i, t_i, n_i = int(R), int(T), int(N)
                        if b_sz == 0 or n_i <= 0 or t_i <= 0 or c_sz == 0:
                            out_shape = (b_sz, max(0, t_i), c_sz)
                            if x_flat.requires_grad and torch.is_grad_enabled():
                                x_safe = _clone_if_inference(x_flat)
                                assert x_safe is not None
                                return (x_safe[:, :0, :0].sum() * 0.0).reshape(1, 1, 1).expand(out_shape).clone()
                            return torch.zeros(out_shape, device=x_flat.device, dtype=x_flat.dtype)
                        if (
                            _HAS_TRITON
                            and x_flat.is_cuda
                            and x_flat.dtype in _AMP_ELIGIBLE_DTYPES
                            and hasattr(gdn2, "_gdn2_x_pool_fwd_op")
                        ):
                            return gdn2._gdn2_x_pool_fwd_op(x_flat, r_i, t_i, n_i)
                        calc_dt = torch.float64 if x_flat.dtype == torch.float64 else torch.float32
                        return (
                            x_flat[:, r_i : r_i + t_i * n_i, :]
                            .reshape(b_sz, t_i, n_i, c_sz)
                            .to(calc_dt)
                            .mean(dim=2)
                            .to(dtype=x_flat.dtype)
                        )
                    stk = getattr(_TLS_GDN2, "stack", None)
                    top = stk[-1] if stk else None
                    mixer = top.get("mixer", None) if top is not None else None
                    sal_proj = getattr(mixer, "salience_proj", None) if mixer is not None else None
                    sal_w = getattr(sal_proj, "weight", None) if isinstance(sal_proj, nn.Linear) else None
                    if not _is_feature_enabled_for_call(fg_gdn, sal_w, x_flat):
                        return orig_xpool_cls.apply(x_flat, R, T, N)
                    if (
                        top is not None
                        and isinstance(sal_proj, nn.Linear)
                        and x_flat.is_cuda
                        and x_flat.ndim == 3
                        and torch.is_grad_enabled()
                        and x_flat.requires_grad
                        and not _is_fake_or_compiling(x_flat, sal_proj.weight)
                    ):
                        sal_fwd = sal_proj.__dict__.get("forward", None)
                        if (
                            _should_run_patched_module(sal_proj, fg_gdn, "forward", nn.Linear)
                            and getattr(type(sal_proj), "forward", None) is nn.Linear.forward
                            and isinstance(sal_fwd, _BoundPatchedMethod)
                            and sal_fwd._fn is _patched_gdn2_salience_forward
                            and not _has_any_module_hooks(sal_proj)
                        ):
                            out, sal_all = _GDN2XPoolAndSalienceFn.apply(
                                x_flat, sal_proj.weight, sal_proj.bias, int(R), int(T), int(N)
                            )
                            top["entry"] = (
                                weakref.ref(x_flat),
                                _safe_tensor_version(x_flat),
                                weakref.ref(sal_proj.weight),
                                _safe_tensor_version(sal_proj.weight),
                                weakref.ref(sal_proj.bias) if sal_proj.bias is not None else None,
                                _safe_tensor_version(sal_proj.bias) if sal_proj.bias is not None else -2,
                                sal_all,
                            )
                            return out
                    return orig_xpool_cls.apply(x_flat, R, T, N)

            if is_vanilla_xpool:
                _install_global_attr(gdn2, "_GDN2XPoolFn", _PatchedGDN2XPoolProxy, feature_group=fg_gdn)
        installed["gdn2_xpool_salience"] = True

    if cfg.enable_memset_eliminators:
        from second_opt.vos import corr_kernels as ck
        from second_opt.vos import fused_gn_gelu as fgn
        from second_opt.vos import hyena_nd

        fg_mem = "enable_memset_eliminators"
        _get_orig_fgn_convnext_pw(fgn)
        true_orig_hyena_v1 = _get_orig_hyena_v1(hyena_nd)

        # 1. `hyena_fftconv2d_v3_fwd` (`2.22 GB/step` non-diff spectral cache grad memset eliminator)
        if (hyena_nd, "_hyena_fftconv2d_v1_fwd_op") not in _GLOBAL_ORIGINALS:
            orig_hyena_v1 = hyena_nd._hyena_fftconv2d_v1_fwd_op
            hyena_active = [True]

            def _wrapped_hyena_fftconv2d_v1(
                x: torch.Tensor,
                k: torch.Tensor,
                shortcut: torch.Tensor,
                crop_h: int,
                crop_w: int,
                save_cache: bool = True,
                *extra_args: Any,
                **extra_kwargs: Any,
            ) -> Any:
                if (
                    extra_args
                    or extra_kwargs
                    or not hyena_active[0]
                    or not x.is_cuda
                    or not _is_feature_enabled_for_call(fg_mem, shortcut, k)
                    or _is_fake_or_compiling(x, k, shortcut)
                ):
                    return orig_hyena_v1(x, k, shortcut, crop_h, crop_w, save_cache, *extra_args, **extra_kwargs)

                # Respect any pre-installed non-Toeplitz wrapper (including `@functools.wraps(toeplitz_fn)`)!
                if _is_genuine_toeplitz_dispatch(orig_hyena_v1):
                    if getattr(orig_hyena_v1, "_is_hyena_toeplitz", False):
                        toep_mod = (
                            sys.modules.get(getattr(orig_hyena_v1, "__module__", ""))
                            or sys.modules.get("second_opt.vos.sm103_speedups.hyena_tc_fft64_shortconv_sm103")
                            or sys.modules.get("gb300_speedup_lab.loss_corr.hyena_tc_fft64_shortconv_sm103")
                        )
                        toep_chk = getattr(toep_mod, "toep_eligible", None) if toep_mod is not None else None
                        if toep_chk is None or toep_chk(x, k, crop_h, crop_w, shortcut):
                            return orig_hyena_v1(x, k, shortcut, crop_h, crop_w, save_cache)
                    inner = orig_hyena_v1._toep_orig_v1
                    if true_orig_hyena_v1 is None or inner is not true_orig_hyena_v1:
                        return orig_hyena_v1(x, k, shortcut, crop_h, crop_w, save_cache)
                elif true_orig_hyena_v1 is None or orig_hyena_v1 is not true_orig_hyena_v1:
                    return orig_hyena_v1(x, k, shortcut, crop_h, crop_w, save_cache)

                if _can_use_fast_eager(x, k, shortcut):
                    if not _any_requires_grad(x, k, shortcut):
                        if x.numel() == 0:
                            return _enforce_exact_contiguous_nd(x)
                        x_r = _resolve_neg(x)
                        k_r = _resolve_neg(k)
                        s_r = _resolve_neg(shortcut)
                        raw_fwd = getattr(
                            hyena_nd._hyena_fftconv2d_v2_fwd_op, "_init_fn", hyena_nd._hyena_fftconv2d_v2_fwd_op
                        )
                        with torch.no_grad(), torch.cuda.device(x_r.device):
                            y_ng = _call_without_autocast(
                                x_r.device.type, raw_fwd, x_r, k_r, s_r, int(crop_h), int(crop_w), bool(save_cache)
                            )[0]
                            return _enforce_exact_contiguous_nd(y_ng)
                    return _EagerHyenaFFTConv2dZmFn.apply(
                        x, k, shortcut, int(crop_h), int(crop_w), bool(save_cache)
                    )
                return _hyena_fftconv2d_zero_memset_fwd_op(x, k, shortcut, crop_h, crop_w, save_cache)[0]

            _install_global_attr(
                hyena_nd,
                "_hyena_fftconv2d_v1_fwd_op",
                _wrapped_hyena_fftconv2d_v1,
                feature_group=fg_mem,
                active_box=hyena_active,
            )

        # 2. `fused_gn_gelu` (`32` `_dmean/_drstd` memsets/step eliminator in eager; AOT DCE handles compiled!)
        if (fgn, "fused_groupnorm_gelu") not in _GLOBAL_ORIGINALS:
            orig_gn_gelu = fgn.fused_groupnorm_gelu
            is_vanilla_gn_gelu = _is_genuine_fn(orig_gn_gelu, "fused_groupnorm_gelu", "second_opt/vos/fused_gn_gelu.py")

            def _wrapped_fused_gn_gelu(
                x: torch.Tensor,
                weight: torch.Tensor | None,
                bias: torch.Tensor | None,
                *,
                num_groups: int,
                eps: float = 1e-5,
                gelu_approximate: str | None = "none",
            ) -> torch.Tensor:
                if not is_vanilla_gn_gelu or not _is_feature_enabled_for_call(fg_mem, weight, bias) or _is_fake_or_compiling(x, weight, bias):
                    return orig_gn_gelu(
                        x, weight, bias, num_groups=num_groups, eps=eps, gelu_approximate=gelu_approximate
                    )
                out_dt = fgn._resolve_out_dtype(x)
                if not (
                    _HAS_TRITON
                    and x.is_cuda
                    and x.dtype in fgn._DTYPE_TO_CODE
                    and out_dt in fgn._DTYPE_TO_CODE
                    and x.ndim == 4
                    and int(num_groups) > 0
                    and x.shape[1] > 0
                    and x.shape[1] % int(num_groups) == 0
                ):
                    return orig_gn_gelu(
                        x, weight, bias, num_groups=num_groups, eps=eps, gelu_approximate=gelu_approximate
                    )
                code = fgn._DTYPE_TO_CODE[out_dt]
                _validate_fgn_common_4d(x, weight, bias, num_groups, code)
                gmode = fgn._gelu_mode_from_str(gelu_approximate)
                out_cl = _is_strict_channels_last_4d(x)
                G_i = int(num_groups)
                eps_f = float(eps)
                if _can_use_fast_eager(x, weight, bias):
                    if not _any_requires_grad(x, weight, bias):
                        with torch.no_grad():
                            return _fgn_raw_gn_gelu_fwd(x, weight, bias, G_i, eps_f, gmode, code, out_cl)[0][0]
                    return _EagerFGNGNGeluZmFn.apply(x, weight, bias, G_i, eps_f, gmode, code, out_cl)
                return _fgn_gn_gelu_zm_fwd(x, weight, bias, G_i, eps_f, gmode, code, out_cl)[0]

            if is_vanilla_gn_gelu:
                _install_global_attr(fgn, "fused_groupnorm_gelu", _wrapped_fused_gn_gelu, feature_group=fg_mem)

        if (fgn, "fused_groupnorm") not in _GLOBAL_ORIGINALS:
            orig_gn = fgn.fused_groupnorm
            is_vanilla_gn = _is_genuine_fn(orig_gn, "fused_groupnorm", "second_opt/vos/fused_gn_gelu.py")

            def _wrapped_fused_gn(
                x: torch.Tensor,
                weight: torch.Tensor | None,
                bias: torch.Tensor | None,
                *,
                num_groups: int,
                eps: float = 1e-5,
            ) -> torch.Tensor:
                if not is_vanilla_gn or not _is_feature_enabled_for_call(fg_mem, weight, bias) or _is_fake_or_compiling(x, weight, bias):
                    return orig_gn(x, weight, bias, num_groups=num_groups, eps=eps)
                out_dt = fgn._resolve_out_dtype(x)
                if not (
                    _HAS_TRITON
                    and x.is_cuda
                    and x.dtype in fgn._DTYPE_TO_CODE
                    and out_dt in fgn._DTYPE_TO_CODE
                    and x.ndim == 4
                    and int(num_groups) > 0
                    and x.shape[1] > 0
                    and x.shape[1] % int(num_groups) == 0
                ):
                    return orig_gn(x, weight, bias, num_groups=num_groups, eps=eps)
                code = fgn._DTYPE_TO_CODE[out_dt]
                _validate_fgn_common_4d(x, weight, bias, num_groups, code)
                out_cl = _is_strict_channels_last_4d(x)
                G_i = int(num_groups)
                eps_f = float(eps)
                if _can_use_fast_eager(x, weight, bias):
                    if not _any_requires_grad(x, weight, bias):
                        with torch.no_grad():
                            return _fgn_raw_gn_gelu_fwd(x, weight, bias, G_i, eps_f, _GELU_NONE, code, out_cl)[0][0]
                    return _EagerFGNGNGeluZmFn.apply(x, weight, bias, G_i, eps_f, _GELU_NONE, code, out_cl)
                return _fgn_gn_gelu_zm_fwd(x, weight, bias, G_i, eps_f, _GELU_NONE, code, out_cl)[0]

            if is_vanilla_gn:
                _install_global_attr(fgn, "fused_groupnorm", _wrapped_fused_gn, feature_group=fg_mem)

        if (fgn, "fused_ps2_add_gn_gelu") not in _GLOBAL_ORIGINALS:
            orig_ps2 = fgn.fused_ps2_add_gn_gelu
            is_vanilla_ps2 = _is_genuine_fn(orig_ps2, "fused_ps2_add_gn_gelu", "second_opt/vos/fused_gn_gelu.py")

            def _wrapped_ps2_add_gn_gelu(
                up_ps: torch.Tensor,
                skip: torch.Tensor | None,
                weight: torch.Tensor | None,
                bias: torch.Tensor | None,
                *,
                num_groups: int,
                eps: float = 1e-5,
                gelu_approximate: str | None = "none",
            ) -> torch.Tensor:
                if not is_vanilla_ps2 or not _is_feature_enabled_for_call(fg_mem, weight, bias) or _is_fake_or_compiling(up_ps, skip, weight, bias):
                    return orig_ps2(
                        up_ps, skip, weight, bias, num_groups=num_groups, eps=eps, gelu_approximate=gelu_approximate
                    )
                if not (_HAS_TRITON and up_ps.is_cuda):
                    return orig_ps2(
                        up_ps, skip, weight, bias, num_groups=num_groups, eps=eps, gelu_approximate=gelu_approximate
                    )
                has_sk = skip is not None
                if up_ps.ndim != 4 or up_ps.shape[1] <= 0 or (up_ps.shape[1] % 4) != 0:
                    return orig_ps2(
                        up_ps, skip, weight, bias, num_groups=num_groups, eps=eps, gelu_approximate=gelu_approximate
                    )
                if has_sk:
                    assert skip is not None
                    exp_sk = (up_ps.shape[0], up_ps.shape[1] // 4, up_ps.shape[2] * 2, up_ps.shape[3] * 2)
                    if skip.ndim != 4 or tuple(skip.shape) != exp_sk or skip.device != up_ps.device:
                        raise ValueError(
                            f"Expected skip shape {exp_sk} on {up_ps.device}, got {tuple(skip.shape)} on {skip.device}"
                        )
                    if not skip.is_cuda or skip.dtype not in fgn._DTYPE_TO_CODE:
                        return orig_ps2(
                            up_ps, skip, weight, bias, num_groups=num_groups, eps=eps, gelu_approximate=gelu_approximate
                        )
                ref = skip if has_sk else up_ps
                assert ref is not None
                out_dt = fgn._resolve_out_dtype(ref)
                if (
                    int(num_groups) <= 0
                    or (up_ps.shape[1] // 4) % int(num_groups) != 0
                    or up_ps.dtype not in fgn._DTYPE_TO_CODE
                    or out_dt not in fgn._DTYPE_TO_CODE
                ):
                    return orig_ps2(
                        up_ps, skip, weight, bias, num_groups=num_groups, eps=eps, gelu_approximate=gelu_approximate
                    )
                code = fgn._DTYPE_TO_CODE[out_dt]
                _validate_fgn_ps2(up_ps, skip, weight, bias, num_groups, code)
                gmode = fgn._gelu_mode_from_str(gelu_approximate)
                out_cl = _is_strict_channels_last_4d(ref)
                G_i = int(num_groups)
                eps_f = float(eps)
                if _can_use_fast_eager(up_ps, skip, weight, bias):
                    if not _any_requires_grad(up_ps, skip, weight, bias):
                        up_r = _resolve_neg(up_ps)
                        sk_r = _resolve_neg(skip) if skip is not None else None
                        w_r = _resolve_neg(weight) if weight is not None else None
                        b_r = _resolve_neg(bias) if bias is not None else None
                        raw_ps2 = getattr(fgn._fused_ps2_add_gn_gelu_fwd_op, "_init_fn", fgn._fused_ps2_add_gn_gelu_fwd_op)
                        with torch.no_grad(), torch.cuda.device(up_r.device):
                            y_ng = _call_without_autocast(
                                up_r.device.type, raw_ps2, up_r, sk_r, w_r, b_r, G_i, eps_f, gmode, code, out_cl
                            )[0]
                        return _enforce_exact_4d_layout(y_ng, channels_last=out_cl)
                    return _EagerFGNPS2ZmFn.apply(up_ps, skip, weight, bias, G_i, eps_f, gmode, code, out_cl)
                return _fgn_ps2_add_gn_gelu_zm_fwd(
                    up_ps, skip, weight, bias, G_i, eps_f, gmode, code, out_cl
                )[0]

            if is_vanilla_ps2:
                _install_global_attr(fgn, "fused_ps2_add_gn_gelu", _wrapped_ps2_add_gn_gelu, feature_group=fg_mem)

        if (fgn, "fused_add_groupnorm_gelu") not in _GLOBAL_ORIGINALS:
            orig_add_gn = fgn.fused_add_groupnorm_gelu
            is_vanilla_add_gn = _is_genuine_fn(orig_add_gn, "fused_add_groupnorm_gelu", "second_opt/vos/fused_gn_gelu.py")

            def _wrapped_add_gn_gelu(
                a: torch.Tensor,
                b: torch.Tensor,
                weight: torch.Tensor | None,
                bias: torch.Tensor | None,
                *,
                num_groups: int,
                eps: float = 1e-5,
                gelu_approximate: str | None = "none",
            ) -> torch.Tensor:
                if not is_vanilla_add_gn or not _is_feature_enabled_for_call(fg_mem, weight, bias) or _is_fake_or_compiling(a, b, weight, bias):
                    return orig_add_gn(
                        a, b, weight, bias, num_groups=num_groups, eps=eps, gelu_approximate=gelu_approximate
                    )
                out_dt = fgn._resolve_out_dtype(a)
                if not (
                    _HAS_TRITON
                    and a.is_cuda
                    and b.is_cuda
                    and a.device == b.device
                    and a.ndim == 4
                    and a.shape == b.shape
                    and int(num_groups) > 0
                    and a.shape[1] > 0
                    and a.shape[1] % int(num_groups) == 0
                    and a.dtype in fgn._DTYPE_TO_CODE
                    and b.dtype in fgn._DTYPE_TO_CODE
                    and out_dt in fgn._DTYPE_TO_CODE
                ):
                    return orig_add_gn(
                        a, b, weight, bias, num_groups=num_groups, eps=eps, gelu_approximate=gelu_approximate
                    )
                code = fgn._DTYPE_TO_CODE[out_dt]
                _validate_fgn_common_4d(a, weight, bias, num_groups, code)
                gmode = fgn._gelu_mode_from_str(gelu_approximate)
                out_cl = _is_strict_channels_last_4d(a)
                G_i = int(num_groups)
                eps_f = float(eps)
                if _can_use_fast_eager(a, b, weight, bias):
                    if not _any_requires_grad(a, b, weight, bias):
                        a_r = _resolve_neg(a)
                        b_r = _resolve_neg(b)
                        w_r = _resolve_neg(weight) if weight is not None else None
                        bi_r = _resolve_neg(bias) if bias is not None else None
                        raw_add = getattr(fgn._fused_add_gn_gelu_fwd_op, "_init_fn", fgn._fused_add_gn_gelu_fwd_op)
                        with torch.no_grad(), torch.cuda.device(a_r.device):
                            y_ng = _call_without_autocast(
                                a_r.device.type, raw_add, a_r, b_r, w_r, bi_r, G_i, eps_f, gmode, code, out_cl
                            )[0]
                        return _enforce_exact_4d_layout(y_ng, channels_last=out_cl)
                    return _EagerFGNAddZmFn.apply(a, b, weight, bias, G_i, eps_f, gmode, code, out_cl)
                return _fgn_add_gn_gelu_zm_fwd(
                    a, b, weight, bias, G_i, eps_f, gmode, code, out_cl
                )[0]

            if is_vanilla_add_gn:
                _install_global_attr(fgn, "fused_add_groupnorm_gelu", _wrapped_add_gn_gelu, feature_group=fg_mem)

        if (fgn, "fused_dw3x3_gn") not in _GLOBAL_ORIGINALS:
            orig_dw3x3 = fgn.fused_dw3x3_gn
            is_vanilla_dw3x3 = _is_genuine_fn(orig_dw3x3, "fused_dw3x3_gn", "second_opt/vos/fused_gn_gelu.py")

            def _wrapped_dw3x3_gn(
                x: torch.Tensor,
                dw_w: torch.Tensor,
                gn_w: torch.Tensor | None,
                gn_b: torch.Tensor | None,
                *,
                num_groups: int,
                eps: float = 1e-5,
            ) -> torch.Tensor:
                if not is_vanilla_dw3x3 or not _is_feature_enabled_for_call(fg_mem, dw_w, gn_w, gn_b) or _is_fake_or_compiling(x, dw_w, gn_w, gn_b):
                    return orig_dw3x3(x, dw_w, gn_w, gn_b, num_groups=num_groups, eps=eps)
                out_dt = fgn._resolve_out_dtype(x)
                if not (
                    _HAS_TRITON
                    and x.is_cuda
                    and dw_w.is_cuda
                    and x.device == dw_w.device
                    and x.ndim == 4
                    and dw_w.shape == (x.shape[1], 1, 3, 3)
                    and int(num_groups) > 0
                    and x.shape[1] > 0
                    and x.shape[1] % int(num_groups) == 0
                    and x.dtype in fgn._DTYPE_TO_CODE
                    and out_dt in fgn._DTYPE_TO_CODE
                ):
                    return orig_dw3x3(x, dw_w, gn_w, gn_b, num_groups=num_groups, eps=eps)
                code = fgn._DTYPE_TO_CODE[out_dt]
                _validate_fgn_common_4d(x, gn_w, gn_b, num_groups, code)
                out_cl = _is_strict_channels_last_4d(x)
                G_i = int(num_groups)
                eps_f = float(eps)
                if _can_use_fast_eager(x, dw_w, gn_w, gn_b):
                    if not _any_requires_grad(x, dw_w, gn_w, gn_b):
                        x_r = _resolve_neg(x)
                        dw_r = _resolve_neg(dw_w)
                        gw_r = _resolve_neg(gn_w) if gn_w is not None else None
                        gb_r = _resolve_neg(gn_b) if gn_b is not None else None
                        raw_dw = getattr(fgn._fused_dw3x3_gn_fwd_op, "_init_fn", fgn._fused_dw3x3_gn_fwd_op)
                        with torch.no_grad(), torch.cuda.device(x_r.device):
                            y_ng = _call_without_autocast(
                                x_r.device.type, raw_dw, x_r, dw_r, gw_r, gb_r, G_i, eps_f, code, out_cl
                            )[0]
                        return _enforce_exact_4d_layout(y_ng, channels_last=out_cl)
                    return _EagerFGNDW3x3ZmFn.apply(x, dw_w, gn_w, gn_b, G_i, eps_f, code, out_cl)
                return _fgn_dw3x3_gn_zm_fwd(
                    x, dw_w, gn_w, gn_b, G_i, eps_f, code, out_cl
                )[0]

            if is_vanilla_dw3x3:
                _install_global_attr(fgn, "fused_dw3x3_gn", _wrapped_dw3x3_gn, feature_group=fg_mem)

        # 3. `corr_kernels` (`_MFBankFlashQ2Fn`, `_AnchorCV2Q2Fn`) zero-memset unused grad eliminators
        if hasattr(ck, "_MFBankFlashQ2Fn") and (ck, "_MFBankFlashQ2Fn") not in _GLOBAL_ORIGINALS:
            orig_mf_cls = ck._MFBankFlashQ2Fn
            is_vanilla_mf = (
                isinstance(orig_mf_cls, type)
                and issubclass(orig_mf_cls, torch.autograd.Function)
                and getattr(orig_mf_cls, "__module__", "") == ck.__name__
                and getattr(orig_mf_cls, "__name__", "") == "_MFBankFlashQ2Fn"
            )

            class _ZeroMemsetMFBankFlashQ2Fn(torch.autograd.Function):
                @staticmethod
                def forward(ctx: Any, phi_mf, m_mem, tp, tb, wp, wb, sc, zd, fg_thresh: float):
                    ctx.set_materialize_grads(False)
                    outs = ck._mf_bank_q2_fwd_impl(phi_mf, m_mem, tp, tb, wp, wb, sc, zd, fg_thresh)
                    pw_prev, pw_best, f_warp, _s_fg, _s_bg, p_dust, lse2, idx_fg, idx_bg = outs
                    ctx.save_for_backward(phi_mf, m_mem, tp, tb, sc, pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg)
                    ctx.mark_non_differentiable(lse2, idx_fg, idx_bg)
                    return outs

                @staticmethod
                def backward(ctx: Any, dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust, *_unused):
                    if all(g is None for g in (dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust)):
                        return (None,) * 9
                    phi_mf, m_mem, tp, tb, sc, pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg = ctx.saved_tensors
                    B, T, N, C = phi_mf.shape
                    dev = phi_mf.device
                    dpw_p = dpw_prev if dpw_prev is not None else _get_readonly_zeros((B, T, N, 2), dev, torch.float32)
                    dpw_b = dpw_best if dpw_best is not None else _get_readonly_zeros((B, T, N, 2), dev, torch.float32)
                    df_w = df_warp if df_warp is not None else _get_readonly_zeros((B, T, N, C), dev, phi_mf.dtype)
                    ds_f = ds_fg if ds_fg is not None else _get_readonly_zeros((B, T, N, 1), dev, torch.float32)
                    ds_b = ds_bg if ds_bg is not None else _get_readonly_zeros((B, T, N, 1), dev, torch.float32)
                    dp_d = dp_dust if dp_dust is not None else _get_readonly_zeros((B, T, N, 1), dev, torch.float32)
                    d_phi, d_scale, d_zdust = ck._mf_bank_q2_bwd_impl(
                        phi_mf, m_mem, tp, tb, sc,
                        pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg,
                        dpw_p, dpw_b, df_w, ds_f, ds_b, dp_d,
                    )
                    return d_phi, None, None, None, None, None, d_scale, d_zdust, None

            class _PatchedMFBankFlashQ2Proxy:
                @staticmethod
                def apply(phi_mf, m_mem, tp, tb, wp, wb, sc, zd, fg_thresh: float):
                    if not is_vanilla_mf or not _is_feature_enabled_for_call(fg_mem, sc, zd):
                        return orig_mf_cls.apply(phi_mf, m_mem, tp, tb, wp, wb, sc, zd, fg_thresh)
                    if _is_fake_or_compiling(phi_mf, m_mem, sc, zd):
                        if hasattr(ck, "_mf_bank_flash_q2_fwd_v1_op"):
                            with torch.amp.autocast("cuda", enabled=False):
                                outs = ck._mf_bank_flash_q2_fwd_v1_op(
                                    phi_mf, m_mem, tp, tb, wp, wb, sc, zd, fg_thresh
                                )
                            return (*outs[:6], outs[6].detach(), outs[7].detach(), outs[8].detach())
                        return orig_mf_cls.apply(phi_mf, m_mem, tp, tb, wp, wb, sc, zd, fg_thresh)
                    return _ZeroMemsetMFBankFlashQ2Fn.apply(phi_mf, m_mem, tp, tb, wp, wb, sc, zd, fg_thresh)

            if is_vanilla_mf:
                _install_global_attr(ck, "_MFBankFlashQ2Fn", _PatchedMFBankFlashQ2Proxy, feature_group=fg_mem)

        if hasattr(ck, "_AnchorCV2Q2Fn") and (ck, "_AnchorCV2Q2Fn") not in _GLOBAL_ORIGINALS:
            orig_acv_cls = ck._AnchorCV2Q2Fn
            is_vanilla_acv = (
                isinstance(orig_acv_cls, type)
                and issubclass(orig_acv_cls, torch.autograd.Function)
                and getattr(orig_acv_cls, "__module__", "") == ck.__name__
                and getattr(orig_acv_cls, "__name__", "") == "_AnchorCV2Q2Fn"
            )

            class _ZeroMemsetAnchorCV2Q2Fn(torch.autograd.Function):
                @staticmethod
                def forward(
                    ctx: Any,
                    q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
                    has_dustbin: bool, compute_f_warp: bool, use_cycle: bool, compute_lse_col: bool,
                ):
                    ctx.set_materialize_grads(False)
                    outs = ck._acv_q2_fwd_impl(
                        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
                        has_dustbin, compute_f_warp, use_cycle, compute_lse_col,
                    )
                    pw, fw, uraw, ufg_raw, _sfg, _sbg, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx = outs
                    ctx.save_for_backward(
                        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
                        pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
                    )
                    ctx.meta = (has_dustbin, compute_f_warp, use_cycle)
                    ctx.mark_non_differentiable(lse2, lse_fg2, lse_col2, fg_idx, bg_idx)
                    return outs

                @staticmethod
                def backward(ctx: Any, dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc, *_unused):
                    if all(g is None for g in (dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc)):
                        return (None,) * 13
                    (
                        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
                        pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
                    ) = ctx.saved_tensors
                    has_dustbin, compute_f_warp, use_cycle = ctx.meta
                    dev = q.device
                    dpw_t = dpw if dpw is not None else _get_readonly_zeros(tuple(pw.shape), dev, pw.dtype)
                    dfw_t = (
                        dfw
                        if (dfw is not None and compute_f_warp)
                        else (_get_readonly_zeros(tuple(fw.shape), dev, fw.dtype) if compute_f_warp else q.new_empty(0))
                    )
                    duraw_t = duraw if duraw is not None else _get_readonly_zeros(tuple(uraw.shape), dev, uraw.dtype)
                    dufg_t = dufg if dufg is not None else _get_readonly_zeros(tuple(ufg_raw.shape), dev, ufg_raw.dtype)
                    dsfg_t = dsfg if dsfg is not None else _get_readonly_zeros(tuple(pdust.shape), dev, pdust.dtype)
                    dsbg_t = dsbg if dsbg is not None else _get_readonly_zeros(tuple(pdust.shape), dev, pdust.dtype)
                    dpdust_t = dpdust if dpdust is not None else _get_readonly_zeros(tuple(pdust.shape), dev, pdust.dtype)
                    dpcyc_t = dpcyc if dpcyc is not None else _get_readonly_zeros(tuple(pcyc.shape), dev, pcyc.dtype)
                    dq, dk, dz_dust, dscale = ck._acv_q2_bwd_impl(
                        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
                        pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
                        dpw_t, dfw_t, duraw_t, dufg_t, dsfg_t, dsbg_t, dpdust_t, dpcyc_t,
                        has_dustbin, compute_f_warp, use_cycle,
                    )
                    return dq, dk, None, None, None, None, None, (dz_dust if has_dustbin else None), dscale, None, None, None, None

            class _PatchedAnchorCV2Q2Proxy:
                @staticmethod
                def apply(
                    q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
                    has_dustbin: bool, compute_f_warp: bool, use_cycle: bool, compute_lse_col: bool,
                ):
                    if not is_vanilla_acv or not _is_feature_enabled_for_call(fg_mem, z_dust, scale):
                        return orig_acv_cls.apply(
                            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
                            has_dustbin, compute_f_warp, use_cycle, compute_lse_col,
                        )
                    if _is_fake_or_compiling(q, k, z_dust, scale):
                        if hasattr(ck, "_anchor_cv_q2_fwd_v1_op"):
                            with torch.amp.autocast("cuda", enabled=False):
                                outs = ck._anchor_cv_q2_fwd_v1_op(
                                    q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
                                    has_dustbin, compute_f_warp, use_cycle, compute_lse_col,
                                )
                            return (*outs[:8], *(t.detach() for t in outs[8:]))
                        return orig_acv_cls.apply(
                            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
                            has_dustbin, compute_f_warp, use_cycle, compute_lse_col,
                        )
                    return _ZeroMemsetAnchorCV2Q2Fn.apply(
                        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
                        has_dustbin, compute_f_warp, use_cycle, compute_lse_col,
                    )

            if is_vanilla_acv:
                _install_global_attr(ck, "_AnchorCV2Q2Fn", _PatchedAnchorCV2Q2Proxy, feature_group=fg_mem)

        # 4. `_GDN2GluonCoreFn`: add `ctx.set_materialize_grads(False)` so unused `dS_fin` (`8.4 MB` FP32) is None!
        try:
            from second_opt.vos import gdn2_gluon_sm103 as gglu

            if hasattr(gglu, "_GDN2GluonCoreFn") and (gglu, "_GDN2GluonCoreFn") not in _GLOBAL_ORIGINALS:
                orig_gluon_core_cls = gglu._GDN2GluonCoreFn
                is_vanilla_gluon_core = (
                    isinstance(orig_gluon_core_cls, type)
                    and issubclass(orig_gluon_core_cls, torch.autograd.Function)
                    and getattr(orig_gluon_core_cls, "__module__", "") == gglu.__name__
                    and getattr(orig_gluon_core_cls, "__name__", "") == "_GDN2GluonCoreFn"
                )
                if is_vanilla_gluon_core:
                    class _ZeroMemsetGDN2GluonCoreFn(torch.autograd.Function):
                        @staticmethod
                        def forward(ctx: Any, *args: Any):
                            ctx.set_materialize_grads(False)
                            out_4d, S_final = orig_gluon_core_cls.forward(ctx, *args)
                            return out_4d, S_final

                        @staticmethod
                        def backward(ctx: Any, dy_4d: torch.Tensor | None, dS_fin: torch.Tensor | None):
                            if dy_4d is None and dS_fin is None:
                                return (None,) * 20
                            return orig_gluon_core_cls.backward(ctx, dy_4d, dS_fin)

                    class _PatchedGDN2GluonCoreProxy:
                        @staticmethod
                        def apply(*args: Any):
                            if _is_feature_enabled_for_call(fg_mem, *args) and not _is_fake_or_compiling(*args):
                                return _ZeroMemsetGDN2GluonCoreFn.apply(*args)
                            return orig_gluon_core_cls.apply(*args)

                    _install_global_attr(gglu, "_GDN2GluonCoreFn", _PatchedGDN2GluonCoreProxy, feature_group=fg_mem)
        except Exception:
            pass

        # 5. NVFP4 `amax_i32` 16B-aligned step slab (`~30` weight/act 4-byte memsets -> `1`!)
        from second_opt.vos import nvfp4_mlp as nv4m
        from second_opt.vos import nvfp4_qkv as nv4q2

        has_nvfp4_is_weight = "is_weight" in inspect.signature(nv4m._launch_single_load_cuda).parameters

        if (nv4q2, "_exec_nvfp4_single_load_dual") not in _GLOBAL_ORIGINALS:
            orig_qkv_sld = nv4q2._exec_nvfp4_single_load_dual
            is_vanilla_qkv_sld = _is_genuine_fn(
                orig_qkv_sld, "_exec_nvfp4_single_load_dual", "second_opt/vos/nvfp4_qkv.py"
            )

            def _wrapped_qkv_single_load_dual(
                x: torch.Tensor,
                empty: torch.Tensor,
                use_rht: bool,
                use_sr: bool,
                sr_seed: int,
                need_row: bool,
                need_col: bool,
                use_sr_col: bool = False,
                is_weight: bool = False,
            ):
                auto_col_seed = bool(use_sr_col and not use_sr and int(sr_seed) == 0)
                if (
                    is_vanilla_qkv_sld
                    and _in_slab_reset_scope()
                    and _is_feature_enabled_for_call(fg_mem, x)
                    and not _is_fake_or_compiling(x)
                    and nv4q2._use_eager_fastpath(x)
                    and nv4q2._nvfp4_fused_amax_kernel is not None
                    and x.ndim == 2
                    and x.shape[0] > 0
                    and x.shape[1] > 0
                    and (need_row or need_col)
                    and (not need_row or x.shape[1] % 64 == 0)
                    and (not need_col or x.shape[1] % 16 == 0)
                ):
                    eff_seed = nv4q2._next_sr_seed() if auto_col_seed else int(sr_seed)
                    target_dtype = nv4q2._resolve_cuda_compute_dtype(x)
                    xc = _contig(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
                    N_el = xc.shape[0] * xc.shape[1]
                    amax_i32 = _AMAX_SLAB.alloc_zero_i32(xc.device)
                    amax_kw = {"IS_WEIGHT": bool(is_weight)} if has_nvfp4_is_weight else {}
                    n_qkv_amax = min(max(1, nv4q2._ceil_div(N_el, 8192)), 592)
                    with torch.cuda.device(xc.device):
                        _fast_triton_launch(
                            nv4q2._nvfp4_fused_amax_kernel,
                            (n_qkv_amax,),
                            (xc, xc, amax_i32, N_el),
                            {"FUSE_MODE": 0, "BLOCK": 8192, "num_warps": 8, **amax_kw},
                            xc.device,
                        )
                    scale_mult = (2.5 if use_rht else 1.0) / nv4q2.NVFP4_MAX_PRODUCT
                    sld_kw = {"is_weight": bool(is_weight)} if has_nvfp4_is_weight else {}
                    return nv4q2._launch_single_load_cuda(
                        xc, xc, amax_i32, amax_i32, scale_mult, 0,
                        bool(use_rht), bool(use_sr), eff_seed,
                        bool(need_row), bool(need_col), False,
                        is_delayed=False, use_sr_col=bool(use_sr_col),
                        **sld_kw,
                    )
                if has_nvfp4_is_weight:
                    return orig_qkv_sld(x, empty, use_rht, use_sr, sr_seed, need_row, need_col, use_sr_col, is_weight)
                return orig_qkv_sld(x, empty, use_rht, use_sr, sr_seed, need_row, need_col, use_sr_col)

            if is_vanilla_qkv_sld:
                _install_global_attr(nv4q2, "_exec_nvfp4_single_load_dual", _wrapped_qkv_single_load_dual, feature_group=fg_mem)

        mlp_qdas_op = nv4m._nvfp4_quant_dual_auto_sr_v1
        if (
            hasattr(mlp_qdas_op, "_backend_fns")
            and None in mlp_qdas_op._backend_fns
            and id(mlp_qdas_op) not in _GLOBAL_BACKEND_FN_ORIGINALS
        ):
            orig_mlp_backend = mlp_qdas_op._backend_fns[None]
            mlp_init_fn = getattr(mlp_qdas_op, "_init_fn", None)
            is_stock_mlp_backend = (
                _is_stock_custom_op_backend(orig_mlp_backend, mlp_init_fn)
                or _is_genuine_fn(orig_mlp_backend, "_nvfp4_quant_dual_auto_sr_v1", "second_opt/vos/nvfp4_mlp.py")
            )
            if is_stock_mlp_backend:
                @torch._disable_dynamo
                def _wrapped_mlp_quant_dual_auto_sr_backend(
                    x: torch.Tensor,
                    aux: torch.Tensor,
                    act_mode: int,
                    use_rht: bool,
                    use_sr: bool,
                    need_row: bool,
                    need_col: bool,
                    use_sr_col: bool = False,
                    is_weight: bool = False,
                    *extra_args: Any,
                    **extra_kwargs: Any,
                ):
                    if extra_args or extra_kwargs:
                        return orig_mlp_backend(
                            x, aux, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight, *extra_args, **extra_kwargs
                        )
                    if None in mlp_qdas_op._disabled_kernel:
                        if has_nvfp4_is_weight:
                            return mlp_qdas_op._init_fn(x, aux, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight)
                        return mlp_qdas_op._init_fn(x, aux, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col)
                    if (
                        _HAS_TRITON
                        and _in_slab_reset_scope()
                        and _is_feature_enabled_for_call(fg_mem, x)
                        and x.is_cuda
                        and not _is_fake_or_compiling(x, aux)
                        and x.ndim == 2
                        and x.shape[0] > 0
                        and x.shape[1] > 0
                        and (need_row or need_col)
                        and (not need_row or x.shape[1] % 64 == 0)
                        and (not need_col or x.shape[1] % 16 == 0)
                        and (int(act_mode) != 2 or (aux.ndim == 2 and aux.shape == x.shape))
                    ):
                        seed = nv4m._next_sr_seed() if (use_sr or use_sr_col) else 0
                        target_dtype = nv4m._resolve_cuda_compute_dtype(x)
                        xc = _contig(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
                        dac = (
                            _contig(aux.to(dtype=target_dtype) if (int(act_mode) == 2 and aux.dtype != target_dtype) else aux)
                            if int(act_mode) == 2
                            else xc
                        )
                        R_s, C_s = xc.shape
                        N_el = R_s * C_s
                        amax_i32 = _AMAX_SLAB.alloc_zero_i32(xc.device)
                        dev_idx = _resolve_cuda_index(xc.device)
                        n_amax_progs = min(max(1, nv4m._ceil_div(N_el, 8192)), 592)
                        if has_nvfp4_is_weight:
                            amax_key = ("mlp_amax", dev_idx, xc.dtype, dac.dtype, nv4m._ptr_align_mask(xc, dac, amax_i32), nv4m._int_spec_tag(N_el), int(act_mode), bool(is_weight))
                            amax_kw_m = {"FUSE_MODE": int(act_mode), "BLOCK": 8192, "IS_WEIGHT": bool(is_weight), "num_warps": 8}
                        else:
                            amax_key = ("mlp_amax", dev_idx, xc.dtype, dac.dtype, nv4m._ptr_align_mask(xc, dac, amax_i32), nv4m._int_spec_tag(N_el), int(act_mode))
                            amax_kw_m = {"FUSE_MODE": int(act_mode), "BLOCK": 8192, "num_warps": 8}
                        nv4m._fast_triton_launch(
                            nv4m._nvfp4_fused_amax_kernel,
                            amax_key,
                            (n_amax_progs,),
                            (xc, dac, amax_i32, N_el),
                            amax_kw_m,
                            xc.device,
                        )
                        scale_mult = (2.5 if use_rht else 1.0) / nv4m.NVFP4_MAX_PRODUCT
                        sld_kw_m = {"is_weight": bool(is_weight)} if has_nvfp4_is_weight else {}
                        return nv4m._launch_single_load_cuda(
                            xc, dac, amax_i32, amax_i32, scale_mult,
                            int(act_mode), bool(use_rht), bool(use_sr), int(seed),
                            bool(need_row), bool(need_col), False, is_delayed=False, use_sr_col=bool(use_sr_col),
                            **sld_kw_m,
                        )
                    if has_nvfp4_is_weight:
                        return orig_mlp_backend(x, aux, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight)
                    return orig_mlp_backend(x, aux, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col)

                _install_custom_op_backend_fn(
                    mlp_qdas_op,
                    _wrapped_mlp_quant_dual_auto_sr_backend,
                    feature_group=fg_mem,
                )

        # 6. `nvfp4_mlp_gluon_sm103.nvfp4_gluon_gemm_plain`: replace per-call `dummy_i32 = zeros(1)` with RO zero!
        try:
            from second_opt.vos import nvfp4_mlp_gluon_sm103 as nv4g

            if hasattr(nv4g, "nvfp4_gluon_gemm_plain") and (nv4g, "nvfp4_gluon_gemm_plain") not in _GLOBAL_ORIGINALS:
                orig_ggp = nv4g.nvfp4_gluon_gemm_plain
                is_vanilla_ggp = _is_genuine_fn(
                    orig_ggp, "nvfp4_gluon_gemm_plain", "second_opt/vos/nvfp4_mlp_gluon_sm103.py"
                )

                def _wrapped_gluon_gemm_plain(
                    a_row: torch.Tensor,
                    sa_row: torch.Tensor,
                    sa_g: torch.Tensor,
                    b_row: torch.Tensor,
                    sb_row: torch.Tensor,
                    sb_g: torch.Tensor,
                    *,
                    M: int | None = None,
                ) -> torch.Tensor:
                    if not is_vanilla_ggp or not _is_feature_enabled_for_call(fg_mem, a_row, b_row) or not a_row.is_cuda or _is_fake_or_compiling(a_row, b_row):
                        return orig_ggp(a_row, sa_row, sa_g, b_row, sb_row, sb_g, M=M)
                    dev = a_row.device
                    M_pad, K_half = a_row.shape
                    N_out, K_half_b = b_row.shape
                    K_in = K_half * 2
                    assert K_half == K_half_b and N_out % 128 == 0 and K_in % 128 == 0
                    M_eff = M_pad if M is None else int(M)
                    BK, NUM_STAGES = nv4g._select_bk_and_stages(K_in)
                    K_ITERS = K_in // BK
                    out_pad = torch.empty((M_pad, N_out), device=dev, dtype=torch.bfloat16)
                    n_m_tiles = nv4g._ceil_div(M_pad, 128)
                    n_n_tiles = nv4g._ceil_div(N_out, 128)
                    sa_4d = sa_row.view(n_m_tiles, K_in // 64, 32, 16)
                    sb_4d = sb_row.view(n_n_tiles, K_in // 64, 32, 16)
                    lay_fp4, lay_sc, lay_out, lay_q = nv4g._get_nvfp4_layouts(BK, False)
                    dummy_q = torch.empty((128, 32), device=dev, dtype=torch.uint16)
                    dummy_s = torch.empty((128,), device=dev, dtype=torch.uint32)
                    dummy_i32 = _get_readonly_zeros((1,), dev, torch.int32)
                    dummy_f32 = torch.empty((1,), device=dev, dtype=torch.float32)
                    n_ctas = min(n_m_tiles * n_n_tiles, nv4g._get_sm_count(dev))
                    with torch.cuda.device(dev):
                        nv4g._nvfp4_fused_gemm_act_quant_gluon_kernel[(n_ctas,)](
                            nv4g.TensorDescriptor.from_tensor(a_row.view(torch.uint8), [128, BK // 2], lay_fp4),
                            nv4g.TensorDescriptor.from_tensor(b_row.view(torch.uint8), [128, BK // 2], lay_fp4),
                            nv4g.TensorDescriptor.from_tensor(sa_4d, [1, BK // 64, 32, 16], lay_sc),
                            nv4g.TensorDescriptor.from_tensor(sb_4d, [1, BK // 64, 32, 16], lay_sc),
                            sa_g.view(-1), sb_g.view(-1),
                            nv4g.TensorDescriptor.from_tensor(out_pad, [128, 128], lay_out),
                            nv4g.TensorDescriptor.from_tensor(dummy_q, [128, 32], lay_q), dummy_s,
                            nv4g.TensorDescriptor.from_tensor(dummy_q, [128, 32], lay_q), dummy_s,
                            dummy_i32, dummy_i32, dummy_f32,
                            M_eff, M_pad, N_out, n_m_tiles, n_n_tiles, 0, 1.0,
                            K_ITERS=K_ITERS, BK=BK, NUM_STAGES=NUM_STAGES,
                            FUSE_MODE=0, SAVE_HPRE=True, SAVE_HPRE_FP8=False, HPRE_IS_FP8=False,
                            USE_RHT=False, USE_SR=False, USE_SR_COL=False, NEED_ROW=False, NEED_COL=False, TRACK_NEXT_AMAX=False,
                            num_warps=8,
                        )
                    return out_pad.narrow(0, 0, M_eff) if M_eff != M_pad else out_pad

                if is_vanilla_ggp:
                    _install_global_attr(nv4g, "nvfp4_gluon_gemm_plain", _wrapped_gluon_gemm_plain, feature_group=fg_mem)
        except Exception:
            pass

        installed["memset_eliminators"] = True

    return installed


# =============================================================================
# Public Patch / Unpatch API & Offline `ptxas-blackwell` Spill Verifier
# =============================================================================

_SUBMODULE_OWNERS: dict[int, dict[int, weakref.ref[nn.Module]]] = {}
_ROOT_DESCENDANT_MODS: dict[int, dict[int, weakref.ref[nn.Module]]] = {}


@dataclass(frozen=True)
class FusedResidMemsetConfig:
    enable_stem_patch_slice_add: bool = True
    enable_convnext_epilogues: bool = True
    enable_s14_null_resid_dsum: bool = True
    enable_gdn2_xpool_salience: bool = True
    enable_rmsnorm_zero_memset: bool = True
    enable_decoder_epilogues: bool = True
    enable_memset_eliminators: bool = True
    override_foreign_forwards: bool = False


@dataclass
class FusedResidMemsetReport:
    patched_highres_stems: int = 0
    patched_patch_embeds: int = 0
    patched_convnext_blocks: int = 0
    patched_gdn2_salience_projs: int = 0
    patched_rmsnorms: int = 0
    patched_dual_path_s4: int = 0
    patched_sobel_upsamples: int = 0
    global_interceptors: dict[str, bool] = field(default_factory=dict)


def _drain_dead_roots_locked() -> None:
    while _DEAD_ROOT_QUEUE:
        batch: list[tuple[int, list[weakref.ref[nn.Module]]]] = []
        while True:
            try:
                batch.append(_DEAD_ROOT_QUEUE.popleft())
            except IndexError:
                break
        if not batch:
            break
        drop_rids = {rid for rid, _ in batch}
        for rid in drop_rids:
            _PATCHED_MODEL_REFS.pop(rid, None)
            _ROOT_CONFIGS.pop(rid, None)
            _ROOT_DESCENDANT_MODS.pop(rid, None)
            _ALL_LIVE_REPLICA_ROOTS.pop(rid, None)
        for pid in list(_PATCHED_PARAM_OWNERS):
            owners = _PATCHED_PARAM_OWNERS.get(pid)
            if owners is not None:
                owners.difference_update(drop_rids)
                if not owners:
                    _PATCHED_PARAM_OWNERS.pop(pid, None)
        for sid in list(_SUBMODULE_OWNERS):
            smap = _SUBMODULE_OWNERS.get(sid)
            if smap is not None:
                for rid in drop_rids:
                    smap.pop(rid, None)
                for oid in list(smap):
                    if smap[oid]() is None:
                        smap.pop(oid, None)
                if not smap:
                    _SUBMODULE_OWNERS.pop(sid, None)
        live_rep_desc = _live_replica_root_descendant_ids()
        for _rid, sub_refs in batch:
            for sr in sub_refs:
                s = sr()
                if (
                    s is not None
                    and id(s) not in _PATCHED_MODEL_REFS
                    and id(s) not in live_rep_desc
                    and not _prune_live_submodule_owners(id(s), drop_rids)
                ):
                    try:
                        _check_methods_can_unbind(s)
                        _commit_unbind_methods(s, unbind_replicas=False)
                        for uk in _PREV_USER_METHOD_KEYS:
                            s.__dict__.pop(uk, None)
                        s.__dict__.pop("_gb300_5b_is_root", None)
                        s.__dict__.pop("_gb300_5b_root_cfg", None)
                    except Exception:
                        pass
        _cleanup_dead_copy_protocol_instances_locked()
        _restore_unused_globals_locked(strict=False)


def _cleanup_dead_root_id(root_id: int, sub_refs: list[weakref.ref[nn.Module]] | None = None) -> None:
    # Lock-free enqueue inside GC weakref callback (`0` self-deadlock even if GC fires while `_GLOBAL_LOCK` is held!).
    _DEAD_ROOT_QUEUE.append((root_id, list(sub_refs) if sub_refs else []))
    if _GLOBAL_LOCK.acquire(blocking=False):
        try:
            _drain_dead_roots_locked()
        finally:
            _GLOBAL_LOCK.release()


def _register_root_ownership_locked(
    root_mod: nn.Module,
    patched_subs: list[nn.Module],
    params: list[torch.Tensor],
    cfg: FusedResidMemsetConfig,
    *,
    desc_mods: list[nn.Module] | None = None,
) -> dict[str, bool]:
    _drain_dead_roots_locked()
    rid = id(root_mod)
    sub_refs = [weakref.ref(s) for s in patched_subs]
    _PATCHED_MODEL_REFS[rid] = weakref.ref(
        root_mod, lambda _r, _rid=rid, _srs=sub_refs: _cleanup_dead_root_id(_rid, _srs)
    )
    _ROOT_CONFIGS[rid] = cfg
    desc_map: dict[int, weakref.ref[nn.Module]] = {}
    for dm in _iter_modules_by_id(root_mod):
        ou = _unwrap_compiled_mod(dm)
        desc_map[id(dm)] = weakref.ref(dm)
        desc_map[id(ou)] = weakref.ref(ou)
    if desc_mods:
        for dm in desc_mods:
            if dm is not None:
                ou = _unwrap_compiled_mod(dm)
                desc_map[id(dm)] = weakref.ref(dm)
                desc_map[id(ou)] = weakref.ref(ou)
    for s in patched_subs:
        if s is not None:
            ou_s = _unwrap_compiled_mod(s)
            desc_map[id(s)] = weakref.ref(s)
            desc_map[id(ou_s)] = weakref.ref(ou_s)
    _ROOT_DESCENDANT_MODS[rid] = desc_map
    for s in patched_subs:
        sid = id(s)
        smap = _SUBMODULE_OWNERS.get(sid)
        if smap is None:
            smap = {}
            _SUBMODULE_OWNERS[sid] = smap
            weakref.finalize(s, _SUBMODULE_OWNERS.pop, sid, None)
        smap[rid] = weakref.ref(root_mod)
    for p in params:
        pid = id(p)
        pset = _PATCHED_PARAM_OWNERS.get(pid)
        if pset is None:
            pset = set()
            _PATCHED_PARAM_OWNERS[pid] = pset
            weakref.finalize(p, _PATCHED_PARAM_OWNERS.pop, pid, None)
        pset.add(rid)
    res = _install_global_interceptors(cfg)
    _restore_unused_globals_locked(strict=False)
    return res


class _PatchedRootTracker:
    """Cycle-free weakref root tracker restoring ownership & globals across `deepcopy` and `pickle`."""

    __slots__ = ("_root_ref", "_sub_refs", "_desc_refs", "_param_refs", "_cfg")

    def __init__(
        self,
        root_mod: nn.Module,
        patched_subs: list[nn.Module],
        params: list[torch.Tensor],
        cfg: FusedResidMemsetConfig,
        *,
        desc_mods: list[nn.Module] | None = None,
    ) -> None:
        self._root_ref = weakref.ref(root_mod)
        self._sub_refs = [weakref.ref(s) for s in patched_subs]
        all_desc = list(desc_mods) if desc_mods is not None else list(_iter_modules_by_id(root_mod))
        self._desc_refs = [weakref.ref(d) for d in all_desc]
        self._param_refs = [weakref.ref(p) for p in params]
        self._cfg = cfg

    def __getstate__(
        self,
    ) -> tuple[nn.Module | None, list[nn.Module], list[nn.Module], list[torch.Tensor], FusedResidMemsetConfig]:
        return (
            self._root_ref(),
            [s for r in self._sub_refs if (s := r()) is not None],
            [d for r in self._desc_refs if (d := r()) is not None],
            [p for r in self._param_refs if (p := r()) is not None],
            self._cfg,
        )

    def __setstate__(
        self,
        state: tuple[Any, ...],
    ) -> None:
        if len(state) == 5:
            root_mod, subs, desc_mods, params, cfg = state
        else:
            root_mod, subs, params, cfg = state
            desc_mods = list(subs)
        self._root_ref = weakref.ref(root_mod) if root_mod is not None else (lambda: None)  # type: ignore[assignment]
        self._sub_refs = [weakref.ref(s) for s in subs if s is not None]
        self._desc_refs = [weakref.ref(d) for d in desc_mods if d is not None]
        self._param_refs = [weakref.ref(p) for p in params if p is not None]
        self._cfg = cfg
        if root_mod is not None:
            for m_clr in (root_mod, *desc_mods, *subs):
                if m_clr is not None:
                    m_clr.__dict__.pop("_gb300_5b_replica_origin_id", None)
                    m_clr.__dict__.pop("_gb300_5b_replica_cfg", None)
                    _clear_module_bound_method_cycles(m_clr)
            with _GLOBAL_LOCK:
                _register_root_ownership_locked(root_mod, subs, params, cfg, desc_mods=desc_mods)

    def __deepcopy__(self, memo: dict[int, Any]) -> "_PatchedRootTracker":
        t = _PatchedRootTracker.__new__(_PatchedRootTracker)
        memo[id(self)] = t
        root_mod = self._root_ref()
        r_cp = copy.deepcopy(root_mod, memo) if root_mod is not None else None
        s_cp = [copy.deepcopy(s, memo) for r in self._sub_refs if (s := r()) is not None]
        d_cp = [copy.deepcopy(d, memo) for r in self._desc_refs if (d := r()) is not None]
        p_cp = [copy.deepcopy(p, memo) for r in self._param_refs if (p := r()) is not None]
        t.__setstate__((r_cp, s_cp, d_cp, p_cp, self._cfg))
        return t


def _has_foreign_method(
    mod: nn.Module,
    method_name: str,
    expected_cls: type[nn.Module] | None = None,
    *,
    allow_override: bool,
) -> bool:
    if allow_override:
        return False
    return _mod_has_saved_or_class_foreign(mod, method_name, expected_cls)


_RESTORE_STATE_TAG = "__gb300_5b_restore_v7__"
_NO_ORIG_DISPATCH = object()
_CLASS_LIVE_INSTS: dict[type, dict[int, weakref.ref[nn.Module]]] = {}
_COPY_DISPATCH_ORIGINALS: dict[type, Any] = {}
_DEEPCOPY_DISPATCH_ORIGINALS: dict[type, Any] = {}
_COPYREG_ORIGINALS: dict[type, Any] = {}
_DEAD_COPY_INST_QUEUE: deque[tuple[type, int]] = deque()


def _on_copy_inst_gc(cls: type, mid: int) -> None:
    _DEAD_COPY_INST_QUEUE.append((cls, mid))
    if _GLOBAL_LOCK.acquire(blocking=False):
        try:
            _cleanup_dead_copy_protocol_instances_locked()
        finally:
            _GLOBAL_LOCK.release()


def _is_mod_currently_patched(mod: nn.Module | None) -> bool:
    if mod is None:
        return False
    d = mod.__dict__
    return "_gb300_5b_orig_methods" in d or bool(d.get("_gb300_5b_is_root", False)) or bool(d.get("_gb300_5b_patched", False))


def _evict_copy_protocols_for_cls_if_empty_locked(cls: type) -> None:
    imap = _CLASS_LIVE_INSTS.get(cls)
    if imap is not None:
        for mid in list(imap):
            if not _is_mod_currently_patched(imap[mid]()):
                imap.pop(mid, None)
        if imap:
            return
        _CLASS_LIVE_INSTS.pop(cls, None)

    if cls in _COPY_DISPATCH_ORIGINALS:
        orig_cp = _COPY_DISPATCH_ORIGINALS.pop(cls)
        if orig_cp is _NO_ORIG_DISPATCH:
            if copy._copy_dispatch.get(cls) is _dispatch_shallow_copy:
                copy._copy_dispatch.pop(cls, None)
        else:
            if copy._copy_dispatch.get(cls) is _dispatch_shallow_copy:
                copy._copy_dispatch[cls] = orig_cp

    if cls in _DEEPCOPY_DISPATCH_ORIGINALS:
        orig_dcp = _DEEPCOPY_DISPATCH_ORIGINALS.pop(cls)
        if orig_dcp is _NO_ORIG_DISPATCH:
            if copy._deepcopy_dispatch.get(cls) is _dispatch_deep_copy:
                copy._deepcopy_dispatch.pop(cls, None)
        else:
            if copy._deepcopy_dispatch.get(cls) is _dispatch_deep_copy:
                copy._deepcopy_dispatch[cls] = orig_dcp

    if cls in _COPYREG_ORIGINALS:
        orig_cr = _COPYREG_ORIGINALS.pop(cls)
        if copyreg.dispatch_table.get(cls) is _dispatch_copyreg_pickle:
            copyreg.dispatch_table[cls] = orig_cr


def _cleanup_dead_copy_protocol_instances_locked() -> None:
    while _DEAD_COPY_INST_QUEUE:
        try:
            cls, mid = _DEAD_COPY_INST_QUEUE.popleft()
        except IndexError:
            break
        imap = _CLASS_LIVE_INSTS.get(cls)
        if imap is not None:
            r = imap.get(mid)
            if r is None or not _is_mod_currently_patched(r()):
                imap.pop(mid, None)
        _evict_copy_protocols_for_cls_if_empty_locked(cls)
    for cls in list(_CLASS_LIVE_INSTS):
        _evict_copy_protocols_for_cls_if_empty_locked(cls)


def _register_patched_instance_for_copy_protocols_locked(mod: nn.Module) -> None:
    cls = type(mod)
    mid = id(mod)
    imap = _CLASS_LIVE_INSTS.get(cls)
    if imap is None:
        imap = {}
        _CLASS_LIVE_INSTS[cls] = imap
    imap[mid] = weakref.ref(mod, lambda _r, _c=cls, _m=mid: _on_copy_inst_gc(_c, _m))

    if cls not in _COPY_DISPATCH_ORIGINALS:
        prev_cp = copy._copy_dispatch.get(cls, _NO_ORIG_DISPATCH)
        if prev_cp is not _dispatch_shallow_copy:
            _COPY_DISPATCH_ORIGINALS[cls] = prev_cp
            copy._copy_dispatch[cls] = _dispatch_shallow_copy

    if cls not in _DEEPCOPY_DISPATCH_ORIGINALS:
        prev_dcp = copy._deepcopy_dispatch.get(cls, _NO_ORIG_DISPATCH)
        if prev_dcp is not _dispatch_deep_copy:
            _DEEPCOPY_DISPATCH_ORIGINALS[cls] = prev_dcp
            copy._deepcopy_dispatch[cls] = _dispatch_deep_copy

    if cls in copyreg.dispatch_table and cls not in _COPYREG_ORIGINALS:
        prev_cr = copyreg.dispatch_table[cls]
        if prev_cr is not _dispatch_copyreg_pickle:
            _COPYREG_ORIGINALS[cls] = prev_cr
            copyreg.dispatch_table[cls] = _dispatch_copyreg_pickle


def _unregister_patched_instance_for_copy_protocols_locked(mod: nn.Module) -> None:
    cls = type(mod)
    imap = _CLASS_LIVE_INSTS.get(cls)
    if imap is not None:
        imap.pop(id(mod), None)
    _evict_copy_protocols_for_cls_if_empty_locked(cls)


def _clear_module_bound_method_cycles(mod: nn.Module) -> None:
    for v in mod.__dict__.values():
        if isinstance(v, _BoundPatchedMethod) and v.__self__ is mod:
            v._strong_mod = None
    for d_key in ("_gb300_5b_installed_methods", "_gb300_5b_orig_methods"):
        dm = mod.__dict__.get(d_key, None)
        if isinstance(dm, dict):
            for dv in dm.values():
                if isinstance(dv, _BoundPatchedMethod) and dv.__self__ is mod:
                    dv._strong_mod = None


def _apply_state_to_module(y: nn.Module, orig_state: Any, orig_state_setter: Callable[..., Any] | None = None) -> None:
    if orig_state is None:
        return
    if orig_state_setter is not None:
        orig_state_setter(y, orig_state)
        return
    setstate_fn = getattr(y, "__setstate__", None)
    if callable(setstate_fn):
        setstate_fn(orig_state)
        return
    if isinstance(orig_state, tuple) and len(orig_state) == 2:
        d_state, slot_state = orig_state
    else:
        d_state, slot_state = orig_state, None
    if d_state is not None:
        y.__dict__.update(d_state)
    if slot_state is not None:
        for sk, sv in slot_state.items():
            setattr(y, sk, sv)


def _reconstruct_module_from_rv(
    x: nn.Module,
    memo: dict[int, Any] | None,
    func: Callable[..., Any],
    f_args: tuple[Any, ...],
    state: Any = None,
    listiter: Any = None,
    dictiter: Any = None,
    state_setter: Callable[..., Any] | None = None,
) -> Any:
    deep = memo is not None
    if deep and f_args:
        assert memo is not None
        f_args = tuple(copy.deepcopy(a, memo) for a in f_args)
    y = func(*f_args)
    if deep:
        assert memo is not None
        memo[id(x)] = y
    if state is not None:
        if deep:
            assert memo is not None
            state = copy.deepcopy(state, memo)
        if isinstance(y, nn.Module):
            _apply_state_to_module(y, state, state_setter)
        elif state_setter is not None:
            state_setter(y, state)
        else:
            sf = getattr(y, "__setstate__", None)
            if callable(sf):
                sf(state)
            elif isinstance(state, dict):
                y.__dict__.update(state)
    if listiter is not None:
        if deep:
            assert memo is not None
            for item in listiter:
                y.append(copy.deepcopy(item, memo))
        else:
            for item in listiter:
                y.append(item)
    if dictiter is not None:
        if deep:
            assert memo is not None
            for k, v in dictiter:
                y[copy.deepcopy(k, memo)] = copy.deepcopy(v, memo)
        else:
            for k, v in dictiter:
                y[k] = v
    return y


def _raw_shallow_copy_for_cls(cls: type, x: nn.Module) -> Any:
    orig_disp = _COPY_DISPATCH_ORIGINALS.get(cls, _NO_ORIG_DISPATCH)
    if orig_disp is not _NO_ORIG_DISPATCH:
        return orig_disp(x)
    if any("__copy__" in b.__dict__ for b in cls.__mro__ if b is not object):
        cp_desc = inspect.getattr_static(cls, "__copy__")
        if hasattr(cp_desc, "__get__"):
            return cp_desc.__get__(None, cls)(x)
        return cp_desc(x)
    orig_cr = _COPYREG_ORIGINALS.get(cls, _NO_ORIG_DISPATCH)
    if orig_cr is not _NO_ORIG_DISPATCH:
        rv = orig_cr(x)
    elif cls in copyreg.dispatch_table and copyreg.dispatch_table[cls] is not _dispatch_copyreg_pickle:
        rv = copyreg.dispatch_table[cls](x)
    else:
        orig_map = x.__dict__.get("_gb300_5b_orig_methods", None)
        if isinstance(orig_map, dict):
            prev_rex = orig_map.get("__reduce_ex__", None)
            rv = prev_rex(4) if callable(prev_rex) else cls.__reduce_ex__(x, 4)
        else:
            rv = x.__reduce_ex__(4)
    if isinstance(rv, str):
        return x
    return _reconstruct_module_from_rv(x, None, *tuple(rv))


def _postprocess_shallow_copy(src_mod: nn.Module, y: nn.Module) -> None:
    for attr_d in (
        "_modules",
        "_parameters",
        "_buffers",
        "_forward_hooks",
        "_forward_pre_hooks",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
    ):
        if attr_d in y.__dict__ and y.__dict__[attr_d] is src_mod.__dict__.get(attr_d):
            y.__dict__[attr_d] = dict(y.__dict__[attr_d])
    if (
        "_non_persistent_buffers_set" in y.__dict__
        and y.__dict__["_non_persistent_buffers_set"] is src_mod.__dict__.get("_non_persistent_buffers_set")
    ):
        y.__dict__["_non_persistent_buffers_set"] = set(y.__dict__["_non_persistent_buffers_set"])

    orig_map = y.__dict__.get("_gb300_5b_orig_methods", None)
    if isinstance(orig_map, dict):
        y.__dict__["_gb300_5b_orig_methods"] = {
            mk: _rebind_callable_to_replica(mv, src_mod, y) for mk, mv in orig_map.items()
        }

    # Rebind ONLY `src_mod`'s own installed methods, NEVER user callbacks like `r.run_child = r.child.forward` (`#1919-3a`)!
    src_inst = src_mod.__dict__.get("_gb300_5b_installed_methods", None)
    if isinstance(src_inst, dict):
        new_inst: dict[str, Any] = {}
        for mk, mv in src_inst.items():
            if isinstance(mv, _BoundPatchedMethod):
                reb = _BoundPatchedMethod(
                    mv._fn,
                    y,
                    sig=mv._sig,
                    strong_mod=None,
                    token=mv._token,
                    method_name=mv._method_name or mk,
                    prev_orig=_rebind_callable_to_replica(mv._prev_orig, src_mod, y),
                )
                new_inst[mk] = reb
                cur_y_v = y.__dict__.get(mk, None)
                if cur_y_v is mv or (
                    isinstance(cur_y_v, _BoundPatchedMethod)
                    and cur_y_v.__self__ is src_mod
                    and cur_y_v._token == mv._token
                ):
                    y.__dict__[mk] = reb
            else:
                new_inst[mk] = mv
        y.__dict__["_gb300_5b_installed_methods"] = new_inst

    _clear_module_bound_method_cycles(y)

    with _GLOBAL_LOCK:
        _register_patched_instance_for_copy_protocols_locked(y)
        if y.__dict__.get("_gb300_5b_is_root", False):
            y.__dict__.pop("_gb300_5b_replica_origin_id", None)
            y.__dict__.pop("_gb300_5b_replica_cfg", None)
            rcfg = (
                y.__dict__.get("_gb300_5b_root_cfg", None)
                or src_mod.__dict__.get("_gb300_5b_replica_cfg", None)
                or FusedResidMemsetConfig()
            )
            y.__dict__["_gb300_5b_root_cfg"] = rcfg
            y.__dict__["_gb300_5b_patched"] = True
            desc_mods = list(_iter_modules_by_id(y))
            subs = [s for s in desc_mods if "_gb300_5b_orig_methods" in s.__dict__]
            params = list(_iter_parameters_by_id(y))
            y.__dict__["_gb300_5b_tracker"] = _PatchedRootTracker(y, subs, params, rcfg, desc_mods=desc_mods)
            _register_root_ownership_locked(y, subs, params, rcfg, desc_mods=desc_mods)
        else:
            y.__dict__.pop("_gb300_5b_replica_origin_id", None)
            sub_ent = _resolve_direct_submodule_entry(src_mod)
            if sub_ent is not None:
                y.__dict__["_gb300_5b_replica_cfg"] = sub_ent[1]
            elif "_gb300_5b_replica_cfg" in src_mod.__dict__:
                y.__dict__["_gb300_5b_replica_cfg"] = src_mod.__dict__["_gb300_5b_replica_cfg"]


def _dispatch_shallow_copy(x: Any) -> Any:
    cls = type(x)
    if not isinstance(x, nn.Module) or not _is_mod_currently_patched(x):
        return _raw_shallow_copy_for_cls(cls, x)
    y = _raw_shallow_copy_for_cls(cls, x)
    if y is x or not isinstance(y, nn.Module):
        return y
    _postprocess_shallow_copy(x, y)
    return y


def _snapshot_nonroot_effective_cfg(mod: nn.Module) -> Any:
    rep_c = mod.__dict__.get("_gb300_5b_replica_cfg", None)
    if rep_c is not None:
        return rep_c
    sub_ent = _resolve_direct_submodule_entry(mod)
    return sub_ent[1] if sub_ent is not None else None


@contextmanager
def _temporarily_strip_internal_5b_attrs_locked(mod: nn.Module) -> Iterator[dict[str, Any]]:
    d = mod.__dict__
    saved_entries: dict[str, Any] = {}
    inst = d.get("_gb300_5b_installed_methods", None)
    if isinstance(inst, dict):
        for mk, mv in inst.items():
            if mk in d and d[mk] is mv:
                saved_entries[mk] = d.pop(mk)
    for meta_k in (
        "_gb300_5b_tracker",
        "_gb300_5b_installed_methods",
        "_gb300_5b_orig_methods",
        "_gb300_5b_is_root",
        "_gb300_5b_root_cfg",
        "_gb300_5b_patched",
        "_gb300_5b_report",
        "_gb300_5b_replica_cfg",
        "_gb300_5b_replica_origin_id",
    ):
        if meta_k in d:
            saved_entries[meta_k] = d.pop(meta_k)
    try:
        yield saved_entries
    finally:
        d.update(saved_entries)


def _extract_patch_meta_locked(mod: nn.Module, *, for_pickle: bool, proto: int = 4) -> tuple[Any, ...]:
    d = mod.__dict__
    is_root = bool(d.get("_gb300_5b_is_root", False))
    is_patched = bool(d.get("_gb300_5b_patched", False))
    root_cfg = d.get("_gb300_5b_root_cfg", None)
    if is_root and root_cfg is None:
        root_cfg = d.get("_gb300_5b_replica_cfg", None) or FusedResidMemsetConfig()
    report = d.get("_gb300_5b_report", None)
    sub_cfg = None if is_root else _snapshot_nonroot_effective_cfg(mod)

    raw_orig = d.get("_gb300_5b_orig_methods", {})
    orig_methods: dict[str, Any] = {}
    if isinstance(raw_orig, dict):
        for mk, mv in raw_orig.items():
            val = mv
            if for_pickle and mk == "__reduce_ex__" and val is not None:
                try:
                    pickle.dumps(val, protocol=proto)
                except Exception:
                    val = None
            orig_methods[mk] = val

    raw_inst = d.get("_gb300_5b_installed_methods", {})
    inst_specs: list[tuple[str, Any, Any, int, str, Any, bool]] = []
    if isinstance(raw_inst, dict):
        for mk, mv in raw_inst.items():
            if isinstance(mv, _BoundPatchedMethod):
                po = mv._prev_orig
                if for_pickle and mk == "__reduce_ex__" and po is not None:
                    try:
                        pickle.dumps(po, protocol=proto)
                    except Exception:
                        po = None
                inst_specs.append(
                    (mk, mv._fn, mv._sig, mv._token, mv._method_name or mk, po, d.get(mk) is mv)
                )

    if is_root and for_pickle:
        # Include child modules & params in `patch_meta` so `ListItemsSeq` (`APPENDS` after `BUILD`) registers 100% of children!
        all_desc = [m for m in _iter_modules_by_id(mod) if m is not mod]
        trk = d.get("_gb300_5b_tracker", None)
        for dr in getattr(trk, "_desc_refs", ()):
            dm = dr()
            if dm is not None and dm is not mod and all(dm is not c for c in all_desc):
                all_desc.append(dm)
        all_subs = [s for s in all_desc if "_gb300_5b_orig_methods" in s.__dict__]
        for sr in getattr(trk, "_sub_refs", ()):
            sm_o = sr()
            if sm_o is not None and sm_o is not mod and all(sm_o is not c for c in all_subs):
                all_subs.append(sm_o)
        all_params = list(_iter_parameters_by_id(mod))
    else:
        all_desc = []
        all_subs = []
        all_params = []

    return (
        is_root,
        is_patched,
        root_cfg,
        report,
        sub_cfg,
        orig_methods,
        inst_specs,
        all_subs,
        all_desc,
        all_params,
    )


def _apply_restored_patch_meta(
    y: nn.Module,
    patch_meta: tuple[Any, ...],
    *,
    memo: dict[int, Any] | None = None,
) -> None:
    (
        is_root,
        is_patched,
        root_cfg,
        report,
        sub_cfg,
        orig_methods,
        inst_specs,
        extra_subs,
        extra_desc,
        extra_params,
    ) = patch_meta

    deep = memo is not None
    if deep:
        assert memo is not None
        orig_methods_y = {
            mk: (copy.deepcopy(mv, memo) if mv is not None else None) for mk, mv in orig_methods.items()
        }
        report_y = copy.deepcopy(report, memo) if report is not None else None
    else:
        orig_methods_y = dict(orig_methods)
        report_y = report

    y.__dict__["_gb300_5b_orig_methods"] = orig_methods_y
    new_inst: dict[str, Any] = {}
    for mk, fn, sig, token, mname, po, was_active_attr in inst_specs:
        po_y = copy.deepcopy(po, memo) if (deep and po is not None) else po  # type: ignore[arg-type]
        bm = _BoundPatchedMethod(
            fn,
            y,
            sig=sig,
            strong_mod=None,
            token=int(token),
            method_name=str(mname),
            prev_orig=po_y,
        )
        new_inst[mk] = bm
        if was_active_attr:
            y.__dict__[mk] = bm
    y.__dict__["_gb300_5b_installed_methods"] = new_inst

    _clear_module_bound_method_cycles(y)

    with _GLOBAL_LOCK:
        _register_patched_instance_for_copy_protocols_locked(y)
        if is_root:
            y.__dict__.pop("_gb300_5b_replica_origin_id", None)
            y.__dict__.pop("_gb300_5b_replica_cfg", None)
            eff_rcfg = root_cfg if root_cfg is not None else FusedResidMemsetConfig()
            y.__dict__["_gb300_5b_is_root"] = True
            y.__dict__["_gb300_5b_root_cfg"] = eff_rcfg
            if is_patched:
                y.__dict__["_gb300_5b_patched"] = True
            if report_y is not None:
                y.__dict__["_gb300_5b_report"] = report_y

            desc_mods = list(_iter_modules_by_id(y))
            for ed in extra_desc:
                if ed is not None and all(ed is not c for c in desc_mods):
                    desc_mods.append(ed)
            subs = [s for s in desc_mods if "_gb300_5b_orig_methods" in s.__dict__]
            for es in extra_subs:
                if es is not None and all(es is not c for c in subs):
                    subs.append(es)
            if "_gb300_5b_orig_methods" in y.__dict__ and all(y is not c for c in subs):
                subs.append(y)
            params = list(_iter_parameters_by_id(y))
            for ep in extra_params:
                if ep is not None and all(ep is not c for c in params):
                    params.append(ep)
            for dm in (*desc_mods, *subs):
                if dm is not None:
                    dm.__dict__.pop("_gb300_5b_replica_origin_id", None)
                    dm.__dict__.pop("_gb300_5b_replica_cfg", None)
                    _clear_module_bound_method_cycles(dm)
            y.__dict__["_gb300_5b_tracker"] = _PatchedRootTracker(y, subs, params, eff_rcfg, desc_mods=desc_mods)
            _register_root_ownership_locked(y, subs, params, eff_rcfg, desc_mods=desc_mods)
        else:
            y.__dict__.pop("_gb300_5b_replica_origin_id", None)
            if id(y) not in _SUBMODULE_OWNERS and sub_cfg is not None:
                y.__dict__["_gb300_5b_replica_cfg"] = sub_cfg
            elif id(y) in _SUBMODULE_OWNERS:
                y.__dict__.pop("_gb300_5b_replica_cfg", None)


def _dispatch_deep_copy(x: Any, memo: dict[int, Any]) -> Any:
    cls = type(x)
    orig_dcp = _DEEPCOPY_DISPATCH_ORIGINALS.get(cls, _NO_ORIG_DISPATCH)
    if not isinstance(x, nn.Module) or not _is_mod_currently_patched(x):
        if orig_dcp is not _NO_ORIG_DISPATCH:
            return orig_dcp(x, memo)
        dcp_fn = getattr(x, "__deepcopy__", None)
        if dcp_fn is not None:
            return dcp_fn(memo)
        orig_cr = _COPYREG_ORIGINALS.get(cls, _NO_ORIG_DISPATCH)
        rv = orig_cr(x) if orig_cr is not _NO_ORIG_DISPATCH else x.__reduce_ex__(4)
        return x if isinstance(rv, str) else _reconstruct_module_from_rv(x, memo, *tuple(rv))

    with _GLOBAL_LOCK:
        patch_meta = _extract_patch_meta_locked(x, for_pickle=False)
        orig_map = x.__dict__.get("_gb300_5b_orig_methods", None)
        prev_rex = orig_map.get("__reduce_ex__", None) if isinstance(orig_map, dict) else None
        with _temporarily_strip_internal_5b_attrs_locked(x):
            if orig_dcp is not _NO_ORIG_DISPATCH:
                y = orig_dcp(x, memo)
            elif getattr(x, "__deepcopy__", None) is not None:
                y = getattr(x, "__deepcopy__")(memo)
            else:
                orig_cr = _COPYREG_ORIGINALS.get(cls, _NO_ORIG_DISPATCH)
                if orig_cr is not _NO_ORIG_DISPATCH:
                    rv = orig_cr(x)
                elif cls in copyreg.dispatch_table and copyreg.dispatch_table[cls] is not _dispatch_copyreg_pickle:
                    rv = copyreg.dispatch_table[cls](x)
                elif callable(prev_rex):
                    rv = prev_rex(4)
                else:
                    rv = cls.__reduce_ex__(x, 4)
                if isinstance(rv, str):
                    return x
                rv_t = tuple(rv)
                if len(rv_t) > 2 and rv_t[2] is x.__dict__:
                    rv_t = (rv_t[0], rv_t[1], dict(x.__dict__), *rv_t[3:])
                elif len(rv_t) > 2 and isinstance(rv_t[2], tuple) and len(rv_t[2]) == 2 and rv_t[2][0] is x.__dict__:
                    rv_t = (rv_t[0], rv_t[1], (dict(x.__dict__), rv_t[2][1]), *rv_t[3:])
                y = _reconstruct_module_from_rv(x, memo, *rv_t)

    if y is x or not isinstance(y, nn.Module):
        return y
    _apply_restored_patch_meta(y, patch_meta, memo=memo)
    return y


def _pickle_state_setter_v7(y: nn.Module, state: Any) -> None:
    if isinstance(state, tuple) and len(state) == 5 and state[0] == _RESTORE_STATE_TAG:
        _, has_orig_state, orig_state, orig_state_setter, patch_meta = state
    else:
        _apply_state_to_module(y, state, None)
        return
    # Apply `orig_state` FIRST so any exception in user `__setstate__` aborts BEFORE root registration (`0` leaks `#1919-4b`)!
    if has_orig_state and orig_state is not None:
        _apply_state_to_module(y, orig_state, orig_state_setter)
    if isinstance(y, nn.Module):
        _apply_restored_patch_meta(y, patch_meta, memo=None)


def _dispatch_copyreg_pickle(self: Any) -> Any:
    cls = type(self)
    orig_cr = _COPYREG_ORIGINALS.get(cls, _NO_ORIG_DISPATCH)
    if not isinstance(self, nn.Module) or not _is_mod_currently_patched(self):
        if orig_cr is not _NO_ORIG_DISPATCH:
            return orig_cr(self)
        return cls.__reduce_ex__(self, 4)
    return _patched_module_reduce_ex(self, 4)


def _patched_module_reduce_ex(self: nn.Module, proto: int = 4) -> Any:
    cls = type(self)
    with _GLOBAL_LOCK:
        if not _is_mod_currently_patched(self):
            orig_cr = _COPYREG_ORIGINALS.get(cls, _NO_ORIG_DISPATCH)
            if orig_cr is not _NO_ORIG_DISPATCH:
                return orig_cr(self)
            return cls.__reduce_ex__(self, proto)
        patch_meta = _extract_patch_meta_locked(self, for_pickle=True, proto=proto)
        orig_map = self.__dict__.get("_gb300_5b_orig_methods", None)
        prev_rex = orig_map.get("__reduce_ex__", None) if isinstance(orig_map, dict) else None
        orig_cr = _COPYREG_ORIGINALS.get(cls, _NO_ORIG_DISPATCH)
        with _temporarily_strip_internal_5b_attrs_locked(self):
            if orig_cr is not _NO_ORIG_DISPATCH:
                rv = orig_cr(self)
            elif cls in copyreg.dispatch_table and copyreg.dispatch_table[cls] is not _dispatch_copyreg_pickle:
                rv = copyreg.dispatch_table[cls](self)
            elif callable(prev_rex):
                rv = prev_rex(proto)
            else:
                rv = cls.__reduce_ex__(self, proto)
            if isinstance(rv, str):
                return rv
            rv_t = tuple(rv)
            func = rv_t[0]
            f_args = rv_t[1]
            has_orig_state = len(rv_t) > 2
            orig_state = rv_t[2] if len(rv_t) > 2 else None
            if orig_state is self.__dict__:
                orig_state = dict(self.__dict__)
            elif isinstance(orig_state, tuple) and len(orig_state) == 2 and orig_state[0] is self.__dict__:
                orig_state = (dict(self.__dict__), orig_state[1])
            listitems = rv_t[3] if len(rv_t) > 3 else None
            dictitems = rv_t[4] if len(rv_t) > 4 else None
            orig_state_setter = rv_t[5] if len(rv_t) > 5 else None

    wrapped_state = (_RESTORE_STATE_TAG, has_orig_state, orig_state, orig_state_setter, patch_meta)
    return (func, f_args, wrapped_state, listitems, dictitems, _pickle_state_setter_v7)


def _bind_method_reversibly(mod: nn.Module, method_name: str, fn: Callable[..., Any]) -> None:
    saved: dict[str, Any] = mod.__dict__.setdefault("_gb300_5b_orig_methods", {})
    installed: dict[str, Any] = mod.__dict__.setdefault("_gb300_5b_installed_methods", {})
    cur = mod.__dict__.get(method_name, None)
    if _is_our_installed_bound_method(mod, method_name, cur) and cur._fn is fn and method_name in saved:
        installed[method_name] = cur
    else:
        if method_name not in saved or not _is_our_installed_bound_method(mod, method_name, cur):
            saved[method_name] = cur
        prev_for_bm = saved.get(method_name, None)
        orig_unbound = getattr(type(mod), method_name, None)
        sig = _make_bound_signature(orig_unbound) if callable(orig_unbound) else _make_bound_signature(fn)
        bound_m = _BoundPatchedMethod(
            fn,
            mod,
            sig=sig,
            strong_mod=None,
            method_name=method_name,
            prev_orig=prev_for_bm,
        )
        setattr(mod, method_name, bound_m)
        installed[method_name] = bound_m
    _register_patched_instance_for_copy_protocols_locked(mod)
    if method_name not in ("_replicate_for_data_parallel", "__reduce_ex__"):
        cur_rep = mod.__dict__.get("_replicate_for_data_parallel", None)
        if not (
            _is_our_installed_bound_method(mod, "_replicate_for_data_parallel", cur_rep)
            and cur_rep._fn is _patched_replicate_for_data_parallel
        ):
            _bind_method_reversibly(mod, "_replicate_for_data_parallel", _patched_replicate_for_data_parallel)
        cur_rex = mod.__dict__.get("__reduce_ex__", None)
        if not (
            _is_our_installed_bound_method(mod, "__reduce_ex__", cur_rex)
            and cur_rex._fn is _patched_module_reduce_ex
        ):
            _bind_method_reversibly(mod, "__reduce_ex__", _patched_module_reduce_ex)


def _check_methods_can_unbind(mod: nn.Module) -> None:
    saved: dict[str, Any] | None = mod.__dict__.get("_gb300_5b_orig_methods", None)
    if not saved:
        return
    installed: dict[str, Any] = mod.__dict__.get("_gb300_5b_installed_methods", {})
    for method_name in saved:
        exp_m = installed.get(method_name)
        cur_m = mod.__dict__.get(method_name)
        same_bound = cur_m is exp_m or (
            isinstance(cur_m, _BoundPatchedMethod)
            and isinstance(exp_m, _BoundPatchedMethod)
            and cur_m._token == exp_m._token
            and cur_m._fn is exp_m._fn
            and cur_m.__self__ is mod
        )
        if exp_m is not None and not same_bound:
            raise RuntimeError(
                f"Cannot unpatch {type(mod).__name__}.{method_name}: re-patched by another wrapper after Priority 5b"
            )


def _clear_replica_attrs(rep: nn.Module) -> None:
    for uk in _PREV_USER_METHOD_KEYS:
        rep.__dict__.pop(uk, None)
    rep.__dict__.pop("_gb300_5b_patched", None)
    rep.__dict__.pop("_gb300_5b_report", None)
    rep.__dict__.pop("_gb300_5b_tracker", None)
    rep.__dict__.pop("_gb300_5b_is_root", None)
    rep.__dict__.pop("_gb300_5b_root_cfg", None)
    rep.__dict__.pop("_gb300_5b_replica_cfg", None)
    rep.__dict__.pop("_gb300_5b_replica_origin_id", None)


def _live_replica_root_descendant_ids(exclude_root_ids: set[int] | None = None) -> set[int]:
    excl = exclude_root_ids or set()
    ids: set[int] = set()
    for rrid in list(_ALL_LIVE_REPLICA_ROOTS):
        if rrid in excl:
            continue
        rref = _ALL_LIVE_REPLICA_ROOTS.get(rrid)
        ro = rref() if rref is not None else None
        if ro is None or ("_gb300_5b_patched" not in ro.__dict__ and "_gb300_5b_is_root" not in ro.__dict__):
            _ALL_LIVE_REPLICA_ROOTS.pop(rrid, None)
            continue
        orig_id = ro.__dict__.get("_gb300_5b_replica_origin_id", None)
        if orig_id is not None and int(orig_id) in excl:
            continue
        for dm in _iter_modules_by_id(ro):
            ids.add(id(dm))
    return ids


def _commit_unbind_methods(mod: nn.Module, *, unbind_replicas: bool = True) -> None:
    saved: dict[str, Any] | None = mod.__dict__.pop("_gb300_5b_orig_methods", None)
    mod.__dict__.pop("_gb300_5b_installed_methods", None)
    if saved:
        for method_name, prev in saved.items():
            if prev is None:
                mod.__dict__.pop(method_name, None)
            else:
                setattr(mod, method_name, prev)
    _unregister_patched_instance_for_copy_protocols_locked(mod)
    if not unbind_replicas:
        return
    rep_refs = _REPLICA_REFS_BY_MOD.pop(id(mod), None)
    if rep_refs:
        for rr in rep_refs:
            rep = rr()
            if rep is None or id(rep) in _PATCHED_MODEL_REFS or _prune_live_submodule_owners(id(rep), set()):
                continue
            was_root_rep = "_gb300_5b_patched" in rep.__dict__ or "_gb300_5b_is_root" in rep.__dict__
            if not was_root_rep and id(rep) in _live_replica_root_descendant_ids():
                continue
            _ALL_LIVE_REPLICA_ROOTS.pop(id(rep), None)
            try:
                _check_methods_can_unbind(rep)
            except RuntimeError:
                continue
            _commit_unbind_methods(rep)
            _clear_replica_attrs(rep)
            if was_root_rep:
                live_rep_desc = _live_replica_root_descendant_ids()
                for sub_rep in _iter_modules_by_id(rep):
                    if (
                        sub_rep is not rep
                        and id(sub_rep) not in live_rep_desc
                        and id(sub_rep) not in _PATCHED_MODEL_REFS
                        and not _prune_live_submodule_owners(id(sub_rep), set())
                    ):
                        try:
                            _check_methods_can_unbind(sub_rep)
                        except RuntimeError:
                            continue
                        _commit_unbind_methods(sub_rep)
                        _clear_replica_attrs(sub_rep)


def _prune_live_submodule_owners(sid: int, drop_ids: set[int]) -> bool:
    """Remove `drop_ids` + dead weakrefs from `_SUBMODULE_OWNERS[sid]`; return True iff live owners remain."""
    smap = _SUBMODULE_OWNERS.get(sid)
    if not smap:
        _SUBMODULE_OWNERS.pop(sid, None)
        return False
    for oid in list(smap):
        if oid in drop_ids or smap[oid]() is None:
            smap.pop(oid, None)
    if not smap:
        _SUBMODULE_OWNERS.pop(sid, None)
        return False
    return True


def _clone_mod_dict_for_rollback(m: nn.Module) -> dict[str, Any]:
    d = dict(m.__dict__)
    for k in ("_gb300_5b_orig_methods", "_gb300_5b_installed_methods"):
        if isinstance(d.get(k), dict):
            d[k] = dict(d[k])
    return d


def _snapshot_global_tables_locked() -> dict[str, Any]:
    return {
        "globals_orig": dict(_GLOBAL_ORIGINALS),
        "globals_inst": dict(_GLOBAL_INSTALLED),
        "globals_dis": {k: (v, list(v)) for k, v in _GLOBAL_DISARMERS.items()},
        "globals_fg": dict(_GLOBAL_FEATURE_GROUP),
        "bfn_orig": dict(_GLOBAL_BACKEND_FN_ORIGINALS),
        "bfn_inst": dict(_GLOBAL_BACKEND_FN_INSTALLED),
        "bfn_fg": dict(_GLOBAL_BACKEND_FN_GROUP),
        "model_refs": dict(_PATCHED_MODEL_REFS),
        "root_cfgs": dict(_ROOT_CONFIGS),
        "root_desc": {k: dict(v) for k, v in _ROOT_DESCENDANT_MODS.items()},
        "sub_owners": {k: dict(v) for k, v in _SUBMODULE_OWNERS.items()},
        "param_owners": {k: set(v) for k, v in _PATCHED_PARAM_OWNERS.items()},
        "replica_refs": {k: list(v) for k, v in _REPLICA_REFS_BY_MOD.items()},
        "replica_roots": dict(_ALL_LIVE_REPLICA_ROOTS),
        "cls_live_insts": {k: dict(v) for k, v in _CLASS_LIVE_INSTS.items()},
        "cp_disp_orig": dict(_COPY_DISPATCH_ORIGINALS),
        "dcp_disp_orig": dict(_DEEPCOPY_DISPATCH_ORIGINALS),
        "creg_orig": dict(_COPYREG_ORIGINALS),
    }


def _restore_global_tables_locked(
    snap: dict[str, Any], tx_journal: list[tuple[Any, ...]] | None = None
) -> None:
    if tx_journal:
        _replay_tx_journal_rollback_locked(tx_journal)

    # Restore `copy._copy_dispatch`, `copy._deepcopy_dispatch`, & `copyreg.dispatch_table` (`#1921-3a`)!
    prev_cp_orig = snap["cp_disp_orig"]
    for cls, orig_cp in list(_COPY_DISPATCH_ORIGINALS.items()):
        if cls not in prev_cp_orig:
            if orig_cp is _NO_ORIG_DISPATCH:
                if copy._copy_dispatch.get(cls) is _dispatch_shallow_copy:
                    copy._copy_dispatch.pop(cls, None)
            elif copy._copy_dispatch.get(cls) is _dispatch_shallow_copy:
                copy._copy_dispatch[cls] = orig_cp
    for cls, orig_cp in prev_cp_orig.items():
        copy._copy_dispatch[cls] = _dispatch_shallow_copy
    _COPY_DISPATCH_ORIGINALS.clear()
    _COPY_DISPATCH_ORIGINALS.update(prev_cp_orig)

    prev_dcp_orig = snap["dcp_disp_orig"]
    for cls, orig_dcp in list(_DEEPCOPY_DISPATCH_ORIGINALS.items()):
        if cls not in prev_dcp_orig:
            if orig_dcp is _NO_ORIG_DISPATCH:
                if copy._deepcopy_dispatch.get(cls) is _dispatch_deep_copy:
                    copy._deepcopy_dispatch.pop(cls, None)
            elif copy._deepcopy_dispatch.get(cls) is _dispatch_deep_copy:
                copy._deepcopy_dispatch[cls] = orig_dcp
    for cls, orig_dcp in prev_dcp_orig.items():
        copy._deepcopy_dispatch[cls] = _dispatch_deep_copy
    _DEEPCOPY_DISPATCH_ORIGINALS.clear()
    _DEEPCOPY_DISPATCH_ORIGINALS.update(prev_dcp_orig)

    prev_creg_orig = snap["creg_orig"]
    for cls, orig_cr in list(_COPYREG_ORIGINALS.items()):
        if cls not in prev_creg_orig and copyreg.dispatch_table.get(cls) is _dispatch_copyreg_pickle:
            copyreg.dispatch_table[cls] = orig_cr
    for cls in prev_creg_orig:
        copyreg.dispatch_table[cls] = _dispatch_copyreg_pickle
    _COPYREG_ORIGINALS.clear()
    _COPYREG_ORIGINALS.update(prev_creg_orig)

    _CLASS_LIVE_INSTS.clear()
    _CLASS_LIVE_INSTS.update({k: dict(v) for k, v in snap["cls_live_insts"].items()})

    _GLOBAL_ORIGINALS.clear()
    _GLOBAL_ORIGINALS.update(snap["globals_orig"])
    _GLOBAL_INSTALLED.clear()
    _GLOBAL_INSTALLED.update(snap["globals_inst"])
    _GLOBAL_DISARMERS.clear()
    for k, (orig_box, saved_vals) in snap["globals_dis"].items():
        orig_box[:] = saved_vals
        _GLOBAL_DISARMERS[k] = orig_box
    _GLOBAL_FEATURE_GROUP.clear()
    _GLOBAL_FEATURE_GROUP.update(snap["globals_fg"])
    _GLOBAL_BACKEND_FN_ORIGINALS.clear()
    _GLOBAL_BACKEND_FN_ORIGINALS.update(snap["bfn_orig"])
    _GLOBAL_BACKEND_FN_INSTALLED.clear()
    _GLOBAL_BACKEND_FN_INSTALLED.update(snap["bfn_inst"])
    _GLOBAL_BACKEND_FN_GROUP.clear()
    _GLOBAL_BACKEND_FN_GROUP.update(snap["bfn_fg"])
    _PATCHED_MODEL_REFS.clear()
    _PATCHED_MODEL_REFS.update(snap["model_refs"])
    _ROOT_CONFIGS.clear()
    _ROOT_CONFIGS.update(snap["root_cfgs"])
    _ROOT_DESCENDANT_MODS.clear()
    _ROOT_DESCENDANT_MODS.update({k: dict(v) for k, v in snap["root_desc"].items()})
    _SUBMODULE_OWNERS.clear()
    _SUBMODULE_OWNERS.update({k: dict(v) for k, v in snap["sub_owners"].items()})
    _PATCHED_PARAM_OWNERS.clear()
    _PATCHED_PARAM_OWNERS.update({k: set(v) for k, v in snap["param_owners"].items()})
    _REPLICA_REFS_BY_MOD.clear()
    _REPLICA_REFS_BY_MOD.update({k: list(v) for k, v in snap["replica_refs"].items()})
    _ALL_LIVE_REPLICA_ROOTS.clear()
    _ALL_LIVE_REPLICA_ROOTS.update(snap["replica_roots"])


def _has_remaining_live_submodule_owners(sid: int, drop_ids: set[int]) -> bool:
    """Read-only check: return True iff `sid` has at least one live owner or live DP replica root outside `drop_ids`."""
    if sid in _live_replica_root_descendant_ids(exclude_root_ids=drop_ids):
        return True
    smap = _SUBMODULE_OWNERS.get(sid)
    if not smap:
        return False
    return any(oid not in drop_ids and ref() is not None for oid, ref in smap.items())


def _collect_unpatch_mods_and_preflight_locked(model: nn.Module) -> tuple[nn.Module, set[int], list[nn.Module]]:
    root_mod = _unwrap_compiled_mod(model)
    drop_ids = {id(root_mod), id(model)}
    all_mods: list[nn.Module] = []
    seen_mids: set[int] = set()

    def _add_mod(m: nn.Module) -> None:
        for cand in (_unwrap_compiled_mod(m), m):
            cid = id(cand)
            if cid not in seen_mids:
                seen_mids.add(cid)
                all_mods.append(cand)

    root_trk = root_mod.__dict__.get("_gb300_5b_tracker", None)
    model_trk = model.__dict__.get("_gb300_5b_tracker", None)
    has_explicit_root_trk = isinstance(root_trk, _PatchedRootTracker) or isinstance(model_trk, _PatchedRootTracker)
    if has_explicit_root_trk:
        # Only touch submodules actually owned/patched by `model` (`_sub_refs` or `_SUBMODULE_OWNERS`),
        # NEVER unowned shared children skipped due to `enable_*=False` or `override_foreign_forwards=False` (`#1868-5b`)!
        for trk in (root_trk, model_trk):
            for sr in getattr(trk, "_sub_refs", ()):
                s_old = sr()
                if s_old is not None:
                    _add_mod(s_old)
        for sub in _iter_modules_by_id(root_mod):
            osub = _unwrap_compiled_mod(sub)
            smap = _SUBMODULE_OWNERS.get(id(osub))
            if smap is not None and bool(drop_ids.intersection(smap)):
                _add_mod(sub)
        _add_mod(root_mod)
    else:
        for sub in _iter_modules_by_id(root_mod):
            _add_mod(sub)
        for trk in (root_trk, model_trk):
            for sr in getattr(trk, "_sub_refs", ()):
                s_old = sr()
                if s_old is not None:
                    _add_mod(s_old)
    _add_mod(model)

    needed_after = _needed_global_feature_groups_locked(exclude_root_ids=drop_ids)
    present_now = set(_GLOBAL_FEATURE_GROUP.values()) | set(_GLOBAL_BACKEND_FN_GROUP.values())
    features_to_restore = present_now - needed_after

    for mod in all_mods:
        if not _has_remaining_live_submodule_owners(id(mod), drop_ids):
            _check_methods_can_unbind(mod)
    if features_to_restore:
        _check_globals_can_restore(features_to_restore)
    return root_mod, drop_ids, all_mods


def _commit_unpatch_locked(model: nn.Module, root_mod: nn.Module, drop_ids: set[int], all_mods: list[nn.Module]) -> None:
    live_rep_desc = _live_replica_root_descendant_ids(exclude_root_ids=drop_ids)
    for mod in all_mods:
        still_shared = _prune_live_submodule_owners(id(mod), drop_ids) or (
            mod is not root_mod and mod is not model and id(mod) in live_rep_desc
        )
        if not still_shared:
            _commit_unbind_methods(mod)
            for uk in _PREV_USER_METHOD_KEYS:
                mod.__dict__.pop(uk, None)
            mod.__dict__.pop("_gb300_5b_is_root", None)
            mod.__dict__.pop("_gb300_5b_root_cfg", None)
            mod.__dict__.pop("_gb300_5b_replica_cfg", None)
            mod.__dict__.pop("_gb300_5b_replica_origin_id", None)

    for pid in list(_PATCHED_PARAM_OWNERS):
        owners = _PATCHED_PARAM_OWNERS.get(pid)
        if owners is not None:
            owners.difference_update(drop_ids)
            if not owners:
                _PATCHED_PARAM_OWNERS.pop(pid, None)

    for tgt in (root_mod, model):
        tgt.__dict__.pop("_gb300_5b_patched", None)
        tgt.__dict__.pop("_gb300_5b_report", None)
        tgt.__dict__.pop("_gb300_5b_tracker", None)
        tgt.__dict__.pop("_gb300_5b_is_root", None)
        tgt.__dict__.pop("_gb300_5b_root_cfg", None)
        tgt.__dict__.pop("_gb300_5b_replica_cfg", None)
        tgt.__dict__.pop("_gb300_5b_replica_origin_id", None)
        _ALL_LIVE_REPLICA_ROOTS.pop(id(tgt), None)
        _unregister_patched_instance_for_copy_protocols_locked(tgt)

    for rid in list(drop_ids):
        _PATCHED_MODEL_REFS.pop(rid, None)
        _ROOT_CONFIGS.pop(rid, None)
        _ROOT_DESCENDANT_MODS.pop(rid, None)
    _restore_unused_globals_locked(strict=True)


def patch_fused_resid_add_and_memset_sm103(
    model: nn.Module,
    config: FusedResidMemsetConfig | None = None,
) -> FusedResidMemsetReport:
    """Apply lossless Priority 5b fused residual-add epilogues & micro-memset eliminators in-place."""
    global _ACTIVE_TX_JOURNAL
    from second_opt import model as sm
    from second_opt.vos import gdn2
    from second_opt.vos import models as vm

    vm._get_fused_gn()
    cfg = config or FusedResidMemsetConfig()
    root_mod = _unwrap_compiled_mod(model)

    with _GLOBAL_LOCK:
        _drain_dead_roots_locked()
        mod_snapshots: dict[int, tuple[nn.Module, dict[str, Any]]] = {}

        def _snap_mod(m: nn.Module) -> None:
            mid = id(m)
            if mid not in mod_snapshots:
                mod_snapshots[mid] = (m, _clone_mod_dict_for_rollback(m))
                rrefs = _REPLICA_REFS_BY_MOD.get(mid)
                if rrefs:
                    for rr in list(rrefs):
                        robj = rr()
                        if robj is not None:
                            for rm in _iter_modules_by_id(robj):
                                _snap_mod(rm)

        for s in _iter_modules_by_id(root_mod):
            osub = _unwrap_compiled_mod(s)
            _snap_mod(osub)
            _snap_mod(s)
        for trk_owner in (root_mod, model):
            prev_trk = trk_owner.__dict__.get("_gb300_5b_tracker", None)
            for sr in getattr(prev_trk, "_sub_refs", ()):
                s_old = sr()
                if s_old is not None:
                    _snap_mod(s_old)
        _snap_mod(root_mod)
        _snap_mod(model)

        global_snap = _snapshot_global_tables_locked()
        owns_tx = _ACTIVE_TX_JOURNAL is None
        tx_journal: list[tuple[Any, ...]] = [] if owns_tx else _ACTIVE_TX_JOURNAL  # type: ignore[assignment]
        if owns_tx:
            _ACTIVE_TX_JOURNAL = tx_journal
        did_mutate_mods = False

        try:
            if getattr(root_mod, "_gb300_5b_patched", False) or getattr(model, "_gb300_5b_patched", False):
                u_root, u_drop, u_mods = _collect_unpatch_mods_and_preflight_locked(model)
                for um in u_mods:
                    _snap_mod(um)
                did_mutate_mods = True
                _commit_unpatch_locked(model, u_root, u_drop, u_mods)
            else:
                did_mutate_mods = True

            # Detach `root_mod` from any ancestor `_REPLICA_REFS_BY_MOD` so independently-patched replicas become true roots!
            for rlist in _REPLICA_REFS_BY_MOD.values():
                rlist[:] = [rr for rr in rlist if (ro := rr()) is not None and ro is not root_mod and ro is not model]
            _ALL_LIVE_REPLICA_ROOTS.pop(id(root_mod), None)
            _ALL_LIVE_REPLICA_ROOTS.pop(id(model), None)
            root_mod.__dict__.pop("_gb300_5b_replica_origin_id", None)
            root_mod.__dict__.pop("_gb300_5b_replica_cfg", None)

            rep = FusedResidMemsetReport()
            patched_subs: list[nn.Module] = []
            seen_patched_sub_ids: set[int] = set()

            def _record_sub(m: nn.Module) -> None:
                mid = id(m)
                if mid not in seen_patched_sub_ids:
                    seen_patched_sub_ids.add(mid)
                    patched_subs.append(m)

            for sub in _iter_modules_by_id(root_mod):
                orig_sub = _unwrap_compiled_mod(sub)
                _snap_mod(orig_sub)

                if cfg.enable_stem_patch_slice_add and isinstance(orig_sub, vm.HighResBoundaryStem):
                    if (
                        not _has_foreign_method(
                            orig_sub, "forward", vm.HighResBoundaryStem, allow_override=cfg.override_foreign_forwards
                        )
                        and not getattr(orig_sub, "_rmsnorm2d_patched", False)
                    ):
                        _bind_method_reversibly(orig_sub, "forward", _patched_highres_stem_forward)
                        _record_sub(orig_sub)
                        rep.patched_highres_stems += 1

                if cfg.enable_stem_patch_slice_add and isinstance(orig_sub, vm.PromptPatchEmbed):
                    if not _has_foreign_method(
                        orig_sub, "forward", vm.PromptPatchEmbed, allow_override=cfg.override_foreign_forwards
                    ):
                        _bind_method_reversibly(orig_sub, "forward", _patched_prompt_patch_embed_forward)
                        _record_sub(orig_sub)
                        rep.patched_patch_embeds += 1

                if cfg.enable_convnext_epilogues and isinstance(orig_sub, vm.ConvNeXtBlock2D):
                    if (
                        not _has_foreign_method(
                            orig_sub, "forward", vm.ConvNeXtBlock2D, allow_override=cfg.override_foreign_forwards
                        )
                        and isinstance(orig_sub.norm, nn.GroupNorm)
                        and not getattr(orig_sub, "_drift_patched", False)
                        and not getattr(orig_sub, "_stem_dw3x3_gn_patched", False)
                    ):
                        _bind_method_reversibly(orig_sub, "forward", _patched_convnext_block2d_forward)
                        _record_sub(orig_sub)
                        rep.patched_convnext_blocks += 1

                if cfg.enable_gdn2_xpool_salience and isinstance(orig_sub, gdn2.FrameChunkGatedDeltaNet2):
                    sal_proj = getattr(orig_sub, "salience_proj", None)
                    if (
                        not getattr(orig_sub, "_gdn2_wy_patched", False)
                        and not getattr(orig_sub, "_gdn2_core_wave6_patched", False)
                        and not _has_foreign_method(
                            orig_sub, "forward", gdn2.FrameChunkGatedDeltaNet2, allow_override=cfg.override_foreign_forwards
                        )
                        and not _has_foreign_method(
                            orig_sub,
                            "_forward_from_qkv",
                            gdn2.FrameChunkGatedDeltaNet2,
                            allow_override=cfg.override_foreign_forwards,
                        )
                        and isinstance(sal_proj, nn.Linear)
                        and not _has_foreign_method(
                            sal_proj, "forward", nn.Linear, allow_override=cfg.override_foreign_forwards
                        )
                    ):
                        _snap_mod(sal_proj)
                        for uk in _PREV_USER_METHOD_KEYS:
                            orig_sub.__dict__.pop(uk, None)
                        _bind_method_reversibly(orig_sub, "forward", _patched_gdn2_mixer_forward)
                        _bind_method_reversibly(orig_sub, "_forward_from_qkv", _patched_gdn2_mixer_forward_from_qkv)
                        _record_sub(orig_sub)
                        _bind_method_reversibly(sal_proj, "forward", _patched_gdn2_salience_forward)
                        _record_sub(sal_proj)
                        rep.patched_gdn2_salience_projs += 1

                if cfg.enable_rmsnorm_zero_memset and isinstance(orig_sub, sm.RMSNorm):
                    did_rms = False
                    if not _has_foreign_method(
                        orig_sub, "forward", sm.RMSNorm, allow_override=cfg.override_foreign_forwards
                    ):
                        _bind_method_reversibly(orig_sub, "forward", _patched_rmsnorm_forward)
                        did_rms = True
                    if hasattr(orig_sub, "add_norm") and not _has_foreign_method(
                        orig_sub, "add_norm", sm.RMSNorm, allow_override=cfg.override_foreign_forwards
                    ):
                        _bind_method_reversibly(orig_sub, "add_norm", _patched_rmsnorm_add_norm)
                        did_rms = True
                    if did_rms:
                        _record_sub(orig_sub)
                        rep.patched_rmsnorms += 1

                if cfg.enable_decoder_epilogues and isinstance(orig_sub, vm.DualPathS4PromptSkip):
                    if (
                        not _has_foreign_method(
                            orig_sub, "forward", vm.DualPathS4PromptSkip, allow_override=cfg.override_foreign_forwards
                        )
                        and not getattr(orig_sub, "_drift_patched", False)
                    ):
                        _bind_method_reversibly(orig_sub, "forward", _patched_dual_path_s4_forward)
                        _record_sub(orig_sub)
                        rep.patched_dual_path_s4 += 1

                if cfg.enable_decoder_epilogues and isinstance(orig_sub, vm.SobelBoundaryConvexUpsample2x):
                    if (
                        not _has_foreign_method(
                            orig_sub,
                            "forward",
                            vm.SobelBoundaryConvexUpsample2x,
                            allow_override=cfg.override_foreign_forwards,
                        )
                        and not getattr(orig_sub, "_drift_patched", False)
                    ):
                        _bind_method_reversibly(orig_sub, "forward", _patched_sobel_upsample_forward)
                        _record_sub(orig_sub)
                        rep.patched_sobel_upsamples += 1

            for uk in _PREV_USER_METHOD_KEYS:
                root_mod.__dict__.pop(uk, None)
            root_mod._gb300_5b_is_root = True  # type: ignore[attr-defined]
            root_mod._gb300_5b_root_cfg = cfg  # type: ignore[attr-defined]
            cur_root_rep = root_mod.__dict__.get("_replicate_for_data_parallel", None)
            if not (
                _is_our_installed_bound_method(root_mod, "_replicate_for_data_parallel", cur_root_rep)
                and cur_root_rep._fn is _patched_replicate_for_data_parallel
            ):
                _bind_method_reversibly(root_mod, "_replicate_for_data_parallel", _patched_replicate_for_data_parallel)
                _record_sub(root_mod)
            cur_root_rex = root_mod.__dict__.get("__reduce_ex__", None)
            if not (
                _is_our_installed_bound_method(root_mod, "__reduce_ex__", cur_root_rex)
                and cur_root_rex._fn is _patched_module_reduce_ex
            ):
                _bind_method_reversibly(root_mod, "__reduce_ex__", _patched_module_reduce_ex)
                _record_sub(root_mod)

            # Always wrap `root_mod.forward` (even when `any_global=False`!) so multi-root `cfg_stack` scoping
            # prevents cross-root global & shared-submodule bleed (`#1834-2`, `#1837-5a`)!
            cur_root_fwd = root_mod.__dict__.get("forward", None)
            already_root_bound = (
                _is_our_installed_bound_method(root_mod, "forward", cur_root_fwd)
                and cur_root_fwd._fn is _patched_root_forward_reset_slab
            )
            if already_root_bound or not _is_our_installed_bound_method(root_mod, "forward", cur_root_fwd):
                _bind_method_reversibly(root_mod, "forward", _patched_root_forward_reset_slab)
                _record_sub(root_mod)

            if isinstance(root_mod, vm.VOSHybridBlock):
                if hasattr(root_mod, "forward_flat_registers") and not _has_foreign_method(
                    root_mod,
                    "forward_flat_registers",
                    vm.VOSHybridBlock,
                    allow_override=cfg.override_foreign_forwards,
                ):
                    _bind_method_reversibly(root_mod, "forward_flat_registers", _patched_blk_root_flat_registers)
                    _record_sub(root_mod)
                if hasattr(root_mod, "forward_flat_registers_pending") and not _has_foreign_method(
                    root_mod,
                    "forward_flat_registers_pending",
                    vm.VOSHybridBlock,
                    allow_override=cfg.override_foreign_forwards,
                ):
                    _bind_method_reversibly(
                        root_mod, "forward_flat_registers_pending", _patched_blk_root_flat_registers_pending
                    )
                    _record_sub(root_mod)

            if cfg.enable_memset_eliminators and torch.cuda.is_available():
                first_p = next(_iter_parameters_by_id(root_mod), None)
                if first_p is not None and first_p.is_cuda and not _is_fake_or_compiling(first_p):
                    with torch.cuda.device(first_p.device):
                        if not torch.cuda.is_current_stream_capturing():
                            _AMAX_SLAB.reset_device(first_p.device)
                            _ = _get_readonly_zeros((16,), first_p.device, torch.float32)

            all_params = list(_iter_parameters_by_id(root_mod))
            rep.global_interceptors = _register_root_ownership_locked(root_mod, patched_subs, all_params, cfg)

            tracker = _PatchedRootTracker(root_mod, patched_subs, all_params, cfg)
            root_mod._gb300_5b_tracker = tracker  # type: ignore[attr-defined]
            root_mod._gb300_5b_patched = True  # type: ignore[attr-defined]
            root_mod._gb300_5b_report = rep  # type: ignore[attr-defined]
            if model is not root_mod:
                model._gb300_5b_patched = True  # type: ignore[attr-defined]
                model._gb300_5b_report = rep  # type: ignore[attr-defined]
            return rep
        except BaseException:
            if did_mutate_mods:
                for mod_obj, prev_d in mod_snapshots.values():
                    try:
                        mod_obj.__dict__.clear()
                        mod_obj.__dict__.update(prev_d)
                    except Exception:
                        pass
            _restore_global_tables_locked(global_snap, tx_journal if owns_tx else None)
            raise
        finally:
            mod_snapshots.clear()
            if owns_tx:
                _ACTIVE_TX_JOURNAL = None


def unpatch_fused_resid_add_and_memset_sm103(model: nn.Module) -> None:
    """Atomically restore all module methods and release unused global interceptors."""
    global _ACTIVE_TX_JOURNAL

    with _GLOBAL_LOCK:
        _drain_dead_roots_locked()
        # Phase 1: Strict read-only preflight across all submodules & globals (zero partial state on error!)
        root_mod, drop_ids, all_mods = _collect_unpatch_mods_and_preflight_locked(model)

        mod_snapshots_map: dict[int, tuple[nn.Module, dict[str, Any]]] = {}

        def _snap_unp_mod(m: nn.Module) -> None:
            mid = id(m)
            if mid not in mod_snapshots_map:
                mod_snapshots_map[mid] = (m, _clone_mod_dict_for_rollback(m))
                rrefs = _REPLICA_REFS_BY_MOD.get(mid)
                if rrefs:
                    for rr in list(rrefs):
                        robj = rr()
                        if robj is not None:
                            for rm in _iter_modules_by_id(robj):
                                _snap_unp_mod(rm)

        for m in all_mods:
            _snap_unp_mod(m)
        mod_snapshots = list(mod_snapshots_map.values())
        global_snap = _snapshot_global_tables_locked()
        owns_tx = _ACTIVE_TX_JOURNAL is None
        tx_journal: list[tuple[Any, ...]] = [] if owns_tx else _ACTIVE_TX_JOURNAL  # type: ignore[assignment]
        if owns_tx:
            _ACTIVE_TX_JOURNAL = tx_journal
        try:
            # Phase 2: Atomic commit (sole-owned submodules unbound; shared children preserved for live co-owners!)
            _commit_unpatch_locked(model, root_mod, drop_ids, all_mods)
        except BaseException:
            for mod_obj, prev_d in mod_snapshots:
                try:
                    mod_obj.__dict__.clear()
                    mod_obj.__dict__.update(prev_d)
                except Exception:
                    pass
            _restore_global_tables_locked(global_snap, tx_journal if owns_tx else None)
            raise
        finally:
            mod_snapshots_map.clear()
            mod_snapshots.clear()
            if owns_tx:
                _ACTIVE_TX_JOURNAL = None


def audit_sm103_spills(ptxas_path: str | None = None) -> dict[str, dict[str, Any]]:
    """Offline `ptxas-blackwell` `sm_103a` compile check (`plain -O3` & `regAllocOptLevel=2`, `i32` & `i64`)."""
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for offline sm_103a spill auditing.")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    if ptxas_path is None:
        ptxas_path = os.path.join(
            os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas-blackwell"
        )
    target = GPUTarget("cuda", 103, 32)

    specs: list[tuple[str, Any, dict[str, str], dict[str, Any], Any, int]] = []
    for int_ty in ("i32", "i64"):
        for tag, d_str in (
            ("div16", "d"),
            ("div1", ""),
            ("lit0", "d"),
        ):
            a16 = (
                (lambda idx_tup: {(i,): [("tt.divisibility", 16)] for i in idx_tup})
                if d_str == "d"
                else (lambda _t: {})
            )
            for dt in ("*bf16", "*fp16", "*fp32"):
                for bs_stem in ((1024, 64) if tag != "lit0" else (1024,)):
                    t_vals_stem = (1, 32) if tag == "lit0" else (None,)
                    for t_lit in t_vals_stem:
                        t_sig_stem = {"f4_ptr": dt, "p4_ptr": dt, "out_ptr": dt, "S": int_ty}
                        t_cst_stem: dict[str, Any] = {"BLOCK_S": bs_stem}
                        if t_lit is not None:
                            t_cst_stem["T"] = t_lit
                            t_tag = f"{tag}_T{t_lit}"
                        else:
                            t_sig_stem["T"] = int_ty
                            t_tag = tag
                        specs.append(
                            (
                                f"stem_t0_slice_add[{dt},BS={bs_stem},{int_ty},{t_tag}]",
                                _stem_t0_slice_add_fwd_kernel,
                                t_sig_stem,
                                t_cst_stem,
                                a16((0, 1, 2, 3)),
                                4 if bs_stem >= 256 else 2,
                            )
                        )
                for bd_pe in ((1024, 128) if tag != "lit0" else (1024,)):
                    emb_dts = ("*fp32", dt) if (dt != "*fp32" and tag != "lit0") else ("*fp32",)
                    for emb_dt in emb_dts:
                        t_sig_pe = {
                            "x_ptr": dt,
                            "pm_ptr": dt,
                            "prompt_ptr": emb_dt,
                            "prop_ptr": emb_dt,
                            "out_ptr": dt,
                            "N": int_ty,
                            "D": int_ty,
                        }
                        t_cst_pe: dict[str, Any] = {"BLOCK_D": bd_pe}
                        if tag == "lit0":
                            t_cst_pe["T"] = 1
                        else:
                            t_sig_pe["T"] = int_ty
                        specs.append(
                            (
                                f"patch_embed_frame_add[{dt},emb={emb_dt},BD={bd_pe},{int_ty},{tag}]",
                                _patch_embed_frame_add_fwd_kernel,
                                t_sig_pe,
                                t_cst_pe,
                                a16((0, 1, 2, 3, 4, 5, 7)),
                                4,
                            )
                        )
                for approx in (False, True):
                    wa_wdz_pairs = ((True, True), (False, True), (True, False)) if tag != "lit0" else ((True, True),)
                    for wa_f, wdz_f in wa_wdz_pairs:
                        specs.append(
                            (
                                f"gelu_act_and_bwd[{dt},tanh={int(approx)},wa={int(wa_f)},wdz={int(wdz_f)},{int_ty},{tag}]",
                                _gelu_act_and_bwd_kernel,
                                {"z_ptr": dt, "da_ptr": dt, "a_out_ptr": dt, "dz_out_ptr": dt, "E": int_ty},
                                {"TANH_APPROX": approx, "WRITE_A": wa_f, "WRITE_DZ": wdz_f, "BLOCK_E": 1024},
                                a16((0, 1, 2, 3, 4)),
                                4,
                            )
                        )
                for bc, bw, dw_nw in ((32, 8, 2), (64, 8, 2), (128, 4, 4), (256, 4, 8)):
                    for sh_val in ((1, 4, 8) if tag != "lit0" else (4,)):
                        for has_dr in ((True, False) if tag != "lit0" else (True,)):
                            specs.append(
                                (
                                    f"nhwc_dw3x3_bwd_dx_dresid[{dt},bc={bc},sh={sh_val},dr={int(has_dr)},{int_ty},{tag}]",
                                    _nhwc_dw3x3_bwd_dx_dresid_kernel,
                                    {"dhdw_ptr": dt, "dw_w_ptr": "*fp32", "dresid_ptr": dt, "dx_ptr": dt, "H": int_ty, "W": int_ty, "C": int_ty},
                                    {"HAS_DRESID": has_dr, "SPLIT_H": sh_val, "BLOCK_W": bw, "BLOCK_C": bc},
                                    a16((0, 1, 2, 3, 4, 5, 6)),
                                    dw_nw,
                                )
                            )
                if dt in ("*bf16", "*fp16") and tag != "lit0":
                    for bc, bw, dw_nw in ((32, 8, 2), (64, 8, 2), (128, 4, 4), (256, 4, 8)):
                        specs.append(
                            (
                                f"nhwc_dw3x3_bwd_dx_dresid[{dt}->*fp32,bc={bc},{int_ty},{tag}]",
                                _nhwc_dw3x3_bwd_dx_dresid_kernel,
                                {"dhdw_ptr": dt, "dw_w_ptr": "*fp32", "dresid_ptr": "*fp32", "dx_ptr": "*fp32", "H": int_ty, "W": int_ty, "C": int_ty},
                                {"HAS_DRESID": True, "SPLIT_H": 4, "BLOCK_W": bw, "BLOCK_C": bc},
                                a16((0, 1, 2, 3, 4, 5, 6)),
                                dw_nw,
                            )
                        )
                        specs.append(
                            (
                                f"nhwc_dw3x3_bwd_dx_dresid[*fp32->{dt},bc={bc},{int_ty},{tag}]",
                                _nhwc_dw3x3_bwd_dx_dresid_kernel,
                                {"dhdw_ptr": "*fp32", "dw_w_ptr": "*fp32", "dresid_ptr": dt, "dx_ptr": dt, "H": int_ty, "W": int_ty, "C": int_ty},
                                {"HAS_DRESID": True, "SPLIT_H": 4, "BLOCK_W": bw, "BLOCK_C": bc},
                                a16((0, 1, 2, 3, 4, 5, 6)),
                                dw_nw,
                            )
                        )
                if int_ty == "i32" and tag != "lit0":
                    for d_fwd, bd_fwd, nw_fwd in ((2048, 2048, 4), (3072, 4096, 8), (4096, 4096, 8), (8192, 8192, 8)):
                        for w_dt in ("*fp32", "*bf16", "*fp16"):
                            specs.append(
                                (
                                    f"add_rmsnorm_exact_fwd[{dt},w={w_dt},D={d_fwd},{tag}]",
                                    _add_rmsnorm_exact_fwd_kernel,
                                    {"x_ptr": dt, "r_ptr": dt, "w_ptr": w_dt, "s_ptr": dt, "y_ptr": dt, "rstd_ptr": "*fp32"},
                                    {"D": d_fwd, "eps": 1e-6, "BLOCK_D": bd_fwd},
                                    a16((0, 1, 2, 3, 4, 5)),
                                    nw_fwd,
                                )
                            )
                for d_val, bd_val, nw_val in ((1536, 2048, 8), (2048, 2048, 8), (3072, 4096, 16), (4096, 4096, 16)):
                    rpp_list = (2, 32) if tag != "lit0" else (32,)
                    for rpp_val in rpp_list:
                        for w_dt in ("*fp32", "*bf16", "*fp16"):
                            if d_val in (1536, 3072) and w_dt == "*fp16":
                                continue
                            for has_ds in (False, True):
                                specs.append(
                                    (
                                        f"add_rmsnorm_opt_dsum_bwd[{dt},w={w_dt},D={d_val},rpp={rpp_val},nw={nw_val},dsum={int(has_ds)},{int_ty},{tag}]",
                                        _add_rmsnorm_opt_dsum_bwd_kernel,
                                        {
                                            "sum_ptr": dt,
                                            "w_ptr": w_dt,
                                            "dsum_ptr": dt,
                                            "dy_ptr": dt,
                                            "rstd_ptr": "*fp32",
                                            "dx_ptr": dt,
                                            "dw_part_ptr": "*fp32",
                                            "N": int_ty,
                                        },
                                        {"HAS_DSUM": has_ds, "D": d_val, "ROWS_PER_PROG": rpp_val, "BLOCK_D": bd_val},
                                        a16((0, 1, 2, 3, 4, 5, 6, 7)),
                                        nw_val,
                                    )
                                )
            for h_pad in (16, 32):
                for sal_dt in ("*bf16", "*fp16"):
                    for dp_dt in ("*bf16", "*fp16", "*fp32"):
                        flag_pairs = ((True, True), (True, False), (False, True)) if tag != "lit0" else ((True, True),)
                        for has_dsal_f, has_dpool_f in flag_pairs:
                            r_const = {"R": 0} if tag == "lit0" else {}
                            sig_gdn2 = {
                                "dsal_ptr": sal_dt,
                                "sal_w_ptr": sal_dt,
                                "dpool_ptr": dp_dt,
                                "dx_ptr": sal_dt,
                                "B": int_ty,
                                "L": int_ty,
                                "T": int_ty,
                                "N": int_ty,
                                "H": int_ty,
                                "D": int_ty,
                                "inv_N": "fp32",
                            }
                            if tag != "lit0":
                                sig_gdn2["R"] = int_ty
                            specs.append(
                                (
                                    f"gdn2_xpool_salience_bwd_dx[{sal_dt},dp={dp_dt},HP={h_pad},ds={int(has_dsal_f)},dpf={int(has_dpool_f)},{int_ty},{tag}]",
                                    _gdn2_xpool_salience_bwd_dx_kernel,
                                    sig_gdn2,
                                    {
                                        **r_const,
                                        "HAS_DSAL": has_dsal_f,
                                        "HAS_DPOOL": has_dpool_f,
                                        "H_PAD": h_pad,
                                        "BLOCK_L": 64,
                                        "BLOCK_D": 64,
                                    },
                                    a16((0, 1, 2, 3, 5, 8, 9)),
                                    4,
                                )
                            )

    def _parse_ptxas_stderr(stderr: str) -> tuple[int, int, int, int, bool]:
        spill_stores = 0
        spill_loads = 0
        stack_bytes = 0
        regs = 0
        parsed_regs = False
        parsed_stack = False
        parsed_ss = False
        parsed_sl = False
        for line in stderr.splitlines():
            if "stack frame" in line or "spill stores" in line or "spill loads" in line:
                parts = line.strip().split(",")
                for p in parts:
                    toks = p.strip().split()
                    if (
                        len(toks) >= 4
                        and toks[0].isdigit()
                        and toks[1] == "bytes"
                        and toks[2] == "stack"
                        and toks[3] == "frame"
                    ):
                        stack_bytes = max(stack_bytes, int(toks[0]))
                        parsed_stack = True
                    elif len(toks) >= 4 and toks[0].isdigit() and "spill" in toks and "stores" in toks:
                        spill_stores = max(spill_stores, int(toks[0]))
                        parsed_ss = True
                    elif len(toks) >= 4 and toks[0].isdigit() and "spill" in toks and "loads" in toks:
                        spill_loads = max(spill_loads, int(toks[0]))
                        parsed_sl = True
            if "Used " in line and " registers" in line:
                after_used = line.split("Used ", 1)[1].split()
                if after_used and after_used[0].isdigit():
                    regs = max(regs, int(after_used[0]))
                    parsed_regs = True
        parsed_all = bool(parsed_regs and parsed_stack and parsed_ss and parsed_sl)
        return regs, stack_bytes, spill_stores, spill_loads, parsed_all

    results: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as scratch_dir:
        def _compile_one(item: tuple[str, Any, dict[str, str], dict[str, Any], Any, int]) -> tuple[str, dict[str, Any]]:
            name, fn, sig, consts, attrs, nw = item
            src = ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs)
            compiled = triton.compile(src, target=target, options={"num_warps": nw})
            ptx = compiled.asm["ptx"]
            smem_bytes = int(getattr(compiled.metadata, "shared", 0))
            if smem_bytes > 99 * 1024:
                raise AssertionError(f"SMEM > 99 KiB in {name}: {smem_bytes} B")
            max_regs = 0
            max_stack = 0
            max_ss = 0
            max_sl = 0
            with tempfile.NamedTemporaryFile(mode="w", suffix=".ptx", dir=scratch_dir, delete=True) as tf:
                tf.write(ptx)
                tf.flush()
                for opt_flags in (
                    [ptxas_path, "-lineinfo", "-v", "--gpu-name=sm_103a", tf.name, "-o", os.devnull],
                    [ptxas_path, "-lineinfo", "-v", "--regAllocOptLevel=2", "--gpu-name=sm_103a", tf.name, "-o", os.devnull],
                ):
                    proc = subprocess.run(opt_flags, capture_output=True, text=True, check=True)
                    r, stk_b, ss, sl, ok_regs = _parse_ptxas_stderr(proc.stderr)
                    if not ok_regs:
                        raise AssertionError(
                            f"Failed to parse PTXAS register resource line for {name} ({opt_flags}):\n{proc.stderr}"
                        )
                    max_regs = max(max_regs, r)
                    max_stack = max(max_stack, stk_b)
                    max_ss = max(max_ss, ss)
                    max_sl = max(max_sl, sl)
                    if stk_b != 0 or ss != 0 or sl != 0:
                        raise AssertionError(
                            f"Stack/spill detected in {name} ({opt_flags}): regs={r}, stack={stk_b}, ss={ss}, sl={sl}\n{proc.stderr}"
                        )
            return name, {
                "regs": max_regs,
                "smem_bytes": smem_bytes,
                "stack_bytes": max_stack,
                "spill_stores_bytes": max_ss,
                "spill_loads_bytes": max_sl,
            }

        with ThreadPoolExecutor(max_workers=16) as pool:
            for name, info in pool.map(_compile_one, specs):
                results[name] = info

    return results


__all__ = [
    "FusedResidMemsetConfig",
    "FusedResidMemsetReport",
    "audit_sm103_spills",
    "fused_convnext_block2d",
    "patch_embed_frame_add",
    "patch_fused_resid_add_and_memset_sm103",
    "patched_execution_scope",
    "stem_t0_slice_add",
    "unpatch_fused_resid_add_and_memset_sm103",
]
