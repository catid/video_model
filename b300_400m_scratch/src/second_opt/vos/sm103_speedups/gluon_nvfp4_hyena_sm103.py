"""Track 1 Gen 9 Stage-2 Blackwell `sm_103` Gluon (`Triton 3.9`) Trunk Accelerator.

Ships ONLY silicon-proven, zero-spill Blackwell `sm_103` Gluon wins strictly inside a brand-new
disjoint file (`gb300_speedup_lab/fp8_trunk/gluon_nvfp4_hyena_sm103.py`), composing cleanly on top
of `gen9_q1_v2_mxfp8_fast.py` (`5a85930`/`dca44d8`), `fa3d_fused_fp8_sdpa.py` (`S15b`),
`hyena_640_gridz_and_fft_wave10.py` (`640^2/768^2`), and native `1716a62` `second_opt`:

1. **Pillar 1 — Blackwell `sm_103` Gluon TMA `Q64` `NVFP4` Quantizers (`100.0%` Bit-Exact, `0` Spills):**
   - `gb300_gluon::nvfp4_quant_delayed_sm103_v1`:
     - `FUSE_MODE == 0` (`w1, w2, dy, wq/wk/wv/wo, dq/dk/dv/do`): **`40 KiB` SMEM, `128`-col TMEM, `3xSM`
       persistent TMA `Q64` `tcgen05_mma`** (`1.51x - 1.94x` faster than `_nvfp4_single_load_128x128_kernel`
       on GB300, `100.0%` bit-exact on all 4 outputs, `0` spills!).
     - `FUSE_MODE == 2` (`dh_drelu2_bwd`): **`72 KiB` SMEM, `128`-col TMEM, `3xSM` persistent Dual-TMA
       `Q64` `tcgen05_mma`** (`1.40x` faster on `32800x7680` `B=4` — `0.416 -> 0.297 ms`, `-0.83 ms` across
       7 blocks, `100.0%` bit-exact, `0` spills!).
     - `FUSE_MODE == 1` (`a_relu2_fwd`) & all non-TMA fallbacks (FP16/FP32, `C % 128 != 0`, `R < 128`,
       `use_rht=False`, CPU, hooks): zero-overhead fast-launched `_nvfp4_single_load_128x128_kernel` (`0` regressions).
   - `gb300_gluon::nvfp4_batched3_delayed_sm103_v1`:
     - `PACK_MODE == 1`, `R > 4096` (`dqkv`): **`40 KiB` SMEM, `128`-col TMEM, `3xSM` persistent 3-TMA
       `Q64` `tcgen05_mma`** (`1.20x` faster on `32800x2048` `dqkv`, `100.0%` bit-exact, `0` spills!).
     - Small `R <= 4096` (`wqkv`) & non-TMA: fast-launched `_wave7_nvfp4_batched3_128x128_kernel` (`0` regressions).

2. **Pillar 2 — Blackwell `sm_103` Gluon Block-Complex TF32 `tcgen05_mma` `HyenaND` `64x64` `fftconv2d`
   (`100%` Pure Lossless, `0.0` Bitwise Determinism, `0` Spills):**
   - `gb300_gluon::hyena_fftconv2d_64_sm103_fwd_v1` & `gb300_gluon::hyena_fftconv2d_64_sm103_bwd_v1`:
     - Replaces `48` tiny `32x32` `tl.dot`s/4 frames (`num_warps=2`) with **`4` full-size K-major TF32
       `tcgen05_mma` calls/4 frames** (`112.5 KiB` SMEM, `224` TMEM cols -> `2 CTAs/SM`, `0` spills,
       **`1.75x` faster FWD: `0.919 -> 0.526 ms/blk`**!).
     - **Fused single-pass `dx + ds + dK` backward** using the Phase-Shift Theorem (`FFT_shifted(dy) =
       P * FFT_unshifted(dy)` sharing `Wr/Wh` in `112.5 KiB` SMEM) + `TMEM-ACC` (`tmem_dk` + `tmem_cnyq`,
       `0` persistent accumulators -> `0` spills!) + 1-launch Triton `precompute_k` & `finish_dk` (`irfft2`
       fused in 1 `BkCk`-CTA launch, **`~1.55x` faster BWD**, zero duplicate HBM reads, `0.0` determinism!).
     - Strictly scoped to `H == 32, W == 32, KH == 32, KW == 32` (`512^2` `nyq64` BF16/FP16 on `sm_100+`);
       cleanly delegates `640^2/768^2` (`H, W > 32`), `384^2`, `256^2`, FP32, and CPU to upstream /
       `hyena_640_gridz_and_fft_wave10.py`!

All custom ops live under the disjoint `gb300_gluon::*` namespace with public
`torch.library.Library("gb300_gluon", "IMPL")` `AutocastCUDA`, stride-exact non-aliasing `register_fake`,
live `_gluon_has_triton_hooks()` bypass BEFORE any fast-launcher cache hit, `16B` alignment guards,
`not torch.cuda.is_current_stream_capturing()` on global caches, Step-90% BF16 cooldown & eval compliance,
separate `wq/wk/wv` preserved for `NorOKLS(2048)`, `0` spills, `0` CUDAGraphs required (`DDP`-native).
"""

from __future__ import annotations

from collections import defaultdict
import contextlib
import copy as _py_copy
import ctypes
import dataclasses
import functools
import inspect
import itertools
import math
import sys
import threading
import types
from typing import Any, Callable
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as _torch_ckpt

try:
    from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

    _HAS_ORDERED_EFFECTS = True
except Exception:  # pragma: no cover
    _EffectType = None  # type: ignore[assignment]
    _register_effectful_op = None  # type: ignore[assignment]
    _HAS_ORDERED_EFFECTS = False

from second_opt.vos import hyena_nd as _so_hnd
from second_opt.vos import nvfp4_mlp as _so_nv4m
from second_opt.vos import nvfp4_qkv as _so_nv4q
from second_opt.vos.fp8_linear import _ceil_div, _pad_up
from second_opt.vos.hyena_nd import HyenaND3D
from second_opt.vos.models import VOSHybridBlock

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
        TensorMemoryLayout,
        allocate_tensor_memory,
        tcgen05_mma,
        tma,
    )
    from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier
    from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor

    _HAS_GLUON = True
except Exception:  # pragma: no cover
    gluon = None  # type: ignore[assignment]
    ttgl = None  # type: ignore[assignment]
    TensorMemoryLayout = None  # type: ignore[assignment]
    allocate_tensor_memory = None  # type: ignore[assignment]
    tcgen05_mma = None  # type: ignore[assignment]
    tma = None  # type: ignore[assignment]
    fence_async_shared = None  # type: ignore[assignment]
    mbarrier = None  # type: ignore[assignment]
    TensorDescriptor = None  # type: ignore[assignment]
    _HAS_GLUON = False


NVFP4_MAX_PRODUCT: float = _so_nv4m.NVFP4_MAX_PRODUCT

_GLUON_ENABLE_FAST_LAUNCH: bool = True
# Silicon-proven `FUSE_MODE == 0` crossover on GB300 (`sm_103`):
# - Weights (`<= 15.7M`) & `512^2 B=4 T=8` / `B=2 T=16` (`32800x2048` = `67.2M` elems, only `-4.7 us` GPU vs `~40 us` TMA desc encode):
#   fast-launched Triton `ck.run` wins wall-clock (zero `TensorDescriptor.from_tensor` / `cuTensorMapEncodeTiled` overhead).
# - `640^2 B=4 T=8` (`104.9M` elems) & `512^2 B=4 T=16` (`134.3M` elems) and up (`>= 96M`): Gluon `40 KiB` TMA `Q64` wins (`1.09x-1.16x`).
_GLUON_TMA_FM0_MIN_ELEMS: int = 96 * 1024 * 1024
_GLUON_CK_CACHE: dict[Any, tuple[Any, Any, Any, Any]] = {}
_GLUON_COMPILED_AUDIT: dict[Any, Any] = {}
_GLUON_EMPTY_SENTINELS: dict[tuple[str, int | None, torch.dtype], torch.Tensor] = {}
_GLUON_SM_COUNT_CACHE: dict[int | None, int] = {}
_GLUON_BLACKWELL_CACHE: dict[int | None, bool] = {}
_GLUON_Q64_DESC_CACHE: dict[int | None, tuple[torch.Tensor, Any]] = {}
_GLUON_HYENA_DFT_CACHE: dict[tuple[int, int, int, int, int | None], dict[str, torch.Tensor]] = {}
_GLUON_COMPILED_SEED_META: weakref.WeakKeyDictionary[Any, list[Any]] = weakref.WeakKeyDictionary()
_GLUON_SNAP_TO_LIVE_RING: weakref.WeakKeyDictionary[Any, tuple[Any, ...]] = weakref.WeakKeyDictionary()
_GLUON_SNAP_META: weakref.WeakKeyDictionary[Any, tuple[tuple[Any, ...] | None, int]] = weakref.WeakKeyDictionary()
_GLUON_RING_HANDLES: dict[int, tuple[Any, ...]] = {}
_GLUON_STORAGE_TO_RING_HANDLE: weakref.WeakKeyDictionary[Any, dict[tuple[Any, ...], int]] = weakref.WeakKeyDictionary()
_GLUON_RING_FINALIZED_KEYS: weakref.WeakKeyDictionary[Any, set[Any]] = weakref.WeakKeyDictionary()
_GLUON_HANDLE_MAP: weakref.WeakKeyDictionary[Any, dict[int, tuple[int, int]]] = weakref.WeakKeyDictionary()
_GLUON_BM_SEQ = itertools.count(1)
_GLUON_OWNER_SEQ = itertools.count(1)
_GLUON_REPLICA_BMS: dict[int, dict[int, weakref.ref[Any]]] = {}
_GLUON_DP_REPLICA_MODS: dict[int, weakref.ref[Any]] = {}
_GLUON_NEXT_RING_HANDLE: int = 0
_GLUON_BWD_SNAP_MAGIC: int = -0x2D524E47
_GLUON_CAPTURE_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}
_GLUON_LAY128_BF16: Any = (
    ttgl.NVMMASharedLayout.get_default_for([128, 128], ttgl.bfloat16) if _HAS_GLUON else None
)

_HAS_SCALED_MM_V2: bool = hasattr(torch, "_scaled_mm_v2")
_NVFP4_RECIPE_INTS: list[int] = [F.ScalingType.BlockWise1x16.value, F.ScalingType.TensorWise.value]
_NVFP4_SWIZ_INTS: list[int] = [F.SwizzleType.SWIZZLE_32_4_4.value, F.SwizzleType.NO_SWIZZLE.value]


def _gluon_is_fake_tensor(t: Any) -> bool:
    return isinstance(t, torch._subclasses.FakeTensor)


def _gluon_in_fake_tensor_mode() -> bool:
    detect_fn = getattr(getattr(torch, "_guards", None), "detect_fake_mode", None)
    if callable(detect_fn):
        try:
            if detect_fn() is not None:
                return True
        except Exception:
            pass
    len_fn = getattr(torch._C, "_len_torch_dispatch_stack", None)
    get_fn = getattr(torch._C, "_get_dispatch_stack_at", None)
    if callable(len_fn) and callable(get_fn):
        n_m = int(len_fn())
        for idx_m in range(n_m):
            if isinstance(get_fn(idx_m), torch._subclasses.FakeTensorMode):
                return True
    return False


def _gluon_is_tracing_or_compiling() -> bool:
    if torch.compiler.is_compiling():
        return True
    pm = sys.modules.get("torch.fx.experimental.proxy_tensor")
    return pm is not None and pm.get_proxy_mode() is not None


def _gluon_has_oob_fake_cuda(*tensors: Any) -> bool:
    """True when standalone `FakeTensor` (`not is_compiling()` & `not make_fx`) is passed (#1891, #1922-4, #1954-P1-3)."""
    if _gluon_is_tracing_or_compiling():
        return False
    return any(_gluon_is_fake_tensor(t) for t in tensors)


def _gluon_has_oob_initialized_cuda_fake(*tensors: Any) -> bool:
    """True when CUDA is initialized (`device_count() == N`) and any `FakeTensor` arg has `cuda:idx`
    with `idx < 0` or `idx >= N`, where ANY C++ autograd `Node` constructor (`set_input_metadata`) would call
    `c10::cuda::getCurrentCUDAStream(idx)` -> `TORCH_INTERNAL_ASSERT` `SIGABRT` (#1891, #1922-4, #1951, #1974-P1-2)."""
    if torch.compiler.is_compiling() or not torch.cuda.is_initialized():
        return False
    n_dev = int(torch.cuda.device_count())
    for t in tensors:
        if isinstance(t, torch.Tensor) and _gluon_is_fake_tensor(t) and t.device.type == "cuda":
            idx = 0 if t.device.index is None else int(t.device.index)
            if idx < 0 or idx >= n_dev:
                return True
    return False


def _gluon_fake_mode_ctx(*tensors: Any):
    if torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is not None:
        return contextlib.nullcontext()
    for t in tensors:
        if isinstance(t, torch.Tensor):
            fmode = getattr(t, "fake_mode", None)
            if fmode is not None:
                return fmode
    return contextlib.nullcontext()


def _gluon_make_oob_fake_out(
    shape: tuple[int, ...], dev: torch.device, dtype: torch.dtype, want_grad: bool, ref: torch.Tensor | None = None
) -> torch.Tensor:
    with torch.no_grad(), _gluon_fake_mode_ctx(ref):
        if ref is not None:
            return ref.new_empty(shape, dtype=dtype, requires_grad=bool(want_grad))
        return torch.empty(shape, device=dev, dtype=dtype, requires_grad=bool(want_grad))


def is_gluon_sm103_available(device: torch.device | None = None) -> bool:
    """Return True iff Blackwell (`sm_100+`) CUDA + Triton 3.9 Gluon `tcgen05`/`tma` is available."""
    if (not _HAS_TRITON) or (not _HAS_GLUON):
        return False
    in_fake = _gluon_in_fake_tensor_mode()
    if device is not None:
        device = torch.device(device)
        if device.type != "cuda":
            return False
        if not torch.cuda.is_available():
            return False
        ndev = int(torch.cuda.device_count())
        if ndev <= 0:
            return False
        if device.index is None:
            idx = int(torch.cuda.current_device())
            device = torch.device("cuda", idx)
        else:
            idx = int(device.index)
            if idx < 0 or idx >= ndev:
                if in_fake:
                    probe_dev = torch.device("cuda", 0)
                    c0 = _GLUON_BLACKWELL_CACHE.get(0)
                    return c0 if c0 is not None else bool(_so_nv4m._is_blackwell_cuda(probe_dev))
                return False
        cached = _GLUON_BLACKWELL_CACHE.get(idx)
        if cached is not None:
            return cached
        ok = bool(_so_nv4m._is_blackwell_cuda(device))
        if (not in_fake) and (not _gluon_is_capturing(device)):
            _GLUON_BLACKWELL_CACHE[idx] = ok
            if ok and (not torch.compiler.is_compiling()):
                _gluon_up_gpu_sr_seed_buf(device)
        return ok
    if not torch.cuda.is_available():
        return False
    ndev = int(torch.cuda.device_count())
    if ndev <= 0:
        return False
    idx = int(torch.cuda.current_device())
    dev = torch.device("cuda", idx)
    cached = _GLUON_BLACKWELL_CACHE.get(idx)
    if cached is not None:
        return cached
    ok = bool(_so_nv4m._is_blackwell_cuda(dev))
    if (not in_fake) and (not _gluon_is_capturing(dev)):
        _GLUON_BLACKWELL_CACHE[idx] = ok
        if ok and (not torch.compiler.is_compiling()):
            _gluon_up_gpu_sr_seed_buf(dev)
    return ok


def _gluon_empty_sentinel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Cached `(0,)` sentinel. Keyed by `(device.type, device.index, dtype)` (#962-4: `meta`/`cpu` both have
    `index=None`), cached ONLY for real CUDA, allocated outside `inference_mode` (#1617-3), and FakeTensor-safe (#1882-5a)."""
    if torch.compiler.is_compiling() or _gluon_in_fake_tensor_mode():
        return torch.empty((0,), device=device, dtype=dtype)
    device = torch.device(device)
    if device.type != "cuda":
        with torch.inference_mode(False):
            return torch.empty((0,), device=device, dtype=dtype)
    if device.index is None:
        if not torch.cuda.is_available():
            return torch.empty((0,), device=device, dtype=dtype)
        device = torch.device("cuda", torch.cuda.current_device())
    elif not torch.cuda.is_available() or int(device.index) < 0 or int(device.index) >= int(torch.cuda.device_count()):
        return torch.empty((0,), device=device, dtype=dtype)
    key = (device.type, device.index, dtype)
    t = _GLUON_EMPTY_SENTINELS.get(key)
    if t is None or _gluon_is_fake_tensor(t) or t.device != device or t.is_inference():
        with torch.inference_mode(False):
            t = torch.empty((0,), device=device, dtype=dtype)
        if (not _gluon_is_fake_tensor(t)) and (not _gluon_is_capturing(device)):
            _GLUON_EMPTY_SENTINELS[key] = t
    return t


def _gluon_ptr_aligned16(t: torch.Tensor) -> bool:
    """FakeTensor-safe `16B` data pointer alignment + `is_neg()`/`is_conj()` check (#1617-4, #1733-5)."""
    if torch.compiler.is_compiling() or _gluon_is_fake_tensor(t):
        return True
    if t.is_neg() or t.is_conj():
        return False
    return (t.data_ptr() & 15) == 0


def _gluon_materialize_neg_conj(t: torch.Tensor) -> torch.Tensor:
    if torch.compiler.is_compiling() or _gluon_is_fake_tensor(t):
        return t.resolve_neg().resolve_conj()
    return t.clone(memory_format=torch.contiguous_format) if (t.is_neg() or t.is_conj()) else t


def _gluon_get_rht64_bf16(device: torch.device) -> torch.Tensor:
    """Fetch `get_rht64_block_diag_bf16(device)` outside `inference_mode` so upstream cache is never poisoned (#1617-3)."""
    if torch.compiler.is_compiling() or _gluon_in_fake_tensor_mode():
        return _so_nv4m.get_rht64_block_diag_bf16(device)
    with torch.inference_mode(False):
        return _so_nv4m.get_rht64_block_diag_bf16(device)


def _gluon_is_capturing(t: torch.Tensor | torch.device | None = None) -> bool:
    """`torch.cuda.is_current_stream_capturing()` under the operand's CUDA device context (CPU/meta/Fake/compile-safe)."""
    if torch.compiler.is_compiling() or _gluon_in_fake_tensor_mode():
        return False
    dev: torch.device | None = None
    if isinstance(t, torch.Tensor):
        if _gluon_is_fake_tensor(t) or (not t.is_cuda):
            return False
        dev = t.device
    elif isinstance(t, torch.device):
        if t.type != "cuda":
            return False
        dev = t
    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return False
    if dev is not None:
        if dev.index is not None and (int(dev.index) < 0 or int(dev.index) >= int(torch.cuda.device_count())):
            return False
        with torch.cuda.device(dev):
            return bool(torch.cuda.is_current_stream_capturing())
    return bool(torch.cuda.is_current_stream_capturing())


def _gluon_num_sms(device: torch.device) -> int:
    idx = device.index
    n = _GLUON_SM_COUNT_CACHE.get(idx)
    if n is None:
        n = int(torch.cuda.get_device_properties(device).multi_processor_count)
        if not _gluon_is_capturing(device):
            _GLUON_SM_COUNT_CACHE[idx] = n
    return n


_TRITON_RT_KNOBS: Any = triton.knobs.runtime if _HAS_TRITON else None


def _gluon_has_triton_hooks() -> bool:
    """Live post-warmup check for Triton debug/interpret mode or active launch hooks."""
    rt = _TRITON_RT_KNOBS
    if rt is None:
        return True
    if rt.debug or getattr(rt, "interpret", False):
        return True
    eh = rt.launch_enter_hook
    if eh is not None and bool(getattr(eh, "calls", True)):
        return True
    xh = rt.launch_exit_hook
    if xh is not None and bool(getattr(xh, "calls", True)):
        return True
    return False


def _gluon_int_spec_tag(v: int) -> int:
    """Match Triton 3.9 `native_specialize_impl` (`i32` vs `i64` range + `== 1` + `% 16 == 0`, #1631-1)."""
    iv = int(v)
    hi = 0 if (-(1 << 31) <= iv < (1 << 31)) else 4
    lo = 1 if iv == 1 else (2 if (iv % 16 == 0) else 0)
    return hi | lo


def _gluon_resolve_cuda_compute_dtype(x: torch.Tensor, *, is_weight: bool = False) -> torch.dtype:
    if is_weight:
        return x.dtype
    if x.is_cuda and x.dtype in (torch.float32, torch.bfloat16, torch.float16) and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _gluon_cast_cuda_autocast_fp(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dtype=dt) if (t.is_cuda and t.dtype in (torch.float32, torch.bfloat16, torch.float16) and t.dtype != dt) else t


def _gluon_fast_triton_launch(
    jit_fn: Any,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
    *,
    extra_aligned: bool = True,
    skip_align_indices: tuple[int, ...] = (),
    skip_eq1_indices: tuple[int, ...] = (),
) -> None:
    """Zero-binder Triton C-launcher with live `_gluon_has_triton_hooks()` bypass BEFORE cache lookup."""
    if any(isinstance(a, torch.Tensor) and (a.is_neg() or a.is_conj()) for a in runtime_args):
        runtime_args = tuple(
            a.clone(memory_format=torch.contiguous_format) if (isinstance(a, torch.Tensor) and (a.is_neg() or a.is_conj())) else a
            for a in runtime_args
        )
    if _gluon_has_triton_hooks():
        with torch.cuda.device(device):
            jit_fn[grid](*runtime_args, **constexpr_kwargs)
        return
    can_cache = _GLUON_ENABLE_FAST_LAUNCH and extra_aligned and (not torch.compiler.is_compiling())
    if can_cache:
        for idx, a in enumerate(runtime_args):
            ta = type(a)
            if ta is int:
                if (a == 1 and idx not in skip_eq1_indices) or a < -2147483648 or a > 2147483647:
                    can_cache = False
                    break
            elif isinstance(a, torch.Tensor):
                if idx not in skip_align_indices and a.numel() > 0 and (not _gluon_ptr_aligned16(a)):
                    can_cache = False
                    break
    entry = _GLUON_CK_CACHE.get(cache_key) if can_cache else None
    if entry is not None:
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
        capturing = bool(torch.cuda.is_current_stream_capturing())
    if ck is not None and not capturing:
        _GLUON_COMPILED_AUDIT[cache_key] = ck
    if (
        can_cache
        and ck is not None
        and (not capturing)
        and hasattr(ck, "run")
        and hasattr(ck, "function")
        and hasattr(ck, "packed_metadata")
    ):
        _GLUON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata, ck)


def _gluon_fast_tma_launch(
    jit_fn: Any,
    cache_key: Any,
    audit_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_vals: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
    *,
    extra_aligned: bool = True,
    skip_align_indices: tuple[int, ...] = (),
    skip_eq1_indices: tuple[int, ...] = (),
) -> None:
    """Zero-binder C++ `ck.run` launcher for Triton 3.9 Gluon TMA kernels (`~100 us -> ~12 us`!).

    Passes `(*runtime_args, *constexpr_vals)` to match `wrap_handle_tensordesc_impl`'s full signature,
    with live `_gluon_has_triton_hooks()` bypass BEFORE cache lookup and `len(ck.src.signature)` guard.
    """
    if _gluon_has_triton_hooks():
        with torch.cuda.device(device):
            jit_fn[grid](*runtime_args, **constexpr_kwargs)
        return
    can_cache = _GLUON_ENABLE_FAST_LAUNCH and extra_aligned and (not torch.compiler.is_compiling())
    if can_cache:
        for idx, a in enumerate(runtime_args):
            ta = type(a)
            if ta is int:
                if (a == 1 and idx not in skip_eq1_indices) or a < -2147483648 or a > 2147483647:
                    can_cache = False
                    break
            elif isinstance(a, torch.Tensor):
                if idx not in skip_align_indices and a.numel() > 0 and (not _gluon_ptr_aligned16(a)):
                    can_cache = False
                    break
    entry = _GLUON_CK_CACHE.get(cache_key) if can_cache else None
    if entry is not None:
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
                *constexpr_vals,
            )
        return
    with torch.cuda.device(device):
        ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
        capturing = bool(torch.cuda.is_current_stream_capturing())
    if ck is not None and not capturing:
        _GLUON_COMPILED_AUDIT[audit_key] = ck
    if (
        can_cache
        and ck is not None
        and (not capturing)
        and hasattr(ck, "run")
        and hasattr(ck, "function")
        and hasattr(ck, "packed_metadata")
        and hasattr(ck, "src")
        and len(ck.src.signature) == len(runtime_args) + len(constexpr_vals)
    ):
        _GLUON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata, ck)


def _gluon_record_compiled(key: Any, ck: Any) -> None:
    if ck is not None and not _gluon_is_capturing():
        _GLUON_COMPILED_AUDIT[key] = ck


def get_gluon_compiled_kernels() -> dict[Any, Any]:
    """Return cached Triton/Gluon CompiledKernel objects for `sm_103` spill & SMEM auditing."""
    return dict(_GLUON_COMPILED_AUDIT)


def clear_gluon_caches() -> None:
    """Clear all internal launcher, descriptor, sentinel, and DFT table caches."""
    _GLUON_CK_CACHE.clear()
    _GLUON_COMPILED_AUDIT.clear()
    _GLUON_Q64_DESC_CACHE.clear()
    _GLUON_HYENA_DFT_CACHE.clear()
    _GLUON_EMPTY_SENTINELS.clear()


def _get_q64_tma_desc(device: torch.device) -> Any:
    """Return cached `[64, 64]` BF16 TMA descriptor for `block_diag(Q16 x 4)` outside `inference_mode` (#1617-3)."""
    device = torch.device(device)
    idx = torch.cuda.current_device() if device.index is None else int(device.index)
    device = torch.device("cuda", idx)
    entry = _GLUON_Q64_DESC_CACHE.get(idx)
    if entry is not None and (not entry[0].is_inference()):
        return entry[1]
    with torch.inference_mode(False), torch.cuda.device(device):
        q64 = _so_nv4m.get_rht64_block_diag_bf16(device).contiguous()
        lay64 = ttgl.NVMMASharedLayout.get_default_for([64, 64], ttgl.bfloat16)
        desc = TensorDescriptor.from_tensor(q64, [64, 64], lay64)
    if not _gluon_is_capturing(device):
        _GLUON_Q64_DESC_CACHE[idx] = (q64, desc)
    return desc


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
    # #962-4c & #1996: `_scaled_mm_v2` is CUDA-only and not compile/FX-traceable here (mirror `nvfp4_mlp.py` guard).
    if _HAS_SCALED_MM_V2 and a_fp4.is_cuda and (not _gluon_is_tracing_or_compiling()) and (not _gluon_is_fake_tensor(a_fp4)):
        return torch._scaled_mm_v2(
            a_fp4, b_fp4_t, [sa_blk, sa_glob], _NVFP4_RECIPE_INTS, _NVFP4_SWIZ_INTS,
            [sb_blk, sb_glob], _NVFP4_RECIPE_INTS, _NVFP4_SWIZ_INTS, None, output_dtype, (), False,
        )
    return _so_nv4m._nvfp4_scaled_mm(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, output_dtype=output_dtype)


def _nvfp4_wgrad_scaled_mm_fast(
    dy_col_t: torch.Tensor,
    sdy_col: torch.Tensor,
    sdy_g: torch.Tensor,
    x_col: torch.Tensor,
    sx_col: torch.Tensor,
    sx_g: torch.Tensor,
    w_dtype: torch.dtype,
) -> torch.Tensor:
    out_dt = torch.float32 if w_dtype == torch.float32 else torch.bfloat16
    dw = _nvfp4_scaled_mm_fast(dy_col_t, sdy_col, sdy_g, x_col, sx_col, sx_g, output_dtype=out_dt)
    return dw.to(dtype=w_dtype) if dw.dtype != w_dtype else dw


def _use_eager_fastpath(x: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and x.is_cuda
        and (not _gluon_is_tracing_or_compiling())
        and (not isinstance(x, torch._subclasses.FakeTensor))
    )


# -----------------------------------------------------------------------------
# Deferred ring-seed publication (#935-5 / #962-3c: checkpoint replay branch consistency)
# -----------------------------------------------------------------------------
# A cold forward that seeds a ring site must NOT publish the seed before a non-reentrant
# activation-checkpoint replay of the same forward runs, otherwise the replay sees "seeded" and takes
# the delayed (headroom) branch -> different saved quantized operands than the original forward.
# Autograd Functions push a pending list around their forward quantizer calls; the exact path still
# writes the ring values but appends `(ring, site)` instead of marking; backward flushes the marks.
# Outside any pushed scope marking stays immediate (legacy behaviour for direct callers).
_GLUON_SEED_DEFER_TLS = threading.local()


def _gluon_seed_defer_push() -> list[tuple[torch.Tensor, int]] | None:
    if torch.compiler.is_compiling():
        return None
    stack = getattr(_GLUON_SEED_DEFER_TLS, "stack", None)
    if stack is None:
        stack = []
        _GLUON_SEED_DEFER_TLS.stack = stack
    pending: list[tuple[torch.Tensor, int]] = []
    stack.append(pending)
    return pending


def _gluon_seed_defer_pop(pending: list[tuple[torch.Tensor, int]] | None) -> None:
    if pending is None:
        return
    stack = getattr(_GLUON_SEED_DEFER_TLS, "stack", None)
    if stack and stack[-1] is pending:
        stack.pop()
    elif stack:
        for i in range(len(stack) - 1, -1, -1):
            if stack[i] is pending:
                del stack[i]
                break


def _gluon_make_ring_info(amax_ring: torch.Tensor) -> tuple[Any, ...]:
    return (
        weakref.ref(amax_ring.untyped_storage()),
        int(amax_ring.storage_offset()),
        tuple(int(s) for s in amax_ring.shape),
        tuple(int(s) for s in amax_ring.stride()),
        amax_ring.dtype,
        amax_ring.device,
    )


def _gluon_reconstruct_ring_from_info(info: tuple[Any, ...] | None) -> torch.Tensor | None:
    if info is None:
        return None
    st_ref, offset, shape, stride, dtype, dev = info[:6]
    st = st_ref()
    if st is None:
        return None
    with torch.inference_mode(False):
        t = torch.empty((0,), dtype=dtype, device=dev)
        t.set_(st, offset, shape, stride)
        return t


def _gluon_safe_tensor_version(t: torch.Tensor) -> int | None:
    if _gluon_is_fake_tensor(t) or ((not torch.compiler.is_compiling()) and t.is_inference()):
        return None
    try:
        return int(t._version)
    except RuntimeError:
        return None


def _gluon_mark_ring_seeded_safe(
    amax_ring: torch.Tensor, site_idx: int, *, allow_during_capture: bool = False
) -> None:
    """Mark `site_idx` seeded on `amax_ring` and register a storage finalizer so `data_ptr()` reuse never leaks (#1697-2).
    `allow_during_capture=True` is ONLY used when propagating an already-warm mask onto a temporary work clone (#1992-P1-3)."""
    if _gluon_is_fake_tensor(amax_ring) or ((not allow_during_capture) and _gluon_is_capturing(amax_ring)):
        return
    st = amax_ring.untyped_storage()
    rkey = _so_nv4m._ring_key(amax_ring)
    fset = _GLUON_RING_FINALIZED_KEYS.get(st)
    if fset is None:
        fset = set()
        _GLUON_RING_FINALIZED_KEYS[st] = fset
    if rkey not in fset:
        fset.add(rkey)
        weakref.finalize(st, _so_nv4m._RING_SEEDED_MASK.pop, rkey, None)
    _so_nv4m._mark_ring_site_seeded(amax_ring, int(site_idx))


def _gluon_clear_work_ring_seeded_cache(work_ring: torch.Tensor) -> None:
    if _gluon_is_fake_tensor(work_ring):
        return
    clear_fn = getattr(_so_nv4m, "_clear_ring_seeded_cache_for_view", None)
    if callable(clear_fn):
        clear_fn(work_ring)
    else:
        _so_nv4m._RING_SEEDED_MASK.pop(_so_nv4m._ring_key(work_ring), None)


def _gluon_register_ring_handle(amax_ring: torch.Tensor) -> int:
    global _GLUON_NEXT_RING_HANDLE
    if isinstance(amax_ring, torch._subclasses.FakeTensor) or amax_ring.numel() == 0:
        return 0
    existing = _GLUON_SNAP_TO_LIVE_RING.get(amax_ring.untyped_storage())
    base_ring = _gluon_reconstruct_ring_from_info(existing) if existing is not None else amax_ring
    if base_ring is None:
        base_ring = amax_ring
    st = base_ring.untyped_storage()
    info = _gluon_make_ring_info(base_ring)
    view_key = info[1:6]
    by_view = _GLUON_STORAGE_TO_RING_HANDLE.get(st)
    if by_view is None:
        by_view = {}
        _GLUON_STORAGE_TO_RING_HANDLE[st] = by_view
    h_existing = by_view.get(view_key)
    if h_existing is not None and h_existing in _GLUON_RING_HANDLES:
        _GLUON_RING_HANDLES[h_existing] = info
        return int(h_existing)
    if len(_GLUON_RING_HANDLES) >= 256:
        dead = [k for k, v in _GLUON_RING_HANDLES.items() if v[0]() is None]
        for k in dead:
            _GLUON_RING_HANDLES.pop(k, None)
    _GLUON_NEXT_RING_HANDLE = (_GLUON_NEXT_RING_HANDLE % 0x7FFFFFFE) + 1
    h_id = int(_GLUON_NEXT_RING_HANDLE)
    _GLUON_RING_HANDLES[h_id] = info
    by_view[view_key] = h_id
    return h_id


def _gluon_resolve_live_ring(snap: torch.Tensor) -> torch.Tensor | None:
    if isinstance(snap, torch._subclasses.FakeTensor) or snap.numel() == 0:
        return None
    st = snap.untyped_storage()
    smeta = _GLUON_SNAP_META.get(st)
    if smeta is not None and smeta[0] is not None:
        live_m = _gluon_reconstruct_ring_from_info(smeta[0])
        if live_m is not None:
            return live_m
    live = _gluon_reconstruct_ring_from_info(_GLUON_SNAP_TO_LIVE_RING.get(st))
    if live is not None:
        return live
    if (
        (not _gluon_is_capturing(snap))
        and snap.ndim == 2
        and int(snap.shape[0]) >= 2
        and int(snap.shape[1]) >= 3
    ):
        meta_cpu = snap[-1, :3].detach().to(device="cpu").tolist()
        if int(meta_cpu[1]) == _GLUON_BWD_SNAP_MAGIC:
            h_id = int(meta_cpu[0]) & 0xFFFFFFFF
            if h_id > 0:
                return _gluon_reconstruct_ring_from_info(_GLUON_RING_HANDLES.get(h_id))
    return None


def _gluon_mark_ring_site_seeded(amax_ring: torch.Tensor, site_idx: int) -> None:
    """Mark `site_idx` seeded now, or defer it via weakref storage info into the innermost pending list (`0` GPU syncs)."""
    s_i = int(site_idx)
    stack = getattr(_GLUON_SEED_DEFER_TLS, "stack", None)
    if stack:
        if not isinstance(amax_ring, torch._subclasses.FakeTensor):
            wref = weakref.ref(amax_ring)
            stack[-1].append(([*_gluon_make_ring_info(amax_ring), wref, None], s_i))
        return
    _gluon_mark_ring_seeded_safe(amax_ring, s_i)


def _gluon_stamp_seed_defer_versions(pending: list[Any] | None) -> None:
    """Record post-forward `_version` on each deferred ring (`0` GPU syncs) so `_gluon_seed_flush` detects mid-step resets."""
    if not pending:
        return
    for item, _ in pending:
        if isinstance(item, list) and len(item) >= 8:
            orig_t = item[6]() if callable(item[6]) else None
            item[7] = _gluon_safe_tensor_version(orig_t) if orig_t is not None else None


def _gluon_seed_flush(pending: list[Any] | None) -> None:
    """Publish deferred seed marks (`0` GPU syncs on normal steps; skips sites reset before `backward()`)."""
    if not pending:
        return
    for item, s_idx in pending:
        s_i = int(s_idx)
        if isinstance(item, list) and len(item) >= 8:
            orig_t = item[6]() if callable(item[6]) else None
            ver_after_fwd = item[7]
            ring = orig_t if orig_t is not None else _gluon_reconstruct_ring_from_info(tuple(item[:6]))
            if ring is not None and (not _gluon_is_capturing(ring)):
                cur_ver = _gluon_safe_tensor_version(orig_t) if orig_t is not None else None
                if ver_after_fwd is None or cur_ver is None or cur_ver != ver_after_fwd:
                    if 0 <= s_i < int(ring.shape[0]) and int(ring[s_i, 4].item()) == 0:
                        continue
                _gluon_mark_ring_seeded_safe(ring, s_i)
        else:
            ring = item if isinstance(item, torch.Tensor) else _gluon_reconstruct_ring_from_info(item)
            if ring is not None and (not _gluon_is_capturing(ring)):
                _gluon_mark_ring_seeded_safe(ring, s_i)
    pending.clear()


class _GluonSeedDeferScope:
    """`with _GluonSeedDeferScope() as pending:` -> defer seed marks issued inside into `pending`."""

    __slots__ = ("pending",)

    def __enter__(self) -> list[Any] | None:
        self.pending = _gluon_seed_defer_push()
        return self.pending

    def __exit__(self, *exc: Any) -> bool:
        _gluon_stamp_seed_defer_versions(self.pending)
        _gluon_seed_defer_pop(self.pending)
        return False


def _gluon_seed_defer_scope(save_bwd: bool = True) -> Any:
    """Eager grad-enabled: a deferring scope; under `torch.compile` or `not save_bwd` (incl. reentrant ckpt Pass 1): `nullcontext()`."""
    if torch.compiler.is_compiling() or (not save_bwd):
        return contextlib.nullcontext()
    return _GluonSeedDeferScope()


def _gluon_validate_ring(
    amax_ring: torch.Tensor,
    site_idx: int,
    n_sites_min: int = 0,
    dev: torch.device | None = None,
) -> None:
    """#983-3 / #1524-7: a ring passed to a quantizer/rotator must be contiguous int32 `[S, NVFP4_RING_SLOTS]`."""
    s_idx = int(site_idx)
    slots = _so_nv4m.NVFP4_RING_SLOTS
    if amax_ring.dtype != torch.int32 or amax_ring.ndim != 2 or int(amax_ring.shape[1]) != slots:
        raise ValueError(
            f"amax_ring must be int32 [S, {slots}], got {tuple(amax_ring.shape)} {amax_ring.dtype}"
        )
    if not amax_ring.is_contiguous():
        raise ValueError("amax_ring must be contiguous")
    if dev is not None and amax_ring.device != dev:
        raise ValueError(f"amax_ring device {amax_ring.device} != operand device {dev}")
    if s_idx < 0 or s_idx >= int(amax_ring.shape[0]) or int(amax_ring.shape[0]) < int(n_sites_min):
        raise ValueError(f"site_idx={s_idx} out of range for amax_ring.shape={tuple(amax_ring.shape)}")


def _gluon_ring_ok(amax_ring: torch.Tensor | None, max_site: int, dev: torch.device | None = None) -> bool:
    """True iff `amax_ring` is a usable contiguous `[S, NVFP4_RING_SLOTS]` int32 ring covering site `max_site`."""
    return (
        amax_ring is not None
        and amax_ring.dtype == torch.int32
        and amax_ring.ndim == 2
        and amax_ring.is_contiguous()
        and int(amax_ring.shape[1]) == _so_nv4m.NVFP4_RING_SLOTS
        and int(amax_ring.shape[0]) > int(max_site) >= 0
        and (dev is None or amax_ring.device == dev)
    )


def _gluon_propagate_autofunc_ring_meta(
    orig_r: torch.Tensor,
    new_r: torch.Tensor,
    extra_dict: Any = None,
) -> None:
    if (
        orig_r.ndim >= 1
        and new_r.ndim >= 1
        and int(orig_r.shape[0]) > 0
        and int(new_r.shape[0]) > 0
    ):
        _gluon_copy_seeded_mask_between_rings(orig_r, new_r)
    src_st = orig_r.untyped_storage()
    dst_st = new_r.untyped_storage()
    smeta = _GLUON_SNAP_META.get(src_st)
    if smeta is not None:
        _GLUON_SNAP_META[dst_st] = smeta
    linfo = _GLUON_SNAP_TO_LIVE_RING.get(src_st)
    if linfo is not None:
        _GLUON_SNAP_TO_LIVE_RING[dst_st] = linfo
    if extra_dict is not None:
        eval_m = extra_dict.get(src_st)
        if eval_m is not None:
            extra_dict[dst_st] = eval_m


def _gluon_recover_autofunc_seeded_mask(
    amax_ring: torch.Tensor,
    extra_dict: Any = None,
) -> None:
    """Propagate host seeded-site mask & ring metadata across `auto_functionalized(_v2)_dense` clones (`0` D2H syncs, CG-safe)."""
    if (
        (not isinstance(amax_ring, torch.Tensor))
        or _gluon_is_fake_tensor(amax_ring)
        or amax_ring.is_meta
    ):
        return
    if _so_nv4m._ring_key(amax_ring) in _so_nv4m._RING_SEEDED_MASK:
        return
    f = None
    try:
        t_ptr = amax_ring.untyped_storage().data_ptr()
        f = sys._getframe(1)
        for _ in range(16):
            if f is None:
                break
            cname = f.f_code.co_name
            if cname == "auto_functionalized_v2_dense":
                loc = f.f_locals
                bases = loc.get("_all_bases")
                new_bases = loc.get("all_bases_new")
                if isinstance(bases, (list, tuple)) and isinstance(new_bases, (list, tuple)):
                    for orig_b, new_b in zip(bases, new_bases):
                        if (
                            isinstance(orig_b, torch.Tensor)
                            and isinstance(new_b, torch.Tensor)
                            and (not _gluon_is_fake_tensor(orig_b))
                            and (not _gluon_is_fake_tensor(new_b))
                            and (not orig_b.is_meta)
                            and (not new_b.is_meta)
                            and new_b.untyped_storage().data_ptr() == t_ptr
                        ):
                            _gluon_propagate_autofunc_ring_meta(orig_b, amax_ring, extra_dict)
                            return
            elif cname == "auto_functionalized_dense":
                loc = f.f_locals
                kw_in = loc.get("kwargs")
                kw_new = loc.get("new_kwargs")
                if isinstance(kw_in, dict) and isinstance(kw_new, dict):
                    for k_nm, new_v in kw_new.items():
                        orig_v = kw_in.get(k_nm)
                        if (
                            isinstance(orig_v, torch.Tensor)
                            and isinstance(new_v, torch.Tensor)
                            and (not _gluon_is_fake_tensor(orig_v))
                            and (not _gluon_is_fake_tensor(new_v))
                            and (not orig_v.is_meta)
                            and (not new_v.is_meta)
                            and new_v.untyped_storage().data_ptr() == t_ptr
                        ):
                            _gluon_propagate_autofunc_ring_meta(orig_v, amax_ring, extra_dict)
                            return
            f = f.f_back
    except Exception:
        pass
    finally:
        del f


def _gluon_is_ring_site_seeded(amax_ring: torch.Tensor, site_idx: int) -> bool:
    """True iff `site_idx` is seeded, recovering seeded status across AOT Functionalization clones (#1615-B1-2d, #1999-P1-1)
    while honoring `_GluonSeedDeferScope`, CUDA-Graph capture, and `FakeTensor`."""
    if _gluon_is_fake_tensor(amax_ring) or amax_ring.is_meta:
        return False
    s_idx = int(site_idx)
    if _so_nv4m._is_ring_site_seeded(amax_ring, s_idx):
        return True
    _gluon_recover_autofunc_seeded_mask(amax_ring)
    if _so_nv4m._is_ring_site_seeded(amax_ring, s_idx):
        return True
    stack = getattr(_GLUON_SEED_DEFER_TLS, "stack", None)
    if (
        stack
        or _gluon_is_checkpoint_recomputing()
        or _gluon_is_capturing(amax_ring)
    ):
        return False
    if int(amax_ring[s_idx, 4].item()) > 0:
        _gluon_mark_ring_seeded_safe(amax_ring, s_idx)
        return True
    return False


# -----------------------------------------------------------------------------
# Invocation-local `_CheckpointFrame` FIFO replay + stream-captured GPU seed (#1524-2, #1524-3, #1615-B1-2a/b)
# -----------------------------------------------------------------------------
_GLUON_CKPT_FRAME_CLS: Any = getattr(_torch_ckpt, "_CheckpointFrame", None)
_GLUON_CKPT_IMPL_CODE: Any = getattr(getattr(_torch_ckpt, "_checkpoint_impl", None), "__code__", None)
_GLUON_REENTRANT_CKPT_CLS: Any = getattr(_torch_ckpt, "CheckpointFunction", None)
_GLUON_REENTRANT_FWD_CODE: Any = getattr(getattr(_GLUON_REENTRANT_CKPT_CLS, "forward", None), "__code__", None)
_GLUON_REENTRANT_BWD_CODE: Any = getattr(getattr(_GLUON_REENTRANT_CKPT_CLS, "backward", None), "__code__", None)
_GLUON_CKPT_FRAME_TAPES: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()


def _gluon_active_ckpt_stack() -> list[tuple[Any, bool, Any]]:
    """Return ordered outer->inner `[(checkpoint_frame_or_ctx, is_recomputing, gid_key), ...]` across nested
    `checkpoint(..., use_reentrant=False)` AND `checkpoint(..., use_reentrant=True)` scopes (#1615-B1-2a, #1680-2).
    Fast C++ O(1) exit on normal non-checkpointed grad-enabled training forwards."""
    if torch.compiler.is_compiling():
        return []
    top_fn = getattr(getattr(torch._C, "_autograd", None), "_top_saved_tensors_default_hooks", None)
    top: Any = None
    if callable(top_fn):
        try:
            top = top_fn(True)
        except Exception:
            top = None
    tid_fn = getattr(torch._C, "_current_graph_task_id", None)
    cur_tid = int(tid_fn()) if callable(tid_fn) else -1

    inner_to_outer: list[tuple[Any, bool, Any]] = []
    seen_frames: set[int] = set()
    seen_inner_bwd = False
    f = gen = gi = nf = uf = rc = None
    try:
        try:
            f = sys._getframe(1)
        except Exception:
            f = None
        while f is not None:
            code = f.f_code
            if _GLUON_CKPT_FRAME_CLS is not None and code is _GLUON_CKPT_IMPL_CODE:
                gen = f.f_locals.get("gen")
                gi = getattr(gen, "gi_frame", None) if gen is not None else None
                nf = gi.f_locals.get("new_frame") if gi is not None else None
                if isinstance(nf, _GLUON_CKPT_FRAME_CLS) and id(nf) not in seen_frames:
                    seen_frames.add(id(nf))
                    inner_to_outer.append((nf, False, -1))
                seen_inner_bwd = False
            elif _GLUON_CKPT_FRAME_CLS is not None and code.co_name == "unpack_hook":
                uf = f.f_locals.get("frame")
                if isinstance(uf, _GLUON_CKPT_FRAME_CLS) and id(uf) not in seen_frames:
                    seen_frames.add(id(uf))
                    gid = f.f_locals.get("gid", None)
                    if gid is None:
                        gid = cur_tid
                    inner_to_outer.append((uf, True, gid))
                seen_inner_bwd = False
            elif _GLUON_REENTRANT_FWD_CODE is not None and code is _GLUON_REENTRANT_FWD_CODE:
                rc = f.f_locals.get("ctx")
                if rc is not None and bool(getattr(rc, "next_functions", ())) and id(rc) not in seen_frames:
                    seen_frames.add(id(rc))
                    inner_to_outer.append((rc, False, -1))
                seen_inner_bwd = False
            elif _GLUON_REENTRANT_BWD_CODE is not None and code is _GLUON_REENTRANT_BWD_CODE:
                if (
                    (not seen_inner_bwd)
                    and ("outputs" not in f.f_locals)
                    and ("outputs_with_grad" not in f.f_locals)
                ):
                    rc = f.f_locals.get("ctx")
                    if rc is not None and id(rc) not in seen_frames:
                        seen_frames.add(id(rc))
                        inner_to_outer.append((rc, True, cur_tid))
                seen_inner_bwd = False
            elif code.co_name == "backward":
                seen_inner_bwd = True
            f = f.f_back
    finally:
        f = gen = gi = nf = uf = rc = None
    if inner_to_outer:
        inner_to_outer.reverse()
        return inner_to_outer
    if not top or _GLUON_CKPT_FRAME_CLS is None:
        return []

    # Fallback for custom `_checkpoint_without_reentrant_generator` callers not going through `_checkpoint_impl`.
    if not getattr(top[0], "_checkpoint_internal", False):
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
        if isinstance(v, _GLUON_CKPT_FRAME_CLS):
            frame_pass1 = v
        elif isinstance(v, weakref.ReferenceType):
            deref = v()
            if isinstance(deref, _GLUON_CKPT_FRAME_CLS):
                frame_recomp = deref
        elif isinstance(v, int):
            gid_val = v
    if frame_recomp is not None:
        if gid_val is None:
            tid_fn = getattr(torch._C, "_current_graph_task_id", None)
            gid_val = int(tid_fn()) if callable(tid_fn) else -1
        return [(frame_recomp, True, gid_val)]
    if frame_pass1 is not None:
        return [(frame_pass1, False, -1)]
    return []


def _gluon_is_checkpoint_recomputing() -> bool:
    if torch.compiler.is_compiling():
        return False
    for _, recomp, _ in _gluon_active_ckpt_stack():
        if recomp:
            return True
    return bool(_so_nv4m._is_checkpoint_recomputing())


def _gluon_grad_or_reentrant_fwd(grad_enabled: bool) -> bool:
    """True when `grad_enabled` is True OR when inside Pass 1 of a grad-attached `checkpoint(..., use_reentrant=True)`
    (which temporarily disables `torch.is_grad_enabled()`, #1680-2)."""
    if grad_enabled or torch.compiler.is_compiling():
        return bool(grad_enabled)
    return any(not recomp for _, recomp, _ in _gluon_active_ckpt_stack())


def _gluon_in_reentrant_ckpt_bwd() -> bool:
    if torch.compiler.is_compiling() or _GLUON_REENTRANT_CKPT_CLS is None:
        return False
    return any(recomp and not isinstance(fr, _GLUON_CKPT_FRAME_CLS) for fr, recomp, _ in _gluon_active_ckpt_stack())


_SAC_CACHING_CLS: Any = getattr(_torch_ckpt, "_CachingTorchDispatchMode", None)
_SAC_CACHED_CLS: Any = getattr(_torch_ckpt, "_CachedTorchDispatchMode", None)
_SAC_CONSUMED_SENTINEL: Any = getattr(_torch_ckpt, "_CONSUMED", None)


def _gluon_collect_sac_storages_from_obj(obj: Any, out_sids: set[int], seen: set[int], depth: int = 0) -> None:
    if obj is None or depth > 6 or id(obj) in seen:
        return
    seen.add(id(obj))
    if (_SAC_CACHED_CLS is not None and isinstance(obj, _SAC_CACHED_CLS)) or (
        _SAC_CACHING_CLS is not None and isinstance(obj, _SAC_CACHING_CLS)
    ):
        st = getattr(obj, "storage", None)
        if isinstance(st, dict):
            out_sids.add(id(st))
        return
    if isinstance(obj, (tuple, list, set, frozenset, contextlib.ExitStack)):
        items = getattr(obj, "_exit_callbacks", ()) if isinstance(obj, contextlib.ExitStack) else obj
        for it in items:
            _gluon_collect_sac_storages_from_obj(it, out_sids, seen, depth + 1)
        return
    if isinstance(obj, dict):
        for dv in obj.values():
            _gluon_collect_sac_storages_from_obj(dv, out_sids, seen, depth + 1)
        return
    if isinstance(obj, types.MethodType):
        _gluon_collect_sac_storages_from_obj(obj.__self__, out_sids, seen, depth + 1)
        return
    if isinstance(obj, functools.partial):
        _gluon_collect_sac_storages_from_obj(obj.func, out_sids, seen, depth + 1)
        _gluon_collect_sac_storages_from_obj(obj.args, out_sids, seen, depth + 1)
        _gluon_collect_sac_storages_from_obj(obj.keywords, out_sids, seen, depth + 1)
        return
    gen = getattr(obj, "gen", None)
    gi_fr = getattr(gen, "gi_frame", None) if gen is not None else None
    if gi_fr is not None:
        for gv in gi_fr.f_locals.values():
            _gluon_collect_sac_storages_from_obj(gv, out_sids, seen, depth + 1)
    fn_attr = getattr(obj, "func", None)
    if fn_attr is not None:
        _gluon_collect_sac_storages_from_obj(fn_attr, out_sids, seen, depth + 1)
        _gluon_collect_sac_storages_from_obj(getattr(obj, "args", None), out_sids, seen, depth + 1)
        _gluon_collect_sac_storages_from_obj(getattr(obj, "keywords", None), out_sids, seen, depth + 1)
    cells = getattr(obj, "__closure__", None)
    if cells:
        for cell in cells:
            try:
                cv = cell.cell_contents
            except ValueError:
                continue
            _gluon_collect_sac_storages_from_obj(cv, out_sids, seen, depth + 1)
    if not isinstance(obj, (type, types.ModuleType, torch.Tensor, nn.Module)):
        inst_d = getattr(obj, "__dict__", None)
        if isinstance(inst_d, dict):
            for iv in inst_d.values():
                _gluon_collect_sac_storages_from_obj(iv, out_sids, seen, depth + 1)
        slots = getattr(type(obj), "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        if isinstance(slots, (tuple, list)):
            for sl in slots:
                if isinstance(sl, str) and sl not in ("__dict__", "__weakref__") and hasattr(obj, sl):
                    _gluon_collect_sac_storages_from_obj(getattr(obj, sl), out_sids, seen, depth + 1)


def _gluon_capture_sac_tags_by_frame(stack: list[tuple[Any, bool, Any]]) -> list[tuple[tuple[Any, Any, int], ...]]:
    """Capture active `_CachingTorchDispatchMode` `(storage, key, idx)` tags scoped strictly to their owning
    checkpoint frame `stack[j]` (`m_idx == j`, #1883-3a, #1886-1, #1904-3, #1905-1, #1915-3, #1920-1,2)."""
    n_fr = len(stack)
    if n_fr == 0 or _SAC_CACHING_CLS is None or torch.compiler.is_compiling():
        return [() for _ in range(n_fr)]

    sid_to_owner: dict[int, int] = {}
    for idx_f, (fr, _, _) in enumerate(stack):
        sids_f: set[int] = set()
        recomp_fn = getattr(fr, "recompute_fn", None)
        if recomp_fn is not None:
            _gluon_collect_sac_storages_from_obj(recomp_fn, sids_f, set())
        for sid in sids_f:
            sid_to_owner[sid] = idx_f

    raw_tags: list[tuple[int, Any, Any, int]] = []
    seen_tags: set[tuple[int, Any, int]] = set()
    local_sid_owner: dict[int, int] = {}
    seen_lv: set[int] = set()
    cur_depth = n_fr - 1
    f = gen = gi = nf = uf = rc = m = None
    try:
        try:
            f = sys._getframe(1)
        except Exception:
            f = None
        while f is not None:
            code = f.f_code
            matched_boundary = False
            if cur_depth >= 0:
                target_fr = stack[cur_depth][0]
                if _GLUON_CKPT_FRAME_CLS is not None and code is _GLUON_CKPT_IMPL_CODE:
                    gen = f.f_locals.get("gen")
                    gi = getattr(gen, "gi_frame", None) if gen is not None else None
                    nf = gi.f_locals.get("new_frame") if gi is not None else None
                    if nf is target_fr:
                        matched_boundary = True
                elif _GLUON_CKPT_FRAME_CLS is not None and code.co_name == "unpack_hook":
                    uf = f.f_locals.get("frame")
                    if uf is target_fr:
                        matched_boundary = True
                elif _GLUON_REENTRANT_FWD_CODE is not None and code is _GLUON_REENTRANT_FWD_CODE:
                    rc = f.f_locals.get("ctx")
                    if rc is target_fr:
                        matched_boundary = True
                elif _GLUON_REENTRANT_BWD_CODE is not None and code is _GLUON_REENTRANT_BWD_CODE:
                    rc = f.f_locals.get("ctx")
                    if rc is target_fr:
                        matched_boundary = True
            if matched_boundary:
                cur_depth -= 1
            elif code.co_name == "__torch_dispatch__":
                m = f.f_locals.get("self")
                if isinstance(m, _SAC_CACHING_CLS) and "key" in f.f_locals and "idx" in f.f_locals:
                    st = getattr(m, "storage", None)
                    if isinstance(st, dict):
                        sid = id(st)
                        k_op = f.f_locals["key"]
                        i_op = int(f.f_locals["idx"])
                        t_key = (sid, k_op, i_op)
                        if t_key not in seen_tags:
                            seen_tags.add(t_key)
                            raw_tags.append((sid, st, k_op, i_op))
            elif (
                raw_tags
                and 0 <= cur_depth < n_fr
                and ("/torch/" not in code.co_filename)
                and (not code.co_filename.endswith("contextlib.py"))
            ):
                for lv in f.f_locals.values():
                    if lv is not None and not isinstance(lv, (int, float, bool, str, bytes, torch.Tensor, nn.Module)):
                        sids_lv: set[int] = set()
                        _gluon_collect_sac_storages_from_obj(lv, sids_lv, seen_lv)
                        for sid_l in sids_lv:
                            if sid_l not in sid_to_owner:
                                local_sid_owner.setdefault(sid_l, cur_depth)
            f = f.f_back
    finally:
        f = gen = gi = nf = uf = rc = m = None

    if not raw_tags:
        return [() for _ in range(n_fr)]
    buckets: list[list[tuple[Any, Any, int]]] = [[] for _ in range(n_fr)]
    for sid, st, k_op, i_op in raw_tags:
        owner_k = sid_to_owner.get(sid, local_sid_owner.get(sid, n_fr - 1))
        if 0 <= owner_k < n_fr:
            buckets[owner_k].append((st, k_op, i_op))
    return [tuple(b) for b in buckets]


def _gluon_snapshot_pre_consumed(records: list[Any]) -> set[tuple[int, Any, int]]:
    out: set[tuple[int, Any, int]] = set()
    if _SAC_CONSUMED_SENTINEL is None:
        return out
    for rec in records:
        rec_sac = rec[4] if len(rec) == 5 else ()
        for st, k_op, i_op in rec_sac:
            f_st = st.get(k_op) if isinstance(st, dict) else None
            if isinstance(f_st, dict) and (f_st.get(i_op) is _SAC_CONSUMED_SENTINEL):
                out.add((id(st), k_op, i_op))
    return out


def _gluon_is_sac_consumed(
    sac_tags: tuple[tuple[Any, Any, int], ...],
    pre_consumed: set[tuple[int, Any, int]] | None = None,
) -> bool:
    if not sac_tags or _SAC_CONSUMED_SENTINEL is None:
        return False
    for st, k_op, i_op in sac_tags:
        if pre_consumed is not None and (id(st), k_op, i_op) in pre_consumed:
            continue
        f_st = st.get(k_op) if isinstance(st, dict) else None
        if isinstance(f_st, dict) and (f_st.get(i_op) is _SAC_CONSUMED_SENTINEL):
            return True
    return False


def _gluon_ckpt_draw_or_replay(
    any_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    gpu_seed_dev: torch.device | None,
    extra_state: Any = None,
    *,
    ring_to_snap: torch.Tensor | None = None,
) -> tuple[int, torch.Tensor | None, bool, Any, torch.Tensor | None]:
    """Draw `(eff_seed, gpu_seed_buf, is_recomputing, extra_state, ring_snap)` on pass 1 (snapshotting GPU seed +
    warm ring slot on the issuing stream) and replay in FIFO order across arbitrary nested & SAC checkpoints (#1615-B1-2a/b, #1883-3a)."""
    stack = _gluon_active_ckpt_stack()
    recomp_idx: int | None = None
    for idx_s in range(len(stack) - 1, -1, -1):
        if stack[idx_s][1]:
            recomp_idx = idx_s
            break
    if recomp_idx is not None:
        r_frame, _, r_gid = stack[recomp_idx]
        tape = _GLUON_CKPT_FRAME_TAPES.get(r_frame)
        if tape is not None:
            cur = int(tape["cursors"][r_gid])
            records = tape["records"]
            pre_map = tape.setdefault("pre_consumed", {})
            if cur == 0:
                pre_c = _gluon_snapshot_pre_consumed(records)
                pre_map[r_gid] = pre_c
            else:
                pre_c = pre_map.get(r_gid)
            while cur < len(records):
                rec = records[cur]
                cur += 1
                tape["cursors"][r_gid] = cur
                if cur >= len(records):
                    pre_map.pop(r_gid, None)
                if len(rec) == 5:
                    rec_seed, rec_gpu_buf, rec_extra, rec_ring_snap, rec_sac = rec
                else:
                    rec_seed, rec_gpu_buf, rec_extra, rec_ring_snap = rec
                    rec_sac = ()
                if _gluon_is_sac_consumed(rec_sac, pre_c):
                    for k_in in range(recomp_idx + 1, len(stack)):
                        inner_frame, inner_recomp, _ = stack[k_in]
                        if (not inner_recomp) and (
                            _GLUON_CKPT_FRAME_CLS is None or not isinstance(inner_frame, _GLUON_CKPT_FRAME_CLS)
                        ):
                            itape = _GLUON_CKPT_FRAME_TAPES.get(inner_frame)
                            if itape is None:
                                itape = {"records": [], "cursors": defaultdict(int)}
                                _GLUON_CKPT_FRAME_TAPES[inner_frame] = itape
                            itape["records"].append((rec_seed, rec_gpu_buf, rec_extra, rec_ring_snap, ()))
                    continue
                live_sac_by_fr = _gluon_capture_sac_tags_by_frame(stack) if (recomp_idx + 1 < len(stack)) else None
                for k_in in range(recomp_idx + 1, len(stack)):
                    inner_frame, inner_recomp, _ = stack[k_in]
                    if not inner_recomp:
                        itape = _GLUON_CKPT_FRAME_TAPES.get(inner_frame)
                        if itape is None:
                            itape = {"records": [], "cursors": defaultdict(int)}
                            _GLUON_CKPT_FRAME_TAPES[inner_frame] = itape
                        in_sac = live_sac_by_fr[k_in] if live_sac_by_fr is not None else ()
                        itape["records"].append((rec_seed, rec_gpu_buf, rec_extra, rec_ring_snap, in_sac))
                return int(rec_seed), rec_gpu_buf, True, rec_extra, rec_ring_snap
        is_recomp_fb = True
    else:
        is_recomp_fb = _gluon_is_checkpoint_recomputing()

    eff_seed = int(_so_nv4m._next_sr_seed()) if (any_sr and auto_sr and (not is_recomp_fb)) else int(sr_seed)
    gpu_buf = (
        _gluon_up_gpu_sr_seed_buf(gpu_seed_dev)
        if (gpu_seed_dev is not None and gpu_seed_dev.type == "cuda")
        else None
    )
    ring_snap: torch.Tensor | None = None
    if stack and (not is_recomp_fb):
        with torch.inference_mode(False):
            gpu_snap = gpu_buf.clone() if gpu_buf is not None else None
            ring_snap = ring_to_snap.clone() if ring_to_snap is not None else None
        sac_by_fr = _gluon_capture_sac_tags_by_frame(stack)
        for idx_p1, (p1_frame, p1_recomp, _) in enumerate(stack):
            if not p1_recomp:
                ptape = _GLUON_CKPT_FRAME_TAPES.get(p1_frame)
                if ptape is None:
                    ptape = {"records": [], "cursors": defaultdict(int)}
                    _GLUON_CKPT_FRAME_TAPES[p1_frame] = ptape
                ptape["records"].append((eff_seed, gpu_snap, extra_state, ring_snap, sac_by_fr[idx_p1]))
        gpu_buf = gpu_snap
    return eff_seed, gpu_buf, is_recomp_fb, extra_state, ring_snap


# #935-8: a normalized 16-point Hadamard (`|Q16_ij| = 1/4`) amplifies a block's max by up to 4x
# (e.g. sign-matched input -> `[4, 0, ..., 0]`), so the cold/exact global scale must use 4x the
# pre-RHT amax (upstream used 2.5x, clipping representable blocks to 2.5).
GLUON_EXACT_RHT_AMAX_MULT: float = 4.0
GLUON_FORCE_LEGACY_IS_WEIGHT_BF16: bool = True


def _gluon_fwd_col_sr(use_bwd_sr: bool) -> bool:
    """Upstream Gen 10 (`bb0530a`) CroissAttn Gap #1: SR on forward-saved NVFP4 COL operands whenever
    `use_bwd_sr` (kill switch `SECOND_OPT_NVFP4_FWD_COL_SR=0` / `set_nvfp4_fwd_col_sr(False)`). Lab paths that
    intercept the native MLP/QKV/linear must honor it too (#1266 guardrail). False on older upstream."""
    fn = getattr(_so_nv4m, "_fwd_col_sr", None)
    return bool(fn(bool(use_bwd_sr))) if callable(fn) else False


def _gluon_up_sr_col_kw(use_sr_col: bool) -> dict[str, Any]:
    """`use_sr_col=True` kwarg for upstream ops only when requested (keeps pre-Gen-10 upstream callable)."""
    return {"use_sr_col": True} if use_sr_col else {}


# Import-time upstream `b6a1e0c` feature-detection constants (zero `inspect.signature` in Dynamo-traced paths!).
_GLUON_LAUNCH_SL_HAS_IS_WEIGHT: bool = "is_weight" in inspect.signature(_so_nv4m._launch_single_load_cuda).parameters
_GLUON_LAUNCH_SL_HAS_USE_GPU_SEED: bool = (
    "use_gpu_seed" in inspect.signature(_so_nv4m._launch_single_load_cuda).parameters
)
_GLUON_PY_IMPL_HAS_IS_WEIGHT: bool = "is_weight" in inspect.signature(_so_nv4m._nvfp4_single_load_pytorch_impl).parameters
_GLUON_DUAL_AUTO_SR_HAS_IS_WEIGHT: bool = (
    "is_weight"
    in inspect.signature(
        getattr(_so_nv4m._nvfp4_quant_dual_auto_sr_v1, "_init_fn", _so_nv4m._nvfp4_quant_dual_auto_sr_v1)
    ).parameters
)
_GLUON_DELAYED_V1_HAS_IS_WEIGHT: bool = (
    "is_weight"
    in inspect.signature(
        getattr(_so_nv4m._nvfp4_single_load_delayed_v1, "_init_fn", _so_nv4m._nvfp4_single_load_delayed_v1)
    ).parameters
)
_GLUON_QKV_B3_HAS_IS_WEIGHT: bool = bool(_HAS_TRITON) and (
    "IS_WEIGHT"
    in (
        getattr(getattr(_so_nv4q, "_wave7_nvfp4_batched3_128x128_kernel", None), "arg_names", None)
        or getattr(getattr(getattr(_so_nv4q, "_wave7_nvfp4_batched3_128x128_kernel", None), "fn", None), "arg_names", None)
        or ()
    )
)


@torch._dynamo.assume_constant_result
def _gluon_has_up_gpu_sr_seed() -> bool:
    """True iff upstream `second_opt.vos.nvfp4_mlp` provides `b6a1e0c` `_get_gpu_sr_seed_buf`."""
    return callable(getattr(_so_nv4m, "_get_gpu_sr_seed_buf", None))


_CUDART_EXCHANGE_CAPTURE_MODE: Any = None


def _gluon_alloc_zero_i32_capture_safe(device: torch.device) -> torch.Tensor:
    """Allocate a zero-initialized `int32[1]` tensor on `device` even during active CUDA stream capture
    (`#1694-2b`: zero uninitialized GPU seed reads AND zero graph-recorded `cudaMemsetAsync`; FakeTensor-safe `#1992-P1-5`)."""
    global _CUDART_EXCHANGE_CAPTURE_MODE
    if _gluon_in_fake_tensor_mode() or (not torch.cuda.is_available()):
        return torch.zeros((1,), device=device, dtype=torch.int32)
    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    if dev_idx < 0 or dev_idx >= int(torch.cuda.device_count()):
        return torch.zeros((1,), device=device, dtype=torch.int32)
    device = torch.device("cuda", dev_idx)
    if not _gluon_is_capturing(device):
        with torch.cuda.device(device):
            return torch.zeros((1,), device=device, dtype=torch.int32)
    if _CUDART_EXCHANGE_CAPTURE_MODE is None:
        try:
            fn = ctypes.CDLL("libcudart.so").cudaThreadExchangeStreamCaptureMode
            fn.argtypes = [ctypes.POINTER(ctypes.c_int)]
            fn.restype = ctypes.c_int
            _CUDART_EXCHANGE_CAPTURE_MODE = fn
        except Exception:
            _CUDART_EXCHANGE_CAPTURE_MODE = False
    mode = ctypes.c_int(2)  # cudaStreamCaptureModeRelaxed = 2
    exchanged = False
    if callable(_CUDART_EXCHANGE_CAPTURE_MODE):
        exchanged = int(_CUDART_EXCHANGE_CAPTURE_MODE(ctypes.byref(mode))) == 0
    try:
        with torch.cuda.device(device):
            side_s = _GLUON_CAPTURE_SIDE_STREAMS.get(dev_idx)
            if side_s is None:
                side_s = torch.cuda.Stream(device=device)
                _GLUON_CAPTURE_SIDE_STREAMS[dev_idx] = side_s
            with torch.cuda.stream(side_s):
                buf = torch.zeros((1,), device=device, dtype=torch.int32)
            side_s.synchronize()
            return buf
    finally:
        if exchanged and callable(_CUDART_EXCHANGE_CAPTURE_MODE):
            _CUDART_EXCHANGE_CAPTURE_MODE(ctypes.byref(mode))


def _gluon_up_gpu_sr_seed_buf(device: torch.device) -> torch.Tensor | None:
    """Return upstream's per-device `int32[1]` GPU SR seed buffer (`b6a1e0c`), pre-initializing outside
    `inference_mode` (#1617-3), zero-initialized on a relaxed side stream on cold capture (#1694-2b),
    and never caching `FakeTensor`s (#1992-P1-5)."""
    if (not _gluon_has_up_gpu_sr_seed()) or _gluon_in_fake_tensor_mode() or (not torch.cuda.is_available()):
        return None
    device = torch.device(device)
    if device.type != "cuda":
        return None
    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    if dev_idx < 0 or dev_idx >= int(torch.cuda.device_count()):
        return None
    device = torch.device("cuda", dev_idx)
    up_bufs = getattr(_so_nv4m, "_GPU_SR_SEED_BUFS", None)
    if _gluon_is_tracing_or_compiling():
        if isinstance(up_bufs, dict):
            buf = up_bufs.get(dev_idx)
            if buf is not None and (not _gluon_is_fake_tensor(buf)) and buf.device == device:
                return buf
        return None
    if isinstance(up_bufs, dict):
        buf = up_bufs.get(dev_idx)
        if buf is not None and (not _gluon_is_fake_tensor(buf)) and buf.device == device and (not buf.is_inference()):
            return buf
        with torch.inference_mode(False):
            buf = _gluon_alloc_zero_i32_capture_safe(device)
            if not _gluon_is_fake_tensor(buf):
                up_bufs[dev_idx] = buf
            return buf
    with torch.inference_mode(False):
        return _so_nv4m._get_gpu_sr_seed_buf(device)


def _gluon_advance_up_gpu_sr_seed(device: torch.device, buf_override: torch.Tensor | None = None) -> None:
    """Advance `buf_override` (or upstream's per-device GPU SR seed buffer, pre-initialized cold-capture-safely)."""
    buf = buf_override if buf_override is not None else _gluon_up_gpu_sr_seed_buf(device)
    if buf is None or (not buf.is_cuda):
        return
    adv_kern = getattr(_so_nv4m, "_advance_gpu_sr_seed_kernel", None)
    if _HAS_TRITON and adv_kern is not None:
        _gluon_fast_triton_launch(
            adv_kern,
            ("gluon_sr_adv", buf.device.index, _gluon_ptr_aligned16(buf)),
            (1,),
            (buf,),
            {"num_warps": 1},
            buf.device,
            skip_align_indices=(0,),
        )
        return
    adv_fn = getattr(_so_nv4m, "_advance_gpu_sr_seed", None)
    if callable(adv_fn):
        with torch.inference_mode(False):
            adv_fn(buf.device)


@torch._dynamo.assume_constant_result
def _gluon_kernel_has_arg(kernel_attr: str, arg_name: str) -> bool:
    """Check whether `_so_nv4m.<kernel_attr>` declares `arg_name` (supports both `bb0530a` and `b6a1e0c`)."""
    if not _HAS_TRITON:
        return False
    k = getattr(_so_nv4m, kernel_attr, None)
    names = getattr(k, "arg_names", None) or getattr(getattr(k, "fn", None), "arg_names", None) or ()
    return arg_name in names


def _gluon_up_dual_is_weight_kw(is_weight: bool) -> dict[str, Any]:
    return {"is_weight": True} if (is_weight and _GLUON_DUAL_AUTO_SR_HAS_IS_WEIGHT) else {}


def _gluon_up_delayed_is_weight_kw(is_weight: bool) -> dict[str, Any]:
    return {"is_weight": True} if (is_weight and _GLUON_DELAYED_V1_HAS_IS_WEIGHT) else {}


def _gluon_sr_col_kernel_kw(use_sr_col: bool) -> dict[str, Any]:
    """`SR_COL` constexpr for upstream single-load kernels only when requested (pre-Gen-10 lacks it)."""
    return {"SR_COL": True} if use_sr_col else {}


def _gluon_rtn_occupancy_kw(num_warps: int, any_sr: bool) -> dict[str, Any]:
    """Mirror upstream `_rtn_occupancy_kw` (`maxnreg=168` on 4-warp RTN -> 3 CTAs/SM, 0 spills on `sm_103`)."""
    fn = getattr(_so_nv4m, "_rtn_occupancy_kw", None)
    return dict(fn(int(num_warps), bool(any_sr))) if callable(fn) else {}


def _gluon_empty_nvfp4_outputs(
    R: int,
    C: int,
    need_row: bool,
    need_col: bool,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-row / no-axis NVFP4 output tuple matching `register_fake` shapes & strides (#1506 `(0, 64)`)."""
    if R == 0 or not (need_row or need_col):
        return (
            torch.empty((0, C // 2) if (need_row and R == 0 and C > 0) else (0,), device=dev, dtype=torch.float4_e2m1fn_x2)
            if (need_row and (need_row or need_col))
            else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0, _ceil_div(C, 64) * 4) if (need_row and R == 0 and C > 0) else (0,), device=dev, dtype=torch.float8_e4m3fn)
            if (need_row and (need_row or need_col))
            else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((C, 0) if (need_col and R == 0 and C > 0) else (0,), device=dev, dtype=torch.float4_e2m1fn_x2)
            if (need_col and (need_row or need_col))
            else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            torch.empty((_ceil_div(C, 128) * 128, 0) if (need_col and R == 0 and C > 0) else (0,), device=dev, dtype=torch.float8_e4m3fn)
            if (need_col and (need_row or need_col))
            else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.full((1,), 1e-12, device=dev, dtype=torch.float32),
        )
    raise AssertionError("unreachable")


def _gluon_launch_up_single_load_raw(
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
    use_sr_col: bool,
    is_weight: bool,
    use_gpu_seed: bool,
    sr_seed_buf_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch `_so_nv4m._nvfp4_single_load_128x128_kernel` with explicit `sr_seed_buf` override support."""
    dev = xc.device
    is_w = bool(is_weight)
    sr_col_eff = bool(use_sr_col and need_col)
    any_sr = bool(use_sr) or sr_col_eff
    sl_has_sr_ptr = _gluon_kernel_has_arg("_nvfp4_single_load_128x128_kernel", "sr_seed_ptr")
    sl_has_iw = _gluon_kernel_has_arg("_nvfp4_single_load_128x128_kernel", "IS_WEIGHT")
    # When `use_rht=True`, `val0.to(tl.bfloat16)` already rounds in-register on both `bb0530a` and `b6a1e0c` (0 HBM copy!);
    # only `use_rht=False` on legacy `bb0530a` lacks in-register BF16 rounding.
    if GLUON_FORCE_LEGACY_IS_WEIGHT_BF16 and is_w and fm == 0 and xc.dtype == torch.float32 and (not sl_has_iw) and (not use_rht):
        xc = xc.to(torch.bfloat16)
        dac = xc
    if xc.is_cuda and (not _gluon_ptr_aligned16(xc)):
        xc = xc.clone()
    if fm == 2 and dac.is_cuda and (not _gluon_ptr_aligned16(dac)):
        dac = dac.clone()
    R, C = int(xc.shape[0]), int(xc.shape[1])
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
        q_row_u8 = _gluon_empty_sentinel(dev, torch.uint8)
        s_row_u8 = _gluon_empty_sentinel(dev, torch.uint8)
    if need_col:
        q_col_u8 = torch.empty((C, R_pad // 2), device=dev, dtype=torch.uint8)
        s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8)
    else:
        q_col_u8 = _gluon_empty_sentinel(dev, torch.uint8)
        s_col_u8 = _gluon_empty_sentinel(dev, torch.uint8)
    q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
    s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
    q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
    s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
    q64_mat = _gluon_get_rht64_bf16(dev) if use_rht else xc
    use_ptx = is_gluon_sm103_available(dev)
    nw = 8 if (fm == 2 or not use_rht) else 4
    eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if any_sr else 0
    gpu_sr_on = bool(use_gpu_seed and any_sr and sl_has_sr_ptr)
    if sl_has_sr_ptr:
        if gpu_sr_on and sr_seed_buf_override is not None:
            sr_seed_buf = sr_seed_buf_override
        elif gpu_sr_on:
            up_sb = _gluon_up_gpu_sr_seed_buf(dev)
            sr_seed_buf = up_sb if up_sb is not None else amax_slot
        else:
            sr_seed_buf = amax_slot
        r_args: tuple[Any, ...] = (
            xc, dac, q64_mat, amax_slot, next_slot, s_global,
            q_row_u16, s_row_u32, q_col_u16, s_col_u32, sr_seed_buf,
            R, R_pad, C, num_c_atoms, num_r_atoms, eff_seed_i, float(scale_mult),
        )
        sl_skip_align: tuple[int, ...] = (3, 4, 10)
        sl_skip_eq1: tuple[int, ...] = (16,)
        sr_align = _gluon_ptr_aligned16(sr_seed_buf)
    else:
        r_args = (
            xc, dac, q64_mat, amax_slot, next_slot, s_global,
            q_row_u16, s_row_u32, q_col_u16, s_col_u32,
            R, R_pad, C, num_c_atoms, num_r_atoms, eff_seed_i, float(scale_mult),
        )
        sl_skip_align = (3, 4)
        sl_skip_eq1 = (15,)
        sr_align = True
    slot_align_tag = (_gluon_ptr_aligned16(amax_slot), _gluon_ptr_aligned16(next_slot), sr_align)
    # #1541: omit `maxnreg=168` when `xc.dtype == torch.float16` (12 B spill at nw=4 RTN; 0/0 B at 177 regs without cap).
    occ_any_sr = bool(any_sr or (xc.dtype == torch.float16))
    kw: dict[str, Any] = {
        "FUSE_MODE": fm, "USE_RHT": bool(use_rht), "USE_SR": bool(use_sr),
        "USE_PTX": use_ptx, "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
        "TRACK_NEXT_AMAX": bool(track_next_amax), "IS_DELAYED": bool(is_delayed), "num_warps": nw,
        **_gluon_sr_col_kernel_kw(sr_col_eff),
        **_gluon_rtn_occupancy_kw(nw, occ_any_sr),
    }
    if sl_has_iw:
        kw["IS_WEIGHT"] = is_w
    if sl_has_sr_ptr:
        kw["USE_GPU_SEED"] = gpu_sr_on
    ck_key = (
        "nv4_triton_fb", dev.index, xc.dtype, dac.dtype, fm, bool(use_rht), bool(use_sr),
        use_ptx, bool(need_row), bool(need_col), bool(track_next_amax), bool(is_delayed),
        slot_align_tag, sr_col_eff, nw, any_sr,
        _gluon_int_spec_tag(R), _gluon_int_spec_tag(R_pad), _gluon_int_spec_tag(C),
        _gluon_int_spec_tag(num_c_atoms), _gluon_int_spec_tag(num_r_atoms),
        is_w, gpu_sr_on,
    )
    _gluon_fast_triton_launch(
        _so_nv4m._nvfp4_single_load_128x128_kernel,
        ck_key,
        (num_r_tiles, num_c_tiles),
        r_args,
        kw,
        dev,
        skip_align_indices=sl_skip_align,
        skip_eq1_indices=sl_skip_eq1,
    )
    return (
        q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        s_global,
    )


def _gluon_nvfp4_exact_quant(
    xc: torch.Tensor,
    dac: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    eff_seed: int,
    need_row: bool,
    need_col: bool,
    amax_ring: torch.Tensor | None = None,
    site_idx: int = 0,
    use_sr_col: bool = False,
    is_weight: bool = False,
    use_gpu_seed: bool = False,
    *,
    rht_amax_mult: float | None = None,
    sr_seed_buf_override: torch.Tensor | None = None,
    suppress_ring_update: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 2-pass NVFP4 quantization (shared by cold seeding, `force_exact_amax`, & ring-less auto-SR)."""
    fm = int(fuse_mode)
    is_w = bool(is_weight)
    sr_col_eff = bool(use_sr_col and need_col)
    R, C = int(xc.shape[0]), int(xc.shape[1])
    dev = xc.device
    if R == 0 or not (need_row or need_col):
        return _gluon_empty_nvfp4_outputs(R, C, bool(need_row), bool(need_col), dev)
    eff_rht_mult = float(GLUON_EXACT_RHT_AMAX_MULT if rht_amax_mult is None else rht_amax_mult)
    mult = (eff_rht_mult if use_rht else 1.0) / NVFP4_MAX_PRODUCT
    write_ring = (amax_ring is not None) and (not suppress_ring_update)
    if _HAS_TRITON and xc.is_cuda and xc.dtype in (torch.float16, torch.bfloat16, torch.float32) and R > 0 and C > 0:
        N = R * C
        amax_i32 = torch.zeros((1,), device=dev, dtype=torch.int32)
        n_amax_progs = min(max(1, _ceil_div(N, 8192)), 592)
        amax_has_iw = _gluon_kernel_has_arg("_nvfp4_fused_amax_kernel", "IS_WEIGHT")
        sl_has_iw = _gluon_kernel_has_arg("_nvfp4_single_load_128x128_kernel", "IS_WEIGHT")
        if GLUON_FORCE_LEGACY_IS_WEIGHT_BF16 and is_w and fm == 0 and xc.dtype == torch.float32 and not (amax_has_iw and sl_has_iw):
            # #1524-5: On legacy `bb0530a` (no `IS_WEIGHT` in amax/single-load), round FP32 master weights to BF16
            # BEFORE BOTH cold/ring-less amax AND packing (both RHT-on and RHT-off) so ZeRO-1 owner == BF16 peer!
            xc = xc.to(torch.bfloat16)
            dac = xc
        if xc.is_cuda and (not _gluon_ptr_aligned16(xc)):
            xc = xc.clone()
        if fm == 2 and dac.is_cuda and (not _gluon_ptr_aligned16(dac)):
            dac = dac.clone()
        amax_kw: dict[str, Any] = {"FUSE_MODE": fm, "BLOCK": 8192, "num_warps": 8}
        if amax_has_iw:
            amax_kw["IS_WEIGHT"] = is_w
        _so_nv4m._fast_triton_launch(
            _so_nv4m._nvfp4_fused_amax_kernel,
            ("mlp_amax", dev.index, xc.dtype, dac.dtype, _so_nv4m._ptr_align_mask(xc, dac, amax_i32), _so_nv4m._int_spec_tag(N), fm, is_w)
            if amax_has_iw
            else ("mlp_amax", dev.index, xc.dtype, dac.dtype, _so_nv4m._ptr_align_mask(xc, dac, amax_i32), _so_nv4m._int_spec_tag(N), fm),
            (n_amax_progs,),
            (xc, dac, amax_i32, N),
            amax_kw,
            dev,
        )
        if write_ring:
            assert amax_ring is not None
            next_slot = amax_ring[site_idx, 5:6]
            next_slot.zero_()
        else:
            next_slot = amax_i32  # never written (track_next_amax=False)
        res = _gluon_launch_up_single_load_raw(
            xc, dac, amax_i32, next_slot, mult, fm, bool(use_rht), bool(use_sr), int(eff_seed),
            bool(need_row), bool(need_col), write_ring, is_delayed=False,
            use_sr_col=sr_col_eff, is_weight=is_w, use_gpu_seed=bool(use_gpu_seed),
            sr_seed_buf_override=sr_seed_buf_override,
        )
        if write_ring:
            assert amax_ring is not None
            torch.maximum(amax_ring[site_idx, :5], amax_ring[site_idx, 5:6].expand(5), out=amax_ring[site_idx, :5])
            amax_ring[site_idx, 5:6].zero_()
            if _gluon_is_capturing(amax_ring) or int(amax_ring[site_idx, 4].item()) > 0:
                _gluon_mark_ring_site_seeded(amax_ring, site_idx)
        return res

    # Pure PyTorch reference (CPU): identical math (+ #1266 [A01] FP32->BF16 weight rounding).
    round_py_w = is_w and fm == 0 and xc.dtype == torch.float32 and (GLUON_FORCE_LEGACY_IS_WEIGHT_BF16 or _GLUON_PY_IMPL_HAS_IS_WEIGHT)
    xc_py = xc.to(torch.bfloat16) if (round_py_w and not _GLUON_PY_IMPL_HAS_IS_WEIGHT) else xc
    xf = xc.to(torch.bfloat16).float() if round_py_w else xc.float()
    if fm == 1:
        xf = F.relu(xf).square()
    elif fm == 2:
        xf = torch.where(xf > 0.0, dac.float() * (2.0 * xf), torch.zeros_like(xf))
    pre_amax = xf.abs().max() if xf.numel() > 0 else torch.zeros((), device=dev, dtype=torch.float32)
    s_glob = torch.clamp(pre_amax * mult, min=1e-12).reshape(1).to(dtype=torch.float32)
    py_extra: dict[str, Any] = dict(_gluon_up_sr_col_kw(sr_col_eff))
    if _GLUON_PY_IMPL_HAS_IS_WEIGHT:
        py_extra["is_weight"] = is_w
    with torch.amp.autocast("cpu", enabled=False):
        q_row, s_row, q_col, s_col, s_global, post_max = _so_nv4m._nvfp4_single_load_pytorch_impl(
            xc_py, dac if fm == 2 else xc_py, fm, bool(use_rht), bool(use_sr), int(eff_seed), bool(need_row), bool(need_col),
            s_global_override=s_glob, **py_extra,
        )
    if write_ring:
        assert amax_ring is not None
        pm_i32 = int(_so_nv4m._float_to_pos_i32(post_max))
        amax_ring[site_idx, :5].clamp_min_(pm_i32)
        amax_ring[site_idx, 5] = 0
        if post_max > 0.0:
            _gluon_mark_ring_site_seeded(amax_ring, site_idx)
    return q_row, s_row, q_col, s_col, s_global


# =============================================================================
# 1. Pillar 1: Blackwell `sm_103` Gluon TMA `Q64` `NVFP4` Quantizers (0 Spills, 100% Bit-Exact!)
# =============================================================================

if _HAS_GLUON:

    @gluon.jit
    def _gluon_quant_128x64_nvfp4_u16(
        x_f32,
        s_glob,
        inv_6_sglob,
        sr_seed_u32,
        offs_u32,
        r1d_lay: ttgl.constexpr,
        USE_SR: ttgl.constexpr,
    ):
        """100% thread-local `[128, 64]` FP32 -> `[128, 16]` uint16 E2M1 + `[128]` uint32 scale (0 spills!)."""
        x = ttgl.reshape(x_f32, [128, 4, 16])
        bm = ttgl.max(ttgl.abs(x), axis=2)
        safe_bm = ttgl.where((bm == bm) & (bm < 3.4e38), bm, 0.0)
        # Upstream Gen 10 (`bb0530a`, CroissAttn) block-scale rounding: smallest E4M3 >= target (RN code bumped one
        # ULP when it landed below), so the block max never exceeds E2M1 6.0 / satfinite (bit-exact vs upstream).
        sb_t = ttgl.clamp(bm * inv_6_sglob, 0.0, 448.0)
        sb_rn = sb_t.to(ttgl.float8e4nv)
        sb_u8 = sb_rn.to(ttgl.uint8, bitcast=True)
        sb_up = (sb_rn.to(ttgl.float32) < sb_t) & (sb_u8 < 0x7E)
        sb = ttgl.where(sb_up, sb_u8 + 1, sb_u8).to(ttgl.uint8).to(ttgl.float8e4nv, bitcast=True)
        se = sb.to(ttgl.float32) * s_glob
        ie = ttgl.where(se > 0.0, 1.0 / se, 0.0)
        u = ttgl.reshape(x * ie[:, :, None], [128, 64])

        ev, od = ttgl.split(ttgl.reshape(u, [128, 32, 2]))
        a0, a2 = ttgl.split(ttgl.reshape(ev, [128, 16, 2]))
        a1, a3 = ttgl.split(ttgl.reshape(od, [128, 16, 2]))
        if USE_SR:
            sr_u32 = sr_seed_u32.to(ttgl.uint32)
            h = (offs_u32 ^ sr_u32) * ttgl.full((), 0x27D4EB2D, ttgl.uint32)
            h = (h ^ (h >> 15)) * ttgl.full((), 0x85EBCA6B, ttgl.uint32)
            h = ttgl.convert_layout(h ^ (h >> 13), a0.type.layout)
            q_u16 = ttgl.inline_asm_elementwise(
                asm="cvt.rs.satfinite.e2m1x4.f32 $0, {$4, $3, $2, $1}, $5;",
                constraints="=h,f,f,f,f,r",
                args=[a0, a1, a2, a3, h],
                dtype=ttgl.uint16,
                is_pure=True,
                pack=1,
            )
        else:
            q_u16 = ttgl.inline_asm_elementwise(
                asm="{ .reg .b8 b0, b1; cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1; cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3; mov.b16 $0, {b0, b1}; }",
                constraints="=h,f,f,f,f",
                args=[a0, a1, a2, a3],
                dtype=ttgl.uint16,
                is_pure=True,
                pack=1,
            )

        sb_u32 = sb.to(ttgl.uint8, bitcast=True).to(ttgl.uint32)
        ev_s, od_s = ttgl.split(ttgl.reshape(sb_u32, [128, 2, 2]))
        b0, b2 = ttgl.split(ev_s)
        b1, b3 = ttgl.split(od_s)
        s_u32 = ttgl.convert_layout(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24), r1d_lay)
        return q_u16, s_u32, safe_bm

    @gluon.jit(
        do_not_specialize=("sr_seed_u32", "scale_mult"),
        do_not_specialize_on_alignment=("amax_i32_ptr", "next_amax_i32_ptr", "sr_seed_ptr"),
    )
    def _gluon_nvfp4_q64_tma_40k_kernel(
        x_desc,                 # [R, C] bf16, block [128, 128]
        q64_desc,               # [64, 64] bf16, block [64, 64]
        q_row_u16_ptr,
        s_row_u32_ptr,
        q_col_u16_ptr,
        s_col_u32_ptr,
        amax_i32_ptr,
        next_amax_i32_ptr,
        s_glob_out_ptr,
        R_pad,
        C,
        num_r,
        num_c,
        nc_atoms,
        nr_atoms,
        scale_mult,
        sr_seed_u32,
        sr_seed_ptr,
        USE_SR: ttgl.constexpr,
        NEED_ROW: ttgl.constexpr,
        NEED_COL: ttgl.constexpr,
        TRACK_NEXT_AMAX: ttgl.constexpr,
        IS_DELAYED: ttgl.constexpr,
        USE_GPU_SEED: ttgl.constexpr = False,
    ):
        """`40 KiB` SMEM, `128`-col TMEM, persistent `3xSM` TMA `Q64` `NVFP4` Quantizer (`FUSE_MODE == 0`, `0` spills!)."""
        amax_raw = ttgl.load(amax_i32_ptr).to(ttgl.float32, bitcast=True)
        if IS_DELAYED:
            s_glob = ttgl.where(amax_raw > 0.0, ttgl.maximum(amax_raw * scale_mult, 1e-12), 1.0 / 6.0)
        else:
            s_glob = ttgl.maximum(amax_raw * scale_mult, 1e-12)
        if ttgl.program_id(0) == 0:
            ttgl.store(s_glob_out_ptr, s_glob)
        inv_6_sglob = 1.0 / (6.0 * s_glob)

        q64_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [64, 64], q64_desc.layout)
        a_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [128, 128], x_desc.layout)

        tmem64_lay: ttgl.constexpr = TensorMemoryLayout([128, 64], col_stride=1)
        rht0_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem64_lay)
        rht1_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem64_lay)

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
        eff_sr_u32 = sr_seed_u32.to(ttgl.uint32)
        if USE_GPU_SEED:
            eff_sr_u32 = eff_sr_u32 ^ ttgl.load(sr_seed_ptr).to(ttgl.uint32)
        sr_col_seed = eff_sr_u32 ^ ttgl.full((), 0x5A5A5A5A, ttgl.uint32)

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
                r_out_m = r128_16 < Rp64

                mbarrier.wait(bar_m0, m0_phase)
                m0_phase ^= 1
                vr0 = ttgl.convert_layout(rht0_tmem.load(), lay64)
                if NEED_COL:
                    ttgl.barrier()
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(0, 64, dim=1),
                        q64_smem,
                        rht0_tmem,
                        use_acc=False,
                        mbarriers=[bar_m0],
                    )
                ca0 = tc64 * 2
                c16_0 = ca0 * 16 + c_loc16
                offs_r0 = (r128_16[:, None] * c_u16_stride + c16_0[None, :]).to(ttgl.uint32)
                qr0, sr0, bm0 = _gluon_quant_128x64_nvfp4_u16(
                    vr0, s_glob, inv_6_sglob, eff_sr_u32, offs_r0, r1d_lay, USE_SR
                )
                if TRACK_NEXT_AMAX:
                    cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bm0, bm_lay))
                ttgl.store(
                    q_row_u16_ptr + r128_16[:, None] * c_u16_stride + c16_0[None, :],
                    ttgl.convert_layout(qr0, lay16),
                    mask=r_out_m[:, None] & (c16_0[None, :] < c_u16_stride),
                )
                ttgl.store(s_row_u32_ptr + (tr64 * nc64 + ca0) * 128 + swiz_u32, sr0)

                mbarrier.wait(bar_m1, m1_phase)
                m1_phase ^= 1
                vr1 = ttgl.convert_layout(rht1_tmem.load(), lay64)
                if NEED_COL:
                    ttgl.barrier()
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(64, 64, dim=1),
                        q64_smem,
                        rht1_tmem,
                        use_acc=False,
                        mbarriers=[bar_m1],
                    )
                ca1 = ca0 + 1
                if ca1 < nc64:
                    c16_1 = ca1 * 16 + c_loc16
                    offs_r1 = (r128_16[:, None] * c_u16_stride + c16_1[None, :]).to(ttgl.uint32)
                    qr1, sr1, bm1 = _gluon_quant_128x64_nvfp4_u16(
                        vr1, s_glob, inv_6_sglob, eff_sr_u32, offs_r1, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bm1, bm_lay))
                    ttgl.store(
                        q_row_u16_ptr + r128_16[:, None] * c_u16_stride + c16_1[None, :],
                        ttgl.convert_layout(qr1, lay16),
                        mask=r_out_m[:, None] & (c16_1[None, :] < c_u16_stride),
                    )
                    ttgl.store(s_row_u32_ptr + (tr64 * nc64 + ca1) * 128 + swiz_u32, sr1)

            if NEED_COL:
                if not NEED_ROW:
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(0, 64, dim=1),
                        q64_smem,
                        rht0_tmem,
                        use_acc=False,
                        mbarriers=[bar_m0],
                    )
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(64, 64, dim=1),
                        q64_smem,
                        rht1_tmem,
                        use_acc=False,
                        mbarriers=[bar_m1],
                    )
                c128_16 = tc64 * 128 + r_loc16
                c_m = c128_16 < C64
                ra0 = tr64 * 2
                ra1 = ra0 + 1

                mbarrier.wait(bar_m0, m0_phase)
                m0_phase ^= 1
                vc0 = ttgl.convert_layout(rht0_tmem.load(), lay64)
                if ra0 < nr64:
                    r16_0 = ra0 * 16 + c_loc16
                    offs_c0 = (c128_16[:, None] * r_u16_stride + r16_0[None, :]).to(ttgl.uint32)
                    qc0, sc0, bmc0 = _gluon_quant_128x64_nvfp4_u16(
                        vc0, s_glob, inv_6_sglob, sr_col_seed, offs_c0, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bmc0, bm_lay))
                    ttgl.store(
                        q_col_u16_ptr + c128_16[:, None] * r_u16_stride + r16_0[None, :],
                        ttgl.convert_layout(qc0, lay16),
                        mask=c_m[:, None] & (r16_0[None, :] < r_u16_stride),
                    )
                    ttgl.store(s_col_u32_ptr + (tc64 * nr64 + ra0) * 128 + swiz_u32, sc0)

                mbarrier.wait(bar_m1, m1_phase)
                m1_phase ^= 1
                vc1 = ttgl.convert_layout(rht1_tmem.load(), lay64)
                if ra1 < nr64:
                    r16_1 = ra1 * 16 + c_loc16
                    offs_c1 = (c128_16[:, None] * r_u16_stride + r16_1[None, :]).to(ttgl.uint32)
                    qc1, sc1, bmc1 = _gluon_quant_128x64_nvfp4_u16(
                        vc1, s_glob, inv_6_sglob, sr_col_seed, offs_c1, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bmc1, bm_lay))
                    ttgl.store(
                        q_col_u16_ptr + c128_16[:, None] * r_u16_stride + r16_1[None, :],
                        ttgl.convert_layout(qc1, lay16),
                        mask=c_m[:, None] & (r16_1[None, :] < r_u16_stride),
                    )
                    ttgl.store(s_col_u32_ptr + (tc64 * nr64 + ra1) * 128 + swiz_u32, sc1)

            ttgl.barrier()
            tile_id += ttgl.num_programs(0)

        mbarrier.invalidate(bar_tma)
        mbarrier.invalidate(bar_m0)
        mbarrier.invalidate(bar_m1)

        if TRACK_NEXT_AMAX:
            tmax = ttgl.max(ttgl.max(cta_bm_max, axis=1), axis=0)
            safe = ttgl.where((tmax == tmax) & (tmax < 3.4e38), tmax, 0.0)
            ai32 = safe.to(ttgl.int32, bitcast=True)
            ttgl.atomic_max(next_amax_i32_ptr, ai32)

    @gluon.jit(
        do_not_specialize=("sr_seed_u32", "scale_mult"),
        do_not_specialize_on_alignment=("amax_i32_ptr", "next_amax_i32_ptr", "sr_seed_ptr"),
    )
    def _gluon_nvfp4_q64_dualtma_72k_kernel(
        x_desc,                 # [R, C] bf16, block [128, 128]
        da_desc,                # [R, C] bf16, block [128, 128]
        q64_desc,               # [64, 64] bf16, block [64, 64]
        q_row_u16_ptr,
        s_row_u32_ptr,
        q_col_u16_ptr,
        s_col_u32_ptr,
        amax_i32_ptr,
        next_amax_i32_ptr,
        s_glob_out_ptr,
        R_pad,
        C,
        num_r,
        num_c,
        nc_atoms,
        nr_atoms,
        scale_mult,
        sr_seed_u32,
        sr_seed_ptr,
        USE_SR: ttgl.constexpr,
        NEED_ROW: ttgl.constexpr,
        NEED_COL: ttgl.constexpr,
        TRACK_NEXT_AMAX: ttgl.constexpr,
        IS_DELAYED: ttgl.constexpr,
        USE_GPU_SEED: ttgl.constexpr = False,
    ):
        """`72 KiB` SMEM, `128`-col TMEM, persistent `3xSM` Dual-TMA `d(ReLU^2)` + `Q64` `NVFP4` Quantizer (`1.40x`, `0` spills!)."""
        amax_raw = ttgl.load(amax_i32_ptr).to(ttgl.float32, bitcast=True)
        if IS_DELAYED:
            s_glob = ttgl.where(amax_raw > 0.0, ttgl.maximum(amax_raw * scale_mult, 1e-12), 1.0 / 6.0)
        else:
            s_glob = ttgl.maximum(amax_raw * scale_mult, 1e-12)
        if ttgl.program_id(0) == 0:
            ttgl.store(s_glob_out_ptr, s_glob)
        inv_6_sglob = 1.0 / (6.0 * s_glob)

        q64_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [64, 64], q64_desc.layout)
        buf_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [2, 128, 128], x_desc.layout)
        a_smem = buf_smem.index(0)
        da_smem = buf_smem.index(1)

        tmem64_lay: ttgl.constexpr = TensorMemoryLayout([128, 64], col_stride=1)
        rht0_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem64_lay)
        rht1_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem64_lay)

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
        eff_sr_u32 = sr_seed_u32.to(ttgl.uint32)
        if USE_GPU_SEED:
            eff_sr_u32 = eff_sr_u32 ^ ttgl.load(sr_seed_ptr).to(ttgl.uint32)
        sr_col_seed = eff_sr_u32 ^ ttgl.full((), 0x5A5A5A5A, ttgl.uint32)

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

            mbarrier.expect(bar_tma, x_desc.block_type.nbytes + da_desc.block_type.nbytes)
            tma.async_load(x_desc, [tile_r * 128, tile_c * 128], bar_tma, a_smem)
            tma.async_load(da_desc, [tile_r * 128, tile_c * 128], bar_tma, da_smem)
            mbarrier.wait(bar_tma, tma_phase)
            tma_phase ^= 1

            # Sequential half-tile reduction drops peak regs from ~185 -> <=128, unlocking 3 CTAs/SM 1-wave persistence!
            x0 = a_smem.slice(0, 64, dim=1).load(lay64).to(ttgl.float32)
            d0 = da_smem.slice(0, 64, dim=1).load(lay64).to(ttgl.float32)
            v0 = ttgl.where(x0 > 0.0, d0 * (2.0 * x0), 0.0).to(ttgl.bfloat16)
            ttgl.barrier()
            a_smem.slice(0, 64, dim=1).store(v0)
            x1 = a_smem.slice(64, 64, dim=1).load(lay64).to(ttgl.float32)
            d1 = da_smem.slice(64, 64, dim=1).load(lay64).to(ttgl.float32)
            v1 = ttgl.where(x1 > 0.0, d1 * (2.0 * x1), 0.0).to(ttgl.bfloat16)
            ttgl.barrier()
            a_smem.slice(64, 64, dim=1).store(v1)
            fence_async_shared()
            ttgl.barrier()

            if NEED_ROW:
                tcgen05_mma(a_smem.slice(0, 64, dim=1), q64_smem, rht0_tmem, use_acc=False, mbarriers=[bar_m0])
                tcgen05_mma(a_smem.slice(64, 64, dim=1), q64_smem, rht1_tmem, use_acc=False, mbarriers=[bar_m1])
                r128_16 = tr64 * 128 + r_loc16
                r_out_m = r128_16 < Rp64

                mbarrier.wait(bar_m0, m0_phase)
                m0_phase ^= 1
                vr0 = ttgl.convert_layout(rht0_tmem.load(), lay64)
                if NEED_COL:
                    ttgl.barrier()
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(0, 64, dim=1),
                        q64_smem,
                        rht0_tmem,
                        use_acc=False,
                        mbarriers=[bar_m0],
                    )
                ca0 = tc64 * 2
                c16_0 = ca0 * 16 + c_loc16
                offs_r0 = (r128_16[:, None] * c_u16_stride + c16_0[None, :]).to(ttgl.uint32)
                qr0, sr0, bm0 = _gluon_quant_128x64_nvfp4_u16(
                    vr0, s_glob, inv_6_sglob, eff_sr_u32, offs_r0, r1d_lay, USE_SR
                )
                if TRACK_NEXT_AMAX:
                    cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bm0, bm_lay))
                ttgl.store(
                    q_row_u16_ptr + r128_16[:, None] * c_u16_stride + c16_0[None, :],
                    ttgl.convert_layout(qr0, lay16),
                    mask=r_out_m[:, None] & (c16_0[None, :] < c_u16_stride),
                )
                ttgl.store(s_row_u32_ptr + (tr64 * nc64 + ca0) * 128 + swiz_u32, sr0)

                mbarrier.wait(bar_m1, m1_phase)
                m1_phase ^= 1
                vr1 = ttgl.convert_layout(rht1_tmem.load(), lay64)
                if NEED_COL:
                    ttgl.barrier()
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(64, 64, dim=1),
                        q64_smem,
                        rht1_tmem,
                        use_acc=False,
                        mbarriers=[bar_m1],
                    )
                ca1 = ca0 + 1
                if ca1 < nc64:
                    c16_1 = ca1 * 16 + c_loc16
                    offs_r1 = (r128_16[:, None] * c_u16_stride + c16_1[None, :]).to(ttgl.uint32)
                    qr1, sr1, bm1 = _gluon_quant_128x64_nvfp4_u16(
                        vr1, s_glob, inv_6_sglob, eff_sr_u32, offs_r1, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bm1, bm_lay))
                    ttgl.store(
                        q_row_u16_ptr + r128_16[:, None] * c_u16_stride + c16_1[None, :],
                        ttgl.convert_layout(qr1, lay16),
                        mask=r_out_m[:, None] & (c16_1[None, :] < c_u16_stride),
                    )
                    ttgl.store(s_row_u32_ptr + (tr64 * nc64 + ca1) * 128 + swiz_u32, sr1)

            if NEED_COL:
                if not NEED_ROW:
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(0, 64, dim=1),
                        q64_smem,
                        rht0_tmem,
                        use_acc=False,
                        mbarriers=[bar_m0],
                    )
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(64, 64, dim=1),
                        q64_smem,
                        rht1_tmem,
                        use_acc=False,
                        mbarriers=[bar_m1],
                    )
                c128_16 = tc64 * 128 + r_loc16
                c_m = c128_16 < C64
                ra0 = tr64 * 2
                ra1 = ra0 + 1

                mbarrier.wait(bar_m0, m0_phase)
                m0_phase ^= 1
                vc0 = ttgl.convert_layout(rht0_tmem.load(), lay64)
                if ra0 < nr64:
                    r16_0 = ra0 * 16 + c_loc16
                    offs_c0 = (c128_16[:, None] * r_u16_stride + r16_0[None, :]).to(ttgl.uint32)
                    qc0, sc0, bmc0 = _gluon_quant_128x64_nvfp4_u16(
                        vc0, s_glob, inv_6_sglob, sr_col_seed, offs_c0, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bmc0, bm_lay))
                    ttgl.store(
                        q_col_u16_ptr + c128_16[:, None] * r_u16_stride + r16_0[None, :],
                        ttgl.convert_layout(qc0, lay16),
                        mask=c_m[:, None] & (r16_0[None, :] < r_u16_stride),
                    )
                    ttgl.store(s_col_u32_ptr + (tc64 * nr64 + ra0) * 128 + swiz_u32, sc0)

                mbarrier.wait(bar_m1, m1_phase)
                m1_phase ^= 1
                vc1 = ttgl.convert_layout(rht1_tmem.load(), lay64)
                if ra1 < nr64:
                    r16_1 = ra1 * 16 + c_loc16
                    offs_c1 = (c128_16[:, None] * r_u16_stride + r16_1[None, :]).to(ttgl.uint32)
                    qc1, sc1, bmc1 = _gluon_quant_128x64_nvfp4_u16(
                        vc1, s_glob, inv_6_sglob, sr_col_seed, offs_c1, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bmc1, bm_lay))
                    ttgl.store(
                        q_col_u16_ptr + c128_16[:, None] * r_u16_stride + r16_1[None, :],
                        ttgl.convert_layout(qc1, lay16),
                        mask=c_m[:, None] & (r16_1[None, :] < r_u16_stride),
                    )
                    ttgl.store(s_col_u32_ptr + (tc64 * nr64 + ra1) * 128 + swiz_u32, sc1)

            ttgl.barrier()
            tile_id += ttgl.num_programs(0)

        mbarrier.invalidate(bar_tma)
        mbarrier.invalidate(bar_m0)
        mbarrier.invalidate(bar_m1)

        if TRACK_NEXT_AMAX:
            tmax = ttgl.max(ttgl.max(cta_bm_max, axis=1), axis=0)
            safe = ttgl.where((tmax == tmax) & (tmax < 3.4e38), tmax, 0.0)
            ai32 = safe.to(ttgl.int32, bitcast=True)
            ttgl.atomic_max(next_amax_i32_ptr, ai32)

    @gluon.jit(
        do_not_specialize=("site_idx", "sr_seed_u32", "scale_mult"),
        do_not_specialize_on_alignment=("sr_seed_ptr",),
    )
    def _gluon_nvfp4_batched3_tma_40k_kernel(
        x0_desc,
        x1_desc,
        x2_desc,
        q64_desc,
        amax_ring_ptr,
        s_glob_ptr,
        q_row_u16_ptr,
        s_row_u32_ptr,
        q_col_u16_ptr,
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
        sr_seed_ptr,
        PACK_MODE: ttgl.constexpr,
        USE_SR: ttgl.constexpr,
        NEED_ROW: ttgl.constexpr,
        NEED_COL: ttgl.constexpr,
        TRACK_NEXT_AMAX: ttgl.constexpr,
        IS_DELAYED: ttgl.constexpr,
        USE_GPU_SEED: ttgl.constexpr = False,
    ):
        """`40 KiB` SMEM, `128`-col TMEM, persistent `3xSM` 3-TMA Batched-3 `NVFP4` Quantizer (`0` spills!)."""
        site64 = ttgl.full((), site_idx, ttgl.int64)
        amax_in_ptr = amax_ring_ptr + site64 * 6 + 4
        next_amax_ptr = amax_ring_ptr + site64 * 6 + 5

        amax_raw = ttgl.load(amax_in_ptr).to(ttgl.float32, bitcast=True)
        if IS_DELAYED:
            s_glob = ttgl.where(amax_raw > 0.0, ttgl.maximum(amax_raw * scale_mult, 1e-12), 1.0 / 6.0)
        else:
            s_glob = ttgl.maximum(amax_raw * scale_mult, 1e-12)
        if ttgl.program_id(0) == 0:
            ttgl.store(s_glob_ptr, s_glob)
        inv_6_sglob = 1.0 / (6.0 * s_glob)

        q64_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [64, 64], q64_desc.layout)
        a_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [128, 128], x0_desc.layout)

        tmem64_lay: ttgl.constexpr = TensorMemoryLayout([128, 64], col_stride=1)
        rht0_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem64_lay)
        rht1_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem64_lay)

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
        nrt64 = ttgl.full((), num_r, ttgl.int64)
        nct64 = ttgl.full((), num_c, ttgl.int64)
        nc64 = ttgl.full((), nc_atoms, ttgl.int64)
        nr64 = ttgl.full((), nr_atoms, ttgl.int64)
        base_sr_u32 = sr_seed_u32.to(ttgl.uint32)
        if USE_GPU_SEED:
            base_sr_u32 = base_sr_u32 ^ ttgl.load(sr_seed_ptr).to(ttgl.uint32)

        cta_bm_max = ttgl.zeros([128, 4], dtype=ttgl.float32, layout=bm_lay)
        tma_phase = 1
        m0_phase = 0
        m1_phase = 0
        tiles_per_mat = num_r * num_c
        total_tiles = 3 * tiles_per_mat
        tile_id = ttgl.program_id(0)

        while tile_id < total_tiles:
            m_id = tile_id // tiles_per_mat
            rem = tile_id % tiles_per_mat
            tile_r = rem // num_c
            tile_c = rem % num_c
            m_id64 = m_id.to(ttgl.int64)
            tr64 = tile_r.to(ttgl.int64)
            tc64 = tile_c.to(ttgl.int64)

            sr_u32 = base_sr_u32 ^ (m_id.to(ttgl.uint32) * ttgl.full((), 0x9E3779B9, ttgl.uint32))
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

                if PACK_MODE == 0:
                    c_u16_stride = C64 // 4
                    qr_base = q_row_u16_ptr + m_id64 * Rp64 * c_u16_stride
                    sr_base = s_row_u32_ptr + m_id64 * nrt64 * nc64 * 128
                    nc_out = nc64
                    ca_off = ttgl.full((), 0, ttgl.int64)
                else:
                    c_u16_stride = (3 * C64) // 4
                    qr_base = q_row_u16_ptr
                    sr_base = s_row_u32_ptr
                    nc_out = 3 * nc64
                    ca_off = m_id64 * nc64

                r128_16 = tr64 * 128 + r_loc16
                r_out_m = r128_16 < Rp64

                mbarrier.wait(bar_m0, m0_phase)
                m0_phase ^= 1
                vr0 = ttgl.convert_layout(rht0_tmem.load(), lay64)
                if NEED_COL:
                    ttgl.barrier()
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(0, 64, dim=1),
                        q64_smem,
                        rht0_tmem,
                        use_acc=False,
                        mbarriers=[bar_m0],
                    )
                ca0_g = ca_off + tc64 * 2
                c16_0 = ca0_g * 16 + c_loc16
                offs_r0 = (r128_16[:, None] * c_u16_stride + c16_0[None, :]).to(ttgl.uint32)
                qr0, sr0, bm0 = _gluon_quant_128x64_nvfp4_u16(
                    vr0, s_glob, inv_6_sglob, sr_u32, offs_r0, r1d_lay, USE_SR
                )
                if TRACK_NEXT_AMAX:
                    cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bm0, bm_lay))
                ttgl.store(
                    qr_base + r128_16[:, None] * c_u16_stride + c16_0[None, :],
                    ttgl.convert_layout(qr0, lay16),
                    mask=r_out_m[:, None] & (c16_0[None, :] < c_u16_stride),
                )
                ttgl.store(sr_base + (tr64 * nc_out + ca0_g) * 128 + swiz_u32, sr0)

                mbarrier.wait(bar_m1, m1_phase)
                m1_phase ^= 1
                vr1 = ttgl.convert_layout(rht1_tmem.load(), lay64)
                if NEED_COL:
                    ttgl.barrier()
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(64, 64, dim=1),
                        q64_smem,
                        rht1_tmem,
                        use_acc=False,
                        mbarriers=[bar_m1],
                    )
                ca1 = tc64 * 2 + 1
                if ca1 < nc64:
                    ca1_g = ca_off + ca1
                    c16_1 = ca1_g * 16 + c_loc16
                    offs_r1 = (r128_16[:, None] * c_u16_stride + c16_1[None, :]).to(ttgl.uint32)
                    qr1, sr1, bm1 = _gluon_quant_128x64_nvfp4_u16(
                        vr1, s_glob, inv_6_sglob, sr_u32, offs_r1, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bm1, bm_lay))
                    ttgl.store(
                        qr_base + r128_16[:, None] * c_u16_stride + c16_1[None, :],
                        ttgl.convert_layout(qr1, lay16),
                        mask=r_out_m[:, None] & (c16_1[None, :] < c_u16_stride),
                    )
                    ttgl.store(sr_base + (tr64 * nc_out + ca1_g) * 128 + swiz_u32, sr1)

            if NEED_COL:
                if not NEED_ROW:
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(0, 64, dim=1),
                        q64_smem,
                        rht0_tmem,
                        use_acc=False,
                        mbarriers=[bar_m0],
                    )
                    tcgen05_mma(
                        a_smem.permute((1, 0)).slice(64, 64, dim=1),
                        q64_smem,
                        rht1_tmem,
                        use_acc=False,
                        mbarriers=[bar_m1],
                    )
                c128 = tc64 * 128 + r_loc16
                c_m = c128 < C64
                if PACK_MODE == 0:
                    r_u16_stride = (3 * Rp64) // 4
                    nr_out = 3 * nr64
                    ra_off = m_id64 * nr64
                    c128_out = c128
                    tc_out = tc64
                else:
                    r_u16_stride = Rp64 // 4
                    nr_out = nr64
                    ra_off = ttgl.full((), 0, ttgl.int64)
                    c128_out = m_id64 * C64 + c128
                    tc_out = m_id64 * nct64 + tc64

                ra0 = tr64 * 2
                ra1 = ra0 + 1
                mbarrier.wait(bar_m0, m0_phase)
                m0_phase ^= 1
                vc0 = ttgl.convert_layout(rht0_tmem.load(), lay64)
                if ra0 < nr64:
                    ra0_g = ra_off + ra0
                    r16_0 = ra0_g * 16 + c_loc16
                    offs_c0 = (c128_out[:, None] * r_u16_stride + r16_0[None, :]).to(ttgl.uint32)
                    qc0, sc0, bmc0 = _gluon_quant_128x64_nvfp4_u16(
                        vc0, s_glob, inv_6_sglob, sr_col_u32, offs_c0, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bmc0, bm_lay))
                    ttgl.store(
                        q_col_u16_ptr + c128_out[:, None] * r_u16_stride + r16_0[None, :],
                        ttgl.convert_layout(qc0, lay16),
                        mask=c_m[:, None] & (r16_0[None, :] < r_u16_stride),
                    )
                    ttgl.store(s_col_u32_ptr + (tc_out * nr_out + ra0_g) * 128 + swiz_u32, sc0)

                mbarrier.wait(bar_m1, m1_phase)
                m1_phase ^= 1
                vc1 = ttgl.convert_layout(rht1_tmem.load(), lay64)
                if ra1 < nr64:
                    ra1_g = ra_off + ra1
                    r16_1 = ra1_g * 16 + c_loc16
                    offs_c1 = (c128_out[:, None] * r_u16_stride + r16_1[None, :]).to(ttgl.uint32)
                    qc1, sc1, bmc1 = _gluon_quant_128x64_nvfp4_u16(
                        vc1, s_glob, inv_6_sglob, sr_col_u32, offs_c1, r1d_lay, USE_SR
                    )
                    if TRACK_NEXT_AMAX:
                        cta_bm_max = ttgl.maximum(cta_bm_max, ttgl.convert_layout(bmc1, bm_lay))
                    ttgl.store(
                        q_col_u16_ptr + c128_out[:, None] * r_u16_stride + r16_1[None, :],
                        ttgl.convert_layout(qc1, lay16),
                        mask=c_m[:, None] & (r16_1[None, :] < r_u16_stride),
                    )
                    ttgl.store(s_col_u32_ptr + (tc_out * nr_out + ra1_g) * 128 + swiz_u32, sc1)

            ttgl.barrier()
            tile_id += ttgl.num_programs(0)

        mbarrier.invalidate(bar_tma)
        mbarrier.invalidate(bar_m0)
        mbarrier.invalidate(bar_m1)

        if TRACK_NEXT_AMAX:
            tmax = ttgl.max(ttgl.max(cta_bm_max, axis=1), axis=0)
            safe = ttgl.where((tmax == tmax) & (tmax < 3.4e38), tmax, 0.0)
            ai32 = safe.to(ttgl.int32, bitcast=True)
            ttgl.atomic_max(next_amax_ptr, ai32)


# =============================================================================
# 2. Pillar 2: Blackwell `sm_103` Gluon Block-Complex TF32 `HyenaND` `64x64` `fftconv2d`
# =============================================================================

def _get_gluon_hyena_fft64_tables(
    crop_h: int,
    crop_w: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Build and cache K-major `[N, K]` TF32 DFT matrices + exact backward phase multipliers for 32x32 -> 64x64."""
    key = (32, 32, int(crop_h), int(crop_w), device.index)
    cached = _GLUON_HYENA_DFT_CACHE.get(key)
    if cached is not None:
        return cached

    tab_f = _so_hnd._get_spatial_2d_dft_tables(32, 32, 64, 64, crop_h, crop_w, 32, 32, device)
    tab_0 = _so_hnd._get_spatial_2d_dft_tables(32, 32, 64, 64, 0, 0, 32, 32, device)

    with torch.inference_mode(False), torch.no_grad():
        Wr_blk = torch.cat([tab_f["Wr_re32"], tab_f["Wr_im32"]], dim=1)
        Wh_re_T, Wh_im_T = tab_f["Wh_re"].t(), tab_f["Wh_im"].t()
        Wh_T = torch.cat([
            torch.cat([Wh_re_T, Wh_im_T], dim=1),
            torch.cat([-Wh_im_T, Wh_re_T], dim=1),
        ], dim=0)

        # FWD inverse DFTs (cropped at crop_h, crop_w)
        IWh_f_re_T, IWh_f_im_T = tab_f["IWh_re"].t(), tab_f["IWh_im"].t()
        IWh_f_T = torch.cat([
            torch.cat([IWh_f_re_T, IWh_f_im_T], dim=1),
            torch.cat([-IWh_f_im_T, IWh_f_re_T], dim=1),
        ], dim=0)
        IWr_f_blk = torch.cat([tab_f["IWr_re32"], -tab_f["IWr_im32"]], dim=0)

        # BWD dx inverse DFTs (cropped at 0, 0)
        IWh_0_re_T, IWh_0_im_T = tab_0["IWh_re"].t(), tab_0["IWh_im"].t()
        IWh_0_T = torch.cat([
            torch.cat([IWh_0_re_T, IWh_0_im_T], dim=1),
            torch.cat([-IWh_0_im_T, IWh_0_re_T], dim=1),
        ], dim=0)
        IWr_0_blk = torch.cat([tab_0["IWr_re32"], -tab_0["IWr_im32"]], dim=0)

        # Exact Phase-Shift Theorem multipliers P[fw, fh] = exp(-i 2pi (fh*crop_h + fw*crop_w)/64)
        fw_idx = torch.arange(32, dtype=torch.float64, device=device)[:, None]
        fh_idx = torch.arange(64, dtype=torch.float64, device=device)[None, :]
        ang = -2.0 * math.pi * (fh_idx * crop_h + fw_idx * crop_w) / 64.0
        P_re_T = torch.cos(ang).float().contiguous()
        P_im_T = torch.sin(ang).float().contiguous()

        fh1 = torch.arange(64, dtype=torch.float64, device=device)
        ang_n = -2.0 * math.pi * (fh1 * crop_h + 32.0 * crop_w) / 64.0
        Pn_re = torch.cos(ang_n).float().contiguous()
        Pn_im = torch.sin(ang_n).float().contiguous()

        tables = {
            "Wr_blk_T": Wr_blk.t().contiguous(),         # [64, 32] K=32
            "Wh_T_T": Wh_T.t().contiguous(),             # [128, 64] K=64
            "IWh_f_T_T": IWh_f_T.t().contiguous(),       # [64, 128] K=128 (crop_h, crop_w)
            "IWr_f_blk_T": IWr_f_blk.t().contiguous(),   # [32, 64] K=64 (crop_h, crop_w)
            "IWh_0_T_T": IWh_0_T.t().contiguous(),       # [64, 128] K=128 (0, 0)
            "IWr_0_blk_T": IWr_0_blk.t().contiguous(),   # [32, 64] K=64 (0, 0)
            "w_sign": tab_f["w_sign"].contiguous(),      # [32]
            "w_nyq_f": tab_f["w_nyq"].contiguous(),      # [32]
            "w_nyq_0": tab_0["w_nyq"].contiguous(),      # [32]
            "Wh_re": tab_f["Wh_re"].contiguous(),        # [64, 32]
            "Wh_im": tab_f["Wh_im"].contiguous(),        # [64, 32]
            "IWh_f_re": tab_f["IWh_re"].contiguous(),    # [32, 64]
            "IWh_f_im": tab_f["IWh_im"].contiguous(),    # [32, 64]
            "IWh_0_re": tab_0["IWh_re"].contiguous(),    # [32, 64]
            "IWh_0_im": tab_0["IWh_im"].contiguous(),    # [32, 64]
            "IWr_0_re32": tab_0["IWr_re32"].contiguous(),# [32, 32]
            "IWr_0_im32": tab_0["IWr_im32"].contiguous(),# [32, 32]
            "P_re_T": P_re_T,                            # [32, 64]
            "P_im_T": P_im_T,                            # [32, 64]
            "Pn_re": Pn_re,                              # [64]
            "Pn_im": Pn_im,                              # [64]
        }

    if not torch.cuda.is_current_stream_capturing():
        if len(_GLUON_HYENA_DFT_CACHE) >= 8:
            _GLUON_HYENA_DFT_CACHE.pop(next(iter(_GLUON_HYENA_DFT_CACHE)))
        _GLUON_HYENA_DFT_CACHE[key] = tables
    return tables


if _HAS_TRITON:

    @triton.jit
    def _gluon_hyena_precompute_k_kernel(
        Kr_ptr, Ki_ptr,           # [BkCk, 64, 32] f32
        Knr_ptr, Kni_ptr,         # [BkCk, 64] f32
        Wh_re_ptr, Wh_im_ptr,     # [64, 32] f32
        IWh_re_ptr, IWh_im_ptr,   # [32, 64] f32
        P_re_T_ptr, P_im_T_ptr,   # [32, 64] f32 (unused if not IS_BWD)
        Pn_re_ptr, Pn_im_ptr,     # [64] f32 (unused if not IS_BWD)
        Kout_r_T_ptr, Kout_i_T_ptr,  # [BkCk, 32, 64] f32
        M_nyq_ptr,                # [BkCk, 32, 32] f32
        IS_BWD: tl.constexpr,
    ):
        """1-launch `(BkCk,)` kernel precomputing transposed `K` (or `P*conj(K)`) + exact `32x32` `M_nyq` (`~0.008 ms`, `0` spills!)."""
        pid = tl.program_id(0).to(tl.int64)
        fh = tl.arange(0, 64)
        fw = tl.arange(0, 32)
        h = tl.arange(0, 32)

        k_base = pid * (64 * 32)
        kr = tl.load(Kr_ptr + k_base + fh[:, None] * 32 + fw[None, :])
        ki = tl.load(Ki_ptr + k_base + fh[:, None] * 32 + fw[None, :])
        kr_t = tl.trans(kr)  # [32, 64]
        ki_t = tl.trans(ki)

        kn_base = pid * 64
        knr = tl.load(Knr_ptr + kn_base + fh)
        kni = tl.load(Kni_ptr + kn_base + fh)

        if IS_BWD:
            pr = tl.load(P_re_T_ptr + fw[:, None] * 64 + fh[None, :])
            pi = tl.load(P_im_T_ptr + fw[:, None] * 64 + fh[None, :])
            out_r = pr * kr_t + pi * ki_t
            out_i = pi * kr_t - pr * ki_t
            pnr = tl.load(Pn_re_ptr + fh)
            pni = tl.load(Pn_im_ptr + fh)
            kn_eff_r = pnr * knr + pni * kni
            kn_eff_i = pni * knr - pnr * kni
        else:
            out_r = kr_t
            out_i = ki_t
            kn_eff_r = knr
            kn_eff_i = kni

        tl.store(Kout_r_T_ptr + k_base + fw[:, None] * 64 + fh[None, :], out_r)
        tl.store(Kout_i_T_ptr + k_base + fw[:, None] * 64 + fh[None, :], out_i)

        Wh_r = tl.load(Wh_re_ptr + fh[:, None] * 32 + h[None, :])
        Wh_i = tl.load(Wh_im_ptr + fh[:, None] * 32 + h[None, :])
        IWh_r = tl.load(IWh_re_ptr + h[:, None] * 64 + fh[None, :])
        IWh_i = tl.load(IWh_im_ptr + h[:, None] * 64 + fh[None, :])
        Ar = kn_eff_r[:, None] * Wh_r - kn_eff_i[:, None] * Wh_i
        Ai = kn_eff_r[:, None] * Wh_i + kn_eff_i[:, None] * Wh_r
        M_nyq = tl.dot(IWh_r, Ar, input_precision="ieee") - tl.dot(IWh_i, Ai, input_precision="ieee")
        tl.store(M_nyq_ptr + pid * (32 * 32) + h[:, None] * 32 + fw[None, :], M_nyq)

    @triton.jit
    def _gluon_hyena_pack_dk_spec_64_kernel(
        dKr_part_ptr, dKi_part_ptr,   # [n_chunks, BkCk, 32, 64] f32
        C_nyq_part_ptr,               # [n_chunks, BkCk, 32, 32] f32
        Wh_re_ptr, Wh_im_ptr,         # [64, 32] f32
        Pn_re_ptr, Pn_im_ptr,         # [64] f32
        dK_re_ptr, dK_im_ptr,         # [BkCk, 64, 33] f32
        BkCk,
        n_chunks,
    ):
        """1-launch `(BkCk,)` deterministic reduction + Nyquist spectral packing (`~0.008 ms`, `0` spills!)."""
        pid = tl.program_id(0).to(tl.int64)
        BkCk64 = tl.full((), BkCk, tl.int64)
        fw = tl.arange(0, 32)
        fh = tl.arange(0, 64)
        h = tl.arange(0, 32)
        out_base = pid * (64 * 33)

        # Stage 1: Real spectrum dKr [32, 64] -> transpose -> [64, 32] (one buffer live -> 0 spills!)
        sr_t = tl.zeros((32, 64), dtype=tl.float32)
        for ch in range(0, n_chunks):
            ch64 = tl.full((), 1, tl.int64) * ch
            dk_base = (ch64 * BkCk64 + pid) * (32 * 64)
            sr_t += tl.load(dKr_part_ptr + dk_base + fw[:, None] * 64 + fh[None, :])
        tl.store(dK_re_ptr + out_base + fh[:, None] * 33 + fw[None, :], tl.trans(sr_t))

        # Stage 2: Imag spectrum dKi [32, 64] -> transpose -> [64, 32]
        si_t = tl.zeros((32, 64), dtype=tl.float32)
        for ch in range(0, n_chunks):
            ch64 = tl.full((), 1, tl.int64) * ch
            dk_base = (ch64 * BkCk64 + pid) * (32 * 64)
            si_t += tl.load(dKi_part_ptr + dk_base + fw[:, None] * 64 + fh[None, :])
        tl.store(dK_im_ptr + out_base + fh[:, None] * 33 + fw[None, :], tl.trans(si_t))

        # Stage 3: Nyquist column dKn = Pn * sum_{h1, h2} Wh[fh, h1] * C_nyq[h1, h2] * conj(Wh[fh, h2])
        cn = tl.zeros((32, 32), dtype=tl.float32)
        for ch in range(0, n_chunks):
            ch64 = tl.full((), 1, tl.int64) * ch
            cn_base = (ch64 * BkCk64 + pid) * (32 * 32)
            cn += tl.load(C_nyq_part_ptr + cn_base + h[:, None] * 32 + fw[None, :])
        Wh_r = tl.load(Wh_re_ptr + fh[:, None] * 32 + h[None, :])
        Wh_i = tl.load(Wh_im_ptr + fh[:, None] * 32 + h[None, :])
        tr = tl.dot(Wh_r, cn, input_precision="ieee")
        ti = tl.dot(Wh_i, cn, input_precision="ieee")
        Sn_r = tl.sum(tr * Wh_r + ti * Wh_i, axis=1)
        Sn_i = tl.sum(ti * Wh_r - tr * Wh_i, axis=1)
        Pnr = tl.load(Pn_re_ptr + fh)
        Pni = tl.load(Pn_im_ptr + fh)
        tl.store(dK_re_ptr + out_base + fh * 33 + 32, Pnr * Sn_r - Pni * Sn_i)
        tl.store(dK_im_ptr + out_base + fh * 33 + 32, Pnr * Sn_i + Pni * Sn_r)

    @triton.jit
    def _gluon_hyena_reduce_ds_kernel(
        ds_part_ptr,  # [B, C, T] f32
        ds_out_ptr,   # [C] out_dtype
        B, C, T,
        BLOCK_C: tl.constexpr,
    ):
        """1-launch deterministic `ds_part [B, C, T] -> ds [C]` reduction (`~0.005 ms`, `0` spills!)."""
        pid = tl.program_id(0).to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        T64 = tl.full((), T, tl.int64)
        c_offs = pid * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for b in range(0, B):
            b64 = tl.full((), 1, tl.int64) * b
            for t in range(0, T):
                t64 = tl.full((), 1, tl.int64) * t
                off = (b64 * C64 + c_offs) * T64 + t64
                acc += tl.load(ds_part_ptr + off, mask=cm, other=0.0)
        tl.store(ds_out_ptr + c_offs, acc.to(ds_out_ptr.dtype.element_ty), mask=cm)


if _HAS_GLUON:

    @gluon.jit
    def _gluon_hyena_fft64_fwd_kernel(
        x_ptr,          # [B * C * T, 32, 32] bf16/fp16
        Kr_T_ptr,       # [BkCk, 32, 64] f32
        Ki_T_ptr,       # [BkCk, 32, 64] f32
        M_nyq_ptr,      # [BkCk, 32, 32] f32
        sc_ptr,         # [C] f32/bf16
        Wr_blk_ptr,     # [64, 32] f32 K-major
        Wh_T_ptr,       # [128, 64] f32 K-major
        IWh_T_ptr,      # [64, 128] f32 K-major
        IWr_blk_ptr,    # [32, 64] f32 K-major
        w_sign_ptr,     # [32] f32
        w_nyq_ptr,      # [32] f32
        out_ptr,        # [B * C * T, 32, 32] bf16/fp16
        B, C, C_k, T,
        GROUP_SIZE: ttgl.constexpr,
        FRAMES_PER_CTA: ttgl.constexpr,
        FILM_BATCHED: ttgl.constexpr,
    ):
        """`0`-spill, `112.5 KiB` SMEM, `224`-col TMEM (`2 CTAs/SM`) 4-Frame Block-Complex TF32 `tcgen05_mma` `64x64` FFT-Conv FWD!"""
        pid_chunk = ttgl.program_id(0).to(ttgl.int64)
        pid_bkck = ttgl.program_id(1).to(ttgl.int64)

        T64 = ttgl.full((), T, ttgl.int64)
        C64 = ttgl.full((), C, ttgl.int64)
        Ck64 = ttgl.full((), C_k, ttgl.int64)

        if FILM_BATCHED:
            bk = pid_bkck // Ck64
            ck = pid_bkck % Ck64
            total_items = ttgl.full((), GROUP_SIZE, ttgl.int64) * T64
        else:
            bk = ttgl.full((), 0, ttgl.int64)
            ck = pid_bkck
            total_items = ttgl.full((), B, ttgl.int64) * ttgl.full((), GROUP_SIZE, ttgl.int64) * T64

        nv_64x32: ttgl.constexpr = ttgl.NVMMASharedLayout.get_default_for([64, 32], ttgl.float32)
        nv_128x64: ttgl.constexpr = ttgl.NVMMASharedLayout.get_default_for([128, 64], ttgl.float32)
        nv_64x128: ttgl.constexpr = ttgl.NVMMASharedLayout.get_default_for([64, 128], ttgl.float32)
        nv_32x64: ttgl.constexpr = ttgl.NVMMASharedLayout.get_default_for([32, 64], ttgl.float32)
        nv_nyq: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

        smem_wr_t = ttgl.allocate_shared_memory(ttgl.float32, [64, 32], nv_64x32)
        smem_wh_t = ttgl.allocate_shared_memory(ttgl.float32, [128, 64], nv_128x64)
        smem_iwh_t = ttgl.allocate_shared_memory(ttgl.float32, [64, 128], nv_64x128)
        smem_iwr_t = ttgl.allocate_shared_memory(ttgl.float32, [32, 64], nv_32x64)
        smem_scr = ttgl.allocate_shared_memory(ttgl.float32, [128, 64], nv_128x64)
        smem_nyq = ttgl.allocate_shared_memory(ttgl.float32, [4, 32], nv_nyq)

        tm128_lay: ttgl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        tm64_lay: ttgl.constexpr = TensorMemoryLayout([128, 64], col_stride=1)
        tm32_lay: ttgl.constexpr = TensorMemoryLayout([128, 32], col_stride=1)
        tmem_128 = allocate_tensor_memory(ttgl.float32, [128, 128], tm128_lay)
        tmem_64 = allocate_tensor_memory(ttgl.float32, [128, 64], tm64_lay)
        tmem_x = allocate_tensor_memory(ttgl.float32, [128, 32], tm32_lay)

        bar_mma = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_mma, count=1)
        mma_phase = 0

        lay_128x16: ttgl.constexpr = ttgl.BlockedLayout([1, 16], [32, 1], [4, 1], [1, 0])
        lay_128x32: ttgl.constexpr = ttgl.BlockedLayout([1, 32], [32, 1], [4, 1], [1, 0])
        lay_128x64: ttgl.constexpr = ttgl.BlockedLayout([1, 64], [32, 1], [4, 1], [1, 0])
        lay_32x64: ttgl.constexpr = ttgl.BlockedLayout([1, 16], [32, 1], [1, 4], [1, 0])
        lay_64x128: ttgl.constexpr = ttgl.BlockedLayout([1, 32], [32, 1], [2, 2], [1, 0])
        lay_64x32: ttgl.constexpr = ttgl.BlockedLayout([1, 16], [32, 1], [2, 2], [1, 0])
        lay_4x32: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
        lay_4x32x32: ttgl.constexpr = ttgl.BlockedLayout([1, 1, 32], [1, 32, 1], [4, 1, 1], [2, 1, 0])
        lay_nyq_rep: ttgl.constexpr = ttgl.SliceLayout(1, lay_4x32x32)
        z_4x32x32 = ttgl.zeros([4, 32, 32], dtype=ttgl.float32, layout=lay_4x32x32)

        r64_wr = ttgl.arange(0, 64, layout=ttgl.SliceLayout(1, lay_64x32)).to(ttgl.int64)
        c32_wr = ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, lay_64x32)).to(ttgl.int64)
        smem_wr_t.store(ttgl.load(Wr_blk_ptr + r64_wr[:, None] * 32 + c32_wr[None, :]))

        r128_wh = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, lay_128x64)).to(ttgl.int64)
        c64_wh = ttgl.arange(0, 64, layout=ttgl.SliceLayout(0, lay_128x64)).to(ttgl.int64)
        smem_wh_t.store(ttgl.load(Wh_T_ptr + r128_wh[:, None] * 64 + c64_wh[None, :]))

        r64_iwh = ttgl.arange(0, 64, layout=ttgl.SliceLayout(1, lay_64x128)).to(ttgl.int64)
        c128_iwh = ttgl.arange(0, 128, layout=ttgl.SliceLayout(0, lay_64x128)).to(ttgl.int64)
        smem_iwh_t.store(ttgl.load(IWh_T_ptr + r64_iwh[:, None] * 128 + c128_iwh[None, :]))

        r32_iwr = ttgl.arange(0, 32, layout=ttgl.SliceLayout(1, lay_32x64)).to(ttgl.int64)
        c64_iwr = ttgl.arange(0, 64, layout=ttgl.SliceLayout(0, lay_32x64)).to(ttgl.int64)
        smem_iwr_t.store(ttgl.load(IWr_blk_ptr + r32_iwr[:, None] * 64 + c64_iwr[None, :]))

        smem_wr = smem_wr_t.permute((1, 0))
        smem_wh = smem_wh_t.permute((1, 0))
        smem_iwh = smem_iwh_t.permute((1, 0))
        smem_iwr = smem_iwr_t.permute((1, 0))

        fence_async_shared()
        ttgl.barrier()

        r128 = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, lay_128x32)).to(ttgl.int64)
        c32 = ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, lay_128x32)).to(ttgl.int64)
        r128_16 = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, lay_128x16)).to(ttgl.int64)
        c16 = ttgl.arange(0, 16, layout=ttgl.SliceLayout(0, lay_128x16)).to(ttgl.int64)
        f_loc = r128 // 32
        h_loc = r128 % 32
        fw_loc16 = r128_16 % 32

        w_sign = ttgl.load(w_sign_ptr + c32)
        w_nyq = ttgl.load(w_nyq_ptr + c32)
        m_nyq_base = pid_bkck * (32 * 32)
        k_base = pid_bkck * (32 * 64)

        base_item = pid_chunk * FRAMES_PER_CTA
        for step in range(0, FRAMES_PER_CTA, 4):
            item = base_item + step + f_loc
            valid = item < total_items
            safe_item = ttgl.where(valid, item, 0)
            t_idx = safe_item % T64
            rem = safe_item // T64
            g_idx = rem % GROUP_SIZE
            b_loc = rem // GROUP_SIZE
            b_idx = bk if FILM_BATCHED else b_loc
            c_idx = ck * GROUP_SIZE + g_idx
            fid = (b_idx * C64 + c_idx) * T64 + t_idx

            x_off = fid[:, None] * 1024 + h_loc[:, None] * 32 + c32[None, :]
            x_val = ttgl.load(x_ptr + x_off, mask=valid[:, None], other=0.0).to(ttgl.float32)

            tmem_x.store(x_val)
            nyq_row_1d = ttgl.sum(x_val * w_sign[None, :], axis=1)
            smem_nyq.store(ttgl.convert_layout(ttgl.reshape(nyq_row_1d, [4, 32]), lay_4x32))
            ttgl.barrier()

            tcgen05_mma(tmem_x, smem_wr, tmem_64, use_acc=False, mbarriers=[bar_mma])
            mbarrier.wait(bar_mma, mma_phase)
            mma_phase ^= 1

            r_re = tmem_64.slice(0, 32).load()
            smem_scr.slice(0, 32, dim=1).store(
                ttgl.reshape(ttgl.permute(ttgl.reshape(r_re, [4, 32, 32]), [0, 2, 1]), [128, 32])
            )
            r_im = tmem_64.slice(32, 32).load()
            smem_scr.slice(32, 32, dim=1).store(
                ttgl.reshape(ttgl.permute(ttgl.reshape(r_im, [4, 32, 32]), [0, 2, 1]), [128, 32])
            )
            fence_async_shared()
            ttgl.barrier()

            tcgen05_mma(smem_scr, smem_wh, tmem_128, use_acc=False, mbarriers=[bar_mma])
            mbarrier.wait(bar_mma, mma_phase)
            mma_phase ^= 1

            for q in ttgl.static_range(4):
                q_off = k_base + fw_loc16[:, None] * 64 + (c16[None, :] + q * 16)
                xr = ttgl.convert_layout(tmem_128.slice(q * 16, 16).load(), lay_128x16)
                xi = ttgl.convert_layout(tmem_128.slice(64 + q * 16, 16).load(), lay_128x16)
                kr = ttgl.load(Kr_T_ptr + q_off)
                ki = ttgl.load(Ki_T_ptr + q_off)
                tmem_128.slice(q * 16, 16).store(xr * kr - xi * ki)
                tmem_128.slice(64 + q * 16, 16).store(xr * ki + xi * kr)
            ttgl.barrier()

            tcgen05_mma(tmem_128, smem_iwh, tmem_64, use_acc=False, mbarriers=[bar_mma])
            mbarrier.wait(bar_mma, mma_phase)
            mma_phase ^= 1

            c_re = tmem_64.slice(0, 32).load()
            smem_scr.slice(0, 32, dim=1).store(
                ttgl.reshape(ttgl.permute(ttgl.reshape(c_re, [4, 32, 32]), [0, 2, 1]), [128, 32])
            )
            c_im = tmem_64.slice(32, 32).load()
            smem_scr.slice(32, 32, dim=1).store(
                ttgl.reshape(ttgl.permute(ttgl.reshape(c_im, [4, 32, 32]), [0, 2, 1]), [128, 32])
            )
            fence_async_shared()
            ttgl.barrier()

            tmem_out = tmem_128.slice(0, 32)
            tcgen05_mma(smem_scr, smem_iwr, tmem_out, use_acc=False, mbarriers=[bar_mma])
            mbarrier.wait(bar_mma, mma_phase)
            mma_phase ^= 1

            nyq_all = smem_nyq.load(lay_nyq_rep)
            nyq_bcast = ttgl.convert_layout(
                ttgl.reshape(nyq_all[:, None, :] + z_4x32x32, [128, 32]),
                lay_128x32,
            )
            m_nyq_h = ttgl.load(M_nyq_ptr + m_nyq_base + h_loc[:, None] * 32 + c32[None, :])
            nyq_col_r = ttgl.sum(nyq_bcast * m_nyq_h, axis=1)

            s_c = ttgl.load(sc_ptr + c_idx, mask=valid, other=0.0).to(ttgl.float32)
            y_val = ttgl.convert_layout(tmem_out.load(), lay_128x32)
            x_orig = ttgl.convert_layout(tmem_x.load(), lay_128x32)
            out_val = y_val + nyq_col_r[:, None] * w_nyq[None, :] + s_c[:, None] * x_orig
            ttgl.store(out_ptr + x_off, out_val.to(out_ptr.dtype.element_ty), mask=valid[:, None])
            ttgl.barrier()

        mbarrier.invalidate(bar_mma)

    @gluon.jit
    def _gluon_hyena_fft64_bwd_fused_kernel(
        x_ptr, dy_ptr,
        Kb_r_T_ptr, Kb_i_T_ptr, M_nyq_bwd_ptr, sc_ptr,
        Wr_blk_ptr, Wh_T_ptr, IWh_T_ptr, IWr_blk_ptr,
        P_re_T_ptr, P_im_T_ptr, w_sign_ptr, w_nyq_ptr,
        dx_ptr, ds_part_ptr, dKr_part_ptr, dKi_part_ptr, C_nyq_part_ptr,
        B, C, C_k, T, BkCk,
        GROUP_SIZE: ttgl.constexpr,
        FRAMES_PER_CTA: ttgl.constexpr,
        FILM_BATCHED: ttgl.constexpr,
    ):
        """`0`-spill, `112.5 KiB` SMEM, `TMEM-ACC` Fused Single-Pass `dx + ds + dK` `64x64` FFT-Conv BWD!"""
        pid_chunk = ttgl.program_id(0).to(ttgl.int64)
        pid_bkck = ttgl.program_id(1).to(ttgl.int64)

        T64 = ttgl.full((), T, ttgl.int64)
        C64 = ttgl.full((), C, ttgl.int64)
        Ck64 = ttgl.full((), C_k, ttgl.int64)
        BkCk64 = ttgl.full((), BkCk, ttgl.int64)

        if FILM_BATCHED:
            bk = pid_bkck // Ck64
            ck = pid_bkck % Ck64
            total_items = ttgl.full((), GROUP_SIZE, ttgl.int64) * T64
        else:
            bk = ttgl.full((), 0, ttgl.int64)
            ck = pid_bkck
            total_items = ttgl.full((), B, ttgl.int64) * ttgl.full((), GROUP_SIZE, ttgl.int64) * T64

        nv_64x32: ttgl.constexpr = ttgl.NVMMASharedLayout.get_default_for([64, 32], ttgl.float32)
        nv_128x64: ttgl.constexpr = ttgl.NVMMASharedLayout.get_default_for([128, 64], ttgl.float32)
        nv_64x128: ttgl.constexpr = ttgl.NVMMASharedLayout.get_default_for([64, 128], ttgl.float32)
        nv_32x64: ttgl.constexpr = ttgl.NVMMASharedLayout.get_default_for([32, 64], ttgl.float32)
        nv_nyq: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

        smem_wr_t = ttgl.allocate_shared_memory(ttgl.float32, [64, 32], nv_64x32)
        smem_wh_t = ttgl.allocate_shared_memory(ttgl.float32, [128, 64], nv_128x64)
        smem_iwh_t = ttgl.allocate_shared_memory(ttgl.float32, [64, 128], nv_64x128)
        smem_iwr_t = ttgl.allocate_shared_memory(ttgl.float32, [32, 64], nv_32x64)
        smem_scr = ttgl.allocate_shared_memory(ttgl.float32, [128, 64], nv_128x64)
        smem_nyq = ttgl.allocate_shared_memory(ttgl.float32, [4, 32], nv_nyq)

        tm128_lay: ttgl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        tm32_lay: ttgl.constexpr = TensorMemoryLayout([128, 32], col_stride=1)
        tmem_g = allocate_tensor_memory(ttgl.float32, [128, 128], tm128_lay)
        tmem_x = allocate_tensor_memory(ttgl.float32, [128, 128], tm128_lay)
        tmem_dk = allocate_tensor_memory(ttgl.float32, [128, 128], tm128_lay)
        tmem_cnyq = allocate_tensor_memory(ttgl.float32, [128, 32], tm32_lay)

        bar_mma = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_mma, count=1)
        mma_phase = 0

        lay_128x8: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [32, 1], [4, 1], [1, 0])
        lay_128x32: ttgl.constexpr = ttgl.BlockedLayout([1, 32], [32, 1], [4, 1], [1, 0])
        lay_128x64: ttgl.constexpr = ttgl.BlockedLayout([1, 64], [32, 1], [4, 1], [1, 0])
        lay_32x64: ttgl.constexpr = ttgl.BlockedLayout([1, 16], [32, 1], [1, 4], [1, 0])
        lay_32x32: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [32, 1], [1, 4], [1, 0])
        lay_64x128: ttgl.constexpr = ttgl.BlockedLayout([1, 32], [32, 1], [2, 2], [1, 0])
        lay_64x32: ttgl.constexpr = ttgl.BlockedLayout([1, 16], [32, 1], [2, 2], [1, 0])
        lay_4x32: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
        lay_4x32x32: ttgl.constexpr = ttgl.BlockedLayout([1, 1, 32], [1, 32, 1], [4, 1, 1], [2, 1, 0])
        lay_nyq_rep: ttgl.constexpr = ttgl.SliceLayout(1, lay_4x32x32)

        z32 = ttgl.zeros([128, 32], dtype=ttgl.float32, layout=lay_128x32)
        for q in ttgl.static_range(4):
            tmem_dk.slice(q * 32, 32).store(z32)
        tmem_cnyq.store(z32)

        r32 = ttgl.arange(0, 32, layout=ttgl.SliceLayout(1, lay_32x64)).to(ttgl.int64)
        c64 = ttgl.arange(0, 64, layout=ttgl.SliceLayout(0, lay_32x64)).to(ttgl.int64)
        r64_wr = ttgl.arange(0, 64, layout=ttgl.SliceLayout(1, lay_64x32)).to(ttgl.int64)
        c32_wr = ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, lay_64x32)).to(ttgl.int64)
        smem_wr_t.store(ttgl.load(Wr_blk_ptr + r64_wr[:, None] * 32 + c32_wr[None, :]))
        r128_wh = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, lay_128x64)).to(ttgl.int64)
        c64_wh = ttgl.arange(0, 64, layout=ttgl.SliceLayout(0, lay_128x64)).to(ttgl.int64)
        smem_wh_t.store(ttgl.load(Wh_T_ptr + r128_wh[:, None] * 64 + c64_wh[None, :]))
        r64_iwh = ttgl.arange(0, 64, layout=ttgl.SliceLayout(1, lay_64x128)).to(ttgl.int64)
        c128_iwh = ttgl.arange(0, 128, layout=ttgl.SliceLayout(0, lay_64x128)).to(ttgl.int64)
        smem_iwh_t.store(ttgl.load(IWh_T_ptr + r64_iwh[:, None] * 128 + c128_iwh[None, :]))
        smem_iwr_t.store(ttgl.load(IWr_blk_ptr + r32[:, None] * 64 + c64[None, :]))

        smem_wr = smem_wr_t.permute((1, 0))
        smem_wh = smem_wh_t.permute((1, 0))
        smem_iwh = smem_iwh_t.permute((1, 0))
        smem_iwr = smem_iwr_t.permute((1, 0))

        fence_async_shared()
        ttgl.barrier()

        r128 = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, lay_128x32)).to(ttgl.int64)
        c32 = ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, lay_128x32)).to(ttgl.int64)
        r128_8 = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, lay_128x8)).to(ttgl.int64)
        c8 = ttgl.arange(0, 8, layout=ttgl.SliceLayout(0, lay_128x8)).to(ttgl.int64)
        f_loc = r128 // 32
        h_loc = r128 % 32
        fw_loc8 = r128_8 % 32

        m_nyq_base = pid_bkck * (32 * 32)
        k_base = pid_bkck * (32 * 64)

        base_item = pid_chunk * FRAMES_PER_CTA
        for step in range(0, FRAMES_PER_CTA, 4):
            item = base_item + step + f_loc
            valid = item < total_items
            safe_item = ttgl.where(valid, item, 0)
            t_idx = safe_item % T64
            rem = safe_item // T64
            g_idx = rem % GROUP_SIZE
            b_loc = rem // GROUP_SIZE
            b_idx = bk if FILM_BATCHED else b_loc
            c_idx = ck * GROUP_SIZE + g_idx
            fid = (b_idx * C64 + c_idx) * T64 + t_idx
            row_base = fid * 1024 + h_loc * 32

            dy_val = ttgl.load(dy_ptr + row_base[:, None] + c32[None, :], mask=valid[:, None], other=0.0).to(ttgl.float32)
            tmem_x.slice(0, 32).store(dy_val)
            w_sign = ttgl.load(w_sign_ptr + c32)
            gnyq_1d = ttgl.sum(dy_val * w_sign[None, :], axis=1)
            smem_nyq.store(ttgl.convert_layout(ttgl.reshape(gnyq_1d, [4, 32]), lay_4x32))
            ttgl.barrier()

            tcgen05_mma(tmem_x.slice(0, 32), smem_wr, tmem_x.slice(64, 64), use_acc=False, mbarriers=[bar_mma])
            mbarrier.wait(bar_mma, mma_phase)
            mma_phase ^= 1

            r_re = tmem_x.slice(64, 32).load()
            smem_scr.slice(0, 32, dim=1).store(
                ttgl.reshape(ttgl.permute(ttgl.reshape(r_re, [4, 32, 32]), [0, 2, 1]), [128, 32])
            )
            r_im = tmem_x.slice(96, 32).load()
            smem_scr.slice(32, 32, dim=1).store(
                ttgl.reshape(ttgl.permute(ttgl.reshape(r_im, [4, 32, 32]), [0, 2, 1]), [128, 32])
            )
            fence_async_shared()
            ttgl.barrier()

            tcgen05_mma(smem_scr, smem_wh, tmem_g, use_acc=False, mbarriers=[bar_mma])
            mbarrier.wait(bar_mma, mma_phase)
            mma_phase ^= 1

            x_val = ttgl.load(x_ptr + row_base[:, None] + c32[None, :], mask=valid[:, None], other=0.0).to(ttgl.float32)
            dy_cached = ttgl.convert_layout(tmem_x.slice(0, 32).load(), lay_128x32)
            ds_row = ttgl.sum(dy_cached * x_val, axis=1)
            w_sign2 = ttgl.load(w_sign_ptr + c32)
            xnyq_1d = ttgl.sum(x_val * w_sign2[None, :], axis=1)
            tmem_x.slice(0, 32).store(x_val)

            z_4 = ttgl.zeros([4, 32, 32], dtype=ttgl.float32, layout=lay_4x32x32)
            gnyq_all = smem_nyq.load(lay_nyq_rep)
            gnyq_bcast = ttgl.convert_layout(ttgl.reshape(gnyq_all[:, None, :] + z_4, [128, 32]), lay_128x32)
            m_nyq_h = ttgl.load(M_nyq_bwd_ptr + m_nyq_base + h_loc[:, None] * 32 + c32[None, :])
            d_nyq_col_r = ttgl.sum(gnyq_bcast * m_nyq_h, axis=1)
            ttgl.barrier()

            smem_nyq.store(ttgl.convert_layout(ttgl.reshape(xnyq_1d, [4, 32]), lay_4x32))
            ttgl.barrier()
            xnyq_all = smem_nyq.load(lay_nyq_rep)
            xnyq_bcast = ttgl.convert_layout(ttgl.reshape(xnyq_all[:, None, :] + z_4, [128, 32]), lay_128x32)
            cn_cur = ttgl.convert_layout(tmem_cnyq.load(), lay_128x32)
            tmem_cnyq.store(cn_cur + gnyq_1d[:, None] * xnyq_bcast)
            ttgl.barrier()

            smem_nyq.store(ttgl.convert_layout(ttgl.reshape(ds_row, [4, 32]), lay_4x32))
            ttgl.barrier()
            ds_4 = ttgl.sum(smem_nyq.load(lay_4x32), axis=1)
            ds_128 = ttgl.convert_layout(
                ttgl.reshape(ds_4[:, None] + ttgl.zeros([4, 32], dtype=ttgl.float32, layout=lay_4x32), [128]),
                ttgl.SliceLayout(1, lay_128x32),
            )
            ttgl.store(ds_part_ptr + fid, ds_128, mask=valid & (h_loc == 0))
            ttgl.barrier()

            tcgen05_mma(tmem_x.slice(0, 32), smem_wr, tmem_x.slice(64, 64), use_acc=False, mbarriers=[bar_mma])
            mbarrier.wait(bar_mma, mma_phase)
            mma_phase ^= 1

            xr_re = tmem_x.slice(64, 32).load()
            smem_scr.slice(0, 32, dim=1).store(
                ttgl.reshape(ttgl.permute(ttgl.reshape(xr_re, [4, 32, 32]), [0, 2, 1]), [128, 32])
            )
            xr_im = tmem_x.slice(96, 32).load()
            smem_scr.slice(32, 32, dim=1).store(
                ttgl.reshape(ttgl.permute(ttgl.reshape(xr_im, [4, 32, 32]), [0, 2, 1]), [128, 32])
            )
            fence_async_shared()
            ttgl.barrier()

            tcgen05_mma(smem_scr, smem_wh, tmem_x, use_acc=False, mbarriers=[bar_mma])
            mbarrier.wait(bar_mma, mma_phase)
            mma_phase ^= 1

            for q in ttgl.static_range(8):
                q_off = k_base + fw_loc8[:, None] * 64 + (c8[None, :] + q * 8)
                gr = ttgl.convert_layout(tmem_g.slice(q * 8, 8).load(), lay_128x8)
                gi = ttgl.convert_layout(tmem_g.slice(64 + q * 8, 8).load(), lay_128x8)
                xr = ttgl.convert_layout(tmem_x.slice(q * 8, 8).load(), lay_128x8)
                xi = ttgl.convert_layout(tmem_x.slice(64 + q * 8, 8).load(), lay_128x8)
                dkr = ttgl.convert_layout(tmem_dk.slice(q * 8, 8).load(), lay_128x8)
                tmem_dk.slice(q * 8, 8).store(dkr + gr * xr + gi * xi)
                dki = ttgl.convert_layout(tmem_dk.slice(64 + q * 8, 8).load(), lay_128x8)
                tmem_dk.slice(64 + q * 8, 8).store(dki + gi * xr - gr * xi)
                kbr = ttgl.load(Kb_r_T_ptr + q_off)
                kbi = ttgl.load(Kb_i_T_ptr + q_off)
                tmem_g.slice(q * 8, 8).store(gr * kbr - gi * kbi)
                tmem_g.slice(64 + q * 8, 8).store(gr * kbi + gi * kbr)
            ttgl.barrier()

            tcgen05_mma(tmem_g, smem_iwh, tmem_x.slice(0, 64), use_acc=False, mbarriers=[bar_mma])
            mbarrier.wait(bar_mma, mma_phase)
            mma_phase ^= 1

            c_re = tmem_x.slice(0, 32).load()
            smem_scr.slice(0, 32, dim=1).store(
                ttgl.reshape(ttgl.permute(ttgl.reshape(c_re, [4, 32, 32]), [0, 2, 1]), [128, 32])
            )
            c_im = tmem_x.slice(32, 32).load()
            smem_scr.slice(32, 32, dim=1).store(
                ttgl.reshape(ttgl.permute(ttgl.reshape(c_im, [4, 32, 32]), [0, 2, 1]), [128, 32])
            )
            fence_async_shared()
            ttgl.barrier()

            tcgen05_mma(smem_scr, smem_iwr, tmem_x.slice(64, 32), use_acc=False, mbarriers=[bar_mma])
            mbarrier.wait(bar_mma, mma_phase)
            mma_phase ^= 1

            dx_v = ttgl.convert_layout(tmem_x.slice(64, 32).load(), lay_128x32)
            w_nyq = ttgl.load(w_nyq_ptr + c32)
            s_c = ttgl.load(sc_ptr + c_idx, mask=valid, other=0.0).to(ttgl.float32)
            dy_l1 = ttgl.load(dy_ptr + row_base[:, None] + c32[None, :], mask=valid[:, None], other=0.0).to(ttgl.float32)
            dx_out = dx_v + d_nyq_col_r[:, None] * w_nyq[None, :] + s_c[:, None] * dy_l1
            ttgl.store(dx_ptr + row_base[:, None] + c32[None, :], dx_out.to(dx_ptr.dtype.element_ty), mask=valid[:, None])
            ttgl.barrier()

        mbarrier.invalidate(bar_mma)

        # Deterministic 4-warp reduction + Phase-Shift P applied ONCE!
        smem_scr.slice(0, 32, dim=1).store(ttgl.convert_layout(tmem_dk.slice(0, 32).load(), lay_128x32))
        smem_scr.slice(32, 32, dim=1).store(ttgl.convert_layout(tmem_dk.slice(32, 32).load(), lay_128x32))
        ttgl.barrier()
        sr = (
            smem_scr.slice(0, 32, dim=0).load(lay_32x64)
            + smem_scr.slice(32, 32, dim=0).load(lay_32x64)
            + smem_scr.slice(64, 32, dim=0).load(lay_32x64)
            + smem_scr.slice(96, 32, dim=0).load(lay_32x64)
        )
        ttgl.barrier()

        smem_scr.slice(0, 32, dim=1).store(ttgl.convert_layout(tmem_dk.slice(64, 32).load(), lay_128x32))
        smem_scr.slice(32, 32, dim=1).store(ttgl.convert_layout(tmem_dk.slice(96, 32).load(), lay_128x32))
        ttgl.barrier()
        si = (
            smem_scr.slice(0, 32, dim=0).load(lay_32x64)
            + smem_scr.slice(32, 32, dim=0).load(lay_32x64)
            + smem_scr.slice(64, 32, dim=0).load(lay_32x64)
            + smem_scr.slice(96, 32, dim=0).load(lay_32x64)
        )
        ttgl.barrier()

        p_off = r32[:, None] * 64 + c64[None, :]
        pr = ttgl.load(P_re_T_ptr + p_off)
        pi = ttgl.load(P_im_T_ptr + p_off)
        dk_base = (pid_chunk * BkCk64 + pid_bkck) * (32 * 64)
        ttgl.store(dKr_part_ptr + dk_base + p_off, pr * sr - pi * si)
        ttgl.store(dKi_part_ptr + dk_base + p_off, pr * si + pi * sr)

        smem_scr.slice(0, 32, dim=1).store(ttgl.convert_layout(tmem_cnyq.load(), lay_128x32))
        ttgl.barrier()
        cn = (
            smem_scr.slice(0, 32, dim=0).slice(0, 32, dim=1).load(lay_32x32)
            + smem_scr.slice(32, 32, dim=0).slice(0, 32, dim=1).load(lay_32x32)
            + smem_scr.slice(64, 32, dim=0).slice(0, 32, dim=1).load(lay_32x32)
            + smem_scr.slice(96, 32, dim=0).slice(0, 32, dim=1).load(lay_32x32)
        )
        r32_n = ttgl.arange(0, 32, layout=ttgl.SliceLayout(1, lay_32x32)).to(ttgl.int64)
        c32_n = ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, lay_32x32)).to(ttgl.int64)
        cn_base = (pid_chunk * BkCk64 + pid_bkck) * (32 * 32)
        ttgl.store(C_nyq_part_ptr + cn_base + r32_n[:, None] * 32 + c32_n[None, :], cn)


# =============================================================================
# 3. Execution Implementations & Public `gb300_gluon::*` Custom Ops
# =============================================================================

_GB300_GLUON_AUTOCAST_LIB = torch.library.Library("gb300_gluon", "IMPL")


def _can_use_gluon_tma_nvfp4(x: torch.Tensor, R: int, C: int, use_rht: bool) -> bool:
    return (
        _HAS_GLUON
        and (not isinstance(x, torch._subclasses.FakeTensor))
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and bool(use_rht)
        and R >= 128
        and C >= 128
        and (C % 128 == 0)
        and _gluon_ptr_aligned16(x)
        and is_gluon_sm103_available(x.device)
    )


def _gluon_consume_compiled_seed_buf(
    eff_seed_buf: torch.Tensor,
    *,
    any_sr: bool,
    fallback_was_exact: bool,
) -> tuple[int, torch.Tensor | None, bool, bool, torch.Tensor | None, int]:
    """Consume a `draw_eff_sr_seed_sm103_v1` `int32[3]` buffer (`[eff_xor_gpu, slot4, raw_gpu_seed]`), returning
    `(eff_seed, gpu_buf_override, is_recomputing, was_exact, slot4_snap, pre_ctr)` with zero GPU->CPU `.item()` sync."""
    if isinstance(eff_seed_buf, torch._subclasses.FakeTensor):
        return 0, None, False, bool(fallback_was_exact), None, 1337
    meta = (
        _GLUON_COMPILED_SEED_META.get(eff_seed_buf.untyped_storage())
        if int(eff_seed_buf.storage_offset()) == 0
        else None
    )
    if meta is not None:
        was_exact, host_seed, pre_ctr, used_gpu_seed, consumed_once = meta
        if not consumed_once:
            meta[4] = True
        recomputing = bool(consumed_once)
        if eff_seed_buf.is_cuda and used_gpu_seed and any_sr and eff_seed_buf.numel() >= 3:
            eff_seed = int(host_seed)
            gpu_buf: torch.Tensor | None = eff_seed_buf[2:3]
        elif eff_seed_buf.is_cuda:
            eff_seed = int(host_seed) if any_sr else 0
            gpu_buf = None
        else:
            eff_seed = int(eff_seed_buf[0].item()) if any_sr else 0
            gpu_buf = None
        slot4_snap: torch.Tensor | None = eff_seed_buf[1:2] if eff_seed_buf.numel() >= 2 else None
        return eff_seed, gpu_buf, recomputing, bool(was_exact), slot4_snap, int(pre_ctr)
    # Direct caller passing a custom `eff_seed_buf` tensor:
    if eff_seed_buf.is_cuda:
        return (
            0,
            eff_seed_buf[0:1] if any_sr else None,
            False,
            bool(fallback_was_exact),
            eff_seed_buf[1:2] if eff_seed_buf.numel() >= 2 else None,
            1337,
        )
    return (
        int(eff_seed_buf[0].item()) if any_sr else 0,
        None,
        False,
        bool(fallback_was_exact),
        eff_seed_buf[1:2] if eff_seed_buf.numel() >= 2 else None,
        1337,
    )


def _impl_gluon_nvfp4_quant_delayed(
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
    """Blackwell `sm_103` Gluon TMA `Q64` NVFP4 quantizer (`FUSE_MODE in {0, 2}`) + fast Triton fallback."""
    s_idx = int(site_idx)
    fm = int(fuse_mode)
    is_w = bool(is_weight)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    _gluon_validate_ring(amax_ring, s_idx, dev=x.device)
    if fm == 2:
        if tuple(da.shape) != tuple(x.shape):
            # #1053-6: the fused d(ReLU^2) kernels index `da` with x's [R, C] offsets (undersized `da` -> OOB read).
            raise ValueError(f"fuse_mode=2 requires da.shape == x.shape, got {tuple(da.shape)} vs {tuple(x.shape)}")
        if da.device != x.device:
            raise ValueError(f"fuse_mode=2 requires da.device == x.device, got {da.device} vs {x.device}")

    R_in, C_in = int(x.shape[0]), int(x.shape[1])
    if need_row and (C_in % 64 != 0):
        raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C_in}")
    if need_col and (C_in % 16 != 0):
        raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C_in}")
    if R_in == 0 or not (need_row or need_col):
        return _gluon_empty_nvfp4_outputs(R_in, C_in, bool(need_row), bool(need_col), x.device)

    sr_col_eff = bool(use_sr_col and need_col)
    any_sr = bool(use_sr) or sr_col_eff
    want_gpu_seed = bool(any_sr and auto_sr and x.is_cuda and _gluon_has_up_gpu_sr_seed())
    if eff_seed_buf is not None:
        fb_exact = bool(force_exact_amax) or (not _gluon_is_ring_site_seeded(amax_ring, s_idx))
        eff_seed, gpu_buf, recomputing, was_exact, slot4_snap, _ = _gluon_consume_compiled_seed_buf(
            eff_seed_buf, any_sr=any_sr, fallback_was_exact=fb_exact
        )
        want_gpu_seed = bool(gpu_buf is not None)
    else:
        want_exact = bool(force_exact_amax) or (not _gluon_is_ring_site_seeded(amax_ring, s_idx))
        eff_seed, gpu_buf, recomputing, was_exact, slot4_snap = _gluon_ckpt_draw_or_replay(
            any_sr,
            bool(auto_sr),
            int(sr_seed),
            x.device if want_gpu_seed else None,
            extra_state=want_exact,
            ring_to_snap=amax_ring[s_idx, 4:5] if (not want_exact) else None,
        )
        want_gpu_seed = bool(gpu_buf is not None)
    use_exact = bool(was_exact)
    track_next = not bool(recomputing)

    target_dtype = _gluon_resolve_cuda_compute_dtype(x, is_weight=(is_w and fm == 0))
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    if xc.is_cuda and (not _gluon_ptr_aligned16(xc)):
        xc = xc.clone()
    dac = (da.to(dtype=target_dtype) if da.dtype != target_dtype else da).contiguous() if fm == 2 else xc
    if fm == 2 and dac.is_cuda and (not _gluon_ptr_aligned16(dac)):
        dac = dac.clone()
    R, C = int(xc.shape[0]), int(xc.shape[1])
    dev = xc.device

    if use_exact:
        return _gluon_nvfp4_exact_quant(
            xc, dac, fm, bool(use_rht), bool(use_sr), int(eff_seed), bool(need_row), bool(need_col),
            None if force_exact_amax else amax_ring, s_idx, use_sr_col=sr_col_eff,
            is_weight=is_w, use_gpu_seed=want_gpu_seed,
            sr_seed_buf_override=gpu_buf if (recomputing or eff_seed_buf is not None) else None,
            suppress_ring_update=bool(recomputing),
        )

    if _HAS_TRITON and xc.is_cuda and xc.dtype in (torch.float16, torch.bfloat16, torch.float32) and (C % 64 == 0) and R > 0:
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(C, 128)
        num_c_atoms = _ceil_div(C, 64)
        num_r_atoms = R_pad // 64 if need_col else 1

        eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if any_sr else 0
        gpu_sr_on = bool(want_gpu_seed and gpu_buf is not None)
        gluon_col_ok = bool(use_sr) or (not sr_col_eff)
        amax_slot = slot4_snap if (slot4_snap is not None and recomputing) else amax_ring[s_idx, 4:5]
        next_slot = amax_ring[s_idx, 5:6]
        scale_mult = float(headroom) / NVFP4_MAX_PRODUCT

        if gluon_col_ok and fm == 0 and (R * C >= _GLUON_TMA_FM0_MIN_ELEMS) and _can_use_gluon_tma_nvfp4(xc, R, C, use_rht):
            s_global = torch.empty((1,), device=dev, dtype=torch.float32)
            q_row_u8 = torch.empty((R_pad, C // 2), device=dev, dtype=torch.uint8) if need_row else _gluon_empty_sentinel(dev, torch.uint8)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8) if need_row else _gluon_empty_sentinel(dev, torch.uint8)
            q_col_u8 = torch.empty((C, R_pad // 2), device=dev, dtype=torch.uint8) if need_col else _gluon_empty_sentinel(dev, torch.uint8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8) if need_col else _gluon_empty_sentinel(dev, torch.uint8)
            q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
            s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
            q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
            s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

            x_desc = TensorDescriptor.from_tensor(xc, [128, 128], _GLUON_LAY128_BF16)
            q64_desc = _get_q64_tma_desc(dev)
            n_ctas = min(num_r_tiles * num_c_tiles, _gluon_num_sms(dev) * 3)
            r_args = (
                x_desc, q64_desc,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32,
                amax_slot, next_slot, s_global,
                R_pad, C, num_r_tiles, num_c_tiles, num_c_atoms, num_r_atoms,
                scale_mult, eff_seed_i, gpu_buf if gpu_sr_on else amax_slot,
            )
            ce_vals = (bool(use_sr), bool(need_row), bool(need_col), track_next, True, gpu_sr_on)
            kw = {
                "USE_SR": bool(use_sr),
                "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
                "TRACK_NEXT_AMAX": track_next, "IS_DELAYED": True,
                "USE_GPU_SEED": gpu_sr_on,
                "num_warps": 4, "maxnreg": 128,
            }
            ck_key = (
                "nv4_tma40k", dev.index, bool(use_sr), bool(need_row), bool(need_col), track_next, gpu_sr_on,
                _gluon_int_spec_tag(R_pad), _gluon_int_spec_tag(C),
                _gluon_int_spec_tag(num_r_tiles), _gluon_int_spec_tag(num_c_tiles),
                _gluon_int_spec_tag(num_c_atoms), _gluon_int_spec_tag(num_r_atoms),
            )
            audit_key = ("nv4_tma40k", dev.index, bool(use_sr), bool(need_row), bool(need_col), track_next, gpu_sr_on)
            _gluon_fast_tma_launch(
                _gluon_nvfp4_q64_tma_40k_kernel, ck_key, audit_key,
                (n_ctas,), r_args, ce_vals, kw, dev,
                skip_align_indices=(6, 7, 17),
                skip_eq1_indices=(16,),
            )
            return (
                q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
                s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
                s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                s_global,
            )
        if gluon_col_ok and fm == 2 and _can_use_gluon_tma_nvfp4(xc, R, C, use_rht) and _can_use_gluon_tma_nvfp4(dac, R, C, use_rht):
            s_global = torch.empty((1,), device=dev, dtype=torch.float32)
            q_row_u8 = torch.empty((R_pad, C // 2), device=dev, dtype=torch.uint8) if need_row else _gluon_empty_sentinel(dev, torch.uint8)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8) if need_row else _gluon_empty_sentinel(dev, torch.uint8)
            q_col_u8 = torch.empty((C, R_pad // 2), device=dev, dtype=torch.uint8) if need_col else _gluon_empty_sentinel(dev, torch.uint8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8) if need_col else _gluon_empty_sentinel(dev, torch.uint8)
            q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
            s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
            q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
            s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

            x_desc = TensorDescriptor.from_tensor(xc, [128, 128], _GLUON_LAY128_BF16)
            da_desc = TensorDescriptor.from_tensor(dac, [128, 128], _GLUON_LAY128_BF16)
            q64_desc = _get_q64_tma_desc(dev)
            n_ctas = min(num_r_tiles * num_c_tiles, _gluon_num_sms(dev) * 3)
            r_args = (
                x_desc, da_desc, q64_desc,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32,
                amax_slot, next_slot, s_global,
                R_pad, C, num_r_tiles, num_c_tiles, num_c_atoms, num_r_atoms,
                scale_mult, eff_seed_i, gpu_buf if gpu_sr_on else amax_slot,
            )
            ce_vals = (bool(use_sr), bool(need_row), bool(need_col), track_next, True, gpu_sr_on)
            kw = {
                "USE_SR": bool(use_sr),
                "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
                "TRACK_NEXT_AMAX": track_next, "IS_DELAYED": True,
                "USE_GPU_SEED": gpu_sr_on,
                "num_warps": 4, "maxnreg": 128,
            }
            ck_key = (
                "nv4_dtma72k", dev.index, bool(use_sr), bool(need_row), bool(need_col), track_next, gpu_sr_on,
                _gluon_int_spec_tag(R_pad), _gluon_int_spec_tag(C),
                _gluon_int_spec_tag(num_r_tiles), _gluon_int_spec_tag(num_c_tiles),
                _gluon_int_spec_tag(num_c_atoms), _gluon_int_spec_tag(num_r_atoms),
            )
            audit_key = ("nv4_dtma72k", dev.index, bool(use_sr), bool(need_row), bool(need_col), track_next, gpu_sr_on)
            _gluon_fast_tma_launch(
                _gluon_nvfp4_q64_dualtma_72k_kernel, ck_key, audit_key,
                (n_ctas,), r_args, ce_vals, kw, dev,
                skip_align_indices=(7, 8, 18),
                skip_eq1_indices=(17,),
            )
            return (
                q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
                s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
                s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                s_global,
            )

        return _gluon_launch_up_single_load_raw(
            xc, dac, amax_slot, next_slot, scale_mult, fm, bool(use_rht), bool(use_sr), int(eff_seed),
            bool(need_row), bool(need_col), track_next,
            is_delayed=True, use_sr_col=sr_col_eff, is_weight=is_w, use_gpu_seed=gpu_sr_on,
            sr_seed_buf_override=gpu_buf,
        )

    # Seeded non-CUDA / C % 64 != 0 fallback (uses replayed `eff_seed`, `slot4_snap`, & `track_next`; 0 double seed draw!).
    xc_py = xc.to(torch.bfloat16) if (is_w and fm == 0 and xc.dtype == torch.float32 and not _GLUON_PY_IMPL_HAS_IS_WEIGHT) else xc
    slot4_src = slot4_snap if (slot4_snap is not None and recomputing) else amax_ring[s_idx, 4:5]
    active_f32 = slot4_src.view(torch.float32).to(device=dev)
    scale_mult = float(headroom) / NVFP4_MAX_PRODUCT
    s_glob_override = torch.where(
        active_f32 > 0.0,
        torch.clamp(active_f32 * scale_mult, min=1e-12),
        torch.full_like(active_f32, 1.0 / 6.0),
    )
    py_extra: dict[str, Any] = dict(_gluon_up_sr_col_kw(sr_col_eff))
    if _GLUON_PY_IMPL_HAS_IS_WEIGHT:
        py_extra["is_weight"] = is_w
    with torch.amp.autocast("cpu", enabled=False):
        q_row, s_row, q_col, s_col, s_global, post_max = _so_nv4m._nvfp4_single_load_pytorch_impl(
            xc_py, dac if fm == 2 else xc_py, fm, bool(use_rht), bool(use_sr), int(eff_seed), bool(need_row), bool(need_col),
            s_global_override=s_glob_override, **py_extra,
        )
    if track_next and post_max > 0.0:
        cur_nxt = int(amax_ring[s_idx, 5].item())
        cand_nxt = _so_nv4m._float_to_pos_i32(post_max)
        if cand_nxt > cur_nxt:
            amax_ring[s_idx, 5] = cand_nxt
    return q_row, s_row, q_col, s_col, s_global


def _impl_gluon_nvfp4_batched3_delayed(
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
    use_sr_col: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
    *,
    _pre_resolved_seed: tuple[int, torch.Tensor | None, bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Blackwell `sm_103` Gluon 3-TMA Batched-3 NVFP4 quantizer (`PACK_MODE==1, R > 4096`, `1.20x`) + Triton fallback."""
    s_idx = int(site_idx)
    pm = int(pack_mode)
    if pm not in (0, 1):
        raise ValueError(f"Expected pack_mode in (0, 1), got {pm}")
    if x0.ndim != 2 or x1.shape != x0.shape or x2.shape != x0.shape:
        raise ValueError(f"Expected 3 identical 2D shapes, got {tuple(x0.shape)}, {tuple(x1.shape)}, {tuple(x2.shape)}")
    if x1.device != x0.device or x2.device != x0.device:
        raise ValueError(f"Expected identical devices, got {x0.device}, {x1.device}, {x2.device}")
    # #983-3 / #1524-7: validate BEFORE any kernel indexes `amax_ring_ptr + s_idx * 6 + 4..5`.
    _gluon_validate_ring(amax_ring, s_idx, dev=x0.device)
    if not (float(headroom) > 0.0):
        raise ValueError(f"headroom must be > 0, got {headroom}")

    R_in, C_in = int(x0.shape[0]), int(x0.shape[1])
    if pm == 0 and (R_in > 0 and (R_in % 128 != 0 or C_in % 64 != 0)):
        raise ValueError(f"pack_mode=0 requires R % 128 == 0 and C % 64 == 0, got {(R_in, C_in)}")
    if pm == 1 and (C_in % 128 != 0):
        raise ValueError(f"pack_mode=1 requires C % 128 == 0, got {(R_in, C_in)}")

    sr_col_eff = bool(use_sr_col and need_col)
    any_sr = bool(use_sr) or sr_col_eff
    want_gpu_seed = bool(any_sr and auto_sr and x0.is_cuda and _gluon_is_capturing(x0) and _gluon_has_up_gpu_sr_seed())
    ring_row_snap: torch.Tensor | None = None
    if _pre_resolved_seed is not None:
        eff_seed, gpu_buf, recomputing = _pre_resolved_seed
        want_gpu_seed = bool(gpu_buf is not None)
        use_exact = False
    elif eff_seed_buf is not None:
        fb_exact = bool(force_exact_amax) or (not _gluon_is_ring_site_seeded(amax_ring, s_idx))
        eff_seed, gpu_buf, recomputing, was_exact, slot4_snap_b3, _ = _gluon_consume_compiled_seed_buf(
            eff_seed_buf, any_sr=any_sr, fallback_was_exact=fb_exact
        )
        want_gpu_seed = bool(gpu_buf is not None)
        use_exact = bool(was_exact)
        if recomputing and (not use_exact) and slot4_snap_b3 is not None:
            ring_row_snap = torch.zeros((1, _so_nv4m.NVFP4_RING_SLOTS), device=amax_ring.device, dtype=torch.int32)
            ring_row_snap[0, 4:5].copy_(slot4_snap_b3)
    else:
        want_exact = bool(force_exact_amax) or (not _gluon_is_ring_site_seeded(amax_ring, s_idx))
        eff_seed, gpu_buf, recomputing, was_exact, ring_row_snap = _gluon_ckpt_draw_or_replay(
            any_sr,
            bool(auto_sr),
            int(sr_seed),
            x0.device if want_gpu_seed else None,
            extra_state=want_exact,
            ring_to_snap=amax_ring[s_idx : s_idx + 1] if (not want_exact) else None,
        )
        want_gpu_seed = bool(gpu_buf is not None)
        use_exact = bool(was_exact)
    track_next = not bool(recomputing)

    # #1524-5 + #1524-6: `pack_mode == 0` is packed QKV weights (`wq, wk, wv`): NEVER cast FP32 master weights to FP16
    # under autocast! On `b6a1e0c` (`sr_seed_ptr` kernel) and whenever `use_rht=True`, `_wave7_nvfp4_batched3_128x128_kernel`
    # rounds `val0.to(tl.bfloat16)` in-register (0 HBM copy!); only cold `use_exact` or `bb0530a` `use_rht=False` needs `.to(bf16)`.
    if pm == 0:
        b3k = getattr(_so_nv4q, "_wave7_nvfp4_batched3_128x128_kernel", None)
        b3_names = getattr(b3k, "arg_names", None) or getattr(getattr(b3k, "fn", None), "arg_names", None) or ()
        b3_inreg_bf16 = bool(use_rht) or ("sr_seed_ptr" in b3_names)
        round_w = GLUON_FORCE_LEGACY_IS_WEIGHT_BF16 and (use_exact or (not b3_inreg_bf16) or (not x0.is_cuda))
        x0_w = x0.to(torch.bfloat16) if (round_w and x0.dtype == torch.float32) else x0
        x1_w = x1.to(torch.bfloat16) if (round_w and x1.dtype == torch.float32) else x1
        x2_w = x2.to(torch.bfloat16) if (round_w and x2.dtype == torch.float32) else x2
        if not (x0_w.dtype == x1_w.dtype == x2_w.dtype):
            common_w_dt = torch.promote_types(torch.promote_types(x0_w.dtype, x1_w.dtype), x2_w.dtype)
            x0_w = x0_w.to(dtype=common_w_dt) if x0_w.dtype != common_w_dt else x0_w
            x1_w = x1_w.to(dtype=common_w_dt) if x1_w.dtype != common_w_dt else x1_w
            x2_w = x2_w.to(dtype=common_w_dt) if x2_w.dtype != common_w_dt else x2_w
    else:
        target_dtype = _gluon_resolve_cuda_compute_dtype(x0, is_weight=False)
        if not (x0.dtype == x1.dtype == x2.dtype) and not (x0.is_cuda and torch.is_autocast_enabled("cuda")):
            target_dtype = torch.promote_types(torch.promote_types(x0.dtype, x1.dtype), x2.dtype)
        x0_w = x0.to(dtype=target_dtype) if x0.dtype != target_dtype else x0
        x1_w = x1.to(dtype=target_dtype) if x1.dtype != target_dtype else x1
        x2_w = x2.to(dtype=target_dtype) if x2.dtype != target_dtype else x2

    if R_in == 0 or not (need_row or need_col):
        dev = x0.device
        if pm == 0:
            qr = torch.empty((3, 0, C_in // 2), device=dev, dtype=torch.float4_e2m1fn_x2) if (need_row and (need_row or need_col)) else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
            sr = torch.empty((3, 0, _ceil_div(C_in, 64) * 4), device=dev, dtype=torch.float8_e4m3fn) if (need_row and (need_row or need_col)) else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
            qc = torch.empty((C_in, 0), device=dev, dtype=torch.float4_e2m1fn_x2) if (need_col and (need_row or need_col)) else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
            sc = torch.empty((_ceil_div(C_in, 128) * 128, 0), device=dev, dtype=torch.float8_e4m3fn) if (need_col and (need_row or need_col)) else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        else:
            qr = torch.empty((0, 3 * C_in // 2), device=dev, dtype=torch.float4_e2m1fn_x2) if (need_row and (need_row or need_col)) else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
            sr = torch.empty((0, 3 * _ceil_div(C_in, 64) * 4), device=dev, dtype=torch.float8_e4m3fn) if (need_row and (need_row or need_col)) else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
            qc = torch.empty((3 * C_in, 0), device=dev, dtype=torch.float4_e2m1fn_x2) if (need_col and (need_row or need_col)) else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
            sc = torch.empty((3 * _ceil_div(C_in, 128) * 128, 0), device=dev, dtype=torch.float8_e4m3fn) if (need_col and (need_row or need_col)) else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        return qr, sr, qc, sc, torch.full((1,), 1e-12, device=dev, dtype=torch.float32)

    if use_exact:
        pre = torch.zeros((), device=x0.device, dtype=torch.float32)
        for xi in (x0_w, x1_w, x2_w):
            if xi.numel() > 0:
                mn, mx = torch.aminmax(xi)
                pre = torch.maximum(pre, torch.maximum(mx.float(), -mn.float()))
        pre = torch.nan_to_num(pre, nan=0.0, posinf=3.4e38).clamp(min=0.0, max=3.4e38)
        mult = GLUON_EXACT_RHT_AMAX_MULT if use_rht else 1.0
        scratch = amax_ring.detach().clone()
        scratch[s_idx, 4:5] = (pre * (mult / float(headroom))).reshape(1).to(device=scratch.device, dtype=torch.float32).view(torch.int32)
        scratch[s_idx, 5:6] = 0
        _gluon_mark_ring_seeded_safe(scratch, s_idx)
        try:
            res = _impl_gluon_nvfp4_batched3_delayed(
                x0_w, x1_w, x2_w, scratch, s_idx, headroom, pm, use_rht, use_sr, False, eff_seed, need_row, need_col, False,
                sr_col_eff, _pre_resolved_seed=(eff_seed, gpu_buf, False),
            )
            if (not force_exact_amax) and track_next and (need_row or need_col):
                torch.maximum(amax_ring[s_idx, :5], scratch[s_idx, 5:6].expand(5), out=amax_ring[s_idx, :5])
                amax_ring[s_idx, 5:6].zero_()
                if _gluon_is_capturing(amax_ring) or int(amax_ring[s_idx, 4].item()) > 0:
                    _gluon_mark_ring_site_seeded(amax_ring, s_idx)
            return res
        finally:
            _gluon_clear_work_ring_seeded_cache(scratch)

    c0 = x0_w.contiguous()
    c1 = x1_w.contiguous()
    c2 = x2_w.contiguous()
    if c0.is_cuda and (not _gluon_ptr_aligned16(c0)):
        c0 = c0.clone()
    if c1.is_cuda and (not _gluon_ptr_aligned16(c1)):
        c1 = c1.clone()
    if c2.is_cuda and (not _gluon_ptr_aligned16(c2)):
        c2 = c2.clone()
    R, C = int(c0.shape[0]), int(c0.shape[1])
    ring_launch = ring_row_snap if (recomputing and ring_row_snap is not None) else amax_ring
    s_idx_launch = 0 if (recomputing and ring_row_snap is not None) else s_idx
    if recomputing and ring_row_snap is not None:
        _gluon_mark_ring_seeded_safe(ring_launch, 0)

    if (
        _HAS_GLUON
        and c0.is_cuda
        and pm == 1
        and R > 4096
        and (bool(use_sr) or (not sr_col_eff))
        and _can_use_gluon_tma_nvfp4(c0, R, C, use_rht)
        and _can_use_gluon_tma_nvfp4(c1, R, C, use_rht)
        and _can_use_gluon_tma_nvfp4(c2, R, C, use_rht)
    ):
        dev = c0.device
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        nr = _ceil_div(R_pad, 128)
        nc = _ceil_div(C, 128)
        nc_a = _ceil_div(C, 64)
        nr_a = R_pad // 64 if need_col else 1

        s_glob = torch.empty((1,), device=dev, dtype=torch.float32)
        q_row_u8 = torch.empty((R_pad, 3 * C // 2), device=dev, dtype=torch.uint8) if need_row else _gluon_empty_sentinel(dev, torch.uint8)
        s_row_u8 = torch.empty((nr * 128, 3 * nc_a * 4), device=dev, dtype=torch.uint8) if need_row else _gluon_empty_sentinel(dev, torch.uint8)
        q_col_u8 = torch.empty((3 * C, R_pad // 2), device=dev, dtype=torch.uint8) if need_col else _gluon_empty_sentinel(dev, torch.uint8)
        s_col_u8 = torch.empty((3 * nc * 128, nr_a * 4), device=dev, dtype=torch.uint8) if need_col else _gluon_empty_sentinel(dev, torch.uint8)

        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

        eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if use_sr else 0
        gpu_sr_on = bool(want_gpu_seed and gpu_buf is not None)
        scale_mult = float(headroom) / NVFP4_MAX_PRODUCT

        d0 = TensorDescriptor.from_tensor(c0, [128, 128], _GLUON_LAY128_BF16)
        d1 = TensorDescriptor.from_tensor(c1, [128, 128], _GLUON_LAY128_BF16)
        d2 = TensorDescriptor.from_tensor(c2, [128, 128], _GLUON_LAY128_BF16)
        q64_desc = _get_q64_tma_desc(dev)
        n_ctas = min(3 * nr * nc, _gluon_num_sms(dev) * 3)
        r_args = (
            d0, d1, d2, q64_desc, ring_launch, s_glob,
            q_row_u16, s_row_u32, q_col_u16, s_col_u32,
            R_pad, C, nr, nc, nc_a, nr_a, s_idx_launch, eff_seed_i, scale_mult,
            gpu_buf if gpu_sr_on else ring_launch,
        )
        ce_vals = (1, bool(use_sr), bool(need_row), bool(need_col), track_next, True, gpu_sr_on)
        kw = {
            "PACK_MODE": 1, "USE_SR": bool(use_sr),
            "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
            "TRACK_NEXT_AMAX": track_next, "IS_DELAYED": True,
            "USE_GPU_SEED": gpu_sr_on,
            "num_warps": 4, "maxnreg": 128,
        }
        ck_key = (
            "nv4_b3_tma40k", dev.index, bool(use_sr), bool(need_row), bool(need_col), track_next, gpu_sr_on,
            _gluon_int_spec_tag(R_pad), _gluon_int_spec_tag(C),
            _gluon_int_spec_tag(nr), _gluon_int_spec_tag(nc),
            _gluon_int_spec_tag(nc_a), _gluon_int_spec_tag(nr_a),
        )
        audit_key = ("nv4_b3_tma40k", dev.index, bool(use_sr), bool(need_row), bool(need_col), track_next, gpu_sr_on)
        _gluon_fast_tma_launch(
            _gluon_nvfp4_batched3_tma_40k_kernel, ck_key, audit_key,
            (n_ctas,), r_args, ce_vals, kw, dev,
            skip_align_indices=(19,),
            skip_eq1_indices=(16, 17),
        )
        return (
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_glob,
        )

    b3_kern = getattr(_so_nv4q, "_wave7_nvfp4_batched3_128x128_kernel", None)
    _b3_lp_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if (
        _HAS_TRITON
        and c0.is_cuda
        and c0.dtype in _b3_lp_dtypes
        and c1.dtype in _b3_lp_dtypes
        and c2.dtype in _b3_lp_dtypes
        and b3_kern is not None
    ):
        dev = c0.device
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        nr = _ceil_div(R_pad, 128)
        nc = _ceil_div(C, 128)
        nc_a = _ceil_div(C, 64)
        nr_a = R_pad // 64 if need_col else 1
        s_glob = torch.empty((1,), device=dev, dtype=torch.float32)
        if need_row:
            qr_u8 = torch.empty((3, R_pad, C // 2) if pm == 0 else (R_pad, (3 * C) // 2), device=dev, dtype=torch.uint8)
            sr_u8 = torch.empty((3, nr * 128, nc_a * 4) if pm == 0 else (nr * 128, (3 * nc_a) * 4), device=dev, dtype=torch.uint8)
        else:
            qr_u8 = _gluon_empty_sentinel(dev, torch.uint8)
            sr_u8 = _gluon_empty_sentinel(dev, torch.uint8)
        if need_col:
            qc_u8 = torch.empty((C, (3 * R_pad) // 2) if pm == 0 else (3 * C, R_pad // 2), device=dev, dtype=torch.uint8)
            sc_u8 = torch.empty((nc * 128, (3 * nr_a) * 4) if pm == 0 else ((3 * nc) * 128, nr_a * 4), device=dev, dtype=torch.uint8)
        else:
            qc_u8 = _gluon_empty_sentinel(dev, torch.uint8)
            sc_u8 = _gluon_empty_sentinel(dev, torch.uint8)
        qr_u16 = qr_u8.view(torch.uint16) if need_row else qc_u8.view(torch.uint16)
        sr_u32 = sr_u8.view(-1).view(torch.uint32) if need_row else sc_u8.view(-1).view(torch.uint32)
        qc_u16 = qc_u8.view(torch.uint16) if need_col else qr_u16
        sc_u32 = sc_u8.view(-1).view(torch.uint32) if need_col else sr_u32
        q64_mat = _gluon_get_rht64_bf16(dev) if use_rht else c0
        use_ptx = is_gluon_sm103_available(dev)
        eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if any_sr else 0
        b3_names = getattr(b3_kern, "arg_names", None) or getattr(getattr(b3_kern, "fn", None), "arg_names", None) or ()
        b3_has_sr_ptr = "sr_seed_ptr" in b3_names
        gpu_sr_on = bool(want_gpu_seed and b3_has_sr_ptr and gpu_buf is not None)
        if b3_has_sr_ptr:
            sr_seed_buf = gpu_buf if gpu_sr_on else ring_launch
            r_args_b3: tuple[Any, ...] = (
                c0, c1, c2, q64_mat, ring_launch, s_glob,
                qr_u16, sr_u32, qc_u16, sc_u32, sr_seed_buf,
                R, R_pad, C, nr, nc, nc_a, nr_a, s_idx_launch, eff_seed_i, float(headroom) / NVFP4_MAX_PRODUCT,
            )
            b3_skip_align: tuple[int, ...] = (10,)
            b3_skip_eq1: tuple[int, ...] = (18, 19)
        else:
            r_args_b3 = (
                c0, c1, c2, q64_mat, ring_launch, s_glob,
                qr_u16, sr_u32, qc_u16, sc_u32,
                R, R_pad, C, nr, nc, nc_a, nr_a, s_idx_launch, eff_seed_i, float(headroom) / NVFP4_MAX_PRODUCT,
            )
            b3_skip_align = ()
            b3_skip_eq1 = (17, 18)
        # #1505-1 + #1541: nw_b3 = 4 if use_rht else 8, and never cap `pm == 1` or `float16` to `maxnreg=168` (`0/0 B`).
        nw_b3 = 4 if use_rht else 8
        kw_b3: dict[str, Any] = {
            "PACK_MODE": pm, "USE_RHT": bool(use_rht), "USE_SR": bool(use_sr),
            "USE_PTX": use_ptx, "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
            "TRACK_NEXT_AMAX": track_next, "IS_DELAYED": True,
            "num_warps": nw_b3,
            **_gluon_sr_col_kernel_kw(sr_col_eff),
            **_gluon_rtn_occupancy_kw(nw_b3, (pm != 0) or any_sr or (torch.float16 in (c0.dtype, c1.dtype, c2.dtype))),
        }
        if b3_has_sr_ptr:
            kw_b3["USE_GPU_SEED"] = gpu_sr_on
        ck_b3 = (
            "nv4_b3_triton_fb", dev.index, c0.dtype, c1.dtype, c2.dtype, pm, bool(use_rht), bool(use_sr), sr_col_eff,
            use_ptx, bool(need_row), bool(need_col), track_next, nw_b3, gpu_sr_on, b3_has_sr_ptr,
            _gluon_int_spec_tag(R), _gluon_int_spec_tag(R_pad), _gluon_int_spec_tag(C),
            _gluon_int_spec_tag(nr), _gluon_int_spec_tag(nc), _gluon_int_spec_tag(nc_a), _gluon_int_spec_tag(nr_a),
        )
        _gluon_fast_triton_launch(
            b3_kern, ck_b3, (nr, nc, 3), r_args_b3, kw_b3, dev,
            skip_align_indices=b3_skip_align, skip_eq1_indices=b3_skip_eq1,
        )
        return (
            qr_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            sr_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            qc_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            sc_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_glob,
        )

    with torch.amp.autocast("cpu", enabled=False):
        if recomputing:
            ring_cpu = ring_launch.detach().clone()
            _gluon_mark_ring_seeded_safe(ring_cpu, s_idx_launch)
            try:
                return _so_nv4q._exec_nvfp4_batched3_delayed(
                    c0, c1, c2, ring_cpu, s_idx_launch, float(headroom), pm,
                    bool(use_rht), bool(use_sr), False, int(eff_seed),
                    bool(need_row), bool(need_col), **_gluon_up_sr_col_kw(sr_col_eff),
                )
            finally:
                _so_nv4m._RING_SEEDED_MASK.pop(_so_nv4m._ring_key(ring_cpu), None)
        return _so_nv4q._exec_nvfp4_batched3_delayed(
            c0, c1, c2, amax_ring, s_idx, float(headroom), pm,
            bool(use_rht), bool(use_sr), False, int(eff_seed),
            bool(need_row), bool(need_col), **_gluon_up_sr_col_kw(sr_col_eff),
        )


def _gluon_hyena_fallback_fft_hw(H: int, W: int, KH: int, KW: int, crop_h: int, crop_w: int) -> tuple[int, int]:
    """FFT size for the exact PyTorch fallback: alias-free linear conv AND crop window inside the transform."""
    if crop_h < 0 or crop_w < 0:
        raise ValueError(f"crop must be non-negative, got {(crop_h, crop_w)}")
    return max(2 * H, H + KH - 1, crop_h + H), max(2 * W, W + KW - 1, crop_w + W)


def _can_use_gluon_hyena_fft64(
    x: torch.Tensor,
    k: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> bool:
    if (not _HAS_GLUON) or (not x.is_cuda) or (x.dtype not in (torch.bfloat16, torch.float16)):
        return False
    if x.ndim != 5 or k.ndim != 4:
        return False
    B, C, T, H, W = x.shape
    Bk, C_k, KH, KW = k.shape
    return (
        H == 32
        and W == 32
        and 1 <= KH <= 64
        and 1 <= KW <= 64
        and B > 0
        and C > 0
        and T > 0
        and C_k > 0
        and (C % C_k == 0)
        and (Bk == 1 or Bk == B)
        and (Bk * C_k <= 65535)
        and 0 <= int(crop_h) < 64
        and 0 <= int(crop_w) < 64
        # #962-5 / #935 [P2]: the 64x64 Nyquist kernels are only exact for alias-free crops (native predicate).
        and _so_hnd._can_use_nyq64(H, W, KH, KW, int(crop_h), int(crop_w))
        and is_gluon_sm103_available(x.device)
    )


def _impl_gluon_hyena_fft64_fwd(
    x: torch.Tensor,        # [B, C, T, 32, 32]
    k: torch.Tensor,        # [Bk, C_k, 32, 32]
    shortcut: torch.Tensor, # [C]
    crop_h: int,
    crop_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(out, Kr, Ki, Knr, Kni)` using 4-frame Block-Complex TF32 `tcgen05_mma` (`1.75x`, `0` spills!)."""
    target_dtype = _gluon_resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    # #1694-5a: NEVER downcast BF16/FP32 filter `k` to FP16 when `x` is FP16 (fp16 max=65504 -> Inf/NaN!).
    kc = (k.float() if (k.dtype == torch.float64 and xc.is_cuda) else k).contiguous()
    sc = (shortcut.float() if (shortcut.dtype == torch.float64 and xc.is_cuda and xc.dtype != torch.float64) else shortcut).contiguous()
    B, C, T, H, W = xc.shape
    Bk, C_k, KH, KW = kc.shape

    if B == 0 or C == 0 or T == 0:
        BkCk = Bk * C_k
        if not xc.is_cuda:
            e = torch.empty((0,), device=xc.device, dtype=torch.float32)
            return torch.empty_like(xc), e, e.clone(), e.clone(), e.clone()
        return (
            torch.empty_like(xc),
            torch.empty((BkCk, 64, 32), device=xc.device, dtype=torch.float32),
            torch.empty((BkCk, 64, 32), device=xc.device, dtype=torch.float32),
            torch.empty((BkCk, 64), device=xc.device, dtype=torch.float32),
            torch.empty((BkCk, 64), device=xc.device, dtype=torch.float32),
        )

    if _can_use_gluon_hyena_fft64(xc, kc, crop_h, crop_w):
        dev = xc.device
        group_size = C // C_k
        BkCk = Bk * C_k
        film_batched = Bk > 1
        prec = _so_hnd._dot_prec_for_dtype(xc.dtype)
        kh_pad = _so_hnd._next_pow2_min16(KH)
        kw_pad = _so_hnd._next_pow2_min16(KW)
        tabk = _so_hnd._get_spatial_2d_dft_tables(KH, KW, 64, 64, 0, 0, KH, KW, dev)

        Kr = torch.empty((BkCk, 64, 32), device=dev, dtype=torch.float32)
        Ki = torch.empty((BkCk, 64, 32), device=dev, dtype=torch.float32)
        Knr = torch.empty((BkCk, 64), device=dev, dtype=torch.float32)
        Kni = torch.empty((BkCk, 64), device=dev, dtype=torch.float32)
        _gluon_fast_triton_launch(
            _so_hnd._rfft2_64_s32_kernel,
            ("hnd_rfft2_k", dev.index, kc.dtype, KH, KW, prec),
            (BkCk,),
            (kc.view(BkCk, KH, KW), tabk["Wr_re32"], tabk["Wr_im32"], tabk["w_sign"], tabk["Wh_re"], tabk["Wh_im"], Kr, Ki, Knr, Kni),
            {"H_in": KH, "W_in": KW, "H_in_pad": kh_pad, "W_in_pad": kw_pad, "PREC": prec, "num_warps": 4},
            dev,
        )

        btab = _get_gluon_hyena_fft64_tables(crop_h, crop_w, dev)
        Kr_T = torch.empty((BkCk, 32, 64), device=dev, dtype=torch.float32)
        Ki_T = torch.empty((BkCk, 32, 64), device=dev, dtype=torch.float32)
        M_nyq = torch.empty((BkCk, 32, 32), device=dev, dtype=torch.float32)
        _gluon_fast_triton_launch(
            _gluon_hyena_precompute_k_kernel,
            ("hnd_pre_k_fwd", dev.index),
            (BkCk,),
            (
                Kr, Ki, Knr, Kni,
                btab["Wh_re"], btab["Wh_im"], btab["IWh_f_re"], btab["IWh_f_im"],
                btab["P_re_T"], btab["P_im_T"], btab["Pn_re"], btab["Pn_im"],
                Kr_T, Ki_T, M_nyq,
            ),
            {"IS_BWD": False, "num_warps": 4},
            dev,
        )

        total_items = (group_size * T) if film_batched else (B * group_size * T)
        fpc = 32 if total_items >= 64 else (16 if total_items >= 16 else 4)
        n_chunks = _ceil_div(total_items, fpc)
        out = torch.empty_like(xc)
        _gluon_fast_triton_launch(
            _gluon_hyena_fft64_fwd_kernel,
            (
                "hnd_fft64_fwd", dev.index, xc.dtype, sc.dtype, group_size, fpc, film_batched,
                _gluon_int_spec_tag(B), _gluon_int_spec_tag(C), _gluon_int_spec_tag(C_k), _gluon_int_spec_tag(T),
            ),
            (n_chunks, BkCk),
            (
                xc.view(-1, 32, 32), Kr_T, Ki_T, M_nyq, sc,
                btab["Wr_blk_T"], btab["Wh_T_T"], btab["IWh_f_T_T"], btab["IWr_f_blk_T"],
                btab["w_sign"], btab["w_nyq_f"],
                out.view(-1, 32, 32),
                B, C, C_k, T,
            ),
            {"GROUP_SIZE": group_size, "FRAMES_PER_CTA": fpc, "FILM_BATCHED": film_batched, "num_warps": 4},
            dev,
        )
        return out, Kr, Ki, Knr, Kni

    # Exact fallback (CPU / FP32 / FP64 / non-32x32)
    if (
        xc.is_cuda
        and _HAS_TRITON
        and xc.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and kc.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and _so_hnd._can_use_nyq64(H, W, KH, KW, int(crop_h), int(crop_w))
    ):
        out, _, _, _, _, Kr, Ki, Knr, Kni = _so_hnd._hyena_fftconv2d_v2_fwd_op(xc, kc, sc, int(crop_h), int(crop_w), False)
        return out, Kr, Ki, Knr, Kni

    group_size = C // C_k
    k_exp = k if group_size == 1 else k.repeat_interleave(group_size, dim=1)
    # #935 [P2] / #962-5: pad enough for an alias-free LINEAR conv at any crop (fixed `2H x 2W` aliased
    # `crop_h=0, KH>H` and crashed `crop_h > H`).
    FH, FW = _gluon_hyena_fallback_fft_hw(H, W, KH, KW, int(crop_h), int(crop_w))
    fft_dt = torch.float64 if (xc.dtype == torch.float64 or k.dtype == torch.float64) else torch.float32
    fx = torch.fft.rfft2(xc.to(fft_dt), s=(FH, FW), dim=(3, 4))
    fk = torch.fft.rfft2(k_exp.to(fft_dt), s=(FH, FW), dim=(2, 3)).unsqueeze(2)
    h_full = torch.fft.irfft2(fx * fk, s=(FH, FW), dim=(3, 4))
    out = (
        h_full[:, :, :, crop_h : crop_h + H, crop_w : crop_w + W]
        + shortcut.to(fft_dt).view(1, C, 1, 1, 1) * xc.to(fft_dt)
    ).to(xc.dtype)
    if xc.is_cuda:
        BkCk = Bk * C_k
        return (
            out,
            torch.zeros((BkCk, 64, 32), device=xc.device, dtype=torch.float32),
            torch.zeros((BkCk, 64, 32), device=xc.device, dtype=torch.float32),
            torch.zeros((BkCk, 64), device=xc.device, dtype=torch.float32),
            torch.zeros((BkCk, 64), device=xc.device, dtype=torch.float32),
        )
    return (
        out,
        torch.empty((0,), device=xc.device, dtype=torch.float32),
        torch.empty((0,), device=xc.device, dtype=torch.float32),
        torch.empty((0,), device=xc.device, dtype=torch.float32),
        torch.empty((0,), device=xc.device, dtype=torch.float32),
    )


def _impl_gluon_hyena_fft64_bwd(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    dy: torch.Tensor,
    Kr: torch.Tensor,
    Ki: torch.Tensor,
    Knr: torch.Tensor,
    Kni: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(dx, dk, ds)` via `0`-spill `TMEM-ACC` Fused Single-Pass `dx+ds+dK` (`~1.55x`, `0.0` determinism!)."""
    target_dtype = _gluon_resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    # #1694-5a: NEVER downcast BF16/FP32 filter `k` to FP16 when `x` is FP16.
    kc = (k.float() if (k.dtype == torch.float64 and xc.is_cuda) else k).contiguous()
    dyc = (dy.to(dtype=target_dtype) if dy.dtype != target_dtype else dy).contiguous()
    sc = (shortcut.float() if (shortcut.dtype == torch.float64 and xc.is_cuda and xc.dtype != torch.float64) else shortcut).contiguous()
    B, C, T, H, W = xc.shape
    Bk, C_k, KH, KW = kc.shape

    if B == 0 or C == 0 or T == 0:
        return (
            torch.zeros(x.shape, device=x.device, dtype=x.dtype),
            torch.zeros(k.shape, device=k.device, dtype=k.dtype),
            torch.zeros(shortcut.shape, device=shortcut.device, dtype=shortcut.dtype),
        )

    if _can_use_gluon_hyena_fft64(xc, kc, crop_h, crop_w) and Kr.numel() == Bk * C_k * 64 * 32:
        dev = xc.device
        group_size = C // C_k
        BkCk = Bk * C_k
        film_batched = Bk > 1
        prec = _so_hnd._dot_prec_for_dtype(xc.dtype)
        btab = _get_gluon_hyena_fft64_tables(crop_h, crop_w, dev)

        Kb_r_T = torch.empty((BkCk, 32, 64), device=dev, dtype=torch.float32)
        Kb_i_T = torch.empty((BkCk, 32, 64), device=dev, dtype=torch.float32)
        M_nyq_bwd = torch.empty((BkCk, 32, 32), device=dev, dtype=torch.float32)
        _gluon_fast_triton_launch(
            _gluon_hyena_precompute_k_kernel,
            ("hnd_pre_k_bwd", dev.index),
            (BkCk,),
            (
                Kr.contiguous(), Ki.contiguous(), Knr.contiguous(), Kni.contiguous(),
                btab["Wh_re"], btab["Wh_im"], btab["IWh_0_re"], btab["IWh_0_im"],
                btab["P_re_T"], btab["P_im_T"], btab["Pn_re"], btab["Pn_im"],
                Kb_r_T, Kb_i_T, M_nyq_bwd,
            ),
            {"IS_BWD": True, "num_warps": 4},
            dev,
        )

        total_items = (group_size * T) if film_batched else (B * group_size * T)
        fpc = 64 if total_items >= 128 else (32 if total_items >= 32 else (16 if total_items >= 16 else 4))
        n_chunks = _ceil_div(total_items, fpc)

        dx_out = torch.empty_like(xc)
        ds_part = torch.empty((B * C * T,), device=dev, dtype=torch.float32)
        dKr_part = torch.empty((n_chunks, BkCk, 32, 64), device=dev, dtype=torch.float32)
        dKi_part = torch.empty((n_chunks, BkCk, 32, 64), device=dev, dtype=torch.float32)
        C_nyq_part = torch.empty((n_chunks, BkCk, 32, 32), device=dev, dtype=torch.float32)

        _gluon_fast_triton_launch(
            _gluon_hyena_fft64_bwd_fused_kernel,
            (
                "hnd_fft64_bwd", dev.index, xc.dtype, dyc.dtype, sc.dtype, group_size, fpc, film_batched,
                _gluon_int_spec_tag(B), _gluon_int_spec_tag(C), _gluon_int_spec_tag(C_k),
                _gluon_int_spec_tag(T), _gluon_int_spec_tag(BkCk),
            ),
            (n_chunks, BkCk),
            (
                xc.view(-1, 32, 32), dyc.view(-1, 32, 32),
                Kb_r_T, Kb_i_T, M_nyq_bwd, sc,
                btab["Wr_blk_T"], btab["Wh_T_T"], btab["IWh_0_T_T"], btab["IWr_0_blk_T"],
                btab["P_re_T"], btab["P_im_T"], btab["w_sign"], btab["w_nyq_0"],
                dx_out.view(-1, 32, 32), ds_part, dKr_part, dKi_part, C_nyq_part,
                B, C, C_k, T, BkCk,
            ),
            {"GROUP_SIZE": group_size, "FRAMES_PER_CTA": fpc, "FILM_BATCHED": film_batched, "num_warps": 4},
            dev,
        )

        dK_re = torch.empty((BkCk, 64, 33), device=dev, dtype=torch.float32)
        dK_im = torch.empty((BkCk, 64, 33), device=dev, dtype=torch.float32)
        _gluon_fast_triton_launch(
            _gluon_hyena_pack_dk_spec_64_kernel,
            ("hnd_pack_dk_spec", dev.index, _gluon_int_spec_tag(BkCk), _gluon_int_spec_tag(n_chunks)),
            (BkCk,),
            (
                dKr_part, dKi_part, C_nyq_part,
                btab["Wh_re"], btab["Wh_im"], btab["Pn_re"], btab["Pn_im"],
                dK_re, dK_im, BkCk, n_chunks,
            ),
            {"num_warps": 4},
            dev,
        )

        kh_pad = _so_hnd._next_pow2_min16(KH)
        kw_pad = _so_hnd._next_pow2_min16(KW)
        tab_dk = _so_hnd._get_spatial_2d_dft_tables(KH, KW, 64, 64, 0, 0, KH, KW, dev)
        dk_kern_dt = torch.float32 if k.dtype == torch.float64 else k.dtype
        dk_out = torch.empty((BkCk, KH, KW), device=dev, dtype=dk_kern_dt)
        nw_dk = 2 if (kh_pad <= 32 and kw_pad <= 32) else 4
        _gluon_fast_triton_launch(
            _so_hnd._triton_irfft2_64_nyq_crop_kernel,
            ("hnd_irfft2_dk", dev.index, dk_kern_dt, KH, KW, prec),
            (BkCk,),
            (
                dK_re, dK_im,
                tab_dk["IWh_re"], tab_dk["IWh_im"],
                tab_dk["IWr_re32"], tab_dk["IWr_im32"],
                tab_dk["w_nyq"], dk_out,
            ),
            {"H_out": KH, "W_out": KW, "H_out_pad": kh_pad, "W_out_pad": kw_pad, "PREC": prec, "num_warps": nw_dk},
            dev,
        )

        ds_kern_dt = torch.float32 if shortcut.dtype == torch.float64 else shortcut.dtype
        ds_out = torch.empty((C,), device=dev, dtype=ds_kern_dt)
        _gluon_fast_triton_launch(
            _gluon_hyena_reduce_ds_kernel,
            ("hnd_red_ds", dev.index, ds_kern_dt, _gluon_int_spec_tag(B), _gluon_int_spec_tag(C), _gluon_int_spec_tag(T)),
            (_ceil_div(C, 128),),
            (ds_part, ds_out, B, C, T),
            {"BLOCK_C": 128, "num_warps": 4},
            dev,
        )
        if dx_out.dtype != x.dtype:
            dx_out = dx_out.to(dtype=x.dtype)
        dk_ret = dk_out.view(Bk, C_k, KH, KW)
        if dk_ret.dtype != k.dtype:
            dk_ret = dk_ret.to(dtype=k.dtype)
        ds_ret = ds_out.reshape(shortcut.shape)
        if ds_ret.dtype != shortcut.dtype:
            ds_ret = ds_ret.to(dtype=shortcut.dtype)
        return dx_out, dk_ret, ds_ret

    if (
        xc.is_cuda
        and _HAS_TRITON
        and xc.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and kc.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and _so_hnd._can_use_nyq64(H, W, KH, KW, int(crop_h), int(crop_w))
    ):
        empty = xc.new_empty(0)
        with torch.amp.autocast("cuda", enabled=False):
            dx_fb, dk_fb, ds_fb = _so_hnd._hyena_fftconv2d_v2_bwd_op(
                xc, kc, sc, dyc, empty, empty, empty, empty, Kr, Ki, Knr, Kni, int(crop_h), int(crop_w)
            )
        if dx_fb.dtype != x.dtype:
            dx_fb = dx_fb.to(dtype=x.dtype)
        if dk_fb.dtype != k.dtype:
            dk_fb = dk_fb.to(dtype=k.dtype)
        if ds_fb.dtype != shortcut.dtype:
            ds_fb = ds_fb.to(dtype=shortcut.dtype)
        return dx_fb, dk_fb, ds_fb

    # Pure PyTorch exact reference (CPU / FP32 / FP64 / non-nyq64 fallback)
    group_size = C // C_k
    FH, FW = _gluon_hyena_fallback_fft_hw(H, W, KH, KW, int(crop_h), int(crop_w))
    fft_dt = torch.float64 if (x.dtype == torch.float64 or k.dtype == torch.float64 or dy.dtype == torch.float64) else torch.float32
    xf = xc.to(fft_dt)
    kf = k.to(fft_dt)
    dyf = dyc.to(fft_dt)
    dy_pad = torch.zeros((B, C, T, FH, FW), device=xc.device, dtype=fft_dt)
    dy_pad[:, :, :, crop_h : crop_h + H, crop_w : crop_w + W] = dyf
    G = torch.fft.rfft2(dy_pad, s=(FH, FW), dim=(3, 4))
    X = torch.fft.rfft2(xf, s=(FH, FW), dim=(3, 4))
    K = torch.fft.rfft2(kf, s=(FH, FW), dim=(2, 3))
    K_exp = K if group_size == 1 else K.repeat_interleave(group_size, dim=1)
    dx_full = torch.fft.irfft2(G * torch.conj(K_exp).unsqueeze(2), s=(FH, FW), dim=(3, 4))
    dx = (dx_full[:, :, :, :H, :W] + shortcut.to(fft_dt).view(1, C, 1, 1, 1) * dyf).to(x.dtype).contiguous()
    dK_full = G * torch.conj(X)
    if group_size > 1:
        dK_full = dK_full.view(B, C_k, group_size, T, FH, FW // 2 + 1).sum(dim=(2, 3))
    else:
        dK_full = dK_full.sum(dim=2)
    if Bk == 1:
        dK_full = dK_full.sum(dim=0, keepdim=True)
    dk = torch.fft.irfft2(dK_full, s=(FH, FW), dim=(2, 3))[:, :, :KH, :KW].to(k.dtype).contiguous()
    ds = (dyf * xf).sum(dim=(0, 2, 3, 4)).reshape(shortcut.shape).to(shortcut.dtype).contiguous()
    return dx, dk, ds


# ---- Public `gb300_gluon::*` Custom Ops + Stride-Exact Fake + Public AutocastCUDA ----

@torch.library.custom_op(
    "gb300_gluon::draw_eff_sr_seed_sm103_v1",
    mutates_args=(),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _draw_eff_sr_seed_sm103_v1(
    x_ref: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    has_ring: bool,
    force_exact_amax: bool,
    any_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    use_gpu_seed: bool,
    advance_gpu_mode: int = 0,
) -> torch.Tensor:
    """Effectful (`_EffectType.ORDERED` -> `MUST_SAVE`) 12-byte `int32[3]` seed & slot-4 draw (#1627, #1629, #1615-B1-1).

    Executes strictly ONCE per compiled `checkpoint(use_reentrant=False)` step (ordered after any `amax_ring`
    rotation), advancing/reading `_GPU_SR_SEED_BUFS` strictly at runtime outside Dynamo and saving
    `[eff_seed_xor_gpu, slot4_i32, raw_gpu_seed_i32]` so Pass 2 recomputes bit-identically with `0` redraws!
    """
    dev = x_ref.device
    adv_m = int(advance_gpu_mode)
    if adv_m != 0 and dev.type == "cuda" and _gluon_has_up_gpu_sr_seed():
        if adv_m == 1 or (adv_m == 2 and _gluon_is_capturing(dev)):
            _gluon_advance_up_gpu_sr_seed(dev)
    pre_ctr = int(getattr(_so_nv4m, "_SR_STEP_COUNTER", 1337))
    if any_sr:
        host_seed = (int(_so_nv4m._next_sr_seed()) if auto_sr else int(sr_seed)) & 0x7FFFFFFF
    else:
        host_seed = 0
    s_idx = int(site_idx)
    if (not has_ring) or force_exact_amax:
        was_exact = True
    else:
        _gluon_validate_ring(amax_ring, s_idx, dev=dev)
        was_exact = not _gluon_is_ring_site_seeded(amax_ring, s_idx)

    sr_buf = _gluon_up_gpu_sr_seed_buf(dev) if (dev.type == "cuda" and _gluon_has_up_gpu_sr_seed()) else None
    with torch.inference_mode(False):
        out = torch.empty((3,), device=dev, dtype=torch.int32)
        out[0:1].fill_(host_seed)
        used_gpu = bool(use_gpu_seed and any_sr and dev.type == "cuda" and sr_buf is not None and sr_buf.numel() > 0)
        if dev.type == "cuda" and sr_buf is not None and sr_buf.numel() > 0:
            out[2:3].copy_(sr_buf[0:1])
            if used_gpu:
                out[0:1].bitwise_xor_(sr_buf[0:1])
        else:
            out[2:3].zero_()
        if has_ring and amax_ring.numel() > 0:
            out[1:2].copy_(amax_ring[s_idx, 4:5])
        else:
            out[1:2].zero_()

    if not isinstance(out, torch._subclasses.FakeTensor):
        _GLUON_COMPILED_SEED_META[out.untyped_storage()] = [bool(was_exact), int(host_seed), int(pre_ctr), used_gpu, False]
    return out


@_draw_eff_sr_seed_sm103_v1.register_fake
def _(
    x_ref: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    has_ring: bool,
    force_exact_amax: bool,
    any_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    use_gpu_seed: bool,
    advance_gpu_mode: int = 0,
) -> torch.Tensor:
    return torch.empty((3,), device=x_ref.device, dtype=torch.int32)


def _draw_eff_sr_seed_sm103_ac(
    x_ref, amax_ring, site_idx, has_ring, force_exact_amax, any_sr, auto_sr, sr_seed, use_gpu_seed, advance_gpu_mode=0,
):
    with torch.amp.autocast("cuda", enabled=False):
        return _draw_eff_sr_seed_sm103_v1(
            x_ref, amax_ring, site_idx, has_ring, force_exact_amax, any_sr, auto_sr, sr_seed, use_gpu_seed, advance_gpu_mode,
        )


_GB300_GLUON_AUTOCAST_LIB.impl("draw_eff_sr_seed_sm103_v1", _draw_eff_sr_seed_sm103_ac, "AutocastCUDA")
if _HAS_ORDERED_EFFECTS and callable(_register_effectful_op):
    _register_effectful_op(torch.ops.gb300_gluon.draw_eff_sr_seed_sm103_v1.default, _EffectType.ORDERED)


def _gluon_compiled_draw_seed(
    x_ref: torch.Tensor,
    amax_ring: torch.Tensor | None,
    site_idx: int,
    has_ring: bool,
    force_exact_amax: bool,
    any_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    use_gpu_seed: bool,
    advance_gpu_mode: int = 0,
) -> torch.Tensor:
    dev = x_ref.device
    empty_i32 = torch.empty((0,), device=dev, dtype=torch.int32)
    ring_t = amax_ring if (has_ring and amax_ring is not None) else empty_i32
    return _draw_eff_sr_seed_sm103_v1(
        x_ref,
        ring_t,
        int(site_idx),
        bool(has_ring),
        bool(force_exact_amax),
        bool(any_sr),
        bool(auto_sr),
        int(sr_seed),
        bool(use_gpu_seed and dev.type == "cuda" and _gluon_has_up_gpu_sr_seed()),
        int(advance_gpu_mode),
    )


@torch.library.custom_op(
    "gb300_gluon::nvfp4_quant_delayed_sm103_v1",
    mutates_args=("amax_ring",),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _nvfp4_quant_delayed_sm103_v1(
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
    _gluon_recover_autofunc_seeded_mask(amax_ring)
    return _impl_gluon_nvfp4_quant_delayed(
        x, da, amax_ring, site_idx, headroom, fuse_mode,
        use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col, is_weight, eff_seed_buf,
    )


@_nvfp4_quant_delayed_sm103_v1.register_fake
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
    R, C = x.shape
    dev = x.device
    if R == 0 or not (need_row or need_col):
        return _gluon_empty_nvfp4_outputs(int(R), int(C), bool(need_row), bool(need_col), dev)
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    nr = _ceil_div(R_pad, 128)
    nc = _ceil_div(C, 128)
    nc_a = _ceil_div(C, 64)
    nr_a = R_pad // 64 if need_col else 1
    return (
        torch.empty((R_pad, C // 2), device=dev, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty((nr * 128, nc_a * 4), device=dev, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((C, R_pad // 2), device=dev, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty((nc * 128, nr_a * 4), device=dev, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((1,), device=dev, dtype=torch.float32),
    )


def _nvfp4_quant_delayed_sm103_ac(
    x, da, amax_ring, site_idx, headroom, fuse_mode,
    use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax,
    use_sr_col=False, is_weight=False, eff_seed_buf=None,
):
    dt = torch.get_autocast_dtype("cuda")
    # #1524-6: preserve incoming weight dtype (`FP32` master weight must NOT be cast to `FP16` under autocast!).
    xc = x if (bool(is_weight) and int(fuse_mode) == 0) else _gluon_cast_cuda_autocast_fp(x, dt)
    dac = _gluon_cast_cuda_autocast_fp(da, dt) if int(fuse_mode) == 2 else da
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_quant_delayed_sm103_v1(
            xc, dac, amax_ring, site_idx, headroom, fuse_mode,
            use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col, is_weight, eff_seed_buf,
        )


_GB300_GLUON_AUTOCAST_LIB.impl("nvfp4_quant_delayed_sm103_v1", _nvfp4_quant_delayed_sm103_ac, "AutocastCUDA")


def _impl_gluon_nvfp4_quant_dual_auto_sr(
    x: torch.Tensor,
    aux: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ring-less Dual-Axis NVFP4 quantizer (`2.5x` RHT bound matching upstream `_nvfp4_quant_dual_auto_sr_v1`) with:
    - `[A01]` `is_weight` rounding on both `bb0530a` and `b6a1e0c` (and under FP16 autocast, #1524-5/#1524-6),
    - CUDA-Graph capture GPU SR seed XOR (`#1524-4`, `#1615-B1-3a`),
    - Eager nested `_CheckpointFrame` + compiled `_EffectType.ORDERED` seed replay (`#1524-2`, `#1615`, `#1627`)."""
    fm = int(act_mode)
    is_w = bool(is_weight)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    if fm == 2:
        if tuple(aux.shape) != tuple(x.shape):
            raise ValueError(f"act_mode=2 requires aux.shape == x.shape, got {tuple(aux.shape)} vs {tuple(x.shape)}")
        if aux.device != x.device:
            raise ValueError(f"act_mode=2 requires aux.device == x.device, got {aux.device} vs {x.device}")
    R_in, C_in = int(x.shape[0]), int(x.shape[1])
    if need_row and (C_in % 64 != 0):
        raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C_in}")
    if need_col and (C_in % 16 != 0):
        raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C_in}")
    if R_in == 0 or not (need_row or need_col):
        return _gluon_empty_nvfp4_outputs(R_in, C_in, bool(need_row), bool(need_col), x.device)

    sr_col_eff = bool(use_sr_col and need_col)
    any_sr = bool(use_sr) or sr_col_eff
    want_gpu_seed = bool(any_sr and x.is_cuda and _gluon_is_capturing(x) and _gluon_has_up_gpu_sr_seed())
    if eff_seed_buf is not None:
        eff_seed, gpu_buf, recomputing, _, _, _ = _gluon_consume_compiled_seed_buf(
            eff_seed_buf, any_sr=any_sr, fallback_was_exact=True
        )
        want_gpu_seed = bool(gpu_buf is not None)
    else:
        eff_seed, gpu_buf, recomputing, _, _ = _gluon_ckpt_draw_or_replay(
            any_sr, True, 0, x.device if want_gpu_seed else None
        )
        want_gpu_seed = bool(gpu_buf is not None)
    target_dtype = _gluon_resolve_cuda_compute_dtype(x, is_weight=(is_w and fm == 0))
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    if xc.is_cuda and (not _gluon_ptr_aligned16(xc)):
        xc = xc.clone()
    dac = (aux.to(dtype=target_dtype) if aux.dtype != target_dtype else aux).contiguous() if fm == 2 else xc
    if fm == 2 and dac.is_cuda and (not _gluon_ptr_aligned16(dac)):
        dac = dac.clone()
    return _gluon_nvfp4_exact_quant(
        xc, dac, fm, bool(use_rht), bool(use_sr), int(eff_seed), bool(need_row), bool(need_col),
        None, 0, use_sr_col=sr_col_eff, is_weight=is_w, use_gpu_seed=want_gpu_seed,
        rht_amax_mult=2.5,
        sr_seed_buf_override=gpu_buf if (recomputing or eff_seed_buf is not None) else None,
        suppress_ring_update=True,
    )


@torch.library.custom_op(
    "gb300_gluon::nvfp4_quant_dual_auto_sr_sm103_v1",
    mutates_args=(),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _nvfp4_quant_dual_auto_sr_sm103_v1(
    x: torch.Tensor,
    aux: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gluon_nvfp4_quant_dual_auto_sr(
        x, aux, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight, eff_seed_buf
    )


@_nvfp4_quant_dual_auto_sr_sm103_v1.register_fake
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
    eff_seed_buf: torch.Tensor | None = None,
):
    R, C = x.shape
    dev = x.device
    if R == 0 or not (need_row or need_col):
        return _gluon_empty_nvfp4_outputs(int(R), int(C), bool(need_row), bool(need_col), dev)
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    nr = _ceil_div(R_pad, 128)
    nc = _ceil_div(C, 128)
    nc_a = _ceil_div(C, 64)
    nr_a = R_pad // 64 if need_col else 1
    return (
        torch.empty((R_pad, C // 2), device=dev, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty((nr * 128, nc_a * 4), device=dev, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((C, R_pad // 2), device=dev, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty((nc * 128, nr_a * 4), device=dev, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((1,), device=dev, dtype=torch.float32),
    )


def _nvfp4_quant_dual_auto_sr_sm103_ac(
    x, aux, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col=False, is_weight=False, eff_seed_buf=None,
):
    dt = torch.get_autocast_dtype("cuda")
    xc = x if (bool(is_weight) and int(act_mode) == 0) else _gluon_cast_cuda_autocast_fp(x, dt)
    ac = _gluon_cast_cuda_autocast_fp(aux, dt) if int(act_mode) == 2 else aux
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_quant_dual_auto_sr_sm103_v1(
            xc, ac, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight, eff_seed_buf
        )


_GB300_GLUON_AUTOCAST_LIB.impl("nvfp4_quant_dual_auto_sr_sm103_v1", _nvfp4_quant_dual_auto_sr_sm103_ac, "AutocastCUDA")


@torch.library.custom_op("gb300_gluon::advance_gpu_sr_seed_sm103_v1", mutates_args=("sr_seed_buf",))
def _advance_gpu_sr_seed_sm103_v1(sr_seed_buf: torch.Tensor, only_if_capturing: bool = False) -> None:
    if sr_seed_buf.is_cuda and (not _gluon_is_checkpoint_recomputing()):
        if (not bool(only_if_capturing)) or _gluon_is_capturing(sr_seed_buf):
            _gluon_advance_up_gpu_sr_seed(sr_seed_buf.device, buf_override=sr_seed_buf)


@_advance_gpu_sr_seed_sm103_v1.register_fake
def _(sr_seed_buf: torch.Tensor, only_if_capturing: bool = False) -> None:
    return None


def _advance_gpu_sr_seed_sm103_ac(sr_seed_buf: torch.Tensor, only_if_capturing: bool = False) -> None:
    with torch.amp.autocast("cuda", enabled=False):
        return _advance_gpu_sr_seed_sm103_v1(sr_seed_buf, only_if_capturing)


_GB300_GLUON_AUTOCAST_LIB.impl("advance_gpu_sr_seed_sm103_v1", _advance_gpu_sr_seed_sm103_ac, "AutocastCUDA")


@torch.library.custom_op("gb300_gluon::rotate_amax_ring_only_sm103_v1", mutates_args=("amax_ring",))
def _rotate_amax_ring_only_sm103_v1(amax_ring: torch.Tensor, advance_gpu_sr: bool = False) -> None:
    """`amax_ring` rotation custom op (with optional runtime GPU SR seed advance outside Dynamo)."""
    _gluon_recover_autofunc_seeded_mask(amax_ring)
    _gluon_validate_ring(amax_ring, 0)
    n_sites = int(amax_ring.shape[0])
    adv_sr = bool(advance_gpu_sr) and amax_ring.is_cuda and _gluon_has_up_gpu_sr_seed()
    if _HAS_TRITON and amax_ring.is_cuda and n_sites > 0 and (n_sites & (n_sites - 1) == 0):
        if _gluon_kernel_has_arg("_rotate_amax_ring_kernel", "sr_seed_ptr"):
            sr_arg = _gluon_up_gpu_sr_seed_buf(amax_ring.device) if adv_sr else None
            use_adv = bool(adv_sr and sr_arg is not None)
            _gluon_fast_triton_launch(
                _so_nv4m._rotate_amax_ring_kernel,
                ("rot_ring_only", amax_ring.device.index, n_sites, True, use_adv),
                (1,),
                (amax_ring, sr_arg if use_adv else amax_ring),
                {"N_SITES": n_sites, "ADVANCE_SR_SEED": use_adv, "num_warps": 1},
                amax_ring.device,
                skip_align_indices=(1,) if use_adv else (),
            )
        else:
            _gluon_fast_triton_launch(
                _so_nv4m._rotate_amax_ring_kernel,
                ("rot_ring_only", amax_ring.device.index, n_sites, False),
                (1,),
                (amax_ring,),
                {"N_SITES": n_sites, "num_warps": 1},
                amax_ring.device,
            )
        return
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
    amax_ring[:, 4] = torch.where(has_nxt, cur, amax_ring[:, 4])
    amax_ring[:, 5] = 0
    if adv_sr:
        _gluon_advance_up_gpu_sr_seed(amax_ring.device)


@_rotate_amax_ring_only_sm103_v1.register_fake
def _(amax_ring: torch.Tensor, advance_gpu_sr: bool = False) -> None:
    return None


def _rotate_amax_ring_only_sm103_ac(amax_ring: torch.Tensor, advance_gpu_sr: bool = False) -> None:
    with torch.amp.autocast("cuda", enabled=False):
        return _rotate_amax_ring_only_sm103_v1(amax_ring, advance_gpu_sr)


_GB300_GLUON_AUTOCAST_LIB.impl("rotate_amax_ring_only_sm103_v1", _rotate_amax_ring_only_sm103_ac, "AutocastCUDA")


def _gluon_copy_seeded_mask_between_rings(src_ring: torch.Tensor, dst_ring: torch.Tensor) -> None:
    if (
        _gluon_is_fake_tensor(src_ring)
        or _gluon_is_fake_tensor(dst_ring)
        or src_ring.is_meta
        or dst_ring.is_meta
    ):
        return
    n_s = min(int(src_ring.shape[0]), int(dst_ring.shape[0]))
    for s_i in range(n_s):
        if _so_nv4m._is_ring_site_seeded(src_ring, s_i):
            _gluon_mark_ring_seeded_safe(dst_ring, s_i, allow_during_capture=True)


def _gluon_u32_to_i32(val: int) -> int:
    w = int(val) & 0xFFFFFFFF
    return w - 0x100000000 if w >= 0x80000000 else w


def _gluon_pack_mask_i32_words(mask: int) -> tuple[int, int, int, int]:
    m = int(mask)
    return (
        _gluon_u32_to_i32(m & 0xFFFFFFFF),
        _gluon_u32_to_i32((m >> 32) & 0xFFFFFFFF),
        _gluon_u32_to_i32((m >> 64) & 0xFFFFFFFF),
        _gluon_u32_to_i32((m >> 96) & 0xFFFFFFFF),
    )


def _gluon_unpack_mask_i32_words(words: list[int]) -> int:
    acc = 0
    for idx_w, w in enumerate(words[:4]):
        acc |= (int(w) & 0xFFFFFFFF) << (32 * idx_w)
    return acc


_GLUON_HANDLE_PRESERVING_FNAMES: frozenset[str] = frozenset(
    {
        "clone", "detach", "alias", "to", "_to_copy", "cpu", "cuda", "contiguous",
        "pin_memory", "_pin_memory",
        "view", "reshape", "_unsafe_view", "slice", "select",
        "squeeze", "unsqueeze", "as_strided", "narrow", "__getitem__",
    }
)
_GLUON_HANDLE_INPLACE_SPECIAL: frozenset[str] = frozenset(
    {
        "__iadd__", "__isub__", "__imul__", "__itruediv__", "__ifloordiv__",
        "__imod__", "__iand__", "__ior__", "__ixor__", "__ilshift__",
        "__irshift__", "__ipow__", "__setitem__", "set_",
    }
)


def _gluon_invalidate_handle_range(t: torch.Tensor, pre_ver: int | None = None) -> None:
    if _gluon_is_fake_tensor(t) or t.is_meta:
        return
    ust = t.untyped_storage()
    bmap = _GLUON_HANDLE_MAP.get(ust)
    if not bmap:
        return
    esz = int(t.element_size())
    boff = int(t.storage_offset()) * esz
    n_el = int(t.numel())
    if n_el <= 0:
        return
    if t.is_contiguous():
        bend = boff + n_el * esz
    else:
        lo_off = int(t.storage_offset())
        hi_off = lo_off
        for sz, st_i in zip(t.shape, t.stride()):
            if int(sz) > 1:
                span = (int(sz) - 1) * int(st_i)
                if span < 0:
                    lo_off += span
                else:
                    hi_off += span
        boff = lo_off * esz
        bend = (hi_off + 1) * esz
    post_ver = int(t._version)
    for k in list(bmap.keys()):
        if not (k + 8 <= boff or k >= bend):
            bmap.pop(k, None)
        elif pre_ver is not None and bmap[k][0] <= pre_ver <= bmap[k][1]:
            bmap[k] = (post_ver, post_ver, bmap[k][2])


def _gluon_extract_handle_id(t: torch.Tensor | None) -> int:
    if t is None or _gluon_is_fake_tensor(t) or t.is_meta or t.is_neg() or t.is_conj():
        return 0
    with torch._C.DisableTorchFunctionSubclass():
        nbytes = int(t.numel()) * int(t.element_size())
        if nbytes == 8 and t.is_contiguous():
            bmap = _GLUON_HANDLE_MAP.get(t.untyped_storage())
            if bmap is not None:
                boff = int(t.storage_offset()) * int(t.element_size())
                ent = bmap.get(boff)
                if ent is not None and ent[0] <= int(t._version) <= ent[1]:
                    if t.device.type == "cpu" and (not _gluon_is_capturing(t)):
                        plain_b = t.as_subclass(torch.Tensor) if isinstance(t, _GluonHandleTensor) else t
                        if int(plain_b.detach().view(torch.uint8).reshape(8).view(torch.int64)[0].item()) != 0:
                            return 0
                    return int(ent[2])
        if (
            t.dtype == torch.int64
            and int(t.numel()) >= 1
            and (not isinstance(t, _GluonHandleTensor))
            and (t.untyped_storage() not in _GLUON_HANDLE_MAP)
            and (not _gluon_is_capturing(t))
        ):
            raw_v = int(t.detach().to(device="cpu").reshape(-1)[0].item())
            if raw_v > 0:
                return raw_v
    return 0


def _gluon_wrap_handle_subclass(raw: torch.Tensor) -> "_GluonHandleTensor":
    with torch._C.DisableTorchFunctionSubclass():
        return raw if isinstance(raw, _GluonHandleTensor) else raw.as_subclass(_GluonHandleTensor)


class _GluonHandleTensor(torch.Tensor):
    """Deterministic `0`-valued CPU `int64[1]` handle carrier (`opcheck`-, `with_effects`-, & `saved_tensors_hooks`-safe, #1883-4b)."""

    __slots__ = ()

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> "_GluonHandleTensor":
        return torch.Tensor._make_subclass(cls, data, False)

    def __deepcopy__(self, memo: dict[int, Any]) -> torch.Tensor:
        if id(self) in memo:
            return memo[id(self)]
        hid = _gluon_extract_handle_id(self)
        with torch._C.DisableTorchFunctionSubclass():
            raw_cp = self.as_subclass(torch.Tensor).clone()
            if hid > 0 and raw_cp.is_contiguous() and int(raw_cp.numel()) * int(raw_cp.element_size()) == 8:
                ht = raw_cp.as_subclass(_GluonHandleTensor)
                boff = int(ht.storage_offset()) * int(ht.element_size())
                v_cp = int(ht._version)
                _GLUON_HANDLE_MAP.setdefault(ht.untyped_storage(), {})[boff] = (v_cp, v_cp, hid)
                memo[id(self)] = ht
                return ht
        memo[id(self)] = raw_cp
        return raw_cp

    def __reduce_ex__(self, proto: int) -> Any:
        with torch._C.DisableTorchFunctionSubclass():
            plain = self.as_subclass(torch.Tensor)
            return plain.__reduce_ex__(proto)

    @classmethod
    def __torch_function__(cls, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        kw = {} if kwargs is None else kwargs
        fname = getattr(func, "__name__", "").split(".", 1)[0]
        with torch._C.DisableTorchFunctionSubclass():
            prop_nm = ""
            if fname == "__get__":
                prop_nm = getattr(getattr(func, "__self__", None), "__name__", "")
                if prop_nm != "data":
                    return func(*args, **kw)

            out_kw = kw.get("out")
            if out_kw is not None:
                raw_ret = func(*args, **kw)
                outs = out_kw if isinstance(out_kw, (tuple, list)) else (out_kw,)
                for ot in outs:
                    if isinstance(ot, torch.Tensor):
                        _gluon_invalidate_handle_range(ot)
                        if isinstance(ot, _GluonHandleTensor):
                            ot.__class__ = torch.Tensor
                return raw_ret

            if fname == "copy_" and len(args) >= 1 and isinstance(args[0], torch.Tensor):
                dst = args[0]
                src = args[1] if len(args) >= 2 else kw.get("other", kw.get("src"))
                if not isinstance(src, torch.Tensor):
                    return func(*args, **kw)
                src_hid = _gluon_extract_handle_id(src)
                pre_ver = int(dst._version) if not (_gluon_is_fake_tensor(dst) or dst.is_meta) else None
                raw_ret = func(*args, **kw)
                if not (_gluon_is_fake_tensor(dst) or dst.is_meta):
                    _gluon_invalidate_handle_range(dst, pre_ver=pre_ver)
                    if (
                        src_hid > 0
                        and dst.is_contiguous()
                        and not dst.is_neg()
                        and not dst.is_conj()
                        and int(dst.numel()) * int(dst.element_size()) == 8
                    ):
                        boff = int(dst.storage_offset()) * int(dst.element_size())
                        vd = int(dst._version)
                        _GLUON_HANDLE_MAP.setdefault(dst.untyped_storage(), {})[boff] = (vd, vd, src_hid)
                        if type(dst) is torch.Tensor and dst.dtype == torch.int64 and tuple(dst.shape) == (1,) and dst._base is None:
                            dst.__class__ = _GluonHandleTensor
                    elif isinstance(dst, _GluonHandleTensor):
                        dst.__class__ = torch.Tensor
                return raw_ret

            src0 = args[0] if (len(args) >= 1 and isinstance(args[0], torch.Tensor)) else kw.get("input", kw.get("self"))
            if (
                (fname in _GLUON_HANDLE_PRESERVING_FNAMES or (fname == "__get__" and prop_nm == "data"))
                and isinstance(src0, torch.Tensor)
            ):
                src_hid = _gluon_extract_handle_id(src0)
                with (torch.inference_mode(False) if (src_hid > 0 and fname == "clone") else contextlib.nullcontext()):
                    raw_ret = func(*args, **kw)
                if (
                    src_hid > 0
                    and isinstance(raw_ret, torch.Tensor)
                    and not (_gluon_is_fake_tensor(raw_ret) or raw_ret.is_meta)
                    and raw_ret.is_contiguous()
                    and not raw_ret.is_neg()
                    and not raw_ret.is_conj()
                    and int(raw_ret.numel()) * int(raw_ret.element_size()) == 8
                ):
                    ht = raw_ret if isinstance(raw_ret, _GluonHandleTensor) else raw_ret.as_subclass(_GluonHandleTensor)
                    boff = int(ht.storage_offset()) * int(ht.element_size())
                    vh = int(ht._version)
                    _GLUON_HANDLE_MAP.setdefault(ht.untyped_storage(), {})[boff] = (vh, vh, src_hid)
                    return ht
                return raw_ret

            is_mut = (
                (
                    not fname.startswith("_")
                    and not fname.endswith("__")
                    and fname.endswith("_")
                    and fname not in ("record_stream", "requires_grad_", "pin_memory_", "detach_")
                )
                or fname in _GLUON_HANDLE_INPLACE_SPECIAL
                or bool(getattr(getattr(func, "_schema", None), "is_mutable", False))
            )
            if is_mut and len(args) >= 1 and isinstance(args[0], torch.Tensor):
                t0 = args[0]
                pre0 = int(t0._version) if not (_gluon_is_fake_tensor(t0) or t0.is_meta) else None
                raw_ret = func(*args, **kw)
                _gluon_invalidate_handle_range(t0, pre_ver=pre0)
                if isinstance(t0, _GluonHandleTensor):
                    t0.__class__ = torch.Tensor
                return raw_ret

            return func(*args, **kw)


def _gluon_make_handle_tensor(handle_id: int) -> torch.Tensor:
    with torch.inference_mode(False):
        raw = torch.zeros((1,), dtype=torch.int64, device="cpu")
    if handle_id <= 0:
        return raw
    ht = _gluon_wrap_handle_subclass(raw)
    with torch._C.DisableTorchFunctionSubclass():
        vh = int(ht._version)
        _GLUON_HANDLE_MAP[ht.untyped_storage()] = {0: (vh, vh, int(handle_id))}
    return ht


def _gluon_reconcile_preseeded_ring_once(amax_ring: torch.Tensor) -> None:
    """Reconcile externally pre-populated `slot 4 > 0` sites into `_RING_SEEDED_MASK` without warm-step D2H syncs (#1882-2b, #1886-4)."""
    if (
        _gluon_is_fake_tensor(amax_ring)
        or amax_ring.is_meta
        or bool(getattr(_GLUON_SEED_DEFER_TLS, "stack", None))
        or _gluon_is_checkpoint_recomputing()
        or _gluon_is_capturing(amax_ring)
        or amax_ring.ndim != 2
        or int(amax_ring.shape[1]) < 5
    ):
        return
    n_s = int(amax_ring.shape[0])
    if n_s <= 0:
        return
    if any(_so_nv4m._is_ring_site_seeded(amax_ring, s_i) for s_i in range(n_s)):
        return
    if amax_ring.is_cuda and int(torch.cuda.get_sync_debug_mode()) != 0:
        return
    rkey = _so_nv4m._ring_key(amax_ring)
    if rkey in _so_nv4m._RING_SEEDED_MASK and getattr(amax_ring, "_base", None) is None and int(amax_ring.storage_offset()) == 0:
        return
    with torch.inference_mode(False), torch.no_grad():
        pos_flags = (amax_ring[:, 4] > 0).tolist()
    found_any = False
    for s_i, is_pos in enumerate(pos_flags):
        if is_pos:
            _gluon_mark_ring_seeded_safe(amax_ring, s_i)
            found_any = True
    if not found_any and getattr(amax_ring, "_base", None) is None and int(amax_ring.storage_offset()) == 0:
        st = amax_ring.untyped_storage()
        fset = _GLUON_RING_FINALIZED_KEYS.get(st)
        if fset is None:
            fset = set()
            _GLUON_RING_FINALIZED_KEYS[st] = fset
        if rkey not in fset:
            fset.add(rkey)
            weakref.finalize(st, _so_nv4m._RING_SEEDED_MASK.pop, rkey, None)
        _so_nv4m._RING_SEEDED_MASK.setdefault(rkey, 0)


def _gluon_pack_bwd_ring_snap(
    ring_src: torch.Tensor,
    h_id: int,
    seeded_mask: int,
    live_info: tuple[Any, ...] | None = None,
) -> torch.Tensor:
    S = int(ring_src.shape[0])
    cols = int(ring_src.shape[1])
    with torch.inference_mode(False), torch.no_grad():
        snap = torch.empty((S + 1, cols), dtype=ring_src.dtype, device=ring_src.device)
        snap[:S].copy_(ring_src.detach())
        snap[S].zero_()
        if (not _gluon_is_fake_tensor(ring_src)) and cols >= 3:
            snap[S, 0].fill_(_gluon_u32_to_i32(int(h_id)))
            snap[S, 1].fill_(int(_GLUON_BWD_SNAP_MAGIC))
            w0, w1, w2, w3 = _gluon_pack_mask_i32_words(int(seeded_mask))
            snap[S, 2].fill_(w0)
            if cols >= 6:
                snap[S, 3].fill_(w1)
                snap[S, 4].fill_(w2)
                snap[S, 5].fill_(w3)
        if not _gluon_is_fake_tensor(snap):
            st = snap.untyped_storage()
            _GLUON_SNAP_META[st] = (live_info, int(seeded_mask))
            if live_info is not None:
                _GLUON_SNAP_TO_LIVE_RING[st] = live_info
    return snap


def _impl_unpack_bwd_ring_sm103(bwd_snap: torch.Tensor, use_ring: bool) -> torch.Tensor:
    if not bool(use_ring):
        return bwd_snap.clone(memory_format=torch.contiguous_format)
    with torch.inference_mode(False), torch.no_grad():
        has_meta = bwd_snap.ndim == 2 and int(bwd_snap.shape[0]) >= 2
        src = bwd_snap.narrow(0, 0, int(bwd_snap.shape[0]) - 1) if has_meta else bwd_snap
        work = src.clone(memory_format=torch.contiguous_format)
        if work.ndim == 2 and int(work.shape[1]) >= 6:
            work[:, 5].zero_()
        if (
            (not _gluon_is_fake_tensor(bwd_snap))
            and (not _gluon_is_fake_tensor(work))
        ):
            n_s = int(work.shape[0])
            smeta = _GLUON_SNAP_META.get(bwd_snap.untyped_storage())
            mask: int | None = int(smeta[1]) if smeta is not None else None
            if mask is None and has_meta and int(bwd_snap.shape[1]) >= 3 and (not _gluon_is_capturing(bwd_snap)):
                n_mcols = min(int(bwd_snap.shape[1]), 6)
                meta_cpu = bwd_snap[-1, :n_mcols].detach().to(device="cpu").tolist()
                if int(meta_cpu[1]) == _GLUON_BWD_SNAP_MAGIC:
                    mask = _gluon_unpack_mask_i32_words([int(v) for v in meta_cpu[2:]])
            if mask is None:
                live_r = _gluon_resolve_live_ring(bwd_snap)
                if live_r is not None:
                    mask = int(_so_nv4m._RING_SEEDED_MASK.get(_so_nv4m._ring_key(live_r), 0))
            if mask is None:
                m_acc = 0
                copied_any = False
                for s_i in range(n_s):
                    if _gluon_is_ring_site_seeded(bwd_snap, s_i):
                        m_acc |= 1 << s_i
                        copied_any = True
                if copied_any:
                    mask = m_acc
            eff_mask = int(mask or 0)
            _GLUON_SNAP_META[work.untyped_storage()] = (None, eff_mask)
            for s_i in range(n_s):
                if eff_mask & (1 << s_i):
                    _gluon_mark_ring_seeded_safe(work, s_i, allow_during_capture=True)
        return work


@torch.library.custom_op("gb300_gluon::unpack_bwd_ring_sm103_v1", mutates_args=())
def _unpack_bwd_ring_sm103_v1(bwd_snap: torch.Tensor, use_ring: bool) -> torch.Tensor:
    return _impl_unpack_bwd_ring_sm103(bwd_snap, bool(use_ring))


@_unpack_bwd_ring_sm103_v1.register_fake
def _(bwd_snap: torch.Tensor, use_ring: bool) -> torch.Tensor:
    if not bool(use_ring):
        return torch.empty_like(bwd_snap, memory_format=torch.contiguous_format)
    has_meta = bwd_snap.ndim == 2 and int(bwd_snap.shape[0]) >= 2
    src = bwd_snap.narrow(0, 0, int(bwd_snap.shape[0]) - 1) if has_meta else bwd_snap
    return torch.empty_like(src, memory_format=torch.contiguous_format)


def _unpack_bwd_ring_sm103_ac(bwd_snap: torch.Tensor, use_ring: bool) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _unpack_bwd_ring_sm103_v1(bwd_snap, bool(use_ring))


_GB300_GLUON_AUTOCAST_LIB.impl("unpack_bwd_ring_sm103_v1", _unpack_bwd_ring_sm103_ac, "AutocastCUDA")


def _gluon_unpack_bwd_ring_work(
    bwd_snap: torch.Tensor,
    use_ring: bool,
    target_dev: torch.device | None = None,
) -> torch.Tensor:
    if not use_ring:
        return bwd_snap
    with torch.inference_mode(False), torch.no_grad():
        snap_in = (
            bwd_snap.to(device=target_dev)
            if (target_dev is not None and bwd_snap.device != target_dev)
            else bwd_snap
        )
        if _gluon_is_tracing_or_compiling():
            return _unpack_bwd_ring_sm103_v1(snap_in, True)
        return _impl_unpack_bwd_ring_sm103(snap_in, True)


def _gluon_snapshot_bwd_ring_eager(amax_ring: torch.Tensor) -> torch.Tensor:
    """Create an immutable `int32[S + 1, 6]` snapshot for `save_for_backward` bound via weakref + handle to `amax_ring`
    (#1694-2a, #1790-1c, #1882-2b/e), replaying the exact Pass-1 snapshot across eager `checkpoint` recomputations (#1524-2)."""
    _gluon_reconcile_preseeded_ring_once(amax_ring)
    seeded_now = (
        sum((1 << s_i) for s_i in range(int(amax_ring.shape[0])) if _so_nv4m._is_ring_site_seeded(amax_ring, s_i))
        if (not _gluon_is_fake_tensor(amax_ring))
        else 0
    )
    _, _, is_recomp, saved_seeded_mask, saved_snap = _gluon_ckpt_draw_or_replay(
        False,
        False,
        0,
        None,
        extra_state=seeded_now,
        ring_to_snap=amax_ring,
    )
    h_id = _gluon_register_ring_handle(amax_ring)
    eff_mask = int(saved_seeded_mask) if (is_recomp and isinstance(saved_seeded_mask, int)) else int(seeded_now)
    src = saved_snap if (is_recomp and saved_snap is not None) else amax_ring
    live_info = _gluon_make_ring_info(amax_ring) if not _gluon_is_fake_tensor(amax_ring) else None
    return _gluon_pack_bwd_ring_snap(src, h_id, eff_mask, live_info=live_info)


def _gluon_commit_bwd_ring_impl(
    bwd_snap: torch.Tensor,
    bwd_work: torch.Tensor,
    *,
    seed_wqkv: bool = False,
    seed_dqkv: bool = False,
) -> None:
    """Publish backward `slot 5` (`next_amax`) and any cold-seeded `:5` rows back to the live `amax_ring`
    with `0` D2H GPU syncs (#1694-2a, #1790-1b/c, #1825-2c, #1882-2d, #1883-4a)."""
    if _gluon_is_fake_tensor(bwd_snap) or _gluon_is_fake_tensor(bwd_work):
        return
    try:
        live = _gluon_resolve_live_ring(bwd_snap)
        if live is None or live.shape != bwd_work.shape:
            return
        if _gluon_in_schema_check_mode() and (
            live.untyped_storage().data_ptr() == bwd_snap.untyped_storage().data_ptr()
            or live.untyped_storage().data_ptr() == bwd_work.untyped_storage().data_ptr()
        ):
            return
        snap_core = (
            bwd_snap.narrow(0, 0, int(bwd_work.shape[0]))
            if int(bwd_snap.shape[0]) == int(bwd_work.shape[0]) + 1
            else bwd_snap
        )
        if snap_core.shape != bwd_work.shape:
            return
        capturing = _gluon_is_capturing(live)
        with torch.inference_mode(False), torch.no_grad():
            snap_live = snap_core.to(device=live.device) if snap_core.device != live.device else snap_core
            work_live = bwd_work.to(device=live.device) if bwd_work.device != live.device else bwd_work
            changed_hist = work_live[:, :5] != snap_live[:, :5]
            seed_vals = torch.where(changed_hist, work_live[:, :5], live[:, :5])
            torch.maximum(live[:, :5], seed_vals, out=live[:, :5])
            has_s5 = work_live[:, 5] > 0
            s5_vals = torch.where(has_s5, torch.maximum(live[:, 5], work_live[:, 5]), live[:, 5])
            live[:, 5].copy_(s5_vals)
            if not capturing:
                work_smeta = _GLUON_SNAP_META.get(bwd_work.untyped_storage())
                init_mask = int(work_smeta[1]) if work_smeta is not None else 0
                n_live = int(live.shape[0])
                work_mask = sum(
                    (1 << s_i) for s_i in range(n_live) if _so_nv4m._is_ring_site_seeded(bwd_work, s_i)
                )
                newly_seeded = work_mask & (~init_mask)
                if newly_seeded:
                    for s_i in range(n_live):
                        if newly_seeded & (1 << s_i):
                            _gluon_mark_ring_seeded_safe(live, s_i)
                if (
                    bool(seed_dqkv)
                    and n_live > _so_nv4q.QKV_SITE_DQKV
                    and all(
                        _gluon_is_ring_site_seeded(live, s_d)
                        for s_d in (_so_nv4q.QKV_SITE_DQ, _so_nv4q.QKV_SITE_DK, _so_nv4q.QKV_SITE_DV)
                    )
                ):
                    dqkv_was_seeded = _gluon_is_ring_site_seeded(live, _so_nv4q.QKV_SITE_DQKV)
                    dq_merged = torch.maximum(
                        live[_so_nv4q.QKV_SITE_DQ, :5],
                        torch.maximum(live[_so_nv4q.QKV_SITE_DK, :5], live[_so_nv4q.QKV_SITE_DV, :5]),
                    )
                    torch.maximum(live[_so_nv4q.QKV_SITE_DQKV, :5], dq_merged, out=live[_so_nv4q.QKV_SITE_DQKV, :5])
                    if not dqkv_was_seeded:
                        live[_so_nv4q.QKV_SITE_DQKV, 5:6].zero_()
                        _gluon_mark_ring_seeded_safe(live, _so_nv4q.QKV_SITE_DQKV)
                wqkv_was_seeded = (
                    n_live > _so_nv4q.QKV_SITE_WQKV
                    and _so_nv4m._is_ring_site_seeded(live, _so_nv4q.QKV_SITE_WQKV)
                )
                if (
                    bool(seed_wqkv)
                    and n_live > _so_nv4q.QKV_SITE_WQKV
                    and all(
                        _gluon_is_ring_site_seeded(live, s_w)
                        for s_w in (_so_nv4q.QKV_SITE_WQ, _so_nv4q.QKV_SITE_WK, _so_nv4q.QKV_SITE_WV)
                    )
                ):
                    wq_merged = torch.maximum(
                        live[_so_nv4q.QKV_SITE_WQ, :5],
                        torch.maximum(live[_so_nv4q.QKV_SITE_WK, :5], live[_so_nv4q.QKV_SITE_WV, :5]),
                    )
                    torch.maximum(live[_so_nv4q.QKV_SITE_WQKV, :5], wq_merged, out=live[_so_nv4q.QKV_SITE_WQKV, :5])
                    if not wqkv_was_seeded:
                        live[_so_nv4q.QKV_SITE_WQKV, 5:6].zero_()
                        _gluon_mark_ring_seeded_safe(live, _so_nv4q.QKV_SITE_WQKV)
    finally:
        _gluon_clear_work_ring_seeded_cache(bwd_work)


@torch.library.custom_op("gb300_gluon::capture_ring_handle_sm103_v1", mutates_args=())
def _capture_ring_handle_sm103_v1(amax_ring: torch.Tensor) -> torch.Tensor:
    if _gluon_is_fake_tensor(amax_ring):
        return torch.zeros((1,), dtype=torch.int64, device="cpu")
    _gluon_reconcile_preseeded_ring_once(amax_ring)
    h_id = _gluon_register_ring_handle(amax_ring)
    return _gluon_make_handle_tensor(int(h_id))


@_capture_ring_handle_sm103_v1.register_fake
def _(amax_ring: torch.Tensor) -> torch.Tensor:
    return torch.zeros((1,), dtype=torch.int64, device="cpu")


def _capture_ring_handle_sm103_ac(amax_ring: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _capture_ring_handle_sm103_v1(amax_ring)


_GB300_GLUON_AUTOCAST_LIB.impl("capture_ring_handle_sm103_v1", _capture_ring_handle_sm103_ac, "AutocastCUDA")
if _HAS_ORDERED_EFFECTS and callable(_register_effectful_op):
    _register_effectful_op(torch.ops.gb300_gluon.capture_ring_handle_sm103_v1.default, _EffectType.ORDERED)


def _gluon_in_schema_check_mode() -> bool:
    len_fn = getattr(torch._C, "_len_torch_dispatch_stack", None)
    get_fn = getattr(torch._C, "_get_dispatch_stack_at", None)
    if not (callable(len_fn) and callable(get_fn)):
        return False
    n_m = int(len_fn())
    for idx_m in range(n_m):
        if type(get_fn(idx_m)).__name__ == "SchemaCheckMode":
            return True
    return False


@torch.library.custom_op("gb300_gluon::begin_fwd_ring_sm103_v1", mutates_args=())
def _begin_fwd_ring_sm103_v1(
    ring_outer: torch.Tensor,
    do_rotate: bool,
    advance_gpu_sr: bool,
    ring_h_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Effectful (`_EffectType.ORDERED` -> `MUST_SAVE`) compiled forward ring entry (#1694-2a, #1798-1, #1883-4b)."""
    with torch.inference_mode(False), torch.no_grad():
        if _gluon_is_fake_tensor(ring_outer):
            return torch.empty_like(ring_outer)
        existing_info = _GLUON_SNAP_TO_LIVE_RING.get(ring_outer.untyped_storage())
        if existing_info is None and ring_h_t is not None and (not _gluon_is_fake_tensor(ring_h_t)):
            hid = _gluon_extract_handle_id(ring_h_t)
            if hid > 0:
                existing_info = _GLUON_RING_HANDLES.get(hid)
        live_ring = _gluon_reconstruct_ring_from_info(existing_info)
        if live_ring is not None and not (
            _gluon_in_schema_check_mode()
            and live_ring.untyped_storage().data_ptr() == ring_outer.untyped_storage().data_ptr()
        ):
            _gluon_reconcile_preseeded_ring_once(live_ring)
            if bool(do_rotate):
                _rotate_amax_ring_only_sm103_v1(live_ring, bool(advance_gpu_sr))
            work_init = live_ring.detach().clone(memory_format=torch.contiguous_format)
            _GLUON_SNAP_TO_LIVE_RING[work_init.untyped_storage()] = existing_info  # type: ignore[assignment]
            _gluon_copy_seeded_mask_between_rings(live_ring, work_init)
            return work_init
        _gluon_reconcile_preseeded_ring_once(ring_outer)
        work_init = ring_outer.detach().clone(memory_format=torch.contiguous_format)
        _gluon_copy_seeded_mask_between_rings(ring_outer, work_init)
        if bool(do_rotate):
            _rotate_amax_ring_only_sm103_v1(work_init, bool(advance_gpu_sr))
        return work_init


@_begin_fwd_ring_sm103_v1.register_fake
def _(
    ring_outer: torch.Tensor,
    do_rotate: bool,
    advance_gpu_sr: bool,
    ring_h_t: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty_like(ring_outer)


def _begin_fwd_ring_sm103_ac(
    ring_outer: torch.Tensor,
    do_rotate: bool,
    advance_gpu_sr: bool,
    ring_h_t: torch.Tensor | None = None,
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _begin_fwd_ring_sm103_v1(ring_outer, do_rotate, advance_gpu_sr, ring_h_t)


_GB300_GLUON_AUTOCAST_LIB.impl("begin_fwd_ring_sm103_v1", _begin_fwd_ring_sm103_ac, "AutocastCUDA")
if _HAS_ORDERED_EFFECTS and callable(_register_effectful_op):
    _register_effectful_op(torch.ops.gb300_gluon.begin_fwd_ring_sm103_v1.default, _EffectType.ORDERED)


@torch.library.custom_op("gb300_gluon::clone_work_ring_sm103_v1", mutates_args=())
def _clone_work_ring_sm103_v1(src_ring: torch.Tensor) -> torch.Tensor:
    """Clone `src_ring` into a mutable forward work buffer while propagating already-seeded mask bits across CG capture."""
    with torch.inference_mode(False), torch.no_grad():
        if _gluon_is_fake_tensor(src_ring):
            return torch.empty_like(src_ring, memory_format=torch.contiguous_format)
        out = src_ring.detach().clone(memory_format=torch.contiguous_format)
        _gluon_copy_seeded_mask_between_rings(src_ring, out)
        return out


@_clone_work_ring_sm103_v1.register_fake
def _(src_ring: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(src_ring, memory_format=torch.contiguous_format)


def _clone_work_ring_sm103_ac(src_ring: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _clone_work_ring_sm103_v1(src_ring)


_GB300_GLUON_AUTOCAST_LIB.impl("clone_work_ring_sm103_v1", _clone_work_ring_sm103_ac, "AutocastCUDA")


@torch.library.custom_op("gb300_gluon::end_fwd_ring_sm103_v1", mutates_args=())
def _end_fwd_ring_sm103_v1(work_init: torch.Tensor, work_done: torch.Tensor) -> torch.Tensor:
    """Effectful (`_EffectType.ORDERED`) compiled forward ring exit returning immutable `int32[S + 1, 6]` `bwd_ring_snap`."""
    with torch.inference_mode(False), torch.no_grad():
        if isinstance(work_init, torch._subclasses.FakeTensor) or isinstance(work_done, torch._subclasses.FakeTensor):
            return torch.empty(
                (work_done.shape[0] + 1, work_done.shape[1]), dtype=work_done.dtype, device=work_done.device
            )
        info = _GLUON_SNAP_TO_LIVE_RING.get(work_init.untyped_storage())
        live = _gluon_reconstruct_ring_from_info(info)
        h_id = _gluon_register_ring_handle(live) if live is not None else 0
        n_w = int(work_done.shape[0])
        n_i = int(work_init.shape[0])
        n_l = int(live.shape[0]) if live is not None else 0
        seeded_mask = sum(
            (1 << s_i)
            for s_i in range(n_w)
            if (
                _so_nv4m._is_ring_site_seeded(work_done, s_i)
                or (s_i < n_i and _so_nv4m._is_ring_site_seeded(work_init, s_i))
                or (live is not None and s_i < n_l and _so_nv4m._is_ring_site_seeded(live, s_i))
            )
        )
        bwd_snap = _gluon_pack_bwd_ring_snap(work_done, h_id, seeded_mask, live_info=info)
        if info is not None:
            if (
                live is not None
                and live.shape == work_done.shape
                and not (
                    _gluon_in_schema_check_mode()
                    and (
                        live.untyped_storage().data_ptr() == work_init.untyped_storage().data_ptr()
                        or live.untyped_storage().data_ptr() == work_done.untyped_storage().data_ptr()
                    )
                )
            ):
                live.copy_(work_done)
                _gluon_copy_seeded_mask_between_rings(work_init, live)
                _gluon_copy_seeded_mask_between_rings(work_done, live)
        return bwd_snap


@_end_fwd_ring_sm103_v1.register_fake
def _(work_init: torch.Tensor, work_done: torch.Tensor) -> torch.Tensor:
    return torch.empty((work_done.shape[0] + 1, work_done.shape[1]), dtype=work_done.dtype, device=work_done.device)


def _end_fwd_ring_sm103_ac(work_init: torch.Tensor, work_done: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _end_fwd_ring_sm103_v1(work_init, work_done)


_GB300_GLUON_AUTOCAST_LIB.impl("end_fwd_ring_sm103_v1", _end_fwd_ring_sm103_ac, "AutocastCUDA")
if _HAS_ORDERED_EFFECTS and callable(_register_effectful_op):
    _register_effectful_op(torch.ops.gb300_gluon.end_fwd_ring_sm103_v1.default, _EffectType.ORDERED)


@torch.library.custom_op("gb300_gluon::commit_bwd_ring_sm103_v1", mutates_args=())
def _commit_bwd_ring_sm103_v1(
    scale_anchor: torch.Tensor,
    bwd_snap: torch.Tensor,
    bwd_work: torch.Tensor,
    seed_wqkv: bool = False,
    seed_dqkv: bool = False,
) -> torch.Tensor:
    """Effectful (`_EffectType.ORDERED`) compiled backward ring commit anchored on a 4-byte `float32[1]` scale (#1694-2a)."""
    _gluon_commit_bwd_ring_impl(bwd_snap, bwd_work, seed_wqkv=bool(seed_wqkv), seed_dqkv=bool(seed_dqkv))
    return scale_anchor.clone()


@_commit_bwd_ring_sm103_v1.register_fake
def _(
    scale_anchor: torch.Tensor,
    bwd_snap: torch.Tensor,
    bwd_work: torch.Tensor,
    seed_wqkv: bool = False,
    seed_dqkv: bool = False,
) -> torch.Tensor:
    return torch.empty_like(scale_anchor)


def _commit_bwd_ring_sm103_ac(
    scale_anchor: torch.Tensor,
    bwd_snap: torch.Tensor,
    bwd_work: torch.Tensor,
    seed_wqkv: bool = False,
    seed_dqkv: bool = False,
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _commit_bwd_ring_sm103_v1(scale_anchor, bwd_snap, bwd_work, seed_wqkv, seed_dqkv)


_GB300_GLUON_AUTOCAST_LIB.impl("commit_bwd_ring_sm103_v1", _commit_bwd_ring_sm103_ac, "AutocastCUDA")
if _HAS_ORDERED_EFFECTS and callable(_register_effectful_op):
    _register_effectful_op(torch.ops.gb300_gluon.commit_bwd_ring_sm103_v1.default, _EffectType.ORDERED)


@torch.library.custom_op(
    "gb300_gluon::nvfp4_batched3_delayed_sm103_v1",
    mutates_args=("amax_ring",),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _nvfp4_batched3_delayed_sm103_v1(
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
    use_sr_col: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _gluon_recover_autofunc_seeded_mask(amax_ring)
    return _impl_gluon_nvfp4_batched3_delayed(
        x0, x1, x2, amax_ring, site_idx, headroom, pack_mode,
        use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col, eff_seed_buf,
    )


@_nvfp4_batched3_delayed_sm103_v1.register_fake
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
    use_sr_col: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
):
    R, C = x0.shape
    dev = x0.device
    if not (need_row or need_col):
        z4 = torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
        z8 = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        return z4, z8, z4.clone(), z8.clone(), torch.empty((1,), device=dev, dtype=torch.float32)
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    nr = _ceil_div(R_pad, 128)
    nc = _ceil_div(C, 128)
    nc_a = _ceil_div(C, 64)
    nr_a = R_pad // 64 if need_col else 1
    if int(pack_mode) == 0:
        qr = torch.empty((3, R_pad if R > 0 else 0, C // 2), device=dev, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
        sr = torch.empty((3, nr * 128 if R > 0 else 0, nc_a * 4), device=dev, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        qc = torch.empty((C, 3 * R_pad // 2 if R > 0 else 0), device=dev, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
        sc = torch.empty((nc * 128, 3 * nr_a * 4 if R > 0 else 0), device=dev, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
    else:
        qr = torch.empty((R_pad if R > 0 else 0, 3 * C // 2), device=dev, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
        sr = torch.empty((nr * 128 if R > 0 else 0, 3 * nc_a * 4), device=dev, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        qc = torch.empty((3 * C, R_pad // 2 if R > 0 else 0), device=dev, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
        sc = torch.empty((3 * nc * 128, nr_a * 4 if R > 0 else 0), device=dev, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
    return qr, sr, qc, sc, torch.empty((1,), device=dev, dtype=torch.float32)


def _nvfp4_batched3_delayed_sm103_ac(
    x0, x1, x2, amax_ring, site_idx, headroom, pack_mode,
    use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col=False, eff_seed_buf=None,
):
    dt = torch.get_autocast_dtype("cuda")
    # #1524-6: `pack_mode == 0` is packed QKV weights (`wq, wk, wv`) -> preserve incoming weight dtype!
    if int(pack_mode) == 0:
        c0, c1, c2 = x0, x1, x2
    else:
        c0 = _gluon_cast_cuda_autocast_fp(x0, dt)
        c1 = _gluon_cast_cuda_autocast_fp(x1, dt)
        c2 = _gluon_cast_cuda_autocast_fp(x2, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_batched3_delayed_sm103_v1(
            c0, c1, c2, amax_ring, site_idx, headroom, pack_mode,
            use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col, eff_seed_buf,
        )


_GB300_GLUON_AUTOCAST_LIB.impl("nvfp4_batched3_delayed_sm103_v1", _nvfp4_batched3_delayed_sm103_ac, "AutocastCUDA")


@torch.library.custom_op("gb300_gluon::hyena_fftconv2d_64_sm103_fwd_v1", mutates_args=())
def _hyena_fftconv2d_64_sm103_fwd_v1(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gluon_hyena_fft64_fwd(x, k, shortcut, crop_h, crop_w)


@_hyena_fftconv2d_64_sm103_fwd_v1.register_fake
def _(x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int):
    Bk, C_k = k.shape[0], k.shape[1]
    BkCk = Bk * C_k
    dev = x.device
    # #935 [P2]: every eager path materializes a CONTIGUOUS output; the CPU reference returns `(0,)` spectra.
    if dev.type != "cuda":
        e = torch.empty((0,), device=dev, dtype=torch.float32)
        return torch.empty(x.shape, device=dev, dtype=x.dtype), e, e.clone(), e.clone(), e.clone()
    return (
        torch.empty(x.shape, device=dev, dtype=x.dtype),
        torch.empty((BkCk, 64, 32), device=dev, dtype=torch.float32),
        torch.empty((BkCk, 64, 32), device=dev, dtype=torch.float32),
        torch.empty((BkCk, 64), device=dev, dtype=torch.float32),
        torch.empty((BkCk, 64), device=dev, dtype=torch.float32),
    )


def _hyena_fftconv2d_64_sm103_fwd_ac(x, k, shortcut, crop_h, crop_w):
    dt = torch.get_autocast_dtype("cuda")
    xc = _gluon_cast_cuda_autocast_fp(x, dt)
    # #1694-5a: keep `k` in its native precision (never narrow BF16/FP32 filter `k` to FP16!).
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_fftconv2d_64_sm103_fwd_v1(xc, k, shortcut, crop_h, crop_w)


_GB300_GLUON_AUTOCAST_LIB.impl("hyena_fftconv2d_64_sm103_fwd_v1", _hyena_fftconv2d_64_sm103_fwd_ac, "AutocastCUDA")


@torch.library.custom_op("gb300_gluon::hyena_fftconv2d_64_sm103_bwd_v1", mutates_args=())
def _hyena_fftconv2d_64_sm103_bwd_v1(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    dy: torch.Tensor,
    Kr: torch.Tensor,
    Ki: torch.Tensor,
    Knr: torch.Tensor,
    Kni: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gluon_hyena_fft64_bwd(x, k, shortcut, dy, Kr, Ki, Knr, Kni, crop_h, crop_w)


@_hyena_fftconv2d_64_sm103_bwd_v1.register_fake
def _(x, k, shortcut, dy, Kr, Ki, Knr, Kni, crop_h, crop_w):
    return (
        torch.empty(x.shape, device=x.device, dtype=x.dtype),
        torch.empty(k.shape, device=k.device, dtype=k.dtype),
        torch.empty(shortcut.shape, device=shortcut.device, dtype=shortcut.dtype),
    )


def _hyena_fftconv2d_64_sm103_bwd_ac(x, k, shortcut, dy, Kr, Ki, Knr, Kni, crop_h, crop_w):
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_fftconv2d_64_sm103_bwd_v1(x, k, shortcut, dy, Kr, Ki, Knr, Kni, crop_h, crop_w)


_GB300_GLUON_AUTOCAST_LIB.impl("hyena_fftconv2d_64_sm103_bwd_v1", _hyena_fftconv2d_64_sm103_bwd_ac, "AutocastCUDA")


def _gluon_clone_if_inf(t: torch.Tensor) -> torch.Tensor:
    if (not torch.compiler.is_compiling()) and isinstance(t, torch.Tensor) and (not _gluon_is_fake_tensor(t)) and t.is_inference():
        with torch.inference_mode(False):
            return t.clone()
    return t


def _gluon_save_for_bwd(ctx: Any, *tensors: torch.Tensor) -> None:
    if torch.compiler.is_compiling():
        ctx.save_for_backward(*tensors)
        return
    with torch.inference_mode(False):
        cleaned = tuple(
            t.clone() if (isinstance(t, torch.Tensor) and (not _gluon_is_fake_tensor(t)) and t.is_inference()) else t
            for t in tensors
        )
    ctx.save_for_backward(*cleaned)


def _hyena_fftconv2d_64_setup_ctx(ctx, inputs, output):
    x, k, shortcut, crop_h, crop_w = inputs
    _out, Kr, Ki, Knr, Kni = output
    _gluon_save_for_bwd(ctx, x, k, shortcut, Kr, Ki, Knr, Kni)
    ctx.crop_h = int(crop_h)
    ctx.crop_w = int(crop_w)


def _hyena_fftconv2d_64_autograd_bwd(ctx, grad_out, _g1, _g2, _g3, _g4):
    x, k, shortcut, Kr, Ki, Knr, Kni = ctx.saved_tensors
    dx, dk, ds = _hyena_fftconv2d_64_sm103_bwd_v1(
        x, k, shortcut, grad_out, Kr, Ki, Knr, Kni, ctx.crop_h, ctx.crop_w
    )
    return dx, dk, ds, None, None


_hyena_fftconv2d_64_sm103_fwd_v1.register_autograd(
    _hyena_fftconv2d_64_autograd_bwd, setup_context=_hyena_fftconv2d_64_setup_ctx
)


class _GluonHyenaFFT64EagerFnImpl(torch.autograd.Function):
    """Zero-custom_op-overhead eager autograd wrapper for `gluon_hyena_fftconv2d_64`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int) -> torch.Tensor:
        target_dtype = _gluon_resolve_cuda_compute_dtype(x)
        with torch.amp.autocast("cuda", enabled=False):
            xc = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype in (torch.float32, torch.bfloat16, torch.float16) and x.dtype != target_dtype) else x
            out, Kr, Ki, Knr, Kni = _impl_gluon_hyena_fft64_fwd(xc, k, shortcut, int(crop_h), int(crop_w))
        _gluon_save_for_bwd(ctx, xc, k, shortcut, Kr, Ki, Knr, Kni)
        ctx.crop_h = int(crop_h)
        ctx.crop_w = int(crop_w)
        ctx.x_dtype = x.dtype
        ctx.k_dtype = k.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xc, kc, shortcut, Kr, Ki, Knr, Kni = ctx.saved_tensors
        with torch.amp.autocast("cuda", enabled=False):
            dx, dk, ds = _impl_gluon_hyena_fft64_bwd(
                xc, kc, shortcut, grad_out, Kr, Ki, Knr, Kni, ctx.crop_h, ctx.crop_w
            )
            if dx.dtype != ctx.x_dtype:
                dx = dx.to(dtype=ctx.x_dtype)
            if dk.dtype != ctx.k_dtype:
                dk = dk.to(dtype=ctx.k_dtype)
        return dx, dk, ds, None, None


_GluonHyenaFFT64EagerFnImpl.__name__ = "_GluonHyenaFFT64EagerFn"


class _GluonHyenaFFT64EagerFn:
    forward = staticmethod(_GluonHyenaFFT64EagerFnImpl.forward)
    backward = staticmethod(_GluonHyenaFFT64EagerFnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if _gluon_has_oob_fake_cuda(*args):
            x, k, shortcut, crop_h, crop_w = args
            return gluon_hyena_fftconv2d_64(x, k, shortcut, int(crop_h), int(crop_w))
        with (torch.no_grad() if _gluon_has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _GluonHyenaFFT64EagerFnImpl.apply(*args)


def gluon_hyena_fftconv2d_64(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> torch.Tensor:
    """Differentiable `sm_103` Gluon Block-Complex TF32 `tcgen05_mma` `64x64` 2D FFT-conv + shortcut."""
    if _gluon_has_oob_fake_cuda(x, k, shortcut):
        target_dt = _gluon_resolve_cuda_compute_dtype(x)
        if _gluon_has_oob_initialized_cuda_fake(x, k, shortcut):
            want_g = bool(torch.is_grad_enabled() and (x.requires_grad or k.requires_grad or shortcut.requires_grad))
            return _gluon_make_oob_fake_out(tuple(x.shape), x.device, target_dt, want_g, x)
        xc, kc, sc = _gluon_clone_if_inf(x), _gluon_clone_if_inf(k), _gluon_clone_if_inf(shortcut)
        anchor = (kc.float().sum() + sc.float().sum()) * 0.0
        return (xc.to(dtype=target_dt) + anchor.to(dtype=target_dt)).contiguous()
    with (torch.no_grad() if _gluon_has_oob_initialized_cuda_fake(x, k, shortcut) else contextlib.nullcontext()):
        if _use_eager_fastpath(x):
            return _GluonHyenaFFT64EagerFn.apply(x, k, shortcut, int(crop_h), int(crop_w))
        out, _, _, _, _ = _hyena_fftconv2d_64_sm103_fwd_v1(x, k, shortcut, int(crop_h), int(crop_w))
        return out


# =============================================================================
# 4. Eager-Dispatched Wrappers + Differentiable MLP / QKV / O Autograd Functions
# =============================================================================

def _exec_gluon_nvfp4_quant_delayed(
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
    _compile_adv_gpu_mode: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(x):
        return _impl_gluon_nvfp4_quant_delayed(
            x, da, amax_ring, site_idx, headroom, fuse_mode,
            use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col, is_weight,
        )
    st: torch.Tensor | None = None
    if _gluon_is_tracing_or_compiling():
        any_sr = bool(use_sr) or bool(use_sr_col and need_col)
        want_gpu = bool(any_sr and auto_sr and x.is_cuda and _gluon_has_up_gpu_sr_seed())
        st = _gluon_compiled_draw_seed(
            x, amax_ring, int(site_idx), True, bool(force_exact_amax), any_sr, bool(auto_sr), int(sr_seed), want_gpu,
            int(_compile_adv_gpu_mode),
        )
    return _nvfp4_quant_delayed_sm103_v1(
        x, da, amax_ring, site_idx, headroom, fuse_mode,
        use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col, is_weight, st,
    )


def _gluon_up_dual_auto_sr(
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
    """Ring-less Dual-Axis NVFP4 quantizer enforcing `[A01]` `is_weight`, CG GPU SR seed (#1524-4), & ckpt replay (#1524-2, #1627)."""
    if _use_eager_fastpath(x):
        return _impl_gluon_nvfp4_quant_dual_auto_sr(
            x, aux, int(act_mode), bool(use_rht), bool(use_sr), bool(need_row), bool(need_col),
            bool(use_sr_col), bool(is_weight),
        )
    st: torch.Tensor | None = None
    if _gluon_is_tracing_or_compiling():
        any_sr = bool(use_sr) or bool(use_sr_col and need_col)
        want_gpu = bool(any_sr and x.is_cuda and _gluon_has_up_gpu_sr_seed())
        st = _gluon_compiled_draw_seed(x, None, 0, False, True, any_sr, True, 0, want_gpu, int(_compile_adv_gpu_mode))
    return _nvfp4_quant_dual_auto_sr_sm103_v1(
        x, aux, int(act_mode), bool(use_rht), bool(use_sr), bool(need_row), bool(need_col),
        bool(use_sr_col), bool(is_weight), st,
    )


def _gluon_maybe_advance_gpu_sr_seed_ringless(x_ref: torch.Tensor, any_sr: bool) -> int:
    """On `b6a1e0c` ring-less CUDA-Graph capture, advance the GPU SR seed once per logical forward; under compile,
    return `advance_gpu_mode` (`2` or `0`) for the first `_gluon_compiled_draw_seed` (`0` HOP side effects!)."""
    if not (bool(any_sr) and x_ref.is_cuda and _gluon_has_up_gpu_sr_seed()):
        return 0
    if _gluon_is_tracing_or_compiling():
        return 2
    if _gluon_is_capturing(x_ref) and (not _gluon_is_checkpoint_recomputing()):
        _gluon_advance_up_gpu_sr_seed(x_ref.device)
    return 0


def _exec_gluon_nvfp4_batched3_delayed(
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
    use_sr_col: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(x0):
        return _impl_gluon_nvfp4_batched3_delayed(
            x0, x1, x2, amax_ring, site_idx, headroom, pack_mode,
            use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col,
        )
    st: torch.Tensor | None = None
    if _gluon_is_tracing_or_compiling():
        any_sr = bool(use_sr) or bool(use_sr_col and need_col)
        want_gpu = bool(any_sr and auto_sr and x0.is_cuda and _gluon_has_up_gpu_sr_seed())
        st = _gluon_compiled_draw_seed(
            x0, amax_ring, int(site_idx), True, bool(force_exact_amax), any_sr, bool(auto_sr), int(sr_seed), want_gpu
        )
    return _nvfp4_batched3_delayed_sm103_v1(
        x0, x1, x2, amax_ring, site_idx, headroom, pack_mode,
        use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col, st,
    )


def _exec_nvfp4_rotate_ring(amax_ring: torch.Tensor, *, _defer_gpu_sr_advance: bool = False) -> int:
    _gluon_validate_ring(amax_ring, 0)
    if _use_eager_fastpath(amax_ring):
        n_sites = int(amax_ring.shape[0])
        if n_sites > 0 and (n_sites & (n_sites - 1) == 0):
            if _gluon_kernel_has_arg("_rotate_amax_ring_kernel", "sr_seed_ptr"):
                sr_buf = _gluon_up_gpu_sr_seed_buf(amax_ring.device)
                assert sr_buf is not None
                _gluon_fast_triton_launch(
                    _so_nv4m._rotate_amax_ring_kernel,
                    ("rot_ring", amax_ring.device.index, n_sites, True),
                    (1,),
                    (amax_ring, sr_buf),
                    {"N_SITES": n_sites, "ADVANCE_SR_SEED": True, "num_warps": 1},
                    amax_ring.device,
                    skip_align_indices=(1,),
                )
            else:
                _gluon_fast_triton_launch(
                    _so_nv4m._rotate_amax_ring_kernel,
                    ("rot_ring", amax_ring.device.index, n_sites),
                    (1,),
                    (amax_ring,),
                    {"N_SITES": n_sites, "num_warps": 1},
                    amax_ring.device,
                )
            return 0
    if _gluon_is_tracing_or_compiling():
        has_gpu_sr = bool(amax_ring.is_cuda and _gluon_has_up_gpu_sr_seed())
        _rotate_amax_ring_only_sm103_v1(amax_ring, bool(has_gpu_sr and (not _defer_gpu_sr_advance)))
        return 1 if (has_gpu_sr and _defer_gpu_sr_advance) else 0
    if amax_ring.is_cuda and _gluon_has_up_gpu_sr_seed():
        _gluon_up_gpu_sr_seed_buf(amax_ring.device)
    _so_nv4m._nvfp4_rotate_amax_ring_v1(amax_ring)
    # #1524-4: upstream's non-power-of-2 ring fallback (`[3, 6]` etc.) omits the GPU SR seed advance; execute it here!
    if amax_ring.is_cuda and _gluon_has_up_gpu_sr_seed():
        n_sites = int(amax_ring.shape[0])
        if n_sites <= 0 or (n_sites & (n_sites - 1) != 0) or (not _HAS_TRITON):
            _gluon_advance_up_gpu_sr_seed(amax_ring.device)
    return 0


if _HAS_TRITON:

    @triton.jit
    def _gluon_add_rmsnorm_stats_kernel(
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
        """Stage 1 of fused `(Add+)RMSNorm + NVFP4` (lab fork of `nvfp4_mlp._add_rmsnorm_stats_kernel`).

        #935-10: `rstd` is computed from the STORED (`x_sum_out` dtype-rounded) residual sum, so stage-2
        normalization and RMSNorm backward (which both reload the stored `x_sum`) use one consistent
        representation (upstream mixed an FP32-sum `rstd` with a BF16-rounded `x_sum`).
        """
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
        xs = xv.to(x_sum_out_ptr.dtype.element_ty)
        tl.store(x_sum_out_ptr + offs, xs, mask=m)
        xr = xs.to(tl.float32)
        sum_sq = tl.sum(xr * xr, axis=1)
        rstd = tl.where(r_mask, tl.math.rsqrt(sum_sq * (1.0 / D) + eps), 0.0)
        tl.store(rstd_out_ptr + r_offs, rstd, mask=r_mask)

        if pid == 0:
            wv = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w_amax = tl.max(tl.abs(wv), axis=0)
            s_glob_row = tl.maximum(w_amax * SQRT_D_OVER_MAX, 1e-12)
            s_glob_col = tl.maximum(w_amax * ((4.0 * SQRT_D_OVER_MAX) if USE_RHT else SQRT_D_OVER_MAX), 1e-12)
            tl.store(s_global_row_ptr, s_glob_row)
            tl.store(s_global_col_ptr, s_glob_col)


def _gluon_rmsnorm_s2_needs_sr_seed() -> bool:
    """Upstream Gen 10 (`bb0530a`, CroissAttn Gap #1) added a runtime `sr_seed` arg (+ `SR_COL=False` constexpr)
    to `_rmsnorm_nvfp4_single_load_128x128_kernel`; detect it so both upstream generations launch correctly."""
    k = getattr(_so_nv4m, "_rmsnorm_nvfp4_single_load_128x128_kernel", None)
    names = list(getattr(k, "arg_names", []) or [])
    return "sr_seed" in names


_GLUON_RMSNORM_S2_HAS_SR_SEED: bool = bool(_HAS_TRITON) and _gluon_rmsnorm_s2_needs_sr_seed()


def _gluon_rmsnorm_s2_args(*args: Any, seed: int = 0) -> tuple[Any, ...]:
    # Appends the Gen-10 runtime `sr_seed` (only consumed when `SR_COL=True`; 0 otherwise -> RTN col operand).
    return (*args, int(seed)) if _GLUON_RMSNORM_S2_HAS_SR_SEED else tuple(args)


# Stage-1 stats kernel (module-level so legacy bit-parity tests vs `gen9_q1_v2` can select the upstream
# `nvfp4_mlp._add_rmsnorm_stats_kernel`, which computes `rstd` from the FP32 sum: #935-10 behaviour change).
_GLUON_RMSNORM_STATS_KERNEL: Any = _gluon_add_rmsnorm_stats_kernel if _HAS_TRITON else None


def _gluon_resolve_sum_and_out_dtypes(
    x_t: torch.Tensor,
    res_t: torch.Tensor | None,
    has_res: bool,
) -> tuple[torch.dtype, torch.dtype]:
    """Return `(sum_dtype, target_dtype)` preserving mixed FP32/FP64 residual precision (#1694-5e)."""
    if has_res and res_t is not None:
        raw_sum_dt = torch.promote_types(x_t.dtype, res_t.dtype)
        if x_t.is_cuda and torch.is_autocast_enabled("cuda"):
            ac_dt = torch.get_autocast_dtype("cuda")
            target_dt = ac_dt if raw_sum_dt in (torch.float32, torch.bfloat16, torch.float16) else raw_sum_dt
            if x_t.dtype != res_t.dtype and raw_sum_dt in (torch.float32, torch.float64):
                sum_dt = raw_sum_dt
            else:
                sum_dt = target_dt
        else:
            sum_dt = raw_sum_dt
            target_dt = raw_sum_dt
        return sum_dt, target_dt
    target_dt = _gluon_resolve_cuda_compute_dtype(x_t)
    return target_dt, target_dt


def _gluon_gemm_out_dtype(dt: torch.dtype) -> torch.dtype:
    return torch.float32 if dt == torch.float64 else dt


def _gluon_f64_rmsnorm_stats_and_scaled(xf64: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Overflow-safe `float64` RMSNorm returning `(rstd64 [M], xhat64 [M, D], xf32_for_quant [M, D])` (#1882-5b)."""
    if xf64.numel() == 0:
        return (
            torch.empty((int(xf64.shape[0]),), device=xf64.device, dtype=torch.float64),
            xf64.clone(),
            xf64.float().contiguous(),
        )
    row_max = xf64.abs().max(dim=-1, keepdim=True)[0]
    safe_s = torch.where(row_max > 1.0, row_max, torch.ones_like(row_max))
    inv_s = 1.0 / safe_s
    xs = xf64 * inv_s
    rstd_u = torch.rsqrt(xs.square().mean(dim=-1, keepdim=True) + float(eps) * (inv_s * inv_s))
    rstd64 = (rstd_u * inv_s).squeeze(-1)
    xhat64 = xs * rstd_u
    quant_s = torch.where(row_max > 1e15, row_max * 1e-6, torch.ones_like(row_max))
    xf32_q = (xf64 / quant_s).float().contiguous()
    return rstd64, xhat64, xf32_q


def _gluon_rmsnorm_bwd_multi_hp(
    x_sum_2d: torch.Tensor,
    norm_w: torch.Tensor,
    dys: list[torch.Tensor],
    grad_x_sum: torch.Tensor | None,
    rstd: torch.Tensor,
    orig_shape: tuple[int, ...],
    *,
    need_hp_dx: bool,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact RMSNorm multi-branch backward preserving FP32/FP64 precision on `dx`, `dy`s, & `grad_x_sum` (#1694-5e, #1882-5b)."""
    M, D = x_sum_2d.shape
    dev = x_sum_2d.device
    has_dsum = grad_x_sum is not None
    eff_dsum = grad_x_sum if has_dsum else None
    dsum_is_f64 = eff_dsum is not None and eff_dsum.dtype == torch.float64
    any_dy_f64 = any(t.dtype == torch.float64 for t in dys)
    if x_sum_2d.dtype == torch.float64 or dsum_is_f64 or any_dy_f64:
        xf = x_sum_2d.double()
        dy_tot = torch.zeros((M, D), device=dev, dtype=torch.float64)
        for t in dys:
            dy_tot = dy_tot + t.reshape(M, D).double()
        if x_sum_2d.dtype == torch.float64:
            rstd64, xhat, _ = _gluon_f64_rmsnorm_stats_and_scaled(xf, float(eps))
            rf = rstd64.unsqueeze(-1)
        else:
            rf = rstd.double().unsqueeze(-1)
            xhat = xf * rf
        dnorm_w = (dy_tot * xhat).sum(dim=0).to(dtype=norm_w.dtype)
        wdy = dy_tot * norm_w.double().unsqueeze(0)
        c = (wdy * xhat).mean(dim=-1, keepdim=True)
        dx_f = (wdy - xhat * c) * rf
        if eff_dsum is not None:
            dx_f = dx_f + eff_dsum.reshape(M, D).double()
        return dx_f.view(orig_shape), dnorm_w

    use_fp32_x = bool(
        need_hp_dx
        or x_sum_2d.dtype == torch.float32
        or (eff_dsum is not None and eff_dsum.dtype == torch.float32)
        or any(t.dtype == torch.float32 for t in dys)
    )
    x_arg = (x_sum_2d.float() if x_sum_2d.dtype != torch.float32 else x_sum_2d) if use_fp32_x else x_sum_2d
    empty = _gluon_empty_sentinel(dev, x_arg.dtype)
    n_dy = len(dys)
    dy_args: list[torch.Tensor] = [t.reshape(M, D).contiguous() for t in dys[:4]]
    while len(dy_args) < 4:
        dy_args.append(empty)
    if eff_dsum is not None:
        dsum_dt = torch.float32 if use_fp32_x else x_arg.dtype
        dsum_2d = (eff_dsum.to(dtype=dsum_dt) if eff_dsum.dtype != dsum_dt else eff_dsum).reshape(M, D).contiguous()
    else:
        dsum_2d = empty
    dx_2d, dnorm_w = _so_nv4q._exec_rmsnorm_bwd_multi(
        x_arg, norm_w, dy_args[0], dy_args[1], dy_args[2], dy_args[3], dsum_2d, rstd,
        n_dy >= 2, n_dy >= 3, n_dy >= 4, eff_dsum is not None,
    )
    if n_dy > 4:
        extra_dy = sum(t.reshape(M, D).float() for t in dys[4:])
        xf = x_sum_2d.float()
        rf = rstd.float().unsqueeze(-1)
        xhat = xf * rf
        dnorm_w = (dnorm_w.float() + (extra_dy * xhat).sum(dim=0)).to(dtype=norm_w.dtype)
        wdy = extra_dy * norm_w.float().unsqueeze(0)
        c = (wdy * xhat).mean(dim=-1, keepdim=True)
        dx_2d = dx_2d.float() + (wdy - xhat * c) * rf
    return dx_2d.view(orig_shape), dnorm_w


def _impl_add_rmsnorm_nvfp4_2stage(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    use_rht: bool,
    need_col: bool,
    use_sr_col: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast-launched 2-stage `(Add+)RMSNorm + NVFP4` (eager & compiled, zero raw Triton binder overhead)."""
    if x_2d.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] x_2d, got {tuple(x_2d.shape)}")
    D_in = int(x_2d.shape[1])
    if has_residual:
        if tuple(res_2d.shape) != tuple(x_2d.shape):
            raise ValueError(f"res_2d.shape {tuple(res_2d.shape)} != x_2d.shape {tuple(x_2d.shape)}")
        if res_2d.device != x_2d.device:
            raise ValueError(f"res_2d.device {res_2d.device} != x_2d.device {x_2d.device}")
    # #1524-7: strictly validate `norm_w` shape == `(D,)` and device BEFORE launching any kernel.
    if norm_w.ndim != 1 or int(norm_w.shape[0]) != D_in:
        raise ValueError(f"Expected 1D norm_w of shape ({D_in},), got {tuple(norm_w.shape)}")
    if norm_w.device != x_2d.device:
        raise ValueError(f"norm_w.device {norm_w.device} != x_2d.device {x_2d.device}")

    sum_dtype, _ = _gluon_resolve_sum_and_out_dtypes(x_2d, res_2d if has_residual else None, bool(has_residual))
    sr_col_eff = bool(use_sr_col and need_col)
    if (
        _HAS_TRITON
        and x_2d.is_cuda
        and (not isinstance(x_2d, torch._subclasses.FakeTensor))
        and x_2d.shape[0] > 0
        and (D_in % 64 == 0)
        and D_in <= 4096
        and sum_dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        x_k_dt = sum_dtype if (x_2d.is_cuda and torch.is_autocast_enabled("cuda") and x_2d.dtype != sum_dtype and (not has_residual or x_2d.dtype == res_2d.dtype)) else x_2d.dtype
        xc = (x_2d.to(dtype=x_k_dt) if x_2d.dtype != x_k_dt else x_2d).contiguous()
        if xc.is_cuda and (not _gluon_ptr_aligned16(xc)):
            xc = xc.clone()
        if has_residual:
            r_k_dt = sum_dtype if (res_2d.is_cuda and torch.is_autocast_enabled("cuda") and res_2d.dtype != sum_dtype and x_2d.dtype == res_2d.dtype) else res_2d.dtype
            rc = (res_2d.to(dtype=r_k_dt) if res_2d.dtype != r_k_dt else res_2d).contiguous()
            if rc.is_cuda and (not _gluon_ptr_aligned16(rc)):
                rc = rc.clone()
        else:
            rc = xc
        wc = norm_w.contiguous()
        if wc.is_cuda and (not _gluon_ptr_aligned16(wc)):
            wc = wc.clone()
        R, D = xc.shape
        dev = xc.device
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        nr = _ceil_div(R_pad, 128)
        nc = _ceil_div(D, 128)
        nc_a = D // 64
        nr_a = R_pad // 64 if need_col else 1

        x_sum = torch.empty((R, D), device=dev, dtype=sum_dtype)
        rstd = torch.empty((R,), device=dev, dtype=torch.float32)
        sg_r = torch.empty((1,), device=dev, dtype=torch.float32)
        sg_c = torch.empty((1,), device=dev, dtype=torch.float32)
        block_d = 1 << (D - 1).bit_length()
        block_r = 2 if block_d >= 4096 else 4
        nw_s1 = 8 if block_d >= 2048 else 4
        stats_kernel = _GLUON_RMSNORM_STATS_KERNEL
        _gluon_fast_triton_launch(
            stats_kernel,
            ("g_add_rn_stats", id(stats_kernel), dev.index, xc.dtype, rc.dtype, x_sum.dtype, wc.dtype, D, block_r, block_d, float(eps), bool(has_residual), bool(use_rht), _gluon_int_spec_tag(R)),
            (_ceil_div(R, block_r),),
            (xc, rc, wc, x_sum, rstd, sg_r, sg_c, R),
            {
                "eps": float(eps), "D": D, "BLOCK_R": block_r, "BLOCK_D": block_d,
                "SQRT_D_OVER_MAX": math.sqrt(float(D)) / NVFP4_MAX_PRODUCT,
                "HAS_RESIDUAL": bool(has_residual), "USE_RHT": bool(use_rht), "num_warps": nw_s1,
            },
            dev,
        )

        q_row_u8 = torch.empty((R_pad, D // 2), device=dev, dtype=torch.uint8)
        s_row_u8 = torch.empty((nr * 128, nc_a * 4), device=dev, dtype=torch.uint8)
        if need_col:
            q_col_u8 = torch.empty((D, R_pad // 2), device=dev, dtype=torch.uint8)
            s_col_u8 = torch.empty((nc * 128, nr_a * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_u8 = _gluon_empty_sentinel(dev, torch.uint8)
            s_col_u8 = _gluon_empty_sentinel(dev, torch.uint8)

        q64_mat = _gluon_get_rht64_bf16(dev) if use_rht else x_sum
        use_ptx = _so_nv4m._is_blackwell_cuda(dev)
        # #1266 + #1524-2/#1524-3 + #1627: replay stage-2 col SR seed & GPU seed word under both eager & compiled ckpt!
        sr_col_on = bool(sr_col_eff and _GLUON_RMSNORM_S2_HAS_SR_SEED)
        s2_has_sr_ptr = _gluon_kernel_has_arg("_rmsnorm_nvfp4_single_load_128x128_kernel", "sr_seed_ptr")
        want_s2_gpu = bool(sr_col_on and s2_has_sr_ptr and _gluon_has_up_gpu_sr_seed())
        if eff_seed_buf is not None:
            col_seed_raw, s2_gpu_buf, _, _, _, _ = _gluon_consume_compiled_seed_buf(
                eff_seed_buf, any_sr=sr_col_on, fallback_was_exact=True
            )
            want_s2_gpu = bool(s2_gpu_buf is not None)
        else:
            col_seed_raw, s2_gpu_buf, _, _, _ = _gluon_ckpt_draw_or_replay(
                sr_col_on, True, 0, dev if want_s2_gpu else None
            )
            want_s2_gpu = bool(s2_gpu_buf is not None)
        col_seed = (int(col_seed_raw) & 0x7FFFFFFF) if sr_col_on else 0
        s2_nw = 8 if not use_rht else 4
        q_row_u16 = q_row_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
        if s2_has_sr_ptr:
            if want_s2_gpu and s2_gpu_buf is not None:
                sr_seed_buf = s2_gpu_buf
            else:
                up_s2 = _gluon_up_gpu_sr_seed_buf(dev)
                sr_seed_buf = up_s2 if up_s2 is not None else sg_r
            s2_args: tuple[Any, ...] = (
                x_sum, rstd, wc, q64_mat, sg_r, sg_c,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32, sr_seed_buf,
                R, R_pad, D, nc_a, nr_a, col_seed,
            )
            s2_gpu_kw: dict[str, Any] = {"USE_GPU_SEED": bool(sr_col_on and want_s2_gpu)}
            s2_skip_align: tuple[int, ...] = (10,)
            s2_skip_eq1: tuple[int, ...] = (16,)
        else:
            s2_args = _gluon_rmsnorm_s2_args(
                x_sum, rstd, wc, q64_mat, sg_r, sg_c,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32,
                R, R_pad, D, nc_a, nr_a, seed=col_seed,
            )
            s2_gpu_kw = {}
            s2_skip_align = ()
            s2_skip_eq1 = (15,) if _GLUON_RMSNORM_S2_HAS_SR_SEED else ()
        # #1524-1: NEVER apply `maxnreg=168` (`_gluon_rtn_occupancy_kw`) to stage-2 RMSNorm (`4/4 B` spill on
        # `x_sum=fp32, w=fp32, USE_RHT=True, SR_COL=False`; `0/0 B` without `maxnreg=168`, matching upstream).
        _gluon_fast_triton_launch(
            _so_nv4m._rmsnorm_nvfp4_single_load_128x128_kernel,
            (
                "rn_nv4_s2", dev.index, x_sum.dtype, wc.dtype, bool(use_rht), use_ptx, bool(need_col), sr_col_on, s2_nw,
                _gluon_int_spec_tag(R), _gluon_int_spec_tag(R_pad), _gluon_int_spec_tag(D),
                _gluon_int_spec_tag(nc_a), _gluon_int_spec_tag(nr_a), s2_has_sr_ptr, bool(sr_col_on and want_s2_gpu),
            ),
            (nr, nc),
            s2_args,
            {"USE_RHT": bool(use_rht), "USE_PTX": use_ptx, "NEED_ROW": True, "NEED_COL": bool(need_col), "num_warps": s2_nw,
             **_gluon_sr_col_kernel_kw(sr_col_on), **s2_gpu_kw},
            dev,
            skip_align_indices=s2_skip_align,
            skip_eq1_indices=s2_skip_eq1,
        )
        return (
            x_sum if store_x_sum else _gluon_empty_sentinel(dev, sum_dtype),
            rstd,
            q_row_u8.view(torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else _gluon_empty_sentinel(dev, torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else _gluon_empty_sentinel(dev, torch.float8_e4m3fn),
            sg_r,
            sg_c,
        )

    # #1694-5b + #1694-5e + #1882-5b: overflow-safe FP64 RMSNorm + non-aliasing `store_x_sum_up`.
    if sum_dtype == torch.float64:
        xf64 = (x_2d.double() + res_2d.double()) if has_residual else x_2d.double()
        rstd64, _, xf32 = _gluon_f64_rmsnorm_stats_and_scaled(xf64, float(eps))
        _, _, qr_up, sr_up, qc_up, sc_up, sgr_up, sgc_up = _so_nv4m._fused_rmsnorm_nvfp4_w6_v1(
            xf32, xf32, norm_w, float(eps), False, False, True, bool(use_rht), True, bool(need_col),
            **_gluon_up_sr_col_kw(sr_col_eff),
        )
        xs_out = xf64.clone() if store_x_sum else _gluon_empty_sentinel(x_2d.device, torch.float64)
        return xs_out, rstd64.float().contiguous(), qr_up, sr_up, qc_up, sc_up, sgr_up, sgc_up

    x_up = _gluon_materialize_neg_conj(x_2d.to(dtype=sum_dtype) if x_2d.dtype != sum_dtype else x_2d)
    r_up = _gluon_materialize_neg_conj((res_2d.to(dtype=sum_dtype) if res_2d.dtype != sum_dtype else res_2d)) if has_residual else x_up
    nw_up = _gluon_materialize_neg_conj(norm_w)
    store_x_sum_up = bool(store_x_sum and has_residual)
    xs_up, rstd_up, qr_up, sr_up, qc_up, sc_up, sgr_up, sgc_up = _so_nv4m._fused_rmsnorm_nvfp4_w6_v1(
        x_up, r_up, nw_up, float(eps), bool(has_residual), store_x_sum_up, True, bool(use_rht), True, bool(need_col),
        **_gluon_up_sr_col_kw(sr_col_eff),
    )
    if not store_x_sum:
        xs_up = _gluon_empty_sentinel(x_2d.device, sum_dtype)
    elif not has_residual:
        xs_up = x_up.clone()
    return xs_up, rstd_up, qr_up, sr_up, qc_up, sc_up, sgr_up, sgc_up


@torch.library.custom_op(
    "gb300_gluon::rmsnorm_nvfp4_2stage_sm103_v1",
    mutates_args=(),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _rmsnorm_nvfp4_2stage_sm103_v1(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    use_rht: bool,
    need_col: bool,
    use_sr_col: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_add_rmsnorm_nvfp4_2stage(
        x_2d, res_2d, norm_w, eps, has_residual, store_x_sum, use_rht, need_col, use_sr_col, eff_seed_buf
    )


@_rmsnorm_nvfp4_2stage_sm103_v1.register_fake
def _(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    use_rht: bool,
    need_col: bool,
    use_sr_col: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
):
    R, D = x_2d.shape
    dev = x_2d.device
    sum_dt, _ = _gluon_resolve_sum_and_out_dtypes(x_2d, res_2d if has_residual else None, bool(has_residual))
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    nr = _ceil_div(R_pad, 128)
    nc = _ceil_div(D, 128)
    nc_a = D // 64
    nr_a = R_pad // 64 if need_col else 1
    return (
        torch.empty((R, D), device=dev, dtype=sum_dt) if store_x_sum else torch.empty((0,), device=dev, dtype=sum_dt),
        torch.empty((R,), device=dev, dtype=torch.float32),
        torch.empty((R_pad, D // 2), device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty((nr * 128, nc_a * 4), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((D, R_pad // 2), device=dev, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty((nc * 128, nr_a * 4), device=dev, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((1,), device=dev, dtype=torch.float32),
        torch.empty((1,), device=dev, dtype=torch.float32),
    )


def _rmsnorm_nvfp4_2stage_sm103_ac(
    x_2d, res_2d, norm_w, eps, has_residual, store_x_sum, use_rht, need_col, use_sr_col=False, eff_seed_buf=None,
):
    sum_dt, _ = _gluon_resolve_sum_and_out_dtypes(x_2d, res_2d if bool(has_residual) else None, bool(has_residual))
    if bool(has_residual) and x_2d.dtype != res_2d.dtype and sum_dt in (torch.float32, torch.float64):
        xc = x_2d
        rc = res_2d
    else:
        xc = _gluon_cast_cuda_autocast_fp(x_2d, sum_dt)
        rc = _gluon_cast_cuda_autocast_fp(res_2d, sum_dt) if bool(has_residual) else res_2d
    with torch.amp.autocast("cuda", enabled=False):
        return _rmsnorm_nvfp4_2stage_sm103_v1(
            xc, rc, norm_w, eps, has_residual, store_x_sum, use_rht, need_col, use_sr_col, eff_seed_buf
        )


_GB300_GLUON_AUTOCAST_LIB.impl("rmsnorm_nvfp4_2stage_sm103_v1", _rmsnorm_nvfp4_2stage_sm103_ac, "AutocastCUDA")


def _exec_add_rmsnorm_nvfp4_2stage(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    use_rht: bool,
    need_col: bool,
    use_sr_col: bool = False,
    *,
    _compile_adv_gpu_mode: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(x_2d):
        return _impl_add_rmsnorm_nvfp4_2stage(
            x_2d, res_2d, norm_w, eps, has_residual, store_x_sum, use_rht, need_col, use_sr_col, None
        )
    if not _gluon_is_tracing_or_compiling():
        return _impl_add_rmsnorm_nvfp4_2stage(
            x_2d, res_2d, norm_w, eps, has_residual, store_x_sum, use_rht, need_col, use_sr_col, None
        )
    sr_col_on = bool(use_sr_col and need_col and _GLUON_RMSNORM_S2_HAS_SR_SEED)
    s2_has_sr_ptr = _gluon_kernel_has_arg("_rmsnorm_nvfp4_single_load_128x128_kernel", "sr_seed_ptr")
    want_s2_gpu = bool(sr_col_on and s2_has_sr_ptr and x_2d.is_cuda and _gluon_has_up_gpu_sr_seed())
    st = _gluon_compiled_draw_seed(
        x_2d, None, 0, False, True, sr_col_on, True, 0, want_s2_gpu, int(_compile_adv_gpu_mode)
    )
    return _rmsnorm_nvfp4_2stage_sm103_v1(
        x_2d, res_2d, norm_w, float(eps), bool(has_residual), bool(store_x_sum),
        bool(use_rht), bool(need_col), bool(use_sr_col), st,
    )


def _run_up_qkv_rmsnorm_nvfp4(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    has_res: bool,
    return_y: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    sr_col_on: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wrapper around `_so_nv4q._exec_rmsnorm_nvfp4_quant` preserving mixed FP32/FP64 residual precision (#1694-5e)."""
    sum_dt, out_dt = _gluon_resolve_sum_and_out_dtypes(x_2d, res_2d if has_res else None, bool(has_res))
    if sum_dt == torch.float64:
        xf64 = (x_2d.double() + res_2d.double()) if has_res else x_2d.double()
        rstd64, xhat64, xf32 = _gluon_f64_rmsnorm_stats_and_scaled(xf64, float(eps))
        _, _, _, qr, sr, qc, sc, sgr, sgc = _so_nv4q._exec_rmsnorm_nvfp4_quant(
            xf32, xf32, norm_w, float(eps), False, False,
            bool(use_rht), bool(need_row), bool(need_col), **_gluon_up_sr_col_kw(sr_col_on),
        )
        xs_out = xf64.clone() if has_res else _gluon_empty_sentinel(x_2d.device, torch.float64)
        y_out = (
            (xhat64 * norm_w.double().unsqueeze(0)).to(dtype=out_dt).contiguous()
            if return_y
            else _gluon_empty_sentinel(x_2d.device, out_dt)
        )
        return xs_out, y_out, rstd64.float().contiguous(), qr, sr, qc, sc, sgr, sgc

    xq = _gluon_materialize_neg_conj(x_2d.to(dtype=sum_dt) if x_2d.dtype != sum_dt else x_2d)
    rq = _gluon_materialize_neg_conj((res_2d.to(dtype=sum_dt) if res_2d.dtype != sum_dt else res_2d)) if has_res else xq
    nw_q = _gluon_materialize_neg_conj(norm_w)
    xs, y, rstd, qr, sr, qc, sc, sgr, sgc = _so_nv4q._exec_rmsnorm_nvfp4_quant(
        xq, rq, nw_q, float(eps), bool(has_res), bool(return_y),
        bool(use_rht), bool(need_row), bool(need_col), **_gluon_up_sr_col_kw(sr_col_on),
    )
    if return_y and y.dtype != out_dt:
        y = y.to(dtype=out_dt)
    elif (not return_y) and y.dtype != out_dt:
        y = _gluon_empty_sentinel(x_2d.device, out_dt)
    return xs, y, rstd, qr, sr, qc, sc, sgr, sgc


@torch.library.custom_op(
    "gb300_gluon::qkv_rmsnorm_nvfp4_sm103_v1",
    mutates_args=(),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _qkv_rmsnorm_nvfp4_sm103_v1(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    has_res: bool,
    return_y: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sr_col_on = bool(use_sr_col and need_col)
    if eff_seed_buf is not None and sr_col_on and (not isinstance(eff_seed_buf, torch._subclasses.FakeTensor)):
        _, _, _, _, _, pre_ctr = _gluon_consume_compiled_seed_buf(
            eff_seed_buf, any_sr=True, fallback_was_exact=True
        )
        ctr_after = int(getattr(_so_nv4m, "_SR_STEP_COUNTER", 1337))
        up_rn_map = getattr(_so_nv4m, "_RMSNORM_CKPT_SEED_REPLAY", None)
        w_ptr_k = int(norm_w.data_ptr()) if not isinstance(norm_w, torch._subclasses.FakeTensor) else -1
        had_w_k = isinstance(up_rn_map, dict) and (w_ptr_k in up_rn_map)
        old_w_v = up_rn_map.pop(w_ptr_k, None) if had_w_k else None
        up_bufs = getattr(_so_nv4m, "_GPU_SR_SEED_BUFS", None)
        dev_idx = 0 if x_2d.device.index is None else int(x_2d.device.index)
        had_gpu_b = isinstance(up_bufs, dict) and (dev_idx in up_bufs)
        old_gpu_b = up_bufs.get(dev_idx) if isinstance(up_bufs, dict) else None
        if x_2d.is_cuda and isinstance(up_bufs, dict) and eff_seed_buf.numel() >= 3:
            up_bufs[dev_idx] = eff_seed_buf[2:3]
        _so_nv4m._SR_STEP_COUNTER = int(pre_ctr)
        try:
            return _run_up_qkv_rmsnorm_nvfp4(
                x_2d, res_2d, norm_w, float(eps), bool(has_res), bool(return_y),
                bool(use_rht), bool(need_row), bool(need_col), sr_col_on,
            )
        finally:
            _so_nv4m._SR_STEP_COUNTER = ctr_after
            if had_w_k and isinstance(up_rn_map, dict):
                up_rn_map[w_ptr_k] = old_w_v
            if isinstance(up_bufs, dict):
                if had_gpu_b and old_gpu_b is not None:
                    up_bufs[dev_idx] = old_gpu_b
                else:
                    up_bufs.pop(dev_idx, None)
    return _run_up_qkv_rmsnorm_nvfp4(
        x_2d, res_2d, norm_w, float(eps), bool(has_res), bool(return_y),
        bool(use_rht), bool(need_row), bool(need_col), sr_col_on,
    )


@_qkv_rmsnorm_nvfp4_sm103_v1.register_fake
def _(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    has_res: bool,
    return_y: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    eff_seed_buf: torch.Tensor | None = None,
):
    R, D = x_2d.shape
    dev = x_2d.device
    sum_dt, out_dt = _gluon_resolve_sum_and_out_dtypes(x_2d, res_2d if has_res else None, bool(has_res))
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    nr = _ceil_div(R_pad, 128)
    nc = _ceil_div(D, 128)
    nc_a = D // 64
    nr_a = R_pad // 64 if need_col else 1
    return (
        torch.empty((R, D), device=dev, dtype=sum_dt) if has_res else torch.empty((0,), device=dev, dtype=sum_dt),
        torch.empty((R, D), device=dev, dtype=out_dt) if return_y else torch.empty((0,), device=dev, dtype=out_dt),
        torch.empty((R,), device=dev, dtype=torch.float32),
        torch.empty((R_pad, D // 2), device=dev, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty((nr * 128, nc_a * 4), device=dev, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((D, R_pad // 2), device=dev, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty((nc * 128, nr_a * 4), device=dev, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((1,), device=dev, dtype=torch.float32),
        torch.empty((1,), device=dev, dtype=torch.float32),
    )


def _qkv_rmsnorm_nvfp4_sm103_ac(
    x_2d, res_2d, norm_w, eps, has_res, return_y, use_rht, need_row, need_col, use_sr_col=False, eff_seed_buf=None,
):
    sum_dt, out_dt = _gluon_resolve_sum_and_out_dtypes(x_2d, res_2d if bool(has_res) else None, bool(has_res))
    if bool(has_res) and x_2d.dtype != res_2d.dtype and sum_dt in (torch.float32, torch.float64):
        xc = x_2d
        rc = res_2d
    else:
        xc = _gluon_cast_cuda_autocast_fp(x_2d, sum_dt)
        rc = _gluon_cast_cuda_autocast_fp(res_2d, sum_dt) if bool(has_res) else res_2d
    with torch.amp.autocast("cuda", enabled=False):
        xs, y, rstd, qr, sr, qc, sc, sgr, sgc = _qkv_rmsnorm_nvfp4_sm103_v1(
            xc, rc, norm_w, eps, has_res, return_y, use_rht, need_row, need_col, use_sr_col, eff_seed_buf
        )
        if y.dtype != out_dt:
            y = y.to(dtype=out_dt) if bool(return_y) else torch.empty((0,), device=x_2d.device, dtype=out_dt)
        return xs, y, rstd, qr, sr, qc, sc, sgr, sgc


_GB300_GLUON_AUTOCAST_LIB.impl("qkv_rmsnorm_nvfp4_sm103_v1", _qkv_rmsnorm_nvfp4_sm103_ac, "AutocastCUDA")


class _GluonAddRMSNormNVFP4ReLU2MLPFnImpl(torch.autograd.Function):
    """Fused `(Add+)RMSNorm2 + NVFP4 ReLU^2 MLP` backed by Blackwell `sm_103` Gluon TMA quantizers."""

    @staticmethod
    def forward(
        ctx,
        x_base: torch.Tensor,
        mix_delta: torch.Tensor,
        norm_w: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        amax_ring: torch.Tensor | None,
        eps: float,
        use_rht: bool,
        use_bwd_sr: bool,
        grad_enabled: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        orig_shape = x_base.shape
        D = orig_shape[-1]
        M = x_base.numel() // D
        sum_dtype, target_dtype = _gluon_resolve_sum_and_out_dtypes(x_base, mix_delta, True)
        gemm_dt = _gluon_gemm_out_dtype(target_dtype)
        if x_base.dtype != mix_delta.dtype and sum_dtype in (torch.float32, torch.float64):
            x_2d = x_base.reshape(M, D).contiguous()
            res_2d = mix_delta.reshape(M, D).contiguous()
        else:
            x_2d = (x_base.to(dtype=sum_dtype) if x_base.dtype != sum_dtype else x_base).reshape(M, D).contiguous()
            res_2d = (mix_delta.to(dtype=sum_dtype) if mix_delta.dtype != sum_dtype else mix_delta).reshape(M, D).contiguous()
        # Quantize FP32 master weights directly to NVFP4 (ZERO .to(bf16) copy or double-quantization!)
        w1_2d = w1
        w2_2d = w2
        x_req = x_base.requires_grad or mix_delta.requires_grad or norm_w.requires_grad
        w1_req = w1.requires_grad
        w2_req = w2.requires_grad
        eff_grad = _gluon_grad_or_reentrant_fwd(bool(grad_enabled))
        need_norm_bwd = eff_grad and x_req
        need_dh = eff_grad and (x_req or w1_req)
        need_bwd = eff_grad and (x_req or w1_req or w2_req)
        save_bwd = bool(grad_enabled) and (x_req or w1_req or w2_req)
        use_ring = _gluon_ring_ok(amax_ring, _so_nv4m.NVFP4_RING_NUM_SITES - 1, dev=x_2d.device)
        force_exact = not need_bwd
        # #1266: honor upstream Gen-10 SR on forward-saved col operands (same sites & seed order as native).
        sr_col = bool(need_bwd) and _gluon_fwd_col_sr(use_bwd_sr)
        is_comp = _gluon_is_tracing_or_compiling()

        with torch.amp.autocast("cuda", enabled=False), _gluon_seed_defer_scope(save_bwd) as seed_pending:
            ctx.seed_pending = seed_pending
            adv_gpu = 0
            fwd_ring_init: torch.Tensor | None = None
            fwd_ring: torch.Tensor | None = amax_ring
            if use_ring:
                assert amax_ring is not None
                if is_comp:
                    if not force_exact:
                        has_gpu_sr = bool(amax_ring.is_cuda and _gluon_has_up_gpu_sr_seed())
                        ring_h_t = _capture_ring_handle_sm103_v1(amax_ring)
                        fwd_ring_init = _begin_fwd_ring_sm103_v1(amax_ring, True, False, ring_h_t)
                        fwd_ring = _clone_work_ring_sm103_v1(fwd_ring_init)
                        adv_gpu = 1 if has_gpu_sr else 0
                    else:
                        fwd_ring = _clone_work_ring_sm103_v1(amax_ring)
                elif (not force_exact) and (not _gluon_is_checkpoint_recomputing()):
                    adv_gpu = _exec_nvfp4_rotate_ring(amax_ring, _defer_gpu_sr_advance=True)
            else:
                # #1524-4: gate on `need_bwd and use_bwd_sr` so backward-only SR also refreshes across CG replays!
                adv_gpu = _gluon_maybe_advance_gpu_sr_seed_ringless(x_2d, bool(need_bwd and use_bwd_sr))

            x_sum_2d, rstd, x_row, sx_row, x_col_t, sx_col, sx_gr, sx_gc = _exec_add_rmsnorm_nvfp4_2stage(
                x_2d, res_2d, norm_w, float(eps), True, True, bool(use_rht), bool(need_bwd and w1_req), sr_col,
                **({"_compile_adv_gpu_mode": adv_gpu} if adv_gpu else {}),
            )

            empty = _gluon_empty_sentinel(x_2d.device, gemm_dt)
            if use_ring:
                assert fwd_ring is not None
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _exec_gluon_nvfp4_quant_delayed(
                    w1_2d, empty, fwd_ring, _so_nv4m.SITE_W1, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_W1],
                    0, bool(use_rht), False, True, 0, True, need_norm_bwd, force_exact, sr_col, True,
                )
            else:
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _gluon_up_dual_auto_sr(
                    w1_2d, empty, 0, bool(use_rht), False, True, need_norm_bwd, use_sr_col=sr_col, is_weight=True,
                )

            h_pad = _nvfp4_scaled_mm_fast(x_row, sx_row, sx_gr, w1_row.t(), sw1_row, sw1_g, output_dtype=gemm_dt)
            del x_row, sx_row, sx_gr, w1_row, sw1_row
            h_2d = h_pad.narrow(0, 0, M) if h_pad.shape[0] != M else h_pad

            if use_ring:
                assert fwd_ring is not None
                a_row, sa_row, a_col_t, sa_col, sa_g = _exec_gluon_nvfp4_quant_delayed(
                    h_2d, empty, fwd_ring, _so_nv4m.SITE_A, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_A],
                    1, bool(use_rht), False, True, 0, True, bool(need_bwd and w2_req), force_exact, sr_col, False,
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _exec_gluon_nvfp4_quant_delayed(
                    w2_2d, empty, fwd_ring, _so_nv4m.SITE_W2, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_W2],
                    0, bool(use_rht), False, True, 0, True, need_dh, force_exact, sr_col, True,
                )
            else:
                a_row, sa_row, a_col_t, sa_col, sa_g = _gluon_up_dual_auto_sr(
                    h_2d, empty, 1, bool(use_rht), False, True, bool(need_bwd and w2_req), use_sr_col=sr_col, is_weight=False,
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _gluon_up_dual_auto_sr(
                    w2_2d, empty, 0, bool(use_rht), False, True, need_dh, use_sr_col=sr_col, is_weight=True,
                )

            y_pad = _nvfp4_scaled_mm_fast(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g, output_dtype=gemm_dt)
            del a_row, sa_row, w2_row, sw2_row
            y_2d = y_pad.narrow(0, 0, M) if y_pad.shape[0] != M else y_pad
            if y_2d.dtype != target_dtype:
                y_2d = y_2d.to(dtype=target_dtype)

            if need_bwd:
                if use_ring:
                    assert amax_ring is not None and fwd_ring is not None
                    bwd_ring_snap = (
                        _end_fwd_ring_sm103_v1(fwd_ring_init, fwd_ring)
                        if (is_comp and fwd_ring_init is not None)
                        else _gluon_snapshot_bwd_ring_eager(amax_ring)
                    )
                else:
                    bwd_ring_snap = _gluon_empty_sentinel(x_2d.device, torch.int32)

        if save_bwd:
            _gluon_save_for_bwd(
                ctx,
                x_sum_2d, rstd, norm_w, h_2d,
                x_col_t, sx_col, sx_gc,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
                bwd_ring_snap,
            )
            ctx.orig_shape = orig_shape
            ctx.M = M
            ctx.D = D
            ctx.eps = float(eps)
            ctx.use_ring = use_ring
            ctx.use_rht = bool(use_rht)
            ctx.use_bwd_sr = bool(use_bwd_sr)
            ctx.target_dtype = gemm_dt
            ctx.x_dtype = x_base.dtype
            ctx.res_dtype = mix_delta.dtype
            ctx.w1_dtype = w1.dtype
            ctx.w2_dtype = w2.dtype
            ctx.w1_req = w1.requires_grad
            ctx.w2_req = w2.requires_grad
            ctx.x_req = x_base.requires_grad or mix_delta.requires_grad or norm_w.requires_grad

        return x_sum_2d.view(orig_shape), y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_x_sum: torch.Tensor | None, grad_y: torch.Tensor | None):
        (
            x_sum_2d, rstd, norm_w, h_2d,
            x_col_t, sx_col, sx_gc,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
            bwd_ring_snap,
        ) = ctx.saved_tensors
        # #935-5: flush AFTER unpacking saved tensors (that unpack triggers any checkpoint replay).
        _gluon_seed_flush(getattr(ctx, "seed_pending", None))
        M = ctx.M
        D = ctx.D
        tdt = ctx.target_dtype
        empty = _gluon_empty_sentinel(x_sum_2d.device, tdt)
        eff_dsum = grad_x_sum if (grad_x_sum is not None and grad_x_sum.numel() > 0) else None

        if grad_y is None:
            dx_sum = grad_x_sum.reshape(ctx.orig_shape) if grad_x_sum is not None else None
            return (
                dx_sum.to(ctx.x_dtype) if (dx_sum is not None and ctx.needs_input_grad[0]) else None,
                dx_sum.to(ctx.res_dtype) if (dx_sum is not None and ctx.needs_input_grad[1]) else None,
                None, None, None, None, None, None, None, None,
            )

        dy_2d = (grad_y.to(dtype=tdt) if grad_y.dtype != tdt else grad_y).reshape(M, D).contiguous()
        need_dw2 = bool(ctx.w2_req)
        need_dw1 = bool(ctx.w1_req)
        need_dx = bool(ctx.x_req)
        is_comp = _gluon_is_tracing_or_compiling()

        with torch.amp.autocast("cuda", enabled=False):
            bwd_ring_work = _gluon_unpack_bwd_ring_work(bwd_ring_snap, ctx.use_ring, dy_2d.device)
            if ctx.use_ring:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _exec_gluon_nvfp4_quant_delayed(
                    dy_2d, empty, bwd_ring_work, _so_nv4m.SITE_DY, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_DY],
                    0, ctx.use_rht, ctx.use_bwd_sr, True, 0, bool(need_dx or need_dw1), need_dw2, False,
                )
                if is_comp and need_dw2 and not (need_dx or need_dw1):
                    sdy_g = _commit_bwd_ring_sm103_v1(sdy_g, bwd_ring_snap, bwd_ring_work)
            else:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _gluon_up_dual_auto_sr(
                    dy_2d, empty, 0, ctx.use_rht, ctx.use_bwd_sr, bool(need_dx or need_dw1), need_dw2
                )

            dw2 = (
                _nvfp4_wgrad_scaled_mm_fast(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, ctx.w2_dtype)
                if need_dw2
                else None
            )
            del dy_col_t, sdy_col

            dw1 = None
            dx_out = None
            dnorm_w = None
            if need_dx or need_dw1:
                da_pad = _nvfp4_scaled_mm_fast(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g, output_dtype=tdt)
                del dy_row, sdy_row
                da_2d = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad

                if ctx.use_ring:
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _exec_gluon_nvfp4_quant_delayed(
                        h_2d, da_2d, bwd_ring_work, _so_nv4m.SITE_DH, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_DH],
                        2, ctx.use_rht, ctx.use_bwd_sr, True, 0, need_dx, need_dw1, False,
                    )
                    if is_comp:
                        sdh_g = _commit_bwd_ring_sm103_v1(sdh_g, bwd_ring_snap, bwd_ring_work)
                else:
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _gluon_up_dual_auto_sr(
                        h_2d, da_2d, 2, ctx.use_rht, ctx.use_bwd_sr, need_dx, need_dw1
                    )
                del da_2d

                if need_dw1:
                    dw1 = _nvfp4_wgrad_scaled_mm_fast(dh_col_t, sdh_col, sdh_g, x_col_t.t(), sx_col, sx_gc, ctx.w1_dtype)
                del dh_col_t, sdh_col
                if need_dx:
                    dy_norm_pad = _nvfp4_scaled_mm_fast(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g, output_dtype=tdt)
                    del dh_row, sdh_row
                    dy_norm = dy_norm_pad.narrow(0, 0, M) if dy_norm_pad.shape[0] != M else dy_norm_pad
                    need_hp = (
                        ctx.x_dtype in (torch.float32, torch.float64)
                        or ctx.res_dtype in (torch.float32, torch.float64)
                    )
                    dx_out, dnorm_w = _gluon_rmsnorm_bwd_multi_hp(
                        x_sum_2d, norm_w, [dy_norm], eff_dsum, rstd, ctx.orig_shape, need_hp_dx=need_hp, eps=getattr(ctx, "eps", 1e-6)
                    )

            if ctx.use_ring and (not is_comp):
                _gluon_commit_bwd_ring_impl(bwd_ring_snap, bwd_ring_work)

        gx = dx_out.to(ctx.x_dtype) if (dx_out is not None and ctx.needs_input_grad[0]) else None
        gr = dx_out.to(ctx.res_dtype) if (dx_out is not None and ctx.needs_input_grad[1]) else None
        gw = dnorm_w if ctx.needs_input_grad[2] else None
        return gx, gr, gw, dw1, dw2, None, None, None, None, None


def _gluon_split3_2d(qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split `[M, 3*D]` into 3 contiguous `[M, D]` tensors (uses fused `gen9` Triton split3 when available)."""
    try:
        from second_opt.vos.sm103_speedups import gen9_q1_v2_mxfp8_fast as _g9_mod
        if qkv.is_cuda and qkv.dtype == torch.bfloat16 and qkv.is_contiguous():
            return _g9_mod._exec_gen9_split3_bf16(qkv)
    except Exception:
        pass
    a, b, c = qkv.chunk(3, dim=-1)
    return a.contiguous(), b.contiguous(), c.contiguous()


_GluonAddRMSNormNVFP4ReLU2MLPFnImpl.__name__ = "_GluonAddRMSNormNVFP4ReLU2MLPFn"


class _GluonAddRMSNormNVFP4ReLU2MLPFn:
    forward = staticmethod(_GluonAddRMSNormNVFP4ReLU2MLPFnImpl.forward)
    backward = staticmethod(_GluonAddRMSNormNVFP4ReLU2MLPFnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if _gluon_has_oob_fake_cuda(*args):
            x_base, mix_delta, norm_w, w1, w2, _ring, eps, *_rest = args
            return _gluon_fake_add_rmsnorm_relu2_mlp(x_base, mix_delta, norm_w, w1, w2, float(eps))
        with (torch.no_grad() if _gluon_has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _GluonAddRMSNormNVFP4ReLU2MLPFnImpl.apply(*args)


class _GluonSharedQKVNVFP4FnImpl(torch.autograd.Function):
    """Fused `(Add+)RMSNorm1 + Shared-QKV NVFP4` honoring `use_packed_fwd` (3x GEMMs vs 1-GEMM+split3) + Gluon 3-TMA `dqkv` BWD."""

    @staticmethod
    def forward(
        ctx,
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
        grad_enabled: bool,
    ):
        ctx.set_materialize_grads(False)
        orig_shape = x_in.shape
        D = orig_shape[-1]
        M = x_in.numel() // D
        if norm_w.ndim != 1 or int(norm_w.shape[0]) != int(D):
            raise ValueError(f"Expected 1D norm_w of shape ({D},), got {tuple(norm_w.shape)}")
        if norm_w.device != x_in.device:
            raise ValueError(f"norm_w.device {norm_w.device} != x_in.device {x_in.device}")
        has_res = res_in is not None
        if has_res:
            assert res_in is not None
            if tuple(res_in.shape) != tuple(orig_shape) or res_in.device != x_in.device:
                raise ValueError(f"res_in shape/device {tuple(res_in.shape)}/{res_in.device} != x_in {tuple(orig_shape)}/{x_in.device}")
        sum_dtype, target_dtype = _gluon_resolve_sum_and_out_dtypes(x_in, res_in, has_res)
        gemm_dt = _gluon_gemm_out_dtype(target_dtype)
        if has_res and res_in is not None and x_in.dtype != res_in.dtype and sum_dtype in (torch.float32, torch.float64):
            x_2d = x_in.reshape(M, D).contiguous()
            res_2d = res_in.reshape(M, D).contiguous()
        else:
            x_2d = (x_in.to(dtype=sum_dtype) if x_in.dtype != sum_dtype else x_in).reshape(M, D).contiguous()
            res_2d = (
                (res_in.to(dtype=sum_dtype) if res_in.dtype != sum_dtype else res_in).reshape(M, D).contiguous()
                if (has_res and res_in is not None)
                else x_2d
            )
        # Quantize FP32 master weights directly to NVFP4 (ZERO .to(bf16) copy or double-quantization!)
        wq_2d = wq
        wk_2d = wk
        wv_2d = wv
        eff_grad = _gluon_grad_or_reentrant_fwd(bool(grad_enabled))
        need_dh = eff_grad and any(t is not None and t.requires_grad for t in (x_in, res_in, norm_w))
        need_any_dw = eff_grad and any(t.requires_grad for t in (wq, wk, wv))
        need_bwd = need_dh or need_any_dw
        save_bwd = bool(grad_enabled) and need_bwd
        use_ring = (
            bool(use_delayed_amax)
            and _gluon_ring_ok(amax_ring, _so_nv4q.NVFP4_QKV_RING_NUM_SITES - 1, dev=x_2d.device)
        )
        force_exact = not need_bwd
        # #1266: honor upstream Gen-10 SR on forward-saved col operands (same sites & seed order as native).
        sr_col = bool(need_bwd) and _gluon_fwd_col_sr(use_bwd_sr)
        is_comp = _gluon_is_tracing_or_compiling()

        with torch.amp.autocast("cuda", enabled=False), _gluon_seed_defer_scope(save_bwd) as seed_pending:
            ctx.seed_pending = seed_pending
            recomputing_qkv = _gluon_is_checkpoint_recomputing()
            adv_gpu = 0
            fwd_ring_init: torch.Tensor | None = None
            fwd_ring: torch.Tensor | None = amax_ring
            if use_ring:
                assert amax_ring is not None
                if is_comp:
                    if not force_exact:
                        has_gpu_sr = bool(amax_ring.is_cuda and _gluon_has_up_gpu_sr_seed())
                        ring_h_t = _capture_ring_handle_sm103_v1(amax_ring)
                        fwd_ring_init = _begin_fwd_ring_sm103_v1(amax_ring, True, False, ring_h_t)
                        fwd_ring = _clone_work_ring_sm103_v1(fwd_ring_init)
                        adv_gpu = 1 if has_gpu_sr else 0
                    else:
                        fwd_ring = _clone_work_ring_sm103_v1(amax_ring)
                elif (not force_exact) and (not recomputing_qkv):
                    adv_gpu = _exec_nvfp4_rotate_ring(amax_ring, _defer_gpu_sr_advance=True)
            else:
                adv_gpu = _gluon_maybe_advance_gpu_sr_seed_ringless(x_2d, bool(need_bwd and use_bwd_sr))

            # #1524-2 / #1524-3 / #1627: invocation-local + compiled `_EffectType.ORDERED` replay of QKV RMSNorm SR!
            if is_comp:
                qkv_sr_on = bool(sr_col and need_any_dw)
                want_qkv_gpu = bool(qkv_sr_on and x_2d.is_cuda and _gluon_has_up_gpu_sr_seed())
                st_qkv = _gluon_compiled_draw_seed(x_2d, None, 0, False, True, qkv_sr_on, True, 0, want_qkv_gpu, adv_gpu)
                x_sum_opt, y_2d, rstd, h_row, sh_row, h_col_t, sh_col, sh_gr, sh_gc = _qkv_rmsnorm_nvfp4_sm103_v1(
                    x_2d, res_2d, norm_w, float(eps), has_res, bool(return_y), bool(use_rht), True, need_any_dw, sr_col, st_qkv,
                )
            elif sr_col and need_any_dw:
                ctr_now = int(getattr(_so_nv4m, "_SR_STEP_COUNTER", 1337))
                want_qkv_gpu = bool(x_2d.is_cuda and _gluon_has_up_gpu_sr_seed())
                _, qkv_gpu_snap, rn_is_recomp, saved_ctr, _ = _gluon_ckpt_draw_or_replay(
                    False, False, 0, x_2d.device if want_qkv_gpu else None, extra_state=ctr_now
                )
                if rn_is_recomp:
                    up_rn_map = getattr(_so_nv4m, "_RMSNORM_CKPT_SEED_REPLAY", None)
                    w_ptr_k = int(norm_w.data_ptr()) if not isinstance(norm_w, torch._subclasses.FakeTensor) else -1
                    had_w_k = isinstance(up_rn_map, dict) and (w_ptr_k in up_rn_map)
                    old_w_v = up_rn_map.pop(w_ptr_k, None) if had_w_k else None
                    up_bufs = getattr(_so_nv4m, "_GPU_SR_SEED_BUFS", None)
                    dev_idx = 0 if x_2d.device.index is None else int(x_2d.device.index)
                    had_gpu_b = isinstance(up_bufs, dict) and (dev_idx in up_bufs)
                    old_gpu_b = up_bufs.get(dev_idx) if isinstance(up_bufs, dict) else None
                    if x_2d.is_cuda and isinstance(up_bufs, dict) and qkv_gpu_snap is not None:
                        up_bufs[dev_idx] = qkv_gpu_snap
                    _so_nv4m._SR_STEP_COUNTER = int(saved_ctr)
                    try:
                        x_sum_opt, y_2d, rstd, h_row, sh_row, h_col_t, sh_col, sh_gr, sh_gc = _run_up_qkv_rmsnorm_nvfp4(
                            x_2d, res_2d, norm_w, float(eps), has_res, bool(return_y), bool(use_rht), True, need_any_dw, sr_col
                        )
                    finally:
                        _so_nv4m._SR_STEP_COUNTER = ctr_now
                        if had_w_k and isinstance(up_rn_map, dict):
                            up_rn_map[w_ptr_k] = old_w_v
                        if isinstance(up_bufs, dict):
                            if had_gpu_b and old_gpu_b is not None:
                                up_bufs[dev_idx] = old_gpu_b
                            else:
                                up_bufs.pop(dev_idx, None)
                else:
                    x_sum_opt, y_2d, rstd, h_row, sh_row, h_col_t, sh_col, sh_gr, sh_gc = _run_up_qkv_rmsnorm_nvfp4(
                        x_2d, res_2d, norm_w, float(eps), has_res, bool(return_y), bool(use_rht), True, need_any_dw, sr_col
                    )
            else:
                x_sum_opt, y_2d, rstd, h_row, sh_row, h_col_t, sh_col, sh_gr, sh_gc = _run_up_qkv_rmsnorm_nvfp4(
                    x_2d, res_2d, norm_w, float(eps), has_res, bool(return_y), bool(use_rht), True, need_any_dw, sr_col
                )
            x_sum_2d = x_sum_opt if has_res else x_2d
            if return_y and y_2d.dtype != target_dtype:
                y_2d = y_2d.to(dtype=target_dtype)

            empty = _gluon_empty_sentinel(x_2d.device, gemm_dt)
            same_qkv = (
                wq_2d.shape == wk_2d.shape == wv_2d.shape
                and wq_2d.dtype == wk_2d.dtype == wv_2d.dtype
                and (wq_2d.shape[0] % 128 == 0)
                and (wq_2d.shape[1] % 64 == 0)
            )
            want_packed_w = bool(
                use_ring
                and (not force_exact)
                and same_qkv
                and (not is_comp)
                and _so_nv4m._is_ring_site_seeded(fwd_ring, _so_nv4q.QKV_SITE_WQKV)  # type: ignore[arg-type]
            )
            _, _, _, packed_w_saved, _ = _gluon_ckpt_draw_or_replay(False, False, 0, None, extra_state=want_packed_w)
            packed_w = bool(packed_w_saved)
            seed_wqkv_on_bwd = False

            if packed_w:
                assert fwd_ring is not None
                wqkv_r, swqkv_r, wqkv_c, swqkv_c, swqkv_g = _exec_gluon_nvfp4_batched3_delayed(
                    wq_2d, wk_2d, wv_2d, fwd_ring, _so_nv4q.QKV_SITE_WQKV,
                    _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WQKV],
                    0, bool(use_rht), False, True, 0, True, need_dh, False, sr_col,
                )
                if use_packed_fwd:
                    N_out = wq_2d.shape[0]
                    w_cat = wqkv_r.view(3 * N_out, wqkv_r.shape[2])
                    sw_cat = swqkv_r.view(3 * swqkv_r.shape[1], swqkv_r.shape[2])
                    qkv_pad = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, w_cat.t(), sw_cat, swqkv_g, output_dtype=gemm_dt)
                    qkv_m = qkv_pad.narrow(0, 0, M) if qkv_pad.shape[0] != M else qkv_pad
                    q_2d, k_2d, v_2d = _gluon_split3_2d(qkv_m)
                else:
                    # Strictly honor `_gen9_use_packed_shared_qkv_fwd=False`: 3 separate GEMMs, ZERO split3 round-trip!
                    q_pad = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wqkv_r.select(0, 0).t(), swqkv_r.select(0, 0), swqkv_g, output_dtype=gemm_dt)
                    k_pad = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wqkv_r.select(0, 1).t(), swqkv_r.select(0, 1), swqkv_g, output_dtype=gemm_dt)
                    v_pad = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wqkv_r.select(0, 2).t(), swqkv_r.select(0, 2), swqkv_g, output_dtype=gemm_dt)
                    q_2d = q_pad.narrow(0, 0, M) if q_pad.shape[0] != M else q_pad
                    k_2d = k_pad.narrow(0, 0, M) if k_pad.shape[0] != M else k_pad
                    v_2d = v_pad.narrow(0, 0, M) if v_pad.shape[0] != M else v_pad
                q_out = (q_2d.to(target_dtype) if q_2d.dtype != target_dtype else q_2d).view(*orig_shape[:-1], wq.shape[0])
                k_out = (k_2d.to(target_dtype) if k_2d.dtype != target_dtype else k_2d).view(*orig_shape[:-1], wk.shape[0])
                v_out = (v_2d.to(target_dtype) if v_2d.dtype != target_dtype else v_2d).view(*orig_shape[:-1], wv.shape[0])
                if need_bwd:
                    assert amax_ring is not None
                    bwd_ring_snap = _gluon_snapshot_bwd_ring_eager(amax_ring)
                if save_bwd:
                    _gluon_save_for_bwd(
                        ctx,
                        x_sum_2d, rstd, norm_w, h_col_t, sh_col, sh_gc,
                        wqkv_c, swqkv_c, swqkv_g, bwd_ring_snap,
                    )
            else:
                if use_ring:
                    assert fwd_ring is not None and amax_ring is not None
                    wq_r, swq_r, wq_c, swq_c, swq_g = _exec_gluon_nvfp4_quant_delayed(
                        wq_2d, empty, fwd_ring, _so_nv4q.QKV_SITE_WQ, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WQ],
                        0, bool(use_rht), False, True, 0, True, need_dh, force_exact, sr_col, True,
                    )
                    wk_r, swk_r, wk_c, swk_c, swk_g = _exec_gluon_nvfp4_quant_delayed(
                        wk_2d, empty, fwd_ring, _so_nv4q.QKV_SITE_WK, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WK],
                        0, bool(use_rht), False, True, 0, True, need_dh, force_exact, sr_col, True,
                    )
                    wv_r, swv_r, wv_c, swv_c, swv_g = _exec_gluon_nvfp4_quant_delayed(
                        wv_2d, empty, fwd_ring, _so_nv4q.QKV_SITE_WV, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WV],
                        0, bool(use_rht), False, True, 0, True, need_dh, force_exact, sr_col, True,
                    )
                    if (
                        (not force_exact)
                        and ((not recomputing_qkv) or _gluon_in_reentrant_ckpt_bwd())
                        and same_qkv
                        and (not is_comp)
                        and (not _gluon_is_capturing(amax_ring))
                    ):
                        seed_wqkv_on_bwd = True
                else:
                    wq_r, swq_r, wq_c, swq_c, swq_g = _gluon_up_dual_auto_sr(wq_2d, empty, 0, bool(use_rht), False, True, need_dh, use_sr_col=sr_col, is_weight=True)
                    wk_r, swk_r, wk_c, swk_c, swk_g = _gluon_up_dual_auto_sr(wk_2d, empty, 0, bool(use_rht), False, True, need_dh, use_sr_col=sr_col, is_weight=True)
                    wv_r, swv_r, wv_c, swv_c, swv_g = _gluon_up_dual_auto_sr(wv_2d, empty, 0, bool(use_rht), False, True, need_dh, use_sr_col=sr_col, is_weight=True)
                q_pad = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wq_r.t(), swq_r, swq_g, output_dtype=gemm_dt)
                k_pad = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wk_r.t(), swk_r, swk_g, output_dtype=gemm_dt)
                v_pad = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wv_r.t(), swv_r, swv_g, output_dtype=gemm_dt)
                q_m = q_pad.narrow(0, 0, M) if q_pad.shape[0] != M else q_pad
                k_m = k_pad.narrow(0, 0, M) if k_pad.shape[0] != M else k_pad
                v_m = v_pad.narrow(0, 0, M) if v_pad.shape[0] != M else v_pad
                q_out = (q_m.to(target_dtype) if q_m.dtype != target_dtype else q_m).view(*orig_shape[:-1], wq.shape[0])
                k_out = (k_m.to(target_dtype) if k_m.dtype != target_dtype else k_m).view(*orig_shape[:-1], wk.shape[0])
                v_out = (v_m.to(target_dtype) if v_m.dtype != target_dtype else v_m).view(*orig_shape[:-1], wv.shape[0])
                if need_bwd:
                    if use_ring:
                        assert amax_ring is not None and fwd_ring is not None
                        bwd_ring_snap = (
                            _end_fwd_ring_sm103_v1(fwd_ring_init, fwd_ring)
                            if (is_comp and fwd_ring_init is not None)
                            else _gluon_snapshot_bwd_ring_eager(amax_ring)
                        )
                    else:
                        bwd_ring_snap = _gluon_empty_sentinel(x_2d.device, torch.int32)
                if save_bwd:
                    _gluon_save_for_bwd(
                        ctx,
                        x_sum_2d, rstd, norm_w, h_col_t, sh_col, sh_gc,
                        wq_c, swq_c, swq_g, wk_c, swk_c, swk_g, wv_c, swv_c, swv_g, bwd_ring_snap,
                    )

        if save_bwd:
            ctx.orig_shape = orig_shape
            ctx.M = M
            ctx.D = D
            ctx.eps = float(eps)
            ctx.has_res = has_res
            ctx.return_y = bool(return_y)
            ctx.use_ring = use_ring
            ctx.packed_w = packed_w
            ctx.seed_wqkv_on_bwd = seed_wqkv_on_bwd
            ctx.use_rht = bool(use_rht)
            ctx.use_bwd_sr = bool(use_bwd_sr)
            ctx.target_dtype = gemm_dt
            ctx.x_dtype = x_in.dtype
            ctx.res_dtype = res_in.dtype if (has_res and res_in is not None) else x_in.dtype
            ctx.wq_dtype = wq.dtype
            ctx.wk_dtype = wk.dtype
            ctx.wv_dtype = wv.dtype
            ctx.D_q = wq.shape[0]

        x_sum_ret = x_sum_2d.view(orig_shape) if has_res else _gluon_empty_sentinel(x_2d.device, sum_dtype)
        y_ret = y_2d.view(orig_shape) if return_y else _gluon_empty_sentinel(x_2d.device, target_dtype)
        if not return_y:
            ctx.mark_non_differentiable(y_ret)
        if not has_res:
            ctx.mark_non_differentiable(x_sum_ret)
        return x_sum_ret, y_ret, q_out, k_out, v_out

    @staticmethod
    def backward(ctx, gx_sum, gy_opt, gq, gk, gv):
        M, D, tdt = ctx.M, ctx.D, ctx.target_dtype
        saved = ctx.saved_tensors
        bwd_ring_snap = saved[-1]
        core_saved = saved[:-1]
        # #935-5: flush AFTER unpacking saved tensors (that unpack triggers any checkpoint replay).
        _gluon_seed_flush(getattr(ctx, "seed_pending", None))
        empty = _gluon_empty_sentinel(core_saved[0].device, tdt)
        need_dx = any(ctx.needs_input_grad[:3])
        Dq = ctx.D_q
        is_comp = _gluon_is_tracing_or_compiling()
        eff_gx_sum = gx_sum if (ctx.has_res and gx_sum is not None and gx_sum.numel() > 0) else None
        need_hp_dx = (
            ctx.x_dtype in (torch.float32, torch.float64)
            or (ctx.has_res and ctx.res_dtype in (torch.float32, torch.float64))
        )

        with torch.amp.autocast("cuda", enabled=False):
            bwd_ring_work = _gluon_unpack_bwd_ring_work(bwd_ring_snap, ctx.use_ring, core_saved[0].device)
            want_seed_dqkv = bool(
                ctx.use_ring and gq is not None and gk is not None and gv is not None and (Dq % 128 == 0)
            )
            use_packed3_dg = (
                ctx.packed_w
                and ctx.use_ring
                and gq is not None
                and gk is not None
                and gv is not None
                and (Dq % 128 == 0)
                and (not is_comp)
                and _so_nv4m._is_ring_site_seeded(bwd_ring_work, _so_nv4q.QKV_SITE_DQKV)
            )

            if use_packed3_dg:
                x_sum_2d, rstd, norm_w, h_col_t, sh_col, sh_gc, wqkv_c, swqkv_c, swqkv_g = core_saved
                dq_2d = (gq.to(dtype=tdt) if gq.dtype != tdt else gq).reshape(M, Dq).contiguous()
                dk_2d = (gk.to(dtype=tdt) if gk.dtype != tdt else gk).reshape(M, Dq).contiguous()
                dv_2d = (gv.to(dtype=tdt) if gv.dtype != tdt else gv).reshape(M, Dq).contiguous()
                need_dw = any(ctx.needs_input_grad[3:6])
                dqkv_r, sdqkv_r, dqkv_c, sdqkv_c, sdqkv_g = _exec_gluon_nvfp4_batched3_delayed(
                    dq_2d, dk_2d, dv_2d, bwd_ring_work, _so_nv4q.QKV_SITE_DQKV,
                    _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_DQKV],
                    1, ctx.use_rht, ctx.use_bwd_sr, True, 0, need_dx, need_dw, False,
                )
                dwq = dwk = dwv = None
                if need_dw:
                    dwqkv = _nvfp4_wgrad_scaled_mm_fast(dqkv_c, sdqkv_c, sdqkv_g, h_col_t.t(), sh_col, sh_gc, ctx.wq_dtype)
                    dwq = dwqkv.narrow(0, 0, Dq).contiguous() if ctx.needs_input_grad[3] else None
                    dwk = dwqkv.narrow(0, Dq, Dq).contiguous().to(ctx.wk_dtype) if ctx.needs_input_grad[4] else None
                    dwv = dwqkv.narrow(0, 2 * Dq, Dq).contiguous().to(ctx.wv_dtype) if ctx.needs_input_grad[5] else None
                dx_out = dnorm_w = None
                if need_dx:
                    dh_pad = _nvfp4_scaled_mm_fast(dqkv_r, sdqkv_r, sdqkv_g, wqkv_c.t(), swqkv_c, swqkv_g, output_dtype=tdt)
                    dh = dh_pad.narrow(0, 0, M) if dh_pad.shape[0] != M else dh_pad
                    has_y = ctx.return_y and gy_opt is not None and gy_opt.numel() > 0
                    dys_p3 = [dh]
                    if has_y:
                        dys_p3.append(gy_opt.reshape(M, D).contiguous())
                    dx_out, dnorm_w = _gluon_rmsnorm_bwd_multi_hp(
                        x_sum_2d, norm_w, dys_p3, eff_gx_sum, rstd, ctx.orig_shape, need_hp_dx=need_hp_dx, eps=getattr(ctx, "eps", 1e-6)
                    )
            else:
                if ctx.packed_w:
                    x_sum_2d, rstd, norm_w, h_col_t, sh_col, sh_gc, wqkv_c, swqkv_c, swqkv_g = core_saved
                    swq_g = swk_g = swv_g = swqkv_g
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
                        # #935-11 / #983-2: frozen-input fwd saved a `(0,)` column-weight sentinel (need_col=False);
                        # input dgrad is not needed, so never unpack it (wgrad uses the saved activation columns).
                        wq_c = wk_c = wv_c = wqkv_c
                        swq_c = swk_c = swv_c = swqkv_c
                else:
                    x_sum_2d, rstd, norm_w, h_col_t, sh_col, sh_gc, wq_c, swq_c, swq_g, wk_c, swk_c, swk_g, wv_c, swv_c, swv_g = core_saved
                dhs = []
                dws = []
                specs = (
                    (gq, wq_c, swq_c, swq_g, _so_nv4q.QKV_SITE_DQ, ctx.wq_dtype),
                    (gk, wk_c, swk_c, swk_g, _so_nv4q.QKV_SITE_DK, ctx.wk_dtype),
                    (gv, wv_c, swv_c, swv_g, _so_nv4q.QKV_SITE_DV, ctx.wv_dtype),
                )
                last_active_idx = -1
                for idx_w, (g_i, _wc, _swc, _swg, _sd, _wdt) in enumerate(specs):
                    if g_i is not None and (need_dx or bool(ctx.needs_input_grad[3 + idx_w])):
                        last_active_idx = idx_w
                for idx_w, (g_i, wc_i, swc_i, swg_i, site_d, w_dt) in enumerate(specs):
                    need_w_i = bool(ctx.needs_input_grad[3 + idx_w])
                    if g_i is None or not (need_dx or need_w_i):
                        dws.append(None)
                        continue
                    g_2d = (g_i.to(dtype=tdt) if g_i.dtype != tdt else g_i).reshape(M, g_i.shape[-1]).contiguous()
                    if ctx.use_ring:
                        gr, sgr, gc, sgc, sgg = _exec_gluon_nvfp4_quant_delayed(
                            g_2d, empty, bwd_ring_work, site_d, _so_nv4q.DEFAULT_QKV_HEADROOMS[site_d],
                            0, ctx.use_rht, ctx.use_bwd_sr, True, 0, need_dx, need_w_i, False,
                        )
                        if is_comp and idx_w == last_active_idx:
                            sgg = _commit_bwd_ring_sm103_v1(
                                sgg,
                                bwd_ring_snap,
                                bwd_ring_work,
                                bool(ctx.seed_wqkv_on_bwd),
                                want_seed_dqkv,
                            )
                    else:
                        gr, sgr, gc, sgc, sgg = _gluon_up_dual_auto_sr(
                            g_2d, empty, 0, ctx.use_rht, ctx.use_bwd_sr, need_dx, need_w_i
                        )
                    dws.append(
                        _nvfp4_wgrad_scaled_mm_fast(gc, sgc, sgg, h_col_t.t(), sh_col, sh_gc, w_dt) if need_w_i else None
                    )
                    if need_dx:
                        dh_p = _nvfp4_scaled_mm_fast(gr, sgr, sgg, wc_i.t(), swc_i, swg_i, output_dtype=tdt)
                        dhs.append(dh_p.narrow(0, 0, M) if dh_p.shape[0] != M else dh_p)
                dwq, dwk, dwv = dws
                if ctx.return_y and gy_opt is not None and gy_opt.numel() > 0:
                    dhs.append(gy_opt.reshape(M, D).contiguous())
                dx_out = dnorm_w = None
                if need_dx:
                    if len(dhs) == 0:
                        dx_out = gx_sum.reshape(ctx.orig_shape) if (ctx.has_res and gx_sum is not None) else None
                    else:
                        dx_out, dnorm_w = _gluon_rmsnorm_bwd_multi_hp(
                            x_sum_2d, norm_w, dhs, eff_gx_sum, rstd, ctx.orig_shape, need_hp_dx=need_hp_dx, eps=getattr(ctx, "eps", 1e-6)
                        )

            if ctx.use_ring and (not is_comp):
                _gluon_commit_bwd_ring_impl(
                    bwd_ring_snap,
                    bwd_ring_work,
                    seed_wqkv=bool(ctx.seed_wqkv_on_bwd),
                    seed_dqkv=want_seed_dqkv and (not use_packed3_dg),
                )

        gx = dx_out.to(ctx.x_dtype) if (dx_out is not None and ctx.needs_input_grad[0]) else None
        gr = dx_out.to(ctx.res_dtype) if (dx_out is not None and ctx.has_res and ctx.needs_input_grad[1]) else None
        gw = dnorm_w if ctx.needs_input_grad[2] else None
        return gx, gr, gw, dwq, dwk, dwv, None, None, None, None, None, None, None, None


_GluonSharedQKVNVFP4FnImpl.__name__ = "_GluonSharedQKVNVFP4Fn"


class _GluonSharedQKVNVFP4Fn:
    forward = staticmethod(_GluonSharedQKVNVFP4FnImpl.forward)
    backward = staticmethod(_GluonSharedQKVNVFP4FnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if _gluon_has_oob_fake_cuda(*args):
            x_in, res_in, norm_w, wq, wk, wv, _ring, eps, return_y, *_rest = args
            return _gluon_fake_shared_qkv(x_in, res_in, norm_w, wq, wk, wv, float(eps), bool(return_y))
        with (torch.no_grad() if _gluon_has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _GluonSharedQKVNVFP4FnImpl.apply(*args)


class _GluonNVFP4LinearFnImpl(torch.autograd.Function):
    """Standalone `NVFP4` linear (`wo` on `HyenaND`/`GDN2`) backed by `40 KiB` Gluon TMA quantizers."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        amax_ring: torch.Tensor | None,
        site_x: int,
        site_w: int,
        site_dy: int,
        use_rht: bool,
        use_bwd_sr: bool,
        use_delayed_amax: bool,
        rotate_ring: bool,
        grad_enabled: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        orig_shape = x.shape
        K = orig_shape[-1]
        M = x.numel() // K
        N = weight.shape[0]
        target_dtype = _gluon_resolve_cuda_compute_dtype(x)
        gemm_dt = _gluon_gemm_out_dtype(target_dtype)
        x_2d = (x.to(dtype=gemm_dt) if x.dtype != gemm_dt else x).reshape(M, K).contiguous()
        # Quantize FP32 master weights directly to NVFP4 (ZERO .to(bf16) copy or double-quantization!)
        w_2d = weight
        eff_grad = _gluon_grad_or_reentrant_fwd(bool(grad_enabled))
        need_bwd = eff_grad and (x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad))
        save_bwd = bool(grad_enabled) and need_bwd
        # #983-3: the ring must cover every site this op indexes (a `[1, 6]` ring used to pass `numel >= 6`).
        use_ring = bool(use_delayed_amax) and _gluon_ring_ok(amax_ring, max(int(site_x), int(site_w), int(site_dy)), dev=x_2d.device)
        force_exact = not need_bwd
        sr_col = bool(need_bwd) and _gluon_fwd_col_sr(use_bwd_sr)  # #1266 upstream Gen-10 fwd col SR
        is_comp = _gluon_is_tracing_or_compiling()

        with torch.amp.autocast("cuda", enabled=False), _gluon_seed_defer_scope(save_bwd) as seed_pending:
            ctx.seed_pending = seed_pending
            adv_gpu = 0
            fwd_ring_init: torch.Tensor | None = None
            fwd_ring: torch.Tensor | None = amax_ring
            if use_ring:
                assert amax_ring is not None
                if is_comp:
                    if not force_exact:
                        has_gpu_sr = bool(rotate_ring and amax_ring.is_cuda and _gluon_has_up_gpu_sr_seed())
                        ring_h_t = _capture_ring_handle_sm103_v1(amax_ring)
                        fwd_ring_init = _begin_fwd_ring_sm103_v1(amax_ring, bool(rotate_ring), False, ring_h_t)
                        fwd_ring = _clone_work_ring_sm103_v1(fwd_ring_init)
                        adv_gpu = 1 if has_gpu_sr else 0
                    else:
                        fwd_ring = _clone_work_ring_sm103_v1(amax_ring)
                elif rotate_ring and (not force_exact) and (not _gluon_is_checkpoint_recomputing()):
                    adv_gpu = _exec_nvfp4_rotate_ring(amax_ring, _defer_gpu_sr_advance=True)
            else:
                # #1524-4: standalone `gluon_nvfp4_linear(..., amax_ring=None)` must advance GPU SR seed under CG capture!
                adv_gpu = _gluon_maybe_advance_gpu_sr_seed_ringless(x_2d, bool(need_bwd and use_bwd_sr))

            empty = _gluon_empty_sentinel(x_2d.device, gemm_dt)
            hr_x = _so_nv4q.DEFAULT_QKV_HEADROOMS[int(site_x)] if int(site_x) < len(_so_nv4q.DEFAULT_QKV_HEADROOMS) else 1.5
            hr_w = _so_nv4q.DEFAULT_QKV_HEADROOMS[int(site_w)] if int(site_w) < len(_so_nv4q.DEFAULT_QKV_HEADROOMS) else 1.25
            if use_ring:
                assert fwd_ring is not None
                xr, sxr, xc, sxc, sxg = _exec_gluon_nvfp4_quant_delayed(
                    x_2d, empty, fwd_ring, int(site_x), hr_x, 0, bool(use_rht), False, True, 0,
                    True, bool(need_bwd and weight.requires_grad), force_exact, sr_col, False,
                    **({"_compile_adv_gpu_mode": adv_gpu} if adv_gpu else {}),
                )
                wr, swr, wc, swc, swg = _exec_gluon_nvfp4_quant_delayed(
                    w_2d, empty, fwd_ring, int(site_w), hr_w, 0, bool(use_rht), False, True, 0,
                    True, bool(need_bwd and x.requires_grad), force_exact, sr_col, True,
                )
            else:
                xr, sxr, xc, sxc, sxg = _gluon_up_dual_auto_sr(
                    x_2d, empty, 0, bool(use_rht), False, True, bool(need_bwd and weight.requires_grad),
                    use_sr_col=sr_col, is_weight=False,
                    **({"_compile_adv_gpu_mode": adv_gpu} if adv_gpu else {}),
                )
                wr, swr, wc, swc, swg = _gluon_up_dual_auto_sr(w_2d, empty, 0, bool(use_rht), False, True, bool(need_bwd and x.requires_grad), use_sr_col=sr_col, is_weight=True)

            y_pad = _nvfp4_scaled_mm_fast(xr, sxr, sxg, wr.t(), swr, swg, output_dtype=gemm_dt)
            y_2d = y_pad.narrow(0, 0, M) if y_pad.shape[0] != M else y_pad
            if y_2d.dtype != target_dtype:
                y_2d = y_2d.to(dtype=target_dtype)
            if bias is not None:
                y_2d = y_2d + bias.to(dtype=target_dtype)

            if need_bwd:
                if use_ring:
                    assert amax_ring is not None and fwd_ring is not None
                    bwd_ring_snap = (
                        _end_fwd_ring_sm103_v1(fwd_ring_init, fwd_ring)
                        if (is_comp and fwd_ring_init is not None)
                        else _gluon_snapshot_bwd_ring_eager(amax_ring)
                    )
                else:
                    bwd_ring_snap = _gluon_empty_sentinel(x_2d.device, torch.int32)

        if save_bwd:
            _gluon_save_for_bwd(ctx, xc, sxc, sxg, wc, swc, swg, bwd_ring_snap)
            ctx.orig_shape = orig_shape
            ctx.M = M
            ctx.N = N
            ctx.use_ring = use_ring
            ctx.site_dy = int(site_dy)
            ctx.use_rht = bool(use_rht)
            ctx.use_bwd_sr = bool(use_bwd_sr)
            ctx.target_dtype = gemm_dt
            ctx.x_dtype = x.dtype
            ctx.w_dtype = weight.dtype
            ctx.bias_dtype = bias.dtype if bias is not None else None

        return y_2d.view(*orig_shape[:-1], N)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return (None,) * 12
        xc, sxc, sxg, wc, swc, swg, bwd_ring_snap = ctx.saved_tensors
        # #935-5: flush AFTER unpacking saved tensors (that unpack triggers any checkpoint replay).
        _gluon_seed_flush(getattr(ctx, "seed_pending", None))
        M, N, tdt = ctx.M, ctx.N, ctx.target_dtype
        empty = _gluon_empty_sentinel(grad_out.device, tdt)
        dy_2d = (grad_out.to(dtype=tdt) if grad_out.dtype != tdt else grad_out).reshape(M, N).contiguous()
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_db = bool(ctx.needs_input_grad[2]) and ctx.bias_dtype is not None
        is_comp = _gluon_is_tracing_or_compiling()

        hr_dy = _so_nv4q.DEFAULT_QKV_HEADROOMS[ctx.site_dy] if ctx.site_dy < len(_so_nv4q.DEFAULT_QKV_HEADROOMS) else 2.5
        with torch.amp.autocast("cuda", enabled=False):
            bwd_ring_work = _gluon_unpack_bwd_ring_work(bwd_ring_snap, ctx.use_ring, dy_2d.device)
            if need_dx or need_dw:
                if ctx.use_ring:
                    dyr, sdyr, dyc, sdyc, sdyg = _exec_gluon_nvfp4_quant_delayed(
                        dy_2d, empty, bwd_ring_work, ctx.site_dy, hr_dy, 0, ctx.use_rht, ctx.use_bwd_sr, True, 0, need_dx, need_dw, False,
                    )
                    if is_comp:
                        sdyg = _commit_bwd_ring_sm103_v1(sdyg, bwd_ring_snap, bwd_ring_work)
                    else:
                        _gluon_commit_bwd_ring_impl(bwd_ring_snap, bwd_ring_work)
                else:
                    dyr, sdyr, dyc, sdyc, sdyg = _gluon_up_dual_auto_sr(
                        dy_2d, empty, 0, ctx.use_rht, ctx.use_bwd_sr, need_dx, need_dw
                    )
                dx = None
                if need_dx:
                    dx_pad = _nvfp4_scaled_mm_fast(dyr, sdyr, sdyg, wc.t(), swc, swg, output_dtype=tdt)
                    dx = (dx_pad.narrow(0, 0, M) if dx_pad.shape[0] != M else dx_pad).view(ctx.orig_shape).to(ctx.x_dtype)
                dw = _nvfp4_wgrad_scaled_mm_fast(dyc, sdyc, sdyg, xc.t(), sxc, sxg, ctx.w_dtype) if need_dw else None
            else:
                dx = None
                dw = None
            db = (
                (grad_out.reshape(M, N).double().sum(dim=0) if grad_out.dtype == torch.float64 else dy_2d.float().sum(dim=0)).to(dtype=ctx.bias_dtype)
                if need_db
                else None
            )
        return dx, dw, db, None, None, None, None, None, None, None, None, None


_GluonNVFP4LinearFnImpl.__name__ = "_GluonNVFP4LinearFn"


class _GluonNVFP4LinearFn:
    forward = staticmethod(_GluonNVFP4LinearFnImpl.forward)
    backward = staticmethod(_GluonNVFP4LinearFnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if _gluon_has_oob_fake_cuda(*args):
            x, weight, bias, *_rest = args
            return gluon_nvfp4_linear(x, weight, bias)
        with (torch.no_grad() if _gluon_has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _GluonNVFP4LinearFnImpl.apply(*args)


class _GluonBHLDOutProjNVFP4FnImpl(torch.autograd.Function):
    """Fused `FA3D` `BHLD/BLHD_T -> BLC` `wo` NVFP4 using Gluon `40 KiB` TMA for `wo` & `do`."""

    @staticmethod
    def forward(
        ctx,
        attn_out: torch.Tensor,
        wo_weight: torch.Tensor,
        amax_ring: torch.Tensor | None,
        use_rht: bool,
        use_bwd_sr: bool,
        use_delayed_amax: bool,
        rotate_ring: bool,
        grad_enabled: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        B, H, L, Dh = attn_out.shape
        D = H * Dh
        M = B * L
        target_dtype = _gluon_resolve_cuda_compute_dtype(attn_out)
        gemm_dt = _gluon_gemm_out_dtype(target_dtype)
        a_in = _gluon_materialize_neg_conj(attn_out.to(dtype=gemm_dt) if attn_out.dtype != gemm_dt else attn_out)
        # Quantize FP32 master weights directly to NVFP4 (ZERO .to(bf16) copy or double-quantization!)
        w_2d = wo_weight
        eff_grad = _gluon_grad_or_reentrant_fwd(bool(grad_enabled))
        need_bwd = eff_grad and (attn_out.requires_grad or wo_weight.requires_grad)
        save_bwd = bool(grad_enabled) and need_bwd
        use_ring = bool(use_delayed_amax) and _gluon_ring_ok(amax_ring, _so_nv4q.NVFP4_QKV_RING_NUM_SITES - 1, dev=a_in.device)
        force_exact = not need_bwd
        sr_col = bool(need_bwd) and _gluon_fwd_col_sr(use_bwd_sr)  # #1266 upstream Gen-10 fwd col SR
        sck = _gluon_up_sr_col_kw(sr_col)
        is_comp = _gluon_is_tracing_or_compiling()

        with torch.amp.autocast("cuda", enabled=False), _gluon_seed_defer_scope(save_bwd) as seed_pending:
            ctx.seed_pending = seed_pending
            adv_gpu = 0
            fwd_ring_init: torch.Tensor | None = None
            fwd_ring: torch.Tensor | None = amax_ring
            if use_ring:
                assert amax_ring is not None
                if is_comp:
                    if not force_exact:
                        has_gpu_sr = bool(rotate_ring and amax_ring.is_cuda and _gluon_has_up_gpu_sr_seed())
                        ring_h_t = _capture_ring_handle_sm103_v1(amax_ring)
                        fwd_ring_init = _begin_fwd_ring_sm103_v1(amax_ring, bool(rotate_ring), False, ring_h_t)
                        fwd_ring = _clone_work_ring_sm103_v1(fwd_ring_init)
                        adv_gpu = 1 if has_gpu_sr else 0
                    else:
                        fwd_ring = _clone_work_ring_sm103_v1(amax_ring)
                elif rotate_ring and (not force_exact) and (not _gluon_is_checkpoint_recomputing()):
                    adv_gpu = _exec_nvfp4_rotate_ring(amax_ring, _defer_gpu_sr_advance=True)
            else:
                adv_gpu = _gluon_maybe_advance_gpu_sr_seed_ringless(a_in, bool(need_bwd and use_bwd_sr))

            empty = _gluon_empty_sentinel(a_in.device, gemm_dt)
            # If attn_out is already contiguous BLHD_T (S15b output!), `.transpose(1, 2).reshape(M, D)` is ZERO-COPY -> use 40 KiB Gluon TMA!
            a_blhd_view = a_in.transpose(1, 2)
            if a_blhd_view.is_contiguous() or is_comp or (sr_col and bool(_gluon_active_ckpt_stack())):
                a_2d = a_blhd_view.reshape(M, D) if a_blhd_view.is_contiguous() else a_blhd_view.contiguous().reshape(M, D)
                if use_ring:
                    assert fwd_ring is not None
                    ar, sar, ac, sac, sag = _exec_gluon_nvfp4_quant_delayed(
                        a_2d, empty, fwd_ring, _so_nv4q.QKV_SITE_O_IN, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_O_IN],
                        0, bool(use_rht), False, True, 0, True, bool(need_bwd and wo_weight.requires_grad), force_exact, sr_col, False,
                        **({"_compile_adv_gpu_mode": adv_gpu} if adv_gpu else {}),
                    )
                else:
                    ar, sar, ac, sac, sag = _gluon_up_dual_auto_sr(
                        a_2d, empty, 0, bool(use_rht), False, True, bool(need_bwd and wo_weight.requires_grad),
                        use_sr_col=sr_col, is_weight=False,
                        **({"_compile_adv_gpu_mode": adv_gpu} if adv_gpu else {}),
                    )
            else:
                ar, sar, ac, sac, sag = _so_nv4q._exec_nvfp4_bhld_quant_delayed(
                    a_in, fwd_ring if use_ring else _so_nv4q.create_nvfp4_qkv_amax_ring(a_in.device),  # type: ignore[arg-type]
                    _so_nv4q.QKV_SITE_O_IN, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_O_IN],
                    bool(use_rht), True, bool(need_bwd and wo_weight.requires_grad), (not use_ring) or force_exact,
                    **sck,
                )

            if use_ring:
                assert fwd_ring is not None
                wr, swr, wc, swc, swg = _exec_gluon_nvfp4_quant_delayed(
                    w_2d, empty, fwd_ring, _so_nv4q.QKV_SITE_WO, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WO],
                    0, bool(use_rht), False, True, 0, True, bool(need_bwd and attn_out.requires_grad), force_exact, sr_col, True,
                )
            else:
                wr, swr, wc, swc, swg = _gluon_up_dual_auto_sr(
                    w_2d, empty, 0, bool(use_rht), False, True, bool(need_bwd and attn_out.requires_grad), use_sr_col=sr_col, is_weight=True,
                )

            y_pad = _nvfp4_scaled_mm_fast(ar, sar, sag, wr.t(), swr, swg, output_dtype=gemm_dt)
            y_2d = y_pad.narrow(0, 0, M) if y_pad.shape[0] != M else y_pad
            if y_2d.dtype != target_dtype:
                y_2d = y_2d.to(dtype=target_dtype)

            if need_bwd:
                if use_ring:
                    assert amax_ring is not None and fwd_ring is not None
                    bwd_ring_snap = (
                        _end_fwd_ring_sm103_v1(fwd_ring_init, fwd_ring)
                        if (is_comp and fwd_ring_init is not None)
                        else _gluon_snapshot_bwd_ring_eager(amax_ring)
                    )
                else:
                    bwd_ring_snap = _gluon_empty_sentinel(a_in.device, torch.int32)

        if save_bwd:
            _gluon_save_for_bwd(ctx, ac, sac, sag, wc, swc, swg, bwd_ring_snap)
            ctx.B, ctx.H, ctx.L, ctx.Dh = B, H, L, Dh
            ctx.M, ctx.N = M, wo_weight.shape[0]
            ctx.use_ring = use_ring
            ctx.use_rht = bool(use_rht)
            ctx.use_bwd_sr = bool(use_bwd_sr)
            ctx.target_dtype = gemm_dt
            ctx.a_dtype = attn_out.dtype
            ctx.w_dtype = wo_weight.dtype

        return y_2d.view(B, L, wo_weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return (None,) * 8
        ac, sac, sag, wc, swc, swg, bwd_ring_snap = ctx.saved_tensors
        # #935-5: flush AFTER unpacking saved tensors (that unpack triggers any checkpoint replay).
        _gluon_seed_flush(getattr(ctx, "seed_pending", None))
        M, N, tdt = ctx.M, ctx.N, ctx.target_dtype
        empty = _gluon_empty_sentinel(grad_out.device, tdt)
        dy_2d = (grad_out.to(dtype=tdt) if grad_out.dtype != tdt else grad_out).reshape(M, N).contiguous()
        need_da = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        is_comp = _gluon_is_tracing_or_compiling()

        with torch.amp.autocast("cuda", enabled=False):
            bwd_ring_work = _gluon_unpack_bwd_ring_work(bwd_ring_snap, ctx.use_ring, dy_2d.device)
            if need_da or need_dw:
                if ctx.use_ring:
                    dyr, sdyr, dyc, sdyc, sdyg = _exec_gluon_nvfp4_quant_delayed(
                        dy_2d, empty, bwd_ring_work, _so_nv4q.QKV_SITE_DO, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_DO],
                        0, ctx.use_rht, ctx.use_bwd_sr, True, 0, need_da, need_dw, False,
                    )
                    if is_comp:
                        sdyg = _commit_bwd_ring_sm103_v1(sdyg, bwd_ring_snap, bwd_ring_work)
                    else:
                        _gluon_commit_bwd_ring_impl(bwd_ring_snap, bwd_ring_work)
                else:
                    dyr, sdyr, dyc, sdyc, sdyg = _gluon_up_dual_auto_sr(
                        dy_2d, empty, 0, ctx.use_rht, ctx.use_bwd_sr, need_da, need_dw
                    )
                da = None
                if need_da:
                    da_pad = _nvfp4_scaled_mm_fast(dyr, sdyr, sdyg, wc.t(), swc, swg, output_dtype=tdt)
                    da_2d = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad
                    # Return zero-copy BLHD_T strided view [B, H, L, Dh] (consumed directly by S15b strided dO quant!)
                    da = da_2d.view(ctx.B, ctx.L, ctx.H, ctx.Dh).transpose(1, 2).to(ctx.a_dtype)
                dw = _nvfp4_wgrad_scaled_mm_fast(dyc, sdyc, sdyg, ac.t(), sac, sag, ctx.w_dtype) if need_dw else None
            else:
                da = None
                dw = None
        return da, dw, None, None, None, None, None, None


_GluonBHLDOutProjNVFP4FnImpl.__name__ = "_GluonBHLDOutProjNVFP4Fn"


class _GluonBHLDOutProjNVFP4Fn:
    forward = staticmethod(_GluonBHLDOutProjNVFP4FnImpl.forward)
    backward = staticmethod(_GluonBHLDOutProjNVFP4FnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if _gluon_has_oob_fake_cuda(*args):
            attn_out, wo_weight, *_rest = args
            return gluon_bhld_out_proj_nvfp4(attn_out, wo_weight)
        with (torch.no_grad() if _gluon_has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _GluonBHLDOutProjNVFP4FnImpl.apply(*args)


def _gluon_fake_add_rmsnorm_relu2_mlp(
    x_base: torch.Tensor,
    mix_delta: torch.Tensor,
    norm_w: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _gluon_has_oob_initialized_cuda_fake(x_base, mix_delta, norm_w, w1, w2):
        sum_dt, target_dt = _gluon_resolve_sum_and_out_dtypes(x_base, mix_delta, True)
        ge = torch.is_grad_enabled()
        want_xs = bool(ge and (x_base.requires_grad or mix_delta.requires_grad))
        want_y = bool(want_xs or (ge and (norm_w.requires_grad or w1.requires_grad or w2.requires_grad)))
        sh = tuple(x_base.shape)
        return (
            _gluon_make_oob_fake_out(sh, x_base.device, sum_dt, want_xs, x_base),
            _gluon_make_oob_fake_out(sh, x_base.device, target_dt, want_y, x_base),
        )
    with _gluon_fake_mode_ctx(x_base, mix_delta, norm_w, w1, w2):
        xb = _gluon_clone_if_inf(x_base)
        md = _gluon_clone_if_inf(mix_delta)
        nw = _gluon_clone_if_inf(norm_w)
        w1c = _gluon_clone_if_inf(w1)
        w2c = _gluon_clone_if_inf(w2)
        sum_dt, target_dt = _gluon_resolve_sum_and_out_dtypes(xb, md, True)
        x_sum = xb.to(dtype=sum_dt) + md.to(dtype=sum_dt)
        acc_dt = torch.float64 if sum_dt == torch.float64 else torch.float32
        _, xh, _ = _gluon_f64_rmsnorm_stats_and_scaled(x_sum.to(dtype=torch.float64), float(eps))
        xh = xh.to(dtype=acc_dt)
        h_n = xh * nw.to(dtype=acc_dt)
        h = F.relu(F.linear(h_n, w1c.to(dtype=acc_dt))).square()
        y = F.linear(h, w2c.to(dtype=acc_dt)).to(dtype=target_dt)
        return x_sum, y


def _gluon_fake_shared_qkv(
    x_in: torch.Tensor,
    res_in: torch.Tensor | None,
    norm_w: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    eps: float,
    return_y: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _gluon_has_oob_initialized_cuda_fake(x_in, res_in, norm_w, wq, wk, wv):
        has_res = res_in is not None
        sum_dt, target_dt = _gluon_resolve_sum_and_out_dtypes(x_in, res_in, has_res)
        ge = torch.is_grad_enabled()
        want_xs = bool(ge and (x_in.requires_grad or (has_res and res_in is not None and res_in.requires_grad)))
        want_yn = bool(want_xs or (ge and norm_w.requires_grad))
        pre = tuple(x_in.shape[:-1])
        x_ret = (
            _gluon_make_oob_fake_out(tuple(x_in.shape), x_in.device, sum_dt, want_xs, x_in)
            if has_res
            else _gluon_make_oob_fake_out((0,), x_in.device, sum_dt, False, x_in)
        )
        y_ret = (
            _gluon_make_oob_fake_out(tuple(x_in.shape), x_in.device, target_dt, want_yn, x_in)
            if return_y
            else _gluon_make_oob_fake_out((0,), x_in.device, target_dt, False, x_in)
        )
        q = _gluon_make_oob_fake_out((*pre, int(wq.shape[0])), x_in.device, target_dt, bool(want_yn or (ge and wq.requires_grad)), x_in)
        k = _gluon_make_oob_fake_out((*pre, int(wk.shape[0])), x_in.device, target_dt, bool(want_yn or (ge and wk.requires_grad)), x_in)
        v = _gluon_make_oob_fake_out((*pre, int(wv.shape[0])), x_in.device, target_dt, bool(want_yn or (ge and wv.requires_grad)), x_in)
        return x_ret, y_ret, q, k, v
    with _gluon_fake_mode_ctx(x_in, res_in, norm_w, wq, wk, wv):
        xi = _gluon_clone_if_inf(x_in)
        ri = _gluon_clone_if_inf(res_in) if res_in is not None else None
        nw = _gluon_clone_if_inf(norm_w)
        wqc, wkc, wvc = _gluon_clone_if_inf(wq), _gluon_clone_if_inf(wk), _gluon_clone_if_inf(wv)
        has_res = ri is not None
        sum_dt, target_dt = _gluon_resolve_sum_and_out_dtypes(xi, ri, has_res)
        x_sum = (xi.to(dtype=sum_dt) + ri.to(dtype=sum_dt)) if (has_res and ri is not None) else xi
        acc_dt = torch.float64 if sum_dt == torch.float64 else torch.float32
        _, xh, _ = _gluon_f64_rmsnorm_stats_and_scaled(x_sum.to(dtype=torch.float64), float(eps))
        xh = xh.to(dtype=acc_dt)
        y_f = xh * nw.to(dtype=acc_dt)
        q = F.linear(y_f, wqc.to(dtype=acc_dt)).to(dtype=target_dt)
        k = F.linear(y_f, wkc.to(dtype=acc_dt)).to(dtype=target_dt)
        v = F.linear(y_f, wvc.to(dtype=acc_dt)).to(dtype=target_dt)
        x_ret = x_sum if has_res else xi.new_empty((0,), dtype=sum_dt)
        y_ret = y_f.to(dtype=target_dt) if return_y else xi.new_empty((0,), dtype=target_dt)
        return x_ret, y_ret, q, k, v


def gluon_add_rmsnorm_nvfp4_relu2_mlp(
    x_base: torch.Tensor,
    mix_delta: torch.Tensor,
    norm_w: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    amax_ring: torch.Tensor | None = None,
    eps: float = 1e-6,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _gluon_has_oob_fake_cuda(x_base, mix_delta, norm_w, w1, w2, amax_ring):
        return _gluon_fake_add_rmsnorm_relu2_mlp(x_base, mix_delta, norm_w, w1, w2, float(eps))
    return _GluonAddRMSNormNVFP4ReLU2MLPFn.apply(
        x_base, mix_delta, norm_w, w1, w2, amax_ring, float(eps),
        bool(use_rht), bool(use_bwd_sr), bool(torch.is_grad_enabled()),
    )


def gluon_add_rmsnorm_shared_qkv_nvfp4(
    x_in: torch.Tensor,
    res_in: torch.Tensor | None,
    norm_w: torch.Tensor,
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
    use_packed_fwd: bool = False,
):
    if _gluon_has_oob_fake_cuda(x_in, res_in, norm_w, wq, wk, wv, amax_ring):
        x_s, y_r, q, k, v = _gluon_fake_shared_qkv(x_in, res_in, norm_w, wq, wk, wv, float(eps), bool(return_y))
        return (x_s if res_in is not None else x_in), (y_r if return_y else None), q, k, v
    x_sum, y_ret, q, k, v = _GluonSharedQKVNVFP4Fn.apply(
        x_in, res_in, norm_w, wq, wk, wv, amax_ring, float(eps),
        bool(return_y), bool(use_rht), bool(use_bwd_sr), bool(use_delayed_amax), bool(use_packed_fwd),
        bool(torch.is_grad_enabled()),
    )
    return (x_sum if res_in is not None else x_in), (y_ret if return_y else None), q, k, v


def gluon_nvfp4_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    amax_ring: torch.Tensor | None = None,
    site_x: int = _so_nv4q.QKV_SITE_O_IN,
    site_w: int = _so_nv4q.QKV_SITE_WO,
    site_dy: int = _so_nv4q.QKV_SITE_DO,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_delayed_amax: bool = True,
    rotate_ring: bool = False,
) -> torch.Tensor:
    if _gluon_has_oob_fake_cuda(x, weight, bias, amax_ring):
        target_dt = _gluon_resolve_cuda_compute_dtype(x)
        if _gluon_has_oob_initialized_cuda_fake(x, weight, bias, amax_ring):
            want_g = bool(torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)))
            return _gluon_make_oob_fake_out((*x.shape[:-1], int(weight.shape[0])), x.device, target_dt, want_g, x)
        with _gluon_fake_mode_ctx(x, weight, bias):
            xc, wc = _gluon_clone_if_inf(x), _gluon_clone_if_inf(weight)
            acc_dt = torch.float64 if target_dt == torch.float64 else torch.float32
            b_f = _gluon_clone_if_inf(bias).to(dtype=acc_dt) if bias is not None else None
            return F.linear(xc.to(dtype=acc_dt), wc.to(dtype=acc_dt), b_f).to(dtype=target_dt)
    return _GluonNVFP4LinearFn.apply(
        x, weight, bias, amax_ring, int(site_x), int(site_w), int(site_dy),
        bool(use_rht), bool(use_bwd_sr), bool(use_delayed_amax), bool(rotate_ring), bool(torch.is_grad_enabled()),
    )


def gluon_bhld_out_proj_nvfp4(
    attn_out: torch.Tensor,
    wo_weight: torch.Tensor,
    *,
    amax_ring: torch.Tensor | None = None,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_delayed_amax: bool = True,
    rotate_ring: bool = False,
) -> torch.Tensor:
    if _gluon_has_oob_fake_cuda(attn_out, wo_weight, amax_ring):
        B, H, L, Dh = attn_out.shape
        target_dt = _gluon_resolve_cuda_compute_dtype(attn_out)
        if _gluon_has_oob_initialized_cuda_fake(attn_out, wo_weight, amax_ring):
            want_g = bool(torch.is_grad_enabled() and (attn_out.requires_grad or wo_weight.requires_grad))
            return _gluon_make_oob_fake_out((int(B), int(L), int(wo_weight.shape[0])), attn_out.device, target_dt, want_g, attn_out)
        with _gluon_fake_mode_ctx(attn_out, wo_weight):
            ac, wc = _gluon_clone_if_inf(attn_out), _gluon_clone_if_inf(wo_weight)
            acc_dt = torch.float64 if target_dt == torch.float64 else torch.float32
            a_flat = ac.transpose(1, 2).reshape(B, L, H * Dh)
            return F.linear(a_flat.to(dtype=acc_dt), wc.to(dtype=acc_dt)).to(dtype=target_dt)
    return _GluonBHLDOutProjNVFP4Fn.apply(
        attn_out, wo_weight, amax_ring, bool(use_rht), bool(use_bwd_sr),
        bool(use_delayed_amax), bool(rotate_ring), bool(torch.is_grad_enabled()),
    )


# =============================================================================
# 5. Clean, Idempotent, Composable Trunk Patcher (`patch_trunk_gluon_sm103` / `unpatch_trunk_gluon_sm103`)
# =============================================================================

_SO_RMSNORM_CLS: Any = getattr(sys.modules.get("second_opt.vos.models"), "RMSNorm", None)
_SO_VOSMLP_CLS: Any = getattr(sys.modules.get("second_opt.vos.models"), "VOSMLP", None)
_SO_FP8LINEAR_CLS: Any = getattr(sys.modules.get("second_opt.vos.fp8_linear"), "FP8Linear", None)
if _SO_RMSNORM_CLS is None or _SO_VOSMLP_CLS is None:
    from second_opt.vos.models import RMSNorm as _SO_RMSNORM_CLS, VOSMLP as _SO_VOSMLP_CLS  # type: ignore[no-redef]
if _SO_FP8LINEAR_CLS is None:
    from second_opt.vos.fp8_linear import FP8Linear as _SO_FP8LINEAR_CLS  # type: ignore[no-redef]


def _gluon_has_global_module_hooks() -> bool:
    """True iff any PyTorch global module forward/backward hook is registered (#1694-6)."""
    m = nn.modules.module
    return bool(
        getattr(m, "_global_forward_pre_hooks", None)
        or getattr(m, "_global_forward_hooks", None)
        or getattr(m, "_global_backward_pre_hooks", None)
        or getattr(m, "_global_backward_hooks", None)
    )


def _gluon_linear_expected_cls(lin: Any) -> Any:
    if isinstance(lin, _SO_FP8LINEAR_CLS):
        return _SO_FP8LINEAR_CLS
    if isinstance(lin, nn.Linear):
        return nn.Linear
    return _SO_FP8LINEAR_CLS


def _gluon_has_custom_method(mod: Any, method_name: str, expected_cls: Any) -> bool:
    """True iff `mod` overrides `method_name` via subclass or foreign instance `__dict__` entry (ignoring stacked
    `gb300_speedup_lab` `_GluonBoundMethod`/`_Gen9BoundMethod`/`_W13BoundMethod` wrappers, #1694-6)."""
    if mod is None:
        return True
    cls_fn = getattr(expected_cls, method_name, None) if expected_cls is not None else None
    if cls_fn is not None and getattr(type(mod), method_name, None) is not cls_fn:
        return True
    d = getattr(mod, "__dict__", {})
    if method_name not in d:
        return False
    cur: Any = d[method_name]
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        cname = type(cur).__name__
        if cname == "_W13BoundMethod":
            if bool(getattr(cur, "_had_instance_attr", False)):
                cur = getattr(cur, "_orig_fn", None)
                continue
            return False
        if cname == "_Gen9BoundMethod" and hasattr(cur, "orig_callable"):
            cur = cur.orig_callable
            continue
        if cname == "_Gen9OrigMethodRef" and getattr(cur, "name", "") == method_name:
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
            _slot_by_fn = {
                "_gen9_fp8_linear_forward": "_orig_gen9_fp8_linear_forward",
                "_gen9_apply_norm2_mlp_pair": "_orig_gen9_apply_norm2_mlp_pair",
                "_gen9_run_norm1_qkv_pending": "_orig_gen9_run_norm1_qkv_pending",
                "_gen9_make_q1_wo_fn": "_orig_gen9_make_q1_wo_fn",
                "_gen9_make_q1_bhld_wo_fn": "_orig_gen9_make_q1_bhld_wo_fn",
                "_gen9_vosmlp_forward": "_orig_gen9_vosmlp_forward",
                "_w13_fp8_linear_forward": "_orig_w13_fp8_linear_forward",
                "_w13_apply_norm2_mlp_pair": "_orig_w13_apply_norm2_mlp_pair",
                "_w13_run_norm1_qkv_pending": "_orig_w13_run_norm1_qkv_pending",
                "_w13_make_q1_wo_fn": "_orig_w13_make_q1_wo_fn",
                "_w13_make_q1_bhld_wo_fn": "_orig_w13_make_q1_bhld_wo_fn",
                "_w13_vosmlp_forward": "_orig_w13_vosmlp_forward",
            }
            orig_slot = _slot_by_fn.get(fname)
            if orig_slot is not None and orig_slot in d:
                cur = d[orig_slot]
                continue
        break
    if cur is None:
        return False
    if cls_fn is not None and getattr(cur, "__self__", None) is mod and getattr(cur, "__func__", None) is cls_fn:
        return False
    return True


def _gluon_can_fuse_norm2_mlp(norm2: nn.Module, mlp: nn.Module, x_base: torch.Tensor) -> bool:
    """Full eligibility check including global hooks & custom `forward`/`add_norm` overrides (#1694-6)."""
    if _gluon_has_global_module_hooks():
        return False
    if _gluon_has_custom_method(norm2, "forward", _SO_RMSNORM_CLS) or _gluon_has_custom_method(norm2, "add_norm", _SO_RMSNORM_CLS):
        return False
    if _gluon_has_custom_method(mlp, "forward", _SO_VOSMLP_CLS):
        return False
    w1 = getattr(mlp, "w1", None)
    w2 = getattr(mlp, "w2", None)
    if _gluon_has_custom_method(w1, "forward", _gluon_linear_expected_cls(w1)) or _gluon_has_custom_method(
        w2, "forward", _gluon_linear_expected_cls(w2)
    ):
        return False
    return bool(_so_nv4m.can_use_fused_add_rmsnorm_nvfp4_mlp(norm2, mlp, x_base))


_GLUON_GEN9_WO_SKIP_CACHE: dict[int, bool] = {}


def _gluon_gen9_allows_wo_on_skip_kinds() -> bool:
    g9_mod = (sys.modules.get("second_opt.vos.sm103_speedups.gen9_q1_v2_mxfp8_fast") or sys.modules.get("gb300_speedup_lab.fp8_trunk.gen9_q1_v2_mxfp8_fast"))
    g9_can = getattr(g9_mod, "_gen9_block_can_use_nvfp4_qkv", None) if g9_mod is not None else None
    if not callable(g9_can):
        return False
    cid = id(g9_can)
    res = _GLUON_GEN9_WO_SKIP_CACHE.get(cid)
    if res is None:
        try:
            res = "require_qkv and skip_kinds" in inspect.getsource(g9_can)
        except Exception:
            res = False
        _GLUON_GEN9_WO_SKIP_CACHE[cid] = res
    return res


def _gluon_block_can_use_nvfp4_qkv(blk: VOSHybridBlock, x_ref: torch.Tensor, M: int, *, require_qkv: bool) -> bool:
    if _gluon_has_global_module_hooks():
        return False
    skip_kinds = getattr(blk, "_gen9_nvfp4_qkv_skip_kinds", ())
    if skip_kinds and getattr(blk, "kind", "") in skip_kinds:
        if require_qkv or (not bool(getattr(blk, "_gen9_q1_v2_patched", False))) or (not _gluon_gen9_allows_wo_on_skip_kinds()):
            return False
    mixer = getattr(blk, "mixer", None)
    if require_qkv:
        norm1 = getattr(blk, "norm1", None)
        if _gluon_has_custom_method(norm1, "forward", _SO_RMSNORM_CLS) or _gluon_has_custom_method(norm1, "add_norm", _SO_RMSNORM_CLS):
            return False
        for role in ("wq", "wk", "wv"):
            lin = getattr(mixer, role, None)
            if _gluon_has_custom_method(lin, "forward", _gluon_linear_expected_cls(lin)):
                return False
    else:
        wo = getattr(mixer, "wo", None)
        if _gluon_has_custom_method(wo, "forward", _gluon_linear_expected_cls(wo)):
            return False
    return _so_nv4q.can_use_nvfp4_qkv(blk, x_ref, M, require_qkv=require_qkv)


def _gluon_norm2_mlp_force_unfused(norm2: nn.Module, mlp: nn.Module) -> bool:
    if _gluon_has_global_module_hooks() or _so_nv4m.has_module_hooks(norm2) or _so_nv4m.has_module_hooks(mlp):
        return True
    if _gluon_has_custom_method(norm2, "forward", _SO_RMSNORM_CLS) or _gluon_has_custom_method(norm2, "add_norm", _SO_RMSNORM_CLS):
        return True
    if not isinstance(mlp, _SO_VOSMLP_CLS):
        return False
    if _gluon_has_custom_method(mlp, "forward", _SO_VOSMLP_CLS):
        return True
    for wn in ("w1", "w2"):
        wm = getattr(mlp, wn, None)
        if wm is not None and (_so_nv4m.has_module_hooks(wm) or _gluon_has_custom_method(wm, "forward", _gluon_linear_expected_cls(wm))):
            return True
    return False


def _gluon_run_unfused_norm2_mlp(self: VOSHybridBlock, x_base: torch.Tensor, mix_delta: torch.Tensor, dp: float) -> tuple[torch.Tensor, torch.Tensor]:
    from second_opt.vos.models import _drop_path

    if _gluon_has_global_module_hooks() or _so_nv4m.has_module_hooks(self.norm2) or _gluon_has_custom_method(self.norm2, "forward", _SO_RMSNORM_CLS):
        x_sum = x_base + mix_delta
        h2 = self.norm2(x_sum)
    else:
        x_sum, h2 = self.norm2.add_norm(x_base, mix_delta)
    return x_sum, _drop_path(self.mlp(h2), dp, self.training)


def _gluon_clone_ring_for_replica(ring: Any) -> Any:
    if not isinstance(ring, torch.Tensor):
        return ring
    with torch.inference_mode(False), torch.no_grad():
        cloned = ring.detach().clone()
        _gluon_copy_seeded_mask_between_rings(ring, cloned)
        return cloned


def _gluon_register_dp_replica_mod(rep: Any) -> None:
    if not isinstance(rep, nn.Module):
        return
    rid = id(rep)

    def _evict(_r: Any, _rid: int = rid) -> None:
        _GLUON_DP_REPLICA_MODS.pop(_rid, None)

    _GLUON_DP_REPLICA_MODS[rid] = weakref.ref(rep, _evict)


def _gluon_is_dp_replica_module(mod: Any) -> bool:
    if mod is None:
        return False
    if bool(getattr(mod, "_is_replica", False)) or hasattr(mod, "_former_parameters") or (id(mod) in _GLUON_DP_REPLICA_MODS):
        return True
    raw = _gluon_unwrap_model_root(mod)
    if raw is not mod and raw is not None:
        return bool(getattr(raw, "_is_replica", False)) or hasattr(raw, "_former_parameters") or (id(raw) in _GLUON_DP_REPLICA_MODS)
    return False


def _gluon_isolate_dp_mod_rings(mod: Any, ring_names: tuple[str, ...]) -> None:
    if mod is None or (not _gluon_is_dp_replica_module(mod)):
        return
    raw_mod = _gluon_unwrap_model_root(mod)
    if raw_mod is None or not isinstance(raw_mod, nn.Module):
        return
    if raw_mod.__dict__.get("_gluon_dp_ring_owner_id") == id(raw_mod):
        return
    bufs = raw_mod.__dict__.get("_buffers")
    if isinstance(bufs, dict):
        for rname in ring_names:
            r = bufs.get(rname, None)
            if isinstance(r, torch.Tensor):
                bufs[rname] = _gluon_clone_ring_for_replica(r)
    raw_mod.__dict__["_gluon_dp_ring_owner_id"] = id(raw_mod)


def _gluon_ensure_dp_replica_rings(blk: Any) -> None:
    """Isolate `amax_ring` buffers on `DataParallel` replicas AFTER PyTorch `replicate()`'s broadcast overwrite (#1825-4c, #1828-2b, #1831-3a, #1880-3)."""
    if blk is None:
        return
    raw_blk = _gluon_unwrap_model_root(blk)
    _gluon_isolate_dp_mod_rings(raw_blk, ("_nvfp4_qkv_amax_ring", "_w13_qkv_amax_ring"))
    _gluon_isolate_dp_mod_rings(getattr(raw_blk, "mlp", None), ("_nvfp4_amax_ring", "_w13_mlp_amax_ring"))
    _gluon_isolate_dp_mod_rings(getattr(raw_blk, "mixer", None), ("_s15_fp8_sdpa_amax_ring",))


def _gluon_apply_norm2_mlp_pair(
    self: VOSHybridBlock,
    x_base: torch.Tensor,
    mix_delta: torch.Tensor,
    dp: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from second_opt.vos.models import _drop_path

    _gluon_ensure_dp_replica_rings(self)
    if (
        getattr(self, "_gluon_nvfp4_enabled", True)
        and (not _gluon_has_custom_method(self, "_apply_norm2_mlp_pair", VOSHybridBlock))
        and is_gluon_sm103_available(x_base.device if x_base.is_cuda else None)
        and _gluon_can_fuse_norm2_mlp(self.norm2, self.mlp, x_base)
        and not bool(getattr(self.mlp, "_nvfp4_use_gluon_fwd", False))
        and not bool(getattr(self.mlp, "_nvfp4_save_hpre_fp8", False))
    ):
        amax_ring = getattr(self.mlp, "_nvfp4_amax_ring", None)
        x_sum, mlp_out = gluon_add_rmsnorm_nvfp4_relu2_mlp(
            x_base, mix_delta, self.norm2.weight, self.mlp.w1.weight, self.mlp.w2.weight,
            amax_ring=amax_ring, eps=float(self.norm2.eps),
            use_rht=bool(getattr(self.mlp, "_nvfp4_use_rht", True)),
            use_bwd_sr=bool(getattr(self.mlp, "_nvfp4_use_bwd_sr", True)),
        )
        return x_sum, _drop_path(mlp_out, dp, self.training)

    if (
        getattr(self, "_gluon_nvfp4_enabled", True)
        and _gluon_norm2_mlp_force_unfused(self.norm2, self.mlp)
        and (not _gluon_has_custom_method(self, "_apply_norm2_mlp_pair", VOSHybridBlock))
    ):
        return _gluon_run_unfused_norm2_mlp(self, x_base, mix_delta, dp)
    return _gluon_call_prev(self, "_gluon_bm_apply_norm2_mlp_pair", "_orig_gluon_apply_norm2_mlp_pair", x_base, mix_delta, dp)


def _gluon_run_norm1_qkv_pending(
    self: VOSHybridBlock,
    x_base: torch.Tensor,
    pending_res: torch.Tensor | None,
    *,
    thw: tuple[int, int, int] | None,
    n_prefix_tokens: int,
    return_y: bool,
    attn_mask: torch.Tensor | None = None,
    salience_map: torch.Tensor | None = None,
):
    _gluon_ensure_dp_replica_rings(self)
    if (
        self.kind == "A"
        and salience_map is not None
        and getattr(self, "_fa_accepts_salience", False)
        and (
            not hasattr(self, "_can_run_asym_topk_salience")
            or self._can_run_asym_topk_salience(thw, n_prefix_tokens, attn_mask, salience_map)
        )
    ):
        return _gluon_call_prev(
            self, "_gluon_bm_run_norm1_qkv_pending", "_orig_gluon_run_norm1_qkv_pending",
            x_base, pending_res, thw=thw, n_prefix_tokens=n_prefix_tokens,
            return_y=return_y, attn_mask=attn_mask, salience_map=salience_map,
        )
    is_asym_attn = (
        self.kind == "A"
        and thw is not None
        and _so_nv4q.can_use_l2_rmsnorm_asym_qkv(
            self.norm1, self.mixer, x_base, thw=thw, n_prefix_tokens=n_prefix_tokens, attn_mask=attn_mask
        )
    )
    if (
        getattr(self, "_gluon_nvfp4_enabled", True)
        and (not is_asym_attn)
        and is_gluon_sm103_available(x_base.device if x_base.is_cuda else None)
    ):
        M = int(x_base.numel() // max(int(x_base.shape[-1]), 1))
        if _so_nv4q.can_use_l2_rmsnorm_qkv(self.norm1, self.mixer, x_base, thw=thw) and _gluon_block_can_use_nvfp4_qkv(
            self, x_base, M, require_qkv=True
        ):
            use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
            use_packed_fwd = bool(getattr(self, "_gen9_use_packed_shared_qkv_fwd", False))
            ring = getattr(self, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
            self._nvfp4_qkv_ring_rotated_this_step = bool(use_delayed and ring is not None)
            x_sum, h_opt, q, k, v = gluon_add_rmsnorm_shared_qkv_nvfp4(
                x_base, pending_res, self.norm1.weight,
                self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                amax_ring=ring, eps=float(self.norm1.eps), return_y=return_y,
                use_rht=bool(getattr(self, "_nvfp4_qkv_use_rht", True)),
                use_bwd_sr=bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True)),
                use_delayed_amax=use_delayed,
                use_packed_fwd=use_packed_fwd,
            )
            return x_sum, h_opt, q, k, v, False

    extra_kw = {"salience_map": salience_map} if salience_map is not None else {}
    return _gluon_call_prev(
        self, "_gluon_bm_run_norm1_qkv_pending", "_orig_gluon_run_norm1_qkv_pending",
        x_base, pending_res, thw=thw, n_prefix_tokens=n_prefix_tokens, return_y=return_y, attn_mask=attn_mask,
        **extra_kw,
    )


def _gluon_make_q1_wo_fn(self: VOSHybridBlock, x_ref: torch.Tensor, M: int) -> Any:
    _gluon_ensure_dp_replica_rings(self)
    if not _gluon_block_can_use_nvfp4_qkv(self, x_ref, M, require_qkv=False):
        return None
    if getattr(self, "_gluon_nvfp4_enabled", True) and is_gluon_sm103_available(x_ref.device if x_ref.is_cuda else None):
        wo = getattr(self.mixer, "wo", None)
        if wo is not None and wo.bias is None:
            use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
            ring = getattr(self, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
            use_rht = bool(getattr(self, "_nvfp4_qkv_use_rht", True))
            use_sr = bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True))
            rotate_here = bool(use_delayed and ring is not None and not getattr(self, "_nvfp4_qkv_ring_rotated_this_step", False))
            self._nvfp4_qkv_ring_rotated_this_step = True

            def _wo_fn(y_in: torch.Tensor) -> torch.Tensor:
                return gluon_nvfp4_linear(
                    y_in, wo.weight, None,
                    amax_ring=ring,
                    site_x=_so_nv4q.QKV_SITE_O_IN,
                    site_w=_so_nv4q.QKV_SITE_WO,
                    site_dy=_so_nv4q.QKV_SITE_DO,
                    use_rht=use_rht,
                    use_bwd_sr=use_sr,
                    use_delayed_amax=use_delayed,
                    rotate_ring=rotate_here,
                )

            return _wo_fn
    return _gluon_call_prev(self, "_gluon_bm_make_q1_wo_fn", "_orig_gluon_make_q1_wo_fn", x_ref, M)


def _gluon_make_q1_bhld_wo_fn(self: VOSHybridBlock, x_ref: torch.Tensor, M: int) -> Any:
    _gluon_ensure_dp_replica_rings(self)
    if not _gluon_block_can_use_nvfp4_qkv(self, x_ref, M, require_qkv=False):
        return None
    hd = int(getattr(self.mixer, "head_dim", 0))
    wo = getattr(self.mixer, "wo", None)
    if wo is None or hd <= 0 or (hd % 64 != 0) or int(getattr(self.mixer, "d_attn", 0)) != int(wo.in_features):
        return None
    if getattr(self, "_gluon_nvfp4_enabled", True) and is_gluon_sm103_available(x_ref.device if x_ref.is_cuda else None):
        if wo.bias is None:
            use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
            ring = getattr(self, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
            use_rht = bool(getattr(self, "_nvfp4_qkv_use_rht", True))
            use_sr = bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True))
            rotate_here = bool(use_delayed and ring is not None and not getattr(self, "_nvfp4_qkv_ring_rotated_this_step", False))
            self._nvfp4_qkv_ring_rotated_this_step = True

            def _bhld_wo_fn(attn_out: torch.Tensor) -> torch.Tensor:
                return gluon_bhld_out_proj_nvfp4(
                    attn_out, wo.weight,
                    amax_ring=ring, use_rht=use_rht, use_bwd_sr=use_sr,
                    use_delayed_amax=use_delayed, rotate_ring=rotate_here,
                )

            return _bhld_wo_fn
    return _gluon_call_prev(self, "_gluon_bm_make_q1_bhld_wo_fn", "_orig_gluon_make_q1_bhld_wo_fn", x_ref, M)


def _gluon_hyena_can_use_siren3(self: HyenaND3D, cond: torch.Tensor | None) -> bool:
    fn = getattr(self, "_can_use_fused_siren3_mask", None)
    return bool(callable(fn) and hasattr(self, "_run_fused_siren3_mask_bhl") and fn(cond, True))


def _gluon_hyena_forward_from_qkv(
    self: HyenaND3D,
    x_5d: torch.Tensor | None,
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    *,
    is_flat: bool = False,
    conditioning: torch.Tensor | None = None,
    prompt_mask: torch.Tensor | None = None,
    z_fg: torch.Tensor | None = None,
    wo_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """`HyenaND3D._forward_from_qkv` accelerated with `sm_103` Gluon `64x64` `fftconv2d` strictly for `32x32` (`512^2`).

    Cleanly delegates `640^2/768^2` (`H, W > 32`), `384^2`, `256^2`, `3d`, FP32, and CPU to `_orig_gluon_forward_from_qkv`
    (preserving `hyena_640_gridz_and_fft_wave10.py` composition!).
    """
    B, T, H, W, C = q_proj.shape
    compute_dt = _gluon_resolve_cuda_compute_dtype(q_proj)
    allow_rp = getattr(self, "allow_reduced_precision", True)
    # Delegate to native HyenaND3D._forward_from_qkv when our owned zero-transpose BTCHW CUDA 2D FFT
    # is eligible (1.29x faster than gluon_fft64 on 32x32 shared kernels; FiLM Bk>1 still uses Gluon!).
    use_nvsubq_btchw = False
    if (
        allow_rp
        and self.spatial_temporal_mode != "3d"
        and self.film_mode == "none"
        and self.short_conv_mode == "separable"
        and self.short_conv is not None
        and self.short_conv_t is not None
        and self.short_conv.weight.shape[-2:] == (3, 3)
        and self.short_conv_t.weight.shape[2] == 3
        and hasattr(_so_hnd, "nvsubq_fft2d_eligible")
    ):
        is_eval_c = (
            (not self.training)
            and (not torch.is_grad_enabled())
            and getattr(self, "_eval_filter_cache_enabled", True)
            and (not torch.compiler.is_compiling())
        )
        use_nvsubq_btchw = (
            _so_hnd.nvsubq_fft2d_eligible(
                H, W, 2 * H - 1, 2 * W - 1, H - 1, W - 1,
                B, T, compute_dt, q_proj.device,
                channels=C, bk=1, allow_reduced_precision=allow_rp, is_eval_cached=is_eval_c,
            )
            is not None
        )
    use_gluon_fft64 = (
        getattr(self, "_gluon_hyena_fft64_enabled", True)
        and allow_rp
        and (not use_nvsubq_btchw)
        and self.spatial_temporal_mode != "3d"
        and H == 32
        and W == 32
        and self._use_triton(q_proj)
        and compute_dt in (torch.bfloat16, torch.float16)
        and is_gluon_sm103_available(q_proj.device)
        and self.temporal_kernel is not None
        and T <= 32
        and B > 0
        and T > 0
    )
    if not use_gluon_fft64 or _gluon_has_global_module_hooks():
        return _gluon_call_prev(
            self, "_gluon_bm_forward_from_qkv", "_orig_gluon_forward_from_qkv",
            x_5d, q_proj, k_proj, v_proj,
            is_flat=is_flat, conditioning=conditioning, prompt_mask=prompt_mask, z_fg=z_fg, wo_fn=wo_fn,
        )

    if self.film_mode == "none":
        cond = None
    elif self.film_mode == "external":
        cond = conditioning
    else:
        if x_5d is None:
            raise ValueError(f"x_5d is required for HyenaND3D._forward_from_qkv when film_mode={self.film_mode!r}")
        cond = self._resolve_conditioning(x_5d, conditioning, prompt_mask, z_fg)

    # Seam 1 (exact same pre-FFT path as live 1716a62 HyenaND3D!)
    if self.short_conv_mode == "3d":
        assert self.short_conv is not None
        q, k, v = _so_hnd._hyena_dwconv3d_qkv_fwd_op(q_proj, k_proj, v_proj, self.short_conv.weight, self.causal_temporal)
        z, _, _ = _so_hnd._hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
    elif self.short_conv_mode == "spatial_2d":
        assert self.short_conv is not None
        q, k, v = _so_hnd._hyena_dwconv2d_qkv_fwd_op(q_proj, k_proj, v_proj, self.short_conv.weight)
        z, _, _ = _so_hnd._hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
    elif self.short_conv_mode == "separable":
        assert self.short_conv is not None and self.short_conv_t is not None
        if self.short_conv.weight.shape[-2:] == (3, 3) and self.short_conv_t.weight.shape[2] == 3:
            z, v = _so_hnd.hyena_q3_pre_fft(
                q_proj, k_proj, v_proj, self.short_conv.weight, self.short_conv_t.weight,
                self.in_norm_w, self.rms_norm_eps, self.causal_temporal,
            )
        else:
            qs, ks, vs = _so_hnd._hyena_dwconv2d_qkv_fwd_op(q_proj, k_proj, v_proj, self.short_conv.weight)
            if self.short_conv_t.weight.shape[2] == 3:
                z, v = _so_hnd.hyena_fused_dw1d_t_inner_gate(
                    qs, ks, vs, self.short_conv_t.weight, self.in_norm_w, self.rms_norm_eps, self.causal_temporal
                )
            else:
                q, k, v = _so_hnd._hyena_dwconv1d_t_qkv_fwd_op(qs, ks, vs, self.short_conv_t.weight, self.causal_temporal)
                z, _, _ = _so_hnd._hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
    else:
        q, k, v = q_proj, k_proj, v_proj
        z, _, _ = _so_hnd._hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)

    use_eval_cache = (
        (not self.training)
        and (not torch.is_grad_enabled())
        and self._eval_filter_cache_enabled
        and (cond is None)
        and (not torch.compiler.is_compiling())
    )
    k_spec = None
    if use_eval_cache:
        cache_key = ("2d1d", T, H, W, self.causal_temporal, True, z.device.type, z.device.index, z.dtype)
        cached = self._eval_filter_cache.get(cache_key)
        if cached is not None:
            kern_hw, kern_t, k_spec = cached
        else:
            with torch.inference_mode(False), torch.no_grad():
                # #983-1: mirror native `_forward_from_qkv` (fused SIREN3+mask when eligible).
                if _gluon_hyena_can_use_siren3(self, None):
                    kern_hw = self._run_fused_siren3_mask_bhl((1, H, W), out_is_bf16=False).squeeze(2).contiguous()
                else:
                    kern_blh, coords = self.kernel_gen((1, H, W), conditioning=None, use_triton=True)
                    kern_hw = self.mask.apply_and_to_bhl(kern_blh, coords, use_triton=True).squeeze(2).contiguous()
                kern_t = self.temporal_kernel(T, conditioning=None, causal=self.causal_temporal, out_dtype=z.dtype).contiguous()
                C_k = self.kernel_channels
                KH, KW = kern_hw.shape[-2], kern_hw.shape[-1]
                # #983-1: only build the 64x64 Nyquist spectrum when the crop is alias-free (native guard).
                if _so_hnd._can_use_nyq64(H, W, KH, KW, H - 1, W - 1):
                    kh_pad = _so_hnd._next_pow2_min16(KH)
                    kw_pad = _so_hnd._next_pow2_min16(KW)
                    prec = _so_hnd._dot_prec_for_dtype(z.dtype)
                    tabk = _so_hnd._get_spatial_2d_dft_tables(KH, KW, 64, 64, 0, 0, KH, KW, z.device)
                    Kr = torch.empty((C_k, 64, 32), device=z.device, dtype=torch.float32)
                    Ki = torch.empty((C_k, 64, 32), device=z.device, dtype=torch.float32)
                    Knr = torch.empty((C_k, 64), device=z.device, dtype=torch.float32)
                    Kni = torch.empty((C_k, 64), device=z.device, dtype=torch.float32)
                    _so_hnd._rfft2_64_s32_kernel[(C_k,)](
                        kern_hw.view(C_k, KH, KW),
                        tabk["Wr_re32"], tabk["Wr_im32"], tabk["w_sign"], tabk["Wh_re"], tabk["Wh_im"],
                        Kr, Ki, Knr, Kni,
                        H_in=KH, W_in=KW, H_in_pad=kh_pad, W_in_pad=kw_pad, PREC=prec, num_warps=4,
                    )
                    k_spec = ("nyq64", Kr, Ki, Knr, Kni)
            if len(self._eval_filter_cache) >= 8:
                self._eval_filter_cache.pop(next(iter(self._eval_filter_cache)))
            self._eval_filter_cache[cache_key] = (kern_hw, kern_t, k_spec)
    else:
        if _gluon_hyena_can_use_siren3(self, cond):
            kern_hw = self._run_fused_siren3_mask_bhl((1, H, W), out_is_bf16=False).squeeze(2)
        else:
            kern_blh, coords = self.kernel_gen((1, H, W), conditioning=cond, use_triton=True)
            kern_hw = self.mask.apply_and_to_bhl(kern_blh, coords, use_triton=True).squeeze(2)
        kern_t = self.temporal_kernel(T, conditioning=cond, causal=self.causal_temporal, out_dtype=z.dtype)

    # 4a. Gluon `sm_103` Block-Complex TF32 `tcgen05_mma` `64x64` 2D FFT-conv!
    if k_spec is not None and k_spec[0] == "nyq64" and (not torch.is_grad_enabled()) and kern_hw.shape[-2] <= 64 and kern_hw.shape[-1] <= 64:
        _, Kr, Ki, Knr, Kni = k_spec
        dev = z.device
        zc = (z.to(dtype=compute_dt) if z.dtype != compute_dt else z).contiguous()
        sc = self.shortcut.contiguous()
        C_k = self.kernel_channels
        group_size = C // C_k
        btab = _get_gluon_hyena_fft64_tables(31, 31, dev)
        Kr_T = torch.empty((C_k, 32, 64), device=dev, dtype=torch.float32)
        Ki_T = torch.empty((C_k, 32, 64), device=dev, dtype=torch.float32)
        M_nyq = torch.empty((C_k, 32, 32), device=dev, dtype=torch.float32)
        _gluon_fast_triton_launch(
            _gluon_hyena_precompute_k_kernel,
            ("hnd_pre_k_fwd", dev.index),
            (C_k,),
            (
                Kr, Ki, Knr, Kni,
                btab["Wh_re"], btab["Wh_im"], btab["IWh_f_re"], btab["IWh_f_im"],
                btab["P_re_T"], btab["P_im_T"], btab["Pn_re"], btab["Pn_im"],
                Kr_T, Ki_T, M_nyq,
            ),
            {"IS_BWD": False, "num_warps": 4},
            dev,
        )
        total_items = B * group_size * T
        fpc = 32 if total_items >= 64 else (16 if total_items >= 16 else 4)
        n_chunks = _ceil_div(total_items, fpc)
        h_hw = torch.empty_like(zc)
        _gluon_fast_triton_launch(
            _gluon_hyena_fft64_fwd_kernel,
            (
                "hnd_fft64_fwd", dev.index, zc.dtype, sc.dtype, group_size, fpc, False,
                _gluon_int_spec_tag(B), _gluon_int_spec_tag(C), _gluon_int_spec_tag(C_k), _gluon_int_spec_tag(T),
            ),
            (n_chunks, C_k),
            (
                zc.view(-1, 32, 32), Kr_T, Ki_T, M_nyq, sc,
                btab["Wr_blk_T"], btab["Wh_T_T"], btab["IWh_f_T_T"], btab["IWr_f_blk_T"],
                btab["w_sign"], btab["w_nyq_f"],
                h_hw.view(-1, 32, 32),
                B, C, C_k, T,
            ),
            {"GROUP_SIZE": group_size, "FRAMES_PER_CTA": fpc, "FILM_BATCHED": False, "num_warps": 4},
            dev,
        )
    else:
        h_hw = gluon_hyena_fftconv2d_64(z, kern_hw, self.shortcut, 31, 31)

    # 4b & 5. Seam 2 fused 1D-T temporal conv + outer gate + RMSNorm + output projection
    # (#983-1: fused MXFP8 `wo` epilogue when native would use it, i.e. no external `wo_fn`).
    can_fused_wo = getattr(self, "_can_use_fused_post_fft_wo_mxfp8", None)
    if (
        wo_fn is None
        and self.wo is not None
        and callable(can_fused_wo)
        and hasattr(_so_hnd, "hyena_q3_post_fft_mxfp8_wo")
        and can_fused_wo(h_hw, B * T * H * W)
    ):
        out = _so_hnd.hyena_q3_post_fft_mxfp8_wo(
            h_hw, kern_t, self.temporal_kernel.shortcut_t, v, self.out_norm_w, self.wo.weight,
            self.rms_norm_eps, self.causal_temporal,
        )
        return out.view(B, T * H * W, C) if is_flat else out
    y_blh = _so_hnd.hyena_q3_post_fft(
        h_hw, kern_t, self.temporal_kernel.shortcut_t, v, self.out_norm_w, self.rms_norm_eps, self.causal_temporal
    )
    if self.wo is not None:
        y_blh = wo_fn(y_blh) if wo_fn is not None else self.wo(y_blh)
    # #983-1: `hyena_q3_post_fft` returns 5D `[B, T, H, W, C]`; native flattens ONLY when `is_flat`.
    return y_blh.view(B, T * H * W, C) if is_flat else y_blh


def _gluon_rebind_callable_for_replica(fn: Any, orig_obj: Any, replica: Any, memo: dict[int, Any]) -> Any:
    if fn is None:
        return None
    rebind_fn = getattr(fn, "rebind_for_replica", None)
    if callable(rebind_fn):
        return rebind_fn(orig_obj, replica, memo)
    if isinstance(fn, types.MethodType):
        if fn.__self__ is orig_obj:
            return types.MethodType(fn.__func__, replica)
        return fn
    if isinstance(fn, functools.partial):
        new_func = _gluon_rebind_callable_for_replica(fn.func, orig_obj, replica, memo)
        new_args = tuple(_gluon_rebind_callable_for_replica(a, orig_obj, replica, memo) for a in fn.args)
        new_kw = (
            {k: _gluon_rebind_callable_for_replica(v, orig_obj, replica, memo) for k, v in fn.keywords.items()}
            if fn.keywords
            else {}
        )
        return functools.partial(new_func, *new_args, **new_kw)
    cname = type(fn).__name__
    if cname == "_Gen9BoundMethod" and hasattr(fn, "fn") and hasattr(fn, "orig_callable"):
        existing_g9 = memo.get(id(fn))
        if existing_g9 is not None:
            return existing_g9
        inner = _gluon_rebind_callable_for_replica(fn.orig_callable, orig_obj, replica, memo)
        rebound_g9 = type(fn)(fn.fn, replica if getattr(fn, "__self__", orig_obj) is orig_obj else getattr(fn, "__self__", replica), inner)
        memo[id(fn)] = rebound_g9
        return rebound_g9
    if cname == "_Gen9OrigMethodRef" and hasattr(fn, "name"):
        return getattr(type(replica), fn.name).__get__(replica, type(replica))
    return fn


class _GluonPrevMethodRef:
    """Picklable previous-method reference exposing `.__func__`, `.__self__`, & `.__call__` (#1617-6)."""

    _is_prev_method_ref: bool = True

    def __init__(self, obj: Any, method_name: str, prev_raw: Any, had_dict_entry: bool) -> None:
        self.__self__ = obj
        self.method_name = method_name
        self.had_dict_entry = bool(had_dict_entry)
        if isinstance(prev_raw, types.MethodType):
            self._prev_func = prev_raw.__func__
            self._prev_self = prev_raw.__self__
            self._prev_callable = None
            self.__func__ = prev_raw.__func__
        elif prev_raw is not None:
            self._prev_func = None
            self._prev_self = None
            self._prev_callable = prev_raw
            self.__func__ = getattr(prev_raw, "__func__", prev_raw)
        else:
            cls_fn = getattr(type(obj), method_name)
            self._prev_func = None
            self._prev_self = None
            self._prev_callable = None
            self.__func__ = cls_fn

    def restore_raw(self) -> Any:
        if self._prev_func is not None:
            return types.MethodType(self._prev_func, self._prev_self)
        return self._prev_callable

    def rebind_for_replica(self, orig_obj: Any, replica: Any, memo: dict[int, Any]) -> "_GluonPrevMethodRef":
        existing = memo.get(id(self))
        if existing is not None:
            return existing
        clone = object.__new__(_GluonPrevMethodRef)
        memo[id(self)] = clone
        clone.__self__ = replica if self.__self__ is orig_obj else self.__self__
        clone.method_name = self.method_name
        clone.had_dict_entry = self.had_dict_entry
        clone._prev_func = self._prev_func
        clone._prev_self = replica if self._prev_self is orig_obj else self._prev_self
        pcall = _gluon_rebind_callable_for_replica(self._prev_callable, orig_obj, replica, memo)
        clone._prev_callable = pcall
        clone.__func__ = self.__func__
        return clone

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._prev_func is not None:
            return self._prev_func(self._prev_self, *args, **kwargs)
        if self._prev_callable is not None:
            return self._prev_callable(*args, **kwargs)
        return getattr(type(self.__self__), self.method_name)(self.__self__, *args, **kwargs)


@dataclasses.dataclass(eq=False)
class _GluonOwnerToken:
    """Identity-hashed (`eq=False`) multi-root ownership token surviving `deepcopy` & `pickle` (#1882-6a)."""

    uid: int = dataclasses.field(default_factory=lambda: next(_GLUON_OWNER_SEQ))
    alive: bool = False

    def __deepcopy__(self, memo: dict[int, Any]) -> "_GluonOwnerToken":
        dup = _GluonOwnerToken(alive=False)
        memo[id(self)] = dup
        return dup

    def __reduce__(self) -> tuple[Any, ...]:
        return (_GluonOwnerToken, ())


class _GluonRootAnchor:
    """Stored on `root.__dict__[anchor_attr]`; keeps `tok.alive = True` until `root` is unpatched or GC'd (#1882-6a, #1900-5)."""

    __slots__ = ("tok", "_owner_ref", "__weakref__")

    def __init__(self, tok: _GluonOwnerToken, owner: Any = None) -> None:
        self.tok = tok
        self._owner_ref = weakref.ref(owner) if owner is not None else None
        tok.alive = True
        weakref.finalize(self, setattr, tok, "alive", False)

    def matches_root(self, root: Any) -> bool:
        return self._owner_ref is None or self._owner_ref() is root

    def __deepcopy__(self, memo: dict[int, Any]) -> "_GluonRootAnchor":
        tok_cp = _py_copy.deepcopy(self.tok, memo)
        anc = _GluonRootAnchor(tok_cp)
        memo[id(self)] = anc
        return anc

    def __reduce__(self) -> tuple[Any, ...]:
        return (_GluonRootAnchor, (self.tok,))


def _gluon_acquire_root_token(
    raw_root: nn.Module,
    anchor_attr: str,
    unp_self_attr: str,
    journal: list[tuple[nn.Module, dict[str, Any]]],
) -> _GluonOwnerToken:
    _gluon_snapshot_module_dict(raw_root, journal)
    old_anchor = raw_root.__dict__.get(anchor_attr)
    if isinstance(old_anchor, _GluonRootAnchor) and old_anchor.matches_root(raw_root) and old_anchor.tok.alive:
        old_anchor._owner_ref = weakref.ref(raw_root)
        raw_root.__dict__.pop(unp_self_attr, None)
        return old_anchor.tok
    tok = _GluonOwnerToken(alive=True)
    raw_root.__dict__[anchor_attr] = _GluonRootAnchor(tok, raw_root)
    raw_root.__dict__.pop(unp_self_attr, None)
    return tok


def _gluon_prune_owner_set(raw_owners: Any) -> set[_GluonOwnerToken]:
    if not isinstance(raw_owners, (set, list, tuple)):
        return set()
    return {t for t in raw_owners if isinstance(t, _GluonOwnerToken) and t.alive}


def _gluon_classify_unpatch_action(
    orig: nn.Module,
    owners_attr: str,
    root_tok: _GluonOwnerToken | None,
    raw_root: nn.Module,
    unp_self_attr: str,
) -> tuple[str, set[_GluonOwnerToken]]:
    """Unified Phase-1 & Phase-2 unpatch classifier (`'none' | 'drop_owner' | 'restore'`, #1882-7c)."""
    owners = _gluon_prune_owner_set(orig.__dict__.get(owners_attr, ()))
    if root_tok is not None:
        if root_tok in owners and len(owners) > 1:
            return "drop_owner", owners
        if (not owners) or (root_tok in owners) or (orig is raw_root):
            return "restore", owners
        return "none", owners
    if not owners:
        return "restore", owners
    if orig is raw_root and not bool(orig.__dict__.get(unp_self_attr, False)):
        return "restore", owners
    return "none", owners


def _gluon_register_replica_bm_link(root_uid: int, rbm: "_GluonBoundMethod") -> None:
    bucket = _GLUON_REPLICA_BMS.get(root_uid)
    if bucket is None:
        bucket = {}
        _GLUON_REPLICA_BMS[root_uid] = bucket
    b_uid = int(rbm._bm_uid)

    def _evict(_r: Any, _ruid: int = root_uid, _buid: int = b_uid) -> None:
        b = _GLUON_REPLICA_BMS.get(_ruid)
        if b is not None:
            b.pop(_buid, None)
            if not b:
                _GLUON_REPLICA_BMS.pop(_ruid, None)

    bucket[b_uid] = weakref.ref(rbm, _evict)


_GLUON_CLS_COPY_HOOKS: dict[type, tuple[bool, Any, bool, Any, dict[int, weakref.ref[Any]], Callable[..., Any]]] = {}


def _gluon_obj_has_any_lab_patch(obj: Any) -> bool:
    d = getattr(obj, "__dict__", None)
    if not isinstance(d, dict):
        return False
    for k, v in d.items():
        if k in ("_replicate_for_data_parallel", "_w13_bound_replicate_dp", "__reduce_ex__", "_gluon_saved_hook_objs"):
            continue
        if getattr(v, "_is_bound_patch_method", False) and getattr(v, "active", False):
            return True
        if type(v).__name__ == "_W13BoundMethod" and not bool(getattr(v, "_disarmed", False)):
            return True
    return False


def _gluon_uninstall_cls_copy_hook(cls: type) -> None:
    rec = _GLUON_CLS_COPY_HOOKS.pop(cls, None)
    if rec is None:
        return
    had_own, orig_own, had_disp, orig_disp, _, wrap_fn = rec
    if had_disp:
        if _py_copy._copy_dispatch.get(cls) is wrap_fn:  # type: ignore[attr-defined]
            _py_copy._copy_dispatch[cls] = orig_disp  # type: ignore[attr-defined]
    elif cls.__dict__.get("__copy__", None) is wrap_fn:
        if had_own:
            setattr(cls, "__copy__", orig_own)
        else:
            delattr(cls, "__copy__")


def _gluon_ensure_cls_copy_hook(obj: Any) -> None:
    """Reversible class-level `__copy__` / `copy._copy_dispatch` hook (#1883-5b, #1910-3a, #1915-4, #1921-3b)."""
    if not isinstance(obj, nn.Module):
        return
    cls = type(obj)
    has_disp = cls in _py_copy._copy_dispatch  # type: ignore[attr-defined]
    if (not has_disp) and getattr(cls, "__copy__", None) is None:
        return
    rec = _GLUON_CLS_COPY_HOOKS.get(cls)
    if rec is None:
        had_own = "__copy__" in cls.__dict__
        orig_own = cls.__dict__.get("__copy__", None)
        orig_disp = _py_copy._copy_dispatch.get(cls) if has_disp else None  # type: ignore[attr-defined]
        active_map: dict[int, weakref.ref[Any]] = {}

        def _cls_copy_wrap(self_inst: Any) -> Any:
            def _call_orig() -> Any:
                if has_disp and callable(orig_disp):
                    return orig_disp(self_inst)
                if had_own:
                    if hasattr(orig_own, "__get__"):
                        return orig_own.__get__(None, type(self_inst))(self_inst)
                    return orig_own(self_inst)
                for base_c in cls.__mro__[1:]:
                    if "__copy__" in base_c.__dict__:
                        base_cp = base_c.__dict__["__copy__"]
                        if hasattr(base_cp, "__get__"):
                            return base_cp.__get__(None, type(self_inst))(self_inst)
                        return base_cp(self_inst)
                raise AttributeError(f"{cls.__name__} has no __copy__")

            r = active_map.get(id(self_inst))
            if r is None or r() is not self_inst:
                return _call_orig()
            active_set = getattr(_GLUON_SHALLOW_COPY_TLS, "active", None)
            if active_set is None:
                active_set = set()
                _GLUON_SHALLOW_COPY_TLS.active = active_set
            oid = id(self_inst)
            if oid in active_set:
                return _call_orig()
            active_set.add(oid)
            try:
                cp = _call_orig()
            finally:
                active_set.discard(oid)
            if isinstance(cp, nn.Module) and cp is not self_inst:
                _gluon_post_shallow_copy_fixup(self_inst, cp)
                if _gluon_obj_has_any_lab_patch(cp):
                    _gluon_ensure_cls_copy_hook(cp)
            return cp

        rec = (had_own, orig_own, has_disp, orig_disp, active_map, _cls_copy_wrap)
        _GLUON_CLS_COPY_HOOKS[cls] = rec
        if has_disp:
            _py_copy._copy_dispatch[cls] = _cls_copy_wrap  # type: ignore[attr-defined]
        else:
            setattr(cls, "__copy__", _cls_copy_wrap)

    active_map = rec[4]
    oid = id(obj)
    existing_r = active_map.get(oid)
    if existing_r is not None and existing_r() is obj:
        return

    def _evict_obj(_r: Any, _cls: type = cls, _oid: int = oid) -> None:
        cur_rec = _GLUON_CLS_COPY_HOOKS.get(_cls)
        if cur_rec is not None and cur_rec[4].get(_oid) is _r:
            cur_rec[4].pop(_oid, None)
            if not cur_rec[4]:
                _gluon_uninstall_cls_copy_hook(_cls)

    active_map[oid] = weakref.ref(obj, _evict_obj)


def _gluon_release_cls_copy_hook(obj: Any) -> None:
    cls = type(obj)
    rec = _GLUON_CLS_COPY_HOOKS.get(cls)
    if rec is None:
        return
    r = rec[4].get(id(obj))
    if r is not None and r() is obj:
        rec[4].pop(id(obj), None)
    if not rec[4]:
        _gluon_uninstall_cls_copy_hook(cls)


def _gluon_sync_cls_copy_hook(obj: Any) -> None:
    if _gluon_obj_has_any_lab_patch(obj):
        _gluon_ensure_cls_copy_hook(obj)
    else:
        _gluon_release_cls_copy_hook(obj)


def _gluon_maybe_cleanup_replicate_hook(obj: Any) -> None:
    if _gluon_obj_has_any_lab_patch(obj):
        return
    saved_hooks = obj.__dict__.pop("_gluon_saved_hook_objs", None)
    if isinstance(saved_hooks, list):
        for hk in saved_hooks:
            if hasattr(hk, "active"):
                hk.active = False
    rep = obj.__dict__.get("_replicate_for_data_parallel", None)
    if isinstance(rep, _GluonReplicateMethod):
        rep.active = False
        cur_rep: Any = rep
        while isinstance(cur_rep, _GluonReplicateMethod) and (not cur_rep.active):
            if not cur_rep.prev_ref.had_dict_entry:
                obj.__dict__.pop("_replicate_for_data_parallel", None)
                break
            nxt_r = cur_rep.prev_ref.restore_raw()
            if isinstance(nxt_r, _GluonReplicateMethod) and (not nxt_r.active):
                cur_rep = nxt_r
                continue
            obj.__dict__["_replicate_for_data_parallel"] = nxt_r
            break
    rex = obj.__dict__.get("__reduce_ex__", None)
    if isinstance(rex, _GluonReduceExMethod):
        rex.active = False
        cur_rex: Any = rex
        while isinstance(cur_rex, _GluonReduceExMethod) and (not cur_rex.active):
            if not cur_rex.had_dict_entry:
                obj.__dict__.pop("__reduce_ex__", None)
                break
            nxt_x = cur_rex.prev_raw
            if isinstance(nxt_x, _GluonReduceExMethod) and (not nxt_x.active):
                cur_rex = nxt_x
                continue
            obj.__dict__["__reduce_ex__"] = nxt_x
            break
    _gluon_release_cls_copy_hook(obj)


_GLUON_SHALLOW_COPY_TLS = threading.local()
_GLUON_SHALLOW_RING_NAMES: tuple[str, ...] = (
    "_nvfp4_qkv_amax_ring",
    "_nvfp4_amax_ring",
    "_s15_fp8_sdpa_amax_ring",
    "_w13_qkv_amax_ring",
    "_w13_mlp_amax_ring",
)
_GLUON_ALL_OWNER_KEYS: tuple[str, ...] = (
    "_gluon_sm103_blk_owners",
    "_gluon_sm103_hyena_owners",
    "_gluon_opt2_owners",
    "_w13_blk_owners",
    "_w13_fa3d_owners",
    "_w13_fp8_linear_owners",
)
_GLUON_ALL_ANCHOR_KEYS: tuple[str, ...] = (
    "_gluon_sm103_root_anchor",
    "_gluon_sm103_unpatched_self_root",
    "_gluon_opt2_root_anchor",
    "_gluon_opt2_unpatched_self_root",
    "_w13_root_anchor",
    "_w13_unpatched_self_root",
)


def _gluon_mlp_tree_has_ring(mod: Any) -> bool:
    cur: Any = mod
    seen: set[int] = set()
    while isinstance(cur, nn.Module) and id(cur) not in seen:
        seen.add(id(cur))
        bufs = getattr(cur, "_buffers", None)
        if isinstance(bufs, dict) and any(rn in bufs and isinstance(bufs[rn], torch.Tensor) for rn in _GLUON_SHALLOW_RING_NAMES):
            return True
        mods_d = getattr(cur, "_modules", None)
        if isinstance(mods_d, dict) and "_orig_mod" in mods_d and isinstance(mods_d["_orig_mod"], nn.Module):
            cur = mods_d["_orig_mod"]
            continue
        break
    return False


def _gluon_shallow_copy_mlp_chain(src_mlp: nn.Module, shared_memo: dict[int, Any]) -> nn.Module:
    existing = shared_memo.get(id(src_mlp))
    if isinstance(existing, nn.Module):
        return existing
    mods_d = getattr(src_mlp, "_modules", None)
    is_opt = (
        type(src_mlp).__name__ == "OptimizedModule"
        and isinstance(mods_d, dict)
        and isinstance(mods_d.get("_orig_mod"), nn.Module)
    )
    if is_opt:
        inner_orig = mods_d["_orig_mod"]
        inner_cp = _gluon_shallow_copy_mlp_chain(inner_orig, shared_memo)
        cp_mlp = _py_copy.copy(src_mlp)
        shared_memo[id(src_mlp)] = cp_mlp
        _gluon_post_shallow_copy_fixup(src_mlp, cp_mlp, shared_memo)
        cp_mlp._modules["_orig_mod"] = inner_cp
        dyn_ctx = getattr(cp_mlp, "dynamo_ctx", None)
        if "forward" in cp_mlp.__dict__ and callable(dyn_ctx):
            target_call = getattr(inner_cp, "_wrapped_call_impl", inner_cp.forward)
            cp_mlp.forward = dyn_ctx(target_call)  # type: ignore[method-assign]
        return cp_mlp
    cp_leaf = _py_copy.copy(src_mlp)
    shared_memo[id(src_mlp)] = cp_leaf
    return _gluon_post_shallow_copy_fixup(src_mlp, cp_leaf, shared_memo)


def _gluon_post_shallow_copy_fixup(
    orig_obj: nn.Module,
    cp: nn.Module,
    memo: dict[int, Any] | None = None,
) -> nn.Module:
    """Shared shallow-copy fixup across Gluon, Opt2, & Wave-13 using ONE `memo` (#1882-7d, #1883-5a/b, #1886-3b, #1915-1)."""
    orig_d = getattr(orig_obj, "__dict__", {})
    cp_d = getattr(cp, "__dict__", None)
    if not isinstance(cp_d, dict):
        return cp
    shared_memo: dict[int, Any] = {} if memo is None else memo
    if isinstance(orig_d.get("_parameters"), dict) and cp_d.get("_parameters") is orig_d.get("_parameters"):
        cp._parameters = orig_obj._parameters.copy()
    if isinstance(orig_d.get("_non_persistent_buffers_set"), set) and (
        cp_d.get("_non_persistent_buffers_set") is orig_d.get("_non_persistent_buffers_set")
    ):
        cp._non_persistent_buffers_set = set(orig_obj._non_persistent_buffers_set)
    if isinstance(orig_d.get("_buffers"), dict):
        if cp_d.get("_buffers") is orig_d.get("_buffers"):
            cp._buffers = orig_obj._buffers.copy()
        if isinstance(cp_d.get("_buffers"), dict):
            for rname in _GLUON_SHALLOW_RING_NAMES:
                rv = cp._buffers.get(rname, None)
                if isinstance(rv, torch.Tensor):
                    cp._buffers[rname] = _gluon_clone_ring_for_replica(rv)
    if isinstance(orig_d.get("_modules"), dict):
        if cp_d.get("_modules") is orig_d.get("_modules"):
            cp._modules = orig_obj._modules.copy()
        if isinstance(cp_d.get("_modules"), dict):
            orig_mlp = orig_obj._modules.get("mlp")
            if (
                isinstance(orig_mlp, nn.Module)
                and cp._modules.get("mlp") is orig_mlp
                and _gluon_mlp_tree_has_ring(orig_mlp)
            ):
                cp._modules["mlp"] = _gluon_shallow_copy_mlp_chain(orig_mlp, shared_memo)
            if (
                type(orig_obj).__name__ == "OptimizedModule"
                and isinstance(orig_obj._modules.get("_orig_mod"), nn.Module)
                and cp._modules.get("_orig_mod") is orig_obj._modules.get("_orig_mod")
            ):
                orig_inner = orig_obj._modules["_orig_mod"]
                if _gluon_obj_has_any_lab_patch(orig_inner) or _gluon_mlp_tree_has_ring(orig_inner):
                    inner_cp = _gluon_shallow_copy_mlp_chain(orig_inner, shared_memo)
                    cp._modules["_orig_mod"] = inner_cp
                    dyn_ctx = getattr(cp, "dynamo_ctx", None)
                    if "forward" in cp_d and callable(dyn_ctx):
                        cp.forward = dyn_ctx(getattr(inner_cp, "_wrapped_call_impl", inner_cp.forward))  # type: ignore[method-assign]
    for k, v in list(cp_d.items()):
        rebind_fn = getattr(v, "rebind_for_replica", None)
        if callable(rebind_fn):
            new_v = rebind_fn(orig_obj, cp, shared_memo)
            if isinstance(new_v, _GluonBoundMethod):
                new_v._root_bm_uid = None
            if hasattr(new_v, "_w13_dp_root_uid"):
                new_v._w13_dp_root_uid = None
            cp_d[k] = new_v
        elif isinstance(v, (types.MethodType, functools.partial)) or type(v).__name__ in ("_Gen9BoundMethod", "_Gen9OrigMethodRef"):
            cp_d[k] = _gluon_rebind_callable_for_replica(v, orig_obj, cp, shared_memo)
    if "_gluon_saved_hook_objs" in cp_d:
        cp_d["_gluon_saved_hook_objs"] = [
            cp_d[hk]
            for hk in ("_replicate_for_data_parallel", "__reduce_ex__")
            if isinstance(cp_d.get(hk), (_GluonReplicateMethod, _GluonReduceExMethod))
        ]
    for owner_k in _GLUON_ALL_OWNER_KEYS:
        if owner_k in cp_d:
            cp_d[owner_k] = set()
    for anc_k in _GLUON_ALL_ANCHOR_KEYS:
        cp_d.pop(anc_k, None)
    if isinstance(cp_d.get("_eval_filter_cache", None), dict):
        cp_d["_eval_filter_cache"] = {}
    for inst_k in ("_w13_installed_methods", "_gluon_installed_methods"):
        if isinstance(cp_d.get(inst_k, None), dict):
            cp_d[inst_k] = dict(cp_d[inst_k])
    cp_d.pop("_gluon_dp_ring_owner_id", None)
    cp_d.pop("_w13_dp_ring_owner_id", None)
    return cp


def _gluon_reconstruct_shallow_copy(orig_obj: nn.Module, rv: Any) -> nn.Module:
    if isinstance(rv, str):
        return orig_obj
    cp = _py_copy._reconstruct(orig_obj, None, *rv)  # type: ignore[attr-defined]
    return _gluon_post_shallow_copy_fixup(orig_obj, cp)


class _GluonReduceExMethod:
    """Intercepts `copy.copy(mod)` (`#1858-3`, `#1869-2`, `#1882-7d`, `#1883-5a/b`, `#1922-2a/b`) preserving subclass `__reduce_ex__` & slots."""

    def __init__(self, obj: Any) -> None:
        self.had_dict_entry = "__reduce_ex__" in obj.__dict__
        self.prev_raw = obj.__dict__.get("__reduce_ex__", None)
        self.__self__ = obj
        self.active = True

    def rebind_for_replica(self, orig_obj: Any, replica: Any, memo: dict[int, Any]) -> "_GluonReduceExMethod":
        existing = memo.get(id(self))
        if existing is not None:
            return existing
        clone = object.__new__(_GluonReduceExMethod)
        memo[id(self)] = clone
        clone.had_dict_entry = self.had_dict_entry
        clone.prev_raw = (
            _gluon_rebind_callable_for_replica(self.prev_raw, orig_obj, replica, memo)
            if self.prev_raw is not None
            else None
        )
        clone.__self__ = replica if self.__self__ is orig_obj else self.__self__
        clone.active = self.active
        return clone

    def __call__(self, proto: int = 4) -> Any:
        orig = self.__self__
        if not getattr(self, "active", True):
            if self.had_dict_entry and callable(self.prev_raw):
                return self.prev_raw(proto)
            return type(orig).__reduce_ex__(orig, proto)
        in_shallow_copy = False
        f = None
        try:
            try:
                f = sys._getframe(1)
            except ValueError:
                f = None
            depth = 0
            while f is not None and depth < 8:
                if f.f_code is _py_copy.copy.__code__ and f.f_locals.get("x") is orig:
                    in_shallow_copy = True
                    break
                f = f.f_back
                depth += 1
        finally:
            f = None
        active_set = getattr(_GLUON_SHALLOW_COPY_TLS, "active", None)
        in_reentrant = active_set is not None and id(orig) in active_set
        if in_shallow_copy and (not in_reentrant):
            if active_set is None:
                active_set = set()
                _GLUON_SHALLOW_COPY_TLS.active = active_set
            active_set.add(id(orig))
            try:
                if self.had_dict_entry and callable(self.prev_raw):
                    rv = self.prev_raw(proto)
                else:
                    rv = type(orig).__reduce_ex__(orig, proto)
            finally:
                active_set.discard(id(orig))
            return (_gluon_reconstruct_shallow_copy, (orig, rv))
        if self.had_dict_entry and callable(self.prev_raw):
            return self.prev_raw(proto)
        return type(orig).__reduce_ex__(orig, proto)


class _GluonReplicateMethod:
    """Rebinds `_GluonBoundMethod`, `_GluonPrevMethodRef`, & `_W13BoundMethod` entries onto `DataParallel` replicas (#1733-6, #1882-6b, #1922-2b)."""

    def __init__(self, obj: Any) -> None:
        had = "_replicate_for_data_parallel" in obj.__dict__
        prev_raw = obj.__dict__.get("_replicate_for_data_parallel", None)
        self.__self__ = obj
        self.prev_ref = _GluonPrevMethodRef(obj, "_replicate_for_data_parallel", prev_raw, had)
        self.active = True

    def rebind_for_replica(self, orig_obj: Any, replica: Any, memo: dict[int, Any]) -> "_GluonReplicateMethod":
        existing = memo.get(id(self))
        if existing is not None:
            return existing
        clone = object.__new__(_GluonReplicateMethod)
        memo[id(self)] = clone
        clone.__self__ = replica if self.__self__ is orig_obj else self.__self__
        clone.prev_ref = self.prev_ref.rebind_for_replica(orig_obj, replica, memo)
        clone.active = self.active
        return clone

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not getattr(self, "active", True):
            return self.prev_ref(*args, **kwargs)
        orig_obj = self.__self__
        replica = self.prev_ref(*args, **kwargs)
        _gluon_register_dp_replica_mod(replica)
        memo: dict[int, Any] = {}
        for k, v in list(replica.__dict__.items()):
            rebind_fn = getattr(v, "rebind_for_replica", None)
            if callable(rebind_fn):
                new_v = rebind_fn(orig_obj, replica, memo)
                replica.__dict__[k] = new_v
                if isinstance(v, _GluonBoundMethod) and isinstance(new_v, _GluonBoundMethod):
                    root_uid = int(v._root_bm_uid if v._root_bm_uid is not None else v._bm_uid)
                    new_v._root_bm_uid = root_uid
                    _gluon_register_replica_bm_link(root_uid, new_v)
                elif hasattr(v, "_register_w13_dp_replica_bm"):
                    v._register_w13_dp_replica_bm(new_v)
            elif isinstance(v, (types.MethodType, functools.partial)) or type(v).__name__ in ("_Gen9BoundMethod", "_Gen9OrigMethodRef"):
                replica.__dict__[k] = _gluon_rebind_callable_for_replica(v, orig_obj, replica, memo)
        if "_gluon_saved_hook_objs" in replica.__dict__:
            replica.__dict__["_gluon_saved_hook_objs"] = [
                replica.__dict__[hk]
                for hk in ("_replicate_for_data_parallel", "__reduce_ex__")
                if isinstance(replica.__dict__.get(hk), (_GluonReplicateMethod, _GluonReduceExMethod))
            ]
        for owner_k in _GLUON_ALL_OWNER_KEYS:
            if owner_k in replica.__dict__:
                replica.__dict__[owner_k] = set()
        for anc_k in _GLUON_ALL_ANCHOR_KEYS:
            replica.__dict__.pop(anc_k, None)
        if isinstance(replica.__dict__.get("_eval_filter_cache", None), dict):
            replica.__dict__["_eval_filter_cache"] = {}
        for inst_k in ("_w13_installed_methods", "_gluon_installed_methods"):
            if isinstance(replica.__dict__.get(inst_k, None), dict):
                replica.__dict__[inst_k] = dict(replica.__dict__[inst_k])
        replica.__dict__.pop("_gluon_dp_ring_owner_id", None)
        replica.__dict__.pop("_w13_dp_ring_owner_id", None)
        _gluon_sync_cls_copy_hook(replica)
        return replica


class _GluonBoundMethod:
    """Picklable bound-method patch wrapper supporting `pickle.dumps` (#1617-6), `DataParallel` replication (#1733-6, #1882-6b),
    `copy.copy` (#1869-2, #1883-5a/b), non-LIFO `unpatch` chain splicing (#1580-1), & atomic read-only preflight (#1694-6)."""

    _is_bound_patch_method: bool = True

    def __init__(self, obj: Any, method_name: str, fn: Callable[..., Any]) -> None:
        had = method_name in obj.__dict__
        prev_raw = obj.__dict__.get(method_name, None)
        self.__self__ = obj
        self.__func__ = fn
        self.method_name = method_name
        self.active = True
        self._bm_uid: int = next(_GLUON_BM_SEQ)
        self._root_bm_uid: int | None = None
        self.prev_ref = _GluonPrevMethodRef(obj, method_name, prev_raw, had)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._bm_uid = next(_GLUON_BM_SEQ)
        self._root_bm_uid = None
        if isinstance(getattr(self, "__self__", None), nn.Module):
            _gluon_ensure_cls_copy_hook(self.__self__)

    def rebind_for_replica(self, orig_obj: Any, replica: Any, memo: dict[int, Any]) -> "_GluonBoundMethod":
        existing = memo.get(id(self))
        if existing is not None:
            return existing
        clone = object.__new__(_GluonBoundMethod)
        memo[id(self)] = clone
        clone.__self__ = replica if self.__self__ is orig_obj else self.__self__
        clone.__func__ = self.__func__
        clone.method_name = self.method_name
        clone.active = self.active
        clone._bm_uid = next(_GLUON_BM_SEQ)
        clone._root_bm_uid = self._root_bm_uid
        clone.prev_ref = self.prev_ref.rebind_for_replica(orig_obj, replica, memo)
        return clone

    def can_restore_on(self, obj: Any) -> bool:
        """True iff `self` is still at the top of `obj.__dict__[method_name]` or reachable through an
        `_is_bound_patch_method` / `_W13BoundMethod` chain (false iff overwritten by an unchained foreign callable)."""
        cur: Any = obj.__dict__.get(self.method_name, None)
        seen: set[int] = set()
        while cur is not None and id(cur) not in seen:
            if cur is self:
                return True
            seen.add(id(cur))
            if getattr(cur, "_is_bound_patch_method", False):
                pref = getattr(cur, "prev_ref", None)
                cur = pref.restore_raw() if (pref is not None and hasattr(pref, "restore_raw")) else None
                continue
            if type(cur).__name__ == "_W13BoundMethod":
                cur = getattr(cur, "_orig_fn", None) if bool(getattr(cur, "_had_instance_attr", False)) else None
                continue
            return False
        return False

    def restore_on(self, obj: Any) -> None:
        if self.__self__ is obj:
            self.active = False
            rbucket = _GLUON_REPLICA_BMS.pop(int(self._bm_uid), None)
            if rbucket:
                for rref in list(rbucket.values()):
                    rbm = rref()
                    if rbm is not None:
                        rbm.active = False
        top = obj.__dict__.get(self.method_name, None)
        if top is not self:
            parent: Any = top
            seen: set[int] = set()
            while parent is not None and id(parent) not in seen:
                seen.add(id(parent))
                if getattr(parent, "_is_bound_patch_method", False):
                    pref_p = getattr(parent, "prev_ref", None)
                    nxt_p = pref_p.restore_raw() if (pref_p is not None and hasattr(pref_p, "restore_raw")) else None
                    if nxt_p is self:
                        parent.prev_ref = self.prev_ref
                        _gluon_maybe_cleanup_replicate_hook(obj)
                        return
                    parent = nxt_p
                elif type(parent).__name__ == "_W13BoundMethod" and bool(getattr(parent, "_had_instance_attr", False)):
                    nxt_w = getattr(parent, "_orig_fn", None)
                    if nxt_w is self:
                        if not self.prev_ref.had_dict_entry:
                            parent._had_instance_attr = False
                            parent._orig_fn = getattr(type(obj), self.method_name)
                        else:
                            parent._orig_fn = self.prev_ref.restore_raw()
                        _gluon_maybe_cleanup_replicate_hook(obj)
                        return
                    parent = nxt_w
                else:
                    break
            _gluon_maybe_cleanup_replicate_hook(obj)
            return
        cur: Any = self
        while getattr(cur, "_is_bound_patch_method", False) and (not cur.active):
            pref = cur.prev_ref
            if not pref.had_dict_entry:
                obj.__dict__.pop(self.method_name, None)
                _gluon_maybe_cleanup_replicate_hook(obj)
                return
            nxt = pref.restore_raw()
            if getattr(nxt, "_is_bound_patch_method", False) and (not nxt.active):
                cur = nxt
                continue
            obj.__dict__[self.method_name] = nxt
            _gluon_maybe_cleanup_replicate_hook(obj)
            return

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not self.active:
            return self.prev_ref(*args, **kwargs)
        return self.__func__(self.__self__, *args, **kwargs)


def _gluon_detach_independent_root_bms(
    obj: Any,
    bm_attrs: tuple[str, ...],
    bm_rollback: list[tuple["_GluonBoundMethod", int | None, bool]] | None = None,
) -> None:
    """Detach an independently re-patched DP replica's bound methods from its ancestor's disarm set (#1869-3, #1882-7b)."""
    if isinstance(obj, nn.Module):
        _GLUON_DP_REPLICA_MODS.pop(id(obj), None)
    for ba in bm_attrs:
        bm = obj.__dict__.get(ba, None)
        if isinstance(bm, _GluonBoundMethod) and (bm._root_bm_uid is not None or not bm.active):
            prev_ruid = bm._root_bm_uid
            prev_act = bool(bm.active)
            if bm_rollback is not None:
                bm_rollback.append((bm, prev_ruid, prev_act))
            if prev_ruid is not None:
                rbucket = _GLUON_REPLICA_BMS.get(int(prev_ruid))
                if rbucket is not None:
                    rbucket.pop(int(bm._bm_uid), None)
                    if not rbucket:
                        _GLUON_REPLICA_BMS.pop(int(prev_ruid), None)
            bm._root_bm_uid = None
            bm.active = True


def _gluon_rollback_bm_detaches(bm_rollback: list[tuple["_GluonBoundMethod", int | None, bool]]) -> None:
    for bm, prev_ruid, prev_act in reversed(bm_rollback):
        bm._root_bm_uid = prev_ruid
        bm.active = prev_act
        if prev_ruid is not None:
            _gluon_register_replica_bm_link(int(prev_ruid), bm)


def _gluon_ensure_copy_and_dp_hooks(obj: Any) -> None:
    if isinstance(obj, nn.Module):
        saved_hooks = obj.__dict__.get("_gluon_saved_hook_objs")
        if not isinstance(saved_hooks, list):
            saved_hooks = []
            obj.__dict__["_gluon_saved_hook_objs"] = saved_hooks
        cur_rep = obj.__dict__.get("_replicate_for_data_parallel", None)
        if not (isinstance(cur_rep, _GluonReplicateMethod) and getattr(cur_rep, "active", True)):
            new_rep = _GluonReplicateMethod(obj)
            saved_hooks.append(new_rep)
            setattr(obj, "_replicate_for_data_parallel", new_rep)
        cur_rex = obj.__dict__.get("__reduce_ex__", None)
        if not (isinstance(cur_rex, _GluonReduceExMethod) and getattr(cur_rex, "active", True)):
            new_rex = _GluonReduceExMethod(obj)
            saved_hooks.append(new_rex)
            setattr(obj, "__reduce_ex__", new_rex)
        _gluon_ensure_cls_copy_hook(obj)


def _gluon_install_bound_method(obj: Any, method_name: str, orig_attr: str, bm_attr: str, fn: Callable[..., Any]) -> None:
    _gluon_ensure_copy_and_dp_hooks(obj)
    bm = _GluonBoundMethod(obj, method_name, fn)
    setattr(obj, orig_attr, bm.prev_ref)
    setattr(obj, bm_attr, bm)
    setattr(obj, method_name, bm)


def _gluon_call_prev(obj: Any, bm_attr: str, orig_attr: str, *args: Any, **kwargs: Any) -> Any:
    bm = getattr(obj, bm_attr, None)
    if bm is not None:
        return bm.prev_ref(*args, **kwargs)
    return getattr(obj, orig_attr)(*args, **kwargs)


def _gluon_unwrap_model_root(model: Any) -> nn.Module:
    """Unwrap outer `torch.compile` (`OptimizedModule._orig_mod`) and wrapper-only `.module` containers (#1694-6)."""
    cur = model
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if type(cur).__name__ == "OptimizedModule" and hasattr(cur, "_orig_mod"):
            cur = getattr(cur, "_orig_mod")
            continue
        if (not isinstance(cur, nn.Module)) and hasattr(cur, "module"):
            cur = getattr(cur, "module")
            continue
        if isinstance(cur, (nn.DataParallel, nn.parallel.DistributedDataParallel)) and hasattr(cur, "module"):
            cur = cur.module
            continue
        break
    return cur


def _gluon_iter_unique_modules(model: Any) -> list[nn.Module]:
    """`id()`-deduped `_modules` DFS walk safe on unhashable (`__hash__ = None`) `nn.Module` subclasses (#1804-3b)."""
    root = _gluon_unwrap_model_root(model)
    out: list[nn.Module] = []
    visited: set[int] = set()
    yielded: set[int] = set()
    stack: list[Any] = [root]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in visited:
            continue
        visited.add(id(cur))
        orig = _gluon_unwrap_model_root(cur)
        if not isinstance(orig, nn.Module):
            continue
        oid = id(orig)
        if oid not in yielded:
            yielded.add(oid)
            out.append(orig)
        visited.add(oid)
        for container in (cur, orig) if orig is not cur else (orig,):
            children = getattr(container, "_modules", None)
            if isinstance(children, dict):
                for ch in reversed(list(children.values())):
                    if ch is not None:
                        stack.append(ch)
    return out


def _gluon_prewarm_model_gpu_sr_seed(mods: list[nn.Module]) -> None:
    if (
        (not torch.cuda.is_available())
        or torch.compiler.is_compiling()
        or _gluon_in_fake_tensor_mode()
        or (not _gluon_has_up_gpu_sr_seed())
    ):
        return
    ndev = int(torch.cuda.device_count())
    if ndev <= 0:
        return
    warmed_devs: set[int] = set()
    for mod in mods:
        params = getattr(mod, "_parameters", None)
        if not isinstance(params, dict):
            continue
        for p in params.values():
            if isinstance(p, torch.Tensor) and (not _gluon_is_fake_tensor(p)) and p.is_cuda:
                d_idx = int(torch.cuda.current_device()) if p.device.index is None else int(p.device.index)
                if 0 <= d_idx < ndev and d_idx not in warmed_devs:
                    warmed_devs.add(d_idx)
                    dev = torch.device("cuda", d_idx)
                    if not _gluon_is_capturing(dev):
                        _gluon_up_gpu_sr_seed_buf(dev)


def _gluon_snapshot_module_dict(mod: nn.Module, journal: list[tuple[nn.Module, dict[str, Any]]]) -> None:
    if any(m is mod for m, _ in journal):
        return
    journal.append((mod, dict(mod.__dict__)))


def _gluon_rollback_module_dicts(journal: list[tuple[nn.Module, dict[str, Any]]]) -> None:
    for mod, prev_d in reversed(journal):
        for k in list(mod.__dict__.keys()):
            if k not in prev_d:
                mod.__dict__.pop(k, None)
        for k, v in prev_d.items():
            mod.__dict__[k] = v
        _gluon_sync_cls_copy_hook(mod)


def patch_trunk_gluon_sm103(
    model: nn.Module,
    *,
    enable_nvfp4_gluon: bool = True,
    enable_hyena_fft64_gluon: bool = True,
) -> dict[str, int]:
    """Attach Stage-2 Blackwell `sm_103` Gluon NVFP4 TMA + HyenaND `64x64` `tcgen05` speedups cleanly.

    - Idempotent, picklable (#1617-6), & cleanly reversible (both LIFO & non-LIFO, #1580-1) via `unpatch_trunk_gluon_sm103`.
    - Composes cleanly on top of `patch_trunk_gen9_q1_v2`, `patch_fa3d_fused_fp8_sdpa`, and
      `patch_hyena_640_wave10` (note: apply after `patch_hyena_640_wave10` so `512^2` uses Gluon
      while `640^2/768^2` cleanly delegates to Wave 10!).
    - Preserves `100%` original parameter IDs, separate `wq/wk/wv` for `NorOKLS(2048)`,
      BF16 cooldown (`set_fp8_enabled(False)` / `set_nvfp4_enabled(False)` / `model.eval()`), and `DDP`.
    """
    blocks_patched = 0
    hyena_patched = 0
    raw_root = _gluon_unwrap_model_root(model)
    mods = _gluon_iter_unique_modules(model)
    _gluon_prewarm_model_gpu_sr_seed(mods)
    journal: list[tuple[nn.Module, dict[str, Any]]] = []
    bm_rollback: list[tuple[_GluonBoundMethod, int | None, bool]] = []
    try:
        root_tok: _GluonOwnerToken | None = None
        if enable_nvfp4_gluon or enable_hyena_fft64_gluon:
            root_tok = _gluon_acquire_root_token(
                raw_root, "_gluon_sm103_root_anchor", "_gluon_sm103_unpatched_self_root", journal
            )
        for orig in mods:
            if isinstance(orig, VOSHybridBlock) and hasattr(orig, "_apply_norm2_mlp_pair"):
                if enable_nvfp4_gluon:
                    assert root_tok is not None
                    _gluon_snapshot_module_dict(orig, journal)
                    if not getattr(orig, "_gluon_sm103_blk_patched", False):
                        _gluon_install_bound_method(
                            orig, "_apply_norm2_mlp_pair", "_orig_gluon_apply_norm2_mlp_pair",
                            "_gluon_bm_apply_norm2_mlp_pair", _gluon_apply_norm2_mlp_pair,
                        )
                        _gluon_install_bound_method(
                            orig, "_run_norm1_qkv_pending", "_orig_gluon_run_norm1_qkv_pending",
                            "_gluon_bm_run_norm1_qkv_pending", _gluon_run_norm1_qkv_pending,
                        )
                        _gluon_install_bound_method(
                            orig, "_make_q1_wo_fn", "_orig_gluon_make_q1_wo_fn",
                            "_gluon_bm_make_q1_wo_fn", _gluon_make_q1_wo_fn,
                        )
                        _gluon_install_bound_method(
                            orig, "_make_q1_bhld_wo_fn", "_orig_gluon_make_q1_bhld_wo_fn",
                            "_gluon_bm_make_q1_bhld_wo_fn", _gluon_make_q1_bhld_wo_fn,
                        )
                        orig._gluon_sm103_blk_patched = True  # type: ignore[attr-defined]
                    _gluon_detach_independent_root_bms(
                        orig,
                        (
                            "_gluon_bm_apply_norm2_mlp_pair",
                            "_gluon_bm_run_norm1_qkv_pending",
                            "_gluon_bm_make_q1_wo_fn",
                            "_gluon_bm_make_q1_bhld_wo_fn",
                        ),
                        bm_rollback=bm_rollback,
                    )
                    owners_b = _gluon_prune_owner_set(orig.__dict__.get("_gluon_sm103_blk_owners", ()))
                    owners_b.add(root_tok)
                    orig._gluon_sm103_blk_owners = owners_b  # type: ignore[attr-defined]
                    orig._gluon_nvfp4_enabled = True  # type: ignore[attr-defined]
                    blocks_patched += 1
                elif getattr(orig, "_gluon_sm103_blk_patched", False):
                    _gluon_snapshot_module_dict(orig, journal)
                    orig._gluon_nvfp4_enabled = False  # type: ignore[attr-defined]

            if isinstance(orig, HyenaND3D) and hasattr(orig, "_forward_from_qkv"):
                if enable_hyena_fft64_gluon:
                    assert root_tok is not None
                    _gluon_snapshot_module_dict(orig, journal)
                    if not getattr(orig, "_gluon_sm103_hyena_patched", False):
                        _gluon_install_bound_method(
                            orig, "_forward_from_qkv", "_orig_gluon_forward_from_qkv",
                            "_gluon_bm_forward_from_qkv", _gluon_hyena_forward_from_qkv,
                        )
                        orig._gluon_sm103_hyena_patched = True  # type: ignore[attr-defined]
                    _gluon_detach_independent_root_bms(
                        orig, ("_gluon_bm_forward_from_qkv",), bm_rollback=bm_rollback
                    )
                    owners_h = _gluon_prune_owner_set(orig.__dict__.get("_gluon_sm103_hyena_owners", ()))
                    owners_h.add(root_tok)
                    orig._gluon_sm103_hyena_owners = owners_h  # type: ignore[attr-defined]
                    orig._gluon_hyena_fft64_enabled = True  # type: ignore[attr-defined]
                    hyena_patched += 1
                elif getattr(orig, "_gluon_sm103_hyena_patched", False):
                    _gluon_snapshot_module_dict(orig, journal)
                    orig._gluon_hyena_fft64_enabled = False  # type: ignore[attr-defined]
    except BaseException:
        _gluon_rollback_bm_detaches(bm_rollback)
        _gluon_rollback_module_dicts(journal)
        if root_tok is not None and raw_root.__dict__.get("_gluon_sm103_root_anchor") is None:
            root_tok.alive = False
        raise

    return {"blocks_patched": blocks_patched, "hyena_patched": hyena_patched}


def unpatch_trunk_gluon_sm103(model: nn.Module) -> dict[str, int]:
    """Restore original block & HyenaND3D methods cleanly without disturbing inner or outer patch layers."""
    raw_root = _gluon_unwrap_model_root(model)
    anc = raw_root.__dict__.get("_gluon_sm103_root_anchor")
    root_tok: _GluonOwnerToken | None = (
        anc.tok if (isinstance(anc, _GluonRootAnchor) and anc.matches_root(raw_root)) else None
    )
    mods = _gluon_iter_unique_modules(model)
    blk_specs = (
        ("_apply_norm2_mlp_pair", "_gluon_bm_apply_norm2_mlp_pair", "_orig_gluon_apply_norm2_mlp_pair"),
        ("_run_norm1_qkv_pending", "_gluon_bm_run_norm1_qkv_pending", "_orig_gluon_run_norm1_qkv_pending"),
        ("_make_q1_wo_fn", "_gluon_bm_make_q1_wo_fn", "_orig_gluon_make_q1_wo_fn"),
        ("_make_q1_bhld_wo_fn", "_gluon_bm_make_q1_bhld_wo_fn", "_orig_gluon_make_q1_bhld_wo_fn"),
    )
    # Phase 1: Atomic read-only preflight using the exact same classifier as Phase 2 (#1694-6, #1882-7c)
    for orig in mods:
        if getattr(orig, "_gluon_sm103_blk_patched", False):
            act_b, _ = _gluon_classify_unpatch_action(
                orig, "_gluon_sm103_blk_owners", root_tok, raw_root, "_gluon_sm103_unpatched_self_root"
            )
            if act_b == "restore":
                for m_name, bm_attr, _ in blk_specs:
                    bm = getattr(orig, bm_attr, None)
                    if bm is not None and callable(getattr(bm, "can_restore_on", None)) and (not bm.can_restore_on(orig)):
                        raise RuntimeError(
                            f"Cannot unpatch {type(orig).__name__}.{m_name}: overwritten by foreign non-chained wrapper"
                        )
        if getattr(orig, "_gluon_sm103_hyena_patched", False):
            act_h, _ = _gluon_classify_unpatch_action(
                orig, "_gluon_sm103_hyena_owners", root_tok, raw_root, "_gluon_sm103_unpatched_self_root"
            )
            if act_h == "restore":
                bm_h = getattr(orig, "_gluon_bm_forward_from_qkv", None)
                if bm_h is not None and callable(getattr(bm_h, "can_restore_on", None)) and (not bm_h.can_restore_on(orig)):
                    raise RuntimeError(
                        f"Cannot unpatch {type(orig).__name__}._forward_from_qkv: overwritten by foreign non-chained wrapper"
                    )

    # Phase 2: Commit unpatch (popping root anchor only AFTER Phase 1 succeeds!)
    raw_root.__dict__.pop("_gluon_sm103_root_anchor", None)
    blocks_unpatched = 0
    hyena_unpatched = 0
    for orig in mods:
        if getattr(orig, "_gluon_sm103_blk_patched", False):
            act_b, owners_b = _gluon_classify_unpatch_action(
                orig, "_gluon_sm103_blk_owners", root_tok, raw_root, "_gluon_sm103_unpatched_self_root"
            )
            if act_b == "drop_owner" and root_tok is not None:
                owners_b.discard(root_tok)
                orig._gluon_sm103_blk_owners = owners_b  # type: ignore[attr-defined]
                if orig is raw_root:
                    raw_root._gluon_sm103_unpatched_self_root = True  # type: ignore[attr-defined]
            elif act_b == "restore":
                for m_name, bm_attr, orig_attr in blk_specs:
                    bm = getattr(orig, bm_attr, None)
                    if bm is not None:
                        bm.restore_on(orig)
                    elif hasattr(orig, orig_attr):
                        setattr(orig, m_name, getattr(orig, orig_attr))
                for attr in (
                    "_orig_gluon_apply_norm2_mlp_pair",
                    "_orig_gluon_run_norm1_qkv_pending",
                    "_orig_gluon_make_q1_wo_fn",
                    "_orig_gluon_make_q1_bhld_wo_fn",
                    "_gluon_bm_apply_norm2_mlp_pair",
                    "_gluon_bm_run_norm1_qkv_pending",
                    "_gluon_bm_make_q1_wo_fn",
                    "_gluon_bm_make_q1_bhld_wo_fn",
                    "_gluon_sm103_blk_patched",
                    "_gluon_sm103_blk_owners",
                    "_gluon_nvfp4_enabled",
                    "_gluon_sm103_unpatched_self_root",
                ):
                    orig.__dict__.pop(attr, None)
                blocks_unpatched += 1

        if getattr(orig, "_gluon_sm103_hyena_patched", False):
            act_h, owners_h = _gluon_classify_unpatch_action(
                orig, "_gluon_sm103_hyena_owners", root_tok, raw_root, "_gluon_sm103_unpatched_self_root"
            )
            if act_h == "drop_owner" and root_tok is not None:
                owners_h.discard(root_tok)
                orig._gluon_sm103_hyena_owners = owners_h  # type: ignore[attr-defined]
                if orig is raw_root:
                    raw_root._gluon_sm103_unpatched_self_root = True  # type: ignore[attr-defined]
            elif act_h == "restore":
                bm_h = getattr(orig, "_gluon_bm_forward_from_qkv", None)
                if bm_h is not None:
                    bm_h.restore_on(orig)
                elif hasattr(orig, "_orig_gluon_forward_from_qkv"):
                    orig._forward_from_qkv = orig._orig_gluon_forward_from_qkv  # type: ignore[method-assign]
                for attr in (
                    "_orig_gluon_forward_from_qkv",
                    "_gluon_bm_forward_from_qkv",
                    "_gluon_sm103_hyena_patched",
                    "_gluon_sm103_hyena_owners",
                    "_gluon_hyena_fft64_enabled",
                    "_gluon_sm103_unpatched_self_root",
                ):
                    orig.__dict__.pop(attr, None)
                hyena_unpatched += 1

    if root_tok is not None:
        root_tok.alive = False

    return {"blocks_unpatched": blocks_unpatched, "hyena_unpatched": hyena_unpatched}


def set_gluon_sm103_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle Gluon `sm_103` acceleration on patched modules without unpatching."""
    count = 0
    for orig in _gluon_iter_unique_modules(model):
        if getattr(orig, "_gluon_sm103_blk_patched", False):
            orig._gluon_nvfp4_enabled = bool(enabled)  # type: ignore[attr-defined]
            count += 1
        if getattr(orig, "_gluon_sm103_hyena_patched", False):
            orig._gluon_hyena_fft64_enabled = bool(enabled)  # type: ignore[attr-defined]
            count += 1
    return count


__all__ = [
    "clear_gluon_caches",
    "get_gluon_compiled_kernels",
    "gluon_add_rmsnorm_nvfp4_relu2_mlp",
    "gluon_add_rmsnorm_shared_qkv_nvfp4",
    "gluon_bhld_out_proj_nvfp4",
    "gluon_hyena_fftconv2d_64",
    "gluon_nvfp4_linear",
    "is_gluon_sm103_available",
    "patch_trunk_gluon_sm103",
    "set_gluon_sm103_enabled",
    "unpatch_trunk_gluon_sm103",
]
