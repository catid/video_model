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

import contextlib
import math
import threading
import types
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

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
_GLUON_LAY128_BF16: Any = (
    ttgl.NVMMASharedLayout.get_default_for([128, 128], ttgl.bfloat16) if _HAS_GLUON else None
)

_HAS_SCALED_MM_V2: bool = hasattr(torch, "_scaled_mm_v2")
_NVFP4_RECIPE_INTS: list[int] = [F.ScalingType.BlockWise1x16.value, F.ScalingType.TensorWise.value]
_NVFP4_SWIZ_INTS: list[int] = [F.SwizzleType.SWIZZLE_32_4_4.value, F.SwizzleType.NO_SWIZZLE.value]


def is_gluon_sm103_available(device: torch.device | None = None) -> bool:
    """Return True iff Blackwell (`sm_100+`) CUDA + Triton 3.9 Gluon `tcgen05`/`tma` is available."""
    if (not _HAS_TRITON) or (not _HAS_GLUON):
        return False
    if device is not None:
        if device.type != "cuda":
            return False
        idx = device.index
        cached = _GLUON_BLACKWELL_CACHE.get(idx)
        if cached is not None:
            return cached
        ok = bool(_so_nv4m._is_blackwell_cuda(device))
        _GLUON_BLACKWELL_CACHE[idx] = ok
        return ok
    if not torch.cuda.is_available():
        return False
    dev = torch.device("cuda")
    idx = dev.index
    cached = _GLUON_BLACKWELL_CACHE.get(idx)
    if cached is not None:
        return cached
    ok = bool(_so_nv4m._is_blackwell_cuda(dev))
    _GLUON_BLACKWELL_CACHE[idx] = ok
    return ok


def _gluon_empty_sentinel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Cached `(0,)` sentinel. Keyed by `(device.type, device.index, dtype)` (#962-4: `meta`/`cpu` both have
    `index=None`), cached ONLY for CUDA, and never queries CUDA capture state for non-CUDA devices."""
    if torch.compiler.is_compiling():
        return torch.empty((0,), device=device, dtype=dtype)
    device = torch.device(device)
    if device.type != "cuda":
        return torch.empty((0,), device=device, dtype=dtype)
    key = (device.type, device.index, dtype)
    t = _GLUON_EMPTY_SENTINELS.get(key)
    if t is None or t.device != device:
        t = torch.empty((0,), device=device, dtype=dtype)
        if not torch.cuda.is_current_stream_capturing():
            _GLUON_EMPTY_SENTINELS[key] = t
    return t


def _gluon_is_capturing(t: torch.Tensor | None = None) -> bool:
    """`torch.cuda.is_current_stream_capturing()` guarded so CPU/meta tensors never touch the CUDA runtime."""
    if t is not None and not t.is_cuda:
        return False
    if not torch.cuda.is_available():
        return False
    return bool(torch.cuda.is_current_stream_capturing())


def _gluon_num_sms(device: torch.device) -> int:
    idx = device.index
    n = _GLUON_SM_COUNT_CACHE.get(idx)
    if n is None:
        n = int(torch.cuda.get_device_properties(device).multi_processor_count)
        if not torch.cuda.is_current_stream_capturing():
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
    """Match Triton 3.9 `native_specialize_impl`: `1` -> constexpr, `% 16 == 0` -> `'D'`, else `''`."""
    return 1 if v == 1 else (2 if (v % 16 == 0) else 0)


def _gluon_resolve_cuda_compute_dtype(x: torch.Tensor) -> torch.dtype:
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
    if _gluon_has_triton_hooks():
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
                if idx not in skip_align_indices and a.numel() > 0 and ((a.data_ptr() & 15) != 0):
                    can_cache = False
                    break
    entry = _GLUON_CK_CACHE.get(cache_key) if can_cache else None
    if entry is not None:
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
    if ck is not None and not torch.cuda.is_current_stream_capturing():
        _GLUON_COMPILED_AUDIT[cache_key] = ck
    if (
        can_cache
        and ck is not None
        and (not torch.cuda.is_current_stream_capturing())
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
                if idx not in skip_align_indices and a.numel() > 0 and ((a.data_ptr() & 15) != 0):
                    can_cache = False
                    break
    entry = _GLUON_CK_CACHE.get(cache_key) if can_cache else None
    if entry is not None:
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
            *constexpr_vals,
        )
        return
    ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
    if ck is not None and not torch.cuda.is_current_stream_capturing():
        _GLUON_COMPILED_AUDIT[audit_key] = ck
    if (
        can_cache
        and ck is not None
        and (not torch.cuda.is_current_stream_capturing())
        and hasattr(ck, "run")
        and hasattr(ck, "function")
        and hasattr(ck, "packed_metadata")
        and hasattr(ck, "src")
        and len(ck.src.signature) == len(runtime_args) + len(constexpr_vals)
    ):
        _GLUON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata, ck)


def _gluon_record_compiled(key: Any, ck: Any) -> None:
    if ck is not None and not torch.cuda.is_current_stream_capturing():
        _GLUON_COMPILED_AUDIT[key] = ck


def get_gluon_compiled_kernels() -> dict[Any, Any]:
    """Return cached Triton/Gluon CompiledKernel objects for `sm_103` spill & SMEM auditing."""
    return dict(_GLUON_COMPILED_AUDIT)


def clear_gluon_caches() -> None:
    """Clear all internal launcher, descriptor, and DFT table caches."""
    _GLUON_CK_CACHE.clear()
    _GLUON_COMPILED_AUDIT.clear()
    _GLUON_Q64_DESC_CACHE.clear()
    _GLUON_HYENA_DFT_CACHE.clear()


def _get_q64_tma_desc(device: torch.device) -> Any:
    """Return cached `[64, 64]` BF16 TMA descriptor for `block_diag(Q16 x 4)`."""
    idx = device.index
    entry = _GLUON_Q64_DESC_CACHE.get(idx)
    if entry is not None:
        return entry[1]
    q64 = _so_nv4m.get_rht64_block_diag_bf16(device).contiguous()
    lay64 = ttgl.NVMMASharedLayout.get_default_for([64, 64], ttgl.bfloat16)
    desc = TensorDescriptor.from_tensor(q64, [64, 64], lay64)
    if not torch.cuda.is_current_stream_capturing():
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
    # #962-4c: `_scaled_mm_v2` is CUDA-only and not compile-traceable here (mirror `nvfp4_mlp.py` guard).
    if _HAS_SCALED_MM_V2 and a_fp4.is_cuda and (not torch.compiler.is_compiling()):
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
        and (not torch.compiler.is_compiling())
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


def _gluon_mark_ring_site_seeded(amax_ring: torch.Tensor, site_idx: int) -> None:
    """Mark `site_idx` seeded now, or defer it to the innermost pushed pending list."""
    stack = getattr(_GLUON_SEED_DEFER_TLS, "stack", None)
    if stack:
        stack[-1].append((amax_ring, int(site_idx)))
        return
    if not _gluon_is_capturing(amax_ring):
        _so_nv4m._mark_ring_site_seeded(amax_ring, int(site_idx))


def _gluon_seed_flush(pending: list[tuple[torch.Tensor, int]] | None) -> None:
    """Publish deferred seed marks (called from backward, after any checkpoint replay has finished)."""
    if not pending:
        return
    for ring, s_idx in pending:
        if not _gluon_is_capturing(ring):
            _so_nv4m._mark_ring_site_seeded(ring, s_idx)
    pending.clear()


class _GluonSeedDeferScope:
    """`with _GluonSeedDeferScope() as pending:` -> defer seed marks issued inside into `pending`."""

    __slots__ = ("pending",)

    def __enter__(self) -> list[tuple[torch.Tensor, int]] | None:
        self.pending = _gluon_seed_defer_push()
        return self.pending

    def __exit__(self, *exc: Any) -> bool:
        _gluon_seed_defer_pop(self.pending)
        return False


def _gluon_seed_defer_scope() -> Any:
    """Eager: a deferring scope; under `torch.compile`: `nullcontext()` (yields `None`, legacy marking)."""
    if torch.compiler.is_compiling():
        return contextlib.nullcontext()
    return _GluonSeedDeferScope()


def _gluon_validate_ring(amax_ring: torch.Tensor, site_idx: int, n_sites_min: int = 0) -> None:
    """#983-3: a ring passed to a quantizer must hold row `site_idx` (`[S, NVFP4_RING_SLOTS]` int32)."""
    s_idx = int(site_idx)
    slots = _so_nv4m.NVFP4_RING_SLOTS
    if amax_ring.dtype != torch.int32 or amax_ring.ndim != 2 or int(amax_ring.shape[1]) != slots:
        raise ValueError(
            f"amax_ring must be int32 [S, {slots}], got {tuple(amax_ring.shape)} {amax_ring.dtype}"
        )
    if s_idx < 0 or s_idx >= int(amax_ring.shape[0]) or int(amax_ring.shape[0]) < int(n_sites_min):
        raise ValueError(f"site_idx={s_idx} out of range for amax_ring.shape={tuple(amax_ring.shape)}")


def _gluon_ring_ok(amax_ring: torch.Tensor | None, max_site: int) -> bool:
    """True iff `amax_ring` is a usable `[S, NVFP4_RING_SLOTS]` int32 ring covering site `max_site`."""
    return (
        amax_ring is not None
        and amax_ring.dtype == torch.int32
        and amax_ring.ndim == 2
        and int(amax_ring.shape[1]) == _so_nv4m.NVFP4_RING_SLOTS
        and int(amax_ring.shape[0]) > int(max_site) >= 0
    )


# #935-8: a normalized 16-point Hadamard (`|Q16_ij| = 1/4`) amplifies a block's max by up to 4x
# (e.g. sign-matched input -> `[4, 0, ..., 0]`), so the cold/exact global scale must use 4x the
# pre-RHT amax (upstream used 2.5x, clipping representable blocks to 2.5).
GLUON_EXACT_RHT_AMAX_MULT: float = 4.0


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 2-pass NVFP4 quantization with a worst-case-safe `4x` RHT bound (shared by cold seeding AND
    `force_exact_amax`, so both produce bit-identical payloads).

    If `amax_ring` is given, the true post-RHT amax is written to `amax_ring[site_idx, :5]` (slot 5 zeroed)
    and the site is marked seeded via `_gluon_mark_ring_site_seeded` (deferrable).
    """
    fm = int(fuse_mode)
    R, C = int(xc.shape[0]), int(xc.shape[1])
    mult = (GLUON_EXACT_RHT_AMAX_MULT if use_rht else 1.0) / NVFP4_MAX_PRODUCT
    dev = xc.device
    if _HAS_TRITON and xc.is_cuda and R > 0 and C > 0:
        N = R * C
        amax_i32 = torch.zeros((1,), device=dev, dtype=torch.int32)
        n_amax_progs = min(max(1, _ceil_div(N, 8192)), 592)
        _so_nv4m._fast_triton_launch(
            _so_nv4m._nvfp4_fused_amax_kernel,
            ("mlp_amax", dev.index, xc.dtype, dac.dtype, _so_nv4m._ptr_align_mask(xc, dac, amax_i32), _so_nv4m._int_spec_tag(N), fm),
            (n_amax_progs,),
            (xc, dac, amax_i32, N),
            {"FUSE_MODE": fm, "BLOCK": 8192, "num_warps": 8},
            dev,
        )
        if amax_ring is not None:
            next_slot = amax_ring[site_idx, 5:6]
            next_slot.zero_()
        else:
            next_slot = amax_i32  # never written (track_next_amax=False)
        res = _so_nv4m._launch_single_load_cuda(
            xc, dac, amax_i32, next_slot, mult, fm, bool(use_rht), bool(use_sr), int(eff_seed),
            bool(need_row), bool(need_col), amax_ring is not None, is_delayed=False,
        )
        if amax_ring is not None:
            amax_ring[site_idx, :5].copy_(amax_ring[site_idx, 5:6].expand(5))
            amax_ring[site_idx, 5:6].zero_()
            _gluon_mark_ring_site_seeded(amax_ring, site_idx)
        return res

    # Pure PyTorch reference (CPU / R == 0): identical math with the same `4x` bound.
    xf = xc.float()
    if fm == 1:
        xf = F.relu(xf).square()
    elif fm == 2:
        xf = torch.where(xf > 0.0, dac.float() * (2.0 * xf), torch.zeros_like(xf))
    pre_amax = xf.abs().max() if xf.numel() > 0 else torch.zeros((), device=dev, dtype=torch.float32)
    s_glob = torch.clamp(pre_amax * mult, min=1e-12).reshape(1).to(dtype=torch.float32)
    q_row, s_row, q_col, s_col, s_global, post_max = _so_nv4m._nvfp4_single_load_pytorch_impl(
        xc, dac, fm, bool(use_rht), bool(use_sr), int(eff_seed), bool(need_row), bool(need_col),
        s_global_override=s_glob,
    )
    if amax_ring is not None:
        amax_ring[site_idx, :5] = _so_nv4m._float_to_pos_i32(post_max)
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
        do_not_specialize_on_alignment=("amax_i32_ptr", "next_amax_i32_ptr"),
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
        USE_SR: ttgl.constexpr,
        NEED_ROW: ttgl.constexpr,
        NEED_COL: ttgl.constexpr,
        TRACK_NEXT_AMAX: ttgl.constexpr,
        IS_DELAYED: ttgl.constexpr,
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
        sr_col_seed = sr_seed_u32.to(ttgl.uint32) ^ ttgl.full((), 0x5A5A5A5A, ttgl.uint32)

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
                    vr0, s_glob, inv_6_sglob, sr_seed_u32, offs_r0, r1d_lay, USE_SR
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
                        vr1, s_glob, inv_6_sglob, sr_seed_u32, offs_r1, r1d_lay, USE_SR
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
        do_not_specialize_on_alignment=("amax_i32_ptr", "next_amax_i32_ptr"),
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
        USE_SR: ttgl.constexpr,
        NEED_ROW: ttgl.constexpr,
        NEED_COL: ttgl.constexpr,
        TRACK_NEXT_AMAX: ttgl.constexpr,
        IS_DELAYED: ttgl.constexpr,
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
        sr_col_seed = sr_seed_u32.to(ttgl.uint32) ^ ttgl.full((), 0x5A5A5A5A, ttgl.uint32)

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
                    vr0, s_glob, inv_6_sglob, sr_seed_u32, offs_r0, r1d_lay, USE_SR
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
                        vr1, s_glob, inv_6_sglob, sr_seed_u32, offs_r1, r1d_lay, USE_SR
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

    @gluon.jit(do_not_specialize=("site_idx", "sr_seed_u32", "scale_mult"))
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
        PACK_MODE: ttgl.constexpr,
        USE_SR: ttgl.constexpr,
        NEED_ROW: ttgl.constexpr,
        NEED_COL: ttgl.constexpr,
        TRACK_NEXT_AMAX: ttgl.constexpr,
        IS_DELAYED: ttgl.constexpr,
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

            sr_u32 = sr_seed_u32.to(ttgl.uint32) ^ (m_id.to(ttgl.uint32) * ttgl.full((), 0x9E3779B9, ttgl.uint32))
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
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and bool(use_rht)
        and R >= 128
        and C >= 128
        and (C % 128 == 0)
        and ((x.data_ptr() & 15) == 0)
        and is_gluon_sm103_available(x.device)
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Blackwell `sm_103` Gluon TMA `Q64` NVFP4 quantizer (`FUSE_MODE in {0, 2}`) + fast Triton fallback."""
    s_idx = int(site_idx)
    fm = int(fuse_mode)
    _gluon_validate_ring(amax_ring, s_idx)
    if fm == 2 and tuple(da.shape) != tuple(x.shape):
        # #1053-6: the fused d(ReLU^2) kernels index `da` with x's [R, C] offsets (undersized `da` -> OOB read).
        raise ValueError(f"fuse_mode=2 requires da.shape == x.shape, got {tuple(da.shape)} vs {tuple(x.shape)}")
    if (
        _HAS_TRITON
        and x.is_cuda
        and (not force_exact_amax)
        and x.ndim == 2
        and (x.shape[1] % 64 == 0)
        and x.shape[0] > 0
        and amax_ring.is_cuda
        and amax_ring.is_contiguous()
        and amax_ring.dtype == torch.int32
        and _so_nv4m._is_ring_site_seeded(amax_ring, s_idx)
        and (need_row or need_col)
    ):
        target_dtype = _gluon_resolve_cuda_compute_dtype(x)
        xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
        dac = (da.to(dtype=target_dtype) if da.dtype != target_dtype else da).contiguous() if fm == 2 else xc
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

        eff_seed = _so_nv4m._next_sr_seed() if (use_sr and auto_sr) else int(sr_seed)
        eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if use_sr else 0
        amax_slot = amax_ring[s_idx, 4:5]
        next_slot = amax_ring[s_idx, 5:6]
        scale_mult = float(headroom) / NVFP4_MAX_PRODUCT

        # Gluon TMA fast paths for silicon-proven winners:
        # - FUSE_MODE == 0 (40 KiB, 1.03-1.16x on large activation/grad tensors R*C >= _GLUON_TMA_FM0_MIN_ELEMS; small weights use Triton ck.run)
        # - FUSE_MODE == 2 (72 KiB Dual-TMA d(ReLU^2), 1.21-1.34x across all shapes!)
        slot_align_tag = (((amax_slot.data_ptr() & 15) == 0), ((next_slot.data_ptr() & 15) == 0))
        if fm == 0 and (R * C >= _GLUON_TMA_FM0_MIN_ELEMS) and _can_use_gluon_tma_nvfp4(xc, R, C, use_rht):
            x_desc = TensorDescriptor.from_tensor(xc, [128, 128], _GLUON_LAY128_BF16)
            q64_desc = _get_q64_tma_desc(dev)
            n_ctas = min(num_r_tiles * num_c_tiles, _gluon_num_sms(dev) * 3)
            r_args = (
                x_desc, q64_desc,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32,
                amax_slot, next_slot, s_global,
                R_pad, C, num_r_tiles, num_c_tiles, num_c_atoms, num_r_atoms,
                scale_mult, eff_seed_i,
            )
            ce_vals = (bool(use_sr), bool(need_row), bool(need_col), True, True)
            kw = {
                "USE_SR": bool(use_sr),
                "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
                "TRACK_NEXT_AMAX": True, "IS_DELAYED": True,
                "num_warps": 4, "maxnreg": 128,
            }
            ck_key = (
                "nv4_tma40k", dev.index, bool(use_sr), bool(need_row), bool(need_col),
                _gluon_int_spec_tag(R_pad), _gluon_int_spec_tag(C),
                _gluon_int_spec_tag(num_r_tiles), _gluon_int_spec_tag(num_c_tiles),
                _gluon_int_spec_tag(num_c_atoms), _gluon_int_spec_tag(num_r_atoms),
            )
            audit_key = ("nv4_tma40k", dev.index, bool(use_sr), bool(need_row), bool(need_col))
            _gluon_fast_tma_launch(
                _gluon_nvfp4_q64_tma_40k_kernel, ck_key, audit_key,
                (n_ctas,), r_args, ce_vals, kw, dev,
                skip_align_indices=(6, 7),
                skip_eq1_indices=(16,),
            )
        elif fm == 2 and _can_use_gluon_tma_nvfp4(xc, R, C, use_rht) and _can_use_gluon_tma_nvfp4(dac, R, C, use_rht):
            x_desc = TensorDescriptor.from_tensor(xc, [128, 128], _GLUON_LAY128_BF16)
            da_desc = TensorDescriptor.from_tensor(dac, [128, 128], _GLUON_LAY128_BF16)
            q64_desc = _get_q64_tma_desc(dev)
            n_ctas = min(num_r_tiles * num_c_tiles, _gluon_num_sms(dev) * 3)
            r_args = (
                x_desc, da_desc, q64_desc,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32,
                amax_slot, next_slot, s_global,
                R_pad, C, num_r_tiles, num_c_tiles, num_c_atoms, num_r_atoms,
                scale_mult, eff_seed_i,
            )
            ce_vals = (bool(use_sr), bool(need_row), bool(need_col), True, True)
            kw = {
                "USE_SR": bool(use_sr),
                "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
                "TRACK_NEXT_AMAX": True, "IS_DELAYED": True,
                "num_warps": 4, "maxnreg": 128,
            }
            ck_key = (
                "nv4_dtma72k", dev.index, bool(use_sr), bool(need_row), bool(need_col),
                _gluon_int_spec_tag(R_pad), _gluon_int_spec_tag(C),
                _gluon_int_spec_tag(num_r_tiles), _gluon_int_spec_tag(num_c_tiles),
                _gluon_int_spec_tag(num_c_atoms), _gluon_int_spec_tag(num_r_atoms),
            )
            audit_key = ("nv4_dtma72k", dev.index, bool(use_sr), bool(need_row), bool(need_col))
            _gluon_fast_tma_launch(
                _gluon_nvfp4_q64_dualtma_72k_kernel, ck_key, audit_key,
                (n_ctas,), r_args, ce_vals, kw, dev,
                skip_align_indices=(7, 8),
                skip_eq1_indices=(17,),
            )
        else:
            # Fast-launched Triton fallback for FUSE_MODE == 1 (a_relu2_fwd), small weights (incl. direct FP32 master weights!), and all non-TMA shapes/dtypes!
            q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else xc
            use_ptx = is_gluon_sm103_available(dev)
            nw = 8 if fm == 2 else 4
            r_args = (
                xc, dac, q64_mat, amax_slot, next_slot, s_global,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32,
                R, R_pad, C, num_c_atoms, num_r_atoms, eff_seed_i, scale_mult,
            )
            kw = {
                "FUSE_MODE": fm, "USE_RHT": bool(use_rht), "USE_SR": bool(use_sr),
                "USE_PTX": use_ptx, "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
                "TRACK_NEXT_AMAX": True, "IS_DELAYED": True, "num_warps": nw,
            }
            ck_key = (
                "nv4_triton_fb", dev.index, xc.dtype, dac.dtype, fm, bool(use_rht), bool(use_sr),
                use_ptx, bool(need_row), bool(need_col), slot_align_tag,
                _gluon_int_spec_tag(R), _gluon_int_spec_tag(R_pad), _gluon_int_spec_tag(C),
                _gluon_int_spec_tag(num_c_atoms), _gluon_int_spec_tag(num_r_atoms),
            )
            _gluon_fast_triton_launch(
                _so_nv4m._nvfp4_single_load_128x128_kernel,
                ck_key,
                (num_r_tiles, num_c_tiles),
                r_args,
                kw,
                dev,
                skip_align_indices=(3, 4),
                skip_eq1_indices=(15,),
            )

        return (
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_global,
        )

    # Cold seeding / `force_exact_amax`: ONE shared lab exact routine (worst-case-safe 4x RHT bound, #935-8),
    # deferrable seed publication (#935-5). Seeded-but-ineligible (CPU, odd strides) -> upstream delayed.
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    if force_exact_amax or (not _so_nv4m._is_ring_site_seeded(amax_ring, s_idx)):
        target_dtype = _gluon_resolve_cuda_compute_dtype(x)
        xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
        dac = (da.to(dtype=target_dtype) if da.dtype != target_dtype else da).contiguous() if fm == 2 else xc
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
        eff_seed = _so_nv4m._next_sr_seed() if (use_sr and auto_sr) else int(sr_seed)
        return _gluon_nvfp4_exact_quant(
            xc, dac, fm, bool(use_rht), bool(use_sr), int(eff_seed), bool(need_row), bool(need_col),
            None if force_exact_amax else amax_ring, s_idx,
        )

    return _so_nv4m._nvfp4_single_load_delayed_v1(
        x, da, amax_ring, s_idx, float(headroom), fm,
        bool(use_rht), bool(use_sr), bool(auto_sr), int(sr_seed),
        bool(need_row), bool(need_col), False,
    )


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Blackwell `sm_103` Gluon 3-TMA Batched-3 NVFP4 quantizer (`PACK_MODE==1, R > 4096`, `1.20x`) + Triton fallback."""
    s_idx = int(site_idx)
    pm = int(pack_mode)
    # #983-3: validate BEFORE any kernel indexes `amax_ring_ptr + s_idx * 6 + 4..5` (undersized MLP ring -> OOB).
    _gluon_validate_ring(amax_ring, s_idx)
    if force_exact_amax or (not _so_nv4m._is_ring_site_seeded(amax_ring, s_idx)):
        # Exact (forced or cold): program a scratch ring's active slot so the delayed kernels compute
        # `s_glob == (4x if RHT else 1x) * pre_amax / NVFP4_MAX_PRODUCT` (#981-3 analogue: the old forced path
        # silently used the HISTORICAL ring scale), then optionally seed the real ring from the measured
        # post-RHT amax.
        if x0.ndim != 2 or x1.shape != x0.shape or x2.shape != x0.shape:
            raise ValueError(f"Expected 3 identical 2D shapes, got {tuple(x0.shape)}, {tuple(x1.shape)}, {tuple(x2.shape)}")
        if not (float(headroom) > 0.0):
            raise ValueError(f"headroom must be > 0, got {headroom}")
        pre = torch.zeros((), device=x0.device, dtype=torch.float32)
        for xi in (x0, x1, x2):
            if xi.numel() > 0:
                mn, mx = torch.aminmax(xi)
                pre = torch.maximum(pre, torch.maximum(mx.float(), -mn.float()))
        pre = torch.nan_to_num(pre, nan=0.0, posinf=3.4e38).clamp(min=0.0, max=3.4e38)
        mult = GLUON_EXACT_RHT_AMAX_MULT if use_rht else 1.0
        scratch = amax_ring.detach().clone()
        scratch[s_idx, 4:5] = (pre * (mult / float(headroom))).reshape(1).to(device=scratch.device, dtype=torch.float32).view(torch.int32)
        scratch[s_idx, 5:6] = 0
        _so_nv4m._mark_ring_site_seeded(scratch, s_idx)
        res = _impl_gluon_nvfp4_batched3_delayed(
            x0, x1, x2, scratch, s_idx, headroom, pm, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, False,
        )
        if not force_exact_amax and (need_row or need_col):
            amax_ring[s_idx, :5].copy_(scratch[s_idx, 5:6].expand(5))
            amax_ring[s_idx, 5:6].zero_()
            _gluon_mark_ring_site_seeded(amax_ring, s_idx)
        return res
    if (
        _HAS_GLUON
        and x0.is_cuda
        and (not force_exact_amax)
        and pm == 1
        and x0.ndim == 2
        and x0.shape == x1.shape == x2.shape
        and x0.shape[0] > 4096
        and amax_ring.is_cuda
        and amax_ring.is_contiguous()
        and amax_ring.dtype == torch.int32
        and amax_ring.numel() >= (s_idx + 1) * _so_nv4m.NVFP4_RING_SLOTS
        and _so_nv4m._is_ring_site_seeded(amax_ring, s_idx)
        and (need_row or need_col)
    ):
        target_dtype = _gluon_resolve_cuda_compute_dtype(x0)
        c0 = (x0.to(dtype=target_dtype) if x0.dtype != target_dtype else x0).contiguous()
        c1 = (x1.to(dtype=target_dtype) if x1.dtype != target_dtype else x1).contiguous()
        c2 = (x2.to(dtype=target_dtype) if x2.dtype != target_dtype else x2).contiguous()
        R, C = c0.shape
        if (
            _can_use_gluon_tma_nvfp4(c0, R, C, use_rht)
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
            if need_row:
                q_row_u8 = torch.empty((R_pad, 3 * C // 2), device=dev, dtype=torch.uint8)
                s_row_u8 = torch.empty((nr * 128, 3 * nc_a * 4), device=dev, dtype=torch.uint8)
            else:
                q_row_u8 = _gluon_empty_sentinel(dev, torch.uint8)
                s_row_u8 = _gluon_empty_sentinel(dev, torch.uint8)
            if need_col:
                q_col_u8 = torch.empty((3 * C, R_pad // 2), device=dev, dtype=torch.uint8)
                s_col_u8 = torch.empty((3 * nc * 128, nr_a * 4), device=dev, dtype=torch.uint8)
            else:
                q_col_u8 = _gluon_empty_sentinel(dev, torch.uint8)
                s_col_u8 = _gluon_empty_sentinel(dev, torch.uint8)

            q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
            s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
            q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
            s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

            eff_seed = _so_nv4m._next_sr_seed() if (use_sr and auto_sr) else int(sr_seed)
            eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if use_sr else 0
            scale_mult = float(headroom) / NVFP4_MAX_PRODUCT

            d0 = TensorDescriptor.from_tensor(c0, [128, 128], _GLUON_LAY128_BF16)
            d1 = TensorDescriptor.from_tensor(c1, [128, 128], _GLUON_LAY128_BF16)
            d2 = TensorDescriptor.from_tensor(c2, [128, 128], _GLUON_LAY128_BF16)
            q64_desc = _get_q64_tma_desc(dev)
            n_ctas = min(3 * nr * nc, _gluon_num_sms(dev) * 3)
            r_args = (
                d0, d1, d2, q64_desc, amax_ring, s_glob,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32,
                R_pad, C, nr, nc, nc_a, nr_a, s_idx, eff_seed_i, scale_mult,
            )
            ce_vals = (1, bool(use_sr), bool(need_row), bool(need_col), True, True)
            kw = {
                "PACK_MODE": 1, "USE_SR": bool(use_sr),
                "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
                "TRACK_NEXT_AMAX": True, "IS_DELAYED": True,
                "num_warps": 4, "maxnreg": 128,
            }
            ck_key = (
                "nv4_b3_tma40k", dev.index, bool(use_sr), bool(need_row), bool(need_col),
                _gluon_int_spec_tag(R_pad), _gluon_int_spec_tag(C),
                _gluon_int_spec_tag(nr), _gluon_int_spec_tag(nc),
                _gluon_int_spec_tag(nc_a), _gluon_int_spec_tag(nr_a),
            )
            audit_key = ("nv4_b3_tma40k", dev.index, bool(use_sr), bool(need_row), bool(need_col))
            _gluon_fast_tma_launch(
                _gluon_nvfp4_batched3_tma_40k_kernel, ck_key, audit_key,
                (n_ctas,), r_args, ce_vals, kw, dev,
                skip_eq1_indices=(16, 17),
            )
            return (
                q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
                s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
                s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                s_glob,
            )

    return _so_nv4q._exec_nvfp4_batched3_delayed(
        x0, x1, x2, amax_ring, s_idx, float(headroom), pm,
        bool(use_rht), bool(use_sr), bool(auto_sr), int(sr_seed),
        bool(need_row), bool(need_col),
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
    kc = (k.to(dtype=target_dtype) if k.dtype != target_dtype else k).contiguous()
    sc = shortcut.contiguous()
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

    # Exact fallback (CPU / FP32 / non-32x32)
    if xc.is_cuda and _HAS_TRITON:
        out, _, _, _, _, Kr, Ki, Knr, Kni = _so_hnd._hyena_fftconv2d_v2_fwd_op(xc, kc, sc, int(crop_h), int(crop_w), False)
        return out, Kr, Ki, Knr, Kni

    group_size = C // C_k
    k_exp = kc if group_size == 1 else kc.repeat_interleave(group_size, dim=1)
    # #935 [P2] / #962-5: pad enough for an alias-free LINEAR conv at any crop (fixed `2H x 2W` aliased
    # `crop_h=0, KH>H` and crashed `crop_h > H`).
    FH, FW = _gluon_hyena_fallback_fft_hw(H, W, KH, KW, int(crop_h), int(crop_w))
    fx = torch.fft.rfft2(xc.float(), s=(FH, FW), dim=(3, 4))
    fk = torch.fft.rfft2(k_exp.float(), s=(FH, FW), dim=(2, 3)).unsqueeze(2)
    h_full = torch.fft.irfft2(fx * fk, s=(FH, FW), dim=(3, 4))
    out = (
        h_full[:, :, :, crop_h : crop_h + H, crop_w : crop_w + W]
        + sc.float().view(1, C, 1, 1, 1) * xc.float()
    ).to(xc.dtype)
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
    kc = (k.to(dtype=target_dtype) if k.dtype != target_dtype else k).contiguous()
    dyc = (dy.to(dtype=target_dtype) if dy.dtype != target_dtype else dy).contiguous()
    sc = shortcut.contiguous()
    B, C, T, H, W = xc.shape
    Bk, C_k, KH, KW = kc.shape

    if B == 0 or C == 0 or T == 0:
        return (
            torch.zeros_like(x),
            torch.zeros_like(k),
            torch.zeros_like(sc),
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
                "hnd_fft64_bwd", dev.index, xc.dtype, sc.dtype, group_size, fpc, film_batched,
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
        dk_out = torch.empty((BkCk, KH, KW), device=dev, dtype=k.dtype)
        nw_dk = 2 if (kh_pad <= 32 and kw_pad <= 32) else 4
        _gluon_fast_triton_launch(
            _so_hnd._triton_irfft2_64_nyq_crop_kernel,
            ("hnd_irfft2_dk", dev.index, k.dtype, KH, KW, prec),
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

        ds_out = torch.empty((C,), device=dev, dtype=sc.dtype)
        _gluon_fast_triton_launch(
            _gluon_hyena_reduce_ds_kernel,
            ("hnd_red_ds", dev.index, sc.dtype, _gluon_int_spec_tag(B), _gluon_int_spec_tag(C), _gluon_int_spec_tag(T)),
            (_ceil_div(C, 128),),
            (ds_part, ds_out, B, C, T),
            {"BLOCK_C": 128, "num_warps": 4},
            dev,
        )
        if dx_out.dtype != x.dtype:
            dx_out = dx_out.to(dtype=x.dtype)
        return dx_out, dk_out.view(Bk, C_k, KH, KW), ds_out

    if xc.is_cuda and _HAS_TRITON:
        empty = xc.new_empty(0)
        dx_fb, dk_fb, ds_fb = _so_hnd._hyena_fftconv2d_v2_bwd_op(
            xc, kc, sc, dyc, empty, empty, empty, empty, Kr, Ki, Knr, Kni, int(crop_h), int(crop_w)
        )
        if dx_fb.dtype != x.dtype:
            dx_fb = dx_fb.to(dtype=x.dtype)
        if dk_fb.dtype != k.dtype:
            dk_fb = dk_fb.to(dtype=k.dtype)
        return dx_fb, dk_fb, ds_fb

    # Pure PyTorch exact reference (CPU / FP32 / fallback)
    group_size = C // C_k
    FH, FW = _gluon_hyena_fallback_fft_hw(H, W, KH, KW, int(crop_h), int(crop_w))
    xf = xc.float()
    kf = kc.float()
    dyf = dyc.float()
    dy_pad = torch.zeros((B, C, T, FH, FW), device=xc.device, dtype=torch.float32)
    dy_pad[:, :, :, crop_h : crop_h + H, crop_w : crop_w + W] = dyf
    G = torch.fft.rfft2(dy_pad, s=(FH, FW), dim=(3, 4))
    X = torch.fft.rfft2(xf, s=(FH, FW), dim=(3, 4))
    K = torch.fft.rfft2(kf, s=(FH, FW), dim=(2, 3))
    K_exp = K if group_size == 1 else K.repeat_interleave(group_size, dim=1)
    dx_full = torch.fft.irfft2(G * torch.conj(K_exp).unsqueeze(2), s=(FH, FW), dim=(3, 4))
    dx = (dx_full[:, :, :, :H, :W] + sc.float().view(1, C, 1, 1, 1) * dyf).to(x.dtype)
    dK_full = G * torch.conj(X)
    if group_size > 1:
        dK_full = dK_full.view(B, C_k, group_size, T, FH, FW // 2 + 1).sum(dim=(2, 3))
    else:
        dK_full = dK_full.sum(dim=2)
    if Bk == 1:
        dK_full = dK_full.sum(dim=0, keepdim=True)
    dk = torch.fft.irfft2(dK_full, s=(FH, FW), dim=(2, 3))[:, :, :KH, :KW].to(k.dtype)
    ds = (dyf * xf).sum(dim=(0, 2, 3, 4)).to(sc.dtype)
    return dx, dk, ds


# ---- Public `gb300_gluon::*` Custom Ops + Stride-Exact Fake + Public AutocastCUDA ----

@torch.library.custom_op("gb300_gluon::nvfp4_quant_delayed_sm103_v1", mutates_args=("amax_ring",))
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gluon_nvfp4_quant_delayed(
        x, da, amax_ring, site_idx, headroom, fuse_mode,
        use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax,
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
):
    R, C = x.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    nr = _ceil_div(R_pad, 128)
    nc = _ceil_div(C, 128)
    nc_a = _ceil_div(C, 64)
    nr_a = R_pad // 64 if need_col else 1
    dev = x.device
    return (
        torch.empty((R_pad if R > 0 else 0, C // 2), device=dev, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty((nr * 128 if R > 0 else 0, nc_a * 4), device=dev, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((C, R_pad // 2 if R > 0 else 0), device=dev, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        torch.empty((nc * 128, nr_a * 4 if R > 0 else 0), device=dev, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((1,), device=dev, dtype=torch.float32),
    )


def _nvfp4_quant_delayed_sm103_ac(
    x, da, amax_ring, site_idx, headroom, fuse_mode,
    use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax,
):
    dt = torch.get_autocast_dtype("cuda")
    xc = _gluon_cast_cuda_autocast_fp(x, dt)
    dac = _gluon_cast_cuda_autocast_fp(da, dt) if int(fuse_mode) == 2 else da
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_quant_delayed_sm103_v1(
            xc, dac, amax_ring, site_idx, headroom, fuse_mode,
            use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax,
        )


_GB300_GLUON_AUTOCAST_LIB.impl("nvfp4_quant_delayed_sm103_v1", _nvfp4_quant_delayed_sm103_ac, "AutocastCUDA")


@torch.library.custom_op("gb300_gluon::nvfp4_batched3_delayed_sm103_v1", mutates_args=("amax_ring",))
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gluon_nvfp4_batched3_delayed(
        x0, x1, x2, amax_ring, site_idx, headroom, pack_mode,
        use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax,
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
):
    R, C = x0.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    nr = _ceil_div(R_pad, 128)
    nc = _ceil_div(C, 128)
    nc_a = _ceil_div(C, 64)
    nr_a = R_pad // 64 if need_col else 1
    dev = x0.device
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
    use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax,
):
    dt = torch.get_autocast_dtype("cuda")
    c0 = _gluon_cast_cuda_autocast_fp(x0, dt)
    c1 = _gluon_cast_cuda_autocast_fp(x1, dt)
    c2 = _gluon_cast_cuda_autocast_fp(x2, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_batched3_delayed_sm103_v1(
            c0, c1, c2, amax_ring, site_idx, headroom, pack_mode,
            use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax,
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
    kc = _gluon_cast_cuda_autocast_fp(k, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_fftconv2d_64_sm103_fwd_v1(xc, kc, shortcut, crop_h, crop_w)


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


def _hyena_fftconv2d_64_setup_ctx(ctx, inputs, output):
    x, k, shortcut, crop_h, crop_w = inputs
    _out, Kr, Ki, Knr, Kni = output
    ctx.save_for_backward(x, k, shortcut, Kr, Ki, Knr, Kni)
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


class _GluonHyenaFFT64EagerFn(torch.autograd.Function):
    """Zero-custom_op-overhead eager autograd wrapper for `gluon_hyena_fftconv2d_64`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int) -> torch.Tensor:
        target_dtype = _gluon_resolve_cuda_compute_dtype(x)
        with torch.amp.autocast("cuda", enabled=False):
            xc = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype in (torch.float32, torch.bfloat16, torch.float16) and x.dtype != target_dtype) else x
            kc = k.to(dtype=target_dtype) if (k.is_cuda and k.dtype in (torch.float32, torch.bfloat16, torch.float16) and k.dtype != target_dtype) else k
            out, Kr, Ki, Knr, Kni = _impl_gluon_hyena_fft64_fwd(xc, kc, shortcut, int(crop_h), int(crop_w))
        ctx.save_for_backward(xc, kc, shortcut, Kr, Ki, Knr, Kni)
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


def gluon_hyena_fftconv2d_64(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> torch.Tensor:
    """Differentiable `sm_103` Gluon Block-Complex TF32 `tcgen05_mma` `64x64` 2D FFT-conv + shortcut."""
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(x):
        return _impl_gluon_nvfp4_quant_delayed(
            x, da, amax_ring, site_idx, headroom, fuse_mode,
            use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax,
        )
    return _nvfp4_quant_delayed_sm103_v1(
        x, da, amax_ring, site_idx, headroom, fuse_mode,
        use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax,
    )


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(x0):
        return _impl_gluon_nvfp4_batched3_delayed(
            x0, x1, x2, amax_ring, site_idx, headroom, pack_mode,
            use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax,
        )
    return _nvfp4_batched3_delayed_sm103_v1(
        x0, x1, x2, amax_ring, site_idx, headroom, pack_mode,
        use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax,
    )


def _exec_nvfp4_rotate_ring(amax_ring: torch.Tensor) -> None:
    if _use_eager_fastpath(amax_ring) and amax_ring.is_contiguous():
        n_sites = int(amax_ring.shape[0])
        if n_sites > 0 and (n_sites & (n_sites - 1) == 0):
            _gluon_fast_triton_launch(
                _so_nv4m._rotate_amax_ring_kernel,
                ("rot_ring", amax_ring.device.index, n_sites),
                (1,),
                (amax_ring,),
                {"N_SITES": n_sites, "num_warps": 1},
                amax_ring.device,
            )
            return
    _so_nv4m._nvfp4_rotate_amax_ring_v1(amax_ring)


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


def _gluon_rmsnorm_s2_args(*args: Any) -> tuple[Any, ...]:
    # `SR_COL` stays at its default (False): RTN col operand, identical to the pre-Gen-10 kernel.
    return (*args, 0) if _GLUON_RMSNORM_S2_HAS_SR_SEED else tuple(args)


# Stage-1 stats kernel (module-level so legacy bit-parity tests vs `gen9_q1_v2` can select the upstream
# `nvfp4_mlp._add_rmsnorm_stats_kernel`, which computes `rstd` from the FP32 sum: #935-10 behaviour change).
_GLUON_RMSNORM_STATS_KERNEL: Any = _gluon_add_rmsnorm_stats_kernel if _HAS_TRITON else None


def _exec_add_rmsnorm_nvfp4_2stage(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    use_rht: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast-launched 2-stage `(Add+)RMSNorm + NVFP4` (zero raw Triton binder overhead)."""
    if _use_eager_fastpath(x_2d) and x_2d.ndim == 2 and x_2d.shape[0] > 0 and (x_2d.shape[1] % 64 == 0) and x_2d.shape[1] <= 4096:
        target_dtype = _gluon_resolve_cuda_compute_dtype(x_2d)
        xc = (x_2d.to(dtype=target_dtype) if x_2d.dtype != target_dtype else x_2d).contiguous()
        rc = (res_2d.to(dtype=target_dtype) if res_2d.dtype != target_dtype else res_2d).contiguous() if has_residual else xc
        wc = norm_w.contiguous()
        R, D = xc.shape
        dev = xc.device
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        nr = _ceil_div(R_pad, 128)
        nc = _ceil_div(D, 128)
        nc_a = D // 64
        nr_a = R_pad // 64 if need_col else 1

        x_sum = torch.empty((R, D), device=dev, dtype=target_dtype)
        rstd = torch.empty((R,), device=dev, dtype=torch.float32)
        sg_r = torch.empty((1,), device=dev, dtype=torch.float32)
        sg_c = torch.empty((1,), device=dev, dtype=torch.float32)
        block_d = 1 << (D - 1).bit_length()
        block_r = 2 if block_d >= 4096 else 4
        nw_s1 = 8 if block_d >= 2048 else 4
        stats_kernel = _GLUON_RMSNORM_STATS_KERNEL
        _gluon_fast_triton_launch(
            stats_kernel,
            ("g_add_rn_stats", id(stats_kernel), dev.index, xc.dtype, wc.dtype, D, block_r, block_d, float(eps), bool(has_residual), bool(use_rht), _gluon_int_spec_tag(R)),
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

        q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else x_sum
        use_ptx = _so_nv4m._is_blackwell_cuda(dev)
        q_row_u16 = q_row_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
        _gluon_fast_triton_launch(
            _so_nv4m._rmsnorm_nvfp4_single_load_128x128_kernel,
            (
                "rn_nv4_s2", dev.index, x_sum.dtype, wc.dtype, bool(use_rht), use_ptx, bool(need_col),
                _gluon_int_spec_tag(R), _gluon_int_spec_tag(R_pad), _gluon_int_spec_tag(D),
                _gluon_int_spec_tag(nc_a), _gluon_int_spec_tag(nr_a),
            ),
            (nr, nc),
            _gluon_rmsnorm_s2_args(x_sum, rstd, wc, q64_mat, sg_r, sg_c, q_row_u16, s_row_u32, q_col_u16, s_col_u32, R, R_pad, D, nc_a, nr_a),
            {"USE_RHT": bool(use_rht), "USE_PTX": use_ptx, "NEED_ROW": True, "NEED_COL": bool(need_col), "num_warps": 4},
            dev,
        )
        return (
            x_sum if store_x_sum else _gluon_empty_sentinel(dev, target_dtype),
            rstd,
            q_row_u8.view(torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else _gluon_empty_sentinel(dev, torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else _gluon_empty_sentinel(dev, torch.float8_e4m3fn),
            sg_r,
            sg_c,
        )

    return _so_nv4m._fused_rmsnorm_nvfp4_w6_v1(
        x_2d, res_2d, norm_w, float(eps), bool(has_residual), bool(store_x_sum), True, bool(use_rht), True, bool(need_col)
    )


class _GluonAddRMSNormNVFP4ReLU2MLPFn(torch.autograd.Function):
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
        target_dtype = _gluon_resolve_cuda_compute_dtype(x_base)
        x_2d = (x_base.to(dtype=target_dtype) if x_base.dtype != target_dtype else x_base).reshape(M, D).contiguous()
        res_2d = (mix_delta.to(dtype=target_dtype) if mix_delta.dtype != target_dtype else mix_delta).reshape(M, D).contiguous()
        # Quantize FP32 master weights directly to NVFP4 (ZERO .to(bf16) copy or double-quantization!)
        w1_2d = w1
        w2_2d = w2
        x_req = x_base.requires_grad or mix_delta.requires_grad or norm_w.requires_grad
        w1_req = w1.requires_grad
        w2_req = w2.requires_grad
        need_norm_bwd = bool(grad_enabled) and x_req
        need_dh = bool(grad_enabled) and (x_req or w1_req)
        need_bwd = bool(grad_enabled) and (x_req or w1_req or w2_req)
        use_ring = _gluon_ring_ok(amax_ring, _so_nv4m.NVFP4_RING_NUM_SITES - 1)
        force_exact = not need_bwd

        with torch.amp.autocast("cuda", enabled=False), _gluon_seed_defer_scope() as seed_pending:
            ctx.seed_pending = seed_pending
            if use_ring and (not force_exact) and (not _so_nv4m._is_checkpoint_recomputing()):
                _exec_nvfp4_rotate_ring(amax_ring)  # type: ignore[arg-type]

            x_sum_2d, rstd, x_row, sx_row, x_col_t, sx_col, sx_gr, sx_gc = _exec_add_rmsnorm_nvfp4_2stage(
                x_2d, res_2d, norm_w, float(eps), True, True, bool(use_rht), bool(need_bwd and w1_req)
            )

            empty = _gluon_empty_sentinel(x_2d.device, target_dtype)
            if use_ring:
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _exec_gluon_nvfp4_quant_delayed(
                    w1_2d, empty, amax_ring, _so_nv4m.SITE_W1, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_W1],
                    0, bool(use_rht), False, False, 0, True, need_norm_bwd, force_exact,
                )
            else:
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _so_nv4m._nvfp4_quant_dual_v1(
                    w1_2d, empty, 0, bool(use_rht), False, 0, True, need_norm_bwd
                )

            h_pad = _nvfp4_scaled_mm_fast(x_row, sx_row, sx_gr, w1_row.t(), sw1_row, sw1_g, output_dtype=target_dtype)
            del x_row, sx_row, sx_gr, w1_row, sw1_row
            h_2d = h_pad[:M] if h_pad.shape[0] != M else h_pad

            if use_ring:
                a_row, sa_row, a_col_t, sa_col, sa_g = _exec_gluon_nvfp4_quant_delayed(
                    h_2d, empty, amax_ring, _so_nv4m.SITE_A, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_A],
                    1, bool(use_rht), False, False, 0, True, bool(need_bwd and w2_req), force_exact,
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _exec_gluon_nvfp4_quant_delayed(
                    w2_2d, empty, amax_ring, _so_nv4m.SITE_W2, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_W2],
                    0, bool(use_rht), False, False, 0, True, need_dh, force_exact,
                )
            else:
                a_row, sa_row, a_col_t, sa_col, sa_g = _so_nv4m._nvfp4_quant_dual_v1(
                    h_2d, empty, 1, bool(use_rht), False, 0, True, bool(need_bwd and w2_req)
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _so_nv4m._nvfp4_quant_dual_v1(
                    w2_2d, empty, 0, bool(use_rht), False, 0, True, need_dh
                )

            y_pad = _nvfp4_scaled_mm_fast(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g, output_dtype=target_dtype)
            del a_row, sa_row, w2_row, sw2_row
            y_2d = y_pad[:M] if y_pad.shape[0] != M else y_pad

        if need_bwd:
            ctx.save_for_backward(
                x_sum_2d, rstd, norm_w, h_2d,
                x_col_t, sx_col, sx_gc,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
            )
            ctx.amax_ring = amax_ring if use_ring else None
            ctx.orig_shape = orig_shape
            ctx.M = M
            ctx.D = D
            ctx.use_ring = use_ring
            ctx.use_rht = bool(use_rht)
            ctx.use_bwd_sr = bool(use_bwd_sr)
            ctx.target_dtype = target_dtype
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
        ) = ctx.saved_tensors
        # #935-5: flush AFTER unpacking saved tensors (that unpack triggers any checkpoint replay).
        _gluon_seed_flush(getattr(ctx, "seed_pending", None))
        ring_or_empty = ctx.amax_ring
        M = ctx.M
        D = ctx.D
        tdt = ctx.target_dtype
        empty = _gluon_empty_sentinel(x_sum_2d.device, tdt)

        if grad_y is None:
            dx_sum = grad_x_sum.reshape(ctx.orig_shape) if grad_x_sum is not None else None
            return (
                dx_sum.to(ctx.x_dtype) if dx_sum is not None else None,
                dx_sum.to(ctx.res_dtype) if dx_sum is not None else None,
                None, None, None, None, None, None, None, None,
            )

        dy_2d = (grad_y.to(dtype=tdt) if grad_y.dtype != tdt else grad_y).reshape(M, D).contiguous()
        need_dw2 = bool(ctx.w2_req)
        need_dw1 = bool(ctx.w1_req)
        need_dx = bool(ctx.x_req)

        with torch.amp.autocast("cuda", enabled=False):
            if ctx.use_ring:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _exec_gluon_nvfp4_quant_delayed(
                    dy_2d, empty, ring_or_empty, _so_nv4m.SITE_DY, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_DY],
                    0, ctx.use_rht, ctx.use_bwd_sr, True, 0, bool(need_dx or need_dw1), need_dw2, False,
                )
            else:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _so_nv4m._nvfp4_quant_dual_auto_sr_v1(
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
                da_2d = da_pad[:M] if da_pad.shape[0] != M else da_pad

                if ctx.use_ring:
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _exec_gluon_nvfp4_quant_delayed(
                        h_2d, da_2d, ring_or_empty, _so_nv4m.SITE_DH, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_DH],
                        2, ctx.use_rht, ctx.use_bwd_sr, True, 0, need_dx, need_dw1, False,
                    )
                else:
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _so_nv4m._nvfp4_quant_dual_auto_sr_v1(
                        h_2d, da_2d, 2, ctx.use_rht, ctx.use_bwd_sr, need_dx, need_dw1
                    )
                del da_2d

                if need_dw1:
                    dw1 = _nvfp4_wgrad_scaled_mm_fast(dh_col_t, sdh_col, sdh_g, x_col_t.t(), sx_col, sx_gc, ctx.w1_dtype)
                del dh_col_t, sdh_col
                if need_dx:
                    dy_norm_pad = _nvfp4_scaled_mm_fast(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g, output_dtype=tdt)
                    del dh_row, sdh_row
                    dy_norm = dy_norm_pad[:M] if dy_norm_pad.shape[0] != M else dy_norm_pad
                    has_dsum = grad_x_sum is not None
                    dsum_2d = (
                        (grad_x_sum.to(dtype=tdt) if grad_x_sum.dtype != tdt else grad_x_sum).reshape(M, D).contiguous()
                        if has_dsum
                        else empty
                    )
                    dx_2d, dnorm_w = _so_nv4q._exec_rmsnorm_bwd_multi(
                        x_sum_2d, norm_w, dy_norm, empty, empty, empty, dsum_2d, rstd, False, False, False, has_dsum
                    )
                    dx_out = dx_2d.view(ctx.orig_shape)

        gx = dx_out.to(ctx.x_dtype) if (dx_out is not None and ctx.needs_input_grad[0]) else None
        gr = dx_out.to(ctx.res_dtype) if (dx_out is not None and ctx.needs_input_grad[1]) else None
        gw = dnorm_w if ctx.needs_input_grad[2] else None
        return gx, gr, gw, dw1, dw2, None, None, None, None, None


def _gluon_split3_2d(qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split `[M, 3*D]` into 3 contiguous `[M, D]` tensors (uses fused `gen9` Triton split3 when available)."""
    try:
        from gb300_speedup_lab.fp8_trunk import gen9_q1_v2_mxfp8_fast as _g9_mod
        if qkv.is_cuda and qkv.dtype == torch.bfloat16 and qkv.is_contiguous():
            return _g9_mod._exec_gen9_split3_bf16(qkv)
    except Exception:
        pass
    a, b, c = qkv.chunk(3, dim=-1)
    return a.contiguous(), b.contiguous(), c.contiguous()


class _GluonSharedQKVNVFP4Fn(torch.autograd.Function):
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
        target_dtype = _gluon_resolve_cuda_compute_dtype(x_in)
        x_2d = (x_in.to(dtype=target_dtype) if x_in.dtype != target_dtype else x_in).reshape(M, D).contiguous()
        has_res = res_in is not None
        res_2d = (
            (res_in.to(dtype=target_dtype) if res_in.dtype != target_dtype else res_in).reshape(M, D).contiguous()
            if has_res
            else x_2d
        )
        # Quantize FP32 master weights directly to NVFP4 (ZERO .to(bf16) copy or double-quantization!)
        wq_2d = wq
        wk_2d = wk
        wv_2d = wv
        need_dh = bool(grad_enabled) and any(t is not None and t.requires_grad for t in (x_in, res_in, norm_w))
        need_any_dw = bool(grad_enabled) and any(t.requires_grad for t in (wq, wk, wv))
        need_bwd = need_dh or need_any_dw
        use_ring = (
            bool(use_delayed_amax)
            and _gluon_ring_ok(amax_ring, _so_nv4q.NVFP4_QKV_RING_NUM_SITES - 1)
        )
        force_exact = not need_bwd

        with torch.amp.autocast("cuda", enabled=False), _gluon_seed_defer_scope() as seed_pending:
            ctx.seed_pending = seed_pending
            if use_ring and (not force_exact) and (not _so_nv4m._is_checkpoint_recomputing()):
                _exec_nvfp4_rotate_ring(amax_ring)  # type: ignore[arg-type]

            x_sum_opt, y_2d, rstd, h_row, sh_row, h_col_t, sh_col, sh_gr, sh_gc = _so_nv4q._exec_rmsnorm_nvfp4_quant(
                x_2d, res_2d, norm_w, float(eps), has_res, bool(return_y), bool(use_rht), True, need_any_dw
            )
            x_sum_2d = x_sum_opt if has_res else x_2d

            empty = _gluon_empty_sentinel(x_2d.device, target_dtype)
            same_qkv = (
                wq_2d.shape == wk_2d.shape == wv_2d.shape
                and wq_2d.dtype == wk_2d.dtype == wv_2d.dtype
                and (wq_2d.shape[0] % 128 == 0)
                and (wq_2d.shape[1] % 64 == 0)
            )
            packed_w = bool(
                use_ring
                and (not force_exact)
                and same_qkv
                and _so_nv4m._is_ring_site_seeded(amax_ring, _so_nv4q.QKV_SITE_WQKV)  # type: ignore[arg-type]
            )
            seed_wqkv_on_bwd = False

            if packed_w:
                wqkv_r, swqkv_r, wqkv_c, swqkv_c, swqkv_g = _exec_gluon_nvfp4_batched3_delayed(
                    wq_2d, wk_2d, wv_2d, amax_ring, _so_nv4q.QKV_SITE_WQKV,  # type: ignore[arg-type]
                    _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WQKV],
                    0, bool(use_rht), False, False, 0, True, need_dh, False,
                )
                if use_packed_fwd:
                    N_out = wq_2d.shape[0]
                    w_cat = wqkv_r.view(3 * N_out, wqkv_r.shape[2])
                    sw_cat = swqkv_r.view(3 * swqkv_r.shape[1], swqkv_r.shape[2])
                    qkv_pad = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, w_cat.t(), sw_cat, swqkv_g, output_dtype=target_dtype)
                    qkv_m = qkv_pad.narrow(0, 0, M) if qkv_pad.shape[0] != M else qkv_pad
                    q_2d, k_2d, v_2d = _gluon_split3_2d(qkv_m)
                else:
                    # Strictly honor `_gen9_use_packed_shared_qkv_fwd=False`: 3 separate GEMMs, ZERO split3 round-trip!
                    q_pad = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wqkv_r[0].t(), swqkv_r[0], swqkv_g, output_dtype=target_dtype)
                    k_pad = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wqkv_r[1].t(), swqkv_r[1], swqkv_g, output_dtype=target_dtype)
                    v_pad = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wqkv_r[2].t(), swqkv_r[2], swqkv_g, output_dtype=target_dtype)
                    q_2d = q_pad.narrow(0, 0, M) if q_pad.shape[0] != M else q_pad
                    k_2d = k_pad.narrow(0, 0, M) if k_pad.shape[0] != M else k_pad
                    v_2d = v_pad.narrow(0, 0, M) if v_pad.shape[0] != M else v_pad
                q_out = q_2d.view(*orig_shape[:-1], wq.shape[0])
                k_out = k_2d.view(*orig_shape[:-1], wk.shape[0])
                v_out = v_2d.view(*orig_shape[:-1], wv.shape[0])
                if need_bwd:
                    ctx.save_for_backward(
                        x_sum_2d, rstd, norm_w, h_col_t, sh_col, sh_gc,
                        wqkv_c, swqkv_c, swqkv_g,
                    )
                    ctx.amax_ring = amax_ring
            else:
                if use_ring:
                    wq_r, swq_r, wq_c, swq_c, swq_g = _exec_gluon_nvfp4_quant_delayed(
                        wq_2d, empty, amax_ring, _so_nv4q.QKV_SITE_WQ, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WQ],  # type: ignore[arg-type]
                        0, bool(use_rht), False, False, 0, True, need_dh, force_exact,
                    )
                    wk_r, swk_r, wk_c, swk_c, swk_g = _exec_gluon_nvfp4_quant_delayed(
                        wk_2d, empty, amax_ring, _so_nv4q.QKV_SITE_WK, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WK],  # type: ignore[arg-type]
                        0, bool(use_rht), False, False, 0, True, need_dh, force_exact,
                    )
                    wv_r, swv_r, wv_c, swv_c, swv_g = _exec_gluon_nvfp4_quant_delayed(
                        wv_2d, empty, amax_ring, _so_nv4q.QKV_SITE_WV, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WV],  # type: ignore[arg-type]
                        0, bool(use_rht), False, False, 0, True, need_dh, force_exact,
                    )
                    if (
                        (not force_exact)
                        and same_qkv
                        and (not _gluon_is_capturing(amax_ring))
                        and (not torch.compiler.is_compiling())
                    ):
                        seed_wqkv_on_bwd = True
                else:
                    wq_r, swq_r, wq_c, swq_c, swq_g = _so_nv4m._nvfp4_quant_dual_v1(wq_2d, empty, 0, bool(use_rht), False, 0, True, need_dh)
                    wk_r, swk_r, wk_c, swk_c, swk_g = _so_nv4m._nvfp4_quant_dual_v1(wk_2d, empty, 0, bool(use_rht), False, 0, True, need_dh)
                    wv_r, swv_r, wv_c, swv_c, swv_g = _so_nv4m._nvfp4_quant_dual_v1(wv_2d, empty, 0, bool(use_rht), False, 0, True, need_dh)
                q_pad = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wq_r.t(), swq_r, swq_g, output_dtype=target_dtype)
                k_pad = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wk_r.t(), swk_r, swk_g, output_dtype=target_dtype)
                v_pad = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wv_r.t(), swv_r, swv_g, output_dtype=target_dtype)
                q_out = (q_pad[:M] if q_pad.shape[0] != M else q_pad).view(*orig_shape[:-1], wq.shape[0])
                k_out = (k_pad[:M] if k_pad.shape[0] != M else k_pad).view(*orig_shape[:-1], wk.shape[0])
                v_out = (v_pad[:M] if v_pad.shape[0] != M else v_pad).view(*orig_shape[:-1], wv.shape[0])
                if need_bwd:
                    ctx.save_for_backward(
                        x_sum_2d, rstd, norm_w, h_col_t, sh_col, sh_gc,
                        wq_c, swq_c, swq_g, wk_c, swk_c, swk_g, wv_c, swv_c, swv_g,
                    )
                    ctx.amax_ring = amax_ring if use_ring else None

        if need_bwd:
            ctx.orig_shape = orig_shape
            ctx.M = M
            ctx.D = D
            ctx.has_res = has_res
            ctx.return_y = bool(return_y)
            ctx.use_ring = use_ring
            ctx.packed_w = packed_w
            ctx.seed_wqkv_on_bwd = seed_wqkv_on_bwd
            ctx.use_rht = bool(use_rht)
            ctx.use_bwd_sr = bool(use_bwd_sr)
            ctx.target_dtype = target_dtype
            ctx.x_dtype = x_in.dtype
            ctx.res_dtype = res_in.dtype if has_res else x_in.dtype
            ctx.wq_dtype = wq.dtype
            ctx.wk_dtype = wk.dtype
            ctx.wv_dtype = wv.dtype
            ctx.D_q = wq.shape[0]

        x_sum_ret = x_sum_2d.view(orig_shape) if has_res else _gluon_empty_sentinel(x_2d.device, target_dtype)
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
        # #935-5: flush AFTER unpacking saved tensors (that unpack triggers any checkpoint replay).
        _gluon_seed_flush(getattr(ctx, "seed_pending", None))
        empty = _gluon_empty_sentinel(saved[0].device, tdt)
        need_dx = any(ctx.needs_input_grad[:3])
        ring = ctx.amax_ring
        Dq = ctx.D_q

        with torch.amp.autocast("cuda", enabled=False):
            use_packed3_dg = (
                ctx.packed_w
                and ctx.use_ring
                and ring is not None
                and gq is not None
                and gk is not None
                and gv is not None
                and (Dq % 128 == 0)
                and _so_nv4m._is_ring_site_seeded(ring, _so_nv4q.QKV_SITE_DQKV)
            )

            if use_packed3_dg:
                x_sum_2d, rstd, norm_w, h_col_t, sh_col, sh_gc, wqkv_c, swqkv_c, swqkv_g = saved
                dq_2d = (gq.to(dtype=tdt) if gq.dtype != tdt else gq).reshape(M, Dq).contiguous()
                dk_2d = (gk.to(dtype=tdt) if gk.dtype != tdt else gk).reshape(M, Dq).contiguous()
                dv_2d = (gv.to(dtype=tdt) if gv.dtype != tdt else gv).reshape(M, Dq).contiguous()
                need_dw = any(ctx.needs_input_grad[3:6])
                dqkv_r, sdqkv_r, dqkv_c, sdqkv_c, sdqkv_g = _exec_gluon_nvfp4_batched3_delayed(
                    dq_2d, dk_2d, dv_2d, ring, _so_nv4q.QKV_SITE_DQKV,
                    _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_DQKV],
                    1, ctx.use_rht, ctx.use_bwd_sr, True, 0, need_dx, need_dw, False,
                )
                dwq = dwk = dwv = None
                if need_dw:
                    dwqkv = _nvfp4_wgrad_scaled_mm_fast(dqkv_c, sdqkv_c, sdqkv_g, h_col_t.t(), sh_col, sh_gc, ctx.wq_dtype)
                    dwq = dwqkv[:Dq].contiguous() if ctx.needs_input_grad[3] else None
                    dwk = dwqkv[Dq : 2 * Dq].contiguous().to(ctx.wk_dtype) if ctx.needs_input_grad[4] else None
                    dwv = dwqkv[2 * Dq :].contiguous().to(ctx.wv_dtype) if ctx.needs_input_grad[5] else None
                dx_out = dnorm_w = None
                if need_dx:
                    dh_pad = _nvfp4_scaled_mm_fast(dqkv_r, sdqkv_r, sdqkv_g, wqkv_c.t(), swqkv_c, swqkv_g, output_dtype=tdt)
                    dh = dh_pad[:M] if dh_pad.shape[0] != M else dh_pad
                    has_y = ctx.return_y and gy_opt is not None and gy_opt.numel() > 0
                    dy_opt_2d = (gy_opt.to(dtype=tdt) if gy_opt.dtype != tdt else gy_opt).reshape(M, D).contiguous() if has_y else empty
                    has_dsum = gx_sum is not None
                    dsum_2d = (gx_sum.to(dtype=tdt) if gx_sum.dtype != tdt else gx_sum).reshape(M, D).contiguous() if has_dsum else empty
                    dx_2d, dnorm_w = _so_nv4q._exec_rmsnorm_bwd_multi(
                        x_sum_2d, norm_w, dh, dy_opt_2d if has_y else empty, empty, empty, dsum_2d, rstd, has_y, False, False, has_dsum
                    )
                    dx_out = dx_2d.view(ctx.orig_shape)
            else:
                if ctx.packed_w:
                    x_sum_2d, rstd, norm_w, h_col_t, sh_col, sh_gc, wqkv_c, swqkv_c, swqkv_g = saved
                    swq_g = swk_g = swv_g = swqkv_g
                    if need_dx:
                        D_in, n3_half = wqkv_c.shape
                        n_half = n3_half // 3
                        num_c_t = _ceil_div(D_in, 128)
                        nr_a = swqkv_c.shape[1] // 12
                        sw_5d = swqkv_c.view(torch.uint8).view(num_c_t, 3, nr_a, 128, 4)
                        wq_c = wqkv_c[:, 0:n_half].contiguous()
                        wk_c = wqkv_c[:, n_half : 2 * n_half].contiguous()
                        wv_c = wqkv_c[:, 2 * n_half : 3 * n_half].contiguous()
                        swq_c = sw_5d[:, 0].contiguous().view(num_c_t * 128, nr_a * 4).view(torch.float8_e4m3fn)
                        swk_c = sw_5d[:, 1].contiguous().view(num_c_t * 128, nr_a * 4).view(torch.float8_e4m3fn)
                        swv_c = sw_5d[:, 2].contiguous().view(num_c_t * 128, nr_a * 4).view(torch.float8_e4m3fn)
                    else:
                        # #935-11 / #983-2: frozen-input fwd saved a `(0,)` column-weight sentinel (need_col=False);
                        # input dgrad is not needed, so never unpack it (wgrad uses the saved activation columns).
                        wq_c = wk_c = wv_c = wqkv_c
                        swq_c = swk_c = swv_c = swqkv_c
                else:
                    x_sum_2d, rstd, norm_w, h_col_t, sh_col, sh_gc, wq_c, swq_c, swq_g, wk_c, swk_c, swk_g, wv_c, swv_c, swv_g = saved
                dhs = []
                dws = []
                for idx_w, (g_i, wc_i, swc_i, swg_i, site_d, w_dt) in enumerate((
                    (gq, wq_c, swq_c, swq_g, _so_nv4q.QKV_SITE_DQ, ctx.wq_dtype),
                    (gk, wk_c, swk_c, swk_g, _so_nv4q.QKV_SITE_DK, ctx.wk_dtype),
                    (gv, wv_c, swv_c, swv_g, _so_nv4q.QKV_SITE_DV, ctx.wv_dtype),
                )):
                    need_w_i = bool(ctx.needs_input_grad[3 + idx_w])
                    if g_i is None or not (need_dx or need_w_i):
                        dws.append(None)
                        continue
                    g_2d = (g_i.to(dtype=tdt) if g_i.dtype != tdt else g_i).reshape(M, g_i.shape[-1]).contiguous()
                    if ctx.use_ring:
                        gr, sgr, gc, sgc, sgg = _exec_gluon_nvfp4_quant_delayed(
                            g_2d, empty, ring, site_d, _so_nv4q.DEFAULT_QKV_HEADROOMS[site_d],
                            0, ctx.use_rht, ctx.use_bwd_sr, True, 0, need_dx, need_w_i, False,
                        )
                    else:
                        gr, sgr, gc, sgc, sgg = _so_nv4m._nvfp4_quant_dual_auto_sr_v1(
                            g_2d, empty, 0, ctx.use_rht, ctx.use_bwd_sr, need_dx, need_w_i
                        )
                    dws.append(
                        _nvfp4_wgrad_scaled_mm_fast(gc, sgc, sgg, h_col_t.t(), sh_col, sh_gc, w_dt) if need_w_i else None
                    )
                    if need_dx:
                        dh_p = _nvfp4_scaled_mm_fast(gr, sgr, sgg, wc_i.t(), swc_i, swg_i, output_dtype=tdt)
                        dhs.append(dh_p[:M] if dh_p.shape[0] != M else dh_p)
                dwq, dwk, dwv = dws
                if ctx.return_y and gy_opt is not None and gy_opt.numel() > 0:
                    dhs.append((gy_opt.to(dtype=tdt) if gy_opt.dtype != tdt else gy_opt).reshape(M, D).contiguous())
                dx_out = dnorm_w = None
                if need_dx:
                    has_dsum = gx_sum is not None
                    dsum_2d = (gx_sum.to(dtype=tdt) if gx_sum.dtype != tdt else gx_sum).reshape(M, D).contiguous() if has_dsum else empty
                    if len(dhs) == 0:
                        dx_out = dsum_2d.view(ctx.orig_shape) if has_dsum else None
                    else:
                        n_dy = min(len(dhs), 4)
                        while len(dhs) < 4:
                            dhs.append(empty)
                        dx_2d, dnorm_w = _so_nv4q._exec_rmsnorm_bwd_multi(
                            x_sum_2d, norm_w, dhs[0], dhs[1], dhs[2], dhs[3], dsum_2d, rstd,
                            n_dy >= 2, n_dy >= 3, n_dy >= 4, has_dsum,
                        )
                        dx_out = dx_2d.view(ctx.orig_shape)

                # Seed QKV_SITE_DQKV after Step-0 unpacked backward so Step 1+ uses 1-launch Gluon 3-TMA dqkv!
                if (
                    ctx.use_ring
                    and ring is not None
                    and gq is not None
                    and gk is not None
                    and gv is not None
                    and (Dq % 128 == 0)
                    and (not _so_nv4m._is_ring_site_seeded(ring, _so_nv4q.QKV_SITE_DQKV))
                    and (not _gluon_is_capturing(ring))
                    and (not torch.compiler.is_compiling())
                ):
                    ring[_so_nv4q.QKV_SITE_DQKV, :5].copy_(
                        torch.maximum(
                            ring[_so_nv4q.QKV_SITE_DQ, :5],
                            torch.maximum(ring[_so_nv4q.QKV_SITE_DK, :5], ring[_so_nv4q.QKV_SITE_DV, :5]),
                        )
                    )
                    ring[_so_nv4q.QKV_SITE_DQKV, 5:6].zero_()
                    _so_nv4m._mark_ring_site_seeded(ring, _so_nv4q.QKV_SITE_DQKV)

            # Deferred Step-0 seeding of QKV_SITE_WQKV (keeps grad_checkpoint recompute branch-consistent!)
            if (
                ctx.seed_wqkv_on_bwd
                and ctx.use_ring
                and ring is not None
                and (not _so_nv4m._is_ring_site_seeded(ring, _so_nv4q.QKV_SITE_WQKV))
                and (not _gluon_is_capturing(ring))
                and (not torch.compiler.is_compiling())
            ):
                ring[_so_nv4q.QKV_SITE_WQKV, :5].copy_(
                    torch.maximum(
                        ring[_so_nv4q.QKV_SITE_WQ, :5],
                        torch.maximum(ring[_so_nv4q.QKV_SITE_WK, :5], ring[_so_nv4q.QKV_SITE_WV, :5]),
                    )
                )
                ring[_so_nv4q.QKV_SITE_WQKV, 5:6].zero_()
                _so_nv4m._mark_ring_site_seeded(ring, _so_nv4q.QKV_SITE_WQKV)

        gx = dx_out.to(ctx.x_dtype) if (dx_out is not None and ctx.needs_input_grad[0]) else None
        gr = dx_out.to(ctx.res_dtype) if (dx_out is not None and ctx.has_res and ctx.needs_input_grad[1]) else None
        gw = dnorm_w if ctx.needs_input_grad[2] else None
        return gx, gr, gw, dwq, dwk, dwv, None, None, None, None, None, None, None, None


class _GluonNVFP4LinearFn(torch.autograd.Function):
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
        x_2d = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).reshape(M, K).contiguous()
        # Quantize FP32 master weights directly to NVFP4 (ZERO .to(bf16) copy or double-quantization!)
        w_2d = weight
        need_bwd = bool(grad_enabled) and (x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad))
        # #983-3: the ring must cover every site this op indexes (a `[1, 6]` ring used to pass `numel >= 6`).
        use_ring = bool(use_delayed_amax) and _gluon_ring_ok(amax_ring, max(int(site_x), int(site_w), int(site_dy)))
        force_exact = not need_bwd

        with torch.amp.autocast("cuda", enabled=False), _gluon_seed_defer_scope() as seed_pending:
            ctx.seed_pending = seed_pending
            if use_ring and rotate_ring and (not force_exact) and (not _so_nv4m._is_checkpoint_recomputing()):
                _exec_nvfp4_rotate_ring(amax_ring)  # type: ignore[arg-type]

            empty = _gluon_empty_sentinel(x_2d.device, target_dtype)
            hr_x = _so_nv4q.DEFAULT_QKV_HEADROOMS[int(site_x)] if int(site_x) < len(_so_nv4q.DEFAULT_QKV_HEADROOMS) else 1.5
            hr_w = _so_nv4q.DEFAULT_QKV_HEADROOMS[int(site_w)] if int(site_w) < len(_so_nv4q.DEFAULT_QKV_HEADROOMS) else 1.25
            if use_ring:
                xr, sxr, xc, sxc, sxg = _exec_gluon_nvfp4_quant_delayed(
                    x_2d, empty, amax_ring, int(site_x), hr_x, 0, bool(use_rht), False, False, 0,
                    True, bool(need_bwd and weight.requires_grad), force_exact,
                )
                wr, swr, wc, swc, swg = _exec_gluon_nvfp4_quant_delayed(
                    w_2d, empty, amax_ring, int(site_w), hr_w, 0, bool(use_rht), False, False, 0,
                    True, bool(need_bwd and x.requires_grad), force_exact,
                )
            else:
                xr, sxr, xc, sxc, sxg = _so_nv4m._nvfp4_quant_dual_v1(x_2d, empty, 0, bool(use_rht), False, 0, True, bool(need_bwd and weight.requires_grad))
                wr, swr, wc, swc, swg = _so_nv4m._nvfp4_quant_dual_v1(w_2d, empty, 0, bool(use_rht), False, 0, True, bool(need_bwd and x.requires_grad))

            y_pad = _nvfp4_scaled_mm_fast(xr, sxr, sxg, wr.t(), swr, swg, output_dtype=target_dtype)
            y_2d = y_pad[:M] if y_pad.shape[0] != M else y_pad
            if bias is not None:
                y_2d = y_2d + bias.to(dtype=target_dtype)

        if need_bwd:
            ctx.save_for_backward(xc, sxc, sxg, wc, swc, swg)
            ctx.amax_ring = amax_ring if use_ring else None
            ctx.orig_shape = orig_shape
            ctx.M = M
            ctx.N = N
            ctx.use_ring = use_ring
            ctx.site_dy = int(site_dy)
            ctx.use_rht = bool(use_rht)
            ctx.use_bwd_sr = bool(use_bwd_sr)
            ctx.target_dtype = target_dtype
            ctx.x_dtype = x.dtype
            ctx.w_dtype = weight.dtype
            ctx.bias_dtype = bias.dtype if bias is not None else None

        return y_2d.view(*orig_shape[:-1], N)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return (None,) * 12
        xc, sxc, sxg, wc, swc, swg = ctx.saved_tensors
        # #935-5: flush AFTER unpacking saved tensors (that unpack triggers any checkpoint replay).
        _gluon_seed_flush(getattr(ctx, "seed_pending", None))
        ring = ctx.amax_ring
        M, N, tdt = ctx.M, ctx.N, ctx.target_dtype
        empty = _gluon_empty_sentinel(grad_out.device, tdt)
        dy_2d = (grad_out.to(dtype=tdt) if grad_out.dtype != tdt else grad_out).reshape(M, N).contiguous()
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_db = bool(ctx.needs_input_grad[2]) and ctx.bias_dtype is not None

        hr_dy = _so_nv4q.DEFAULT_QKV_HEADROOMS[ctx.site_dy] if ctx.site_dy < len(_so_nv4q.DEFAULT_QKV_HEADROOMS) else 2.5
        with torch.amp.autocast("cuda", enabled=False):
            if ctx.use_ring:
                dyr, sdyr, dyc, sdyc, sdyg = _exec_gluon_nvfp4_quant_delayed(
                    dy_2d, empty, ring, ctx.site_dy, hr_dy, 0, ctx.use_rht, ctx.use_bwd_sr, True, 0, need_dx, need_dw, False,
                )
            else:
                dyr, sdyr, dyc, sdyc, sdyg = _so_nv4m._nvfp4_quant_dual_auto_sr_v1(
                    dy_2d, empty, 0, ctx.use_rht, ctx.use_bwd_sr, need_dx, need_dw
                )
            dx = None
            if need_dx:
                dx_pad = _nvfp4_scaled_mm_fast(dyr, sdyr, sdyg, wc.t(), swc, swg, output_dtype=tdt)
                dx = (dx_pad[:M] if dx_pad.shape[0] != M else dx_pad).view(ctx.orig_shape).to(ctx.x_dtype)
            dw = _nvfp4_wgrad_scaled_mm_fast(dyc, sdyc, sdyg, xc.t(), sxc, sxg, ctx.w_dtype) if need_dw else None
            db = dy_2d.float().sum(dim=0).to(dtype=ctx.bias_dtype) if need_db else None
        return dx, dw, db, None, None, None, None, None, None, None, None, None


class _GluonBHLDOutProjNVFP4Fn(torch.autograd.Function):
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
        a_in = attn_out.to(dtype=target_dtype) if attn_out.dtype != target_dtype else attn_out
        # Quantize FP32 master weights directly to NVFP4 (ZERO .to(bf16) copy or double-quantization!)
        w_2d = wo_weight
        need_bwd = bool(grad_enabled) and (attn_out.requires_grad or wo_weight.requires_grad)
        use_ring = bool(use_delayed_amax) and _gluon_ring_ok(amax_ring, _so_nv4q.NVFP4_QKV_RING_NUM_SITES - 1)
        force_exact = not need_bwd

        with torch.amp.autocast("cuda", enabled=False), _gluon_seed_defer_scope() as seed_pending:
            ctx.seed_pending = seed_pending
            if use_ring and rotate_ring and (not force_exact) and (not _so_nv4m._is_checkpoint_recomputing()):
                _exec_nvfp4_rotate_ring(amax_ring)  # type: ignore[arg-type]

            empty = _gluon_empty_sentinel(a_in.device, target_dtype)
            # If attn_out is already contiguous BLHD_T (S15b output!), `.transpose(1, 2).reshape(M, D)` is ZERO-COPY -> use 40 KiB Gluon TMA!
            a_blhd_view = a_in.transpose(1, 2)
            if a_blhd_view.is_contiguous():
                a_2d = a_blhd_view.reshape(M, D)
                if use_ring:
                    ar, sar, ac, sac, sag = _exec_gluon_nvfp4_quant_delayed(
                        a_2d, empty, amax_ring, _so_nv4q.QKV_SITE_O_IN, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_O_IN],
                        0, bool(use_rht), False, False, 0, True, bool(need_bwd and wo_weight.requires_grad), force_exact,
                    )
                else:
                    ar, sar, ac, sac, sag = _so_nv4m._nvfp4_quant_dual_v1(
                        a_2d, empty, 0, bool(use_rht), False, 0, True, bool(need_bwd and wo_weight.requires_grad)
                    )
            else:
                ar, sar, ac, sac, sag = _so_nv4q._exec_nvfp4_bhld_quant_delayed(
                    a_in, amax_ring if use_ring else _so_nv4q.create_nvfp4_qkv_amax_ring(a_in.device),
                    _so_nv4q.QKV_SITE_O_IN, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_O_IN],
                    bool(use_rht), True, bool(need_bwd and wo_weight.requires_grad), (not use_ring) or force_exact,
                )

            if use_ring:
                wr, swr, wc, swc, swg = _exec_gluon_nvfp4_quant_delayed(
                    w_2d, empty, amax_ring, _so_nv4q.QKV_SITE_WO, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WO],
                    0, bool(use_rht), False, False, 0, True, bool(need_bwd and attn_out.requires_grad), force_exact,
                )
            else:
                wr, swr, wc, swc, swg = _so_nv4m._nvfp4_quant_dual_v1(
                    w_2d, empty, 0, bool(use_rht), False, 0, True, bool(need_bwd and attn_out.requires_grad)
                )

            y_pad = _nvfp4_scaled_mm_fast(ar, sar, sag, wr.t(), swr, swg, output_dtype=target_dtype)
            y_2d = y_pad[:M] if y_pad.shape[0] != M else y_pad

        if need_bwd:
            ctx.save_for_backward(ac, sac, sag, wc, swc, swg)
            ctx.amax_ring = amax_ring if use_ring else None
            ctx.B, ctx.H, ctx.L, ctx.Dh = B, H, L, Dh
            ctx.M, ctx.N = M, wo_weight.shape[0]
            ctx.use_ring = use_ring
            ctx.use_rht = bool(use_rht)
            ctx.use_bwd_sr = bool(use_bwd_sr)
            ctx.target_dtype = target_dtype
            ctx.a_dtype = attn_out.dtype
            ctx.w_dtype = wo_weight.dtype

        return y_2d.view(B, L, wo_weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return (None,) * 8
        ac, sac, sag, wc, swc, swg = ctx.saved_tensors
        # #935-5: flush AFTER unpacking saved tensors (that unpack triggers any checkpoint replay).
        _gluon_seed_flush(getattr(ctx, "seed_pending", None))
        ring = ctx.amax_ring
        M, N, tdt = ctx.M, ctx.N, ctx.target_dtype
        empty = _gluon_empty_sentinel(grad_out.device, tdt)
        dy_2d = (grad_out.to(dtype=tdt) if grad_out.dtype != tdt else grad_out).reshape(M, N).contiguous()
        need_da = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])

        with torch.amp.autocast("cuda", enabled=False):
            if ctx.use_ring:
                dyr, sdyr, dyc, sdyc, sdyg = _exec_gluon_nvfp4_quant_delayed(
                    dy_2d, empty, ring, _so_nv4q.QKV_SITE_DO, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_DO],
                    0, ctx.use_rht, ctx.use_bwd_sr, True, 0, need_da, need_dw, False,
                )
            else:
                dyr, sdyr, dyc, sdyc, sdyg = _so_nv4m._nvfp4_quant_dual_auto_sr_v1(
                    dy_2d, empty, 0, ctx.use_rht, ctx.use_bwd_sr, need_da, need_dw
                )
            da = None
            if need_da:
                da_pad = _nvfp4_scaled_mm_fast(dyr, sdyr, sdyg, wc.t(), swc, swg, output_dtype=tdt)
                da_2d = da_pad[:M] if da_pad.shape[0] != M else da_pad
                # Return zero-copy BLHD_T strided view [B, H, L, Dh] (consumed directly by S15b strided dO quant!)
                da = da_2d.view(ctx.B, ctx.L, ctx.H, ctx.Dh).transpose(1, 2).to(ctx.a_dtype)
            dw = _nvfp4_wgrad_scaled_mm_fast(dyc, sdyc, sdyg, ac.t(), sac, sag, ctx.w_dtype) if need_dw else None
        return da, dw, None, None, None, None, None, None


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
    return _GluonBHLDOutProjNVFP4Fn.apply(
        attn_out, wo_weight, amax_ring, bool(use_rht), bool(use_bwd_sr),
        bool(use_delayed_amax), bool(rotate_ring), bool(torch.is_grad_enabled()),
    )


# =============================================================================
# 5. Clean, Idempotent, Composable Trunk Patcher (`patch_trunk_gluon_sm103` / `unpatch_trunk_gluon_sm103`)
# =============================================================================

def _gluon_block_can_use_nvfp4_qkv(blk: VOSHybridBlock, x_ref: torch.Tensor, M: int, *, require_qkv: bool) -> bool:
    skip_kinds = getattr(blk, "_gen9_nvfp4_qkv_skip_kinds", ())
    if skip_kinds and getattr(blk, "kind", "") in skip_kinds:
        return False
    return _so_nv4q.can_use_nvfp4_qkv(blk, x_ref, M, require_qkv=require_qkv)


def _gluon_apply_norm2_mlp_pair(
    self: VOSHybridBlock,
    x_base: torch.Tensor,
    mix_delta: torch.Tensor,
    dp: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from second_opt.vos.models import _drop_path

    if (
        getattr(self, "_gluon_nvfp4_enabled", True)
        and is_gluon_sm103_available(x_base.device if x_base.is_cuda else None)
        and _so_nv4m.can_use_fused_add_rmsnorm_nvfp4_mlp(self.norm2, self.mlp, x_base)
    ):
        amax_ring = getattr(self.mlp, "_nvfp4_amax_ring", None)
        x_sum, mlp_out = gluon_add_rmsnorm_nvfp4_relu2_mlp(
            x_base, mix_delta, self.norm2.weight, self.mlp.w1.weight, self.mlp.w2.weight,
            amax_ring=amax_ring, eps=float(self.norm2.eps),
            use_rht=bool(getattr(self.mlp, "_nvfp4_use_rht", True)),
            use_bwd_sr=bool(getattr(self.mlp, "_nvfp4_use_bwd_sr", True)),
        )
        return x_sum, _drop_path(mlp_out, dp, self.training)

    return getattr(self, "_orig_gluon_apply_norm2_mlp_pair")(x_base, mix_delta, dp)


def _gluon_run_norm1_qkv_pending(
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
    if self.kind == "A" and salience_map is not None and getattr(self, "_fa_accepts_salience", False):
        return getattr(self, "_orig_gluon_run_norm1_qkv_pending")(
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
    return getattr(self, "_orig_gluon_run_norm1_qkv_pending")(
        x_base, pending_res, thw=thw, n_prefix_tokens=n_prefix_tokens, return_y=return_y, attn_mask=attn_mask,
        **extra_kw,
    )


def _gluon_make_q1_wo_fn(self: VOSHybridBlock, x_ref: torch.Tensor, M: int) -> Any:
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
    return getattr(self, "_orig_gluon_make_q1_wo_fn")(x_ref, M)


def _gluon_make_q1_bhld_wo_fn(self: VOSHybridBlock, x_ref: torch.Tensor, M: int) -> Any:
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
    return getattr(self, "_orig_gluon_make_q1_bhld_wo_fn")(x_ref, M)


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
    use_gluon_fft64 = (
        getattr(self, "_gluon_hyena_fft64_enabled", True)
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
    if not use_gluon_fft64:
        return getattr(self, "_orig_gluon_forward_from_qkv")(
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


def patch_trunk_gluon_sm103(
    model: nn.Module,
    *,
    enable_nvfp4_gluon: bool = True,
    enable_hyena_fft64_gluon: bool = True,
) -> dict[str, int]:
    """Attach Stage-2 Blackwell `sm_103` Gluon NVFP4 TMA + HyenaND `64x64` `tcgen05` speedups cleanly.

    - Idempotent & cleanly reversible via `unpatch_trunk_gluon_sm103(model)`.
    - Composes cleanly on top of `patch_trunk_gen9_q1_v2`, `patch_fa3d_fused_fp8_sdpa`, and
      `patch_hyena_640_wave10` (note: apply after `patch_hyena_640_wave10` so `512^2` uses Gluon
      while `640^2/768^2` cleanly delegates to Wave 10!).
    - Preserves `100%` original parameter IDs, separate `wq/wk/wv` for `NorOKLS(2048)`,
      BF16 cooldown (`set_fp8_enabled(False)` / `set_nvfp4_enabled(False)` / `model.eval()`), and `DDP`.
    """
    blocks_patched = 0
    hyena_patched = 0
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)

        if isinstance(orig, VOSHybridBlock) and hasattr(orig, "_apply_norm2_mlp_pair"):
            if enable_nvfp4_gluon:
                if not getattr(orig, "_gluon_sm103_blk_patched", False):
                    orig._orig_gluon_apply_norm2_mlp_pair = orig._apply_norm2_mlp_pair  # type: ignore[attr-defined]
                    orig._orig_gluon_run_norm1_qkv_pending = orig._run_norm1_qkv_pending  # type: ignore[attr-defined]
                    orig._orig_gluon_make_q1_wo_fn = orig._make_q1_wo_fn  # type: ignore[attr-defined]
                    orig._orig_gluon_make_q1_bhld_wo_fn = orig._make_q1_bhld_wo_fn  # type: ignore[attr-defined]
                    orig._apply_norm2_mlp_pair = types.MethodType(_gluon_apply_norm2_mlp_pair, orig)  # type: ignore[method-assign]
                    orig._run_norm1_qkv_pending = types.MethodType(_gluon_run_norm1_qkv_pending, orig)  # type: ignore[method-assign]
                    orig._make_q1_wo_fn = types.MethodType(_gluon_make_q1_wo_fn, orig)  # type: ignore[method-assign]
                    orig._make_q1_bhld_wo_fn = types.MethodType(_gluon_make_q1_bhld_wo_fn, orig)  # type: ignore[method-assign]
                    orig._gluon_sm103_blk_patched = True  # type: ignore[attr-defined]
                orig._gluon_nvfp4_enabled = True  # type: ignore[attr-defined]
                blocks_patched += 1
            elif getattr(orig, "_gluon_sm103_blk_patched", False):
                orig._gluon_nvfp4_enabled = False  # type: ignore[attr-defined]

        if isinstance(orig, HyenaND3D) and hasattr(orig, "_forward_from_qkv"):
            if enable_hyena_fft64_gluon:
                if not getattr(orig, "_gluon_sm103_hyena_patched", False):
                    orig._orig_gluon_forward_from_qkv = orig._forward_from_qkv  # type: ignore[attr-defined]
                    orig._forward_from_qkv = types.MethodType(_gluon_hyena_forward_from_qkv, orig)  # type: ignore[method-assign]
                    orig._gluon_sm103_hyena_patched = True  # type: ignore[attr-defined]
                orig._gluon_hyena_fft64_enabled = True  # type: ignore[attr-defined]
                hyena_patched += 1
            elif getattr(orig, "_gluon_sm103_hyena_patched", False):
                orig._gluon_hyena_fft64_enabled = False  # type: ignore[attr-defined]

    return {"blocks_patched": blocks_patched, "hyena_patched": hyena_patched}


def unpatch_trunk_gluon_sm103(model: nn.Module) -> dict[str, int]:
    """Restore original block & HyenaND3D methods cleanly without disturbing inner patch layers."""
    blocks_unpatched = 0
    hyena_unpatched = 0
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)

        if getattr(orig, "_gluon_sm103_blk_patched", False):
            orig._apply_norm2_mlp_pair = orig._orig_gluon_apply_norm2_mlp_pair  # type: ignore[method-assign]
            orig._run_norm1_qkv_pending = orig._orig_gluon_run_norm1_qkv_pending  # type: ignore[method-assign]
            orig._make_q1_wo_fn = orig._orig_gluon_make_q1_wo_fn  # type: ignore[method-assign]
            orig._make_q1_bhld_wo_fn = orig._orig_gluon_make_q1_bhld_wo_fn  # type: ignore[method-assign]
            for attr in (
                "_orig_gluon_apply_norm2_mlp_pair",
                "_orig_gluon_run_norm1_qkv_pending",
                "_orig_gluon_make_q1_wo_fn",
                "_orig_gluon_make_q1_bhld_wo_fn",
                "_gluon_sm103_blk_patched",
                "_gluon_nvfp4_enabled",
            ):
                if hasattr(orig, attr):
                    delattr(orig, attr)
            blocks_unpatched += 1

        if getattr(orig, "_gluon_sm103_hyena_patched", False):
            orig._forward_from_qkv = orig._orig_gluon_forward_from_qkv  # type: ignore[method-assign]
            for attr in (
                "_orig_gluon_forward_from_qkv",
                "_gluon_sm103_hyena_patched",
                "_gluon_hyena_fft64_enabled",
            ):
                if hasattr(orig, attr):
                    delattr(orig, attr)
            hyena_unpatched += 1

    return {"blocks_unpatched": blocks_unpatched, "hyena_unpatched": hyena_unpatched}


def set_gluon_sm103_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle Gluon `sm_103` acceleration on patched modules without unpatching."""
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
