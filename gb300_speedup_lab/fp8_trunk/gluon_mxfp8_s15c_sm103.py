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

import types
import weakref
from typing import Any

import torch
import torch.nn as nn

from second_opt.vos import fp8_fused as _so_fp8f
from second_opt.vos import nvfp4_mlp as _so_nv4m
from second_opt.vos import nvfp4_qkv as _so_nv4q
from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_linear import FP8Linear, _ceil_div, _pad_up
from second_opt.vos.models import VOSHybridBlock

from gb300_speedup_lab.fp8_trunk import fused_relu2_mxfp8 as _fr2
from gb300_speedup_lab.fp8_trunk import gen9_q1_v2_mxfp8_fast as _g9
from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_fp8_hpre_opt2 as _opt2
from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_hyena_sm103 as _g_sm103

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
_W13_EMPTY_SENTINELS: dict[tuple[int | None, torch.dtype], torch.Tensor] = {}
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

def is_wave13_mxfp8_sm103_available(device: torch.device | None = None) -> bool:
    """Return True iff Blackwell (`sm_100+`) CUDA + Triton 3.9 Gluon TMA is available."""
    if (not _HAS_TRITON) or (not _HAS_GLUON):
        return False
    if device is not None:
        if device.type != "cuda":
            return False
        idx = device.index
        cached = _W13_BLACKWELL_CACHE.get(idx)
        if cached is not None:
            return cached
        ok = bool(_so_nv4m._is_blackwell_cuda(device))
        if not torch.cuda.is_current_stream_capturing():
            _W13_BLACKWELL_CACHE[idx] = ok
        return ok
    if not torch.cuda.is_available():
        return False
    dev = torch.device("cuda")
    idx = dev.index
    cached = _W13_BLACKWELL_CACHE.get(idx)
    if cached is not None:
        return cached
    ok = bool(_so_nv4m._is_blackwell_cuda(dev))
    if not torch.cuda.is_current_stream_capturing():
        _W13_BLACKWELL_CACHE[idx] = ok
    return ok


def _w13_num_sms(device: torch.device) -> int:
    idx = device.index
    n = _W13_SM_COUNT_CACHE.get(idx)
    if n is None:
        n = int(torch.cuda.get_device_properties(device).multi_processor_count)
        if not torch.cuda.is_current_stream_capturing():
            _W13_SM_COUNT_CACHE[idx] = n
    return n


def _w13_empty_sentinel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if torch.compiler.is_compiling():
        return torch.empty((0,), device=device, dtype=dtype)
    key = (device.index if device.type == "cuda" else None, dtype)
    t = _W13_EMPTY_SENTINELS.get(key)
    if t is None or t.device != device:
        t = torch.empty((0,), device=device, dtype=dtype)
        if device.type == "cuda" and (not torch.cuda.is_current_stream_capturing()):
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
    """Match Triton 3.9 `native_specialize_impl`: `1` -> constexpr, `% 16 == 0` -> `'D'`, else `''`."""
    return 1 if v == 1 else (2 if (v % 16 == 0) else 0)


def _w13_is_capturing(device: torch.device | torch.Tensor) -> bool:
    """CUDA-graph capture probe that never touches the CUDA runtime for CPU/meta tensors (#962-4).

    `torch.cuda.is_current_stream_capturing()` raises `AcceleratorError` on CPU-only hosts.
    """
    dev = device.device if isinstance(device, torch.Tensor) else device
    return dev.type == "cuda" and bool(torch.cuda.is_current_stream_capturing())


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
    if (not active) or amax_ring is None or torch.compiler.is_compiling():
        return 0
    key = _so_nv4m._ring_key(amax_ring)
    want = 0
    for s in sites:
        want |= 1 << int(s)
    if _so_nv4m._is_checkpoint_recomputing():
        return _w13_ckpt_mask_get(amax_ring, key) & want
    if _w13_is_capturing(amax_ring):
        return 0
    cold = 0
    for s in sites:
        if not _so_nv4m._is_ring_site_seeded(amax_ring, int(s)):
            cold |= 1 << int(s)
    new_mask = (_w13_ckpt_mask_get(amax_ring, key) & ~want) | cold
    if new_mask:
        owner = amax_ring._base if amax_ring._base is not None else amax_ring
        _W13_CKPT_COLD_MASK[key] = (weakref.ref(owner), new_mask)
    else:
        _W13_CKPT_COLD_MASK.pop(key, None)
    return 0


def _w13_resolve_cuda_compute_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda and x.dtype in (torch.float32, torch.bfloat16, torch.float16) and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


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
        and (not torch.compiler.is_compiling())
        and (not isinstance(x, torch._subclasses.FakeTensor))
    )


def _w13_can_use_tma_2d(x: torch.Tensor, R: int, C: int) -> bool:
    return (
        _HAS_GLUON
        and x.is_cuda  # #1053-8: never probe the CUDA runtime (capture state) for CPU tensors
        and is_wave13_mxfp8_sm103_available(x.device)
        and x.dtype in (torch.bfloat16, torch.float32)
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
        jit_fn[grid](*runtime_args, **constexpr_kwargs)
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
        jit_fn[grid](*runtime_args, **constexpr_kwargs)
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
        run_fn(
            g0, g1, g2,
            torch.cuda.current_stream(device).cuda_stream,
            fn_handle, packed_meta,
            None, None, None,
            *runtime_args,
        )
        return
    ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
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
                    xv = x_smem.slice(s * 32, 32, dim=0).load(lay_s).to(ttgl.float32)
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
                    xv = xt_smem.slice(s * 32, 32, dim=0).load(lay_s).to(ttgl.float32)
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
                    xv = x_smem.slice(s * 32, 32, dim=0).load(lay_s).to(ttgl.float32)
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
                    xv = xt_smem.slice(s * 32, 32, dim=0).load(lay_s).to(ttgl.float32)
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
        USE_SR: ttgl.constexpr,
        NEED_ROW: ttgl.constexpr,
        NEED_COL: ttgl.constexpr,
        TRACK_NEXT_AMAX: ttgl.constexpr,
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
                    vr0, s_glob, inv_6_sglob, sr_seed_u32, offs_r0, r1d_lay, USE_SR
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
                        vr1, s_glob, inv_6_sglob, sr_seed_u32, offs_r1, r1d_lay, USE_SR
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
        IS_FP8_HPOS: ttgl.constexpr,
        USE_SR: ttgl.constexpr,
        NEED_ROW: ttgl.constexpr,
        NEED_COL: ttgl.constexpr,
        TRACK_NEXT_AMAX: ttgl.constexpr,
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
                    vr0, s_glob, inv_6_sglob, sr_seed_u32, offs_r0, r1d_lay, USE_SR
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
                        vr1, s_glob, inv_6_sglob, sr_seed_u32, offs_r1, r1d_lay, USE_SR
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
        USE_SR: ttgl.constexpr,
        NEED_ROW: ttgl.constexpr,
        NEED_COL: ttgl.constexpr,
        TRACK_NEXT_AMAX: ttgl.constexpr,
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

        while tile_id < total_tiles:
            m_id = tile_id // tiles_per_m
            rem = tile_id % tiles_per_m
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


# =============================================================================
# 2. Triton 3.9 Fast `Add+RMSNorm Stats` & Persistent Multi-Row RMSNorm Bwd (Pillars 3, 4)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _w13_add_rmsnorm_stats_exact_kernel(
        x_ptr,                  # [R, D] bf16/fp32
        res_ptr,                # [R, D] (unused if not HAS_RESIDUAL)
        x_sum_out_ptr,          # [R, D] (unused if not HAS_RESIDUAL)
        rstd_out_ptr,           # [R] fp32
        R,
        eps: tl.constexpr,
        D: tl.constexpr,
        NUM_C_TILES: tl.constexpr,
        BLOCK_R: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
    ):
        """Exact-BF16-rounding `Add+RMSNorm Stats` using exact `128`-wide chunk reduction (100% bit-exact w/ `second_opt`!)."""
        pid = tl.program_id(0).to(tl.int64)
        R64 = tl.full((), R, tl.int64)
        D64 = tl.full((), D, tl.int64)
        r_offs = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        outer_c = tl.arange(0, 128).to(tl.int64)
        r_mask = r_offs < R64

        sq_acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
        for tc in range(0, NUM_C_TILES):
            c_offs = tl.full((), tc, tl.int64) * 128 + outer_c
            c_mask = c_offs < D64
            m = r_mask[:, None] & c_mask[None, :]
            offs = r_offs[:, None] * D64 + c_offs[None, :]
            xv = tl.load(x_ptr + offs, mask=m, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if HAS_RESIDUAL:
                rv = tl.load(res_ptr + offs, mask=m, other=0.0, eviction_policy="evict_first").to(tl.float32)
                s_out = (xv + rv).to(x_sum_out_ptr.dtype.element_ty)
                tl.store(x_sum_out_ptr + offs, s_out, mask=m)
                sv = s_out.to(tl.float32)
            else:
                sv = xv
            sq_acc += tl.sum(sv * sv, axis=1)

        rstd = tl.where(r_mask, tl.math.rsqrt(sq_acc * (1.0 / D) + eps), 0.0)
        tl.store(rstd_out_ptr + r_offs, rstd, mask=r_mask)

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
    xf = x_2d.float().reshape(R_pad, C // 32, 32)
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
    x_pad = torch.nn.functional.pad(xc.float(), (0, 0, 0, R_pad - R)) if R_pad != R else xc.float()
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
    x_cat = torch.cat([c0.float(), c1.float()], dim=pa)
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

    # Direct FP32 master-weight quantization when autocast is disabled (zero FP32->BF16 double-quant!)
    target_dtype = _w13_resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()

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

    target_dtype = _w13_resolve_cuda_compute_dtype(x0)
    c0 = (x0.to(dtype=target_dtype) if x0.dtype != target_dtype else x0).contiguous()
    c1 = (x1.to(dtype=target_dtype) if x1.dtype != target_dtype else x1).contiguous()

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
    # Zero-copy BLHD-strided view -> direct 48 KiB 4xSM 2D TMA (`2.04x`!)
    x_blhd = x_bhld.transpose(1, 2)
    if x_blhd.is_contiguous():
        target_dtype = _w13_resolve_cuda_compute_dtype(x_bhld)
        x_2d = x_blhd.reshape(R, C)
        if x_2d.dtype != target_dtype:
            x_2d = x_2d.to(dtype=target_dtype).contiguous()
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
    hc = (h_pre.to(dtype=target_dtype) if h_pre.dtype != target_dtype else h_pre).contiguous()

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

    return _fr2._mxfp8_relu2_fwd_quant_v1(hc, bool(dual_axis))


def _impl_w13_mxfp8_relu2_bwd_tma(
    h_pre: torch.Tensor,
    da: torch.Tensor,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if h_pre.ndim != 2 or da.shape != h_pre.shape:
        raise ValueError(f"Expected matching 2D [R, C] tensors, got {tuple(h_pre.shape)} vs {tuple(da.shape)}")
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
    hc = (h_pre.to(dtype=target_dtype) if h_pre.dtype != target_dtype else h_pre).contiguous()
    dac = (da.to(dtype=target_dtype) if da.dtype != target_dtype else da).contiguous()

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
    target_dtype = _w13_resolve_cuda_compute_dtype(x)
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
    # #981-2: the TMA fast path indexes `residual` with x's [R, D] geometry -> validate before ANY dispatch
    # (the `second_opt` fallback raises the same error; the TMA path used to read out of bounds instead).
    if has_residual and tuple(residual.shape) != tuple(x.shape):
        raise ValueError(f"residual shape {tuple(residual.shape)} != x shape {tuple(x.shape)}")
    if weight.numel() < D:
        raise ValueError(f"RMSNorm weight numel {weight.numel()} < D={D}")

    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    rc = (
        (residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual).contiguous()
        if has_residual
        else xc
    )
    wc = weight.contiguous()

    # Exact-BF16-rounding 2-stage TMA 48K path (bit-exact with _wave7_rmsnorm_mxfp8_1stage_u32_kernel!)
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
        s1_args = (xc, rc, x_eff, rstd, R)
        s1_kw = {
            "eps": float(eps),
            "D": D,
            "NUM_C_TILES": num_c,
            "BLOCK_R": BLOCK_R,
            "HAS_RESIDUAL": bool(has_residual),
            "num_warps": 4,
        }
        s1_ck = ("w13_rn_stats", dev.index, D, num_c, bool(has_residual), float(eps), _w13_int_spec_tag(R))
        s1_aud = ("w13_rn_stats", dev.index, D, bool(has_residual))
        _w13_fast_triton_launch(_w13_add_rmsnorm_stats_exact_kernel, s1_ck, s1_aud, (n_s1,), s1_args, s1_kw, dev)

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
        s2_kw = {"FP8_MAX": FP8_E4M3_MAX, "DUAL_AXIS": bool(dual_axis), "num_warps": 4}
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
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [N, D] tensor, got {tuple(x.shape)}")
    N, D = int(x.shape[0]), int(x.shape[1])
    dev = x.device
    target_dtype = _w13_resolve_cuda_compute_dtype(x)
    if N == 0 or D == 0:
        return (
            torch.empty((N, D), device=dev, dtype=target_dtype),
            torch.zeros((D,), device=dev, dtype=weight.dtype),
        )
    if target_dtype == torch.float64:
        xf = x.to(torch.float64)
        wf = weight.to(torch.float64)
        rs = rstd.to(torch.float64).unsqueeze(-1)
        dy = dy1.to(torch.float64)
        if has_dy2:
            dy = dy + dy2.to(torch.float64)
        if has_dy3:
            dy = dy + dy3.to(torch.float64)
        if has_dy4:
            dy = dy + dy4.to(torch.float64)
        xhat = xf * rs
        dw = (dy * xhat).sum(dim=0).to(dtype=weight.dtype)
        wdy = dy * wf
        c = (wdy * xhat).mean(dim=-1, keepdim=True)
        dx = (wdy - xhat * c) * rs
        if has_dsum:
            dx = dx + dsum.to(torch.float64)
        return dx.to(dtype=target_dtype), dw

    if _HAS_TRITON and x.is_cuda and target_dtype != torch.float64 and D <= 4096 and N >= 128:
        xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
        wc = weight.contiguous()
        dy1c = (dy1.to(dtype=target_dtype) if dy1.dtype != target_dtype else dy1).contiguous()
        dy2c = (dy2.to(dtype=target_dtype) if dy2.dtype != target_dtype else dy2).contiguous() if has_dy2 else dy1c
        dy3c = (dy3.to(dtype=target_dtype) if dy3.dtype != target_dtype else dy3).contiguous() if has_dy3 else dy1c
        dy4c = (dy4.to(dtype=target_dtype) if dy4.dtype != target_dtype else dy4).contiguous() if has_dy4 else dy1c
        dsumc = (dsum.to(dtype=target_dtype) if dsum.dtype != target_dtype else dsum).contiguous() if has_dsum else dy1c
        rstdc = rstd.contiguous()

        BLOCK_D = triton.next_power_of_2(D)
        n_dy = 1 + int(has_dy2) + int(has_dy3) + int(has_dy4)
        # Keep peak live regs <= 128 (0 spills!): BLOCK_R=4 for 1-way/2-way, BLOCK_R=2 for 3-way/4-way AND for
        # BLOCK_D >= 4096 (#1053-4: D=4096 with BLOCK_R=4 spilled 12-24 B on sm_103a).
        BLOCK_R = 2 if (n_dy > 2 or BLOCK_D >= 4096) else 4
        nw = 8 if BLOCK_D >= 1024 else 4
        n_progs = min(triton.cdiv(N, BLOCK_R), _w13_num_sms(dev) * 2)
        dx = torch.empty((N, D), device=dev, dtype=target_dtype)
        dw_part = torch.empty((n_progs, D), device=dev, dtype=torch.float32)

        rb_args = (xc, wc, dy1c, dy2c, dy3c, dy4c, dsumc, rstdc, dx, dw_part, N)
        rb_kw = {
            "D": D,
            "BLOCK_R": BLOCK_R,
            "BLOCK_D": BLOCK_D,
            "HAS_DY2": bool(has_dy2),
            "HAS_DY3": bool(has_dy3),
            "HAS_DY4": bool(has_dy4),
            "HAS_DSUM": bool(has_dsum),
            "num_warps": nw,
        }
        rb_ck = (
            "w13_rnbwd_br", dev.index, xc.dtype, wc.dtype, rstdc.dtype,
            D, BLOCK_R, BLOCK_D, bool(has_dy2), bool(has_dy3), bool(has_dy4), bool(has_dsum), nw,
            _w13_int_spec_tag(N),
        )
        rb_aud = ("w13_rnbwd_br", dev.index, xc.dtype, D, BLOCK_R, bool(has_dy2), bool(has_dy3), bool(has_dsum))
        _w13_fast_triton_launch(_w13_rmsnorm_bwd_multi_br_kernel, rb_ck, rb_aud, (n_progs,), rb_args, rb_kw, dev)
        return dx, dw_part.sum(dim=0).to(dtype=wc.dtype)

    return _so_nv4q._exec_rmsnorm_bwd_multi(
        x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum
    )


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
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [M, D] tensor, got {tuple(x.shape)}")
    M, D = int(x.shape[0]), int(x.shape[1])
    dev = x.device
    target_dtype = _w13_resolve_cuda_compute_dtype(x)
    if M == 0 or D == 0:
        return (
            torch.empty((M, D), device=dev, dtype=target_dtype),
            torch.zeros((D,), device=dev, dtype=weight.dtype),
        )
    s = max(1, int(stride))
    H_k, W_k = _ceil_div(H, s), _ceil_div(W, s)
    L_kv = int(n_prefix) + int(H) * int(W) + max(0, int(T) - 1) * H_k * W_k
    # #962-5: validate the AsymKV geometry BEFORE any kernel (the fast kernel divides by L / HW / W in `int32` and
    # gathers `dh_kv` rows from it, so bad geometry = div-by-zero or out-of-bounds HBM reads).
    if int(B) < 1 or int(L) < 1 or int(T) < 1 or int(H) < 1 or int(W) < 1 or int(n_prefix) < 0:
        raise ValueError(f"AsymKV bwd needs B, L, T, H, W >= 1 and n_prefix >= 0, got B={B} L={L} T={T} H={H} W={W} n_prefix={n_prefix}")
    if M != int(B) * int(L):
        raise ValueError(f"AsymKV bwd: x rows M={M} != B*L={int(B) * int(L)}")
    if int(L) != int(n_prefix) + int(T) * int(H) * int(W):
        raise ValueError(f"AsymKV bwd: L={L} != n_prefix + T*H*W = {int(n_prefix) + int(T) * int(H) * int(W)}")
    M_kv = int(B) * L_kv
    if has_q and tuple(dh_q.shape) != (M, D):
        raise ValueError(f"AsymKV bwd: dh_q shape {tuple(dh_q.shape)} != {(M, D)}")
    if has_k and tuple(dh_kv_k.shape) != (M_kv, D):
        raise ValueError(f"AsymKV bwd: dh_kv_k shape {tuple(dh_kv_k.shape)} != {(M_kv, D)}")
    if has_v and tuple(dh_kv_v.shape) != (M_kv, D):
        raise ValueError(f"AsymKV bwd: dh_kv_v shape {tuple(dh_kv_v.shape)} != {(M_kv, D)}")
    if has_dsum and dsum.numel() != M * D:
        raise ValueError(f"AsymKV bwd: dsum numel {dsum.numel()} != M*D={M * D}")
    if rstd.numel() < M:
        raise ValueError(f"AsymKV bwd: rstd numel {rstd.numel()} < M={M}")
    if weight.numel() < D:
        raise ValueError(f"AsymKV bwd: weight numel {weight.numel()} < D={D}")

    if target_dtype == torch.float64:
        xf = x.to(torch.float64)
        wf = weight.to(torch.float64)
        rs = rstd.to(torch.float64).unsqueeze(-1)
        dy = dh_q.to(torch.float64) if has_q else torch.zeros_like(xf)
        if has_k or has_v:
            dkv = (dh_kv_k.to(torch.float64) if has_k else 0.0) + (dh_kv_v.to(torch.float64) if has_v else 0.0)
            dkv_3d = dkv.view(int(B), L_kv, D)
            dy_3d = dy.view(int(B), int(L), D)
            full_cut = int(n_prefix) + int(H) * int(W)
            dy_3d[:, :full_cut, :] = dy_3d[:, :full_cut, :] + dkv_3d[:, :full_cut, :]
            if int(T) > 1:
                tail_k = dkv_3d[:, full_cut:, :].view(int(B), int(T) - 1, H_k, W_k, D)
                y_idx = torch.arange(int(H), device=dev) // s
                x_idx = torch.arange(int(W), device=dev) // s
                cnt_y = torch.clamp(int(H) - y_idx * s, max=s)
                cnt_x = torch.clamp(int(W) - x_idx * s, max=s)
                inv = 1.0 / (cnt_y[:, None] * cnt_x[None, :]).to(torch.float64).unsqueeze(-1)
                unp = tail_k[:, :, y_idx[:, None], x_idx[None, :], :] * inv
                dy_3d[:, full_cut:, :] = dy_3d[:, full_cut:, :] + unp.reshape(int(B), (int(T) - 1) * int(H) * int(W), D)
            dy = dy_3d.reshape(M, D)
        xhat = xf * rs
        dw = (dy * xhat).sum(dim=0).to(dtype=weight.dtype)
        wdy = dy * wf
        c = (wdy * xhat).mean(dim=-1, keepdim=True)
        dx = (wdy - xhat * c) * rs
        if has_dsum:
            dx = dx + dsum.to(torch.float64)
        return dx.to(dtype=target_dtype), dw

    if (
        _HAS_TRITON
        and x.is_cuda
        and target_dtype != torch.float64
        and D <= 4096
        and M >= 128
        and M == int(B) * int(L)
        and M + 8 < 2147483647  # int32 spatial math on rows (incl. masked BLOCK_R tail) and kv rows (M_kv <= M)
        and M_kv + 8 < 2147483647
    ):
        xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
        wc = weight.contiguous()
        rstdc = rstd.contiguous()
        dhqc = (dh_q.to(dtype=target_dtype) if dh_q.dtype != target_dtype else dh_q).contiguous() if has_q else xc
        dhkc = (dh_kv_k.to(dtype=target_dtype) if dh_kv_k.dtype != target_dtype else dh_kv_k).contiguous() if has_k else xc
        dhvc = (dh_kv_v.to(dtype=target_dtype) if dh_kv_v.dtype != target_dtype else dh_kv_v).contiguous() if has_v else xc
        dsumc = (dsum.to(dtype=target_dtype) if dsum.dtype != target_dtype else dsum).contiguous() if has_dsum else xc

        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_R = 4
        nw = 8 if BLOCK_D >= 1024 else 4
        n_progs = min(triton.cdiv(M, BLOCK_R), _w13_num_sms(dev) * 2)
        dx = torch.empty((M, D), device=dev, dtype=target_dtype)
        dw_part = torch.empty((n_progs, D), device=dev, dtype=torch.float32)

        ab_args = (xc, wc, rstdc, dhqc, dhkc, dhvc, dsumc, dx, dw_part, M, int(L), L_kv, int(n_prefix), int(H), int(W), H_k, W_k)
        ab_kw = {
            "D": D,
            "STRIDE": s,
            "BLOCK_R": BLOCK_R,
            "BLOCK_D": BLOCK_D,
            "HAS_Q": bool(has_q),
            "HAS_K": bool(has_k),
            "HAS_V": bool(has_v),
            "HAS_DSUM": bool(has_dsum),
            "num_warps": nw,
        }
        ab_ck = (
            "w13_asymkv_bwd_br", dev.index, xc.dtype, wc.dtype, rstdc.dtype,
            D, s, BLOCK_R, BLOCK_D, bool(has_q), bool(has_k), bool(has_v), bool(has_dsum), nw,
            _w13_int_spec_tag(M), _w13_int_spec_tag(int(L)), _w13_int_spec_tag(L_kv),
            _w13_int_spec_tag(int(n_prefix)), _w13_int_spec_tag(int(H)), _w13_int_spec_tag(int(W)),
            _w13_int_spec_tag(H_k), _w13_int_spec_tag(W_k),
        )
        ab_aud = ("w13_asymkv_bwd_br", dev.index, xc.dtype, D, s, bool(has_q), bool(has_k), bool(has_v), bool(has_dsum))
        _w13_fast_triton_launch(_w13_rmsnorm_bwd_asym_kv_br_kernel, ab_ck, ab_aud, (n_progs,), ab_args, ab_kw, dev)
        return dx, dw_part.sum(dim=0).to(dtype=wc.dtype)

    return _so_nv4q._exec_rmsnorm_bwd_asym_kv_dsum(
        x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, s
    )


# --- Custom Op Registrations (`gb300_w13_sm103::*`) ---

@torch.library.custom_op("gb300_w13_sm103::mxfp8_quant_tma_v1", mutates_args=())
def _w13_mxfp8_quant_tma_op(
    x: torch.Tensor, out_is_e5m2: bool, need_row: bool, need_col: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_w13_mxfp8_quant_tma(x, out_is_e5m2, need_row, need_col)


@_w13_mxfp8_quant_tma_op.register_fake
def _w13_mxfp8_quant_tma_fake(x: torch.Tensor, out_is_e5m2: bool, need_row: bool, need_col: bool):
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
    R, D = x.shape[0], x.shape[1]
    dev = x.device
    dt = _w13_resolve_cuda_compute_dtype(x)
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
) -> tuple[torch.Tensor, torch.Tensor]:
    return _impl_w13_rmsnorm_bwd_multi_fast(
        x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum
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
):
    return (
        torch.empty(x.shape, device=x.device, dtype=_w13_resolve_cuda_compute_dtype(x)),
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
) -> tuple[torch.Tensor, torch.Tensor]:
    return _impl_w13_rmsnorm_bwd_asym_kv_dsum_fast(
        x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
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
):
    return (
        torch.empty(x.shape, device=x.device, dtype=_w13_resolve_cuda_compute_dtype(x)),
        torch.empty(weight.shape, device=weight.device, dtype=weight.dtype),
    )


# Public `AutocastCUDA` registrations (`float64`-preserving, never silent FP32!)
_W13_AUTOCAST_LIB = torch.library.Library("gb300_w13_sm103", "IMPL")


def _ac_w13_mxfp8_quant(x, out_is_e5m2, need_row, need_col):
    dt = torch.get_autocast_dtype("cuda")
    xc = _w13_cast_cuda_autocast_fp(x, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_mxfp8_quant_tma_op(xc, out_is_e5m2, need_row, need_col)


def _ac_w13_mxfp8_quant_packed2(x0, x1, pack_axis, out_is_e5m2, need_row, need_col):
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
    dt = torch.get_autocast_dtype("cuda")
    hc = _w13_cast_cuda_autocast_fp(h_pre, dt)
    dac = _w13_cast_cuda_autocast_fp(da, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_mxfp8_relu2_bwd_tma_op(hc, dac, dual_axis)


def _ac_w13_add_rmsnorm_mxfp8(x, residual, weight, eps, has_residual, write_y, dual_axis):
    dt = torch.get_autocast_dtype("cuda")
    xc = _w13_cast_cuda_autocast_fp(x, dt)
    rc = _w13_cast_cuda_autocast_fp(residual, dt) if has_residual else residual
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_add_rmsnorm_mxfp8_tma_op(xc, rc, weight, eps, has_residual, write_y, dual_axis)


def _ac_w13_rmsnorm_bwd_multi(x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum):
    dt = torch.get_autocast_dtype("cuda")
    xc = _w13_cast_cuda_autocast_fp(x, dt)
    d1 = _w13_cast_cuda_autocast_fp(dy1, dt)
    d2 = _w13_cast_cuda_autocast_fp(dy2, dt) if has_dy2 else dy2
    d3 = _w13_cast_cuda_autocast_fp(dy3, dt) if has_dy3 else dy3
    d4 = _w13_cast_cuda_autocast_fp(dy4, dt) if has_dy4 else dy4
    ds = _w13_cast_cuda_autocast_fp(dsum, dt) if has_dsum else dsum
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_rmsnorm_bwd_multi_fast_op(xc, weight, d1, d2, d3, d4, ds, rstd, has_dy2, has_dy3, has_dy4, has_dsum)


def _ac_w13_rmsnorm_bwd_asym_kv(
    x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
):
    dt = torch.get_autocast_dtype("cuda")
    xc = _w13_cast_cuda_autocast_fp(x, dt)
    dq = _w13_cast_cuda_autocast_fp(dh_q, dt) if has_q else dh_q
    dk = _w13_cast_cuda_autocast_fp(dh_kv_k, dt) if has_k else dh_kv_k
    dv = _w13_cast_cuda_autocast_fp(dh_kv_v, dt) if has_v else dh_kv_v
    ds = _w13_cast_cuda_autocast_fp(dsum, dt) if has_dsum else dsum
    with torch.amp.autocast("cuda", enabled=False):
        return _w13_rmsnorm_bwd_asym_kv_dsum_fast_op(
            xc, weight, rstd, dq, dk, dv, ds, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
        )


_W13_AUTOCAST_LIB.impl("mxfp8_quant_tma_v1", _ac_w13_mxfp8_quant, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("mxfp8_quant_packed2_tma_v1", _ac_w13_mxfp8_quant_packed2, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("mxfp8_bhld_to_blc_tma_v1", _ac_w13_mxfp8_bhld_to_blc, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("mxfp8_relu2_fwd_tma_v1", _ac_w13_mxfp8_relu2_fwd, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("mxfp8_relu2_bwd_tma_v1", _ac_w13_mxfp8_relu2_bwd, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("add_rmsnorm_mxfp8_tma_v1", _ac_w13_add_rmsnorm_mxfp8, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("rmsnorm_bwd_multi_fast_v1", _ac_w13_rmsnorm_bwd_multi, "AutocastCUDA")
_W13_AUTOCAST_LIB.impl("rmsnorm_bwd_asym_kv_dsum_fast_v1", _ac_w13_rmsnorm_bwd_asym_kv, "AutocastCUDA")


def _exec_w13_mxfp8_quant(x: torch.Tensor, out_is_e5m2: bool, need_row: bool, need_col: bool):
    if _w13_use_eager_fastpath(x):
        return _impl_w13_mxfp8_quant_tma(x, out_is_e5m2, need_row, need_col)
    return _w13_mxfp8_quant_tma_op(x, out_is_e5m2, need_row, need_col)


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
):
    if _w13_use_eager_fastpath(x):
        return _impl_w13_rmsnorm_bwd_multi_fast(
            x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum
        )
    return _w13_rmsnorm_bwd_multi_fast_op(
        x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum
    )


def _exec_w13_rmsnorm_bwd_asym_kv_dsum(
    x: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor, dh_q: torch.Tensor, dh_kv_k: torch.Tensor,
    dh_kv_v: torch.Tensor, dsum: torch.Tensor, has_q: bool, has_k: bool, has_v: bool, has_dsum: bool,
    B: int, L: int, n_prefix: int, T: int, H: int, W: int, stride: int,
):
    if _w13_use_eager_fastpath(x):
        return _impl_w13_rmsnorm_bwd_asym_kv_dsum_fast(
            x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
        )
    return _w13_rmsnorm_bwd_asym_kv_dsum_fast_op(
        x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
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
        and x.is_contiguous()
        and R >= 128
        and C >= 128
        and (C % 64 == 0)
        and ((x.data_ptr() & 15) == 0)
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`64B` Hardware TMA-Store NVFP4 (`48K` `4xSM` `1.72x-1.85x` BF16!) + C-cached direct `FP32` weight dispatch (`100%` bit-exact!)."""
    fm = int(fuse_mode)
    s_idx = int(site_idx)
    if (
        _w13_use_eager_fastpath(x)
        and (not force_exact_amax)
        and fm in (0, 1, 2)
        and x.ndim == 2
        and x.shape[0] > 0
        and x.shape[1] > 0
        and (x.shape[1] % 64 == 0)
        and amax_ring.is_cuda
        and amax_ring.is_contiguous()
        and amax_ring.dtype == torch.int32
        and amax_ring.numel() >= (s_idx + 1) * _so_nv4m.NVFP4_RING_SLOTS
        and _so_nv4m._is_ring_site_seeded(amax_ring, s_idx)
        and (need_row or need_col)
    ):
        xc = x if x.is_contiguous() else x.contiguous()
        dac = da if (fm != 2 or da.is_contiguous()) else da.contiguous()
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

        eff_seed = _so_nv4m._next_sr_seed() if (use_sr and auto_sr) else int(sr_seed)
        eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if use_sr else 0

        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

        amax_slot = amax_ring[s_idx, 4:5]
        next_slot = amax_ring[s_idx, 5:6]
        scale_mult = float(headroom) / NVFP4_MAX_PRODUCT
        slot_align_tag = ((amax_slot.data_ptr() & 15) == 0, (next_slot.data_ptr() & 15) == 0)

        # Pillar 6 Fast Path: `64B` Hardware TMA-Store BF16 NVFP4 (`1.72x - 1.85x`, `100%` bit-exact!)
        if _w13_can_use_nvfp4_tmastore(xc, R, C, use_rht) and (
            fm != 2 or _w13_can_use_nvfp4_tmastore(dac, R, C, use_rht)
        ):
            q64_desc = _g_sm103._get_q64_tma_desc(dev)
            x_desc = TensorDescriptor.from_tensor(xc, [128, 128], _W13_LAY128_BF16)
            qr_desc = TensorDescriptor.from_tensor(q_row_u16, [128, 32], _W13_LAY32_U16)
            qc_desc = TensorDescriptor.from_tensor(q_col_u16, [128, 32], _W13_LAY32_U16) if need_col else qr_desc

            if fm == 0:
                n_ctas = min(num_r_tiles * num_c_tiles, _w13_num_sms(dev) * 4)
                r_args = (
                    x_desc, qr_desc, qc_desc, q64_desc, amax_slot, next_slot, s_global, s_row_u32, s_col_u32,
                    R_pad, C, num_r_tiles, num_c_tiles, num_c_atoms, num_r_atoms, eff_seed_i, scale_mult,
                )
                ce_vals = (bool(use_sr), bool(need_row), bool(need_col), True)
                kw = {
                    "USE_SR": bool(use_sr), "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
                    "TRACK_NEXT_AMAX": True, "num_warps": 4, "maxnreg": 128,
                }
                ck_key = (
                    "w13_nv4_tmas48k", dev.index, bool(use_sr), bool(need_row), bool(need_col), slot_align_tag,
                    _w13_int_spec_tag(R_pad), _w13_int_spec_tag(C),
                    _w13_int_spec_tag(num_r_tiles), _w13_int_spec_tag(num_c_tiles),
                    _w13_int_spec_tag(num_c_atoms), _w13_int_spec_tag(num_r_atoms),
                )
                aud_key = ("w13_nv4_tmas48k", dev.index, bool(use_sr), bool(need_row), bool(need_col))
                _w13_fast_tma_launch(
                    _w13_nvfp4_tmastore_48k_kernel, ck_key, aud_key, (n_ctas,), r_args, ce_vals, kw, dev,
                    skip_align_indices=(4, 5), skip_eq1_indices=(15,),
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
                    "w13_nv4_r2_tmas48k", dev.index, bool(need_row), bool(need_col), slot_align_tag,
                    _w13_int_spec_tag(num_r_tiles), _w13_int_spec_tag(num_c_tiles),
                    _w13_int_spec_tag(num_c_atoms), _w13_int_spec_tag(num_r_atoms),
                )
                aud_key = ("w13_nv4_r2_tmas48k", dev.index, bool(need_row), bool(need_col))
                _w13_fast_tma_launch(
                    _w13_nvfp4_relu2_fwd_tmastore_kernel, ck_key, aud_key, (n_ctas,), r_args, ce_vals, kw, dev,
                    skip_align_indices=(5, 6),
                )
            else:  # fm == 2 (Option-1 BF16 h_pre + da -> 80K 2xSM Dual-TMA + 64B TMA store!)
                da_desc = TensorDescriptor.from_tensor(dac, [128, 128], _W13_LAY128_BF16)
                n_ctas = min(num_r_tiles * num_c_tiles, _w13_num_sms(dev) * 2)
                r_args = (
                    x_desc, da_desc, qr_desc, qc_desc, q64_desc, s_global, amax_slot, next_slot, s_global,
                    s_row_u32, s_col_u32, R_pad, C, num_r_tiles, num_c_tiles, num_c_atoms, num_r_atoms,
                    eff_seed_i, scale_mult,
                )
                ce_vals = (False, bool(use_sr), bool(need_row), bool(need_col), True)
                kw = {
                    "IS_FP8_HPOS": False, "USE_SR": bool(use_sr), "NEED_ROW": bool(need_row),
                    "NEED_COL": bool(need_col), "TRACK_NEXT_AMAX": True, "num_warps": 4, "maxnreg": 128,
                }
                ck_key = (
                    "w13_nv4_fm2_tmas80k", dev.index, bool(use_sr), bool(need_row), bool(need_col), slot_align_tag,
                    _w13_int_spec_tag(R_pad), _w13_int_spec_tag(C),
                    _w13_int_spec_tag(num_r_tiles), _w13_int_spec_tag(num_c_tiles),
                    _w13_int_spec_tag(num_c_atoms), _w13_int_spec_tag(num_r_atoms),
                )
                aud_key = ("w13_nv4_fm2_tmas80k", dev.index, bool(use_sr), bool(need_row), bool(need_col))
                _w13_fast_tma_launch(
                    _w13_nvfp4_dh_bwd_tmastore_kernel, ck_key, aud_key, (n_ctas,), r_args, ce_vals, kw, dev,
                    skip_align_indices=(6, 7), skip_eq1_indices=(17,),
                )
        else:
            # Direct FP32 master weights & small/non-RHT shapes via C-cached Triton (`0` double-quant!)
            q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else xc
            use_ptx = is_wave13_mxfp8_sm103_available(dev)
            dac_arg = dac if dac.numel() > 0 else xc
            nw = 8 if fm == 2 else 4
            r_args = (
                xc, dac_arg, q64_mat, amax_slot, next_slot, s_global,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32,
                R, R_pad, C, num_c_atoms, num_r_atoms, eff_seed_i, scale_mult,
            )
            kw = {
                "FUSE_MODE": fm, "USE_RHT": bool(use_rht), "USE_SR": bool(use_sr),
                "USE_PTX": use_ptx, "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
                "TRACK_NEXT_AMAX": True, "IS_DELAYED": True, "num_warps": nw,
            }
            ck_key = (
                "w13_so_nv4_sl", dev.index, xc.dtype, dac_arg.dtype, fm,
                bool(use_rht), bool(use_sr), use_ptx, bool(need_row), bool(need_col), nw, slot_align_tag,
                _w13_int_spec_tag(R), _w13_int_spec_tag(R_pad), _w13_int_spec_tag(C),
                _w13_int_spec_tag(num_c_atoms), _w13_int_spec_tag(num_r_atoms),
            )
            _w13_fast_triton_launch(
                _so_nv4m._nvfp4_single_load_128x128_kernel, ck_key, None, (num_r_tiles, num_c_tiles),
                r_args, kw, dev, skip_align_indices=(3, 4), skip_eq1_indices=(15,),
            )

        return (
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_global,
        )

    if use_gluon_v2:
        return _g_sm103._exec_gluon_nvfp4_quant_delayed(
            x, da, amax_ring, s_idx, headroom, fm, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax
        )
    return _so_nv4m._nvfp4_single_load_delayed_v1(
        x, da, amax_ring, s_idx, float(headroom), fm,
        bool(use_rht), bool(use_sr), bool(auto_sr), int(sr_seed),
        bool(need_row), bool(need_col), bool(force_exact_amax),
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
):
    """`64 KiB` (`3xSM`) `64B` TMA-Store Opt-2 `ReLU^2` + FP8 `h_pos` Save FWD (`1.31x-1.33x`, `100%` bit-exact!)."""
    s_idx = int(site_idx)
    if (
        _w13_use_eager_fastpath(h_pre)
        and (not force_exact_amax)
        and h_pre.ndim == 2
        and _w13_can_use_nvfp4_tmastore(h_pre, int(h_pre.shape[0]), int(h_pre.shape[1]), use_rht)
        and amax_ring.is_cuda
        and amax_ring.is_contiguous()
        and amax_ring.dtype == torch.int32
        and amax_ring.numel() >= (s_idx + 1) * _so_nv4m.NVFP4_RING_SLOTS
        and _so_nv4m._is_ring_site_seeded(amax_ring, s_idx)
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

        amax_slot = amax_ring[s_idx, 4:5]
        next_slot = amax_ring[s_idx, 5:6]
        slot_align_tag = ((amax_slot.data_ptr() & 15) == 0, (next_slot.data_ptr() & 15) == 0)

        h_desc = TensorDescriptor.from_tensor(h_pre, [128, 128], _W13_LAY128_BF16)
        hp_desc = TensorDescriptor.from_tensor(hpos, [128, 128], _W13_LAY128_FP8) if save_hpos else h_desc
        qr_desc = TensorDescriptor.from_tensor(q_row_u16, [128, 32], _W13_LAY32_U16)
        qc_desc = TensorDescriptor.from_tensor(q_col_u16, [128, 32], _W13_LAY32_U16) if need_col else qr_desc
        q64_desc = _g_sm103._get_q64_tma_desc(dev)

        mult = 3 if save_hpos else 4
        n_ctas = min(nr * nc, _w13_num_sms(dev) * mult)
        # #962-3c: CURRENT h_pre amax (1 device reduction, 0 host syncs) clamps the h_pos scale from below.
        hmax = h_pre.amax() if save_hpos else h_pre
        r_args = (
            h_desc, hp_desc, qr_desc, qc_desc, q64_desc, amax_slot, next_slot,
            s_a, s_h if save_hpos else s_a, hmax, s_row_u32, s_col_u32,
            nr, nc, nca, nra, float(headroom_a) / NVFP4_MAX_PRODUCT, float(headroom_hpos) / FP8_E4M3_MAX,
        )
        ce_vals = (bool(need_row), bool(need_col), bool(save_hpos), True)
        kw = {
            "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col), "SAVE_HPOS": bool(save_hpos),
            "TRACK_NEXT_AMAX": True, "num_warps": 4, "maxnreg": 128,
        }
        ck_key = (
            "w13_opt2_fwd_tmas64k", dev.index, bool(need_row), bool(need_col), bool(save_hpos), slot_align_tag,
            _w13_int_spec_tag(nr), _w13_int_spec_tag(nc), _w13_int_spec_tag(nca), _w13_int_spec_tag(nra),
        )
        aud_key = ("w13_opt2_fwd_tmas64k", dev.index, bool(need_row), bool(need_col), bool(save_hpos))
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

    return _opt2._exec_opt2_relu2_save_fp8_hpos(
        h_pre, amax_ring, s_idx, headroom_a, headroom_hpos, use_rht, need_row, need_col, save_hpos, force_exact_amax
    )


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
    if (
        _w13_use_eager_fastpath(da)
        and (not force_exact_amax)
        and hpos_fp8.ndim == 2
        and da.shape == hpos_fp8.shape
        and hpos_fp8.dtype == torch.float8_e4m3fn
        and hpos_fp8.is_contiguous()
        and ((hpos_fp8.data_ptr() & 15) == 0)
        and _w13_can_use_nvfp4_tmastore(da, int(da.shape[0]), int(da.shape[1]), use_rht)
        and amax_ring.is_cuda
        and amax_ring.is_contiguous()
        and amax_ring.dtype == torch.int32
        and amax_ring.numel() >= (s_idx + 1) * _so_nv4m.NVFP4_RING_SLOTS
        and _so_nv4m._is_ring_site_seeded(amax_ring, s_idx)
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
        slot_align_tag = ((amax_slot.data_ptr() & 15) == 0, (next_slot.data_ptr() & 15) == 0)

        hp_desc = TensorDescriptor.from_tensor(hpos_fp8, [128, 128], _W13_LAY128_FP8)
        da_desc = TensorDescriptor.from_tensor(da, [128, 128], _W13_LAY128_BF16)
        qr_desc = TensorDescriptor.from_tensor(q_row_u16, [128, 32], _W13_LAY32_U16)
        qc_desc = TensorDescriptor.from_tensor(q_col_u16, [128, 32], _W13_LAY32_U16) if need_col else qr_desc
        q64_desc = _g_sm103._get_q64_tma_desc(dev)

        n_ctas = min(nr * nc, _w13_num_sms(dev) * 3)
        r_args = (
            hp_desc, da_desc, qr_desc, qc_desc, q64_desc, s_hpos, amax_slot, next_slot, s_glob,
            s_row_u32, s_col_u32, R_pad, C, nr, nc, nca, nra, eff_seed_i, float(headroom) / NVFP4_MAX_PRODUCT,
        )
        ce_vals = (True, bool(use_sr), bool(need_row), bool(need_col), True)
        kw = {
            "IS_FP8_HPOS": True, "USE_SR": bool(use_sr), "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col), "TRACK_NEXT_AMAX": True, "num_warps": 4, "maxnreg": 128,
        }
        ck_key = (
            "w13_opt2_bwd_tmas64k", dev.index, bool(use_sr), bool(need_row), bool(need_col), slot_align_tag,
            _w13_int_spec_tag(R_pad), _w13_int_spec_tag(C),
            _w13_int_spec_tag(nr), _w13_int_spec_tag(nc), _w13_int_spec_tag(nca), _w13_int_spec_tag(nra),
        )
        aud_key = ("w13_opt2_bwd_tmas64k", dev.index, bool(use_sr), bool(need_row), bool(need_col))
        _w13_fast_tma_launch(
            _w13_nvfp4_dh_bwd_tmastore_kernel, ck_key, aud_key, (n_ctas,), r_args, ce_vals, kw, dev,
            skip_align_indices=(6, 7), skip_eq1_indices=(17,),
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
):
    """`48 KiB` (`4xSM`) `64B` TMA-Store Batched-3 `dq/dk/dv` (`PACK_MODE==1`, `100%` bit-exact!)."""
    s_idx = int(site_idx)
    pm = int(pack_mode)
    if s_idx < 0:
        raise ValueError(f"site_idx={s_idx} must be >= 0")
    if force_exact_amax:
        # #981-3: honor `force_exact_amax=True` on EVERY path (TMA + both fallbacks used to silently apply the
        # delayed ring scale). Exact 2-pass: current joint amax of x0/x1/x2 -> private scratch ring (caller's ring
        # and seeded-mask untouched), then the regular delayed kernels consume it as `slot4 * exact_mult`.
        amax = torch.stack([t.abs().amax().float() if t.numel() > 0 else t.new_zeros((), dtype=torch.float32) for t in (x0, x1, x2)]).amax()
        amax = torch.where(torch.isfinite(amax), amax, torch.zeros_like(amax))
        scratch = torch.zeros((s_idx + 1, _so_nv4m.NVFP4_RING_SLOTS), device=x0.device, dtype=torch.int32)
        scratch[s_idx, 4:5].copy_(amax.reshape(1).view(torch.int32))
        _so_nv4m._mark_ring_site_seeded(scratch, s_idx)
        return _w13_exec_nvfp4_batched3_tmastore(
            x0, x1, x2, scratch, s_idx, _W13_EXACT_RHT_MULT if use_rht else 1.0, pm,
            use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, False, use_gluon_v2=use_gluon_v2,
        )
    if amax_ring.ndim != 2 or int(amax_ring.shape[1]) != _so_nv4m.NVFP4_RING_SLOTS or int(amax_ring.shape[0]) <= s_idx:
        # #962-3b/#983-3: an undersized ring (e.g. a `[5, 6]` MLP ring for QKV `s_idx=12`) would be read/atomic_max'd
        # out of bounds by every delayed kernel -> reject instead of corrupting HBM.
        raise ValueError(
            f"amax_ring shape {tuple(amax_ring.shape)} too small for site_idx={s_idx} "
            f"(need [> {s_idx}, {_so_nv4m.NVFP4_RING_SLOTS}])"
        )
    if (
        _w13_use_eager_fastpath(x0)
        and (not force_exact_amax)
        and pm == 1
        and x0.ndim == 2
        and x0.shape == x1.shape == x2.shape
        and (int(x0.shape[1]) % 128 == 0)
        and _w13_can_use_nvfp4_tmastore(x0, int(x0.shape[0]), int(x0.shape[1]), use_rht)
        and _w13_can_use_nvfp4_tmastore(x1, int(x1.shape[0]), int(x1.shape[1]), use_rht)
        and _w13_can_use_nvfp4_tmastore(x2, int(x2.shape[0]), int(x2.shape[1]), use_rht)
        and amax_ring.is_cuda
        and amax_ring.is_contiguous()
        and amax_ring.dtype == torch.int32
        and amax_ring.numel() >= (s_idx + 1) * _so_nv4m.NVFP4_RING_SLOTS
        and _so_nv4m._is_ring_site_seeded(amax_ring, s_idx)
        and (need_row or need_col)
    ):
        R, C = int(x0.shape[0]), int(x0.shape[1])
        dev = x0.device
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        nr, nc = _ceil_div(R_pad, 128), _ceil_div(C, 128)
        nca, nra = _ceil_div(C, 64), (R_pad // 64 if need_col else 1)

        s_glob = torch.empty((1,), device=dev, dtype=torch.float32)
        if need_row:
            q_row_u8 = torch.empty((R_pad, 3 * C // 2), device=dev, dtype=torch.uint8)
            s_row_u8 = torch.empty((nr * 128, 3 * nca * 4), device=dev, dtype=torch.uint8)
        else:
            q_row_u8 = _w13_empty_sentinel(dev, torch.uint8)
            s_row_u8 = _w13_empty_sentinel(dev, torch.uint8)
        if need_col:
            q_col_u8 = torch.empty((3 * C, R_pad // 2), device=dev, dtype=torch.uint8)
            s_col_u8 = torch.empty((3 * nc * 128, nra * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_u8 = _w13_empty_sentinel(dev, torch.uint8)
            s_col_u8 = _w13_empty_sentinel(dev, torch.uint8)

        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

        eff_seed = _so_nv4m._next_sr_seed() if (use_sr and auto_sr) else int(sr_seed)
        eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if use_sr else 0

        d0 = TensorDescriptor.from_tensor(x0, [128, 128], _W13_LAY128_BF16)
        d1 = TensorDescriptor.from_tensor(x1, [128, 128], _W13_LAY128_BF16)
        d2 = TensorDescriptor.from_tensor(x2, [128, 128], _W13_LAY128_BF16)
        qr_desc = TensorDescriptor.from_tensor(q_row_u16, [128, 32], _W13_LAY32_U16)
        qc_desc = TensorDescriptor.from_tensor(q_col_u16, [128, 32], _W13_LAY32_U16) if need_col else qr_desc
        q64_desc = _g_sm103._get_q64_tma_desc(dev)

        n_ctas = min(3 * nr * nc, _w13_num_sms(dev) * 4)
        r_args = (
            d0, d1, d2, qr_desc, qc_desc, q64_desc, amax_ring, s_glob, s_row_u32, s_col_u32,
            R_pad, C, nr, nc, nca, nra, s_idx, eff_seed_i, float(headroom) / NVFP4_MAX_PRODUCT,
        )
        ce_vals = (bool(use_sr), bool(need_row), bool(need_col), True)
        kw = {
            "USE_SR": bool(use_sr), "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
            "TRACK_NEXT_AMAX": True, "num_warps": 4, "maxnreg": 128,
        }
        ck_key = (
            "w13_nv4_b3_tmas48k", dev.index, bool(use_sr), bool(need_row), bool(need_col),
            _w13_int_spec_tag(R_pad), _w13_int_spec_tag(C),
            _w13_int_spec_tag(nr), _w13_int_spec_tag(nc), _w13_int_spec_tag(nca), _w13_int_spec_tag(nra),
        )
        aud_key = ("w13_nv4_b3_tmas48k", dev.index, bool(use_sr), bool(need_row), bool(need_col))
        _w13_fast_tma_launch(
            _w13_nvfp4_batched3_tmastore_48k_kernel, ck_key, aud_key, (n_ctas,), r_args, ce_vals, kw, dev,
            skip_eq1_indices=(16, 17),
        )
        return (
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_glob,
        )

    if use_gluon_v2:
        return _g_sm103._exec_gluon_nvfp4_batched3_delayed(
            x0, x1, x2, amax_ring, s_idx, headroom, pm, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax
        )
    return _so_nv4q._exec_nvfp4_batched3_delayed(
        x0, x1, x2, amax_ring, s_idx, float(headroom), pm, bool(use_rht), bool(use_sr), bool(auto_sr), int(sr_seed), bool(need_row), bool(need_col)
    )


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
):
    """C-cached `ck.run` dispatch for `second_opt` 2-stage `(Add+)RMSNorm + NVFP4` (`0.000000` bit-exact!).

    In Gluon-v2 mode stage 1 uses `gluon_nvfp4_hyena_sm103._GLUON_RMSNORM_STATS_KERNEL` (lab fork: `rstd` from the
    STORED dtype-rounded `x_sum`, #935-10) so the Wave-13 MLP stays bit-identical with `_GluonAddRMSNormNVFP4ReLU2MLPFn`.
    """
    if has_residual and tuple(residual.shape) != tuple(x.shape):
        raise ValueError(f"residual shape {tuple(residual.shape)} != x shape {tuple(x.shape)}")
    if (
        _w13_use_eager_fastpath(x)
        and x.ndim == 2
        and x.shape[0] > 0
        and x.shape[1] > 0
        and (x.shape[1] % 64 == 0)
        and x.shape[1] <= 4096
        and (need_row or need_col)
    ):
        target_dtype = _w13_resolve_cuda_compute_dtype(x)
        xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
        rc = (
            (residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual).contiguous()
            if has_residual
            else xc
        )
        wc = weight if weight.is_contiguous() else weight.contiguous()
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
            stats_kernel, s1_ck, None, (triton.cdiv(R, BLOCK_R),), s1_args, s1_kw, dev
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

        s2_args = (
            x_sum, rstd, wc, q64_mat, s_glob_row, s_glob_col,
            q_row_u16, s_row_u32, q_col_u16, s_col_u32,
            R, R_pad, D, num_c_atoms, num_r_atoms,
        )
        if _W13_S2_HAS_SR_SEED:
            # Upstream `bb0530a` added a runtime `sr_seed` (+ `SR_COL: constexpr = False`) to the stage-2 kernel;
            # Wave-13 keeps deterministic RTN on the col operand (SR_COL=False), so the seed is unused.
            s2_args = s2_args + (0,)
        s2_kw = {
            "USE_RHT": bool(use_rht),
            "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "num_warps": 4,
        }
        s2_ck = (
            "w13_so_rn_nv4_sl", dev.index, x_sum.dtype, wc.dtype,
            bool(use_rht), use_ptx, bool(need_row), bool(need_col),
            _w13_int_spec_tag(R), _w13_int_spec_tag(R_pad), _w13_int_spec_tag(D),
            _w13_int_spec_tag(num_c_atoms), _w13_int_spec_tag(num_r_atoms),
        )
        _w13_fast_triton_launch(
            _so_nv4m._rmsnorm_nvfp4_single_load_128x128_kernel,
            s2_ck,
            None,
            (num_r_tiles, num_c_tiles),
            s2_args,
            s2_kw,
            dev,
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

    return _g_sm103._exec_add_rmsnorm_nvfp4_2stage(x, residual, weight, eps, has_residual, need_row, use_rht, need_col)


# =============================================================================
# 5. Composable Differentiable Autograd Primitives (MXFP8 TMA + Fast NVFP4 Dispatch)
# =============================================================================

class _W13AddRMSNormMXFP8ReLU2MLPFn(torch.autograd.Function):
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
        D = int(orig_shape[-1])
        M = x_base.numel() // D
        target_dtype = _w13_resolve_cuda_compute_dtype(x_base)
        x_2d = (x_base.to(dtype=target_dtype) if x_base.dtype != target_dtype else x_base).reshape(M, D).contiguous()
        res_2d = (mix_delta.to(dtype=target_dtype) if mix_delta.dtype != target_dtype else mix_delta).reshape(M, D).contiguous()

        x_req = x_base.requires_grad or mix_delta.requires_grad or norm_w.requires_grad
        w1_req = w1.requires_grad
        w2_req = w2.requires_grad
        need_bwd = bool(grad_enabled) and (x_req or w1_req or w2_req)
        empty = _w13_empty_sentinel(x_2d.device, target_dtype)

        with torch.amp.autocast("cuda", enabled=False):
            x_sum_2d, _, rstd, x_row, sx_row, x_col_t, sx_col = _exec_w13_add_rmsnorm_mxfp8(
                x_2d, res_2d, norm_w, float(eps), True, False, bool(need_bwd and w1_req)
            )
            w1_row, sw1_row, w1_col_t, sw1_col = _exec_w13_mxfp8_quant(w1, False, True, bool(need_bwd and x_req))
            h_pad = _g9._mxfp8_scaled_mm_v2(x_row, sx_row, w1_row.t(), sw1_row, output_dtype=target_dtype)
            del x_row, sx_row, w1_row, sw1_row
            h_2d = h_pad[:M] if h_pad.shape[0] != M else h_pad

            a_row, sa_row, a_col_t, sa_col = _exec_w13_mxfp8_relu2_fwd(h_2d, bool(need_bwd and w2_req))
            w2_row, sw2_row, w2_col_t, sw2_col = _exec_w13_mxfp8_quant(w2, False, True, bool(need_bwd and (x_req or w1_req)))
            y_pad = _g9._mxfp8_scaled_mm_v2(a_row, sa_row, w2_row.t(), sw2_row, output_dtype=target_dtype)
            del a_row, sa_row, w2_row, sw2_row
            y_2d = y_pad[:M] if y_pad.shape[0] != M else y_pad

        if need_bwd:
            ctx.save_for_backward(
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
                orig_shape, M, D, target_dtype, x_base.dtype, mix_delta.dtype, w1.dtype, w2.dtype,
                x_req, w1_req, w2_req,
            )
        return x_sum_2d.view(orig_shape), y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, grad_x_sum: torch.Tensor | None, grad_y: torch.Tensor | None):
        (
            x_sum_2d, rstd, norm_w, h_2d,
            x_col_t, sx_col, w1_col_t, sw1_col,
            a_col_t, sa_col, w2_col_t, sw2_col,
        ) = ctx.saved_tensors
        orig_shape, M, D, tdt, x_dt, res_dt, w1_dt, w2_dt, x_req, w1_req, w2_req = ctx.meta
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
                da_2d = da_pad[:M] if da_pad.shape[0] != M else da_pad
                dh_row, sdh_row, dh_col_t, sdh_col = _exec_w13_mxfp8_relu2_bwd(h_2d, da_2d, need_dw1)
                del da_pad, da_2d

                if need_dw1:
                    dw1 = _g9._mxfp8_wgrad_mm_v2(dh_col_t, sdh_col, x_col_t, sx_col, w1_dt)
                del dh_col_t, sdh_col
                if need_dx:
                    dy_norm_pad = _g9._mxfp8_scaled_mm_v2(dh_row, sdh_row, w1_col_t.t(), sw1_col, output_dtype=tdt)
                    del dh_row, sdh_row
                    dy_norm = dy_norm_pad[:M] if dy_norm_pad.shape[0] != M else dy_norm_pad
                    has_dsum = grad_x_sum is not None
                    dsum_2d = (
                        (grad_x_sum.to(dtype=tdt) if grad_x_sum.dtype != tdt else grad_x_sum).reshape(M, D).contiguous()
                        if has_dsum
                        else empty
                    )
                    dx_2d, dnorm_w = _exec_w13_rmsnorm_bwd_multi(
                        x_sum_2d, norm_w, dy_norm, empty, empty, empty, dsum_2d, rstd, False, False, False, has_dsum
                    )
                    dx_out = dx_2d.view(orig_shape)

        gx = dx_out.to(x_dt) if (dx_out is not None and ctx.needs_input_grad[0]) else None
        gr = dx_out.to(res_dt) if (dx_out is not None and ctx.needs_input_grad[1]) else None
        gw = dnorm_w if ctx.needs_input_grad[2] else None
        return gx, gr, gw, dw1, dw2, None, None


class _W13AsymKVMXFP8Fn(torch.autograd.Function):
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
        M = int(x_2d.shape[0])
        has_res = res_2d is not None
        s = max(1, int(stride))
        H_k, W_k = _ceil_div(H, s), _ceil_div(W, s)
        L_kv = int(n_prefix) + int(H) * int(W) + max(0, int(T) - 1) * H_k * W_k
        M_kv = int(B) * L_kv
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_dw_kv = bool(need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_dwq or need_dw_kv)
        empty = _w13_empty_sentinel(x_2d.device, x_2d.dtype)
        can_pack_kv = bool(
            wk.shape == wv.shape and wk.dtype == wv.dtype and (wk.shape[0] % 128 == 0) and (wk.shape[1] % 32 == 0)
        )

        with torch.amp.autocast("cuda", enabled=False):
            x_sum_raw, _, rstd, h_row, sh_row, h_col_t, sh_col = _exec_w13_add_rmsnorm_mxfp8(
                x_2d, res_2d if has_res and res_2d is not None else empty, norm_w,
                float(eps), has_res, False, bool(need_dwq),
            )
            x_eff = x_sum_raw if has_res else x_2d
            hkv_row, shkv_row, hkv_col_t, shkv_col = _g9._gen9_exec_asym_kv_pool_mxfp8(
                x_eff, rstd, norm_w, B, L, n_prefix, T, H, W, s, need_dw_kv
            )

            wq_row, swq_row, wq_col_t, swq_col = _exec_w13_mxfp8_quant(wq, False, True, need_dh)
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
                wk_row, swk_row, wkv_col_t, swkv_col = _exec_w13_mxfp8_quant(wk, False, True, need_dh)
                wv_row, swv_row, wv_col_t, swv_col = _exec_w13_mxfp8_quant(wv, False, True, need_dh)
                k = _g9._mxfp8_scaled_mm_v2(hkv_row, shkv_row, wk_row.t(), swk_row)
                v = _g9._mxfp8_scaled_mm_v2(hkv_row, shkv_row, wv_row.t(), swv_row)
                del hkv_row, shkv_row, wk_row, swk_row, wv_row, swv_row
                if k.shape[0] != M_kv:
                    k = k.narrow(0, 0, M_kv)
                    v = v.narrow(0, 0, M_kv)

        if not has_res:
            ctx.mark_non_differentiable(x_sum_raw)

        if need_bwd:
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
                M, M_kv, B, L, n_prefix, T, H, W, s, has_res, can_pack_kv, int(wk.shape[0]),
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
                dsum_2d = (
                    (grad_x_sum.to(dtype=x_eff.dtype) if grad_x_sum.dtype != x_eff.dtype else grad_x_sum).reshape(M, x_eff.shape[-1]).contiguous()
                    if has_dsum
                    else empty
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
                        dsum_2d, has_q, has_k, has_v, has_dsum,
                        B, L, n_prefix, T, H, W, s,
                    )
                else:
                    dx_tot = dsum_2d if has_dsum else torch.zeros_like(x_eff)
                    dnw_raw = torch.zeros_like(norm_w)
                if need_dx:
                    dx = dx_tot.to(dtype=x_dt) if dx_tot.dtype != x_dt else dx_tot
                if need_dres and has_res:
                    dres = dx_tot.to(dtype=res_dt) if dx_tot.dtype != res_dt else dx_tot
                if need_dnw:
                    dnw = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 15


class _W13SharedQKVMXFP8Fn(torch.autograd.Function):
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
        target_dtype = _w13_resolve_cuda_compute_dtype(x_in)
        x_2d = (x_in.to(dtype=target_dtype) if x_in.dtype != target_dtype else x_in).reshape(M, D).contiguous()
        has_res = res_in is not None
        res_2d = (
            (res_in.to(dtype=target_dtype) if res_in.dtype != target_dtype else res_in).reshape(M, D).contiguous()
            if has_res
            else None
        )
        x_req = x_in.requires_grad or (has_res and res_in.requires_grad) or norm_w.requires_grad
        wq_req = wq.requires_grad
        wk_req = wk.requires_grad
        wv_req = wv.requires_grad
        need_dw_any = wq_req or wk_req or wv_req
        need_bwd = bool(grad_enabled) and (x_req or need_dw_any)
        empty = _w13_empty_sentinel(x_2d.device, target_dtype)

        with torch.amp.autocast("cuda", enabled=False):
            x_sum_2d, y_2d, rstd, h_row, sh_row, h_col_t, sh_col = _exec_w13_add_rmsnorm_mxfp8(
                x_2d, res_2d if has_res and res_2d is not None else empty, norm_w,
                float(eps), has_res, bool(return_y), bool(need_bwd and need_dw_any),
            )
            x_eff = x_sum_2d if has_res else x_2d
            wq_r, swq_r, wq_c, swq_c = _exec_w13_mxfp8_quant(wq, False, True, bool(need_bwd and x_req))
            wk_r, swk_r, wk_c, swk_c = _exec_w13_mxfp8_quant(wk, False, True, bool(need_bwd and x_req))
            wv_r, swv_r, wv_c, swv_c = _exec_w13_mxfp8_quant(wv, False, True, bool(need_bwd and x_req))

            q = _g9._mxfp8_scaled_mm_v2(h_row, sh_row, wq_r.t(), swq_r, output_dtype=target_dtype)
            k = _g9._mxfp8_scaled_mm_v2(h_row, sh_row, wk_r.t(), swk_r, output_dtype=target_dtype)
            v = _g9._mxfp8_scaled_mm_v2(h_row, sh_row, wv_r.t(), swv_r, output_dtype=target_dtype)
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
            ctx.save_for_backward(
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
                orig_shape, M, D, has_res, bool(return_y), target_dtype,
                x_in.dtype, res_in.dtype if has_res and res_in is not None else x_in.dtype,
                norm_w.dtype, wq.dtype, wk.dtype, wv.dtype,
                x_req, wq_req, wk_req, wv_req,
            )

        return (
            x_sum_2d.view(orig_shape) if has_res else x_sum_2d,
            y_2d.view(orig_shape) if return_y else y_2d,
            q.view((*orig_shape[:-1], int(wq.shape[0]))),
            k.view((*orig_shape[:-1], int(wk.shape[0]))),
            v.view((*orig_shape[:-1], int(wv.shape[0]))),
        )

    @staticmethod
    def backward(ctx: Any, gx_sum, gy_opt, gq, gk, gv):
        (
            x_eff, norm_w, rstd, h_col_t, sh_col,
            wq_c, swq_c, wk_c, swk_c, wv_c, swv_c,
        ) = ctx.saved_tensors
        (
            orig_shape, M, D, has_res, return_y, tdt, x_dt, res_dt, nw_dt, wq_dt, wk_dt, wv_dt,
            x_req, wq_req, wk_req, wv_req,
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
                dhs.append((gy_opt.to(dtype=tdt) if gy_opt.dtype != tdt else gy_opt).reshape(M, D).contiguous())

            dx = dres = dnw = None
            if x_req:
                has_dsum = bool(has_res and gx_sum is not None and gx_sum.numel() > 0)
                dsum_2d = (
                    (gx_sum.to(dtype=tdt) if gx_sum.dtype != tdt else gx_sum).reshape(M, D).contiguous()
                    if has_dsum
                    else empty
                )
                if dhs:
                    n_dy = len(dhs)
                    while len(dhs) < 4:
                        dhs.append(empty)
                    dx_2d, dnw_raw = _exec_w13_rmsnorm_bwd_multi(
                        x_eff, norm_w, dhs[0], dhs[1], dhs[2], dhs[3], dsum_2d, rstd,
                        n_dy >= 2, n_dy >= 3, n_dy >= 4, has_dsum,
                    )
                else:
                    dx_2d = dsum_2d if has_dsum else torch.zeros_like(x_eff)
                    dnw_raw = torch.zeros_like(norm_w)
                if ctx.needs_input_grad[0]:
                    dx = dx_2d.view(orig_shape).to(dtype=x_dt) if dx_2d.dtype != x_dt else dx_2d.view(orig_shape)
                if has_res and ctx.needs_input_grad[1]:
                    dres = dx_2d.view(orig_shape).to(dtype=res_dt) if dx_2d.dtype != res_dt else dx_2d.view(orig_shape)
                if ctx.needs_input_grad[2]:
                    dnw = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return dx, dres, dnw, dwq, dwk, dwv, None, None, None


class _W13MXFP8LinearFn(torch.autograd.Function):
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
            w_row, sw_row, w_col_t, sw_col = _exec_w13_mxfp8_quant(w, False, True, bool(need_dx))
            y = _g9._mxfp8_scaled_mm_v2(x_row, sx_row, w_row.t(), sw_row)
            del x_row, sx_row, w_row, sw_row
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)
            y_out = y.view(*orig_shape[:-1], int(w.shape[0]))
            if bias is not None:
                y_out = y_out + bias.to(dtype=y_out.dtype)

        if need_bwd:
            ctx.save_for_backward(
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


class _W13BHLDOutProjMXFP8Fn(torch.autograd.Function):
    """Wave-13 Attention `wo` MXFP8 using zero-copy BLHD -> 48K 4xSM TMA (`2.04x`!)."""

    @staticmethod
    def forward(ctx: Any, attn_bhld: torch.Tensor, wo: torch.Tensor, need_dx: bool, need_dw: bool) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        B, H, L, D = [int(v) for v in attn_bhld.shape]
        M = B * L
        need_bwd = bool(need_dx or need_dw)
        empty = _w13_empty_sentinel(attn_bhld.device, attn_bhld.dtype)

        with torch.amp.autocast("cuda", enabled=False):
            a_row, sa_row, a_col_t, sa_col = _exec_w13_mxfp8_bhld_to_blc(attn_bhld, bool(need_dw))
            w_row, sw_row, w_col_t, sw_col = _exec_w13_mxfp8_quant(wo, False, True, bool(need_dx))
            y = _g9._mxfp8_scaled_mm_v2(a_row, sa_row, w_row.t(), sw_row)
            del a_row, sa_row, w_row, sw_row
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)
            y_blc = y.view(B, L, int(wo.shape[0]))

        if need_bwd:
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


class _W13FastNVFP4MLPFn(torch.autograd.Function):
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
        D = int(orig_shape[-1])
        M = x_base.numel() // D
        target_dtype = _w13_resolve_cuda_compute_dtype(x_base)
        x_2d = (x_base.to(dtype=target_dtype) if x_base.dtype != target_dtype else x_base).reshape(M, D).contiguous()
        res_2d = (mix_delta.to(dtype=target_dtype) if mix_delta.dtype != target_dtype else mix_delta).reshape(M, D).contiguous()

        x_req = x_base.requires_grad or mix_delta.requires_grad or norm_w.requires_grad
        w1_req = w1.requires_grad
        w2_req = w2.requires_grad
        need_bwd = bool(grad_enabled) and (x_req or w1_req or w2_req)
        save_h = bool(need_bwd and (x_req or w1_req))
        use_ring = amax_ring is not None and amax_ring.numel() >= _so_nv4m.NVFP4_RING_NUM_SITES * _so_nv4m.NVFP4_RING_SLOTS
        force_exact = not need_bwd
        empty = _w13_empty_sentinel(x_2d.device, target_dtype)
        # #962-3c: checkpoint recompute replays the original fwd's cold-exact choice per site (computed BEFORE any
        # quant call, since the cold exact path seeds the ring).
        ck_exact = _w13_ckpt_exact_site_mask(
            amax_ring, (_so_nv4m.SITE_W1, _so_nv4m.SITE_A, _so_nv4m.SITE_W2), use_ring and (not force_exact)
        )
        fx_w1 = force_exact or bool((ck_exact >> _so_nv4m.SITE_W1) & 1)
        fx_a = force_exact or bool((ck_exact >> _so_nv4m.SITE_A) & 1)
        fx_w2 = force_exact or bool((ck_exact >> _so_nv4m.SITE_W2) & 1)

        with torch.amp.autocast("cuda", enabled=False):
            if use_ring and (not force_exact) and (not _so_nv4m._is_checkpoint_recomputing()):
                _g_sm103._exec_nvfp4_rotate_ring(amax_ring)  # type: ignore[arg-type]

            x_sum_2d, rstd, x_row, sx_row, x_col_t, sx_col, sx_gr, sx_gc = _w13_exec_add_rmsnorm_nvfp4_2stage_fast(
                x_2d, res_2d, norm_w, float(eps), True, True, bool(use_rht), bool(need_bwd and w1_req),
                use_gluon_v2=bool(use_gluon_v2),
            )
            ring_arg = amax_ring if use_ring else _w13_empty_sentinel(x_2d.device, torch.int32)
            if use_ring:
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _w13_exec_nvfp4_quant_delayed_fast(
                    w1, empty, amax_ring, _so_nv4m.SITE_W1, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_W1],
                    0, bool(use_rht), False, False, 0, True, bool(need_bwd and x_req), fx_w1,
                    use_gluon_v2=bool(use_gluon_v2),
                )
            else:
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _so_nv4m._nvfp4_quant_dual_v1(
                    w1, empty, 0, bool(use_rht), False, 0, True, bool(need_bwd and x_req)
                )

            h_pad = _g_sm103._nvfp4_scaled_mm_fast(x_row, sx_row, sx_gr, w1_row.t(), sw1_row, sw1_g, output_dtype=target_dtype)
            del x_row, sx_row, sx_gr, w1_row, sw1_row
            h_2d = h_pad[:M] if h_pad.shape[0] != M else h_pad

            if use_opt2_fp8_hpos:
                a_row, sa_row, a_col_t, sa_col, sa_g, h_saved, s_hpos = _w13_exec_opt2_relu2_fwd_tmastore(
                    h_2d, ring_arg, _so_nv4m.SITE_A, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_A],
                    float(headroom_hpos), bool(use_rht), True, bool(need_bwd and w2_req),
                    save_h, fx_a or (not use_ring),
                )
                del h_pad, h_2d
            else:
                if use_ring:
                    a_row, sa_row, a_col_t, sa_col, sa_g = _w13_exec_nvfp4_quant_delayed_fast(
                        h_2d, empty, amax_ring, _so_nv4m.SITE_A, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_A],
                        1, bool(use_rht), False, False, 0, True, bool(need_bwd and w2_req), fx_a,
                        use_gluon_v2=bool(use_gluon_v2),
                    )
                else:
                    a_row, sa_row, a_col_t, sa_col, sa_g = _so_nv4m._nvfp4_quant_dual_v1(
                        h_2d, empty, 1, bool(use_rht), False, 0, True, bool(need_bwd and w2_req)
                    )
                h_saved = h_2d if save_h else empty
                s_hpos = _w13_empty_sentinel(x_2d.device, torch.float32)

            if use_ring:
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _w13_exec_nvfp4_quant_delayed_fast(
                    w2, empty, amax_ring, _so_nv4m.SITE_W2, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_W2],
                    0, bool(use_rht), False, False, 0, True, bool(need_bwd and (x_req or w1_req)), fx_w2,
                    use_gluon_v2=bool(use_gluon_v2),
                )
            else:
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _so_nv4m._nvfp4_quant_dual_v1(
                    w2, empty, 0, bool(use_rht), False, 0, True, bool(need_bwd and (x_req or w1_req))
                )

            y_pad = _g_sm103._nvfp4_scaled_mm_fast(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g, output_dtype=target_dtype)
            del a_row, sa_row, w2_row, sw2_row
            y_2d = y_pad[:M] if y_pad.shape[0] != M else y_pad

        if need_bwd:
            ctx.save_for_backward(
                x_sum_2d, rstd, norm_w, h_saved, s_hpos,
                x_col_t, sx_col, sx_gc,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
            )
            ctx.amax_ring = amax_ring if use_ring else None
            ctx.meta = (
                orig_shape, M, D, use_ring, bool(use_rht), bool(use_bwd_sr),
                bool(use_gluon_v2), bool(use_opt2_fp8_hpos),
                target_dtype, x_base.dtype, mix_delta.dtype, w1.dtype, w2.dtype,
                x_req, w1_req, w2_req,
            )

        return x_sum_2d.view(orig_shape), y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, grad_x_sum: torch.Tensor | None, grad_y: torch.Tensor | None):
        (
            x_sum_2d, rstd, norm_w, h_saved, s_hpos,
            x_col_t, sx_col, sx_gc,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
        ) = ctx.saved_tensors
        ring_or_none = ctx.amax_ring
        (
            orig_shape, M, D, use_ring, use_rht, use_bwd_sr, use_gluon_v2, use_opt2_fp8_hpos,
            tdt, x_dt, res_dt, w1_dt, w2_dt, x_req, w1_req, w2_req,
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

        with torch.amp.autocast("cuda", enabled=False):
            if use_ring:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _w13_exec_nvfp4_quant_delayed_fast(
                    dy_2d, empty, ring_or_none, _so_nv4m.SITE_DY, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_DY],
                    0, use_rht, use_bwd_sr, True, 0, bool(need_dx or need_dw1), need_dw2, False,
                    use_gluon_v2=use_gluon_v2,
                )
            else:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _so_nv4m._nvfp4_quant_dual_auto_sr_v1(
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
                da_2d = da_pad[:M] if da_pad.shape[0] != M else da_pad

                ring_arg = ring_or_none if use_ring else _w13_empty_sentinel(x_sum_2d.device, torch.int32)
                if use_opt2_fp8_hpos:
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _w13_exec_opt2_dh_bwd_tmastore(
                        h_saved, s_hpos, da_2d, ring_arg,
                        _so_nv4m.SITE_DH, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_DH],
                        use_rht, use_bwd_sr, True, 0, need_dx, need_dw1, not use_ring,
                    )
                elif use_ring:
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _w13_exec_nvfp4_quant_delayed_fast(
                        h_saved, da_2d, ring_or_none,
                        _so_nv4m.SITE_DH, _so_nv4m.DEFAULT_SITE_HEADROOMS[_so_nv4m.SITE_DH],
                        2, use_rht, use_bwd_sr, True, 0, need_dx, need_dw1, False,
                        use_gluon_v2=use_gluon_v2,
                    )
                else:
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _so_nv4m._nvfp4_quant_dual_auto_sr_v1(
                        h_saved, da_2d, 2, use_rht, use_bwd_sr, need_dx, need_dw1
                    )
                del da_pad, da_2d

                if need_dw1:
                    dw1 = _g_sm103._nvfp4_wgrad_scaled_mm_fast(dh_col_t, sdh_col, sdh_g, x_col_t.t(), sx_col, sx_gc, w1_dt)
                del dh_col_t, sdh_col
                if need_dx:
                    dy_norm_pad = _g_sm103._nvfp4_scaled_mm_fast(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g, output_dtype=tdt)
                    del dh_row, sdh_row
                    dy_norm = dy_norm_pad[:M] if dy_norm_pad.shape[0] != M else dy_norm_pad
                    has_dsum = grad_x_sum is not None
                    dsum_2d = (
                        (grad_x_sum.to(dtype=tdt) if grad_x_sum.dtype != tdt else grad_x_sum).reshape(M, D).contiguous()
                        if has_dsum
                        else empty
                    )
                    dx_2d, dnorm_w = _exec_w13_rmsnorm_bwd_multi(
                        x_sum_2d, norm_w, dy_norm, empty, empty, empty, dsum_2d, rstd, False, False, False, has_dsum
                    )
                    dx_out = dx_2d.view(orig_shape)

        gx = dx_out.to(x_dt) if (dx_out is not None and ctx.needs_input_grad[0]) else None
        gr = dx_out.to(res_dt) if (dx_out is not None and ctx.needs_input_grad[1]) else None
        gw = dnorm_w if ctx.needs_input_grad[2] else None
        return gx, gr, gw, dw1, dw2, None, None, None, None, None, None, None, None


class _W13FastSharedQKVNVFP4Fn(torch.autograd.Function):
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
        target_dtype = _w13_resolve_cuda_compute_dtype(x_in)
        x_2d = (x_in.to(dtype=target_dtype) if x_in.dtype != target_dtype else x_in).reshape(M, D).contiguous()
        has_res = res_in is not None
        res_2d = (
            (res_in.to(dtype=target_dtype) if res_in.dtype != target_dtype else res_in).reshape(M, D).contiguous()
            if has_res
            else x_2d
        )
        need_dh = bool(grad_enabled) and any(t is not None and t.requires_grad for t in (x_in, res_in, norm_w))
        need_any_dw = bool(grad_enabled) and any(t.requires_grad for t in (wq, wk, wv))
        need_bwd = need_dh or need_any_dw
        use_ring = (
            bool(use_delayed_amax)
            and amax_ring is not None
            and amax_ring.numel() >= _so_nv4q.NVFP4_QKV_RING_NUM_SITES * _so_nv4m.NVFP4_RING_SLOTS
        )
        force_exact = not need_bwd
        empty = _w13_empty_sentinel(x_2d.device, target_dtype)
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

        with torch.amp.autocast("cuda", enabled=False):
            if use_ring and (not force_exact) and (not _so_nv4m._is_checkpoint_recomputing()):
                _g_sm103._exec_nvfp4_rotate_ring(amax_ring)  # type: ignore[arg-type]

            x_sum_opt, y_2d, rstd, h_row, sh_row, h_col_t, sh_col, sh_gr, sh_gc = _so_nv4q._exec_rmsnorm_nvfp4_quant(
                x_2d, res_2d, norm_w, float(eps), has_res, bool(return_y), bool(use_rht), True, need_any_dw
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
                and _so_nv4m._is_ring_site_seeded(amax_ring, _so_nv4q.QKV_SITE_WQKV)  # type: ignore[arg-type]
            )
            seed_wqkv_on_bwd = False

            if packed_w:
                if use_gluon_v2:
                    wqkv_r, swqkv_r, wqkv_c, swqkv_c, swqkv_g = _g_sm103._exec_gluon_nvfp4_batched3_delayed(
                        wq, wk, wv, amax_ring, _so_nv4q.QKV_SITE_WQKV,  # type: ignore[arg-type]
                        _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WQKV],
                        0, bool(use_rht), False, False, 0, True, need_dh, False,
                    )
                else:
                    wqkv_r, swqkv_r, wqkv_c, swqkv_c, swqkv_g = _so_nv4q._exec_nvfp4_batched3_delayed(
                        wq, wk, wv, amax_ring, _so_nv4q.QKV_SITE_WQKV,  # type: ignore[arg-type]
                        _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WQKV],
                        0, bool(use_rht), False, False, 0, True, need_dh,
                    )
                if use_packed_fwd:
                    N_out = int(wq.shape[0])
                    w_cat = wqkv_r.view(3 * N_out, wqkv_r.shape[2])
                    sw_cat = swqkv_r.view(3 * swqkv_r.shape[1], swqkv_r.shape[2])
                    qkv_pad = _g_sm103._nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, w_cat.t(), sw_cat, swqkv_g, output_dtype=target_dtype)
                    qkv_m = qkv_pad.narrow(0, 0, M) if qkv_pad.shape[0] != M else qkv_pad
                    q_2d, k_2d, v_2d = _g_sm103._gluon_split3_2d(qkv_m)
                else:
                    q_pad = _g_sm103._nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wqkv_r[0].t(), swqkv_r[0], swqkv_g, output_dtype=target_dtype)
                    k_pad = _g_sm103._nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wqkv_r[1].t(), swqkv_r[1], swqkv_g, output_dtype=target_dtype)
                    v_pad = _g_sm103._nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wqkv_r[2].t(), swqkv_r[2], swqkv_g, output_dtype=target_dtype)
                    q_2d = q_pad.narrow(0, 0, M) if q_pad.shape[0] != M else q_pad
                    k_2d = k_pad.narrow(0, 0, M) if k_pad.shape[0] != M else k_pad
                    v_2d = v_pad.narrow(0, 0, M) if v_pad.shape[0] != M else v_pad
                q_out = q_2d.view(*orig_shape[:-1], int(wq.shape[0]))
                k_out = k_2d.view(*orig_shape[:-1], int(wk.shape[0]))
                v_out = v_2d.view(*orig_shape[:-1], int(wv.shape[0]))
                if need_bwd:
                    ctx.save_for_backward(
                        x_sum_2d, rstd, norm_w, h_col_t, sh_col, sh_gc,
                        wqkv_c, swqkv_c, swqkv_g,
                    )
                    ctx.amax_ring = amax_ring
            else:
                if use_ring:
                    wq_r, swq_r, wq_c, swq_c, swq_g = _w13_exec_nvfp4_quant_delayed_fast(
                        wq, empty, amax_ring, _so_nv4q.QKV_SITE_WQ, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WQ],  # type: ignore[arg-type]
                        0, bool(use_rht), False, False, 0, True, need_dh, fx_wq, use_gluon_v2=bool(use_gluon_v2),
                    )
                    wk_r, swk_r, wk_c, swk_c, swk_g = _w13_exec_nvfp4_quant_delayed_fast(
                        wk, empty, amax_ring, _so_nv4q.QKV_SITE_WK, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WK],  # type: ignore[arg-type]
                        0, bool(use_rht), False, False, 0, True, need_dh, fx_wk, use_gluon_v2=bool(use_gluon_v2),
                    )
                    wv_r, swv_r, wv_c, swv_c, swv_g = _w13_exec_nvfp4_quant_delayed_fast(
                        wv, empty, amax_ring, _so_nv4q.QKV_SITE_WV, _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_WV],  # type: ignore[arg-type]
                        0, bool(use_rht), False, False, 0, True, need_dh, fx_wv, use_gluon_v2=bool(use_gluon_v2),
                    )
                    if (
                        (not force_exact)
                        and same_qkv
                        and (not _w13_is_capturing(x_2d))
                        and (not torch.compiler.is_compiling())
                    ):
                        seed_wqkv_on_bwd = True
                else:
                    wq_r, swq_r, wq_c, swq_c, swq_g = _so_nv4m._nvfp4_quant_dual_v1(wq, empty, 0, bool(use_rht), False, 0, True, need_dh)
                    wk_r, swk_r, wk_c, swk_c, swk_g = _so_nv4m._nvfp4_quant_dual_v1(wk, empty, 0, bool(use_rht), False, 0, True, need_dh)
                    wv_r, swv_r, wv_c, swv_c, swv_g = _so_nv4m._nvfp4_quant_dual_v1(wv, empty, 0, bool(use_rht), False, 0, True, need_dh)
                q_pad = _g_sm103._nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wq_r.t(), swq_r, swq_g, output_dtype=target_dtype)
                k_pad = _g_sm103._nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wk_r.t(), swk_r, swk_g, output_dtype=target_dtype)
                v_pad = _g_sm103._nvfp4_scaled_mm_fast(h_row, sh_row, sh_gr, wv_r.t(), swv_r, swv_g, output_dtype=target_dtype)
                q_out = (q_pad[:M] if q_pad.shape[0] != M else q_pad).view(*orig_shape[:-1], int(wq.shape[0]))
                k_out = (k_pad[:M] if k_pad.shape[0] != M else k_pad).view(*orig_shape[:-1], int(wk.shape[0]))
                v_out = (v_pad[:M] if v_pad.shape[0] != M else v_pad).view(*orig_shape[:-1], int(wv.shape[0]))
                if need_bwd:
                    ctx.save_for_backward(
                        x_sum_2d, rstd, norm_w, h_col_t, sh_col, sh_gc,
                        wq_c, swq_c, swq_g, wk_c, swk_c, swk_g, wv_c, swv_c, swv_g,
                    )
                    ctx.amax_ring = amax_ring if use_ring else None

        if need_bwd:
            ctx.meta = (
                orig_shape, M, D, has_res, bool(return_y), use_ring, packed_w, seed_wqkv_on_bwd,
                bool(use_rht), bool(use_bwd_sr), bool(use_gluon_v2), target_dtype,
                x_in.dtype, res_in.dtype if has_res and res_in is not None else x_in.dtype,
                wq.dtype, wk.dtype, wv.dtype, int(wq.shape[0]),
            )

        x_sum_ret = x_sum_2d.view(orig_shape) if has_res else _w13_empty_sentinel(x_2d.device, target_dtype)
        y_ret = y_2d.view(orig_shape) if return_y else _w13_empty_sentinel(x_2d.device, target_dtype)
        if not return_y:
            ctx.mark_non_differentiable(y_ret)
        if not has_res:
            ctx.mark_non_differentiable(x_sum_ret)
        return x_sum_ret, y_ret, q_out, k_out, v_out

    @staticmethod
    def backward(ctx: Any, gx_sum, gy_opt, gq, gk, gv):
        (
            orig_shape, M, D, has_res, return_y, use_ring, packed_w, seed_wqkv_on_bwd,
            use_rht, use_bwd_sr, use_gluon_v2, tdt,
            x_dt, res_dt, wq_dt, wk_dt, wv_dt, Dq,
        ) = ctx.meta
        saved = ctx.saved_tensors
        empty = _w13_empty_sentinel(saved[0].device, tdt)
        need_dx = any(ctx.needs_input_grad[:3])
        ring = ctx.amax_ring

        with torch.amp.autocast("cuda", enabled=False):
            use_packed3_dg = (
                packed_w
                and use_ring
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
                dqkv_r, sdqkv_r, dqkv_c, sdqkv_c, sdqkv_g = _w13_exec_nvfp4_batched3_tmastore(
                    dq_2d, dk_2d, dv_2d, ring, _so_nv4q.QKV_SITE_DQKV,
                    _so_nv4q.DEFAULT_QKV_HEADROOMS[_so_nv4q.QKV_SITE_DQKV],
                    1, use_rht, use_bwd_sr, True, 0, need_dx, need_dw, False,
                    use_gluon_v2=use_gluon_v2,
                )
                dwq = dwk = dwv = None
                if need_dw:
                    dwqkv = _g_sm103._nvfp4_wgrad_scaled_mm_fast(dqkv_c, sdqkv_c, sdqkv_g, h_col_t.t(), sh_col, sh_gc, wq_dt)
                    dwq = dwqkv[:Dq].contiguous() if ctx.needs_input_grad[3] else None
                    dwk = dwqkv[Dq : 2 * Dq].contiguous().to(wk_dt) if ctx.needs_input_grad[4] else None
                    dwv = dwqkv[2 * Dq :].contiguous().to(wv_dt) if ctx.needs_input_grad[5] else None
                dx_out = dnorm_w = None
                if need_dx:
                    dh_pad = _g_sm103._nvfp4_scaled_mm_fast(dqkv_r, sdqkv_r, sdqkv_g, wqkv_c.t(), swqkv_c, swqkv_g, output_dtype=tdt)
                    dh = dh_pad[:M] if dh_pad.shape[0] != M else dh_pad
                    has_y = return_y and gy_opt is not None and gy_opt.numel() > 0
                    dy_opt_2d = (gy_opt.to(dtype=tdt) if gy_opt.dtype != tdt else gy_opt).reshape(M, D).contiguous() if has_y else empty
                    has_dsum = gx_sum is not None
                    dsum_2d = (gx_sum.to(dtype=tdt) if gx_sum.dtype != tdt else gx_sum).reshape(M, D).contiguous() if has_dsum else empty
                    dx_2d, dnorm_w = _exec_w13_rmsnorm_bwd_multi(
                        x_sum_2d, norm_w, dh, dy_opt_2d if has_y else empty, empty, empty, dsum_2d, rstd,
                        has_y, False, False, has_dsum,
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
                        wq_c = wqkv_c[:, 0:n_half].contiguous()
                        wk_c = wqkv_c[:, n_half : 2 * n_half].contiguous()
                        wv_c = wqkv_c[:, 2 * n_half : 3 * n_half].contiguous()
                        swq_c = sw_5d[:, 0].contiguous().view(num_c_t * 128, nr_a * 4).view(torch.float8_e4m3fn)
                        swk_c = sw_5d[:, 1].contiguous().view(num_c_t * 128, nr_a * 4).view(torch.float8_e4m3fn)
                        swv_c = sw_5d[:, 2].contiguous().view(num_c_t * 128, nr_a * 4).view(torch.float8_e4m3fn)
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
                            g_2d, empty, ring, site_d, _so_nv4q.DEFAULT_QKV_HEADROOMS[site_d],
                            0, use_rht, use_bwd_sr, True, 0, need_dx, need_w_i, False,
                            use_gluon_v2=use_gluon_v2,
                        )
                    else:
                        gr, sgr, gc, sgc, sgg = _so_nv4m._nvfp4_quant_dual_auto_sr_v1(
                            g_2d, empty, 0, use_rht, use_bwd_sr, need_dx, need_w_i
                        )
                    dws.append(
                        _g_sm103._nvfp4_wgrad_scaled_mm_fast(gc, sgc, sgg, h_col_t.t(), sh_col, sh_gc, w_dt) if need_w_i else None
                    )
                    if need_dx:
                        dh_p = _g_sm103._nvfp4_scaled_mm_fast(gr, sgr, sgg, wc_i.t(), swc_i, swg_i, output_dtype=tdt)
                        dhs.append(dh_p[:M] if dh_p.shape[0] != M else dh_p)
                dwq, dwk, dwv = dws
                if return_y and gy_opt is not None and gy_opt.numel() > 0:
                    dhs.append((gy_opt.to(dtype=tdt) if gy_opt.dtype != tdt else gy_opt).reshape(M, D).contiguous())
                dx_out = dnorm_w = None
                if need_dx:
                    has_dsum = gx_sum is not None
                    dsum_2d = (gx_sum.to(dtype=tdt) if gx_sum.dtype != tdt else gx_sum).reshape(M, D).contiguous() if has_dsum else empty
                    if len(dhs) == 0:
                        dx_out = dsum_2d.view(orig_shape) if has_dsum else None
                    else:
                        n_dy = min(len(dhs), 4)
                        while len(dhs) < 4:
                            dhs.append(empty)
                        dx_2d, dnorm_w = _exec_w13_rmsnorm_bwd_multi(
                            x_sum_2d, norm_w, dhs[0], dhs[1], dhs[2], dhs[3], dsum_2d, rstd,
                            n_dy >= 2, n_dy >= 3, n_dy >= 4, has_dsum,
                        )
                        dx_out = dx_2d.view(orig_shape)

                if (
                    use_ring
                    and ring is not None
                    and gq is not None
                    and gk is not None
                    and gv is not None
                    and (Dq % 128 == 0)
                    and (not _so_nv4m._is_ring_site_seeded(ring, _so_nv4q.QKV_SITE_DQKV))
                    and all(
                        _so_nv4m._is_ring_site_seeded(ring, s_d)
                        for s_d in (_so_nv4q.QKV_SITE_DQ, _so_nv4q.QKV_SITE_DK, _so_nv4q.QKV_SITE_DV)
                    )
                    and (not _w13_is_capturing(ring))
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

            if (
                seed_wqkv_on_bwd
                and use_ring
                and ring is not None
                and (not _so_nv4m._is_ring_site_seeded(ring, _so_nv4q.QKV_SITE_WQKV))
                and (not _w13_is_capturing(ring))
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

        gx = dx_out.to(x_dt) if (dx_out is not None and ctx.needs_input_grad[0]) else None
        gr = dx_out.to(res_dt) if (dx_out is not None and has_res and ctx.needs_input_grad[1]) else None
        gw = dnorm_w if ctx.needs_input_grad[2] else None
        return gx, gr, gw, dwq, dwk, dwv, None, None, None, None, None, None, None, None, None


class _W13FastNVFP4LinearFn(torch.autograd.Function):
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
        target_dtype = _w13_resolve_cuda_compute_dtype(x)
        x_2d = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).reshape(M, K).contiguous()
        x_req = x.requires_grad
        w_req = weight.requires_grad
        need_bwd = bool(grad_enabled) and (x_req or w_req)
        use_ring = bool(use_delayed_amax) and amax_ring is not None and amax_ring.numel() >= _so_nv4m.NVFP4_RING_SLOTS
        force_exact = not need_bwd
        empty = _w13_empty_sentinel(x_2d.device, target_dtype)
        # #962-3c: replay the original fwd's per-site cold-exact choice in checkpoint recompute.
        ck_exact = _w13_ckpt_exact_site_mask(amax_ring, (int(site_x), int(site_w)), use_ring and (not force_exact))
        fx_x = force_exact or bool((ck_exact >> int(site_x)) & 1)
        fx_w = force_exact or bool((ck_exact >> int(site_w)) & 1)

        with torch.amp.autocast("cuda", enabled=False):
            if use_ring and rotate_ring and (not force_exact) and (not _so_nv4m._is_checkpoint_recomputing()):
                _g_sm103._exec_nvfp4_rotate_ring(amax_ring)  # type: ignore[arg-type]

            hr_x = _so_nv4q.DEFAULT_QKV_HEADROOMS[int(site_x)] if int(site_x) < len(_so_nv4q.DEFAULT_QKV_HEADROOMS) else 1.5
            hr_w = _so_nv4q.DEFAULT_QKV_HEADROOMS[int(site_w)] if int(site_w) < len(_so_nv4q.DEFAULT_QKV_HEADROOMS) else 1.25
            if use_ring:
                xr, sxr, xc, sxc, sxg = _w13_exec_nvfp4_quant_delayed_fast(
                    x_2d, empty, amax_ring, int(site_x), hr_x, 0, bool(use_rht), False, False, 0,
                    True, bool(need_bwd and w_req), fx_x, use_gluon_v2=bool(use_gluon_v2),
                )
                wr, swr, wc, swc, swg = _w13_exec_nvfp4_quant_delayed_fast(
                    weight, empty, amax_ring, int(site_w), hr_w, 0, bool(use_rht), False, False, 0,
                    True, bool(need_bwd and x_req), fx_w, use_gluon_v2=bool(use_gluon_v2),
                )
            else:
                xr, sxr, xc, sxc, sxg = _so_nv4m._nvfp4_quant_dual_v1(x_2d, empty, 0, bool(use_rht), False, 0, True, bool(need_bwd and w_req))
                wr, swr, wc, swc, swg = _so_nv4m._nvfp4_quant_dual_v1(weight, empty, 0, bool(use_rht), False, 0, True, bool(need_bwd and x_req))

            y_pad = _g_sm103._nvfp4_scaled_mm_fast(xr, sxr, sxg, wr.t(), swr, swg, output_dtype=target_dtype)
            del xr, sxr, wr, swr
            y_2d = y_pad[:M] if y_pad.shape[0] != M else y_pad

        if need_bwd:
            ctx.save_for_backward(
                xc if w_req else empty, sxc if w_req else empty, sxg if w_req else empty,
                wc if x_req else empty, swc if x_req else empty, swg if x_req else empty,
            )
            ctx.amax_ring = amax_ring if use_ring else None
            ctx.meta = (
                orig_shape, M, N, use_ring, int(site_dy), bool(use_rht), bool(use_bwd_sr),
                bool(use_gluon_v2), target_dtype, x.dtype, weight.dtype, x_req, w_req,
            )
        return y_2d.view(*orig_shape[:-1], N)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        if grad_out is None:
            return (None,) * 12
        xc, sxc, sxg, wc, swc, swg = ctx.saved_tensors
        ring = ctx.amax_ring
        orig_shape, M, N, use_ring, site_dy, use_rht, use_bwd_sr, use_gluon_v2, tdt, x_dt, w_dt, x_req, w_req = ctx.meta
        empty = _w13_empty_sentinel(grad_out.device, tdt)
        dy_2d = (grad_out.to(dtype=tdt) if grad_out.dtype != tdt else grad_out).reshape(M, N).contiguous()
        need_dx = bool(ctx.needs_input_grad[0]) and x_req
        need_dw = bool(ctx.needs_input_grad[1]) and w_req
        hr_dy = _so_nv4q.DEFAULT_QKV_HEADROOMS[site_dy] if site_dy < len(_so_nv4q.DEFAULT_QKV_HEADROOMS) else 2.5

        with torch.amp.autocast("cuda", enabled=False):
            if use_ring:
                dyr, sdyr, dyc, sdyc, sdyg = _w13_exec_nvfp4_quant_delayed_fast(
                    dy_2d, empty, ring, site_dy, hr_dy, 0, use_rht, use_bwd_sr, True, 0, need_dx, need_dw, False,
                    use_gluon_v2=use_gluon_v2,
                )
            else:
                dyr, sdyr, dyc, sdyc, sdyg = _so_nv4m._nvfp4_quant_dual_auto_sr_v1(
                    dy_2d, empty, 0, use_rht, use_bwd_sr, need_dx, need_dw
                )
            dx = None
            if need_dx:
                dx_pad = _g_sm103._nvfp4_scaled_mm_fast(dyr, sdyr, sdyg, wc.t(), swc, swg, output_dtype=tdt)
                dx = (dx_pad[:M] if dx_pad.shape[0] != M else dx_pad).view(orig_shape).to(dtype=x_dt)
            dw = _g_sm103._nvfp4_wgrad_scaled_mm_fast(dyc, sdyc, sdyg, xc.t(), sxc, sxg, w_dt) if need_dw else None
        return dx, dw, None, None, None, None, None, None, None, None, None, None


# =============================================================================
# 6. Composable Opt-In Patcher (`patch / unpatch / set_enabled`)
# =============================================================================

def _w13_block_can_use_nvfp4_qkv(blk: VOSHybridBlock, x_ref: torch.Tensor, M: int, *, require_qkv: bool) -> bool:
    skip_kinds = getattr(blk, "_gen9_nvfp4_qkv_skip_kinds", ())
    if skip_kinds and getattr(blk, "kind", "") in skip_kinds:
        return False
    return _so_nv4q.can_use_nvfp4_qkv(blk, x_ref, M, require_qkv=require_qkv)


def _w13_apply_norm2_mlp_pair(
    self: VOSHybridBlock,
    x_base: torch.Tensor,
    mix_delta: torch.Tensor,
    dp: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from second_opt.vos.models import _drop_path

    if getattr(self, "_w13_mxfp8_enabled", True) and is_wave13_mxfp8_sm103_available(x_base.device if x_base.is_cuda else None):
        # Path A: NVFP4 MLP (blocks[0..6]) -> Pillar 4 persistent RMSNorm Bwd + C-cached dispatch
        # Composes seamlessly with pure-lossless `second_opt`, `79a303c` Gluon v2, AND `e4f7ebb` Option-2!
        if _so_nv4m.can_use_fused_add_rmsnorm_nvfp4_mlp(self.norm2, self.mlp, x_base):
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

    return getattr(self, "_orig_w13_apply_norm2_mlp_pair")(x_base, mix_delta, dp)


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
    if (
        getattr(self, "_w13_mxfp8_enabled", True)
        and not (self.kind == "A" and salience_map is not None and getattr(self, "_fa_accepts_salience", False))
        and is_wave13_mxfp8_sm103_available(x_base.device if x_base.is_cuda else None)
    ):
        M = int(x_base.numel() // max(int(x_base.shape[-1]), 1))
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
            x_3d = x_base if x_base.ndim == 3 else x_base.reshape(B, L, D)
            if not _w13_block_can_use_nvfp4_qkv(self, x_3d, M, require_qkv=True):
                self._nvfp4_qkv_ring_rotated_this_step = False
                r_3d = (
                    (pending_res if pending_res.ndim == 3 else pending_res.reshape(B, L, D))
                    if pending_res is not None
                    else None
                )
                asym_stride = int(getattr(self.mixer, "asym_kv_stride", 2))
                T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
                s = max(1, asym_stride)
                L_kv = int(n_prefix_tokens) + H * W + max(0, T - 1) * _ceil_div(H, s) * _ceil_div(W, s)
                tdt = _w13_resolve_cuda_compute_dtype(x_3d)
                x_2d = (x_3d.to(dtype=tdt) if x_3d.dtype != tdt else x_3d).reshape(B * L, D).contiguous()
                res_2d = (
                    (r_3d.to(dtype=tdt) if r_3d.dtype != tdt else r_3d).reshape(B * L, D).contiguous()
                    if r_3d is not None
                    else None
                )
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
                self._nvfp4_qkv_ring_rotated_this_step = bool(use_delayed and ring is not None)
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
    return getattr(self, "_orig_w13_run_norm1_qkv_pending")(
        x_base, pending_res, thw=thw, n_prefix_tokens=n_prefix_tokens, return_y=return_y, attn_mask=attn_mask,
        **extra_kw,
    )


def _w13_make_q1_wo_fn(self: VOSHybridBlock, x_ref: torch.Tensor, M: int) -> Any:
    if not _w13_block_can_use_nvfp4_qkv(self, x_ref, M, require_qkv=False):
        return None
    if getattr(self, "_w13_mxfp8_enabled", True) and is_wave13_mxfp8_sm103_available(x_ref.device if x_ref.is_cuda else None):
        wo = getattr(self.mixer, "wo", None)
        if wo is not None and wo.bias is None:
            use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
            ring = getattr(self, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
            use_rht = bool(getattr(self, "_nvfp4_qkv_use_rht", True))
            use_sr = bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True))
            use_gluon_v2 = bool(
                getattr(self, "_gluon_sm103_blk_patched", False)
                and getattr(self, "_gluon_nvfp4_enabled", True)
            )
            rotate_here = bool(use_delayed and ring is not None and not getattr(self, "_nvfp4_qkv_ring_rotated_this_step", False))
            self._nvfp4_qkv_ring_rotated_this_step = True

            def _wo_fn(y_in: torch.Tensor) -> torch.Tensor:
                return _W13FastNVFP4LinearFn.apply(
                    y_in, wo.weight, ring,
                    _so_nv4q.QKV_SITE_O_IN, _so_nv4q.QKV_SITE_WO, _so_nv4q.QKV_SITE_DO,
                    use_rht, use_sr, use_delayed, rotate_here, use_gluon_v2, bool(torch.is_grad_enabled()),
                )

            return _wo_fn
    return getattr(self, "_orig_w13_make_q1_wo_fn")(x_ref, M)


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
    M = B * L
    if (
        getattr(self, "_w13_mxfp8_enabled", True)
        and is_wave13_mxfp8_sm103_available(attn_out.device if attn_out.is_cuda else None)
        and hasattr(self, "_can_use_fused_wo_mxfp8")
        and self._can_use_fused_wo_mxfp8(attn_out, M)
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
    return getattr(self, "_orig_w13_fa3d_run_out_proj")(attn_out, B, L, bhld_wo_fn=bhld_wo_fn)


def _w13_fp8_linear_forward(self: FP8Linear, x: torch.Tensor) -> torch.Tensor:
    M = x.numel() // max(int(x.shape[-1]), 1)
    if (
        getattr(self, "_w13_mxfp8_enabled", True)
        and is_wave13_mxfp8_sm103_available(x.device if x.is_cuda else None)
        and self.fp8_cfg.recipe == "mxfp8"
        and (self.in_features % 32 == 0)
        and (self.out_features % 32 == 0)
        and (not _g9._has_module_hooks(self))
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
      `state_dict()` keys, BF16 cooldown (`set_fp8_enabled(False)` / `set_nvfp4_enabled(False)`),
      and `model.eval()` automatically.
    """
    blocks_patched = 0
    fa3d_patched = 0
    fp8_linears_patched = 0
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)

        if isinstance(orig, VOSHybridBlock) and hasattr(orig, "_run_norm1_qkv_pending"):
            if not getattr(orig, "_w13_blk_patched", False):
                orig._orig_w13_apply_norm2_mlp_pair = orig._apply_norm2_mlp_pair  # type: ignore[attr-defined]
                orig._orig_w13_run_norm1_qkv_pending = orig._run_norm1_qkv_pending  # type: ignore[attr-defined]
                orig._orig_w13_make_q1_wo_fn = orig._make_q1_wo_fn  # type: ignore[attr-defined]
                orig._apply_norm2_mlp_pair = types.MethodType(_w13_apply_norm2_mlp_pair, orig)  # type: ignore[method-assign]
                orig._run_norm1_qkv_pending = types.MethodType(_w13_run_norm1_qkv_pending, orig)  # type: ignore[method-assign]
                orig._make_q1_wo_fn = types.MethodType(_w13_make_q1_wo_fn, orig)  # type: ignore[method-assign]
                orig._w13_blk_patched = True  # type: ignore[attr-defined]
            orig._w13_mxfp8_enabled = bool(enabled)  # type: ignore[attr-defined]
            blocks_patched += 1

        elif isinstance(orig, FlashAttention3D) and hasattr(orig, "_run_out_proj"):
            if not getattr(orig, "_w13_fa3d_patched", False):
                orig._orig_w13_fa3d_run_out_proj = orig._run_out_proj  # type: ignore[attr-defined]
                orig._run_out_proj = types.MethodType(_w13_fa3d_run_out_proj, orig)  # type: ignore[method-assign]
                orig._w13_fa3d_patched = True  # type: ignore[attr-defined]
            orig._w13_mxfp8_enabled = bool(enabled)  # type: ignore[attr-defined]
            fa3d_patched += 1

        elif patch_fp8_linears and isinstance(orig, FP8Linear):
            if not getattr(orig, "_w13_fp8_linear_patched", False):
                orig._orig_w13_fp8_linear_forward = orig.forward  # type: ignore[attr-defined]
                orig.forward = types.MethodType(_w13_fp8_linear_forward, orig)  # type: ignore[method-assign]
                orig._w13_fp8_linear_patched = True  # type: ignore[attr-defined]
            orig._w13_mxfp8_enabled = bool(enabled)  # type: ignore[attr-defined]
            fp8_linears_patched += 1

    return {
        "blocks_patched": blocks_patched,
        "fa3d_patched": fa3d_patched,
        "fp8_linears_patched": fp8_linears_patched,
    }


def unpatch_trunk_wave13_mxfp8_sm103(model: nn.Module) -> dict[str, int]:
    """Restore all Wave-13 method hooks cleanly without disturbing inner `e4f7ebb` / `79a303c` / `gen9` layers."""
    blocks_unpatched = 0
    fa3d_unpatched = 0
    fp8_linears_unpatched = 0
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)

        if getattr(orig, "_w13_blk_patched", False):
            orig._apply_norm2_mlp_pair = orig._orig_w13_apply_norm2_mlp_pair  # type: ignore[method-assign]
            orig._run_norm1_qkv_pending = orig._orig_w13_run_norm1_qkv_pending  # type: ignore[method-assign]
            orig._make_q1_wo_fn = orig._orig_w13_make_q1_wo_fn  # type: ignore[method-assign]
            for attr in (
                "_orig_w13_apply_norm2_mlp_pair",
                "_orig_w13_run_norm1_qkv_pending",
                "_orig_w13_make_q1_wo_fn",
                "_w13_blk_patched",
                "_w13_mxfp8_enabled",
            ):
                if hasattr(orig, attr):
                    delattr(orig, attr)
            blocks_unpatched += 1

        if getattr(orig, "_w13_fa3d_patched", False):
            orig._run_out_proj = orig._orig_w13_fa3d_run_out_proj  # type: ignore[method-assign]
            for attr in ("_orig_w13_fa3d_run_out_proj", "_w13_fa3d_patched", "_w13_mxfp8_enabled"):
                if hasattr(orig, attr):
                    delattr(orig, attr)
            fa3d_unpatched += 1

        if getattr(orig, "_w13_fp8_linear_patched", False):
            orig.forward = orig._orig_w13_fp8_linear_forward  # type: ignore[method-assign]
            for attr in ("_orig_w13_fp8_linear_forward", "_w13_fp8_linear_patched", "_w13_mxfp8_enabled"):
                if hasattr(orig, attr):
                    delattr(orig, attr)
            fp8_linears_unpatched += 1

    return {
        "blocks_unpatched": blocks_unpatched,
        "fa3d_unpatched": fa3d_unpatched,
        "fp8_linears_unpatched": fp8_linears_unpatched,
    }


def set_wave13_mxfp8_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle Wave-13 MXFP8 TMA + fast dispatch on all patched modules without unpatching."""
    n = 0
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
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
