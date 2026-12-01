"""Track 1 Wave 7A: Gen 8 `L2 + Q1` Cross-Block Deferred Residual Fusion, Fused Mixer `wo`,
and Blackwell `sm_103` Zero-Pass `(Add+)RMSNorm1 + Shared-QKV` & `O` `NVFP4[1..6]`.

Implements both Gen 8 trunk waterfall tiers from `b300_400m_scratch/docs/gen8_s10_sub100ms_blueprint.md` §5
strictly inside `gb300_speedup_lab/fp8_trunk/` (zero edits to `b300_400m_scratch/`, zero edits to frozen
Wave 6A `nvfp4_fused_relu2.py` / `nvfp4_mlp.py`, zero `TrunkCUDAGraph` required, `100%` `DDP(static_graph=True)`
+ `W3-4` + `060f16e` `second_opt` + `ult3`/`ult5` native!):

Tier 1 — **`L2` (Gen 8 Phase-B, 100% Pure Lossless, `-2.4 ms @ 512^2 T=8` / `-4.8 ms @ T=16`, `-0.80 GiB`):**
  1. **Cross-Block Deferred Residual Fusion (`PendingResidual`):**
     - Eliminates inter-block `134 MB` BF16 `x_sum + mlp_delta` HBM round-trips across `blocks[i] -> blocks[i+1]`
       by passing `(x_sum, mlp_delta)` directly into block `i+1`'s fused `Add + RMSNorm1 + Shared-QKV MXFP8`
       (including `AsymKV-FA3D` blocks via `_wave7_rmsnorm_bwd_asym_kv_dsum_kernel` with `HAS_DSUM=True`!).
     - Eliminates `H -> G/A` register-concat round-trips via 1-kernel `wave7_fused_add_cat_prefix_v1`
       (`x_cat[:, :R] = regs`, `x_cat[:, R:] = x_sum + mlp_delta`, zero-kernel view backward!).
     - Eliminates final-block `x_last + mlp_delta -> norm_f` round-trip via `norm_f.add_norm(x_sum, mlp_delta)`.
     - Single-load `128x128` coalesced-`uint32` `SWIZZLE_32_4_4` RMSNorm+MXFP8 (`_wave7_rmsnorm_mxfp8_128x128_kernel`,
       4x fewer scale stores than byte-wise scatter!).
  2. **Fused Mixer `wo` MXFP8 (bringing `Hyena` & `GDN2` up to `FA3D`'s zero-roundtrip `wo` level):**
     - `HyenaND3D`: 1-pass `_wave7_hyena_outer_gate_mxfp8_kernel` fuses `sigmoid(v) * (h + s*z) + RMSNorm`
       directly into Dual-Axis `SWIZZLE_32_4_4` MXFP8 + `wo` `F.scaled_mm` (**zero `134 MB` `y_blh` write/read/save!**).
     - `GDN2`: 1-pass per-head `_wave7_gdn2_out_norm_skip_mxfp8_kernel` fuses `o_mem + d_skip * v + per-head RMSNorm`
       directly into Dual-Axis MXFP8 + `wo` `F.scaled_mm` on stock `060f16e` `gdn2.py` (**zero `134 MB` `out_4d` round-trip!**),
       and automatically preserves `gdn2_core_wave6` when stacked!

Tier 2 — **`Q1` (Gen 8 Phase-C Flagship, `-3.1 to -3.8 ms @ 512^2 T=8` / `-8.5 ms @ T=16`, `-0.60 GiB`):**
  1. **Zero-Pass `(Add+)RMSNorm1 + Shared-QKV NVFP4` (`blocks[1..n_blocks-2]`):**
     - Amortizes **ONE** zero-pass `Add + RMSNorm1 + Q64 RHT + Dual-Axis NVFP4` (`s_glob_row = sqrt(D)*max|w|/2688`,
       zero `amax` scan, optional `WRITE_Y` for `GDN2` `h_cat` in the same load!) across ALL THREE `(M, D)` GEMMs
       (`wq, wk, wv`) with `1.25x` / `2.00x` 4-step GPU `amax_ring` on weights & backward grads, FP32 `dw` directly
       from Tensor Core accumulators, and per-rank DDP stochastic rounding (`seed_nvfp4_sr_rank`)!
  2. **Mandatory §5.1 Safety Guards:**
     - `block[0]` (`QKV` & `O`): **STRICTLY MXFP8** (protects input correspondence injection!).
     - `AsymKV-FA3D` `wk/wv` (`M_kv` pooled): **STRICTLY MXFP8** via hybrid `Add+RMSNorm1 + Q-NVFP4 + AsymKV-MXFP8`!
     - `block[n_blocks-1]` (`block[7]` `QKV` & `O`): **STRICTLY MXFP8**!
     - `block[7]` MLP: independently gated via `nvfp4_skip_last_n in (0, 1)` (default `1` = MXFP8; `0` = Wave 6A NVFP4).
     - Step-90% BF16 cooldown & eval toggle (`set_wave7_nvfp4_qkv_enabled(model, False)` + auto-tracking of
       `FP8Linear._can_use_fp8`, `nvfp4_active`, `M >= min_m`, and `self.training`).
  3. **Fused `O` (`wo`) `NVFP4` on `blocks[1..n_blocks-2]`:**
     - `FA3D`: 1-launch coalesced strided `BHLD -> BLC` single-load `128x128` `Q64` RHT + `uint32` `SWIZZLE_32_4_4`
       + 4-step `amax_ring` (`fused_bhld_out_proj_nvfp4`, **zero `.transpose(1,2).contiguous()` copy!**).
     - `HyenaND3D`: zero-pass `outer_gate + Q64 RHT + Dual-Axis NVFP4` (`fused_hyena_outer_gate_wo_nvfp4`, **zero `y_blh`!**).
     - `GDN2`: 1-pass per-head `out_norm_skip + Q64 RHT + Dual-Axis NVFP4` (`fused_gdn2_out_norm_skip_wo_nvfp4`), or
       `nvfp4_linear_wave7` on `self.wo` when `gdn2_core_wave6` is active!

All custom ops live under `gb300_lab::wave7_*` with explicit `AutocastCUDA` (casting all non-target floating-point CUDA
inputs while preserving FP32 norm weights), exact non-aliasing `register_fake`, `#330` cold-recovery zero-ring guard,
`SMEM <= 99 KB`, `0` register spills, `0` `.amax(` on BF16, `0` `QuACK`, and `0` `RMSNorm2D`.
"""

from __future__ import annotations

import math
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_fused import (
    _asym_kv_pool_mxfp8_quant_v1,
    _rmsnorm_bwd_asym_kv_v1,
    can_use_fused_rmsnorm_asym_qkv as _native_can_asym_qkv,
    can_use_fused_rmsnorm_qkv as _native_can_qkv,
)
from second_opt.vos.fp8_linear import (
    FP8_E4M3_MAX,
    FP8Linear,
    _ceil_div,
    _pad_up,
    _quantize_mxfp8_axis_pytorch,
    quantize_mxfp8_swizzled,
)
from second_opt.vos.gdn2 import (
    FrameChunkGatedDeltaNet2,
    _GDN2GateVisFn,
    _GDN2SalSqrtPiFn,
    _GDN2XPoolFn,
    _dot_prec as _gdn2_dot_prec,
    _gdn2_gate_vis_fwd_op,
    _gdn2_prefix_readout_fwd_kernel,
    _gdn2_prefix_s_pre_fwd_kernel,
    _gdn2_qkv_prep_full_fwd_kernel,
    _gdn2_sal_sqrt_pi_fwd_op,
    _gdn2_state_scan_fwd_d128_kernel,
    _gdn2_state_scan_fwd_small_kernel,
    _gdn2_x_pool_fwd_op,
    _triton_dtype as _gdn2_triton_dtype,
)
from second_opt.vos.hyena_nd import (
    HyenaND3D,
    _hyena_conv1d_t_v1_fwd_op,
    _hyena_dwconv1d_t_qkv_fwd_op,
    _hyena_dwconv2d_qkv_fwd_op,
    _hyena_dwconv3d_qkv_fwd_op,
    _hyena_fftconv2d_v1_fwd_op,
    _hyena_fftconv3d_fwd_op,
    _hyena_inner_gate_fwd_op,
    _hyena_outer_gate_bwd_op,
    _hyena_outer_gate_fwd_op,
    hyena_fused_dw1d_t_inner_gate,
)
from second_opt.vos.models import VOSHybridBlock, VOSMLP, _drop_path

try:
    from second_opt.vos import nvfp4_mlp as _native_nvfp4_mod
except Exception:  # pragma: no cover
    _native_nvfp4_mod = None  # type: ignore[assignment]

try:
    from second_opt.vos.yaad_ettt import YaadETTTMemoryBlock as _YaadETTTMemoryBlock
except Exception:  # pragma: no cover
    _YaadETTTMemoryBlock = None  # type: ignore[assignment]

from .asymkv_fused_mxfp8 import FusedAsymKVFlashAttention3D, FusedAsymKVHybridBlock
from .fa3d_fused_prep import FusedPrepFlashAttention3D
from .fused_relu2_mxfp8 import _has_module_hooks, _resolve_cuda_compute_dtype
from .fused_rmsnorm_qkv_mxfp8 import FusedRMSNormMXFP8HybridBlock, _rmsnorm_bwd_multi_v1
from .nvfp4_fused_relu2 import (
    DEFAULT_SITE_HEADROOMS,
    NVFP4_RING_SLOTS,
    Wave6FusedAsymKVNorm2NVFP4HybridBlock,
    Wave6FusedNorm2NVFP4HybridBlock,
    Wave6NVFP4ReLU2MLP,
    Wave6NativeNVFP4HybridBlock,
    Wave6NativeNVFP4VOSMLP,
    _RING_FINALIZERS,
    _RING_SEEDED_MASK,
    _RING_TOKENS,
    _cleanup_ring_key,
    _float_to_pos_i32,
    _is_checkpoint_recomputing,
    _is_ring_site_seeded,
    _launch_single_load_cuda,
    _mark_ring_site_seeded,
    _next_wave6_sr_seed,
    _nvfp4_rotate_amax_ring_v1,
    _nvfp4_single_load_delayed_v1,
    _nvfp4_single_load_dual_v1,
    _nvfp4_single_load_pytorch_impl,
    _nvfp4_wgrad_scaled_mm,
    _ring_key,
    fused_add_rmsnorm_nvfp4_relu2_mlp_wave6,
    patch_nvfp4_fused_relu2_wave6,
    reset_nvfp4_amax_ring,
    seed_nvfp4_sr_rank,
)
from .nvfp4_mlp import (
    NVFP4_MAX_PRODUCT,
    NVFP4ReLU2MLP,
    _is_blackwell_cuda,
    _nvfp4_scaled_mm,
    _quantize_e2m1_rtn_pytorch,
    _to_blocked_e4m3_reference,
    get_rht16_matrix,
    get_rht64_block_diag_bf16,
    patch_vos_mlp_nvfp4,
)

try:
    import triton
    import triton.language as tl
    from second_opt.vos.fp8_linear import _mxfp8_quant_swizzled_kernel
    from .fused_rmsnorm_qkv_mxfp8 import _rmsnorm_bwd_multi_kernel
    from .nvfp4_fused_relu2 import (
        _nvfp4_single_load_128x128_kernel,
        _pack128x4_fp8_to_u32,
        _rotate_amax_ring_kernel,
    )
    from .nvfp4_mlp import _nvfp4_fused_amax_kernel, _quant_e2m1_pack64_u16

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _mxfp8_quant_swizzled_kernel = None  # type: ignore[assignment]
    _rmsnorm_bwd_multi_kernel = None  # type: ignore[assignment]
    _nvfp4_single_load_128x128_kernel = None  # type: ignore[assignment]
    _pack128x4_fp8_to_u32 = None  # type: ignore[assignment]
    _rotate_amax_ring_kernel = None  # type: ignore[assignment]
    _nvfp4_fused_amax_kernel = None  # type: ignore[assignment]
    _quant_e2m1_pack64_u16 = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# 0. QKV+O 4-Step Sliding-Window GPU `amax_ring` Layout (16x6 int32 = 384 B/blk)
# =============================================================================

NVFP4_QKV_RING_NUM_SITES: int = 16

QKV_SITE_WQ: int = 0
QKV_SITE_WK: int = 1
QKV_SITE_WV: int = 2
QKV_SITE_WO: int = 3
QKV_SITE_DQ: int = 4
QKV_SITE_DK: int = 5
QKV_SITE_DV: int = 6
QKV_SITE_DO: int = 7
QKV_SITE_O_IN: int = 8
QKV_SITE_WQKV: int = 9
QKV_SITE_DQKV: int = 10

DEFAULT_QKV_HEADROOMS: tuple[float, ...] = (
    1.25,  # 0: WQ
    1.25,  # 1: WK
    1.25,  # 2: WV
    1.25,  # 3: WO
    2.50,  # 4: DQ (T=16 <-> T=8 interleave-safe!)
    2.50,  # 5: DK (T=16 <-> T=8 interleave-safe!)
    2.50,  # 6: DV (T=16 <-> T=8 interleave-safe!)
    2.50,  # 7: DO (T=16 <-> T=8 interleave-safe!)
    1.50,  # 8: O_IN (FA3D BHLD / GDN2 o_flat)
    1.25,  # 9: WQKV (packed 3-matrix QKV weight amax)
    2.50,  # 10: DQKV (packed 3-matrix QKV grad amax, T=16 <-> T=8 interleave-safe!)
    1.50,  # 11..15 reserved
    1.50,
    1.50,
    1.50,
    1.50,
)


def create_nvfp4_qkv_amax_ring(device: torch.device | str) -> torch.Tensor:
    """Allocate a fresh zeroed `[16, 6]` `int32` GPU `amax_ring` (`384` bytes) with GC-safe seeding tracker."""
    ring = torch.zeros((NVFP4_QKV_RING_NUM_SITES, NVFP4_RING_SLOTS), device=device, dtype=torch.int32)
    key = _ring_key(ring)
    old_fin = _RING_FINALIZERS.pop(key, None)
    if old_fin is not None:
        old_fin.detach()
    _RING_SEEDED_MASK.pop(key, None)
    token = object()
    _RING_TOKENS[key] = token
    _RING_FINALIZERS[key] = __import__("weakref").finalize(ring, _cleanup_ring_key, key, token)
    return ring


def _cast_cuda_autocast_fp(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dtype=dt) if (t.is_cuda and t.is_floating_point() and t.dtype != dt) else t


_HAS_SCALED_MM_V2: bool = hasattr(torch, "_scaled_mm_v2")
_MXFP8_RECIPE_INTS: list[int] = [F.ScalingType.BlockWise1x32.value]
_MXFP8_SWIZ_INTS: list[int] = [F.SwizzleType.SWIZZLE_32_4_4.value]
_NVFP4_RECIPE_INTS: list[int] = [F.ScalingType.BlockWise1x16.value, F.ScalingType.TensorWise.value]
_NVFP4_SWIZ_INTS: list[int] = [F.SwizzleType.SWIZZLE_32_4_4.value, F.SwizzleType.NO_SWIZZLE.value]


def _mxfp8_scaled_mm(
    a_fp8: torch.Tensor,
    sa: torch.Tensor,
    b_fp8_t: torch.Tensor,
    sb: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if _HAS_SCALED_MM_V2:
        return torch._scaled_mm_v2(
            a_fp8, b_fp8_t, [sa], _MXFP8_RECIPE_INTS, _MXFP8_SWIZ_INTS,
            [sb], _MXFP8_RECIPE_INTS, _MXFP8_SWIZ_INTS, None, output_dtype, (), False,
        )
    return F.scaled_mm(
        a_fp8, b_fp8_t, sa, F.ScalingType.BlockWise1x32, sb, F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
        output_dtype=output_dtype, use_fast_accum=False,
    )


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
    if _HAS_SCALED_MM_V2:
        return torch._scaled_mm_v2(
            a_fp4, b_fp4_t, [sa_blk, sa_glob], _NVFP4_RECIPE_INTS, _NVFP4_SWIZ_INTS,
            [sb_blk, sb_glob], _NVFP4_RECIPE_INTS, _NVFP4_SWIZ_INTS, None, output_dtype, (), False,
        )
    return _nvfp4_scaled_mm(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, output_dtype=output_dtype)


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


def _mxfp8_wgrad_mm(
    dy_col_t: torch.Tensor,
    sdy_col: torch.Tensor,
    x_col_t: torch.Tensor,
    sx_col: torch.Tensor,
    w_dtype: torch.dtype,
) -> torch.Tensor:
    out_dt = torch.float32 if w_dtype == torch.float32 else torch.bfloat16
    dw = _mxfp8_scaled_mm(dy_col_t, sdy_col, x_col_t.t(), sx_col, output_dtype=out_dt)
    return dw.to(dtype=w_dtype) if dw.dtype != w_dtype else dw


_EMPTY_SENTINELS: dict[tuple[int | None, torch.dtype], torch.Tensor] = {}


def _empty_sentinel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Cached zero-element `(0,)` placeholder tensor for eager fast paths (never mutated, 0 bytes)."""
    key = (device.index, dtype)
    t = _EMPTY_SENTINELS.get(key)
    if t is None:
        t = torch.empty((0,), device=device, dtype=dtype)
        _EMPTY_SENTINELS[key] = t
    return t


_ENABLE_FAST_TRITON_LAUNCH: bool = True
_TRITON_CK_CACHE: dict[Any, tuple[Any, Any, Any]] = {}


def _has_triton_hooks() -> bool:
    """True iff Triton runtime debug/interpret mode or any launch enter/exit hook is installed."""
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


def _int_spec_tag(v: int) -> int:
    """Exact match to Triton 3.9 `native_specialize_impl`: `1` -> constexpr, `% 16 == 0` -> `'D'`, else `''`."""
    return 1 if v == 1 else (2 if (v % 16 == 0) else 0)


def _fast_triton_launch(
    jit_fn: Any,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
) -> None:
    """Zero-binder Triton C-launcher fast path (`[P1-3]` guarded for Triton version & hooks/debug/interpret)."""
    entry = _TRITON_CK_CACHE.get(cache_key) if _ENABLE_FAST_TRITON_LAUNCH else None
    if entry is not None and not _has_triton_hooks():
        run_fn, fn_handle, packed_meta = entry
        g0 = grid[0]
        g1 = grid[1] if len(grid) > 1 else 1
        g2 = grid[2] if len(grid) > 2 else 1
        run_fn(g0, g1, g2, torch.cuda.current_stream(device).cuda_stream, fn_handle, packed_meta, None, None, None, *runtime_args)
        return
    ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
    if (
        _ENABLE_FAST_TRITON_LAUNCH
        and ck is not None
        and entry is None
        and not _has_triton_hooks()
        and hasattr(ck, "run")
        and hasattr(ck, "function")
        and hasattr(ck, "packed_metadata")
    ):
        _TRITON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata)


def _use_eager_fastpath(t: torch.Tensor) -> bool:
    """True iff `t` is a real eager CUDA Tensor/Parameter (not FakeTensor/Proxy/torch.compile)."""
    return (
        _HAS_TRITON
        and t.is_cuda
        and (not torch.compiler.is_compiling())
        and (type(t) is torch.Tensor or type(t) is nn.Parameter)
    )


# =============================================================================
# 1. Pure Triton 3.9 Kernels (SMEM <= 48 KB << 99 KB, 0 Register Spills)
# =============================================================================

if _HAS_TRITON:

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
    def _wave7_add_rmsnorm_stats_kernel(
        x_ptr,                  # [R, D] bf16/fp32 contiguous
        res_ptr,                # [R, D] (unused if not HAS_RESIDUAL)
        w_ptr,                  # [D] fp32/bf16 RMSNorm weight
        x_sum_out_ptr,          # [R, D] (unused if not STORE_X_SUM)
        rstd_out_ptr,           # [R] fp32
        s_global_row_ptr,       # [1] fp32 (unused if not COMPUTE_NVFP4_SGLOB)
        s_global_col_ptr,       # [1] fp32 (unused if not COMPUTE_NVFP4_SGLOB)
        R,
        eps: tl.constexpr,
        D: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SQRT_D_OVER_MAX: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        STORE_X_SUM: tl.constexpr,
        COMPUTE_NVFP4_SGLOB: tl.constexpr,
        USE_RHT: tl.constexpr,
    ):
        """Stage 1: 100%-coalesced `(Add+)RMSNorm` stats (`x_sum`, `rstd`, optional zero-pass NVFP4 `s_global`)."""
        pid = tl.program_id(0).to(tl.int64)
        R64 = tl.full((), R, tl.int64)
        D64 = tl.full((), D, tl.int64)
        r_offs = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        r_mask = r_offs < R64

        if BLOCK_D >= D:
            d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
            d_mask = d_offs < D64
            m = r_mask[:, None] & d_mask[None, :]
            offs = r_offs[:, None] * D64 + d_offs[None, :]
            xv = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
            if HAS_RESIDUAL:
                xv = xv + tl.load(res_ptr + offs, mask=m, other=0.0).to(tl.float32)
                if STORE_X_SUM:
                    s_out = xv.to(x_sum_out_ptr.dtype.element_ty)
                    tl.store(x_sum_out_ptr + offs, s_out, mask=m)
                    xv = s_out.to(tl.float32)
            elif STORE_X_SUM:
                s_out = xv.to(x_sum_out_ptr.dtype.element_ty)
                tl.store(x_sum_out_ptr + offs, s_out, mask=m)
                xv = s_out.to(tl.float32)
            sum_sq = tl.sum(xv * xv, axis=1)
        else:
            sum_sq = tl.zeros((BLOCK_R,), dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                d_mask = d_offs < D64
                m = r_mask[:, None] & d_mask[None, :]
                offs = r_offs[:, None] * D64 + d_offs[None, :]
                xv = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
                if HAS_RESIDUAL:
                    xv = xv + tl.load(res_ptr + offs, mask=m, other=0.0).to(tl.float32)
                if STORE_X_SUM:
                    s_out = xv.to(x_sum_out_ptr.dtype.element_ty)
                    tl.store(x_sum_out_ptr + offs, s_out, mask=m)
                    xv = s_out.to(tl.float32)
                sum_sq += tl.sum(xv * xv, axis=1)

        rstd = tl.where(r_mask, tl.math.rsqrt(sum_sq * (1.0 / D) + eps), 0.0)
        tl.store(rstd_out_ptr + r_offs, rstd, mask=r_mask)

        if COMPUTE_NVFP4_SGLOB and pid == 0:
            w_amax = tl.full((), 0.0, dtype=tl.float32)
            if BLOCK_D >= D:
                d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
                wv = tl.load(w_ptr + d_offs, mask=d_offs < D64, other=0.0).to(tl.float32)
                w_amax = tl.max(tl.abs(wv), axis=0)
            else:
                for d0 in range(0, D, BLOCK_D):
                    d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                    wv = tl.load(w_ptr + d_offs, mask=d_offs < D64, other=0.0).to(tl.float32)
                    w_amax = tl.maximum(w_amax, tl.max(tl.abs(wv), axis=0))
            s_glob_row = tl.maximum(w_amax * SQRT_D_OVER_MAX, 1e-12)
            s_glob_col = tl.maximum(w_amax * ((4.0 * SQRT_D_OVER_MAX) if USE_RHT else SQRT_D_OVER_MAX), 1e-12)
            tl.store(s_global_row_ptr, s_glob_row)
            tl.store(s_global_col_ptr, s_glob_col)

    @triton.jit
    def _wave7_rmsnorm_mxfp8_1stage_u32_kernel(
        x_ptr,                  # [R, D] bf16/fp32 contiguous
        res_ptr,                # [R, D] (unused if not HAS_RESIDUAL)
        w_ptr,                  # [D] fp32/bf16
        x_sum_ptr,              # [R, D] output x + res (unused if not HAS_RESIDUAL)
        y_ptr,                  # [R, D] output normed tensor (unused if not WRITE_Y)
        rstd_ptr,               # [R] fp32
        q_row_ptr,              # [R_pad, D] float8_e4m3fn
        s_row_u32_ptr,          # flat uint32 view of [num_r_tiles*128, num_c_tiles*4] uint8
        q_col_t_ptr,            # [D, R_pad] float8_e4m3fn (unused if not DUAL_AXIS)
        s_col_u8_ptr,           # flat uint8 view of [num_c_tiles*128, num_r_tiles*4] uint8
        R, R_pad, D,
        num_r_tiles,            # cdiv(R_pad, 128)
        num_c_tiles,            # cdiv(D, 128)
        eps: tl.constexpr,
        FP8_MAX: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        WRITE_Y: tl.constexpr,
        DUAL_AXIS: tl.constexpr,
    ):
        """1-stage (`L2`): L1/L2-hot `(Add+)RMSNorm` + Dual-Axis `SWIZZLE_32_4_4` MXFP8 w/ coalesced `uint32` row scales."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        D64 = tl.full((), D, tl.int64)
        nr64 = tl.full((), num_r_tiles, tl.int64)
        nc64 = tl.full((), num_c_tiles, tl.int64)

        tile_r = pid_r32 // 4
        r_sub = pid_r32 % 4
        r_local = tl.arange(0, 32).to(tl.int64)
        outer_c = tl.arange(0, 128).to(tl.int64)
        col_swiz_base = (outer_c % 32) * 16 + (outer_c // 32) * 4

        if pid_r32 * 32 >= R_pad64:
            z_u32 = tl.zeros((32,), dtype=tl.uint32)
            z_u8 = tl.zeros((128,), dtype=tl.uint8)
            for tc in range(0, num_c_tiles):
                tc64 = tl.full((), 1, tl.int64) * tc
                tl.store(s_row_u32_ptr + (tile_r * nc64 + tc64) * 128 + r_local * 4 + r_sub, z_u32)
                if DUAL_AXIS:
                    tl.store(s_col_u8_ptr + (tc64 * nr64 + tile_r) * 512 + col_swiz_base + r_sub, z_u8)
        else:
            r_offs = pid_r32 * 32 + r_local
            r_mask = r_offs < R64
            r_out_mask = r_offs < R_pad64

            # Pass 1: Add residual (optional, kept L1/L2-hot inside this CTA!) + RMSNorm variance
            sq_acc = tl.zeros((32,), dtype=tl.float32)
            for tc in range(0, num_c_tiles):
                tc64 = tl.full((), 1, tl.int64) * tc
                c_offs = tc64 * 128 + outer_c
                c_mask = c_offs < D64
                m_in = r_mask[:, None] & c_mask[None, :]
                off = r_offs[:, None] * D64 + c_offs[None, :]
                xv = tl.load(x_ptr + off, mask=m_in, other=0.0).to(tl.float32)
                if HAS_RESIDUAL:
                    rv = tl.load(res_ptr + off, mask=m_in, other=0.0).to(tl.float32)
                    s_out = (xv + rv).to(x_sum_ptr.dtype.element_ty)
                    tl.store(x_sum_ptr + off, s_out, mask=m_in)
                    sv = s_out.to(tl.float32)
                else:
                    sv = xv
                sq_acc += tl.sum(sv * sv, axis=1)

            rstd = tl.where(r_mask, tl.math.rsqrt(sq_acc * (1.0 / D) + eps), 0.0)
            tl.store(rstd_ptr + r_offs, rstd, mask=r_mask)

            # Pass 2: Normalize from L1/L2-hot `x_sum`/`x` + Dual-Axis SWIZZLE_32_4_4 MXFP8 (uint32 row scales)
            for tc in range(0, num_c_tiles):
                tc64 = tl.full((), 1, tl.int64) * tc
                c_offs = tc64 * 128 + outer_c
                c_mask = c_offs < D64
                m_in = r_mask[:, None] & c_mask[None, :]
                m_out = r_out_mask[:, None] & c_mask[None, :]
                off = r_offs[:, None] * D64 + c_offs[None, :]
                if HAS_RESIDUAL:
                    sv = tl.load(x_sum_ptr + off, mask=m_in, other=0.0).to(tl.float32)
                else:
                    sv = tl.load(x_ptr + off, mask=m_in, other=0.0).to(tl.float32)
                wv = tl.load(w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                y = sv * rstd[:, None] * wv[None, :]
                if WRITE_Y:
                    tl.store(y_ptr + off, y, mask=m_in)

                y_3d = tl.reshape(y, (32, 4, 32))
                s_row_u8 = _e8m0_from_amax(tl.max(tl.abs(y_3d), axis=2), FP8_MAX)  # [32, 4]
                s_row_f = _e8m0_to_f32(s_row_u8)
                q_row = tl.reshape(tl.clamp(y_3d / s_row_f[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv), (32, 128))
                tl.store(q_row_ptr + off, q_row, mask=m_out)

                ev, od = tl.split(tl.reshape(s_row_u8.to(tl.uint32), (32, 2, 2)))
                b0, b2 = tl.split(ev)
                b1, b3 = tl.split(od)
                tl.store(
                    s_row_u32_ptr + (tile_r * nc64 + tc64) * 128 + r_local * 4 + r_sub,
                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                )

                if DUAL_AXIS:
                    s_col_u8 = _e8m0_from_amax(tl.max(tl.abs(y), axis=0), FP8_MAX)  # [128]
                    s_col_f = _e8m0_to_f32(s_col_u8)
                    q_col = tl.clamp(y / s_col_f[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    tl.store(
                        q_col_t_ptr + c_offs[:, None] * R_pad64 + r_offs[None, :],
                        tl.trans(q_col),
                        mask=c_mask[:, None] & r_out_mask[None, :],
                    )
                    tl.store(s_col_u8_ptr + (tc64 * nr64 + tile_r) * 512 + col_swiz_base + r_sub, s_col_u8)

    @triton.jit
    def _wave7_rmsnorm_nvfp4_128x128_kernel(
        x_src_ptr,              # [R, D] bf16/fp32 contiguous (L2-hot!)
        rstd_ptr,               # [R] fp32
        w_ptr,                  # [D] fp32/bf16
        q64_ptr,                # [64, 64] bf16 block_diag(Q16 x4)
        s_global_row_ptr,       # [1] fp32
        s_global_col_ptr,       # [1] fp32
        y_ptr,                  # [R, D] output normed tensor (unused if not WRITE_Y)
        q_row_u16_ptr,          # [R_pad, D // 4] uint16
        s_row_u32_ptr,          # flat uint32 view of [num_r_tiles*128, num_c_atoms*4] uint8
        q_col_u16_ptr,          # [D, R_pad // 4] uint16
        s_col_u32_ptr,          # flat uint32 view of [num_c_tiles*128, num_r_atoms*4] uint8
        R, R_pad, D,
        nc_atoms,               # D // 64
        nr_atoms,               # R_pad // 64
        USE_RHT: tl.constexpr,
        USE_PTX: tl.constexpr,
        WRITE_Y: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
    ):
        """Stage 2 (`Q1`): Single-load `128x128` RMSNorm (+ optional BF16 `y` for `GDN2`) + `Q64` RHT Dual-Axis NVFP4!"""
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
        off0 = r128[:, None] * D64 + c64_0[None, :]
        off1 = r128[:, None] * D64 + c64_1[None, :]

        rstd128 = tl.load(rstd_ptr + r128, mask=r_mask, other=0.0)
        w0 = tl.load(w_ptr + c64_0, mask=c64_0 < D64, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + c64_1, mask=c64_1 < D64, other=0.0).to(tl.float32)

        val0 = tl.load(x_src_ptr + off0, mask=m0, other=0.0).to(tl.float32)
        val1 = tl.load(x_src_ptr + off1, mask=m1, other=0.0).to(tl.float32)
        y0_f = (val0 * rstd128[:, None]) * w0[None, :]
        y1_f = (val1 * rstd128[:, None]) * w1[None, :]
        if WRITE_Y:
            tl.store(y_ptr + off0, y0_f, mask=m0)
            tl.store(y_ptr + off1, y1_f, mask=m1)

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

    @triton.jit(do_not_specialize=("site_idx", "sr_seed", "scale_mult"))
    def _wave7_nvfp4_batched3_128x128_kernel(
        x0_ptr, x1_ptr, x2_ptr,                     # three identical [R, C] contiguous matrices (bf16/fp16/fp32)
        q64_ptr,                                     # [64, 64] bf16 block_diag(Q16 x4)
        amax_ring_ptr,                               # [N_SITES, 6] int32 contiguous
        s_glob_ptr,                                  # [1] fp32 shared global scale
        q_row_u16_ptr,                               # PACK_MODE=0: [3, R_pad, C//4]; PACK_MODE=1: [R_pad, 3*C//4] uint16
        s_row_u32_ptr,                               # PACK_MODE=0: [3, nr_tiles, nc_atoms, 128]; PACK_MODE=1: [nr_tiles, 3*nc_atoms, 128]
        q_col_u16_ptr,                               # PACK_MODE=0: [C, 3*R_pad//4]; PACK_MODE=1: [3*C, R_pad//4] uint16
        s_col_u32_ptr,                               # PACK_MODE=0: [nc_tiles, 3*nr_atoms, 128]; PACK_MODE=1: [3*nc_tiles, nr_atoms, 128]
        R, R_pad, C,
        num_r_tiles, num_c_tiles,
        nc_atoms, nr_atoms,
        site_idx,
        sr_seed,
        scale_mult,
        PACK_MODE: tl.constexpr,                     # 0 = packed weights (wq/wk/wv), 1 = packed grads (dq/dk/dv)
        USE_RHT: tl.constexpr,
        USE_SR: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        TRACK_NEXT_AMAX: tl.constexpr,
        IS_DELAYED: tl.constexpr = True,
    ):
        """1-launch packed-3 `128x128` Dual-Axis `Q64` RHT NVFP4 quant enabling 1-GEMM `wgrad` & 1-GEMM `dgrad`!"""
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)
        m_id = tl.program_id(2)
        m_id64 = m_id.to(tl.int64)

        x_ptr = tl.where(m_id == 0, x0_ptr, tl.where(m_id == 1, x1_ptr, x2_ptr))
        site64 = tl.full((), site_idx, tl.int64)
        amax_in_ptr = amax_ring_ptr + site64 * 6 + 4
        next_amax_ptr = amax_ring_ptr + site64 * 6 + 5

        R64 = tl.full((), R, tl.int64)
        Rp64 = tl.full((), R_pad, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nrt64 = tl.full((), num_r_tiles, tl.int64)
        nct64 = tl.full((), num_c_tiles, tl.int64)
        nc64 = tl.full((), nc_atoms, tl.int64)
        nr64 = tl.full((), nr_atoms, tl.int64)
        sr_u32 = tl.full((), sr_seed, tl.uint32) ^ (m_id.to(tl.uint32) * tl.full((), 0x9E3779B9, tl.uint32))
        sr_col_u32 = sr_u32 ^ tl.full((), 0x5A5A5A5A, tl.uint32)

        amax_raw = tl.cast(tl.load(amax_in_ptr), tl.float32, bitcast=True)
        if IS_DELAYED:
            s_glob = tl.where(amax_raw > 0.0, tl.maximum(amax_raw * scale_mult, 1e-12), 1.0 / 6.0)
        else:
            s_glob = tl.maximum(amax_raw * scale_mult, 1e-12)
        if tile_r == 0 and tile_c == 0 and m_id == 0:
            tl.store(s_glob_ptr, s_glob)
        inv_6_sglob = 1.0 / (6.0 * s_glob)

        idx64 = tl.arange(0, 64).to(tl.int64)
        if USE_RHT:
            Q64 = tl.load(q64_ptr + idx64[:, None] * 64 + idx64[None, :]).to(tl.bfloat16)

        outer128 = tl.arange(0, 128).to(tl.int64)
        swiz_u32 = (outer128 % 32) * 4 + (outer128 // 32)

        r128 = tile_r * 128 + outer128
        c128 = tile_c * 128 + outer128
        r_mask = r128 < R64
        r_out_mask = r128 < Rp64
        c_mask = c128 < C64

        ca0 = tile_c * 2
        ca1 = tile_c * 2 + 1
        c64_0 = ca0 * 64 + idx64
        c64_1 = ca1 * 64 + idx64
        m0 = r_mask[:, None] & (c64_0[None, :] < C64)
        m1 = r_mask[:, None] & (c64_1[None, :] < C64)

        val0 = tl.load(x_ptr + r128[:, None] * C64 + c64_0[None, :], mask=m0, other=0.0)
        val1 = tl.load(x_ptr + r128[:, None] * C64 + c64_1[None, :], mask=m1, other=0.0)
        v0_src = val0.to(tl.bfloat16) if USE_RHT else val0.to(tl.float32)
        v1_src = val1.to(tl.bfloat16) if USE_RHT else val1.to(tl.float32)

        bm_acc = tl.zeros((128, 4), dtype=tl.float32)
        ar16 = tl.arange(0, 16).to(tl.int64)

        if NEED_ROW:
            if PACK_MODE == 0:
                c_u16_stride = C64 // 4
                qr_base = q_row_u16_ptr + m_id64 * Rp64 * c_u16_stride
                sr_base = s_row_u32_ptr + m_id64 * nrt64 * nc64 * 128
                nc_out = nc64
                ca_off = tl.full((), 0, tl.int64)
            else:
                c_u16_stride = (3 * C64) // 4
                qr_base = q_row_u16_ptr
                sr_base = s_row_u32_ptr
                nc_out = 3 * nc64
                ca_off = m_id64 * nc64

            vr0 = tl.dot(v0_src, Q64, out_dtype=tl.float32) if USE_RHT else v0_src
            v3d0 = tl.reshape(vr0, (128, 4, 16))
            bm0 = tl.max(tl.abs(v3d0), axis=2)
            if TRACK_NEXT_AMAX:
                bm_acc = tl.maximum(bm_acc, tl.where((bm0 == bm0) & (bm0 < 3.4e38), bm0, 0.0))
            sb0 = tl.clamp(bm0 * inv_6_sglob, 0.0, 448.0).to(tl.float8e4nv)
            se0 = sb0.to(tl.float32) * s_glob
            ie0 = tl.where(se0 > 0.0, 1.0 / se0, 0.0)
            ca0_g = ca_off + ca0
            c16_0 = ca0_g * 16 + ar16
            offs_r0 = (r128[:, None] * c_u16_stride + c16_0[None, :]).to(tl.uint32)
            tl.store(
                qr_base + r128[:, None] * c_u16_stride + c16_0[None, :],
                _quant_e2m1_pack64_u16(
                    tl.reshape(v3d0 * ie0[:, :, None], (128, 64)),
                    sr_u32, offs_r0, USE_SR=USE_SR, USE_PTX=USE_PTX,
                ),
                mask=r_out_mask[:, None] & (c16_0[None, :] < c_u16_stride),
            )
            tl.store(sr_base + (tile_r * nc_out + ca0_g) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb0))

            if ca1 < nc64:
                vr1 = tl.dot(v1_src, Q64, out_dtype=tl.float32) if USE_RHT else v1_src
                v3d1 = tl.reshape(vr1, (128, 4, 16))
                bm1 = tl.max(tl.abs(v3d1), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, tl.where((bm1 == bm1) & (bm1 < 3.4e38), bm1, 0.0))
                sb1 = tl.clamp(bm1 * inv_6_sglob, 0.0, 448.0).to(tl.float8e4nv)
                se1 = sb1.to(tl.float32) * s_glob
                ie1 = tl.where(se1 > 0.0, 1.0 / se1, 0.0)
                ca1_g = ca_off + ca1
                c16_1 = ca1_g * 16 + ar16
                offs_r1 = (r128[:, None] * c_u16_stride + c16_1[None, :]).to(tl.uint32)
                tl.store(
                    qr_base + r128[:, None] * c_u16_stride + c16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(v3d1 * ie1[:, :, None], (128, 64)),
                        sr_u32, offs_r1, USE_SR=USE_SR, USE_PTX=USE_PTX,
                    ),
                    mask=r_out_mask[:, None] & (c16_1[None, :] < c_u16_stride),
                )
                tl.store(sr_base + (tile_r * nc_out + ca1_g) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb1))

        if NEED_COL:
            v0_top, v0_bot = tl.split(tl.permute(tl.reshape(v0_src, (2, 64, 64)), (1, 2, 0)))
            v1_top, v1_bot = tl.split(tl.permute(tl.reshape(v1_src, (2, 64, 64)), (1, 2, 0)))
            vt_top = tl.reshape(tl.permute(tl.join(tl.trans(v0_top), tl.trans(v1_top)), (2, 0, 1)), (128, 64))
            vt_bot = tl.reshape(tl.permute(tl.join(tl.trans(v0_bot), tl.trans(v1_bot)), (2, 0, 1)), (128, 64))

            if PACK_MODE == 0:
                r_u16_stride = (3 * Rp64) // 4
                nr_out = 3 * nr64
                ra_off = m_id64 * nr64
                c128_out = c128
                tc_out = tile_c
            else:
                r_u16_stride = Rp64 // 4
                nr_out = nr64
                ra_off = tl.full((), 0, tl.int64)
                c128_out = m_id64 * C64 + c128
                tc_out = m_id64 * nct64 + tile_c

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
                ra0_g = ra_off + ra0
                r16_0 = ra0_g * 16 + ar16
                offs_c0 = (c128_out[:, None] * r_u16_stride + r16_0[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128_out[:, None] * r_u16_stride + r16_0[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d0 * iec0[:, :, None], (128, 64)),
                        sr_col_u32, offs_c0, USE_SR=USE_SR, USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_0[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tc_out * nr_out + ra0_g) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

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
                ra1_g = ra_off + ra1
                r16_1 = ra1_g * 16 + ar16
                offs_c1 = (c128_out[:, None] * r_u16_stride + r16_1[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128_out[:, None] * r_u16_stride + r16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d1 * iec1[:, :, None], (128, 64)),
                        sr_col_u32, offs_c1, USE_SR=USE_SR, USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_1[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tc_out * nr_out + ra1_g) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc1))

        if TRACK_NEXT_AMAX:
            tmax = tl.max(tl.max(bm_acc, axis=1), axis=0)
            safe_max = tl.where((tmax == tmax) & (tmax < 3.4e38), tmax, 0.0)
            max_i32 = tl.cast(safe_max, tl.int32, bitcast=True)
            cur_i32 = tl.load(next_amax_ptr)
            tl.atomic_max(next_amax_ptr, max_i32, mask=max_i32 > cur_i32)

    @triton.jit
    def _wave7_rmsnorm_bwd_asym_kv_dsum_kernel(
        x_ptr,                  # [M, D]
        w_ptr,                  # [D]
        rstd_ptr,               # [M] fp32
        dh_q_ptr,               # [M, D]
        dh_kv_k_ptr,            # [M_kv, D]
        dh_kv_v_ptr,            # [M_kv, D]
        dsum_ptr,               # [M, D] (unused if not HAS_DSUM)
        dx_ptr,                 # [M, D]
        dw_part_ptr,            # [n_progs, D] fp32
        M, L, L_kv, R_pre, H, W, H_k, W_k,
        D: tl.constexpr,
        STRIDE: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_Q: tl.constexpr,
        HAS_K: tl.constexpr,
        HAS_V: tl.constexpr,
        HAS_DSUM: tl.constexpr,
    ):
        """Zero-atomic fused AsymKV unpool-gather + RMSNorm backward + optional cross-block `dsum` residual add."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        L64 = tl.full((), L, tl.int64)
        Lkv64 = tl.full((), L_kv, tl.int64)
        R64 = tl.full((), R_pre, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        Hk64 = tl.full((), H_k, tl.int64)
        Wk64 = tl.full((), W_k, tl.int64)
        HW64 = H64 * W64
        HKWK64 = Hk64 * Wk64
        FULL_CUT64 = R64 + HW64

        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = cols < D
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        start_row = pid * ROWS_PER_PROG
        end_row = tl.minimum(start_row + ROWS_PER_PROG, M64)
        row = start_row
        while row < end_row:
            off = row * D + cols
            x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if HAS_Q:
                dy = tl.load(dh_q_ptr + off, mask=mask, other=0.0).to(tl.float32)
            else:
                dy = tl.zeros((BLOCK_D,), dtype=tl.float32)

            if HAS_K or HAS_V:
                b = row // L64
                l = row % L64
                is_full_row = l < FULL_CUT64
                idx = tl.maximum(l - FULL_CUT64, 0)
                t = 1 + idx // HW64
                rem = idx % HW64
                y_pos = rem // W64
                x_pos = rem % W64
                hy = y_pos // STRIDE
                wx = x_pos // STRIDE
                cnt_y = tl.minimum(STRIDE, H64 - hy * STRIDE)
                cnt_x = tl.minimum(STRIDE, W64 - wx * STRIDE)
                pool_kv_row = b * Lkv64 + FULL_CUT64 + (t - 1) * HKWK64 + hy * Wk64 + wx
                full_kv_row = b * Lkv64 + l
                kv_row = tl.where(is_full_row, full_kv_row, pool_kv_row)
                inv_cnt = tl.where(is_full_row, 1.0, 1.0 / tl.maximum((cnt_y * cnt_x).to(tl.float32), 1.0))
                kv_off = kv_row * D + cols
                dkv = tl.zeros((BLOCK_D,), dtype=tl.float32)
                if HAS_K:
                    dkv += tl.load(dh_kv_k_ptr + kv_off, mask=mask, other=0.0).to(tl.float32)
                if HAS_V:
                    dkv += tl.load(dh_kv_v_ptr + kv_off, mask=mask, other=0.0).to(tl.float32)
                dy = dy + dkv * inv_cnt

            rstd = tl.load(rstd_ptr + row)
            xhat = x * rstd
            dw_acc += dy * xhat
            wdy = dy * w
            c = tl.sum(wdy * xhat, axis=0) / D
            dx_val = (wdy - xhat * c) * rstd
            if HAS_DSUM:
                dx_val = dx_val + tl.load(dsum_ptr + off, mask=mask, other=0.0).to(tl.float32)
            tl.store(dx_ptr + off, dx_val, mask=mask)
            row += 1

        tl.store(dw_part_ptr + pid * D + cols, dw_acc, mask=mask)

    @triton.jit
    def _wave7_fused_add_cat_prefix_kernel(
        regs_ptr,               # [B, R, D] contiguous
        x_ptr,                  # [B, L_tok, D] contiguous
        res_ptr,                # [B, L_tok, D] contiguous
        out_ptr,                # [B, R + L_tok, D] contiguous
        R, L_tok, D,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """1-pass fused `cat([regs, x + res], dim=1)` eliminating H->G/A materialization round-trips."""
        pid_l = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        L64 = tl.full((), L_tok, tl.int64)
        Ltot64 = R64 + L64
        D64 = tl.full((), D, tl.int64)

        l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        l_mask = l_offs < Ltot64
        d_mask = d_offs < D64
        is_reg = l_mask & (l_offs < R64)
        is_tok = l_mask & (l_offs >= R64)

        m_reg = is_reg[:, None] & d_mask[None, :]
        m_tok = is_tok[:, None] & d_mask[None, :]
        m_out = l_mask[:, None] & d_mask[None, :]

        tok_idx = tl.maximum(l_offs - R64, 0)
        reg_idx = tl.minimum(l_offs, tl.maximum(R64 - 1, 0))

        reg_v = tl.load(regs_ptr + (pid_b * R64 + reg_idx)[:, None] * D64 + d_offs[None, :], mask=m_reg, other=0.0).to(tl.float32)
        tok_off = (pid_b * L64 + tok_idx)[:, None] * D64 + d_offs[None, :]
        x_v = tl.load(x_ptr + tok_off, mask=m_tok, other=0.0).to(tl.float32)
        r_v = tl.load(res_ptr + tok_off, mask=m_tok, other=0.0).to(tl.float32)

        out_v = tl.where(is_reg[:, None], reg_v, x_v + r_v)
        tl.store(out_ptr + (pid_b * Ltot64 + l_offs)[:, None] * D64 + d_offs[None, :], out_v, mask=m_out)

    @triton.jit(do_not_specialize=("sr_seed", "scale_mult"))
    def _wave7_nvfp4_bhld_single_load_128x128_kernel(
        attn_ptr,               # [B, H, L, D] strided (stride_d == 1, D % 64 == 0)
        q64_ptr,                # [64, 64] bf16 block_diag(Q16 x4)
        amax_i32_ptr,           # [1] int32 bitcast of positive fp32 amax
        next_amax_i32_ptr,      # [1] int32 accumulator
        s_global_ptr,           # [1] fp32 output global scale
        q_row_u16_ptr,          # [M_pad, C // 4] uint16
        s_row_u32_ptr,          # flat uint32 view
        q_col_u16_ptr,          # [C, M_pad // 4] uint16
        s_col_u32_ptr,          # flat uint32 view
        s_b, s_h, s_l,          # strides of attn_ptr (s_d == 1)
        M, M_pad, L, C, D,
        nc_atoms,               # C // 64
        nr_atoms,               # M_pad // 64
        sr_seed,
        scale_mult,
        USE_RHT: tl.constexpr,
        USE_SR: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        TRACK_NEXT_AMAX: tl.constexpr,
        IS_DELAYED: tl.constexpr = False,
    ):
        """1-launch coalesced strided `BHLD -> BLC` single-load `128x128` `Q64` RHT Dual-Axis NVFP4 (`FA3D wo`)!"""
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)

        M64 = tl.full((), M, tl.int64)
        Mp64 = tl.full((), M_pad, tl.int64)
        L64 = tl.full((), L, tl.int64)
        C64 = tl.full((), C, tl.int64)
        D64 = tl.full((), D, tl.int64)
        sb64 = tl.full((), s_b, tl.int64)
        sh64 = tl.full((), s_h, tl.int64)
        sl64 = tl.full((), s_l, tl.int64)
        nc64 = tl.full((), nc_atoms, tl.int64)
        nr64 = tl.full((), nr_atoms, tl.int64)
        sr_u32 = tl.full((), sr_seed, tl.uint32)
        sr_col_u32 = sr_u32 ^ tl.full((), 0x5A5A5A5A, tl.uint32)

        amax_raw = tl.cast(tl.load(amax_i32_ptr), tl.float32, bitcast=True)
        if IS_DELAYED:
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
        r_u16_stride = Mp64 // 4

        r128 = tile_r * 128 + outer128
        c128 = tile_c * 128 + outer128
        r_mask = r128 < M64
        r_out_mask = r128 < Mp64
        c_mask = c128 < C64

        b128 = r128 // L64
        l128 = r128 % L64
        row_base = b128 * sb64 + l128 * sl64

        # D % 64 == 0 => each 64-col slab lies strictly inside a single scalar head h!
        ca0 = tile_c * 2
        ca1 = tile_c * 2 + 1
        c0_start = ca0 * 64
        c1_start = ca1 * 64
        h0 = c0_start // D64
        d0 = (c0_start % D64) + idx64
        h1 = c1_start // D64
        d1 = (c1_start % D64) + idx64

        m0 = r_mask[:, None] & ((c0_start + idx64)[None, :] < C64)
        m1 = r_mask[:, None] & ((c1_start + idx64)[None, :] < C64)

        val0 = tl.load(attn_ptr + row_base[:, None] + h0 * sh64 + d0[None, :], mask=m0, other=0.0)
        val1 = tl.load(attn_ptr + row_base[:, None] + h1 * sh64 + d1[None, :], mask=m1, other=0.0)
        v0_src = val0.to(tl.bfloat16) if USE_RHT else val0.to(tl.float32)
        v1_src = val1.to(tl.bfloat16) if USE_RHT else val1.to(tl.float32)

        bm_acc = tl.zeros((128, 4), dtype=tl.float32)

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

        if TRACK_NEXT_AMAX:
            tmax = tl.max(tl.max(bm_acc, axis=1), axis=0)
            safe_max = tl.where((tmax == tmax) & (tmax < 3.4e38), tmax, 0.0)
            max_i32 = tl.cast(safe_max, tl.int32, bitcast=True)
            cur_i32 = tl.load(next_amax_i32_ptr)
            tl.atomic_max(next_amax_i32_ptr, max_i32, mask=max_i32 > cur_i32)

    @triton.jit
    def _wave7_hyena_outer_gate_mxfp8_kernel(
        h_ptr,                  # [B, C, N] contiguous
        z_ptr,                  # [B, C, N] contiguous (unused if not USE_SHORTCUT)
        v_blh_ptr,              # [B, N, C] contiguous
        shortcut_ptr,           # [C] (unused if not USE_SHORTCUT)
        out_w_ptr,              # [C]
        rstd_ptr,               # [B * N] fp32
        q_row_ptr,              # [M_pad, C] float8_e4m3fn
        s_row_u32_ptr,          # flat uint32 view of [num_r_tiles*128, num_c_tiles*4] uint8
        q_col_t_ptr,            # [C, M_pad] float8_e4m3fn (unused if not DUAL_AXIS)
        s_col_u8_ptr,           # flat uint8 view of [num_c_tiles*128, num_r_tiles*4] uint8
        M, M_pad, N, C,
        num_r_tiles,            # cdiv(M_pad, 128)
        num_c_tiles,            # cdiv(C, 128)
        eps: tl.constexpr,
        FP8_MAX: tl.constexpr,
        USE_SHORTCUT: tl.constexpr,
        DUAL_AXIS: tl.constexpr,
    ):
        """1-pass fused `HyenaND3D outer_gate + RMSNorm -> Dual-Axis SWIZZLE_32_4_4 MXFP8` (ZERO `y_blh` HBM!)."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        Mp64 = tl.full((), M_pad, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nr64 = tl.full((), num_r_tiles, tl.int64)
        nc64 = tl.full((), num_c_tiles, tl.int64)

        tile_r = pid_r32 // 4
        r_sub = pid_r32 % 4
        r_local = tl.arange(0, 32).to(tl.int64)
        outer_c = tl.arange(0, 128).to(tl.int64)
        col_swiz_base = (outer_c % 32) * 16 + (outer_c // 32) * 4

        if pid_r32 * 32 >= Mp64:
            z_u32 = tl.zeros((32,), dtype=tl.uint32)
            z_u8 = tl.zeros((128,), dtype=tl.uint8)
            for tc in range(0, num_c_tiles):
                tc64 = tl.full((), 1, tl.int64) * tc
                tl.store(s_row_u32_ptr + (tile_r * nc64 + tc64) * 128 + r_local * 4 + r_sub, z_u32)
                if DUAL_AXIS:
                    tl.store(s_col_u8_ptr + (tc64 * nr64 + tile_r) * 512 + col_swiz_base + r_sub, z_u8)
        else:
            r_offs = pid_r32 * 32 + r_local
            r_mask = r_offs < M64
            r_out_mask = r_offs < Mp64
            b_vec = r_offs // N64
            n_vec = r_offs % N64

            # Pass 1: RMSNorm variance across C (16 KB FP32 tile)
            ms = tl.zeros((32,), dtype=tl.float32)
            for tc in range(0, num_c_tiles):
                tc64 = tl.full((), 1, tl.int64) * tc
                c_offs = tc64 * 128 + outer_c
                c_mask = c_offs < C64
                m_nc = r_mask[:, None] & c_mask[None, :]
                m_cn = c_mask[:, None] & r_mask[None, :]
                off_cn = b_vec[None, :] * (C64 * N64) + c_offs[:, None] * N64 + n_vec[None, :]
                off_nc = r_offs[:, None] * C64 + c_offs[None, :]
                h = tl.trans(tl.load(h_ptr + off_cn, mask=m_cn, other=0.0).to(tl.float32))
                v = tl.load(v_blh_ptr + off_nc, mask=m_nc, other=0.0).to(tl.float32)
                if USE_SHORTCUT:
                    z = tl.trans(tl.load(z_ptr + off_cn, mask=m_cn, other=0.0).to(tl.float32))
                    s = tl.load(shortcut_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                    h_tot = h + s[None, :] * z
                else:
                    h_tot = h
                y_pre = tl.sigmoid(v) * h_tot
                ms += tl.sum(y_pre * y_pre, axis=1)

            rstd = tl.math.rsqrt(ms / C + eps)
            tl.store(rstd_ptr + r_offs, rstd, mask=r_mask)

            # Pass 2: Normalize + Dual-Axis SWIZZLE_32_4_4 MXFP8 (coalesced uint32 row scales)
            for tc in range(0, num_c_tiles):
                tc64 = tl.full((), 1, tl.int64) * tc
                c_offs = tc64 * 128 + outer_c
                c_mask = c_offs < C64
                m_nc = r_mask[:, None] & c_mask[None, :]
                m_cn = c_mask[:, None] & r_mask[None, :]
                m_out = r_out_mask[:, None] & c_mask[None, :]
                off_cn = b_vec[None, :] * (C64 * N64) + c_offs[:, None] * N64 + n_vec[None, :]
                off_nc = r_offs[:, None] * C64 + c_offs[None, :]
                h = tl.trans(tl.load(h_ptr + off_cn, mask=m_cn, other=0.0).to(tl.float32))
                v = tl.load(v_blh_ptr + off_nc, mask=m_nc, other=0.0).to(tl.float32)
                ow = tl.load(out_w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                if USE_SHORTCUT:
                    z = tl.trans(tl.load(z_ptr + off_cn, mask=m_cn, other=0.0).to(tl.float32))
                    s = tl.load(shortcut_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                    h_tot = h + s[None, :] * z
                else:
                    h_tot = h
                y = (tl.sigmoid(v) * h_tot) * rstd[:, None] * ow[None, :]

                y_3d = tl.reshape(y, (32, 4, 32))
                s_row_u8 = _e8m0_from_amax(tl.max(tl.abs(y_3d), axis=2), FP8_MAX)  # [32, 4]
                s_row_f = _e8m0_to_f32(s_row_u8)
                q_row = tl.reshape(tl.clamp(y_3d / s_row_f[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv), (32, 128))
                tl.store(q_row_ptr + off_nc, q_row, mask=m_out)

                ev, od = tl.split(tl.reshape(s_row_u8.to(tl.uint32), (32, 2, 2)))
                b0, b2 = tl.split(ev)
                b1, b3 = tl.split(od)
                tl.store(
                    s_row_u32_ptr + (tile_r * nc64 + tc64) * 128 + r_local * 4 + r_sub,
                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                )

                if DUAL_AXIS:
                    s_col_u8 = _e8m0_from_amax(tl.max(tl.abs(y), axis=0), FP8_MAX)  # [128]
                    s_col_f = _e8m0_to_f32(s_col_u8)
                    q_col = tl.clamp(y / s_col_f[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    tl.store(
                        q_col_t_ptr + c_offs[:, None] * Mp64 + r_offs[None, :],
                        tl.trans(q_col),
                        mask=c_mask[:, None] & r_out_mask[None, :],
                    )
                    tl.store(s_col_u8_ptr + (tc64 * nr64 + tile_r) * 512 + col_swiz_base + r_sub, s_col_u8)

    @triton.jit
    def _wave7_hyena_outer_gate_rstd_kernel(
        h_ptr,                  # [B, C, N]
        z_ptr,                  # [B, C, N]
        v_blh_ptr,              # [B, N, C]
        shortcut_ptr,           # [C]
        out_w_ptr,              # [C]
        rstd_ptr,               # [B * N] fp32
        s_global_row_ptr,       # [1] fp32
        s_global_col_ptr,       # [1] fp32
        M, N, C,
        eps: tl.constexpr,
        SQRT_C_OVER_MAX: tl.constexpr,
        USE_SHORTCUT: tl.constexpr,
        USE_RHT: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Stage 1 (`Q1` Hyena `wo`): `rstd` + zero-pass analytical `s_global` (`sqrt(C)*max|ow|/2688`)."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)

        r_offs = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        r_mask = r_offs < M64
        b_vec = r_offs // N64
        n_vec = r_offs % N64

        ms = tl.zeros((BLOCK_R,), dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C64
            m_nc = r_mask[:, None] & c_mask[None, :]
            m_cn = c_mask[:, None] & r_mask[None, :]
            off_cn = b_vec[None, :] * (C64 * N64) + c_offs[:, None] * N64 + n_vec[None, :]
            off_nc = r_offs[:, None] * C64 + c_offs[None, :]
            h = tl.trans(tl.load(h_ptr + off_cn, mask=m_cn, other=0.0).to(tl.float32))
            v = tl.load(v_blh_ptr + off_nc, mask=m_nc, other=0.0).to(tl.float32)
            if USE_SHORTCUT:
                z = tl.trans(tl.load(z_ptr + off_cn, mask=m_cn, other=0.0).to(tl.float32))
                s = tl.load(shortcut_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                h_tot = h + s[None, :] * z
            else:
                h_tot = h
            y_pre = tl.sigmoid(v) * h_tot
            ms += tl.sum(y_pre * y_pre, axis=1)

        rstd = tl.where(r_mask, tl.math.rsqrt(ms / C + eps), 0.0)
        tl.store(rstd_ptr + r_offs, rstd, mask=r_mask)

        if pid == 0:
            w_amax = tl.full((), 0.0, dtype=tl.float32)
            for c0 in range(0, C, BLOCK_C):
                c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
                wv = tl.load(out_w_ptr + c_offs, mask=c_offs < C64, other=0.0).to(tl.float32)
                w_amax = tl.maximum(w_amax, tl.max(tl.abs(wv), axis=0))
            sg_row = tl.maximum(w_amax * SQRT_C_OVER_MAX, 1e-12)
            sg_col = tl.maximum(w_amax * ((4.0 * SQRT_C_OVER_MAX) if USE_RHT else SQRT_C_OVER_MAX), 1e-12)
            tl.store(s_global_row_ptr, sg_row)
            tl.store(s_global_col_ptr, sg_col)

    @triton.jit
    def _wave7_hyena_outer_gate_nvfp4_128x128_kernel(
        h_ptr,                  # [B, C, N]
        z_ptr,                  # [B, C, N]
        v_blh_ptr,              # [B, N, C]
        shortcut_ptr,           # [C]
        out_w_ptr,              # [C]
        rstd_ptr,               # [B * N] fp32
        q64_ptr,                # [64, 64] bf16
        s_global_row_ptr,       # [1] fp32
        s_global_col_ptr,       # [1] fp32
        q_row_u16_ptr,          # [M_pad, C // 4] uint16
        s_row_u32_ptr,          # flat uint32 view
        q_col_u16_ptr,          # [C, M_pad // 4] uint16
        s_col_u32_ptr,          # flat uint32 view
        M, M_pad, N, C,
        nc_atoms, nr_atoms,
        USE_SHORTCUT: tl.constexpr,
        USE_RHT: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
    ):
        """Stage 2 (`Q1` Hyena `wo`): Single-load `128x128` `outer_gate + Q64 RHT + Dual-Axis NVFP4` (ZERO `y_blh`!)."""
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)

        M64 = tl.full((), M, tl.int64)
        Mp64 = tl.full((), M_pad, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nc64 = tl.full((), nc_atoms, tl.int64)
        nr64 = tl.full((), nr_atoms, tl.int64)

        sg_row = tl.load(s_global_row_ptr)
        sg_col = tl.load(s_global_col_ptr)
        inv_6s_row = 1.0 / (6.0 * sg_row)
        inv_6s_col = 1.0 / (6.0 * sg_col)

        idx64 = tl.arange(0, 64).to(tl.int64)
        if USE_RHT:
            Q64 = tl.load(q64_ptr + idx64[:, None] * 64 + idx64[None, :]).to(tl.bfloat16)

        outer128 = tl.arange(0, 128).to(tl.int64)
        swiz_u32 = (outer128 % 32) * 4 + (outer128 // 32)
        c_u16_stride = C64 // 4
        r_u16_stride = Mp64 // 4

        r128 = tile_r * 128 + outer128
        c128 = tile_c * 128 + outer128
        r_mask = r128 < M64
        r_out_mask = r128 < Mp64
        c_mask = c128 < C64
        b128 = r128 // N64
        n128 = r128 % N64

        ca0 = tile_c * 2
        ca1 = tile_c * 2 + 1
        c64_0 = ca0 * 64 + idx64
        c64_1 = ca1 * 64 + idx64
        cm0 = c64_0 < C64
        cm1 = c64_1 < C64

        rstd128 = tl.load(rstd_ptr + r128, mask=r_mask, other=0.0)
        ow0 = tl.load(out_w_ptr + c64_0, mask=cm0, other=0.0).to(tl.float32)
        ow1 = tl.load(out_w_ptr + c64_1, mask=cm1, other=0.0).to(tl.float32)

        m_nc0 = r_mask[:, None] & cm0[None, :]
        m_cn0 = cm0[:, None] & r_mask[None, :]
        off_cn0 = b128[None, :] * (C64 * N64) + c64_0[:, None] * N64 + n128[None, :]
        off_nc0 = r128[:, None] * C64 + c64_0[None, :]
        h0 = tl.trans(tl.load(h_ptr + off_cn0, mask=m_cn0, other=0.0).to(tl.float32))
        v0 = tl.load(v_blh_ptr + off_nc0, mask=m_nc0, other=0.0).to(tl.float32)
        if USE_SHORTCUT:
            z0 = tl.trans(tl.load(z_ptr + off_cn0, mask=m_cn0, other=0.0).to(tl.float32))
            s0 = tl.load(shortcut_ptr + c64_0, mask=cm0, other=0.0).to(tl.float32)
            h0 = h0 + s0[None, :] * z0
        y0_f = (tl.sigmoid(v0) * h0) * rstd128[:, None] * ow0[None, :]

        m_nc1 = r_mask[:, None] & cm1[None, :]
        m_cn1 = cm1[:, None] & r_mask[None, :]
        off_cn1 = b128[None, :] * (C64 * N64) + c64_1[:, None] * N64 + n128[None, :]
        off_nc1 = r128[:, None] * C64 + c64_1[None, :]
        h1 = tl.trans(tl.load(h_ptr + off_cn1, mask=m_cn1, other=0.0).to(tl.float32))
        v1 = tl.load(v_blh_ptr + off_nc1, mask=m_nc1, other=0.0).to(tl.float32)
        if USE_SHORTCUT:
            z1 = tl.trans(tl.load(z_ptr + off_cn1, mask=m_cn1, other=0.0).to(tl.float32))
            s1 = tl.load(shortcut_ptr + c64_1, mask=cm1, other=0.0).to(tl.float32)
            h1 = h1 + s1[None, :] * z1
        y1_f = (tl.sigmoid(v1) * h1) * rstd128[:, None] * ow1[None, :]

        v0_src = y0_f.to(tl.bfloat16) if USE_RHT else y0_f
        v1_src = y1_f.to(tl.bfloat16) if USE_RHT else y1_f
        z_u32 = tl.full((), 0, tl.uint32)

        if NEED_ROW:
            vr0 = tl.dot(v0_src, Q64, out_dtype=tl.float32) if USE_RHT else v0_src
            v3d0 = tl.reshape(vr0, (128, 4, 16))
            sb0 = tl.clamp(tl.max(tl.abs(v3d0), axis=2) * inv_6s_row, 0.0, 448.0).to(tl.float8e4nv)
            se0 = sb0.to(tl.float32) * sg_row
            ie0 = tl.where(se0 > 0.0, 1.0 / se0, 0.0)
            c16_0 = ca0 * 16 + tl.arange(0, 16).to(tl.int64)
            tl.store(
                q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_0[None, :],
                _quant_e2m1_pack64_u16(tl.reshape(v3d0 * ie0[:, :, None], (128, 64)), z_u32, z_u32, USE_SR=False, USE_PTX=USE_PTX),
                mask=r_out_mask[:, None] & (c16_0[None, :] < c_u16_stride),
            )
            tl.store(s_row_u32_ptr + (tile_r * nc64 + ca0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb0))

            if ca1 < nc64:
                vr1 = tl.dot(v1_src, Q64, out_dtype=tl.float32) if USE_RHT else v1_src
                v3d1 = tl.reshape(vr1, (128, 4, 16))
                sb1 = tl.clamp(tl.max(tl.abs(v3d1), axis=2) * inv_6s_row, 0.0, 448.0).to(tl.float8e4nv)
                se1 = sb1.to(tl.float32) * sg_row
                ie1 = tl.where(se1 > 0.0, 1.0 / se1, 0.0)
                c16_1 = ca1 * 16 + tl.arange(0, 16).to(tl.int64)
                tl.store(
                    q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_1[None, :],
                    _quant_e2m1_pack64_u16(tl.reshape(v3d1 * ie1[:, :, None], (128, 64)), z_u32, z_u32, USE_SR=False, USE_PTX=USE_PTX),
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
                sbc0 = tl.clamp(tl.max(tl.abs(c3d0), axis=2) * inv_6s_col, 0.0, 448.0).to(tl.float8e4nv)
                sec0 = sbc0.to(tl.float32) * sg_col
                iec0 = tl.where(sec0 > 0.0, 1.0 / sec0, 0.0)
                r16_0 = ra0 * 16 + tl.arange(0, 16).to(tl.int64)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_0[None, :],
                    _quant_e2m1_pack64_u16(tl.reshape(c3d0 * iec0[:, :, None], (128, 64)), z_u32, z_u32, USE_SR=False, USE_PTX=USE_PTX),
                    mask=c_mask[:, None] & (r16_0[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

            ra1 = tile_r * 2 + 1
            if ra1 < nr64:
                vc1 = tl.dot(vt_bot, Q64, out_dtype=tl.float32) if USE_RHT else vt_bot
                c3d1 = tl.reshape(vc1, (128, 4, 16))
                sbc1 = tl.clamp(tl.max(tl.abs(c3d1), axis=2) * inv_6s_col, 0.0, 448.0).to(tl.float8e4nv)
                sec1 = sbc1.to(tl.float32) * sg_col
                iec1 = tl.where(sec1 > 0.0, 1.0 / sec1, 0.0)
                r16_1 = ra1 * 16 + tl.arange(0, 16).to(tl.int64)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_1[None, :],
                    _quant_e2m1_pack64_u16(tl.reshape(c3d1 * iec1[:, :, None], (128, 64)), z_u32, z_u32, USE_SR=False, USE_PTX=USE_PTX),
                    mask=c_mask[:, None] & (r16_1[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc1))

    @triton.jit
    def _wave7_gdn2_out_norm_skip_mxfp8_d128_kernel(
        om_ptr,                 # [B, T, H, N, 128] contiguous
        v_all_ptr,              # [B, L, H, 128]
        o_pre_ptr,              # [B, R, H, 128] contiguous (unused if R == 0)
        w_ptr,                  # [128] fp32
        ds_ptr,                 # [H] fp32
        rstd_o_ptr,             # [B*T*N, H] fp32
        q_row_ptr,              # [M_pad, H*128] float8_e4m3fn
        s_row_u32_ptr,          # flat uint32 view
        q_col_t_ptr,            # [H*128, M_pad] float8_e4m3fn
        s_col_u8_ptr,           # flat uint8 view
        sv_b, sv_l,
        R, T, N, L, M, M_pad,
        num_r_tiles,
        H: tl.constexpr,
        eps: tl.constexpr,
        FP8_MAX: tl.constexpr,
        HAS_PREFIX: tl.constexpr,
        DUAL_AXIS: tl.constexpr,
    ):
        """1-pass per-head `GDN2 out_norm_skip -> Dual-Axis SWIZZLE_32_4_4 MXFP8` (`D == 128`, ZERO `out_4d` HBM!)."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        L64 = tl.full((), L, tl.int64)
        M64 = tl.full((), M, tl.int64)
        Mp64 = tl.full((), M_pad, tl.int64)
        H64 = tl.full((), H, tl.int64)
        C64 = H64 * 128
        nr64 = tl.full((), num_r_tiles, tl.int64)
        svb64 = tl.full((), sv_b, tl.int64)
        svl64 = tl.full((), sv_l, tl.int64)

        tile_r = pid_r32 // 4
        r_sub = pid_r32 % 4
        r_local = tl.arange(0, 32).to(tl.int64)
        d128 = tl.arange(0, 128).to(tl.int64)
        col_swiz_base = (d128 % 32) * 16 + (d128 // 32) * 4

        if pid_r32 * 32 >= Mp64:
            tl.store(s_row_u32_ptr + (tile_r * H64 + h) * 128 + r_local * 4 + r_sub, tl.zeros((32,), dtype=tl.uint32))
            if DUAL_AXIS:
                tl.store(s_col_u8_ptr + (h * nr64 + tile_r) * 512 + col_swiz_base + r_sub, tl.zeros((128,), dtype=tl.uint8))
        else:
            r_offs = pid_r32 * 32 + r_local
            r_mask = r_offs < M64
            r_out_mask = r_offs < Mp64
            b_vec = r_offs // L64
            l_vec = r_offs % L64
            is_pre = r_mask & (l_vec < R64)
            is_sp = r_mask & (l_vec >= R64)

            tn = tl.maximum(l_vec - R64, 0)
            t_vec = tn // N64
            n_vec = tn % N64
            bt_vec = b_vec * T64 + t_vec

            wn = tl.load(w_ptr + d128).to(tl.float32)
            ds = tl.load(ds_ptr + h).to(tl.float32)

            om_off = ((bt_vec * H64 + h) * N64 + n_vec)[:, None] * 128 + d128[None, :]
            v_off = (b_vec * svb64 + l_vec * svl64 + h * 128)[:, None] + d128[None, :]
            om = tl.load(om_ptr + om_off, mask=is_sp[:, None], other=0.0).to(tl.float32)
            vs = tl.load(v_all_ptr + v_off, mask=is_sp[:, None], other=0.0).to(tl.float32)
            z = om + ds * vs
            rstd = tl.math.rsqrt(tl.sum(z * z, axis=1) * (1.0 / 128.0) + eps)
            tl.store(rstd_o_ptr + (bt_vec * N64 + n_vec) * H64 + h, rstd, mask=is_sp)
            y_sp = z * rstd[:, None] * wn[None, :]

            if HAS_PREFIX:
                l_pre = tl.minimum(l_vec, tl.maximum(R64 - 1, 0))
                pre_off = ((b_vec * R64 + l_pre) * H64 + h)[:, None] * 128 + d128[None, :]
                y_pre = tl.load(o_pre_ptr + pre_off, mask=is_pre[:, None], other=0.0).to(tl.float32)
                y = tl.where(is_pre[:, None], y_pre, tl.where(is_sp[:, None], y_sp, 0.0))
            else:
                y = tl.where(is_sp[:, None], y_sp, 0.0)

            c_offs = h * 128 + d128
            y_3d = tl.reshape(y, (32, 4, 32))
            s_row_u8 = _e8m0_from_amax(tl.max(tl.abs(y_3d), axis=2), FP8_MAX)
            s_row_f = _e8m0_to_f32(s_row_u8)
            q_row = tl.reshape(tl.clamp(y_3d / s_row_f[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv), (32, 128))
            tl.store(q_row_ptr + r_offs[:, None] * C64 + c_offs[None, :], q_row, mask=r_out_mask[:, None])

            ev, od = tl.split(tl.reshape(s_row_u8.to(tl.uint32), (32, 2, 2)))
            b0, b2 = tl.split(ev)
            b1, b3 = tl.split(od)
            tl.store(s_row_u32_ptr + (tile_r * H64 + h) * 128 + r_local * 4 + r_sub, b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))

            if DUAL_AXIS:
                s_col_u8 = _e8m0_from_amax(tl.max(tl.abs(y), axis=0), FP8_MAX)
                s_col_f = _e8m0_to_f32(s_col_u8)
                q_col = tl.clamp(y / s_col_f[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                tl.store(q_col_t_ptr + c_offs[:, None] * Mp64 + r_offs[None, :], tl.trans(q_col), mask=r_out_mask[None, :])
                tl.store(s_col_u8_ptr + (h * nr64 + tile_r) * 512 + col_swiz_base + r_sub, s_col_u8)

    @triton.jit
    def _wave7_gdn2_out_norm_skip_nvfp4_d128_kernel(
        om_ptr,                 # [B, T, H, N, 128] contiguous
        v_all_ptr,              # [B, L, H, 128]
        o_pre_ptr,              # [B, R, H, 128] contiguous (unused if R == 0)
        w_ptr,                  # [128] fp32
        ds_ptr,                 # [H] fp32
        q64_ptr,                # [64, 64] bf16
        rstd_o_ptr,             # [B*T*N, H] fp32
        s_global_row_ptr,       # [1] fp32 (output from tile_r==0, h==0)
        s_global_col_ptr,       # [1] fp32
        q_row_u16_ptr,          # [M_pad, H*32] uint16
        s_row_u32_ptr,          # flat uint32 view
        q_col_u16_ptr,          # [H*128, M_pad // 4] uint16
        s_col_u32_ptr,          # flat uint32 view
        sv_b, sv_l,
        R, T, N, L, M, M_pad,
        nr_atoms,
        H: tl.constexpr,
        eps: tl.constexpr,
        SQRT_D_OVER_MAX: tl.constexpr,
        HAS_PREFIX: tl.constexpr,
        USE_RHT: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
    ):
        """1-stage per-head `GDN2 out_norm_skip + Q64 RHT + Dual-Axis NVFP4` (`D == 128`, ZERO `out_4d` & ZERO `amax`!)."""
        tile_r = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        L64 = tl.full((), L, tl.int64)
        M64 = tl.full((), M, tl.int64)
        Mp64 = tl.full((), M_pad, tl.int64)
        H64 = tl.full((), H, tl.int64)
        nc64 = H64 * 2
        nr64 = tl.full((), nr_atoms, tl.int64)
        svb64 = tl.full((), sv_b, tl.int64)
        svl64 = tl.full((), sv_l, tl.int64)

        d128 = tl.arange(0, 128).to(tl.int64)
        idx64 = tl.arange(0, 64).to(tl.int64)
        wn128 = tl.load(w_ptr + d128).to(tl.float32)
        ds = tl.load(ds_ptr + h).to(tl.float32)

        # Analytical per-head RMSNorm bound: |y| <= sqrt(128) * max|o_norm_w| (4x tighter than D=2048!)
        w_amax = tl.max(tl.abs(wn128), axis=0)
        sg_row = tl.maximum(w_amax * SQRT_D_OVER_MAX, 1e-12)
        sg_col = tl.maximum(w_amax * ((4.0 * SQRT_D_OVER_MAX) if USE_RHT else SQRT_D_OVER_MAX), 1e-12)
        if tile_r == 0 and h == 0:
            tl.store(s_global_row_ptr, sg_row)
            tl.store(s_global_col_ptr, sg_col)
        inv_6s_row = 1.0 / (6.0 * sg_row)
        inv_6s_col = 1.0 / (6.0 * sg_col)

        if USE_RHT:
            Q64 = tl.load(q64_ptr + idx64[:, None] * 64 + idx64[None, :]).to(tl.bfloat16)

        outer128 = tl.arange(0, 128).to(tl.int64)
        swiz_u32 = (outer128 % 32) * 4 + (outer128 // 32)
        c_u16_stride = H64 * 32
        r_u16_stride = Mp64 // 4

        # Compute exact FP32 per-head RMSNorm in two 64x128 halves -> 4 [64, 64] bf16 quadrants (32 KB, 0 spills!)
        r_top = tile_r * 128 + idx64
        rm_top = r_top < M64
        bt_top_b = r_top // L64
        l_top = r_top % L64
        is_pre_t = rm_top & (l_top < R64)
        is_sp_t = rm_top & (l_top >= R64)
        tn_t = tl.maximum(l_top - R64, 0)
        t_t = tn_t // N64
        n_t = tn_t % N64
        bt_t = bt_top_b * T64 + t_t
        om_t = tl.load(om_ptr + ((bt_t * H64 + h) * N64 + n_t)[:, None] * 128 + d128[None, :], mask=is_sp_t[:, None], other=0.0).to(tl.float32)
        vs_t = tl.load(v_all_ptr + (bt_top_b * svb64 + l_top * svl64 + h * 128)[:, None] + d128[None, :], mask=is_sp_t[:, None], other=0.0).to(tl.float32)
        z_t = om_t + ds * vs_t
        rstd_t = tl.math.rsqrt(tl.sum(z_t * z_t, axis=1) * (1.0 / 128.0) + eps)
        tl.store(rstd_o_ptr + (bt_t * N64 + n_t) * H64 + h, rstd_t, mask=is_sp_t)
        y_t = z_t * rstd_t[:, None] * wn128[None, :]
        if HAS_PREFIX:
            lp_t = tl.minimum(l_top, tl.maximum(R64 - 1, 0))
            yp_t = tl.load(o_pre_ptr + ((bt_top_b * R64 + lp_t) * H64 + h)[:, None] * 128 + d128[None, :], mask=is_pre_t[:, None], other=0.0).to(tl.float32)
            y_t = tl.where(is_pre_t[:, None], yp_t, tl.where(is_sp_t[:, None], y_t, 0.0))
        else:
            y_t = tl.where(is_sp_t[:, None], y_t, 0.0)
        yt_src = y_t.to(tl.bfloat16) if USE_RHT else y_t
        y_t0, y_t1 = tl.split(tl.permute(tl.reshape(yt_src, (64, 2, 64)), (0, 2, 1)))  # [64, 64] each

        r_bot = tile_r * 128 + 64 + idx64
        rm_bot = r_bot < M64
        bt_bot_b = r_bot // L64
        l_bot = r_bot % L64
        is_pre_b = rm_bot & (l_bot < R64)
        is_sp_b = rm_bot & (l_bot >= R64)
        tn_b = tl.maximum(l_bot - R64, 0)
        t_b = tn_b // N64
        n_b = tn_b % N64
        bt_b = bt_bot_b * T64 + t_b
        om_b = tl.load(om_ptr + ((bt_b * H64 + h) * N64 + n_b)[:, None] * 128 + d128[None, :], mask=is_sp_b[:, None], other=0.0).to(tl.float32)
        vs_b = tl.load(v_all_ptr + (bt_bot_b * svb64 + l_bot * svl64 + h * 128)[:, None] + d128[None, :], mask=is_sp_b[:, None], other=0.0).to(tl.float32)
        z_b = om_b + ds * vs_b
        rstd_b = tl.math.rsqrt(tl.sum(z_b * z_b, axis=1) * (1.0 / 128.0) + eps)
        tl.store(rstd_o_ptr + (bt_b * N64 + n_b) * H64 + h, rstd_b, mask=is_sp_b)
        y_b = z_b * rstd_b[:, None] * wn128[None, :]
        if HAS_PREFIX:
            lp_b = tl.minimum(l_bot, tl.maximum(R64 - 1, 0))
            yp_b = tl.load(o_pre_ptr + ((bt_bot_b * R64 + lp_b) * H64 + h)[:, None] * 128 + d128[None, :], mask=is_pre_b[:, None], other=0.0).to(tl.float32)
            y_b = tl.where(is_pre_b[:, None], yp_b, tl.where(is_sp_b[:, None], y_b, 0.0))
        else:
            y_b = tl.where(is_sp_b[:, None], y_b, 0.0)
        yb_src = y_b.to(tl.bfloat16) if USE_RHT else y_b
        y_b0, y_b1 = tl.split(tl.permute(tl.reshape(yb_src, (64, 2, 64)), (0, 2, 1)))  # [64, 64] each

        r128 = tile_r * 128 + outer128
        c128 = h * 128 + outer128
        r_out_mask = r128 < Mp64
        z_u32 = tl.full((), 0, tl.uint32)

        if NEED_ROW:
            v0_src = tl.reshape(tl.permute(tl.join(y_t0, y_b0), (2, 0, 1)), (128, 64))
            vr0 = tl.dot(v0_src, Q64, out_dtype=tl.float32) if USE_RHT else v0_src
            v3d0 = tl.reshape(vr0, (128, 4, 16))
            sb0 = tl.clamp(tl.max(tl.abs(v3d0), axis=2) * inv_6s_row, 0.0, 448.0).to(tl.float8e4nv)
            se0 = sb0.to(tl.float32) * sg_row
            ie0 = tl.where(se0 > 0.0, 1.0 / se0, 0.0)
            ca0 = h * 2
            c16_0 = ca0 * 16 + tl.arange(0, 16).to(tl.int64)
            tl.store(
                q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_0[None, :],
                _quant_e2m1_pack64_u16(tl.reshape(v3d0 * ie0[:, :, None], (128, 64)), z_u32, z_u32, USE_SR=False, USE_PTX=USE_PTX),
                mask=r_out_mask[:, None],
            )
            tl.store(s_row_u32_ptr + (tile_r * nc64 + ca0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb0))

            v1_src = tl.reshape(tl.permute(tl.join(y_t1, y_b1), (2, 0, 1)), (128, 64))
            vr1 = tl.dot(v1_src, Q64, out_dtype=tl.float32) if USE_RHT else v1_src
            v3d1 = tl.reshape(vr1, (128, 4, 16))
            sb1 = tl.clamp(tl.max(tl.abs(v3d1), axis=2) * inv_6s_row, 0.0, 448.0).to(tl.float8e4nv)
            se1 = sb1.to(tl.float32) * sg_row
            ie1 = tl.where(se1 > 0.0, 1.0 / se1, 0.0)
            ca1 = h * 2 + 1
            c16_1 = ca1 * 16 + tl.arange(0, 16).to(tl.int64)
            tl.store(
                q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_1[None, :],
                _quant_e2m1_pack64_u16(tl.reshape(v3d1 * ie1[:, :, None], (128, 64)), z_u32, z_u32, USE_SR=False, USE_PTX=USE_PTX),
                mask=r_out_mask[:, None],
            )
            tl.store(s_row_u32_ptr + (tile_r * nc64 + ca1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb1))

        if NEED_COL:
            vt_top = tl.reshape(tl.permute(tl.join(tl.trans(y_t0), tl.trans(y_t1)), (2, 0, 1)), (128, 64))
            vt_bot = tl.reshape(tl.permute(tl.join(tl.trans(y_b0), tl.trans(y_b1)), (2, 0, 1)), (128, 64))

            ra0 = tile_r * 2
            if ra0 < nr64:
                vc0 = tl.dot(vt_top, Q64, out_dtype=tl.float32) if USE_RHT else vt_top
                c3d0 = tl.reshape(vc0, (128, 4, 16))
                sbc0 = tl.clamp(tl.max(tl.abs(c3d0), axis=2) * inv_6s_col, 0.0, 448.0).to(tl.float8e4nv)
                sec0 = sbc0.to(tl.float32) * sg_col
                iec0 = tl.where(sec0 > 0.0, 1.0 / sec0, 0.0)
                r16_0 = ra0 * 16 + tl.arange(0, 16).to(tl.int64)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_0[None, :],
                    _quant_e2m1_pack64_u16(tl.reshape(c3d0 * iec0[:, :, None], (128, 64)), z_u32, z_u32, USE_SR=False, USE_PTX=USE_PTX),
                    mask=r16_0[None, :] < r_u16_stride,
                )
                tl.store(s_col_u32_ptr + (h * nr64 + ra0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

            ra1 = tile_r * 2 + 1
            if ra1 < nr64:
                vc1 = tl.dot(vt_bot, Q64, out_dtype=tl.float32) if USE_RHT else vt_bot
                c3d1 = tl.reshape(vc1, (128, 4, 16))
                sbc1 = tl.clamp(tl.max(tl.abs(c3d1), axis=2) * inv_6s_col, 0.0, 448.0).to(tl.float8e4nv)
                sec1 = sbc1.to(tl.float32) * sg_col
                iec1 = tl.where(sec1 > 0.0, 1.0 / sec1, 0.0)
                r16_1 = ra1 * 16 + tl.arange(0, 16).to(tl.int64)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_1[None, :],
                    _quant_e2m1_pack64_u16(tl.reshape(c3d1 * iec1[:, :, None], (128, 64)), z_u32, z_u32, USE_SR=False, USE_PTX=USE_PTX),
                    mask=r16_1[None, :] < r_u16_stride,
                )
                tl.store(s_col_u32_ptr + (h * nr64 + ra1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc1))


# =============================================================================
# 2. Public `gb300_lab::wave7_*` Custom Ops (AutocastCUDA + Non-Aliasing Fake)
# =============================================================================


def _impl_wave7_fused_rmsnorm_mxfp8_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-stage coalesced-`uint32` `(Add+)RMSNorm -> Dual-Axis SWIZZLE_32_4_4 MXFP8`."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    if has_residual:
        if residual.shape != xc.shape:
            raise ValueError(f"residual shape {tuple(residual.shape)} != x shape {tuple(xc.shape)}")
        rc = (residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual).contiguous()
    else:
        rc = xc
    wc = weight.contiguous()
    R, D = xc.shape
    if D % 32 != 0:
        raise ValueError(f"MXFP8 requires D % 32 == 0, got D={D}")
    R_pad = _pad_up(R, 32)
    out_fp8 = torch.float8_e4m3fn

    if _HAS_TRITON and xc.is_cuda and R > 0 and D > 0:
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(D, 128)
        x_sum = torch.empty((R, D), device=xc.device, dtype=target_dtype) if has_residual else torch.empty((0,), device=xc.device, dtype=target_dtype)
        y_out = torch.empty((R, D), device=xc.device, dtype=target_dtype) if write_y else torch.empty((0,), device=xc.device, dtype=target_dtype)
        rstd = torch.empty((R,), device=xc.device, dtype=torch.float32)
        q_row = torch.empty((R_pad, D), device=xc.device, dtype=out_fp8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=xc.device, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((D, R_pad), device=xc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=xc.device, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=xc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

        m8_args = (
            xc, rc, wc,
            x_sum if has_residual else xc,
            y_out if write_y else xc,
            rstd,
            q_row, s_row_u8.view(-1).view(torch.uint32),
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
        }
        if (
            R >= 16 and (R % 16 == 0) and (R_pad % 16 == 0) and (D % 16 == 0)
            and num_r_tiles > 1 and num_c_tiles > 1
            and ((xc.data_ptr() | rc.data_ptr() | wc.data_ptr()) & 15) == 0
        ):
            m8_key = (
                "rn_mxfp8", xc.device.index, xc.dtype, wc.dtype, float(eps),
                bool(has_residual), bool(write_y), bool(dual_axis),
                num_r_tiles % 16 == 0, num_c_tiles % 16 == 0,
            )
            _fast_triton_launch(_wave7_rmsnorm_mxfp8_1stage_u32_kernel, m8_key, (num_r_tiles * 4,), m8_args, m8_kw, xc.device)
        else:
            _wave7_rmsnorm_mxfp8_1stage_u32_kernel[(num_r_tiles * 4,)](*m8_args, **m8_kw)
        return x_sum, y_out, rstd, q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)

    # Exact PyTorch reference fallback (CPU or R == 0)
    if R == 0:
        x_sum = torch.empty((0, D), device=xc.device, dtype=target_dtype) if has_residual else torch.empty((0,), device=xc.device, dtype=target_dtype)
        y_out = torch.empty((0, D), device=xc.device, dtype=target_dtype) if write_y else torch.empty((0,), device=xc.device, dtype=target_dtype)
        rstd = torch.empty((0,), device=xc.device, dtype=torch.float32)
        return (
            x_sum, y_out, rstd,
            torch.empty((0, D), device=xc.device, dtype=out_fp8),
            torch.empty((0, _ceil_div(D, 128) * 4), device=xc.device, dtype=torch.float8_e8m0fnu),
            torch.empty((D, 0), device=xc.device, dtype=out_fp8) if dual_axis else torch.empty((0,), device=xc.device, dtype=out_fp8),
            torch.empty((_ceil_div(D, 128) * 128, 0), device=xc.device, dtype=torch.float8_e8m0fnu) if dual_axis else torch.empty((0,), device=xc.device, dtype=torch.float8_e8m0fnu),
        )
    if has_residual:
        x_sum = (xc.float() + rc.float()).to(dtype=target_dtype)
        sf = x_sum.float()
    else:
        x_sum = torch.empty((0,), device=xc.device, dtype=target_dtype)
        sf = xc.float()
    rstd = torch.rsqrt(sf.square().mean(dim=-1) + float(eps))
    yf = sf * rstd.unsqueeze(-1) * wc.float().unsqueeze(0)
    y_out = yf.to(dtype=target_dtype) if write_y else torch.empty((0,), device=xc.device, dtype=target_dtype)
    y_pad = F.pad(yf, (0, 0, 0, R_pad - R)) if R_pad != R else yf
    q_row, s_row = _quantize_mxfp8_axis_pytorch(y_pad, out_is_e5m2=False)
    if dual_axis:
        q_col_t, s_col = _quantize_mxfp8_axis_pytorch(y_pad.t().contiguous(), out_is_e5m2=False)
    else:
        q_col_t = torch.empty((0,), device=xc.device, dtype=out_fp8)
        s_col = torch.empty((0,), device=xc.device, dtype=torch.float8_e8m0fnu)
    return x_sum, y_out, rstd, q_row, s_row, q_col_t, s_col


@torch.library.custom_op("gb300_lab::wave7_fused_rmsnorm_mxfp8_quant_v1", mutates_args=())
def _wave7_fused_rmsnorm_mxfp8_quant_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-stage coalesced-`uint32` `(Add+)RMSNorm -> Dual-Axis SWIZZLE_32_4_4 MXFP8`."""
    return _impl_wave7_fused_rmsnorm_mxfp8_quant(x, residual, weight, eps, has_residual, write_y, dual_axis)


def _exec_rmsnorm_mxfp8_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    dual_axis: bool,
):
    if _use_eager_fastpath(x) and (not has_residual or _use_eager_fastpath(residual)):
        return _impl_wave7_fused_rmsnorm_mxfp8_quant(x, residual, weight, eps, has_residual, write_y, dual_axis)
    return _wave7_fused_rmsnorm_mxfp8_quant_v1(x, residual, weight, eps, has_residual, write_y, dual_axis)


@_wave7_fused_rmsnorm_mxfp8_quant_v1.register_fake
def _(x, residual, weight, eps, has_residual, write_y, dual_axis):
    R, D = x.shape
    R_pad = _pad_up(R, 32)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    out_dt = _resolve_cuda_compute_dtype(x)
    x_sum = torch.empty((R, D), device=x.device, dtype=out_dt) if has_residual else torch.empty((0,), device=x.device, dtype=out_dt)
    y_out = torch.empty((R, D), device=x.device, dtype=out_dt) if write_y else torch.empty((0,), device=x.device, dtype=out_dt)
    rstd = torch.empty((R,), device=x.device, dtype=torch.float32)
    q_row = torch.empty((R_pad, D), device=x.device, dtype=torch.float8_e4m3fn)
    s_row = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=x.device, dtype=torch.float8_e8m0fnu)
    q_col_t = torch.empty((D, R_pad), device=x.device, dtype=torch.float8_e4m3fn) if dual_axis else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    s_col = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=x.device, dtype=torch.float8_e8m0fnu) if dual_axis else torch.empty((0,), device=x.device, dtype=torch.float8_e8m0fnu)
    return x_sum, y_out, rstd, q_row, s_row, q_col_t, s_col


_GB300_LAB_W7_AUTOCAST_LIB = torch.library.Library("gb300_lab", "IMPL")


def _wave7_rmsnorm_mxfp8_autocast_cuda(x, residual, weight, eps, has_residual, write_y, dual_axis):
    dt = torch.get_autocast_dtype("cuda")
    x_c = _cast_cuda_autocast_fp(x, dt)
    r_c = _cast_cuda_autocast_fp(residual, dt) if has_residual else residual
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_fused_rmsnorm_mxfp8_quant_v1(x_c, r_c, weight, eps, has_residual, write_y, dual_axis)


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_fused_rmsnorm_mxfp8_quant_v1", _wave7_rmsnorm_mxfp8_autocast_cuda, "AutocastCUDA"
)


def _impl_wave7_fused_rmsnorm_nvfp4_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-pass `(Add+)RMSNorm` (+ optional BF16 `y` for `GDN2`) + Dual-Axis `Q64` RHT NVFP4 quant."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    if has_residual:
        if residual.shape != xc.shape:
            raise ValueError(f"residual shape {tuple(residual.shape)} != x shape {tuple(xc.shape)}")
        rc = (residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual).contiguous()
    else:
        rc = xc
    wc = weight.contiguous()
    R, D = xc.shape
    if D % 64 != 0:
        raise ValueError(f"NVFP4 RMSNorm requires D % 64 == 0, got D={D}")
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)

    if _HAS_TRITON and xc.is_cuda and R > 0 and D > 0:
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(D, 128)
        num_c_atoms = D // 64
        num_r_atoms = R_pad // 64 if need_col else 1

        dev = xc.device
        x_sum = torch.empty((R, D), device=dev, dtype=target_dtype) if has_residual else torch.empty((0,), device=dev, dtype=target_dtype)
        y_out = torch.empty((R, D), device=dev, dtype=target_dtype) if write_y else torch.empty((0,), device=dev, dtype=target_dtype)
        rstd = torch.empty((R,), device=dev, dtype=torch.float32)
        s_global_row = torch.empty((1,), device=dev, dtype=torch.float32)
        s_global_col = torch.empty((1,), device=dev, dtype=torch.float32)

        q_row_u8 = torch.empty((R_pad, D // 2), device=dev, dtype=torch.uint8) if need_row else _empty_sentinel(dev, torch.uint8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8) if need_row else _empty_sentinel(dev, torch.uint8)
        q_col_u8 = torch.empty((D, R_pad // 2), device=dev, dtype=torch.uint8) if need_col else _empty_sentinel(dev, torch.uint8)
        s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8) if need_col else _empty_sentinel(dev, torch.uint8)

        block_d = min(4096, triton.next_power_of_2(D))
        block_r = 4 if block_d >= 1024 else 8
        nw1 = 8 if block_d >= 1024 else 4
        s1_args = (
            xc, rc, wc,
            x_sum if has_residual else xc,
            rstd, s_global_row, s_global_col,
            R,
        )
        s1_kw = {
            "eps": float(eps), "D": D, "BLOCK_R": block_r, "BLOCK_D": block_d,
            "SQRT_D_OVER_MAX": float(math.sqrt(float(D)) / NVFP4_MAX_PRODUCT),
            "HAS_RESIDUAL": bool(has_residual), "STORE_X_SUM": bool(has_residual),
            "COMPUTE_NVFP4_SGLOB": True, "USE_RHT": bool(use_rht), "num_warps": nw1,
        }
        aligned16 = (R >= 16 and (R % 16 == 0) and (R_pad % 16 == 0) and (D % 16 == 0)
                     and ((xc.data_ptr() | rc.data_ptr() | wc.data_ptr()) & 15) == 0)
        if aligned16:
            s1_key = ("rn4_s1", dev.index, xc.dtype, wc.dtype, float(eps), D, block_r, block_d, bool(has_residual), bool(use_rht), nw1)
            _fast_triton_launch(_wave7_add_rmsnorm_stats_kernel, s1_key, (_ceil_div(R, block_r),), s1_args, s1_kw, dev)
        else:
            _wave7_add_rmsnorm_stats_kernel[(_ceil_div(R, block_r),)](*s1_args, **s1_kw)

        if need_row or need_col or write_y:
            q64_mat = get_rht64_block_diag_bf16(dev) if use_rht else xc
            use_ptx = _is_blackwell_cuda(dev)
            q_row_u16 = q_row_u8.view(torch.uint16) if need_row else (q_col_u8.view(torch.uint16) if need_col else xc)
            s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else (s_col_u8.view(-1).view(torch.uint32) if need_col else rstd)
            q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
            s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
            s2_args = (
                x_sum if has_residual else xc,
                rstd, wc, q64_mat, s_global_row, s_global_col,
                y_out if write_y else xc,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32,
                R, R_pad, D, num_c_atoms, num_r_atoms,
            )
            s2_kw = {
                "USE_RHT": bool(use_rht), "USE_PTX": use_ptx, "WRITE_Y": bool(write_y),
                "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col), "num_warps": 4,
            }
            if aligned16 and num_c_atoms > 1 and num_r_atoms > 1:
                s2_key = (
                    "rn4_s2", dev.index, xc.dtype, wc.dtype, bool(use_rht), use_ptx,
                    bool(write_y), bool(need_row), bool(need_col),
                    num_c_atoms % 16 == 0, num_r_atoms % 16 == 0,
                )
                _fast_triton_launch(_wave7_rmsnorm_nvfp4_128x128_kernel, s2_key, (num_r_tiles, num_c_tiles), s2_args, s2_kw, dev)
            else:
                _wave7_rmsnorm_nvfp4_128x128_kernel[(num_r_tiles, num_c_tiles)](*s2_args, **s2_kw)
        return (
            x_sum, y_out, rstd,
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_global_row, s_global_col,
        )

    # Pure PyTorch reference fallback
    w_amax = wc.float().abs().max() if D > 0 else torch.zeros((), device=xc.device, dtype=torch.float32)
    s_global_row = torch.clamp(w_amax * (math.sqrt(float(D)) / NVFP4_MAX_PRODUCT), min=1e-12).reshape(1)
    s_global_col = torch.clamp(w_amax * ((4.0 if use_rht else 1.0) * math.sqrt(float(D)) / NVFP4_MAX_PRODUCT), min=1e-12).reshape(1)
    if R == 0:
        num_c_tiles = _ceil_div(D, 128)
        num_c_atoms = D // 64
        x_sum = torch.empty((0, D), device=xc.device, dtype=target_dtype) if has_residual else torch.empty((0,), device=xc.device, dtype=target_dtype)
        y_out = torch.empty((0, D), device=xc.device, dtype=target_dtype) if write_y else torch.empty((0,), device=xc.device, dtype=target_dtype)
        rstd = torch.empty((0,), device=xc.device, dtype=torch.float32)
        return (
            x_sum, y_out, rstd,
            torch.empty((0, D // 2), device=xc.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0, num_c_atoms * 4), device=xc.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            torch.empty((D, 0), device=xc.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((num_c_tiles * 128, 0), device=xc.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            s_global_row, s_global_col,
        )
    if has_residual:
        x_sum = (xc.float() + rc.float()).to(dtype=target_dtype)
        sf = x_sum.float()
    else:
        x_sum = torch.empty((0,), device=xc.device, dtype=target_dtype)
        sf = xc.float()
    rstd = torch.rsqrt(sf.square().mean(dim=-1) + float(eps))
    yf = sf * rstd.unsqueeze(-1) * wc.float().unsqueeze(0)
    y_out = yf.to(dtype=target_dtype) if write_y else torch.empty((0,), device=xc.device, dtype=target_dtype)
    if not need_row and not need_col:
        return (
            x_sum, y_out, rstd,
            torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            s_global_row, s_global_col,
        )
    y_pad = F.pad(yf, (0, 0, 0, R_pad - R)) if R_pad != R else yf
    if need_row:
        yb = y_pad.view(R_pad, D // 16, 16)
        if use_rht:
            yb = yb @ get_rht16_matrix(xc.device)
        sb = torch.clamp(yb.abs().max(dim=-1).values / (6.0 * s_global_row), 0.0, 448.0).to(torch.float8_e4m3fn)
        se = sb.float() * s_global_row
        ie = torch.where(se > 0.0, 1.0 / se, torch.zeros_like(se))
        nib = _quantize_e2m1_rtn_pytorch(yb * ie.unsqueeze(-1)).view(R_pad, D // 2, 2)
        q_row = ((nib[..., 0] & 0x0F) | ((nib[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
        s_row = _to_blocked_e4m3_reference(sb)
    else:
        q_row = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
        s_row = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)
    if need_col:
        yt = y_pad.t().contiguous().view(D, R_pad // 16, 16)
        if use_rht:
            yt = yt @ get_rht16_matrix(xc.device)
        sbc = torch.clamp(yt.abs().max(dim=-1).values / (6.0 * s_global_col), 0.0, 448.0).to(torch.float8_e4m3fn)
        sec = sbc.float() * s_global_col
        iec = torch.where(sec > 0.0, 1.0 / sec, torch.zeros_like(sec))
        nibc = _quantize_e2m1_rtn_pytorch(yt * iec.unsqueeze(-1)).view(D, R_pad // 2, 2)
        q_col = ((nibc[..., 0] & 0x0F) | ((nibc[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
        s_col = _to_blocked_e4m3_reference(sbc)
    else:
        q_col = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
        s_col = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)
    return x_sum, y_out, rstd, q_row, s_row, q_col, s_col, s_global_row, s_global_col


@torch.library.custom_op("gb300_lab::wave7_fused_rmsnorm_nvfp4_quant_v1", mutates_args=())
def _wave7_fused_rmsnorm_nvfp4_quant_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-pass `(Add+)RMSNorm` (+ optional BF16 `y` for `GDN2`) + Dual-Axis `Q64` RHT NVFP4 quant."""
    return _impl_wave7_fused_rmsnorm_nvfp4_quant(x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col)


def _exec_rmsnorm_nvfp4_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
):
    if _use_eager_fastpath(x) and (not has_residual or _use_eager_fastpath(residual)):
        return _impl_wave7_fused_rmsnorm_nvfp4_quant(x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col)
    return _wave7_fused_rmsnorm_nvfp4_quant_v1(x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col)


@_wave7_fused_rmsnorm_nvfp4_quant_v1.register_fake
def _(x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col):
    R, D = x.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    num_c_atoms = D // 64
    num_r_atoms = R_pad // 64 if need_col else 1
    out_dt = _resolve_cuda_compute_dtype(x)
    x_sum = torch.empty((R, D), device=x.device, dtype=out_dt) if has_residual else torch.empty((0,), device=x.device, dtype=out_dt)
    y_out = torch.empty((R, D), device=x.device, dtype=out_dt) if write_y else torch.empty((0,), device=x.device, dtype=out_dt)
    rstd = torch.empty((R,), device=x.device, dtype=torch.float32)
    q_row = torch.empty((R_pad, D // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((D, R_pad // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    return (
        x_sum, y_out, rstd, q_row, s_row, q_col, s_col,
        torch.empty((1,), device=x.device, dtype=torch.float32),
        torch.empty((1,), device=x.device, dtype=torch.float32),
    )


def _wave7_rmsnorm_nvfp4_autocast_cuda(x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col):
    dt = torch.get_autocast_dtype("cuda")
    x_c = _cast_cuda_autocast_fp(x, dt)
    r_c = _cast_cuda_autocast_fp(residual, dt) if has_residual else residual
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_fused_rmsnorm_nvfp4_quant_v1(
            x_c, r_c, weight, eps, has_residual, write_y, use_rht, need_row, need_col
        )


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_fused_rmsnorm_nvfp4_quant_v1", _wave7_rmsnorm_nvfp4_autocast_cuda, "AutocastCUDA"
)


def _impl_wave7_nvfp4_batched3_delayed(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch packed-3 delayed Dual-Axis NVFP4 quant (`pack_mode=0`: weights, `1`: grads -> 1-GEMM wgrad+dgrad!)."""
    if x0.ndim != 2 or x1.shape != x0.shape or x2.shape != x0.shape:
        raise ValueError(f"Expected 3 identical 2D shapes, got {tuple(x0.shape)}, {tuple(x1.shape)}, {tuple(x2.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x0)
    c0 = (x0.to(dtype=target_dtype) if x0.dtype != target_dtype else x0).contiguous()
    c1 = (x1.to(dtype=target_dtype) if x1.dtype != target_dtype else x1).contiguous()
    c2 = (x2.to(dtype=target_dtype) if x2.dtype != target_dtype else x2).contiguous()
    R, C = c0.shape
    pm = int(pack_mode)
    if pm not in (0, 1):
        raise ValueError(f"Expected pack_mode in (0, 1), got {pm}")
    if pm == 0 and (R % 128 != 0 or C % 64 != 0):
        raise ValueError(f"pack_mode=0 requires R % 128 == 0 and C % 64 == 0, got {(R, C)}")
    if pm == 1 and (C % 128 != 0):
        raise ValueError(f"pack_mode=1 requires C % 128 == 0, got {(R, C)}")
    s_idx = int(site_idx)
    eff_seed = _next_wave6_sr_seed() if (use_sr and auto_sr) else int(sr_seed)

    if _HAS_TRITON and c0.is_cuda and R > 0 and C > 0 and (need_row or need_col):
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(C, 128)
        num_c_atoms = _ceil_div(C, 64)
        num_r_atoms = R_pad // 64 if need_col else 1
        dev = c0.device

        s_glob = torch.empty((1,), device=dev, dtype=torch.float32)
        if need_row:
            if pm == 0:
                qr_u8 = torch.empty((3, R_pad, C // 2), device=dev, dtype=torch.uint8)
                sr_u8 = torch.empty((3, num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8)
            else:
                qr_u8 = torch.empty((R_pad, (3 * C) // 2), device=dev, dtype=torch.uint8)
                sr_u8 = torch.empty((num_r_tiles * 128, (3 * num_c_atoms) * 4), device=dev, dtype=torch.uint8)
        else:
            qr_u8 = _empty_sentinel(dev, torch.uint8)
            sr_u8 = _empty_sentinel(dev, torch.uint8)

        if need_col:
            if pm == 0:
                qc_u8 = torch.empty((C, (3 * R_pad) // 2), device=dev, dtype=torch.uint8)
                sc_u8 = torch.empty((num_c_tiles * 128, (3 * num_r_atoms) * 4), device=dev, dtype=torch.uint8)
            else:
                qc_u8 = torch.empty((3 * C, R_pad // 2), device=dev, dtype=torch.uint8)
                sc_u8 = torch.empty(((3 * num_c_tiles) * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8)
        else:
            qc_u8 = _empty_sentinel(dev, torch.uint8)
            sc_u8 = _empty_sentinel(dev, torch.uint8)

        q64_mat = get_rht64_block_diag_bf16(dev) if use_rht else c0
        use_ptx = _is_blackwell_cuda(dev)

        qr_u16 = qr_u8.view(torch.uint16) if need_row else qc_u8.view(torch.uint16)
        sr_u32 = sr_u8.view(-1).view(torch.uint32) if need_row else sc_u8.view(-1).view(torch.uint32)
        qc_u16 = qc_u8.view(torch.uint16) if need_col else qr_u16
        sc_u32 = sc_u8.view(-1).view(torch.uint32) if need_col else sr_u32

        eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if use_sr else 0
        r_args = (
            c0, c1, c2, q64_mat, amax_ring, s_glob,
            qr_u16, sr_u32, qc_u16, sc_u32,
            R, R_pad, C, num_r_tiles, num_c_tiles, num_c_atoms, num_r_atoms,
            s_idx, eff_seed_i, float(headroom) / NVFP4_MAX_PRODUCT,
        )
        kw = {
            "PACK_MODE": pm, "USE_RHT": bool(use_rht), "USE_SR": bool(use_sr), "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
            "TRACK_NEXT_AMAX": True, "IS_DELAYED": True, "num_warps": 4,
        }
        grid = (num_r_tiles, num_c_tiles, 3)
        if (
            R >= 16 and (R % 16 == 0) and (R_pad % 16 == 0) and (C % 16 == 0)
            and num_r_tiles > 1 and num_c_tiles > 1 and num_c_atoms > 1 and num_r_atoms > 1
            and amax_ring.is_contiguous() and amax_ring.dtype == torch.int32
            and ((c0.data_ptr() | c1.data_ptr() | c2.data_ptr() | amax_ring.data_ptr()) & 15) == 0
        ):
            ck_key = (
                "b3", dev.index, c0.dtype, pm, bool(use_rht), bool(use_sr), use_ptx, bool(need_row), bool(need_col),
                num_r_tiles % 16 == 0, num_c_tiles % 16 == 0, num_c_atoms % 16 == 0, num_r_atoms % 16 == 0,
                _int_spec_tag(s_idx), _int_spec_tag(eff_seed_i),
            )
            _fast_triton_launch(_wave7_nvfp4_batched3_128x128_kernel, ck_key, grid, r_args, kw, dev)
        else:
            _wave7_nvfp4_batched3_128x128_kernel[grid](*r_args, **kw)

        return (
            qr_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            sr_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            qc_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            sc_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_glob,
        )

    # Pure PyTorch reference fallback (CPU or R == 0)
    active_f32 = amax_ring[s_idx, 4:5].view(torch.float32).to(device=c0.device)
    sg_ov = torch.where(
        active_f32 > 0.0,
        torch.clamp(active_f32 * (float(headroom) / NVFP4_MAX_PRODUCT), min=1e-12),
        torch.full_like(active_f32, 1.0 / 6.0),
    )
    if pm == 0:
        qrs, srs, post_max = [], [], 0.0
        for m_id, cm in enumerate((c0, c1, c2)):
            m_seed = (int(eff_seed) ^ ((m_id * 0x9E3779B9) & 0xFFFFFFFF)) & 0x7FFFFFFF
            qr_m, sr_m, _, _, _, pm_r = _nvfp4_single_load_pytorch_impl(
                cm, cm, 0, bool(use_rht), bool(use_sr), m_seed, bool(need_row), False, s_global_override=sg_ov
            )
            qrs.append(qr_m)
            srs.append(sr_m)
            post_max = max(post_max, pm_r)
        qr_out = torch.stack(qrs, dim=0) if need_row else torch.empty((0,), device=c0.device, dtype=torch.float4_e2m1fn_x2)
        sr_out = torch.stack(srs, dim=0) if need_row else torch.empty((0,), device=c0.device, dtype=torch.float8_e4m3fn)
        if need_col:
            w_cat = torch.cat([c0, c1, c2], dim=0)
            _, _, qc_out, sc_out, _, pm_c = _nvfp4_single_load_pytorch_impl(
                w_cat, w_cat, 0, bool(use_rht), bool(use_sr), int(eff_seed) & 0x7FFFFFFF, False, True, s_global_override=sg_ov
            )
            post_max = max(post_max, pm_c)
        else:
            qc_out = torch.empty((0,), device=c0.device, dtype=torch.float4_e2m1fn_x2)
            sc_out = torch.empty((0,), device=c0.device, dtype=torch.float8_e4m3fn)
    else:
        g_cat = torch.cat([c0, c1, c2], dim=1)
        qr_out, sr_out, qc_out, sc_out, _, post_max = _nvfp4_single_load_pytorch_impl(
            g_cat, g_cat, 0, bool(use_rht), bool(use_sr), int(eff_seed) & 0x7FFFFFFF,
            bool(need_row), bool(need_col), s_global_override=sg_ov,
        )
    post_i32 = _float_to_pos_i32(post_max)
    if post_i32 > int(amax_ring[s_idx, 5].item()):
        amax_ring[s_idx, 5] = post_i32
    return qr_out, sr_out, qc_out, sc_out, sg_ov


@torch.library.custom_op("gb300_lab::wave7_nvfp4_batched3_delayed_v1", mutates_args=("amax_ring",))
def _wave7_nvfp4_batched3_delayed_v1(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch packed-3 delayed Dual-Axis NVFP4 quant (`pack_mode=0`: weights, `1`: grads)."""
    return _impl_wave7_nvfp4_batched3_delayed(
        x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col
    )


def _exec_nvfp4_batched3_delayed(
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
):
    if _use_eager_fastpath(x0) and _use_eager_fastpath(x1) and _use_eager_fastpath(x2) and _use_eager_fastpath(amax_ring):
        return _impl_wave7_nvfp4_batched3_delayed(
            x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col
        )
    return _wave7_nvfp4_batched3_delayed_v1(
        x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col
    )


@_wave7_nvfp4_batched3_delayed_v1.register_fake
def _(x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col):
    R, C = x0.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    num_c_atoms = _ceil_div(C, 64)
    num_r_atoms = R_pad // 64 if need_col else 1
    dev = x0.device
    pm = int(pack_mode)
    if need_row:
        if pm == 0:
            qr = torch.empty((3, R_pad, C // 2), device=dev, dtype=torch.float4_e2m1fn_x2)
            sr = torch.empty((3, num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.float8_e4m3fn)
        else:
            qr = torch.empty((R_pad, (3 * C) // 2), device=dev, dtype=torch.float4_e2m1fn_x2)
            sr = torch.empty((num_r_tiles * 128, (3 * num_c_atoms) * 4), device=dev, dtype=torch.float8_e4m3fn)
    else:
        qr = torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
        sr = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
    if need_col:
        if pm == 0:
            qc = torch.empty((C, (3 * R_pad) // 2), device=dev, dtype=torch.float4_e2m1fn_x2)
            sc = torch.empty((num_c_tiles * 128, (3 * num_r_atoms) * 4), device=dev, dtype=torch.float8_e4m3fn)
        else:
            qc = torch.empty((3 * C, R_pad // 2), device=dev, dtype=torch.float4_e2m1fn_x2)
            sc = torch.empty(((3 * num_c_tiles) * 128, num_r_atoms * 4), device=dev, dtype=torch.float8_e4m3fn)
    else:
        qc = torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
        sc = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
    return qr, sr, qc, sc, torch.empty((1,), device=dev, dtype=torch.float32)


def _wave7_nvfp4_batched3_autocast_cuda(
    x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col
):
    dt = torch.get_autocast_dtype("cuda")
    x0_c = _cast_cuda_autocast_fp(x0, dt)
    x1_c = _cast_cuda_autocast_fp(x1, dt)
    x2_c = _cast_cuda_autocast_fp(x2, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_nvfp4_batched3_delayed_v1(
            x0_c, x1_c, x2_c, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col
        )


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_nvfp4_batched3_delayed_v1", _wave7_nvfp4_batched3_autocast_cuda, "AutocastCUDA"
)


def _impl_wave7_rmsnorm_bwd_asym_kv_dsum(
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
    """Zero-atomic fused AsymKV unpool-gather + RMSNorm backward + optional cross-block `dsum` residual add."""
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    wc = weight.contiguous()
    rstdc = rstd.contiguous()
    dhqc = dh_q.contiguous() if has_q else xc
    dhkc = dh_kv_k.contiguous() if has_k else xc
    dhvc = dh_kv_v.contiguous() if has_v else xc
    dsumc = (dsum.to(dtype=target_dtype) if dsum.dtype != target_dtype else dsum).contiguous() if has_dsum else xc
    M, D = xc.shape
    s = max(1, int(stride))
    H_k = (H + s - 1) // s
    W_k = (W + s - 1) // s
    L_kv = n_prefix + H * W + max(0, T - 1) * H_k * W_k

    if _HAS_TRITON and xc.is_cuda and D <= 8192 and T > 1 and s in (2, 3, 4) and M > 0:
        dx = torch.empty((M, D), device=xc.device, dtype=target_dtype)
        BLOCK_D = triton.next_power_of_2(D)
        rpp = max(1, M // 128) if M < 4096 else (16 if M <= 32768 else 32)
        n_progs = triton.cdiv(M, rpp)
        dw_part = torch.empty((n_progs, D), device=xc.device, dtype=torch.float32)
        nw = 4 if BLOCK_D <= 4096 else 16
        _wave7_rmsnorm_bwd_asym_kv_dsum_kernel[(n_progs,)](
            xc, wc, rstdc, dhqc, dhkc, dhvc, dsumc, dx, dw_part,
            M, L, L_kv, n_prefix, H, W, H_k, W_k,
            D=D, STRIDE=s, ROWS_PER_PROG=rpp, BLOCK_D=BLOCK_D,
            HAS_Q=bool(has_q), HAS_K=bool(has_k), HAS_V=bool(has_v), HAS_DSUM=bool(has_dsum),
            num_warps=nw,
        )
        return dx, dw_part.sum(dim=0).to(dtype=wc.dtype)

    dx, dw = _rmsnorm_bwd_asym_kv_v1(
        xc, wc, rstdc, dhqc, dhkc, dhvc, has_q, has_k, has_v, B, L, n_prefix, T, H, W, s
    )
    if has_dsum:
        dx = (dx.float() + dsumc.float()).to(dtype=target_dtype)
    return dx, dw


@torch.library.custom_op("gb300_lab::wave7_rmsnorm_bwd_asym_kv_dsum_v1", mutates_args=())
def _wave7_rmsnorm_bwd_asym_kv_dsum_v1(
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
    """Zero-atomic fused AsymKV unpool-gather + RMSNorm backward + optional cross-block `dsum` residual add."""
    return _impl_wave7_rmsnorm_bwd_asym_kv_dsum(
        x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
    )


def _exec_rmsnorm_bwd_asym_kv_dsum(
    x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
):
    if _use_eager_fastpath(x):
        return _impl_wave7_rmsnorm_bwd_asym_kv_dsum(
            x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
        )
    return _wave7_rmsnorm_bwd_asym_kv_dsum_v1(
        x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
    )


@_wave7_rmsnorm_bwd_asym_kv_dsum_v1.register_fake
def _(x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride):
    out_dt = _resolve_cuda_compute_dtype(x)
    return torch.empty(x.shape, device=x.device, dtype=out_dt), torch.empty(weight.shape, device=weight.device, dtype=weight.dtype)


def _wave7_rmsnorm_bwd_asym_kv_dsum_autocast_cuda(
    x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
):
    dt = torch.get_autocast_dtype("cuda")
    x_c = _cast_cuda_autocast_fp(x, dt)
    dq_c = _cast_cuda_autocast_fp(dh_q, dt) if has_q else dh_q
    dk_c = _cast_cuda_autocast_fp(dh_kv_k, dt) if has_k else dh_kv_k
    dv_c = _cast_cuda_autocast_fp(dh_kv_v, dt) if has_v else dh_kv_v
    ds_c = _cast_cuda_autocast_fp(dsum, dt) if has_dsum else dsum
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_rmsnorm_bwd_asym_kv_dsum_v1(
            x_c, weight, rstd, dq_c, dk_c, dv_c, ds_c,
            has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride,
        )


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_rmsnorm_bwd_asym_kv_dsum_v1", _wave7_rmsnorm_bwd_asym_kv_dsum_autocast_cuda, "AutocastCUDA"
)


@torch.library.custom_op("gb300_lab::wave7_fused_add_cat_prefix_v1", mutates_args=())
def _wave7_fused_add_cat_prefix_v1(regs: torch.Tensor, x_tok: torch.Tensor, res_tok: torch.Tensor) -> torch.Tensor:
    """1-pass fused `cat([regs, x_tok + res_tok], dim=1)` for `H -> G/A` register transitions."""
    target_dtype = _resolve_cuda_compute_dtype(x_tok)
    rc = _cast_cuda_autocast_fp(regs, target_dtype).contiguous()
    xc = _cast_cuda_autocast_fp(x_tok, target_dtype).contiguous()
    sc = _cast_cuda_autocast_fp(res_tok, target_dtype).contiguous()
    B, R, D = rc.shape
    L_tok = xc.shape[1]
    out = torch.empty((B, R + L_tok, D), device=xc.device, dtype=target_dtype)
    if _HAS_TRITON and xc.is_cuda and B > 0 and (R + L_tok) > 0 and D > 0:
        block_l = 16
        block_d = min(256, triton.next_power_of_2(D))
        grid = (_ceil_div(R + L_tok, block_l), _ceil_div(D, block_d), B)
        _wave7_fused_add_cat_prefix_kernel[grid](
            rc, xc, sc, out, R, L_tok, D, BLOCK_L=block_l, BLOCK_D=block_d, num_warps=4
        )
        return out
    out[:, :R] = rc
    out[:, R:] = (xc.float() + sc.float()).to(dtype=target_dtype)
    return out


@_wave7_fused_add_cat_prefix_v1.register_fake
def _(regs: torch.Tensor, x_tok: torch.Tensor, res_tok: torch.Tensor) -> torch.Tensor:
    out_dt = _resolve_cuda_compute_dtype(x_tok)
    return torch.empty((regs.shape[0], regs.shape[1] + x_tok.shape[1], regs.shape[2]), device=x_tok.device, dtype=out_dt)


def _wave7_fused_add_cat_prefix_autocast_cuda(regs, x_tok, res_tok):
    dt = torch.get_autocast_dtype("cuda")
    regs_c = _cast_cuda_autocast_fp(regs, dt)
    x_c = _cast_cuda_autocast_fp(x_tok, dt)
    r_c = _cast_cuda_autocast_fp(res_tok, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_fused_add_cat_prefix_v1(regs_c, x_c, r_c)


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_fused_add_cat_prefix_v1", _wave7_fused_add_cat_prefix_autocast_cuda, "AutocastCUDA"
)


def _fused_add_cat_prefix_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    regs, x_tok, res_tok = inputs
    ctx.R = int(regs.shape[1])
    ctx.dtypes = (regs.dtype, x_tok.dtype, res_tok.dtype)


def _fused_add_cat_prefix_bwd(ctx: Any, grad_out: torch.Tensor):
    R = ctx.R
    rdt, xdt, sdt = ctx.dtypes
    g_reg = grad_out[:, :R]
    g_tok = grad_out[:, R:]
    d_reg = (g_reg.to(dtype=rdt) if g_reg.dtype != rdt else g_reg) if ctx.needs_input_grad[0] else None
    d_x = (g_tok.to(dtype=xdt) if g_tok.dtype != xdt else g_tok) if ctx.needs_input_grad[1] else None
    d_res = (g_tok.to(dtype=sdt) if g_tok.dtype != sdt else g_tok) if ctx.needs_input_grad[2] else None
    return d_reg, d_x, d_res


_wave7_fused_add_cat_prefix_v1.register_autograd(_fused_add_cat_prefix_bwd, setup_context=_fused_add_cat_prefix_setup_ctx)


def _impl_wave7_nvfp4_bhld_quant_delayed(
    attn_bhld: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch coalesced strided `BHLD -> BLC` Dual-Axis NVFP4 quant backed by 4-step GPU `amax_ring`."""
    if attn_bhld.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, L, D] tensor, got {tuple(attn_bhld.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(attn_bhld)
    ac = attn_bhld.to(dtype=target_dtype) if (attn_bhld.is_cuda and attn_bhld.dtype != target_dtype) else attn_bhld
    if ac.stride(3) != 1:
        ac = ac.contiguous()
    B, H, L, D = ac.shape
    M = B * L
    C = H * D
    if D % 64 != 0 or C % 64 != 0:
        raise ValueError(f"BHLD NVFP4 requires D % 64 == 0, got D={D}, H={H}")
    s_idx = int(site_idx)
    R_pad = _pad_up(M, 64) if need_col else _pad_up(M, 16)
    seeded = _is_ring_site_seeded(amax_ring, s_idx)
    use_exact = bool(force_exact_amax) or (not seeded)

    if _HAS_TRITON and ac.is_cuda and M > 0 and C > 0:
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(C, 128)
        num_c_atoms = C // 64
        num_r_atoms = R_pad // 64 if need_col else 1

        s_global = torch.empty((1,), device=ac.device, dtype=torch.float32)
        q_row_u8 = torch.empty((R_pad, C // 2), device=ac.device, dtype=torch.uint8) if need_row else torch.empty((0,), device=ac.device, dtype=torch.uint8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=ac.device, dtype=torch.uint8) if need_row else torch.empty((0,), device=ac.device, dtype=torch.uint8)
        q_col_u8 = torch.empty((C, R_pad // 2), device=ac.device, dtype=torch.uint8) if need_col else torch.empty((0,), device=ac.device, dtype=torch.uint8)
        s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=ac.device, dtype=torch.uint8) if need_col else torch.empty((0,), device=ac.device, dtype=torch.uint8)

        q64_mat = get_rht64_block_diag_bf16(ac.device) if use_rht else ac
        use_ptx = _is_blackwell_cuda(ac.device)
        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

        if use_exact:
            a_flat = ac.contiguous()
            N_el = M * C
            amax_i32 = torch.zeros((1,), device=ac.device, dtype=torch.int32)
            _nvfp4_fused_amax_kernel[(min(max(1, _ceil_div(N_el, 8192)), 592),)](
                a_flat, a_flat, amax_i32, N_el, FUSE_MODE=0, BLOCK=8192, num_warps=8
            )
            scale_mult = (2.5 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
            if not force_exact_amax:
                amax_ring[s_idx, 5:6].zero_()
            _wave7_nvfp4_bhld_single_load_128x128_kernel[(num_r_tiles, num_c_tiles)](
                ac, q64_mat, amax_i32, amax_ring[s_idx, 5:6], s_global,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32,
                ac.stride(0), ac.stride(1), ac.stride(2),
                M, R_pad, L, C, D, num_c_atoms, num_r_atoms,
                0, float(scale_mult),
                USE_RHT=bool(use_rht), USE_SR=False, USE_PTX=use_ptx,
                NEED_ROW=bool(need_row), NEED_COL=bool(need_col),
                TRACK_NEXT_AMAX=not bool(force_exact_amax), IS_DELAYED=False,
                num_warps=4,
            )
            if not force_exact_amax:
                amax_ring[s_idx, :5].copy_(amax_ring[s_idx, 5:6].expand(5))
                amax_ring[s_idx, 5:6].zero_()
                if not torch.cuda.is_current_stream_capturing():
                    _mark_ring_site_seeded(amax_ring, s_idx)
        else:
            scale_mult = float(headroom) / NVFP4_MAX_PRODUCT
            bh_args = (
                ac, q64_mat, amax_ring[s_idx, 4:5], amax_ring[s_idx, 5:6], s_global,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32,
                ac.stride(0), ac.stride(1), ac.stride(2),
                M, R_pad, L, C, D, num_c_atoms, num_r_atoms,
                0, float(scale_mult),
            )
            bh_kw = {
                "USE_RHT": bool(use_rht), "USE_SR": False, "USE_PTX": use_ptx,
                "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
                "TRACK_NEXT_AMAX": True, "IS_DELAYED": True, "num_warps": 4,
            }
            if (
                M >= 16 and (M % 16 == 0) and (R_pad % 16 == 0) and (C % 16 == 0) and (D % 16 == 0)
                and L > 1
                and ac.stride(0) >= 16 and (ac.stride(0) % 16 == 0)
                and ac.stride(1) >= 16 and (ac.stride(1) % 16 == 0)
                and ac.stride(2) >= 16 and (ac.stride(2) % 16 == 0)
                and num_c_atoms > 1 and num_r_atoms > 1
                and amax_ring.is_contiguous() and amax_ring.dtype == torch.int32
                and ((ac.data_ptr() | amax_ring.data_ptr()) & 15) == 0
            ):
                bh_key = (
                    "bhld", ac.device.index, ac.dtype, bool(use_rht), use_ptx, bool(need_row), bool(need_col),
                    (s_idx & 1), L % 16 == 0, num_c_atoms % 16 == 0, num_r_atoms % 16 == 0,
                )
                _fast_triton_launch(
                    _wave7_nvfp4_bhld_single_load_128x128_kernel, bh_key, (num_r_tiles, num_c_tiles),
                    bh_args, bh_kw, ac.device,
                )
            else:
                _wave7_nvfp4_bhld_single_load_128x128_kernel[(num_r_tiles, num_c_tiles)](*bh_args, **bh_kw)

        return (
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=ac.device, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=ac.device, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=ac.device, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=ac.device, dtype=torch.float8_e4m3fn),
            s_global,
        )

    # PyTorch reference fallback (CPU / R == 0)
    a_blc = ac.transpose(1, 2).reshape(M, C).contiguous()
    if use_exact:
        qr, sr, qc, sc, sg, post_max = _nvfp4_single_load_pytorch_impl(
            a_blc, a_blc, 0, bool(use_rht), False, 0, bool(need_row), bool(need_col), s_global_override=None
        )
        if not force_exact_amax:
            amax_ring[s_idx, :5] = _float_to_pos_i32(post_max)
            amax_ring[s_idx, 5] = 0
            if post_max > 0.0:
                _mark_ring_site_seeded(amax_ring, s_idx)
        return qr, sr, qc, sc, sg
    active_f32 = amax_ring[s_idx, 4:5].view(torch.float32).to(device=ac.device)
    sg_ov = torch.where(
        active_f32 > 0.0,
        torch.clamp(active_f32 * (float(headroom) / NVFP4_MAX_PRODUCT), min=1e-12),
        torch.full_like(active_f32, 1.0 / 6.0),
    )
    qr, sr, qc, sc, sg, post_max = _nvfp4_single_load_pytorch_impl(
        a_blc, a_blc, 0, bool(use_rht), False, 0, bool(need_row), bool(need_col), s_global_override=sg_ov
    )
    post_i32 = _float_to_pos_i32(post_max)
    if post_i32 > int(amax_ring[s_idx, 5].item()):
        amax_ring[s_idx, 5] = post_i32
    return qr, sr, qc, sc, sg


@torch.library.custom_op("gb300_lab::wave7_nvfp4_bhld_quant_delayed_v1", mutates_args=("amax_ring",))
def _wave7_nvfp4_bhld_quant_delayed_v1(
    attn_bhld: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch coalesced strided `BHLD -> BLC` Dual-Axis NVFP4 quant backed by 4-step GPU `amax_ring`."""
    return _impl_wave7_nvfp4_bhld_quant_delayed(
        attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax
    )


def _exec_nvfp4_bhld_quant_delayed(
    attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax
):
    if _use_eager_fastpath(attn_bhld) and _use_eager_fastpath(amax_ring):
        return _impl_wave7_nvfp4_bhld_quant_delayed(
            attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax
        )
    return _wave7_nvfp4_bhld_quant_delayed_v1(
        attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax
    )


@_wave7_nvfp4_bhld_quant_delayed_v1.register_fake
def _(attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax):
    B, H, L, D = attn_bhld.shape
    M = B * L
    C = H * D
    R_pad = _pad_up(M, 64) if need_col else _pad_up(M, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    num_c_atoms = C // 64
    num_r_atoms = R_pad // 64 if need_col else 1
    q_row = torch.empty((R_pad, C // 2), device=attn_bhld.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=attn_bhld.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=attn_bhld.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=attn_bhld.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((C, R_pad // 2), device=attn_bhld.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=attn_bhld.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=attn_bhld.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=attn_bhld.device, dtype=torch.float8_e4m3fn)
    return q_row, s_row, q_col, s_col, torch.empty((1,), device=attn_bhld.device, dtype=torch.float32)


def _wave7_nvfp4_bhld_autocast_cuda(attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax):
    dt = torch.get_autocast_dtype("cuda")
    a_c = _cast_cuda_autocast_fp(attn_bhld, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_nvfp4_bhld_quant_delayed_v1(
            a_c, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax
        )


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_nvfp4_bhld_quant_delayed_v1", _wave7_nvfp4_bhld_autocast_cuda, "AutocastCUDA"
)


def _impl_wave7_hyena_outer_gate_mxfp8_quant(
    h_in: torch.Tensor,
    z_in: torch.Tensor,
    v_blh: torch.Tensor,
    shortcut: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    use_shortcut: bool,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass fused `HyenaND3D outer_gate + RMSNorm -> Dual-Axis MXFP8` (zero `y_blh` HBM!)."""
    target_dtype = _resolve_cuda_compute_dtype(h_in)
    hc = _cast_cuda_autocast_fp(h_in, target_dtype).contiguous()
    zc = _cast_cuda_autocast_fp(z_in, target_dtype).contiguous() if use_shortcut else hc
    vc = _cast_cuda_autocast_fp(v_blh, target_dtype).contiguous()
    sc = shortcut.contiguous()
    owc = out_norm_w.contiguous()
    B, C = hc.shape[0], hc.shape[1]
    N = math.prod(hc.shape[2:])
    M = B * N
    M_pad = _pad_up(M, 32)
    out_fp8 = torch.float8_e4m3fn

    if _HAS_TRITON and hc.is_cuda and M > 0 and C > 0 and (C % 32 == 0):
        num_r_tiles = _ceil_div(M_pad, 128)
        num_c_tiles = _ceil_div(C, 128)
        rstd = torch.empty((B, N), device=hc.device, dtype=torch.float32)
        q_row = torch.empty((M_pad, C), device=hc.device, dtype=out_fp8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=hc.device, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, M_pad), device=hc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=hc.device, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=hc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((0,), device=hc.device, dtype=torch.uint8)

        _wave7_hyena_outer_gate_mxfp8_kernel[(num_r_tiles * 4,)](
            hc.view(B, C, N), zc.view(B, C, N), vc.view(B, N, C), sc, owc,
            rstd.view(-1), q_row, s_row_u8.view(-1).view(torch.uint32),
            q_col_t if dual_axis else q_row,
            s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
            M, M_pad, N, C, num_r_tiles, num_c_tiles,
            eps=float(eps), FP8_MAX=FP8_E4M3_MAX,
            USE_SHORTCUT=bool(use_shortcut), DUAL_AXIS=bool(dual_axis),
            num_warps=8,
        )
        return rstd, q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)

    # PyTorch reference fallback
    if M == 0:
        num_c_tiles = _ceil_div(C, 128)
        return (
            torch.empty((B, N), device=hc.device, dtype=torch.float32),
            torch.empty((0, C), device=hc.device, dtype=out_fp8),
            torch.empty((0, num_c_tiles * 4), device=hc.device, dtype=torch.float8_e8m0fnu),
            torch.empty((C, 0), device=hc.device, dtype=out_fp8) if dual_axis else torch.empty((0,), device=hc.device, dtype=out_fp8),
            torch.empty((num_c_tiles * 128, 0), device=hc.device, dtype=torch.float8_e8m0fnu) if dual_axis else torch.empty((0,), device=hc.device, dtype=torch.float8_e8m0fnu),
        )
    hf = hc.view(B, C, N).transpose(1, 2).float()
    if use_shortcut:
        hf = hf + sc.float().view(1, 1, C) * zc.view(B, C, N).transpose(1, 2).float()
    y_pre = torch.sigmoid(vc.view(B, N, C).float()) * hf
    rstd = torch.rsqrt(y_pre.square().mean(dim=-1) + float(eps))
    yf = (y_pre * rstd.unsqueeze(-1) * owc.float().view(1, 1, C)).reshape(M, C)
    y_pad = F.pad(yf, (0, 0, 0, M_pad - M)) if M_pad != M else yf
    q_row, s_row = _quantize_mxfp8_axis_pytorch(y_pad, out_is_e5m2=False)
    if dual_axis:
        q_col_t, s_col = _quantize_mxfp8_axis_pytorch(y_pad.t().contiguous(), out_is_e5m2=False)
    else:
        q_col_t = torch.empty((0,), device=hc.device, dtype=out_fp8)
        s_col = torch.empty((0,), device=hc.device, dtype=torch.float8_e8m0fnu)
    return rstd, q_row, s_row, q_col_t, s_col


@torch.library.custom_op("gb300_lab::wave7_hyena_outer_gate_mxfp8_quant_v1", mutates_args=())
def _wave7_hyena_outer_gate_mxfp8_quant_v1(
    h_in: torch.Tensor,
    z_in: torch.Tensor,
    v_blh: torch.Tensor,
    shortcut: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    use_shortcut: bool,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass fused `HyenaND3D outer_gate + RMSNorm -> Dual-Axis MXFP8` (zero `y_blh` HBM!)."""
    return _impl_wave7_hyena_outer_gate_mxfp8_quant(h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, dual_axis)


def _exec_hyena_outer_gate_mxfp8_quant(h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, dual_axis):
    if _use_eager_fastpath(h_in) and _use_eager_fastpath(v_blh):
        return _impl_wave7_hyena_outer_gate_mxfp8_quant(h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, dual_axis)
    return _wave7_hyena_outer_gate_mxfp8_quant_v1(h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, dual_axis)


@_wave7_hyena_outer_gate_mxfp8_quant_v1.register_fake
def _(h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, dual_axis):
    B, C = h_in.shape[0], h_in.shape[1]
    N = math.prod(h_in.shape[2:])
    M = B * N
    M_pad = _pad_up(M, 32)
    num_r_tiles = _ceil_div(M_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    return (
        torch.empty((B, N), device=h_in.device, dtype=torch.float32),
        torch.empty((M_pad, C), device=h_in.device, dtype=torch.float8_e4m3fn),
        torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=h_in.device, dtype=torch.float8_e8m0fnu),
        torch.empty((C, M_pad), device=h_in.device, dtype=torch.float8_e4m3fn) if dual_axis else torch.empty((0,), device=h_in.device, dtype=torch.float8_e4m3fn),
        torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=h_in.device, dtype=torch.float8_e8m0fnu) if dual_axis else torch.empty((0,), device=h_in.device, dtype=torch.float8_e8m0fnu),
    )


def _wave7_hyena_outer_gate_mxfp8_autocast_cuda(h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, dual_axis):
    dt = torch.get_autocast_dtype("cuda")
    h_c = _cast_cuda_autocast_fp(h_in, dt)
    z_c = _cast_cuda_autocast_fp(z_in, dt) if use_shortcut else z_in
    v_c = _cast_cuda_autocast_fp(v_blh, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_hyena_outer_gate_mxfp8_quant_v1(h_c, z_c, v_c, shortcut, out_norm_w, eps, use_shortcut, dual_axis)


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_hyena_outer_gate_mxfp8_quant_v1", _wave7_hyena_outer_gate_mxfp8_autocast_cuda, "AutocastCUDA"
)


def _impl_wave7_hyena_outer_gate_nvfp4_quant(
    h_in: torch.Tensor,
    z_in: torch.Tensor,
    v_blh: torch.Tensor,
    shortcut: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    use_shortcut: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-pass fused `HyenaND3D outer_gate + RMSNorm -> Q64 RHT Dual-Axis NVFP4` (zero `y_blh` HBM!)."""
    target_dtype = _resolve_cuda_compute_dtype(h_in)
    hc = _cast_cuda_autocast_fp(h_in, target_dtype).contiguous()
    zc = _cast_cuda_autocast_fp(z_in, target_dtype).contiguous() if use_shortcut else hc
    vc = _cast_cuda_autocast_fp(v_blh, target_dtype).contiguous()
    sc = shortcut.contiguous()
    owc = out_norm_w.contiguous()
    B, C = hc.shape[0], hc.shape[1]
    N = math.prod(hc.shape[2:])
    M = B * N
    M_pad = _pad_up(M, 64) if need_col else _pad_up(M, 16)

    if _HAS_TRITON and hc.is_cuda and M > 0 and C > 0 and (C % 64 == 0):
        num_r_tiles = _ceil_div(M_pad, 128)
        num_c_tiles = _ceil_div(C, 128)
        num_c_atoms = C // 64
        num_r_atoms = M_pad // 64 if need_col else 1

        dev = hc.device
        rstd = torch.empty((B, N), device=dev, dtype=torch.float32)
        s_glob_row = torch.empty((1,), device=dev, dtype=torch.float32)
        s_glob_col = torch.empty((1,), device=dev, dtype=torch.float32)
        q_row_u8 = torch.empty((M_pad, C // 2), device=dev, dtype=torch.uint8) if need_row else _empty_sentinel(dev, torch.uint8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8) if need_row else _empty_sentinel(dev, torch.uint8)
        q_col_u8 = torch.empty((C, M_pad // 2), device=dev, dtype=torch.uint8) if need_col else _empty_sentinel(dev, torch.uint8)
        s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8) if need_col else _empty_sentinel(dev, torch.uint8)

        hv = hc.view(B, C, N)
        zv = zc.view(B, C, N)
        vv = vc.view(B, N, C)
        rstd_f = rstd.view(-1)
        aligned_h = (M >= 16 and (M % 16 == 0) and (M_pad % 16 == 0) and (N % 16 == 0) and (C % 16 == 0)
                     and ((hc.data_ptr() | zc.data_ptr() | vc.data_ptr() | sc.data_ptr() | owc.data_ptr()) & 15) == 0)
        hr_args = (hv, zv, vv, sc, owc, rstd_f, s_glob_row, s_glob_col, M, N, C)
        hr_kw = {
            "eps": float(eps), "SQRT_C_OVER_MAX": float(math.sqrt(float(C)) / NVFP4_MAX_PRODUCT),
            "USE_SHORTCUT": bool(use_shortcut), "USE_RHT": bool(use_rht),
            "BLOCK_R": 32, "BLOCK_C": 128, "num_warps": 4,
        }
        if aligned_h:
            hr_key = ("hy4_s1", dev.index, hc.dtype, zc.dtype, vc.dtype, sc.dtype, owc.dtype, float(eps), C, bool(use_shortcut), bool(use_rht))
            _fast_triton_launch(_wave7_hyena_outer_gate_rstd_kernel, hr_key, (_ceil_div(M, 32),), hr_args, hr_kw, dev)
        else:
            _wave7_hyena_outer_gate_rstd_kernel[(_ceil_div(M, 32),)](*hr_args, **hr_kw)

        q64_mat = get_rht64_block_diag_bf16(dev) if use_rht else hc
        use_ptx = _is_blackwell_cuda(dev)
        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
        hq_args = (
            hv, zv, vv, sc, owc, rstd_f, q64_mat, s_glob_row, s_glob_col,
            q_row_u16, s_row_u32, q_col_u16, s_col_u32,
            M, M_pad, N, C, num_c_atoms, num_r_atoms,
        )
        hq_kw = {
            "USE_SHORTCUT": bool(use_shortcut), "USE_RHT": bool(use_rht), "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col), "num_warps": 8,
        }
        if aligned_h and num_c_atoms > 1 and num_r_atoms > 1:
            hq_key = (
                "hy4_s2", dev.index, hc.dtype, zc.dtype, vc.dtype, sc.dtype, owc.dtype, bool(use_shortcut), bool(use_rht), use_ptx,
                bool(need_row), bool(need_col), num_c_atoms % 16 == 0, num_r_atoms % 16 == 0,
            )
            _fast_triton_launch(_wave7_hyena_outer_gate_nvfp4_128x128_kernel, hq_key, (num_r_tiles, num_c_tiles), hq_args, hq_kw, dev)
        else:
            _wave7_hyena_outer_gate_nvfp4_128x128_kernel[(num_r_tiles, num_c_tiles)](*hq_args, **hq_kw)
        return (
            rstd,
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_glob_row, s_glob_col,
        )

    # PyTorch reference fallback (NVFP4)
    w_amax = owc.float().abs().max() if C > 0 else torch.zeros((), device=hc.device, dtype=torch.float32)
    sg_row = torch.clamp(w_amax * (math.sqrt(float(C)) / NVFP4_MAX_PRODUCT), min=1e-12).reshape(1)
    sg_col = torch.clamp(w_amax * ((4.0 if use_rht else 1.0) * math.sqrt(float(C)) / NVFP4_MAX_PRODUCT), min=1e-12).reshape(1)
    if M == 0:
        num_c_tiles = _ceil_div(C, 128)
        num_c_atoms = C // 64
        return (
            torch.empty((B, N), device=hc.device, dtype=torch.float32),
            torch.empty((0, C // 2), device=hc.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=hc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0, num_c_atoms * 4), device=hc.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=hc.device, dtype=torch.float8_e4m3fn),
            torch.empty((C, 0), device=hc.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=hc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((num_c_tiles * 128, 0), device=hc.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=hc.device, dtype=torch.float8_e4m3fn),
            sg_row, sg_col,
        )
    hf = hc.view(B, C, N).transpose(1, 2).float()
    if use_shortcut:
        hf = hf + sc.float().view(1, 1, C) * zc.view(B, C, N).transpose(1, 2).float()
    y_pre = torch.sigmoid(vc.view(B, N, C).float()) * hf
    rstd = torch.rsqrt(y_pre.square().mean(dim=-1) + float(eps))
    yf = (y_pre * rstd.unsqueeze(-1) * owc.float().view(1, 1, C)).reshape(M, C)
    yf_pad = F.pad(yf, (0, 0, 0, M_pad - M)) if M_pad != M else yf
    qr, sr, _, _, _, _ = _nvfp4_single_load_pytorch_impl(yf_pad, yf_pad, 0, bool(use_rht), False, 0, bool(need_row), False, s_global_override=sg_row)
    _, _, qc, sc_o, _, _ = _nvfp4_single_load_pytorch_impl(yf_pad, yf_pad, 0, bool(use_rht), False, 0, False, bool(need_col), s_global_override=sg_col)
    return rstd, qr, sr, qc, sc_o, sg_row, sg_col


@torch.library.custom_op("gb300_lab::wave7_hyena_outer_gate_nvfp4_quant_v1", mutates_args=())
def _wave7_hyena_outer_gate_nvfp4_quant_v1(
    h_in: torch.Tensor,
    z_in: torch.Tensor,
    v_blh: torch.Tensor,
    shortcut: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    use_shortcut: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-pass fused `HyenaND3D outer_gate + RMSNorm -> Q64 RHT Dual-Axis NVFP4` (zero `y_blh` HBM!)."""
    return _impl_wave7_hyena_outer_gate_nvfp4_quant(
        h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col
    )


def _exec_hyena_outer_gate_nvfp4_quant(h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col):
    if _use_eager_fastpath(h_in) and _use_eager_fastpath(v_blh):
        return _impl_wave7_hyena_outer_gate_nvfp4_quant(
            h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col
        )
    return _wave7_hyena_outer_gate_nvfp4_quant_v1(
        h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col
    )


@_wave7_hyena_outer_gate_nvfp4_quant_v1.register_fake
def _(h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col):
    B, C = h_in.shape[0], h_in.shape[1]
    N = math.prod(h_in.shape[2:])
    M = B * N
    M_pad = _pad_up(M, 64) if need_col else _pad_up(M, 16)
    num_r_tiles = _ceil_div(M_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    num_c_atoms = C // 64
    num_r_atoms = M_pad // 64 if need_col else 1
    return (
        torch.empty((B, N), device=h_in.device, dtype=torch.float32),
        torch.empty((M_pad, C // 2), device=h_in.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=h_in.device, dtype=torch.float4_e2m1fn_x2),
        torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=h_in.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=h_in.device, dtype=torch.float8_e4m3fn),
        torch.empty((C, M_pad // 2), device=h_in.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=h_in.device, dtype=torch.float4_e2m1fn_x2),
        torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=h_in.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=h_in.device, dtype=torch.float8_e4m3fn),
        torch.empty((1,), device=h_in.device, dtype=torch.float32),
        torch.empty((1,), device=h_in.device, dtype=torch.float32),
    )


def _wave7_hyena_outer_gate_nvfp4_autocast_cuda(h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col):
    dt = torch.get_autocast_dtype("cuda")
    h_c = _cast_cuda_autocast_fp(h_in, dt)
    z_c = _cast_cuda_autocast_fp(z_in, dt) if use_shortcut else z_in
    v_c = _cast_cuda_autocast_fp(v_blh, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_hyena_outer_gate_nvfp4_quant_v1(
            h_c, z_c, v_c, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col
        )


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_hyena_outer_gate_nvfp4_quant_v1", _wave7_hyena_outer_gate_nvfp4_autocast_cuda, "AutocastCUDA"
)


def _impl_wave7_gdn2_out_norm_skip_mxfp8_quant(
    o_mem: torch.Tensor,
    v_all: torch.Tensor,
    o_pre: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    R: int,
    eps: float,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass per-head `GDN2 out_norm_skip -> Dual-Axis MXFP8` (`D == 128`, zero `out_4d` HBM!)."""
    target_dtype = _resolve_cuda_compute_dtype(o_mem)
    omc = _cast_cuda_autocast_fp(o_mem, target_dtype).contiguous()
    vc = _cast_cuda_autocast_fp(v_all, target_dtype)
    if vc.stride(3) != 1 or vc.stride(2) != vc.shape[3]:
        vc = vc.contiguous()
    opc = _cast_cuda_autocast_fp(o_pre, target_dtype).contiguous() if R > 0 else omc
    wc = o_norm_w.float().contiguous()
    dsc = d_skip.float().contiguous()
    B, T, H, N, D = omc.shape
    L = R + T * N
    M = B * L
    C = H * D
    M_pad = _pad_up(M, 32)
    out_fp8 = torch.float8_e4m3fn

    if _HAS_TRITON and omc.is_cuda and D == 128 and M > 0:
        num_r_tiles = _ceil_div(M_pad, 128)
        rstd_o = torch.empty((B * T * N, H), device=omc.device, dtype=torch.float32)
        q_row = torch.empty((M_pad, C), device=omc.device, dtype=out_fp8)
        s_row_u8 = torch.empty((num_r_tiles * 128, H * 4), device=omc.device, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, M_pad), device=omc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((H * 128, num_r_tiles * 4), device=omc.device, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=omc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((0,), device=omc.device, dtype=torch.uint8)

        _wave7_gdn2_out_norm_skip_mxfp8_d128_kernel[(num_r_tiles * 4, H)](
            omc, vc, opc, wc, dsc, rstd_o, q_row, s_row_u8.view(-1).view(torch.uint32),
            q_col_t if dual_axis else q_row,
            s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
            vc.stride(0), vc.stride(1), R, T, N, L, M, M_pad, num_r_tiles,
            H=H, eps=float(eps), FP8_MAX=FP8_E4M3_MAX,
            HAS_PREFIX=(R > 0), DUAL_AXIS=bool(dual_axis), num_warps=4,
        )
        return rstd_o, q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)

    # PyTorch reference fallback (CPU or D != 128)
    if M == 0:
        num_c_tiles = _ceil_div(C, 128)
        return (
            torch.empty((B * T * N, H), device=omc.device, dtype=torch.float32),
            torch.empty((0, C), device=omc.device, dtype=out_fp8),
            torch.empty((0, num_c_tiles * 4), device=omc.device, dtype=torch.float8_e8m0fnu),
            torch.empty((C, 0), device=omc.device, dtype=out_fp8) if dual_axis else torch.empty((0,), device=omc.device, dtype=out_fp8),
            torch.empty((num_c_tiles * 128, 0), device=omc.device, dtype=torch.float8_e8m0fnu) if dual_axis else torch.empty((0,), device=omc.device, dtype=torch.float8_e8m0fnu),
        )
    v_sp = vc[:, R:].view(B, T, N, H, D).permute(0, 1, 3, 2, 4).float()
    z = omc.float() + dsc.view(1, 1, H, 1, 1) * v_sp
    rstd_5d = torch.rsqrt(z.square().mean(dim=-1) + float(eps))  # [B, T, H, N]
    rstd_o = rstd_5d.permute(0, 1, 3, 2).reshape(B * T * N, H).contiguous()
    y_sp = (z * rstd_5d.unsqueeze(-1) * wc.view(1, 1, 1, 1, D)).permute(0, 1, 3, 2, 4).reshape(B, T * N, H, D)
    y_4d = torch.cat([opc.float(), y_sp], dim=1) if R > 0 else y_sp
    y_2d = y_4d.reshape(M, C)
    y_pad = F.pad(y_2d, (0, 0, 0, M_pad - M)) if M_pad != M else y_2d
    q_row, s_row = _quantize_mxfp8_axis_pytorch(y_pad, out_is_e5m2=False)
    if dual_axis:
        q_col_t, s_col = _quantize_mxfp8_axis_pytorch(y_pad.t().contiguous(), out_is_e5m2=False)
    else:
        q_col_t = torch.empty((0,), device=omc.device, dtype=out_fp8)
        s_col = torch.empty((0,), device=omc.device, dtype=torch.float8_e8m0fnu)
    return rstd_o, q_row, s_row, q_col_t, s_col


@torch.library.custom_op("gb300_lab::wave7_gdn2_out_norm_skip_mxfp8_quant_v1", mutates_args=())
def _wave7_gdn2_out_norm_skip_mxfp8_quant_v1(
    o_mem: torch.Tensor,
    v_all: torch.Tensor,
    o_pre: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    R: int,
    eps: float,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass per-head `GDN2 out_norm_skip -> Dual-Axis MXFP8` (`D == 128`, zero `out_4d` HBM!)."""
    return _impl_wave7_gdn2_out_norm_skip_mxfp8_quant(o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, dual_axis)


def _exec_gdn2_out_norm_skip_mxfp8_quant(o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, dual_axis):
    if _use_eager_fastpath(o_mem) and _use_eager_fastpath(v_all):
        return _impl_wave7_gdn2_out_norm_skip_mxfp8_quant(o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, dual_axis)
    return _wave7_gdn2_out_norm_skip_mxfp8_quant_v1(o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, dual_axis)


@_wave7_gdn2_out_norm_skip_mxfp8_quant_v1.register_fake
def _(o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, dual_axis):
    B, T, H, N, D = o_mem.shape
    M = B * (R + T * N)
    C = H * D
    M_pad = _pad_up(M, 32)
    num_r_tiles = _ceil_div(M_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    return (
        torch.empty((B * T * N, H), device=o_mem.device, dtype=torch.float32),
        torch.empty((M_pad, C), device=o_mem.device, dtype=torch.float8_e4m3fn),
        torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=o_mem.device, dtype=torch.float8_e8m0fnu),
        torch.empty((C, M_pad), device=o_mem.device, dtype=torch.float8_e4m3fn) if dual_axis else torch.empty((0,), device=o_mem.device, dtype=torch.float8_e4m3fn),
        torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=o_mem.device, dtype=torch.float8_e8m0fnu) if dual_axis else torch.empty((0,), device=o_mem.device, dtype=torch.float8_e8m0fnu),
    )


def _wave7_gdn2_out_mxfp8_autocast_cuda(o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, dual_axis):
    dt = torch.get_autocast_dtype("cuda")
    om_c = _cast_cuda_autocast_fp(o_mem, dt)
    v_c = _cast_cuda_autocast_fp(v_all, dt)
    op_c = _cast_cuda_autocast_fp(o_pre, dt) if R > 0 else o_pre
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_gdn2_out_norm_skip_mxfp8_quant_v1(om_c, v_c, op_c, o_norm_w, d_skip, R, eps, dual_axis)


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_gdn2_out_norm_skip_mxfp8_quant_v1", _wave7_gdn2_out_mxfp8_autocast_cuda, "AutocastCUDA"
)


def _impl_wave7_gdn2_out_norm_skip_nvfp4_quant(
    o_mem: torch.Tensor,
    v_all: torch.Tensor,
    o_pre: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    R: int,
    eps: float,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-stage per-head `GDN2 out_norm_skip + Q64 RHT + Dual-Axis NVFP4` (`D == 128`, zero `out_4d` & zero `amax`!)."""
    target_dtype = _resolve_cuda_compute_dtype(o_mem)
    omc = _cast_cuda_autocast_fp(o_mem, target_dtype).contiguous()
    vc = _cast_cuda_autocast_fp(v_all, target_dtype)
    if vc.stride(3) != 1 or vc.stride(2) != vc.shape[3]:
        vc = vc.contiguous()
    opc = _cast_cuda_autocast_fp(o_pre, target_dtype).contiguous() if R > 0 else omc
    wc = o_norm_w.float().contiguous()
    dsc = d_skip.float().contiguous()
    B, T, H, N, D = omc.shape
    L = R + T * N
    M = B * L
    C = H * D
    M_pad = _pad_up(M, 64) if need_col else _pad_up(M, 16)

    if _HAS_TRITON and omc.is_cuda and D == 128 and M > 0:
        num_r_tiles = _ceil_div(M_pad, 128)
        num_r_atoms = M_pad // 64 if need_col else 1
        rstd_o = torch.empty((B * T * N, H), device=omc.device, dtype=torch.float32)
        sg_row = torch.empty((1,), device=omc.device, dtype=torch.float32)
        sg_col = torch.empty((1,), device=omc.device, dtype=torch.float32)
        q_row_u8 = torch.empty((M_pad, C // 2), device=omc.device, dtype=torch.uint8) if need_row else torch.empty((0,), device=omc.device, dtype=torch.uint8)
        s_row_u8 = torch.empty((num_r_tiles * 128, (H * 2) * 4), device=omc.device, dtype=torch.uint8) if need_row else torch.empty((0,), device=omc.device, dtype=torch.uint8)
        q_col_u8 = torch.empty((C, M_pad // 2), device=omc.device, dtype=torch.uint8) if need_col else torch.empty((0,), device=omc.device, dtype=torch.uint8)
        s_col_u8 = torch.empty((H * 128, num_r_atoms * 4), device=omc.device, dtype=torch.uint8) if need_col else torch.empty((0,), device=omc.device, dtype=torch.uint8)

        q64_mat = get_rht64_block_diag_bf16(omc.device) if use_rht else omc
        use_ptx = _is_blackwell_cuda(omc.device)
        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

        _wave7_gdn2_out_norm_skip_nvfp4_d128_kernel[(num_r_tiles, H)](
            omc, vc, opc, wc, dsc, q64_mat, rstd_o, sg_row, sg_col,
            q_row_u16, s_row_u32, q_col_u16, s_col_u32,
            vc.stride(0), vc.stride(1), R, T, N, L, M, M_pad, num_r_atoms,
            H=H, eps=float(eps), SQRT_D_OVER_MAX=float(math.sqrt(128.0) / NVFP4_MAX_PRODUCT),
            HAS_PREFIX=(R > 0), USE_RHT=bool(use_rht), USE_PTX=use_ptx,
            NEED_ROW=bool(need_row), NEED_COL=bool(need_col), num_warps=8,
        )
        return (
            rstd_o,
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=omc.device, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=omc.device, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=omc.device, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=omc.device, dtype=torch.float8_e4m3fn),
            sg_row, sg_col,
        )

    # PyTorch reference fallback (GDN2 NVFP4)
    w_amax = wc.abs().max() if D > 0 else torch.zeros((), device=omc.device, dtype=torch.float32)
    sg_row = torch.clamp(w_amax * (math.sqrt(float(D)) / NVFP4_MAX_PRODUCT), min=1e-12).reshape(1)
    sg_col = torch.clamp(w_amax * ((4.0 if use_rht else 1.0) * math.sqrt(float(D)) / NVFP4_MAX_PRODUCT), min=1e-12).reshape(1)
    if M == 0:
        num_c_tiles = _ceil_div(C, 128)
        num_c_atoms = C // 64
        return (
            torch.empty((B * T * N, H), device=omc.device, dtype=torch.float32),
            torch.empty((0, C // 2), device=omc.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=omc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0, num_c_atoms * 4), device=omc.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=omc.device, dtype=torch.float8_e4m3fn),
            torch.empty((C, 0), device=omc.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=omc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((num_c_tiles * 128, 0), device=omc.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=omc.device, dtype=torch.float8_e4m3fn),
            sg_row, sg_col,
        )
    v_sp = vc[:, R:].view(B, T, N, H, D).permute(0, 1, 3, 2, 4).float()
    z = omc.float() + dsc.view(1, 1, H, 1, 1) * v_sp
    rstd_5d = torch.rsqrt(z.square().mean(dim=-1) + float(eps))
    rstd_o = rstd_5d.permute(0, 1, 3, 2).reshape(B * T * N, H).contiguous()
    y_sp = (z * rstd_5d.unsqueeze(-1) * wc.view(1, 1, 1, 1, D)).permute(0, 1, 3, 2, 4).reshape(B, T * N, H, D)
    y_4d = torch.cat([opc.float(), y_sp], dim=1) if R > 0 else y_sp
    y_2d = y_4d.reshape(M, C)
    y_pad = F.pad(y_2d, (0, 0, 0, M_pad - M)) if M_pad != M else y_2d
    qr, sr, _, _, _, _ = _nvfp4_single_load_pytorch_impl(y_pad, y_pad, 0, bool(use_rht), False, 0, bool(need_row), False, s_global_override=sg_row)
    _, _, qc, sc_o, _, _ = _nvfp4_single_load_pytorch_impl(y_pad, y_pad, 0, bool(use_rht), False, 0, False, bool(need_col), s_global_override=sg_col)
    return rstd_o, qr, sr, qc, sc_o, sg_row, sg_col


@torch.library.custom_op("gb300_lab::wave7_gdn2_out_norm_skip_nvfp4_quant_v1", mutates_args=())
def _wave7_gdn2_out_norm_skip_nvfp4_quant_v1(
    o_mem: torch.Tensor,
    v_all: torch.Tensor,
    o_pre: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    R: int,
    eps: float,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-stage per-head `GDN2 out_norm_skip + Q64 RHT + Dual-Axis NVFP4` (`D == 128`, zero `out_4d` & zero `amax`!)."""
    return _impl_wave7_gdn2_out_norm_skip_nvfp4_quant(
        o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col
    )


def _exec_gdn2_out_norm_skip_nvfp4_quant(o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col):
    if _use_eager_fastpath(o_mem) and _use_eager_fastpath(v_all):
        return _impl_wave7_gdn2_out_norm_skip_nvfp4_quant(
            o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col
        )
    return _wave7_gdn2_out_norm_skip_nvfp4_quant_v1(
        o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col
    )


@_wave7_gdn2_out_norm_skip_nvfp4_quant_v1.register_fake
def _(o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col):
    B, T, H, N, D = o_mem.shape
    M = B * (R + T * N)
    C = H * D
    M_pad = _pad_up(M, 64) if need_col else _pad_up(M, 16)
    num_r_tiles = _ceil_div(M_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    num_c_atoms = C // 64
    num_r_atoms = M_pad // 64 if need_col else 1
    return (
        torch.empty((B * T * N, H), device=o_mem.device, dtype=torch.float32),
        torch.empty((M_pad, C // 2), device=o_mem.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=o_mem.device, dtype=torch.float4_e2m1fn_x2),
        torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=o_mem.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=o_mem.device, dtype=torch.float8_e4m3fn),
        torch.empty((C, M_pad // 2), device=o_mem.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=o_mem.device, dtype=torch.float4_e2m1fn_x2),
        torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=o_mem.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=o_mem.device, dtype=torch.float8_e4m3fn),
        torch.empty((1,), device=o_mem.device, dtype=torch.float32),
        torch.empty((1,), device=o_mem.device, dtype=torch.float32),
    )


def _wave7_gdn2_out_nvfp4_autocast_cuda(o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col):
    dt = torch.get_autocast_dtype("cuda")
    om_c = _cast_cuda_autocast_fp(o_mem, dt)
    v_c = _cast_cuda_autocast_fp(v_all, dt)
    op_c = _cast_cuda_autocast_fp(o_pre, dt) if R > 0 else o_pre
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_gdn2_out_norm_skip_nvfp4_quant_v1(
            om_c, v_c, op_c, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col
        )


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_gdn2_out_norm_skip_nvfp4_quant_v1", _wave7_gdn2_out_nvfp4_autocast_cuda, "AutocastCUDA"
)


# -----------------------------------------------------------------------------
# Zero-Dispatch Eager Fast-Path Helpers (eliminates Grace ARM CPU custom_op
# trampoline & mutates_args overhead in eager / DDP; compiles via custom_op!)
# -----------------------------------------------------------------------------


def _exec_rotate_amax_ring(amax_ring: torch.Tensor, need_bwd: bool = True) -> None:
    if (not need_bwd) or _is_checkpoint_recomputing():
        return
    if _use_eager_fastpath(amax_ring):
        n_sites = int(amax_ring.shape[0])
        if (
            (n_sites & (n_sites - 1) == 0)
            and n_sites > 0
            and amax_ring.is_contiguous()
            and amax_ring.dtype == torch.int32
            and ((amax_ring.data_ptr() & 15) == 0)
        ):
            _fast_triton_launch(
                _rotate_amax_ring_kernel,
                ("rot", amax_ring.device.index, n_sites),
                (1,),
                (amax_ring,),
                {"N_SITES": n_sites, "num_warps": 1},
                amax_ring.device,
            )
            return
    _nvfp4_rotate_amax_ring_v1(amax_ring)


def _exec_mxfp8_quant_swizzled(x: torch.Tensor, out_is_e5m2: bool, dual_axis: bool):
    if _use_eager_fastpath(x) and x.shape[0] > 0 and x.shape[1] > 0:
        xc = x.contiguous()
        R, C = xc.shape
        R_pad = _pad_up(R, 32)
        out_dtype = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(C, 128)
        q_row = torch.empty((R_pad, C), device=xc.device, dtype=out_dtype)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=xc.device, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, R_pad), device=xc.device, dtype=out_dtype)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=xc.device, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=xc.device, dtype=out_dtype)
            s_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)
        _mxfp8_quant_swizzled_kernel[(num_r_tiles, num_c_tiles)](
            xc, q_row, s_row_u8.view(-1),
            q_col_t if dual_axis else q_row,
            s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
            R, R_pad, C, num_r_tiles, num_c_tiles,
            FP8_MAX=(57344.0 if out_is_e5m2 else FP8_E4M3_MAX),
            OUT_IS_E5M2=bool(out_is_e5m2),
            DUAL_AXIS=bool(dual_axis),
            num_warps=4,
        )
        return q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)
    return quantize_mxfp8_swizzled(x, out_is_e5m2, dual_axis)


def _exec_nvfp4_single_load_delayed(
    x: torch.Tensor,
    empty: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool = False,
):
    if _use_eager_fastpath(x) and _use_eager_fastpath(amax_ring) and x.shape[0] > 0 and x.shape[1] > 0 and (need_row or need_col):
        target_dtype = _resolve_cuda_compute_dtype(x)
        xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
        R, C = xc.shape
        s_idx = int(site_idx)
        eff_seed = _next_wave6_sr_seed() if (use_sr and auto_sr) else int(sr_seed)
        seeded = _is_ring_site_seeded(amax_ring, s_idx)
        if (not force_exact_amax) and seeded:
            dev = xc.device
            R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
            num_r_tiles = _ceil_div(R_pad, 128)
            num_c_tiles = _ceil_div(C, 128)
            num_c_atoms = _ceil_div(C, 64)
            num_r_atoms = R_pad // 64 if need_col else 1
            s_global = torch.empty((1,), device=dev, dtype=torch.float32)
            q_row_u8 = torch.empty((R_pad, C // 2), device=dev, dtype=torch.uint8) if need_row else _empty_sentinel(dev, torch.uint8)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8) if need_row else _empty_sentinel(dev, torch.uint8)
            q_col_u8 = torch.empty((C, R_pad // 2), device=dev, dtype=torch.uint8) if need_col else _empty_sentinel(dev, torch.uint8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8) if need_col else _empty_sentinel(dev, torch.uint8)
            q64_mat = get_rht64_block_diag_bf16(dev) if use_rht else xc
            use_ptx = _is_blackwell_cuda(dev)
            q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
            s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
            q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
            s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
            a_in = amax_ring[s_idx, 4:5]
            a_next = amax_ring[s_idx, 5:6]
            eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if use_sr else 0
            sl_args = (
                xc, xc, q64_mat, a_in, a_next, s_global,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32,
                R, R_pad, C, num_c_atoms, num_r_atoms,
                eff_seed_i, float(headroom) / NVFP4_MAX_PRODUCT,
            )
            sl_kw = {
                "FUSE_MODE": 0, "USE_RHT": bool(use_rht), "USE_SR": bool(use_sr), "USE_PTX": use_ptx,
                "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
                "TRACK_NEXT_AMAX": True, "IS_DELAYED": True, "num_warps": 4,
            }
            if (
                R >= 16 and (R % 16 == 0) and (R_pad % 16 == 0) and (C % 16 == 0)
                and num_c_atoms > 1 and num_r_atoms > 1
                and amax_ring.is_contiguous() and amax_ring.dtype == torch.int32
                and ((xc.data_ptr() | amax_ring.data_ptr()) & 15) == 0
            ):
                sl_key = (
                    "sl1", dev.index, xc.dtype, bool(use_rht), bool(use_sr), use_ptx, bool(need_row), bool(need_col),
                    (s_idx & 1), num_c_atoms % 16 == 0, num_r_atoms % 16 == 0, _int_spec_tag(eff_seed_i),
                )
                _fast_triton_launch(_nvfp4_single_load_128x128_kernel, sl_key, (num_r_tiles, num_c_tiles), sl_args, sl_kw, dev)
            else:
                _nvfp4_single_load_128x128_kernel[(num_r_tiles, num_c_tiles)](*sl_args, **sl_kw)
            return (
                q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else _empty_sentinel(dev, torch.float4_e2m1fn_x2),
                s_row_u8.view(torch.float8_e4m3fn) if need_row else _empty_sentinel(dev, torch.float8_e4m3fn),
                q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else _empty_sentinel(dev, torch.float4_e2m1fn_x2),
                s_col_u8.view(torch.float8_e4m3fn) if need_col else _empty_sentinel(dev, torch.float8_e4m3fn),
                s_global,
            )
        N = R * C
        amax_i32 = torch.zeros((1,), device=xc.device, dtype=torch.int32)
        _nvfp4_fused_amax_kernel[(min(max(1, _ceil_div(N, 8192)), 592),)](
            xc, xc, amax_i32, N, FUSE_MODE=0, BLOCK=8192, num_warps=8
        )
        scale_mult = (2.5 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
        if not force_exact_amax:
            amax_ring[s_idx, 5:6].zero_()
        res = _launch_single_load_cuda(
            xc, xc, amax_i32, amax_ring[s_idx, 5:6], scale_mult,
            0, bool(use_rht), bool(use_sr), eff_seed,
            bool(need_row), bool(need_col), not bool(force_exact_amax), is_delayed=False,
        )
        if not force_exact_amax:
            amax_ring[s_idx, :5].copy_(amax_ring[s_idx, 5:6].expand(5))
            amax_ring[s_idx, 5:6].zero_()
            if not torch.cuda.is_current_stream_capturing():
                _mark_ring_site_seeded(amax_ring, s_idx)
        return res
    return _nvfp4_single_load_delayed_v1(
        x, empty, amax_ring, site_idx, headroom, 0,
        use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax,
    )


def _exec_nvfp4_single_load_dual(
    x: torch.Tensor,
    empty: torch.Tensor,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
):
    if _use_eager_fastpath(x) and x.shape[0] > 0 and x.shape[1] > 0 and (need_row or need_col):
        target_dtype = _resolve_cuda_compute_dtype(x)
        xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
        N = xc.shape[0] * xc.shape[1]
        amax_i32 = torch.zeros((1,), device=xc.device, dtype=torch.int32)
        _nvfp4_fused_amax_kernel[(min(max(1, _ceil_div(N, 8192)), 592),)](
            xc, xc, amax_i32, N, FUSE_MODE=0, BLOCK=8192, num_warps=8
        )
        scale_mult = (2.5 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
        return _launch_single_load_cuda(
            xc, xc, amax_i32, amax_i32, scale_mult,
            0, bool(use_rht), bool(use_sr), int(sr_seed),
            bool(need_row), bool(need_col), False, is_delayed=False,
        )
    return _nvfp4_single_load_dual_v1(x, empty, 0, use_rht, use_sr, sr_seed, need_row, need_col)


def _exec_rmsnorm_bwd_multi(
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
    if _use_eager_fastpath(x) and x.shape[1] <= 8192 and x.shape[0] > 0:
        target_dtype = _resolve_cuda_compute_dtype(x)
        xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
        wc = weight.contiguous()
        dy1c = dy1.contiguous()
        dy2c = dy2.contiguous() if has_dy2 else dy1c
        dy3c = dy3.contiguous() if has_dy3 else dy1c
        dy4c = dy4.contiguous() if has_dy4 else dy1c
        dsumc = dsum.contiguous() if has_dsum else dy1c
        rstdc = rstd.contiguous()
        N, D = xc.shape
        dx = torch.empty((N, D), device=xc.device, dtype=target_dtype)
        BLOCK_D = triton.next_power_of_2(D)
        rpp = max(1, N // 128) if N < 4096 else (16 if N <= 32768 else 32)
        n_progs = triton.cdiv(N, rpp)
        dw_part = torch.empty((n_progs, D), device=xc.device, dtype=torch.float32)
        nw = 4 if BLOCK_D <= 4096 else 16
        rb_args = (xc, wc, dy1c, dy2c, dy3c, dy4c, dsumc, rstdc, dx, dw_part, N)
        rb_kw = {
            "D": D, "ROWS_PER_PROG": rpp, "BLOCK_D": BLOCK_D,
            "HAS_DY2": has_dy2, "HAS_DY3": has_dy3, "HAS_DY4": has_dy4, "HAS_DSUM": has_dsum,
            "num_warps": nw,
        }
        if (
            N >= 16 and (N % 16 == 0)
            and ((xc.data_ptr() | wc.data_ptr() | dy1c.data_ptr() | dy2c.data_ptr() | dy3c.data_ptr() | dy4c.data_ptr() | dsumc.data_ptr() | rstdc.data_ptr()) & 15) == 0
        ):
            rb_key = (
                "rnbwd", xc.device.index, xc.dtype, wc.dtype, dy1c.dtype, dy2c.dtype, dy3c.dtype, dy4c.dtype, dsumc.dtype, rstdc.dtype,
                D, rpp, BLOCK_D, bool(has_dy2), bool(has_dy3), bool(has_dy4), bool(has_dsum), nw,
            )
            _fast_triton_launch(_rmsnorm_bwd_multi_kernel, rb_key, (n_progs,), rb_args, rb_kw, xc.device)
        else:
            _rmsnorm_bwd_multi_kernel[(n_progs,)](*rb_args, **rb_kw)
        return dx, dw_part.sum(dim=0).to(dtype=wc.dtype)
    return _rmsnorm_bwd_multi_v1(x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum)


# =============================================================================
# 3. Differentiable Autograd Primitives (`L2` Pure Lossless + `Q1` NVFP4)
# =============================================================================


class _Wave7AddRMSNormSharedQKVMXFP8Fn(torch.autograd.Function):
    """`L2` Pure-Lossless Fused `(Add+)RMSNorm1 + Shared-QKV MXFP8` (3x quant amortization + cross-block residual!)."""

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
        need_dx: bool,
        need_dres: bool,
        need_dnw: bool,
        need_dwq: bool,
        need_dwk: bool,
        need_dwv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        orig_shape = x_in.shape
        prefix = orig_shape[:-1]
        D = orig_shape[-1]
        M = x_in.numel() // D
        has_res = res_in is not None
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_any_dw = bool(need_dwq or need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_any_dw)
        empty = _empty_sentinel(x_in.device, x_in.dtype) if _use_eager_fastpath(x_in) else x_in.new_empty((0,))

        with torch.amp.autocast("cuda", enabled=False):
            x_2d = x_in.reshape(M, D)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            if has_res:
                assert res_in is not None
                res_2d = res_in.reshape(M, D)
                if not res_2d.is_contiguous():
                    res_2d = res_2d.contiguous()
            else:
                res_2d = empty
            x_sum_raw, y_out, rstd, h_row, sh_row, h_col_t, sh_col = _exec_rmsnorm_mxfp8_quant(
                x_2d, res_2d, norm_w, float(eps), has_res, bool(return_y), need_any_dw
            )
            x_eff = x_sum_raw if has_res else x_2d
            wq_row, swq_row, wq_col_t, swq_col = _exec_mxfp8_quant_swizzled(wq, False, need_dh)
            wk_row, swk_row, wk_col_t, swk_col = _exec_mxfp8_quant_swizzled(wk, False, need_dh)
            wv_row, swv_row, wv_col_t, swv_col = _exec_mxfp8_quant_swizzled(wv, False, need_dh)

            q = _mxfp8_scaled_mm(h_row, sh_row, wq_row.t(), swq_row)
            k = _mxfp8_scaled_mm(h_row, sh_row, wk_row.t(), swk_row)
            v = _mxfp8_scaled_mm(h_row, sh_row, wv_row.t(), swv_row)
            if q.shape[0] != M:
                q = q.narrow(0, 0, M)
                k = k.narrow(0, 0, M)
                v = v.narrow(0, 0, M)

            x_sum_v = x_sum_raw.view(orig_shape) if has_res else x_sum_raw
            y_out_v = y_out.view(orig_shape) if return_y else y_out
            q_v = q.view(*prefix, wq.shape[0])
            k_v = k.view(*prefix, wk.shape[0])
            v_v = v.view(*prefix, wv.shape[0])

        if not return_y:
            ctx.mark_non_differentiable(y_out_v)
        if not has_res:
            ctx.mark_non_differentiable(x_sum_v)

        if need_bwd:
            ctx.save_for_backward(
                x_eff if need_dh else empty,
                norm_w if need_dh else empty,
                rstd if need_dh else empty,
                h_col_t if need_any_dw else empty,
                sh_col if need_any_dw else empty,
                wq_col_t if need_dh else empty,
                swq_col if need_dh else empty,
                wk_col_t if need_dh else empty,
                swk_col if need_dh else empty,
                wv_col_t if need_dh else empty,
                swv_col if need_dh else empty,
            )
            ctx.meta = (
                orig_shape, M, has_res, bool(return_y),
                x_in.dtype, res_in.dtype if has_res else x_in.dtype,
                norm_w.dtype, wq.dtype, wk.dtype, wv.dtype,
            )
        return x_sum_v, y_out_v, q_v, k_v, v_v

    @staticmethod
    def backward(ctx: Any, grad_x_sum, grad_y_aux, grad_q, grad_k, grad_v):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dres = bool(ctx.needs_input_grad[1])
        need_dnw = bool(ctx.needs_input_grad[2])
        need_dwq = bool(ctx.needs_input_grad[3])
        need_dwk = bool(ctx.needs_input_grad[4])
        need_dwv = bool(ctx.needs_input_grad[5])
        need_dh = need_dx or need_dres or need_dnw
        if not (need_dh or need_dwq or need_dwk or need_dwv):
            return (None,) * 14

        (x_eff, norm_w, rstd, h_col_t, sh_col, wq_col_t, swq_col, wk_col_t, swk_col, wv_col_t, swv_col) = ctx.saved_tensors
        orig_shape, M, has_res, return_y, x_dt, res_dt, nw_dt, wq_dt, wk_dt, wv_dt = ctx.meta

        dx = dres = dnw = dwq = dwk = dwv = None
        dh_terms: list[torch.Tensor] = []

        with torch.amp.autocast("cuda", enabled=False):
            if grad_q is not None and (need_dh or need_dwq):
                gq_2d = grad_q.reshape(M, -1)
                if not gq_2d.is_contiguous():
                    gq_2d = gq_2d.contiguous()
                dq_row, sdq_row, dq_col_t, sdq_col = _exec_mxfp8_quant_swizzled(gq_2d, False, need_dwq)
                if need_dh:
                    dh_q = _mxfp8_scaled_mm(dq_row, sdq_row, wq_col_t.t(), swq_col)
                    dh_terms.append(dh_q.narrow(0, 0, M) if dh_q.shape[0] != M else dh_q)
                if need_dwq:
                    dwq = _mxfp8_wgrad_mm(dq_col_t, sdq_col, h_col_t, sh_col, wq_dt)
            if grad_k is not None and (need_dh or need_dwk):
                gk_2d = grad_k.reshape(M, -1)
                if not gk_2d.is_contiguous():
                    gk_2d = gk_2d.contiguous()
                dk_row, sdk_row, dk_col_t, sdk_col = _exec_mxfp8_quant_swizzled(gk_2d, False, need_dwk)
                if need_dh:
                    dh_k = _mxfp8_scaled_mm(dk_row, sdk_row, wk_col_t.t(), swk_col)
                    dh_terms.append(dh_k.narrow(0, 0, M) if dh_k.shape[0] != M else dh_k)
                if need_dwk:
                    dwk = _mxfp8_wgrad_mm(dk_col_t, sdk_col, h_col_t, sh_col, wk_dt)
            if grad_v is not None and (need_dh or need_dwv):
                gv_2d = grad_v.reshape(M, -1)
                if not gv_2d.is_contiguous():
                    gv_2d = gv_2d.contiguous()
                dv_row, sdv_row, dv_col_t, sdv_col = _exec_mxfp8_quant_swizzled(gv_2d, False, need_dwv)
                if need_dh:
                    dh_v = _mxfp8_scaled_mm(dv_row, sdv_row, wv_col_t.t(), swv_col)
                    dh_terms.append(dh_v.narrow(0, 0, M) if dh_v.shape[0] != M else dh_v)
                if need_dwv:
                    dwv = _mxfp8_wgrad_mm(dv_col_t, sdv_col, h_col_t, sh_col, wv_dt)
            if need_dh and return_y and grad_y_aux is not None and grad_y_aux.numel() > 0:
                dh_terms.append(grad_y_aux.reshape(M, -1).contiguous())

            if need_dh:
                has_gx = grad_x_sum is not None
                gx_2d = grad_x_sum.reshape(M, -1) if has_gx else None
                if len(dh_terms) > 0:
                    dy1 = dh_terms[0]
                    dy2 = dh_terms[1] if len(dh_terms) > 1 else dy1
                    dy3 = dh_terms[2] if len(dh_terms) > 2 else dy1
                    dy4 = dh_terms[3] if len(dh_terms) > 3 else dy1
                    if gx_2d is not None:
                        gx_arg = (gx_2d.to(dtype=dy1.dtype) if gx_2d.dtype != dy1.dtype else gx_2d)
                        if not gx_arg.is_contiguous():
                            gx_arg = gx_arg.contiguous()
                    else:
                        gx_arg = dy1
                    dx_sum, dnw_raw = _exec_rmsnorm_bwd_multi(
                        x_eff, norm_w, dy1, dy2, dy3, dy4, gx_arg, rstd,
                        len(dh_terms) > 1, len(dh_terms) > 2, len(dh_terms) > 3, has_gx,
                    )
                else:
                    dx_sum = gx_2d.contiguous() if gx_2d is not None else torch.zeros_like(x_eff)
                    dnw_raw = torch.zeros_like(norm_w)

                if need_dx:
                    dx = (dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum).view(orig_shape)
                if need_dres and has_res:
                    dres = (dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum).view(orig_shape)
                if need_dnw:
                    dnw = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 8


class _Wave7AddRMSNormAsymKVQKVMXFP8Fn(torch.autograd.Function):
    """`L2` Pure-Lossless Fused `(Add+)RMSNorm1 + AsymKV-FA3D MXFP8` (fuses cross-block residual into AsymKV!)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        res_2d: torch.Tensor | None,
        norm_w: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        B: int, L: int, n_prefix: int, T: int, H: int, W: int, stride: int,
        eps: float,
        need_dx: bool, need_dres: bool, need_dnw: bool, need_dwq: bool, need_dwk: bool, need_dwv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        has_res = res_2d is not None
        s = max(1, int(stride))
        H_k = (H + s - 1) // s
        W_k = (W + s - 1) // s
        L_kv = n_prefix + H * W + max(0, T - 1) * H_k * W_k
        M_kv = B * L_kv
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_dw_kv = bool(need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_dwq or need_dw_kv)
        empty = x_2d.new_empty((0,))

        with torch.amp.autocast("cuda", enabled=False):
            x_sum_raw, _, rstd, h_row, sh_row, h_col_t, sh_col = _exec_rmsnorm_mxfp8_quant(
                x_2d, res_2d if has_res else empty, norm_w, float(eps), has_res, False, bool(need_dwq)
            )
            x_eff = x_sum_raw if has_res else x_2d
            hkv_row, shkv_row, hkv_col_t, shkv_col = _asym_kv_pool_mxfp8_quant_v1(
                x_eff, rstd, norm_w, B, L, n_prefix, T, H, W, s, need_dw_kv
            )
            wq_row, swq_row, wq_col_t, swq_col = _exec_mxfp8_quant_swizzled(wq, False, need_dh)
            wk_row, swk_row, wk_col_t, swk_col = _exec_mxfp8_quant_swizzled(wk, False, need_dh)
            wv_row, swv_row, wv_col_t, swv_col = _exec_mxfp8_quant_swizzled(wv, False, need_dh)

            q = _mxfp8_scaled_mm(h_row, sh_row, wq_row.t(), swq_row)
            k = _mxfp8_scaled_mm(hkv_row, shkv_row, wk_row.t(), swk_row)
            v = _mxfp8_scaled_mm(hkv_row, shkv_row, wv_row.t(), swv_row)
            if q.shape[0] != M:
                q = q.narrow(0, 0, M)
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
                wk_col_t if need_dh else empty,
                swk_col if need_dh else empty,
                wv_col_t if need_dh else empty,
                swv_col if need_dh else empty,
            )
            ctx.meta = (
                M, M_kv, B, L, n_prefix, T, H, W, s, has_res,
                x_2d.dtype, res_2d.dtype if has_res else x_2d.dtype,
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
            return (None,) * 20

        (x_eff, norm_w, rstd, h_col_t, sh_col, hkv_col_t, shkv_col, wq_col_t, swq_col, wk_col_t, swk_col, wv_col_t, swv_col) = ctx.saved_tensors
        M, M_kv, B, L, n_prefix, T, H, W, s, has_res, x_dt, res_dt, nw_dt, wq_dt, wk_dt, wv_dt = ctx.meta

        dx = dres = dnw = dwq = dwk = dwv = None
        dh_q = dh_kv_k = dh_kv_v = None

        with torch.amp.autocast("cuda", enabled=False):
            if grad_q is not None and (need_dh or need_dwq):
                dq_row, sdq_row, dq_col_t, sdq_col = _exec_mxfp8_quant_swizzled(grad_q.contiguous(), False, need_dwq)
                if need_dh:
                    dh_q = _mxfp8_scaled_mm(dq_row, sdq_row, wq_col_t.t(), swq_col)
                    if dh_q.shape[0] != M:
                        dh_q = dh_q.narrow(0, 0, M)
                if need_dwq:
                    dwq = _mxfp8_wgrad_mm(dq_col_t, sdq_col, h_col_t, sh_col, wq_dt)
            if grad_k is not None and (need_dh or need_dwk):
                dk_row, sdk_row, dk_col_t, sdk_col = _exec_mxfp8_quant_swizzled(grad_k.contiguous(), False, need_dwk)
                if need_dh:
                    dh_kv_k = _mxfp8_scaled_mm(dk_row, sdk_row, wk_col_t.t(), swk_col)
                    if dh_kv_k.shape[0] != M_kv:
                        dh_kv_k = dh_kv_k.narrow(0, 0, M_kv)
                if need_dwk:
                    dwk = _mxfp8_wgrad_mm(dk_col_t, sdk_col, hkv_col_t, shkv_col, wk_dt)
            if grad_v is not None and (need_dh or need_dwv):
                dv_row, sdv_row, dv_col_t, sdv_col = _exec_mxfp8_quant_swizzled(grad_v.contiguous(), False, need_dwv)
                if need_dh:
                    dh_kv_v = _mxfp8_scaled_mm(dv_row, sdv_row, wv_col_t.t(), swv_col)
                    if dh_kv_v.shape[0] != M_kv:
                        dh_kv_v = dh_kv_v.narrow(0, 0, M_kv)
                if need_dwv:
                    dwv = _mxfp8_wgrad_mm(dv_col_t, sdv_col, hkv_col_t, shkv_col, wv_dt)

            if need_dh:
                has_gx = grad_x_sum is not None
                if dh_q is not None or dh_kv_k is not None or dh_kv_v is not None:
                    dx_sum, dnw_raw = _exec_rmsnorm_bwd_asym_kv_dsum(
                        x_eff, norm_w, rstd,
                        dh_q if dh_q is not None else x_eff,
                        dh_kv_k if dh_kv_k is not None else x_eff,
                        dh_kv_v if dh_kv_v is not None else x_eff,
                        grad_x_sum.contiguous() if has_gx else x_eff,
                        dh_q is not None, dh_kv_k is not None, dh_kv_v is not None, has_gx,
                        B, L, n_prefix, T, H, W, s,
                    )
                else:
                    dx_sum = grad_x_sum.contiguous() if has_gx else torch.zeros_like(x_eff)
                    dnw_raw = torch.zeros_like(norm_w)

                if need_dx:
                    dx = dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum
                if need_dres and has_res:
                    dres = dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum
                if need_dnw:
                    dnw = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 14


class _Wave7AddRMSNormSharedQKVNVFP4Fn(torch.autograd.Function):
    """`Q1` Blackwell `sm_103` Zero-Pass `(Add+)RMSNorm1 + Shared-QKV NVFP4` (3x quant amortization, FP32 `dw`, per-rank SR!)."""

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
        prefix = orig_shape[:-1]
        D = orig_shape[-1]
        M = x_in.numel() // D
        has_res = res_in is not None
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_any_dw = bool(need_dwq or need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_any_dw)
        empty = _empty_sentinel(x_in.device, x_in.dtype) if _use_eager_fastpath(x_in) else x_in.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)
        packed_w = False

        with torch.amp.autocast("cuda", enabled=False):
            x_2d = x_in.reshape(M, D)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            if has_res:
                assert res_in is not None
                res_2d = res_in.reshape(M, D)
                if not res_2d.is_contiguous():
                    res_2d = res_2d.contiguous()
            else:
                res_2d = empty

            if delayed:
                assert amax_ring is not None
                _exec_rotate_amax_ring(amax_ring, need_bwd)

            x_sum_raw, y_out, rstd, h_row, sh_row, h_col_t, sh_col, sh_g_row, sh_g_col = _exec_rmsnorm_nvfp4_quant(
                x_2d, res_2d, norm_w, float(eps),
                has_res, bool(return_y), bool(use_rht), True, need_any_dw,
            )
            x_eff = x_sum_raw if has_res else x_2d

            if delayed:
                assert amax_ring is not None
                if (
                    wq.shape == wk.shape == wv.shape
                    and wq.dtype == wk.dtype == wv.dtype
                    and (wq.shape[0] % 128 == 0)
                    and (wq.shape[1] % 64 == 0)
                    and _is_ring_site_seeded(amax_ring, QKV_SITE_WQKV)
                ):
                    packed_w = True
                    w_row_all, sw_row_all, wq_col_t, swq_col, swq_g = _exec_nvfp4_batched3_delayed(
                        wq, wk, wv, amax_ring, QKV_SITE_WQKV, float(headrooms[QKV_SITE_WQKV]),
                        0, bool(use_rht), False, False, 0, True, need_dh,
                    )
                    wq_row, wk_row, wv_row = w_row_all[0], w_row_all[1], w_row_all[2]
                    swq_row, swk_row, swv_row = sw_row_all[0], sw_row_all[1], sw_row_all[2]
                    swk_g = swv_g = swq_g
                    wk_col_t = swk_col = wv_col_t = swv_col = empty
                else:
                    wq_row, swq_row, wq_col_t, swq_col, swq_g = _exec_nvfp4_single_load_delayed(
                        wq, empty, amax_ring, QKV_SITE_WQ, float(headrooms[QKV_SITE_WQ]),
                        bool(use_rht), False, False, 0, True, need_dh, False,
                    )
                    wk_row, swk_row, wk_col_t, swk_col, swk_g = _exec_nvfp4_single_load_delayed(
                        wk, empty, amax_ring, QKV_SITE_WK, float(headrooms[QKV_SITE_WK]),
                        bool(use_rht), False, False, 0, True, need_dh, False,
                    )
                    wv_row, swv_row, wv_col_t, swv_col, swv_g = _exec_nvfp4_single_load_delayed(
                        wv, empty, amax_ring, QKV_SITE_WV, float(headrooms[QKV_SITE_WV]),
                        bool(use_rht), False, False, 0, True, need_dh, False,
                    )
                    if (
                        wq.shape == wk.shape == wv.shape
                        and (wq.shape[0] % 128 == 0)
                        and (wq.shape[1] % 64 == 0)
                        and not torch.cuda.is_current_stream_capturing()
                        and not torch.compiler.is_compiling()
                    ):
                        amax_ring[QKV_SITE_WQKV, :5].copy_(
                            torch.maximum(
                                amax_ring[QKV_SITE_WQ, :5],
                                torch.maximum(amax_ring[QKV_SITE_WK, :5], amax_ring[QKV_SITE_WV, :5]),
                            )
                        )
                        amax_ring[QKV_SITE_WQKV, 5:6].zero_()
                        _mark_ring_site_seeded(amax_ring, QKV_SITE_WQKV)
            else:
                wq_row, swq_row, wq_col_t, swq_col, swq_g = _exec_nvfp4_single_load_dual(
                    wq, empty, bool(use_rht), False, 0, True, need_dh
                )
                wk_row, swk_row, wk_col_t, swk_col, swk_g = _exec_nvfp4_single_load_dual(
                    wk, empty, bool(use_rht), False, 0, True, need_dh
                )
                wv_row, swv_row, wv_col_t, swv_col, swv_g = _exec_nvfp4_single_load_dual(
                    wv, empty, bool(use_rht), False, 0, True, need_dh
                )

            q = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_g_row, wq_row.t(), swq_row, swq_g)
            k = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_g_row, wk_row.t(), swk_row, swk_g)
            v = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_g_row, wv_row.t(), swv_row, swv_g)
            del h_row, sh_row, wq_row, swq_row, wk_row, swk_row, wv_row, swv_row
            if q.shape[0] != M:
                q = q.narrow(0, 0, M)
                k = k.narrow(0, 0, M)
                v = v.narrow(0, 0, M)

            x_sum_v = x_sum_raw.view(orig_shape) if has_res else x_sum_raw
            y_out_v = y_out.view(orig_shape) if return_y else y_out
            q_v = q.view(*prefix, wq.shape[0])
            k_v = k.view(*prefix, wk.shape[0])
            v_v = v.view(*prefix, wv.shape[0])

        if not return_y:
            ctx.mark_non_differentiable(y_out_v)
        if not has_res:
            ctx.mark_non_differentiable(x_sum_v)

        if need_bwd:
            ctx.save_for_backward(
                x_eff if need_dh else empty,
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
            )
            ctx.amax_ring = amax_ring
            ctx.meta = (
                orig_shape, M, has_res, bool(return_y), bool(use_rht), bool(use_bwd_sr), delayed, packed_w, headrooms,
                x_in.dtype, res_in.dtype if has_res else x_in.dtype,
                norm_w.dtype, wq.dtype, wk.dtype, wv.dtype,
            )
        return x_sum_v, y_out_v, q_v, k_v, v_v

    @staticmethod
    def backward(ctx: Any, grad_x_sum, grad_y_aux, grad_q, grad_k, grad_v):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dres = bool(ctx.needs_input_grad[1])
        need_dnw = bool(ctx.needs_input_grad[2])
        need_dwq = bool(ctx.needs_input_grad[3])
        need_dwk = bool(ctx.needs_input_grad[4])
        need_dwv = bool(ctx.needs_input_grad[5])
        need_dh = need_dx or need_dres or need_dnw
        if not (need_dh or need_dwq or need_dwk or need_dwv):
            return (None,) * 19

        (
            x_eff, norm_w, rstd, h_col_t, sh_col, sh_g_col,
            wq_col_t, swq_col, swq_g, wk_col_t, swk_col, swk_g, wv_col_t, swv_col, swv_g,
        ) = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        orig_shape, M, has_res, return_y, use_rht, use_bwd_sr, delayed, packed_w, headrooms, x_dt, res_dt, nw_dt, wq_dt, wk_dt, wv_dt = ctx.meta
        empty = _empty_sentinel(x_eff.device, x_eff.dtype) if _use_eager_fastpath(x_eff) else x_eff.new_empty((0,))

        dx = dres = dnw = dwq = dwk = dwv = None
        dh_terms: list[torch.Tensor] = []

        def _quant_dg(g_t: torch.Tensor, site: int, need_c: bool):
            gc = g_t if g_t.is_contiguous() else g_t.contiguous()
            if delayed:
                assert amax_ring is not None
                return _exec_nvfp4_single_load_delayed(
                    gc, empty, amax_ring, site, float(headrooms[site]),
                    use_rht, use_bwd_sr, True, 0, need_dh, need_c, False,
                )
            seed = _next_wave6_sr_seed() if use_bwd_sr else 0
            return _exec_nvfp4_single_load_dual(gc, empty, use_rht, use_bwd_sr, seed, need_dh, need_c)

        with torch.amp.autocast("cuda", enabled=False):
            gq_2d = grad_q.reshape(M, -1) if grad_q is not None else None
            gk_2d = grad_k.reshape(M, -1) if grad_k is not None else None
            gv_2d = grad_v.reshape(M, -1) if grad_v is not None else None
            use_packed3_dg = (
                delayed
                and packed_w
                and amax_ring is not None
                and gq_2d is not None and gk_2d is not None and gv_2d is not None
                and gq_2d.shape == gk_2d.shape == gv_2d.shape
                and gq_2d.dtype == gk_2d.dtype == gv_2d.dtype
                and (gq_2d.shape[1] % 128 == 0)
                and (need_dwq == need_dwk == need_dwv)
                and (wq_dt == wk_dt == wv_dt)
                and (need_dh or need_dwq)
                and _is_ring_site_seeded(amax_ring, QKV_SITE_DQKV)
            )
            if use_packed3_dg:
                assert amax_ring is not None
                assert gq_2d is not None and gk_2d is not None and gv_2d is not None
                # 1-launch packed-3 grad quant -> 1-GEMM wgrad [3*N, D] + 1-GEMM dgrad [M, D] (ZERO dh_k/dh_v HBM!)
                dg_row, sdg_row, dg_col, sdg_col, sdg_g = _exec_nvfp4_batched3_delayed(
                    gq_2d, gk_2d, gv_2d, amax_ring, QKV_SITE_DQKV, float(headrooms[QKV_SITE_DQKV]),
                    1, use_rht, use_bwd_sr, True, 0, need_dh, need_dwq,
                )
                if need_dwq:
                    dw_all = _nvfp4_wgrad_scaled_mm_fast(dg_col, sdg_col, sdg_g, h_col_t.t(), sh_col, sh_g_col, wq_dt)
                    dwq, dwk, dwv = dw_all.chunk(3, dim=0)
                if need_dh:
                    dh_all = _nvfp4_scaled_mm_fast(dg_row, sdg_row, sdg_g, wq_col_t.t(), swq_col, swq_g)
                    dh_terms.append(dh_all.narrow(0, 0, M) if dh_all.shape[0] != M else dh_all)
                del dg_row, sdg_row, dg_col, sdg_col
            else:
                # If forward packed weights [D, 3*N//2] but backward got partial grads, unpack cleanly!
                if packed_w and need_dh:
                    D_in, n3_half = wq_col_t.shape
                    n_half = n3_half // 3
                    num_c_t = _ceil_div(D_in, 128)
                    nr_a = swq_col.shape[1] // 12  # total cols = 3 * nr_a * 4
                    sw_5d = swq_col.view(torch.uint8).view(num_c_t, 3, nr_a, 128, 4)
                    wq_c0 = wq_col_t[:, 0:n_half].contiguous()
                    wk_c0 = wq_col_t[:, n_half : 2 * n_half].contiguous()
                    wv_c0 = wq_col_t[:, 2 * n_half : 3 * n_half].contiguous()
                    swq_c0 = sw_5d[:, 0].contiguous().view(num_c_t * 128, nr_a * 4).view(torch.float8_e4m3fn)
                    swk_c0 = sw_5d[:, 1].contiguous().view(num_c_t * 128, nr_a * 4).view(torch.float8_e4m3fn)
                    swv_c0 = sw_5d[:, 2].contiguous().view(num_c_t * 128, nr_a * 4).view(torch.float8_e4m3fn)
                    wq_col_t, wk_col_t, wv_col_t = wq_c0, wk_c0, wv_c0
                    swq_col, swk_col, swv_col = swq_c0, swk_c0, swv_c0
                    swk_g = swv_g = swq_g

                if gq_2d is not None and (need_dh or need_dwq):
                    dq_r, sdq_r, dq_c, sdq_c, sdq_g = _quant_dg(gq_2d, QKV_SITE_DQ, need_dwq)
                    if need_dwq:
                        dwq = _nvfp4_wgrad_scaled_mm_fast(dq_c, sdq_c, sdq_g, h_col_t.t(), sh_col, sh_g_col, wq_dt)
                    if need_dh:
                        dh_q = _nvfp4_scaled_mm_fast(dq_r, sdq_r, sdq_g, wq_col_t.t(), swq_col, swq_g)
                        dh_terms.append(dh_q.narrow(0, 0, M) if dh_q.shape[0] != M else dh_q)
                if gk_2d is not None and (need_dh or need_dwk):
                    dk_r, sdk_r, dk_c, sdk_c, sdk_g = _quant_dg(gk_2d, QKV_SITE_DK, need_dwk)
                    if need_dwk:
                        dwk = _nvfp4_wgrad_scaled_mm_fast(dk_c, sdk_c, sdk_g, h_col_t.t(), sh_col, sh_g_col, wk_dt)
                    if need_dh:
                        dh_k = _nvfp4_scaled_mm_fast(dk_r, sdk_r, sdk_g, wk_col_t.t(), swk_col, swk_g)
                        dh_terms.append(dh_k.narrow(0, 0, M) if dh_k.shape[0] != M else dh_k)
                if gv_2d is not None and (need_dh or need_dwv):
                    dv_r, sdv_r, dv_c, sdv_c, sdv_g = _quant_dg(gv_2d, QKV_SITE_DV, need_dwv)
                    if need_dwv:
                        dwv = _nvfp4_wgrad_scaled_mm_fast(dv_c, sdv_c, sdv_g, h_col_t.t(), sh_col, sh_g_col, wv_dt)
                    if need_dh:
                        dh_v = _nvfp4_scaled_mm_fast(dv_r, sdv_r, sdv_g, wv_col_t.t(), swv_col, swv_g)
                        dh_terms.append(dh_v.narrow(0, 0, M) if dh_v.shape[0] != M else dh_v)

                if (
                    delayed
                    and amax_ring is not None
                    and gq_2d is not None and gk_2d is not None and gv_2d is not None
                    and gq_2d.shape == gk_2d.shape == gv_2d.shape
                    and (gq_2d.shape[1] % 128 == 0)
                    and not _is_ring_site_seeded(amax_ring, QKV_SITE_DQKV)
                    and not torch.cuda.is_current_stream_capturing()
                    and not torch.compiler.is_compiling()
                ):
                    amax_ring[QKV_SITE_DQKV, :5].copy_(
                        torch.maximum(
                            amax_ring[QKV_SITE_DQ, :5],
                            torch.maximum(amax_ring[QKV_SITE_DK, :5], amax_ring[QKV_SITE_DV, :5]),
                        )
                    )
                    amax_ring[QKV_SITE_DQKV, 5:6].zero_()
                    _mark_ring_site_seeded(amax_ring, QKV_SITE_DQKV)
            if need_dh and return_y and grad_y_aux is not None and grad_y_aux.numel() > 0:
                dh_terms.append(grad_y_aux.reshape(M, -1).contiguous())

            if need_dh:
                has_gx = grad_x_sum is not None
                gx_2d = grad_x_sum.reshape(M, -1) if has_gx else None
                if len(dh_terms) > 0:
                    dy1 = dh_terms[0]
                    dy2 = dh_terms[1] if len(dh_terms) > 1 else dy1
                    dy3 = dh_terms[2] if len(dh_terms) > 2 else dy1
                    dy4 = dh_terms[3] if len(dh_terms) > 3 else dy1
                    if gx_2d is not None:
                        gx_arg = (gx_2d.to(dtype=dy1.dtype) if gx_2d.dtype != dy1.dtype else gx_2d)
                        if not gx_arg.is_contiguous():
                            gx_arg = gx_arg.contiguous()
                    else:
                        gx_arg = dy1
                    dx_sum, dnw_raw = _exec_rmsnorm_bwd_multi(
                        x_eff, norm_w, dy1, dy2, dy3, dy4, gx_arg, rstd,
                        len(dh_terms) > 1, len(dh_terms) > 2, len(dh_terms) > 3, has_gx,
                    )
                else:
                    dx_sum = gx_2d.contiguous() if gx_2d is not None else torch.zeros_like(x_eff)
                    dnw_raw = torch.zeros_like(norm_w)

                if need_dx:
                    dx = (dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum).view(orig_shape)
                if need_dres and has_res:
                    dres = (dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum).view(orig_shape)
                if need_dnw:
                    dnw = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 13


class _Wave7AddRMSNormAsymQNVFP4KVMXFP8Fn(torch.autograd.Function):
    """`Q1` §5.1 Hybrid `AsymKV-FA3D`: Zero-Pass `(Add+)RMSNorm1` -> `wq` NVFP4 + `AsymKV` `wk/wv` STRICTLY MXFP8!"""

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
        B: int, L: int, n_prefix: int, T: int, H: int, W: int, stride: int,
        eps: float,
        use_rht: bool, use_bwd_sr: bool, use_delayed_amax: bool, headrooms: tuple[float, ...],
        need_dx: bool, need_dres: bool, need_dnw: bool, need_dwq: bool, need_dwk: bool, need_dwv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        has_res = res_2d is not None
        s = max(1, int(stride))
        H_k = (H + s - 1) // s
        W_k = (W + s - 1) // s
        L_kv = n_prefix + H * W + max(0, T - 1) * H_k * W_k
        M_kv = B * L_kv
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_dw_kv = bool(need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_dwq or need_dw_kv)
        empty = x_2d.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                _exec_rotate_amax_ring(amax_ring, need_bwd)

            # Full-res Q branch: Zero-Pass (Add+)RMSNorm + Q64 RHT NVFP4
            x_sum_raw, _, rstd, h_row, sh_row, h_col_t, sh_col, sh_g_row, sh_g_col = _exec_rmsnorm_nvfp4_quant(
                x_2d, res_2d if has_res else empty, norm_w, float(eps),
                has_res, False, bool(use_rht), True, bool(need_dwq),
            )
            x_eff = x_sum_raw if has_res else x_2d

            # AsymKV branch: STRICTLY MXFP8 per gen8_s10_sub100ms_blueprint.md §5.1!
            hkv_row, shkv_row, hkv_col_t, shkv_col = _asym_kv_pool_mxfp8_quant_v1(
                x_eff, rstd, norm_w, B, L, n_prefix, T, H, W, s, need_dw_kv
            )

            if delayed:
                assert amax_ring is not None
                wq_row, swq_row, wq_col_t, swq_col, swq_g = _exec_nvfp4_single_load_delayed(
                    wq, empty, amax_ring, QKV_SITE_WQ, float(headrooms[QKV_SITE_WQ]),
                    bool(use_rht), False, False, 0, True, need_dh, False,
                )
            else:
                wq_row, swq_row, wq_col_t, swq_col, swq_g = _exec_nvfp4_single_load_dual(
                    wq, empty, bool(use_rht), False, 0, True, need_dh
                )
            wk_row, swk_row, wk_col_t, swk_col = _exec_mxfp8_quant_swizzled(wk, False, need_dh)
            wv_row, swv_row, wv_col_t, swv_col = _exec_mxfp8_quant_swizzled(wv, False, need_dh)

            q = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_g_row, wq_row.t(), swq_row, swq_g)
            k = _mxfp8_scaled_mm(hkv_row, shkv_row, wk_row.t(), swk_row)
            v = _mxfp8_scaled_mm(hkv_row, shkv_row, wv_row.t(), swv_row)
            if q.shape[0] != M:
                q = q.narrow(0, 0, M)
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
                sh_g_col if need_dwq else empty,
                hkv_col_t if need_dw_kv else empty,
                shkv_col if need_dw_kv else empty,
                wq_col_t if need_dh else empty,
                swq_col if need_dh else empty,
                swq_g if need_dh else empty,
                wk_col_t if need_dh else empty,
                swk_col if need_dh else empty,
                wv_col_t if need_dh else empty,
                swv_col if need_dh else empty,
            )
            ctx.amax_ring = amax_ring
            ctx.meta = (
                M, M_kv, B, L, n_prefix, T, H, W, s, has_res,
                bool(use_rht), bool(use_bwd_sr), delayed, headrooms,
                x_2d.dtype, res_2d.dtype if has_res else x_2d.dtype,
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
            return (None,) * 25

        (
            x_eff, norm_w, rstd, h_col_t, sh_col, sh_g_col, hkv_col_t, shkv_col,
            wq_col_t, swq_col, swq_g, wk_col_t, swk_col, wv_col_t, swv_col,
        ) = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        (
            M, M_kv, B, L, n_prefix, T, H, W, s, has_res,
            use_rht, use_bwd_sr, delayed, headrooms,
            x_dt, res_dt, nw_dt, wq_dt, wk_dt, wv_dt,
        ) = ctx.meta
        empty = x_eff.new_empty((0,))

        dx = dres = dnw = dwq = dwk = dwv = None
        dh_q = dh_kv_k = dh_kv_v = None

        with torch.amp.autocast("cuda", enabled=False):
            if grad_q is not None and (need_dh or need_dwq):
                dqc = grad_q.contiguous()
                if delayed:
                    assert amax_ring is not None
                    dq_r, sdq_r, dq_c, sdq_c, sdq_g = _exec_nvfp4_single_load_delayed(
                        dqc, empty, amax_ring, QKV_SITE_DQ, float(headrooms[QKV_SITE_DQ]),
                        use_rht, use_bwd_sr, True, 0, need_dh, need_dwq, False,
                    )
                else:
                    seed = _next_wave6_sr_seed() if use_bwd_sr else 0
                    dq_r, sdq_r, dq_c, sdq_c, sdq_g = _exec_nvfp4_single_load_dual(
                        dqc, empty, use_rht, use_bwd_sr, seed, need_dh, need_dwq
                    )
                if need_dwq:
                    dwq = _nvfp4_wgrad_scaled_mm_fast(dq_c, sdq_c, sdq_g, h_col_t.t(), sh_col, sh_g_col, wq_dt)
                if need_dh:
                    dh_q = _nvfp4_scaled_mm_fast(dq_r, sdq_r, sdq_g, wq_col_t.t(), swq_col, swq_g)
                    if dh_q.shape[0] != M:
                        dh_q = dh_q.narrow(0, 0, M)

            if grad_k is not None and (need_dh or need_dwk):
                dk_r, sdk_r, dk_c, sdk_c = _exec_mxfp8_quant_swizzled(grad_k.contiguous(), False, need_dwk)
                if need_dh:
                    dh_kv_k = _mxfp8_scaled_mm(dk_r, sdk_r, wk_col_t.t(), swk_col)
                    if dh_kv_k.shape[0] != M_kv:
                        dh_kv_k = dh_kv_k.narrow(0, 0, M_kv)
                if need_dwk:
                    dwk = _mxfp8_wgrad_mm(dk_c, sdk_c, hkv_col_t, shkv_col, wk_dt)

            if grad_v is not None and (need_dh or need_dwv):
                dv_r, sdv_r, dv_c, sdv_c = _exec_mxfp8_quant_swizzled(grad_v.contiguous(), False, need_dwv)
                if need_dh:
                    dh_kv_v = _mxfp8_scaled_mm(dv_r, sdv_r, wv_col_t.t(), swv_col)
                    if dh_kv_v.shape[0] != M_kv:
                        dh_kv_v = dh_kv_v.narrow(0, 0, M_kv)
                if need_dwv:
                    dwv = _mxfp8_wgrad_mm(dv_c, sdv_c, hkv_col_t, shkv_col, wv_dt)

            if need_dh:
                has_gx = grad_x_sum is not None
                if dh_q is not None or dh_kv_k is not None or dh_kv_v is not None:
                    dx_sum, dnw_raw = _exec_rmsnorm_bwd_asym_kv_dsum(
                        x_eff, norm_w, rstd,
                        dh_q if dh_q is not None else x_eff,
                        dh_kv_k if dh_kv_k is not None else x_eff,
                        dh_kv_v if dh_kv_v is not None else x_eff,
                        grad_x_sum.contiguous() if has_gx else x_eff,
                        dh_q is not None, dh_kv_k is not None, dh_kv_v is not None, has_gx,
                        B, L, n_prefix, T, H, W, s,
                    )
                else:
                    dx_sum = grad_x_sum.contiguous() if has_gx else torch.zeros_like(x_eff)
                    dnw_raw = torch.zeros_like(norm_w)
                if need_dx:
                    dx = dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum
                if need_dres and has_res:
                    dres = dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum
                if need_dnw:
                    dnw = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 19


class _Wave7BHLDOutProjNVFP4Fn(torch.autograd.Function):
    """`Q1` Fused strided `BHLD -> BLC` single-load `128x128` `NVFP4` `wo` (`FA3D` `blocks[1..6]`)."""

    @staticmethod
    def forward(
        ctx: Any,
        attn_bhld: torch.Tensor,
        wo: torch.Tensor,
        amax_ring: torch.Tensor | None,
        rotate_ring: bool,
        use_rht: bool,
        use_bwd_sr: bool,
        use_delayed_amax: bool,
        headrooms: tuple[float, ...],
        need_dx: bool,
        need_dw: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        B, H, L, D = attn_bhld.shape
        M = B * L
        need_bwd = bool(need_dx or need_dw)
        empty = _empty_sentinel(attn_bhld.device, attn_bhld.dtype) if _use_eager_fastpath(attn_bhld) else attn_bhld.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                if rotate_ring:
                    _exec_rotate_amax_ring(amax_ring, need_bwd)
                a_r, sa_r, a_c, sa_c, sa_g = _exec_nvfp4_bhld_quant_delayed(
                    attn_bhld, amax_ring, QKV_SITE_O_IN, float(headrooms[QKV_SITE_O_IN]),
                    bool(use_rht), True, bool(need_dw), False,
                )
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_delayed(
                    wo, empty, amax_ring, QKV_SITE_WO, float(headrooms[QKV_SITE_WO]),
                    bool(use_rht), False, False, 0, True, bool(need_dx), False,
                )
            else:
                # Exact 2-pass using a dummy ring if none provided
                tmp_ring = create_nvfp4_qkv_amax_ring(attn_bhld.device)
                a_r, sa_r, a_c, sa_c, sa_g = _exec_nvfp4_bhld_quant_delayed(
                    attn_bhld, tmp_ring, QKV_SITE_O_IN, float(headrooms[QKV_SITE_O_IN]),
                    bool(use_rht), True, bool(need_dw), True,
                )
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_dual(
                    wo, empty, bool(use_rht), False, 0, True, bool(need_dx)
                )

            y = _nvfp4_scaled_mm_fast(a_r, sa_r, sa_g, w_r.t(), sw_r, sw_g)
            del a_r, sa_r, w_r, sw_r
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)
            y_blc = y.view(B, L, wo.shape[0])

        if need_bwd:
            ctx.save_for_backward(
                a_c if need_dw else empty, sa_c if need_dw else empty, sa_g if need_dw else empty,
                w_c if need_dx else empty, sw_c if need_dx else empty, sw_g if need_dx else empty,
            )
            ctx.amax_ring = amax_ring
            ctx.meta = (B, H, L, D, bool(use_rht), bool(use_bwd_sr), delayed, headrooms, attn_bhld.dtype, wo.dtype)
        return y_blc

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if grad_out is None or not (need_dx or need_dw):
            return (None,) * 10

        a_c, sa_c, sa_g, w_c, sw_c, sw_g = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        B, H, L, D, use_rht, use_bwd_sr, delayed, headrooms, x_dt, w_dt = ctx.meta
        M = B * L
        dy_2d = grad_out.reshape(M, grad_out.shape[-1]).contiguous()
        empty = _empty_sentinel(dy_2d.device, dy_2d.dtype) if _use_eager_fastpath(dy_2d) else dy_2d.new_empty((0,))

        dx = dw = None
        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                dy_r, sdy_r, dy_c, sdy_c, sdy_g = _exec_nvfp4_single_load_delayed(
                    dy_2d, empty, amax_ring, QKV_SITE_DO, float(headrooms[QKV_SITE_DO]),
                    use_rht, use_bwd_sr, True, 0, need_dx, need_dw, False,
                )
            else:
                seed = _next_wave6_sr_seed() if use_bwd_sr else 0
                dy_r, sdy_r, dy_c, sdy_c, sdy_g = _exec_nvfp4_single_load_dual(
                    dy_2d, empty, use_rht, use_bwd_sr, seed, need_dx, need_dw
                )

            if need_dw:
                dw = _nvfp4_wgrad_scaled_mm_fast(dy_c, sdy_c, sdy_g, a_c.t(), sa_c, sa_g, w_dt)
            if need_dx:
                dx_2d = _nvfp4_scaled_mm_fast(dy_r, sdy_r, sdy_g, w_c.t(), sw_c, sw_g)
                if dx_2d.shape[0] != M:
                    dx_2d = dx_2d.narrow(0, 0, M)
                if dx_2d.dtype != x_dt:
                    dx_2d = dx_2d.to(dtype=x_dt)
                dx = dx_2d.view(B, L, H, D).transpose(1, 2)

        return (dx, dw) + (None,) * 8


class _Wave7NVFP4LinearFn(torch.autograd.Function):
    """`Q1` Single-load zero-`amax` NVFP4 Linear (`GDN2` `wo` when `gdn2_core_wave6` is active!)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_in: torch.Tensor,
        w: torch.Tensor,
        amax_ring: torch.Tensor | None,
        rotate_ring: bool,
        use_rht: bool,
        use_bwd_sr: bool,
        use_delayed_amax: bool,
        headrooms: tuple[float, ...],
        need_dx: bool,
        need_dw: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        orig_shape = x_in.shape
        K = orig_shape[-1]
        M = x_in.numel() // K
        need_bwd = bool(need_dx or need_dw)
        empty = _empty_sentinel(x_in.device, x_in.dtype) if _use_eager_fastpath(x_in) else x_in.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            x_2d = x_in.reshape(M, K)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            if delayed:
                assert amax_ring is not None
                if rotate_ring:
                    _exec_rotate_amax_ring(amax_ring, need_bwd)
                x_r, sx_r, x_c, sx_c, sx_g = _exec_nvfp4_single_load_delayed(
                    x_2d, empty, amax_ring, QKV_SITE_O_IN, float(headrooms[QKV_SITE_O_IN]),
                    bool(use_rht), False, False, 0, True, bool(need_dw), False,
                )
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_delayed(
                    w, empty, amax_ring, QKV_SITE_WO, float(headrooms[QKV_SITE_WO]),
                    bool(use_rht), False, False, 0, True, bool(need_dx), False,
                )
            else:
                x_r, sx_r, x_c, sx_c, sx_g = _exec_nvfp4_single_load_dual(x_2d, empty, bool(use_rht), False, 0, True, bool(need_dw))
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_dual(w, empty, bool(use_rht), False, 0, True, bool(need_dx))

            y = _nvfp4_scaled_mm_fast(x_r, sx_r, sx_g, w_r.t(), sw_r, sw_g)
            del x_r, sx_r, w_r, sw_r
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)
            y_v = y.view(*orig_shape[:-1], w.shape[0])

        if need_bwd:
            ctx.save_for_backward(
                x_c if need_dw else empty, sx_c if need_dw else empty, sx_g if need_dw else empty,
                w_c if need_dx else empty, sw_c if need_dx else empty, sw_g if need_dx else empty,
            )
            ctx.amax_ring = amax_ring
            ctx.meta = (orig_shape, M, bool(use_rht), bool(use_bwd_sr), delayed, headrooms, x_in.dtype, w.dtype)
        return y_v

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if grad_out is None or not (need_dx or need_dw):
            return (None,) * 10

        x_c, sx_c, sx_g, w_c, sw_c, sw_g = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        orig_shape, M, use_rht, use_bwd_sr, delayed, headrooms, x_dt, w_dt = ctx.meta
        dy = grad_out.reshape(M, -1)
        if not dy.is_contiguous():
            dy = dy.contiguous()
        empty = _empty_sentinel(dy.device, dy.dtype) if _use_eager_fastpath(dy) else dy.new_empty((0,))

        dx = dw = None
        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                dy_r, sdy_r, dy_c, sdy_c, sdy_g = _exec_nvfp4_single_load_delayed(
                    dy, empty, amax_ring, QKV_SITE_DO, float(headrooms[QKV_SITE_DO]),
                    use_rht, use_bwd_sr, True, 0, need_dx, need_dw, False,
                )
            else:
                seed = _next_wave6_sr_seed() if use_bwd_sr else 0
                dy_r, sdy_r, dy_c, sdy_c, sdy_g = _exec_nvfp4_single_load_dual(
                    dy, empty, use_rht, use_bwd_sr, seed, need_dx, need_dw
                )

            if need_dw:
                dw = _nvfp4_wgrad_scaled_mm_fast(dy_c, sdy_c, sdy_g, x_c.t(), sx_c, sx_g, w_dt)
            if need_dx:
                dx_pad = _nvfp4_scaled_mm_fast(dy_r, sdy_r, sdy_g, w_c.t(), sw_c, sw_g)
                dx_2d = dx_pad.narrow(0, 0, M) if dx_pad.shape[0] != M else dx_pad
                if dx_2d.dtype != x_dt:
                    dx_2d = dx_2d.to(dtype=x_dt)
                dx = dx_2d.view(orig_shape)

        return (dx, dw) + (None,) * 8


class _Wave7HyenaOuterGateWoMXFP8Fn(torch.autograd.Function):
    """`L2` Pure-Lossless Fused `HyenaND3D outer_gate + RMSNorm + wo MXFP8` (zero `134 MB` `y_blh` HBM!)."""

    @staticmethod
    def forward(
        ctx: Any,
        h_in: torch.Tensor,
        z_in: torch.Tensor,
        v_blh: torch.Tensor,
        shortcut: torch.Tensor,
        out_norm_w: torch.Tensor,
        wo: torch.Tensor,
        eps: float,
        use_shortcut: bool,
        need_gate_bwd: bool,
        need_dwo: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        B, C = h_in.shape[0], h_in.shape[1]
        spatial_shape = tuple(h_in.shape[2:])
        N = h_in.numel() // (B * C)
        M = B * N
        need_bwd = bool(need_gate_bwd or need_dwo)
        empty = h_in.new_empty((0,))

        with torch.amp.autocast("cuda", enabled=False):
            rstd, y_r, sy_r, y_c, sy_c = _exec_hyena_outer_gate_mxfp8_quant(
                h_in, z_in, v_blh, shortcut, out_norm_w, float(eps), bool(use_shortcut), bool(need_dwo)
            )
            w_r, sw_r, w_c, sw_c = _exec_mxfp8_quant_swizzled(wo, False, bool(need_gate_bwd))
            out_2d = _mxfp8_scaled_mm(y_r, sy_r, w_r.t(), sw_r)
            if out_2d.shape[0] != M:
                out_2d = out_2d.narrow(0, 0, M)
            out = out_2d.view(B, *spatial_shape, wo.shape[0])

        if need_bwd:
            ctx.save_for_backward(
                h_in if need_gate_bwd else empty,
                z_in if (need_gate_bwd and use_shortcut) else empty,
                v_blh if need_gate_bwd else empty,
                shortcut if (need_gate_bwd and use_shortcut) else empty,
                out_norm_w if need_gate_bwd else empty,
                rstd if need_gate_bwd else empty,
                y_c if need_dwo else empty,
                sy_c if need_dwo else empty,
                w_c if need_gate_bwd else empty,
                sw_c if need_gate_bwd else empty,
            )
            ctx.meta = (B, C, N, M, spatial_shape, bool(use_shortcut), wo.dtype, h_in.dtype)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dh = bool(ctx.needs_input_grad[0])
        need_dz = bool(ctx.needs_input_grad[1])
        need_dv = bool(ctx.needs_input_grad[2])
        need_ds = bool(ctx.needs_input_grad[3])
        need_dow = bool(ctx.needs_input_grad[4])
        need_dwo = bool(ctx.needs_input_grad[5])
        need_gate = need_dh or need_dz or need_dv or need_ds or need_dow
        if grad_out is None or not (need_gate or need_dwo):
            return (None,) * 10

        h_in, z_in, v_blh, shortcut, out_norm_w, rstd, y_c, sy_c, w_c, sw_c = ctx.saved_tensors
        B, C, N, M, spatial_shape, use_shortcut, wo_dt, h_dt = ctx.meta
        dout_2d = grad_out.reshape(M, grad_out.shape[-1]).contiguous()

        dh = dz = dv = ds = dow = dwo = None
        with torch.amp.autocast("cuda", enabled=False):
            do_r, sdo_r, do_c, sdo_c = _exec_mxfp8_quant_swizzled(dout_2d, False, need_dwo)
            if need_dwo:
                dwo = _mxfp8_wgrad_mm(do_c, sdo_c, y_c, sy_c, wo_dt)
            if need_gate:
                dy_2d = _mxfp8_scaled_mm(do_r, sdo_r, w_c.t(), sw_c)
                if dy_2d.shape[0] != M:
                    dy_2d = dy_2d.narrow(0, 0, M)
                dy_blh = dy_2d.view(B, *spatial_shape, C)
                z_arg = z_in if use_shortcut else h_in
                s_arg = shortcut if use_shortcut else out_norm_w
                dh_o, dz_o, dv_o, ds_o, dow_o = _hyena_outer_gate_bwd_op(
                    h_in, z_arg, v_blh, s_arg, out_norm_w, dy_blh, rstd, use_shortcut
                )
                if need_dh:
                    dh = dh_o
                if need_dz and use_shortcut:
                    dz = dz_o
                if need_dv:
                    dv = dv_o
                if need_ds and use_shortcut:
                    ds = ds_o
                if need_dow:
                    dow = dow_o

        return (dh, dz, dv, ds, dow, dwo) + (None,) * 4


class _Wave7HyenaOuterGateWoNVFP4Fn(torch.autograd.Function):
    """`Q1` Zero-Pass Fused `HyenaND3D outer_gate + RMSNorm + wo NVFP4` (`block[4]`, zero `134 MB` `y_blh` HBM!)."""

    @staticmethod
    def forward(
        ctx: Any,
        h_in: torch.Tensor,
        z_in: torch.Tensor,
        v_blh: torch.Tensor,
        shortcut: torch.Tensor,
        out_norm_w: torch.Tensor,
        wo: torch.Tensor,
        amax_ring: torch.Tensor | None,
        rotate_ring: bool,
        eps: float,
        use_shortcut: bool,
        use_rht: bool,
        use_bwd_sr: bool,
        use_delayed_amax: bool,
        headrooms: tuple[float, ...],
        need_gate_bwd: bool,
        need_dwo: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        B, C = h_in.shape[0], h_in.shape[1]
        spatial_shape = tuple(h_in.shape[2:])
        N = h_in.numel() // (B * C)
        M = B * N
        need_bwd = bool(need_gate_bwd or need_dwo)
        empty = h_in.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            if delayed and rotate_ring:
                assert amax_ring is not None
                _exec_rotate_amax_ring(amax_ring, need_bwd)

            rstd, y_r, sy_r, y_c, sy_c, sy_gr, sy_gc = _exec_hyena_outer_gate_nvfp4_quant(
                h_in, z_in, v_blh, shortcut, out_norm_w, float(eps),
                bool(use_shortcut), bool(use_rht), True, bool(need_dwo),
            )
            if delayed:
                assert amax_ring is not None
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_delayed(
                    wo, empty, amax_ring, QKV_SITE_WO, float(headrooms[QKV_SITE_WO]),
                    bool(use_rht), False, False, 0, True, bool(need_gate_bwd), False,
                )
            else:
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_dual(
                    wo, empty, bool(use_rht), False, 0, True, bool(need_gate_bwd)
                )

            out_2d = _nvfp4_scaled_mm_fast(y_r, sy_r, sy_gr, w_r.t(), sw_r, sw_g)
            del y_r, sy_r, w_r, sw_r
            if out_2d.shape[0] != M:
                out_2d = out_2d.narrow(0, 0, M)
            out = out_2d.view(B, *spatial_shape, wo.shape[0])

        if need_bwd:
            ctx.save_for_backward(
                h_in if need_gate_bwd else empty,
                z_in if (need_gate_bwd and use_shortcut) else empty,
                v_blh if need_gate_bwd else empty,
                shortcut if (need_gate_bwd and use_shortcut) else empty,
                out_norm_w if need_gate_bwd else empty,
                rstd if need_gate_bwd else empty,
                y_c if need_dwo else empty, sy_c if need_dwo else empty, sy_gc if need_dwo else empty,
                w_c if need_gate_bwd else empty, sw_c if need_gate_bwd else empty, sw_g if need_gate_bwd else empty,
            )
            ctx.amax_ring = amax_ring
            ctx.meta = (
                B, C, N, M, spatial_shape, bool(use_shortcut),
                bool(use_rht), bool(use_bwd_sr), delayed, headrooms, wo.dtype,
            )
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dh = bool(ctx.needs_input_grad[0])
        need_dz = bool(ctx.needs_input_grad[1])
        need_dv = bool(ctx.needs_input_grad[2])
        need_ds = bool(ctx.needs_input_grad[3])
        need_dow = bool(ctx.needs_input_grad[4])
        need_dwo = bool(ctx.needs_input_grad[5])
        need_gate = need_dh or need_dz or need_dv or need_ds or need_dow
        if grad_out is None or not (need_gate or need_dwo):
            return (None,) * 16

        h_in, z_in, v_blh, shortcut, out_norm_w, rstd, y_c, sy_c, sy_gc, w_c, sw_c, sw_g = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        B, C, N, M, spatial_shape, use_shortcut, use_rht, use_bwd_sr, delayed, headrooms, wo_dt = ctx.meta
        dout_2d = grad_out.reshape(M, grad_out.shape[-1]).contiguous()
        empty = dout_2d.new_empty((0,))

        dh = dz = dv = ds = dow = dwo = None
        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                do_r, sdo_r, do_c, sdo_c, sdo_g = _exec_nvfp4_single_load_delayed(
                    dout_2d, empty, amax_ring, QKV_SITE_DO, float(headrooms[QKV_SITE_DO]),
                    use_rht, use_bwd_sr, True, 0, need_gate, need_dwo, False,
                )
            else:
                seed = _next_wave6_sr_seed() if use_bwd_sr else 0
                do_r, sdo_r, do_c, sdo_c, sdo_g = _exec_nvfp4_single_load_dual(
                    dout_2d, empty, use_rht, use_bwd_sr, seed, need_gate, need_dwo
                )

            if need_dwo:
                dwo = _nvfp4_wgrad_scaled_mm_fast(do_c, sdo_c, sdo_g, y_c.t(), sy_c, sy_gc, wo_dt)
            if need_gate:
                dy_2d = _nvfp4_scaled_mm_fast(do_r, sdo_r, sdo_g, w_c.t(), sw_c, sw_g)
                if dy_2d.shape[0] != M:
                    dy_2d = dy_2d.narrow(0, 0, M)
                dy_blh = dy_2d.view(B, *spatial_shape, C)
                z_arg = z_in if use_shortcut else h_in
                s_arg = shortcut if use_shortcut else out_norm_w
                dh_o, dz_o, dv_o, ds_o, dow_o = _hyena_outer_gate_bwd_op(
                    h_in, z_arg, v_blh, s_arg, out_norm_w, dy_blh, rstd, use_shortcut
                )
                if need_dh:
                    dh = dh_o
                if need_dz and use_shortcut:
                    dz = dz_o
                if need_dv:
                    dv = dv_o
                if need_ds and use_shortcut:
                    ds = ds_o
                if need_dow:
                    dow = dow_o

        return (dh, dz, dv, ds, dow, dwo) + (None,) * 10


class _Wave7GDN2CoreWoFusedFn(torch.autograd.Function):
    """Fused `GDN2` core + `out_norm_skip -> wo` (MXFP8 for `L2`, NVFP4 for `Q1`) with ZERO `out_4d` HBM round-trip!

    Used on stock `060f16e` `FrameChunkGatedDeltaNet2` (`D == 128`, `use_m3 == False`) when `gdn2_core_wave6` is NOT
    attached. When `gdn2_core_wave6` IS attached, our patcher leaves `gdn2_core_wave6` untouched and upgrades `wo` cleanly!
    """

    @staticmethod
    def forward(
        ctx: Any,
        q_all: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        sqrt_pi: torch.Tensor,
        a_t: torch.Tensor,
        sb_t: torch.Tensor,
        w_t: torch.Tensor,
        o_norm_w: torch.Tensor,
        d_skip: torch.Tensor,
        wo: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        init_arg: torch.Tensor,
        has_init: bool,
        R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, rms_norm_eps: float,
        use_nvfp4_wo: bool,
        amax_ring: torch.Tensor | None,
        rotate_ring: bool,
        use_rht: bool,
        use_bwd_sr: bool,
        use_delayed_amax: bool,
        headrooms: tuple[float, ...],
        need_core_bwd: bool,
        need_dwo: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)

        B, L, H, D = q_all.shape
        HALF_D = D // 2
        BT = B * T
        M = B * L
        dev = q_all.device
        target_dt = _resolve_cuda_compute_dtype(q_all)
        gemm_dtype = target_dt if target_dt in (torch.bfloat16, torch.float16) else (
            q_all.dtype if q_all.dtype in (torch.bfloat16, torch.float16) else torch.float32
        )
        inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == D)
        qc = (q_all.to(dtype=gemm_dtype) if q_all.dtype != gemm_dtype else q_all)
        kc = (k_all.to(dtype=gemm_dtype) if k_all.dtype != gemm_dtype else k_all)
        vc = (v_all.to(dtype=gemm_dtype) if v_all.dtype != gemm_dtype else v_all)
        qc = qc if inner_ok(qc) else qc.contiguous()
        kc = kc if inner_ok(kc) else kc.contiguous()
        vc = vc if inner_ok(vc) else vc.contiguous()
        spic = sqrt_pi.float().contiguous()
        cosc = cos.float().contiguous()
        sinc = sin.float().contiguous()
        ac = a_t.float().contiguous()
        sbc = sb_t.float().contiguous()
        wc = w_t.float().contiguous()
        onw_f = o_norm_w.float().contiguous()
        ds_f = d_skip.float().contiguous()
        empty = qc.new_empty((0,))

        BLOCK_N_TOK = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid_qkv = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), BT)

        with torch.amp.autocast("cuda", enabled=False):
            q_f = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
            k_w = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
            v_w = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
            rstd_q = torch.empty((BT * N, H), device=dev, dtype=torch.float32)
            rstd_k = torch.empty((BT * N, H), device=dev, dtype=torch.float32)
            _gdn2_qkv_prep_full_fwd_kernel[grid_qkv](
                qc, kc, vc, spic, cosc, sinc, q_f, k_w, v_w, rstd_q, rstd_k,
                qc.stride(0), qc.stride(1), kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
                R, T, N, H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
                BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD, num_warps=4,
            )
            k_w_t = k_w.transpose(-1, -2)
            G = torch.matmul(k_w_t, k_w)
            U = torch.matmul(k_w_t, v_w)
            del k_w, k_w_t, v_w

            eff_has_init = has_init or (R > 0)
            prec = _gdn2_dot_prec(gemm_dtype)
            g_dt = _gdn2_triton_dtype(gemm_dtype)
            if R > 0:
                if R <= 32 and D >= 32:
                    eff_init = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
                    R_PAD = 16 if R <= 16 else 32
                    BLOCK_C = min(32, D)
                    init_arg_k = init_arg.float().contiguous() if has_init else eff_init
                    _gdn2_prefix_s_pre_fwd_kernel[(D // BLOCK_C, B * H)](
                        kc, vc, init_arg_k, eff_init,
                        kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), R,
                        H=H, D=D, R_PAD=R_PAD, BLOCK_C=BLOCK_C,
                        HAS_INIT=has_init, GEMM_DT=g_dt, num_warps=4,
                    )
                else:
                    kp_norm = F.normalize(F.silu(kc[:, :R].float()), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
                    s_pre = torch.matmul(kp_norm.permute(0, 2, 1, 3).float().transpose(-1, -2), vc[:, :R].permute(0, 2, 1, 3).float()) / float(R)
                    eff_init = (init_arg.float() + s_pre) if has_init else s_pre
            elif has_init:
                eff_init = init_arg.float().contiguous()
            else:
                eff_init = torch.empty((1,), device=dev, dtype=torch.float32)

            S_all = torch.empty((B, T, H, D, D), device=dev, dtype=gemm_dtype)
            S_final = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
            BLOCK_N_SCAN = min(32, D)
            grid_scan = (triton.cdiv(D, BLOCK_N_SCAN), B * H)
            if D == 128:
                _gdn2_state_scan_fwd_d128_kernel[grid_scan](
                    G, U, ac, sbc, wc, eff_init, S_all, S_final,
                    T, H, int(n_fwd_heads), HAS_INIT=eff_has_init, BLOCK_N=BLOCK_N_SCAN, PREC=prec, num_warps=4,
                )
            else:
                _gdn2_state_scan_fwd_small_kernel[grid_scan](
                    G, U, ac, sbc, wc, eff_init, S_all, S_final,
                    T, H, int(n_fwd_heads), D=D, HAS_INIT=eff_has_init, BLOCK_N=BLOCK_N_SCAN, PREC=prec, num_warps=4,
                )

            o_mem = torch.matmul(q_f, S_all)
            del q_f

            if R > 0:
                o_pre = torch.empty((B, R, H, D), device=dev, dtype=gemm_dtype)
                if R <= 32 and D >= 32:
                    R_PAD = 16 if R <= 16 else 32
                    _gdn2_prefix_readout_fwd_kernel[(B * H,)](
                        qc, vc, S_final, onw_f, ds_f, o_pre,
                        qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1), o_pre.stride(0), R,
                        H=H, HALF_D=HALF_D, R_PAD=R_PAD, eps=rms_norm_eps,
                        PREC=prec, GEMM_DT=g_dt, num_warps=4,
                    )
                else:
                    qp_norm = F.normalize(F.silu(qc[:, :R].float()), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
                    o_pre_mem = torch.matmul(qp_norm.permute(0, 2, 1, 3), S_final.to(dtype=gemm_dtype))
                    z_pre = o_pre_mem.float() + ds_f.view(1, H, 1, 1) * vc[:, :R].permute(0, 2, 1, 3).float()
                    rstd_pre = torch.rsqrt(z_pre.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
                    o_pre.copy_((z_pre * rstd_pre * onw_f).to(dtype=gemm_dtype).permute(0, 2, 1, 3))
            else:
                o_pre = empty

            delayed = bool(use_nvfp4_wo and use_delayed_amax and amax_ring is not None and (need_core_bwd or need_dwo))
            if use_nvfp4_wo:
                if delayed and rotate_ring:
                    assert amax_ring is not None
                    _exec_rotate_amax_ring(amax_ring, bool(need_core_bwd or need_dwo))
                rstd_o, y_r, sy_r, y_c, sy_c, sy_gr, sy_gc = _exec_gdn2_out_norm_skip_nvfp4_quant(
                    o_mem, vc, o_pre, onw_f, ds_f, R, float(rms_norm_eps), bool(use_rht), True, bool(need_dwo)
                )
                del o_mem, o_pre
                if delayed:
                    assert amax_ring is not None
                    w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_delayed(
                        wo, empty, amax_ring, QKV_SITE_WO, float(headrooms[QKV_SITE_WO]),
                        bool(use_rht), False, False, 0, True, bool(need_core_bwd), False,
                    )
                else:
                    w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_dual(
                        wo, empty, bool(use_rht), False, 0, True, bool(need_core_bwd)
                    )
                out_2d = _nvfp4_scaled_mm_fast(y_r, sy_r, sy_gr, w_r.t(), sw_r, sw_g)
                del y_r, sy_r, w_r, sw_r
            else:
                rstd_o, y_r, sy_r, y_c, sy_c = _exec_gdn2_out_norm_skip_mxfp8_quant(
                    o_mem, vc, o_pre, onw_f, ds_f, R, float(rms_norm_eps), bool(need_dwo)
                )
                del o_mem, o_pre
                sy_gc = sw_g = empty
                w_r, sw_r, w_c, sw_c = _exec_mxfp8_quant_swizzled(wo, False, bool(need_core_bwd))
                out_2d = _mxfp8_scaled_mm(y_r, sy_r, w_r.t(), sw_r)
                del y_r, sy_r, w_r, sw_r

            if out_2d.shape[0] != M:
                out_2d = out_2d.narrow(0, 0, M)
            out_blc = out_2d.view(B, L, wo.shape[0])

        if need_core_bwd or need_dwo:
            ctx.save_for_backward(
                qc, kc, vc, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
                rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
                y_c if need_dwo else empty, sy_c if need_dwo else empty, sy_gc if need_dwo else empty,
                w_c if need_core_bwd else empty, sw_c if need_core_bwd else empty, sw_g if need_core_bwd else empty,
            )
            ctx.amax_ring = amax_ring
            ctx.meta = (
                B, L, H, D, M, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
                bool(use_nvfp4_wo), bool(use_rht), bool(use_bwd_sr), delayed, headrooms,
                wo.dtype, q_all.dtype,
            )
        return out_blc, S_final

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None, grad_S_final: torch.Tensor | None):
        from second_opt.vos.gdn2 import _gdn2_core_bwd_impl

        need_core = any(ctx.needs_input_grad[i] for i in range(9)) or bool(ctx.needs_input_grad[12])
        need_dwo = bool(ctx.needs_input_grad[9])
        if (grad_out is None and grad_S_final is None) or not (need_core or need_dwo):
            return (None,) * 29

        (
            qc, kc, vc, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
            y_c, sy_c, sy_gc, w_c, sw_c, sw_g,
        ) = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        (
            B, L, H, D, M, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
            use_nvfp4_wo, use_rht, use_bwd_sr, delayed, headrooms, wo_dt, q_dt,
        ) = ctx.meta

        dwo = None
        dy_4d = None
        with torch.amp.autocast("cuda", enabled=False):
            if grad_out is not None:
                dout_2d = grad_out.reshape(M, grad_out.shape[-1]).contiguous()
                empty = dout_2d.new_empty((0,))
                if use_nvfp4_wo:
                    if delayed:
                        assert amax_ring is not None
                        do_r, sdo_r, do_c, sdo_c, sdo_g = _exec_nvfp4_single_load_delayed(
                            dout_2d, empty, amax_ring, QKV_SITE_DO, float(headrooms[QKV_SITE_DO]),
                            use_rht, use_bwd_sr, True, 0, need_core, need_dwo, False,
                        )
                    else:
                        seed = _next_wave6_sr_seed() if use_bwd_sr else 0
                        do_r, sdo_r, do_c, sdo_c, sdo_g = _exec_nvfp4_single_load_dual(
                            dout_2d, empty, use_rht, use_bwd_sr, seed, need_core, need_dwo
                        )
                    if need_dwo:
                        dwo = _nvfp4_wgrad_scaled_mm_fast(do_c, sdo_c, sdo_g, y_c.t(), sy_c, sy_gc, wo_dt)
                    if need_core:
                        dy_2d = _nvfp4_scaled_mm_fast(do_r, sdo_r, sdo_g, w_c.t(), sw_c, sw_g)
                        if dy_2d.shape[0] != M:
                            dy_2d = dy_2d.narrow(0, 0, M)
                        dy_4d = dy_2d.view(B, L, H, D)
                else:
                    do_r, sdo_r, do_c, sdo_c = _exec_mxfp8_quant_swizzled(dout_2d, False, need_dwo)
                    if need_dwo:
                        dwo = _mxfp8_wgrad_mm(do_c, sdo_c, y_c, sy_c, wo_dt)
                    if need_core:
                        dy_2d = _mxfp8_scaled_mm(do_r, sdo_r, w_c.t(), sw_c)
                        if dy_2d.shape[0] != M:
                            dy_2d = dy_2d.narrow(0, 0, M)
                        dy_4d = dy_2d.view(B, L, H, D)

            if need_core:
                if dy_4d is None:
                    dy_4d = torch.zeros((B, L, H, D), device=qc.device, dtype=qc.dtype)
                has_dS = grad_S_final is not None
                dS_arg = grad_S_final.float().contiguous() if has_dS else torch.empty((1,), device=qc.device, dtype=torch.float32)
                dq, dk, dv, dspi, da, dsb, dw, donw, dds, dinit = _gdn2_core_bwd_impl(
                    dy_4d, dS_arg, has_dS,
                    qc, kc, vc, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
                    rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init, has_init,
                    R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
                )
                return (
                    dq.to(dtype=q_dt) if (ctx.needs_input_grad[0] and dq.dtype != q_dt) else (dq if ctx.needs_input_grad[0] else None),
                    dk.to(dtype=q_dt) if (ctx.needs_input_grad[1] and dk.dtype != q_dt) else (dk if ctx.needs_input_grad[1] else None),
                    dv.to(dtype=q_dt) if (ctx.needs_input_grad[2] and dv.dtype != q_dt) else (dv if ctx.needs_input_grad[2] else None),
                    dspi if ctx.needs_input_grad[3] else None,
                    da if ctx.needs_input_grad[4] else None,
                    dsb if ctx.needs_input_grad[5] else None,
                    dw if ctx.needs_input_grad[6] else None,
                    donw if ctx.needs_input_grad[7] else None,
                    dds if ctx.needs_input_grad[8] else None,
                    dwo,
                    None, None,
                    dinit if (has_init and ctx.needs_input_grad[12]) else None,
                ) + (None,) * 16

        return (None,) * 9 + (dwo,) + (None,) * 19


# =============================================================================
# 4. Clean Functional Wrappers
# =============================================================================


def fused_add_rmsnorm_shared_qkv_mxfp8(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    *,
    eps: float = 1e-6,
    return_y: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`L2` Pure-Lossless `(Add+)RMSNorm1 + Shared-QKV MXFP8` returning `(x_sum, y_opt, q, k, v)`."""
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        target_dtype = torch.get_autocast_dtype("cuda")
        x_in = _cast_cuda_autocast_fp(x, target_dtype)
    else:
        x_in = x
    r_in = (residual.to(dtype=x_in.dtype) if residual.dtype != x_in.dtype else residual) if residual is not None else None
    nwc = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    wqc = wq if wq.is_contiguous() else wq.contiguous()
    wkc = wk if wk.is_contiguous() else wk.contiguous()
    wvc = wv if wv.is_contiguous() else wv.contiguous()
    grad_en = torch.is_grad_enabled()
    x_sum, y_out, q, k, v = _Wave7AddRMSNormSharedQKVMXFP8Fn.apply(
        x_in, r_in, nwc, wqc, wkc, wvc, float(eps), bool(return_y),
        bool(grad_en and x_in.requires_grad),
        bool(grad_en and r_in is not None and r_in.requires_grad),
        bool(grad_en and nwc.requires_grad),
        bool(grad_en and wqc.requires_grad),
        bool(grad_en and wkc.requires_grad),
        bool(grad_en and wvc.requires_grad),
    )
    return (x_sum if residual is not None else x, y_out if return_y else None, q, k, v)


def fused_add_rmsnorm_asym_kv_qkv_mxfp8(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`L2` Pure-Lossless `(Add+)RMSNorm1 + AsymKV-FA3D MXFP8` returning `(x_sum, q, k, v)`."""
    B, L, D = x.shape
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    s = max(1, int(stride))
    H_k, W_k = (H + s - 1) // s, (W + s - 1) // s
    L_kv = int(n_prefix_tokens) + H * W + max(0, T - 1) * H_k * W_k
    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = _cast_cuda_autocast_fp(x, target_dtype) if (x.is_cuda and torch.is_autocast_enabled("cuda")) else x
    r_in = (residual.to(dtype=x_in.dtype) if residual.dtype != x_in.dtype else residual) if residual is not None else None
    x_2d = x_in.reshape(B * L, D).contiguous()
    r_2d = r_in.reshape(B * L, D).contiguous() if r_in is not None else None
    nwc = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    wqc = wq if wq.is_contiguous() else wq.contiguous()
    wkc = wk if wk.is_contiguous() else wk.contiguous()
    wvc = wv if wv.is_contiguous() else wv.contiguous()
    grad_en = torch.is_grad_enabled()
    x_sum_2d, q_2d, k_2d, v_2d = _Wave7AddRMSNormAsymKVQKVMXFP8Fn.apply(
        x_2d, r_2d, nwc, wqc, wkc, wvc, B, L, int(n_prefix_tokens), T, H, W, s, float(eps),
        bool(grad_en and x_2d.requires_grad),
        bool(grad_en and r_2d is not None and r_2d.requires_grad),
        bool(grad_en and nwc.requires_grad),
        bool(grad_en and wqc.requires_grad),
        bool(grad_en and wkc.requires_grad),
        bool(grad_en and wvc.requires_grad),
    )
    return (
        x_sum_2d.view(B, L, D) if residual is not None else x,
        q_2d.view(B, L, wqc.shape[0]),
        k_2d.view(B, L_kv, wkc.shape[0]),
        v_2d.view(B, L_kv, wvc.shape[0]),
    )


def fused_add_rmsnorm_shared_qkv_nvfp4(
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
    headrooms: tuple[float, ...] = DEFAULT_QKV_HEADROOMS,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`Q1` Blackwell `sm_103` Zero-Pass `(Add+)RMSNorm1 + Shared-QKV NVFP4` returning `(x_sum, y_opt, q, k, v)`."""
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        target_dtype = torch.get_autocast_dtype("cuda")
        x_in = _cast_cuda_autocast_fp(x, target_dtype)
    else:
        x_in = x
    r_in = (residual.to(dtype=x_in.dtype) if residual.dtype != x_in.dtype else residual) if residual is not None else None
    nwc = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    wqc = wq if wq.is_contiguous() else wq.contiguous()
    wkc = wk if wk.is_contiguous() else wk.contiguous()
    wvc = wv if wv.is_contiguous() else wv.contiguous()
    grad_en = torch.is_grad_enabled()
    hr = headrooms if headrooms is DEFAULT_QKV_HEADROOMS else tuple(float(h) for h in headrooms)
    x_sum, y_out, q, k, v = _Wave7AddRMSNormSharedQKVNVFP4Fn.apply(
        x_in, r_in, nwc, wqc, wkc, wvc, amax_ring, float(eps), bool(return_y),
        bool(use_rht), bool(use_bwd_sr), bool(use_delayed_amax and amax_ring is not None), hr,
        bool(grad_en and x_in.requires_grad),
        bool(grad_en and r_in is not None and r_in.requires_grad),
        bool(grad_en and nwc.requires_grad),
        bool(grad_en and wqc.requires_grad),
        bool(grad_en and wkc.requires_grad),
        bool(grad_en and wvc.requires_grad),
    )
    return (x_sum if residual is not None else x, y_out if return_y else None, q, k, v)


def fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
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
    headrooms: tuple[float, ...] = DEFAULT_QKV_HEADROOMS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`Q1` §5.1 Hybrid `AsymKV-FA3D`: `wq` NVFP4 + `AsymKV` `wk/wv` STRICTLY MXFP8."""
    B, L, D = x.shape
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    s = max(1, int(stride))
    H_k, W_k = (H + s - 1) // s, (W + s - 1) // s
    L_kv = int(n_prefix_tokens) + H * W + max(0, T - 1) * H_k * W_k
    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = _cast_cuda_autocast_fp(x, target_dtype) if (x.is_cuda and torch.is_autocast_enabled("cuda")) else x
    r_in = (residual.to(dtype=x_in.dtype) if residual.dtype != x_in.dtype else residual) if residual is not None else None
    x_2d = x_in.reshape(B * L, D).contiguous()
    r_2d = r_in.reshape(B * L, D).contiguous() if r_in is not None else None
    nwc = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    wqc = wq if wq.is_contiguous() else wq.contiguous()
    wkc = wk if wk.is_contiguous() else wk.contiguous()
    wvc = wv if wv.is_contiguous() else wv.contiguous()
    grad_en = torch.is_grad_enabled()
    x_sum_2d, q_2d, k_2d, v_2d = _Wave7AddRMSNormAsymQNVFP4KVMXFP8Fn.apply(
        x_2d, r_2d, nwc, wqc, wkc, wvc, amax_ring,
        B, L, int(n_prefix_tokens), T, H, W, s, float(eps),
        bool(use_rht), bool(use_bwd_sr), bool(use_delayed_amax and amax_ring is not None),
        tuple(float(h) for h in headrooms),
        bool(grad_en and x_2d.requires_grad),
        bool(grad_en and r_2d is not None and r_2d.requires_grad),
        bool(grad_en and nwc.requires_grad),
        bool(grad_en and wqc.requires_grad),
        bool(grad_en and wkc.requires_grad),
        bool(grad_en and wvc.requires_grad),
    )
    return (
        x_sum_2d.view(B, L, D) if residual is not None else x,
        q_2d.view(B, L, wqc.shape[0]),
        k_2d.view(B, L_kv, wkc.shape[0]),
        v_2d.view(B, L_kv, wvc.shape[0]),
    )


def fused_bhld_out_proj_nvfp4(
    attn_bhld: torch.Tensor,
    wo: torch.Tensor,
    *,
    amax_ring: torch.Tensor | None = None,
    rotate_ring: bool = False,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, ...] = DEFAULT_QKV_HEADROOMS,
) -> torch.Tensor:
    """`Q1` Strided `[B, H, L, D]` -> NVFP4 `wo` projection returning `[B, L, d_model]`."""
    target_dtype = _resolve_cuda_compute_dtype(attn_bhld)
    a_in = _cast_cuda_autocast_fp(attn_bhld, target_dtype) if (attn_bhld.is_cuda and torch.is_autocast_enabled("cuda")) else attn_bhld
    woc = wo if wo.is_contiguous() else wo.contiguous()
    grad_en = torch.is_grad_enabled()
    return _Wave7BHLDOutProjNVFP4Fn.apply(
        a_in, woc, amax_ring, bool(rotate_ring), bool(use_rht), bool(use_bwd_sr),
        bool(use_delayed_amax and amax_ring is not None),
        tuple(float(h) for h in headrooms),
        bool(grad_en and a_in.requires_grad),
        bool(grad_en and woc.requires_grad),
    )


def nvfp4_linear_wave7(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    amax_ring: torch.Tensor | None = None,
    rotate_ring: bool = False,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, ...] = DEFAULT_QKV_HEADROOMS,
) -> torch.Tensor:
    """`Q1` Standalone single-load zero-`amax` NVFP4 Linear (`GDN2` `wo` when `gdn2_core_wave6` is active)."""
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        x_in = _cast_cuda_autocast_fp(x, torch.get_autocast_dtype("cuda"))
    else:
        x_in = x
    wc = w if w.is_contiguous() else w.contiguous()
    grad_en = torch.is_grad_enabled()
    hr = headrooms if headrooms is DEFAULT_QKV_HEADROOMS else tuple(float(h) for h in headrooms)
    return _Wave7NVFP4LinearFn.apply(
        x_in, wc, amax_ring, bool(rotate_ring), bool(use_rht), bool(use_bwd_sr),
        bool(use_delayed_amax and amax_ring is not None), hr,
        bool(grad_en and x_in.requires_grad),
        bool(grad_en and wc.requires_grad),
    )


def fused_hyena_outer_gate_wo_mxfp8(
    h_in: torch.Tensor,
    z_in: torch.Tensor,
    v_blh: torch.Tensor,
    shortcut: torch.Tensor,
    out_norm_w: torch.Tensor,
    wo: torch.Tensor,
    *,
    eps: float = 1e-6,
    use_shortcut: bool = False,
) -> torch.Tensor:
    """`L2` Pure-Lossless Fused `HyenaND3D outer_gate + RMSNorm + wo MXFP8` (zero `y_blh` HBM!)."""
    woc = wo if wo.is_contiguous() else wo.contiguous()
    grad_en = torch.is_grad_enabled()
    need_gate = bool(
        grad_en and (
            h_in.requires_grad or (use_shortcut and z_in.requires_grad)
            or v_blh.requires_grad or (use_shortcut and shortcut.requires_grad)
            or out_norm_w.requires_grad
        )
    )
    return _Wave7HyenaOuterGateWoMXFP8Fn.apply(
        h_in, z_in, v_blh, shortcut, out_norm_w, woc, float(eps), bool(use_shortcut),
        need_gate, bool(grad_en and woc.requires_grad),
    )


def fused_hyena_outer_gate_wo_nvfp4(
    h_in: torch.Tensor,
    z_in: torch.Tensor,
    v_blh: torch.Tensor,
    shortcut: torch.Tensor,
    out_norm_w: torch.Tensor,
    wo: torch.Tensor,
    *,
    amax_ring: torch.Tensor | None = None,
    rotate_ring: bool = False,
    eps: float = 1e-6,
    use_shortcut: bool = False,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, ...] = DEFAULT_QKV_HEADROOMS,
) -> torch.Tensor:
    """`Q1` Zero-Pass Fused `HyenaND3D outer_gate + RMSNorm + wo NVFP4` (zero `y_blh` HBM!)."""
    woc = wo if wo.is_contiguous() else wo.contiguous()
    grad_en = torch.is_grad_enabled()
    need_gate = bool(
        grad_en and (
            h_in.requires_grad or (use_shortcut and z_in.requires_grad)
            or v_blh.requires_grad or (use_shortcut and shortcut.requires_grad)
            or out_norm_w.requires_grad
        )
    )
    return _Wave7HyenaOuterGateWoNVFP4Fn.apply(
        h_in, z_in, v_blh, shortcut, out_norm_w, woc, amax_ring, bool(rotate_ring),
        float(eps), bool(use_shortcut), bool(use_rht), bool(use_bwd_sr),
        bool(use_delayed_amax and amax_ring is not None),
        tuple(float(h) for h in headrooms),
        need_gate, bool(grad_en and woc.requires_grad),
    )


def fused_add_cat_prefix(regs: torch.Tensor, x_tok: torch.Tensor, res_tok: torch.Tensor) -> torch.Tensor:
    """1-pass fused `cat([regs, x_tok + res_tok], dim=1)` (`H -> G/A` transition)."""
    return _wave7_fused_add_cat_prefix_v1(regs, x_tok, res_tok)


# =============================================================================
# 5. Eligibility Guards, Composable Mixer/Block/Trunk Patchers & Clean Unpatch
# =============================================================================


def _can_use_wo_mxfp8(wo: nn.Module | None, x: torch.Tensor, M: int) -> bool:
    if not isinstance(wo, FP8Linear) or wo.bias is not None:
        return False
    if _has_module_hooks(wo):
        return False
    if not wo._can_use_fp8(x, M):
        return False
    return (wo.in_features % 32 == 0) and (wo.out_features % 32 == 0)


def _can_use_q1_nvfp4_block(
    blk: nn.Module,
    x: torch.Tensor,
    M: int,
    *,
    require_qkv: bool = True,
) -> bool:
    """Strict §5.1 guard for `Q1` NVFP4 on `blocks[1..n_blocks-2]` (`block[0]` & `block[last]` ALWAYS False!)."""
    if not bool(getattr(blk, "_wave7_q1_qkv_allowed", False)):
        return False
    if not bool(getattr(blk, "nvfp4_qkv_active", True)):
        return False
    if not getattr(blk, "training", True):
        return False
    if not x.is_cuda or not _is_blackwell_cuda(x.device):
        return False
    min_m = int(getattr(blk, "_wave7_nvfp4_min_m", 10000))
    if M < min_m:
        return False
    # Auto-respect Step-90% BF16 cooldown if MLP NVFP4 or FP8Linear was toggled off!
    mlp = getattr(blk, "mlp", None)
    if mlp is not None:
        if hasattr(mlp, "nvfp4_active") and not bool(getattr(mlp, "nvfp4_active")):
            return False
        if hasattr(mlp, "_nvfp4_active") and not bool(getattr(mlp, "_nvfp4_active")):
            return False
        if hasattr(mlp, "_nvfp4_enabled") and not bool(getattr(mlp, "_nvfp4_enabled")):
            return False
        if hasattr(mlp, "fp8_active") and not bool(getattr(mlp, "fp8_active")):
            return False
    mixer = getattr(blk, "mixer", None)
    if mixer is None:
        return False
    roles = ("wq", "wk", "wv") if require_qkv else ("wo",)
    for role in roles:
        lin = getattr(mixer, role, None)
        if not isinstance(lin, FP8Linear) or lin.bias is not None or _has_module_hooks(lin):
            return False
        if not lin._can_use_fp8(x, M):
            return False
        if lin.in_features < 128 or lin.out_features < 128 or (lin.in_features % 64 != 0) or (lin.out_features % 64 != 0):
            return False
    return True


def _get_or_init_qkv_ring(mod: nn.Module, device: torch.device) -> torch.Tensor:
    ring = getattr(mod, "_wave7_qkv_amax_ring", None)
    if not isinstance(ring, torch.Tensor) or ring.device != device:
        ring = create_nvfp4_qkv_amax_ring(device)
        mod.register_buffer("_wave7_qkv_amax_ring", ring, persistent=False)
    return ring


def _wave7_fa3d_run_out_proj(
    self: FlashAttention3D,
    attn_out: torch.Tensor,
    B: int,
    L: int,
    *,
    bhld_wo_fn: Any = None,
) -> torch.Tensor:
    """`Q1` drop-in replacement for `FlashAttention3D._run_out_proj` (uses NVFP4 on `blocks[1..6]`, MXFP8 elsewhere)."""
    if self.wo is None:
        return attn_out.transpose(1, 2).reshape(B, L, self.d_attn)
    if bhld_wo_fn is not None:
        return bhld_wo_fn(attn_out)
    M = B * L
    blk_ref = getattr(self, "_wave7_parent_blk_ref", None)
    parent_blk = blk_ref() if blk_ref is not None else None
    if (
        parent_blk is not None
        and _can_use_q1_nvfp4_block(parent_blk, attn_out, M, require_qkv=False)
        and (self.head_dim % 64 == 0)
        and (self.d_attn % 64 == 0)
        and (self.wo.out_features % 64 == 0)
    ):
        use_delayed = bool(getattr(parent_blk, "_wave7_delayed_amax", True))
        ring = _get_or_init_qkv_ring(parent_blk, attn_out.device) if use_delayed else None
        # Note: QKV already rotated `ring` once this block step; only rotate here if QKV was not NVFP4!
        qkv_rotated = bool(getattr(parent_blk, "_wave7_ring_rotated_this_step", False))
        return fused_bhld_out_proj_nvfp4(
            attn_out,
            self.wo.weight,
            amax_ring=ring,
            rotate_ring=not qkv_rotated,
            use_rht=bool(getattr(parent_blk, "_wave7_use_rht", True)),
            use_bwd_sr=bool(getattr(parent_blk, "_wave7_use_bwd_sr", True)),
            use_delayed_amax=use_delayed,
            headrooms=tuple(getattr(parent_blk, "_wave7_qkv_headrooms", DEFAULT_QKV_HEADROOMS)),
        )
    orig_fn = getattr(self, "_orig_wave7_run_out_proj", None)
    if orig_fn is not None:
        return orig_fn(attn_out, B, L)
    return self.wo(attn_out.transpose(1, 2).reshape(B, L, self.d_attn))


def _wave7_hyena_post_qkv(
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
    wo_fn: Any = None,
) -> torch.Tensor:
    """`L2`/`Q1` HyenaND3D `_forward_from_qkv` fusing `outer_gate + RMSNorm` directly into `wo` (MXFP8 or NVFP4)!"""
    if wo_fn is not None:
        return HyenaND3D._forward_from_qkv(
            self,
            x_5d,
            q_proj,
            k_proj,
            v_proj,
            is_flat=is_flat,
            conditioning=conditioning,
            prompt_mask=prompt_mask,
            z_fg=z_fg,
            wo_fn=wo_fn,
        )
    B, T, H, W, C = q_proj.shape
    M = B * T * H * W
    use_triton = self._use_triton(q_proj)
    wo = self.wo
    blk_ref = getattr(self, "_wave7_parent_blk_ref", None)
    parent_blk = blk_ref() if blk_ref is not None else None
    can_nv4_wo = (
        use_triton and wo is not None and parent_blk is not None
        and _can_use_q1_nvfp4_block(parent_blk, q_proj, M, require_qkv=False)
        and (C % 64 == 0)
    )
    can_fp8_wo = use_triton and wo is not None and _can_use_wo_mxfp8(wo, q_proj, M) and (C % 32 == 0)

    # Coexist cleanly with `loss_corr/hyena_q3_wave7.py` if stacked: preserve its fused `conv1d_t+outer_gate`
    # and seamlessly upgrade `self.wo` to Q1 NVFP4 on blocks[1..6]!
    if getattr(self, "_hyena_q3_wave7_patched", False) or getattr(self, "_hyena_wave7_patched", False):
        orig_fn = getattr(self, "_orig_wave7_hyena_post_qkv", None)
        assert orig_fn is not None
        if can_nv4_wo and parent_blk is not None and wo is not None:
            use_delayed = bool(getattr(parent_blk, "_wave7_delayed_amax", True))
            ring = _get_or_init_qkv_ring(parent_blk, q_proj.device) if use_delayed else None
            qkv_rotated = bool(getattr(parent_blk, "_wave7_ring_rotated_this_step", False))

            def _nv4_hyena_wo_call(y_in: torch.Tensor) -> torch.Tensor:
                return nvfp4_linear_wave7(
                    y_in, wo.weight, amax_ring=ring, rotate_ring=not qkv_rotated,
                    use_rht=bool(getattr(parent_blk, "_wave7_use_rht", True)),
                    use_bwd_sr=bool(getattr(parent_blk, "_wave7_use_bwd_sr", True)),
                    use_delayed_amax=use_delayed,
                    headrooms=tuple(getattr(parent_blk, "_wave7_qkv_headrooms", DEFAULT_QKV_HEADROOMS)),
                )

            wo._wave7_nvfp4_override = _nv4_hyena_wo_call  # type: ignore[attr-defined]
            try:
                return orig_fn(
                    x_5d, q_proj, k_proj, v_proj,
                    is_flat=is_flat, conditioning=conditioning, prompt_mask=prompt_mask, z_fg=z_fg,
                )
            finally:
                if hasattr(wo, "_wave7_nvfp4_override"):
                    delattr(wo, "_wave7_nvfp4_override")
        return orig_fn(
            x_5d, q_proj, k_proj, v_proj,
            is_flat=is_flat, conditioning=conditioning, prompt_mask=prompt_mask, z_fg=z_fg,
        )

    if not (can_nv4_wo or can_fp8_wo):
        orig_fn = getattr(self, "_orig_wave7_hyena_post_qkv", None)
        if orig_fn is not None:
            return orig_fn(
                x_5d, q_proj, k_proj, v_proj,
                is_flat=is_flat, conditioning=conditioning, prompt_mask=prompt_mask, z_fg=z_fg,
            )
        return HyenaND3D._forward_from_qkv(
            self, x_5d, q_proj, k_proj, v_proj,
            is_flat=is_flat, conditioning=conditioning, prompt_mask=prompt_mask, z_fg=z_fg,
        )

    # Run exact pre-outer-gate HyenaND3D pipeline (supports both stock 060f16e and Wave-3 fast kernels!)
    if self.film_mode == "none":
        cond = None
    elif self.film_mode == "external":
        cond = conditioning
    else:
        if x_5d is None:
            raise ValueError(f"x_5d is required for HyenaND3D when film_mode={self.film_mode!r}")
        cond = self._resolve_conditioning(x_5d, conditioning, prompt_mask, z_fg)

    if self.short_conv_mode == "3d":
        assert self.short_conv is not None
        q, k, v = _hyena_dwconv3d_qkv_fwd_op(q_proj, k_proj, v_proj, self.short_conv.weight, self.causal_temporal)
        z, _, _ = _hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
    elif self.short_conv_mode == "spatial_2d":
        assert self.short_conv is not None
        q, k, v = _hyena_dwconv2d_qkv_fwd_op(q_proj, k_proj, v_proj, self.short_conv.weight)
        z, _, _ = _hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
    elif self.short_conv_mode == "separable":
        assert self.short_conv is not None and self.short_conv_t is not None
        qs, ks, vs = _hyena_dwconv2d_qkv_fwd_op(q_proj, k_proj, v_proj, self.short_conv.weight)
        if self.short_conv_t.weight.shape[2] == 3:
            z, v = hyena_fused_dw1d_t_inner_gate(
                qs, ks, vs, self.short_conv_t.weight, self.in_norm_w, self.rms_norm_eps, self.causal_temporal
            )
        else:
            q, k, v = _hyena_dwconv1d_t_qkv_fwd_op(qs, ks, vs, self.short_conv_t.weight, self.causal_temporal)
            z, _, _ = _hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
    else:
        q, k, v = q_proj, k_proj, v_proj
        z, _, _ = _hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)

    if self.spatial_temporal_mode != "3d":
        assert self.temporal_kernel is not None
        kern_blh, coords = self.kernel_gen((1, H, W), conditioning=cond, use_triton=True)
        kern_hw = self.mask.apply_and_to_bhl(kern_blh, coords, use_triton=True).squeeze(2)
        kern_t = self.temporal_kernel(T, conditioning=cond, causal=self.causal_temporal, out_dtype=z.dtype)
        h_hw = _hyena_fftconv2d_v1_fwd_op(
            z, kern_hw, self.shortcut, H - 1, W - 1, self.save_fft_cache and torch.is_grad_enabled()
        )
        if T <= 32:
            h_tot = _hyena_conv1d_t_v1_fwd_op(h_hw, kern_t, self.temporal_kernel.shortcut_t, self.causal_temporal)
        else:
            h_tot = self._conv1d_t_pytorch(h_hw, kern_t, self.temporal_kernel.shortcut_t, self.causal_temporal, self.kernel_group_size)
        h_gate, z_gate, use_sc = h_tot, h_tot, False
    else:
        kern_blh, coords = self.kernel_gen((T, H, W), conditioning=cond, use_triton=True)
        kern_bhl = self.mask.apply_and_to_bhl(kern_blh, coords, use_triton=True)
        if self.causal_temporal:
            kern_bhl = kern_bhl[:, :, T - 1 :, :, :].contiguous()
            crop_t, crop_h, crop_w = 0, H - 1, W - 1
        else:
            crop_t, crop_h, crop_w = T - 1, H - 1, W - 1
        chunk = self.fft_chunk_size
        if chunk == 0:
            if kern_bhl.shape[0] == B and B > 1 and (B * C * T * H * W) >= 8_000_000:
                chunk = -1
            elif (H >= 128 or W >= 128) and C > 128 and self.kernel_group_size == 1:
                chunk = 128
        h_conv = _hyena_fftconv3d_fwd_op(
            z, kern_bhl, crop_t, crop_h, crop_w, chunk, self.save_fft_cache and torch.is_grad_enabled()
        )
        h_gate, z_gate, use_sc = h_conv, z, True

    assert wo is not None
    if can_nv4_wo and parent_blk is not None:
        use_delayed = bool(getattr(parent_blk, "_wave7_delayed_amax", True))
        ring = _get_or_init_qkv_ring(parent_blk, q_proj.device) if use_delayed else None
        qkv_rotated = bool(getattr(parent_blk, "_wave7_ring_rotated_this_step", False))
        out = fused_hyena_outer_gate_wo_nvfp4(
            h_gate, z_gate, v, self.shortcut, self.out_norm_w, wo.weight,
            amax_ring=ring, rotate_ring=not qkv_rotated, eps=self.rms_norm_eps,
            use_shortcut=use_sc,
            use_rht=bool(getattr(parent_blk, "_wave7_use_rht", True)),
            use_bwd_sr=bool(getattr(parent_blk, "_wave7_use_bwd_sr", True)),
            use_delayed_amax=use_delayed,
            headrooms=tuple(getattr(parent_blk, "_wave7_qkv_headrooms", DEFAULT_QKV_HEADROOMS)),
        )
    else:
        out = fused_hyena_outer_gate_wo_mxfp8(
            h_gate, z_gate, v, self.shortcut, self.out_norm_w, wo.weight,
            eps=self.rms_norm_eps, use_shortcut=use_sc,
        )
    return out.view(B, T * H * W, C) if is_flat else out


def _wave7_gdn2_post_qkv(
    self: FrameChunkGatedDeltaNet2,
    x_flat: torch.Tensor,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    L: int,
    thw: tuple[int, int, int],
    is_5d: bool,
    n_prefix_tokens: int = 0,
    frame_vis: torch.Tensor | None = None,
    occ_logit: torch.Tensor | None = None,
    occ_logit_mid: torch.Tensor | None = None,
    init_state: torch.Tensor | None = None,
    return_state: bool = False,
    wo_fn: Any = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """`L2`/`Q1` GDN2 `_forward_from_qkv`:
    - When `gdn2_core_wave6` is NOT attached: fuses `out_norm_skip -> wo` (MXFP8 or NVFP4, ZERO `out_4d` HBM!).
    - When `gdn2_core_wave6` IS attached: preserves `gdn2_core_wave6`'s zero-intermediate core untouched and
      upgrades `self.wo` to Wave 7A NVFP4 on `Q1` `blocks[1..6]`!

    bb0530a: mirrors the full upstream Gen10 signature (`occ_logit` / `occ_logit_mid` / `wo_fn`). Occ kwargs are
    forwarded verbatim to every delegate (only when non-None, so pre-Gen10 delegates keep working), and the fused
    Case-2 core applies upstream's exact `_apply_occ_freeze` (incl. the zero-impact DDP anchor) before the scan.
    """
    occ_kw: dict[str, Any] = {}
    if occ_logit is not None:
        occ_kw["occ_logit"] = occ_logit
    if occ_logit_mid is not None:
        occ_kw["occ_logit_mid"] = occ_logit_mid
    if wo_fn is not None:
        return FrameChunkGatedDeltaNet2._forward_from_qkv(
            self,
            x_flat,
            q_flat,
            k_flat,
            v_flat,
            B=B,
            L=L,
            thw=thw,
            is_5d=is_5d,
            n_prefix_tokens=n_prefix_tokens,
            frame_vis=frame_vis,
            init_state=init_state,
            return_state=return_state,
            wo_fn=wo_fn,
            **occ_kw,
        )
    orig_fn = getattr(self, "_orig_wave7_gdn2_post_qkv", None)
    wo = self.wo
    M = B * L
    blk_ref = getattr(self, "_wave7_parent_blk_ref", None)
    parent_blk = blk_ref() if blk_ref is not None else None
    can_nv4_wo = (
        wo is not None and parent_blk is not None
        and _can_use_q1_nvfp4_block(parent_blk, q_flat, M, require_qkv=False)
        and (self.d_attn % 64 == 0)
    )
    can_fp8_wo = wo is not None and _can_use_wo_mxfp8(wo, q_flat, M)

    # Case 1: `gdn2_core_wave6` is active -> keep zero-intermediate core intact, swap ONLY `wo` for Q1 NVFP4!
    if getattr(self, "_gdn2_core_wave6_patched", False) or getattr(self, "_gdn2_wave6_patched", False):
        if can_nv4_wo and parent_blk is not None and wo is not None:
            orig_wo = self.wo
            use_delayed = bool(getattr(parent_blk, "_wave7_delayed_amax", True))
            ring = _get_or_init_qkv_ring(parent_blk, q_flat.device) if use_delayed else None
            qkv_rotated = bool(getattr(parent_blk, "_wave7_ring_rotated_this_step", False))

            def _nv4_wo_call(o_in: torch.Tensor) -> torch.Tensor:
                return nvfp4_linear_wave7(
                    o_in, orig_wo.weight, amax_ring=ring, rotate_ring=not qkv_rotated,
                    use_rht=bool(getattr(parent_blk, "_wave7_use_rht", True)),
                    use_bwd_sr=bool(getattr(parent_blk, "_wave7_use_bwd_sr", True)),
                    use_delayed_amax=use_delayed,
                    headrooms=tuple(getattr(parent_blk, "_wave7_qkv_headrooms", DEFAULT_QKV_HEADROOMS)),
                )

            # Call original wave6 post_qkv with temporary callable wo? Avoid mutating module dict under compile;
            # call orig_fn with wo=None to get o_flat directly if needed? Even cleaner: swap _nvfp4_wo_fn on wo!
            orig_wo._wave7_nvfp4_override = _nv4_wo_call  # type: ignore[attr-defined]
            try:
                assert orig_fn is not None
                return orig_fn(
                    x_flat, q_flat, k_flat, v_flat,
                    B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=n_prefix_tokens,
                    frame_vis=frame_vis, init_state=init_state, return_state=return_state, **occ_kw,
                )
            finally:
                if hasattr(orig_wo, "_wave7_nvfp4_override"):
                    delattr(orig_wo, "_wave7_nvfp4_override")
        assert orig_fn is not None
        return orig_fn(
            x_flat, q_flat, k_flat, v_flat,
            B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=n_prefix_tokens,
            frame_vis=frame_vis, init_state=init_state, return_state=return_state, **occ_kw,
        )

    # Case 2: Stock 060f16e GDN2 (`D == 128, use_m3 == False`) -> fused `out_norm_skip -> wo` (ZERO `out_4d` HBM!)
    T, H_sp, W_sp = int(thw[0]), int(thw[1]), int(thw[2])
    N = H_sp * W_sp
    R = int(n_prefix_tokens)
    H = self.n_heads
    D = self.head_dim
    can_fused_core = (
        (not self.use_m3)
        and (self.backend != "pytorch")
        and _HAS_TRITON
        and q_flat.is_cuda
        and (D == 128)
        and (wo is not None)
        and (can_nv4_wo or can_fp8_wo)
        and (not torch.compiler.is_compiling())
    )
    if not can_fused_core:
        if orig_fn is not None:
            return orig_fn(
                x_flat, q_flat, k_flat, v_flat,
                B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=n_prefix_tokens,
                frame_vis=frame_vis, init_state=init_state, return_state=return_state, **occ_kw,
            )
        return FrameChunkGatedDeltaNet2._forward_from_qkv(
            self, x_flat, q_flat, k_flat, v_flat,
            B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=n_prefix_tokens,
            frame_vis=frame_vis, init_state=init_state, return_state=return_state, **occ_kw,
        )

    C_in = x_flat.shape[-1]
    x_pool = _GDN2XPoolFn.apply(x_flat, R, T, N) if R > 0 else x_flat.view(B, T, N, C_in).mean(dim=2)
    raw_g = self.gate_up(F.silu(self.gate_down(x_pool)))
    pin_t0 = bool(self.pin_t0_vis and T > 0)
    if pin_t0 and T == 1:
        vis_in = torch.ones((B, 1), device=x_flat.device, dtype=torch.float32)
        if frame_vis is None and torch.is_grad_enabled():
            # DDP(static_graph=True) anchor: keep vis_proj in autograd graph with exact 0 numerical impact
            vis_in = vis_in + 0.0 * self.vis_proj(x_pool).reshape(B, 1).float()
        vis_is_logit = False
    elif frame_vis is not None:
        vis_in = frame_vis.reshape(B, T)
        vis_is_logit = False
    else:
        vis_in = self.vis_proj(x_pool).reshape(B, T)
        vis_is_logit = True
    a_t, sb_t, w_t = _GDN2GateVisFn.apply(raw_g, vis_in, H, D, pin_t0, vis_is_logit)
    if hasattr(self, "_apply_occ_freeze"):
        # Exact upstream bb0530a S4 fast-path order (non-M3 ignores the returned `g_occ`).
        eff_occ_logit = occ_logit if occ_logit is not None else occ_logit_mid
        a_t, sb_t, w_t, _ = self._apply_occ_freeze(a_t, sb_t, w_t, eff_occ_logit, B, T)
    elif occ_kw:
        raise TypeError("occ_logit/occ_logit_mid passed to a pre-Gen10 FrameChunkGatedDeltaNet2 without occ-freeze")
    sal_all = self.salience_proj(x_flat)
    sqrt_pi = _GDN2SalSqrtPiFn.apply(sal_all, R, T, N)

    q_all = q_flat.view(B, L, H, D)
    k_all = k_flat.view(B, L, H, D)
    v_all = v_flat.view(B, L, H, D)
    if self.use_2d_rope:
        cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
    else:
        cos = sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

    nf = self.n_fwd_heads if (self.bidirectional and T > 1) else H
    has_init = init_state is not None
    init_arg = init_state.float() if has_init else torch.empty((1,), device=x_flat.device, dtype=torch.float32)
    assert wo is not None
    grad_en = torch.is_grad_enabled()
    need_core_bwd = bool(
        grad_en and (
            q_all.requires_grad or k_all.requires_grad or v_all.requires_grad
            or sqrt_pi.requires_grad or a_t.requires_grad or sb_t.requires_grad or w_t.requires_grad
            or self.o_norm_w.requires_grad or self.d_skip.requires_grad
            or (has_init and init_arg.requires_grad)
        )
    )
    use_delayed = bool(can_nv4_wo and parent_blk is not None and getattr(parent_blk, "_wave7_delayed_amax", True))
    ring = _get_or_init_qkv_ring(parent_blk, q_flat.device) if (use_delayed and parent_blk is not None) else None
    qkv_rotated = bool(parent_blk is not None and getattr(parent_blk, "_wave7_ring_rotated_this_step", False))

    out, S_final = _Wave7GDN2CoreWoFusedFn.apply(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip, wo.weight,
        cos, sin, init_arg, has_init, R, T, N, nf, bool(self.use_2d_rope), float(self.rms_norm_eps),
        bool(can_nv4_wo), ring, not qkv_rotated,
        bool(getattr(parent_blk, "_wave7_use_rht", True)) if parent_blk is not None else True,
        bool(getattr(parent_blk, "_wave7_use_bwd_sr", True)) if parent_blk is not None else True,
        use_delayed,
        tuple(getattr(parent_blk, "_wave7_qkv_headrooms", DEFAULT_QKV_HEADROOMS)) if parent_blk is not None else DEFAULT_QKV_HEADROOMS,
        need_core_bwd, bool(grad_en and wo.weight.requires_grad),
    )
    if is_5d:
        out = out.view(B, T, H_sp, W_sp, self.d_model)
    return (out, S_final) if return_state else out


def _wave7_yaad_post_qkv(
    self: Any,
    x_flat: torch.Tensor,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    L: int,
    thw: tuple[int, int, int],
    is_5d: bool,
    n_prefix_tokens: int = 0,
    prompt_mask: torch.Tensor | None = None,
    yaad_vis_override: torch.Tensor | None = None,
    yaad_vis_tf_alpha: float = 0.0,
    init_state: Any = None,
    return_state: bool = False,
) -> Any:
    """`Q1` `YaadETTTMemoryBlock._forward_from_qkv` upgrading `self.wo` to Wave 7A NVFP4 on `blocks[1..n-2]` (`[P0-1]`)."""
    orig_fn = getattr(self, "_orig_wave7_yaad_post_qkv", None)
    assert orig_fn is not None
    wo = getattr(self, "wo", None)
    M = B * L
    blk_ref = getattr(self, "_wave7_parent_blk_ref", None)
    parent_blk = blk_ref() if blk_ref is not None else None
    can_nv4_wo = (
        wo is not None
        and parent_blk is not None
        and _can_use_q1_nvfp4_block(parent_blk, q_flat, M, require_qkv=False)
        and (int(getattr(self, "d_model", 0)) % 64 == 0)
    )
    if can_nv4_wo and parent_blk is not None and wo is not None:
        use_delayed = bool(getattr(parent_blk, "_wave7_delayed_amax", True))
        ring = _get_or_init_qkv_ring(parent_blk, q_flat.device) if use_delayed else None
        qkv_rotated = bool(getattr(parent_blk, "_wave7_ring_rotated_this_step", False))

        def _nv4_yaad_wo_call(o_in: torch.Tensor) -> torch.Tensor:
            return nvfp4_linear_wave7(
                o_in, wo.weight, amax_ring=ring, rotate_ring=not qkv_rotated,
                use_rht=bool(getattr(parent_blk, "_wave7_use_rht", True)),
                use_bwd_sr=bool(getattr(parent_blk, "_wave7_use_bwd_sr", True)),
                use_delayed_amax=use_delayed,
                headrooms=tuple(getattr(parent_blk, "_wave7_qkv_headrooms", DEFAULT_QKV_HEADROOMS)),
            )

        wo._wave7_nvfp4_override = _nv4_yaad_wo_call  # type: ignore[attr-defined]
        try:
            return orig_fn(
                x_flat, q_flat, k_flat, v_flat,
                B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=n_prefix_tokens,
                prompt_mask=prompt_mask, yaad_vis_override=yaad_vis_override,
                yaad_vis_tf_alpha=yaad_vis_tf_alpha, init_state=init_state, return_state=return_state,
            )
        finally:
            if hasattr(wo, "_wave7_nvfp4_override"):
                delattr(wo, "_wave7_nvfp4_override")
    return orig_fn(
        x_flat, q_flat, k_flat, v_flat,
        B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=n_prefix_tokens,
        prompt_mask=prompt_mask, yaad_vis_override=yaad_vis_override,
        yaad_vis_tf_alpha=yaad_vis_tf_alpha, init_state=init_state, return_state=return_state,
    )


class _Wave7BlockMixin:
    """Shared `L2 + Q1` Cross-Block Deferred Residual & QKV/O dispatch mixin for `VOSHybridBlock` stacks."""

    nvfp4_qkv_active: bool = True
    _wave7_q1_qkv_allowed: bool = False
    _wave7_nvfp4_min_m: int = 10000
    _wave7_use_rht: bool = True
    _wave7_use_bwd_sr: bool = True
    _wave7_delayed_amax: bool = True
    _wave7_qkv_headrooms: tuple[float, ...] = DEFAULT_QKV_HEADROOMS
    _wave7_ring_rotated_this_step: bool = False

    def _wave7_can_lab_asym_qkv(
        self,
        x_base: torch.Tensor,
        thw: tuple[int, int, int],
        n_prefix_tokens: int,
        attn_mask: torch.Tensor | None,
        *,
        want_asym: bool,
    ) -> bool:
        """Eligibility check for lab `FusedAsymKVFlashAttention3D` (which sets `_skip_fused_shared_qkv=True`)."""
        mixer = self.mixer
        if not isinstance(mixer, FusedAsymKVFlashAttention3D):
            return False
        D = x_base.shape[-1]
        if not x_base.is_cuda or D > 8192 or (D % 32 != 0):
            return False
        if not getattr(self, "fp8_active", True):
            return False
        if _has_module_hooks(self.norm1) or _has_module_hooks(mixer):
            return False
        wq, wk, wv = mixer.wq, mixer.wk, mixer.wv
        if not (isinstance(wq, FP8Linear) and isinstance(wk, FP8Linear) and isinstance(wv, FP8Linear)):
            return False
        if wq.bias is not None or wk.bias is not None or wv.bias is not None:
            return False
        if wq.fp8_cfg.recipe != "mxfp8" or wk.fp8_cfg.recipe != "mxfp8" or wv.fp8_cfg.recipe != "mxfp8":
            return False
        if _has_module_hooks(wq) or _has_module_hooks(wk) or _has_module_hooks(wv):
            return False
        B = int(x_base.shape[0])
        T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
        R = int(n_prefix_tokens)
        L_q = R + T * H * W
        M_q = B * L_q
        if want_asym:
            if getattr(mixer, "pool_mode", "avg") != "avg":
                return False
            s = int(getattr(mixer, "asym_kv_stride", 2))
            if s not in (2, 3, 4) or T <= 1:
                return False
            H_k, W_k = (H + s - 1) // s, (W + s - 1) // s
            L_kv = R + H * W + (T - 1) * H_k * W_k
            if attn_mask is not None and attn_mask.shape[-1] != L_kv:
                return False
            M_kv = B * L_kv
            return wq._can_use_fp8(x_base, M_q) and wk._can_use_fp8(x_base, M_kv) and wv._can_use_fp8(x_base, M_kv)
        return wq._can_use_fp8(x_base, M_q) and wk._can_use_fp8(x_base, M_q) and wv._can_use_fp8(x_base, M_q)

    def _wave7_run_fa3d_from_qkv(
        self,
        q_flat: torch.Tensor,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        *,
        B: int,
        L: int,
        thw: tuple[int, int, int],
        is_5d: bool,
        n_prefix_tokens: int,
        return_kv: bool,
        used_asym: bool,
        attn_mask: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        v_resid_lambda: Any = None,
    ) -> Any:
        """Dispatch cleanly across stock `060f16e` `FlashAttention3D`, lab `FusedPrepFlashAttention3D`, and `FusedAsymKVFlashAttention3D`."""
        mixer = self.mixer
        if isinstance(mixer, FusedAsymKVFlashAttention3D) and used_asym:
            _T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
            s = int(getattr(mixer, "asym_kv_stride", 2))
            H_k, W_k = (H + s - 1) // s, (W + s - 1) // s
            L_kv = int(k_flat.shape[1])
            return mixer._forward_from_asym_qkv(
                q_flat.view(B, L, mixer.n_heads, mixer.head_dim),
                k_flat.view(B, L_kv, mixer.n_kv_heads, mixer.head_dim),
                v_flat.view(B, L_kv, mixer.n_kv_heads, mixer.head_dim),
                B=B,
                L_q=L,
                thw=thw,
                kv_hw=(H_k, W_k),
                is_5d=is_5d,
                n_prefix_tokens=n_prefix_tokens,
                return_kv=return_kv,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
            )
        if isinstance(mixer, FusedPrepFlashAttention3D) and not used_asym:
            return mixer._forward_from_qkv(
                q_flat.view(B, L, mixer.n_heads, mixer.head_dim),
                k_flat.view(B, L, mixer.n_kv_heads, mixer.head_dim),
                v_flat.view(B, L, mixer.n_kv_heads, mixer.head_dim),
                B=B,
                L=L,
                thw=thw,
                is_5d=is_5d,
                is_causal=None,
                attn_mask=attn_mask,
                n_prefix_tokens=n_prefix_tokens,
                return_kv=return_kv,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
            )
        # Stock 060f16e `FlashAttention3D._forward_from_qkv` takes 3D `(q_flat, k_flat, v_flat)` + `kv_cos_sin=`.
        # Call unbound `FlashAttention3D._forward_from_qkv` so even `FusedPrepFlashAttention3D` over a `060f16e`
        # `asym_kv_pool=True` block executes AsymKV + `mixer._run_out_proj` cleanly!
        kv_cs = (
            mixer._get_asym_kv_rope(thw, q_flat.device, stride=mixer.asym_kv_stride, t_offset=0)
            if (used_asym and mixer.use_3d_rope) else None
        )
        if getattr(mixer, "_s15_generic_patched", False):
            return mixer._forward_from_qkv(
                q_flat,
                k_flat,
                v_flat,
                B=B,
                L=L,
                thw=thw,
                is_5d=is_5d,
                is_causal=None,
                attn_mask=attn_mask,
                n_prefix_tokens=n_prefix_tokens,
                return_kv=return_kv,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
                kv_cos_sin=kv_cs,
            )
        return FlashAttention3D._forward_from_qkv(
            mixer,
            q_flat,
            k_flat,
            v_flat,
            B=B,
            L=L,
            thw=thw,
            is_5d=is_5d,
            is_causal=None,
            attn_mask=attn_mask,
            n_prefix_tokens=n_prefix_tokens,
            return_kv=return_kv,
            v0_resid=v0_resid,
            v_resid_lambda=v_resid_lambda,
            kv_cos_sin=kv_cs,
        )

    def _wave7_run_norm1_qkv(
        self,
        x_base: torch.Tensor,
        pending_res: torch.Tensor | None,
        *,
        thw: tuple[int, int, int] | None,
        n_prefix_tokens: int,
        return_y: bool,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """Execute fused `(Add+)RMSNorm1 + QKV` (Q1 NVFP4 or L2 MXFP8 or BF16 fallback).

        Returns `(x_sum, h_opt, q, k, v, used_asym_kv)`.
        """
        M = x_base.numel() // x_base.shape[-1]
        self._wave7_ring_rotated_this_step = False

        # Check AsymKV-FA3D eligibility first (both stock 060f16e `asym_kv_pool` AND lab `FusedAsymKVFlashAttention3D`!)
        is_lab_asym_mixer = (self.kind == "A" and isinstance(self.mixer, FusedAsymKVFlashAttention3D))
        lab_wants_asym = (
            is_lab_asym_mixer
            and thw is not None
            and self.mixer._should_use_asym_kv(thw, is_causal=None, attn_mask=attn_mask, external_kv=None)
        )
        is_asym = (
            self.kind == "A"
            and thw is not None
            and (
                (lab_wants_asym and self._wave7_can_lab_asym_qkv(x_base, thw, n_prefix_tokens, attn_mask, want_asym=True))
                or (
                    not is_lab_asym_mixer
                    and _native_can_asym_qkv(
                        self.norm1, self.mixer, x_base, thw=thw, n_prefix_tokens=n_prefix_tokens, attn_mask=attn_mask
                    )
                )
            )
        )
        if is_asym:
            assert thw is not None
            B, L, D = x_base.shape if x_base.ndim == 3 else (x_base.shape[0], thw[0] * thw[1] * thw[2], x_base.shape[-1])
            x_3d = x_base if x_base.ndim == 3 else x_base.reshape(B, L, D)
            r_3d = (pending_res if pending_res.ndim == 3 else pending_res.reshape(B, L, D)) if pending_res is not None else None
            asym_stride = int(getattr(self.mixer, "asym_kv_stride", 2))
            if _can_use_q1_nvfp4_block(self, x_3d, M, require_qkv=True):
                use_delayed = bool(getattr(self, "_wave7_delayed_amax", True))
                ring = _get_or_init_qkv_ring(self, x_3d.device) if use_delayed else None
                self._wave7_ring_rotated_this_step = use_delayed
                x_sum_3d, q, k, v = fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
                    x_3d, r_3d, self.norm1.weight,
                    self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                    thw=thw, n_prefix_tokens=n_prefix_tokens, stride=asym_stride,
                    amax_ring=ring, eps=float(self.norm1.eps),
                    use_rht=bool(self._wave7_use_rht), use_bwd_sr=bool(self._wave7_use_bwd_sr),
                    use_delayed_amax=use_delayed, headrooms=self._wave7_qkv_headrooms,
                )
            else:
                x_sum_3d, q, k, v = fused_add_rmsnorm_asym_kv_qkv_mxfp8(
                    x_3d, r_3d, self.norm1.weight,
                    self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                    thw=thw, n_prefix_tokens=n_prefix_tokens, stride=asym_stride,
                    eps=float(self.norm1.eps),
                )
            x_sum = x_sum_3d if x_base.ndim == 3 else x_sum_3d.view(x_base.shape)
            return x_sum, None, q, k, v, True

        if is_lab_asym_mixer:
            can_qkv_fp8 = (
                (not lab_wants_asym)
                and thw is not None
                and self._wave7_can_lab_asym_qkv(x_base, thw, n_prefix_tokens, attn_mask, want_asym=False)
            )
        else:
            can_qkv_fp8 = _native_can_qkv(self.norm1, self.mixer, x_base, thw=thw)
        if can_qkv_fp8:
            if _can_use_q1_nvfp4_block(self, x_base, M, require_qkv=True):
                use_delayed = bool(getattr(self, "_wave7_delayed_amax", True))
                ring = _get_or_init_qkv_ring(self, x_base.device) if use_delayed else None
                self._wave7_ring_rotated_this_step = use_delayed
                x_sum, h_opt, q, k, v = fused_add_rmsnorm_shared_qkv_nvfp4(
                    x_base, pending_res, self.norm1.weight,
                    self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                    amax_ring=ring, eps=float(self.norm1.eps), return_y=return_y,
                    use_rht=bool(self._wave7_use_rht), use_bwd_sr=bool(self._wave7_use_bwd_sr),
                    use_delayed_amax=use_delayed, headrooms=self._wave7_qkv_headrooms,
                )
            else:
                x_sum, h_opt, q, k, v = fused_add_rmsnorm_shared_qkv_mxfp8(
                    x_base, pending_res, self.norm1.weight,
                    self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                    eps=float(self.norm1.eps), return_y=return_y,
                )
            return x_sum, h_opt, q, k, v, False

        # Pure BF16 / Cooldown / Eval fallback
        if pending_res is not None:
            x_sum, h = self.norm1.add_norm(x_base, pending_res)
        else:
            x_sum = x_base
            h = self.norm1(x_base)
        return x_sum, h, None, None, None, False  # type: ignore[return-value]

    def _wave7_apply_norm2_mlp_pair(
        self,
        x_base: torch.Tensor,
        mix_delta: torch.Tensor,
        dp: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run fused `Add+RMSNorm2 + MLP` returning deferred `(x_sum, mlp_delta)` (ZERO eager inter-block add!)."""
        mlp = self.mlp
        # 1. Wave 6A / lab NVFP4 MLP
        if isinstance(mlp, Wave6NVFP4ReLU2MLP) and hasattr(self, "_can_use_fused_norm2_nvfp4"):
            M = x_base.numel() // x_base.shape[-1]
            if self._can_use_fused_norm2_nvfp4(x_base, M):
                use_delayed = bool(getattr(mlp, "nvfp4_wave6_delayed_amax", True))
                ring = mlp._get_or_init_amax_ring(x_base.device) if use_delayed else None
                x_sum, mlp_out = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
                    x_base, mix_delta, self.norm2.weight, mlp.w1.weight, mlp.w2.weight,
                    amax_ring=ring, eps=float(self.norm2.eps),
                    use_rht=bool(getattr(mlp, "nvfp4_use_rht", True)),
                    use_bwd_sr=bool(getattr(mlp, "nvfp4_use_bwd_sr", True)),
                    use_delayed_amax=use_delayed,
                    headrooms=tuple(getattr(mlp, "nvfp4_wave6_headrooms", DEFAULT_SITE_HEADROOMS)),
                )
                return x_sum, _drop_path(mlp_out, dp, self.training)
        # 2. Native 060f16e NVFP4 MLP (upgraded to Wave 6A or stock native)
        if _native_nvfp4_mod is not None and _native_nvfp4_mod.can_use_fused_add_rmsnorm_nvfp4_mlp(self.norm2, mlp, x_base):
            if isinstance(mlp, Wave6NativeNVFP4VOSMLP):
                use_delayed = bool(getattr(mlp, "nvfp4_wave6_delayed_amax", True))
                ring = mlp._get_or_init_amax_ring(x_base.device) if use_delayed else None
                x_sum, mlp_out = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
                    x_base, mix_delta, self.norm2.weight, mlp.w1.weight, mlp.w2.weight,
                    amax_ring=ring, eps=float(self.norm2.eps),
                    use_rht=bool(getattr(mlp, "_nvfp4_use_rht", True)),
                    use_bwd_sr=bool(getattr(mlp, "_nvfp4_use_bwd_sr", True)),
                    use_delayed_amax=use_delayed,
                    headrooms=tuple(getattr(mlp, "nvfp4_wave6_headrooms", DEFAULT_SITE_HEADROOMS)),
                )
            else:
                x_sum, mlp_out = _native_nvfp4_mod.fused_add_rmsnorm_nvfp4_relu2_mlp(
                    x_base, mix_delta, self.norm2.weight, mlp.w1.weight, mlp.w2.weight,
                    eps=float(self.norm2.eps),
                    use_rht=bool(getattr(mlp, "_nvfp4_use_rht", True)),
                    use_bwd_sr=bool(getattr(mlp, "_nvfp4_use_bwd_sr", True)),
                )
            return x_sum, _drop_path(mlp_out, dp, self.training)
        # 3. Fused MXFP8 Add+RMSNorm2 + ReLU^2 MLP
        from second_opt.vos import fp8_fused as _fp8f
        can_w1, can_full = _fp8f.can_use_fused_add_rmsnorm_mlp(self.norm2, mlp, x_base)
        if can_full:
            x_sum, mlp_out = _fp8f.fused_add_rmsnorm_relu2_mxfp8_mlp(
                x_base, mix_delta, self.norm2.weight, mlp.w1.weight, mlp.w2.weight, eps=float(self.norm2.eps)
            )
            return x_sum, _drop_path(mlp_out, dp, self.training)
        if can_w1:
            x_sum, h_pre = _fp8f.fused_add_rmsnorm_linear_mxfp8(
                x_base, mix_delta, self.norm2.weight, mlp.w1.weight, eps=float(self.norm2.eps)
            )
            return x_sum, _drop_path(mlp.w2(F.relu(h_pre).square()), dp, self.training)
        # 4. Pure BF16 / Cooldown fallback
        x_sum, h2 = self.norm2.add_norm(x_base, mix_delta)
        return x_sum, _drop_path(mlp(h2), dp, self.training)

    def forward_flat_registers_pending(
        self,
        x_cat: torch.Tensor,
        pending_res: torch.Tensor | None = None,
        *,
        grid_thw: tuple[int, int, int],
        n_prefix_tokens: int,
        prompt_mask: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
        return_kv: bool = False,
        defer_output_residual: bool = False,
        return_x_in_sum: bool = False,
    ) -> Any:
        """Execute a `'G'`, `'Y'`, or `'A'` block with optional incoming AND outgoing deferred residuals (`L2 + Q1`)!"""
        if self.kind == "H":
            raise ValueError("forward_flat_registers_pending is only valid for kind in ('G', 'Y', 'A')")
        if (
            (self.kind == "G" and occ_logit is not None and getattr(self, "_gdn2_accepts_occ_freeze", False))
            or (self.kind == "A" and salience_map is not None and getattr(self, "_fa_accepts_salience", False))
        ):
            extra_kw: dict[str, Any] = {}
            if occ_logit is not None:
                extra_kw["occ_logit"] = occ_logit
            if salience_map is not None:
                extra_kw["salience_map"] = salience_map
            return super().forward_flat_registers_pending(  # type: ignore[misc]
                x_cat, pending_res, grid_thw=grid_thw, n_prefix_tokens=n_prefix_tokens,
                prompt_mask=prompt_mask, v0_resid=v0_resid, return_kv=return_kv,
                defer_output_residual=defer_output_residual, return_x_in_sum=return_x_in_sum,
                **extra_kw,
            )
        B, L_cat, _ = x_cat.shape
        T, H, W = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
        R = int(n_prefix_tokens)
        dp = self.drop_path
        kv_out: tuple[torch.Tensor, torch.Tensor] | None = None

        need_h = self.kind in ("G", "Y")
        x_sum, h_cat, q_flat, k_flat, v_flat, used_asym = self._wave7_run_norm1_qkv(
            x_cat, pending_res, thw=(T, H, W), n_prefix_tokens=R, return_y=need_h, attn_mask=None
        )
        if self.kind == "G":
            if q_flat is not None:
                assert h_cat is not None
                mix_raw = self.mixer._forward_from_qkv(
                    h_cat, q_flat, k_flat, v_flat, B=B, L=L_cat, thw=(T, H, W), is_5d=False, n_prefix_tokens=R
                )
            else:
                assert h_cat is not None
                mix_raw = self.mixer(h_cat, grid_thw=(T, H, W), n_prefix_tokens=R)
        elif self.kind == "Y":
            if q_flat is not None:
                assert h_cat is not None
                mix_raw = self.mixer._forward_from_qkv(
                    h_cat, q_flat, k_flat, v_flat,
                    B=B, L=L_cat, thw=(T, H, W), is_5d=False, n_prefix_tokens=R,
                    prompt_mask=prompt_mask,
                )
            else:
                assert h_cat is not None
                mix_raw = self.mixer(h_cat, grid_thw=(T, H, W), n_prefix_tokens=R, prompt_mask=prompt_mask)
        else:
            fa_kw_r: dict[str, Any] = {"grid_thw": (T, H, W), "n_prefix_tokens": R}
            if self.use_value_resid and v0_resid is not None:
                fa_kw_r["v0_resid"] = v0_resid
                fa_kw_r["v_resid_lambda"] = self.v_resid_logit
            if q_flat is not None:
                fa_res = self._wave7_run_fa3d_from_qkv(
                    q_flat, k_flat, v_flat, B=B, L=L_cat, thw=(T, H, W), is_5d=False,
                    n_prefix_tokens=R, return_kv=return_kv, used_asym=used_asym,
                    attn_mask=None, v0_resid=fa_kw_r.get("v0_resid"),
                    v_resid_lambda=fa_kw_r.get("v_resid_lambda"),
                )
                if return_kv:
                    mix_raw, kv_out = fa_res
                else:
                    mix_raw = fa_res
            else:
                assert h_cat is not None
                if return_kv:
                    mix_raw, kv_out = self.mixer(h_cat, return_kv=True, **fa_kw_r)
                else:
                    mix_raw = self.mixer(h_cat, **fa_kw_r)

        mix_cat = _drop_path(mix_raw, dp, self.training)
        out_base, out_delta = self._wave7_apply_norm2_mlp_pair(x_sum, mix_cat, dp)
        out_val: Any = (out_base, out_delta) if defer_output_residual else (out_base + out_delta)
        if return_x_in_sum:
            return (out_val, kv_out, x_sum) if return_kv else (out_val, x_sum)
        return (out_val, kv_out) if return_kv else out_val

    def forward_5d_pending(
        self,
        x: torch.Tensor,
        pending_res: torch.Tensor | None = None,
        *,
        prompt_mask: torch.Tensor | None = None,
        conditioning: torch.Tensor | None = None,
        registers: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        vis_gate: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
        return_kv: bool = False,
        defer_output_residual: bool = False,
        return_x_in_sum: bool = False,
    ) -> Any:
        """Execute a 5D `'H'`, `'G'`, `'Y'`, or `'A'` block with optional incoming AND outgoing deferred residuals!"""
        if (
            (self.kind == "G" and occ_logit is not None and getattr(self, "_gdn2_accepts_occ_freeze", False))
            or (self.kind == "A" and salience_map is not None and getattr(self, "_fa_accepts_salience", False))
        ):
            extra_kw: dict[str, Any] = {}
            if occ_logit is not None:
                extra_kw["occ_logit"] = occ_logit
            if salience_map is not None:
                extra_kw["salience_map"] = salience_map
            return super().forward_5d_pending(  # type: ignore[misc]
                x, pending_res, prompt_mask=prompt_mask, conditioning=conditioning,
                registers=registers, v0_resid=v0_resid, vis_gate=vis_gate,
                return_kv=return_kv, defer_output_residual=defer_output_residual,
                return_x_in_sum=return_x_in_sum, **extra_kw,
            )
        dp = self.drop_path
        kv_out: tuple[torch.Tensor, torch.Tensor] | None = None

        if registers is not None and self.kind != "H":
            B, T, H, W, C = x.shape
            R = registers.shape[1]
            if pending_res is not None:
                x_cat = fused_add_cat_prefix(registers, x.reshape(B, T * H * W, C), pending_res.reshape(B, T * H * W, C))
            else:
                x_cat = torch.cat([registers, x.reshape(B, T * H * W, C)], dim=1)
            if self.kind == "G" and self._gdn2_accepts_vis and vis_gate is not None:
                h_cat = self.norm1(x_cat)
                mix_raw = self.mixer(h_cat, grid_thw=(T, H, W), n_prefix_tokens=R, vis_gate=vis_gate)
                mix_cat = _drop_path(mix_raw, dp, self.training)
                out_base, out_delta = self._wave7_apply_norm2_mlp_pair(x_cat, mix_cat, dp)
                x_in_s = x_cat if return_x_in_sum else None
                if defer_output_residual:
                    x_out: Any = (out_base[:, R:].view(B, T, H, W, C), out_delta[:, R:].view(B, T, H, W, C))
                    reg_out = out_base[:, :R] + out_delta[:, :R]
                else:
                    out_cat = out_base + out_delta
                    x_out = out_cat[:, R:].view(B, T, H, W, C)
                    reg_out = out_cat[:, :R]
            else:
                res_cat = self.forward_flat_registers_pending(
                    x_cat, None, grid_thw=(T, H, W), n_prefix_tokens=R,
                    prompt_mask=prompt_mask, v0_resid=v0_resid,
                    return_kv=return_kv, defer_output_residual=defer_output_residual, return_x_in_sum=return_x_in_sum,
                )
                if return_x_in_sum:
                    if return_kv:
                        out_cat, kv_out, x_in_s = res_cat
                    else:
                        out_cat, x_in_s = res_cat
                else:
                    if return_kv:
                        out_cat, kv_out = res_cat
                    else:
                        out_cat = res_cat
                    x_in_s = None
                if defer_output_residual:
                    out_base, out_delta = out_cat
                    x_out = (out_base[:, R:].view(B, T, H, W, C), out_delta[:, R:].view(B, T, H, W, C))
                    reg_out = out_base[:, :R] + out_delta[:, :R]
                else:
                    x_out = out_cat[:, R:].view(B, T, H, W, C)
                    reg_out = out_cat[:, :R]
            if return_x_in_sum:
                x_in_5d = x_in_s[:, R:].view(B, T, H, W, C) if x_in_s is not None else x
                return (x_out, reg_out, kv_out, x_in_5d) if return_kv else (x_out, reg_out, x_in_5d)
            return (x_out, reg_out, kv_out) if return_kv else (x_out, reg_out)

        if self.kind == "H":
            need_h = getattr(self.mixer, "film_mode", "none") != "none"
            x_sum, h_5d, q_p, k_p, v_p, _ = self._wave7_run_norm1_qkv(
                x, pending_res, thw=None, n_prefix_tokens=0, return_y=need_h, attn_mask=None
            )
            if q_p is not None:
                mix_raw = self.mixer._forward_from_qkv(h_5d, q_p, k_p, v_p, prompt_mask=prompt_mask, conditioning=conditioning)
            else:
                assert h_5d is not None
                mix_raw = self.mixer(h_5d, prompt_mask=prompt_mask, conditioning=conditioning)
            mix_out = _drop_path(mix_raw, dp, self.training)
            out_base, out_delta = self._wave7_apply_norm2_mlp_pair(x_sum, mix_out, dp)
            out_val: Any = (out_base, out_delta) if defer_output_residual else (out_base + out_delta)
            if registers is not None:
                if return_x_in_sum:
                    return (out_val, registers, None, x_sum) if return_kv else (out_val, registers, x_sum)
                return (out_val, registers, None) if return_kv else (out_val, registers)
            if return_x_in_sum:
                return (out_val, None, x_sum) if return_kv else (out_val, x_sum)
            return (out_val, None) if return_kv else out_val

        # Non-register 'G', 'Y', or 'A' on 5D input
        B, T, H, W, C = x.shape
        L = T * H * W
        x_flat = x.reshape(B, L, C)
        r_flat = pending_res.reshape(B, L, C) if pending_res is not None else None
        if self.kind == "G":
            if self._gdn2_accepts_vis and vis_gate is not None:
                x_sum_5d, h_5d = self.norm1.add_norm(x, pending_res) if pending_res is not None else (x, self.norm1(x))
                mix_raw = self.mixer(h_5d, vis_gate=vis_gate)
                x_sum = x_sum_5d
            else:
                x_sum_f, h_f, q_f, k_f, v_f, _ = self._wave7_run_norm1_qkv(
                    x_flat, r_flat, thw=(T, H, W), n_prefix_tokens=0, return_y=True, attn_mask=None
                )
                x_sum = x_sum_f.view(B, T, H, W, C)
                if q_f is not None:
                    assert h_f is not None
                    mix_raw = self.mixer._forward_from_qkv(
                        h_f, q_f, k_f, v_f, B=B, L=L, thw=(T, H, W), is_5d=True, n_prefix_tokens=0
                    )
                else:
                    assert h_f is not None
                    mix_raw = self.mixer(h_f.view(B, T, H, W, C))
        elif self.kind == "Y":
            x_sum_f, h_f, q_f, k_f, v_f, _ = self._wave7_run_norm1_qkv(
                x_flat, r_flat, thw=(T, H, W), n_prefix_tokens=0, return_y=True, attn_mask=None
            )
            x_sum = x_sum_f.view(B, T, H, W, C)
            if q_f is not None:
                assert h_f is not None
                mix_raw = self.mixer._forward_from_qkv(
                    h_f, q_f, k_f, v_f,
                    B=B, L=L, thw=(T, H, W), is_5d=True, n_prefix_tokens=0,
                    prompt_mask=prompt_mask,
                )
            else:
                assert h_f is not None
                mix_raw = self.mixer(h_f.view(B, T, H, W, C), prompt_mask=prompt_mask)
        else:
            fa_kw: dict[str, Any] = {}
            if self.causal_temporal and T > 1:
                fa_kw["attn_mask"] = self._get_block_causal_mask(T, H * W, x.device)
            if self.use_value_resid and v0_resid is not None:
                fa_kw["v0_resid"] = v0_resid
                fa_kw["v_resid_lambda"] = self.v_resid_logit
            x_sum_f, h_f, q_f, k_f, v_f, used_asym = self._wave7_run_norm1_qkv(
                x_flat, r_flat, thw=(T, H, W), n_prefix_tokens=0, return_y=False, attn_mask=fa_kw.get("attn_mask")
            )
            x_sum = x_sum_f.view(B, T, H, W, C)
            if q_f is not None:
                fa_res = self._wave7_run_fa3d_from_qkv(
                    q_f, k_f, v_f, B=B, L=L, thw=(T, H, W), is_5d=True,
                    n_prefix_tokens=0, return_kv=return_kv, used_asym=used_asym,
                    attn_mask=fa_kw.get("attn_mask"), v0_resid=fa_kw.get("v0_resid"),
                    v_resid_lambda=fa_kw.get("v_resid_lambda"),
                )
                if return_kv:
                    mix_raw, kv_out = fa_res
                else:
                    mix_raw = fa_res
            else:
                assert h_f is not None
                if return_kv:
                    mix_raw, kv_out = self.mixer(h_f.view(B, T, H, W, C), return_kv=True, **fa_kw)
                else:
                    mix_raw = self.mixer(h_f.view(B, T, H, W, C), **fa_kw)

        mix_out = _drop_path(mix_raw, dp, self.training)
        out_base, out_delta = self._wave7_apply_norm2_mlp_pair(x_sum, mix_out, dp)
        out_val = (out_base, out_delta) if defer_output_residual else (out_base + out_delta)
        if return_x_in_sum:
            return (out_val, kv_out, x_sum) if return_kv else (out_val, x_sum)
        return (out_val, kv_out) if return_kv else out_val

    def forward_flat_registers(
        self,
        x_cat: torch.Tensor,
        *,
        grid_thw: tuple[int, int, int],
        n_prefix_tokens: int,
        prompt_mask: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
        return_kv: bool = False,
    ) -> Any:
        return self.forward_flat_registers_pending(
            x_cat, None, grid_thw=grid_thw, n_prefix_tokens=n_prefix_tokens,
            prompt_mask=prompt_mask, v0_resid=v0_resid, occ_logit=occ_logit, salience_map=salience_map,
            return_kv=return_kv, defer_output_residual=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        prompt_mask: torch.Tensor | None = None,
        conditioning: torch.Tensor | None = None,
        registers: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        vis_gate: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
        return_kv: bool = False,
    ) -> Any:
        return self.forward_5d_pending(
            x, None, prompt_mask=prompt_mask, conditioning=conditioning, registers=registers,
            v0_resid=v0_resid, vis_gate=vis_gate, occ_logit=occ_logit, salience_map=salience_map,
            return_kv=return_kv, defer_output_residual=False,
        )


class Wave7NativeHybridBlock(_Wave7BlockMixin, VOSHybridBlock):
    """Wave 7A `L2 + Q1` subclass of native `060f16e` `VOSHybridBlock`."""


class Wave7LabHybridBlock(_Wave7BlockMixin, Wave6FusedNorm2NVFP4HybridBlock):
    """Wave 7A `L2 + Q1` subclass composing with `gb300_speedup_lab` Wave 6A blocks."""


class Wave7LabAsymKVHybridBlock(_Wave7BlockMixin, Wave6FusedAsymKVNorm2NVFP4HybridBlock):
    """Wave 7A `L2 + Q1` subclass composing with `ult3`/`ult5` `FusedAsymKVHybridBlock` + Wave 6A blocks."""


def run_crossblock_trunk_sequence(
    blocks: nn.ModuleList | list[nn.Module],
    x: torch.Tensor,
    *,
    regs: torch.Tensor | None = None,
    pending_in_res: torch.Tensor | None = None,
    prompt_mask: torch.Tensor | None = None,
    norm_f: nn.Module | None = None,
    tap_set: set[int] | None = None,
    first_a_idx: int = -1,
    use_value_resid: bool = False,
    mid_requery_idx: int = -1,
    mid_corr_block: nn.Module | None = None,
    cutie_drm: nn.Module | None = None,
    occ_stats_in: torch.Tensor | None = None,
    return_aux: bool = False,
    grad_checkpoint: bool = False,
) -> dict[str, Any]:
    """Execute a full `VOSHybridBlock` trunk with 100% cross-block deferred residual fusion (`L2 + Q1`).

    - Eliminates ALL inter-block `x_sum + mlp_delta` round-trips across `G -> G`, `G -> A`, `A -> G`, `A -> A`,
      `patch_embed + corr_delta -> H0`, `H0 + regs -> G1` (`fused_add_cat_prefix`), `mid_corr delta_x -> H4`,
      `H4 + regs -> G5` (`fused_add_cat_prefix`), AND `last_block -> norm_f.add_norm`!
    - Preserves `tap_set` bit-exactly by harvesting `x_in_sum` produced by `block[i+1]`'s `Add + RMSNorm1`!
    - Safely materializes at block boundaries when `grad_checkpoint=True` (zero VRAM regression!).
    """
    B, T, Hp, Wp, C_dim = x.shape
    L_tok = T * Hp * Wp
    R = int(regs.shape[1]) if regs is not None else 0
    n_blocks = len(blocks)
    taps: list[torch.Tensor] = []
    tap_set_eff = tap_set if tap_set is not None else set()
    v0: torch.Tensor | None = None
    x_cat: torch.Tensor | None = None
    pending_5d: torch.Tensor | None = pending_in_res
    pending_cat: torch.Tensor | None = None
    pending_tap_prev: bool = False
    pending_tap_is_cat: bool = False

    occ_stats_mid = mid_mask_logits = drm_slots = mid_vis_gate = u_flow_mid = None
    corr_aux_list: list[Any] = []
    use_flat = (regs is not None)
    can_defer = not bool(grad_checkpoint)

    for idx, blk in enumerate(blocks):
        orig_blk = getattr(blk, "_orig_mod", blk)
        blk_kind = getattr(orig_blk, "kind", "H")
        need_v0 = bool(use_value_resid and (idx == first_a_idx))
        has_wave7 = hasattr(orig_blk, "forward_flat_registers_pending")
        next_blk = getattr(blocks[idx + 1], "_orig_mod", blocks[idx + 1]) if (idx + 1 < n_blocks) else None
        next_kind = getattr(next_blk, "kind", "H") if next_blk is not None else None
        next_has_wave7 = next_blk is not None and hasattr(next_blk, "forward_flat_registers_pending")
        is_mid_here = (idx == mid_requery_idx) and (mid_corr_block is not None or cutie_drm is not None)
        is_last = (idx == n_blocks - 1)
        want_tap_here = (idx in tap_set_eff)
        pass_vis = bool(mid_vis_gate is not None and getattr(orig_blk, "_gdn2_accepts_vis", False))

        if not use_flat or blk_kind == "H" or pass_vis or not has_wave7:
            # Transition from flat `x_cat` back to 5D `(x, regs)` if needed
            if x_cat is not None:
                if pending_cat is not None:
                    x_cat = x_cat + pending_cat
                    pending_cat = None
                regs = x_cat[:, :R]
                x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                x_cat = None
                if pending_tap_prev:
                    taps.append(x)
                    pending_tap_prev = False

            # Can we defer output residual of this 5D block?
            # Yes if: (a) next block is H with wave7, OR (b) next block is G/A with regs (via fused_add_cat_prefix!),
            # OR (c) is_last and norm_f supports add_norm!
            defer_out = bool(
                can_defer and has_wave7 and (not is_mid_here) and (
                    (not is_last and next_has_wave7 and (next_kind == "H" or use_flat))
                    or (is_last and norm_f is not None and hasattr(norm_f, "add_norm"))
                )
            )
            if has_wave7:
                res = orig_blk.forward_5d_pending(
                    x, pending_5d, prompt_mask=prompt_mask, registers=regs,
                    v0_resid=v0, vis_gate=(mid_vis_gate if getattr(orig_blk, "_gdn2_accepts_vis", False) else None),
                    return_kv=need_v0, defer_output_residual=defer_out, return_x_in_sum=pending_tap_prev,
                )
                pending_5d = None
                if pending_tap_prev:
                    if regs is not None:
                        if need_v0:
                            out_v, regs, kv, x_in_s = res
                        else:
                            out_v, regs, x_in_s = res
                            kv = None
                    else:
                        if need_v0:
                            out_v, kv, x_in_s = res
                        else:
                            out_v, x_in_s = res
                            kv = None
                    taps.append(x_in_s)
                    pending_tap_prev = False
                else:
                    if regs is not None:
                        if need_v0:
                            out_v, regs, kv = res
                        else:
                            out_v, regs = res
                            kv = None
                    else:
                        if need_v0:
                            out_v, kv = res
                        else:
                            out_v = res
                            kv = None
                if need_v0 and kv is not None:
                    v0 = kv[1]
                if defer_out:
                    x, pending_5d = out_v
                else:
                    x = out_v
            else:
                if pending_5d is not None:
                    x = x + pending_5d
                    pending_5d = None
                    if pending_tap_prev:
                        taps.append(x)
                        pending_tap_prev = False
                vis_kw = {"vis_gate": mid_vis_gate} if pass_vis else {}
                if regs is not None:
                    if need_v0:
                        x, regs, kv = blk(x, prompt_mask=prompt_mask, registers=regs, return_kv=True, **vis_kw)
                        v0 = kv[1] if kv is not None else v0
                    else:
                        x, regs = blk(x, prompt_mask=prompt_mask, registers=regs, v0_resid=v0, **vis_kw)
                else:
                    if need_v0:
                        x, kv = blk(x, prompt_mask=prompt_mask, return_kv=True, **vis_kw)
                        v0 = kv[1] if kv is not None else v0
                    else:
                        x = blk(x, prompt_mask=prompt_mask, v0_resid=v0, **vis_kw)
        else:
            # Flat register path (`G`, `Y`, or `A` with `R > 0`)
            if x_cat is None:
                assert regs is not None
                if pending_5d is not None:
                    x_cat = fused_add_cat_prefix(regs, x.reshape(B, L_tok, C_dim), pending_5d.reshape(B, L_tok, C_dim))
                    pending_5d = None
                    if pending_tap_prev:
                        taps.append(x_cat[:, R:].view(B, T, Hp, Wp, C_dim))
                        pending_tap_prev = False
                else:
                    x_cat = torch.cat([regs, x.reshape(B, L_tok, C_dim)], dim=1)

            defer_out = bool(
                can_defer and (not is_mid_here) and (
                    (not is_last and next_has_wave7 and next_kind in ("G", "Y", "A"))
                    or (is_last and norm_f is not None and hasattr(norm_f, "add_norm"))
                )
            )
            res = orig_blk.forward_flat_registers_pending(
                x_cat, pending_cat, grid_thw=(T, Hp, Wp), n_prefix_tokens=R,
                prompt_mask=(prompt_mask if blk_kind == "Y" else None),
                v0_resid=v0, return_kv=need_v0, defer_output_residual=defer_out,
                return_x_in_sum=pending_tap_prev,
            )
            pending_cat = None
            if pending_tap_prev:
                if need_v0:
                    out_v, kv, x_in_s = res
                else:
                    out_v, x_in_s = res
                    kv = None
                taps.append(x_in_s[:, R:].view(B, T, Hp, Wp, C_dim))
                pending_tap_prev = False
            else:
                if need_v0:
                    out_v, kv = res
                else:
                    out_v = res
                    kv = None
            if need_v0 and kv is not None:
                v0 = kv[1]
            if defer_out:
                x_cat, pending_cat = out_v
            else:
                x_cat = out_v

        if is_mid_here:
            if x_cat is not None:
                if pending_cat is not None:
                    x_cat = x_cat + pending_cat
                    pending_cat = None
                regs = x_cat[:, :R]
                x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                x_cat = None
            elif pending_5d is not None:
                x = x + pending_5d
                pending_5d = None

            log_g_d = None
            dx_mid_acc: torch.Tensor | None = None
            if mid_corr_block is not None:
                mid_out = mid_corr_block(x, prompt_mask, occ_stats_in=occ_stats_in, return_corr_aux=return_aux)
                dx_mid_acc = mid_out["delta_x"]
                u_flow_mid = mid_out["u_flow"]
                occ_stats_mid = mid_out["occ_stats"]
                mid_mask_logits = mid_out["mid_mask_logits"]
                log_g_d = mid_out["log_g"]
                mid_vis_gate = mid_out["conf"]
                if return_aux and mid_out.get("corr_aux") is not None:
                    corr_aux_list.append(mid_out["corr_aux"])
            if cutie_drm is not None:
                x_for_drm = (x + dx_mid_acc) if dx_mid_acc is not None else x
                dx_drm, drm_slots = cutie_drm(x_for_drm, prompt_mask, log_g=log_g_d)
                x = x_for_drm
                dx_mid_acc = dx_drm

            if dx_mid_acc is not None:
                if can_defer and (not is_last) and next_has_wave7 and (next_kind == "H" or use_flat):
                    pending_5d = dx_mid_acc
                else:
                    x = x + dx_mid_acc

        if want_tap_here:
            if is_last:
                if x_cat is not None:
                    if pending_cat is not None and norm_f is not None and hasattr(norm_f, "add_norm"):
                        _, x_norm = norm_f.add_norm(
                            x_cat[:, R:].view(B, T, Hp, Wp, C_dim),
                            pending_cat[:, R:].view(B, T, Hp, Wp, C_dim),
                        )
                        taps.append(x_norm)
                    else:
                        x_fin = (x_cat + pending_cat) if pending_cat is not None else x_cat
                        x_tap = x_fin[:, R:].view(B, T, Hp, Wp, C_dim)
                        taps.append(norm_f(x_tap) if norm_f is not None else x_tap)
                else:
                    if pending_5d is not None and norm_f is not None and hasattr(norm_f, "add_norm"):
                        _, x_norm = norm_f.add_norm(x, pending_5d)
                        taps.append(x_norm)
                    else:
                        x_fin = (x + pending_5d) if pending_5d is not None else x
                        taps.append(norm_f(x_fin) if norm_f is not None else x_fin)
            else:
                if pending_cat is not None or pending_5d is not None:
                    pending_tap_prev = True
                    pending_tap_is_cat = (pending_cat is not None)
                else:
                    x_tap = x_cat[:, R:].view(B, T, Hp, Wp, C_dim) if x_cat is not None else x
                    taps.append(x_tap)

    # Finalize output tensor if caller wants `x_out` directly
    if x_cat is not None:
        x_fin_cat = (x_cat + pending_cat) if pending_cat is not None else x_cat
        x_out = x_fin_cat[:, R:].view(B, T, Hp, Wp, C_dim)
        regs_out = x_fin_cat[:, :R]
    else:
        x_out = (x + pending_5d) if pending_5d is not None else x
        regs_out = regs

    return {
        "x": x_out,
        "regs": regs_out,
        "taps": taps,
        "u_flow_mid": u_flow_mid,
        "occ_stats_mid": occ_stats_mid,
        "mid_mask_logits": mid_mask_logits,
        "drm_slots": drm_slots,
        "corr_aux_list": corr_aux_list,
    }


def _patch_fp8_linear_wo_override(wo: FP8Linear) -> None:
    """Allow GDN2 Wave-6 co-existence to intercept `wo.forward` cleanly without breaking `FP8Linear`."""
    if getattr(wo, "_wave7_wo_hooked", False):
        return
    orig_fwd = wo.forward
    wo._orig_wave7_wo_fwd = orig_fwd  # type: ignore[attr-defined]
    wo._wave7_wo_hooked = True  # type: ignore[attr-defined]

    def _wrapped_fwd(self_wo: FP8Linear, x: torch.Tensor) -> torch.Tensor:
        ov = getattr(self_wo, "_wave7_nvfp4_override", None)
        if ov is not None:
            return ov(x)
        return orig_fwd(x)

    wo.forward = types.MethodType(_wrapped_fwd, wo)  # type: ignore[method-assign]


def patch_trunk_crossblock_l2_q1(
    model: nn.Module,
    *,
    mode: str = "q1",
    nvfp4_skip_last_n: int = 1,
    nvfp4_min_m: int = 10000,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_delayed_amax: bool = True,
    qkv_headrooms: tuple[float, ...] = DEFAULT_QKV_HEADROOMS,
    fuse_mixer_wo: bool = True,
) -> dict[str, Any]:
    """Opt-in Gen 8 Track 1 Wave 7A composer for BOTH `L2` (pure lossless) and `Q1` (Blackwell NVFP4 QKV+O).

    Args:
        model: `CorrGDN2Model` (`060f16e` native `second_opt`), `ult3`/`ult5` trunk, or any module with `blocks`.
        mode:
          - `"l2"`: Gen 8 Phase-B (**100% Pure Lossless**): cross-block `Add+RMSNorm1+Shared-QKV MXFP8` +
            `AsymKV` `Add+RMSNorm1` + `fused_add_cat_prefix` + fused `Hyena`/`GDN2` `wo` MXFP8.
          - `"q1"`: Gen 8 Phase-C (**Blackwell `sm_103` NVFP4**): everything in `"l2"` PLUS zero-pass
            `Add+RMSNorm1+Shared-QKV NVFP4` + `O` (`wo`) NVFP4 strictly on `blocks[1..n_blocks-2]`, honoring
            all §5.1 guards (`block[0]` & `block[last]` QKV/O stay MXFP8; `AsymKV` `wk/wv` stay MXFP8!).
        nvfp4_skip_last_n: `1` (default, `block[7]` MLP stays MXFP8) or `0` (gate `block[7]` MLP into Wave 6A NVFP4!).
        nvfp4_min_m: Minimum token rows `M` for `Q1` NVFP4 activation (default `10000`, so `256^2` uses `L2` MXFP8!).

    Preserves `state_dict()`, `nn.Parameter` IDs, `FP8Linear` modules (`NorOKLS`/`NorMuon`/`EMA`), `17/17` `GroupNorm`,
    and `DDP(static_graph=True)` 100% untouched. Idempotent across repeated calls!
    """
    if mode not in ("l2", "q1"):
        raise ValueError(f"mode must be 'l2' or 'q1', got {mode!r}")
    if nvfp4_skip_last_n not in (0, 1):
        raise ValueError(f"nvfp4_skip_last_n must be 0 or 1, got {nvfp4_skip_last_n}")

    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod  # no eager getattr (DDP-safe)

    # Optional §5.1 block[7] MLP gate (`nvfp4_skip_last_n == 0`)
    block7_mlp_gated = 0
    if mode == "q1" and nvfp4_skip_last_n == 0:
        if hasattr(raw, "blocks") and isinstance(raw.blocks, nn.ModuleList) and len(raw.blocks) > 0:
            last_blk = getattr(raw.blocks[-1], "_orig_mod", raw.blocks[-1])
            last_mlp = getattr(last_blk, "mlp", None)
            if isinstance(last_mlp, VOSMLP) and last_mlp.w3 is None:
                if not isinstance(last_blk, _Wave7BlockMixin) and not hasattr(last_blk, "_wave7_pre_gate_blk_state"):
                    last_blk._wave7_pre_gate_blk_state = {  # type: ignore[attr-defined]
                        "cls": last_blk.__class__,
                        "had_orig_wave6_blk_cls": hasattr(last_blk, "_orig_wave6_blk_cls"),
                        "orig_wave6_blk_cls": getattr(last_blk, "_orig_wave6_blk_cls", None),
                    }
                if not hasattr(last_mlp, "_wave7_orig_mlp_state"):
                    last_mlp._wave7_orig_mlp_state = {  # type: ignore[attr-defined]
                        "cls": last_mlp.__class__,
                        "attrs": {
                            k: (True, getattr(last_mlp, k)) if hasattr(last_mlp, k) else (False, None)
                            for k in (
                                "_nvfp4_enabled", "_nvfp4_use_rht", "_nvfp4_use_bwd_sr", "_nvfp4_min_m",
                                "nvfp4_active", "nvfp4_use_rht", "nvfp4_use_bwd_sr", "nvfp4_min_m",
                                "nvfp4_wave6_delayed_amax", "nvfp4_wave6_headrooms",
                                "_orig_mlp_cls", "_orig_wave6_mlp_cls",
                            )
                        },
                        "had_ring": "_nvfp4_amax_ring" in last_mlp._buffers,
                    }
                if _native_nvfp4_mod is not None and not isinstance(last_mlp, NVFP4ReLU2MLP):
                    if not getattr(last_mlp, "_nvfp4_enabled", False):
                        last_mlp._wave7_gated_native_nvfp4 = True  # type: ignore[attr-defined]
                        last_mlp._nvfp4_enabled = True  # type: ignore[attr-defined]
                        last_mlp._nvfp4_use_rht = bool(use_rht)  # type: ignore[attr-defined]
                        last_mlp._nvfp4_use_bwd_sr = bool(use_bwd_sr)  # type: ignore[attr-defined]
                        last_mlp._nvfp4_min_m = int(nvfp4_min_m)  # type: ignore[attr-defined]
                    patch_nvfp4_fused_relu2_wave6(last_blk, use_delayed_amax=use_delayed_amax, fuse_norm2=True)
                    block7_mlp_gated = 1
                else:
                    if not isinstance(last_mlp, NVFP4ReLU2MLP):
                        patch_vos_mlp_nvfp4(
                            last_blk, skip_last_n_blocks=0, use_rht=use_rht, use_bwd_sr=use_bwd_sr, min_m=nvfp4_min_m
                        )
                    patch_nvfp4_fused_relu2_wave6(last_blk, use_delayed_amax=use_delayed_amax, fuse_norm2=True)
                    block7_mlp_gated = 1

    blocks_list: list[tuple[int, nn.Module]] = []
    if hasattr(raw, "blocks") and isinstance(raw.blocks, nn.ModuleList):
        blocks_list = [(i, getattr(b, "_orig_mod", b)) for i, b in enumerate(raw.blocks)]
    else:
        idx = 0
        for mod in raw.modules():
            orig = getattr(mod, "_orig_mod", mod)
            if isinstance(orig, VOSHybridBlock):
                blocks_list.append((idx, orig))
                idx += 1

    n_blocks = len(blocks_list)
    blocks_patched = 0
    q1_blocks = 0
    hyena_wo_patched = 0
    gdn2_wo_patched = 0
    yaad_wo_patched = 0
    fa3d_wo_patched = 0
    hr_tuple = tuple(float(h) for h in qkv_headrooms)
    if len(hr_tuple) != NVFP4_QKV_RING_NUM_SITES:
        raise ValueError(f"Expected {NVFP4_QKV_RING_NUM_SITES} QKV headrooms, got {len(hr_tuple)}")

    for idx, blk in blocks_list:
        if not isinstance(blk, VOSHybridBlock):
            continue
        # Strictly §5.1: ONLY interior blocks `1 .. n_blocks - 2` get Q1 NVFP4 QKV+O!
        q1_allowed = (mode == "q1") and (n_blocks >= 3) and (0 < idx < n_blocks - 1)

        if not isinstance(blk, _Wave7BlockMixin):
            pre_gate = getattr(blk, "_wave7_pre_gate_blk_state", None)
            blk._orig_wave7_blk_cls = pre_gate["cls"] if pre_gate is not None else blk.__class__  # type: ignore[attr-defined]
            if isinstance(blk, Wave6FusedAsymKVNorm2NVFP4HybridBlock):
                blk.__class__ = Wave7LabAsymKVHybridBlock
            elif isinstance(blk, Wave6FusedNorm2NVFP4HybridBlock):
                blk.__class__ = Wave7LabHybridBlock
            elif type(blk) in (VOSHybridBlock, Wave6NativeNVFP4HybridBlock):
                blk.__class__ = Wave7NativeHybridBlock
            elif isinstance(blk, FusedAsymKVHybridBlock):
                blk.__class__ = Wave7LabAsymKVHybridBlock
            elif isinstance(blk, FusedRMSNormMXFP8HybridBlock):
                blk.__class__ = Wave7LabHybridBlock
            else:
                # Unknown custom VOSHybridBlock subclass: do not overwrite class!
                delattr(blk, "_orig_wave7_blk_cls")
                continue

        blk._wave7_q1_qkv_allowed = bool(q1_allowed)  # type: ignore[attr-defined]
        blk.nvfp4_qkv_active = bool(q1_allowed)  # type: ignore[attr-defined]
        blk._wave7_nvfp4_min_m = int(nvfp4_min_m)  # type: ignore[attr-defined]
        blk._wave7_use_rht = bool(use_rht)  # type: ignore[attr-defined]
        blk._wave7_use_bwd_sr = bool(use_bwd_sr)  # type: ignore[attr-defined]
        blk._wave7_delayed_amax = bool(use_delayed_amax)  # type: ignore[attr-defined]
        blk._wave7_qkv_headrooms = hr_tuple  # type: ignore[attr-defined]
        if q1_allowed and use_delayed_amax:
            _get_or_init_qkv_ring(blk, blk.norm1.weight.device)
            q1_blocks += 1
        elif q1_allowed:
            q1_blocks += 1
        blocks_patched += 1

        if fuse_mixer_wo:
            mixer = getattr(blk, "mixer", None)
            blk_wref = __import__("weakref").ref(blk)
            if isinstance(mixer, HyenaND3D):
                mixer._wave7_parent_blk_ref = blk_wref  # type: ignore[attr-defined]
                if isinstance(mixer.wo, FP8Linear):
                    _patch_fp8_linear_wo_override(mixer.wo)
                if not getattr(mixer, "_wave7_hyena_wo_patched", False):
                    mixer._orig_wave7_hyena_post_qkv = mixer._forward_from_qkv  # type: ignore[attr-defined]
                    mixer._forward_from_qkv = types.MethodType(_wave7_hyena_post_qkv, mixer)  # type: ignore[method-assign]
                    mixer._wave7_hyena_wo_patched = True  # type: ignore[attr-defined]
                hyena_wo_patched += 1
            elif isinstance(mixer, FrameChunkGatedDeltaNet2):
                mixer._wave7_parent_blk_ref = blk_wref  # type: ignore[attr-defined]
                if isinstance(mixer.wo, FP8Linear):
                    _patch_fp8_linear_wo_override(mixer.wo)
                if not getattr(mixer, "_wave7_gdn2_wo_patched", False):
                    mixer._orig_wave7_gdn2_post_qkv = mixer._forward_from_qkv  # type: ignore[attr-defined]
                    mixer._forward_from_qkv = types.MethodType(_wave7_gdn2_post_qkv, mixer)  # type: ignore[method-assign]
                    mixer._wave7_gdn2_wo_patched = True  # type: ignore[attr-defined]
                gdn2_wo_patched += 1
            elif _YaadETTTMemoryBlock is not None and isinstance(mixer, _YaadETTTMemoryBlock) and q1_allowed:
                mixer._wave7_parent_blk_ref = blk_wref  # type: ignore[attr-defined]
                if isinstance(mixer.wo, FP8Linear):
                    _patch_fp8_linear_wo_override(mixer.wo)
                if not getattr(mixer, "_wave7_yaad_wo_patched", False):
                    mixer._orig_wave7_yaad_post_qkv = mixer._forward_from_qkv  # type: ignore[attr-defined]
                    mixer._forward_from_qkv = types.MethodType(_wave7_yaad_post_qkv, mixer)  # type: ignore[method-assign]
                    mixer._wave7_yaad_wo_patched = True  # type: ignore[attr-defined]
                yaad_wo_patched += 1
            elif isinstance(mixer, FlashAttention3D) and q1_allowed:
                mixer._wave7_parent_blk_ref = blk_wref  # type: ignore[attr-defined]
                if not getattr(mixer, "_wave7_fa3d_wo_patched", False):
                    mixer._orig_wave7_run_out_proj = mixer._run_out_proj  # type: ignore[attr-defined]
                    mixer._run_out_proj = types.MethodType(_wave7_fa3d_run_out_proj, mixer)  # type: ignore[method-assign]
                    mixer._wave7_fa3d_wo_patched = True  # type: ignore[attr-defined]
                fa3d_wo_patched += 1

    return {
        "mode": mode,
        "blocks_patched": blocks_patched,
        "q1_nvfp4_blocks": q1_blocks,
        "hyena_wo_patched": hyena_wo_patched,
        "gdn2_wo_patched": gdn2_wo_patched,
        "yaad_wo_patched": yaad_wo_patched,
        "fa3d_wo_patched": fa3d_wo_patched,
        "block7_mlp_gated": block7_mlp_gated,
    }


def set_wave7_nvfp4_qkv_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle `Q1` NVFP4 `QKV + O` active state (e.g. Step-90% BF16 cooldown); auto-resets `amax_ring` on re-enable."""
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
        if isinstance(orig, _Wave7BlockMixin) and getattr(orig, "_wave7_q1_qkv_allowed", False):
            was_enabled = bool(getattr(orig, "nvfp4_qkv_active", True))
            orig.nvfp4_qkv_active = en
            if en and (not was_enabled):
                ring = getattr(orig, "_wave7_qkv_amax_ring", None)
                if isinstance(ring, torch.Tensor):
                    reset_nvfp4_amax_ring(ring)
            count += 1
    return count


def reset_wave7_amax_rings(model: nn.Module) -> int:
    """Reset all Wave 7A QKV+O `amax_ring` buffers so next step re-seeds exact post-RHT amaxes."""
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
        ring = getattr(orig, "_wave7_qkv_amax_ring", None)
        if isinstance(ring, torch.Tensor):
            reset_nvfp4_amax_ring(ring)
            count += 1
    return count


def reset_all_nvfp4_amax_rings(model: nn.Module) -> dict[str, int]:
    """Unified `[P0-4]` reset for BOTH Wave 6A/native MLP AND Wave 7A `Q1` QKV+O `amax_ring` buffers."""
    mlp_count = 0
    qkv_count = 0
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        for attr in ("_nvfp4_wave6_amax_ring", "_nvfp4_amax_ring"):
            ring = getattr(orig, attr, None)
            if isinstance(ring, torch.Tensor):
                reset_nvfp4_amax_ring(ring)
                mlp_count += 1
        qring = getattr(orig, "_wave7_qkv_amax_ring", None)
        if isinstance(qring, torch.Tensor):
            reset_nvfp4_amax_ring(qring)
            qkv_count += 1
    return {"mlp_rings_reset": mlp_count, "qkv_rings_reset": qkv_count, "total": mlp_count + qkv_count}


def set_all_nvfp4_enabled(model: nn.Module, enabled: bool) -> dict[str, int]:
    """Unified `[P0-4]` toggle for BOTH NVFP4 MLPs (`nvfp4_active`/`_nvfp4_active`) AND `Q1` QKV+O (`nvfp4_qkv_active`)."""
    en = bool(enabled)
    mlp_toggled = 0
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        if isinstance(orig, NVFP4ReLU2MLP):
            was_en = bool(getattr(orig, "nvfp4_active", True))
            orig.nvfp4_active = en
            if en and (not was_en):
                ring = getattr(orig, "_nvfp4_wave6_amax_ring", None)
                if isinstance(ring, torch.Tensor):
                    reset_nvfp4_amax_ring(ring)
            mlp_toggled += 1
        elif getattr(orig, "_nvfp4_enabled", False):
            was_en = bool(getattr(orig, "_nvfp4_active", True))
            orig._nvfp4_active = en  # type: ignore[attr-defined]
            if en and (not was_en):
                for attr in ("_nvfp4_wave6_amax_ring", "_nvfp4_amax_ring"):
                    ring = getattr(orig, attr, None)
                    if isinstance(ring, torch.Tensor):
                        reset_nvfp4_amax_ring(ring)
                        if attr == "_nvfp4_amax_ring":
                            try:
                                from second_opt.vos import nvfp4_mlp as _native_nv4m
                                _native_nv4m.reset_nvfp4_amax_ring(ring)
                            except Exception:
                                pass
            mlp_toggled += 1
    qkv_toggled = set_wave7_nvfp4_qkv_enabled(model, en)
    return {"mlp_toggled": mlp_toggled, "qkv_toggled": qkv_toggled, "total": mlp_toggled + qkv_toggled}


def unpatch_trunk_crossblock_l2_q1(model: nn.Module) -> dict[str, int]:
    """Cleanly restore all Wave 7A blocks & mixers to their exact pre-patch classes/methods and drop transient buffers."""
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod  # no eager getattr (DDP-safe)

    blocks_restored = 0
    mixers_restored = 0
    mlps_restored = 0

    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, _Wave7BlockMixin):
            ring = orig._buffers.pop("_wave7_qkv_amax_ring", None)
            if isinstance(ring, torch.Tensor):
                _RING_SEEDED_MASK.pop(_ring_key(ring), None)
            pre_gate = getattr(orig, "_wave7_pre_gate_blk_state", None)
            prev_cls = pre_gate["cls"] if pre_gate is not None else getattr(orig, "_orig_wave7_blk_cls", VOSHybridBlock)
            orig.__class__ = prev_cls
            if pre_gate is not None:
                if pre_gate["had_orig_wave6_blk_cls"]:
                    orig._orig_wave6_blk_cls = pre_gate["orig_wave6_blk_cls"]  # type: ignore[attr-defined]
                elif hasattr(orig, "_orig_wave6_blk_cls"):
                    delattr(orig, "_orig_wave6_blk_cls")
                delattr(orig, "_wave7_pre_gate_blk_state")
            for attr in (
                "_orig_wave7_blk_cls", "_wave7_q1_qkv_allowed", "nvfp4_qkv_active",
                "_wave7_nvfp4_min_m", "_wave7_use_rht", "_wave7_use_bwd_sr",
                "_wave7_delayed_amax", "_wave7_qkv_headrooms", "_wave7_ring_rotated_this_step",
            ):
                if hasattr(orig, attr):
                    delattr(orig, attr)
            blocks_restored += 1

        if hasattr(orig, "_wave7_orig_mlp_state"):
            st = orig._wave7_orig_mlp_state  # type: ignore[attr-defined]
            delattr(orig, "_wave7_orig_mlp_state")
            orig.__class__ = st["cls"]
            if not st["had_ring"]:
                mlp_ring = orig._buffers.pop("_nvfp4_amax_ring", None)
                if isinstance(mlp_ring, torch.Tensor):
                    _RING_SEEDED_MASK.pop(_ring_key(mlp_ring), None)
            for attr_k, (existed, val) in st["attrs"].items():
                if existed:
                    setattr(orig, attr_k, val)
                elif hasattr(orig, attr_k):
                    delattr(orig, attr_k)
            if hasattr(orig, "_wave7_gated_native_nvfp4"):
                delattr(orig, "_wave7_gated_native_nvfp4")
            mlps_restored += 1

        if getattr(orig, "_wave7_hyena_wo_patched", False):
            orig._forward_from_qkv = orig._orig_wave7_hyena_post_qkv  # type: ignore[attr-defined]
            for attr in ("_orig_wave7_hyena_post_qkv", "_wave7_hyena_wo_patched", "_wave7_parent_blk_ref"):
                if hasattr(orig, attr):
                    delattr(orig, attr)
            wo = getattr(orig, "wo", None)
            if wo is not None and getattr(wo, "_wave7_wo_hooked", False):
                wo.forward = wo._orig_wave7_wo_fwd  # type: ignore[attr-defined]
                delattr(wo, "_orig_wave7_wo_fwd")
                delattr(wo, "_wave7_wo_hooked")
            mixers_restored += 1
        elif getattr(orig, "_wave7_gdn2_wo_patched", False):
            orig._forward_from_qkv = orig._orig_wave7_gdn2_post_qkv  # type: ignore[attr-defined]
            for attr in ("_orig_wave7_gdn2_post_qkv", "_wave7_gdn2_wo_patched", "_wave7_parent_blk_ref"):
                if hasattr(orig, attr):
                    delattr(orig, attr)
            wo = getattr(orig, "wo", None)
            if wo is not None and getattr(wo, "_wave7_wo_hooked", False):
                wo.forward = wo._orig_wave7_wo_fwd  # type: ignore[attr-defined]
                delattr(wo, "_orig_wave7_wo_fwd")
                delattr(wo, "_wave7_wo_hooked")
            mixers_restored += 1
        elif getattr(orig, "_wave7_yaad_wo_patched", False):
            orig._forward_from_qkv = orig._orig_wave7_yaad_post_qkv  # type: ignore[attr-defined]
            for attr in ("_orig_wave7_yaad_post_qkv", "_wave7_yaad_wo_patched", "_wave7_parent_blk_ref"):
                if hasattr(orig, attr):
                    delattr(orig, attr)
            wo = getattr(orig, "wo", None)
            if wo is not None and getattr(wo, "_wave7_wo_hooked", False):
                wo.forward = wo._orig_wave7_wo_fwd  # type: ignore[attr-defined]
                delattr(wo, "_orig_wave7_wo_fwd")
                delattr(wo, "_wave7_wo_hooked")
            mixers_restored += 1
        elif getattr(orig, "_wave7_fa3d_wo_patched", False):
            orig._run_out_proj = orig._orig_wave7_run_out_proj  # type: ignore[attr-defined]
            for attr in ("_orig_wave7_run_out_proj", "_wave7_fa3d_wo_patched", "_wave7_parent_blk_ref"):
                if hasattr(orig, attr):
                    delattr(orig, attr)
            mixers_restored += 1

    return {"blocks_restored": blocks_restored, "mixers_restored": mixers_restored, "mlps_restored": mlps_restored}


__all__ = [
    "DEFAULT_QKV_HEADROOMS",
    "NVFP4_QKV_RING_NUM_SITES",
    "QKV_SITE_DK",
    "QKV_SITE_DO",
    "QKV_SITE_DQ",
    "QKV_SITE_DQKV",
    "QKV_SITE_DV",
    "QKV_SITE_O_IN",
    "QKV_SITE_WK",
    "QKV_SITE_WO",
    "QKV_SITE_WQ",
    "QKV_SITE_WQKV",
    "QKV_SITE_WV",
    "Wave7LabAsymKVHybridBlock",
    "Wave7LabHybridBlock",
    "Wave7NativeHybridBlock",
    "create_nvfp4_qkv_amax_ring",
    "fused_add_cat_prefix",
    "fused_add_rmsnorm_asym_kv_qkv_mxfp8",
    "fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8",
    "fused_add_rmsnorm_shared_qkv_mxfp8",
    "fused_add_rmsnorm_shared_qkv_nvfp4",
    "fused_bhld_out_proj_nvfp4",
    "fused_hyena_outer_gate_wo_mxfp8",
    "fused_hyena_outer_gate_wo_nvfp4",
    "nvfp4_linear_wave7",
    "patch_trunk_crossblock_l2_q1",
    "reset_all_nvfp4_amax_rings",
    "reset_wave7_amax_rings",
    "run_crossblock_trunk_sequence",
    "seed_nvfp4_sr_rank",
    "set_all_nvfp4_enabled",
    "set_wave7_nvfp4_qkv_enabled",
    "unpatch_trunk_crossblock_l2_q1",
]
