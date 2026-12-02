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
`SMEM <= 99 KB`, `0` register spills, `0` `.amax(` on BF16, and `0` `RMSNorm2D`.
"""

from __future__ import annotations

import copy as _py_copy
import inspect
import math
import types
import weakref
from typing import Any

import torch
import torch.fx as _torch_fx
import contextlib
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
    from second_opt.vos import nvfp4_qkv as _native_nvfp4_qkv_mod
except Exception:  # pragma: no cover
    _native_nvfp4_qkv_mod = None  # type: ignore[assignment]

try:
    from second_opt.vos.yaad_ettt import YaadETTTMemoryBlock as _YaadETTTMemoryBlock
except Exception:  # pragma: no cover
    _YaadETTTMemoryBlock = None  # type: ignore[assignment]

from .asymkv_fused_mxfp8 import FusedAsymKVFlashAttention3D, FusedAsymKVHybridBlock
from .fa3d_fused_prep import FusedPrepFlashAttention3D
from .fused_relu2_mxfp8 import _has_module_hooks
from .fused_rmsnorm_qkv_mxfp8 import (
    FusedRMSNormMXFP8HybridBlock,
    _finalize_oob_fake_out_m1,
    _find_oob_initialized_cuda_fake_m1,
    _has_oob_initialized_cuda_fake_m1,
    _is_standalone_fake_m1,
    _make_oob_fake_out_m1,
    _prep_fake_grad_arg_m1,
    _resolve_cuda_compute_dtype,
    _rmsnorm_bwd_multi_v1,
    _split_autograd_proxy_m1,
)
from .nvfp4_fused_rmsnorm import FusedNorm2NVFP4HybridBlock
import second_opt.vos.fp8_linear as _fp8_lin_mod
from .nvfp4_fused_relu2 import (
    DEFAULT_SITE_HEADROOMS,
    NVFP4_RING_SLOTS,
    Wave6FusedAsymKVNorm2NVFP4HybridBlock,
    Wave6FusedNorm2NVFP4HybridBlock,
    Wave6NVFP4ReLU2MLP,
    Wave6NativeNVFP4HybridBlock,
    Wave6NativeNVFP4VOSMLP,
    _EffectType,
    _RING_FINALIZERS,
    _RING_ROT_EPOCH,
    _RING_SEEDED_MASK,
    _RING_SEEDED_VER,
    _RING_TOKENS,
    _RING_ZERO_SEEDED_SENTINEL,
    _SITE_ROT_EPOCH,
    _SITE_SEEDED_ROT_EPOCH,
    _W6_DP_REPLICAS,
    _W6_DP_RING_ATTRS,
    _attach_pkt_plan_meta,
    _attach_ring_finalizer,
    _bind_seeded_custom_op,
    _bump_expected_ring_ver,
    _bump_ring_rot_epoch,
    _ckpt_act_needs_grad,
    _cleanup_ring_key,
    _clear_ring_seeded_cache_for_view,
    _contig16,
    _contig_bwd_snap_ring,
    _exec_snap_bwd_ring,
    _float_to_pos_i32,
    _get_live_ring_seeded_mask,
    _get_pkt_plan_meta,
    _get_rht16_zero_sync,
    _get_rht64_zero_sync,
    _in_reentrant_ckpt_grad_fwd,
    _is_checkpoint_first_pass,
    _is_checkpoint_recomputing,
    _is_real_eager_tensor,
    _is_ring_site_seeded,
    _iter_unique_orig_modules,
    _launch_single_load_cuda,
    _mark_ring_site_seeded,
    _pop_w6_dp_rep_entry,
    _materialize_non_inference_ring_view,
    _narrow_2d_owned,
    _narrow_rows_owned,
    _next_wave6_sr_seed,
    _nvfp4_rotate_amax_ring_and_seed_v1,
    _nvfp4_rotate_amax_ring_v1,
    _nvfp4_single_load_bwd_snap_v1,
    _nvfp4_single_load_delayed_v1,
    _nvfp4_single_load_dual_v1,
    _nvfp4_single_load_pytorch_impl,
    _nvfp4_wgrad_scaled_mm,
    _preserve_vc_safe,
    _reentrant_ckpt_grad_state,
    _register_effectful_op,
    _resolve_base_ring_and_offset,
    _ring_key,
    _ring_ver_safe,
    _sanitize_persistent_sr_seed_bufs,
    _seed_ring_from_slot5,
    _sym_ceil_div,
    _sym_pad_up,
    _unwrap_root_wrapper,
    _validate_amax_ring,
    _w6_bind_seed_pkt_v1,
    _w6_ckpt_auto_seed_and_buf,
    _w6_ckpt_col_seed,
    _w6_ckpt_col_seed_and_buf,
    _w6_ckpt_decision_record_or_replay,
    _w6_ckpt_ring_record_or_replay,
    _w6_clone_dp_ring_buf,
    _w6_detach_dp_root_on_patch,
    _w6_draw_sr_seed_pkt_v1,
    _w6_fence_ring_exec_v1,
    _w6_fwd_col_sr,
    _w6_gpu_seed_buf_for_op,
    _w6_has_any_hooks,
    _w6_is_capturing,
    _w6_lookup_live_ring,
    _w6_maybe_advance_gpu_seed,
    _w6_plan_delayed_v1,
    _w6_resolve_live_ring,
    _w6_resolve_live_ring_opt,
    _w6_rtn_occupancy_kw,
    _w6_use_gpu_seed,
    _w6_use_gpu_seed_nv4m,
    _walk_modules_by_id,
    fused_add_rmsnorm_nvfp4_relu2_mlp_wave6,
    patch_nvfp4_fused_relu2_wave6,
    reset_nvfp4_amax_ring,
    seed_nvfp4_sr_rank,
)
from .nvfp4_mlp import (
    NVFP4_MAX_PRODUCT,
    NVFP4ReLU2MLP,
    _ceil_e4m3_torch,
    _is_blackwell_cuda,
    _lab_advance_gpu_sr_seed,
    _lab_gpu_sr_seed_buf,
    _maybe_advance_gpu_sr_seed_in_capture,
    _nvfp4_scaled_mm,
    _quantize_e2m1_rtn_pytorch,
    _quantize_e2m1_sr_pytorch,
    _to_blocked_e4m3_reference,
    dequantize_nvfp4_reference,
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
    from .nvfp4_mlp import _e4m3_ceil, _nvfp4_fused_amax_kernel, _quant_e2m1_pack64_u16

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
    if torch.compiler.is_compiling():
        return torch.zeros((NVFP4_QKV_RING_NUM_SITES, NVFP4_RING_SLOTS), device=device, dtype=torch.int32)
    with torch.inference_mode(False):
        ring = torch.zeros((NVFP4_QKV_RING_NUM_SITES, NVFP4_RING_SLOTS), device=device, dtype=torch.int32)
    if _is_real_eager_tensor(ring):
        _clear_ring_seeded_cache_for_view(ring)
        key = _ring_key(ring)
        _RING_ROT_EPOCH.pop(key, None)
        for rk in [k for k in _SITE_ROT_EPOCH if k[0] == key]:
            _SITE_ROT_EPOCH.pop(rk, None)
        for sk in [k for k in _SITE_SEEDED_ROT_EPOCH if k[0] == key]:
            _SITE_SEEDED_ROT_EPOCH.pop(sk, None)
        old_fin = _RING_FINALIZERS.pop(key, None)
        if old_fin is not None:
            old_fin.detach()
        token = object()
        _RING_TOKENS[key] = token
        _RING_FINALIZERS[key] = weakref.finalize(ring.untyped_storage(), _cleanup_ring_key, key, token)
    return ring


def _cast_cuda_autocast_fp(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dtype=dt) if (t.is_cuda and t.dtype in (torch.float16, torch.bfloat16, torch.float32) and t.dtype != dt) else t


def _validate_qkv_headrooms(headrooms: Any) -> tuple[float, ...]:
    if headrooms is DEFAULT_QKV_HEADROOMS:
        return DEFAULT_QKV_HEADROOMS
    hr = tuple(float(h) for h in headrooms)
    if len(hr) != NVFP4_QKV_RING_NUM_SITES:
        raise ValueError(f"Expected {NVFP4_QKV_RING_NUM_SITES} QKV headrooms, got {len(hr)}")
    for i, hv in enumerate(hr):
        if not (math.isfinite(hv) and hv > 0.0):
            raise ValueError(f"QKV headrooms[{i}]={hv} must be finite and > 0")
    return hr


_HAS_SCALED_MM_V2: bool = hasattr(torch, "_scaled_mm_v2")
_MXFP8_FP32_OUT_SUPPORTED: bool | None = None
_MXFP8_RECIPE_INTS: list[int] = [F.ScalingType.BlockWise1x32.value]
_MXFP8_SWIZ_INTS: list[int] = [F.SwizzleType.SWIZZLE_32_4_4.value]
_NVFP4_RECIPE_INTS: list[int] = [F.ScalingType.BlockWise1x16.value, F.ScalingType.TensorWise.value]
_NVFP4_SWIZ_INTS: list[int] = [F.SwizzleType.SWIZZLE_32_4_4.value, F.SwizzleType.NO_SWIZZLE.value]


def _dequantize_mxfp8_cpu(q_fp8: torch.Tensor, s_swiz: torch.Tensor) -> torch.Tensor:
    R, C = q_fp8.shape
    num_r_tiles = _ceil_div(R, 128)
    num_c_tiles = _ceil_div(C // 32, 4)
    su8 = s_swiz.view(torch.uint8).view(num_r_tiles, num_c_tiles, 32, 4, 4)
    unswiz = su8.permute(0, 3, 2, 1, 4).contiguous().view(num_r_tiles * 128, num_c_tiles * 4)
    s_f32 = unswiz[:R, : C // 32].view(torch.float8_e8m0fnu).float()
    return (q_fp8.float().view(R, C // 32, 32) * s_f32.unsqueeze(-1)).reshape(R, C)


def _mxfp8_scaled_mm(
    a_fp8: torch.Tensor,
    sa: torch.Tensor,
    b_fp8_t: torch.Tensor,
    sb: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if not a_fp8.is_cuda:
        with torch.amp.autocast("cpu", enabled=False):
            a_dq = _dequantize_mxfp8_cpu(a_fp8, sa)
            b_dq = _dequantize_mxfp8_cpu(b_fp8_t.t().contiguous(), sb)
            return (a_dq @ b_dq.t()).to(dtype=output_dtype)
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


def _nvfp4_wgrad_scaled_mm_fast(
    dy_col_t: torch.Tensor,
    sdy_col: torch.Tensor,
    sdy_g: torch.Tensor,
    x_col: torch.Tensor,
    sx_col: torch.Tensor,
    sx_g: torch.Tensor,
    w_dtype: torch.dtype,
) -> torch.Tensor:
    return _nvfp4_wgrad_scaled_mm(dy_col_t, sdy_col, sdy_g, x_col, sx_col, sx_g, w_dtype)


def _mxfp8_wgrad_mm(
    dy_col_t: torch.Tensor,
    sdy_col: torch.Tensor,
    x_col_t: torch.Tensor,
    sx_col: torch.Tensor,
    w_dtype: torch.dtype,
) -> torch.Tensor:
    global _MXFP8_FP32_OUT_SUPPORTED
    if not dy_col_t.is_cuda:
        dw = _mxfp8_scaled_mm(dy_col_t, sdy_col, x_col_t.t(), sx_col, output_dtype=torch.float32)
        return dw.to(dtype=w_dtype) if dw.dtype != w_dtype else dw
    if w_dtype == torch.bfloat16:
        return _mxfp8_scaled_mm(dy_col_t, sdy_col, x_col_t.t(), sx_col, output_dtype=torch.bfloat16)
    if _MXFP8_FP32_OUT_SUPPORTED is not False:
        try:
            dw = _mxfp8_scaled_mm(dy_col_t, sdy_col, x_col_t.t(), sx_col, output_dtype=torch.float32)
            _MXFP8_FP32_OUT_SUPPORTED = True
            return dw.to(dtype=w_dtype) if dw.dtype != w_dtype else dw
        except Exception:
            if w_dtype == torch.float32:
                raise
            _MXFP8_FP32_OUT_SUPPORTED = False
    dw = _mxfp8_scaled_mm(dy_col_t, sdy_col, x_col_t.t(), sx_col, output_dtype=torch.bfloat16)
    return dw.to(dtype=w_dtype) if dw.dtype != w_dtype else dw


_EMPTY_SENTINELS: dict[tuple[str, int | None, torch.dtype], torch.Tensor] = {}


def _empty_sentinel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Cached zero-element `(0,)` placeholder tensor for eager fast paths (never mutated, 0 bytes, inference-safe)."""
    dev_idx = (
        torch.cuda.current_device()
        if (device.type == "cuda" and device.index is None and torch.cuda.is_available())
        else device.index
    )
    key = (device.type, dev_idx, dtype)
    t = _EMPTY_SENTINELS.get(key)
    if t is None or t.is_inference():
        with torch.inference_mode(False):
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
    """Exact match to Triton 3.9 `native_specialize_impl` + `mangle_type` (`i32` vs `i64`, #1615-B1-3c)."""
    iv = int(v)
    if -(1 << 31) <= iv < (1 << 31):
        return 1 if iv == 1 else (2 if (iv % 16 == 0) else 0)
    return 4 if (iv % 16 == 0) else 5


def _fast_triton_launch(
    jit_fn: Any,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
) -> None:
    """Zero-binder Triton C-launcher fast path (`[P1-3]` + `#1615-B1-3c` device-context guard on hit AND miss)."""
    entry = _TRITON_CK_CACHE.get(cache_key) if _ENABLE_FAST_TRITON_LAUNCH else None
    if entry is not None and not _has_triton_hooks():
        run_fn, fn_handle, packed_meta = entry
        g0 = grid[0]
        g1 = grid[1] if len(grid) > 1 else 1
        g2 = grid[2] if len(grid) > 2 else 1
        cur_idx = torch._C._cuda_getDevice()
        dev_idx = cur_idx if device.index is None else device.index
        if dev_idx == cur_idx:
            run_fn(
                g0, g1, g2, torch._C._cuda_getCurrentRawStream(cur_idx),
                fn_handle, packed_meta, None, None, None, *runtime_args,
            )
            return
        with torch.cuda.device(dev_idx):
            run_fn(
                g0, g1, g2, torch._C._cuda_getCurrentRawStream(dev_idx),
                fn_handle, packed_meta, None, None, None, *runtime_args,
            )
            return
    with torch.cuda.device(device):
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
    """True iff `t` is a real eager CUDA Tensor/Parameter with no active dispatch/function mode (e.g. SAC)."""
    return (
        _HAS_TRITON
        and t.is_cuda
        and (not torch.compiler.is_compiling())
        and (type(t) is torch.Tensor or type(t) is nn.Parameter)
        and torch._C._len_torch_dispatch_stack() == 0
        and (not torch._C._is_torch_function_mode_enabled())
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

    @triton.jit(do_not_specialize=("sr_seed",))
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
        sr_seed_ptr,            # [1] int32 per-device GPU SR seed buffer (used when USE_GPU_SEED=True)
        R, R_pad, D,
        nc_atoms,               # D // 64
        nr_atoms,               # R_pad // 64
        sr_seed,                # int32 SR seed for the col (backward-consumed) operand (CroissAttn Gap #1)
        USE_RHT: tl.constexpr,
        USE_PTX: tl.constexpr,
        WRITE_Y: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        SR_COL: tl.constexpr = False,
        USE_GPU_SEED: tl.constexpr = False,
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
        base_seed_u32 = (
            (tl.load(sr_seed_ptr).to(tl.uint32) ^ tl.full((), sr_seed, tl.uint32))
            if USE_GPU_SEED
            else tl.full((), sr_seed, tl.uint32)
        )
        sr_col_u32 = base_seed_u32 ^ tl.full((), 0x5A5A5A5A, tl.uint32)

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
        sr_seed_ptr,            # [1] int32 per-device GPU SR seed buffer (used when USE_GPU_SEED=True)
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
        SR_COL: tl.constexpr = False,   # CroissAttn Gap #1
        USE_GPU_SEED: tl.constexpr = False,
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
        base_seed_u32 = (
            (tl.load(sr_seed_ptr).to(tl.uint32) ^ tl.full((), sr_seed, tl.uint32))
            if USE_GPU_SEED
            else tl.full((), sr_seed, tl.uint32)
        )
        sr_u32 = base_seed_u32 ^ (m_id.to(tl.uint32) * tl.full((), 0x9E3779B9, tl.uint32))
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
        # [A01 / Guardrail #1] PACK_MODE=0 packs FP32 master weights (wq/wk/wv): round to BF16 in-register so the
        # ZeRO-1 owner & BF16-all-gathered peers emit bit-identical NVFP4 codes/scales (grads stay unrounded).
        v0_src = val0.to(tl.bfloat16) if (USE_RHT or (PACK_MODE == 0 and val0.dtype == tl.float32)) else val0.to(tl.float32)
        v1_src = val1.to(tl.bfloat16) if (USE_RHT or (PACK_MODE == 0 and val1.dtype == tl.float32)) else val1.to(tl.float32)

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

            vr0 = tl.dot(v0_src, Q64, out_dtype=tl.float32) if USE_RHT else v0_src.to(tl.float32)
            v3d0 = tl.reshape(vr0, (128, 4, 16))
            bm0 = tl.max(tl.abs(v3d0), axis=2)
            if TRACK_NEXT_AMAX:
                bm_acc = tl.maximum(bm_acc, tl.where((bm0 == bm0) & (bm0 < 3.4e38), bm0, 0.0))
            sb0 = _e4m3_ceil(tl.clamp(bm0 * inv_6_sglob, 0.0, 448.0))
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
                vr1 = tl.dot(v1_src, Q64, out_dtype=tl.float32) if USE_RHT else v1_src.to(tl.float32)
                v3d1 = tl.reshape(vr1, (128, 4, 16))
                bm1 = tl.max(tl.abs(v3d1), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, tl.where((bm1 == bm1) & (bm1 < 3.4e38), bm1, 0.0))
                sb1 = _e4m3_ceil(tl.clamp(bm1 * inv_6_sglob, 0.0, 448.0))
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
                vc0 = tl.dot(vt_top, Q64, out_dtype=tl.float32) if USE_RHT else vt_top.to(tl.float32)
                c3d0 = tl.reshape(vc0, (128, 4, 16))
                bmc0 = tl.max(tl.abs(c3d0), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, tl.where((bmc0 == bmc0) & (bmc0 < 3.4e38), bmc0, 0.0))
                sbc0 = _e4m3_ceil(tl.clamp(bmc0 * inv_6_sglob, 0.0, 448.0))
                sec0 = sbc0.to(tl.float32) * s_glob
                iec0 = tl.where(sec0 > 0.0, 1.0 / sec0, 0.0)
                ra0_g = ra_off + ra0
                r16_0 = ra0_g * 16 + ar16
                offs_c0 = (c128_out[:, None] * r_u16_stride + r16_0[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128_out[:, None] * r_u16_stride + r16_0[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d0 * iec0[:, :, None], (128, 64)),
                        sr_col_u32, offs_c0, USE_SR=(USE_SR or SR_COL), USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_0[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tc_out * nr_out + ra0_g) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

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
                ra1_g = ra_off + ra1
                r16_1 = ra1_g * 16 + ar16
                offs_c1 = (c128_out[:, None] * r_u16_stride + r16_1[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128_out[:, None] * r_u16_stride + r16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d1 * iec1[:, :, None], (128, 64)),
                        sr_col_u32, offs_c1, USE_SR=(USE_SR or SR_COL), USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_1[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tc_out * nr_out + ra1_g) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc1))

        if TRACK_NEXT_AMAX:
            tmax = tl.max(tl.max(bm_acc, axis=1), axis=0)
            safe_max = tl.where((tmax == tmax) & (tmax < 3.4e38), tmax, 0.0)
            max_i32 = tl.cast(safe_max, tl.int32, bitcast=True)
            if max_i32 > 0:
                cur_i32 = tl.load(next_amax_ptr)
                tl.atomic_max(next_amax_ptr, max_i32, mask=max_i32 > cur_i32)
            else:
                tl.atomic_cas(next_amax_ptr, 0, -2147483648)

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
        sr_seed_ptr,            # [1] int32 per-device GPU SR seed buffer (used when USE_GPU_SEED=True)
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
        SR_COL: tl.constexpr = False,   # CroissAttn Gap #1
        USE_GPU_SEED: tl.constexpr = False,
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
        base_seed_u32 = (
            (tl.load(sr_seed_ptr).to(tl.uint32) ^ tl.full((), sr_seed, tl.uint32))
            if USE_GPU_SEED
            else tl.full((), sr_seed, tl.uint32)
        )
        sr_u32 = base_seed_u32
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
                vr1 = tl.dot(v1_src, Q64, out_dtype=tl.float32) if USE_RHT else v1_src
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
                vc1 = tl.dot(vt_bot, Q64, out_dtype=tl.float32) if USE_RHT else vt_bot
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

        if TRACK_NEXT_AMAX:
            tmax = tl.max(tl.max(bm_acc, axis=1), axis=0)
            safe_max = tl.where((tmax == tmax) & (tmax < 3.4e38), tmax, 0.0)
            max_i32 = tl.cast(safe_max, tl.int32, bitcast=True)
            if max_i32 > 0:
                cur_i32 = tl.load(next_amax_i32_ptr)
                tl.atomic_max(next_amax_i32_ptr, max_i32, mask=max_i32 > cur_i32)
            else:
                tl.atomic_cas(next_amax_i32_ptr, 0, -2147483648)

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

    @triton.jit(do_not_specialize=("sr_seed",))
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
        sr_seed_ptr,            # [1] int32 per-device GPU SR seed buffer (used when USE_GPU_SEED=True)
        M, M_pad, N, C,
        nc_atoms, nr_atoms,
        sr_seed,                # int32 SR seed for the col (backward-consumed) operand (CroissAttn Gap #1)
        USE_SHORTCUT: tl.constexpr,
        USE_RHT: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        SR_COL: tl.constexpr = False,   # CroissAttn Gap #1
        USE_GPU_SEED: tl.constexpr = False,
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
        base_seed_u32 = (
            (tl.load(sr_seed_ptr).to(tl.uint32) ^ tl.full((), sr_seed, tl.uint32))
            if USE_GPU_SEED
            else tl.full((), sr_seed, tl.uint32)
        )
        sr_col_u32 = base_seed_u32 ^ tl.full((), 0x5A5A5A5A, tl.uint32)

        if NEED_ROW:
            vr0 = tl.dot(v0_src, Q64, out_dtype=tl.float32) if USE_RHT else v0_src
            v3d0 = tl.reshape(vr0, (128, 4, 16))
            sb0 = _e4m3_ceil(tl.clamp(tl.max(tl.abs(v3d0), axis=2) * inv_6s_row, 0.0, 448.0))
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
                sb1 = _e4m3_ceil(tl.clamp(tl.max(tl.abs(v3d1), axis=2) * inv_6s_row, 0.0, 448.0))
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
                sbc0 = _e4m3_ceil(tl.clamp(tl.max(tl.abs(c3d0), axis=2) * inv_6s_col, 0.0, 448.0))
                sec0 = sbc0.to(tl.float32) * sg_col
                iec0 = tl.where(sec0 > 0.0, 1.0 / sec0, 0.0)
                r16_0 = ra0 * 16 + tl.arange(0, 16).to(tl.int64)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_0[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d0 * iec0[:, :, None], (128, 64)),
                        sr_col_u32, (c128[:, None] * r_u16_stride + r16_0[None, :]).to(tl.uint32),
                        USE_SR=SR_COL, USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_0[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

            ra1 = tile_r * 2 + 1
            if ra1 < nr64:
                vc1 = tl.dot(vt_bot, Q64, out_dtype=tl.float32) if USE_RHT else vt_bot
                c3d1 = tl.reshape(vc1, (128, 4, 16))
                sbc1 = _e4m3_ceil(tl.clamp(tl.max(tl.abs(c3d1), axis=2) * inv_6s_col, 0.0, 448.0))
                sec1 = sbc1.to(tl.float32) * sg_col
                iec1 = tl.where(sec1 > 0.0, 1.0 / sec1, 0.0)
                r16_1 = ra1 * 16 + tl.arange(0, 16).to(tl.int64)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d1 * iec1[:, :, None], (128, 64)),
                        sr_col_u32, (c128[:, None] * r_u16_stride + r16_1[None, :]).to(tl.uint32),
                        USE_SR=SR_COL, USE_PTX=USE_PTX,
                    ),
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

    @triton.jit(do_not_specialize=("sr_seed",))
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
        sr_seed_ptr,            # [1] int32 per-device GPU SR seed buffer (used when USE_GPU_SEED=True)
        sv_b, sv_l,
        R, T, N, L, M, M_pad,
        nr_atoms,
        sr_seed,                # int32 SR seed for the col (backward-consumed) operand (CroissAttn Gap #1)
        H: tl.constexpr,
        eps: tl.constexpr,
        SQRT_D_OVER_MAX: tl.constexpr,
        HAS_PREFIX: tl.constexpr,
        USE_RHT: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        SR_COL: tl.constexpr = False,   # CroissAttn Gap #1
        USE_GPU_SEED: tl.constexpr = False,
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

        if USE_RHT:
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
            yt_src = y_t.to(tl.bfloat16)
            y_t0, y_t1 = tl.split(tl.permute(tl.reshape(yt_src, (64, 2, 64)), (0, 2, 1)))  # [64, 64] bf16 each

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
            yb_src = y_b.to(tl.bfloat16)
            y_b0, y_b1 = tl.split(tl.permute(tl.reshape(yb_src, (64, 2, 64)), (0, 2, 1)))  # [64, 64] bf16 each

            r128 = tile_r * 128 + outer128
            c128 = h * 128 + outer128
            r_out_mask = r128 < Mp64
            z_u32 = tl.full((), 0, tl.uint32)
            base_seed_u32 = (
                (tl.load(sr_seed_ptr).to(tl.uint32) ^ tl.full((), sr_seed, tl.uint32))
                if USE_GPU_SEED
                else tl.full((), sr_seed, tl.uint32)
            )
            sr_col_u32 = base_seed_u32 ^ tl.full((), 0x5A5A5A5A, tl.uint32)

            if NEED_ROW:
                v0_src = tl.reshape(tl.permute(tl.join(y_t0, y_b0), (2, 0, 1)), (128, 64))
                vr0 = tl.dot(v0_src, Q64, out_dtype=tl.float32)
                v3d0 = tl.reshape(vr0, (128, 4, 16))
                sb0 = _e4m3_ceil(tl.clamp(tl.max(tl.abs(v3d0), axis=2) * inv_6s_row, 0.0, 448.0))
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
                vr1 = tl.dot(v1_src, Q64, out_dtype=tl.float32)
                v3d1 = tl.reshape(vr1, (128, 4, 16))
                sb1 = _e4m3_ceil(tl.clamp(tl.max(tl.abs(v3d1), axis=2) * inv_6s_row, 0.0, 448.0))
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
                    vc0 = tl.dot(vt_top, Q64, out_dtype=tl.float32)
                    c3d0 = tl.reshape(vc0, (128, 4, 16))
                    sbc0 = _e4m3_ceil(tl.clamp(tl.max(tl.abs(c3d0), axis=2) * inv_6s_col, 0.0, 448.0))
                    sec0 = sbc0.to(tl.float32) * sg_col
                    iec0 = tl.where(sec0 > 0.0, 1.0 / sec0, 0.0)
                    r16_0 = ra0 * 16 + tl.arange(0, 16).to(tl.int64)
                    tl.store(
                        q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_0[None, :],
                        _quant_e2m1_pack64_u16(
                            tl.reshape(c3d0 * iec0[:, :, None], (128, 64)),
                            sr_col_u32, (c128[:, None] * r_u16_stride + r16_0[None, :]).to(tl.uint32),
                            USE_SR=SR_COL, USE_PTX=USE_PTX,
                        ),
                        mask=r16_0[None, :] < r_u16_stride,
                    )
                    tl.store(s_col_u32_ptr + (h * nr64 + ra0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

                ra1 = tile_r * 2 + 1
                if ra1 < nr64:
                    vc1 = tl.dot(vt_bot, Q64, out_dtype=tl.float32)
                    c3d1 = tl.reshape(vc1, (128, 4, 16))
                    sbc1 = _e4m3_ceil(tl.clamp(tl.max(tl.abs(c3d1), axis=2) * inv_6s_col, 0.0, 448.0))
                    sec1 = sbc1.to(tl.float32) * sg_col
                    iec1 = tl.where(sec1 > 0.0, 1.0 / sec1, 0.0)
                    r16_1 = ra1 * 16 + tl.arange(0, 16).to(tl.int64)
                    tl.store(
                        q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_1[None, :],
                        _quant_e2m1_pack64_u16(
                            tl.reshape(c3d1 * iec1[:, :, None], (128, 64)),
                            sr_col_u32, (c128[:, None] * r_u16_stride + r16_1[None, :]).to(tl.uint32),
                            USE_SR=SR_COL, USE_PTX=USE_PTX,
                        ),
                        mask=r16_1[None, :] < r_u16_stride,
                    )
                    tl.store(s_col_u32_ptr + (h * nr64 + ra1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc1))
        else:
            r128 = tile_r * 128 + outer128
            c128 = h * 128 + outer128
            r_out_mask = r128 < Mp64
            z_u32 = tl.full((), 0, tl.uint32)
            base_seed_u32 = (
                (tl.load(sr_seed_ptr).to(tl.uint32) ^ tl.full((), sr_seed, tl.uint32))
                if USE_GPU_SEED
                else tl.full((), sr_seed, tl.uint32)
            )
            sr_col_u32 = base_seed_u32 ^ tl.full((), 0x5A5A5A5A, tl.uint32)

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
            if NEED_COL:
                ra0 = tile_r * 2
                if ra0 < nr64:
                    vc0 = tl.trans(y_t)
                    c3d0 = tl.reshape(vc0, (128, 4, 16))
                    sbc0 = _e4m3_ceil(tl.clamp(tl.max(tl.abs(c3d0), axis=2) * inv_6s_col, 0.0, 448.0))
                    sec0 = sbc0.to(tl.float32) * sg_col
                    iec0 = tl.where(sec0 > 0.0, 1.0 / sec0, 0.0)
                    r16_0 = ra0 * 16 + tl.arange(0, 16).to(tl.int64)
                    tl.store(
                        q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_0[None, :],
                        _quant_e2m1_pack64_u16(
                            tl.reshape(c3d0 * iec0[:, :, None], (128, 64)),
                            sr_col_u32, (c128[:, None] * r_u16_stride + r16_0[None, :]).to(tl.uint32),
                            USE_SR=SR_COL, USE_PTX=USE_PTX,
                        ),
                        mask=r16_0[None, :] < r_u16_stride,
                    )
                    tl.store(s_col_u32_ptr + (h * nr64 + ra0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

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
            if NEED_COL:
                ra1 = tile_r * 2 + 1
                if ra1 < nr64:
                    vc1 = tl.trans(y_b)
                    c3d1 = tl.reshape(vc1, (128, 4, 16))
                    sbc1 = _e4m3_ceil(tl.clamp(tl.max(tl.abs(c3d1), axis=2) * inv_6s_col, 0.0, 448.0))
                    sec1 = sbc1.to(tl.float32) * sg_col
                    iec1 = tl.where(sec1 > 0.0, 1.0 / sec1, 0.0)
                    r16_1 = ra1 * 16 + tl.arange(0, 16).to(tl.int64)
                    tl.store(
                        q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_1[None, :],
                        _quant_e2m1_pack64_u16(
                            tl.reshape(c3d1 * iec1[:, :, None], (128, 64)),
                            sr_col_u32, (c128[:, None] * r_u16_stride + r16_1[None, :]).to(tl.uint32),
                            USE_SR=SR_COL, USE_PTX=USE_PTX,
                        ),
                        mask=r16_1[None, :] < r_u16_stride,
                    )
                    tl.store(s_col_u32_ptr + (h * nr64 + ra1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc1))

            if NEED_ROW:
                rstd128 = tl.reshape(tl.permute(tl.join(rstd_t, rstd_b), (1, 0)), (128,))
                rm128 = r128 < M64
                b128 = r128 // L64
                l128 = r128 % L64
                is_pre128 = rm128 & (l128 < R64)
                is_sp128 = rm128 & (l128 >= R64)
                tn128 = tl.maximum(l128 - R64, 0)
                bt128 = b128 * T64 + (tn128 // N64)
                n128 = tn128 % N64
                om_base128 = ((bt128 * H64 + h) * N64 + n128) * 128
                v_base128 = b128 * svb64 + l128 * svl64 + h * 128
                for sub in tl.static_range(2):
                    d64 = sub * 64 + idx64
                    wn64 = tl.load(w_ptr + d64).to(tl.float32)
                    om_s = tl.load(om_ptr + om_base128[:, None] + d64[None, :], mask=is_sp128[:, None], other=0.0).to(tl.float32)
                    vs_s = tl.load(v_all_ptr + v_base128[:, None] + d64[None, :], mask=is_sp128[:, None], other=0.0).to(tl.float32)
                    vr_s = (om_s + ds * vs_s) * rstd128[:, None] * wn64[None, :]
                    if HAS_PREFIX:
                        lp128 = tl.minimum(l128, tl.maximum(R64 - 1, 0))
                        yp_s = tl.load(o_pre_ptr + ((b128 * R64 + lp128) * H64 + h)[:, None] * 128 + d64[None, :], mask=is_pre128[:, None], other=0.0).to(tl.float32)
                        vr_s = tl.where(is_pre128[:, None], yp_s, tl.where(is_sp128[:, None], vr_s, 0.0))
                    else:
                        vr_s = tl.where(is_sp128[:, None], vr_s, 0.0)
                    v3d_s = tl.reshape(vr_s, (128, 4, 16))
                    sb_s = _e4m3_ceil(tl.clamp(tl.max(tl.abs(v3d_s), axis=2) * inv_6s_row, 0.0, 448.0))
                    se_s = sb_s.to(tl.float32) * sg_row
                    ie_s = tl.where(se_s > 0.0, 1.0 / se_s, 0.0)
                    ca_s = h * 2 + sub
                    c16_s = ca_s * 16 + tl.arange(0, 16).to(tl.int64)
                    tl.store(
                        q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_s[None, :],
                        _quant_e2m1_pack64_u16(tl.reshape(v3d_s * ie_s[:, :, None], (128, 64)), z_u32, z_u32, USE_SR=False, USE_PTX=USE_PTX),
                        mask=r_out_mask[:, None],
                    )
                    tl.store(s_row_u32_ptr + (tile_r * nc64 + ca_s) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb_s))


# =============================================================================
# 2. Public `gb300_lab::wave7_*` Custom Ops (AutocastCUDA + Non-Aliasing Fake)
# =============================================================================


def _non_fp8_sum_dt(t: torch.Tensor) -> torch.dtype:
    if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return torch.bfloat16
    if t.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16 and t.dtype == torch.float16:
        return torch.bfloat16
    return t.dtype


def _resolve_w7_sum_dtype(x: torch.Tensor, residual: torch.Tensor, has_residual: bool) -> torch.dtype:
    if has_residual:
        # #1790-3a & #1685-1: widen `fp16 -> bf16` under `bf16` autocast, NEVER downcast `fp32`/`fp64` residual!
        return torch.promote_types(_non_fp8_sum_dt(x), _non_fp8_sum_dt(residual))
    return _resolve_cuda_compute_dtype(x)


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
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError(f"Expected floating-point 2D [R, D] tensor, got {tuple(x.shape)} {x.dtype}")
    R, D = x.shape
    if D <= 0 or (D % 32 != 0):
        raise ValueError(f"MXFP8 requires D > 0 and D % 32 == 0, got D={D}")
    if weight.ndim != 1 or weight.shape[0] != D or not weight.is_floating_point():
        raise ValueError(f"Expected floating-point 1D RMSNorm weight of shape ({D},), got {tuple(weight.shape)} {weight.dtype}")
    if weight.device != x.device:
        raise ValueError(f"weight device {weight.device} != x device {x.device}")
    if has_residual:
        if residual.shape != x.shape or not residual.is_floating_point():
            raise ValueError(f"residual mismatch: {tuple(residual.shape)} {residual.dtype} vs {tuple(x.shape)} {x.dtype}")
        if residual.device != x.device:
            raise ValueError(f"residual device {residual.device} != x device {x.device}")
    target_dtype = _resolve_w7_sum_dtype(x, residual, bool(has_residual))
    xc = _contig16(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
    rc = _contig16(residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual) if has_residual else xc
    wc = _contig16(weight)
    R_pad = _pad_up(R, 32)
    out_fp8 = torch.float8_e4m3fn

    if (
        _HAS_TRITON
        and xc.is_cuda
        and R > 0
        and D > 0
        and xc.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and wc.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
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
            "maxnreg": 255,
        }
        if (
            R >= 16 and (R % 16 == 0) and (R_pad % 16 == 0) and (D % 16 == 0)
            and num_r_tiles > 1 and num_c_tiles > 1
            and ((xc.data_ptr() | rc.data_ptr() | wc.data_ptr()) & 15) == 0
        ):
            m8_key = (
                "rn_mxfp8", xc.device.index, xc.dtype, wc.dtype, float(eps),
                bool(has_residual), bool(write_y), bool(dual_axis),
                _int_spec_tag(R), _int_spec_tag(R_pad), _int_spec_tag(D),
                _int_spec_tag(num_r_tiles), _int_spec_tag(num_c_tiles),
            )
            _fast_triton_launch(_wave7_rmsnorm_mxfp8_1stage_u32_kernel, m8_key, (num_r_tiles * 4,), m8_args, m8_kw, xc.device)
        else:
            with torch.cuda.device(xc.device):
                _wave7_rmsnorm_mxfp8_1stage_u32_kernel[(num_r_tiles * 4,)](*m8_args, **m8_kw)
        return x_sum, y_out, rstd, q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)

    # Exact PyTorch reference fallback (CPU, R == 0, or float64)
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
    with contextlib.ExitStack() as _ac_off:
        _ac_off.enter_context(torch.amp.autocast("cpu", enabled=False))
        if xc.is_cuda:
            _ac_off.enter_context(torch.amp.autocast("cuda", enabled=False))
        acc_dt = torch.float64 if (target_dtype == torch.float64 or wc.dtype == torch.float64) else torch.float32
        if has_residual:
            x_sum = (xc.to(dtype=acc_dt) + rc.to(dtype=acc_dt)).to(dtype=target_dtype)
            s_acc = x_sum.to(dtype=acc_dt)
        else:
            x_sum = torch.empty((0,), device=xc.device, dtype=target_dtype)
            s_acc = xc.to(dtype=acc_dt)
        rstd_acc = torch.rsqrt(s_acc.square().mean(dim=-1) + float(eps))
        rstd = rstd_acc.to(dtype=torch.float32)
        yf = s_acc * rstd_acc.unsqueeze(-1) * wc.to(dtype=acc_dt).unsqueeze(0)
        y_out = yf.to(dtype=target_dtype) if write_y else torch.empty((0,), device=xc.device, dtype=target_dtype)
        yf_f32 = yf.float()
    y_pad = F.pad(yf_f32, (0, 0, 0, R_pad - R)) if R_pad != R else yf_f32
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
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError(f"Expected floating-point 2D [R, D] tensor, got {tuple(x.shape)} {x.dtype}")
    R, D = x.shape
    R_pad = _sym_pad_up(R, 32)
    num_r_tiles = _sym_ceil_div(R_pad, 128)
    num_c_tiles = _sym_ceil_div(D, 128)
    out_dt = _resolve_w7_sum_dtype(x, residual, bool(has_residual))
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
    if has_residual:
        x_w = x.to(dtype=dt) if (dt == torch.bfloat16 and x.dtype == torch.float16) else x
        r_w = residual.to(dtype=dt) if (dt == torch.bfloat16 and residual.dtype == torch.float16) else residual
        with torch.amp.autocast("cuda", enabled=False):
            x_sum, y_out, rstd, q_r, s_r, q_c, s_c = _wave7_fused_rmsnorm_mxfp8_quant_v1._opoverload(
                x_w, r_w, weight, eps, has_residual, write_y, dual_axis
            )
        if write_y:
            y_out = _cast_cuda_autocast_fp(y_out, dt)
        return x_sum, y_out, rstd, q_r, s_r, q_c, s_c
    x_c = _cast_cuda_autocast_fp(x, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_fused_rmsnorm_mxfp8_quant_v1._opoverload(x_c, residual, weight, eps, has_residual, write_y, dual_axis)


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
    use_sr_col: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-pass `(Add+)RMSNorm` (+ optional BF16 `y` for `GDN2`) + Dual-Axis `Q64` RHT NVFP4 quant."""
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError(f"Expected floating-point 2D [R, D] tensor, got {tuple(x.shape)} {x.dtype}")
    R, D = x.shape
    if D <= 0 or (D % 64 != 0):
        raise ValueError(f"NVFP4 RMSNorm requires D > 0 and D % 64 == 0, got D={D}")
    if weight.ndim != 1 or weight.shape[0] != D or not weight.is_floating_point():
        raise ValueError(f"Expected floating-point 1D RMSNorm weight of shape ({D},), got {tuple(weight.shape)} {weight.dtype}")
    if weight.device != x.device:
        raise ValueError(f"weight device {weight.device} != x device {x.device}")
    if has_residual:
        if residual.shape != x.shape or not residual.is_floating_point():
            raise ValueError(f"residual mismatch: {tuple(residual.shape)} {residual.dtype} vs {tuple(x.shape)} {x.dtype}")
        if residual.device != x.device:
            raise ValueError(f"residual device {residual.device} != x device {x.device}")
    target_dtype = _resolve_w7_sum_dtype(x, residual, bool(has_residual))
    xc = _contig16(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
    rc = _contig16(residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual) if has_residual else xc
    wc = _contig16(weight)
    sr_col_on = bool(use_sr_col and need_col)
    if seed_pkt is not None:
        col_seed = 0 if xc.is_cuda else (int(seed_pkt[0].item()) if sr_col_on else 0)
        use_gpu_seed = bool(sr_col_on and xc.is_cuda)
        sr_seed_buf = seed_pkt if use_gpu_seed else torch.empty((0,), device=xc.device, dtype=torch.int32)
    else:
        use_gpu_seed = _w6_use_gpu_seed(sr_col_on, xc.device)
        col_seed, sr_seed_buf = _w6_ckpt_col_seed_and_buf("w7_rn", sr_col_on, use_gpu_seed, xc.device)
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)

    if (
        _HAS_TRITON
        and xc.is_cuda
        and R > 0
        and D > 0
        and xc.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and wc.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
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
            "COMPUTE_NVFP4_SGLOB": True, "USE_RHT": bool(use_rht), "num_warps": nw1, "maxnreg": 255,
        }
        aligned16 = (R >= 16 and (R % 16 == 0) and (R_pad % 16 == 0) and (D % 16 == 0)
                     and ((xc.data_ptr() | rc.data_ptr() | wc.data_ptr()) & 15) == 0)
        if aligned16:
            s1_key = (
                "rn4_s1", dev.index, xc.dtype, wc.dtype, float(eps), D, block_r, block_d,
                bool(has_residual), bool(use_rht), nw1, _int_spec_tag(R),
            )
            _fast_triton_launch(_wave7_add_rmsnorm_stats_kernel, s1_key, (_ceil_div(R, block_r),), s1_args, s1_kw, dev)
        else:
            with torch.cuda.device(dev):
                _wave7_add_rmsnorm_stats_kernel[(_ceil_div(R, block_r),)](*s1_args, **s1_kw)

        if need_row or need_col or write_y:
            q64_mat = _get_rht64_zero_sync(dev) if use_rht else xc
            use_ptx = _is_blackwell_cuda(dev)
            if not use_gpu_seed:
                sr_seed_buf = s_global_row
            q_row_u16 = q_row_u8.view(torch.uint16) if need_row else (q_col_u8.view(torch.uint16) if need_col else xc)
            s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else (s_col_u8.view(-1).view(torch.uint32) if need_col else rstd)
            q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
            s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
            s2_args = (
                x_sum if has_residual else xc,
                rstd, wc, q64_mat, s_global_row, s_global_col,
                y_out if write_y else xc,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32, sr_seed_buf,
                R, R_pad, D, num_c_atoms, num_r_atoms, col_seed,
            )
            s2_kw = {
                "USE_RHT": bool(use_rht), "USE_PTX": use_ptx, "WRITE_Y": bool(write_y),
                "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col), "SR_COL": sr_col_on,
                "USE_GPU_SEED": use_gpu_seed,
                "num_warps": 4 if use_rht else 8,
            }
            if aligned16 and ((sr_seed_buf.data_ptr() & 15) == 0) and num_c_atoms > 1 and num_r_atoms > 1:
                s2_key = (
                    "rn4_s2", dev.index, xc.dtype, wc.dtype, bool(use_rht), use_ptx,
                    bool(write_y), bool(need_row), bool(need_col),
                    _int_spec_tag(R), _int_spec_tag(R_pad), _int_spec_tag(D),
                    _int_spec_tag(num_c_atoms), _int_spec_tag(num_r_atoms), _int_spec_tag(col_seed),
                    sr_col_on, use_gpu_seed,
                )
                _fast_triton_launch(_wave7_rmsnorm_nvfp4_128x128_kernel, s2_key, (num_r_tiles, num_c_tiles), s2_args, s2_kw, dev)
            else:
                with torch.cuda.device(dev):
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
    with contextlib.ExitStack() as _ac_off:
        _ac_off.enter_context(torch.amp.autocast("cpu", enabled=False))
        if xc.is_cuda:
            _ac_off.enter_context(torch.amp.autocast("cuda", enabled=False))
        acc_dt = torch.float64 if (target_dtype == torch.float64 or wc.dtype == torch.float64) else torch.float32
        if has_residual:
            x_sum = (xc.to(dtype=acc_dt) + rc.to(dtype=acc_dt)).to(dtype=target_dtype)
            s_acc = x_sum.to(dtype=acc_dt)
        else:
            x_sum = torch.empty((0,), device=xc.device, dtype=target_dtype)
            s_acc = xc.to(dtype=acc_dt)
        rstd_acc = torch.rsqrt(s_acc.square().mean(dim=-1) + float(eps))
        rstd = rstd_acc.to(dtype=torch.float32)
        yf_acc = s_acc * rstd_acc.unsqueeze(-1) * wc.to(dtype=acc_dt).unsqueeze(0)
        y_out = yf_acc.to(dtype=target_dtype) if write_y else torch.empty((0,), device=xc.device, dtype=target_dtype)
        yf = yf_acc.float()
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
    with torch.amp.autocast("cpu", enabled=False):
        if need_row:
            yb = y_pad.view(R_pad, D // 16, 16)
            if use_rht:
                yb = yb @ _get_rht16_zero_sync(xc.device)
            sb = _ceil_e4m3_torch(torch.clamp(yb.abs().max(dim=-1).values / (6.0 * s_global_row), 0.0, 448.0))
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
                yt = yt @ _get_rht16_zero_sync(xc.device)
            sbc = _ceil_e4m3_torch(torch.clamp(yt.abs().max(dim=-1).values / (6.0 * s_global_col), 0.0, 448.0))
            sec = sbc.float() * s_global_col
            iec = torch.where(sec > 0.0, 1.0 / sec, torch.zeros_like(sec))
            uc = yt * iec.unsqueeze(-1)
            if sr_col_on:
                gen_c = torch.Generator(device=xc.device).manual_seed((int(col_seed) ^ 0x5A5A5A5A) & 0x7FFFFFFF)
                nibc = _quantize_e2m1_sr_pytorch(uc, torch.rand(uc.shape, device=xc.device, generator=gen_c)).view(D, R_pad // 2, 2)
            else:
                nibc = _quantize_e2m1_rtn_pytorch(uc).view(D, R_pad // 2, 2)
            q_col = ((nibc[..., 0] & 0x0F) | ((nibc[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
            s_col = _to_blocked_e4m3_reference(sbc)
        else:
            q_col = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
            s_col = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)
    return x_sum, y_out, rstd, q_row, s_row, q_col, s_col, s_global_row, s_global_col


def _fake_w7_rmsnorm_nvfp4_outputs(x, residual, has_residual, write_y, need_row, need_col):
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError(f"Expected floating-point 2D [R, D] tensor, got {tuple(x.shape)} {x.dtype}")
    R, D = x.shape
    R_pad = _sym_pad_up(R, 64) if need_col else _sym_pad_up(R, 16)
    num_r_tiles = _sym_ceil_div(R_pad, 128)
    num_c_tiles = _sym_ceil_div(D, 128)
    num_c_atoms = D // 64
    num_r_atoms = R_pad // 64 if need_col else 1
    out_dt = _resolve_w7_sum_dtype(x, residual, bool(has_residual))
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


@torch.library.custom_op("gb300_lab::wave7_fused_rmsnorm_nvfp4_quant_exec_v1", mutates_args=())
def _wave7_fused_rmsnorm_nvfp4_quant_exec_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    seed_pkt: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_wave7_fused_rmsnorm_nvfp4_quant(
        x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col, seed_pkt
    )


@_wave7_fused_rmsnorm_nvfp4_quant_exec_v1.register_fake
def _(x, residual, weight, seed_pkt, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col=False):
    return _fake_w7_rmsnorm_nvfp4_outputs(x, residual, has_residual, write_y, need_row, need_col)


@torch.library.custom_op("gb300_lab::wave7_fused_rmsnorm_nvfp4_quant_v1", mutates_args=(), tags=(torch.Tag.nondeterministic_seeded,))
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
    use_sr_col: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-pass `(Add+)RMSNorm` (+ optional BF16 `y` for `GDN2`) + Dual-Axis `Q64` RHT NVFP4 quant."""
    return _impl_wave7_fused_rmsnorm_nvfp4_quant(
        x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col, seed_pkt
    )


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
    use_sr_col: bool = False,
):
    if _use_eager_fastpath(x) and (not has_residual or _use_eager_fastpath(residual)):
        return _impl_wave7_fused_rmsnorm_nvfp4_quant(
            x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col
        )
    return _wave7_fused_rmsnorm_nvfp4_quant_v1(
        x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col
    )


@_wave7_fused_rmsnorm_nvfp4_quant_v1.register_fake
def _(x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col=False, seed_pkt=None):
    return _fake_w7_rmsnorm_nvfp4_outputs(x, residual, has_residual, write_y, need_row, need_col)


_register_effectful_op(torch.ops.gb300_lab.wave7_fused_rmsnorm_nvfp4_quant_v1.default, _EffectType.ORDERED)


def _compiled_w7_rmsnorm_nvfp4(
    x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col=False, seed_pkt=None
):
    if seed_pkt is None:
        sr_on = bool(use_sr_col and need_col)
        seed_pkt = _w6_draw_sr_seed_pkt_v1(_w6_gpu_seed_buf_for_op(x), sr_on, 1 if sr_on else 0, 0)
    return _wave7_fused_rmsnorm_nvfp4_quant_exec_v1(
        x, residual, weight, seed_pkt, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col
    )


_bind_seeded_custom_op(_wave7_fused_rmsnorm_nvfp4_quant_v1, _compiled_w7_rmsnorm_nvfp4)


def _wave7_rmsnorm_nvfp4_exec_autocast_cuda(
    x, residual, weight, seed_pkt, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col=False
):
    dt = torch.get_autocast_dtype("cuda")
    if has_residual:
        x_w = x.to(dtype=dt) if (dt == torch.bfloat16 and x.dtype == torch.float16) else x
        r_w = residual.to(dtype=dt) if (dt == torch.bfloat16 and residual.dtype == torch.float16) else residual
        with torch.amp.autocast("cuda", enabled=False):
            x_sum, y_out, rstd, q_r, s_r, q_c, s_c, sg_r, sg_c = _wave7_fused_rmsnorm_nvfp4_quant_exec_v1._opoverload(
                x_w, r_w, weight, seed_pkt, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col
            )
        if write_y:
            y_out = _cast_cuda_autocast_fp(y_out, dt)
        return x_sum, y_out, rstd, q_r, s_r, q_c, s_c, sg_r, sg_c
    x_c = _cast_cuda_autocast_fp(x, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_fused_rmsnorm_nvfp4_quant_exec_v1._opoverload(
            x_c, residual, weight, seed_pkt, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col
        )


def _wave7_rmsnorm_nvfp4_autocast_cuda(
    x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col=False, seed_pkt=None
):
    dt = torch.get_autocast_dtype("cuda")
    if has_residual:
        x_w = x.to(dtype=dt) if (dt == torch.bfloat16 and x.dtype == torch.float16) else x
        r_w = residual.to(dtype=dt) if (dt == torch.bfloat16 and residual.dtype == torch.float16) else residual
        with torch.amp.autocast("cuda", enabled=False):
            x_sum, y_out, rstd, q_r, s_r, q_c, s_c, sg_r, sg_c = _wave7_fused_rmsnorm_nvfp4_quant_v1._opoverload(
                x_w, r_w, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col, seed_pkt
            )
        if write_y:
            y_out = _cast_cuda_autocast_fp(y_out, dt)
        return x_sum, y_out, rstd, q_r, s_r, q_c, s_c, sg_r, sg_c
    x_c = _cast_cuda_autocast_fp(x, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_fused_rmsnorm_nvfp4_quant_v1._opoverload(
            x_c, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col, seed_pkt
        )


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_fused_rmsnorm_nvfp4_quant_exec_v1", _wave7_rmsnorm_nvfp4_exec_autocast_cuda, "AutocastCUDA"
)
_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_fused_rmsnorm_nvfp4_quant_v1", _wave7_rmsnorm_nvfp4_autocast_cuda, "AutocastCUDA"
)


def _impl_wave7_nvfp4_batched3_delayed_core(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    ring_read: torch.Tensor,
    live_ring: torch.Tensor | None,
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
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch packed-3 delayed Dual-Axis NVFP4 quant (`pack_mode=0`: weights, `1`: grads -> 1-GEMM wgrad+dgrad!)."""
    if x0.ndim != 2 or x1.shape != x0.shape or x2.shape != x0.shape:
        raise ValueError(f"Expected 3 identical 2D shapes, got {tuple(x0.shape)}, {tuple(x1.shape)}, {tuple(x2.shape)}")
    if x1.device != x0.device or x2.device != x0.device:
        raise ValueError(f"Mismatched devices in batched3: {x0.device}, {x1.device}, {x2.device}")
    s_idx = int(site_idx)
    if s_idx < 0:
        raise ValueError(f"site_idx={s_idx} must be >= 0")
    pm = int(pack_mode)
    if pm not in (0, 1):
        raise ValueError(f"Expected pack_mode in (0, 1), got {pm}")
    _validate_amax_ring(ring_read, s_idx + 3, x0.device)
    if pm == 0:
        dts = {x0.dtype, x1.dtype, x2.dtype}
        if len(dts) == 1:
            target_dtype = x0.dtype
        elif torch.float32 in dts or (torch.bfloat16 in dts and torch.float16 in dts):
            target_dtype = torch.float32
        else:
            target_dtype = x0.dtype
    else:
        target_dtype = _resolve_cuda_compute_dtype(x0)
    c0 = _contig16(x0.to(dtype=target_dtype) if x0.dtype != target_dtype else x0)
    c1 = _contig16(x1.to(dtype=target_dtype) if x1.dtype != target_dtype else x1)
    c2 = _contig16(x2.to(dtype=target_dtype) if x2.dtype != target_dtype else x2)
    R, C = c0.shape
    if pm == 0 and (R % 128 != 0 or C % 64 != 0):
        raise ValueError(f"pack_mode=0 requires R % 128 == 0 and C % 64 == 0, got {(R, C)}")
    if pm == 1 and (C % 128 != 0):
        raise ValueError(f"pack_mode=1 requires C % 128 == 0, got {(R, C)}")
    use_sr_col = bool(use_sr_col and need_col)
    any_sr = bool(use_sr or use_sr_col)
    pkt_meta = _get_pkt_plan_meta(seed_pkt)
    if pkt_meta is not None:
        is_reexec = int(pkt_meta.get("exec_count", 0)) > 0
        pkt_meta["exec_count"] = int(pkt_meta.get("exec_count", 0)) + 1
        suppress_ring_update = is_reexec or (not bool(pkt_meta.get("write_ring", True)))
        eff_live_ring = _w6_lookup_live_ring(int(pkt_meta.get("rid", 0))) if not suppress_ring_update else None
        eff_seed = 0 if c0.is_cuda else (int(seed_pkt[0].item()) if (seed_pkt is not None and any_sr) else 0)
        use_gpu_seed = bool(any_sr and c0.is_cuda)
        sr_seed_snap = seed_pkt if use_gpu_seed else None
    elif seed_pkt is not None:
        eff_live_ring = live_ring
        eff_seed = 0 if c0.is_cuda else (int(seed_pkt[0].item()) if any_sr else 0)
        use_gpu_seed = bool(any_sr and c0.is_cuda)
        sr_seed_snap = seed_pkt if use_gpu_seed else None
        suppress_ring_update = _is_checkpoint_recomputing() or (eff_live_ring is None)
    else:
        eff_live_ring = live_ring
        use_gpu_seed = _w6_use_gpu_seed(any_sr and bool(auto_sr), c0.device)
        _, eff_seed, suppress_ring_update, sr_seed_snap, ring_snap = _w6_ckpt_ring_record_or_replay(
            ring_read, s_idx, False, any_sr, bool(auto_sr), int(sr_seed), use_gpu_seed, c0.device
        )
        if ring_snap is not None:
            ring_read = ring_snap
        if eff_live_ring is None:
            suppress_ring_update = True
    track_next_amax = (not suppress_ring_update) and (eff_live_ring is not None)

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

        q64_mat = _get_rht64_zero_sync(dev) if use_rht else c0
        use_ptx = _is_blackwell_cuda(dev)
        sr_seed_buf = (
            (sr_seed_snap if sr_seed_snap is not None else _lab_gpu_sr_seed_buf(dev))
            if use_gpu_seed
            else ring_read
        )

        qr_u16 = qr_u8.view(torch.uint16) if need_row else qc_u8.view(torch.uint16)
        sr_u32 = sr_u8.view(-1).view(torch.uint32) if need_row else sc_u8.view(-1).view(torch.uint32)
        qc_u16 = qc_u8.view(torch.uint16) if need_col else qr_u16
        sc_u32 = sc_u8.view(-1).view(torch.uint32) if need_col else sr_u32

        eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if (use_sr or use_sr_col) else 0
        nw_b3 = 4 if use_rht else 8
        merge_slot5 = False
        if not track_next_amax or eff_live_ring is None:
            ring_k = ring_read
        elif int(eff_live_ring.data_ptr()) == int(ring_read.data_ptr()):
            ring_k = eff_live_ring
        else:
            can_share_live = False
            if _is_real_eager_tensor(eff_live_ring) and eff_live_ring.is_cuda:
                rmeta = _get_pkt_plan_meta(ring_read)
                if rmeta is not None and ("site_rot_epochs" in rmeta or "rot_epoch" in rmeta):
                    lb, loff = _resolve_base_ring_and_offset(eff_live_ring)
                    lb_key = _ring_key(lb)
                    seps = rmeta.get("site_rot_epochs")
                    ep_match = (
                        int(seps[s_idx]) == int(_SITE_ROT_EPOCH.get((lb_key, loff + s_idx), 0))
                        if (isinstance(seps, tuple) and s_idx < len(seps))
                        else int(rmeta.get("rot_epoch", 0)) == _RING_ROT_EPOCH.get(lb_key, 0)
                    )
                    if ep_match and bool(_get_live_ring_seeded_mask(lb, lb_key) & (1 << (loff + s_idx))):
                        can_share_live = True
            if can_share_live:
                ring_k = eff_live_ring
            else:
                with torch.inference_mode(False):
                    ring_k = ring_read.clone()
                    ring_k[s_idx, 5:6].zero_()
                merge_slot5 = True
        r_args = (
            c0, c1, c2, q64_mat, ring_k, s_glob,
            qr_u16, sr_u32, qc_u16, sc_u32, sr_seed_buf,
            R, R_pad, C, num_r_tiles, num_c_tiles, num_c_atoms, num_r_atoms,
            s_idx, eff_seed_i, float(headroom) / NVFP4_MAX_PRODUCT,
        )
        kw = {
            "PACK_MODE": pm, "USE_RHT": bool(use_rht), "USE_SR": bool(use_sr), "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
            "TRACK_NEXT_AMAX": track_next_amax, "IS_DELAYED": True, "SR_COL": bool(use_sr_col), "USE_GPU_SEED": use_gpu_seed,
            "num_warps": nw_b3,
            **_w6_rtn_occupancy_kw(nw_b3, (pm != 0) or bool(use_sr) or bool(use_sr_col), c0.dtype),
        }
        grid = (num_r_tiles, num_c_tiles, 3)
        if (
            R >= 16 and (R % 16 == 0) and (R_pad % 16 == 0) and (C % 16 == 0)
            and num_r_tiles > 1 and num_c_tiles > 1 and num_c_atoms > 1 and num_r_atoms > 1
            and ring_k.is_contiguous() and ring_k.dtype == torch.int32
            and ((c0.data_ptr() | c1.data_ptr() | c2.data_ptr() | ring_k.data_ptr() | sr_seed_buf.data_ptr()) & 15) == 0
        ):
            ck_key = (
                "b3", dev.index, c0.dtype, pm, bool(use_rht), bool(use_sr), use_ptx, bool(need_row), bool(need_col),
                _int_spec_tag(R), _int_spec_tag(R_pad), _int_spec_tag(C),
                _int_spec_tag(num_r_tiles), _int_spec_tag(num_c_tiles),
                _int_spec_tag(num_c_atoms), _int_spec_tag(num_r_atoms),
                _int_spec_tag(s_idx), _int_spec_tag(eff_seed_i), bool(use_sr_col), use_gpu_seed, nw_b3, track_next_amax,
            )
            _fast_triton_launch(_wave7_nvfp4_batched3_128x128_kernel, ck_key, grid, r_args, kw, dev)
        else:
            with torch.cuda.device(dev):
                _wave7_nvfp4_batched3_128x128_kernel[grid](*r_args, **kw)
        if merge_slot5 and eff_live_ring is not None:
            with _preserve_vc_safe(eff_live_ring):
                w5 = ring_k[s_idx, 5:6]
                c5 = eff_live_ring[s_idx, 5:6]
                eff_live_ring[s_idx, 5:6].copy_(
                    torch.where(
                        w5 > 0,
                        torch.maximum(c5, w5),
                        torch.where((w5 == _RING_ZERO_SEEDED_SENTINEL) & (c5 == 0), w5, c5),
                    )
                )

        return (
            qr_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            sr_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            qc_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
            sc_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            s_glob,
        )

    # Pure PyTorch reference fallback (CPU or R == 0)
    active_f32 = ring_read[s_idx, 4:5].view(torch.float32).to(device=c0.device)
    sg_ov = torch.where(
        active_f32 > 0.0,
        torch.clamp(active_f32 * (float(headroom) / NVFP4_MAX_PRODUCT), min=1e-12),
        torch.full_like(active_f32, 1.0 / 6.0),
    )
    want_pm = track_next_amax and (R > 0 and C > 0)
    if pm == 0:
        qrs, srs, post_max = [], [], 0.0
        for m_id, cm in enumerate((c0, c1, c2)):
            m_seed = (int(eff_seed) ^ ((m_id * 0x9E3779B9) & 0xFFFFFFFF)) & 0x7FFFFFFF
            qr_m, sr_m, _, _, _, pm_r = _nvfp4_single_load_pytorch_impl(
                cm, cm, 0, bool(use_rht), bool(use_sr), m_seed, bool(need_row), False, s_global_override=sg_ov,
                is_weight=True, compute_post_max=want_pm,
            )
            qrs.append(qr_m)
            srs.append(sr_m)
            post_max = max(post_max, pm_r)
        qr_out = torch.stack(qrs, dim=0) if need_row else torch.empty((0,), device=c0.device, dtype=torch.float4_e2m1fn_x2)
        sr_out = torch.stack(srs, dim=0) if need_row else torch.empty((0,), device=c0.device, dtype=torch.float8_e4m3fn)
        if need_col:
            w_cat = torch.cat([c0, c1, c2], dim=0)
            _, _, qc_out, sc_out, _, pm_c = _nvfp4_single_load_pytorch_impl(
                w_cat, w_cat, 0, bool(use_rht), bool(use_sr), int(eff_seed) & 0x7FFFFFFF, False, True, s_global_override=sg_ov,
                use_sr_col=bool(use_sr_col), is_weight=True, compute_post_max=want_pm,
            )
            post_max = max(post_max, pm_c)
        else:
            qc_out = torch.empty((0,), device=c0.device, dtype=torch.float4_e2m1fn_x2)
            sc_out = torch.empty((0,), device=c0.device, dtype=torch.float8_e4m3fn)
    else:
        g_cat = torch.cat([c0, c1, c2], dim=1)
        qr_out, sr_out, qc_out, sc_out, _, post_max = _nvfp4_single_load_pytorch_impl(
            g_cat, g_cat, 0, bool(use_rht), bool(use_sr), int(eff_seed) & 0x7FFFFFFF,
            bool(need_row), bool(need_col), s_global_override=sg_ov, use_sr_col=bool(use_sr_col), compute_post_max=want_pm,
        )
    if want_pm and eff_live_ring is not None:
        with _preserve_vc_safe(eff_live_ring):
            if post_max > 0.0:
                post_i32 = _float_to_pos_i32(post_max)
                torch.clamp_min_(eff_live_ring[s_idx, 5:6], post_i32)
            else:
                cur5 = eff_live_ring[s_idx, 5:6]
                eff_live_ring[s_idx, 5:6].copy_(torch.where(cur5 == 0, torch.full_like(cur5, _RING_ZERO_SEEDED_SENTINEL), cur5))
    return qr_out, sr_out, qc_out, sc_out, sg_ov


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
    use_sr_col: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_wave7_nvfp4_batched3_delayed_core(
        x0, x1, x2, amax_ring, _w6_resolve_live_ring(amax_ring), site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
        need_row, need_col, use_sr_col, seed_pkt,
    )


def _fake_w7_batched3_outputs(x0, pack_mode, need_row, need_col):
    R, C = x0.shape
    R_pad = _sym_pad_up(R, 64) if need_col else _sym_pad_up(R, 16)
    num_r_tiles = _sym_ceil_div(R_pad, 128)
    num_c_tiles = _sym_ceil_div(C, 128)
    num_c_atoms = _sym_ceil_div(C, 64)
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


@torch.library.custom_op("gb300_lab::wave7_nvfp4_batched3_delayed_exec_v1", mutates_args=())
def _wave7_nvfp4_batched3_delayed_exec_v1(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    ring_snap: torch.Tensor,
    seed_pkt: torch.Tensor,
    site_idx: int,
    headroom: float,
    pack_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_wave7_nvfp4_batched3_delayed_core(
        x0, x1, x2, ring_snap, None, site_idx, headroom, pack_mode, use_rht, use_sr, False, 0,
        need_row, need_col, use_sr_col, seed_pkt,
    )


@_wave7_nvfp4_batched3_delayed_exec_v1.register_fake
def _(x0, x1, x2, ring_snap, seed_pkt, site_idx, headroom, pack_mode, use_rht, use_sr, need_row, need_col, use_sr_col=False):
    _validate_amax_ring(ring_snap, int(site_idx) + 3, x0.device)
    return _fake_w7_batched3_outputs(x0, pack_mode, need_row, need_col)


# #1790-1d: preserve live calibration updates across FX DCE (`Graph.eliminate_dead_code()` & Inductor) while keeping SAC recomputable!
_torch_fx.node.has_side_effect(torch.ops.gb300_lab.wave7_nvfp4_batched3_delayed_exec_v1)
_torch_fx.node.has_side_effect(torch.ops.gb300_lab.wave7_nvfp4_batched3_delayed_exec_v1.default)


@torch.library.custom_op(
    "gb300_lab::wave7_nvfp4_batched3_bwd_snap_v1", mutates_args=(), tags=(torch.Tag.nondeterministic_seeded,)
)
def _wave7_nvfp4_batched3_bwd_snap_v1(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    ring_bwd: torch.Tensor,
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
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read-only `ring_bwd` packed-3 backward quantizer (`#1790-1a`: `mutates_args=()`, `ring_bwd._version == 0` across `retain_graph=True`)."""
    rb = _contig_bwd_snap_ring(ring_bwd)
    return _impl_wave7_nvfp4_batched3_delayed_core(
        x0, x1, x2, rb, _w6_resolve_live_ring_opt(rb), site_idx, headroom, pack_mode,
        use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col, seed_pkt,
    )


@_wave7_nvfp4_batched3_bwd_snap_v1.register_fake
def _(x0, x1, x2, ring_bwd, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col=False, seed_pkt=None):
    _validate_amax_ring(ring_bwd.contiguous(), int(site_idx) + 3, x0.device)
    return _fake_w7_batched3_outputs(x0, pack_mode, need_row, need_col)


_torch_fx.node.has_side_effect(torch.ops.gb300_lab.wave7_nvfp4_batched3_bwd_snap_v1)
_torch_fx.node.has_side_effect(torch.ops.gb300_lab.wave7_nvfp4_batched3_bwd_snap_v1.default)


@torch.library.custom_op("gb300_lab::wave7_nvfp4_batched3_delayed_v1", mutates_args=("amax_ring",), tags=(torch.Tag.nondeterministic_seeded,))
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
    use_sr_col: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch packed-3 delayed Dual-Axis NVFP4 quant (`pack_mode=0`: weights, `1`: grads)."""
    res = _impl_wave7_nvfp4_batched3_delayed(
        x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
        need_row, need_col, use_sr_col, seed_pkt,
    )
    _bump_expected_ring_ver(amax_ring)
    return res


def _exec_nvfp4_batched3_bwd_snap(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    ring_bwd: torch.Tensor,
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
):
    if _use_eager_fastpath(x0) and _use_eager_fastpath(x1) and _use_eager_fastpath(x2) and _use_eager_fastpath(ring_bwd):
        return _impl_wave7_nvfp4_batched3_delayed_core(
            x0, x1, x2, ring_bwd, _w6_resolve_live_ring_opt(ring_bwd), site_idx, headroom, pack_mode,
            use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col, None,
        )
    return _wave7_nvfp4_batched3_bwd_snap_v1(
        x0, x1, x2, ring_bwd, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col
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
    use_sr_col: bool = False,
):
    if _use_eager_fastpath(x0) and _use_eager_fastpath(x1) and _use_eager_fastpath(x2) and _use_eager_fastpath(amax_ring):
        return _impl_wave7_nvfp4_batched3_delayed(
            x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col
        )
    return _wave7_nvfp4_batched3_delayed_v1(
        x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col
    )


@_wave7_nvfp4_batched3_delayed_v1.register_fake
def _(x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col=False, seed_pkt=None):
    _validate_amax_ring(amax_ring, int(site_idx) + 3, x0.device)
    return _fake_w7_batched3_outputs(x0, pack_mode, need_row, need_col)


def _compiled_w7_batched3(
    x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
    need_row, need_col, use_sr_col=False, seed_pkt=None, *, _is_bwd_snap: bool = False,
):
    sr_col_eff = bool(use_sr_col and need_col)
    any_sr = bool((use_sr or sr_col_eff) and (need_row or need_col))
    pol = 1 if (any_sr and bool(auto_sr)) else 0
    pkt_plan, ring_snap = _w6_plan_delayed_v1(
        amax_ring, _w6_gpu_seed_buf_for_op(x0), int(site_idx), 1,
        False, any_sr, bool(auto_sr), int(sr_seed), pol, bool(_is_bwd_snap),
    )
    eff_pkt = _w6_bind_seed_pkt_v1(seed_pkt, pkt_plan) if seed_pkt is not None else pkt_plan
    outs = _wave7_nvfp4_batched3_delayed_exec_v1(
        x0, x1, x2, ring_snap, eff_pkt, site_idx, headroom, pack_mode, use_rht, use_sr, need_row, need_col, use_sr_col
    )
    _ = _w6_fence_ring_exec_v1(outs[4])
    return outs


def _compiled_w7_batched3_bwd_snap(
    x0, x1, x2, ring_bwd, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
    need_row, need_col, use_sr_col=False, seed_pkt=None,
):
    return _compiled_w7_batched3(
        x0, x1, x2, ring_bwd, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
        need_row, need_col, use_sr_col, seed_pkt, _is_bwd_snap=True,
    )


_bind_seeded_custom_op(_wave7_nvfp4_batched3_delayed_v1, _compiled_w7_batched3)
_bind_seeded_custom_op(_wave7_nvfp4_batched3_bwd_snap_v1, _compiled_w7_batched3_bwd_snap)


def _wave7_nvfp4_batched3_bwd_snap_autocast_cuda(
    x0, x1, x2, ring_bwd, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col=False, seed_pkt=None
):
    dt = torch.get_autocast_dtype("cuda")
    if int(pack_mode) == 0:
        x0_c, x1_c, x2_c = x0, x1, x2
    else:
        x0_c = _cast_cuda_autocast_fp(x0, dt)
        x1_c = _cast_cuda_autocast_fp(x1, dt)
        x2_c = _cast_cuda_autocast_fp(x2, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_nvfp4_batched3_bwd_snap_v1._opoverload(
            x0_c, x1_c, x2_c, ring_bwd, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
            need_row, need_col, use_sr_col, seed_pkt,
        )


def _wave7_nvfp4_batched3_exec_autocast_cuda(
    x0, x1, x2, ring_snap, seed_pkt, site_idx, headroom, pack_mode, use_rht, use_sr, need_row, need_col, use_sr_col=False
):
    dt = torch.get_autocast_dtype("cuda")
    if int(pack_mode) == 0:
        x0_c, x1_c, x2_c = x0, x1, x2
    else:
        x0_c = _cast_cuda_autocast_fp(x0, dt)
        x1_c = _cast_cuda_autocast_fp(x1, dt)
        x2_c = _cast_cuda_autocast_fp(x2, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_nvfp4_batched3_delayed_exec_v1._opoverload(
            x0_c, x1_c, x2_c, ring_snap, seed_pkt, site_idx, headroom, pack_mode, use_rht, use_sr, need_row, need_col, use_sr_col
        )


def _wave7_nvfp4_batched3_autocast_cuda(
    x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col=False, seed_pkt=None
):
    dt = torch.get_autocast_dtype("cuda")
    if int(pack_mode) == 0:
        x0_c, x1_c, x2_c = x0, x1, x2
    else:
        x0_c = _cast_cuda_autocast_fp(x0, dt)
        x1_c = _cast_cuda_autocast_fp(x1, dt)
        x2_c = _cast_cuda_autocast_fp(x2, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_nvfp4_batched3_delayed_v1._opoverload(
            x0_c, x1_c, x2_c, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed,
            need_row, need_col, use_sr_col, seed_pkt,
        )


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_nvfp4_batched3_delayed_exec_v1", _wave7_nvfp4_batched3_exec_autocast_cuda, "AutocastCUDA"
)
_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_nvfp4_batched3_bwd_snap_v1", _wave7_nvfp4_batched3_bwd_snap_autocast_cuda, "AutocastCUDA"
)
_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_nvfp4_batched3_delayed_v1", _wave7_nvfp4_batched3_autocast_cuda, "AutocastCUDA"
)


def _validate_asym_kv_bwd_inputs(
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
) -> tuple[int, int, int, int, int, int]:
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError(f"Expected floating-point 2D [B*L, D] x for AsymKV RMSNorm bwd, got {tuple(x.shape)} {x.dtype}")
    M, D = x.shape
    B_i, L_i, np_i, T_i, H_i, W_i = int(B), int(L), int(n_prefix), int(T), int(H), int(W)
    if B_i < 0 or np_i < 0 or T_i < 0 or H_i < 0 or W_i < 0:
        raise ValueError(f"Invalid AsymKV geometry B={B_i}, n_prefix={np_i}, T={T_i}, H={H_i}, W={W_i}")
    if L_i != np_i + T_i * H_i * W_i:
        raise ValueError(f"AsymKV L={L_i} != n_prefix + T*H*W ({np_i + T_i * H_i * W_i})")
    if M != B_i * L_i:
        raise ValueError(f"AsymKV x rows {M} != B*L ({B_i * L_i})")
    if weight.ndim != 1 or weight.shape[0] != D or weight.device != x.device or not weight.is_floating_point():
        raise ValueError(f"AsymKV weight mismatch: {tuple(weight.shape)} {weight.dtype} on {weight.device} vs ({D},) on {x.device}")
    if rstd.ndim != 1 or rstd.shape[0] != M or rstd.device != x.device or rstd.dtype != torch.float32:
        raise ValueError(f"AsymKV rstd mismatch: {tuple(rstd.shape)} {rstd.dtype} on {rstd.device} vs ({M},) float32 on {x.device}")
    s = max(1, int(stride))
    H_k = (H_i + s - 1) // s
    W_k = (W_i + s - 1) // s
    L_kv = np_i + (H_i * W_i if T_i > 0 else 0) + max(0, T_i - 1) * H_k * W_k
    M_kv = B_i * L_kv
    if has_q and (dh_q.shape != (M, D) or dh_q.device != x.device or not dh_q.is_floating_point()):
        raise ValueError(f"AsymKV dh_q mismatch: {tuple(dh_q.shape)} {dh_q.dtype} on {dh_q.device} vs {(M, D)} on {x.device}")
    if has_k and (dh_kv_k.shape != (M_kv, D) or dh_kv_k.device != x.device or not dh_kv_k.is_floating_point()):
        raise ValueError(f"AsymKV dh_kv_k mismatch: {tuple(dh_kv_k.shape)} {dh_kv_k.dtype} on {dh_kv_k.device} vs {(M_kv, D)} on {x.device}")
    if has_v and (dh_kv_v.shape != (M_kv, D) or dh_kv_v.device != x.device or not dh_kv_v.is_floating_point()):
        raise ValueError(f"AsymKV dh_kv_v mismatch: {tuple(dh_kv_v.shape)} {dh_kv_v.dtype} on {dh_kv_v.device} vs {(M, D)} on {x.device}")
    if has_dsum and (dsum.shape != (M, D) or dsum.device != x.device or not dsum.is_floating_point()):
        raise ValueError(f"AsymKV dsum mismatch: {tuple(dsum.shape)} {dsum.dtype} on {dsum.device} vs {(M, D)} on {x.device}")
    return M, D, s, H_k, W_k, L_kv


def _resolve_asym_bwd_out_dtype(x: torch.Tensor, dsum: torch.Tensor, has_dsum: bool) -> torch.dtype:
    # #1787-1 & #1790-3b: backward NEVER narrows FP32/FP64 `x` or `dsum` under `AutocastCUDA`!
    base_dt = x.dtype
    if has_dsum:
        return torch.promote_types(base_dt, dsum.dtype)
    return base_dt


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
    M, D, s, H_k, W_k, L_kv = _validate_asym_kv_bwd_inputs(
        x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum,
        B, L, n_prefix, T, H, W, stride,
    )
    target_dtype = x.dtype
    out_dtype = _resolve_asym_bwd_out_dtype(x, dsum, bool(has_dsum))
    xc = _contig16(x)
    wc = _contig16(weight)
    rstdc = _contig16(rstd)
    dhqc = _contig16(dh_q) if has_q else xc
    dhkc = _contig16(dh_kv_k) if has_k else xc
    dhvc = _contig16(dh_kv_v) if has_v else xc
    triton_fp = (torch.float16, torch.bfloat16, torch.float32)
    fuse_dsum = bool(has_dsum and dsum.dtype in triton_fp and out_dtype in triton_fp)
    dsumc = _contig16(dsum) if fuse_dsum else xc

    if (
        _HAS_TRITON
        and xc.is_cuda
        and D <= 8192
        and T > 1
        and s in (2, 3, 4)
        and M > 0
        and xc.dtype in triton_fp
        and wc.dtype in triton_fp
        and dhqc.dtype in triton_fp
        and dhkc.dtype in triton_fp
        and dhvc.dtype in triton_fp
        and dsumc.dtype in triton_fp
    ):
        dx_k_dt = out_dtype if out_dtype in triton_fp else torch.float32
        dx = torch.empty((M, D), device=xc.device, dtype=dx_k_dt)
        BLOCK_D = triton.next_power_of_2(D)
        rpp = 1 if M < 512 else (4 if M < 2048 else (16 if M <= 32768 else 32))
        n_progs = triton.cdiv(M, rpp)
        dw_part = torch.empty((n_progs, D), device=xc.device, dtype=torch.float32)
        any_fp32 = (
            xc.dtype == torch.float32
            or dx_k_dt == torch.float32
            or wc.dtype == torch.float32
            or (has_q and dhqc.dtype == torch.float32)
            or (has_k and dhkc.dtype == torch.float32)
            or (has_v and dhvc.dtype == torch.float32)
            or (fuse_dsum and dsumc.dtype == torch.float32)
        )
        nw = 4 if (BLOCK_D < 1024 or (BLOCK_D == 1024 and not any_fp32)) else 8
        with torch.cuda.device(xc.device):
            _wave7_rmsnorm_bwd_asym_kv_dsum_kernel[(n_progs,)](
                xc, wc, rstdc, dhqc, dhkc, dhvc, dsumc, dx, dw_part,
                M, L, L_kv, n_prefix, H, W, H_k, W_k,
                D=D, STRIDE=s, ROWS_PER_PROG=rpp, BLOCK_D=BLOCK_D,
                HAS_Q=bool(has_q), HAS_K=bool(has_k), HAS_V=bool(has_v), HAS_DSUM=fuse_dsum,
                num_warps=nw, maxnreg=255,
            )
        if has_dsum and not fuse_dsum:
            acc_d = torch.float64 if torch.float64 in (dx.dtype, dsum.dtype, out_dtype) else torch.float32
            dx_out = (dx.to(dtype=acc_d) + dsum.to(dtype=acc_d)).to(dtype=out_dtype)
        else:
            dx_out = dx.to(dtype=out_dtype) if dx.dtype != out_dtype else dx
        return dx_out, dw_part.sum(dim=0).to(dtype=wc.dtype)

    if M == 0:
        dx0 = dsum.to(dtype=out_dtype).clone() if has_dsum else torch.zeros((0, D), device=xc.device, dtype=out_dtype)
        return dx0, torch.zeros_like(wc)

    if T == 0 or D == 0 or T == 1 or s == 1:
        # #1672-4c + #1733-1: `T <= 1` or `s == 1` has `M == M_kv` 1:1 unpooled rows across all frames!
        if D == 0:
            dx0 = dsum.to(dtype=out_dtype).clone() if has_dsum else torch.zeros((M, 0), device=xc.device, dtype=out_dtype)
            return dx0, torch.zeros_like(wc)
        acc_dt = (
            torch.float64
            if torch.float64 in (xc.dtype, wc.dtype, dhqc.dtype, dhkc.dtype, dhvc.dtype, dsum.dtype if has_dsum else xc.dtype, out_dtype)
            else torch.float32
        )
        dy_tot = torch.zeros((M, D), device=xc.device, dtype=acc_dt)
        if has_q:
            dy_tot = dy_tot + dhqc.to(dtype=acc_dt)
        if has_k:
            dy_tot = dy_tot + dhkc.to(dtype=acc_dt)
        if has_v:
            dy_tot = dy_tot + dhvc.to(dtype=acc_dt)
        rstd_a = rstdc.to(dtype=acc_dt).unsqueeze(-1)
        xhat = xc.to(dtype=acc_dt) * rstd_a
        dw = (dy_tot * xhat).sum(dim=0).to(dtype=wc.dtype)
        wdy = dy_tot * wc.to(dtype=acc_dt).unsqueeze(0)
        c_mean = (wdy * xhat).mean(dim=-1, keepdim=True)
        dx_f = (wdy - xhat * c_mean) * rstd_a
        if has_dsum:
            dx_f = dx_f + dsum.to(dtype=acc_dt)
        return dx_f.to(dtype=out_dtype), dw

    xc_fb = xc.float() if (has_dsum and xc.dtype in (torch.float16, torch.bfloat16) and out_dtype in (torch.float32, torch.float64)) else xc
    dx, dw = _rmsnorm_bwd_asym_kv_v1(
        xc_fb, wc, rstdc, dhqc, dhkc, dhvc, has_q, has_k, has_v, B, L, n_prefix, T, H, W, s
    )
    if has_dsum:
        acc_d = torch.float64 if torch.float64 in (dx.dtype, dsum.dtype, out_dtype) else torch.float32
        dx = (dx.to(dtype=acc_d) + dsum.to(dtype=acc_d)).to(dtype=out_dtype)
    elif dx.dtype != out_dtype:
        dx = dx.to(dtype=out_dtype)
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
    _validate_asym_kv_bwd_inputs(
        x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum,
        B, L, n_prefix, T, H, W, stride,
    )
    out_dt = _resolve_asym_bwd_out_dtype(x, dsum, bool(has_dsum))
    return torch.empty(x.shape, device=x.device, dtype=out_dt), torch.empty(weight.shape, device=weight.device, dtype=weight.dtype)


def _wave7_rmsnorm_bwd_asym_kv_dsum_autocast_cuda(
    x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
):
    # #1787-1 & #1790-3b: disable autocast in backward WITHOUT downcasting saved FP32/FP64 `x` or `dsum`!
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_rmsnorm_bwd_asym_kv_dsum_v1._opoverload(
            x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum,
            has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride,
        )


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_rmsnorm_bwd_asym_kv_dsum_v1", _wave7_rmsnorm_bwd_asym_kv_dsum_autocast_cuda, "AutocastCUDA"
)


def _validate_add_cat_prefix_inputs(regs: torch.Tensor, x_tok: torch.Tensor, res_tok: torch.Tensor) -> None:
    if regs.ndim != 3 or x_tok.ndim != 3 or res_tok.ndim != 3:
        raise ValueError(
            f"fused_add_cat_prefix expects 3D [B, R/L, D] tensors, got {tuple(regs.shape)}, {tuple(x_tok.shape)}, {tuple(res_tok.shape)}"
        )
    if not (regs.is_floating_point() and x_tok.is_floating_point() and res_tok.is_floating_point()):
        raise ValueError(
            f"fused_add_cat_prefix requires floating-point tensors, got {regs.dtype}, {x_tok.dtype}, {res_tok.dtype}"
        )
    if res_tok.shape != x_tok.shape:
        raise ValueError(f"res_tok shape {tuple(res_tok.shape)} != x_tok shape {tuple(x_tok.shape)}")
    if regs.shape[0] != x_tok.shape[0] or regs.shape[2] != x_tok.shape[2]:
        raise ValueError(
            f"regs shape {tuple(regs.shape)} incompatible with x_tok shape {tuple(x_tok.shape)} on (B, D)"
        )
    if regs.device != x_tok.device or res_tok.device != x_tok.device:
        raise ValueError(f"Device mismatch in fused_add_cat_prefix: {regs.device}, {x_tok.device}, {res_tok.device}")


def _non_fp8_add_cat_dt(t: torch.Tensor) -> torch.dtype:
    if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return torch.bfloat16
    if t.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16 and t.dtype == torch.float16:
        return torch.bfloat16
    return t.dtype


def _resolve_add_cat_dtype(regs: torch.Tensor, x_tok: torch.Tensor, res_tok: torch.Tensor) -> torch.dtype:
    # #1790-3a & #1685-1: widen `fp16 -> bf16` under `bf16` autocast, NEVER downcast `fp32`/`fp64`!
    return torch.promote_types(
        _non_fp8_add_cat_dt(regs),
        torch.promote_types(_non_fp8_add_cat_dt(x_tok), _non_fp8_add_cat_dt(res_tok)),
    )


@torch.library.custom_op("gb300_lab::wave7_fused_add_cat_prefix_v1", mutates_args=())
def _wave7_fused_add_cat_prefix_v1(regs: torch.Tensor, x_tok: torch.Tensor, res_tok: torch.Tensor) -> torch.Tensor:
    """1-pass fused `cat([regs, x_tok + res_tok], dim=1)` for `H -> G/A` register transitions."""
    _validate_add_cat_prefix_inputs(regs, x_tok, res_tok)
    target_dtype = _resolve_add_cat_dtype(regs, x_tok, res_tok)
    triton_fp = (torch.float16, torch.bfloat16, torch.float32)
    B, R, D = regs.shape
    L_tok = x_tok.shape[1]
    out = torch.empty((B, R + L_tok, D), device=x_tok.device, dtype=target_dtype)
    if (
        _HAS_TRITON
        and x_tok.is_cuda
        and target_dtype in triton_fp
        and B > 0
        and R > 0
        and L_tok > 0
        and D > 0
    ):
        rc = _contig16(regs.to(dtype=target_dtype) if regs.dtype != target_dtype else regs)
        xc = _contig16(x_tok.to(dtype=target_dtype) if x_tok.dtype != target_dtype else x_tok)
        sc = _contig16(res_tok.to(dtype=target_dtype) if res_tok.dtype != target_dtype else res_tok)
        block_l = 16
        block_d = min(256, triton.next_power_of_2(D))
        grid = (_ceil_div(R + L_tok, block_l), _ceil_div(D, block_d), B)
        with torch.cuda.device(xc.device):
            _wave7_fused_add_cat_prefix_kernel[grid](
                rc, xc, sc, out, R, L_tok, D, BLOCK_L=block_l, BLOCK_D=block_d, num_warps=4
            )
        return out
    rc = (regs.to(dtype=target_dtype) if regs.dtype != target_dtype else regs).contiguous()
    xc = (x_tok.to(dtype=target_dtype) if x_tok.dtype != target_dtype else x_tok).contiguous()
    sc = (res_tok.to(dtype=target_dtype) if res_tok.dtype != target_dtype else res_tok).contiguous()
    acc_dt = torch.float64 if target_dtype == torch.float64 else torch.float32
    out[:, :R] = rc
    out[:, R:] = (xc.to(dtype=acc_dt) + sc.to(dtype=acc_dt)).to(dtype=target_dtype)
    return out


@_wave7_fused_add_cat_prefix_v1.register_fake
def _(regs: torch.Tensor, x_tok: torch.Tensor, res_tok: torch.Tensor) -> torch.Tensor:
    _validate_add_cat_prefix_inputs(regs, x_tok, res_tok)
    out_dt = _resolve_add_cat_dtype(regs, x_tok, res_tok)
    return torch.empty((regs.shape[0], regs.shape[1] + x_tok.shape[1], regs.shape[2]), device=x_tok.device, dtype=out_dt)


def _wave7_fused_add_cat_prefix_autocast_cuda(regs, x_tok, res_tok):
    # #1787-1, #1790-3a & #1685-1: widen `fp16 -> bf16` under `bf16` autocast, NEVER downcast `fp32`/`fp64`!
    dt = torch.get_autocast_dtype("cuda")
    r_w = regs.to(dtype=dt) if (dt == torch.bfloat16 and regs.dtype == torch.float16) else regs
    x_w = x_tok.to(dtype=dt) if (dt == torch.bfloat16 and x_tok.dtype == torch.float16) else x_tok
    s_w = res_tok.to(dtype=dt) if (dt == torch.bfloat16 and res_tok.dtype == torch.float16) else res_tok
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_fused_add_cat_prefix_v1._opoverload(r_w, x_w, s_w)


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_fused_add_cat_prefix_v1", _wave7_fused_add_cat_prefix_autocast_cuda, "AutocastCUDA"
)


def _fused_add_cat_prefix_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    regs, x_tok, res_tok = inputs
    ctx.R = regs.shape[1]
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


def _impl_wave7_nvfp4_bhld_quant_delayed_core(
    attn_bhld: torch.Tensor,
    ring_read: torch.Tensor,
    live_ring: torch.Tensor | None,
    site_idx: int,
    headroom: float,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
    use_sr_col: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch coalesced strided `BHLD -> BLC` Dual-Axis NVFP4 quant backed by 4-step GPU `amax_ring`."""
    if attn_bhld.ndim != 4 or not attn_bhld.is_floating_point():
        raise ValueError(f"Expected floating-point 4D [B, H, L, D] tensor, got {tuple(attn_bhld.shape)} {attn_bhld.dtype}")
    s_idx = int(site_idx)
    if s_idx < 0:
        raise ValueError(f"site_idx={s_idx} must be >= 0")
    _validate_amax_ring(ring_read, s_idx + 1, attn_bhld.device)
    target_dtype = _resolve_cuda_compute_dtype(attn_bhld)
    ac = attn_bhld.to(dtype=target_dtype) if attn_bhld.dtype != target_dtype else attn_bhld
    if ac.is_neg():
        ac = ac.resolve_neg()
    if ac.is_conj():
        ac = ac.resolve_conj()
    B, H, L, D = ac.shape
    M = B * L
    C = H * D
    if D <= 0 or (D % 64 != 0) or (C % 64 != 0):
        raise ValueError(f"BHLD NVFP4 requires D > 0 and D % 64 == 0, got D={D}, H={H}")
    if (
        ac.stride(3) != 1
        or (ac.stride(0) % 16 != 0)
        or (ac.stride(1) % 16 != 0)
        or (ac.stride(2) % 16 != 0)
    ):
        ac = ac.contiguous()
    if ac.is_cuda and _is_real_eager_tensor(ac) and (ac.data_ptr() & 15) != 0:
        ac = ac.clone(memory_format=torch.contiguous_format)
    sr_col_on = bool(use_sr_col and need_col)
    pkt_meta = _get_pkt_plan_meta(seed_pkt)
    if pkt_meta is not None:
        is_reexec = int(pkt_meta.get("exec_count", 0)) > 0
        pkt_meta["exec_count"] = int(pkt_meta.get("exec_count", 0)) + 1
        use_exact = bool(pkt_meta["use_exact"])
        suppress_ring_update = is_reexec or (not bool(pkt_meta.get("write_ring", True)))
        eff_live_ring = _w6_lookup_live_ring(int(pkt_meta.get("rid", 0))) if not suppress_ring_update else None
        eff_seed = 0 if ac.is_cuda else (int(seed_pkt[0].item()) if (seed_pkt is not None and sr_col_on) else 0)
        use_gpu_seed = bool(sr_col_on and ac.is_cuda)
        sr_seed_snap = seed_pkt if use_gpu_seed else None
    elif seed_pkt is not None:
        eff_live_ring = live_ring
        seeded_now = _is_ring_site_seeded(ring_read, s_idx)
        use_exact = bool(force_exact_amax) or (not seeded_now)
        suppress_ring_update = _is_checkpoint_recomputing() or (eff_live_ring is None)
        eff_seed = 0 if ac.is_cuda else (int(seed_pkt[0].item()) if sr_col_on else 0)
        use_gpu_seed = bool(sr_col_on and ac.is_cuda)
        sr_seed_snap = seed_pkt if use_gpu_seed else None
    else:
        eff_live_ring = live_ring
        use_gpu_seed = _w6_use_gpu_seed(sr_col_on, ac.device)
        use_exact, eff_seed, suppress_ring_update, sr_seed_snap, ring_snap = _w6_ckpt_ring_record_or_replay(
            ring_read, s_idx, force_exact_amax, sr_col_on, True, 0, use_gpu_seed, ac.device
        )
        if ring_snap is not None:
            ring_read = ring_snap
        if eff_live_ring is None:
            suppress_ring_update = True
    col_seed = (int(eff_seed) & 0x7FFFFFFF) if sr_col_on else 0
    R_pad = _pad_up(M, 64) if need_col else _pad_up(M, 16)
    write_ring = (not bool(force_exact_amax)) and (not suppress_ring_update) and (eff_live_ring is not None)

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

        q64_mat = _get_rht64_zero_sync(ac.device) if use_rht else ac
        use_ptx = _is_blackwell_cuda(ac.device)
        sr_seed_buf = (
            (sr_seed_snap if sr_seed_snap is not None else _lab_gpu_sr_seed_buf(ac.device))
            if use_gpu_seed
            else ring_read[s_idx, 4:5]
        )
        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

        if use_exact:
            a_flat = _contig16(ac)
            N_el = M * C
            amax_i32 = torch.zeros((1,), device=ac.device, dtype=torch.int32)
            with torch.cuda.device(ac.device):
                _nvfp4_fused_amax_kernel[(min(max(1, _ceil_div(N_el, 8192)), 592),)](
                    a_flat, a_flat, amax_i32, N_el, FUSE_MODE=0, BLOCK=8192, num_warps=8
                )
                scale_mult = (2.5 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
                if write_ring and eff_live_ring is not None:
                    with _preserve_vc_safe(eff_live_ring):
                        eff_live_ring[s_idx, 5:6].zero_()
                    nxt_ptr = eff_live_ring[s_idx, 5:6]
                else:
                    nxt_ptr = amax_i32
                _wave7_nvfp4_bhld_single_load_128x128_kernel[(num_r_tiles, num_c_tiles)](
                    ac, q64_mat, amax_i32, nxt_ptr, s_global,
                    q_row_u16, s_row_u32, q_col_u16, s_col_u32, sr_seed_buf,
                    ac.stride(0), ac.stride(1), ac.stride(2),
                    M, R_pad, L, C, D, num_c_atoms, num_r_atoms,
                    col_seed, float(scale_mult),
                    USE_RHT=bool(use_rht), USE_SR=False, USE_PTX=use_ptx,
                    NEED_ROW=bool(need_row), NEED_COL=bool(need_col),
                    TRACK_NEXT_AMAX=write_ring, IS_DELAYED=False,
                    SR_COL=sr_col_on,
                    USE_GPU_SEED=use_gpu_seed,
                    num_warps=4 if use_rht else 8,
                    **_w6_rtn_occupancy_kw(4 if use_rht else 8, sr_col_on, ac.dtype),
                )
            if write_ring and eff_live_ring is not None:
                _seed_ring_from_slot5(eff_live_ring, s_idx)
                if not _w6_is_capturing(ac.device):
                    _mark_ring_site_seeded(eff_live_ring, s_idx)
        else:
            scale_mult = float(headroom) / NVFP4_MAX_PRODUCT
            track_nxt = (not suppress_ring_update) and (eff_live_ring is not None)
            out_ring_t = eff_live_ring if (track_nxt and eff_live_ring is not None) else ring_read
            bh_args = (
                ac, q64_mat, ring_read[s_idx, 4:5], out_ring_t[s_idx, 5:6], s_global,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32, sr_seed_buf,
                ac.stride(0), ac.stride(1), ac.stride(2),
                M, R_pad, L, C, D, num_c_atoms, num_r_atoms,
                col_seed, float(scale_mult),
            )
            bh_kw = {
                "USE_RHT": bool(use_rht), "USE_SR": False, "USE_PTX": use_ptx,
                "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
                "TRACK_NEXT_AMAX": track_nxt, "IS_DELAYED": True, "SR_COL": sr_col_on, "USE_GPU_SEED": use_gpu_seed,
                "num_warps": 4 if use_rht else 8,
                **_w6_rtn_occupancy_kw(4 if use_rht else 8, sr_col_on, ac.dtype),
            }
            if (
                M >= 16 and (M % 16 == 0) and (R_pad % 16 == 0) and (C % 16 == 0) and (D % 16 == 0)
                and L > 1
                and ac.stride(0) >= 16 and (ac.stride(0) % 16 == 0)
                and ac.stride(1) >= 16 and (ac.stride(1) % 16 == 0)
                and ac.stride(2) >= 16 and (ac.stride(2) % 16 == 0)
                and num_c_atoms > 1 and num_r_atoms > 1
                and ring_read.is_contiguous() and ring_read.dtype == torch.int32
                and out_ring_t.is_contiguous() and out_ring_t.dtype == torch.int32
                and ((ac.data_ptr() | ring_read.data_ptr() | out_ring_t.data_ptr() | sr_seed_buf.data_ptr()) & 15) == 0
            ):
                bh_key = (
                    "bhld", ac.device.index, ac.dtype, bool(use_rht), use_ptx, bool(need_row), bool(need_col),
                    (s_idx & 1),
                    _int_spec_tag(ac.stride(0)), _int_spec_tag(ac.stride(1)), _int_spec_tag(ac.stride(2)),
                    _int_spec_tag(M), _int_spec_tag(R_pad), _int_spec_tag(L),
                    _int_spec_tag(C), _int_spec_tag(D),
                    _int_spec_tag(num_c_atoms), _int_spec_tag(num_r_atoms), _int_spec_tag(col_seed),
                    sr_col_on, use_gpu_seed, not track_nxt,
                )
                _fast_triton_launch(
                    _wave7_nvfp4_bhld_single_load_128x128_kernel, bh_key, (num_r_tiles, num_c_tiles),
                    bh_args, bh_kw, ac.device,
                )
            else:
                with torch.cuda.device(ac.device):
                    _wave7_nvfp4_bhld_single_load_128x128_kernel[(num_r_tiles, num_c_tiles)](*bh_args, **bh_kw)

        return (
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=ac.device, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=ac.device, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=ac.device, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=ac.device, dtype=torch.float8_e4m3fn),
            s_global,
        )

    # PyTorch reference fallback (CPU / M == 0; #1672-3b: cold empty `M == 0` NEVER seeds/burns calibration!)
    a_blc = ac.transpose(1, 2).reshape(M, C).contiguous()
    if use_exact:
        want_pm_ex = write_ring and (M > 0 and C > 0)
        qr, sr, qc, sc, sg, post_max = _nvfp4_single_load_pytorch_impl(
            a_blc, a_blc, 0, bool(use_rht), False, col_seed, bool(need_row), bool(need_col), s_global_override=None,
            use_sr_col=sr_col_on, compute_post_max=want_pm_ex,
        )
        if want_pm_ex and eff_live_ring is not None:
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
            if not _w6_is_capturing(ac.device):
                _mark_ring_site_seeded(eff_live_ring, s_idx)
        return qr, sr, qc, sc, sg
    active_f32 = ring_read[s_idx, 4:5].view(torch.float32).to(device=ac.device)
    sg_ov = torch.where(
        active_f32 > 0.0,
        torch.clamp(active_f32 * (float(headroom) / NVFP4_MAX_PRODUCT), min=1e-12),
        torch.full_like(active_f32, 1.0 / 6.0),
    )
    want_pm = (not suppress_ring_update) and (eff_live_ring is not None) and (M > 0 and C > 0)
    qr, sr, qc, sc, sg, post_max = _nvfp4_single_load_pytorch_impl(
        a_blc, a_blc, 0, bool(use_rht), False, col_seed, bool(need_row), bool(need_col), s_global_override=sg_ov,
        use_sr_col=sr_col_on, compute_post_max=want_pm,
    )
    if want_pm and eff_live_ring is not None:
        with _preserve_vc_safe(eff_live_ring):
            if post_max > 0.0:
                post_i32 = _float_to_pos_i32(post_max)
                torch.clamp_min_(eff_live_ring[s_idx, 5:6], post_i32)
            else:
                cur5 = eff_live_ring[s_idx, 5:6]
                eff_live_ring[s_idx, 5:6].copy_(torch.where(cur5 == 0, torch.full_like(cur5, _RING_ZERO_SEEDED_SENTINEL), cur5))
    return qr, sr, qc, sc, sg


def _impl_wave7_nvfp4_bhld_quant_delayed(
    attn_bhld: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
    use_sr_col: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_wave7_nvfp4_bhld_quant_delayed_core(
        attn_bhld, amax_ring, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col, seed_pkt
    )


def _fake_w7_bhld_outputs(attn_bhld, need_row, need_col):
    B, H, L, D = attn_bhld.shape
    M = B * L
    C = H * D
    R_pad = _sym_pad_up(M, 64) if need_col else _sym_pad_up(M, 16)
    num_r_tiles = _sym_ceil_div(R_pad, 128)
    num_c_tiles = _sym_ceil_div(C, 128)
    num_c_atoms = C // 64
    num_r_atoms = R_pad // 64 if need_col else 1
    q_row = torch.empty((R_pad, C // 2), device=attn_bhld.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=attn_bhld.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=attn_bhld.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=attn_bhld.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((C, R_pad // 2), device=attn_bhld.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=attn_bhld.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=attn_bhld.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=attn_bhld.device, dtype=torch.float8_e4m3fn)
    return q_row, s_row, q_col, s_col, torch.empty((1,), device=attn_bhld.device, dtype=torch.float32)


@torch.library.custom_op("gb300_lab::wave7_nvfp4_bhld_quant_delayed_exec_v1", mutates_args=())
def _wave7_nvfp4_bhld_quant_delayed_exec_v1(
    attn_bhld: torch.Tensor,
    ring_snap: torch.Tensor,
    seed_pkt: torch.Tensor,
    site_idx: int,
    headroom: float,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
    use_sr_col: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_wave7_nvfp4_bhld_quant_delayed_core(
        attn_bhld, ring_snap, None, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col, seed_pkt
    )


@_wave7_nvfp4_bhld_quant_delayed_exec_v1.register_fake
def _(attn_bhld, ring_snap, seed_pkt, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col=False):
    _validate_amax_ring(ring_snap, int(site_idx) + 1, attn_bhld.device)
    return _fake_w7_bhld_outputs(attn_bhld, need_row, need_col)


_torch_fx.node.has_side_effect(torch.ops.gb300_lab.wave7_nvfp4_bhld_quant_delayed_exec_v1)
_torch_fx.node.has_side_effect(torch.ops.gb300_lab.wave7_nvfp4_bhld_quant_delayed_exec_v1.default)


@torch.library.custom_op("gb300_lab::wave7_nvfp4_bhld_quant_delayed_v1", mutates_args=("amax_ring",), tags=(torch.Tag.nondeterministic_seeded,))
def _wave7_nvfp4_bhld_quant_delayed_v1(
    attn_bhld: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
    use_sr_col: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch coalesced strided `BHLD -> BLC` Dual-Axis NVFP4 quant backed by 4-step GPU `amax_ring`."""
    res = _impl_wave7_nvfp4_bhld_quant_delayed(
        attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col, seed_pkt
    )
    _bump_expected_ring_ver(amax_ring)
    return res


def _exec_nvfp4_bhld_quant_delayed(
    attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col=False
):
    if _use_eager_fastpath(attn_bhld) and _use_eager_fastpath(amax_ring):
        return _impl_wave7_nvfp4_bhld_quant_delayed(
            attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col
        )
    return _wave7_nvfp4_bhld_quant_delayed_v1(
        attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col
    )


@_wave7_nvfp4_bhld_quant_delayed_v1.register_fake
def _(attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col=False, seed_pkt=None):
    _validate_amax_ring(amax_ring, int(site_idx) + 1, attn_bhld.device)
    return _fake_w7_bhld_outputs(attn_bhld, need_row, need_col)


def _compiled_w7_bhld(
    attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col=False, seed_pkt=None
):
    sr_on = bool(use_sr_col and need_col)
    pkt_plan, ring_snap = _w6_plan_delayed_v1(
        amax_ring, _w6_gpu_seed_buf_for_op(attn_bhld), int(site_idx), 1,
        bool(force_exact_amax), sr_on, True, 0, 1 if sr_on else 0, False,
    )
    eff_pkt = _w6_bind_seed_pkt_v1(seed_pkt, pkt_plan) if seed_pkt is not None else pkt_plan
    outs = _wave7_nvfp4_bhld_quant_delayed_exec_v1(
        attn_bhld, ring_snap, eff_pkt, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col
    )
    _ = _w6_fence_ring_exec_v1(outs[4])
    return outs


_bind_seeded_custom_op(_wave7_nvfp4_bhld_quant_delayed_v1, _compiled_w7_bhld)


def _wave7_nvfp4_bhld_exec_autocast_cuda(
    attn_bhld, ring_snap, seed_pkt, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col=False
):
    dt = torch.get_autocast_dtype("cuda")
    a_c = _cast_cuda_autocast_fp(attn_bhld, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_nvfp4_bhld_quant_delayed_exec_v1._opoverload(
            a_c, ring_snap, seed_pkt, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col
        )


def _wave7_nvfp4_bhld_autocast_cuda(
    attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col=False, seed_pkt=None
):
    dt = torch.get_autocast_dtype("cuda")
    a_c = _cast_cuda_autocast_fp(attn_bhld, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_nvfp4_bhld_quant_delayed_v1._opoverload(
            a_c, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col, seed_pkt
        )


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_nvfp4_bhld_quant_delayed_exec_v1", _wave7_nvfp4_bhld_exec_autocast_cuda, "AutocastCUDA"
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
    if h_in.ndim < 3:
        raise ValueError(f"Expected h_in with ndim >= 3, got {tuple(h_in.shape)}")
    B, C = h_in.shape[0], h_in.shape[1]
    N = math.prod(h_in.shape[2:])
    M = B * N
    if out_norm_w.ndim != 1 or out_norm_w.shape[0] != C or out_norm_w.device != h_in.device:
        raise ValueError(f"Expected out_norm_w ({C},) on {h_in.device}, got {tuple(out_norm_w.shape)} on {out_norm_w.device}")
    if v_blh.device != h_in.device or v_blh.numel() != M * C:
        raise ValueError(f"v_blh mismatch: shape {tuple(v_blh.shape)} on {v_blh.device} vs expected numel {M * C} on {h_in.device}")
    if use_shortcut:
        if z_in.shape != h_in.shape or z_in.device != h_in.device:
            raise ValueError(f"z_in mismatch: {tuple(z_in.shape)} on {z_in.device} vs {tuple(h_in.shape)} on {h_in.device}")
        if shortcut.ndim != 1 or shortcut.shape[0] != C or shortcut.device != h_in.device:
            raise ValueError(f"shortcut mismatch: {tuple(shortcut.shape)} on {shortcut.device} vs ({C},) on {h_in.device}")
    target_dtype = _resolve_cuda_compute_dtype(h_in)
    hc = _contig16(_cast_cuda_autocast_fp(h_in, target_dtype))
    zc = _contig16(_cast_cuda_autocast_fp(z_in, target_dtype)) if use_shortcut else hc
    vc = _contig16(_cast_cuda_autocast_fp(v_blh, target_dtype))
    sc = _contig16(shortcut) if use_shortcut else hc
    owc = _contig16(out_norm_w)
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

        with torch.cuda.device(hc.device):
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
        return _wave7_hyena_outer_gate_mxfp8_quant_v1._opoverload(h_c, z_c, v_c, shortcut, out_norm_w, eps, use_shortcut, dual_axis)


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
    use_sr_col: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-pass fused `HyenaND3D outer_gate + RMSNorm -> Q64 RHT Dual-Axis NVFP4` (zero `y_blh` HBM!)."""
    if h_in.ndim < 3 or not h_in.is_floating_point():
        raise ValueError(f"Expected floating-point h_in with ndim >= 3, got {tuple(h_in.shape)} {h_in.dtype}")
    B, C = h_in.shape[0], h_in.shape[1]
    N = math.prod(h_in.shape[2:])
    M = B * N
    if out_norm_w.ndim != 1 or out_norm_w.shape[0] != C or out_norm_w.device != h_in.device or not out_norm_w.is_floating_point():
        raise ValueError(f"Expected out_norm_w ({C},) on {h_in.device}, got {tuple(out_norm_w.shape)} on {out_norm_w.device}")
    if v_blh.device != h_in.device or v_blh.numel() != M * C or not v_blh.is_floating_point():
        raise ValueError(f"v_blh mismatch: shape {tuple(v_blh.shape)} on {v_blh.device} vs expected numel {M * C} on {h_in.device}")
    if use_shortcut:
        if z_in.shape != h_in.shape or z_in.device != h_in.device or not z_in.is_floating_point():
            raise ValueError(f"z_in mismatch: {tuple(z_in.shape)} on {z_in.device} vs {tuple(h_in.shape)} on {h_in.device}")
        if shortcut.ndim != 1 or shortcut.shape[0] != C or shortcut.device != h_in.device or not shortcut.is_floating_point():
            raise ValueError(f"shortcut mismatch: {tuple(shortcut.shape)} on {shortcut.device} vs ({C},) on {h_in.device}")
    target_dtype = _resolve_cuda_compute_dtype(h_in)
    hc = _contig16(_cast_cuda_autocast_fp(h_in, target_dtype))
    zc = _contig16(_cast_cuda_autocast_fp(z_in, target_dtype)) if use_shortcut else hc
    vc = _contig16(_cast_cuda_autocast_fp(v_blh, target_dtype))
    sc = _contig16(shortcut) if use_shortcut else hc
    owc = _contig16(out_norm_w)
    sr_col_on = bool(use_sr_col and need_col)
    if seed_pkt is not None:
        col_seed = 0 if hc.is_cuda else (int(seed_pkt[0].item()) if sr_col_on else 0)
        use_gpu_seed = bool(sr_col_on and hc.is_cuda)
        sr_seed_buf = seed_pkt if use_gpu_seed else torch.empty((0,), device=hc.device, dtype=torch.int32)
    else:
        use_gpu_seed = _w6_use_gpu_seed(sr_col_on, hc.device)
        col_seed, sr_seed_buf = _w6_ckpt_col_seed_and_buf("w7_hy", sr_col_on, use_gpu_seed, hc.device)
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
            # #1672-4a: `SQRT_C_OVER_MAX` is `tl.constexpr`, so key on exact `int(C)` (NEVER `_int_spec_tag(C)`!)
            hr_key = (
                "hy4_s1", dev.index, hc.dtype, zc.dtype, vc.dtype, sc.dtype, owc.dtype, float(eps),
                _int_spec_tag(M), _int_spec_tag(N), int(C), bool(use_shortcut), bool(use_rht),
            )
            _fast_triton_launch(_wave7_hyena_outer_gate_rstd_kernel, hr_key, (_ceil_div(M, 32),), hr_args, hr_kw, dev)
        else:
            with torch.cuda.device(dev):
                _wave7_hyena_outer_gate_rstd_kernel[(_ceil_div(M, 32),)](*hr_args, **hr_kw)

        q64_mat = _get_rht64_zero_sync(dev) if use_rht else hc
        use_ptx = _is_blackwell_cuda(dev)
        if not use_gpu_seed:
            sr_seed_buf = s_glob_row
        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
        hq_args = (
            hv, zv, vv, sc, owc, rstd_f, q64_mat, s_glob_row, s_glob_col,
            q_row_u16, s_row_u32, q_col_u16, s_col_u32, sr_seed_buf,
            M, M_pad, N, C, num_c_atoms, num_r_atoms, col_seed,
        )
        hq_kw = {
            "USE_SHORTCUT": bool(use_shortcut), "USE_RHT": bool(use_rht), "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col), "SR_COL": sr_col_on,
            "USE_GPU_SEED": use_gpu_seed, "num_warps": 8,
        }
        if aligned_h and ((sr_seed_buf.data_ptr() & 15) == 0) and num_c_atoms > 1 and num_r_atoms > 1:
            hq_key = (
                "hy4_s2", dev.index, hc.dtype, zc.dtype, vc.dtype, sc.dtype, owc.dtype, bool(use_shortcut), bool(use_rht), use_ptx,
                bool(need_row), bool(need_col),
                _int_spec_tag(M), _int_spec_tag(M_pad), _int_spec_tag(N), _int_spec_tag(C),
                _int_spec_tag(num_c_atoms), _int_spec_tag(num_r_atoms), _int_spec_tag(col_seed),
                sr_col_on, use_gpu_seed,
            )
            _fast_triton_launch(_wave7_hyena_outer_gate_nvfp4_128x128_kernel, hq_key, (num_r_tiles, num_c_tiles), hq_args, hq_kw, dev)
        else:
            with torch.cuda.device(dev):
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
        num_c_atoms = _ceil_div(C, 64)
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
    qr, sr, _, _, _, _ = _nvfp4_single_load_pytorch_impl(
        yf_pad, yf_pad, 0, bool(use_rht), False, 0, bool(need_row), False, s_global_override=sg_row, compute_post_max=False
    )
    _, _, qc, sc_o, _, _ = _nvfp4_single_load_pytorch_impl(
        yf_pad, yf_pad, 0, bool(use_rht), False, col_seed, False, bool(need_col), s_global_override=sg_col,
        use_sr_col=sr_col_on, compute_post_max=False,
    )
    return rstd, qr, sr, qc, sc_o, sg_row, sg_col


def _fake_w7_hyena_nvfp4_outputs(h_in, need_row, need_col):
    B, C = h_in.shape[0], h_in.shape[1]
    N = 1
    for d in h_in.shape[2:]:
        N = N * d
    M = B * N
    M_pad = _sym_pad_up(M, 64) if need_col else _sym_pad_up(M, 16)
    num_r_tiles = _sym_ceil_div(M_pad, 128)
    num_c_tiles = _sym_ceil_div(C, 128)
    num_c_atoms = _sym_ceil_div(C, 64)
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


@torch.library.custom_op("gb300_lab::wave7_hyena_outer_gate_nvfp4_quant_exec_v1", mutates_args=())
def _wave7_hyena_outer_gate_nvfp4_quant_exec_v1(
    h_in: torch.Tensor,
    z_in: torch.Tensor,
    v_blh: torch.Tensor,
    shortcut: torch.Tensor,
    out_norm_w: torch.Tensor,
    seed_pkt: torch.Tensor,
    eps: float,
    use_shortcut: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_wave7_hyena_outer_gate_nvfp4_quant(
        h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col, use_sr_col, seed_pkt
    )


@_wave7_hyena_outer_gate_nvfp4_quant_exec_v1.register_fake
def _(h_in, z_in, v_blh, shortcut, out_norm_w, seed_pkt, eps, use_shortcut, use_rht, need_row, need_col, use_sr_col=False):
    return _fake_w7_hyena_nvfp4_outputs(h_in, need_row, need_col)


@torch.library.custom_op("gb300_lab::wave7_hyena_outer_gate_nvfp4_quant_v1", mutates_args=(), tags=(torch.Tag.nondeterministic_seeded,))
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
    use_sr_col: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-pass fused `HyenaND3D outer_gate + RMSNorm -> Q64 RHT Dual-Axis NVFP4` (zero `y_blh` HBM!)."""
    return _impl_wave7_hyena_outer_gate_nvfp4_quant(
        h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col, use_sr_col, seed_pkt
    )


def _exec_hyena_outer_gate_nvfp4_quant(h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col, use_sr_col=False):
    if _use_eager_fastpath(h_in) and _use_eager_fastpath(v_blh):
        return _impl_wave7_hyena_outer_gate_nvfp4_quant(
            h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col, use_sr_col
        )
    return _wave7_hyena_outer_gate_nvfp4_quant_v1(
        h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col, use_sr_col
    )


@_wave7_hyena_outer_gate_nvfp4_quant_v1.register_fake
def _(h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col, use_sr_col=False, seed_pkt=None):
    return _fake_w7_hyena_nvfp4_outputs(h_in, need_row, need_col)


_register_effectful_op(torch.ops.gb300_lab.wave7_hyena_outer_gate_nvfp4_quant_v1.default, _EffectType.ORDERED)


def _compiled_w7_hyena_nvfp4(
    h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col, use_sr_col=False, seed_pkt=None
):
    if seed_pkt is None:
        sr_on = bool(use_sr_col and need_col)
        seed_pkt = _w6_draw_sr_seed_pkt_v1(_w6_gpu_seed_buf_for_op(h_in), sr_on, 1 if sr_on else 0, 0)
    return _wave7_hyena_outer_gate_nvfp4_quant_exec_v1(
        h_in, z_in, v_blh, shortcut, out_norm_w, seed_pkt, eps, use_shortcut, use_rht, need_row, need_col, use_sr_col
    )


_bind_seeded_custom_op(_wave7_hyena_outer_gate_nvfp4_quant_v1, _compiled_w7_hyena_nvfp4)


def _wave7_hyena_outer_gate_nvfp4_exec_autocast_cuda(
    h_in, z_in, v_blh, shortcut, out_norm_w, seed_pkt, eps, use_shortcut, use_rht, need_row, need_col, use_sr_col=False
):
    dt = torch.get_autocast_dtype("cuda")
    h_c = _cast_cuda_autocast_fp(h_in, dt)
    z_c = _cast_cuda_autocast_fp(z_in, dt) if use_shortcut else z_in
    v_c = _cast_cuda_autocast_fp(v_blh, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_hyena_outer_gate_nvfp4_quant_exec_v1._opoverload(
            h_c, z_c, v_c, shortcut, out_norm_w, seed_pkt, eps, use_shortcut, use_rht, need_row, need_col, use_sr_col
        )


def _wave7_hyena_outer_gate_nvfp4_autocast_cuda(
    h_in, z_in, v_blh, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col, use_sr_col=False, seed_pkt=None
):
    dt = torch.get_autocast_dtype("cuda")
    h_c = _cast_cuda_autocast_fp(h_in, dt)
    z_c = _cast_cuda_autocast_fp(z_in, dt) if use_shortcut else z_in
    v_c = _cast_cuda_autocast_fp(v_blh, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_hyena_outer_gate_nvfp4_quant_v1._opoverload(
            h_c, z_c, v_c, shortcut, out_norm_w, eps, use_shortcut, use_rht, need_row, need_col, use_sr_col, seed_pkt
        )


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_hyena_outer_gate_nvfp4_quant_exec_v1", _wave7_hyena_outer_gate_nvfp4_exec_autocast_cuda, "AutocastCUDA"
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
    if o_mem.ndim != 5 or not o_mem.is_floating_point():
        raise ValueError(f"Expected floating-point 5D o_mem [B, T, H, N, D], got {tuple(o_mem.shape)} {o_mem.dtype}")
    B, T, H, N, D = o_mem.shape
    L = R + T * N
    if o_norm_w.ndim != 1 or o_norm_w.shape[0] != D or o_norm_w.device != o_mem.device or not o_norm_w.is_floating_point():
        raise ValueError(f"o_norm_w mismatch: {tuple(o_norm_w.shape)} on {o_norm_w.device} vs ({D},) on {o_mem.device}")
    if d_skip.ndim != 1 or d_skip.shape[0] != H or d_skip.device != o_mem.device or not d_skip.is_floating_point():
        raise ValueError(f"d_skip mismatch: {tuple(d_skip.shape)} on {d_skip.device} vs ({H},) on {o_mem.device}")
    if v_all.device != o_mem.device or v_all.shape != (B, L, H, D) or not v_all.is_floating_point():
        raise ValueError(f"v_all mismatch: {tuple(v_all.shape)} on {v_all.device} vs {(B, L, H, D)} on {o_mem.device}")
    if R > 0 and (o_pre.device != o_mem.device or o_pre.shape != (B, R, H, D) or not o_pre.is_floating_point()):
        raise ValueError(f"o_pre mismatch: {tuple(o_pre.shape)} on {o_pre.device} vs {(B, R, H, D)} on {o_mem.device}")
    target_dtype = _resolve_cuda_compute_dtype(o_mem)
    omc = _contig16(_cast_cuda_autocast_fp(o_mem, target_dtype))
    vc = _cast_cuda_autocast_fp(v_all, target_dtype)
    if vc.is_neg() or vc.is_conj() or vc.stride(3) != 1 or vc.stride(2) != vc.shape[3] or (vc.is_cuda and _is_real_eager_tensor(vc) and (vc.data_ptr() & 15) != 0):
        vc = _contig16(vc)
    opc = _contig16(_cast_cuda_autocast_fp(o_pre, target_dtype)) if R > 0 else omc
    wc = _contig16(o_norm_w.float())
    dsc = _contig16(d_skip.float())
    M = B * L
    C = H * D
    M_pad = _pad_up(M, 32)
    out_fp8 = torch.float8_e4m3fn

    if _HAS_TRITON and omc.is_cuda and D == 128 and M > 0:
        num_r_tiles = _ceil_div(M_pad, 128)
        rstd_o = torch.empty((B * T * N, H), device=omc.device, dtype=torch.float32)
        q_row = torch.empty((M_pad, C), device=omc.device, dtype=out_fp8)
        s_row_u8 = torch.empty((num_r_tiles * 128, H * 4), device=omc.device, dtype=out_fp8).view(torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, M_pad), device=omc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((H * 128, num_r_tiles * 4), device=omc.device, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=omc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((0,), device=omc.device, dtype=torch.uint8)

        with torch.cuda.device(omc.device):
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
    M_pad = _sym_pad_up(M, 32)
    num_r_tiles = _sym_ceil_div(M_pad, 128)
    num_c_tiles = _sym_ceil_div(C, 128)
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
        return _wave7_gdn2_out_norm_skip_mxfp8_quant_v1._opoverload(om_c, v_c, op_c, o_norm_w, d_skip, R, eps, dual_axis)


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
    use_sr_col: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-stage per-head `GDN2 out_norm_skip + Q64 RHT + Dual-Axis NVFP4` (`D == 128`, zero `out_4d` & zero `amax`!)."""
    if o_mem.ndim != 5 or not o_mem.is_floating_point():
        raise ValueError(f"Expected floating-point 5D o_mem [B, T, H, N, D], got {tuple(o_mem.shape)} {o_mem.dtype}")
    B, T, H, N, D = o_mem.shape
    L = R + T * N
    if o_norm_w.ndim != 1 or o_norm_w.shape[0] != D or o_norm_w.device != o_mem.device or not o_norm_w.is_floating_point():
        raise ValueError(f"o_norm_w mismatch: {tuple(o_norm_w.shape)} on {o_norm_w.device} vs ({D},) on {o_mem.device}")
    if d_skip.ndim != 1 or d_skip.shape[0] != H or d_skip.device != o_mem.device or not d_skip.is_floating_point():
        raise ValueError(f"d_skip mismatch: {tuple(d_skip.shape)} on {d_skip.device} vs ({H},) on {o_mem.device}")
    if v_all.device != o_mem.device or v_all.shape != (B, L, H, D) or not v_all.is_floating_point():
        raise ValueError(f"v_all mismatch: {tuple(v_all.shape)} on {v_all.device} vs {(B, L, H, D)} on {o_mem.device}")
    if R > 0 and (o_pre.device != o_mem.device or o_pre.shape != (B, R, H, D) or not o_pre.is_floating_point()):
        raise ValueError(f"o_pre mismatch: {tuple(o_pre.shape)} on {o_pre.device} vs {(B, R, H, D)} on {o_mem.device}")
    target_dtype = _resolve_cuda_compute_dtype(o_mem)
    omc = _contig16(_cast_cuda_autocast_fp(o_mem, target_dtype))
    vc = _cast_cuda_autocast_fp(v_all, target_dtype)
    if vc.is_neg() or vc.is_conj() or vc.stride(3) != 1 or vc.stride(2) != vc.shape[3] or (vc.is_cuda and _is_real_eager_tensor(vc) and (vc.data_ptr() & 15) != 0):
        vc = _contig16(vc)
    opc = _contig16(_cast_cuda_autocast_fp(o_pre, target_dtype)) if R > 0 else omc
    wc = _contig16(o_norm_w.float())
    dsc = _contig16(d_skip.float())
    sr_col_on = bool(use_sr_col and need_col)
    if seed_pkt is not None:
        col_seed = 0 if omc.is_cuda else (int(seed_pkt[0].item()) if sr_col_on else 0)
        use_gpu_seed = bool(sr_col_on and omc.is_cuda)
        sr_seed_buf = seed_pkt if use_gpu_seed else torch.empty((0,), device=omc.device, dtype=torch.int32)
    else:
        use_gpu_seed = _w6_use_gpu_seed(sr_col_on, omc.device)
        col_seed, sr_seed_buf = _w6_ckpt_col_seed_and_buf("w7_gdn2", sr_col_on, use_gpu_seed, omc.device)
    M = B * L
    C = H * D
    M_pad = _pad_up(M, 64) if need_col else _pad_up(M, 16)

    # #1505-1: the 1-stage kernel keeps 4x[64,64] FP32 live without RHT (255 regs + spills) -> RHT-only fast path.
    if _HAS_TRITON and omc.is_cuda and D == 128 and M > 0 and use_rht:
        num_r_tiles = _ceil_div(M_pad, 128)
        num_r_atoms = M_pad // 64 if need_col else 1
        rstd_o = torch.empty((B * T * N, H), device=omc.device, dtype=torch.float32)
        sg_row = torch.empty((1,), device=omc.device, dtype=torch.float32)
        sg_col = torch.empty((1,), device=omc.device, dtype=torch.float32)
        q_row_u8 = torch.empty((M_pad, C // 2), device=omc.device, dtype=torch.uint8) if need_row else torch.empty((0,), device=omc.device, dtype=torch.uint8)
        s_row_u8 = torch.empty((num_r_tiles * 128, (H * 2) * 4), device=omc.device, dtype=torch.uint8) if need_row else torch.empty((0,), device=omc.device, dtype=torch.uint8)
        q_col_u8 = torch.empty((C, M_pad // 2), device=omc.device, dtype=torch.uint8) if need_col else torch.empty((0,), device=omc.device, dtype=torch.uint8)
        s_col_u8 = torch.empty((H * 128, num_r_atoms * 4), device=omc.device, dtype=torch.uint8) if need_col else torch.empty((0,), device=omc.device, dtype=torch.uint8)

        q64_mat = _get_rht64_zero_sync(omc.device) if use_rht else omc
        use_ptx = _is_blackwell_cuda(omc.device)
        if not use_gpu_seed:
            sr_seed_buf = sg_row
        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

        with torch.cuda.device(omc.device):
            _wave7_gdn2_out_norm_skip_nvfp4_d128_kernel[(num_r_tiles, H)](
                omc, vc, opc, wc, dsc, q64_mat, rstd_o, sg_row, sg_col,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32, sr_seed_buf,
                vc.stride(0), vc.stride(1), R, T, N, L, M, M_pad, num_r_atoms, col_seed,
                H=H, eps=float(eps), SQRT_D_OVER_MAX=float(math.sqrt(128.0) / NVFP4_MAX_PRODUCT),
                HAS_PREFIX=(R > 0), USE_RHT=bool(use_rht), USE_PTX=use_ptx,
                NEED_ROW=bool(need_row), NEED_COL=bool(need_col), SR_COL=sr_col_on, USE_GPU_SEED=use_gpu_seed, num_warps=8,
            )
        return (
            rstd_o,
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=omc.device, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=omc.device, dtype=torch.float8_e4m3fn),
            # #1672-4b: fixed `torch.float4_e2m1fn_x2` when `need_col=False`!
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=omc.device, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=omc.device, dtype=torch.float8_e4m3fn),
            sg_row, sg_col,
        )

    # PyTorch / CUDA-non-RHT fallback (GDN2 NVFP4: compute_post_max=False -> 0 host syncs!)
    w_amax = wc.abs().max() if D > 0 else torch.zeros((), device=omc.device, dtype=torch.float32)
    sg_row = torch.clamp(w_amax * (math.sqrt(float(D)) / NVFP4_MAX_PRODUCT), min=1e-12).reshape(1)
    sg_col = torch.clamp(w_amax * ((4.0 if use_rht else 1.0) * math.sqrt(float(D)) / NVFP4_MAX_PRODUCT), min=1e-12).reshape(1)
    if M == 0:
        num_c_tiles = _ceil_div(C, 128)
        num_c_atoms = _ceil_div(C, 64)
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
    y_2d = _contig16(y_4d.reshape(M, C))
    if _HAS_TRITON and omc.is_cuda and C > 0 and (C % 64 == 0):
        # #1672-P2: route CUDA `use_rht=False` / `D != 128` through `_launch_single_load_cuda` (0 host syncs, honors `use_gpu_seed`!)
        amax_r_i32 = (sg_row * NVFP4_MAX_PRODUCT).view(torch.int32)
        amax_c_i32 = (sg_col * NVFP4_MAX_PRODUCT).view(torch.int32)
        s_mult = 1.0 / NVFP4_MAX_PRODUCT
        if need_row:
            y_row_in = _contig16(F.pad(y_2d, (0, 0, 0, M_pad - M))) if M_pad != M else y_2d
            qr, sr, _, _, _ = _launch_single_load_cuda(
                y_row_in, y_row_in, amax_r_i32, amax_r_i32, s_mult,
                0, bool(use_rht), False, 0, True, False, False,
            )
        else:
            qr = torch.empty((0,), device=omc.device, dtype=torch.float4_e2m1fn_x2)
            sr = torch.empty((0,), device=omc.device, dtype=torch.float8_e4m3fn)
        if need_col:
            _, _, qc, sc_o, _ = _launch_single_load_cuda(
                y_2d, y_2d, amax_c_i32, amax_c_i32, s_mult,
                0, bool(use_rht), False, col_seed, False, True, False,
                use_sr_col=sr_col_on, use_gpu_seed=use_gpu_seed,
                sr_seed_buf_override=(sr_seed_buf if use_gpu_seed else None),
            )
        else:
            qc = torch.empty((0,), device=omc.device, dtype=torch.float4_e2m1fn_x2)
            sc_o = torch.empty((0,), device=omc.device, dtype=torch.float8_e4m3fn)
        return rstd_o, qr, sr, qc, sc_o, sg_row, sg_col
    y_pad = F.pad(y_2d, (0, 0, 0, M_pad - M)) if M_pad != M else y_2d
    qr, sr, _, _, _, _ = _nvfp4_single_load_pytorch_impl(
        y_pad, y_pad, 0, bool(use_rht), False, 0, bool(need_row), False, s_global_override=sg_row, compute_post_max=False
    )
    _, _, qc, sc_o, _, _ = _nvfp4_single_load_pytorch_impl(
        y_pad, y_pad, 0, bool(use_rht), False, col_seed, False, bool(need_col), s_global_override=sg_col,
        use_sr_col=sr_col_on, compute_post_max=False,
    )
    return rstd_o, qr, sr, qc, sc_o, sg_row, sg_col


def _fake_w7_gdn2_nvfp4_outputs(o_mem, R, need_row, need_col):
    B, T, H, N, D = o_mem.shape
    M = B * (R + T * N)
    C = H * D
    M_pad = _sym_pad_up(M, 64) if need_col else _sym_pad_up(M, 16)
    num_r_tiles = _sym_ceil_div(M_pad, 128)
    num_c_tiles = _sym_ceil_div(C, 128)
    num_c_atoms = _sym_ceil_div(C, 64)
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


@torch.library.custom_op("gb300_lab::wave7_gdn2_out_norm_skip_nvfp4_quant_exec_v1", mutates_args=())
def _wave7_gdn2_out_norm_skip_nvfp4_quant_exec_v1(
    o_mem: torch.Tensor,
    v_all: torch.Tensor,
    o_pre: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    seed_pkt: torch.Tensor,
    R: int,
    eps: float,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_wave7_gdn2_out_norm_skip_nvfp4_quant(
        o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col, use_sr_col, seed_pkt
    )


@_wave7_gdn2_out_norm_skip_nvfp4_quant_exec_v1.register_fake
def _(o_mem, v_all, o_pre, o_norm_w, d_skip, seed_pkt, R, eps, use_rht, need_row, need_col, use_sr_col=False):
    return _fake_w7_gdn2_nvfp4_outputs(o_mem, R, need_row, need_col)


@torch.library.custom_op("gb300_lab::wave7_gdn2_out_norm_skip_nvfp4_quant_v1", mutates_args=(), tags=(torch.Tag.nondeterministic_seeded,))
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
    use_sr_col: bool = False,
    seed_pkt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-stage per-head `GDN2 out_norm_skip + Q64 RHT + Dual-Axis NVFP4` (`D == 128`, zero `out_4d` & zero `amax`!)."""
    return _impl_wave7_gdn2_out_norm_skip_nvfp4_quant(
        o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col, use_sr_col, seed_pkt
    )


def _exec_gdn2_out_norm_skip_nvfp4_quant(o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col, use_sr_col=False):
    if _use_eager_fastpath(o_mem) and _use_eager_fastpath(v_all):
        return _impl_wave7_gdn2_out_norm_skip_nvfp4_quant(
            o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col, use_sr_col
        )
    return _wave7_gdn2_out_norm_skip_nvfp4_quant_v1(
        o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col, use_sr_col
    )


@_wave7_gdn2_out_norm_skip_nvfp4_quant_v1.register_fake
def _(o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col, use_sr_col=False, seed_pkt=None):
    return _fake_w7_gdn2_nvfp4_outputs(o_mem, R, need_row, need_col)


_register_effectful_op(torch.ops.gb300_lab.wave7_gdn2_out_norm_skip_nvfp4_quant_v1.default, _EffectType.ORDERED)


def _compiled_w7_gdn2_nvfp4(
    o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col, use_sr_col=False, seed_pkt=None
):
    if seed_pkt is None:
        sr_on = bool(use_sr_col and need_col)
        seed_pkt = _w6_draw_sr_seed_pkt_v1(_w6_gpu_seed_buf_for_op(o_mem), sr_on, 1 if sr_on else 0, 0)
    return _wave7_gdn2_out_norm_skip_nvfp4_quant_exec_v1(
        o_mem, v_all, o_pre, o_norm_w, d_skip, seed_pkt, R, eps, use_rht, need_row, need_col, use_sr_col
    )


_bind_seeded_custom_op(_wave7_gdn2_out_norm_skip_nvfp4_quant_v1, _compiled_w7_gdn2_nvfp4)


def _wave7_gdn2_out_nvfp4_exec_autocast_cuda(
    o_mem, v_all, o_pre, o_norm_w, d_skip, seed_pkt, R, eps, use_rht, need_row, need_col, use_sr_col=False
):
    dt = torch.get_autocast_dtype("cuda")
    om_c = _cast_cuda_autocast_fp(o_mem, dt)
    v_c = _cast_cuda_autocast_fp(v_all, dt)
    op_c = _cast_cuda_autocast_fp(o_pre, dt) if R > 0 else o_pre
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_gdn2_out_norm_skip_nvfp4_quant_exec_v1._opoverload(
            om_c, v_c, op_c, o_norm_w, d_skip, seed_pkt, R, eps, use_rht, need_row, need_col, use_sr_col
        )


def _wave7_gdn2_out_nvfp4_autocast_cuda(
    o_mem, v_all, o_pre, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col, use_sr_col=False, seed_pkt=None
):
    dt = torch.get_autocast_dtype("cuda")
    om_c = _cast_cuda_autocast_fp(o_mem, dt)
    v_c = _cast_cuda_autocast_fp(v_all, dt)
    op_c = _cast_cuda_autocast_fp(o_pre, dt) if R > 0 else o_pre
    with torch.amp.autocast("cuda", enabled=False):
        return _wave7_gdn2_out_norm_skip_nvfp4_quant_v1._opoverload(
            om_c, v_c, op_c, o_norm_w, d_skip, R, eps, use_rht, need_row, need_col, use_sr_col, seed_pkt
        )


_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_gdn2_out_norm_skip_nvfp4_quant_exec_v1", _wave7_gdn2_out_nvfp4_exec_autocast_cuda, "AutocastCUDA"
)
_GB300_LAB_W7_AUTOCAST_LIB.impl(
    "wave7_gdn2_out_norm_skip_nvfp4_quant_v1", _wave7_gdn2_out_nvfp4_autocast_cuda, "AutocastCUDA"
)


# -----------------------------------------------------------------------------
# Zero-Dispatch Eager Fast-Path Helpers (eliminates Grace ARM CPU custom_op
# trampoline & mutates_args overhead in eager / DDP; compiles via custom_op!)
# -----------------------------------------------------------------------------


def _w7_maybe_advance_gpu_seed(ref: torch.Tensor, use_bwd_sr: bool, need_bwd: bool) -> None:
    """#1505-3 / #1506-5 / #1615-B1-3: compile-safe custom_op advance survives `torch.compile(fullgraph=True)`."""
    if bool(need_bwd):
        _w6_maybe_advance_gpu_seed(ref, bool(use_bwd_sr), True)


def _exec_rotate_amax_ring(amax_ring: torch.Tensor, need_bwd: bool = True) -> None:
    if (not need_bwd) or _is_checkpoint_recomputing():
        return
    if _use_eager_fastpath(amax_ring):
        _validate_amax_ring(amax_ring, 1, None)
        n_sites = int(amax_ring.shape[0])
        if n_sites > 0 and ((amax_ring.data_ptr() & 15) == 0):
            sr_buf = _lab_gpu_sr_seed_buf(amax_ring.device)
            if (sr_buf.data_ptr() & 15) == 0:
                block_s = max(1, triton.next_power_of_2(n_sites))
                _fast_triton_launch(
                    _rotate_amax_ring_kernel,
                    ("rot", amax_ring.device.index, True, n_sites, block_s, True),
                    (1,),
                    (amax_ring, sr_buf),
                    {"N_SITES": n_sites, "BLOCK_S": block_s, "ADVANCE_SR_SEED": True, "num_warps": 1},
                    amax_ring.device,
                )
                _bump_ring_rot_epoch(amax_ring)
                return
    _nvfp4_rotate_amax_ring_v1(amax_ring)


def _exec_mxfp8_quant_swizzled(x: torch.Tensor, out_is_e5m2: bool, dual_axis: bool):
    # #1792-3: resolve negated/conjugated views & <16B misaligned storage before delegating to `native_exec`!
    x = _contig16(x)
    native_exec = getattr(_fp8_lin_mod, "_exec_mxfp8_quant_swizzled", None)
    if native_exec is not None:
        return native_exec(x, bool(out_is_e5m2), True, bool(dual_axis))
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
        with torch.cuda.device(xc.device):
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
    use_sr_col: bool = False,
    is_weight: bool = False,
):
    if _use_eager_fastpath(x) and _use_eager_fastpath(amax_ring) and x.ndim == 2 and x.shape[0] > 0 and x.shape[1] > 0 and (need_row or need_col):
        s_idx = int(site_idx)
        if s_idx < 0:
            raise ValueError(f"site_idx={s_idx} must be >= 0")
        _validate_amax_ring(amax_ring, s_idx + 1, x.device)
        live_r = _w6_resolve_live_ring(amax_ring)
        target_dtype = x.dtype if bool(is_weight) else _resolve_cuda_compute_dtype(x)
        xc = _contig16(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
        R, C = xc.shape
        if need_row and (C % 64 != 0):
            raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C}")
        if need_col and (C % 16 != 0):
            raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C}")
        use_sr_col = bool(use_sr_col and need_col)
        any_sr = bool(use_sr or use_sr_col)
        use_gpu_seed = _w6_use_gpu_seed_nv4m(bool(auto_sr) and any_sr, xc.device)
        use_exact_path, eff_seed, suppress_ring_update, sr_seed_snap, ring_snap = _w6_ckpt_ring_record_or_replay(
            amax_ring, s_idx, force_exact_amax, any_sr, bool(auto_sr), int(sr_seed), use_gpu_seed, xc.device
        )
        ring_read = ring_snap if ring_snap is not None else amax_ring
        if not use_exact_path:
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
            q64_mat = _get_rht64_zero_sync(dev) if use_rht else xc
            use_ptx = _is_blackwell_cuda(dev)
            q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
            s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
            q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
            s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
            a_in = ring_read[s_idx, 4:5]
            a_next = live_r[s_idx, 5:6] if not suppress_ring_update else a_in
            sr_seed_buf = (
                (sr_seed_snap if sr_seed_snap is not None else _lab_gpu_sr_seed_buf(dev))
                if use_gpu_seed
                else a_in
            )
            eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if any_sr else 0
            sl_args = (
                xc, xc, q64_mat, a_in, a_next, s_global,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32, sr_seed_buf,
                R, R_pad, C, num_c_atoms, num_r_atoms,
                eff_seed_i, float(headroom) / NVFP4_MAX_PRODUCT,
            )
            sl_kw = {
                "FUSE_MODE": 0, "USE_RHT": bool(use_rht), "USE_SR": bool(use_sr), "USE_PTX": use_ptx,
                "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
                "TRACK_NEXT_AMAX": not suppress_ring_update, "IS_DELAYED": True, "SR_COL": bool(use_sr_col),
                "IS_WEIGHT": bool(is_weight), "USE_GPU_SEED": use_gpu_seed,
                "num_warps": 4 if use_rht else 8,
                **_w6_rtn_occupancy_kw(4 if use_rht else 8, any_sr, xc.dtype),
            }
            if (
                R >= 16 and (R % 16 == 0) and (R_pad % 16 == 0) and (C % 16 == 0)
                and num_c_atoms > 1 and num_r_atoms > 1
                and ((xc.data_ptr() | ring_read.data_ptr() | live_r.data_ptr() | sr_seed_buf.data_ptr()) & 15) == 0
            ):
                sl_key = (
                    "sl1", dev.index, xc.dtype, bool(use_rht), bool(use_sr), use_ptx, bool(need_row), bool(need_col),
                    (s_idx & 1),
                    _int_spec_tag(R), _int_spec_tag(R_pad), _int_spec_tag(C),
                    _int_spec_tag(num_c_atoms), _int_spec_tag(num_r_atoms), _int_spec_tag(eff_seed_i),
                    bool(use_sr_col), bool(is_weight), use_gpu_seed, suppress_ring_update,
                )
                _fast_triton_launch(_nvfp4_single_load_128x128_kernel, sl_key, (num_r_tiles, num_c_tiles), sl_args, sl_kw, dev)
            else:
                with torch.cuda.device(dev):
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
        with torch.cuda.device(xc.device):
            _nvfp4_fused_amax_kernel[(min(max(1, _ceil_div(N, 8192)), 592),)](
                xc, xc, amax_i32, N, FUSE_MODE=0, BLOCK=8192, IS_WEIGHT=bool(is_weight), num_warps=8
            )
        scale_mult = (2.5 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
        write_ring = (not bool(force_exact_amax)) and (not suppress_ring_update)
        if write_ring:
            with _preserve_vc_safe(live_r):
                live_r[s_idx, 5:6].zero_()
        res = _launch_single_load_cuda(
            xc, xc, amax_i32, live_r[s_idx, 5:6] if write_ring else amax_i32, scale_mult,
            0, bool(use_rht), bool(use_sr), eff_seed,
            bool(need_row), bool(need_col), write_ring, is_delayed=False,
            use_sr_col=bool(use_sr_col), is_weight=bool(is_weight),
            use_gpu_seed=use_gpu_seed, sr_seed_buf_override=sr_seed_snap,
        )
        if write_ring:
            _seed_ring_from_slot5(live_r, s_idx)
            if not _w6_is_capturing(xc.device):
                _mark_ring_site_seeded(live_r, s_idx)
        return res
    return _nvfp4_single_load_delayed_v1(
        x, empty, amax_ring, site_idx, headroom, 0,
        use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col, is_weight,
    )


def _exec_nvfp4_single_load_bwd_snap(
    x: torch.Tensor,
    empty: torch.Tensor,
    ring_bwd: torch.Tensor,
    site_idx: int,
    headroom: float,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool = False,
    use_sr_col: bool = False,
    is_weight: bool = False,
):
    """Read-only `ring_bwd` backward delayed quantizer (`#1790-1a, 1b, 1c`: `ring_bwd._version == 0` across `retain_graph=True`)."""
    if (
        _use_eager_fastpath(x)
        and _use_eager_fastpath(ring_bwd)
        and x.ndim == 2
        and x.shape[0] > 0
        and x.shape[1] > 0
        and (need_row or need_col)
    ):
        s_idx = int(site_idx)
        if s_idx >= 0 and ring_bwd.ndim == 2 and ring_bwd.shape[0] >= s_idx + 1 and ring_bwd.shape[1] == NVFP4_RING_SLOTS:
            live_r = _w6_resolve_live_ring_opt(ring_bwd)
            target_dtype = x.dtype if bool(is_weight) else _resolve_cuda_compute_dtype(x)
            xc = _contig16(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
            R, C = xc.shape
            if (not need_row or C % 64 == 0) and (not need_col or C % 16 == 0):
                sr_col_on = bool(use_sr_col and need_col)
                any_sr = bool(use_sr or sr_col_on)
                use_gpu_seed = _w6_use_gpu_seed_nv4m(bool(auto_sr) and any_sr, xc.device)
                use_exact_path, eff_seed, suppress_ring_update, sr_seed_snap, ring_snap = _w6_ckpt_ring_record_or_replay(
                    ring_bwd, s_idx, force_exact_amax, any_sr, bool(auto_sr), int(sr_seed), use_gpu_seed, xc.device
                )
                ring_read = ring_snap if ring_snap is not None else ring_bwd
                if live_r is None:
                    suppress_ring_update = True
                if not use_exact_path:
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
                    q64_mat = _get_rht64_zero_sync(dev) if use_rht else xc
                    use_ptx = _is_blackwell_cuda(dev)
                    q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
                    s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
                    q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
                    s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
                    a_in = ring_read[s_idx, 4:5]
                    track_nxt = (not suppress_ring_update) and (live_r is not None)
                    a_next = live_r[s_idx, 5:6] if (track_nxt and live_r is not None) else a_in
                    sr_seed_buf = (
                        (sr_seed_snap if sr_seed_snap is not None else _lab_gpu_sr_seed_buf(dev))
                        if use_gpu_seed
                        else a_in
                    )
                    eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if any_sr else 0
                    sl_args = (
                        xc, xc, q64_mat, a_in, a_next, s_global,
                        q_row_u16, s_row_u32, q_col_u16, s_col_u32, sr_seed_buf,
                        R, R_pad, C, num_c_atoms, num_r_atoms,
                        eff_seed_i, float(headroom) / NVFP4_MAX_PRODUCT,
                    )
                    sl_kw = {
                        "FUSE_MODE": 0, "USE_RHT": bool(use_rht), "USE_SR": bool(use_sr), "USE_PTX": use_ptx,
                        "NEED_ROW": bool(need_row), "NEED_COL": bool(need_col),
                        "TRACK_NEXT_AMAX": track_nxt, "IS_DELAYED": True, "SR_COL": sr_col_on,
                        "IS_WEIGHT": bool(is_weight), "USE_GPU_SEED": use_gpu_seed,
                        "num_warps": 4 if use_rht else 8,
                        **_w6_rtn_occupancy_kw(4 if use_rht else 8, any_sr, xc.dtype),
                    }
                    next_ptr_check = live_r.data_ptr() if (track_nxt and live_r is not None) else ring_read.data_ptr()
                    if (
                        R >= 16 and (R % 16 == 0) and (R_pad % 16 == 0) and (C % 16 == 0)
                        and num_c_atoms > 1 and num_r_atoms > 1
                        and ((xc.data_ptr() | ring_read.data_ptr() | next_ptr_check | sr_seed_buf.data_ptr()) & 15) == 0
                    ):
                        sl_key = (
                            "sl1", dev.index, xc.dtype, bool(use_rht), bool(use_sr), use_ptx, bool(need_row), bool(need_col),
                            (s_idx & 1),
                            _int_spec_tag(R), _int_spec_tag(R_pad), _int_spec_tag(C),
                            _int_spec_tag(num_c_atoms), _int_spec_tag(num_r_atoms), _int_spec_tag(eff_seed_i),
                            sr_col_on, bool(is_weight), use_gpu_seed, not track_nxt,
                        )
                        _fast_triton_launch(_nvfp4_single_load_128x128_kernel, sl_key, (num_r_tiles, num_c_tiles), sl_args, sl_kw, dev)
                    else:
                        with torch.cuda.device(dev):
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
                with torch.cuda.device(xc.device):
                    _nvfp4_fused_amax_kernel[(min(max(1, _ceil_div(N, 8192)), 592),)](
                        xc, xc, amax_i32, N, FUSE_MODE=0, BLOCK=8192, IS_WEIGHT=bool(is_weight), num_warps=8
                    )
                scale_mult = (2.5 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
                write_ring = (not bool(force_exact_amax)) and (not suppress_ring_update) and (live_r is not None)
                if write_ring and live_r is not None:
                    with _preserve_vc_safe(live_r):
                        live_r[s_idx, 5:6].zero_()
                res = _launch_single_load_cuda(
                    xc, xc, amax_i32, live_r[s_idx, 5:6] if (write_ring and live_r is not None) else amax_i32, scale_mult,
                    0, bool(use_rht), bool(use_sr), eff_seed,
                    bool(need_row), bool(need_col), write_ring, is_delayed=False,
                    use_sr_col=sr_col_on, is_weight=bool(is_weight),
                    use_gpu_seed=use_gpu_seed, sr_seed_buf_override=sr_seed_snap,
                )
                if write_ring and live_r is not None:
                    _seed_ring_from_slot5(live_r, s_idx)
                    if not _w6_is_capturing(xc.device):
                        _mark_ring_site_seeded(live_r, s_idx)
                return res
    return _nvfp4_single_load_bwd_snap_v1(
        x, empty, ring_bwd, site_idx, headroom, 0,
        use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col, is_weight,
    )


def _exec_nvfp4_single_load_dual(
    x: torch.Tensor,
    empty: torch.Tensor,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
    auto_sr: bool = False,
):
    use_sr_col = bool(use_sr_col and need_col)
    auto_col_seed = bool((use_sr_col or (use_sr and auto_sr)) and int(sr_seed) == 0)
    if _use_eager_fastpath(x) and x.ndim == 2 and x.shape[0] > 0 and x.shape[1] > 0 and (need_row or need_col):
        target_dtype = x.dtype if bool(is_weight) else _resolve_cuda_compute_dtype(x)
        xc = _contig16(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
        R, C = xc.shape
        if need_row and (C % 64 != 0):
            raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C}")
        if need_col and (C % 16 != 0):
            raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C}")
        N = R * C
        amax_i32 = torch.zeros((1,), device=xc.device, dtype=torch.int32)
        with torch.cuda.device(xc.device):
            _nvfp4_fused_amax_kernel[(min(max(1, _ceil_div(N, 8192)), 592),)](
                xc, xc, amax_i32, N, FUSE_MODE=0, BLOCK=8192, IS_WEIGHT=bool(is_weight), num_warps=8
            )
        scale_mult = (2.5 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
        use_gpu_seed = _w6_use_gpu_seed(auto_col_seed and (bool(use_sr) or bool(use_sr_col)), xc.device)
        eff_seed, sr_seed_snap = _w6_ckpt_auto_seed_and_buf(
            ("w7_dual", xc.device.type, xc.device.index), auto_col_seed, int(sr_seed), use_gpu_seed, xc.device
        )
        return _launch_single_load_cuda(
            xc, xc, amax_i32, amax_i32, scale_mult,
            0, bool(use_rht), bool(use_sr), eff_seed,
            bool(need_row), bool(need_col), False, is_delayed=False, use_sr_col=bool(use_sr_col),
            is_weight=bool(is_weight), use_gpu_seed=use_gpu_seed, sr_seed_buf_override=sr_seed_snap,
        )
    return _nvfp4_single_load_dual_v1(
        x, empty, 0, use_rht, use_sr, sr_seed, need_row, need_col, bool(use_sr_col), auto_col_seed, bool(is_weight)
    )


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
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError(f"Expected floating-point 2D [N, D] tensor for RMSNorm bwd, got {tuple(x.shape)} {x.dtype}")
    if weight.ndim != 1 or weight.shape[0] != x.shape[1] or weight.device != x.device or not weight.is_floating_point():
        raise ValueError(f"RMSNorm bwd weight mismatch: {tuple(weight.shape)} {weight.dtype} on {weight.device} vs D={x.shape[1]} on {x.device}")
    if rstd.ndim != 1 or rstd.shape[0] != x.shape[0] or rstd.device != x.device or rstd.dtype != torch.float32:
        raise ValueError(f"RMSNorm bwd rstd mismatch: {tuple(rstd.shape)} {rstd.dtype} on {rstd.device} vs ({x.shape[0]},) float32 on {x.device}")
    for nm, flag, t in (
        ("dy1", True, dy1),
        ("dy2", has_dy2, dy2),
        ("dy3", has_dy3, dy3),
        ("dy4", has_dy4, dy4),
        ("dsum", has_dsum, dsum),
    ):
        if flag and (t.shape != x.shape or t.device != x.device or not t.is_floating_point()):
            raise ValueError(f"RMSNorm bwd {nm} mismatch: {tuple(t.shape)} {t.dtype} on {t.device} vs {tuple(x.shape)} on {x.device}")
    triton_fp = (torch.float16, torch.bfloat16, torch.float32)
    if (
        _use_eager_fastpath(x)
        and x.shape[1] <= 8192
        and x.shape[0] > 0
        and x.dtype in triton_fp
        and weight.dtype in triton_fp
        and dy1.dtype in triton_fp
        and ((not has_dy2) or dy2.dtype in triton_fp)
        and ((not has_dy3) or dy3.dtype in triton_fp)
        and ((not has_dy4) or dy4.dtype in triton_fp)
    ):
        target_dtype = x.dtype
        out_dt = torch.promote_types(target_dtype, dsum.dtype) if has_dsum else target_dtype
        dx_dt = out_dt if out_dt in triton_fp else torch.float32
        xc = _contig16(x)
        wc = _contig16(weight)
        dy1c = _contig16(dy1)
        dy2c = _contig16(dy2) if has_dy2 else dy1c
        dy3c = _contig16(dy3) if has_dy3 else dy1c
        dy4c = _contig16(dy4) if has_dy4 else dy1c
        # #1792-2b: fuse `dsum` directly in FP32 inside `_rmsnorm_bwd_multi_kernel` and store `dx` in `dx_dt`!
        fuse_dsum = bool(has_dsum and dsum.dtype in triton_fp and out_dt in triton_fp)
        dsumc = _contig16(dsum) if fuse_dsum else dy1c
        rstdc = _contig16(rstd)
        N, D = xc.shape
        dx = torch.empty((N, D), device=xc.device, dtype=dx_dt)
        BLOCK_D = triton.next_power_of_2(D)
        rpp = 1 if N < 512 else (4 if N < 2048 else (16 if N <= 32768 else 32))
        n_progs = triton.cdiv(N, rpp)
        dw_part = torch.empty((n_progs, D), device=xc.device, dtype=torch.float32)
        any_fp32 = (
            xc.dtype == torch.float32
            or dx.dtype == torch.float32
            or wc.dtype == torch.float32
            or dy1c.dtype == torch.float32
            or (has_dy2 and dy2c.dtype == torch.float32)
            or (has_dy3 and dy3c.dtype == torch.float32)
            or (has_dy4 and dy4c.dtype == torch.float32)
            or (fuse_dsum and dsumc.dtype == torch.float32)
        )
        nw = 4 if (BLOCK_D < 1024 or (BLOCK_D == 1024 and not any_fp32)) else 8
        rb_args = (xc, wc, dy1c, dy2c, dy3c, dy4c, dsumc, rstdc, dx, dw_part, N)
        rb_kw = {
            "D": D, "ROWS_PER_PROG": rpp, "BLOCK_D": BLOCK_D,
            "HAS_DY2": has_dy2, "HAS_DY3": has_dy3, "HAS_DY4": has_dy4, "HAS_DSUM": fuse_dsum,
            "num_warps": nw, "maxnreg": 255,
        }
        if (
            N >= 16 and (N % 16 == 0)
            and ((xc.data_ptr() | wc.data_ptr() | dy1c.data_ptr() | dy2c.data_ptr() | dy3c.data_ptr() | dy4c.data_ptr() | dsumc.data_ptr() | rstdc.data_ptr()) & 15) == 0
        ):
            rb_key = (
                "rnbwd", xc.device.index, xc.dtype, dx.dtype, wc.dtype, dy1c.dtype, dy2c.dtype, dy3c.dtype, dy4c.dtype, dsumc.dtype, rstdc.dtype,
                _int_spec_tag(N), D, rpp, BLOCK_D, bool(has_dy2), bool(has_dy3), bool(has_dy4), fuse_dsum, nw,
            )
            _fast_triton_launch(_rmsnorm_bwd_multi_kernel, rb_key, (n_progs,), rb_args, rb_kw, xc.device)
        else:
            with torch.cuda.device(xc.device):
                _rmsnorm_bwd_multi_kernel[(n_progs,)](*rb_args, **rb_kw)
        if has_dsum and not fuse_dsum:
            acc_d = torch.float64 if torch.float64 in (dx.dtype, dsum.dtype, out_dt) else torch.float32
            dx_out = (dx.to(dtype=acc_d) + dsum.to(dtype=acc_d)).to(dtype=out_dt)
        else:
            dx_out = dx.to(dtype=out_dt) if dx.dtype != out_dt else dx
        return dx_out, dw_part.sum(dim=0).to(dtype=wc.dtype)
    if has_dsum:
        base_dt = x.dtype
        out_dt = torch.promote_types(base_dt, dsum.dtype)
        if dsum.dtype != base_dt or out_dt != base_dt:
            if out_dt in (torch.float32, torch.float64):
                x_prom = x.to(dtype=out_dt) if x.dtype != out_dt else x
                dsum_prom = dsum.to(dtype=out_dt) if dsum.dtype != out_dt else dsum
                dy1_p = dy1.to(dtype=out_dt) if (out_dt == torch.float64 and dy1.dtype != out_dt) else dy1
                dy2_p = (dy2.to(dtype=out_dt) if (out_dt == torch.float64 and dy2.dtype != out_dt) else dy2) if has_dy2 else dy1_p
                dy3_p = (dy3.to(dtype=out_dt) if (out_dt == torch.float64 and dy3.dtype != out_dt) else dy3) if has_dy3 else dy1_p
                dy4_p = (dy4.to(dtype=out_dt) if (out_dt == torch.float64 and dy4.dtype != out_dt) else dy4) if has_dy4 else dy1_p
                return _rmsnorm_bwd_multi_v1(
                    x_prom, weight, dy1_p, dy2_p, dy3_p, dy4_p, dsum_prom, rstd, has_dy2, has_dy3, has_dy4, True
                )
            dx_b, dw_b = _rmsnorm_bwd_multi_v1(x, weight, dy1, dy2, dy3, dy4, dy1, rstd, has_dy2, has_dy3, has_dy4, False)
            acc_dt = torch.float64 if torch.float64 in (dx_b.dtype, dsum.dtype) else torch.float32
            return (dx_b.to(dtype=acc_dt) + dsum.to(dtype=acc_dt)).to(dtype=out_dt), dw_b
    return _rmsnorm_bwd_multi_v1(x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum)


# =============================================================================
# 3. Differentiable Autograd Primitives (`L2` Pure Lossless + `Q1` NVFP4)
# =============================================================================


def _aten_asym_pool_w7_fake(y_3d: torch.Tensor, n_prefix: int, T: int, H: int, W: int, s: int) -> torch.Tensor:
    B, _L, D = y_3d.shape
    parts: list[torch.Tensor] = []
    if n_prefix > 0:
        parts.append(y_3d[:, :n_prefix, :])
    if T > 0:
        sp = y_3d[:, n_prefix:, :].reshape(B, T, H, W, D)
        parts.append(sp[:, :1].reshape(B, H * W, D))
        if T > 1:
            rest = sp[:, 1:].reshape(B * (T - 1), H, W, D).permute(0, 3, 1, 2)
            pooled = F.avg_pool2d(rest, kernel_size=s, stride=s, ceil_mode=True)
            parts.append(pooled.permute(0, 2, 3, 1).reshape(B, (T - 1) * pooled.shape[2] * pooled.shape[3], D))
    return torch.cat(parts, dim=1).reshape(-1, D) if parts else y_3d.reshape(0, D)


def _fake_w7_shared_qkv(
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
    ac_dt: torch.dtype | None,
    extra_ref: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_shape = x_in.shape
    prefix, D = orig_shape[:-1], int(orig_shape[-1])
    has_res = res_in is not None
    need_dh = bool(need_dx or (need_dres and has_res) or need_dnw)
    any_bwd = bool(need_dh or need_dwq or need_dwk or need_dwv)
    mm_dt = ac_dt if ac_dt in (torch.float16, torch.bfloat16) else torch.bfloat16
    x_dt_e = torch.bfloat16 if (ac_dt == torch.bfloat16 and x_in.dtype == torch.float16) else x_in.dtype
    r_dt_e = (
        torch.bfloat16
        if (has_res and res_in is not None and ac_dt == torch.bfloat16 and res_in.dtype == torch.float16)
        else (res_in.dtype if (has_res and res_in is not None) else x_dt_e)
    )
    sum_dt = torch.promote_types(x_dt_e, r_dt_e) if has_res else (ac_dt if (ac_dt is not None and x_in.dtype in (torch.float16, torch.bfloat16, torch.float32)) else x_in.dtype)
    y_dt = ac_dt if (ac_dt is not None and sum_dt in (torch.float16, torch.bfloat16, torch.float32)) else sum_dt
    oob = _find_oob_initialized_cuda_fake_m1(x_in, res_in, norm_w, wq, wk, wv, extra_ref)
    if oob is not None:
        return (
            _make_oob_fake_out_m1(oob, tuple(orig_shape) if has_res else (0,), sum_dt, bool(has_res and (need_dx or need_dres))),
            _make_oob_fake_out_m1(oob, tuple(orig_shape) if return_y else (0,), y_dt, bool(return_y and need_dh)),
            _make_oob_fake_out_m1(oob, (*prefix, int(wq.shape[0])), mm_dt, bool(need_dh or need_dwq)),
            _make_oob_fake_out_m1(oob, (*prefix, int(wk.shape[0])), mm_dt, bool(need_dh or need_dwk)),
            _make_oob_fake_out_m1(oob, (*prefix, int(wv.shape[0])), mm_dt, bool(need_dh or need_dwv)),
        )
    grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False), grad_ctx:
        xd = _prep_fake_grad_arg_m1(x_in, bool(need_dx))
        nwd = _prep_fake_grad_arg_m1(norm_w, bool(need_dnw))
        wqd = _prep_fake_grad_arg_m1(wq, bool(need_dwq))
        wkd = _prep_fake_grad_arg_m1(wk, bool(need_dwk))
        wvd = _prep_fake_grad_arg_m1(wv, bool(need_dwv))
        acc_dt = torch.float64 if any(t.dtype == torch.float64 for t in (xd, nwd, wqd, wkd, wvd)) or (has_res and res_in is not None and res_in.dtype == torch.float64) else torch.float32
        if has_res and res_in is not None:
            rd = _prep_fake_grad_arg_m1(res_in, bool(need_dres))
            x_eff = (xd.to(acc_dt) + rd.to(acc_dt)).to(dtype=sum_dt).clone()
            x_sum_out = x_eff
        else:
            x_eff = xd.to(dtype=sum_dt) if xd.dtype != sum_dt else xd
            x_sum_out = xd.new_empty((0,), dtype=sum_dt)
        xf = x_eff.to(acc_dt)
        yf = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps)) * nwd.to(acc_dt)
        y_out = yf.to(dtype=y_dt).clone() if return_y else xd.new_empty((0,), dtype=y_dt)
        y_2d = yf.reshape(-1, D)
        return (
            x_sum_out,
            y_out,
            F.linear(y_2d, wqd.to(acc_dt)).to(dtype=mm_dt).view(*prefix, int(wq.shape[0])),
            F.linear(y_2d, wkd.to(acc_dt)).to(dtype=mm_dt).view(*prefix, int(wk.shape[0])),
            F.linear(y_2d, wvd.to(acc_dt)).to(dtype=mm_dt).view(*prefix, int(wv.shape[0])),
        )


def _fake_w7_asym_qkv(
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
    ac_dt: torch.dtype | None,
    extra_ref: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, D = int(x_2d.shape[0]), int(x_2d.shape[1])
    s = max(1, int(stride))
    H_k, W_k = (int(H) + s - 1) // s, (int(W) + s - 1) // s
    L_kv = int(n_prefix) + (int(H) * int(W) if int(T) > 0 else 0) + max(0, int(T) - 1) * H_k * W_k
    M_kv = int(B) * L_kv
    has_res = res_2d is not None
    need_dh = bool(need_dx or (need_dres and has_res) or need_dnw)
    any_bwd = bool(need_dh or need_dwq or need_dwk or need_dwv)
    mm_dt = ac_dt if ac_dt in (torch.float16, torch.bfloat16) else torch.bfloat16
    x_dt_e = torch.bfloat16 if (ac_dt == torch.bfloat16 and x_2d.dtype == torch.float16) else x_2d.dtype
    r_dt_e = (
        torch.bfloat16
        if (has_res and res_2d is not None and ac_dt == torch.bfloat16 and res_2d.dtype == torch.float16)
        else (res_2d.dtype if (has_res and res_2d is not None) else x_dt_e)
    )
    sum_dt = torch.promote_types(x_dt_e, r_dt_e) if has_res else x_dt_e
    oob = _find_oob_initialized_cuda_fake_m1(x_2d, res_2d, norm_w, wq, wk, wv, extra_ref)
    if oob is not None:
        return (
            _make_oob_fake_out_m1(oob, (M, D) if has_res else (0,), sum_dt, bool(has_res and (need_dx or need_dres))),
            _make_oob_fake_out_m1(oob, (M, int(wq.shape[0])), mm_dt, bool(need_dh or need_dwq)),
            _make_oob_fake_out_m1(oob, (M_kv, int(wk.shape[0])), mm_dt, bool(need_dh or need_dwk)),
            _make_oob_fake_out_m1(oob, (M_kv, int(wv.shape[0])), mm_dt, bool(need_dh or need_dwv)),
        )
    grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False), grad_ctx:
        xd = _prep_fake_grad_arg_m1(x_2d, bool(need_dx))
        nwd = _prep_fake_grad_arg_m1(norm_w, bool(need_dnw))
        wqd = _prep_fake_grad_arg_m1(wq, bool(need_dwq))
        wkd = _prep_fake_grad_arg_m1(wk, bool(need_dwk))
        wvd = _prep_fake_grad_arg_m1(wv, bool(need_dwv))
        acc_dt = torch.float64 if any(t.dtype == torch.float64 for t in (xd, nwd, wqd, wkd, wvd)) or (has_res and res_2d is not None and res_2d.dtype == torch.float64) else torch.float32
        if has_res and res_2d is not None:
            rd = _prep_fake_grad_arg_m1(res_2d, bool(need_dres))
            x_eff = (xd.to(acc_dt) + rd.to(acc_dt)).to(dtype=sum_dt).clone()
            x_sum_out = x_eff
        else:
            x_eff = xd
            x_sum_out = xd.new_empty((0,), dtype=sum_dt)
        xf = x_eff.to(acc_dt)
        yf = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps)) * nwd.to(acc_dt)
        y_kv = _aten_asym_pool_w7_fake(yf.view(int(B), int(L), D), int(n_prefix), int(T), int(H), int(W), s)
        return (
            x_sum_out,
            F.linear(yf, wqd.to(acc_dt)).to(dtype=mm_dt),
            F.linear(y_kv, wkd.to(acc_dt)).to(dtype=mm_dt),
            F.linear(y_kv, wvd.to(acc_dt)).to(dtype=mm_dt),
        )


@_split_autograd_proxy_m1(lambda *a: _fake_w7_shared_qkv(*a[:15]))
class _Wave7AddRMSNormSharedQKVMXFP8Fn:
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
        ac_dt: torch.dtype | None,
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
            x_ac = (
                x_in.to(dtype=ac_dt)
                if (ac_dt == torch.bfloat16 and x_in.dtype == torch.float16)
                else ((_cast_cuda_autocast_fp(x_in, ac_dt) if ac_dt is not None else x_in) if not has_res else x_in)
            )
            x_2d = _contig16(x_ac.reshape(M, D))
            if has_res:
                assert res_in is not None
                r_ac = res_in.to(dtype=ac_dt) if (ac_dt == torch.bfloat16 and res_in.dtype == torch.float16) else res_in
                res_2d = _contig16(r_ac.reshape(M, D))
            else:
                res_2d = empty
            mm_out_dt = ac_dt if ac_dt in (torch.float16, torch.bfloat16) else torch.bfloat16
            x_sum_raw, y_out, rstd, h_row, sh_row, h_col_t, sh_col = _exec_rmsnorm_mxfp8_quant(
                x_2d, res_2d, norm_w, float(eps), has_res, bool(return_y), need_any_dw
            )
            if return_y and ac_dt is not None:
                y_out = _cast_cuda_autocast_fp(y_out, ac_dt)
            x_eff = x_sum_raw if has_res else x_2d
            wq_row, swq_row, wq_col_t, swq_col = _exec_mxfp8_quant_swizzled(wq, False, need_dh)
            wk_row, swk_row, wk_col_t, swk_col = _exec_mxfp8_quant_swizzled(wk, False, need_dh)
            wv_row, swv_row, wv_col_t, swv_col = _exec_mxfp8_quant_swizzled(wv, False, need_dh)

            q = _narrow_rows_owned(_mxfp8_scaled_mm(h_row, sh_row, wq_row.t(), swq_row, output_dtype=mm_out_dt), M)
            k = _narrow_rows_owned(_mxfp8_scaled_mm(h_row, sh_row, wk_row.t(), swk_row, output_dtype=mm_out_dt), M)
            v = _narrow_rows_owned(_mxfp8_scaled_mm(h_row, sh_row, wv_row.t(), swv_row, output_dtype=mm_out_dt), M)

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
            return (None,) * 15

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
                dh_terms.append(_contig16(grad_y_aux.reshape(M, -1)))

            if need_dh:
                has_gx = bool(has_res and grad_x_sum is not None and grad_x_sum.numel() > 0)
                gx_2d = grad_x_sum.reshape(M, x_eff.shape[1]) if has_gx else None
                if len(dh_terms) > 0:
                    dy1 = dh_terms[0]
                    dy2 = dh_terms[1] if len(dh_terms) > 1 else dy1
                    dy3 = dh_terms[2] if len(dh_terms) > 2 else dy1
                    dy4 = dh_terms[3] if len(dh_terms) > 3 else dy1
                    gx_arg = _contig16(gx_2d) if gx_2d is not None else dy1
                    dx_sum, dnw_raw = _exec_rmsnorm_bwd_multi(
                        x_eff, norm_w, dy1, dy2, dy3, dy4, gx_arg, rstd,
                        len(dh_terms) > 1, len(dh_terms) > 2, len(dh_terms) > 3, has_gx,
                    )
                else:
                    dx_sum = _contig16(gx_2d) if gx_2d is not None else torch.zeros_like(x_eff)
                    dnw_raw = torch.zeros_like(norm_w)

                if need_dx:
                    dx = (dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum).view(orig_shape)
                if need_dres and has_res:
                    dres = (dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum).view(orig_shape)
                if need_dnw:
                    dnw = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 9


@_split_autograd_proxy_m1(lambda *a: _fake_w7_asym_qkv(*a[:21]))
class _Wave7AddRMSNormAsymKVQKVMXFP8Fn:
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
        ac_dt: torch.dtype | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        has_res = res_2d is not None
        s = max(1, int(stride))
        H_k = (H + s - 1) // s
        W_k = (W + s - 1) // s
        L_kv = n_prefix + (H * W if T > 0 else 0) + max(0, T - 1) * H_k * W_k
        M_kv = B * L_kv
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_dw_kv = bool(need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_dwq or need_dw_kv)
        empty = x_2d.new_empty((0,))

        with torch.amp.autocast("cuda", enabled=False):
            x_w = (
                x_2d.to(dtype=ac_dt)
                if (ac_dt == torch.bfloat16 and x_2d.dtype == torch.float16)
                else ((_cast_cuda_autocast_fp(x_2d, ac_dt) if ac_dt is not None else x_2d) if not has_res else x_2d)
            )
            x_c = _contig16(x_w)
            r_c = (
                _contig16(res_2d.to(dtype=ac_dt) if (ac_dt == torch.bfloat16 and res_2d.dtype == torch.float16) else res_2d)
                if (has_res and res_2d is not None)
                else empty
            )
            mm_out_dt = ac_dt if ac_dt in (torch.float16, torch.bfloat16) else torch.bfloat16
            x_sum_raw, _, rstd, h_row, sh_row, h_col_t, sh_col = _exec_rmsnorm_mxfp8_quant(
                x_c, r_c, norm_w, float(eps), has_res, False, bool(need_dwq)
            )
            x_eff = x_sum_raw if has_res else x_c
            hkv_row, shkv_row, hkv_col_t, shkv_col = _asym_kv_pool_mxfp8_quant_v1(
                x_eff, rstd, norm_w, B, L, n_prefix, T, H, W, s, need_dw_kv
            )
            wq_row, swq_row, wq_col_t, swq_col = _exec_mxfp8_quant_swizzled(wq, False, need_dh)
            wk_row, swk_row, wk_col_t, swk_col = _exec_mxfp8_quant_swizzled(wk, False, need_dh)
            wv_row, swv_row, wv_col_t, swv_col = _exec_mxfp8_quant_swizzled(wv, False, need_dh)

            q = _narrow_rows_owned(_mxfp8_scaled_mm(h_row, sh_row, wq_row.t(), swq_row, output_dtype=mm_out_dt), M)
            k = _narrow_rows_owned(_mxfp8_scaled_mm(hkv_row, shkv_row, wk_row.t(), swk_row, output_dtype=mm_out_dt), M_kv)
            v = _narrow_rows_owned(_mxfp8_scaled_mm(hkv_row, shkv_row, wv_row.t(), swv_row, output_dtype=mm_out_dt), M_kv)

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
            return (None,) * 21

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
                has_gx = bool(has_res and grad_x_sum is not None and grad_x_sum.numel() > 0)
                if dh_q is not None or dh_kv_k is not None or dh_kv_v is not None:
                    dx_sum, dnw_raw = _exec_rmsnorm_bwd_asym_kv_dsum(
                        x_eff, norm_w, rstd,
                        dh_q if dh_q is not None else x_eff,
                        dh_kv_k if dh_kv_k is not None else x_eff,
                        dh_kv_v if dh_kv_v is not None else x_eff,
                        _contig16(grad_x_sum) if has_gx else x_eff,
                        dh_q is not None, dh_kv_k is not None, dh_kv_v is not None, has_gx,
                        B, L, n_prefix, T, H, W, s,
                    )
                else:
                    dx_sum = _contig16(grad_x_sum) if has_gx else torch.zeros_like(x_eff)
                    dnw_raw = torch.zeros_like(norm_w)

                if need_dx:
                    dx = dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum
                if need_dres and has_res:
                    dres = dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum
                if need_dnw:
                    dnw = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 15


@_split_autograd_proxy_m1(
    lambda x_in, res_in, norm_w, wq, wk, wv, ring, eps, return_y, _rht, _sr, _del, _hr, ndx, ndr, ndnw, ndwq, ndwk, ndwv, ac_dt: _fake_w7_shared_qkv(
        x_in, res_in, norm_w, wq, wk, wv, eps, return_y, ndx, ndr, ndnw, ndwq, ndwk, ndwv, ac_dt, ring
    )
)
class _Wave7AddRMSNormSharedQKVNVFP4Fn:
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
        ac_dt: torch.dtype | None,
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
        seed_wqkv_on_bwd = False

        with torch.amp.autocast("cuda", enabled=False):
            x_ac = (
                x_in.to(dtype=ac_dt)
                if (ac_dt == torch.bfloat16 and x_in.dtype == torch.float16)
                else ((_cast_cuda_autocast_fp(x_in, ac_dt) if ac_dt is not None else x_in) if not has_res else x_in)
            )
            x_2d = _contig16(x_ac.reshape(M, D))
            if has_res:
                assert res_in is not None
                r_ac = res_in.to(dtype=ac_dt) if (ac_dt == torch.bfloat16 and res_in.dtype == torch.float16) else res_in
                res_2d = _contig16(r_ac.reshape(M, D))
            else:
                res_2d = empty
            mm_out_dt = ac_dt if ac_dt in (torch.float16, torch.bfloat16) else torch.bfloat16

            if delayed:
                assert amax_ring is not None
                _exec_rotate_amax_ring(amax_ring, need_bwd)
            else:
                _w7_maybe_advance_gpu_seed(x_2d, use_bwd_sr, need_bwd)

            x_sum_raw, y_out, rstd, h_row, sh_row, h_col_t, sh_col, sh_g_row, sh_g_col = _exec_rmsnorm_nvfp4_quant(
                x_2d, res_2d, norm_w, float(eps),
                has_res, bool(return_y), bool(use_rht), True, need_any_dw,
                use_sr_col=_w6_fwd_col_sr(use_bwd_sr),
            )
            if return_y and ac_dt is not None:
                y_out = _cast_cuda_autocast_fp(y_out, ac_dt)
            x_eff = x_sum_raw if has_res else x_2d

            if delayed:
                assert amax_ring is not None
                can_pack_w = (
                    wq.shape == wk.shape == wv.shape
                    and wq.dtype == wk.dtype == wv.dtype
                    and (wq.shape[0] % 128 == 0)
                    and (wq.shape[1] % 64 == 0)
                    and not torch.compiler.is_compiling()
                )
                # #1615-B1-2c: record & replay `packed_w` per `_CheckpointFrame` so 2+ outstanding cold checkpoints
                # sharing `amax_ring` never flip saved tensor shapes (`[128,64]` -> `[128,192]`) on recompute!
                packed_w = (
                    _w6_ckpt_decision_record_or_replay(lambda: _is_ring_site_seeded(amax_ring, QKV_SITE_WQKV))
                    if can_pack_w
                    else False
                )
                if packed_w:
                    w_row_all, sw_row_all, wq_col_t, swq_col, swq_g = _exec_nvfp4_batched3_delayed(
                        wq, wk, wv, amax_ring, QKV_SITE_WQKV, float(headrooms[QKV_SITE_WQKV]),
                        0, bool(use_rht), False, True, 0, True, need_dh,
                        use_sr_col=_w6_fwd_col_sr(use_bwd_sr),
                    )
                    wq_row, wk_row, wv_row = w_row_all[0], w_row_all[1], w_row_all[2]
                    swq_row, swk_row, swv_row = sw_row_all[0], sw_row_all[1], sw_row_all[2]
                    swk_g = swv_g = swq_g
                    wk_col_t = swk_col = wv_col_t = swv_col = empty
                else:
                    wq_row, swq_row, wq_col_t, swq_col, swq_g = _exec_nvfp4_single_load_delayed(
                        wq, empty, amax_ring, QKV_SITE_WQ, float(headrooms[QKV_SITE_WQ]),
                        bool(use_rht), False, True, 0, True, need_dh, False,
                        use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                    )
                    wk_row, swk_row, wk_col_t, swk_col, swk_g = _exec_nvfp4_single_load_delayed(
                        wk, empty, amax_ring, QKV_SITE_WK, float(headrooms[QKV_SITE_WK]),
                        bool(use_rht), False, True, 0, True, need_dh, False,
                        use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                    )
                    wv_row, swv_row, wv_col_t, swv_col, swv_g = _exec_nvfp4_single_load_delayed(
                        wv, empty, amax_ring, QKV_SITE_WV, float(headrooms[QKV_SITE_WV]),
                        bool(use_rht), False, True, 0, True, need_dh, False,
                        use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                    )
                    if (
                        wq.shape == wk.shape == wv.shape
                        and (wq.shape[0] % 128 == 0)
                        and (wq.shape[1] % 64 == 0)
                        and not torch.compiler.is_compiling()
                        and not _w6_is_capturing(wq.device)
                    ):
                        # #1505-2 (b6a1e0c): defer WQKV packed-3 seeding to backward() so a Step-0
                        # `checkpoint` recompute takes the identical unpacked branch.
                        seed_wqkv_on_bwd = True
            else:
                wq_row, swq_row, wq_col_t, swq_col, swq_g = _exec_nvfp4_single_load_dual(
                    wq, empty, bool(use_rht), False, 0, True, need_dh,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                )
                wk_row, swk_row, wk_col_t, swk_col, swk_g = _exec_nvfp4_single_load_dual(
                    wk, empty, bool(use_rht), False, 0, True, need_dh,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                )
                wv_row, swv_row, wv_col_t, swv_col, swv_g = _exec_nvfp4_single_load_dual(
                    wv, empty, bool(use_rht), False, 0, True, need_dh,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                )

            q = _narrow_rows_owned(_nvfp4_scaled_mm_fast(h_row, sh_row, sh_g_row, wq_row.t(), swq_row, swq_g, output_dtype=mm_out_dt), M)
            k = _narrow_rows_owned(_nvfp4_scaled_mm_fast(h_row, sh_row, sh_g_row, wk_row.t(), swk_row, swk_g, output_dtype=mm_out_dt), M)
            v = _narrow_rows_owned(_nvfp4_scaled_mm_fast(h_row, sh_row, sh_g_row, wv_row.t(), swv_row, swv_g, output_dtype=mm_out_dt), M)
            del h_row, sh_row, wq_row, swq_row, wk_row, swk_row, wv_row, swv_row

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
            ring_bwd = _exec_snap_bwd_ring(amax_ring) if (delayed and amax_ring is not None) else empty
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
                ring_bwd,
            )
            ctx.seed_wqkv_on_bwd = bool(seed_wqkv_on_bwd)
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
            return (None,) * 20

        (
            x_eff, norm_w, rstd, h_col_t, sh_col, sh_g_col,
            wq_col_t, swq_col, swq_g, wk_col_t, swk_col, swk_g, wv_col_t, swv_col, swv_g,
            ring_bwd,
        ) = ctx.saved_tensors
        orig_shape, M, has_res, return_y, use_rht, use_bwd_sr, delayed, packed_w, headrooms, x_dt, res_dt, nw_dt, wq_dt, wk_dt, wv_dt = ctx.meta
        amax_ring = ring_bwd if delayed else None
        empty = _empty_sentinel(x_eff.device, x_eff.dtype) if _use_eager_fastpath(x_eff) else x_eff.new_empty((0,))

        dx = dres = dnw = dwq = dwk = dwv = None
        dh_terms: list[torch.Tensor] = []

        def _quant_dg(g_t: torch.Tensor, site: int, need_c: bool):
            gc = _contig16(g_t)
            if delayed:
                assert amax_ring is not None
                return _exec_nvfp4_single_load_bwd_snap(
                    gc, empty, amax_ring, site, float(headrooms[site]),
                    use_rht, use_bwd_sr, True, 0, need_dh, need_c, False,
                )
            return _exec_nvfp4_single_load_dual(gc, empty, use_rht, use_bwd_sr, 0, need_dh, need_c, auto_sr=True)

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
                dg_row, sdg_row, dg_col, sdg_col, sdg_g = _exec_nvfp4_batched3_bwd_snap(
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

                live_ring_bwd = _w6_resolve_live_ring_opt(amax_ring) if (delayed and amax_ring is not None) else None
                snap_meta = _get_pkt_plan_meta(amax_ring) if (amax_ring is not None) else None
                same_dqkv_rot_ep = True
                same_wqkv_rot_ep = True
                if live_ring_bwd is not None and _is_real_eager_tensor(live_ring_bwd):
                    lb_base, lb_off = _resolve_base_ring_and_offset(live_ring_bwd)
                    lb_bkey = _ring_key(lb_base)
                    snap_seps = snap_meta.get("site_rot_epochs") if isinstance(snap_meta, dict) else None
                    cur_dq_ep = int(_SITE_ROT_EPOCH.get((lb_bkey, lb_off + QKV_SITE_DQKV), 0))
                    same_dqkv_rot_ep = cur_dq_ep == int(
                        _SITE_SEEDED_ROT_EPOCH.get((lb_bkey, lb_off + QKV_SITE_DQKV), cur_dq_ep)
                    )
                    if isinstance(snap_seps, tuple) and QKV_SITE_DQKV < len(snap_seps):
                        same_dqkv_rot_ep = same_dqkv_rot_ep and (int(snap_seps[QKV_SITE_DQKV]) == cur_dq_ep)
                    cur_wq_ep = int(_SITE_ROT_EPOCH.get((lb_bkey, lb_off + QKV_SITE_WQKV), 0))
                    same_wqkv_rot_ep = cur_wq_ep == int(
                        _SITE_SEEDED_ROT_EPOCH.get((lb_bkey, lb_off + QKV_SITE_WQKV), cur_wq_ep)
                    )
                    if isinstance(snap_seps, tuple) and QKV_SITE_WQKV < len(snap_seps):
                        same_wqkv_rot_ep = same_wqkv_rot_ep and (int(snap_seps[QKV_SITE_WQKV]) == cur_wq_ep)
                if (
                    delayed
                    and live_ring_bwd is not None
                    and gq_2d is not None and gk_2d is not None and gv_2d is not None
                    and gq_2d.shape == gk_2d.shape == gv_2d.shape
                    and (gq_2d.shape[1] % 128 == 0)
                    and not torch.compiler.is_compiling()
                    and all(_is_ring_site_seeded(live_ring_bwd, s) for s in (QKV_SITE_DQ, QKV_SITE_DK, QKV_SITE_DV))
                    and not _w6_is_capturing(gq_2d.device)
                ):
                    with _preserve_vc_safe(live_ring_bwd):
                        dqkv_max5 = torch.maximum(
                            live_ring_bwd[QKV_SITE_DQ, :5],
                            torch.maximum(live_ring_bwd[QKV_SITE_DK, :5], live_ring_bwd[QKV_SITE_DV, :5]),
                        )
                        dqkv_max_s5 = torch.maximum(
                            live_ring_bwd[QKV_SITE_DQ, 5:6],
                            torch.maximum(live_ring_bwd[QKV_SITE_DK, 5:6], live_ring_bwd[QKV_SITE_DV, 5:6]),
                        )
                        if not _is_ring_site_seeded(live_ring_bwd, QKV_SITE_DQKV):
                            live_ring_bwd[QKV_SITE_DQKV, :5].copy_(dqkv_max5)
                            live_ring_bwd[QKV_SITE_DQKV, 5:6].copy_(dqkv_max_s5)
                            was_dqkv_seeded = False
                        else:
                            # #1883-4a & #1904-5: cold multi-forward shared-ring single-backward — merge sibling DQ/DK/DV peaks
                            # into `[:5]` ONLY while still in `QKV_SITE_DQKV`'s initial seeding rotation epoch (`same_dqkv_rot_ep`)!
                            was_dqkv_seeded = True
                            dqkv_peak = torch.maximum(dqkv_max5.max(dim=0, keepdim=True).values, dqkv_max_s5)
                            live_ring_bwd[QKV_SITE_DQKV, 5:6].copy_(
                                torch.maximum(live_ring_bwd[QKV_SITE_DQKV, 5:6], dqkv_peak)
                            )
                            if same_dqkv_rot_ep and amax_ring is not None and not _is_ring_site_seeded(amax_ring, QKV_SITE_DQKV):
                                live_ring_bwd[QKV_SITE_DQKV, :5].copy_(
                                    torch.maximum(live_ring_bwd[QKV_SITE_DQKV, :5], dqkv_peak.expand(5))
                                )
                    if not was_dqkv_seeded:
                        _mark_ring_site_seeded(live_ring_bwd, QKV_SITE_DQKV)
                if (
                    bool(getattr(ctx, "seed_wqkv_on_bwd", False))
                    and delayed and live_ring_bwd is not None
                    and not torch.compiler.is_compiling()
                    and all(_is_ring_site_seeded(live_ring_bwd, s) for s in (QKV_SITE_WQ, QKV_SITE_WK, QKV_SITE_WV))
                    and not _w6_is_capturing(live_ring_bwd.device)
                ):
                    with _preserve_vc_safe(live_ring_bwd):
                        wqkv_max5 = torch.maximum(
                            live_ring_bwd[QKV_SITE_WQ, :5],
                            torch.maximum(live_ring_bwd[QKV_SITE_WK, :5], live_ring_bwd[QKV_SITE_WV, :5]),
                        )
                        wqkv_max_s5 = torch.maximum(
                            live_ring_bwd[QKV_SITE_WQ, 5:6],
                            torch.maximum(live_ring_bwd[QKV_SITE_WK, 5:6], live_ring_bwd[QKV_SITE_WV, 5:6]),
                        )
                        if not _is_ring_site_seeded(live_ring_bwd, QKV_SITE_WQKV):
                            live_ring_bwd[QKV_SITE_WQKV, :5].copy_(wqkv_max5)
                            live_ring_bwd[QKV_SITE_WQKV, 5:6].copy_(wqkv_max_s5)
                            was_wqkv_seeded = False
                        else:
                            was_wqkv_seeded = True
                            wqkv_peak = torch.maximum(wqkv_max5.max(dim=0, keepdim=True).values, wqkv_max_s5)
                            live_ring_bwd[QKV_SITE_WQKV, 5:6].copy_(
                                torch.maximum(live_ring_bwd[QKV_SITE_WQKV, 5:6], wqkv_peak)
                            )
                            if same_wqkv_rot_ep and amax_ring is not None and not _is_ring_site_seeded(amax_ring, QKV_SITE_WQKV):
                                live_ring_bwd[QKV_SITE_WQKV, :5].copy_(
                                    torch.maximum(live_ring_bwd[QKV_SITE_WQKV, :5], wqkv_peak.expand(5))
                                )
                    if not was_wqkv_seeded:
                        _mark_ring_site_seeded(live_ring_bwd, QKV_SITE_WQKV)
            if need_dh and return_y and grad_y_aux is not None and grad_y_aux.numel() > 0:
                dh_terms.append(_contig16(grad_y_aux.reshape(M, -1)))

            if need_dh:
                has_gx = bool(has_res and grad_x_sum is not None and grad_x_sum.numel() > 0)
                gx_2d = grad_x_sum.reshape(M, x_eff.shape[1]) if has_gx else None
                if len(dh_terms) > 0:
                    dy1 = dh_terms[0]
                    dy2 = dh_terms[1] if len(dh_terms) > 1 else dy1
                    dy3 = dh_terms[2] if len(dh_terms) > 2 else dy1
                    dy4 = dh_terms[3] if len(dh_terms) > 3 else dy1
                    gx_arg = _contig16(gx_2d) if gx_2d is not None else dy1
                    dx_sum, dnw_raw = _exec_rmsnorm_bwd_multi(
                        x_eff, norm_w, dy1, dy2, dy3, dy4, gx_arg, rstd,
                        len(dh_terms) > 1, len(dh_terms) > 2, len(dh_terms) > 3, has_gx,
                    )
                else:
                    dx_sum = _contig16(gx_2d) if gx_2d is not None else torch.zeros_like(x_eff)
                    dnw_raw = torch.zeros_like(norm_w)

                if need_dx:
                    dx = (dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum).view(orig_shape)
                if need_dres and has_res:
                    dres = (dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum).view(orig_shape)
                if need_dnw:
                    dnw = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 14


@_split_autograd_proxy_m1(
    lambda x_2d, res_2d, norm_w, wq, wk, wv, ring, B, L, n_prefix, T, H, W, stride, eps, _rht, _sr, _del, _hr, ndx, ndr, ndnw, ndwq, ndwk, ndwv, ac_dt: _fake_w7_asym_qkv(
        x_2d, res_2d, norm_w, wq, wk, wv, B, L, n_prefix, T, H, W, stride, eps, ndx, ndr, ndnw, ndwq, ndwk, ndwv, ac_dt, ring
    )
)
class _Wave7AddRMSNormAsymQNVFP4KVMXFP8Fn:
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
        ac_dt: torch.dtype | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        has_res = res_2d is not None
        s = max(1, int(stride))
        H_k = (H + s - 1) // s
        W_k = (W + s - 1) // s
        L_kv = n_prefix + (H * W if T > 0 else 0) + max(0, T - 1) * H_k * W_k
        M_kv = B * L_kv
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_dw_kv = bool(need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_dwq or need_dw_kv)
        empty = x_2d.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            x_w = (
                x_2d.to(dtype=ac_dt)
                if (ac_dt == torch.bfloat16 and x_2d.dtype == torch.float16)
                else ((_cast_cuda_autocast_fp(x_2d, ac_dt) if ac_dt is not None else x_2d) if not has_res else x_2d)
            )
            x_c = _contig16(x_w)
            r_c = (
                _contig16(res_2d.to(dtype=ac_dt) if (ac_dt == torch.bfloat16 and res_2d.dtype == torch.float16) else res_2d)
                if (has_res and res_2d is not None)
                else empty
            )
            mm_out_dt = ac_dt if ac_dt in (torch.float16, torch.bfloat16) else torch.bfloat16
            if delayed:
                assert amax_ring is not None
                _exec_rotate_amax_ring(amax_ring, need_bwd)
            else:
                _w7_maybe_advance_gpu_seed(x_c, use_bwd_sr, need_bwd)

            # Full-res Q branch: Zero-Pass (Add+)RMSNorm + Q64 RHT NVFP4
            x_sum_raw, _, rstd, h_row, sh_row, h_col_t, sh_col, sh_g_row, sh_g_col = _exec_rmsnorm_nvfp4_quant(
                x_c, r_c, norm_w, float(eps),
                has_res, False, bool(use_rht), True, bool(need_dwq),
                use_sr_col=_w6_fwd_col_sr(use_bwd_sr),
            )
            x_eff = x_sum_raw if has_res else x_c

            # AsymKV branch: STRICTLY MXFP8 per gen8_s10_sub100ms_blueprint.md §5.1!
            hkv_row, shkv_row, hkv_col_t, shkv_col = _asym_kv_pool_mxfp8_quant_v1(
                x_eff, rstd, norm_w, B, L, n_prefix, T, H, W, s, need_dw_kv
            )

            if delayed:
                assert amax_ring is not None
                wq_row, swq_row, wq_col_t, swq_col, swq_g = _exec_nvfp4_single_load_delayed(
                    wq, empty, amax_ring, QKV_SITE_WQ, float(headrooms[QKV_SITE_WQ]),
                    bool(use_rht), False, True, 0, True, need_dh, False,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                )
            else:
                wq_row, swq_row, wq_col_t, swq_col, swq_g = _exec_nvfp4_single_load_dual(
                    wq, empty, bool(use_rht), False, 0, True, need_dh,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                )
            wk_row, swk_row, wk_col_t, swk_col = _exec_mxfp8_quant_swizzled(wk, False, need_dh)
            wv_row, swv_row, wv_col_t, swv_col = _exec_mxfp8_quant_swizzled(wv, False, need_dh)

            q = _narrow_rows_owned(_nvfp4_scaled_mm_fast(h_row, sh_row, sh_g_row, wq_row.t(), swq_row, swq_g, output_dtype=mm_out_dt), M)
            k = _narrow_rows_owned(_mxfp8_scaled_mm(hkv_row, shkv_row, wk_row.t(), swk_row, output_dtype=mm_out_dt), M_kv)
            v = _narrow_rows_owned(_mxfp8_scaled_mm(hkv_row, shkv_row, wv_row.t(), swv_row, output_dtype=mm_out_dt), M_kv)

        if not has_res:
            ctx.mark_non_differentiable(x_sum_raw)

        if need_bwd:
            ring_bwd = _exec_snap_bwd_ring(amax_ring) if (delayed and amax_ring is not None) else empty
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
                ring_bwd,
            )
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
            return (None,) * 26

        (
            x_eff, norm_w, rstd, h_col_t, sh_col, sh_g_col, hkv_col_t, shkv_col,
            wq_col_t, swq_col, swq_g, wk_col_t, swk_col, wv_col_t, swv_col,
            ring_bwd,
        ) = ctx.saved_tensors
        (
            M, M_kv, B, L, n_prefix, T, H, W, s, has_res,
            use_rht, use_bwd_sr, delayed, headrooms,
            x_dt, res_dt, nw_dt, wq_dt, wk_dt, wv_dt,
        ) = ctx.meta
        amax_ring = ring_bwd if delayed else None
        empty = x_eff.new_empty((0,))

        dx = dres = dnw = dwq = dwk = dwv = None
        dh_q = dh_kv_k = dh_kv_v = None

        with torch.amp.autocast("cuda", enabled=False):
            if grad_q is not None and (need_dh or need_dwq):
                dqc = _contig16(grad_q)
                if delayed:
                    assert amax_ring is not None
                    dq_r, sdq_r, dq_c, sdq_c, sdq_g = _exec_nvfp4_single_load_bwd_snap(
                        dqc, empty, amax_ring, QKV_SITE_DQ, float(headrooms[QKV_SITE_DQ]),
                        use_rht, use_bwd_sr, True, 0, need_dh, need_dwq, False,
                    )
                else:
                    dq_r, sdq_r, dq_c, sdq_c, sdq_g = _exec_nvfp4_single_load_dual(
                        dqc, empty, use_rht, use_bwd_sr, 0, need_dh, need_dwq, auto_sr=True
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
                has_gx = bool(has_res and grad_x_sum is not None and grad_x_sum.numel() > 0)
                if dh_q is not None or dh_kv_k is not None or dh_kv_v is not None:
                    dx_sum, dnw_raw = _exec_rmsnorm_bwd_asym_kv_dsum(
                        x_eff, norm_w, rstd,
                        dh_q if dh_q is not None else x_eff,
                        dh_kv_k if dh_kv_k is not None else x_eff,
                        dh_kv_v if dh_kv_v is not None else x_eff,
                        _contig16(grad_x_sum) if has_gx else x_eff,
                        dh_q is not None, dh_kv_k is not None, dh_kv_v is not None, has_gx,
                        B, L, n_prefix, T, H, W, s,
                    )
                else:
                    dx_sum = _contig16(grad_x_sum) if has_gx else torch.zeros_like(x_eff)
                    dnw_raw = torch.zeros_like(norm_w)
                if need_dx:
                    dx = dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum
                if need_dres and has_res:
                    dres = dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum
                if need_dnw:
                    dnw = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 20


def _fake_w7_bhld_out_proj(
    attn_bhld: torch.Tensor,
    wo: torch.Tensor,
    amax_ring: torch.Tensor | None,
    _rot: bool,
    _rht: bool,
    _sr: bool,
    _del: bool,
    _hr: tuple[float, ...],
    need_dx: bool,
    need_dw: bool,
    ac_dt: torch.dtype | None,
) -> torch.Tensor:
    B, H, L, D = [int(s) for s in attn_bhld.shape]
    N_out = int(wo.shape[0])
    mm_dt = ac_dt if ac_dt in (torch.float16, torch.bfloat16) else (attn_bhld.dtype if attn_bhld.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16)
    any_bwd = bool(need_dx or need_dw)
    oob = _find_oob_initialized_cuda_fake_m1(attn_bhld, wo, amax_ring)
    if oob is not None:
        return _make_oob_fake_out_m1(oob, (B, L, N_out), mm_dt, any_bwd)
    grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False), grad_ctx:
        ad = _prep_fake_grad_arg_m1(attn_bhld, bool(need_dx))
        wd = _prep_fake_grad_arg_m1(wo, bool(need_dw))
        acc_dt = torch.float64 if (ad.dtype == torch.float64 or wd.dtype == torch.float64) else torch.float32
        a_2d = ad.transpose(1, 2).reshape(B * L, H * D).to(acc_dt)
        return F.linear(a_2d, wd.to(acc_dt)).to(dtype=mm_dt).view(B, L, N_out)


@_split_autograd_proxy_m1(_fake_w7_bhld_out_proj)
class _Wave7BHLDOutProjNVFP4Fn:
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
        ac_dt: torch.dtype | None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        B, H, L, D = attn_bhld.shape
        M = B * L
        need_bwd = bool(need_dx or need_dw)
        empty = _empty_sentinel(attn_bhld.device, attn_bhld.dtype) if _use_eager_fastpath(attn_bhld) else attn_bhld.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            N_out = wo.shape[0]
            N_pad = _pad_up(N_out, 64)
            wo_eff = F.pad(wo, (0, 0, 0, N_pad - N_out)) if N_pad != N_out else wo
            a_in = _cast_cuda_autocast_fp(attn_bhld, ac_dt) if ac_dt is not None else attn_bhld
            if (not delayed) and rotate_ring:
                _w7_maybe_advance_gpu_seed(a_in, use_bwd_sr, need_bwd)
            if delayed:
                assert amax_ring is not None
                if rotate_ring:
                    _exec_rotate_amax_ring(amax_ring, need_bwd)
                a_r, sa_r, a_c, sa_c, sa_g = _exec_nvfp4_bhld_quant_delayed(
                    a_in, amax_ring, QKV_SITE_O_IN, float(headrooms[QKV_SITE_O_IN]),
                    bool(use_rht), True, bool(need_dw), False,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr),
                )
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_delayed(
                    wo_eff, empty, amax_ring, QKV_SITE_WO, float(headrooms[QKV_SITE_WO]),
                    bool(use_rht), False, True, 0, True, bool(need_dx), False,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                )
            else:
                # Exact 2-pass using a transient ring tensor (FakeTensor/fullgraph-safe, #1615-B1-2e)
                tmp_ring = torch.zeros(
                    (NVFP4_QKV_RING_NUM_SITES, NVFP4_RING_SLOTS), device=a_in.device, dtype=torch.int32
                )
                a_r, sa_r, a_c, sa_c, sa_g = _exec_nvfp4_bhld_quant_delayed(
                    a_in, tmp_ring, QKV_SITE_O_IN, float(headrooms[QKV_SITE_O_IN]),
                    bool(use_rht), True, bool(need_dw), True,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr),
                )
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_dual(
                    wo_eff, empty, bool(use_rht), False, 0, True, bool(need_dx),
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                )

            y = _narrow_2d_owned(_nvfp4_scaled_mm_fast(a_r, sa_r, sa_g, w_r.t(), sw_r, sw_g), M, N_out)
            del a_r, sa_r, w_r, sw_r
            y_blc = y.view(B, L, N_out)

        if need_bwd:
            ring_bwd = _exec_snap_bwd_ring(amax_ring) if (delayed and amax_ring is not None) else empty
            ctx.save_for_backward(
                a_c if need_dw else empty, sa_c if need_dw else empty, sa_g if need_dw else empty,
                w_c if need_dx else empty, sw_c if need_dx else empty, sw_g if need_dx else empty,
                ring_bwd,
            )
            ctx.meta = (B, H, L, D, N_out, bool(use_rht), bool(use_bwd_sr), delayed, headrooms, attn_bhld.dtype, wo.dtype)
        return y_blc

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if grad_out is None or not (need_dx or need_dw):
            return (None,) * 11

        a_c, sa_c, sa_g, w_c, sw_c, sw_g, ring_bwd = ctx.saved_tensors
        B, H, L, D, N_out, use_rht, use_bwd_sr, delayed, headrooms, x_dt, w_dt = ctx.meta
        amax_ring = ring_bwd if delayed else None
        M = B * L
        N_pad = _pad_up(N_out, 64)
        dy_2d = _contig16(grad_out.reshape(M, N_out))
        if N_pad != N_out:
            dy_2d = _contig16(F.pad(dy_2d, (0, N_pad - N_out)))
        empty = _empty_sentinel(dy_2d.device, dy_2d.dtype) if _use_eager_fastpath(dy_2d) else dy_2d.new_empty((0,))

        dx = dw = None
        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                dy_r, sdy_r, dy_c, sdy_c, sdy_g = _exec_nvfp4_single_load_bwd_snap(
                    dy_2d, empty, amax_ring, QKV_SITE_DO, float(headrooms[QKV_SITE_DO]),
                    use_rht, use_bwd_sr, True, 0, need_dx, need_dw, False,
                )
            else:
                dy_r, sdy_r, dy_c, sdy_c, sdy_g = _exec_nvfp4_single_load_dual(
                    dy_2d, empty, use_rht, use_bwd_sr, 0, need_dx, need_dw, auto_sr=True
                )

            if need_dw:
                dw_full = _nvfp4_wgrad_scaled_mm_fast(dy_c, sdy_c, sdy_g, a_c.t(), sa_c, sa_g, w_dt)
                dw = dw_full[:N_out].contiguous() if N_pad != N_out else dw_full
            if need_dx:
                dx_2d = _narrow_rows_owned(_nvfp4_scaled_mm_fast(dy_r, sdy_r, sdy_g, w_c.t(), sw_c, sw_g), M)
                if dx_2d.dtype != x_dt:
                    dx_2d = dx_2d.to(dtype=x_dt)
                dx = dx_2d.view(B, L, H, D).transpose(1, 2)

        return (dx, dw) + (None,) * 9


def _fake_w7_nvfp4_linear(
    x_in: torch.Tensor,
    w: torch.Tensor,
    amax_ring: torch.Tensor | None,
    _rot: bool,
    _rht: bool,
    _sr: bool,
    _del: bool,
    _hr: tuple[float, ...],
    need_dx: bool,
    need_dw: bool,
    ac_dt: torch.dtype | None,
) -> torch.Tensor:
    prefix, K = x_in.shape[:-1], int(x_in.shape[-1])
    N_out = int(w.shape[0])
    mm_dt = ac_dt if ac_dt in (torch.float16, torch.bfloat16) else (x_in.dtype if x_in.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16)
    any_bwd = bool(need_dx or need_dw)
    oob = _find_oob_initialized_cuda_fake_m1(x_in, w, amax_ring)
    if oob is not None:
        return _make_oob_fake_out_m1(oob, (*prefix, N_out), mm_dt, any_bwd)
    grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False), grad_ctx:
        xd = _prep_fake_grad_arg_m1(x_in, bool(need_dx))
        wd = _prep_fake_grad_arg_m1(w, bool(need_dw))
        acc_dt = torch.float64 if (xd.dtype == torch.float64 or wd.dtype == torch.float64) else torch.float32
        return F.linear(xd.reshape(-1, K).to(acc_dt), wd.to(acc_dt)).to(dtype=mm_dt).view(*prefix, N_out)


@_split_autograd_proxy_m1(_fake_w7_nvfp4_linear)
class _Wave7NVFP4LinearFn:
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
        ac_dt: torch.dtype | None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        orig_shape = x_in.shape
        K = orig_shape[-1]
        M = x_in.numel() // K
        need_bwd = bool(need_dx or need_dw)
        empty = _empty_sentinel(x_in.device, x_in.dtype) if _use_eager_fastpath(x_in) else x_in.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            N_out = w.shape[0]
            N_pad = _pad_up(N_out, 64)
            w_eff = F.pad(w, (0, 0, 0, N_pad - N_out)) if N_pad != N_out else w
            x_ac = _cast_cuda_autocast_fp(x_in, ac_dt) if ac_dt is not None else x_in
            x_2d = _contig16(x_ac.reshape(M, K))
            if (not delayed) and rotate_ring:
                _w7_maybe_advance_gpu_seed(x_2d, use_bwd_sr, need_bwd)
            if delayed:
                assert amax_ring is not None
                if rotate_ring:
                    _exec_rotate_amax_ring(amax_ring, need_bwd)
                x_r, sx_r, x_c, sx_c, sx_g = _exec_nvfp4_single_load_delayed(
                    x_2d, empty, amax_ring, QKV_SITE_O_IN, float(headrooms[QKV_SITE_O_IN]),
                    bool(use_rht), False, True, 0, True, bool(need_dw), False,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr),
                )
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_delayed(
                    w_eff, empty, amax_ring, QKV_SITE_WO, float(headrooms[QKV_SITE_WO]),
                    bool(use_rht), False, True, 0, True, bool(need_dx), False,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                )
            else:
                x_r, sx_r, x_c, sx_c, sx_g = _exec_nvfp4_single_load_dual(x_2d, empty, bool(use_rht), False, 0, True, bool(need_dw), use_sr_col=_w6_fwd_col_sr(use_bwd_sr))
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_dual(w_eff, empty, bool(use_rht), False, 0, True, bool(need_dx), use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True)

            y = _narrow_2d_owned(_nvfp4_scaled_mm_fast(x_r, sx_r, sx_g, w_r.t(), sw_r, sw_g), M, N_out)
            del x_r, sx_r, w_r, sw_r
            y_v = y.view(*orig_shape[:-1], N_out)

        if need_bwd:
            ring_bwd = _exec_snap_bwd_ring(amax_ring) if (delayed and amax_ring is not None) else empty
            ctx.save_for_backward(
                x_c if need_dw else empty, sx_c if need_dw else empty, sx_g if need_dw else empty,
                w_c if need_dx else empty, sw_c if need_dx else empty, sw_g if need_dx else empty,
                ring_bwd,
            )
            ctx.meta = (orig_shape, M, N_out, bool(use_rht), bool(use_bwd_sr), delayed, headrooms, x_in.dtype, w.dtype)
        return y_v

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if grad_out is None or not (need_dx or need_dw):
            return (None,) * 11

        x_c, sx_c, sx_g, w_c, sw_c, sw_g, ring_bwd = ctx.saved_tensors
        orig_shape, M, N_out, use_rht, use_bwd_sr, delayed, headrooms, x_dt, w_dt = ctx.meta
        amax_ring = ring_bwd if delayed else None
        N_pad = _pad_up(N_out, 64)
        dy = _contig16(grad_out.reshape(M, N_out))
        if N_pad != N_out:
            dy = _contig16(F.pad(dy, (0, N_pad - N_out)))
        empty = _empty_sentinel(dy.device, dy.dtype) if _use_eager_fastpath(dy) else dy.new_empty((0,))

        dx = dw = None
        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                dy_r, sdy_r, dy_c, sdy_c, sdy_g = _exec_nvfp4_single_load_bwd_snap(
                    dy, empty, amax_ring, QKV_SITE_DO, float(headrooms[QKV_SITE_DO]),
                    use_rht, use_bwd_sr, True, 0, need_dx, need_dw, False,
                )
            else:
                dy_r, sdy_r, dy_c, sdy_c, sdy_g = _exec_nvfp4_single_load_dual(
                    dy, empty, use_rht, use_bwd_sr, 0, need_dx, need_dw, auto_sr=True
                )

            if need_dw:
                dw_full = _nvfp4_wgrad_scaled_mm_fast(dy_c, sdy_c, sdy_g, x_c.t(), sx_c, sx_g, w_dt)
                dw = dw_full[:N_out].contiguous() if N_pad != N_out else dw_full
            if need_dx:
                dx_2d = _narrow_rows_owned(_nvfp4_scaled_mm_fast(dy_r, sdy_r, sdy_g, w_c.t(), sw_c, sw_g), M)
                if dx_2d.dtype != x_dt:
                    dx_2d = dx_2d.to(dtype=x_dt)
                dx = dx_2d.view(orig_shape)

        return (dx, dw) + (None,) * 9


def _fake_w7_hyena_outer_gate_wo(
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
    ac_dt: torch.dtype | None,
    extra_ref: Any = None,
) -> torch.Tensor:
    B, C = int(h_in.shape[0]), int(h_in.shape[1])
    N = h_in.numel() // (B * C)
    N_out = int(wo.shape[0])
    mm_dt = ac_dt if ac_dt in (torch.float16, torch.bfloat16) else torch.bfloat16
    any_bwd = bool(need_gate_bwd or need_dwo)
    oob = _find_oob_initialized_cuda_fake_m1(h_in, z_in, v_blh, shortcut, out_norm_w, wo, extra_ref)
    if oob is not None:
        return _make_oob_fake_out_m1(oob, (B, N, N_out), mm_dt, any_bwd)
    grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False), grad_ctx:
        hd = _prep_fake_grad_arg_m1(h_in, bool(need_gate_bwd))
        vd = _prep_fake_grad_arg_m1(v_blh, bool(need_gate_bwd))
        owd = _prep_fake_grad_arg_m1(out_norm_w, bool(need_gate_bwd))
        wod = _prep_fake_grad_arg_m1(wo, bool(need_dwo))
        acc_dt = torch.float64 if any(t.dtype == torch.float64 for t in (hd, vd, owd, wod)) else torch.float32
        hz = hd.to(acc_dt)
        if use_shortcut:
            zd = _prep_fake_grad_arg_m1(z_in, bool(need_gate_bwd))
            sd = _prep_fake_grad_arg_m1(shortcut, bool(need_gate_bwd))
            hz = hz + sd.to(acc_dt).view(1, C, *([1] * (hd.ndim - 2))) * zd.to(acc_dt)
        hz_blc = hz.reshape(B, C, N).transpose(1, 2)
        y = torch.sigmoid(vd.to(acc_dt)) * hz_blc
        yn = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + float(eps)) * owd.to(acc_dt)
        return F.linear(yn.reshape(B * N, C), wod.to(acc_dt)).to(dtype=mm_dt).view(B, N, N_out)


@_split_autograd_proxy_m1(lambda *a: _fake_w7_hyena_outer_gate_wo(*a[:11]))
class _Wave7HyenaOuterGateWoMXFP8Fn:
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
        ac_dt: torch.dtype | None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        B, C = h_in.shape[0], h_in.shape[1]
        spatial_shape = tuple(h_in.shape[2:])
        N = h_in.numel() // (B * C)
        M = B * N
        need_bwd = bool(need_gate_bwd or need_dwo)
        empty = h_in.new_empty((0,))

        with torch.amp.autocast("cuda", enabled=False):
            h_c = _cast_cuda_autocast_fp(h_in, ac_dt) if ac_dt is not None else h_in
            z_c = (_cast_cuda_autocast_fp(z_in, ac_dt) if ac_dt is not None else z_in) if use_shortcut else z_in
            v_c = _cast_cuda_autocast_fp(v_blh, ac_dt) if ac_dt is not None else v_blh
            rstd, y_r, sy_r, y_c, sy_c = _exec_hyena_outer_gate_mxfp8_quant(
                h_c, z_c, v_c, shortcut, out_norm_w, float(eps), bool(use_shortcut), bool(need_dwo)
            )
            w_r, sw_r, w_c, sw_c = _exec_mxfp8_quant_swizzled(wo, False, bool(need_gate_bwd))
            out_2d = _narrow_rows_owned(_mxfp8_scaled_mm(y_r, sy_r, w_r.t(), sw_r), M)
            out = out_2d.view(B, *spatial_shape, wo.shape[0])

        if need_bwd:
            ctx.save_for_backward(
                h_c if need_gate_bwd else empty,
                z_c if (need_gate_bwd and use_shortcut) else empty,
                v_c if need_gate_bwd else empty,
                shortcut if (need_gate_bwd and use_shortcut) else empty,
                out_norm_w if need_gate_bwd else empty,
                rstd if need_gate_bwd else empty,
                y_c if need_dwo else empty,
                sy_c if need_dwo else empty,
                w_c if need_gate_bwd else empty,
                sw_c if need_gate_bwd else empty,
            )
            ctx.meta = (
                B, C, N, M, spatial_shape, bool(use_shortcut),
                wo.dtype, h_in.dtype, z_in.dtype, v_blh.dtype, shortcut.dtype, out_norm_w.dtype,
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
            return (None,) * 11

        h_in, z_in, v_blh, shortcut, out_norm_w, rstd, y_c, sy_c, w_c, sw_c = ctx.saved_tensors
        B, C, N, M, spatial_shape, use_shortcut, wo_dt, h_dt, z_dt, v_dt, s_dt, ow_dt = ctx.meta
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
                if dy_blh.dtype != h_in.dtype:
                    dy_blh = dy_blh.to(dtype=h_in.dtype)
                z_arg = z_in if use_shortcut else h_in
                s_arg = shortcut if use_shortcut else out_norm_w
                dh_o, dz_o, dv_o, ds_o, dow_o = _hyena_outer_gate_bwd_op(
                    h_in, z_arg, v_blh, s_arg, out_norm_w, dy_blh, rstd, use_shortcut
                )
                if need_dh:
                    dh = dh_o.to(dtype=h_dt) if dh_o.dtype != h_dt else dh_o
                if need_dz and use_shortcut:
                    dz = dz_o.to(dtype=z_dt) if dz_o.dtype != z_dt else dz_o
                if need_dv:
                    dv = dv_o.to(dtype=v_dt) if dv_o.dtype != v_dt else dv_o
                if need_ds and use_shortcut:
                    ds = ds_o.to(dtype=s_dt) if ds_o.dtype != s_dt else ds_o
                if need_dow:
                    dow = dow_o.to(dtype=ow_dt) if dow_o.dtype != ow_dt else dow_o

        return (dh, dz, dv, ds, dow, dwo) + (None,) * 5


@_split_autograd_proxy_m1(
    lambda h_in, z_in, v_blh, shortcut, out_norm_w, wo, ring, _rot, eps, use_shortcut, _rht, _sr, _del, _hr, ngb, ndwo, ac_dt: _fake_w7_hyena_outer_gate_wo(
        h_in, z_in, v_blh, shortcut, out_norm_w, wo, eps, use_shortcut, ngb, ndwo, ac_dt, ring
    )
)
class _Wave7HyenaOuterGateWoNVFP4Fn:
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
        ac_dt: torch.dtype | None,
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
            N_out = wo.shape[0]
            N_pad = _pad_up(N_out, 64)
            wo_eff = F.pad(wo, (0, 0, 0, N_pad - N_out)) if N_pad != N_out else wo
            h_c = _cast_cuda_autocast_fp(h_in, ac_dt) if ac_dt is not None else h_in
            z_c = (_cast_cuda_autocast_fp(z_in, ac_dt) if ac_dt is not None else z_in) if use_shortcut else z_in
            v_c = _cast_cuda_autocast_fp(v_blh, ac_dt) if ac_dt is not None else v_blh
            if delayed and rotate_ring:
                assert amax_ring is not None
                _exec_rotate_amax_ring(amax_ring, need_bwd)
            elif rotate_ring:
                _w7_maybe_advance_gpu_seed(h_c, use_bwd_sr, need_bwd)

            rstd, y_r, sy_r, y_c, sy_c, sy_gr, sy_gc = _exec_hyena_outer_gate_nvfp4_quant(
                h_c, z_c, v_c, shortcut, out_norm_w, float(eps),
                bool(use_shortcut), bool(use_rht), True, bool(need_dwo),
                use_sr_col=_w6_fwd_col_sr(use_bwd_sr),
            )
            if delayed:
                assert amax_ring is not None
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_delayed(
                    wo_eff, empty, amax_ring, QKV_SITE_WO, float(headrooms[QKV_SITE_WO]),
                    bool(use_rht), False, True, 0, True, bool(need_gate_bwd), False,
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                )
            else:
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_dual(
                    wo_eff, empty, bool(use_rht), False, 0, True, bool(need_gate_bwd),
                    use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                )

            out_2d = _narrow_2d_owned(_nvfp4_scaled_mm_fast(y_r, sy_r, sy_gr, w_r.t(), sw_r, sw_g), M, N_out)
            del y_r, sy_r, w_r, sw_r
            out = out_2d.view(B, *spatial_shape, N_out)

        if need_bwd:
            ring_bwd = _exec_snap_bwd_ring(amax_ring) if (delayed and amax_ring is not None) else empty
            ctx.save_for_backward(
                h_c if need_gate_bwd else empty,
                z_c if (need_gate_bwd and use_shortcut) else empty,
                v_c if need_gate_bwd else empty,
                shortcut if (need_gate_bwd and use_shortcut) else empty,
                out_norm_w if need_gate_bwd else empty,
                rstd if need_gate_bwd else empty,
                y_c if need_dwo else empty, sy_c if need_dwo else empty, sy_gc if need_dwo else empty,
                w_c if need_gate_bwd else empty, sw_c if need_gate_bwd else empty, sw_g if need_gate_bwd else empty,
                ring_bwd,
            )
            ctx.meta = (
                B, C, N, M, N_out, spatial_shape, bool(use_shortcut),
                bool(use_rht), bool(use_bwd_sr), delayed, headrooms,
                wo.dtype, h_in.dtype, z_in.dtype, v_blh.dtype, shortcut.dtype, out_norm_w.dtype,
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
            return (None,) * 17

        h_in, z_in, v_blh, shortcut, out_norm_w, rstd, y_c, sy_c, sy_gc, w_c, sw_c, sw_g, ring_bwd = ctx.saved_tensors
        B, C, N, M, N_out, spatial_shape, use_shortcut, use_rht, use_bwd_sr, delayed, headrooms, wo_dt, h_dt, z_dt, v_dt, s_dt, ow_dt = ctx.meta
        amax_ring = ring_bwd if delayed else None
        N_pad = _pad_up(N_out, 64)
        dout_2d = _contig16(grad_out.reshape(M, N_out))
        if N_pad != N_out:
            dout_2d = _contig16(F.pad(dout_2d, (0, N_pad - N_out)))
        empty = dout_2d.new_empty((0,))

        dh = dz = dv = ds = dow = dwo = None
        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                do_r, sdo_r, do_c, sdo_c, sdo_g = _exec_nvfp4_single_load_bwd_snap(
                    dout_2d, empty, amax_ring, QKV_SITE_DO, float(headrooms[QKV_SITE_DO]),
                    use_rht, use_bwd_sr, True, 0, need_gate, need_dwo, False,
                )
            else:
                do_r, sdo_r, do_c, sdo_c, sdo_g = _exec_nvfp4_single_load_dual(
                    dout_2d, empty, use_rht, use_bwd_sr, 0, need_gate, need_dwo, auto_sr=True
                )

            if need_dwo:
                dwo_full = _nvfp4_wgrad_scaled_mm_fast(do_c, sdo_c, sdo_g, y_c.t(), sy_c, sy_gc, wo_dt)
                dwo = dwo_full[:N_out].contiguous() if N_pad != N_out else dwo_full
            if need_gate:
                dy_2d = _nvfp4_scaled_mm_fast(do_r, sdo_r, sdo_g, w_c.t(), sw_c, sw_g)
                if dy_2d.shape[0] != M:
                    dy_2d = dy_2d.narrow(0, 0, M)
                dy_blh = dy_2d.view(B, *spatial_shape, C)
                if dy_blh.dtype != h_in.dtype:
                    dy_blh = dy_blh.to(dtype=h_in.dtype)
                z_arg = z_in if use_shortcut else h_in
                s_arg = shortcut if use_shortcut else out_norm_w
                dh_o, dz_o, dv_o, ds_o, dow_o = _hyena_outer_gate_bwd_op(
                    h_in, z_arg, v_blh, s_arg, out_norm_w, dy_blh, rstd, use_shortcut
                )
                if need_dh:
                    dh = dh_o.to(dtype=h_dt) if dh_o.dtype != h_dt else dh_o
                if need_dz and use_shortcut:
                    dz = dz_o.to(dtype=z_dt) if dz_o.dtype != z_dt else dz_o
                if need_dv:
                    dv = dv_o.to(dtype=v_dt) if dv_o.dtype != v_dt else dv_o
                if need_ds and use_shortcut:
                    ds = ds_o.to(dtype=s_dt) if ds_o.dtype != s_dt else ds_o
                if need_dow:
                    dow = dow_o.to(dtype=ow_dt) if dow_o.dtype != ow_dt else dow_o

        return (dh, dz, dv, ds, dow, dwo) + (None,) * 11


def _fake_w7_gdn2_core_wo(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, wo = args[:10]
    cos, sin, init_arg, has_init = args[10], args[11], args[12], bool(args[13])
    rms_norm_eps = float(args[19])
    ring = args[21]
    need_core_bwd, need_dwo = bool(args[27]), bool(args[28])
    B, L, H, D = [int(s) for s in q_all.shape]
    N_out = int(wo.shape[0])
    target_dt = _resolve_cuda_compute_dtype(q_all)
    out_dt = target_dt if target_dt in (torch.bfloat16, torch.float16) else (q_all.dtype if q_all.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16)
    any_bwd = bool(need_core_bwd or need_dwo)
    oob = _find_oob_initialized_cuda_fake_m1(q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, wo, cos, sin, init_arg, ring)
    if oob is not None:
        return (
            _make_oob_fake_out_m1(oob, (B, L, N_out), out_dt, any_bwd),
            _make_oob_fake_out_m1(oob, (B, H, D, D), torch.float32, bool(need_core_bwd)),
        )
    grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False), grad_ctx:
        qd = _prep_fake_grad_arg_m1(q_all, need_core_bwd)
        kd = _prep_fake_grad_arg_m1(k_all, need_core_bwd)
        vd = _prep_fake_grad_arg_m1(v_all, need_core_bwd)
        spid = _prep_fake_grad_arg_m1(sqrt_pi, need_core_bwd)
        ad = _prep_fake_grad_arg_m1(a_t, need_core_bwd)
        sbd = _prep_fake_grad_arg_m1(sb_t, need_core_bwd)
        wtd = _prep_fake_grad_arg_m1(w_t, need_core_bwd)
        owd = _prep_fake_grad_arg_m1(o_norm_w, need_core_bwd)
        dsd = _prep_fake_grad_arg_m1(d_skip, need_core_bwd)
        wod = _prep_fake_grad_arg_m1(wo, need_dwo)
        anchor = 0.0 * (
            qd.float().sum()
            + kd.float().sum()
            + spid.float().sum()
            + ad.float().sum()
            + sbd.float().sum()
            + wtd.float().sum()
            + (_prep_fake_grad_arg_m1(init_arg, need_core_bwd).float().sum() if has_init else 0.0)
        )
        vf = vd.float() * dsd.float().view(1, 1, H, 1) + anchor
        o_4d = vf * torch.rsqrt(vf.square().mean(dim=-1, keepdim=True) + rms_norm_eps) * owd.float()
        out = F.linear(o_4d.reshape(B * L, H * D), wod.float()).to(dtype=out_dt).view(B, L, N_out)
        s_base = _prep_fake_grad_arg_m1(init_arg, need_core_bwd).float().clone() if has_init else qd.new_zeros((B, H, D, D), dtype=torch.float32)
        return out, s_base + anchor


@_split_autograd_proxy_m1(_fake_w7_gdn2_core_wo)
class _Wave7GDN2CoreWoFusedFn:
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
        inner_ok = lambda t: (
            (not t.is_neg())
            and (not t.is_conj())
            and t.stride(3) == 1
            and t.stride(2) == D
            and ((not t.is_cuda) or (not _is_real_eager_tensor(t)) or (t.data_ptr() & 15) == 0)
        )
        qc = (q_all.to(dtype=gemm_dtype) if q_all.dtype != gemm_dtype else q_all)
        kc = (k_all.to(dtype=gemm_dtype) if k_all.dtype != gemm_dtype else k_all)
        vc = (v_all.to(dtype=gemm_dtype) if v_all.dtype != gemm_dtype else v_all)
        qc = qc if inner_ok(qc) else _contig16(qc)
        kc = kc if inner_ok(kc) else _contig16(kc)
        vc = vc if inner_ok(vc) else _contig16(vc)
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

        with (torch.cuda.device(dev) if dev.type == "cuda" else __import__("contextlib").nullcontext()), torch.amp.autocast("cuda", enabled=False):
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
                elif rotate_ring:
                    _w7_maybe_advance_gpu_seed(o_mem, use_bwd_sr, bool(need_core_bwd or need_dwo))
                rstd_o, y_r, sy_r, y_c, sy_c, sy_gr, sy_gc = _exec_gdn2_out_norm_skip_nvfp4_quant(
                    o_mem, vc, o_pre, onw_f, ds_f, R, float(rms_norm_eps), bool(use_rht), True, bool(need_dwo), use_sr_col=_w6_fwd_col_sr(use_bwd_sr),
                )
                del o_mem, o_pre
                if delayed:
                    assert amax_ring is not None
                    w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_delayed(
                        wo, empty, amax_ring, QKV_SITE_WO, float(headrooms[QKV_SITE_WO]),
                        bool(use_rht), False, True, 0, True, bool(need_core_bwd), False,
                        use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
                    )
                else:
                    w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_dual(
                        wo, empty, bool(use_rht), False, 0, True, bool(need_core_bwd),
                        use_sr_col=_w6_fwd_col_sr(use_bwd_sr), is_weight=True,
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

            out_2d = _narrow_rows_owned(out_2d, M)
            out_blc = out_2d.view(B, L, wo.shape[0])

        if need_core_bwd or need_dwo:
            ring_bwd = _exec_snap_bwd_ring(amax_ring) if (delayed and amax_ring is not None) else empty
            ctx.save_for_backward(
                qc, kc, vc, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
                rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
                y_c if need_dwo else empty, sy_c if need_dwo else empty, sy_gc if need_dwo else empty,
                w_c if need_core_bwd else empty, sw_c if need_core_bwd else empty, sw_g if need_core_bwd else empty,
                ring_bwd,
            )
            ctx.meta = (
                B, L, H, D, M, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
                bool(use_nvfp4_wo), bool(use_rht), bool(use_bwd_sr), delayed, headrooms,
                wo.dtype, q_all.dtype, k_all.dtype, v_all.dtype,
                sqrt_pi.dtype, a_t.dtype, sb_t.dtype, w_t.dtype, o_norm_w.dtype, d_skip.dtype, init_arg.dtype,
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
            ring_bwd,
        ) = ctx.saved_tensors
        (
            B, L, H, D, M, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
            use_nvfp4_wo, use_rht, use_bwd_sr, delayed, headrooms,
            wo_dt, q_dt, k_dt, v_dt, spi_dt, a_dt, sb_dt, w_dt, onw_dt, ds_dt, init_dt,
        ) = ctx.meta
        amax_ring = ring_bwd if delayed else None

        dwo = None
        dy_4d = None
        with torch.amp.autocast("cuda", enabled=False):
            if grad_out is not None:
                dout_2d = _contig16(grad_out.reshape(M, grad_out.shape[-1]))
                empty = dout_2d.new_empty((0,))
                if use_nvfp4_wo:
                    if delayed:
                        assert amax_ring is not None
                        do_r, sdo_r, do_c, sdo_c, sdo_g = _exec_nvfp4_single_load_bwd_snap(
                            dout_2d, empty, amax_ring, QKV_SITE_DO, float(headrooms[QKV_SITE_DO]),
                            use_rht, use_bwd_sr, True, 0, need_core, need_dwo, False,
                        )
                    else:
                        do_r, sdo_r, do_c, sdo_c, sdo_g = _exec_nvfp4_single_load_dual(
                            dout_2d, empty, use_rht, use_bwd_sr, 0, need_core, need_dwo, auto_sr=True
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
                elif dy_4d.dtype != qc.dtype:
                    dy_4d = dy_4d.to(dtype=qc.dtype)
                has_dS = bool(grad_S_final is not None and grad_S_final.numel() > 0)
                dS_arg = grad_S_final.float().contiguous() if has_dS else torch.empty((1,), device=qc.device, dtype=torch.float32)
                dq, dk, dv, dspi, da, dsb, dw, donw, dds, dinit = _gdn2_core_bwd_impl(
                    dy_4d, dS_arg, has_dS,
                    qc, kc, vc, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
                    rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init, has_init,
                    R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
                )
                return (
                    dq.to(dtype=q_dt) if (ctx.needs_input_grad[0] and dq.dtype != q_dt) else (dq if ctx.needs_input_grad[0] else None),
                    dk.to(dtype=k_dt) if (ctx.needs_input_grad[1] and dk.dtype != k_dt) else (dk if ctx.needs_input_grad[1] else None),
                    dv.to(dtype=v_dt) if (ctx.needs_input_grad[2] and dv.dtype != v_dt) else (dv if ctx.needs_input_grad[2] else None),
                    (dspi.to(dtype=spi_dt) if dspi.dtype != spi_dt else dspi) if ctx.needs_input_grad[3] else None,
                    (da.to(dtype=a_dt) if da.dtype != a_dt else da) if ctx.needs_input_grad[4] else None,
                    (dsb.to(dtype=sb_dt) if dsb.dtype != sb_dt else dsb) if ctx.needs_input_grad[5] else None,
                    (dw.to(dtype=w_dt) if dw.dtype != w_dt else dw) if ctx.needs_input_grad[6] else None,
                    (donw.to(dtype=onw_dt) if donw.dtype != onw_dt else donw) if ctx.needs_input_grad[7] else None,
                    (dds.to(dtype=ds_dt) if dds.dtype != ds_dt else dds) if ctx.needs_input_grad[8] else None,
                    dwo,
                    None, None,
                    ((dinit.to(dtype=init_dt) if dinit.dtype != init_dt else dinit) if (has_init and ctx.needs_input_grad[12]) else None),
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
    eff_grad, ng_ids, ng_ptrs = _reentrant_ckpt_grad_state()
    need_dx = _ckpt_act_needs_grad(x, eff_grad, ng_ids, ng_ptrs)
    need_dres = _ckpt_act_needs_grad(residual, eff_grad, ng_ids, ng_ptrs) if residual is not None else False
    need_dnw = bool(eff_grad and norm_weight.requires_grad)
    need_dwq = bool(eff_grad and wq.requires_grad)
    need_dwk = bool(eff_grad and wk.requires_grad)
    need_dwv = bool(eff_grad and wv.requires_grad)
    ac_dt = torch.get_autocast_dtype("cuda") if (x.is_cuda and torch.is_autocast_enabled("cuda")) else None
    oob_fake = _has_oob_initialized_cuda_fake_m1(x, residual, norm_weight, wq, wk, wv)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        nwc = _contig16(norm_weight)
        wqc = _contig16(wq)
        wkc = _contig16(wk)
        wvc = _contig16(wv)
        x_sum, y_out, q, k, v = _Wave7AddRMSNormSharedQKVMXFP8Fn.apply(
            x, residual, nwc, wqc, wkc, wvc, float(eps), bool(return_y),
            need_dx,
            need_dres,
            need_dnw,
            need_dwq,
            need_dwk,
            need_dwv,
            ac_dt,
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
    use_packed_kv_fwd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`L2` Pure-Lossless `(Add+)RMSNorm1 + AsymKV-FA3D MXFP8` returning `(x_sum, q, k, v)`."""
    B, L, D = x.shape
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    s = max(1, int(stride))
    H_k, W_k = (H + s - 1) // s, (W + s - 1) // s
    L_kv = int(n_prefix_tokens) + (H * W if T > 0 else 0) + max(0, T - 1) * H_k * W_k
    eff_grad, ng_ids, ng_ptrs = _reentrant_ckpt_grad_state()
    need_dx = _ckpt_act_needs_grad(x, eff_grad, ng_ids, ng_ptrs)
    need_dres = _ckpt_act_needs_grad(residual, eff_grad, ng_ids, ng_ptrs) if residual is not None else False
    need_dnw = bool(eff_grad and norm_weight.requires_grad)
    need_dwq = bool(eff_grad and wq.requires_grad)
    need_dwk = bool(eff_grad and wk.requires_grad)
    need_dwv = bool(eff_grad and wv.requires_grad)
    ac_dt = torch.get_autocast_dtype("cuda") if (x.is_cuda and torch.is_autocast_enabled("cuda")) else None
    oob_fake = _has_oob_initialized_cuda_fake_m1(x, residual, norm_weight, wq, wk, wv)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        x_2d = _contig16(x.reshape(B * L, D))
        r_2d = _contig16(residual.reshape(B * L, D)) if residual is not None else None
        nwc = _contig16(norm_weight)
        wqc = _contig16(wq)
        wkc = _contig16(wk)
        wvc = _contig16(wv)
        x_sum_2d, q_2d, k_2d, v_2d = _Wave7AddRMSNormAsymKVQKVMXFP8Fn.apply(
            x_2d, r_2d, nwc, wqc, wkc, wvc, B, L, int(n_prefix_tokens), T, H, W, s, float(eps),
            need_dx,
            need_dres,
            need_dnw,
            need_dwq,
            need_dwk,
            need_dwv,
            ac_dt,
        )
        xs_o = x_sum_2d.view(B, L, D) if residual is not None else x
        q_o = q_2d.view(B, L, wqc.shape[0])
        k_o = k_2d.view(B, L_kv, wkc.shape[0])
        v_o = v_2d.view(B, L_kv, wvc.shape[0])
    if oob_fake:
        need_dh = bool(need_dx or (need_dres and residual is not None) or need_dnw)
        if residual is not None:
            xs_o = _finalize_oob_fake_out_m1(xs_o, bool(need_dx or need_dres))
        q_o = _finalize_oob_fake_out_m1(q_o, bool(need_dh or need_dwq))
        k_o = _finalize_oob_fake_out_m1(k_o, bool(need_dh or need_dwk))
        v_o = _finalize_oob_fake_out_m1(v_o, bool(need_dh or need_dwv))
    return xs_o, q_o, k_o, v_o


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
    hr = _validate_qkv_headrooms(headrooms)
    eff_grad, ng_ids, ng_ptrs = _reentrant_ckpt_grad_state()
    need_dx = _ckpt_act_needs_grad(x, eff_grad, ng_ids, ng_ptrs)
    need_dres = _ckpt_act_needs_grad(residual, eff_grad, ng_ids, ng_ptrs) if residual is not None else False
    need_dnw = bool(eff_grad and norm_weight.requires_grad)
    need_dwq = bool(eff_grad and wq.requires_grad)
    need_dwk = bool(eff_grad and wk.requires_grad)
    need_dwv = bool(eff_grad and wv.requires_grad)
    ac_dt = torch.get_autocast_dtype("cuda") if (x.is_cuda and torch.is_autocast_enabled("cuda")) else None
    oob_fake = _has_oob_initialized_cuda_fake_m1(x, residual, norm_weight, wq, wk, wv, amax_ring)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        nwc = _contig16(norm_weight)
        wqc = _contig16(wq)
        wkc = _contig16(wk)
        wvc = _contig16(wv)
        x_sum, y_out, q, k, v = _Wave7AddRMSNormSharedQKVNVFP4Fn.apply(
            x, residual, nwc, wqc, wkc, wvc, amax_ring, float(eps), bool(return_y),
            bool(use_rht), bool(use_bwd_sr), bool(use_delayed_amax and amax_ring is not None), hr,
            need_dx,
            need_dres,
            need_dnw,
            need_dwq,
            need_dwk,
            need_dwv,
            ac_dt,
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
    use_packed_kv_fwd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`Q1` §5.1 Hybrid `AsymKV-FA3D`: `wq` NVFP4 + `AsymKV` `wk/wv` STRICTLY MXFP8."""
    hr = _validate_qkv_headrooms(headrooms)
    B, L, D = x.shape
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    s = max(1, int(stride))
    H_k, W_k = (H + s - 1) // s, (W + s - 1) // s
    L_kv = int(n_prefix_tokens) + (H * W if T > 0 else 0) + max(0, T - 1) * H_k * W_k
    eff_grad, ng_ids, ng_ptrs = _reentrant_ckpt_grad_state()
    need_dx = _ckpt_act_needs_grad(x, eff_grad, ng_ids, ng_ptrs)
    need_dres = _ckpt_act_needs_grad(residual, eff_grad, ng_ids, ng_ptrs) if residual is not None else False
    need_dnw = bool(eff_grad and norm_weight.requires_grad)
    need_dwq = bool(eff_grad and wq.requires_grad)
    need_dwk = bool(eff_grad and wk.requires_grad)
    need_dwv = bool(eff_grad and wv.requires_grad)
    ac_dt = torch.get_autocast_dtype("cuda") if (x.is_cuda and torch.is_autocast_enabled("cuda")) else None
    oob_fake = _has_oob_initialized_cuda_fake_m1(x, residual, norm_weight, wq, wk, wv, amax_ring)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        x_2d = _contig16(x.reshape(B * L, D))
        r_2d = _contig16(residual.reshape(B * L, D)) if residual is not None else None
        nwc = _contig16(norm_weight)
        wqc = _contig16(wq)
        wkc = _contig16(wk)
        wvc = _contig16(wv)
        x_sum_2d, q_2d, k_2d, v_2d = _Wave7AddRMSNormAsymQNVFP4KVMXFP8Fn.apply(
            x_2d, r_2d, nwc, wqc, wkc, wvc, amax_ring,
            B, L, int(n_prefix_tokens), T, H, W, s, float(eps),
            bool(use_rht), bool(use_bwd_sr), bool(use_delayed_amax and amax_ring is not None),
            hr,
            need_dx,
            need_dres,
            need_dnw,
            need_dwq,
            need_dwk,
            need_dwv,
            ac_dt,
        )
        xs_o = x_sum_2d.view(B, L, D) if residual is not None else x
        q_o = q_2d.view(B, L, wqc.shape[0])
        k_o = k_2d.view(B, L_kv, wkc.shape[0])
        v_o = v_2d.view(B, L_kv, wvc.shape[0])
    if oob_fake:
        need_dh = bool(need_dx or (need_dres and residual is not None) or need_dnw)
        if residual is not None:
            xs_o = _finalize_oob_fake_out_m1(xs_o, bool(need_dx or need_dres))
        q_o = _finalize_oob_fake_out_m1(q_o, bool(need_dh or need_dwq))
        k_o = _finalize_oob_fake_out_m1(k_o, bool(need_dh or need_dwk))
        v_o = _finalize_oob_fake_out_m1(v_o, bool(need_dh or need_dwv))
    return xs_o, q_o, k_o, v_o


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
    hr = _validate_qkv_headrooms(headrooms)
    eff_grad, ng_ids, ng_ptrs = _reentrant_ckpt_grad_state()
    need_dx = _ckpt_act_needs_grad(attn_bhld, eff_grad, ng_ids, ng_ptrs)
    need_dwo = bool(eff_grad and wo.requires_grad)
    ac_dt = torch.get_autocast_dtype("cuda") if (attn_bhld.is_cuda and torch.is_autocast_enabled("cuda")) else None
    oob_fake = _has_oob_initialized_cuda_fake_m1(attn_bhld, wo, amax_ring)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        woc = _contig16(wo)
        return _Wave7BHLDOutProjNVFP4Fn.apply(
            attn_bhld, woc, amax_ring, bool(rotate_ring), bool(use_rht), bool(use_bwd_sr),
            bool(use_delayed_amax and amax_ring is not None),
            hr,
            need_dx,
            need_dwo,
            ac_dt,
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
    hr = _validate_qkv_headrooms(headrooms)
    eff_grad, ng_ids, ng_ptrs = _reentrant_ckpt_grad_state()
    need_dx = _ckpt_act_needs_grad(x, eff_grad, ng_ids, ng_ptrs)
    need_dw = bool(eff_grad and w.requires_grad)
    ac_dt = torch.get_autocast_dtype("cuda") if (x.is_cuda and torch.is_autocast_enabled("cuda")) else None
    oob_fake = _has_oob_initialized_cuda_fake_m1(x, w, amax_ring)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        wc = _contig16(w)
        return _Wave7NVFP4LinearFn.apply(
            x, wc, amax_ring, bool(rotate_ring), bool(use_rht), bool(use_bwd_sr),
            bool(use_delayed_amax and amax_ring is not None), hr,
            need_dx,
            need_dw,
            ac_dt,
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
    eff_grad, ng_ids, ng_ptrs = _reentrant_ckpt_grad_state()
    ac_dt = torch.get_autocast_dtype("cuda") if (h_in.is_cuda and torch.is_autocast_enabled("cuda")) else None
    need_dwo = bool(eff_grad and wo.requires_grad)
    need_gate = bool(
        eff_grad and (
            _ckpt_act_needs_grad(h_in, eff_grad, ng_ids, ng_ptrs)
            or (use_shortcut and _ckpt_act_needs_grad(z_in, eff_grad, ng_ids, ng_ptrs))
            or _ckpt_act_needs_grad(v_blh, eff_grad, ng_ids, ng_ptrs)
            or (use_shortcut and _ckpt_act_needs_grad(shortcut, eff_grad, ng_ids, ng_ptrs))
            or _ckpt_act_needs_grad(out_norm_w, eff_grad, ng_ids, ng_ptrs)
        )
    )
    oob_fake = _has_oob_initialized_cuda_fake_m1(h_in, z_in, v_blh, shortcut, out_norm_w, wo)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        woc = _contig16(wo)
        return _Wave7HyenaOuterGateWoMXFP8Fn.apply(
            h_in, z_in, v_blh, shortcut, out_norm_w, woc, float(eps), bool(use_shortcut),
            need_gate, need_dwo, ac_dt,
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
    hr = _validate_qkv_headrooms(headrooms)
    eff_grad, ng_ids, ng_ptrs = _reentrant_ckpt_grad_state()
    ac_dt = torch.get_autocast_dtype("cuda") if (h_in.is_cuda and torch.is_autocast_enabled("cuda")) else None
    need_dwo = bool(eff_grad and wo.requires_grad)
    need_gate = bool(
        eff_grad and (
            _ckpt_act_needs_grad(h_in, eff_grad, ng_ids, ng_ptrs)
            or (use_shortcut and _ckpt_act_needs_grad(z_in, eff_grad, ng_ids, ng_ptrs))
            or _ckpt_act_needs_grad(v_blh, eff_grad, ng_ids, ng_ptrs)
            or (use_shortcut and _ckpt_act_needs_grad(shortcut, eff_grad, ng_ids, ng_ptrs))
            or _ckpt_act_needs_grad(out_norm_w, eff_grad, ng_ids, ng_ptrs)
        )
    )
    oob_fake = _has_oob_initialized_cuda_fake_m1(h_in, z_in, v_blh, shortcut, out_norm_w, wo, amax_ring)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        woc = _contig16(wo)
        return _Wave7HyenaOuterGateWoNVFP4Fn.apply(
            h_in, z_in, v_blh, shortcut, out_norm_w, woc, amax_ring, bool(rotate_ring),
            float(eps), bool(use_shortcut), bool(use_rht), bool(use_bwd_sr),
            bool(use_delayed_amax and amax_ring is not None),
            hr,
            need_gate, need_dwo, ac_dt,
        )


def fused_add_cat_prefix(regs: torch.Tensor, x_tok: torch.Tensor, res_tok: torch.Tensor) -> torch.Tensor:
    """1-pass fused `cat([regs, x_tok + res_tok], dim=1)` (`H -> G/A` transition)."""
    oob = _find_oob_initialized_cuda_fake_m1(regs, x_tok, res_tok)
    if oob is not None:
        _validate_add_cat_prefix_inputs(regs, x_tok, res_tok)
        out_dt = _resolve_add_cat_dtype(regs, x_tok, res_tok)
        eff_grad, ng_ids, ng_ptrs = _reentrant_ckpt_grad_state()
        want_g = bool(
            eff_grad and (
                _ckpt_act_needs_grad(regs, eff_grad, ng_ids, ng_ptrs)
                or _ckpt_act_needs_grad(x_tok, eff_grad, ng_ids, ng_ptrs)
                or _ckpt_act_needs_grad(res_tok, eff_grad, ng_ids, ng_ptrs)
            )
        )
        return _make_oob_fake_out_m1(
            oob, (int(regs.shape[0]), int(regs.shape[1]) + int(x_tok.shape[1]), int(regs.shape[2])), out_dt, want_g
        )
    return _wave7_fused_add_cat_prefix_v1(regs, x_tok, res_tok)


# =============================================================================
# 5. Eligibility Guards, Composable Mixer/Block/Trunk Patchers & Clean Unpatch
# =============================================================================


def _can_use_wo_mxfp8(wo: nn.Module | None, x: torch.Tensor, M: int) -> bool:
    if not isinstance(wo, FP8Linear) or wo.bias is not None:
        return False
    # #1790-5b: require MXFP8 recipe (never silently quantize tensorwise/rowwise FP8Linear as MXFP8!)
    if getattr(getattr(wo, "fp8_cfg", None), "recipe", None) != "mxfp8":
        return False
    if "forward" in getattr(wo, "__dict__", {}) and not (
        isinstance(wo.__dict__["forward"], _W7Bound) and wo.__dict__["forward"].func is _w7_wo_forward
    ):
        return False
    if _w6_has_any_hooks(wo):
        return False
    if not wo._can_use_fp8(x, M):
        return False
    return (wo.in_features % 32 == 0) and (wo.out_features % 32 == 0)


def _w7_check_q1_cooldown_transition(blk: nn.Module) -> bool:
    """Return True iff explicit precision/cooldown flags allow Q1 NVFP4, auto-resetting `_wave7_qkv_amax_ring` on `False -> True` (`#1672-3c`, `#1790-4c`)."""
    if not bool(getattr(blk, "_wave7_q1_qkv_allowed", False)):
        return False
    qkv_on = (
        bool(getattr(blk, "nvfp4_qkv_active", True))
        and bool(getattr(blk, "fp8_enabled", True))
        and bool(getattr(blk, "fp8_active", True))
    )
    mlp = getattr(blk, "mlp", None)
    if qkv_on and mlp is not None:
        if hasattr(mlp, "nvfp4_active") and not bool(getattr(mlp, "nvfp4_active")):
            qkv_on = False
        elif hasattr(mlp, "_nvfp4_active") and not bool(getattr(mlp, "_nvfp4_active")):
            qkv_on = False
        elif hasattr(mlp, "_nvfp4_enabled") and not bool(getattr(mlp, "_nvfp4_enabled")):
            qkv_on = False
        elif hasattr(mlp, "fp8_enabled") and not bool(getattr(mlp, "fp8_enabled")):
            qkv_on = False
        elif hasattr(mlp, "fp8_active") and not bool(getattr(mlp, "fp8_active")):
            qkv_on = False
    mixer = getattr(blk, "mixer", None)
    if qkv_on and mixer is not None:
        for role in ("wq", "wk", "wv", "wo"):
            lin = getattr(mixer, role, None)
            if isinstance(lin, FP8Linear) and not (
                bool(getattr(lin, "fp8_enabled", True)) and bool(getattr(lin, "fp8_active", True))
            ):
                qkv_on = False
                break
    d = getattr(blk, "__dict__", None)
    if d is not None:
        prev = d.get("_wave7_prev_eff_q1_enabled")
        if prev is False and qkv_on:
            for attr in ("_wave7_qkv_amax_ring", "_wave7_salience_wq_amax_ring"):
                ring = getattr(blk, attr, None)
                if isinstance(ring, torch.Tensor):
                    reset_nvfp4_amax_ring(ring)
        d["_wave7_prev_eff_q1_enabled"] = qkv_on
    return qkv_on


def _can_use_q1_nvfp4_block(
    blk: nn.Module,
    x: torch.Tensor,
    M: int,
    *,
    require_qkv: bool = True,
) -> bool:
    """Strict §5.1 guard for `Q1` NVFP4 on `blocks[1..n_blocks-2]` (`block[0]` & `block[last]` ALWAYS False!)."""
    if not _w7_check_q1_cooldown_transition(blk):
        return False
    if not getattr(blk, "training", True):
        return False
    if not x.is_cuda or not _is_blackwell_cuda(x.device):
        return False
    min_m = int(getattr(blk, "_wave7_nvfp4_min_m", 10000))
    if M < min_m:
        return False
    if require_qkv:
        norm1 = getattr(blk, "norm1", None)
        if norm1 is None or "forward" in getattr(norm1, "__dict__", {}) or _w6_has_any_hooks(norm1):
            return False
    mixer = getattr(blk, "mixer", None)
    if mixer is None or _w6_has_any_hooks(mixer):
        return False
    roles = ("wq", "wk", "wv") if require_qkv else ("wo",)
    for role in roles:
        lin = getattr(mixer, role, None)
        if not isinstance(lin, FP8Linear) or lin.bias is not None or _w6_has_any_hooks(lin):
            return False
        if "forward" in getattr(lin, "__dict__", {}) and not (
            isinstance(lin.__dict__["forward"], _W7Bound) and lin.__dict__["forward"].func is _w7_wo_forward
        ):
            return False
        if not lin._can_use_fp8(x, M):
            return False
        if lin.in_features < 128 or lin.out_features < 128 or (lin.in_features % 64 != 0) or (lin.out_features % 64 != 0):
            return False
    return True


def _get_or_init_qkv_ring(mod: nn.Module, device: torch.device, attr: str = "_wave7_qkv_amax_ring") -> torch.Tensor:
    ring = getattr(mod, attr, None)
    if (
        not isinstance(ring, torch.Tensor)
        or ring.device != device
        or ((not torch.compiler.is_compiling()) and ring.is_inference() and not torch.is_inference_mode_enabled())
    ):
        ring = create_nvfp4_qkv_amax_ring(device)
        mod.register_buffer(attr, ring, persistent=False)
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

    eff_grad_hy = torch.is_grad_enabled() or _in_reentrant_ckpt_grad_fwd()
    if self.spatial_temporal_mode != "3d":
        assert self.temporal_kernel is not None
        kern_blh, coords = self.kernel_gen((1, H, W), conditioning=cond, use_triton=True)
        kern_hw = self.mask.apply_and_to_bhl(kern_blh, coords, use_triton=True).squeeze(2)
        kern_t = self.temporal_kernel(T, conditioning=cond, causal=self.causal_temporal, out_dtype=z.dtype)
        h_hw = _hyena_fftconv2d_v1_fwd_op(
            z, kern_hw, self.shortcut, H - 1, W - 1, self.save_fft_cache and eff_grad_hy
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
            z, kern_bhl, crop_t, crop_h, crop_w, chunk, self.save_fft_cache and eff_grad_hy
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
        and bool(getattr(parent_blk, "_wave7_use_rht", True))  # #1505-1: fused NVFP4 core is RHT-only (0 spills)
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
        and (not _has_oob_initialized_cuda_fake_m1(x_flat, q_flat, k_flat, v_flat))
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
    eff_grad_g, ng_ids_g, ng_ptrs_g = _reentrant_ckpt_grad_state()
    need_core_bwd = bool(
        eff_grad_g and (
            _ckpt_act_needs_grad(q_flat, eff_grad_g, ng_ids_g, ng_ptrs_g)
            or _ckpt_act_needs_grad(k_flat, eff_grad_g, ng_ids_g, ng_ptrs_g)
            or _ckpt_act_needs_grad(v_flat, eff_grad_g, ng_ids_g, ng_ptrs_g)
            or _ckpt_act_needs_grad(sqrt_pi, eff_grad_g, ng_ids_g, ng_ptrs_g)
            or _ckpt_act_needs_grad(a_t, eff_grad_g, ng_ids_g, ng_ptrs_g)
            or _ckpt_act_needs_grad(sb_t, eff_grad_g, ng_ids_g, ng_ptrs_g)
            or _ckpt_act_needs_grad(w_t, eff_grad_g, ng_ids_g, ng_ptrs_g)
            or self.o_norm_w.requires_grad
            or self.d_skip.requires_grad
            or (has_init and init_state is not None and _ckpt_act_needs_grad(init_state, eff_grad_g, ng_ids_g, ng_ptrs_g))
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
        need_core_bwd, bool(eff_grad_g and wo.weight.requires_grad),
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

    _nvfp4_qkv_active: bool = True
    _wave7_q1_qkv_allowed: bool = False
    _wave7_nvfp4_min_m: int = 10000
    _wave7_use_rht: bool = True
    _wave7_use_bwd_sr: bool = True
    _wave7_delayed_amax: bool = True
    _wave7_qkv_headrooms: tuple[float, ...] = DEFAULT_QKV_HEADROOMS
    _wave7_ring_rotated_this_step: bool = False

    def __setattr__(self, name: str, value: Any) -> None:
        if (
            name in _W6_DP_RING_ATTRS
            and isinstance(value, torch.Tensor)
            and (id(self) in _W7_DP_REPLICA_TO_ROOT)
            and not torch.compiler.is_compiling()
        ):
            value = _w6_clone_dp_ring_buf(value)
        super().__setattr__(name, value)

    @property
    def nvfp4_qkv_active(self) -> bool:
        d = getattr(self, "__dict__", None)
        return bool(d["_nvfp4_qkv_active"]) if (d is not None and "_nvfp4_qkv_active" in d) else bool(type(self)._nvfp4_qkv_active)

    @nvfp4_qkv_active.setter
    def nvfp4_qkv_active(self, val: bool) -> None:
        en = bool(val)
        d = getattr(self, "__dict__", None)
        was = bool(d["_nvfp4_qkv_active"]) if (d is not None and "_nvfp4_qkv_active" in d) else None
        if d is not None:
            d["_nvfp4_qkv_active"] = en
        if en and was is False:
            for attr in ("_wave7_qkv_amax_ring", "_wave7_salience_wq_amax_ring"):
                ring = getattr(self, attr, None)
                if isinstance(ring, torch.Tensor):
                    reset_nvfp4_amax_ring(ring)

    def _wave7_sync_replica_parent(self) -> None:
        """#1787-2 & #1792-4: re-link `self.mixer._wave7_parent_blk_ref` onto `self` (e.g. `DataParallel` block replica)."""
        mixer = getattr(self, "mixer", None)
        if mixer is not None and (
            hasattr(mixer, "_wave7_parent_blk_ref")
            or getattr(mixer, "_wave7_hyena_wo_patched", False)
            or getattr(mixer, "_wave7_gdn2_wo_patched", False)
            or getattr(mixer, "_wave7_yaad_wo_patched", False)
            or getattr(mixer, "_wave7_fa3d_wo_patched", False)
        ):
            pref = getattr(mixer, "_wave7_parent_blk_ref", None)
            if pref is None or pref() is not self:
                mixer._wave7_parent_blk_ref = _Wave7ParentRef(self)

    def _wave7_wants_topk_salience(
        self,
        thw: tuple[int, int, int] | None,
        n_prefix_tokens: int,
        attn_mask: torch.Tensor | None,
        salience_map: torch.Tensor | None,
    ) -> bool:
        """#1792-1: True iff caller `salience_map` triggers AsymKV-TopK on `'A'` (false on `T<=1` or `min(H,W)<min_hw`)."""
        if (
            self.kind != "A"
            or salience_map is None
            or not bool(getattr(self, "_fa_accepts_salience", False))
            or thw is None
            or int(thw[0]) <= 1
            or not bool(getattr(self.mixer, "asym_kv_pool", False))
            or int(getattr(self.mixer, "asym_kv_stride", 1)) <= 1
            or int(getattr(self.mixer, "asym_kv_topk_k", 0)) <= 0
            or min(int(thw[1]), int(thw[2])) < int(getattr(self.mixer, "asym_kv_min_hw", 24))
            or getattr(self.mixer, "wk", None) is None
            or getattr(self.mixer, "wv", None) is None
            or not hasattr(self.mixer, "build_asym_kv_topk")
        ):
            return False
        if attn_mask is not None:
            s = int(self.mixer.asym_kv_stride)
            H_k = (int(thw[1]) + s - 1) // s
            W_k = (int(thw[2]) + s - 1) // s
            k_eff = min(int(self.mixer.asym_kv_topk_k), int(thw[1]) * int(thw[2]))
            L_kv_expected = int(n_prefix_tokens) + int(thw[1]) * int(thw[2]) + (int(thw[0]) - 1) * (H_k * W_k + k_eff)
            if attn_mask.shape[-1] != L_kv_expected:
                return False
        return True

    def _wave7_run_fa_asym_topk(
        self,
        h_flat: torch.Tensor,
        x_sum_ref: torch.Tensor,
        *,
        B: int,
        L: int,
        thw: tuple[int, int, int],
        is_5d: bool,
        n_prefix_tokens: int,
        attn_mask: torch.Tensor | None,
        salience_map: torch.Tensor,
        v0_resid: torch.Tensor | None,
        v_resid_lambda: Any,
        return_kv: bool,
    ) -> Any:
        """#1792-1: Execute AsymKV-TopK (`salience_map != None`) cleanly across stock & lab FA3D subclasses."""
        M = B * L
        self._wave7_ring_rotated_this_step = False
        _w7_check_q1_cooldown_transition(self)
        x_kv, kv_cs, topk_idx = self.mixer.build_asym_kv_topk(
            h_flat,
            salience_map,
            B,
            thw,
            n_prefix_tokens,
            k_per_frame=self.mixer.asym_kv_topk_k,
            stride=self.mixer.asym_kv_stride,
            return_topk_idx=True,
        )
        eff_v0 = v0_resid
        if eff_v0 is not None and hasattr(self.mixer, "build_v0_asym_topk"):
            eff_v0 = self.mixer.build_v0_asym_topk(
                eff_v0,
                topk_idx,
                B,
                thw,
                n_prefix_tokens,
                stride=self.mixer.asym_kv_stride,
                mode=self.mixer.asym_kv_v0_resid_mode,
            )
        if _can_use_q1_nvfp4_block(self, x_sum_ref, M, require_qkv=True):
            use_delayed = bool(getattr(self, "_wave7_delayed_amax", True))
            q_ring = _get_or_init_qkv_ring(self, h_flat.device, "_wave7_salience_wq_amax_ring") if use_delayed else None
            q_flat = nvfp4_linear_wave7(
                h_flat,
                self.mixer.wq.weight,
                amax_ring=q_ring,
                rotate_ring=bool(use_delayed and q_ring is not None),
                use_rht=bool(self._wave7_use_rht),
                use_bwd_sr=bool(self._wave7_use_bwd_sr),
                use_delayed_amax=use_delayed,
                headrooms=self._wave7_qkv_headrooms,
            )
        else:
            q_flat = self.mixer.wq(h_flat)
        k_flat = self.mixer.wk(x_kv)
        v_flat = self.mixer.wv(x_kv)
        if getattr(self.mixer, "_s15_generic_patched", False):
            return self.mixer._forward_from_qkv(
                q_flat, k_flat, v_flat,
                B=B, L=L, thw=thw, is_5d=is_5d, is_causal=None, attn_mask=attn_mask,
                n_prefix_tokens=n_prefix_tokens, return_kv=return_kv,
                v0_resid=eff_v0, v_resid_lambda=v_resid_lambda, kv_cos_sin=kv_cs,
            )
        return FlashAttention3D._forward_from_qkv(
            self.mixer,
            q_flat, k_flat, v_flat,
            B=B, L=L, thw=thw, is_5d=is_5d, is_causal=None, attn_mask=attn_mask,
            n_prefix_tokens=n_prefix_tokens, return_kv=return_kv,
            v0_resid=eff_v0, v_resid_lambda=v_resid_lambda, kv_cos_sin=kv_cs,
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)  # type: ignore[misc]
        mixer = getattr(self, "mixer", None)
        if mixer is not None and (
            hasattr(mixer, "_wave7_parent_blk_ref")
            or getattr(mixer, "_wave7_hyena_wo_patched", False)
            or getattr(mixer, "_wave7_gdn2_wo_patched", False)
            or getattr(mixer, "_wave7_yaad_wo_patched", False)
            or getattr(mixer, "_wave7_fa3d_wo_patched", False)
        ):
            mixer._wave7_parent_blk_ref = _Wave7ParentRef(self)

    def _replicate_for_data_parallel(self) -> nn.Module:
        return _w7_replicate_for_dp(self)  # type: ignore[arg-type]

    def __copy__(self) -> nn.Module:
        return _w7_shallow_copy_mod(self)  # type: ignore[arg-type]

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
        if (
            "forward" in getattr(self.norm1, "__dict__", {})
            or _w6_has_any_hooks(self.norm1)
            or _w6_has_any_hooks(mixer)
        ):
            return False
        wq, wk, wv = mixer.wq, mixer.wk, mixer.wv
        if not (isinstance(wq, FP8Linear) and isinstance(wk, FP8Linear) and isinstance(wv, FP8Linear)):
            return False
        if wq.bias is not None or wk.bias is not None or wv.bias is not None:
            return False
        if wq.fp8_cfg.recipe != "mxfp8" or wk.fp8_cfg.recipe != "mxfp8" or wv.fp8_cfg.recipe != "mxfp8":
            return False
        if (
            "forward" in getattr(wq, "__dict__", {})
            or "forward" in getattr(wk, "__dict__", {})
            or "forward" in getattr(wv, "__dict__", {})
            or _w6_has_any_hooks(wq)
            or _w6_has_any_hooks(wk)
            or _w6_has_any_hooks(wv)
        ):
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
        pref = getattr(self.mixer, "_wave7_parent_blk_ref", None)
        if pref is not None and pref() is not self:
            self.mixer._wave7_parent_blk_ref = _Wave7ParentRef(self)
        M = x_base.numel() // x_base.shape[-1]
        self._wave7_ring_rotated_this_step = False
        # Track cooldown transitions even if a hook / M < min_m forces BF16 this step (#1672-3c)
        _w7_check_q1_cooldown_transition(self)
        qkv_hooked_or_custom = (
            "forward" in getattr(self.norm1, "__dict__", {})
            or _w6_has_any_hooks(self.norm1)
            or _w6_has_any_hooks(self.mixer)
            or any(
                "forward" in getattr(getattr(self.mixer, r, None), "__dict__", {})
                or _w6_has_any_hooks(getattr(self.mixer, r, None))
                for r in ("wq", "wk", "wv")
            )
        )
        if qkv_hooked_or_custom:
            if pending_res is not None:
                if "forward" in getattr(self.norm1, "__dict__", {}) or _w6_has_any_hooks(self.norm1):
                    x_sum = x_base + pending_res
                    h = self.norm1(x_sum)
                else:
                    x_sum, h = self.norm1.add_norm(x_base, pending_res)
            else:
                x_sum = x_base
                h = self.norm1(x_base)
            return x_sum, h, None, None, None, False  # type: ignore[return-value]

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
        if hasattr(mlp, "_w6_check_sublayer_fp8_transition"):
            mlp._w6_check_sublayer_fp8_transition()
        norm2_hooked = "forward" in getattr(self.norm2, "__dict__", {}) or _w6_has_any_hooks(self.norm2)
        mlp_hooked_or_custom = (
            norm2_hooked
            or "forward" in getattr(mlp, "__dict__", {})
            or _w6_has_any_hooks(mlp)
            or "forward" in getattr(getattr(mlp, "w1", None), "__dict__", {})
            or _w6_has_any_hooks(getattr(mlp, "w1", None))
            or "forward" in getattr(getattr(mlp, "w2", None), "__dict__", {})
            or _w6_has_any_hooks(getattr(mlp, "w2", None))
        )
        if mlp_hooked_or_custom:
            if norm2_hooked:
                x_sum = x_base + mix_delta
                h2 = self.norm2(x_sum)
            else:
                x_sum, h2 = self.norm2.add_norm(x_base, mix_delta)
            return x_sum, _drop_path(mlp(h2), dp, self.training)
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

    def _apply_norm2_mlp_pair(
        self,
        x_base: torch.Tensor,
        mix_delta: torch.Tensor,
        dp: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._wave7_apply_norm2_mlp_pair(x_base, mix_delta, dp)

    def _apply_norm2_mlp(
        self,
        x_base: torch.Tensor,
        mix_delta: torch.Tensor,
        dp: float,
    ) -> torch.Tensor:
        out_base, out_delta = self._apply_norm2_mlp_pair(x_base, mix_delta, dp)
        return out_base + out_delta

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
        self._wave7_sync_replica_parent()
        if self.kind == "H":
            raise ValueError("forward_flat_registers_pending is only valid for kind in ('G', 'Y', 'A')")
        B, L_cat, _ = x_cat.shape
        T, H, W = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
        R = int(n_prefix_tokens)
        dp = self.drop_path
        kv_out: tuple[torch.Tensor, torch.Tensor] | None = None

        g_occ_on = bool(self.kind == "G" and occ_logit is not None and getattr(self, "_gdn2_accepts_occ_freeze", False))
        g_qkv_accepts_occ = bool(
            getattr(self, "_gdn2_qkv_accepts_occ_freeze", False)
            or getattr(self.mixer, "_wave7_gdn2_wo_patched", False)
        )
        want_topk_sal = self._wave7_wants_topk_salience((T, H, W), R, None, salience_map)

        if want_topk_sal or (g_occ_on and not g_qkv_accepts_occ):
            if pending_res is not None:
                if "forward" in getattr(self.norm1, "__dict__", {}) or _w6_has_any_hooks(self.norm1):
                    x_sum = x_cat + pending_res
                    h_cat: torch.Tensor | None = self.norm1(x_sum)
                else:
                    x_sum, h_cat = self.norm1.add_norm(x_cat, pending_res)
            else:
                x_sum = x_cat
                h_cat = self.norm1(x_cat)
            q_flat = k_flat = v_flat = None
            used_asym = False
        else:
            need_h = self.kind in ("G", "Y")
            x_sum, h_cat, q_flat, k_flat, v_flat, used_asym = self._wave7_run_norm1_qkv(
                x_cat, pending_res, thw=(T, H, W), n_prefix_tokens=R, return_y=need_h, attn_mask=None
            )
        if self.kind == "G":
            g_occ_kw: dict[str, Any] = {"occ_logit": occ_logit} if g_occ_on else {}
            if q_flat is not None:
                assert h_cat is not None
                mix_raw = self.mixer._forward_from_qkv(
                    h_cat, q_flat, k_flat, v_flat, B=B, L=L_cat, thw=(T, H, W), is_5d=False, n_prefix_tokens=R,
                    **g_occ_kw,
                )
            else:
                assert h_cat is not None
                mix_raw = self.mixer(h_cat, grid_thw=(T, H, W), n_prefix_tokens=R, **g_occ_kw)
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
            if want_topk_sal:
                assert h_cat is not None and salience_map is not None
                fa_res = self._wave7_run_fa_asym_topk(
                    h_cat, x_sum, B=B, L=L_cat, thw=(T, H, W), is_5d=False, n_prefix_tokens=R,
                    attn_mask=None, salience_map=salience_map,
                    v0_resid=fa_kw_r.get("v0_resid"), v_resid_lambda=fa_kw_r.get("v_resid_lambda"),
                    return_kv=return_kv,
                )
                if return_kv:
                    mix_raw, kv_out = fa_res
                else:
                    mix_raw = fa_res
            elif q_flat is not None:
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
        out_base, out_delta = self._apply_norm2_mlp_pair(x_sum, mix_cat, dp)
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
        self._wave7_sync_replica_parent()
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
                g_occ_kw5: dict[str, Any] = (
                    {"occ_logit": occ_logit}
                    if (occ_logit is not None and getattr(self, "_gdn2_accepts_occ_freeze", False))
                    else {}
                )
                h_cat = self.norm1(x_cat)
                mix_raw = self.mixer(h_cat, grid_thw=(T, H, W), n_prefix_tokens=R, vis_gate=vis_gate, **g_occ_kw5)
                mix_cat = _drop_path(mix_raw, dp, self.training)
                out_base, out_delta = self._apply_norm2_mlp_pair(x_cat, mix_cat, dp)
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
                    occ_logit=occ_logit, salience_map=salience_map,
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
            out_base, out_delta = self._apply_norm2_mlp_pair(x_sum, mix_out, dp)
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
            g_occ_on5 = bool(occ_logit is not None and getattr(self, "_gdn2_accepts_occ_freeze", False))
            g_occ_kw_5d: dict[str, Any] = {"occ_logit": occ_logit} if g_occ_on5 else {}
            g_qkv_occ5 = bool(
                getattr(self, "_gdn2_qkv_accepts_occ_freeze", False)
                or getattr(self.mixer, "_wave7_gdn2_wo_patched", False)
            )
            if (self._gdn2_accepts_vis and vis_gate is not None) or (g_occ_on5 and not g_qkv_occ5):
                if pending_res is not None:
                    if "forward" in getattr(self.norm1, "__dict__", {}) or _w6_has_any_hooks(self.norm1):
                        x_sum_5d = x + pending_res
                        h_5d = self.norm1(x_sum_5d)
                    else:
                        x_sum_5d, h_5d = self.norm1.add_norm(x, pending_res)
                else:
                    x_sum_5d = x
                    h_5d = self.norm1(x)
                v_kw: dict[str, Any] = {"vis_gate": vis_gate} if (self._gdn2_accepts_vis and vis_gate is not None) else {}
                v_kw.update(g_occ_kw_5d)
                mix_raw = self.mixer(h_5d, **v_kw)
                x_sum = x_sum_5d
            else:
                x_sum_f, h_f, q_f, k_f, v_f, _ = self._wave7_run_norm1_qkv(
                    x_flat, r_flat, thw=(T, H, W), n_prefix_tokens=0, return_y=True, attn_mask=None
                )
                x_sum = x_sum_f.view(B, T, H, W, C)
                if q_f is not None:
                    assert h_f is not None
                    mix_raw = self.mixer._forward_from_qkv(
                        h_f, q_f, k_f, v_f, B=B, L=L, thw=(T, H, W), is_5d=True, n_prefix_tokens=0,
                        **g_occ_kw_5d,
                    )
                else:
                    assert h_f is not None
                    mix_raw = self.mixer(h_f.view(B, T, H, W, C), **g_occ_kw_5d)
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
            want_topk_5d = self._wave7_wants_topk_salience((T, H, W), 0, fa_kw.get("attn_mask"), salience_map)
            if want_topk_5d:
                assert salience_map is not None
                if pending_res is not None:
                    if "forward" in getattr(self.norm1, "__dict__", {}) or _w6_has_any_hooks(self.norm1):
                        x_sum = x + pending_res
                        h_5d_a = self.norm1(x_sum)
                    else:
                        x_sum, h_5d_a = self.norm1.add_norm(x, pending_res)
                else:
                    x_sum = x
                    h_5d_a = self.norm1(x)
                fa_res = self._wave7_run_fa_asym_topk(
                    h_5d_a.reshape(B, L, C), x_sum.reshape(B, L, C),
                    B=B, L=L, thw=(T, H, W), is_5d=True, n_prefix_tokens=0,
                    attn_mask=fa_kw.get("attn_mask"), salience_map=salience_map,
                    v0_resid=fa_kw.get("v0_resid"), v_resid_lambda=fa_kw.get("v_resid_lambda"),
                    return_kv=return_kv,
                )
                if return_kv:
                    mix_raw, kv_out = fa_res
                else:
                    mix_raw = fa_res
            else:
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
        out_base, out_delta = self._apply_norm2_mlp_pair(x_sum, mix_out, dp)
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
    valid_objects: torch.Tensor | None = None,
    id_emb_mid: torch.Tensor | None = None,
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
    # #1385-1 (bb0530a mirror): Gen10 mid-block occlusion logit / salience map feed the post-mid G / A blocks.
    mid_occ_logit: torch.Tensor | None = None
    mid_salience_map: torch.Tensor | None = None
    corr_aux_list: list[Any] = []
    use_flat = (regs is not None)
    can_defer = not bool(grad_checkpoint)
    norm_f_can_add = bool(
        norm_f is not None
        and hasattr(norm_f, "add_norm")
        and "forward" not in getattr(norm_f, "__dict__", {})
        and not _w6_has_any_hooks(norm_f)
    )

    def _unwrap_orig_blk(m: Any) -> Any:
        cur = m
        while hasattr(cur, "_orig_mod"):
            cur = getattr(cur, "_orig_mod")
        return cur

    def _is_direct_wave7_blk(raw_b: Any, orig_b: Any) -> bool:
        if orig_b is None:
            return False
        if isinstance(orig_b, VOSHybridBlock):
            cls_ok = (
                type(orig_b) in (Wave7NativeHybridBlock, Wave7LabHybridBlock, Wave7LabAsymKVHybridBlock, VOSHybridBlock)
                or ("forward_5d_pending" in type(orig_b).__dict__)
            )
            inst_ok = (
                "forward" not in getattr(orig_b, "__dict__", {})
                and "forward_5d_pending" not in getattr(orig_b, "__dict__", {})
                and "forward_flat_registers_pending" not in getattr(orig_b, "__dict__", {})
            )
        else:
            cls_ok = hasattr(orig_b, "forward_5d_pending") and hasattr(orig_b, "forward_flat_registers_pending")
            inst_ok = "forward" not in getattr(orig_b, "__dict__", {})
        return bool(
            cls_ok
            and inst_ok
            and (orig_b is raw_b or "forward" not in getattr(raw_b, "__dict__", {}))
            and (not _w6_has_any_hooks(raw_b))
            and (orig_b is raw_b or not _w6_has_any_hooks(orig_b))
        )

    for idx, blk in enumerate(blocks):
        orig_blk = _unwrap_orig_blk(blk)
        blk_kind = getattr(orig_blk, "kind", "H")
        need_v0 = bool(use_value_resid and (idx == first_a_idx))
        # #1615-B1-4c + #1672-6c: honor module/global hooks & custom subclasses/forward overrides by routing via `blk(...)`!
        has_wave7 = _is_direct_wave7_blk(blk, orig_blk)
        next_blk_raw = blocks[idx + 1] if (idx + 1 < n_blocks) else None
        next_blk = _unwrap_orig_blk(next_blk_raw) if next_blk_raw is not None else None
        next_kind = getattr(next_blk, "kind", "H") if next_blk is not None else None
        next_has_wave7 = _is_direct_wave7_blk(next_blk_raw, next_blk) if next_blk_raw is not None else False
        is_mid_here = (idx == mid_requery_idx) and (mid_corr_block is not None or cutie_drm is not None)
        is_last = (idx == n_blocks - 1)
        want_tap_here = (idx in tap_set_eff)
        pass_vis = bool(mid_vis_gate is not None and getattr(orig_blk, "_gdn2_accepts_vis", False))
        blk_occ = mid_occ_logit if getattr(orig_blk, "_gdn2_accepts_occ_freeze", False) else None
        blk_sal = mid_salience_map if getattr(orig_blk, "_fa_accepts_salience", False) else None
        occ_kw: dict[str, Any] = {}
        if blk_occ is not None:
            occ_kw["occ_logit"] = blk_occ
        if blk_sal is not None:
            occ_kw["salience_map"] = blk_sal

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
                    or (is_last and norm_f_can_add)
                )
            )
            if has_wave7:
                vis_arg = mid_vis_gate if getattr(orig_blk, "_gdn2_accepts_vis", False) else None
                if bool(grad_checkpoint and torch.is_grad_enabled()):
                    if pending_5d is not None:
                        x = x + pending_5d
                        pending_5d = None
                        if pending_tap_prev:
                            taps.append(x)
                            pending_tap_prev = False

                    def _run_5d_ckpt(
                        x_i: torch.Tensor,
                        r_i: torch.Tensor | None,
                        v0_i: torch.Tensor | None,
                        vis_i: torch.Tensor | None,
                        occ_i: torch.Tensor | None,
                        sal_i: torch.Tensor | None,
                        _b: Any = orig_blk,
                        _pm: torch.Tensor | None = prompt_mask,
                        _need_v0: bool = need_v0,
                    ):
                        r_out = _b.forward_5d_pending(
                            x_i, None, prompt_mask=_pm, registers=r_i,
                            v0_resid=v0_i, vis_gate=vis_i, occ_logit=occ_i, salience_map=sal_i,
                            return_kv=_need_v0, defer_output_residual=False, return_x_in_sum=False,
                        )
                        if r_i is not None and _need_v0:
                            return r_out[0], r_out[1], r_out[2][1]
                        if _need_v0:
                            return r_out[0], r_out[1][1]
                        return r_out

                    ck_out = torch.utils.checkpoint.checkpoint(
                        _run_5d_ckpt, x, regs, v0, vis_arg, blk_occ, blk_sal, use_reentrant=False
                    )
                    if regs is not None and need_v0:
                        x, regs, v0 = ck_out
                    elif regs is not None:
                        x, regs = ck_out
                    elif need_v0:
                        x, v0 = ck_out
                    else:
                        x = ck_out
                else:
                    res = orig_blk.forward_5d_pending(
                        x, pending_5d, prompt_mask=prompt_mask, registers=regs,
                        v0_resid=v0, vis_gate=vis_arg,
                        occ_logit=blk_occ, salience_map=blk_sal,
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
                vis_kw.update(occ_kw)
                if bool(grad_checkpoint and torch.is_grad_enabled()):
                    def _run_plain_ckpt(
                        x_i: torch.Tensor,
                        r_i: torch.Tensor | None,
                        v0_i: torch.Tensor | None,
                        _blk: Any = blk,
                        _pm: torch.Tensor | None = prompt_mask,
                        _need_v0: bool = need_v0,
                        _vkw: dict[str, Any] = vis_kw,
                    ):
                        if r_i is not None:
                            if _need_v0:
                                ox, or_, okv = _blk(x_i, prompt_mask=_pm, registers=r_i, return_kv=True, **_vkw)
                                return ox, or_, (okv[1] if okv is not None else None)
                            return _blk(x_i, prompt_mask=_pm, registers=r_i, v0_resid=v0_i, **_vkw)
                        if _need_v0:
                            ox, okv = _blk(x_i, prompt_mask=_pm, return_kv=True, **_vkw)
                            return ox, (okv[1] if okv is not None else None)
                        return _blk(x_i, prompt_mask=_pm, v0_resid=v0_i, **_vkw)

                    ck_out = torch.utils.checkpoint.checkpoint(_run_plain_ckpt, x, regs, v0, use_reentrant=False)
                    if regs is not None and need_v0:
                        x, regs, v0_new = ck_out
                        v0 = v0_new if v0_new is not None else v0
                    elif regs is not None:
                        x, regs = ck_out
                    elif need_v0:
                        x, v0_new = ck_out
                        v0 = v0_new if v0_new is not None else v0
                    else:
                        x = ck_out
                elif regs is not None:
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
                    or (is_last and norm_f_can_add)
                )
            )
            if bool(grad_checkpoint and torch.is_grad_enabled()):
                if pending_cat is not None:
                    x_cat = x_cat + pending_cat
                    pending_cat = None
                    if pending_tap_prev:
                        taps.append(x_cat[:, R:].view(B, T, Hp, Wp, C_dim))
                        pending_tap_prev = False
                pm_flat = prompt_mask if blk_kind == "Y" else None

                def _run_flat_ckpt(
                    xc_i: torch.Tensor,
                    v0_i: torch.Tensor | None,
                    occ_i: torch.Tensor | None,
                    sal_i: torch.Tensor | None,
                    _b: Any = orig_blk,
                    _thw: tuple[int, int, int] = (T, Hp, Wp),
                    _r: int = R,
                    _pm: torch.Tensor | None = pm_flat,
                    _need_v0: bool = need_v0,
                ):
                    r_out = _b.forward_flat_registers_pending(
                        xc_i, None, grid_thw=_thw, n_prefix_tokens=_r,
                        prompt_mask=_pm, v0_resid=v0_i, occ_logit=occ_i, salience_map=sal_i,
                        return_kv=_need_v0, defer_output_residual=False, return_x_in_sum=False,
                    )
                    if _need_v0:
                        return r_out[0], r_out[1][1]
                    return r_out

                ck_out = torch.utils.checkpoint.checkpoint(
                    _run_flat_ckpt, x_cat, v0, blk_occ, blk_sal, use_reentrant=False
                )
                if need_v0:
                    x_cat, v0 = ck_out
                else:
                    x_cat = ck_out
            else:
                res = orig_blk.forward_flat_registers_pending(
                    x_cat, pending_cat, grid_thw=(T, Hp, Wp), n_prefix_tokens=R,
                    prompt_mask=(prompt_mask if blk_kind == "Y" else None),
                    v0_resid=v0, occ_logit=blk_occ, salience_map=blk_sal,
                    return_kv=need_v0, defer_output_residual=defer_out,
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
                # #1506-P0-3 (upstream models.py:20908 mirror): Gen10 multi-object / register mid-conditioning.
                mid_kw: dict[str, Any] = {}
                if valid_objects is not None:
                    mid_kw["valid_objects"] = valid_objects
                if id_emb_mid is not None:
                    mid_kw["id_emb_mid"] = id_emb_mid
                mid_out = mid_corr_block(x, prompt_mask, occ_stats_in=occ_stats_in, return_corr_aux=return_aux, **mid_kw)
                dx_mid_acc = mid_out["delta_x"]
                u_flow_mid = mid_out["u_flow"]
                occ_stats_mid = mid_out["occ_stats"]
                mid_mask_logits = mid_out["mid_mask_logits"]
                log_g_d = mid_out["log_g"]
                mid_vis_gate = mid_out["conf"]
                mid_occ_logit = mid_out.get("occ_logit_mid")
                mid_salience_map = mid_out.get("salience_map")
                delta_pref = mid_out.get("delta_prefix")
                if delta_pref is not None and regs is not None and R > 0:
                    n_a_r = min(int(delta_pref.shape[1]), R)
                    regs = torch.cat(
                        [regs[:, :n_a_r] + delta_pref[:, :n_a_r].to(dtype=regs.dtype), regs[:, n_a_r:]], dim=1
                    )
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
                    if pending_cat is not None and norm_f_can_add:
                        _, x_norm = norm_f.add_norm(  # type: ignore[union-attr]
                            x_cat[:, R:].view(B, T, Hp, Wp, C_dim),
                            pending_cat[:, R:].view(B, T, Hp, Wp, C_dim),
                        )
                        taps.append(x_norm)
                    else:
                        x_fin = (x_cat + pending_cat) if pending_cat is not None else x_cat
                        x_tap = x_fin[:, R:].view(B, T, Hp, Wp, C_dim)
                        taps.append(norm_f(x_tap) if norm_f is not None else x_tap)
                else:
                    if pending_5d is not None and norm_f_can_add:
                        _, x_norm = norm_f.add_norm(x, pending_5d)  # type: ignore[union-attr]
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


class _Wave7ParentRef:
    """Weak `mixer -> parent block` back-reference that survives `copy.deepcopy` correctly (#1385-2).

    A plain `weakref.ref` is copied atomically by `deepcopy`, so a copied model's mixers kept pointing at the SOURCE
    block (its amax ring / NVFP4 flags). `copy._reconstruct` registers the parent's copy in `memo` before copying its
    children, so `__deepcopy__` re-targets the copy; pickling yields a dead reference (callers already handle `None`).
    """

    __slots__ = ("_ref", "__weakref__")

    def __init__(self, blk: Any) -> None:
        self._ref = __import__("weakref").ref(blk) if blk is not None else None

    def __call__(self) -> Any:
        return self._ref() if self._ref is not None else None

    def __deepcopy__(self, memo: dict[int, Any]) -> "_Wave7ParentRef":
        blk = self()
        if blk is None:
            return _Wave7ParentRef(None)
        return _Wave7ParentRef(memo.get(id(blk), blk))

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        # #1615-B1-4d: serialize `self()` via pickle memo (`BINGET`) so `pickle.loads(pickle.dumps(block))`
        # re-targets the restored parent block (with `_Wave7BlockMixin.__setstate__` as fallback)!
        return (_Wave7ParentRef, (self(),))


class _W7Bound:
    """Picklable + deepcopy-safe bound patch `func(obj, *a, **kw)` for a MODULE-LEVEL `func` (#1506-P0-4).

    `types.MethodType(func, obj)` pickles as `getattr(obj, func.__name__)`, which does not exist for an instance
    patch, and nested closures do not pickle at all. `__reduce__` re-creates the binding from `(func, obj)`, so both
    `pickle` and `copy.deepcopy` (memo) re-bind to the restored / copied module.
    """

    __slots__ = ("func", "obj")

    def __init__(self, func: Any, obj: Any) -> None:
        self.func = func
        self.obj = obj

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.func(self.obj, *args, **kwargs)

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (_W7Bound, (self.func, self.obj))

    @property
    def __func__(self) -> Any:  # bound-method duck typing (`patched.__func__ is fn` checks keep working)
        return self.func

    @property
    def __self__(self) -> Any:
        return self.obj


class _W7ClassMethodRef:
    """Saved "original" that is simply the class method `type(obj).name` (resolved lazily, never a stale bound
    method -- whose pickle/copy would resolve `getattr(obj, name)` back to the installed patch)."""

    __slots__ = ("obj", "name")

    def __init__(self, obj: Any, name: str) -> None:
        self.obj = obj
        self.name = name

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return getattr(type(self.obj), self.name)(self.obj, *args, **kwargs)

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (_W7ClassMethodRef, (self.obj, self.name))


def _w7_save_orig(obj: Any, name: str) -> Any:
    """The callable currently installed as `obj.name`: an instance override if present, else a class-method ref."""
    d = getattr(obj, "__dict__", {})
    return d[name] if name in d else _W7ClassMethodRef(obj, name)


def _w7_restore_orig(obj: Any, name: str, saved: Any, expected_fn: Any = None) -> bool:
    d = getattr(obj, "__dict__", {})
    if expected_fn is not None and name in d:
        cur = d[name]
        if not (isinstance(cur, _W7Bound) and cur.func is expected_fn):
            return False
    if isinstance(saved, _W7ClassMethodRef):
        if name in d:
            delattr(obj, name)
    else:
        setattr(obj, name, saved)
    return True


_W7_DP_REPLICAS: weakref.WeakKeyDictionary[nn.Module, weakref.WeakSet[nn.Module]] = weakref.WeakKeyDictionary()
_W7_DP_REPLICA_TO_ROOT: dict[int, tuple[object, weakref.ReferenceType[nn.Module] | None, Any]] = {}
_PY_SUPER: Any = super


def _cleanup_w7_dp_rep(rep_id: int, tok: object) -> None:
    cur = _W7_DP_REPLICA_TO_ROOT.get(rep_id)
    if cur is not None and cur[0] is tok:
        _W7_DP_REPLICA_TO_ROOT.pop(rep_id, None)


def _pop_w7_dp_rep_entry(mod: Any) -> weakref.ReferenceType[nn.Module] | None:
    ent = _W7_DP_REPLICA_TO_ROOT.pop(id(mod), None)
    if ent is not None:
        if ent[2] is not None:
            ent[2].detach()
        return ent[1]
    return None


def _cleanup_w7_cls_copy_inst(cls: type, inst_id: int, tok: object) -> None:
    wrap = cls.__dict__.get("__copy__")
    if wrap is not None and getattr(wrap, "_is_w7_cls_copy_wrap", False):
        tokens: dict[int, tuple[object, Any]] = wrap._w7_inst_tokens
        cur = tokens.get(inst_id)
        if cur is not None and cur[0] is tok:
            tokens.pop(inst_id, None)
            if not tokens and cls.__dict__.get("__copy__") is wrap:
                if wrap._w7_had_own:
                    setattr(cls, "__copy__", wrap._w7_orig_raw_cp)
                else:
                    try:
                        delattr(cls, "__copy__")
                    except AttributeError:
                        pass
    disp_wrap = _py_copy._copy_dispatch.get(cls)
    if disp_wrap is not None and getattr(disp_wrap, "_is_w7_disp_copy_wrap", False):
        dtokens: dict[int, tuple[object, Any]] = disp_wrap._w7_inst_tokens
        dcur = dtokens.get(inst_id)
        if dcur is not None and dcur[0] is tok:
            dtokens.pop(inst_id, None)
            if not dtokens and _py_copy._copy_dispatch.get(cls) is disp_wrap:
                _py_copy._copy_dispatch[cls] = disp_wrap._w7_orig_disp


def _w7_register_cls_copy_hook(mod: nn.Module) -> None:
    cls = type(mod)
    has_disp = cls in _py_copy._copy_dispatch
    has_cls_cp = getattr(cls, "__copy__", None) is not None
    if not has_disp and not has_cls_cp:
        return
    tok = object()
    need_fin = False
    if has_disp:
        cur_disp = _py_copy._copy_dispatch[cls]
        if not getattr(cur_disp, "_is_w7_disp_copy_wrap", False):
            orig_disp = cur_disp

            def _w7_disp_copy_wrap(self_m: Any) -> Any:
                cp = orig_disp(self_m)
                if (
                    type(self_m) is cls
                    and bool(getattr(self_m, "__dict__", {}).get("_wave7_dp_hooked", False))
                    and isinstance(cp, nn.Module)
                ):
                    _w7_postprocess_copied_mod(cp)
                return cp

            _w7_disp_copy_wrap._is_w7_disp_copy_wrap = True  # type: ignore[attr-defined]
            _w7_disp_copy_wrap._w7_orig_disp = orig_disp  # type: ignore[attr-defined]
            _w7_disp_copy_wrap._w7_inst_tokens = {}  # type: ignore[attr-defined]
            _py_copy._copy_dispatch[cls] = _w7_disp_copy_wrap
            cur_disp = _w7_disp_copy_wrap
        if id(mod) not in cur_disp._w7_inst_tokens:
            need_fin = True
    if has_cls_cp:
        cur_cls_cp = cls.__dict__.get("__copy__")
        if not getattr(cur_cls_cp, "_is_w7_cls_copy_wrap", False):
            had_own = "__copy__" in cls.__dict__
            raw_cp = cur_cls_cp if had_own else None

            def _w7_cls_copy_wrap(self_m: Any) -> Any:
                if had_own and raw_cp is not None:
                    fn_cp = raw_cp.__get__(None, type(self_m)) if hasattr(raw_cp, "__get__") else raw_cp
                    cp = fn_cp(self_m)
                else:
                    cp = _PY_SUPER(cls, self_m).__copy__()
                if (
                    type(self_m) is cls
                    and bool(getattr(self_m, "__dict__", {}).get("_wave7_dp_hooked", False))
                    and isinstance(cp, nn.Module)
                ):
                    _w7_postprocess_copied_mod(cp)
                return cp

            _w7_cls_copy_wrap._is_w7_cls_copy_wrap = True  # type: ignore[attr-defined]
            _w7_cls_copy_wrap._w7_orig_raw_cp = raw_cp  # type: ignore[attr-defined]
            _w7_cls_copy_wrap._w7_had_own = had_own  # type: ignore[attr-defined]
            _w7_cls_copy_wrap._w7_inst_tokens = {}  # type: ignore[attr-defined]
            setattr(cls, "__copy__", _w7_cls_copy_wrap)
            cur_cls_cp = _w7_cls_copy_wrap
        if id(mod) not in cur_cls_cp._w7_inst_tokens:
            need_fin = True
    if need_fin:
        try:
            fin = weakref.finalize(mod, _cleanup_w7_cls_copy_inst, cls, id(mod), tok)
        except TypeError:
            fin = None
        if has_disp:
            _py_copy._copy_dispatch[cls]._w7_inst_tokens.setdefault(id(mod), (tok, fin))
        if has_cls_cp:
            cls.__dict__["__copy__"]._w7_inst_tokens.setdefault(id(mod), (tok, fin))


def _w7_unregister_cls_copy_hook(mod: Any) -> None:
    if mod is None:
        return
    cls = type(mod)
    detached_fin = False
    disp_wrap = _py_copy._copy_dispatch.get(cls)
    if disp_wrap is not None and getattr(disp_wrap, "_is_w7_disp_copy_wrap", False):
        dtokens: dict[int, tuple[object, Any]] = disp_wrap._w7_inst_tokens
        dent = dtokens.pop(id(mod), None)
        if dent is not None and dent[1] is not None and not detached_fin:
            dent[1].detach()
            detached_fin = True
        if not dtokens and _py_copy._copy_dispatch.get(cls) is disp_wrap:
            _py_copy._copy_dispatch[cls] = disp_wrap._w7_orig_disp
    wrap = cls.__dict__.get("__copy__")
    if wrap is not None and getattr(wrap, "_is_w7_cls_copy_wrap", False):
        tokens: dict[int, tuple[object, Any]] = wrap._w7_inst_tokens
        ent = tokens.pop(id(mod), None)
        if ent is not None and ent[1] is not None and not detached_fin:
            ent[1].detach()
        if not tokens and cls.__dict__.get("__copy__") is wrap:
            if wrap._w7_had_own:
                setattr(cls, "__copy__", wrap._w7_orig_raw_cp)
            else:
                try:
                    delattr(cls, "__copy__")
                except AttributeError:
                    pass


def _w7_inst_copy_mod(self_mod: nn.Module) -> nn.Module:
    orig_icp = self_mod.__dict__.get("_orig_wave7_inst_copy")
    if callable(orig_icp):
        cp = orig_icp()
    else:
        cp = _w7_shallow_copy_mod(self_mod)
        return cp
    if isinstance(cp, nn.Module):
        _w7_postprocess_copied_mod(cp)
    return cp


def _w7_rebind_mod_methods_and_rings(src_mod: nn.Module, dst_mod: nn.Module) -> None:
    for k, v in list(dst_mod.__dict__.items()):
        if isinstance(v, _W7Bound) and v.obj is src_mod:
            dst_mod.__dict__[k] = _W7Bound(v.func, dst_mod)
        elif isinstance(v, _W7ClassMethodRef) and v.obj is src_mod:
            dst_mod.__dict__[k] = _W7ClassMethodRef(dst_mod, v.name)
        elif isinstance(v, types.MethodType) and v.__self__ is src_mod:
            dst_mod.__dict__[k] = types.MethodType(v.__func__, dst_mod)
    if "_wave7_parent_blk_ref" in dst_mod.__dict__:
        dst_mod.__dict__["_wave7_parent_blk_ref"] = _Wave7ParentRef(None)
    for r_attr in _W6_DP_RING_ATTRS:
        src_r = src_mod._buffers.get(r_attr)
        dst_r = dst_mod._buffers.get(r_attr)
        if (
            isinstance(src_r, torch.Tensor)
            and isinstance(dst_r, torch.Tensor)
            and _is_real_eager_tensor(src_r)
            and _is_real_eager_tensor(dst_r)
            and int(dst_r.data_ptr()) == int(src_r.data_ptr())
        ):
            dst_mod._buffers[r_attr] = _w6_clone_dp_ring_buf(src_r)
    if getattr(dst_mod, "_wave7_dp_hooked", False):
        _w7_register_cls_copy_hook(dst_mod)


_W7_OWNED_HOOK_SLOTS: frozenset[str] = frozenset(
    {
        "_replicate_for_data_parallel",
        "_orig_wave7_dp_replicate",
        "__reduce_ex__",
        "__copy__",
        "forward",
        "_orig_wave7_wo_fwd",
        "_forward_from_qkv",
        "_orig_wave7_hyena_post_qkv",
        "_orig_wave7_gdn2_post_qkv",
        "_orig_wave7_yaad_post_qkv",
        "_run_out_proj",
        "_orig_wave7_run_out_proj",
    }
)


def _w7_postprocess_copied_mod(self_mod: nn.Module) -> None:
    if "_parameters" in self_mod.__dict__:
        self_mod._parameters = dict(self_mod._parameters)
    if "_buffers" in self_mod.__dict__:
        self_mod._buffers = dict(self_mod._buffers)
    if "_modules" in self_mod.__dict__:
        self_mod._modules = dict(self_mod._modules)
    if "_non_persistent_buffers_set" in self_mod.__dict__:
        self_mod._non_persistent_buffers_set = set(self_mod._non_persistent_buffers_set)
    src_mod: Any = None
    for hk in _W7_OWNED_HOOK_SLOTS:
        hv = self_mod.__dict__.get(hk)
        if isinstance(hv, (_W7Bound, _W7ClassMethodRef)) and hv.obj is not self_mod:
            src_mod = hv.obj
            break
    if src_mod is not None:
        for k, v in list(self_mod.__dict__.items()):
            if isinstance(v, _W7Bound) and v.obj is src_mod:
                self_mod.__dict__[k] = _W7Bound(v.func, self_mod)
            elif isinstance(v, _W7ClassMethodRef) and v.obj is src_mod:
                self_mod.__dict__[k] = _W7ClassMethodRef(self_mod, v.name)
            elif isinstance(v, types.MethodType) and v.__self__ is src_mod:
                self_mod.__dict__[k] = types.MethodType(v.__func__, self_mod)
    if "_wave7_parent_blk_ref" in self_mod.__dict__:
        pref = self_mod.__dict__["_wave7_parent_blk_ref"]
        if isinstance(pref, _Wave7ParentRef) and pref() is not None and getattr(pref(), "mixer", None) is not self_mod:
            self_mod.__dict__["_wave7_parent_blk_ref"] = _Wave7ParentRef(None)
    for r_attr in _W6_DP_RING_ATTRS:
        cur_r = self_mod._buffers.get(r_attr) if hasattr(self_mod, "_buffers") else None
        if isinstance(cur_r, torch.Tensor) and _is_real_eager_tensor(cur_r):
            self_mod._buffers[r_attr] = _w6_clone_dp_ring_buf(cur_r)
    if getattr(self_mod, "_wave7_dp_hooked", False):
        _w7_register_cls_copy_hook(self_mod)


def _w7_copy_setstate(self_mod: nn.Module, state: Any) -> None:
    had_setstate = isinstance(state, dict) and "__setstate__" in state
    self_mod.__dict__.pop("__setstate__", None)
    cls_ss = getattr(type(self_mod), "__setstate__", None)
    if callable(cls_ss):
        cls_ss(self_mod, state)
    elif isinstance(state, dict):
        self_mod.__dict__.update(state)
    elif isinstance(state, tuple) and len(state) == 2:
        d_st, sl_st = state
        if isinstance(d_st, dict):
            self_mod.__dict__.update(d_st)
        if isinstance(sl_st, dict):
            for sk, sv in sl_st.items():
                setattr(self_mod, sk, sv)
    if not had_setstate:
        self_mod.__dict__.pop("__setstate__", None)
    _w7_postprocess_copied_mod(self_mod)


def _w7_reconstruct_with_state(orig_func: Any, orig_args: tuple[Any, ...]) -> Any:
    y = orig_func(*orig_args)
    y.__dict__["__setstate__"] = _W7Bound(_w7_copy_setstate, y)
    return y


def _w7_reconstruct_none_state(orig_func: Any, orig_args: tuple[Any, ...]) -> Any:
    y = orig_func(*orig_args)
    _w7_postprocess_copied_mod(y)
    return y


def _w7_reduce_ex_mod(self_mod: nn.Module, proto: int = 4) -> Any:
    """#1859-5a & #1881-2a,2b: preserve subclass/instance `__reduce_ex__` & `None` `__getstate__` while rebinding copies!"""
    orig_rx = self_mod.__dict__.get("_orig_wave7_reduce_ex")
    rv = orig_rx(proto) if callable(orig_rx) else getattr(type(self_mod), "__reduce_ex__")(self_mod, proto)
    if not isinstance(rv, tuple) or len(rv) < 2:
        return rv
    orig_func, orig_args = rv[0], rv[1]
    state = rv[2] if len(rv) >= 3 else None
    tail = rv[3:] if len(rv) > 3 else ()
    if state is None:
        return (_w7_reconstruct_none_state, (orig_func, orig_args), None, *tail)
    return (_w7_reconstruct_with_state, (orig_func, orig_args), state, *tail)


def _w7_shallow_copy_mod(self_mod: nn.Module) -> nn.Module:
    """#1859-5a & #1928-3a: Re-bind `_W7Bound`/`_W7ClassMethodRef` and clone NVFP4 rings & `_non_persistent_buffers_set` on `copy.copy(mod)`!"""
    cls = self_mod.__class__
    cp = cls.__new__(cls)
    cp.__dict__.update(self_mod.__dict__)
    cp._parameters = dict(self_mod._parameters)
    cp._buffers = dict(self_mod._buffers)
    cp._modules = dict(self_mod._modules)
    if "_non_persistent_buffers_set" in cp.__dict__:
        cp._non_persistent_buffers_set = set(cp._non_persistent_buffers_set)
    _w7_rebind_mod_methods_and_rings(self_mod, cp)
    return cp


def _w7_replicate_for_dp(self_mod: nn.Module) -> nn.Module:
    """Re-bind `_W7Bound`, `_W7ClassMethodRef`, bound methods, and per-replica NVFP4 rings (`#1733-6`, `#1787-2`, `#1792-4`, `#1860-5a,5b`, `#1904-1`, `#1905-3`)."""
    orig_rep = getattr(self_mod, "_orig_wave7_dp_replicate", None)
    rep = orig_rep() if orig_rep is not None else nn.Module._replicate_for_data_parallel(self_mod)
    if not isinstance(self_mod, _Wave7BlockMixin) and not getattr(self_mod, "_wave7_dp_hooked", False):
        return rep
    _w7_rebind_mod_methods_and_rings(self_mod, rep)
    src_ent = _W7_DP_REPLICA_TO_ROOT.get(id(self_mod))
    src_root_ref = src_ent[1] if src_ent is not None else None
    root = src_root_ref() if callable(src_root_ref) else self_mod
    root_wref: weakref.ReferenceType[nn.Module] | None = None
    if root is not None:
        try:
            root_wref = weakref.ref(root)
        except TypeError:
            root_wref = None
        try:
            s = _W7_DP_REPLICAS.get(root)
            if s is None:
                s = weakref.WeakSet()
                _W7_DP_REPLICAS[root] = s
            s.add(rep)
        except TypeError:
            pass
    prev_ent = _W7_DP_REPLICA_TO_ROOT.pop(id(rep), None)
    if prev_ent is not None and prev_ent[2] is not None:
        prev_ent[2].detach()
    tok = object()
    try:
        fin = weakref.finalize(rep, _cleanup_w7_dp_rep, id(rep), tok)
    except TypeError:
        fin = None
    _W7_DP_REPLICA_TO_ROOT[id(rep)] = (tok, root_wref, fin)
    return rep


def _w7_detach_dp_root_on_patch(mod: nn.Module) -> None:
    """#1860-5b, #1904-1, #1905-3: detach independently patched DP replica `mod` from `orig`'s replica set."""
    root_ref = _pop_w7_dp_rep_entry(mod)
    mod.__dict__.pop("_w7_dp_root_ref", None)
    mod.__dict__.pop("_w7_is_dp_replica", None)
    if callable(root_ref):
        old_root = root_ref()
        if old_root is not None:
            try:
                s = _W7_DP_REPLICAS.get(old_root)
                if s is not None:
                    s.discard(mod)
            except TypeError:
                pass


def _w7_install_dp_replicate(mod: nn.Module) -> None:
    _w7_detach_dp_root_on_patch(mod)
    if getattr(mod, "_wave7_dp_hooked", False):
        _w7_register_cls_copy_hook(mod)
        return
    mod._orig_wave7_dp_replicate = _w7_save_orig(mod, "_replicate_for_data_parallel")  # type: ignore[attr-defined]
    mod._replicate_for_data_parallel = _W7Bound(_w7_replicate_for_dp, mod)  # type: ignore[method-assign]
    if "__reduce_ex__" in mod.__dict__:
        mod._orig_wave7_reduce_ex = mod.__dict__["__reduce_ex__"]  # type: ignore[attr-defined]
    else:
        mod._orig_wave7_reduce_ex = None  # type: ignore[attr-defined]
    mod.__dict__["__reduce_ex__"] = _W7Bound(_w7_reduce_ex_mod, mod)
    if "__copy__" in mod.__dict__:
        mod._orig_wave7_inst_copy = mod.__dict__["__copy__"]  # type: ignore[attr-defined]
        mod.__dict__["__copy__"] = _W7Bound(_w7_inst_copy_mod, mod)
    else:
        mod._orig_wave7_inst_copy = None  # type: ignore[attr-defined]
    mod._wave7_dp_hooked = True  # type: ignore[attr-defined]
    _w7_register_cls_copy_hook(mod)


def _w7_remove_dp_replicate(mod: Any) -> None:
    if mod is not None:
        _pop_w7_dp_rep_entry(mod)
        d = getattr(mod, "__dict__", {})
        d.pop("_w7_is_dp_replica", None)
        d.pop("_w7_dp_root_ref", None)
    if mod is not None and getattr(mod, "_wave7_dp_hooked", False):
        _w7_restore_orig(mod, "_replicate_for_data_parallel", mod._orig_wave7_dp_replicate, _w7_replicate_for_dp)
        if hasattr(mod, "_orig_wave7_dp_replicate"):
            delattr(mod, "_orig_wave7_dp_replicate")
        orig_rx = getattr(mod, "_orig_wave7_reduce_ex", None)
        cur_rx = mod.__dict__.get("__reduce_ex__")
        if isinstance(cur_rx, _W7Bound) and cur_rx.func is _w7_reduce_ex_mod:
            if orig_rx is None:
                mod.__dict__.pop("__reduce_ex__", None)
            else:
                mod.__dict__["__reduce_ex__"] = orig_rx
        if hasattr(mod, "_orig_wave7_reduce_ex"):
            delattr(mod, "_orig_wave7_reduce_ex")
        orig_icp = getattr(mod, "_orig_wave7_inst_copy", None)
        cur_icp = mod.__dict__.get("__copy__")
        if isinstance(cur_icp, _W7Bound) and cur_icp.func is _w7_inst_copy_mod:
            if orig_icp is None:
                mod.__dict__.pop("__copy__", None)
            else:
                mod.__dict__["__copy__"] = orig_icp
        if hasattr(mod, "_orig_wave7_inst_copy"):
            delattr(mod, "_orig_wave7_inst_copy")
        delattr(mod, "_wave7_dp_hooked")
        _w7_unregister_cls_copy_hook(mod)


def _w7_wo_forward(self_wo: FP8Linear, x: torch.Tensor) -> torch.Tensor:
    ov = getattr(self_wo, "_wave7_nvfp4_override", None)
    if ov is not None:
        return ov(x)
    # #1385-2: resolve the saved original through `self_wo` (NOT a closure over the source module's bound method),
    # so `copy.deepcopy(model)` (EMA / eval copies), `DataParallel`, and `pickle` re-bind to `self_wo`.
    return self_wo._orig_wave7_wo_fwd(x)


def _patch_fp8_linear_wo_override(wo: FP8Linear) -> None:
    """Allow GDN2 Wave-6 co-existence to intercept `wo.forward` cleanly without breaking `FP8Linear`."""
    _w7_detach_dp_root_on_patch(wo)
    if getattr(wo, "_wave7_wo_hooked", False):
        return
    wo._orig_wave7_wo_fwd = _w7_save_orig(wo, "forward")  # type: ignore[attr-defined]
    wo._wave7_wo_hooked = True  # type: ignore[attr-defined]
    wo.forward = _W7Bound(_w7_wo_forward, wo)  # type: ignore[method-assign]
    _w7_install_dp_replicate(wo)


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
    hr_tuple = _validate_qkv_headrooms(qkv_headrooms)
    _sanitize_persistent_sr_seed_bufs()

    raw: nn.Module = _unwrap_root_wrapper(model)

    def _unwrap_mod(m: nn.Module) -> nn.Module:
        cur = m
        while hasattr(cur, "_orig_mod"):
            cur = getattr(cur, "_orig_mod")
        return cur

    _KNOWN_W7_BLK_TYPES = (
        VOSHybridBlock,
        Wave6NativeNVFP4HybridBlock,
        FusedRMSNormMXFP8HybridBlock,
        FusedNorm2NVFP4HybridBlock,
        Wave6FusedNorm2NVFP4HybridBlock,
        FusedAsymKVHybridBlock,
        Wave6FusedAsymKVNorm2NVFP4HybridBlock,
        Wave7NativeHybridBlock,
        Wave7LabHybridBlock,
        Wave7LabAsymKVHybridBlock,
    )

    # Optional §5.1 block[7] MLP gate (`nvfp4_skip_last_n == 0`)
    block7_mlp_gated = 0
    if mode == "q1" and nvfp4_skip_last_n == 0:
        if hasattr(raw, "blocks") and isinstance(raw.blocks, nn.ModuleList) and len(raw.blocks) > 0:
            last_blk = _unwrap_mod(raw.blocks[-1])
            last_mlp_raw = getattr(last_blk, "mlp", None)
            last_mlp = _unwrap_mod(last_mlp_raw) if isinstance(last_mlp_raw, nn.Module) else last_mlp_raw
            if (
                type(last_blk) in _KNOWN_W7_BLK_TYPES
                and isinstance(last_mlp, VOSMLP)
                and last_mlp.w3 is None
                and "forward" not in getattr(last_mlp, "__dict__", {})
                and "forward" not in getattr(last_blk, "__dict__", {})
                and "forward_flat_registers" not in getattr(last_blk, "__dict__", {})
            ):
                _w6_detach_dp_root_on_patch(last_mlp)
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
                            k: (True, last_mlp.__dict__[k]) if k in last_mlp.__dict__ else (False, None)
                            for k in (
                                "_nvfp4_enabled", "_nvfp4_active", "_nvfp4_use_rht", "_nvfp4_use_bwd_sr", "_nvfp4_min_m",
                                "nvfp4_active", "nvfp4_use_rht", "nvfp4_use_bwd_sr", "nvfp4_min_m",
                                "nvfp4_wave6_delayed_amax", "nvfp4_wave6_headrooms",
                                "_orig_mlp_cls", "_orig_wave6_mlp_cls", "_orig_wave6_mlp_state",
                                "_w6_prev_sublayer_fp8",
                            )
                        },
                        "had_ring": "_nvfp4_amax_ring" in last_mlp._buffers,
                        "had_wave6_ring": "_nvfp4_wave6_amax_ring" in last_mlp._buffers,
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
    positions_by_id: dict[int, list[int]] = {}
    if hasattr(raw, "blocks") and isinstance(raw.blocks, nn.ModuleList):
        for i, b in enumerate(raw.blocks):
            ub = _unwrap_mod(b)
            uid = id(ub)
            if uid not in positions_by_id:
                positions_by_id[uid] = [i]
                blocks_list.append((i, ub))
            else:
                positions_by_id[uid].append(i)
    else:
        idx = 0
        for orig in _iter_unique_orig_modules(raw):
            if isinstance(orig, VOSHybridBlock):
                positions_by_id[id(orig)] = [idx]
                blocks_list.append((idx, orig))
                idx += 1

    n_blocks = len(raw.blocks) if (hasattr(raw, "blocks") and isinstance(raw.blocks, nn.ModuleList)) else len(blocks_list)
    blocks_patched = 0
    q1_blocks = 0
    hyena_wo_patched = 0
    gdn2_wo_patched = 0
    yaad_wo_patched = 0
    fa3d_wo_patched = 0

    for idx, blk in blocks_list:
        if not isinstance(blk, VOSHybridBlock):
            continue
        if "forward" in getattr(blk, "__dict__", {}) or "forward_flat_registers" in getattr(blk, "__dict__", {}):
            continue
        # Strictly §5.1 (`#1790-5a`): EVERY position occupied by `blk` (incl. weight-tied `blocks=[a, b, b]`)
        # MUST lie strictly inside `1 .. n_blocks - 2` for Q1 NVFP4 QKV+O!
        blk_positions = positions_by_id.get(id(blk), [idx])
        q1_allowed = (mode == "q1") and (n_blocks >= 3) and all(0 < p < n_blocks - 1 for p in blk_positions)

        if not isinstance(blk, _Wave7BlockMixin):
            btype = type(blk)
            if btype in (Wave6FusedAsymKVNorm2NVFP4HybridBlock, FusedAsymKVHybridBlock) or (
                btype in (Wave6FusedNorm2NVFP4HybridBlock, FusedNorm2NVFP4HybridBlock, FusedRMSNormMXFP8HybridBlock)
                and isinstance(getattr(blk, "mixer", None), FusedAsymKVFlashAttention3D)
            ):
                target_cls = Wave7LabAsymKVHybridBlock
            elif btype in (Wave6FusedNorm2NVFP4HybridBlock, FusedNorm2NVFP4HybridBlock, FusedRMSNormMXFP8HybridBlock):
                target_cls = Wave7LabHybridBlock
            elif btype in (VOSHybridBlock, Wave6NativeNVFP4HybridBlock):
                target_cls = Wave7NativeHybridBlock
            else:
                # Unknown custom VOSHybridBlock subclass: do not overwrite class!
                continue
            _w7_detach_dp_root_on_patch(blk)
            pre_gate = getattr(blk, "_wave7_pre_gate_blk_state", None)
            blk._orig_wave7_blk_cls = pre_gate["cls"] if pre_gate is not None else btype  # type: ignore[attr-defined]
            blk._wave7_had_preexisting_qkv_ring = ("_wave7_qkv_amax_ring" in blk._buffers)  # type: ignore[attr-defined]
            blk._wave7_had_preexisting_salience_wq_ring = ("_wave7_salience_wq_amax_ring" in blk._buffers)  # type: ignore[attr-defined]
            blk._wave7_preexisting_qkv_attrs = {  # type: ignore[attr-defined]
                k: (True, blk.__dict__[k]) if k in blk.__dict__ else (False, None)
                for k in ("_nvfp4_qkv_active", "nvfp4_qkv_active")
            }
            blk.__class__ = target_cls
        else:
            _w7_detach_dp_root_on_patch(blk)
        if hasattr(getattr(blk, "mlp", None), "_wave7_orig_mlp_state"):
            _w6_detach_dp_root_on_patch(blk.mlp)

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
            blk_wref = _Wave7ParentRef(blk)
            if isinstance(mixer, HyenaND3D):
                _w7_detach_dp_root_on_patch(mixer)
                mixer._wave7_parent_blk_ref = blk_wref  # type: ignore[attr-defined]
                if isinstance(mixer.wo, FP8Linear):
                    _patch_fp8_linear_wo_override(mixer.wo)
                if not getattr(mixer, "_wave7_hyena_wo_patched", False):
                    mixer._orig_wave7_hyena_post_qkv = _w7_save_orig(mixer, "_forward_from_qkv")  # type: ignore[attr-defined]
                    mixer._forward_from_qkv = _W7Bound(_wave7_hyena_post_qkv, mixer)  # type: ignore[method-assign]
                    mixer._wave7_hyena_wo_patched = True  # type: ignore[attr-defined]
                    _w7_install_dp_replicate(mixer)
                hyena_wo_patched += 1
            elif isinstance(mixer, FrameChunkGatedDeltaNet2):
                _w7_detach_dp_root_on_patch(mixer)
                mixer._wave7_parent_blk_ref = blk_wref  # type: ignore[attr-defined]
                if isinstance(mixer.wo, FP8Linear):
                    _patch_fp8_linear_wo_override(mixer.wo)
                if not getattr(mixer, "_wave7_gdn2_wo_patched", False):
                    mixer._orig_wave7_gdn2_post_qkv = _w7_save_orig(mixer, "_forward_from_qkv")  # type: ignore[attr-defined]
                    mixer._forward_from_qkv = _W7Bound(_wave7_gdn2_post_qkv, mixer)  # type: ignore[method-assign]
                    mixer._wave7_gdn2_wo_patched = True  # type: ignore[attr-defined]
                    _w7_install_dp_replicate(mixer)
                gdn2_wo_patched += 1
            elif _YaadETTTMemoryBlock is not None and isinstance(mixer, _YaadETTTMemoryBlock) and q1_allowed:
                _w7_detach_dp_root_on_patch(mixer)
                mixer._wave7_parent_blk_ref = blk_wref  # type: ignore[attr-defined]
                if isinstance(mixer.wo, FP8Linear):
                    _patch_fp8_linear_wo_override(mixer.wo)
                if not getattr(mixer, "_wave7_yaad_wo_patched", False):
                    mixer._orig_wave7_yaad_post_qkv = _w7_save_orig(mixer, "_forward_from_qkv")  # type: ignore[attr-defined]
                    mixer._forward_from_qkv = _W7Bound(_wave7_yaad_post_qkv, mixer)  # type: ignore[method-assign]
                    mixer._wave7_yaad_wo_patched = True  # type: ignore[attr-defined]
                    _w7_install_dp_replicate(mixer)
                yaad_wo_patched += 1
            elif isinstance(mixer, FlashAttention3D) and q1_allowed:
                _w7_detach_dp_root_on_patch(mixer)
                mixer._wave7_parent_blk_ref = blk_wref  # type: ignore[attr-defined]
                if not getattr(mixer, "_wave7_fa3d_wo_patched", False):
                    mixer._orig_wave7_run_out_proj = _w7_save_orig(mixer, "_run_out_proj")  # type: ignore[attr-defined]
                    mixer._run_out_proj = _W7Bound(_wave7_fa3d_run_out_proj, mixer)  # type: ignore[method-assign]
                    mixer._wave7_fa3d_wo_patched = True  # type: ignore[attr-defined]
                    _w7_install_dp_replicate(mixer)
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


def _evict_all_ring_host_state(ring: torch.Tensor) -> None:
    """Evict host-side seeded/replay state for `ring` across lab Wave-6, native `nvfp4_mlp`, and native `nvfp4_qkv` (`#1872-5a`)."""
    _clear_ring_seeded_cache_for_view(ring)
    for nmod in (_native_nvfp4_mod, _native_nvfp4_qkv_mod):
        if nmod is None:
            continue
        rk_fn = getattr(nmod, "_ring_key", None)
        if callable(rk_fn):
            try:
                rk = rk_fn(ring)
            except Exception:
                continue
            sm = getattr(nmod, "_RING_SEEDED_MASK", None)
            if isinstance(sm, dict):
                sm.pop(rk, None)
            cr = getattr(nmod, "_RING_CKPT_REPLAY", None)
            if isinstance(cr, dict):
                for ck in [k for k in cr if isinstance(k, tuple) and k and k[0] == rk]:
                    cr.pop(ck, None)


def _transfer_ring_seeded_mask_on_remap(old_ring: torch.Tensor, new_r: torch.Tensor) -> None:
    """Preserve slice seeded mask bits across `old_ring -> new_r` non-zeroing `inference_mode` remap, then evict `old_ring`."""
    try:
        old_base, old_off = _resolve_base_ring_and_offset(old_ring)
        old_bk = _ring_key(old_base)
        old_m = _RING_SEEDED_MASK.get(old_bk, 0)
        n_s = int(old_ring.shape[0]) if old_ring.ndim >= 1 else 0
        slice_m = ((old_m >> old_off) & ((1 << n_s) - 1)) if n_s > 0 else old_m
        if slice_m:
            new_base, new_off = _resolve_base_ring_and_offset(new_r)
            new_bk = _ring_key(new_base)
            _attach_ring_finalizer(new_base, new_bk)
            _RING_SEEDED_MASK[new_bk] = _RING_SEEDED_MASK.get(new_bk, 0) | (int(slice_m) << new_off)
            _RING_SEEDED_VER[new_bk] = _ring_ver_safe(new_base)
    except Exception:
        pass
    for nmod in (_native_nvfp4_mod, _native_nvfp4_qkv_mod):
        if nmod is None:
            continue
        rk_fn = getattr(nmod, "_ring_key", None)
        sm = getattr(nmod, "_RING_SEEDED_MASK", None)
        af = getattr(nmod, "_attach_ring_finalizer", None)
        if callable(rk_fn) and isinstance(sm, dict):
            try:
                old_rk = rk_fn(old_ring)
                nm = sm.get(old_rk, 0)
                if nm:
                    new_rk = rk_fn(new_r)
                    if callable(af):
                        af(new_r, new_rk)
                    sm[new_rk] = sm.get(new_rk, 0) | int(nm)
            except Exception:
                pass
    _evict_all_ring_host_state(old_ring)


def _remap_inf_ring_on_mod(
    mod: nn.Module,
    attr: str,
    remapped_inf: dict[Any, Any],
    kept_inf: list[torch.Tensor],
    *,
    zero_init: bool,
) -> torch.Tensor | None:
    ring = getattr(mod, attr, None)
    if not isinstance(ring, torch.Tensor):
        return None
    if (not torch.compiler.is_compiling()) and ring.is_inference() and not torch.is_inference_mode_enabled():
        old_ring = ring
        new_r = _materialize_non_inference_ring_view(old_ring, remapped_inf, kept_inf)
        if zero_init:
            _evict_all_ring_host_state(old_ring)
            with torch.inference_mode(False):
                new_r.zero_()
        else:
            _transfer_ring_seeded_mask_on_remap(old_ring, new_r)
        if attr in mod._buffers:
            mod.register_buffer(attr, new_r, persistent=False)
        else:
            setattr(mod, attr, new_r)
        return new_r
    return ring


def _reset_qkv_or_mlp_ring_on_mod(
    mod: nn.Module,
    attr: str,
    *,
    is_qkv: bool,
    remapped_inf: dict[Any, Any] | None = None,
    kept_inf: list[torch.Tensor] | None = None,
) -> bool:
    ring = getattr(mod, attr, None)
    if not isinstance(ring, torch.Tensor):
        return False
    # #1790-4d, #1828-5a, #1860-4a, #1872-5a,5b: evict old ring across lab + native registries BEFORE rebinding!
    _evict_all_ring_host_state(ring)
    if remapped_inf is not None:
        ring_m = _remap_inf_ring_on_mod(
            mod, attr, remapped_inf, kept_inf if kept_inf is not None else [], zero_init=True
        )
        if ring_m is None:
            return False
        ring = ring_m
    elif (not torch.compiler.is_compiling()) and ring.is_inference() and not torch.is_inference_mode_enabled():
        local_remapped: dict[Any, Any] = {}
        local_kept: list[torch.Tensor] = []
        new_r = _materialize_non_inference_ring_view(ring, local_remapped, local_kept)
        if attr in mod._buffers:
            mod.register_buffer(attr, new_r, persistent=False)
        else:
            setattr(mod, attr, new_r)
        ring = new_r
    reset_nvfp4_amax_ring(ring)
    _evict_all_ring_host_state(ring)
    return True


def set_wave7_nvfp4_qkv_enabled(
    model: nn.Module,
    enabled: bool,
    *,
    _remapped_inf: dict[Any, Any] | None = None,
    _kept_inf: list[torch.Tensor] | None = None,
) -> int:
    """Toggle `Q1` NVFP4 `QKV + O` active state (both Wave 7A and native S14 Q1); auto-resets `amax_ring` on re-enable."""
    count = 0
    en = bool(enabled)
    raw = _unwrap_root_wrapper(model)
    remapped = _remapped_inf if _remapped_inf is not None else {}
    kept_inf = _kept_inf if _kept_inf is not None else []
    already_active_qkv: list[tuple[nn.Module, tuple[str, ...]]] = []
    for orig in _iter_unique_orig_modules(raw):
        if getattr(orig, "_wave7_q1_qkv_allowed", False) and (
            isinstance(orig, _Wave7BlockMixin) or hasattr(orig, "nvfp4_qkv_active")
        ):
            was_enabled = bool(getattr(orig, "nvfp4_qkv_active", True))
            qattrs = ("_wave7_qkv_amax_ring", "_wave7_salience_wq_amax_ring", "_nvfp4_qkv_amax_ring", "_nvfp4_salience_wq_amax_ring")
            # #1872-5c: reset rings BEFORE flipping `nvfp4_qkv_active = True` so failed resets stay retryable!
            if en and (not was_enabled):
                for attr in qattrs:
                    _reset_qkv_or_mlp_ring_on_mod(orig, attr, is_qkv=True, remapped_inf=remapped, kept_inf=kept_inf)
            elif en:
                already_active_qkv.append((orig, qattrs))
            orig.nvfp4_qkv_active = en  # type: ignore[attr-defined]
            count += 1
        elif getattr(orig, "_nvfp4_qkv_enabled", False):
            was_en = bool(getattr(orig, "_nvfp4_qkv_active", True))
            nattrs = ("_nvfp4_qkv_amax_ring", "_nvfp4_salience_wq_amax_ring")
            if en and (not was_en):
                for attr in nattrs:
                    _reset_qkv_or_mlp_ring_on_mod(orig, attr, is_qkv=True, remapped_inf=remapped, kept_inf=kept_inf)
            elif en:
                already_active_qkv.append((orig, nattrs))
            orig._nvfp4_qkv_active = en  # type: ignore[attr-defined]
            count += 1
    # #1859-4 & #1872-5b: remap any shared/detached/sliced `inference_mode` rings on already-active co-owners!
    for orig, attrs in already_active_qkv:
        for attr in attrs:
            _remap_inf_ring_on_mod(orig, attr, remapped, kept_inf, zero_init=False)
    return count


def reset_wave7_amax_rings(model: nn.Module) -> int:
    """Reset all Wave 7A / native S14 QKV+O `amax_ring` buffers so next step re-seeds exact post-RHT amaxes."""
    count = 0
    raw = _unwrap_root_wrapper(model)
    remapped: dict[Any, Any] = {}
    kept_inf: list[torch.Tensor] = []
    for orig in _iter_unique_orig_modules(raw):
        for attr in ("_wave7_qkv_amax_ring", "_wave7_salience_wq_amax_ring", "_nvfp4_qkv_amax_ring", "_nvfp4_salience_wq_amax_ring"):
            if _reset_qkv_or_mlp_ring_on_mod(orig, attr, is_qkv=True, remapped_inf=remapped, kept_inf=kept_inf):
                count += 1
    return count


def reset_all_nvfp4_amax_rings(model: nn.Module) -> dict[str, int]:
    """Unified `[P0-4]` reset for BOTH Wave 6A/native MLP AND Wave 7A/native `Q1` QKV+O `amax_ring` buffers."""
    mlp_count = 0
    qkv_count = 0
    raw = _unwrap_root_wrapper(model)
    remapped: dict[Any, Any] = {}
    kept_inf: list[torch.Tensor] = []
    for orig in _iter_unique_orig_modules(raw):
        for attr in ("_nvfp4_wave6_amax_ring", "_nvfp4_amax_ring"):
            if _reset_qkv_or_mlp_ring_on_mod(orig, attr, is_qkv=False, remapped_inf=remapped, kept_inf=kept_inf):
                mlp_count += 1
        for qattr in ("_wave7_qkv_amax_ring", "_wave7_salience_wq_amax_ring", "_nvfp4_qkv_amax_ring", "_nvfp4_salience_wq_amax_ring"):
            if _reset_qkv_or_mlp_ring_on_mod(orig, qattr, is_qkv=True, remapped_inf=remapped, kept_inf=kept_inf):
                qkv_count += 1
    return {"mlp_rings_reset": mlp_count, "qkv_rings_reset": qkv_count, "total": mlp_count + qkv_count}


def set_all_nvfp4_enabled(model: nn.Module, enabled: bool) -> dict[str, int]:
    """Unified `[P0-4]` toggle for BOTH NVFP4 MLPs (`nvfp4_active`/`_nvfp4_active`) AND `Q1` QKV+O (`nvfp4_qkv_active`)."""
    en = bool(enabled)
    mlp_toggled = 0
    raw = _unwrap_root_wrapper(model)
    remapped: dict[Any, Any] = {}
    kept_inf: list[torch.Tensor] = []
    already_active_mlp: list[nn.Module] = []
    for orig in _iter_unique_orig_modules(raw):
        if isinstance(orig, NVFP4ReLU2MLP) or (
            hasattr(orig, "nvfp4_active") and not isinstance(orig, _Wave7BlockMixin) and not getattr(orig, "_nvfp4_enabled", False)
        ):
            was_en = bool(getattr(orig, "nvfp4_active", True))
            if en and (not was_en):
                for attr in ("_nvfp4_wave6_amax_ring", "_nvfp4_amax_ring"):
                    _reset_qkv_or_mlp_ring_on_mod(orig, attr, is_qkv=False, remapped_inf=remapped, kept_inf=kept_inf)
            elif en:
                already_active_mlp.append(orig)
            orig.nvfp4_active = en  # type: ignore[attr-defined]
            mlp_toggled += 1
        elif getattr(orig, "_nvfp4_enabled", False):
            was_en = bool(getattr(orig, "_nvfp4_active", True))
            if en and (not was_en):
                for attr in ("_nvfp4_wave6_amax_ring", "_nvfp4_amax_ring"):
                    _reset_qkv_or_mlp_ring_on_mod(orig, attr, is_qkv=False, remapped_inf=remapped, kept_inf=kept_inf)
            elif en:
                already_active_mlp.append(orig)
            orig._nvfp4_active = en  # type: ignore[attr-defined]
            mlp_toggled += 1
    qkv_toggled = set_wave7_nvfp4_qkv_enabled(model, en, _remapped_inf=remapped, _kept_inf=kept_inf)
    for orig in already_active_mlp:
        for attr in ("_nvfp4_wave6_amax_ring", "_nvfp4_amax_ring"):
            _remap_inf_ring_on_mod(orig, attr, remapped, kept_inf, zero_init=False)
    return {"mlp_toggled": mlp_toggled, "qkv_toggled": qkv_toggled, "total": mlp_toggled + qkv_toggled}


def unpatch_trunk_crossblock_l2_q1(model: nn.Module) -> dict[str, int]:
    """Cleanly restore all Wave 7A blocks & mixers to their exact pre-patch classes/methods and drop transient buffers."""
    raw: nn.Module = _unwrap_root_wrapper(model)

    blocks_restored = 0
    mixers_restored = 0
    mlps_restored = 0

    primary_mods = list(_iter_unique_orig_modules(raw))
    primary_ids = {id(m) for m in primary_mods}

    def _iter_with_dp_replicas() -> list[Any]:
        base = list(primary_mods)
        seen = set(primary_ids)
        queue = list(base)
        while queue:
            cur = queue.pop()
            try:
                reps = _W7_DP_REPLICAS.pop(cur, None)
            except TypeError:
                reps = None
            if reps is not None:
                for r in list(reps):
                    if id(r) not in seen:
                        seen.add(id(r))
                        base.append(r)
                        queue.append(r)
            if hasattr(cur, "_wave7_orig_mlp_state") or hasattr(cur, "_wave7_pre_gate_blk_state"):
                try:
                    w6_reps = _W6_DP_REPLICAS.pop(cur, None)
                except TypeError:
                    w6_reps = None
                if w6_reps is not None:
                    for wr in list(w6_reps):
                        if id(wr) not in seen:
                            seen.add(id(wr))
                            base.append(wr)
                            queue.append(wr)
        return base

    def _maybe_unhook_wo(wo: Any) -> None:
        if wo is not None and getattr(wo, "_wave7_wo_hooked", False):
            if _w7_restore_orig(wo, "forward", wo._orig_wave7_wo_fwd, _w7_wo_forward):  # type: ignore[attr-defined]
                delattr(wo, "_orig_wave7_wo_fwd")
                delattr(wo, "_wave7_wo_hooked")
                _w7_remove_dp_replicate(wo)

    for orig in _iter_with_dp_replicas():
        is_primary = id(orig) in primary_ids
        if getattr(orig, "_wave7_wo_hooked", False) and not is_primary:
            _maybe_unhook_wo(orig)
        if type(orig) in (Wave7NativeHybridBlock, Wave7LabHybridBlock, Wave7LabAsymKVHybridBlock):
            had_pre_qkv = bool(getattr(orig, "_wave7_had_preexisting_qkv_ring", False))
            if not had_pre_qkv:
                ring = orig._buffers.pop("_wave7_qkv_amax_ring", None)
                if isinstance(ring, torch.Tensor) and _is_real_eager_tensor(ring):
                    _evict_all_ring_host_state(ring)
            had_pre_sal_wq = bool(getattr(orig, "_wave7_had_preexisting_salience_wq_ring", False))
            if not had_pre_sal_wq:
                sring = orig._buffers.pop("_wave7_salience_wq_amax_ring", None)
                if isinstance(sring, torch.Tensor) and _is_real_eager_tensor(sring):
                    _evict_all_ring_host_state(sring)
            pre_qkv_attrs = getattr(orig, "_wave7_preexisting_qkv_attrs", None)
            pre_gate = getattr(orig, "_wave7_pre_gate_blk_state", None)
            prev_cls = pre_gate["cls"] if pre_gate is not None else getattr(orig, "_orig_wave7_blk_cls", VOSHybridBlock)
            _pop_w7_dp_rep_entry(orig)
            orig.__class__ = prev_cls
            if pre_gate is not None:
                if pre_gate["had_orig_wave6_blk_cls"]:
                    orig._orig_wave6_blk_cls = pre_gate["orig_wave6_blk_cls"]  # type: ignore[attr-defined]
                elif hasattr(orig, "_orig_wave6_blk_cls"):
                    delattr(orig, "_orig_wave6_blk_cls")
                delattr(orig, "_wave7_pre_gate_blk_state")
            for attr in (
                "_orig_wave7_blk_cls", "_wave7_had_preexisting_qkv_ring", "_wave7_had_preexisting_salience_wq_ring",
                "_wave7_preexisting_qkv_attrs",
                "_wave7_q1_qkv_allowed", "_nvfp4_qkv_active", "nvfp4_qkv_active", "_wave7_prev_eff_q1_enabled",
                "_wave7_nvfp4_min_m", "_wave7_use_rht", "_wave7_use_bwd_sr",
                "_wave7_delayed_amax", "_wave7_qkv_headrooms", "_wave7_ring_rotated_this_step",
                "_w7_is_dp_replica", "_w7_dp_root_ref",
            ):
                if attr in orig.__dict__:
                    del orig.__dict__[attr]
            if isinstance(pre_qkv_attrs, dict):
                for attr_k, (existed, val) in pre_qkv_attrs.items():
                    if existed:
                        orig.__dict__[attr_k] = val
            if is_primary:
                blocks_restored += 1

        if hasattr(orig, "_wave7_orig_mlp_state"):
            st = orig._wave7_orig_mlp_state  # type: ignore[attr-defined]
            delattr(orig, "_wave7_orig_mlp_state")
            _pop_w6_dp_rep_entry(orig)
            orig.__class__ = st["cls"]
            if not st["had_ring"]:
                mlp_ring = orig._buffers.pop("_nvfp4_amax_ring", None)
                if isinstance(mlp_ring, torch.Tensor) and _is_real_eager_tensor(mlp_ring):
                    _evict_all_ring_host_state(mlp_ring)
            if not st.get("had_wave6_ring", False):
                w6_ring = orig._buffers.pop("_nvfp4_wave6_amax_ring", None)
                if isinstance(w6_ring, torch.Tensor) and _is_real_eager_tensor(w6_ring):
                    _evict_all_ring_host_state(w6_ring)
            for attr_k, (existed, val) in st["attrs"].items():
                if existed:
                    orig.__dict__[attr_k] = val
                elif attr_k in orig.__dict__:
                    del orig.__dict__[attr_k]
            if hasattr(orig, "_wave7_gated_native_nvfp4"):
                delattr(orig, "_wave7_gated_native_nvfp4")
            orig.__dict__.pop("_w6_is_dp_replica", None)
            orig.__dict__.pop("_w6_dp_root_ref", None)
            if is_primary:
                mlps_restored += 1

        if getattr(orig, "_wave7_hyena_wo_patched", False):
            if _w7_restore_orig(orig, "_forward_from_qkv", orig._orig_wave7_hyena_post_qkv, _wave7_hyena_post_qkv):  # type: ignore[attr-defined]
                for attr in ("_orig_wave7_hyena_post_qkv", "_wave7_hyena_wo_patched", "_wave7_parent_blk_ref"):
                    if hasattr(orig, attr):
                        delattr(orig, attr)
                _w7_remove_dp_replicate(orig)
                _maybe_unhook_wo(getattr(orig, "wo", None))
                if is_primary:
                    mixers_restored += 1
        elif getattr(orig, "_wave7_gdn2_wo_patched", False):
            if _w7_restore_orig(orig, "_forward_from_qkv", orig._orig_wave7_gdn2_post_qkv, _wave7_gdn2_post_qkv):  # type: ignore[attr-defined]
                for attr in ("_orig_wave7_gdn2_post_qkv", "_wave7_gdn2_wo_patched", "_wave7_parent_blk_ref"):
                    if hasattr(orig, attr):
                        delattr(orig, attr)
                _w7_remove_dp_replicate(orig)
                _maybe_unhook_wo(getattr(orig, "wo", None))
                if is_primary:
                    mixers_restored += 1
        elif getattr(orig, "_wave7_yaad_wo_patched", False):
            if _w7_restore_orig(orig, "_forward_from_qkv", orig._orig_wave7_yaad_post_qkv, _wave7_yaad_post_qkv):  # type: ignore[attr-defined]
                for attr in ("_orig_wave7_yaad_post_qkv", "_wave7_yaad_wo_patched", "_wave7_parent_blk_ref"):
                    if hasattr(orig, attr):
                        delattr(orig, attr)
                _w7_remove_dp_replicate(orig)
                _maybe_unhook_wo(getattr(orig, "wo", None))
                if is_primary:
                    mixers_restored += 1
        elif getattr(orig, "_wave7_fa3d_wo_patched", False):
            if _w7_restore_orig(orig, "_run_out_proj", orig._orig_wave7_run_out_proj, _wave7_fa3d_run_out_proj):  # type: ignore[attr-defined]
                for attr in ("_orig_wave7_run_out_proj", "_wave7_fa3d_wo_patched", "_wave7_parent_blk_ref"):
                    if hasattr(orig, attr):
                        delattr(orig, attr)
                _w7_remove_dp_replicate(orig)
                if is_primary:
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
