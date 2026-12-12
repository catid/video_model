"""Native Zero-Subclass Blackwell `S14` (`L2` Cross-Block Deferred Residual + `Q1` Interior `NVFP4` Shared-QKV/O).

Lean native Gen 8B production port of `S14` (`L2 + Q1`) for `8x NVIDIA B300 SXM6 AC sm_103`:
  - **Tier 1 (`L2` — Pure Lossless):**
    1. 1-stage coalesced-`uint32` `(Add+)RMSNorm1 + Dual-Axis SWIZZLE_32_4_4 MXFP8`
       (`_wave7_rmsnorm_mxfp8_1stage_u32_kernel`, `4x` fewer scale stores than byte-wise scatter).
    2. Fused `(Add+)RMSNorm1 + Shared-QKV MXFP8` (`fused_add_rmsnorm_shared_qkv_mxfp8`) and
       `(Add+)RMSNorm1 + AsymKV-FA3D MXFP8` (`fused_add_rmsnorm_asym_kv_qkv_mxfp8`) with fused
       zero-atomic AsymKV unpool-gather + cross-block `dsum` residual backward
       (`_wave7_rmsnorm_bwd_asym_kv_dsum_kernel`).
    3. 1-pass fused `cat([regs, x + res], dim=1)` (`fused_add_cat_prefix`) eliminating `H -> G/A/Y`
       register-transition HBM round-trips (zero-kernel view backward).
  - **Tier 2 (`Q1` — Interior `blocks[1..n_blocks-2]` Blackwell `sm_103` NVFP4 QKV/O):**
    1. Zero-pass `(Add+)RMSNorm1 + Shared-QKV NVFP4` (`fused_add_rmsnorm_shared_qkv_nvfp4`) with
       1-launch packed-3 `WQKV`/`DQKV` (`_wave7_nvfp4_batched3_128x128_kernel`) enabling 1-GEMM
       `wgrad [3*N, D]` + 1-GEMM `dgrad [M, D]` and clean partial-grad unpack fallback.
    2. §5.1 Hybrid `AsymKV-FA3D` (`fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8`): `wq` in zero-pass
       NVFP4 while pooled `wk`/`wv` remain strictly MXFP8.
    3. 1-launch strided `BHLD -> BLC` single-load `128x128` `Q64` RHT Dual-Axis NVFP4 `FA3D` `wo`
       (`fused_bhld_out_proj_nvfp4`, zero `.transpose(1,2).contiguous()` copy) and standalone
       zero-`amax` NVFP4 linear `nvfp4_linear_q1` for `HyenaND3D`/`GDN2`/`YaadETTT` `wo`.
  - **Production DDP & Lifecycle Guarantees:**
    - ZERO monkey-patching, ZERO class mutation, ZERO bound-method patching, ZERO duplicate
      SR counters or duplicate Triton kernels (imports shared SR PRNG, `_RING_SEEDED_MASK`,
      `amax_ring` rotation, single-load quantizer, and `_SECOND_OPT_NVFP4_AUTOCAST_LIB` directly
      from `second_opt.vos.nvfp4_mlp`).
    - All custom ops live under `second_opt::s14_*` with stride-exact non-aliasing `register_fake`
      and public `AutocastCUDA` preserving FP32 norm weights.
    - `[P1-1]` `need_bwd` guard in all 4 NVFP4 autograd classes guarantees `torch.no_grad()` / eval
      NEVER mutates `amax_ring`; checkpoint-recompute guard guarantees single rotation per step.
    - Exact FP32 `dw` accumulation for FP32 master weights (`#697` §3.1) and `2.50x` gradient
      headroom (`DEFAULT_QKV_HEADROOMS`) for `50/50` `T=16 <-> T=8` interleave safety.
"""

from __future__ import annotations

import math
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.fp8_fused import (
    _asym_kv_pool_mxfp8_quant_v1,
    _resolve_cuda_compute_dtype,
    _rmsnorm_bwd_asym_kv_v1,
    _rmsnorm_bwd_multi_v1,
    can_use_fused_rmsnorm_asym_qkv,
    can_use_fused_rmsnorm_qkv,
    has_module_hooks,
)
from second_opt.vos.fp8_linear import (
    FP8_E4M3_MAX,
    FP8Linear,
    _ceil_div,
    _mxfp8_scaled_mm_fast,
    _pad_up,
    _quantize_mxfp8_axis_pytorch,
    quantize_mxfp8_swizzled,
)
from second_opt.vos.nvfp4_mlp import (
    NVFP4_MAX_PRODUCT,
    NVFP4_RING_SLOTS,
    _HAS_TRITON,
    _RING_FINALIZERS,
    _RING_SEEDED_MASK,
    _RING_TOKENS,
    _SECOND_OPT_NVFP4_AUTOCAST_LIB,
    _advance_gpu_sr_seed,
    _ceil_e4m3_torch,
    _ckpt_pop,
    _ckpt_record,
    _fwd_col_sr,
    _rtn_occupancy_kw,
    _cleanup_ring_key,
    _e4m3_ceil,
    _finite_abs,
    _float_to_pos_i32,
    _get_gpu_sr_seed_buf,
    _is_blackwell_cuda,
    _is_checkpoint_first_pass,
    _is_checkpoint_recomputing,
    _is_effective_grad_enabled,
    _is_ring_site_seeded,
    _launch_single_load_cuda,
    _mark_ring_site_seeded,
    _next_sr_seed,
    _RING_CKPT_REPLAY,
    _RMSNORM_CKPT_SEED_REPLAY,
    _ring_key,
    _nvfp4_fused_amax_kernel,
    _nvfp4_quant_dual_auto_sr_v1,
    _nvfp4_quant_dual_v1,
    _nvfp4_rotate_amax_ring_v1,
    _nvfp4_scaled_mm_fast,
    _nvfp4_single_load_128x128_kernel,
    _nvfp4_single_load_delayed_v1,
    _nvfp4_single_load_pytorch_impl,
    _pack128x4_fp8_to_u32,
    _quant_e2m1_pack64_u16,
    _quantize_e2m1_rtn_pytorch,
    _quantize_e2m1_sr_pytorch,
    _ring_key,
    _rotate_amax_ring_kernel,
    _to_blocked_e4m3_reference,
    get_rht16_matrix,
    get_rht64_block_diag_bf16,
)

if _HAS_TRITON:
    import triton
    import triton.language as tl

    from second_opt.vos.fp8_fused import _rmsnorm_bwd_multi_kernel
    from second_opt.vos.fp8_linear import (
        _exec_mxfp8_quant_swizzled as _fp8_exec_mxfp8_quant_swizzled,
        _mxfp8_quant_swizzled_kernel,
    )
else:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _rmsnorm_bwd_multi_kernel = None  # type: ignore[assignment]
    _mxfp8_quant_swizzled_kernel = None  # type: ignore[assignment]
    _fp8_exec_mxfp8_quant_swizzled = None  # type: ignore[assignment]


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
    1.50,  # 8: O_IN (FA3D BHLD / mixer o_flat)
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
    with torch.inference_mode(False):  # G18-C: never cache an inference tensor
        ring = torch.zeros((NVFP4_QKV_RING_NUM_SITES, NVFP4_RING_SLOTS), device=device, dtype=torch.int32)
    key = _ring_key(ring)
    old_fin = _RING_FINALIZERS.pop(key, None)
    if old_fin is not None:
        old_fin.detach()
    _RING_SEEDED_MASK.pop(key, None)
    token = object()
    _RING_TOKENS[key] = token
    _RING_FINALIZERS[key] = weakref.finalize(ring, _cleanup_ring_key, key, token)
    return ring


def _cast_cuda_autocast_fp(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dtype=dt) if (t.is_cuda and t.is_floating_point() and t.dtype != dt) else t


def _mxfp8_scaled_mm(
    a_fp8: torch.Tensor,
    sa: torch.Tensor,
    b_fp8_t: torch.Tensor,
    sb: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return _mxfp8_scaled_mm_fast(a_fp8, b_fp8_t, sa, sb, output_dtype=output_dtype)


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
        with torch.inference_mode(False):  # G18-C: never cache an inference tensor
            t = torch.empty((0,), device=device, dtype=dtype)
        _EMPTY_SENTINELS[key] = t
    return t


_ENABLE_FAST_TRITON_LAUNCH: bool = True
_TRITON_CK_CACHE: dict[Any, tuple[Any, Any, Any]] = {}


def _has_triton_hooks() -> bool:
    """True iff Triton runtime debug/interpret mode or any launch enter/exit hook is installed."""
    if not _HAS_TRITON or triton is None:
        return True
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
    """Zero-binder Triton C-launcher fast path with automatic standard Triton launch fallback (`[P1-3]`)."""
    if _ENABLE_FAST_TRITON_LAUNCH and not torch.compiler.is_compiling() and not _has_triton_hooks():
        entry = _TRITON_CK_CACHE.get(cache_key)
        if entry is not None:
            run_fn, fn_handle, packed_meta = entry
            g0 = grid[0]
            g1 = grid[1] if len(grid) > 1 else 1
            g2 = grid[2] if len(grid) > 2 else 1
            run_fn(
                g0,
                g1,
                g2,
                torch.cuda.current_stream(device).cuda_stream,
                fn_handle,
                packed_meta,
                None,
                None,
                None,
                *runtime_args,
            )
            return
        ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
        if (
            ck is not None
            and hasattr(ck, "run")
            and hasattr(ck, "function")
            and hasattr(ck, "packed_metadata")
        ):
            _TRITON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata)
        return
    jit_fn[grid](*runtime_args, **constexpr_kwargs)


def _use_eager_fastpath(t: torch.Tensor) -> bool:
    """True iff `t` is a real eager CUDA Tensor/Parameter (not FakeTensor/Proxy/torch.compile)."""
    return (
        _HAS_TRITON
        and t.is_cuda
        and (not torch.compiler.is_compiling())
        and (type(t) is torch.Tensor or type(t) is nn.Parameter)
    )


# =============================================================================
# 1. Pure Triton 3.9 Kernels (SMEM <= 41 KB << 99 KB, 0 Register Spills)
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
                w_amax = tl.max(_finite_abs(wv), axis=0)
            else:
                for d0 in range(0, D, BLOCK_D):
                    d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                    wv = tl.load(w_ptr + d_offs, mask=d_offs < D64, other=0.0).to(tl.float32)
                    w_amax = tl.maximum(w_amax, tl.max(_finite_abs(wv), axis=0))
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
        """Stage 2 (`Q1`): Single-load `128x128` RMSNorm (+ optional BF16 `y` for `GDN2`/`Yaad`) + `Q64` RHT Dual-Axis NVFP4!"""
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
            idx16 = tl.arange(0, 16).to(tl.int64)
            Q16 = tl.load(q64_ptr + idx16[:, None] * 64 + idx16[None, :]).to(tl.bfloat16)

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
            vr0 = tl.reshape(tl.dot(tl.reshape(v0_src, (512, 16)), Q16, out_dtype=tl.float32), (128, 64)) if USE_RHT else v0_src
            v3d0 = tl.reshape(vr0, (128, 4, 16))
            bm0 = tl.max(_finite_abs(v3d0), axis=2)
            sb0 = _e4m3_ceil(tl.clamp(bm0 * inv_6s_row, 0.0, 448.0))
            se0 = sb0.to(tl.float32) * s_glob_row
            ie0 = tl.where(se0 > 0.0, 1.0 / se0, 0.0)
            c16_0 = ca0 * 16 + tl.arange(0, 16).to(tl.int64)
            tl.store(
                q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_0[None, :],
                _quant_e2m1_pack64_u16(
                    tl.reshape(v3d0 * ie0[:, :, None], (128, 64)),
                    z_u32,
                    z_u32,
                    USE_SR=False,
                    USE_PTX=USE_PTX,
                ),
                mask=r_out_mask[:, None] & (c16_0[None, :] < c_u16_stride),
            )
            tl.store(s_row_u32_ptr + (tile_r * nc64 + ca0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb0))

            if ca1 < nc64:
                vr1 = tl.reshape(tl.dot(tl.reshape(v1_src, (512, 16)), Q16, out_dtype=tl.float32), (128, 64)) if USE_RHT else v1_src
                v3d1 = tl.reshape(vr1, (128, 4, 16))
                bm1 = tl.max(_finite_abs(v3d1), axis=2)
                sb1 = _e4m3_ceil(tl.clamp(bm1 * inv_6s_row, 0.0, 448.0))
                se1 = sb1.to(tl.float32) * s_glob_row
                ie1 = tl.where(se1 > 0.0, 1.0 / se1, 0.0)
                c16_1 = ca1 * 16 + tl.arange(0, 16).to(tl.int64)
                tl.store(
                    q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(v3d1 * ie1[:, :, None], (128, 64)),
                        z_u32,
                        z_u32,
                        USE_SR=False,
                        USE_PTX=USE_PTX,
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
                vt_top_f = vt_top.to(tl.float32)
                vt_top_clean = tl.where(tl.abs(vt_top_f) <= 3.4028234663852886e38, vt_top_f, 0.0)
                vc0 = (
                    tl.reshape(tl.dot(tl.reshape(vt_top_clean.to(tl.bfloat16), (512, 16)), Q16, out_dtype=tl.float32), (128, 64))
                    if USE_RHT
                    else vt_top_clean
                )
                c3d0 = tl.reshape(vc0, (128, 4, 16))
                bmc0 = tl.max(_finite_abs(c3d0), axis=2)
                sbc0 = _e4m3_ceil(tl.clamp(bmc0 * inv_6s_col, 0.0, 448.0))
                sec0 = sbc0.to(tl.float32) * s_glob_col
                iec0 = tl.where(sec0 > 0.0, 1.0 / sec0, 0.0)
                r16_0 = ra0 * 16 + tl.arange(0, 16).to(tl.int64)
                offs_c0 = (c128[:, None] * r_u16_stride + r16_0[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_0[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d0 * iec0[:, :, None], (128, 64)),
                        sr_col_u32,
                        offs_c0,
                        USE_SR=SR_COL,
                        USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_0[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

            ra1 = tile_r * 2 + 1
            if ra1 < nr64:
                vt_bot_f = vt_bot.to(tl.float32)
                vt_bot_clean = tl.where(tl.abs(vt_bot_f) <= 3.4028234663852886e38, vt_bot_f, 0.0)
                vc1 = (
                    tl.reshape(tl.dot(tl.reshape(vt_bot_clean.to(tl.bfloat16), (512, 16)), Q16, out_dtype=tl.float32), (128, 64))
                    if USE_RHT
                    else vt_bot_clean
                )
                c3d1 = tl.reshape(vc1, (128, 4, 16))
                bmc1 = tl.max(_finite_abs(c3d1), axis=2)
                sbc1 = _e4m3_ceil(tl.clamp(bmc1 * inv_6s_col, 0.0, 448.0))
                sec1 = sbc1.to(tl.float32) * s_glob_col
                iec1 = tl.where(sec1 > 0.0, 1.0 / sec1, 0.0)
                r16_1 = ra1 * 16 + tl.arange(0, 16).to(tl.int64)
                offs_c1 = (c128[:, None] * r_u16_stride + r16_1[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d1 * iec1[:, :, None], (128, 64)),
                        sr_col_u32,
                        offs_c1,
                        USE_SR=SR_COL,
                        USE_PTX=USE_PTX,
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
        sr_seed_ptr,                                 # [1] int32 per-device GPU SR seed buffer (used when USE_GPU_SEED=True)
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
        AMAX_DIRECT: tl.constexpr = False,
    ):
        """1-launch packed-3 `128x128` Dual-Axis `Q64` RHT NVFP4 quant enabling 1-GEMM `wgrad` & 1-GEMM `dgrad`!"""
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)
        m_id = tl.program_id(2)
        m_id64 = m_id.to(tl.int64)

        x_ptr = tl.where(m_id == 0, x0_ptr, tl.where(m_id == 1, x1_ptr, x2_ptr))
        if AMAX_DIRECT:
            amax_in_ptr = amax_ring_ptr
            next_amax_ptr = amax_ring_ptr
        else:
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
            idx16 = tl.arange(0, 16).to(tl.int64)
            Q16 = tl.load(q64_ptr + idx16[:, None] * 64 + idx16[None, :]).to(tl.bfloat16)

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
        # [GB-P1-5 / A01] Round FP32 master weights to BF16 in-register on PACK_MODE==0 even when USE_RHT=False
        # so ZeRO-1 owner & 7 BF16 peers match bit-for-bit, while preserving FP32 grads on PACK_MODE==1!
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

            vr0 = tl.reshape(tl.dot(tl.reshape(v0_src, (512, 16)), Q16, out_dtype=tl.float32), (128, 64)) if USE_RHT else v0_src.to(tl.float32)
            v3d0 = tl.reshape(vr0, (128, 4, 16))
            bm0 = tl.max(_finite_abs(v3d0), axis=2)
            if TRACK_NEXT_AMAX:
                bm_acc = tl.maximum(bm_acc, bm0)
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
                    sr_u32,
                    offs_r0,
                    USE_SR=USE_SR,
                    USE_PTX=USE_PTX,
                ),
                mask=r_out_mask[:, None] & (c16_0[None, :] < c_u16_stride),
            )
            tl.store(sr_base + (tile_r * nc_out + ca0_g) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb0))

            if ca1 < nc64:
                vr1 = tl.reshape(tl.dot(tl.reshape(v1_src, (512, 16)), Q16, out_dtype=tl.float32), (128, 64)) if USE_RHT else v1_src.to(tl.float32)
                v3d1 = tl.reshape(vr1, (128, 4, 16))
                bm1 = tl.max(_finite_abs(v3d1), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, bm1)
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
                        sr_u32,
                        offs_r1,
                        USE_SR=USE_SR,
                        USE_PTX=USE_PTX,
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
                vt_top_f = vt_top.to(tl.float32)
                vt_top_clean = tl.where(tl.abs(vt_top_f) <= 3.4028234663852886e38, vt_top_f, 0.0)
                vc0 = (
                    tl.reshape(tl.dot(tl.reshape(vt_top_clean.to(tl.bfloat16), (512, 16)), Q16, out_dtype=tl.float32), (128, 64))
                    if USE_RHT
                    else vt_top_clean
                )
                c3d0 = tl.reshape(vc0, (128, 4, 16))
                bmc0 = tl.max(_finite_abs(c3d0), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, bmc0)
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
                        sr_col_u32,
                        offs_c0,
                        USE_SR=(USE_SR or SR_COL),
                        USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_0[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tc_out * nr_out + ra0_g) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

            ra1 = tile_r * 2 + 1
            if ra1 < nr64:
                vt_bot_f = vt_bot.to(tl.float32)
                vt_bot_clean = tl.where(tl.abs(vt_bot_f) <= 3.4028234663852886e38, vt_bot_f, 0.0)
                vc1 = (
                    tl.reshape(tl.dot(tl.reshape(vt_bot_clean.to(tl.bfloat16), (512, 16)), Q16, out_dtype=tl.float32), (128, 64))
                    if USE_RHT
                    else vt_bot_clean
                )
                c3d1 = tl.reshape(vc1, (128, 4, 16))
                bmc1 = tl.max(_finite_abs(c3d1), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, bmc1)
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
                        sr_col_u32,
                        offs_c1,
                        USE_SR=(USE_SR or SR_COL),
                        USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_1[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tc_out * nr_out + ra1_g) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc1))

        if TRACK_NEXT_AMAX:
            tmax = tl.max(tl.max(bm_acc, axis=1), axis=0)
            safe_max = tl.where(tmax <= 3.4028234663852886e38, tmax, 0.0)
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
        """1-pass fused `cat([regs, x + res], dim=1)` eliminating H->G/A/Y materialization round-trips."""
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
        sr_seed_ptr,            # [1] int32 GPU SR seed buffer (read when USE_GPU_SEED=True)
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
        amax_raw = tl.cast(tl.load(amax_i32_ptr), tl.float32, bitcast=True)
        if IS_DELAYED:
            s_glob = tl.where(amax_raw > 0.0, tl.maximum(amax_raw * scale_mult, 1e-12), 1.0 / 6.0)
        else:
            s_glob = tl.maximum(amax_raw * scale_mult, 1e-12)
        if tile_r == 0 and tile_c == 0:
            tl.store(s_global_ptr, s_glob)
        inv_6_sglob = 1.0 / (6.0 * s_glob)

        idx64 = tl.arange(0, 64)
        if USE_RHT:
            idx16 = tl.arange(0, 16)
            Q16 = tl.load(q64_ptr + idx16[:, None] * 64 + idx16[None, :]).to(tl.bfloat16)

        outer128_i32 = tl.arange(0, 128)
        swiz_u32 = (outer128_i32 % 32) * 4 + (outer128_i32 // 32)

        r128 = tile_r * 128 + outer128_i32.to(tl.int64)
        r_mask = r128 < M64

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
        v0_src = val0.to(tl.bfloat16) if USE_RHT else val0.to(tl.float32)
        val1 = tl.load(attn_ptr + row_base[:, None] + h1 * sh64 + d1[None, :], mask=m1, other=0.0)
        v1_src = val1.to(tl.bfloat16) if USE_RHT else val1.to(tl.float32)

        bm_acc = tl.zeros((128, 4), dtype=tl.float32)

        if NEED_ROW:
            c_u16_stride = C64 // 4
            r_out_mask = r128 < Mp64
            sr_u32 = tl.full((), sr_seed, tl.uint32)
            if USE_GPU_SEED and USE_SR:
                sr_u32 = sr_u32 ^ tl.load(sr_seed_ptr).to(tl.uint32)
            vr0 = tl.reshape(tl.dot(tl.reshape(v0_src, (512, 16)), Q16, out_dtype=tl.float32), (128, 64)) if USE_RHT else v0_src
            v3d0 = tl.reshape(vr0, (128, 4, 16))
            bm0 = tl.max(_finite_abs(v3d0), axis=2)
            if TRACK_NEXT_AMAX:
                bm_acc = tl.maximum(bm_acc, bm0)
            sb0 = _e4m3_ceil(tl.clamp(bm0 * inv_6_sglob, 0.0, 448.0))
            se0 = sb0.to(tl.float32) * s_glob
            ie0 = tl.where(se0 > 0.0, 1.0 / se0, 0.0)
            c16_0 = ca0 * 16 + tl.arange(0, 16)
            offs_r0 = (r128[:, None] * c_u16_stride + c16_0[None, :]).to(tl.uint32)
            tl.store(
                q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_0[None, :],
                _quant_e2m1_pack64_u16(
                    tl.reshape(v3d0 * ie0[:, :, None], (128, 64)),
                    sr_u32,
                    offs_r0,
                    USE_SR=USE_SR,
                    USE_PTX=USE_PTX,
                ),
                mask=r_out_mask[:, None] & (c16_0[None, :] < c_u16_stride),
            )
            tl.store(s_row_u32_ptr + (tile_r * nc64 + ca0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb0))

            if ca1 < nc64:
                vr1 = tl.reshape(tl.dot(tl.reshape(v1_src, (512, 16)), Q16, out_dtype=tl.float32), (128, 64)) if USE_RHT else v1_src
                v3d1 = tl.reshape(vr1, (128, 4, 16))
                bm1 = tl.max(_finite_abs(v3d1), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, bm1)
                sb1 = _e4m3_ceil(tl.clamp(bm1 * inv_6_sglob, 0.0, 448.0))
                se1 = sb1.to(tl.float32) * s_glob
                ie1 = tl.where(se1 > 0.0, 1.0 / se1, 0.0)
                c16_1 = ca1 * 16 + tl.arange(0, 16)
                offs_r1 = (r128[:, None] * c_u16_stride + c16_1[None, :]).to(tl.uint32)
                tl.store(
                    q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(v3d1 * ie1[:, :, None], (128, 64)),
                        sr_u32,
                        offs_r1,
                        USE_SR=USE_SR,
                        USE_PTX=USE_PTX,
                    ),
                    mask=r_out_mask[:, None] & (c16_1[None, :] < c_u16_stride),
                )
                tl.store(s_row_u32_ptr + (tile_r * nc64 + ca1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb1))

        if NEED_COL:
            r_u16_stride = Mp64 // 4
            c128 = tile_c * 128 + outer128_i32.to(tl.int64)
            c_mask = c128 < C64
            sr_col_base = tl.full((), sr_seed, tl.uint32)
            if USE_GPU_SEED and (USE_SR or SR_COL):
                sr_col_base = sr_col_base ^ tl.load(sr_seed_ptr).to(tl.uint32)
            sr_col_u32 = sr_col_base ^ tl.full((), 0x5A5A5A5A, tl.uint32)
            v0_top, v0_bot = tl.split(tl.permute(tl.reshape(v0_src, (2, 64, 64)), (1, 2, 0)))
            v1_top, v1_bot = tl.split(tl.permute(tl.reshape(v1_src, (2, 64, 64)), (1, 2, 0)))

            ra0 = tile_r * 2
            if ra0 < nr64:
                vt_top = tl.reshape(tl.permute(tl.join(tl.trans(v0_top), tl.trans(v1_top)), (2, 0, 1)), (128, 64))
                vt_top_f = vt_top.to(tl.float32)
                vt_top_clean = tl.where(tl.abs(vt_top_f) <= 3.4028234663852886e38, vt_top_f, 0.0)
                vc0 = (
                    tl.reshape(tl.dot(tl.reshape(vt_top_clean.to(tl.bfloat16), (512, 16)), Q16, out_dtype=tl.float32), (128, 64))
                    if USE_RHT
                    else vt_top_clean
                )
                c3d0 = tl.reshape(vc0, (128, 4, 16))
                bmc0 = tl.max(_finite_abs(c3d0), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, bmc0)
                sbc0 = _e4m3_ceil(tl.clamp(bmc0 * inv_6_sglob, 0.0, 448.0))
                sec0 = sbc0.to(tl.float32) * s_glob
                iec0 = tl.where(sec0 > 0.0, 1.0 / sec0, 0.0)
                r16_0 = ra0 * 16 + tl.arange(0, 16)
                offs_c0 = (c128[:, None] * r_u16_stride + r16_0[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_0[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d0 * iec0[:, :, None], (128, 64)),
                        sr_col_u32,
                        offs_c0,
                        USE_SR=(USE_SR or SR_COL),
                        USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_0[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

            ra1 = tile_r * 2 + 1
            if ra1 < nr64:
                vt_bot = tl.reshape(tl.permute(tl.join(tl.trans(v0_bot), tl.trans(v1_bot)), (2, 0, 1)), (128, 64))
                vt_bot_f = vt_bot.to(tl.float32)
                vt_bot_clean = tl.where(tl.abs(vt_bot_f) <= 3.4028234663852886e38, vt_bot_f, 0.0)
                vc1 = (
                    tl.reshape(tl.dot(tl.reshape(vt_bot_clean.to(tl.bfloat16), (512, 16)), Q16, out_dtype=tl.float32), (128, 64))
                    if USE_RHT
                    else vt_bot_clean
                )
                c3d1 = tl.reshape(vc1, (128, 4, 16))
                bmc1 = tl.max(_finite_abs(c3d1), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, bmc1)
                sbc1 = _e4m3_ceil(tl.clamp(bmc1 * inv_6_sglob, 0.0, 448.0))
                sec1 = sbc1.to(tl.float32) * s_glob
                iec1 = tl.where(sec1 > 0.0, 1.0 / sec1, 0.0)
                r16_1 = ra1 * 16 + tl.arange(0, 16)
                offs_c1 = (c128[:, None] * r_u16_stride + r16_1[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d1 * iec1[:, :, None], (128, 64)),
                        sr_col_u32,
                        offs_c1,
                        USE_SR=(USE_SR or SR_COL),
                        USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_1[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc1))

        if TRACK_NEXT_AMAX:
            tmax = tl.max(tl.max(bm_acc, axis=1), axis=0)
            safe_max = tl.where(tmax <= 3.4028234663852886e38, tmax, 0.0)
            max_i32 = tl.cast(safe_max, tl.int32, bitcast=True)
            cur_i32 = tl.load(next_amax_i32_ptr)
            tl.atomic_max(next_amax_i32_ptr, max_i32, mask=max_i32 > cur_i32)

    @triton.jit
    def _s14_mxfp8_quant_packed2_kernel(
        x0_ptr,                 # [R, C] bf16/fp32 contiguous
        x1_ptr,                 # [R, C] bf16/fp32 contiguous
        q_row_ptr,              # PACK_MODE=0: [2, R_pad, C]; PACK_MODE=1: [R_pad, 2*C] float8_e4m3fn
        s_row_u32_ptr,          # flat uint32 view of SWIZZLE_32_4_4 uint8 row scales
        q_col_t_ptr,            # PACK_MODE=0: [C, 2*R_pad]; PACK_MODE=1: [2*C, R_pad] float8_e4m3fn
        s_col_u8_ptr,           # flat uint8 view of SWIZZLE_32_4_4 uint8 col scales
        R, R_pad, C,
        num_r_tiles, num_c_tiles,
        FP8_MAX: tl.constexpr,
        PACK_MODE: tl.constexpr,  # 0 = weights [wk, wv] (R % 128 == 0), 1 = grads [dk, dv] (C % 128 == 0)
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
    ):
        """1-launch packed-2 Dual-Axis `SWIZZLE_32_4_4` MXFP8 quant (`wk/wv` weights & `dk/dv` grads)."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)
        m_id = tl.program_id(2)
        m_id64 = m_id.to(tl.int64)

        x_ptr = tl.where(m_id == 0, x0_ptr, x1_ptr)
        R64 = tl.full((), R, tl.int64)
        Rp64 = tl.full((), R_pad, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nrt64 = tl.full((), num_r_tiles, tl.int64)
        nct64 = tl.full((), num_c_tiles, tl.int64)

        tile_r = pid_r32 // 4
        r_sub = pid_r32 % 4
        r_local = tl.arange(0, 32).to(tl.int64)
        outer_c = tl.arange(0, 128).to(tl.int64)
        col_swiz_base = (outer_c % 32) * 16 + (outer_c // 32) * 4

        if PACK_MODE == 0:
            sr_tile_off = (m_id64 * nrt64 + tile_r) * nct64 + tile_c
            sc_tile_off = tile_c * (2 * nrt64) + (m_id64 * nrt64 + tile_r)
        else:
            sr_tile_off = tile_r * (2 * nct64) + (m_id64 * nct64 + tile_c)
            sc_tile_off = (m_id64 * nct64 + tile_c) * nrt64 + tile_r

        if pid_r32 * 32 >= Rp64:
            if NEED_ROW:
                tl.store(s_row_u32_ptr + sr_tile_off * 128 + r_local * 4 + r_sub, tl.zeros((32,), dtype=tl.uint32))
            if NEED_COL:
                tl.store(s_col_u8_ptr + sc_tile_off * 512 + col_swiz_base + r_sub, tl.zeros((128,), dtype=tl.uint8))
        else:
            r_offs = pid_r32 * 32 + r_local
            c_offs = tile_c * 128 + outer_c
            r_mask = r_offs < R64
            r_out_mask = r_offs < Rp64
            c_mask = c_offs < C64
            m_in = r_mask[:, None] & c_mask[None, :]
            m_out = r_out_mask[:, None] & c_mask[None, :]

            # [ASTRA-P1-9] On PACK_MODE == 0 (weights [wk, wv]), round FP32 ZeRO-1 owner master weights
            # to BF16 in-register so owner & 7 BF16 peers emit bit-identical MXFP8 E8M0 scales & E4M3 codes
            # (matching `_mxfp8_quant_swizzled_kernel`), while PACK_MODE == 1 (grads [dk, dv]) stays FP32.
            y_raw = tl.load(x_ptr + r_offs[:, None] * C64 + c_offs[None, :], mask=m_in, other=0.0)
            if PACK_MODE == 0:
                y = (y_raw.to(tl.bfloat16) if y_raw.dtype == tl.float32 else y_raw).to(tl.float32)
            else:
                y = y_raw.to(tl.float32)

            if NEED_ROW:
                y_3d = tl.reshape(y, (32, 4, 32))
                s_row_u8 = _e8m0_from_amax(tl.max(tl.abs(y_3d), axis=2), FP8_MAX)
                s_row_f = _e8m0_to_f32(s_row_u8)
                q_row = tl.reshape(tl.clamp(y_3d / s_row_f[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv), (32, 128))
                if PACK_MODE == 0:
                    q_row_off = (m_id64 * Rp64 + r_offs)[:, None] * C64 + c_offs[None, :]
                else:
                    q_row_off = r_offs[:, None] * (2 * C64) + (m_id64 * C64 + c_offs)[None, :]
                tl.store(q_row_ptr + q_row_off, q_row, mask=m_out)

                ev, od = tl.split(tl.reshape(s_row_u8.to(tl.uint32), (32, 2, 2)))
                b0, b2 = tl.split(ev)
                b1, b3 = tl.split(od)
                tl.store(
                    s_row_u32_ptr + sr_tile_off * 128 + r_local * 4 + r_sub,
                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                )

            if NEED_COL:
                s_col_u8 = _e8m0_from_amax(tl.max(tl.abs(y), axis=0), FP8_MAX)
                s_col_f = _e8m0_to_f32(s_col_u8)
                q_col = tl.clamp(y / s_col_f[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                if PACK_MODE == 0:
                    q_col_off = c_offs[:, None] * (2 * Rp64) + (m_id64 * Rp64 + r_offs)[None, :]
                else:
                    q_col_off = (m_id64 * C64 + c_offs)[:, None] * Rp64 + r_offs[None, :]
                tl.store(q_col_t_ptr + q_col_off, tl.trans(q_col), mask=c_mask[:, None] & r_out_mask[None, :])
                tl.store(s_col_u8_ptr + sc_tile_off * 512 + col_swiz_base + r_sub, s_col_u8)

    @triton.jit
    def _s14_split2_bf16_kernel(
        src_ptr,        # [M, 2*N] contiguous
        a_ptr,          # [M, N] contiguous
        b_ptr,          # [M, N] contiguous
        M,
        N,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-launch coalesced de-interleave `[M, 2*N] -> (a[M, N], b[M, N])` (zero spills, `int64` offsets)."""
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
    def _s14_add_rmsnorm_asym_kv_single_read_kernel(
        x_ptr,                  # [M, D] bf16/fp32 contiguous
        res_ptr,                # [M, D] (unused if not HAS_RESIDUAL)
        w_ptr,                  # [D] fp32/bf16
        x_sum_ptr,              # [M, D] (unused if not HAS_RESIDUAL)
        rstd_ptr,               # [M] fp32
        q_q_row_ptr,            # [M_pad, D] float8_e4m3fn
        s_q_row_u32_ptr,        # flat uint32 view of [num_q_r_tiles*128, num_c_tiles*4] uint8
        q_kv_row_ptr,           # [M_kv_pad, D] float8_e4m3fn
        s_kv_row_u32_ptr,       # flat uint32 view of [num_kv_r_tiles*128, num_c_tiles*4] uint8
        q_kv_col_t_ptr,         # [D, M_kv_pad] float8_e4m3fn (unused if not DUAL_KV)
        s_kv_col_u8_ptr,        # flat uint8 view of [num_c_tiles*128, num_kv_r_tiles*4] uint8
        M, M_pad, M_kv, M_kv_pad, D,
        L, L_kv, R_pre, H, W, H_k, W_k,
        num_q_r_tiles, num_kv_r_tiles, num_c_tiles, q_tail_start_blk,
        eps: tl.constexpr,
        STRIDE: tl.constexpr,
        FP8_MAX: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        DUAL_KV: tl.constexpr,
    ):
        """Single-read `(Add+)RMSNorm` + Q-MXFP8 + AsymKV-Pool + Dual-Axis KV-MXFP8 (ZERO 2nd read of `x_eff`!)."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        Mp64 = tl.full((), M_pad, tl.int64)
        Mkv64 = tl.full((), M_kv, tl.int64)
        Mkvp64 = tl.full((), M_kv_pad, tl.int64)
        D64 = tl.full((), D, tl.int64)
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
        nkv64 = tl.full((), num_kv_r_tiles, tl.int64)
        nc64 = tl.full((), num_c_tiles, tl.int64)
        kv_blocks = nkv64 * 4

        r_local = tl.arange(0, 32).to(tl.int64)
        outer_c = tl.arange(0, 128).to(tl.int64)
        col_swiz_base = (outer_c % 32) * 16 + (outer_c // 32) * 4

        if pid >= kv_blocks:
            # Zero-fill Q padding data rows [M, M_pad) and tail scale rows [M, num_q_r_tiles*128)
            q_pid = tl.full((), q_tail_start_blk, tl.int64) + (pid - kv_blocks)
            q_tile_r = q_pid // 4
            q_r_sub = q_pid % 4
            r_q = q_pid * 32 + r_local
            is_pad_data = (r_q >= M64) & (r_q < Mp64)
            is_pad_scale = r_q >= M64
            z_fp8 = tl.zeros((32, 128), dtype=tl.float8e4nv)
            z_u32 = tl.zeros((32,), dtype=tl.uint32)
            for tc in range(0, num_c_tiles):
                tc64 = tl.full((), 1, tl.int64) * tc
                c_offs = tc64 * 128 + outer_c
                c_mask = c_offs < D64
                tl.store(q_q_row_ptr + r_q[:, None] * D64 + c_offs[None, :], z_fp8, mask=is_pad_data[:, None] & c_mask[None, :])
                tl.store(s_q_row_u32_ptr + (q_tile_r * nc64 + tc64) * 128 + r_local * 4 + q_r_sub, z_u32, mask=is_pad_scale)
        else:
            tile_kv = pid // 4
            kv_sub = pid % 4
            if pid * 32 >= Mkvp64:
                z_u32 = tl.zeros((32,), dtype=tl.uint32)
                z_u8 = tl.zeros((128,), dtype=tl.uint8)
                for tc in range(0, num_c_tiles):
                    tc64 = tl.full((), 1, tl.int64) * tc
                    tl.store(s_kv_row_u32_ptr + (tile_kv * nc64 + tc64) * 128 + r_local * 4 + kv_sub, z_u32)
                    if DUAL_KV:
                        tl.store(s_kv_col_u8_ptr + (tc64 * nkv64 + tile_kv) * 512 + col_swiz_base + kv_sub, z_u8)
            else:
                r_kv = pid * 32 + r_local
                kv_mask = r_kv < Mkv64
                kv_out_mask = r_kv < Mkvp64
                b = r_kv // Lkv64
                pos = r_kv % Lkv64
                is_full = kv_mask & (pos < FULL_CUT64)
                is_pool = kv_mask & (pos >= FULL_CUT64)
                has_full = tl.max(is_full.to(tl.int32), axis=0) != 0
                has_pool = tl.max(is_pool.to(tl.int32), axis=0) != 0

                src_f = b * L64 + tl.minimum(pos, L64 - 1)
                idx = tl.maximum(pos - FULL_CUT64, 0)
                t = 1 + idx // HKWK64
                rem = idx % HKWK64
                hy = rem // Wk64
                wx = rem % Wk64
                y0 = hy * STRIDE
                x0 = wx * STRIDE
                cnt_y = tl.minimum(STRIDE, H64 - y0)
                cnt_x = tl.minimum(STRIDE, W64 - x0)
                inv_cnt = tl.where(is_pool, 1.0 / tl.maximum((cnt_y * cnt_x).to(tl.float32), 1.0), 1.0)
                frame_base = b * L64 + R64 + t * HW64

                # Pass 1: Single HBM read of x (+ res) -> write L2-hot x_sum & rstd
                if has_full:
                    sq_f = tl.zeros((32,), dtype=tl.float32)
                    for tc in range(0, num_c_tiles):
                        tc64 = tl.full((), 1, tl.int64) * tc
                        c_offs = tc64 * 128 + outer_c
                        m_f = is_full[:, None] & (c_offs[None, :] < D64)
                        off_f = src_f[:, None] * D64 + c_offs[None, :]
                        xv = tl.load(x_ptr + off_f, mask=m_f, other=0.0).to(tl.float32)
                        if HAS_RESIDUAL:
                            rv = tl.load(res_ptr + off_f, mask=m_f, other=0.0).to(tl.float32)
                            s_out = (xv + rv).to(x_sum_ptr.dtype.element_ty)
                            tl.store(x_sum_ptr + off_f, s_out, mask=m_f)
                            sv = s_out.to(tl.float32)
                        else:
                            sv = xv
                        sq_f += tl.sum(sv * sv, axis=1)
                    rstd_f = tl.where(is_full, tl.math.rsqrt(sq_f * (1.0 / D) + eps), 0.0)
                    tl.store(rstd_ptr + src_f, rstd_f, mask=is_full)

                if has_pool:
                    for dy in tl.static_range(STRIDE):
                        yy = y0 + dy
                        y_ok = is_pool & (yy < H64)
                        for dx in tl.static_range(STRIDE):
                            xx = x0 + dx
                            in_b = y_ok & (xx < W64)
                            src_p = frame_base + yy * W64 + xx
                            sq_p = tl.zeros((32,), dtype=tl.float32)
                            for tc in range(0, num_c_tiles):
                                tc64 = tl.full((), 1, tl.int64) * tc
                                c_offs = tc64 * 128 + outer_c
                                m_p = in_b[:, None] & (c_offs[None, :] < D64)
                                off_p = src_p[:, None] * D64 + c_offs[None, :]
                                xv = tl.load(x_ptr + off_p, mask=m_p, other=0.0).to(tl.float32)
                                if HAS_RESIDUAL:
                                    rv = tl.load(res_ptr + off_p, mask=m_p, other=0.0).to(tl.float32)
                                    s_out = (xv + rv).to(x_sum_ptr.dtype.element_ty)
                                    tl.store(x_sum_ptr + off_p, s_out, mask=m_p)
                                    sv = s_out.to(tl.float32)
                                else:
                                    sv = xv
                                sq_p += tl.sum(sv * sv, axis=1)
                            rstd_p = tl.where(in_b, tl.math.rsqrt(sq_p * (1.0 / D) + eps), 0.0)
                            tl.store(rstd_ptr + src_p, rstd_p, mask=in_b)

                # Pass 2: L1/L2-hot normalize -> Q row MXFP8 + KV pooled row/col MXFP8
                for tc in range(0, num_c_tiles):
                    tc64 = tl.full((), 1, tl.int64) * tc
                    c_offs = tc64 * 128 + outer_c
                    c_mask = c_offs < D64
                    wv = tl.load(w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                    acc_kv = tl.zeros((32, 128), dtype=tl.float32)

                    if has_full:
                        m_f = is_full[:, None] & c_mask[None, :]
                        off_f = src_f[:, None] * D64 + c_offs[None, :]
                        if HAS_RESIDUAL:
                            sv_f = tl.load(x_sum_ptr + off_f, mask=m_f, other=0.0).to(tl.float32)
                        else:
                            sv_f = tl.load(x_ptr + off_f, mask=m_f, other=0.0).to(tl.float32)
                        rf = tl.load(rstd_ptr + src_f, mask=is_full, other=0.0)
                        y_f = sv_f * rf[:, None] * wv[None, :]
                        y_f3d = tl.reshape(y_f, (32, 4, 32))
                        sf_u8 = _e8m0_from_amax(tl.max(tl.abs(y_f3d), axis=2), FP8_MAX)
                        sf_f = _e8m0_to_f32(sf_u8)
                        qf_row = tl.reshape(tl.clamp(y_f3d / sf_f[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv), (32, 128))
                        tl.store(q_q_row_ptr + off_f, qf_row, mask=m_f)
                        ev_f, od_f = tl.split(tl.reshape(sf_u8.to(tl.uint32), (32, 2, 2)))
                        fb0, fb2 = tl.split(ev_f)
                        fb1, fb3 = tl.split(od_f)
                        qf_tile = src_f // 128
                        qf_sub = (src_f // 32) % 4
                        qf_loc = src_f % 32
                        tl.store(
                            s_q_row_u32_ptr + (qf_tile * nc64 + tc64) * 128 + qf_loc * 4 + qf_sub,
                            fb0 | (fb1 << 8) | (fb2 << 16) | (fb3 << 24),
                            mask=is_full,
                        )
                        acc_kv = tl.where(is_full[:, None], y_f, acc_kv)

                    if has_pool:
                        for dy in tl.static_range(STRIDE):
                            yy = y0 + dy
                            y_ok = is_pool & (yy < H64)
                            for dx in tl.static_range(STRIDE):
                                xx = x0 + dx
                                in_b = y_ok & (xx < W64)
                                src_p = frame_base + yy * W64 + xx
                                m_p = in_b[:, None] & c_mask[None, :]
                                off_p = src_p[:, None] * D64 + c_offs[None, :]
                                if HAS_RESIDUAL:
                                    sv_p = tl.load(x_sum_ptr + off_p, mask=m_p, other=0.0).to(tl.float32)
                                else:
                                    sv_p = tl.load(x_ptr + off_p, mask=m_p, other=0.0).to(tl.float32)
                                rp = tl.load(rstd_ptr + src_p, mask=in_b, other=0.0)
                                y_p = sv_p * rp[:, None] * wv[None, :]
                                y_p3d = tl.reshape(y_p, (32, 4, 32))
                                sp_u8 = _e8m0_from_amax(tl.max(tl.abs(y_p3d), axis=2), FP8_MAX)
                                sp_f = _e8m0_to_f32(sp_u8)
                                qp_row = tl.reshape(tl.clamp(y_p3d / sp_f[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv), (32, 128))
                                tl.store(q_q_row_ptr + off_p, qp_row, mask=m_p)
                                ev_p, od_p = tl.split(tl.reshape(sp_u8.to(tl.uint32), (32, 2, 2)))
                                pb0, pb2 = tl.split(ev_p)
                                pb1, pb3 = tl.split(od_p)
                                qp_tile = src_p // 128
                                qp_sub = (src_p // 32) % 4
                                qp_loc = src_p % 32
                                tl.store(
                                    s_q_row_u32_ptr + (qp_tile * nc64 + tc64) * 128 + qp_loc * 4 + qp_sub,
                                    pb0 | (pb1 << 8) | (pb2 << 16) | (pb3 << 24),
                                    mask=in_b,
                                )
                                acc_kv += tl.where(in_b[:, None], y_p, 0.0)

                    y_kv = acc_kv * inv_cnt[:, None]
                    y_kv3d = tl.reshape(y_kv, (32, 4, 32))
                    skv_u8 = _e8m0_from_amax(tl.max(tl.abs(y_kv3d), axis=2), FP8_MAX)
                    skv_f = _e8m0_to_f32(skv_u8)
                    qkv_row = tl.reshape(tl.clamp(y_kv3d / skv_f[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv), (32, 128))
                    tl.store(
                        q_kv_row_ptr + r_kv[:, None] * D64 + c_offs[None, :],
                        qkv_row,
                        mask=kv_out_mask[:, None] & c_mask[None, :],
                    )
                    ev_k, od_k = tl.split(tl.reshape(skv_u8.to(tl.uint32), (32, 2, 2)))
                    kb0, kb2 = tl.split(ev_k)
                    kb1, kb3 = tl.split(od_k)
                    tl.store(
                        s_kv_row_u32_ptr + (tile_kv * nc64 + tc64) * 128 + r_local * 4 + kv_sub,
                        kb0 | (kb1 << 8) | (kb2 << 16) | (kb3 << 24),
                    )
                    if DUAL_KV:
                        skv_col_u8 = _e8m0_from_amax(tl.max(tl.abs(y_kv), axis=0), FP8_MAX)
                        skv_col_f = _e8m0_to_f32(skv_col_u8)
                        qkv_col = tl.clamp(y_kv / skv_col_f[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                        tl.store(
                            q_kv_col_t_ptr + c_offs[:, None] * Mkvp64 + r_kv[None, :],
                            tl.trans(qkv_col),
                            mask=c_mask[:, None] & kv_out_mask[None, :],
                        )
                        tl.store(s_kv_col_u8_ptr + (tc64 * nkv64 + tile_kv) * 512 + col_swiz_base + kv_sub, skv_col_u8)

    @triton.jit
    def _s14_mxfp8_row_to_col_t_kernel(
        q_row_ptr,              # [R_pad, D] float8_e4m3fn (L2-hot!)
        s_row_u8_ptr,           # flat uint8 view of [num_r_tiles*128, num_c_tiles*4] uint8
        q_col_t_ptr,            # [D, R_pad] float8_e4m3fn
        s_col_u8_ptr,           # flat uint8 view of [num_c_tiles*128, num_r_tiles*4] uint8
        R_pad, D,
        num_r_tiles, num_c_tiles,
        FP8_MAX: tl.constexpr,
    ):
        """L2-hot row-MXFP8 -> transposed col-MXFP8 converter (zero 2nd HBM read of BF16 `x_eff`!)."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)
        Rp64 = tl.full((), R_pad, tl.int64)
        D64 = tl.full((), D, tl.int64)
        nr64 = tl.full((), num_r_tiles, tl.int64)
        nc64 = tl.full((), num_c_tiles, tl.int64)

        tile_r = pid_r32 // 4
        r_sub = pid_r32 % 4
        r_local = tl.arange(0, 32).to(tl.int64)
        c_sub = tl.arange(0, 4).to(tl.int64)
        outer_c = tl.arange(0, 128).to(tl.int64)
        col_swiz_base = (outer_c % 32) * 16 + (outer_c // 32) * 4

        if pid_r32 * 32 >= Rp64:
            tl.store(
                s_col_u8_ptr + (tile_c * nr64 + tile_r) * 512 + col_swiz_base + r_sub,
                tl.zeros((128,), dtype=tl.uint8),
            )
        else:
            r_offs = pid_r32 * 32 + r_local
            c_offs = tile_c * 128 + outer_c
            r_out_mask = r_offs < Rp64
            c_mask = c_offs < D64
            q_val = tl.load(
                q_row_ptr + r_offs[:, None] * D64 + c_offs[None, :],
                mask=r_out_mask[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            s_row_u8 = tl.load(
                s_row_u8_ptr + (tile_r * nc64 + tile_c) * 512 + r_local[:, None] * 16 + r_sub * 4 + c_sub[None, :]
            )
            s_row_f = _e8m0_to_f32(s_row_u8)
            y = tl.reshape(tl.reshape(q_val, (32, 4, 32)) * s_row_f[:, :, None], (32, 128))
            s_col_u8 = _e8m0_from_amax(tl.max(tl.abs(y), axis=0), FP8_MAX)
            s_col_f = _e8m0_to_f32(s_col_u8)
            q_col = tl.clamp(y / s_col_f[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            tl.store(
                q_col_t_ptr + c_offs[:, None] * Rp64 + r_offs[None, :],
                tl.trans(q_col),
                mask=c_mask[:, None] & r_out_mask[None, :],
            )
            tl.store(s_col_u8_ptr + (tile_c * nr64 + tile_r) * 512 + col_swiz_base + r_sub, s_col_u8)
else:  # pragma: no cover
    _wave7_add_rmsnorm_stats_kernel = None  # type: ignore[assignment]
    _wave7_rmsnorm_mxfp8_1stage_u32_kernel = None  # type: ignore[assignment]
    _wave7_rmsnorm_nvfp4_128x128_kernel = None  # type: ignore[assignment]
    _wave7_nvfp4_batched3_128x128_kernel = None  # type: ignore[assignment]
    _wave7_rmsnorm_bwd_asym_kv_dsum_kernel = None  # type: ignore[assignment]
    _wave7_fused_add_cat_prefix_kernel = None  # type: ignore[assignment]
    _wave7_nvfp4_bhld_single_load_128x128_kernel = None  # type: ignore[assignment]
    _s14_mxfp8_quant_packed2_kernel = None  # type: ignore[assignment]
    _s14_add_rmsnorm_asym_kv_single_read_kernel = None  # type: ignore[assignment]
    _s14_mxfp8_row_to_col_t_kernel = None  # type: ignore[assignment]


# =============================================================================
# 2. Public `second_opt::s14_*` Custom Ops (AutocastCUDA + Non-Aliasing Fake)
# =============================================================================


def _impl_s14_fused_rmsnorm_mxfp8_quant(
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
            xc,
            rc,
            wc,
            x_sum if has_residual else xc,
            y_out if write_y else xc,
            rstd,
            q_row,
            s_row_u8.view(-1).view(torch.uint32),
            q_col_t if dual_axis else q_row,
            s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
            R,
            R_pad,
            D,
            num_r_tiles,
            num_c_tiles,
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
            R >= 16
            and (R % 16 == 0)
            and (R_pad % 16 == 0)
            and (D % 16 == 0)
            and num_r_tiles > 1
            and num_c_tiles > 1
            and ((xc.data_ptr() | rc.data_ptr() | wc.data_ptr()) & 15) == 0
        ):
            m8_key = (
                "rn_mxfp8",
                xc.device.index,
                xc.dtype,
                wc.dtype,
                float(eps),
                bool(has_residual),
                bool(write_y),
                bool(dual_axis),
                num_r_tiles % 16 == 0,
                num_c_tiles % 16 == 0,
            )
            _fast_triton_launch(
                _wave7_rmsnorm_mxfp8_1stage_u32_kernel, m8_key, (num_r_tiles * 4,), m8_args, m8_kw, xc.device
            )
        else:
            _wave7_rmsnorm_mxfp8_1stage_u32_kernel[(num_r_tiles * 4,)](*m8_args, **m8_kw)
        return x_sum, y_out, rstd, q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)

    # Exact PyTorch reference fallback (CPU or R == 0)
    if R == 0:
        x_sum = torch.empty((0, D), device=xc.device, dtype=target_dtype) if has_residual else torch.empty((0,), device=xc.device, dtype=target_dtype)
        y_out = torch.empty((0, D), device=xc.device, dtype=target_dtype) if write_y else torch.empty((0,), device=xc.device, dtype=target_dtype)
        rstd = torch.empty((0,), device=xc.device, dtype=torch.float32)
        return (
            x_sum,
            y_out,
            rstd,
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


@torch.library.custom_op("second_opt::s14_fused_rmsnorm_mxfp8_quant_v1", mutates_args=())
def _s14_fused_rmsnorm_mxfp8_quant_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    write_y: bool,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-stage coalesced-`uint32` `(Add+)RMSNorm -> Dual-Axis SWIZZLE_32_4_4 MXFP8`."""
    return _impl_s14_fused_rmsnorm_mxfp8_quant(x, residual, weight, eps, has_residual, write_y, dual_axis)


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
        return _impl_s14_fused_rmsnorm_mxfp8_quant(x, residual, weight, eps, has_residual, write_y, dual_axis)
    return _s14_fused_rmsnorm_mxfp8_quant_v1(x, residual, weight, eps, has_residual, write_y, dual_axis)


@_s14_fused_rmsnorm_mxfp8_quant_v1.register_fake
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


def _s14_rmsnorm_mxfp8_autocast_cuda(x, residual, weight, eps, has_residual, write_y, dual_axis):
    dt = torch.get_autocast_dtype("cuda")
    x_c = _cast_cuda_autocast_fp(x, dt)
    r_c = _cast_cuda_autocast_fp(residual, dt) if has_residual else residual
    # Keep `weight` strictly FP32 (exact RMSNorm autocast contract)
    with torch.amp.autocast("cuda", enabled=False):
        return _s14_fused_rmsnorm_mxfp8_quant_v1(x_c, r_c, weight, eps, has_residual, write_y, dual_axis)


_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl(
    "s14_fused_rmsnorm_mxfp8_quant_v1", _s14_rmsnorm_mxfp8_autocast_cuda, "AutocastCUDA"
)


def _impl_s14_fused_rmsnorm_nvfp4_quant(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-pass `(Add+)RMSNorm` (+ optional BF16 `y` for `GDN2`/`Yaad`) + Dual-Axis `Q64` RHT NVFP4 quant."""
    sr_col_on = bool(use_sr_col and need_col)
    sr_seed_override_rn: torch.Tensor | None = None
    if sr_col_on:
        replay_rn = _ckpt_pop("rmsnorm_qkv")
        if replay_rn is not None:
            col_seed, sr_seed_override_rn = replay_rn
        else:
            if x.is_cuda and (not _is_checkpoint_recomputing()):
                _advance_gpu_sr_seed(x.device)
            col_seed = _next_sr_seed() & 0x7FFFFFFF
            if _is_checkpoint_first_pass():
                gpu_snap = _get_gpu_sr_seed_buf(x.device).clone() if x.is_cuda else None
                _ckpt_record("rmsnorm_qkv", (col_seed, gpu_snap))
    else:
        col_seed = 0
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
            xc,
            rc,
            wc,
            x_sum if has_residual else xc,
            rstd,
            s_global_row,
            s_global_col,
            R,
        )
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
        aligned16 = (
            R >= 16
            and (R % 16 == 0)
            and (R_pad % 16 == 0)
            and (D % 16 == 0)
            and ((xc.data_ptr() | rc.data_ptr() | wc.data_ptr()) & 15) == 0
        )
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
            sr_seed_buf = sr_seed_override_rn if sr_seed_override_rn is not None else _get_gpu_sr_seed_buf(dev)
            use_gpu_seed = bool(sr_col_on)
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
                sr_seed_buf,
                R,
                R_pad,
                D,
                num_c_atoms,
                num_r_atoms,
                col_seed,
            )
            s2_kw = {
                "USE_RHT": bool(use_rht),
                "USE_PTX": use_ptx,
                "WRITE_Y": bool(write_y),
                "NEED_ROW": bool(need_row),
                "NEED_COL": bool(need_col),
                "SR_COL": sr_col_on,
                "USE_GPU_SEED": use_gpu_seed,
                "num_warps": 4,
            }
            if aligned16 and num_c_atoms > 1 and num_r_atoms > 1 and ((sr_seed_buf.data_ptr() & 15) == 0):
                s2_key = (
                    "rn4_s2",
                    dev.index,
                    xc.dtype,
                    wc.dtype,
                    bool(use_rht),
                    use_ptx,
                    bool(write_y),
                    bool(need_row),
                    bool(need_col),
                    num_c_atoms % 16 == 0,
                    num_r_atoms % 16 == 0,
                    sr_col_on,
                    use_gpu_seed,
                )
                _fast_triton_launch(
                    _wave7_rmsnorm_nvfp4_128x128_kernel, s2_key, (num_r_tiles, num_c_tiles), s2_args, s2_kw, dev
                )
            else:
                _wave7_rmsnorm_nvfp4_128x128_kernel[(num_r_tiles, num_c_tiles)](*s2_args, **s2_kw)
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

    # Pure PyTorch reference fallback
    wf_abs = wc.float()
    w_amax = (
        torch.where(torch.isfinite(wf_abs), wf_abs.abs(), torch.zeros_like(wf_abs)).max()
        if D > 0
        else torch.zeros((), device=xc.device, dtype=torch.float32)
    )
    s_global_row = torch.clamp(w_amax * (math.sqrt(float(D)) / NVFP4_MAX_PRODUCT), min=1e-12).reshape(1)
    s_global_col = torch.clamp(
        w_amax * ((4.0 if use_rht else 1.0) * math.sqrt(float(D)) / NVFP4_MAX_PRODUCT), min=1e-12
    ).reshape(1)
    if R == 0:
        num_c_tiles = _ceil_div(D, 128)
        num_c_atoms = D // 64
        x_sum = torch.empty((0, D), device=xc.device, dtype=target_dtype) if has_residual else torch.empty((0,), device=xc.device, dtype=target_dtype)
        y_out = torch.empty((0, D), device=xc.device, dtype=target_dtype) if write_y else torch.empty((0,), device=xc.device, dtype=target_dtype)
        rstd = torch.empty((0,), device=xc.device, dtype=torch.float32)
        return (
            x_sum,
            y_out,
            rstd,
            torch.empty((0, D // 2), device=xc.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0, num_c_atoms * 4), device=xc.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            torch.empty((D, 0), device=xc.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((num_c_tiles * 128, 0), device=xc.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            s_global_row,
            s_global_col,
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
            x_sum,
            y_out,
            rstd,
            torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            s_global_row,
            s_global_col,
        )
    y_pad = F.pad(yf, (0, 0, 0, R_pad - R)) if R_pad != R else yf
    if need_row:
        yb = y_pad.view(R_pad, D // 16, 16)
        if use_rht:
            yb = yb @ get_rht16_matrix(xc.device)
        yb_max = torch.where(torch.isfinite(yb), yb.abs(), torch.zeros_like(yb)).max(dim=-1).values
        sb = _ceil_e4m3_torch(torch.clamp(yb_max / (6.0 * s_global_row), 0.0, 448.0))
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
        yt = torch.where(torch.isfinite(yt), yt, torch.zeros_like(yt))
        if use_rht:
            yt = yt @ get_rht16_matrix(xc.device)
        yt_max = torch.where(torch.isfinite(yt), yt.abs(), torch.zeros_like(yt)).max(dim=-1).values
        sbc = _ceil_e4m3_torch(torch.clamp(yt_max / (6.0 * s_global_col), 0.0, 448.0))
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


@torch.library.custom_op("second_opt::s14_fused_rmsnorm_nvfp4_quant_v1", mutates_args=())
def _s14_fused_rmsnorm_nvfp4_quant_v1(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-pass `(Add+)RMSNorm` (+ optional BF16 `y` for `GDN2`/`Yaad`) + Dual-Axis `Q64` RHT NVFP4 quant."""
    return _impl_s14_fused_rmsnorm_nvfp4_quant(
        x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col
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
        return _impl_s14_fused_rmsnorm_nvfp4_quant(
            x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col
        )
    return _s14_fused_rmsnorm_nvfp4_quant_v1(
        x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col
    )


@_s14_fused_rmsnorm_nvfp4_quant_v1.register_fake
def _(x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col=False):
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
        x_sum,
        y_out,
        rstd,
        q_row,
        s_row,
        q_col,
        s_col,
        torch.empty((1,), device=x.device, dtype=torch.float32),
        torch.empty((1,), device=x.device, dtype=torch.float32),
    )


def _s14_rmsnorm_nvfp4_autocast_cuda(
    x, residual, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col=False
):
    dt = torch.get_autocast_dtype("cuda")
    x_c = _cast_cuda_autocast_fp(x, dt)
    r_c = _cast_cuda_autocast_fp(residual, dt) if has_residual else residual
    # Keep `weight` strictly FP32 (exact RMSNorm autocast contract)
    with torch.amp.autocast("cuda", enabled=False):
        return _s14_fused_rmsnorm_nvfp4_quant_v1(
            x_c, r_c, weight, eps, has_residual, write_y, use_rht, need_row, need_col, use_sr_col
        )


_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl(
    "s14_fused_rmsnorm_nvfp4_quant_v1", _s14_rmsnorm_nvfp4_autocast_cuda, "AutocastCUDA"
)


def _impl_s14_nvfp4_batched3_delayed(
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
    any_sr = bool(use_sr or (use_sr_col and need_col))
    use_gpu_seed = bool(any_sr and auto_sr and c0.is_cuda)
    ckpt_first = _is_checkpoint_first_pass()
    ckpt_recomp = _is_checkpoint_recomputing()
    replay = _ckpt_pop("batched3") if ckpt_recomp else None
    sr_seed_override: torch.Tensor | None = None
    amax_override: torch.Tensor | None = None
    if replay is not None:
        eff_seed, sr_seed_override, amax_override = replay
        track_next_amax = False
    else:
        eff_seed = _next_sr_seed() if (any_sr and auto_sr) else int(sr_seed)
        track_next_amax = not ckpt_recomp
        if ckpt_first:
            gpu_snap = _get_gpu_sr_seed_buf(c0.device).clone() if use_gpu_seed else None
            amax_snap = amax_ring[s_idx, 4:5].clone()
            _ckpt_record("batched3", (int(eff_seed), gpu_snap, amax_snap))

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

        eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if (use_sr or use_sr_col) else 0
        sr_seed_buf = sr_seed_override if sr_seed_override is not None else _get_gpu_sr_seed_buf(dev)
        amax_ring_arg = amax_override if amax_override is not None else amax_ring
        amax_direct = bool(amax_override is not None)
        r_args = (
            c0,
            c1,
            c2,
            q64_mat,
            amax_ring_arg,
            s_glob,
            qr_u16,
            sr_u32,
            qc_u16,
            sc_u32,
            sr_seed_buf,
            R,
            R_pad,
            C,
            num_r_tiles,
            num_c_tiles,
            num_c_atoms,
            num_r_atoms,
            s_idx,
            eff_seed_i,
            float(headroom) / NVFP4_MAX_PRODUCT,
        )
        nw_b3 = 4 if use_rht else 8
        kw = {
            "PACK_MODE": pm,
            "USE_RHT": bool(use_rht),
            "USE_SR": bool(use_sr),
            "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "TRACK_NEXT_AMAX": track_next_amax,
            "IS_DELAYED": True,
            "SR_COL": bool(use_sr_col),
            "USE_GPU_SEED": use_gpu_seed,
            "AMAX_DIRECT": amax_direct,
            "num_warps": nw_b3,
            **_rtn_occupancy_kw(nw_b3, bool(use_sr) or bool(use_sr_col)),
        }
        grid = (num_r_tiles, num_c_tiles, 3)
        if (
            R >= 16
            and (R % 16 == 0)
            and (R_pad % 16 == 0)
            and (C % 16 == 0)
            and num_r_tiles > 1
            and num_c_tiles > 1
            and num_c_atoms > 1
            and num_r_atoms > 1
            and amax_ring_arg.is_contiguous()
            and amax_ring_arg.dtype == torch.int32
            and ((c0.data_ptr() | c1.data_ptr() | c2.data_ptr() | amax_ring_arg.data_ptr() | sr_seed_buf.data_ptr()) & 15) == 0
        ):
            ck_key = (
                "b3",
                dev.index,
                c0.dtype,
                pm,
                bool(use_rht),
                bool(use_sr),
                use_ptx,
                bool(need_row),
                bool(need_col),
                track_next_amax,
                num_r_tiles % 16 == 0,
                num_c_tiles % 16 == 0,
                num_c_atoms % 16 == 0,
                num_r_atoms % 16 == 0,
                _int_spec_tag(s_idx),
                _int_spec_tag(eff_seed_i),
                bool(use_sr_col),
                use_gpu_seed,
                amax_direct,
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
    amax_in_cpu = amax_override if amax_override is not None else amax_ring[s_idx, 4:5]
    active_f32 = amax_in_cpu.view(torch.float32).to(device=c0.device)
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
                cm, cm, 0, bool(use_rht), bool(use_sr), m_seed, bool(need_row), False, s_global_override=sg_ov,
                is_weight=True,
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
                use_sr_col=bool(use_sr_col), is_weight=True,
            )
            post_max = max(post_max, pm_c)
        else:
            qc_out = torch.empty((0,), device=c0.device, dtype=torch.float4_e2m1fn_x2)
            sc_out = torch.empty((0,), device=c0.device, dtype=torch.float8_e4m3fn)
    else:
        g_cat = torch.cat([c0, c1, c2], dim=1)
        qr_out, sr_out, qc_out, sc_out, _, post_max = _nvfp4_single_load_pytorch_impl(
            g_cat,
            g_cat,
            0,
            bool(use_rht),
            bool(use_sr),
            int(eff_seed) & 0x7FFFFFFF,
            bool(need_row),
            bool(need_col),
            s_global_override=sg_ov,
            use_sr_col=bool(use_sr_col),
            is_weight=False,
        )
    if track_next_amax:
        post_i32 = _float_to_pos_i32(post_max)
        if post_i32 > int(amax_ring[s_idx, 5].item()):
            amax_ring[s_idx, 5] = post_i32
    return qr_out, sr_out, qc_out, sc_out, sg_ov


@torch.library.custom_op("second_opt::s14_nvfp4_batched3_delayed_v1", mutates_args=("amax_ring",))
def _s14_nvfp4_batched3_delayed_v1(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch packed-3 delayed Dual-Axis NVFP4 quant (`pack_mode=0`: weights, `1`: grads)."""
    return _impl_s14_nvfp4_batched3_delayed(
        x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col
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
        return _impl_s14_nvfp4_batched3_delayed(
            x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col
        )
    return _s14_nvfp4_batched3_delayed_v1(
        x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col
    )


@_s14_nvfp4_batched3_delayed_v1.register_fake
def _(x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col=False):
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


def _s14_nvfp4_batched3_autocast_cuda(
    x0, x1, x2, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col=False
):
    dt = torch.get_autocast_dtype("cuda")
    x0_c = _cast_cuda_autocast_fp(x0, dt)
    x1_c = _cast_cuda_autocast_fp(x1, dt)
    x2_c = _cast_cuda_autocast_fp(x2, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _s14_nvfp4_batched3_delayed_v1(
            x0_c, x1_c, x2_c, amax_ring, site_idx, headroom, pack_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, use_sr_col
        )


_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl(
    "s14_nvfp4_batched3_delayed_v1", _s14_nvfp4_batched3_autocast_cuda, "AutocastCUDA"
)


def _impl_s14_rmsnorm_bwd_asym_kv_dsum(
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
    has_dsum = bool(has_dsum and dsum.numel() == xc.numel())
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
            xc,
            wc,
            rstdc,
            dhqc,
            dhkc,
            dhvc,
            dsumc,
            dx,
            dw_part,
            M,
            L,
            L_kv,
            n_prefix,
            H,
            W,
            H_k,
            W_k,
            D=D,
            STRIDE=s,
            ROWS_PER_PROG=rpp,
            BLOCK_D=BLOCK_D,
            HAS_Q=bool(has_q),
            HAS_K=bool(has_k),
            HAS_V=bool(has_v),
            HAS_DSUM=bool(has_dsum),
            num_warps=nw,
        )
        return dx, dw_part.sum(dim=0).to(dtype=wc.dtype)

    dx, dw = _rmsnorm_bwd_asym_kv_v1(
        xc, wc, rstdc, dhqc, dhkc, dhvc, has_q, has_k, has_v, B, L, n_prefix, T, H, W, s
    )
    if has_dsum:
        dx = (dx.float() + dsumc.float()).to(dtype=target_dtype)
    return dx, dw


@torch.library.custom_op("second_opt::s14_rmsnorm_bwd_asym_kv_dsum_v1", mutates_args=())
def _s14_rmsnorm_bwd_asym_kv_dsum_v1(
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
    return _impl_s14_rmsnorm_bwd_asym_kv_dsum(
        x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
    )


def _exec_rmsnorm_bwd_asym_kv_dsum(
    x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
):
    if _use_eager_fastpath(x):
        return _impl_s14_rmsnorm_bwd_asym_kv_dsum(
            x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
        )
    return _s14_rmsnorm_bwd_asym_kv_dsum_v1(
        x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
    )


@_s14_rmsnorm_bwd_asym_kv_dsum_v1.register_fake
def _(x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride):
    out_dt = _resolve_cuda_compute_dtype(x)
    return torch.empty(x.shape, device=x.device, dtype=out_dt), torch.empty(weight.shape, device=weight.device, dtype=weight.dtype)


def _s14_rmsnorm_bwd_asym_kv_dsum_autocast_cuda(
    x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
):
    dt = torch.get_autocast_dtype("cuda")
    x_c = _cast_cuda_autocast_fp(x, dt)
    dq_c = _cast_cuda_autocast_fp(dh_q, dt) if has_q else dh_q
    dk_c = _cast_cuda_autocast_fp(dh_kv_k, dt) if has_k else dh_kv_k
    dv_c = _cast_cuda_autocast_fp(dh_kv_v, dt) if has_v else dh_kv_v
    ds_c = _cast_cuda_autocast_fp(dsum, dt) if has_dsum else dsum
    # Keep `weight` and `rstd` strictly FP32
    with torch.amp.autocast("cuda", enabled=False):
        return _s14_rmsnorm_bwd_asym_kv_dsum_v1(
            x_c,
            weight,
            rstd,
            dq_c,
            dk_c,
            dv_c,
            ds_c,
            has_q,
            has_k,
            has_v,
            has_dsum,
            B,
            L,
            n_prefix,
            T,
            H,
            W,
            stride,
        )


_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl(
    "s14_rmsnorm_bwd_asym_kv_dsum_v1", _s14_rmsnorm_bwd_asym_kv_dsum_autocast_cuda, "AutocastCUDA"
)


@torch.library.custom_op("second_opt::s14_fused_add_cat_prefix_v1", mutates_args=())
def _s14_fused_add_cat_prefix_v1(regs: torch.Tensor, x_tok: torch.Tensor, res_tok: torch.Tensor) -> torch.Tensor:
    """1-pass fused `cat([regs, x_tok + res_tok], dim=1)` for `H -> G/A/Y` register transitions."""
    target_dtype = _resolve_cuda_compute_dtype(x_tok)
    rc = _cast_cuda_autocast_fp(regs, target_dtype).contiguous()
    xc = _cast_cuda_autocast_fp(x_tok, target_dtype).contiguous()
    sc = _cast_cuda_autocast_fp(res_tok, target_dtype).contiguous()
    B, R, D = rc.shape
    L_tok = xc.shape[1]
    out = torch.empty((B, R + L_tok, D), device=xc.device, dtype=target_dtype)
    if R == 0:
        if L_tok > 0:
            out.copy_((xc.float() + sc.float()).to(dtype=target_dtype))
        return out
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


@_s14_fused_add_cat_prefix_v1.register_fake
def _(regs: torch.Tensor, x_tok: torch.Tensor, res_tok: torch.Tensor) -> torch.Tensor:
    out_dt = _resolve_cuda_compute_dtype(x_tok)
    return torch.empty((regs.shape[0], regs.shape[1] + x_tok.shape[1], regs.shape[2]), device=x_tok.device, dtype=out_dt)


def _s14_fused_add_cat_prefix_autocast_cuda(regs, x_tok, res_tok):
    dt = torch.get_autocast_dtype("cuda")
    regs_c = _cast_cuda_autocast_fp(regs, dt)
    x_c = _cast_cuda_autocast_fp(x_tok, dt)
    r_c = _cast_cuda_autocast_fp(res_tok, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _s14_fused_add_cat_prefix_v1(regs_c, x_c, r_c)


_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl(
    "s14_fused_add_cat_prefix_v1", _s14_fused_add_cat_prefix_autocast_cuda, "AutocastCUDA"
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


_s14_fused_add_cat_prefix_v1.register_autograd(_fused_add_cat_prefix_bwd, setup_context=_fused_add_cat_prefix_setup_ctx)


def _impl_s14_nvfp4_bhld_quant_delayed(
    attn_bhld: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
    use_sr_col: bool = False,
    advance_sr_seed: bool = True,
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

    recomputing = _is_checkpoint_recomputing()
    ckpt_pass1 = _is_checkpoint_first_pass()
    sr_col_on = bool(use_sr_col and need_col)
    replay = _ckpt_pop("bhld") if recomputing else None
    sr_seed_override: torch.Tensor | None = None
    amax_override: torch.Tensor | None = None
    if replay is not None:
        use_exact, col_seed, sr_seed_override, amax_override = replay
        suppress_ring_update = True
    else:
        seeded = _is_ring_site_seeded(amax_ring, s_idx)
        use_exact = bool(force_exact_amax) or (not seeded)
        suppress_ring_update = bool(recomputing)
        if sr_col_on:
            col_seed = _next_sr_seed() & 0x7FFFFFFF
            if ac.is_cuda and advance_sr_seed and (not recomputing):
                _advance_gpu_sr_seed(ac.device)
        else:
            col_seed = 0
        if ckpt_pass1:
            gpu_snap = _get_gpu_sr_seed_buf(ac.device).clone() if (sr_col_on and ac.is_cuda) else None
            amax_snap = amax_ring[s_idx, 4:5].clone() if (not use_exact) else None
            _ckpt_record("bhld", (use_exact, col_seed, gpu_snap, amax_snap))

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
        if sr_col_on:
            sr_seed_buf = sr_seed_override if sr_seed_override is not None else _get_gpu_sr_seed_buf(ac.device)
        else:
            sr_seed_buf = amax_ring[s_idx, 4:5]

        if use_exact:
            a_flat = ac.contiguous()
            N_el = M * C
            amax_i32 = torch.zeros((1,), device=ac.device, dtype=torch.int32)
            _nvfp4_fused_amax_kernel[(min(max(1, _ceil_div(N_el, 8192)), 592),)](
                a_flat, a_flat, amax_i32, N_el, FUSE_MODE=0, BLOCK=8192, num_warps=8
            )
            scale_mult = (4.0 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
            capturing_wr = bool(ac.is_cuda and torch.cuda.is_current_stream_capturing())
            track_next = (not bool(force_exact_amax)) and (not suppress_ring_update)
            init_history = track_next and (not capturing_wr)
            if init_history:
                amax_ring[s_idx, 5:6].zero_()
            _wave7_nvfp4_bhld_single_load_128x128_kernel[(num_r_tiles, num_c_tiles)](
                ac,
                q64_mat,
                amax_i32,
                amax_ring[s_idx, 5:6],
                s_global,
                q_row_u16,
                s_row_u32,
                q_col_u16,
                s_col_u32,
                sr_seed_buf,
                ac.stride(0),
                ac.stride(1),
                ac.stride(2),
                M,
                R_pad,
                L,
                C,
                D,
                num_c_atoms,
                num_r_atoms,
                col_seed,
                float(scale_mult),
                USE_RHT=bool(use_rht),
                USE_SR=False,
                USE_PTX=use_ptx,
                NEED_ROW=bool(need_row),
                NEED_COL=bool(need_col),
                TRACK_NEXT_AMAX=track_next,
                IS_DELAYED=False,
                SR_COL=sr_col_on,
                USE_GPU_SEED=sr_col_on,
                num_warps=4 if use_rht else 8,
                **_rtn_occupancy_kw(4 if use_rht else 8, sr_col_on),
            )
            if init_history:
                amax_ring[s_idx, :5].copy_(amax_ring[s_idx, 5:6].expand(5))
                amax_ring[s_idx, 5:6].zero_()
                _mark_ring_site_seeded(amax_ring, s_idx)
        else:
            scale_mult = float(headroom) / NVFP4_MAX_PRODUCT
            amax_in_buf = amax_override if amax_override is not None else amax_ring[s_idx, 4:5]
            bh_args = (
                ac,
                q64_mat,
                amax_in_buf,
                amax_ring[s_idx, 5:6],
                s_global,
                q_row_u16,
                s_row_u32,
                q_col_u16,
                s_col_u32,
                sr_seed_buf,
                ac.stride(0),
                ac.stride(1),
                ac.stride(2),
                M,
                R_pad,
                L,
                C,
                D,
                num_c_atoms,
                num_r_atoms,
                col_seed,
                float(scale_mult),
            )
            bh_kw = {
                "USE_RHT": bool(use_rht),
                "USE_SR": False,
                "USE_PTX": use_ptx,
                "NEED_ROW": bool(need_row),
                "NEED_COL": bool(need_col),
                "TRACK_NEXT_AMAX": not suppress_ring_update,
                "IS_DELAYED": True,
                "SR_COL": sr_col_on,
                "USE_GPU_SEED": sr_col_on,
                "num_warps": 4 if use_rht else 8,
                **_rtn_occupancy_kw(4 if use_rht else 8, sr_col_on),
            }
            if (
                M >= 16
                and (M % 16 == 0)
                and (R_pad % 16 == 0)
                and (C % 16 == 0)
                and (D % 16 == 0)
                and L > 1
                and ac.stride(0) >= 16
                and (ac.stride(0) % 16 == 0)
                and ac.stride(1) >= 16
                and (ac.stride(1) % 16 == 0)
                and ac.stride(2) >= 16
                and (ac.stride(2) % 16 == 0)
                and num_c_atoms > 1
                and num_r_atoms > 1
                and amax_ring.is_contiguous()
                and amax_ring.dtype == torch.int32
                and ((ac.data_ptr() | amax_ring.data_ptr() | amax_in_buf.data_ptr() | sr_seed_buf.data_ptr()) & 15) == 0
            ):
                bh_key = (
                    "bhld",
                    ac.device.index,
                    ac.dtype,
                    bool(use_rht),
                    use_ptx,
                    bool(need_row),
                    bool(need_col),
                    (s_idx & 1),
                    L % 16 == 0,
                    num_c_atoms % 16 == 0,
                    num_r_atoms % 16 == 0,
                    sr_col_on,
                    not suppress_ring_update,
                    amax_override is None,
                )
                _fast_triton_launch(
                    _wave7_nvfp4_bhld_single_load_128x128_kernel,
                    bh_key,
                    (num_r_tiles, num_c_tiles),
                    bh_args,
                    bh_kw,
                    ac.device,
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

    # PyTorch reference fallback (CPU / M == 0)
    a_blc = ac.transpose(1, 2).reshape(M, C).contiguous()
    if use_exact:
        qr, sr, qc, sc, sg, post_max = _nvfp4_single_load_pytorch_impl(
            a_blc, a_blc, 0, bool(use_rht), False, col_seed, bool(need_row), bool(need_col), s_global_override=None,
            use_sr_col=sr_col_on,
        )
        if (not force_exact_amax) and (not suppress_ring_update):
            amax_ring[s_idx, :5] = _float_to_pos_i32(post_max)
            amax_ring[s_idx, 5] = 0
            if post_max > 0.0:
                _mark_ring_site_seeded(amax_ring, s_idx)
        return qr, sr, qc, sc, sg
    amax_in_cpu = amax_override if amax_override is not None else amax_ring[s_idx, 4:5]
    active_f32 = amax_in_cpu.view(torch.float32).to(device=ac.device)
    sg_ov = torch.where(
        active_f32 > 0.0,
        torch.clamp(active_f32 * (float(headroom) / NVFP4_MAX_PRODUCT), min=1e-12),
        torch.full_like(active_f32, 1.0 / 6.0),
    )
    qr, sr, qc, sc, sg, post_max = _nvfp4_single_load_pytorch_impl(
        a_blc, a_blc, 0, bool(use_rht), False, col_seed, bool(need_row), bool(need_col), s_global_override=sg_ov,
        use_sr_col=sr_col_on,
    )
    if not suppress_ring_update:
        post_i32 = _float_to_pos_i32(post_max)
        if post_i32 > int(amax_ring[s_idx, 5].item()):
            amax_ring[s_idx, 5] = post_i32
    return qr, sr, qc, sc, sg


@torch.library.custom_op("second_opt::s14_nvfp4_bhld_quant_delayed_v1", mutates_args=("amax_ring",))
def _s14_nvfp4_bhld_quant_delayed_v1(
    attn_bhld: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
    use_sr_col: bool = False,
    advance_sr_seed: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch coalesced strided `BHLD -> BLC` Dual-Axis NVFP4 quant backed by 4-step GPU `amax_ring`."""
    return _impl_s14_nvfp4_bhld_quant_delayed(
        attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col, advance_sr_seed
    )


def _exec_nvfp4_bhld_quant_delayed(
    attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col=False, advance_sr_seed=True
):
    if _use_eager_fastpath(attn_bhld) and _use_eager_fastpath(amax_ring):
        return _impl_s14_nvfp4_bhld_quant_delayed(
            attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col, advance_sr_seed
        )
    return _s14_nvfp4_bhld_quant_delayed_v1(
        attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col, advance_sr_seed
    )


@_s14_nvfp4_bhld_quant_delayed_v1.register_fake
def _(attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col=False, advance_sr_seed=True):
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


def _s14_nvfp4_bhld_autocast_cuda(attn_bhld, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col=False, advance_sr_seed=True):
    dt = torch.get_autocast_dtype("cuda")
    a_c = _cast_cuda_autocast_fp(attn_bhld, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _s14_nvfp4_bhld_quant_delayed_v1(
            a_c, amax_ring, site_idx, headroom, use_rht, need_row, need_col, force_exact_amax, use_sr_col, advance_sr_seed
        )


_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl(
    "s14_nvfp4_bhld_quant_delayed_v1", _s14_nvfp4_bhld_autocast_cuda, "AutocastCUDA"
)

# Prevent AOTAutograd/Inductor CSE from merging independent QKV stateful ring/SR quantizer calls!
for _s14_eff_op in (
    _s14_fused_rmsnorm_nvfp4_quant_v1,
    _s14_nvfp4_batched3_delayed_v1,
    _s14_nvfp4_bhld_quant_delayed_v1,
):
    _s14_eff_op.register_effect(torch.library.EffectType.ORDERED)


def _impl_s14_mxfp8_quant_packed2(
    x0: torch.Tensor,
    x1: torch.Tensor,
    pack_mode: int,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch packed-2 Dual-Axis `SWIZZLE_32_4_4` MXFP8 quant (`pack_mode=0`: weights, `1`: grads)."""
    if x0.ndim != 2 or x1.shape != x0.shape:
        raise ValueError(f"Expected 2 identical 2D shapes, got {tuple(x0.shape)}, {tuple(x1.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x0)
    c0 = (x0.to(dtype=target_dtype) if x0.dtype != target_dtype else x0).contiguous()
    c1 = (x1.to(dtype=target_dtype) if x1.dtype != target_dtype else x1).contiguous()
    R, C = c0.shape
    pm = int(pack_mode)
    if pm not in (0, 1):
        raise ValueError(f"Expected pack_mode in (0, 1), got {pm}")
    if pm == 0 and (R % 128 != 0 or C % 32 != 0):
        raise ValueError(f"pack_mode=0 requires R % 128 == 0 and C % 32 == 0, got {(R, C)}")
    if pm == 1 and (C % 128 != 0):
        raise ValueError(f"pack_mode=1 requires C % 128 == 0, got {(R, C)}")
    out_fp8 = torch.float8_e4m3fn
    R_pad = _pad_up(R, 32)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    dev = c0.device

    if _HAS_TRITON and c0.is_cuda and R > 0 and C > 0 and (need_row or need_col):
        if need_row:
            if pm == 0:
                qr = torch.empty((2, R_pad, C), device=dev, dtype=out_fp8)
                sr_u8 = torch.empty((2, num_r_tiles * 128, num_c_tiles * 4), device=dev, dtype=torch.uint8)
            else:
                qr = torch.empty((R_pad, 2 * C), device=dev, dtype=out_fp8)
                sr_u8 = torch.empty((num_r_tiles * 128, (2 * num_c_tiles) * 4), device=dev, dtype=torch.uint8)
        else:
            qr = _empty_sentinel(dev, out_fp8)
            sr_u8 = _empty_sentinel(dev, torch.uint8)

        if need_col:
            if pm == 0:
                qc = torch.empty((C, 2 * R_pad), device=dev, dtype=out_fp8)
                sc_u8 = torch.empty((num_c_tiles * 128, (2 * num_r_tiles) * 4), device=dev, dtype=torch.uint8)
            else:
                qc = torch.empty((2 * C, R_pad), device=dev, dtype=out_fp8)
                sc_u8 = torch.empty(((2 * num_c_tiles) * 128, num_r_tiles * 4), device=dev, dtype=torch.uint8)
        else:
            qc = _empty_sentinel(dev, out_fp8)
            sc_u8 = _empty_sentinel(dev, torch.uint8)

        qr_arg = qr if need_row else qc
        sr_u32 = sr_u8.view(-1).view(torch.uint32) if need_row else sc_u8.view(-1).view(torch.uint32)
        qc_arg = qc if need_col else qr_arg
        sc_arg = sc_u8.view(-1) if need_col else sr_u8.view(-1)

        p2_args = (c0, c1, qr_arg, sr_u32, qc_arg, sc_arg, R, R_pad, C, num_r_tiles, num_c_tiles)
        p2_kw = {
            "FP8_MAX": FP8_E4M3_MAX,
            "PACK_MODE": pm,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "num_warps": 4,
        }
        grid = (num_r_tiles * 4, num_c_tiles, 2)
        if (
            R >= 16
            and (R % 16 == 0)
            and (R_pad % 16 == 0)
            and (C % 16 == 0)
            and num_r_tiles > 1
            and num_c_tiles > 1
            and ((c0.data_ptr() | c1.data_ptr()) & 15) == 0
        ):
            p2_key = (
                "mxfp8_p2",
                dev.index,
                c0.dtype,
                pm,
                bool(need_row),
                bool(need_col),
                num_r_tiles % 16 == 0,
                num_c_tiles % 16 == 0,
            )
            _fast_triton_launch(_s14_mxfp8_quant_packed2_kernel, p2_key, grid, p2_args, p2_kw, dev)
        else:
            _s14_mxfp8_quant_packed2_kernel[grid](*p2_args, **p2_kw)

        return (
            qr if need_row else torch.empty((0,), device=dev, dtype=out_fp8),
            sr_u8.view(torch.float8_e8m0fnu) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            qc if need_col else torch.empty((0,), device=dev, dtype=out_fp8),
            sc_u8.view(torch.float8_e8m0fnu) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )

    # Pure PyTorch reference fallback (CPU or R == 0)
    if R == 0:
        if need_row:
            qr = torch.empty((2, 0, C) if pm == 0 else (0, 2 * C), device=dev, dtype=out_fp8)
            sr = torch.empty(
                (2, 0, num_c_tiles * 4) if pm == 0 else (0, 2 * num_c_tiles * 4),
                device=dev,
                dtype=torch.float8_e8m0fnu,
            )
        else:
            qr = torch.empty((0,), device=dev, dtype=out_fp8)
            sr = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
        if need_col:
            qc = torch.empty((C, 0) if pm == 0 else (2 * C, 0), device=dev, dtype=out_fp8)
            sc = torch.empty(
                (num_c_tiles * 128, 0) if pm == 0 else (2 * num_c_tiles * 128, 0),
                device=dev,
                dtype=torch.float8_e8m0fnu,
            )
        else:
            qc = torch.empty((0,), device=dev, dtype=out_fp8)
            sc = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
        return qr, sr, qc, sc
    c0_eff = c0.to(torch.bfloat16).float() if (pm == 0 and c0.dtype == torch.float32) else c0.float()
    c1_eff = c1.to(torch.bfloat16).float() if (pm == 0 and c1.dtype == torch.float32) else c1.float()
    c0_pad = F.pad(c0_eff, (0, 0, 0, R_pad - R)) if R_pad != R else c0_eff
    c1_pad = F.pad(c1_eff, (0, 0, 0, R_pad - R)) if R_pad != R else c1_eff
    if pm == 0:
        if need_row:
            q0, s0 = _quantize_mxfp8_axis_pytorch(c0_pad, out_is_e5m2=False)
            q1, s1 = _quantize_mxfp8_axis_pytorch(c1_pad, out_is_e5m2=False)
            qr, sr = torch.stack([q0, q1], dim=0), torch.stack([s0, s1], dim=0)
        else:
            qr = torch.empty((0,), device=dev, dtype=out_fp8)
            sr = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
        if need_col:
            cat_w = torch.cat([c0_pad, c1_pad], dim=0)
            qc, sc = _quantize_mxfp8_axis_pytorch(cat_w.t().contiguous(), out_is_e5m2=False)
        else:
            qc = torch.empty((0,), device=dev, dtype=out_fp8)
            sc = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
    else:
        cat_g = torch.cat([c0_pad, c1_pad], dim=1)
        if need_row:
            qr, sr = _quantize_mxfp8_axis_pytorch(cat_g, out_is_e5m2=False)
        else:
            qr = torch.empty((0,), device=dev, dtype=out_fp8)
            sr = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
        if need_col:
            qc, sc = _quantize_mxfp8_axis_pytorch(cat_g.t().contiguous(), out_is_e5m2=False)
        else:
            qc = torch.empty((0,), device=dev, dtype=out_fp8)
            sc = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
    return qr, sr, qc, sc


@torch.library.custom_op("second_opt::s14_mxfp8_quant_packed2_v1", mutates_args=())
def _s14_mxfp8_quant_packed2_v1(
    x0: torch.Tensor,
    x1: torch.Tensor,
    pack_mode: int,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch packed-2 Dual-Axis `SWIZZLE_32_4_4` MXFP8 quant (`pack_mode=0`: weights, `1`: grads)."""
    return _impl_s14_mxfp8_quant_packed2(x0, x1, pack_mode, need_row, need_col)


def _exec_mxfp8_quant_packed2(
    x0: torch.Tensor,
    x1: torch.Tensor,
    pack_mode: int,
    need_row: bool,
    need_col: bool,
):
    if _use_eager_fastpath(x0) and _use_eager_fastpath(x1):
        return _impl_s14_mxfp8_quant_packed2(x0, x1, pack_mode, need_row, need_col)
    return _s14_mxfp8_quant_packed2_v1(x0, x1, pack_mode, need_row, need_col)


@_s14_mxfp8_quant_packed2_v1.register_fake
def _(x0, x1, pack_mode, need_row, need_col):
    R, C = x0.shape
    pm = int(pack_mode)
    R_pad = _pad_up(R, 32)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    dev = x0.device
    out_fp8 = torch.float8_e4m3fn
    if need_row:
        if pm == 0:
            qr = torch.empty((2, R_pad, C), device=dev, dtype=out_fp8)
            sr = torch.empty((2, num_r_tiles * 128, num_c_tiles * 4), device=dev, dtype=torch.float8_e8m0fnu)
        else:
            qr = torch.empty((R_pad, 2 * C), device=dev, dtype=out_fp8)
            sr = torch.empty((num_r_tiles * 128, (2 * num_c_tiles) * 4), device=dev, dtype=torch.float8_e8m0fnu)
    else:
        qr = torch.empty((0,), device=dev, dtype=out_fp8)
        sr = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
    if need_col:
        if pm == 0:
            qc = torch.empty((C, 2 * R_pad), device=dev, dtype=out_fp8)
            sc = torch.empty((num_c_tiles * 128, (2 * num_r_tiles) * 4), device=dev, dtype=torch.float8_e8m0fnu)
        else:
            qc = torch.empty((2 * C, R_pad), device=dev, dtype=out_fp8)
            sc = torch.empty(((2 * num_c_tiles) * 128, num_r_tiles * 4), device=dev, dtype=torch.float8_e8m0fnu)
    else:
        qc = torch.empty((0,), device=dev, dtype=out_fp8)
        sc = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
    return qr, sr, qc, sc


def _s14_mxfp8_quant_packed2_autocast_cuda(x0, x1, pack_mode, need_row, need_col):
    dt = torch.get_autocast_dtype("cuda")
    c0 = _cast_cuda_autocast_fp(x0, dt)
    c1 = _cast_cuda_autocast_fp(x1, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _s14_mxfp8_quant_packed2_v1(c0, c1, pack_mode, need_row, need_col)


_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl(
    "s14_mxfp8_quant_packed2_v1", _s14_mxfp8_quant_packed2_autocast_cuda, "AutocastCUDA"
)


def _impl_s14_split2_bf16(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if src.ndim != 2 or (src.shape[1] % 2 != 0):
        raise ValueError(f"Expected 2D [M, 2*N] tensor, got {tuple(src.shape)}")
    sc = src.contiguous()
    M, N2 = sc.shape
    N = N2 // 2
    if M == 0 or N == 0:
        return (
            torch.empty((M, N), device=sc.device, dtype=sc.dtype),
            torch.empty((M, N), device=sc.device, dtype=sc.dtype),
        )
    if _HAS_TRITON and sc.is_cuda:
        a = torch.empty((M, N), device=sc.device, dtype=sc.dtype)
        b = torch.empty((M, N), device=sc.device, dtype=sc.dtype)
        BR, BC = 32, 128
        grid = (_ceil_div(M, BR), _ceil_div(N, BC))
        if ((sc.data_ptr() | a.data_ptr() | b.data_ptr()) & 15) == 0:
            ck_key = ("s14_split2", sc.device.index, sc.dtype, _int_spec_tag(M), _int_spec_tag(N))
            _fast_triton_launch(
                _s14_split2_bf16_kernel,
                ck_key,
                grid,
                (sc, a, b, M, N),
                {"BLOCK_R": BR, "BLOCK_C": BC, "num_warps": 4},
                sc.device,
            )
        else:
            _s14_split2_bf16_kernel[grid](sc, a, b, M, N, BLOCK_R=BR, BLOCK_C=BC, num_warps=4)
        return a, b
    return sc[:, :N].contiguous(), sc[:, N:].contiguous()


@torch.library.custom_op("second_opt::s14_split2_bf16_v1", mutates_args=())
def _s14_split2_bf16_v1(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """1-launch coalesced de-interleave `[M, 2*N] -> (a[M, N], b[M, N])`."""
    return _impl_s14_split2_bf16(src)


@_s14_split2_bf16_v1.register_fake
def _(src: torch.Tensor):
    M, N2 = src.shape
    N = N2 // 2
    return (
        torch.empty((M, N), device=src.device, dtype=src.dtype),
        torch.empty((M, N), device=src.device, dtype=src.dtype),
    )


def _s14_split2_bf16_autocast_cuda(src: torch.Tensor):
    with torch.amp.autocast("cuda", enabled=False):
        return _s14_split2_bf16_v1(src)


_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl(
    "s14_split2_bf16_v1", _s14_split2_bf16_autocast_cuda, "AutocastCUDA"
)


def _exec_split2_bf16(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(src):
        return _impl_s14_split2_bf16(src)
    return _s14_split2_bf16_v1(src)


def _impl_s14_add_rmsnorm_asym_kv_single_read(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    B: int,
    L: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
    dual_q: bool,
    dual_kv: bool,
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
    """Single-read `(Add+)RMSNorm` + Q-MXFP8 + AsymKV-Pool + Dual-Axis KV-MXFP8 (deletes 2nd `134 MB` `x_eff` read!)."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [B*L, D] tensor, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    if has_residual:
        if residual.shape != xc.shape:
            raise ValueError(f"residual shape {tuple(residual.shape)} != x shape {tuple(xc.shape)}")
        rc = (residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual).contiguous()
    else:
        rc = xc
    wc = weight.contiguous()
    M, D = xc.shape
    if M != B * L:
        raise ValueError(f"M={M} does not match B*L={B * L}")
    if D % 32 != 0:
        raise ValueError(f"MXFP8 requires D % 32 == 0, got D={D}")
    s = max(1, int(stride))
    H_k = (H + s - 1) // s
    W_k = (W + s - 1) // s
    L_kv = n_prefix + H * W + max(0, T - 1) * H_k * W_k
    M_kv = B * L_kv
    M_pad = _pad_up(M, 32)
    M_kv_pad = _pad_up(M_kv, 32)
    out_fp8 = torch.float8_e4m3fn
    dev = xc.device

    if _HAS_TRITON and xc.is_cuda and T > 1 and s in (2, 3, 4) and M > 0 and D > 0:
        num_q_r_tiles = _ceil_div(M_pad, 128)
        num_kv_r_tiles = _ceil_div(M_kv_pad, 128)
        num_c_tiles = _ceil_div(D, 128)
        q_tail_start_blk = M // 32
        tail_q_blocks = max(0, num_q_r_tiles * 4 - q_tail_start_blk)

        x_sum = torch.empty((M, D), device=dev, dtype=target_dtype) if has_residual else torch.empty((0,), device=dev, dtype=target_dtype)
        rstd = torch.empty((M,), device=dev, dtype=torch.float32)
        h_row = torch.empty((M_pad, D), device=dev, dtype=out_fp8)
        sh_row_u8 = torch.empty((num_q_r_tiles * 128, num_c_tiles * 4), device=dev, dtype=torch.uint8)
        hkv_row = torch.empty((M_kv_pad, D), device=dev, dtype=out_fp8)
        shkv_row_u8 = torch.empty((num_kv_r_tiles * 128, num_c_tiles * 4), device=dev, dtype=torch.uint8)
        if dual_kv:
            hkv_col_t = torch.empty((D, M_kv_pad), device=dev, dtype=out_fp8)
            shkv_col_u8 = torch.empty((num_c_tiles * 128, num_kv_r_tiles * 4), device=dev, dtype=torch.uint8)
        else:
            hkv_col_t = torch.empty((0,), device=dev, dtype=out_fp8)
            shkv_col_u8 = torch.empty((0,), device=dev, dtype=torch.uint8)

        sr_args = (
            xc,
            rc,
            wc,
            x_sum if has_residual else xc,
            rstd,
            h_row,
            sh_row_u8.view(-1).view(torch.uint32),
            hkv_row,
            shkv_row_u8.view(-1).view(torch.uint32),
            hkv_col_t if dual_kv else hkv_row,
            shkv_col_u8.view(-1) if dual_kv else shkv_row_u8.view(-1),
            M,
            M_pad,
            M_kv,
            M_kv_pad,
            D,
            L,
            L_kv,
            n_prefix,
            H,
            W,
            H_k,
            W_k,
            num_q_r_tiles,
            num_kv_r_tiles,
            num_c_tiles,
            q_tail_start_blk,
        )
        sr_kw = {
            "eps": float(eps),
            "STRIDE": s,
            "FP8_MAX": FP8_E4M3_MAX,
            "HAS_RESIDUAL": bool(has_residual),
            "DUAL_KV": bool(dual_kv),
            "num_warps": 4,
        }
        grid_sr = (num_kv_r_tiles * 4 + tail_q_blocks,)
        if (
            M >= 16
            and (M % 16 == 0)
            and (M_pad % 16 == 0)
            and (M_kv % 16 == 0)
            and (M_kv_pad % 16 == 0)
            and (D % 16 == 0)
            and num_q_r_tiles > 1
            and num_kv_r_tiles > 1
            and num_c_tiles > 1
            and ((xc.data_ptr() | rc.data_ptr() | wc.data_ptr()) & 15) == 0
        ):
            sr_key = (
                "asym_sr",
                dev.index,
                xc.dtype,
                wc.dtype,
                float(eps),
                s,
                bool(has_residual),
                bool(dual_kv),
                _int_spec_tag(L),
                _int_spec_tag(L_kv),
                _int_spec_tag(n_prefix),
                _int_spec_tag(H),
                _int_spec_tag(W),
                _int_spec_tag(H_k),
                _int_spec_tag(W_k),
                _int_spec_tag(num_q_r_tiles),
                _int_spec_tag(num_kv_r_tiles),
                _int_spec_tag(num_c_tiles),
                _int_spec_tag(q_tail_start_blk),
            )
            _fast_triton_launch(_s14_add_rmsnorm_asym_kv_single_read_kernel, sr_key, grid_sr, sr_args, sr_kw, dev)
        else:
            _s14_add_rmsnorm_asym_kv_single_read_kernel[grid_sr](*sr_args, **sr_kw)

        if dual_q:
            h_col_t = torch.empty((D, M_pad), device=dev, dtype=out_fp8)
            sh_col_u8 = torch.empty((num_c_tiles * 128, num_q_r_tiles * 4), device=dev, dtype=torch.uint8)
            r2c_args = (
                h_row,
                sh_row_u8.view(-1),
                h_col_t,
                sh_col_u8.view(-1),
                M_pad,
                D,
                num_q_r_tiles,
                num_c_tiles,
            )
            r2c_kw = {"FP8_MAX": FP8_E4M3_MAX, "num_warps": 4}
            grid_r2c = (num_q_r_tiles * 4, num_c_tiles)
            if (
                M_pad >= 16
                and (M_pad % 16 == 0)
                and (D % 16 == 0)
                and num_q_r_tiles > 1
                and num_c_tiles > 1
            ):
                r2c_key = ("r2c", dev.index, num_q_r_tiles % 16 == 0, num_c_tiles % 16 == 0)
                _fast_triton_launch(_s14_mxfp8_row_to_col_t_kernel, r2c_key, grid_r2c, r2c_args, r2c_kw, dev)
            else:
                _s14_mxfp8_row_to_col_t_kernel[grid_r2c](*r2c_args, **r2c_kw)
            sh_col = sh_col_u8.view(torch.float8_e8m0fnu)
        else:
            h_col_t = torch.empty((0,), device=dev, dtype=out_fp8)
            sh_col = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)

        return (
            x_sum,
            rstd,
            h_row,
            sh_row_u8.view(torch.float8_e8m0fnu),
            h_col_t,
            sh_col,
            hkv_row,
            shkv_row_u8.view(torch.float8_e8m0fnu),
            hkv_col_t,
            shkv_col_u8.view(torch.float8_e8m0fnu),
        )

    # Exact fallback (T <= 1, odd stride, CPU, or empty)
    x_sum, _, rstd, h_row, sh_row, h_col_t, sh_col = _impl_s14_fused_rmsnorm_mxfp8_quant(
        xc, rc, wc, eps, has_residual, False, dual_q
    )
    x_eff = x_sum if has_residual else xc
    hkv_row, shkv_row, hkv_col_t, shkv_col = _asym_kv_pool_mxfp8_quant_v1(
        x_eff, rstd, wc, B, L, n_prefix, T, H, W, s, dual_kv
    )
    return x_sum, rstd, h_row, sh_row, h_col_t, sh_col, hkv_row, shkv_row, hkv_col_t, shkv_col


@torch.library.custom_op("second_opt::s14_add_rmsnorm_asym_kv_single_read_v1", mutates_args=())
def _s14_add_rmsnorm_asym_kv_single_read_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    B: int,
    L: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
    dual_q: bool,
    dual_kv: bool,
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
    """Single-read `(Add+)RMSNorm` + Q-MXFP8 + AsymKV-Pool + Dual-Axis KV-MXFP8."""
    return _impl_s14_add_rmsnorm_asym_kv_single_read(
        x, residual, weight, eps, has_residual, B, L, n_prefix, T, H, W, stride, dual_q, dual_kv
    )


def _exec_add_rmsnorm_asym_kv_single_read(
    x, residual, weight, eps, has_residual, B, L, n_prefix, T, H, W, stride, dual_q, dual_kv
):
    if _use_eager_fastpath(x) and (not has_residual or _use_eager_fastpath(residual)):
        return _impl_s14_add_rmsnorm_asym_kv_single_read(
            x, residual, weight, eps, has_residual, B, L, n_prefix, T, H, W, stride, dual_q, dual_kv
        )
    return _s14_add_rmsnorm_asym_kv_single_read_v1(
        x, residual, weight, eps, has_residual, B, L, n_prefix, T, H, W, stride, dual_q, dual_kv
    )


@_s14_add_rmsnorm_asym_kv_single_read_v1.register_fake
def _(x, residual, weight, eps, has_residual, B, L, n_prefix, T, H, W, stride, dual_q, dual_kv):
    M, D = x.shape
    s = max(1, int(stride))
    H_k = (H + s - 1) // s
    W_k = (W + s - 1) // s
    L_kv = n_prefix + H * W + max(0, T - 1) * H_k * W_k
    M_kv = B * L_kv
    M_pad = _pad_up(M, 32)
    M_kv_pad = _pad_up(M_kv, 32)
    num_q_r_tiles = _ceil_div(M_pad, 128)
    num_kv_r_tiles = _ceil_div(M_kv_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    out_dt = _resolve_cuda_compute_dtype(x)
    out_fp8 = torch.float8_e4m3fn
    dev = x.device
    return (
        torch.empty((M, D), device=dev, dtype=out_dt) if has_residual else torch.empty((0,), device=dev, dtype=out_dt),
        torch.empty((M,), device=dev, dtype=torch.float32),
        torch.empty((M_pad, D), device=dev, dtype=out_fp8),
        torch.empty((num_q_r_tiles * 128, num_c_tiles * 4), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((D, M_pad), device=dev, dtype=out_fp8) if dual_q else torch.empty((0,), device=dev, dtype=out_fp8),
        torch.empty((num_c_tiles * 128, num_q_r_tiles * 4), device=dev, dtype=torch.float8_e8m0fnu) if dual_q else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((M_kv_pad, D), device=dev, dtype=out_fp8),
        torch.empty((num_kv_r_tiles * 128, num_c_tiles * 4), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((D, M_kv_pad), device=dev, dtype=out_fp8) if dual_kv else torch.empty((0,), device=dev, dtype=out_fp8),
        torch.empty((num_c_tiles * 128, num_kv_r_tiles * 4), device=dev, dtype=torch.float8_e8m0fnu) if dual_kv else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
    )


def _s14_add_rmsnorm_asym_kv_single_read_autocast_cuda(
    x, residual, weight, eps, has_residual, B, L, n_prefix, T, H, W, stride, dual_q, dual_kv
):
    dt = torch.get_autocast_dtype("cuda")
    x_c = _cast_cuda_autocast_fp(x, dt)
    r_c = _cast_cuda_autocast_fp(residual, dt) if has_residual else residual
    # Keep `weight` strictly FP32
    with torch.amp.autocast("cuda", enabled=False):
        return _s14_add_rmsnorm_asym_kv_single_read_v1(
            x_c, r_c, weight, eps, has_residual, B, L, n_prefix, T, H, W, stride, dual_q, dual_kv
        )


_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl(
    "s14_add_rmsnorm_asym_kv_single_read_v1", _s14_add_rmsnorm_asym_kv_single_read_autocast_cuda, "AutocastCUDA"
)


# -----------------------------------------------------------------------------
# Zero-Dispatch Eager Fast-Path Helpers (compile via custom_op; eager via C-launch)
# -----------------------------------------------------------------------------


def _exec_rotate_amax_ring(amax_ring: torch.Tensor, need_bwd: bool = True) -> None:
    if (not need_bwd) or _is_checkpoint_recomputing():
        return
    if _use_eager_fastpath(amax_ring) and _rotate_amax_ring_kernel is not None:
        n_sites = int(amax_ring.shape[0])
        if (
            (n_sites & (n_sites - 1) == 0)
            and n_sites > 0
            and amax_ring.is_contiguous()
            and amax_ring.dtype == torch.int32
            and ((amax_ring.data_ptr() & 15) == 0)
        ):
            sr_buf = _get_gpu_sr_seed_buf(amax_ring.device)
            _fast_triton_launch(
                _rotate_amax_ring_kernel,
                ("rot", amax_ring.device.index, (sr_buf.data_ptr() & 15) == 0, n_sites, True),
                (1,),
                (amax_ring, sr_buf),
                {"N_SITES": n_sites, "ADVANCE_SR_SEED": True, "num_warps": 1},
                amax_ring.device,
            )
            return
    _nvfp4_rotate_amax_ring_v1(amax_ring)


def _exec_mxfp8_quant_swizzled(x: torch.Tensor, out_is_e5m2: bool, dual_axis: bool):
    if _fp8_exec_mxfp8_quant_swizzled is not None:
        return _fp8_exec_mxfp8_quant_swizzled(x, out_is_e5m2, True, dual_axis)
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
    if (
        _use_eager_fastpath(x)
        and _use_eager_fastpath(amax_ring)
        and _nvfp4_single_load_128x128_kernel is not None
        and x.shape[0] > 0
        and x.shape[1] > 0
        and (need_row or need_col)
    ):
        target_dtype = _resolve_cuda_compute_dtype(x)
        xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
        R, C = xc.shape
        s_idx = int(site_idx)
        recomputing = _is_checkpoint_recomputing()
        ckpt_pass1 = _is_checkpoint_first_pass()
        gpu_sr_on = bool(auto_sr and (use_sr or use_sr_col))
        replay = _ckpt_pop("delayed") if recomputing else None
        sr_seed_override: torch.Tensor | None = None
        amax_override: torch.Tensor | None = None
        if replay is not None:
            use_exact_path, eff_seed, sr_seed_override, amax_override = replay
            suppress_ring_update = True
        else:
            eff_seed = _next_sr_seed() if ((use_sr or use_sr_col) and auto_sr) else int(sr_seed)
            seeded = _is_ring_site_seeded(amax_ring, s_idx)
            use_exact_path = bool(force_exact_amax) or (not seeded)
            suppress_ring_update = bool(recomputing)
            if ckpt_pass1:
                gpu_snap = _get_gpu_sr_seed_buf(xc.device).clone() if (gpu_sr_on and xc.is_cuda) else None
                amax_snap = amax_ring[s_idx, 4:5].clone() if (not use_exact_path) else None
                _ckpt_record("delayed", (use_exact_path, eff_seed, gpu_snap, amax_snap))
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
            q64_mat = get_rht64_block_diag_bf16(dev) if use_rht else xc
            use_ptx = _is_blackwell_cuda(dev)
            q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
            s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
            q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
            s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
            a_in = amax_override if amax_override is not None else amax_ring[s_idx, 4:5]
            a_next = amax_ring[s_idx, 5:6]
            if gpu_sr_on:
                sr_seed_buf = sr_seed_override if sr_seed_override is not None else _get_gpu_sr_seed_buf(dev)
            else:
                sr_seed_buf = a_in
            eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if (use_sr or use_sr_col) else 0
            sl_args = (
                xc,
                xc,
                q64_mat,
                a_in,
                a_next,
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
                eff_seed_i,
                float(headroom) / NVFP4_MAX_PRODUCT,
            )
            sl_kw = {
                "FUSE_MODE": 0,
                "USE_RHT": bool(use_rht),
                "USE_SR": bool(use_sr),
                "USE_PTX": use_ptx,
                "NEED_ROW": bool(need_row),
                "NEED_COL": bool(need_col),
                "TRACK_NEXT_AMAX": not suppress_ring_update,
                "IS_DELAYED": True,
                "SR_COL": bool(use_sr_col),
                "IS_WEIGHT": bool(is_weight),
                "USE_GPU_SEED": gpu_sr_on,
                "num_warps": 4 if use_rht else 8,
                **_rtn_occupancy_kw(4 if use_rht else 8, bool(use_sr) or bool(use_sr_col)),
            }
            if (
                R >= 16
                and (R % 16 == 0)
                and (R_pad % 16 == 0)
                and (C % 16 == 0)
                and num_c_atoms > 1
                and num_r_atoms > 1
                and amax_ring.is_contiguous()
                and amax_ring.dtype == torch.int32
                and ((xc.data_ptr() | amax_ring.data_ptr() | a_in.data_ptr() | sr_seed_buf.data_ptr()) & 15) == 0
            ):
                sl_key = (
                    "sl1",
                    dev.index,
                    xc.dtype,
                    bool(use_rht),
                    bool(use_sr),
                    use_ptx,
                    bool(need_row),
                    bool(need_col),
                    (s_idx & 1),
                    num_c_atoms % 16 == 0,
                    num_r_atoms % 16 == 0,
                    _int_spec_tag(eff_seed_i),
                    bool(use_sr_col),
                    bool(is_weight),
                    gpu_sr_on,
                    not suppress_ring_update,
                    amax_override is None,
                )
                _fast_triton_launch(
                    _nvfp4_single_load_128x128_kernel, sl_key, (num_r_tiles, num_c_tiles), sl_args, sl_kw, dev
                )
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
            xc, xc, amax_i32, N, FUSE_MODE=0, BLOCK=8192, IS_WEIGHT=bool(is_weight), num_warps=8
        )
        scale_mult = (4.0 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
        capturing_wr = bool(xc.is_cuda and torch.cuda.is_current_stream_capturing())
        track_next = (not bool(force_exact_amax)) and (not suppress_ring_update)
        init_history = track_next and (not capturing_wr)
        if init_history:
            amax_ring[s_idx, 5:6].zero_()
        res = _launch_single_load_cuda(
            xc,
            xc,
            amax_i32,
            amax_ring[s_idx, 5:6],
            scale_mult,
            0,
            bool(use_rht),
            bool(use_sr),
            eff_seed,
            bool(need_row),
            bool(need_col),
            track_next,
            is_delayed=False,
            use_sr_col=bool(use_sr_col),
            is_weight=bool(is_weight),
            use_gpu_seed=gpu_sr_on,
            sr_seed_override=sr_seed_override,
        )
        if init_history:
            amax_ring[s_idx, :5].copy_(amax_ring[s_idx, 5:6].expand(5))
            amax_ring[s_idx, 5:6].zero_()
            _mark_ring_site_seeded(amax_ring, s_idx)
        return res
    return _nvfp4_single_load_delayed_v1(
        x,
        empty,
        amax_ring,
        site_idx,
        headroom,
        0,
        use_rht,
        use_sr,
        auto_sr,
        sr_seed,
        need_row,
        need_col,
        force_exact_amax,
        use_sr_col,
        is_weight,
        False,
    )


def _exec_nvfp4_single_load_dual(
    x: torch.Tensor,
    empty: torch.Tensor,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int | None,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
    *,
    use_gpu_seed: bool | None = None,
    sr_seed_override: torch.Tensor | None = None,
):
    """Exact-amax single-load Dual-Axis NVFP4 quantizer.

    Explicit integer `sr_seed` (including `0`) is always honored deterministically with `USE_GPU_SEED=False`
    unless `use_gpu_seed=True` was requested by `_exec_nvfp4_single_load_dual_auto_sr`. Pass `sr_seed=None`
    or call `_exec_nvfp4_single_load_dual_auto_sr` for automatic per-step SR draws.
    """
    if sr_seed is None:
        return _exec_nvfp4_single_load_dual_auto_sr(
            x, empty, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight
        )
    eff_seed = int(sr_seed)
    gpu_sr_on = bool((use_sr or use_sr_col) and bool(use_gpu_seed))
    if (
        _use_eager_fastpath(x)
        and _nvfp4_fused_amax_kernel is not None
        and x.shape[0] > 0
        and x.shape[1] > 0
        and (need_row or need_col)
    ):
        target_dtype = _resolve_cuda_compute_dtype(x)
        xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
        N = xc.shape[0] * xc.shape[1]
        amax_i32 = torch.zeros((1,), device=xc.device, dtype=torch.int32)
        _nvfp4_fused_amax_kernel[(min(max(1, _ceil_div(N, 8192)), 592),)](
            xc, xc, amax_i32, N, FUSE_MODE=0, BLOCK=8192, IS_WEIGHT=bool(is_weight), num_warps=8
        )
        scale_mult = (4.0 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
        return _launch_single_load_cuda(
            xc,
            xc,
            amax_i32,
            amax_i32,
            scale_mult,
            0,
            bool(use_rht),
            bool(use_sr),
            eff_seed,
            bool(need_row),
            bool(need_col),
            False,
            is_delayed=False,
            use_sr_col=bool(use_sr_col),
            is_weight=bool(is_weight),
            use_gpu_seed=gpu_sr_on,
            sr_seed_override=sr_seed_override,
        )
    return _nvfp4_quant_dual_v1(x, empty, 0, use_rht, use_sr, eff_seed, need_row, need_col, use_sr_col, is_weight)


def _exec_nvfp4_single_load_dual_auto_sr(
    x: torch.Tensor,
    empty: torch.Tensor,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
):
    if _use_eager_fastpath(x):
        any_sr = bool(use_sr or use_sr_col)
        sr_seed_override: torch.Tensor | None = None
        if any_sr:
            replay = _ckpt_pop("exact_sr")
            if replay is not None:
                seed, sr_seed_override = replay
            else:
                seed = _next_sr_seed()
                if x.is_cuda and (not _is_checkpoint_recomputing()):
                    _advance_gpu_sr_seed(x.device)
                if _is_checkpoint_first_pass():
                    gpu_snap = _get_gpu_sr_seed_buf(x.device).clone() if x.is_cuda else None
                    _ckpt_record("exact_sr", (seed, gpu_snap))
        else:
            seed = 0
        return _exec_nvfp4_single_load_dual(
            x, empty, use_rht, use_sr, seed, need_row, need_col, use_sr_col, is_weight,
            use_gpu_seed=any_sr, sr_seed_override=sr_seed_override,
        )
    return _nvfp4_quant_dual_auto_sr_v1(x, empty, 0, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight)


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
    if _use_eager_fastpath(x) and _rmsnorm_bwd_multi_kernel is not None and x.shape[1] <= 8192 and x.shape[0] > 0:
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
            "D": D,
            "ROWS_PER_PROG": rpp,
            "BLOCK_D": BLOCK_D,
            "HAS_DY2": has_dy2,
            "HAS_DY3": has_dy3,
            "HAS_DY4": has_dy4,
            "HAS_DSUM": has_dsum,
            "num_warps": nw,
        }
        if (
            N >= 16
            and (N % 16 == 0)
            and (
                (
                    xc.data_ptr()
                    | wc.data_ptr()
                    | dy1c.data_ptr()
                    | dy2c.data_ptr()
                    | dy3c.data_ptr()
                    | dy4c.data_ptr()
                    | dsumc.data_ptr()
                    | rstdc.data_ptr()
                )
                & 15
            )
            == 0
        ):
            rb_key = (
                "rnbwd",
                xc.device.index,
                xc.dtype,
                wc.dtype,
                dy1c.dtype,
                dy2c.dtype,
                dy3c.dtype,
                dy4c.dtype,
                dsumc.dtype,
                rstdc.dtype,
                D,
                rpp,
                BLOCK_D,
                bool(has_dy2),
                bool(has_dy3),
                bool(has_dy4),
                bool(has_dsum),
                nw,
            )
            _fast_triton_launch(_rmsnorm_bwd_multi_kernel, rb_key, (n_progs,), rb_args, rb_kw, xc.device)
        else:
            _rmsnorm_bwd_multi_kernel[(n_progs,)](*rb_args, **rb_kw)
        return dx, dw_part.sum(dim=0).to(dtype=wc.dtype)
    return _rmsnorm_bwd_multi_v1(x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum)


# =============================================================================
# 3. Differentiable Autograd Primitives (`L2` Pure Lossless + `Q1` NVFP4)
# =============================================================================


class _S14AddRMSNormSharedQKVMXFP8Fn(torch.autograd.Function):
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
                orig_shape,
                M,
                has_res,
                bool(return_y),
                x_in.dtype,
                res_in.dtype if has_res else x_in.dtype,
                norm_w.dtype,
                wq.dtype,
                wk.dtype,
                wv.dtype,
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

        (
            x_eff,
            norm_w,
            rstd,
            h_col_t,
            sh_col,
            wq_col_t,
            swq_col,
            wk_col_t,
            swk_col,
            wv_col_t,
            swv_col,
        ) = ctx.saved_tensors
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
                has_gx = bool(has_res and grad_x_sum is not None and grad_x_sum.numel() > 0)
                gx_2d = grad_x_sum.reshape(M, -1) if has_gx else None
                if len(dh_terms) > 0:
                    dy1 = dh_terms[0]
                    dy2 = dh_terms[1] if len(dh_terms) > 1 else dy1
                    dy3 = dh_terms[2] if len(dh_terms) > 2 else dy1
                    dy4 = dh_terms[3] if len(dh_terms) > 3 else dy1
                    if gx_2d is not None:
                        gx_arg = gx_2d.to(dtype=dy1.dtype) if gx_2d.dtype != dy1.dtype else gx_2d
                        if not gx_arg.is_contiguous():
                            gx_arg = gx_arg.contiguous()
                    else:
                        gx_arg = dy1
                    dx_sum, dnw_raw = _exec_rmsnorm_bwd_multi(
                        x_eff,
                        norm_w,
                        dy1,
                        dy2,
                        dy3,
                        dy4,
                        gx_arg,
                        rstd,
                        len(dh_terms) > 1,
                        len(dh_terms) > 2,
                        len(dh_terms) > 3,
                        has_gx,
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


class _S14AddRMSNormAsymKVQKVMXFP8Fn(torch.autograd.Function):
    """`L2` Pure-Lossless Fused `(Add+)RMSNorm1 + AsymKV-FA3D MXFP8` (single-read norm+pool + packed-2 KV!)."""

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
        H_k = (H + s - 1) // s
        W_k = (W + s - 1) // s
        L_kv = n_prefix + H * W + max(0, T - 1) * H_k * W_k
        M_kv = B * L_kv
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_dw_kv = bool(need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_dwq or need_dw_kv)
        empty = _empty_sentinel(x_2d.device, x_2d.dtype) if _use_eager_fastpath(x_2d) else x_2d.new_empty((0,))
        packed_wkv = bool(
            wk.shape == wv.shape
            and wk.dtype == wv.dtype
            and (wk.shape[0] % 128 == 0)
            and (wk.shape[1] % 32 == 0)
        )

        with torch.amp.autocast("cuda", enabled=False):
            (
                x_sum_raw,
                rstd,
                h_row,
                sh_row,
                h_col_t,
                sh_col,
                hkv_row,
                shkv_row,
                hkv_col_t,
                shkv_col,
            ) = _exec_add_rmsnorm_asym_kv_single_read(
                x_2d,
                res_2d if has_res else empty,
                norm_w,
                float(eps),
                has_res,
                B,
                L,
                n_prefix,
                T,
                H,
                W,
                s,
                bool(need_dwq),
                need_dw_kv,
            )
            x_eff = x_sum_raw if has_res else x_2d
            wq_row, swq_row, wq_col_t, swq_col = _exec_mxfp8_quant_swizzled(wq, False, need_dh)
            q = _mxfp8_scaled_mm(h_row, sh_row, wq_row.t(), swq_row)
            if q.shape[0] != M:
                q = q.narrow(0, 0, M)
            if packed_wkv:
                wkv_row_all, swkv_row_all, wk_col_t, swk_col = _exec_mxfp8_quant_packed2(wk, wv, 0, True, need_dh)
                wv_col_t = swv_col = empty
                if use_packed_kv_fwd:
                    wkv_row_2n = wkv_row_all.view(2 * wk.shape[0], wk.shape[1])
                    swkv_row_2n = swkv_row_all.view(2 * swkv_row_all.shape[1], swkv_row_all.shape[2])
                    kv_pad = _mxfp8_scaled_mm(hkv_row, shkv_row, wkv_row_2n.t(), swkv_row_2n)
                    kv_m = kv_pad.narrow(0, 0, M_kv) if kv_pad.shape[0] != M_kv else kv_pad
                    k, v = _exec_split2_bf16(kv_m)
                else:
                    k = _mxfp8_scaled_mm(hkv_row, shkv_row, wkv_row_all[0].t(), swkv_row_all[0])
                    v = _mxfp8_scaled_mm(hkv_row, shkv_row, wkv_row_all[1].t(), swkv_row_all[1])
                    if k.shape[0] != M_kv:
                        k = k.narrow(0, 0, M_kv)
                        v = v.narrow(0, 0, M_kv)
            else:
                wk_row, swk_row, wk_col_t, swk_col = _exec_mxfp8_quant_swizzled(wk, False, need_dh)
                wv_row, swv_row, wv_col_t, swv_col = _exec_mxfp8_quant_swizzled(wv, False, need_dh)
                k = _mxfp8_scaled_mm(hkv_row, shkv_row, wk_row.t(), swk_row)
                v = _mxfp8_scaled_mm(hkv_row, shkv_row, wv_row.t(), swv_row)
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
                wv_col_t if (need_dh and not packed_wkv) else empty,
                swv_col if (need_dh and not packed_wkv) else empty,
            )
            ctx.meta = (
                M,
                M_kv,
                B,
                L,
                n_prefix,
                T,
                H,
                W,
                s,
                has_res,
                packed_wkv,
                x_2d.dtype,
                res_2d.dtype if has_res else x_2d.dtype,
                norm_w.dtype,
                wq.dtype,
                wk.dtype,
                wv.dtype,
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
            x_eff,
            norm_w,
            rstd,
            h_col_t,
            sh_col,
            hkv_col_t,
            shkv_col,
            wq_col_t,
            swq_col,
            wk_col_t,
            swk_col,
            wv_col_t,
            swv_col,
        ) = ctx.saved_tensors
        (
            M,
            M_kv,
            B,
            L,
            n_prefix,
            T,
            H,
            W,
            s,
            has_res,
            packed_wkv,
            x_dt,
            res_dt,
            nw_dt,
            wq_dt,
            wk_dt,
            wv_dt,
        ) = ctx.meta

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

            use_packed2_dkv = bool(
                packed_wkv
                and grad_k is not None
                and grad_v is not None
                and grad_k.shape == grad_v.shape
                and grad_k.dtype == grad_v.dtype
                and (grad_k.shape[1] % 128 == 0)
                and (need_dwk == need_dwv)
                and (wk_dt == wv_dt)
                and (need_dh or need_dwk)
            )
            if use_packed2_dkv:
                assert grad_k is not None and grad_v is not None
                dkv_row, sdkv_row, dkv_col_t, sdkv_col = _exec_mxfp8_quant_packed2(
                    grad_k, grad_v, 1, need_dh, need_dwk
                )
                if need_dh:
                    dh_kv_k = _mxfp8_scaled_mm(dkv_row, sdkv_row, wk_col_t.t(), swk_col)
                    if dh_kv_k.shape[0] != M_kv:
                        dh_kv_k = dh_kv_k.narrow(0, 0, M_kv)
                if need_dwk:
                    dwkv = _mxfp8_wgrad_mm(dkv_col_t, sdkv_col, hkv_col_t, shkv_col, wk_dt)
                    dwk, dwv = dwkv.chunk(2, dim=0)
            else:
                if packed_wkv and need_dh and (grad_k is not None or grad_v is not None):
                    K_in, n2 = wk_col_t.shape
                    n_half = n2 // 2
                    num_k_t = _ceil_div(K_in, 128)
                    num_n_t = n_half // 128
                    sw_4d = swk_col.view(torch.uint8).view(num_k_t, 2, num_n_t, 512)
                    wk_c0 = wk_col_t[:, :n_half].contiguous()
                    wv_c0 = wk_col_t[:, n_half:].contiguous()
                    swk_c0 = sw_4d[:, 0].contiguous().view(num_k_t * 128, num_n_t * 4).view(torch.float8_e8m0fnu)
                    swv_c0 = sw_4d[:, 1].contiguous().view(num_k_t * 128, num_n_t * 4).view(torch.float8_e8m0fnu)
                    wk_col_t, wv_col_t = wk_c0, wv_c0
                    swk_col, swv_col = swk_c0, swv_c0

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
                        x_eff,
                        norm_w,
                        rstd,
                        dh_q if dh_q is not None else x_eff,
                        dh_kv_k if dh_kv_k is not None else x_eff,
                        dh_kv_v if dh_kv_v is not None else x_eff,
                        grad_x_sum.contiguous() if has_gx else x_eff,
                        dh_q is not None,
                        dh_kv_k is not None,
                        dh_kv_v is not None,
                        has_gx,
                        B,
                        L,
                        n_prefix,
                        T,
                        H,
                        W,
                        s,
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

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 15


class _S14AddRMSNormSharedQKVNVFP4Fn(torch.autograd.Function):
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
        # [P1-1] Never mutate `amax_ring` during `torch.no_grad()` / eval (`need_bwd=False`)!
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)
        packed_w = False
        seed_wqkv_on_bwd = False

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
            elif _fwd_col_sr(use_bwd_sr) and x_2d.is_cuda and (not _is_checkpoint_recomputing()):
                _advance_gpu_sr_seed(x_2d.device)

            x_sum_raw, y_out, rstd, h_row, sh_row, h_col_t, sh_col, sh_g_row, sh_g_col = _exec_rmsnorm_nvfp4_quant(
                x_2d,
                res_2d,
                norm_w,
                float(eps),
                has_res,
                bool(return_y),
                bool(use_rht),
                True,
                need_any_dw,
                use_sr_col=_fwd_col_sr(use_bwd_sr),
            )
            x_eff = x_sum_raw if has_res else x_2d

            if delayed:
                assert amax_ring is not None
                can_pack_w = bool(
                    wq.shape == wk.shape == wv.shape
                    and wq.dtype == wk.dtype == wv.dtype
                    and (wq.shape[0] % 128 == 0)
                    and (wq.shape[1] % 64 == 0)
                )
                replay_br = _ckpt_pop("qkv_branch") if _is_checkpoint_recomputing() else None
                if replay_br is not None:
                    use_packed_w = bool(replay_br) and can_pack_w
                else:
                    use_packed_w = bool(can_pack_w and _is_ring_site_seeded(amax_ring, QKV_SITE_WQKV))
                    if _is_checkpoint_first_pass():
                        _ckpt_record("qkv_branch", use_packed_w)
                if use_packed_w:
                    packed_w = True
                    w_row_all, sw_row_all, wq_col_t, swq_col, swq_g = _exec_nvfp4_batched3_delayed(
                        wq,
                        wk,
                        wv,
                        amax_ring,
                        QKV_SITE_WQKV,
                        float(headrooms[QKV_SITE_WQKV]),
                        0,
                        bool(use_rht),
                        False,
                        True,
                        0,
                        True,
                        need_dh,
                        use_sr_col=_fwd_col_sr(use_bwd_sr),
                    )
                    swk_g = swv_g = swq_g
                    wk_col_t = swk_col = wv_col_t = swv_col = empty
                else:
                    wq_row, swq_row, wq_col_t, swq_col, swq_g = _exec_nvfp4_single_load_delayed(
                        wq,
                        empty,
                        amax_ring,
                        QKV_SITE_WQ,
                        float(headrooms[QKV_SITE_WQ]),
                        bool(use_rht),
                        False,
                        True,
                        0,
                        True,
                        need_dh,
                        False,
                        use_sr_col=_fwd_col_sr(use_bwd_sr),
                        is_weight=True,
                    )
                    wk_row, swk_row, wk_col_t, swk_col, swk_g = _exec_nvfp4_single_load_delayed(
                        wk,
                        empty,
                        amax_ring,
                        QKV_SITE_WK,
                        float(headrooms[QKV_SITE_WK]),
                        bool(use_rht),
                        False,
                        True,
                        0,
                        True,
                        need_dh,
                        False,
                        use_sr_col=_fwd_col_sr(use_bwd_sr),
                        is_weight=True,
                    )
                    wv_row, swv_row, wv_col_t, swv_col, swv_g = _exec_nvfp4_single_load_delayed(
                        wv,
                        empty,
                        amax_ring,
                        QKV_SITE_WV,
                        float(headrooms[QKV_SITE_WV]),
                        bool(use_rht),
                        False,
                        True,
                        0,
                        True,
                        need_dh,
                        False,
                        use_sr_col=_fwd_col_sr(use_bwd_sr),
                        is_weight=True,
                    )
                    if (
                        wq.shape == wk.shape == wv.shape
                        and (wq.shape[0] % 128 == 0)
                        and (wq.shape[1] % 64 == 0)
                        and not torch.cuda.is_current_stream_capturing()
                        and not torch.compiler.is_compiling()
                    ):
                        # Defer WQKV packed-3 seeding until backward() so Step-0 `grad_checkpoint(use_reentrant=False)`
                        # recomputation takes the identical unpacked branch (zero CheckpointError metadata mismatch!).
                        seed_wqkv_on_bwd = True
            else:
                wq_row, swq_row, wq_col_t, swq_col, swq_g = _exec_nvfp4_single_load_dual_auto_sr(
                    wq, empty, bool(use_rht), False, True, need_dh,
                    use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True,
                )
                wk_row, swk_row, wk_col_t, swk_col, swk_g = _exec_nvfp4_single_load_dual_auto_sr(
                    wk, empty, bool(use_rht), False, True, need_dh,
                    use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True,
                )
                wv_row, swv_row, wv_col_t, swv_col, swv_g = _exec_nvfp4_single_load_dual_auto_sr(
                    wv, empty, bool(use_rht), False, True, need_dh,
                    use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True,
                )

            if packed_w and len(prefix) == 2:
                # 1-GEMM packed `[M_pad, 3*N]` for 3D consumers (`GDN2`, zero-copy strided `inner_ok`!)
                N_out = wq.shape[0]
                wqkv_row = w_row_all.view(3 * N_out, -1)
                swqkv_row = sw_row_all.view(3 * sw_row_all.shape[1], sw_row_all.shape[2])
                qkv = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_g_row, wqkv_row.t(), swqkv_row, swq_g)
                del h_row, sh_row, w_row_all, sw_row_all, wqkv_row, swqkv_row
                if qkv.shape[0] != M:
                    qkv = qkv.narrow(0, 0, M)
                q_v, k_v, v_v = qkv.view(*prefix, 3, N_out).unbind(-2)
            else:
                if packed_w:
                    wq_row, wk_row, wv_row = w_row_all[0], w_row_all[1], w_row_all[2]
                    swq_row, swk_row, swv_row = sw_row_all[0], sw_row_all[1], sw_row_all[2]
                    del w_row_all, sw_row_all
                q = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_g_row, wq_row.t(), swq_row, swq_g)
                k = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_g_row, wk_row.t(), swk_row, swk_g)
                v = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_g_row, wv_row.t(), swv_row, swv_g)
                del h_row, sh_row, wq_row, swq_row, wk_row, swk_row, wv_row, swv_row
                if q.shape[0] != M:
                    q = q.narrow(0, 0, M)
                    k = k.narrow(0, 0, M)
                    v = v.narrow(0, 0, M)
                q_v = q.view(*prefix, wq.shape[0])
                k_v = k.view(*prefix, wk.shape[0])
                v_v = v.view(*prefix, wv.shape[0])

            x_sum_v = x_sum_raw.view(orig_shape) if has_res else x_sum_raw
            y_out_v = y_out.view(orig_shape) if return_y else y_out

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
                orig_shape,
                M,
                has_res,
                bool(return_y),
                bool(use_rht),
                bool(use_bwd_sr),
                delayed,
                packed_w,
                seed_wqkv_on_bwd,
                headrooms,
                x_in.dtype,
                res_in.dtype if has_res else x_in.dtype,
                norm_w.dtype,
                wq.dtype,
                wk.dtype,
                wv.dtype,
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
            x_eff,
            norm_w,
            rstd,
            h_col_t,
            sh_col,
            sh_g_col,
            wq_col_t,
            swq_col,
            swq_g,
            wk_col_t,
            swk_col,
            swk_g,
            wv_col_t,
            swv_col,
            swv_g,
        ) = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        (
            orig_shape,
            M,
            has_res,
            return_y,
            use_rht,
            use_bwd_sr,
            delayed,
            packed_w,
            seed_wqkv_on_bwd,
            headrooms,
            x_dt,
            res_dt,
            nw_dt,
            wq_dt,
            wk_dt,
            wv_dt,
        ) = ctx.meta
        empty = _empty_sentinel(x_eff.device, x_eff.dtype) if _use_eager_fastpath(x_eff) else x_eff.new_empty((0,))

        dx = dres = dnw = dwq = dwk = dwv = None
        dh_terms: list[torch.Tensor] = []

        def _quant_dg(g_t: torch.Tensor, site: int, need_c: bool):
            gc = g_t if g_t.is_contiguous() else g_t.contiguous()
            if delayed:
                assert amax_ring is not None
                return _exec_nvfp4_single_load_delayed(
                    gc,
                    empty,
                    amax_ring,
                    site,
                    float(headrooms[site]),
                    use_rht,
                    use_bwd_sr,
                    True,
                    0,
                    need_dh,
                    need_c,
                    False,
                )
            return _exec_nvfp4_single_load_dual_auto_sr(gc, empty, use_rht, use_bwd_sr, need_dh, need_c)

        with torch.amp.autocast("cuda", enabled=False):
            gq_2d = grad_q.reshape(M, -1) if grad_q is not None else None
            gk_2d = grad_k.reshape(M, -1) if grad_k is not None else None
            gv_2d = grad_v.reshape(M, -1) if grad_v is not None else None
            use_packed3_dg = (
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
                and _is_ring_site_seeded(amax_ring, QKV_SITE_DQKV)
            )
            if use_packed3_dg:
                assert amax_ring is not None
                assert gq_2d is not None and gk_2d is not None and gv_2d is not None
                # 1-launch packed-3 grad quant -> 1-GEMM wgrad [3*N, D] + 1-GEMM dgrad [M, D] (ZERO dh_k/dh_v HBM!)
                dg_row, sdg_row, dg_col, sdg_col, sdg_g = _exec_nvfp4_batched3_delayed(
                    gq_2d,
                    gk_2d,
                    gv_2d,
                    amax_ring,
                    QKV_SITE_DQKV,
                    float(headrooms[QKV_SITE_DQKV]),
                    1,
                    use_rht,
                    use_bwd_sr,
                    True,
                    0,
                    need_dh,
                    need_dwq,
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
                    and gq_2d is not None
                    and gk_2d is not None
                    and gv_2d is not None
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

            if (
                seed_wqkv_on_bwd
                and delayed
                and amax_ring is not None
                and not _is_ring_site_seeded(amax_ring, QKV_SITE_WQKV)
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

            if need_dh and return_y and grad_y_aux is not None and grad_y_aux.numel() > 0:
                dh_terms.append(grad_y_aux.reshape(M, -1).contiguous())

            if need_dh:
                has_gx = bool(has_res and grad_x_sum is not None and grad_x_sum.numel() > 0)
                gx_2d = grad_x_sum.reshape(M, -1) if has_gx else None
                if len(dh_terms) > 0:
                    dy1 = dh_terms[0]
                    dy2 = dh_terms[1] if len(dh_terms) > 1 else dy1
                    dy3 = dh_terms[2] if len(dh_terms) > 2 else dy1
                    dy4 = dh_terms[3] if len(dh_terms) > 3 else dy1
                    if gx_2d is not None:
                        gx_arg = gx_2d.to(dtype=dy1.dtype) if gx_2d.dtype != dy1.dtype else gx_2d
                        if not gx_arg.is_contiguous():
                            gx_arg = gx_arg.contiguous()
                    else:
                        gx_arg = dy1
                    dx_sum, dnw_raw = _exec_rmsnorm_bwd_multi(
                        x_eff,
                        norm_w,
                        dy1,
                        dy2,
                        dy3,
                        dy4,
                        gx_arg,
                        rstd,
                        len(dh_terms) > 1,
                        len(dh_terms) > 2,
                        len(dh_terms) > 3,
                        has_gx,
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


class _S14AddRMSNormAsymQNVFP4KVMXFP8Fn(torch.autograd.Function):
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
        headrooms: tuple[float, ...],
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
        H_k = (H + s - 1) // s
        W_k = (W + s - 1) // s
        L_kv = n_prefix + H * W + max(0, T - 1) * H_k * W_k
        M_kv = B * L_kv
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_dw_kv = bool(need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_dwq or need_dw_kv)
        empty = _empty_sentinel(x_2d.device, x_2d.dtype) if _use_eager_fastpath(x_2d) else x_2d.new_empty((0,))
        # [P1-1] Never mutate `amax_ring` during `torch.no_grad()` / eval (`need_bwd=False`)!
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)
        packed_wkv = bool(
            wk.shape == wv.shape
            and wk.dtype == wv.dtype
            and (wk.shape[0] % 128 == 0)
            and (wk.shape[1] % 32 == 0)
        )

        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                _exec_rotate_amax_ring(amax_ring, need_bwd)
            elif _fwd_col_sr(use_bwd_sr) and x_2d.is_cuda and (not _is_checkpoint_recomputing()):
                _advance_gpu_sr_seed(x_2d.device)

            # Full-res Q branch: Zero-Pass (Add+)RMSNorm + Q64 RHT NVFP4
            x_sum_raw, _, rstd, h_row, sh_row, h_col_t, sh_col, sh_g_row, sh_g_col = _exec_rmsnorm_nvfp4_quant(
                x_2d,
                res_2d if has_res else empty,
                norm_w,
                float(eps),
                has_res,
                False,
                bool(use_rht),
                True,
                bool(need_dwq),
                use_sr_col=_fwd_col_sr(use_bwd_sr),
            )
            x_eff = x_sum_raw if has_res else x_2d

            # AsymKV branch: STRICTLY MXFP8 per §5.1!
            hkv_row, shkv_row, hkv_col_t, shkv_col = _asym_kv_pool_mxfp8_quant_v1(
                x_eff, rstd, norm_w, B, L, n_prefix, T, H, W, s, need_dw_kv
            )

            if delayed:
                assert amax_ring is not None
                wq_row, swq_row, wq_col_t, swq_col, swq_g = _exec_nvfp4_single_load_delayed(
                    wq,
                    empty,
                    amax_ring,
                    QKV_SITE_WQ,
                    float(headrooms[QKV_SITE_WQ]),
                    bool(use_rht),
                    False,
                    True,
                    0,
                    True,
                    need_dh,
                    False,
                    use_sr_col=_fwd_col_sr(use_bwd_sr),
                    is_weight=True,
                )
            else:
                wq_row, swq_row, wq_col_t, swq_col, swq_g = _exec_nvfp4_single_load_dual_auto_sr(
                    wq, empty, bool(use_rht), False, True, need_dh,
                    use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True,
                )
            q = _nvfp4_scaled_mm_fast(h_row, sh_row, sh_g_row, wq_row.t(), swq_row, swq_g)
            if q.shape[0] != M:
                q = q.narrow(0, 0, M)
            if packed_wkv:
                wkv_row_all, swkv_row_all, wk_col_t, swk_col = _exec_mxfp8_quant_packed2(wk, wv, 0, True, need_dh)
                wv_col_t = swv_col = empty
                if use_packed_kv_fwd:
                    wkv_row_2n = wkv_row_all.view(2 * wk.shape[0], wk.shape[1])
                    swkv_row_2n = swkv_row_all.view(2 * swkv_row_all.shape[1], swkv_row_all.shape[2])
                    kv_pad = _mxfp8_scaled_mm(hkv_row, shkv_row, wkv_row_2n.t(), swkv_row_2n)
                    kv_m = kv_pad.narrow(0, 0, M_kv) if kv_pad.shape[0] != M_kv else kv_pad
                    k, v = _exec_split2_bf16(kv_m)
                else:
                    k = _mxfp8_scaled_mm(hkv_row, shkv_row, wkv_row_all[0].t(), swkv_row_all[0])
                    v = _mxfp8_scaled_mm(hkv_row, shkv_row, wkv_row_all[1].t(), swkv_row_all[1])
                    if k.shape[0] != M_kv:
                        k = k.narrow(0, 0, M_kv)
                        v = v.narrow(0, 0, M_kv)
            else:
                wk_row, swk_row, wk_col_t, swk_col = _exec_mxfp8_quant_swizzled(wk, False, need_dh)
                wv_row, swv_row, wv_col_t, swv_col = _exec_mxfp8_quant_swizzled(wv, False, need_dh)
                k = _mxfp8_scaled_mm(hkv_row, shkv_row, wk_row.t(), swk_row)
                v = _mxfp8_scaled_mm(hkv_row, shkv_row, wv_row.t(), swv_row)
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
                wv_col_t if (need_dh and not packed_wkv) else empty,
                swv_col if (need_dh and not packed_wkv) else empty,
            )
            ctx.amax_ring = amax_ring
            ctx.meta = (
                M,
                M_kv,
                B,
                L,
                n_prefix,
                T,
                H,
                W,
                s,
                has_res,
                packed_wkv,
                bool(use_rht),
                bool(use_bwd_sr),
                delayed,
                headrooms,
                x_2d.dtype,
                res_2d.dtype if has_res else x_2d.dtype,
                norm_w.dtype,
                wq.dtype,
                wk.dtype,
                wv.dtype,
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
            x_eff,
            norm_w,
            rstd,
            h_col_t,
            sh_col,
            sh_g_col,
            hkv_col_t,
            shkv_col,
            wq_col_t,
            swq_col,
            swq_g,
            wk_col_t,
            swk_col,
            wv_col_t,
            swv_col,
        ) = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        (
            M,
            M_kv,
            B,
            L,
            n_prefix,
            T,
            H,
            W,
            s,
            has_res,
            packed_wkv,
            use_rht,
            use_bwd_sr,
            delayed,
            headrooms,
            x_dt,
            res_dt,
            nw_dt,
            wq_dt,
            wk_dt,
            wv_dt,
        ) = ctx.meta
        empty = _empty_sentinel(x_eff.device, x_eff.dtype) if _use_eager_fastpath(x_eff) else x_eff.new_empty((0,))

        dx = dres = dnw = dwq = dwk = dwv = None
        dh_q = dh_kv_k = dh_kv_v = None

        with torch.amp.autocast("cuda", enabled=False):
            if grad_q is not None and (need_dh or need_dwq):
                dqc = grad_q.contiguous()
                if delayed:
                    assert amax_ring is not None
                    dq_r, sdq_r, dq_c, sdq_c, sdq_g = _exec_nvfp4_single_load_delayed(
                        dqc,
                        empty,
                        amax_ring,
                        QKV_SITE_DQ,
                        float(headrooms[QKV_SITE_DQ]),
                        use_rht,
                        use_bwd_sr,
                        True,
                        0,
                        need_dh,
                        need_dwq,
                        False,
                    )
                else:
                    dq_r, sdq_r, dq_c, sdq_c, sdq_g = _exec_nvfp4_single_load_dual_auto_sr(
                        dqc, empty, use_rht, use_bwd_sr, need_dh, need_dwq
                    )
                if need_dwq:
                    dwq = _nvfp4_wgrad_scaled_mm_fast(dq_c, sdq_c, sdq_g, h_col_t.t(), sh_col, sh_g_col, wq_dt)
                if need_dh:
                    dh_q = _nvfp4_scaled_mm_fast(dq_r, sdq_r, sdq_g, wq_col_t.t(), swq_col, swq_g)
                    if dh_q.shape[0] != M:
                        dh_q = dh_q.narrow(0, 0, M)

            use_packed2_dkv = bool(
                packed_wkv
                and grad_k is not None
                and grad_v is not None
                and grad_k.shape == grad_v.shape
                and grad_k.dtype == grad_v.dtype
                and (grad_k.shape[1] % 128 == 0)
                and (need_dwk == need_dwv)
                and (wk_dt == wv_dt)
                and (need_dh or need_dwk)
            )
            if use_packed2_dkv:
                assert grad_k is not None and grad_v is not None
                dkv_r, sdkv_r, dkv_c, sdkv_c = _exec_mxfp8_quant_packed2(grad_k, grad_v, 1, need_dh, need_dwk)
                if need_dh:
                    dh_kv_k = _mxfp8_scaled_mm(dkv_r, sdkv_r, wk_col_t.t(), swk_col)
                    if dh_kv_k.shape[0] != M_kv:
                        dh_kv_k = dh_kv_k.narrow(0, 0, M_kv)
                if need_dwk:
                    dwkv = _mxfp8_wgrad_mm(dkv_c, sdkv_c, hkv_col_t, shkv_col, wk_dt)
                    dwk, dwv = dwkv.chunk(2, dim=0)
            else:
                if packed_wkv and need_dh and (grad_k is not None or grad_v is not None):
                    K_in, n2 = wk_col_t.shape
                    n_half = n2 // 2
                    num_k_t = _ceil_div(K_in, 128)
                    num_n_t = n_half // 128
                    sw_4d = swk_col.view(torch.uint8).view(num_k_t, 2, num_n_t, 512)
                    wk_c0 = wk_col_t[:, :n_half].contiguous()
                    wv_c0 = wk_col_t[:, n_half:].contiguous()
                    swk_c0 = sw_4d[:, 0].contiguous().view(num_k_t * 128, num_n_t * 4).view(torch.float8_e8m0fnu)
                    swv_c0 = sw_4d[:, 1].contiguous().view(num_k_t * 128, num_n_t * 4).view(torch.float8_e8m0fnu)
                    wk_col_t, wv_col_t = wk_c0, wv_c0
                    swk_col, swv_col = swk_c0, swv_c0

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
                        x_eff,
                        norm_w,
                        rstd,
                        dh_q if dh_q is not None else x_eff,
                        dh_kv_k if dh_kv_k is not None else x_eff,
                        dh_kv_v if dh_kv_v is not None else x_eff,
                        grad_x_sum.contiguous() if has_gx else x_eff,
                        dh_q is not None,
                        dh_kv_k is not None,
                        dh_kv_v is not None,
                        has_gx,
                        B,
                        L,
                        n_prefix,
                        T,
                        H,
                        W,
                        s,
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

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 20


class _S14BHLDOutProjNVFP4Fn(torch.autograd.Function):
    """`Q1` Fused strided `BHLD -> BLC` single-load `128x128` `NVFP4` `wo` (`FA3D` `blocks[1..n_blocks-2]`)."""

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
        # [P1-1] Never mutate `amax_ring` during `torch.no_grad()` / eval (`need_bwd=False`)!
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                if rotate_ring:
                    _exec_rotate_amax_ring(amax_ring, need_bwd)
                elif (not need_dw) and need_dx and _fwd_col_sr(use_bwd_sr) and attn_bhld.is_cuda and (not _is_checkpoint_recomputing()):
                    _advance_gpu_sr_seed(attn_bhld.device)
                a_r, sa_r, a_c, sa_c, sa_g = _exec_nvfp4_bhld_quant_delayed(
                    attn_bhld,
                    amax_ring,
                    QKV_SITE_O_IN,
                    float(headrooms[QKV_SITE_O_IN]),
                    bool(use_rht),
                    True,
                    bool(need_dw),
                    False,
                    use_sr_col=_fwd_col_sr(use_bwd_sr),
                    advance_sr_seed=(not bool(rotate_ring)),
                )
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_delayed(
                    wo,
                    empty,
                    amax_ring,
                    QKV_SITE_WO,
                    float(headrooms[QKV_SITE_WO]),
                    bool(use_rht),
                    False,
                    True,
                    0,
                    True,
                    bool(need_dx),
                    False,
                    use_sr_col=_fwd_col_sr(use_bwd_sr),
                    is_weight=True,
                )
            else:
                # Exact 2-pass using a scratch non-tracked ring (caller's amax_ring & _RING_SEEDED_MASK untouched!)
                tmp_ring = torch.zeros((NVFP4_QKV_RING_NUM_SITES, NVFP4_RING_SLOTS), device=attn_bhld.device, dtype=torch.int32)
                a_r, sa_r, a_c, sa_c, sa_g = _exec_nvfp4_bhld_quant_delayed(
                    attn_bhld,
                    tmp_ring,
                    QKV_SITE_O_IN,
                    float(headrooms[QKV_SITE_O_IN]),
                    bool(use_rht),
                    True,
                    bool(need_dw),
                    True,
                    use_sr_col=_fwd_col_sr(use_bwd_sr),
                )
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_dual_auto_sr(
                    wo, empty, bool(use_rht), False, True, bool(need_dx),
                    use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True,
                )

            y = _nvfp4_scaled_mm_fast(a_r, sa_r, sa_g, w_r.t(), sw_r, sw_g)
            del a_r, sa_r, w_r, sw_r
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)
            y_blc = y.view(B, L, wo.shape[0])

        if need_bwd:
            ctx.save_for_backward(
                a_c if need_dw else empty,
                sa_c if need_dw else empty,
                sa_g if need_dw else empty,
                w_c if need_dx else empty,
                sw_c if need_dx else empty,
                sw_g if need_dx else empty,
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
                    dy_2d,
                    empty,
                    amax_ring,
                    QKV_SITE_DO,
                    float(headrooms[QKV_SITE_DO]),
                    use_rht,
                    use_bwd_sr,
                    True,
                    0,
                    need_dx,
                    need_dw,
                    False,
                )
            else:
                dy_r, sdy_r, dy_c, sdy_c, sdy_g = _exec_nvfp4_single_load_dual_auto_sr(
                    dy_2d, empty, use_rht, use_bwd_sr, need_dx, need_dw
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


class _S14NVFP4LinearFn(torch.autograd.Function):
    """`Q1` Single-load zero-`amax` NVFP4 Linear (`S11` `GDN2` / `S12` `HyenaND3D` / `Y-128` `YaadETTT` `wo`)."""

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
        site_x: int = QKV_SITE_O_IN,
        site_w: int = QKV_SITE_WO,
        site_dy: int = QKV_SITE_DO,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        orig_shape = x_in.shape
        K = orig_shape[-1]
        M = x_in.numel() // K
        need_bwd = bool(need_dx or need_dw)
        empty = _empty_sentinel(x_in.device, x_in.dtype) if _use_eager_fastpath(x_in) else x_in.new_empty((0,))
        # [P1-1] Never mutate `amax_ring` during `torch.no_grad()` / eval (`need_bwd=False`)!
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            x_2d = x_in.reshape(M, K)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            if delayed:
                assert amax_ring is not None
                if rotate_ring:
                    _exec_rotate_amax_ring(amax_ring, need_bwd)
                elif _fwd_col_sr(use_bwd_sr) and x_2d.is_cuda and (not _is_checkpoint_recomputing()):
                    _advance_gpu_sr_seed(x_2d.device)
                x_r, sx_r, x_c, sx_c, sx_g = _exec_nvfp4_single_load_delayed(
                    x_2d,
                    empty,
                    amax_ring,
                    int(site_x),
                    float(headrooms[int(site_x)]),
                    bool(use_rht),
                    False,
                    True,
                    0,
                    True,
                    bool(need_dw),
                    False,
                    use_sr_col=_fwd_col_sr(use_bwd_sr),
                )
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_delayed(
                    w,
                    empty,
                    amax_ring,
                    int(site_w),
                    float(headrooms[int(site_w)]),
                    bool(use_rht),
                    False,
                    True,
                    0,
                    True,
                    bool(need_dx),
                    False,
                    use_sr_col=_fwd_col_sr(use_bwd_sr),
                    is_weight=True,
                )
            else:
                if _fwd_col_sr(use_bwd_sr) and x_2d.is_cuda and (not _is_checkpoint_recomputing()):
                    _advance_gpu_sr_seed(x_2d.device)
                x_r, sx_r, x_c, sx_c, sx_g = _exec_nvfp4_single_load_dual_auto_sr(
                    x_2d, empty, bool(use_rht), False, True, bool(need_dw),
                    use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=False,
                )
                w_r, sw_r, w_c, sw_c, sw_g = _exec_nvfp4_single_load_dual_auto_sr(
                    w, empty, bool(use_rht), False, True, bool(need_dx),
                    use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True,
                )

            y = _nvfp4_scaled_mm_fast(x_r, sx_r, sx_g, w_r.t(), sw_r, sw_g)
            del x_r, sx_r, w_r, sw_r
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)
            y_v = y.view(*orig_shape[:-1], w.shape[0])

        if need_bwd:
            ctx.save_for_backward(
                x_c if need_dw else empty,
                sx_c if need_dw else empty,
                sx_g if need_dw else empty,
                w_c if need_dx else empty,
                sw_c if need_dx else empty,
                sw_g if need_dx else empty,
            )
            ctx.amax_ring = amax_ring
            ctx.meta = (
                orig_shape, M, bool(use_rht), bool(use_bwd_sr), delayed, headrooms, x_in.dtype, w.dtype, int(site_dy)
            )
        return y_v

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if grad_out is None or not (need_dx or need_dw):
            return (None,) * 13

        x_c, sx_c, sx_g, w_c, sw_c, sw_g = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        orig_shape, M, use_rht, use_bwd_sr, delayed, headrooms, x_dt, w_dt, site_dy = ctx.meta
        dy = grad_out.reshape(M, -1)
        if not dy.is_contiguous():
            dy = dy.contiguous()
        empty = _empty_sentinel(dy.device, dy.dtype) if _use_eager_fastpath(dy) else dy.new_empty((0,))

        dx = dw = None
        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                dy_r, sdy_r, dy_c, sdy_c, sdy_g = _exec_nvfp4_single_load_delayed(
                    dy,
                    empty,
                    amax_ring,
                    int(site_dy),
                    float(headrooms[int(site_dy)]),
                    use_rht,
                    use_bwd_sr,
                    True,
                    0,
                    need_dx,
                    need_dw,
                    False,
                )
            else:
                dy_r, sdy_r, dy_c, sdy_c, sdy_g = _exec_nvfp4_single_load_dual_auto_sr(
                    dy, empty, use_rht, use_bwd_sr, need_dx, need_dw
                )

            if need_dw:
                dw = _nvfp4_wgrad_scaled_mm_fast(dy_c, sdy_c, sdy_g, x_c.t(), sx_c, sx_g, w_dt)
            if need_dx:
                dx_pad = _nvfp4_scaled_mm_fast(dy_r, sdy_r, sdy_g, w_c.t(), sw_c, sw_g)
                dx_2d = dx_pad.narrow(0, 0, M) if dx_pad.shape[0] != M else dx_pad
                if dx_2d.dtype != x_dt:
                    dx_2d = dx_2d.to(dtype=x_dt)
                dx = dx_2d.view(orig_shape)

        return (dx, dw) + (None,) * 11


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
    grad_en = _is_effective_grad_enabled()
    x_sum, y_out, q, k, v = _S14AddRMSNormSharedQKVMXFP8Fn.apply(
        x_in,
        r_in,
        nwc,
        wqc,
        wkc,
        wvc,
        float(eps),
        bool(return_y),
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
    use_packed_kv_fwd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`L2` Pure-Lossless `(Add+)RMSNorm1 + AsymKV-FA3D MXFP8` returning `(x_sum, q, k, v)`."""
    B, L, D = x.shape
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    s = max(1, int(stride))
    H_k, W_k = (H + s - 1) // s, (W + s - 1) // s
    L_kv = int(n_prefix_tokens) + H * W + max(0, T - 1) * H_k * W_k
    grad_en = _is_effective_grad_enabled()
    req_x = bool(grad_en and x.requires_grad)
    req_r = bool(grad_en and residual is not None and residual.requires_grad)
    req_nw = bool(grad_en and norm_weight.requires_grad)
    req_wq = bool(grad_en and wq.requires_grad)
    req_wk = bool(grad_en and wk.requires_grad)
    req_wv = bool(grad_en and wv.requires_grad)
    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = _cast_cuda_autocast_fp(x, target_dtype) if (x.is_cuda and torch.is_autocast_enabled("cuda")) else x
    r_in = (residual.to(dtype=x_in.dtype) if residual.dtype != x_in.dtype else residual) if residual is not None else None
    x_2d = x_in.reshape(B * L, D).contiguous()
    r_2d = r_in.reshape(B * L, D).contiguous() if r_in is not None else None
    nwc = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    wqc = wq if wq.is_contiguous() else wq.contiguous()
    wkc = wk if wk.is_contiguous() else wk.contiguous()
    wvc = wv if wv.is_contiguous() else wv.contiguous()
    x_sum_2d, q_2d, k_2d, v_2d = _S14AddRMSNormAsymKVQKVMXFP8Fn.apply(
        x_2d,
        r_2d,
        nwc,
        wqc,
        wkc,
        wvc,
        B,
        L,
        int(n_prefix_tokens),
        T,
        H,
        W,
        s,
        float(eps),
        bool(use_packed_kv_fwd),
        req_x,
        req_r,
        req_nw,
        req_wq,
        req_wk,
        req_wv,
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
    if len(headrooms) < NVFP4_QKV_RING_NUM_SITES:
        raise ValueError(f"Expected at least {NVFP4_QKV_RING_NUM_SITES} QKV headrooms, got {len(headrooms)}")
    grad_en = _is_effective_grad_enabled()
    req_x = bool(grad_en and x.requires_grad)
    req_r = bool(grad_en and residual is not None and residual.requires_grad)
    req_nw = bool(grad_en and norm_weight.requires_grad)
    req_wq = bool(grad_en and wq.requires_grad)
    req_wk = bool(grad_en and wk.requires_grad)
    req_wv = bool(grad_en and wv.requires_grad)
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
    hr = headrooms if headrooms is DEFAULT_QKV_HEADROOMS else tuple(float(h) for h in headrooms)
    x_sum, y_out, q, k, v = _S14AddRMSNormSharedQKVNVFP4Fn.apply(
        x_in,
        r_in,
        nwc,
        wqc,
        wkc,
        wvc,
        amax_ring,
        float(eps),
        bool(return_y),
        bool(use_rht),
        bool(use_bwd_sr),
        bool(use_delayed_amax and amax_ring is not None),
        hr,
        req_x,
        req_r,
        req_nw,
        req_wq,
        req_wk,
        req_wv,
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
    if len(headrooms) < NVFP4_QKV_RING_NUM_SITES:
        raise ValueError(f"Expected at least {NVFP4_QKV_RING_NUM_SITES} QKV headrooms, got {len(headrooms)}")
    B, L, D = x.shape
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    s = max(1, int(stride))
    H_k, W_k = (H + s - 1) // s, (W + s - 1) // s
    L_kv = int(n_prefix_tokens) + H * W + max(0, T - 1) * H_k * W_k
    grad_en = _is_effective_grad_enabled()
    req_x = bool(grad_en and x.requires_grad)
    req_r = bool(grad_en and residual is not None and residual.requires_grad)
    req_nw = bool(grad_en and norm_weight.requires_grad)
    req_wq = bool(grad_en and wq.requires_grad)
    req_wk = bool(grad_en and wk.requires_grad)
    req_wv = bool(grad_en and wv.requires_grad)
    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = _cast_cuda_autocast_fp(x, target_dtype) if (x.is_cuda and torch.is_autocast_enabled("cuda")) else x
    r_in = (residual.to(dtype=x_in.dtype) if residual.dtype != x_in.dtype else residual) if residual is not None else None
    x_2d = x_in.reshape(B * L, D).contiguous()
    r_2d = r_in.reshape(B * L, D).contiguous() if r_in is not None else None
    nwc = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    wqc = wq if wq.is_contiguous() else wq.contiguous()
    wkc = wk if wk.is_contiguous() else wk.contiguous()
    wvc = wv if wv.is_contiguous() else wv.contiguous()
    hr = headrooms if headrooms is DEFAULT_QKV_HEADROOMS else tuple(float(h) for h in headrooms)
    x_sum_2d, q_2d, k_2d, v_2d = _S14AddRMSNormAsymQNVFP4KVMXFP8Fn.apply(
        x_2d,
        r_2d,
        nwc,
        wqc,
        wkc,
        wvc,
        amax_ring,
        B,
        L,
        int(n_prefix_tokens),
        T,
        H,
        W,
        s,
        float(eps),
        bool(use_rht),
        bool(use_bwd_sr),
        bool(use_delayed_amax and amax_ring is not None),
        hr,
        bool(use_packed_kv_fwd),
        req_x,
        req_r,
        req_nw,
        req_wq,
        req_wk,
        req_wv,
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
    if len(headrooms) < NVFP4_QKV_RING_NUM_SITES:
        raise ValueError(f"Expected at least {NVFP4_QKV_RING_NUM_SITES} QKV headrooms, got {len(headrooms)}")
    grad_en = _is_effective_grad_enabled()
    req_a = bool(grad_en and attn_bhld.requires_grad)
    req_wo = bool(grad_en and wo.requires_grad)
    target_dtype = _resolve_cuda_compute_dtype(attn_bhld)
    a_in = _cast_cuda_autocast_fp(attn_bhld, target_dtype) if (attn_bhld.is_cuda and torch.is_autocast_enabled("cuda")) else attn_bhld
    woc = wo if wo.is_contiguous() else wo.contiguous()
    hr = headrooms if headrooms is DEFAULT_QKV_HEADROOMS else tuple(float(h) for h in headrooms)
    return _S14BHLDOutProjNVFP4Fn.apply(
        a_in,
        woc,
        amax_ring,
        bool(rotate_ring),
        bool(use_rht),
        bool(use_bwd_sr),
        bool(use_delayed_amax and amax_ring is not None),
        hr,
        req_a,
        req_wo,
    )


def nvfp4_linear_q1(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    amax_ring: torch.Tensor | None = None,
    rotate_ring: bool = False,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, ...] = DEFAULT_QKV_HEADROOMS,
    site_x: int = QKV_SITE_O_IN,
    site_w: int = QKV_SITE_WO,
    site_dy: int = QKV_SITE_DO,
) -> torch.Tensor:
    """`Q1` Standalone single-load zero-`amax` NVFP4 Linear (`GDN2` / `HyenaND3D` / `YaadETTT` `wo` & `GMoE` dense linears)."""
    req_len = max(int(site_x), int(site_w), int(site_dy)) + 1
    if len(headrooms) < req_len:
        raise ValueError(f"Expected at least {req_len} headrooms for sites ({site_x},{site_w},{site_dy}), got {len(headrooms)}")
    grad_en = _is_effective_grad_enabled()
    req_x = bool(grad_en and x.requires_grad)
    req_w = bool(grad_en and w.requires_grad)
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        x_in = _cast_cuda_autocast_fp(x, torch.get_autocast_dtype("cuda"))
    else:
        x_in = x
    wc = w if w.is_contiguous() else w.contiguous()
    hr = headrooms if headrooms is DEFAULT_QKV_HEADROOMS else tuple(float(h) for h in headrooms)
    return _S14NVFP4LinearFn.apply(
        x_in,
        wc,
        amax_ring,
        bool(rotate_ring),
        bool(use_rht),
        bool(use_bwd_sr),
        bool(use_delayed_amax and amax_ring is not None),
        hr,
        req_x,
        req_w,
        int(site_x),
        int(site_w),
        int(site_dy),
    )


def fused_add_cat_prefix(regs: torch.Tensor, x_tok: torch.Tensor, res_tok: torch.Tensor) -> torch.Tensor:
    """1-pass fused `cat([regs, x_tok + res_tok], dim=1)` (`H -> G/A/Y` transition)."""
    return _s14_fused_add_cat_prefix_v1(regs, x_tok, res_tok)


# =============================================================================
# 5. Zero-Subclass Eligibility Guards & Runtime Configuration API
# =============================================================================


def can_use_l2_rmsnorm_qkv(
    norm1: nn.Module,
    mixer: nn.Module,
    x: torch.Tensor,
    M: int | None = None,
    *,
    thw: tuple[int, int, int] | None = None,
) -> bool:
    """Single-source-of-truth eligibility for `L2` `(Add+)RMSNorm1 + Shared-QKV MXFP8`."""
    return can_use_fused_rmsnorm_qkv(norm1, mixer, x, M=M, thw=thw)


def can_use_l2_rmsnorm_asym_qkv(
    norm1: nn.Module,
    mixer: nn.Module,
    x: torch.Tensor,
    thw: tuple[int, int, int] | None,
    n_prefix_tokens: int = 0,
    *,
    attn_mask: torch.Tensor | None = None,
) -> bool:
    """Single-source-of-truth eligibility for `L2` `(Add+)RMSNorm1 + AsymKV-FA3D MXFP8`."""
    return can_use_fused_rmsnorm_asym_qkv(
        norm1, mixer, x, thw=thw, n_prefix_tokens=n_prefix_tokens, attn_mask=attn_mask
    )


def can_use_nvfp4_qkv(
    blk: nn.Module,
    x: torch.Tensor,
    M: int | None = None,
    *,
    require_qkv: bool = True,
) -> bool:
    """Strict §5.1 zero-subclass eligibility check for `Q1` NVFP4 QKV (`require_qkv=True`) or O (`require_qkv=False`).

    Automatically returns False on:
      - `blocks[0]` and `blocks[n_blocks - 1]` (`_nvfp4_qkv_enabled=False`),
      - `set_nvfp4_enabled(model, False)` (`_nvfp4_qkv_active=False`),
      - `set_fp8_enabled(model, False)` (via `FP8Linear._can_use_fp8`),
      - `model.eval()` (`blk.training=False`),
      - `M < _nvfp4_qkv_min_m` (e.g. `256^2` stays `L2` MXFP8),
      - non-Blackwell CUDA / CPU, attached hooks, or unaligned dims (`% 64 != 0` or `< 128`).
    """
    if (
        not _HAS_TRITON
        or not bool(getattr(blk, "_nvfp4_qkv_enabled", False))
        or not bool(getattr(blk, "_nvfp4_qkv_active", False))
        or not bool(getattr(blk, "training", False))
        or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float32)
        or not _is_blackwell_cuda(x.device)
    ):
        return False
    if require_qkv and not bool(getattr(blk, "_nvfp4_qkv_qkv_enabled", True)):
        return False
    if (not require_qkv) and not bool(getattr(blk, "_nvfp4_qkv_wo_enabled", True)):
        return False
    m_rows = int(x.numel() // max(int(x.shape[-1]), 1)) if M is None else int(M)
    min_m = int(getattr(blk, "_nvfp4_qkv_min_m", 10000))
    if m_rows < min_m:
        return False
    mixer = getattr(blk, "mixer", None)
    if mixer is None or has_module_hooks(mixer):
        return False
    if require_qkv:
        norm1 = getattr(blk, "norm1", None)
        if (
            norm1 is None
            or has_module_hooks(norm1)
            or not hasattr(norm1, "weight")
            or norm1.weight is None
            or not hasattr(norm1, "eps")
        ):
            return False
        if int(x.shape[-1]) % 64 != 0:
            return False
    roles = ("wq", "wk", "wv") if require_qkv else ("wo",)
    for role in roles:
        lin = getattr(mixer, role, None)
        if not isinstance(lin, FP8Linear) or lin.bias is not None or has_module_hooks(lin):
            return False
        if not lin._can_use_fp8(x, m_rows):
            return False
        if (
            int(lin.in_features) < 128
            or int(lin.out_features) < 128
            or (int(lin.in_features) % 64 != 0)
            or (int(lin.out_features) % 64 != 0)
        ):
            return False
    return True


def enable_nvfp4_qkv(
    model: nn.Module,
    *,
    skip_first_n_blocks: int = 1,
    skip_last_n_blocks: int = 1,
    min_m: int = 10000,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_delayed_amax: bool = True,
    hybrid_hg_only: bool = False,
    skip_attention_qkv: bool = False,
    skip_attention_wo: bool | None = None,
) -> dict[str, Any]:
    """Enable native zero-subclass Blackwell `Q1` / `Q1-v2` Hybrid NVFP4 QKV+O on interior blocks.

    Enforces §5.1 safety (`blocks[0]` and `blocks[n_blocks - 1]` strictly MXFP8), preserves 100% of
    `nn.Parameter` IDs / `FP8Linear` classes / `state_dict` keys (attaching `_nvfp4_qkv_amax_ring` as
    a non-persistent `[16, 6]` `int32` buffer ONLY on enabled interior blocks), and pre-warms RHT caches.
    When `hybrid_hg_only=True` (or `skip_attention_qkv=True`), `A` (`FlashAttention3D`) blocks remain
    strictly MXFP8 on `wq/wk/wv` (and on `wo` too unless `skip_attention_wo=False`), while `H`/`G`
    interior blocks execute full NVFP4.
    Unified with `nvfp4_mlp.set_nvfp4_enabled` and `nvfp4_mlp.reset_nvfp4_amax_rings`.
    """
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        next_raw = getattr(raw, "module", None)
        if not isinstance(next_raw, nn.Module):
            next_raw = getattr(raw, "_orig_mod", None)
        if not isinstance(next_raw, nn.Module) or next_raw is raw:
            break
        raw = next_raw

    blocks = getattr(raw, "blocks", None)
    enabled_indices: list[int] = []
    skipped_indices: list[int] = []
    dev: torch.device | None = None

    skip_first = max(0, int(skip_first_n_blocks))
    skip_last = max(0, int(skip_last_n_blocks))
    skip_attn_qkv = bool(hybrid_hg_only or skip_attention_qkv)
    skip_attn_wo = skip_attn_qkv if skip_attention_wo is None else bool(skip_attention_wo)

    def _configure_block(idx: int, orig_blk: nn.Module, end_idx: int) -> None:
        nonlocal dev
        mixer = getattr(orig_blk, "mixer", None)
        wq = getattr(mixer, "wq", None) if mixer is not None else None
        wk = getattr(mixer, "wk", None) if mixer is not None else None
        wv = getattr(mixer, "wv", None) if mixer is not None else None
        wo = getattr(mixer, "wo", None) if mixer is not None else None
        if dev is None and isinstance(wq, nn.Linear) and hasattr(wq, "weight"):
            dev = wq.weight.device
        eligible_fp8 = (
            isinstance(wq, FP8Linear)
            and isinstance(wk, FP8Linear)
            and isinstance(wv, FP8Linear)
            and isinstance(wo, FP8Linear)
        )
        is_attn_blk = (getattr(orig_blk, "kind", None) == "A") or (
            mixer is not None and type(mixer).__name__ == "FlashAttention3D"
        )
        qkv_ok = (not is_attn_blk) or (not skip_attn_qkv)
        wo_ok = (not is_attn_blk) or (not skip_attn_wo)
        if (skip_first <= idx < end_idx) and eligible_fp8 and (qkv_ok or wo_ok):
            assert isinstance(wq, FP8Linear)
            blk_dev = wq.weight.device
            if dev is None:
                dev = blk_dev
            orig_blk._nvfp4_qkv_enabled = True
            orig_blk._nvfp4_qkv_active = True
            orig_blk._nvfp4_qkv_qkv_enabled = bool(qkv_ok)
            orig_blk._nvfp4_qkv_wo_enabled = bool(wo_ok)
            orig_blk._nvfp4_qkv_min_m = int(min_m)
            orig_blk._nvfp4_qkv_use_rht = bool(use_rht)
            orig_blk._nvfp4_qkv_use_bwd_sr = bool(use_bwd_sr)
            orig_blk._nvfp4_qkv_delayed_amax = bool(use_delayed_amax)
            orig_blk.register_buffer(
                "_nvfp4_qkv_amax_ring", create_nvfp4_qkv_amax_ring(blk_dev), persistent=False
            )
            enabled_indices.append(idx)
        else:
            orig_blk._nvfp4_qkv_enabled = False
            orig_blk._nvfp4_qkv_active = False
            orig_blk._nvfp4_qkv_qkv_enabled = False
            orig_blk._nvfp4_qkv_wo_enabled = False
            old_ring = orig_blk._buffers.pop("_nvfp4_qkv_amax_ring", None)
            if isinstance(old_ring, torch.Tensor):
                _RING_SEEDED_MASK.pop(_ring_key(old_ring), None)
            skipped_indices.append(idx)

    if blocks is not None and isinstance(blocks, nn.ModuleList):
        n_blocks = len(blocks)
        end_idx = max(skip_first, n_blocks - skip_last)
        for idx, blk in enumerate(blocks):
            _configure_block(idx, getattr(blk, "_orig_mod", blk), end_idx)
    else:
        seen: set[int] = set()
        found_blks: list[nn.Module] = []
        for mod in raw.modules():
            orig = getattr(mod, "_orig_mod", mod)
            if id(orig) in seen:
                continue
            mixer = getattr(orig, "mixer", None)
            if mixer is not None and hasattr(orig, "norm1") and hasattr(mixer, "wq"):
                seen.add(id(orig))
                found_blks.append(orig)
        n_blocks = len(found_blks)
        end_idx = max(skip_first, n_blocks - skip_last)
        for idx, orig_blk in enumerate(found_blks):
            _configure_block(idx, orig_blk, end_idx)

    if dev is not None and dev.type == "cuda" and use_rht:
        get_rht16_matrix(dev)
        get_rht64_block_diag_bf16(dev)

    return {
        "enabled": len(enabled_indices),
        "enabled_blocks": enabled_indices,
        "skipped_blocks": skipped_indices,
        "min_m": int(min_m),
        "use_rht": bool(use_rht),
        "use_bwd_sr": bool(use_bwd_sr),
        "hybrid_hg_only": bool(hybrid_hg_only),
        "skip_attention_qkv": bool(skip_attn_qkv),
        "skip_attention_wo": bool(skip_attn_wo),
    }


def set_crossblock_l2_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle `S14` `L2` cross-block deferred residual path on `CorrHyena4DV3` models (`0` recompiles)."""
    flag = bool(enabled)
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        next_raw = getattr(raw, "module", None)
        if not isinstance(next_raw, nn.Module):
            next_raw = getattr(raw, "_orig_mod", None)
        if not isinstance(next_raw, nn.Module) or next_raw is raw:
            break
        raw = next_raw
    count = 0
    seen: set[int] = set()
    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        oid = id(orig)
        if oid in seen:
            continue
        if hasattr(orig, "_enable_crossblock_l2"):
            seen.add(oid)
            setattr(orig, "_enable_crossblock_l2", flag)
            count += 1
    if count == 0:
        setattr(raw, "_enable_crossblock_l2", flag)
        count = 1
    return count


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
    "_ENABLE_FAST_TRITON_LAUNCH",
    "_s14_add_rmsnorm_asym_kv_single_read_v1",
    "_s14_fused_add_cat_prefix_v1",
    "_s14_fused_rmsnorm_mxfp8_quant_v1",
    "_s14_fused_rmsnorm_nvfp4_quant_v1",
    "_s14_mxfp8_quant_packed2_v1",
    "_s14_nvfp4_batched3_delayed_v1",
    "_s14_nvfp4_bhld_quant_delayed_v1",
    "_s14_rmsnorm_bwd_asym_kv_dsum_v1",
    "can_use_l2_rmsnorm_asym_qkv",
    "can_use_l2_rmsnorm_qkv",
    "can_use_nvfp4_qkv",
    "create_nvfp4_qkv_amax_ring",
    "enable_nvfp4_qkv",
    "fused_add_cat_prefix",
    "fused_add_rmsnorm_asym_kv_qkv_mxfp8",
    "fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8",
    "fused_add_rmsnorm_shared_qkv_mxfp8",
    "fused_add_rmsnorm_shared_qkv_nvfp4",
    "fused_bhld_out_proj_nvfp4",
    "nvfp4_linear_q1",
    "set_crossblock_l2_enabled",
]
