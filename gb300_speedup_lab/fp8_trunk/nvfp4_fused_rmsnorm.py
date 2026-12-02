"""Track 1 Wave 2 (W1-W2): Fused `(Add+)RMSNorm + 16x16 RHT + NVFP4` Dual-Axis Quantizer & MLP Fusion.

Eliminates the `P0-K3` `norm2` bypass on `NVFP4ReLU2MLP` (`blocks[0..6]`):
  - Previously, `_skip_fused_norm2_mxfp8 = True` forced `blocks[0..6]` to pay an unfused
    `Add+RMSNorm -> 134 MB BF16 h2 HBM write -> amax read -> NVFP4+RHT quant read` (402 MB wasted
    HBM traffic + 2 extra launches + 0.94 GiB saved `h2` activations across 7 blocks!).
  - **Zero-Pass Exact RMSNorm Global Scale Theorem:**
    After RMSNorm `y = (x_sum * rstd) * w` (`||x_sum * rstd||_2 == sqrt(D)`), for ANY 16-element
    slice `y_g` and orthogonal `16x16` RHT `Q16` (`||Q16||_2 == 1`),
      `||y_g @ Q16||_inf <= ||y_g||_2 <= sqrt(D) * max(|w|)`
    is mathematically guaranteed for ALL finite inputs `x`. Computing `max(|w|)` for free in registers
    while loading `w` yields `s_global = max(sqrt(D) * max(|w|) / 2688.0, 1e-12)`:
      - ZERO `amax` kernel launch!
      - ZERO intermediate BF16 `h2` HBM allocation or write (`-0.94 GiB` saved activations on 7 blocks)!
      - ZERO E4M3 scale clipping!
  - **Single-Pass `64x64` Streaming Triton 3.9 Kernel (`_fused_rmsnorm_nvfp4_dual_kernel`):**
    - Computes `x_sum = x + residual` (optional), `rstd`, normalizes `y = (x_sum * rstd) * w`,
      rotates via Tensor-Core `Q64 = block_diag(Q16, Q16, Q16, Q16)` (`±0.25` exact in BF16), and
      packs via native Blackwell `sm_103` PTX `cvt.rn.satfinite.e2m1x2.f32` directly into Dual-Axis
      `float4_e2m1fn_x2` + exact `SWIZZLE_32_4_4` `float8_e4m3fn` scales!
    - Working set <= 16 KB (SMEM << 99 KB); supports non-128-multiple `R` (`18464`, `32800`) and
      `D % 64 == 0` with zero-filled trailing swizzle padding.
  - **Fused Backward:** Reuses verified M1 zero-atomic `rmsnorm_bwd_multi` directly on `dx_nvfp4`
    and `x_sum`/`rstd` (zero extra `norm2.add_norm` backward, zero code duplication!).
  - **Drop-In Composable Patcher (`patch_trunk_fused_nvfp4_rmsnorm`):**
    Upgrades `blocks[0..6]` (which hold `NVFP4ReLU2MLP`) to `FusedNorm2NVFP4HybridBlock` without
    touching any frozen M1-M3 files; `block 7` keeps M1 fused MXFP8, `M < min_m` falls back to M1
    fused MXFP8, and 10% BF16 cooldown / eval fall back cleanly to BF16!
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.model import RMSNorm
from second_opt.vos.fp8_linear import FP8Linear, _ceil_div, _pad_up
from second_opt.vos.models import VOSHybridBlock, _drop_path

from .fused_relu2_mxfp8 import _has_module_hooks
from .fused_rmsnorm_qkv_mxfp8 import (
    FusedRMSNormMXFP8HybridBlock,
    _FusedAddRMSNormReLU2MLPMXFP8Fn,
    _finalize_oob_fake_out_m1,
    _find_oob_initialized_cuda_fake_m1,
    _has_oob_initialized_cuda_fake_m1,
    _make_oob_fake_out_m1,
    _prep_fake_grad_arg_m1,
    _rmsnorm_bwd_multi_kernel,
    _rmsnorm_bwd_multi_v1,
    _split_autograd_proxy_m1,
    patch_trunk_fused_rmsnorm_mxfp8,
)
from .nvfp4_mlp import (
    NVFP4_MAX_PRODUCT,
    NVFP4ReLU2MLP,
    _align16_cuda,
    _ceil_e4m3_torch,
    _ckpt_draw_or_replay_sr,
    _contig_resolved,
    _draw_eff_sr_seed_v1,
    _exec_nvfp4_quant_dual_auto_sr,
    _fwd_col_sr,
    _has_any_hooks,
    _has_custom_linear,
    _in_reentrant_ckpt_pass1_lab,
    _init_or_sanitize_sr_seed_buf_eager,
    _is_blackwell_cuda,
    _is_fake_or_abstract_tensor,
    _iter_unique_unwrapped_modules,
    _lab_advance_gpu_sr_seed_if_capturing,
    _lab_gpu_sr_seed_buf,
    _lab_is_capturing,
    _lab_sr_seed_buf_for_tensor,
    _maybe_advance_gpu_sr_seed_in_capture,
    _narrow_2d_owned,
    _narrow_rows_owned,
    _next_sr_seed,
    _no_autocast,
    _norm_cuda_device,
    _nvfp4_quant_dual_auto_sr_v1,
    _nvfp4_quant_dual_v1,
    _nvfp4_scaled_mm,
    _quantize_e2m1_rtn_pytorch,
    _quantize_e2m1_sr_pytorch,
    _resolve_cuda_compute_dtype,
    _sym_ceil_div,
    _sym_pad_up,
    _to_blocked_e4m3_reference,
    get_rht16_matrix,
    get_rht64_block_diag_bf16,
)
from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

try:
    import triton
    import triton.language as tl
    from .nvfp4_mlp import _e4m3_ceil

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# 1. Triton 3.9 Fused (Add+)RMSNorm + Q64 Tensor-Core RHT + Dual-Axis NVFP4 Kernel
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _pack_e2m1_rtn_u16_64(u, USE_PTX: tl.constexpr):
        """Pack `[64, 64]` FP32 `u` -> `[64, 16]` `uint16` (= 32 bytes/row `float4_e2m1fn_x2`) via RTN-even."""
        if USE_PTX:
            ev, od = tl.split(tl.reshape(u, (64, 32, 2)))
            a0, a2 = tl.split(tl.reshape(ev, (64, 16, 2)))
            a1, a3 = tl.split(tl.reshape(od, (64, 16, 2)))
            return tl.inline_asm_elementwise(
                asm="{ .reg .b8 b0, b1; cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1; cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3; mov.b16 $0, {b0, b1}; }",
                constraints="=h,f,f,f,f",
                args=[a0, a1, a2, a3],
                dtype=tl.uint16,
                is_pure=True,
                pack=1,
            )

        sign = tl.where(u < 0.0, 8, 0).to(tl.uint8)
        a = tl.abs(u)
        mag = tl.where(a > 0.25, 1, 0)
        mag = tl.where(a >= 0.75, 2, mag)
        mag = tl.where(a > 1.25, 3, mag)
        mag = tl.where(a >= 1.75, 4, mag)
        mag = tl.where(a > 2.50, 5, mag)
        mag = tl.where(a >= 3.50, 6, mag)
        mag = tl.where(a > 5.00, 7, mag).to(tl.uint8)
        ev, od = tl.split(tl.reshape(sign | mag, (64, 32, 2)))
        b = ((ev & 0x0F) | ((od & 0x0F) << 4)).to(tl.uint16)
        b_lo, b_hi = tl.split(tl.reshape(b, (64, 16, 2)))
        return b_lo | (b_hi << 8)

    @triton.jit
    def _pack_e2m1_sr_u16_64(u, sr_seed_u32, offs_u32, USE_PTX: tl.constexpr):
        """Pack `[64, 64]` FP32 `u` -> `[64, 16]` `uint16` via unbiased SR (CroissAttn Gap #1 col operand).

        Bit-for-bit the same hash/PTX as `nvfp4_mlp._quant_e2m1_pack64_u16(USE_SR=True)` (and upstream bb0530a), with
        `offs_u32` = the global `uint16` word index of each packed output (`[64, 16]`).
        """
        if USE_PTX:
            ev, od = tl.split(tl.reshape(u, (64, 32, 2)))
            a0, a2 = tl.split(tl.reshape(ev, (64, 16, 2)))
            a1, a3 = tl.split(tl.reshape(od, (64, 16, 2)))
            h = (offs_u32 ^ sr_seed_u32) * 0x27D4EB2D
            h = (h ^ (h >> 15)) * 0x85EBCA6B
            h = h ^ (h >> 13)
            return tl.inline_asm_elementwise(
                asm="cvt.rs.satfinite.e2m1x4.f32 $0, {$4, $3, $2, $1}, $5;",
                constraints="=h,f,f,f,f,r",
                args=[a0, a1, a2, a3, h],
                dtype=tl.uint16,
                is_pure=True,
                pack=1,
            )

        sign = tl.where(u < 0.0, 8, 0).to(tl.uint8)
        ac = tl.minimum(tl.abs(u), 6.0)
        s = tl.where(ac < 2.0, 2.0 * ac, tl.where(ac < 4.0, ac + 2.0, 0.5 * ac + 4.0))
        fl = tl.floor(s)
        prob = s - fl
        idx64 = tl.arange(0, 64).to(tl.uint32)
        base_h = tl.reshape(tl.broadcast_to(offs_u32[:, :, None], (64, 16, 4)), (64, 64))
        h = ((base_h * 4 + (idx64[None, :] & 3)) ^ sr_seed_u32) * 0x27D4EB2D
        h = (h ^ (h >> 15)) * 0x85EBCA6B
        h = h ^ (h >> 13)
        rand_u = (h & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
        mag = tl.minimum(fl.to(tl.int32) + tl.where(rand_u < prob, 1, 0), 7).to(tl.uint8)
        ev, od = tl.split(tl.reshape(sign | mag, (64, 32, 2)))
        b = ((ev & 0x0F) | ((od & 0x0F) << 4)).to(tl.uint16)
        b_lo, b_hi = tl.split(tl.reshape(b, (64, 16, 2)))
        return b_lo | (b_hi << 8)

    @triton.jit(do_not_specialize=("sr_seed",))
    def _fused_rmsnorm_nvfp4_dual_kernel(
        x_ptr,                  # [R, D] bf16/fp32 contiguous
        res_ptr,                # [R, D] (unused if not HAS_RESIDUAL)
        w_ptr,                  # [D] fp32/bf16 RMSNorm weight
        q64_ptr,                # [64, 64] bf16 block_diag(Q16, Q16, Q16, Q16) (unused if not USE_RHT)
        x_sum_out_ptr,          # [R, D] bf16/fp32 (unused if not STORE_X_SUM)
        rstd_out_ptr,           # [R] fp32 (unused if not STORE_RSTD)
        s_global_row_ptr,       # [1] fp32 row-axis global decoding scale (1x sqrt(D)*max|w|/2688)
        s_global_col_ptr,       # [1] fp32 col-axis global decoding scale (4x sqrt(D)*max|w|/2688 if RHT else 1x)
        q_row_ptr,              # [R_pad, D // 2] uint8 (unused if not NEED_ROW)
        s_row_u8_ptr,           # flat uint8 view of [num_r_tiles*128, num_c_atoms*4]
        q_col_t_ptr,            # [D, R_pad // 2] uint8 (unused if not NEED_COL)
        s_col_u8_ptr,           # flat uint8 view of [num_c_tiles*128, num_r_atoms*4]
        sr_seed_ptr,            # [1] int32 GPU SR seed buffer (read only when USE_GPU_SEED)
        R, R_pad,
        num_c_atoms,            # D // 64
        num_r_atoms,            # R_pad // 64 (when NEED_COL)
        sr_seed,                # int32 host SR seed for the col (backward-consumed) operand (CroissAttn Gap #1)
        eps: tl.constexpr,
        D: tl.constexpr,
        SQRT_D_OVER_MAX: tl.constexpr,  # sqrt(D) / 2688.0
        HAS_RESIDUAL: tl.constexpr,
        STORE_X_SUM: tl.constexpr,
        STORE_RSTD: tl.constexpr,
        USE_RHT: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        SR_COL: tl.constexpr = False,        # SR on col operand (stream `sr_seed ^ 0x5A5A5A5A`); row stays RTN
        USE_GPU_SEED: tl.constexpr = False,  # effective seed = sr_seed ^ load(sr_seed_ptr) (CUDA-graph-safe)
    ):
        """64-row streaming CTA: `(Add+)RMSNorm + Q64 TC-RHT + Dual-Axis SWIZZLE_32_4_4 NVFP4`.

        Launches `grid = (num_r_tiles_128 * 2,)`. Trailing padding stripes (`pid_r64 >= num_r_atoms`
        when `R_pad % 128 == 64`) zero-fill their disjoint half of the last `s_row` 128x4 swizzle atom!
        """
        pid_r64 = tl.program_id(0).to(tl.int64)
        tile_r = pid_r64 // 2
        half_r = pid_r64 % 2

        R64 = tl.full((), R, tl.int64)
        Rp64 = tl.full((), R_pad, tl.int64)
        Rh64 = Rp64 // 2
        D64 = tl.full((), D, tl.int64)
        Dh64 = D64 // 2
        nc_atoms64 = tl.full((), num_c_atoms, tl.int64)
        nr_atoms64 = tl.full((), num_r_atoms, tl.int64)

        r_loc = tl.arange(0, 64).to(tl.int64)
        outer_r = half_r * 64 + r_loc  # 0..63 or 64..127 -> disjoint halves of 128-row swizzle atom!
        swiz_r64 = ((outer_r % 32) * 16 + (outer_r // 32) * 4)[:, None] + tl.arange(0, 4).to(tl.int64)[None, :]

        # Handle trailing 64-row padding half (when R_pad % 128 == 64, e.g. M=32800 -> R_pad=32832!)
        r_start = pid_r64 * 64
        if r_start >= Rp64:
            if NEED_ROW:
                z64x4 = tl.zeros((64, 4), dtype=tl.uint8)
                for c_atom in range(0, D // 64):
                    c_a64 = tl.full((), 1, tl.int64) * c_atom
                    tl.store(s_row_u8_ptr + (tile_r * nc_atoms64 + c_a64) * 512 + swiz_r64, z64x4)
            return

        r_offs = r_start + r_loc
        r_mask = r_offs < R64
        r_out_mask = r_offs < Rp64

        # --- Pass 1: Stream x (+ res) in coalesced 64x64 blocks -> x_sum, sum_sq, w_amax ---
        sum_sq = tl.zeros((64,), dtype=tl.float32)
        w_amax = tl.full((), 0.0, dtype=tl.float32)

        for c_atom in range(0, D // 64):
            c_a64 = tl.full((), 1, tl.int64) * c_atom
            c64 = c_a64 * 64 + tl.arange(0, 64).to(tl.int64)
            off = r_offs[:, None] * D64 + c64[None, :]
            xv = tl.load(x_ptr + off, mask=r_mask[:, None], other=0.0).to(tl.float32)
            if HAS_RESIDUAL:
                rv = tl.load(res_ptr + off, mask=r_mask[:, None], other=0.0).to(tl.float32)
                xv = xv + rv
            if STORE_X_SUM:
                s_out = xv.to(x_sum_out_ptr.dtype.element_ty)
                tl.store(x_sum_out_ptr + off, s_out, mask=r_mask[:, None])
                xv = s_out.to(tl.float32)
            elif HAS_RESIDUAL:
                xv = xv.to(x_ptr.dtype.element_ty).to(tl.float32)
            sum_sq += tl.sum(xv * xv, axis=1)
            wv = tl.load(w_ptr + c64).to(tl.float32)
            w_amax = tl.maximum(w_amax, tl.max(tl.abs(wv), axis=0))

        rstd = tl.where(r_mask, tl.math.rsqrt(sum_sq * (1.0 / D) + eps), 0.0)
        if STORE_RSTD:
            tl.store(rstd_out_ptr + r_offs, rstd, mask=r_mask)

        # Exact zero-pass RMSNorm global scales:
        # - Row axis (D): slice lies inside one RMSNorm row -> ||y[r, c:c+16] @ Q16||_inf <= sqrt(D)*max|w| (1x).
        # - Col axis (R): slice spans 16 independent rows -> ||yt[c, r:r+16] @ Q16||_inf <= 4*sqrt(D)*max|w| (4x if RHT else 1x).
        s_glob_row = tl.maximum(w_amax * SQRT_D_OVER_MAX, 1e-12)
        s_glob_col = tl.maximum(w_amax * ((4.0 * SQRT_D_OVER_MAX) if USE_RHT else SQRT_D_OVER_MAX), 1e-12)
        if pid_r64 == 0:
            tl.store(s_global_row_ptr, s_glob_row)
            tl.store(s_global_col_ptr, s_glob_col)
        inv_6s_row = 1.0 / (6.0 * s_glob_row)
        inv_6s_col = 1.0 / (6.0 * s_glob_col)

        if USE_RHT:
            idx64 = tl.arange(0, 64).to(tl.int64)
            Q64 = tl.load(q64_ptr + idx64[:, None] * 64 + idx64[None, :]).to(tl.bfloat16)

        q_row_u16 = q_row_ptr.to(tl.pointer_type(tl.uint16))
        q_col_u16 = q_col_t_ptr.to(tl.pointer_type(tl.uint16))
        d_u16_stride = Dh64 // 2
        r_u16_stride = Rh64 // 2
        r16_col = pid_r64 * 16 + tl.arange(0, 16).to(tl.int64)
        c_loc = tl.arange(0, 64).to(tl.int64)
        if SR_COL:
            sr_col_u32 = tl.full((), sr_seed, tl.uint32)
            if USE_GPU_SEED:
                sr_col_u32 = sr_col_u32 ^ tl.load(sr_seed_ptr).to(tl.uint32)
            sr_col_u32 = sr_col_u32 ^ tl.full((), 0x5A5A5A5A, tl.uint32)

        # --- Pass 2: Re-read L2-hot x_sum in 64x64 blocks -> Norm + Q64 RHT + Dual-Axis NVFP4 ---
        for c_atom in range(0, D // 64):
            c_a64 = tl.full((), 1, tl.int64) * c_atom
            c64 = c_a64 * 64 + c_loc
            off = r_offs[:, None] * D64 + c64[None, :]
            if STORE_X_SUM:
                xv = tl.load(x_sum_out_ptr + off, mask=r_mask[:, None], other=0.0).to(tl.float32)
            else:
                xv = tl.load(x_ptr + off, mask=r_mask[:, None], other=0.0).to(tl.float32)
                if HAS_RESIDUAL:
                    xv = xv + tl.load(res_ptr + off, mask=r_mask[:, None], other=0.0).to(tl.float32)
                    # round like the STORE_X_SUM store/reload (x_sum dtype == x dtype) -> mode-independent codes
                    xv = xv.to(x_ptr.dtype.element_ty).to(tl.float32)
            wv = tl.load(w_ptr + c64).to(tl.float32)
            y_f32 = (xv * rstd[:, None]) * wv[None, :]  # [64, 64]

            if NEED_ROW:
                v_rot = tl.dot(y_f32.to(tl.bfloat16), Q64, out_dtype=tl.float32) if USE_RHT else y_f32
                v_3d = tl.reshape(v_rot, (64, 4, 16))
                blk_amax = tl.max(tl.abs(v_3d), axis=2)  # [64, 4]
                s_blk_fp8 = _e4m3_ceil(tl.clamp(blk_amax * inv_6s_row, 0.0, 448.0))
                s_eff = s_blk_fp8.to(tl.float32) * s_glob_row
                inv_eff = tl.where(s_eff > 0.0, 1.0 / s_eff, 0.0)
                u = tl.reshape(v_3d * inv_eff[:, :, None], (64, 64))
                packed16 = _pack_e2m1_rtn_u16_64(u, USE_PTX=USE_PTX)
                c16 = c_a64 * 16 + tl.arange(0, 16).to(tl.int64)
                tl.store(
                    q_row_u16 + r_offs[:, None] * d_u16_stride + c16[None, :],
                    packed16,
                    mask=r_out_mask[:, None],
                )
                tl.store(
                    s_row_u8_ptr + (tile_r * nc_atoms64 + c_a64) * 512 + swiz_r64,
                    tl.cast(s_blk_fp8, tl.uint8, bitcast=True),
                )

            if NEED_COL:
                yt_f32 = tl.trans(y_f32)  # [64, 64] (indexed [c_local, r_local])
                vt_rot = tl.dot(yt_f32.to(tl.bfloat16), Q64, out_dtype=tl.float32) if USE_RHT else yt_f32
                v_3d = tl.reshape(vt_rot, (64, 4, 16))
                blk_amax = tl.max(tl.abs(v_3d), axis=2)  # [64, 4]
                s_blk_fp8 = _e4m3_ceil(tl.clamp(blk_amax * inv_6s_col, 0.0, 448.0))
                s_eff = s_blk_fp8.to(tl.float32) * s_glob_col
                inv_eff = tl.where(s_eff > 0.0, 1.0 / s_eff, 0.0)
                u = tl.reshape(v_3d * inv_eff[:, :, None], (64, 64))
                if SR_COL:
                    offs_u32 = (c64[:, None] * r_u16_stride + r16_col[None, :]).to(tl.uint32)
                    packed16 = _pack_e2m1_sr_u16_64(u, sr_col_u32, offs_u32, USE_PTX=USE_PTX)
                else:
                    packed16 = _pack_e2m1_rtn_u16_64(u, USE_PTX=USE_PTX)
                tl.store(
                    q_col_u16 + c64[:, None] * r_u16_stride + r16_col[None, :],
                    packed16,
                )
                tile_c = c_a64 // 2
                half_c = c_a64 % 2
                outer_c = half_c * 64 + c_loc
                swiz_c64 = ((outer_c % 32) * 16 + (outer_c // 32) * 4)[:, None] + tl.arange(0, 4).to(tl.int64)[None, :]
                tl.store(
                    s_col_u8_ptr + (tile_c * nr_atoms64 + pid_r64) * 512 + swiz_c64,
                    tl.cast(s_blk_fp8, tl.uint8, bitcast=True),
                )

        # If D % 128 == 64 (odd num_c_atoms), zero-fill trailing 64 rows of last s_col 128-row tile!
        if NEED_COL and ((D // 64) % 2 == 1):
            last_tile_c = tl.full((), (D // 64) // 2, tl.int64)
            outer_pad = 64 + c_loc
            swiz_pad = ((outer_pad % 32) * 16 + (outer_pad // 32) * 4)[:, None] + tl.arange(0, 4).to(tl.int64)[None, :]
            tl.store(
                s_col_u8_ptr + (last_tile_c * nr_atoms64 + pid_r64) * 512 + swiz_pad,
                tl.zeros((64, 4), dtype=tl.uint8),
            )


# =============================================================================
# 2. torch.library.custom_op Registration (Selective AutocastCUDA + FakeTensor Safe)
# =============================================================================


def _resolve_add_sum_dtype_m3(x: torch.Tensor, residual: torch.Tensor | None, has_residual: bool) -> torch.dtype:
    """Resolve `x + residual` output dtype (`aten::add` Promote rule, #1790-3a):
    NEVER narrow the residual highway under `torch.amp.autocast` (`fp32 + fp32 -> fp32`, `fp16 + bf16 -> fp32`, `fp64 -> fp64`)."""
    if has_residual and residual is not None:
        return torch.promote_types(x.dtype, residual.dtype)
    return x.dtype


def _validate_fused_rmsnorm_nvfp4_args(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    has_residual: bool,
) -> tuple[Any, int]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    R0, D0 = x.shape
    D_i = int(D0)
    if D_i <= 0 or (D_i % 64 != 0):
        raise ValueError(f"Fused RMSNorm+NVFP4 requires D > 0 and D % 64 == 0, got D={D_i}")
    if weight.ndim != 1 or int(weight.shape[0]) != D_i or weight.device != x.device:
        raise ValueError(
            f"Expected 1D RMSNorm weight of shape ({D_i},) on {x.device}, got {tuple(weight.shape)} on {weight.device}"
        )
    if has_residual and (residual.shape != x.shape or residual.device != x.device):
        raise ValueError(
            f"has_residual=True requires residual matching x ({tuple(x.shape)}, {x.device}), "
            f"got ({tuple(residual.shape)}, {residual.device})"
        )
    return R0, D_i


def _fused_rmsnorm_nvfp4_quant_impl(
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
    eff_seed_buf_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate_fused_rmsnorm_nvfp4_args(x, residual, weight, has_residual)
    target_dtype = _resolve_add_sum_dtype_m3(x, residual, has_residual)
    R, D = int(x.shape[0]), int(x.shape[1])

    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    num_c_atoms = D // 64
    num_r_atoms = R_pad // 64 if need_col else 1

    # #1790-3c: Preserve exact `float64` `x + residual` (`(1 + 2^-30) + (-1) == 2^-30`) before any FP32 kernel cast!
    is_f64 = target_dtype == torch.float64 or weight.dtype == torch.float64
    f64_x_sum_pre: torch.Tensor | None = None
    if is_f64 and _HAS_TRITON and x.is_cuda and D <= 4096 and R > 0:
        with _no_autocast(), torch.cuda.device(x.device):
            if has_residual:
                f64_x_sum_pre = (x.to(dtype=torch.float64) + residual.to(dtype=torch.float64)).to(dtype=target_dtype)
            else:
                f64_x_sum_pre = x.to(dtype=target_dtype).clone()
            xc = _align16_cuda(f64_x_sum_pre.float())
            rc = xc
            wc = _align16_cuda(weight.float() if weight.dtype == torch.float64 else weight)
        k_has_res = False
        k_store_sum = False
    else:
        xc = _align16_cuda(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
        rc = (
            _align16_cuda(residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual)
            if has_residual
            else xc
        )
        wc = _align16_cuda(weight)
        k_has_res = bool(has_residual)
        k_store_sum = bool(store_x_sum)

    use_triton = bool(
        _HAS_TRITON
        and xc.is_cuda
        and D <= 4096
        and R > 0
        and xc.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and wc.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
    # Col SR on the Triton path and the CPU reference. The CUDA wide-D (D > 4096) fallback keeps the col operand RTN
    # exactly like upstream's legacy fallback (a host `torch.Generator` is not CUDA-graph-capture safe); no seed drawn.
    sr_col_on = bool(use_sr_col) and bool(need_col) and (use_triton or not xc.is_cuda)
    if eff_seed_buf_override is not None:
        col_seed = 0
        seed_snap = eff_seed_buf_override.reshape(-1)[:1]
        gpu_seed_on = bool(sr_col_on and use_triton)
    else:
        gpu_seed_on = bool(sr_col_on and use_triton and _lab_is_capturing(xc.device))  # GPU seed only under capture (S14)
        col_seed, seed_snap = _ckpt_draw_or_replay_sr(sr_col_on, xc.device, gpu_seed_on, seed_fn=_next_sr_seed)

    if use_triton:
        with torch.cuda.device(xc.device):
            if f64_x_sum_pre is not None:
                x_sum_out = f64_x_sum_pre if store_x_sum else torch.empty((0,), device=xc.device, dtype=target_dtype)
            else:
                x_sum_out = torch.empty((R, D), device=xc.device, dtype=target_dtype) if store_x_sum else torch.empty((0,), device=xc.device, dtype=target_dtype)
            rstd_out = torch.empty((R,), device=xc.device, dtype=torch.float32) if store_rstd else torch.empty((0,), device=xc.device, dtype=torch.float32)
            s_global_row = torch.empty((1,), device=xc.device, dtype=torch.float32)
            s_global_col = torch.empty((1,), device=xc.device, dtype=torch.float32)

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

            q64_mat = get_rht64_block_diag_bf16(xc.device) if use_rht else xc
            use_ptx = _is_blackwell_cuda(xc.device)
            eff_gpu_seed_on = bool(sr_col_on and (seed_snap is not None or gpu_seed_on))
            sr_seed_buf = (
                _align16_cuda(seed_snap)
                if seed_snap is not None
                else (_lab_gpu_sr_seed_buf(xc.device) if eff_gpu_seed_on else s_global_row)
            )
            grid = (num_r_tiles * 2,)
            _fused_rmsnorm_nvfp4_dual_kernel[grid](
                xc, rc, wc, q64_mat,
                x_sum_out if k_store_sum else xc,
                rstd_out if store_rstd else s_global_row,
                s_global_row,
                s_global_col,
                q_row_u8 if need_row else q_col_u8,
                s_row_u8.view(-1) if need_row else s_col_u8.view(-1),
                q_col_u8 if need_col else q_row_u8,
                s_col_u8.view(-1) if need_col else s_row_u8.view(-1),
                sr_seed_buf,
                R, R_pad, num_c_atoms, num_r_atoms, col_seed,
                eps=float(eps),
                D=D,
                SQRT_D_OVER_MAX=math.sqrt(float(D)) / NVFP4_MAX_PRODUCT,
                HAS_RESIDUAL=k_has_res,
                STORE_X_SUM=k_store_sum,
                STORE_RSTD=bool(store_rstd),
                USE_RHT=bool(use_rht),
                USE_PTX=use_ptx,
                NEED_ROW=bool(need_row),
                NEED_COL=bool(need_col),
                SR_COL=sr_col_on,
                USE_GPU_SEED=eff_gpu_seed_on,
                num_warps=8,
                maxnreg=128,
            )
            return (
                x_sum_out,
                rstd_out,
                q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
                s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
                q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
                s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
                s_global_row,
                s_global_col,
            )

    # Pure PyTorch reference fallback (CPU or D > 4096 or R == 0; #1672-5c & #1790-3c: exact float64 add, 0 autocast!)
    with _no_autocast():
        eff_col_seed = int(col_seed) & 0x7FFFFFFF
        if eff_seed_buf_override is not None and sr_col_on and R > 0 and D > 0 and not xc.is_cuda:
            eff_col_seed = (eff_col_seed ^ int(eff_seed_buf_override.reshape(-1)[0].item())) & 0x7FFFFFFF
        acc_dt = torch.float64 if (target_dtype == torch.float64 or wc.dtype == torch.float64) else torch.float32
        x_sum_acc = (xc.to(dtype=acc_dt) + rc.to(dtype=acc_dt)) if has_residual else xc.to(dtype=acc_dt)
        x_sum_r = x_sum_acc.to(dtype=target_dtype)
        # never return an alias of the input (`x` or `residual`)
        alias_ptrs = (x.data_ptr(), residual.data_ptr()) if has_residual else (x.data_ptr(),)
        x_sum_out = (
            (x_sum_r.clone() if x_sum_r.data_ptr() in alias_ptrs else x_sum_r)
            if store_x_sum
            else torch.empty((0,), device=xc.device, dtype=target_dtype)
        )
        rstd_acc = torch.rsqrt(x_sum_r.to(dtype=acc_dt).square().mean(dim=-1) + float(eps))
        rstd = rstd_acc.to(dtype=torch.float32)
        rstd_out = rstd if store_rstd else torch.empty((0,), device=xc.device, dtype=torch.float32)
        yf = (x_sum_r.to(dtype=acc_dt) * rstd_acc.unsqueeze(-1) * wc.to(dtype=acc_dt)).float()
        w_amax = wc.float().abs().max()
        sqrt_d_over_max = math.sqrt(float(D)) / NVFP4_MAX_PRODUCT
        s_global_row = torch.clamp(w_amax * sqrt_d_over_max, min=1e-12).reshape(1).to(dtype=torch.float32)
        s_global_col = torch.clamp(
            w_amax * ((4.0 * sqrt_d_over_max) if use_rht else sqrt_d_over_max), min=1e-12
        ).reshape(1).to(dtype=torch.float32)
        y_pad = F.pad(yf, (0, 0, 0, R_pad - R)) if R_pad != R else yf

        if need_row:
            y_blk = y_pad.view(R_pad, D // 16, 16)
            if use_rht and y_blk.numel() > 0:
                y_blk = y_blk @ get_rht16_matrix(xc.device)
            blk_amax = y_blk.abs().max(dim=-1).values
            s_blk_fp8 = _ceil_e4m3_torch(torch.clamp(blk_amax / (6.0 * s_global_row), 0.0, 448.0))
            s_eff = s_blk_fp8.float() * s_global_row
            u = y_blk * torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff)).unsqueeze(-1)
            nib = _quantize_e2m1_rtn_pytorch(u).view(R_pad, D // 2, 2)
            q_row = ((nib[..., 0] & 0x0F) | ((nib[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
            s_row = _to_blocked_e4m3_reference(s_blk_fp8)
        else:
            q_row = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
            s_row = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)

        if need_col:
            yt_blk = y_pad.t().contiguous().view(D, R_pad // 16, 16)
            if use_rht and yt_blk.numel() > 0:
                yt_blk = yt_blk @ get_rht16_matrix(xc.device)
            blk_amax = yt_blk.abs().max(dim=-1).values
            s_blk_fp8 = _ceil_e4m3_torch(torch.clamp(blk_amax / (6.0 * s_global_col), 0.0, 448.0))
            s_eff = s_blk_fp8.float() * s_global_col
            u = yt_blk * torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff)).unsqueeze(-1)
            if sr_col_on and u.numel() > 0:
                gen = torch.Generator(device=xc.device).manual_seed((eff_col_seed ^ 0x5A5A5A5A) & 0x7FFFFFFF)
                nib = _quantize_e2m1_sr_pytorch(u, torch.rand(u.shape, device=xc.device, generator=gen))
            else:
                nib = _quantize_e2m1_rtn_pytorch(u)
            nib = nib.view(D, R_pad // 2, 2)
            q_col = ((nib[..., 0] & 0x0F) | ((nib[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
            s_col = _to_blocked_e4m3_reference(s_blk_fp8)
        else:
            q_col = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
            s_col = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)

    return x_sum_out, rstd_out, q_row, s_row, q_col, s_col, s_global_row, s_global_col


def _fake_fused_rmsnorm_nvfp4_outputs(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    need_row: bool,
    need_col: bool,
):
    R, D = _validate_fused_rmsnorm_nvfp4_args(x, residual, weight, has_residual)
    R_pad = _sym_pad_up(R, 64) if need_col else _sym_pad_up(R, 16)
    num_r_tiles = _sym_ceil_div(R_pad, 128)
    num_c_tiles = _sym_ceil_div(D, 128)
    num_c_atoms = D // 64
    num_r_atoms = R_pad // 64 if need_col else 1
    out_dt = _resolve_add_sum_dtype_m3(x, residual, has_residual)
    x_sum = torch.empty((R, D), device=x.device, dtype=out_dt) if store_x_sum else torch.empty((0,), device=x.device, dtype=out_dt)
    rstd = torch.empty((R,), device=x.device, dtype=torch.float32) if store_rstd else torch.empty((0,), device=x.device, dtype=torch.float32)
    q_row = torch.empty((R_pad, D // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((D, R_pad // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    s_global_row = torch.empty((1,), device=x.device, dtype=torch.float32)
    s_global_col = torch.empty((1,), device=x.device, dtype=torch.float32)
    return x_sum, rstd, q_row, s_row, q_col, s_col, s_global_row, s_global_col


@torch.library.custom_op("gb300_lab::fused_rmsnorm_nvfp4_quant_seeded_v1", mutates_args=())
def _fused_rmsnorm_nvfp4_quant_seeded_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eff_seed_buf: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if eff_seed_buf.dtype != torch.int32 or eff_seed_buf.numel() < 1 or eff_seed_buf.device != x.device:
        raise ValueError(
            f"Expected int32[>=1] eff_seed_buf on {x.device}, got {eff_seed_buf.dtype} {tuple(eff_seed_buf.shape)} on {eff_seed_buf.device}"
        )
    return _fused_rmsnorm_nvfp4_quant_impl(
        x, residual, weight, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col, use_sr_col,
        eff_seed_buf_override=eff_seed_buf,
    )


@_fused_rmsnorm_nvfp4_quant_seeded_v1.register_fake
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eff_seed_buf: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
):
    if eff_seed_buf.dtype != torch.int32 or eff_seed_buf.numel() < 1 or eff_seed_buf.device != x.device:
        raise ValueError(
            f"Expected int32[>=1] eff_seed_buf on {x.device}, got {eff_seed_buf.dtype} {tuple(eff_seed_buf.shape)} on {eff_seed_buf.device}"
        )
    return _fake_fused_rmsnorm_nvfp4_outputs(x, residual, weight, has_residual, store_x_sum, store_rstd, need_row, need_col)


def _fused_rmsnorm_nvfp4_seeded_autocast_cuda(
    _keyset,
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eff_seed_buf: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
):
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        return _fused_rmsnorm_nvfp4_quant_seeded_v1._opoverload(
            x, residual, weight, eff_seed_buf, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col, use_sr_col
        )


_fused_rmsnorm_nvfp4_quant_seeded_v1._lib.impl(
    _fused_rmsnorm_nvfp4_quant_seeded_v1._name,
    _fused_rmsnorm_nvfp4_seeded_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


@torch.library.custom_op(
    "gb300_lab::fused_rmsnorm_nvfp4_quant_v1", mutates_args=(), tags=(torch.Tag.nondeterministic_seeded,)
)
def _fused_rmsnorm_nvfp4_quant_v1(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(x_sum, rstd, q_row, s_row, q_col_t, s_col, s_global_row, s_global_col)`."""
    return _fused_rmsnorm_nvfp4_quant_impl(
        x, residual, weight, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col, use_sr_col
    )


@_fused_rmsnorm_nvfp4_quant_v1.register_fake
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
):
    return _fake_fused_rmsnorm_nvfp4_outputs(x, residual, weight, has_residual, store_x_sum, store_rstd, need_row, need_col)


def _fused_rmsnorm_nvfp4_autocast_cuda(
    _keyset,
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
):
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        return _fused_rmsnorm_nvfp4_quant_v1._opoverload(
            x, residual, weight, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col, use_sr_col
        )


_fused_rmsnorm_nvfp4_quant_v1._lib.impl(
    _fused_rmsnorm_nvfp4_quant_v1._name,
    _fused_rmsnorm_nvfp4_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)
_register_effectful_op(torch.ops.gb300_lab.fused_rmsnorm_nvfp4_quant_v1.default, _EffectType.ORDERED)


def _exec_fused_rmsnorm_nvfp4_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    gpu_seed_buf: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decomposed `draw_eff_sr_seed_v1(gpu_seed_buf)` + `fused_rmsnorm_nvfp4_quant_seeded_v1` path."""
    _R0, D0 = _validate_fused_rmsnorm_nvfp4_args(x, residual, weight, has_residual)
    can_sr_col = bool(use_sr_col) and bool(need_col) and ((_HAS_TRITON and x.is_cuda and D0 <= 4096) or not x.is_cuda)
    if can_sr_col and x.is_cuda and not torch.compiler.is_compiling() and x.shape[0] == 0:
        can_sr_col = False
    eff_seed = _draw_eff_sr_seed_v1(gpu_seed_buf, can_sr_col, False)
    return _fused_rmsnorm_nvfp4_quant_seeded_v1(
        x, residual, weight, eff_seed, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col, use_sr_col
    )


def fused_add_rmsnorm_nvfp4_quant(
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
    """Public entrypoint for single-pass `(Add+)RMSNorm + Q64 RHT + Dual-Axis NVFP4` quantization.

    Returns `(x_sum, rstd, q_row, s_row, q_col_t, s_col, s_global_row, s_global_col)`.
    """
    has_res = residual is not None
    res_arg = residual if has_res else x.new_empty((0,))
    _R0, D0 = _validate_fused_rmsnorm_nvfp4_args(x, res_arg, weight, has_res)
    # #1672-2c: Advance GPU SR seed under CUDA-graph capture when standalone col-SR is active and rows are nonempty!
    can_adv = bool(
        use_sr_col
        and need_col
        and _HAS_TRITON
        and x.is_cuda
        and D0 <= 4096
        and (torch.compiler.is_compiling() or int(x.shape[0]) > 0)
    )
    _maybe_advance_gpu_sr_seed_in_capture(x, can_adv)
    sbuf = _lab_sr_seed_buf_for_tensor(x)
    return _exec_fused_rmsnorm_nvfp4_quant(
        x, res_arg, weight, sbuf, float(eps), has_res,
        bool(store_x_sum), bool(store_rstd), bool(use_rht), bool(need_row), bool(need_col), bool(use_sr_col),
    )


@torch.library.custom_op("gb300_lab::nvfp4_rmsnorm_bwd_v1", mutates_args=())
def _nvfp4_rmsnorm_bwd_v1(
    x: torch.Tensor,
    weight: torch.Tensor,
    dy: torch.Tensor,
    dsum: torch.Tensor,
    rstd: torch.Tensor,
    has_dsum: bool,
    out_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precision-preserving RMSNorm backward (#1672-5a, #1680-1, #1704-2):
    - Keeps `x` in its saved forward dtype (never downcasting saved FP32 `x` under ambient autocast).
    - Keeps `dsum` (`grad_x_sum`) in full native dtype (e.g. FP32) and outputs `float32` when `out_fp32=True`,
      preserving sub-BF16 residual near-cancellation (`[-1, 1] + [1+2^-10, -1-2^-10] == [2^-10, -2^-10]`).
    - Launches `BLOCK_D == 8192` with `num_warps=8, maxnreg=255` (`0/0 B` `sm_103a` spills)."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [N, D] x, got {tuple(x.shape)}")
    N, D = int(x.shape[0]), int(x.shape[1])
    if D <= 0:
        raise ValueError(f"Expected D > 0, got D={D}")
    if weight.ndim != 1 or int(weight.shape[0]) != D or weight.device != x.device:
        raise ValueError(f"RMSNorm bwd weight mismatch: {tuple(weight.shape)}@{weight.device} vs ({D},)@{x.device}")
    if dy.shape != x.shape or dy.device != x.device:
        raise ValueError(f"RMSNorm bwd dy mismatch: {tuple(dy.shape)}@{dy.device} vs {tuple(x.shape)}@{x.device}")
    if has_dsum and (dsum.shape != x.shape or dsum.device != x.device):
        raise ValueError(f"RMSNorm bwd dsum mismatch: {tuple(dsum.shape)}@{dsum.device} vs {tuple(x.shape)}@{x.device}")
    if rstd.ndim != 1 or int(rstd.shape[0]) != N or rstd.device != x.device or rstd.dtype != torch.float32:
        raise ValueError(f"RMSNorm bwd rstd mismatch: {tuple(rstd.shape)} {rstd.dtype}@{rstd.device}")
    base_dt = torch.promote_types(x.dtype, dsum.dtype) if has_dsum else x.dtype
    out_dt = torch.float64 if base_dt == torch.float64 else (torch.float32 if bool(out_fp32) else base_dt)
    if N == 0:
        return torch.empty((0, D), device=x.device, dtype=out_dt), torch.zeros((D,), device=x.device, dtype=weight.dtype)
    triton_fp = (torch.float16, torch.bfloat16, torch.float32)
    if (
        _HAS_TRITON
        and _rmsnorm_bwd_multi_kernel is not None
        and x.is_cuda
        and D <= 8192
        and out_dt in triton_fp
        and x.dtype in triton_fp
        and weight.dtype in triton_fp
        and dy.dtype in triton_fp
        and (not has_dsum or dsum.dtype in triton_fp)
    ):
        xc = _align16_cuda(x)
        wc = _align16_cuda(weight)
        dyc = _align16_cuda(dy)
        dsumc = _align16_cuda(dsum) if has_dsum else dyc
        rstdc = _align16_cuda(rstd)
        dx = torch.empty((N, D), device=xc.device, dtype=out_dt)
        BLOCK_D = triton.next_power_of_2(D)
        rpp = 1 if N < 512 else (4 if N < 2048 else (16 if N <= 32768 else 32))
        n_progs = triton.cdiv(N, rpp)
        dw_part = torch.empty((n_progs, D), device=xc.device, dtype=torch.float32)
        any_fp32 = torch.float32 in (
            xc.dtype,
            out_dt,
            dsumc.dtype if has_dsum else xc.dtype,
            dyc.dtype,
            wc.dtype,
        )
        nw = 4 if (BLOCK_D < 1024 or (BLOCK_D == 1024 and not any_fp32)) else 8
        with torch.cuda.device(xc.device):
            _rmsnorm_bwd_multi_kernel[(n_progs,)](
                xc, wc, dyc, dyc, dyc, dyc, dsumc, rstdc, dx, dw_part, N,
                D=D, ROWS_PER_PROG=rpp, BLOCK_D=BLOCK_D,
                HAS_DY2=False, HAS_DY3=False, HAS_DY4=False, HAS_DSUM=bool(has_dsum),
                num_warps=nw,
                maxnreg=255,
            )
        return dx, dw_part.sum(dim=0).to(dtype=wc.dtype)
    with _no_autocast():
        acc_dt = torch.float64 if (
            x.dtype == torch.float64
            or weight.dtype == torch.float64
            or dy.dtype == torch.float64
            or (has_dsum and dsum.dtype == torch.float64)
        ) else torch.float32
        xf = x.to(dtype=acc_dt)
        dy_f = dy.to(dtype=acc_dt)
        rf = rstd.to(dtype=acc_dt).unsqueeze(-1)
        xhat = xf * rf
        dw = (dy_f * xhat).sum(dim=0).to(dtype=weight.dtype).contiguous()
        wdy = dy_f * weight.to(dtype=acc_dt).unsqueeze(0)
        c = (wdy * xhat).mean(dim=-1, keepdim=True)
        dx_f = (wdy - xhat * c) * rf
        if has_dsum:
            dx_f = dx_f + dsum.to(dtype=acc_dt)
        return dx_f.to(dtype=out_dt).contiguous(), dw


@_nvfp4_rmsnorm_bwd_v1.register_fake
def _(x, weight, dy, dsum, rstd, has_dsum, out_fp32=False):
    if x.ndim != 2 or int(x.shape[1]) <= 0:
        raise ValueError(f"Expected 2D [N, D>0] x, got {tuple(x.shape)}")
    D = int(x.shape[1])
    if weight.ndim != 1 or int(weight.shape[0]) != D or weight.device != x.device:
        raise ValueError("RMSNorm bwd weight mismatch")
    if dy.shape != x.shape or dy.device != x.device:
        raise ValueError("RMSNorm bwd dy mismatch")
    if has_dsum and (dsum.shape != x.shape or dsum.device != x.device):
        raise ValueError("RMSNorm bwd dsum mismatch")
    if rstd.ndim != 1 or rstd.shape[0] != x.shape[0] or rstd.device != x.device or rstd.dtype != torch.float32:
        raise ValueError("RMSNorm bwd rstd mismatch")
    base_dt = torch.promote_types(x.dtype, dsum.dtype) if has_dsum else x.dtype
    out_dt = torch.float64 if base_dt == torch.float64 else (torch.float32 if bool(out_fp32) else base_dt)
    return (
        torch.empty((x.shape[0], D), device=x.device, dtype=out_dt),
        torch.empty((D,), device=weight.device, dtype=weight.dtype),
    )


def _nvfp4_rmsnorm_bwd_autocast_cuda(_keyset, x, weight, dy, dsum, rstd, has_dsum, out_fp32=False):
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        return _nvfp4_rmsnorm_bwd_v1._opoverload(x, weight, dy, dsum, rstd, has_dsum, out_fp32)


_nvfp4_rmsnorm_bwd_v1._lib.impl(
    _nvfp4_rmsnorm_bwd_v1._name,
    _nvfp4_rmsnorm_bwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


# `gb300_lab::nvfp4_quant_dual_auto_sr_v1` now lives in `nvfp4_mlp.py` (re-exported above) so the plain NVFP4 MLP
# forward can draw col-SR seeds through the same opaque op (CroissAttn Gap #1).


# =============================================================================
# 3. Autograd Function: Fused (Add + RMSNorm) + NVFP4 ReLU^2 MLP (Zero h2 Round-Trip!)
# =============================================================================


def _fake_add_rmsnorm_nvfp4_relu2_mlp_m3(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    nw: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    eps: float,
    use_rht: bool,
    use_bwd_sr: bool,
    need_dx: bool,
    need_dres: bool,
    need_dnw: bool,
    need_dw1: bool,
    need_dw2: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, D, N = int(x_2d.shape[0]), int(x_2d.shape[1]), int(w2.shape[0])
    any_bwd = bool(need_dx or need_dres or need_dnw or need_dw1 or need_dw2)
    sum_dt = _resolve_add_sum_dtype_m3(x_2d, res_2d, True)
    oob = _find_oob_initialized_cuda_fake_m1(x_2d, res_2d, nw, w1, w2)
    if oob is not None:
        return (
            _make_oob_fake_out_m1(oob, (M, D), sum_dt, bool(need_dx or need_dres)),
            _make_oob_fake_out_m1(oob, (M, N), torch.bfloat16, any_bwd),
        )
    grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
    with _no_autocast(), grad_ctx:
        xd = _prep_fake_grad_arg_m1(x_2d, bool(need_dx))
        rd = _prep_fake_grad_arg_m1(res_2d, bool(need_dres))
        nwd = _prep_fake_grad_arg_m1(nw, bool(need_dnw))
        w1d = _prep_fake_grad_arg_m1(w1, bool(need_dw1))
        w2d = _prep_fake_grad_arg_m1(w2, bool(need_dw2))
        acc_dt = torch.float64 if any(t.dtype == torch.float64 for t in (xd, rd, nwd, w1d, w2d)) else torch.float32
        x_sum = (xd.to(acc_dt) + rd.to(acc_dt)).to(dtype=sum_dt).clone()
        xf = x_sum.to(acc_dt)
        h2 = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps)) * nwd.to(acc_dt)
        a = torch.relu(F.linear(h2.float(), w1d.float())).square()
        return x_sum, F.linear(a, w2d.float()).to(dtype=torch.bfloat16)


@_split_autograd_proxy_m1(_fake_add_rmsnorm_nvfp4_relu2_mlp_m3)
class _FusedAddRMSNormNVFP4ReLU2MLPFn:
    """Fuses `x_sum, h2 = norm2.add_norm(x, res); mlp_out = NVFP4_MLP(h2)` with ZERO BF16 `h2` HBM write!"""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,       # [M, K] bf16/fp32
        res_2d: torch.Tensor,     # [M, K] bf16/fp32
        nw: torch.Tensor,         # [K] fp32 RMSNorm weight
        w1: torch.Tensor,         # [H, K] fp32/bf16
        w2: torch.Tensor,         # [K, H] fp32/bf16
        eps: float,
        use_rht: bool,
        use_bwd_sr: bool,
        need_dx: bool,
        need_dres: bool,
        need_dnw: bool,
        need_dw1: bool,
        need_dw2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        N = w2.shape[0]
        need_norm_bwd = bool(need_dx or need_dres or need_dnw)
        need_dh = bool(need_norm_bwd or need_dw1)
        need_bwd = bool(need_dh or need_dw2)
        empty = x_2d.new_empty((0,))

        # CroissAttn Gap #1 (bb0530a): col operands (saved for dW/dX) SR'd with fresh seeds; row operands stay RTN.
        sr_col = _fwd_col_sr(use_bwd_sr)
        sbuf = _lab_sr_seed_buf_for_tensor(x_2d)

        with _no_autocast():
            if need_bwd and bool(use_bwd_sr) and x_2d.is_cuda:
                if torch.compiler.is_compiling() or _lab_is_capturing(x_2d.device, x_2d):
                    _ = _lab_advance_gpu_sr_seed_if_capturing(sbuf)
            # 1. Single-pass Fused Add+RMSNorm + Q64 RHT + Dual-Axis NVFP4 (ZERO h2 BF16 round-trip, ZERO amax!)
            x_sum, rstd, h2_row, sh2_row, h2_col_t, sh2_col, sh2_g_row, sh2_g_col = _exec_fused_rmsnorm_nvfp4_quant(
                x_2d, res_2d, nw, sbuf, float(eps),
                True, True, need_norm_bwd, bool(use_rht), True, bool(need_dw1), sr_col,
            )
            w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _exec_nvfp4_quant_dual_auto_sr(
                w1, empty, sbuf, 0, bool(use_rht), False, True, need_norm_bwd, sr_col, True
            )
            h_pre_pad = _nvfp4_scaled_mm(h2_row, sh2_row, sh2_g_row, w1_row.t(), sw1_row, sw1_g)
            del h2_row, sh2_row, sh2_g_row, w1_row, sw1_row
            h_pre = _narrow_rows_owned(h_pre_pad, M)

            # 2. Single-pass Fused ReLU^2 + Q64 RHT + Dual-Axis NVFP4 for w2
            a_row, sa_row, a_col_t, sa_col, sa_g = _exec_nvfp4_quant_dual_auto_sr(
                h_pre, empty, sbuf, 1, bool(use_rht), False, True, bool(need_dw2), sr_col, False
            )
            w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _exec_nvfp4_quant_dual_auto_sr(
                w2, empty, sbuf, 0, bool(use_rht), False, True, need_dh, sr_col, True
            )
            mlp_out = _narrow_2d_owned(_nvfp4_scaled_mm(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g), M, N)
            del a_row, sa_row, w2_row, sw2_row

        if need_bwd and any(ctx.needs_input_grad[:5]):
            ctx.save_for_backward(
                x_sum if need_norm_bwd else empty,
                rstd if need_norm_bwd else empty,
                nw if need_norm_bwd else empty,
                h_pre if need_dh else empty,
                h2_col_t, sh2_col, sh2_g_col,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
            )
            ctx.meta = (M, N, bool(use_rht), bool(use_bwd_sr), x_2d.dtype, res_2d.dtype, nw.dtype, w1.dtype, w2.dtype)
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
            return (None,) * 13

        (
            x_sum, rstd, nw, h_pre,
            h2_col_t, sh2_col, sh2_g,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
        ) = ctx.saved_tensors
        M, N, use_rht, use_bwd_sr, x_dtype, res_dtype, nw_dtype, w1_dtype, w2_dtype = ctx.meta

        if grad_mlp_out is None:
            # Pure residual pass-through gradient (no loss through MLP branch)
            gxs = _contig_resolved(grad_x_sum) if grad_x_sum is not None else None
            dx_in = gxs.to(dtype=x_dtype) if (need_dx and gxs is not None) else None
            dr_in = gxs.to(dtype=res_dtype) if (need_dres and gxs is not None) else None
            return (dx_in, dr_in, None, None, None) + (None,) * 8

        dy = _contig_resolved(grad_mlp_out)
        sbuf = _lab_sr_seed_buf_for_tensor(dy)
        empty = dy.new_empty((0,))

        dx_out = None
        dres_out = None
        dnw_out = None
        dw1_out = None
        dw2_out = None

        with _no_autocast():
            N_pad = _sym_pad_up(N, 64)
            dy_in = F.pad(dy, (0, N_pad - N)) if N != N_pad else dy
            dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _exec_nvfp4_quant_dual_auto_sr(
                dy_in, empty, sbuf, 0, use_rht, use_bwd_sr, need_dh, need_dw2
            )
            if need_dw2:
                dw2_mm_dt = torch.float32 if w2_dtype != torch.bfloat16 else torch.bfloat16
                dw2_raw = _nvfp4_scaled_mm(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, output_dtype=dw2_mm_dt)
                dw2_crop = _narrow_rows_owned(dw2_raw, N) if dw2_raw.shape[0] != N else dw2_raw
                dw2_out = dw2_crop.to(dtype=w2_dtype) if dw2_crop.dtype != w2_dtype else dw2_crop
            del dy_col_t, sdy_col

            if need_dh:
                da_pad = _nvfp4_scaled_mm(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                del dy_row, sdy_row
                da = _narrow_rows_owned(da_pad, M)

                dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _exec_nvfp4_quant_dual_auto_sr(
                    h_pre, da, sbuf, 2, use_rht, use_bwd_sr, need_norm_bwd, need_dw1
                )
                del da, da_pad
                if need_dw1:
                    dw1_mm_dt = torch.float32 if w1_dtype != torch.bfloat16 else torch.bfloat16
                    dw1_raw = _nvfp4_scaled_mm(dh_col_t, sdh_col, sdh_g, h2_col_t.t(), sh2_col, sh2_g, output_dtype=dw1_mm_dt)
                    dw1_out = dw1_raw.to(dtype=w1_dtype) if dw1_raw.dtype != w1_dtype else dw1_raw
                del dh_col_t, sdh_col

                if need_norm_bwd:
                    dh2_pad = _nvfp4_scaled_mm(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    del dh_row, sdh_row
                    dh2 = _narrow_rows_owned(dh2_pad, M)
                    has_gx = grad_x_sum is not None and grad_x_sum.numel() > 0
                    want_fp32 = bool(
                        (need_dx and x_dtype == torch.float32)
                        or (need_dres and res_dtype == torch.float32)
                        or (has_gx and grad_x_sum is not None and grad_x_sum.dtype == torch.float32)
                    )
                    gx_arg = _contig_resolved(grad_x_sum) if (has_gx and grad_x_sum is not None) else dh2
                    dx_sum, dnw_raw = _nvfp4_rmsnorm_bwd_v1(
                        x_sum, nw, dh2, gx_arg, rstd, has_gx, want_fp32
                    )
                    del dh2, dh2_pad
                    if need_dx:
                        dx_out = dx_sum.to(dtype=x_dtype) if dx_sum.dtype != x_dtype else dx_sum
                    if need_dres:
                        dres_out = dx_sum.to(dtype=res_dtype) if dx_sum.dtype != res_dtype else dx_sum
                    if need_dnw:
                        dnw_out = dnw_raw.to(dtype=nw_dtype) if dnw_raw.dtype != nw_dtype else dnw_raw

        return (dx_out, dres_out, dnw_out, dw1_out, dw2_out) + (None,) * 8


def fused_add_rmsnorm_nvfp4_relu2_mlp(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    eps: float = 1e-6,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Functional fused `(Add+RMSNorm) + NVFP4 ReLU^2 MLP` returning `(x_sum, mlp_out)`."""
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1, got {tuple(x.shape)}")
    if residual.shape != x.shape or residual.device != x.device:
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
        or (int(w2.shape[0]) % 16 != 0)
        or w1.device != x.device
        or w2.device != x.device
    ):
        raise ValueError(
            f"Invalid NVFP4 MLP weights w1={tuple(w1.shape)}@{w1.device}, w2={tuple(w2.shape)}@{w2.device} for D={D}@{x.device}"
        )
    req_dx = bool(x.requires_grad)
    req_dres = bool(residual.requires_grad)
    req_dnw = bool(norm_weight.requires_grad)
    req_dw1 = bool(w1.requires_grad)
    req_dw2 = bool(w2.requires_grad)
    M = x.numel() // D
    grad_en = torch.is_grad_enabled() or _in_reentrant_ckpt_pass1_lab()
    oob_fake = _has_oob_initialized_cuda_fake_m1(x, residual, norm_weight, w1, w2)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        r_src = residual.clone() if residual is x else residual
        x_2d = _contig_resolved(x.reshape(M, D))
        r_2d = _contig_resolved(r_src.reshape(M, D))
        nwc = _contig_resolved(norm_weight)
        w1c = _contig_resolved(w1)
        w2_src = w2.clone() if w2 is w1 else w2
        w2c = _contig_resolved(w2_src)
        x_sum_2d, mlp_2d = _FusedAddRMSNormNVFP4ReLU2MLPFn.apply(
            x_2d, r_2d, nwc, w1c, w2c,
            float(eps), bool(use_rht), bool(use_bwd_sr),
            bool(grad_en and req_dx),
            bool(grad_en and req_dres),
            bool(grad_en and req_dnw),
            bool(grad_en and req_dw1),
            bool(grad_en and req_dw2),
        )
        x_sum_o = x_sum_2d.view(orig_shape)
        mlp_o = mlp_2d.view(*orig_shape[:-1], w2c.shape[0])
    if oob_fake:
        x_sum_o = _finalize_oob_fake_out_m1(x_sum_o, bool(grad_en and (req_dx or req_dres)))
        mlp_o = _finalize_oob_fake_out_m1(
            mlp_o, bool(grad_en and (req_dx or req_dres or req_dnw or req_dw1 or req_dw2))
        )
    return x_sum_o, mlp_o


# =============================================================================
# 4. Drop-In Composable HybridBlock Subclass & Patcher (Zero Edits to Frozen M1-M3!)
# =============================================================================


class FusedNorm2NVFP4HybridBlock(FusedRMSNormMXFP8HybridBlock):
    """Extends M1 `FusedRMSNormMXFP8HybridBlock` to fuse `norm2.add_norm` directly into `NVFP4ReLU2MLP`.

    - On `blocks[0..6]` (where `self.mlp` is `NVFP4ReLU2MLP` and eligible): runs single-pass
      `fused_add_rmsnorm_nvfp4_relu2_mlp` with ZERO BF16 `h2` HBM traffic and fused `rmsnorm_bwd_multi`.
    - On `block 7` (`FusedReLU2MXFP8MLP`), `M < min_m`, eval, or BF16 cooldown (`set_nvfp4_enabled(False)`
      / `set_fp8_enabled(False)`): delegates cleanly to `super()._run_norm2_mlp(...)`!
    """

    def _has_custom_norm2_or_mlp(self) -> bool:
        return bool(
            _has_any_hooks(self.norm2)
            or _has_any_hooks(self.mlp)
            or ("forward" in self.norm2.__dict__)
            or ("add_norm" in self.norm2.__dict__)
            or (type(self.norm2).forward is not RMSNorm.forward)
            or (type(self.norm2).add_norm is not RMSNorm.add_norm)
            or ("forward" in self.mlp.__dict__)
            or (type(self.mlp).forward is not NVFP4ReLU2MLP.forward)
        )

    def _can_use_fused_norm2_nvfp4(self, x: torch.Tensor, M: int) -> bool:
        if not getattr(self, "fp8_active", True) or not getattr(self, "_fuse_norm2", True):
            return False
        if not x.is_cuda or self.d_model > 4096 or (self.d_model % 64 != 0):
            return False
        if not isinstance(self.mlp, NVFP4ReLU2MLP):
            return False
        if self._has_custom_norm2_or_mlp():
            return False
        return self.mlp._can_use_nvfp4(x, M)

    def _can_use_fused_norm2_mxfp8_fallback(self, x: torch.Tensor, M: int) -> bool:
        """When NVFP4 falls back to MXFP8 (e.g. `384²` with `M < nvfp4_min_m`), keep `norm2` fused!"""
        if not getattr(self, "fp8_active", True) or not getattr(self, "_fuse_norm2", True):
            return False
        if not x.is_cuda or self.d_model > 8192 or (self.d_model % 32 != 0):
            return False
        if not isinstance(self.mlp, NVFP4ReLU2MLP) or self.mlp.w3 is not None:
            return False
        if not getattr(self.mlp, "nvfp4_active", True) or not getattr(self.mlp, "fp8_active", True):
            return False
        if self._has_custom_norm2_or_mlp():
            return False
        w1, w2 = self.mlp.w1, self.mlp.w2
        return (
            isinstance(w1, FP8Linear)
            and isinstance(w2, FP8Linear)
            and w1.fp8_cfg.recipe == "mxfp8"
            and w2.fp8_cfg.recipe == "mxfp8"
            and w1.bias is None
            and w2.bias is None
            and not _has_custom_linear(w1)
            and not _has_custom_linear(w2)
            and w1._can_use_fp8(x, M)
            and w2._can_use_fp8(x, M)
        )

    def _apply_norm2_mlp_pair(
        self,
        x_res: torch.Tensor,
        mix_out: torch.Tensor,
        dp: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x_res.shape
        D = orig_shape[-1]
        M = x_res.numel() // D
        if _has_any_hooks(self.norm2) or ("forward" in self.norm2.__dict__) or (type(self.norm2).forward is not RMSNorm.forward):
            sum_dt = _resolve_add_sum_dtype_m3(x_res, mix_out, True)
            with _no_autocast():
                x_sum = (x_res.to(dtype=sum_dt) if x_res.dtype != sum_dt else x_res) + (
                    mix_out.to(dtype=sum_dt) if mix_out.dtype != sum_dt else mix_out
                )
            return x_sum, _drop_path(self.mlp(self.norm2(x_sum)), dp, self.training)
        if self._can_use_fused_norm2_nvfp4(x_res, M):
            x_sum, mlp_out = fused_add_rmsnorm_nvfp4_relu2_mlp(
                x_res,
                mix_out,
                self.norm2.weight,
                self.mlp.w1.weight,
                self.mlp.w2.weight,
                eps=float(self.norm2.eps),
                use_rht=bool(getattr(self.mlp, "nvfp4_use_rht", True)),
                use_bwd_sr=bool(getattr(self.mlp, "nvfp4_use_bwd_sr", True)),
            )
            return x_sum, _drop_path(mlp_out, dp, self.training)
        if self._can_use_fused_norm2_mxfp8_fallback(x_res, M):
            req_dx = bool(x_res.requires_grad)
            req_dr = bool(mix_out.requires_grad)
            req_dnw = bool(self.norm2.weight.requires_grad)
            req_dw1 = bool(self.mlp.w1.weight.requires_grad)
            req_dw2 = bool(self.mlp.w2.weight.requires_grad)
            grad_en = torch.is_grad_enabled() or _in_reentrant_ckpt_pass1_lab()
            oob_fake = _has_oob_initialized_cuda_fake_m1(
                x_res, mix_out, self.norm2.weight, self.mlp.w1.weight, self.mlp.w2.weight
            )
            with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
                r_src = mix_out.clone() if mix_out is x_res else mix_out
                x_2d = _contig_resolved(x_res.reshape(M, D))
                r_2d = _contig_resolved(r_src.reshape(M, D))
                nw2 = _contig_resolved(self.norm2.weight)
                w1c = _contig_resolved(self.mlp.w1.weight)
                w2_src = self.mlp.w2.weight.clone() if self.mlp.w2.weight is self.mlp.w1.weight else self.mlp.w2.weight
                w2c = _contig_resolved(w2_src)
                x_sum_2d, mlp_out_2d = _FusedAddRMSNormReLU2MLPMXFP8Fn.apply(
                    x_2d,
                    r_2d,
                    nw2,
                    w1c,
                    w2c,
                    float(self.norm2.eps),
                    bool(grad_en and req_dx),
                    bool(grad_en and req_dr),
                    bool(grad_en and req_dnw),
                    bool(grad_en and req_dw1),
                    bool(grad_en and req_dw2),
                )
                x_sum_o = x_sum_2d.view(orig_shape)
                mlp_o = mlp_out_2d.view(*orig_shape[:-1], w2c.shape[0])
            if oob_fake:
                x_sum_o = _finalize_oob_fake_out_m1(x_sum_o, bool(grad_en and (req_dx or req_dr)))
                mlp_o = _finalize_oob_fake_out_m1(
                    mlp_o, bool(grad_en and (req_dx or req_dr or req_dnw or req_dw1 or req_dw2))
                )
                return x_sum_o, mlp_o
            return x_sum_o, _drop_path(mlp_o, dp, self.training)
        return super()._apply_norm2_mlp_pair(x_res, mix_out, dp)

    def _apply_norm2_mlp(
        self,
        x_base: torch.Tensor,
        mix_delta: torch.Tensor,
        dp: float,
    ) -> torch.Tensor:
        x_sum, mlp_delta = self._apply_norm2_mlp_pair(x_base, mix_delta, dp)
        return x_sum + mlp_delta

    def _run_norm2_mlp(self, x_res: torch.Tensor, mix_out: torch.Tensor) -> torch.Tensor:
        return self._apply_norm2_mlp(x_res, mix_out, self.drop_path)


def patch_trunk_fused_nvfp4_rmsnorm(model: nn.Module, *, fuse_norm2: bool = True) -> dict[str, int]:
    """Upgrade `VOSHybridBlock` / `FusedRMSNormMXFP8HybridBlock` modules holding `NVFP4ReLU2MLP`
    to `FusedNorm2NVFP4HybridBlock` so `norm2.add_norm` fuses directly into `NVFP4` (zero `h2` HBM round-trip!).

    Automatically ensures M1 `patch_trunk_fused_rmsnorm_mxfp8` is active on the model first.
    Preserves `state_dict()`, `partition_vos_model`, `NorOKLS(2048)` / `NorMuon`, and BF16 cooldown.
    """
    patch_trunk_fused_rmsnorm_mxfp8(model, fuse_norm2=fuse_norm2)
    upgraded = 0
    skipped = 0
    for mod in _iter_unique_unwrapped_modules(model):
        if type(mod) in (FusedRMSNormMXFP8HybridBlock, FusedNorm2NVFP4HybridBlock):
            if (
                isinstance(mod.mlp, NVFP4ReLU2MLP)
                and ("forward" not in mod.__dict__)
                and ("_run_norm2_mlp" not in mod.__dict__)
            ):
                if mod.norm2.weight.is_cuda and not _is_fake_or_abstract_tensor(mod.norm2.weight) and torch.cuda.is_available():
                    _init_or_sanitize_sr_seed_buf_eager(_norm_cuda_device(mod.norm2.weight.device))
                if type(mod) is not FusedNorm2NVFP4HybridBlock:
                    mod._orig_nvfp4_blk_cls = mod.__class__  # type: ignore[attr-defined]
                    mod._patched_by_nvfp4_rmsnorm = True  # type: ignore[attr-defined]
                    mod.__class__ = FusedNorm2NVFP4HybridBlock
                upgraded += 1
            else:
                skipped += 1
    return {"upgraded": upgraded, "skipped": skipped}


def unpatch_trunk_fused_nvfp4_rmsnorm(model: nn.Module) -> int:
    """Restore ONLY `patch_trunk_fused_nvfp4_rmsnorm`-upgraded `FusedNorm2NVFP4HybridBlock` modules back to their prior class."""
    restored = 0
    for mod in _iter_unique_unwrapped_modules(model):
        if type(mod) is FusedNorm2NVFP4HybridBlock and getattr(mod, "_patched_by_nvfp4_rmsnorm", False):
            orig_cls = getattr(mod, "_orig_nvfp4_blk_cls", FusedRMSNormMXFP8HybridBlock)
            mod.__class__ = orig_cls
            for attr in ("_orig_nvfp4_blk_cls", "_patched_by_nvfp4_rmsnorm"):
                if attr in mod.__dict__:
                    del mod.__dict__[attr]
            restored += 1
    return restored


__all__ = [
    "FusedNorm2NVFP4HybridBlock",
    "fused_add_rmsnorm_nvfp4_quant",
    "fused_add_rmsnorm_nvfp4_relu2_mlp",
    "patch_trunk_fused_nvfp4_rmsnorm",
    "unpatch_trunk_fused_nvfp4_rmsnorm",
]
