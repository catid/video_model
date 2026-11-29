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

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.fp8_linear import FP8Linear, _ceil_div, _pad_up
from second_opt.vos.models import VOSHybridBlock, _drop_path

from .fused_relu2_mxfp8 import _has_module_hooks, _resolve_cuda_compute_dtype
from .fused_rmsnorm_qkv_mxfp8 import (
    FusedRMSNormMXFP8HybridBlock,
    _FusedAddRMSNormReLU2MLPMXFP8Fn,
    _rmsnorm_bwd_multi_v1,
    patch_trunk_fused_rmsnorm_mxfp8,
)
from .nvfp4_mlp import (
    NVFP4_MAX_PRODUCT,
    NVFP4ReLU2MLP,
    _is_blackwell_cuda,
    _next_sr_seed,
    _nvfp4_quant_dual_v1,
    _nvfp4_scaled_mm,
    _quantize_e2m1_rtn_pytorch,
    _to_blocked_e4m3_reference,
    get_rht16_matrix,
    get_rht64_block_diag_bf16,
)

try:
    import triton
    import triton.language as tl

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
        R, R_pad,
        num_c_atoms,            # D // 64
        num_r_atoms,            # R_pad // 64 (when NEED_COL)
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
                tl.store(x_sum_out_ptr + off, xv, mask=r_mask[:, None])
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
            wv = tl.load(w_ptr + c64).to(tl.float32)
            y_f32 = (xv * rstd[:, None]) * wv[None, :]  # [64, 64]

            if NEED_ROW:
                v_rot = tl.dot(y_f32.to(tl.bfloat16), Q64, out_dtype=tl.float32) if USE_RHT else y_f32
                v_3d = tl.reshape(v_rot, (64, 4, 16))
                blk_amax = tl.max(tl.abs(v_3d), axis=2)  # [64, 4]
                s_blk_fp8 = tl.clamp(blk_amax * inv_6s_row, 0.0, 448.0).to(tl.float8e4nv)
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
                s_blk_fp8 = tl.clamp(blk_amax * inv_6s_col, 0.0, 448.0).to(tl.float8e4nv)
                s_eff = s_blk_fp8.to(tl.float32) * s_glob_col
                inv_eff = tl.where(s_eff > 0.0, 1.0 / s_eff, 0.0)
                u = tl.reshape(v_3d * inv_eff[:, :, None], (64, 64))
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


@torch.library.custom_op("gb300_lab::fused_rmsnorm_nvfp4_quant_v1", mutates_args=())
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(x_sum, rstd, q_row, s_row, q_col_t, s_col, s_global_row, s_global_col)`."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    rc = (
        (residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual).contiguous()
        if has_residual
        else xc
    )
    wc = weight.contiguous()
    R, D = xc.shape
    if D % 64 != 0:
        raise ValueError(f"Fused RMSNorm+NVFP4 requires D % 64 == 0, got D={D}")

    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    num_c_atoms = D // 64
    num_r_atoms = R_pad // 64 if need_col else 1

    if _HAS_TRITON and xc.is_cuda and D <= 4096 and R > 0:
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
        grid = (num_r_tiles * 2,)
        _fused_rmsnorm_nvfp4_dual_kernel[grid](
            xc, rc, wc, q64_mat,
            x_sum_out if store_x_sum else xc,
            rstd_out if store_rstd else s_global_row,
            s_global_row,
            s_global_col,
            q_row_u8 if need_row else q_col_u8,
            s_row_u8.view(-1) if need_row else s_col_u8.view(-1),
            q_col_u8 if need_col else q_row_u8,
            s_col_u8.view(-1) if need_col else s_row_u8.view(-1),
            R, R_pad, num_c_atoms, num_r_atoms,
            eps=float(eps),
            D=D,
            SQRT_D_OVER_MAX=math.sqrt(float(D)) / NVFP4_MAX_PRODUCT,
            HAS_RESIDUAL=bool(has_residual),
            STORE_X_SUM=bool(store_x_sum),
            STORE_RSTD=bool(store_rstd),
            USE_RHT=bool(use_rht),
            USE_PTX=use_ptx,
            NEED_ROW=bool(need_row),
            NEED_COL=bool(need_col),
            num_warps=8,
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

    # Pure PyTorch reference fallback (CPU or D > 4096 or R == 0)
    xf = xc.float() + rc.float() if has_residual else xc.float()
    x_sum_out = xf.to(dtype=target_dtype) if store_x_sum else torch.empty((0,), device=xc.device, dtype=target_dtype)
    rstd = torch.rsqrt(xf.square().mean(dim=-1) + float(eps))
    rstd_out = rstd if store_rstd else torch.empty((0,), device=xc.device, dtype=torch.float32)
    yf = xf * rstd.unsqueeze(-1) * wc.float()
    w_amax = wc.float().abs().max()
    sqrt_d_over_max = math.sqrt(float(D)) / NVFP4_MAX_PRODUCT
    s_global_row = torch.clamp(w_amax * sqrt_d_over_max, min=1e-12).reshape(1).to(dtype=torch.float32)
    s_global_col = torch.clamp(
        w_amax * ((4.0 * sqrt_d_over_max) if use_rht else sqrt_d_over_max), min=1e-12
    ).reshape(1).to(dtype=torch.float32)
    y_pad = F.pad(yf, (0, 0, 0, R_pad - R)) if R_pad != R else yf

    if need_row:
        y_blk = y_pad.view(R_pad, D // 16, 16)
        if use_rht:
            y_blk = y_blk @ get_rht16_matrix(xc.device)
        blk_amax = y_blk.abs().max(dim=-1).values
        s_blk_fp8 = torch.clamp(blk_amax / (6.0 * s_global_row), 0.0, 448.0).to(torch.float8_e4m3fn)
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
        if use_rht:
            yt_blk = yt_blk @ get_rht16_matrix(xc.device)
        blk_amax = yt_blk.abs().max(dim=-1).values
        s_blk_fp8 = torch.clamp(blk_amax / (6.0 * s_global_col), 0.0, 448.0).to(torch.float8_e4m3fn)
        s_eff = s_blk_fp8.float() * s_global_col
        u = yt_blk * torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff)).unsqueeze(-1)
        nib = _quantize_e2m1_rtn_pytorch(u).view(D, R_pad // 2, 2)
        q_col = ((nib[..., 0] & 0x0F) | ((nib[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
        s_col = _to_blocked_e4m3_reference(s_blk_fp8)
    else:
        q_col = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
        s_col = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)

    return x_sum_out, rstd_out, q_row, s_row, q_col, s_col, s_global_row, s_global_col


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
):
    R, D = x.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    num_c_atoms = D // 64
    num_r_atoms = R_pad // 64 if need_col else 1
    x_sum = torch.empty((R, D), device=x.device, dtype=x.dtype) if store_x_sum else torch.empty((0,), device=x.device, dtype=x.dtype)
    rstd = torch.empty((R,), device=x.device, dtype=torch.float32) if store_rstd else torch.empty((0,), device=x.device, dtype=torch.float32)
    q_row = torch.empty((R_pad, D // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((D, R_pad // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    s_global_row = torch.empty((1,), device=x.device, dtype=torch.float32)
    s_global_col = torch.empty((1,), device=x.device, dtype=torch.float32)
    return x_sum, rstd, q_row, s_row, q_col, s_col, s_global_row, s_global_col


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
):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
        r_c = residual.to(dtype=dt) if (has_residual and residual.is_cuda and residual.dtype == torch.float32) else residual
        # Keep `weight` in original precision (FP32) — exact RMSNorm autocast contract!
        return _fused_rmsnorm_nvfp4_quant_v1._opoverload(
            x_c, r_c, weight, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col
        )


_fused_rmsnorm_nvfp4_quant_v1._lib.impl(
    _fused_rmsnorm_nvfp4_quant_v1._name,
    _fused_rmsnorm_nvfp4_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Public entrypoint for single-pass `(Add+)RMSNorm + Q64 RHT + Dual-Axis NVFP4` quantization.

    Returns `(x_sum, rstd, q_row, s_row, q_col_t, s_col, s_global_row, s_global_col)`.
    """
    has_res = residual is not None
    res_arg = residual if has_res else x.new_empty((0,))
    return _fused_rmsnorm_nvfp4_quant_v1(
        x, res_arg, weight, float(eps), has_res,
        bool(store_x_sum), bool(store_rstd), bool(use_rht), bool(need_row), bool(need_col),
    )


@torch.library.custom_op("gb300_lab::nvfp4_quant_dual_auto_sr_v1", mutates_args=())
def _nvfp4_quant_dual_auto_sr_v1(
    x: torch.Tensor,
    aux: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Opaque custom_op wrapper drawing `_next_sr_seed()` at runtime -> 0 Dynamo recompiles & 0 HOP side-effect breaks!"""
    seed = _next_sr_seed() if use_sr else 0
    return _nvfp4_quant_dual_v1(x, aux, act_mode, use_rht, use_sr, seed, need_row, need_col)


@_nvfp4_quant_dual_auto_sr_v1.register_fake
def _(
    x: torch.Tensor,
    aux: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
):
    return _nvfp4_quant_dual_v1(x, aux, act_mode, use_rht, use_sr, 0, need_row, need_col)


def _nvfp4_quant_dual_auto_sr_autocast_cuda(
    _keyset,
    x: torch.Tensor,
    aux: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
        a_c = aux.to(dtype=dt) if (aux.numel() > 0 and aux.is_cuda and aux.dtype == torch.float32) else aux
        return _nvfp4_quant_dual_auto_sr_v1._opoverload(x_c, a_c, act_mode, use_rht, use_sr, need_row, need_col)


_nvfp4_quant_dual_auto_sr_v1._lib.impl(
    _nvfp4_quant_dual_auto_sr_v1._name,
    _nvfp4_quant_dual_auto_sr_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


# =============================================================================
# 3. Autograd Function: Fused (Add + RMSNorm) + NVFP4 ReLU^2 MLP (Zero h2 Round-Trip!)
# =============================================================================


class _FusedAddRMSNormNVFP4ReLU2MLPFn(torch.autograd.Function):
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
        need_norm_bwd = bool(need_dx or need_dres or need_dnw)
        need_dh = bool(need_norm_bwd or need_dw1)
        need_bwd = bool(need_dh or need_dw2)
        empty = x_2d.new_empty((0,))

        with torch.amp.autocast("cuda", enabled=False):
            # 1. Single-pass Fused Add+RMSNorm + Q64 RHT + Dual-Axis NVFP4 (ZERO h2 BF16 round-trip, ZERO amax!)
            x_sum, rstd, h2_row, sh2_row, h2_col_t, sh2_col, sh2_g_row, sh2_g_col = _fused_rmsnorm_nvfp4_quant_v1(
                x_2d, res_2d, nw, float(eps),
                True, True, need_norm_bwd, bool(use_rht), True, bool(need_dw1),
            )
            w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_quant_dual_v1(
                w1, empty, 0, bool(use_rht), False, 0, True, need_norm_bwd
            )
            h_pre_pad = _nvfp4_scaled_mm(h2_row, sh2_row, sh2_g_row, w1_row.t(), sw1_row, sw1_g)
            del h2_row, sh2_row, sh2_g_row, w1_row, sw1_row
            h_pre = h_pre_pad.narrow(0, 0, M) if h_pre_pad.shape[0] != M else h_pre_pad

            # 2. Single-pass Fused ReLU^2 + Q64 RHT + Dual-Axis NVFP4 for w2
            a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_quant_dual_v1(
                h_pre, empty, 1, bool(use_rht), False, 0, True, bool(need_dw2)
            )
            w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_quant_dual_v1(
                w2, empty, 0, bool(use_rht), False, 0, True, need_dh
            )
            mlp_out = _nvfp4_scaled_mm(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g)
            del a_row, sa_row, w2_row, sw2_row
            if mlp_out.shape[0] != M:
                mlp_out = mlp_out.narrow(0, 0, M)

        if need_bwd:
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
            ctx.meta = (M, bool(use_rht), bool(use_bwd_sr), x_2d.dtype, res_2d.dtype, nw.dtype, w1.dtype, w2.dtype)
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
        M, use_rht, use_bwd_sr, x_dtype, res_dtype, nw_dtype, w1_dtype, w2_dtype = ctx.meta

        if grad_mlp_out is None:
            # Pure residual pass-through gradient (no loss through MLP branch)
            dx_in = grad_x_sum.to(dtype=x_dtype) if (need_dx and grad_x_sum is not None) else None
            dr_in = grad_x_sum.to(dtype=res_dtype) if (need_dres and grad_x_sum is not None) else None
            dnw = torch.zeros_like(nw, dtype=nw_dtype) if need_dnw else None
            return (dx_in, dr_in, dnw, None, None) + (None,) * 8

        dy = grad_mlp_out.contiguous()
        empty = dy.new_empty((0,))

        dx_out = None
        dres_out = None
        dnw_out = None
        dw1_out = None
        dw2_out = None

        with torch.amp.autocast("cuda", enabled=False):
            dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_quant_dual_auto_sr_v1(
                dy, empty, 0, use_rht, use_bwd_sr, need_dh, need_dw2
            )
            if need_dw2:
                dw2_bf16 = _nvfp4_scaled_mm(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g)
                dw2_out = dw2_bf16.to(dtype=w2_dtype) if dw2_bf16.dtype != w2_dtype else dw2_bf16
            del dy_col_t, sdy_col

            if need_dh:
                da_pad = _nvfp4_scaled_mm(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                del dy_row, sdy_row
                da = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad

                dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_quant_dual_auto_sr_v1(
                    h_pre, da, 2, use_rht, use_bwd_sr, need_norm_bwd, need_dw1
                )
                del da, da_pad
                if need_dw1:
                    dw1_bf16 = _nvfp4_scaled_mm(dh_col_t, sdh_col, sdh_g, h2_col_t.t(), sh2_col, sh2_g)
                    dw1_out = dw1_bf16.to(dtype=w1_dtype) if dw1_bf16.dtype != w1_dtype else dw1_bf16
                del dh_col_t, sdh_col

                if need_norm_bwd:
                    dh2_pad = _nvfp4_scaled_mm(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    del dh_row, sdh_row
                    dh2 = dh2_pad.narrow(0, 0, M) if dh2_pad.shape[0] != M else dh2_pad
                    has_gx = grad_x_sum is not None
                    gx_arg = (
                        (grad_x_sum.to(dtype=dh2.dtype) if grad_x_sum.dtype != dh2.dtype else grad_x_sum).contiguous()
                        if has_gx
                        else dh2
                    )
                    # Single-launch zero-atomic fused RMSNorm bwd + residual gradient add!
                    dx_sum, dnw_raw = _rmsnorm_bwd_multi_v1(
                        x_sum, nw, dh2, dh2, dh2, dh2, gx_arg, rstd,
                        False, False, False, has_gx,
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
    orig_shape = x.shape
    D = orig_shape[-1]
    M = x.numel() // D
    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
    r_in = residual.to(dtype=x_in.dtype) if residual.dtype != x_in.dtype else residual
    x_2d = x_in.reshape(M, D).contiguous()
    r_2d = r_in.reshape(M, D).contiguous()
    nwc = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    w1c = w1 if w1.is_contiguous() else w1.contiguous()
    w2c = w2 if w2.is_contiguous() else w2.contiguous()
    grad_en = torch.is_grad_enabled()
    x_sum_2d, mlp_2d = _FusedAddRMSNormNVFP4ReLU2MLPFn.apply(
        x_2d, r_2d, nwc, w1c, w2c,
        float(eps), bool(use_rht), bool(use_bwd_sr),
        bool(grad_en and x_2d.requires_grad),
        bool(grad_en and r_2d.requires_grad),
        bool(grad_en and nwc.requires_grad),
        bool(grad_en and w1c.requires_grad),
        bool(grad_en and w2c.requires_grad),
    )
    return x_sum_2d.view(orig_shape), mlp_2d.view(*orig_shape[:-1], w2c.shape[0])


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

    def _can_use_fused_norm2_nvfp4(self, x: torch.Tensor, M: int) -> bool:
        if not getattr(self, "fp8_active", True) or not getattr(self, "_fuse_norm2", True):
            return False
        if not x.is_cuda or self.d_model > 4096 or (self.d_model % 64 != 0):
            return False
        if not isinstance(self.mlp, NVFP4ReLU2MLP):
            return False
        if _has_module_hooks(self.norm2) or _has_module_hooks(self.mlp):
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
        if _has_module_hooks(self.norm2) or _has_module_hooks(self.mlp):
            return False
        w1, w2 = self.mlp.w1, self.mlp.w2
        return (
            isinstance(w1, FP8Linear)
            and isinstance(w2, FP8Linear)
            and w1.fp8_cfg.recipe == "mxfp8"
            and w2.fp8_cfg.recipe == "mxfp8"
            and w1.bias is None
            and w2.bias is None
            and not _has_module_hooks(w1)
            and not _has_module_hooks(w2)
            and w1._can_use_fp8(x, M)
            and w2._can_use_fp8(x, M)
        )

    def _run_norm2_mlp(self, x_res: torch.Tensor, mix_out: torch.Tensor) -> torch.Tensor:
        dp = self.drop_path
        orig_shape = x_res.shape
        D = orig_shape[-1]
        M = x_res.numel() // D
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
            return x_sum + _drop_path(mlp_out, dp, self.training)
        if self._can_use_fused_norm2_mxfp8_fallback(x_res, M):
            target_dtype = _resolve_cuda_compute_dtype(x_res)
            x_in = x_res.to(dtype=target_dtype) if (x_res.is_cuda and x_res.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x_res
            r_in = mix_out.to(dtype=x_in.dtype) if mix_out.dtype != x_in.dtype else mix_out
            x_2d = x_in.reshape(M, D).contiguous()
            r_2d = r_in.reshape(M, D).contiguous()
            nw2 = self.norm2.weight if self.norm2.weight.is_contiguous() else self.norm2.weight.contiguous()
            w1c = self.mlp.w1.weight if self.mlp.w1.weight.is_contiguous() else self.mlp.w1.weight.contiguous()
            w2c = self.mlp.w2.weight if self.mlp.w2.weight.is_contiguous() else self.mlp.w2.weight.contiguous()
            grad_en = torch.is_grad_enabled()
            x_sum_2d, mlp_out_2d = _FusedAddRMSNormReLU2MLPMXFP8Fn.apply(
                x_2d,
                r_2d,
                nw2,
                w1c,
                w2c,
                float(self.norm2.eps),
                bool(grad_en and x_2d.requires_grad),
                bool(grad_en and r_2d.requires_grad),
                bool(grad_en and nw2.requires_grad),
                bool(grad_en and w1c.requires_grad),
                bool(grad_en and w2c.requires_grad),
            )
            return x_sum_2d.view(orig_shape) + _drop_path(mlp_out_2d.view(orig_shape), dp, self.training)
        return super()._run_norm2_mlp(x_res, mix_out)


def patch_trunk_fused_nvfp4_rmsnorm(model: nn.Module, *, fuse_norm2: bool = True) -> dict[str, int]:
    """Upgrade `VOSHybridBlock` / `FusedRMSNormMXFP8HybridBlock` modules holding `NVFP4ReLU2MLP`
    to `FusedNorm2NVFP4HybridBlock` so `norm2.add_norm` fuses directly into `NVFP4` (zero `h2` HBM round-trip!).

    Automatically ensures M1 `patch_trunk_fused_rmsnorm_mxfp8` is active on the model first.
    Preserves `state_dict()`, `partition_vos_model`, `NorOKLS(2048)` / `NorMuon`, and BF16 cooldown.
    """
    patch_trunk_fused_rmsnorm_mxfp8(model, fuse_norm2=fuse_norm2)
    upgraded = 0
    skipped = 0
    for mod in model.modules():
        if isinstance(mod, FusedRMSNormMXFP8HybridBlock):
            if isinstance(mod.mlp, NVFP4ReLU2MLP):
                if not isinstance(mod, FusedNorm2NVFP4HybridBlock):
                    mod._orig_nvfp4_blk_cls = mod.__class__  # type: ignore[attr-defined]
                    mod.__class__ = FusedNorm2NVFP4HybridBlock
                upgraded += 1
            else:
                skipped += 1
    return {"upgraded": upgraded, "skipped": skipped}


def unpatch_trunk_fused_nvfp4_rmsnorm(model: nn.Module) -> int:
    """Restore `FusedNorm2NVFP4HybridBlock` modules back to their prior class (`FusedRMSNormMXFP8HybridBlock`)."""
    restored = 0
    for mod in model.modules():
        if isinstance(mod, FusedNorm2NVFP4HybridBlock):
            orig_cls = getattr(mod, "_orig_nvfp4_blk_cls", FusedRMSNormMXFP8HybridBlock)
            mod.__class__ = orig_cls
            if hasattr(mod, "_orig_nvfp4_blk_cls"):
                delattr(mod, "_orig_nvfp4_blk_cls")
            restored += 1
    return restored


__all__ = [
    "FusedNorm2NVFP4HybridBlock",
    "fused_add_rmsnorm_nvfp4_quant",
    "fused_add_rmsnorm_nvfp4_relu2_mlp",
    "patch_trunk_fused_nvfp4_rmsnorm",
    "unpatch_trunk_fused_nvfp4_rmsnorm",
]
