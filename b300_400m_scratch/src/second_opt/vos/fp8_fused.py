"""Blackwell (`sm_103`) Fused MXFP8 Trunk Kernels (`P0-K2` ReLU² + `P0-K3` (Add+)RMSNorm + Shared QKV).

Pure Triton 3.9 kernels and differentiable autograd primitives eliminating:
  - BF16 ReLU² intermediate activation & backward `dh_pre` HBM round-trips (`P0-K2`, `-16.12 GB/step`),
  - 3x duplicate QKV MXFP8 quantizations, BF16 `h1`/`h2` HBM round-trips, and multi-way RMSNorm
    backward `dx` accumulations (`P0-K3`, `-12.90 GB/step`, `-1.02 GiB` VRAM).

Design invariants:
  - Preserves separate `wq`, `wk`, `wv`, `wo`, `w1`, `w2` `FP8Linear(nn.Linear)` modules and
    exact `nn.Parameter` identities (`state_dict()`, `partition_vos_model()`, `NorOKLS`,
    `NorMuon`, `K-FAC` hooks, and `PowerModelEMA` remain 100% untouched).
  - Single source of truth for `90%` BF16 cooldown & `min_in_features`: all dispatch guards
    delegate directly to `FP8Linear._can_use_fp8(x, M)` (zero redundant `fp8_active` flags,
    zero `nn.Module.__class__` monkey-patching, zero duplicated mixer internals!).
  - Pure Triton 3.9 fixed tiles (<= 32 KB live working set, SMEM << 99 KB; zero QuACK/CuTeDSL).
  - Public PyTorch 2.15 `@torch.library.custom_op` under `second_opt::` namespace with explicit
    CUDA autocast dtype resolution and non-aliasing `register_fake` metadata (no private `_lib.impl`
    or `_ExcludeDispatchKeyGuard` hacks).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.fp8_linear import (
    FP8_E4M3_MAX,
    FP8Linear,
    _ceil_div,
    _pad_up,
    _quantize_mxfp8_axis_pytorch,
    quantize_mxfp8_swizzled,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _resolve_cuda_compute_dtype(x: torch.Tensor) -> torch.dtype:
    """Resolve active CUDA autocast dtype so FP32 inputs under BF16/FP16 autocast never stall in FP32."""
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def has_module_hooks(mod: nn.Module) -> bool:
    """Return True if any forward/backward hook (e.g. K-FAC) is attached to `mod`."""
    return bool(
        getattr(mod, "_forward_pre_hooks", None)
        or getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_backward_hooks", None)
        or getattr(mod, "_backward_pre_hooks", None)
    )


# =============================================================================
# Triton 3.9 Kernels:
#   1. _mxfp8_relu2_fwd_quant_kernel     (P0-K2 fwd: ReLU^2 + dual-axis MXFP8)
#   2. _mxfp8_relu2_bwd_quant_kernel     (P0-K2 bwd: da * 2*ReLU(h) + dual-axis MXFP8)
#   3. _fused_rmsnorm_mxfp8_quant_kernel (P0-K3 fwd: (Add+)RMSNorm + dual-axis MXFP8)
#   4. _rmsnorm_bwd_multi_kernel         (P0-K3 bwd: 1..4-way dy + optional residual dsum)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _mxfp8_relu2_fwd_quant_kernel(
        h_ptr,                  # [R, C] bf16/fp32 contiguous (C % 32 == 0)
        q_row_ptr,              # [R_pad, C] float8_e4m3fn contiguous
        s_row_u8_ptr,           # flat uint8 view of [pad128(R_pad), pad4(C // 32)] e8m0
        q_col_t_ptr,            # [C, R_pad] float8_e4m3fn contiguous (unused if not DUAL_AXIS)
        s_col_u8_ptr,           # flat uint8 view of [pad128(C), pad4(R_pad // 32)] e8m0
        R,
        R_pad,
        C,
        num_r_tiles,            # cdiv(R_pad, 128)
        num_c_tiles,            # cdiv(C, 128) == cdiv(C // 32, 4)
        FP8_MAX: tl.constexpr,
        DUAL_AXIS: tl.constexpr,
    ):
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)
        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nr64 = tl.full((), num_r_tiles, tl.int64)
        nc64 = tl.full((), num_c_tiles, tl.int64)

        r_offs = tile_r * 128 + tl.arange(0, 128).to(tl.int64)
        c_offs = tile_c * 128 + tl.arange(0, 128).to(tl.int64)
        r_mask = r_offs < R64
        r_out_mask = r_offs < R_pad64
        c_mask = c_offs < C64

        outer = tl.arange(0, 128).to(tl.int64)
        swiz_base = (outer % 32) * 16 + (outer // 32) * 4
        row_tile_base = (tile_r * nc64 + tile_c) * 512

        # Pass 1: Row-wise 1x32 MXFP8 over 4 vertical 128x32 strips (16 KB FP32 working set)
        for s_idx in tl.static_range(4):
            cs = tile_c * 128 + s_idx * 32 + tl.arange(0, 32).to(tl.int64)
            cm = cs < C64
            m_in = r_mask[:, None] & cm[None, :]
            m_out = r_out_mask[:, None] & cm[None, :]
            h_s = tl.load(h_ptr + r_offs[:, None] * C64 + cs[None, :], mask=m_in, other=0.0).to(tl.float32)
            r_s = tl.maximum(h_s, 0.0)
            a_s = r_s * r_s
            row_amax = tl.max(a_s, axis=1)  # [128]
            r_i32 = tl.cast(row_amax / FP8_MAX, tl.int32, bitcast=True)
            r_exp = (r_i32 >> 23) & 0xFF
            r_frac = (r_i32 & 0x7FFFFF) != 0
            s_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
            s_f32 = tl.cast(tl.maximum(s_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_s = tl.clamp(a_s / s_f32[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            tl.store(q_row_ptr + r_offs[:, None] * C64 + cs[None, :], q_s, mask=m_out)
            tl.store(s_row_u8_ptr + row_tile_base + swiz_base + s_idx, s_u8)

        # Pass 2: Col-wise 32x1 MXFP8 + transpose + SWIZZLE_32_4_4 (L1-resident re-read)
        if DUAL_AXIS:
            col_tile_base = (tile_c * nr64 + tile_r) * 512
            for s_idx in tl.static_range(4):
                rs = tile_r * 128 + s_idx * 32 + tl.arange(0, 32).to(tl.int64)
                rm_in = rs < R64
                rm_out = rs < R_pad64
                m_in = rm_in[:, None] & c_mask[None, :]
                h_s = tl.load(h_ptr + rs[:, None] * C64 + c_offs[None, :], mask=m_in, other=0.0).to(tl.float32)
                r_s = tl.maximum(h_s, 0.0)
                a_s = r_s * r_s
                col_amax = tl.max(a_s, axis=0)  # [128]
                c_i32 = tl.cast(col_amax / FP8_MAX, tl.int32, bitcast=True)
                c_exp = (c_i32 >> 23) & 0xFF
                c_frac = (c_i32 & 0x7FFFFF) != 0
                s_u8 = tl.minimum(c_exp + tl.where(c_frac, 1, 0), 254).to(tl.uint8)
                s_f32 = tl.cast(tl.maximum(s_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
                q_s = tl.clamp(a_s / s_f32[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                qt_s = tl.trans(q_s)  # [128, 32]
                tl.store(
                    q_col_t_ptr + c_offs[:, None] * R_pad64 + rs[None, :],
                    qt_s,
                    mask=c_mask[:, None] & rm_out[None, :],
                )
                tl.store(s_col_u8_ptr + col_tile_base + swiz_base + s_idx, s_u8)

    @triton.jit
    def _mxfp8_relu2_bwd_quant_kernel(
        h_ptr,                  # [R, C] bf16/fp32 contiguous
        da_ptr,                 # [R, C] bf16/fp32 contiguous
        q_row_ptr,              # [R_pad, C] float8_e4m3fn contiguous
        s_row_u8_ptr,           # flat uint8 view of [pad128(R_pad), pad4(C // 32)] e8m0
        q_col_t_ptr,            # [C, R_pad] float8_e4m3fn contiguous (unused if not DUAL_AXIS)
        s_col_u8_ptr,           # flat uint8 view of [pad128(C), pad4(R_pad // 32)] e8m0
        R,
        R_pad,
        C,
        num_r_tiles,            # cdiv(R_pad, 128)
        num_c_tiles,            # cdiv(C, 128) == cdiv(C // 32, 4)
        FP8_MAX: tl.constexpr,
        DUAL_AXIS: tl.constexpr,
    ):
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)
        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nr64 = tl.full((), num_r_tiles, tl.int64)
        nc64 = tl.full((), num_c_tiles, tl.int64)

        r_offs = tile_r * 128 + tl.arange(0, 128).to(tl.int64)
        c_offs = tile_c * 128 + tl.arange(0, 128).to(tl.int64)
        r_mask = r_offs < R64
        r_out_mask = r_offs < R_pad64
        c_mask = c_offs < C64

        outer = tl.arange(0, 128).to(tl.int64)
        swiz_base = (outer % 32) * 16 + (outer // 32) * 4
        row_tile_base = (tile_r * nc64 + tile_c) * 512

        # Pass 1: Row-wise 1x32 MXFP8 of dh = where(h > 0, da * (2 * h), 0)
        for s_idx in tl.static_range(4):
            cs = tile_c * 128 + s_idx * 32 + tl.arange(0, 32).to(tl.int64)
            cm = cs < C64
            m_in = r_mask[:, None] & cm[None, :]
            m_out = r_out_mask[:, None] & cm[None, :]
            off = r_offs[:, None] * C64 + cs[None, :]
            h_s = tl.load(h_ptr + off, mask=m_in, other=0.0).to(tl.float32)
            da_s = tl.load(da_ptr + off, mask=m_in, other=0.0).to(tl.float32)
            dh_s = tl.where(h_s > 0.0, da_s * (2.0 * h_s), 0.0)
            row_amax = tl.max(tl.abs(dh_s), axis=1)  # [128]
            r_i32 = tl.cast(row_amax / FP8_MAX, tl.int32, bitcast=True)
            r_exp = (r_i32 >> 23) & 0xFF
            r_frac = (r_i32 & 0x7FFFFF) != 0
            s_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
            s_f32 = tl.cast(tl.maximum(s_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_s = tl.clamp(dh_s / s_f32[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            tl.store(q_row_ptr + off, q_s, mask=m_out)
            tl.store(s_row_u8_ptr + row_tile_base + swiz_base + s_idx, s_u8)

        # Pass 2: Col-wise 32x1 MXFP8 + transpose + SWIZZLE_32_4_4 (L1-resident re-read)
        if DUAL_AXIS:
            col_tile_base = (tile_c * nr64 + tile_r) * 512
            for s_idx in tl.static_range(4):
                rs = tile_r * 128 + s_idx * 32 + tl.arange(0, 32).to(tl.int64)
                rm_in = rs < R64
                rm_out = rs < R_pad64
                m_in = rm_in[:, None] & c_mask[None, :]
                off = rs[:, None] * C64 + c_offs[None, :]
                h_s = tl.load(h_ptr + off, mask=m_in, other=0.0).to(tl.float32)
                da_s = tl.load(da_ptr + off, mask=m_in, other=0.0).to(tl.float32)
                dh_s = tl.where(h_s > 0.0, da_s * (2.0 * h_s), 0.0)
                col_amax = tl.max(tl.abs(dh_s), axis=0)  # [128]
                c_i32 = tl.cast(col_amax / FP8_MAX, tl.int32, bitcast=True)
                c_exp = (c_i32 >> 23) & 0xFF
                c_frac = (c_i32 & 0x7FFFFF) != 0
                s_u8 = tl.minimum(c_exp + tl.where(c_frac, 1, 0), 254).to(tl.uint8)
                s_f32 = tl.cast(tl.maximum(s_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
                q_s = tl.clamp(dh_s / s_f32[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                qt_s = tl.trans(q_s)  # [128, 32]
                tl.store(
                    q_col_t_ptr + c_offs[:, None] * R_pad64 + rs[None, :],
                    qt_s,
                    mask=c_mask[:, None] & rm_out[None, :],
                )
                tl.store(s_col_u8_ptr + col_tile_base + swiz_base + s_idx, s_u8)

    @triton.jit
    def _fused_rmsnorm_mxfp8_quant_kernel(
        x_ptr,                  # [R, D] bf16/fp32 contiguous (D % 32 == 0)
        res_ptr,                # [R, D] bf16/fp32 contiguous (unused if not ADD_RESIDUAL)
        w_ptr,                  # [D] fp32/bf16 contiguous
        x_sum_ptr,              # [R, D] output sum (unused if not ADD_RESIDUAL)
        y_ptr,                  # [R, D] output normed tensor (unused if not WRITE_Y)
        rstd_ptr,               # [R] fp32 contiguous
        q_row_ptr,              # [R_pad, D] float8_e4m3fn contiguous
        s_row_u8_ptr,           # flat uint8 view of [num_r_tiles*128, num_c_tiles*4] e8m0
        q_col_t_ptr,            # [D, R_pad] float8_e4m3fn contiguous (unused if not DUAL_AXIS)
        s_col_u8_ptr,           # flat uint8 view of [num_c_tiles*128, num_r_tiles*4] e8m0
        R,
        R_pad,
        D,
        num_r_tiles,            # cdiv(R_pad, 128)
        num_c_tiles,            # cdiv(D, 128)
        eps: tl.constexpr,
        FP8_MAX: tl.constexpr,
        ADD_RESIDUAL: tl.constexpr,
        WRITE_Y: tl.constexpr,
        DUAL_AXIS: tl.constexpr,
    ):
        pid_r32 = tl.program_id(0).to(tl.int64)
        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        D64 = tl.full((), D, tl.int64)
        nr64 = tl.full((), num_r_tiles, tl.int64)
        nc64 = tl.full((), num_c_tiles, tl.int64)

        tile_r = pid_r32 // 4
        r_sub = pid_r32 % 4
        r_local = tl.arange(0, 32).to(tl.int64)
        c_sub = tl.arange(0, 4).to(tl.int64)
        outer_c = tl.arange(0, 128).to(tl.int64)
        col_swiz_base = (outer_c % 32) * 16 + (outer_c // 32) * 4

        # Zero-pad trailing 32-row scale stripes in final 128-row tile so SWIZZLE_32_4_4
        # has 0 uninitialized bytes when R_pad % 128 != 0 (e.g. M=32800 -> R_pad%128=32).
        if pid_r32 * 32 >= R_pad64:
            z_row = tl.zeros((32, 4), dtype=tl.uint8)
            z_col = tl.zeros((128,), dtype=tl.uint8)
            for tile_c in range(0, num_c_tiles):
                tc64 = tl.full((), 1, tl.int64) * tile_c
                row_tile_base = (tile_r * nc64 + tc64) * 512
                tl.store(
                    s_row_u8_ptr + row_tile_base + r_local[:, None] * 16 + r_sub * 4 + c_sub[None, :],
                    z_row,
                )
                if DUAL_AXIS:
                    col_tile_base = (tc64 * nr64 + tile_r) * 512
                    tl.store(s_col_u8_ptr + col_tile_base + col_swiz_base + r_sub, z_col)
        else:
            r_offs = pid_r32 * 32 + r_local
            r_mask = r_offs < R64
            r_out_mask = r_offs < R_pad64

            # Sub-pass 1: Mean-square reduction across D (16 KB FP32 tile)
            sq_acc = tl.zeros((32,), dtype=tl.float32)
            for tile_c in range(0, num_c_tiles):
                tc64 = tl.full((), 1, tl.int64) * tile_c
                c_offs = tc64 * 128 + outer_c
                c_mask = c_offs < D64
                m_in = r_mask[:, None] & c_mask[None, :]
                off = r_offs[:, None] * D64 + c_offs[None, :]
                x_val = tl.load(x_ptr + off, mask=m_in, other=0.0).to(tl.float32)
                if ADD_RESIDUAL:
                    res_val = tl.load(res_ptr + off, mask=m_in, other=0.0).to(tl.float32)
                    s_out = (x_val + res_val).to(x_sum_ptr.dtype.element_ty)
                    tl.store(x_sum_ptr + off, s_out, mask=m_in)
                    s_val = s_out.to(tl.float32)
                else:
                    s_val = x_val
                sq_acc += tl.sum(s_val * s_val, axis=1)

            rstd = tl.math.rsqrt(sq_acc / D + eps)
            tl.store(rstd_ptr + r_offs, rstd, mask=r_mask)

            # Sub-pass 2: Normalize + Dual-Axis SWIZZLE_32_4_4 MXFP8 Quant
            for tile_c in range(0, num_c_tiles):
                tc64 = tl.full((), 1, tl.int64) * tile_c
                c_offs = tc64 * 128 + outer_c
                c_mask = c_offs < D64
                m_in = r_mask[:, None] & c_mask[None, :]
                m_out = r_out_mask[:, None] & c_mask[None, :]
                off = r_offs[:, None] * D64 + c_offs[None, :]
                if ADD_RESIDUAL:
                    s_val = tl.load(x_sum_ptr + off, mask=m_in, other=0.0).to(tl.float32)
                else:
                    s_val = tl.load(x_ptr + off, mask=m_in, other=0.0).to(tl.float32)
                w_val = tl.load(w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                y = s_val * rstd[:, None] * w_val[None, :]  # [32, 128] FP32

                if WRITE_Y:
                    tl.store(y_ptr + off, y, mask=m_in)

                y_3d = tl.reshape(y, (32, 4, 32))
                row_amax = tl.max(tl.abs(y_3d), axis=2)  # [32, 4]
                r_i32 = tl.cast(row_amax / FP8_MAX, tl.int32, bitcast=True)
                r_exp = (r_i32 >> 23) & 0xFF
                r_frac = (r_i32 & 0x7FFFFF) != 0
                s_row_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
                s_row_f32 = tl.cast(tl.maximum(s_row_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
                q_row = tl.reshape(
                    tl.clamp(y_3d / s_row_f32[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv),
                    (32, 128),
                )
                tl.store(q_row_ptr + off, q_row, mask=m_out)
                row_tile_base = (tile_r * nc64 + tc64) * 512
                tl.store(
                    s_row_u8_ptr + row_tile_base + r_local[:, None] * 16 + r_sub * 4 + c_sub[None, :],
                    s_row_u8,
                )

                if DUAL_AXIS:
                    col_amax = tl.max(tl.abs(y), axis=0)  # [128]
                    c_i32 = tl.cast(col_amax / FP8_MAX, tl.int32, bitcast=True)
                    c_exp = (c_i32 >> 23) & 0xFF
                    c_frac = (c_i32 & 0x7FFFFF) != 0
                    s_col_u8 = tl.minimum(c_exp + tl.where(c_frac, 1, 0), 254).to(tl.uint8)
                    s_col_f32 = tl.cast(tl.maximum(s_col_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
                    q_col = tl.clamp(y / s_col_f32[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    qt = tl.trans(q_col)  # [128, 32]
                    tl.store(
                        q_col_t_ptr + c_offs[:, None] * R_pad64 + r_offs[None, :],
                        qt,
                        mask=c_mask[:, None] & r_out_mask[None, :],
                    )
                    col_tile_base = (tc64 * nr64 + tile_r) * 512
                    tl.store(s_col_u8_ptr + col_tile_base + col_swiz_base + r_sub, s_col_u8)

    @triton.jit
    def _rmsnorm_bwd_multi_kernel(
        x_ptr,                  # [N, D]
        w_ptr,                  # [D]
        dy1_ptr,                # [N, D]
        dy2_ptr,                # [N, D] (unused if not HAS_DY2)
        dy3_ptr,                # [N, D] (unused if not HAS_DY3)
        dy4_ptr,                # [N, D] (unused if not HAS_DY4)
        dsum_ptr,               # [N, D] (unused if not HAS_DSUM)
        rstd_ptr,               # [N] fp32
        dx_ptr,                 # [N, D]
        dw_part_ptr,            # [n_progs, D] fp32
        N,
        D: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_DY2: tl.constexpr,
        HAS_DY3: tl.constexpr,
        HAS_DY4: tl.constexpr,
        HAS_DSUM: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = cols < D
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        start_row = pid * ROWS_PER_PROG
        end_row = tl.minimum(start_row + ROWS_PER_PROG, N64)
        row = start_row
        while row < end_row:
            off = row * D + cols
            x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy1_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if HAS_DY2:
                dy = dy + tl.load(dy2_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if HAS_DY3:
                dy = dy + tl.load(dy3_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if HAS_DY4:
                dy = dy + tl.load(dy4_ptr + off, mask=mask, other=0.0).to(tl.float32)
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
    def _asym_kv_pool_mxfp8_quant_kernel(
        x_ptr,                  # [B*L, D] bf16/fp32 contiguous (D % 32 == 0)
        rstd_ptr,               # [B*L] fp32 contiguous
        w_ptr,                  # [D] fp32/bf16 contiguous
        q_row_ptr,              # [M_kv_pad, D] float8_e4m3fn contiguous
        s_row_u8_ptr,           # flat uint8 view of [num_r_tiles*128, num_c_tiles*4] e8m0
        q_col_t_ptr,            # [D, M_kv_pad] float8_e4m3fn contiguous (unused if not DUAL_AXIS)
        s_col_u8_ptr,           # flat uint8 view of [num_c_tiles*128, num_r_tiles*4] e8m0
        M_kv,
        M_kv_pad,
        D,
        L,
        L_kv,
        R_pre,
        H,
        W,
        H_k,
        W_k,
        num_r_tiles,            # cdiv(M_kv_pad, 128)
        num_c_tiles,            # cdiv(D, 128)
        STRIDE: tl.constexpr,
        FP8_MAX: tl.constexpr,
        DUAL_AXIS: tl.constexpr,
    ):
        """Fused RMSNorm-reuse + AsymKV 2D avg-pool (t>0) + Dual-Axis SWIZZLE_32_4_4 MXFP8 quant."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)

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
        nr64 = tl.full((), num_r_tiles, tl.int64)
        nc64 = tl.full((), num_c_tiles, tl.int64)

        tile_r = pid_r32 // 4
        r_sub = pid_r32 % 4
        r_local = tl.arange(0, 32).to(tl.int64)
        c_sub = tl.arange(0, 4).to(tl.int64)
        outer_c = tl.arange(0, 128).to(tl.int64)
        col_swiz_base = (outer_c % 32) * 16 + (outer_c // 32) * 4

        if pid_r32 * 32 >= Mkvp64:
            z_row = tl.zeros((32, 4), dtype=tl.uint8)
            row_tile_base = (tile_r * nc64 + tile_c) * 512
            tl.store(
                s_row_u8_ptr + row_tile_base + r_local[:, None] * 16 + r_sub * 4 + c_sub[None, :],
                z_row,
            )
            if DUAL_AXIS:
                z_col = tl.zeros((128,), dtype=tl.uint8)
                col_tile_base = (tile_c * nr64 + tile_r) * 512
                tl.store(s_col_u8_ptr + col_tile_base + col_swiz_base + r_sub, z_col)
        else:
            r_offs = pid_r32 * 32 + r_local
            c_offs = tile_c * 128 + outer_c
            r_mask = r_offs < Mkv64
            r_out_mask = r_offs < Mkvp64
            c_mask = c_offs < D64
            m_out = r_out_mask[:, None] & c_mask[None, :]

            w_val = tl.load(w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)

            b = r_offs // Lkv64
            pos = r_offs % Lkv64
            is_full = r_mask & (pos < FULL_CUT64)
            is_pool = r_mask & (pos >= FULL_CUT64)

            acc = tl.zeros((32, 128), dtype=tl.float32)
            cnt = tl.full((32,), 1.0, dtype=tl.float32)

            # Full-res rows (prefix + frame t=0)
            src_full = b * L64 + tl.minimum(pos, L64 - 1)
            m_f = is_full[:, None] & c_mask[None, :]
            xf = tl.load(x_ptr + src_full[:, None] * D64 + c_offs[None, :], mask=m_f, other=0.0).to(tl.float32)
            rf = tl.load(rstd_ptr + src_full, mask=is_full, other=0.0).to(tl.float32)
            acc = tl.where(m_f, xf * rf[:, None], acc)

            # Pooled rows (frames t >= 1, ceil_mode=True, count_include_pad=False)
            idx = tl.maximum(pos - FULL_CUT64, 0)
            t = 1 + idx // HKWK64
            rem = idx % HKWK64
            hy = rem // Wk64
            wx = rem % Wk64
            y0 = hy * STRIDE
            x0 = wx * STRIDE
            cnt_y = tl.minimum(STRIDE, H64 - y0)
            cnt_x = tl.minimum(STRIDE, W64 - x0)
            cnt = tl.where(is_pool, tl.maximum((cnt_y * cnt_x).to(tl.float32), 1.0), cnt)
            frame_base = b * L64 + R64 + t * HW64

            for dy in tl.static_range(STRIDE):
                yy = y0 + dy
                y_ok = is_pool & (yy < H64)
                for dx in tl.static_range(STRIDE):
                    xx = x0 + dx
                    in_b = y_ok & (xx < W64)
                    src = frame_base + yy * W64 + xx
                    m_p = in_b[:, None] & c_mask[None, :]
                    xp = tl.load(x_ptr + src[:, None] * D64 + c_offs[None, :], mask=m_p, other=0.0).to(tl.float32)
                    rp = tl.load(rstd_ptr + src, mask=in_b, other=0.0).to(tl.float32)
                    acc += tl.where(m_p, xp * rp[:, None], 0.0)

            y = acc * (w_val[None, :] / cnt[:, None])  # [32, 128] FP32

            y_3d = tl.reshape(y, (32, 4, 32))
            row_amax = tl.max(tl.abs(y_3d), axis=2)  # [32, 4]
            r_i32 = tl.cast(row_amax / FP8_MAX, tl.int32, bitcast=True)
            r_exp = (r_i32 >> 23) & 0xFF
            r_frac = (r_i32 & 0x7FFFFF) != 0
            s_row_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
            s_row_f32 = tl.cast(tl.maximum(s_row_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_row = tl.reshape(
                tl.clamp(y_3d / s_row_f32[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv),
                (32, 128),
            )
            tl.store(q_row_ptr + r_offs[:, None] * D64 + c_offs[None, :], q_row, mask=m_out)
            row_tile_base = (tile_r * nc64 + tile_c) * 512
            tl.store(
                s_row_u8_ptr + row_tile_base + r_local[:, None] * 16 + r_sub * 4 + c_sub[None, :],
                s_row_u8,
            )

            if DUAL_AXIS:
                col_amax = tl.max(tl.abs(y), axis=0)  # [128]
                c_i32 = tl.cast(col_amax / FP8_MAX, tl.int32, bitcast=True)
                c_exp = (c_i32 >> 23) & 0xFF
                c_frac = (c_i32 & 0x7FFFFF) != 0
                s_col_u8 = tl.minimum(c_exp + tl.where(c_frac, 1, 0), 254).to(tl.uint8)
                s_col_f32 = tl.cast(tl.maximum(s_col_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
                q_col = tl.clamp(y / s_col_f32[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                qt = tl.trans(q_col)  # [128, 32]
                tl.store(
                    q_col_t_ptr + c_offs[:, None] * Mkvp64 + r_offs[None, :],
                    qt,
                    mask=c_mask[:, None] & r_out_mask[None, :],
                )
                col_tile_base = (tile_c * nr64 + tile_r) * 512
                tl.store(s_col_u8_ptr + col_tile_base + col_swiz_base + r_sub, s_col_u8)

    @triton.jit
    def _rmsnorm_bwd_asym_kv_kernel(
        x_ptr,                  # [M, D]
        w_ptr,                  # [D]
        rstd_ptr,               # [M] fp32
        dh_q_ptr,               # [M, D] (unused if not HAS_Q)
        dh_kv_k_ptr,            # [M_kv, D] (unused if not HAS_K)
        dh_kv_v_ptr,            # [M_kv, D] (unused if not HAS_V)
        dx_ptr,                 # [M, D]
        dw_part_ptr,            # [n_progs, D] fp32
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
        ROWS_PER_PROG: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_Q: tl.constexpr,
        HAS_K: tl.constexpr,
        HAS_V: tl.constexpr,
    ):
        """Zero-atomic fused AsymKV unpool-gather + multi-way RMSNorm backward."""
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
            tl.store(dx_ptr + off, dx_val, mask=mask)
            row += 1

        tl.store(dw_part_ptr + pid * D + cols, dw_acc, mask=mask)


# =============================================================================
# Public `second_opt::` Custom Op Registrations (Autocast-Safe & Zero Aliasing)
# =============================================================================


@torch.library.custom_op("second_opt::mxfp8_relu2_fwd_quant_v1", mutates_args=())
def _mxfp8_relu2_fwd_quant_v1(
    h_pre: torch.Tensor,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if h_pre.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got shape {tuple(h_pre.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(h_pre)
    hc = (h_pre.to(dtype=target_dtype) if h_pre.dtype != target_dtype else h_pre).contiguous()
    R, C = hc.shape
    if C % 32 != 0:
        raise ValueError(f"MXFP8 requires C % 32 == 0, got C={C}")
    R_pad = _pad_up(R, 32)
    out_dtype = torch.float8_e4m3fn

    if _HAS_TRITON and hc.is_cuda:
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(C, 128)
        q_row = torch.empty((R_pad, C), device=hc.device, dtype=out_dtype)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=hc.device, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, R_pad), device=hc.device, dtype=out_dtype)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=hc.device, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=hc.device, dtype=out_dtype)
            s_col_u8 = torch.empty((0,), device=hc.device, dtype=torch.uint8)

        _mxfp8_relu2_fwd_quant_kernel[(num_r_tiles, num_c_tiles)](
            hc,
            q_row,
            s_row_u8.view(-1),
            q_col_t if dual_axis else q_row,
            s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
            R,
            R_pad,
            C,
            num_r_tiles,
            num_c_tiles,
            FP8_MAX=FP8_E4M3_MAX,
            DUAL_AXIS=dual_axis,
            num_warps=4,
        )
        return q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)

    a = F.relu(hc.float()).square()
    a_pad = F.pad(a, (0, 0, 0, R_pad - R)) if R_pad != R else a
    q_row, s_row = _quantize_mxfp8_axis_pytorch(a_pad, out_is_e5m2=False)
    if dual_axis:
        q_col_t, s_col = _quantize_mxfp8_axis_pytorch(a_pad.t().contiguous(), out_is_e5m2=False)
    else:
        q_col_t = torch.empty((0,), device=hc.device, dtype=out_dtype)
        s_col = torch.empty((0,), device=hc.device, dtype=torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


@_mxfp8_relu2_fwd_quant_v1.register_fake
def _(h_pre: torch.Tensor, dual_axis: bool):
    R, C = h_pre.shape
    R_pad = _pad_up(R, 32)
    out_dtype = torch.float8_e4m3fn
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    q_row = torch.empty((R_pad, C), device=h_pre.device, dtype=out_dtype)
    s_row = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=h_pre.device, dtype=torch.float8_e8m0fnu)
    if dual_axis:
        q_col_t = torch.empty((C, R_pad), device=h_pre.device, dtype=out_dtype)
        s_col = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=h_pre.device, dtype=torch.float8_e8m0fnu)
    else:
        q_col_t = torch.empty((0,), device=h_pre.device, dtype=out_dtype)
        s_col = torch.empty((0,), device=h_pre.device, dtype=torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


@torch.library.custom_op("second_opt::mxfp8_relu2_bwd_quant_v1", mutates_args=())
def _mxfp8_relu2_bwd_quant_v1(
    h_pre: torch.Tensor,
    da: torch.Tensor,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if h_pre.ndim != 2 or da.shape != h_pre.shape:
        raise ValueError(
            f"Expected matching 2D [R, C] tensors, got h_pre={tuple(h_pre.shape)}, da={tuple(da.shape)}"
        )
    target_dtype = _resolve_cuda_compute_dtype(h_pre)
    hc = (h_pre.to(dtype=target_dtype) if h_pre.dtype != target_dtype else h_pre).contiguous()
    dac = (da.to(dtype=target_dtype) if da.dtype != target_dtype else da).contiguous()
    R, C = hc.shape
    if C % 32 != 0:
        raise ValueError(f"MXFP8 requires C % 32 == 0, got C={C}")
    R_pad = _pad_up(R, 32)
    out_dtype = torch.float8_e4m3fn

    if _HAS_TRITON and hc.is_cuda:
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(C, 128)
        q_row = torch.empty((R_pad, C), device=hc.device, dtype=out_dtype)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=hc.device, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, R_pad), device=hc.device, dtype=out_dtype)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=hc.device, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=hc.device, dtype=out_dtype)
            s_col_u8 = torch.empty((0,), device=hc.device, dtype=torch.uint8)

        _mxfp8_relu2_bwd_quant_kernel[(num_r_tiles, num_c_tiles)](
            hc,
            dac,
            q_row,
            s_row_u8.view(-1),
            q_col_t if dual_axis else q_row,
            s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
            R,
            R_pad,
            C,
            num_r_tiles,
            num_c_tiles,
            FP8_MAX=FP8_E4M3_MAX,
            DUAL_AXIS=dual_axis,
            num_warps=4,
        )
        return q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)

    hf = hc.float()
    dh = torch.where(hf > 0.0, dac.float() * (2.0 * hf), torch.zeros_like(hf))
    dh_pad = F.pad(dh, (0, 0, 0, R_pad - R)) if R_pad != R else dh
    q_row, s_row = _quantize_mxfp8_axis_pytorch(dh_pad, out_is_e5m2=False)
    if dual_axis:
        q_col_t, s_col = _quantize_mxfp8_axis_pytorch(dh_pad.t().contiguous(), out_is_e5m2=False)
    else:
        q_col_t = torch.empty((0,), device=hc.device, dtype=out_dtype)
        s_col = torch.empty((0,), device=hc.device, dtype=torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


@_mxfp8_relu2_bwd_quant_v1.register_fake
def _(h_pre: torch.Tensor, da: torch.Tensor, dual_axis: bool):
    R, C = h_pre.shape
    R_pad = _pad_up(R, 32)
    out_dtype = torch.float8_e4m3fn
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    q_row = torch.empty((R_pad, C), device=h_pre.device, dtype=out_dtype)
    s_row = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=h_pre.device, dtype=torch.float8_e8m0fnu)
    if dual_axis:
        q_col_t = torch.empty((C, R_pad), device=h_pre.device, dtype=out_dtype)
        s_col = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=h_pre.device, dtype=torch.float8_e8m0fnu)
    else:
        q_col_t = torch.empty((0,), device=h_pre.device, dtype=out_dtype)
        s_col = torch.empty((0,), device=h_pre.device, dtype=torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


@torch.library.custom_op("second_opt::fused_rmsnorm_mxfp8_quant_v1", mutates_args=())
def _fused_rmsnorm_mxfp8_quant_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    add_residual: bool,
    write_y: bool,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(x_sum, y_out, rstd, q_row, s_row, q_col_t, s_col)` with zero input-output aliasing."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    if add_residual:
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

    if _HAS_TRITON and xc.is_cuda:
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(D, 128)
        x_sum = (
            torch.empty((R, D), device=xc.device, dtype=target_dtype)
            if add_residual
            else torch.empty((0,), device=xc.device, dtype=target_dtype)
        )
        y_out = (
            torch.empty((R, D), device=xc.device, dtype=target_dtype)
            if write_y
            else torch.empty((0,), device=xc.device, dtype=target_dtype)
        )
        rstd = torch.empty((R,), device=xc.device, dtype=torch.float32)
        q_row = torch.empty((R_pad, D), device=xc.device, dtype=out_fp8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=xc.device, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((D, R_pad), device=xc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=xc.device, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=xc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

        _fused_rmsnorm_mxfp8_quant_kernel[(num_r_tiles * 4,)](
            xc,
            rc,
            wc,
            x_sum if add_residual else xc,
            y_out if write_y else xc,
            rstd,
            q_row,
            s_row_u8.view(-1),
            q_col_t if dual_axis else q_row,
            s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
            R,
            R_pad,
            D,
            num_r_tiles,
            num_c_tiles,
            eps=float(eps),
            FP8_MAX=FP8_E4M3_MAX,
            ADD_RESIDUAL=add_residual,
            WRITE_Y=write_y,
            DUAL_AXIS=dual_axis,
            num_warps=4,
        )
        return x_sum, y_out, rstd, q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)

    if add_residual:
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


@_fused_rmsnorm_mxfp8_quant_v1.register_fake
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    add_residual: bool,
    write_y: bool,
    dual_axis: bool,
):
    target_dtype = _resolve_cuda_compute_dtype(x)
    R, D = x.shape
    R_pad = _pad_up(R, 32)
    out_fp8 = torch.float8_e4m3fn
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    x_sum = (
        torch.empty((R, D), device=x.device, dtype=target_dtype)
        if add_residual
        else torch.empty((0,), device=x.device, dtype=target_dtype)
    )
    y_out = (
        torch.empty((R, D), device=x.device, dtype=target_dtype)
        if write_y
        else torch.empty((0,), device=x.device, dtype=target_dtype)
    )
    rstd = torch.empty((R,), device=x.device, dtype=torch.float32)
    q_row = torch.empty((R_pad, D), device=x.device, dtype=out_fp8)
    s_row = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=x.device, dtype=torch.float8_e8m0fnu)
    if dual_axis:
        q_col_t = torch.empty((D, R_pad), device=x.device, dtype=out_fp8)
        s_col = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=x.device, dtype=torch.float8_e8m0fnu)
    else:
        q_col_t = torch.empty((0,), device=x.device, dtype=out_fp8)
        s_col = torch.empty((0,), device=x.device, dtype=torch.float8_e8m0fnu)
    return x_sum, y_out, rstd, q_row, s_row, q_col_t, s_col


@torch.library.custom_op("second_opt::rmsnorm_bwd_multi_v1", mutates_args=())
def _rmsnorm_bwd_multi_v1(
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

    if _HAS_TRITON and xc.is_cuda and D <= 8192:
        dx = torch.empty((N, D), device=xc.device, dtype=target_dtype)
        BLOCK_D = triton.next_power_of_2(D)
        if N < 4096:
            rpp = max(1, N // 128)
        elif N <= 32768:
            rpp = 16
        else:
            rpp = 32
        n_progs = triton.cdiv(N, rpp)
        dw_part = torch.empty((n_progs, D), device=xc.device, dtype=torch.float32)
        nw = 4 if BLOCK_D <= 4096 else 16
        _rmsnorm_bwd_multi_kernel[(n_progs,)](
            xc,
            wc,
            dy1c,
            dy2c,
            dy3c,
            dy4c,
            dsumc,
            rstdc,
            dx,
            dw_part,
            N,
            D=D,
            ROWS_PER_PROG=rpp,
            BLOCK_D=BLOCK_D,
            HAS_DY2=has_dy2,
            HAS_DY3=has_dy3,
            HAS_DY4=has_dy4,
            HAS_DSUM=has_dsum,
            num_warps=nw,
        )
        dw = dw_part.sum(dim=0).to(dtype=wc.dtype)
        return dx, dw

    xf = xc.float()
    dy = dy1c.float()
    if has_dy2:
        dy = dy + dy2c.float()
    if has_dy3:
        dy = dy + dy3c.float()
    if has_dy4:
        dy = dy + dy4c.float()
    xhat = xf * rstdc.float().unsqueeze(-1)
    dw = (dy * xhat).sum(dim=0).to(dtype=wc.dtype)
    wdy = dy * wc.float().unsqueeze(0)
    c = (wdy * xhat).mean(dim=-1, keepdim=True)
    dx_f = (wdy - xhat * c) * rstdc.float().unsqueeze(-1)
    if has_dsum:
        dx_f = dx_f + dsumc.float()
    return dx_f.to(dtype=target_dtype), dw


@_rmsnorm_bwd_multi_v1.register_fake
def _(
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
    target_dtype = _resolve_cuda_compute_dtype(x)
    return (
        torch.empty(x.shape, device=x.device, dtype=target_dtype),
        torch.empty(weight.shape, device=weight.device, dtype=weight.dtype),
    )


def _cast_cuda_autocast_tensor(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if t.is_cuda and t.is_floating_point() and t.dtype != dt:
        return t.to(dtype=dt)
    return t


def _mxfp8_relu2_fwd_quant_v1_autocast(h_pre: torch.Tensor, dual_axis: bool):
    dt = torch.get_autocast_dtype("cuda")
    h_pre = _cast_cuda_autocast_tensor(h_pre, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _mxfp8_relu2_fwd_quant_v1(h_pre, dual_axis)


def _mxfp8_relu2_bwd_quant_v1_autocast(h_pre: torch.Tensor, da: torch.Tensor, dual_axis: bool):
    dt = torch.get_autocast_dtype("cuda")
    h_pre = _cast_cuda_autocast_tensor(h_pre, dt)
    da = _cast_cuda_autocast_tensor(da, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _mxfp8_relu2_bwd_quant_v1(h_pre, da, dual_axis)


def _fused_rmsnorm_mxfp8_quant_v1_autocast(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    add_residual: bool,
    write_y: bool,
    dual_axis: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    x = _cast_cuda_autocast_tensor(x, dt)
    if add_residual:
        residual = _cast_cuda_autocast_tensor(residual, dt)
    # Keep norm weight strictly in its original dtype (e.g., FP32).
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_rmsnorm_mxfp8_quant_v1(x, residual, weight, eps, add_residual, write_y, dual_axis)


def _rmsnorm_bwd_multi_v1_autocast(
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
    dt = torch.get_autocast_dtype("cuda")
    x = _cast_cuda_autocast_tensor(x, dt)
    # Keep norm weight and rstd strictly in their original dtype (FP32).
    with torch.amp.autocast("cuda", enabled=False):
        return _rmsnorm_bwd_multi_v1(
            x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum
        )


_SECOND_OPT_FP8_FUSED_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")
_SECOND_OPT_FP8_FUSED_AUTOCAST_LIB.impl(
    "mxfp8_relu2_fwd_quant_v1", _mxfp8_relu2_fwd_quant_v1_autocast, "AutocastCUDA"
)
_SECOND_OPT_FP8_FUSED_AUTOCAST_LIB.impl(
    "mxfp8_relu2_bwd_quant_v1", _mxfp8_relu2_bwd_quant_v1_autocast, "AutocastCUDA"
)
_SECOND_OPT_FP8_FUSED_AUTOCAST_LIB.impl(
    "fused_rmsnorm_mxfp8_quant_v1", _fused_rmsnorm_mxfp8_quant_v1_autocast, "AutocastCUDA"
)
_SECOND_OPT_FP8_FUSED_AUTOCAST_LIB.impl(
    "rmsnorm_bwd_multi_v1", _rmsnorm_bwd_multi_v1_autocast, "AutocastCUDA"
)


@torch.library.custom_op("second_opt::asym_kv_pool_mxfp8_quant_v1", mutates_args=())
def _asym_kv_pool_mxfp8_quant_v1(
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
    """Fused RMSNorm-reuse + AsymKV 2D avg-pool (t>0) + Dual-Axis SWIZZLE_32_4_4 MXFP8 quant."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [B*L, D] tensor, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    rstdc = rstd.contiguous()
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
    M_kv_pad = _pad_up(M_kv, 32)
    out_fp8 = torch.float8_e4m3fn

    if _HAS_TRITON and xc.is_cuda and T > 1 and s in (2, 3, 4):
        num_r_tiles = _ceil_div(M_kv_pad, 128)
        num_c_tiles = _ceil_div(D, 128)
        q_row = torch.empty((M_kv_pad, D), device=xc.device, dtype=out_fp8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=xc.device, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((D, M_kv_pad), device=xc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=xc.device, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=xc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

        _asym_kv_pool_mxfp8_quant_kernel[(num_r_tiles * 4, num_c_tiles)](
            xc,
            rstdc,
            wc,
            q_row,
            s_row_u8.view(-1),
            q_col_t if dual_axis else q_row,
            s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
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
            num_r_tiles,
            num_c_tiles,
            STRIDE=s,
            FP8_MAX=FP8_E4M3_MAX,
            DUAL_AXIS=dual_axis,
            num_warps=4,
        )
        return q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)

    # Exact PyTorch reference fallback
    hf = (xc.float() * rstdc.float().unsqueeze(-1) * wc.float().unsqueeze(0)).view(B, L, D)
    if T > 1 and s > 1:
        cut = n_prefix + H * W
        h_full = hf[:, :cut]
        h_rest = hf[:, cut:].reshape(B * (T - 1), H, W, D).permute(0, 3, 1, 2).contiguous()
        h_pool = F.avg_pool2d(h_rest, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=False)
        h_kv = torch.cat([h_full, h_pool.permute(0, 2, 3, 1).reshape(B, (T - 1) * H_k * W_k, D)], dim=1).reshape(M_kv, D)
    else:
        h_kv = hf.reshape(M_kv, D)
    h_pad = F.pad(h_kv, (0, 0, 0, M_kv_pad - M_kv)) if M_kv_pad != M_kv else h_kv
    q_row, s_row = _quantize_mxfp8_axis_pytorch(h_pad, out_is_e5m2=False)
    if dual_axis:
        q_col_t, s_col = _quantize_mxfp8_axis_pytorch(h_pad.t().contiguous(), out_is_e5m2=False)
    else:
        q_col_t = torch.empty((0,), device=xc.device, dtype=out_fp8)
        s_col = torch.empty((0,), device=xc.device, dtype=torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


@_asym_kv_pool_mxfp8_quant_v1.register_fake
def _(x, rstd, weight, B, L, n_prefix, T, H, W, stride, dual_axis):
    D = x.shape[1]
    s = max(1, int(stride))
    H_k = (H + s - 1) // s
    W_k = (W + s - 1) // s
    L_kv = n_prefix + H * W + max(0, T - 1) * H_k * W_k
    M_kv_pad = _pad_up(B * L_kv, 32)
    out_fp8 = torch.float8_e4m3fn
    num_r_tiles = _ceil_div(M_kv_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    q_row = torch.empty((M_kv_pad, D), device=x.device, dtype=out_fp8)
    s_row = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=x.device, dtype=torch.float8_e8m0fnu)
    if dual_axis:
        q_col_t = torch.empty((D, M_kv_pad), device=x.device, dtype=out_fp8)
        s_col = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=x.device, dtype=torch.float8_e8m0fnu)
    else:
        q_col_t = torch.empty((0,), device=x.device, dtype=out_fp8)
        s_col = torch.empty((0,), device=x.device, dtype=torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


@torch.library.custom_op("second_opt::rmsnorm_bwd_asym_kv_v1", mutates_args=())
def _rmsnorm_bwd_asym_kv_v1(
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dh_q: torch.Tensor,
    dh_kv_k: torch.Tensor,
    dh_kv_v: torch.Tensor,
    has_q: bool,
    has_k: bool,
    has_v: bool,
    B: int,
    L: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-atomic fused AsymKV unpool-gather + multi-way RMSNorm backward."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [M, D] tensor, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    wc = weight.contiguous()
    rstdc = rstd.contiguous()
    dhqc = dh_q.contiguous() if has_q else xc
    dhkc = dh_kv_k.contiguous() if has_k else xc
    dhvc = dh_kv_v.contiguous() if has_v else xc
    M, D = xc.shape
    s = max(1, int(stride))
    H_k = (H + s - 1) // s
    W_k = (W + s - 1) // s
    L_kv = n_prefix + H * W + max(0, T - 1) * H_k * W_k

    if _HAS_TRITON and xc.is_cuda and D <= 8192 and T > 1 and s in (2, 3, 4):
        dx = torch.empty((M, D), device=xc.device, dtype=target_dtype)
        BLOCK_D = triton.next_power_of_2(D)
        if M < 4096:
            rpp = max(1, M // 128)
        elif M <= 32768:
            rpp = 16
        else:
            rpp = 32
        n_progs = triton.cdiv(M, rpp)
        dw_part = torch.empty((n_progs, D), device=xc.device, dtype=torch.float32)
        nw = 4 if BLOCK_D <= 4096 else 16
        _rmsnorm_bwd_asym_kv_kernel[(n_progs,)](
            xc,
            wc,
            rstdc,
            dhqc,
            dhkc,
            dhvc,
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
            HAS_Q=has_q,
            HAS_K=has_k,
            HAS_V=has_v,
            num_warps=nw,
        )
        dw = dw_part.sum(dim=0).to(dtype=wc.dtype)
        return dx, dw

    # Exact PyTorch reference fallback
    dy_tot = dhqc.float() if has_q else torch.zeros((M, D), device=xc.device, dtype=torch.float32)
    if has_k or has_v:
        dkv = torch.zeros((B * L_kv, D), device=xc.device, dtype=torch.float32)
        if has_k:
            dkv = dkv + dhkc.float()
        if has_v:
            dkv = dkv + dhvc.float()
        dkv_3d = dkv.view(B, L_kv, D)
        cut = n_prefix + H * W
        dy_3d = dy_tot.view(B, L, D).clone()
        dy_3d[:, :cut] = dy_3d[:, :cut] + dkv_3d[:, :cut]
        if T > 1 and s > 1:
            dkv_rest = dkv_3d[:, cut:].reshape(B * (T - 1), H_k, W_k, D)
            yy = torch.arange(H, device=xc.device)
            xx = torch.arange(W, device=xc.device)
            hy = yy // s
            wx = xx // s
            cnt_y = torch.minimum(torch.full_like(hy, s), H - hy * s).float()
            cnt_x = torch.minimum(torch.full_like(wx, s), W - wx * s).float()
            inv_cnt = (1.0 / (cnt_y[:, None] * cnt_x[None, :])).view(1, H, W, 1)
            unpool = dkv_rest[:, hy][:, :, wx] * inv_cnt
            dy_3d[:, cut:] = dy_3d[:, cut:] + unpool.reshape(B, (T - 1) * H * W, D)
        dy_tot = dy_3d.reshape(M, D)

    xhat = xc.float() * rstdc.float().unsqueeze(-1)
    dw = (dy_tot * xhat).sum(dim=0).to(dtype=wc.dtype)
    wdy = dy_tot * wc.float().unsqueeze(0)
    c = (wdy * xhat).mean(dim=-1, keepdim=True)
    dx_f = (wdy - xhat * c) * rstdc.float().unsqueeze(-1)
    return dx_f.to(dtype=target_dtype), dw


@_rmsnorm_bwd_asym_kv_v1.register_fake
def _(x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, has_q, has_k, has_v, B, L, n_prefix, T, H, W, stride):
    target_dtype = _resolve_cuda_compute_dtype(x)
    return (
        torch.empty(x.shape, device=x.device, dtype=target_dtype),
        torch.empty(weight.shape, device=weight.device, dtype=weight.dtype),
    )


def _asym_kv_pool_mxfp8_quant_v1_autocast(x, rstd, weight, B, L, n_prefix, T, H, W, stride, dual_axis):
    dt = torch.get_autocast_dtype("cuda")
    x = _cast_cuda_autocast_tensor(x, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _asym_kv_pool_mxfp8_quant_v1(x, rstd, weight, B, L, n_prefix, T, H, W, stride, dual_axis)


def _rmsnorm_bwd_asym_kv_v1_autocast(
    x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, has_q, has_k, has_v, B, L, n_prefix, T, H, W, stride
):
    dt = torch.get_autocast_dtype("cuda")
    x = _cast_cuda_autocast_tensor(x, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _rmsnorm_bwd_asym_kv_v1(
            x, weight, rstd, dh_q, dh_kv_k, dh_kv_v, has_q, has_k, has_v, B, L, n_prefix, T, H, W, stride
        )


_SECOND_OPT_FP8_FUSED_AUTOCAST_LIB.impl(
    "asym_kv_pool_mxfp8_quant_v1", _asym_kv_pool_mxfp8_quant_v1_autocast, "AutocastCUDA"
)
_SECOND_OPT_FP8_FUSED_AUTOCAST_LIB.impl(
    "rmsnorm_bwd_asym_kv_v1", _rmsnorm_bwd_asym_kv_v1_autocast, "AutocastCUDA"
)


# Convenience wrappers for low-level kernels
mxfp8_relu2_fwd_quant = _mxfp8_relu2_fwd_quant_v1
mxfp8_relu2_bwd_quant = _mxfp8_relu2_bwd_quant_v1


def fused_rmsnorm_mxfp8_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    write_y: bool = False,
    dual_axis: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(y_out, rstd, q_row, s_row, q_col_t, s_col)`."""
    empty = x.new_empty((0,))
    _x_sum, y_out, rstd, q_row, s_row, q_col_t, s_col = _fused_rmsnorm_mxfp8_quant_v1(
        x, empty, weight, float(eps), False, bool(write_y), bool(dual_axis)
    )
    return y_out, rstd, q_row, s_row, q_col_t, s_col


def fused_add_rmsnorm_mxfp8_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    write_y: bool = False,
    dual_axis: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(x_sum, y_out, rstd, q_row, s_row, q_col_t, s_col)`."""
    return _fused_rmsnorm_mxfp8_quant_v1(
        x, residual, weight, float(eps), True, bool(write_y), bool(dual_axis)
    )


def rmsnorm_bwd_multi(
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dys: list[torch.Tensor],
    *,
    dsum: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 1..4-way `dy` (+ optional residual `dsum`) RMSNorm backward."""
    if not (1 <= len(dys) <= 4):
        raise ValueError(f"Expected 1..4 upstream gradients, got {len(dys)}")
    dy1 = dys[0]
    dy2 = dys[1] if len(dys) > 1 else dy1
    dy3 = dys[2] if len(dys) > 2 else dy1
    dy4 = dys[3] if len(dys) > 3 else dy1
    dsum_t = dsum if dsum is not None else dy1
    return _rmsnorm_bwd_multi_v1(
        x,
        weight,
        dy1,
        dy2,
        dy3,
        dy4,
        dsum_t,
        rstd,
        len(dys) > 1,
        len(dys) > 2,
        len(dys) > 3,
        dsum is not None,
    )


# =============================================================================
# Differentiable Autograd Functions
# =============================================================================


class _FusedReLU2MXFP8MLPFn(torch.autograd.Function):
    """Fused `w2(relu^2(w1(x)))` under Blackwell MXFP8 eliminating BF16 `a` and `dh_pre` HBM traffic."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        need_dx: bool,
        need_dw1: bool,
        need_dw2: bool,
    ) -> torch.Tensor:
        M = x_2d.shape[0]
        need_dh = bool(need_dx or need_dw1)
        need_bwd = bool(need_dh or need_dw2)

        with torch.amp.autocast("cuda", enabled=False):
            x_row, sx_row, x_col_t, sx_col = quantize_mxfp8_swizzled(x_2d, False, bool(need_dw1))
            w1_row, sw1_row, w1_col_t, sw1_col = quantize_mxfp8_swizzled(w1, False, bool(need_dx))
            h_pre_pad = F.scaled_mm(
                x_row,
                w1_row.t(),
                sx_row,
                F.ScalingType.BlockWise1x32,
                sw1_row,
                F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16,
                use_fast_accum=False,
            )
            h_pre = h_pre_pad.narrow(0, 0, M) if h_pre_pad.shape[0] != M else h_pre_pad

            a_row, sa_row, a_col_t, sa_col = _mxfp8_relu2_fwd_quant_v1(h_pre, bool(need_dw2))
            w2_row, sw2_row, w2_col_t, sw2_col = quantize_mxfp8_swizzled(w2, False, need_dh)

            y = F.scaled_mm(
                a_row,
                w2_row.t(),
                sa_row,
                F.ScalingType.BlockWise1x32,
                sw2_row,
                F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16,
                use_fast_accum=False,
            )
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)

        if need_bwd:
            empty = x_2d.new_empty((0,))
            ctx.save_for_backward(
                h_pre if need_dh else empty,
                x_col_t if need_dw1 else empty,
                sx_col if need_dw1 else empty,
                w1_col_t if need_dx else empty,
                sw1_col if need_dx else empty,
                a_col_t if need_dw2 else empty,
                sa_col if need_dw2 else empty,
                w2_col_t if need_dh else empty,
                sw2_col if need_dh else empty,
            )
            ctx.x_dtype = x_2d.dtype
            ctx.w1_dtype = w1.dtype
            ctx.w2_dtype = w2.dtype
            ctx.M = M
        return y

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw1 = bool(ctx.needs_input_grad[1])
        need_dw2 = bool(ctx.needs_input_grad[2])
        need_dh = need_dx or need_dw1
        if not (need_dh or need_dw2):
            return None, None, None, None, None, None

        (
            h_pre,
            x_col_t,
            sx_col,
            w1_col_t,
            sw1_col,
            a_col_t,
            sa_col,
            w2_col_t,
            sw2_col,
        ) = ctx.saved_tensors
        dy = grad_out.contiguous()
        M = ctx.M

        dx = None
        dw1 = None
        dw2 = None
        with torch.amp.autocast("cuda", enabled=False):
            dy_row, sdy_row, dy_col_t, sdy_col = quantize_mxfp8_swizzled(dy, False, need_dw2)

            if need_dw2:
                dw2_out_dtype = torch.float32 if ctx.w2_dtype == torch.float32 else torch.bfloat16
                dw2 = F.scaled_mm(
                    dy_col_t,
                    a_col_t.t(),
                    sdy_col,
                    F.ScalingType.BlockWise1x32,
                    sa_col,
                    F.ScalingType.BlockWise1x32,
                    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                    swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=dw2_out_dtype,
                    use_fast_accum=False,
                )
                if dw2.dtype != ctx.w2_dtype:
                    dw2 = dw2.to(ctx.w2_dtype)

            if need_dh:
                da_pad = F.scaled_mm(
                    dy_row,
                    w2_col_t.t(),
                    sdy_row,
                    F.ScalingType.BlockWise1x32,
                    sw2_col,
                    F.ScalingType.BlockWise1x32,
                    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                    swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=torch.bfloat16,
                    use_fast_accum=False,
                )
                da = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad

                dh_row, sdh_row, dh_col_t, sdh_col = _mxfp8_relu2_bwd_quant_v1(h_pre, da, need_dw1)

                if need_dx:
                    dx = F.scaled_mm(
                        dh_row,
                        w1_col_t.t(),
                        sdh_row,
                        F.ScalingType.BlockWise1x32,
                        sw1_col,
                        F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=torch.bfloat16,
                        use_fast_accum=False,
                    )
                    if dx.shape[0] != M:
                        dx = dx.narrow(0, 0, M)
                    if dx.dtype != ctx.x_dtype:
                        dx = dx.to(ctx.x_dtype)

                if need_dw1:
                    dw1_out_dtype = torch.float32 if ctx.w1_dtype == torch.float32 else torch.bfloat16
                    dw1 = F.scaled_mm(
                        dh_col_t,
                        x_col_t.t(),
                        sdh_col,
                        F.ScalingType.BlockWise1x32,
                        sx_col,
                        F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=dw1_out_dtype,
                        use_fast_accum=False,
                    )
                    if dw1.dtype != ctx.w1_dtype:
                        dw1 = dw1.to(ctx.w1_dtype)

        return dx, dw1, dw2, None, None, None


class _FusedRMSNormSharedQKVMXFP8Fn(torch.autograd.Function):
    """Fused `RMSNorm` + 1x Shared Dual-Axis MXFP8 Quant -> `wq, wk, wv` (+ optional BF16 `h`)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        norm_w: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        eps: float,
        return_y: bool,
        need_dx: bool,
        need_dnorm_w: bool,
        need_dwq: bool,
        need_dwk: bool,
        need_dwv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        M = x_2d.shape[0]
        need_dh = bool(need_dx or need_dnorm_w)
        need_any_dw = bool(need_dwq or need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_any_dw)
        empty = x_2d.new_empty((0,))

        with torch.amp.autocast("cuda", enabled=False):
            _, y_out, rstd, h_row, sh_row, h_col_t, sh_col = _fused_rmsnorm_mxfp8_quant_v1(
                x_2d, empty, norm_w, float(eps), False, bool(return_y), need_any_dw
            )
            wq_row, swq_row, wq_col_t, swq_col = quantize_mxfp8_swizzled(wq, False, need_dh)
            wk_row, swk_row, wk_col_t, swk_col = quantize_mxfp8_swizzled(wk, False, need_dh)
            wv_row, swv_row, wv_col_t, swv_col = quantize_mxfp8_swizzled(wv, False, need_dh)

            q = F.scaled_mm(
                h_row, wq_row.t(), sh_row, F.ScalingType.BlockWise1x32,
                swq_row, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16, use_fast_accum=False,
            )
            k = F.scaled_mm(
                h_row, wk_row.t(), sh_row, F.ScalingType.BlockWise1x32,
                swk_row, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16, use_fast_accum=False,
            )
            v = F.scaled_mm(
                h_row, wv_row.t(), sh_row, F.ScalingType.BlockWise1x32,
                swv_row, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16, use_fast_accum=False,
            )
            if q.shape[0] != M:
                q = q.narrow(0, 0, M)
                k = k.narrow(0, 0, M)
                v = v.narrow(0, 0, M)

        if not return_y:
            ctx.mark_non_differentiable(y_out)

        if need_bwd:
            ctx.save_for_backward(
                x_2d if need_dh else empty,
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
            ctx.x_dtype = x_2d.dtype
            ctx.wq_dtype = wq.dtype
            ctx.wk_dtype = wk.dtype
            ctx.wv_dtype = wv.dtype
            ctx.M = M
            ctx.return_y = bool(return_y)
        return y_out, q, k, v

    @staticmethod
    def backward(
        ctx: Any,
        grad_y_aux: torch.Tensor | None,
        grad_q: torch.Tensor | None,
        grad_k: torch.Tensor | None,
        grad_v: torch.Tensor | None,
    ):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dnorm_w = bool(ctx.needs_input_grad[1])
        need_dwq = bool(ctx.needs_input_grad[2])
        need_dwk = bool(ctx.needs_input_grad[3])
        need_dwv = bool(ctx.needs_input_grad[4])
        need_dh = need_dx or need_dnorm_w
        if not (need_dh or need_dwq or need_dwk or need_dwv):
            return (None,) * 12

        (
            x_2d,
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
        M = ctx.M

        dx = None
        dnorm_w = None
        dwq = None
        dwk = None
        dwv = None
        dh_terms: list[torch.Tensor] = []

        with torch.amp.autocast("cuda", enabled=False):
            if grad_q is not None and (need_dh or need_dwq):
                dqc = grad_q.contiguous()
                dq_row, sdq_row, dq_col_t, sdq_col = quantize_mxfp8_swizzled(dqc, False, need_dwq)
                if need_dh:
                    dh_q = F.scaled_mm(
                        dq_row, wq_col_t.t(), sdq_row, F.ScalingType.BlockWise1x32,
                        swq_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=torch.bfloat16, use_fast_accum=False,
                    )
                    if dh_q.shape[0] != M:
                        dh_q = dh_q.narrow(0, 0, M)
                    dh_terms.append(dh_q)
                if need_dwq:
                    out_dt = torch.float32 if ctx.wq_dtype == torch.float32 else torch.bfloat16
                    dwq = F.scaled_mm(
                        dq_col_t, h_col_t.t(), sdq_col, F.ScalingType.BlockWise1x32,
                        sh_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=out_dt, use_fast_accum=False,
                    )
                    if dwq.dtype != ctx.wq_dtype:
                        dwq = dwq.to(ctx.wq_dtype)

            if grad_k is not None and (need_dh or need_dwk):
                dkc = grad_k.contiguous()
                dk_row, sdk_row, dk_col_t, sdk_col = quantize_mxfp8_swizzled(dkc, False, need_dwk)
                if need_dh:
                    dh_k = F.scaled_mm(
                        dk_row, wk_col_t.t(), sdk_row, F.ScalingType.BlockWise1x32,
                        swk_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=torch.bfloat16, use_fast_accum=False,
                    )
                    if dh_k.shape[0] != M:
                        dh_k = dh_k.narrow(0, 0, M)
                    dh_terms.append(dh_k)
                if need_dwk:
                    out_dt = torch.float32 if ctx.wk_dtype == torch.float32 else torch.bfloat16
                    dwk = F.scaled_mm(
                        dk_col_t, h_col_t.t(), sdk_col, F.ScalingType.BlockWise1x32,
                        sh_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=out_dt, use_fast_accum=False,
                    )
                    if dwk.dtype != ctx.wk_dtype:
                        dwk = dwk.to(ctx.wk_dtype)

            if grad_v is not None and (need_dh or need_dwv):
                dvc = grad_v.contiguous()
                dv_row, sdv_row, dv_col_t, sdv_col = quantize_mxfp8_swizzled(dvc, False, need_dwv)
                if need_dh:
                    dh_v = F.scaled_mm(
                        dv_row, wv_col_t.t(), sdv_row, F.ScalingType.BlockWise1x32,
                        swv_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=torch.bfloat16, use_fast_accum=False,
                    )
                    if dh_v.shape[0] != M:
                        dh_v = dh_v.narrow(0, 0, M)
                    dh_terms.append(dh_v)
                if need_dwv:
                    out_dt = torch.float32 if ctx.wv_dtype == torch.float32 else torch.bfloat16
                    dwv = F.scaled_mm(
                        dv_col_t, h_col_t.t(), sdv_col, F.ScalingType.BlockWise1x32,
                        sh_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=out_dt, use_fast_accum=False,
                    )
                    if dwv.dtype != ctx.wv_dtype:
                        dwv = dwv.to(ctx.wv_dtype)

            if need_dh and ctx.return_y and grad_y_aux is not None and grad_y_aux.numel() > 0:
                dh_terms.append(grad_y_aux.contiguous())

            if need_dh:
                if len(dh_terms) > 0:
                    dx_raw, dnorm_w_raw = rmsnorm_bwd_multi(x_2d, norm_w, rstd, dh_terms, dsum=None)
                    if need_dx:
                        dx = dx_raw.to(dtype=ctx.x_dtype) if dx_raw.dtype != ctx.x_dtype else dx_raw
                    if need_dnorm_w:
                        dnorm_w = dnorm_w_raw
                else:
                    if need_dx:
                        dx = torch.zeros_like(x_2d)
                    if need_dnorm_w:
                        dnorm_w = torch.zeros_like(norm_w)

        return dx, dnorm_w, dwq, dwk, dwv, None, None, None, None, None, None, None


class _FusedRMSNormAsymKVQKVMXFP8Fn(torch.autograd.Function):
    """Fused `RMSNorm` -> full-res `wq` MXFP8 + 1x fused pooled `AsymKV` MXFP8 shared by `wk, wv`!

    Eliminates BF16 `h_cat`, permute/avg_pool2d/cat copies, duplicate `x_kv` MXFP8 quantization,
    `avg_pool2d_backward`, and `slice_backward` (`~860 MB/layer` HBM saved at `512^2`).
    """

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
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
        need_dnorm_w: bool,
        need_dwq: bool,
        need_dwk: bool,
        need_dwv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M = x_2d.shape[0]
        s = max(1, int(stride))
        H_k = (H + s - 1) // s
        W_k = (W + s - 1) // s
        L_kv = n_prefix + H * W + max(0, T - 1) * H_k * W_k
        M_kv = B * L_kv
        need_dh = bool(need_dx or need_dnorm_w)
        need_dw_kv = bool(need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_dwq or need_dw_kv)
        empty = x_2d.new_empty((0,))

        with torch.amp.autocast("cuda", enabled=False):
            _, _, rstd, h_row, sh_row, h_col_t, sh_col = _fused_rmsnorm_mxfp8_quant_v1(
                x_2d, empty, norm_w, float(eps), False, False, bool(need_dwq)
            )
            hkv_row, shkv_row, hkv_col_t, shkv_col = _asym_kv_pool_mxfp8_quant_v1(
                x_2d, rstd, norm_w, B, L, n_prefix, T, H, W, s, need_dw_kv
            )
            wq_row, swq_row, wq_col_t, swq_col = quantize_mxfp8_swizzled(wq, False, need_dh)
            wk_row, swk_row, wk_col_t, swk_col = quantize_mxfp8_swizzled(wk, False, need_dh)
            wv_row, swv_row, wv_col_t, swv_col = quantize_mxfp8_swizzled(wv, False, need_dh)

            q = F.scaled_mm(
                h_row, wq_row.t(), sh_row, F.ScalingType.BlockWise1x32,
                swq_row, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16, use_fast_accum=False,
            )
            k = F.scaled_mm(
                hkv_row, wk_row.t(), shkv_row, F.ScalingType.BlockWise1x32,
                swk_row, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16, use_fast_accum=False,
            )
            v = F.scaled_mm(
                hkv_row, wv_row.t(), shkv_row, F.ScalingType.BlockWise1x32,
                swv_row, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16, use_fast_accum=False,
            )
            if q.shape[0] != M:
                q = q.narrow(0, 0, M)
            if k.shape[0] != M_kv:
                k = k.narrow(0, 0, M_kv)
                v = v.narrow(0, 0, M_kv)

        if need_bwd:
            ctx.save_for_backward(
                x_2d if need_dh else empty,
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
            ctx.x_dtype = x_2d.dtype
            ctx.wq_dtype = wq.dtype
            ctx.wk_dtype = wk.dtype
            ctx.wv_dtype = wv.dtype
            ctx.meta = (M, M_kv, B, L, n_prefix, T, H, W, s)
        return q, k, v

    @staticmethod
    def backward(
        ctx: Any,
        grad_q: torch.Tensor | None,
        grad_k: torch.Tensor | None,
        grad_v: torch.Tensor | None,
    ):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dnorm_w = bool(ctx.needs_input_grad[1])
        need_dwq = bool(ctx.needs_input_grad[2])
        need_dwk = bool(ctx.needs_input_grad[3])
        need_dwv = bool(ctx.needs_input_grad[4])
        need_dh = need_dx or need_dnorm_w
        if not (need_dh or need_dwq or need_dwk or need_dwv):
            return (None,) * 18

        (
            x_2d,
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
        M, M_kv, B, L, n_prefix, T, H, W, s = ctx.meta

        dx = None
        dnorm_w = None
        dwq = None
        dwk = None
        dwv = None
        dh_q: torch.Tensor | None = None
        dh_kv_k: torch.Tensor | None = None
        dh_kv_v: torch.Tensor | None = None

        with torch.amp.autocast("cuda", enabled=False):
            if grad_q is not None and (need_dh or need_dwq):
                dqc = grad_q.contiguous()
                dq_row, sdq_row, dq_col_t, sdq_col = quantize_mxfp8_swizzled(dqc, False, need_dwq)
                if need_dh:
                    dh_q = F.scaled_mm(
                        dq_row, wq_col_t.t(), sdq_row, F.ScalingType.BlockWise1x32,
                        swq_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=torch.bfloat16, use_fast_accum=False,
                    )
                    if dh_q.shape[0] != M:
                        dh_q = dh_q.narrow(0, 0, M)
                if need_dwq:
                    out_dt = torch.float32 if ctx.wq_dtype == torch.float32 else torch.bfloat16
                    dwq = F.scaled_mm(
                        dq_col_t, h_col_t.t(), sdq_col, F.ScalingType.BlockWise1x32,
                        sh_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=out_dt, use_fast_accum=False,
                    )
                    if dwq.dtype != ctx.wq_dtype:
                        dwq = dwq.to(ctx.wq_dtype)

            if grad_k is not None and (need_dh or need_dwk):
                dkc = grad_k.contiguous()
                dk_row, sdk_row, dk_col_t, sdk_col = quantize_mxfp8_swizzled(dkc, False, need_dwk)
                if need_dh:
                    dh_kv_k = F.scaled_mm(
                        dk_row, wk_col_t.t(), sdk_row, F.ScalingType.BlockWise1x32,
                        swk_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=torch.bfloat16, use_fast_accum=False,
                    )
                    if dh_kv_k.shape[0] != M_kv:
                        dh_kv_k = dh_kv_k.narrow(0, 0, M_kv)
                if need_dwk:
                    out_dt = torch.float32 if ctx.wk_dtype == torch.float32 else torch.bfloat16
                    dwk = F.scaled_mm(
                        dk_col_t, hkv_col_t.t(), sdk_col, F.ScalingType.BlockWise1x32,
                        shkv_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=out_dt, use_fast_accum=False,
                    )
                    if dwk.dtype != ctx.wk_dtype:
                        dwk = dwk.to(ctx.wk_dtype)

            if grad_v is not None and (need_dh or need_dwv):
                dvc = grad_v.contiguous()
                dv_row, sdv_row, dv_col_t, sdv_col = quantize_mxfp8_swizzled(dvc, False, need_dwv)
                if need_dh:
                    dh_kv_v = F.scaled_mm(
                        dv_row, wv_col_t.t(), sdv_row, F.ScalingType.BlockWise1x32,
                        swv_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=torch.bfloat16, use_fast_accum=False,
                    )
                    if dh_kv_v.shape[0] != M_kv:
                        dh_kv_v = dh_kv_v.narrow(0, 0, M_kv)
                if need_dwv:
                    out_dt = torch.float32 if ctx.wv_dtype == torch.float32 else torch.bfloat16
                    dwv = F.scaled_mm(
                        dv_col_t, hkv_col_t.t(), sdv_col, F.ScalingType.BlockWise1x32,
                        shkv_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=out_dt, use_fast_accum=False,
                    )
                    if dwv.dtype != ctx.wv_dtype:
                        dwv = dwv.to(ctx.wv_dtype)

            if need_dh:
                has_q = dh_q is not None
                has_k = dh_kv_k is not None
                has_v = dh_kv_v is not None
                if has_q or has_k or has_v:
                    dx_raw, dnorm_w_raw = _rmsnorm_bwd_asym_kv_v1(
                        x_2d,
                        norm_w,
                        rstd,
                        dh_q if has_q else x_2d,
                        dh_kv_k if has_k else x_2d,
                        dh_kv_v if has_v else x_2d,
                        has_q,
                        has_k,
                        has_v,
                        B,
                        L,
                        n_prefix,
                        T,
                        H,
                        W,
                        s,
                    )
                    if need_dx:
                        dx = dx_raw.to(dtype=ctx.x_dtype) if dx_raw.dtype != ctx.x_dtype else dx_raw
                    if need_dnorm_w:
                        dnorm_w = dnorm_w_raw
                else:
                    if need_dx:
                        dx = torch.zeros_like(x_2d)
                    if need_dnorm_w:
                        dnorm_w = torch.zeros_like(norm_w)

        return (dx, dnorm_w, dwq, dwk, dwv) + (None,) * 13


class _FusedAddRMSNormLinearMXFP8Fn(torch.autograd.Function):
    """Fused `x_sum = x + res; out = w1(RMSNorm(x_sum))` without materializing BF16 `h2`."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        res_2d: torch.Tensor,
        norm_w: torch.Tensor,
        w1: torch.Tensor,
        eps: float,
        need_dx: bool,
        need_dres: bool,
        need_dnorm_w: bool,
        need_dw1: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M = x_2d.shape[0]
        need_dh2 = bool(need_dx or need_dres or need_dnorm_w)
        need_bwd = bool(need_dh2 or need_dw1)

        with torch.amp.autocast("cuda", enabled=False):
            x_sum, _, rstd, h2_row, sh2_row, h2_col_t, sh2_col = _fused_rmsnorm_mxfp8_quant_v1(
                x_2d, res_2d, norm_w, float(eps), True, False, bool(need_dw1)
            )
            w1_row, sw1_row, w1_col_t, sw1_col = quantize_mxfp8_swizzled(w1, False, need_dh2)
            out = F.scaled_mm(
                h2_row, w1_row.t(), sh2_row, F.ScalingType.BlockWise1x32,
                sw1_row, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16, use_fast_accum=False,
            )
            if out.shape[0] != M:
                out = out.narrow(0, 0, M)

        if need_bwd:
            empty = x_2d.new_empty((0,))
            ctx.save_for_backward(
                x_sum if need_dh2 else empty,
                norm_w if need_dh2 else empty,
                rstd if need_dh2 else empty,
                h2_col_t if need_dw1 else empty,
                sh2_col if need_dw1 else empty,
                w1_col_t if need_dh2 else empty,
                sw1_col if need_dh2 else empty,
            )
            ctx.x_dtype = x_2d.dtype
            ctx.res_dtype = res_2d.dtype
            ctx.w1_dtype = w1.dtype
            ctx.M = M
        return x_sum, out

    @staticmethod
    def backward(ctx: Any, grad_x_sum: torch.Tensor | None, grad_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dres = bool(ctx.needs_input_grad[1])
        need_dnorm_w = bool(ctx.needs_input_grad[2])
        need_dw1 = bool(ctx.needs_input_grad[3])
        need_dh2 = need_dx or need_dres or need_dnorm_w
        if not (need_dh2 or need_dw1):
            return (None,) * 9

        x_sum, norm_w, rstd, h2_col_t, sh2_col, w1_col_t, sw1_col = ctx.saved_tensors
        M = ctx.M

        dx = None
        dres = None
        dnorm_w = None
        dw1 = None

        with torch.amp.autocast("cuda", enabled=False):
            if grad_out is None:
                if need_dx and grad_x_sum is not None:
                    dx = grad_x_sum.to(dtype=ctx.x_dtype)
                if need_dres and grad_x_sum is not None:
                    dres = grad_x_sum.to(dtype=ctx.res_dtype)
                if need_dnorm_w:
                    dnorm_w = torch.zeros_like(norm_w)
                return dx, dres, dnorm_w, None, None, None, None, None, None

            dy = grad_out.contiguous()
            dy_row, sdy_row, dy_col_t, sdy_col = quantize_mxfp8_swizzled(dy, False, need_dw1)

            if need_dw1:
                out_dt = torch.float32 if ctx.w1_dtype == torch.float32 else torch.bfloat16
                dw1 = F.scaled_mm(
                    dy_col_t, h2_col_t.t(), sdy_col, F.ScalingType.BlockWise1x32,
                    sh2_col, F.ScalingType.BlockWise1x32,
                    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=out_dt, use_fast_accum=False,
                )
                if dw1.dtype != ctx.w1_dtype:
                    dw1 = dw1.to(ctx.w1_dtype)

            if need_dh2:
                dh2 = F.scaled_mm(
                    dy_row, w1_col_t.t(), sdy_row, F.ScalingType.BlockWise1x32,
                    sw1_col, F.ScalingType.BlockWise1x32,
                    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=torch.bfloat16, use_fast_accum=False,
                )
                if dh2.shape[0] != M:
                    dh2 = dh2.narrow(0, 0, M)
                dx_tot, dnorm_w_raw = rmsnorm_bwd_multi(
                    x_sum, norm_w, rstd, [dh2], dsum=grad_x_sum
                )
                if need_dx:
                    dx = dx_tot.to(dtype=ctx.x_dtype) if dx_tot.dtype != ctx.x_dtype else dx_tot
                if need_dres:
                    dres = dx_tot.to(dtype=ctx.res_dtype) if dx_tot.dtype != ctx.res_dtype else dx_tot
                if need_dnorm_w:
                    dnorm_w = dnorm_w_raw

        return dx, dres, dnorm_w, dw1, None, None, None, None, None


class _FusedAddRMSNormReLU2MLPMXFP8Fn(torch.autograd.Function):
    """Stacked P0-K2 + P0-K3: `x_sum = x + res; mlp_out = w2(relu^2(w1(RMSNorm(x_sum))))`."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        res_2d: torch.Tensor,
        norm_w: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        eps: float,
        need_dx: bool,
        need_dres: bool,
        need_dnorm_w: bool,
        need_dw1: bool,
        need_dw2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M = x_2d.shape[0]
        need_dh2 = bool(need_dx or need_dres or need_dnorm_w)
        need_dh_pre = bool(need_dh2 or need_dw1)
        need_bwd = bool(need_dh_pre or need_dw2)

        with torch.amp.autocast("cuda", enabled=False):
            x_sum, _, rstd, h2_row, sh2_row, h2_col_t, sh2_col = _fused_rmsnorm_mxfp8_quant_v1(
                x_2d, res_2d, norm_w, float(eps), True, False, bool(need_dw1)
            )
            w1_row, sw1_row, w1_col_t, sw1_col = quantize_mxfp8_swizzled(w1, False, need_dh2)
            h_pre_pad = F.scaled_mm(
                h2_row, w1_row.t(), sh2_row, F.ScalingType.BlockWise1x32,
                sw1_row, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16, use_fast_accum=False,
            )
            h_pre = h_pre_pad.narrow(0, 0, M) if h_pre_pad.shape[0] != M else h_pre_pad

            a_row, sa_row, a_col_t, sa_col = _mxfp8_relu2_fwd_quant_v1(h_pre, bool(need_dw2))
            w2_row, sw2_row, w2_col_t, sw2_col = quantize_mxfp8_swizzled(w2, False, need_dh_pre)
            mlp_out = F.scaled_mm(
                a_row, w2_row.t(), sa_row, F.ScalingType.BlockWise1x32,
                sw2_row, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16, use_fast_accum=False,
            )
            if mlp_out.shape[0] != M:
                mlp_out = mlp_out.narrow(0, 0, M)

        if need_bwd:
            empty = x_2d.new_empty((0,))
            ctx.save_for_backward(
                x_sum if need_dh2 else empty,
                norm_w if need_dh2 else empty,
                rstd if need_dh2 else empty,
                h_pre if need_dh_pre else empty,
                h2_col_t if need_dw1 else empty,
                sh2_col if need_dw1 else empty,
                w1_col_t if need_dh2 else empty,
                sw1_col if need_dh2 else empty,
                a_col_t if need_dw2 else empty,
                sa_col if need_dw2 else empty,
                w2_col_t if need_dh_pre else empty,
                sw2_col if need_dh_pre else empty,
            )
            ctx.x_dtype = x_2d.dtype
            ctx.res_dtype = res_2d.dtype
            ctx.w1_dtype = w1.dtype
            ctx.w2_dtype = w2.dtype
            ctx.M = M
        return x_sum, mlp_out

    @staticmethod
    def backward(ctx: Any, grad_x_sum: torch.Tensor | None, grad_mlp_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dres = bool(ctx.needs_input_grad[1])
        need_dnorm_w = bool(ctx.needs_input_grad[2])
        need_dw1 = bool(ctx.needs_input_grad[3])
        need_dw2 = bool(ctx.needs_input_grad[4])
        need_dh2 = need_dx or need_dres or need_dnorm_w
        need_dh_pre = need_dh2 or need_dw1
        if not (need_dh_pre or need_dw2):
            return (None,) * 11

        (
            x_sum,
            norm_w,
            rstd,
            h_pre,
            h2_col_t,
            sh2_col,
            w1_col_t,
            sw1_col,
            a_col_t,
            sa_col,
            w2_col_t,
            sw2_col,
        ) = ctx.saved_tensors
        M = ctx.M

        dx = None
        dres = None
        dnorm_w = None
        dw1 = None
        dw2 = None

        with torch.amp.autocast("cuda", enabled=False):
            if grad_mlp_out is None:
                if need_dx and grad_x_sum is not None:
                    dx = grad_x_sum.to(dtype=ctx.x_dtype)
                if need_dres and grad_x_sum is not None:
                    dres = grad_x_sum.to(dtype=ctx.res_dtype)
                if need_dnorm_w:
                    dnorm_w = torch.zeros_like(norm_w)
                return dx, dres, dnorm_w, None, None, None, None, None, None, None, None

            dy = grad_mlp_out.contiguous()
            dy_row, sdy_row, dy_col_t, sdy_col = quantize_mxfp8_swizzled(dy, False, need_dw2)

            if need_dw2:
                out_dt = torch.float32 if ctx.w2_dtype == torch.float32 else torch.bfloat16
                dw2 = F.scaled_mm(
                    dy_col_t, a_col_t.t(), sdy_col, F.ScalingType.BlockWise1x32,
                    sa_col, F.ScalingType.BlockWise1x32,
                    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=out_dt, use_fast_accum=False,
                )
                if dw2.dtype != ctx.w2_dtype:
                    dw2 = dw2.to(ctx.w2_dtype)

            if need_dh_pre:
                da_pad = F.scaled_mm(
                    dy_row, w2_col_t.t(), sdy_row, F.ScalingType.BlockWise1x32,
                    sw2_col, F.ScalingType.BlockWise1x32,
                    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=torch.bfloat16, use_fast_accum=False,
                )
                da = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad
                dh_row, sdh_row, dh_col_t, sdh_col = _mxfp8_relu2_bwd_quant_v1(h_pre, da, need_dw1)

                if need_dw1:
                    out_dt = torch.float32 if ctx.w1_dtype == torch.float32 else torch.bfloat16
                    dw1 = F.scaled_mm(
                        dh_col_t, h2_col_t.t(), sdh_col, F.ScalingType.BlockWise1x32,
                        sh2_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=out_dt, use_fast_accum=False,
                    )
                    if dw1.dtype != ctx.w1_dtype:
                        dw1 = dw1.to(ctx.w1_dtype)

                if need_dh2:
                    dh2 = F.scaled_mm(
                        dh_row, w1_col_t.t(), sdh_row, F.ScalingType.BlockWise1x32,
                        sw1_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=torch.bfloat16, use_fast_accum=False,
                    )
                    if dh2.shape[0] != M:
                        dh2 = dh2.narrow(0, 0, M)
                    dx_tot, dnorm_w_raw = rmsnorm_bwd_multi(
                        x_sum, norm_w, rstd, [dh2], dsum=grad_x_sum
                    )
                    if need_dx:
                        dx = dx_tot.to(dtype=ctx.x_dtype) if dx_tot.dtype != ctx.x_dtype else dx_tot
                    if need_dres:
                        dres = dx_tot.to(dtype=ctx.res_dtype) if dx_tot.dtype != ctx.res_dtype else dx_tot
                    if need_dnorm_w:
                        dnorm_w = dnorm_w_raw

        return dx, dres, dnorm_w, dw1, dw2, None, None, None, None, None, None


# =============================================================================
# High-Level Functional Entry Points (For VOSMLP & VOSHybridBlock in models.py)
# =============================================================================


def fused_relu2_mxfp8_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    """Functional fused MXFP8 `w2(relu^2(w1(x)))` supporting arbitrary leading dims."""
    orig_shape = x.shape
    K = orig_shape[-1]
    M = x.numel() // K
    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
    x_2d = x_in.reshape(M, K).contiguous()
    w1c = w1 if w1.is_contiguous() else w1.contiguous()
    w2c = w2 if w2.is_contiguous() else w2.contiguous()
    grad_en = torch.is_grad_enabled()
    y_2d = _FusedReLU2MXFP8MLPFn.apply(
        x_2d,
        w1c,
        w2c,
        bool(grad_en and x_2d.requires_grad),
        bool(grad_en and w1c.requires_grad),
        bool(grad_en and w2c.requires_grad),
    )
    return y_2d.view(*orig_shape[:-1], w2c.shape[0])


def fused_rmsnorm_shared_qkv_mxfp8(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    *,
    eps: float = 1e-6,
    return_y: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Functional fused `RMSNorm` + 1x shared MXFP8 QKV supporting arbitrary leading dims."""
    orig_shape = x.shape
    D = orig_shape[-1]
    M = x.numel() // D
    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
    x_2d = x_in.reshape(M, D).contiguous()
    nw = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    wqc = wq if wq.is_contiguous() else wq.contiguous()
    wkc = wk if wk.is_contiguous() else wk.contiguous()
    wvc = wv if wv.is_contiguous() else wv.contiguous()

    grad_en = torch.is_grad_enabled()
    y_2d, q_2d, k_2d, v_2d = _FusedRMSNormSharedQKVMXFP8Fn.apply(
        x_2d,
        nw,
        wqc,
        wkc,
        wvc,
        float(eps),
        bool(return_y),
        bool(grad_en and x_2d.requires_grad),
        bool(grad_en and nw.requires_grad),
        bool(grad_en and wqc.requires_grad),
        bool(grad_en and wkc.requires_grad),
        bool(grad_en and wvc.requires_grad),
    )
    prefix = orig_shape[:-1]
    y_out = y_2d.view(*prefix, D) if return_y else None
    return (
        y_out,
        q_2d.view(*prefix, wqc.shape[0]),
        k_2d.view(*prefix, wkc.shape[0]),
        v_2d.view(*prefix, wvc.shape[0]),
    )


def fused_rmsnorm_asym_kv_qkv_mxfp8(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    *,
    thw: tuple[int, int, int],
    n_prefix_tokens: int = 0,
    stride: int = 2,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Functional fused `RMSNorm` + full-res `wq` + pooled shared `wk/wv` MXFP8 for `AsymKV-FA3D`."""
    if x.ndim == 5:
        B, T, H, W, D = x.shape
        L = T * H * W
        R = 0
    elif x.ndim == 3:
        B, L, D = x.shape
        T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
        R = int(n_prefix_tokens)
        if L != R + T * H * W:
            raise ValueError(f"L={L} != n_prefix_tokens={R} + thw={thw}")
    else:
        raise ValueError(f"Expected 3D [B, L, D] or 5D [B, T, H, W, D], got {tuple(x.shape)}")
    s = max(1, int(stride))
    H_k = (H + s - 1) // s
    W_k = (W + s - 1) // s
    L_kv = R + H * W + max(0, T - 1) * H_k * W_k

    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
    x_2d = x_in.reshape(B * L, D).contiguous()
    nw = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    wqc = wq if wq.is_contiguous() else wq.contiguous()
    wkc = wk if wk.is_contiguous() else wk.contiguous()
    wvc = wv if wv.is_contiguous() else wv.contiguous()

    grad_en = torch.is_grad_enabled()
    q_2d, k_2d, v_2d = _FusedRMSNormAsymKVQKVMXFP8Fn.apply(
        x_2d,
        nw,
        wqc,
        wkc,
        wvc,
        int(B),
        int(L),
        int(R),
        int(T),
        int(H),
        int(W),
        int(s),
        float(eps),
        bool(grad_en and x_2d.requires_grad),
        bool(grad_en and nw.requires_grad),
        bool(grad_en and wqc.requires_grad),
        bool(grad_en and wkc.requires_grad),
        bool(grad_en and wvc.requires_grad),
    )
    return (
        q_2d.view(B, L, wqc.shape[0]),
        k_2d.view(B, L_kv, wkc.shape[0]),
        v_2d.view(B, L_kv, wvc.shape[0]),
    )


def fused_add_rmsnorm_linear_mxfp8(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Functional fused `x_sum = x + residual; out = w1(RMSNorm(x_sum))`."""
    orig_shape = x.shape
    D = orig_shape[-1]
    M = x.numel() // D
    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
    r_in = residual.to(dtype=x_in.dtype) if residual.dtype != x_in.dtype else residual
    x_2d = x_in.reshape(M, D).contiguous()
    r_2d = r_in.reshape(M, D).contiguous()
    nw = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    w1c = w1 if w1.is_contiguous() else w1.contiguous()
    grad_en = torch.is_grad_enabled()
    x_sum_2d, out_2d = _FusedAddRMSNormLinearMXFP8Fn.apply(
        x_2d,
        r_2d,
        nw,
        w1c,
        float(eps),
        bool(grad_en and x_2d.requires_grad),
        bool(grad_en and r_2d.requires_grad),
        bool(grad_en and nw.requires_grad),
        bool(grad_en and w1c.requires_grad),
    )
    return x_sum_2d.view(orig_shape), out_2d.view(*orig_shape[:-1], w1c.shape[0])


def fused_add_rmsnorm_relu2_mxfp8_mlp(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Functional stacked P0-K2+K3 `x_sum = x + residual; mlp_out = w2(relu^2(w1(RMSNorm(x_sum))))`."""
    orig_shape = x.shape
    D = orig_shape[-1]
    M = x.numel() // D
    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
    r_in = residual.to(dtype=x_in.dtype) if residual.dtype != x_in.dtype else residual
    x_2d = x_in.reshape(M, D).contiguous()
    r_2d = r_in.reshape(M, D).contiguous()
    nw = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    w1c = w1 if w1.is_contiguous() else w1.contiguous()
    w2c = w2 if w2.is_contiguous() else w2.contiguous()
    grad_en = torch.is_grad_enabled()
    x_sum_2d, mlp_out_2d = _FusedAddRMSNormReLU2MLPMXFP8Fn.apply(
        x_2d,
        r_2d,
        nw,
        w1c,
        w2c,
        float(eps),
        bool(grad_en and x_2d.requires_grad),
        bool(grad_en and r_2d.requires_grad),
        bool(grad_en and nw.requires_grad),
        bool(grad_en and w1c.requires_grad),
        bool(grad_en and w2c.requires_grad),
    )
    return x_sum_2d.view(orig_shape), mlp_out_2d.view(*orig_shape[:-1], w2c.shape[0])


# =============================================================================
# Single-Source-of-Truth Native Dispatch Guards (Zero `__class__` Mutation!)
# =============================================================================


def can_use_fused_relu2_mxfp8_mlp(
    mlp: nn.Module,
    x: torch.Tensor,
    M: int | None = None,
) -> bool:
    """True iff `mlp` is a ReLU² MLP with MXFP8 `FP8Linear` `w1`/`w2`, active FP8, and zero hooks."""
    if not x.is_cuda or getattr(mlp, "w3", None) is not None:
        return False
    if has_module_hooks(mlp):
        return False
    w1 = getattr(mlp, "w1", None)
    w2 = getattr(mlp, "w2", None)
    if not isinstance(w1, FP8Linear) or not isinstance(w2, FP8Linear):
        return False
    if w1.bias is not None or w2.bias is not None:
        return False
    if w1.fp8_cfg.recipe != "mxfp8" or w2.fp8_cfg.recipe != "mxfp8":
        return False
    if has_module_hooks(w1) or has_module_hooks(w2):
        return False
    m_rows = int(M) if M is not None else (x.numel() // x.shape[-1])
    return w1._can_use_fp8(x, m_rows) and w2._can_use_fp8(x, m_rows)


def can_use_fused_rmsnorm_qkv(
    norm1: nn.Module,
    mixer: nn.Module,
    x: torch.Tensor,
    M: int | None = None,
    *,
    thw: tuple[int, int, int] | None = None,
) -> bool:
    """True iff `norm1` + `mixer.{wq,wk,wv}` can execute fused RMSNorm + 1x shared MXFP8 QKV.

    Automatically returns False on:
      - `set_fp8_enabled(model, False)` BF16 cooldown (via `FP8Linear._can_use_fp8`),
      - `min_in_features` / `min_m` / `fp8_eval` threshold misses,
      - active `asym_kv_pool=True` (`min(H, W) >= asym_kv_min_hw` where `wk`/`wv` operate on
        pooled `x_kv` rather than full-res `h`; grids with `min(H, W) < asym_kv_min_hw`, e.g.
        `256^2` `16x16` when `asym_kv_min_hw=24`, fall through seamlessly to this dense path!),
      - `_skip_fused_shared_qkv=True` or missing `_forward_from_qkv` hook,
      - attached forward/backward hooks (e.g. K-FAC).
    """
    D = x.shape[-1]
    if not x.is_cuda or D > 8192 or (D % 32 != 0):
        return False
    if getattr(mixer, "_skip_fused_shared_qkv", False):
        return False
    if getattr(mixer, "asym_kv_pool", False):
        eff_thw = thw
        if eff_thw is None and x.ndim == 5:
            eff_thw = (int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
        stride = int(getattr(mixer, "asym_kv_stride", 2))
        min_hw = int(getattr(mixer, "asym_kv_min_hw", 0))
        asym_active = stride > 1 and (
            eff_thw is None
            or (int(eff_thw[0]) > 1 and min(int(eff_thw[1]), int(eff_thw[2])) >= min_hw)
        )
        if asym_active:
            return False
    if not hasattr(mixer, "_forward_from_qkv"):
        return False
    if has_module_hooks(norm1) or has_module_hooks(mixer):
        return False
    if not hasattr(norm1, "weight") or not hasattr(norm1, "eps"):
        return False
    wq = getattr(mixer, "wq", None)
    wk = getattr(mixer, "wk", None)
    wv = getattr(mixer, "wv", None)
    if not isinstance(wq, FP8Linear) or not isinstance(wk, FP8Linear) or not isinstance(wv, FP8Linear):
        return False
    if wq.bias is not None or wk.bias is not None or wv.bias is not None:
        return False
    if wq.fp8_cfg.recipe != "mxfp8" or wk.fp8_cfg.recipe != "mxfp8" or wv.fp8_cfg.recipe != "mxfp8":
        return False
    if has_module_hooks(wq) or has_module_hooks(wk) or has_module_hooks(wv):
        return False
    m_rows = int(M) if M is not None else (x.numel() // D)
    return wq._can_use_fp8(x, m_rows) and wk._can_use_fp8(x, m_rows) and wv._can_use_fp8(x, m_rows)


def can_use_fused_rmsnorm_asym_qkv(
    norm1: nn.Module,
    mixer: nn.Module,
    x: torch.Tensor,
    thw: tuple[int, int, int] | None,
    n_prefix_tokens: int = 0,
    *,
    attn_mask: torch.Tensor | None = None,
) -> bool:
    """True iff `norm1` + `AsymKV-FA3D` `wq/wk/wv` can run fused RMSNorm + Q + Pool + Shared KV MXFP8.

    Honors `FP8Linear._can_use_fp8` for BOTH `M_q` (`wq`) and `M_kv` (`wk, wv`) so BF16 cooldown,
    `eval()`, `min_in_features`, K-FAC hooks, and SPRINT `_skip_fused_shared_qkv=True` all opt out cleanly.
    """
    D = x.shape[-1]
    if not x.is_cuda or D > 8192 or (D % 32 != 0):
        return False
    if getattr(mixer, "_skip_fused_shared_qkv", False) or not getattr(mixer, "asym_kv_pool", False):
        return False
    s = int(getattr(mixer, "asym_kv_stride", 2))
    if s not in (2, 3, 4) or thw is None or int(thw[0]) <= 1:
        return False
    min_hw = int(getattr(mixer, "asym_kv_min_hw", 0))
    if min(int(thw[1]), int(thw[2])) < min_hw:
        return False
    if not hasattr(mixer, "_forward_from_qkv"):
        return False
    if has_module_hooks(norm1) or has_module_hooks(mixer):
        return False
    if not hasattr(norm1, "weight") or not hasattr(norm1, "eps"):
        return False
    wq = getattr(mixer, "wq", None)
    wk = getattr(mixer, "wk", None)
    wv = getattr(mixer, "wv", None)
    if not isinstance(wq, FP8Linear) or not isinstance(wk, FP8Linear) or not isinstance(wv, FP8Linear):
        return False
    if wq.bias is not None or wk.bias is not None or wv.bias is not None:
        return False
    if wq.fp8_cfg.recipe != "mxfp8" or wk.fp8_cfg.recipe != "mxfp8" or wv.fp8_cfg.recipe != "mxfp8":
        return False
    if has_module_hooks(wq) or has_module_hooks(wk) or has_module_hooks(wv):
        return False

    B = int(x.shape[0])
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    R = int(n_prefix_tokens)
    L_q = R + T * H * W
    H_k = (H + s - 1) // s
    W_k = (W + s - 1) // s
    L_kv = R + H * W + (T - 1) * H_k * W_k
    if attn_mask is not None and attn_mask.shape[-1] != L_kv:
        return False
    m_q = B * L_q
    m_kv = B * L_kv
    return wq._can_use_fp8(x, m_q) and wk._can_use_fp8(x, m_kv) and wv._can_use_fp8(x, m_kv)


def can_use_fused_add_rmsnorm_mlp(
    norm2: nn.Module,
    mlp: nn.Module,
    x: torch.Tensor,
    M: int | None = None,
) -> tuple[bool, bool]:
    """Return `(can_fuse_norm2_w1, can_also_fuse_relu2_w2)` using `FP8Linear._can_use_fp8`."""
    D = x.shape[-1]
    if not x.is_cuda or D > 8192 or (D % 32 != 0):
        return False, False
    if getattr(mlp, "w3", None) is not None:
        return False, False
    if has_module_hooks(norm2) or has_module_hooks(mlp):
        return False, False
    if not hasattr(norm2, "weight") or not hasattr(norm2, "eps"):
        return False, False
    w1 = getattr(mlp, "w1", None)
    w2 = getattr(mlp, "w2", None)
    if not isinstance(w1, FP8Linear) or w1.bias is not None or w1.fp8_cfg.recipe != "mxfp8" or has_module_hooks(w1):
        return False, False
    m_rows = int(M) if M is not None else (x.numel() // D)
    if not w1._can_use_fp8(x, m_rows):
        return False, False
    can_full = (
        isinstance(w2, FP8Linear)
        and w2.bias is None
        and w2.fp8_cfg.recipe == "mxfp8"
        and not has_module_hooks(w2)
        and w2._can_use_fp8(x, m_rows)
    )
    return True, can_full


__all__ = [
    "can_use_fused_add_rmsnorm_mlp",
    "can_use_fused_relu2_mxfp8_mlp",
    "can_use_fused_rmsnorm_asym_qkv",
    "can_use_fused_rmsnorm_qkv",
    "fused_add_rmsnorm_linear_mxfp8",
    "fused_add_rmsnorm_mxfp8_quant",
    "fused_add_rmsnorm_relu2_mxfp8_mlp",
    "fused_relu2_mxfp8_mlp",
    "fused_rmsnorm_asym_kv_qkv_mxfp8",
    "fused_rmsnorm_mxfp8_quant",
    "fused_rmsnorm_shared_qkv_mxfp8",
    "has_module_hooks",
    "mxfp8_relu2_bwd_quant",
    "mxfp8_relu2_fwd_quant",
    "rmsnorm_bwd_multi",
]
