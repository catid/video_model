"""P0-K3: Pure Triton 3.9 Fused (Add+)RMSNorm + Shared 1x Dual-Axis SWIZZLE_32_4_4 MXFP8 Quant
+ Multi-Way dx RMSNorm Backward.

Eliminates 3x duplicate QKV quantizations and 12.90 GB/step of BF16 HBM round-trips on
`corrgdn2_v2_2048_l8` while keeping separate `wq`, `wk`, `wv`, `wo`, `w1`, `w2` `FP8Linear(nn.Linear)`
modules 100% intact for `NorOKLS(2048)`, `NorMuon`, `PowerModelEMA`, and `set_fp8_enabled(model, False)`
BF16 cooldown.

Blackwell (`sm_103`) guardrails enforced:
  - 100% pure Triton 3.9 (NO `QuACK RMSNorm` anywhere — zero variable-aspect CuTeDSL JIT hangs!).
  - Fixed-tile working set <= 16 KB/CTA (SMEM << 99 KB); `grid = (num_r_tiles * 4,)` covers
    all `SWIZZLE_32_4_4` border padding deterministically with zero atomics and zero races.
  - Every `@torch.library.custom_op` explicitly handles `torch.is_autocast_enabled("cuda")`
    and registers exact non-aliasing `register_fake` metadata.
  - Composes cleanly with `patch_vos_mlp_fused_relu2` (P0-K2) in either order AND with
    Milestone 2 (`fa3d_fused_prep` / `triton_fp8_fa_sm103`) via `_forward_from_qkv` hooks.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.model import _relu2
from second_opt.vos.attention_3d import FlashAttention3D, _apply_norm_and_3d_rope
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
    _gdn2_out_norm_skip_v1_fwd_op,
    _gdn2_qkv_prep_v1_fwd_op,
    gdn2_state_scan_pytorch,
    triton_gdn2_state_scan,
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
    _hyena_outer_gate_fwd_op,
)
from second_opt.vos.models import VOSHybridBlock, VOSMLP, _drop_path

from .fused_relu2_mxfp8 import (
    FusedReLU2MXFP8MLP,
    _has_module_hooks,
    _mxfp8_relu2_bwd_quant_v1,
    _mxfp8_relu2_fwd_quant_v1,
    _resolve_cuda_compute_dtype,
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
# Triton 3.9 Fused (Add+)RMSNorm + Dual-Axis SWIZZLE_32_4_4 MXFP8 Quant Kernel
# =============================================================================

if _HAS_TRITON:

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

        # Zero-pad trailing 32-row scale stripes in the final 128-row tile so SWIZZLE_32_4_4
        # has 0 uninitialized bytes even when R_pad % 128 != 0 (e.g. M=32800 -> R_pad%128=32!).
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

            # Sub-pass 1: Mean-square reduction across D (16 KB FP32 tile; 32*2048 BF16 = 128 KB fits in L1!)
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

            # Sub-pass 2: Normalize + Dual-Axis SWIZZLE_32_4_4 MXFP8 Quant (L1-resident re-read, 16 KB tile)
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
                y = s_val * rstd[:, None] * w_val[None, :]  # [32, 128] FP32 (16 KB)

                if WRITE_Y:
                    tl.store(y_ptr + off, y, mask=m_in)

                # Row-wise 1x32 MXFP8 + SWIZZLE_32_4_4 (disjoint r_sub slot per CTA -> zero races!)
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

                # Col-wise 32x1 MXFP8 + transpose + SWIZZLE_32_4_4 directly from register tile `y`!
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
        x_ptr,                  # [N, D] (x for norm1, x_sum for add_norm2)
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


# =============================================================================
# torch.library.custom_op Registrations (Autocast-Aware & FakeTensor Safe)
# =============================================================================


@torch.library.custom_op("gb300_lab::fused_rmsnorm_mxfp8_quant_v1", mutates_args=())
def _fused_rmsnorm_mxfp8_quant_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    add_residual: bool,
    write_y: bool,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(x_sum, y_out, rstd, q_row, s_row, q_col_t, s_col)`.

    Non-requested optional tensors (`x_sum` when `not add_residual`, `y_out` when `not write_y`,
    `q_col_t`/`s_col` when `not dual_axis`) are allocated as empty `(0,)` placeholders (zero aliasing!).
    """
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
        x_sum = torch.empty((R, D), device=xc.device, dtype=target_dtype) if add_residual else torch.empty((0,), device=xc.device, dtype=target_dtype)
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

    # Pure PyTorch reference fallback (CPU or non-Triton)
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
    target_dtype = x.dtype
    R, D = x.shape
    R_pad = _pad_up(R, 32)
    out_fp8 = torch.float8_e4m3fn
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    x_sum = torch.empty((R, D), device=x.device, dtype=target_dtype) if add_residual else torch.empty((0,), device=x.device, dtype=target_dtype)
    y_out = torch.empty((R, D), device=x.device, dtype=target_dtype) if write_y else torch.empty((0,), device=x.device, dtype=target_dtype)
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


def _fused_rmsnorm_mxfp8_quant_autocast_cuda(
    _keyset,
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    add_residual: bool,
    write_y: bool,
    dual_axis: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
        res_c = (
            residual.to(dtype=dt)
            if (add_residual and residual.is_cuda and residual.dtype == torch.float32)
            else residual
        )
        return _fused_rmsnorm_mxfp8_quant_v1._opoverload(
            x_c, res_c, weight, eps, add_residual, write_y, dual_axis
        )


_fused_rmsnorm_mxfp8_quant_v1._lib.impl(
    _fused_rmsnorm_mxfp8_quant_v1._name,
    _fused_rmsnorm_mxfp8_quant_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


@torch.library.custom_op("gb300_lab::rmsnorm_bwd_multi_v1", mutates_args=())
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

    # Pure PyTorch reference fallback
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
    return (
        torch.empty(x.shape, device=x.device, dtype=x.dtype),
        torch.empty(weight.shape, device=weight.device, dtype=weight.dtype),
    )


def _rmsnorm_bwd_multi_autocast_cuda(
    _keyset,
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
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
        return _rmsnorm_bwd_multi_v1._opoverload(
            x_c, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum
        )


_rmsnorm_bwd_multi_v1._lib.impl(
    _rmsnorm_bwd_multi_v1._name,
    _rmsnorm_bwd_multi_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


def fused_rmsnorm_mxfp8_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    write_y: bool = False,
    dual_axis: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convenience wrapper returning `(y_out, rstd, q_row, s_row, q_col_t, s_col)`."""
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
    """Convenience wrapper returning `(x_sum, y_out, rstd, q_row, s_row, q_col_t, s_col)`."""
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
# Autograd Functions:
#   1. _FusedRMSNormSharedQKVMXFP8Fn        (norm1 -> 1x quant -> wq, wk, wv + 3/4-way bwd)
#   2. _FusedAddRMSNormLinearMXFP8Fn        (norm2.add_norm -> w1, standalone P0-K3)
#   3. _FusedAddRMSNormReLU2MLPMXFP8Fn      (norm2.add_norm -> w1 -> ReLU^2 -> w2, stacked P0-K2+K3)
# =============================================================================


class _FusedRMSNormSharedQKVMXFP8Fn(torch.autograd.Function):
    """Fused `RMSNorm` + 1x Shared Dual-Axis MXFP8 Quant -> `wq, wk, wv` (+ optional BF16 `h` for GDN2/FiLM).

    Eliminates 2x duplicate QKV quantizations, 2x duplicate saved `h_col_t` activations,
    BF16 `h` round-trip (when `return_y=False`), and 2-3x eager `dx` additions in backward.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,         # [M, D]
        norm_w: torch.Tensor,       # [D]
        wq: torch.Tensor,           # [Nq, D]
        wk: torch.Tensor,           # [Nk, D]
        wv: torch.Tensor,           # [Nv, D]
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


class _FusedAddRMSNormLinearMXFP8Fn(torch.autograd.Function):
    """Fused `x_sum = x + res; h2 = RMSNorm(x_sum); out = w1(h2)` without materializing BF16 `h2`."""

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
    """Stacked P0-K2 + P0-K3: `x_sum = x + res; mlp_out = w2(relu^2(w1(RMSNorm(x_sum))))`.

    Zero BF16 `h2`, zero BF16 `a`, zero BF16 `dh_pre` materialized in HBM!
    """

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


# =============================================================================
# Post-QKV Mixer Helpers (Exact Parity with FlashAttention3D / GDN2 / HyenaND3D)
# =============================================================================


def _fa3d_post_qkv(
    mixer: FlashAttention3D,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    L: int,
    thw: tuple[int, int, int] | None,
    is_5d: bool,
    is_causal: bool | None = None,
    attn_mask: torch.Tensor | None = None,
    n_prefix_tokens: int = 0,
    return_kv: bool = False,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
) -> Any:
    """Execute post-QKV path of `FlashAttention3D` (delegating to `_forward_from_qkv` if patched by M2!)."""
    q = q_flat.view(B, L, mixer.n_heads, mixer.head_dim)
    k = k_flat.view(B, L, mixer.n_kv_heads, mixer.head_dim)
    v = v_flat.view(B, L, mixer.n_kv_heads, mixer.head_dim)

    custom_post = getattr(mixer, "_forward_from_qkv", None)
    if custom_post is not None:
        return custom_post(
            q,
            k,
            v,
            B=B,
            L=L,
            thw=thw,
            is_5d=is_5d,
            is_causal=is_causal,
            attn_mask=attn_mask,
            n_prefix_tokens=n_prefix_tokens,
            return_kv=return_kv,
            v0_resid=v0_resid,
            v_resid_lambda=v_resid_lambda,
        )

    use_triton = (mixer.backend != "pytorch") and _HAS_TRITON and q.is_cuda
    if mixer.use_3d_rope:
        assert thw is not None
        cos, sin = mixer._get_rope(thw, q.device, t_offset=0)
        q = _apply_norm_and_3d_rope(q, mixer.q_norm_w, cos, sin, mixer.rms_norm_eps, use_triton, n_prefix_tokens)
        k = _apply_norm_and_3d_rope(k, mixer.k_norm_w, cos, sin, mixer.rms_norm_eps, use_triton, n_prefix_tokens)
    elif mixer.use_qk_norm:
        q = _apply_norm_and_3d_rope(q, mixer.q_norm_w, None, None, mixer.rms_norm_eps, use_triton)
        k = _apply_norm_and_3d_rope(k, mixer.k_norm_w, None, None, mixer.rms_norm_eps, use_triton)

    if v0_resid is not None:
        if v_resid_lambda is None:
            v = (0.5 * v.float() + 0.5 * v0_resid.float()).to(v.dtype)
        else:
            if isinstance(v_resid_lambda, torch.Tensor):
                lam = torch.sigmoid(v_resid_lambda.float())
                if lam.ndim == 0:
                    lam = lam.view(1, 1, 1, 1)
                elif lam.ndim == 1:
                    if lam.shape[0] == mixer.n_kv_heads:
                        lam = lam.view(1, 1, mixer.n_kv_heads, 1)
                    elif lam.shape[0] == 1:
                        lam = lam.view(1, 1, 1, 1)
                    else:
                        raise ValueError(
                            f"v_resid_lambda 1D length {lam.shape[0]} must be 1 or n_kv_heads={mixer.n_kv_heads}"
                        )
            else:
                lam = torch.sigmoid(
                    torch.tensor(float(v_resid_lambda), device=v.device, dtype=torch.float32)
                ).view(1, 1, 1, 1)
            v = ((1.0 - lam) * v.float() + lam * v0_resid.float()).to(v.dtype)

    causal_flag = mixer.is_causal if is_causal is None else bool(is_causal)
    attn_out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=attn_mask,
        is_causal=causal_flag and attn_mask is None,
        enable_gqa=mixer.enable_gqa,
    )
    attn_out = attn_out.transpose(1, 2).reshape(B, L, mixer.d_attn)
    out = mixer.wo(attn_out) if mixer.wo is not None else attn_out
    if is_5d:
        assert thw is not None
        out_dim = mixer.d_model if mixer.wo is not None else mixer.d_attn
        out = out.view(B, thw[0], thw[1], thw[2], out_dim)
    if return_kv:
        return out, (k, v)
    return out


def _gdn2_post_qkv(
    mixer: FrameChunkGatedDeltaNet2,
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
) -> torch.Tensor:
    """Execute post-QKV path of `FrameChunkGatedDeltaNet2` (mirrors `gdn2.py:1398-1535`)."""
    custom_post = getattr(mixer, "_forward_from_qkv", None)
    if custom_post is not None:
        return custom_post(
            x_flat, q_flat, k_flat, v_flat, B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=n_prefix_tokens
        )

    T, H_sp, W_sp = thw
    N = H_sp * W_sp
    R = int(n_prefix_tokens)
    C_in = x_flat.shape[-1]

    q_all = q_flat.view(B, L, mixer.n_heads, mixer.head_dim)
    k_all = k_flat.view(B, L, mixer.n_heads, mixer.head_dim)
    v_all = v_flat.view(B, L, mixer.n_heads, mixer.head_dim)

    if R > 0:
        q_pre_raw = q_all[:, :R]
        k_pre_raw = k_all[:, :R]
        v_pre = v_all[:, :R]
        q_sp_raw = q_all[:, R:]
        k_sp_raw = k_all[:, R:]
        v_sp = v_all[:, R:]
        x_sp = x_flat[:, R:].view(B, T, N, C_in)
    else:
        q_pre_raw = k_pre_raw = v_pre = None
        q_sp_raw, k_sp_raw, v_sp = q_all, k_all, v_all
        x_sp = x_flat.view(B, T, N, C_in)

    compiled_prologue = getattr(mixer, "_compiled_gates_and_salience", None)
    if compiled_prologue is not None:
        a_t, sb_t, w_t, sqrt_pi = compiled_prologue(
            x_flat,
            mixer.gate_down.weight,
            mixer.gate_up.weight,
            mixer.gate_up.bias,
            mixer.vis_proj.weight,
            mixer.vis_proj.bias,
            mixer.salience_proj.weight,
            mixer.salience_proj.bias,
            T,
            N,
            R,
            mixer.n_heads,
            mixer.head_dim,
            bool(mixer.pin_t0_vis),
            None,
        )
    else:
        x_pool = x_sp.mean(dim=2)
        raw_g = mixer.gate_up(F.silu(mixer.gate_down(x_pool))).view(B, T, mixer.n_heads, 3, mixer.head_dim).float()
        a_t = torch.sigmoid(raw_g[:, :, :, 0, :])
        sb_base = torch.sqrt(2.0 * torch.sigmoid(raw_g[:, :, :, 1, :]))
        w_base = torch.sigmoid(raw_g[:, :, :, 2, :])

        vis = torch.sigmoid(mixer.vis_proj(x_pool).float()).view(B, T, 1, 1)
        if mixer.pin_t0_vis and T > 0:
            if T > 1:
                vis = torch.cat([torch.ones((B, 1, 1, 1), device=vis.device, dtype=torch.float32), vis[:, 1:]], dim=1)
            else:
                vis = torch.ones((B, 1, 1, 1), device=vis.device, dtype=torch.float32)

        sb_t = vis * sb_base
        w_t = vis * w_base

        sal_all = mixer.salience_proj(x_flat)
        sal_logits = (sal_all[:, R:] if R > 0 else sal_all).view(B, T, N, mixer.n_heads).float()
        pi = torch.softmax(sal_logits, dim=2)
        sqrt_pi = torch.sqrt(pi.clamp_min(1e-12))

    use_triton = (
        (mixer.backend != "pytorch")
        and _HAS_TRITON
        and q_sp_raw.is_cuda
        and q_sp_raw.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (mixer.head_dim % 2 == 0)
    )
    if mixer.use_2d_rope:
        cos, sin = mixer._get_rope(thw, x_flat.device, t_offset=0)
    else:
        cos = sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

    if use_triton:
        q_f, k_w, v_w, _rq, _rk = _gdn2_qkv_prep_v1_fwd_op(
            q_sp_raw, k_sp_raw, v_sp, sqrt_pi, cos, sin, T, N, mixer.use_2d_rope
        )
    else:
        from second_opt.vos.attention_3d import apply_3d_rope_pytorch

        q_sp = F.normalize(F.silu(q_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
        k_sp = F.normalize(F.silu(k_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
        if mixer.use_2d_rope:
            q_sp = apply_3d_rope_pytorch(q_sp, cos, sin)
            k_sp = apply_3d_rope_pytorch(k_sp, cos, sin)
        q_f = q_sp.view(B, T, N, mixer.n_heads, mixer.head_dim).permute(0, 1, 3, 2, 4).contiguous()
        k_f = k_sp.view(B, T, N, mixer.n_heads, mixer.head_dim).permute(0, 1, 3, 2, 4).contiguous()
        v_f = v_sp.view(B, T, N, mixer.n_heads, mixer.head_dim).permute(0, 1, 3, 2, 4).contiguous()
        spi_bth = sqrt_pi.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f.dtype)
        k_w = k_f * spi_bth
        v_w = v_f * spi_bth

    k_w_t = k_w.transpose(-1, -2)
    G = torch.matmul(k_w_t, k_w)
    U = torch.matmul(k_w_t, v_w)

    eff_init = None
    if R > 0:
        assert q_pre_raw is not None and k_pre_raw is not None and v_pre is not None
        q_pre = F.normalize(F.silu(q_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
        k_pre = F.normalize(F.silu(k_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
        kp = k_pre.permute(0, 2, 1, 3)
        vp = v_pre.permute(0, 2, 1, 3)
        eff_init = torch.matmul(kp.float().transpose(-1, -2), vp.float()) / float(R)
    else:
        q_pre = None

    nf = mixer.n_fwd_heads if (mixer.bidirectional and T > 1) else mixer.n_heads
    if use_triton:
        S_all, S_final = triton_gdn2_state_scan(G, U, a_t, sb_t, w_t, init_state=eff_init, n_fwd_heads=nf)
    else:
        if nf < mixer.n_heads:
            G_in = torch.cat([G[:, :, :nf], G[:, :, nf:].flip(1)], dim=2)
            U_in = torch.cat([U[:, :, :nf], U[:, :, nf:].flip(1)], dim=2)
            a_in = torch.cat([a_t[:, :, :nf], a_t[:, :, nf:].flip(1)], dim=2)
            sb_in = torch.cat([sb_t[:, :, :nf], sb_t[:, :, nf:].flip(1)], dim=2)
            w_in = torch.cat([w_t[:, :, :nf], w_t[:, :, nf:].flip(1)], dim=2)
            S_scan, S_final = gdn2_state_scan_pytorch(G_in, U_in, a_in, sb_in, w_in, init_state=eff_init)
            S_all = torch.cat([S_scan[:, :, :nf], S_scan[:, :, nf:].flip(1)], dim=2)
        else:
            S_all, S_final = gdn2_state_scan_pytorch(G, U, a_t, sb_t, w_t, init_state=eff_init)

    o_mem = torch.matmul(q_f, S_all)
    if R > 0:
        assert q_pre is not None and v_pre is not None
        qp = q_pre.permute(0, 2, 1, 3)
        vp = v_pre.permute(0, 2, 1, 3)
        o_pre_mem = torch.matmul(qp, S_final.to(dtype=qp.dtype))
        o_pre_4d = mixer._head_rms_norm(
            o_pre_mem.float() + mixer.d_skip.float().view(1, mixer.n_heads, 1, 1) * vp.float()
        ).to(dtype=qp.dtype).permute(0, 2, 1, 3).contiguous()
    else:
        o_pre_4d = o_mem.new_empty(0)

    if use_triton:
        o_flat_4d, _ = _gdn2_out_norm_skip_v1_fwd_op(
            o_mem, v_sp, o_pre_4d, mixer.o_norm_w, mixer.d_skip, mixer.rms_norm_eps, R
        )
        o_flat = o_flat_4d.reshape(B, R + T * N, mixer.d_attn)
    else:
        v_f = v_sp.view(B, T, N, mixer.n_heads, mixer.head_dim).permute(0, 1, 3, 2, 4)
        skip_s = mixer.d_skip.float().view(1, 1, mixer.n_heads, 1, 1)
        o_sp = mixer._head_rms_norm(o_mem.float() + skip_s * v_f.float()).to(dtype=o_mem.dtype)
        o_sp = o_sp.permute(0, 1, 3, 2, 4).reshape(B, T * N, mixer.d_attn)
        o_flat = torch.cat([o_pre_4d.reshape(B, R, mixer.d_attn), o_sp], dim=1) if R > 0 else o_sp

    out = mixer.wo(o_flat) if mixer.wo is not None else o_flat
    if is_5d:
        out_dim = mixer.d_model if mixer.wo is not None else mixer.d_attn
        out = out.view(B, T, H_sp, W_sp, out_dim)
    return out


def _hyena_post_qkv(
    mixer: HyenaND3D,
    h_5d: torch.Tensor | None,
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    *,
    prompt_mask: torch.Tensor | None = None,
    conditioning: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute post-QKV path of `HyenaND3D` (mirrors `hyena_nd.py:5184-5330`)."""
    custom_post = getattr(mixer, "_forward_from_qkv", None)
    if custom_post is not None:
        return custom_post(
            h_5d, q_proj, k_proj, v_proj, prompt_mask=prompt_mask, conditioning=conditioning
        )

    B, T, H, W, C = q_proj.shape
    use_triton = mixer._use_triton(q_proj)
    if mixer.film_mode == "none":
        cond = None
    else:
        assert h_5d is not None
        cond = mixer._resolve_conditioning(h_5d, conditioning, prompt_mask, None)

    if use_triton:
        if mixer.short_conv_mode == "3d":
            assert mixer.short_conv is not None
            q, k, v = _hyena_dwconv3d_qkv_fwd_op(
                q_proj, k_proj, v_proj, mixer.short_conv.weight, mixer.causal_temporal
            )
        elif mixer.short_conv_mode == "spatial_2d":
            assert mixer.short_conv is not None
            q, k, v = _hyena_dwconv2d_qkv_fwd_op(q_proj, k_proj, v_proj, mixer.short_conv.weight)
        elif mixer.short_conv_mode == "separable":
            assert mixer.short_conv is not None and mixer.short_conv_t is not None
            qs, ks, vs = _hyena_dwconv2d_qkv_fwd_op(q_proj, k_proj, v_proj, mixer.short_conv.weight)
            q, k, v = _hyena_dwconv1d_t_qkv_fwd_op(
                qs, ks, vs, mixer.short_conv_t.weight, mixer.causal_temporal
            )
        else:
            q, k, v = q_proj, k_proj, v_proj
        z, _, _ = _hyena_inner_gate_fwd_op(q, k, mixer.in_norm_w, mixer.rms_norm_eps)
    else:
        if mixer.short_conv_mode == "none":
            q = q_proj.movedim(-1, 1).contiguous()
            k = k_proj.movedim(-1, 1).contiguous()
            v = v_proj.movedim(-1, 1).contiguous()
            qkv_dtype = q.dtype
        else:
            assert mixer.short_conv is not None
            qkv = torch.cat((q_proj, k_proj, v_proj), dim=-1).movedim(-1, 1).contiguous()
            if mixer.short_conv_mode == "3d":
                if mixer.causal_temporal:
                    qkv = F.pad(qkv, (0, 0, 0, 0, 2, 0))
                qkv = mixer.short_conv(qkv)
            elif mixer.short_conv_mode == "spatial_2d":
                qkv = mixer.short_conv(qkv)
            else:
                assert mixer.short_conv_t is not None
                qkv = mixer.short_conv(qkv)
                if mixer.causal_temporal:
                    qkv = F.pad(qkv, (0, 0, 0, 0, 2, 0))
                qkv = mixer.short_conv_t(qkv)
            q, k, v = qkv.chunk(3, dim=1)
            qkv_dtype = qkv.dtype
        q_hat = F.normalize(q.float(), p=2.0, dim=1, eps=1e-12)
        z = mixer._rmsnorm_cf_pytorch(q_hat * F.silu(k.float()), mixer.in_norm_w, mixer.rms_norm_eps).to(qkv_dtype)

    if mixer.spatial_temporal_mode != "3d":
        assert mixer.temporal_kernel is not None
        kern_blh, coords = mixer.kernel_gen((1, H, W), conditioning=cond, use_triton=use_triton)
        kern_hw = mixer.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_triton).squeeze(2)
        kern_t = mixer.temporal_kernel(
            T, conditioning=cond, causal=mixer.causal_temporal, out_dtype=z.dtype
        )
        if use_triton:
            h_hw = _hyena_fftconv2d_v1_fwd_op(
                z, kern_hw, mixer.shortcut, H - 1, W - 1, mixer.save_fft_cache
            )
        else:
            k_exp = (
                kern_hw
                if mixer.kernel_group_size == 1
                else kern_hw.repeat_interleave(mixer.kernel_group_size, dim=1)
            )
            fft_hw = (2 * H, 2 * W)
            fx = torch.fft.rfft2(z.float(), s=fft_hw, dim=(3, 4))
            fk = torch.fft.rfft2(k_exp.float(), s=fft_hw, dim=(2, 3)).unsqueeze(2)
            h_full = torch.fft.irfft2(fx * fk, s=fft_hw, dim=(3, 4))
            h_hw = (
                h_full[:, :, :, H - 1 : 2 * H - 1, W - 1 : 2 * W - 1]
                + mixer.shortcut.float().view(1, C, 1, 1, 1) * z.float()
            ).to(z.dtype)
        if use_triton and T <= 32:
            h_tot = _hyena_conv1d_t_v1_fwd_op(
                h_hw, kern_t, mixer.temporal_kernel.shortcut_t, mixer.causal_temporal
            )
        else:
            h_tot = mixer._conv1d_t_pytorch(
                h_hw, kern_t, mixer.temporal_kernel.shortcut_t, mixer.causal_temporal, mixer.kernel_group_size
            )
        if use_triton:
            y_blh, _ = _hyena_outer_gate_fwd_op(
                h_tot, h_tot, v, mixer.shortcut, mixer.out_norm_w, mixer.rms_norm_eps, False
            )
        else:
            y_cf = mixer._rmsnorm_cf_pytorch(
                torch.sigmoid(v.float()) * h_tot.float(), mixer.out_norm_w, mixer.rms_norm_eps
            ).to(z.dtype)
            y_blh = y_cf.movedim(1, -1).contiguous()
    else:
        kern_blh, coords = mixer.kernel_gen((T, H, W), conditioning=cond, use_triton=use_triton)
        kern_bhl = mixer.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_triton)
        if mixer.causal_temporal:
            kern_bhl = kern_bhl[:, :, T - 1 :, :, :].contiguous()
            crop_t, crop_h, crop_w = 0, H - 1, W - 1
        else:
            crop_t, crop_h, crop_w = T - 1, H - 1, W - 1
        if use_triton and (2 * T) <= 64:
            chunk = mixer.fft_chunk_size
            if chunk == 0:
                if kern_bhl.shape[0] == B and B > 1 and (B * C * T * H * W) >= 8_000_000:
                    chunk = -1
                elif (H >= 128 or W >= 128) and C > 128 and mixer.kernel_group_size == 1:
                    chunk = 128
            h_conv = _hyena_fftconv3d_fwd_op(
                z, kern_bhl, crop_t, crop_h, crop_w, chunk, mixer.save_fft_cache
            )
        else:
            k_exp = (
                kern_bhl
                if mixer.kernel_group_size == 1
                else kern_bhl.repeat_interleave(mixer.kernel_group_size, dim=1)
            )
            fft_shape = (2 * T, 2 * H, 2 * W)
            fx = torch.fft.rfftn(z.float(), s=fft_shape, dim=(2, 3, 4))
            fk = torch.fft.rfftn(k_exp.float(), s=fft_shape, dim=(2, 3, 4))
            h_full = torch.fft.irfftn(fx * fk, s=fft_shape, dim=(2, 3, 4))
            h_conv = h_full[
                :, :, crop_t : crop_t + T, crop_h : crop_h + H, crop_w : crop_w + W
            ].to(z.dtype)
        if use_triton:
            y_blh, _ = _hyena_outer_gate_fwd_op(
                h_conv, z, v, mixer.shortcut, mixer.out_norm_w, mixer.rms_norm_eps, True
            )
        else:
            h_tot = h_conv + mixer.shortcut.to(z.dtype).view(1, C, 1, 1, 1) * z
            y_cf = mixer._rmsnorm_cf_pytorch(
                torch.sigmoid(v.float()) * h_tot.float(), mixer.out_norm_w, mixer.rms_norm_eps
            ).to(z.dtype)
            y_blh = y_cf.movedim(1, -1).contiguous()

    return mixer.wo(y_blh) if mixer.wo is not None else y_blh


# =============================================================================
# Drop-In VOSHybridBlock Subclass & Patcher (NorOKLS-Safe + BF16 Cooldown Safe)
# =============================================================================


class FusedRMSNormMXFP8HybridBlock(VOSHybridBlock):
    """Drop-in `VOSHybridBlock` fusing `(Add+)RMSNorm` + Shared 1x MXFP8 QKV & norm2->MLP.

    - Preserves separate `wq`, `wk`, `wv`, `wo`, `w1`, `w2` `FP8Linear(nn.Linear)` modules
      for 100% `NorOKLS(2048)` / `NorMuon` / `PowerModelEMA` / `state_dict` compatibility.
    - Respects `set_fp8_enabled(model, False)`, `self.fp8_active = False`, eval mode,
      small `M < min_m`, non-MXFP8 recipes, and attached hooks cleanly via automatic fallback.
    """

    @property
    def fp8_active(self) -> bool:
        return bool(getattr(self, "_fp8_active", True))

    @fp8_active.setter
    def fp8_active(self, value: bool) -> None:
        flag = bool(value)
        self._fp8_active = flag
        for mod in self.modules():
            if isinstance(mod, FP8Linear):
                mod.fp8_enabled = flag
            elif isinstance(mod, FusedReLU2MXFP8MLP):
                mod.fp8_active = flag

    _fuse_norm2: bool = True

    def _can_use_fused_qkv(
        self,
        x: torch.Tensor,
        M: int,
        *,
        thw: tuple[int, int, int] | None = None,
    ) -> bool:
        if not getattr(self, "fp8_active", True):
            return False
        if not x.is_cuda or self.d_model > 8192 or (self.d_model % 32 != 0):
            return False
        if getattr(self.mixer, "_skip_fused_shared_qkv", False):
            return False
        if getattr(self.mixer, "asym_kv_pool", False):
            eff_thw = thw
            if eff_thw is None and x.ndim == 5:
                eff_thw = (int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
            stride = int(getattr(self.mixer, "asym_kv_stride", 2))
            min_hw = int(getattr(self.mixer, "asym_kv_min_hw", 0))
            asym_active = stride > 1 and (
                eff_thw is None
                or (int(eff_thw[0]) > 1 and min(int(eff_thw[1]), int(eff_thw[2])) >= min_hw)
            )
            if asym_active:
                return False
        if self.kind == "Y" and not hasattr(self.mixer, "_forward_from_qkv"):
            return False
        if _has_module_hooks(self.norm1) or _has_module_hooks(self.mixer):
            return False
        wq = getattr(self.mixer, "wq", None)
        wk = getattr(self.mixer, "wk", None)
        wv = getattr(self.mixer, "wv", None)
        if not (isinstance(wq, FP8Linear) and isinstance(wk, FP8Linear) and isinstance(wv, FP8Linear)):
            return False
        if wq.bias is not None or wk.bias is not None or wv.bias is not None:
            return False
        if wq.fp8_cfg.recipe != "mxfp8" or wk.fp8_cfg.recipe != "mxfp8" or wv.fp8_cfg.recipe != "mxfp8":
            return False
        if _has_module_hooks(wq) or _has_module_hooks(wk) or _has_module_hooks(wv):
            return False
        return wq._can_use_fp8(x, M) and wk._can_use_fp8(x, M) and wv._can_use_fp8(x, M)

    def _can_use_fused_norm2_w1(self, x: torch.Tensor, M: int) -> tuple[bool, bool]:
        """Returns `(can_fuse_norm2_w1, can_also_fuse_relu2_w2)`."""
        if not getattr(self, "fp8_active", True) or not getattr(self, "_fuse_norm2", True):
            return False, False
        if not x.is_cuda or self.d_model > 8192 or (self.d_model % 32 != 0):
            return False, False
        if not isinstance(self.mlp, VOSMLP) or self.mlp.w3 is not None:
            return False, False
        if getattr(self.mlp, "_skip_fused_norm2_mxfp8", False):
            return False, False
        if _has_module_hooks(self.norm2) or _has_module_hooks(self.mlp):
            return False, False
        w1 = self.mlp.w1
        w2 = self.mlp.w2
        if not isinstance(w1, FP8Linear) or w1.fp8_cfg.recipe != "mxfp8" or _has_module_hooks(w1):
            return False, False
        if not w1._can_use_fp8(x, M):
            return False, False
        can_full_mlp = (
            isinstance(self.mlp, FusedReLU2MXFP8MLP)
            and getattr(self.mlp, "fp8_active", True)
            and isinstance(w2, FP8Linear)
            and w2.fp8_cfg.recipe == "mxfp8"
            and not _has_module_hooks(w2)
            and w2._can_use_fp8(x, M)
        )
        return True, can_full_mlp

    def _run_norm2_mlp(self, x_res: torch.Tensor, mix_out: torch.Tensor) -> torch.Tensor:
        dp = self.drop_path
        orig_shape = x_res.shape
        D = orig_shape[-1]
        M = x_res.numel() // D
        can_n2, can_full = self._can_use_fused_norm2_w1(x_res, M)
        if not can_n2:
            x_sum, h2 = self.norm2.add_norm(x_res, mix_out)
            return x_sum + _drop_path(self.mlp(h2), dp, self.training)

        target_dtype = _resolve_cuda_compute_dtype(x_res)
        x_in = x_res.to(dtype=target_dtype) if (x_res.is_cuda and x_res.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x_res
        r_in = mix_out.to(dtype=x_in.dtype) if mix_out.dtype != x_in.dtype else mix_out
        x_2d = x_in.reshape(M, D).contiguous()
        r_2d = r_in.reshape(M, D).contiguous()
        nw2 = self.norm2.weight if self.norm2.weight.is_contiguous() else self.norm2.weight.contiguous()
        w1c = self.mlp.w1.weight if self.mlp.w1.weight.is_contiguous() else self.mlp.w1.weight.contiguous()
        grad_en = torch.is_grad_enabled()

        if can_full:
            w2c = self.mlp.w2.weight if self.mlp.w2.weight.is_contiguous() else self.mlp.w2.weight.contiguous()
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
            x_sum = x_sum_2d.view(orig_shape)
            mlp_out = mlp_out_2d.view(orig_shape)
            return x_sum + _drop_path(mlp_out, dp, self.training)

        x_sum_2d, h_pre_2d = _FusedAddRMSNormLinearMXFP8Fn.apply(
            x_2d,
            r_2d,
            nw2,
            w1c,
            float(self.norm2.eps),
            bool(grad_en and x_2d.requires_grad),
            bool(grad_en and r_2d.requires_grad),
            bool(grad_en and nw2.requires_grad),
            bool(grad_en and w1c.requires_grad),
        )
        x_sum = x_sum_2d.view(orig_shape)
        h_pre = h_pre_2d.view(*orig_shape[:-1], w1c.shape[0])
        mlp_out = self.mlp.w2(_relu2(h_pre))
        return x_sum + _drop_path(mlp_out, dp, self.training)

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
        """Execute `'G'`, `'Y'`, or `'A'` block directly on flat `[B, R + T*H*W, C]` tokens with P0-K3 fusion.

        Allows `rmsnorm2d_stem_decoder._run_flat_register_block` and `eda7b58` `CorrHyena4DV3` to stack
        cleanly with `patch_trunk_fused_rmsnorm_mxfp8` without bypassing fused norm1/QKV or norm2/MLP!
        """
        if self.kind == "H":
            raise ValueError("forward_flat_registers is only valid for kind in ('G', 'Y', 'A')")
        if (
            (self.kind == "G" and occ_logit is not None and getattr(self, "_gdn2_accepts_occ_freeze", False))
            or (self.kind == "A" and salience_map is not None and getattr(self, "_fa_accepts_salience", False))
        ):
            extra_kw: dict[str, Any] = {}
            if occ_logit is not None:
                extra_kw["occ_logit"] = occ_logit
            if salience_map is not None:
                extra_kw["salience_map"] = salience_map
            return super().forward_flat_registers(
                x_cat,
                grid_thw=grid_thw,
                n_prefix_tokens=n_prefix_tokens,
                prompt_mask=prompt_mask,
                v0_resid=v0_resid,
                return_kv=return_kv,
                **extra_kw,
            )
        dp = self.drop_path
        kv_out: tuple[torch.Tensor, torch.Tensor] | None = None
        B, L, _C = x_cat.shape
        T, H_sp, W_sp = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
        R = int(n_prefix_tokens)
        M = B * L

        if self._can_use_fused_qkv(x_cat, M, thw=(T, H_sp, W_sp)):
            if self.kind == "G":
                assert isinstance(self.mixer, FrameChunkGatedDeltaNet2)
                h_cat, q_f, k_f, v_f = fused_rmsnorm_shared_qkv_mxfp8(
                    x_cat, self.norm1.weight, self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                    eps=self.norm1.eps, return_y=True,
                )
                assert h_cat is not None
                mix_cat_raw = _gdn2_post_qkv(
                    self.mixer, h_cat, q_f, k_f, v_f,
                    B=B, L=L, thw=(T, H_sp, W_sp), is_5d=False, n_prefix_tokens=R,
                )
            elif self.kind == "Y":
                h_cat, q_f, k_f, v_f = fused_rmsnorm_shared_qkv_mxfp8(
                    x_cat, self.norm1.weight, self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                    eps=self.norm1.eps, return_y=True,
                )
                assert h_cat is not None
                mix_cat_raw = self.mixer._forward_from_qkv(
                    h_cat, q_f, k_f, v_f,
                    B=B, L=L, thw=(T, H_sp, W_sp), is_5d=False, n_prefix_tokens=R,
                    prompt_mask=prompt_mask,
                )
            else:
                assert isinstance(self.mixer, FlashAttention3D)
                _, q_f, k_f, v_f = fused_rmsnorm_shared_qkv_mxfp8(
                    x_cat, self.norm1.weight, self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                    eps=self.norm1.eps, return_y=False,
                )
                fa_res = _fa3d_post_qkv(
                    self.mixer, q_f, k_f, v_f,
                    B=B, L=L, thw=(T, H_sp, W_sp), is_5d=False,
                    n_prefix_tokens=R,
                    return_kv=return_kv,
                    v0_resid=v0_resid if self.use_value_resid else None,
                    v_resid_lambda=self.v_resid_logit if (self.use_value_resid and v0_resid is not None) else None,
                )
                if return_kv:
                    mix_cat_raw, kv_out = fa_res
                else:
                    mix_cat_raw = fa_res
        else:
            h_cat = self.norm1(x_cat)
            if self.kind == "G":
                mix_cat_raw = self.mixer(h_cat, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R)
            elif self.kind == "Y":
                mix_cat_raw = self.mixer(
                    h_cat, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R, prompt_mask=prompt_mask
                )
            else:
                fa_kw_r: dict[str, Any] = {"grid_thw": (T, H_sp, W_sp), "n_prefix_tokens": R}
                if self.use_value_resid and v0_resid is not None:
                    fa_kw_r["v0_resid"] = v0_resid
                    fa_kw_r["v_resid_lambda"] = self.v_resid_logit
                if return_kv:
                    mix_cat_raw, kv_out = self.mixer(h_cat, return_kv=True, **fa_kw_r)
                else:
                    mix_cat_raw = self.mixer(h_cat, **fa_kw_r)

        mix_cat = _drop_path(mix_cat_raw, dp, self.training)
        out_cat = self._run_norm2_mlp(x_cat, mix_cat)
        return (out_cat, kv_out) if return_kv else out_cat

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
        # Fallback if vis_gate/occ_logit/salience_map is active or fp8_active is disabled
        if (
            not getattr(self, "fp8_active", True)
            or (self.kind == "G" and self._gdn2_accepts_vis and vis_gate is not None)
            or (self.kind == "G" and occ_logit is not None and getattr(self, "_gdn2_accepts_occ_freeze", False))
            or (self.kind == "A" and salience_map is not None and getattr(self, "_fa_accepts_salience", False))
        ):
            extra_kw: dict[str, Any] = {}
            if occ_logit is not None:
                extra_kw["occ_logit"] = occ_logit
            if salience_map is not None:
                extra_kw["salience_map"] = salience_map
            return super().forward(
                x,
                prompt_mask=prompt_mask,
                conditioning=conditioning,
                registers=registers,
                v0_resid=v0_resid,
                vis_gate=vis_gate,
                return_kv=return_kv,
                **extra_kw,
            )

        dp = self.drop_path
        kv_out: tuple[torch.Tensor, torch.Tensor] | None = None

        if registers is None:
            M = x.numel() // x.shape[-1]
            if self._can_use_fused_qkv(x, M, thw=(int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))):
                if self.kind == "H":
                    assert isinstance(self.mixer, HyenaND3D)
                    need_h = self.mixer.film_mode != "none"
                    h_5d, q_p, k_p, v_p = fused_rmsnorm_shared_qkv_mxfp8(
                        x, self.norm1.weight, self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                        eps=self.norm1.eps, return_y=need_h,
                    )
                    mix_out = _hyena_post_qkv(
                        self.mixer, h_5d, q_p, k_p, v_p, prompt_mask=prompt_mask, conditioning=conditioning
                    )
                elif self.kind == "G":
                    assert isinstance(self.mixer, FrameChunkGatedDeltaNet2)
                    B, T, H_sp, W_sp, C = x.shape
                    x_flat = x.reshape(B, T * H_sp * W_sp, C)
                    h_flat, q_f, k_f, v_f = fused_rmsnorm_shared_qkv_mxfp8(
                        x_flat, self.norm1.weight, self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                        eps=self.norm1.eps, return_y=True,
                    )
                    assert h_flat is not None
                    mix_out = _gdn2_post_qkv(
                        self.mixer, h_flat, q_f, k_f, v_f, B=B, L=T * H_sp * W_sp,
                        thw=(T, H_sp, W_sp), is_5d=True, n_prefix_tokens=0,
                    )
                elif self.kind == "Y":
                    B, T, H_sp, W_sp, C = x.shape
                    L = T * H_sp * W_sp
                    x_flat = x.reshape(B, L, C)
                    h_flat, q_f, k_f, v_f = fused_rmsnorm_shared_qkv_mxfp8(
                        x_flat, self.norm1.weight, self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                        eps=self.norm1.eps, return_y=True,
                    )
                    assert h_flat is not None
                    mix_out = self.mixer._forward_from_qkv(
                        h_flat, q_f, k_f, v_f,
                        B=B, L=L, thw=(T, H_sp, W_sp), is_5d=True, n_prefix_tokens=0,
                        prompt_mask=prompt_mask,
                    )
                else:
                    assert isinstance(self.mixer, FlashAttention3D)
                    B, T, H_sp, W_sp, C = x.shape
                    L = T * H_sp * W_sp
                    x_flat = x.reshape(B, L, C)
                    _, q_f, k_f, v_f = fused_rmsnorm_shared_qkv_mxfp8(
                        x_flat, self.norm1.weight, self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                        eps=self.norm1.eps, return_y=False,
                    )
                    attn_mask = (
                        self._get_block_causal_mask(T, H_sp * W_sp, x.device)
                        if (self.causal_temporal and T > 1)
                        else None
                    )
                    fa_res = _fa3d_post_qkv(
                        self.mixer, q_f, k_f, v_f,
                        B=B, L=L, thw=(T, H_sp, W_sp), is_5d=True,
                        attn_mask=attn_mask, n_prefix_tokens=0,
                        return_kv=return_kv,
                        v0_resid=v0_resid if self.use_value_resid else None,
                        v_resid_lambda=self.v_resid_logit if (self.use_value_resid and v0_resid is not None) else None,
                    )
                    if return_kv:
                        mix_out, kv_out = fa_res
                    else:
                        mix_out = fa_res
            else:
                h = self.norm1(x)
                if self.kind == "H":
                    mix_out = self.mixer(h, prompt_mask=prompt_mask, conditioning=conditioning)
                elif self.kind == "G":
                    mix_out = self.mixer(h)
                elif self.kind == "Y":
                    mix_out = self.mixer(h, prompt_mask=prompt_mask)
                else:
                    fa_kw: dict[str, Any] = {}
                    if self.causal_temporal and h.shape[1] > 1:
                        fa_kw["attn_mask"] = self._get_block_causal_mask(
                            h.shape[1], h.shape[2] * h.shape[3], h.device
                        )
                    if self.use_value_resid and v0_resid is not None:
                        fa_kw["v0_resid"] = v0_resid
                        fa_kw["v_resid_lambda"] = self.v_resid_logit
                    if return_kv:
                        mix_out, kv_out = self.mixer(h, return_kv=True, **fa_kw)
                    else:
                        mix_out = self.mixer(h, **fa_kw)

            mix_out = _drop_path(mix_out, dp, self.training)
            out = self._run_norm2_mlp(x, mix_out)
            return (out, kv_out) if return_kv else out

        # Register-augmented path
        if self.kind == "H":
            M = x.numel() // x.shape[-1]
            if self._can_use_fused_qkv(x, M):
                assert isinstance(self.mixer, HyenaND3D)
                need_h = self.mixer.film_mode != "none"
                h_5d, q_p, k_p, v_p = fused_rmsnorm_shared_qkv_mxfp8(
                    x, self.norm1.weight, self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                    eps=self.norm1.eps, return_y=need_h,
                )
                mix_raw = _hyena_post_qkv(
                    self.mixer, h_5d, q_p, k_p, v_p, prompt_mask=prompt_mask, conditioning=conditioning
                )
            else:
                h = self.norm1(x)
                mix_raw = self.mixer(h, prompt_mask=prompt_mask, conditioning=conditioning)
            mix_out = _drop_path(mix_raw, dp, self.training)
            out = self._run_norm2_mlp(x, mix_out)
            return (out, registers, None) if return_kv else (out, registers)

        B, T, H_sp, W_sp, C = x.shape
        R = registers.shape[1]
        x_cat = torch.cat([registers, x.reshape(B, T * H_sp * W_sp, C)], dim=1)  # (B, R + T*H*W, C)
        flat_res = self.forward_flat_registers(
            x_cat,
            grid_thw=(T, H_sp, W_sp),
            n_prefix_tokens=R,
            prompt_mask=prompt_mask,
            v0_resid=v0_resid,
            return_kv=return_kv,
        )
        if return_kv:
            out_cat, kv_out = flat_res
        else:
            out_cat = flat_res
        x_out = out_cat[:, R:].view(B, T, H_sp, W_sp, C)
        reg_out = out_cat[:, :R]
        return (x_out, reg_out, kv_out) if return_kv else (x_out, reg_out)


def patch_trunk_fused_rmsnorm_mxfp8(
    model: nn.Module,
    *,
    fuse_norm2: bool = True,
) -> dict[str, int]:
    """Patch all `VOSHybridBlock` instances in-place to fuse `(Add+)RMSNorm` + Shared MXFP8 QKV.

    Preserves separate `wq, wk, wv, wo, w1, w2` `FP8Linear` objects & `nn.Parameter` identities
    for 100% `NorOKLS(2048)` / `NorMuon` / `PowerModelEMA` / `state_dict()` compatibility.
    Composes cleanly with `patch_vos_mlp_fused_relu2(model)` in either call order!
    """
    patched = 0
    for mod in model.modules():
        if isinstance(mod, VOSHybridBlock):
            if not isinstance(mod, FusedRMSNormMXFP8HybridBlock):
                mod._orig_hybrid_blk_cls = mod.__class__  # type: ignore[attr-defined]
                mod.__class__ = FusedRMSNormMXFP8HybridBlock
            mod._fp8_active = True  # Preserve existing FP8Linear.fp8_enabled state!
            mod._fuse_norm2 = bool(fuse_norm2)
            patched += 1
    return {"patched": patched}


def unpatch_trunk_fused_rmsnorm_mxfp8(model: nn.Module) -> int:
    """Restore patched `FusedRMSNormMXFP8HybridBlock` instances back to `VOSHybridBlock`."""
    restored = 0
    for mod in model.modules():
        if isinstance(mod, FusedRMSNormMXFP8HybridBlock):
            orig_cls = getattr(mod, "_orig_hybrid_blk_cls", VOSHybridBlock)
            mod.__class__ = orig_cls
            if hasattr(mod, "_orig_hybrid_blk_cls"):
                delattr(mod, "_orig_hybrid_blk_cls")
            restored += 1
    return restored


__all__ = [
    "FusedRMSNormMXFP8HybridBlock",
    "fused_add_rmsnorm_mxfp8_quant",
    "fused_rmsnorm_mxfp8_quant",
    "fused_rmsnorm_shared_qkv_mxfp8",
    "patch_trunk_fused_rmsnorm_mxfp8",
    "rmsnorm_bwd_multi",
    "unpatch_trunk_fused_rmsnorm_mxfp8",
]
