"""P0-K2: Pure Triton 3.9 Fused ReLU^2 + Dual-Axis SWIZZLE_32_4_4 MXFP8 Quantize (fwd + bwd).

Eliminates 16.12 GB/step of BF16 MLP intermediate HBM round-trips (`a = relu^2(h_pre)` in fwd
and `dh_pre = da * 2 * relu(h_pre)` in bwd, 503.8 MB each x 2 x 8 layers on `corrgdn2_v2_2048_l8`)
while preserving `w1` and `w2` as standard `FP8Linear(nn.Linear)` modules (`state_dict`,
`partition_vos_model`, `NorMuon`, `NorOKLS`, `PowerModelEMA`, and `set_fp8_enabled(model, False)`
BF16 cooldown remain 100% intact).

Blackwell (`sm_103`) guardrails enforced:
  - 100% pure Triton 3.9 fixed `128x128` tiling (live FP32 strip <= 32 KB, SMEM << 99 KB).
  - Exact `RCEIL` `float8_e8m0fnu` scaling + `SWIZZLE_32_4_4` layout (zero-padded border tiles).
  - Arbitrary row count `M` handled in-kernel via `R_pad = pad32(M)` with zero extra copies.
  - Every `@torch.library.custom_op` explicitly honors `torch.is_autocast_enabled("cuda")`
    and provides a non-aliasing `register_fake` implementation.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.model import _relu2
from second_opt.vos.fp8_linear import (
    FP8_E4M3_MAX,
    FP8Linear,
    _ceil_div,
    _pad_up,
    _quantize_mxfp8_axis_pytorch,
    quantize_mxfp8_swizzled,
)
from second_opt.vos.models import VOSMLP

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _resolve_cuda_compute_dtype(x: torch.Tensor) -> torch.dtype:
    """Explicit autocast guard: never silently drop to FP32 when CUDA autocast is enabled."""
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _has_module_hooks(mod: nn.Module) -> bool:
    return bool(
        getattr(mod, "_forward_pre_hooks", None)
        or getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_backward_hooks", None)
        or getattr(mod, "_backward_pre_hooks", None)
    )


# =============================================================================
# Triton 3.9 Fused ReLU^2 + Dual-Axis SWIZZLE_32_4_4 MXFP8 Quantize Kernels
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
            a_s = r_s * r_s  # >= 0.0 everywhere
            row_amax = tl.max(a_s, axis=1)  # [128]
            r_i32 = tl.cast(row_amax / FP8_MAX, tl.int32, bitcast=True)
            r_exp = (r_i32 >> 23) & 0xFF
            r_frac = (r_i32 & 0x7FFFFF) != 0
            s_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
            s_f32 = tl.cast(tl.maximum(s_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_s = tl.clamp(a_s / s_f32[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            tl.store(q_row_ptr + r_offs[:, None] * C64 + cs[None, :], q_s, mask=m_out)
            tl.store(s_row_u8_ptr + row_tile_base + swiz_base + s_idx, s_u8)

        # Pass 2: Col-wise 32x1 MXFP8 + transpose + SWIZZLE_32_4_4 (L1-resident re-read of h_ptr)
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


# =============================================================================
# torch.library.custom_op Registrations (Autocast-Aware & FakeTensor Safe)
# =============================================================================


@torch.library.custom_op("gb300_lab::mxfp8_relu2_fwd_quant_v1", mutates_args=())
def _mxfp8_relu2_fwd_quant_v1(
    h_pre: torch.Tensor,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if h_pre.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got shape {tuple(h_pre.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(h_pre)
    hc = h_pre.to(dtype=target_dtype) if h_pre.dtype != target_dtype else h_pre
    hc = hc.contiguous()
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

    # Pure PyTorch reference fallback (CPU or non-Triton)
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


def _mxfp8_relu2_fwd_quant_autocast_cuda(_keyset, h_pre: torch.Tensor, dual_axis: bool):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        h_c = h_pre.to(dtype=dt) if (h_pre.is_cuda and h_pre.dtype == torch.float32) else h_pre
        return _mxfp8_relu2_fwd_quant_v1._opoverload(h_c, dual_axis)


_mxfp8_relu2_fwd_quant_v1._lib.impl(
    _mxfp8_relu2_fwd_quant_v1._name,
    _mxfp8_relu2_fwd_quant_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


@torch.library.custom_op("gb300_lab::mxfp8_relu2_bwd_quant_v1", mutates_args=())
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
    hc = h_pre.to(dtype=target_dtype) if h_pre.dtype != target_dtype else h_pre
    dac = da.to(dtype=target_dtype) if da.dtype != target_dtype else da
    hc = hc.contiguous()
    dac = dac.contiguous()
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


def _mxfp8_relu2_bwd_quant_autocast_cuda(
    _keyset, h_pre: torch.Tensor, da: torch.Tensor, dual_axis: bool
):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        h_c = h_pre.to(dtype=dt) if (h_pre.is_cuda and h_pre.dtype == torch.float32) else h_pre
        da_c = da.to(dtype=dt) if (da.is_cuda and da.dtype == torch.float32) else da
        return _mxfp8_relu2_bwd_quant_v1._opoverload(h_c, da_c, dual_axis)


_mxfp8_relu2_bwd_quant_v1._lib.impl(
    _mxfp8_relu2_bwd_quant_v1._name,
    _mxfp8_relu2_bwd_quant_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


# Public aliases
mxfp8_relu2_fwd_quant = _mxfp8_relu2_fwd_quant_v1
mxfp8_relu2_bwd_quant = _mxfp8_relu2_bwd_quant_v1


# =============================================================================
# Fused ReLU^2 MXFP8 MLP Autograd Function
# =============================================================================


class _FusedReLU2MXFP8MLPFn(torch.autograd.Function):
    """Fused `w2(relu^2(w1(x)))` under Blackwell MXFP8 eliminating BF16 `a` and `dh_pre` HBM round-trips."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,      # [M, K] contiguous bf16/fp32
        w1: torch.Tensor,        # [H, K] contiguous fp32/bf16
        w2: torch.Tensor,        # [K, H] contiguous fp32/bf16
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

            # Fused ReLU^2 + Dual-Axis MXFP8 Quant (ZERO BF16 `a` materialized!)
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

                # Fused ReLU^2 backward + Dual-Axis MXFP8 Quant (ZERO BF16 `dh_pre` materialized!)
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


def fused_relu2_mxfp8_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    """Functional fused MXFP8 `w2(relu^2(w1(x)))` supporting arbitrary leading batch/seq dims."""
    orig_shape = x.shape
    K = orig_shape[-1]
    M = x.numel() // K
    x_2d = x.reshape(M, K).contiguous()
    w1c = w1 if w1.is_contiguous() else w1.contiguous()
    w2c = w2 if w2.is_contiguous() else w2.contiguous()
    grad_en = torch.is_grad_enabled()
    need_dx = bool(grad_en and x_2d.requires_grad)
    need_dw1 = bool(grad_en and w1c.requires_grad)
    need_dw2 = bool(grad_en and w2c.requires_grad)
    y_2d = _FusedReLU2MXFP8MLPFn.apply(x_2d, w1c, w2c, need_dx, need_dw1, need_dw2)
    return y_2d.view(*orig_shape[:-1], w2c.shape[0])


# =============================================================================
# Drop-In VOSMLP Subclass & Patcher (Preserves FP8Linear w1/w2 & BF16 Cooldown)
# =============================================================================


class FusedReLU2MXFP8MLP(VOSMLP):
    """Drop-in VOSMLP subclass executing fused ReLU^2 + MXFP8 quantization when eligible.

    - Preserves `self.w1` and `self.w2` as the exact original `FP8Linear(nn.Linear)` modules.
    - Cleanly falls back to standard `self.w2(_relu2(self.w1(x)))` (BF16 `F.linear`) whenever:
        * `self.fp8_active` is False, OR
        * `set_fp8_enabled(model, False)` flipped `w1.fp8_enabled` / `w2.fp8_enabled` to False, OR
        * `eval()` mode (unless `fp8_eval=True`), CPU, `M < min_m`, non-MXFP8 recipe, or hooks attached.
    """

    fp8_active: bool = True

    def _can_use_fused_relu2_mxfp8(self, x: torch.Tensor, M: int) -> bool:
        if not getattr(self, "fp8_active", True) or self.w3 is not None:
            return False
        w1 = self.w1
        w2 = self.w2
        if not (isinstance(w1, FP8Linear) and isinstance(w2, FP8Linear)):
            return False
        if w1.fp8_cfg.recipe != "mxfp8" or w2.fp8_cfg.recipe != "mxfp8":
            return False
        if _has_module_hooks(w1) or _has_module_hooks(w2):
            return False
        return w1._can_use_fp8(x, M) and w2._can_use_fp8(x, M)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.w3 is not None:
            return super().forward(x)
        if not getattr(self, "fp8_active", True):
            # Explicit BF16 cooldown toggle: bypass FP8Linear even if w1/w2.fp8_enabled was not toggled.
            return F.linear(
                _relu2(F.linear(x, self.w1.weight, self.w1.bias)),
                self.w2.weight,
                self.w2.bias,
            )
        orig_shape = x.shape
        K = orig_shape[-1]
        M = x.numel() // K
        if not self._can_use_fused_relu2_mxfp8(x, M):
            return self.w2(_relu2(self.w1(x)))

        # Honor active CUDA autocast dtype cleanly before entering FP8 quant/GEMM
        target_dtype = _resolve_cuda_compute_dtype(x)
        x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
        return fused_relu2_mxfp8_mlp(x_in, self.w1.weight, self.w2.weight)


def patch_vos_mlp_fused_relu2(model: nn.Module) -> dict[str, int]:
    """Patch all eligible ReLU^2 `VOSMLP` modules in-place to use `FusedReLU2MXFP8MLP`.

    Preserves exact module object identities (`id(mlp)`, `id(mlp.w1)`, `id(mlp.w2)`),
    `nn.Parameter` identities, `state_dict()` keys, `isinstance(mlp, VOSMLP) == True`,
    and `isinstance(mlp.w1, FP8Linear) == True`.
    """
    patched = 0
    skipped = 0
    for mod in model.modules():
        if isinstance(mod, VOSMLP):
            if mod.w3 is not None:
                skipped += 1
                continue
            if not isinstance(mod, FusedReLU2MXFP8MLP):
                mod._orig_vos_mlp_cls = mod.__class__  # type: ignore[attr-defined]
                mod.__class__ = FusedReLU2MXFP8MLP
            mod.fp8_active = True
            patched += 1
    return {"patched": patched, "skipped": skipped}


def unpatch_vos_mlp_fused_relu2(model: nn.Module) -> int:
    """Restore any patched `FusedReLU2MXFP8MLP` instances back to original `VOSMLP`."""
    restored = 0
    for mod in model.modules():
        if isinstance(mod, FusedReLU2MXFP8MLP):
            orig_cls = getattr(mod, "_orig_vos_mlp_cls", VOSMLP)
            mod.__class__ = orig_cls
            if hasattr(mod, "_orig_vos_mlp_cls"):
                delattr(mod, "_orig_vos_mlp_cls")
            restored += 1
    return restored


__all__ = [
    "FusedReLU2MXFP8MLP",
    "fused_relu2_mxfp8_mlp",
    "mxfp8_relu2_bwd_quant",
    "mxfp8_relu2_fwd_quant",
    "patch_vos_mlp_fused_relu2",
    "unpatch_vos_mlp_fused_relu2",
]
