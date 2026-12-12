"""Blackwell (`sm_103`) native FP8 / MXFP8 Linear layer (`torch.nn.functional.scaled_mm` + Triton 3.9).

Implements zero-regression, strictly opt-in FP8/MXFP8 Tensor Core GEMMs for VOS trunk
2D matrix projections (`wq, wk, wv, wo, w1, [w3], w2`) per `docs/fp8_blackwell_spec.md`:

  - Subclasses `nn.Linear` so `isinstance(mod, nn.Linear)` is True everywhere
    (`partition_vos_model`, `NorSqrtKFAC` forward/backward hooks, `PowerModelEMA`,
    `state_dict()` keys/dtypes remain 100% identical to BF16/FP32 `nn.Linear`).
  - Zero weight caching: quantizes `self.weight` on the fly inside `forward()`,
    preventing silent stale weights under in-place `p.data` updates (`NorOKLS`,
    `NorMuon`, `NorSqrtKFAC`, `PowerModelEMA.swap_in()`).
  - Supports two Blackwell native recipes:
      1. `recipe="rowwise"` (default): dynamic per-row FP32 scaling (`ScalingType.RowWise`,
         `SwizzleType.NO_SWIZZLE`) on `float8_e4m3fn` (optional `e5m2` for backward `dY`).
      2. `recipe="mxfp8"`: OCP microscaling `1x32` block scaling (`ScalingType.BlockWise1x32`,
         `SwizzleType.SWIZZLE_32_4_4`) with hardware-exact `RCEIL` `float8_e8m0fnu` scales
         and single-read dual-axis `128x128` Triton quantization (half activation VRAM!).
  - All Triton quantizers are wrapped in `torch.library.custom_op` + `register_fake` for
    clean `torch.compile` / `FakeTensorMode` compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


FP8_E4M3_MAX: float = 448.0
FP8_E5M2_MAX: float = 57344.0


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _pad_up(a: int, mult: int) -> int:
    return _ceil_div(a, mult) * mult


_FP8_TRITON_CK_CACHE: dict[Any, tuple[Any, Any, Any, Any]] = {}
_ENABLE_FP8_FAST_TRITON_LAUNCH: bool = True


def _fp8_has_triton_hooks() -> bool:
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


def _fp8_int_spec_tag(v: int) -> int:
    base = 1 if v == 1 else (2 if (v % 16 == 0) else 0)
    return base | (4 if (v > 0x7FFFFFFF or v < -0x80000000) else 0)


def _fp8_use_eager_fastpath(t: torch.Tensor) -> bool:
    return bool(
        _HAS_TRITON
        and t.is_cuda
        and (not torch.compiler.is_compiling())
        and (type(t) is torch.Tensor or type(t) is nn.Parameter)
    )


def _fp8_fast_triton_launch(
    jit_fn: Any,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
) -> None:
    aligned_16 = all((not isinstance(a, torch.Tensor)) or ((a.data_ptr() & 15) == 0) for a in runtime_args)
    entry = _FP8_TRITON_CK_CACHE.get(cache_key) if (_ENABLE_FP8_FAST_TRITON_LAUNCH and aligned_16) else None
    if entry is not None and not _fp8_has_triton_hooks():
        run_fn, fn_handle, packed_meta, _ck_keepalive = entry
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
    if (
        _ENABLE_FP8_FAST_TRITON_LAUNCH
        and aligned_16
        and ck is not None
        and entry is None
        and not _fp8_has_triton_hooks()
        and not torch.cuda.is_current_stream_capturing()
        and hasattr(ck, "run")
        and hasattr(ck, "function")
        and hasattr(ck, "packed_metadata")
    ):
        # Keep `ck` strongly referenced so its CUmodule (owning `ck.function`) cannot be GC-unloaded!
        _FP8_TRITON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata, ck)


# =============================================================================
# Triton 3.9.0 FP8 RowWise & MXFP8 SWIZZLE_32_4_4 Quantization Kernels
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _fp8_rowwise_quant_and_col_amax_kernel(
        x_ptr,                  # [R, C] bf16/fp32 contiguous
        q_ptr,                  # [R, C] fp8 contiguous
        scale_row_ptr,          # [R] fp32 contiguous
        col_amax_i32_ptr,       # [C] int32 zero-initialized (unused if not COMPUTE_COL_AMAX)
        R, C,
        FP8_MAX: tl.constexpr,
        OUT_IS_E5M2: tl.constexpr,
        COMPUTE_COL_AMAX: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        R64 = tl.full((), R, tl.int64)
        C64 = tl.full((), C, tl.int64)
        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        r_mask = r_offs < R64

        # Pass 1: row amax (+ optional tile col amax atomic_max on non-negative IEEE-754 bits)
        row_amax = tl.zeros((BLOCK_R,), dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C64
            mask = r_mask[:, None] & c_mask[None, :]
            x = tl.load(x_ptr + r_offs[:, None] * C64 + c_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            ax = tl.abs(x)
            row_amax = tl.maximum(row_amax, tl.max(ax, axis=1))
            if COMPUTE_COL_AMAX:
                tile_col_amax = tl.max(ax, axis=0)
                tl.atomic_max(
                    col_amax_i32_ptr + c_offs,
                    tl.cast(tile_col_amax, tl.int32, bitcast=True),
                    mask=c_mask,
                )

        scale_row = tl.maximum(row_amax / FP8_MAX, 1e-12)
        inv_scale = 1.0 / scale_row
        tl.store(scale_row_ptr + r_offs, scale_row, mask=r_mask)

        out_dtype = tl.float8e5 if OUT_IS_E5M2 else tl.float8e4nv
        # Pass 2: quantize rows (L1/L2 resident for C <= 8192!)
        for c0 in range(0, C, BLOCK_C):
            c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C64
            mask = r_mask[:, None] & c_mask[None, :]
            x = tl.load(x_ptr + r_offs[:, None] * C64 + c_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            q = tl.clamp(x * inv_scale[:, None], -FP8_MAX, FP8_MAX).to(out_dtype)
            tl.store(q_ptr + r_offs[:, None] * C64 + c_offs[None, :], q, mask=mask)

    @triton.jit
    def _fp8_rowwise_quant_singlepass_kernel(
        x_ptr,                  # [R, C] bf16/fp32 contiguous (C <= 2048!)
        q_ptr,                  # [R, C] fp8 contiguous
        scale_row_ptr,          # [R] fp32 contiguous
        col_amax_i32_ptr,       # [C] int32 zero-initialized
        R, C,
        ROWS_PER_PROG,          # striped rows per CTA to eliminate atomic_max contention
        FP8_MAX: tl.constexpr,
        OUT_IS_E5M2: tl.constexpr,
        COMPUTE_COL_AMAX: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,  # next_power_of_2(C) <= 2048
    ):
        pid = tl.program_id(0).to(tl.int64)
        R64 = tl.full((), R, tl.int64)
        C64 = tl.full((), C, tl.int64)
        rpp64 = tl.full((), ROWS_PER_PROG, tl.int64)
        c_offs = tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C64
        out_dtype = tl.float8e5 if OUT_IS_E5M2 else tl.float8e4nv

        if COMPUTE_COL_AMAX:
            col_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

        r_start = pid * rpp64
        r_end = tl.minimum(r_start + rpp64, R64)
        r_cur = r_start
        while r_cur < r_end:
            r_offs = r_cur + tl.arange(0, BLOCK_R).to(tl.int64)
            r_mask = r_offs < r_end
            mask = r_mask[:, None] & c_mask[None, :]
            x = tl.load(x_ptr + r_offs[:, None] * C64 + c_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            ax = tl.abs(x)
            row_amax = tl.max(ax, axis=1)
            if COMPUTE_COL_AMAX:
                col_acc = tl.maximum(col_acc, tl.max(ax, axis=0))
            scale_row = tl.maximum(row_amax / FP8_MAX, 1e-12)
            tl.store(scale_row_ptr + r_offs, scale_row, mask=r_mask)
            q = tl.clamp(x / scale_row[:, None], -FP8_MAX, FP8_MAX).to(out_dtype)
            tl.store(q_ptr + r_offs[:, None] * C64 + c_offs[None, :], q, mask=mask)
            r_cur += BLOCK_R

        if COMPUTE_COL_AMAX:
            tl.atomic_max(
                col_amax_i32_ptr + c_offs,
                tl.cast(col_acc, tl.int32, bitcast=True),
                mask=c_mask,
            )

    @triton.jit
    def _fp8_transpose_quant_from_amax_kernel(
        x_ptr,                  # [R, C] bf16/fp32 contiguous
        col_amax_i32_ptr,       # [C] int32 bitcast of fp32 >= 0
        qt_ptr,                 # [C, R] fp8 contiguous
        scale_col_ptr,          # [C] fp32 contiguous (written by pid_r == 0)
        R, C,
        FP8_MAX: tl.constexpr,
        OUT_IS_E5M2: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        R64 = tl.full((), R, tl.int64)
        C64 = tl.full((), C, tl.int64)
        r_offs = pid_r * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        c_offs = pid_c * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        r_mask = r_offs < R64
        c_mask = c_offs < C64

        col_amax = tl.cast(tl.load(col_amax_i32_ptr + c_offs, mask=c_mask, other=0), tl.float32, bitcast=True)
        col_scale = tl.maximum(col_amax / FP8_MAX, 1e-12)
        if pid_r == 0:
            tl.store(scale_col_ptr + c_offs, col_scale, mask=c_mask)

        inv_scale = 1.0 / col_scale
        in_mask = r_mask[:, None] & c_mask[None, :]
        x = tl.load(x_ptr + r_offs[:, None] * C64 + c_offs[None, :], mask=in_mask, other=0.0).to(tl.float32)
        out_dtype = tl.float8e5 if OUT_IS_E5M2 else tl.float8e4nv
        q = tl.clamp(x * inv_scale[None, :], -FP8_MAX, FP8_MAX).to(out_dtype)
        qt = tl.trans(q)
        out_mask = c_mask[:, None] & r_mask[None, :]
        tl.store(qt_ptr + c_offs[:, None] * R64 + r_offs[None, :], qt, mask=out_mask)

    @triton.jit
    def _mxfp8_quant_swizzled_kernel(
        x_ptr,                  # [R, C] bf16 or fp32 contiguous (C % 32 == 0; R arbitrary -> padded in-kernel to R_pad)
        q_row_ptr,              # [R_pad, C] fp8 contiguous (unused if not NEED_ROW)
        s_row_u32_ptr,          # flat uint32 view of [pad128(R_pad), pad4(C // 32)] float8_e8m0fnu
        q_col_t_ptr,            # [C, R_pad] fp8 contiguous (unused if not NEED_COL)
        s_col_u8_ptr,           # flat uint8 view of [pad128(C), pad4(R_pad // 32)] float8_e8m0fnu
        R, R_pad, C,
        num_r_tiles,            # cdiv(R_pad, 128)
        num_c_tiles,            # cdiv(C, 128)
        FP8_MAX: tl.constexpr,
        OUT_IS_E5M2: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        ROUND_FP32: tl.constexpr = True,
    ):
        """High-occupancy single-load `32x128` Dual-Axis MXFP8 quantizer w/ `uint32` `SWIZZLE_32_4_4` row scales."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        tc = tl.program_id(1).to(tl.int64)
        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nr64 = tl.full((), num_r_tiles, tl.int64)
        nc64 = tl.full((), num_c_tiles, tl.int64)

        tr = pid_r32 // 4
        r_sub = pid_r32 % 4
        r_local = tl.arange(0, 32).to(tl.int64)
        c_local = tl.arange(0, 128).to(tl.int64)
        col_swiz_base = (c_local % 32) * 16 + (c_local // 32) * 4

        if pid_r32 * 32 >= R_pad64:
            if NEED_ROW:
                tl.store(
                    s_row_u32_ptr + (tr * nc64 + tc) * 128 + r_local * 4 + r_sub,
                    tl.zeros((32,), dtype=tl.uint32),
                )
            if NEED_COL:
                tl.store(
                    s_col_u8_ptr + (tc * nr64 + tr) * 512 + col_swiz_base + r_sub,
                    tl.zeros((128,), dtype=tl.uint8),
                )
            return

        r_offs = pid_r32 * 32 + r_local
        c_offs = tc * 128 + c_local
        r_in_m = r_offs < R64
        r_out_m = r_offs < R_pad64
        c_m = c_offs < C64
        m_in = r_in_m[:, None] & c_m[None, :]
        m_out = r_out_m[:, None] & c_m[None, :]
        out_dtype = tl.float8e5 if OUT_IS_E5M2 else tl.float8e4nv

        # [ASTRA-P1-9] Round FP32 inputs (ZeRO-1 owner master weights) to BF16 in-register so owner & 7 peers
        # (BF16 all-gather) emit bit-identical MXFP8 E8M0 scales & E4M3 codes (0 extra HBM/comm, no-op for BF16).
        x_raw = tl.load(x_ptr + r_offs[:, None] * C64 + c_offs[None, :], mask=m_in, other=0.0)
        x_f32 = (x_raw.to(tl.bfloat16) if (ROUND_FP32 and x_raw.dtype == tl.float32) else x_raw).to(tl.float32)

        if NEED_ROW:
            x_r3d = tl.reshape(x_f32, (32, 4, 32))
            row_amax = tl.max(tl.abs(x_r3d), axis=2)  # [32, 4]
            r_i32 = tl.cast(row_amax / FP8_MAX, tl.int32, bitcast=True)
            r_exp = (r_i32 >> 23) & 0xFF
            r_frac = (r_i32 & 0x7FFFFF) != 0
            s_r_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
            s_r_f = tl.cast(tl.maximum(s_r_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_r = tl.reshape(tl.clamp(x_r3d / s_r_f[:, :, None], -FP8_MAX, FP8_MAX).to(out_dtype), (32, 128))
            tl.store(q_row_ptr + r_offs[:, None] * C64 + c_offs[None, :], q_r, mask=m_out)
            ev, od = tl.split(tl.reshape(s_r_u8.to(tl.uint32), (32, 2, 2)))
            b0, b2 = tl.split(ev)
            b1, b3 = tl.split(od)
            packed_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
            tl.store(s_row_u32_ptr + (tr * nc64 + tc) * 128 + r_local * 4 + r_sub, packed_u32)

        if NEED_COL:
            xt_f32 = tl.trans(x_f32)  # [128, 32]
            col_amax = tl.max(tl.abs(xt_f32), axis=1)  # [128]
            c_i32 = tl.cast(col_amax / FP8_MAX, tl.int32, bitcast=True)
            c_exp = (c_i32 >> 23) & 0xFF
            c_frac = (c_i32 & 0x7FFFFF) != 0
            s_c_u8 = tl.minimum(c_exp + tl.where(c_frac, 1, 0), 254).to(tl.uint8)
            s_c_f = tl.cast(tl.maximum(s_c_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_c = tl.clamp(xt_f32 / s_c_f[:, None], -FP8_MAX, FP8_MAX).to(out_dtype)
            m_col_out = c_m[:, None] & r_out_m[None, :]
            tl.store(q_col_t_ptr + c_offs[:, None] * R_pad64 + r_offs[None, :], q_c, mask=m_col_out)
            tl.store(s_col_u8_ptr + (tc * nr64 + tr) * 512 + col_swiz_base + r_sub, s_c_u8)


# =============================================================================
# Pure PyTorch Fallback / Reference Quantizers (Also Used for CPU & Unit Tests)
# =============================================================================


def _to_blocked_e8m0_reference(scales_u8: torch.Tensor) -> torch.Tensor:
    """Reference SWIZZLE_32_4_4 blocking matching cuBLASLt §3.1.4.3.2 on `[R, C]` uint8 scales."""
    R, C = scales_u8.shape
    num_r_tiles = _ceil_div(R, 128)
    num_c_tiles = _ceil_div(C, 4)
    R_pad = num_r_tiles * 128
    C_pad = num_c_tiles * 4
    padded = torch.zeros((R_pad, C_pad), device=scales_u8.device, dtype=torch.uint8)
    padded[:R, :C] = scales_u8
    # [num_r_tiles, 4, 32, num_c_tiles, 4] -> [num_r_tiles, num_c_tiles, 32, 4, 4] -> [R_pad, C_pad]
    blocked = (
        padded.view(num_r_tiles, 4, 32, num_c_tiles, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(R_pad, C_pad)
    )
    return blocked.view(torch.float8_e8m0fnu)


def _quantize_mxfp8_axis_pytorch(
    x: torch.Tensor, *, out_is_e5m2: bool = False, round_fp32_to_bf16: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch bit-exact RCEIL E8M0 + SWIZZLE_32_4_4 MXFP8 quantizer along last dim (`C % 32 == 0`)."""
    R, C = x.shape
    fp8_max = FP8_E5M2_MAX if out_is_e5m2 else FP8_E4M3_MAX
    out_dtype = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    # [ASTRA-P1-9] Optional FP32->BF16 rounding matches `_mxfp8_quant_swizzled_kernel` (ZeRO-1 owner == peer parity),
    # while default False preserves exact FP32 reference parity for fused activation quantizers (`fp8_fused.py`).
    xf = (
        x.to(torch.bfloat16).float() if (round_fp32_to_bf16 and x.dtype == torch.float32) else x.float()
    ).view(R, C // 32, 32)
    amax = xf.abs().amax(dim=-1)  # [R, C // 32]
    ratio_i32 = (amax / fp8_max).view(torch.int32)
    exp_biased = (ratio_i32 >> 23) & 0xFF
    has_frac = (ratio_i32 & 0x7FFFFF) != 0
    e8m0_u8 = torch.clamp(exp_biased + has_frac.to(torch.int32), max=254).to(torch.uint8)
    scale_f32 = (torch.clamp(e8m0_u8.to(torch.int32), min=1) << 23).view(torch.float32)
    q = torch.clamp(xf / scale_f32.unsqueeze(-1), -fp8_max, fp8_max).to(out_dtype).view(R, C)
    s_swiz = _to_blocked_e8m0_reference(e8m0_u8)
    return q, s_swiz


# =============================================================================
# torch.library.custom_op Registrations (torch.compile & FakeTensorMode Safe)
# =============================================================================


@torch.library.custom_op("second_opt::fp8_rowwise_quant_v1", mutates_args=())
def _fp8_rowwise_quant_v1(
    x: torch.Tensor,
    out_is_e5m2: bool,
    compute_col_amax: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    R, C = xc.shape
    out_dtype = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    fp8_max = FP8_E5M2_MAX if out_is_e5m2 else FP8_E4M3_MAX

    if _HAS_TRITON and xc.is_cuda:
        q = torch.empty((R, C), device=xc.device, dtype=out_dtype)
        scale_row = torch.empty((R,), device=xc.device, dtype=torch.float32)
        if compute_col_amax:
            col_amax_i32 = torch.zeros((C,), device=xc.device, dtype=torch.int32)
        else:
            col_amax_i32 = torch.empty((1,), device=xc.device, dtype=torch.int32)

        if C <= 2048:
            BLOCK_C = triton.next_power_of_2(C)
            BLOCK_R = 8 if BLOCK_C <= 1024 else 4
            if compute_col_amax and R > 2048:
                # Cap CTA count at ~592 (4x B300 SM count) -> 3.6x speedup by eliminating atomic_max contention!
                target_progs = 592
                rows_per_prog = _pad_up(_ceil_div(R, target_progs), BLOCK_R)
            else:
                rows_per_prog = BLOCK_R
            grid = (triton.cdiv(R, rows_per_prog),)
            _fp8_rowwise_quant_singlepass_kernel[grid](
                xc, q, scale_row, col_amax_i32,
                R, C, rows_per_prog,
                FP8_MAX=fp8_max,
                OUT_IS_E5M2=out_is_e5m2,
                COMPUTE_COL_AMAX=compute_col_amax,
                BLOCK_R=BLOCK_R,
                BLOCK_C=BLOCK_C,
                num_warps=4,
            )
        else:
            BLOCK_R = 32 if R >= 4096 else 16
            BLOCK_C = 512
            grid = (triton.cdiv(R, BLOCK_R),)
            _fp8_rowwise_quant_and_col_amax_kernel[grid](
                xc, q, scale_row, col_amax_i32,
                R, C,
                FP8_MAX=fp8_max,
                OUT_IS_E5M2=out_is_e5m2,
                COMPUTE_COL_AMAX=compute_col_amax,
                BLOCK_R=BLOCK_R,
                BLOCK_C=BLOCK_C,
                num_warps=8,
            )
        return q, scale_row.view(R, 1), col_amax_i32

    xf = xc.float()
    row_amax = xf.abs().amax(dim=1, keepdim=True)
    scale_row = torch.clamp(row_amax / fp8_max, min=1e-12)
    q = torch.clamp(xf / scale_row, -fp8_max, fp8_max).to(out_dtype)
    if compute_col_amax:
        col_amax_i32 = xf.abs().amax(dim=0).contiguous().view(torch.int32)
    else:
        col_amax_i32 = torch.empty((1,), device=xc.device, dtype=torch.int32)
    return q, scale_row, col_amax_i32


@_fp8_rowwise_quant_v1.register_fake
def _(x: torch.Tensor, out_is_e5m2: bool, compute_col_amax: bool):
    R, C = x.shape
    out_dtype = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    q = torch.empty((R, C), device=x.device, dtype=out_dtype)
    scale_row = torch.empty((R, 1), device=x.device, dtype=torch.float32)
    col_amax_i32 = torch.empty((C if compute_col_amax else 1,), device=x.device, dtype=torch.int32)
    return q, scale_row, col_amax_i32


@torch.library.custom_op("second_opt::fp8_transpose_quant_v1", mutates_args=())
def _fp8_transpose_quant_v1(
    x: torch.Tensor,
    col_amax_i32: torch.Tensor,
    out_is_e5m2: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    R, C = xc.shape
    out_dtype = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    fp8_max = FP8_E5M2_MAX if out_is_e5m2 else FP8_E4M3_MAX

    if _HAS_TRITON and xc.is_cuda:
        qt = torch.empty((C, R), device=xc.device, dtype=out_dtype)
        scale_col = torch.empty((C,), device=xc.device, dtype=torch.float32)
        BLOCK = 64
        grid = (triton.cdiv(R, BLOCK), triton.cdiv(C, BLOCK))
        _fp8_transpose_quant_from_amax_kernel[grid](
            xc, col_amax_i32.contiguous(), qt, scale_col,
            R, C,
            FP8_MAX=fp8_max,
            OUT_IS_E5M2=out_is_e5m2,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return qt, scale_col.view(C, 1)

    xf = xc.float()
    col_amax = col_amax_i32.contiguous().view(torch.float32)
    col_scale = torch.clamp(col_amax / fp8_max, min=1e-12)
    qt = torch.clamp(xf / col_scale[None, :], -fp8_max, fp8_max).to(out_dtype).t().contiguous()
    return qt, col_scale.view(C, 1)


@_fp8_transpose_quant_v1.register_fake
def _(x: torch.Tensor, col_amax_i32: torch.Tensor, out_is_e5m2: bool):
    R, C = x.shape
    out_dtype = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    return (
        torch.empty((C, R), device=x.device, dtype=out_dtype),
        torch.empty((C, 1), device=x.device, dtype=torch.float32),
    )


def _impl_mxfp8_quant_swizzled(
    x: torch.Tensor,
    out_is_e5m2: bool,
    need_row: bool,
    need_col: bool,
    round_fp32: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    R, C = xc.shape
    R_pad = _pad_up(R, 32)
    out_dtype = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    fp8_max = FP8_E5M2_MAX if out_is_e5m2 else FP8_E4M3_MAX
    dev = xc.device
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)

    if R == 0 or C == 0 or not (need_row or need_col):
        return (
            torch.empty((R_pad, C), device=dev, dtype=out_dtype) if need_row else torch.empty((0,), device=dev, dtype=out_dtype),
            torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=dev, dtype=torch.float8_e8m0fnu) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((C, R_pad), device=dev, dtype=out_dtype) if need_col else torch.empty((0,), device=dev, dtype=out_dtype),
            torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=dev, dtype=torch.float8_e8m0fnu) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )

    if _HAS_TRITON and xc.is_cuda:
        if need_row:
            q_row = torch.empty((R_pad, C), device=dev, dtype=out_dtype)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=dev, dtype=torch.uint8)
        else:
            q_row = torch.empty((0,), device=dev, dtype=out_dtype)
            s_row_u8 = torch.empty((0,), device=dev, dtype=torch.uint8)
        if need_col:
            q_col_t = torch.empty((C, R_pad), device=dev, dtype=out_dtype)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=dev, dtype=out_dtype)
            s_col_u8 = torch.empty((0,), device=dev, dtype=torch.uint8)

        qr_arg = q_row if need_row else q_col_t
        sr_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        qc_arg = q_col_t if need_col else qr_arg
        sc_arg = s_col_u8.view(-1) if need_col else s_row_u8.view(-1)

        mq_args = (xc, qr_arg, sr_u32, qc_arg, sc_arg, R, R_pad, C, num_r_tiles, num_c_tiles)
        mq_kw = {
            "FP8_MAX": fp8_max,
            "OUT_IS_E5M2": bool(out_is_e5m2),
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "ROUND_FP32": bool(round_fp32),
            "num_warps": 4,
        }
        ck_key = (
            "mxfp8_u32_32",
            dev.index,
            xc.dtype,
            bool(out_is_e5m2),
            bool(need_row),
            bool(need_col),
            bool(round_fp32),
            _fp8_int_spec_tag(R),
            _fp8_int_spec_tag(R_pad),
            _fp8_int_spec_tag(C),
            _fp8_int_spec_tag(num_r_tiles),
            _fp8_int_spec_tag(num_c_tiles),
        )
        _fp8_fast_triton_launch(
            _mxfp8_quant_swizzled_kernel,
            ck_key,
            (num_r_tiles * 4, num_c_tiles),
            mq_args,
            mq_kw,
            dev,
        )
        return (
            q_row,
            s_row_u8.view(torch.float8_e8m0fnu),
            q_col_t,
            s_col_u8.view(torch.float8_e8m0fnu),
        )

    x_pad = F.pad(xc, (0, 0, 0, R_pad - R)) if R_pad != R else xc
    if need_row:
        q_row, s_row = _quantize_mxfp8_axis_pytorch(
            x_pad, out_is_e5m2=out_is_e5m2, round_fp32_to_bf16=round_fp32
        )
    else:
        q_row = torch.empty((0,), device=dev, dtype=out_dtype)
        s_row = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
    if need_col:
        q_col_t, s_col = _quantize_mxfp8_axis_pytorch(
            x_pad.t().contiguous(), out_is_e5m2=out_is_e5m2, round_fp32_to_bf16=round_fp32
        )
    else:
        q_col_t = torch.empty((0,), device=dev, dtype=out_dtype)
        s_col = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


@torch.library.custom_op("second_opt::mxfp8_quant_swizzled_v2", mutates_args=())
def _mxfp8_quant_swizzled_v2(
    x: torch.Tensor,
    out_is_e5m2: bool,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_mxfp8_quant_swizzled(x, out_is_e5m2, True, dual_axis, round_fp32=True)


def _exec_mxfp8_quant_swizzled(
    x: torch.Tensor,
    out_is_e5m2: bool = False,
    need_row: bool = True,
    need_col: bool = True,
    round_fp32: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _fp8_use_eager_fastpath(x):
        return _impl_mxfp8_quant_swizzled(x, out_is_e5m2, need_row, need_col, round_fp32=round_fp32)
    return _mxfp8_quant_swizzled_v2(x, out_is_e5m2, need_col)


@_mxfp8_quant_swizzled_v2.register_fake
def _(x: torch.Tensor, out_is_e5m2: bool, dual_axis: bool):
    R, C = x.shape
    R_pad = _pad_up(R, 32)
    out_dtype = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    q_row = torch.empty((R_pad, C), device=x.device, dtype=out_dtype)
    s_row = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=x.device, dtype=torch.float8_e8m0fnu)
    if dual_axis:
        q_col_t = torch.empty((C, R_pad), device=x.device, dtype=out_dtype)
        s_col = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=x.device, dtype=torch.float8_e8m0fnu)
    else:
        q_col_t = torch.empty((0,), device=x.device, dtype=out_dtype)
        s_col = torch.empty((0,), device=x.device, dtype=torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


# Public aliases for direct testing / scripting
quantize_rowwise_fp8 = _fp8_rowwise_quant_v1
transpose_quantize_fp8_from_amax = _fp8_transpose_quant_v1
quantize_mxfp8_swizzled = _mxfp8_quant_swizzled_v2


# =============================================================================
# Fast `torch._scaled_mm_v2` Dispatch Helpers (B1 — Zero Enum/List Packing)
# =============================================================================

_HAS_SCALED_MM_V2: bool = hasattr(torch, "_scaled_mm_v2")
try:
    _MXFP8_RECIPE_INTS: list[int] = [F.ScalingType.BlockWise1x32.value]
    _MXFP8_SWIZ_INTS: list[int] = [F.SwizzleType.SWIZZLE_32_4_4.value]
    _ROWWISE_RECIPE_INTS: list[int] = [F.ScalingType.RowWise.value]
    _ROWWISE_SWIZ_INTS: list[int] = [F.SwizzleType.NO_SWIZZLE.value]
except Exception:  # pragma: no cover
    _HAS_SCALED_MM_V2 = False
    _MXFP8_RECIPE_INTS = []
    _MXFP8_SWIZ_INTS = []
    _ROWWISE_RECIPE_INTS = []
    _ROWWISE_SWIZ_INTS = []


def _mxfp8_scaled_mm_fast(
    a_fp8: torch.Tensor,
    b_fp8_t: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fast MXFP8 `BlockWise1x32` GEMM via `torch._scaled_mm_v2` (falls back to `F.scaled_mm` under compile)."""
    if _HAS_SCALED_MM_V2 and not torch.compiler.is_compiling():
        return torch._scaled_mm_v2(
            a_fp8,
            b_fp8_t,
            [sa],
            _MXFP8_RECIPE_INTS,
            _MXFP8_SWIZ_INTS,
            [sb],
            _MXFP8_RECIPE_INTS,
            _MXFP8_SWIZ_INTS,
            None,
            output_dtype,
            (),
            False,
        )
    return F.scaled_mm(
        a_fp8,
        b_fp8_t,
        sa,
        F.ScalingType.BlockWise1x32,
        sb,
        F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
        output_dtype=output_dtype,
        use_fast_accum=False,
    )


def _rowwise_scaled_mm_fast(
    a_fp8: torch.Tensor,
    b_fp8_t: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fast FP8 `RowWise` GEMM via `torch._scaled_mm_v2` (falls back to `F.scaled_mm` under compile)."""
    if _HAS_SCALED_MM_V2 and not torch.compiler.is_compiling():
        return torch._scaled_mm_v2(
            a_fp8,
            b_fp8_t,
            [sa],
            _ROWWISE_RECIPE_INTS,
            _ROWWISE_SWIZ_INTS,
            [sb],
            _ROWWISE_RECIPE_INTS,
            _ROWWISE_SWIZ_INTS,
            None,
            output_dtype,
            (),
            False,
        )
    return F.scaled_mm(
        a_fp8,
        b_fp8_t,
        sa,
        F.ScalingType.RowWise,
        sb,
        F.ScalingType.RowWise,
        swizzle_a=F.SwizzleType.NO_SWIZZLE,
        swizzle_b=F.SwizzleType.NO_SWIZZLE,
        output_dtype=output_dtype,
        use_fast_accum=False,
    )


# =============================================================================
# Autograd Functions: RowWise FP8 & Blackwell Native MXFP8
# =============================================================================


class _FP8RowwiseLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,      # [M, K] contiguous bf16/fp32
        weight: torch.Tensor,    # [N, K] contiguous fp32/bf16 master
        grad_is_e5m2: bool,
        need_dx: bool,
        need_dw: bool,
    ) -> torch.Tensor:
        N = weight.shape[0]
        need_bwd = bool(need_dx or need_dw)

        with torch.amp.autocast("cuda", enabled=False):
            x_row, sx_row, x_col_amax = _fp8_rowwise_quant_v1(x_2d, False, bool(need_dw))
            w_row, sw_row, w_col_amax = _fp8_rowwise_quant_v1(weight, False, bool(need_dx))
            y = _rowwise_scaled_mm_fast(
                x_row,
                w_row.t(),
                sx_row,
                sw_row.view(1, N),
                output_dtype=torch.bfloat16,
            )

        if need_bwd:
            ctx.save_for_backward(x_2d, weight, x_col_amax, w_col_amax)
            ctx.grad_is_e5m2 = bool(grad_is_e5m2)
        return y

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not (need_dx or need_dw):
            return None, None, None, None, None

        x_2d, weight, x_col_amax, w_col_amax = ctx.saved_tensors
        dy = grad_out.contiguous()
        K = weight.shape[1]
        grad_e5m2 = bool(ctx.grad_is_e5m2)

        dx = None
        dw = None
        with torch.amp.autocast("cuda", enabled=False):
            dy_row, sdy_row, dy_col_amax = _fp8_rowwise_quant_v1(dy, grad_e5m2, need_dw)

            if need_dx:
                w_col_t, sw_col = _fp8_transpose_quant_v1(weight, w_col_amax, False)
                dx = _rowwise_scaled_mm_fast(
                    dy_row,
                    w_col_t.t(),
                    sdy_row,
                    sw_col.view(1, K),
                    output_dtype=torch.bfloat16,
                )
                if dx.dtype != x_2d.dtype:
                    dx = dx.to(x_2d.dtype)

            if need_dw:
                dy_col_t, sdy_col = _fp8_transpose_quant_v1(dy, dy_col_amax, grad_e5m2)
                x_col_t, sx_col = _fp8_transpose_quant_v1(x_2d, x_col_amax, False)
                dw_out_dtype = torch.float32 if weight.dtype == torch.float32 else torch.bfloat16
                dw = _rowwise_scaled_mm_fast(
                    dy_col_t,
                    x_col_t.t(),
                    sdy_col,
                    sx_col.view(1, K),
                    output_dtype=dw_out_dtype,
                )
                if dw.dtype != weight.dtype:
                    dw = dw.to(weight.dtype)

        return dx, dw, None, None, None


class _MXFP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,      # [M, K] contiguous bf16/fp32 (K % 32 == 0; M arbitrary -> padded in-kernel!)
        weight: torch.Tensor,    # [N, K] contiguous fp32/bf16 master (N, K % 32 == 0)
        grad_is_e5m2: bool,
        need_dx: bool,
        need_dw: bool,
    ) -> torch.Tensor:
        M = x_2d.shape[0]
        need_bwd = bool(need_dx or need_dw)

        with torch.amp.autocast("cuda", enabled=False):
            x_row, sx_row, x_col_t, sx_col = _exec_mxfp8_quant_swizzled(x_2d, False, True, bool(need_dw))
            w_row, sw_row, w_col_t, sw_col = _exec_mxfp8_quant_swizzled(weight, False, True, bool(need_dx))
            y = _mxfp8_scaled_mm_fast(
                x_row,
                w_row.t(),
                sx_row,
                sw_row,
                output_dtype=torch.bfloat16,
            )
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)

        if need_bwd:
            ctx.save_for_backward(x_col_t, sx_col, w_col_t, sw_col)
            ctx.x_dtype = x_2d.dtype
            ctx.w_dtype = weight.dtype
            ctx.grad_is_e5m2 = bool(grad_is_e5m2)
        return y

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not (need_dx or need_dw):
            return None, None, None, None, None

        x_col_t, sx_col, w_col_t, sw_col = ctx.saved_tensors
        dy = grad_out.contiguous()
        M = dy.shape[0]
        grad_e5m2 = bool(ctx.grad_is_e5m2)

        dx = None
        dw = None
        with torch.amp.autocast("cuda", enabled=False):
            dy_row, sdy_row, dy_col_t, sdy_col = _exec_mxfp8_quant_swizzled(
                dy, grad_e5m2, need_dx, need_dw
            )

            if need_dx:
                dx = _mxfp8_scaled_mm_fast(
                    dy_row,
                    w_col_t.t(),
                    sdy_row,
                    sw_col,
                    output_dtype=torch.bfloat16,
                )
                if dx.shape[0] != M:
                    dx = dx.narrow(0, 0, M)
                if dx.dtype != ctx.x_dtype:
                    dx = dx.to(ctx.x_dtype)

            if need_dw:
                dw_out_dtype = torch.float32 if ctx.w_dtype == torch.float32 else torch.bfloat16
                dw = _mxfp8_scaled_mm_fast(
                    dy_col_t,
                    x_col_t.t(),
                    sdy_col,
                    sx_col,
                    output_dtype=dw_out_dtype,
                )
                if dw.dtype != ctx.w_dtype:
                    dw = dw.to(ctx.w_dtype)

        return dx, dw, None, None, None


# =============================================================================
# Configuration, FP8Linear(nn.Linear), and Trunk Converters
# =============================================================================


@dataclass(frozen=True)
class FP8Config:
    enabled: bool = True
    recipe: Literal["rowwise", "mxfp8"] = "rowwise"
    min_m: int = 4096
    min_dim: int = 512
    min_in_features: int = 0
    grad_dtype: Literal["e4m3fn", "e5m2"] = "e4m3fn"
    fp8_eval: bool = False

    def __post_init__(self) -> None:
        if self.recipe not in ("rowwise", "mxfp8"):
            raise ValueError(f"Unsupported fp8 recipe={self.recipe!r}; choose 'rowwise' or 'mxfp8'")
        if self.grad_dtype not in ("e4m3fn", "e5m2"):
            raise ValueError(f"Unsupported grad_dtype={self.grad_dtype!r}; choose 'e4m3fn' or 'e5m2'")
        if self.recipe == "mxfp8" and self.grad_dtype != "e4m3fn":
            raise ValueError(
                "MXFP8 (BlockWise1x32) requires grad_dtype='e4m3fn' in PyTorch F.scaled_mm "
                "(E8M0 per-32 block scales already provide full FP32 dynamic range)."
            )
        if int(self.min_in_features) < 0:
            raise ValueError(f"min_in_features must be >= 0, got {self.min_in_features}")

    @property
    def effective_min_dim(self) -> int:
        return max(int(self.min_dim), int(self.min_in_features))


class FP8Linear(nn.Linear):
    """Drop-in nn.Linear subclass running Blackwell FP8/MXFP8 Tensor Core GEMMs on large trunk shapes.

    - Subclasses `nn.Linear` so `isinstance(mod, nn.Linear)` is True everywhere
      (`partition_vos_model`, `NorSqrtKFAC` forward/backward hooks, `state_dict` keys).
    - Keeps exact FP32 master `self.weight` (zero extra parameters or buffers in `state_dict()`).
    - Never caches FP8 weights across steps (100% fresh under `p.data` mutations & `PowerModelEMA`).
    - Automatically falls back to exact `F.linear(x, self.weight, self.bias)` whenever any
      safety/roofline guard triggers (CPU, eval mode, M < min_m, unaligned dims, or cooldown).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        *,
        fp8_cfg: FP8Config | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.fp8_cfg: FP8Config = fp8_cfg if fp8_cfg is not None else FP8Config()
        self.fp8_enabled: bool = bool(self.fp8_cfg.enabled)

    @classmethod
    def from_linear(cls, linear: nn.Linear, fp8_cfg: FP8Config) -> "FP8Linear":
        if linear.bias is not None:
            raise ValueError("FP8Linear only wraps bias=False trunk nn.Linear modules")
        mod = cls.__new__(cls)
        nn.Module.__init__(mod)
        mod.in_features = int(linear.in_features)
        mod.out_features = int(linear.out_features)
        mod._parameters["weight"] = linear.weight  # Preserve exact nn.Parameter object & tags!
        mod._parameters["bias"] = None
        mod.fp8_cfg = fp8_cfg
        mod.fp8_enabled = bool(fp8_cfg.enabled)
        return mod

    def _can_use_fp8(self, x: torch.Tensor, M: int) -> bool:
        if not self.fp8_enabled or self.bias is not None:
            return False
        if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float32):
            return False
        if not self.training and not self.fp8_cfg.fp8_eval:
            return False
        cfg = self.fp8_cfg
        K, N = self.in_features, self.out_features
        if M < cfg.min_m or min(K, N) < cfg.effective_min_dim:
            return False
        if cfg.recipe == "mxfp8":
            # In-kernel R_pad = pad32(M) handles arbitrary M (e.g. M=32784 / 18448 w/ 4 registers) zero-copy!
            if (K % 32 != 0) or (N % 32 != 0):
                return False
        else:
            if (K % 16 != 0) or (N % 16 != 0) or (M % 16 != 0):
                return False
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        K = orig_shape[-1]
        M = x.numel() // K
        if not self._can_use_fp8(x, M):
            return F.linear(x, self.weight, self.bias)

        x_2d = x.reshape(M, K).contiguous()
        w = self.weight if self.weight.is_contiguous() else self.weight.contiguous()
        grad_is_e5m2 = self.fp8_cfg.grad_dtype == "e5m2"
        grad_en = torch.is_grad_enabled()
        need_dx = bool(grad_en and x_2d.requires_grad)
        need_dw = bool(grad_en and w.requires_grad)

        if self.fp8_cfg.recipe == "mxfp8":
            y_2d = _MXFP8LinearFn.apply(x_2d, w, grad_is_e5m2, need_dx, need_dw)
        else:
            y_2d = _FP8RowwiseLinearFn.apply(x_2d, w, grad_is_e5m2, need_dx, need_dw)

        return y_2d.view(*orig_shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        base = super().extra_repr()
        return (
            f"{base}, fp8_recipe={self.fp8_cfg.recipe!r}, min_m={self.fp8_cfg.min_m}, "
            f"grad={self.fp8_cfg.grad_dtype!r}, fp8_enabled={self.fp8_enabled}"
        )


def convert_vos_trunk_to_fp8(
    model: nn.Module,
    cfg: FP8Config,
    *,
    min_in_features: int | None = None,
    include_gmoe: bool = True,
    include_gmoe_proj_merge: bool = False,
) -> dict[str, int]:
    """Surgically replace trunk 2D bias=False nn.Linear modules with FP8Linear in-place.

    Supports ALL Gen 1-6 VOS families (`IsoHyena-FPN`, `PyraHyena-UNETR`, `StreamHyena-Mem`,
    `Hyena-EoMT`, `DeltaGridHyena v1/v1.5/v2`, `HymbaVOS-Parallel`, `DualScale-HyenaFA`,
    `CorrHyena-4D`, `CorrDeltaV4`, `CorrGDN2`) by inspecting every block yielded by
    `iter_matrix_blocks()` while keeping SIREN/FiLM/stems/decoders/norms/heads strictly in BF16/FP32.

    When `min_in_features > 0` (either on `cfg.min_in_features` or via the keyword arg),
    any `nn.Linear` with `in_features < min_in_features` or `out_features < min_in_features`
    is skipped and kept in fast BF16 cuBLAS (e.g. `min_in_features=1024` keeps `dim=512`
    `hi_blocks` in BF16 while converting 100% of `dim=2048` trunk blocks to `MXFP8`).

    MUST be called BEFORE `partition_vos_model()`, `DDP()`, and `ModelEMA`/`PowerModelEMA`.
    """
    from second_opt.vos.attention_3d import FlashAttention3D, MemoryCrossAttention3D
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2
    from second_opt.vos.hyena_nd import HyenaND3D

    resolved_cfg = (
        replace(cfg, min_in_features=int(min_in_features))
        if min_in_features is not None and int(min_in_features) != int(cfg.min_in_features)
        else cfg
    )
    eff_min_dim = resolved_cfg.effective_min_dim

    vos = model.module if hasattr(model, "module") else model
    if hasattr(vos, "_orig_mod"):
        vos = vos._orig_mod

    converted = 0
    skipped = 0

    def _swap_attr(parent: nn.Module, attr: str) -> None:
        nonlocal converted, skipped
        mod = getattr(parent, attr, None)
        if mod is None:
            return
        if isinstance(mod, FP8Linear):
            return
        if (
            isinstance(mod, nn.Linear)
            and mod.bias is None
            and min(mod.in_features, mod.out_features) >= eff_min_dim
        ):
            setattr(parent, attr, FP8Linear.from_linear(mod, resolved_cfg))
            converted += 1
        else:
            skipped += 1

    if hasattr(vos, "iter_matrix_blocks"):
        blocks = [blk for _layer_idx, _prefix, blk in vos.iter_matrix_blocks()]
    else:
        blocks = [vos]

    for blk in blocks:
        # 1. All HyenaND3D / FlashAttention3D / MemoryCrossAttention3D / FrameChunkGatedDeltaNet2 / YaadETTTMemoryBlock children
        for child in blk.children():
            if isinstance(child, (HyenaND3D, FlashAttention3D, MemoryCrossAttention3D, FrameChunkGatedDeltaNet2)) or (
                hasattr(child, "yaad_param_group_tags") and all(hasattr(child, r) for r in ("wq", "wk", "wv", "wo"))
            ):
                for role in ("wq", "wk", "wv", "wo"):
                    _swap_attr(child, role)
            elif type(child).__name__ == "VOSMLP" or (
                hasattr(child, "w1") and hasattr(child, "w2") and isinstance(getattr(child, "w1", None), nn.Linear)
            ):
                for role in ("w1", "w3", "w2"):
                    _swap_attr(child, role)
            elif include_gmoe and (
                type(child).__name__ == "VideoGroupedMoE"
                or (
                    hasattr(child, "proj")
                    and hasattr(child, "merge")
                    and hasattr(child, "shared")
                    and hasattr(child, "experts")
                )
            ):
                # Convert `shared.{fc1,fc2}` (2048->4352->2048, 42.7% of MoE FLOPs) to MXFP8
                # (automatically upgraded to NVFP4 on blocks[0..n-2] by `enable_nvfp4_mlp`).
                # Keep `proj`/`merge` (2048x2048) in lossless cuBLASLt 2CTA BF16 by default
                # (measured 0.11ms/linear faster than Triton MXFP8 on B300 at M=65,568!).
                if include_gmoe_proj_merge:
                    _swap_attr(child, "proj")
                    _swap_attr(child, "merge")
                shared_mod = getattr(child, "shared", None)
                if shared_mod is not None:
                    _swap_attr(shared_mod, "fc1")
                    _swap_attr(shared_mod, "fc2")
        # 2. Direct trunk Linear projections on block (e.g. HymbaVOSBlock.wo, BidirectionalCrossScaleBridge.{w_bu,w_td})
        for attr in ("wo", "w_bu", "w_td"):
            if isinstance(getattr(blk, attr, None), nn.Linear):
                _swap_attr(blk, attr)

    return {"converted": converted, "skipped": skipped}


def convert_to_fp8_linear(
    model: nn.Module,
    recipe: Literal["rowwise", "mxfp8"] = "rowwise",
    *,
    min_m: int = 4096,
    min_dim: int = 512,
    min_in_features: int = 0,
    grad_dtype: Literal["e4m3fn", "e5m2"] = "e4m3fn",
    fp8_eval: bool = False,
    cfg: FP8Config | None = None,
    include_gmoe: bool = True,
) -> dict[str, int]:
    """Convenience entrypoint wrapping `convert_vos_trunk_to_fp8(model, cfg)`."""
    if cfg is not None:
        resolved = (
            replace(cfg, min_in_features=max(int(cfg.min_in_features), int(min_in_features)))
            if int(min_in_features) > 0
            else cfg
        )
    else:
        resolved = FP8Config(
            enabled=True,
            recipe=recipe,
            min_m=int(min_m),
            min_dim=int(min_dim),
            min_in_features=int(min_in_features),
            grad_dtype=grad_dtype,
            fp8_eval=bool(fp8_eval),
        )
    return convert_vos_trunk_to_fp8(model, resolved, include_gmoe=include_gmoe)


def replace_linear_with_fp8(
    model: nn.Module,
    cfg_or_recipe: FP8Config | Literal["rowwise", "mxfp8"] | None = None,
    *,
    recipe: Literal["rowwise", "mxfp8"] = "rowwise",
    min_m: int = 4096,
    min_dim: int = 512,
    min_in_features: int = 0,
    grad_dtype: Literal["e4m3fn", "e5m2"] = "e4m3fn",
    fp8_eval: bool = False,
    cfg: FP8Config | None = None,
    include_gmoe: bool = True,
) -> dict[str, int]:
    """Alias for `convert_vos_trunk_to_fp8` / `convert_to_fp8_linear` supporting `min_in_features`."""
    if isinstance(cfg_or_recipe, FP8Config):
        eff_min_in = (
            max(int(cfg_or_recipe.min_in_features), int(min_in_features))
            if int(min_in_features) > 0
            else int(cfg_or_recipe.min_in_features)
        )
        return convert_vos_trunk_to_fp8(
            model, cfg_or_recipe, min_in_features=eff_min_in, include_gmoe=include_gmoe
        )
    resolved_recipe: Literal["rowwise", "mxfp8"] = (
        cfg_or_recipe if isinstance(cfg_or_recipe, str) else recipe
    )
    return convert_to_fp8_linear(
        model,
        recipe=resolved_recipe,
        min_m=min_m,
        min_dim=min_dim,
        min_in_features=min_in_features,
        grad_dtype=grad_dtype,
        fp8_eval=fp8_eval,
        cfg=cfg,
        include_gmoe=include_gmoe,
    )


def set_fp8_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle FP8 on/off dynamically (e.g. BF16 cooldown phase) with zero recompilation."""
    count = 0
    for mod in model.modules():
        if isinstance(mod, FP8Linear):
            mod.fp8_enabled = bool(enabled)
            count += 1
    return count


__all__ = [
    "FP8Config",
    "FP8Linear",
    "FP8_E4M3_MAX",
    "FP8_E5M2_MAX",
    "_mxfp8_scaled_mm_fast",
    "_rowwise_scaled_mm_fast",
    "convert_to_fp8_linear",
    "convert_vos_trunk_to_fp8",
    "quantize_mxfp8_swizzled",
    "quantize_rowwise_fp8",
    "replace_linear_with_fp8",
    "set_fp8_enabled",
    "transpose_quantize_fp8_from_amax",
]
