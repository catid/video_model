"""Track 1 Gen 9A `fp8_trunk` Speedup Pack: `B1` (`_scaled_mm_v2` + `nvfp4_mlp` `_fast_triton_launch`)
+ `B2` (`Q1-v2` Packed 1-GEMM Shared-QKV & AsymKV MXFP8 + Single-Read AsymKV Norm + `Q1-v2` Hybrid knob)
+ `C1` (`1-Stage u32` Dual-Axis `SWIZZLE_32_4_4` MXFP8 Quantizers + `nvfp4_min_m=8000` `256²` unlock).

Directly executes `b300_400m_scratch/docs/gen9_q1_regression_and_sub85ms.md` (§1.3, §4 `B1`/`B2`/`C1`, §5 Lane 2)
and `docs/gen9_sub95ms_8gpu_roadmap.md` (`G9-K1` + `G9-K3`) as a zero-math-change drop-in on live `1716a62`
`VOSHybridBlock` models (`g8b_1` `2H:2G:4A`, `g8b_8` `2H:0G:6A`, `256²/384²/512²/640²`, `T=8/T=16`), with:
- **Zero edits to `b300_400m_scratch/`**, **separate `wq/wk/wv` weights preserved for `NorOKLS(2048)`**,
- **100% public `torch.library.Library("gb300_lab", "IMPL")` `AutocastCUDA`** + exact non-aliasing `register_fake`,
- **`0` register spills**, **`SMEM <= 48 KiB << 99 KiB`**, **16B pointer alignment guard** on cached Triton launchers,
- **Cold `CUDAGraph` safety**, **`need_bwd` no-grad/eval ring preservation**, **`_is_checkpoint_recomputing()`** guard,
- **BF16 cooldown compliance** (`fp8_active=False` / `_nvfp4_active=False` / `_nvfp4_qkv_active=False`).
"""

from __future__ import annotations

import inspect
import math
import types
from typing import Any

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

from second_opt.vos import attention_3d as _so_a3d
from second_opt.vos import fp8_fused as _so_fp8f
from second_opt.vos import nvfp4_mlp as _so_nv4m
from second_opt.vos import nvfp4_qkv as _so_nv4q
from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_linear import FP8Linear
from second_opt.vos.models import VOSHybridBlock, VOSMLP

from .fused_relu2_mxfp8 import _resolve_cuda_compute_dtype

FP8_E4M3_MAX: float = 448.0
FP8_E5M2_MAX: float = 57344.0
NVFP4_MAX_PRODUCT: float = 6.0 * 448.0

# =============================================================================
# 0. Fast Dispatch Helpers (`_scaled_mm_v2`, `_gen9_fast_triton_launch`, Sentinels)
# =============================================================================

try:
    _HAS_SCALED_MM_V2: bool = hasattr(torch, "_scaled_mm_v2")
    _HAS_SCALED_MM_V2_OUT: bool = (
        hasattr(torch.ops, "aten")
        and hasattr(torch.ops.aten, "_scaled_mm_v2")
        and hasattr(torch.ops.aten._scaled_mm_v2, "out")
    )
    _MXFP8_RECIPE_INTS: list[int] = [int(F.ScalingType.BlockWise1x32)]
    _MXFP8_SWIZ_INTS: list[int] = [int(F.SwizzleType.SWIZZLE_32_4_4)]
    _NVFP4_RECIPE_INTS: list[int] = [
        int(F.ScalingType.BlockWise1x16),
        int(F.ScalingType.TensorWise),
    ]
    _NVFP4_SWIZ_INTS: list[int] = [
        int(F.SwizzleType.SWIZZLE_32_4_4),
        int(F.SwizzleType.NO_SWIZZLE),
    ]
except Exception:  # pragma: no cover
    _HAS_SCALED_MM_V2 = False
    _HAS_SCALED_MM_V2_OUT = False
    _MXFP8_RECIPE_INTS = []
    _MXFP8_SWIZ_INTS = []
    _NVFP4_RECIPE_INTS = []
    _NVFP4_SWIZ_INTS = []


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _pad_up(a: int, m: int) -> int:
    return ((a + m - 1) // m) * m


def _cast_cuda_autocast_fp(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if t.is_cuda and t.is_floating_point() and t.dtype != dt and t.numel() > 0:
        return t.to(dtype=dt)
    return t


def _mxfp8_scaled_mm_v2(
    a_fp8: torch.Tensor,
    sa: torch.Tensor,
    b_fp8_t: torch.Tensor,
    sb: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-identical zero-wrapper MXFP8 `torch._scaled_mm_v2` (optional `.out` pre-allocated buffer)."""
    if out_buf is not None and _HAS_SCALED_MM_V2_OUT and (not torch.compiler.is_compiling()):
        return torch.ops.aten._scaled_mm_v2.out(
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
            out=out_buf,
        )
    if _HAS_SCALED_MM_V2:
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


def _mxfp8_wgrad_mm_v2(
    dy_col_t: torch.Tensor,
    sdy_col: torch.Tensor,
    x_col_t: torch.Tensor,
    sx_col: torch.Tensor,
    w_dtype: torch.dtype,
) -> torch.Tensor:
    out_dt = torch.float32 if w_dtype == torch.float32 else torch.bfloat16
    dw = _mxfp8_scaled_mm_v2(dy_col_t, sdy_col, x_col_t.t(), sx_col, output_dtype=out_dt)
    return dw.to(dtype=w_dtype) if dw.dtype != w_dtype else dw


def _nvfp4_scaled_mm_v2(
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
            a_fp4,
            b_fp4_t,
            [sa_blk, sa_glob],
            _NVFP4_RECIPE_INTS,
            _NVFP4_SWIZ_INTS,
            [sb_blk, sb_glob],
            _NVFP4_RECIPE_INTS,
            _NVFP4_SWIZ_INTS,
            None,
            output_dtype,
            (),
            False,
        )
    return F.scaled_mm(
        a_fp4,
        b_fp4_t,
        [sa_blk, sa_glob],
        [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        [sb_blk, sb_glob],
        [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        output_dtype=output_dtype,
        use_fast_accum=False,
    )


def _nvfp4_wgrad_mm_v2(
    dy_col_t: torch.Tensor,
    sdy_col: torch.Tensor,
    sdy_g: torch.Tensor,
    x_col: torch.Tensor,
    sx_col: torch.Tensor,
    sx_g: torch.Tensor,
    w_dtype: torch.dtype,
) -> torch.Tensor:
    out_dt = torch.float32 if w_dtype == torch.float32 else torch.bfloat16
    dw = _nvfp4_scaled_mm_v2(dy_col_t, sdy_col, sdy_g, x_col, sx_col, sx_g, output_dtype=out_dt)
    return dw.to(dtype=w_dtype) if dw.dtype != w_dtype else dw


_GEN9_EMPTY_SENTINELS: dict[tuple[int | None, torch.dtype], torch.Tensor] = {}


def _gen9_empty_sentinel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Zero-element `(0,)` sentinel (cold-CUDAGraph safe: never caches during stream capture)."""
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return torch.empty((0,), device=device, dtype=dtype)
    key = (device.index, dtype)
    t = _GEN9_EMPTY_SENTINELS.get(key)
    if t is None:
        t = torch.empty((0,), device=device, dtype=dtype)
        _GEN9_EMPTY_SENTINELS[key] = t
    return t


_GEN9_ENABLE_FAST_LAUNCH: bool = True
_GEN9_TRITON_CK_CACHE: dict[Any, tuple[Any, Any, Any, Any]] = {}


def _gen9_has_triton_hooks() -> bool:
    if not _HAS_TRITON or triton is None:
        return True
    try:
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
    except Exception:
        return True
    return False


def _gen9_int_spec_tag(v: int) -> int:
    """Triton 3.9 integer specialization tag: 0 if == 1, 1 if % 16 == 0, else 2."""
    iv = int(v)
    if iv == 1:
        return 0
    return 1 if (iv % 16 == 0) else 2


def _gen9_fast_triton_launch(
    jit_fn: Any,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
) -> None:
    """Zero-overhead Triton 3.9 cached launcher with strict 16B alignment & hook guards."""
    if _GEN9_ENABLE_FAST_LAUNCH and (not torch.compiler.is_compiling()):
        aligned_16 = True
        for a in runtime_args:
            if isinstance(a, torch.Tensor) and a.numel() > 0 and ((a.data_ptr() & 15) != 0):
                aligned_16 = False
                break
        if aligned_16 and (not _gen9_has_triton_hooks()):
            entry = _GEN9_TRITON_CK_CACHE.get(cache_key)
            if entry is not None:
                run_fn, fn_handle, packed_meta, _ck = entry
                gx = int(grid[0])
                gy = int(grid[1]) if len(grid) > 1 else 1
                gz = int(grid[2]) if len(grid) > 2 else 1
                stream = torch.cuda.current_stream(device).cuda_stream
                run_fn(gx, gy, gz, stream, fn_handle, packed_meta, None, None, None, *runtime_args)
                return
            ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
            if (
                ck is not None
                and hasattr(ck, "run")
                and hasattr(ck, "function")
                and hasattr(ck, "packed_metadata")
            ):
                _GEN9_TRITON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata, ck)
            return
    jit_fn[grid](*runtime_args, **constexpr_kwargs)


def get_gen9_compiled_kernels() -> dict[Any, Any]:
    """Return cached Triton CompiledKernel objects for spill/SMEM hardware auditing."""
    return {k: v[3] for k, v in _GEN9_TRITON_CK_CACHE.items()}


def clear_gen9_kernel_cache() -> None:
    _GEN9_TRITON_CK_CACHE.clear()
    _GEN9_EMPTY_SENTINELS.clear()


def _use_eager_fastpath(t: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and t.is_cuda
        and (not torch.compiler.is_compiling())
        and (type(t) is torch.Tensor or type(t) is nn.Parameter)
    )


def _has_module_hooks(mod: nn.Module) -> bool:
    return bool(
        getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_forward_pre_hooks", None)
        or getattr(mod, "_backward_hooks", None)
        or getattr(mod, "_backward_pre_hooks", None)
        or getattr(mod, "_full_backward_hooks", None)
        or getattr(mod, "_full_backward_pre_hooks", None)
    )


# =============================================================================
# 1. Pure Triton 3.9 Kernels (`0` Register Spills, `SMEM <= 48 KiB << 99 KiB`)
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
    def _gen9_mxfp8_quant_32x128_u32_kernel(
        x_ptr,              # [R, C] bf16/fp16/fp32 contiguous
        q_row_ptr,          # [R_pad, C] fp8 (unused if not NEED_ROW)
        s_row_u32_ptr,      # flat u32 view of [num_r_tiles*128, num_c_tiles*4] u8
        q_col_t_ptr,        # [C, R_pad] fp8 (unused if not NEED_COL)
        s_col_u8_ptr,       # flat u8 view of [num_c_tiles*128, num_r_tiles*4] u8
        R,
        R_pad,
        C,
        num_r_tiles,
        num_c_tiles,
        FP8_MAX: tl.constexpr,
        OUT_E5M2: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        ROUND_FP32: tl.constexpr = True,
    ):
        """High-occupancy single-load `32×128` Dual-Axis MXFP8 quantizer w/ `uint32` `SWIZZLE_32_4_4` row scales."""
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

        x_raw = tl.load(x_ptr + r_offs[:, None] * C64 + c_offs[None, :], mask=m_in, other=0.0)
        # mirror upstream bb0530a [ASTRA-P1-9]: FP32 inputs are rounded to BF16 in-register (ZeRO-1 owner == peer
        # parity) before the E8M0/E4M3 quantization -> keeps gen9 bit-exact vs `_mxfp8_quant_swizzled_kernel`
        x_f32 = (x_raw.to(tl.bfloat16) if (ROUND_FP32 and x_raw.dtype == tl.float32) else x_raw).to(tl.float32)

        if NEED_ROW:
            x_r3d = tl.reshape(x_f32, (32, 4, 32))
            s_r_u8 = _e8m0_from_amax(tl.max(tl.abs(x_r3d), axis=2), FP8_MAX)  # [32, 4]
            s_r_f = _e8m0_to_f32(s_r_u8)
            q_r_f = tl.clamp(x_r3d / s_r_f[:, :, None], -FP8_MAX, FP8_MAX)
            q_r = tl.reshape(q_r_f.to(tl.float8e5 if OUT_E5M2 else tl.float8e4nv), (32, 128))
            tl.store(q_row_ptr + r_offs[:, None] * C64 + c_offs[None, :], q_r, mask=m_out)
            ev, od = tl.split(tl.reshape(s_r_u8.to(tl.uint32), (32, 2, 2)))
            b0, b2 = tl.split(ev)
            b1, b3 = tl.split(od)
            packed_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
            tl.store(s_row_u32_ptr + (tr * nc64 + tc) * 128 + r_local * 4 + r_sub, packed_u32)

        if NEED_COL:
            xt_f32 = tl.trans(x_f32)  # [128, 32]
            s_c_u8 = _e8m0_from_amax(tl.max(tl.abs(xt_f32), axis=1), FP8_MAX)  # [128]
            s_c_f = _e8m0_to_f32(s_c_u8)
            q_c_f = tl.clamp(xt_f32 / s_c_f[:, None], -FP8_MAX, FP8_MAX)
            q_c = q_c_f.to(tl.float8e5 if OUT_E5M2 else tl.float8e4nv)
            m_col_out = c_m[:, None] & r_out_m[None, :]
            tl.store(q_col_t_ptr + c_offs[:, None] * R_pad64 + r_offs[None, :], q_c, mask=m_col_out)
            tl.store(s_col_u8_ptr + (tc * nr64 + tr) * 512 + col_swiz_base + r_sub, s_c_u8)

    @triton.jit
    def _gen9_mxfp8_quant_packed2_32x128_u32_kernel(
        x0_ptr,             # [R, C] bf16/fp16/fp32 contiguous
        x1_ptr,             # [R, C] bf16/fp16/fp32 contiguous
        q_row_ptr,          # PACK_AXIS=0: [2*R_pad, C]; PACK_AXIS=1: [R_pad, 2*C]
        s_row_u32_ptr,      # flat u32 SWIZZLE_32_4_4
        q_col_t_ptr,        # PACK_AXIS=0: [C, 2*R_pad]; PACK_AXIS=1: [2*C, R_pad]
        s_col_u8_ptr,       # flat u8 SWIZZLE_32_4_4
        R,
        R_pad,
        C,
        num_r_tiles,        # per input tensor
        num_c_tiles,        # per input tensor
        FP8_MAX: tl.constexpr,
        OUT_E5M2: tl.constexpr,
        PACK_AXIS: tl.constexpr,   # 0: vertical cat [x0; x1] (R % 128 == 0); 1: horizontal cat [x0, x1] (C % 128 == 0)
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
    ):
        """High-occupancy 1-launch packed-2 `32×128` Dual-Axis MXFP8 quantizer (ZERO `torch.cat`, `u32` row scales!)."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        tc = tl.program_id(1).to(tl.int64)
        pid_z = tl.program_id(2).to(tl.int64)  # 0 -> x0, 1 -> x1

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
            if PACK_AXIS == 0:
                dst_tr = pid_z * nr64 + tr
                dst_nr = 2 * nr64
                if NEED_ROW:
                    tl.store(
                        s_row_u32_ptr + (dst_tr * nc64 + tc) * 128 + r_local * 4 + r_sub,
                        tl.zeros((32,), dtype=tl.uint32),
                    )
                if NEED_COL:
                    tl.store(
                        s_col_u8_ptr + (tc * dst_nr + dst_tr) * 512 + col_swiz_base + r_sub,
                        tl.zeros((128,), dtype=tl.uint8),
                    )
            else:
                dst_tc = pid_z * nc64 + tc
                dst_nc = 2 * nc64
                if NEED_ROW:
                    tl.store(
                        s_row_u32_ptr + (tr * dst_nc + dst_tc) * 128 + r_local * 4 + r_sub,
                        tl.zeros((32,), dtype=tl.uint32),
                    )
                if NEED_COL:
                    tl.store(
                        s_col_u8_ptr + (dst_tc * nr64 + tr) * 512 + col_swiz_base + r_sub,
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

        src_ptr = x0_ptr if pid_z == 0 else x1_ptr
        x_raw = tl.load(src_ptr + r_offs[:, None] * C64 + c_offs[None, :], mask=m_in, other=0.0)
        # mirror upstream bb0530a [ASTRA-P1-9]: FP32 inputs are rounded to BF16 in-register (ZeRO-1 owner == peer
        # parity) before the E8M0/E4M3 quantization -> keeps gen9 bit-exact vs `_mxfp8_quant_swizzled_kernel`
        x_f32 = (x_raw.to(tl.bfloat16) if x_raw.dtype == tl.float32 else x_raw).to(tl.float32)

        if PACK_AXIS == 0:
            dst_tr = pid_z * nr64 + tr
            dst_nr = 2 * nr64
            dst_r_offs = pid_z * R_pad64 + r_offs
            if NEED_ROW:
                x_r3d = tl.reshape(x_f32, (32, 4, 32))
                s_r_u8 = _e8m0_from_amax(tl.max(tl.abs(x_r3d), axis=2), FP8_MAX)
                s_r_f = _e8m0_to_f32(s_r_u8)
                q_r_f = tl.clamp(x_r3d / s_r_f[:, :, None], -FP8_MAX, FP8_MAX)
                q_r = tl.reshape(q_r_f.to(tl.float8e5 if OUT_E5M2 else tl.float8e4nv), (32, 128))
                tl.store(q_row_ptr + dst_r_offs[:, None] * C64 + c_offs[None, :], q_r, mask=m_out)
                ev, od = tl.split(tl.reshape(s_r_u8.to(tl.uint32), (32, 2, 2)))
                b0, b2 = tl.split(ev)
                b1, b3 = tl.split(od)
                packed_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                tl.store(s_row_u32_ptr + (dst_tr * nc64 + tc) * 128 + r_local * 4 + r_sub, packed_u32)
            if NEED_COL:
                xt_f32 = tl.trans(x_f32)
                s_c_u8 = _e8m0_from_amax(tl.max(tl.abs(xt_f32), axis=1), FP8_MAX)
                s_c_f = _e8m0_to_f32(s_c_u8)
                q_c_f = tl.clamp(xt_f32 / s_c_f[:, None], -FP8_MAX, FP8_MAX)
                q_c = q_c_f.to(tl.float8e5 if OUT_E5M2 else tl.float8e4nv)
                m_col_out = c_m[:, None] & r_out_m[None, :]
                tl.store(q_col_t_ptr + c_offs[:, None] * (2 * R_pad64) + dst_r_offs[None, :], q_c, mask=m_col_out)
                tl.store(s_col_u8_ptr + (tc * dst_nr + dst_tr) * 512 + col_swiz_base + r_sub, s_c_u8)
        else:
            dst_tc = pid_z * nc64 + tc
            dst_nc = 2 * nc64
            dst_c_offs = pid_z * C64 + c_offs
            if NEED_ROW:
                x_r3d = tl.reshape(x_f32, (32, 4, 32))
                s_r_u8 = _e8m0_from_amax(tl.max(tl.abs(x_r3d), axis=2), FP8_MAX)
                s_r_f = _e8m0_to_f32(s_r_u8)
                q_r_f = tl.clamp(x_r3d / s_r_f[:, :, None], -FP8_MAX, FP8_MAX)
                q_r = tl.reshape(q_r_f.to(tl.float8e5 if OUT_E5M2 else tl.float8e4nv), (32, 128))
                tl.store(q_row_ptr + r_offs[:, None] * (2 * C64) + dst_c_offs[None, :], q_r, mask=m_out)
                ev, od = tl.split(tl.reshape(s_r_u8.to(tl.uint32), (32, 2, 2)))
                b0, b2 = tl.split(ev)
                b1, b3 = tl.split(od)
                packed_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                tl.store(s_row_u32_ptr + (tr * dst_nc + dst_tc) * 128 + r_local * 4 + r_sub, packed_u32)
            if NEED_COL:
                xt_f32 = tl.trans(x_f32)
                s_c_u8 = _e8m0_from_amax(tl.max(tl.abs(xt_f32), axis=1), FP8_MAX)
                s_c_f = _e8m0_to_f32(s_c_u8)
                q_c_f = tl.clamp(xt_f32 / s_c_f[:, None], -FP8_MAX, FP8_MAX)
                q_c = q_c_f.to(tl.float8e5 if OUT_E5M2 else tl.float8e4nv)
                m_col_out = c_m[:, None] & r_out_m[None, :]
                tl.store(q_col_t_ptr + dst_c_offs[:, None] * R_pad64 + r_offs[None, :], q_c, mask=m_col_out)
                tl.store(s_col_u8_ptr + (dst_tc * nr64 + tr) * 512 + col_swiz_base + r_sub, s_c_u8)

    @triton.jit
    def _gen9_mxfp8_quant_bhld_to_blc_32x128_u32_kernel(
        x_ptr,              # [B, H, L, D] arbitrary strides (sb, sh, sl, 1)
        q_row_ptr,          # [R_pad, H * D] float8_e4m3fn
        s_row_u32_ptr,      # flat u32 view of [num_r_tiles*128, num_c_tiles*4] u8
        q_col_t_ptr,        # [H * D, R_pad] float8_e4m3fn (unused if not DUAL_AXIS)
        s_col_u8_ptr,       # flat u8 view of [num_c_tiles*128, num_r_tiles*4] u8
        sb,
        sh,
        sl,
        L,
        R,
        R_pad,
        C,
        num_r_tiles,
        num_c_tiles,
        D: tl.constexpr,
        FP8_MAX: tl.constexpr,
        DUAL_AXIS: tl.constexpr,
    ):
        """High-occupancy single-load `32×128` BHLD->BLC MXFP8 quantizer w/ `uint32` `SWIZZLE_32_4_4` row scales."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        tc = tl.program_id(1).to(tl.int64)
        sb64 = tl.full((), sb, tl.int64)
        sh64 = tl.full((), sh, tl.int64)
        sl64 = tl.full((), sl, tl.int64)
        L64 = tl.full((), L, tl.int64)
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
            tl.store(
                s_row_u32_ptr + (tr * nc64 + tc) * 128 + r_local * 4 + r_sub,
                tl.zeros((32,), dtype=tl.uint32),
            )
            if DUAL_AXIS:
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

        b_r = r_offs // L64
        l_r = r_offs % L64
        r_src = b_r * sb64 + l_r * sl64
        h_c = c_offs // D
        d_c = c_offs % D
        c_src = h_c * sh64 + d_c

        m_in = r_in_m[:, None] & c_m[None, :]
        m_out = r_out_m[:, None] & c_m[None, :]
        x_f32 = tl.load(x_ptr + r_src[:, None] + c_src[None, :], mask=m_in, other=0.0).to(tl.float32)

        x_r3d = tl.reshape(x_f32, (32, 4, 32))
        s_r_u8 = _e8m0_from_amax(tl.max(tl.abs(x_r3d), axis=2), FP8_MAX)
        s_r_f = _e8m0_to_f32(s_r_u8)
        q_r = tl.reshape(tl.clamp(x_r3d / s_r_f[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv), (32, 128))
        tl.store(q_row_ptr + r_offs[:, None] * C64 + c_offs[None, :], q_r, mask=m_out)
        ev, od = tl.split(tl.reshape(s_r_u8.to(tl.uint32), (32, 2, 2)))
        b0, b2 = tl.split(ev)
        b1, b3 = tl.split(od)
        packed_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        tl.store(s_row_u32_ptr + (tr * nc64 + tc) * 128 + r_local * 4 + r_sub, packed_u32)

        if DUAL_AXIS:
            xt_f32 = tl.trans(x_f32)  # [128, 32]
            s_c_u8 = _e8m0_from_amax(tl.max(tl.abs(xt_f32), axis=1), FP8_MAX)
            s_c_f = _e8m0_to_f32(s_c_u8)
            q_c = tl.clamp(xt_f32 / s_c_f[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            m_col_out = c_m[:, None] & r_out_m[None, :]
            tl.store(q_col_t_ptr + c_offs[:, None] * R_pad64 + r_offs[None, :], q_c, mask=m_col_out)
            tl.store(s_col_u8_ptr + (tc * nr64 + tr) * 512 + col_swiz_base + r_sub, s_c_u8)

    @triton.jit
    def _gen9_add_rmsnorm_asym_pool_stats_kernel(
        x_ptr,                  # [B*L, D] bf16/fp16/fp32 contiguous
        res_ptr,                # [B*L, D] (unused if not HAS_RESIDUAL)
        w_ptr,                  # [D] RMSNorm weight
        x_sum_out_ptr,          # [B*L, D] (unused if not STORE_X_SUM)
        rstd_out_ptr,           # [B*L] fp32
        h_kv_out_ptr,           # [B*L_kv, D] bf16/fp16/fp32 pooled normalized KV input!
        s_global_row_ptr,       # [1] fp32 (unused if not COMPUTE_NVFP4_SGLOB)
        s_global_col_ptr,       # [1] fp32 (unused if not COMPUTE_NVFP4_SGLOB)
        L,
        L_kv,
        n_prefix,
        H,
        W,
        H_k,
        W_k,
        eps: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        STRIDE: tl.constexpr,
        SQRT_D_OVER_MAX: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        STORE_X_SUM: tl.constexpr,
        COMPUTE_NVFP4_SGLOB: tl.constexpr,
        USE_RHT: tl.constexpr,
    ):
        """TRUE Single-Read `(Add+)RMSNorm + AsymKV s×s Pool`!

        Grid: `(B * L_kv,)` — partitions all `B * L` tokens into disjoint KV cells (`1` token for prefix/`t=0`,
        `<= s×s` spatial tokens for `t >= 1`), reading `x` (+ `res`) ONCE, writing `x_sum`, `rstd`, optional
        zero-pass NVFP4 `s_global_{row,col}`, AND exact normalized pooled `h_kv [B*L_kv, D]` (`46 MB` vs `134 MB`)
        while multiplying by `nw` ONCE per KV token!
        """
        pid = tl.program_id(0).to(tl.int64)
        L64 = tl.full((), L, tl.int64)
        L_kv64 = tl.full((), L_kv, tl.int64)
        D64 = tl.full((), D, tl.int64)
        R_pre64 = tl.full((), n_prefix, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        HW64 = H64 * W64
        Hk64 = tl.full((), H_k, tl.int64)
        Wk64 = tl.full((), W_k, tl.int64)
        HWk64 = Hk64 * Wk64
        cut64 = R_pre64 + HW64

        b = pid // L_kv64
        l_kv = pid % L_kv64

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_m = d_offs < D64
        wv = tl.load(w_ptr + d_offs, mask=d_m, other=0.0).to(tl.float32)

        if COMPUTE_NVFP4_SGLOB and pid == 0:
            w_amax = tl.max(tl.abs(wv), axis=0)
            s_glob_row = tl.maximum(w_amax * SQRT_D_OVER_MAX, 1e-12)
            s_glob_col = tl.maximum(w_amax * ((4.0 * SQRT_D_OVER_MAX) if USE_RHT else SQRT_D_OVER_MAX), 1e-12)
            tl.store(s_global_row_ptr, s_glob_row)
            tl.store(s_global_col_ptr, s_glob_col)

        if l_kv < cut64:
            src_row = b * L64 + l_kv
            off = src_row * D64 + d_offs
            xv = tl.load(x_ptr + off, mask=d_m, other=0.0).to(tl.float32)
            if HAS_RESIDUAL:
                xv = xv + tl.load(res_ptr + off, mask=d_m, other=0.0).to(tl.float32)
                if STORE_X_SUM:
                    s_out = xv.to(x_sum_out_ptr.dtype.element_ty)
                    tl.store(x_sum_out_ptr + off, s_out, mask=d_m)
                    xv = s_out.to(tl.float32)
            elif STORE_X_SUM:
                s_out = xv.to(x_sum_out_ptr.dtype.element_ty)
                tl.store(x_sum_out_ptr + off, s_out, mask=d_m)
                xv = s_out.to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(xv * xv, axis=0) * (1.0 / D) + eps)
            tl.store(rstd_out_ptr + src_row, rstd)
            h_val = (xv * rstd) * wv
            tl.store(h_kv_out_ptr + pid * D64 + d_offs, h_val.to(h_kv_out_ptr.dtype.element_ty), mask=d_m)
        else:
            rem = l_kv - cut64
            t_idx = rem // HWk64 + 1
            sp = rem % HWk64
            hk = sp // Wk64
            wk = sp % Wk64
            hy0 = hk * STRIDE
            wx0 = wk * STRIDE
            frame_base = b * L64 + R_pre64 + t_idx * HW64

            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            cnt = tl.full((), 0.0, dtype=tl.float32)
            for dy in tl.static_range(0, STRIDE):
                hy = hy0 + dy
                if hy < H64:
                    row_base = frame_base + hy * W64
                    for dx in tl.static_range(0, STRIDE):
                        wx = wx0 + dx
                        if wx < W64:
                            src_row = row_base + wx
                            off = src_row * D64 + d_offs
                            xv = tl.load(x_ptr + off, mask=d_m, other=0.0).to(tl.float32)
                            if HAS_RESIDUAL:
                                xv = xv + tl.load(res_ptr + off, mask=d_m, other=0.0).to(tl.float32)
                                if STORE_X_SUM:
                                    s_out = xv.to(x_sum_out_ptr.dtype.element_ty)
                                    tl.store(x_sum_out_ptr + off, s_out, mask=d_m)
                                    xv = s_out.to(tl.float32)
                            elif STORE_X_SUM:
                                s_out = xv.to(x_sum_out_ptr.dtype.element_ty)
                                tl.store(x_sum_out_ptr + off, s_out, mask=d_m)
                                xv = s_out.to(tl.float32)
                            rstd = tl.math.rsqrt(tl.sum(xv * xv, axis=0) * (1.0 / D) + eps)
                            tl.store(rstd_out_ptr + src_row, rstd)
                            acc += xv * rstd
                            cnt += 1.0
            inv_cnt = tl.where(cnt > 0.0, 1.0 / cnt, 0.0)
            h_pool = (acc * inv_cnt) * wv
            tl.store(h_kv_out_ptr + pid * D64 + d_offs, h_pool.to(h_kv_out_ptr.dtype.element_ty), mask=d_m)

    @triton.jit
    def _gen9_split2_bf16_kernel(
        src_ptr,        # [M, 2*N] contiguous
        a_ptr,          # [M, N] contiguous
        b_ptr,          # [M, N] contiguous
        M,
        N,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-launch coalesced de-interleave `[M, 2*N] -> (a[M, N], b[M, N])`."""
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
    def _gen9_split3_bf16_kernel(
        src_ptr,        # [M, 3*N] contiguous
        a_ptr,          # [M, N] contiguous
        b_ptr,          # [M, N] contiguous
        c_ptr,          # [M, N] contiguous
        M,
        N,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-launch coalesced de-interleave `[M, 3*N] -> (a, b, c)`."""
        pr = tl.program_id(0).to(tl.int64)
        pc = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        N64 = tl.full((), N, tl.int64)
        r_offs = pr * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        c_offs = pc * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        m = (r_offs < M64)[:, None] & (c_offs < N64)[None, :]
        src_row = r_offs[:, None] * (3 * N64) + c_offs[None, :]
        dst_off = r_offs[:, None] * N64 + c_offs[None, :]
        va = tl.load(src_ptr + src_row, mask=m)
        vb = tl.load(src_ptr + src_row + N64, mask=m)
        vc = tl.load(src_ptr + src_row + 2 * N64, mask=m)
        tl.store(a_ptr + dst_off, va, mask=m)
        tl.store(b_ptr + dst_off, vb, mask=m)
        tl.store(c_ptr + dst_off, vc, mask=m)


# =============================================================================
# 2. Pure-PyTorch Exact Reference Helpers (CPU + Edge Shapes)
# =============================================================================

def _e8m0_from_amax_torch(amax: torch.Tensor, fp8_max: float) -> torch.Tensor:
    i32 = (amax / fp8_max).to(torch.float32).view(torch.int32)
    exp = (i32 >> 23) & 0xFF
    frac = (i32 & 0x7FFFFF) != 0
    return torch.clamp(exp + frac.to(torch.int32), max=254).to(torch.uint8)


def _swizzle_32_4_4_torch(scales_u8: torch.Tensor) -> torch.Tensor:
    """Reference `SWIZZLE_32_4_4` for `[R_pad, C_blks]` uint8 E8M0 scales."""
    R_pad, C_blks = scales_u8.shape
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C_blks, 4)
    r_full = num_r_tiles * 128
    c_full = num_c_tiles * 4
    if r_full != R_pad or c_full != C_blks:
        s = F.pad(scales_u8, (0, c_full - C_blks, 0, r_full - R_pad))
    else:
        s = scales_u8
    # [num_r_tiles, 4(r_sub), 32(r_local), num_c_tiles, 4(k_sub)] -> [num_r_tiles, num_c_tiles, 32, 4, 4]
    sw = s.view(num_r_tiles, 4, 32, num_c_tiles, 4).permute(0, 3, 2, 1, 4).contiguous()
    return sw.view(r_full, c_full).view(torch.float8_e8m0fnu)


def _gen9_round_fp32_to_bf16(x: torch.Tensor) -> torch.Tensor:
    """FP32 inputs are rounded to BF16 before MXFP8 quantization (upstream ``_mxfp8_quant_swizzled_v2``)."""
    return x.to(torch.bfloat16).float() if x.dtype == torch.float32 else x.float()


def _quantize_mxfp8_axis_pytorch(
    x_2d: torch.Tensor,
    *,
    out_is_e5m2: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    R_pad, C = x_2d.shape
    fp8_max = FP8_E5M2_MAX if out_is_e5m2 else FP8_E4M3_MAX
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    xf = x_2d.float().view(R_pad, C // 32, 32)
    s_u8 = _e8m0_from_amax_torch(xf.abs().max(dim=-1).values, fp8_max)
    s_f32 = (torch.clamp(s_u8.to(torch.int32), min=1) << 23).view(torch.float32)
    q = torch.clamp(xf / s_f32.unsqueeze(-1), -fp8_max, fp8_max).to(out_dt).view(R_pad, C)
    return q, _swizzle_32_4_4_torch(s_u8)


# =============================================================================
# 3. Kernel Launch Implementations + `gb300_lab::gen9_*` Custom Ops + AutocastCUDA
# =============================================================================

def _impl_gen9_mxfp8_quant_u32(
    x: torch.Tensor,
    out_is_e5m2: bool,
    need_row: bool,
    need_col: bool,
    round_fp32: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``round_fp32``: True mirrors upstream ``_mxfp8_quant_swizzled_kernel`` (bb0530a FP32->BF16 in-register, the
    weight / FP8Linear quantizer); False mirrors raw activation quantizers (``fp8_fused`` pooled K/V, #1270-3)."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    R, C = xc.shape
    if C % 32 != 0:
        raise ValueError(f"MXFP8 requires C % 32 == 0, got C={C}")
    R_pad = _pad_up(R, 32)
    dev = xc.device
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    fp8_max = FP8_E5M2_MAX if out_is_e5m2 else FP8_E4M3_MAX
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)

    if R == 0 or C == 0 or (not need_row and not need_col):
        return (
            torch.empty((0, C), device=dev, dtype=out_dt) if need_row else _gen9_empty_sentinel(dev, out_dt),
            torch.empty((0, num_c_tiles * 4), device=dev, dtype=torch.float8_e8m0fnu) if need_row else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu),
            torch.empty((C, 0), device=dev, dtype=out_dt) if need_col else _gen9_empty_sentinel(dev, out_dt),
            torch.empty((num_c_tiles * 128, 0), device=dev, dtype=torch.float8_e8m0fnu) if need_col else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu),
        )

    if _HAS_TRITON and xc.is_cuda:
        if need_row:
            q_row = torch.empty((R_pad, C), device=dev, dtype=out_dt)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=dev, dtype=torch.uint8)
        else:
            q_row = _gen9_empty_sentinel(dev, out_dt)
            s_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        if need_col:
            q_col_t = torch.empty((C, R_pad), device=dev, dtype=out_dt)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = _gen9_empty_sentinel(dev, out_dt)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)

        sr_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        sc_u8 = s_col_u8.view(-1) if need_col else s_row_u8.view(-1)
        r_args = (
            xc,
            q_row if need_row else q_col_t,
            sr_u32,
            q_col_t if need_col else q_row,
            sc_u8,
            R,
            R_pad,
            C,
            num_r_tiles,
            num_c_tiles,
        )
        kw = {
            "FP8_MAX": fp8_max,
            "OUT_E5M2": bool(out_is_e5m2),
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "ROUND_FP32": bool(round_fp32),
            "num_warps": 4,
        }
        ck_key = (
            "mxfp8_u32_32",
            dev.index,
            xc.dtype,
            bool(round_fp32),
            bool(out_is_e5m2),
            bool(need_row),
            bool(need_col),
            _gen9_int_spec_tag(R),
            _gen9_int_spec_tag(R_pad),
            _gen9_int_spec_tag(C),
            _gen9_int_spec_tag(num_r_tiles),
            _gen9_int_spec_tag(num_c_tiles),
        )
        _gen9_fast_triton_launch(
            _gen9_mxfp8_quant_32x128_u32_kernel, ck_key, (num_r_tiles * 4, num_c_tiles), r_args, kw, dev
        )
        return (
            q_row,
            s_row_u8.view(torch.float8_e8m0fnu) if need_row else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu),
            q_col_t,
            s_col_u8.view(torch.float8_e8m0fnu) if need_col else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu),
        )

    # Pure PyTorch reference fallback (FP32 -> BF16 rounding mirrors upstream bb0530a [ASTRA-P1-9], like the kernel)
    xr = _gen9_round_fp32_to_bf16(xc) if round_fp32 else xc.float()
    x_pad = F.pad(xr, (0, 0, 0, R_pad - R)) if R_pad != R else xr
    if need_row:
        q_row, s_row = _quantize_mxfp8_axis_pytorch(x_pad, out_is_e5m2=out_is_e5m2)
    else:
        q_row = _gen9_empty_sentinel(dev, out_dt)
        s_row = _gen9_empty_sentinel(dev, torch.float8_e8m0fnu)
    if need_col:
        q_col_t, s_col = _quantize_mxfp8_axis_pytorch(x_pad.t().contiguous(), out_is_e5m2=out_is_e5m2)
    else:
        q_col_t = _gen9_empty_sentinel(dev, out_dt)
        s_col = _gen9_empty_sentinel(dev, torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


def _impl_gen9_mxfp8_quant_packed2_u32(
    x0: torch.Tensor,
    x1: torch.Tensor,
    pack_axis: int,
    out_is_e5m2: bool,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x0.ndim != 2 or x1.shape != x0.shape:
        raise ValueError(f"Expected equal 2D tensors, got {tuple(x0.shape)} and {tuple(x1.shape)}")
    pa = int(pack_axis)
    if pa not in (0, 1):
        raise ValueError(f"pack_axis must be 0 or 1, got {pa}")
    # promote mixed input dtypes (an FP16 x0 must not truncate an FP32 x1 before the FP32->BF16 rounding, #1270 P2)
    target_dtype = (_resolve_cuda_compute_dtype(x0) if (x0.is_cuda and torch.is_autocast_enabled("cuda"))
                    else torch.promote_types(x0.dtype, x1.dtype))
    c0 = (x0.to(dtype=target_dtype) if x0.dtype != target_dtype else x0).contiguous()
    c1 = (x1.to(dtype=target_dtype) if x1.dtype != target_dtype else x1).contiguous()
    R, C = c0.shape
    if pa == 0 and (R % 128 != 0 or C % 32 != 0):
        raise ValueError(f"pack_axis=0 requires R % 128 == 0 and C % 32 == 0, got {(R, C)}")
    if pa == 1 and (C % 128 != 0):
        raise ValueError(f"pack_axis=1 requires C % 128 == 0, got {(R, C)}")
    R_pad = _pad_up(R, 32)
    dev = c0.device
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    fp8_max = FP8_E5M2_MAX if out_is_e5m2 else FP8_E4M3_MAX
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    out_R = 2 * R_pad if pa == 0 else R_pad
    out_C = C if pa == 0 else 2 * C
    out_nr = 2 * num_r_tiles if pa == 0 else num_r_tiles
    out_nc = num_c_tiles if pa == 0 else 2 * num_c_tiles

    if R == 0 or C == 0 or (not need_row and not need_col):
        return (
            torch.empty((0, out_C), device=dev, dtype=out_dt) if need_row else _gen9_empty_sentinel(dev, out_dt),
            torch.empty((0, out_nc * 4), device=dev, dtype=torch.float8_e8m0fnu) if need_row else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu),
            torch.empty((out_C, 0), device=dev, dtype=out_dt) if need_col else _gen9_empty_sentinel(dev, out_dt),
            torch.empty((out_nc * 128, 0), device=dev, dtype=torch.float8_e8m0fnu) if need_col else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu),
        )

    if _HAS_TRITON and c0.is_cuda:
        if need_row:
            q_row = torch.empty((out_R, out_C), device=dev, dtype=out_dt)
            s_row_u8 = torch.empty((out_nr * 128, out_nc * 4), device=dev, dtype=torch.uint8)
        else:
            q_row = _gen9_empty_sentinel(dev, out_dt)
            s_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        if need_col:
            q_col_t = torch.empty((out_C, out_R), device=dev, dtype=out_dt)
            s_col_u8 = torch.empty((out_nc * 128, out_nr * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = _gen9_empty_sentinel(dev, out_dt)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)

        sr_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        sc_u8 = s_col_u8.view(-1) if need_col else s_row_u8.view(-1)
        r_args = (
            c0,
            c1,
            q_row if need_row else q_col_t,
            sr_u32,
            q_col_t if need_col else q_row,
            sc_u8,
            R,
            R_pad,
            C,
            num_r_tiles,
            num_c_tiles,
        )
        kw = {
            "FP8_MAX": fp8_max,
            "OUT_E5M2": bool(out_is_e5m2),
            "PACK_AXIS": pa,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "num_warps": 4,
        }
        ck_key = (
            "mxfp8_p2_u32_32",
            dev.index,
            c0.dtype,
            pa,
            bool(out_is_e5m2),
            bool(need_row),
            bool(need_col),
            _gen9_int_spec_tag(R),
            _gen9_int_spec_tag(R_pad),
            _gen9_int_spec_tag(C),
            _gen9_int_spec_tag(num_r_tiles),
            _gen9_int_spec_tag(num_c_tiles),
        )
        _gen9_fast_triton_launch(
            _gen9_mxfp8_quant_packed2_32x128_u32_kernel, ck_key, (num_r_tiles * 4, num_c_tiles, 2), r_args, kw, dev
        )
        return (
            q_row,
            s_row_u8.view(torch.float8_e8m0fnu) if need_row else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu),
            q_col_t,
            s_col_u8.view(torch.float8_e8m0fnu) if need_col else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu),
        )

    # Pure PyTorch reference fallback (FP32 -> BF16 rounding mirrors upstream bb0530a [ASTRA-P1-9], like the kernel)
    x_cat = torch.cat([_gen9_round_fp32_to_bf16(c0), _gen9_round_fp32_to_bf16(c1)], dim=pa)
    if pa == 1 and R_pad != R:
        x_cat = F.pad(x_cat, (0, 0, 0, R_pad - R))
    if need_row:
        q_row, s_row = _quantize_mxfp8_axis_pytorch(x_cat, out_is_e5m2=out_is_e5m2)
    else:
        q_row = _gen9_empty_sentinel(dev, out_dt)
        s_row = _gen9_empty_sentinel(dev, torch.float8_e8m0fnu)
    if need_col:
        q_col_t, s_col = _quantize_mxfp8_axis_pytorch(x_cat.t().contiguous(), out_is_e5m2=out_is_e5m2)
    else:
        q_col_t = _gen9_empty_sentinel(dev, out_dt)
        s_col = _gen9_empty_sentinel(dev, torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


def _impl_gen9_add_rmsnorm_asym_pool(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    compute_nvfp4_sglob: bool,
    use_rht: bool,
    B: int,
    L: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-Read `(Add+)RMSNorm + AsymKV s×s Pool` returning `(x_sum, rstd, h_kv, s_glob_row, s_glob_col)`."""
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
        raise ValueError(f"M={M} != B*L={B * L}")
    s = max(1, int(stride))
    H_k = _ceil_div(H, s)
    W_k = _ceil_div(W, s)
    L_kv = int(n_prefix) + H * W + max(0, T - 1) * H_k * W_k
    M_kv = B * L_kv
    dev = xc.device

    if M == 0 or D == 0 or M_kv == 0:
        x_sum = torch.empty((0, D), device=dev, dtype=target_dtype) if store_x_sum else _gen9_empty_sentinel(dev, target_dtype)
        rstd = torch.empty((0,), device=dev, dtype=torch.float32)
        h_kv = torch.empty((0, D), device=dev, dtype=target_dtype)
        sg_r = torch.ones((1,), device=dev, dtype=torch.float32) if compute_nvfp4_sglob else _gen9_empty_sentinel(dev, torch.float32)
        sg_c = torch.ones((1,), device=dev, dtype=torch.float32) if compute_nvfp4_sglob else _gen9_empty_sentinel(dev, torch.float32)
        return x_sum, rstd, h_kv, sg_r, sg_c

    if _HAS_TRITON and xc.is_cuda and D <= 4096 and s in (1, 2, 3, 4):
        x_sum = torch.empty((M, D), device=dev, dtype=target_dtype) if store_x_sum else _gen9_empty_sentinel(dev, target_dtype)
        rstd = torch.empty((M,), device=dev, dtype=torch.float32)
        h_kv = torch.empty((M_kv, D), device=dev, dtype=target_dtype)
        if compute_nvfp4_sglob:
            sg_r = torch.empty((1,), device=dev, dtype=torch.float32)
            sg_c = torch.empty((1,), device=dev, dtype=torch.float32)
        else:
            sg_r = _gen9_empty_sentinel(dev, torch.float32)
            sg_c = _gen9_empty_sentinel(dev, torch.float32)

        block_d = triton.next_power_of_2(D)
        nw = 8 if block_d >= 2048 else 4
        r_args = (
            xc,
            rc,
            wc,
            x_sum if store_x_sum else xc,
            rstd,
            h_kv,
            sg_r if compute_nvfp4_sglob else rstd,
            sg_c if compute_nvfp4_sglob else rstd,
            L,
            L_kv,
            int(n_prefix),
            H,
            W,
            H_k,
            W_k,
        )
        kw = {
            "eps": float(eps),
            "D": D,
            "BLOCK_D": block_d,
            "STRIDE": s,
            "SQRT_D_OVER_MAX": math.sqrt(float(D)) / NVFP4_MAX_PRODUCT,
            "HAS_RESIDUAL": bool(has_residual),
            "STORE_X_SUM": bool(store_x_sum),
            "COMPUTE_NVFP4_SGLOB": bool(compute_nvfp4_sglob),
            "USE_RHT": bool(use_rht),
            "num_warps": nw,
        }
        ck_key = (
            "add_rn_asym_pool",
            dev.index,
            xc.dtype,
            wc.dtype,
            D,
            s,
            float(eps),
            bool(has_residual),
            bool(store_x_sum),
            bool(compute_nvfp4_sglob),
            bool(use_rht),
            _gen9_int_spec_tag(L),
            _gen9_int_spec_tag(L_kv),
            _gen9_int_spec_tag(int(n_prefix)),
            _gen9_int_spec_tag(H),
            _gen9_int_spec_tag(W),
            _gen9_int_spec_tag(H_k),
            _gen9_int_spec_tag(W_k),
        )
        _gen9_fast_triton_launch(
            _gen9_add_rmsnorm_asym_pool_stats_kernel, ck_key, (M_kv,), r_args, kw, dev
        )
        return x_sum, rstd, h_kv, sg_r, sg_c

    # Pure PyTorch exact reference fallback
    if has_residual:
        x_sum_t = (xc.float() + rc.float()).to(dtype=target_dtype)
        sf = x_sum_t.float()
    else:
        x_sum_t = xc.clone() if store_x_sum else _gen9_empty_sentinel(dev, target_dtype)
        sf = xc.float()
    rstd = torch.rsqrt(sf.square().mean(dim=-1) + float(eps))
    hf = (sf * rstd.unsqueeze(-1) * wc.float().unsqueeze(0)).view(B, L, D)
    if T > 1 and s > 1:
        cut = int(n_prefix) + H * W
        h_full = hf[:, :cut]
        h_rest = hf[:, cut:].reshape(B * (T - 1), H, W, D).permute(0, 3, 1, 2).contiguous()
        h_pool = F.avg_pool2d(h_rest, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=False)
        h_kv = torch.cat([h_full, h_pool.permute(0, 2, 3, 1).reshape(B, (T - 1) * H_k * W_k, D)], dim=1).reshape(M_kv, D).to(dtype=target_dtype)
    else:
        h_kv = hf.reshape(M_kv, D).to(dtype=target_dtype)
    if compute_nvfp4_sglob:
        w_amax = wc.float().abs().max().clamp(min=0.0)
        sq_m = math.sqrt(float(D)) / NVFP4_MAX_PRODUCT
        sg_r = torch.clamp(w_amax * sq_m, min=1e-12).view(1)
        sg_c = torch.clamp(w_amax * ((4.0 * sq_m) if use_rht else sq_m), min=1e-12).view(1)
    else:
        sg_r = _gen9_empty_sentinel(dev, torch.float32)
        sg_c = _gen9_empty_sentinel(dev, torch.float32)
    return (x_sum_t if store_x_sum else _gen9_empty_sentinel(dev, target_dtype)), rstd, h_kv, sg_r, sg_c


def _impl_gen9_split2_bf16(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if src.ndim != 2 or (src.shape[1] % 2 != 0):
        raise ValueError(f"Expected 2D [M, 2*N] tensor, got {tuple(src.shape)}")
    sc = src.contiguous()
    M, N2 = sc.shape
    N = N2 // 2
    if M == 0 or N == 0:
        return torch.empty((M, N), device=sc.device, dtype=sc.dtype), torch.empty((M, N), device=sc.device, dtype=sc.dtype)
    if _HAS_TRITON and sc.is_cuda:
        a = torch.empty((M, N), device=sc.device, dtype=sc.dtype)
        b = torch.empty((M, N), device=sc.device, dtype=sc.dtype)
        BR, BC = 32, 128
        grid = (_ceil_div(M, BR), _ceil_div(N, BC))
        ck_key = ("split2", sc.device.index, sc.dtype, _gen9_int_spec_tag(M), _gen9_int_spec_tag(N))
        _gen9_fast_triton_launch(
            _gen9_split2_bf16_kernel, ck_key, grid, (sc, a, b, M, N),
            {"BLOCK_R": BR, "BLOCK_C": BC, "num_warps": 4}, sc.device,
        )
        return a, b
    return sc[:, :N].contiguous(), sc[:, N:].contiguous()


def _impl_gen9_split3_bf16(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if src.ndim != 2 or (src.shape[1] % 3 != 0):
        raise ValueError(f"Expected 2D [M, 3*N] tensor, got {tuple(src.shape)}")
    sc = src.contiguous()
    M, N3 = sc.shape
    N = N3 // 3
    if M == 0 or N == 0:
        return (
            torch.empty((M, N), device=sc.device, dtype=sc.dtype),
            torch.empty((M, N), device=sc.device, dtype=sc.dtype),
            torch.empty((M, N), device=sc.device, dtype=sc.dtype),
        )
    if _HAS_TRITON and sc.is_cuda:
        a = torch.empty((M, N), device=sc.device, dtype=sc.dtype)
        b = torch.empty((M, N), device=sc.device, dtype=sc.dtype)
        c = torch.empty((M, N), device=sc.device, dtype=sc.dtype)
        BR, BC = 32, 128
        grid = (_ceil_div(M, BR), _ceil_div(N, BC))
        ck_key = ("split3", sc.device.index, sc.dtype, _gen9_int_spec_tag(M), _gen9_int_spec_tag(N))
        _gen9_fast_triton_launch(
            _gen9_split3_bf16_kernel, ck_key, grid, (sc, a, b, c, M, N),
            {"BLOCK_R": BR, "BLOCK_C": BC, "num_warps": 4}, sc.device,
        )
        return a, b, c
    return sc[:, :N].contiguous(), sc[:, N : 2 * N].contiguous(), sc[:, 2 * N :].contiguous()


@torch.library.custom_op("gb300_lab::gen9_mxfp8_quant_u32_v1", mutates_args=())
def _gen9_mxfp8_quant_u32_v1(
    x: torch.Tensor, out_is_e5m2: bool, need_row: bool, need_col: bool, round_fp32: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_mxfp8_quant_u32(x, out_is_e5m2, need_row, need_col, round_fp32)


@_gen9_mxfp8_quant_u32_v1.register_fake
def _(x: torch.Tensor, out_is_e5m2: bool, need_row: bool, need_col: bool, round_fp32: bool = True):
    R, C = x.shape
    R_pad = _pad_up(R, 32)
    nr = _ceil_div(R_pad, 128)
    nc = _ceil_div(C, 128)
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    dev = x.device
    return (
        torch.empty((R_pad if R > 0 else 0, C), device=dev, dtype=out_dt) if need_row else torch.empty((0,), device=dev, dtype=out_dt),
        torch.empty((nr * 128 if R > 0 else 0, nc * 4), device=dev, dtype=torch.float8_e8m0fnu) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((C, R_pad if R > 0 else 0), device=dev, dtype=out_dt) if need_col else torch.empty((0,), device=dev, dtype=out_dt),
        torch.empty((nc * 128, nr * 4 if R > 0 else 0), device=dev, dtype=torch.float8_e8m0fnu) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
    )


@torch.library.custom_op("gb300_lab::gen9_mxfp8_quant_packed2_u32_v1", mutates_args=())
def _gen9_mxfp8_quant_packed2_u32_v1(
    x0: torch.Tensor, x1: torch.Tensor, pack_axis: int, out_is_e5m2: bool, need_row: bool, need_col: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_mxfp8_quant_packed2_u32(x0, x1, pack_axis, out_is_e5m2, need_row, need_col)


@_gen9_mxfp8_quant_packed2_u32_v1.register_fake
def _(x0: torch.Tensor, x1: torch.Tensor, pack_axis: int, out_is_e5m2: bool, need_row: bool, need_col: bool):
    R, C = x0.shape
    R_pad = _pad_up(R, 32)
    nr = _ceil_div(R_pad, 128)
    nc = _ceil_div(C, 128)
    pa = int(pack_axis)
    out_R = 2 * R_pad if pa == 0 else R_pad
    out_C = C if pa == 0 else 2 * C
    out_nr = 2 * nr if pa == 0 else nr
    out_nc = nc if pa == 0 else 2 * nc
    out_dt = torch.float8_e5m2 if out_is_e5m2 else torch.float8_e4m3fn
    dev = x0.device
    return (
        torch.empty((out_R if R > 0 else 0, out_C), device=dev, dtype=out_dt) if need_row else torch.empty((0,), device=dev, dtype=out_dt),
        torch.empty((out_nr * 128 if R > 0 else 0, out_nc * 4), device=dev, dtype=torch.float8_e8m0fnu) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((out_C, out_R if R > 0 else 0), device=dev, dtype=out_dt) if need_col else torch.empty((0,), device=dev, dtype=out_dt),
        torch.empty((out_nc * 128, out_nr * 4 if R > 0 else 0), device=dev, dtype=torch.float8_e8m0fnu) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
    )


@torch.library.custom_op("gb300_lab::gen9_add_rmsnorm_asym_pool_v1", mutates_args=())
def _gen9_add_rmsnorm_asym_pool_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    compute_nvfp4_sglob: bool,
    use_rht: bool,
    B: int,
    L: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_add_rmsnorm_asym_pool(
        x, residual, weight, eps, has_residual, store_x_sum, compute_nvfp4_sglob, use_rht,
        B, L, n_prefix, T, H, W, stride,
    )


@_gen9_add_rmsnorm_asym_pool_v1.register_fake
def _(
    x, residual, weight, eps, has_residual, store_x_sum, compute_nvfp4_sglob, use_rht,
    B, L, n_prefix, T, H, W, stride,
):
    M, D = x.shape
    s = max(1, int(stride))
    H_k = _ceil_div(H, s)
    W_k = _ceil_div(W, s)
    M_kv = B * (int(n_prefix) + H * W + max(0, T - 1) * H_k * W_k)
    dt = _resolve_cuda_compute_dtype(x)
    dev = x.device
    return (
        torch.empty((M, D), device=dev, dtype=dt) if store_x_sum else torch.empty((0,), device=dev, dtype=dt),
        torch.empty((M,), device=dev, dtype=torch.float32),
        torch.empty((M_kv, D), device=dev, dtype=dt),
        torch.empty((1,), device=dev, dtype=torch.float32) if compute_nvfp4_sglob else torch.empty((0,), device=dev, dtype=torch.float32),
        torch.empty((1,), device=dev, dtype=torch.float32) if compute_nvfp4_sglob else torch.empty((0,), device=dev, dtype=torch.float32),
    )


@torch.library.custom_op("gb300_lab::gen9_split2_bf16_v1", mutates_args=())
def _gen9_split2_bf16_v1(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _impl_gen9_split2_bf16(src)


@_gen9_split2_bf16_v1.register_fake
def _(src: torch.Tensor):
    M, N2 = src.shape
    return torch.empty((M, N2 // 2), device=src.device, dtype=src.dtype), torch.empty((M, N2 // 2), device=src.device, dtype=src.dtype)


@torch.library.custom_op("gb300_lab::gen9_split3_bf16_v1", mutates_args=())
def _gen9_split3_bf16_v1(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_gen9_split3_bf16(src)


@_gen9_split3_bf16_v1.register_fake
def _(src: torch.Tensor):
    M, N3 = src.shape
    N = N3 // 3
    return (
        torch.empty((M, N), device=src.device, dtype=src.dtype),
        torch.empty((M, N), device=src.device, dtype=src.dtype),
        torch.empty((M, N), device=src.device, dtype=src.dtype),
    )


# Public `torch.library.Library("gb300_lab", "IMPL")` `AutocastCUDA` registrations
_GEN9_AUTOCAST_LIB = torch.library.Library("gb300_lab", "IMPL")


def _ac_gen9_mxfp8_quant_u32(x, out_is_e5m2, need_row, need_col, round_fp32=True):
    dt = torch.get_autocast_dtype("cuda")
    xc = _cast_cuda_autocast_fp(x, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _gen9_mxfp8_quant_u32_v1(xc, out_is_e5m2, need_row, need_col, round_fp32)


def _ac_gen9_mxfp8_quant_packed2_u32(x0, x1, pack_axis, out_is_e5m2, need_row, need_col):
    dt = torch.get_autocast_dtype("cuda")
    c0 = _cast_cuda_autocast_fp(x0, dt)
    c1 = _cast_cuda_autocast_fp(x1, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _gen9_mxfp8_quant_packed2_u32_v1(c0, c1, pack_axis, out_is_e5m2, need_row, need_col)


def _ac_gen9_add_rmsnorm_asym_pool(
    x, residual, weight, eps, has_residual, store_x_sum, compute_nvfp4_sglob, use_rht,
    B, L, n_prefix, T, H, W, stride,
):
    dt = torch.get_autocast_dtype("cuda")
    xc = _cast_cuda_autocast_fp(x, dt)
    rc = _cast_cuda_autocast_fp(residual, dt) if has_residual else residual
    with torch.amp.autocast("cuda", enabled=False):
        return _gen9_add_rmsnorm_asym_pool_v1(
            xc, rc, weight, eps, has_residual, store_x_sum, compute_nvfp4_sglob, use_rht,
            B, L, n_prefix, T, H, W, stride,
        )


def _ac_gen9_split2_bf16(src):
    dt = torch.get_autocast_dtype("cuda")
    sc = _cast_cuda_autocast_fp(src, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _gen9_split2_bf16_v1(sc)


def _ac_gen9_split3_bf16(src):
    dt = torch.get_autocast_dtype("cuda")
    sc = _cast_cuda_autocast_fp(src, dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _gen9_split3_bf16_v1(sc)


_GEN9_AUTOCAST_LIB.impl("gen9_mxfp8_quant_u32_v1", _ac_gen9_mxfp8_quant_u32, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_mxfp8_quant_packed2_u32_v1", _ac_gen9_mxfp8_quant_packed2_u32, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_add_rmsnorm_asym_pool_v1", _ac_gen9_add_rmsnorm_asym_pool, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_split2_bf16_v1", _ac_gen9_split2_bf16, "AutocastCUDA")
_GEN9_AUTOCAST_LIB.impl("gen9_split3_bf16_v1", _ac_gen9_split3_bf16, "AutocastCUDA")


def _exec_gen9_mxfp8_quant_u32(
    x: torch.Tensor, out_is_e5m2: bool = False, need_row: bool = True, need_col: bool = True,
    round_fp32: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(x):
        return _impl_gen9_mxfp8_quant_u32(x, out_is_e5m2, need_row, need_col, round_fp32)
    return _gen9_mxfp8_quant_u32_v1(x, out_is_e5m2, need_row, need_col, round_fp32)


def _exec_gen9_mxfp8_quant_packed2_u32(
    x0: torch.Tensor,
    x1: torch.Tensor,
    pack_axis: int,
    out_is_e5m2: bool = False,
    need_row: bool = True,
    need_col: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(x0) and _use_eager_fastpath(x1):
        return _impl_gen9_mxfp8_quant_packed2_u32(x0, x1, pack_axis, out_is_e5m2, need_row, need_col)
    return _gen9_mxfp8_quant_packed2_u32_v1(x0, x1, pack_axis, out_is_e5m2, need_row, need_col)


def _exec_gen9_add_rmsnorm_asym_pool(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    compute_nvfp4_sglob: bool,
    use_rht: bool,
    B: int,
    L: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(x):
        return _impl_gen9_add_rmsnorm_asym_pool(
            x, residual, weight, eps, has_residual, store_x_sum, compute_nvfp4_sglob, use_rht,
            B, L, n_prefix, T, H, W, stride,
        )
    return _gen9_add_rmsnorm_asym_pool_v1(
        x, residual, weight, eps, has_residual, store_x_sum, compute_nvfp4_sglob, use_rht,
        B, L, n_prefix, T, H, W, stride,
    )


def _exec_gen9_split2_bf16(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(src):
        return _impl_gen9_split2_bf16(src)
    return _gen9_split2_bf16_v1(src)


def _exec_gen9_split3_bf16(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(src):
        return _impl_gen9_split3_bf16(src)
    return _gen9_split3_bf16_v1(src)


# =============================================================================
# 4. `B1`: Eager `_gen9_fast_triton_launch` Helpers for `second_opt.vos.nvfp4_mlp`
# =============================================================================

def _gen9_exec_nvfp4_mlp_rotate_ring(amax_ring: torch.Tensor) -> None:
    n_sites = int(amax_ring.shape[0])
    if (
        _use_eager_fastpath(amax_ring)
        and amax_ring.is_contiguous()
        and amax_ring.dtype == torch.int32
        and (n_sites & (n_sites - 1) == 0)
        and n_sites > 0
    ):
        ck_key = ("nv4m_rot", amax_ring.device.index, n_sites)
        _gen9_fast_triton_launch(
            _so_nv4m._rotate_amax_ring_kernel,
            ck_key,
            (1,),
            (amax_ring,),
            {"N_SITES": n_sites, "num_warps": 1},
            amax_ring.device,
        )
        return
    _so_nv4m._nvfp4_rotate_amax_ring_v1(amax_ring)


def _gen9_exec_nvfp4_mlp_single_load_delayed(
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
    use_sr_col: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-custom_op-overhead eager launcher for `second_opt.vos.nvfp4_mlp`'s single-load delayed kernel (`B1`)."""
    s_idx = int(site_idx)
    if (
        _use_eager_fastpath(x)
        and (not force_exact_amax)
        and x.ndim == 2
        and (x.shape[1] % 64 == 0)
        and x.shape[0] > 0
        and amax_ring.is_cuda
        and amax_ring.is_contiguous()
        and amax_ring.dtype == torch.int32
        and _so_nv4m._is_ring_site_seeded(amax_ring, s_idx)
        and (need_row or need_col)
    ):
        target_dtype = _resolve_cuda_compute_dtype(x)
        xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
        fm = int(fuse_mode)
        dac = (da.to(dtype=target_dtype) if da.dtype != target_dtype else da).contiguous() if fm == 2 else xc
        R, C = xc.shape
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(C, 128)
        num_c_atoms = _ceil_div(C, 64)
        num_r_atoms = R_pad // 64 if need_col else 1
        dev = xc.device

        s_global = torch.empty((1,), device=dev, dtype=torch.float32)
        if need_row:
            q_row_u8 = torch.empty((R_pad, C // 2), device=dev, dtype=torch.uint8)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8)
        else:
            q_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
            s_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        if need_col:
            q_col_u8 = torch.empty((C, R_pad // 2), device=dev, dtype=torch.uint8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)

        q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else xc
        use_ptx = _so_nv4m._is_blackwell_cuda(dev)
        # bb0530a launch guard (#1276): non-RHT keeps the full 128x128 tile live -> 8 warps (0 spills)
        nw = 8 if (fm == 2 or not use_rht) else 4
        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

        # exact upstream `_launch_single_load_cuda` parity (#1308 P2): SR_COL / seed draw / occupancy follow
        # `use_sr_col` itself (the kernel ignores SR_COL when NEED_COL=False), keeping the global seed counter aligned
        sr_col_on = bool(use_sr_col)
        any_sr = bool(use_sr) or sr_col_on
        if sr_col_on and not _gen9_kernel_has_arg(_so_nv4m._nvfp4_single_load_128x128_kernel, "SR_COL"):
            raise RuntimeError("installed second_opt NVFP4 single-load kernel has no SR_COL support")
        # seed policy mirrors upstream `_nvfp4_single_load_delayed_v1` (bb0530a): drawn iff any SR and auto_sr
        eff_seed = _so_nv4m._next_sr_seed() if (any_sr and auto_sr) else int(sr_seed)
        eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if any_sr else 0
        amax_slot = amax_ring[s_idx, 4:5]
        next_slot = amax_ring[s_idx, 5:6]
        r_args = (
            xc,
            dac,
            q64_mat,
            amax_slot,
            next_slot,
            s_global,
            q_row_u16,
            s_row_u32,
            q_col_u16,
            s_col_u32,
            R,
            R_pad,
            C,
            num_c_atoms,
            num_r_atoms,
            eff_seed_i,
            float(headroom) / NVFP4_MAX_PRODUCT,
        )
        kw = {
            "FUSE_MODE": fm,
            "USE_RHT": bool(use_rht),
            "USE_SR": bool(use_sr),
            "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "TRACK_NEXT_AMAX": True,
            "IS_DELAYED": True,
            "num_warps": nw,
            **({"SR_COL": True} if sr_col_on else {}),
            **_gen9_occupancy_kw(nw, any_sr),
        }
        # Note: amax_slot & next_slot are 4-byte slices (not necessarily 16B aligned); pass 16B alignment check
        # directly on xc/dac/outputs/q64_mat via dedicated cache key using exact pointer-mod-16 tag on slots!
        slot_align_tag = (((amax_slot.data_ptr() & 15) == 0), ((next_slot.data_ptr() & 15) == 0))
        ck_key = (
            "nv4m_sl_del",
            dev.index,
            xc.dtype,
            fm,
            bool(use_rht),
            bool(use_sr),
            use_ptx,
            bool(need_row),
            bool(need_col),
            slot_align_tag,
            _gen9_int_spec_tag(R),
            _gen9_int_spec_tag(R_pad),
            _gen9_int_spec_tag(C),
            _gen9_int_spec_tag(num_c_atoms),
            _gen9_int_spec_tag(num_r_atoms),
            sr_col_on,  # sr_seed is do_not_specialize upstream -> no per-seed specialization tag (#1269 P2)
        )
        other_aligned = all(
            (a.numel() == 0) or ((a.data_ptr() & 15) == 0)
            for a in (xc, dac, q64_mat, s_global, q_row_u16, s_row_u32, q_col_u16, s_col_u32)
        )
        if _GEN9_ENABLE_FAST_LAUNCH and (not torch.compiler.is_compiling()) and other_aligned and (not _gen9_has_triton_hooks()):
            entry = _GEN9_TRITON_CK_CACHE.get(ck_key)
            if entry is not None:
                run_fn, fn_handle, packed_meta, _ck = entry
                stream = torch.cuda.current_stream(dev).cuda_stream
                run_fn(num_r_tiles, num_c_tiles, 1, stream, fn_handle, packed_meta, None, None, None, *r_args)
            else:
                ck = _so_nv4m._nvfp4_single_load_128x128_kernel[(num_r_tiles, num_c_tiles)](*r_args, **kw)
                if ck is not None and hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
                    _GEN9_TRITON_CK_CACHE[ck_key] = (ck.run, ck.function, ck.packed_metadata, ck)
        else:
            _so_nv4m._nvfp4_single_load_128x128_kernel[(num_r_tiles, num_c_tiles)](*r_args, **kw)

        return (
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else _gen9_empty_sentinel(dev, torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else _gen9_empty_sentinel(dev, torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else _gen9_empty_sentinel(dev, torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else _gen9_empty_sentinel(dev, torch.float8_e4m3fn),
            s_global,
        )

    return _so_nv4m._nvfp4_single_load_delayed_v1(
        x, da, amax_ring, s_idx, float(headroom), int(fuse_mode),
        bool(use_rht), bool(use_sr), bool(auto_sr), int(sr_seed),
        bool(need_row), bool(need_col), bool(force_exact_amax), **_gen9_sr_col_kw(use_sr_col),
    )


def _gen9_kernel_has_arg(kernel: Any, name: str) -> bool:
    return name in (getattr(kernel, "arg_names", ()) or ())


def _gen9_fwd_col_sr(use_bwd_sr: bool) -> bool:
    """Mirror upstream ``bb0530a`` CroissAttn Gap #1: SR on the forward-saved (backward-consumed) column operands
    whenever ``use_bwd_sr`` (``_fwd_col_sr``; honours ``set_nvfp4_fwd_col_sr`` / env).  Older upstream -> False."""
    f = getattr(_so_nv4m, "_fwd_col_sr", None)
    return bool(f(bool(use_bwd_sr))) if callable(f) else False


def _gen9_sr_col_kw(sr_col: bool) -> dict[str, Any]:
    """``use_sr_col`` kwarg for upstream quantizers -- passed only when on (older upstream lacks the parameter)."""
    return {"use_sr_col": True} if sr_col else {}


def _gen9_occupancy_kw(num_warps: int, any_sr: bool) -> dict[str, Any]:
    f = getattr(_so_nv4m, "_rtn_occupancy_kw", None)
    return dict(f(int(num_warps), bool(any_sr))) if callable(f) else {}


def _gen9_s2_sr_tail(sr_col_on: bool) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Runtime ``sr_seed`` tail + ``SR_COL`` constexpr for upstream's stage-2 ``_rmsnorm_nvfp4_single_load_128x128``
    (``bb0530a`` added both).  Seed drawn exactly like upstream (``_next_sr_seed() & 0x7FFFFFFF`` iff SR col)."""
    k = getattr(_so_nv4m, "_rmsnorm_nvfp4_single_load_128x128_kernel", None)
    if not _gen9_kernel_has_arg(k, "sr_seed"):
        if sr_col_on:
            raise RuntimeError("installed second_opt stage-2 NVFP4 kernel has no sr_seed / SR_COL support")
        return (), {}
    seed = (_so_nv4m._next_sr_seed() & 0x7FFFFFFF) if sr_col_on else 0
    return (seed,), ({"SR_COL": True} if sr_col_on else {})


def _gen9_exec_nvfp4_mlp_rmsnorm_w6(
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
    """Zero-custom_op-overhead eager launcher for `second_opt.vos.nvfp4_mlp`'s 2-stage `Add+RMSNorm->NVFP4` (`B1`)."""
    if _use_eager_fastpath(x) and x.ndim == 2 and (x.shape[1] % 64 == 0) and 0 < x.shape[1] <= 4096 and x.shape[0] > 0 and (need_row or need_col):
        target_dtype = _resolve_cuda_compute_dtype(x)
        xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
        rc = (residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual).contiguous() if has_residual else xc
        wc = weight.contiguous()
        R, D = xc.shape
        dev = xc.device
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(D, 128)
        num_c_atoms = D // 64
        num_r_atoms = R_pad // 64 if need_col else 1

        x_sum_buf = torch.empty((R, D), device=dev, dtype=target_dtype)
        rstd_buf = torch.empty((R,), device=dev, dtype=torch.float32)
        s_global_row = torch.empty((1,), device=dev, dtype=torch.float32)
        s_global_col = torch.empty((1,), device=dev, dtype=torch.float32)

        block_d = triton.next_power_of_2(D)
        block_r = 2 if block_d >= 4096 else 4
        nw_s1 = 8 if block_d >= 2048 else 4
        s1_args = (xc, rc, wc, x_sum_buf, rstd_buf, s_global_row, s_global_col, R)
        s1_kw = {
            "eps": float(eps),
            "D": D,
            "BLOCK_R": block_r,
            "BLOCK_D": block_d,
            "SQRT_D_OVER_MAX": math.sqrt(float(D)) / NVFP4_MAX_PRODUCT,
            "HAS_RESIDUAL": bool(has_residual),
            "USE_RHT": bool(use_rht),
            "num_warps": nw_s1,
        }
        s1_key = ("nv4m_rn_s1", dev.index, xc.dtype, wc.dtype, D, float(eps), bool(has_residual), bool(use_rht), _gen9_int_spec_tag(R))
        _gen9_fast_triton_launch(_so_nv4m._add_rmsnorm_stats_kernel, s1_key, (_ceil_div(R, block_r),), s1_args, s1_kw, dev)

        if need_row:
            q_row_u8 = torch.empty((R_pad, D // 2), device=dev, dtype=torch.uint8)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8)
        else:
            q_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
            s_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        if need_col:
            q_col_u8 = torch.empty((D, R_pad // 2), device=dev, dtype=torch.uint8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)

        q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else xc
        use_ptx = _so_nv4m._is_blackwell_cuda(dev)
        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

        s2_seed_tail, s2_sr_kw = _gen9_s2_sr_tail(bool(use_sr_col) and bool(need_col))
        s2_nw = 8 if not use_rht else 4  # #1276: non-RHT stage-2 spills 644-784 B at 4 warps, 0 B at 8
        s2_args = (
            x_sum_buf, rstd_buf, wc, q64_mat, s_global_row, s_global_col,
            q_row_u16, s_row_u32, q_col_u16, s_col_u32,
            R, R_pad, D, num_c_atoms, num_r_atoms,
        ) + s2_seed_tail
        s2_kw = {
            "USE_RHT": bool(use_rht),
            "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "num_warps": s2_nw,
            **s2_sr_kw,
            **_gen9_occupancy_kw(s2_nw, bool(s2_sr_kw)),
        }
        s2_key = (
            "nv4m_rn_s2",
            bool(s2_sr_kw),
            s2_nw,
            dev.index,
            xc.dtype,
            wc.dtype,
            bool(use_rht),
            use_ptx,
            bool(need_row),
            bool(need_col),
            _gen9_int_spec_tag(R),
            _gen9_int_spec_tag(R_pad),
            _gen9_int_spec_tag(D),
            _gen9_int_spec_tag(num_c_atoms),
            _gen9_int_spec_tag(num_r_atoms),
        )
        _gen9_fast_triton_launch(
            _so_nv4m._rmsnorm_nvfp4_single_load_128x128_kernel, s2_key, (num_r_tiles, num_c_tiles), s2_args, s2_kw, dev
        )
        return (
            x_sum_buf if store_x_sum else _gen9_empty_sentinel(dev, target_dtype),
            rstd_buf if store_rstd else _gen9_empty_sentinel(dev, torch.float32),
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else _gen9_empty_sentinel(dev, torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else _gen9_empty_sentinel(dev, torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else _gen9_empty_sentinel(dev, torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else _gen9_empty_sentinel(dev, torch.float8_e4m3fn),
            s_global_row,
            s_global_col,
        )

    return _so_nv4m._fused_rmsnorm_nvfp4_w6_v1(
        x, residual, weight, float(eps),
        bool(has_residual), bool(store_x_sum), bool(store_rstd),
        bool(use_rht), bool(need_row), bool(need_col), **_gen9_sr_col_kw(use_sr_col),
    )


def _gen9_exec_nvfp4_rmsnorm_stage2_from_xsum(
    x_sum: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    s_global_row: torch.Tensor,
    s_global_col: torch.Tensor,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Stage-2 `128×128` `tcgen05` Q64-RHT NVFP4 quant directly from pre-computed `(x_sum, rstd, s_global)`."""
    R, D = x_sum.shape
    dev = x_sum.device
    if _use_eager_fastpath(x_sum) and (D % 64 == 0) and R > 0 and (need_row or need_col):
        R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(D, 128)
        num_c_atoms = D // 64
        num_r_atoms = R_pad // 64 if need_col else 1
        if need_row:
            q_row_u8 = torch.empty((R_pad, D // 2), device=dev, dtype=torch.uint8)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8)
        else:
            q_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
            s_row_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        if need_col:
            q_col_u8 = torch.empty((D, R_pad // 2), device=dev, dtype=torch.uint8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else x_sum
        use_ptx = _so_nv4m._is_blackwell_cuda(dev)
        wc = weight.contiguous()
        q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
        s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
        s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32
        s2_seed_tail, s2_sr_kw = _gen9_s2_sr_tail(bool(use_sr_col) and bool(need_col))
        s2_nw = 8 if not use_rht else 4  # #1276: non-RHT stage-2 spills 644-784 B at 4 warps, 0 B at 8
        s2_args = (
            x_sum, rstd, wc, q64_mat, s_global_row, s_global_col,
            q_row_u16, s_row_u32, q_col_u16, s_col_u32,
            R, R_pad, D, num_c_atoms, num_r_atoms,
        ) + s2_seed_tail
        s2_kw = {
            "USE_RHT": bool(use_rht),
            "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "num_warps": s2_nw,
            **s2_sr_kw,
            **_gen9_occupancy_kw(s2_nw, bool(s2_sr_kw)),
        }
        s2_key = (
            "nv4m_rn_s2",
            bool(s2_sr_kw),
            s2_nw,
            dev.index,
            x_sum.dtype,
            wc.dtype,
            bool(use_rht),
            use_ptx,
            bool(need_row),
            bool(need_col),
            _gen9_int_spec_tag(R),
            _gen9_int_spec_tag(R_pad),
            _gen9_int_spec_tag(D),
            _gen9_int_spec_tag(num_c_atoms),
            _gen9_int_spec_tag(num_r_atoms),
        )
        _gen9_fast_triton_launch(
            _so_nv4m._rmsnorm_nvfp4_single_load_128x128_kernel, s2_key, (num_r_tiles, num_c_tiles), s2_args, s2_kw, dev
        )
        return (
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else _gen9_empty_sentinel(dev, torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else _gen9_empty_sentinel(dev, torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else _gen9_empty_sentinel(dev, torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else _gen9_empty_sentinel(dev, torch.float8_e4m3fn),
        )

    # Fallback via PyTorch / custom_op reference
    hf = x_sum.float() * rstd.float().unsqueeze(-1) * weight.float().unsqueeze(0)
    sr_col_fb = bool(use_sr_col) and bool(need_col)
    seed_fb = (_so_nv4m._next_sr_seed() & 0x7FFFFFFF) if sr_col_fb else 0
    qr, sr, qc, sc, _, _ = _so_nv4m._nvfp4_single_load_pytorch_impl(
        hf.to(dtype=x_sum.dtype), hf.to(dtype=x_sum.dtype), 0, bool(use_rht), False, seed_fb,
        bool(need_row), bool(need_col), s_global_override=s_global_row, **_gen9_sr_col_kw(sr_col_fb),
    )
    if need_col and use_rht:
        _, _, qc, sc, _, _ = _so_nv4m._nvfp4_single_load_pytorch_impl(
            hf.to(dtype=x_sum.dtype), hf.to(dtype=x_sum.dtype), 0, bool(use_rht), False, seed_fb,
            False, True, s_global_override=s_global_col, **_gen9_sr_col_kw(sr_col_fb),
        )
    return qr, sr, qc, sc


def _gen9_exec_mxfp8_relu2_fwd(h_pre: torch.Tensor, dual_axis: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(h_pre) and h_pre.ndim == 2 and (h_pre.shape[1] % 32 == 0) and h_pre.shape[0] > 0:
        target_dtype = _resolve_cuda_compute_dtype(h_pre)
        hc = (h_pre.to(dtype=target_dtype) if h_pre.dtype != target_dtype else h_pre).contiguous()
        R, C = hc.shape
        R_pad = _pad_up(R, 32)
        nr, nc = _ceil_div(R_pad, 128), _ceil_div(C, 128)
        dev = hc.device
        out_dt = torch.float8_e4m3fn
        q_row = torch.empty((R_pad, C), device=dev, dtype=out_dt)
        s_row_u8 = torch.empty((nr * 128, nc * 4), device=dev, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, R_pad), device=dev, dtype=out_dt)
            s_col_u8 = torch.empty((nc * 128, nr * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = _gen9_empty_sentinel(dev, out_dt)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        ck_key = ("m8_r2_fwd", dev.index, hc.dtype, bool(dual_axis), _gen9_int_spec_tag(R), _gen9_int_spec_tag(R_pad), _gen9_int_spec_tag(C), _gen9_int_spec_tag(nr), _gen9_int_spec_tag(nc))
        _gen9_fast_triton_launch(
            _so_fp8f._mxfp8_relu2_fwd_quant_kernel, ck_key, (nr, nc),
            (hc, q_row, s_row_u8.view(-1), q_col_t if dual_axis else q_row, s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1), R, R_pad, C, nr, nc),
            {"FP8_MAX": FP8_E4M3_MAX, "DUAL_AXIS": bool(dual_axis), "num_warps": 4}, dev,
        )
        return q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu) if dual_axis else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu)
    return _so_fp8f._mxfp8_relu2_fwd_quant_v1(h_pre, bool(dual_axis))


def _gen9_exec_mxfp8_relu2_bwd(h_pre: torch.Tensor, da: torch.Tensor, dual_axis: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(h_pre) and h_pre.ndim == 2 and da.shape == h_pre.shape and (h_pre.shape[1] % 32 == 0) and h_pre.shape[0] > 0:
        target_dtype = _resolve_cuda_compute_dtype(h_pre)
        hc = (h_pre.to(dtype=target_dtype) if h_pre.dtype != target_dtype else h_pre).contiguous()
        dac = (da.to(dtype=target_dtype) if da.dtype != target_dtype else da).contiguous()
        R, C = hc.shape
        R_pad = _pad_up(R, 32)
        nr, nc = _ceil_div(R_pad, 128), _ceil_div(C, 128)
        dev = hc.device
        out_dt = torch.float8_e4m3fn
        q_row = torch.empty((R_pad, C), device=dev, dtype=out_dt)
        s_row_u8 = torch.empty((nr * 128, nc * 4), device=dev, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, R_pad), device=dev, dtype=out_dt)
            s_col_u8 = torch.empty((nc * 128, nr * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = _gen9_empty_sentinel(dev, out_dt)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        ck_key = ("m8_r2_bwd", dev.index, hc.dtype, bool(dual_axis), _gen9_int_spec_tag(R), _gen9_int_spec_tag(R_pad), _gen9_int_spec_tag(C), _gen9_int_spec_tag(nr), _gen9_int_spec_tag(nc))
        _gen9_fast_triton_launch(
            _so_fp8f._mxfp8_relu2_bwd_quant_kernel, ck_key, (nr, nc),
            (hc, dac, q_row, s_row_u8.view(-1), q_col_t if dual_axis else q_row, s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1), R, R_pad, C, nr, nc),
            {"FP8_MAX": FP8_E4M3_MAX, "DUAL_AXIS": bool(dual_axis), "num_warps": 4}, dev,
        )
        return q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu) if dual_axis else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu)
    return _so_fp8f._mxfp8_relu2_bwd_quant_v1(h_pre, da, bool(dual_axis))


def _gen9_exec_mxfp8_bhld_to_blc(attn_bhld: torch.Tensor, dual_axis: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_eager_fastpath(attn_bhld) and attn_bhld.ndim == 4 and attn_bhld.shape[0] > 0 and attn_bhld.shape[2] > 0:
        target_dtype = _resolve_cuda_compute_dtype(attn_bhld)
        xc = attn_bhld.to(dtype=target_dtype) if attn_bhld.dtype != target_dtype else attn_bhld
        if xc.stride(-1) != 1:
            xc = xc.contiguous()
        B, H, L, D = xc.shape
        C = H * D
        if (D % 32 == 0) and (C % 32 == 0):
            R = B * L
            R_pad = _pad_up(R, 32)
            nr, nc = _ceil_div(R_pad, 128), _ceil_div(C, 128)
            dev = xc.device
            out_dt = torch.float8_e4m3fn
            q_row = torch.empty((R_pad, C), device=dev, dtype=out_dt)
            s_row_u8 = torch.empty((nr * 128, nc * 4), device=dev, dtype=torch.uint8)
            if dual_axis:
                q_col_t = torch.empty((C, R_pad), device=dev, dtype=out_dt)
                s_col_u8 = torch.empty((nc * 128, nr * 4), device=dev, dtype=torch.uint8)
            else:
                q_col_t = _gen9_empty_sentinel(dev, out_dt)
                s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
            sb, sh, sl, _ = xc.stride()
            ck_key = (
                "m8_bhld_32", dev.index, xc.dtype, D, bool(dual_axis),
                _gen9_int_spec_tag(sb), _gen9_int_spec_tag(sh), _gen9_int_spec_tag(sl),
                _gen9_int_spec_tag(L), _gen9_int_spec_tag(R), _gen9_int_spec_tag(R_pad),
                _gen9_int_spec_tag(C), _gen9_int_spec_tag(nr), _gen9_int_spec_tag(nc),
            )
            _gen9_fast_triton_launch(
                _gen9_mxfp8_quant_bhld_to_blc_32x128_u32_kernel,
                ck_key,
                (nr * 4, nc),
                (
                    xc,
                    q_row,
                    s_row_u8.view(-1).view(torch.uint32),
                    q_col_t if dual_axis else q_row,
                    s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
                    sb, sh, sl,
                    L, R, R_pad, C,
                    nr, nc,
                ),
                {"D": D, "FP8_MAX": FP8_E4M3_MAX, "DUAL_AXIS": bool(dual_axis), "num_warps": 4},
                dev,
            )
            return q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu) if dual_axis else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu)
    return _so_a3d._mxfp8_quant_bhld_to_blc_v1(attn_bhld, bool(dual_axis))


def _gen9_exec_asym_kv_pool_mxfp8(
    x: torch.Tensor, rstd: torch.Tensor, weight: torch.Tensor,
    B: int, L: int, n_prefix: int, T: int, H: int, W: int, stride: int, dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s = max(1, int(stride))
    if _use_eager_fastpath(x) and x.ndim == 2 and (x.shape[1] % 32 == 0) and T > 1 and s in (2, 3, 4):
        target_dtype = _resolve_cuda_compute_dtype(x)
        xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
        rstdc = rstd.contiguous()
        wc = weight.contiguous()
        _, D = xc.shape
        H_k, W_k = _ceil_div(H, s), _ceil_div(W, s)
        L_kv = int(n_prefix) + H * W + max(0, T - 1) * H_k * W_k
        M_kv = B * L_kv
        M_kv_pad = _pad_up(M_kv, 32)
        nr, nc = _ceil_div(M_kv_pad, 128), _ceil_div(D, 128)
        dev = xc.device
        out_dt = torch.float8_e4m3fn
        q_row = torch.empty((M_kv_pad, D), device=dev, dtype=out_dt)
        s_row_u8 = torch.empty((nr * 128, nc * 4), device=dev, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((D, M_kv_pad), device=dev, dtype=out_dt)
            s_col_u8 = torch.empty((nc * 128, nr * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = _gen9_empty_sentinel(dev, out_dt)
            s_col_u8 = _gen9_empty_sentinel(dev, torch.uint8)
        ck_key = (
            "m8_asym_pool", dev.index, xc.dtype, wc.dtype, s, bool(dual_axis),
            _gen9_int_spec_tag(M_kv), _gen9_int_spec_tag(M_kv_pad), _gen9_int_spec_tag(D),
            _gen9_int_spec_tag(L), _gen9_int_spec_tag(L_kv), _gen9_int_spec_tag(int(n_prefix)),
            _gen9_int_spec_tag(H), _gen9_int_spec_tag(W), _gen9_int_spec_tag(H_k), _gen9_int_spec_tag(W_k),
            _gen9_int_spec_tag(nr), _gen9_int_spec_tag(nc),
        )
        _gen9_fast_triton_launch(
            _so_fp8f._asym_kv_pool_mxfp8_quant_kernel, ck_key, (nr * 4, nc),
            (
                xc, rstdc, wc, q_row, s_row_u8.view(-1),
                q_col_t if dual_axis else q_row, s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
                M_kv, M_kv_pad, D, L, L_kv, int(n_prefix), H, W, H_k, W_k, nr, nc,
            ),
            {"STRIDE": s, "FP8_MAX": FP8_E4M3_MAX, "DUAL_AXIS": bool(dual_axis), "num_warps": 4}, dev,
        )
        return q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu) if dual_axis else _gen9_empty_sentinel(dev, torch.float8_e8m0fnu)
    return _so_fp8f._asym_kv_pool_mxfp8_quant_v1(x, rstd, weight, B, L, n_prefix, T, H, W, s, bool(dual_axis))


# =============================================================================
# 5. Autograd Functions (`B1`, `B2` Q1-v2, `C1` Fast MXFP8)
# =============================================================================

class _Gen9AddRMSNormNVFP4MLPFastFn(torch.autograd.Function):
    """`B1`: Exact `1716a62` `nvfp4_mlp` `Add+RMSNorm2 + ReLU² MLP` with `_gen9_fast_triton_launch` (`42` launches/step)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        res_2d: torch.Tensor,
        nw: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        amax_ring: torch.Tensor | None,
        eps: float,
        use_rht: bool,
        use_bwd_sr: bool,
        headrooms: tuple[float, ...],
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
        empty = _gen9_empty_sentinel(x_2d.device, x_2d.dtype) if _use_eager_fastpath(x_2d) else x_2d.new_empty((0,))
        delayed = bool(amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            if delayed and (not _so_nv4m._is_checkpoint_recomputing()):
                assert amax_ring is not None
                _gen9_exec_nvfp4_mlp_rotate_ring(amax_ring)

            # bb0530a CroissAttn Gap #1 parity: SR on every forward-saved col operand iff `_fwd_col_sr(use_bwd_sr)`
            sr_col = _gen9_fwd_col_sr(use_bwd_sr)
            x_sum, rstd, h2_row, sh2_row, h2_col_t, sh2_col, sh2_g_row, sh2_g_col = _gen9_exec_nvfp4_mlp_rmsnorm_w6(
                x_2d, res_2d, nw, float(eps), True, True, need_norm_bwd, bool(use_rht), True, bool(need_dw1),
                use_sr_col=sr_col,
            )
            if delayed:
                assert amax_ring is not None
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _gen9_exec_nvfp4_mlp_single_load_delayed(
                    w1, empty, amax_ring, _so_nv4m.SITE_W1, float(headrooms[_so_nv4m.SITE_W1]), 0,
                    bool(use_rht), False, True, 0, True, need_norm_bwd, False, use_sr_col=sr_col,
                )
            else:
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _so_nv4m._nvfp4_quant_dual_auto_sr_v1(
                    w1, empty, 0, bool(use_rht), False, True, need_norm_bwd, **_gen9_sr_col_kw(sr_col)
                )
            h_pre_pad = _nvfp4_scaled_mm_v2(h2_row, sh2_row, sh2_g_row, w1_row.t(), sw1_row, sw1_g)
            del h2_row, sh2_row, sh2_g_row, w1_row, sw1_row
            h_pre = h_pre_pad.narrow(0, 0, M) if h_pre_pad.shape[0] != M else h_pre_pad

            if delayed:
                assert amax_ring is not None
                a_row, sa_row, a_col_t, sa_col, sa_g = _gen9_exec_nvfp4_mlp_single_load_delayed(
                    h_pre, empty, amax_ring, _so_nv4m.SITE_A, float(headrooms[_so_nv4m.SITE_A]), 1,
                    bool(use_rht), False, True, 0, True, bool(need_dw2), False, use_sr_col=sr_col,
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _gen9_exec_nvfp4_mlp_single_load_delayed(
                    w2, empty, amax_ring, _so_nv4m.SITE_W2, float(headrooms[_so_nv4m.SITE_W2]), 0,
                    bool(use_rht), False, True, 0, True, need_dh, False, use_sr_col=sr_col,
                )
            else:
                a_row, sa_row, a_col_t, sa_col, sa_g = _so_nv4m._nvfp4_quant_dual_auto_sr_v1(
                    h_pre, empty, 1, bool(use_rht), False, True, bool(need_dw2), **_gen9_sr_col_kw(sr_col)
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _so_nv4m._nvfp4_quant_dual_auto_sr_v1(
                    w2, empty, 0, bool(use_rht), False, True, need_dh, **_gen9_sr_col_kw(sr_col)
                )
            mlp_out = _nvfp4_scaled_mm_v2(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g)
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
            ctx.amax_ring = amax_ring
            ctx.meta = (
                M, bool(use_rht), bool(use_bwd_sr), delayed, headrooms,
                x_2d.dtype, res_2d.dtype, nw.dtype, w1.dtype, w2.dtype,
            )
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
            return (None,) * 15

        (
            x_sum, rstd, nw, h_pre,
            h2_col_t, sh2_col, sh2_g,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
        ) = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        M, use_rht, use_bwd_sr, delayed, headrooms, x_dtype, res_dtype, nw_dtype, w1_dtype, w2_dtype = ctx.meta

        if grad_mlp_out is None:
            dx_in = grad_x_sum.to(dtype=x_dtype) if (need_dx and grad_x_sum is not None) else None
            dr_in = grad_x_sum.to(dtype=res_dtype) if (need_dres and grad_x_sum is not None) else None
            dnw = torch.zeros_like(nw, dtype=nw_dtype) if need_dnw else None
            return (dx_in, dr_in, dnw, None, None) + (None,) * 10

        dy = grad_mlp_out.contiguous()
        empty = _gen9_empty_sentinel(dy.device, dy.dtype) if _use_eager_fastpath(dy) else dy.new_empty((0,))
        dx_out = dres_out = dnw_out = dw1_out = dw2_out = None

        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _gen9_exec_nvfp4_mlp_single_load_delayed(
                    dy, empty, amax_ring, _so_nv4m.SITE_DY, float(headrooms[_so_nv4m.SITE_DY]), 0,
                    use_rht, use_bwd_sr, True, 0, need_dh, need_dw2, False,
                )
            else:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _so_nv4m._nvfp4_quant_dual_auto_sr_v1(
                    dy, empty, 0, use_rht, use_bwd_sr, need_dh, need_dw2
                )
            if need_dw2:
                dw2_out = _nvfp4_wgrad_mm_v2(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, w2_dtype)
            del dy_col_t, sdy_col

            if need_dh:
                da_pad = _nvfp4_scaled_mm_v2(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                del dy_row, sdy_row
                da = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad
                if delayed:
                    assert amax_ring is not None
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _gen9_exec_nvfp4_mlp_single_load_delayed(
                        h_pre, da, amax_ring, _so_nv4m.SITE_DH, float(headrooms[_so_nv4m.SITE_DH]), 2,
                        use_rht, use_bwd_sr, True, 0, need_norm_bwd, need_dw1, False,
                    )
                else:
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _so_nv4m._nvfp4_quant_dual_auto_sr_v1(
                        h_pre, da, 2, use_rht, use_bwd_sr, need_norm_bwd, need_dw1
                    )
                del da, da_pad
                if need_dw1:
                    dw1_out = _nvfp4_wgrad_mm_v2(dh_col_t, sdh_col, sdh_g, h2_col_t.t(), sh2_col, sh2_g, w1_dtype)
                del dh_col_t, sdh_col
                if need_norm_bwd:
                    dh2 = _nvfp4_scaled_mm_v2(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    del dh_row, sdh_row
                    if dh2.shape[0] != M:
                        dh2 = dh2.narrow(0, 0, M)
                    has_gx = grad_x_sum is not None
                    dx_sum, dnw_raw = _so_nv4q._exec_rmsnorm_bwd_multi(
                        x_sum, nw, dh2, empty, empty, empty,
                        grad_x_sum.contiguous() if has_gx else empty,
                        rstd,
                        False, False, False, has_gx,
                    )
                    if need_dx:
                        dx_out = dx_sum.to(dtype=x_dtype) if dx_sum.dtype != x_dtype else dx_sum
                    if need_dres:
                        dres_out = dx_sum.to(dtype=res_dtype) if dx_sum.dtype != res_dtype else dx_sum
                    if need_dnw:
                        dnw_out = dnw_raw.to(dtype=nw_dtype) if dnw_raw.dtype != nw_dtype else dnw_raw

        return (dx_out, dres_out, dnw_out, dw1_out, dw2_out) + (None,) * 10


def gen9_add_rmsnorm_nvfp4_relu2_mlp(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    amax_ring: torch.Tensor | None = None,
    eps: float = 1e-6,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    headrooms: tuple[float, ...] = _so_nv4m.DEFAULT_SITE_HEADROOMS,
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    D = orig_shape[-1]
    M = x.numel() // D
    x_2d = x.reshape(M, D)
    res_2d = residual.reshape(M, D)
    grad_en = torch.is_grad_enabled()
    x_sum_2d, out_2d = _Gen9AddRMSNormNVFP4MLPFastFn.apply(
        x_2d, res_2d, norm_weight, w1, w2, amax_ring, float(eps),
        bool(use_rht), bool(use_bwd_sr), tuple(headrooms),
        grad_en and x_2d.requires_grad,
        grad_en and res_2d.requires_grad,
        grad_en and norm_weight.requires_grad,
        grad_en and w1.requires_grad,
        grad_en and w2.requires_grad,
    )
    return x_sum_2d.view(orig_shape), out_2d.view(orig_shape)


class _Gen9AddRMSNormMXFP8MLPFastFn(torch.autograd.Function):
    """`B1` + `C1`: Fast `Add+RMSNorm2 + ReLU² MXFP8 MLP` using `_mxfp8_scaled_mm_v2` + `u32` scales (zero `F.scaled_mm`)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        res_2d: torch.Tensor,
        nw: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        eps: float,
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
        empty = _gen9_empty_sentinel(x_2d.device, x_2d.dtype) if _use_eager_fastpath(x_2d) else x_2d.new_empty((0,))

        with torch.amp.autocast("cuda", enabled=False):
            x_sum, _, rstd, h2_r, sh2_r, h2_c, sh2_c = _so_nv4q._exec_rmsnorm_mxfp8_quant(
                x_2d, res_2d, nw, float(eps), True, False, bool(need_dw1),
            )
            w1_r, sw1_r, w1_c, sw1_c = _exec_gen9_mxfp8_quant_u32(w1, False, True, need_norm_bwd)
            h_pre_pad = _mxfp8_scaled_mm_v2(h2_r, sh2_r, w1_r.t(), sw1_r)
            del h2_r, sh2_r, w1_r, sw1_r
            h_pre = h_pre_pad.narrow(0, 0, M) if h_pre_pad.shape[0] != M else h_pre_pad

            a_r, sa_r, a_c, sa_c = _gen9_exec_mxfp8_relu2_fwd(h_pre, bool(need_dw2))
            w2_r, sw2_r, w2_c, sw2_c = _exec_gen9_mxfp8_quant_u32(w2, False, True, need_dh)
            mlp_out = _mxfp8_scaled_mm_v2(a_r, sa_r, w2_r.t(), sw2_r)
            del a_r, sa_r, w2_r, sw2_r
            if mlp_out.shape[0] != M:
                mlp_out = mlp_out.narrow(0, 0, M)

        if need_bwd:
            ctx.save_for_backward(
                x_sum if need_norm_bwd else empty,
                rstd if need_norm_bwd else empty,
                nw if need_norm_bwd else empty,
                h_pre if need_dh else empty,
                h2_c if need_dw1 else empty,
                sh2_c if need_dw1 else empty,
                w1_c if need_norm_bwd else empty,
                sw1_c if need_norm_bwd else empty,
                a_c if need_dw2 else empty,
                sa_c if need_dw2 else empty,
                w2_c if need_dh else empty,
                sw2_c if need_dh else empty,
            )
            ctx.meta = (M, x_2d.dtype, res_2d.dtype, nw.dtype, w1.dtype, w2.dtype)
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
            return (None,) * 11

        x_sum, rstd, nw, h_pre, h2_c, sh2_c, w1_c, sw1_c, a_c, sa_c, w2_c, sw2_c = ctx.saved_tensors
        M, x_dt, res_dt, nw_dt, w1_dt, w2_dt = ctx.meta

        if grad_mlp_out is None:
            dx_in = grad_x_sum.to(dtype=x_dt) if (need_dx and grad_x_sum is not None) else None
            dr_in = grad_x_sum.to(dtype=res_dt) if (need_dres and grad_x_sum is not None) else None
            dnw = torch.zeros_like(nw, dtype=nw_dt) if need_dnw else None
            return (dx_in, dr_in, dnw, None, None) + (None,) * 6

        dy = grad_mlp_out.contiguous()
        empty = _gen9_empty_sentinel(dy.device, dy.dtype) if _use_eager_fastpath(dy) else dy.new_empty((0,))
        dx_out = dres_out = dnw_out = dw1_out = dw2_out = None

        with torch.amp.autocast("cuda", enabled=False):
            dy_r, sdy_r, dy_c, sdy_c = _exec_gen9_mxfp8_quant_u32(dy, False, need_dh, need_dw2)
            if need_dw2:
                dw2_out = _mxfp8_wgrad_mm_v2(dy_c, sdy_c, a_c, sa_c, w2_dt)
            del dy_c, sdy_c
            if need_dh:
                da_pad = _mxfp8_scaled_mm_v2(dy_r, sdy_r, w2_c.t(), sw2_c)
                del dy_r, sdy_r
                da = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad
                dh_r, sdh_r, dh_c, sdh_c = _gen9_exec_mxfp8_relu2_bwd(h_pre, da, bool(need_dw1))
                del da, da_pad
                if need_dw1:
                    dw1_out = _mxfp8_wgrad_mm_v2(dh_c, sdh_c, h2_c, sh2_c, w1_dt)
                del dh_c, sdh_c
                if need_norm_bwd:
                    dh2 = _mxfp8_scaled_mm_v2(dh_r, sdh_r, w1_c.t(), sw1_c)
                    del dh_r, sdh_r
                    if dh2.shape[0] != M:
                        dh2 = dh2.narrow(0, 0, M)
                    has_gx = grad_x_sum is not None
                    dx_sum, dnw_raw = _so_nv4q._exec_rmsnorm_bwd_multi(
                        x_sum, nw, dh2, empty, empty, empty,
                        grad_x_sum.contiguous() if has_gx else empty,
                        rstd,
                        False, False, False, has_gx,
                    )
                    if need_dx:
                        dx_out = dx_sum.to(dtype=x_dt) if dx_sum.dtype != x_dt else dx_sum
                    if need_dres:
                        dres_out = dx_sum.to(dtype=res_dt) if dx_sum.dtype != res_dt else dx_sum
                    if need_dnw:
                        dnw_out = dnw_raw.to(dtype=nw_dt) if dnw_raw.dtype != nw_dt else dnw_raw

        return (dx_out, dres_out, dnw_out, dw1_out, dw2_out) + (None,) * 6


def gen9_add_rmsnorm_mxfp8_relu2_mlp(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    D = orig_shape[-1]
    M = x.numel() // D
    x_2d = x.reshape(M, D)
    res_2d = residual.reshape(M, D)
    grad_en = torch.is_grad_enabled()
    x_sum_2d, out_2d = _Gen9AddRMSNormMXFP8MLPFastFn.apply(
        x_2d, res_2d, norm_weight, w1, w2, float(eps),
        grad_en and x_2d.requires_grad,
        grad_en and res_2d.requires_grad,
        grad_en and norm_weight.requires_grad,
        grad_en and w1.requires_grad,
        grad_en and w2.requires_grad,
    )
    return x_sum_2d.view(orig_shape), out_2d.view(orig_shape)


class _Gen9MXFP8LinearFn(torch.autograd.Function):
    """`B1` + `C1`: Fast standalone MXFP8 Linear using `u32` quantizer + `_mxfp8_scaled_mm_v2` (zero `F.scaled_mm`)."""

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
        K = orig_shape[-1]
        M = x_in.numel() // K
        need_bwd = bool(need_dx or need_dw or need_db)
        empty = _gen9_empty_sentinel(x_in.device, x_in.dtype) if _use_eager_fastpath(x_in) else x_in.new_empty((0,))

        with torch.amp.autocast("cuda", enabled=False):
            x_2d = x_in.reshape(M, K).contiguous()
            x_r, sx_r, x_c, sx_c = _exec_gen9_mxfp8_quant_u32(x_2d, False, True, bool(need_dw))
            w_r, sw_r, w_c, sw_c = _exec_gen9_mxfp8_quant_u32(w, False, True, bool(need_dx))
            y = _mxfp8_scaled_mm_v2(x_r, sx_r, w_r.t(), sw_r)
            del x_r, sx_r, w_r, sw_r
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)
            if bias is not None:
                y = y + bias.to(dtype=y.dtype)
            y_out = y.view(*orig_shape[:-1], w.shape[0])

        if need_bwd:
            ctx.save_for_backward(
                x_c if need_dw else empty,
                sx_c if need_dw else empty,
                w_c if need_dx else empty,
                sw_c if need_dx else empty,
            )
            ctx.meta = (orig_shape, M, x_in.dtype, w.dtype, bias.dtype if bias is not None else None)
        return y_out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_db = bool(ctx.needs_input_grad[2])
        if grad_out is None or not (need_dx or need_dw or need_db):
            return (None,) * 6

        x_c, sx_c, w_c, sw_c = ctx.saved_tensors
        orig_shape, M, x_dt, w_dt, b_dt = ctx.meta
        dy_2d = grad_out.reshape(M, grad_out.shape[-1]).contiguous()
        dx = dw = db = None

        with torch.amp.autocast("cuda", enabled=False):
            if need_dx or need_dw:
                dy_r, sdy_r, dy_c, sdy_c = _exec_gen9_mxfp8_quant_u32(dy_2d, False, need_dx, need_dw)
                if need_dw:
                    dw = _mxfp8_wgrad_mm_v2(dy_c, sdy_c, x_c, sx_c, w_dt)
                if need_dx:
                    dx_2d = _mxfp8_scaled_mm_v2(dy_r, sdy_r, w_c.t(), sw_c)
                    if dx_2d.shape[0] != M:
                        dx_2d = dx_2d.narrow(0, 0, M)
                    if dx_2d.dtype != x_dt:
                        dx_2d = dx_2d.to(dtype=x_dt)
                    dx = dx_2d.view(orig_shape)
            if need_db and b_dt is not None:
                db = dy_2d.float().sum(dim=0).to(dtype=b_dt)

        return dx, dw, db, None, None, None


def gen9_mxfp8_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    grad_en = torch.is_grad_enabled()
    return _Gen9MXFP8LinearFn.apply(
        x, weight, bias,
        grad_en and x.requires_grad,
        grad_en and weight.requires_grad,
        grad_en and (bias is not None) and bias.requires_grad,
    )


class _Gen9BHLDOutProjMXFP8Fn(torch.autograd.Function):
    """`B1` + `C1`: Fast `[B, H, L, D]` strided MXFP8 `wo` using `_mxfp8_scaled_mm_v2` + `u32` quant (zero `F.scaled_mm`)."""

    @staticmethod
    def forward(
        ctx: Any,
        attn_bhld: torch.Tensor,
        wo: torch.Tensor,
        need_dx: bool,
        need_dw: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        B, H, L, D = attn_bhld.shape
        M = B * L
        need_bwd = bool(need_dx or need_dw)
        empty = _gen9_empty_sentinel(attn_bhld.device, attn_bhld.dtype) if _use_eager_fastpath(attn_bhld) else attn_bhld.new_empty((0,))

        with torch.amp.autocast("cuda", enabled=False):
            a_row, sa_row, a_col_t, sa_col = _gen9_exec_mxfp8_bhld_to_blc(attn_bhld, bool(need_dw))
            w_row, sw_row, w_col_t, sw_col = _exec_gen9_mxfp8_quant_u32(wo, False, True, bool(need_dx))
            y = _mxfp8_scaled_mm_v2(a_row, sa_row, w_row.t(), sw_row)
            del a_row, sa_row, w_row, sw_row
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)
            y_blc = y.view(B, L, wo.shape[0])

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
            dy_row, sdy_row, dy_col_t, sdy_col = _exec_gen9_mxfp8_quant_u32(dy_2d, False, need_dx, need_dw)
            if need_dx:
                dx_2d = _mxfp8_scaled_mm_v2(dy_row, sdy_row, w_col_t.t(), sw_col)
                if dx_2d.shape[0] != M:
                    dx_2d = dx_2d.narrow(0, 0, M)
                if dx_2d.dtype != x_dt:
                    dx_2d = dx_2d.to(dtype=x_dt)
                dx = dx_2d.view(B, L, H, D).transpose(1, 2)
            if need_dw:
                dw = _mxfp8_wgrad_mm_v2(dy_col_t, sdy_col, a_col_t, sa_col, w_dt)

        return dx, dw, None, None


def gen9_bhld_out_proj_mxfp8(attn_bhld: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
    grad_en = torch.is_grad_enabled()
    return _Gen9BHLDOutProjMXFP8Fn.apply(
        attn_bhld, wo,
        grad_en and attn_bhld.requires_grad,
        grad_en and wo.requires_grad,
    )


class _Gen9Q1V2SharedQKVNVFP4Fn(torch.autograd.Function):
    """`B2` `Q1-v2a`: Shared `(Add+)RMSNorm1 -> QKV` NVFP4 with optional **1-GEMM packed `[M, 6144]` forward**
    (zero extra quant launch, separate `wq/wk/wv` preserved for `NorOKLS(2048)`!)."""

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
        D = orig_shape[-1]
        prefix = orig_shape[:-1]
        M = x_in.numel() // D
        has_res = res_in is not None
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_any_dw = bool(need_dwq or need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_any_dw)
        empty = _gen9_empty_sentinel(x_in.device, x_in.dtype) if _use_eager_fastpath(x_in) else x_in.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)
        packed_w = False
        seed_wqkv_on_bwd = False

        with torch.amp.autocast("cuda", enabled=False):
            x_2d = x_in.reshape(M, D).contiguous()
            res_2d = res_in.reshape(M, D).contiguous() if has_res and res_in is not None else empty

            if delayed and (not _so_nv4m._is_checkpoint_recomputing()):
                assert amax_ring is not None
                _so_nv4q._exec_rotate_amax_ring(amax_ring, need_bwd)

            sr_col = _gen9_fwd_col_sr(use_bwd_sr)  # bb0530a CroissAttn Gap #1 parity (forward col operands)
            x_sum_raw, y_out, rstd, h_row, sh_row, h_col_t, sh_col, sh_g_row, sh_g_col = _so_nv4q._exec_rmsnorm_nvfp4_quant(
                x_2d, res_2d, norm_w, float(eps), has_res, bool(return_y), bool(use_rht), True, need_any_dw,
                **_gen9_sr_col_kw(sr_col),
            )
            x_eff = x_sum_raw if has_res else x_2d

            if delayed:
                assert amax_ring is not None
                if (
                    wq.shape == wk.shape == wv.shape
                    and wq.dtype == wk.dtype == wv.dtype
                    and (wq.shape[0] % 128 == 0)
                    and (wq.shape[1] % 64 == 0)
                    and _so_nv4m._is_ring_site_seeded(amax_ring, _so_nv4q.QKV_SITE_WQKV)
                ):
                    packed_w = True
                    w_row_all, sw_row_all, wq_col_t, swq_col, swq_g = _so_nv4q._exec_nvfp4_batched3_delayed(
                        wq, wk, wv, amax_ring, _so_nv4q.QKV_SITE_WQKV, float(headrooms[_so_nv4q.QKV_SITE_WQKV]),
                        0, bool(use_rht), False, True, 0, True, need_dh, **_gen9_sr_col_kw(sr_col),
                    )
                    swk_g = swv_g = swq_g
                    wk_col_t = swk_col = wv_col_t = swv_col = empty
                else:
                    wq_row, swq_row, wq_col_t, swq_col, swq_g = _so_nv4q._exec_nvfp4_single_load_delayed(
                        wq, empty, amax_ring, _so_nv4q.QKV_SITE_WQ, float(headrooms[_so_nv4q.QKV_SITE_WQ]),
                        bool(use_rht), False, True, 0, True, need_dh, False, **_gen9_sr_col_kw(sr_col),
                    )
                    wk_row, swk_row, wk_col_t, swk_col, swk_g = _so_nv4q._exec_nvfp4_single_load_delayed(
                        wk, empty, amax_ring, _so_nv4q.QKV_SITE_WK, float(headrooms[_so_nv4q.QKV_SITE_WK]),
                        bool(use_rht), False, True, 0, True, need_dh, False, **_gen9_sr_col_kw(sr_col),
                    )
                    wv_row, swv_row, wv_col_t, swv_col, swv_g = _so_nv4q._exec_nvfp4_single_load_delayed(
                        wv, empty, amax_ring, _so_nv4q.QKV_SITE_WV, float(headrooms[_so_nv4q.QKV_SITE_WV]),
                        bool(use_rht), False, True, 0, True, need_dh, False, **_gen9_sr_col_kw(sr_col),
                    )
                    if (
                        wq.shape == wk.shape == wv.shape
                        and (wq.shape[0] % 128 == 0)
                        and (wq.shape[1] % 64 == 0)
                        and not torch.cuda.is_current_stream_capturing()
                        and not torch.compiler.is_compiling()
                    ):
                        seed_wqkv_on_bwd = True
            else:
                wq_row, swq_row, wq_col_t, swq_col, swq_g = _so_nv4q._exec_nvfp4_single_load_dual(
                    wq, empty, bool(use_rht), False, 0, True, need_dh, **_gen9_sr_col_kw(sr_col)
                )
                wk_row, swk_row, wk_col_t, swk_col, swk_g = _so_nv4q._exec_nvfp4_single_load_dual(
                    wk, empty, bool(use_rht), False, 0, True, need_dh, **_gen9_sr_col_kw(sr_col)
                )
                wv_row, swv_row, wv_col_t, swv_col, swv_g = _so_nv4q._exec_nvfp4_single_load_dual(
                    wv, empty, bool(use_rht), False, 0, True, need_dh, **_gen9_sr_col_kw(sr_col)
                )

            if packed_w and use_packed_fwd:
                N_out = wq.shape[0]
                K_half = w_row_all.shape[2]
                w_cat = w_row_all.view(3 * N_out, K_half)
                sw_cat = sw_row_all.view(3 * sw_row_all.shape[1], sw_row_all.shape[2])
                qkv_pad = _nvfp4_scaled_mm_v2(h_row, sh_row, sh_g_row, w_cat.t(), sw_cat, swq_g)
                del h_row, sh_row, w_row_all, sw_row_all
                qkv_m = qkv_pad.narrow(0, 0, M) if qkv_pad.shape[0] != M else qkv_pad
                q, k, v = _exec_gen9_split3_bf16(qkv_m)
                del qkv_pad, qkv_m
            else:
                if packed_w:
                    wq_row, wk_row, wv_row = w_row_all[0], w_row_all[1], w_row_all[2]
                    swq_row, swk_row, swv_row = sw_row_all[0], sw_row_all[1], sw_row_all[2]
                    del w_row_all, sw_row_all
                q = _nvfp4_scaled_mm_v2(h_row, sh_row, sh_g_row, wq_row.t(), swq_row, swq_g)
                k = _nvfp4_scaled_mm_v2(h_row, sh_row, sh_g_row, wk_row.t(), swk_row, swk_g)
                v = _nvfp4_scaled_mm_v2(h_row, sh_row, sh_g_row, wv_row.t(), swv_row, swv_g)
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
                orig_shape, M, has_res, bool(return_y), bool(use_rht), bool(use_bwd_sr),
                delayed, packed_w, seed_wqkv_on_bwd, headrooms,
                x_in.dtype, res_in.dtype if has_res and res_in is not None else x_in.dtype,
                norm_w.dtype, wq.dtype, wk.dtype, wv.dtype,
            )
        return x_sum_v, y_out_v, q_v, k_v, v_v

    @staticmethod
    def backward(ctx: Any, grad_x_sum, grad_y, grad_q, grad_k, grad_v):
        # Reuse `second_opt.vos.nvfp4_qkv`'s exact verified packed-3 backward!
        res = _so_nv4q._S14AddRMSNormSharedQKVNVFP4Fn.backward(ctx, grad_x_sum, grad_y, grad_q, grad_k, grad_v)
        # Forward has 1 extra bool arg (`use_packed_fwd`) -> insert 1 None in trailing None tuple
        return res[:12] + (None,) + res[12:]


def gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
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
    use_packed_fwd: bool = True,
    headrooms: tuple[float, ...] = _so_nv4q.DEFAULT_QKV_HEADROOMS,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    grad_en = torch.is_grad_enabled()
    x_sum, y_out, q, k, v = _Gen9Q1V2SharedQKVNVFP4Fn.apply(
        x, residual, norm_weight, wq, wk, wv, amax_ring, float(eps),
        bool(return_y), bool(use_rht), bool(use_bwd_sr), bool(use_delayed_amax), bool(use_packed_fwd),
        tuple(headrooms),
        grad_en and x.requires_grad,
        grad_en and (residual is not None and residual.requires_grad),
        grad_en and norm_weight.requires_grad,
        grad_en and wq.requires_grad,
        grad_en and wk.requires_grad,
        grad_en and wv.requires_grad,
    )
    return (x_sum if residual is not None else x), (y_out if return_y else None), q, k, v


class _Gen9Q1V2AsymQNVFP4KVMXFP8Fn(torch.autograd.Function):
    """`B2` `Q1-v2b` `AsymKV-FA3D`: Single-Read `(Add+)RMSNorm + AsymKV Pool` -> `Q(NVFP4)` + Packed-2 `[wk; wv]` MXFP8!

    Eliminates:
    - The 2nd `134 MB/blk` uncoalesced HBM read of `x_sum` in `_asym_kv_pool_mxfp8_quant_v1`,
    - `2 -> 1` quant launch for `(wk, wv)` (`u32` swizzled scales),
    - `2 -> 1` forward GEMM (`[M_kv, 4096]`, optional via `use_packed_kv_fwd`),
    - `2 -> 1` backward quant launch for `(dk, dv)` (ZERO `torch.cat`!),
    - `4 -> 2` backward GEMMs (`1` pre-summed `dh_kv = dh_k + dh_v` dgrad + `1` `[4096, 2048]` wgrad w/ zero-copy `dwk/dwv`!),
    - Separate `wq/wk/wv` weights remain 100% untouched for `NorOKLS(2048)`!
    """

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
        use_packed_kv_fwd: bool,
        headrooms: tuple[float, ...],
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
        H_k = _ceil_div(H, s)
        W_k = _ceil_div(W, s)
        L_kv = int(n_prefix) + H * W + max(0, T - 1) * H_k * W_k
        M_kv = B * L_kv
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_dw_kv = bool(need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_dwq or need_dw_kv)
        empty = _gen9_empty_sentinel(x_2d.device, x_2d.dtype) if _use_eager_fastpath(x_2d) else x_2d.new_empty((0,))
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)
        can_pack_kv = bool(
            wk.shape == wv.shape
            and wk.dtype == wv.dtype
            and (wk.shape[0] % 128 == 0)
            and (wk.shape[1] % 32 == 0)
        )

        with torch.amp.autocast("cuda", enabled=False):
            if delayed and (not _so_nv4m._is_checkpoint_recomputing()):
                assert amax_ring is not None
                _so_nv4q._exec_rotate_amax_ring(amax_ring, need_bwd)

            # 1. Single-Read `(Add+)RMSNorm + AsymKV Pool` -> (x_sum, rstd, h_kv, s_glob_row, s_glob_col)
            x_sum_raw, rstd, h_kv, sh_g_row, sh_g_col = _exec_gen9_add_rmsnorm_asym_pool(
                x_2d, res_2d if has_res and res_2d is not None else empty, norm_w,
                float(eps), has_res, has_res, True, bool(use_rht),
                B, L, n_prefix, T, H, W, s,
            )
            x_eff = x_sum_raw if has_res else x_2d

            # 2. Full-res Q NVFP4 Stage-2 quant (from L2-hot x_eff + rstd + analytical s_global)
            sr_col = _gen9_fwd_col_sr(use_bwd_sr)  # bb0530a CroissAttn Gap #1 parity (forward col operands)
            h_row, sh_row, h_col_t, sh_col = _gen9_exec_nvfp4_rmsnorm_stage2_from_xsum(
                x_eff, rstd, norm_w, sh_g_row, sh_g_col, bool(use_rht), True, bool(need_dwq), use_sr_col=sr_col,
            )

            # 3. Coalesced `u32` MXFP8 quant on `46 MB` L2-hot `h_kv` (replaces `134 MB` uncoalesced re-read!)
            # pooled K/V activation: upstream fp8_fused quantizes it raw (no FP32->BF16 rounding, #1270-3)
            hkv_row, shkv_row, hkv_col_t, shkv_col = _exec_gen9_mxfp8_quant_u32(
                h_kv, False, True, need_dw_kv, round_fp32=False
            )
            del h_kv

            # 4. Quantize `wq` (NVFP4) and `[wk; wv]` (1-launch packed-2 `u32` MXFP8!)
            if delayed:
                assert amax_ring is not None
                wq_row, swq_row, wq_col_t, swq_col, swq_g = _so_nv4q._exec_nvfp4_single_load_delayed(
                    wq, empty, amax_ring, _so_nv4q.QKV_SITE_WQ, float(headrooms[_so_nv4q.QKV_SITE_WQ]),
                    bool(use_rht), False, True, 0, True, need_dh, False, **_gen9_sr_col_kw(sr_col),
                )
            else:
                wq_row, swq_row, wq_col_t, swq_col, swq_g = _so_nv4q._exec_nvfp4_single_load_dual(
                    wq, empty, bool(use_rht), False, 0, True, need_dh, **_gen9_sr_col_kw(sr_col)
                )

            q = _nvfp4_scaled_mm_v2(h_row, sh_row, sh_g_row, wq_row.t(), swq_row, swq_g)
            del h_row, sh_row, wq_row, swq_row
            if q.shape[0] != M:
                q = q.narrow(0, 0, M)

            if can_pack_kv:
                wkv_row, swkv_row, wkv_col_t, swkv_col = _exec_gen9_mxfp8_quant_packed2_u32(
                    wk, wv, 0, False, True, need_dh
                )
                if use_packed_kv_fwd:
                    kv_pad = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wkv_row.t(), swkv_row)
                    del hkv_row, shkv_row, wkv_row, swkv_row
                    kv_m = kv_pad.narrow(0, 0, M_kv) if kv_pad.shape[0] != M_kv else kv_pad
                    k, v = _exec_gen9_split2_bf16(kv_m)
                    del kv_pad, kv_m
                else:
                    N_kv = wk.shape[0]
                    sr_half = swkv_row.shape[0] // 2
                    k = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wkv_row[:N_kv].t(), swkv_row[:sr_half])
                    v = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wkv_row[N_kv:].t(), swkv_row[sr_half:])
                    del hkv_row, shkv_row, wkv_row, swkv_row
                    if k.shape[0] != M_kv:
                        k = k.narrow(0, 0, M_kv)
                        v = v.narrow(0, 0, M_kv)
                wv_col_t = swv_col = empty
            else:
                wk_row, swk_row, wkv_col_t, swkv_col = _exec_gen9_mxfp8_quant_u32(wk, False, True, need_dh)
                wv_row, swv_row, wv_col_t, swv_col = _exec_gen9_mxfp8_quant_u32(wv, False, True, need_dh)
                k = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wk_row.t(), swk_row)
                v = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wv_row.t(), swv_row)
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
                sh_g_col if need_dwq else empty,
                hkv_col_t if need_dw_kv else empty,
                shkv_col if need_dw_kv else empty,
                wq_col_t if need_dh else empty,
                swq_col if need_dh else empty,
                swq_g if need_dh else empty,
                wkv_col_t if need_dh else empty,
                swkv_col if need_dh else empty,
                wv_col_t if (need_dh and not can_pack_kv) else empty,
                swv_col if (need_dh and not can_pack_kv) else empty,
            )
            ctx.amax_ring = amax_ring
            ctx.meta = (
                M, M_kv, B, L, n_prefix, T, H, W, s, has_res, can_pack_kv, wk.shape[0],
                bool(use_rht), bool(use_bwd_sr), delayed, headrooms,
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
            return (None,) * 26

        (
            x_eff, norm_w, rstd, h_col_t, sh_col, sh_g_col, hkv_col_t, shkv_col,
            wq_col_t, swq_col, swq_g, wkv_col_t, swkv_col, wv_col_t, swv_col,
        ) = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        (
            M, M_kv, B, L, n_prefix, T, H, W, s, has_res, can_pack_kv, N_kv,
            use_rht, use_bwd_sr, delayed, headrooms,
            x_dt, res_dt, nw_dt, wq_dt, wk_dt, wv_dt,
        ) = ctx.meta
        empty = _gen9_empty_sentinel(x_eff.device, x_eff.dtype) if _use_eager_fastpath(x_eff) else x_eff.new_empty((0,))

        dx = dres = dnw = dwq = dwk = dwv = None
        dh_q = dh_kv_k = dh_kv_v = None

        with torch.amp.autocast("cuda", enabled=False):
            if grad_q is not None and (need_dh or need_dwq):
                dqc = grad_q.contiguous()
                if delayed:
                    assert amax_ring is not None
                    dq_r, sdq_r, dq_c, sdq_c, sdq_g = _so_nv4q._exec_nvfp4_single_load_delayed(
                        dqc, empty, amax_ring, _so_nv4q.QKV_SITE_DQ, float(headrooms[_so_nv4q.QKV_SITE_DQ]),
                        use_rht, use_bwd_sr, True, 0, need_dh, need_dwq, False,
                    )
                else:
                    dq_r, sdq_r, dq_c, sdq_c, sdq_g = _so_nv4q._exec_nvfp4_single_load_dual_auto_sr(
                        dqc, empty, use_rht, use_bwd_sr, need_dh, need_dwq
                    )
                if need_dwq:
                    dwq = _nvfp4_wgrad_mm_v2(dq_c, sdq_c, sdq_g, h_col_t.t(), sh_col, sh_g_col, wq_dt)
                if need_dh:
                    dh_q = _nvfp4_scaled_mm_v2(dq_r, sdq_r, sdq_g, wq_col_t.t(), swq_col, swq_g)
                    if dh_q.shape[0] != M:
                        dh_q = dh_q.narrow(0, 0, M)

            if (
                can_pack_kv
                and grad_k is not None
                and grad_v is not None
                and (need_dh or need_dwk or need_dwv)
                and wk_dt == wv_dt
            ):
                # 1-launch packed-2 `(dk, dv)` MXFP8 quant + 1 dgrad GEMM (`dh_kv = dh_k + dh_v`) + 1 wgrad GEMM!
                need_dw_kv = bool(need_dwk or need_dwv)
                dkv_r, sdkv_r, dkv_c, sdkv_c = _exec_gen9_mxfp8_quant_packed2_u32(
                    grad_k.contiguous(), grad_v.contiguous(), 1, False, need_dh, need_dw_kv
                )
                if need_dh:
                    dh_kv_k = _mxfp8_scaled_mm_v2(dkv_r, sdkv_r, wkv_col_t.t(), swkv_col)
                    if dh_kv_k.shape[0] != M_kv:
                        dh_kv_k = dh_kv_k.narrow(0, 0, M_kv)
                if need_dw_kv:
                    dw_kv = _mxfp8_wgrad_mm_v2(dkv_c, sdkv_c, hkv_col_t, shkv_col, wk_dt)
                    if need_dwk:
                        dwk = dw_kv[:N_kv]
                    if need_dwv:
                        dwv = dw_kv[N_kv:]
            else:
                # Independent K/V fallback (e.g. only grad_k or only grad_v provided, or non-128-aligned)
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
                    dk_r, sdk_r, dk_c, sdk_c = _exec_gen9_mxfp8_quant_u32(grad_k.contiguous(), False, need_dh, need_dwk)
                    if need_dh:
                        dh_kv_k = _mxfp8_scaled_mm_v2(dk_r, sdk_r, wk_c_eff.t(), swk_c_eff)
                        if dh_kv_k.shape[0] != M_kv:
                            dh_kv_k = dh_kv_k.narrow(0, 0, M_kv)
                    if need_dwk:
                        dwk = _mxfp8_wgrad_mm_v2(dk_c, sdk_c, hkv_col_t, shkv_col, wk_dt)
                if grad_v is not None and (need_dh or need_dwv):
                    dv_r, sdv_r, dv_c, sdv_c = _exec_gen9_mxfp8_quant_u32(grad_v.contiguous(), False, need_dh, need_dwv)
                    if need_dh:
                        dh_kv_v = _mxfp8_scaled_mm_v2(dv_r, sdv_r, wv_c_eff.t(), swv_c_eff)
                        if dh_kv_v.shape[0] != M_kv:
                            dh_kv_v = dh_kv_v.narrow(0, 0, M_kv)
                    if need_dwv:
                        dwv = _mxfp8_wgrad_mm_v2(dv_c, sdv_c, hkv_col_t, shkv_col, wv_dt)

            if need_dh:
                has_gx = bool(has_res and grad_x_sum is not None and grad_x_sum.numel() > 0)
                if dh_q is not None or dh_kv_k is not None or dh_kv_v is not None:
                    dx_sum, dnw_raw = _so_nv4q._exec_rmsnorm_bwd_asym_kv_dsum(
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

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 20


def gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
    x_3d: torch.Tensor,
    res_3d: torch.Tensor | None,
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
    use_packed_kv_fwd: bool = True,
    headrooms: tuple[float, ...] = _so_nv4q.DEFAULT_QKV_HEADROOMS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L, D = x_3d.shape
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    s = max(1, int(stride))
    H_k, W_k = _ceil_div(H, s), _ceil_div(W, s)
    L_kv = int(n_prefix_tokens) + H * W + max(0, T - 1) * H_k * W_k
    x_2d = x_3d.reshape(B * L, D).contiguous()
    res_2d = res_3d.reshape(B * L, D).contiguous() if res_3d is not None else None
    grad_en = torch.is_grad_enabled()
    x_sum_2d, q_2d, k_2d, v_2d = _Gen9Q1V2AsymQNVFP4KVMXFP8Fn.apply(
        x_2d, res_2d, norm_weight, wq, wk, wv, amax_ring,
        B, L, int(n_prefix_tokens), T, H, W, s, float(eps),
        bool(use_rht), bool(use_bwd_sr), bool(use_delayed_amax), bool(use_packed_kv_fwd),
        tuple(headrooms),
        grad_en and x_2d.requires_grad,
        grad_en and (res_2d is not None and res_2d.requires_grad),
        grad_en and norm_weight.requires_grad,
        grad_en and wq.requires_grad,
        grad_en and wk.requires_grad,
        grad_en and wv.requires_grad,
    )
    x_sum_3d = x_sum_2d.view(B, L, D) if res_3d is not None else x_3d
    return x_sum_3d, q_2d.view(B, L, wq.shape[0]), k_2d.view(B, L_kv, wk.shape[0]), v_2d.view(B, L_kv, wv.shape[0])


class _Gen9Q1V2AsymKVMXFP8Fn(torch.autograd.Function):
    """`B2` `Q1-v2c` (`nvfp4_qkv_skip_kinds=('A',)` Hybrid & Block 7): Single-Read `(Add+)RMSNorm + AsymKV Pool`
    -> `Q(MXFP8 u32)` + Packed-2 `[wk; wv]` MXFP8 (`1` quant, `1` fwd / `2` bwd GEMMs, `_mxfp8_scaled_mm_v2`!)."""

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
        H_k, W_k = _ceil_div(H, s), _ceil_div(W, s)
        L_kv = int(n_prefix) + H * W + max(0, T - 1) * H_k * W_k
        M_kv = B * L_kv
        need_dh = bool(need_dx or need_dres or need_dnw)
        need_dw_kv = bool(need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_dwq or need_dw_kv)
        empty = _gen9_empty_sentinel(x_2d.device, x_2d.dtype) if _use_eager_fastpath(x_2d) else x_2d.new_empty((0,))
        can_pack_kv = bool(
            wk.shape == wv.shape and wk.dtype == wv.dtype and (wk.shape[0] % 128 == 0) and (wk.shape[1] % 32 == 0)
        )

        with torch.amp.autocast("cuda", enabled=False):
            # 1. Full-res Q MXFP8 (`1-stage u32` `(Add+)RMSNorm -> MXFP8`) + Single-Read `h_kv` OR fused stats+pool:
            #    Use `s14` 1-stage `u32` norm->MXFP8 (writes x_sum & rstd & h_q in 1 pass!) + pooled h_kv OR
            #    run single-read add_rmsnorm_asym_pool (writes x_sum, rstd, h_kv) + norm-quant for Q:
            #    Using `s14` 1-stage u32 for Q writes `x_sum, rstd, h_row, h_col_t` in 1 kernel (`0` BF16 h write!),
            #    then `_asym_kv_pool_mxfp8_quant_v1` OR single-read pool: we use `_exec_gen9_add_rmsnorm_asym_pool`
            #    ONLY if Q is NVFP4; here `s14_fused_rmsnorm_mxfp8_quant_v1` does `Add+RMSNorm+Q` in 1 kernel!
            #    Even better: call `_so_nv4q._exec_rmsnorm_mxfp8_quant` (1-stage `u32`!) + `_so_fp8f._asym_kv_pool_mxfp8_quant_v1`,
            #    combined with **packed-2 `[wk; wv]` `u32` quant + `_mxfp8_scaled_mm_v2` + packed-2 `(dk, dv)` bwd**!
            x_sum_raw, _, rstd, h_row, sh_row, h_col_t, sh_col = _so_nv4q._exec_rmsnorm_mxfp8_quant(
                x_2d, res_2d if has_res and res_2d is not None else empty, norm_w,
                float(eps), has_res, False, bool(need_dwq),
            )
            x_eff = x_sum_raw if has_res else x_2d
            hkv_row, shkv_row, hkv_col_t, shkv_col = _gen9_exec_asym_kv_pool_mxfp8(
                x_eff, rstd, norm_w, B, L, n_prefix, T, H, W, s, need_dw_kv
            )

            wq_row, swq_row, wq_col_t, swq_col = _exec_gen9_mxfp8_quant_u32(wq, False, True, need_dh)
            q = _mxfp8_scaled_mm_v2(h_row, sh_row, wq_row.t(), swq_row)
            del h_row, sh_row, wq_row, swq_row
            if q.shape[0] != M:
                q = q.narrow(0, 0, M)

            if can_pack_kv:
                wkv_row, swkv_row, wkv_col_t, swkv_col = _exec_gen9_mxfp8_quant_packed2_u32(
                    wk, wv, 0, False, True, need_dh
                )
                if use_packed_kv_fwd:
                    kv_pad = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wkv_row.t(), swkv_row)
                    del hkv_row, shkv_row, wkv_row, swkv_row
                    kv_m = kv_pad.narrow(0, 0, M_kv) if kv_pad.shape[0] != M_kv else kv_pad
                    k, v = _exec_gen9_split2_bf16(kv_m)
                    del kv_pad, kv_m
                else:
                    N_kv = wk.shape[0]
                    sr_half = swkv_row.shape[0] // 2
                    k = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wkv_row[:N_kv].t(), swkv_row[:sr_half])
                    v = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wkv_row[N_kv:].t(), swkv_row[sr_half:])
                    del hkv_row, shkv_row, wkv_row, swkv_row
                    if k.shape[0] != M_kv:
                        k = k.narrow(0, 0, M_kv)
                        v = v.narrow(0, 0, M_kv)
                wv_col_t = swv_col = empty
            else:
                wk_row, swk_row, wkv_col_t, swkv_col = _exec_gen9_mxfp8_quant_u32(wk, False, True, need_dh)
                wv_row, swv_row, wv_col_t, swv_col = _exec_gen9_mxfp8_quant_u32(wv, False, True, need_dh)
                k = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wk_row.t(), swk_row)
                v = _mxfp8_scaled_mm_v2(hkv_row, shkv_row, wv_row.t(), swv_row)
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
                M, M_kv, B, L, n_prefix, T, H, W, s, has_res, can_pack_kv, wk.shape[0],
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
                dq_r, sdq_r, dq_c, sdq_c = _exec_gen9_mxfp8_quant_u32(grad_q.contiguous(), False, need_dh, need_dwq)
                if need_dwq:
                    dwq = _mxfp8_wgrad_mm_v2(dq_c, sdq_c, h_col_t, sh_col, wq_dt)
                if need_dh:
                    dh_q = _mxfp8_scaled_mm_v2(dq_r, sdq_r, wq_col_t.t(), swq_col)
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
                dkv_r, sdkv_r, dkv_c, sdkv_c = _exec_gen9_mxfp8_quant_packed2_u32(
                    grad_k.contiguous(), grad_v.contiguous(), 1, False, need_dh, need_dw_kv
                )
                if need_dh:
                    dh_kv_k = _mxfp8_scaled_mm_v2(dkv_r, sdkv_r, wkv_col_t.t(), swkv_col)
                    if dh_kv_k.shape[0] != M_kv:
                        dh_kv_k = dh_kv_k.narrow(0, 0, M_kv)
                if need_dw_kv:
                    dw_kv = _mxfp8_wgrad_mm_v2(dkv_c, sdkv_c, hkv_col_t, shkv_col, wk_dt)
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
                    dk_r, sdk_r, dk_c, sdk_c = _exec_gen9_mxfp8_quant_u32(grad_k.contiguous(), False, need_dh, need_dwk)
                    if need_dh:
                        dh_kv_k = _mxfp8_scaled_mm_v2(dk_r, sdk_r, wk_c_eff.t(), swk_c_eff)
                        if dh_kv_k.shape[0] != M_kv:
                            dh_kv_k = dh_kv_k.narrow(0, 0, M_kv)
                    if need_dwk:
                        dwk = _mxfp8_wgrad_mm_v2(dk_c, sdk_c, hkv_col_t, shkv_col, wk_dt)
                if grad_v is not None and (need_dh or need_dwv):
                    dv_r, sdv_r, dv_c, sdv_c = _exec_gen9_mxfp8_quant_u32(grad_v.contiguous(), False, need_dh, need_dwv)
                    if need_dh:
                        dh_kv_v = _mxfp8_scaled_mm_v2(dv_r, sdv_r, wv_c_eff.t(), swv_c_eff)
                        if dh_kv_v.shape[0] != M_kv:
                            dh_kv_v = dh_kv_v.narrow(0, 0, M_kv)
                    if need_dwv:
                        dwv = _mxfp8_wgrad_mm_v2(dv_c, sdv_c, hkv_col_t, shkv_col, wv_dt)

            if need_dh:
                has_gx = bool(has_res and grad_x_sum is not None and grad_x_sum.numel() > 0)
                if dh_q is not None or dh_kv_k is not None or dh_kv_v is not None:
                    dx_sum, dnw_raw = _so_nv4q._exec_rmsnorm_bwd_asym_kv_dsum(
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

        return (dx, dres, dnw, dwq, dwk, dwv) + (None,) * 15


def gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(
    x_3d: torch.Tensor,
    res_3d: torch.Tensor | None,
    norm_weight: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    *,
    thw: tuple[int, int, int],
    n_prefix_tokens: int = 0,
    stride: int = 2,
    eps: float = 1e-6,
    use_packed_kv_fwd: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L, D = x_3d.shape
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    s = max(1, int(stride))
    H_k, W_k = _ceil_div(H, s), _ceil_div(W, s)
    L_kv = int(n_prefix_tokens) + H * W + max(0, T - 1) * H_k * W_k
    x_2d = x_3d.reshape(B * L, D).contiguous()
    res_2d = res_3d.reshape(B * L, D).contiguous() if res_3d is not None else None
    grad_en = torch.is_grad_enabled()
    x_sum_2d, q_2d, k_2d, v_2d = _Gen9Q1V2AsymKVMXFP8Fn.apply(
        x_2d, res_2d, norm_weight, wq, wk, wv,
        B, L, int(n_prefix_tokens), T, H, W, s, float(eps), bool(use_packed_kv_fwd),
        grad_en and x_2d.requires_grad,
        grad_en and (res_2d is not None and res_2d.requires_grad),
        grad_en and norm_weight.requires_grad,
        grad_en and wq.requires_grad,
        grad_en and wk.requires_grad,
        grad_en and wv.requires_grad,
    )
    x_sum_3d = x_sum_2d.view(B, L, D) if res_3d is not None else x_3d
    return x_sum_3d, q_2d.view(B, L, wq.shape[0]), k_2d.view(B, L_kv, wk.shape[0]), v_2d.view(B, L_kv, wv.shape[0])


# =============================================================================
# 6. Drop-In Patcher & Unpatcher for Live `1716a62` `VOSHybridBlock` & `FP8Linear`
# =============================================================================

def _gen9_block_can_use_nvfp4_qkv(
    blk: VOSHybridBlock, x_ref: torch.Tensor, M: int, *, require_qkv: bool = True
) -> bool:
    skip_kinds = getattr(blk, "_gen9_nvfp4_qkv_skip_kinds", ())
    if skip_kinds and getattr(blk, "kind", "") in skip_kinds:
        return False
    return _so_nv4q.can_use_nvfp4_qkv(blk, x_ref, M, require_qkv=require_qkv)


def _gen9_upstream_gluon_mlp_selected(mlp: nn.Module) -> bool:
    """True when the installed upstream fused NVFP4 MLP supports Gluon / FP8-h_pre and the block selects any of them
    (same attribute defaults as upstream ``VOSHybridBlock._apply_norm2_mlp_pair``)."""
    params = getattr(_so_nv4m, "_gen9_fused_mlp_sig_params", None)
    if params is None:
        params = frozenset(inspect.signature(_so_nv4m.fused_add_rmsnorm_nvfp4_relu2_mlp).parameters)
        _so_nv4m._gen9_fused_mlp_sig_params = params  # type: ignore[attr-defined]
    return bool(
        ("use_gluon_bwd" in params and bool(getattr(mlp, "_nvfp4_use_gluon_bwd", True)))
        or ("use_gluon_fwd" in params and bool(getattr(mlp, "_nvfp4_use_gluon_fwd", False)))
        or ("save_hpre_fp8" in params and bool(getattr(mlp, "_nvfp4_save_hpre_fp8", False)))
    )


def _gen9_apply_norm2_mlp_pair(
    self: VOSHybridBlock,
    x_base: torch.Tensor,
    mix_delta: torch.Tensor,
    dp: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from second_opt.vos.models import _drop_path

    if getattr(self, "_gen9_patch_nvfp4_mlp_fast", True) and _so_nv4m.can_use_fused_add_rmsnorm_nvfp4_mlp(
        self.norm2, self.mlp, x_base
    ):
        if _gen9_upstream_gluon_mlp_selected(self.mlp):
            # #1270-2: upstream bb0530a routes this block through its Gluon sm_103 fwd/bwd (or FP8 h_pre save) by
            # policy (`_nvfp4_use_gluon_bwd` defaults True) -> never silently override walnut's selection
            return getattr(self, "_orig_gen9_apply_norm2_mlp_pair")(x_base, mix_delta, dp)
        amax_ring = getattr(self.mlp, "_nvfp4_amax_ring", None)
        x_sum, mlp_out = gen9_add_rmsnorm_nvfp4_relu2_mlp(
            x_base,
            mix_delta,
            self.norm2.weight,
            self.mlp.w1.weight,
            self.mlp.w2.weight,
            amax_ring=amax_ring,
            eps=float(self.norm2.eps),
            use_rht=bool(getattr(self.mlp, "_nvfp4_use_rht", True)),
            use_bwd_sr=bool(getattr(self.mlp, "_nvfp4_use_bwd_sr", True)),
        )
        return x_sum, _drop_path(mlp_out, dp, self.training)

    if getattr(self, "_gen9_patch_mxfp8_v2", True):
        _, can_full = _so_fp8f.can_use_fused_add_rmsnorm_mlp(self.norm2, self.mlp, x_base)
        if can_full:
            x_sum, mlp_out = gen9_add_rmsnorm_mxfp8_relu2_mlp(
                x_base,
                mix_delta,
                self.norm2.weight,
                self.mlp.w1.weight,
                self.mlp.w2.weight,
                eps=float(self.norm2.eps),
            )
            return x_sum, _drop_path(mlp_out, dp, self.training)

    orig_fn = getattr(self, "_orig_gen9_apply_norm2_mlp_pair")
    return orig_fn(x_base, mix_delta, dp)


def _gen9_make_q1_wo_fn(self: VOSHybridBlock, x_ref: torch.Tensor, M: int) -> Any:
    if not _gen9_block_can_use_nvfp4_qkv(self, x_ref, M, require_qkv=False):
        return None
    orig_fn = getattr(self, "_orig_gen9_make_q1_wo_fn")
    return orig_fn(x_ref, M)


def _gen9_make_q1_bhld_wo_fn(self: VOSHybridBlock, x_ref: torch.Tensor, M: int) -> Any:
    if not _gen9_block_can_use_nvfp4_qkv(self, x_ref, M, require_qkv=False):
        return None
    orig_fn = getattr(self, "_orig_gen9_make_q1_bhld_wo_fn")
    return orig_fn(x_ref, M)


def _gen9_run_norm1_qkv_pending(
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
    self._nvfp4_qkv_ring_rotated_this_step = False
    if self.kind == "A" and salience_map is not None and getattr(self, "_fa_accepts_salience", False):
        orig_fn = getattr(self, "_orig_gen9_run_norm1_qkv_pending")
        return orig_fn(
            x_base, pending_res, thw=thw, n_prefix_tokens=n_prefix_tokens,
            return_y=return_y, attn_mask=attn_mask, salience_map=salience_map,
        )
    M = int(x_base.numel() // max(int(x_base.shape[-1]), 1))
    use_packed_shared = bool(getattr(self, "_gen9_use_packed_shared_qkv_fwd", True))
    use_packed_asym = bool(getattr(self, "_gen9_use_packed_asym_kv_fwd", True))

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
        r_3d = (
            (pending_res if pending_res.ndim == 3 else pending_res.reshape(B, L, D))
            if pending_res is not None
            else None
        )
        asym_stride = int(getattr(self.mixer, "asym_kv_stride", 2))
        if _gen9_block_can_use_nvfp4_qkv(self, x_3d, M, require_qkv=True):
            use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
            ring = getattr(self, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
            self._nvfp4_qkv_ring_rotated_this_step = bool(use_delayed and ring is not None)
            x_sum_3d, q, k, v = gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
                x_3d, r_3d, self.norm1.weight,
                self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                thw=thw, n_prefix_tokens=n_prefix_tokens, stride=asym_stride,
                amax_ring=ring, eps=float(self.norm1.eps),
                use_rht=bool(getattr(self, "_nvfp4_qkv_use_rht", True)),
                use_bwd_sr=bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True)),
                use_delayed_amax=use_delayed,
                use_packed_kv_fwd=use_packed_asym,
            )
        else:
            x_sum_3d, q, k, v = gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(
                x_3d, r_3d, self.norm1.weight,
                self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                thw=thw, n_prefix_tokens=n_prefix_tokens, stride=asym_stride,
                eps=float(self.norm1.eps),
                use_packed_kv_fwd=use_packed_asym,
            )
        x_sum = x_sum_3d if x_base.ndim == 3 else x_sum_3d.view(x_base.shape)
        return x_sum, None, q, k, v, True

    if _so_nv4q.can_use_l2_rmsnorm_qkv(self.norm1, self.mixer, x_base, thw=thw):
        if _gen9_block_can_use_nvfp4_qkv(self, x_base, M, require_qkv=True):
            use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
            ring = getattr(self, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
            self._nvfp4_qkv_ring_rotated_this_step = bool(use_delayed and ring is not None)
            x_sum, h_opt, q, k, v = gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
                x_base, pending_res, self.norm1.weight,
                self.mixer.wq.weight, self.mixer.wk.weight, self.mixer.wv.weight,
                amax_ring=ring, eps=float(self.norm1.eps), return_y=return_y,
                use_rht=bool(getattr(self, "_nvfp4_qkv_use_rht", True)),
                use_bwd_sr=bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True)),
                use_delayed_amax=use_delayed,
                use_packed_fwd=use_packed_shared,
            )
            return x_sum, h_opt, q, k, v, False

    orig_fn = getattr(self, "_orig_gen9_run_norm1_qkv_pending")
    extra_kw = {"salience_map": salience_map} if salience_map is not None else {}
    return orig_fn(
        x_base, pending_res, thw=thw, n_prefix_tokens=n_prefix_tokens, return_y=return_y, attn_mask=attn_mask,
        **extra_kw,
    )


def _gen9_fa3d_run_out_proj(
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
    if hasattr(self, "_can_use_fused_wo_mxfp8") and self._can_use_fused_wo_mxfp8(attn_out, M):
        target_dtype = _resolve_cuda_compute_dtype(attn_out)
        a_in = (
            attn_out.to(dtype=target_dtype)
            if (attn_out.is_cuda and attn_out.dtype != target_dtype and torch.is_autocast_enabled("cuda"))
            else attn_out
        )
        return gen9_bhld_out_proj_mxfp8(a_in, self.wo.weight)
    orig_fn = getattr(self, "_orig_gen9_fa3d_run_out_proj")
    return orig_fn(attn_out, B, L, bhld_wo_fn=bhld_wo_fn)


def _gen9_fp8_linear_forward(self: FP8Linear, x: torch.Tensor) -> torch.Tensor:
    M = x.numel() // max(int(x.shape[-1]), 1)
    if (
        self.fp8_cfg.recipe == "mxfp8"
        and (self.in_features % 32 == 0)
        and (self.out_features % 32 == 0)
        and (not _has_module_hooks(self))
        and self._can_use_fp8(x, M)
    ):
        target_dtype = _resolve_cuda_compute_dtype(x)
        x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
        return gen9_mxfp8_linear(x_in, self.weight, self.bias)
    orig_fn = getattr(self, "_orig_gen9_fp8_linear_forward")
    return orig_fn(x)


def patch_trunk_gen9_q1_v2(
    model: nn.Module,
    *,
    nvfp4_min_m: int | None = None,
    nvfp4_qkv_skip_kinds: tuple[str, ...] = ("A",),
    use_packed_shared_qkv_fwd: bool = False,
    use_packed_asym_kv_fwd: bool = False,
    patch_nvfp4_mlp_fast: bool = True,
    patch_mxfp8_v2: bool = True,
    patch_fp8_linears: bool = True,
) -> dict[str, int]:
    """Attach Gen 9A `B1 + B2 + C1` speedups cleanly to a live `1716a62` `VOSHybridBlock` model.

    - Preserves `wq/wk/wv` as separate `FP8Linear` weights for `NorOKLS(2048)`.
    - Optionally lowers `nvfp4_min_m` (e.g., `8000` for `256²` Stage-1 `M=8,192` unlock per `G9-K3`).
    - Defaults to `nvfp4_qkv_skip_kinds=("A",)` (**`Q1-v2 Hybrid`**: `H/G` NVFP4 + `A` packed MXFP8),
      which is both faster on GB300 (`-0.24 ms/blk` vs `Q-NV4`) and strictly higher precision on Attention Q.
      Pass `nvfp4_qkv_skip_kinds=()` to enable NVFP4 Q on `A` blocks as well.
    """
    blocks_patched = 0
    fp8_linears_patched = 0
    fa3d_wo_patched = 0
    min_m_updated = 0
    skip_kinds_t = tuple(str(k) for k in nvfp4_qkv_skip_kinds)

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
            if not getattr(orig, "_gen9_q1_v2_patched", False):
                orig._orig_gen9_apply_norm2_mlp_pair = orig._apply_norm2_mlp_pair  # type: ignore[attr-defined]
                orig._orig_gen9_run_norm1_qkv_pending = orig._run_norm1_qkv_pending  # type: ignore[attr-defined]
                orig._orig_gen9_make_q1_wo_fn = orig._make_q1_wo_fn  # type: ignore[attr-defined]
                orig._orig_gen9_make_q1_bhld_wo_fn = orig._make_q1_bhld_wo_fn  # type: ignore[attr-defined]
                orig._apply_norm2_mlp_pair = types.MethodType(_gen9_apply_norm2_mlp_pair, orig)  # type: ignore[method-assign]
                orig._run_norm1_qkv_pending = types.MethodType(_gen9_run_norm1_qkv_pending, orig)  # type: ignore[method-assign]
                orig._make_q1_wo_fn = types.MethodType(_gen9_make_q1_wo_fn, orig)  # type: ignore[method-assign]
                orig._make_q1_bhld_wo_fn = types.MethodType(_gen9_make_q1_bhld_wo_fn, orig)  # type: ignore[method-assign]
                orig._gen9_q1_v2_patched = True  # type: ignore[attr-defined]
            orig._gen9_nvfp4_qkv_skip_kinds = skip_kinds_t  # type: ignore[attr-defined]
            orig._gen9_use_packed_shared_qkv_fwd = bool(use_packed_shared_qkv_fwd)  # type: ignore[attr-defined]
            orig._gen9_use_packed_asym_kv_fwd = bool(use_packed_asym_kv_fwd)  # type: ignore[attr-defined]
            orig._gen9_patch_nvfp4_mlp_fast = bool(patch_nvfp4_mlp_fast)  # type: ignore[attr-defined]
            orig._gen9_patch_mxfp8_v2 = bool(patch_mxfp8_v2)  # type: ignore[attr-defined]
            if nvfp4_min_m is not None:
                if hasattr(orig, "_nvfp4_qkv_min_m"):
                    if not hasattr(orig, "_orig_gen9_nvfp4_qkv_min_m"):
                        orig._orig_gen9_nvfp4_qkv_min_m = int(getattr(orig, "_nvfp4_qkv_min_m"))  # type: ignore[attr-defined]
                    orig._nvfp4_qkv_min_m = int(nvfp4_min_m)  # type: ignore[attr-defined]
                    min_m_updated += 1
                mlp = getattr(orig, "mlp", None)
                if isinstance(mlp, VOSMLP) and hasattr(mlp, "_nvfp4_min_m"):
                    if not hasattr(mlp, "_orig_gen9_nvfp4_min_m"):
                        mlp._orig_gen9_nvfp4_min_m = int(getattr(mlp, "_nvfp4_min_m"))  # type: ignore[attr-defined]
                    mlp._nvfp4_min_m = int(nvfp4_min_m)  # type: ignore[attr-defined]
                    min_m_updated += 1
            blocks_patched += 1

        elif patch_mxfp8_v2 and isinstance(orig, FlashAttention3D) and hasattr(orig, "_run_out_proj"):
            if not getattr(orig, "_gen9_fa3d_wo_patched", False):
                orig._orig_gen9_fa3d_run_out_proj = orig._run_out_proj  # type: ignore[attr-defined]
                orig._run_out_proj = types.MethodType(_gen9_fa3d_run_out_proj, orig)  # type: ignore[method-assign]
                orig._gen9_fa3d_wo_patched = True  # type: ignore[attr-defined]
            fa3d_wo_patched += 1

        elif patch_fp8_linears and patch_mxfp8_v2 and isinstance(orig, FP8Linear):
            if not getattr(orig, "_gen9_fp8_linear_patched", False):
                orig._orig_gen9_fp8_linear_forward = orig.forward  # type: ignore[attr-defined]
                orig.forward = types.MethodType(_gen9_fp8_linear_forward, orig)  # type: ignore[method-assign]
                orig._gen9_fp8_linear_patched = True  # type: ignore[attr-defined]
            fp8_linears_patched += 1

    return {
        "blocks_patched": blocks_patched,
        "fp8_linears_patched": fp8_linears_patched,
        "fa3d_wo_patched": fa3d_wo_patched,
        "min_m_updated": min_m_updated,
    }


def unpatch_trunk_gen9_q1_v2(model: nn.Module) -> dict[str, int]:
    """Restore all `VOSHybridBlock`, `FlashAttention3D`, and `FP8Linear` modules to exact pre-patch state."""
    blocks_restored = 0
    fp8_linears_restored = 0
    fa3d_wo_restored = 0
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)

        if getattr(orig, "_gen9_q1_v2_patched", False):
            orig._apply_norm2_mlp_pair = getattr(orig, "_orig_gen9_apply_norm2_mlp_pair")  # type: ignore[method-assign]
            orig._run_norm1_qkv_pending = getattr(orig, "_orig_gen9_run_norm1_qkv_pending")  # type: ignore[method-assign]
            orig._make_q1_wo_fn = getattr(orig, "_orig_gen9_make_q1_wo_fn")  # type: ignore[method-assign]
            orig._make_q1_bhld_wo_fn = getattr(orig, "_orig_gen9_make_q1_bhld_wo_fn")  # type: ignore[method-assign]
            if hasattr(orig, "_orig_gen9_nvfp4_qkv_min_m"):
                orig._nvfp4_qkv_min_m = getattr(orig, "_orig_gen9_nvfp4_qkv_min_m")  # type: ignore[attr-defined]
                delattr(orig, "_orig_gen9_nvfp4_qkv_min_m")
            mlp = getattr(orig, "mlp", None)
            if isinstance(mlp, VOSMLP) and hasattr(mlp, "_orig_gen9_nvfp4_min_m"):
                mlp._nvfp4_min_m = getattr(mlp, "_orig_gen9_nvfp4_min_m")  # type: ignore[attr-defined]
                delattr(mlp, "_orig_gen9_nvfp4_min_m")
            for attr in (
                "_orig_gen9_apply_norm2_mlp_pair",
                "_orig_gen9_run_norm1_qkv_pending",
                "_orig_gen9_make_q1_wo_fn",
                "_orig_gen9_make_q1_bhld_wo_fn",
                "_gen9_q1_v2_patched",
                "_gen9_nvfp4_qkv_skip_kinds",
                "_gen9_use_packed_shared_qkv_fwd",
                "_gen9_use_packed_asym_kv_fwd",
                "_gen9_patch_nvfp4_mlp_fast",
                "_gen9_patch_mxfp8_v2",
            ):
                if hasattr(orig, attr):
                    delattr(orig, attr)
            blocks_restored += 1

        if getattr(orig, "_gen9_fa3d_wo_patched", False):
            orig._run_out_proj = getattr(orig, "_orig_gen9_fa3d_run_out_proj")  # type: ignore[method-assign]
            delattr(orig, "_orig_gen9_fa3d_run_out_proj")
            delattr(orig, "_gen9_fa3d_wo_patched")
            fa3d_wo_restored += 1

        if getattr(orig, "_gen9_fp8_linear_patched", False):
            orig.forward = getattr(orig, "_orig_gen9_fp8_linear_forward")  # type: ignore[method-assign]
            delattr(orig, "_orig_gen9_fp8_linear_forward")
            delattr(orig, "_gen9_fp8_linear_patched")
            fp8_linears_restored += 1

    return {
        "blocks_restored": blocks_restored,
        "fp8_linears_restored": fp8_linears_restored,
        "fa3d_wo_restored": fa3d_wo_restored,
    }


__all__ = [
    "_mxfp8_scaled_mm_v2",
    "_mxfp8_wgrad_mm_v2",
    "_nvfp4_scaled_mm_v2",
    "_nvfp4_wgrad_mm_v2",
    "clear_gen9_kernel_cache",
    "gen9_add_rmsnorm_mxfp8_relu2_mlp",
    "gen9_add_rmsnorm_nvfp4_relu2_mlp",
    "gen9_bhld_out_proj_mxfp8",
    "gen9_mxfp8_linear",
    "gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8",
    "gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8",
    "gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4",
    "get_gen9_compiled_kernels",
    "patch_trunk_gen9_q1_v2",
    "unpatch_trunk_gen9_q1_v2",
]
