"""Blackwell `sm_103` (GB300) FP8 / MXFP8 / NVFP4 Scaled Grouped GEMM for Walnut `H4-K4` Routed Experts.

Targets Walnut `H4-K4` (`[4, 5, 6, 7]`, 4 MoE layers, 256 experts/layer = 1,024 total experts):
  - Exact per-layer geometry: `M = 65,568` tokens, `G = 4` groups (`S = 262,272`, `d_g = 512`, `D = 2048`),
    `N' = 64` experts/group (`E = 256` experts/layer), `k' = 4`, `F = 384` SwiGLU
    (`w1: [256, 768, 512]`, `w2: [256, 512, 384]`), `R = M * G * k' = 1,049,088` dispatched rows (~4,098/expert).

Unified benchmark & drop-in module supporting ALL 4 candidate recipes + hybrid `dw_recipe`:
  1. `bf16` (`bf16_grouped_mm`):
     Exact Walnut baseline (`Triton gather -> BF16 F.grouped_mm W1 -> fused SwiGLU -> BF16 F.grouped_mm W2 ->
     deterministic FP32 combine`, backward with deterministic 1-launch `act_bwd_direct` + `F.grouped_mm` dX/dW).
  2. `rowwise_fp8` (`rowwise_fp8_grouped_mm`):
     RowWise E4M3 FP8 (`F.scaled_grouped_mm` / `torch._scaled_grouped_mm` when supported, with automatic
     zero-spill native `sm_103` Triton `tcgen05` `float8e4nv` grouped GEMM fallback if PyTorch's `ScaledGroupMM.cu`
     only ships `sm_90a` cubins) + fused gather+rowwise-FP8-quant + fused SwiGLU+rowwise-FP8-quant +
     fused 1-launch `act_bwd_direct`+rowwise-FP8-quant.
  3. `mxfp8` (`mxfp8_grouped_mm`):
     Native Blackwell `sm_103f` 2-CTA `F.scaled_grouped_mm` (`aten._scaled_grouped_mm_v2`) with
     `BlockWise1x32` RCEIL `float8_e8m0fnu` + `SWIZZLE_32_4_4` scales:
       - Per-expert 128-row padded offsets (`M_e_pad = cdiv(M_e, 128) * 128`, `M_e == 0 -> 0`, ZERO host syncs!)
         so ragged `M_e % 128 != 0` and empty experts (`M_e == 0`) work 100% bug-free with exact zero padding rows.
       - Zero-spill fused Triton gather+MXFP8-quant (row-axis + optional expert-major col-axis for `2D-2D` dW).
       - Zero-spill fused SwiGLU+MXFP8-quant (eliminates `1,049,088 x 384` BF16 `A` HBM write/read).
       - Zero-spill 1-launch fused `act_bwd_direct`+MXFP8-quant (eliminates `dH` & `Aw` BF16 HBM round-trips
         when `F % 128 == 0`, with exact general path for arbitrary `F % 32 == 0`).
       - Batched 3D expert weight MXFP8 quantizer (`[E, N, K]` -> `[E, N, K]` fp8 + `[E, pad128(N)*pad4(K//32)]`).
  4. `nvfp4` (`nvfp4_grouped_mm`):
     Native Blackwell `sm_103f` 2-CTA `F.scaled_grouped_mm` (`aten._scaled_grouped_mm_v2`) with
     `[BlockWise1x16, TensorWise]` (`float4_e2m1fn_x2` + `_e4m3_ceil` `float8_e4m3fn` `SWIZZLE_32_4_4` +
     per-expert `[E]` `float32` global scales matching `mslk::gemm::f4f4bf16_grouped_mm`'s `&global_scale[g]`
     contract!) + `64x64` dual-axis Triton quantizers + hardware Blackwell PTX `cvt.rs.satfinite.e2m1x4.f32`
     unbiased backward stochastic rounding.
  5. Hybrid `dw_recipe`:
     Independently toggle `dw_recipe in ("same", "bf16", "rowwise_fp8", "mxfp8", "nvfp4")` — e.g.
     `recipe="mxfp8", dw_recipe="bf16"` or `recipe="nvfp4", dw_recipe="bf16"` eliminates all col-axis
     transposes/quantization and executes `dW1`/`dW2` in lossless 2-CTA BF16 `F.grouped_mm`.

Invariants (`AGENTS.md` Rules 1-4):
  - 100% `tl.int64` global pointer arithmetic across all Triton kernels.
  - Zero weight caching (re-quantizes master FP32/BF16 `nn.Parameter` weights on the fly).
  - Zero `nn.Parameter` identity mutation, zero `state_dict()` changes, zero class mutation.
  - Full `set_fp8_enabled(model, False)` + `set_grouped_moe_fp8_enabled(model, False)` + `model.eval()` BF16 cooldown.
  - Zero edits to `b300_400m_scratch/` or `hyena_attn_128m/`.
"""

from __future__ import annotations

import os
import subprocess
import sys
import weakref
from dataclasses import dataclass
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


RecipeName = Literal["bf16", "rowwise_fp8", "mxfp8", "nvfp4"]
DWRecipeName = Literal["same", "bf16", "rowwise_fp8", "mxfp8", "nvfp4"]

FP8_E4M3_MAX: float = 448.0
NVFP4_E2M1_MAX: float = 6.0
NVFP4_SCALE_E4M3_MAX: float = 448.0
NVFP4_MAX_PRODUCT: float = NVFP4_E2M1_MAX * NVFP4_SCALE_E4M3_MAX  # 2688.0

_COMPILED_KERNELS_AUDIT: dict[Any, Any] = {}
_CAPABILITY_CACHE: dict[int | None, dict[str, Any]] = {}
_BLACKWELL_PTX_CACHE: dict[int | None, bool] = {}
_SR_SEED_STATE: int = 1337


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _pad_up(a: int, mult: int) -> int:
    return _ceil_div(a, mult) * int(mult)


def _next_pow2(n: int) -> int:
    n = int(n)
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _next_sr_seed() -> int:
    global _SR_SEED_STATE
    _SR_SEED_STATE = (_SR_SEED_STATE * 1664525 + 1013904223) & 0x7FFFFFFF
    return _SR_SEED_STATE


def seed_grouped_nvfp4_sr(seed: int) -> int:
    global _SR_SEED_STATE
    _SR_SEED_STATE = (int(seed) & 0x7FFFFFFF) or 1337
    return _SR_SEED_STATE


def _is_cuda_capturing(device: torch.device | None = None) -> bool:
    if device is not None and device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    with torch.cuda.device(device) if device is not None else _nullcontext():
        return bool(torch.cuda.is_current_stream_capturing())


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> bool:
        return False


def _record_compiled(key: Any, ck: Any, device: torch.device | None = None) -> None:
    if ck is not None and not _is_cuda_capturing(device):
        _COMPILED_KERNELS_AUDIT[key] = ck


def get_compiled_kernels_audit() -> dict[Any, Any]:
    """Return dictionary of all Triton CompiledKernel objects launched by this module."""
    return dict(_COMPILED_KERNELS_AUDIT)


def clear_compiled_kernels_audit() -> None:
    _COMPILED_KERNELS_AUDIT.clear()


def _is_blackwell_cuda(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _BLACKWELL_PTX_CACHE.get(idx)
    if cached is None:
        cc = torch.cuda.get_device_capability(idx)
        cached = bool(cc[0] >= 10)
        _BLACKWELL_PTX_CACHE[idx] = cached
    return cached


def _has_scaled_grouped_mm_v2() -> bool:
    return hasattr(F, "scaled_grouped_mm") and hasattr(torch, "_scaled_grouped_mm_v2")


try:
    _RECIPE_MXFP8_INTS: list[int] = [F.ScalingType.BlockWise1x32.value]
    _SWIZ_32_4_4_INTS: list[int] = [F.SwizzleType.SWIZZLE_32_4_4.value]
    _RECIPE_ROWWISE_INTS: list[int] = [F.ScalingType.RowWise.value]
    _SWIZ_NONE_INTS: list[int] = [F.SwizzleType.NO_SWIZZLE.value]
    _RECIPE_NVFP4_INTS: list[int] = [
        F.ScalingType.BlockWise1x16.value,
        F.ScalingType.TensorWise.value,
    ]
    _SWIZ_NVFP4_INTS: list[int] = [
        F.SwizzleType.SWIZZLE_32_4_4.value,
        F.SwizzleType.NO_SWIZZLE.value,
    ]
except Exception:  # pragma: no cover
    _RECIPE_MXFP8_INTS = []
    _SWIZ_32_4_4_INTS = []
    _RECIPE_ROWWISE_INTS = []
    _SWIZ_NONE_INTS = []
    _RECIPE_NVFP4_INTS = []
    _SWIZ_NVFP4_INTS = []


# =============================================================================
# 1. Pure-PyTorch Reference Math (CPU Tests, Parity, & Fallbacks)
# =============================================================================


def to_blocked_swizzle_32_4_4_ref(scales_2d: torch.Tensor) -> torch.Tensor:
    """Reference `SWIZZLE_32_4_4` layout matching cuBLASLt / CUTLASS `Sm1xxBlockScaledConfig`.

    Input: `[R, C_blks]` (`float8_e8m0fnu`, `float8_e4m3fn`, or `uint8`).
    Output: `[pad128(R), pad4(C_blks)]` of identical dtype in `SWIZZLE_32_4_4` tile order:
      `padded.view(nr, 4, 32, nc, 4).permute(0, 3, 2, 1, 4).contiguous().view(R_pad, C_pad)`.
    """
    orig_dtype = scales_2d.dtype
    su8 = scales_2d.contiguous().view(torch.uint8)
    R, C = su8.shape
    nr = _ceil_div(R, 128)
    nc = _ceil_div(C, 4)
    R_pad, C_pad = nr * 128, nc * 4
    padded = torch.zeros((R_pad, C_pad), device=su8.device, dtype=torch.uint8)
    padded[:R, :C] = su8
    blocked = (
        padded.view(nr, 4, 32, nc, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(R_pad, C_pad)
    )
    return blocked.view(orig_dtype)


def from_blocked_swizzle_32_4_4_ref(
    scales_swiz: torch.Tensor, R: int, C_blks: int
) -> torch.Tensor:
    """Inverse of `to_blocked_swizzle_32_4_4_ref` returning unswizzled `[R, C_blks]`."""
    orig_dtype = scales_swiz.dtype
    nr = _ceil_div(R, 128)
    nc = _ceil_div(C_blks, 4)
    su8 = scales_swiz.contiguous().view(torch.uint8).view(nr, nc, 32, 4, 4)
    unswiz = su8.permute(0, 3, 2, 1, 4).contiguous().view(nr * 128, nc * 4)
    return unswiz[:R, :C_blks].contiguous().view(orig_dtype)


def _ceil_e4m3_torch(t: torch.Tensor) -> torch.Tensor:
    """Bit-exact upward E4M3 ceiling of non-negative FP32 `t` in `[0, 448]`."""
    rn = t.to(torch.float8_e4m3fn)
    u8 = rn.view(torch.uint8)
    up = (rn.float() < t) & (u8 < 0x7E)
    return torch.where(up, u8 + 1, u8).to(torch.uint8).view(torch.float8_e4m3fn)


def _quantize_e2m1_rtn_torch(u: torch.Tensor) -> torch.Tensor:
    """IEEE round-to-nearest-even quantization of FP32 `u` to 4-bit E2M1 nibbles (`uint8` in 0..15)."""
    sign = (u < 0).to(torch.uint8) << 3
    a = u.abs()
    code = torch.where(a > 0.25, 1, 0)
    code = torch.where(a >= 0.75, 2, code)
    code = torch.where(a > 1.25, 3, code)
    code = torch.where(a >= 1.75, 4, code)
    code = torch.where(a > 2.50, 5, code)
    code = torch.where(a >= 3.50, 6, code)
    code = torch.where(a > 5.00, 7, code)
    return sign | code.to(torch.uint8)


def _quantize_e2m1_sr_torch(u: torch.Tensor, sr_seed: int) -> torch.Tensor:
    """Unbiased stochastic rounding of FP32 `u` to 4-bit E2M1 nibbles (`uint8` in 0..15)."""
    sign = (u < 0).to(torch.uint8) << 3
    a = u.abs().clamp(max=NVFP4_E2M1_MAX)
    s = torch.where(a < 2.0, 2.0 * a, torch.where(a < 4.0, a + 2.0, 0.5 * a + 4.0))
    fl = torch.floor(s)
    prob = (s - fl).clamp(0.0, 1.0)
    gen = torch.Generator(device=u.device).manual_seed(int(sr_seed) & 0x7FFFFFFF)
    rand_u = torch.rand(u.shape, device=u.device, generator=gen, dtype=torch.float32)
    code = (fl.to(torch.int32) + (rand_u < prob).to(torch.int32)).clamp(max=7).to(torch.uint8)
    return sign | code


def _pack_e2m1_nibbles(nib: torch.Tensor) -> torch.Tensor:
    """Pack `[..., K]` `uint8` E2M1 nibbles -> `[..., K // 2]` `float4_e2m1fn_x2`."""
    shape = nib.shape
    nib2 = nib.view(*shape[:-1], shape[-1] // 2, 2)
    packed = ((nib2[..., 0] & 0x0F) | ((nib2[..., 1] & 0x0F) << 4)).contiguous()
    return packed.view(torch.float4_e2m1fn_x2)


def _unpack_e2m1_nibbles(q_fp4: torch.Tensor) -> torch.Tensor:
    """Unpack `[..., K // 2]` `float4_e2m1fn_x2` -> `[..., K]` FP32 values."""
    u8 = q_fp4.view(torch.uint8)
    lo = (u8 & 0x0F).to(torch.long)
    hi = ((u8 >> 4) & 0x0F).to(torch.long)
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=q_fp4.device,
        dtype=torch.float32,
    )
    return torch.stack([lut[lo], lut[hi]], dim=-1).reshape(*q_fp4.shape[:-1], q_fp4.shape[-1] * 2)


def quantize_mxfp8_2d_ref(
    x: torch.Tensor, *, round_fp32: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch RCEIL E8M0 + `SWIZZLE_32_4_4` MXFP8 quantizer along last dim (`K % 32 == 0`)."""
    R, K = x.shape
    if K % 32 != 0:
        raise ValueError(f"MXFP8 requires K % 32 == 0, got {K}")
    xf = (
        x.to(torch.bfloat16).float()
        if (round_fp32 and x.dtype == torch.float32)
        else x.float()
    ).view(R, K // 32, 32)
    amax = xf.abs().amax(dim=-1)
    ratio_i32 = (amax / FP8_E4M3_MAX).contiguous().view(torch.int32)
    exp_b = (ratio_i32 >> 23) & 0xFF
    has_frac = (ratio_i32 & 0x7FFFFF) != 0
    s_u8 = torch.clamp(exp_b + has_frac.to(torch.int32), max=254).to(torch.uint8)
    s_f32 = (torch.clamp(s_u8.to(torch.int32), min=1) << 23).view(torch.float32)
    q = torch.clamp(xf / s_f32.unsqueeze(-1), -FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(R, K)
    s_swiz = to_blocked_swizzle_32_4_4_ref(s_u8.view(torch.float8_e8m0fnu))
    return q.contiguous(), s_swiz


def dequantize_mxfp8_2d_ref(q: torch.Tensor, s_swiz: torch.Tensor) -> torch.Tensor:
    """Reference dequantizer for `[R, K]` MXFP8 + `SWIZZLE_32_4_4` E8M0 scales."""
    R, K = q.shape
    s_u8 = from_blocked_swizzle_32_4_4_ref(s_swiz, R, K // 32).view(torch.uint8)
    si = s_u8.to(torch.int32)
    sc = torch.where(si == 0, torch.full_like(si, 2.0 ** -127, dtype=torch.float32), (si << 23).view(torch.float32))
    return (q.float().view(R, K // 32, 32) * sc.unsqueeze(-1)).view(R, K)


def quantize_nvfp4_2d_ref(
    x: torch.Tensor,
    s_global: torch.Tensor,
    *,
    use_sr: bool = False,
    sr_seed: int = 1337,
    round_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch `BlockWise1x16` + `_ceil_e4m3` + `SWIZZLE_32_4_4` NVFP4 quantizer (`K % 16 == 0`)."""
    R, K = x.shape
    if K % 16 != 0:
        raise ValueError(f"NVFP4 requires K % 16 == 0, got {K}")
    xf = (
        x.to(torch.bfloat16).float()
        if (round_fp32 and x.dtype == torch.float32)
        else x.float()
    ).view(R, K // 16, 16)
    sg = s_global.reshape(1).float().clamp(min=1e-12)
    blk_amax = xf.abs().amax(dim=-1)
    s_blk_fp8 = _ceil_e4m3_torch(torch.clamp(blk_amax / (NVFP4_E2M1_MAX * sg), 0.0, NVFP4_SCALE_E4M3_MAX))
    s_eff = s_blk_fp8.float() * sg
    inv_eff = torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff))
    u = xf * inv_eff.unsqueeze(-1)
    nib = _quantize_e2m1_sr_torch(u, sr_seed) if use_sr else _quantize_e2m1_rtn_torch(u)
    q = _pack_e2m1_nibbles(nib.view(R, K))
    s_swiz = to_blocked_swizzle_32_4_4_ref(s_blk_fp8)
    return q, s_swiz


def dequantize_nvfp4_2d_ref(
    q_fp4: torch.Tensor, s_swiz: torch.Tensor, s_global: torch.Tensor
) -> torch.Tensor:
    """Reference dequantizer for `[R, K // 2]` NVFP4 + `SWIZZLE_32_4_4` E4M3 + scalar global scale."""
    vals = _unpack_e2m1_nibbles(q_fp4)
    R, K = vals.shape
    s_blk = from_blocked_swizzle_32_4_4_ref(s_swiz, R, K // 16).float()
    return (vals.view(R, K // 16, 16) * s_blk.unsqueeze(-1) * s_global.reshape(1).float()).view(R, K)


def quantize_mxfp8_expert_major_2d2d_ref(
    x_pad: torch.Tensor,
    starts_pad: torch.Tensor,
    counts_pad: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference expert-major `2D-2D` col-axis MXFP8 quantizer matching `mslk::gemm::mx8mx8bf16_grouped_mm`.

    Input: `x_pad [R_pad_alloc, C]` (`starts_pad`, `counts_pad` multiples of 128).
    Returns:
      - `q_col_t`: `[C, R_pad_alloc]` `float8_e4m3fn` contiguous
      - `s_col`:   `[pad128(C), R_pad_alloc // 32]` `float8_e8m0fnu` where expert `e`'s `SWIZZLE_32_4_4`
        block `[pad128(C), M_e_pad // 32]` starts contiguously at byte offset `pad128(C) * (starts_pad[e] // 32)`.
    """
    R_pad, C = x_pad.shape
    C_pad = _pad_up(C, 128)
    q_col_t = torch.zeros((C, R_pad), device=x_pad.device, dtype=torch.float8_e4m3fn)
    s_flat = torch.zeros((C_pad * (R_pad // 32),), device=x_pad.device, dtype=torch.uint8)
    sp = starts_pad.tolist()
    cp = counts_pad.tolist()
    for e in range(len(sp)):
        r0, m_e = int(sp[e]), int(cp[e])
        if m_e <= 0:
            continue
        xe_t = x_pad[r0 : r0 + m_e, :].t().contiguous()  # [C, m_e]
        qe, se = quantize_mxfp8_2d_ref(xe_t)
        q_col_t[:, r0 : r0 + m_e] = qe
        b0 = C_pad * (r0 // 32)
        se_u8 = se.view(torch.uint8).reshape(-1)
        s_flat[b0 : b0 + se_u8.numel()] = se_u8
    return q_col_t, s_flat.view(C_pad, R_pad // 32).view(torch.float8_e8m0fnu)


def quantize_nvfp4_expert_major_2d2d_ref(
    x_pad: torch.Tensor,
    starts_pad: torch.Tensor,
    counts_pad: torch.Tensor,
    s_global_e: torch.Tensor,
    *,
    use_sr: bool = False,
    sr_seed: int = 1337,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference expert-major `2D-2D` col-axis NVFP4 quantizer matching `mslk::gemm::f4f4bf16_grouped_mm`."""
    R_pad, C = x_pad.shape
    C_pad = _pad_up(C, 128)
    q_col_t = torch.zeros((C, R_pad // 2), device=x_pad.device, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s_flat = torch.zeros((C_pad * (R_pad // 16),), device=x_pad.device, dtype=torch.uint8)
    sp = starts_pad.tolist()
    cp = counts_pad.tolist()
    for e in range(len(sp)):
        r0, m_e = int(sp[e]), int(cp[e])
        if m_e <= 0:
            continue
        xe_t = x_pad[r0 : r0 + m_e, :].t().contiguous()  # [C, m_e]
        qe, se = quantize_nvfp4_2d_ref(xe_t, s_global_e[e], use_sr=use_sr, sr_seed=sr_seed + e)
        q_col_t.view(torch.uint8)[:, r0 // 2 : (r0 + m_e) // 2] = qe.view(torch.uint8)
        b0 = C_pad * (r0 // 16)
        se_u8 = se.view(torch.uint8).reshape(-1)
        s_flat[b0 : b0 + se_u8.numel()] = se_u8
    return q_col_t, s_flat.view(C_pad, R_pad // 16).view(torch.float8_e4m3fn)


def expert_swiglu_reference(
    x: torch.Tensor,
    idx: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    """Exact differentiable PyTorch reference for routed SwiGLU experts (supports sentinel `idx == E`)."""
    S, K = idx.shape
    E, two_f, Din = w1.shape
    Fdim = two_f // 2
    Dout = w2.shape[1]
    if S == 0 or K == 0 or E == 0:
        tie = (x.sum() * 0 + gate.sum() * 0 + w1.sum() * 0 + w2.sum() * 0).to(x.dtype)
        return x.new_zeros((S, Dout)) + tie

    out = x.new_zeros((S, Dout), dtype=torch.float64 if x.dtype == torch.float64 else torch.float32)
    flat_idx = idx.reshape(-1)
    flat_src = torch.arange(S, device=x.device).unsqueeze(1).expand(S, K).reshape(-1)
    flat_gate = gate.reshape(-1).to(out.dtype)
    for e in range(E):
        sel = flat_idx == e
        if not sel.any():
            continue
        src_e = flat_src[sel]
        g_e = flat_gate[sel]
        xe = x.index_select(0, src_e).to(out.dtype)
        he = xe @ w1[e].to(out.dtype).t()
        hg, hu = he[:, :Fdim], he[:, Fdim:]
        ae = F.silu(hg) * hu
        oe = ae @ w2[e].to(out.dtype).t()
        out.index_add_(0, src_e, oe * g_e.unsqueeze(-1))
    return out.to(x.dtype)


# =============================================================================
# 2. Triton 3.9 Kernels (100% tl.int64 Indexing, 0/0 B Spills, SMEM <= 99 KiB)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _build_padded_tile_map_kernel(
        starts_raw_ptr,   # [E] int32
        counts_ptr,       # [E] int32
        starts_pad_ptr,   # [E] int32
        counts_pad_ptr,   # [E] int32
        tile_e_ptr,       # [P_max] int32 (pre-filled with -1)
        tile_r_raw_ptr,   # [P_max] int32
        tile_valid_ptr,   # [P_max] int32
        tile_local_t_ptr, # [P_max] int32
        E,
        P_max,
        TILE_M: tl.constexpr,   # 128
        BLOCK_J: tl.constexpr,  # 64
    ):
        """1-launch zero-sync padded tile map: tile `t` owns `[t*TILE_M, (t+1)*TILE_M)` inside expert `e`."""
        e = tl.program_id(0).to(tl.int64)
        if e >= E:
            return
        cnt_pad = tl.load(counts_pad_ptr + e).to(tl.int64)
        n_tiles = cnt_pad // TILE_M
        if n_tiles <= 0:
            return
        r_raw0 = tl.load(starts_raw_ptr + e).to(tl.int64)
        cnt_raw = tl.load(counts_ptr + e).to(tl.int64)
        t_start = tl.load(starts_pad_ptr + e).to(tl.int64) // TILE_M
        P64 = tl.full((), 0, tl.int64) + P_max
        for j0 in range(0, n_tiles, BLOCK_J):
            j = j0 + tl.arange(0, BLOCK_J).to(tl.int64)
            t_idx = t_start + j
            jm = (j < n_tiles) & (t_idx >= 0) & (t_idx < P64)
            rem = cnt_raw - j * TILE_M
            valid = tl.minimum(tl.maximum(rem, 0), TILE_M).to(tl.int32)
            tl.store(tile_e_ptr + t_idx, tl.zeros([BLOCK_J], dtype=tl.int32) + e.to(tl.int32), mask=jm)
            tl.store(tile_r_raw_ptr + t_idx, (r_raw0 + j * TILE_M).to(tl.int32), mask=jm)
            tl.store(tile_valid_ptr + t_idx, valid, mask=jm)
            tl.store(tile_local_t_ptr + t_idx, j.to(tl.int32), mask=jm)

    @triton.jit
    def _gather_bf16_kernel(
        x_ptr,          # [S, C] bf16
        src_ptr,        # [R] int32
        out_ptr,        # [R, C] bf16
        S, R, C,
        stride_x, stride_o,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """High-bandwidth coalesced BF16 gather (`out[r, :] = x[src[r], :]`, sentinel-safe)."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        R64 = tl.full((), 0, tl.int64) + R
        S64 = tl.full((), 0, tl.int64) + S
        C64 = tl.full((), 0, tl.int64) + C
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        rm = rows < R64
        cm = cols < C64
        src32 = tl.load(src_ptr + rows, mask=rm, other=-1).to(tl.int64)
        ok = rm & (src32 >= 0) & (src32 < S64)
        src_safe = tl.where(ok, src32, 0)
        vals = tl.load(x_ptr + src_safe[:, None] * stride_x + cols[None, :], mask=ok[:, None] & cm[None, :], other=0.0)
        tl.store(out_ptr + rows[:, None] * stride_o + cols[None, :], vals, mask=rm[:, None] & cm[None, :])

    @triton.jit
    def _gather_bf16_padded_kernel(
        x_ptr,          # [S, C] bf16
        src_ptr,        # [R_raw] int32
        slot_ptr,       # [R_raw] int32
        gate_ptr,       # [S * K_slots] fp32
        tile_e_ptr,     # [P_max] int32
        tile_r_raw_ptr, # [P_max] int32
        tile_valid_ptr, # [P_max] int32
        out_ptr,        # [R_pad_alloc, C] bf16
        S, C, K_slots,
        stride_x, stride_o,
        MASK_ZERO_GATE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-sync 128-row-padded BF16 gather with exact `0.0` tail rows (used by hybrid `dw_recipe='bf16'`)."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        t = pid_r32 // 4
        r_sub = pid_r32 % 4
        if tl.load(tile_e_ptr + t) < 0:
            return
        S64 = tl.full((), 0, tl.int64) + S
        C64 = tl.full((), 0, tl.int64) + C
        K64 = tl.full((), 0, tl.int64) + K_slots
        r_raw0 = tl.load(tile_r_raw_ptr + t).to(tl.int64)
        valid_cnt = tl.load(tile_valid_ptr + t).to(tl.int64)
        r_local = tl.arange(0, 32).to(tl.int64)
        r_in_tile = r_sub * 32 + r_local
        r_pad_offs = pid_r32 * 32 + r_local
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64
        r_valid = r_in_tile < valid_cnt
        r_raw_offs = r_raw0 + r_in_tile
        src32 = tl.load(src_ptr + r_raw_offs, mask=r_valid, other=-1).to(tl.int64)
        ok = r_valid & (src32 >= 0) & (src32 < S64)
        src_safe = tl.where(ok, src32, 0)
        if MASK_ZERO_GATE:
            slot32 = tl.load(slot_ptr + r_raw_offs, mask=ok, other=-1).to(tl.int64)
            ok_g = ok & (slot32 >= 0) & (slot32 < K64)
            gr = tl.where(ok_g, tl.load(gate_ptr + tl.where(ok_g, src_safe * K64 + slot32, 0), mask=ok_g, other=0.0).to(tl.float32), 0.0)
            ok = ok & (gr != 0.0)
        vals = tl.load(x_ptr + src_safe[:, None] * stride_x + c_offs[None, :], mask=ok[:, None] & cm[None, :], other=0.0)
        tl.store(out_ptr + r_pad_offs[:, None] * stride_o + c_offs[None, :], vals, mask=cm[None, :])

    @triton.jit
    def _swiglu_fwd_bf16_kernel(
        h_ptr,          # [R, 2F] bf16
        a_ptr,          # [R, F] bf16
        R, Fdim,
        stride_h, stride_a,
        BLOCK_R: tl.constexpr,
        BLOCK_F: tl.constexpr,
    ):
        """Fused SwiGLU forward: `A = silu(H[:, :F]) * H[:, F:2F]`."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_f = tl.program_id(1).to(tl.int64)
        R64 = tl.full((), 0, tl.int64) + R
        F64 = tl.full((), 0, tl.int64) + Fdim
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        cols = pid_f * BLOCK_F + tl.arange(0, BLOCK_F).to(tl.int64)
        m = (rows[:, None] < R64) & (cols[None, :] < F64)
        hp = h_ptr + rows[:, None] * stride_h + cols[None, :]
        g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
        u = tl.load(hp + F64, mask=m, other=0.0).to(tl.float32)
        a = g * tl.sigmoid(g) * u
        tl.store(a_ptr + rows[:, None] * stride_a + cols[None, :], a.to(a_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _act_bwd_direct_bf16_kernel(
        h_ptr,          # [R, 2F] bf16
        dau_ptr,        # [R, F] bf16
        src_ptr,        # [R] int32
        slot_ptr,       # [R] int32
        gate_ptr,       # [S * K] fp32
        dh_ptr,         # [R, 2F] bf16
        aw_ptr,         # [R, F] bf16
        dgate_out_ptr,  # [S * K] fp32 (zero-initialized for sentinels)
        S, R, Fdim, K_slots, nvalid_ptr, E,
        stride_h, stride_dau, stride_dh, stride_aw,
        BLOCK_R: tl.constexpr,
        BLOCK_F: tl.constexpr,
    ):
        """Deterministic 1-launch `act_bwd_direct`: loads `gate[src*K+slot]` directly & scatters `dgate` directly."""
        pid = tl.program_id(0).to(tl.int64)
        R64 = tl.full((), 0, tl.int64) + R
        S64 = tl.full((), 0, tl.int64) + S
        F64 = tl.full((), 0, tl.int64) + Fdim
        K64 = tl.full((), 0, tl.int64) + K_slots
        nvalid = tl.load(nvalid_ptr + (E - 1)).to(tl.int64) if E > 0 else tl.full((), 0, tl.int64)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        rm = rows < R64
        active = rm & (rows < nvalid)
        src32 = tl.load(src_ptr + rows, mask=active, other=-1).to(tl.int64)
        slot32 = tl.load(slot_ptr + rows, mask=active, other=-1).to(tl.int64)
        ok = active & (src32 >= 0) & (src32 < S64) & (slot32 >= 0) & (slot32 < K64)
        g_idx = tl.where(ok, src32 * K64 + slot32, 0)
        gr = tl.where(ok, tl.load(gate_ptr + g_idx, mask=ok, other=0.0).to(tl.float32), 0.0)
        gr0 = gr == 0.0
        acc = tl.zeros([BLOCK_R], dtype=tl.float32)

        for f0 in range(0, Fdim, BLOCK_F):
            cols = (tl.full((), 0, tl.int64) + f0) + tl.arange(0, BLOCK_F).to(tl.int64)
            m = rm[:, None] & (cols[None, :] < F64)
            m_ok = ok[:, None] & (cols[None, :] < F64)
            hp = h_ptr + rows[:, None] * stride_h + cols[None, :]
            g = tl.load(hp, mask=m_ok, other=0.0).to(tl.float32)
            u = tl.load(hp + F64, mask=m_ok, other=0.0).to(tl.float32)
            dau = tl.load(dau_ptr + rows[:, None] * stride_dau + cols[None, :], mask=m_ok, other=0.0).to(tl.float32)
            s = tl.sigmoid(g)
            silu = g * s
            a = silu * u
            a_rnd = a.to(dh_ptr.dtype.element_ty).to(tl.float32)
            acc += tl.sum(tl.where(m_ok & (a_rnd != 0.0) & (dau != 0.0), dau * a_rnd, 0.0), axis=1)
            da = tl.where(gr0[:, None] | (~m_ok), 0.0, dau * gr[:, None])
            fg = u * (s * (1.0 + g * (1.0 - s)))
            dg = tl.where((da == 0.0) | (fg == 0.0), 0.0, da * fg)
            du = tl.where((da == 0.0) | (silu == 0.0), 0.0, da * silu)
            dhp = dh_ptr + rows[:, None] * stride_dh + cols[None, :]
            tl.store(dhp, dg.to(dh_ptr.dtype.element_ty), mask=m)
            tl.store(dhp + F64, du.to(dh_ptr.dtype.element_ty), mask=m)
            aw = tl.where(gr0[:, None] | (~m_ok) | (a_rnd == 0.0), 0.0, a_rnd * gr[:, None])
            tl.store(aw_ptr + rows[:, None] * stride_aw + cols[None, :], aw.to(aw_ptr.dtype.element_ty), mask=m)

        tl.store(dgate_out_ptr + g_idx, acc, mask=ok)

    @triton.jit
    def _combine_padded_kernel(
        o_ptr,          # [R_alloc, D] bf16
        inv_ptr,        # [S * K] int32 (raw sorted index)
        idx_ptr,        # [S * K] int32 (expert id in [0, E], E = sentinel)
        shift_ptr,      # [E + 1] int32 (starts_pad[e] - starts_raw[e], shift[E] = 0)
        gate_ptr,       # [S * K] fp32 (unused if not HAS_GATE)
        out_ptr,        # [S, D] bf16/fp32
        S, D, E,
        stride_o, stride_out,
        K: tl.constexpr,
        HAS_GATE: tl.constexpr,
        USE_SHIFT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Deterministic fixed-j-order FP32 combine supporting padded expert rows via `shift[idx]`."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        S64 = tl.full((), 0, tl.int64) + S
        D64 = tl.full((), 0, tl.int64) + D
        E64 = tl.full((), 0, tl.int64) + E
        rows = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        rm = rows < S64
        cm = cols < D64
        m = rm[:, None] & cm[None, :]
        acc = tl.zeros([BLOCK_S, BLOCK_D], dtype=tl.float32)

        for j in range(K):
            p = rows * K + j
            e_id = tl.load(idx_ptr + p, mask=rm, other=E).to(tl.int64)
            valid_j = rm & (e_id >= 0) & (e_id < E64)
            r_raw = tl.load(inv_ptr + p, mask=valid_j, other=0).to(tl.int64)
            if USE_SHIFT:
                sh = tl.load(shift_ptr + tl.where(valid_j, e_id, 0), mask=valid_j, other=0).to(tl.int64)
                r_row = r_raw + sh
            else:
                r_row = r_raw
            mj = valid_j[:, None] & cm[None, :]
            v = tl.load(o_ptr + r_row[:, None] * stride_o + cols[None, :], mask=mj, other=0.0).to(tl.float32)
            if HAS_GATE:
                gw = tl.load(gate_ptr + p, mask=valid_j, other=0.0).to(tl.float32)
                v = tl.where(mj & (gw[:, None] != 0.0), v * gw[:, None], 0.0)
            acc += v

        tl.store(out_ptr + rows[:, None] * stride_out + cols[None, :], acc.to(out_ptr.dtype.element_ty), mask=m)

    # -------------------------------------------------------------------------
    # MXFP8 (`BlockWise1x32`, RCEIL E8M0, `SWIZZLE_32_4_4`) Triton Kernels
    # -------------------------------------------------------------------------

    @triton.jit
    def _mxfp8_quant_weights_3d_kernel(
        w_ptr,          # [E, N, K] bf16/fp32 contiguous
        q_row_ptr,      # [E, N, K] fp8 contiguous (unused if not NEED_ROW)
        s_row_u32_ptr,  # [E, num_n_tiles * 128 * num_k_tiles] uint32 (packed 4x e8m0)
        q_col_t_ptr,    # [E, K, N] fp8 contiguous (unused if not NEED_COL)
        s_col_u8_ptr,   # [E, num_k_tiles * num_n_tiles * 512] uint8
        N, K,
        num_n_tiles,    # cdiv(N, 128)
        num_k_tiles,    # cdiv(K, 128)
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        ROUND_FP32: tl.constexpr,
    ):
        """1-load batched 3D expert weight MXFP8 quantizer (`32x128` tile, `0/0 B` spills)."""
        pid_n32 = tl.program_id(0).to(tl.int64)
        tk = tl.program_id(1).to(tl.int64)
        e = tl.program_id(2).to(tl.int64)

        N64 = tl.full((), 0, tl.int64) + N
        K64 = tl.full((), 0, tl.int64) + K
        nn64 = tl.full((), 0, tl.int64) + num_n_tiles
        nk64 = tl.full((), 0, tl.int64) + num_k_tiles

        tn = pid_n32 // 4
        n_sub = pid_n32 % 4
        n_local = tl.arange(0, 32).to(tl.int64)
        k_local = tl.arange(0, 128).to(tl.int64)
        n_offs = pid_n32 * 32 + n_local
        k_offs = tk * 128 + k_local
        nm = n_offs < N64
        km = k_offs < K64
        m_in = nm[:, None] & km[None, :]

        w_base = e * (N64 * K64)
        w_raw = tl.load(w_ptr + w_base + n_offs[:, None] * K64 + k_offs[None, :], mask=m_in, other=0.0)
        w_f32 = (w_raw.to(tl.bfloat16) if (ROUND_FP32 and w_raw.dtype == tl.float32) else w_raw).to(tl.float32)

        if NEED_ROW:
            w_r3d = tl.reshape(w_f32, (32, 4, 32))
            row_amax = tl.max(tl.abs(w_r3d), axis=2)
            r_i32 = tl.cast(row_amax / 448.0, tl.int32, bitcast=True)
            r_exp = (r_i32 >> 23) & 0xFF
            r_frac = (r_i32 & 0x7FFFFF) != 0
            s_r_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
            s_r_f = tl.cast(tl.maximum(s_r_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_r = tl.reshape(tl.clamp(w_r3d / s_r_f[:, :, None], -448.0, 448.0).to(tl.float8e4nv), (32, 128))
            tl.store(q_row_ptr + w_base + n_offs[:, None] * K64 + k_offs[None, :], q_r, mask=m_in)
            ev, od = tl.split(tl.reshape(s_r_u8.to(tl.uint32), (32, 2, 2)))
            b0, b2 = tl.split(ev)
            b1, b3 = tl.split(od)
            packed_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
            s_row_e_base = e * (nn64 * nk64 * 128)
            tl.store(s_row_u32_ptr + s_row_e_base + (tn * nk64 + tk) * 128 + n_local * 4 + n_sub, packed_u32)

        if NEED_COL:
            wt_f32 = tl.trans(w_f32)  # [128, 32]
            col_amax = tl.max(tl.abs(wt_f32), axis=1)
            c_i32 = tl.cast(col_amax / 448.0, tl.int32, bitcast=True)
            c_exp = (c_i32 >> 23) & 0xFF
            c_frac = (c_i32 & 0x7FFFFF) != 0
            s_c_u8 = tl.minimum(c_exp + tl.where(c_frac, 1, 0), 254).to(tl.uint8)
            s_c_f = tl.cast(tl.maximum(s_c_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_c = tl.clamp(wt_f32 / s_c_f[:, None], -448.0, 448.0).to(tl.float8e4nv)
            m_col = km[:, None] & nm[None, :]
            tl.store(q_col_t_ptr + w_base + k_offs[:, None] * N64 + n_offs[None, :], q_c, mask=m_col)
            col_swiz_base = (k_local % 32) * 16 + (k_local // 32) * 4
            s_col_e_base = e * (nk64 * nn64 * 512)
            tl.store(s_col_u8_ptr + s_col_e_base + (tk * nn64 + tn) * 512 + col_swiz_base + n_sub, s_c_u8)

    @triton.jit
    def _gather_mxfp8_padded_kernel(
        x_ptr,              # [S, C] bf16/fp32
        src_ptr,            # [R_raw] int32
        slot_ptr,           # [R_raw] int32 (unused if not MASK_ZERO_GATE)
        gate_ptr,           # [S * K_slots] fp32 (unused if not MASK_ZERO_GATE)
        tile_e_ptr,         # [P_max] int32
        tile_r_raw_ptr,     # [P_max] int32
        tile_valid_ptr,     # [P_max] int32
        tile_local_t_ptr,   # [P_max] int32
        starts_pad_ptr,     # [E] int32
        counts_pad_ptr,     # [E] int32
        q_row_ptr,          # [R_pad_alloc, C] fp8 (unused if not NEED_ROW)
        s_row_u32_ptr,      # [P_max * num_c_tiles * 128] uint32
        q_col_t_ptr,        # [C, R_pad_alloc] fp8 (unused if not NEED_COL)
        s_col_u8_ptr,       # [num_c_tiles * P_max * 512] uint8 (expert-major!)
        S, C, R_pad_alloc, K_slots,
        num_c_tiles,        # cdiv(C, 128)
        stride_x,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        MASK_ZERO_GATE_COL: tl.constexpr,
    ):
        """Fused gather + 128-row-padded Dual-Axis MXFP8 quantizer (`32x128` tile, `0/0 B` spills).

        Eliminates BF16 `Xs` / `dOg` HBM writes and emits ready-to-run `SWIZZLE_32_4_4` scales
        (both `2D-3D` row scales and expert-major `2D-2D` col scales). Tail padding rows get exact `0.0`.
        """
        pid_r32 = tl.program_id(0).to(tl.int64)
        tc = tl.program_id(1).to(tl.int64)
        t = pid_r32 // 4
        r_sub = pid_r32 % 4

        e = tl.load(tile_e_ptr + t).to(tl.int64)
        if e < 0:
            return

        S64 = tl.full((), 0, tl.int64) + S
        C64 = tl.full((), 0, tl.int64) + C
        Rp64 = tl.full((), 0, tl.int64) + R_pad_alloc
        nc64 = tl.full((), 0, tl.int64) + num_c_tiles
        K64 = tl.full((), 0, tl.int64) + K_slots

        r_raw0 = tl.load(tile_r_raw_ptr + t).to(tl.int64)
        valid_cnt = tl.load(tile_valid_ptr + t).to(tl.int64)

        r_local = tl.arange(0, 32).to(tl.int64)
        c_local = tl.arange(0, 128).to(tl.int64)
        r_in_tile = r_sub * 32 + r_local
        r_pad_offs = pid_r32 * 32 + r_local
        c_offs = tc * 128 + c_local
        cm = c_offs < C64
        r_valid = r_in_tile < valid_cnt
        r_raw_offs = r_raw0 + r_in_tile

        src32 = tl.load(src_ptr + r_raw_offs, mask=r_valid, other=-1).to(tl.int64)
        ok_row = r_valid & (src32 >= 0) & (src32 < S64)
        src_safe = tl.where(ok_row, src32, 0)

        x_f32 = tl.load(
            x_ptr + src_safe[:, None] * stride_x + c_offs[None, :],
            mask=ok_row[:, None] & cm[None, :],
            other=0.0,
        ).to(tl.float32)

        if NEED_ROW:
            x_r3d = tl.reshape(x_f32, (32, 4, 32))
            row_amax = tl.max(tl.abs(x_r3d), axis=2)
            r_i32 = tl.cast(row_amax / 448.0, tl.int32, bitcast=True)
            r_exp = (r_i32 >> 23) & 0xFF
            r_frac = (r_i32 & 0x7FFFFF) != 0
            s_r_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
            s_r_f = tl.cast(tl.maximum(s_r_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_r = tl.reshape(tl.clamp(x_r3d / s_r_f[:, :, None], -448.0, 448.0).to(tl.float8e4nv), (32, 128))
            tl.store(q_row_ptr + r_pad_offs[:, None] * C64 + c_offs[None, :], q_r, mask=cm[None, :])
            ev, od = tl.split(tl.reshape(s_r_u8.to(tl.uint32), (32, 2, 2)))
            b0, b2 = tl.split(ev)
            b1, b3 = tl.split(od)
            packed_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
            tl.store(s_row_u32_ptr + (t * nc64 + tc) * 128 + r_local * 4 + r_sub, packed_u32)

        if NEED_COL:
            if MASK_ZERO_GATE_COL:
                slot32 = tl.load(slot_ptr + r_raw_offs, mask=ok_row, other=-1).to(tl.int64)
                ok_g = ok_row & (slot32 >= 0) & (slot32 < K64)
                g_idx = tl.where(ok_g, src_safe * K64 + slot32, 0)
                gr = tl.where(ok_g, tl.load(gate_ptr + g_idx, mask=ok_g, other=0.0).to(tl.float32), 0.0)
                x_col_f32 = tl.where(gr[:, None] == 0.0, 0.0, x_f32)
            else:
                x_col_f32 = x_f32
            xt_f32 = tl.trans(x_col_f32)  # [128, 32]
            col_amax = tl.max(tl.abs(xt_f32), axis=1)
            c_i32 = tl.cast(col_amax / 448.0, tl.int32, bitcast=True)
            c_exp = (c_i32 >> 23) & 0xFF
            c_frac = (c_i32 & 0x7FFFFF) != 0
            s_c_u8 = tl.minimum(c_exp + tl.where(c_frac, 1, 0), 254).to(tl.uint8)
            s_c_f = tl.cast(tl.maximum(s_c_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_c = tl.clamp(xt_f32 / s_c_f[:, None], -448.0, 448.0).to(tl.float8e4nv)
            tl.store(q_col_t_ptr + c_offs[:, None] * Rp64 + r_pad_offs[None, :], q_c, mask=cm[:, None])
            # Expert-major SWIZZLE_32_4_4 offset matching mslk::gemm::set_grouped_gemm_args_kernel!
            e_start_pad = tl.load(starts_pad_ptr + e).to(tl.int64)
            e_cnt_pad = tl.load(counts_pad_ptr + e).to(tl.int64)
            k_tiles_e = e_cnt_pad // 128
            local_tk = tl.load(tile_local_t_ptr + t).to(tl.int64)
            base_e_bytes = (e_start_pad // 128) * nc64 * 512
            col_swiz_base = (c_local % 32) * 16 + (c_local // 32) * 4
            tl.store(
                s_col_u8_ptr + base_e_bytes + (tc * k_tiles_e + local_tk) * 512 + col_swiz_base + r_sub,
                s_c_u8,
            )

    @triton.jit
    def _swiglu_mxfp8_padded_kernel(
        h_ptr,          # [R_pad_alloc, 2F] bf16
        tile_e_ptr,     # [P_max] int32
        tile_valid_ptr, # [P_max] int32
        a_q_ptr,        # [R_pad_alloc, F] fp8
        s_a_u32_ptr,    # [P_max * num_f_tiles * 128] uint32
        Fdim,
        num_f_tiles,    # cdiv(F, 128)
        stride_h,
    ):
        """Fused SwiGLU + MXFP8 `SWIZZLE_32_4_4` quant (`32x128` tile, eliminates BF16 `A` HBM traffic!)."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        tf = tl.program_id(1).to(tl.int64)
        t = pid_r32 // 4
        r_sub = pid_r32 % 4
        if tl.load(tile_e_ptr + t) < 0:
            return

        F64 = tl.full((), 0, tl.int64) + Fdim
        nf64 = tl.full((), 0, tl.int64) + num_f_tiles
        valid_cnt = tl.load(tile_valid_ptr + t).to(tl.int64)
        r_local = tl.arange(0, 32).to(tl.int64)
        f_local = tl.arange(0, 128).to(tl.int64)
        r_valid = (r_sub * 32 + r_local) < valid_cnt
        r_pad_offs = pid_r32 * 32 + r_local
        f_offs = tf * 128 + f_local
        fm = f_offs < F64
        m = r_valid[:, None] & fm[None, :]

        hp = h_ptr + r_pad_offs[:, None] * stride_h + f_offs[None, :]
        g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
        u = tl.load(hp + F64, mask=m, other=0.0).to(tl.float32)
        a = tl.where(m, g * tl.sigmoid(g) * u, 0.0)

        a_3d = tl.reshape(a, (32, 4, 32))
        amax = tl.max(tl.abs(a_3d), axis=2)
        i32 = tl.cast(amax / 448.0, tl.int32, bitcast=True)
        exp = (i32 >> 23) & 0xFF
        frac = (i32 & 0x7FFFFF) != 0
        s_u8 = tl.minimum(exp + tl.where(frac, 1, 0), 254).to(tl.uint8)
        s_f = tl.cast(tl.maximum(s_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
        q = tl.reshape(tl.clamp(a_3d / s_f[:, :, None], -448.0, 448.0).to(tl.float8e4nv), (32, 128))
        tl.store(a_q_ptr + r_pad_offs[:, None] * F64 + f_offs[None, :], q, mask=fm[None, :])
        ev, od = tl.split(tl.reshape(s_u8.to(tl.uint32), (32, 2, 2)))
        b0, b2 = tl.split(ev)
        b1, b3 = tl.split(od)
        packed_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        tl.store(s_a_u32_ptr + (t * nf64 + tf) * 128 + r_local * 4 + r_sub, packed_u32)

    @triton.jit
    def _mxfp8_quant_padded_2d_kernel(
        x_ptr,            # [R_pad_alloc, C] bf16 (already padded to 128-row experts)
        tile_e_ptr,       # [P_max] int32
        tile_valid_ptr,   # [P_max] int32
        tile_local_t_ptr, # [P_max] int32
        starts_pad_ptr,   # [E] int32
        counts_pad_ptr,   # [E] int32
        q_row_ptr,        # [R_pad_alloc, C] fp8
        s_row_u32_ptr,    # [P_max * num_c_tiles * 128] uint32
        q_col_t_ptr,      # [C, R_pad_alloc] fp8
        s_col_u8_ptr,     # [num_c_tiles * P_max * 512] uint8 (expert-major)
        C, R_pad_alloc,
        num_c_tiles,
        stride_x,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
    ):
        """General padded dual-axis MXFP8 quantizer (used when `F % 128 != 0` or standalone)."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        tc = tl.program_id(1).to(tl.int64)
        t = pid_r32 // 4
        r_sub = pid_r32 % 4
        e = tl.load(tile_e_ptr + t).to(tl.int64)
        if e < 0:
            return

        C64 = tl.full((), 0, tl.int64) + C
        Rp64 = tl.full((), 0, tl.int64) + R_pad_alloc
        nc64 = tl.full((), 0, tl.int64) + num_c_tiles
        valid_cnt = tl.load(tile_valid_ptr + t).to(tl.int64)
        r_local = tl.arange(0, 32).to(tl.int64)
        c_local = tl.arange(0, 128).to(tl.int64)
        r_valid = (r_sub * 32 + r_local) < valid_cnt
        r_pad_offs = pid_r32 * 32 + r_local
        c_offs = tc * 128 + c_local
        cm = c_offs < C64
        x_f32 = tl.load(
            x_ptr + r_pad_offs[:, None] * stride_x + c_offs[None, :],
            mask=r_valid[:, None] & cm[None, :],
            other=0.0,
        ).to(tl.float32)

        if NEED_ROW:
            x_r3d = tl.reshape(x_f32, (32, 4, 32))
            row_amax = tl.max(tl.abs(x_r3d), axis=2)
            r_i32 = tl.cast(row_amax / 448.0, tl.int32, bitcast=True)
            r_exp = (r_i32 >> 23) & 0xFF
            r_frac = (r_i32 & 0x7FFFFF) != 0
            s_r_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
            s_r_f = tl.cast(tl.maximum(s_r_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_r = tl.reshape(tl.clamp(x_r3d / s_r_f[:, :, None], -448.0, 448.0).to(tl.float8e4nv), (32, 128))
            tl.store(q_row_ptr + r_pad_offs[:, None] * C64 + c_offs[None, :], q_r, mask=cm[None, :])
            ev, od = tl.split(tl.reshape(s_r_u8.to(tl.uint32), (32, 2, 2)))
            b0, b2 = tl.split(ev)
            b1, b3 = tl.split(od)
            tl.store(s_row_u32_ptr + (t * nc64 + tc) * 128 + r_local * 4 + r_sub, b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))

        if NEED_COL:
            xt_f32 = tl.trans(x_f32)
            col_amax = tl.max(tl.abs(xt_f32), axis=1)
            c_i32 = tl.cast(col_amax / 448.0, tl.int32, bitcast=True)
            c_exp = (c_i32 >> 23) & 0xFF
            c_frac = (c_i32 & 0x7FFFFF) != 0
            s_c_u8 = tl.minimum(c_exp + tl.where(c_frac, 1, 0), 254).to(tl.uint8)
            s_c_f = tl.cast(tl.maximum(s_c_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_c = tl.clamp(xt_f32 / s_c_f[:, None], -448.0, 448.0).to(tl.float8e4nv)
            tl.store(q_col_t_ptr + c_offs[:, None] * Rp64 + r_pad_offs[None, :], q_c, mask=cm[:, None])
            e_start_pad = tl.load(starts_pad_ptr + e).to(tl.int64)
            e_cnt_pad = tl.load(counts_pad_ptr + e).to(tl.int64)
            k_tiles_e = e_cnt_pad // 128
            local_tk = tl.load(tile_local_t_ptr + t).to(tl.int64)
            base_e_bytes = (e_start_pad // 128) * nc64 * 512
            col_swiz_base = (c_local % 32) * 16 + (c_local // 32) * 4
            tl.store(s_col_u8_ptr + base_e_bytes + (tc * k_tiles_e + local_tk) * 512 + col_swiz_base + r_sub, s_c_u8)

    @triton.jit
    def _act_bwd_direct_mxfp8_f128_kernel(
        h_ptr,              # [R_pad_alloc, 2F] bf16 (F % 128 == 0!)
        dau_ptr,            # [R_pad_alloc, F] bf16
        src_ptr,            # [R_raw] int32
        slot_ptr,           # [R_raw] int32
        gate_ptr,           # [S * K_slots] fp32
        tile_e_ptr,         # [P_max] int32
        tile_r_raw_ptr,     # [P_max] int32
        tile_valid_ptr,     # [P_max] int32
        tile_local_t_ptr,   # [P_max] int32
        starts_pad_ptr,     # [E] int32
        counts_pad_ptr,     # [E] int32
        dh_row_q_ptr,       # [R_pad_alloc, 2F] fp8
        s_dh_row_u8_ptr,    # [P_max * (2*num_f_tiles) * 512] uint8
        dh_col_t_q_ptr,     # [2F, R_pad_alloc] fp8 (unused if not EMIT_COL_MXFP8)
        s_dh_col_u8_ptr,    # [(2*num_f_tiles) * P_max * 512] uint8
        aw_col_t_q_ptr,     # [F, R_pad_alloc] fp8 (unused if not EMIT_COL_MXFP8)
        s_aw_col_u8_ptr,    # [num_f_tiles * P_max * 512] uint8
        dh_bf16_ptr,        # [R_pad_alloc, 2F] bf16 (unused if not EMIT_BF16_DW)
        aw_bf16_ptr,        # [R_pad_alloc, F] bf16 (unused if not EMIT_BF16_DW)
        dgate_out_ptr,      # [S * K_slots] fp32
        S, Fdim, R_pad_alloc, K_slots,
        num_f_tiles,        # F // 128
        stride_h, stride_dau,
        EMIT_COL_MXFP8: tl.constexpr,
        EMIT_BF16_DW: tl.constexpr,
    ):
        """1-launch deterministic `act_bwd_direct` + MXFP8 quant for `F % 128 == 0` (e.g. Walnut `F = 384`).

        Processes `32 x 32` blocks (`4` per `128`-col tile) so register footprint stays <= 190 regs with
        0/0 B PTXAS spills on `sm_103a` while writing bit-identical `SWIZZLE_32_4_4` row and expert-major
        column scales (`dH_row_q`, `dH_col_t_q`, `Aw_col_t_q`) OR `dH_bf16`/`Aw_bf16` (hybrid `dw_recipe="bf16"`).
        """
        pid_r32 = tl.program_id(0).to(tl.int64)
        t = pid_r32 // 4
        r_sub = pid_r32 % 4
        e = tl.load(tile_e_ptr + t).to(tl.int64)
        if e < 0:
            return

        S64 = tl.full((), 0, tl.int64) + S
        F64 = tl.full((), 0, tl.int64) + Fdim
        two_F64 = F64 * 2
        Rp64 = tl.full((), 0, tl.int64) + R_pad_alloc
        K64 = tl.full((), 0, tl.int64) + K_slots
        nf64 = tl.full((), 0, tl.int64) + num_f_tiles
        n2f64 = nf64 * 2

        r_raw0 = tl.load(tile_r_raw_ptr + t).to(tl.int64)
        valid_cnt = tl.load(tile_valid_ptr + t).to(tl.int64)
        r_local = tl.arange(0, 32).to(tl.int64)
        c32 = tl.arange(0, 32).to(tl.int64)
        r_in_tile = r_sub * 32 + r_local
        r_pad_offs = pid_r32 * 32 + r_local
        r_valid = r_in_tile < valid_cnt
        r_raw_offs = r_raw0 + r_in_tile

        src32 = tl.load(src_ptr + r_raw_offs, mask=r_valid, other=-1).to(tl.int64)
        slot32 = tl.load(slot_ptr + r_raw_offs, mask=r_valid, other=-1).to(tl.int64)
        ok_row = r_valid & (src32 >= 0) & (src32 < S64) & (slot32 >= 0) & (slot32 < K64)
        g_idx = tl.where(ok_row, src32 * K64 + slot32, 0)
        gr = tl.where(ok_row, tl.load(gate_ptr + g_idx, mask=ok_row, other=0.0).to(tl.float32), 0.0)
        gr0 = gr == 0.0

        if EMIT_COL_MXFP8:
            e_start_pad = tl.load(starts_pad_ptr + e).to(tl.int64)
            e_cnt_pad = tl.load(counts_pad_ptr + e).to(tl.int64)
            k_tiles_e = e_cnt_pad // 128
            local_tk = tl.load(tile_local_t_ptr + t).to(tl.int64)
            base_aw_bytes = (e_start_pad // 128) * nf64 * 512
            base_dh_bytes = (e_start_pad // 128) * n2f64 * 512

        dgate_acc = tl.zeros((32,), dtype=tl.float32)
        row_swiz_base = r_local * 16 + r_sub * 4

        num_kb = num_f_tiles * 4
        for kb_all in range(0, num_kb):
            kb_all64 = tl.full((), 0, tl.int64) + kb_all
            tf64 = kb_all64 // 4
            kb = kb_all64 % 4
            f_offs = kb_all64 * 32 + c32
            hp = h_ptr + r_pad_offs[:, None] * stride_h + f_offs[None, :]
            g = tl.load(hp, mask=ok_row[:, None], other=0.0).to(tl.float32)
            u = tl.load(hp + F64, mask=ok_row[:, None], other=0.0).to(tl.float32)
            dau = tl.load(dau_ptr + r_pad_offs[:, None] * stride_dau + f_offs[None, :], mask=ok_row[:, None], other=0.0).to(tl.float32)

            s = tl.sigmoid(g)
            silu = g * s
            a_rnd = (silu * u).to(tl.bfloat16).to(tl.float32)
            dgate_acc += tl.sum(tl.where(ok_row[:, None] & (a_rnd != 0.0) & (dau != 0.0), dau * a_rnd, 0.0), axis=1)

            # Aw = gate * a_rnd (zero on padding & gate==0)
            aw = tl.where((~ok_row[:, None]) | gr0[:, None] | (a_rnd == 0.0), 0.0, a_rnd * gr[:, None])
            if EMIT_BF16_DW:
                tl.store(aw_bf16_ptr + r_pad_offs[:, None] * F64 + f_offs[None, :], aw.to(tl.bfloat16))
            if EMIT_COL_MXFP8:
                am_c = tl.max(tl.abs(aw), axis=0)
                ci = tl.cast(am_c / 448.0, tl.int32, bitcast=True)
                sc_u8 = tl.minimum(((ci >> 23) & 0xFF) + tl.where((ci & 0x7FFFFF) != 0, 1, 0), 254).to(tl.uint8)
                sc_f = tl.cast(tl.maximum(sc_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
                qc = tl.trans(tl.clamp(aw / sc_f[None, :], -448.0, 448.0).to(tl.float8e4nv))
                tl.store(aw_col_t_q_ptr + f_offs[:, None] * Rp64 + r_pad_offs[None, :], qc)
                tl.store(s_aw_col_u8_ptr + base_aw_bytes + (tf64 * k_tiles_e + local_tk) * 512 + c32 * 16 + kb * 4 + r_sub, sc_u8)

            da = tl.where((~ok_row[:, None]) | gr0[:, None], 0.0, dau * gr[:, None])

            # Quantize dg (kb inside tile tf64) row-axis + optional col-axis
            fg = u * (s * (1.0 + g * (1.0 - s)))
            dg = tl.where((da == 0.0) | (fg == 0.0), 0.0, da * fg)
            if EMIT_BF16_DW:
                tl.store(dh_bf16_ptr + r_pad_offs[:, None] * two_F64 + f_offs[None, :], dg.to(tl.bfloat16))
            dg_am = tl.max(tl.abs(dg), axis=1)
            ri = tl.cast(dg_am / 448.0, tl.int32, bitcast=True)
            sr_u8 = tl.minimum(((ri >> 23) & 0xFF) + tl.where((ri & 0x7FFFFF) != 0, 1, 0), 254).to(tl.uint8)
            sr_f = tl.cast(tl.maximum(sr_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_dg = tl.clamp(dg / sr_f[:, None], -448.0, 448.0).to(tl.float8e4nv)
            tl.store(dh_row_q_ptr + r_pad_offs[:, None] * two_F64 + f_offs[None, :], q_dg)
            tl.store(s_dh_row_u8_ptr + (t * n2f64 + tf64) * 512 + row_swiz_base + kb, sr_u8)
            if EMIT_COL_MXFP8:
                am_c = tl.max(tl.abs(dg), axis=0)
                ci = tl.cast(am_c / 448.0, tl.int32, bitcast=True)
                sc_u8 = tl.minimum(((ci >> 23) & 0xFF) + tl.where((ci & 0x7FFFFF) != 0, 1, 0), 254).to(tl.uint8)
                sc_f = tl.cast(tl.maximum(sc_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
                qc = tl.trans(tl.clamp(dg / sc_f[None, :], -448.0, 448.0).to(tl.float8e4nv))
                tl.store(dh_col_t_q_ptr + f_offs[:, None] * Rp64 + r_pad_offs[None, :], qc)
                tl.store(s_dh_col_u8_ptr + base_dh_bytes + (tf64 * k_tiles_e + local_tk) * 512 + c32 * 16 + kb * 4 + r_sub, sc_u8)

            # Quantize du (kb inside tile tf64 + nf64) row-axis + optional col-axis
            du = tl.where((da == 0.0) | (silu == 0.0), 0.0, da * silu)
            tf_u = tf64 + nf64
            fu_offs = f_offs + F64
            if EMIT_BF16_DW:
                tl.store(dh_bf16_ptr + r_pad_offs[:, None] * two_F64 + fu_offs[None, :], du.to(tl.bfloat16))
            du_am = tl.max(tl.abs(du), axis=1)
            ri = tl.cast(du_am / 448.0, tl.int32, bitcast=True)
            sr_u8 = tl.minimum(((ri >> 23) & 0xFF) + tl.where((ri & 0x7FFFFF) != 0, 1, 0), 254).to(tl.uint8)
            sr_f = tl.cast(tl.maximum(sr_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_du = tl.clamp(du / sr_f[:, None], -448.0, 448.0).to(tl.float8e4nv)
            tl.store(dh_row_q_ptr + r_pad_offs[:, None] * two_F64 + fu_offs[None, :], q_du)
            tl.store(s_dh_row_u8_ptr + (t * n2f64 + tf_u) * 512 + row_swiz_base + kb, sr_u8)
            if EMIT_COL_MXFP8:
                am_c = tl.max(tl.abs(du), axis=0)
                ci = tl.cast(am_c / 448.0, tl.int32, bitcast=True)
                sc_u8 = tl.minimum(((ci >> 23) & 0xFF) + tl.where((ci & 0x7FFFFF) != 0, 1, 0), 254).to(tl.uint8)
                sc_f = tl.cast(tl.maximum(sc_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
                qc = tl.trans(tl.clamp(du / sc_f[None, :], -448.0, 448.0).to(tl.float8e4nv))
                tl.store(dh_col_t_q_ptr + fu_offs[:, None] * Rp64 + r_pad_offs[None, :], qc)
                tl.store(s_dh_col_u8_ptr + base_dh_bytes + (tf_u * k_tiles_e + local_tk) * 512 + c32 * 16 + kb * 4 + r_sub, sc_u8)

        tl.store(dgate_out_ptr + g_idx, dgate_acc, mask=ok_row)

    @triton.jit
    def _act_bwd_direct_bf16_padded_kernel(
        h_ptr,              # [R_pad_alloc, 2F] bf16
        dau_ptr,            # [R_pad_alloc, F] bf16
        src_ptr,            # [R_raw] int32
        slot_ptr,           # [R_raw] int32
        gate_ptr,           # [S * K_slots] fp32
        tile_e_ptr,         # [P_max] int32
        tile_r_raw_ptr,     # [P_max] int32
        tile_valid_ptr,     # [P_max] int32
        dh_bf16_ptr,        # [R_pad_alloc, 2F] bf16
        aw_bf16_ptr,        # [R_pad_alloc, F] bf16
        dgate_out_ptr,      # [S * K_slots] fp32
        dh_amax_i32_ptr,    # [E] int32 (unused if not TRACK_AMAX)
        aw_amax_i32_ptr,    # [E] int32 (unused if not TRACK_AMAX)
        S, Fdim, K_slots,
        stride_h, stride_dau,
        BLOCK_F: tl.constexpr,
        TRACK_AMAX: tl.constexpr,
    ):
        """Padded 1-launch `act_bwd_direct` writing BF16 `dH_pad`/`Aw_pad` + optional per-expert `amax[e]`."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        t = pid_r32 // 4
        r_sub = pid_r32 % 4
        e = tl.load(tile_e_ptr + t).to(tl.int64)
        if e < 0:
            return

        S64 = tl.full((), 0, tl.int64) + S
        F64 = tl.full((), 0, tl.int64) + Fdim
        two_F64 = F64 * 2
        K64 = tl.full((), 0, tl.int64) + K_slots
        r_raw0 = tl.load(tile_r_raw_ptr + t).to(tl.int64)
        valid_cnt = tl.load(tile_valid_ptr + t).to(tl.int64)
        r_local = tl.arange(0, 32).to(tl.int64)
        r_in_tile = r_sub * 32 + r_local
        r_pad_offs = pid_r32 * 32 + r_local
        r_valid = r_in_tile < valid_cnt
        r_raw_offs = r_raw0 + r_in_tile

        src32 = tl.load(src_ptr + r_raw_offs, mask=r_valid, other=-1).to(tl.int64)
        slot32 = tl.load(slot_ptr + r_raw_offs, mask=r_valid, other=-1).to(tl.int64)
        ok_row = r_valid & (src32 >= 0) & (src32 < S64) & (slot32 >= 0) & (slot32 < K64)
        g_idx = tl.where(ok_row, src32 * K64 + slot32, 0)
        gr = tl.where(ok_row, tl.load(gate_ptr + g_idx, mask=ok_row, other=0.0).to(tl.float32), 0.0)
        gr0 = gr == 0.0

        dgate_acc = tl.zeros((32,), dtype=tl.float32)
        dh_max = tl.full((), 0.0, dtype=tl.float32)
        aw_max = tl.full((), 0.0, dtype=tl.float32)

        for f0 in range(0, Fdim, BLOCK_F):
            cols = (tl.full((), 0, tl.int64) + f0) + tl.arange(0, BLOCK_F).to(tl.int64)
            cm = cols < F64
            m_ok = ok_row[:, None] & cm[None, :]
            hp = h_ptr + r_pad_offs[:, None] * stride_h + cols[None, :]
            g = tl.load(hp, mask=m_ok, other=0.0).to(tl.float32)
            u = tl.load(hp + F64, mask=m_ok, other=0.0).to(tl.float32)
            dau = tl.load(dau_ptr + r_pad_offs[:, None] * stride_dau + cols[None, :], mask=m_ok, other=0.0).to(tl.float32)
            s = tl.sigmoid(g)
            silu = g * s
            a = silu * u
            a_rnd = a.to(tl.bfloat16).to(tl.float32)
            dgate_acc += tl.sum(tl.where(m_ok & (a_rnd != 0.0) & (dau != 0.0), dau * a_rnd, 0.0), axis=1)
            da = tl.where((~m_ok) | gr0[:, None], 0.0, dau * gr[:, None])
            fg = u * (s * (1.0 + g * (1.0 - s)))
            dg = tl.where((da == 0.0) | (fg == 0.0), 0.0, da * fg)
            du = tl.where((da == 0.0) | (silu == 0.0), 0.0, da * silu)
            aw = tl.where((~m_ok) | gr0[:, None] | (a_rnd == 0.0), 0.0, a_rnd * gr[:, None])
            tl.store(dh_bf16_ptr + r_pad_offs[:, None] * two_F64 + cols[None, :], dg.to(tl.bfloat16), mask=cm[None, :])
            tl.store(dh_bf16_ptr + r_pad_offs[:, None] * two_F64 + (cols + F64)[None, :], du.to(tl.bfloat16), mask=cm[None, :])
            tl.store(aw_bf16_ptr + r_pad_offs[:, None] * F64 + cols[None, :], aw.to(tl.bfloat16), mask=cm[None, :])
            if TRACK_AMAX:
                dh_max = tl.maximum(dh_max, tl.maximum(tl.max(tl.abs(dg)), tl.max(tl.abs(du))))
                aw_max = tl.maximum(aw_max, tl.max(tl.abs(aw)))

        tl.store(dgate_out_ptr + g_idx, dgate_acc, mask=ok_row)
        if TRACK_AMAX:
            safe_dh = tl.where(dh_max == dh_max, tl.minimum(dh_max, 3.4e38), 0.0)
            safe_aw = tl.where(aw_max == aw_max, tl.minimum(aw_max, 3.4e38), 0.0)
            tl.atomic_max(dh_amax_i32_ptr + e, tl.cast(safe_dh, tl.int32, bitcast=True))
            tl.atomic_max(aw_amax_i32_ptr + e, tl.cast(safe_aw, tl.int32, bitcast=True))

    # -------------------------------------------------------------------------
    # NVFP4 (`[BlockWise1x16, TensorWise]`, `_e4m3_ceil`, `SWIZZLE_32_4_4`)
    # -------------------------------------------------------------------------

    @triton.jit
    def _e4m3_ceil_triton(t):
        """Bit-exact upward E4M3 ceiling of non-negative FP32 `t` in `[0, 448]` -> `float8e4nv`."""
        sb_rn = t.to(tl.float8e4nv)
        sb_u8 = tl.cast(sb_rn, tl.uint8, bitcast=True)
        up = (sb_rn.to(tl.float32) < t) & (sb_u8 < 0x7E)
        return tl.cast(tl.where(up, sb_u8 + 1, sb_u8).to(tl.uint8), tl.float8e4nv, bitcast=True)

    @triton.jit
    def _pack64x4_e4m3_to_u32(s_blk_fp8):
        """Pack `[64, 4]` `float8e4nv` scales -> `[64]` `uint32` for coalesced `SWIZZLE_32_4_4` store."""
        su = tl.cast(s_blk_fp8, tl.uint8, bitcast=True).to(tl.uint32)
        ev, od = tl.split(tl.reshape(su, (64, 2, 2)))
        b0, b2 = tl.split(ev)
        b1, b3 = tl.split(od)
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)

    @triton.jit
    def _quant_e2m1_pack64x64_u16(
        u, sr_seed_u32, offs_u32, USE_SR: tl.constexpr, USE_PTX: tl.constexpr
    ):
        """Quantize `[64, 64]` FP32 `u` -> E2M1x2 packed `[64, 16]` `uint16` (Blackwell PTX or portable)."""
        if USE_PTX:
            ev, od = tl.split(tl.reshape(u, (64, 32, 2)))
            a0, a2 = tl.split(tl.reshape(ev, (64, 16, 2)))
            a1, a3 = tl.split(tl.reshape(od, (64, 16, 2)))
            if USE_SR:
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
            else:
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
        if USE_SR:
            ac = tl.minimum(a, 6.0)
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
        else:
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
    def _swiglu_expert_amax_kernel(
        h_ptr,          # [R_pad_alloc, 2F] bf16
        tile_e_ptr,     # [P_max] int32
        tile_valid_ptr, # [P_max] int32
        amax_i32_ptr,   # [E] int32 zero-initialized
        Fdim,
        stride_h,
        BLOCK_F: tl.constexpr,
    ):
        """Fast per-expert `amax(SwiGLU(H_pad))` for exact per-expert NVFP4 `s_global[e]`."""
        pid_r32 = tl.program_id(0).to(tl.int64)
        t = pid_r32 // 4
        r_sub = pid_r32 % 4
        e = tl.load(tile_e_ptr + t).to(tl.int64)
        if e < 0:
            return
        F64 = tl.full((), 0, tl.int64) + Fdim
        valid_cnt = tl.load(tile_valid_ptr + t).to(tl.int64)
        r_local = tl.arange(0, 32).to(tl.int64)
        r_valid = (r_sub * 32 + r_local) < valid_cnt
        r_pad_offs = pid_r32 * 32 + r_local
        loc_max = tl.full((), 0.0, dtype=tl.float32)
        for f0 in range(0, Fdim, BLOCK_F):
            cols = (tl.full((), 0, tl.int64) + f0) + tl.arange(0, BLOCK_F).to(tl.int64)
            m = r_valid[:, None] & (cols[None, :] < F64)
            hp = h_ptr + r_pad_offs[:, None] * stride_h + cols[None, :]
            g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
            u = tl.load(hp + F64, mask=m, other=0.0).to(tl.float32)
            a = tl.where(m, g * tl.sigmoid(g) * u, 0.0)
            loc_max = tl.maximum(loc_max, tl.max(tl.abs(a)))
        safe_max = tl.where(loc_max == loc_max, tl.minimum(loc_max, 3.4e38), 0.0)
        tl.atomic_max(amax_i32_ptr + e, tl.cast(safe_max, tl.int32, bitcast=True))

    @triton.jit
    def _nvfp4_quant_weights_3d_kernel(
        w_ptr,          # [E, N, K] bf16/fp32 contiguous (N % 16 == 0, K % 16 == 0)
        s_glob_ptr,     # [E] fp32 per-expert global scale
        q_row_u16_ptr,  # [E, N, K // 4] uint16 (== [E, N, K // 2] fp4x2)
        s_row_u32_ptr,  # [E, num_n128 * num_k64 * 128] uint32
        q_col_u16_ptr,  # [E, K, N // 4] uint16 (== [E, K, N // 2] fp4x2)
        s_col_u32_ptr,  # [E, num_k128 * num_n64 * 128] uint32
        N, K,
        num_n128, num_k64, num_k128, num_n64,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        USE_PTX: tl.constexpr,
        ROUND_FP32: tl.constexpr,
    ):
        """1-load batched `64x64` 3D expert weight NVFP4 quantizer (`0/0 B` spills, coalesced `uint32` scales)."""
        pid_n64 = tl.program_id(0).to(tl.int64)
        pid_k64 = tl.program_id(1).to(tl.int64)
        e = tl.program_id(2).to(tl.int64)

        N64 = tl.full((), 0, tl.int64) + N
        K64 = tl.full((), 0, tl.int64) + K
        nn128 = tl.full((), 0, tl.int64) + num_n128
        nk64 = tl.full((), 0, tl.int64) + num_k64
        nk128 = tl.full((), 0, tl.int64) + num_k128
        nn64 = tl.full((), 0, tl.int64) + num_n64

        n_idx = tl.arange(0, 64).to(tl.int64)
        k_idx = tl.arange(0, 64).to(tl.int64)
        n_offs = pid_n64 * 64 + n_idx
        k_offs = pid_k64 * 64 + k_idx
        nm = n_offs < N64
        km = k_offs < K64
        m_in = nm[:, None] & km[None, :]

        w_base = e * (N64 * K64)
        w_raw = tl.load(w_ptr + w_base + n_offs[:, None] * K64 + k_offs[None, :], mask=m_in, other=0.0)
        w_f32 = (w_raw.to(tl.bfloat16) if (ROUND_FP32 and w_raw.dtype == tl.float32) else w_raw).to(tl.float32)
        s_glob = tl.maximum(tl.load(s_glob_ptr + e).to(tl.float32), 1e-12)
        dummy_offs = tl.zeros((64, 16), dtype=tl.uint32)

        if NEED_ROW and (pid_k64 < nk64):
            w_3d = tl.reshape(w_f32, (64, 4, 16))
            am = tl.max(tl.abs(w_3d), axis=2)
            sb_fp8 = _e4m3_ceil_triton(tl.clamp(tl.div_rn(am, 6.0 * s_glob), 0.0, 448.0))
            s_eff = sb_fp8.to(tl.float32) * s_glob
            inv_eff = tl.where(s_eff > 0.0, tl.div_rn(1.0, s_eff), 0.0)
            u = tl.reshape(w_3d * inv_eff[:, :, None], (64, 64))
            q_u16 = _quant_e2m1_pack64x64_u16(u, tl.full((), 0, tl.uint32), dummy_offs, False, USE_PTX)
            c16 = pid_k64 * 16 + tl.arange(0, 16).to(tl.int64)
            K_u16 = K64 // 4
            tl.store(
                q_row_u16_ptr + e * (N64 * K_u16) + n_offs[:, None] * K_u16 + c16[None, :],
                q_u16,
                mask=nm[:, None] & (c16[None, :] < K_u16),
            )
            packed_u32 = _pack64x4_e4m3_to_u32(sb_fp8)
            tn128 = pid_n64 // 2
            n_half = pid_n64 % 2
            n32 = n_idx % 32
            n_sub = n_half * 2 + (n_idx // 32)
            tl.store(
                s_row_u32_ptr + e * (nn128 * nk64 * 128) + (tn128 * nk64 + pid_k64) * 128 + n32 * 4 + n_sub,
                packed_u32,
            )

        if NEED_COL and (pid_n64 < nn64):
            wt_f32 = tl.trans(w_f32)  # [64, 64]
            wt_3d = tl.reshape(wt_f32, (64, 4, 16))
            am = tl.max(tl.abs(wt_3d), axis=2)
            sb_fp8 = _e4m3_ceil_triton(tl.clamp(tl.div_rn(am, 6.0 * s_glob), 0.0, 448.0))
            s_eff = sb_fp8.to(tl.float32) * s_glob
            inv_eff = tl.where(s_eff > 0.0, tl.div_rn(1.0, s_eff), 0.0)
            u = tl.reshape(wt_3d * inv_eff[:, :, None], (64, 64))
            q_u16 = _quant_e2m1_pack64x64_u16(u, tl.full((), 0, tl.uint32), dummy_offs, False, USE_PTX)
            n16 = pid_n64 * 16 + tl.arange(0, 16).to(tl.int64)
            N_u16 = N64 // 4
            tl.store(
                q_col_u16_ptr + e * (K64 * N_u16) + k_offs[:, None] * N_u16 + n16[None, :],
                q_u16,
                mask=km[:, None] & (n16[None, :] < N_u16),
            )
            packed_u32 = _pack64x4_e4m3_to_u32(sb_fp8)
            tk128 = pid_k64 // 2
            k_half = pid_k64 % 2
            k32 = k_idx % 32
            k_sub = k_half * 2 + (k_idx // 32)
            tl.store(
                s_col_u32_ptr + e * (nk128 * nn64 * 128) + (tk128 * nn64 + pid_n64) * 128 + k32 * 4 + k_sub,
                packed_u32,
            )

    @triton.jit(do_not_specialize=("sr_seed",))
    def _gather_nvfp4_padded_kernel(
        x_ptr,              # [S, C] bf16/fp32 (C % 16 == 0)
        src_ptr,            # [R_raw] int32
        slot_ptr,           # [R_raw] int32 (unused if not MASK_ZERO_GATE_COL)
        gate_ptr,           # [S * K_slots] fp32
        s_glob_ptr,         # [E] fp32 per-expert global scale
        tile_e_ptr,         # [P_max] int32
        tile_r_raw_ptr,     # [P_max] int32
        tile_valid_ptr,     # [P_max] int32
        tile_local_t_ptr,   # [P_max] int32
        starts_pad_ptr,     # [E] int32
        counts_pad_ptr,     # [E] int32
        q_row_u16_ptr,      # [R_pad_alloc, C // 4] uint16
        s_row_u32_ptr,      # [P_max * num_c64 * 128] uint32
        q_col_u16_ptr,      # [C, R_pad_alloc // 4] uint16
        s_col_u32_ptr,      # [num_c128 * (P_max * 2) * 128] uint32 (expert-major!)
        S, C, R_pad_alloc, K_slots,
        num_c64, num_c128,
        stride_x,
        sr_seed,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        MASK_ZERO_GATE_COL: tl.constexpr,
        USE_SR_ROW: tl.constexpr,
        USE_SR_COL: tl.constexpr,
        USE_PTX: tl.constexpr,
        GATHER_MODE: tl.constexpr,  # True=gather via src, False=direct padded [R_pad_alloc, C]
    ):
        """`64x64` Dual-Axis padded NVFP4 quantizer (fused gather OR direct padded input, `0/0 B` spills)."""
        pid_r64 = tl.program_id(0).to(tl.int64)
        tc64 = tl.program_id(1).to(tl.int64)
        t = pid_r64 // 2
        r_half = pid_r64 % 2

        e = tl.load(tile_e_ptr + t).to(tl.int64)
        if e < 0:
            return

        S64 = tl.full((), 0, tl.int64) + S
        C64 = tl.full((), 0, tl.int64) + C
        Rp64 = tl.full((), 0, tl.int64) + R_pad_alloc
        K64 = tl.full((), 0, tl.int64) + K_slots
        nc64 = tl.full((), 0, tl.int64) + num_c64
        nc128 = tl.full((), 0, tl.int64) + num_c128

        valid_cnt = tl.load(tile_valid_ptr + t).to(tl.int64)
        r_idx = tl.arange(0, 64).to(tl.int64)
        c_idx = tl.arange(0, 64).to(tl.int64)
        r_in_tile = r_half * 64 + r_idx
        r_pad_offs = pid_r64 * 64 + r_idx
        c_offs = tc64 * 64 + c_idx
        cm = c_offs < C64
        r_valid = r_in_tile < valid_cnt

        if GATHER_MODE:
            r_raw0 = tl.load(tile_r_raw_ptr + t).to(tl.int64)
            r_raw_offs = r_raw0 + r_in_tile
            src32 = tl.load(src_ptr + r_raw_offs, mask=r_valid, other=-1).to(tl.int64)
            ok_row = r_valid & (src32 >= 0) & (src32 < S64)
            src_safe = tl.where(ok_row, src32, 0)
            x_f32 = tl.load(
                x_ptr + src_safe[:, None] * stride_x + c_offs[None, :],
                mask=ok_row[:, None] & cm[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            ok_row = r_valid
            x_f32 = tl.load(
                x_ptr + r_pad_offs[:, None] * stride_x + c_offs[None, :],
                mask=ok_row[:, None] & cm[None, :],
                other=0.0,
            ).to(tl.float32)

        s_glob = tl.maximum(tl.load(s_glob_ptr + e).to(tl.float32), 1e-12)
        seed_u32 = sr_seed.to(tl.uint32)

        if NEED_ROW and (tc64 < nc64):
            x_3d = tl.reshape(x_f32, (64, 4, 16))
            am = tl.max(tl.abs(x_3d), axis=2)
            sb_fp8 = _e4m3_ceil_triton(tl.clamp(tl.div_rn(am, 6.0 * s_glob), 0.0, 448.0))
            s_eff = sb_fp8.to(tl.float32) * s_glob
            inv_eff = tl.where(s_eff > 0.0, tl.div_rn(1.0, s_eff), 0.0)
            u = tl.reshape(x_3d * inv_eff[:, :, None], (64, 64))
            c16 = tc64 * 16 + tl.arange(0, 16).to(tl.int64)
            C_u16 = C64 // 4
            offs_u32 = (r_pad_offs[:, None] * C_u16 + c16[None, :]).to(tl.uint32)
            q_u16 = _quant_e2m1_pack64x64_u16(u, seed_u32, offs_u32, USE_SR_ROW, USE_PTX)
            tl.store(
                q_row_u16_ptr + r_pad_offs[:, None] * C_u16 + c16[None, :],
                q_u16,
                mask=(c16[None, :] < C_u16),
            )
            packed_u32 = _pack64x4_e4m3_to_u32(sb_fp8)
            r32 = r_idx % 32
            r_sub = r_half * 2 + (r_idx // 32)
            tl.store(s_row_u32_ptr + (t * nc64 + tc64) * 128 + r32 * 4 + r_sub, packed_u32)

        if NEED_COL:
            if GATHER_MODE and MASK_ZERO_GATE_COL:
                slot32 = tl.load(slot_ptr + r_raw_offs, mask=ok_row, other=-1).to(tl.int64)
                ok_g = ok_row & (slot32 >= 0) & (slot32 < K64)
                g_idx = tl.where(ok_g, src_safe * K64 + slot32, 0)
                gr = tl.where(ok_g, tl.load(gate_ptr + g_idx, mask=ok_g, other=0.0).to(tl.float32), 0.0)
                x_col_f32 = tl.where(gr[:, None] == 0.0, 0.0, x_f32)
            else:
                x_col_f32 = x_f32
            xt_f32 = tl.trans(x_col_f32)  # [64, 64]
            xt_3d = tl.reshape(xt_f32, (64, 4, 16))
            am = tl.max(tl.abs(xt_3d), axis=2)
            sb_fp8 = _e4m3_ceil_triton(tl.clamp(tl.div_rn(am, 6.0 * s_glob), 0.0, 448.0))
            s_eff = sb_fp8.to(tl.float32) * s_glob
            inv_eff = tl.where(s_eff > 0.0, tl.div_rn(1.0, s_eff), 0.0)
            u = tl.reshape(xt_3d * inv_eff[:, :, None], (64, 64))
            r16 = pid_r64 * 16 + tl.arange(0, 16).to(tl.int64)
            Rp_u16 = Rp64 // 4
            offs_c_u32 = (c_offs[:, None] * Rp_u16 + r16[None, :]).to(tl.uint32)
            q_u16 = _quant_e2m1_pack64x64_u16(u, seed_u32 ^ tl.full((), 0x5A5A5A5A, tl.uint32), offs_c_u32, USE_SR_COL, USE_PTX)
            tl.store(
                q_col_u16_ptr + c_offs[:, None] * Rp_u16 + r16[None, :],
                q_u16,
                mask=cm[:, None],
            )
            packed_u32 = _pack64x4_e4m3_to_u32(sb_fp8)
            e_start_pad = tl.load(starts_pad_ptr + e).to(tl.int64)
            e_cnt_pad = tl.load(counts_pad_ptr + e).to(tl.int64)
            k_tiles64_e = e_cnt_pad // 64
            local_t128 = tl.load(tile_local_t_ptr + t).to(tl.int64)
            local_tk64 = local_t128 * 2 + r_half
            base_e_u32 = (e_start_pad // 64) * nc128 * 128
            tc128 = tc64 // 2
            c_half = tc64 % 2
            c32 = c_idx % 32
            c_sub = c_half * 2 + (c_idx // 32)
            tl.store(
                s_col_u32_ptr + base_e_u32 + (tc128 * k_tiles64_e + local_tk64) * 128 + c32 * 4 + c_sub,
                packed_u32,
            )

    @triton.jit
    def _swiglu_nvfp4_padded_kernel(
        h_ptr,          # [R_pad_alloc, 2F] bf16 (F % 16 == 0)
        s_glob_ptr,     # [E] fp32 per-expert global scale
        tile_e_ptr,     # [P_max] int32
        tile_valid_ptr, # [P_max] int32
        a_q_u16_ptr,    # [R_pad_alloc, F // 4] uint16
        s_a_u32_ptr,    # [P_max * num_f64 * 128] uint32
        Fdim,
        num_f64,
        stride_h,
        USE_PTX: tl.constexpr,
    ):
        """Fused SwiGLU + `64x64` NVFP4 `SWIZZLE_32_4_4` quant (eliminates `A_bf16` HBM allocation!)."""
        pid_r64 = tl.program_id(0).to(tl.int64)
        tf64 = tl.program_id(1).to(tl.int64)
        t = pid_r64 // 2
        r_half = pid_r64 % 2
        e = tl.load(tile_e_ptr + t).to(tl.int64)
        if e < 0:
            return

        F64 = tl.full((), 0, tl.int64) + Fdim
        nf64 = tl.full((), 0, tl.int64) + num_f64
        valid_cnt = tl.load(tile_valid_ptr + t).to(tl.int64)
        r_idx = tl.arange(0, 64).to(tl.int64)
        f_idx = tl.arange(0, 64).to(tl.int64)
        r_valid = (r_half * 64 + r_idx) < valid_cnt
        r_pad_offs = pid_r64 * 64 + r_idx
        f_offs = tf64 * 64 + f_idx
        fm = f_offs < F64
        m = r_valid[:, None] & fm[None, :]

        hp = h_ptr + r_pad_offs[:, None] * stride_h + f_offs[None, :]
        g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
        u = tl.load(hp + F64, mask=m, other=0.0).to(tl.float32)
        a = tl.where(m, g * tl.sigmoid(g) * u, 0.0)

        s_glob = tl.maximum(tl.load(s_glob_ptr + e).to(tl.float32), 1e-12)
        a_3d = tl.reshape(a, (64, 4, 16))
        am = tl.max(tl.abs(a_3d), axis=2)
        sb_fp8 = _e4m3_ceil_triton(tl.clamp(am / (6.0 * s_glob), 0.0, 448.0))
        s_eff = sb_fp8.to(tl.float32) * s_glob
        inv_eff = tl.where(s_eff > 0.0, 1.0 / s_eff, 0.0)
        u_q = tl.reshape(a_3d * inv_eff[:, :, None], (64, 64))
        dummy = tl.zeros((64, 16), dtype=tl.uint32)
        q_u16 = _quant_e2m1_pack64x64_u16(u_q, tl.full((), 0, tl.uint32), dummy, False, USE_PTX)
        f16 = tf64 * 16 + tl.arange(0, 16).to(tl.int64)
        F_u16 = F64 // 4
        tl.store(a_q_u16_ptr + r_pad_offs[:, None] * F_u16 + f16[None, :], q_u16, mask=(f16[None, :] < F_u16))
        packed_u32 = _pack64x4_e4m3_to_u32(sb_fp8)
        r32 = r_idx % 32
        r_sub = r_half * 2 + (r_idx // 32)
        tl.store(s_a_u32_ptr + (t * nf64 + tf64) * 128 + r32 * 4 + r_sub, packed_u32)

    # -------------------------------------------------------------------------
    # RowWise FP8 Quantizers + Native `sm_103` Triton `tcgen05` FP8 Grouped GEMM
    # -------------------------------------------------------------------------

    @triton.jit
    def _gather_rowwise_fp8_kernel(
        x_ptr,          # [S, C] bf16/fp32
        src_ptr,        # [R] int32
        slot_ptr,       # [R] int32 (unused if not MASK_ZERO_GATE)
        gate_ptr,       # [S * K_slots] fp32
        q_ptr,          # [R, C] fp8
        scale_ptr,      # [R] fp32
        S, R, C, K_slots,
        stride_x,
        MASK_ZERO_GATE: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass fused gather + RowWise E4M3 FP8 quantizer (eliminates BF16 `Xs` / `dOg` HBM write!)."""
        pid = tl.program_id(0).to(tl.int64)
        R64 = tl.full((), 0, tl.int64) + R
        S64 = tl.full((), 0, tl.int64) + S
        C64 = tl.full((), 0, tl.int64) + C
        K64 = tl.full((), 0, tl.int64) + K_slots
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        cols = tl.arange(0, BLOCK_C).to(tl.int64)
        rm = rows < R64
        cm = cols < C64
        src32 = tl.load(src_ptr + rows, mask=rm, other=-1).to(tl.int64)
        ok = rm & (src32 >= 0) & (src32 < S64)
        src_safe = tl.where(ok, src32, 0)
        x = tl.load(x_ptr + src_safe[:, None] * stride_x + cols[None, :], mask=ok[:, None] & cm[None, :], other=0.0).to(tl.float32)
        if MASK_ZERO_GATE:
            slot32 = tl.load(slot_ptr + rows, mask=ok, other=-1).to(tl.int64)
            ok_g = ok & (slot32 >= 0) & (slot32 < K64)
            gr = tl.where(ok_g, tl.load(gate_ptr + tl.where(ok_g, src_safe * K64 + slot32, 0), mask=ok_g, other=0.0).to(tl.float32), 0.0)
            x = tl.where(gr[:, None] == 0.0, 0.0, x)
        amax = tl.max(tl.abs(x), axis=1)
        sc = tl.maximum(amax / 448.0, 1e-12)
        q = tl.clamp(x / sc[:, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(scale_ptr + rows, sc, mask=rm)
        tl.store(q_ptr + rows[:, None] * C64 + cols[None, :], q, mask=rm[:, None] & cm[None, :])

    @triton.jit
    def _swiglu_rowwise_fp8_kernel(
        h_ptr,          # [R, 2F] bf16
        a_q_ptr,        # [R, F] fp8
        s_a_ptr,        # [R] fp32
        R, Fdim,
        stride_h,
        BLOCK_R: tl.constexpr,
        BLOCK_F: tl.constexpr,  # next_pow2(Fdim)
    ):
        """1-pass fused SwiGLU + RowWise E4M3 FP8 quantizer (eliminates BF16 `A` HBM write!)."""
        pid = tl.program_id(0).to(tl.int64)
        R64 = tl.full((), 0, tl.int64) + R
        F64 = tl.full((), 0, tl.int64) + Fdim
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        cols = tl.arange(0, BLOCK_F).to(tl.int64)
        rm = rows < R64
        cm = cols < F64
        m = rm[:, None] & cm[None, :]
        hp = h_ptr + rows[:, None] * stride_h + cols[None, :]
        g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
        u = tl.load(hp + F64, mask=m, other=0.0).to(tl.float32)
        a = tl.where(m, g * tl.sigmoid(g) * u, 0.0)
        sc = tl.maximum(tl.max(tl.abs(a), axis=1) / 448.0, 1e-12)
        q = tl.clamp(a / sc[:, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(s_a_ptr + rows, sc, mask=rm)
        tl.store(a_q_ptr + rows[:, None] * F64 + cols[None, :], q, mask=m)

    @triton.jit
    def _act_bwd_direct_rowwise_fp8_kernel(
        h_ptr,          # [R, 2F] bf16
        dau_ptr,        # [R, F] bf16
        src_ptr,        # [R] int32
        slot_ptr,       # [R] int32
        gate_ptr,       # [S * K_slots] fp32
        dh_q_ptr,       # [R, 2F] fp8
        s_dh_ptr,       # [R] fp32
        dh_bf16_ptr,    # [R, 2F] bf16 (unused if not EMIT_BF16)
        aw_bf16_ptr,    # [R, F] bf16
        dgate_out_ptr,  # [S * K_slots] fp32
        S, R, Fdim, K_slots, nvalid_ptr, E,
        stride_h, stride_dau,
        EMIT_BF16_DH: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_F: tl.constexpr,  # next_pow2(Fdim)
    ):
        """1-launch fused `act_bwd_direct` + RowWise E4M3 FP8 quantizer for `dH`."""
        pid = tl.program_id(0).to(tl.int64)
        R64 = tl.full((), 0, tl.int64) + R
        S64 = tl.full((), 0, tl.int64) + S
        F64 = tl.full((), 0, tl.int64) + Fdim
        two_F64 = F64 * 2
        K64 = tl.full((), 0, tl.int64) + K_slots
        nvalid = tl.load(nvalid_ptr + (E - 1)).to(tl.int64) if E > 0 else tl.full((), 0, tl.int64)

        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        cols = tl.arange(0, BLOCK_F).to(tl.int64)
        rm = rows < R64
        cm = cols < F64
        active = rm & (rows < nvalid)
        src32 = tl.load(src_ptr + rows, mask=active, other=-1).to(tl.int64)
        slot32 = tl.load(slot_ptr + rows, mask=active, other=-1).to(tl.int64)
        ok = active & (src32 >= 0) & (src32 < S64) & (slot32 >= 0) & (slot32 < K64)
        g_idx = tl.where(ok, src32 * K64 + slot32, 0)
        gr = tl.where(ok, tl.load(gate_ptr + g_idx, mask=ok, other=0.0).to(tl.float32), 0.0)
        gr0 = gr == 0.0
        m = rm[:, None] & cm[None, :]
        m_ok = ok[:, None] & cm[None, :]

        hp = h_ptr + rows[:, None] * stride_h + cols[None, :]
        g = tl.load(hp, mask=m_ok, other=0.0).to(tl.float32)
        u = tl.load(hp + F64, mask=m_ok, other=0.0).to(tl.float32)
        dau = tl.load(dau_ptr + rows[:, None] * stride_dau + cols[None, :], mask=m_ok, other=0.0).to(tl.float32)

        s = tl.sigmoid(g)
        silu = g * s
        a = silu * u
        a_rnd = a.to(tl.bfloat16).to(tl.float32)
        dgate_acc = tl.sum(tl.where(m_ok & (a_rnd != 0.0) & (dau != 0.0), dau * a_rnd, 0.0), axis=1)
        tl.store(dgate_out_ptr + g_idx, dgate_acc, mask=ok)

        da = tl.where((~m_ok) | gr0[:, None], 0.0, dau * gr[:, None])
        fg = u * (s * (1.0 + g * (1.0 - s)))
        dg = tl.where((da == 0.0) | (fg == 0.0), 0.0, da * fg)
        du = tl.where((da == 0.0) | (silu == 0.0), 0.0, da * silu)
        aw = tl.where((~m_ok) | gr0[:, None] | (a_rnd == 0.0), 0.0, a_rnd * gr[:, None])
        tl.store(aw_bf16_ptr + rows[:, None] * F64 + cols[None, :], aw.to(tl.bfloat16), mask=m)

        if EMIT_BF16_DH:
            tl.store(dh_bf16_ptr + rows[:, None] * two_F64 + cols[None, :], dg.to(tl.bfloat16), mask=m)
            tl.store(dh_bf16_ptr + rows[:, None] * two_F64 + (cols + F64)[None, :], du.to(tl.bfloat16), mask=m)

        row_am = tl.maximum(tl.max(tl.abs(dg), axis=1), tl.max(tl.abs(du), axis=1))
        sc = tl.maximum(row_am / 448.0, 1e-12)
        tl.store(s_dh_ptr + rows, sc, mask=rm)
        q_dg = tl.clamp(dg / sc[:, None], -448.0, 448.0).to(tl.float8e4nv)
        q_du = tl.clamp(du / sc[:, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(dh_q_ptr + rows[:, None] * two_F64 + cols[None, :], q_dg, mask=m)
        tl.store(dh_q_ptr + rows[:, None] * two_F64 + (cols + F64)[None, :], q_du, mask=m)

    @triton.jit
    def _rowwise_fp8_quant_weights_3d_kernel(
        w_ptr,          # [E, N, K] bf16/fp32
        q_row_ptr,      # [E, N, K] fp8
        s_row_ptr,      # [E, N] fp32
        N, K,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,  # next_pow2(K)
    ):
        """Batched 3D expert weight RowWise E4M3 FP8 quantizer along last dim `K`."""
        pid_n = tl.program_id(0).to(tl.int64)
        e = tl.program_id(1).to(tl.int64)
        N64 = tl.full((), 0, tl.int64) + N
        K64 = tl.full((), 0, tl.int64) + K
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        cols = tl.arange(0, BLOCK_K).to(tl.int64)
        rm = rows < N64
        cm = cols < K64
        m = rm[:, None] & cm[None, :]
        w_base = e * (N64 * K64)
        w = tl.load(w_ptr + w_base + rows[:, None] * K64 + cols[None, :], mask=m, other=0.0).to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(w), axis=1) / 448.0, 1e-12)
        q = tl.clamp(w / sc[:, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(s_row_ptr + e * N64 + rows, sc, mask=rm)
        tl.store(q_row_ptr + w_base + rows[:, None] * K64 + cols[None, :], q, mask=m)

    @triton.jit
    def _per_expert_col_rowwise_fp8_kernel(
        x_ptr,          # [R, C] bf16
        starts_ptr,     # [E] int32
        counts_ptr,     # [E] int32
        qt_ptr,         # [C, R] fp8 contiguous
        s_col_ptr,      # [E, C] fp32 contiguous
        R, C,
        stride_x,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Per-expert columnwise RowWise E4M3 FP8 quantizer for `2D-2D` `dW` (`S[e, c] = max_{r in e} |X[r,c]|/448`)."""
        pid_c = tl.program_id(0).to(tl.int64)
        e = tl.program_id(1).to(tl.int64)
        R64 = tl.full((), 0, tl.int64) + R
        C64 = tl.full((), 0, tl.int64) + C
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64
        r0 = tl.load(starts_ptr + e).to(tl.int64)
        cnt = tl.load(counts_ptr + e).to(tl.int64)
        if cnt <= 0:
            tl.store(s_col_ptr + e * C64 + c_offs, tl.full((BLOCK_C,), 1e-12, dtype=tl.float32), mask=cm)
            return

        # Pass 1: column amax across expert e's rows
        col_am = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for off in range(0, cnt, BLOCK_R):
            r = r0 + off + tl.arange(0, BLOCK_R).to(tl.int64)
            rm = (off + tl.arange(0, BLOCK_R).to(tl.int64) < cnt) & (r < R64)
            x = tl.load(x_ptr + r[:, None] * stride_x + c_offs[None, :], mask=rm[:, None] & cm[None, :], other=0.0).to(tl.float32)
            col_am = tl.maximum(col_am, tl.max(tl.abs(x), axis=0))
        sc = tl.maximum(col_am / 448.0, 1e-12)
        tl.store(s_col_ptr + e * C64 + c_offs, sc, mask=cm)
        inv_sc = 1.0 / sc

        # Pass 2: quantize & transpose into qt [C, R]
        for off in range(0, cnt, BLOCK_R):
            r = r0 + off + tl.arange(0, BLOCK_R).to(tl.int64)
            rm = (off + tl.arange(0, BLOCK_R).to(tl.int64) < cnt) & (r < R64)
            x = tl.load(x_ptr + r[:, None] * stride_x + c_offs[None, :], mask=rm[:, None] & cm[None, :], other=0.0).to(tl.float32)
            q = tl.clamp(x * inv_sc[None, :], -448.0, 448.0).to(tl.float8e4nv)
            tl.store(qt_ptr + c_offs[:, None] * R64 + r[None, :], tl.trans(q), mask=cm[:, None] & rm[None, :])

    @triton.jit
    def _triton_rowwise_fp8_2d3d_kernel(
        a_ptr,          # [R, K] fp8 contiguous
        b_ptr,          # [E, N, K] fp8 contiguous (representing B^T of [E, K, N])
        sa_ptr,         # [R] fp32
        sb_ptr,         # [E, N] fp32
        out_ptr,        # [R, N] bf16
        tile_e_ptr,     # [P_max] int32
        tile_r0_ptr,    # [P_max] int32
        tile_valid_ptr, # [P_max] int32
        R, K, N,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Zero-spill native `sm_103` Triton `tcgen05` (`kind::f8f6f4`) RowWise FP8 `2D-3D` grouped GEMM."""
        n_tiles_n = tl.cdiv(N, BN)
        pid = tl.program_id(0).to(tl.int64)
        pid_m = pid // n_tiles_n
        pid_n = pid % n_tiles_n
        e = tl.load(tile_e_ptr + pid_m).to(tl.int64)
        if e < 0:
            return
        r0 = tl.load(tile_r0_ptr + pid_m).to(tl.int64)
        valid_cnt = tl.load(tile_valid_ptr + pid_m)
        R64 = tl.full((), 0, tl.int64) + R
        K64 = tl.full((), 0, tl.int64) + K
        N64 = tl.full((), 0, tl.int64) + N

        # Full int64 tile base pointers; within-tile offsets stay bounded by BM*K and BN*K << 2^31.
        a_tile_base = a_ptr + r0 * K64
        b_tile_base = b_ptr + e * (N64 * K64) + (pid_n * BN) * K64

        r_loc = tl.arange(0, BM)
        c_loc = tl.arange(0, BN)
        rm = (r_loc < valid_cnt) & ((r0 + r_loc.to(tl.int64)) < R64)
        cm = (pid_n * BN + c_loc.to(tl.int64)) < N64

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            kk = k0 + tl.arange(0, BK)
            km = kk < K
            a = tl.load(a_tile_base + r_loc[:, None] * K + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0)
            b = tl.load(b_tile_base + c_loc[None, :] * K + kk[:, None], mask=km[:, None] & cm[None, :], other=0.0)
            acc = tl.dot(a, b, acc)

        rows64 = r0 + r_loc.to(tl.int64)
        cols64 = pid_n * BN + c_loc.to(tl.int64)
        sa = tl.load(sa_ptr + rows64, mask=rm, other=0.0)
        sb = tl.load(sb_ptr + e * N64 + cols64, mask=cm, other=0.0)
        y = (acc * sa[:, None] * sb[None, :]).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + rows64[:, None] * N64 + cols64[None, :], y, mask=rm[:, None] & cm[None, :])

    @triton.jit
    def _triton_rowwise_fp8_2d2d_kernel(
        at_ptr,         # [M, R] fp8 contiguous
        bt_ptr,         # [N, R] fp8 contiguous
        sa_ptr,         # [E, M] fp32
        sb_ptr,         # [E, N] fp32
        starts_ptr,     # [E] int32
        counts_ptr,     # [E] int32
        out_ptr,        # [E, M, N] bf16
        M, N, R,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Zero-spill native `sm_103` Triton `tcgen05` (`kind::f8f6f4`) RowWise FP8 `2D-2D` `dW` GEMM."""
        n_tiles_m = tl.cdiv(M, BM)
        n_tiles_n = tl.cdiv(N, BN)
        pid = tl.program_id(0).to(tl.int64)
        e = tl.program_id(1).to(tl.int64)
        pm = pid // n_tiles_n
        pn = pid % n_tiles_n

        M64 = tl.full((), 0, tl.int64) + M
        N64 = tl.full((), 0, tl.int64) + N
        R64 = tl.full((), 0, tl.int64) + R
        m_offs = pm * BM + tl.arange(0, BM).to(tl.int64)
        n_offs = pn * BN + tl.arange(0, BN).to(tl.int64)
        mm = m_offs < M64
        nm = n_offs < N64

        r0 = tl.load(starts_ptr + e).to(tl.int64)
        cnt = tl.load(counts_ptr + e).to(tl.int64)
        out_base = e * (M64 * N64)
        if cnt <= 0:
            tl.store(
                out_ptr + out_base + m_offs[:, None] * N64 + n_offs[None, :],
                tl.zeros((BM, BN), dtype=out_ptr.dtype.element_ty),
                mask=mm[:, None] & nm[None, :],
            )
            return

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for off in range(0, cnt, BK):
            k_rel = off + tl.arange(0, BK).to(tl.int64)
            k_abs = r0 + k_rel
            km = (k_rel < cnt) & (k_abs < R64)
            a = tl.load(at_ptr + m_offs[:, None] * R64 + k_abs[None, :], mask=mm[:, None] & km[None, :], other=0.0)
            b = tl.load(bt_ptr + n_offs[None, :] * R64 + k_abs[:, None], mask=km[:, None] & nm[None, :], other=0.0)
            acc = tl.dot(a, b, acc)

        sa = tl.load(sa_ptr + e * M64 + m_offs, mask=mm, other=0.0)
        sb = tl.load(sb_ptr + e * N64 + n_offs, mask=nm, other=0.0)
        y = acc * sa[:, None] * sb[None, :]
        tl.store(out_ptr + out_base + m_offs[:, None] * N64 + n_offs[None, :], y.to(out_ptr.dtype.element_ty), mask=mm[:, None] & nm[None, :])


# =============================================================================
# 3. Hardware Capability Probe (`probe_scaled_grouped_mm_capabilities`)
# =============================================================================


def _probe_rowwise_isolated_subprocess(device_index: int) -> dict[str, Any]:
    """Run RowWise `F.scaled_grouped_mm` probe in a child process so a `sm_90a`-only cubin cannot poison CUDA ctx."""
    code = r"""
import json, torch, torch.nn.functional as F
res = {"2d3d_bf16": False, "2d2d_bf16": False, "error": None}
try:
    dev = torch.device("cuda", %d)
    torch.cuda.set_device(dev)
    E, M_e, K, N = 4, 128, 128, 128
    R = E * M_e
    offs = torch.arange(1, E + 1, device=dev, dtype=torch.int32) * M_e
    a = torch.randn(R, K, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    b = torch.randn(E, N, K, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn).transpose(1, 2)
    sa = torch.ones(R, device=dev, dtype=torch.float32)
    sb = torch.ones(E, N, device=dev, dtype=torch.float32)
    y = F.scaled_grouped_mm(a, b, sa, F.ScalingType.RowWise, sb, F.ScalingType.RowWise,
                            swizzle_a=F.SwizzleType.NO_SWIZZLE, swizzle_b=F.SwizzleType.NO_SWIZZLE,
                            offs=offs, output_dtype=torch.bfloat16)
    torch.cuda.synchronize(dev)
    res["2d3d_bf16"] = bool(y.shape == (R, N) and torch.isfinite(y).all().item())
except Exception as exc:
    res["error"] = f"2d3d: {type(exc).__name__}: {str(exc)[:220]}"
try:
    if res["2d3d_bf16"]:
        dev = torch.device("cuda", %d)
        E, M_e, M, N = 4, 128, 128, 128
        R = E * M_e
        offs = torch.arange(1, E + 1, device=dev, dtype=torch.int32) * M_e
        a2 = torch.randn(M, R, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        b2 = torch.randn(N, R, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn).t()
        sa2 = torch.ones(E * M, device=dev, dtype=torch.float32)
        sb2 = torch.ones(E * N, device=dev, dtype=torch.float32)
        y2 = F.scaled_grouped_mm(a2, b2, sa2, F.ScalingType.RowWise, sb2, F.ScalingType.RowWise,
                                 swizzle_a=F.SwizzleType.NO_SWIZZLE, swizzle_b=F.SwizzleType.NO_SWIZZLE,
                                 offs=offs, output_dtype=torch.bfloat16)
        torch.cuda.synchronize(dev)
        res["2d2d_bf16"] = bool(y2.shape == (E, M, N) and torch.isfinite(y2).all().item())
except Exception as exc:
    res["error"] = f"2d2d: {type(exc).__name__}: {str(exc)[:220]}"
print(json.dumps(res))
""" % (device_index, device_index)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
            env=dict(os.environ),
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip().splitlines()[-1][:220]
            return {"2d3d_bf16": False, "2d2d_bf16": False, "error": err}
        import json

        for line in reversed(proc.stdout.strip().splitlines()):
            if line.startswith("{"):
                return json.loads(line)
        return {"2d3d_bf16": False, "2d2d_bf16": False, "error": "no json output"}
    except Exception as exc:
        return {"2d3d_bf16": False, "2d2d_bf16": False, "error": f"{type(exc).__name__}: {exc}"}


def probe_scaled_grouped_mm_capabilities(
    device: torch.device | str | None = None,
    *,
    use_cache: bool = True,
    isolate_rowwise: bool = True,
) -> dict[str, Any]:
    """Empirically probe which `(recipe, 2D-3D, 2D-2D, out_dtype)` ops execute cleanly on this device.

    On CPU (no CUDA), returns a structured report with `cuda_available=False` and zero GPU calls.
    On Blackwell `sm_103`, isolates the RowWise FP8 probe in a subprocess (by default) so a `sm_90a`-only
    `ScaledGroupMM.cu` launch failure can never corrupt the caller's CUDA context.
    """
    if not torch.cuda.is_available() or (device is not None and torch.device(device).type != "cuda"):
        return {
            "cuda_available": False,
            "torch_version": torch.__version__,
            "triton_version": getattr(triton, "__version__", None),
            "has_scaled_grouped_mm_v2": _has_scaled_grouped_mm_v2(),
            "bf16": {"2d3d_bf16": False, "2d2d_bf16": False, "2d2d_fp32": False},
            "rowwise_fp8": {"2d3d_bf16": False, "2d2d_bf16": False, "triton_sm103_fallback": False},
            "mxfp8": {"2d3d_bf16": False, "2d2d_bf16": False, "2d2d_fp32": False},
            "nvfp4": {"2d3d_bf16": False, "2d2d_bf16": False, "2d2d_fp32": False},
        }

    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if use_cache and dev_idx in _CAPABILITY_CACHE:
        return _CAPABILITY_CACHE[dev_idx]

    cc = torch.cuda.get_device_capability(dev_idx)
    rep: dict[str, Any] = {
        "cuda_available": True,
        "device_name": torch.cuda.get_device_name(dev_idx),
        "compute_capability": f"sm_{cc[0]}{cc[1]}",
        "torch_version": torch.__version__,
        "triton_version": getattr(triton, "__version__", None),
        "has_scaled_grouped_mm_v2": _has_scaled_grouped_mm_v2(),
    }

    E, M_e, K, N = 4, 128, 128, 128
    R = E * M_e
    offs = torch.arange(1, E + 1, device=dev, dtype=torch.int32) * M_e

    # 1. BF16 F.grouped_mm
    bf16_rep: dict[str, Any] = {"2d3d_bf16": False, "2d2d_bf16": False, "2d2d_fp32": False, "error": None}
    try:
        a = torch.randn(R, K, device=dev, dtype=torch.bfloat16)
        b = torch.randn(E, N, K, device=dev, dtype=torch.bfloat16).transpose(1, 2)
        y = F.grouped_mm(a, b, offs=offs)
        torch.cuda.synchronize(dev)
        bf16_rep["2d3d_bf16"] = bool(y.shape == (R, N) and torch.isfinite(y).all().item())
        a2 = torch.randn(N, R, device=dev, dtype=torch.bfloat16)
        b2 = torch.randn(R, K, device=dev, dtype=torch.bfloat16)
        y2 = F.grouped_mm(a2, b2, offs=offs)
        torch.cuda.synchronize(dev)
        bf16_rep["2d2d_bf16"] = bool(y2.shape == (E, N, K) and torch.isfinite(y2).all().item())
        try:
            y2f = F.grouped_mm(a2, b2, offs=offs, out_dtype=torch.float32)
            torch.cuda.synchronize(dev)
            bf16_rep["2d2d_fp32"] = bool(y2f.dtype == torch.float32 and torch.isfinite(y2f).all().item())
        except Exception:
            bf16_rep["2d2d_fp32"] = False
    except Exception as exc:
        bf16_rep["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    rep["bf16"] = bf16_rep

    # 2. MXFP8 F.scaled_grouped_mm
    mx_rep: dict[str, Any] = {"2d3d_bf16": False, "2d2d_bf16": False, "2d2d_fp32": False, "error": None}
    try:
        a = torch.randn(R, K, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        b = torch.randn(E, N, K, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn).transpose(1, 2)
        sa = torch.full((R, K // 32), 127, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        sb = torch.full((E, N * (K // 32)), 127, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        y = F.scaled_grouped_mm(
            a, b,
            sa, F.ScalingType.BlockWise1x32,
            sb, F.ScalingType.BlockWise1x32,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
            offs=offs,
            output_dtype=torch.bfloat16,
        )
        torch.cuda.synchronize(dev)
        mx_rep["2d3d_bf16"] = bool(y.shape == (R, N) and torch.isfinite(y).all().item())

        a2 = torch.randn(N, R, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        b2 = torch.randn(K, R, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn).t()
        sa2 = torch.full((N, R // 32), 127, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        sb2 = torch.full((K, R // 32), 127, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        y2 = F.scaled_grouped_mm(
            a2, b2,
            sa2, F.ScalingType.BlockWise1x32,
            sb2, F.ScalingType.BlockWise1x32,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
            offs=offs,
            output_dtype=torch.bfloat16,
        )
        torch.cuda.synchronize(dev)
        mx_rep["2d2d_bf16"] = bool(y2.shape == (E, N, K) and torch.isfinite(y2).all().item())
        try:
            y2f = F.scaled_grouped_mm(
                a2, b2,
                sa2, F.ScalingType.BlockWise1x32,
                sb2, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                offs=offs,
                output_dtype=torch.float32,
            )
            torch.cuda.synchronize(dev)
            mx_rep["2d2d_fp32"] = bool(y2f.dtype == torch.float32)
        except Exception:
            mx_rep["2d2d_fp32"] = False
    except Exception as exc:
        mx_rep["error"] = f"{type(exc).__name__}: {str(exc)[:220]}"
    rep["mxfp8"] = mx_rep

    # 3. NVFP4 F.scaled_grouped_mm (per-expert [E] global_scale!)
    nv_rep: dict[str, Any] = {"2d3d_bf16": False, "2d2d_bf16": False, "2d2d_fp32": False, "swizzle_len": 2, "error": None}
    if hasattr(torch, "float4_e2m1fn_x2"):
        for sw_list in (
            [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            [F.SwizzleType.SWIZZLE_32_4_4],
        ):
            try:
                a4 = torch.zeros((R, K // 2), device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
                b4 = torch.zeros((E, N, K // 2), device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2).transpose(1, 2)
                sa4 = torch.ones((R, K // 16), device=dev, dtype=torch.float32).to(torch.float8_e4m3fn)
                sb4 = torch.ones((E, N * (K // 16)), device=dev, dtype=torch.float32).to(torch.float8_e4m3fn)
                sga = torch.ones((E,), device=dev, dtype=torch.float32)
                sgb = torch.ones((E,), device=dev, dtype=torch.float32)
                y4 = F.scaled_grouped_mm(
                    a4, b4,
                    [sa4, sga], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                    [sb4, sgb], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                    swizzle_a=sw_list,
                    swizzle_b=sw_list,
                    offs=offs,
                    output_dtype=torch.bfloat16,
                )
                torch.cuda.synchronize(dev)
                nv_rep["2d3d_bf16"] = bool(y4.shape == (R, N) and torch.isfinite(y4).all().item())
                nv_rep["swizzle_len"] = len(sw_list)

                a4_2 = torch.zeros((N, R // 2), device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
                b4_2 = torch.zeros((K, R // 2), device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2).t()
                sa4_2 = torch.ones((N, R // 16), device=dev, dtype=torch.float32).to(torch.float8_e4m3fn)
                sb4_2 = torch.ones((K, R // 16), device=dev, dtype=torch.float32).to(torch.float8_e4m3fn)
                y4_2 = F.scaled_grouped_mm(
                    a4_2, b4_2,
                    [sa4_2, sga], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                    [sb4_2, sgb], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                    swizzle_a=sw_list,
                    swizzle_b=sw_list,
                    offs=offs,
                    output_dtype=torch.bfloat16,
                )
                torch.cuda.synchronize(dev)
                nv_rep["2d2d_bf16"] = bool(y4_2.shape == (E, N, K) and torch.isfinite(y4_2).all().item())
                nv_rep["error"] = None
                break
            except Exception as exc:
                nv_rep["error"] = f"sw_len={len(sw_list)}: {type(exc).__name__}: {str(exc)[:220]}"
    else:
        nv_rep["error"] = "torch.float4_e2m1fn_x2 unavailable"
    rep["nvfp4"] = nv_rep

    # 4. RowWise FP8 (isolated subprocess on sm_100+ so sm_90a cubin cannot poison CUDA context!)
    if isolate_rowwise:
        rw_rep = _probe_rowwise_isolated_subprocess(dev_idx)
    else:
        rw_rep = {"2d3d_bf16": False, "2d2d_bf16": False, "error": "skipped"}
    rw_rep["triton_sm103_fallback"] = bool(_HAS_TRITON)
    rep["rowwise_fp8"] = rw_rep

    _CAPABILITY_CACHE[dev_idx] = rep
    return rep


# =============================================================================
# 4. Routing & Padded Metadata (Zero Host Syncs on CUDA!)
# =============================================================================


@dataclass
class _PaddedRouteMeta:
    perm: torch.Tensor
    src: torch.Tensor
    slot: torch.Tensor
    inv: torch.Tensor
    counts: torch.Tensor         # [E] int32
    offs_raw: torch.Tensor       # [E] int32
    starts_raw: torch.Tensor     # [E] int32
    counts_pad: torch.Tensor     # [E] int32 (multiple of align; 0 -> 0)
    offs_pad: torch.Tensor       # [E] int32
    starts_pad: torch.Tensor     # [E] int32
    shift_e1: torch.Tensor       # [E + 1] int32 (starts_pad - starts_raw, shift[E] = 0)
    tile_e: torch.Tensor | None
    tile_r_raw: torch.Tensor | None
    tile_valid: torch.Tensor | None
    tile_local_t: torch.Tensor | None
    R_raw: int
    R_pad_alloc: int
    align: int


def _route_sort_device(idx: torch.Tensor, E: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Host-sync-free stable sort into `[0..E]` buckets (`E` = optional zero-expert sentinel)."""
    S, K = idx.shape
    R = S * K
    dev = idx.device
    if idx.is_cuda and R > 0:
        try:
            from second_opt.vos.gmoe.fused_router_sort import fused_counting_sort_route_meta

            return fused_counting_sort_route_meta(idx.contiguous(), E + 1)
        except Exception:
            pass
    flat = idx.reshape(-1).to(torch.int64)
    perm = torch.argsort(flat, stable=True)
    src = (perm // K).to(torch.int32)
    slot = (perm % K).to(torch.int32)
    inv = torch.empty(R, device=dev, dtype=torch.int32)
    if R > 0:
        inv[perm] = torch.arange(R, device=dev, dtype=torch.int32)
    counts_e1 = torch.zeros(E + 1, device=dev, dtype=torch.int32)
    if R > 0:
        counts_e1.scatter_add_(0, flat.clamp(0, E), torch.ones(R, device=dev, dtype=torch.int32))
    offs_e1 = torch.cumsum(counts_e1, dim=0, dtype=torch.int32)
    return perm, src, slot, inv, offs_e1, counts_e1


def build_padded_route_meta(idx: torch.Tensor, E: int, *, align: int = 128) -> _PaddedRouteMeta:
    """Build zero-sync padded routing metadata + 128-row expert tile map (`M_e == 0 -> 0`)."""
    S, K = idx.shape
    R = S * K
    dev = idx.device
    perm, src, slot, inv, offs_e1, counts_e1 = _route_sort_device(idx, E)
    counts = counts_e1[:E].contiguous()
    offs_raw = offs_e1[:E].contiguous()
    starts_raw = (offs_raw - counts).contiguous()

    if align > 1:
        counts_pad = (((counts + (align - 1)) // align) * align).to(torch.int32).contiguous()
        offs_pad = torch.cumsum(counts_pad, dim=0, dtype=torch.int32)
        starts_pad = (offs_pad - counts_pad).contiguous()
        # Exact static upper bound (zero host sync!): each expert adds <= align-1 rows.
        R_pad_alloc = _pad_up(R + align * max(E, 1), align) if R > 0 else 0
    else:
        counts_pad = counts
        offs_pad = offs_raw
        starts_pad = starts_raw
        R_pad_alloc = R

    shift_e1 = torch.zeros((E + 1,), device=dev, dtype=torch.int32)
    if E > 0:
        shift_e1[:E] = starts_pad - starts_raw

    tile_e = tile_r_raw = tile_valid = tile_local_t = None
    if align == 128 and R_pad_alloc > 0 and E > 0:
        P_max = R_pad_alloc // 128
        tile_e = torch.full((P_max,), -1, device=dev, dtype=torch.int32)
        tile_r_raw = torch.zeros((P_max,), device=dev, dtype=torch.int32)
        tile_valid = torch.zeros((P_max,), device=dev, dtype=torch.int32)
        tile_local_t = torch.zeros((P_max,), device=dev, dtype=torch.int32)
        if _HAS_TRITON and idx.is_cuda:
            ck = _build_padded_tile_map_kernel[(E,)](
                starts_raw, counts, starts_pad, counts_pad,
                tile_e, tile_r_raw, tile_valid, tile_local_t,
                E, P_max, TILE_M=128, BLOCK_J=64, num_warps=2,
            )
            _record_compiled(("build_padded_tile_map", 128), ck, dev)
        else:
            sr_l = starts_raw.tolist()
            c_l = counts.tolist()
            sp_l = starts_pad.tolist()
            cp_l = counts_pad.tolist()
            for ex in range(E):
                nt = cp_l[ex] // 128
                t0 = sp_l[ex] // 128
                for j in range(nt):
                    ti = t0 + j
                    tile_e[ti] = ex
                    tile_r_raw[ti] = sr_l[ex] + j * 128
                    tile_valid[ti] = min(128, max(0, c_l[ex] - j * 128))
                    tile_local_t[ti] = j

    return _PaddedRouteMeta(
        perm=perm, src=src, slot=slot, inv=inv,
        counts=counts, offs_raw=offs_raw, starts_raw=starts_raw,
        counts_pad=counts_pad, offs_pad=offs_pad, starts_pad=starts_pad,
        shift_e1=shift_e1,
        tile_e=tile_e, tile_r_raw=tile_r_raw, tile_valid=tile_valid, tile_local_t=tile_local_t,
        R_raw=R, R_pad_alloc=R_pad_alloc, align=align,
    )


def _build_unpadded_tile_map(
    starts_raw: torch.Tensor, counts: torch.Tensor, R: int, BM: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build unpadded tile map `(tile_e, tile_r0, tile_valid)` for Triton RowWise FP8 `2D-3D` GEMM."""
    E = int(counts.shape[0])
    dev = counts.device
    P_max = _ceil_div(R, BM) + E
    counts_pad = (((counts + (BM - 1)) // BM) * BM).to(torch.int32)
    offs_tiles = torch.cumsum(counts_pad // BM, dim=0, dtype=torch.int32)
    starts_tiles = offs_tiles - (counts_pad // BM)
    tile_e = torch.full((P_max,), -1, device=dev, dtype=torch.int32)
    tile_r0 = torch.zeros((P_max,), device=dev, dtype=torch.int32)
    tile_valid = torch.zeros((P_max,), device=dev, dtype=torch.int32)
    dummy_lt = torch.zeros((P_max,), device=dev, dtype=torch.int32)
    if _HAS_TRITON and counts.is_cuda and E > 0:
        ck = _build_padded_tile_map_kernel[(E,)](
            starts_raw, counts, (starts_tiles * BM).to(torch.int32), counts_pad,
            tile_e, tile_r0, tile_valid, dummy_lt,
            E, P_max, TILE_M=BM, BLOCK_J=64, num_warps=2,
        )
        _record_compiled(("build_unpadded_tile_map", BM), ck, dev)
    else:
        sr_l, c_l, st_l, cp_l = starts_raw.tolist(), counts.tolist(), starts_tiles.tolist(), counts_pad.tolist()
        for ex in range(E):
            nt = cp_l[ex] // BM
            for j in range(nt):
                ti = st_l[ex] + j
                tile_e[ti] = ex
                tile_r0[ti] = sr_l[ex] + j * BM
                tile_valid[ti] = min(BM, max(0, c_l[ex] - j * BM))
    return tile_e, tile_r0, tile_valid


# =============================================================================
# 5. Low-Level Grouped GEMM & Fused Quantization Dispatchers
# =============================================================================


def _mask_empty_experts_dw(dw: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Guarantee exact `0.0` weight gradient for empty experts (`counts[e] == 0`), preventing uninit garbage."""
    if dw.shape[0] == 0:
        return dw
    return torch.where((counts > 0)[:, None, None], dw, torch.zeros_like(dw))


def _bf16_gmm_2d3d(a: torch.Tensor, b_ekn: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    if a.shape[0] == 0:
        return a.new_zeros((0, b_ekn.shape[2]))
    if a.is_cuda and a.dtype == torch.bfloat16:
        return F.grouped_mm(a, b_ekn, offs=offs)
    out = a.new_zeros((a.shape[0], b_ekn.shape[2]))
    starts = [0] + offs.tolist()
    for e in range(b_ekn.shape[0]):
        s0, s1 = starts[e], starts[e + 1]
        if s1 > s0:
            out[s0:s1] = a[s0:s1] @ b_ekn[e]
    return out


def _bf16_gmm_2d2d(a_mr: torch.Tensor, b_rn: torch.Tensor, offs: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    E = int(offs.shape[0])
    M, N = a_mr.shape[0], b_rn.shape[1]
    if b_rn.shape[0] == 0 or E == 0:
        return b_rn.new_zeros((E, M, N))
    if b_rn.is_cuda and b_rn.dtype == torch.bfloat16:
        dw = F.grouped_mm(a_mr, b_rn, offs=offs)
        return _mask_empty_experts_dw(dw, counts)
    out = b_rn.new_zeros((E, M, N))
    starts = [0] + offs.tolist()
    for e in range(E):
        s0, s1 = starts[e], starts[e + 1]
        if s1 > s0:
            out[e] = a_mr[:, s0:s1] @ b_rn[s0:s1, :]
    return out


def _mxfp8_gmm_2d3d(
    a_q: torch.Tensor,
    sa: torch.Tensor,
    b_ekn_q: torch.Tensor,
    sb: torch.Tensor,
    offs_pad: torch.Tensor,
) -> torch.Tensor:
    """Native Blackwell `sm_103f` 2-CTA MXFP8 `2D-3D` `F.scaled_grouped_mm` (with CPU reference path)."""
    R_pad, K = a_q.shape
    E, _, N = b_ekn_q.shape
    if R_pad == 0 or E == 0:
        return torch.zeros((R_pad, N), device=a_q.device, dtype=torch.bfloat16)
    if a_q.is_cuda and _has_scaled_grouped_mm_v2():
        if not torch.compiler.is_compiling():
            return torch._scaled_grouped_mm_v2(
                a_q, b_ekn_q,
                [sa], _RECIPE_MXFP8_INTS, _SWIZ_32_4_4_INTS,
                [sb], _RECIPE_MXFP8_INTS, _SWIZ_32_4_4_INTS,
                offs_pad, None, torch.bfloat16, (), False,
            )
        return F.scaled_grouped_mm(
            a_q, b_ekn_q,
            sa, F.ScalingType.BlockWise1x32,
            sb, F.ScalingType.BlockWise1x32,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
            offs=offs_pad,
            output_dtype=torch.bfloat16,
        )
    # Pure-PyTorch CPU / fallback reference matching bit-for-bit dequantized MXFP8 matmul
    a_f = dequantize_mxfp8_2d_ref(a_q, sa)
    out = torch.zeros((R_pad, N), device=a_q.device, dtype=torch.bfloat16)
    starts = [0] + offs_pad.tolist()
    bn_pad = _pad_up(N, 128)
    bk_pad = _pad_up(K // 32, 4)
    for e in range(E):
        s0, s1 = starts[e], starts[e + 1]
        if s1 > s0:
            be_nk = b_ekn_q[e].t().contiguous()
            se = sb[e].view(bn_pad, bk_pad)
            be_f = dequantize_mxfp8_2d_ref(be_nk, se)
            out[s0:s1] = (a_f[s0:s1] @ be_f.t()).to(torch.bfloat16)
    return out


def _mxfp8_gmm_2d2d(
    a_mr_q: torch.Tensor,
    sa_em: torch.Tensor,
    b_rn_q: torch.Tensor,
    sb_em: torch.Tensor,
    offs_pad: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """Native Blackwell `sm_103f` 2-CTA MXFP8 `2D-2D` `F.scaled_grouped_mm` (expert-major `SWIZZLE_32_4_4`)."""
    E = int(offs_pad.shape[0])
    M, R_pad = a_mr_q.shape
    N = b_rn_q.shape[1]
    if R_pad == 0 or E == 0:
        return torch.zeros((E, M, N), device=a_mr_q.device, dtype=torch.bfloat16)
    if a_mr_q.is_cuda and _has_scaled_grouped_mm_v2():
        if not torch.compiler.is_compiling():
            dw = torch._scaled_grouped_mm_v2(
                a_mr_q, b_rn_q,
                [sa_em], _RECIPE_MXFP8_INTS, _SWIZ_32_4_4_INTS,
                [sb_em], _RECIPE_MXFP8_INTS, _SWIZ_32_4_4_INTS,
                offs_pad, None, torch.bfloat16, (), False,
            )
        else:
            dw = F.scaled_grouped_mm(
                a_mr_q, b_rn_q,
                sa_em, F.ScalingType.BlockWise1x32,
                sb_em, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                offs=offs_pad,
                output_dtype=torch.bfloat16,
            )
        return _mask_empty_experts_dw(dw, counts)
    # Pure-PyTorch CPU reference decoding expert-major scales
    out = torch.zeros((E, M, N), device=a_mr_q.device, dtype=torch.bfloat16)
    M_pad, N_pad = _pad_up(M, 128), _pad_up(N, 128)
    sa_flat = sa_em.view(torch.uint8).reshape(-1)
    sb_flat = sb_em.view(torch.uint8).reshape(-1)
    bt_nr = b_rn_q.t().contiguous()
    starts = [0] + offs_pad.tolist()
    for e in range(E):
        s0, s1 = starts[e], starts[e + 1]
        m_e = s1 - s0
        if m_e <= 0:
            continue
        ba0 = M_pad * (s0 // 32)
        bb0 = N_pad * (s0 // 32)
        sa_e = sa_flat[ba0 : ba0 + M_pad * (m_e // 32)].view(M_pad, m_e // 32).view(torch.float8_e8m0fnu)
        sb_e = sb_flat[bb0 : bb0 + N_pad * (m_e // 32)].view(N_pad, m_e // 32).view(torch.float8_e8m0fnu)
        ae_f = dequantize_mxfp8_2d_ref(a_mr_q[:, s0:s1].contiguous(), sa_e)
        be_f = dequantize_mxfp8_2d_ref(bt_nr[:, s0:s1].contiguous(), sb_e)
        out[e] = (ae_f @ be_f.t()).to(torch.bfloat16)
    return out


def _nvfp4_gmm_2d3d(
    a_q: torch.Tensor,
    sa_blk: torch.Tensor,
    sa_glob: torch.Tensor,
    b_ekn_q: torch.Tensor,
    sb_blk: torch.Tensor,
    sb_glob: torch.Tensor,
    offs_pad: torch.Tensor,
    *,
    swizzle_len: int = 2,
) -> torch.Tensor:
    """Native Blackwell `sm_103f` 2-CTA NVFP4 `2D-3D` `F.scaled_grouped_mm` (per-expert `[E]` global scale)."""
    R_pad, K_half = a_q.shape
    K = K_half * 2
    E, _, N = b_ekn_q.shape
    if R_pad == 0 or E == 0:
        return torch.zeros((R_pad, N), device=a_q.device, dtype=torch.bfloat16)
    if a_q.is_cuda and _has_scaled_grouped_mm_v2():
        sw_ints = _SWIZ_NVFP4_INTS if swizzle_len == 2 else _SWIZ_32_4_4_INTS
        if not torch.compiler.is_compiling():
            return torch._scaled_grouped_mm_v2(
                a_q, b_ekn_q,
                [sa_blk, sa_glob], _RECIPE_NVFP4_INTS, sw_ints,
                [sb_blk, sb_glob], _RECIPE_NVFP4_INTS, sw_ints,
                offs_pad, None, torch.bfloat16, (), False,
            )
        sw_enums = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE] if swizzle_len == 2 else [F.SwizzleType.SWIZZLE_32_4_4]
        return F.scaled_grouped_mm(
            a_q, b_ekn_q,
            [sa_blk, sa_glob], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            [sb_blk, sb_glob], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            swizzle_a=sw_enums,
            swizzle_b=sw_enums,
            offs=offs_pad,
            output_dtype=torch.bfloat16,
        )
    # Pure-PyTorch CPU reference
    out = torch.zeros((R_pad, N), device=a_q.device, dtype=torch.bfloat16)
    starts = [0] + offs_pad.tolist()
    bn_pad = _pad_up(N, 128)
    bk_pad = _pad_up(K // 16, 4)
    for e in range(E):
        s0, s1 = starts[e], starts[e + 1]
        if s1 <= s0:
            continue
        ae_f = dequantize_nvfp4_2d_ref(
            a_q[s0:s1].contiguous(),
            sa_blk[s0:s1].contiguous(),
            sa_glob[e],
        )
        be_nk = b_ekn_q[e].t().contiguous()
        be_f = dequantize_nvfp4_2d_ref(be_nk, sb_blk[e].view(bn_pad, bk_pad), sb_glob[e])
        out[s0:s1] = (ae_f @ be_f.t()).to(torch.bfloat16)
    return out


def _nvfp4_gmm_2d2d(
    a_mr_q: torch.Tensor,
    sa_em: torch.Tensor,
    sa_glob: torch.Tensor,
    b_rn_q: torch.Tensor,
    sb_em: torch.Tensor,
    sb_glob: torch.Tensor,
    offs_pad: torch.Tensor,
    counts: torch.Tensor,
    *,
    swizzle_len: int = 2,
) -> torch.Tensor:
    """Native Blackwell `sm_103f` 2-CTA NVFP4 `2D-2D` `F.scaled_grouped_mm` (expert-major `SWIZZLE_32_4_4`)."""
    E = int(offs_pad.shape[0])
    M, R_half = a_mr_q.shape
    N = b_rn_q.shape[1]
    if R_half == 0 or E == 0:
        return torch.zeros((E, M, N), device=a_mr_q.device, dtype=torch.bfloat16)
    if a_mr_q.is_cuda and _has_scaled_grouped_mm_v2():
        sw_ints = _SWIZ_NVFP4_INTS if swizzle_len == 2 else _SWIZ_32_4_4_INTS
        if not torch.compiler.is_compiling():
            dw = torch._scaled_grouped_mm_v2(
                a_mr_q, b_rn_q,
                [sa_em, sa_glob], _RECIPE_NVFP4_INTS, sw_ints,
                [sb_em, sb_glob], _RECIPE_NVFP4_INTS, sw_ints,
                offs_pad, None, torch.bfloat16, (), False,
            )
        else:
            sw_enums = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE] if swizzle_len == 2 else [F.SwizzleType.SWIZZLE_32_4_4]
            dw = F.scaled_grouped_mm(
                a_mr_q, b_rn_q,
                [sa_em, sa_glob], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                [sb_em, sb_glob], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                swizzle_a=sw_enums,
                swizzle_b=sw_enums,
                offs=offs_pad,
                output_dtype=torch.bfloat16,
            )
        return _mask_empty_experts_dw(dw, counts)
    # Pure-PyTorch CPU reference
    out = torch.zeros((E, M, N), device=a_mr_q.device, dtype=torch.bfloat16)
    M_pad, N_pad = _pad_up(M, 128), _pad_up(N, 128)
    sa_flat = sa_em.view(torch.uint8).reshape(-1)
    sb_flat = sb_em.view(torch.uint8).reshape(-1)
    a_u8 = a_mr_q.view(torch.uint8)
    bt_u8 = b_rn_q.t().contiguous().view(torch.uint8)
    starts = [0] + offs_pad.tolist()
    for e in range(E):
        s0, s1 = starts[e], starts[e + 1]
        m_e = s1 - s0
        if m_e <= 0:
            continue
        ba0 = M_pad * (s0 // 16)
        bb0 = N_pad * (s0 // 16)
        sa_e = sa_flat[ba0 : ba0 + M_pad * (m_e // 16)].view(M_pad, m_e // 16).view(torch.float8_e4m3fn)
        sb_e = sb_flat[bb0 : bb0 + N_pad * (m_e // 16)].view(N_pad, m_e // 16).view(torch.float8_e4m3fn)
        ae_f = dequantize_nvfp4_2d_ref(a_u8[:, s0 // 2 : s1 // 2].contiguous().view(torch.float4_e2m1fn_x2), sa_e, sa_glob[e])
        be_f = dequantize_nvfp4_2d_ref(bt_u8[:, s0 // 2 : s1 // 2].contiguous().view(torch.float4_e2m1fn_x2), sb_e, sb_glob[e])
        out[e] = (ae_f @ be_f.t()).to(torch.bfloat16)
    return out


def _rowwise_fp8_gmm_2d3d(
    a_q: torch.Tensor,
    sa: torch.Tensor,
    b_enk_q: torch.Tensor,  # [E, N, K] contiguous fp8
    sb: torch.Tensor,       # [E, N] fp32
    offs_raw: torch.Tensor,
    starts_raw: torch.Tensor,
    counts: torch.Tensor,
    *,
    use_native: bool,
    tile_map: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    R, K = a_q.shape
    E, N, _ = b_enk_q.shape
    if R == 0 or E == 0:
        return torch.zeros((R, N), device=a_q.device, dtype=torch.bfloat16)
    if a_q.is_cuda and use_native and _has_scaled_grouped_mm_v2():
        return F.scaled_grouped_mm(
            a_q, b_enk_q.transpose(1, 2),
            sa, F.ScalingType.RowWise,
            sb, F.ScalingType.RowWise,
            swizzle_a=F.SwizzleType.NO_SWIZZLE,
            swizzle_b=F.SwizzleType.NO_SWIZZLE,
            offs=offs_raw,
            output_dtype=torch.bfloat16,
        )
    if a_q.is_cuda and _HAS_TRITON:
        BM, BN, BK = 128, 64, 64
        te, tr0, tv = tile_map if tile_map is not None else _build_unpadded_tile_map(starts_raw, counts, R, BM)
        out = torch.zeros((R, N), device=a_q.device, dtype=torch.bfloat16)
        grid = (int(te.numel()) * _ceil_div(N, BN),)
        ck = _triton_rowwise_fp8_2d3d_kernel[grid](
            a_q, b_enk_q, sa, sb, out, te, tr0, tv, R, K, N,
            BM=BM, BN=BN, BK=BK, num_warps=8, num_stages=2,
        )
        _record_compiled(("rowwise_fp8_2d3d", BM, BN, BK), ck, a_q.device)
        return out
    # CPU reference
    out = torch.zeros((R, N), device=a_q.device, dtype=torch.bfloat16)
    starts = [0] + offs_raw.tolist()
    for e in range(E):
        s0, s1 = starts[e], starts[e + 1]
        if s1 > s0:
            ae = a_q[s0:s1].float() * sa[s0:s1, None]
            be = b_enk_q[e].float() * sb[e, :, None]
            out[s0:s1] = (ae @ be.t()).to(torch.bfloat16)
    return out


def _rowwise_fp8_gmm_2d2d(
    at_mr_q: torch.Tensor,   # [M, R] fp8 contiguous
    sa_em: torch.Tensor,     # [E, M] fp32
    bt_nr_q: torch.Tensor,   # [N, R] fp8 contiguous
    sb_en: torch.Tensor,     # [E, N] fp32
    offs_raw: torch.Tensor,
    starts_raw: torch.Tensor,
    counts: torch.Tensor,
    *,
    use_native: bool,
) -> torch.Tensor:
    E = int(offs_raw.shape[0])
    M, R = at_mr_q.shape
    N = bt_nr_q.shape[0]
    if R == 0 or E == 0:
        return torch.zeros((E, M, N), device=at_mr_q.device, dtype=torch.bfloat16)
    if at_mr_q.is_cuda and use_native and _has_scaled_grouped_mm_v2():
        dw = F.scaled_grouped_mm(
            at_mr_q, bt_nr_q.t(),
            sa_em.reshape(-1), F.ScalingType.RowWise,
            sb_en.reshape(-1), F.ScalingType.RowWise,
            swizzle_a=F.SwizzleType.NO_SWIZZLE,
            swizzle_b=F.SwizzleType.NO_SWIZZLE,
            offs=offs_raw,
            output_dtype=torch.bfloat16,
        )
        return _mask_empty_experts_dw(dw, counts)
    if at_mr_q.is_cuda and _HAS_TRITON:
        BM, BN, BK = 64, 128, 64
        out = torch.empty((E, M, N), device=at_mr_q.device, dtype=torch.bfloat16)
        grid = (_ceil_div(M, BM) * _ceil_div(N, BN), E)
        ck = _triton_rowwise_fp8_2d2d_kernel[grid](
            at_mr_q, bt_nr_q, sa_em, sb_en, starts_raw, counts, out, M, N, R,
            BM=BM, BN=BN, BK=BK, num_warps=8, num_stages=2,
        )
        _record_compiled(("rowwise_fp8_2d2d", BM, BN, BK), ck, at_mr_q.device)
        return out
    # CPU reference
    out = torch.zeros((E, M, N), device=at_mr_q.device, dtype=torch.bfloat16)
    starts = [0] + offs_raw.tolist()
    for e in range(E):
        s0, s1 = starts[e], starts[e + 1]
        if s1 > s0:
            ae = at_mr_q[:, s0:s1].float() * sa_em[e, :, None]
            be = bt_nr_q[:, s0:s1].float() * sb_en[e, :, None]
            out[e] = (ae @ be.t()).to(torch.bfloat16)
    return out


# =============================================================================
# 6. High-Level Quantization & Fused Activation Launch Helpers
# =============================================================================


def _combine_out(
    o_buf: torch.Tensor,
    meta: _PaddedRouteMeta,
    idx: torch.Tensor,
    gate: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    S, K = idx.shape
    D = o_buf.shape[1]
    E = int(meta.counts.shape[0])
    if S == 0 or D == 0:
        return torch.zeros((S, D), device=o_buf.device, dtype=out_dtype)
    if o_buf.shape[0] == 0 or E == 0:
        return torch.zeros((S, D), device=o_buf.device, dtype=out_dtype)
    if _HAS_TRITON and o_buf.is_cuda:
        out = torch.empty((S, D), device=o_buf.device, dtype=out_dtype)
        BS, BD = 16, 128
        gate_arg = gate.reshape(-1).contiguous() if gate is not None else meta.inv
        ck = _combine_padded_kernel[(_ceil_div(S, BS), _ceil_div(D, BD))](
            o_buf, meta.inv, idx.reshape(-1).contiguous(), meta.shift_e1, gate_arg, out,
            S, D, E, o_buf.stride(0), out.stride(0),
            K=K, HAS_GATE=(gate is not None), USE_SHIFT=(meta.align > 1),
            BLOCK_S=BS, BLOCK_D=BD, num_warps=4,
        )
        _record_compiled(("combine_padded", K, gate is not None, meta.align > 1), ck, o_buf.device)
        return out
    # Pure-PyTorch CPU path
    idx_f = idx.reshape(-1).to(torch.long)
    valid = (idx_f >= 0) & (idx_f < E)
    safe_idx = idx_f.clamp(0, E)
    r_row = meta.inv.to(torch.long) + (meta.shift_e1[safe_idx].to(torch.long) if meta.align > 1 else 0)
    r_safe = torch.where(valid, r_row, torch.zeros_like(r_row))
    vals = o_buf.index_select(0, r_safe).float()
    if gate is not None:
        g_f = gate.reshape(-1).float()
        vals = torch.where(valid[:, None] & (g_f[:, None] != 0.0), vals * g_f[:, None], torch.zeros_like(vals))
    else:
        vals = torch.where(valid[:, None], vals, torch.zeros_like(vals))
    return vals.view(S, K, D).sum(dim=1).to(out_dtype)


def _quantize_weights_mxfp8_3d(
    w: torch.Tensor, *, need_row: bool, need_col: bool, round_fp32: bool = True
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Quantize `[E, N, K]` expert weights -> `(w_row_q, sw_row, w_col_t_q, sw_col)`."""
    wc = w.contiguous()
    E, N, K = wc.shape
    dev = wc.device
    nn = _ceil_div(N, 128)
    nk = _ceil_div(K, 128)
    if _HAS_TRITON and wc.is_cuda and E > 0:
        q_row = torch.empty((E, N, K), device=dev, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        s_row_u8 = torch.empty((E, nn * 128 * nk * 4), device=dev, dtype=torch.uint8) if need_row else torch.empty((0,), device=dev, dtype=torch.uint8)
        q_col_t = torch.empty((E, K, N), device=dev, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        s_col_u8 = torch.empty((E, nk * 128 * nn * 4), device=dev, dtype=torch.uint8) if need_col else torch.empty((0,), device=dev, dtype=torch.uint8)
        sr_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        ck = _mxfp8_quant_weights_3d_kernel[(nn * 4, nk, E)](
            wc,
            q_row if need_row else q_col_t,
            sr_u32,
            q_col_t if need_col else q_row,
            s_col_u8.view(-1) if need_col else s_row_u8.view(-1),
            N, K, nn, nk,
            NEED_ROW=need_row, NEED_COL=need_col, ROUND_FP32=round_fp32, num_warps=4,
        )
        _record_compiled(("mxfp8_w3d", need_row, need_col, str(wc.dtype)), ck, dev)
        return (
            q_row if need_row else None,
            s_row_u8.view(torch.float8_e8m0fnu) if need_row else None,
            q_col_t if need_col else None,
            s_col_u8.view(torch.float8_e8m0fnu) if need_col else None,
        )
    # Pure-PyTorch CPU path
    q_row_l, s_row_l, q_col_l, s_col_l = [], [], [], []
    for e in range(E):
        if need_row:
            qr, sr = quantize_mxfp8_2d_ref(wc[e], round_fp32=round_fp32)
            q_row_l.append(qr)
            s_row_l.append(sr.reshape(-1))
        if need_col:
            qc, sc = quantize_mxfp8_2d_ref(wc[e].t().contiguous(), round_fp32=round_fp32)
            q_col_l.append(qc)
            s_col_l.append(sc.reshape(-1))
    return (
        torch.stack(q_row_l, dim=0) if need_row else None,
        torch.stack(s_row_l, dim=0) if need_row else None,
        torch.stack(q_col_l, dim=0) if need_col else None,
        torch.stack(s_col_l, dim=0) if need_col else None,
    )


def _gather_mxfp8_padded(
    x: torch.Tensor,
    meta: _PaddedRouteMeta,
    *,
    need_row: bool,
    need_col: bool,
    gate: torch.Tensor | None = None,
    mask_zero_gate_col: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    xc = x.contiguous()
    S, C = xc.shape
    Rp = meta.R_pad_alloc
    dev = xc.device
    nc = _ceil_div(C, 128)
    P_max = Rp // 128
    if Rp == 0:
        return (
            torch.empty((0, C), device=dev, dtype=torch.float8_e4m3fn) if need_row else None,
            torch.empty((0, nc * 4), device=dev, dtype=torch.float8_e8m0fnu) if need_row else None,
            torch.empty((C, 0), device=dev, dtype=torch.float8_e4m3fn) if need_col else None,
            torch.empty((nc * 128, 0), device=dev, dtype=torch.float8_e8m0fnu) if need_col else None,
        )
    if _HAS_TRITON and xc.is_cuda:
        q_row = torch.empty((Rp, C), device=dev, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        s_row_u8 = torch.empty((Rp, nc * 4), device=dev, dtype=torch.uint8) if need_row else torch.empty((0,), device=dev, dtype=torch.uint8)
        q_col_t = torch.empty((C, Rp), device=dev, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        s_col_u8 = torch.empty((nc * 128, Rp // 32), device=dev, dtype=torch.uint8) if need_col else torch.empty((0,), device=dev, dtype=torch.uint8)
        sr_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        K_slots = gate.shape[1] if gate is not None else 1
        gate_arg = gate.reshape(-1).contiguous() if gate is not None else meta.slot
        ck = _gather_mxfp8_padded_kernel[(P_max * 4, nc)](
            xc, meta.src, meta.slot, gate_arg,
            meta.tile_e, meta.tile_r_raw, meta.tile_valid, meta.tile_local_t,
            meta.starts_pad, meta.counts_pad,
            q_row if need_row else q_col_t, sr_u32,
            q_col_t if need_col else q_row, s_col_u8.view(-1) if need_col else s_row_u8.view(-1),
            S, C, Rp, K_slots, nc, xc.stride(0),
            NEED_ROW=need_row, NEED_COL=need_col, MASK_ZERO_GATE_COL=mask_zero_gate_col,
            num_warps=4,
        )
        _record_compiled(("gather_mxfp8", need_row, need_col, mask_zero_gate_col, str(xc.dtype)), ck, dev)
        return (
            q_row if need_row else None,
            s_row_u8.view(torch.float8_e8m0fnu) if need_row else None,
            q_col_t if need_col else None,
            s_col_u8.view(torch.float8_e8m0fnu) if need_col else None,
        )
    # Pure-PyTorch CPU path
    x_pad = torch.zeros((Rp, C), device=dev, dtype=torch.float32)
    x_pad_col = torch.zeros((Rp, C), device=dev, dtype=torch.float32) if need_col else None
    gate_f = gate.reshape(-1).float() if (gate is not None and mask_zero_gate_col) else None
    K_slots = gate.shape[1] if gate is not None else 1
    sr_l, c_l, sp_l = meta.starts_raw.tolist(), meta.counts.tolist(), meta.starts_pad.tolist()
    for e in range(len(sr_l)):
        cnt = c_l[e]
        if cnt <= 0:
            continue
        r0_raw, r0_pad = sr_l[e], sp_l[e]
        src_e = meta.src[r0_raw : r0_raw + cnt].to(torch.long)
        xe = xc.index_select(0, src_e).float()
        x_pad[r0_pad : r0_pad + cnt] = xe
        if need_col and x_pad_col is not None:
            if gate_f is not None:
                sl_e = meta.slot[r0_raw : r0_raw + cnt].to(torch.long)
                gr_e = gate_f[src_e * K_slots + sl_e]
                x_pad_col[r0_pad : r0_pad + cnt] = torch.where(gr_e[:, None] == 0.0, torch.zeros_like(xe), xe)
            else:
                x_pad_col[r0_pad : r0_pad + cnt] = xe
    q_row, s_row = quantize_mxfp8_2d_ref(x_pad) if need_row else (None, None)
    q_col_t, s_col = (
        quantize_mxfp8_expert_major_2d2d_ref(x_pad_col, meta.starts_pad, meta.counts_pad)
        if (need_col and x_pad_col is not None)
        else (None, None)
    )
    return q_row, s_row, q_col_t, s_col


def _swiglu_mxfp8_padded(h_pad: torch.Tensor, meta: _PaddedRouteMeta) -> tuple[torch.Tensor, torch.Tensor]:
    Rp, two_f = h_pad.shape
    Fdim = two_f // 2
    dev = h_pad.device
    nf = _ceil_div(Fdim, 128)
    P_max = Rp // 128
    if Rp == 0:
        return (
            torch.empty((0, Fdim), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0, nf * 4), device=dev, dtype=torch.float8_e8m0fnu),
        )
    if _HAS_TRITON and h_pad.is_cuda:
        a_q = torch.empty((Rp, Fdim), device=dev, dtype=torch.float8_e4m3fn)
        s_a_u8 = torch.empty((Rp, nf * 4), device=dev, dtype=torch.uint8)
        ck = _swiglu_mxfp8_padded_kernel[(P_max * 4, nf)](
            h_pad, meta.tile_e, meta.tile_valid, a_q, s_a_u8.view(-1).view(torch.uint32),
            Fdim, nf, h_pad.stride(0), num_warps=4,
        )
        _record_compiled(("swiglu_mxfp8", Fdim), ck, dev)
        return a_q, s_a_u8.view(torch.float8_e8m0fnu)
    # CPU reference (respecting valid mask so tail padding stays 0)
    a_pad = torch.zeros((Rp, Fdim), device=dev, dtype=torch.float32)
    c_l, sp_l = meta.counts.tolist(), meta.starts_pad.tolist()
    for e in range(len(c_l)):
        cnt = c_l[e]
        if cnt <= 0:
            continue
        r0 = sp_l[e]
        g = h_pad[r0 : r0 + cnt, :Fdim].float()
        u = h_pad[r0 : r0 + cnt, Fdim:].float()
        a_pad[r0 : r0 + cnt] = F.silu(g) * u
    return quantize_mxfp8_2d_ref(a_pad)


def _quantize_padded_2d_mxfp8(
    x_pad: torch.Tensor, meta: _PaddedRouteMeta, *, need_row: bool, need_col: bool
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    Rp, C = x_pad.shape
    dev = x_pad.device
    nc = _ceil_div(C, 128)
    P_max = Rp // 128
    if _HAS_TRITON and x_pad.is_cuda and Rp > 0:
        q_row = torch.empty((Rp, C), device=dev, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        s_row_u8 = torch.empty((Rp, nc * 4), device=dev, dtype=torch.uint8) if need_row else torch.empty((0,), device=dev, dtype=torch.uint8)
        q_col_t = torch.empty((C, Rp), device=dev, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        s_col_u8 = torch.empty((nc * 128, Rp // 32), device=dev, dtype=torch.uint8) if need_col else torch.empty((0,), device=dev, dtype=torch.uint8)
        sr_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
        ck = _mxfp8_quant_padded_2d_kernel[(P_max * 4, nc)](
            x_pad, meta.tile_e, meta.tile_valid, meta.tile_local_t,
            meta.starts_pad, meta.counts_pad,
            q_row if need_row else q_col_t, sr_u32,
            q_col_t if need_col else q_row, s_col_u8.view(-1) if need_col else s_row_u8.view(-1),
            C, Rp, nc, x_pad.stride(0),
            NEED_ROW=need_row, NEED_COL=need_col, num_warps=4,
        )
        _record_compiled(("mxfp8_padded_2d", need_row, need_col), ck, dev)
        return (
            q_row if need_row else None,
            s_row_u8.view(torch.float8_e8m0fnu) if need_row else None,
            q_col_t if need_col else None,
            s_col_u8.view(torch.float8_e8m0fnu) if need_col else None,
        )
    q_row, s_row = quantize_mxfp8_2d_ref(x_pad) if need_row else (None, None)
    q_col_t, s_col = (
        quantize_mxfp8_expert_major_2d2d_ref(x_pad, meta.starts_pad, meta.counts_pad)
        if need_col
        else (None, None)
    )
    return q_row, s_row, q_col_t, s_col


def _act_bwd_direct_bf16_padded(
    h_pad: torch.Tensor,
    dau_pad: torch.Tensor,
    gate: torch.Tensor,
    meta: _PaddedRouteMeta,
    *,
    track_amax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    S, K_slots = gate.shape
    Rp, two_f = h_pad.shape
    Fdim = two_f // 2
    E = int(meta.counts.shape[0])
    dev = h_pad.device
    dh_bf16 = torch.zeros((Rp, two_f), device=dev, dtype=torch.bfloat16)
    aw_bf16 = torch.zeros((Rp, Fdim), device=dev, dtype=torch.bfloat16)
    dgate_out = torch.zeros((S * K_slots,), device=dev, dtype=torch.float32)
    dh_am = torch.zeros((E,), device=dev, dtype=torch.int32) if track_amax else torch.empty((1,), device=dev, dtype=torch.int32)
    aw_am = torch.zeros((E,), device=dev, dtype=torch.int32) if track_amax else torch.empty((1,), device=dev, dtype=torch.int32)
    if Rp == 0 or E == 0:
        return dh_bf16, aw_bf16, dgate_out.view(S, K_slots), (dh_am if track_amax else None), (aw_am if track_amax else None)
    if _HAS_TRITON and h_pad.is_cuda:
        P_max = Rp // 128
        ck = _act_bwd_direct_bf16_padded_kernel[(P_max * 4,)](
            h_pad, dau_pad, meta.src, meta.slot, gate.reshape(-1).contiguous(),
            meta.tile_e, meta.tile_r_raw, meta.tile_valid,
            dh_bf16, aw_bf16, dgate_out, dh_am, aw_am,
            S, Fdim, K_slots, h_pad.stride(0), dau_pad.stride(0),
            BLOCK_F=64, TRACK_AMAX=track_amax, num_warps=8,
        )
        _record_compiled(("act_bwd_bf16_padded", track_amax), ck, dev)
        return dh_bf16, aw_bf16, dgate_out.view(S, K_slots), (dh_am if track_amax else None), (aw_am if track_amax else None)
    # CPU reference
    gate_f = gate.reshape(-1).float()
    sr_l, c_l, sp_l = meta.starts_raw.tolist(), meta.counts.tolist(), meta.starts_pad.tolist()
    dh_am_f = torch.zeros((E,), device=dev, dtype=torch.float32)
    aw_am_f = torch.zeros((E,), device=dev, dtype=torch.float32)
    for e in range(E):
        cnt = c_l[e]
        if cnt <= 0:
            continue
        r0_raw, r0_pad = sr_l[e], sp_l[e]
        src_e = meta.src[r0_raw : r0_raw + cnt].to(torch.long)
        sl_e = meta.slot[r0_raw : r0_raw + cnt].to(torch.long)
        g_idx = src_e * K_slots + sl_e
        gr = gate_f[g_idx]
        g = h_pad[r0_pad : r0_pad + cnt, :Fdim].float()
        u = h_pad[r0_pad : r0_pad + cnt, Fdim:].float()
        dau = dau_pad[r0_pad : r0_pad + cnt].float()
        s = torch.sigmoid(g)
        silu = g * s
        a_rnd = (silu * u).to(torch.bfloat16).float()
        dgate_e = torch.where((a_rnd != 0.0) & (dau != 0.0), dau * a_rnd, torch.zeros_like(dau)).sum(dim=1)
        dgate_out[g_idx] = dgate_e
        gr0 = gr[:, None] == 0.0
        da = torch.where(gr0, torch.zeros_like(dau), dau * gr[:, None])
        fg = u * (s * (1.0 + g * (1.0 - s)))
        dg = torch.where((da == 0.0) | (fg == 0.0), torch.zeros_like(da), da * fg)
        du = torch.where((da == 0.0) | (silu == 0.0), torch.zeros_like(da), da * silu)
        aw = torch.where(gr0 | (a_rnd == 0.0), torch.zeros_like(a_rnd), a_rnd * gr[:, None])
        dh_bf16[r0_pad : r0_pad + cnt, :Fdim] = dg.to(torch.bfloat16)
        dh_bf16[r0_pad : r0_pad + cnt, Fdim:] = du.to(torch.bfloat16)
        aw_bf16[r0_pad : r0_pad + cnt] = aw.to(torch.bfloat16)
        if track_amax:
            dh_am_f[e] = max(float(dg.abs().max().item()), float(du.abs().max().item()))
            aw_am_f[e] = float(aw.abs().max().item())
    if track_amax:
        dh_am = dh_am_f.view(torch.int32)
        aw_am = aw_am_f.view(torch.int32)
    return dh_bf16, aw_bf16, dgate_out.view(S, K_slots), (dh_am if track_amax else None), (aw_am if track_amax else None)


def _quantize_weights_nvfp4_3d(
    w: torch.Tensor, *, need_row: bool, need_col: bool, round_fp32: bool = True
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Quantize `[E, N, K]` expert weights -> `(s_glob_e, w_row_q, sw_row, w_col_t_q, sw_col)`."""
    wc = w.contiguous()
    E, N, K = wc.shape
    dev = wc.device
    w_eff = wc.to(torch.bfloat16) if (round_fp32 and wc.dtype == torch.float32) else wc
    w_amax = w_eff.abs().amax(dim=(1, 2)).float() if (E > 0 and N > 0 and K > 0) else torch.zeros((E,), device=dev, dtype=torch.float32)
    s_glob = torch.clamp(w_amax / NVFP4_MAX_PRODUCT, min=1e-12).contiguous()

    nn128, nk64 = _ceil_div(N, 128), _ceil_div(K, 64)
    nk128, nn64 = _ceil_div(K, 128), _ceil_div(N, 64)
    if _HAS_TRITON and wc.is_cuda and E > 0:
        use_ptx = _is_blackwell_cuda(dev)
        q_row_u16 = torch.empty((E, N, K // 4), device=dev, dtype=torch.uint16) if need_row else torch.empty((0,), device=dev, dtype=torch.uint16)
        s_row_u8 = torch.empty((E, nn128 * 128 * nk64 * 4), device=dev, dtype=torch.uint8) if need_row else torch.empty((0,), device=dev, dtype=torch.uint8)
        q_col_u16 = torch.empty((E, K, N // 4), device=dev, dtype=torch.uint16) if need_col else torch.empty((0,), device=dev, dtype=torch.uint16)
        s_col_u8 = torch.empty((E, nk128 * 128 * nn64 * 4), device=dev, dtype=torch.uint8) if need_col else torch.empty((0,), device=dev, dtype=torch.uint8)
        g_n64 = max(nn128 * 2 if need_row else 0, nn64 if need_col else 0)
        g_k64 = max(nk64 if need_row else 0, nk128 * 2 if need_col else 0)
        ck = _nvfp4_quant_weights_3d_kernel[(g_n64, g_k64, E)](
            wc, s_glob,
            q_row_u16 if need_row else q_col_u16,
            s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32),
            q_col_u16 if need_col else q_row_u16,
            s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u8.view(-1).view(torch.uint32),
            N, K, nn128, nk64, nk128, nn64,
            NEED_ROW=need_row, NEED_COL=need_col, USE_PTX=use_ptx, ROUND_FP32=round_fp32, num_warps=4,
        )
        _record_compiled(("nvfp4_w3d", need_row, need_col, use_ptx, str(wc.dtype)), ck, dev)
        return (
            s_glob,
            q_row_u16.view(torch.uint8).view(E, N, K // 2).view(torch.float4_e2m1fn_x2) if need_row else None,
            s_row_u8.view(torch.float8_e4m3fn) if need_row else None,
            q_col_u16.view(torch.uint8).view(E, K, N // 2).view(torch.float4_e2m1fn_x2) if need_col else None,
            s_col_u8.view(torch.float8_e4m3fn) if need_col else None,
        )
    # CPU reference
    q_row_l, s_row_l, q_col_l, s_col_l = [], [], [], []
    for e in range(E):
        if need_row:
            qr, sr = quantize_nvfp4_2d_ref(wc[e], s_glob[e], round_fp32=round_fp32)
            q_row_l.append(qr)
            s_row_l.append(sr.reshape(-1))
        if need_col:
            qc, sc = quantize_nvfp4_2d_ref(wc[e].t().contiguous(), s_glob[e], round_fp32=round_fp32)
            q_col_l.append(qc)
            s_col_l.append(sc.reshape(-1))
    return (
        s_glob,
        torch.stack(q_row_l, dim=0) if need_row else None,
        torch.stack(s_row_l, dim=0) if need_row else None,
        torch.stack(q_col_l, dim=0) if need_col else None,
        torch.stack(s_col_l, dim=0) if need_col else None,
    )


def _quantize_nvfp4_padded(
    x: torch.Tensor,
    meta: _PaddedRouteMeta,
    s_glob_e: torch.Tensor,
    *,
    gather_mode: bool,
    need_row: bool,
    need_col: bool,
    gate: torch.Tensor | None = None,
    mask_zero_gate_col: bool = False,
    use_sr_row: bool = False,
    use_sr_col: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    xc = x.contiguous()
    S, C = xc.shape
    Rp = meta.R_pad_alloc
    dev = xc.device
    nc64 = _ceil_div(C, 64)
    nc128 = _ceil_div(C, 128)
    P_max = Rp // 128
    if Rp == 0:
        return (
            torch.empty((0, C // 2), device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2) if need_row else None,
            torch.empty((0, nc64 * 4), device=dev, dtype=torch.float8_e4m3fn) if need_row else None,
            torch.empty((C, 0), device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2) if need_col else None,
            torch.empty((nc128 * 128, 0), device=dev, dtype=torch.float8_e4m3fn) if need_col else None,
        )
    sr_seed = _next_sr_seed() if (use_sr_row or use_sr_col) else 0
    if _HAS_TRITON and xc.is_cuda:
        use_ptx = _is_blackwell_cuda(dev)
        q_row_u16 = torch.empty((Rp, C // 4), device=dev, dtype=torch.uint16) if need_row else torch.empty((0,), device=dev, dtype=torch.uint16)
        s_row_u8 = torch.empty((Rp, nc64 * 4), device=dev, dtype=torch.uint8) if need_row else torch.empty((0,), device=dev, dtype=torch.uint8)
        q_col_u16 = torch.empty((C, Rp // 4), device=dev, dtype=torch.uint16) if need_col else torch.empty((0,), device=dev, dtype=torch.uint16)
        # Zero-init s_col only when C % 128 != 0 (odd nc64); for Walnut 384/512/768 nc64 is even -> empty!
        if need_col:
            s_col_u8 = (
                torch.empty((nc128 * 128, Rp // 16), device=dev, dtype=torch.uint8)
                if (C % 128 == 0)
                else torch.zeros((nc128 * 128, Rp // 16), device=dev, dtype=torch.uint8)
            )
        else:
            s_col_u8 = torch.empty((0,), device=dev, dtype=torch.uint8)
        K_slots = gate.shape[1] if gate is not None else 1
        gate_arg = gate.reshape(-1).contiguous() if gate is not None else meta.slot
        g_c64 = nc128 * 2 if (need_col and C % 128 != 0) else nc64
        ck = _gather_nvfp4_padded_kernel[(P_max * 2, g_c64)](
            xc, meta.src, meta.slot, gate_arg, s_glob_e,
            meta.tile_e, meta.tile_r_raw, meta.tile_valid, meta.tile_local_t,
            meta.starts_pad, meta.counts_pad,
            q_row_u16 if need_row else q_col_u16,
            s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32),
            q_col_u16 if need_col else q_row_u16,
            s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u8.view(-1).view(torch.uint32),
            S, C, Rp, K_slots, nc64, nc128, xc.stride(0), sr_seed,
            NEED_ROW=need_row, NEED_COL=need_col, MASK_ZERO_GATE_COL=mask_zero_gate_col,
            USE_SR_ROW=use_sr_row, USE_SR_COL=use_sr_col, USE_PTX=use_ptx,
            GATHER_MODE=gather_mode, num_warps=8,
        )
        _record_compiled(("nvfp4_padded", gather_mode, need_row, need_col, use_sr_row, use_sr_col, use_ptx), ck, dev)
        return (
            q_row_u16.view(torch.uint8).view(Rp, C // 2).view(torch.float4_e2m1fn_x2) if need_row else None,
            s_row_u8.view(torch.float8_e4m3fn) if need_row else None,
            q_col_u16.view(torch.uint8).view(C, Rp // 2).view(torch.float4_e2m1fn_x2) if need_col else None,
            s_col_u8.view(torch.float8_e4m3fn) if need_col else None,
        )
    # CPU reference
    if gather_mode:
        x_pad = torch.zeros((Rp, C), device=dev, dtype=torch.float32)
        x_pad_col = torch.zeros((Rp, C), device=dev, dtype=torch.float32) if need_col else None
        gate_f = gate.reshape(-1).float() if (gate is not None and mask_zero_gate_col) else None
        K_slots = gate.shape[1] if gate is not None else 1
        sr_l, c_l, sp_l = meta.starts_raw.tolist(), meta.counts.tolist(), meta.starts_pad.tolist()
        for e in range(len(sr_l)):
            cnt = c_l[e]
            if cnt <= 0:
                continue
            r0_raw, r0_pad = sr_l[e], sp_l[e]
            src_e = meta.src[r0_raw : r0_raw + cnt].to(torch.long)
            xe = xc.index_select(0, src_e).float()
            x_pad[r0_pad : r0_pad + cnt] = xe
            if need_col and x_pad_col is not None:
                if gate_f is not None:
                    sl_e = meta.slot[r0_raw : r0_raw + cnt].to(torch.long)
                    gr_e = gate_f[src_e * K_slots + sl_e]
                    x_pad_col[r0_pad : r0_pad + cnt] = torch.where(gr_e[:, None] == 0.0, torch.zeros_like(xe), xe)
                else:
                    x_pad_col[r0_pad : r0_pad + cnt] = xe
    else:
        x_pad = xc.float()
        x_pad_col = x_pad
    q_row, s_row = None, None
    if need_row:
        q_row = torch.zeros((Rp, C // 2), device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        s_row_u8 = torch.zeros((Rp, nc64 * 4), device=dev, dtype=torch.uint8)
        sp_l, cp_l = meta.starts_pad.tolist(), meta.counts_pad.tolist()
        for e in range(len(sp_l)):
            r0, m_e = sp_l[e], cp_l[e]
            if m_e <= 0:
                continue
            qe, se = quantize_nvfp4_2d_ref(x_pad[r0 : r0 + m_e], s_glob_e[e], use_sr=use_sr_row, sr_seed=sr_seed + e)
            q_row.view(torch.uint8)[r0 : r0 + m_e] = qe.view(torch.uint8)
            s_row_u8[r0 : r0 + m_e] = se.view(torch.uint8)
        s_row = s_row_u8.view(torch.float8_e4m3fn)
    q_col_t, s_col = (
        quantize_nvfp4_expert_major_2d2d_ref(
            x_pad_col, meta.starts_pad, meta.counts_pad, s_glob_e, use_sr=use_sr_col, sr_seed=sr_seed ^ 0x5A5A5A5A
        )
        if (need_col and x_pad_col is not None)
        else (None, None)
    )
    return q_row, s_row, q_col_t, s_col


def _swiglu_nvfp4_padded(
    h_pad: torch.Tensor, meta: _PaddedRouteMeta
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-expert `s_glob_a[E]` + fused SwiGLU->NVFP4 (`a_q`, `s_a_blk`, `s_a_glob`)."""
    Rp, two_f = h_pad.shape
    Fdim = two_f // 2
    E = int(meta.counts.shape[0])
    dev = h_pad.device
    nf64 = _ceil_div(Fdim, 64)
    P_max = Rp // 128
    if Rp == 0 or E == 0:
        return (
            torch.empty((0, Fdim // 2), device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
            torch.empty((0, nf64 * 4), device=dev, dtype=torch.float8_e4m3fn),
            torch.full((E,), 1e-12, device=dev, dtype=torch.float32),
        )
    if _HAS_TRITON and h_pad.is_cuda:
        use_ptx = _is_blackwell_cuda(dev)
        am_i32 = torch.zeros((E,), device=dev, dtype=torch.int32)
        ck1 = _swiglu_expert_amax_kernel[(P_max * 4,)](
            h_pad, meta.tile_e, meta.tile_valid, am_i32, Fdim, h_pad.stride(0), BLOCK_F=128, num_warps=4,
        )
        _record_compiled(("swiglu_expert_amax",), ck1, dev)
        s_glob = torch.clamp(am_i32.view(torch.float32) / NVFP4_MAX_PRODUCT, min=1e-12).contiguous()
        a_q_u16 = torch.empty((Rp, Fdim // 4), device=dev, dtype=torch.uint16)
        s_a_u8 = torch.empty((Rp, nf64 * 4), device=dev, dtype=torch.uint8)
        ck2 = _swiglu_nvfp4_padded_kernel[(P_max * 2, nf64)](
            h_pad, s_glob, meta.tile_e, meta.tile_valid,
            a_q_u16, s_a_u8.view(-1).view(torch.uint32),
            Fdim, nf64, h_pad.stride(0), USE_PTX=use_ptx, num_warps=4,
        )
        _record_compiled(("swiglu_nvfp4", use_ptx), ck2, dev)
        return (
            a_q_u16.view(torch.uint8).view(Rp, Fdim // 2).view(torch.float4_e2m1fn_x2),
            s_a_u8.view(torch.float8_e4m3fn),
            s_glob,
        )
    # CPU reference
    a_pad = torch.zeros((Rp, Fdim), device=dev, dtype=torch.float32)
    s_glob = torch.full((E,), 1e-12, device=dev, dtype=torch.float32)
    c_l, sp_l = meta.counts.tolist(), meta.starts_pad.tolist()
    for e in range(E):
        cnt = c_l[e]
        if cnt <= 0:
            continue
        r0 = sp_l[e]
        ae = F.silu(h_pad[r0 : r0 + cnt, :Fdim].float()) * h_pad[r0 : r0 + cnt, Fdim:].float()
        a_pad[r0 : r0 + cnt] = ae
        s_glob[e] = max(float(ae.abs().max().item()) / NVFP4_MAX_PRODUCT, 1e-12)
    a_q, s_a, _, _ = _quantize_nvfp4_padded(
        a_pad, meta, s_glob, gather_mode=False, need_row=True, need_col=False
    )
    assert a_q is not None and s_a is not None
    return a_q, s_a, s_glob


def _gather_bf16_unpadded(x: torch.Tensor, meta: _PaddedRouteMeta) -> torch.Tensor:
    xc = x.contiguous()
    S, C = xc.shape
    R = meta.R_raw
    if R == 0:
        return xc.new_empty((0, C))
    if _HAS_TRITON and xc.is_cuda:
        out = torch.empty((R, C), device=xc.device, dtype=xc.dtype)
        BR, BC = 32, 128
        ck = _gather_bf16_kernel[(_ceil_div(R, BR), _ceil_div(C, BC))](
            xc, meta.src, out, S, R, C, xc.stride(0), out.stride(0), BLOCK_R=BR, BLOCK_C=BC, num_warps=4,
        )
        _record_compiled(("gather_bf16", str(xc.dtype)), ck, xc.device)
        return out
    return xc.index_select(0, meta.src.to(torch.long))


def _safe_finite_amax(t: torch.Tensor) -> torch.Tensor:
    """Compute finite-only `max|t|` scalar float32 tensor (immune to `inf`/`nan` on zero-gate rows)."""
    if t.numel() == 0:
        return torch.zeros((), device=t.device, dtype=torch.float32)
    fin = torch.where(torch.isfinite(t), t.abs(), torch.zeros_like(t))
    return fin.amax().float()


def _gather_bf16_padded(
    x: torch.Tensor,
    meta: _PaddedRouteMeta,
    *,
    gate: torch.Tensor | None = None,
    mask_zero_gate: bool = False,
) -> torch.Tensor:
    """Gather `x [S, C]` into 128-row-padded `[R_pad_alloc, C]` BF16 with exact `0.0` tail rows."""
    xc = x.to(torch.bfloat16).contiguous()
    S, C = xc.shape
    Rp = meta.R_pad_alloc
    dev = xc.device
    if meta.align == 1:
        raw = _gather_bf16_unpadded(xc, meta)
        if mask_zero_gate and gate is not None:
            gr = gate.reshape(-1).index_select(0, meta.perm)
            raw = torch.where((gr == 0.0)[:, None], torch.zeros_like(raw), raw)
        return raw
    if Rp == 0 or meta.R_raw == 0:
        return torch.zeros((Rp, C), device=dev, dtype=torch.bfloat16)
    if _HAS_TRITON and xc.is_cuda and meta.tile_e is not None:
        out = torch.zeros((Rp, C), device=dev, dtype=torch.bfloat16)
        P_max = Rp // 128
        BC = 128
        K_slots = gate.shape[1] if gate is not None else 1
        gate_arg = gate.reshape(-1).contiguous() if gate is not None else meta.slot
        ck = _gather_bf16_padded_kernel[(P_max * 4, _ceil_div(C, BC))](
            xc, meta.src, meta.slot, gate_arg,
            meta.tile_e, meta.tile_r_raw, meta.tile_valid, out,
            S, C, K_slots, xc.stride(0), out.stride(0),
            MASK_ZERO_GATE=bool(mask_zero_gate and gate is not None), BLOCK_C=BC, num_warps=4,
        )
        _record_compiled(("gather_bf16_padded", bool(mask_zero_gate and gate is not None)), ck, dev)
        return out
    # Exact CPU / fallback path (sentinel-safe, zero overwrite risk!)
    out = torch.zeros((Rp, C), device=dev, dtype=torch.bfloat16)
    gate_f = gate.reshape(-1).float() if (gate is not None and mask_zero_gate) else None
    K_slots = gate.shape[1] if gate is not None else 1
    sr_l, c_l, sp_l = meta.starts_raw.tolist(), meta.counts.tolist(), meta.starts_pad.tolist()
    for e in range(len(sr_l)):
        cnt = c_l[e]
        if cnt <= 0:
            continue
        r0_raw, r0_pad = sr_l[e], sp_l[e]
        src_e = meta.src[r0_raw : r0_raw + cnt].to(torch.long)
        xe = xc.index_select(0, src_e)
        if gate_f is not None:
            sl_e = meta.slot[r0_raw : r0_raw + cnt].to(torch.long)
            gr_e = gate_f[src_e * K_slots + sl_e]
            xe = torch.where((gr_e == 0.0)[:, None], torch.zeros_like(xe), xe)
        out[r0_pad : r0_pad + cnt] = xe
    return out


# =============================================================================
# 7. Unified Autograd Engine Supporting All 4 Recipes + Hybrid `dw_recipe`
# =============================================================================


@dataclass(frozen=True)
class ScaledGroupedMoEConfig:
    """Configuration for Blackwell `sm_103` scaled grouped MoE expert FFN."""

    recipe: RecipeName = "mxfp8"
    dw_recipe: DWRecipeName = "same"
    use_bwd_sr: bool = True
    fp8_eval: bool = False
    min_tokens: int = 128
    use_native_rowwise: Literal["auto", "native", "triton"] = "auto"

    def resolved_dw_recipe(self) -> RecipeName:
        return self.recipe if self.dw_recipe == "same" else self.dw_recipe  # type: ignore[return-value]


def _resolve_native_rowwise(device: torch.device, mode: str) -> bool:
    if not device.type == "cuda":
        return False
    if mode == "triton":
        return False
    if mode == "native":
        return True
    caps = probe_scaled_grouped_mm_capabilities(device)
    return bool(caps.get("rowwise_fp8", {}).get("2d3d_bf16", False))


def _resolve_nvfp4_swizzle_len(device: torch.device) -> int:
    if device.type != "cuda":
        return 2
    caps = probe_scaled_grouped_mm_capabilities(device)
    return int(caps.get("nvfp4", {}).get("swizzle_len", 2))


def _rowwise_quant_w3d(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    wc = w.contiguous()
    E, N, K = wc.shape
    if _HAS_TRITON and wc.is_cuda and E > 0 and K <= 2048:
        q = torch.empty((E, N, K), device=wc.device, dtype=torch.float8_e4m3fn)
        s = torch.empty((E, N), device=wc.device, dtype=torch.float32)
        BK = _next_pow2(K)
        BN = 8 if BK <= 1024 else 4
        ck = _rowwise_fp8_quant_weights_3d_kernel[(_ceil_div(N, BN), E)](
            wc, q, s, N, K, BLOCK_N=BN, BLOCK_K=BK, num_warps=4,
        )
        _record_compiled(("rowwise_w3d", BN, BK), ck, wc.device)
        return q, s
    wf = wc.float()
    s = torch.clamp(wf.abs().amax(dim=-1) / FP8_E4M3_MAX, min=1e-12)
    q = torch.clamp(wf / s.unsqueeze(-1), -FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), s.contiguous()


def _gather_rowwise_fp8(
    x: torch.Tensor,
    meta: _PaddedRouteMeta,
    *,
    gate: torch.Tensor | None = None,
    mask_zero_gate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    S, C = xc.shape
    R = meta.R_raw
    if R == 0:
        return (
            torch.empty((0, C), device=xc.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=xc.device, dtype=torch.float32),
        )
    if _HAS_TRITON and xc.is_cuda and C <= 2048:
        q = torch.empty((R, C), device=xc.device, dtype=torch.float8_e4m3fn)
        s = torch.empty((R,), device=xc.device, dtype=torch.float32)
        BC = _next_pow2(C)
        BR = 8 if BC <= 1024 else 4
        K_slots = gate.shape[1] if gate is not None else 1
        gate_arg = gate.reshape(-1).contiguous() if gate is not None else meta.slot
        ck = _gather_rowwise_fp8_kernel[(_ceil_div(R, BR),)](
            xc, meta.src, meta.slot, gate_arg, q, s, S, R, C, K_slots, xc.stride(0),
            MASK_ZERO_GATE=mask_zero_gate, BLOCK_R=BR, BLOCK_C=BC, num_warps=4,
        )
        _record_compiled(("gather_rowwise_fp8", mask_zero_gate, BR, BC), ck, xc.device)
        return q, s
    xs = xc.index_select(0, meta.src.to(torch.long)).float()
    if mask_zero_gate and gate is not None:
        gr = gate.reshape(-1).index_select(0, meta.perm).float()
        xs = torch.where((gr == 0.0)[:, None], torch.zeros_like(xs), xs)
    s = torch.clamp(xs.abs().amax(dim=-1) / FP8_E4M3_MAX, min=1e-12)
    q = torch.clamp(xs / s[:, None], -FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), s.contiguous()


def _swiglu_rowwise_fp8(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    R, two_f = h.shape
    Fdim = two_f // 2
    if R == 0:
        return (
            torch.empty((0, Fdim), device=h.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=h.device, dtype=torch.float32),
        )
    if _HAS_TRITON and h.is_cuda and Fdim <= 2048:
        a_q = torch.empty((R, Fdim), device=h.device, dtype=torch.float8_e4m3fn)
        s_a = torch.empty((R,), device=h.device, dtype=torch.float32)
        BF = _next_pow2(Fdim)
        BR = 8 if BF <= 1024 else 4
        ck = _swiglu_rowwise_fp8_kernel[(_ceil_div(R, BR),)](
            h, a_q, s_a, R, Fdim, h.stride(0), BLOCK_R=BR, BLOCK_F=BF, num_warps=4,
        )
        _record_compiled(("swiglu_rowwise_fp8", BR, BF), ck, h.device)
        return a_q, s_a
    hf = h.float()
    a = F.silu(hf[:, :Fdim]) * hf[:, Fdim:]
    s = torch.clamp(a.abs().amax(dim=-1) / FP8_E4M3_MAX, min=1e-12)
    q = torch.clamp(a / s[:, None], -FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), s.contiguous()


def _per_expert_col_rowwise_fp8(
    x_2d: torch.Tensor, meta: _PaddedRouteMeta
) -> tuple[torch.Tensor, torch.Tensor]:
    R, C = x_2d.shape
    E = int(meta.counts.shape[0])
    if R == 0 or E == 0:
        return (
            torch.empty((C, R), device=x_2d.device, dtype=torch.float8_e4m3fn),
            torch.full((E, C), 1e-12, device=x_2d.device, dtype=torch.float32),
        )
    if _HAS_TRITON and x_2d.is_cuda:
        qt = torch.zeros((C, R), device=x_2d.device, dtype=torch.float8_e4m3fn)
        sc = torch.empty((E, C), device=x_2d.device, dtype=torch.float32)
        BR, BC = 32, 64
        ck = _per_expert_col_rowwise_fp8_kernel[(_ceil_div(C, BC), E)](
            x_2d.contiguous(), meta.starts_raw, meta.counts, qt, sc, R, C, x_2d.stride(0),
            BLOCK_R=BR, BLOCK_C=BC, num_warps=4,
        )
        _record_compiled(("per_expert_col_rowwise_fp8", BR, BC), ck, x_2d.device)
        return qt, sc
    qt = torch.zeros((C, R), device=x_2d.device, dtype=torch.float8_e4m3fn)
    sc = torch.full((E, C), 1e-12, device=x_2d.device, dtype=torch.float32)
    sr_l, c_l = meta.starts_raw.tolist(), meta.counts.tolist()
    for e in range(E):
        cnt = c_l[e]
        if cnt <= 0:
            continue
        r0 = sr_l[e]
        xe = x_2d[r0 : r0 + cnt].float()
        s_e = torch.clamp(xe.abs().amax(dim=0) / FP8_E4M3_MAX, min=1e-12)
        sc[e] = s_e
        qt[:, r0 : r0 + cnt] = torch.clamp(xe / s_e[None, :], -FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).t()
    return qt, sc


class _ScaledGroupedSwiGLUFn(torch.autograd.Function):
    """Unified autograd function supporting `bf16`, `rowwise_fp8`, `mxfp8`, `nvfp4` + hybrid `dw_recipe`."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,          # [S, Din]
        idx: torch.Tensor,        # [S, K] int32
        gate: torch.Tensor,       # [S, K] fp32
        w1: torch.Tensor,         # [E, 2F, Din]
        w2: torch.Tensor,         # [E, Dout, F]
        recipe: str,
        dw_recipe: str,
        use_bwd_sr: bool,
        use_native_rowwise_mode: str,
        need_bwd: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        S, K = idx.shape
        E, two_f, Din = w1.shape
        Fdim = two_f // 2
        Dout = w2.shape[1]
        out_dtype = x.dtype

        if S == 0 or K == 0 or E == 0:
            ctx.empty_fast = True
            ctx.shapes = (x.shape, gate.shape, w1.shape, w2.shape)
            ctx.dtypes = (x.dtype, gate.dtype, w1.dtype, w2.dtype)
            return x.new_zeros((S, Dout))

        ctx.empty_fast = False
        eff_dw = recipe if dw_recipe == "same" else dw_recipe
        align = 128 if (recipe in ("mxfp8", "nvfp4") or eff_dw in ("mxfp8", "nvfp4")) else 1

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            meta = build_padded_route_meta(idx, E, align=align)
            gate_f32 = gate.float().contiguous()

            if recipe == "bf16":
                xb = x.to(torch.bfloat16).contiguous()
                w1b = w1.to(torch.bfloat16).contiguous()
                w2b = w2.to(torch.bfloat16).contiguous()
                xs = _gather_bf16_unpadded(xb, meta) if align == 1 else _gather_bf16_padded(xb, meta)
                offs_use = meta.offs_raw if align == 1 else meta.offs_pad
                h = _bf16_gmm_2d3d(xs, w1b.transpose(1, 2), offs_use)
                if _HAS_TRITON and h.is_cuda and h.shape[0] > 0:
                    a = torch.empty((h.shape[0], Fdim), device=h.device, dtype=torch.bfloat16)
                    ck = _swiglu_fwd_bf16_kernel[(_ceil_div(h.shape[0], 16), _ceil_div(Fdim, 128))](
                        h, a, h.shape[0], Fdim, h.stride(0), a.stride(0), BLOCK_R=16, BLOCK_F=128, num_warps=4,
                    )
                    _record_compiled(("swiglu_fwd_bf16",), ck, h.device)
                else:
                    a = (F.silu(h[:, :Fdim].float()) * h[:, Fdim:].float()).to(torch.bfloat16)
                o = _bf16_gmm_2d3d(a, w2b.transpose(1, 2), offs_use)
                out = _combine_out(o, meta, idx, gate_f32, out_dtype)

            elif recipe == "rowwise_fp8":
                use_nat = _resolve_native_rowwise(x.device, use_native_rowwise_mode)
                tm = None if (use_nat or not x.is_cuda) else _build_unpadded_tile_map(meta.starts_raw, meta.counts, meta.R_raw, 128)
                xs_q, sx = _gather_rowwise_fp8(x, meta)
                w1_q, sw1 = _rowwise_quant_w3d(w1)
                h = _rowwise_fp8_gmm_2d3d(xs_q, sx, w1_q, sw1, meta.offs_raw, meta.starts_raw, meta.counts, use_native=use_nat, tile_map=tm)
                a_q, sa = _swiglu_rowwise_fp8(h)
                w2_q, sw2 = _rowwise_quant_w3d(w2)
                o = _rowwise_fp8_gmm_2d3d(a_q, sa, w2_q, sw2, meta.offs_raw, meta.starts_raw, meta.counts, use_native=use_nat, tile_map=tm)
                out = _combine_out(o, meta, idx, gate_f32, out_dtype)

            elif recipe == "mxfp8":
                xs_q, sx, _, _ = _gather_mxfp8_padded(x, meta, need_row=True, need_col=False)
                w1_q, sw1, _, _ = _quantize_weights_mxfp8_3d(w1, need_row=True, need_col=False)
                assert xs_q is not None and sx is not None and w1_q is not None and sw1 is not None
                h = _mxfp8_gmm_2d3d(xs_q, sx, w1_q.transpose(1, 2), sw1, meta.offs_pad)
                a_q, sa = _swiglu_mxfp8_padded(h, meta)
                w2_q, sw2, _, _ = _quantize_weights_mxfp8_3d(w2, need_row=True, need_col=False)
                assert w2_q is not None and sw2 is not None
                o = _mxfp8_gmm_2d3d(a_q, sa, w2_q.transpose(1, 2), sw2, meta.offs_pad)
                out = _combine_out(o, meta, idx, gate_f32, out_dtype)

            elif recipe == "nvfp4":
                sw_len = _resolve_nvfp4_swizzle_len(x.device)
                x_amax = _safe_finite_amax(x)
                sx_glob = torch.clamp(x_amax / NVFP4_MAX_PRODUCT, min=1e-12).expand(E).contiguous()
                xs_q, sx_blk, _, _ = _quantize_nvfp4_padded(
                    x, meta, sx_glob, gather_mode=True, need_row=True, need_col=False
                )
                sw1_glob, w1_q, sw1_blk, _, _ = _quantize_weights_nvfp4_3d(w1, need_row=True, need_col=False)
                assert xs_q is not None and sx_blk is not None and w1_q is not None and sw1_blk is not None
                h = _nvfp4_gmm_2d3d(
                    xs_q, sx_blk, sx_glob, w1_q.transpose(1, 2), sw1_blk, sw1_glob, meta.offs_pad, swizzle_len=sw_len
                )
                a_q, sa_blk, sa_glob = _swiglu_nvfp4_padded(h, meta)
                sw2_glob, w2_q, sw2_blk, _, _ = _quantize_weights_nvfp4_3d(w2, need_row=True, need_col=False)
                assert w2_q is not None and sw2_blk is not None
                o = _nvfp4_gmm_2d3d(
                    a_q, sa_blk, sa_glob, w2_q.transpose(1, 2), sw2_blk, sw2_glob, meta.offs_pad, swizzle_len=sw_len
                )
                out = _combine_out(o, meta, idx, gate_f32, out_dtype)

            else:
                raise ValueError(f"Unsupported recipe={recipe!r}")

        if need_bwd:
            ctx.save_for_backward(
                x, idx, gate_f32, w1, w2, h,
                meta.perm, meta.src, meta.slot, meta.inv,
                meta.counts, meta.offs_raw, meta.starts_raw,
                meta.counts_pad, meta.offs_pad, meta.starts_pad, meta.shift_e1,
                meta.tile_e if meta.tile_e is not None else meta.counts,
                meta.tile_r_raw if meta.tile_r_raw is not None else meta.counts,
                meta.tile_valid if meta.tile_valid is not None else meta.counts,
                meta.tile_local_t if meta.tile_local_t is not None else meta.counts,
            )
            ctx.meta_scalars = (meta.R_raw, meta.R_pad_alloc, meta.align, meta.tile_e is not None)
            ctx.cfg = (recipe, eff_dw, bool(use_bwd_sr), use_native_rowwise_mode, gate.dtype)
        return out

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor | None):
        if dout is None:
            return (None,) * 10
        if ctx.empty_fast:
            xs, gs, w1s, w2s = ctx.shapes
            xd, gd, w1d, w2d = ctx.dtypes
            dev = dout.device
            return (
                torch.zeros(xs, device=dev, dtype=xd),
                None,
                torch.zeros(gs, device=dev, dtype=gd),
                torch.zeros(w1s, device=dev, dtype=w1d),
                torch.zeros(w2s, device=dev, dtype=w2d),
                None, None, None, None, None,
            )

        (
            x, idx, gate_f32, w1, w2, h,
            perm, src, slot, inv,
            counts, offs_raw, starts_raw,
            counts_pad, offs_pad, starts_pad, shift_e1,
            tile_e_t, tile_r_raw_t, tile_valid_t, tile_local_t_t,
        ) = ctx.saved_tensors
        R_raw, R_pad_alloc, align, has_tiles = ctx.meta_scalars
        recipe, eff_dw, use_bwd_sr, use_native_rowwise_mode, gate_orig_dtype = ctx.cfg

        meta = _PaddedRouteMeta(
            perm=perm, src=src, slot=slot, inv=inv,
            counts=counts, offs_raw=offs_raw, starts_raw=starts_raw,
            counts_pad=counts_pad, offs_pad=offs_pad, starts_pad=starts_pad, shift_e1=shift_e1,
            tile_e=tile_e_t if has_tiles else None,
            tile_r_raw=tile_r_raw_t if has_tiles else None,
            tile_valid=tile_valid_t if has_tiles else None,
            tile_local_t=tile_local_t_t if has_tiles else None,
            R_raw=R_raw, R_pad_alloc=R_pad_alloc, align=align,
        )

        S, K_slots = idx.shape
        E, two_f, Din = w1.shape
        Fdim = two_f // 2
        Dout = w2.shape[1]
        need_dx = bool(ctx.needs_input_grad[0])
        need_dgate = bool(ctx.needs_input_grad[2])
        need_dw1 = bool(ctx.needs_input_grad[3])
        need_dw2 = bool(ctx.needs_input_grad[4])

        dx = dgate = dw1 = dw2 = None

        with torch.amp.autocast(device_type=dout.device.type, enabled=False):
            dout_bf16 = dout.to(torch.bfloat16).contiguous()

            # -----------------------------------------------------------------
            # Path 1: BF16 Baseline (`F.grouped_mm` + 1-launch `act_bwd_direct`)
            # -----------------------------------------------------------------
            if recipe == "bf16":
                w1b = w1.to(torch.bfloat16).contiguous()
                w2b = w2.to(torch.bfloat16).contiguous()
                xb = x.to(torch.bfloat16).contiguous()
                dog = _gather_bf16_unpadded(dout_bf16, meta)
                dau = _bf16_gmm_2d3d(dog, w2b, meta.offs_raw)
                if _HAS_TRITON and h.is_cuda and R_raw > 0:
                    dh = torch.empty_like(h)
                    aw = torch.empty((R_raw, Fdim), device=h.device, dtype=torch.bfloat16)
                    dgate_out = torch.zeros((S * K_slots,), device=h.device, dtype=torch.float32)
                    ck = _act_bwd_direct_bf16_kernel[(_ceil_div(R_raw, 16),)](
                        h, dau, meta.src, meta.slot, gate_f32.reshape(-1),
                        dh, aw, dgate_out, S, R_raw, Fdim, K_slots, meta.offs_raw, E,
                        h.stride(0), dau.stride(0), dh.stride(0), aw.stride(0),
                        BLOCK_R=16, BLOCK_F=64, num_warps=4,
                    )
                    _record_compiled(("act_bwd_direct_bf16",), ck, h.device)
                    dgate = dgate_out.view(S, K_slots).to(gate_orig_dtype)
                else:
                    gr = gate_f32.reshape(-1).index_select(0, perm)
                    g = h[:, :Fdim].float()
                    u = h[:, Fdim:].float()
                    s_sig = torch.sigmoid(g)
                    silu = g * s_sig
                    a_rnd = (silu * u).to(torch.bfloat16).float()
                    nvalid = int(meta.offs_raw[-1].item()) if E > 0 else 0
                    active_r = torch.arange(R_raw, device=h.device) < nvalid
                    dau_f = dau.float()
                    dg_r = torch.where(active_r[:, None] & (a_rnd != 0.0) & (dau_f != 0.0), dau_f * a_rnd, torch.zeros_like(dau_f)).sum(dim=1)
                    dg_flat = dg_r.index_select(0, inv.to(torch.long))
                    dg_flat = torch.where(inv.to(torch.long) < nvalid, dg_flat, torch.zeros_like(dg_flat))
                    dgate = dg_flat.view(S, K_slots).to(gate_orig_dtype)
                    gr0 = (gr == 0.0)[:, None] | (~active_r[:, None])
                    da = torch.where(gr0, torch.zeros_like(dau_f), dau_f * gr[:, None])
                    fg = u * (s_sig * (1.0 + g * (1.0 - s_sig)))
                    dg_v = torch.where((da == 0.0) | (fg == 0.0), torch.zeros_like(da), da * fg)
                    du_v = torch.where((da == 0.0) | (silu == 0.0), torch.zeros_like(da), da * silu)
                    dh = torch.cat([dg_v, du_v], dim=-1).to(torch.bfloat16)
                    aw = torch.where(gr0 | (a_rnd == 0.0), torch.zeros_like(a_rnd), a_rnd * gr[:, None]).to(torch.bfloat16)

                if need_dw2:
                    gr = gate_f32.reshape(-1).index_select(0, perm)
                    dog_m = torch.where((gr == 0.0)[:, None], torch.zeros_like(dog), dog)
                    dw2 = _bf16_gmm_2d2d(dog_m.t(), aw, meta.offs_raw, meta.counts).to(w2.dtype)
                if need_dx:
                    dxs = _bf16_gmm_2d3d(dh, w1b, meta.offs_raw)
                    dx = _combine_out(dxs, meta, idx, None, x.dtype)
                if need_dw1:
                    xs = _gather_bf16_unpadded(xb, meta)
                    dw1 = _bf16_gmm_2d2d(dh.t(), xs, meta.offs_raw, meta.counts).to(w1.dtype)

            # -----------------------------------------------------------------
            # Path 2: RowWise FP8 (native `F.scaled_grouped_mm` or Triton sm_103)
            # -----------------------------------------------------------------
            elif recipe == "rowwise_fp8":
                use_nat = _resolve_native_rowwise(dout.device, use_native_rowwise_mode)
                tm = None if (use_nat or not dout.is_cuda) else _build_unpadded_tile_map(meta.starts_raw, meta.counts, R_raw, 128)
                dog_q, sdog = _gather_rowwise_fp8(dout_bf16, meta)
                w2t_q, sw2t = _rowwise_quant_w3d(w2.transpose(1, 2).contiguous())  # [E, F, Dout]
                dau = _rowwise_fp8_gmm_2d3d(dog_q, sdog, w2t_q, sw2t, meta.offs_raw, meta.starts_raw, meta.counts, use_native=use_nat, tile_map=tm)

                emit_bf16_dh = need_dw1
                if _HAS_TRITON and h.is_cuda and R_raw > 0 and Fdim <= 2048:
                    dh_q = torch.empty((R_raw, two_f), device=h.device, dtype=torch.float8_e4m3fn)
                    s_dh = torch.empty((R_raw,), device=h.device, dtype=torch.float32)
                    dh_bf16 = torch.empty((R_raw, two_f), device=h.device, dtype=torch.bfloat16) if emit_bf16_dh else torch.empty((1,), device=h.device, dtype=torch.bfloat16)
                    aw_bf16 = torch.empty((R_raw, Fdim), device=h.device, dtype=torch.bfloat16)
                    dgate_out = torch.zeros((S * K_slots,), device=h.device, dtype=torch.float32)
                    BF = _next_pow2(Fdim)
                    BR = 8 if BF <= 512 else 2
                    NW = 4 if BF <= 512 else 8
                    ck = _act_bwd_direct_rowwise_fp8_kernel[(_ceil_div(R_raw, BR),)](
                        h, dau, meta.src, meta.slot, gate_f32.reshape(-1),
                        dh_q, s_dh, dh_bf16, aw_bf16, dgate_out,
                        S, R_raw, Fdim, K_slots, meta.offs_raw, E,
                        h.stride(0), dau.stride(0),
                        EMIT_BF16_DH=emit_bf16_dh, BLOCK_R=BR, BLOCK_F=BF, num_warps=NW,
                    )
                    _record_compiled(("act_bwd_direct_rowwise_fp8", emit_bf16_dh, BR, BF), ck, h.device)
                    dgate = dgate_out.view(S, K_slots).to(gate_orig_dtype)
                else:
                    gr = gate_f32.reshape(-1).index_select(0, perm)
                    g, u = h[:, :Fdim].float(), h[:, Fdim:].float()
                    s_sig = torch.sigmoid(g)
                    silu = g * s_sig
                    a_rnd = (silu * u).to(torch.bfloat16).float()
                    nvalid = int(meta.offs_raw[-1].item()) if E > 0 else 0
                    active_r = torch.arange(R_raw, device=h.device) < nvalid
                    dau_f = dau.float()
                    dg_r = torch.where(active_r[:, None] & (a_rnd != 0.0) & (dau_f != 0.0), dau_f * a_rnd, torch.zeros_like(dau_f)).sum(dim=1)
                    dg_flat = dg_r.index_select(0, inv.to(torch.long))
                    dg_flat = torch.where(inv.to(torch.long) < nvalid, dg_flat, torch.zeros_like(dg_flat))
                    dgate = dg_flat.view(S, K_slots).to(gate_orig_dtype)
                    gr0 = (gr == 0.0)[:, None] | (~active_r[:, None])
                    da = torch.where(gr0, torch.zeros_like(dau_f), dau_f * gr[:, None])
                    dg_v = torch.where((da == 0.0) | ((u * s_sig * (1.0 + g * (1.0 - s_sig))) == 0.0), torch.zeros_like(da), da * (u * s_sig * (1.0 + g * (1.0 - s_sig))))
                    du_v = torch.where((da == 0.0) | (silu == 0.0), torch.zeros_like(da), da * silu)
                    dh_f = torch.cat([dg_v, du_v], dim=-1)
                    s_dh = torch.clamp(dh_f.abs().amax(dim=-1) / FP8_E4M3_MAX, min=1e-12)
                    dh_q = torch.clamp(dh_f / s_dh[:, None], -FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                    dh_bf16 = dh_f.to(torch.bfloat16)
                    aw_bf16 = torch.where(gr0 | (a_rnd == 0.0), torch.zeros_like(a_rnd), a_rnd * gr[:, None]).to(torch.bfloat16)

                if need_dx:
                    w1t_q, sw1t = _rowwise_quant_w3d(w1.transpose(1, 2).contiguous())  # [E, Din, 2F]
                    dxs = _rowwise_fp8_gmm_2d3d(dh_q, s_dh, w1t_q, sw1t, meta.offs_raw, meta.starts_raw, meta.counts, use_native=use_nat, tile_map=tm)
                    dx = _combine_out(dxs, meta, idx, None, x.dtype)

                if need_dw2:
                    dog_bf16 = _gather_bf16_unpadded(dout_bf16, meta)
                    gr = gate_f32.reshape(-1).index_select(0, perm)
                    dog_m = torch.where((gr == 0.0)[:, None], torch.zeros_like(dog_bf16), dog_bf16)
                    if eff_dw == "bf16":
                        dw2 = _bf16_gmm_2d2d(dog_m.t(), aw_bf16, meta.offs_raw, meta.counts).to(w2.dtype)
                    else:
                        dog_qt, sdog_c = _per_expert_col_rowwise_fp8(dog_m, meta)
                        aw_qt, saw_c = _per_expert_col_rowwise_fp8(aw_bf16, meta)
                        dw2 = _rowwise_fp8_gmm_2d2d(dog_qt, sdog_c, aw_qt, saw_c, meta.offs_raw, meta.starts_raw, meta.counts, use_native=use_nat).to(w2.dtype)

                if need_dw1:
                    xs_bf16 = _gather_bf16_unpadded(x.to(torch.bfloat16), meta)
                    if eff_dw == "bf16":
                        dw1 = _bf16_gmm_2d2d(dh_bf16.t(), xs_bf16, meta.offs_raw, meta.counts).to(w1.dtype)
                    else:
                        dh_qt, sdh_c = _per_expert_col_rowwise_fp8(dh_bf16, meta)
                        xs_qt, sxs_c = _per_expert_col_rowwise_fp8(xs_bf16, meta)
                        dw1 = _rowwise_fp8_gmm_2d2d(dh_qt, sdh_c, xs_qt, sxs_c, meta.offs_raw, meta.starts_raw, meta.counts, use_native=use_nat).to(w1.dtype)

            # -----------------------------------------------------------------
            # Path 3: MXFP8 (`F.scaled_grouped_mm` `BlockWise1x32`, `SWIZZLE_32_4_4`)
            # -----------------------------------------------------------------
            elif recipe == "mxfp8":
                dw_is_mxfp8 = (eff_dw == "mxfp8")
                dw_is_bf16 = (eff_dw == "bf16")
                dog_row_q, s_dog_row, dog_col_t, s_dog_col = _gather_mxfp8_padded(
                    dout_bf16, meta,
                    need_row=True,
                    need_col=(need_dw2 and dw_is_mxfp8),
                    gate=gate_f32,
                    mask_zero_gate_col=True,
                )
                _, _, w2_col_t, sw2_col = _quantize_weights_mxfp8_3d(w2, need_row=False, need_col=True)
                assert dog_row_q is not None and s_dog_row is not None and w2_col_t is not None and sw2_col is not None
                dau = _mxfp8_gmm_2d3d(dog_row_q, s_dog_row, w2_col_t.transpose(1, 2), sw2_col, meta.offs_pad)

                # Fused 1-launch `act_bwd_direct` + MXFP8 quant when F % 128 == 0 (Walnut F=384!)
                if _HAS_TRITON and h.is_cuda and R_pad_alloc > 0 and (Fdim % 128 == 0) and (dw_is_mxfp8 or dw_is_bf16):
                    nf = Fdim // 128
                    n2f = nf * 2
                    P_max = R_pad_alloc // 128
                    dh_row_q = torch.empty((R_pad_alloc, two_f), device=h.device, dtype=torch.float8_e4m3fn)
                    s_dh_row_u8 = torch.empty((R_pad_alloc, n2f * 4), device=h.device, dtype=torch.uint8)
                    dgate_out = torch.zeros((S * K_slots,), device=h.device, dtype=torch.float32)

                    if dw_is_mxfp8:
                        dh_col_t = torch.empty((two_f, R_pad_alloc), device=h.device, dtype=torch.float8_e4m3fn)
                        s_dh_col_u8 = torch.empty((n2f * 128, R_pad_alloc // 32), device=h.device, dtype=torch.uint8)
                        aw_col_t = torch.empty((Fdim, R_pad_alloc), device=h.device, dtype=torch.float8_e4m3fn)
                        s_aw_col_u8 = torch.empty((nf * 128, R_pad_alloc // 32), device=h.device, dtype=torch.uint8)
                        dh_bf16 = aw_bf16 = torch.empty((1,), device=h.device, dtype=torch.bfloat16)
                    else:
                        dh_col_t = aw_col_t = torch.empty((1,), device=h.device, dtype=torch.float8_e4m3fn)
                        s_dh_col_u8 = s_aw_col_u8 = torch.empty((1,), device=h.device, dtype=torch.uint8)
                        dh_bf16 = torch.zeros((R_pad_alloc, two_f), device=h.device, dtype=torch.bfloat16)
                        aw_bf16 = torch.zeros((R_pad_alloc, Fdim), device=h.device, dtype=torch.bfloat16)

                    ck = _act_bwd_direct_mxfp8_f128_kernel[(P_max * 4,)](
                        h, dau, meta.src, meta.slot, gate_f32.reshape(-1),
                        meta.tile_e, meta.tile_r_raw, meta.tile_valid, meta.tile_local_t,
                        meta.starts_pad, meta.counts_pad,
                        dh_row_q, s_dh_row_u8.view(-1),
                        dh_col_t, s_dh_col_u8.view(-1),
                        aw_col_t, s_aw_col_u8.view(-1),
                        dh_bf16, aw_bf16, dgate_out,
                        S, Fdim, R_pad_alloc, K_slots, nf, h.stride(0), dau.stride(0),
                        EMIT_COL_MXFP8=dw_is_mxfp8, EMIT_BF16_DW=dw_is_bf16, num_warps=8,
                    )
                    _record_compiled(("act_bwd_direct_mxfp8_f128", dw_is_mxfp8, dw_is_bf16), ck, h.device)
                    s_dh_row = s_dh_row_u8.view(torch.float8_e8m0fnu)
                    s_dh_col = s_dh_col_u8.view(torch.float8_e8m0fnu) if dw_is_mxfp8 else None
                    s_aw_col = s_aw_col_u8.view(torch.float8_e8m0fnu) if dw_is_mxfp8 else None
                    dgate = dgate_out.view(S, K_slots).to(gate_orig_dtype)
                else:
                    dh_bf16, aw_bf16, dgate_f, _, _ = _act_bwd_direct_bf16_padded(h, dau, gate_f32, meta, track_amax=False)
                    dgate = dgate_f.to(gate_orig_dtype)
                    dh_row_q, s_dh_row, dh_col_t, s_dh_col = _quantize_padded_2d_mxfp8(
                        dh_bf16, meta, need_row=need_dx, need_col=(need_dw1 and dw_is_mxfp8)
                    )
                    _, _, aw_col_t, s_aw_col = _quantize_padded_2d_mxfp8(
                        aw_bf16, meta, need_row=False, need_col=(need_dw2 and dw_is_mxfp8)
                    )

                if need_dx:
                    _, _, w1_col_t, sw1_col = _quantize_weights_mxfp8_3d(w1, need_row=False, need_col=True)
                    assert dh_row_q is not None and s_dh_row is not None and w1_col_t is not None and sw1_col is not None
                    dxs = _mxfp8_gmm_2d3d(dh_row_q, s_dh_row, w1_col_t.transpose(1, 2), sw1_col, meta.offs_pad)
                    dx = _combine_out(dxs, meta, idx, None, x.dtype)

                if need_dw2:
                    if dw_is_mxfp8:
                        assert dog_col_t is not None and s_dog_col is not None and aw_col_t is not None and s_aw_col is not None
                        dw2 = _mxfp8_gmm_2d2d(dog_col_t, s_dog_col, aw_col_t.t(), s_aw_col, meta.offs_pad, meta.counts).to(w2.dtype)
                    else:
                        dog_pad_bf16 = _gather_bf16_padded(dout_bf16, meta, gate=gate_f32, mask_zero_gate=True)
                        dw2 = _bf16_gmm_2d2d(dog_pad_bf16.t(), aw_bf16, meta.offs_pad, meta.counts).to(w2.dtype)

                if need_dw1:
                    if dw_is_mxfp8:
                        _, _, xs_col_t, s_xs_col = _gather_mxfp8_padded(x, meta, need_row=False, need_col=True)
                        assert dh_col_t is not None and s_dh_col is not None and xs_col_t is not None and s_xs_col is not None
                        dw1 = _mxfp8_gmm_2d2d(dh_col_t, s_dh_col, xs_col_t.t(), s_xs_col, meta.offs_pad, meta.counts).to(w1.dtype)
                    else:
                        xs_pad_bf16 = _gather_bf16_padded(x, meta)
                        dw1 = _bf16_gmm_2d2d(dh_bf16.t(), xs_pad_bf16, meta.offs_pad, meta.counts).to(w1.dtype)

            # -----------------------------------------------------------------
            # Path 4: NVFP4 (`F.scaled_grouped_mm` `[BlockWise1x16, TensorWise]`)
            # -----------------------------------------------------------------
            elif recipe == "nvfp4":
                sw_len = _resolve_nvfp4_swizzle_len(dout.device)
                dw_is_nvfp4 = (eff_dw == "nvfp4")
                dw_is_mxfp8 = (eff_dw == "mxfp8")

                dout_amax = _safe_finite_amax(dout_bf16)
                sdog_glob = torch.clamp(dout_amax / NVFP4_MAX_PRODUCT, min=1e-12).expand(E).contiguous()
                dog_row_q, s_dog_row, dog_col_t, s_dog_col = _quantize_nvfp4_padded(
                    dout_bf16, meta, sdog_glob,
                    gather_mode=True,
                    need_row=True,
                    need_col=(need_dw2 and dw_is_nvfp4),
                    gate=gate_f32,
                    mask_zero_gate_col=True,
                    use_sr_row=use_bwd_sr,
                    use_sr_col=use_bwd_sr,
                )
                sw2_glob, _, _, w2_col_t, sw2_col = _quantize_weights_nvfp4_3d(w2, need_row=False, need_col=True)
                assert dog_row_q is not None and s_dog_row is not None and w2_col_t is not None and sw2_col is not None
                dau = _nvfp4_gmm_2d3d(
                    dog_row_q, s_dog_row, sdog_glob,
                    w2_col_t.transpose(1, 2), sw2_col, sw2_glob,
                    meta.offs_pad, swizzle_len=sw_len,
                )

                dh_bf16, aw_bf16, dgate_f, dh_am_i32, aw_am_i32 = _act_bwd_direct_bf16_padded(
                    h, dau, gate_f32, meta, track_amax=True
                )
                dgate = dgate_f.to(gate_orig_dtype)
                assert dh_am_i32 is not None and aw_am_i32 is not None
                sdh_glob = torch.clamp(dh_am_i32.view(torch.float32) / NVFP4_MAX_PRODUCT, min=1e-12).contiguous()
                saw_glob = torch.clamp(aw_am_i32.view(torch.float32) / NVFP4_MAX_PRODUCT, min=1e-12).contiguous()

                dh_row_q, s_dh_row, dh_col_t, s_dh_col = _quantize_nvfp4_padded(
                    dh_bf16, meta, sdh_glob,
                    gather_mode=False,
                    need_row=need_dx,
                    need_col=(need_dw1 and dw_is_nvfp4),
                    use_sr_row=use_bwd_sr,
                    use_sr_col=use_bwd_sr,
                )

                if need_dx:
                    sw1_glob, _, _, w1_col_t, sw1_col = _quantize_weights_nvfp4_3d(w1, need_row=False, need_col=True)
                    assert dh_row_q is not None and s_dh_row is not None and w1_col_t is not None and sw1_col is not None
                    dxs = _nvfp4_gmm_2d3d(
                        dh_row_q, s_dh_row, sdh_glob,
                        w1_col_t.transpose(1, 2), sw1_col, sw1_glob,
                        meta.offs_pad, swizzle_len=sw_len,
                    )
                    dx = _combine_out(dxs, meta, idx, None, x.dtype)

                if need_dw2:
                    if dw_is_nvfp4:
                        _, _, aw_col_t, s_aw_col = _quantize_nvfp4_padded(
                            aw_bf16, meta, saw_glob,
                            gather_mode=False, need_row=False, need_col=True, use_sr_col=use_bwd_sr,
                        )
                        assert dog_col_t is not None and s_dog_col is not None and aw_col_t is not None and s_aw_col is not None
                        dw2 = _nvfp4_gmm_2d2d(
                            dog_col_t, s_dog_col, sdog_glob,
                            aw_col_t.t(), s_aw_col, saw_glob,
                            meta.offs_pad, meta.counts, swizzle_len=sw_len,
                        ).to(w2.dtype)
                    elif dw_is_mxfp8:
                        _, _, dog_mx_c, sdog_mx_c = _gather_mxfp8_padded(
                            dout_bf16, meta, need_row=False, need_col=True, gate=gate_f32, mask_zero_gate_col=True
                        )
                        _, _, aw_mx_c, saw_mx_c = _quantize_padded_2d_mxfp8(aw_bf16, meta, need_row=False, need_col=True)
                        assert dog_mx_c is not None and sdog_mx_c is not None and aw_mx_c is not None and saw_mx_c is not None
                        dw2 = _mxfp8_gmm_2d2d(dog_mx_c, sdog_mx_c, aw_mx_c.t(), saw_mx_c, meta.offs_pad, meta.counts).to(w2.dtype)
                    else:
                        dog_pad_bf16 = _gather_bf16_padded(dout_bf16, meta, gate=gate_f32, mask_zero_gate=True)
                        dw2 = _bf16_gmm_2d2d(dog_pad_bf16.t(), aw_bf16, meta.offs_pad, meta.counts).to(w2.dtype)

                if need_dw1:
                    if dw_is_nvfp4:
                        x_amax = _safe_finite_amax(x)
                        sx_glob = torch.clamp(x_amax / NVFP4_MAX_PRODUCT, min=1e-12).expand(E).contiguous()
                        _, _, xs_col_t, s_xs_col = _quantize_nvfp4_padded(
                            x, meta, sx_glob, gather_mode=True, need_row=False, need_col=True, use_sr_col=use_bwd_sr
                        )
                        assert dh_col_t is not None and s_dh_col is not None and xs_col_t is not None and s_xs_col is not None
                        dw1 = _nvfp4_gmm_2d2d(
                            dh_col_t, s_dh_col, sdh_glob,
                            xs_col_t.t(), s_xs_col, sx_glob,
                            meta.offs_pad, meta.counts, swizzle_len=sw_len,
                        ).to(w1.dtype)
                    elif dw_is_mxfp8:
                        _, _, dh_mx_c, sdh_mx_c = _quantize_padded_2d_mxfp8(dh_bf16, meta, need_row=False, need_col=True)
                        _, _, xs_mx_c, sxs_mx_c = _gather_mxfp8_padded(x, meta, need_row=False, need_col=True)
                        assert dh_mx_c is not None and sdh_mx_c is not None and xs_mx_c is not None and sxs_mx_c is not None
                        dw1 = _mxfp8_gmm_2d2d(dh_mx_c, sdh_mx_c, xs_mx_c.t(), sxs_mx_c, meta.offs_pad, meta.counts).to(w1.dtype)
                    else:
                        xs_pad_bf16 = _gather_bf16_padded(x, meta)
                        dw1 = _bf16_gmm_2d2d(dh_bf16.t(), xs_pad_bf16, meta.offs_pad, meta.counts).to(w1.dtype)

        return (
            dx if need_dx else None,
            None,
            dgate if need_dgate else None,
            dw1 if need_dw1 else None,
            dw2 if need_dw2 else None,
            None, None, None, None, None,
        )


def scaled_grouped_expert_ffn(
    x: torch.Tensor,
    idx: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    recipe: RecipeName = "mxfp8",
    dw_recipe: DWRecipeName = "same",
    use_bwd_sr: bool = True,
    use_native_rowwise: Literal["auto", "native", "triton"] = "auto",
) -> torch.Tensor:
    """Unified Blackwell `sm_103` scaled grouped SwiGLU expert FFN (`bf16`/`rowwise_fp8`/`mxfp8`/`nvfp4`).

    Args:
        x: `[S, Din]` routed group-token activations (`bf16`/`fp32`).
        idx: `[S, K]` `int32` flat expert IDs in `[0, E]` (`E` = optional zero-expert sentinel).
        gate: `[S, K]` routing weights (`fp32`/`bf16`).
        w1: `[E, 2F, Din]` SwiGLU `[gate | up]` master weights.
        w2: `[E, Dout, F]` SwiGLU down-projection master weights.
        recipe: Forward + `dX` recipe (`"bf16"`, `"rowwise_fp8"`, `"mxfp8"`, `"nvfp4"`).
        dw_recipe: Weight-gradient recipe (`"same"` or `"bf16"`/`"rowwise_fp8"`/`"mxfp8"`/`"nvfp4"`).
        use_bwd_sr: Enable unbiased hardware stochastic rounding on NVFP4 backward gradients.
        use_native_rowwise: `"auto"` (probes native `F.scaled_grouped_mm`, falls back to `sm_103` Triton),
            `"native"`, or `"triton"`.
    """
    if recipe not in ("bf16", "rowwise_fp8", "mxfp8", "nvfp4"):
        raise ValueError(f"Unsupported recipe={recipe!r}")
    if dw_recipe not in ("same", "bf16", "rowwise_fp8", "mxfp8", "nvfp4"):
        raise ValueError(f"Unsupported dw_recipe={dw_recipe!r}")
    eff_dw = recipe if dw_recipe == "same" else dw_recipe
    _ALLOWED_DW: dict[str, tuple[str, ...]] = {
        "bf16": ("bf16",),
        "rowwise_fp8": ("rowwise_fp8", "bf16"),
        "mxfp8": ("mxfp8", "bf16"),
        "nvfp4": ("nvfp4", "mxfp8", "bf16"),
    }
    if eff_dw not in _ALLOWED_DW[recipe]:
        raise ValueError(f"Unsupported combination recipe={recipe!r} with dw_recipe={dw_recipe!r}; allowed={_ALLOWED_DW[recipe]}")
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    need_bwd = bool(torch.is_grad_enabled() and any(t.requires_grad for t in (x, gate, w1, w2)))
    return _ScaledGroupedSwiGLUFn.apply(
        x, idx, gate, w1, w2, recipe, dw_recipe, bool(use_bwd_sr), use_native_rowwise, need_bwd
    )


# =============================================================================
# 8. Zero-Mutation `VideoGroupedMoE` / `RoutedExperts` Drop-In Patch & Cooldown
# =============================================================================


def _can_use_scaled_grouped_mm_on_experts(
    experts: nn.Module,
    cfg: ScaledGroupedMoEConfig,
    x: torch.Tensor,
    idx: torch.Tensor,
) -> bool:
    if not getattr(experts, "fp8_enabled", False):
        return False
    # Honor `second_opt.vos.fp8_linear.set_fp8_enabled(model, False)` automatically!
    sentinel_ref = getattr(experts, "_fp8_sentinel_ref", None)
    if sentinel_ref is not None:
        sentinel = sentinel_ref()
        if sentinel is not None and not getattr(sentinel, "fp8_enabled", True):
            return False
    if (not experts.training) and (not cfg.fp8_eval):
        return False
    if getattr(experts, "act", 0) != 0:
        return False  # SwiGLU only
    if x.dtype not in (torch.bfloat16, torch.float32):
        return False
    if x.shape[0] < cfg.min_tokens:
        return False
    # Check alignment constraints for block-scaled recipes
    Din = int(experts.w1.shape[2])
    Fdim = int(experts.w1.shape[1]) // 2
    Dout = int(experts.w2.shape[1])
    eff_dw = cfg.resolved_dw_recipe()
    if cfg.recipe == "mxfp8" or eff_dw == "mxfp8":
        if (Din % 32 != 0) or (Fdim % 32 != 0) or (Dout % 32 != 0):
            return False
    elif cfg.recipe == "nvfp4" or eff_dw == "nvfp4":
        if (Din % 16 != 0) or (Fdim % 16 != 0) or (Dout % 16 != 0):
            return False
    elif cfg.recipe == "rowwise_fp8" or eff_dw == "rowwise_fp8":
        if (Din % 16 != 0) or (Fdim % 16 != 0) or (Dout % 16 != 0):
            return False
    return True


def _find_fp8_linear_sentinel(model: nn.Module) -> nn.Module | None:
    """Return any `FP8Linear` in `model` so `fp8_linear.set_fp8_enabled(model, False)` auto-toggles experts too."""
    for mod in model.modules():
        if type(mod).__name__ == "FP8Linear" and hasattr(mod, "fp8_enabled"):
            return mod
    return None


def patch_gmoe_scaled_grouped_mm(
    model: nn.Module,
    cfg: ScaledGroupedMoEConfig | None = None,
    *,
    allow_cpu_dispatch: bool = False,
) -> dict[str, Any]:
    """Surgically wrap `RoutedExperts.forward` in-place on all `VideoGroupedMoE` modules.

    Guarantees:
      - ZERO `nn.Parameter` identity mutations (`id(experts.w1)`, `id(experts.w2)` preserved).
      - ZERO `state_dict()` key/dtype/buffer changes.
      - ZERO class/subclass mutations (`isinstance(experts, RoutedExperts)` stays True).
      - Clean BF16 cooldown via EITHER `set_grouped_moe_fp8_enabled(model, False)`,
        `set_fp8_enabled(model, False)`, `second_opt.vos.fp8_linear.set_fp8_enabled(model, False)`,
        or `model.eval()`.
    """
    c = cfg if cfg is not None else ScaledGroupedMoEConfig()
    raw = getattr(model, "module", model)
    if hasattr(raw, "_orig_mod"):
        raw = raw._orig_mod

    sentinel = _find_fp8_linear_sentinel(raw)
    sentinel_ref = weakref.ref(sentinel) if sentinel is not None else None

    patched = 0
    for mod in raw.modules():
        if type(mod).__name__ != "RoutedExperts":
            continue
        if not (hasattr(mod, "w1") and hasattr(mod, "w2")):
            continue
        if not hasattr(mod, "_orig_scaled_gmm_forward"):
            mod._orig_scaled_gmm_forward = mod.forward  # type: ignore[attr-defined]
        mod._scaled_gmm_cfg = c  # type: ignore[attr-defined]
        mod._scaled_gmm_allow_cpu = bool(allow_cpu_dispatch)  # type: ignore[attr-defined]
        mod.fp8_enabled = True  # type: ignore[attr-defined]
        mod._fp8_sentinel_ref = sentinel_ref  # type: ignore[attr-defined]

        def _make_wrapped(exp_mod: nn.Module):
            def _wrapped_forward(
                x: torch.Tensor,
                idx: torch.Tensor,
                gate: torch.Tensor,
                *,
                route: dict[str, torch.Tensor] | None = None,
            ) -> torch.Tensor:
                cur_cfg: ScaledGroupedMoEConfig = exp_mod._scaled_gmm_cfg  # type: ignore[attr-defined]
                allow_cpu: bool = bool(getattr(exp_mod, "_scaled_gmm_allow_cpu", False))
                if (x.is_cuda or allow_cpu) and _can_use_scaled_grouped_mm_on_experts(exp_mod, cur_cfg, x, idx):
                    return scaled_grouped_expert_ffn(
                        x, idx, gate, exp_mod.w1, exp_mod.w2,  # type: ignore[arg-type]
                        recipe=cur_cfg.recipe,
                        dw_recipe=cur_cfg.dw_recipe,
                        use_bwd_sr=cur_cfg.use_bwd_sr,
                        use_native_rowwise=cur_cfg.use_native_rowwise,
                    )
                return exp_mod._orig_scaled_gmm_forward(x, idx, gate, route=route)  # type: ignore[attr-defined]

            return _wrapped_forward

        mod.forward = _make_wrapped(mod)  # type: ignore[method-assign]
        patched += 1

    return {
        "patched_routed_experts": patched,
        "recipe": c.recipe,
        "dw_recipe": c.resolved_dw_recipe(),
        "fp8_linear_sentinel_bound": sentinel is not None,
    }


def unpatch_gmoe_scaled_grouped_mm(model: nn.Module) -> int:
    """Restore original `RoutedExperts.forward` and clean up wrapper attributes."""
    raw = getattr(model, "module", model)
    if hasattr(raw, "_orig_mod"):
        raw = raw._orig_mod
    restored = 0
    for mod in raw.modules():
        orig = getattr(mod, "_orig_scaled_gmm_forward", None)
        if orig is not None:
            mod.forward = orig  # type: ignore[method-assign]
            for attr in (
                "_orig_scaled_gmm_forward",
                "_scaled_gmm_cfg",
                "_scaled_gmm_allow_cpu",
                "fp8_enabled",
                "_fp8_sentinel_ref",
            ):
                if hasattr(mod, attr):
                    delattr(mod, attr)
            restored += 1
    return restored


def set_grouped_moe_fp8_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle scaled grouped MoE precision on/off (e.g. BF16 cooldown) without touching parameters."""
    raw = getattr(model, "module", model)
    if hasattr(raw, "_orig_mod"):
        raw = raw._orig_mod
    count = 0
    for mod in raw.modules():
        if hasattr(mod, "_orig_scaled_gmm_forward"):
            mod.fp8_enabled = bool(enabled)  # type: ignore[attr-defined]
            count += 1
    return count


def set_fp8_enabled(model: nn.Module, enabled: bool) -> dict[str, int]:
    """Unified cooldown toggle: toggles BOTH trunk `FP8Linear` AND patched `RoutedExperts`."""
    linear_cnt = 0
    try:
        from second_opt.vos.fp8_linear import set_fp8_enabled as _trunk_set_fp8_enabled

        linear_cnt = int(_trunk_set_fp8_enabled(model, bool(enabled)))
    except Exception:
        pass
    expert_cnt = set_grouped_moe_fp8_enabled(model, bool(enabled))
    return {"fp8_linears": linear_cnt, "routed_experts": expert_cnt}


__all__ = [
    "DWRecipeName",
    "FP8_E4M3_MAX",
    "NVFP4_E2M1_MAX",
    "NVFP4_MAX_PRODUCT",
    "NVFP4_SCALE_E4M3_MAX",
    "RecipeName",
    "ScaledGroupedMoEConfig",
    "build_padded_route_meta",
    "clear_compiled_kernels_audit",
    "dequantize_mxfp8_2d_ref",
    "dequantize_nvfp4_2d_ref",
    "expert_swiglu_reference",
    "from_blocked_swizzle_32_4_4_ref",
    "get_compiled_kernels_audit",
    "patch_gmoe_scaled_grouped_mm",
    "probe_scaled_grouped_mm_capabilities",
    "quantize_mxfp8_2d_ref",
    "quantize_mxfp8_expert_major_2d2d_ref",
    "quantize_nvfp4_2d_ref",
    "quantize_nvfp4_expert_major_2d2d_ref",
    "scaled_grouped_expert_ffn",
    "seed_grouped_nvfp4_sr",
    "set_fp8_enabled",
    "set_grouped_moe_fp8_enabled",
    "to_blocked_swizzle_32_4_4_ref",
    "unpatch_gmoe_scaled_grouped_mm",
]
