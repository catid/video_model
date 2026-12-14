"""B300-optimized 3D FlashAttention & Memory Cross-Attention with 3D-RoPE and QK-Norm.

Designed as the exact companion block to `HyenaND3D` for hybrid ~400M Video Object
Segmentation (VOS) architectures on 8x NVIDIA B300 (`sm_103`):

  - Separate 2D `nn.Linear` projections (`wq, wk, wv, wo`, bias=False) matching
    `HyenaND3D` shape buckets and K-FAC forward/backward hook contracts.
  - B300-aligned `head_dim=128` default with asymmetric even 3D-RoPE `(d_T, d_H, d_W)`
    (e.g., `(32, 48, 48)` for `head_dim=128`, `(16, 24, 24)` for `head_dim=64`, or
    equal `(D/3, D/3, D/3)` when `head_dim % 6 == 0`).
  - Per-head RMSNorm QK-Norm fused directly with 3D-RoPE in a single B300 Triton
    kernel (`second_opt::vos_qk_norm_rope_3d_fwd/bwd`), with exact PyTorch fallback.
  - Native B300 Flash / cuDNN SDPA (`F.scaled_dot_product_attention`, `enable_gqa`).
  - `MemoryCrossAttention3D` for SAM2 / Cutie-style streaming memory-bank architectures
    (supports arbitrary query & memory 3D coordinate grids with temporal frame offsets).
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import sys
import threading
import weakref
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.fp8_linear import (
    FP8_E4M3_MAX,
    FP8Linear,
    _ceil_div,
    _exec_mxfp8_quant_swizzled,
    _pad_up,
    _quantize_mxfp8_axis_pytorch,
    quantize_mxfp8_swizzled,
)

try:
    from second_opt.vos.nvfp4_mlp import _is_checkpoint_recomputing
except Exception:  # pragma: no cover

    def _is_checkpoint_recomputing() -> bool:
        return False


_MXFP8_BLOCKWISE_1X32: int = 3
_MXFP8_SWIZZLE_32_4_4: int = 1
_HAS_SCALED_MM_V2: bool = hasattr(torch, "_scaled_mm_v2")


def _mxfp8_mm_v2(
    a: torch.Tensor,
    b_t: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Direct `torch._scaled_mm_v2` MXFP8 GEMM (zero Python enum/list overhead vs `F.scaled_mm`)."""
    if _HAS_SCALED_MM_V2:
        return torch._scaled_mm_v2(
            a,
            b_t,
            [sa],
            [_MXFP8_BLOCKWISE_1X32],
            [_MXFP8_SWIZZLE_32_4_4],
            [sb],
            [_MXFP8_BLOCKWISE_1X32],
            [_MXFP8_SWIZZLE_32_4_4],
            None,
            out_dtype,
            [],
            False,
        )
    return F.scaled_mm(
        a,
        b_t,
        sa,
        F.ScalingType.BlockWise1x32,
        sb,
        F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
        output_dtype=out_dtype,
        use_fast_accum=False,
    )

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _has_module_hooks(mod: nn.Module) -> bool:
    return bool(
        getattr(mod, "_forward_pre_hooks", None)
        or getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_backward_pre_hooks", None)
        or getattr(mod, "_backward_hooks", None)
        or getattr(mod, "_full_backward_pre_hooks", None)
        or getattr(mod, "_full_backward_hooks", None)
    )


def _resolve_cuda_compute_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda") and x.dtype == torch.float32:
        return torch.get_autocast_dtype("cuda")
    return x.dtype


# =============================================================================
# S5a: Fused FA3D QKV Prep (Q/K RMSNorm + Shared RoPE + v0_resid) & Strided BHLD->BLC MXFP8 OutProj
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _fa3d_qkv_prep_fwd_kernel(
        q_in_ptr,               # [B, L, H_Q, D] contiguous
        k_in_ptr,               # [B, L, H_KV, D] contiguous
        v_in_ptr,               # [B, L, H_KV, D] contiguous
        v0_ptr,                 # [B, L, H_KV, D] contiguous
        qw_ptr,                 # [D]
        kw_ptr,                 # [D]
        v_logit_ptr,            # [H_KV] fp32
        cos_ptr, sin_ptr,       # [L - n_prefix, HALF_D] fp32
        q_out_ptr,              # [B, L, H_Q, D] or [B, H_Q, L, D]
        k_out_ptr,              # [B, L, H_KV, D] or [B, H_KV, L, D]
        v_out_ptr,              # [B, L, H_KV, D] or [B, H_KV, L, D]
        rstd_q_ptr,             # [B * L, H_Q] fp32
        rstd_k_ptr,             # [B * L, H_KV] fp32
        L,
        n_prefix,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        HALF_D: tl.constexpr,
        eps: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PROCESS_V: tl.constexpr,
        HAS_V0: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        OUT_BHLD: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_l = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)

        L64 = tl.full((), L, tl.int64)
        NP64 = tl.full((), n_prefix, tl.int64)
        HQ64 = tl.full((), H_Q, tl.int64)
        HKV64 = tl.full((), H_KV, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)

        l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        l_mask = l_offs < L64
        d_mask = d_offs < HD64
        m = l_mask[:, None] & d_mask[None, :]

        if USE_ROPE:
            is_patch = l_offs >= NP64
            p_pos = tl.maximum(l_offs - NP64, 0)
            pmask = (l_mask & is_patch)[:, None] & d_mask[None, :]
            cos = tl.load(cos_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=0.0).to(tl.float32)

        bl_offs = b * L64 + l_offs

        if USE_Q_NORM:
            qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            qw2 = tl.load(qw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        q_in_bl = bl_offs[:, None] * (HQ64 * D64)
        for h in range(0, H_Q):
            h64 = tl.full((), 1, tl.int64) * h
            in_base = q_in_bl + h64 * D64
            x1 = tl.load(q_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            x2 = tl.load(q_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            if USE_Q_NORM:
                ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF_D)
                rstd = tl.math.rsqrt(ms + eps)
                tl.store(rstd_q_ptr + bl_offs * HQ64 + h64, rstd, mask=l_mask)
                u1 = x1 * rstd[:, None] * qw1[None, :]
                u2 = x2 * rstd[:, None] * qw2[None, :]
            else:
                u1, u2 = x1, x2
            if USE_ROPE:
                y1 = u1 * cos - u2 * sin
                y2 = u1 * sin + u2 * cos
            else:
                y1, y2 = u1, u2
            if OUT_BHLD:
                out_base = ((b * HQ64 + h64) * L64 + l_offs[:, None]) * D64
            else:
                out_base = in_base
            tl.store(q_out_ptr + out_base + d_offs[None, :], y1, mask=m)
            tl.store(q_out_ptr + out_base + HD64 + d_offs[None, :], y2, mask=m)

        if USE_K_NORM:
            kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            kw2 = tl.load(kw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        kv_in_bl = bl_offs[:, None] * (HKV64 * D64)
        for h in range(0, H_KV):
            h64 = tl.full((), 1, tl.int64) * h
            in_base = kv_in_bl + h64 * D64
            if OUT_BHLD:
                out_base = ((b * HKV64 + h64) * L64 + l_offs[:, None]) * D64
            else:
                out_base = in_base

            x1 = tl.load(k_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            x2 = tl.load(k_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            if USE_K_NORM:
                ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF_D)
                rstd = tl.math.rsqrt(ms + eps)
                tl.store(rstd_k_ptr + bl_offs * HKV64 + h64, rstd, mask=l_mask)
                u1 = x1 * rstd[:, None] * kw1[None, :]
                u2 = x2 * rstd[:, None] * kw2[None, :]
            else:
                u1, u2 = x1, x2
            if USE_ROPE:
                y1 = u1 * cos - u2 * sin
                y2 = u1 * sin + u2 * cos
            else:
                y1, y2 = u1, u2
            tl.store(k_out_ptr + out_base + d_offs[None, :], y1, mask=m)
            tl.store(k_out_ptr + out_base + HD64 + d_offs[None, :], y2, mask=m)

            if PROCESS_V:
                v1 = tl.load(v_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                v2 = tl.load(v_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                if HAS_V0:
                    v0_1 = tl.load(v0_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    v0_2 = tl.load(v0_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    if HAS_V_LAM:
                        lam = tl.sigmoid(tl.load(v_logit_ptr + h64).to(tl.float32))
                    else:
                        lam = 0.5
                    vo1 = (1.0 - lam) * v1 + lam * v0_1
                    vo2 = (1.0 - lam) * v2 + lam * v0_2
                else:
                    vo1, vo2 = v1, v2
                tl.store(v_out_ptr + out_base + d_offs[None, :], vo1, mask=m)
                tl.store(v_out_ptr + out_base + HD64 + d_offs[None, :], vo2, mask=m)

    @triton.jit
    def _fa3d_qkv_prep_bwd_kernel(
        q_in_ptr, k_in_ptr, v_in_ptr, v0_ptr,
        qw_ptr, kw_ptr, v_logit_ptr,
        rstd_q_ptr, rstd_k_ptr,
        cos_ptr, sin_ptr,
        dq_out_ptr, dk_out_ptr, dv_out_ptr,
        dq_in_ptr, dk_in_ptr, dv_in_ptr, dv0_ptr,
        dqw_part_ptr, dkw_part_ptr, dvlam_part_ptr,
        sq_b, sq_l, sq_h,
        sk_b, sk_l, sk_h,
        sv_b, sv_l, sv_h,
        B, L, n_prefix,
        n_tiles_l,
        total_tiles,
        TILES_PER_PROG,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PROCESS_V: tl.constexpr,
        HAS_V0: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        L64 = tl.full((), L, tl.int64)
        NP64 = tl.full((), n_prefix, tl.int64)
        HQ64 = tl.full((), H_Q, tl.int64)
        HKV64 = tl.full((), H_KV, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        ntl64 = tl.full((), n_tiles_l, tl.int64)
        tot64 = tl.full((), total_tiles, tl.int64)
        tpp64 = tl.full((), TILES_PER_PROG, tl.int64)

        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        d_mask = d_offs < HD64

        if USE_Q_NORM:
            qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            qw2 = tl.load(qw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dqw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
            dqw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        if USE_K_NORM:
            kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            kw2 = tl.load(kw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dkw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
            dkw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        t_start = pid * tpp64
        t_end = tl.minimum(t_start + tpp64, tot64)

        if PROCESS_V and HAS_V0 and HAS_V_LAM:
            for h in range(0, H_KV):
                h64 = tl.full((), 1, tl.int64) * h
                tl.store(dvlam_part_ptr + pid * HKV64 + h64, 0.0)

        t_cur = t_start
        while t_cur < t_end:
            b = t_cur // ntl64
            tl_idx = t_cur % ntl64
            l_offs = tl_idx * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
            l_mask = l_offs < L64
            m = l_mask[:, None] & d_mask[None, :]
            bl_offs = b * L64 + l_offs

            if USE_ROPE:
                is_patch = l_offs >= NP64
                p_pos = tl.maximum(l_offs - NP64, 0)
                pmask = (l_mask & is_patch)[:, None] & d_mask[None, :]
                cos = tl.load(cos_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=1.0).to(tl.float32)
                sin = tl.load(sin_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=0.0).to(tl.float32)

            q_in_bl = bl_offs[:, None] * (HQ64 * D64)
            for h in range(0, H_Q):
                h64 = tl.full((), 1, tl.int64) * h
                dq_o_base = b * sq_b + l_offs[:, None] * sq_l + h64 * sq_h
                dy1 = tl.load(dq_out_ptr + dq_o_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dy2 = tl.load(dq_out_ptr + dq_o_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                if USE_ROPE:
                    du1 = dy1 * cos + dy2 * sin
                    du2 = -dy1 * sin + dy2 * cos
                else:
                    du1, du2 = dy1, dy2
                in_base = q_in_bl + h64 * D64
                if USE_Q_NORM:
                    x1 = tl.load(q_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    x2 = tl.load(q_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    rstd = tl.load(rstd_q_ptr + bl_offs * HQ64 + h64, mask=l_mask, other=0.0).to(tl.float32)
                    xh1 = x1 * rstd[:, None]
                    xh2 = x2 * rstd[:, None]
                    dqw1_acc += tl.sum(tl.where(m, du1 * xh1, 0.0), axis=0)
                    dqw2_acc += tl.sum(tl.where(m, du2 * xh2, 0.0), axis=0)
                    wdu1 = du1 * qw1[None, :]
                    wdu2 = du2 * qw2[None, :]
                    c = (tl.sum(wdu1 * xh1, axis=1) + tl.sum(wdu2 * xh2, axis=1)) / (2 * HALF_D)
                    dx1 = (wdu1 - xh1 * c[:, None]) * rstd[:, None]
                    dx2 = (wdu2 - xh2 * c[:, None]) * rstd[:, None]
                else:
                    dx1, dx2 = du1, du2
                tl.store(dq_in_ptr + in_base + d_offs[None, :], dx1, mask=m)
                tl.store(dq_in_ptr + in_base + HD64 + d_offs[None, :], dx2, mask=m)

            kv_in_bl = bl_offs[:, None] * (HKV64 * D64)
            for h in range(0, H_KV):
                h64 = tl.full((), 1, tl.int64) * h
                dk_o_base = b * sk_b + l_offs[:, None] * sk_l + h64 * sk_h
                dy1 = tl.load(dk_out_ptr + dk_o_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dy2 = tl.load(dk_out_ptr + dk_o_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                if USE_ROPE:
                    du1 = dy1 * cos + dy2 * sin
                    du2 = -dy1 * sin + dy2 * cos
                else:
                    du1, du2 = dy1, dy2
                in_base = kv_in_bl + h64 * D64
                if USE_K_NORM:
                    x1 = tl.load(k_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    x2 = tl.load(k_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    rstd = tl.load(rstd_k_ptr + bl_offs * HKV64 + h64, mask=l_mask, other=0.0).to(tl.float32)
                    xh1 = x1 * rstd[:, None]
                    xh2 = x2 * rstd[:, None]
                    dkw1_acc += tl.sum(tl.where(m, du1 * xh1, 0.0), axis=0)
                    dkw2_acc += tl.sum(tl.where(m, du2 * xh2, 0.0), axis=0)
                    wdu1 = du1 * kw1[None, :]
                    wdu2 = du2 * kw2[None, :]
                    c = (tl.sum(wdu1 * xh1, axis=1) + tl.sum(wdu2 * xh2, axis=1)) / (2 * HALF_D)
                    dx1 = (wdu1 - xh1 * c[:, None]) * rstd[:, None]
                    dx2 = (wdu2 - xh2 * c[:, None]) * rstd[:, None]
                else:
                    dx1, dx2 = du1, du2
                tl.store(dk_in_ptr + in_base + d_offs[None, :], dx1, mask=m)
                tl.store(dk_in_ptr + in_base + HD64 + d_offs[None, :], dx2, mask=m)

                if PROCESS_V:
                    dv_o_base = b * sv_b + l_offs[:, None] * sv_l + h64 * sv_h
                    dvo1 = tl.load(dv_out_ptr + dv_o_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    dvo2 = tl.load(dv_out_ptr + dv_o_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    if HAS_V0:
                        if HAS_V_LAM:
                            lam = tl.sigmoid(tl.load(v_logit_ptr + h64).to(tl.float32))
                        else:
                            lam = 0.5
                        tl.store(dv_in_ptr + in_base + d_offs[None, :], (1.0 - lam) * dvo1, mask=m)
                        tl.store(dv_in_ptr + in_base + HD64 + d_offs[None, :], (1.0 - lam) * dvo2, mask=m)
                        tl.store(dv0_ptr + in_base + d_offs[None, :], lam * dvo1, mask=m)
                        tl.store(dv0_ptr + in_base + HD64 + d_offs[None, :], lam * dvo2, mask=m)
                        if HAS_V_LAM:
                            v1 = tl.load(v_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                            v2 = tl.load(v_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                            v0_1 = tl.load(v0_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                            v0_2 = tl.load(v0_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                            dlam_tile = tl.sum(tl.where(m, dvo1 * (v0_1 - v1) + dvo2 * (v0_2 - v2), 0.0))
                            prev = tl.load(dvlam_part_ptr + pid * HKV64 + h64)
                            tl.store(dvlam_part_ptr + pid * HKV64 + h64, prev + dlam_tile * lam * (1.0 - lam))
                    else:
                        tl.store(dv_in_ptr + in_base + d_offs[None, :], dvo1, mask=m)
                        tl.store(dv_in_ptr + in_base + HD64 + d_offs[None, :], dvo2, mask=m)

            t_cur += 1

        if USE_Q_NORM:
            tl.store(dqw_part_ptr + pid * D64 + d_offs, dqw1_acc, mask=d_mask)
            tl.store(dqw_part_ptr + pid * D64 + HD64 + d_offs, dqw2_acc, mask=d_mask)
        if USE_K_NORM:
            tl.store(dkw_part_ptr + pid * D64 + d_offs, dkw1_acc, mask=d_mask)
            tl.store(dkw_part_ptr + pid * D64 + HD64 + d_offs, dkw2_acc, mask=d_mask)

    @triton.jit
    def _fa3d_asym_qkv_prep_fwd_kernel(
        q_in_ptr,               # [B, L_q, H_Q, D] contiguous
        k_in_ptr,               # [B, L_kv, H_KV, D] contiguous
        v_in_ptr,               # [B, L_kv, H_KV, D] contiguous
        v0_ptr,                 # [B, L_kv, H_KV, D] contiguous
        qw_ptr,                 # [D]
        kw_ptr,                 # [D]
        v_logit_ptr,            # [H_KV] fp32
        q_cos_ptr, q_sin_ptr,   # [L_q - n_prefix, HALF_D] fp32
        k_cos_ptr, k_sin_ptr,   # [L_kv - n_prefix, HALF_D] fp32
        q_out_ptr,              # [B, L_q, H_Q, D] or [B, H_Q, L_q, D]
        k_out_ptr,              # [B, L_kv, H_KV, D] or [B, H_KV, L_kv, D]
        v_out_ptr,              # [B, L_kv, H_KV, D] or [B, H_KV, L_kv, D]
        rstd_q_ptr,             # [B * L_q, H_Q] fp32
        rstd_k_ptr,             # [B * L_kv, H_KV] fp32
        L_q,
        L_kv,
        n_prefix,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        HALF_D: tl.constexpr,
        eps: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PROCESS_V: tl.constexpr,
        HAS_V0: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        OUT_BHLD: tl.constexpr,
        BATCHED_K_ROPE: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_l = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)

        Lq64 = tl.full((), L_q, tl.int64)
        Lkv64 = tl.full((), L_kv, tl.int64)
        NP64 = tl.full((), n_prefix, tl.int64)
        HQ64 = tl.full((), H_Q, tl.int64)
        HKV64 = tl.full((), H_KV, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)

        l_start = pid_l * BLOCK_L
        l_offs = l_start + tl.arange(0, BLOCK_L).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        d_mask = d_offs < HD64

        if l_start < Lq64:
            lq_mask = l_offs < Lq64
            mq = lq_mask[:, None] & d_mask[None, :]
            bl_q = b * Lq64 + l_offs
            if USE_ROPE:
                is_patch_q = l_offs >= NP64
                p_pos_q = tl.maximum(l_offs - NP64, 0)
                pmask_q = (lq_mask & is_patch_q)[:, None] & d_mask[None, :]
                q_cos = tl.load(q_cos_ptr + p_pos_q[:, None] * HD64 + d_offs[None, :], mask=pmask_q, other=1.0).to(tl.float32)
                q_sin = tl.load(q_sin_ptr + p_pos_q[:, None] * HD64 + d_offs[None, :], mask=pmask_q, other=0.0).to(tl.float32)
            if USE_Q_NORM:
                qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                qw2 = tl.load(qw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            q_in_bl = bl_q[:, None] * (HQ64 * D64)
            for h in range(0, H_Q):
                h64 = tl.full((), 1, tl.int64) * h
                in_base = q_in_bl + h64 * D64
                x1 = tl.load(q_in_ptr + in_base + d_offs[None, :], mask=mq, other=0.0).to(tl.float32)
                x2 = tl.load(q_in_ptr + in_base + HD64 + d_offs[None, :], mask=mq, other=0.0).to(tl.float32)
                if USE_Q_NORM:
                    ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF_D)
                    rstd = tl.math.rsqrt(ms + eps)
                    tl.store(rstd_q_ptr + bl_q * HQ64 + h64, rstd, mask=lq_mask)
                    u1 = x1 * rstd[:, None] * qw1[None, :]
                    u2 = x2 * rstd[:, None] * qw2[None, :]
                else:
                    u1, u2 = x1, x2
                if USE_ROPE:
                    y1 = u1 * q_cos - u2 * q_sin
                    y2 = u1 * q_sin + u2 * q_cos
                else:
                    y1, y2 = u1, u2
                if OUT_BHLD:
                    out_base = ((b * HQ64 + h64) * Lq64 + l_offs[:, None]) * D64
                else:
                    out_base = in_base
                tl.store(q_out_ptr + out_base + d_offs[None, :], y1, mask=mq)
                tl.store(q_out_ptr + out_base + HD64 + d_offs[None, :], y2, mask=mq)

        if l_start < Lkv64:
            lkv_mask = l_offs < Lkv64
            mkv = lkv_mask[:, None] & d_mask[None, :]
            bl_kv = b * Lkv64 + l_offs
            if USE_ROPE:
                is_patch_kv = l_offs >= NP64
                p_pos_kv = tl.maximum(l_offs - NP64, 0)
                pmask_kv = (lkv_mask & is_patch_kv)[:, None] & d_mask[None, :]
                k_rope_b_off = (b * (Lkv64 - NP64) * HD64) if BATCHED_K_ROPE else tl.full((), 0, tl.int64)
                k_cos = tl.load(k_cos_ptr + k_rope_b_off + p_pos_kv[:, None] * HD64 + d_offs[None, :], mask=pmask_kv, other=1.0).to(tl.float32)
                k_sin = tl.load(k_sin_ptr + k_rope_b_off + p_pos_kv[:, None] * HD64 + d_offs[None, :], mask=pmask_kv, other=0.0).to(tl.float32)
            if USE_K_NORM:
                kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                kw2 = tl.load(kw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            kv_in_bl = bl_kv[:, None] * (HKV64 * D64)
            for h in range(0, H_KV):
                h64 = tl.full((), 1, tl.int64) * h
                in_base = kv_in_bl + h64 * D64
                if OUT_BHLD:
                    out_base = ((b * HKV64 + h64) * Lkv64 + l_offs[:, None]) * D64
                else:
                    out_base = in_base

                x1 = tl.load(k_in_ptr + in_base + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                x2 = tl.load(k_in_ptr + in_base + HD64 + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                if USE_K_NORM:
                    ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF_D)
                    rstd = tl.math.rsqrt(ms + eps)
                    tl.store(rstd_k_ptr + bl_kv * HKV64 + h64, rstd, mask=lkv_mask)
                    u1 = x1 * rstd[:, None] * kw1[None, :]
                    u2 = x2 * rstd[:, None] * kw2[None, :]
                else:
                    u1, u2 = x1, x2
                if USE_ROPE:
                    y1 = u1 * k_cos - u2 * k_sin
                    y2 = u1 * k_sin + u2 * k_cos
                else:
                    y1, y2 = u1, u2
                tl.store(k_out_ptr + out_base + d_offs[None, :], y1, mask=mkv)
                tl.store(k_out_ptr + out_base + HD64 + d_offs[None, :], y2, mask=mkv)

                if PROCESS_V:
                    v1 = tl.load(v_in_ptr + in_base + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                    v2 = tl.load(v_in_ptr + in_base + HD64 + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                    if HAS_V0:
                        v0_1 = tl.load(v0_ptr + in_base + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                        v0_2 = tl.load(v0_ptr + in_base + HD64 + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                        if HAS_V_LAM:
                            lam = tl.sigmoid(tl.load(v_logit_ptr + h64).to(tl.float32))
                        else:
                            lam = 0.5
                        vo1 = (1.0 - lam) * v1 + lam * v0_1
                        vo2 = (1.0 - lam) * v2 + lam * v0_2
                    else:
                        vo1, vo2 = v1, v2
                    tl.store(v_out_ptr + out_base + d_offs[None, :], vo1, mask=mkv)
                    tl.store(v_out_ptr + out_base + HD64 + d_offs[None, :], vo2, mask=mkv)

    @triton.jit
    def _fa3d_asym_qkv_prep_bwd_kernel(
        q_in_ptr, k_in_ptr, v_in_ptr, v0_ptr,
        qw_ptr, kw_ptr, v_logit_ptr,
        rstd_q_ptr, rstd_k_ptr,
        q_cos_ptr, q_sin_ptr,
        k_cos_ptr, k_sin_ptr,
        dq_out_ptr, dk_out_ptr, dv_out_ptr,
        dq_in_ptr, dk_in_ptr, dv_in_ptr, dv0_ptr,
        dqw_part_ptr, dkw_part_ptr, dvlam_part_ptr,
        sq_b, sq_l, sq_h,
        sk_b, sk_l, sk_h,
        sv_b, sv_l, sv_h,
        B, L_q, L_kv, n_prefix,
        n_tiles_l,
        total_tiles,
        TILES_PER_PROG,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PROCESS_V: tl.constexpr,
        HAS_V0: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        BATCHED_K_ROPE: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        Lq64 = tl.full((), L_q, tl.int64)
        Lkv64 = tl.full((), L_kv, tl.int64)
        NP64 = tl.full((), n_prefix, tl.int64)
        HQ64 = tl.full((), H_Q, tl.int64)
        HKV64 = tl.full((), H_KV, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        ntl64 = tl.full((), n_tiles_l, tl.int64)
        tot64 = tl.full((), total_tiles, tl.int64)
        tpp64 = tl.full((), TILES_PER_PROG, tl.int64)

        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        d_mask = d_offs < HD64

        if USE_Q_NORM:
            qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            qw2 = tl.load(qw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dqw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
            dqw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        if USE_K_NORM:
            kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            kw2 = tl.load(kw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dkw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
            dkw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        t_start = pid * tpp64
        t_end = tl.minimum(t_start + tpp64, tot64)

        if PROCESS_V and HAS_V0 and HAS_V_LAM:
            for h in range(0, H_KV):
                h64 = tl.full((), 1, tl.int64) * h
                tl.store(dvlam_part_ptr + pid * HKV64 + h64, 0.0)

        t_cur = t_start
        while t_cur < t_end:
            b = t_cur // ntl64
            tl_idx = t_cur % ntl64
            l_start = tl_idx * BLOCK_L
            l_offs = l_start + tl.arange(0, BLOCK_L).to(tl.int64)

            if l_start < Lq64:
                lq_mask = l_offs < Lq64
                mq = lq_mask[:, None] & d_mask[None, :]
                bl_q = b * Lq64 + l_offs
                if USE_ROPE:
                    is_patch_q = l_offs >= NP64
                    p_pos_q = tl.maximum(l_offs - NP64, 0)
                    pmask_q = (lq_mask & is_patch_q)[:, None] & d_mask[None, :]
                    q_cos = tl.load(q_cos_ptr + p_pos_q[:, None] * HD64 + d_offs[None, :], mask=pmask_q, other=1.0).to(tl.float32)
                    q_sin = tl.load(q_sin_ptr + p_pos_q[:, None] * HD64 + d_offs[None, :], mask=pmask_q, other=0.0).to(tl.float32)
                q_in_bl = bl_q[:, None] * (HQ64 * D64)
                for h in range(0, H_Q):
                    h64 = tl.full((), 1, tl.int64) * h
                    dq_o_base = b * sq_b + l_offs[:, None] * sq_l + h64 * sq_h
                    dy1 = tl.load(dq_out_ptr + dq_o_base + d_offs[None, :], mask=mq, other=0.0).to(tl.float32)
                    dy2 = tl.load(dq_out_ptr + dq_o_base + HD64 + d_offs[None, :], mask=mq, other=0.0).to(tl.float32)
                    if USE_ROPE:
                        du1 = dy1 * q_cos + dy2 * q_sin
                        du2 = -dy1 * q_sin + dy2 * q_cos
                    else:
                        du1, du2 = dy1, dy2
                    in_base = q_in_bl + h64 * D64
                    if USE_Q_NORM:
                        x1 = tl.load(q_in_ptr + in_base + d_offs[None, :], mask=mq, other=0.0).to(tl.float32)
                        x2 = tl.load(q_in_ptr + in_base + HD64 + d_offs[None, :], mask=mq, other=0.0).to(tl.float32)
                        rstd = tl.load(rstd_q_ptr + bl_q * HQ64 + h64, mask=lq_mask, other=0.0).to(tl.float32)
                        xh1 = x1 * rstd[:, None]
                        xh2 = x2 * rstd[:, None]
                        dqw1_acc += tl.sum(tl.where(mq, du1 * xh1, 0.0), axis=0)
                        dqw2_acc += tl.sum(tl.where(mq, du2 * xh2, 0.0), axis=0)
                        wdu1 = du1 * qw1[None, :]
                        wdu2 = du2 * qw2[None, :]
                        c = (tl.sum(wdu1 * xh1, axis=1) + tl.sum(wdu2 * xh2, axis=1)) / (2 * HALF_D)
                        dx1 = (wdu1 - xh1 * c[:, None]) * rstd[:, None]
                        dx2 = (wdu2 - xh2 * c[:, None]) * rstd[:, None]
                    else:
                        dx1, dx2 = du1, du2
                    tl.store(dq_in_ptr + in_base + d_offs[None, :], dx1, mask=mq)
                    tl.store(dq_in_ptr + in_base + HD64 + d_offs[None, :], dx2, mask=mq)

            if l_start < Lkv64:
                lkv_mask = l_offs < Lkv64
                mkv = lkv_mask[:, None] & d_mask[None, :]
                bl_kv = b * Lkv64 + l_offs
                if USE_ROPE:
                    is_patch_kv = l_offs >= NP64
                    p_pos_kv = tl.maximum(l_offs - NP64, 0)
                    pmask_kv = (lkv_mask & is_patch_kv)[:, None] & d_mask[None, :]
                    k_rope_b_off = (b * (Lkv64 - NP64) * HD64) if BATCHED_K_ROPE else tl.full((), 0, tl.int64)
                    k_cos = tl.load(k_cos_ptr + k_rope_b_off + p_pos_kv[:, None] * HD64 + d_offs[None, :], mask=pmask_kv, other=1.0).to(tl.float32)
                    k_sin = tl.load(k_sin_ptr + k_rope_b_off + p_pos_kv[:, None] * HD64 + d_offs[None, :], mask=pmask_kv, other=0.0).to(tl.float32)
                kv_in_bl = bl_kv[:, None] * (HKV64 * D64)
                for h in range(0, H_KV):
                    h64 = tl.full((), 1, tl.int64) * h
                    dk_o_base = b * sk_b + l_offs[:, None] * sk_l + h64 * sk_h
                    dy1 = tl.load(dk_out_ptr + dk_o_base + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                    dy2 = tl.load(dk_out_ptr + dk_o_base + HD64 + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                    if USE_ROPE:
                        du1 = dy1 * k_cos + dy2 * k_sin
                        du2 = -dy1 * k_sin + dy2 * k_cos
                    else:
                        du1, du2 = dy1, dy2
                    in_base = kv_in_bl + h64 * D64
                    if USE_K_NORM:
                        x1 = tl.load(k_in_ptr + in_base + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                        x2 = tl.load(k_in_ptr + in_base + HD64 + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                        rstd = tl.load(rstd_k_ptr + bl_kv * HKV64 + h64, mask=lkv_mask, other=0.0).to(tl.float32)
                        xh1 = x1 * rstd[:, None]
                        xh2 = x2 * rstd[:, None]
                        dkw1_acc += tl.sum(tl.where(mkv, du1 * xh1, 0.0), axis=0)
                        dkw2_acc += tl.sum(tl.where(mkv, du2 * xh2, 0.0), axis=0)
                        wdu1 = du1 * kw1[None, :]
                        wdu2 = du2 * kw2[None, :]
                        c = (tl.sum(wdu1 * xh1, axis=1) + tl.sum(wdu2 * xh2, axis=1)) / (2 * HALF_D)
                        dx1 = (wdu1 - xh1 * c[:, None]) * rstd[:, None]
                        dx2 = (wdu2 - xh2 * c[:, None]) * rstd[:, None]
                    else:
                        dx1, dx2 = du1, du2
                    tl.store(dk_in_ptr + in_base + d_offs[None, :], dx1, mask=mkv)
                    tl.store(dk_in_ptr + in_base + HD64 + d_offs[None, :], dx2, mask=mkv)

                    if PROCESS_V:
                        dv_o_base = b * sv_b + l_offs[:, None] * sv_l + h64 * sv_h
                        dvo1 = tl.load(dv_out_ptr + dv_o_base + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                        dvo2 = tl.load(dv_out_ptr + dv_o_base + HD64 + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                        if HAS_V0:
                            if HAS_V_LAM:
                                lam = tl.sigmoid(tl.load(v_logit_ptr + h64).to(tl.float32))
                            else:
                                lam = 0.5
                            tl.store(dv_in_ptr + in_base + d_offs[None, :], (1.0 - lam) * dvo1, mask=mkv)
                            tl.store(dv_in_ptr + in_base + HD64 + d_offs[None, :], (1.0 - lam) * dvo2, mask=mkv)
                            tl.store(dv0_ptr + in_base + d_offs[None, :], lam * dvo1, mask=mkv)
                            tl.store(dv0_ptr + in_base + HD64 + d_offs[None, :], lam * dvo2, mask=mkv)
                            if HAS_V_LAM:
                                v1 = tl.load(v_in_ptr + in_base + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                                v2 = tl.load(v_in_ptr + in_base + HD64 + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                                v0_1 = tl.load(v0_ptr + in_base + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                                v0_2 = tl.load(v0_ptr + in_base + HD64 + d_offs[None, :], mask=mkv, other=0.0).to(tl.float32)
                                dlam_tile = tl.sum(tl.where(mkv, dvo1 * (v0_1 - v1) + dvo2 * (v0_2 - v2), 0.0))
                                prev = tl.load(dvlam_part_ptr + pid * HKV64 + h64)
                                tl.store(dvlam_part_ptr + pid * HKV64 + h64, prev + dlam_tile * lam * (1.0 - lam))
                        else:
                            tl.store(dv_in_ptr + in_base + d_offs[None, :], dvo1, mask=mkv)
                            tl.store(dv_in_ptr + in_base + HD64 + d_offs[None, :], dvo2, mask=mkv)

            t_cur += 1

        if USE_Q_NORM:
            tl.store(dqw_part_ptr + pid * D64 + d_offs, dqw1_acc, mask=d_mask)
            tl.store(dqw_part_ptr + pid * D64 + HD64 + d_offs, dqw2_acc, mask=d_mask)
        if USE_K_NORM:
            tl.store(dkw_part_ptr + pid * D64 + d_offs, dkw1_acc, mask=d_mask)
            tl.store(dkw_part_ptr + pid * D64 + HD64 + d_offs, dkw2_acc, mask=d_mask)

    @triton.jit
    def _mxfp8_quant_bhld_to_blc_kernel(
        x_ptr,                  # [B, H, L, D] arbitrary strides (sb, sh, sl, 1)
        q_row_ptr,              # [R_pad, H * D] float8_e4m3fn
        s_row_u32_ptr,          # flat uint32 view of [num_r_tiles*128, num_c_tiles*4] uint8
        q_col_t_ptr,            # [H * D, R_pad] float8_e4m3fn (unused if not DUAL_AXIS)
        s_col_u8_ptr,           # flat uint8 view of [num_c_tiles*128, num_r_tiles*4] uint8
        sb, sh, sl,
        L, R, R_pad, C,
        num_r_tiles,
        num_c_tiles,
        D: tl.constexpr,
        FP8_MAX: tl.constexpr,
        DUAL_AXIS: tl.constexpr,
    ):
        """High-occupancy single-load `32x128` BHLD->BLC MXFP8 quantizer w/ `uint32` `SWIZZLE_32_4_4` row scales."""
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
        row_amax = tl.max(tl.abs(x_r3d), axis=2)  # [32, 4]
        r_i32 = tl.cast(row_amax / FP8_MAX, tl.int32, bitcast=True)
        r_exp = (r_i32 >> 23) & 0xFF
        r_frac = (r_i32 & 0x7FFFFF) != 0
        s_r_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
        s_r_f = tl.cast(tl.maximum(s_r_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
        q_r = tl.reshape(tl.clamp(x_r3d / s_r_f[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv), (32, 128))
        tl.store(q_row_ptr + r_offs[:, None] * C64 + c_offs[None, :], q_r, mask=m_out)
        ev, od = tl.split(tl.reshape(s_r_u8.to(tl.uint32), (32, 2, 2)))
        b0, b2 = tl.split(ev)
        b1, b3 = tl.split(od)
        packed_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        tl.store(s_row_u32_ptr + (tr * nc64 + tc) * 128 + r_local * 4 + r_sub, packed_u32)

        if DUAL_AXIS:
            xt_f32 = tl.trans(x_f32)  # [128, 32]
            col_amax = tl.max(tl.abs(xt_f32), axis=1)  # [128]
            c_i32 = tl.cast(col_amax / FP8_MAX, tl.int32, bitcast=True)
            c_exp = (c_i32 >> 23) & 0xFF
            c_frac = (c_i32 & 0x7FFFFF) != 0
            s_c_u8 = tl.minimum(c_exp + tl.where(c_frac, 1, 0), 254).to(tl.uint8)
            s_c_f = tl.cast(tl.maximum(s_c_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_c = tl.clamp(xt_f32 / s_c_f[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            m_col_out = c_m[:, None] & r_out_m[None, :]
            tl.store(q_col_t_ptr + c_offs[:, None] * R_pad64 + r_offs[None, :], q_c, mask=m_col_out)
            tl.store(s_col_u8_ptr + (tc * nr64 + tr) * 512 + col_swiz_base + r_sub, s_c_u8)


@torch.library.custom_op("second_opt::vos_fa3d_qkv_prep_v1_fwd", mutates_args=())
def _vos_fa3d_qkv_prep_v1_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    process_v: bool,
    has_v0: bool,
    has_v_lam: bool,
    out_bhld: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    target_dtype = _resolve_cuda_compute_dtype(q)
    qc = (q.to(dtype=target_dtype) if q.dtype != target_dtype else q).contiguous()
    kc = (k.to(dtype=target_dtype) if k.dtype != target_dtype else k).contiguous()
    vc = (v.to(dtype=target_dtype) if (process_v and v.dtype != target_dtype) else v).contiguous() if process_v else qc
    v0c = (v0.to(dtype=target_dtype) if (process_v and has_v0 and v0.dtype != target_dtype) else v0).contiguous() if (process_v and has_v0) else vc

    B, L, H_Q, D = qc.shape
    H_KV = kc.shape[2]
    HALF_D = D // 2

    q_out_shape = (B, H_Q, L, D) if out_bhld else (B, L, H_Q, D)
    kv_out_shape = (B, H_KV, L, D) if out_bhld else (B, L, H_KV, D)

    if _HAS_TRITON and qc.is_cuda and D % 2 == 0 and D <= 512:
        q_out = torch.empty(q_out_shape, device=qc.device, dtype=target_dtype)
        k_out = torch.empty(kv_out_shape, device=qc.device, dtype=target_dtype)
        v_out = torch.empty(kv_out_shape, device=qc.device, dtype=target_dtype) if process_v else torch.empty((0,), device=qc.device, dtype=target_dtype)
        rstd_q = torch.empty((B * L, H_Q), device=qc.device, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=qc.device, dtype=torch.float32)
        rstd_k = torch.empty((B * L, H_KV), device=qc.device, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=qc.device, dtype=torch.float32)

        BLOCK_L = 16
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid = (triton.cdiv(L, BLOCK_L), B)
        _fa3d_qkv_prep_fwd_kernel[grid](
            qc, kc, vc, v0c,
            q_norm_w.contiguous(), k_norm_w.contiguous(),
            v_logit.contiguous() if (process_v and has_v0 and has_v_lam) else q_norm_w.contiguous(),
            cos.contiguous(), sin.contiguous(),
            q_out, k_out, v_out if process_v else k_out,
            rstd_q if use_q_norm else q_norm_w.contiguous(),
            rstd_k if use_k_norm else k_norm_w.contiguous(),
            L, n_prefix,
            H_Q=H_Q, H_KV=H_KV, HALF_D=HALF_D, eps=float(eps),
            USE_Q_NORM=use_q_norm, USE_K_NORM=use_k_norm, USE_ROPE=use_rope,
            PROCESS_V=process_v, HAS_V0=has_v0, HAS_V_LAM=has_v_lam,
            OUT_BHLD=out_bhld,
            BLOCK_L=BLOCK_L, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        return q_out, k_out, v_out, rstd_q, rstd_k

    qf, kf = qc.float(), kc.float()
    if use_q_norm:
        rstd_q = torch.rsqrt(qf.square().mean(dim=-1) + float(eps)).reshape(B * L, H_Q)
        qf = qf * rstd_q.view(B, L, H_Q, 1) * q_norm_w.float()
    else:
        rstd_q = torch.empty((0,), device=qc.device, dtype=torch.float32)
    if use_k_norm:
        rstd_k = torch.rsqrt(kf.square().mean(dim=-1) + float(eps)).reshape(B * L, H_KV)
        kf = kf * rstd_k.view(B, L, H_KV, 1) * k_norm_w.float()
    else:
        rstd_k = torch.empty((0,), device=qc.device, dtype=torch.float32)

    if use_rope:
        c_t = cos.float()[None, :, None, :]
        s_t = sin.float()[None, :, None, :]
        def _rot(t: torch.Tensor) -> torch.Tensor:
            if n_prefix > 0:
                pre, pat = t[:, :n_prefix], t[:, n_prefix:]
                p1, p2 = pat.chunk(2, dim=-1)
                return torch.cat([pre, torch.cat([p1 * c_t - p2 * s_t, p1 * s_t + p2 * c_t], dim=-1)], dim=1)
            p1, p2 = t.chunk(2, dim=-1)
            return torch.cat([p1 * c_t - p2 * s_t, p1 * s_t + p2 * c_t], dim=-1)
        qf = _rot(qf)
        kf = _rot(kf)

    q_out = qf.to(dtype=target_dtype)
    k_out = kf.to(dtype=target_dtype)
    if process_v:
        vf = vc.float()
        if has_v0:
            lam = torch.sigmoid(v_logit.float()).view(1, 1, H_KV, 1) if has_v_lam else 0.5
            vf = (1.0 - lam) * vf + lam * v0c.float()
        v_out = vf.to(dtype=target_dtype)
    else:
        v_out = torch.empty((0,), device=qc.device, dtype=target_dtype)

    if out_bhld:
        q_out = q_out.transpose(1, 2).contiguous()
        k_out = k_out.transpose(1, 2).contiguous()
        if process_v:
            v_out = v_out.transpose(1, 2).contiguous()
    return q_out, k_out, v_out, rstd_q, rstd_k


@_vos_fa3d_qkv_prep_v1_fwd.register_fake
def _(
    q, k, v, v0, q_norm_w, k_norm_w, v_logit, cos, sin,
    eps, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
):
    B, L, H_Q, D = q.shape
    H_KV = k.shape[2]
    q_sh = (B, H_Q, L, D) if out_bhld else (B, L, H_Q, D)
    kv_sh = (B, H_KV, L, D) if out_bhld else (B, L, H_KV, D)
    return (
        torch.empty(q_sh, device=q.device, dtype=q.dtype),
        torch.empty(kv_sh, device=q.device, dtype=q.dtype),
        torch.empty(kv_sh, device=q.device, dtype=q.dtype) if process_v else torch.empty((0,), device=q.device, dtype=q.dtype),
        torch.empty((B * L, H_Q), device=q.device, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=q.device, dtype=torch.float32),
        torch.empty((B * L, H_KV), device=q.device, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=q.device, dtype=torch.float32),
    )


@torch.library.custom_op("second_opt::vos_fa3d_qkv_prep_v1_bwd", mutates_args=())
def _vos_fa3d_qkv_prep_v1_bwd(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dq_out: torch.Tensor,
    dk_out: torch.Tensor,
    dv_out: torch.Tensor,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    process_v: bool,
    has_v0: bool,
    has_v_lam: bool,
    out_bhld: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    target_dtype = _resolve_cuda_compute_dtype(q_in)
    qc = (q_in.to(dtype=target_dtype) if q_in.dtype != target_dtype else q_in).contiguous()
    kc = (k_in.to(dtype=target_dtype) if k_in.dtype != target_dtype else k_in).contiguous()
    vc = (v_in.to(dtype=target_dtype) if (process_v and v_in.dtype != target_dtype) else v_in).contiguous() if process_v else qc
    v0c = (v0.to(dtype=target_dtype) if (process_v and has_v0 and v0.dtype != target_dtype) else v0).contiguous() if (process_v and has_v0) else vc

    B, L, H_Q, D = qc.shape
    H_KV = kc.shape[2]
    HALF_D = D // 2

    dqo = dq_out if dq_out.stride(-1) == 1 else dq_out.contiguous()
    dko = dk_out if dk_out.stride(-1) == 1 else dk_out.contiguous()
    dvo = (dv_out if dv_out.stride(-1) == 1 else dv_out.contiguous()) if process_v else dko

    if out_bhld:
        sq_b, sq_h, sq_l, _ = dqo.stride()
        sk_b, sk_h, sk_l, _ = dko.stride()
        sv_b, sv_h, sv_l, _ = dvo.stride()
    else:
        sq_b, sq_l, sq_h, _ = dqo.stride()
        sk_b, sk_l, sk_h, _ = dko.stride()
        sv_b, sv_l, sv_h, _ = dvo.stride()

    if _HAS_TRITON and qc.is_cuda and D % 2 == 0 and D <= 512:
        dq_in = torch.empty((B, L, H_Q, D), device=qc.device, dtype=target_dtype)
        dk_in = torch.empty((B, L, H_KV, D), device=qc.device, dtype=target_dtype)
        dv_in = torch.empty((B, L, H_KV, D), device=qc.device, dtype=target_dtype) if process_v else torch.empty((0,), device=qc.device, dtype=target_dtype)
        dv0 = torch.empty((B, L, H_KV, D), device=qc.device, dtype=target_dtype) if (process_v and has_v0) else torch.empty((0,), device=qc.device, dtype=target_dtype)

        BLOCK_L = 16
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        n_tiles_l = triton.cdiv(L, BLOCK_L)
        total_tiles = B * n_tiles_l
        target_progs = 592
        tiles_per_prog = max(1, triton.cdiv(total_tiles, target_progs))
        n_progs = triton.cdiv(total_tiles, tiles_per_prog)

        dqw_part = torch.empty((n_progs, D), device=qc.device, dtype=torch.float32) if use_q_norm else torch.empty((1,), device=qc.device, dtype=torch.float32)
        dkw_part = torch.empty((n_progs, D), device=qc.device, dtype=torch.float32) if use_k_norm else torch.empty((1,), device=qc.device, dtype=torch.float32)
        dvlam_part = torch.empty((n_progs, H_KV), device=qc.device, dtype=torch.float32) if (process_v and has_v0 and has_v_lam) else torch.empty((1,), device=qc.device, dtype=torch.float32)

        _fa3d_qkv_prep_bwd_kernel[(n_progs,)](
            qc, kc, vc, v0c,
            q_norm_w.contiguous(), k_norm_w.contiguous(),
            v_logit.contiguous() if (process_v and has_v0 and has_v_lam) else q_norm_w.contiguous(),
            rstd_q.contiguous() if use_q_norm else q_norm_w.contiguous(),
            rstd_k.contiguous() if use_k_norm else k_norm_w.contiguous(),
            cos.contiguous(), sin.contiguous(),
            dqo, dko, dvo,
            dq_in, dk_in, dv_in if process_v else dk_in, dv0 if (process_v and has_v0) else dk_in,
            dqw_part, dkw_part, dvlam_part,
            sq_b, sq_l, sq_h,
            sk_b, sk_l, sk_h,
            sv_b, sv_l, sv_h,
            B, L, n_prefix,
            n_tiles_l, total_tiles, tiles_per_prog,
            H_Q=H_Q, H_KV=H_KV, HALF_D=HALF_D,
            USE_Q_NORM=use_q_norm, USE_K_NORM=use_k_norm, USE_ROPE=use_rope,
            PROCESS_V=process_v, HAS_V0=has_v0, HAS_V_LAM=has_v_lam,
            BLOCK_L=BLOCK_L, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        dqw = dqw_part.sum(dim=0).to(dtype=q_norm_w.dtype) if use_q_norm else torch.empty((0,), device=qc.device, dtype=q_norm_w.dtype)
        dkw = dkw_part.sum(dim=0).to(dtype=k_norm_w.dtype) if use_k_norm else torch.empty((0,), device=qc.device, dtype=k_norm_w.dtype)
        dvlam = dvlam_part.sum(dim=0).to(dtype=v_logit.dtype) if (process_v and has_v0 and has_v_lam) else torch.empty((0,), device=qc.device, dtype=v_logit.dtype)
        return dq_in, dk_in, dv_in, dv0, dqw, dkw, dvlam

    dq_blhd = dqo.transpose(1, 2).float() if out_bhld else dqo.float()
    dk_blhd = dko.transpose(1, 2).float() if out_bhld else dko.float()
    if use_rope:
        c_t = cos.float()[None, :, None, :]
        s_t = sin.float()[None, :, None, :]
        def _inv_rot(t: torch.Tensor) -> torch.Tensor:
            if n_prefix > 0:
                pre, pat = t[:, :n_prefix], t[:, n_prefix:]
                p1, p2 = pat.chunk(2, dim=-1)
                return torch.cat([pre, torch.cat([p1 * c_t + p2 * s_t, -p1 * s_t + p2 * c_t], dim=-1)], dim=1)
            p1, p2 = t.chunk(2, dim=-1)
            return torch.cat([p1 * c_t + p2 * s_t, -p1 * s_t + p2 * c_t], dim=-1)
        duq = _inv_rot(dq_blhd)
        duk = _inv_rot(dk_blhd)
    else:
        duq, duk = dq_blhd, dk_blhd

    if use_q_norm:
        rq = rstd_q.view(B, L, H_Q, 1).float()
        xhq = qc.float() * rq
        dqw = (duq * xhq).sum(dim=(0, 1, 2)).to(dtype=q_norm_w.dtype)
        wduq = duq * q_norm_w.float()
        cq = (wduq * xhq).mean(dim=-1, keepdim=True)
        dq_in = ((wduq - xhq * cq) * rq).to(dtype=target_dtype)
    else:
        dq_in = duq.to(dtype=target_dtype)
        dqw = torch.empty((0,), device=qc.device, dtype=q_norm_w.dtype)

    if use_k_norm:
        rk = rstd_k.view(B, L, H_KV, 1).float()
        xhk = kc.float() * rk
        dkw = (duk * xhk).sum(dim=(0, 1, 2)).to(dtype=k_norm_w.dtype)
        wduk = duk * k_norm_w.float()
        ck = (wduk * xhk).mean(dim=-1, keepdim=True)
        dk_in = ((wduk - xhk * ck) * rk).to(dtype=target_dtype)
    else:
        dk_in = duk.to(dtype=target_dtype)
        dkw = torch.empty((0,), device=qc.device, dtype=k_norm_w.dtype)

    if process_v:
        dv_blhd = dvo.transpose(1, 2).float() if out_bhld else dvo.float()
        if has_v0:
            lam = torch.sigmoid(v_logit.float()).view(1, 1, H_KV, 1) if has_v_lam else 0.5
            dv_in = ((1.0 - lam) * dv_blhd).to(dtype=target_dtype)
            dv0 = (lam * dv_blhd).to(dtype=target_dtype)
            if has_v_lam:
                dlam = (dv_blhd * (v0c.float() - vc.float())).sum(dim=(0, 1, 3))
                lam_1d = torch.sigmoid(v_logit.float())
                dvlam = (dlam * lam_1d * (1.0 - lam_1d)).to(dtype=v_logit.dtype)
            else:
                dvlam = torch.empty((0,), device=qc.device, dtype=v_logit.dtype)
        else:
            dv_in = dv_blhd.to(dtype=target_dtype)
            dv0 = torch.empty((0,), device=qc.device, dtype=target_dtype)
            dvlam = torch.empty((0,), device=qc.device, dtype=v_logit.dtype)
    else:
        dv_in = torch.empty((0,), device=qc.device, dtype=target_dtype)
        dv0 = torch.empty((0,), device=qc.device, dtype=target_dtype)
        dvlam = torch.empty((0,), device=qc.device, dtype=v_logit.dtype)

    return dq_in, dk_in, dv_in, dv0, dqw, dkw, dvlam


@_vos_fa3d_qkv_prep_v1_bwd.register_fake
def _(
    q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k, cos, sin,
    dq_out, dk_out, dv_out, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
):
    B, L, H_Q, D = q_in.shape
    H_KV = k_in.shape[2]
    dt = q_in.dtype
    return (
        torch.empty((B, L, H_Q, D), device=q_in.device, dtype=dt),
        torch.empty((B, L, H_KV, D), device=q_in.device, dtype=dt),
        torch.empty((B, L, H_KV, D), device=q_in.device, dtype=dt) if process_v else torch.empty((0,), device=q_in.device, dtype=dt),
        torch.empty((B, L, H_KV, D), device=q_in.device, dtype=dt) if (process_v and has_v0) else torch.empty((0,), device=q_in.device, dtype=dt),
        torch.empty((D,), device=q_in.device, dtype=q_norm_w.dtype) if use_q_norm else torch.empty((0,), device=q_in.device, dtype=q_norm_w.dtype),
        torch.empty((D,), device=q_in.device, dtype=k_norm_w.dtype) if use_k_norm else torch.empty((0,), device=q_in.device, dtype=k_norm_w.dtype),
        torch.empty((H_KV,), device=q_in.device, dtype=v_logit.dtype) if (process_v and has_v0 and has_v_lam) else torch.empty((0,), device=q_in.device, dtype=v_logit.dtype),
    )


@torch.library.custom_op("second_opt::vos_fa3d_asym_qkv_prep_v1_fwd", mutates_args=())
def _vos_fa3d_asym_qkv_prep_v1_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    k_cos: torch.Tensor,
    k_sin: torch.Tensor,
    eps: float,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    process_v: bool,
    has_v0: bool,
    has_v_lam: bool,
    out_bhld: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    target_dtype = _resolve_cuda_compute_dtype(q)
    qc = (q.to(dtype=target_dtype) if q.dtype != target_dtype else q).contiguous()
    kc = (k.to(dtype=target_dtype) if k.dtype != target_dtype else k).contiguous()
    vc = (v.to(dtype=target_dtype) if (process_v and v.dtype != target_dtype) else v).contiguous() if process_v else kc
    v0c = (v0.to(dtype=target_dtype) if (process_v and has_v0 and v0.dtype != target_dtype) else v0).contiguous() if (process_v and has_v0) else vc

    B, L_q, H_Q, D = qc.shape
    L_kv = kc.shape[1]
    H_KV = kc.shape[2]
    HALF_D = D // 2

    q_out_shape = (B, H_Q, L_q, D) if out_bhld else (B, L_q, H_Q, D)
    kv_out_shape = (B, H_KV, L_kv, D) if out_bhld else (B, L_kv, H_KV, D)

    if _HAS_TRITON and qc.is_cuda and D % 2 == 0 and D <= 512:
        q_out = torch.empty(q_out_shape, device=qc.device, dtype=target_dtype)
        k_out = torch.empty(kv_out_shape, device=qc.device, dtype=target_dtype)
        v_out = torch.empty(kv_out_shape, device=qc.device, dtype=target_dtype) if process_v else torch.empty((0,), device=qc.device, dtype=target_dtype)
        rstd_q = torch.empty((B * L_q, H_Q), device=qc.device, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=qc.device, dtype=torch.float32)
        rstd_k = torch.empty((B * L_kv, H_KV), device=qc.device, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=qc.device, dtype=torch.float32)

        BLOCK_L = 16
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        batched_k_rope = bool(use_rope and k_cos.ndim == 3)
        grid = (triton.cdiv(max(L_q, L_kv), BLOCK_L), B)
        _fa3d_asym_qkv_prep_fwd_kernel[grid](
            qc, kc, vc, v0c,
            q_norm_w.contiguous(), k_norm_w.contiguous(),
            v_logit.contiguous() if (process_v and has_v0 and has_v_lam) else q_norm_w.contiguous(),
            q_cos.contiguous(), q_sin.contiguous(),
            k_cos.contiguous(), k_sin.contiguous(),
            q_out, k_out, v_out if process_v else k_out,
            rstd_q if use_q_norm else q_norm_w.contiguous(),
            rstd_k if use_k_norm else k_norm_w.contiguous(),
            L_q, L_kv, n_prefix,
            H_Q=H_Q, H_KV=H_KV, HALF_D=HALF_D, eps=float(eps),
            USE_Q_NORM=use_q_norm, USE_K_NORM=use_k_norm, USE_ROPE=use_rope,
            PROCESS_V=process_v, HAS_V0=has_v0, HAS_V_LAM=has_v_lam,
            OUT_BHLD=out_bhld,
            BATCHED_K_ROPE=batched_k_rope,
            BLOCK_L=BLOCK_L, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        return q_out, k_out, v_out, rstd_q, rstd_k

    qf, kf = qc.float(), kc.float()
    if use_q_norm:
        rstd_q = torch.rsqrt(qf.square().mean(dim=-1) + float(eps)).reshape(B * L_q, H_Q)
        qf = qf * rstd_q.view(B, L_q, H_Q, 1) * q_norm_w.float()
    else:
        rstd_q = torch.empty((0,), device=qc.device, dtype=torch.float32)
    if use_k_norm:
        rstd_k = torch.rsqrt(kf.square().mean(dim=-1) + float(eps)).reshape(B * L_kv, H_KV)
        kf = kf * rstd_k.view(B, L_kv, H_KV, 1) * k_norm_w.float()
    else:
        rstd_k = torch.empty((0,), device=qc.device, dtype=torch.float32)

    if use_rope:
        def _rot(t: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            c_t = c.float()[:, :, None, :] if c.ndim == 3 else c.float()[None, :, None, :]
            s_t = s.float()[:, :, None, :] if s.ndim == 3 else s.float()[None, :, None, :]
            if n_prefix > 0:
                pre, pat = t[:, :n_prefix], t[:, n_prefix:]
                p1, p2 = pat.chunk(2, dim=-1)
                return torch.cat([pre, torch.cat([p1 * c_t - p2 * s_t, p1 * s_t + p2 * c_t], dim=-1)], dim=1)
            p1, p2 = t.chunk(2, dim=-1)
            return torch.cat([p1 * c_t - p2 * s_t, p1 * s_t + p2 * c_t], dim=-1)
        qf = _rot(qf, q_cos, q_sin)
        kf = _rot(kf, k_cos, k_sin)

    q_out = qf.to(dtype=target_dtype)
    k_out = kf.to(dtype=target_dtype)
    if process_v:
        vf = vc.float()
        if has_v0:
            lam = torch.sigmoid(v_logit.float()).view(1, 1, H_KV, 1) if has_v_lam else 0.5
            vf = (1.0 - lam) * vf + lam * v0c.float()
        v_out = vf.to(dtype=target_dtype)
    else:
        v_out = torch.empty((0,), device=qc.device, dtype=target_dtype)

    if out_bhld:
        q_out = q_out.transpose(1, 2).contiguous()
        k_out = k_out.transpose(1, 2).contiguous()
        if process_v:
            v_out = v_out.transpose(1, 2).contiguous()
    return q_out, k_out, v_out, rstd_q, rstd_k


@_vos_fa3d_asym_qkv_prep_v1_fwd.register_fake
def _(
    q, k, v, v0, q_norm_w, k_norm_w, v_logit, q_cos, q_sin, k_cos, k_sin,
    eps, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
):
    B, L_q, H_Q, D = q.shape
    L_kv = k.shape[1]
    H_KV = k.shape[2]
    q_sh = (B, H_Q, L_q, D) if out_bhld else (B, L_q, H_Q, D)
    kv_sh = (B, H_KV, L_kv, D) if out_bhld else (B, L_kv, H_KV, D)
    return (
        torch.empty(q_sh, device=q.device, dtype=q.dtype),
        torch.empty(kv_sh, device=q.device, dtype=q.dtype),
        torch.empty(kv_sh, device=q.device, dtype=q.dtype) if process_v else torch.empty((0,), device=q.device, dtype=q.dtype),
        torch.empty((B * L_q, H_Q), device=q.device, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=q.device, dtype=torch.float32),
        torch.empty((B * L_kv, H_KV), device=q.device, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=q.device, dtype=torch.float32),
    )


@torch.library.custom_op("second_opt::vos_fa3d_asym_qkv_prep_v1_bwd", mutates_args=())
def _vos_fa3d_asym_qkv_prep_v1_bwd(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    k_cos: torch.Tensor,
    k_sin: torch.Tensor,
    dq_out: torch.Tensor,
    dk_out: torch.Tensor,
    dv_out: torch.Tensor,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    process_v: bool,
    has_v0: bool,
    has_v_lam: bool,
    out_bhld: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    target_dtype = _resolve_cuda_compute_dtype(q_in)
    qc = (q_in.to(dtype=target_dtype) if q_in.dtype != target_dtype else q_in).contiguous()
    kc = (k_in.to(dtype=target_dtype) if k_in.dtype != target_dtype else k_in).contiguous()
    vc = (v_in.to(dtype=target_dtype) if (process_v and v_in.dtype != target_dtype) else v_in).contiguous() if process_v else kc
    v0c = (v0.to(dtype=target_dtype) if (process_v and has_v0 and v0.dtype != target_dtype) else v0).contiguous() if (process_v and has_v0) else vc

    B, L_q, H_Q, D = qc.shape
    L_kv = kc.shape[1]
    H_KV = kc.shape[2]
    HALF_D = D // 2

    dqo = dq_out if dq_out.stride(-1) == 1 else dq_out.contiguous()
    dko = dk_out if dk_out.stride(-1) == 1 else dk_out.contiguous()
    dvo = (dv_out if dv_out.stride(-1) == 1 else dv_out.contiguous()) if process_v else dko

    if out_bhld:
        sq_b, sq_h, sq_l, _ = dqo.stride()
        sk_b, sk_h, sk_l, _ = dko.stride()
        sv_b, sv_h, sv_l, _ = dvo.stride()
    else:
        sq_b, sq_l, sq_h, _ = dqo.stride()
        sk_b, sk_l, sk_h, _ = dko.stride()
        sv_b, sv_l, sv_h, _ = dvo.stride()

    if _HAS_TRITON and qc.is_cuda and D % 2 == 0 and D <= 512:
        dq_in = torch.empty((B, L_q, H_Q, D), device=qc.device, dtype=target_dtype)
        dk_in = torch.empty((B, L_kv, H_KV, D), device=qc.device, dtype=target_dtype)
        dv_in = torch.empty((B, L_kv, H_KV, D), device=qc.device, dtype=target_dtype) if process_v else torch.empty((0,), device=qc.device, dtype=target_dtype)
        dv0 = torch.empty((B, L_kv, H_KV, D), device=qc.device, dtype=target_dtype) if (process_v and has_v0) else torch.empty((0,), device=qc.device, dtype=target_dtype)

        BLOCK_L = 16
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        n_tiles_l = triton.cdiv(max(L_q, L_kv), BLOCK_L)
        total_tiles = B * n_tiles_l
        target_progs = 592
        tiles_per_prog = max(1, triton.cdiv(total_tiles, target_progs))
        n_progs = triton.cdiv(total_tiles, tiles_per_prog)

        dqw_part = torch.empty((n_progs, D), device=qc.device, dtype=torch.float32) if use_q_norm else torch.empty((1,), device=qc.device, dtype=torch.float32)
        dkw_part = torch.empty((n_progs, D), device=qc.device, dtype=torch.float32) if use_k_norm else torch.empty((1,), device=qc.device, dtype=torch.float32)
        dvlam_part = torch.empty((n_progs, H_KV), device=qc.device, dtype=torch.float32) if (process_v and has_v0 and has_v_lam) else torch.empty((1,), device=qc.device, dtype=torch.float32)

        batched_k_rope = bool(use_rope and k_cos.ndim == 3)
        _fa3d_asym_qkv_prep_bwd_kernel[(n_progs,)](
            qc, kc, vc, v0c,
            q_norm_w.contiguous(), k_norm_w.contiguous(),
            v_logit.contiguous() if (process_v and has_v0 and has_v_lam) else q_norm_w.contiguous(),
            rstd_q.contiguous() if use_q_norm else q_norm_w.contiguous(),
            rstd_k.contiguous() if use_k_norm else k_norm_w.contiguous(),
            q_cos.contiguous(), q_sin.contiguous(),
            k_cos.contiguous(), k_sin.contiguous(),
            dqo, dko, dvo,
            dq_in, dk_in, dv_in if process_v else dk_in, dv0 if (process_v and has_v0) else dk_in,
            dqw_part, dkw_part, dvlam_part,
            sq_b, sq_l, sq_h,
            sk_b, sk_l, sk_h,
            sv_b, sv_l, sv_h,
            B, L_q, L_kv, n_prefix,
            n_tiles_l, total_tiles, tiles_per_prog,
            H_Q=H_Q, H_KV=H_KV, HALF_D=HALF_D,
            USE_Q_NORM=use_q_norm, USE_K_NORM=use_k_norm, USE_ROPE=use_rope,
            PROCESS_V=process_v, HAS_V0=has_v0, HAS_V_LAM=has_v_lam,
            BATCHED_K_ROPE=batched_k_rope,
            BLOCK_L=BLOCK_L, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        dqw = dqw_part.sum(dim=0).to(dtype=q_norm_w.dtype) if use_q_norm else torch.empty((0,), device=qc.device, dtype=q_norm_w.dtype)
        dkw = dkw_part.sum(dim=0).to(dtype=k_norm_w.dtype) if use_k_norm else torch.empty((0,), device=qc.device, dtype=k_norm_w.dtype)
        dvlam = dvlam_part.sum(dim=0).to(dtype=v_logit.dtype) if (process_v and has_v0 and has_v_lam) else torch.empty((0,), device=qc.device, dtype=v_logit.dtype)
        return dq_in, dk_in, dv_in, dv0, dqw, dkw, dvlam

    dq_blhd = dqo.transpose(1, 2).float() if out_bhld else dqo.float()
    dk_blhd = dko.transpose(1, 2).float() if out_bhld else dko.float()
    if use_rope:
        def _inv_rot(t: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            c_t = c.float()[:, :, None, :] if c.ndim == 3 else c.float()[None, :, None, :]
            s_t = s.float()[:, :, None, :] if s.ndim == 3 else s.float()[None, :, None, :]
            if n_prefix > 0:
                pre, pat = t[:, :n_prefix], t[:, n_prefix:]
                p1, p2 = pat.chunk(2, dim=-1)
                return torch.cat([pre, torch.cat([p1 * c_t + p2 * s_t, -p1 * s_t + p2 * c_t], dim=-1)], dim=1)
            p1, p2 = t.chunk(2, dim=-1)
            return torch.cat([p1 * c_t + p2 * s_t, -p1 * s_t + p2 * c_t], dim=-1)
        duq = _inv_rot(dq_blhd, q_cos, q_sin)
        duk = _inv_rot(dk_blhd, k_cos, k_sin)
    else:
        duq, duk = dq_blhd, dk_blhd

    if use_q_norm:
        rq = rstd_q.view(B, L_q, H_Q, 1).float()
        xhq = qc.float() * rq
        dqw = (duq * xhq).sum(dim=(0, 1, 2)).to(dtype=q_norm_w.dtype)
        wduq = duq * q_norm_w.float()
        cq = (wduq * xhq).mean(dim=-1, keepdim=True)
        dq_in = ((wduq - xhq * cq) * rq).to(dtype=target_dtype)
    else:
        dq_in = duq.to(dtype=target_dtype)
        dqw = torch.empty((0,), device=qc.device, dtype=q_norm_w.dtype)

    if use_k_norm:
        rk = rstd_k.view(B, L_kv, H_KV, 1).float()
        xhk = kc.float() * rk
        dkw = (duk * xhk).sum(dim=(0, 1, 2)).to(dtype=k_norm_w.dtype)
        wduk = duk * k_norm_w.float()
        ck = (wduk * xhk).mean(dim=-1, keepdim=True)
        dk_in = ((wduk - xhk * ck) * rk).to(dtype=target_dtype)
    else:
        dk_in = duk.to(dtype=target_dtype)
        dkw = torch.empty((0,), device=qc.device, dtype=k_norm_w.dtype)

    if process_v:
        dv_blhd = dvo.transpose(1, 2).float() if out_bhld else dvo.float()
        if has_v0:
            lam = torch.sigmoid(v_logit.float()).view(1, 1, H_KV, 1) if has_v_lam else 0.5
            dv_in = ((1.0 - lam) * dv_blhd).to(dtype=target_dtype)
            dv0 = (lam * dv_blhd).to(dtype=target_dtype)
            if has_v_lam:
                dlam = (dv_blhd * (v0c.float() - vc.float())).sum(dim=(0, 1, 3))
                lam_1d = torch.sigmoid(v_logit.float())
                dvlam = (dlam * lam_1d * (1.0 - lam_1d)).to(dtype=v_logit.dtype)
            else:
                dvlam = torch.empty((0,), device=qc.device, dtype=v_logit.dtype)
        else:
            dv_in = dv_blhd.to(dtype=target_dtype)
            dv0 = torch.empty((0,), device=qc.device, dtype=target_dtype)
            dvlam = torch.empty((0,), device=qc.device, dtype=v_logit.dtype)
    else:
        dv_in = torch.empty((0,), device=qc.device, dtype=target_dtype)
        dv0 = torch.empty((0,), device=qc.device, dtype=target_dtype)
        dvlam = torch.empty((0,), device=qc.device, dtype=v_logit.dtype)

    return dq_in, dk_in, dv_in, dv0, dqw, dkw, dvlam


@_vos_fa3d_asym_qkv_prep_v1_bwd.register_fake
def _(
    q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k, q_cos, q_sin, k_cos, k_sin,
    dq_out, dk_out, dv_out, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
):
    B, L_q, H_Q, D = q_in.shape
    L_kv = k_in.shape[1]
    H_KV = k_in.shape[2]
    dt = q_in.dtype
    return (
        torch.empty((B, L_q, H_Q, D), device=q_in.device, dtype=dt),
        torch.empty((B, L_kv, H_KV, D), device=q_in.device, dtype=dt),
        torch.empty((B, L_kv, H_KV, D), device=q_in.device, dtype=dt) if process_v else torch.empty((0,), device=q_in.device, dtype=dt),
        torch.empty((B, L_kv, H_KV, D), device=q_in.device, dtype=dt) if (process_v and has_v0) else torch.empty((0,), device=q_in.device, dtype=dt),
        torch.empty((D,), device=q_in.device, dtype=q_norm_w.dtype) if use_q_norm else torch.empty((0,), device=q_in.device, dtype=q_norm_w.dtype),
        torch.empty((D,), device=q_in.device, dtype=k_norm_w.dtype) if use_k_norm else torch.empty((0,), device=q_in.device, dtype=k_norm_w.dtype),
        torch.empty((H_KV,), device=q_in.device, dtype=v_logit.dtype) if (process_v and has_v0 and has_v_lam) else torch.empty((0,), device=q_in.device, dtype=v_logit.dtype),
    )


def _impl_mxfp8_quant_bhld_to_blc(
    x_bhld: torch.Tensor,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x_bhld.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, L, D] tensor, got shape {tuple(x_bhld.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x_bhld)
    xc = x_bhld.to(dtype=target_dtype) if x_bhld.dtype != target_dtype else x_bhld
    if xc.stride(-1) != 1:
        xc = xc.contiguous()
    B, H, L, D = xc.shape
    C = H * D
    if D % 32 != 0 or C % 32 != 0:
        raise ValueError(f"mxfp8_quant_bhld_to_blc_v1 requires D%32==0 and H*D%32==0, got H={H}, D={D}")
    R = B * L
    R_pad = _pad_up(R, 32)
    out_fp8 = torch.float8_e4m3fn
    dev = xc.device
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)

    if R == 0 or C == 0:
        return (
            torch.empty((R_pad, C), device=dev, dtype=out_fp8),
            torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((C, R_pad), device=dev, dtype=out_fp8) if dual_axis else torch.empty((0,), device=dev, dtype=out_fp8),
            torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=dev, dtype=torch.float8_e8m0fnu) if dual_axis else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )

    if _HAS_TRITON and xc.is_cuda:
        q_row = torch.empty((R_pad, C), device=dev, dtype=out_fp8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=dev, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, R_pad), device=dev, dtype=out_fp8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=dev, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=dev, dtype=out_fp8)
            s_col_u8 = torch.empty((0,), device=dev, dtype=torch.uint8)

        sb, sh, sl, _ = xc.stride()
        r_args = (
            xc,
            q_row,
            s_row_u8.view(-1).view(torch.uint32),
            q_col_t if dual_axis else q_row,
            s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
            sb, sh, sl,
            L, R, R_pad, C,
            num_r_tiles,
            num_c_tiles,
        )
        c_kw = {
            "D": D,
            "FP8_MAX": FP8_E4M3_MAX,
            "DUAL_AXIS": bool(dual_axis),
            "num_warps": 4,
        }
        ck_key = (
            "mxfp8_bhld_u32",
            dev.index,
            xc.dtype,
            D,
            bool(dual_axis),
            _s15_int_spec_tag(sb),
            _s15_int_spec_tag(sh),
            _s15_int_spec_tag(sl),
            _s15_int_spec_tag(L),
            _s15_int_spec_tag(R),
            _s15_int_spec_tag(R_pad),
            _s15_int_spec_tag(C),
            _s15_int_spec_tag(num_r_tiles),
            _s15_int_spec_tag(num_c_tiles),
        )
        _s15_fast_triton_launch(
            _mxfp8_quant_bhld_to_blc_kernel,
            ck_key,
            (num_r_tiles * 4, num_c_tiles),
            r_args,
            c_kw,
            dev,
        )
        return q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)

    x_2d = xc.transpose(1, 2).reshape(R, C).contiguous()
    x_pad = F.pad(x_2d, (0, 0, 0, R_pad - R)) if R_pad != R else x_2d
    q_row, s_row = _quantize_mxfp8_axis_pytorch(x_pad, out_is_e5m2=False)
    if dual_axis:
        q_col_t, s_col = _quantize_mxfp8_axis_pytorch(x_pad.t().contiguous(), out_is_e5m2=False)
    else:
        q_col_t = torch.empty((0,), device=dev, dtype=out_fp8)
        s_col = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


@torch.library.custom_op("second_opt::mxfp8_quant_bhld_to_blc_v1", mutates_args=())
def _mxfp8_quant_bhld_to_blc_v1(
    x_bhld: torch.Tensor,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_mxfp8_quant_bhld_to_blc(x_bhld, dual_axis)


def _exec_mxfp8_quant_bhld_to_blc(
    x_bhld: torch.Tensor,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        _HAS_TRITON
        and x_bhld.is_cuda
        and (not torch.compiler.is_compiling())
        and (type(x_bhld) is torch.Tensor or type(x_bhld) is nn.Parameter)
    ):
        return _impl_mxfp8_quant_bhld_to_blc(x_bhld, dual_axis)
    return _mxfp8_quant_bhld_to_blc_v1(x_bhld, dual_axis)


@_mxfp8_quant_bhld_to_blc_v1.register_fake
def _(x_bhld: torch.Tensor, dual_axis: bool):
    B, H, L, D = x_bhld.shape
    R = B * L
    C = H * D
    R_pad = _pad_up(R, 32)
    out_fp8 = torch.float8_e4m3fn
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    q_row = torch.empty((R_pad, C), device=x_bhld.device, dtype=out_fp8)
    s_row = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=x_bhld.device, dtype=torch.float8_e8m0fnu)
    if dual_axis:
        q_col_t = torch.empty((C, R_pad), device=x_bhld.device, dtype=out_fp8)
        s_col = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=x_bhld.device, dtype=torch.float8_e8m0fnu)
    else:
        q_col_t = torch.empty((0,), device=x_bhld.device, dtype=out_fp8)
        s_col = torch.empty((0,), device=x_bhld.device, dtype=torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


def _fa3d_qkv_prep_fwd_autocast(
    q, k, v, v0, q_norm_w, k_norm_w, v_logit, cos, sin,
    eps, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
):
    dt = torch.get_autocast_dtype("cuda")
    q_c = q.to(dtype=dt) if (q.is_cuda and q.dtype == torch.float32) else q
    k_c = k.to(dtype=dt) if (k.is_cuda and k.dtype == torch.float32) else k
    v_c = v.to(dtype=dt) if (process_v and v.is_cuda and v.dtype == torch.float32) else v
    v0_c = v0.to(dtype=dt) if (process_v and has_v0 and v0.is_cuda and v0.dtype == torch.float32) else v0
    with torch.amp.autocast("cuda", enabled=False):
        return _vos_fa3d_qkv_prep_v1_fwd(
            q_c, k_c, v_c, v0_c, q_norm_w, k_norm_w, v_logit, cos, sin,
            eps, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
        )


def _fa3d_qkv_prep_bwd_autocast(
    q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k, cos, sin,
    dq_out, dk_out, dv_out, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
):
    dt = torch.get_autocast_dtype("cuda")
    q_c = q_in.to(dtype=dt) if (q_in.is_cuda and q_in.dtype == torch.float32) else q_in
    k_c = k_in.to(dtype=dt) if (k_in.is_cuda and k_in.dtype == torch.float32) else k_in
    with torch.amp.autocast("cuda", enabled=False):
        return _vos_fa3d_qkv_prep_v1_bwd(
            q_c, k_c, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k, cos, sin,
            dq_out, dk_out, dv_out, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
        )


def _fa3d_asym_qkv_prep_fwd_autocast(
    q, k, v, v0, q_norm_w, k_norm_w, v_logit, q_cos, q_sin, k_cos, k_sin,
    eps, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
):
    dt = torch.get_autocast_dtype("cuda")
    q_c = q.to(dtype=dt) if (q.is_cuda and q.dtype == torch.float32) else q
    k_c = k.to(dtype=dt) if (k.is_cuda and k.dtype == torch.float32) else k
    v_c = v.to(dtype=dt) if (process_v and v.is_cuda and v.dtype == torch.float32) else v
    v0_c = v0.to(dtype=dt) if (process_v and has_v0 and v0.is_cuda and v0.dtype == torch.float32) else v0
    with torch.amp.autocast("cuda", enabled=False):
        return _vos_fa3d_asym_qkv_prep_v1_fwd(
            q_c, k_c, v_c, v0_c, q_norm_w, k_norm_w, v_logit, q_cos, q_sin, k_cos, k_sin,
            eps, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
        )


def _fa3d_asym_qkv_prep_bwd_autocast(
    q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k, q_cos, q_sin, k_cos, k_sin,
    dq_out, dk_out, dv_out, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
):
    dt = torch.get_autocast_dtype("cuda")
    q_c = q_in.to(dtype=dt) if (q_in.is_cuda and q_in.dtype == torch.float32) else q_in
    k_c = k_in.to(dtype=dt) if (k_in.is_cuda and k_in.dtype == torch.float32) else k_in
    v_c = v_in.to(dtype=dt) if (process_v and v_in.is_cuda and v_in.dtype == torch.float32) else v_in
    v0_c = v0.to(dtype=dt) if (process_v and has_v0 and v0.is_cuda and v0.dtype == torch.float32) else v0
    with torch.amp.autocast("cuda", enabled=False):
        return _vos_fa3d_asym_qkv_prep_v1_bwd(
            q_c, k_c, v_c, v0_c, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k, q_cos, q_sin, k_cos, k_sin,
            dq_out, dk_out, dv_out, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
        )


def _mxfp8_quant_bhld_to_blc_autocast(x_bhld: torch.Tensor, dual_axis: bool):
    dt = torch.get_autocast_dtype("cuda")
    x_c = x_bhld.to(dtype=dt) if (x_bhld.is_cuda and x_bhld.dtype == torch.float32) else x_bhld
    with torch.amp.autocast("cuda", enabled=False):
        return _mxfp8_quant_bhld_to_blc_v1(x_c, dual_axis)


_SECOND_OPT_FA3D_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")
_SECOND_OPT_FA3D_AUTOCAST_LIB.impl("vos_fa3d_qkv_prep_v1_fwd", _fa3d_qkv_prep_fwd_autocast, "AutocastCUDA")
_SECOND_OPT_FA3D_AUTOCAST_LIB.impl("vos_fa3d_qkv_prep_v1_bwd", _fa3d_qkv_prep_bwd_autocast, "AutocastCUDA")
_SECOND_OPT_FA3D_AUTOCAST_LIB.impl("vos_fa3d_asym_qkv_prep_v1_fwd", _fa3d_asym_qkv_prep_fwd_autocast, "AutocastCUDA")
_SECOND_OPT_FA3D_AUTOCAST_LIB.impl("vos_fa3d_asym_qkv_prep_v1_bwd", _fa3d_asym_qkv_prep_bwd_autocast, "AutocastCUDA")
_SECOND_OPT_FA3D_AUTOCAST_LIB.impl("mxfp8_quant_bhld_to_blc_v1", _mxfp8_quant_bhld_to_blc_autocast, "AutocastCUDA")

mxfp8_quant_bhld_to_blc_v1 = _mxfp8_quant_bhld_to_blc_v1


# =============================================================================
# Gen 7: Native Blackwell (`sm_100+`) cuDNN >= 9.25 FP8 FlashAttention (Opt-In)
# =============================================================================

STATIC_FP8_SDPA_TRAIN_LS: frozenset[int] = frozenset({
    # Verified B300 cuDNN 9.26 FP8 SDPA static training query lengths (512^2 + 640^2 + 1024^2, T=8/16/24/32):
    8200,    # 512^2 T=8 (`8 + 8*32*32`)
    8712,    # 512^2 T=16 SPRINT
    9224,    # 384^2 T=16
    12808,   # 640^2 T=8 (`8 + 8*40*40`)
    16392,   # 512^2 T=16 (`8 + 16*32*32`)
    25608,   # 640^2 T=16 (`8 + 16*40*40`)
    32776,   # 1024^2 T=8 (`8 + 8*64*64`, G23-B)
    65544,   # 1024^2 T=16 (`8 + 16*64*64`, G23-B)
    98312,   # 1024^2 T=24 (`8 + 24*64*64`, G23-B)
    131080,  # 1024^2 T=32 (`8 + 32*64*64`, G23-B)
})

STATIC_FP8_SDPA_ASYM_KV_LS: frozenset[int] = frozenset({
    3272,    # 512^2 T=8 AsymKV-TopK64 (`2824 + 7*64`)
    4408,    # 640^2 T=8 AsymKV (`8 + 1600 + 7*400`)
    4856,    # 640^2 T=8 AsymKV-TopK64 (`4408 + 7*64`)
    4872,    # 512^2 T=16 AsymKV (`8 + 1024 + 15*256`)
    5080,    # 640^2 T=8 AsymKV-TopK96 (`4408 + 7*96`)
    5832,    # 512^2 T=16 AsymKV-TopK64 (`4872 + 15*64`)
    7608,    # 640^2 T=16 AsymKV (`8 + 1600 + 15*400`)
    8568,    # 640^2 T=16 AsymKV-TopK64 (`7608 + 15*64`)
    9048,    # 640^2 T=16 AsymKV-TopK96 (`7608 + 15*96`)
    11272,   # 1024^2 T=8 AsymKV (`8 + 4096 + 7*1024`, G23-B)
    19464,   # 1024^2 T=16 AsymKV (`8 + 4096 + 15*1024`, G23-B)
    27656,   # 1024^2 T=24 AsymKV (`8 + 4096 + 23*1024`, G23-B)
    35848,   # 1024^2 T=32 AsymKV (`8 + 4096 + 31*1024`, G23-B)
})

# cuDNN v9 backend enums (`cudnn_graph_v9.h`)
_CUDNN_DT_FLOAT = 0
_CUDNN_DT_HALF = 1
_CUDNN_DT_BF16 = 9
_CUDNN_DT_FP8_E4M3 = 12

_CUDNN_T_HANDLE = 0
_CUDNN_T_DTYPE = 1
_CUDNN_T_BOOL = 2
_CUDNN_T_INT64 = 3
_CUDNN_T_VOID_P = 6
_CUDNN_T_HEUR = 8
_CUDNN_T_PW_MODE = 14
_CUDNN_T_DESC = 15
_CUDNN_T_RED_OP = 18

_CUDNN_D_PW = 0
_CUDNN_D_ENGCFG = 3
_CUDNN_D_HEUR = 4
_CUDNN_D_PLAN = 5
_CUDNN_D_OP_PW = 13
_CUDNN_D_GRAPH = 15
_CUDNN_D_VP = 16
_CUDNN_D_TENSOR = 17
_CUDNN_D_MM = 18
_CUDNN_D_OP_MM = 19
_CUDNN_D_RED = 21
_CUDNN_D_OP_RED = 22
_CUDNN_D_OP_RESHAPE = 31
_CUDNN_D_OP_SDPA_FWD = 41

_CUDNN_PW_MUL = 1
_CUDNN_PW_SUB = 9
_CUDNN_PW_EXP = 13
_CUDNN_RED_ADD = 0
_CUDNN_RED_AMAX = 4
_CUDNN_HEUR_MODE_A = 3

_CUDNN_INIT_LOCK = threading.Lock()
_CUDNN_PLAN_LOCK = threading.Lock()
_CUDNN_TLS = threading.local()

_CUDNN_LOADED = False
_CUDNN_AVAILABLE = False
_CUDNN_VERSION = 0
_CUDNN_LIB_BASE: Any = None
_CUDNN_LIB_GRAPH: Any = None

# Host-only descriptor caches + grow-on-demand per-device scratch (eliminates per-call ws/amax_sink churn)
_CUDNN_FWD_PLAN_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, int, list[Any]]] = {}
_CUDNN_BWD_PLAN_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, int, list[Any]]] = {}
_CUDNN_CONST_SCALARS_CACHE: dict[int, torch.Tensor] = {}
_CUDNN_DEV_CAP_CACHE: dict[int, bool] = {}
_CUDNN_DEV_SCRATCH_CACHE: dict[int, torch.Tensor] = {}
_CUDNN_FWD_UIDS = (ctypes.c_int64 * 14)(1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17)
_CUDNN_BWD_UIDS = (ctypes.c_int64 * 27)(
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    40, 41, 42, 43,
)


def _get_cudnn_dev_scratch(device: torch.device, ws_bytes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return persistent `16 B` `amax_sink[4]` + caching-allocator `ws_buf` (`0 B` persistent ws VRAM)."""
    need = max(int(ws_bytes), 16)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    capturing = bool(torch.cuda.is_current_stream_capturing())
    amax_sink = _CUDNN_DEV_SCRATCH_CACHE.get(dev_idx)
    if amax_sink is None:
        with torch.inference_mode(False):  # G18-C: never cache an inference tensor
            amax_sink = torch.empty((4,), device=device, dtype=torch.float32)
        if not capturing:
            _CUDNN_DEV_SCRATCH_CACHE[dev_idx] = amax_sink
    ws_buf = torch.empty((need,), device=device, dtype=torch.uint8)
    return amax_sink, ws_buf


def _get_cudnn_const_scalars(device: torch.device) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    t = _CUDNN_CONST_SCALARS_CACHE.get(dev_idx)
    if t is None:
        with _CUDNN_PLAN_LOCK:
            t = _CUDNN_CONST_SCALARS_CACHE.get(dev_idx)
            if t is None:
                with torch.inference_mode(False):  # G18-C: never cache an inference tensor
                    t = torch.tensor(
                        [1.0 / float(FP8_E4M3_MAX), float(FP8_E4M3_MAX), 1.0],
                        device=device,
                        dtype=torch.float32,
                    )
                _CUDNN_CONST_SCALARS_CACHE[dev_idx] = t
    return t


_CUDNN_SYSTEM_LIB_DIRS: tuple[str, ...] = (
    "/usr/local/cuda/lib64",
    "/usr/local/cuda/targets/x86_64-linux/lib",
    "/usr/local/cuda/targets/sbsa-linux/lib",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib/aarch64-linux-gnu",
    "/usr/lib64",
)


def _has_cudnn_pair(lib_dir: str) -> bool:
    return (
        bool(lib_dir)
        and os.path.isabs(lib_dir)
        and os.path.isfile(os.path.join(lib_dir, "libcudnn.so.9"))
        and os.path.isfile(os.path.join(lib_dir, "libcudnn_graph.so.9"))
    )


def _find_cudnn_lib_dir() -> str | None:
    """Return a verified absolute directory containing `libcudnn.so.9` and `libcudnn_graph.so.9`, or `None`."""
    try:
        import nvidia.cudnn as _nc  # type: ignore[import-not-found]

        roots: list[str] = []
        if getattr(_nc, "__file__", None):
            roots.append(os.path.dirname(_nc.__file__))
        if getattr(_nc, "__path__", None):
            roots.extend(list(_nc.__path__))
        for root in roots:
            if not root or not os.path.isabs(root):
                continue
            cand = os.path.realpath(os.path.join(root, "lib"))
            if _has_cudnn_pair(cand):
                return cand
    except Exception:
        pass
    try:
        torch_file = getattr(torch, "__file__", None)
        if torch_file and os.path.isabs(torch_file):
            cand = os.path.realpath(os.path.join(os.path.dirname(torch_file), "lib"))
            if _has_cudnn_pair(cand):
                return cand
    except Exception:
        pass
    for sp in sys.path:
        if not sp or not os.path.isabs(sp):
            continue
        cand = os.path.realpath(os.path.join(sp, "nvidia", "cudnn", "lib"))
        if _has_cudnn_pair(cand):
            return cand
    for sys_dir in _CUDNN_SYSTEM_LIB_DIRS:
        if not os.path.isdir(sys_dir):
            continue
        cand = os.path.realpath(sys_dir)
        if _has_cudnn_pair(cand):
            return cand
    return None


def _ensure_cudnn_loaded() -> bool:
    global _CUDNN_LOADED, _CUDNN_AVAILABLE, _CUDNN_VERSION, _CUDNN_LIB_BASE, _CUDNN_LIB_GRAPH
    if _CUDNN_LOADED:
        return _CUDNN_AVAILABLE
    with _CUDNN_INIT_LOCK:
        if _CUDNN_LOADED:
            return _CUDNN_AVAILABLE
        _CUDNN_LOADED = True
        try:
            lib_dir = _find_cudnn_lib_dir()
            if not lib_dir or not os.path.isabs(lib_dir):
                _CUDNN_AVAILABLE = False
                return False
            base_path = os.path.realpath(os.path.join(lib_dir, "libcudnn.so.9"))
            graph_path = os.path.realpath(os.path.join(lib_dir, "libcudnn_graph.so.9"))
            if not (
                os.path.isabs(base_path)
                and os.path.isfile(base_path)
                and os.path.isabs(graph_path)
                and os.path.isfile(graph_path)
            ):
                _CUDNN_AVAILABLE = False
                return False

            lb = ctypes.CDLL(base_path, mode=ctypes.RTLD_GLOBAL)
            lg = ctypes.CDLL(graph_path, mode=ctypes.RTLD_GLOBAL)

            c_vp, c_i, c_i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
            lb.cudnnGetVersion.argtypes = []
            lb.cudnnGetVersion.restype = ctypes.c_size_t
            lb.cudnnCreate.argtypes = [ctypes.POINTER(c_vp)]
            lb.cudnnCreate.restype = c_i
            lb.cudnnDestroy.argtypes = [c_vp]
            lb.cudnnDestroy.restype = c_i
            lb.cudnnSetStream.argtypes = [c_vp, c_vp]
            lb.cudnnSetStream.restype = c_i
            lb.cudnnGetErrorString.argtypes = [c_i]
            lb.cudnnGetErrorString.restype = ctypes.c_char_p

            lg.cudnnBackendCreateDescriptor.argtypes = [c_i, ctypes.POINTER(c_vp)]
            lg.cudnnBackendCreateDescriptor.restype = c_i
            lg.cudnnBackendDestroyDescriptor.argtypes = [c_vp]
            lg.cudnnBackendDestroyDescriptor.restype = c_i
            lg.cudnnBackendSetAttribute.argtypes = [c_vp, c_i, c_i, c_i64, c_vp]
            lg.cudnnBackendSetAttribute.restype = c_i
            lg.cudnnBackendGetAttribute.argtypes = [c_vp, c_i, c_i, c_i64, ctypes.POINTER(c_i64), c_vp]
            lg.cudnnBackendGetAttribute.restype = c_i
            lg.cudnnBackendFinalize.argtypes = [c_vp]
            lg.cudnnBackendFinalize.restype = c_i
            lg.cudnnBackendExecute.argtypes = [c_vp, c_vp, c_vp]
            lg.cudnnBackendExecute.restype = c_i

            ver = int(lb.cudnnGetVersion())
            _CUDNN_VERSION = ver
            _CUDNN_LIB_BASE = lb
            _CUDNN_LIB_GRAPH = lg
            _CUDNN_AVAILABLE = ver >= 92500
        except Exception:
            _CUDNN_AVAILABLE = False
        return _CUDNN_AVAILABLE


def is_cudnn_fp8_sdpa_available(device: torch.device | int | None = None) -> bool:
    """Return True if cuDNN >= 9.25 (`libcudnn_graph.so.9`) and a Blackwell (`sm_100+`) GPU are available."""
    if not torch.cuda.is_available():
        return False
    if not _ensure_cudnn_loaded():
        return False
    try:
        if device is None:
            dev_idx = torch.cuda.current_device()
        elif isinstance(device, int):
            dev_idx = device
        else:
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        ok = _CUDNN_DEV_CAP_CACHE.get(dev_idx)
        if ok is None:
            major, _minor = torch.cuda.get_device_capability(dev_idx)
            ok = major >= 10
            _CUDNN_DEV_CAP_CACHE[dev_idx] = ok
        return ok
    except Exception:
        return False


def get_cudnn_version() -> int:
    _ensure_cudnn_loaded()
    return _CUDNN_VERSION


def _cudnn_chk(status: int, msg: str = "") -> None:
    if status != 0:
        err = _CUDNN_LIB_BASE.cudnnGetErrorString(status).decode("utf-8", "replace")
        raise RuntimeError(f"cuDNN error {status} ({err}) at {msg}")


def _get_cudnn_thread_handle(device: torch.device) -> ctypes.c_void_p:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    handles: dict[int, ctypes.c_void_p] | None = getattr(_CUDNN_TLS, "handles", None)
    if handles is None:
        handles = {}
        _CUDNN_TLS.handles = handles
    handle = handles.get(dev_idx)
    if handle is None:
        with torch.cuda.device(dev_idx):
            h = ctypes.c_void_p()
            _cudnn_chk(_CUDNN_LIB_BASE.cudnnCreate(ctypes.byref(h)), "cudnnCreate")
            handles[dev_idx] = h
            handle = h
    stream_ptr = torch.cuda.current_stream(dev_idx).cuda_stream
    _cudnn_chk(_CUDNN_LIB_BASE.cudnnSetStream(handle, ctypes.c_void_p(stream_ptr)), "cudnnSetStream")
    return handle


def _cudnn_mk_tensor(
    uid: int,
    dtype: int,
    dims: tuple[int, ...] | list[int],
    strides: tuple[int, ...] | list[int],
    *,
    virtual: bool = False,
    by_val: bool = False,
    alignment: int = 16,
) -> ctypes.c_void_p:
    c_vp, c_i, c_i64, c_b = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_bool
    d = c_vp()
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_TENSOR, ctypes.byref(d)), f"t{uid}")
    _u, _dt, _al = c_i64(uid), c_i(dtype), c_i64(int(alignment))
    _dm = (c_i64 * len(dims))(*dims)
    _st = (c_i64 * len(strides))(*strides)
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(d, 906, _CUDNN_T_INT64, 1, ctypes.byref(_u)), "uid")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(d, 901, _CUDNN_T_DTYPE, 1, ctypes.byref(_dt)), "dt")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(d, 900, _CUDNN_T_INT64, 1, ctypes.byref(_al)), "al")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(d, 902, _CUDNN_T_INT64, len(dims), _dm), "dm")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(d, 903, _CUDNN_T_INT64, len(strides), _st), "st")
    if virtual:
        _v = c_b(True)
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(d, 907, _CUDNN_T_BOOL, 1, ctypes.byref(_v)), "virt")
    if by_val:
        _v = c_b(True)
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(d, 908, _CUDNN_T_BOOL, 1, ctypes.byref(_v)), "bv")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(d), f"fin t{uid}")
    return d


def _cudnn_mk_mm(
    a: ctypes.c_void_p, b: ctypes.c_void_p, c: ctypes.c_void_p
) -> tuple[ctypes.c_void_p, list[ctypes.c_void_p]]:
    c_vp, c_i = ctypes.c_void_p, ctypes.c_int
    mm = c_vp()
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_MM, ctypes.byref(mm)), "mm")
    _dt = c_i(_CUDNN_DT_FLOAT)
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(mm, 1500, _CUDNN_T_DTYPE, 1, ctypes.byref(_dt)), "mm dt")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(mm), "mm fin")
    op = c_vp()
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_OP_MM, ctypes.byref(op)), "op_mm")
    for attr, desc in ((1520, a), (1521, b), (1522, c), (1523, mm)):
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(op, attr, _CUDNN_T_DESC, 1, ctypes.byref(desc)), f"mm {attr}")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(op), "op_mm fin")
    return op, [mm, op]


def _cudnn_mk_pw(
    mode: int,
    x: ctypes.c_void_p,
    y: ctypes.c_void_p,
    b: ctypes.c_void_p | None = None,
) -> tuple[ctypes.c_void_p, list[ctypes.c_void_p]]:
    c_vp, c_i = ctypes.c_void_p, ctypes.c_int
    pw = c_vp()
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_PW, ctypes.byref(pw)), "pw")
    _m, _dt = c_i(mode), c_i(_CUDNN_DT_FLOAT)
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(pw, 0, _CUDNN_T_PW_MODE, 1, ctypes.byref(_m)), "pw m")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(pw, 1, _CUDNN_T_DTYPE, 1, ctypes.byref(_dt)), "pw dt")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(pw), "pw fin")
    op = c_vp()
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_OP_PW, ctypes.byref(op)), "op_pw")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(op, 750, _CUDNN_T_DESC, 1, ctypes.byref(pw)), "pw")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(op, 751, _CUDNN_T_DESC, 1, ctypes.byref(x)), "x")
    if b is not None:
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(op, 752, _CUDNN_T_DESC, 1, ctypes.byref(b)), "b")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(op, 753, _CUDNN_T_DESC, 1, ctypes.byref(y)), "y")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(op), "op_pw fin")
    return op, [pw, op]


def _cudnn_mk_red(
    op_type: int, x: ctypes.c_void_p, y: ctypes.c_void_p
) -> tuple[ctypes.c_void_p, list[ctypes.c_void_p]]:
    c_vp, c_i = ctypes.c_void_p, ctypes.c_int
    rd = c_vp()
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_RED, ctypes.byref(rd)), "red")
    _o, _dt = c_i(op_type), c_i(_CUDNN_DT_FLOAT)
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(rd, 1600, _CUDNN_T_RED_OP, 1, ctypes.byref(_o)), "red op")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(rd, 1601, _CUDNN_T_DTYPE, 1, ctypes.byref(_dt)), "red dt")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(rd), "red fin")
    op = c_vp()
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_OP_RED, ctypes.byref(op)), "op_red")
    for attr, desc in ((1612, rd), (1610, x), (1611, y)):
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(op, attr, _CUDNN_T_DESC, 1, ctypes.byref(desc)), f"red {attr}")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(op), "op_red fin")
    return op, [rd, op]


def _cudnn_mk_reshape(x: ctypes.c_void_p, y: ctypes.c_void_p) -> tuple[ctypes.c_void_p, list[ctypes.c_void_p]]:
    op = ctypes.c_void_p()
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_OP_RESHAPE, ctypes.byref(op)), "op_rsh")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(op, 2200, _CUDNN_T_DESC, 1, ctypes.byref(x)), "rsh x")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(op, 2201, _CUDNN_T_DESC, 1, ctypes.byref(y)), "rsh y")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(op), "op_rsh fin")
    return op, [op]


def _cudnn_compile_first_valid_plan(
    handle: ctypes.c_void_p, ops: list[ctypes.c_void_p]
) -> tuple[ctypes.c_void_p, int, list[Any]]:
    c_vp, c_i, c_i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    g = c_vp()
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_GRAPH, ctypes.byref(g)), "g")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(g, 800, _CUDNN_T_HANDLE, 1, ctypes.byref(handle)), "gh")
    op_arr = (c_vp * len(ops))(*ops)
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(g, 801, _CUDNN_T_DESC, len(ops), op_arr), "gops")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(g), "g fin")

    h = c_vp()
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_HEUR, ctypes.byref(h)), "h")
    _hm = c_i(_CUDNN_HEUR_MODE_A)
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(h, 201, _CUDNN_T_DESC, 1, ctypes.byref(g)), "hg")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(h, 200, _CUDNN_T_HEUR, 1, ctypes.byref(_hm)), "hm")
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(h), "h fin")

    cnt = c_i64(0)
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendGetAttribute(h, 202, _CUDNN_T_DESC, 0, ctypes.byref(cnt), None), "hcnt")
    n = int(cnt.value)
    if n == 0:
        _CUDNN_LIB_GRAPH.cudnnBackendDestroyDescriptor(h)
        _CUDNN_LIB_GRAPH.cudnnBackendDestroyDescriptor(g)
        raise RuntimeError("cuDNN returned 0 heuristic engines for FP8 SDPA graph")

    cfgs = (c_vp * n)()
    cfg_list: list[ctypes.c_void_p] = []
    for i in range(n):
        ci = c_vp()
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_ENGCFG, ctypes.byref(ci)), "ci")
        cfgs[i] = ci
        cfg_list.append(ci)
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendGetAttribute(h, 202, _CUDNN_T_DESC, n, ctypes.byref(cnt), cfgs), "hget")

    last_err = "unknown"
    for i in range(n):
        p = c_vp()
        ci = c_vp(cfgs[i])
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_PLAN, ctypes.byref(p)), "p")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(p, 400, _CUDNN_T_HANDLE, 1, ctypes.byref(handle)), "ph")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(p, 401, _CUDNN_T_DESC, 1, ctypes.byref(ci)), "pc")
        st = _CUDNN_LIB_GRAPH.cudnnBackendFinalize(p)
        if st == 0:
            ws = c_i64(0)
            ws_cnt = c_i64(0)
            _cudnn_chk(
                _CUDNN_LIB_GRAPH.cudnnBackendGetAttribute(
                    p, 402, _CUDNN_T_INT64, 1, ctypes.byref(ws_cnt), ctypes.byref(ws)
                ),
                "ws",
            )
            return p, int(ws.value), [g, h, *cfg_list]
        last_err = _CUDNN_LIB_BASE.cudnnGetErrorString(st).decode("utf-8", "replace")
        _CUDNN_LIB_GRAPH.cudnnBackendDestroyDescriptor(p)

    for ci in cfg_list:
        _CUDNN_LIB_GRAPH.cudnnBackendDestroyDescriptor(ci)
    _CUDNN_LIB_GRAPH.cudnnBackendDestroyDescriptor(h)
    _CUDNN_LIB_GRAPH.cudnnBackendDestroyDescriptor(g)
    raise RuntimeError(f"All {n} cuDNN engine configs failed for FP8 SDPA: {last_err}")


def _torch_to_cudnn_dtype(dtype: torch.dtype) -> int:
    if dtype == torch.bfloat16:
        return _CUDNN_DT_BF16
    if dtype == torch.float16:
        return _CUDNN_DT_HALF
    raise ValueError(f"Unsupported output dtype for cuDNN FP8 SDPA: {dtype}")


def _get_or_build_cudnn_fwd_plan(
    handle: ctypes.c_void_p,
    dev_idx: int,
    B: int,
    H: int,
    Lq: int,
    Lkv: int,
    D: int,
    q_strides: tuple[int, int, int, int],
    k_strides: tuple[int, int, int, int],
    o_dt: int,
) -> tuple[ctypes.c_void_p, int]:
    key = (dev_idx, B, H, Lq, Lkv, D, q_strides, k_strides, o_dt)
    cached = _CUDNN_FWD_PLAN_CACHE.get(key)
    if cached is not None:
        return cached[0], cached[1]
    with _CUDNN_PLAN_LOCK:
        cached = _CUDNN_FWD_PLAN_CACHE.get(key)
        if cached is not None:
            return cached[0], cached[1]
        with torch.cuda.device(dev_idx):
            s_stat = (H * Lq, Lq, 1, 1)
            s_1 = (1, 1, 1, 1)
            q_d = _cudnn_mk_tensor(1, _CUDNN_DT_FP8_E4M3, (B, H, Lq, D), q_strides)
            k_d = _cudnn_mk_tensor(2, _CUDNN_DT_FP8_E4M3, (B, H, Lkv, D), k_strides)
            v_d = _cudnn_mk_tensor(3, _CUDNN_DT_FP8_E4M3, (B, H, Lkv, D), k_strides)
            o_d = _cudnn_mk_tensor(4, o_dt, (B, H, Lq, D), q_strides)
            st_d = _cudnn_mk_tensor(5, _CUDNN_DT_FLOAT, (B, H, Lq, 1), s_stat)
            sc_d = _cudnn_mk_tensor(6, _CUDNN_DT_FLOAT, (1, 1, 1, 1), s_1, by_val=True, alignment=4)
            scs = [_cudnn_mk_tensor(10 + i, _CUDNN_DT_FLOAT, (1, 1, 1, 1), s_1, alignment=4) for i in range(8)]

            op = ctypes.c_void_p()
            _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_OP_SDPA_FWD, ctypes.byref(op)), "op_sdpa_fwd")
            for attr, desc in (
                (2800, q_d), (2801, k_d), (2802, v_d), (2803, o_d), (2804, st_d), (2805, sc_d),
                (2822, scs[0]), (2823, scs[1]), (2824, scs[2]), (2825, scs[3]),
                (2826, scs[4]), (2827, scs[5]), (2828, scs[6]), (2829, scs[7]),
            ):
                _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(op, attr, _CUDNN_T_DESC, 1, ctypes.byref(desc)), f"fwd {attr}")
            _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(op), "fin op_sdpa_fwd")

            plan, ws_bytes, g_keep = _cudnn_compile_first_valid_plan(handle, [op])
            all_descs = [q_d, k_d, v_d, o_d, st_d, sc_d, *scs, op, *g_keep]
            _CUDNN_FWD_PLAN_CACHE[key] = (plan, ws_bytes, all_descs)
            return plan, ws_bytes


def _get_or_build_cudnn_bwd_plan(
    handle: ctypes.c_void_p,
    dev_idx: int,
    B: int,
    H: int,
    Lq: int,
    Lkv: int,
    D: int,
    q_strides: tuple[int, int, int, int],
    k_strides: tuple[int, int, int, int],
    o_dt: int,
) -> tuple[ctypes.c_void_p, int]:
    key = (dev_idx, B, H, Lq, Lkv, D, q_strides, k_strides, o_dt)
    cached = _CUDNN_BWD_PLAN_CACHE.get(key)
    if cached is not None:
        return cached[0], cached[1]
    with _CUDNN_PLAN_LOCK:
        cached = _CUDNN_BWD_PLAN_CACHE.get(key)
        if cached is not None:
            return cached[0], cached[1]

        k_t_strides = (k_strides[0], k_strides[1], k_strides[3], k_strides[2])
        s_ll = (H * Lq * Lkv, Lq * Lkv, Lkv, 1)
        s_ll_t = (H * Lq * Lkv, Lq * Lkv, 1, Lkv)
        s_stat = (H * Lq, Lq, 1, 1)
        s_1 = (1, 1, 1, 1)

        keep: list[ctypes.c_void_p] = []
        ops: list[ctypes.c_void_p] = []
        uid_ctr = [100]

        def v_t(dt: int, dims: tuple[int, ...], strs: tuple[int, ...]) -> ctypes.c_void_p:
            uid_ctr[0] += 1
            t = _cudnn_mk_tensor(uid_ctr[0], dt, dims, strs, virtual=True)
            keep.append(t)
            return t

        def add(pair: tuple[ctypes.c_void_p, list[ctypes.c_void_p]]) -> None:
            ops.append(pair[0])
            keep.extend(pair[1])

        Q = _cudnn_mk_tensor(1, _CUDNN_DT_FP8_E4M3, (B, H, Lq, D), q_strides)
        K = _cudnn_mk_tensor(2, _CUDNN_DT_FP8_E4M3, (B, H, Lkv, D), k_strides)
        KT = _cudnn_mk_tensor(3, _CUDNN_DT_FP8_E4M3, (B, H, D, Lkv), k_t_strides)
        VT = _cudnn_mk_tensor(4, _CUDNN_DT_FP8_E4M3, (B, H, D, Lkv), k_t_strides)
        O = _cudnn_mk_tensor(5, o_dt, (B, H, Lq, D), q_strides)
        dO = _cudnn_mk_tensor(6, _CUDNN_DT_FP8_E4M3, (B, H, Lq, D), q_strides)
        stats = _cudnn_mk_tensor(7, _CUDNN_DT_FLOAT, (B, H, Lq, 1), s_stat)
        dQ = _cudnn_mk_tensor(8, o_dt, (B, H, Lq, D), q_strides)
        dK = _cudnn_mk_tensor(9, o_dt, (B, H, Lkv, D), k_strides)
        dV = _cudnn_mk_tensor(10, o_dt, (B, H, Lkv, D), k_strides)

        attn_sc = _cudnn_mk_tensor(20, _CUDNN_DT_FLOAT, (1, 1, 1, 1), s_1, by_val=True, alignment=4)
        ts = {u: _cudnn_mk_tensor(u, _CUDNN_DT_FLOAT, (1, 1, 1, 1), s_1, alignment=4) for u in (*range(21, 33), 40, 41, 42, 43)}
        keep.extend([Q, K, KT, VT, O, dO, stats, dQ, dK, dV, attn_sc, *ts.values()])

        p_od = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, D), q_strides)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, dO, p_od, O))
        D0 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, 1), s_stat)
        add(_cudnn_mk_red(_CUDNN_RED_ADD, p_od, D0))
        D1 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, 1), s_stat)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, D0, D1, ts[24]))
        D_sum = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, 1), s_stat)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, D1, D_sum, ts[32]))

        S0 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_mm(Q, KT, S0))
        # CRITICAL (cuDNN 9.26 SM100 FP8 SDPA bwd pattern matcher): attn_sc MUST be the FIRST
        # pointwise multiply after Q@KT! Putting descale_Q (ts[21]) before attn_sc causes cuDNN to
        # bind descale_Q as attn_scale on dS, silently scaling dQ & dK by (s_q / sm_scale) (~0.13x)!
        S1 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, S0, S1, attn_sc))
        S2 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, S1, S2, ts[21]))
        S3 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, S2, S3, ts[22]))
        S4 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_pw(_CUDNN_PW_SUB, S3, S4, stats))
        P = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_pw(_CUDNN_PW_EXP, S4, P))

        Pf = v_t(_CUDNN_DT_FP8_E4M3, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, P, Pf, ts[27]))
        PfT = v_t(_CUDNN_DT_FP8_E4M3, (B, H, Lkv, Lq), s_ll_t)
        add(_cudnn_mk_reshape(Pf, PfT))
        dV0 = v_t(_CUDNN_DT_FLOAT, (B, H, Lkv, D), k_strides)
        add(_cudnn_mk_mm(PfT, dO, dV0))
        dV1 = v_t(_CUDNN_DT_FLOAT, (B, H, Lkv, D), k_strides)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, dV0, dV1, ts[25]))
        dV2 = v_t(_CUDNN_DT_FLOAT, (B, H, Lkv, D), k_strides)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, dV1, dV2, ts[24]))
        add(_cudnn_mk_red(_CUDNN_RED_AMAX, dV2, ts[43]))
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, dV2, dV, ts[31]))

        dP0 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_mm(dO, VT, dP0))
        dP1 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, dP0, dP1, ts[24]))
        dP2 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, dP1, dP2, ts[23]))
        dP3 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_pw(_CUDNN_PW_SUB, dP2, dP3, D_sum))
        dSu = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, dP3, dSu, P))
        dS0 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, dSu, dS0, attn_sc))
        add(_cudnn_mk_red(_CUDNN_RED_AMAX, dS0, ts[40]))
        dSf = v_t(_CUDNN_DT_FP8_E4M3, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, dS0, dSf, ts[28]))

        dQ0 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, D), q_strides)
        add(_cudnn_mk_mm(dSf, K, dQ0))
        dQ1 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, D), q_strides)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, dQ0, dQ1, ts[26]))
        dQ2 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, D), q_strides)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, dQ1, dQ2, ts[22]))
        add(_cudnn_mk_red(_CUDNN_RED_AMAX, dQ2, ts[41]))
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, dQ2, dQ, ts[29]))

        dSfT = v_t(_CUDNN_DT_FP8_E4M3, (B, H, Lkv, Lq), s_ll_t)
        add(_cudnn_mk_reshape(dSf, dSfT))
        dK0 = v_t(_CUDNN_DT_FLOAT, (B, H, Lkv, D), k_strides)
        add(_cudnn_mk_mm(dSfT, Q, dK0))
        dK1 = v_t(_CUDNN_DT_FLOAT, (B, H, Lkv, D), k_strides)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, dK0, dK1, ts[26]))
        dK2 = v_t(_CUDNN_DT_FLOAT, (B, H, Lkv, D), k_strides)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, dK1, dK2, ts[21]))
        add(_cudnn_mk_red(_CUDNN_RED_AMAX, dK2, ts[42]))
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, dK2, dK, ts[30]))

        with torch.cuda.device(dev_idx):
            plan, ws_bytes, g_keep = _cudnn_compile_first_valid_plan(handle, ops)
        _CUDNN_BWD_PLAN_CACHE[key] = (plan, ws_bytes, keep + g_keep)
        return plan, ws_bytes


def clear_cudnn_fp8_sdpa_cache() -> int:
    """Destroy all cached host cuDNN FP8 SDPA descriptors."""
    destroyed = 0
    with _CUDNN_PLAN_LOCK:
        for cache in (_CUDNN_FWD_PLAN_CACHE, _CUDNN_BWD_PLAN_CACHE):
            for plan, _ws, descs in cache.values():
                if _CUDNN_LIB_GRAPH is not None:
                    _CUDNN_LIB_GRAPH.cudnnBackendDestroyDescriptor(plan)
                    for d in reversed(descs):
                        _CUDNN_LIB_GRAPH.cudnnBackendDestroyDescriptor(d)
                destroyed += 1
            cache.clear()
        _CUDNN_CONST_SCALARS_CACHE.clear()
        _CUDNN_DEV_SCRATCH_CACHE.clear()
    return destroyed


if _HAS_TRITON:

    @triton.jit
    def _fp8_sdpa_qkv_absmax_u32_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        amax_i32_ptr,  # [3] int32 zero-initialized
        N_q,
        N_kv,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        which = tl.program_id(1)
        n_progs = tl.num_programs(0).to(tl.int64)
        offs = tl.arange(0, BLOCK).to(tl.int64)

        N64 = tl.full((), N_q, tl.int64) if which == 0 else tl.full((), N_kv, tl.int64)
        local_max = tl.full((), 0.0, dtype=tl.float32)
        base = pid * BLOCK
        stride = n_progs * BLOCK
        while base < N64:
            idx = base + offs
            m = idx < N64
            if which == 0:
                xv = tl.load(q_ptr + idx, mask=m, other=0.0).to(tl.float32)
            elif which == 1:
                xv = tl.load(k_ptr + idx, mask=m, other=0.0).to(tl.float32)
            else:
                xv = tl.load(v_ptr + idx, mask=m, other=0.0).to(tl.float32)
            ax = tl.abs(xv)
            ax = tl.where(ax <= 3.4e38, ax, 0.0)
            local_max = tl.maximum(local_max, tl.max(ax, axis=0))
            base += stride

        tl.atomic_max(amax_i32_ptr + which, tl.cast(local_max, tl.int32, bitcast=True))

    @triton.jit
    def _fp8_sdpa_qkv_scale_cast_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        amax_i32_ptr,   # [3] int32
        qf_ptr,
        kf_ptr,
        vf_ptr,
        scales_out_ptr, # [4] f32: [s_q, s_k, s_v, amax_v]
        N_q,
        N_kv,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        which = tl.program_id(1)
        n_progs = tl.num_programs(0).to(tl.int64)
        offs = tl.arange(0, BLOCK).to(tl.int64)

        amax_raw = tl.cast(tl.load(amax_i32_ptr + which), tl.float32, bitcast=True)
        amax = tl.maximum(amax_raw, 1e-12)
        descale = amax * (1.0 / 448.0)
        inv_scale = 448.0 / amax
        if pid == 0:
            tl.store(scales_out_ptr + which, descale)
            if which == 2:
                tl.store(scales_out_ptr + 3, amax)

        N64 = tl.full((), N_q, tl.int64) if which == 0 else tl.full((), N_kv, tl.int64)
        base = pid * BLOCK
        stride = n_progs * BLOCK
        while base < N64:
            idx = base + offs
            m = idx < N64
            if which == 0:
                xv = tl.load(q_ptr + idx, mask=m, other=0.0).to(tl.float32)
                tl.store(qf_ptr + idx, tl.clamp(xv * inv_scale, -448.0, 448.0).to(tl.float8e4nv), mask=m)
            elif which == 1:
                xv = tl.load(k_ptr + idx, mask=m, other=0.0).to(tl.float32)
                tl.store(kf_ptr + idx, tl.clamp(xv * inv_scale, -448.0, 448.0).to(tl.float8e4nv), mask=m)
            else:
                xv = tl.load(v_ptr + idx, mask=m, other=0.0).to(tl.float32)
                tl.store(vf_ptr + idx, tl.clamp(xv * inv_scale, -448.0, 448.0).to(tl.float8e4nv), mask=m)
            base += stride

    @triton.jit
    def _fp8_sdpa_absmax_u32_kernel(
        x_ptr,
        amax_i32_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        offs = tl.arange(0, BLOCK).to(tl.int64)

        local_max = tl.full((), 0.0, dtype=tl.float32)
        base = pid * BLOCK
        stride = n_progs * BLOCK
        while base < N64:
            idx = base + offs
            m = idx < N64
            xv = tl.load(x_ptr + idx, mask=m, other=0.0).to(tl.float32)
            ax = tl.abs(xv)
            ax = tl.where(ax <= 3.4e38, ax, 0.0)
            local_max = tl.maximum(local_max, tl.max(ax, axis=0))
            base += stride

        tl.atomic_max(amax_i32_ptr, tl.cast(local_max, tl.int32, bitcast=True))

    @triton.jit
    def _fp8_sdpa_do_scale_cast_kernel(
        do_ptr,
        amax_i32_ptr,
        amax_v_ptr,
        out_fp8_ptr,
        bwd_scales_ptr,  # [3] f32: [s_do, scale_dp, descale_dp]
        N,
        sm_ds_coef,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        offs = tl.arange(0, BLOCK).to(tl.int64)

        amax_raw = tl.cast(tl.load(amax_i32_ptr), tl.float32, bitcast=True)
        amax_do = tl.maximum(amax_raw, 1e-12)
        s_do = amax_do * (1.0 / 448.0)
        inv_scale = 448.0 / amax_do
        if pid == 0:
            amax_v = tl.load(amax_v_ptr)
            est_ds = tl.clamp(amax_do * amax_v * sm_ds_coef, 1e-20, 1e20)
            tl.store(bwd_scales_ptr + 0, s_do)
            tl.store(bwd_scales_ptr + 1, 448.0 / est_ds)
            tl.store(bwd_scales_ptr + 2, est_ds * (1.0 / 448.0))

        base = pid * BLOCK
        stride = n_progs * BLOCK
        while base < N64:
            idx = base + offs
            m = idx < N64
            xv = tl.load(do_ptr + idx, mask=m, other=0.0).to(tl.float32)
            qv = tl.clamp(xv * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(out_fp8_ptr + idx, qv, mask=m)
            base += stride


def _fp8_sdpa_flat_and_out(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    is_blhd = (not x.is_contiguous()) and x.ndim == 4 and x.transpose(1, 2).is_contiguous()
    if is_blhd:
        src_flat = x.transpose(1, 2).reshape(-1)
        out_base = torch.empty(x.transpose(1, 2).shape, device=x.device, dtype=torch.float8_e4m3fn)
        return src_flat, out_base.reshape(-1), out_base.transpose(1, 2)
    xc = x if x.is_contiguous() else x.contiguous()
    out_view = torch.empty_like(xc, dtype=torch.float8_e4m3fn)
    return xc.reshape(-1), out_view.reshape(-1), out_view


def _quantize_qkv_fp8_sdpa_fused(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q_src, q_dst, q_fp8 = _fp8_sdpa_flat_and_out(q)
    k_src, k_dst, k_fp8 = _fp8_sdpa_flat_and_out(k)
    v_src, v_dst, v_fp8 = _fp8_sdpa_flat_and_out(v)
    N_q = int(q_src.numel())
    N_kv = int(k_src.numel())
    if _HAS_TRITON and q.is_cuda and N_q > 0 and N_kv > 0:
        amax_i32 = torch.zeros((3,), device=q.device, dtype=torch.int32)
        scales = torch.empty((4,), device=q.device, dtype=torch.float32)
        BLOCK = 8192
        n_blocks = min(triton.cdiv(max(N_q, N_kv), BLOCK), 256)
        _fp8_sdpa_qkv_absmax_u32_kernel[(n_blocks, 3)](q_src, k_src, v_src, amax_i32, N_q, N_kv, BLOCK=BLOCK, num_warps=8)
        _fp8_sdpa_qkv_scale_cast_kernel[(n_blocks, 3)](
            q_src, k_src, v_src, amax_i32, q_dst, k_dst, v_dst, scales, N_q, N_kv, BLOCK=BLOCK, num_warps=8
        )
        return q_fp8, k_fp8, v_fp8, scales

    fmax = float(FP8_E4M3_MAX)
    aq = q_src.float().abs().max().clamp_min(1e-12)
    ak = k_src.float().abs().max().clamp_min(1e-12)
    av = v_src.float().abs().max().clamp_min(1e-12)
    q_dst.copy_((q_src.float() * (fmax / aq)).clamp(-fmax, fmax).to(torch.float8_e4m3fn))
    k_dst.copy_((k_src.float() * (fmax / ak)).clamp(-fmax, fmax).to(torch.float8_e4m3fn))
    v_dst.copy_((v_src.float() * (fmax / av)).clamp(-fmax, fmax).to(torch.float8_e4m3fn))
    scales = torch.stack([aq / fmax, ak / fmax, av / fmax, av]).to(dtype=torch.float32)
    return q_fp8, k_fp8, v_fp8, scales


def _quantize_do_fp8_sdpa_fused(
    do: torch.Tensor, amax_v: torch.Tensor, sm_ds_coef: float
) -> tuple[torch.Tensor, torch.Tensor]:
    src, dst, do_fp8 = _fp8_sdpa_flat_and_out(do)
    N = int(src.numel())
    if _HAS_TRITON and do.is_cuda and N > 0:
        amax_i32 = torch.zeros((1,), device=do.device, dtype=torch.int32)
        bwd_scales = torch.empty((3,), device=do.device, dtype=torch.float32)
        BLOCK = 8192
        n_blocks = min(triton.cdiv(N, BLOCK), 320)
        _fp8_sdpa_absmax_u32_kernel[(n_blocks,)](src, amax_i32, N, BLOCK=BLOCK, num_warps=8)
        _fp8_sdpa_do_scale_cast_kernel[(n_blocks,)](
            src, amax_i32, amax_v.view(-1), dst, bwd_scales, N, float(sm_ds_coef), BLOCK=BLOCK, num_warps=8
        )
        return do_fp8, bwd_scales

    fmax = float(FP8_E4M3_MAX)
    ado = src.float().abs().max().clamp_min(1e-12)
    dst.copy_((src.float() * (fmax / ado)).clamp(-fmax, fmax).to(torch.float8_e4m3fn))
    est_ds = (ado * amax_v.view(()) * float(sm_ds_coef)).clamp(1e-20, 1e20)
    bwd_scales = torch.stack([ado / fmax, fmax / est_ds, est_ds / fmax]).to(dtype=torch.float32)
    return do_fp8, bwd_scales


def _canonicalize_fp8_sdpa_layout(x: torch.Tensor) -> torch.Tensor:
    if x.is_contiguous() or (x.ndim == 4 and x.transpose(1, 2).is_contiguous()):
        return x
    return x.contiguous()


def _validate_fp8_sdpa_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    layout: str,
    v0: torch.Tensor | None = None,
) -> None:
    """Validate 4D Q/K/V shapes, shared device, and Blackwell cuDNN FP8 `D==128` contract."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D tensors for FP8 SDPA ({layout}), got Q={tuple(q.shape)}, K={tuple(k.shape)}, V={tuple(v.shape)}"
        )
    if q.device != k.device or q.device != v.device:
        raise ValueError(f"FP8 SDPA requires Q, K, V on the same device; got {q.device}, {k.device}, {v.device}")
    if layout == "bhld":
        bq, hq, _lq, dq = q.shape
        bk, hk, _lk, dk = k.shape
    else:
        bq, _lq, hq, dq = q.shape
        bk, _lk, hk, dk = k.shape
    if dq != 128 or dk != 128 or int(v.shape[-1]) != 128:
        raise ValueError(
            f"FP8 SDPA requires head_dim D=128 for Q, K, V; got Q={tuple(q.shape)}, K={tuple(k.shape)}, V={tuple(v.shape)}"
        )
    if bq != bk or hq != hk or v.shape != k.shape:
        raise ValueError(
            f"FP8 SDPA requires matching B, H and K.shape==V.shape; got Q={tuple(q.shape)}, K={tuple(k.shape)}, V={tuple(v.shape)}"
        )
    if v0 is not None and (v0.device != v.device or v0.shape != v.shape):
        raise ValueError(
            f"FP8 SDPA v0_resid must match V device and shape {tuple(v.shape)}; got {tuple(v0.shape)} on {v0.device}"
        )


@torch.library.custom_op("second_opt::cudnn_fp8_sdpa_fwd_v1", mutates_args=())
def _cudnn_fp8_sdpa_fwd_v1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    need_bwd: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    _validate_fp8_sdpa_qkv(q, k, v, layout="bhld")
    target_dtype = _resolve_cuda_compute_dtype(q)
    if target_dtype not in (torch.bfloat16, torch.float16):
        target_dtype = torch.bfloat16

    q_in = _canonicalize_fp8_sdpa_layout(q.to(dtype=target_dtype) if q.dtype != target_dtype else q)
    k_in = _canonicalize_fp8_sdpa_layout(k.to(dtype=target_dtype) if k.dtype != target_dtype else k)
    v_in = _canonicalize_fp8_sdpa_layout(v.to(dtype=target_dtype) if v.dtype != target_dtype else v)
    if k_in.stride() != v_in.stride():
        k_in = k_in.contiguous()
        v_in = v_in.contiguous()

    B, H, Lq, D = q_in.shape
    Lkv = int(k_in.shape[2])
    if not is_cudnn_fp8_sdpa_available(q_in.device):
        raise RuntimeError("Native cuDNN >= 9.25 Blackwell FP8 SDPA is not available on this device")

    q_fp8, k_fp8, v_fp8, qkv_scales = _quantize_qkv_fp8_sdpa_fused(q_in, k_in, v_in)

    if (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous():
        o = torch.empty((B, Lq, H, D), device=q_in.device, dtype=target_dtype).transpose(1, 2)
    else:
        o = torch.empty((B, H, Lq, D), device=q_in.device, dtype=target_dtype)
    stats = torch.empty((B, H, Lq, 1), device=q_in.device, dtype=torch.float32)

    o_dt = _torch_to_cudnn_dtype(target_dtype)
    dev_idx = q_in.device.index if q_in.device.index is not None else torch.cuda.current_device()
    handle = _get_cudnn_thread_handle(q_in.device)
    q_s = tuple(int(s) for s in q_fp8.stride())
    k_s = tuple(int(s) for s in k_fp8.stride())
    plan, ws_bytes = _get_or_build_cudnn_fwd_plan(handle, dev_idx, B, H, Lq, Lkv, D, q_s, k_s, o_dt)

    const_sc = _get_cudnn_const_scalars(q_in.device)
    amax_sink, ws = _get_cudnn_dev_scratch(q_in.device, ws_bytes)
    sm_c = ctypes.c_float(float(sm_scale))

    c_vp = ctypes.c_void_p
    base_s = qkv_scales.data_ptr()
    base_c = const_sc.data_ptr()
    base_a = amax_sink.data_ptr()
    ptrs = (c_vp * 14)(
        q_fp8.data_ptr(),
        k_fp8.data_ptr(),
        v_fp8.data_ptr(),
        o.data_ptr(),
        stats.data_ptr(),
        ctypes.addressof(sm_c),
        base_s + 0,
        base_s + 4,
        base_s + 8,
        base_c + 0,
        base_c + 4,
        base_c + 8,
        base_a + 0,
        base_a + 4,
    )
    vp = c_vp()
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_VP, ctypes.byref(vp)), "fwd vp")
    try:
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1000, _CUDNN_T_INT64, 14, _CUDNN_FWD_UIDS), "fwd vp u")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1001, _CUDNN_T_VOID_P, 14, ptrs), "fwd vp p")
        ws_p = c_vp(ws.data_ptr())
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1003, _CUDNN_T_VOID_P, 1, ctypes.byref(ws_p)), "fwd vp ws")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(vp), "fwd vp fin")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendExecute(handle, plan, vp), "fwd exec")
    finally:
        _CUDNN_LIB_GRAPH.cudnnBackendDestroyDescriptor(vp)

    if not need_bwd:
        return (
            o,
            stats,
            torch.empty((0,), device=q_in.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=q_in.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=q_in.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=q_in.device, dtype=torch.float32),
        )
    return o, stats, q_fp8, k_fp8, v_fp8, qkv_scales


@_cudnn_fp8_sdpa_fwd_v1.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sm_scale: float, need_bwd: bool):
    B, H, Lq, D = q.shape
    Lkv = k.shape[2]
    out_dt = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    q_blhd = (not q.is_contiguous()) and q.transpose(1, 2).is_contiguous()
    kv_blhd = (not k.is_contiguous()) and k.transpose(1, 2).is_contiguous() and (k.stride() == v.stride())
    o = (
        torch.empty((B, Lq, H, D), device=q.device, dtype=out_dt).transpose(1, 2)
        if q_blhd
        else torch.empty((B, H, Lq, D), device=q.device, dtype=out_dt)
    )
    stats = torch.empty((B, H, Lq, 1), device=q.device, dtype=torch.float32)
    if not need_bwd:
        return (
            o,
            stats,
            torch.empty((0,), device=q.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=q.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=q.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=q.device, dtype=torch.float32),
        )
    q_fp8 = (
        torch.empty((B, Lq, H, D), device=q.device, dtype=torch.float8_e4m3fn).transpose(1, 2)
        if q_blhd
        else torch.empty((B, H, Lq, D), device=q.device, dtype=torch.float8_e4m3fn)
    )
    k_fp8 = (
        torch.empty((B, Lkv, H, D), device=q.device, dtype=torch.float8_e4m3fn).transpose(1, 2)
        if kv_blhd
        else torch.empty((B, H, Lkv, D), device=q.device, dtype=torch.float8_e4m3fn)
    )
    v_fp8 = (
        torch.empty((B, Lkv, H, D), device=q.device, dtype=torch.float8_e4m3fn).transpose(1, 2)
        if kv_blhd
        else torch.empty((B, H, Lkv, D), device=q.device, dtype=torch.float8_e4m3fn)
    )
    qkv_scales = torch.empty((4,), device=q.device, dtype=torch.float32)
    return o, stats, q_fp8, k_fp8, v_fp8, qkv_scales


@torch.library.custom_op("second_opt::cudnn_fp8_sdpa_bwd_v1", mutates_args=())
def _cudnn_fp8_sdpa_bwd_v1(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    sm_scale: float,
    ds_scale_coef: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dtype = o.dtype if o.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    q_is_blhd = (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous()
    o_c = o.to(dtype=out_dtype) if o.dtype != out_dtype else o
    if o_c.stride() != q_fp8.stride():
        o_c = o_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else o_c.contiguous()
    do_c = do.to(dtype=out_dtype) if do.dtype != out_dtype else do
    if do_c.stride() != q_fp8.stride():
        do_c = do_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else do_c.contiguous()

    qkv_scales = qkv_scales.contiguous()
    stats = stats.contiguous()
    do_fp8, bwd_scales = _quantize_do_fp8_sdpa_fused(
        do_c, qkv_scales.narrow(0, 3, 1), float(sm_scale) * float(ds_scale_coef)
    )
    B, H, Lq, D = q_fp8.shape
    Lkv = int(k_fp8.shape[2])

    if (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous():
        dq = torch.empty((B, Lq, H, D), device=q_fp8.device, dtype=out_dtype).transpose(1, 2)
    else:
        dq = torch.empty((B, H, Lq, D), device=q_fp8.device, dtype=out_dtype)
    if (not k_fp8.is_contiguous()) and k_fp8.transpose(1, 2).is_contiguous():
        dk = torch.empty((B, Lkv, H, D), device=k_fp8.device, dtype=out_dtype).transpose(1, 2)
        dv = torch.empty((B, Lkv, H, D), device=k_fp8.device, dtype=out_dtype).transpose(1, 2)
    else:
        dk = torch.empty((B, H, Lkv, D), device=k_fp8.device, dtype=out_dtype)
        dv = torch.empty((B, H, Lkv, D), device=k_fp8.device, dtype=out_dtype)

    o_dt = _torch_to_cudnn_dtype(out_dtype)
    dev_idx = q_fp8.device.index if q_fp8.device.index is not None else torch.cuda.current_device()
    handle = _get_cudnn_thread_handle(q_fp8.device)
    q_s = tuple(int(s) for s in q_fp8.stride())
    k_s = tuple(int(s) for s in k_fp8.stride())
    plan, ws_bytes = _get_or_build_cudnn_bwd_plan(handle, dev_idx, B, H, Lq, Lkv, D, q_s, k_s, o_dt)

    const_sc = _get_cudnn_const_scalars(q_fp8.device)
    amax_sink, ws = _get_cudnn_dev_scratch(q_fp8.device, ws_bytes)
    sm_c = ctypes.c_float(float(sm_scale))

    c_vp = ctypes.c_void_p
    base_s = qkv_scales.data_ptr()
    base_b = bwd_scales.data_ptr()
    base_c = const_sc.data_ptr()
    base_a = amax_sink.data_ptr()
    ptrs = (c_vp * 27)(
        q_fp8.data_ptr(),
        k_fp8.data_ptr(),
        k_fp8.data_ptr(),
        v_fp8.data_ptr(),
        o_c.data_ptr(),
        do_fp8.data_ptr(),
        stats.data_ptr(),
        dq.data_ptr(),
        dk.data_ptr(),
        dv.data_ptr(),
        ctypes.addressof(sm_c),
        base_s + 0,
        base_s + 4,
        base_s + 8,
        base_b + 0,
        base_c + 0,
        base_b + 8,
        base_c + 4,
        base_b + 4,
        base_c + 8,
        base_c + 8,
        base_c + 8,
        base_c + 8,
        base_a + 0,
        base_a + 4,
        base_a + 8,
        base_a + 12,
    )
    vp = c_vp()
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_VP, ctypes.byref(vp)), "bwd vp")
    try:
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1000, _CUDNN_T_INT64, 27, _CUDNN_BWD_UIDS), "bwd vp u")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1001, _CUDNN_T_VOID_P, 27, ptrs), "bwd vp p")
        ws_p = c_vp(ws.data_ptr())
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1003, _CUDNN_T_VOID_P, 1, ctypes.byref(ws_p)), "bwd vp ws")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(vp), "bwd vp fin")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendExecute(handle, plan, vp), "bwd exec")
    finally:
        _CUDNN_LIB_GRAPH.cudnnBackendDestroyDescriptor(vp)
        del do_fp8, bwd_scales

    return dq, dk, dv


@_cudnn_fp8_sdpa_bwd_v1.register_fake
def _(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    sm_scale: float,
    ds_scale_coef: float,
):
    B, H, Lq, D = q_fp8.shape
    Lkv = k_fp8.shape[2]
    out_dt = o.dtype if o.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    q_blhd = (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous()
    k_blhd = (not k_fp8.is_contiguous()) and k_fp8.transpose(1, 2).is_contiguous()
    dq = (
        torch.empty((B, Lq, H, D), device=q_fp8.device, dtype=out_dt).transpose(1, 2)
        if q_blhd
        else torch.empty((B, H, Lq, D), device=q_fp8.device, dtype=out_dt)
    )
    dk = (
        torch.empty((B, Lkv, H, D), device=k_fp8.device, dtype=out_dt).transpose(1, 2)
        if k_blhd
        else torch.empty((B, H, Lkv, D), device=k_fp8.device, dtype=out_dt)
    )
    dv = (
        torch.empty((B, Lkv, H, D), device=k_fp8.device, dtype=out_dt).transpose(1, 2)
        if k_blhd
        else torch.empty((B, H, Lkv, D), device=k_fp8.device, dtype=out_dt)
    )
    return dq, dk, dv


def _cudnn_fp8_sdpa_fwd_autocast(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sm_scale: float, need_bwd: bool):
    dt = torch.get_autocast_dtype("cuda")
    qc = q.to(dtype=dt) if (q.is_cuda and q.dtype == torch.float32) else q
    kc = k.to(dtype=dt) if (k.is_cuda and k.dtype == torch.float32) else k
    vc = v.to(dtype=dt) if (v.is_cuda and v.dtype == torch.float32) else v
    with torch.amp.autocast("cuda", enabled=False):
        return _cudnn_fp8_sdpa_fwd_v1(qc, kc, vc, sm_scale, need_bwd)


def _cudnn_fp8_sdpa_bwd_autocast(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    sm_scale: float,
    ds_scale_coef: float,
):
    dt = torch.get_autocast_dtype("cuda")
    oc = o.to(dtype=dt) if (o.is_cuda and o.dtype == torch.float32) else o
    doc = do.to(dtype=dt) if (do.is_cuda and do.dtype == torch.float32) else do
    with torch.amp.autocast("cuda", enabled=False):
        return _cudnn_fp8_sdpa_bwd_v1(q_fp8, k_fp8, v_fp8, oc, doc, stats, qkv_scales, sm_scale, ds_scale_coef)


_SECOND_OPT_FA3D_AUTOCAST_LIB.impl("cudnn_fp8_sdpa_fwd_v1", _cudnn_fp8_sdpa_fwd_autocast, "AutocastCUDA")
_SECOND_OPT_FA3D_AUTOCAST_LIB.impl("cudnn_fp8_sdpa_bwd_v1", _cudnn_fp8_sdpa_bwd_autocast, "AutocastCUDA")


class _CuDNNFP8SDPAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sm_scale: float,
        ds_scale_coef: float,
        need_bwd: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        with torch.amp.autocast("cuda", enabled=False):
            o, stats, q_fp8, k_fp8, v_fp8, qkv_scales = _cudnn_fp8_sdpa_fwd_v1(
                q, k, v, float(sm_scale), bool(need_bwd)
            )
        if need_bwd:
            ctx.save_for_backward(q_fp8, k_fp8, v_fp8, o, stats, qkv_scales)
            ctx.meta = (float(sm_scale), float(ds_scale_coef), q.dtype, k.dtype, v.dtype)
        return o

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None, None
        need_dq = bool(ctx.needs_input_grad[0])
        need_dk = bool(ctx.needs_input_grad[1])
        need_dv = bool(ctx.needs_input_grad[2])
        if not (need_dq or need_dk or need_dv):
            return None, None, None, None, None, None

        q_fp8, k_fp8, v_fp8, o, stats, qkv_scales = ctx.saved_tensors
        sm_scale, ds_scale_coef, q_dt, k_dt, v_dt = ctx.meta
        with torch.amp.autocast("cuda", enabled=False):
            dq, dk, dv = _cudnn_fp8_sdpa_bwd_v1(
                q_fp8, k_fp8, v_fp8, o, grad_out, stats, qkv_scales, sm_scale, ds_scale_coef
            )
        dq_out = (dq.to(dtype=q_dt) if dq.dtype != q_dt else dq) if need_dq else None
        dk_out = (dk.to(dtype=k_dt) if dk.dtype != k_dt else dk) if need_dk else None
        dv_out = (dv.to(dtype=v_dt) if dv.dtype != v_dt else dv) if need_dv else None
        return dq_out, dk_out, dv_out, None, None, None


def cudnn_fp8_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sm_scale: float | None = None,
    ds_scale_coef: float = 0.25,
) -> torch.Tensor:
    """Native Blackwell `cuDNN >= 9.25` FP8 FlashAttention (`fwd+bwd`, `D=128`, `0 B` persistent VRAM)."""
    D = int(q.shape[-1])
    scale = (1.0 / math.sqrt(float(D))) if sm_scale is None else float(sm_scale)
    target_dtype = _resolve_cuda_compute_dtype(q)
    q_in = q.to(dtype=target_dtype) if (q.is_cuda and q.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else q
    k_in = k.to(dtype=target_dtype) if (k.is_cuda and k.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else k
    v_in = v.to(dtype=target_dtype) if (v.is_cuda and v.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else v
    need_bwd = bool(torch.is_grad_enabled() and (q_in.requires_grad or k_in.requires_grad or v_in.requires_grad))
    return _CuDNNFP8SDPAFn.apply(q_in, k_in, v_in, scale, float(ds_scale_coef), need_bwd)


def _fa3d_cudnn_fp8_sdpa_dispatch(
    mod: "FlashAttention3D",
    q_sdpa: torch.Tensor,
    k_sdpa: torch.Tensor,
    v_sdpa: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Static-shape guarded dispatch: native cuDNN FP8 in training or explicitly enabled frozen teacher inference."""
    static_ls: frozenset[int] = getattr(mod, "_fp8_sdpa_static_ls", STATIC_FP8_SDPA_TRAIN_LS)
    static_kv_ls: frozenset[int] = getattr(mod, "_fp8_sdpa_static_kv_ls", STATIC_FP8_SDPA_ASYM_KV_LS)
    fp8_active = bool(getattr(mod, "use_fp8_sdpa", False))
    wo = getattr(mod, "wo", None)
    if isinstance(wo, FP8Linear) and not wo.fp8_enabled:
        fp8_active = False

    Lq = int(q_sdpa.shape[2])
    Lkv = int(k_sdpa.shape[2])
    D = int(q_sdpa.shape[3])
    eff_dt = _resolve_cuda_compute_dtype(q_sdpa)
    can_fp8 = (
        fp8_active
        and (mod.training or (getattr(mod, "_frozen_teacher_fp8_eval", False) and not torch.is_grad_enabled()))
        and q_sdpa.is_cuda
        and (D == 128)
        and (Lq in static_ls)
        and (Lkv == Lq or Lkv in static_kv_ls)
        and (attn_mask is None)
        and (not is_causal)
        and (not enable_gqa)
        and (q_sdpa.shape[0] == k_sdpa.shape[0] == v_sdpa.shape[0])
        and (q_sdpa.shape[1] == k_sdpa.shape[1] == v_sdpa.shape[1])
        and (k_sdpa.shape == v_sdpa.shape)
        and (eff_dt in (torch.bfloat16, torch.float16))
        and is_cudnn_fp8_sdpa_available(q_sdpa.device)
    )
    if can_fp8:
        coef = float(getattr(mod, "_fp8_sdpa_ds_scale_coef", 0.25))
        return cudnn_fp8_sdpa(q_sdpa, k_sdpa, v_sdpa, ds_scale_coef=coef)

    return F.scaled_dot_product_attention(
        q_sdpa,
        k_sdpa,
        v_sdpa,
        attn_mask=attn_mask,
        is_causal=is_causal,
        enable_gqa=enable_gqa,
    )


def enable_cudnn_fp8_sdpa(
    model: nn.Module,
    enabled: bool = True,
    *,
    static_train_ls: frozenset[int] | set[int] | tuple[int, ...] | None = None,
    static_kv_ls: frozenset[int] | set[int] | tuple[int, ...] | None = None,
    allow_asym_t8: bool | None = None,
    ds_scale_coef: float = 0.25,
    use_s15: bool = True,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, float, float, float] | None = None,
) -> int:
    """Enable or disable native Blackwell cuDNN FP8 SDPA (with fused `S15` QKV-prep->FP8 by default).

    Automatically disables during `model.eval()`, variable-aspect validation, and `set_fp8_enabled(model, False)`
    BF16 cooldown with zero Dynamo recompiles. When `use_s15=True` and `allow_asym_t8 is None`, enables
    `512^2 T=8 AsymKV` (`L_kv=2824`) automatically alongside `640^2` and `AsymKV-TopK` lengths.
    """
    eff_ls = frozenset(int(x) for x in static_train_ls) if static_train_ls is not None else STATIC_FP8_SDPA_TRAIN_LS
    eff_allow_t8 = bool(use_s15) if allow_asym_t8 is None else bool(allow_asym_t8)
    if static_kv_ls is not None:
        eff_kv_ls = frozenset(int(x) for x in static_kv_ls)
    else:
        eff_kv_ls = STATIC_FP8_SDPA_ASYM_KV_LS | ({2824} if eff_allow_t8 else set())
    eff_hr = DEFAULT_S15_HEADROOMS if headrooms is None else tuple(float(h) for h in headrooms)
    if len(eff_hr) != S15_RING_NUM_SITES:
        raise ValueError(f"Expected {S15_RING_NUM_SITES} S15 headrooms, got {len(eff_hr)}")
    count = 0
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        if isinstance(orig, FlashAttention3D):
            was_en = bool(getattr(orig, "use_fp8_sdpa", False))
            orig.use_fp8_sdpa = bool(enabled)
            orig._fp8_sdpa_static_ls = eff_ls
            orig._fp8_sdpa_static_kv_ls = eff_kv_ls
            orig._fp8_sdpa_ds_scale_coef = float(ds_scale_coef)
            orig.s15_fp8_sdpa_active = bool(use_s15)
            orig._s15_use_delayed_amax = bool(use_delayed_amax)
            orig._s15_headrooms = eff_hr
            if bool(enabled) and bool(use_s15) and bool(use_delayed_amax):
                p0 = next(orig.parameters(), None)
                if p0 is not None and p0.is_cuda:
                    ring = _s15_get_or_init_ring(orig, p0.device)
                    if not was_en:
                        reset_s15_amax_ring(ring)
            count += 1
    return count


def set_fp8_sdpa_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle `use_fp8_sdpa` across all `FlashAttention3D` modules in `model` without altering static shape sets."""
    count = 0
    en = bool(enabled)
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        if isinstance(orig, FlashAttention3D):
            was_en = bool(orig.use_fp8_sdpa)
            orig.use_fp8_sdpa = en
            if en and (not was_en):
                ring = getattr(orig, "_s15_fp8_sdpa_amax_ring", None)
                if isinstance(ring, torch.Tensor):
                    reset_s15_amax_ring(ring)
            count += 1
    return count


# =============================================================================
# Gen 9 Native S15: Fused QKV-Prep -> Direct cuDNN FP8 E4M3 + Delayed-Amax dO
# (Zero monkey-patching, public `second_opt::s15_*` custom ops + AutocastCUDA)
# =============================================================================

S15_SITE_Q: int = 0
S15_SITE_K: int = 1
S15_SITE_V: int = 2
S15_SITE_DO: int = 3
S15_RING_NUM_SITES: int = 4
S15_RING_SLOTS: int = 6  # [hist0, hist1, hist2, hist3, cur_max, next_amax]

DEFAULT_S15_HEADROOMS: tuple[float, float, float, float] = (1.25, 1.25, 1.35, 2.50)

_S15RingKey = tuple[str, int | None, int]
_S15_RING_SEEDED_MASK: dict[_S15RingKey, int] = {}
_S15_RING_FINALIZERS: dict[_S15RingKey, weakref.finalize] = {}
_S15_RING_TOKENS: dict[_S15RingKey, object] = {}

# `#994` Gap A: per-ring delayed amax(dS) history `[hist0..hist3, cur_max, next_amax]` int32 (FP32 bits). It lives in a
# side table keyed like the seeded mask (so the public `[4, 6]` ring layout is unchanged), is rotated at the start of
# every delayed backward, is filled by the cuDNN bwd graph's own `RED_AMAX(dS)` output (uid 40, already computed), and
# sets `est_ds = max(est_ds_heuristic, S15_DS_HIST_HEADROOM * cur_max)`. No extra passes, no host syncs.
# Headroom 1.25 (matches the Q/K site headroom) makes this a pure safety net. In the live S15 path the heuristic already
# carries `hr_do = 2.5`, so it sits 1.1-1.4x above amax(dS) for QK sharpness s = 2-4 and the floor does not bind:
# outputs are unchanged. A 2.0 floor would bind there and only coarsen the dS grid (measured -3e-5 dQ cosine at
# s <= 2.5). The floor binds only when the heuristic truly undershoots amax(dS), e.g. lower `hr_do` / `ds_scale_coef`.
_S15_DS_RINGS: dict[_S15RingKey, torch.Tensor] = {}
_S15_DS_DELAYED_SCALE: bool = True
S15_DS_HIST_HEADROOM: float = 1.25


def set_s15_ds_delayed_scale(enabled: bool) -> bool:
    """Enable/disable the delayed amax(dS) floor on the S15 FP8 dS scale; returns the previous setting."""
    global _S15_DS_DELAYED_SCALE
    prev = _S15_DS_DELAYED_SCALE
    _S15_DS_DELAYED_SCALE = bool(enabled)
    return prev


def _s15_get_ds_ring(ring: torch.Tensor) -> torch.Tensor:
    key = _s15_ring_key(ring)
    ds = _S15_DS_RINGS.get(key)
    if ds is None or ds.device != ring.device:
        with torch.inference_mode(False):  # G18-C: never cache an inference tensor
            ds = torch.zeros((S15_RING_SLOTS,), device=ring.device, dtype=torch.int32)
        _S15_DS_RINGS[key] = ds
        _s15_attach_ring_finalizer(ring, key)
    return ds

_ENABLE_S15_FAST_TRITON_LAUNCH: bool = True
_S15_TRITON_CK_CACHE: dict[Any, tuple[Any, Any, Any, Any]] = {}


def _s15_ring_key(ring: torch.Tensor) -> _S15RingKey:
    return (ring.device.type, ring.device.index, int(ring.data_ptr()))


def _s15_cleanup_ring_key(key: _S15RingKey, token: object) -> None:
    if _S15_RING_TOKENS.get(key) is token:
        _S15_RING_SEEDED_MASK.pop(key, None)
        _S15_RING_FINALIZERS.pop(key, None)
        _S15_RING_TOKENS.pop(key, None)
        _S15_DS_RINGS.pop(key, None)


def _s15_attach_ring_finalizer(ring: torch.Tensor, key: _S15RingKey) -> None:
    if key not in _S15_RING_FINALIZERS:
        owner = ring._base if ring._base is not None else ring
        try:
            tok = object()
            _S15_RING_TOKENS[key] = tok
            _S15_RING_FINALIZERS[key] = weakref.finalize(owner, _s15_cleanup_ring_key, key, tok)
        except TypeError:
            pass


def create_s15_amax_ring(device: torch.device | str) -> torch.Tensor:
    """Create a fresh `[4, 6]` `int32` delayed-amax ring for `S15` (`Q, K, V, dO`)."""
    with torch.inference_mode(False):  # G18-C: never cache an inference tensor
        ring = torch.zeros((S15_RING_NUM_SITES, S15_RING_SLOTS), device=device, dtype=torch.int32)
    key = _s15_ring_key(ring)
    old_fin = _S15_RING_FINALIZERS.pop(key, None)
    if old_fin is not None:
        old_fin.detach()
    _S15_DS_RINGS.pop(key, None)
    _S15_RING_SEEDED_MASK[key] = 0
    _s15_attach_ring_finalizer(ring, key)
    return ring


def _is_s15_ring_seeded(ring: torch.Tensor, site_mask: int) -> bool:
    return (_S15_RING_SEEDED_MASK.get(_s15_ring_key(ring), 0) & site_mask) == site_mask


def _mark_s15_ring_seeded(ring: torch.Tensor, site_mask: int) -> None:
    key = _s15_ring_key(ring)
    _s15_attach_ring_finalizer(ring, key)
    _S15_RING_SEEDED_MASK[key] = _S15_RING_SEEDED_MASK.get(key, 0) | site_mask


def reset_s15_amax_ring(ring: torch.Tensor) -> None:
    """Zero a single `S15` `amax_ring` and clear its seeded bitmask so the next step runs exact seeding."""
    ring.zero_()
    key = _s15_ring_key(ring)
    _s15_attach_ring_finalizer(ring, key)
    _S15_RING_SEEDED_MASK[key] = 0
    ds = _S15_DS_RINGS.get(key)
    if ds is not None:
        ds.zero_()


def _s15_get_or_init_ring(mod: nn.Module, device: torch.device) -> torch.Tensor:
    ring = getattr(mod, "_s15_fp8_sdpa_amax_ring", None)
    if not isinstance(ring, torch.Tensor) or ring.device != device:
        ring = create_s15_amax_ring(device)
        mod.register_buffer("_s15_fp8_sdpa_amax_ring", ring, persistent=False)
    return ring


def _s15_has_triton_hooks() -> bool:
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


def _s15_int_spec_tag(v: int) -> int:
    base = 1 if v == 1 else (2 if (v % 16 == 0) else 0)
    return base | (4 if (v > 0x7FFFFFFF or v < -0x80000000) else 0)


def _s15_fast_triton_launch(
    jit_fn: Any,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
) -> None:
    aligned_16 = all((not isinstance(a, torch.Tensor)) or ((a.data_ptr() & 15) == 0) for a in runtime_args)
    entry = _S15_TRITON_CK_CACHE.get(cache_key) if (_ENABLE_S15_FAST_TRITON_LAUNCH and aligned_16) else None
    if entry is not None and not _s15_has_triton_hooks():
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
        _ENABLE_S15_FAST_TRITON_LAUNCH
        and aligned_16
        and ck is not None
        and entry is None
        and not _s15_has_triton_hooks()
        and not torch.cuda.is_current_stream_capturing()
        and hasattr(ck, "run")
        and hasattr(ck, "function")
        and hasattr(ck, "packed_metadata")
    ):
        # Keep `ck` strongly referenced so its CUmodule (owning `ck.function`) cannot be GC-unloaded!
        _S15_TRITON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata, ck)


def _s15_cast_cuda_autocast_fp(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dtype=dt) if (t.is_cuda and t.is_floating_point() and t.dtype != dt) else t


if _HAS_TRITON:

    @triton.jit
    def _s15_rotate_amax_ring_kernel(
        ring_ptr,  # [4, 6] int32
        NUM_SITES: tl.constexpr,
    ):
        s = tl.arange(0, 8)
        m = s < NUM_SITES
        base = s * 6
        h0 = tl.load(ring_ptr + base + 0, mask=m, other=0)
        h1 = tl.load(ring_ptr + base + 1, mask=m, other=0)
        h2 = tl.load(ring_ptr + base + 2, mask=m, other=0)
        nxt = tl.load(ring_ptr + base + 5, mask=m, other=0)
        has_nxt = (nxt > 0) & (nxt < 0x7f800000)
        nh0 = tl.where(has_nxt, nxt, h0)
        nh1 = tl.where(has_nxt, h0, h1)
        nh2 = tl.where(has_nxt, h1, h2)
        h3_old = tl.load(ring_ptr + base + 3, mask=m, other=0)
        nh3 = tl.where(has_nxt, h2, h3_old)
        cur_max = tl.maximum(tl.maximum(nh0, nh1), tl.maximum(nh2, nh3))
        tl.store(ring_ptr + base + 0, nh0, mask=m)
        tl.store(ring_ptr + base + 1, nh1, mask=m)
        tl.store(ring_ptr + base + 2, nh2, mask=m)
        tl.store(ring_ptr + base + 3, nh3, mask=m)
        tl.store(ring_ptr + base + 4, cur_max, mask=m)
        tl.store(ring_ptr + base + 5, tl.zeros_like(nh0), mask=m)

    @triton.jit
    def _s15_seed_ring_from_qkv_scales_kernel(
        qkv_scales_ptr,  # [4] f32 = [s_q, s_k, s_v, amax_v]
        ring_ptr,        # [4, 6] int32
    ):
        aq = tl.load(qkv_scales_ptr + 0) * 448.0
        ak = tl.load(qkv_scales_ptr + 1) * 448.0
        av = tl.load(qkv_scales_ptr + 3)
        aq_i = tl.where((aq > 1.5e-12) & (aq < 3.0e38), tl.cast(aq, tl.int32, bitcast=True), 0)
        ak_i = tl.where((ak > 1.5e-12) & (ak < 3.0e38), tl.cast(ak, tl.int32, bitcast=True), 0)
        av_i = tl.where((av > 1.5e-12) & (av < 3.0e38), tl.cast(av, tl.int32, bitcast=True), 0)
        offs = tl.arange(0, 8)
        m5 = offs < 5
        tl.store(ring_ptr + 0 * 6 + offs, aq_i, mask=m5)
        tl.store(ring_ptr + 1 * 6 + offs, ak_i, mask=m5)
        tl.store(ring_ptr + 2 * 6 + offs, av_i, mask=m5)
        tl.store(ring_ptr + 0 * 6 + 5, 0)
        tl.store(ring_ptr + 1 * 6 + 5, 0)
        tl.store(ring_ptr + 2 * 6 + 5, 0)

    @triton.jit
    def _s15_seed_ring_from_do_scales_kernel(
        bwd_scales_ptr,  # [3] f32 = [s_do, scale_dp, descale_dp]
        ring_ptr,        # [4, 6] int32
    ):
        ado = tl.load(bwd_scales_ptr + 0) * 448.0
        ado_i = tl.where((ado > 1.5e-12) & (ado < 3.0e38), tl.cast(ado, tl.int32, bitcast=True), 0)
        offs = tl.arange(0, 8)
        m5 = offs < 5
        tl.store(ring_ptr + 3 * 6 + offs, ado_i, mask=m5)
        tl.store(ring_ptr + 3 * 6 + 5, 0)

    @triton.jit
    def _s15_fa3d_qkv_prep_fp8_delayed_kernel(
        q_in_ptr,
        k_in_ptr,
        v_in_ptr,
        v0_ptr,
        qw_ptr,
        kw_ptr,
        v_logit_ptr,
        cos_q_ptr,
        sin_q_ptr,
        cos_k_ptr,
        sin_k_ptr,
        ring_ptr,
        q_fp8_ptr,
        k_fp8_ptr,
        v_fp8_ptr,
        qkv_scales_ptr,
        rstd_q_ptr,
        rstd_k_ptr,
        k_bf16_ptr,
        v_bf16_ptr,
        L_q,
        L_kv,
        n_prefix,
        n_tiles_q,
        hr_q,
        hr_k,
        hr_v,
        H: tl.constexpr,
        H_CHUNK: tl.constexpr,
        HALF_D: tl.constexpr,
        eps: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BATCHED_K_ROPE: tl.constexpr,
        HAS_V0: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        OUT_BHLD: tl.constexpr,
        STORE_K_BF16: tl.constexpr,
        STORE_V_BF16: tl.constexpr,
        UPDATE_NEXT: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        tile_id = tl.program_id(0)
        bhc = tl.program_id(1)
        H_GROUPS: tl.constexpr = H // H_CHUNK
        b = bhc // H_GROUPS
        h_base = (bhc % H_GROUPS) * H_CHUNK

        D: tl.constexpr = 2 * HALF_D
        inv_D: tl.constexpr = 1.0 / float(D)
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D

        if tile_id == 0 and bhc == 0:
            q_raw_i = tl.load(ring_ptr + 0 * 6 + 4)
            k_raw_i = tl.load(ring_ptr + 1 * 6 + 4)
            v_raw_i = tl.load(ring_ptr + 2 * 6 + 4)
            aq_eff = tl.maximum(
                tl.where((q_raw_i > 0) & (q_raw_i < 0x7f800000), tl.minimum(tl.cast(q_raw_i, tl.float32, bitcast=True) * hr_q, 3.0e38), 4.0),
                1e-12,
            )
            ak_eff = tl.maximum(
                tl.where((k_raw_i > 0) & (k_raw_i < 0x7f800000), tl.minimum(tl.cast(k_raw_i, tl.float32, bitcast=True) * hr_k, 3.0e38), 4.0),
                1e-12,
            )
            av_eff = tl.maximum(
                tl.where((v_raw_i > 0) & (v_raw_i < 0x7f800000), tl.minimum(tl.cast(v_raw_i, tl.float32, bitcast=True) * hr_v, 3.0e38), 8.0),
                1e-12,
            )
            tl.store(qkv_scales_ptr + 0, aq_eff * (1.0 / 448.0))
            tl.store(qkv_scales_ptr + 1, ak_eff * (1.0 / 448.0))
            tl.store(qkv_scales_ptr + 2, av_eff * (1.0 / 448.0))
            tl.store(qkv_scales_ptr + 3, av_eff)

        if tile_id < n_tiles_q:
            l_offs = tile_id * BLOCK_L + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L_q
            mask_2d = l_mask[:, None] & d_mask[None, :]

            q_raw_i = tl.load(ring_ptr + 0 * 6 + 4)
            aq_eff = tl.maximum(
                tl.where((q_raw_i > 0) & (q_raw_i < 0x7f800000), tl.minimum(tl.cast(q_raw_i, tl.float32, bitcast=True) * hr_q, 3.0e38), 4.0),
                1e-12,
            )
            inv_sq = 448.0 / aq_eff

            if USE_ROPE:
                rot_l = tl.maximum(l_offs - n_prefix, 0)
                rot_m = (l_offs >= n_prefix) & l_mask
                cs_offs = rot_l[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                cos_q = tl.load(cos_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                sin_q = tl.load(sin_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

            if USE_Q_NORM:
                qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                qw2 = tl.load(qw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]

            row_b = b.to(tl.int64) * L_q + l_offs.to(tl.int64)
            local_max_q = tl.full((), 0.0, dtype=tl.float32)
            for hc in tl.static_range(H_CHUNK):
                h = h_base + hc
                in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                x1 = tl.load(q_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                x2 = tl.load(q_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)

                if USE_Q_NORM:
                    ss = tl.sum(x1 * x1 + x2 * x2, axis=1)
                    rstd = tl.rsqrt(ss * inv_D + eps)
                    tl.store(rstd_q_ptr + row_b * H + h, rstd, mask=l_mask)
                    x1 = x1 * rstd[:, None] * qw1
                    x2 = x2 * rstd[:, None] * qw2

                if USE_ROPE:
                    y1 = x1 * cos_q - x2 * sin_q
                    y2 = x1 * sin_q + x2 * cos_q
                else:
                    y1, y2 = x1, x2

                if UPDATE_NEXT:
                    a1 = tl.abs(y1)
                    a2 = tl.abs(y2)
                    a1 = tl.where(mask_2d, tl.where(a1 <= 3.4e38, a1, 0.0), 0.0)
                    a2 = tl.where(mask_2d, tl.where(a2 <= 3.4e38, a2, 0.0), 0.0)
                    local_max_q = tl.maximum(local_max_q, tl.max(tl.maximum(a1, a2)))

                q1_fp8 = tl.clamp(y1 * inv_sq, -448.0, 448.0).to(tl.float8e4nv)
                q2_fp8 = tl.clamp(y2 * inv_sq, -448.0, 448.0).to(tl.float8e4nv)

                if OUT_BHLD:
                    out_base = ((b.to(tl.int64) * H + h) * L_q + l_offs.to(tl.int64))[:, None] * D + d_offs[None, :].to(tl.int64)
                else:
                    out_base = in_base
                tl.store(q_fp8_ptr + out_base, q1_fp8, mask=mask_2d)
                tl.store(q_fp8_ptr + out_base + HALF_D, q2_fp8, mask=mask_2d)

            if UPDATE_NEXT:
                tl.atomic_max(ring_ptr + 0 * 6 + 5, tl.cast(local_max_q, tl.int32, bitcast=True))
        else:
            kv_tile = tile_id - n_tiles_q
            l_offs = kv_tile * BLOCK_L + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L_kv
            mask_2d = l_mask[:, None] & d_mask[None, :]

            k_raw_i = tl.load(ring_ptr + 1 * 6 + 4)
            v_raw_i = tl.load(ring_ptr + 2 * 6 + 4)
            ak_eff = tl.maximum(
                tl.where((k_raw_i > 0) & (k_raw_i < 0x7f800000), tl.minimum(tl.cast(k_raw_i, tl.float32, bitcast=True) * hr_k, 3.0e38), 4.0),
                1e-12,
            )
            av_eff = tl.maximum(
                tl.where((v_raw_i > 0) & (v_raw_i < 0x7f800000), tl.minimum(tl.cast(v_raw_i, tl.float32, bitcast=True) * hr_v, 3.0e38), 8.0),
                1e-12,
            )
            inv_sk = 448.0 / ak_eff
            inv_sv = 448.0 / av_eff

            if USE_ROPE:
                rot_l = tl.maximum(l_offs - n_prefix, 0)
                rot_m = (l_offs >= n_prefix) & l_mask
                k_b_off = (b.to(tl.int64) * (L_kv - n_prefix) * HALF_D) if BATCHED_K_ROPE else tl.full((), 0, tl.int64)
                cs_offs = k_b_off + rot_l[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                cos_k = tl.load(cos_k_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                sin_k = tl.load(sin_k_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

            if USE_K_NORM:
                kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                kw2 = tl.load(kw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]

            row_b = b.to(tl.int64) * L_kv + l_offs.to(tl.int64)
            local_max_k = tl.full((), 0.0, dtype=tl.float32)
            local_max_v = tl.full((), 0.0, dtype=tl.float32)
            for hc in tl.static_range(H_CHUNK):
                h = h_base + hc
                in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                if OUT_BHLD:
                    out_base = ((b.to(tl.int64) * H + h) * L_kv + l_offs.to(tl.int64))[:, None] * D + d_offs[None, :].to(tl.int64)
                else:
                    out_base = in_base

                kx1 = tl.load(k_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                kx2 = tl.load(k_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if USE_K_NORM:
                    ss = tl.sum(kx1 * kx1 + kx2 * kx2, axis=1)
                    rstd = tl.rsqrt(ss * inv_D + eps)
                    tl.store(rstd_k_ptr + row_b * H + h, rstd, mask=l_mask)
                    kx1 = kx1 * rstd[:, None] * kw1
                    kx2 = kx2 * rstd[:, None] * kw2
                if USE_ROPE:
                    ky1 = kx1 * cos_k - kx2 * sin_k
                    ky2 = kx1 * sin_k + kx2 * cos_k
                else:
                    ky1, ky2 = kx1, kx2

                if STORE_K_BF16:
                    tl.store(k_bf16_ptr + in_base, ky1, mask=mask_2d)
                    tl.store(k_bf16_ptr + in_base + HALF_D, ky2, mask=mask_2d)

                if UPDATE_NEXT:
                    ka1 = tl.abs(ky1)
                    ka2 = tl.abs(ky2)
                    ka1 = tl.where(mask_2d, tl.where(ka1 <= 3.4e38, ka1, 0.0), 0.0)
                    ka2 = tl.where(mask_2d, tl.where(ka2 <= 3.4e38, ka2, 0.0), 0.0)
                    local_max_k = tl.maximum(local_max_k, tl.max(tl.maximum(ka1, ka2)))

                tl.store(k_fp8_ptr + out_base, tl.clamp(ky1 * inv_sk, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)
                tl.store(k_fp8_ptr + out_base + HALF_D, tl.clamp(ky2 * inv_sk, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)

                vx1 = tl.load(v_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                vx2 = tl.load(v_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if HAS_V0:
                    v01 = tl.load(v0_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                    v02 = tl.load(v0_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                    if HAS_V_LAM:
                        lam = tl.sigmoid(tl.load(v_logit_ptr + h).to(tl.float32))
                    else:
                        lam = 0.5
                    vy1 = (1.0 - lam) * vx1 + lam * v01
                    vy2 = (1.0 - lam) * vx2 + lam * v02
                else:
                    vy1, vy2 = vx1, vx2

                if STORE_V_BF16:
                    tl.store(v_bf16_ptr + in_base, vy1, mask=mask_2d)
                    tl.store(v_bf16_ptr + in_base + HALF_D, vy2, mask=mask_2d)

                if UPDATE_NEXT:
                    va1 = tl.abs(vy1)
                    va2 = tl.abs(vy2)
                    va1 = tl.where(mask_2d, tl.where(va1 <= 3.4e38, va1, 0.0), 0.0)
                    va2 = tl.where(mask_2d, tl.where(va2 <= 3.4e38, va2, 0.0), 0.0)
                    local_max_v = tl.maximum(local_max_v, tl.max(tl.maximum(va1, va2)))

                tl.store(v_fp8_ptr + out_base, tl.clamp(vy1 * inv_sv, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)
                tl.store(v_fp8_ptr + out_base + HALF_D, tl.clamp(vy2 * inv_sv, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)

            if UPDATE_NEXT:
                tl.atomic_max(ring_ptr + 1 * 6 + 5, tl.cast(local_max_k, tl.int32, bitcast=True))
                tl.atomic_max(ring_ptr + 2 * 6 + 5, tl.cast(local_max_v, tl.int32, bitcast=True))

    @triton.jit
    def _s15_fa3d_qkv_prep_bf16_and_amax_kernel(
        q_in_ptr,
        k_in_ptr,
        v_in_ptr,
        v0_ptr,
        qw_ptr,
        kw_ptr,
        v_logit_ptr,
        cos_q_ptr,
        sin_q_ptr,
        cos_k_ptr,
        sin_k_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        rstd_q_ptr,
        rstd_k_ptr,
        amax_i32_ptr,
        L_q,
        L_kv,
        n_prefix,
        n_tiles_q,
        H: tl.constexpr,
        H_CHUNK: tl.constexpr,
        HALF_D: tl.constexpr,
        eps: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BATCHED_K_ROPE: tl.constexpr,
        HAS_V0: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        OUT_BHLD: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        tile_id = tl.program_id(0)
        bhc = tl.program_id(1)
        H_GROUPS: tl.constexpr = H // H_CHUNK
        b = bhc // H_GROUPS
        h_base = (bhc % H_GROUPS) * H_CHUNK

        D: tl.constexpr = 2 * HALF_D
        inv_D: tl.constexpr = 1.0 / float(D)
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D

        if tile_id < n_tiles_q:
            l_offs = tile_id * BLOCK_L + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L_q
            mask_2d = l_mask[:, None] & d_mask[None, :]
            if USE_ROPE:
                rot_l = tl.maximum(l_offs - n_prefix, 0)
                rot_m = (l_offs >= n_prefix) & l_mask
                cs_offs = rot_l[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                cos_q = tl.load(cos_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                sin_q = tl.load(sin_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            if USE_Q_NORM:
                qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                qw2 = tl.load(qw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]

            row_b = b.to(tl.int64) * L_q + l_offs.to(tl.int64)
            local_max_q = tl.full((), 0.0, dtype=tl.float32)
            for hc in tl.static_range(H_CHUNK):
                h = h_base + hc
                in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                x1 = tl.load(q_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                x2 = tl.load(q_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if USE_Q_NORM:
                    ss = tl.sum(x1 * x1 + x2 * x2, axis=1)
                    rstd = tl.rsqrt(ss * inv_D + eps)
                    tl.store(rstd_q_ptr + row_b * H + h, rstd, mask=l_mask)
                    x1 = x1 * rstd[:, None] * qw1
                    x2 = x2 * rstd[:, None] * qw2
                if USE_ROPE:
                    y1 = x1 * cos_q - x2 * sin_q
                    y2 = x1 * sin_q + x2 * cos_q
                else:
                    y1, y2 = x1, x2

                a1 = tl.abs(y1)
                a2 = tl.abs(y2)
                a1 = tl.where(mask_2d, tl.where(a1 <= 3.4e38, a1, 0.0), 0.0)
                a2 = tl.where(mask_2d, tl.where(a2 <= 3.4e38, a2, 0.0), 0.0)
                local_max_q = tl.maximum(local_max_q, tl.max(tl.maximum(a1, a2)))

                if OUT_BHLD:
                    out_base = ((b.to(tl.int64) * H + h) * L_q + l_offs.to(tl.int64))[:, None] * D + d_offs[None, :].to(tl.int64)
                else:
                    out_base = in_base
                tl.store(q_out_ptr + out_base, y1, mask=mask_2d)
                tl.store(q_out_ptr + out_base + HALF_D, y2, mask=mask_2d)

            tl.atomic_max(amax_i32_ptr + 0, tl.cast(local_max_q, tl.int32, bitcast=True))
        else:
            kv_tile = tile_id - n_tiles_q
            l_offs = kv_tile * BLOCK_L + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L_kv
            mask_2d = l_mask[:, None] & d_mask[None, :]
            if USE_ROPE:
                rot_l = tl.maximum(l_offs - n_prefix, 0)
                rot_m = (l_offs >= n_prefix) & l_mask
                k_b_off = (b.to(tl.int64) * (L_kv - n_prefix) * HALF_D) if BATCHED_K_ROPE else tl.full((), 0, tl.int64)
                cs_offs = k_b_off + rot_l[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                cos_k = tl.load(cos_k_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                sin_k = tl.load(sin_k_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            if USE_K_NORM:
                kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                kw2 = tl.load(kw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]

            row_b = b.to(tl.int64) * L_kv + l_offs.to(tl.int64)
            local_max_k = tl.full((), 0.0, dtype=tl.float32)
            local_max_v = tl.full((), 0.0, dtype=tl.float32)
            for hc in tl.static_range(H_CHUNK):
                h = h_base + hc
                in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                if OUT_BHLD:
                    out_base = ((b.to(tl.int64) * H + h) * L_kv + l_offs.to(tl.int64))[:, None] * D + d_offs[None, :].to(tl.int64)
                else:
                    out_base = in_base

                kx1 = tl.load(k_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                kx2 = tl.load(k_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if USE_K_NORM:
                    ss = tl.sum(kx1 * kx1 + kx2 * kx2, axis=1)
                    rstd = tl.rsqrt(ss * inv_D + eps)
                    tl.store(rstd_k_ptr + row_b * H + h, rstd, mask=l_mask)
                    kx1 = kx1 * rstd[:, None] * kw1
                    kx2 = kx2 * rstd[:, None] * kw2
                if USE_ROPE:
                    ky1 = kx1 * cos_k - kx2 * sin_k
                    ky2 = kx1 * sin_k + kx2 * cos_k
                else:
                    ky1, ky2 = kx1, kx2

                ka1 = tl.abs(ky1)
                ka2 = tl.abs(ky2)
                ka1 = tl.where(mask_2d, tl.where(ka1 <= 3.4e38, ka1, 0.0), 0.0)
                ka2 = tl.where(mask_2d, tl.where(ka2 <= 3.4e38, ka2, 0.0), 0.0)
                local_max_k = tl.maximum(local_max_k, tl.max(tl.maximum(ka1, ka2)))
                tl.store(k_out_ptr + out_base, ky1, mask=mask_2d)
                tl.store(k_out_ptr + out_base + HALF_D, ky2, mask=mask_2d)

                vx1 = tl.load(v_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                vx2 = tl.load(v_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if HAS_V0:
                    v01 = tl.load(v0_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                    v02 = tl.load(v0_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                    if HAS_V_LAM:
                        lam = tl.sigmoid(tl.load(v_logit_ptr + h).to(tl.float32))
                    else:
                        lam = 0.5
                    vy1 = (1.0 - lam) * vx1 + lam * v01
                    vy2 = (1.0 - lam) * vx2 + lam * v02
                else:
                    vy1, vy2 = vx1, vx2

                va1 = tl.abs(vy1)
                va2 = tl.abs(vy2)
                va1 = tl.where(mask_2d, tl.where(va1 <= 3.4e38, va1, 0.0), 0.0)
                va2 = tl.where(mask_2d, tl.where(va2 <= 3.4e38, va2, 0.0), 0.0)
                local_max_v = tl.maximum(local_max_v, tl.max(tl.maximum(va1, va2)))
                tl.store(v_out_ptr + out_base, vy1, mask=mask_2d)
                tl.store(v_out_ptr + out_base + HALF_D, vy2, mask=mask_2d)

            tl.atomic_max(amax_i32_ptr + 1, tl.cast(local_max_k, tl.int32, bitcast=True))
            tl.atomic_max(amax_i32_ptr + 2, tl.cast(local_max_v, tl.int32, bitcast=True))

    @triton.jit
    def _s15_fp8_do_delayed_quant_kernel(
        do_ptr,
        ring_ptr,
        qkv_scales_ptr,
        out_fp8_ptr,
        bwd_scales_ptr,
        N,
        hr_do,
        sm_ds_coef,
        ds_ring_ptr,      # [6] int32 delayed amax(dS) ring (only read when HAS_DS_HIST)
        ds_hist_mult,     # headroom on the dS amax history (2.0)
        UPDATE_NEXT: tl.constexpr,
        BLOCK: tl.constexpr,
        HAS_DS_HIST: tl.constexpr = False,
    ):
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        offs = tl.arange(0, BLOCK).to(tl.int64)

        raw_i = tl.load(ring_ptr + 3 * 6 + 4)
        amax_do = tl.maximum(
            tl.where((raw_i > 0) & (raw_i < 0x7f800000), tl.minimum(tl.cast(raw_i, tl.float32, bitcast=True) * hr_do, 3.0e38), 0.5),
            1e-12,
        )
        s_do = amax_do * (1.0 / 448.0)
        inv_scale = 448.0 / amax_do

        if pid == 0:
            amax_v = tl.load(qkv_scales_ptr + 3)
            est_ds = tl.clamp(amax_do * amax_v * sm_ds_coef, 1e-20, 1e20)
            if HAS_DS_HIST:
                # `#994` Gap A: never scale dS below `ds_hist_mult x max(last 4 cuDNN amax(dS))`
                raw_ds = tl.load(ds_ring_ptr + 4)
                hist_ds = tl.where(
                    (raw_ds > 0) & (raw_ds < 0x7f800000),
                    tl.minimum(tl.cast(raw_ds, tl.float32, bitcast=True) * ds_hist_mult, 3.0e38),
                    0.0,
                )
                est_ds = tl.clamp(tl.maximum(est_ds, hist_ds), 1e-20, 1e20)
            tl.store(bwd_scales_ptr + 0, s_do)
            tl.store(bwd_scales_ptr + 1, 448.0 / est_ds)
            tl.store(bwd_scales_ptr + 2, est_ds * (1.0 / 448.0))

        local_max = tl.full((), 0.0, dtype=tl.float32)
        base = pid * BLOCK
        stride = n_progs * BLOCK
        while base < N64:
            idx = base + offs
            m = idx < N64
            xv = tl.load(do_ptr + idx, mask=m, other=0.0).to(tl.float32)
            if UPDATE_NEXT:
                ax = tl.abs(xv)
                ax = tl.where(m, tl.where(ax <= 3.4e38, ax, 0.0), 0.0)
                local_max = tl.maximum(local_max, tl.max(ax, axis=0))
            qv = tl.clamp(xv * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(out_fp8_ptr + idx, qv, mask=m)
            base += stride

        if UPDATE_NEXT:
            tl.atomic_max(ring_ptr + 3 * 6 + 5, tl.cast(local_max, tl.int32, bitcast=True))

    @triton.jit
    def _s15_fp8_do_delayed_quant_strided_kernel(
        do_ptr,          # [B, H, L_q, D] bf16/fp16 strided (stride(-1) == 1)
        ring_ptr,        # [4, 6] int32 delayed-amax ring (site 3)
        qkv_scales_ptr,  # [4] f32 (`qkv_scales[3] == amax_v`)
        out_fp8_ptr,     # [B, H, L_q, D] fp8e4m3 strided (stride(-1) == 1)
        bwd_scales_ptr,  # [3] f32: [s_do, scale_dp, descale_dp]
        src_sb, src_sh, src_sl,
        dst_sb, dst_sh, dst_sl,
        B,
        H,
        L_q,
        n_tiles_l,
        hr_do,
        sm_ds_coef,
        ds_ring_ptr,     # [6] int32 delayed amax(dS) ring (only read when HAS_DS_HIST)
        ds_hist_mult,    # headroom on the dS amax history (2.0)
        D: tl.constexpr,
        BLOCK_L: tl.constexpr,
        UPDATE_NEXT: tl.constexpr,
        HAS_DS_HIST: tl.constexpr = False,
    ):
        """`S15b` Persistent Zero-Copy Strided 1-Pass Delayed-Amax `dO (BLHD <-> BHLD) -> FP8 E4M3`."""
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        H64 = tl.full((), H, tl.int64)
        L64 = tl.full((), L_q, tl.int64)
        ntl64 = tl.full((), n_tiles_l, tl.int64)
        total_tiles = tl.full((), B, tl.int64) * H64 * ntl64
        ssb = tl.full((), src_sb, tl.int64)
        ssh = tl.full((), src_sh, tl.int64)
        ssl = tl.full((), src_sl, tl.int64)
        dsb = tl.full((), dst_sb, tl.int64)
        dsh = tl.full((), dst_sh, tl.int64)
        dsl = tl.full((), dst_sl, tl.int64)

        raw_i = tl.load(ring_ptr + 3 * 6 + 4)
        amax_do = tl.maximum(
            tl.where((raw_i > 0) & (raw_i < 0x7f800000), tl.minimum(tl.cast(raw_i, tl.float32, bitcast=True) * hr_do, 3.0e38), 0.5),
            1e-12,
        )
        s_do = amax_do * (1.0 / 448.0)
        inv_scale = 448.0 / amax_do

        if pid == 0:
            amax_v = tl.load(qkv_scales_ptr + 3)
            est_ds = tl.clamp(amax_do * amax_v * sm_ds_coef, 1e-20, 1e20)
            if HAS_DS_HIST:
                # `#994` Gap A: never scale dS below `ds_hist_mult x max(last 4 cuDNN amax(dS))`
                raw_ds = tl.load(ds_ring_ptr + 4)
                hist_ds = tl.where(
                    (raw_ds > 0) & (raw_ds < 0x7f800000),
                    tl.minimum(tl.cast(raw_ds, tl.float32, bitcast=True) * ds_hist_mult, 3.0e38),
                    0.0,
                )
                est_ds = tl.clamp(tl.maximum(est_ds, hist_ds), 1e-20, 1e20)
            tl.store(bwd_scales_ptr + 0, s_do)
            tl.store(bwd_scales_ptr + 1, 448.0 / est_ds)
            tl.store(bwd_scales_ptr + 2, est_ds * (1.0 / 448.0))

        l_local = tl.arange(0, BLOCK_L).to(tl.int64)
        d_offs = tl.arange(0, D).to(tl.int64)
        local_max = tl.full((), 0.0, dtype=tl.float32)

        t_idx = pid
        while t_idx < total_tiles:
            bh = t_idx // ntl64
            tl_id = t_idx % ntl64
            b = bh // H64
            h = bh % H64
            l_offs = tl_id * BLOCK_L + l_local
            m = (l_offs < L64)[:, None]
            src_offs = b * ssb + h * ssh + l_offs[:, None] * ssl + d_offs[None, :]
            dst_offs = b * dsb + h * dsh + l_offs[:, None] * dsl + d_offs[None, :]
            xv = tl.load(do_ptr + src_offs, mask=m, other=0.0).to(tl.float32)
            if UPDATE_NEXT:
                ax = tl.abs(xv)
                ax = tl.where(m, tl.where(ax <= 3.4e38, ax, 0.0), 0.0)
                local_max = tl.maximum(local_max, tl.max(ax))
            qv = tl.clamp(xv * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(out_fp8_ptr + dst_offs, qv, mask=m)
            t_idx += n_progs

        if UPDATE_NEXT:
            tl.atomic_max(ring_ptr + 3 * 6 + 5, tl.cast(local_max, tl.int32, bitcast=True))

    @triton.jit
    def _s15_fa3d_qkv_prep_bwd_kernel(
        q_in_ptr,
        k_in_ptr,
        v_in_ptr,
        v0_ptr,
        qw_ptr,
        kw_ptr,
        v_logit_ptr,
        rstd_q_ptr,
        rstd_k_ptr,
        cos_q_ptr,
        sin_q_ptr,
        cos_k_ptr,
        sin_k_ptr,
        dq_out_ptr,
        dk_out_ptr,
        dv_out_ptr,
        dq_in_ptr,
        dk_in_ptr,
        dv_in_ptr,
        dv0_ptr,
        dqw_part_ptr,
        dkw_part_ptr,
        dvlam_part_ptr,
        dqo_sb, dqo_sl, dqo_sh,
        dko_sb, dko_sl, dko_sh,
        dvo_sb, dvo_sl, dvo_sh,
        L_q,
        L_kv,
        n_prefix,
        n_tiles_q,
        n_tiles_kv,
        n_ctas_q,
        n_ctas_kv,
        H: tl.constexpr,
        H_CHUNK: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BATCHED_K_ROPE: tl.constexpr,
        HAS_V0: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        SKIP_V: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        cta_id = tl.program_id(0)
        bhc = tl.program_id(1)
        H_GROUPS: tl.constexpr = H // H_CHUNK
        b = bhc // H_GROUPS
        h_group = bhc % H_GROUPS
        h_base = h_group * H_CHUNK

        D: tl.constexpr = 2 * HALF_D
        inv_D: tl.constexpr = 1.0 / float(D)
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D

        if cta_id < n_ctas_q:
            if USE_Q_NORM:
                qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                qw2 = tl.load(qw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                dqw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
                dqw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

            t_idx = cta_id
            while t_idx < n_tiles_q:
                l_offs = t_idx * BLOCK_L + tl.arange(0, BLOCK_L)
                l_mask = l_offs < L_q
                mask_2d = l_mask[:, None] & d_mask[None, :]

                if USE_ROPE:
                    rot_l = tl.maximum(l_offs - n_prefix, 0)
                    rot_m = (l_offs >= n_prefix) & l_mask
                    cs_offs = rot_l[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                    cos_q = tl.load(cos_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                    sin_q = tl.load(sin_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

                row_b = b.to(tl.int64) * L_q + l_offs.to(tl.int64)
                for hc in tl.static_range(H_CHUNK):
                    h = h_base + hc
                    dqo_base = (
                        b.to(tl.int64) * dqo_sb
                        + l_offs[:, None].to(tl.int64) * dqo_sl
                        + h.to(tl.int64) * dqo_sh
                        + d_offs[None, :].to(tl.int64)
                    )
                    dy1 = tl.load(dq_out_ptr + dqo_base, mask=mask_2d, other=0.0).to(tl.float32)
                    dy2 = tl.load(dq_out_ptr + dqo_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)

                    if USE_ROPE:
                        dn1 = dy1 * cos_q + dy2 * sin_q
                        dn2 = -dy1 * sin_q + dy2 * cos_q
                    else:
                        dn1, dn2 = dy1, dy2

                    in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                    if USE_Q_NORM:
                        x1 = tl.load(q_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                        x2 = tl.load(q_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                        rstd = tl.load(rstd_q_ptr + row_b * H + h, mask=l_mask, other=0.0).to(tl.float32)[:, None]
                        xh1 = x1 * rstd
                        xh2 = x2 * rstd
                        dqw1_acc += tl.sum(dn1 * xh1, axis=0)
                        dqw2_acc += tl.sum(dn2 * xh2, axis=0)
                        u1 = dn1 * qw1
                        u2 = dn2 * qw2
                        c_rms = tl.sum(u1 * xh1 + u2 * xh2, axis=1)[:, None] * inv_D
                        dx1 = rstd * (u1 - xh1 * c_rms)
                        dx2 = rstd * (u2 - xh2 * c_rms)
                    else:
                        dx1, dx2 = dn1, dn2

                    tl.store(dq_in_ptr + in_base, dx1, mask=mask_2d)
                    tl.store(dq_in_ptr + in_base + HALF_D, dx2, mask=mask_2d)

                t_idx += n_ctas_q

            if USE_Q_NORM:
                p_row = (bhc.to(tl.int64) * n_ctas_q + cta_id.to(tl.int64)) * D
                tl.store(dqw_part_ptr + p_row + d_offs, dqw1_acc, mask=d_mask)
                tl.store(dqw_part_ptr + p_row + HALF_D + d_offs, dqw2_acc, mask=d_mask)
        else:
            kv_cta = cta_id - n_ctas_q
            if USE_K_NORM:
                kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                kw2 = tl.load(kw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                dkw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
                dkw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

            t_idx = kv_cta
            while t_idx < n_tiles_kv:
                l_offs = t_idx * BLOCK_L + tl.arange(0, BLOCK_L)
                l_mask = l_offs < L_kv
                mask_2d = l_mask[:, None] & d_mask[None, :]

                if USE_ROPE:
                    rot_l = tl.maximum(l_offs - n_prefix, 0)
                    rot_m = (l_offs >= n_prefix) & l_mask
                    k_b_off = (b.to(tl.int64) * (L_kv - n_prefix) * HALF_D) if BATCHED_K_ROPE else tl.full((), 0, tl.int64)
                    cs_offs = k_b_off + rot_l[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                    cos_k = tl.load(cos_k_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                    sin_k = tl.load(sin_k_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

                row_b = b.to(tl.int64) * L_kv + l_offs.to(tl.int64)
                for hc in tl.static_range(H_CHUNK):
                    h = h_base + hc
                    in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)

                    dko_base = (
                        b.to(tl.int64) * dko_sb
                        + l_offs[:, None].to(tl.int64) * dko_sl
                        + h.to(tl.int64) * dko_sh
                        + d_offs[None, :].to(tl.int64)
                    )
                    dky1 = tl.load(dk_out_ptr + dko_base, mask=mask_2d, other=0.0).to(tl.float32)
                    dky2 = tl.load(dk_out_ptr + dko_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                    if USE_ROPE:
                        dkn1 = dky1 * cos_k + dky2 * sin_k
                        dkn2 = -dky1 * sin_k + dky2 * cos_k
                    else:
                        dkn1, dkn2 = dky1, dky2

                    if USE_K_NORM:
                        kx1 = tl.load(k_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                        kx2 = tl.load(k_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                        rstd = tl.load(rstd_k_ptr + row_b * H + h, mask=l_mask, other=0.0).to(tl.float32)[:, None]
                        kxh1 = kx1 * rstd
                        kxh2 = kx2 * rstd
                        dkw1_acc += tl.sum(dkn1 * kxh1, axis=0)
                        dkw2_acc += tl.sum(dkn2 * kxh2, axis=0)
                        ku1 = dkn1 * kw1
                        ku2 = dkn2 * kw2
                        kc_rms = tl.sum(ku1 * kxh1 + ku2 * kxh2, axis=1)[:, None] * inv_D
                        dkx1 = rstd * (ku1 - kxh1 * kc_rms)
                        dkx2 = rstd * (ku2 - kxh2 * kc_rms)
                    else:
                        dkx1, dkx2 = dkn1, dkn2

                    tl.store(dk_in_ptr + in_base, dkx1, mask=mask_2d)
                    tl.store(dk_in_ptr + in_base + HALF_D, dkx2, mask=mask_2d)

                    if not SKIP_V:
                        dvo_base = (
                            b.to(tl.int64) * dvo_sb
                            + l_offs[:, None].to(tl.int64) * dvo_sl
                            + h.to(tl.int64) * dvo_sh
                            + d_offs[None, :].to(tl.int64)
                        )
                        dvy1 = tl.load(dv_out_ptr + dvo_base, mask=mask_2d, other=0.0).to(tl.float32)
                        dvy2 = tl.load(dv_out_ptr + dvo_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                        if HAS_V0:
                            if HAS_V_LAM:
                                lam = tl.sigmoid(tl.load(v_logit_ptr + h).to(tl.float32))
                                vx1 = tl.load(v_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                                vx2 = tl.load(v_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                                v01 = tl.load(v0_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                                v02 = tl.load(v0_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                                dl_sum = tl.sum(dvy1 * (v01 - vx1) + dvy2 * (v02 - vx2)) * lam * (1.0 - lam)
                                vlam_idx = (b.to(tl.int64) * n_ctas_kv + kv_cta.to(tl.int64)) * H + h
                                prev_dl = tl.load(dvlam_part_ptr + vlam_idx, mask=(t_idx > kv_cta), other=0.0)
                                tl.store(dvlam_part_ptr + vlam_idx, prev_dl + dl_sum)
                            else:
                                lam = 0.5
                            tl.store(dv_in_ptr + in_base, (1.0 - lam) * dvy1, mask=mask_2d)
                            tl.store(dv_in_ptr + in_base + HALF_D, (1.0 - lam) * dvy2, mask=mask_2d)
                            tl.store(dv0_ptr + in_base, lam * dvy1, mask=mask_2d)
                            tl.store(dv0_ptr + in_base + HALF_D, lam * dvy2, mask=mask_2d)
                        else:
                            tl.store(dv_in_ptr + in_base, dvy1, mask=mask_2d)
                            tl.store(dv_in_ptr + in_base + HALF_D, dvy2, mask=mask_2d)

                t_idx += n_ctas_kv

            if USE_K_NORM:
                p_row = (bhc.to(tl.int64) * n_ctas_kv + kv_cta.to(tl.int64)) * D
                tl.store(dkw_part_ptr + p_row + d_offs, dkw1_acc, mask=d_mask)
                tl.store(dkw_part_ptr + p_row + HALF_D + d_offs, dkw2_acc, mask=d_mask)

    @triton.jit
    def _s15_reduce_bwd_parts_kernel(
        dqw_part_ptr,
        dkw_part_ptr,
        dvlam_part_ptr,
        dqw_out_ptr,
        dkw_out_ptr,
        dvlam_out_ptr,
        n_rows_q,
        n_rows_k,
        n_rows_v,
        D: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_R: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r_tile = tl.arange(0, BLOCK_R)
        if pid == 0 and USE_Q_NORM:
            d_offs = tl.arange(0, D)
            acc = tl.zeros((D,), dtype=tl.float32)
            r = 0
            while r < n_rows_q:
                rows = r + r_tile
                rm = rows < n_rows_q
                vals = tl.load(dqw_part_ptr + rows[:, None] * D + d_offs[None, :], mask=rm[:, None], other=0.0)
                acc += tl.sum(vals, axis=0)
                r += BLOCK_R
            tl.store(dqw_out_ptr + d_offs, acc)
        elif pid == 1 and USE_K_NORM:
            d_offs = tl.arange(0, D)
            acc = tl.zeros((D,), dtype=tl.float32)
            r = 0
            while r < n_rows_k:
                rows = r + r_tile
                rm = rows < n_rows_k
                vals = tl.load(dkw_part_ptr + rows[:, None] * D + d_offs[None, :], mask=rm[:, None], other=0.0)
                acc += tl.sum(vals, axis=0)
                r += BLOCK_R
            tl.store(dkw_out_ptr + d_offs, acc)
        elif pid == 2 and HAS_V_LAM:
            h_offs = tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            r = 0
            while r < n_rows_v:
                rows = r + r_tile
                rm = rows < n_rows_v
                vals = tl.load(
                    dvlam_part_ptr + rows[:, None] * H + h_offs[None, :],
                    mask=rm[:, None] & h_mask[None, :],
                    other=0.0,
                )
                acc += tl.sum(vals, axis=0)
                r += BLOCK_R
            tl.store(dvlam_out_ptr + h_offs, acc, mask=h_mask)

    # ---- A3: Single-Kernel Channel-Last AsymKV 2x2 AvgPool (Zero Transpose, Zero Atomic Bwd!) ----

    @triton.jit
    def _asym_kv_pool2x2_blc_fwd_kernel(
        x_ptr,          # [B, L_in, C] contiguous
        out_ptr,        # [B, L_out, C] contiguous
        L_in,
        L_out,
        C,
        n_copy,         # R + H*W
        n_pool,         # (T - 1) * H_k * W_k
        n_tiles_copy,
        H, W, H_k, W_k,
        BLOCK_L: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        tile_l = tl.program_id(0)
        tile_c = tl.program_id(1)
        b = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Lin64 = tl.full((), L_in, tl.int64)
        Lout64 = tl.full((), L_out, tl.int64)
        nc64 = tl.full((), n_copy, tl.int64)
        HW64 = tl.full((), H, tl.int64) * tl.full((), W, tl.int64)
        W64 = tl.full((), W, tl.int64)
        HWk64 = tl.full((), H_k, tl.int64) * tl.full((), W_k, tl.int64)

        c_offs = tile_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c64 = c_offs.to(tl.int64)

        if tile_l < n_tiles_copy:
            l_offs = tile_l * BLOCK_L + tl.arange(0, BLOCK_L)
            l_mask = l_offs < n_copy
            m = l_mask[:, None] & c_mask[None, :]
            l64 = l_offs.to(tl.int64)
            xv = tl.load(x_ptr + (b * Lin64 + l64[:, None]) * C64 + c64[None, :], mask=m, other=0.0)
            tl.store(out_ptr + (b * Lout64 + l64[:, None]) * C64 + c64[None, :], xv, mask=m)
        else:
            p_idx = (tile_l - n_tiles_copy) * BLOCK_L + tl.arange(0, BLOCK_L)
            p_mask = p_idx < n_pool
            p64 = p_idx.to(tl.int64)
            t_rel = p64 // HWk64
            rem = p64 % HWk64
            oh = rem // W_k
            ow = rem % W_k

            ih0 = oh * 2
            ih1 = ih0 + 1
            iw0 = ow * 2
            iw1 = iw0 + 1
            h1_ok = ih1 < H
            w1_ok = iw1 < W

            m00 = p_mask[:, None] & c_mask[None, :]
            m01 = (p_mask & w1_ok)[:, None] & c_mask[None, :]
            m10 = (p_mask & h1_ok)[:, None] & c_mask[None, :]
            m11 = (p_mask & h1_ok & w1_ok)[:, None] & c_mask[None, :]

            f_base = b * Lin64 + nc64 + t_rel * HW64
            r0 = f_base + ih0 * W64
            r1 = f_base + ih1 * W64

            v00 = tl.load(x_ptr + (r0 + iw0)[:, None] * C64 + c64[None, :], mask=m00, other=0.0).to(tl.float32)
            v01 = tl.load(x_ptr + (r0 + iw1)[:, None] * C64 + c64[None, :], mask=m01, other=0.0).to(tl.float32)
            v10 = tl.load(x_ptr + (r1 + iw0)[:, None] * C64 + c64[None, :], mask=m10, other=0.0).to(tl.float32)
            v11 = tl.load(x_ptr + (r1 + iw1)[:, None] * C64 + c64[None, :], mask=m11, other=0.0).to(tl.float32)

            cnt = (1.0 + tl.where(h1_ok, 1.0, 0.0)) * (1.0 + tl.where(w1_ok, 1.0, 0.0))
            avg = (v00 + v01 + v10 + v11) / cnt[:, None]
            tl.store(out_ptr + (b * Lout64 + nc64 + p64[:, None]) * C64 + c64[None, :], avg, mask=m00)

    @triton.jit
    def _asym_kv_pool2x2_blc_bwd_kernel(
        dout_ptr,       # [B, L_out, C] contiguous
        dx_ptr,         # [B, L_in, C] contiguous
        L_in,
        L_out,
        C,
        n_copy,         # R + H*W
        n_rest_in,      # (T - 1) * H * W
        n_tiles_copy,
        H, W, H_k, W_k,
        BLOCK_L: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        tile_l = tl.program_id(0)
        tile_c = tl.program_id(1)
        b = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Lin64 = tl.full((), L_in, tl.int64)
        Lout64 = tl.full((), L_out, tl.int64)
        nc64 = tl.full((), n_copy, tl.int64)
        HW64 = tl.full((), H, tl.int64) * tl.full((), W, tl.int64)
        HWk64 = tl.full((), H_k, tl.int64) * tl.full((), W_k, tl.int64)
        Wk64 = tl.full((), W_k, tl.int64)

        c_offs = tile_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c64 = c_offs.to(tl.int64)

        if tile_l < n_tiles_copy:
            l_offs = tile_l * BLOCK_L + tl.arange(0, BLOCK_L)
            l_mask = l_offs < n_copy
            m = l_mask[:, None] & c_mask[None, :]
            l64 = l_offs.to(tl.int64)
            gv_copy = tl.load(dout_ptr + (b * Lout64 + l64[:, None]) * C64 + c64[None, :], mask=m, other=0.0)
            tl.store(dx_ptr + (b * Lin64 + l64[:, None]) * C64 + c64[None, :], gv_copy, mask=m)
        else:
            r_idx = (tile_l - n_tiles_copy) * BLOCK_L + tl.arange(0, BLOCK_L)
            r_mask = r_idx < n_rest_in
            m = r_mask[:, None] & c_mask[None, :]
            r64 = r_idx.to(tl.int64)
            t_rel = r64 // HW64
            rem = r64 % HW64
            ih = rem // W
            iw = rem % W
            oh = ih // 2
            ow = iw // 2
            cnt_h = tl.where((oh * 2 + 1) < H, 2.0, 1.0)
            cnt_w = tl.where((ow * 2 + 1) < W, 2.0, 1.0)
            inv_cnt = 1.0 / (cnt_h * cnt_w)
            p_idx = t_rel * HWk64 + oh * Wk64 + ow
            gv = tl.load(dout_ptr + (b * Lout64 + nc64 + p_idx[:, None]) * C64 + c64[None, :], mask=m, other=0.0).to(tl.float32)
            tl.store(dx_ptr + (b * Lin64 + nc64 + r64[:, None]) * C64 + c64[None, :], gv * inv_cnt[:, None], mask=m)

    @triton.jit
    def _v0_asym_topk_parent_fwd_kernel(
        v0_ptr,
        topk_ptr,
        out_ptr,
        L_pool,
        L_topk,
        C,
        n_copy,
        N_p,
        k_eff,
        Tm1,
        W,
        S,
        BLOCK_C: tl.constexpr,
    ):
        """Single-kernel coalesced `v0_pool` copy + `parent_gather` append (`0` spills, `0` intermediate indices)."""
        l = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)
        L_pool64 = tl.full((), L_pool, tl.int64)
        L_topk64 = tl.full((), L_topk, tl.int64)
        C64 = tl.full((), C, tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C64
        if l < L_pool64:
            src_l = l
        else:
            k_flat = l - L_pool64
            tp = k_flat // k_eff
            j = k_flat % k_eff
            tok = tl.load(topk_ptr + (b * Tm1 + tp) * k_eff + j).to(tl.int64)
            hy = tok // W
            hx = tok % W
            wp_s = (W + S - 1) // S
            src_l = n_copy + tp * N_p + (hy // S) * wp_s + (hx // S)
        x = tl.load(v0_ptr + (b * L_pool64 + src_l) * C64 + c_offs, mask=c_mask, other=0.0)
        tl.store(out_ptr + (b * L_topk64 + l) * C64 + c_offs, x, mask=c_mask)

    @triton.jit
    def _v0_asym_topk_inv_map_kernel(
        topk_ptr,
        inv_child_ptr,
        B_K_tot,
        K_tot,
        Tm1_Np,
        N_p,
        k_eff,
        W,
        S,
        S2: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Collision-free inverse scatter `(tp, hy//S, hx//S, (hy%S)*S + (hx%S)) -> k_flat` (`0` atomics)."""
        pid = tl.program_id(0).to(tl.int64)
        idx = pid * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        m = idx < B_K_tot
        b = idx // K_tot
        k_flat = idx % K_tot
        tp = k_flat // k_eff
        tok = tl.load(topk_ptr + idx, mask=m, other=0).to(tl.int64)
        hy = tok // W
        hx = tok % W
        wp_s = (W + S - 1) // S
        p_flat = tp * N_p + (hy // S) * wp_s + (hx // S)
        slot = (hy % S) * S + (hx % S)
        tl.store(inv_child_ptr + (b * Tm1_Np + p_flat) * S2 + slot, k_flat.to(tl.int32), mask=m)

    @triton.jit
    def _v0_asym_topk_parent_bwd_kernel(
        dout_ptr,
        inv_child_ptr,
        dv0_ptr,
        L_pool,
        L_topk,
        C,
        n_copy,
        Tm1_Np,
        S2: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-atomic bitwise-deterministic coalesced backward for `v0_asym_topk_parent` (`0` spills)."""
        l = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)
        L_pool64 = tl.full((), L_pool, tl.int64)
        L_topk64 = tl.full((), L_topk, tl.int64)
        C64 = tl.full((), C, tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C64
        acc = tl.load(dout_ptr + (b * L_topk64 + l) * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        if l >= n_copy:
            p_flat = l - n_copy
            inv_base = (b * Tm1_Np + p_flat) * S2
            for slot in tl.static_range(S2):
                k_flat = tl.load(inv_child_ptr + inv_base + slot).to(tl.int64)
                if k_flat >= 0:
                    acc += tl.load(
                        dout_ptr + (b * L_topk64 + L_pool64 + k_flat) * C64 + c_offs,
                        mask=c_mask,
                        other=0.0,
                    ).to(tl.float32)
        tl.store(dv0_ptr + (b * L_pool64 + l) * C64 + c_offs, acc.to(dv0_ptr.dtype.element_ty), mask=c_mask)


def _s15_alloc_fp8_sdpa_tensor(
    B: int, H: int, L: int, D: int, device: torch.device, out_bhld: bool
) -> torch.Tensor:
    if out_bhld:
        return torch.empty((B, H, L, D), device=device, dtype=torch.float8_e4m3fn)
    return torch.empty((B, L, H, D), device=device, dtype=torch.float8_e4m3fn).transpose(1, 2)


def _s15_alloc_bf_sdpa_tensor(
    B: int, H: int, L: int, D: int, device: torch.device, dtype: torch.dtype, out_bhld: bool
) -> torch.Tensor:
    if out_bhld:
        return torch.empty((B, H, L, D), device=device, dtype=dtype)
    return torch.empty((B, L, H, D), device=device, dtype=dtype).transpose(1, 2)


def _s15_cudnn_fp8_exec_fwd(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    qkv_scales: torch.Tensor,
    sm_scale: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, Lq, D = q_fp8.shape
    Lkv = int(k_fp8.shape[2])
    q_is_blhd = (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous()
    o = _s15_alloc_bf_sdpa_tensor(B, H, Lq, D, q_fp8.device, out_dtype, out_bhld=(not q_is_blhd))
    stats = torch.empty((B, H, Lq, 1), device=q_fp8.device, dtype=torch.float32)

    if B == 0 or Lq == 0 or Lkv == 0:
        if Lq > 0:
            o.zero_()
            stats.zero_()
        return o, stats

    o_dt = _torch_to_cudnn_dtype(out_dtype)
    dev_idx = q_fp8.device.index if q_fp8.device.index is not None else torch.cuda.current_device()
    handle = _get_cudnn_thread_handle(q_fp8.device)
    q_s = tuple(int(s) for s in q_fp8.stride())
    k_s = tuple(int(s) for s in k_fp8.stride())
    plan, ws_bytes = _get_or_build_cudnn_fwd_plan(handle, dev_idx, B, H, Lq, Lkv, D, q_s, k_s, o_dt)

    const_sc = _get_cudnn_const_scalars(q_fp8.device)
    amax_sink, ws = _get_cudnn_dev_scratch(q_fp8.device, ws_bytes)
    sm_c = ctypes.c_float(float(sm_scale))

    c_vp = ctypes.c_void_p
    base_s = qkv_scales.data_ptr()
    base_c = const_sc.data_ptr()
    base_a = amax_sink.data_ptr()
    ptrs = (c_vp * 14)(
        q_fp8.data_ptr(),
        k_fp8.data_ptr(),
        v_fp8.data_ptr(),
        o.data_ptr(),
        stats.data_ptr(),
        ctypes.addressof(sm_c),
        base_s + 0,
        base_s + 4,
        base_s + 8,
        base_c + 0,
        base_c + 4,
        base_c + 8,
        base_a + 0,
        base_a + 4,
    )
    vp = c_vp()
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_VP, ctypes.byref(vp)), "s15 fwd vp")
    try:
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1000, _CUDNN_T_INT64, 14, _CUDNN_FWD_UIDS), "s15 fwd vp u")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1001, _CUDNN_T_VOID_P, 14, ptrs), "s15 fwd vp p")
        ws_p = c_vp(ws.data_ptr())
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1003, _CUDNN_T_VOID_P, 1, ctypes.byref(ws_p)), "s15 fwd vp ws")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(vp), "s15 fwd vp fin")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendExecute(handle, plan, vp), "s15 fwd exec")
    finally:
        _CUDNN_LIB_GRAPH.cudnnBackendDestroyDescriptor(vp)
    return o, stats


def _s15_cudnn_fp8_exec_bwd(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o_c: torch.Tensor,
    do_fp8: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    bwd_scales: torch.Tensor,
    sm_scale: float,
    out_dtype: torch.dtype,
    ds_amax_ptr: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, Lq, D = q_fp8.shape
    Lkv = int(k_fp8.shape[2])
    q_is_blhd = (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous()
    k_is_blhd = (not k_fp8.is_contiguous()) and k_fp8.transpose(1, 2).is_contiguous()
    dq = _s15_alloc_bf_sdpa_tensor(B, H, Lq, D, q_fp8.device, out_dtype, out_bhld=(not q_is_blhd))
    dk = _s15_alloc_bf_sdpa_tensor(B, H, Lkv, D, k_fp8.device, out_dtype, out_bhld=(not k_is_blhd))
    dv = _s15_alloc_bf_sdpa_tensor(B, H, Lkv, D, k_fp8.device, out_dtype, out_bhld=(not k_is_blhd))

    if B == 0 or Lq == 0 or Lkv == 0:
        if dq.numel() > 0:
            dq.zero_()
        if dk.numel() > 0:
            dk.zero_()
        if dv.numel() > 0:
            dv.zero_()
        return dq, dk, dv

    o_dt = _torch_to_cudnn_dtype(out_dtype)
    dev_idx = q_fp8.device.index if q_fp8.device.index is not None else torch.cuda.current_device()
    handle = _get_cudnn_thread_handle(q_fp8.device)
    q_s = tuple(int(s) for s in q_fp8.stride())
    k_s = tuple(int(s) for s in k_fp8.stride())
    plan, ws_bytes = _get_or_build_cudnn_bwd_plan(handle, dev_idx, B, H, Lq, Lkv, D, q_s, k_s, o_dt)

    const_sc = _get_cudnn_const_scalars(q_fp8.device)
    amax_sink, ws = _get_cudnn_dev_scratch(q_fp8.device, ws_bytes)
    sm_c = ctypes.c_float(float(sm_scale))

    c_vp = ctypes.c_void_p
    base_s = qkv_scales.data_ptr()
    base_b = bwd_scales.data_ptr()
    base_c = const_sc.data_ptr()
    base_a = amax_sink.data_ptr()
    ptrs = (c_vp * 27)(
        q_fp8.data_ptr(),
        k_fp8.data_ptr(),
        k_fp8.data_ptr(),
        v_fp8.data_ptr(),
        o_c.data_ptr(),
        do_fp8.data_ptr(),
        stats.data_ptr(),
        dq.data_ptr(),
        dk.data_ptr(),
        dv.data_ptr(),
        ctypes.addressof(sm_c),
        base_s + 0,
        base_s + 4,
        base_s + 8,
        base_b + 0,
        base_c + 0,
        base_b + 8,
        base_c + 4,
        base_b + 4,
        base_c + 8,
        base_c + 8,
        base_c + 8,
        base_c + 8,
        # uid 40 = amax(dS): written straight into the caller's delayed dS ring slot when provided (`#994` Gap A)
        int(ds_amax_ptr) if ds_amax_ptr else base_a + 0,
        base_a + 4,
        base_a + 8,
        base_a + 12,
    )
    vp = c_vp()
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_VP, ctypes.byref(vp)), "s15 bwd vp")
    try:
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1000, _CUDNN_T_INT64, 27, _CUDNN_BWD_UIDS), "s15 bwd vp u")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1001, _CUDNN_T_VOID_P, 27, ptrs), "s15 bwd vp p")
        ws_p = c_vp(ws.data_ptr())
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1003, _CUDNN_T_VOID_P, 1, ctypes.byref(ws_p)), "s15 bwd vp ws")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(vp), "s15 bwd vp fin")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendExecute(handle, plan, vp), "s15 bwd exec")
    finally:
        _CUDNN_LIB_GRAPH.cudnnBackendDestroyDescriptor(vp)
    return dq, dk, dv


@torch.library.custom_op("second_opt::s15_rotate_amax_ring_v1", mutates_args=("amax_ring",))
def _s15_rotate_amax_ring_v1(amax_ring: torch.Tensor) -> None:
    if _HAS_TRITON and amax_ring.is_cuda:
        _s15_fast_triton_launch(
            _s15_rotate_amax_ring_kernel,
            ("s15_rot", amax_ring.device.index),
            (1,),
            (amax_ring,),
            {"NUM_SITES": S15_RING_NUM_SITES, "num_warps": 1},
            amax_ring.device,
        )
        return
    nxt = amax_ring[:, 5].clone()
    has_n = (nxt > 0) & (nxt < 0x7f800000)
    h0, h1, h2, h3 = amax_ring[:, 0].clone(), amax_ring[:, 1].clone(), amax_ring[:, 2].clone(), amax_ring[:, 3].clone()
    nh0 = torch.where(has_n, nxt, h0)
    nh1 = torch.where(has_n, h0, h1)
    nh2 = torch.where(has_n, h1, h2)
    nh3 = torch.where(has_n, h2, h3)
    amax_ring[:, 0] = nh0
    amax_ring[:, 1] = nh1
    amax_ring[:, 2] = nh2
    amax_ring[:, 3] = nh3
    amax_ring[:, 4] = torch.maximum(torch.maximum(nh0, nh1), torch.maximum(nh2, nh3))
    amax_ring[:, 5] = 0


@_s15_rotate_amax_ring_v1.register_fake
def _(amax_ring: torch.Tensor) -> None:
    return None


@torch.library.custom_op("second_opt::s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1", mutates_args=("amax_ring",))
def _s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    amax_ring: torch.Tensor,
    eps: float,
    sm_scale: float,
    n_prefix: int,
    hr_q: float,
    hr_k: float,
    hr_v: float,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    has_v0: bool,
    has_v_lam: bool,
    out_bhld: bool,
    return_kv: bool,
    delayed: bool,
    need_bwd: bool,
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
    """Fused `Q/K-Norm + 2D/3D-RoPE (2D or per-batch 3D) + v0_resid -> Direct FP8 E4M3 -> cuDNN FP8 SDPA`."""
    _validate_fp8_sdpa_qkv(q, k, v, layout="blhd", v0=v0 if has_v0 else None)
    out_dtype = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    qc = q if (q.dtype == out_dtype and q.is_contiguous()) else q.to(dtype=out_dtype).contiguous()
    kc = k if (k.dtype == out_dtype and k.is_contiguous()) else k.to(dtype=out_dtype).contiguous()
    vc = v if (v.dtype == out_dtype and v.is_contiguous()) else v.to(dtype=out_dtype).contiguous()
    B, L_q, H, D = qc.shape
    _, L_kv, H_kv, _ = kc.shape
    half_d = D // 2
    dev = qc.device

    if B == 0 or L_q == 0 or L_kv == 0:
        o_e = _s15_alloc_bf_sdpa_tensor(B, H, L_q, D, dev, out_dtype, out_bhld)
        st_e = torch.empty((B, H, L_q, 1), device=dev, dtype=torch.float32)
        if o_e.numel() > 0:
            o_e.zero_()
            st_e.zero_()
        q8_e = _s15_alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        k8_e = _s15_alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        v8_e = _s15_alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        sc_e = torch.ones((4,), device=dev, dtype=torch.float32) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float32)
        rq_e = torch.empty((B * L_q, H), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        rk_e = torch.empty((B * L_kv, H), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        kr_e = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dtype) if return_kv else torch.empty((0,), device=dev, dtype=out_dtype)
        vr_e = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dtype) if return_kv else torch.empty((0,), device=dev, dtype=out_dtype)
        return o_e, st_e, q8_e, k8_e, v8_e, sc_e, rq_e, rk_e, kr_e, vr_e

    v0c = (v0 if (v0.dtype == out_dtype and v0.is_contiguous()) else v0.to(dtype=out_dtype).contiguous()) if has_v0 else vc
    qwc = (q_norm_w if q_norm_w.is_contiguous() else q_norm_w.contiguous()) if use_q_norm else qc
    kwc = (k_norm_w if k_norm_w.is_contiguous() else k_norm_w.contiguous()) if use_k_norm else kc
    vlc = (v_logit if (v_logit.dtype == torch.float32 and v_logit.is_contiguous()) else v_logit.float().contiguous()) if (has_v0 and has_v_lam) else qc
    cq = (cos_q if (cos_q.dtype == torch.float32 and cos_q.is_contiguous()) else cos_q.float().contiguous()) if use_rope else qc
    sq = (sin_q if (sin_q.dtype == torch.float32 and sin_q.is_contiguous()) else sin_q.float().contiguous()) if use_rope else qc
    ck = (cos_k if (cos_k.dtype == torch.float32 and cos_k.is_contiguous()) else cos_k.float().contiguous()) if use_rope else kc
    sk = (sin_k if (sin_k.dtype == torch.float32 and sin_k.is_contiguous()) else sin_k.float().contiguous()) if use_rope else kc
    batched_k_rope = bool(use_rope and ck.ndim == 3)

    rstd_q = torch.empty((B * L_q, H), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    rstd_k = torch.empty((B * L_kv, H), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)

    # Dynamic ring seeding / checkpoint-recompute state checked inside opaque custom_op (0 Dynamo recompiles!)
    has_ring = bool(delayed and need_bwd and amax_ring.numel() >= S15_RING_NUM_SITES * S15_RING_SLOTS)
    recomp = _is_checkpoint_recomputing()
    qkv_mask = (1 << S15_SITE_Q) | (1 << S15_SITE_K) | (1 << S15_SITE_V)
    qkv_seeded = bool(has_ring and _is_s15_ring_seeded(amax_ring, qkv_mask))
    rotate_ring = bool(has_ring and qkv_seeded and (not recomp))
    use_delayed_fast = bool(has_ring and qkv_seeded)
    seed_ring_from_exact = bool(has_ring and (not qkv_seeded) and (not recomp))
    update_next = bool(use_delayed_fast and (not recomp))

    if _HAS_TRITON and qc.is_cuda and is_cudnn_fp8_sdpa_available(dev):
        if rotate_ring:
            _s15_fast_triton_launch(
                _s15_rotate_amax_ring_kernel,
                ("s15_rot", dev.index),
                (1,),
                (amax_ring,),
                {"NUM_SITES": S15_RING_NUM_SITES, "num_warps": 1},
                dev,
            )

        h_chunk = 4 if (H % 4 == 0) else (2 if (H % 2 == 0) else 1)
        h_groups = H // h_chunk
        block_l = 32
        block_hd = 64
        n_tiles_q = _ceil_div(L_q, block_l)
        n_tiles_kv = _ceil_div(L_kv, block_l)
        n_bhc = B * h_groups
        grid = (n_tiles_q + n_tiles_kv, n_bhc)

        if use_delayed_fast:
            q_fp8 = _s15_alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld)
            k_fp8 = _s15_alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld)
            v_fp8 = _s15_alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld)
            qkv_scales = torch.empty((4,), device=dev, dtype=torch.float32)
            store_k_bf = bool(return_kv)
            store_v_bf = bool(return_kv and has_v0)
            k_ret = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dtype) if store_k_bf else torch.empty((0,), device=dev, dtype=out_dtype)
            v_ret = (
                torch.empty((B, L_kv, H, D), device=dev, dtype=out_dtype)
                if store_v_bf
                else (vc.clone() if return_kv else torch.empty((0,), device=dev, dtype=out_dtype))
            )
            q_fp8_base = q_fp8 if out_bhld else q_fp8.transpose(1, 2)
            k_fp8_base = k_fp8 if out_bhld else k_fp8.transpose(1, 2)
            v_fp8_base = v_fp8 if out_bhld else v_fp8.transpose(1, 2)

            ck_key = (
                "s15_fwd_del", dev.index, qc.dtype, qwc.dtype, kwc.dtype,
                H, h_chunk, half_d, float(eps), bool(use_q_norm), bool(use_k_norm), bool(use_rope),
                batched_k_rope, bool(has_v0), bool(has_v_lam), bool(out_bhld), store_k_bf, store_v_bf, bool(update_next),
                _s15_int_spec_tag(L_q), _s15_int_spec_tag(L_kv), _s15_int_spec_tag(int(n_prefix)),
                _s15_int_spec_tag(n_tiles_q),
            )
            r_args = (
                qc, kc, vc, v0c, qwc, kwc, vlc,
                cq, sq, ck, sk, amax_ring,
                q_fp8_base, k_fp8_base, v_fp8_base, qkv_scales,
                rstd_q, rstd_k, k_ret, v_ret,
                int(L_q), int(L_kv), int(n_prefix), int(n_tiles_q),
                float(hr_q), float(hr_k), float(hr_v),
            )
            c_kw = {
                "H": H, "H_CHUNK": h_chunk, "HALF_D": half_d, "eps": float(eps),
                "USE_Q_NORM": bool(use_q_norm), "USE_K_NORM": bool(use_k_norm), "USE_ROPE": bool(use_rope),
                "BATCHED_K_ROPE": batched_k_rope,
                "HAS_V0": bool(has_v0), "HAS_V_LAM": bool(has_v_lam), "OUT_BHLD": bool(out_bhld),
                "STORE_K_BF16": store_k_bf, "STORE_V_BF16": store_v_bf, "UPDATE_NEXT": bool(update_next),
                "BLOCK_L": block_l, "BLOCK_HD": block_hd, "num_warps": 4, "num_stages": 2,
            }
            _s15_fast_triton_launch(_s15_fa3d_qkv_prep_fp8_delayed_kernel, ck_key, grid, r_args, c_kw, dev)
        else:
            q_bf = _s15_alloc_bf_sdpa_tensor(B, H, L_q, D, dev, out_dtype, out_bhld)
            k_bf = _s15_alloc_bf_sdpa_tensor(B, H, L_kv, D, dev, out_dtype, out_bhld)
            v_bf = _s15_alloc_bf_sdpa_tensor(B, H, L_kv, D, dev, out_dtype, out_bhld)
            q_bf_base = q_bf if out_bhld else q_bf.transpose(1, 2)
            k_bf_base = k_bf if out_bhld else k_bf.transpose(1, 2)
            v_bf_base = v_bf if out_bhld else v_bf.transpose(1, 2)
            amax_i32 = torch.zeros((3,), device=dev, dtype=torch.int32)

            _s15_fa3d_qkv_prep_bf16_and_amax_kernel[grid](
                qc, kc, vc, v0c, qwc, kwc, vlc,
                cq, sq, ck, sk,
                q_bf_base, k_bf_base, v_bf_base, rstd_q, rstd_k, amax_i32,
                int(L_q), int(L_kv), int(n_prefix), int(n_tiles_q),
                H=H, H_CHUNK=h_chunk, HALF_D=half_d, eps=float(eps),
                USE_Q_NORM=bool(use_q_norm), USE_K_NORM=bool(use_k_norm), USE_ROPE=bool(use_rope),
                BATCHED_K_ROPE=batched_k_rope,
                HAS_V0=bool(has_v0), HAS_V_LAM=bool(has_v_lam), OUT_BHLD=bool(out_bhld),
                BLOCK_L=block_l, BLOCK_HD=block_hd, num_warps=4, num_stages=2,
            )
            q_src, q_dst, q_fp8 = _fp8_sdpa_flat_and_out(q_bf)
            k_src, k_dst, k_fp8 = _fp8_sdpa_flat_and_out(k_bf)
            v_src, v_dst, v_fp8 = _fp8_sdpa_flat_and_out(v_bf)
            qkv_scales = torch.empty((4,), device=dev, dtype=torch.float32)
            N_q, N_kv = int(q_src.numel()), int(k_src.numel())
            n_b = min(triton.cdiv(max(N_q, N_kv), 8192), 256)
            _fp8_sdpa_qkv_scale_cast_kernel[(n_b, 3)](
                q_src, k_src, v_src, amax_i32, q_dst, k_dst, v_dst, qkv_scales, N_q, N_kv, BLOCK=8192, num_warps=8
            )
            if seed_ring_from_exact:
                _s15_seed_ring_from_qkv_scales_kernel[(1,)](qkv_scales, amax_ring, num_warps=1)
                _mark_s15_ring_seeded(amax_ring, qkv_mask)

            if return_kv:
                k_ret = k_bf.transpose(1, 2).contiguous() if out_bhld else k_bf.transpose(1, 2)
                v_ret = v_bf.transpose(1, 2).contiguous() if out_bhld else v_bf.transpose(1, 2)
            else:
                k_ret = torch.empty((0,), device=dev, dtype=out_dtype)
                v_ret = torch.empty((0,), device=dev, dtype=out_dtype)
            del q_bf, k_bf, v_bf, amax_i32

        o, stats = _s15_cudnn_fp8_exec_fwd(q_fp8, k_fp8, v_fp8, qkv_scales, float(sm_scale), out_dtype)
        if not need_bwd:
            return (
                o, stats,
                torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                torch.empty((0,), device=dev, dtype=torch.float32),
                rstd_q, rstd_k, k_ret, v_ret,
            )
        return o, stats, q_fp8, k_fp8, v_fp8, qkv_scales, rstd_q, rstd_k, k_ret, v_ret

    # Pure PyTorch fallback (CPU / non-Blackwell tests)
    if rotate_ring:
        _s15_rotate_amax_ring_v1(amax_ring)
    qf = qc.float()
    if use_q_norm:
        rstd_q = torch.rsqrt(qf.square().mean(dim=-1) + float(eps)).reshape(B * L_q, H)
        qf = qf * rstd_q.view(B, L_q, H, 1) * q_norm_w.float().view(1, 1, 1, D)
    kf = kc.float()
    if use_k_norm:
        rstd_k = torch.rsqrt(kf.square().mean(dim=-1) + float(eps)).reshape(B * L_kv, H)
        kf = kf * rstd_k.view(B, L_kv, H, 1) * k_norm_w.float().view(1, 1, 1, D)
    if use_rope:
        def _rot_pt(t: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            pre = t[:, :n_prefix] if n_prefix > 0 else None
            p = t[:, n_prefix:] if n_prefix > 0 else t
            p1, p2 = p[..., :half_d], p[..., half_d:]
            c4 = c.view(B, p.shape[1], 1, half_d) if c.ndim == 3 else c.view(1, p.shape[1], 1, half_d)
            s4 = s.view(B, p.shape[1], 1, half_d) if s.ndim == 3 else s.view(1, p.shape[1], 1, half_d)
            pr = torch.cat([p1 * c4 - p2 * s4, p1 * s4 + p2 * c4], dim=-1)
            return torch.cat([pre, pr], dim=1) if pre is not None else pr
        qf = _rot_pt(qf, cq, sq)
        kf = _rot_pt(kf, ck, sk)
    vf = vc.float()
    if has_v0:
        lam = torch.sigmoid(vlc).view(1, 1, H, 1) if has_v_lam else 0.5
        vf = (1.0 - lam) * vf + lam * v0c.float()
    if seed_ring_from_exact:
        for site, tens in ((0, qf), (1, kf), (2, vf)):
            am = tens.abs().amax().clamp_min(1e-12).to(torch.float32).view(torch.int32)
            amax_ring[site, :5] = am
            amax_ring[site, 5] = 0
        _mark_s15_ring_seeded(amax_ring, qkv_mask)
    q_sd = qf.to(dtype=out_dtype).transpose(1, 2)
    k_sd = kf.to(dtype=out_dtype).transpose(1, 2)
    v_sd = vf.to(dtype=out_dtype).transpose(1, 2)
    if out_bhld:
        q_sd, k_sd, v_sd = q_sd.contiguous(), k_sd.contiguous(), v_sd.contiguous()
    o = F.scaled_dot_product_attention(q_sd, k_sd, v_sd, scale=float(sm_scale))
    if not out_bhld:
        o = o.transpose(1, 2).contiguous().transpose(1, 2)
    stats = torch.zeros((B, H, L_q, 1), device=dev, dtype=torch.float32)
    k_ret = kf.to(dtype=out_dtype).contiguous() if return_kv else torch.empty((0,), device=dev, dtype=out_dtype)
    v_ret = vf.to(dtype=out_dtype).contiguous() if return_kv else torch.empty((0,), device=dev, dtype=out_dtype)
    if not need_bwd:
        return (
            o, stats,
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float32),
            rstd_q, rstd_k, k_ret, v_ret,
        )
    q8 = _s15_alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld)
    k8 = _s15_alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld)
    v8 = _s15_alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld)
    qsc = torch.ones((4,), device=dev, dtype=torch.float32)
    return o, stats, q8, k8, v8, qsc, rstd_q, rstd_k, k_ret, v_ret


@_s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1.register_fake
def _(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    amax_ring: torch.Tensor,
    eps: float, sm_scale: float, n_prefix: int, hr_q: float, hr_k: float, hr_v: float,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    out_bhld: bool, return_kv: bool, delayed: bool, need_bwd: bool,
):
    B, L_q, H, D = q.shape
    L_kv = k.shape[1]
    dev = q.device
    out_dt = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    o = _s15_alloc_bf_sdpa_tensor(B, H, L_q, D, dev, out_dt, out_bhld)
    stats = torch.empty((B, H, L_q, 1), device=dev, dtype=torch.float32)
    rstd_q = torch.empty((B * L_q, H), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    rstd_k = torch.empty((B * L_kv, H), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    k_ret = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt) if return_kv else torch.empty((0,), device=dev, dtype=out_dt)
    v_ret = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt) if return_kv else torch.empty((0,), device=dev, dtype=out_dt)
    if not need_bwd:
        return (
            o, stats,
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float32),
            rstd_q, rstd_k, k_ret, v_ret,
        )
    q_fp8 = _s15_alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld)
    k_fp8 = _s15_alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld)
    v_fp8 = _s15_alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld)
    qkv_scales = torch.empty((4,), device=dev, dtype=torch.float32)
    return o, stats, q_fp8, k_fp8, v_fp8, qkv_scales, rstd_q, rstd_k, k_ret, v_ret


def _s15_fwd_autocast_cuda(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    amax_ring: torch.Tensor,
    eps: float, sm_scale: float, n_prefix: int, hr_q: float, hr_k: float, hr_v: float,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    out_bhld: bool, return_kv: bool, delayed: bool, need_bwd: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1(
            _s15_cast_cuda_autocast_fp(q, dt),
            _s15_cast_cuda_autocast_fp(k, dt),
            _s15_cast_cuda_autocast_fp(v, dt),
            _s15_cast_cuda_autocast_fp(v0, dt) if has_v0 else v0,
            q_norm_w, k_norm_w, v_logit,
            cos_q, sin_q, cos_k, sin_k, amax_ring,
            eps, sm_scale, n_prefix, hr_q, hr_k, hr_v,
            use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
            out_bhld, return_kv, delayed, need_bwd,
        )


@torch.library.custom_op("second_opt::s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1", mutates_args=("amax_ring",))
def _s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    dk_ext: torch.Tensor,
    dv_ext: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    amax_ring: torch.Tensor,
    sm_scale: float,
    ds_scale_coef: float,
    hr_do: float,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    has_v0: bool,
    has_v_lam: bool,
    has_dk_ext: bool,
    has_dv_ext: bool,
    delayed: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 1-Pass Delayed-Amax `dO -> FP8` + `cuDNN 9.26` FP8 SDPA Bwd + Deterministic Prep Bwd."""
    out_dtype = o.dtype if o.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    B, L_q, H, D = q_in.shape
    L_kv = int(k_in.shape[1])
    half_d = D // 2
    dev = q_in.device

    if B == 0 or L_q == 0 or L_kv == 0:
        dq_in = torch.zeros((B, L_q, H, D), device=dev, dtype=out_dtype)
        dk_in = torch.zeros((B, L_kv, H, D), device=dev, dtype=out_dtype)
        dv_in = torch.zeros((B, L_kv, H, D), device=dev, dtype=out_dtype)
        dv0 = torch.zeros((B, L_kv, H, D), device=dev, dtype=out_dtype) if has_v0 else torch.empty((0,), device=dev, dtype=out_dtype)
        dqw = torch.zeros((D,), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dkw = torch.zeros((D,), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dv_lam = torch.zeros((H,), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32)
        return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam

    q_is_blhd = (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous()
    o_c = o.to(dtype=out_dtype) if o.dtype != out_dtype else o
    if o_c.stride() != q_fp8.stride():
        o_c = o_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else o_c.contiguous()
    do_c = do.to(dtype=out_dtype) if do.dtype != out_dtype else do

    qkv_sc = qkv_scales.contiguous()
    stats_c = stats.contiguous()
    sm_ds_coef = float(sm_scale) * float(ds_scale_coef)

    has_ring = bool(delayed and amax_ring.numel() >= S15_RING_NUM_SITES * S15_RING_SLOTS)
    do_mask = 1 << S15_SITE_DO
    do_seeded = bool(has_ring and _is_s15_ring_seeded(amax_ring, do_mask))
    use_delayed_do = bool(has_ring and do_seeded)
    seed_do_ring = bool(has_ring and (not do_seeded))
    update_next_do = bool(use_delayed_do)
    # `#994` Gap A: delayed amax(dS) floor (history filled by cuDNN uid 40; first delayed step falls back to heuristic)
    use_ds_hist = bool(has_ring and _S15_DS_DELAYED_SCALE and q_in.is_cuda)
    ds_ring = _s15_get_ds_ring(amax_ring) if use_ds_hist else amax_ring
    ds_mult = float(S15_DS_HIST_HEADROOM)
    has_ds_hist = bool(use_ds_hist and use_delayed_do)

    if _HAS_TRITON and q_in.is_cuda and is_cudnn_fp8_sdpa_available(dev):
        if has_ds_hist:
            # Push last step's cuDNN amax(dS) (slot 5) into the 4-step history and refresh cur_max (slot 4)
            _s15_fast_triton_launch(
                _s15_rotate_amax_ring_kernel,
                ("s15_rot_ds", dev.index),
                (1,),
                (ds_ring,),
                {"NUM_SITES": 1, "num_warps": 1},
                dev,
            )
        if use_delayed_do:
            do_fp8 = _s15_alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld=(not q_is_blhd))
            bwd_scales = torch.empty((3,), device=dev, dtype=torch.float32)
            if do_c.stride() == q_fp8.stride():
                do_src = (do_c.transpose(1, 2) if q_is_blhd else do_c).reshape(-1)
                do_dst = (do_fp8.transpose(1, 2) if q_is_blhd else do_fp8).reshape(-1)
                N_do = int(do_src.numel())
                BLOCK_DO = 8192
                n_b_do = min(triton.cdiv(N_do, BLOCK_DO), 320)
                ck_do = ("s15_do_del", dev.index, do_src.dtype, bool(update_next_do), _s15_int_spec_tag(N_do), has_ds_hist)
                _s15_fast_triton_launch(
                    _s15_fp8_do_delayed_quant_kernel,
                    ck_do,
                    (n_b_do,),
                    (do_src, amax_ring, qkv_sc, do_dst, bwd_scales, N_do, float(hr_do), sm_ds_coef, ds_ring, ds_mult),
                    {"UPDATE_NEXT": bool(update_next_do), "BLOCK": BLOCK_DO, "HAS_DS_HIST": has_ds_hist, "num_warps": 8},
                    dev,
                )
            elif do_c.stride(-1) == 1 and D in (64, 128, 256):
                # S15b: Persistent strided 1-pass quant reading BLHD/BHLD `dO` directly into `do_fp8` (ZERO .contiguous()!)
                src_sb, src_sh, src_sl, _ = do_c.stride()
                dst_sb, dst_sh, dst_sl, _ = do_fp8.stride()
                BLOCK_L = 32
                n_tiles_l = triton.cdiv(L_q, BLOCK_L)
                n_progs_do = min(B * H * n_tiles_l, 512)
                ck_dos = (
                    "s15_do_strided",
                    dev.index,
                    do_c.dtype,
                    D,
                    bool(update_next_do),
                    _s15_int_spec_tag(src_sb),
                    _s15_int_spec_tag(src_sh),
                    _s15_int_spec_tag(src_sl),
                    _s15_int_spec_tag(dst_sb),
                    _s15_int_spec_tag(dst_sh),
                    _s15_int_spec_tag(dst_sl),
                    _s15_int_spec_tag(B),
                    _s15_int_spec_tag(H),
                    _s15_int_spec_tag(L_q),
                    _s15_int_spec_tag(n_tiles_l),
                    has_ds_hist,
                )
                _s15_fast_triton_launch(
                    _s15_fp8_do_delayed_quant_strided_kernel,
                    ck_dos,
                    (n_progs_do,),
                    (
                        do_c, amax_ring, qkv_sc, do_fp8, bwd_scales,
                        src_sb, src_sh, src_sl, dst_sb, dst_sh, dst_sl,
                        B, H, L_q, n_tiles_l, float(hr_do), sm_ds_coef, ds_ring, ds_mult,
                    ),
                    {"D": D, "BLOCK_L": BLOCK_L, "UPDATE_NEXT": bool(update_next_do), "HAS_DS_HIST": has_ds_hist, "num_warps": 4},
                    dev,
                )
            else:
                do_m = do_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else do_c.contiguous()
                do_src = (do_m.transpose(1, 2) if q_is_blhd else do_m).reshape(-1)
                do_dst = (do_fp8.transpose(1, 2) if q_is_blhd else do_fp8).reshape(-1)
                N_do = int(do_src.numel())
                BLOCK_DO = 8192
                n_b_do = min(triton.cdiv(N_do, BLOCK_DO), 320)
                ck_do = ("s15_do_del", dev.index, do_src.dtype, bool(update_next_do), _s15_int_spec_tag(N_do), has_ds_hist)
                _s15_fast_triton_launch(
                    _s15_fp8_do_delayed_quant_kernel,
                    ck_do,
                    (n_b_do,),
                    (do_src, amax_ring, qkv_sc, do_dst, bwd_scales, N_do, float(hr_do), sm_ds_coef, ds_ring, ds_mult),
                    {"UPDATE_NEXT": bool(update_next_do), "BLOCK": BLOCK_DO, "HAS_DS_HIST": has_ds_hist, "num_warps": 8},
                    dev,
                )
        else:
            if do_c.stride() != q_fp8.stride():
                do_c = do_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else do_c.contiguous()
            do_fp8, bwd_scales = _quantize_do_fp8_sdpa_fused(do_c, qkv_sc.narrow(0, 3, 1), sm_ds_coef)
            if seed_do_ring:
                _s15_seed_ring_from_do_scales_kernel[(1,)](bwd_scales, amax_ring, num_warps=1)
                _mark_s15_ring_seeded(amax_ring, do_mask)

        dq_sdpa, dk_sdpa, dv_sdpa = _s15_cudnn_fp8_exec_bwd(
            q_fp8, k_fp8, v_fp8, o_c, do_fp8, stats_c, qkv_sc, bwd_scales, float(sm_scale), out_dtype,
            ds_amax_ptr=(ds_ring.data_ptr() + 5 * 4) if use_ds_hist else 0,
        )
        del do_fp8, bwd_scales

        dq_blhd = dq_sdpa.transpose(1, 2)
        dk_blhd = dk_sdpa.transpose(1, 2)
        dv_blhd = dv_sdpa.transpose(1, 2)
        if has_dk_ext:
            dk_blhd.add_(dk_ext.to(dtype=out_dtype) if dk_ext.dtype != out_dtype else dk_ext)
        if has_dv_ext:
            dv_blhd.add_(dv_ext.to(dtype=out_dtype) if dv_ext.dtype != out_dtype else dv_ext)

        qc = q_in if (q_in.dtype == out_dtype and q_in.is_contiguous()) else q_in.to(dtype=out_dtype).contiguous()
        kc = k_in if (k_in.dtype == out_dtype and k_in.is_contiguous()) else k_in.to(dtype=out_dtype).contiguous()
        vc = (v_in if (v_in.dtype == out_dtype and v_in.is_contiguous()) else v_in.to(dtype=out_dtype).contiguous()) if has_v0 else kc
        v0c = (v0 if (v0.dtype == out_dtype and v0.is_contiguous()) else v0.to(dtype=out_dtype).contiguous()) if has_v0 else kc
        qwc = (q_norm_w if q_norm_w.is_contiguous() else q_norm_w.contiguous()) if use_q_norm else qc
        kwc = (k_norm_w if k_norm_w.is_contiguous() else k_norm_w.contiguous()) if use_k_norm else kc
        vlc = (v_logit if (v_logit.dtype == torch.float32 and v_logit.is_contiguous()) else v_logit.float().contiguous()) if (has_v0 and has_v_lam) else qc
        rq = (rstd_q if (rstd_q.dtype == torch.float32 and rstd_q.is_contiguous()) else rstd_q.float().contiguous()) if use_q_norm else qc
        rk = (rstd_k if (rstd_k.dtype == torch.float32 and rstd_k.is_contiguous()) else rstd_k.float().contiguous()) if use_k_norm else kc
        cq = (cos_q if (cos_q.dtype == torch.float32 and cos_q.is_contiguous()) else cos_q.float().contiguous()) if use_rope else qc
        sq = (sin_q if (sin_q.dtype == torch.float32 and sin_q.is_contiguous()) else sin_q.float().contiguous()) if use_rope else qc
        ck = (cos_k if (cos_k.dtype == torch.float32 and cos_k.is_contiguous()) else cos_k.float().contiguous()) if use_rope else kc
        sk = (sin_k if (sin_k.dtype == torch.float32 and sin_k.is_contiguous()) else sin_k.float().contiguous()) if use_rope else kc
        batched_k_rope = bool(use_rope and ck.ndim == 3)
        dqo = dq_blhd if dq_blhd.stride(-1) == 1 else dq_blhd.contiguous()
        dko = dk_blhd if dk_blhd.stride(-1) == 1 else dk_blhd.contiguous()
        dvo = dv_blhd if dv_blhd.stride(-1) == 1 else dv_blhd.contiguous()

        dq_in = dqo if dqo.is_contiguous() else torch.empty_like(qc)
        dk_in = dko if dko.is_contiguous() else torch.empty_like(kc)
        skip_v = not bool(has_v0)
        if skip_v:
            dv_in = dvo if dvo.is_contiguous() else dvo.contiguous()
            dv0 = torch.empty((0,), device=dev, dtype=out_dtype)
        else:
            dv_in = dvo if dvo.is_contiguous() else torch.empty_like(vc)
            dv0 = torch.empty_like(v0c)

        h_chunk = 4 if (H % 4 == 0) else (2 if (H % 2 == 0) else 1)
        h_groups = H // h_chunk
        n_bhc = B * h_groups
        block_l = 32
        block_hd = 64
        n_tiles_q = _ceil_div(L_q, block_l)
        n_tiles_kv = _ceil_div(L_kv, block_l)
        n_ctas_q = min(n_tiles_q, max(1, _ceil_div(1024, n_bhc)))
        n_ctas_kv = min(n_tiles_kv, max(1, _ceil_div(512, n_bhc)))

        n_rows_q = n_bhc * n_ctas_q
        n_rows_k = n_bhc * n_ctas_kv
        n_rows_v = B * n_ctas_kv
        dqw_part = torch.empty((n_rows_q, D), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dkw_part = torch.empty((n_rows_k, D), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dvlam_part = torch.empty((n_rows_v, H), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32)

        ck_bwd = (
            "s15_bwd_prep_p", dev.index, qc.dtype, qwc.dtype, kwc.dtype,
            H, h_chunk, half_d, bool(use_q_norm), bool(use_k_norm), bool(use_rope),
            batched_k_rope, bool(has_v0), bool(has_v_lam), bool(skip_v),
            _s15_int_spec_tag(dqo.stride(0)), _s15_int_spec_tag(dqo.stride(1)), _s15_int_spec_tag(dqo.stride(2)),
            _s15_int_spec_tag(dko.stride(0)), _s15_int_spec_tag(dko.stride(1)), _s15_int_spec_tag(dko.stride(2)),
            _s15_int_spec_tag(dvo.stride(0)), _s15_int_spec_tag(dvo.stride(1)), _s15_int_spec_tag(dvo.stride(2)),
            _s15_int_spec_tag(L_q), _s15_int_spec_tag(L_kv), _s15_int_spec_tag(int(n_prefix)),
            _s15_int_spec_tag(n_tiles_q), _s15_int_spec_tag(n_tiles_kv),
            _s15_int_spec_tag(n_ctas_q), _s15_int_spec_tag(n_ctas_kv),
        )
        r_args_b = (
            qc, kc, vc, v0c, qwc, kwc, vlc, rq, rk,
            cq, sq, ck, sk,
            dqo, dko, dvo,
            dq_in, dk_in, dv_in, dv0,
            dqw_part, dkw_part, dvlam_part,
            dqo.stride(0), dqo.stride(1), dqo.stride(2),
            dko.stride(0), dko.stride(1), dko.stride(2),
            dvo.stride(0), dvo.stride(1), dvo.stride(2),
            int(L_q), int(L_kv), int(n_prefix),
            int(n_tiles_q), int(n_tiles_kv), int(n_ctas_q), int(n_ctas_kv),
        )
        c_kw_b = {
            "H": H, "H_CHUNK": h_chunk, "HALF_D": half_d,
            "USE_Q_NORM": bool(use_q_norm), "USE_K_NORM": bool(use_k_norm), "USE_ROPE": bool(use_rope),
            "BATCHED_K_ROPE": batched_k_rope,
            "HAS_V0": bool(has_v0), "HAS_V_LAM": bool(has_v_lam), "SKIP_V": bool(skip_v),
            "BLOCK_L": block_l, "BLOCK_HD": block_hd, "num_warps": 4, "num_stages": 2,
        }
        _s15_fast_triton_launch(
            _s15_fa3d_qkv_prep_bwd_kernel, ck_bwd, (n_ctas_q + n_ctas_kv, n_bhc), r_args_b, c_kw_b, dev
        )

        dqw = torch.empty((D,), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dkw = torch.empty((D,), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dv_lam = torch.empty((H,), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32)
        if use_q_norm or use_k_norm or (has_v0 and has_v_lam):
            block_h = max(16, 1 << (H - 1).bit_length())
            block_r = 32
            ck_red = (
                "s15_red_bwd2", dev.index, D, H, block_h, block_r,
                bool(use_q_norm), bool(use_k_norm), bool(has_v0 and has_v_lam),
                _s15_int_spec_tag(n_rows_q), _s15_int_spec_tag(n_rows_k), _s15_int_spec_tag(n_rows_v),
            )
            _s15_fast_triton_launch(
                _s15_reduce_bwd_parts_kernel,
                ck_red,
                (3,),
                (dqw_part, dkw_part, dvlam_part, dqw, dkw, dv_lam, int(n_rows_q), int(n_rows_k), int(n_rows_v)),
                {
                    "D": D, "H": H, "BLOCK_H": block_h, "BLOCK_R": block_r,
                    "USE_Q_NORM": bool(use_q_norm), "USE_K_NORM": bool(use_k_norm),
                    "HAS_V_LAM": bool(has_v0 and has_v_lam), "num_warps": 8,
                },
                dev,
            )
        return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam

    # Pure analytical PyTorch fallback
    def _rot_pt_b(t: torch.Tensor, c: torch.Tensor, s: torch.Tensor, inv: bool = False) -> torch.Tensor:
        pre = t[:, :n_prefix] if n_prefix > 0 else None
        p = t[:, n_prefix:] if n_prefix > 0 else t
        p1, p2 = p[..., :half_d], p[..., half_d:]
        c4 = c.float().view(B, p.shape[1], 1, half_d) if c.ndim == 3 else c.float().view(1, p.shape[1], 1, half_d)
        s4 = s.float().view(B, p.shape[1], 1, half_d) if s.ndim == 3 else s.float().view(1, p.shape[1], 1, half_d)
        if not inv:
            pr = torch.cat([p1 * c4 - p2 * s4, p1 * s4 + p2 * c4], dim=-1)
        else:
            pr = torch.cat([p1 * c4 + p2 * s4, -p1 * s4 + p2 * c4], dim=-1)
        return torch.cat([pre, pr], dim=1) if pre is not None else pr

    if seed_do_ring:
        am_do = do.float().abs().amax().clamp_min(1e-12).to(torch.float32).view(torch.int32)
        amax_ring[3, :5] = am_do
        amax_ring[3, 5] = 0
        _mark_s15_ring_seeded(amax_ring, do_mask)

    qt, kt, vt = q_in.float(), k_in.float(), v_in.float()
    xh_q = qt * rstd_q.float().view(B, L_q, H, 1) if use_q_norm else qt
    qf = xh_q * q_norm_w.float().view(1, 1, 1, D) if use_q_norm else qt
    xh_k = kt * rstd_k.float().view(B, L_kv, H, 1) if use_k_norm else kt
    kf = xh_k * k_norm_w.float().view(1, 1, 1, D) if use_k_norm else kt
    if use_rope:
        qf = _rot_pt_b(qf, cos_q, sin_q, inv=False)
        kf = _rot_pt_b(kf, cos_k, sin_k, inv=False)
    if has_v0:
        lam = torch.sigmoid(v_logit.float()).view(1, 1, H, 1) if has_v_lam else 0.5
        vf = (1.0 - lam) * vt + lam * v0.float()
    else:
        lam = 0.5
        vf = vt

    Q_b, K_b, V_b = qf.transpose(1, 2), kf.transpose(1, 2), vf.transpose(1, 2)
    S_b = torch.matmul(Q_b, K_b.transpose(-1, -2)) * float(sm_scale)
    P_b = torch.softmax(S_b, dim=-1)
    O_b = torch.matmul(P_b, V_b)
    dO_b = do.float()
    dV_b = torch.matmul(P_b.transpose(-1, -2), dO_b)
    dP_b = torch.matmul(dO_b, V_b.transpose(-1, -2))
    D_s = (dO_b * O_b).sum(dim=-1, keepdim=True)
    dS_b = P_b * (dP_b - D_s) * float(sm_scale)
    dQ_b = torch.matmul(dS_b, K_b)
    dK_b = torch.matmul(dS_b.transpose(-1, -2), Q_b)

    dq_y = dQ_b.transpose(1, 2)
    dk_y = dK_b.transpose(1, 2) + (dk_ext.float() if has_dk_ext else 0.0)
    dv_y = dV_b.transpose(1, 2) + (dv_ext.float() if has_dv_ext else 0.0)

    if use_rope:
        dq_n = _rot_pt_b(dq_y, cos_q, sin_q, inv=True)
        dk_n = _rot_pt_b(dk_y, cos_k, sin_k, inv=True)
    else:
        dq_n, dk_n = dq_y, dk_y

    if use_q_norm:
        dqw = (dq_n * xh_q).sum(dim=(0, 1, 2))
        u_q = dq_n * q_norm_w.float().view(1, 1, 1, D)
        c_q = (u_q * xh_q).mean(dim=-1, keepdim=True)
        dq_in = (rstd_q.float().view(B, L_q, H, 1) * (u_q - xh_q * c_q)).to(dtype=out_dtype)
    else:
        dqw = torch.empty((0,), device=dev, dtype=torch.float32)
        dq_in = dq_n.to(dtype=out_dtype)

    if use_k_norm:
        dkw = (dk_n * xh_k).sum(dim=(0, 1, 2))
        u_k = dk_n * k_norm_w.float().view(1, 1, 1, D)
        c_k = (u_k * xh_k).mean(dim=-1, keepdim=True)
        dk_in = (rstd_k.float().view(B, L_kv, H, 1) * (u_k - xh_k * c_k)).to(dtype=out_dtype)
    else:
        dkw = torch.empty((0,), device=dev, dtype=torch.float32)
        dk_in = dk_n.to(dtype=out_dtype)

    if has_v0:
        dv_in = ((1.0 - lam) * dv_y).to(dtype=out_dtype)
        dv0 = (lam * dv_y).to(dtype=out_dtype)
        if has_v_lam:
            lam_1d = torch.sigmoid(v_logit.float())
            dv_lam = (dv_y * (v0.float() - vt)).sum(dim=(0, 1, 3)) * lam_1d * (1.0 - lam_1d)
        else:
            dv_lam = torch.empty((0,), device=dev, dtype=torch.float32)
    else:
        dv_in = dv_y.to(dtype=out_dtype)
        dv0 = torch.empty((0,), device=dev, dtype=out_dtype)
        dv_lam = torch.empty((0,), device=dev, dtype=torch.float32)
    return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam


@_s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1.register_fake
def _(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    rstd_q: torch.Tensor, rstd_k: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    q_fp8: torch.Tensor, k_fp8: torch.Tensor, v_fp8: torch.Tensor,
    o: torch.Tensor, do: torch.Tensor, dk_ext: torch.Tensor, dv_ext: torch.Tensor,
    stats: torch.Tensor, qkv_scales: torch.Tensor, amax_ring: torch.Tensor,
    sm_scale: float, ds_scale_coef: float, hr_do: float, n_prefix: int,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    has_dk_ext: bool, has_dv_ext: bool, delayed: bool,
):
    B, L_q, H, D = q_in.shape
    L_kv = k_in.shape[1]
    dev = q_in.device
    out_dt = o.dtype if o.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    dq_in = torch.empty((B, L_q, H, D), device=dev, dtype=out_dt)
    dk_in = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt)
    dv_in = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt)
    dv0 = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt) if has_v0 else torch.empty((0,), device=dev, dtype=out_dt)
    dqw = torch.empty((D,), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    dkw = torch.empty((D,), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    dv_lam = torch.empty((H,), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32)
    return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam


def _s15_bwd_autocast_cuda(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    rstd_q: torch.Tensor, rstd_k: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    q_fp8: torch.Tensor, k_fp8: torch.Tensor, v_fp8: torch.Tensor,
    o: torch.Tensor, do: torch.Tensor, dk_ext: torch.Tensor, dv_ext: torch.Tensor,
    stats: torch.Tensor, qkv_scales: torch.Tensor, amax_ring: torch.Tensor,
    sm_scale: float, ds_scale_coef: float, hr_do: float, n_prefix: int,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    has_dk_ext: bool, has_dv_ext: bool, delayed: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1(
            _s15_cast_cuda_autocast_fp(q_in, dt),
            _s15_cast_cuda_autocast_fp(k_in, dt),
            _s15_cast_cuda_autocast_fp(v_in, dt),
            _s15_cast_cuda_autocast_fp(v0, dt) if has_v0 else v0,
            q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k,
            cos_q, sin_q, cos_k, sin_k,
            q_fp8, k_fp8, v_fp8,
            _s15_cast_cuda_autocast_fp(o, dt),
            _s15_cast_cuda_autocast_fp(do, dt),
            _s15_cast_cuda_autocast_fp(dk_ext, dt) if has_dk_ext else dk_ext,
            _s15_cast_cuda_autocast_fp(dv_ext, dt) if has_dv_ext else dv_ext,
            stats, qkv_scales, amax_ring,
            sm_scale, ds_scale_coef, hr_do, n_prefix,
            use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
            has_dk_ext, has_dv_ext, delayed,
        )


_SECOND_OPT_FA3D_AUTOCAST_LIB.impl("s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1", _s15_fwd_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_FA3D_AUTOCAST_LIB.impl("s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1", _s15_bwd_autocast_cuda, "AutocastCUDA")


class _S15FA3DFusedFP8SDPAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v0: torch.Tensor | None,
        q_norm_w: torch.Tensor | None,
        k_norm_w: torch.Tensor | None,
        v_logit: torch.Tensor | None,
        cos_q: torch.Tensor | None,
        sin_q: torch.Tensor | None,
        cos_k: torch.Tensor | None,
        sin_k: torch.Tensor | None,
        amax_ring: torch.Tensor | None,
        eps: float,
        sm_scale: float,
        ds_scale_coef: float,
        n_prefix: int,
        out_bhld: bool,
        return_kv: bool,
        use_delayed_amax: bool,
        headrooms: tuple[float, float, float, float],
        need_bwd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        dev = q.device
        empty_f = q.new_empty((0,))
        empty_f32 = torch.empty((0,), device=dev, dtype=torch.float32)
        empty_i32 = torch.empty((0,), device=dev, dtype=torch.int32)

        use_q_norm = q_norm_w is not None
        use_k_norm = k_norm_w is not None
        use_rope = (cos_q is not None) and (sin_q is not None)
        ck_eff = cos_k if cos_k is not None else cos_q
        sk_eff = sin_k if sin_k is not None else sin_q
        has_v0 = v0 is not None
        has_v_lam = has_v0 and (v_logit is not None)
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)
        ring_arg = amax_ring if (amax_ring is not None and delayed) else empty_i32

        with torch.amp.autocast("cuda", enabled=False):
            o, stats, q_fp8, k_fp8, v_fp8, qkv_scales, rstd_q, rstd_k, k_ret, v_ret = (
                _s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1(
                    q, k, v,
                    v0 if has_v0 else empty_f,
                    q_norm_w if use_q_norm else empty_f32,
                    k_norm_w if use_k_norm else empty_f32,
                    v_logit if has_v_lam else empty_f32,
                    cos_q if use_rope else empty_f32,
                    sin_q if use_rope else empty_f32,
                    ck_eff if use_rope else empty_f32,
                    sk_eff if use_rope else empty_f32,
                    ring_arg,
                    float(eps),
                    float(sm_scale),
                    int(n_prefix),
                    float(headrooms[S15_SITE_Q]),
                    float(headrooms[S15_SITE_K]),
                    float(headrooms[S15_SITE_V]),
                    use_q_norm,
                    use_k_norm,
                    use_rope,
                    has_v0,
                    has_v_lam,
                    bool(out_bhld),
                    bool(return_kv),
                    delayed,
                    bool(need_bwd),
                )
            )

        if need_bwd:
            ctx.save_for_backward(
                q, k, v,
                v0 if has_v0 else empty_f,
                q_norm_w if use_q_norm else empty_f32,
                k_norm_w if use_k_norm else empty_f32,
                v_logit if has_v_lam else empty_f32,
                rstd_q, rstd_k,
                cos_q if use_rope else empty_f32,
                sin_q if use_rope else empty_f32,
                ck_eff if use_rope else empty_f32,
                sk_eff if use_rope else empty_f32,
                q_fp8, k_fp8, v_fp8, o, stats, qkv_scales,
            )
            ctx.amax_ring = amax_ring if delayed else None
            ctx.meta = (
                float(sm_scale),
                float(ds_scale_coef),
                float(headrooms[S15_SITE_DO]),
                int(n_prefix),
                use_q_norm,
                use_k_norm,
                use_rope,
                has_v0,
                has_v_lam,
                bool(delayed),
                q.dtype,
                k.dtype,
                v.dtype,
                v0.dtype if has_v0 and v0 is not None else v.dtype,
                q_norm_w.dtype if use_q_norm and q_norm_w is not None else torch.float32,
                k_norm_w.dtype if use_k_norm and k_norm_w is not None else torch.float32,
                v_logit.dtype if has_v_lam and v_logit is not None else torch.float32,
            )
        return o, k_ret, v_ret

    @staticmethod
    def backward(
        ctx: Any,
        grad_o: torch.Tensor | None,
        grad_k_ret: torch.Tensor | None,
        grad_v_ret: torch.Tensor | None,
    ):
        if grad_o is None and grad_k_ret is None and grad_v_ret is None:
            return (None,) * 21
        if not any(ctx.needs_input_grad[i] for i in range(7)):
            return (None,) * 21

        (
            q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
            rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
            q_fp8, k_fp8, v_fp8, o, stats, qkv_scales,
        ) = ctx.saved_tensors
        (
            sm_scale, ds_scale_coef, hr_do, n_prefix,
            use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam, delayed,
            q_dt, k_dt, v_dt, v0_dt, qw_dt, kw_dt, vl_dt,
        ) = ctx.meta
        amax_ring = ctx.amax_ring

        dev = q_in.device
        empty_f = q_in.new_empty((0,))
        empty_i32 = torch.empty((0,), device=dev, dtype=torch.int32)
        do_eff = grad_o if grad_o is not None else torch.zeros_like(o)
        has_dk_ext = (grad_k_ret is not None) and (grad_k_ret.numel() > 0)
        has_dv_ext = (grad_v_ret is not None) and (grad_v_ret.numel() > 0)
        ring_arg = amax_ring if (amax_ring is not None and delayed) else empty_i32

        with torch.amp.autocast("cuda", enabled=False):
            dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam = _s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1(
                q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
                rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
                q_fp8, k_fp8, v_fp8, o, do_eff,
                grad_k_ret if has_dk_ext else empty_f,
                grad_v_ret if has_dv_ext else empty_f,
                stats, qkv_scales, ring_arg,
                sm_scale, ds_scale_coef, hr_do, n_prefix,
                use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
                has_dk_ext, has_dv_ext, delayed,
            )

        g_q = (dq_in.to(dtype=q_dt) if dq_in.dtype != q_dt else dq_in) if ctx.needs_input_grad[0] else None
        g_k = (dk_in.to(dtype=k_dt) if dk_in.dtype != k_dt else dk_in) if ctx.needs_input_grad[1] else None
        g_v = (dv_in.to(dtype=v_dt) if dv_in.dtype != v_dt else dv_in) if ctx.needs_input_grad[2] else None
        g_v0 = (dv0.to(dtype=v0_dt) if dv0.dtype != v0_dt else dv0) if (has_v0 and ctx.needs_input_grad[3]) else None
        g_qw = (dqw.to(dtype=qw_dt) if dqw.dtype != qw_dt else dqw) if (use_q_norm and ctx.needs_input_grad[4]) else None
        g_kw = (dkw.to(dtype=kw_dt) if dkw.dtype != kw_dt else dkw) if (use_k_norm and ctx.needs_input_grad[5]) else None
        g_vl = (dv_lam.to(dtype=vl_dt) if dv_lam.dtype != vl_dt else dv_lam) if (has_v_lam and ctx.needs_input_grad[6]) else None
        return (g_q, g_k, g_v, g_v0, g_qw, g_kw, g_vl) + (None,) * 14


def s15_fa3d_qkv_prep_fp8_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_norm_w: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    cos_q: torch.Tensor | None = None,
    sin_q: torch.Tensor | None = None,
    cos_k: torch.Tensor | None = None,
    sin_k: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    amax_ring: torch.Tensor | None = None,
    eps: float = 1e-6,
    sm_scale: float | None = None,
    ds_scale_coef: float = 0.25,
    n_prefix_tokens: int = 0,
    out_bhld: bool = False,
    return_kv: bool = False,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, float, float, float] = DEFAULT_S15_HEADROOMS,
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Execute fused `Q/K-Norm + 2D/3D-RoPE + v0_resid -> Direct FP8 E4M3 -> cuDNN 9.26 FP8 SDPA` (`S15`)."""
    _validate_fp8_sdpa_qkv(q, k, v, layout="blhd", v0=v0_resid)
    D = int(q.shape[-1])
    scale = (1.0 / math.sqrt(float(D))) if sm_scale is None else float(sm_scale)
    target_dtype = _resolve_cuda_compute_dtype(q)
    if target_dtype not in (torch.bfloat16, torch.float16):
        target_dtype = torch.bfloat16
    ac = q.is_cuda and torch.is_autocast_enabled("cuda")
    q_in = q.to(dtype=target_dtype) if (ac and q.dtype != target_dtype) else q
    k_in = k.to(dtype=target_dtype) if (ac and k.dtype != target_dtype) else k
    v_in = v.to(dtype=target_dtype) if (ac and v.dtype != target_dtype) else v
    v0_in = (
        (v0_resid.to(dtype=target_dtype) if (ac and v0_resid.dtype != target_dtype) else v0_resid)
        if v0_resid is not None
        else None
    )
    v_logit: torch.Tensor | None = None
    if v0_in is not None and v_resid_lambda is not None:
        H_kv = int(k_in.shape[2])
        if isinstance(v_resid_lambda, torch.Tensor):
            lf = v_resid_lambda.float()
            if lf.ndim == 0:
                v_logit = lf.expand(H_kv)
            elif lf.ndim == 1:
                if lf.shape[0] == H_kv:
                    v_logit = lf
                elif lf.shape[0] == 1:
                    v_logit = lf.expand(H_kv)
                else:
                    raise ValueError(f"v_resid_lambda 1D length {lf.shape[0]} must be 1 or H_kv={H_kv}")
            else:
                raise ValueError(f"Expected 0D or 1D v_resid_lambda, got shape {tuple(lf.shape)}")
        else:
            f_logit = float(v_resid_lambda)
            if f_logit != 0.0:
                v_logit = torch.full((H_kv,), f_logit, device=q_in.device, dtype=torch.float32)

    need_bwd = bool(
        torch.is_grad_enabled()
        and any(
            t is not None and t.requires_grad
            for t in (q_in, k_in, v_in, v0_in, q_norm_w, k_norm_w, v_logit)
        )
    )
    hr = tuple(float(h) for h in headrooms)
    if len(hr) != S15_RING_NUM_SITES:
        raise ValueError(f"Expected {S15_RING_NUM_SITES} S15 headrooms, got {len(hr)}")

    cos_k_arg = None if (cos_k is cos_q) else cos_k
    sin_k_arg = None if (sin_k is sin_q) else sin_k

    o, k_ret, v_ret = _S15FA3DFusedFP8SDPAFn.apply(
        q_in, k_in, v_in, v0_in, q_norm_w, k_norm_w, v_logit,
        cos_q, sin_q, cos_k_arg, sin_k_arg, amax_ring,
        float(eps), scale, float(ds_scale_coef), int(n_prefix_tokens),
        bool(out_bhld), bool(return_kv), bool(use_delayed_amax), hr, need_bwd,
    )
    if return_kv:
        return o, (k_ret, v_ret)
    return o


def set_s15_fp8_sdpa_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle `S15` fused QKV-prep->FP8 SDPA across all `FlashAttention3D` modules; auto-resets rings on re-enable."""
    count = 0
    en = bool(enabled)
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        if isinstance(orig, FlashAttention3D):
            was_en = bool(getattr(orig, "s15_fp8_sdpa_active", True))
            orig.s15_fp8_sdpa_active = en
            if en and (not was_en):
                ring = getattr(orig, "_s15_fp8_sdpa_amax_ring", None)
                if isinstance(ring, torch.Tensor):
                    reset_s15_amax_ring(ring)
            count += 1
    return count


def reset_s15_amax_rings(model: nn.Module) -> int:
    """Reset all `S15` `amax_ring` buffers across `model` (e.g. on resolution switch or checkpoint reload)."""
    count = 0
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        ring = getattr(orig, "_s15_fp8_sdpa_amax_ring", None)
        if isinstance(ring, torch.Tensor):
            reset_s15_amax_ring(ring)
            count += 1
    return count


def _canonical_s15_module_name(name: str) -> str:
    """Strip `_orig_mod` and leading DDP `module.` wrappers for stable fork save/restore keys."""
    parts = [p for p in name.split(".") if p and p != "_orig_mod"]
    if parts and parts[0] == "module":
        parts = parts[1:]
    return ".".join(parts)


def _infer_s15_module_device(mod: nn.Module, fallback: torch.device) -> torch.device:
    for p in mod.parameters():
        return p.device
    for b in mod.buffers():
        return b.device
    return fallback


def export_s15_state(model: nn.Module) -> dict[str, Any]:
    """Export S15 `amax_ring`, `seeded_mask`, and delayed `dS` side-table tensors as CPU copies.

    Uses pure Python builtins and CPU `int32` tensors so the payload is `torch.load(..., weights_only=True)`
    safe and leaves `model.state_dict()` keys completely unchanged.
    """
    modules_state: dict[str, dict[str, Any]] = {}
    seen: set[int] = set()
    for name, mod in model.named_modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        ring = getattr(orig, "_s15_fp8_sdpa_amax_ring", None)
        if not isinstance(ring, torch.Tensor):
            continue
        key = _s15_ring_key(ring)
        ds = _S15_DS_RINGS.get(key)
        canon = _canonical_s15_module_name(name)
        modules_state[canon] = {
            "amax_ring": ring.detach().to(device="cpu", dtype=torch.int32, copy=True),
            "seeded_mask": int(_S15_RING_SEEDED_MASK.get(key, 0)),
            "ds_ring": (
                ds.detach().to(device="cpu", dtype=torch.int32, copy=True)
                if isinstance(ds, torch.Tensor)
                else None
            ),
        }
    return {
        "version": 1,
        "ds_delayed_scale": bool(_S15_DS_DELAYED_SCALE),
        "modules": modules_state,
    }


def restore_s15_state(model: nn.Module, state: dict[str, Any] | None) -> int:
    """Restore S15 `amax_ring`, `seeded_mask`, and delayed `dS` side-table state onto `model`.

    Call after moving `model` to its target execution device. Lazily registers the non-persistent
    `_s15_fp8_sdpa_amax_ring` buffer on matching modules (leaving `model.state_dict()` keys unchanged)
    and copies in-place when buffers already exist. Returns the number of restored modules.
    """
    if not state or not isinstance(state, dict):
        return 0
    if "version" in state and int(state["version"]) != 1:
        raise ValueError(f"Unsupported S15 state version={state['version']!r}; expected 1")
    if "ds_delayed_scale" in state and bool(state["ds_delayed_scale"]) != bool(_S15_DS_DELAYED_SCALE):
        raise ValueError(
            f"S15 ds_delayed_scale mismatch: checkpoint has {bool(state['ds_delayed_scale'])!r} "
            f"vs current runtime {bool(_S15_DS_DELAYED_SCALE)!r}"
        )
    entries = state.get("modules")
    if not isinstance(entries, dict) or not entries:
        return 0
    restored = 0
    seen: set[int] = set()
    for name, mod in model.named_modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        canon = _canonical_s15_module_name(name)
        entry = entries.get(canon)
        if not isinstance(entry, dict):
            continue
        saved_ring = entry.get("amax_ring")
        if not isinstance(saved_ring, torch.Tensor):
            continue
        existing = getattr(orig, "_s15_fp8_sdpa_amax_ring", None)
        if isinstance(existing, torch.Tensor):
            ring = existing
        else:
            target_dev = _infer_s15_module_device(orig, saved_ring.device)
            ring = _s15_get_or_init_ring(orig, target_dev)
        if tuple(ring.shape) != tuple(saved_ring.shape):
            continue
        ring.copy_(saved_ring.to(device=ring.device, dtype=ring.dtype))
        key = _s15_ring_key(ring)
        _s15_attach_ring_finalizer(ring, key)
        _S15_RING_SEEDED_MASK[key] = int(entry.get("seeded_mask", 0))
        saved_ds = entry.get("ds_ring")
        if isinstance(saved_ds, torch.Tensor):
            ds = _s15_get_ds_ring(ring)
            if tuple(ds.shape) == tuple(saved_ds.shape):
                ds.copy_(saved_ds.to(device=ds.device, dtype=ds.dtype))
            else:
                ds.zero_()
        else:
            old_ds = _S15_DS_RINGS.get(key)
            if old_ds is not None:
                old_ds.zero_()
        restored += 1
    return restored


# ---- A3 Custom Op: Single-Kernel Channel-Last AsymKV 2x2 Pool (Exact ceil_mode=True, count_include_pad=False) ----

@torch.library.custom_op("second_opt::asym_kv_pool2x2_blc_fwd_v1", mutates_args=())
def _asym_kv_pool2x2_blc_fwd_v1(
    x_flat: torch.Tensor,
    T: int,
    H: int,
    W: int,
    n_prefix: int,
) -> torch.Tensor:
    B, L_in, C = x_flat.shape
    R = int(n_prefix)
    HW = H * W
    if R < 0 or L_in != R + T * HW:
        raise ValueError(
            f"asym_kv_pool2x2_blc_fwd_v1: L_in={L_in} does not match n_prefix={R} + T*H*W={T * HW} (T={T}, H={H}, W={W})"
        )
    H_k = (H + 1) // 2
    W_k = (W + 1) // 2
    n_copy = R + HW
    n_pool = (T - 1) * H_k * W_k
    L_out = n_copy + n_pool
    if T <= 1:
        return x_flat.contiguous()

    target_dtype = _resolve_cuda_compute_dtype(x_flat)
    xc = (x_flat.to(dtype=target_dtype) if x_flat.dtype != target_dtype else x_flat).contiguous()
    if _HAS_TRITON and xc.is_cuda and B > 0 and C > 0:
        out = torch.empty((B, L_out, C), device=xc.device, dtype=target_dtype)
        BLOCK_L = 16
        BLOCK_C = 128 if C >= 128 else max(16, triton.next_power_of_2(C))
        n_tiles_copy = _ceil_div(n_copy, BLOCK_L)
        n_tiles_pool = _ceil_div(n_pool, BLOCK_L)
        grid = (n_tiles_copy + n_tiles_pool, _ceil_div(C, BLOCK_C), B)
        _asym_kv_pool2x2_blc_fwd_kernel[grid](
            xc, out,
            L_in, L_out, C, n_copy, n_pool, n_tiles_copy,
            H, W, H_k, W_k,
            BLOCK_L=BLOCK_L, BLOCK_C=BLOCK_C, num_warps=4,
        )
        return out

    prefix_and_t0 = xc[:, :n_copy]
    x_rest_4d = xc[:, n_copy:].reshape(B * (T - 1), H, W, C).permute(0, 3, 1, 2).contiguous()
    pooled_4d = F.avg_pool2d(x_rest_4d, kernel_size=2, stride=2, ceil_mode=True, count_include_pad=False)
    pooled_flat = pooled_4d.permute(0, 2, 3, 1).reshape(B, n_pool, C)
    return torch.cat((prefix_and_t0, pooled_flat), dim=1).contiguous()


@_asym_kv_pool2x2_blc_fwd_v1.register_fake
def _(x_flat: torch.Tensor, T: int, H: int, W: int, n_prefix: int) -> torch.Tensor:
    B, _L_in, C = x_flat.shape
    if T <= 1:
        return torch.empty_like(x_flat)
    H_k = (H + 1) // 2
    W_k = (W + 1) // 2
    L_out = int(n_prefix) + H * W + (T - 1) * H_k * W_k
    return torch.empty((B, L_out, C), device=x_flat.device, dtype=x_flat.dtype)


@torch.library.custom_op("second_opt::asym_kv_pool2x2_blc_bwd_v1", mutates_args=())
def _asym_kv_pool2x2_blc_bwd_v1(
    dout: torch.Tensor,
    T: int,
    H: int,
    W: int,
    n_prefix: int,
) -> torch.Tensor:
    B, L_out, C = dout.shape
    R = int(n_prefix)
    HW = H * W
    H_k = (H + 1) // 2
    W_k = (W + 1) // 2
    n_copy = R + HW
    n_rest_in = (T - 1) * HW
    L_in = n_copy + n_rest_in
    expected_l_out = (R + T * HW) if T <= 1 else (n_copy + (T - 1) * H_k * W_k)
    if R < 0 or L_out != expected_l_out:
        raise ValueError(
            f"asym_kv_pool2x2_blc_bwd_v1: L_out={L_out} does not match expected {expected_l_out} "
            f"(n_prefix={R}, T={T}, H={H}, W={W})"
        )
    if T <= 1:
        return dout.contiguous()

    doc = dout.contiguous()
    if _HAS_TRITON and doc.is_cuda and B > 0 and C > 0:
        dx = torch.empty((B, L_in, C), device=doc.device, dtype=doc.dtype)
        BLOCK_L = 16
        BLOCK_C = 128 if C >= 128 else max(16, triton.next_power_of_2(C))
        n_tiles_copy = _ceil_div(n_copy, BLOCK_L)
        n_tiles_rest = _ceil_div(n_rest_in, BLOCK_L)
        grid = (n_tiles_copy + n_tiles_rest, _ceil_div(C, BLOCK_C), B)
        _asym_kv_pool2x2_blc_bwd_kernel[grid](
            doc, dx,
            L_in, L_out, C, n_copy, n_rest_in, n_tiles_copy,
            H, W, H_k, W_k,
            BLOCK_L=BLOCK_L, BLOCK_C=BLOCK_C, num_warps=4,
        )
        return dx

    dx_copy = doc[:, :n_copy]
    dpool = doc[:, n_copy:].reshape(B * (T - 1), H_k, W_k, C)
    ih = torch.arange(H, device=doc.device)
    iw = torch.arange(W, device=doc.device)
    oh = ih // 2
    ow = iw // 2
    cnt_h = torch.where((oh * 2 + 1) < H, 2.0, 1.0).to(torch.float32)
    cnt_w = torch.where((ow * 2 + 1) < W, 2.0, 1.0).to(torch.float32)
    inv_cnt = (1.0 / (cnt_h[:, None] * cnt_w[None, :])).view(1, H, W, 1)
    dx_rest = (dpool[:, oh][:, :, ow].float() * inv_cnt).to(dtype=doc.dtype).reshape(B, n_rest_in, C)
    return torch.cat((dx_copy, dx_rest), dim=1).contiguous()


@_asym_kv_pool2x2_blc_bwd_v1.register_fake
def _(dout: torch.Tensor, T: int, H: int, W: int, n_prefix: int) -> torch.Tensor:
    B, _L_out, C = dout.shape
    if T <= 1:
        return torch.empty_like(dout)
    L_in = int(n_prefix) + T * H * W
    return torch.empty((B, L_in, C), device=dout.device, dtype=dout.dtype)


def _asym_kv_pool2x2_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    _ = output
    _x, T, H, W, n_prefix = inputs
    ctx.meta = (int(T), int(H), int(W), int(n_prefix))


def _asym_kv_pool2x2_bwd_dispatch(ctx: Any, grad_out: torch.Tensor | None):
    if grad_out is None:
        return None, None, None, None, None
    T, H, W, n_prefix = ctx.meta
    return _asym_kv_pool2x2_blc_bwd_v1(grad_out, T, H, W, n_prefix), None, None, None, None


_asym_kv_pool2x2_blc_fwd_v1.register_autograd(_asym_kv_pool2x2_bwd_dispatch, setup_context=_asym_kv_pool2x2_setup_ctx)


def _asym_kv_pool2x2_fwd_autocast(x_flat: torch.Tensor, T: int, H: int, W: int, n_prefix: int) -> torch.Tensor:
    dt = torch.get_autocast_dtype("cuda")
    xc = x_flat.to(dtype=dt) if (x_flat.is_cuda and x_flat.dtype == torch.float32) else x_flat
    with torch.amp.autocast("cuda", enabled=False):
        return _asym_kv_pool2x2_blc_fwd_v1(xc, T, H, W, n_prefix)


def _asym_kv_pool2x2_bwd_autocast(dout: torch.Tensor, T: int, H: int, W: int, n_prefix: int) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _asym_kv_pool2x2_blc_bwd_v1(dout, T, H, W, n_prefix)


_SECOND_OPT_FA3D_AUTOCAST_LIB.impl("asym_kv_pool2x2_blc_fwd_v1", _asym_kv_pool2x2_fwd_autocast, "AutocastCUDA")
_SECOND_OPT_FA3D_AUTOCAST_LIB.impl("asym_kv_pool2x2_blc_bwd_v1", _asym_kv_pool2x2_bwd_autocast, "AutocastCUDA")


def triton_asym_kv_pool2x2_blc_v1(
    x_flat: torch.Tensor,
    thw: tuple[int, int, int],
    n_prefix_tokens: int = 0,
) -> torch.Tensor:
    """Single-kernel channel-last `AsymKV` 2x2 avg-pool (`[B, R + T*H*W, C]` -> `[B, R + H*W + (T-1)*Hk*Wk, C]`)."""
    T, H, W = (int(thw[0]), int(thw[1]), int(thw[2]))
    return _asym_kv_pool2x2_blc_fwd_v1(x_flat, T, H, W, int(n_prefix_tokens))


# ---- Gen 10A AsymKV-v2 Custom Op: Zero-Atomic Coalesced `v0_resid` Parent-Gather Fwd/Bwd ----

@torch.library.custom_op("second_opt::v0_asym_topk_parent_fwd_v1", mutates_args=())
def _v0_asym_topk_parent_fwd_v1(
    v0_pool: torch.Tensor,
    topk_idx: torch.Tensor,
    T: int,
    H: int,
    W: int,
    n_prefix: int,
    stride: int,
) -> torch.Tensor:
    B, L_pool, H_v, D_v = v0_pool.shape
    Tm1 = int(T) - 1
    k_eff = int(topk_idx.shape[2])
    K_tot = Tm1 * k_eff
    L_topk = L_pool + K_tot
    C = H_v * D_v
    s = max(1, int(stride))
    hp_s = (int(H) + s - 1) // s
    wp_s = (int(W) + s - 1) // s
    N_p = hp_s * wp_s
    n_copy = int(n_prefix) + int(H) * int(W)

    vc = v0_pool.contiguous()
    tc = topk_idx.to(device=vc.device, dtype=torch.long).contiguous()
    if _HAS_TRITON and vc.is_cuda and B > 0 and C > 0 and 1 <= s <= 4:
        out = torch.empty((B, L_topk, H_v, D_v), device=vc.device, dtype=vc.dtype)
        BLOCK_C = 256 if C >= 256 else max(16, triton.next_power_of_2(C))
        _v0_asym_topk_parent_fwd_kernel[(L_topk, _ceil_div(C, BLOCK_C), B)](
            vc.view(B, L_pool, C),
            tc,
            out.view(B, L_topk, C),
            L_pool, L_topk, C, n_copy, N_p, k_eff, Tm1, int(W), s,
            BLOCK_C=BLOCK_C, num_warps=4,
        )
        return out

    h_tok = tc // int(W)
    w_tok = tc % int(W)
    t_pool_base = (torch.arange(Tm1, device=vc.device, dtype=torch.long) * N_p).view(1, Tm1, 1)
    parent_idx = (n_copy + t_pool_base + (h_tok // s) * wp_s + (w_tok // s)).reshape(B, K_tot)
    v0_topk = torch.gather(vc, 1, parent_idx[:, :, None, None].expand(-1, -1, H_v, D_v))
    return torch.cat((vc, v0_topk), dim=1).contiguous()


@_v0_asym_topk_parent_fwd_v1.register_fake
def _(
    v0_pool: torch.Tensor,
    topk_idx: torch.Tensor,
    T: int,
    H: int,
    W: int,
    n_prefix: int,
    stride: int,
) -> torch.Tensor:
    B, L_pool, H_v, D_v = v0_pool.shape
    L_topk = L_pool + (int(T) - 1) * int(topk_idx.shape[2])
    return torch.empty((B, L_topk, H_v, D_v), device=v0_pool.device, dtype=v0_pool.dtype)


@torch.library.custom_op("second_opt::v0_asym_topk_parent_bwd_v1", mutates_args=())
def _v0_asym_topk_parent_bwd_v1(
    dout: torch.Tensor,
    topk_idx: torch.Tensor,
    T: int,
    H: int,
    W: int,
    n_prefix: int,
    stride: int,
) -> torch.Tensor:
    B, L_topk, H_v, D_v = dout.shape
    Tm1 = int(T) - 1
    k_eff = int(topk_idx.shape[2])
    K_tot = Tm1 * k_eff
    L_pool = L_topk - K_tot
    C = H_v * D_v
    s = max(1, int(stride))
    hp_s = (int(H) + s - 1) // s
    wp_s = (int(W) + s - 1) // s
    N_p = hp_s * wp_s
    Tm1_Np = Tm1 * N_p
    n_copy = int(n_prefix) + int(H) * int(W)

    doc = dout.contiguous()
    tc = topk_idx.to(device=doc.device, dtype=torch.long).contiguous()
    if _HAS_TRITON and doc.is_cuda and B > 0 and C > 0 and 1 <= s <= 4:
        S2 = s * s
        inv_child = torch.full((B, Tm1_Np, S2), -1, device=doc.device, dtype=torch.int32)
        B_K_tot = B * K_tot
        if B_K_tot > 0:
            _v0_asym_topk_inv_map_kernel[(_ceil_div(B_K_tot, 128),)](
                tc.view(-1),
                inv_child.view(-1),
                B_K_tot, K_tot, Tm1_Np, N_p, k_eff, int(W), s,
                S2=S2, BLOCK_K=128, num_warps=2,
            )
        dv0 = torch.empty((B, L_pool, H_v, D_v), device=doc.device, dtype=doc.dtype)
        BLOCK_C = 256 if C >= 256 else max(16, triton.next_power_of_2(C))
        _v0_asym_topk_parent_bwd_kernel[(L_pool, _ceil_div(C, BLOCK_C), B)](
            doc.view(B, L_topk, C),
            inv_child.view(-1),
            dv0.view(B, L_pool, C),
            L_pool, L_topk, C, n_copy, Tm1_Np,
            S2=S2, BLOCK_C=BLOCK_C, num_warps=4,
        )
        return dv0

    dv0 = doc[:, :L_pool].float().clone()
    h_tok = tc // int(W)
    w_tok = tc % int(W)
    t_pool_base = (torch.arange(Tm1, device=doc.device, dtype=torch.long) * N_p).view(1, Tm1, 1)
    parent_idx = (n_copy + t_pool_base + (h_tok // s) * wp_s + (w_tok // s)).reshape(B, K_tot)
    dv0.scatter_add_(1, parent_idx[:, :, None, None].expand(-1, -1, H_v, D_v), doc[:, L_pool:].float())
    return dv0.to(dtype=doc.dtype).contiguous()


@_v0_asym_topk_parent_bwd_v1.register_fake
def _(
    dout: torch.Tensor,
    topk_idx: torch.Tensor,
    T: int,
    H: int,
    W: int,
    n_prefix: int,
    stride: int,
) -> torch.Tensor:
    B, L_topk, H_v, D_v = dout.shape
    L_pool = L_topk - (int(T) - 1) * int(topk_idx.shape[2])
    return torch.empty((B, L_pool, H_v, D_v), device=dout.device, dtype=dout.dtype)


def _v0_asym_topk_parent_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    _ = output
    _v0_pool, topk_idx, T, H, W, n_prefix, stride = inputs
    ctx.save_for_backward(topk_idx)
    ctx.meta = (int(T), int(H), int(W), int(n_prefix), int(stride))


def _v0_asym_topk_parent_bwd_dispatch(ctx: Any, grad_out: torch.Tensor | None):
    if grad_out is None:
        return None, None, None, None, None, None, None
    (topk_idx,) = ctx.saved_tensors
    T, H, W, n_prefix, stride = ctx.meta
    dv0 = _v0_asym_topk_parent_bwd_v1(grad_out, topk_idx, T, H, W, n_prefix, stride)
    return dv0, None, None, None, None, None, None


_v0_asym_topk_parent_fwd_v1.register_autograd(
    _v0_asym_topk_parent_bwd_dispatch,
    setup_context=_v0_asym_topk_parent_setup_ctx,
)


def _v0_asym_topk_parent_fwd_autocast(
    v0_pool: torch.Tensor, topk_idx: torch.Tensor, T: int, H: int, W: int, n_prefix: int, stride: int
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _v0_asym_topk_parent_fwd_v1(v0_pool, topk_idx, T, H, W, n_prefix, stride)


def _v0_asym_topk_parent_bwd_autocast(
    dout: torch.Tensor, topk_idx: torch.Tensor, T: int, H: int, W: int, n_prefix: int, stride: int
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _v0_asym_topk_parent_bwd_v1(dout, topk_idx, T, H, W, n_prefix, stride)


_SECOND_OPT_FA3D_AUTOCAST_LIB.impl("v0_asym_topk_parent_fwd_v1", _v0_asym_topk_parent_fwd_autocast, "AutocastCUDA")
_SECOND_OPT_FA3D_AUTOCAST_LIB.impl("v0_asym_topk_parent_bwd_v1", _v0_asym_topk_parent_bwd_autocast, "AutocastCUDA")


class _FusedFA3DQKVPrepFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v0: torch.Tensor | None,
        q_norm_w: torch.Tensor | None,
        k_norm_w: torch.Tensor | None,
        v_logit: torch.Tensor | None,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        n_prefix: int,
        out_bhld: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        use_q_norm = q_norm_w is not None
        use_k_norm = k_norm_w is not None
        use_rope = cos is not None and sin is not None
        has_v0 = v0 is not None
        has_v_lam = has_v0 and (v_logit is not None)
        process_v = bool(has_v0 or out_bhld)

        B, L, H_Q, D = q.shape
        H_KV = k.shape[2]
        dummy_w = q.new_empty((D,), dtype=torch.float32)
        dummy_v = q.new_empty((0,), dtype=q.dtype)
        dummy_lam = q.new_empty((H_KV,), dtype=torch.float32)
        dummy_cs = q.new_empty((1, D // 2), dtype=torch.float32)

        v0_arg = v0 if has_v0 else dummy_v
        qw_arg = q_norm_w if use_q_norm else dummy_w
        kw_arg = k_norm_w if use_k_norm else dummy_w
        vlam_arg = v_logit if has_v_lam else dummy_lam
        cos_arg = cos if use_rope else dummy_cs
        sin_arg = sin if use_rope else dummy_cs

        q_out, k_out, v_out_raw, rstd_q, rstd_k = _vos_fa3d_qkv_prep_v1_fwd(
            q, k, v, v0_arg, qw_arg, kw_arg, vlam_arg, cos_arg, sin_arg,
            float(eps), int(n_prefix),
            use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, bool(out_bhld),
        )
        if process_v:
            v_out = v_out_raw
        else:
            v_out = v.to(dtype=q_out.dtype) if v.dtype != q_out.dtype else v

        ctx.save_for_backward(q, k, v, v0_arg, qw_arg, kw_arg, vlam_arg, rstd_q, rstd_k, cos_arg, sin_arg)
        ctx.meta = (int(n_prefix), use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, bool(out_bhld), q_out.dtype)
        return q_out, k_out, v_out

    @staticmethod
    def backward(
        ctx: Any,
        dq_out: torch.Tensor | None,
        dk_out: torch.Tensor | None,
        dv_out: torch.Tensor | None,
    ):
        q, k, v, v0_arg, qw_arg, kw_arg, vlam_arg, rstd_q, rstd_k, cos_arg, sin_arg = ctx.saved_tensors
        n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld, out_dtype = ctx.meta

        B, L, H_Q, D = q.shape
        H_KV = k.shape[2]
        q_sh = (B, H_Q, L, D) if out_bhld else (B, L, H_Q, D)
        kv_sh = (B, H_KV, L, D) if out_bhld else (B, L, H_KV, D)

        dqo = dq_out if dq_out is not None else torch.zeros(q_sh, device=q.device, dtype=out_dtype)
        dko = dk_out if dk_out is not None else torch.zeros(kv_sh, device=k.device, dtype=out_dtype)
        if process_v:
            dvo = dv_out if dv_out is not None else torch.zeros(kv_sh, device=v.device, dtype=out_dtype)
        else:
            dvo = dko

        dq_in, dk_in, dv_in_raw, dv0_raw, dqw_raw, dkw_raw, dvlam_raw = _vos_fa3d_qkv_prep_v1_bwd(
            q, k, v, v0_arg, qw_arg, kw_arg, vlam_arg, rstd_q, rstd_k, cos_arg, sin_arg,
            dqo, dko, dvo,
            n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
        )
        if process_v:
            dv_in = dv_in_raw
        elif dv_out is None:
            dv_in = None
        else:
            dv_in = dv_out.to(dtype=v.dtype) if dv_out.dtype != v.dtype else dv_out
        return (
            dq_in,
            dk_in,
            dv_in,
            dv0_raw if (process_v and has_v0) else None,
            dqw_raw if use_q_norm else None,
            dkw_raw if use_k_norm else None,
            dvlam_raw if (process_v and has_v0 and has_v_lam) else None,
            None,
            None,
            None,
            None,
            None,
        )


class _FusedFA3DAsymQKVPrepFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v0: torch.Tensor | None,
        q_norm_w: torch.Tensor | None,
        k_norm_w: torch.Tensor | None,
        v_logit: torch.Tensor | None,
        q_cos: torch.Tensor | None,
        q_sin: torch.Tensor | None,
        k_cos: torch.Tensor | None,
        k_sin: torch.Tensor | None,
        eps: float,
        n_prefix: int,
        out_bhld: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        use_q_norm = q_norm_w is not None
        use_k_norm = k_norm_w is not None
        use_rope = q_cos is not None and q_sin is not None and k_cos is not None and k_sin is not None
        has_v0 = v0 is not None
        has_v_lam = has_v0 and (v_logit is not None)
        process_v = bool(has_v0 or out_bhld)

        B, _L_q, _H_Q, D = q.shape
        H_KV = k.shape[2]
        dummy_w = q.new_empty((D,), dtype=torch.float32)
        dummy_v = q.new_empty((0,), dtype=q.dtype)
        dummy_lam = q.new_empty((H_KV,), dtype=torch.float32)
        dummy_cs = q.new_empty((1, D // 2), dtype=torch.float32)

        v0_arg = v0 if has_v0 else dummy_v
        qw_arg = q_norm_w if use_q_norm else dummy_w
        kw_arg = k_norm_w if use_k_norm else dummy_w
        vlam_arg = v_logit if has_v_lam else dummy_lam
        q_cos_arg = q_cos if use_rope else dummy_cs
        q_sin_arg = q_sin if use_rope else dummy_cs
        k_cos_arg = k_cos if use_rope else dummy_cs
        k_sin_arg = k_sin if use_rope else dummy_cs

        q_out, k_out, v_out_raw, rstd_q, rstd_k = _vos_fa3d_asym_qkv_prep_v1_fwd(
            q, k, v, v0_arg, qw_arg, kw_arg, vlam_arg, q_cos_arg, q_sin_arg, k_cos_arg, k_sin_arg,
            float(eps), int(n_prefix),
            use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, bool(out_bhld),
        )
        if process_v:
            v_out = v_out_raw
        else:
            v_out = v.to(dtype=q_out.dtype) if v.dtype != q_out.dtype else v

        ctx.save_for_backward(
            q, k, v, v0_arg, qw_arg, kw_arg, vlam_arg, rstd_q, rstd_k,
            q_cos_arg, q_sin_arg, k_cos_arg, k_sin_arg,
        )
        ctx.meta = (int(n_prefix), use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, bool(out_bhld), q_out.dtype)
        return q_out, k_out, v_out

    @staticmethod
    def backward(
        ctx: Any,
        dq_out: torch.Tensor | None,
        dk_out: torch.Tensor | None,
        dv_out: torch.Tensor | None,
    ):
        (
            q, k, v, v0_arg, qw_arg, kw_arg, vlam_arg, rstd_q, rstd_k,
            q_cos_arg, q_sin_arg, k_cos_arg, k_sin_arg,
        ) = ctx.saved_tensors
        n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld, out_dtype = ctx.meta

        B, L_q, H_Q, D = q.shape
        L_kv = k.shape[1]
        H_KV = k.shape[2]
        q_sh = (B, H_Q, L_q, D) if out_bhld else (B, L_q, H_Q, D)
        kv_sh = (B, H_KV, L_kv, D) if out_bhld else (B, L_kv, H_KV, D)

        dqo = dq_out if dq_out is not None else torch.zeros(q_sh, device=q.device, dtype=out_dtype)
        dko = dk_out if dk_out is not None else torch.zeros(kv_sh, device=k.device, dtype=out_dtype)
        if process_v:
            dvo = dv_out if dv_out is not None else torch.zeros(kv_sh, device=v.device, dtype=out_dtype)
        else:
            dvo = dko

        dq_in, dk_in, dv_in_raw, dv0_raw, dqw_raw, dkw_raw, dvlam_raw = _vos_fa3d_asym_qkv_prep_v1_bwd(
            q, k, v, v0_arg, qw_arg, kw_arg, vlam_arg, rstd_q, rstd_k,
            q_cos_arg, q_sin_arg, k_cos_arg, k_sin_arg,
            dqo, dko, dvo,
            n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
        )
        if process_v:
            dv_in = dv_in_raw
        elif dv_out is None:
            dv_in = None
        else:
            dv_in = dv_out.to(dtype=v.dtype) if dv_out.dtype != v.dtype else dv_out
        return (
            dq_in,
            dk_in,
            dv_in,
            dv0_raw if (process_v and has_v0) else None,
            dqw_raw if use_q_norm else None,
            dkw_raw if use_k_norm else None,
            dvlam_raw if (process_v and has_v0 and has_v_lam) else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def vos_fa3d_qkv_prep_v1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_norm_w: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    k_cos: torch.Tensor | None = None,
    k_sin: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    eps: float = 1e-6,
    n_prefix_tokens: int = 0,
    out_bhld: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm + 2D/3D-RoPE + `v0_resid` + optional `BLHD->BHLD` (dense `L_q==L_kv` & `AsymKV` `L_q!=L_kv`)."""
    H_KV = k.shape[2]
    v_logit_1d: torch.Tensor | None = None
    if v0_resid is not None and v_resid_lambda is not None:
        if isinstance(v_resid_lambda, torch.Tensor):
            lf = v_resid_lambda.float()
            if lf.ndim == 0:
                v_logit_1d = lf.expand(H_KV)
            elif lf.ndim == 1:
                if lf.shape[0] == H_KV:
                    v_logit_1d = lf
                elif lf.shape[0] == 1:
                    v_logit_1d = lf.expand(H_KV)
                else:
                    raise ValueError(f"v_resid_lambda 1D length {lf.shape[0]} must be 1 or H_KV={H_KV}")
            else:
                raise ValueError(f"Expected 0D or 1D v_resid_lambda, got shape {tuple(lf.shape)}")
        else:
            v_logit_1d = torch.full((H_KV,), float(v_resid_lambda), device=v.device, dtype=torch.float32)

    use_asym = (
        (q.shape[1] != k.shape[1])
        or (k_cos is not None and k_cos is not cos)
        or (k_sin is not None and k_sin is not sin)
    )
    if use_asym:
        eff_k_cos = cos if k_cos is None else k_cos
        eff_k_sin = sin if k_sin is None else k_sin
        return _FusedFA3DAsymQKVPrepFn.apply(
            q, k, v, v0_resid, q_norm_w, k_norm_w, v_logit_1d,
            cos, sin, eff_k_cos, eff_k_sin,
            float(eps), int(n_prefix_tokens), bool(out_bhld),
        )

    return _FusedFA3DQKVPrepFn.apply(
        q, k, v, v0_resid, q_norm_w, k_norm_w, v_logit_1d, cos, sin,
        float(eps), int(n_prefix_tokens), bool(out_bhld),
    )


class _FusedBHLDOutProjMXFP8Fn(torch.autograd.Function):
    """Fused `[B, H, L, D]` strided MXFP8 quant + `wo` projection (zero `.transpose(1,2).contiguous()` copy!)."""

    @staticmethod
    def forward(
        ctx: Any,
        attn_bhld: torch.Tensor,
        wo: torch.Tensor,
        need_dx: bool,
        need_dw: bool,
    ) -> torch.Tensor:
        B, H, L, D = attn_bhld.shape
        M = B * L
        need_bwd = bool(need_dx or need_dw)

        with torch.amp.autocast("cuda", enabled=False):
            a_row, sa_row, a_col_t, sa_col = _exec_mxfp8_quant_bhld_to_blc(attn_bhld, bool(need_dw))
            w_row, sw_row, w_col_t, sw_col = _exec_mxfp8_quant_swizzled(wo, False, True, bool(need_dx))
            y = _mxfp8_mm_v2(a_row, w_row.t(), sa_row, sw_row, torch.bfloat16)
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)
            y_blc = y.view(B, L, wo.shape[0])

        if need_bwd:
            empty = attn_bhld.new_empty((0,))
            ctx.save_for_backward(
                a_col_t if need_dw else empty,
                sa_col if need_dw else empty,
                w_col_t if need_dx else empty,
                sw_col if need_dx else empty,
            )
            ctx.meta = (B, H, L, D, attn_bhld.dtype, wo.dtype)
        return y_blc

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not (need_dx or need_dw):
            return None, None, None, None

        a_col_t, sa_col, w_col_t, sw_col = ctx.saved_tensors
        B, H, L, D, x_dtype, w_dtype = ctx.meta
        M = B * L
        dy_2d = grad_out.reshape(M, grad_out.shape[-1]).contiguous()

        dx = None
        dw = None
        with torch.amp.autocast("cuda", enabled=False):
            dy_row, sdy_row, dy_col_t, sdy_col = _exec_mxfp8_quant_swizzled(dy_2d, False, need_dx, need_dw)
            if need_dx:
                dx_2d = _mxfp8_mm_v2(dy_row, w_col_t.t(), sdy_row, sw_col, torch.bfloat16)
                if dx_2d.shape[0] != M:
                    dx_2d = dx_2d.narrow(0, 0, M)
                if dx_2d.dtype != x_dtype:
                    dx_2d = dx_2d.to(dtype=x_dtype)
                dx = dx_2d.view(B, L, H, D).transpose(1, 2)

            if need_dw:
                out_dt = torch.float32 if w_dtype == torch.float32 else torch.bfloat16
                dw = _mxfp8_mm_v2(dy_col_t, a_col_t.t(), sdy_col, sa_col, out_dt)
                if dw.dtype != w_dtype:
                    dw = dw.to(dtype=w_dtype)

        return dx, dw, None, None


def fused_bhld_out_proj_mxfp8(attn_bhld: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
    """Functional strided `[B, H, L, D]` -> MXFP8 `wo` projection returning `[B, L, d_model]`."""
    woc = wo if wo.is_contiguous() else wo.contiguous()
    grad_en = torch.is_grad_enabled()
    return _FusedBHLDOutProjMXFP8Fn.apply(
        attn_bhld,
        woc,
        bool(grad_en and attn_bhld.requires_grad),
        bool(grad_en and woc.requires_grad),
    )


# =============================================================================
# 3D Axial RoPE Helpers (Asymmetric Even Split Supporting head_dim=128)
# =============================================================================


def resolve_3d_rope_dims(
    head_dim: int,
    rope_dims: tuple[int, int, int] | None = None,
    *,
    rope_mode: str = "3d",
) -> tuple[int, int, int]:
    """Choose even `(d_T, d_H, d_W)` summing to `head_dim`.

    - ``rope_mode="3d"``: `(32, 48, 48)` for 128, `(16, 24, 24)` for 64, `(D/3, D/3, D/3)` when `D % 6 == 0`.
    - ``rope_mode="2d_spatial"``: `(0, D/2, D/2)` (e.g. `(0, 64, 64)` for 128) — exact 2D-Spatial-RoPE
      + shift-invariant Temporal-NoPE across arbitrary temporal strides/lengths!
    """
    if rope_dims is not None:
        dt, dh, dw = (int(rope_dims[0]), int(rope_dims[1]), int(rope_dims[2]))
        if dt + dh + dw != head_dim or any(d < 0 or d % 2 != 0 for d in (dt, dh, dw)) or (dh == 0 and dw == 0):
            raise ValueError(
                f"rope_dims={rope_dims} must be 3 non-negative even ints summing to head_dim={head_dim}"
            )
        return (dt, dh, dw)
    if head_dim % 2 != 0 or head_dim < 4:
        raise ValueError(f"head_dim={head_dim} must be even and >= 4 for RoPE")
    if rope_mode == "2d_spatial":
        pairs = head_dim // 2
        p_h = pairs // 2
        p_w = pairs - p_h
        return (0, 2 * p_h, 2 * p_w)
    if head_dim < 6:
        raise ValueError(f"head_dim={head_dim} must be even and >= 6 for 3D RoPE")
    if head_dim == 128:
        return (32, 48, 48)
    if head_dim == 64:
        return (16, 24, 24)
    if head_dim % 6 == 0:
        d3 = head_dim // 3
        return (d3, d3, d3)
    # General balanced even split giving equal spatial dims (d_H == d_W)
    pairs = head_dim // 2
    p_hw = pairs // 3 + (1 if pairs % 3 == 2 else 0)
    p_t = pairs - 2 * p_hw
    return (2 * p_t, 2 * p_hw, 2 * p_hw)


def build_3d_rope_cos_sin(
    grid_thw: tuple[int, int, int],
    head_dim: int,
    *,
    rope_dims: tuple[int, int, int] | None = None,
    rope_mode: str = "3d",
    rope_theta: float = 10000.0,
    temporal_theta: float | None = None,
    temporal_rope: bool = True,
    t_offset: int = 0,
    ref_hw: tuple[int, int] | None = None,
    spatial_stride: float = 1.0,
    spatial_offset: float = 0.0,
    spatial_full_hw: tuple[int, int] | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute flattened 3D/2D-Spatial RoPE tables `(cos, sin)` of shape `[T*H*W, head_dim // 2]` (FP32).

    Split-half pairing convention per axis: for each axis `a` with dimension `d_a`,
    its `d_a // 2` frequencies rotate pair `(x[i], x[i + half_dim])` identically to
    `apply_rope` / `_single_norm_rope_fwd_kernel` when concatenated as
    `[cos_T, cos_H, cos_W]` along the `head_dim // 2` axis!
    When `rope_mode="2d_spatial"` (or `temporal_rope=False` with `rope_dims=None`),
    all `head_dim` channels go to `(H, W)` (`(0, 64, 64)` at `head_dim=128`), giving
    shift-invariant Temporal-NoPE + `+33%` finer 2D spatial RoPE.
    When `ref_hw=(H_ref, W_ref)` is provided (FOV-normalized spatial RoPE for progressive
    resolution e.g. `384² -> 512²`), spatial positions use `linspace(0, ref-1, L)` so
    coordinates align across resolutions with zero OOD frequency shock (and remain
    bit-identical to `arange(L)` when `(H, W) == ref_hw`).
    When `spatial_stride > 1.0` (e.g. `AsymKV-FA3D` `2x2` pooled KV tokens), each pooled
    cell `j` uses its exact geometric center (`2j + 0.5` for even full dims, and exact
    average of valid indices `[s*j, min(s*j+s-1, full-1)]` for odd dims), seamlessly
    scaled by `(ref-1)/(full-1)` whenever `ref_hw` is active!
    """
    T, H, W = (int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2]))
    eff_mode = "2d_spatial" if (rope_mode == "2d_spatial" or (not temporal_rope and rope_dims is None)) else rope_mode
    d_t, d_h, d_w = resolve_3d_rope_dims(head_dim, rope_dims, rope_mode=eff_mode)
    t_base = float(rope_theta if temporal_theta is None else temporal_theta)
    s_base = float(rope_theta)

    def _axis_angles(
        length: int,
        dim: int,
        base: float,
        offset: int = 0,
        ref_len: int | None = None,
        stride: float = 1.0,
        pos_offset: float = 0.0,
        full_len: int | None = None,
    ) -> torch.Tensor:
        if dim == 0:
            return torch.empty((length, 0), device=device, dtype=torch.float32)
        half = dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
        if stride != 1.0 or pos_offset != 0.0 or full_len is not None:
            idx = torch.arange(0, length, device=device, dtype=torch.float32)
            if full_len is not None and stride > 1.0:
                s_f = float(stride)
                lo = idx * s_f
                hi = torch.clamp(lo + (s_f - 1.0), max=float(max(full_len - 1, 0)))
                raw_pos = 0.5 * (lo + hi)
                eff_full = int(full_len)
            else:
                raw_pos = idx * float(stride) + float(pos_offset)
                eff_full = int(full_len) if full_len is not None else int(round(length * float(stride)))
            if ref_len is not None and ref_len != eff_full:
                if eff_full <= 1:
                    pos = torch.zeros((length,), device=device, dtype=torch.float32)
                else:
                    pos = raw_pos * (float(ref_len - 1) / float(eff_full - 1))
            else:
                pos = raw_pos
        elif ref_len is not None and ref_len != length:
            if length <= 1:
                pos = torch.zeros((length,), device=device, dtype=torch.float32)
            else:
                pos = torch.linspace(0.0, float(ref_len - 1), length, device=device, dtype=torch.float32)
        else:
            pos = torch.arange(offset, offset + length, device=device, dtype=torch.float32)
        return torch.outer(pos, inv_freq)  # [length, half]

    if d_t == 0:
        ang_t = torch.empty((T, 0), device=device, dtype=torch.float32)
    elif temporal_rope and eff_mode != "2d_spatial":
        ang_t = _axis_angles(T, d_t, t_base, offset=t_offset)  # [T, d_t//2]
    else:
        ang_t = torch.zeros((T, d_t // 2), device=device, dtype=torch.float32)
    ref_h = None if ref_hw is None else int(ref_hw[0])
    ref_w = None if ref_hw is None else int(ref_hw[1])
    full_h = None if spatial_full_hw is None else int(spatial_full_hw[0])
    full_w = None if spatial_full_hw is None else int(spatial_full_hw[1])
    ang_h = _axis_angles(
        H, d_h, s_base, offset=0, ref_len=ref_h, stride=spatial_stride, pos_offset=spatial_offset, full_len=full_h
    )  # [H, d_h//2]
    ang_w = _axis_angles(
        W, d_w, s_base, offset=0, ref_len=ref_w, stride=spatial_stride, pos_offset=spatial_offset, full_len=full_w
    )  # [W, d_w//2]

    ang_3d = torch.cat(
        (
            ang_t[:, None, None, :].expand(T, H, W, d_t // 2),
            ang_h[None, :, None, :].expand(T, H, W, d_h // 2),
            ang_w[None, None, :, :].expand(T, H, W, d_w // 2),
        ),
        dim=-1,
    ).reshape(T * H * W, head_dim // 2)
    return ang_3d.cos().contiguous(), ang_3d.sin().contiguous()


def apply_3d_rope_pytorch(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply split-half 3D RoPE to `x: [B, L, H, D]` using `cos, sin: [L, D//2]` or `[B, L, D//2]`."""
    c = cos.to(dtype=x.dtype)[:, :, None, :] if cos.ndim == 3 else cos.to(dtype=x.dtype)[None, :, None, :]
    s = sin.to(dtype=x.dtype)[:, :, None, :] if sin.ndim == 3 else sin.to(dtype=x.dtype)[None, :, None, :]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


# =============================================================================
# B300 Fused Triton QK-Norm + 3D-RoPE Kernels (Self-Attention & Cross-Attention)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _single_norm_rope_fwd_kernel(
        x_in_ptr,                       # [B, L, H, D]
        w_ptr,                          # [D] (unused if not USE_NORM)
        x_out_ptr,                      # [B, L, H, D]
        rstd_ptr,                       # [B * L, H] FP32
        cos_ptr, sin_ptr,               # [L - n_prefix, HALF_D] FP32 (unused if not USE_ROPE)
        L,
        n_prefix,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        eps: tl.constexpr,
        USE_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        bl = tl.program_id(0).to(tl.int64)
        pos = bl % L

        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D
        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        mask = h_mask[:, None] & d_mask[None, :]
        row_base = bl * (H * 2 * HALF_D) + h_offs[:, None].to(tl.int64) * (2 * HALF_D)

        x1 = tl.load(x_in_ptr + row_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_in_ptr + row_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

        if USE_NORM:
            w1 = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF_D)
            rstd = tl.math.rsqrt(ms + eps)
            tl.store(rstd_ptr + bl * H + h_offs, rstd, mask=h_mask)
            u1 = x1 * rstd[:, None] * w1[None, :]
            u2 = x2 * rstd[:, None] * w2[None, :]
        else:
            u1 = x1
            u2 = x2

        if USE_ROPE:
            is_patch = pos >= n_prefix
            p_pos = tl.maximum(pos - n_prefix, 0)
            pmask = d_mask & is_patch
            cos = tl.load(cos_ptr + p_pos * HALF_D + d_offs, mask=pmask, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + p_pos * HALF_D + d_offs, mask=pmask, other=0.0).to(tl.float32)
            y1 = u1 * cos[None, :] - u2 * sin[None, :]
            y2 = u1 * sin[None, :] + u2 * cos[None, :]
        else:
            y1 = u1
            y2 = u2

        tl.store(x_out_ptr + row_base + d_offs[None, :], y1, mask=mask)
        tl.store(x_out_ptr + row_base + HALF_D + d_offs[None, :], y2, mask=mask)

    @triton.jit
    def _single_norm_rope_bwd_kernel(
        x_in_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        cos_ptr, sin_ptr,
        dx_ptr,
        dw_part_ptr,
        BL, L,
        n_prefix,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        USE_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D
        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        mask = h_mask[:, None] & d_mask[None, :]

        if USE_NORM:
            w1 = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
            dw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        start_bl = pid * ROWS_PER_PROG
        end_bl = tl.minimum(start_bl + ROWS_PER_PROG, BL)
        for bl in range(start_bl, end_bl):
            row_base = bl * (H * 2 * HALF_D) + h_offs[:, None].to(tl.int64) * (2 * HALF_D)
            dy1 = tl.load(dy_ptr + row_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            dy2 = tl.load(dy_ptr + row_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

            if USE_ROPE:
                pos = bl % L
                is_patch = pos >= n_prefix
                p_pos = tl.maximum(pos - n_prefix, 0)
                pmask = d_mask & is_patch
                cos = tl.load(cos_ptr + p_pos * HALF_D + d_offs, mask=pmask, other=1.0).to(tl.float32)
                sin = tl.load(sin_ptr + p_pos * HALF_D + d_offs, mask=pmask, other=0.0).to(tl.float32)
                du1 = dy1 * cos[None, :] + dy2 * sin[None, :]
                du2 = -dy1 * sin[None, :] + dy2 * cos[None, :]
            else:
                du1 = dy1
                du2 = dy2

            if USE_NORM:
                x1 = tl.load(x_in_ptr + row_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(x_in_ptr + row_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + bl * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                xh1 = x1 * rstd[:, None]
                xh2 = x2 * rstd[:, None]
                dw1_acc += tl.sum(tl.where(mask, du1 * xh1, 0.0), axis=0)
                dw2_acc += tl.sum(tl.where(mask, du2 * xh2, 0.0), axis=0)
                wdu1 = du1 * w1[None, :]
                wdu2 = du2 * w2[None, :]
                c = (tl.sum(wdu1 * xh1, axis=1) + tl.sum(wdu2 * xh2, axis=1)) / (2 * HALF_D)
                dx1 = (wdu1 - xh1 * c[:, None]) * rstd[:, None]
                dx2 = (wdu2 - xh2 * c[:, None]) * rstd[:, None]
            else:
                dx1 = du1
                dx2 = du2

            tl.store(dx_ptr + row_base + d_offs[None, :], dx1, mask=mask)
            tl.store(dx_ptr + row_base + HALF_D + d_offs[None, :], dx2, mask=mask)

        if USE_NORM:
            tl.store(dw_part_ptr + pid * (2 * HALF_D) + d_offs, dw1_acc, mask=d_mask)
            tl.store(dw_part_ptr + pid * (2 * HALF_D) + HALF_D + d_offs, dw2_acc, mask=d_mask)

    @torch.library.custom_op("second_opt::vos_norm_rope_3d_v2_fwd", mutates_args=())
    def _vos_norm_rope_3d_fwd_op(
        x: torch.Tensor,
        weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        use_norm: bool,
        use_rope: bool,
        n_prefix: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, H, D = x.shape
        HALF_D = D // 2
        xc = x.contiguous()
        out = torch.empty_like(xc)
        rstd = torch.empty((B * L, H), device=x.device, dtype=torch.float32)
        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        _single_norm_rope_fwd_kernel[(B * L,)](
            xc, weight.contiguous(), out, rstd,
            cos.contiguous(), sin.contiguous(),
            L=L, n_prefix=n_prefix, H=H, HALF_D=HALF_D, eps=eps,
            USE_NORM=use_norm, USE_ROPE=use_rope,
            BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4 if BLOCK_H * BLOCK_HD >= 512 else 2,
        )
        return out, rstd

    @_vos_norm_rope_3d_fwd_op.register_fake
    def _(x, weight, cos, sin, eps, use_norm, use_rope, n_prefix):
        B, L, H, _D = x.shape
        return torch.empty_like(x), torch.empty((B * L, H), device=x.device, dtype=torch.float32)

    @torch.library.custom_op("second_opt::vos_norm_rope_3d_v2_bwd", mutates_args=())
    def _vos_norm_rope_3d_bwd_op(
        x: torch.Tensor,
        weight: torch.Tensor,
        dy: torch.Tensor,
        rstd: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        use_norm: bool,
        use_rope: bool,
        n_prefix: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, H, D = x.shape
        BL = B * L
        HALF_D = D // 2
        dx = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        rpp = 64 if BL >= 16384 else (32 if BL >= 4096 else max(1, BL // 64))
        n_progs = triton.cdiv(BL, rpp)
        dw_part = torch.empty((n_progs, D), device=x.device, dtype=torch.float32)
        _single_norm_rope_bwd_kernel[(n_progs,)](
            x.contiguous(), weight.contiguous(), dy.contiguous(), rstd,
            cos.contiguous(), sin.contiguous(),
            dx, dw_part,
            BL=BL, L=L, n_prefix=n_prefix, H=H, HALF_D=HALF_D, ROWS_PER_PROG=rpp,
            USE_NORM=use_norm, USE_ROPE=use_rope,
            BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4 if BLOCK_H * BLOCK_HD >= 512 else 2,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype) if use_norm else torch.zeros_like(weight)
        return dx, dw

    @_vos_norm_rope_3d_bwd_op.register_fake
    def _(x, weight, dy, rstd, cos, sin, use_norm, use_rope, n_prefix):
        return torch.empty_like(x), torch.empty_like(weight)

    def _norm_rope_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        x, weight, cos, sin, _eps, use_norm, use_rope, n_prefix = inputs
        _y, rstd = output
        ctx.save_for_backward(x, weight, rstd, cos, sin)
        ctx.meta = (use_norm, use_rope, n_prefix)

    def _norm_rope_bwd(ctx: Any, dy: torch.Tensor, _drstd: Any):
        x, weight, rstd, cos, sin = ctx.saved_tensors
        use_norm, use_rope, n_prefix = ctx.meta
        dx, dw = _vos_norm_rope_3d_bwd_op(x, weight, dy, rstd, cos, sin, use_norm, use_rope, n_prefix)
        return dx, dw if use_norm else None, None, None, None, None, None, None

    _vos_norm_rope_3d_fwd_op.register_autograd(_norm_rope_bwd, setup_context=_norm_rope_setup_ctx)


def _apply_v_rmsnorm(v: torch.Tensor, eps: float) -> torch.Tensor:
    """Parameter-free per-head RMSNorm on V `[B, L, H_v, D]` (matching Q/K norm style; S15/FP8/walnut safe)."""
    orig_dtype = v.dtype
    vf = v.float()
    rstd = torch.rsqrt(vf.square().mean(dim=-1, keepdim=True) + float(eps))
    return (vf * rstd).to(orig_dtype)


def _apply_norm_and_3d_rope(
    x: torch.Tensor,
    norm_w: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    use_triton: bool,
    n_prefix_tokens: int = 0,
) -> torch.Tensor:
    """Apply optional per-head RMSNorm + optional 3D-RoPE on `[B, L, H, D]`.

    Passing `cos=None, sin=None` runs zero-overhead NoPE (fused Triton QK-Norm only,
    or pure identity when `norm_w is None`). When `n_prefix_tokens > 0` (e.g. `4`
    ViT-5 registers), RoPE rotates only tokens `[n_prefix_tokens:]` while normalizing
    all tokens identically.
    """
    use_norm = norm_w is not None
    use_rope = cos is not None and sin is not None
    if not use_norm and not use_rope:
        return x

    B, L, H, D = x.shape
    if (
        use_triton
        and _HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and D <= 512
        and H <= 128
        and not (use_rope and cos is not None and cos.ndim == 3)
    ):
        w_arg = norm_w if norm_w is not None else x.new_empty((D,))
        if use_rope:
            assert cos is not None and sin is not None
            c_arg, s_arg = cos, sin
        else:
            c_arg = x.new_empty((1, D // 2), dtype=torch.float32)
            s_arg = c_arg
        out, _ = _vos_norm_rope_3d_fwd_op(x, w_arg, c_arg, s_arg, eps, use_norm, use_rope, int(n_prefix_tokens))
        return out

    if norm_w is not None:
        orig_dtype = x.dtype
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        x = (xf * rstd * norm_w.float()).to(orig_dtype)
    if use_rope:
        assert cos is not None and sin is not None
        if n_prefix_tokens > 0:
            x_pre = x[:, :n_prefix_tokens]
            x_pat = apply_3d_rope_pytorch(x[:, n_prefix_tokens:], cos, sin)
            return torch.cat((x_pre, x_pat), dim=1)
        return apply_3d_rope_pytorch(x, cos, sin)
    return x


# =============================================================================
# FlashAttention3D & MemoryCrossAttention3D
# =============================================================================


class _RoPECacheMixin:
    """CUDA-graph-safe non-persistent cache of 3D RoPE tables keyed by `(T, H, W, t_offset, ref_hw)`."""

    _rope_tables: dict[
        tuple[int, int, int, int, tuple[int, int] | None, str, int | None],
        tuple[torch.Tensor, torch.Tensor],
    ]

    def _init_rope_cache(
        self,
        head_dim: int,
        rope_dims: tuple[int, int, int] | None,
        rope_theta: float,
        temporal_theta: float | None,
        default_grid_thw: tuple[int, int, int] | None,
        temporal_rope: bool = True,
        rope_mode: str = "3d",
        fov_norm_rope: bool = False,
        rope_ref_hw: tuple[int, int] | None = None,
    ) -> None:
        eff_mode = "2d_spatial" if (rope_mode == "2d_spatial" or (not temporal_rope and rope_dims is None)) else rope_mode
        self.rope_dims = resolve_3d_rope_dims(head_dim, rope_dims, rope_mode=eff_mode)
        self.rope_theta = float(rope_theta)
        self.temporal_theta = temporal_theta
        self.temporal_rope = bool(temporal_rope and eff_mode != "2d_spatial")
        self.rope_mode = eff_mode
        self._fov_norm_rope = bool(fov_norm_rope)
        if rope_ref_hw is not None:
            self._rope_ref_hw: tuple[int, int] | None = (int(rope_ref_hw[0]), int(rope_ref_hw[1]))
        elif default_grid_thw is not None:
            self._rope_ref_hw = (int(default_grid_thw[1]), int(default_grid_thw[2]))
        else:
            self._rope_ref_hw = None
        self._rope_tables = {}
        self._asym_rope_tables: dict[
            tuple[int, int, int, int, int, tuple[int, int] | None, str, int | None],
            tuple[torch.Tensor, torch.Tensor],
        ] = {}
        eff_ref_hw = self._rope_ref_hw if self._fov_norm_rope else None
        if default_grid_thw is not None:
            dgrid = (int(default_grid_thw[0]), int(default_grid_thw[1]), int(default_grid_thw[2]))
            norm_ref = None if (eff_ref_hw is None or eff_ref_hw == (dgrid[1], dgrid[2])) else eff_ref_hw
            cos, sin = build_3d_rope_cos_sin(
                dgrid,
                head_dim,
                rope_dims=self.rope_dims,
                rope_mode=self.rope_mode,
                rope_theta=self.rope_theta,
                temporal_theta=self.temporal_theta,
                temporal_rope=self.temporal_rope,
                ref_hw=norm_ref,
            )
            self._default_grid_thw: tuple[int, int, int] | None = dgrid
            self._default_rope_ref_hw: tuple[int, int] | None = norm_ref
            self.register_buffer("_default_rope_cos", cos, persistent=False)  # type: ignore[attr-defined]
            self.register_buffer("_default_rope_sin", sin, persistent=False)  # type: ignore[attr-defined]
        else:
            self._default_grid_thw = None
            self._default_rope_ref_hw = None

    def set_fov_norm_rope(self, enabled: bool, ref_hw: tuple[int, int] | None = None) -> None:
        """Toggle FOV-normalized 2D spatial RoPE (`linspace(0, ref-1, L)`) and refresh cached tables."""
        self._fov_norm_rope = bool(enabled)
        if ref_hw is not None:
            self._rope_ref_hw = (int(ref_hw[0]), int(ref_hw[1]))
        elif self._fov_norm_rope and self._rope_ref_hw is None:
            if getattr(self, "_default_grid_thw", None) is not None:
                dgrid = self._default_grid_thw
                assert dgrid is not None
                self._rope_ref_hw = (int(dgrid[1]), int(dgrid[2]))
            else:
                self._rope_ref_hw = (32, 32)
        self._rope_tables.clear()
        if hasattr(self, "_asym_rope_tables"):
            self._asym_rope_tables.clear()
        if (
            getattr(self, "use_3d_rope", False)
            and getattr(self, "_default_grid_thw", None) is not None
            and hasattr(self, "_default_rope_cos")
        ):
            dgrid = self._default_grid_thw
            assert dgrid is not None
            eff_ref_hw = self._rope_ref_hw if self._fov_norm_rope else None
            norm_ref = None if (eff_ref_hw is None or eff_ref_hw == (dgrid[1], dgrid[2])) else eff_ref_hw
            if norm_ref != getattr(self, "_default_rope_ref_hw", None):
                dev = self._default_rope_cos.device  # type: ignore[attr-defined]
                with torch.inference_mode(False), torch.no_grad():
                    cos, sin = build_3d_rope_cos_sin(
                        dgrid,
                        self.head_dim,  # type: ignore[attr-defined]
                        rope_dims=self.rope_dims,
                        rope_mode=self.rope_mode,
                        rope_theta=self.rope_theta,
                        temporal_theta=self.temporal_theta,
                        temporal_rope=self.temporal_rope,
                        ref_hw=norm_ref,
                        device=dev,
                    )
                self._default_rope_cos.copy_(cos)  # type: ignore[attr-defined]
                self._default_rope_sin.copy_(sin)  # type: ignore[attr-defined]
                self._default_rope_ref_hw = norm_ref

    def _get_rope(
        self, grid_thw: tuple[int, int, int], device: torch.device, t_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            t_offset == 0
            and self._default_grid_thw is not None
            and grid_thw == self._default_grid_thw
            and self._default_rope_cos.device == device  # type: ignore[attr-defined]
        ):
            return self._default_rope_cos, self._default_rope_sin  # type: ignore[attr-defined]
        eff_ref_hw = self._rope_ref_hw if getattr(self, "_fov_norm_rope", False) else None
        key = (grid_thw[0], grid_thw[1], grid_thw[2], int(t_offset), eff_ref_hw, device.type, device.index)
        pair = self._rope_tables.get(key)
        if pair is None:
            with torch.inference_mode(False), torch.no_grad():
                pair = build_3d_rope_cos_sin(
                    grid_thw,
                    self.head_dim,  # type: ignore[attr-defined]
                    rope_dims=self.rope_dims,
                    rope_mode=self.rope_mode,
                    rope_theta=self.rope_theta,
                    temporal_theta=self.temporal_theta,
                    temporal_rope=self.temporal_rope,
                    t_offset=t_offset,
                    ref_hw=eff_ref_hw,
                    device=device,
                )
            self._rope_tables[key] = pair
        return pair

    def _get_asym_kv_rope(
        self,
        grid_thw: tuple[int, int, int],
        device: torch.device,
        *,
        stride: int = 2,
        t_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build/cache AsymKV RoPE tables `[H*W + (T-1)*H_k*W_k, head_dim//2]` (t=0 full, t>0 centered `2j+0.5`)."""
        T, H, W = (int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2]))
        s = max(1, int(stride))
        if T <= 1 or s <= 1:
            return self._get_rope(grid_thw, device, t_offset=t_offset)
        if not hasattr(self, "_asym_rope_tables"):
            self._asym_rope_tables = {}
        eff_ref_hw = self._rope_ref_hw if getattr(self, "_fov_norm_rope", False) else None
        key = (T, H, W, s, int(t_offset), eff_ref_hw, device.type, device.index)
        pair = self._asym_rope_tables.get(key)
        if pair is None:
            H_k = (H + s - 1) // s
            W_k = (W + s - 1) // s
            with torch.inference_mode(False), torch.no_grad():
                cos_t0, sin_t0 = build_3d_rope_cos_sin(
                    (1, H, W),
                    self.head_dim,  # type: ignore[attr-defined]
                    rope_dims=self.rope_dims,
                    rope_mode=self.rope_mode,
                    rope_theta=self.rope_theta,
                    temporal_theta=self.temporal_theta,
                    temporal_rope=self.temporal_rope,
                    t_offset=t_offset,
                    ref_hw=eff_ref_hw,
                    device=device,
                )
                cos_rest, sin_rest = build_3d_rope_cos_sin(
                    (T - 1, H_k, W_k),
                    self.head_dim,  # type: ignore[attr-defined]
                    rope_dims=self.rope_dims,
                    rope_mode=self.rope_mode,
                    rope_theta=self.rope_theta,
                    temporal_theta=self.temporal_theta,
                    temporal_rope=self.temporal_rope,
                    t_offset=t_offset + 1,
                    ref_hw=eff_ref_hw,
                    spatial_stride=float(s),
                    spatial_offset=0.5 * (s - 1),
                    spatial_full_hw=(H, W),
                    device=device,
                )
                pair = (
                    torch.cat((cos_t0, cos_rest), dim=0).contiguous(),
                    torch.cat((sin_t0, sin_rest), dim=0).contiguous(),
                )
            self._asym_rope_tables[key] = pair
        return pair


_KV_SHAPE_PRESERVING_OPS: frozenset[Any] = frozenset(
    {
        torch.Tensor.clone,
        torch.clone,
        torch.Tensor.detach,
        torch.detach,
        torch.Tensor.contiguous,
        torch.Tensor.to,
        torch.Tensor.type,
        torch.Tensor.float,
        torch.Tensor.bfloat16,
        torch.Tensor.half,
        torch.Tensor.double,
        torch.Tensor.cpu,
        torch.Tensor.cuda,
        torch.Tensor.type_as,
        torch.Tensor.requires_grad_,
    }
)
_KV_VIEW_OPS: frozenset[Any] = frozenset(
    {
        torch.Tensor.view,
        torch.Tensor.reshape,
        torch.reshape,
    }
)
_KV_TRANSPOSE_OPS: frozenset[Any] = frozenset(
    {
        torch.Tensor.transpose,
        torch.transpose,
        torch.Tensor.swapaxes,
        torch.swapaxes,
        torch.Tensor.swapdims,
        torch.swapdims,
    }
)
_KV_PERMUTE_OPS: frozenset[Any] = frozenset(
    {
        torch.Tensor.permute,
        torch.permute,
    }
)


_VALID_EXPLICIT_V0_LAYOUTS: frozenset[str | None] = frozenset({None, "dense", "packed_topk"})
_VALID_INTERNAL_V0_LAYOUTS: frozenset[str | None] = frozenset({None, "dense", "packed_topk", "asym_pool"})


def _kv_s64(u: int) -> int:
    return u - (1 << 64) if u >= (1 << 63) else u


_KV_H_C1 = _kv_s64(0x9E3779B97F4A7C15)
_KV_H_C2 = _kv_s64(0xBF58476D1CE4E5B9)
_KV_H_C3 = _kv_s64(0x94D049BB133111EB)
_KV_H_C4 = _kv_s64(0xD6E8FEB86659FD93)
_KV_H_C5 = _kv_s64(0xA0761D6478BD642F)
_KV_H_C6 = _kv_s64(0xE7037ED1A0B428DB)
_KV_H_S1 = _kv_s64(0x243F6A8885A308D3)
_KV_H_S2 = _kv_s64(0x13198A2E03707344)


def _kv_lshr64(x: torch.Tensor, shift: int) -> torch.Tensor:
    """Exact 64-bit unsigned logical right shift on signed `int64` tensors (zero-fills top bits)."""
    mask = (1 << (64 - shift)) - 1
    return torch.bitwise_right_shift(x, shift) & mask


def _kv_device_content_digest(t: torch.Tensor) -> torch.Tensor:
    """Device-resident 256-bit (4 x int64) order-sensitive raw-bit digest (zero host sync / H2D copies).

    Hashes the exact IEEE-754 / raw byte representation (never converting floats or collapsing
    NaNs/-0.0) using two independent SplitMix64 avalanche lanes with true unsigned logical right
    shifts keyed by exact word position plus total byte count and dtype tag.
    """
    dev = t.device
    flat_u8 = t.detach().contiguous().reshape(-1).view(torch.uint8)
    n_bytes = int(flat_u8.numel())
    pad = (-n_bytes) & 7
    if pad:
        flat_u8 = torch.cat((flat_u8, torch.zeros((pad,), dtype=torch.uint8, device=dev)), dim=0)
    elif n_bytes > 0 and ((int(flat_u8.data_ptr()) & 7) != 0 or (int(flat_u8.storage_offset()) & 7) != 0):
        # Materialize 8-byte-aligned storage for contiguous slices with non-8-byte byte offsets.
        flat_u8 = flat_u8.clone()
    if flat_u8.numel() == 0:
        w = torch.zeros((1,), dtype=torch.int64, device=dev)
    else:
        w = flat_u8.view(torch.int64)
    idx = torch.arange(1, int(w.numel()) + 1, dtype=torch.int64, device=dev)

    # Non-linear addition + true logical unsigned shifts prevent complementary-word collisions.
    z1 = (w + idx * _KV_H_C1 + _KV_H_S1) ^ (idx * _KV_H_C4)
    z1 = (z1 ^ _kv_lshr64(z1, 30)) * _KV_H_C2
    z1 = (z1 ^ _kv_lshr64(z1, 27)) * _KV_H_C3
    z1 = z1 ^ _kv_lshr64(z1, 31)

    z2 = (w + idx * _KV_H_C4 + _KV_H_S2) ^ (idx * _KV_H_C1)
    z2 = (z2 ^ _kv_lshr64(z2, 29)) * _KV_H_C5
    z2 = (z2 ^ _kv_lshr64(z2, 32)) * _KV_H_C6
    z2 = z2 ^ _kv_lshr64(z2, 28)

    dtype_tag = int.from_bytes(hashlib.blake2b(str(t.dtype).encode(), digest_size=8).digest(), "little", signed=True)
    meta_i = (n_bytes ^ dtype_tag) & 0xFFFFFFFFFFFFFFFF
    m0 = _kv_s64((meta_i * (_KV_H_C1 & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF)
    m1 = _kv_s64((meta_i * (_KV_H_C4 & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF)
    m2 = _kv_s64((meta_i * (_KV_H_C2 & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF)
    m3 = _kv_s64((meta_i * (_KV_H_C6 & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF)
    h0 = z1.sum(dtype=torch.int64) ^ m0
    h1 = z2.sum(dtype=torch.int64) ^ m1
    h2 = (z1 * (idx * _KV_H_C5 + _KV_H_S1)).sum(dtype=torch.int64) ^ m2
    h3 = (z1 ^ (z2 * _KV_H_C3)).sum(dtype=torch.int64) ^ m3
    return torch.stack((h0, h1, h2, h3))


def _kv_digest_for_check(t: torch.Tensor) -> torch.Tensor:
    """Compute exact 256-bit (4 x int64) raw-bit content digest on CPU (BLAKE2b-256) or CUDA."""
    if t.is_cuda:
        return _kv_device_content_digest(t)
    flat_u8 = t.detach().contiguous().reshape(-1).view(torch.uint8)
    h = hashlib.blake2b(digest_size=32)
    h.update(str(t.dtype).encode())
    h.update(b":")
    h.update(memoryview(flat_u8.numpy()))
    return torch.frombuffer(bytearray(h.digest()), dtype=torch.int64).clone()


@torch.library.custom_op("second_opt::_kv_content_digest", mutates_args=())
def _kv_content_digest(t: torch.Tensor) -> torch.Tensor:
    return _kv_digest_for_check(t)


@_kv_content_digest.register_fake
def _kv_content_digest_fake(t: torch.Tensor) -> torch.Tensor:
    return torch.empty((4,), dtype=torch.int64, device=t.device)


@torch.library.custom_op("second_opt::_kv_content_digest_after", mutates_args=())
def _kv_content_digest_after(t: torch.Tensor, dep: torch.Tensor) -> torch.Tensor:
    del dep
    return _kv_digest_for_check(t)


@_kv_content_digest_after.register_fake
def _kv_content_digest_after_fake(t: torch.Tensor, dep: torch.Tensor) -> torch.Tensor:
    del dep
    return torch.empty((4,), dtype=torch.int64, device=t.device)


@torch.library.custom_op("second_opt::_kv_layout_sig", mutates_args=())
def _kv_layout_sig(t: torch.Tensor) -> torch.Tensor:
    vals = [
        int(t.untyped_storage().data_ptr()),
        int(t.storage_offset()),
        int(bool(t.is_conj())),
        int(bool(t.is_neg())),
        (-1 if t.is_inference() else int(t._version)),
        int(t.ndim),
        *(int(s) for s in t.shape),
        *(int(s) for s in t.stride()),
    ]
    return torch.tensor(vals, dtype=torch.int64)


@_kv_layout_sig.register_fake
def _kv_layout_sig_fake(t: torch.Tensor) -> torch.Tensor:
    return torch.empty((6 + 2 * t.ndim,), dtype=torch.int64)


_KV_LIVE_TENSOR_LOCK = threading.Lock()
_KV_LIVE_TENSOR_SEQ = 0
_KV_LIVE_TENSOR_UIDS: dict[int, int] = {}


@torch.library.custom_op("second_opt::_kv_tensor_uid", mutates_args=())
def _kv_tensor_uid(t: torch.Tensor) -> torch.Tensor:
    """Return a unique monotonic int64 UID bound to the lifetime of tensor object `t`."""
    global _KV_LIVE_TENSOR_SEQ
    tid = id(t)
    with _KV_LIVE_TENSOR_LOCK:
        uid = _KV_LIVE_TENSOR_UIDS.get(tid)
        if uid is None:
            _KV_LIVE_TENSOR_SEQ += 1
            uid = _KV_LIVE_TENSOR_SEQ
            _KV_LIVE_TENSOR_UIDS[tid] = uid
            # Remove `tid` automatically when `t` is garbage-collected so a later tensor
            # reusing the same memory/PyObject address ALWAYS receives a fresh UID.
            def _cleanup(key: int = tid, expected: int = uid) -> None:
                with _KV_LIVE_TENSOR_LOCK:
                    if _KV_LIVE_TENSOR_UIDS.get(key) == expected:
                        _KV_LIVE_TENSOR_UIDS.pop(key, None)
            try:
                weakref.finalize(t, _cleanup)
            except TypeError:
                _KV_LIVE_TENSOR_UIDS.pop(tid, None)
    return torch.tensor(uid, dtype=torch.int64)


@_kv_tensor_uid.register_fake
def _kv_tensor_uid_fake(t: torch.Tensor) -> torch.Tensor:
    return torch.empty((), dtype=torch.int64)


@torch.library.custom_op("second_opt::_kv_next_writeback_sig", mutates_args=())
def _kv_next_writeback_sig(
    cur_sig: torch.Tensor,
    saved_sig: torch.Tensor,
    prev_wb_sig: torch.Tensor,
    cur_uid: torch.Tensor,
    saved_uid: torch.Tensor,
) -> torch.Tensor:
    has_prev_wb = prev_wb_sig.numel() >= 6 and cur_sig.shape == prev_wb_sig.shape
    same_live_tensor = (
        cur_uid.numel() == 1
        and saved_uid.numel() == 1
        and int(cur_uid.item()) == int(saved_uid.item())
    )
    # 1. Second `copy_()` on the exact same live functionalized temporary inside ONE AOTAutograd trace:
    #    keep `prev_wb_sig` because AOTAutograd performs a single writeback at graph exit.
    if has_prev_wb and same_live_tensor and int(cur_sig[0].item()) != int(prev_wb_sig[0].item()):
        return prev_wb_sig.clone()
    # 2. AOTAutograd autograd-enabled `copy_()` on a REUSED dst (separate call, new cloned input):
    #    `cur_sig[0]` points to a fresh clone while the epilogue writes back into `prev_wb_sig[0]` with `ver + 1`.
    if has_prev_wb and int(cur_sig[0].item()) != int(prev_wb_sig[0].item()):
        out = prev_wb_sig.clone()
        if out.numel() >= 5 and int(out[4].item()) >= 0:
            out[4] = out[4] + 1
        return out
    # 3. AOTAutograd autograd-enabled `copy_()` on a FRESH dst (`prev_wb_sig` absent, cloned input):
    #    `cur_sig[0]` points to a fresh clone while the epilogue writes back into `saved_sig[0]` with `ver + 1`.
    if (
        not has_prev_wb
        and saved_sig.numel() >= 6
        and cur_sig.shape == saved_sig.shape
        and int(cur_sig[0].item()) != int(saved_sig[0].item())
    ):
        out = saved_sig.clone()
        if out.numel() >= 5 and int(out[4].item()) >= 0:
            out[4] = out[4] + 1
        return out
    # 4. Direct uncloned input (`eager`, or non-autograd `aot_eager` where `cur_sig[0]` IS the real dst).
    out = cur_sig.clone()
    if out.numel() >= 5 and int(out[4].item()) >= 0:
        out[4] = out[4] + 1
    return out


@_kv_next_writeback_sig.register_fake
def _kv_next_writeback_sig_fake(
    cur_sig: torch.Tensor,
    saved_sig: torch.Tensor,
    prev_wb_sig: torch.Tensor,
    cur_uid: torch.Tensor,
    saved_uid: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(cur_sig)


def _device_int_id(dev: torch.device) -> int:
    """Return a unique integer identifying a tensor's physical memory space `(device.type, index)`."""
    t = dev.type
    idx = 0 if dev.index is None else int(dev.index)
    if t == "cpu":
        return 0
    if t == "cuda":
        return 1_000_000 + idx
    return 2_000_000 + (hash(t) & 0xFFFFF) * 1024 + idx


def _block_offsets_unique(block: Sequence[tuple[int, int]]) -> bool:
    """Exact offset uniqueness test for a multi-dim interleaved stride block."""
    total = 1
    for _, si in block:
        total *= int(si)
        if total > 1_048_576:
            return False
    offs = torch.zeros(1, dtype=torch.int64)
    for sti, si in block:
        step = torch.arange(int(si), dtype=torch.int64) * int(sti)
        offs = (offs[:, None] + step[None, :]).reshape(-1)
    return int(torch.unique(offs).numel()) == total


def _layout_is_non_overlapping(shape: Sequence[int], strides: Sequence[int]) -> bool:
    """Return True iff distinct tensor indices map to strictly distinct storage offsets."""
    if len(shape) != len(strides):
        return False
    dims: list[tuple[int, int]] = []
    for s, st in zip(shape, strides):
        si = int(s)
        sti = int(st)
        if si == 0:
            return True
        if si > 1:
            if sti <= 0:
                return False
            dims.append((sti, si))
    if len(dims) <= 1:
        return True
    dims.sort(key=lambda x: x[0])
    # Any outer dim `r > last_overlap_idx` satisfies `st_r > sum_{j < r} (s_j - 1) * st_j`, so distinct
    # coordinates in `r > last_overlap_idx` can never collide with inner dims `0..r-1`. Conversely,
    # dims `0..last_overlap_idx` can interact across any subset, so verify the complete prefix together.
    cum_max = 0
    last_overlap_idx = -1
    for idx, (sti, si) in enumerate(dims):
        if idx > 0 and sti <= cum_max:
            last_overlap_idx = idx
        cum_max += (si - 1) * sti
    if last_overlap_idx >= 0:
        return _block_offsets_unique(dims[: last_overlap_idx + 1])
    return True


def _copy_storage_safe(
    dst_sig: torch.Tensor,
    src_sig: torch.Tensor,
    dst_elem_bytes: int,
    src_elem_bytes: int,
    dst_dev_id: int = 0,
    src_dev_id: int = 0,
) -> bool:
    """Return True iff `dst.copy_(src)` has injective layouts and disjoint physical memory (or exact self-copy)."""
    if dst_sig.numel() < 6 or src_sig.numel() < 6:
        return False
    d_vals = dst_sig.tolist()
    s_vals = src_sig.tolist()
    d_ndim = int(d_vals[5])
    s_ndim = int(s_vals[5])
    if len(d_vals) != 6 + 2 * d_ndim or len(s_vals) != 6 + 2 * s_ndim:
        return False
    d_shape = d_vals[6 : 6 + d_ndim]
    d_stride = d_vals[6 + d_ndim :]
    s_shape = s_vals[6 : 6 + s_ndim]
    s_stride = s_vals[6 + s_ndim :]
    if not _layout_is_non_overlapping(d_shape, d_stride) or not _layout_is_non_overlapping(s_shape, s_stride):
        return False
    if int(dst_dev_id) != int(src_dev_id):
        return True
    if any(int(x) == 0 for x in d_shape) or any(int(x) == 0 for x in s_shape):
        return True
    d_eb = int(dst_elem_bytes)
    s_eb = int(src_elem_bytes)
    # Compare absolute physical byte addresses (storage_base + storage_offset * elem_bytes) so
    # distinct PyTorch storage objects aliasing overlapping regions of a NumPy/mmap allocation are caught!
    d_lo = int(d_vals[0]) + int(d_vals[1]) * d_eb
    s_lo = int(s_vals[0]) + int(s_vals[1]) * s_eb
    if (
        d_lo == s_lo
        and d_eb == s_eb
        and d_shape == s_shape
        and d_stride == s_stride
        and int(d_vals[2]) == int(s_vals[2])
        and int(d_vals[3]) == int(s_vals[3])
    ):
        return True
    d_span = sum((int(sh) - 1) * int(st) for sh, st in zip(d_shape, d_stride) if int(sh) > 1)
    s_span = sum((int(sh) - 1) * int(st) for sh, st in zip(s_shape, s_stride) if int(sh) > 1)
    d_hi = d_lo + (d_span + 1) * d_eb
    s_hi = s_lo + (s_span + 1) * s_eb
    if d_hi <= s_lo or s_hi <= d_lo:
        return True
    # Fast O(ndim^2) periodic-block congruence disjointness check (generalizes scalar GCD to
    # arbitrary-size disjoint interleaved slices such as `buf[:, :, 0]` vs `buf[:, :, 1]`).
    d_byte_dims = [(int(sh), int(st) * d_eb) for sh, st in zip(d_shape, d_stride) if int(sh) > 1]
    s_byte_dims = [(int(sh), int(st) * s_eb) for sh, st in zip(s_shape, s_stride) if int(sh) > 1]
    all_byte_strides = sorted({bs for _, bs in d_byte_dims} | {bs for _, bs in s_byte_dims})
    if all_byte_strides:
        mod_candidates: set[int] = set(all_byte_strides)
        for i_bs, bs in enumerate(all_byte_strides):
            g_suf = math.gcd(*all_byte_strides[i_bs:])
            if g_suf > 0:
                mod_candidates.add(g_suf)
        for g in sorted(mod_candidates, reverse=True):
            if g <= 0:
                continue
            d_inner = sum((sh - 1) * bs for sh, bs in d_byte_dims if bs % g != 0) + d_eb
            s_inner = sum((sh - 1) * bs for sh, bs in s_byte_dims if bs % g != 0) + s_eb
            if d_inner + s_inner <= g:
                delta = (d_lo - s_lo) % g
                if delta >= s_inner and (g - delta) >= d_inner:
                    return True
    # Exact occupied byte-interval intersection check (relative to `d_lo` to avoid int64 overflow).
    d_numel = math.prod(int(x) for x in d_shape)
    s_numel = math.prod(int(x) for x in s_shape)
    if d_numel <= 131_072 and s_numel <= 131_072:
        d_addrs = torch.zeros(1, dtype=torch.int64)
        for sh, st in zip(d_shape, d_stride):
            if int(sh) > 1:
                step = torch.arange(int(sh), dtype=torch.int64) * (int(st) * d_eb)
                d_addrs = (d_addrs[:, None] + step[None, :]).reshape(-1)
        s_addrs = torch.tensor([s_lo - d_lo], dtype=torch.int64)
        for sh, st in zip(s_shape, s_stride):
            if int(sh) > 1:
                step = torch.arange(int(sh), dtype=torch.int64) * (int(st) * s_eb)
                s_addrs = (s_addrs[:, None] + step[None, :]).reshape(-1)
        d_sorted = torch.sort(d_addrs).values
        s_sorted = torch.sort(s_addrs).values
        idx_r = torch.searchsorted(d_sorted, s_sorted)
        m_r = idx_r < d_sorted.numel()
        if bool(m_r.any()) and bool((d_sorted[idx_r[m_r]] < s_sorted[m_r] + s_eb).any().item()):
            return False
        m_l = idx_r > 0
        if bool(m_l.any()) and bool((d_sorted[idx_r[m_l] - 1] + d_eb > s_sorted[m_l]).any().item()):
            return False
        return True
    return False


@torch.library.custom_op("second_opt::_kv_copy_safe_flag", mutates_args=())
def _kv_copy_safe_flag(
    dst_sig: torch.Tensor,
    alt_dst_sig: torch.Tensor,
    src_sig: torch.Tensor,
    dst_elem_bytes: int,
    src_elem_bytes: int,
    dst_dev_id: int,
    src_dev_id: int,
) -> torch.Tensor:
    ok = _copy_storage_safe(dst_sig, src_sig, dst_elem_bytes, src_elem_bytes, dst_dev_id, src_dev_id)
    if ok and alt_dst_sig.numel() >= 6:
        ok = _copy_storage_safe(alt_dst_sig, src_sig, dst_elem_bytes, src_elem_bytes, dst_dev_id, src_dev_id)
    # Keep flag CPU-resident: zero host->CUDA scalar transfers inside compiled tagged copies!
    return torch.tensor(bool(ok), dtype=torch.bool)


@_kv_copy_safe_flag.register_fake
def _kv_copy_safe_flag_fake(
    dst_sig: torch.Tensor,
    alt_dst_sig: torch.Tensor,
    src_sig: torch.Tensor,
    dst_elem_bytes: int,
    src_elem_bytes: int,
    dst_dev_id: int,
    src_dev_id: int,
) -> torch.Tensor:
    return torch.empty((), dtype=torch.bool)


@torch.library.custom_op("second_opt::_kv_alias_writeback_sig", mutates_args=())
def _kv_alias_writeback_sig(
    out_sig: torch.Tensor,
    src_saved_sig: torch.Tensor,
    src_wb_sig: torch.Tensor,
    op_kind: int,
    arg0: int,
    arg1: int,
    perm_dims: list[int],
) -> torch.Tensor:
    if (
        src_wb_sig.numel() < 6
        or out_sig.numel() < 6
        or src_saved_sig.numel() < 6
        or int(out_sig[0].item()) != int(src_saved_sig[0].item())
    ):
        return out_sig.clone()
    out = out_sig.clone()
    out[0] = src_wb_sig[0]
    out[1] = src_wb_sig[1] + (out_sig[1] - src_saved_sig[1])
    out[4] = src_wb_sig[4]
    # When AOTAutograd functionalized a strided input into a contiguous temporary,
    # replay the exact view/transpose/permute geometry onto the real writeback strides.
    if (
        src_saved_sig.shape != src_wb_sig.shape
        or not bool(torch.equal(src_saved_sig[5:], src_wb_sig[5:]))
    ):
        wb_vals = src_wb_sig.tolist()
        out_vals = out_sig.tolist()
        wb_ndim = int(wb_vals[5])
        out_ndim = int(out_vals[5])
        if len(wb_vals) == 6 + 2 * wb_ndim and len(out_vals) == 6 + 2 * out_ndim:
            wb_shape = tuple(int(x) for x in wb_vals[6 : 6 + wb_ndim])
            wb_stride = tuple(int(x) for x in wb_vals[6 + wb_ndim :])
            out_shape = tuple(int(x) for x in out_vals[6 : 6 + out_ndim])
            if int(op_kind) == 0:
                if out_ndim == wb_ndim and out_shape == wb_shape:
                    for i_s, st_v in enumerate(wb_stride):
                        out[6 + out_ndim + i_s] = st_v
            else:
                try:
                    m = torch.empty_strided(wb_shape, wb_stride, device="meta")
                    if int(op_kind) == 1:
                        m_out = m.view(out_shape)
                    elif int(op_kind) == 2:
                        m_out = m.transpose(int(arg0), int(arg1))
                    elif int(op_kind) == 3:
                        m_out = m.permute([int(d) for d in perm_dims])
                    else:
                        return out
                except RuntimeError:
                    return out_sig.clone()
                if tuple(m_out.shape) == out_shape:
                    for i_s, st_v in enumerate(m_out.stride()):
                        out[6 + out_ndim + i_s] = int(st_v)
    return out


@_kv_alias_writeback_sig.register_fake
def _kv_alias_writeback_sig_fake(
    out_sig: torch.Tensor,
    src_saved_sig: torch.Tensor,
    src_wb_sig: torch.Tensor,
    op_kind: int,
    arg0: int,
    arg1: int,
    perm_dims: list[int],
) -> torch.Tensor:
    del src_saved_sig, src_wb_sig, op_kind, arg0, arg1, perm_dims
    return torch.empty_like(out_sig)


@torch.library.custom_op("second_opt::_kv_synth_base_flag", mutates_args=())
def _kv_synth_base_flag(
    cur_src_sig: torch.Tensor,
    saved_src_sig: torch.Tensor,
    cur_dst_sig: torch.Tensor,
    saved_dst_sig: torch.Tensor,
    post_dst_sig: torch.Tensor,
    pre_src_dig: torch.Tensor,
    saved_src_dig: torch.Tensor,
) -> torch.Tensor:
    """Verify AOTAutograd's aliased-input prologue version bump (+1) ONLY when `dst` was functionalized."""
    ok = (
        cur_src_sig.numel() >= 6
        and saved_src_sig.numel() >= 6
        and cur_dst_sig.numel() >= 6
        and saved_dst_sig.numel() >= 6
        and post_dst_sig.numel() >= 6
        and cur_src_sig.shape == saved_src_sig.shape
        and int(saved_src_sig[0].item()) == int(saved_dst_sig[0].item())
        and int(cur_src_sig[0].item()) == int(cur_dst_sig[0].item())
        and int(cur_src_sig[0].item()) == int(saved_src_sig[0].item())
        and int(post_dst_sig[0].item()) != int(cur_dst_sig[0].item())
        and int(saved_src_sig[4].item()) >= 0
        and int(saved_dst_sig[4].item()) >= 0
        and int(cur_src_sig[4].item()) == int(saved_src_sig[4].item()) + 1
        and int(cur_dst_sig[4].item()) == int(saved_dst_sig[4].item()) + 1
        and bool(torch.equal(cur_src_sig[1:4], saved_src_sig[1:4]))
        and bool(torch.equal(cur_src_sig[5:], saved_src_sig[5:]))
        and pre_src_dig.numel() == 4
        and saved_src_dig.numel() == 4
    )
    if not ok:
        return torch.zeros((), dtype=torch.bool, device=pre_src_dig.device)
    return torch.all(pre_src_dig == saved_src_dig.to(device=pre_src_dig.device))


@_kv_synth_base_flag.register_fake
def _kv_synth_base_flag_fake(
    cur_src_sig: torch.Tensor,
    saved_src_sig: torch.Tensor,
    cur_dst_sig: torch.Tensor,
    saved_dst_sig: torch.Tensor,
    post_dst_sig: torch.Tensor,
    pre_src_dig: torch.Tensor,
    saved_src_dig: torch.Tensor,
) -> torch.Tensor:
    del cur_src_sig, saved_src_sig, cur_dst_sig, saved_dst_sig, post_dst_sig, saved_src_dig
    return torch.empty((), dtype=torch.bool, device=pre_src_dig.device)


@torch.library.custom_op("second_opt::_kv_unmutated_flag", mutates_args=())
def _kv_unmutated_flag(
    t: torch.Tensor,
    saved_layout_sig: torch.Tensor,
    writeback_sig: torch.Tensor,
    expected_version: int,
    saved_digest: torch.Tensor,
    extra_cpu_flag: torch.Tensor,
    require_digest: bool,
) -> torch.Tensor:
    meta_ok = True
    if extra_cpu_flag.numel() > 0 and not bool(extra_cpu_flag.item()):
        meta_ok = False
    if meta_ok:
        cur_sig = _kv_layout_sig(t)
        matched_saved = saved_layout_sig.numel() == 0 or bool(torch.equal(cur_sig, saved_layout_sig))
        matched_wb = (
            (not matched_saved)
            and writeback_sig.numel() >= 6
            and cur_sig.shape == writeback_sig.shape
            and bool(torch.equal(cur_sig, writeback_sig))
        )
        meta_ok = matched_saved or matched_wb
        if meta_ok and (not matched_wb) and expected_version >= 0 and not t.is_inference():
            meta_ok = int(t._version) == int(expected_version)
    if not meta_ok:
        return torch.zeros((), dtype=torch.bool, device=t.device)
    if not require_digest:
        return torch.ones((), dtype=torch.bool, device=t.device)
    if saved_digest.numel() != 4:
        return torch.zeros((), dtype=torch.bool, device=t.device)
    # Device-resident comparison: ZERO host sync and ZERO host->CUDA scalar copy!
    cur_dig = _kv_digest_for_check(t)
    return torch.all(cur_dig == saved_digest.to(device=cur_dig.device))


@_kv_unmutated_flag.register_fake
def _kv_unmutated_flag_fake(
    t: torch.Tensor,
    saved_layout_sig: torch.Tensor,
    writeback_sig: torch.Tensor,
    expected_version: int,
    saved_digest: torch.Tensor,
    extra_cpu_flag: torch.Tensor,
    require_digest: bool,
) -> torch.Tensor:
    del saved_layout_sig, writeback_sig, expected_version, saved_digest, extra_cpu_flag, require_digest
    return torch.empty((), dtype=torch.bool, device=t.device)


@torch.library.custom_op("second_opt::_assert_kv_flag", mutates_args=())
def _assert_kv_flag(flag: torch.Tensor) -> None:
    if not bool(flag.item()):
        raise ValueError("KV tensor provenance was invalidated by in-place mutation")


@_assert_kv_flag.register_fake
def _assert_kv_flag_fake(flag: torch.Tensor) -> None:
    return None


@torch.library.custom_op("second_opt::_guard_kv_tensor", mutates_args=())
def _guard_kv_tensor(t: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    if not bool(flag.item()):
        raise ValueError("KV tensor provenance was invalidated by in-place mutation")
    return t.clone()


@_guard_kv_tensor.register_fake
def _guard_kv_tensor_fake(t: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(t)


def _guard_kv_tensor_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    del ctx, inputs, output


def _guard_kv_tensor_backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
    del ctx
    return grad_output, None


_guard_kv_tensor.register_autograd(
    _guard_kv_tensor_backward,
    setup_context=_guard_kv_tensor_setup_context,
)


@torch.library.custom_op("second_opt::_guard_causal_mask_tensor", mutates_args=())
def _guard_causal_mask_tensor(t: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    if not bool(flag.item()):
        raise ValueError("Causal attention under causal attn_mask requires verified producer geometry or layout")
    return t.clone()


@_guard_causal_mask_tensor.register_fake
def _guard_causal_mask_tensor_fake(t: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    del flag
    return torch.empty_like(t)


_guard_causal_mask_tensor.register_autograd(
    _guard_kv_tensor_backward,
    setup_context=_guard_kv_tensor_setup_context,
)


def _validate_explicit_v0_layout(v0_layout: str | None) -> None:
    if v0_layout not in _VALID_EXPLICIT_V0_LAYOUTS:
        raise ValueError(f"Unsupported v0_layout: {v0_layout!r}")


def _inference_tensor_digest(t: torch.Tensor) -> Any:
    if torch.compiler.is_compiling():
        return None
    with torch._C.DisableTorchFunctionSubclass():
        if not t.is_inference():
            return None
        flat_u8 = t.contiguous().reshape(-1).view(torch.uint8)
        if not flat_u8.is_cuda:
            return hashlib.blake2b(memoryview(flat_u8.numpy()), digest_size=16).digest()
        f = t.reshape(-1).float()
        idx = torch.arange(1, f.numel() + 1, device=f.device, dtype=torch.float32)
        return torch.stack((f.sum(), (f * f).sum(), (f * idx).sum()))


def _invalidate_kv_meta(t: "_TaggedKVTensor") -> None:
    box = getattr(t, "_kv_epoch_box", None)
    if box is not None:
        box[0] += 1
    t._topk_geometry = None
    t.v0_layout = None
    t._orig_shape = None
    t._axis_perm = None
    t._kv_version = -1
    t._kv_data_ptr = -1
    t._kv_invalidated = True
    t._kv_layout_sig = None
    t._kv_writeback_sig = None
    t._kv_storage_pin = None
    t._kv_my_epoch = -1
    t._kv_inf_check = None
    t._kv_digest = None
    t._kv_has_digest = False
    t._kv_valid_flag = None
    t._kv_cpu_flag = None
    t._kv_uid = None


def _safe_tensor_version(t: torch.Tensor) -> int | None:
    if torch.compiler.is_compiling():
        return 0
    with torch._C.DisableTorchFunctionSubclass():
        if t.is_inference():
            return None
        return int(t._version)


def _safe_tensor_data_ptr(t: torch.Tensor) -> int | None:
    if torch.compiler.is_compiling():
        return None
    with torch._C.DisableTorchFunctionSubclass():
        return int(t.data_ptr())


def _eager_kv_valid_flag_ok(t: torch.Tensor) -> bool:
    cflag = getattr(t, "_kv_cpu_flag", None)
    if cflag is not None:
        if isinstance(cflag, torch.Tensor):
            if not bool(cflag.detach().item()):
                return False
        elif not bool(cflag):
            return False
    vflag = getattr(t, "_kv_valid_flag", None)
    if vflag is None:
        return True
    if isinstance(vflag, torch.Tensor):
        return bool(vflag.detach().item())
    return bool(vflag)


def _layout_sig_matches(t: torch.Tensor, saved_sig: torch.Tensor | None, wb_sig: torch.Tensor | None) -> bool:
    if saved_sig is None or saved_sig.numel() == 0:
        return True
    cur_sig = _kv_layout_sig(t)
    if bool(torch.equal(cur_sig, saved_sig)):
        return True
    if wb_sig is not None and wb_sig.numel() >= 6 and cur_sig.shape == wb_sig.shape:
        # Exact match on storage, offset, conj/neg flags, `_version`, shape, and strides:
        # zero version slack so post-return identical-byte autograd mutations are rejected.
        return bool(torch.equal(cur_sig, wb_sig))
    return False


def _compile_kv_flag(t: "_TaggedKVTensor", *, require_digest: bool = True) -> torch.Tensor:
    with torch._C.DisableTorchFunctionSubclass():
        saved_sig = getattr(t, "_kv_layout_sig", None)
        if saved_sig is None:
            saved_sig = torch.empty(0, dtype=torch.int64)
        wb_sig = getattr(t, "_kv_writeback_sig", None)
        if wb_sig is None:
            wb_sig = torch.empty(0, dtype=torch.int64)
        kv_ver = getattr(t, "_kv_version", None)
        exp_ver = -1 if kv_ver is None else int(kv_ver)
        saved_dig = getattr(t, "_kv_digest", None)
        if saved_dig is None:
            saved_dig = torch.empty(0, dtype=torch.int64, device=t.device)
        extra_cpu = getattr(t, "_kv_cpu_flag", None)
        prev = getattr(t, "_kv_valid_flag", None)
        # Never transfer a CPU validity scalar to CUDA via `aten._to_copy`; fold CPU flags on host.
        if isinstance(prev, torch.Tensor) and prev.device.type == "cpu" and t.device.type != "cpu":
            extra_cpu = torch.logical_and(extra_cpu, prev) if isinstance(extra_cpu, torch.Tensor) else prev
            prev = None
        if not isinstance(extra_cpu, torch.Tensor):
            extra_cpu = torch.empty(0, dtype=torch.bool)
        cur = _kv_unmutated_flag(t, saved_sig, wb_sig, exp_ver, saved_dig, extra_cpu, bool(require_digest))
        if prev is not None:
            if isinstance(prev, torch.Tensor):
                prev_dev = prev if prev.device == cur.device else prev.to(device=cur.device)
                cur = torch.logical_and(prev_dev, cur)
            elif not bool(prev):
                cur = torch.zeros((), dtype=torch.bool, device=cur.device)
        return cur


def _kv_provenance_fresh(
    t: torch.Tensor,
    *,
    enforce_compile_runtime: bool = False,
    require_digest: bool = True,
) -> bool:
    if not isinstance(t, _TaggedKVTensor):
        return True
    if getattr(t, "_kv_invalidated", False):
        return False
    box = getattr(t, "_kv_epoch_box", None)
    my_ep = getattr(t, "_kv_my_epoch", 0)
    if box is not None and (my_ep < 0 or box[0] != my_ep):
        return False
    kv_ver = getattr(t, "_kv_version", None)
    if kv_ver is not None and kv_ver < 0:
        return False
    vflag_static = getattr(t, "_kv_valid_flag", None)
    if isinstance(vflag_static, bool) and not vflag_static:
        return False
    if require_digest and not bool(getattr(t, "_kv_has_digest", True)):
        return False
    if torch.compiler.is_compiling():
        if enforce_compile_runtime and require_digest:
            _assert_kv_flag(_compile_kv_flag(t, require_digest=True))
        return True
    kv_ptr = getattr(t, "_kv_data_ptr", None)
    if kv_ptr is not None and kv_ptr < 0:
        return False
    with torch._C.DisableTorchFunctionSubclass():
        if not _eager_kv_valid_flag_ok(t):
            return False
        saved_sig = getattr(t, "_kv_layout_sig", None)
        wb_sig = getattr(t, "_kv_writeback_sig", None)
        if not _layout_sig_matches(t, saved_sig, wb_sig):
            return False
        if kv_ptr is not None and int(t.data_ptr()) != int(kv_ptr):
            return False
        if not require_digest:
            return True if (kv_ver is None or t.is_inference()) else (int(t._version) == int(kv_ver))
        saved_dig = getattr(t, "_kv_digest", None)
        if saved_dig is None or saved_dig.numel() != 4:
            return False
        if not bool(torch.all(_kv_digest_for_check(t) == saved_dig.to(device=t.device)).item()):
            return False
        inf_chk = getattr(t, "_kv_inf_check", None)
        if inf_chk is not None:
            ref_t, inf_dig = inf_chk
            cur_dig = _inference_tensor_digest(ref_t)
            if isinstance(inf_dig, bytes):
                if cur_dig != inf_dig:
                    return False
            elif cur_dig is None or not bool(torch.equal(cur_dig, inf_dig)):
                return False
        if kv_ver is None or t.is_inference():
            return True
        return int(t._version) == int(kv_ver)


def _read_kv_meta(
    t: torch.Tensor | None,
    *,
    enforce_compile_runtime: bool = True,
    require_digest: bool = True,
) -> tuple[tuple[Any, ...] | None, str | None]:
    if t is None:
        return None, None
    if isinstance(t, _TaggedKVTensor):
        geom = getattr(t, "_topk_geometry", None)
        layout = getattr(t, "v0_layout", None)
        if geom is None and layout is None:
            return None, None
        if not _kv_provenance_fresh(
            t, enforce_compile_runtime=enforce_compile_runtime, require_digest=require_digest
        ):
            return None, None
        return geom, layout
    return getattr(t, "_topk_geometry", None), getattr(t, "v0_layout", None)


def _read_kv_meta_guarded(
    t: torch.Tensor | None,
    *,
    require_digest: bool = True,
) -> tuple[tuple[Any, ...] | None, str | None, torch.Tensor | None]:
    """Read KV provenance and thread a non-DCE-able compiled data guard when compiling."""
    if t is None:
        return None, None, None
    if isinstance(t, _TaggedKVTensor):
        geom = getattr(t, "_topk_geometry", None)
        layout = getattr(t, "v0_layout", None)
        if geom is None and layout is None:
            return None, None, t
        if not _kv_provenance_fresh(t, enforce_compile_runtime=False, require_digest=require_digest):
            return None, None, t
        if torch.compiler.is_compiling() and require_digest:
            flag = _compile_kv_flag(t)
            with torch._C.DisableTorchFunctionSubclass():
                guarded = _guard_kv_tensor(t, flag)
            return geom, layout, guarded
        return geom, layout, t
    return getattr(t, "_topk_geometry", None), getattr(t, "v0_layout", None), t


class _TaggedKVTensor(torch.Tensor):
    """Lightweight Tensor subclass preserving producer KV geometry/layout across safe transforms (U-FV3-92/99).

    Uses `torch._C.DisableTorchFunctionSubclass()` so non-preserving ops naturally yield plain
    `torch.Tensor` without calling `.as_subclass(torch.Tensor)`, keeping `torch.compile(fullgraph=True)`
    graph-break-free. In-place mutating ops (`copy_`, `fill_`, `zero_`, `add_`, `mul_`, `set_`,
    `index_put_`, `scatter_`, `__setitem__`, `.data =`, `out=...`, and aliased views) invalidate or
    safely transfer provenance across both eager (incl. `@torch.inference_mode()`) and `fullgraph=True`.
    """

    _topk_geometry: tuple[Any, ...] | None = None
    v0_layout: str | None = None
    _orig_shape: tuple[int, ...] | None = None
    _axis_perm: tuple[int, ...] | None = None
    _kv_version: int | None = None
    _kv_data_ptr: int | None = None
    _kv_invalidated: bool = False
    _kv_layout_sig: torch.Tensor | None = None
    _kv_writeback_sig: torch.Tensor | None = None
    _kv_storage_pin: Any = None
    _kv_epoch_box: list[int] | None = None
    _kv_my_epoch: int = 0
    _kv_inf_check: tuple[torch.Tensor, Any] | None = None
    _kv_digest: torch.Tensor | None = None
    _kv_has_digest: bool = True
    _kv_valid_flag: torch.Tensor | None = None
    _kv_cpu_flag: torch.Tensor | None = None
    _kv_uid: torch.Tensor | None = None

    def set_(self, *args: Any, **kwargs: Any) -> "_TaggedKVTensor":
        _invalidate_kv_meta(self)
        with torch._C.DisableTorchFunctionSubclass():
            super().set_(*args, **kwargs)
        return self

    def __copy__(self) -> torch.Tensor:
        has_dig = bool(getattr(self, "_kv_has_digest", True))
        if not _kv_provenance_fresh(self, require_digest=has_dig):
            with torch._C.DisableTorchFunctionSubclass():
                return self.as_subclass(torch.Tensor).clone()
        return _tag_kv_tensor(
            self.clone(),
            geometry=self._topk_geometry,
            layout=self.v0_layout,
            orig_shape=self._orig_shape,
            axis_perm=self._axis_perm,
            compute_digest=has_dig,
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> torch.Tensor:
        return self.__copy__()

    @classmethod
    def __torch_function__(
        cls,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kw = kwargs if kwargs is not None else {}
        fname = getattr(func, "__name__", "")
        # Propagate provenance EXCLUSIVELY from the primary data operand (args[0] or input/self kwarg),
        # NEVER from secondary dtype/device reference tensors such as `.to(ref)` or `.type_as(ref)`!
        primary = args[0] if len(args) > 0 else kw.get("input", kw.get("self"))
        src: _TaggedKVTensor | None = primary if isinstance(primary, cls) else None
        is_copy = (fname == "copy_")
        is_inplace_mut = (
            (fname.endswith("_") and not fname.endswith("__") and fname != "requires_grad_")
            or func is torch.Tensor.__setitem__
            or fname in ("__setitem__", "__set__")
            or func == torch.Tensor.data.__get__
        )

        with torch._C.DisableTorchFunctionSubclass():
            compiling = torch.compiler.is_compiling()

            # Snapshot compiled source validity & same-device pre-copy digests BEFORE `func` executes.
            pre_src_flag: torch.Tensor | None = None
            pre_copy_arg_flag: torch.Tensor | None = None
            pre_copy_cpu_flag: torch.Tensor | None = None
            pre_dst_writeback_sig: torch.Tensor | None = None
            pre_copy_src_dig: torch.Tensor | None = None
            pre_copy_exp_dst_dig: torch.Tensor | None = None
            pre_copy_cur_dst_sig: torch.Tensor | None = None
            pre_copy_saved_dst_sig: torch.Tensor | None = None
            pre_copy_cur_src_sig: torch.Tensor | None = None
            pre_copy_saved_src_sig: torch.Tensor | None = None
            eager_pre_copy_ok = False
            if is_copy and src is not None:
                src_arg_pre = args[1] if len(args) > 1 else kw.get("src", kw.get("other"))
                src_arg_tagged = isinstance(src_arg_pre, cls) and (
                    getattr(src_arg_pre, "_topk_geometry", None) is not None
                    or getattr(src_arg_pre, "v0_layout", None) is not None
                )
                same_shape = src_arg_tagged and tuple(src_arg_pre.shape) == tuple(src.shape)
                same_dev_same_shape = same_shape and src.device == src_arg_pre.device
                if compiling:
                    cur_dst_sig = _kv_layout_sig(src)
                    cur_dst_uid = _kv_tensor_uid(src)
                    saved_dst_sig = getattr(src, "_kv_layout_sig", None)
                    if saved_dst_sig is None:
                        saved_dst_sig = torch.empty(0, dtype=torch.int64)
                    saved_dst_uid = getattr(src, "_kv_uid", None)
                    if saved_dst_uid is None:
                        saved_dst_uid = torch.empty(0, dtype=torch.int64)
                    prev_wb = getattr(src, "_kv_writeback_sig", None)
                    if prev_wb is None:
                        prev_wb = torch.empty(0, dtype=torch.int64)
                    pre_dst_writeback_sig = _kv_next_writeback_sig(
                        cur_dst_sig, saved_dst_sig, prev_wb, cur_dst_uid, saved_dst_uid
                    )
                    if src_arg_tagged:
                        src_arg_has_dig = bool(getattr(src_arg_pre, "_kv_has_digest", True))
                        cur_src_sig = _kv_layout_sig(src_arg_pre)
                        saved_src_sig = getattr(src_arg_pre, "_kv_layout_sig", None)
                        if saved_src_sig is None:
                            saved_src_sig = torch.empty(0, dtype=torch.int64)
                        pre_copy_cur_dst_sig = cur_dst_sig
                        pre_copy_saved_dst_sig = saved_dst_sig
                        pre_copy_cur_src_sig = cur_src_sig
                        pre_copy_saved_src_sig = saved_src_sig
                        pre_copy_arg_flag = _compile_kv_flag(src_arg_pre, require_digest=src_arg_has_dig)
                        copy_safe_cpu = _kv_copy_safe_flag(
                            cur_dst_sig,
                            pre_dst_writeback_sig,
                            cur_src_sig,
                            int(src.element_size()),
                            int(src_arg_pre.element_size()),
                            _device_int_id(src.device),
                            _device_int_id(src_arg_pre.device),
                        )
                        src_cpu_flag = getattr(src_arg_pre, "_kv_cpu_flag", None)
                        if isinstance(src_cpu_flag, torch.Tensor):
                            pre_copy_cpu_flag = torch.logical_and(src_cpu_flag, copy_safe_cpu)
                        else:
                            pre_copy_cpu_flag = copy_safe_cpu
                        # Keep CPU validity flags host-resident across CPU->CUDA copies (zero H2D scalar copy).
                        if (
                            isinstance(pre_copy_arg_flag, torch.Tensor)
                            and pre_copy_arg_flag.device.type == "cpu"
                            and src.device.type != "cpu"
                        ):
                            pre_copy_cpu_flag = torch.logical_and(pre_copy_cpu_flag, pre_copy_arg_flag)
                            pre_copy_arg_flag = None
                        if same_dev_same_shape and src_arg_has_dig:
                            src_pre_det = src_arg_pre.detach()
                            pre_copy_src_dig = _kv_content_digest(src_pre_det)
                            pre_copy_exp_dst_dig = (
                                pre_copy_src_dig
                                if src_pre_det.dtype == src.dtype
                                else _kv_content_digest(src_pre_det.to(dtype=src.dtype))
                            )
                elif same_shape:
                    # Validate eager `src_arg_pre` freshness BEFORE `copy_()` runs so disjoint views
                    # sharing a storage (whose shared `_version` bumps on `dst.copy_(src)`) validate cleanly!
                    sp = getattr(src_arg_pre, "_kv_data_ptr", None)
                    sv_pre = getattr(src_arg_pre, "_kv_version", None)
                    s_sig = getattr(src_arg_pre, "_kv_layout_sig", None)
                    s_wb = getattr(src_arg_pre, "_kv_writeback_sig", None)
                    s_dig = getattr(src_arg_pre, "_kv_digest", None)
                    src_arg_has_dig = bool(getattr(src_arg_pre, "_kv_has_digest", True))
                    ok_pre = True
                    if not _copy_storage_safe(
                        _kv_layout_sig(src),
                        _kv_layout_sig(src_arg_pre),
                        int(src.element_size()),
                        int(src_arg_pre.element_size()),
                        _device_int_id(src.device),
                        _device_int_id(src_arg_pre.device),
                    ):
                        ok_pre = False
                    elif not _eager_kv_valid_flag_ok(src_arg_pre):
                        ok_pre = False
                    elif sp is not None and sp < 0:
                        ok_pre = False
                    elif not _layout_sig_matches(src_arg_pre, s_sig, s_wb):
                        ok_pre = False
                    elif sp is not None and int(src_arg_pre.data_ptr()) != int(sp):
                        ok_pre = False
                    elif sv_pre is not None and not src_arg_pre.is_inference() and int(src_arg_pre._version) != int(sv_pre):
                        ok_pre = False
                    elif src_arg_has_dig:
                        if s_dig is None or s_dig.numel() != 4:
                            ok_pre = False
                        else:
                            src_pre_det = src_arg_pre.detach()
                            pre_dig = _kv_digest_for_check(src_pre_det)
                            if not bool(torch.all(pre_dig == s_dig.to(device=src_arg_pre.device)).item()):
                                ok_pre = False
                            else:
                                s_inf = getattr(src_arg_pre, "_kv_inf_check", None)
                                if s_inf is not None:
                                    ref_t, saved_dig = s_inf
                                    cur_dig = _inference_tensor_digest(ref_t)
                                    if isinstance(saved_dig, bytes):
                                        ok_pre = (cur_dig == saved_dig)
                                    else:
                                        ok_pre = cur_dig is not None and bool(torch.equal(cur_dig, saved_dig))
                                if ok_pre and same_dev_same_shape:
                                    pre_copy_src_dig = pre_dig
                                    pre_copy_exp_dst_dig = (
                                        pre_dig
                                        if src_pre_det.dtype == src.dtype
                                        else _kv_digest_for_check(src_pre_det.to(dtype=src.dtype))
                                    )
                    eager_pre_copy_ok = ok_pre
            elif (
                compiling
                and not is_inplace_mut
                and src is not None
                and (
                    func in _KV_SHAPE_PRESERVING_OPS
                    or func in _KV_VIEW_OPS
                    or func in _KV_TRANSPOSE_OPS
                    or func in _KV_PERMUTE_OPS
                )
                and (
                    getattr(src, "_topk_geometry", None) is not None
                    or getattr(src, "v0_layout", None) is not None
                )
            ):
                pre_src_flag = _compile_kv_flag(src, require_digest=bool(getattr(src, "_kv_has_digest", True)))

            res = func(*args, **kw)

            # Invalidate any `_TaggedKVTensor` written via `out=...`.
            out_kw = kw.get("out")
            if out_kw is not None:
                out_items = out_kw if isinstance(out_kw, (tuple, list)) else (out_kw,)
                for item in out_items:
                    if isinstance(item, cls):
                        _invalidate_kv_meta(item)

            # Handle `dst.copy_(src)` in-place: bump `dst`'s shared epoch box to invalidate all
            # pre-existing aliases/views, then adopt `src` provenance ONLY if `src` is fresh & canonical.
            if is_copy and src is not None:
                src_arg = args[1] if len(args) > 1 else kw.get("src", kw.get("other"))
                can_adopt = False
                eager_post_dst_dig: torch.Tensor | None = None
                if isinstance(src_arg, cls) and tuple(src_arg.shape) == tuple(src.shape):
                    src_box = getattr(src_arg, "_kv_epoch_box", None)
                    src_ep = getattr(src_arg, "_kv_my_epoch", 0)
                    ep_ok = (src_box is None) or (src_ep >= 0 and src_box[0] == src_ep)
                    sv = getattr(src_arg, "_kv_version", None)
                    sv_ok = (
                        not getattr(src_arg, "_kv_invalidated", False)
                        and ep_ok
                        and not (sv is not None and sv < 0)
                    )
                    if sv_ok and not compiling:
                        if not eager_pre_copy_ok:
                            sv_ok = False
                        elif pre_copy_src_dig is not None and pre_copy_exp_dst_dig is not None:
                            post_src_dig = _kv_digest_for_check(src_arg)
                            eager_post_dst_dig = _kv_digest_for_check(src)
                            if not bool(torch.all(post_src_dig == pre_copy_src_dig).item()) or not bool(
                                torch.all(eager_post_dst_dig == pre_copy_exp_dst_dig).item()
                            ):
                                sv_ok = False
                    src_perm = getattr(src_arg, "_axis_perm", None)
                    src_orig = getattr(src_arg, "_orig_shape", None)
                    src_geom = getattr(src_arg, "_topk_geometry", None)
                    src_layout = getattr(src_arg, "v0_layout", None)
                    if (
                        sv_ok
                        and src_perm is None
                        and (src_orig is None or tuple(src_orig) == tuple(src_arg.shape))
                        and (src_geom is not None or src_layout is not None)
                    ):
                        can_adopt = True
                if can_adopt:
                    assert isinstance(src_arg, cls)
                    src_arg_has_dig = bool(getattr(src_arg, "_kv_has_digest", True))
                    dst_box = getattr(src, "_kv_epoch_box", None)
                    if dst_box is not None:
                        dst_box[0] += 1
                        src._kv_my_epoch = dst_box[0]
                    else:
                        src._kv_epoch_box = [0]
                        src._kv_my_epoch = 0
                    src._topk_geometry = getattr(src_arg, "_topk_geometry", None)
                    src.v0_layout = getattr(src_arg, "v0_layout", None)
                    src._orig_shape = getattr(src_arg, "_orig_shape", None)
                    src._axis_perm = None
                    src._kv_invalidated = False
                    src._kv_has_digest = src_arg_has_dig
                    src._kv_layout_sig = _kv_layout_sig(src)
                    post_dst_dig: torch.Tensor | None = None
                    if src_arg_has_dig:
                        post_dst_dig = (
                            eager_post_dst_dig
                            if (not compiling and eager_post_dst_dig is not None)
                            else _kv_content_digest(src)
                        )
                    src._kv_digest = post_dst_dig
                    if compiling:
                        # `_kv_content_digest` produces a device-resident 256-bit raw-bit digest
                        # (zero host sync), while `_kv_writeback_sig` tracks AOT writeback versions,
                        # `_kv_cpu_flag` tracks CPU-side safety flags (zero H2D copy), and
                        # `preserved_ok` verifies content preservation across shared-memory mappings.
                        src._kv_writeback_sig = pre_dst_writeback_sig
                        src._kv_uid = _kv_tensor_uid(src)
                        src._kv_version = None
                        src._kv_data_ptr = None
                        src._kv_storage_pin = None
                        src._kv_inf_check = None
                        valid_flag = pre_copy_arg_flag
                        if (
                            src_arg_has_dig
                            and pre_copy_src_dig is not None
                            and pre_copy_cur_dst_sig is not None
                            and pre_copy_saved_dst_sig is not None
                            and pre_copy_cur_src_sig is not None
                            and pre_copy_saved_src_sig is not None
                        ):
                            saved_src_dig = getattr(src_arg, "_kv_digest", None)
                            prev_src_vf = getattr(src_arg, "_kv_valid_flag", None)
                            if (
                                isinstance(saved_src_dig, torch.Tensor)
                                and saved_src_dig.numel() == 4
                                and not (isinstance(prev_src_vf, bool) and not prev_src_vf)
                            ):
                                synth_ok = _kv_synth_base_flag(
                                    pre_copy_cur_src_sig,
                                    pre_copy_saved_src_sig,
                                    pre_copy_cur_dst_sig,
                                    pre_copy_saved_dst_sig,
                                    src._kv_layout_sig,
                                    pre_copy_src_dig,
                                    saved_src_dig,
                                )
                                if isinstance(prev_src_vf, torch.Tensor) and prev_src_vf.device == synth_ok.device:
                                    synth_ok = torch.logical_and(synth_ok, prev_src_vf)
                                elif isinstance(prev_src_vf, torch.Tensor):
                                    synth_ok = torch.zeros((), dtype=torch.bool, device=synth_ok.device)
                                valid_flag = (
                                    synth_ok
                                    if valid_flag is None
                                    else torch.logical_or(valid_flag, synth_ok)
                                )
                        if (
                            src_arg_has_dig
                            and post_dst_dig is not None
                            and pre_copy_src_dig is not None
                            and pre_copy_exp_dst_dig is not None
                        ):
                            post_src_dig_c = _kv_content_digest_after(src_arg.detach(), src.detach())
                            preserved_ok = torch.logical_and(
                                torch.all(post_dst_dig == pre_copy_exp_dst_dig),
                                torch.all(post_src_dig_c == pre_copy_src_dig),
                            )
                            valid_flag = (
                                preserved_ok
                                if valid_flag is None
                                else torch.logical_and(valid_flag, preserved_ok)
                            )
                        src._kv_valid_flag = valid_flag
                        src._kv_cpu_flag = pre_copy_cpu_flag
                    else:
                        src._kv_writeback_sig = None
                        src._kv_uid = None
                        src._kv_version = None if src.is_inference() else int(src._version)
                        src._kv_data_ptr = int(src.data_ptr())
                        src._kv_storage_pin = src.untyped_storage()
                        src._kv_valid_flag = None
                        src._kv_cpu_flag = None
                        if src_arg_has_dig and src.is_inference():
                            raw_ref = src.as_subclass(torch.Tensor).detach()
                            src._kv_inf_check = (raw_ref, _inference_tensor_digest(raw_ref))
                        else:
                            src._kv_inf_check = None
                else:
                    _invalidate_kv_meta(src)
                return src

            # Unconditionally clear provenance on all other in-place mutating ops.
            if is_inplace_mut and src is not None:
                _invalidate_kv_meta(src)
                return src if res is src else res

            if not isinstance(res, torch.Tensor) or src is None:
                return res

            # Never propagate provenance from a tensor whose metadata was already invalidated!
            if getattr(src, "_kv_invalidated", False):
                return res.as_subclass(torch.Tensor) if (not compiling and isinstance(res, cls)) else res
            src_box = getattr(src, "_kv_epoch_box", None)
            src_ep = getattr(src, "_kv_my_epoch", 0)
            if src_box is not None and (src_ep < 0 or src_box[0] != src_ep):
                return res.as_subclass(torch.Tensor) if (not compiling and isinstance(res, cls)) else res
            src_ver = getattr(src, "_kv_version", None)
            if src_ver is not None and src_ver < 0:
                return res.as_subclass(torch.Tensor) if (not compiling and isinstance(res, cls)) else res
            if not compiling:
                if not _eager_kv_valid_flag_ok(src):
                    return res.as_subclass(torch.Tensor) if isinstance(res, cls) else res
                src_ptr = getattr(src, "_kv_data_ptr", None)
                if src_ptr is not None and src_ptr < 0:
                    return res.as_subclass(torch.Tensor) if isinstance(res, cls) else res
                s_sig = getattr(src, "_kv_layout_sig", None)
                s_wb = getattr(src, "_kv_writeback_sig", None)
                if not _layout_sig_matches(src, s_sig, s_wb):
                    return res.as_subclass(torch.Tensor) if isinstance(res, cls) else res
                if src_ptr is not None and int(src.data_ptr()) != int(src_ptr):
                    return res.as_subclass(torch.Tensor) if isinstance(res, cls) else res
                if src_ver is not None and not src.is_inference() and int(src._version) != int(src_ver):
                    return res.as_subclass(torch.Tensor) if isinstance(res, cls) else res
                src_has_dig = bool(getattr(src, "_kv_has_digest", True))
                if src_has_dig:
                    s_dig = getattr(src, "_kv_digest", None)
                    if s_dig is None or s_dig.numel() != 4:
                        return res.as_subclass(torch.Tensor) if isinstance(res, cls) else res
                    if not bool(torch.all(_kv_digest_for_check(src) == s_dig.to(device=src.device)).item()):
                        return res.as_subclass(torch.Tensor) if isinstance(res, cls) else res
                    s_inf = getattr(src, "_kv_inf_check", None)
                    if s_inf is not None:
                        ref_t, saved_dig = s_inf
                        cur_dig = _inference_tensor_digest(ref_t)
                        if isinstance(saved_dig, bytes):
                            if cur_dig != saved_dig:
                                return res.as_subclass(torch.Tensor) if isinstance(res, cls) else res
                        elif cur_dig is None or not bool(torch.equal(cur_dig, saved_dig)):
                            return res.as_subclass(torch.Tensor) if isinstance(res, cls) else res

            geom = getattr(src, "_topk_geometry", None)
            layout = getattr(src, "v0_layout", None)
            if geom is None and layout is None:
                return res
            orig_shape = getattr(src, "_orig_shape", None)
            perm = getattr(src, "_axis_perm", None)
            ndim = src.ndim
            src_has_dig = bool(getattr(src, "_kv_has_digest", True))

            def _attach_meta(
                out_t: torch.Tensor,
                *,
                o_orig_shape: tuple[int, ...] | None,
                o_perm: tuple[int, ...] | None,
                shares_epoch: bool,
                check_wb_alias: bool,
                op_kind: int = 0,
                arg0: int = 0,
                arg1: int = 0,
                perm_dims: list[int] | None = None,
            ) -> "_TaggedKVTensor":
                out = out_t.as_subclass(cls)
                out._topk_geometry = geom
                out.v0_layout = layout
                out._orig_shape = o_orig_shape
                out._axis_perm = o_perm
                out._kv_invalidated = False
                out._kv_has_digest = src_has_dig
                out._kv_digest = _kv_content_digest(out_t) if src_has_dig else None
                out._kv_layout_sig = _kv_layout_sig(out_t)
                out._kv_writeback_sig = None
                if compiling:
                    if shares_epoch:
                        out._kv_epoch_box = src_box if src_box is not None else [0]
                        out._kv_my_epoch = out._kv_epoch_box[0]
                    else:
                        out._kv_epoch_box = [0]
                        out._kv_my_epoch = 0
                    if check_wb_alias:
                        src_wb = getattr(src, "_kv_writeback_sig", None)
                        if src_wb is not None and src_wb.numel() >= 6:
                            src_saved_s = getattr(src, "_kv_layout_sig", None)
                            if src_saved_s is None:
                                src_saved_s = torch.empty(0, dtype=torch.int64)
                            out._kv_writeback_sig = _kv_alias_writeback_sig(
                                out._kv_layout_sig,
                                src_saved_s,
                                src_wb,
                                int(op_kind),
                                int(arg0),
                                int(arg1),
                                list(perm_dims) if perm_dims is not None else [],
                            )
                    # `_kv_layout_sig` captures the exact runtime `_version` (e.g. `1` for autograd.Function outputs).
                    out._kv_version = None
                    out._kv_data_ptr = None
                    out._kv_storage_pin = None
                    out._kv_inf_check = None
                    out_vflag = pre_src_flag
                    out_cflag = getattr(src, "_kv_cpu_flag", None)
                    if (
                        isinstance(out_vflag, torch.Tensor)
                        and out_vflag.device.type == "cpu"
                        and out_t.device.type != "cpu"
                    ):
                        out_cflag = (
                            torch.logical_and(out_cflag, out_vflag)
                            if isinstance(out_cflag, torch.Tensor)
                            else out_vflag
                        )
                        out_vflag = None
                    out._kv_valid_flag = out_vflag
                    out._kv_cpu_flag = out_cflag
                    out._kv_uid = None
                else:
                    same_stor = int(out_t.untyped_storage().data_ptr()) == int(src.untyped_storage().data_ptr())
                    if same_stor and src_box is not None:
                        out._kv_epoch_box = src_box
                        out._kv_my_epoch = src_box[0]
                    else:
                        out._kv_epoch_box = [0]
                        out._kv_my_epoch = 0
                    out._kv_storage_pin = out_t.untyped_storage()
                    out._kv_version = None if out.is_inference() else int(out._version)
                    out._kv_data_ptr = int(out.data_ptr())
                    out._kv_valid_flag = None
                    out._kv_cpu_flag = None
                    out._kv_uid = None
                    if out.is_inference() and src_has_dig:
                        if same_stor and getattr(src, "_kv_inf_check", None) is not None:
                            out._kv_inf_check = getattr(src, "_kv_inf_check", None)
                        else:
                            raw_ref = out_t.detach()
                            out._kv_inf_check = (raw_ref, _inference_tensor_digest(raw_ref))
                    else:
                        out._kv_inf_check = None
                return out

            if func in _KV_SHAPE_PRESERVING_OPS and tuple(res.shape) == tuple(src.shape):
                if func in (torch.Tensor.clone, torch.clone):
                    shares_ep = False
                    check_wb = False
                elif func in (torch.Tensor.detach, torch.detach, torch.Tensor.requires_grad_):
                    shares_ep = True
                    check_wb = True
                elif func is torch.Tensor.contiguous:
                    mf_c = kw.get("memory_format", args[1] if len(args) > 1 else torch.contiguous_format)
                    shares_ep = bool(src.is_contiguous(memory_format=mf_c))
                    check_wb = True
                else:
                    # `.to(...)` / `.type(...)` / `.float()` / `.double()` / `.half()` / `.bfloat16()` /
                    # `.cpu()` / `.cuda()` / `.type_as(...)`: only aliases when dtype, device, copy=False,
                    # and requested memory_format all already match `src`.
                    copy_req = bool(kw.get("copy", False))
                    if not copy_req and func is torch.Tensor.to:
                        if len(args) >= 4 and isinstance(args[1], (torch.dtype, torch.Tensor)):
                            copy_req = bool(args[3])
                        elif len(args) >= 5:
                            copy_req = bool(args[4])
                    mf_to = kw.get("memory_format", torch.preserve_format)
                    mf_ok = (
                        mf_to is None
                        or mf_to == torch.preserve_format
                        or bool(src.is_contiguous(memory_format=mf_to))
                    )
                    shares_ep = (
                        res.dtype == src.dtype
                        and res.device == src.device
                        and (not copy_req)
                        and mf_ok
                    )
                    check_wb = True
                return _attach_meta(
                    res,
                    o_orig_shape=orig_shape,
                    o_perm=perm,
                    shares_epoch=shares_ep,
                    check_wb_alias=check_wb,
                    op_kind=0,
                )

            if func in _KV_VIEW_OPS:
                o_orig = orig_shape if orig_shape is not None else tuple(src.shape)
                # Viewing/reshaping while transposed scrambles axis order permanently.
                o_perm = None if perm is None else (-1,)
                if func is torch.Tensor.view:
                    shares_ep_v = True
                elif tuple(res.shape) == tuple(src.shape) or bool(src.is_contiguous()):
                    shares_ep_v = True
                elif all(not isinstance(x, torch.SymInt) for x in (*src.shape, *src.stride(), *res.shape)):
                    try:
                        _m_view = torch.empty_strided(
                            tuple(int(x) for x in src.shape),
                            tuple(int(x) for x in src.stride()),
                            device="meta",
                        )
                        _m_view.view(tuple(int(x) for x in res.shape))
                        shares_ep_v = True
                    except RuntimeError:
                        shares_ep_v = False
                else:
                    shares_ep_v = True
                return _attach_meta(
                    res,
                    o_orig_shape=o_orig,
                    o_perm=o_perm,
                    shares_epoch=shares_ep_v,
                    check_wb_alias=True,
                    op_kind=1,
                )

            if func in _KV_TRANSPOSE_OPS and res.ndim == ndim:
                d0 = kw.get("dim0", kw.get("axis0", args[1] if len(args) > 1 else None))
                d1 = kw.get("dim1", kw.get("axis1", args[2] if len(args) > 2 else None))
                if d0 is not None and d1 is not None:
                    i0 = int(d0) % ndim
                    i1 = int(d1) % ndim
                    if perm == (-1,):
                        new_perm: tuple[int, ...] | None = (-1,)
                    else:
                        cur = list(range(ndim)) if perm is None else list(perm)
                        cur[i0], cur[i1] = cur[i1], cur[i0]
                        new_perm = None if tuple(cur) == tuple(range(ndim)) else tuple(cur)
                    return _attach_meta(
                        res,
                        o_orig_shape=orig_shape,
                        o_perm=new_perm,
                        shares_epoch=True,
                        check_wb_alias=True,
                        op_kind=2,
                        arg0=i0,
                        arg1=i1,
                    )

            if func in _KV_PERMUTE_OPS and res.ndim == ndim:
                if "dims" in kw:
                    dims_arg = kw["dims"]
                elif len(args) == 2 and isinstance(args[1], (tuple, list)):
                    dims_arg = args[1]
                else:
                    dims_arg = args[1:]
                if len(dims_arg) == ndim:
                    perm_list = [int(d) % ndim for d in dims_arg]
                    if perm == (-1,):
                        new_perm = (-1,)
                    else:
                        cur = list(range(ndim)) if perm is None else list(perm)
                        composed = tuple(cur[p] for p in perm_list)
                        new_perm = None if composed == tuple(range(ndim)) else composed
                    return _attach_meta(
                        res,
                        o_orig_shape=orig_shape,
                        o_perm=new_perm,
                        shares_epoch=True,
                        check_wb_alias=True,
                        op_kind=3,
                        perm_dims=perm_list,
                    )

            return res


def _tag_kv_tensor(
    t: torch.Tensor,
    *,
    geometry: tuple[Any, ...] | None,
    layout: str | None,
    orig_shape: tuple[int, ...] | None = None,
    axis_perm: tuple[int, ...] | None = None,
    compute_digest: bool = True,
) -> _TaggedKVTensor:
    with torch._C.DisableTorchFunctionSubclass():
        compiling = torch.compiler.is_compiling()
        if compiling and isinstance(t, _TaggedKVTensor):
            # Avoid calling `.as_subclass(_TaggedKVTensor)` on an existing `_TaggedKVTensor`
            # inside Dynamo (triggers TensorWithTFOverrideVariable double-wrap TypeError).
            if (
                getattr(t, "_topk_geometry", None) == geometry
                and getattr(t, "v0_layout", None) == layout
                and getattr(t, "_axis_perm", None) == axis_perm
                and bool(getattr(t, "_kv_has_digest", True)) == bool(compute_digest)
                and not getattr(t, "_kv_invalidated", False)
            ):
                return t
        tagged = t.as_subclass(_TaggedKVTensor)
        tagged._topk_geometry = geometry
        tagged.v0_layout = layout
        tagged._orig_shape = tuple(t.shape) if orig_shape is None else orig_shape
        tagged._axis_perm = axis_perm
        tagged._kv_invalidated = False
        tagged._kv_epoch_box = [0]
        tagged._kv_my_epoch = 0
        tagged._kv_valid_flag = None
        tagged._kv_cpu_flag = None
        tagged._kv_uid = None
        tagged._kv_has_digest = bool(compute_digest)
        tagged._kv_digest = _kv_content_digest(t) if compute_digest else None
        tagged._kv_layout_sig = _kv_layout_sig(t)
        tagged._kv_writeback_sig = None
        if compiling:
            # `_kv_layout_sig` captures exact runtime `_version` (works for both 0 and autograd.Function 1).
            tagged._kv_version = None
            tagged._kv_data_ptr = None
            tagged._kv_storage_pin = None
            tagged._kv_inf_check = None
        else:
            tagged._kv_version = None if tagged.is_inference() else int(tagged._version)
            tagged._kv_data_ptr = int(tagged.data_ptr())
            tagged._kv_storage_pin = t.untyped_storage()
            if compute_digest and tagged.is_inference():
                raw_ref = t.detach()
                tagged._kv_inf_check = (raw_ref, _inference_tensor_digest(raw_ref))
            else:
                tagged._kv_inf_check = None
        return tagged


def _unwrap_kv_tensor(t: torch.Tensor | None) -> torch.Tensor | None:
    if isinstance(t, _TaggedKVTensor):
        if torch.compiler.is_compiling():
            return t
        return t.as_subclass(torch.Tensor)
    return t


def _check_canonical_kv_provenance(
    t: torch.Tensor | None,
    *,
    label: str,
    require_digest: bool = True,
) -> None:
    if t is None:
        return
    if isinstance(t, _TaggedKVTensor) and not _kv_provenance_fresh(
        t, enforce_compile_runtime=False, require_digest=require_digest
    ):
        return
    perm = getattr(t, "_axis_perm", None)
    orig_shape = getattr(t, "_orig_shape", None)
    if perm is not None or (orig_shape is not None and tuple(t.shape) != tuple(orig_shape)):
        raise ValueError(
            f"{label} layout was transformed out of canonical [B, L_kv, H_kv, D] order "
            f"(shape={tuple(t.shape)}, orig_shape={orig_shape}, axis_perm={perm})"
        )


class FlashAttention3D(nn.Module, _RoPECacheMixin):
    """B300-optimized 3D Self-Attention with optional 3D-RoPE / 2D-Spatial-RoPE / NoPE,
    per-head RMSNorm QK-Norm, GQA, CLA-2 KV sharing, ResFormer value residual,
    FOV-normalized spatial RoPE, and register-prefix support.

    Accepts `[B, T, H, W, C_in]` (or `[B, L, C_in]` with optional `grid_thw=(T, H, W)` when
    `use_3d_rope=True`, and optional `n_prefix_tokens` for unrotated register tokens)
    and returns the same spatial layout (`[..., d_model]` when `use_out_proj=True` or
    `[..., d_attn]` when `use_out_proj=False`). When `return_kv=True`, returns
    `(out, (k_normed_roped, v_eff))`.
    """

    def __init__(
        self,
        d_model: int,
        *,
        d_in: int | None = None,
        use_out_proj: bool = True,
        has_kv_proj: bool = True,
        n_heads: int | None = None,
        n_kv_heads: int | None = None,
        head_dim: int | None = 128,
        qk_norm: bool = True,
        use_v_rmsnorm: bool = False,
        use_3d_rope: bool = True,
        temporal_rope: bool = True,
        rope_mode: str | None = None,
        rope_dims: tuple[int, int, int] | None = None,
        rope_theta: float = 10000.0,
        temporal_theta: float | None = None,
        default_grid_thw: tuple[int, int, int] | None = (8, 32, 32),
        fov_norm_rope: bool = False,
        rope_ref_hw: tuple[int, int] | None = None,
        is_causal: bool = False,
        rms_norm_eps: float = 1e-6,
        backend: str = "auto",
        asym_kv_pool: bool = False,
        asym_kv_stride: int = 2,
        asym_kv_min_hw: int = 24,
        asym_kv_topk_k: int = 0,
        asym_kv_v0_resid_mode: str = "parent_gather",
        use_fp8_sdpa: bool = False,
        fp8_sdpa_allow_asym_t8: bool = False,
        fp8_sdpa_ds_scale_coef: float = 0.25,
        use_s15_fp8_sdpa: bool = True,
        s15_use_delayed_amax: bool = True,
        s15_headrooms: tuple[float, float, float, float] = DEFAULT_S15_HEADROOMS,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_in = self.d_model if d_in is None else int(d_in)
        self.use_out_proj = bool(use_out_proj)
        self.has_kv_proj = bool(has_kv_proj)
        if n_heads is None:
            if head_dim is None:
                head_dim = 128 if d_model % 128 == 0 else 64
            if d_model % head_dim != 0:
                raise ValueError(f"d_model={d_model} not divisible by head_dim={head_dim}")
            n_heads = d_model // head_dim
        else:
            if head_dim is None:
                if d_model % n_heads != 0:
                    raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
                head_dim = d_model // n_heads

        if rope_mode is not None:
            if rope_mode not in ("3d", "2d_spatial", "none"):
                raise ValueError(f"Unsupported rope_mode={rope_mode!r}; choose '3d', '2d_spatial', or 'none'")
            eff_rope_mode = rope_mode
            eff_use_rope = rope_mode != "none"
            eff_temporal_rope = rope_mode == "3d"
        else:
            eff_use_rope = bool(use_3d_rope)
            eff_temporal_rope = bool(temporal_rope) if eff_use_rope else False
            eff_rope_mode = "none" if not eff_use_rope else ("3d" if eff_temporal_rope else "2d_spatial")

        self.n_heads = int(n_heads)
        self.n_kv_heads = self.n_heads if n_kv_heads is None else int(n_kv_heads)
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads={self.n_heads} must be divisible by n_kv_heads={self.n_kv_heads}")
        self.head_dim = int(head_dim)
        self.d_attn = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.enable_gqa = self.n_kv_heads != self.n_heads
        self.use_qk_norm = bool(qk_norm)
        self.use_v_rmsnorm = bool(use_v_rmsnorm)
        self.use_3d_rope = eff_use_rope
        self.temporal_rope = eff_temporal_rope
        self.rope_mode = eff_rope_mode
        self.is_causal = bool(is_causal)
        self.rms_norm_eps = float(rms_norm_eps)
        self.backend = backend
        self.asym_kv_pool = bool(asym_kv_pool)
        self.asym_kv_stride = max(1, int(asym_kv_stride))
        self.asym_kv_min_hw = max(0, int(asym_kv_min_hw))
        self.asym_kv_topk_k = max(0, int(asym_kv_topk_k))
        v0_mode = str(asym_kv_v0_resid_mode or "parent_gather").strip().lower()
        if v0_mode not in ("parent_gather", "exact_gather", "off"):
            raise ValueError(
                f"Unsupported asym_kv_v0_resid_mode={asym_kv_v0_resid_mode!r}; "
                "choose 'parent_gather', 'exact_gather', or 'off'"
            )
        self.asym_kv_v0_resid_mode = v0_mode
        self.use_fp8_sdpa = bool(use_fp8_sdpa)
        self.s15_fp8_sdpa_active = bool(use_s15_fp8_sdpa)
        self._s15_use_delayed_amax = bool(s15_use_delayed_amax)
        self._s15_headrooms: tuple[float, float, float, float] = tuple(float(h) for h in s15_headrooms)
        self._fp8_sdpa_static_ls: frozenset[int] = STATIC_FP8_SDPA_TRAIN_LS
        self._fp8_sdpa_static_kv_ls: frozenset[int] = STATIC_FP8_SDPA_ASYM_KV_LS | (
            {2824} if bool(fp8_sdpa_allow_asym_t8) else set()
        )
        self._fp8_sdpa_ds_scale_coef: float = float(fp8_sdpa_ds_scale_coef)

        # Separate 2D nn.Linear modules for MatrixParamSpec & K-FAC hook parity
        self.wq = nn.Linear(self.d_in, self.d_attn, bias=False)
        self.wk: nn.Linear | None
        self.wv: nn.Linear | None
        if self.has_kv_proj:
            self.wk = nn.Linear(self.d_in, self.kv_dim, bias=False)
            self.wv = nn.Linear(self.d_in, self.kv_dim, bias=False)
        else:
            self.register_module("wk", None)
            self.register_module("wv", None)
        self.wo: nn.Linear | None
        if self.use_out_proj:
            self.wo = nn.Linear(self.d_attn, self.d_model, bias=False)
        else:
            self.register_module("wo", None)

        if self.use_qk_norm:
            self.q_norm_w: nn.Parameter | None = nn.Parameter(torch.ones(self.head_dim))
            self.q_norm_w._no_weight_decay = True  # type: ignore[attr-defined]
            if self.has_kv_proj:
                self.k_norm_w: nn.Parameter | None = nn.Parameter(torch.ones(self.head_dim))
                self.k_norm_w._no_weight_decay = True  # type: ignore[attr-defined]
            else:
                self.register_parameter("k_norm_w", None)
        else:
            self.register_parameter("q_norm_w", None)
            self.register_parameter("k_norm_w", None)

        if self.use_3d_rope:
            self._init_rope_cache(
                self.head_dim,
                rope_dims,
                rope_theta,
                temporal_theta,
                default_grid_thw,
                temporal_rope=self.temporal_rope,
                rope_mode=self.rope_mode,
                fov_norm_rope=fov_norm_rope,
                rope_ref_hw=rope_ref_hw,
            )
        else:
            self.rope_dims = (0, 0, 0)
            self._rope_tables = {}
            self._asym_rope_tables = {}
            self._default_grid_thw = None
            self._fov_norm_rope = bool(fov_norm_rope)
            self._rope_ref_hw = (
                (int(rope_ref_hw[0]), int(rope_ref_hw[1]))
                if rope_ref_hw is not None
                else ((int(default_grid_thw[1]), int(default_grid_thw[2])) if default_grid_thw is not None else None)
            )

    @staticmethod
    def _pool_asym_kv_tokens(
        x_flat: torch.Tensor,
        B: int,
        thw: tuple[int, int, int],
        n_prefix_tokens: int,
        stride: int,
    ) -> torch.Tensor:
        """Keep `[prefix(R), frame t=0 (H*W)]` at full res and `s×s` avg-pool frames `t=1..T-1`."""
        T, H, W = (int(thw[0]), int(thw[1]), int(thw[2]))
        R = int(n_prefix_tokens)
        HW = H * W
        s = max(1, int(stride))
        if T <= 1 or s <= 1:
            return x_flat
        if s == 2 and _HAS_TRITON and x_flat.is_cuda:
            return triton_asym_kv_pool2x2_blc_v1(x_flat, (T, H, W), n_prefix_tokens=R)
        C_in = x_flat.shape[-1]
        prefix_and_t0 = x_flat[:, : R + HW]  # [B, R + H*W, C_in]
        x_rest = x_flat[:, R + HW :]         # [B, (T-1)*H*W, C_in]
        x_rest_4d = x_rest.reshape(B * (T - 1), H, W, C_in).permute(0, 3, 1, 2).contiguous()
        pooled_4d = F.avg_pool2d(
            x_rest_4d,
            kernel_size=s,
            stride=s,
            ceil_mode=True,
            count_include_pad=False,
        )
        H_k, W_k = pooled_4d.shape[-2], pooled_4d.shape[-1]
        pooled_flat = pooled_4d.permute(0, 2, 3, 1).reshape(B, (T - 1) * H_k * W_k, C_in)
        return torch.cat((prefix_and_t0, pooled_flat), dim=1).contiguous()

    @staticmethod
    def _frame_causal_mask(
        thw: tuple[int, int, int], prefix: int, device: torch.device, stride: int = 1, topk: int = 0,
    ) -> torch.Tensor:
        """Frame IDs follow the physical KV order, even when L_kv happens to equal L_q."""
        t, h, w = thw
        pooled = ((h + stride - 1) // stride) * ((w + stride - 1) // stride)
        rest = torch.arange(1, t, device=device)
        first = rest.new_zeros(prefix + h * w)
        q = torch.cat((first, rest.repeat_interleave(h * w)))
        kv = torch.cat((first, rest.repeat_interleave(pooled),
                        rest.repeat_interleave(min(topk, h * w))))
        return (kv[None, :] <= q[:, None])[None, None]

    def asym_topk_causal_mask(
        self, thw: tuple[int, int, int], prefix: int, device: torch.device,
    ) -> torch.Tensor:
        return self._frame_causal_mask(thw, prefix, device, self.asym_kv_stride, self.asym_kv_topk_k)

    def _dense_causal_mask(
        self, thw: tuple[int, int, int] | None, prefix: int, length: int, device: torch.device,
    ) -> torch.Tensor:
        if thw is None:
            return torch.ones(length, length, dtype=torch.bool, device=device).tril()
        return self._frame_causal_mask(thw, prefix, device)

    @staticmethod
    def _restrict_mask(mask: torch.Tensor | None, allowed: torch.Tensor) -> torch.Tensor:
        if mask is None:
            return allowed
        return mask & allowed if mask.dtype == torch.bool else mask.masked_fill(~allowed, -torch.inf)

    def build_asym_kv_topk(
        self,
        x_flat: torch.Tensor,
        salience_map: torch.Tensor,
        B: int,
        thw: tuple[int, int, int],
        n_prefix_tokens: int = 0,
        *,
        k_per_frame: int | None = None,
        stride: int | None = None,
        return_topk_idx: bool = False,
    ) -> (
        tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]
        | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor | None]
    ):
        """Build `AsymKV-TopK` tokens & exact per-batch 3D RoPE (`[B, L_kv - R, D//2]`).

        Pools frames `t=1..T-1` with `stride×stride` avg-pool and appends the top-`K` highest-salience
        full-resolution spatial tokens per frame `t=1..T-1` with their exact `(t, h, w)` RoPE coordinates.
        Accepts `salience_map` shaped `[B, T, H, W]`, `[B, T, H*W]`, `[B, T, 1, H, W]`,
        `[B, T-1, H, W]`, or `[B, T-1, H*W]`.
        When `return_topk_idx=True`, also returns `topk_idx [B, T-1, k_eff]` (`int64` in `[0, H*W)`)
        for `build_v0_asym_topk` `v0_resid` alignment.
        """
        T, H, W = (int(thw[0]), int(thw[1]), int(thw[2]))
        R = int(n_prefix_tokens)
        HW = H * W
        s = self.asym_kv_stride if stride is None else max(1, int(stride))
        k_req = self.asym_kv_topk_k if k_per_frame is None else max(0, int(k_per_frame))
        x_pool = self._pool_asym_kv_tokens(x_flat, B, thw, R, s)
        if T <= 1 or k_req <= 0 or HW == 0:
            kv_cs = self._get_asym_kv_rope(thw, x_flat.device, stride=s, t_offset=0) if self.use_3d_rope else None
            if return_topk_idx:
                return x_pool, kv_cs, None
            return x_pool, kv_cs

        sal = salience_map.detach().float()
        if sal.ndim == 5 and sal.shape[2] == 1:
            sal = sal.squeeze(2)
        if sal.ndim == 4:
            if sal.shape[1] == T:
                sal_rest = sal[:, 1:].reshape(B, T - 1, HW)
            elif sal.shape[1] == T - 1:
                sal_rest = sal.reshape(B, T - 1, HW)
            else:
                raise ValueError(f"salience_map temporal dim {sal.shape[1]} does not match T={T} or T-1={T-1}")
        elif sal.ndim == 3:
            if sal.shape[1] == T:
                sal_rest = sal[:, 1:]
            elif sal.shape[1] == T - 1:
                sal_rest = sal
            else:
                raise ValueError(f"salience_map temporal dim {sal.shape[1]} does not match T={T} or T-1={T-1}")
        else:
            raise ValueError(f"Expected 3D/4D/5D salience_map, got shape {tuple(sal.shape)}")
        if sal_rest.shape != (B, T - 1, HW):
            raise ValueError(f"salience_map shape {tuple(sal_rest.shape)} != expected {(B, T - 1, HW)}")

        k_eff = min(k_req, HW)
        _, topk_idx = torch.topk(sal_rest, k=k_eff, dim=-1, largest=True, sorted=True)  # [B, T-1, k_eff]
        t_bases = (torch.arange(T - 1, device=x_flat.device, dtype=torch.long) * HW).view(1, T - 1, 1)
        flat_tok_idx = (R + HW + t_bases + topk_idx).reshape(B, (T - 1) * k_eff)  # [B, (T-1)*k_eff]
        C_in = x_flat.shape[-1]
        x_topk = torch.gather(x_flat, 1, flat_tok_idx.unsqueeze(-1).expand(-1, -1, C_in))
        x_kv = torch.cat((x_pool, x_topk), dim=1).contiguous()

        kv_cs: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.use_3d_rope:
            cos_base, sin_base = self._get_asym_kv_rope(thw, x_flat.device, stride=s, t_offset=0)
            cos_full, sin_full = self._get_rope(thw, x_flat.device, t_offset=0)
            rope_idx = (HW + t_bases + topk_idx).reshape(B, (T - 1) * k_eff)
            cos_topk = cos_full[rope_idx]  # [B, (T-1)*k_eff, HALF_D]
            sin_topk = sin_full[rope_idx]
            cos_k = torch.cat((cos_base.unsqueeze(0).expand(B, -1, -1), cos_topk), dim=1).contiguous()
            sin_k = torch.cat((sin_base.unsqueeze(0).expand(B, -1, -1), sin_topk), dim=1).contiguous()
            kv_cs = (cos_k, sin_k)
        if return_topk_idx:
            return x_kv, kv_cs, topk_idx
        return x_kv, kv_cs

    def build_v0_asym_topk(
        self,
        v0_resid: torch.Tensor,
        topk_idx: torch.Tensor | None,
        B: int,
        thw: tuple[int, int, int],
        n_prefix_tokens: int = 0,
        *,
        stride: int | None = None,
        mode: str = "parent_gather",
        v0_layout: str | None = None,
        is_causal: bool = False,
        compile_mask_future: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Align ResFormer `v0_resid` to `AsymKV-TopK` `v` shape `[B, L_pool + (T-1)*k_eff, H_v, D]`.

        Handles both the live `2H:2G:4A` pooled-`v0` case (`v0_resid` from Block-2 `AsymKV` has
        shape `[B, L_pool, H_v, D]`, NOT full-res `L_full`!) and unpooled full-res `v0_resid`:
          - `mode="parent_gather"` (default, 0 extra matmul, 0 extra VRAM, `grad_checkpoint` & `S15` safe):
            maps each salient full-res token `(h_tok, w_tok)` in frame `t' = 0..T-2` to its exact
            `s×s` parent token in `v0_pool[:, R + HW + t'*hp_s*wp_s + (h_tok//s)*wp_s + (w_tok//s)]`.
          - `mode="exact_gather"`: when `v0_resid` is full-res (`L_full`), gathers exact unpooled
            salient tokens directly from `v0_resid`; falls back cleanly to `parent_gather` if
            `v0_resid` is already pooled (`L_pool`).
          - `mode="off"`: returns `None` (disables `v0_resid` on TopK blocks).
        """
        _validate_explicit_v0_layout(v0_layout)
        eff_mode = str(mode or "parent_gather").strip().lower()
        if eff_mode == "off":
            return None
        if eff_mode not in ("parent_gather", "exact_gather"):
            raise ValueError(f"Unsupported build_v0_asym_topk mode={mode!r}; choose 'parent_gather', 'exact_gather', or 'off'")

        T, H, W = (int(thw[0]), int(thw[1]), int(thw[2]))
        R = int(n_prefix_tokens)
        HW = H * W
        s = self.asym_kv_stride if stride is None else max(1, int(stride))
        hp_s = (H + s - 1) // s
        wp_s = (W + s - 1) // s
        L_full = R + T * HW
        L_pool = R + HW + max(0, T - 1) * hp_s * wp_s

        B_v, L_v0, H_v, D_v = v0_resid.shape
        if B_v != B:
            raise ValueError(f"v0_resid batch {B_v} != expected B={B}")

        # Validate explicit layout allowlist, canonical provenance, and tag conflicts BEFORE any
        # `topk_idx is None` / empty early return so equal-width packed residuals can NEVER be pooled as dense!
        runtime_causal_mask = bool(is_causal) and torch.compiler.is_compiling() and (compile_mask_future is not None)
        strict_causal = bool(is_causal) and not runtime_causal_mask
        v0_in_digestless = isinstance(v0_resid, _TaggedKVTensor) and not bool(getattr(v0_resid, "_kv_has_digest", True))
        _check_canonical_kv_provenance(v0_resid, label="v0_resid", require_digest=strict_causal)
        geometry, tag_layout, v0_guarded = _read_kv_meta_guarded(v0_resid, require_digest=strict_causal)
        need_noncausal_guard = False
        if strict_causal and isinstance(v0_resid, _TaggedKVTensor) and geometry is None and tag_layout is None:
            raise ValueError(
                f"Causal TopK v0_resid requires verified producer provenance "
                f"(rejected stale or digestless tagged KV tensor, layout={getattr(v0_resid, 'v0_layout', None)!r})"
            )
        if runtime_causal_mask and isinstance(v0_resid, _TaggedKVTensor):
            if (geometry is None and tag_layout is None) or v0_in_digestless:
                need_noncausal_guard = True
            else:
                assert compile_mask_future is not None and v0_guarded is not None
                comb_flag = torch.logical_or(
                    compile_mask_future.all(), _compile_kv_flag(v0_resid, require_digest=True)
                )
                with torch._C.DisableTorchFunctionSubclass():
                    v0_guarded = _guard_kv_tensor(v0_guarded, comb_flag)
        if v0_layout is not None and tag_layout is not None and v0_layout != tag_layout:
            raise ValueError(
                f"Explicit v0_layout={v0_layout!r} conflicts with verified v0_resid layout={tag_layout!r}"
            )
        layout = v0_layout if v0_layout is not None else tag_layout
        if layout not in _VALID_INTERNAL_V0_LAYOUTS:
            raise ValueError(f"Unsupported v0_layout: {layout!r}")
        v0_raw = _unwrap_kv_tensor(v0_guarded)
        assert v0_raw is not None

        if T <= 1 or topk_idx is None or topk_idx.numel() == 0:
            if strict_causal and layout is None and geometry is None:
                raise ValueError("Causal TopK v0_resid requires verified producer geometry or explicit v0_layout")
            if runtime_causal_mask and layout is None and geometry is None:
                need_noncausal_guard = True
            if layout == "packed_topk" or (geometry is not None and geometry[3] > 0):
                raise ValueError("Packed v0_resid cannot be used without matching non-empty TopK indices")
            if geometry is not None and geometry[2] > 1 and geometry[3] == 0:
                if geometry != (thw, R, s, 0):
                    raise ValueError("Pooled v0_resid geometry differs from the current AsymKV layout")
                layout = "asym_pool"
            elif layout == "dense" and geometry is not None:
                if geometry[2] != 1 or geometry[3] != 0 or (geometry[0] is not None and geometry[0] != thw) or geometry[1] != R:
                    raise ValueError("Dense v0_resid geometry differs from the current grid")
            if need_noncausal_guard and compile_mask_future is not None:
                v0_raw = _guard_causal_mask_tensor(v0_raw, compile_mask_future.all())
            if layout == "dense":
                if L_v0 != L_full:
                    raise ValueError(f"Dense v0_resid length {L_v0} != expected {L_full}")
            elif layout == "asym_pool":
                if L_v0 != L_pool:
                    raise ValueError(f"Pooled v0_resid length {L_v0} != expected {L_pool}")
                return v0_raw
            if L_v0 == L_full and L_full != L_pool and s > 1:
                v0_p = self._pool_asym_kv_tokens(v0_raw.reshape(B, L_full, H_v * D_v), B, thw, R, s)
                return v0_p.view(B, L_pool, H_v, D_v)
            if L_v0 != L_pool and L_v0 != L_full:
                raise ValueError(f"v0_resid length L_v0={L_v0} does not match L_pool={L_pool} or L_full={L_full}")
            return v0_raw

        if topk_idx.ndim != 3 or topk_idx.shape[0] != B or topk_idx.shape[1] != (T - 1):
            raise ValueError(f"topk_idx shape {tuple(topk_idx.shape)} != expected {(B, T - 1, 'k_eff')}")
        k_eff = int(topk_idx.shape[2])
        L_topk = L_pool + (T - 1) * k_eff
        if strict_causal and layout is None and geometry is None:
            raise ValueError("Causal TopK v0_resid requires verified producer geometry or explicit v0_layout")
        if runtime_causal_mask and layout is None and geometry is None:
            need_noncausal_guard = True
        if geometry is not None and (geometry[3] or layout == "packed_topk"):
            if geometry != (thw, R, s, self.asym_kv_topk_k) or k_eff != min(geometry[3], HW):
                raise ValueError("Packed v0_resid geometry differs from the current TopK layout")
            layout = "packed_topk"
        elif layout == "packed_topk":
            if strict_causal:
                raise ValueError("Packed causal v0_resid requires verified producer geometry")
            if runtime_causal_mask:
                need_noncausal_guard = True
        elif geometry is not None and geometry[2] > 1 and geometry[3] == 0:
            if geometry != (thw, R, s, 0):
                raise ValueError("Pooled v0_resid geometry differs from the current AsymKV layout")
            layout = "asym_pool"
        elif layout == "dense" and geometry is not None:
            if geometry[2] != 1 or geometry[3] != 0 or (geometry[0] is not None and geometry[0] != thw) or geometry[1] != R:
                raise ValueError("Dense v0_resid geometry differs from the current grid")
        if need_noncausal_guard and compile_mask_future is not None:
            v0_raw = _guard_causal_mask_tensor(v0_raw, compile_mask_future.all())
        out_geom = (thw, R, s, self.asym_kv_topk_k if k_eff == min(self.asym_kv_topk_k, HW) else k_eff)
        tag_digest = bool(strict_causal or (runtime_causal_mask and (not need_noncausal_guard) and (not v0_in_digestless)))
        if layout == "packed_topk":
            if L_v0 != L_topk:
                raise ValueError(f"Packed v0_resid length {L_v0} != expected {L_topk}")
            if (
                not torch.compiler.is_compiling()
                and isinstance(v0_guarded, _TaggedKVTensor)
                and geometry == out_geom
                and tag_layout == "packed_topk"
            ):
                return v0_guarded
            return _tag_kv_tensor(v0_raw, geometry=out_geom, layout="packed_topk", compute_digest=tag_digest)
        if layout == "dense":
            if L_v0 != L_full:
                raise ValueError(f"Dense v0_resid length {L_v0} != expected {L_full}")
        elif layout == "asym_pool":
            if L_v0 != L_pool:
                raise ValueError(f"Pooled v0_resid length {L_v0} != expected {L_pool}")
        elif L_v0 == L_topk and L_v0 != L_full:
            if strict_causal:
                raise ValueError("Causal TopK v0_resid requires verified producer geometry")
            if runtime_causal_mask and compile_mask_future is not None:
                v0_raw = _guard_causal_mask_tensor(v0_raw, compile_mask_future.all())
                tag_digest = False
            return _tag_kv_tensor(v0_raw, geometry=out_geom, layout="packed_topk", compute_digest=tag_digest)

        if L_v0 == L_pool:
            v0_pool = v0_raw
            v0_full: torch.Tensor | None = None
        elif L_v0 == L_full:
            v0_full = v0_raw
            v0_pool = self._pool_asym_kv_tokens(v0_raw.reshape(B, L_full, H_v * D_v), B, thw, R, s).view(
                B, L_pool, H_v, D_v
            )
        else:
            raise ValueError(
                f"v0_resid length L_v0={L_v0} does not match L_pool={L_pool}, L_full={L_full}, or L_topk={L_topk}"
            )

        if eff_mode == "exact_gather" and v0_full is not None:
            t_full_base = (torch.arange(T - 1, device=v0_full.device, dtype=torch.long) * HW).view(1, T - 1, 1)
            gather_idx = (R + HW + t_full_base + topk_idx.to(device=v0_full.device, dtype=torch.long)).reshape(
                B, (T - 1) * k_eff
            )
            v0_topk = torch.gather(v0_full, 1, gather_idx[:, :, None, None].expand(-1, -1, H_v, D_v))
            return _tag_kv_tensor(
                torch.cat((v0_pool, v0_topk), dim=1).contiguous(),
                geometry=out_geom,
                layout="packed_topk",
                compute_digest=tag_digest,
            )

        return _tag_kv_tensor(
            _v0_asym_topk_parent_fwd_v1(v0_pool, topk_idx, T, H, W, R, s),
            geometry=out_geom,
            layout="packed_topk",
            compute_digest=tag_digest,
        )

    def _can_use_s15(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        v0_resid: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        is_causal: bool,
    ) -> bool:
        """Strict static-shape + cooldown + Blackwell guard for native `S15` fused QKV-prep->FP8 SDPA."""
        if not (self.use_fp8_sdpa and self.s15_fp8_sdpa_active):
            return False
        if getattr(self, "_sdpa_override", None) is not None:
            return False
        wo = getattr(self, "wo", None)
        if isinstance(wo, FP8Linear) and not wo.fp8_enabled:
            return False
        if not self.training or not q.is_cuda or self.backend == "pytorch":
            return False
        if attn_mask is not None or is_causal or self.enable_gqa:
            return False
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return False
        B, L_q, H_q, D = q.shape
        if D != 128 or k.shape[0] != B or k.shape[2] != H_q or v.shape != k.shape:
            return False
        L_kv = int(k.shape[1])
        static_ls: frozenset[int] = getattr(self, "_fp8_sdpa_static_ls", STATIC_FP8_SDPA_TRAIN_LS)
        static_kv_ls: frozenset[int] = getattr(self, "_fp8_sdpa_static_kv_ls", STATIC_FP8_SDPA_ASYM_KV_LS)
        if L_q not in static_ls or (L_kv != L_q and L_kv not in static_kv_ls):
            return False
        if v0_resid is not None and v0_resid.shape != v.shape:
            return False
        eff_dt = _resolve_cuda_compute_dtype(q)
        if eff_dt not in (torch.bfloat16, torch.float16):
            return False
        return is_cudnn_fp8_sdpa_available(q.device)

    def _apply_v0_resid(
        self,
        v: torch.Tensor,
        v0_resid: torch.Tensor,
        v_resid_lambda: torch.Tensor | float | None,
        *,
        thw: tuple[int, int, int] | None = None,
        n_prefix_tokens: int = 0,
    ) -> torch.Tensor:
        """Blend ResFormer value residual `v = (1 - lam) * v + lam * v0_resid` (auto-pools if needed)."""
        v0 = v0_resid
        if v0.shape[1] != v.shape[1] and self.asym_kv_pool and thw is not None:
            B_v, L_v0, H_v, D_v = v0.shape
            if L_v0 == int(n_prefix_tokens) + thw[0] * thw[1] * thw[2]:
                v0_flat = v0.reshape(B_v, L_v0, H_v * D_v)
                v0_pooled = self._pool_asym_kv_tokens(v0_flat, B_v, thw, n_prefix_tokens, self.asym_kv_stride)
                v0 = v0_pooled.view(B_v, v0_pooled.shape[1], H_v, D_v)
        if v_resid_lambda is None:
            return (0.5 * v.float() + 0.5 * v0.float()).to(v.dtype)
        if isinstance(v_resid_lambda, torch.Tensor):
            lam = torch.sigmoid(v_resid_lambda.float())
            if lam.ndim == 0:
                lam = lam.view(1, 1, 1, 1)
            elif lam.ndim == 1:
                if lam.shape[0] == self.n_kv_heads:
                    lam = lam.view(1, 1, self.n_kv_heads, 1)
                elif lam.shape[0] == 1:
                    lam = lam.view(1, 1, 1, 1)
                else:
                    raise ValueError(
                        f"v_resid_lambda 1D length {lam.shape[0]} must be 1 or n_kv_heads={self.n_kv_heads}"
                    )
        else:
            lam = torch.sigmoid(
                torch.tensor(float(v_resid_lambda), device=v.device, dtype=torch.float32)
            ).view(1, 1, 1, 1)
        return ((1.0 - lam) * v.float() + lam * v0.float()).to(v.dtype)

    def _can_use_fused_wo_mxfp8(self, attn_bhld: torch.Tensor, M: int) -> bool:
        wo = self.wo
        if not isinstance(wo, FP8Linear) or wo.bias is not None or wo.fp8_cfg.recipe != "mxfp8":
            return False
        if _has_module_hooks(wo):
            return False
        if (self.head_dim % 32 != 0) or (self.d_attn % 32 != 0):
            return False
        return wo._can_use_fp8(attn_bhld, M)

    def _run_sdpa(
        self,
        q_sdpa: torch.Tensor,
        k_sdpa: torch.Tensor,
        v_sdpa: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """Dispatch SDPA via custom `_sdpa_override`, opt-in `cudnn_fp8_sdpa`, or native PyTorch SDPA."""
        sdpa_override = getattr(self, "_sdpa_override", None)
        if sdpa_override is not None:
            return sdpa_override(
                self,
                q_sdpa,
                k_sdpa,
                v_sdpa,
                attn_mask=attn_mask,
                is_causal=is_causal,
                enable_gqa=self.enable_gqa,
            )
        if self.use_fp8_sdpa:
            return _fa3d_cudnn_fp8_sdpa_dispatch(
                self,
                q_sdpa,
                k_sdpa,
                v_sdpa,
                attn_mask=attn_mask,
                is_causal=is_causal,
                enable_gqa=self.enable_gqa,
            )
        return F.scaled_dot_product_attention(
            q_sdpa,
            k_sdpa,
            v_sdpa,
            attn_mask=attn_mask,
            is_causal=is_causal,
            enable_gqa=self.enable_gqa,
        )

    def _run_out_proj(
        self,
        attn_out: torch.Tensor,
        B: int,
        L: int,
        *,
        bhld_wo_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Project SDPA output `attn_out [B, H, L, D]` through `self.wo` with zero-copy MXFP8/NVFP4 when eligible.

        Shared natively by dense `FA3D`, `AsymKV-FA3D`, and `external_kv` paths; falls back seamlessly
        to BF16 `self.wo(...)` on BF16 cooldown & eval with zero Dynamo recompiles.
        """
        if self.wo is None:
            return attn_out.transpose(1, 2).reshape(B, L, self.d_attn)
        if bhld_wo_fn is not None:
            return bhld_wo_fn(attn_out)
        M = B * L
        if self._can_use_fused_wo_mxfp8(attn_out, M):
            target_dtype = _resolve_cuda_compute_dtype(attn_out)
            a_in = (
                attn_out.to(dtype=target_dtype)
                if (attn_out.is_cuda and attn_out.dtype != target_dtype and torch.is_autocast_enabled("cuda"))
                else attn_out
            )
            return fused_bhld_out_proj_mxfp8(a_in, self.wo.weight)
        return self.wo(attn_out.transpose(1, 2).reshape(B, L, self.d_attn))

    def _inspect_causal_attn_mask(
        self,
        attn_mask: torch.Tensor | None,
        *,
        thw: tuple[int, int, int] | None,
        n_prefix_tokens: int,
        L: int,
        L_kv: int,
    ) -> tuple[bool, torch.Tensor | None]:
        """Inspect `attn_mask` per `(batch, head)` slice to detect causal/chronological slices.

        Returns `(any_causal_slice, slice_has_future)` where `slice_has_future` is a bool Tensor
        broadcastable to `attn_mask` (`True` where future frames/tokens remain visible, `False`
        where a slice blocks future frames/tokens). Under `torch.compiler.is_compiling()`,
        returns `any_causal_slice=True` fail-closed while keeping `slice_has_future` graph-break-free.
        """
        if attn_mask is None or attn_mask.ndim < 2 or int(attn_mask.shape[-2]) != int(L):
            return False, None
        if thw is not None and thw[0] > 1:
            first_end = int(n_prefix_tokens) + thw[1] * thw[2]
            if int(attn_mask.shape[-1]) > first_end:
                future = attn_mask[..., int(n_prefix_tokens):first_end, first_end:]
                visible = future if future.dtype == torch.bool else (torch.isfinite(future) & (future > -100.0))
                slice_has_future = visible.any(dim=(-2, -1), keepdim=True)
                if torch.compiler.is_compiling():
                    return True, slice_has_future
                return bool((~slice_has_future).any().item()), slice_has_future
        elif thw is None and int(L) > 1 and int(attn_mask.shape[-1]) == int(L_kv) and int(L_kv) > 1:
            visible = attn_mask if attn_mask.dtype == torch.bool else (torch.isfinite(attn_mask) & (attn_mask > -100.0))
            # Detect BOTH strictly lower-triangular causal masks AND arbitrary block-causal masks
            # (where query 0 cannot attend to the final key while the final query can).
            block_has_future = visible[..., :1, -1:] | (~visible[..., -1:, -1:])
            if int(L_kv) == int(L):
                triu = torch.triu(torch.ones((int(L), int(L)), dtype=torch.bool, device=attn_mask.device), diagonal=1)
                slice_has_future = (visible & triu).any(dim=(-2, -1), keepdim=True) & block_has_future
            else:
                slice_has_future = block_has_future
            if torch.compiler.is_compiling():
                return True, slice_has_future
            return bool((~slice_has_future).any().item()), slice_has_future
        return False, None

    def _validate_v0_resid_layout(
        self,
        v0_resid: torch.Tensor | None,
        *,
        v0_layout: str | None,
        packed_topk: bool,
        causal_flag: bool,
        thw: tuple[int, int, int] | None,
        n_prefix_tokens: int,
        L: int,
        L_kv: int,
        v0_validated_by_forward: bool = False,
        guard_output: bool = False,
        defer_compile_guard: bool = False,
        compile_mask_future: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Shared `v0_resid` layout validation for both `forward()` and fused `_forward_from_qkv()`."""
        _validate_explicit_v0_layout(v0_layout)
        if v0_resid is None:
            return None
        runtime_causal_mask = (
            bool(causal_flag) and torch.compiler.is_compiling() and (compile_mask_future is not None)
        )
        strict_causal = bool(causal_flag) and not runtime_causal_mask
        v0_in_digestless = isinstance(v0_resid, _TaggedKVTensor) and not bool(getattr(v0_resid, "_kv_has_digest", True))
        _check_canonical_kv_provenance(v0_resid, label="v0_resid", require_digest=strict_causal)
        if guard_output:
            v0_geom, tag_layout, v0_guarded = _read_kv_meta_guarded(v0_resid, require_digest=strict_causal)
        else:
            v0_geom, tag_layout = _read_kv_meta(
                v0_resid, enforce_compile_runtime=not defer_compile_guard, require_digest=strict_causal
            )
            v0_guarded = v0_resid
        need_noncausal_guard = False
        if strict_causal and isinstance(v0_resid, _TaggedKVTensor) and v0_geom is None and tag_layout is None:
            raise ValueError(
                f"Causal v0_resid requires verified producer provenance "
                f"(rejected stale or digestless tagged KV tensor, layout={getattr(v0_resid, 'v0_layout', None)!r})"
            )
        if runtime_causal_mask and isinstance(v0_resid, _TaggedKVTensor):
            if (v0_geom is None and tag_layout is None) or v0_in_digestless:
                need_noncausal_guard = True
            elif guard_output:
                assert compile_mask_future is not None and v0_guarded is not None
                comb_flag = torch.logical_or(
                    compile_mask_future.all(), _compile_kv_flag(v0_resid, require_digest=True)
                )
                with torch._C.DisableTorchFunctionSubclass():
                    v0_guarded = _guard_kv_tensor(v0_guarded, comb_flag)
        if v0_layout is not None and tag_layout is not None and v0_layout != tag_layout:
            raise ValueError(
                f"Explicit v0_layout={v0_layout!r} conflicts with verified v0_resid layout={tag_layout!r}"
            )
        v0_eff_layout = v0_layout if v0_layout is not None else tag_layout
        if v0_eff_layout not in _VALID_INTERNAL_V0_LAYOUTS:
            raise ValueError(f"Unsupported v0_layout: {v0_eff_layout!r}")
        if not packed_topk:
            if v0_eff_layout == "packed_topk" or (v0_geom is not None and v0_geom[3] > 0):
                raise ValueError("packed_topk value residual requires active asymmetric TopK attention")
            if L_kv == L and (v0_eff_layout == "asym_pool" or (v0_geom is not None and v0_geom[2] > 1)):
                raise ValueError("asym_pool value residual requires active asymmetric attention")
            if causal_flag and v0_eff_layout is None and v0_geom is None:
                if runtime_causal_mask:
                    need_noncausal_guard = True
                else:
                    raise ValueError("Causal v0_resid requires verified producer layout or geometry")
            if causal_flag and v0_geom is not None and thw is not None and v0_geom[0] is not None:
                if v0_geom[0] != thw or v0_geom[1] != int(n_prefix_tokens):
                    if runtime_causal_mask:
                        need_noncausal_guard = True
                    else:
                        raise ValueError("v0_resid geometry differs from current attention grid")
        elif not v0_validated_by_forward:
            # Direct `_forward_from_qkv(..., packed_topk=True)` entry: validate packed residual provenance!
            if causal_flag:
                if v0_geom is None:
                    if runtime_causal_mask:
                        need_noncausal_guard = True
                    else:
                        raise ValueError("Causal packed_topk v0_resid requires verified producer geometry")
                elif thw is None or v0_geom != (thw, int(n_prefix_tokens), self.asym_kv_stride, self.asym_kv_topk_k):
                    if runtime_causal_mask:
                        need_noncausal_guard = True
                    else:
                        raise ValueError("Packed v0_resid geometry differs from the current TopK layout")
            elif v0_eff_layout in ("dense", "asym_pool"):
                raise ValueError(f"{v0_eff_layout} v0_resid cannot be blended directly into packed_topk values")
        out_v0 = _unwrap_kv_tensor(v0_guarded) if guard_output else v0_guarded
        if need_noncausal_guard and guard_output and out_v0 is not None and compile_mask_future is not None:
            out_v0 = _guard_causal_mask_tensor(out_v0, compile_mask_future.all())
        return out_v0

    def _forward_from_qkv(
        self,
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
        v0_layout: str | None = None,
        v_resid_lambda: torch.Tensor | float | None = None,
        kv_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        bhld_wo_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        salience_map: torch.Tensor | None = None,
        packed_topk: bool = False,
        _v0_validated_by_forward: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Execute post-QKV 3D FlashAttention from pre-projected `[B, L_q, d_attn]` Q and `[B, L_kv, kv_dim]` K, V.

        Shared directly by `forward()` (standard, `AsymKV-FA3D`, & `AsymKV-TopK`) and fused
        `(RMSNorm + 1x MXFP8 QKV)` dispatch in `VOSHybridBlock`.
        When `use_fp8_sdpa=True` and `s15_fp8_sdpa_active=True`, dispatches natively into `S15`
        fused QKV-prep->Direct cuDNN FP8 SDPA (zero BF16 Q/K/V round-trip, zero monkey-patching!).
        """
        _ = salience_map
        _validate_explicit_v0_layout(v0_layout)
        L_kv = k_flat.shape[1]
        causal_flag = self.is_causal if is_causal is None else bool(is_causal)
        any_causal_mask, slice_has_future = (
            (False, None)
            if causal_flag
            else self._inspect_causal_attn_mask(
                attn_mask, thw=thw, n_prefix_tokens=n_prefix_tokens, L=L, L_kv=L_kv
            )
        )
        eff_causal_mask = bool(causal_flag or any_causal_mask)
        runtime_causal_mask = (
            (not causal_flag) and any_causal_mask and torch.compiler.is_compiling() and (slice_has_future is not None)
        )
        v0_in_digestless = isinstance(v0_resid, _TaggedKVTensor) and not bool(getattr(v0_resid, "_kv_has_digest", True))
        if isinstance(k_flat, _TaggedKVTensor) or isinstance(v_flat, _TaggedKVTensor):
            raise ValueError(
                "_forward_from_qkv does not accept tagged external K/V tensors; "
                "use forward(..., external_kv=(k, v)) instead"
            )
        # Enforce physical packed/pooled frame causality on direct `_forward_from_qkv()` calls too!
        rt_kv_guard_flag: torch.Tensor | None = None
        if packed_topk and eff_causal_mask:
            if thw is None or thw[0] <= 1:
                if runtime_causal_mask and slice_has_future is not None:
                    _rt_f = slice_has_future.all()
                    q_flat = _guard_causal_mask_tensor(q_flat, _rt_f)
                    k_flat = _guard_causal_mask_tensor(k_flat, _rt_f)
                    v_flat = _guard_causal_mask_tensor(v_flat, _rt_f)
                    rt_kv_guard_flag = _rt_f
                else:
                    raise ValueError("Packed TopK causal attention requires 3D grid_thw with T > 1")
            else:
                allowed = self.asym_topk_causal_mask(thw, n_prefix_tokens, q_flat.device)
                if allowed.shape[-2:] != (L, L_kv):
                    if runtime_causal_mask and slice_has_future is not None:
                        _rt_f = slice_has_future.all()
                        q_flat = _guard_causal_mask_tensor(q_flat, _rt_f)
                        k_flat = _guard_causal_mask_tensor(k_flat, _rt_f)
                        v_flat = _guard_causal_mask_tensor(v_flat, _rt_f)
                        rt_kv_guard_flag = _rt_f
                    else:
                        raise ValueError(
                            f"Packed TopK KV length {L_kv} disagrees with expected {int(allowed.shape[-1])} for grid {thw}"
                        )
                else:
                    if not causal_flag and slice_has_future is not None:
                        allowed = allowed | slice_has_future
                    attn_mask = self._restrict_mask(attn_mask, allowed)
        elif not packed_topk and L_kv != L and eff_causal_mask:
            if thw is None or thw[0] <= 1:
                if runtime_causal_mask and slice_has_future is not None:
                    _rt_f = slice_has_future.all()
                    q_flat = _guard_causal_mask_tensor(q_flat, _rt_f)
                    k_flat = _guard_causal_mask_tensor(k_flat, _rt_f)
                    v_flat = _guard_causal_mask_tensor(v_flat, _rt_f)
                    rt_kv_guard_flag = _rt_f
                else:
                    raise ValueError(
                        f"Causal FlashAttention3D with unequal L_q={L} and L_kv={L_kv} "
                        f"requires 3D grid_thw with T > 1 (got thw={thw!r})"
                    )
            else:
                allowed = self._frame_causal_mask(thw, n_prefix_tokens, q_flat.device, self.asym_kv_stride)
                if allowed.shape[-2:] != (L, L_kv):
                    if runtime_causal_mask and slice_has_future is not None:
                        _rt_f = slice_has_future.all()
                        q_flat = _guard_causal_mask_tensor(q_flat, _rt_f)
                        k_flat = _guard_causal_mask_tensor(k_flat, _rt_f)
                        v_flat = _guard_causal_mask_tensor(v_flat, _rt_f)
                        rt_kv_guard_flag = _rt_f
                    else:
                        raise ValueError(
                            f"Pooled causal KV length {L_kv} disagrees with expected {int(allowed.shape[-1])} for grid {thw}"
                        )
                else:
                    if not causal_flag and slice_has_future is not None:
                        allowed = allowed | slice_has_future
                    attn_mask = self._restrict_mask(attn_mask, allowed)
        elif not packed_topk and L_kv == L and causal_flag and attn_mask is not None:
            allowed = self._dense_causal_mask(thw, n_prefix_tokens, L, q_flat.device)
            attn_mask = self._restrict_mask(attn_mask, allowed)
        # Validate `v0_resid` layout BEFORE unwrapping so fused QKV entry points cannot bypass checks!
        v0_raw_in = v0_resid
        v0_resid = self._validate_v0_resid_layout(
            v0_resid,
            v0_layout=v0_layout,
            packed_topk=packed_topk,
            causal_flag=eff_causal_mask,
            thw=thw,
            n_prefix_tokens=n_prefix_tokens,
            L=L,
            L_kv=L_kv,
            v0_validated_by_forward=_v0_validated_by_forward,
            guard_output=True,
            compile_mask_future=slice_has_future if runtime_causal_mask else None,
        )
        # If runtime mask/provenance guard was deferred on `v0_resid`, also tie `k_flat`/`v_flat`
        # so `aot_eager` cannot DCE the guard when only returned KV is retained!
        if runtime_causal_mask and v0_raw_in is not None and slice_has_future is not None:
            _v0_rt_f: torch.Tensor | None = None
            if isinstance(v0_raw_in, _TaggedKVTensor):
                v0_g, v0_l = _read_kv_meta(v0_raw_in, enforce_compile_runtime=False, require_digest=False)
                v0_geom_bad = False
                if not packed_topk:
                    if v0_g is not None and thw is not None and v0_g[0] is not None:
                        v0_geom_bad = (v0_g[0] != thw) or (v0_g[1] != int(n_prefix_tokens))
                elif not _v0_validated_by_forward:
                    v0_geom_bad = (
                        v0_g is None
                        or thw is None
                        or v0_g != (thw, int(n_prefix_tokens), self.asym_kv_stride, self.asym_kv_topk_k)
                    )
                if v0_in_digestless or (v0_g is None and v0_l is None) or v0_geom_bad:
                    _v0_rt_f = slice_has_future.all()
                else:
                    _v0_rt_f = torch.logical_or(
                        slice_has_future.all(), _compile_kv_flag(v0_raw_in, require_digest=True)
                    )
            elif v0_layout is None or packed_topk:
                _v0_rt_f = slice_has_future.all()
            if _v0_rt_f is not None:
                k_flat = _guard_causal_mask_tensor(k_flat, _v0_rt_f)
                v_flat = _guard_causal_mask_tensor(v_flat, _v0_rt_f)
                rt_kv_guard_flag = _v0_rt_f if rt_kv_guard_flag is None else torch.logical_and(rt_kv_guard_flag, _v0_rt_f)

        def returned_kv(k_ret: torch.Tensor, v_ret: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # Keep the two-tensor API, preserving producer geometry/layout across safe transforms.
            if thw is not None:
                topk = self.asym_kv_topk_k if packed_topk else 0
                stride = self.asym_kv_stride if (packed_topk or L_kv != L) else 1
                geom: tuple[Any, ...] | None = (thw, n_prefix_tokens, stride, topk)
                layout = "packed_topk" if packed_topk else ("asym_pool" if L_kv != L else "dense")
            else:
                geom = None
                layout = "dense"
            if rt_kv_guard_flag is not None:
                k_ret = _guard_causal_mask_tensor(k_ret, rt_kv_guard_flag)
                v_ret = _guard_causal_mask_tensor(v_ret, rt_kv_guard_flag)
            # Never emit causal digests onto returned KV when a non-causal or compile-deferred call
            # consumed `v0_resid` (prevents stale/digestless V0 aliases from acquiring fresh digests!).
            noncausal_v0_consumed = (
                (v0_raw_in is not None) and (not causal_flag) and ((not any_causal_mask) or runtime_causal_mask)
            )
            if noncausal_v0_consumed:
                k_need_digest = False
                v_need_digest = False
            else:
                causal_eligible = bool(self.is_causal or getattr(self, "_kv_causal_eligible", False))
                k_need_digest = bool(eff_causal_mask or causal_eligible)
                v_need_digest = bool(eff_causal_mask or (causal_eligible and v0_raw_in is None))
            return (
                _tag_kv_tensor(k_ret, geometry=geom, layout=layout, compute_digest=k_need_digest),
                _tag_kv_tensor(v_ret, geometry=geom, layout=layout, compute_digest=v_need_digest),
            )

        use_triton = (self.backend != "pytorch") and _HAS_TRITON and q_flat.is_cuda
        q = q_flat.view(B, L, self.n_heads, self.head_dim)
        k = k_flat.view(B, L_kv, self.n_kv_heads, self.head_dim)
        v = v_flat.view(B, L_kv, self.n_kv_heads, self.head_dim)
        if self.use_v_rmsnorm:
            v = _apply_v_rmsnorm(v, self.rms_norm_eps)

        want_bhld = bool(getattr(self, "_prefer_bhld_prep", False))
        causal_flag = self.is_causal if is_causal is None else bool(is_causal)
        if causal_flag and attn_mask is None and (L != L_kv):
            raise ValueError(
                f"Causal FlashAttention3D without attn_mask requires L_q == L_kv; got L_q={L}, L_kv={L_kv}"
            )
        eff_causal = causal_flag and attn_mask is None and (L == L_kv)
        rope_ok = (not self.use_3d_rope) or (L == L_kv) or (kv_cos_sin is not None)

        if use_triton and rope_ok and self._can_use_s15(
            q, k, v, v0_resid=v0_resid, attn_mask=attn_mask, is_causal=eff_causal
        ):
            q_cos_s: torch.Tensor | None = None
            q_sin_s: torch.Tensor | None = None
            k_cos_s: torch.Tensor | None = None
            k_sin_s: torch.Tensor | None = None
            if self.use_3d_rope:
                assert thw is not None
                q_cos_s, q_sin_s = self._get_rope(thw, q_flat.device, t_offset=0)
                if kv_cos_sin is not None:
                    k_cos_s, k_sin_s = kv_cos_sin
                else:
                    k_cos_s, k_sin_s = q_cos_s, q_sin_s
            use_delayed = bool(getattr(self, "_s15_use_delayed_amax", True))
            ring = _s15_get_or_init_ring(self, q.device) if use_delayed else None
            s15_res = s15_fa3d_qkv_prep_fp8_sdpa(
                q,
                k,
                v,
                q_norm_w=self.q_norm_w if self.use_qk_norm else None,
                k_norm_w=self.k_norm_w if self.use_qk_norm else None,
                cos_q=q_cos_s,
                sin_q=q_sin_s,
                cos_k=k_cos_s,
                sin_k=k_sin_s,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
                amax_ring=ring,
                eps=float(self.rms_norm_eps),
                ds_scale_coef=float(getattr(self, "_fp8_sdpa_ds_scale_coef", 0.25)),
                n_prefix_tokens=int(n_prefix_tokens),
                out_bhld=want_bhld,
                return_kv=bool(return_kv),
                use_delayed_amax=use_delayed,
                headrooms=tuple(getattr(self, "_s15_headrooms", DEFAULT_S15_HEADROOMS)),
            )
            if return_kv:
                attn_out, kv_ret = s15_res
            else:
                attn_out, kv_ret = s15_res, None
            out = self._run_out_proj(attn_out, B, L, bhld_wo_fn=bhld_wo_fn)
            if is_5d:
                assert thw is not None
                out_dim = self.d_model if self.wo is not None else self.d_attn
                out = out.view(B, thw[0], thw[1], thw[2], out_dim)
            if return_kv:
                assert kv_ret is not None
                return out, returned_kv(*kv_ret)
            return out

        can_fused_prep = (
            use_triton
            and rope_ok
            and (q.dtype in (torch.bfloat16, torch.float16, torch.float32))
            and (self.head_dim % 2 == 0)
            and (self.head_dim <= 512)
            and (v0_resid is None or v0_resid.shape == v.shape)
            and (self.use_3d_rope or self.use_qk_norm or v0_resid is not None or want_bhld)
        )

        if can_fused_prep:
            q_cos: torch.Tensor | None = None
            q_sin: torch.Tensor | None = None
            k_cos: torch.Tensor | None = None
            k_sin: torch.Tensor | None = None
            if self.use_3d_rope:
                assert thw is not None
                q_cos, q_sin = self._get_rope(thw, q_flat.device, t_offset=0)
                if kv_cos_sin is not None:
                    k_cos, k_sin = kv_cos_sin
                else:
                    k_cos, k_sin = q_cos, q_sin
            q_p, k_p, v_p = vos_fa3d_qkv_prep_v1(
                q, k, v,
                q_norm_w=self.q_norm_w if self.use_qk_norm else None,
                k_norm_w=self.k_norm_w if self.use_qk_norm else None,
                cos=q_cos,
                sin=q_sin,
                k_cos=k_cos,
                k_sin=k_sin,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
                eps=self.rms_norm_eps,
                n_prefix_tokens=n_prefix_tokens,
                out_bhld=want_bhld,
            )
            if want_bhld:
                q_sdpa, k_sdpa, v_sdpa = q_p, k_p, v_p
                k_ret = k_p.transpose(1, 2) if return_kv else None
                v_ret = v_p.transpose(1, 2) if return_kv else None
            else:
                q_sdpa, k_sdpa, v_sdpa = q_p.transpose(1, 2), k_p.transpose(1, 2), v_p.transpose(1, 2)
                k_ret, v_ret = (k_p, v_p) if return_kv else (None, None)
        else:
            if self.use_3d_rope:
                assert thw is not None
                q_cos, q_sin = self._get_rope(thw, q_flat.device, t_offset=0)
                if kv_cos_sin is not None:
                    k_cos, k_sin = kv_cos_sin
                else:
                    k_cos, k_sin = q_cos, q_sin
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, q_cos, q_sin, self.rms_norm_eps, use_triton, n_prefix_tokens)
                k = _apply_norm_and_3d_rope(k, self.k_norm_w, k_cos, k_sin, self.rms_norm_eps, use_triton, n_prefix_tokens)
            elif self.use_qk_norm:
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, None, None, self.rms_norm_eps, use_triton)
                k = _apply_norm_and_3d_rope(k, self.k_norm_w, None, None, self.rms_norm_eps, use_triton)

            if v0_resid is not None:
                v = self._apply_v0_resid(v, v0_resid, v_resid_lambda, thw=thw, n_prefix_tokens=n_prefix_tokens)

            q_sdpa, k_sdpa, v_sdpa = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            k_ret, v_ret = (k, v) if return_kv else (None, None)

        causal_flag = self.is_causal if is_causal is None else bool(is_causal)
        attn_out = self._run_sdpa(
            q_sdpa,
            k_sdpa,
            v_sdpa,
            attn_mask=attn_mask,
            is_causal=causal_flag and attn_mask is None and (L == L_kv),
        )
        out = self._run_out_proj(attn_out, B, L, bhld_wo_fn=bhld_wo_fn)
        if is_5d:
            assert thw is not None
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.view(B, thw[0], thw[1], thw[2], out_dim)
        if return_kv:
            assert k_ret is not None and v_ret is not None
            return out, returned_kv(k_ret, v_ret)
        return out

    def forward(
        self,
        x: torch.Tensor,
        *,
        grid_thw: tuple[int, int, int] | None = None,
        is_causal: bool | None = None,
        attn_mask: torch.Tensor | None = None,
        n_prefix_tokens: int = 0,
        external_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
        v0_resid: torch.Tensor | None = None,
        v0_layout: str | None = None,
        v_resid_lambda: torch.Tensor | float | None = None,
        salience_map: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        is_5d = x.ndim == 5
        if is_5d:
            if int(n_prefix_tokens) != 0:
                raise ValueError(
                    f"5D input [B, T, H, W, C] cannot specify n_prefix_tokens={n_prefix_tokens} != 0; "
                    "pass flattened 3D [B, n_prefix_tokens + T*H*W, C] with grid_thw=(T, H, W) instead"
                )
            B, T, H, W, C_in = x.shape
            L = T * H * W
            x_flat = x.reshape(B, L, C_in)
            thw: tuple[int, int, int] | None = (T, H, W)
        elif x.ndim == 3:
            B, L, C_in = x.shape
            thw = grid_thw
            if self.use_3d_rope or self.asym_kv_pool:
                if thw is None:
                    raise ValueError(
                        "grid_thw=(T, H, W) is required for 3D input [B, L, C] when use_3d_rope or asym_kv_pool is True"
                    )
                if L != int(n_prefix_tokens) + thw[0] * thw[1] * thw[2]:
                    raise ValueError(
                        f"L={L} does not match n_prefix_tokens={n_prefix_tokens} + grid_thw={thw}"
                    )
            x_flat = x
        else:
            raise ValueError(f"Expected 5D [B, T, H, W, C] or 3D [B, L, C], got {tuple(x.shape)}")
        if C_in != self.d_in:
            raise ValueError(f"Expected input channels C_in={self.d_in}, got {C_in}")

        _validate_explicit_v0_layout(v0_layout)
        causal_req = self.is_causal if is_causal is None else bool(is_causal)
        q_flat = self.wq(x_flat)
        if external_kv is not None:
            use_triton = (self.backend != "pytorch") and _HAS_TRITON and x_flat.is_cuda
            q = q_flat.view(B, L, self.n_heads, self.head_dim)
            k, v = external_kv
            if self.use_3d_rope:
                assert thw is not None
                cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, cos, sin, self.rms_norm_eps, use_triton, n_prefix_tokens)
            elif self.use_qk_norm:
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, None, None, self.rms_norm_eps, use_triton)
            any_causal_mask, slice_has_future = (
                (False, None)
                if causal_req
                else self._inspect_causal_attn_mask(
                    attn_mask, thw=thw, n_prefix_tokens=n_prefix_tokens, L=L, L_kv=int(k.shape[1])
                )
            )
            k_for_sdpa: torch.Tensor = k
            v_for_sdpa: torch.Tensor = v
            ext_ret_guard_flag: torch.Tensor | None = None
            if causal_req or any_causal_mask:
                rt_mask_ext = (
                    (not causal_req) and any_causal_mask and torch.compiler.is_compiling() and (slice_has_future is not None)
                )
                req_dig_ext = not rt_mask_ext
                # Validate BOTH k and v independently (never allow one tagged tensor to stamp
                # provenance onto an untagged peer!).
                _check_canonical_kv_provenance(k, label="external_kv[0]", require_digest=req_dig_ext)
                _check_canonical_kv_provenance(v, label="external_kv[1]", require_digest=req_dig_ext)
                k_geometry, k_layout, k_guarded = _read_kv_meta_guarded(k, require_digest=req_dig_ext)
                v_geometry, v_layout, v_guarded = _read_kv_meta_guarded(v, require_digest=req_dig_ext)
                assert k_guarded is not None and v_guarded is not None
                k_for_sdpa = k_guarded
                v_for_sdpa = v_guarded
                need_ext_noncausal = False
                if rt_mask_ext:
                    assert slice_has_future is not None
                    for _tk, _is_k in ((k, True), (v, False)):
                        if isinstance(_tk, _TaggedKVTensor) and not bool(getattr(_tk, "_kv_has_digest", True)):
                            need_ext_noncausal = True
                        elif isinstance(_tk, _TaggedKVTensor):
                            _cflag = torch.logical_or(
                                slice_has_future.all(), _compile_kv_flag(_tk, require_digest=True)
                            )
                            ext_ret_guard_flag = (
                                _cflag if ext_ret_guard_flag is None else torch.logical_and(ext_ret_guard_flag, _cflag)
                            )
                            with torch._C.DisableTorchFunctionSubclass():
                                if _is_k:
                                    k_for_sdpa = _guard_kv_tensor(k_for_sdpa, _cflag)
                                else:
                                    v_for_sdpa = _guard_kv_tensor(v_for_sdpa, _cflag)
                k_has_meta = (k_geometry is not None) or (k_layout is not None)
                v_has_meta = (v_geometry is not None) or (v_layout is not None)
                if not (k_has_meta and v_has_meta):
                    if rt_mask_ext:
                        need_ext_noncausal = True
                    else:
                        raise ValueError("Causal packed external_kv requires producer geometry on both k and v")
                elif k_geometry != v_geometry:
                    if rt_mask_ext:
                        need_ext_noncausal = True
                    else:
                        raise ValueError("Conflicting external_kv geometry")
                elif k_layout != v_layout:
                    if rt_mask_ext:
                        need_ext_noncausal = True
                    else:
                        raise ValueError("Conflicting external_kv layout")
                if need_ext_noncausal:
                    assert slice_has_future is not None
                    _nc_f = slice_has_future.all()
                    k_for_sdpa = _guard_causal_mask_tensor(_unwrap_kv_tensor(k_for_sdpa), _nc_f)
                    v_for_sdpa = _guard_causal_mask_tensor(_unwrap_kv_tensor(v_for_sdpa), _nc_f)
                    ext_ret_guard_flag = _nc_f
                else:
                    geometry = k_geometry
                    kv_layout = k_layout
                    # Detect dense producer geometry independently of consumer `thw` (U-FV3-99) so a
                    # gridless causal query reusing dense 5D KV preserves strict token causality.
                    is_dense_geom = (
                        geometry is not None
                        and geometry[2] == 1
                        and geometry[3] == 0
                        and kv_layout in (None, "dense")
                    )
                    if geometry is not None and not is_dense_geom:
                        grid, prefix, stride, topk = geometry
                        if grid != thw or prefix != n_prefix_tokens:
                            if rt_mask_ext and slice_has_future is not None:
                                _nc_f = slice_has_future.all()
                                k_for_sdpa = _guard_causal_mask_tensor(_unwrap_kv_tensor(k_for_sdpa), _nc_f)
                                v_for_sdpa = _guard_causal_mask_tensor(_unwrap_kv_tensor(v_for_sdpa), _nc_f)
                                ext_ret_guard_flag = _nc_f
                            else:
                                raise ValueError("Packed external_kv grid or prefix differs from the query")
                        else:
                            allowed = self._frame_causal_mask(grid, prefix, x.device, stride, topk)
                            if allowed.shape[-2:] != (L, k.shape[1]) or k.shape[1] != v.shape[1]:
                                if rt_mask_ext and slice_has_future is not None:
                                    _nc_f = slice_has_future.all()
                                    k_for_sdpa = _guard_causal_mask_tensor(_unwrap_kv_tensor(k_for_sdpa), _nc_f)
                                    v_for_sdpa = _guard_causal_mask_tensor(_unwrap_kv_tensor(v_for_sdpa), _nc_f)
                                    ext_ret_guard_flag = _nc_f
                                else:
                                    raise ValueError("Packed external_kv lengths disagree with producer geometry")
                            else:
                                if not causal_req and slice_has_future is not None:
                                    allowed = allowed | slice_has_future
                                attn_mask = self._restrict_mask(attn_mask, allowed)
                    elif (
                        L != k.shape[1]
                        or L != v.shape[1]
                        or kv_layout in ("packed_topk", "asym_pool")
                        or (not is_dense_geom and kv_layout != "dense")
                    ):
                        if rt_mask_ext and slice_has_future is not None:
                            _nc_f = slice_has_future.all()
                            k_for_sdpa = _guard_causal_mask_tensor(_unwrap_kv_tensor(k_for_sdpa), _nc_f)
                            v_for_sdpa = _guard_causal_mask_tensor(_unwrap_kv_tensor(v_for_sdpa), _nc_f)
                            ext_ret_guard_flag = _nc_f
                        else:
                            # Reject ANY ambiguous untagged causal external_kv (both 5D and gridless!)
                            # so equal-width packed KV can NEVER leak future frames after tag loss.
                            raise ValueError("Causal packed external_kv requires producer geometry")
                    else:
                        if is_dense_geom and thw is not None:
                            grid, prefix, _, _ = geometry
                            if (grid is not None and grid != thw) or prefix != n_prefix_tokens:
                                if rt_mask_ext and slice_has_future is not None:
                                    _nc_f = slice_has_future.all()
                                    k_for_sdpa = _guard_causal_mask_tensor(_unwrap_kv_tensor(k_for_sdpa), _nc_f)
                                    v_for_sdpa = _guard_causal_mask_tensor(_unwrap_kv_tensor(v_for_sdpa), _nc_f)
                                    ext_ret_guard_flag = _nc_f
                                else:
                                    raise ValueError("Dense external_kv grid or prefix differs from the query")
                        if causal_req and attn_mask is not None:
                            allowed = self._dense_causal_mask(thw, n_prefix_tokens, L, x.device)
                            attn_mask = self._restrict_mask(attn_mask, allowed)
            k_raw = _unwrap_kv_tensor(k_for_sdpa)
            v_raw = _unwrap_kv_tensor(v_for_sdpa)
            assert k_raw is not None and v_raw is not None
            attn_out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k_raw.transpose(1, 2),
                v_raw.transpose(1, 2),
                attn_mask=attn_mask,
                is_causal=causal_req and attn_mask is None,
                enable_gqa=self.enable_gqa,
            )
            out = self._run_out_proj(attn_out, B, L)
            if is_5d:
                assert thw is not None
                out_dim = self.d_model if self.wo is not None else self.d_attn
                out = out.view(B, thw[0], thw[1], thw[2], out_dim)
            if return_kv:
                if ext_ret_guard_flag is not None:
                    # Tie returned `(k, v)` to the runtime mask guard so `aot_eager` cannot DCE it
                    # when the caller discards `out` and retains only returned KV! Never emit fresh
                    # digests onto returned KV from a compile-deferred non-causal `external_kv` call.
                    def _guard_ret_ext(orig_t: torch.Tensor) -> torch.Tensor:
                        raw_g = _guard_causal_mask_tensor(_unwrap_kv_tensor(orig_t), ext_ret_guard_flag)
                        if isinstance(orig_t, _TaggedKVTensor) and not getattr(orig_t, "_kv_invalidated", False):
                            return _tag_kv_tensor(
                                raw_g,
                                geometry=getattr(orig_t, "_topk_geometry", None),
                                layout=getattr(orig_t, "v0_layout", None),
                                orig_shape=getattr(orig_t, "_orig_shape", None),
                                axis_perm=getattr(orig_t, "_axis_perm", None),
                                compute_digest=False,
                            )
                        return raw_g

                    return out, (_guard_ret_ext(k), _guard_ret_ext(v))
                return out, (k, v)
            return out

        if self.wk is None or self.wv is None:
            raise ValueError("external_kv=(k, v) is required when has_kv_proj=False")

        # AsymKV-FA3D: full Q everywhere, full K/V on prefix + t=0 prompt, 2x2 pooled K/V on t>0
        # Guard min(H, W) >= asym_kv_min_hw (df2661a: default 24 prevents 256^2 16x16 -> 8x8 collapse!)
        # Top-K constructs a packed causal mask below. Other asymmetric paths
        # still require an explicit mask for causal attention.
        use_asym = (
            self.asym_kv_pool
            and self.asym_kv_stride > 1
            and thw is not None
            and thw[0] > 1
            and min(thw[1], thw[2]) >= self.asym_kv_min_hw
            and not (causal_req and attn_mask is None
                     and (self.asym_kv_topk_k <= 0 or salience_map is None))
        )
        kv_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None
        use_topk = self.asym_kv_topk_k > 0 and salience_map is not None
        if use_asym:
            assert thw is not None
            s = self.asym_kv_stride
            H_k = (thw[1] + s - 1) // s
            W_k = (thw[2] + s - 1) // s
            k_eff = min(self.asym_kv_topk_k, thw[1] * thw[2]) if use_topk else 0
            L_kv_expected = int(n_prefix_tokens) + thw[1] * thw[2] + (thw[0] - 1) * (H_k * W_k + k_eff)
            # Guard against incompatible caller-supplied attention masks sized for full L_q
            if attn_mask is not None and attn_mask.shape[-1] != L_kv_expected:
                use_asym = False

        L_kv_cur = L_kv_expected if use_asym else L
        any_causal_mask, slice_has_future = (
            (False, None)
            if causal_req
            else self._inspect_causal_attn_mask(
                attn_mask, thw=thw, n_prefix_tokens=n_prefix_tokens, L=L, L_kv=L_kv_cur
            )
        )
        eff_causal = bool(causal_req or any_causal_mask)
        rt_mask_fwd = (
            (not causal_req) and any_causal_mask and torch.compiler.is_compiling() and (slice_has_future is not None)
        )
        self._validate_v0_resid_layout(
            v0_resid,
            v0_layout=v0_layout,
            packed_topk=bool(use_asym and use_topk),
            causal_flag=eff_causal,
            thw=thw,
            n_prefix_tokens=n_prefix_tokens,
            L=L,
            L_kv=L_kv_cur,
            v0_validated_by_forward=bool(use_asym and use_topk),
            defer_compile_guard=True,
            compile_mask_future=slice_has_future if rt_mask_fwd else None,
        )
        eff_v0_resid = v0_resid
        if use_asym:
            assert thw is not None
            if use_topk:
                assert salience_map is not None
                # A chronological block mask alone can expose pooled future keys.
                # Preserve additional caller restrictions (including additive masks) per (batch, head) slice.
                if causal_req or any_causal_mask:
                    allowed = self.asym_topk_causal_mask(thw, n_prefix_tokens, x_flat.device)
                    if not causal_req and slice_has_future is not None:
                        allowed = allowed | slice_has_future
                    attn_mask = self._restrict_mask(attn_mask, allowed)
                x_kv, kv_cos_sin, topk_idx = self.build_asym_kv_topk(
                    x_flat,
                    salience_map,
                    B,
                    thw,
                    n_prefix_tokens,
                    k_per_frame=self.asym_kv_topk_k,
                    stride=self.asym_kv_stride,
                    return_topk_idx=True,
                )
                if eff_v0_resid is not None:
                    eff_v0_resid = self.build_v0_asym_topk(
                        eff_v0_resid,
                        topk_idx,
                        B,
                        thw,
                        n_prefix_tokens,
                        stride=self.asym_kv_stride,
                        mode=self.asym_kv_v0_resid_mode,
                        v0_layout=v0_layout,
                        is_causal=eff_causal,
                        compile_mask_future=slice_has_future if rt_mask_fwd else None,
                    )
            else:
                if causal_req or any_causal_mask:
                    allowed = self._frame_causal_mask(thw, n_prefix_tokens, x.device, self.asym_kv_stride)
                    if not causal_req and slice_has_future is not None:
                        allowed = allowed | slice_has_future
                    attn_mask = self._restrict_mask(attn_mask, allowed)
                x_kv = self._pool_asym_kv_tokens(x_flat, B, thw, n_prefix_tokens, self.asym_kv_stride)
                if self.use_3d_rope:
                    kv_cos_sin = self._get_asym_kv_rope(thw, x_flat.device, stride=self.asym_kv_stride, t_offset=0)
            k_flat = self.wk(x_kv)
            v_flat = self.wv(x_kv)
            if (
                use_topk
                and rt_mask_fwd
                and isinstance(v0_resid, _TaggedKVTensor)
                and bool(getattr(v0_resid, "_kv_has_digest", True))
                and slice_has_future is not None
            ):
                _topk_v0_f = torch.logical_or(slice_has_future.all(), _compile_kv_flag(v0_resid, require_digest=True))
                k_flat = _guard_causal_mask_tensor(k_flat, _topk_v0_f)
                v_flat = _guard_causal_mask_tensor(v_flat, _topk_v0_f)
        else:
            # SDPA disables its causal flag for explicit masks, including
            # full-width masks that forced a fallback from asymmetric KV.
            if causal_req and attn_mask is not None:
                allowed = self._dense_causal_mask(thw, n_prefix_tokens, L, x.device)
                attn_mask = self._restrict_mask(attn_mask, allowed)
            k_flat = self.wk(x_flat)
            v_flat = self.wv(x_flat)

        return self._forward_from_qkv(
            q_flat,
            k_flat,
            v_flat,
            B=B,
            L=L,
            thw=thw,
            is_5d=is_5d,
            is_causal=is_causal,
            attn_mask=attn_mask,
            n_prefix_tokens=n_prefix_tokens,
            return_kv=return_kv,
            v0_resid=eff_v0_resid,
            v0_layout=None if (use_asym and use_topk) else v0_layout,
            packed_topk=use_asym and use_topk,
            v_resid_lambda=v_resid_lambda,
            kv_cos_sin=kv_cos_sin,
            _v0_validated_by_forward=bool(use_asym and use_topk),
        )

    def attention_param_group_tags(self, prefix: str = "") -> dict[str, Any]:
        """Partition 100% of parameters into `matrix_params` (present wq/wk/wv/wo) vs `aux_no_wd` (q/k norm)."""
        p = f"{prefix}." if prefix else ""
        matrix_params: list[tuple[str, nn.Parameter, nn.Linear]] = []
        for role in ("wq", "wk", "wv", "wo"):
            lin = getattr(self, role)
            if lin is not None:
                matrix_params.append((f"{p}{role}.weight", lin.weight, lin))
        aux_no_wd: list[tuple[str, nn.Parameter]] = []
        if self.q_norm_w is not None:
            aux_no_wd.append((f"{p}q_norm_w", self.q_norm_w))
        if self.k_norm_w is not None:
            aux_no_wd.append((f"{p}k_norm_w", self.k_norm_w))
        return {
            "matrix_params": matrix_params,
            "aux_no_wd": aux_no_wd,
        }


class MemoryCrossAttention3D(nn.Module, _RoPECacheMixin):
    """3D Cross-Attention for SAM2 / Cutie-style memory-bank VOS architectures.

    Queries attend from current frame(s) `x_q` (`[B, T_q, H_q, W_q, C]` or `[B, L_q, C]`)
    into past memory-bank tokens `x_mem` (`[B, T_m, H_m, W_m, C]` or `[B, L_m, C]`), with
    per-head RMSNorm QK-Norm, GQA, optional 3D-RoPE with temporal offsets (`q_t_offset`,
    `mem_t_offset`), FOV-normalized spatial RoPE, and native B300 Flash/cuDNN SDPA.
    """

    def __init__(
        self,
        d_model: int,
        *,
        d_mem: int | None = None,
        n_heads: int | None = None,
        n_kv_heads: int | None = None,
        head_dim: int | None = 128,
        qk_norm: bool = True,
        use_v_rmsnorm: bool = False,
        use_3d_rope: bool = True,
        temporal_rope: bool = True,
        rope_mode: str | None = None,
        rope_dims: tuple[int, int, int] | None = None,
        rope_theta: float = 10000.0,
        temporal_theta: float | None = None,
        fov_norm_rope: bool = False,
        rope_ref_hw: tuple[int, int] | None = None,
        rms_norm_eps: float = 1e-6,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_mem = self.d_model if d_mem is None else int(d_mem)
        if n_heads is None:
            if head_dim is None:
                head_dim = 128 if d_model % 128 == 0 else 64
            if d_model % head_dim != 0:
                raise ValueError(f"d_model={d_model} not divisible by head_dim={head_dim}")
            n_heads = d_model // head_dim
        else:
            if head_dim is None:
                if d_model % n_heads != 0:
                    raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
                head_dim = d_model // n_heads

        if rope_mode is not None:
            if rope_mode not in ("3d", "2d_spatial", "none"):
                raise ValueError(f"Unsupported rope_mode={rope_mode!r}; choose '3d', '2d_spatial', or 'none'")
            eff_rope_mode = rope_mode
            eff_use_rope = rope_mode != "none"
            eff_temporal_rope = rope_mode == "3d"
        else:
            eff_use_rope = bool(use_3d_rope)
            eff_temporal_rope = bool(temporal_rope) if eff_use_rope else False
            eff_rope_mode = "none" if not eff_use_rope else ("3d" if eff_temporal_rope else "2d_spatial")

        self.n_heads = int(n_heads)
        self.n_kv_heads = self.n_heads if n_kv_heads is None else int(n_kv_heads)
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads={self.n_heads} must be divisible by n_kv_heads={self.n_kv_heads}")
        self.head_dim = int(head_dim)
        self.d_attn = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.enable_gqa = self.n_kv_heads != self.n_heads
        self.use_qk_norm = bool(qk_norm)
        self.use_v_rmsnorm = bool(use_v_rmsnorm)
        self.use_3d_rope = eff_use_rope
        self.temporal_rope = eff_temporal_rope
        self.rope_mode = eff_rope_mode
        self.rms_norm_eps = float(rms_norm_eps)
        self.backend = backend

        self.wq = nn.Linear(self.d_model, self.d_attn, bias=False)
        self.wk = nn.Linear(self.d_mem, self.kv_dim, bias=False)
        self.wv = nn.Linear(self.d_mem, self.kv_dim, bias=False)
        self.wo = nn.Linear(self.d_attn, self.d_model, bias=False)

        if self.use_qk_norm:
            self.q_norm_w: nn.Parameter | None = nn.Parameter(torch.ones(self.head_dim))
            self.k_norm_w: nn.Parameter | None = nn.Parameter(torch.ones(self.head_dim))
            self.q_norm_w._no_weight_decay = True  # type: ignore[attr-defined]
            self.k_norm_w._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("q_norm_w", None)
            self.register_parameter("k_norm_w", None)

        if self.use_3d_rope:
            self._init_rope_cache(
                self.head_dim,
                rope_dims,
                rope_theta,
                temporal_theta,
                None,
                temporal_rope=self.temporal_rope,
                rope_mode=self.rope_mode,
                fov_norm_rope=fov_norm_rope,
                rope_ref_hw=rope_ref_hw,
            )
        else:
            self.rope_dims = (0, 0, 0)
            self._rope_tables = {}
            self._asym_rope_tables = {}
            self._default_grid_thw = None
            self._fov_norm_rope = bool(fov_norm_rope)
            self._rope_ref_hw = (int(rope_ref_hw[0]), int(rope_ref_hw[1])) if rope_ref_hw is not None else None

    def forward(
        self,
        x_q: torch.Tensor,
        x_mem: torch.Tensor,
        *,
        q_grid_thw: tuple[int, int, int] | None = None,
        mem_grid_thw: tuple[int, int, int] | None = None,
        q_t_offset: int = 0,
        mem_t_offset: int = 0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_is_5d = x_q.ndim == 5
        if q_is_5d:
            B, Tq, Hq, Wq, Cq = x_q.shape
            Lq = Tq * Hq * Wq
            qf = x_q.reshape(B, Lq, Cq)
            q_thw: tuple[int, int, int] | None = (Tq, Hq, Wq)
        elif x_q.ndim == 3:
            B, Lq, Cq = x_q.shape
            qf = x_q
            q_thw = q_grid_thw
        else:
            raise ValueError(f"Expected 5D or 3D x_q, got {tuple(x_q.shape)}")

        if x_mem.ndim == 5:
            Bm, Tm, Hm, Wm, Cm = x_mem.shape
            Lm = Tm * Hm * Wm
            mf = x_mem.reshape(Bm, Lm, Cm)
            m_thw: tuple[int, int, int] | None = (Tm, Hm, Wm)
        elif x_mem.ndim == 3:
            Bm, Lm, Cm = x_mem.shape
            mf = x_mem
            m_thw = mem_grid_thw
        else:
            raise ValueError(f"Expected 5D or 3D x_mem, got {tuple(x_mem.shape)}")

        if Bm != B:
            raise ValueError(f"Batch mismatch: x_q batch={B}, x_mem batch={Bm}")

        use_triton = (self.backend != "pytorch") and _HAS_TRITON and qf.is_cuda
        q = self.wq(qf).view(B, Lq, self.n_heads, self.head_dim)
        k = self.wk(mf).view(B, Lm, self.n_kv_heads, self.head_dim)
        v = self.wv(mf).view(B, Lm, self.n_kv_heads, self.head_dim)
        if self.use_v_rmsnorm:
            v = _apply_v_rmsnorm(v, self.rms_norm_eps)

        if self.use_3d_rope and q_thw is not None and m_thw is not None:
            q_cos, q_sin = self._get_rope(q_thw, qf.device, t_offset=q_t_offset)
            m_cos, m_sin = self._get_rope(m_thw, mf.device, t_offset=mem_t_offset)
            q = _apply_norm_and_3d_rope(q, self.q_norm_w, q_cos, q_sin, self.rms_norm_eps, use_triton)
            k = _apply_norm_and_3d_rope(k, self.k_norm_w, m_cos, m_sin, self.rms_norm_eps, use_triton)
        elif self.use_qk_norm:
            q = _apply_norm_and_3d_rope(q, self.q_norm_w, None, None, self.rms_norm_eps, use_triton)
            k = _apply_norm_and_3d_rope(k, self.k_norm_w, None, None, self.rms_norm_eps, use_triton)

        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attn_mask,
            is_causal=False,
            enable_gqa=self.enable_gqa,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, Lq, self.d_attn)
        out = self.wo(attn_out)
        if q_is_5d:
            assert q_thw is not None
            return out.view(B, q_thw[0], q_thw[1], q_thw[2], self.d_model)
        return out

    def attention_param_group_tags(self, prefix: str = "") -> dict[str, Any]:
        p = f"{prefix}." if prefix else ""
        matrix_params = [
            (f"{p}{role}.weight", getattr(self, role).weight, getattr(self, role))
            for role in ("wq", "wk", "wv", "wo")
        ]
        aux_no_wd: list[tuple[str, nn.Parameter]] = []
        if self.q_norm_w is not None:
            aux_no_wd.append((f"{p}q_norm_w", self.q_norm_w))
        if self.k_norm_w is not None:
            aux_no_wd.append((f"{p}k_norm_w", self.k_norm_w))
        return {
            "matrix_params": matrix_params,
            "aux_no_wd": aux_no_wd,
        }


def set_fov_norm_rope(
    model: nn.Module,
    enabled: bool,
    ref_hw: tuple[int, int] | None = None,
) -> int:
    """Enable or disable FOV-normalized 2D spatial RoPE across all attention modules in `model`.

    Returns the number of `_RoPECacheMixin` (`FlashAttention3D` / `MemoryCrossAttention3D`)
    modules updated. Safe to call before or during progressive-resolution training (`384² -> 512²`).
    """
    count = 0
    for mod in model.modules():
        if isinstance(mod, _RoPECacheMixin):
            mod.set_fov_norm_rope(enabled, ref_hw=ref_hw)
            count += 1
    return count


__all__ = [
    "DEFAULT_S15_HEADROOMS",
    "FlashAttention3D",
    "MemoryCrossAttention3D",
    "S15_RING_NUM_SITES",
    "S15_RING_SLOTS",
    "S15_SITE_DO",
    "S15_SITE_K",
    "S15_SITE_Q",
    "S15_SITE_V",
    "STATIC_FP8_SDPA_ASYM_KV_LS",
    "STATIC_FP8_SDPA_TRAIN_LS",
    "apply_3d_rope_pytorch",
    "build_3d_rope_cos_sin",
    "clear_cudnn_fp8_sdpa_cache",
    "create_s15_amax_ring",
    "cudnn_fp8_sdpa",
    "enable_cudnn_fp8_sdpa",
    "export_s15_state",
    "fused_bhld_out_proj_mxfp8",
    "get_cudnn_version",
    "is_cudnn_fp8_sdpa_available",
    "mxfp8_quant_bhld_to_blc_v1",
    "reset_s15_amax_ring",
    "reset_s15_amax_rings",
    "resolve_3d_rope_dims",
    "restore_s15_state",
    "s15_fa3d_qkv_prep_fp8_sdpa",
    "set_fov_norm_rope",
    "set_fp8_sdpa_enabled",
    "set_s15_ds_delayed_scale",
    "set_s15_fp8_sdpa_enabled",
    "triton_asym_kv_pool2x2_blc_v1",
    "vos_fa3d_qkv_prep_v1",
]
