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
import math
import os
import sys
import threading
from typing import Any, Callable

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
                k_cos = tl.load(k_cos_ptr + p_pos_kv[:, None] * HD64 + d_offs[None, :], mask=pmask_kv, other=1.0).to(tl.float32)
                k_sin = tl.load(k_sin_ptr + p_pos_kv[:, None] * HD64 + d_offs[None, :], mask=pmask_kv, other=0.0).to(tl.float32)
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
                    k_cos = tl.load(k_cos_ptr + p_pos_kv[:, None] * HD64 + d_offs[None, :], mask=pmask_kv, other=1.0).to(tl.float32)
                    k_sin = tl.load(k_sin_ptr + p_pos_kv[:, None] * HD64 + d_offs[None, :], mask=pmask_kv, other=0.0).to(tl.float32)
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
        s_row_u8_ptr,           # flat uint8 view
        q_col_t_ptr,            # [H * D, R_pad] float8_e4m3fn
        s_col_u8_ptr,           # flat uint8 view
        sb, sh, sl,
        L, R, R_pad, C,
        D: tl.constexpr,
        num_r_tiles,
        num_c_tiles,
        FP8_MAX: tl.constexpr,
        DUAL_AXIS: tl.constexpr,
    ):
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)
        L64 = tl.full((), L, tl.int64)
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

        b_r = r_offs // L64
        l_r = r_offs % L64
        r_src_base = b_r * sb + l_r * sl

        outer = tl.arange(0, 128).to(tl.int64)
        swiz_base = (outer % 32) * 16 + (outer // 32) * 4
        row_tile_base = (tile_r * nc64 + tile_c) * 512

        for s_idx in tl.static_range(4):
            cs = tile_c * 128 + s_idx * 32 + tl.arange(0, 32).to(tl.int64)
            cm = cs < C64
            h_s = cs // D
            d_s = cs % D
            c_src = h_s * sh + d_s
            m_in = r_mask[:, None] & cm[None, :]
            m_out = r_out_mask[:, None] & cm[None, :]
            x_s = tl.load(x_ptr + r_src_base[:, None] + c_src[None, :], mask=m_in, other=0.0).to(tl.float32)
            row_amax = tl.max(tl.abs(x_s), axis=1)
            r_i32 = tl.cast(row_amax / FP8_MAX, tl.int32, bitcast=True)
            r_exp = (r_i32 >> 23) & 0xFF
            r_frac = (r_i32 & 0x7FFFFF) != 0
            s_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
            s_f32 = tl.cast(tl.maximum(s_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_s = tl.clamp(x_s / s_f32[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            tl.store(q_row_ptr + r_offs[:, None] * C64 + cs[None, :], q_s, mask=m_out)
            tl.store(s_row_u8_ptr + row_tile_base + swiz_base + s_idx, s_u8)

        if DUAL_AXIS:
            col_tile_base = (tile_c * nr64 + tile_r) * 512
            h_c = c_offs // D
            d_c = c_offs % D
            c_src_full = h_c * sh + d_c
            for s_idx in tl.static_range(4):
                rs = tile_r * 128 + s_idx * 32 + tl.arange(0, 32).to(tl.int64)
                rm_in = rs < R64
                rm_out = rs < R_pad64
                b_s = rs // L64
                l_s = rs % L64
                rs_src = b_s * sb + l_s * sl
                m_in = rm_in[:, None] & c_mask[None, :]
                x_s = tl.load(x_ptr + rs_src[:, None] + c_src_full[None, :], mask=m_in, other=0.0).to(tl.float32)
                col_amax = tl.max(tl.abs(x_s), axis=0)
                c_i32 = tl.cast(col_amax / FP8_MAX, tl.int32, bitcast=True)
                c_exp = (c_i32 >> 23) & 0xFF
                c_frac = (c_i32 & 0x7FFFFF) != 0
                s_u8 = tl.minimum(c_exp + tl.where(c_frac, 1, 0), 254).to(tl.uint8)
                s_f32 = tl.cast(tl.maximum(s_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
                q_s = tl.clamp(x_s / s_f32[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                qt_s = tl.trans(q_s)
                tl.store(
                    q_col_t_ptr + c_offs[:, None] * R_pad64 + rs[None, :],
                    qt_s,
                    mask=c_mask[:, None] & rm_out[None, :],
                )
                tl.store(s_col_u8_ptr + col_tile_base + swiz_base + s_idx, s_u8)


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
            c_t = c.float()[None, :, None, :]
            s_t = s.float()[None, :, None, :]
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
            c_t = c.float()[None, :, None, :]
            s_t = s.float()[None, :, None, :]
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


@torch.library.custom_op("second_opt::mxfp8_quant_bhld_to_blc_v1", mutates_args=())
def _mxfp8_quant_bhld_to_blc_v1(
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

    if _HAS_TRITON and xc.is_cuda:
        num_r_tiles = _ceil_div(R_pad, 128)
        num_c_tiles = _ceil_div(C, 128)
        q_row = torch.empty((R_pad, C), device=xc.device, dtype=out_fp8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=xc.device, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, R_pad), device=xc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=xc.device, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=xc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

        sb, sh, sl, _ = xc.stride()
        _mxfp8_quant_bhld_to_blc_kernel[(num_r_tiles, num_c_tiles)](
            xc,
            q_row,
            s_row_u8.view(-1),
            q_col_t if dual_axis else q_row,
            s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
            sb, sh, sl,
            L, R, R_pad, C,
            D=D,
            num_r_tiles=num_r_tiles,
            num_c_tiles=num_c_tiles,
            FP8_MAX=FP8_E4M3_MAX,
            DUAL_AXIS=dual_axis,
            num_warps=4,
        )
        return q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)

    x_2d = xc.transpose(1, 2).reshape(R, C).contiguous()
    x_pad = F.pad(x_2d, (0, 0, 0, R_pad - R)) if R_pad != R else x_2d
    q_row, s_row = _quantize_mxfp8_axis_pytorch(x_pad, out_is_e5m2=False)
    if dual_axis:
        q_col_t, s_col = _quantize_mxfp8_axis_pytorch(x_pad.t().contiguous(), out_is_e5m2=False)
    else:
        q_col_t = torch.empty((0,), device=xc.device, dtype=out_fp8)
        s_col = torch.empty((0,), device=xc.device, dtype=torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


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
    # Verified B300 cuDNN 9.26 crossover: L<=4616 & AsymKV T=8 (8200,2824) are faster in BF16 (0.59x-0.84x);
    # L>=8200 with L_kv>=4872 win strictly at 1.23x-1.35x!
    8200,   # 512^2 T=8 (dense: 1.23x, -1.11 ms/layer)
    8712,   # 512^2 T=16 (SPRINT: 1.32x, -1.67 ms/layer)
    9224,   # 384^2 T=16 (dense)
    16392,  # 512^2 T=16 (dense: 1.35x, -6.45 ms/layer; AsymKV L_kv=4872: 1.23x, -1.39 ms/layer)
})

STATIC_FP8_SDPA_ASYM_KV_LS: frozenset[int] = frozenset({
    4872,   # 512^2 T=16 AsymKV (`L_kv=4872`)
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

# Host-only descriptor caches (0 B persistent GPU VRAM; transient workspace per call)
_CUDNN_FWD_PLAN_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, int, list[Any]]] = {}
_CUDNN_BWD_PLAN_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, int, list[Any]]] = {}
_CUDNN_CONST_SCALARS_CACHE: dict[int, torch.Tensor] = {}
_CUDNN_DEV_CAP_CACHE: dict[int, bool] = {}


def _get_cudnn_const_scalars(device: torch.device) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    t = _CUDNN_CONST_SCALARS_CACHE.get(dev_idx)
    if t is None:
        with _CUDNN_PLAN_LOCK:
            t = _CUDNN_CONST_SCALARS_CACHE.get(dev_idx)
            if t is None:
                t = torch.tensor(
                    [1.0 / float(FP8_E4M3_MAX), float(FP8_E4M3_MAX), 1.0],
                    device=device,
                    dtype=torch.float32,
                )
                _CUDNN_CONST_SCALARS_CACHE[dev_idx] = t
    return t


def _find_cudnn_lib_dir() -> str | None:
    try:
        import nvidia.cudnn as _nc  # type: ignore[import-not-found]

        roots: list[str] = []
        if getattr(_nc, "__file__", None):
            roots.append(os.path.dirname(_nc.__file__))
        if getattr(_nc, "__path__", None):
            roots.extend(list(_nc.__path__))
        for root in roots:
            cand = os.path.join(root, "lib")
            if os.path.isfile(os.path.join(cand, "libcudnn_graph.so.9")):
                return cand
    except Exception:
        pass
    for sp in sys.path:
        cand = os.path.join(sp, "nvidia", "cudnn", "lib")
        if os.path.isfile(os.path.join(cand, "libcudnn_graph.so.9")):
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
            base_path = os.path.join(lib_dir, "libcudnn.so.9") if lib_dir else "libcudnn.so.9"
            graph_path = os.path.join(lib_dir, "libcudnn_graph.so.9") if lib_dir else "libcudnn_graph.so.9"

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
) -> ctypes.c_void_p:
    c_vp, c_i, c_i64, c_b = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_bool
    d = c_vp()
    _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendCreateDescriptor(_CUDNN_D_TENSOR, ctypes.byref(d)), f"t{uid}")
    _u, _dt, _al = c_i64(uid), c_i(dtype), c_i64(16)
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
            sc_d = _cudnn_mk_tensor(6, _CUDNN_DT_FLOAT, (1, 1, 1, 1), s_1, by_val=True)
            scs = [_cudnn_mk_tensor(10 + i, _CUDNN_DT_FLOAT, (1, 1, 1, 1), s_1) for i in range(8)]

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

        attn_sc = _cudnn_mk_tensor(20, _CUDNN_DT_FLOAT, (1, 1, 1, 1), s_1, by_val=True)
        ts = {u: _cudnn_mk_tensor(u, _CUDNN_DT_FLOAT, (1, 1, 1, 1), s_1) for u in (*range(21, 33), 40, 41, 42, 43)}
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
        S1 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, S0, S1, ts[21]))
        S2 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, S1, S2, ts[22]))
        S3 = v_t(_CUDNN_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
        add(_cudnn_mk_pw(_CUDNN_PW_MUL, S2, S3, attn_sc))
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
            ax = tl.where(ax == ax, tl.minimum(ax, 3.4e38), 3.4e38)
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
            ax = tl.where(ax == ax, tl.minimum(ax, 3.4e38), 3.4e38)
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
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, L, D] tensors, got {q.shape}, {k.shape}, {v.shape}")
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
    if D != 128 or k_in.shape[0] != B or k_in.shape[1] != H or v_in.shape != k_in.shape:
        raise ValueError(
            f"cuDNN FP8 SDPA requires D=128 and matching B,H,Lkv; got Q={q_in.shape}, K={k_in.shape}, V={v_in.shape}"
        )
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
    amax_sink = torch.empty((2,), device=q_in.device, dtype=torch.float32)
    ws = torch.empty(max(ws_bytes, 16), device=q_in.device, dtype=torch.uint8)
    sm_c = ctypes.c_float(float(sm_scale))

    c_vp, c_i64 = ctypes.c_void_p, ctypes.c_int64
    uids = (c_i64 * 14)(1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17)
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
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1000, _CUDNN_T_INT64, 14, uids), "fwd vp u")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1001, _CUDNN_T_VOID_P, 14, ptrs), "fwd vp p")
        ws_p = c_vp(ws.data_ptr())
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1003, _CUDNN_T_VOID_P, 1, ctypes.byref(ws_p)), "fwd vp ws")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(vp), "fwd vp fin")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendExecute(handle, plan, vp), "fwd exec")
    finally:
        _CUDNN_LIB_GRAPH.cudnnBackendDestroyDescriptor(vp)
        del ws, amax_sink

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
    amax_sink = torch.empty((4,), device=q_fp8.device, dtype=torch.float32)
    ws = torch.empty(max(ws_bytes, 16), device=q_fp8.device, dtype=torch.uint8)
    sm_c = ctypes.c_float(float(sm_scale))

    c_vp, c_i64 = ctypes.c_void_p, ctypes.c_int64
    base_s = qkv_scales.data_ptr()
    base_b = bwd_scales.data_ptr()
    base_c = const_sc.data_ptr()
    base_a = amax_sink.data_ptr()
    uids = (c_i64 * 27)(
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
        20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
        40, 41, 42, 43,
    )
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
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1000, _CUDNN_T_INT64, 27, uids), "bwd vp u")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1001, _CUDNN_T_VOID_P, 27, ptrs), "bwd vp p")
        ws_p = c_vp(ws.data_ptr())
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1003, _CUDNN_T_VOID_P, 1, ctypes.byref(ws_p)), "bwd vp ws")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendFinalize(vp), "bwd vp fin")
        _cudnn_chk(_CUDNN_LIB_GRAPH.cudnnBackendExecute(handle, plan, vp), "bwd exec")
    finally:
        _CUDNN_LIB_GRAPH.cudnnBackendDestroyDescriptor(vp)
        del ws, amax_sink, do_fp8, bwd_scales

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
    """Static-shape guarded dispatch: native cuDNN FP8 on static train shapes; auto-disables on eval & BF16 cooldown."""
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
        and mod.training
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
    allow_asym_t8: bool = False,
    ds_scale_coef: float = 0.25,
) -> int:
    """Enable or disable opt-in native cuDNN FP8 SDPA across all `FlashAttention3D` modules in `model`.

    Automatically disables during `model.eval()`, variable-aspect validation, and `set_fp8_enabled(model, False)`
    BF16 cooldown with zero persistent VRAM overhead.
    """
    eff_ls = frozenset(int(x) for x in static_train_ls) if static_train_ls is not None else STATIC_FP8_SDPA_TRAIN_LS
    if static_kv_ls is not None:
        eff_kv_ls = frozenset(int(x) for x in static_kv_ls)
    else:
        eff_kv_ls = STATIC_FP8_SDPA_ASYM_KV_LS | ({2824} if allow_asym_t8 else set())
    count = 0
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, FlashAttention3D):
            orig.use_fp8_sdpa = bool(enabled)
            orig._fp8_sdpa_static_ls = eff_ls
            orig._fp8_sdpa_static_kv_ls = eff_kv_ls
            orig._fp8_sdpa_ds_scale_coef = float(ds_scale_coef)
            count += 1
    return count


def set_fp8_sdpa_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle `use_fp8_sdpa` across all `FlashAttention3D` modules in `model` without altering static shape sets."""
    count = 0
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, FlashAttention3D):
            orig.use_fp8_sdpa = bool(enabled)
            count += 1
    return count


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
            a_row, sa_row, a_col_t, sa_col = _mxfp8_quant_bhld_to_blc_v1(attn_bhld, bool(need_dw))
            w_row, sw_row, w_col_t, sw_col = quantize_mxfp8_swizzled(wo, False, bool(need_dx))
            y = F.scaled_mm(
                a_row, w_row.t(), sa_row, F.ScalingType.BlockWise1x32,
                sw_row, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16, use_fast_accum=False,
            )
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
            dy_row, sdy_row, dy_col_t, sdy_col = quantize_mxfp8_swizzled(dy_2d, False, need_dw)
            if need_dx:
                dx_2d = F.scaled_mm(
                    dy_row, w_col_t.t(), sdy_row, F.ScalingType.BlockWise1x32,
                    sw_col, F.ScalingType.BlockWise1x32,
                    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=torch.bfloat16, use_fast_accum=False,
                )
                if dx_2d.shape[0] != M:
                    dx_2d = dx_2d.narrow(0, 0, M)
                if dx_2d.dtype != x_dtype:
                    dx_2d = dx_2d.to(dtype=x_dtype)
                dx = dx_2d.view(B, L, H, D).transpose(1, 2)

            if need_dw:
                out_dt = torch.float32 if w_dtype == torch.float32 else torch.bfloat16
                dw = F.scaled_mm(
                    dy_col_t, a_col_t.t(), sdy_col, F.ScalingType.BlockWise1x32,
                    sa_col, F.ScalingType.BlockWise1x32,
                    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=out_dt, use_fast_accum=False,
                )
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
    """Apply split-half 3D RoPE to `x: [B, L, H, D]` using `cos, sin: [L, D//2]`."""
    c = cos.to(dtype=x.dtype)[None, :, None, :]
    s = sin.to(dtype=x.dtype)[None, :, None, :]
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
        use_fp8_sdpa: bool = False,
        fp8_sdpa_allow_asym_t8: bool = False,
        fp8_sdpa_ds_scale_coef: float = 0.25,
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
        self.use_3d_rope = eff_use_rope
        self.temporal_rope = eff_temporal_rope
        self.rope_mode = eff_rope_mode
        self.is_causal = bool(is_causal)
        self.rms_norm_eps = float(rms_norm_eps)
        self.backend = backend
        self.asym_kv_pool = bool(asym_kv_pool)
        self.asym_kv_stride = max(1, int(asym_kv_stride))
        self.asym_kv_min_hw = max(0, int(asym_kv_min_hw))
        self.use_fp8_sdpa = bool(use_fp8_sdpa)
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
        v_resid_lambda: torch.Tensor | float | None = None,
        kv_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        bhld_wo_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Execute post-QKV 3D FlashAttention from pre-projected `[B, L_q, d_attn]` Q and `[B, L_kv, kv_dim]` K, V.

        Shared directly by `forward()` (both standard & `AsymKV-FA3D`) and fused
        `(RMSNorm + 1x MXFP8 QKV)` dispatch in `VOSHybridBlock`.
        Natively fuses Q/K-Norm + shared RoPE + `v0_resid` (`vos_fa3d_qkv_prep_v1`) on dense `L == L_kv`
        and zero-copy strided `BHLD -> BLC` MXFP8 `wo` (`_run_out_proj`) on BOTH dense and `AsymKV-FA3D`!
        """
        use_triton = (self.backend != "pytorch") and _HAS_TRITON and q_flat.is_cuda
        L_kv = k_flat.shape[1]
        q = q_flat.view(B, L, self.n_heads, self.head_dim)
        k = k_flat.view(B, L_kv, self.n_kv_heads, self.head_dim)
        v = v_flat.view(B, L_kv, self.n_kv_heads, self.head_dim)

        want_bhld = bool(getattr(self, "_prefer_bhld_prep", False))

        can_fused_prep = (
            use_triton
            and (not self.use_3d_rope or L == L_kv or kv_cos_sin is not None)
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
            return out, (k_ret, v_ret)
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
        v_resid_lambda: torch.Tensor | float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        is_5d = x.ndim == 5
        if is_5d:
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
            causal_flag = self.is_causal if is_causal is None else bool(is_causal)
            attn_out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=attn_mask,
                is_causal=causal_flag and attn_mask is None and (L == k.shape[1]),
                enable_gqa=self.enable_gqa,
            )
            out = self._run_out_proj(attn_out, B, L)
            if is_5d:
                assert thw is not None
                out_dim = self.d_model if self.wo is not None else self.d_attn
                out = out.view(B, thw[0], thw[1], thw[2], out_dim)
            if return_kv:
                return out, (k, v)
            return out

        if self.wk is None or self.wv is None:
            raise ValueError("external_kv=(k, v) is required when has_kv_proj=False")

        # AsymKV-FA3D: full Q everywhere, full K/V on prefix + t=0 prompt, 2x2 pooled K/V on t>0
        # Guard min(H, W) >= asym_kv_min_hw (df2661a: default 24 prevents 256^2 16x16 -> 8x8 collapse!)
        use_asym = (
            self.asym_kv_pool
            and self.asym_kv_stride > 1
            and thw is not None
            and thw[0] > 1
            and min(thw[1], thw[2]) >= self.asym_kv_min_hw
        )
        kv_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None
        if use_asym:
            assert thw is not None
            s = self.asym_kv_stride
            H_k = (thw[1] + s - 1) // s
            W_k = (thw[2] + s - 1) // s
            L_kv_expected = int(n_prefix_tokens) + thw[1] * thw[2] + (thw[0] - 1) * H_k * W_k
            # Guard against incompatible caller-supplied attention masks sized for full L_q
            if attn_mask is not None and attn_mask.shape[-1] != L_kv_expected:
                use_asym = False

        if use_asym:
            assert thw is not None
            x_kv = self._pool_asym_kv_tokens(x_flat, B, thw, n_prefix_tokens, self.asym_kv_stride)
            k_flat = self.wk(x_kv)
            v_flat = self.wv(x_kv)
            if self.use_3d_rope:
                kv_cos_sin = self._get_asym_kv_rope(thw, x_flat.device, stride=self.asym_kv_stride, t_offset=0)
        else:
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
            v0_resid=v0_resid,
            v_resid_lambda=v_resid_lambda,
            kv_cos_sin=kv_cos_sin,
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
    "FlashAttention3D",
    "MemoryCrossAttention3D",
    "STATIC_FP8_SDPA_ASYM_KV_LS",
    "STATIC_FP8_SDPA_TRAIN_LS",
    "apply_3d_rope_pytorch",
    "build_3d_rope_cos_sin",
    "clear_cudnn_fp8_sdpa_cache",
    "cudnn_fp8_sdpa",
    "enable_cudnn_fp8_sdpa",
    "fused_bhld_out_proj_mxfp8",
    "get_cudnn_version",
    "is_cudnn_fp8_sdpa_available",
    "mxfp8_quant_bhld_to_blc_v1",
    "resolve_3d_rope_dims",
    "set_fov_norm_rope",
    "set_fp8_sdpa_enabled",
    "vos_fa3d_qkv_prep_v1",
]
