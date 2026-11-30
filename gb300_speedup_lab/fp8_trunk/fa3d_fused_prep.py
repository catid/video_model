"""W3 (M2a): Fused FA3D QKV Prep (`vos_fa3d_qkv_prep_v1`) + Strided BHLD->BLC MXFP8 OutProj (`mxfp8_quant_bhld_to_blc_v1`).

Respects Diag A (#14) findings on `sm_103` (`cudnn 92600`, `torch 2.15.0+cu132`):
  - `L=8200` and `L=4616` already hit native `sm_100` cuDNN FlashAttention on BOTH `BLHD_transposed`
    (`1.288 ms` fwd / `4.276 ms` bwd) and `BHLD_contig` (`1.309 ms` / `4.316 ms`).
  - Therefore `vos_fa3d_qkv_prep_v1` defaults to `out_bhld=False` (`BLHD`, zero transpose penalty for
    cuDNN while also supporting `out_bhld=True` contiguous `BHLD` for `triton_fp8_fa_sm103.py`), and
    fuses Q-RMSNorm + K-RMSNorm + 2D/3D-RoPE (1x shared cos/sin load across all 32 heads!) + `v0_resid`
    in a single 2D-retiled Triton kernel (`fwd + zero-atomic bwd` reading strided upstream grads zero-copy!).
  - `mxfp8_quant_bhld_to_blc_v1` reads SDPA output `[B, H, L, D]` directly via arbitrary `(sb, sh, sl, 1)`
    strides and emits Dual-Axis `SWIZZLE_32_4_4` MXFP8 directly for `wo`, eliminating `134.3 MB`
    transpose+contiguous copies in fwd and bwd per `FA3D` layer (`2.15 GB/step` across 4 layers!).

Blackwell (`sm_103`) guardrails enforced:
  - Fixed-tile SMEM <= 16 KB (well below 99 KB ceiling).
  - Selective `AutocastCUDA` dispatch + exact non-aliasing `register_fake` on every `custom_op`.
  - Composes cleanly with M1 (`patch_trunk_fused_rmsnorm_mxfp8`) via `_forward_from_qkv` in either order,
    preserves `wq/wk/wv/wo` as `FP8Linear(nn.Linear)`, and falls back cleanly on BF16 cooldown / eval.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.attention_3d import FlashAttention3D, _apply_norm_and_3d_rope
from second_opt.vos.fp8_linear import (
    FP8_E4M3_MAX,
    FP8Linear,
    _ceil_div,
    _pad_up,
    _quantize_mxfp8_axis_pytorch,
    quantize_mxfp8_swizzled,
)

from .fused_relu2_mxfp8 import _has_module_hooks, _resolve_cuda_compute_dtype

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# 1. Triton 3.9 Fused FA3D QKV Prep (Q/K RMSNorm + 2D/3D RoPE + v0_resid + Layout)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _fa3d_qkv_prep_fwd_kernel(
        q_in_ptr,               # [B, L, H_Q, D] contiguous
        k_in_ptr,               # [B, L, H_KV, D] contiguous
        v_in_ptr,               # [B, L, H_KV, D] contiguous (unused if not PROCESS_V)
        v0_ptr,                 # [B, L, H_KV, D] contiguous (unused if not HAS_V0)
        qw_ptr,                 # [D] (unused if not USE_Q_NORM)
        kw_ptr,                 # [D] (unused if not USE_K_NORM)
        v_logit_ptr,            # [H_KV] fp32 (unused if not HAS_V_LAM)
        cos_ptr, sin_ptr,       # [L - n_prefix, HALF_D] fp32 (unused if not USE_ROPE)
        q_out_ptr,              # [B, L, H_Q, D] or [B, H_Q, L, D]
        k_out_ptr,              # [B, L, H_KV, D] or [B, H_KV, L, D]
        v_out_ptr,              # [B, L, H_KV, D] or [B, H_KV, L, D] (unused if not PROCESS_V)
        rstd_q_ptr,             # [B * L, H_Q] fp32 (unused if not USE_Q_NORM)
        rstd_k_ptr,             # [B * L, H_KV] fp32 (unused if not USE_K_NORM)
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

        # Load RoPE cos/sin ONCE per [BLOCK_L, HALF_D] tile (shared across all H_Q + H_KV heads!)
        if USE_ROPE:
            is_patch = l_offs >= NP64
            p_pos = tl.maximum(l_offs - NP64, 0)
            pmask = (l_mask & is_patch)[:, None] & d_mask[None, :]
            cos = tl.load(cos_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=0.0).to(tl.float32)

        bl_offs = b * L64 + l_offs

        # --- 1. Q heads: RMSNorm + RoPE (+ optional BHLD layout emit) ---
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
                u1 = x1
                u2 = x2
            if USE_ROPE:
                y1 = u1 * cos - u2 * sin
                y2 = u1 * sin + u2 * cos
            else:
                y1 = u1
                y2 = u2
            if OUT_BHLD:
                out_base = ((b * HQ64 + h64) * L64 + l_offs[:, None]) * D64
            else:
                out_base = in_base
            tl.store(q_out_ptr + out_base + d_offs[None, :], y1, mask=m)
            tl.store(q_out_ptr + out_base + HD64 + d_offs[None, :], y2, mask=m)

        # --- 2. K & V heads: K RMSNorm + RoPE + V v0_resid blend (+ optional BHLD emit) ---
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

            # K
            x1 = tl.load(k_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            x2 = tl.load(k_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            if USE_K_NORM:
                ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF_D)
                rstd = tl.math.rsqrt(ms + eps)
                tl.store(rstd_k_ptr + bl_offs * HKV64 + h64, rstd, mask=l_mask)
                u1 = x1 * rstd[:, None] * kw1[None, :]
                u2 = x2 * rstd[:, None] * kw2[None, :]
            else:
                u1 = x1
                u2 = x2
            if USE_ROPE:
                y1 = u1 * cos - u2 * sin
                y2 = u1 * sin + u2 * cos
            else:
                y1 = u1
                y2 = u2
            tl.store(k_out_ptr + out_base + d_offs[None, :], y1, mask=m)
            tl.store(k_out_ptr + out_base + HD64 + d_offs[None, :], y2, mask=m)

            # V (optional v0_resid blend and/or BHLD layout)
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
                    vo1 = v1
                    vo2 = v2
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
        """Zero-atomic 1-launch fused backward reading arbitrary-stride `(dq_out, dk_out, dv_out)`."""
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

        # Process K/Q/V tiles
        # For dvlam_part [n_progs, H_KV], initialize per-program row to 0 if HAS_V0 and HAS_V_LAM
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

            # 1. Q backward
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
                    du1 = dy1
                    du2 = dy2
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
                    dx1 = du1
                    dx2 = du2
                tl.store(dq_in_ptr + in_base + d_offs[None, :], dx1, mask=m)
                tl.store(dq_in_ptr + in_base + HD64 + d_offs[None, :], dx2, mask=m)

            # 2. K & V backward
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
                    du1 = dy1
                    du2 = dy2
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
                    dx1 = du1
                    dx2 = du2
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

    # =========================================================================
    # 2. Triton 3.9 Strided BHLD -> BLC Dual-Axis SWIZZLE_32_4_4 MXFP8 Quant
    # =========================================================================

    @triton.jit
    def _mxfp8_quant_bhld_to_blc_kernel(
        x_ptr,                  # [B, H, L, D] with arbitrary strides (sb, sh, sl, 1)
        q_row_ptr,              # [R_pad, H * D] float8_e4m3fn contiguous
        s_row_u8_ptr,           # flat uint8 view of [num_r_tiles*128, num_c_tiles*4] e8m0
        q_col_t_ptr,            # [H * D, R_pad] float8_e4m3fn contiguous
        s_col_u8_ptr,           # flat uint8 view of [num_c_tiles*128, num_r_tiles*4] e8m0
        sb, sh, sl,
        L, R, R_pad, C,
        D: tl.constexpr,        # head_dim (e.g. 128 or 64, D % 32 == 0)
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

        # Pass 1: Row-wise 1x32 MXFP8 over 4 vertical 128x32 strips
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

        # Pass 2: Col-wise 32x1 MXFP8 + transpose + SWIZZLE_32_4_4 (L1-resident re-read)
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


# =============================================================================
# torch.library.custom_op Registrations (Selective AutocastCUDA + FakeTensor Safe)
# =============================================================================


@torch.library.custom_op("gb300_lab::vos_fa3d_qkv_prep_v1_fwd", mutates_args=())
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

    # Pure PyTorch fallback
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


def _vos_fa3d_qkv_prep_v1_fwd_autocast_cuda(
    _keyset, q, k, v, v0, q_norm_w, k_norm_w, v_logit, cos, sin,
    eps, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        q_c = q.to(dtype=dt) if (q.is_cuda and q.dtype == torch.float32) else q
        k_c = k.to(dtype=dt) if (k.is_cuda and k.dtype == torch.float32) else k
        v_c = v.to(dtype=dt) if (process_v and v.is_cuda and v.dtype == torch.float32) else v
        v0_c = v0.to(dtype=dt) if (process_v and has_v0 and v0.is_cuda and v0.dtype == torch.float32) else v0
        return _vos_fa3d_qkv_prep_v1_fwd._opoverload(
            q_c, k_c, v_c, v0_c, q_norm_w, k_norm_w, v_logit, cos, sin,
            eps, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
        )


_vos_fa3d_qkv_prep_v1_fwd._lib.impl(
    _vos_fa3d_qkv_prep_v1_fwd._name,
    _vos_fa3d_qkv_prep_v1_fwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


@torch.library.custom_op("gb300_lab::vos_fa3d_qkv_prep_v1_bwd", mutates_args=())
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
    """Returns `(dq_in, dk_in, dv_in, dv0, dq_norm_w, dk_norm_w, dv_logit)`."""
    target_dtype = _resolve_cuda_compute_dtype(q_in)
    qc = (q_in.to(dtype=target_dtype) if q_in.dtype != target_dtype else q_in).contiguous()
    kc = (k_in.to(dtype=target_dtype) if k_in.dtype != target_dtype else k_in).contiguous()
    vc = (v_in.to(dtype=target_dtype) if (process_v and v_in.dtype != target_dtype) else v_in).contiguous() if process_v else qc
    v0c = (v0.to(dtype=target_dtype) if (process_v and has_v0 and v0.dtype != target_dtype) else v0).contiguous() if (process_v and has_v0) else vc

    B, L, H_Q, D = qc.shape
    H_KV = kc.shape[2]
    HALF_D = D // 2

    # Ensure last-dim unit stride for zero-copy strided reads of (dq_out, dk_out, dv_out)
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

    # Pure PyTorch reference fallback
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


def _vos_fa3d_qkv_prep_v1_bwd_autocast_cuda(
    _keyset, q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k, cos, sin,
    dq_out, dk_out, dv_out, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        q_c = q_in.to(dtype=dt) if (q_in.is_cuda and q_in.dtype == torch.float32) else q_in
        k_c = k_in.to(dtype=dt) if (k_in.is_cuda and k_in.dtype == torch.float32) else k_in
        return _vos_fa3d_qkv_prep_v1_bwd._opoverload(
            q_c, k_c, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k, cos, sin,
            dq_out, dk_out, dv_out, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
        )


_vos_fa3d_qkv_prep_v1_bwd._lib.impl(
    _vos_fa3d_qkv_prep_v1_bwd._name,
    _vos_fa3d_qkv_prep_v1_bwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


@torch.library.custom_op("gb300_lab::mxfp8_quant_bhld_to_blc_v1", mutates_args=())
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


def _mxfp8_quant_bhld_to_blc_autocast_cuda(_keyset, x_bhld: torch.Tensor, dual_axis: bool):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        x_c = x_bhld.to(dtype=dt) if (x_bhld.is_cuda and x_bhld.dtype == torch.float32) else x_bhld
        return _mxfp8_quant_bhld_to_blc_v1._opoverload(x_c, dual_axis)


_mxfp8_quant_bhld_to_blc_v1._lib.impl(
    _mxfp8_quant_bhld_to_blc_v1._name,
    _mxfp8_quant_bhld_to_blc_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)

# Public aliases
mxfp8_quant_bhld_to_blc_v1 = _mxfp8_quant_bhld_to_blc_v1


# =============================================================================
# Autograd Wrappers: vos_fa3d_qkv_prep_v1 & fused_bhld_out_proj_mxfp8
# =============================================================================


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


def vos_fa3d_qkv_prep_v1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_norm_w: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    eps: float = 1e-6,
    n_prefix_tokens: int = 0,
    out_bhld: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm + 2D/3D-RoPE (1x cos/sin load!) + `v0_resid` + optional `BLHD->BHLD`."""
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

    return _FusedFA3DQKVPrepFn.apply(
        q, k, v, v0_resid, q_norm_w, k_norm_w, v_logit_1d, cos, sin,
        float(eps), int(n_prefix_tokens), bool(out_bhld),
    )


class _FusedBHLDOutProjMXFP8Fn(torch.autograd.Function):
    """Fused `[B, H, L, D]` strided MXFP8 quant + `wo` projection (zero `.transpose(1,2).contiguous()` copy!)."""

    @staticmethod
    def forward(
        ctx: Any,
        attn_bhld: torch.Tensor,   # [B, H, L, D] arbitrary strides (sd == 1)
        wo: torch.Tensor,          # [d_model, H * D]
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
                # Zero-copy view back to [B, H, L, D] (matches cuDNN SDPA backward BLHD_transposed fast path!)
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
# Drop-In FlashAttention3D Subclass & Patcher (Stacks Cleanly with M1 & M2b!)
# =============================================================================


class FusedPrepFlashAttention3D(FlashAttention3D):
    """Drop-in `FlashAttention3D` fusing Q/K-Norm + 2D/3D-RoPE + `v0_resid` & strided `wo` MXFP8 quant.

    - Exposes `_forward_from_qkv` so M1 (`FusedRMSNormMXFP8HybridBlock`) stacks cleanly in either order!
    - Keeps `BLHD` layout into `F.scaled_dot_product_attention` by default (honoring Diag A #14
      cuDNN `1.288 ms` / `4.276 ms` `BLHD_transposed` fast-path on `sm_103`).
    - Supports pluggable `_sdpa_override` hook so M2b (`triton_fp8_fa_sm103.py`) composes seamlessly!
    """

    def _can_use_fused_wo_mxfp8(self, attn_bhld: torch.Tensor, M: int) -> bool:
        wo = self.wo
        if not isinstance(wo, FP8Linear) or wo.bias is not None or wo.fp8_cfg.recipe != "mxfp8":
            return False
        if _has_module_hooks(wo):
            return False
        if (self.head_dim % 32 != 0) or (self.d_attn % 32 != 0):
            return False
        return wo._can_use_fp8(attn_bhld, M)

    def _run_out_proj(
        self,
        attn_out: torch.Tensor,
        B: int,
        L: int,
        *,
        bhld_wo_fn: Any = None,
    ) -> torch.Tensor:
        """Project SDPA output `attn_out [B, H, L, D]` through `self.wo` with zero-copy MXFP8 when eligible."""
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
        q: torch.Tensor,            # [B, L, H_Q, D] or 1716a62 3D [B, L, d_attn]
        k: torch.Tensor,            # [B, L, H_KV, D] or 1716a62 3D [B, L_kv, kv_dim]
        v: torch.Tensor,            # [B, L, H_KV, D] or 1716a62 3D [B, L_kv, kv_dim]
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
        bhld_wo_fn: Any = None,
        salience_map: torch.Tensor | None = None,
    ) -> Any:
        # `salience_map` is consumed upstream (native AsymKV-TopK K/V selection); accepted here so the
        # native `_forward_from_qkv(..., salience_map=...)` call contract never raises `TypeError`.
        _ = salience_map
        # Asymmetric K/V (pooled `L_kv != L`, or AsymKV `kv_cos_sin`) goes to the native path for BOTH 3D
        # `[B, L, C]` and 4D `[B, L, H, D]` operands (the fused-prep kernel assumes `L_kv == L` + shared RoPE).
        if k.shape[1] != L or kv_cos_sin is not None:
            return FlashAttention3D._forward_from_qkv(
                self,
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
                kv_cos_sin=kv_cos_sin,
                bhld_wo_fn=bhld_wo_fn,
            )
        if q.ndim == 3:
            q = q.view(B, L, self.n_heads, self.head_dim)
            k = k.view(B, L, self.n_kv_heads, self.head_dim)
            v = v.view(B, L, self.n_kv_heads, self.head_dim)
        use_triton = (
            (self.backend != "pytorch")
            and _HAS_TRITON
            and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and (self.head_dim % 2 == 0)
            and (self.head_dim <= 512)
        )
        cos: torch.Tensor | None = None
        sin: torch.Tensor | None = None
        if self.use_3d_rope:
            assert thw is not None
            cos, sin = self._get_rope(thw, q.device, t_offset=0)

        sdpa_override = getattr(self, "_sdpa_override", None)
        want_bhld = bool(getattr(self, "_prefer_bhld_prep", False))

        if use_triton and (self.use_3d_rope or self.use_qk_norm or v0_resid is not None or want_bhld):
            q_p, k_p, v_p = vos_fa3d_qkv_prep_v1(
                q, k, v,
                q_norm_w=self.q_norm_w if self.use_qk_norm else None,
                k_norm_w=self.k_norm_w if self.use_qk_norm else None,
                cos=cos,
                sin=sin,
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
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, cos, sin, self.rms_norm_eps, use_triton, n_prefix_tokens)
                k = _apply_norm_and_3d_rope(k, self.k_norm_w, cos, sin, self.rms_norm_eps, use_triton, n_prefix_tokens)
            elif self.use_qk_norm:
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, None, None, self.rms_norm_eps, use_triton)
                k = _apply_norm_and_3d_rope(k, self.k_norm_w, None, None, self.rms_norm_eps, use_triton)
            if v0_resid is not None:
                if v_resid_lambda is None:
                    v = (0.5 * v.float() + 0.5 * v0_resid.float()).to(v.dtype)
                else:
                    lam = (
                        torch.sigmoid(v_resid_lambda.float())
                        if isinstance(v_resid_lambda, torch.Tensor)
                        else torch.sigmoid(torch.tensor(float(v_resid_lambda), device=v.device, dtype=torch.float32))
                    )
                    lam = lam.view(1, 1, -1 if lam.ndim == 1 and lam.shape[0] == self.n_kv_heads else 1, 1)
                    v = ((1.0 - lam) * v.float() + lam * v0_resid.float()).to(v.dtype)
            q_sdpa, k_sdpa, v_sdpa = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            k_ret, v_ret = (k, v) if return_kv else (None, None)

        causal_flag = self.is_causal if is_causal is None else bool(is_causal)
        if sdpa_override is not None:
            attn_out = sdpa_override(
                self, q_sdpa, k_sdpa, v_sdpa,
                attn_mask=attn_mask,
                is_causal=causal_flag and attn_mask is None,
                enable_gqa=self.enable_gqa,
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q_sdpa, k_sdpa, v_sdpa,
                attn_mask=attn_mask,
                is_causal=causal_flag and attn_mask is None,
                enable_gqa=self.enable_gqa,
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
        salience_map: torch.Tensor | None = None,
    ) -> Any:
        # Native-only features (#935-2): `asym_kv_pool` (pooled K/V + AsymKV RoPE) and `AsymKV-TopK`
        # (`salience_map`) live in native `FlashAttention3D.forward`; delegate instead of silently
        # projecting dense K/V (or raising `TypeError` on `salience_map`). Native forward re-enters our
        # `_forward_from_qkv`, which routes pooled `L_kv != L` / `kv_cos_sin` back to the native path.
        if (
            external_kv is not None
            or not self.has_kv_proj
            or self.wk is None
            or self.wv is None
            or bool(getattr(self, "asym_kv_pool", False))
            or salience_map is not None
        ):
            native_kw: dict[str, Any] = {}
            if salience_map is not None:
                native_kw["salience_map"] = salience_map
            return super().forward(
                x,
                grid_thw=grid_thw,
                is_causal=is_causal,
                attn_mask=attn_mask,
                n_prefix_tokens=n_prefix_tokens,
                external_kv=external_kv,
                return_kv=return_kv,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
                **native_kw,
            )

        is_5d = x.ndim == 5
        if is_5d:
            B, T, H, W, C_in = x.shape
            L = T * H * W
            x_flat = x.reshape(B, L, C_in)
            thw: tuple[int, int, int] | None = (T, H, W)
        elif x.ndim == 3:
            B, L, C_in = x.shape
            thw = grid_thw
            if self.use_3d_rope:
                if thw is None:
                    raise ValueError("grid_thw=(T, H, W) is required for 3D input [B, L, C] when use_3d_rope=True")
                if L != int(n_prefix_tokens) + thw[0] * thw[1] * thw[2]:
                    raise ValueError(f"L={L} does not match n_prefix_tokens={n_prefix_tokens} + grid_thw={thw}")
            x_flat = x
        else:
            raise ValueError(f"Expected 5D [B, T, H, W, C] or 3D [B, L, C], got {tuple(x.shape)}")
        if C_in != self.d_in:
            raise ValueError(f"Expected input channels C_in={self.d_in}, got {C_in}")

        q = self.wq(x_flat).view(B, L, self.n_heads, self.head_dim)
        k = self.wk(x_flat).view(B, L, self.n_kv_heads, self.head_dim)
        v = self.wv(x_flat).view(B, L, self.n_kv_heads, self.head_dim)

        return self._forward_from_qkv(
            q, k, v,
            B=B, L=L, thw=thw, is_5d=is_5d,
            is_causal=is_causal, attn_mask=attn_mask,
            n_prefix_tokens=n_prefix_tokens,
            return_kv=return_kv,
            v0_resid=v0_resid, v_resid_lambda=v_resid_lambda,
        )


def patch_fa3d_fused_prep(model: nn.Module, *, prefer_bhld: bool = False) -> dict[str, int]:
    """Patch eligible `FlashAttention3D` modules in-place with `FusedPrepFlashAttention3D`.

    Skips subclasses with `_skip_fused_shared_qkv=True` (e.g. `AsymKVFlashAttention3D`).
    Preserves all `wq/wk/wv/wo` `FP8Linear` objects, `state_dict()`, and `NorOKLS(2048)` compatibility.
    """
    patched = 0
    skipped = 0
    for mod in model.modules():
        if isinstance(mod, FlashAttention3D):
            if getattr(mod, "_skip_fused_shared_qkv", False) or (type(mod) is not FlashAttention3D and not isinstance(mod, FusedPrepFlashAttention3D)):
                skipped += 1
                continue
            if not isinstance(mod, FusedPrepFlashAttention3D):
                mod._orig_fa3d_cls = mod.__class__  # type: ignore[attr-defined]
                mod.__class__ = FusedPrepFlashAttention3D
            mod._prefer_bhld_prep = bool(prefer_bhld)  # type: ignore[attr-defined]
            patched += 1
    return {"patched": patched, "skipped": skipped}


def unpatch_fa3d_fused_prep(model: nn.Module) -> int:
    """Restore patched `FusedPrepFlashAttention3D` modules back to `FlashAttention3D`."""
    restored = 0
    for mod in model.modules():
        if isinstance(mod, FusedPrepFlashAttention3D):
            orig_cls = getattr(mod, "_orig_fa3d_cls", FlashAttention3D)
            mod.__class__ = orig_cls
            for attr in ("_orig_fa3d_cls", "_prefer_bhld_prep"):
                if hasattr(mod, attr):
                    delattr(mod, attr)
            restored += 1
    return restored


__all__ = [
    "FusedPrepFlashAttention3D",
    "fused_bhld_out_proj_mxfp8",
    "mxfp8_quant_bhld_to_blc_v1",
    "patch_fa3d_fused_prep",
    "unpatch_fa3d_fused_prep",
    "vos_fa3d_qkv_prep_v1",
]
