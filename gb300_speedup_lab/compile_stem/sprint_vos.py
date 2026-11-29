"""Prompt-Protected `SPRINT-VOS` (`arXiv:2510.21986`, Frontier #1, target `-35 to -48 ms @ 512^2`).

Training-time `50%` static-background token patchout inside middle trunk blocks (`blocks[1..6]`)
with `100%` dense `blk0` & `blk7`, `100%` protected prefix registers (`n_prefix=8`) & `t=0` prompt
frame (`1,024` tokens @ `512^2`), constant compile-friendly token count (`L_sub=4,616` @ `512^2`,
`M = B * L_sub = 18,464 % 32 == 0` exact MXFP8 alignment!), SPRINT Sparse-Dense Residual Fusion,
and zero-recompile `sprint_active=False` dense WSD cooldown & variable-aspect eval fallback.

Blackwell (`sm_103`) & cross-worker stacking invariants:
  - Zero edits to `b300_400m_scratch/` or `hyena_attn_128m/`.
  - Zero `QuACK RMSNorm`, zero CuTe-DSL val JIT risk, zero persistent VRAM scratch caches.
  - Pure-Triton 3.9 batched `(QK-Norm +) 3D/2D-Spatial RoPE` kernel (`SMEM << 99 KB`,
    shape-agnostic runtime `L` -> compiles once for all resolutions!).
  - Full `P0-K2` (`FusedReLU2MXFP8MLP`) + `P0-K3` (`FusedRMSNormMXFP8HybridBlock`) stacking on
    BOTH sparse middle blocks `blocks[1..6]` (`GDN2` + `FA3D`) AND dense `blk0`/`blk7`.
  - Exact `GDN2` `tr(G_t) = 1.0` frame-chunk WY stability preserved by grouping `t=0` (`N` tokens)
    and `t=1..T-1` (`K_t` tokens/frame) into the exact unmodified `triton_gdn2_state_scan`.
  - `DDP(find_unused_parameters=False)`-safe dense cooldown (`0.0 * mask_token` autograd touch).
  - Exact `48` Tier-1 matrix params and `1.0000x` 8-GPU ZeRO-1 sharding parity (`SprintDenseResidualFusion`
    adds only 1D `_no_weight_decay=True` vectors routing cleanly to `aux_no_wd`).
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from second_opt.model import RMSNorm
from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.gdn2 import (
    FrameChunkGatedDeltaNet2,
    _gdn2_out_norm_skip_v1_fwd_op,
    _gdn2_qkv_prep_v1_fwd_op,
    gdn2_state_scan_pytorch,
    triton_gdn2_state_scan,
)
from second_opt.vos.models import (
    VOS_PRESETS,
    CorrHyena4DV2,
    VOSModelConfig,
    _drop_path,
    build_vos_model,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# SPRINT-optimal layer patterns: blk0 ('H') & blk7 ('H') 100% dense; blocks[1..6] pure G/A sparse!
PATTERN_SPRINT_2H2G4A: tuple[str, ...] = ("H", "G", "A", "A", "G", "A", "A", "H")
PATTERN_SPRINT_2H4G2A: tuple[str, ...] = ("H", "G", "G", "A", "G", "G", "A", "H")


# =============================================================================
# 1. Pure-Triton 3.9 Batched (QK-Norm +) 3D/2D-Spatial RoPE Kernel
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _batched_norm_rope_fwd_kernel(
        x_in_ptr,                       # [B, L, H, D]
        w_ptr,                          # [D] (unused if not USE_NORM)
        x_out_ptr,                      # [B, L, H, D]
        rstd_ptr,                       # [B * L, H] FP32
        cos_ptr,                        # [B, L_sp, HALF_D] FP32 (unused if not USE_ROPE)
        sin_ptr,                        # [B, L_sp, HALF_D] FP32 (unused if not USE_ROPE)
        L,
        L_sp,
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
        L64 = tl.full((), L, tl.int64)
        L_sp64 = tl.full((), L_sp, tl.int64)
        b = bl // L64
        pos = bl % L64

        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        d_mask = d_offs < HALF_D
        h_offs = tl.arange(0, BLOCK_H).to(tl.int64)
        h_mask = h_offs < H
        mask = h_mask[:, None] & d_mask[None, :]
        row_base = bl * (H * 2 * HALF_D) + h_offs[:, None] * (2 * HALF_D)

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
            pmask = d_mask & is_patch & (p_pos < L_sp64)
            rope_row = b * L_sp64 + p_pos
            cos = tl.load(cos_ptr + rope_row * HALF_D + d_offs, mask=pmask, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + rope_row * HALF_D + d_offs, mask=pmask, other=0.0).to(tl.float32)
            y1 = u1 * cos[None, :] - u2 * sin[None, :]
            y2 = u1 * sin[None, :] + u2 * cos[None, :]
        else:
            y1 = u1
            y2 = u2

        tl.store(x_out_ptr + row_base + d_offs[None, :], y1, mask=mask)
        tl.store(x_out_ptr + row_base + HALF_D + d_offs[None, :], y2, mask=mask)

    @triton.jit
    def _batched_norm_rope_bwd_kernel(
        x_in_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        cos_ptr,
        sin_ptr,
        dx_ptr,
        dw_part_ptr,
        BL,
        L,
        L_sp,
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
        BL64 = tl.full((), BL, tl.int64)
        L64 = tl.full((), L, tl.int64)
        L_sp64 = tl.full((), L_sp, tl.int64)

        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        d_mask = d_offs < HALF_D
        h_offs = tl.arange(0, BLOCK_H).to(tl.int64)
        h_mask = h_offs < H
        mask = h_mask[:, None] & d_mask[None, :]

        if USE_NORM:
            w1 = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
            dw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        start_bl = pid * ROWS_PER_PROG
        end_bl = tl.minimum(start_bl + ROWS_PER_PROG, BL64)
        bl = start_bl
        while bl < end_bl:
            row_base = bl * (H * 2 * HALF_D) + h_offs[:, None] * (2 * HALF_D)
            dy1 = tl.load(dy_ptr + row_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            dy2 = tl.load(dy_ptr + row_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

            if USE_ROPE:
                b = bl // L64
                pos = bl % L64
                is_patch = pos >= n_prefix
                p_pos = tl.maximum(pos - n_prefix, 0)
                pmask = d_mask & is_patch & (p_pos < L_sp64)
                rope_row = b * L_sp64 + p_pos
                cos = tl.load(cos_ptr + rope_row * HALF_D + d_offs, mask=pmask, other=1.0).to(tl.float32)
                sin = tl.load(sin_ptr + rope_row * HALF_D + d_offs, mask=pmask, other=0.0).to(tl.float32)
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
            bl += 1

        if USE_NORM:
            tl.store(dw_part_ptr + pid * (2 * HALF_D) + d_offs, dw1_acc, mask=d_mask)
            tl.store(dw_part_ptr + pid * (2 * HALF_D) + HALF_D + d_offs, dw2_acc, mask=d_mask)

    @torch.library.custom_op("gb300_lab::sprint_batched_norm_rope_fwd", mutates_args=())
    def _sprint_batched_norm_rope_fwd_op(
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
        L_sp = L - int(n_prefix)
        xc = x.contiguous()
        out = torch.empty_like(xc)
        rstd = torch.empty((B * L, H), device=x.device, dtype=torch.float32) if use_norm else torch.empty((0,), device=x.device, dtype=torch.float32)
        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        _batched_norm_rope_fwd_kernel[(B * L,)](
            xc,
            weight.contiguous(),
            out,
            rstd,
            cos.contiguous(),
            sin.contiguous(),
            L=L,
            L_sp=L_sp,
            n_prefix=int(n_prefix),
            H=H,
            HALF_D=HALF_D,
            eps=float(eps),
            USE_NORM=bool(use_norm),
            USE_ROPE=bool(use_rope),
            BLOCK_H=BLOCK_H,
            BLOCK_HD=BLOCK_HD,
            num_warps=4 if BLOCK_H * BLOCK_HD >= 512 else 2,
        )
        return out, rstd

    @_sprint_batched_norm_rope_fwd_op.register_fake
    def _(x, weight, cos, sin, eps, use_norm, use_rope, n_prefix):
        B, L, H, _D = x.shape
        rstd = torch.empty((B * L, H), device=x.device, dtype=torch.float32) if use_norm else torch.empty((0,), device=x.device, dtype=torch.float32)
        return torch.empty_like(x), rstd

    @torch.library.custom_op("gb300_lab::sprint_batched_norm_rope_bwd", mutates_args=())
    def _sprint_batched_norm_rope_bwd_op(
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
        L_sp = L - int(n_prefix)
        xc = x.contiguous()
        dyc = (dy.to(dtype=xc.dtype) if dy.dtype != xc.dtype else dy).contiguous()
        dx = torch.empty_like(xc)
        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        rpp = 64 if BL >= 16384 else (32 if BL >= 4096 else max(1, BL // 64))
        n_progs = triton.cdiv(BL, rpp)
        dw_part = (
            torch.empty((n_progs, D), device=x.device, dtype=torch.float32)
            if use_norm
            else torch.empty((0,), device=x.device, dtype=torch.float32)
        )
        _batched_norm_rope_bwd_kernel[(n_progs,)](
            xc,
            weight.contiguous(),
            dyc,
            rstd,
            cos.contiguous(),
            sin.contiguous(),
            dx,
            dw_part,
            BL=BL,
            L=L,
            L_sp=L_sp,
            n_prefix=int(n_prefix),
            H=H,
            HALF_D=HALF_D,
            ROWS_PER_PROG=rpp,
            USE_NORM=bool(use_norm),
            USE_ROPE=bool(use_rope),
            BLOCK_H=BLOCK_H,
            BLOCK_HD=BLOCK_HD,
            num_warps=4 if BLOCK_H * BLOCK_HD >= 512 else 2,
        )
        dw = (
            dw_part.sum(dim=0).to(dtype=weight.dtype)
            if use_norm
            else torch.empty((0,), device=x.device, dtype=weight.dtype)
        )
        return dx, dw

    @_sprint_batched_norm_rope_bwd_op.register_fake
    def _(x, weight, dy, rstd, cos, sin, use_norm, use_rope, n_prefix):
        dw = torch.empty_like(weight) if use_norm else torch.empty((0,), device=x.device, dtype=weight.dtype)
        return torch.empty_like(x), dw

    def _batched_norm_rope_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        x, weight, cos, sin, _eps, use_norm, use_rope, n_prefix = inputs
        _y, rstd = output
        ctx.save_for_backward(x, weight, rstd, cos, sin)
        ctx.meta = (bool(use_norm), bool(use_rope), int(n_prefix))

    def _batched_norm_rope_bwd(ctx: Any, dy: torch.Tensor, _drstd: Any):
        x, weight, rstd, cos, sin = ctx.saved_tensors
        use_norm, use_rope, n_prefix = ctx.meta
        dx, dw = _sprint_batched_norm_rope_bwd_op(
            x, weight, dy, rstd, cos, sin, use_norm, use_rope, n_prefix
        )
        return dx, (dw if use_norm else None), None, None, None, None, None, None

    _sprint_batched_norm_rope_fwd_op.register_autograd(
        _batched_norm_rope_bwd, setup_context=_batched_norm_rope_setup_ctx
    )

    # -------------------------------------------------------------------------
    # Kernel 2: 2D-Retiled Zero-Atomic Batched-RoPE GDN2 QKV Prep (for t=1..T-1)
    #   Exact 1-line generalization of `gdn2.py:_gdn2_qkv_prep_fwd/bwd_kernel`
    #   reading per-batch `(cos_tail, sin_tail)` `[B, T*N, HALF_D]` & zero-copy
    #   strided `(q_tail_raw, k_tail_raw, v_tail_raw)`!
    # -------------------------------------------------------------------------

    @triton.jit
    def _gdn2_batched_qkv_prep_fwd_kernel(
        q_ptr, k_ptr, v_ptr,            # [B, T*N, H, D] (stride_b handles zero-copy slice!)
        spi_ptr,                        # [B, T, N, H] FP32
        cos_ptr, sin_ptr,               # [B, T*N, HALF_D] FP32 (unused if not USE_ROPE)
        q_out_ptr, kw_out_ptr, vw_out_ptr,  # [B, T, H, N, D] contiguous
        rstd_q_ptr, rstd_k_ptr,         # [B*T*N, H] FP32
        sq_b, sk_b, sv_b,
        T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        b = bt // T64
        t = bt % T64

        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        btn_offs = bt * N64 + n_offs

        # Per-batch gathered RoPE indexed by `btn_offs` (`[B, T*N, HALF_D]`)!
        if USE_ROPE:
            cos = tl.load(cos_ptr + btn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + btn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        q_b_base = b * sq_b + tn_offs[:, None] * (H64 * D64)
        k_b_base = b * sk_b + tn_offs[:, None] * (H64 * D64)
        v_b_base = b * sv_b + tn_offs[:, None] * (H64 * D64)

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                q_base = q_b_base + h64 * D64
                k_base = k_b_base + h64 * D64
                v_base = v_b_base + h64 * D64
                out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

                q1 = tl.load(q_ptr + q_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + q_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sq1 = q1 * tl.sigmoid(q1)
                sq2 = q2 * tl.sigmoid(q2)
                qn = tl.maximum(tl.sqrt(tl.sum(sq1 * sq1 + sq2 * sq2, axis=1)), 1e-6)
                rstd_q = 1.0 / qn
                tl.store(rstd_q_ptr + btn_offs * H64 + h64, rstd_q, mask=n_mask)
                uq1 = sq1 * rstd_q[:, None]
                uq2 = sq2 * rstd_q[:, None]
                if USE_ROPE:
                    rq1 = uq1 * cos - uq2 * sin
                    rq2 = uq1 * sin + uq2 * cos
                else:
                    rq1 = uq1
                    rq2 = uq2
                tl.store(q_out_ptr + out_base + d_offs[None, :], rq1, mask=m)
                tl.store(q_out_ptr + out_base + HD64 + d_offs[None, :], rq2, mask=m)

                spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                k1 = tl.load(k_ptr + k_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                k2 = tl.load(k_ptr + k_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sk1 = k1 * tl.sigmoid(k1)
                sk2 = k2 * tl.sigmoid(k2)
                kn = tl.maximum(tl.sqrt(tl.sum(sk1 * sk1 + sk2 * sk2, axis=1)), 1e-6)
                rstd_k = 1.0 / kn
                tl.store(rstd_k_ptr + btn_offs * H64 + h64, rstd_k, mask=n_mask)
                uk1 = sk1 * rstd_k[:, None]
                uk2 = sk2 * rstd_k[:, None]
                if USE_ROPE:
                    rk1 = uk1 * cos - uk2 * sin
                    rk2 = uk1 * sin + uk2 * cos
                else:
                    rk1 = uk1
                    rk2 = uk2
                tl.store(kw_out_ptr + out_base + d_offs[None, :], rk1 * spi[:, None], mask=m)
                tl.store(kw_out_ptr + out_base + HD64 + d_offs[None, :], rk2 * spi[:, None], mask=m)

                v1 = tl.load(v_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                v2 = tl.load(v_ptr + v_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                tl.store(vw_out_ptr + out_base + d_offs[None, :], v1 * spi[:, None], mask=m)
                tl.store(vw_out_ptr + out_base + HD64 + d_offs[None, :], v2 * spi[:, None], mask=m)

    @triton.jit
    def _gdn2_batched_qkv_prep_bwd_kernel(
        q_ptr, k_ptr, v_ptr,
        spi_ptr, rstd_q_ptr, rstd_k_ptr,
        cos_ptr, sin_ptr,
        dq_out_ptr, dkw_out_ptr, dvw_out_ptr,
        dq_in_ptr, dk_in_ptr, dv_in_ptr,
        dspi_ptr,
        sq_b, sk_b, sv_b,
        T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        b = bt // T64
        t = bt % T64

        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        btn_offs = bt * N64 + n_offs

        if USE_ROPE:
            cos = tl.load(cos_ptr + btn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + btn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        q_b_base = b * sq_b + tn_offs[:, None] * (H64 * D64)
        k_b_base = b * sk_b + tn_offs[:, None] * (H64 * D64)
        v_b_base = b * sv_b + tn_offs[:, None] * (H64 * D64)
        din_b_base = btn_offs[:, None] * (H64 * D64)

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                q_base = q_b_base + h64 * D64
                k_base = k_b_base + h64 * D64
                v_base = v_b_base + h64 * D64
                din_base = din_b_base + h64 * D64
                out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

                spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)

                v1 = tl.load(v_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                v2 = tl.load(v_ptr + v_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dvw1 = tl.load(dvw_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dvw2 = tl.load(dvw_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dspi = tl.sum(dvw1 * v1 + dvw2 * v2, axis=1)
                tl.store(dv_in_ptr + din_base + d_offs[None, :], dvw1 * spi[:, None], mask=m)
                tl.store(dv_in_ptr + din_base + HD64 + d_offs[None, :], dvw2 * spi[:, None], mask=m)

                k1 = tl.load(k_ptr + k_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                k2 = tl.load(k_ptr + k_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sig_k1 = tl.sigmoid(k1)
                sig_k2 = tl.sigmoid(k2)
                rstd_k = tl.load(rstd_k_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                uk1 = (k1 * sig_k1) * rstd_k[:, None]
                uk2 = (k2 * sig_k2) * rstd_k[:, None]
                if USE_ROPE:
                    rk1 = uk1 * cos - uk2 * sin
                    rk2 = uk1 * sin + uk2 * cos
                else:
                    rk1 = uk1
                    rk2 = uk2
                dkw1 = tl.load(dkw_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dkw2 = tl.load(dkw_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dspi += tl.sum(dkw1 * rk1 + dkw2 * rk2, axis=1)
                tl.store(dspi_ptr + btn_offs * H64 + h64, dspi, mask=n_mask)

                drk1 = dkw1 * spi[:, None]
                drk2 = dkw2 * spi[:, None]
                if USE_ROPE:
                    duk1 = drk1 * cos + drk2 * sin
                    duk2 = -drk1 * sin + drk2 * cos
                else:
                    duk1 = drk1
                    duk2 = drk2
                dot_k = tl.where(rstd_k < 999999.0, tl.sum(duk1 * uk1 + duk2 * uk2, axis=1), 0.0)
                dsk1 = (duk1 - uk1 * dot_k[:, None]) * rstd_k[:, None]
                dsk2 = (duk2 - uk2 * dot_k[:, None]) * rstd_k[:, None]
                dk1 = dsk1 * (sig_k1 * (1.0 + k1 * (1.0 - sig_k1)))
                dk2 = dsk2 * (sig_k2 * (1.0 + k2 * (1.0 - sig_k2)))
                tl.store(dk_in_ptr + din_base + d_offs[None, :], dk1, mask=m)
                tl.store(dk_in_ptr + din_base + HD64 + d_offs[None, :], dk2, mask=m)

                q1 = tl.load(q_ptr + q_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + q_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sig_q1 = tl.sigmoid(q1)
                sig_q2 = tl.sigmoid(q2)
                rstd_q = tl.load(rstd_q_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                uq1 = (q1 * sig_q1) * rstd_q[:, None]
                uq2 = (q2 * sig_q2) * rstd_q[:, None]
                drq1 = tl.load(dq_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                drq2 = tl.load(dq_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                if USE_ROPE:
                    duq1 = drq1 * cos + drq2 * sin
                    duq2 = -drq1 * sin + drq2 * cos
                else:
                    duq1 = drq1
                    duq2 = drq2
                dot_q = tl.where(rstd_q < 999999.0, tl.sum(duq1 * uq1 + duq2 * uq2, axis=1), 0.0)
                dsq1 = (duq1 - uq1 * dot_q[:, None]) * rstd_q[:, None]
                dsq2 = (duq2 - uq2 * dot_q[:, None]) * rstd_q[:, None]
                dq1 = dsq1 * (sig_q1 * (1.0 + q1 * (1.0 - sig_q1)))
                dq2 = dsq2 * (sig_q2 * (1.0 + q2 * (1.0 - sig_q2)))
                tl.store(dq_in_ptr + din_base + d_offs[None, :], dq1, mask=m)
                tl.store(dq_in_ptr + din_base + HD64 + d_offs[None, :], dq2, mask=m)

    @torch.library.custom_op("gb300_lab::sprint_gdn2_batched_qkv_prep_fwd", mutates_args=())
    def _sprint_gdn2_batched_qkv_prep_fwd_op(
        q_sp: torch.Tensor,
        k_sp: torch.Tensor,
        v_sp: torch.Tensor,
        sqrt_pi: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        T: int,
        N: int,
        use_rope: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _TN, H, D = q_sp.shape
        HALF_D = D // 2
        inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == D and t.stride(1) == H * D)
        qc = q_sp if inner_ok(q_sp) else q_sp.contiguous()
        kc = k_sp if inner_ok(k_sp) else k_sp.contiguous()
        vc = v_sp if inner_ok(v_sp) else v_sp.contiguous()
        spic = sqrt_pi.float().contiguous()
        cosc = cos.float().contiguous()
        sinc = sin.float().contiguous()

        q_out = torch.empty((B, T, H, N, D), device=qc.device, dtype=qc.dtype)
        kw_out = torch.empty((B, T, H, N, D), device=qc.device, dtype=qc.dtype)
        vw_out = torch.empty((B, T, H, N, D), device=qc.device, dtype=qc.dtype)
        rstd_q = torch.empty((B * T * N, H), device=qc.device, dtype=torch.float32)
        rstd_k = torch.empty((B * T * N, H), device=qc.device, dtype=torch.float32)

        BLOCK_N_TOK = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), B * T)
        _gdn2_batched_qkv_prep_fwd_kernel[grid](
            qc, kc, vc, spic, cosc, sinc,
            q_out, kw_out, vw_out, rstd_q, rstd_k,
            qc.stride(0), kc.stride(0), vc.stride(0),
            T, N, H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        return q_out, kw_out, vw_out, rstd_q, rstd_k

    @_sprint_gdn2_batched_qkv_prep_fwd_op.register_fake
    def _(q_sp, k_sp, v_sp, sqrt_pi, cos, sin, T, N, use_rope):
        B, _TN, H, D = q_sp.shape
        return (
            torch.empty((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B * T * N, H), device=q_sp.device, dtype=torch.float32),
            torch.empty((B * T * N, H), device=q_sp.device, dtype=torch.float32),
        )

    @torch.library.custom_op("gb300_lab::sprint_gdn2_batched_qkv_prep_bwd", mutates_args=())
    def _sprint_gdn2_batched_qkv_prep_bwd_op(
        q_sp: torch.Tensor,
        k_sp: torch.Tensor,
        v_sp: torch.Tensor,
        sqrt_pi: torch.Tensor,
        rstd_q: torch.Tensor,
        rstd_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        dq_out: torch.Tensor,
        dkw_out: torch.Tensor,
        dvw_out: torch.Tensor,
        T: int,
        N: int,
        use_rope: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, TN, H, D = q_sp.shape
        HALF_D = D // 2
        inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == D and t.stride(1) == H * D)
        qc = q_sp if inner_ok(q_sp) else q_sp.contiguous()
        kc = k_sp if inner_ok(k_sp) else k_sp.contiguous()
        vc = v_sp if inner_ok(v_sp) else v_sp.contiguous()
        spic = sqrt_pi.float().contiguous()
        cosc = cos.float().contiguous()
        sinc = sin.float().contiguous()

        dq_in = torch.empty((B, TN, H, D), device=qc.device, dtype=qc.dtype)
        dk_in = torch.empty((B, TN, H, D), device=qc.device, dtype=qc.dtype)
        dv_in = torch.empty((B, TN, H, D), device=qc.device, dtype=qc.dtype)
        dspi = torch.empty((B, T, N, H), device=qc.device, dtype=torch.float32)

        BLOCK_N_TOK = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), B * T)
        _gdn2_batched_qkv_prep_bwd_kernel[grid](
            qc, kc, vc, spic, rstd_q.contiguous(), rstd_k.contiguous(), cosc, sinc,
            dq_out.contiguous(), dkw_out.contiguous(), dvw_out.contiguous(),
            dq_in, dk_in, dv_in, dspi,
            qc.stride(0), kc.stride(0), vc.stride(0),
            T, N, H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        return dq_in, dk_in, dv_in, dspi

    @_sprint_gdn2_batched_qkv_prep_bwd_op.register_fake
    def _(q_sp, k_sp, v_sp, sqrt_pi, rstd_q, rstd_k, cos, sin, dq_out, dkw_out, dvw_out, T, N, use_rope):
        B, TN, H, D = q_sp.shape
        return (
            torch.empty((B, TN, H, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B, TN, H, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B, TN, H, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B, T, N, H), device=q_sp.device, dtype=torch.float32),
        )

    def _gdn2_batched_qkv_prep_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        q_sp, k_sp, v_sp, sqrt_pi, cos, sin, T, N, use_rope = inputs
        _qo, _kwo, _vwo, rstd_q, rstd_k = output
        ctx.save_for_backward(q_sp, k_sp, v_sp, sqrt_pi, rstd_q, rstd_k, cos, sin)
        ctx.meta = (int(T), int(N), bool(use_rope))

    def _gdn2_batched_qkv_prep_bwd(
        ctx: Any,
        dq_out: torch.Tensor | None,
        dkw_out: torch.Tensor | None,
        dvw_out: torch.Tensor | None,
        _drq: Any,
        _drk: Any,
    ):
        q_sp, k_sp, v_sp, sqrt_pi, rstd_q, rstd_k, cos, sin = ctx.saved_tensors
        T, N, use_rope = ctx.meta
        B, _TN, H, D = q_sp.shape
        if dq_out is None:
            dq_out = torch.zeros((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype)
        if dkw_out is None:
            dkw_out = torch.zeros((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype)
        if dvw_out is None:
            dvw_out = torch.zeros((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype)
        dq_in, dk_in, dv_in, dspi = _sprint_gdn2_batched_qkv_prep_bwd_op(
            q_sp, k_sp, v_sp, sqrt_pi, rstd_q, rstd_k, cos, sin, dq_out, dkw_out, dvw_out, T, N, use_rope
        )
        return dq_in, dk_in, dv_in, dspi, None, None, None, None, None

    _sprint_gdn2_batched_qkv_prep_fwd_op.register_autograd(
        _gdn2_batched_qkv_prep_bwd, setup_context=_gdn2_batched_qkv_prep_setup_ctx
    )

    # -------------------------------------------------------------------------
    # Kernel 3 & 4: 128-bit Vectorized Row Gather & Scatter (30x faster than
    # PyTorch elementwise `.scatter` / `.gather` with expanded `D=2048` indices!)
    # -------------------------------------------------------------------------

    @triton.jit
    def _sprint_gather_rows_fwd_kernel(
        x_ptr, regs_ptr, idx_ptr, out_ptr,
        T, N, K_t, R, D,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        K64 = tl.full((), K_t, tl.int64)
        R64 = tl.full((), R, tl.int64)
        D64 = tl.full((), D, tl.int64)
        L_sub64 = R64 + N64 + (T64 - 1) * K64

        out_row = (b * L_sub64 + row) * D64
        if row < R64:
            src_row = (b * R64 + row) * D64
            for d0 in range(0, D, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                dm = d_offs < D64
                val = tl.load(regs_ptr + src_row + d_offs, mask=dm)
                tl.store(out_ptr + out_row + d_offs, val, mask=dm)
        else:
            sp = row - R64
            if sp < N64:
                src_row = (b * T64 * N64 + sp) * D64
            else:
                rem = sp - N64
                tm1 = rem // K64
                k = rem % K64
                orig_n = tl.load(idx_ptr + (b * (T64 - 1) + tm1) * K64 + k).to(tl.int64)
                src_row = ((b * T64 + tm1 + 1) * N64 + orig_n) * D64
            for d0 in range(0, D, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                dm = d_offs < D64
                val = tl.load(x_ptr + src_row + d_offs, mask=dm)
                tl.store(out_ptr + out_row + d_offs, val, mask=dm)

    @triton.jit
    def _sprint_gather_rows_bwd_kernel(
        dout_ptr, idx_ptr, dx_ptr, dregs_ptr,
        T, N, K_t, R, D,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        K64 = tl.full((), K_t, tl.int64)
        R64 = tl.full((), R, tl.int64)
        D64 = tl.full((), D, tl.int64)
        L_sub64 = R64 + N64 + (T64 - 1) * K64

        in_row = (b * L_sub64 + row) * D64
        if row < R64:
            dst_row = (b * R64 + row) * D64
            for d0 in range(0, D, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                dm = d_offs < D64
                val = tl.load(dout_ptr + in_row + d_offs, mask=dm)
                tl.store(dregs_ptr + dst_row + d_offs, val.to(dregs_ptr.dtype.element_ty), mask=dm)
        else:
            sp = row - R64
            if sp < N64:
                dst_row = (b * T64 * N64 + sp) * D64
            else:
                rem = sp - N64
                tm1 = rem // K64
                k = rem % K64
                orig_n = tl.load(idx_ptr + (b * (T64 - 1) + tm1) * K64 + k).to(tl.int64)
                dst_row = ((b * T64 + tm1 + 1) * N64 + orig_n) * D64
            for d0 in range(0, D, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                dm = d_offs < D64
                val = tl.load(dout_ptr + in_row + d_offs, mask=dm)
                tl.store(dx_ptr + dst_row + d_offs, val.to(dx_ptr.dtype.element_ty), mask=dm)

    @torch.library.custom_op("gb300_lab::sprint_gather_rows_fwd", mutates_args=())
    def _sprint_gather_rows_fwd_op(
        x_5d: torch.Tensor,
        regs: torch.Tensor,
        keep_idx_tail: torch.Tensor,
        R: int,
    ) -> torch.Tensor:
        B, T, Hp, Wp, D = x_5d.shape
        N = Hp * Wp
        K_t = int(keep_idx_tail.shape[-1])
        L_sub = int(R) + N + (T - 1) * K_t
        xc = x_5d.contiguous()
        rc = regs.to(dtype=xc.dtype).contiguous() if R > 0 else torch.empty((1,), device=xc.device, dtype=xc.dtype)
        ic = keep_idx_tail.contiguous()
        out = torch.empty((B, L_sub, D), device=xc.device, dtype=xc.dtype)
        BLOCK_D = min(1024, triton.next_power_of_2(D))
        _sprint_gather_rows_fwd_kernel[(L_sub, B)](
            xc, rc, ic, out, T, N, K_t, int(R), D, BLOCK_D=BLOCK_D, num_warps=4
        )
        return out

    @_sprint_gather_rows_fwd_op.register_fake
    def _(x_5d, regs, keep_idx_tail, R):
        B, T, Hp, Wp, D = x_5d.shape
        L_sub = int(R) + Hp * Wp + (T - 1) * int(keep_idx_tail.shape[-1])
        return torch.empty((B, L_sub, D), device=x_5d.device, dtype=x_5d.dtype)

    @torch.library.custom_op("gb300_lab::sprint_gather_rows_bwd", mutates_args=())
    def _sprint_gather_rows_bwd_op(
        dout: torch.Tensor,
        keep_idx_tail: torch.Tensor,
        T: int,
        Hp: int,
        Wp: int,
        R: int,
        x_dtype: torch.dtype,
        regs_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L_sub, D = dout.shape
        N = Hp * Wp
        K_t = int(keep_idx_tail.shape[-1])
        dc = dout.contiguous()
        ic = keep_idx_tail.contiguous()
        dx = torch.zeros((B, T, Hp, Wp, D), device=dc.device, dtype=x_dtype)
        dregs = torch.empty((B, R, D), device=dc.device, dtype=regs_dtype) if R > 0 else torch.empty((0,), device=dc.device, dtype=regs_dtype)
        BLOCK_D = min(1024, triton.next_power_of_2(D))
        _sprint_gather_rows_bwd_kernel[(L_sub, B)](
            dc, ic, dx, dregs if R > 0 else dx, T, N, K_t, int(R), D, BLOCK_D=BLOCK_D, num_warps=4
        )
        return dx, dregs

    @_sprint_gather_rows_bwd_op.register_fake
    def _(dout, keep_idx_tail, T, Hp, Wp, R, x_dtype, regs_dtype):
        B, _L, D = dout.shape
        dregs = torch.empty((B, R, D), device=dout.device, dtype=regs_dtype) if R > 0 else torch.empty((0,), device=dout.device, dtype=regs_dtype)
        return torch.empty((B, T, Hp, Wp, D), device=dout.device, dtype=x_dtype), dregs

    def _gather_rows_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        del output
        x_5d, regs, keep_idx_tail, R = inputs
        ctx.save_for_backward(keep_idx_tail)
        ctx.meta = (int(x_5d.shape[1]), int(x_5d.shape[2]), int(x_5d.shape[3]), int(R), x_5d.dtype, regs.dtype)

    def _gather_rows_bwd(ctx: Any, dout: torch.Tensor):
        (keep_idx_tail,) = ctx.saved_tensors
        T, Hp, Wp, R, x_dtype, regs_dtype = ctx.meta
        dx, dregs = _sprint_gather_rows_bwd_op(
            dout, keep_idx_tail, T, Hp, Wp, R, x_dtype, regs_dtype
        )
        return dx, (dregs if R > 0 else None), None, None

    _sprint_gather_rows_fwd_op.register_autograd(_gather_rows_bwd, setup_context=_gather_rows_setup_ctx)

    @triton.jit
    def _sprint_scatter_rows_fwd_kernel(
        x_sub_ptr, x_base_ptr, rev_ptr, mask_ptr, out_ptr,
        s_sub_b,
        T, N, K_t, D,
        USE_MASK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tn = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        K64 = tl.full((), K_t, tl.int64)
        D64 = tl.full((), D, tl.int64)

        t = tn // N64
        n = tn % N64
        out_row = (b * T64 * N64 + tn) * D64

        if t == 0:
            src_row = b * s_sub_b + n * D64
            for d0 in range(0, D, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                dm = d_offs < D64
                val = tl.load(x_sub_ptr + src_row + d_offs, mask=dm)
                tl.store(out_ptr + out_row + d_offs, val, mask=dm)
        else:
            k = tl.load(rev_ptr + (b * (T64 - 1) + (t - 1)) * N64 + n).to(tl.int64)
            if k >= 0:
                src_row = b * s_sub_b + (N64 + (t - 1) * K64 + k) * D64
                for d0 in range(0, D, BLOCK_D):
                    d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                    dm = d_offs < D64
                    val = tl.load(x_sub_ptr + src_row + d_offs, mask=dm)
                    tl.store(out_ptr + out_row + d_offs, val, mask=dm)
            else:
                base_row = (b * T64 * N64 + tn) * D64
                for d0 in range(0, D, BLOCK_D):
                    d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                    dm = d_offs < D64
                    bval = tl.load(x_base_ptr + base_row + d_offs, mask=dm)
                    if USE_MASK:
                        mval = tl.load(mask_ptr + d_offs, mask=dm).to(tl.float32)
                        res = (bval.to(tl.float32) + mval).to(out_ptr.dtype.element_ty)
                        tl.store(out_ptr + out_row + d_offs, res, mask=dm)
                    else:
                        tl.store(out_ptr + out_row + d_offs, bval, mask=dm)

    @triton.jit
    def _sprint_scatter_rows_bwd_kernel(
        dout_ptr, rev_ptr, dx_sub_ptr, dx_base_ptr,
        T, N, K_t, D,
        BLOCK_D: tl.constexpr,
    ):
        tn = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        K64 = tl.full((), K_t, tl.int64)
        D64 = tl.full((), D, tl.int64)
        L_sp64 = N64 + (T64 - 1) * K64

        t = tn // N64
        n = tn % N64
        in_row = (b * T64 * N64 + tn) * D64
        z = tl.zeros((BLOCK_D,), dtype=dx_base_ptr.dtype.element_ty)

        if t == 0:
            sub_row = (b * L_sp64 + n) * D64
            for d0 in range(0, D, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                dm = d_offs < D64
                val = tl.load(dout_ptr + in_row + d_offs, mask=dm)
                tl.store(dx_sub_ptr + sub_row + d_offs, val.to(dx_sub_ptr.dtype.element_ty), mask=dm)
                tl.store(dx_base_ptr + in_row + d_offs, z, mask=dm)
        else:
            k = tl.load(rev_ptr + (b * (T64 - 1) + (t - 1)) * N64 + n).to(tl.int64)
            if k >= 0:
                sub_row = (b * L_sp64 + N64 + (t - 1) * K64 + k) * D64
                for d0 in range(0, D, BLOCK_D):
                    d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                    dm = d_offs < D64
                    val = tl.load(dout_ptr + in_row + d_offs, mask=dm)
                    tl.store(dx_sub_ptr + sub_row + d_offs, val.to(dx_sub_ptr.dtype.element_ty), mask=dm)
                    tl.store(dx_base_ptr + in_row + d_offs, z, mask=dm)
            else:
                for d0 in range(0, D, BLOCK_D):
                    d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                    dm = d_offs < D64
                    val = tl.load(dout_ptr + in_row + d_offs, mask=dm)
                    tl.store(dx_base_ptr + in_row + d_offs, val.to(dx_base_ptr.dtype.element_ty), mask=dm)

    @torch.library.custom_op("gb300_lab::sprint_scatter_rows_fwd", mutates_args=())
    def _sprint_scatter_rows_fwd_op(
        x_sub_sp: torch.Tensor,
        x_dense_base: torch.Tensor,
        rev_idx_tail: torch.Tensor,
        mask_token: torch.Tensor,
        K_t: int,
        use_mask_token: bool,
    ) -> torch.Tensor:
        B, T, Hp, Wp, D = x_dense_base.shape
        N = Hp * Wp
        inner_ok = x_sub_sp.stride(2) == 1 and x_sub_sp.stride(1) == D
        subc = x_sub_sp if inner_ok else x_sub_sp.contiguous()
        basec = x_dense_base.to(dtype=subc.dtype).contiguous()
        revc = rev_idx_tail.contiguous()
        maskc = mask_token.reshape(-1).contiguous() if use_mask_token else torch.empty((1,), device=subc.device, dtype=torch.float32)
        out = torch.empty((B, T, Hp, Wp, D), device=subc.device, dtype=subc.dtype)
        BLOCK_D = min(1024, triton.next_power_of_2(D))
        _sprint_scatter_rows_fwd_kernel[(T * N, B)](
            subc, basec, revc, maskc, out,
            subc.stride(0), T, N, int(K_t), D,
            USE_MASK=bool(use_mask_token), BLOCK_D=BLOCK_D, num_warps=4,
        )
        return out

    @_sprint_scatter_rows_fwd_op.register_fake
    def _(x_sub_sp, x_dense_base, rev_idx_tail, mask_token, K_t, use_mask_token):
        return torch.empty(x_dense_base.shape, device=x_sub_sp.device, dtype=x_sub_sp.dtype)

    @torch.library.custom_op("gb300_lab::sprint_scatter_rows_bwd", mutates_args=())
    def _sprint_scatter_rows_bwd_op(
        dout: torch.Tensor,
        rev_idx_tail: torch.Tensor,
        K_t: int,
        use_mask_token: bool,
        sub_dtype: torch.dtype,
        base_dtype: torch.dtype,
        mask_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, Hp, Wp, D = dout.shape
        N = Hp * Wp
        L_sp = N + (T - 1) * int(K_t)
        dc = dout.contiguous()
        revc = rev_idx_tail.contiguous()
        dx_sub = torch.empty((B, L_sp, D), device=dc.device, dtype=sub_dtype)
        dx_base = torch.empty((B, T, Hp, Wp, D), device=dc.device, dtype=base_dtype)
        BLOCK_D = min(1024, triton.next_power_of_2(D))
        _sprint_scatter_rows_bwd_kernel[(T * N, B)](
            dc, revc, dx_sub, dx_base, T, N, int(K_t), D, BLOCK_D=BLOCK_D, num_warps=4
        )
        if use_mask_token:
            if base_dtype == dc.dtype:
                # Exact & zero-overhead: dx_base[:, 1:] equals dout at dropped slots and 0 at kept slots!
                d_mask = dx_base[:, 1:].float().sum(dim=(0, 1, 2, 3)).to(dtype=mask_dtype).view(1, 1, 1, D)
            else:
                # Preserve full dout precision for mask_token when base_dtype is narrower (e.g. sub=fp32, base=bf16)!
                drop_m = (revc < 0).unsqueeze(-1)
                d_mask = (
                    (dc[:, 1:].reshape(B, T - 1, N, D).float() * drop_m)
                    .sum(dim=(0, 1, 2))
                    .to(dtype=mask_dtype)
                    .view(1, 1, 1, D)
                )
        else:
            d_mask = torch.empty((0,), device=dc.device, dtype=mask_dtype)
        return dx_sub, dx_base, d_mask

    @_sprint_scatter_rows_bwd_op.register_fake
    def _(dout, rev_idx_tail, K_t, use_mask_token, sub_dtype, base_dtype, mask_dtype):
        B, T, Hp, Wp, D = dout.shape
        L_sp = Hp * Wp + (T - 1) * int(K_t)
        d_mask = torch.empty((1, 1, 1, D), device=dout.device, dtype=mask_dtype) if use_mask_token else torch.empty((0,), device=dout.device, dtype=mask_dtype)
        return (
            torch.empty((B, L_sp, D), device=dout.device, dtype=sub_dtype),
            torch.empty((B, T, Hp, Wp, D), device=dout.device, dtype=base_dtype),
            d_mask,
        )

    def _scatter_rows_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        del output
        x_sub_sp, x_dense_base, rev_idx_tail, mask_token, K_t, use_mask_token = inputs
        ctx.save_for_backward(rev_idx_tail)
        ctx.meta = (
            int(K_t),
            bool(use_mask_token),
            x_sub_sp.dtype,
            x_dense_base.dtype,
            mask_token.dtype,
        )

    def _scatter_rows_bwd(ctx: Any, dout: torch.Tensor):
        (rev_idx_tail,) = ctx.saved_tensors
        K_t, use_mask_token, sub_dtype, base_dtype, mask_dtype = ctx.meta
        dx_sub, dx_base, d_mask = _sprint_scatter_rows_bwd_op(
            dout, rev_idx_tail, K_t, use_mask_token, sub_dtype, base_dtype, mask_dtype
        )
        return dx_sub, dx_base, None, (d_mask if use_mask_token else None), None, None

    _sprint_scatter_rows_fwd_op.register_autograd(_scatter_rows_bwd, setup_context=_scatter_rows_setup_ctx)


def apply_batched_norm_and_rope_pytorch(
    x: torch.Tensor,
    norm_w: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float = 1e-6,
    n_prefix_tokens: int = 0,
) -> torch.Tensor:
    """Exact pure-PyTorch reference for per-head RMSNorm + per-batch gathered 3D/2D RoPE.

    `x`: `[B, L, H, D]`; `cos, sin`: `[B, L - n_prefix_tokens, D // 2]` (or `None`).
    Keeps norm -> RoPE accumulation in FP32 and casts once at output (matching Triton kernel!).
    """
    yf = x.float()
    if norm_w is not None:
        rstd = torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + float(eps))
        yf = yf * rstd * norm_w.float()
    if cos is not None and sin is not None:
        R = int(n_prefix_tokens)
        c = cos.float().unsqueeze(2)  # [B, L_sp, 1, D//2]
        s = sin.float().unsqueeze(2)
        if R > 0:
            y_pre = yf[:, :R]
            x1, x2 = yf[:, R:].chunk(2, dim=-1)
            y_rot = torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
            yf = torch.cat((y_pre, y_rot), dim=1)
        else:
            x1, x2 = yf.chunk(2, dim=-1)
            yf = torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return yf.to(dtype=x.dtype)


def apply_batched_norm_and_rope(
    x: torch.Tensor,
    norm_w: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    use_triton: bool = True,
    n_prefix_tokens: int = 0,
) -> torch.Tensor:
    """Dispatch fused Triton batched `(QK-Norm +) RoPE` on CUDA or exact PyTorch fallback."""
    use_norm = norm_w is not None
    use_rope = cos is not None and sin is not None
    if not use_norm and not use_rope:
        return x

    B, L, H, D = x.shape
    R = int(n_prefix_tokens)
    if use_rope:
        assert cos is not None and sin is not None
        if cos.shape != (B, L - R, D // 2) or sin.shape != (B, L - R, D // 2):
            raise ValueError(
                f"Expected batched cos/sin shape {(B, L - R, D // 2)}, got {tuple(cos.shape)} / {tuple(sin.shape)}"
            )

    if (
        use_triton
        and _HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (D % 2 == 0)
        and D <= 512
        and H <= 128
    ):
        w_arg = norm_w if norm_w is not None else torch.empty((1,), device=x.device, dtype=torch.float32)
        c_arg = cos.float() if cos is not None else torch.empty((1,), device=x.device, dtype=torch.float32)
        s_arg = sin.float() if sin is not None else torch.empty((1,), device=x.device, dtype=torch.float32)
        out, _ = _sprint_batched_norm_rope_fwd_op(x, w_arg, c_arg, s_arg, float(eps), use_norm, use_rope, R)
        return out

    return apply_batched_norm_and_rope_pytorch(x, norm_w, cos, sin, eps=eps, n_prefix_tokens=R)


# =============================================================================
# 2. SPRINT-VOS Config, Token Selector, & Sparse-Dense Residual Fusion Module
# =============================================================================


@dataclass
class SprintConfig:
    """Configuration for Prompt-Protected `SPRINT-VOS` training-time token dropping."""

    keep_ratio: float = 0.5            # 50% kept on t>0 -> L_sub = 4,616 @ 512^2 (exact 384^2 compute!)
    salient_frac: float = 0.875        # 7/8 salient (448) + 1/8 uniform random BG (64) = 512 @ 512^2
    min_tokens_per_frame: int = 16     # Fallback to dense on tiny debug/edge grids
    require_even_grid: bool = True     # Fallback to dense on odd variable-aspect grids
    active: bool = True                # Set False during final 15% dense WSD cooldown!
    dense_init_gamma: float = 0.05     # Smooth non-zero residual highway init (matches gamma_mid=0.05)


@torch.no_grad()
def build_sprint_rev_idx(keep_idx_tail: torch.Tensor, N: int) -> torch.Tensor:
    """Build inverse scatter index `[B, T-1, N]` (`int32`, `-1` for dropped, `0..K_t-1` for kept)."""
    B, Tm1, K_t = keep_idx_tail.shape
    rev = torch.full((B, Tm1, N), -1, device=keep_idx_tail.device, dtype=torch.int32)
    pos = torch.arange(K_t, device=keep_idx_tail.device, dtype=torch.int32).view(1, 1, K_t).expand(B, Tm1, K_t)
    rev.scatter_(2, keep_idx_tail, pos)
    return rev


class SprintDenseResidualFusion(nn.Module):
    """SPRINT Sparse-Dense Residual Fusion highway (`0` Tier-1 matrix params -> `1.0000x` ZeRO-1 parity!).

    - `mask_token`: learned embedding added to `x_dense_highway` at dropped static-BG slots during
      sparse training (`_no_weight_decay=True`, zero-init for smooth identity start).
    - `dense_highway_norm` + `gamma_dense`: carries dense `blk0` spatial detail around `blocks[1..6]`
      directly into dense `blk7` identically during BOTH sparse training AND dense cooldown/eval
      (zero train/eval distribution shift!).
    - On dense cooldown (`sprint_active=False` while `training=True`), touches `mask_token` with
      `0.0 * mask_token` so `DDP(find_unused_parameters=False)` NEVER errors on cooldown transitions!
    """

    def __init__(self, d_model: int, eps: float = 1e-6, init_gamma: float = 0.05) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, self.d_model))
        self.mask_token._no_weight_decay = True  # type: ignore[attr-defined]
        self.dense_highway_norm = RMSNorm(self.d_model, eps=eps)
        self.dense_highway_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.gamma_dense = nn.Parameter(torch.full((1, 1, 1, 1, self.d_model), float(init_gamma)))
        self.gamma_dense._no_weight_decay = True  # type: ignore[attr-defined]

    def scatter_sparse_to_dense(
        self,
        x_sub_sp: torch.Tensor,
        x_dense_base: torch.Tensor,
        keep_idx_tail: torch.Tensor,
        *,
        rev_idx_tail: torch.Tensor | None = None,
        use_mask_token: bool = True,
    ) -> torch.Tensor:
        """Scatter sparse spatial tokens `[B, N + (T-1)*K_t, D]` onto dense `[B, T, Hp, Wp, D]`."""
        B, T, Hp, Wp, D = x_dense_base.shape
        N = Hp * Wp
        K_t = int(keep_idx_tail.shape[-1])
        if _HAS_TRITON and x_sub_sp.is_cuda and x_dense_base.is_cuda:
            rev = rev_idx_tail if rev_idx_tail is not None else build_sprint_rev_idx(keep_idx_tail, N)
            return _sprint_scatter_rows_fwd_op(
                x_sub_sp, x_dense_base, rev, self.mask_token, K_t, bool(use_mask_token)
            )
        x_t0 = x_sub_sp[:, :N].view(B, 1, Hp, Wp, D)
        x_tail_kept = x_sub_sp[:, N:].view(B, T - 1, K_t, D)

        base_tail = x_dense_base[:, 1:].reshape(B, T - 1, N, D).to(dtype=x_sub_sp.dtype)
        if use_mask_token:
            base_tail = base_tail + self.mask_token.to(dtype=x_sub_sp.dtype)
        idx_exp = keep_idx_tail.unsqueeze(-1).expand(B, T - 1, K_t, D)
        dense_tail = base_tail.scatter(2, idx_exp, x_tail_kept).view(B, T - 1, Hp, Wp, D)
        return torch.cat([x_t0, dense_tail], dim=1)

    def fuse_before_final_block(
        self,
        x_scattered: torch.Tensor,
        x_dense_highway: torch.Tensor,
        *,
        sparse_used: bool,
    ) -> torch.Tensor:
        """Apply SPRINT Sparse-Dense Residual Fusion identically in sparse & dense cooldown/eval."""
        gamma = torch.tanh(self.gamma_dense.float()).to(dtype=x_scattered.dtype)
        fused = x_scattered + gamma * self.dense_highway_norm(x_dense_highway).to(dtype=x_scattered.dtype)
        if not sparse_used and self.training:
            # Zero-valued autograd touch keeps mask_token in DDP grad buckets during dense cooldown!
            fused = fused + (self.mask_token.to(dtype=fused.dtype).view(1, 1, 1, 1, self.d_model) * 0.0)
        return fused


def compute_sprint_keep_counts(
    N: int, keep_ratio: float = 0.5, salient_frac: float = 0.875
) -> tuple[int, int, int]:
    """Return `(K_t, K_sal, K_rnd)` keeping `K_t` tokens/frame on `t > 0` (`K_sal + K_rnd == K_t`)."""
    k_t = max(2, min(N - 1, int(round(float(N) * float(keep_ratio)))))
    if k_t % 2 != 0 and k_t < N - 1:
        k_t += 1
    k_sal = max(1, min(k_t, int(round(float(k_t) * float(salient_frac)))))
    k_rnd = k_t - k_sal
    return k_t, k_sal, k_rnd


@torch.no_grad()
def select_sprint_tokens(
    cv_in: dict[str, Any],
    adj_aux_in: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    keep_ratio: float = 0.5,
    salient_frac: float = 0.875,
) -> tuple[torch.Tensor, int]:
    """Zero-cost prompt-protected saliency token selector (`< 0.3 ms`, zero `.item()`, static shape).

    Reuses `AnchorCV2` (`p_warp_max`, `s_fg_max`) + `AdjacentFrameCostVolume` (`adj_motion`) +
    downsampled `prompt_mask` tiny-object spatial prior (`adaptive_max_pool2d`) so 100% of FG,
    tiny objects, boundaries, top distractors, and moving regions are retained in `K_sal`, plus
    `K_rnd` strictly disjoint uniform random background tokens.

    Returns:
      - `keep_idx_tail`: sorted unique indices `[B, T - 1, K_t]` in `[0, Hp * Wp - 1]` (`torch.long`)
      - `K_t`: int number of kept tokens per frame on `t = 1..T-1`.
    """
    p_warp = cv_in["p_warp"]  # (B, T, Hp, Wp, 2)
    B, T, Hp, Wp, _ = p_warp.shape
    N = Hp * Wp
    K_t, K_sal, K_rnd = compute_sprint_keep_counts(N, keep_ratio=keep_ratio, salient_frac=salient_frac)

    p_warp_fg = p_warp[:, 1:, ..., 1].float()                             # (B, T-1, Hp, Wp)
    s_fg = cv_in["s_fg_max"][:, 1:, ..., 0].float()                       # (B, T-1, Hp, Wp)
    adj_motion = adj_aux_in[:, 1:, ..., :2].float().norm(dim=-1)          # (B, T-1, Hp, Wp)
    # Tiny-object safety: adaptive_max_pool2d ensures even a 1-pixel prompt object lights up its patch!
    pm_s16 = F.adaptive_max_pool2d((prompt_mask.float() > 0.5).float(), (Hp, Wp))  # (B, 1, Hp, Wp)
    u_rand = torch.rand_like(p_warp_fg)

    score = (
        2.0 * p_warp_fg
        + 1.2 * s_fg
        + 0.8 * adj_motion
        + 1.0 * pm_s16
        + 0.3 * u_rand
    ).reshape(B, T - 1, N)

    _, top_sal_idx = torch.topk(score, k=K_sal, dim=-1, largest=True, sorted=False)  # (B, T-1, K_sal)
    if K_rnd > 0:
        rnd_key = torch.rand((B, T - 1, N), device=score.device, dtype=torch.float32)
        rnd_key.scatter_(-1, top_sal_idx, -1.0)
        _, rnd_bg_idx = torch.topk(rnd_key, k=K_rnd, dim=-1, largest=True, sorted=False)
        keep_idx_tail = torch.cat([top_sal_idx, rnd_bg_idx], dim=-1)
    else:
        keep_idx_tail = top_sal_idx

    keep_idx_tail, _ = keep_idx_tail.sort(dim=-1)
    return keep_idx_tail, K_t


def gather_sprint_tokens(
    x_5d: torch.Tensor,
    regs: torch.Tensor | None,
    keep_idx_tail: torch.Tensor,
) -> torch.Tensor:
    """Pack `[regs (R), t=0 dense (N), t=1..T-1 kept ((T-1)*K_t)]` -> `[B, L_sub, D]`."""
    if _HAS_TRITON and x_5d.is_cuda:
        R = int(regs.shape[1]) if regs is not None else 0
        r_arg = regs if regs is not None else torch.empty((1,), device=x_5d.device, dtype=x_5d.dtype)
        return _sprint_gather_rows_fwd_op(x_5d, r_arg, keep_idx_tail, R)
    B, T, Hp, Wp, D = x_5d.shape
    N = Hp * Wp
    K_t = int(keep_idx_tail.shape[-1])
    x_t0 = x_5d[:, 0].reshape(B, N, D)
    idx_exp = keep_idx_tail.unsqueeze(-1).expand(B, T - 1, K_t, D)
    x_tail = x_5d[:, 1:].reshape(B, T - 1, N, D).gather(2, idx_exp).reshape(B, (T - 1) * K_t, D)
    if regs is not None:
        return torch.cat([regs, x_t0, x_tail], dim=1)
    return torch.cat([x_t0, x_tail], dim=1)


def _gather_spatial_only(x_5d: torch.Tensor, keep_idx_tail: torch.Tensor) -> torch.Tensor:
    """Gather `[t=0 dense (N), t=1..T-1 kept ((T-1)*K_t)]` -> `[B, N + (T-1)*K_t, D]`."""
    return gather_sprint_tokens(x_5d, None, keep_idx_tail)


@torch.no_grad()
def gather_sprint_rope(
    mixer: Any,
    grid_thw: tuple[int, int, int],
    keep_idx_tail: torch.Tensor,
    device: torch.device,
    cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather per-batch `(cos_sub, sin_sub)` `[B, N + (T-1)*K_t, D//2]` from `mixer._get_rope`."""
    T, Hp, Wp = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
    B, _, K_t = keep_idx_tail.shape
    N = Hp * Wp
    key = (
        getattr(mixer, "head_dim", 0),
        getattr(mixer, "rope_mode", "none"),
        getattr(mixer, "rope_dims", ()),
        getattr(mixer, "rope_theta", None),
        getattr(mixer, "temporal_theta", None),
        bool(getattr(mixer, "temporal_rope", False)),
        bool(getattr(mixer, "_fov_norm_rope", False)),
        getattr(mixer, "_rope_ref_hw", None),
    )
    hit = cache.get(key)
    if hit is not None:
        return hit

    cos_full, sin_full = mixer._get_rope((T, Hp, Wp), device, t_offset=0)  # [T*N, half_d]
    half_d = int(cos_full.shape[-1])
    c_t = cos_full.view(T, N, half_d)
    s_t = sin_full.view(T, N, half_d)
    c_0 = c_t[0:1].expand(B, N, half_d)
    s_0 = s_t[0:1].expand(B, N, half_d)
    idx_r = keep_idx_tail.unsqueeze(-1).expand(B, T - 1, K_t, half_d)
    c_tail = c_t[1:].unsqueeze(0).expand(B, T - 1, N, half_d).gather(2, idx_r).reshape(B, (T - 1) * K_t, half_d)
    s_tail = s_t[1:].unsqueeze(0).expand(B, T - 1, N, half_d).gather(2, idx_r).reshape(B, (T - 1) * K_t, half_d)
    cos_sub = torch.cat([c_0, c_tail], dim=1).contiguous()
    sin_sub = torch.cat([s_0, s_tail], dim=1).contiguous()
    cache[key] = (cos_sub, sin_sub)
    return cos_sub, sin_sub


# =============================================================================
# 3. Sparse Post-QKV Mixers (`FA3D` & `GDN2`) + P0-K2/P0-K3 Stacked Runner
# =============================================================================


def _get_p0k3_shared_qkv_fn() -> Any | None:
    """Lazy import of `P0-K3` `fused_rmsnorm_shared_qkv_mxfp8` (zero circular import)."""
    try:
        from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import (
            fused_rmsnorm_shared_qkv_mxfp8,
        )

        return fused_rmsnorm_shared_qkv_mxfp8
    except Exception:  # pragma: no cover
        return None


def _build_sparse_block_causal_mask(
    T: int, N: int, K_t: int, R: int, device: torch.device
) -> torch.Tensor:
    """Boolean block-causal mask `[1, 1, L_sub, L_sub]` for `[prefix (R), t=0 (N), t=1..T-1 (K_t)]`."""
    L_sub = R + N + (T - 1) * K_t
    frame_ids = torch.empty((L_sub,), device=device, dtype=torch.int32)
    if R > 0:
        frame_ids[:R] = -1  # Prefix tokens visible to all frames and attend to all frames
    frame_ids[R : R + N] = 0
    for t in range(1, T):
        s = R + N + (t - 1) * K_t
        frame_ids[s : s + K_t] = t
    q_f = frame_ids.unsqueeze(1)
    k_f = frame_ids.unsqueeze(0)
    allow = (q_f < 0) | (k_f < 0) | (k_f <= q_f)
    return allow.view(1, 1, L_sub, L_sub)


def _fa3d_sparse_post_qkv(
    mixer: FlashAttention3D,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    L_sub: int,
    R: int,
    cos_sub: torch.Tensor | None,
    sin_sub: torch.Tensor | None,
    attn_mask: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    return_kv: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Sparse `FlashAttention3D` core on `[B, L_sub, C]` with exact batched RoPE & `v0_resid`."""
    q = q_flat.view(B, L_sub, mixer.n_heads, mixer.head_dim)
    k = k_flat.view(B, L_sub, mixer.n_kv_heads, mixer.head_dim)
    v = v_flat.view(B, L_sub, mixer.n_kv_heads, mixer.head_dim)

    use_triton = (mixer.backend != "pytorch") and _HAS_TRITON and q.is_cuda
    if mixer.use_3d_rope and cos_sub is not None and sin_sub is not None:
        q = apply_batched_norm_and_rope(
            q, mixer.q_norm_w, cos_sub, sin_sub, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )
        k = apply_batched_norm_and_rope(
            k, mixer.k_norm_w, cos_sub, sin_sub, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )
    elif mixer.use_qk_norm:
        q = apply_batched_norm_and_rope(
            q, mixer.q_norm_w, None, None, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )
        k = apply_batched_norm_and_rope(
            k, mixer.k_norm_w, None, None, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )

    used_v_resid_lambda = False
    if v0_resid is not None and v0_resid.shape == v.shape:
        if v_resid_lambda is None:
            v = (0.5 * v.float() + 0.5 * v0_resid.float()).to(v.dtype)
        else:
            used_v_resid_lambda = True
            if isinstance(v_resid_lambda, torch.Tensor):
                lam = torch.sigmoid(v_resid_lambda.float())
                if lam.ndim == 0:
                    lam = lam.view(1, 1, 1, 1)
                elif lam.ndim == 1:
                    lam = lam.view(1, 1, mixer.n_kv_heads if lam.shape[0] == mixer.n_kv_heads else 1, 1)
            else:
                lam = torch.sigmoid(
                    torch.tensor(float(v_resid_lambda), device=v.device, dtype=torch.float32)
                ).view(1, 1, 1, 1)
            v = ((1.0 - lam) * v.float() + lam * v0_resid.float()).to(v.dtype)

    attn_out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=attn_mask,
        is_causal=bool(mixer.is_causal) and (attn_mask is None),
        enable_gqa=mixer.enable_gqa,
    )
    attn_out = attn_out.transpose(1, 2).reshape(B, L_sub, mixer.d_attn)
    out = mixer.wo(attn_out) if mixer.wo is not None else attn_out
    # DDP find_unused_parameters=False guard when v_resid_lambda was bypassed by v0 shape mismatch!
    if (
        not used_v_resid_lambda
        and isinstance(v_resid_lambda, torch.Tensor)
        and v_resid_lambda.requires_grad
    ):
        out = out + (v_resid_lambda.sum().to(dtype=out.dtype) * 0.0)
    return out, ((k, v) if return_kv else None)


def _gdn2_sparse_post_qkv(
    mixer: FrameChunkGatedDeltaNet2,
    x_flat: torch.Tensor,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    T: int,
    N: int,
    K_t: int,
    R: int,
    cos_sub: torch.Tensor | None,
    sin_sub: torch.Tensor | None,
) -> torch.Tensor:
    """Sparse `FrameChunkGatedDeltaNet2` core preserving exact `tr(G_t)=1` WY stability.

    Splits spatial tokens cleanly into frame `t=0` (`N` dense tokens) and frames `t=1..T-1`
    (`K_t` kept tokens/frame), computes per-frame gates, visibility, write salience `sqrt_pi`,
    and exact `G_t = K_w^T K_w`, `U_t = K_w^T V_w` summaries, then runs the exact unmodified
    `triton_gdn2_state_scan` recurrence across all `T` frames!
    """
    L_sub = R + N + (T - 1) * K_t
    C_in = x_flat.shape[-1]
    H = mixer.n_heads
    D = mixer.head_dim

    q_all = q_flat.view(B, L_sub, H, D)
    k_all = k_flat.view(B, L_sub, H, D)
    v_all = v_flat.view(B, L_sub, H, D)

    if R > 0:
        q_pre_raw = q_all[:, :R]
        k_pre_raw = k_all[:, :R]
        v_pre = v_all[:, :R]
    else:
        q_pre_raw = k_pre_raw = v_pre = None

    q_0_raw = q_all[:, R : R + N]
    k_0_raw = k_all[:, R : R + N]
    v_0_raw = v_all[:, R : R + N]

    q_tail_raw = q_all[:, R + N :]  # [B, (T-1)*K_t, H, D]
    k_tail_raw = k_all[:, R + N :]
    v_tail_raw = v_all[:, R + N :]

    # 1. Per-frame mean pooling -> decoupled channel gates (a_t, sb_t, w_t) & frame visibility
    if N % K_t == 0:
        M_0_pool = N // K_t
        T_u_pool = M_0_pool + (T - 1)
        x_pool_u = (x_flat[:, R:] if R > 0 else x_flat).view(B, T_u_pool, K_t, C_in).mean(dim=2)
        if M_0_pool == 1:
            x_pool = x_pool_u
        else:
            x_pool = torch.cat([x_pool_u[:, :M_0_pool].mean(dim=1, keepdim=True), x_pool_u[:, M_0_pool:]], dim=1)
    else:
        x_0 = x_flat[:, R : R + N]
        x_tail = x_flat[:, R + N :].view(B, T - 1, K_t, C_in)
        x_pool = torch.cat([x_0.mean(dim=1, keepdim=True), x_tail.mean(dim=2)], dim=1)  # [B, T, C_in]
    raw_g = mixer.gate_up(F.silu(mixer.gate_down(x_pool))).view(B, T, H, 3, D).float()
    a_t = torch.sigmoid(raw_g[:, :, :, 0, :])
    sb_base = torch.sqrt(2.0 * torch.sigmoid(raw_g[:, :, :, 1, :]))
    w_base = torch.sigmoid(raw_g[:, :, :, 2, :])

    vis = torch.sigmoid(mixer.vis_proj(x_pool).float()).view(B, T, 1, 1)
    if mixer.pin_t0_vis and T > 0:
        vis = torch.cat([torch.ones((B, 1, 1, 1), device=vis.device, dtype=torch.float32), vis[:, 1:]], dim=1)
    sb_t = vis * sb_base
    w_t = vis * w_base

    # 2. Per-frame normalized write salience (exact tr(G_0) = 1.0 and tr(G_t) = 1.0 for t >= 1!)
    sal_all = mixer.salience_proj(x_flat)  # [B, L_sub, H]
    sal_0 = sal_all[:, R : R + N].view(B, 1, N, H).float()
    sal_tail = sal_all[:, R + N :].view(B, T - 1, K_t, H).float()
    sqrt_pi_0 = torch.sqrt(torch.softmax(sal_0, dim=2).clamp_min(1e-12))       # [B, 1, N, H]
    sqrt_pi_tail = torch.sqrt(torch.softmax(sal_tail, dim=2).clamp_min(1e-12)) # [B, T-1, K_t, H]

    use_triton = (
        (mixer.backend != "pytorch")
        and _HAS_TRITON
        and q_all.is_cuda
        and q_all.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (D % 2 == 0)
    )

    # FAST PATH (exact linear-algebra block-sum identity whenever N % K_t == 0, e.g. 50% drop -> N = 2*K_t!):
    # Treats the entire spatial sequence `[:, R:]` as `T_u = M_0 + (T - 1)` uniform chunks of length `K_t`:
    #   G_0 = sum_{m=0}^{M_0-1} K_{w,0m}^T K_{w,0m},   U_0 = sum_{m=0}^{M_0-1} K_{w,0m}^T V_{w,0m}
    # Eliminates 3-way slicing (9x slice_backward copies!), double GEMMs, double Triton launches, & full-seq cats!
    if use_triton and (N % K_t == 0):
        M_0 = N // K_t
        T_u = M_0 + (T - 1)
        q_sp_raw = q_all[:, R:] if R > 0 else q_all
        k_sp_raw = k_all[:, R:] if R > 0 else k_all
        v_sp_raw = v_all[:, R:] if R > 0 else v_all
        sqrt_pi_u = torch.cat([sqrt_pi_0.view(B, M_0, K_t, H), sqrt_pi_tail], dim=1)
        if mixer.use_2d_rope and cos_sub is not None and sin_sub is not None:
            cos_u = cos_sub
            sin_u = sin_sub
        else:
            cos_u = sin_u = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

        q_u, k_wu, v_wu, _, _ = _sprint_gdn2_batched_qkv_prep_fwd_op(
            q_sp_raw, k_sp_raw, v_sp_raw, sqrt_pi_u, cos_u, sin_u, T_u, K_t, mixer.use_2d_rope
        )
        k_wu_t = k_wu.transpose(-1, -2)  # [B, T_u, H, D, K_t]
        G_u = torch.matmul(k_wu_t, k_wu)  # [B, T_u, H, D, D]
        U_u = torch.matmul(k_wu_t, v_wu)  # [B, T_u, H, D, D]
        if M_0 == 1:
            G, U = G_u, U_u
        elif M_0 == 2:
            # Explicit BF16 add (avoids autocast `.sum()` promoting G/U -> FP32 IEEE non-TC scan!)
            G = torch.cat([G_u[:, :1] + G_u[:, 1:2], G_u[:, 2:]], dim=1)
            U = torch.cat([U_u[:, :1] + U_u[:, 1:2], U_u[:, 2:]], dim=1)
        else:
            G = torch.cat([G_u[:, :M_0].sum(dim=1, keepdim=True).to(dtype=G_u.dtype), G_u[:, M_0:]], dim=1)
            U = torch.cat([U_u[:, :M_0].sum(dim=1, keepdim=True).to(dtype=U_u.dtype), U_u[:, M_0:]], dim=1)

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

        nf = mixer.n_fwd_heads if (mixer.bidirectional and T > 1) else H
        S_all, S_final = triton_gdn2_state_scan(G, U, a_t, sb_t, w_t, init_state=eff_init, n_fwd_heads=nf)

        S_u = S_all if M_0 == 1 else torch.cat([S_all[:, :1].expand(B, M_0, H, D, D), S_all[:, 1:]], dim=1)
        o_mem_u = torch.matmul(q_u, S_u)  # [B, T_u, H, K_t, D]

        if R > 0:
            assert q_pre is not None and v_pre is not None
            qp = q_pre.permute(0, 2, 1, 3)
            vp = v_pre.permute(0, 2, 1, 3)
            o_pre_mem = torch.matmul(qp, S_final.to(dtype=qp.dtype))
            o_pre_4d = (
                mixer._head_rms_norm(
                    o_pre_mem.float() + mixer.d_skip.float().view(1, H, 1, 1) * vp.float()
                )
                .to(dtype=qp.dtype)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
        else:
            o_pre_4d = o_mem_u.new_empty(0)

        o_flat_4d, _ = _gdn2_out_norm_skip_v1_fwd_op(
            o_mem_u, v_sp_raw, o_pre_4d, mixer.o_norm_w, mixer.d_skip, mixer.rms_norm_eps, R
        )
        o_flat = o_flat_4d.reshape(B, L_sub, mixer.d_attn)
        return mixer.wo(o_flat) if mixer.wo is not None else o_flat

    # General fallback for arbitrary non-divisible `K_t` or CPU/PyTorch backend
    # 3a. Frame t=0 QKV prep (zero-copy strided slice -> battle-tested `_gdn2_qkv_prep_v1_fwd_op`!)
    if mixer.use_2d_rope and cos_sub is not None and sin_sub is not None:
        cos_0 = cos_sub[0, :N].contiguous()
        sin_0 = sin_sub[0, :N].contiguous()
        cos_tail = cos_sub[:, N:].contiguous()
        sin_tail = sin_sub[:, N:].contiguous()
    else:
        cos_0 = sin_0 = torch.empty((1,), device=x_flat.device, dtype=torch.float32)
        cos_tail = sin_tail = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

    if use_triton:
        q_f0, k_w0, v_w0, _, _ = _gdn2_qkv_prep_v1_fwd_op(
            q_0_raw,
            k_0_raw,
            v_0_raw,
            sqrt_pi_0,
            cos_0,
            sin_0,
            1,
            N,
            mixer.use_2d_rope,
        )
        # 3b. Frames t=1..T-1 fused 2D-retiled batched-RoPE QKV prep (zero-copy strided slice!)
        q_ft, k_wt, v_wt, _, _ = _sprint_gdn2_batched_qkv_prep_fwd_op(
            q_tail_raw,
            k_tail_raw,
            v_tail_raw,
            sqrt_pi_tail,
            cos_tail,
            sin_tail,
            T - 1,
            K_t,
            mixer.use_2d_rope,
        )
    else:
        q0_sp = F.normalize(F.silu(q_0_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_0_raw.dtype)
        k0_sp = F.normalize(F.silu(k_0_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_0_raw.dtype)
        if mixer.use_2d_rope and cos_sub is not None and sin_sub is not None:
            q0_sp = apply_batched_norm_and_rope_pytorch(q0_sp, None, cos_sub[:, :N], sin_sub[:, :N])
            k0_sp = apply_batched_norm_and_rope_pytorch(k0_sp, None, cos_sub[:, :N], sin_sub[:, :N])
        q_f0 = q0_sp.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
        k_f0 = k0_sp.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
        v_f0 = v_0_raw.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
        spi_0 = sqrt_pi_0.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f0.dtype)
        k_w0 = k_f0 * spi_0
        v_w0 = v_f0 * spi_0

        qt_sp = F.normalize(F.silu(q_tail_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_tail_raw.dtype)
        kt_sp = F.normalize(F.silu(k_tail_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_tail_raw.dtype)
        if mixer.use_2d_rope and cos_sub is not None and sin_sub is not None:
            qt_sp = apply_batched_norm_and_rope_pytorch(qt_sp, None, cos_tail, sin_tail)
            kt_sp = apply_batched_norm_and_rope_pytorch(kt_sp, None, cos_tail, sin_tail)
        q_ft = qt_sp.view(B, T - 1, K_t, H, D).permute(0, 1, 3, 2, 4).contiguous()
        k_ft = kt_sp.view(B, T - 1, K_t, H, D).permute(0, 1, 3, 2, 4).contiguous()
        v_ft = v_tail_raw.view(B, T - 1, K_t, H, D).permute(0, 1, 3, 2, 4).contiguous()
        spi_t = sqrt_pi_tail.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_ft.dtype)
        k_wt = k_ft * spi_t
        v_wt = v_ft * spi_t

    # 4. Batched Tensor-Core frame summaries G_t, U_t -> exact unmodified WY recurrence!
    G = torch.cat([torch.matmul(k_w0.transpose(-1, -2), k_w0), torch.matmul(k_wt.transpose(-1, -2), k_wt)], dim=1)
    U = torch.cat([torch.matmul(k_w0.transpose(-1, -2), v_w0), torch.matmul(k_wt.transpose(-1, -2), v_wt)], dim=1)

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

    nf = mixer.n_fwd_heads if (mixer.bidirectional and T > 1) else H
    if use_triton:
        S_all, S_final = triton_gdn2_state_scan(G, U, a_t, sb_t, w_t, init_state=eff_init, n_fwd_heads=nf)
    else:
        if nf < H:
            G_in = torch.cat([G[:, :, :nf], G[:, :, nf:].flip(1)], dim=2)
            U_in = torch.cat([U[:, :, :nf], U[:, :, nf:].flip(1)], dim=2)
            a_in = torch.cat([a_t[:, :, :nf], a_t[:, :, nf:].flip(1)], dim=2)
            sb_in = torch.cat([sb_t[:, :, :nf], sb_t[:, :, nf:].flip(1)], dim=2)
            w_in = torch.cat([w_t[:, :, :nf], w_t[:, :, nf:].flip(1)], dim=2)
            S_scan, S_final = gdn2_state_scan_pytorch(G_in, U_in, a_in, sb_in, w_in, init_state=eff_init)
            S_all = torch.cat([S_scan[:, :, :nf], S_scan[:, :, nf:].flip(1)], dim=2)
        else:
            S_all, S_final = gdn2_state_scan_pytorch(G, U, a_t, sb_t, w_t, init_state=eff_init)

    # 5. Readout O_t = Q_t @ S_t + Fused Skip + Head RMSNorm + Zero-Copy Prefix Merge
    o_mem_0 = torch.matmul(q_f0, S_all[:, :1])     # [B, 1, H, N, D]
    o_mem_t = torch.matmul(q_ft, S_all[:, 1:])     # [B, T-1, H, K_t, D]

    if R > 0:
        assert q_pre is not None and v_pre is not None
        qp = q_pre.permute(0, 2, 1, 3)
        vp = v_pre.permute(0, 2, 1, 3)
        o_pre_mem = torch.matmul(qp, S_final.to(dtype=qp.dtype))
        o_pre_4d = (
            mixer._head_rms_norm(
                o_pre_mem.float() + mixer.d_skip.float().view(1, H, 1, 1) * vp.float()
            )
            .to(dtype=qp.dtype)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
    else:
        o_pre_4d = o_mem_0.new_empty(0)

    if use_triton:
        # Zero-copy strided slices v_0_raw / v_tail_raw directly supported by `_gdn2_out_norm_skip_v1_fwd_op`!
        o_pre_t0, _ = _gdn2_out_norm_skip_v1_fwd_op(
            o_mem_0, v_0_raw, o_pre_4d, mixer.o_norm_w, mixer.d_skip, mixer.rms_norm_eps, R
        )
        o_tail_4d, _ = _gdn2_out_norm_skip_v1_fwd_op(
            o_mem_t,
            v_tail_raw,
            o_mem_t.new_empty(0),
            mixer.o_norm_w,
            mixer.d_skip,
            mixer.rms_norm_eps,
            0,
        )
        o_flat = torch.cat(
            [o_pre_t0.reshape(B, R + N, mixer.d_attn), o_tail_4d.reshape(B, (T - 1) * K_t, mixer.d_attn)],
            dim=1,
        )
    else:
        skip_s = mixer.d_skip.float().view(1, 1, H, 1, 1)
        v0_f = v_0_raw.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4)
        o_sp0 = (
            mixer._head_rms_norm(o_mem_0.float() + skip_s * v0_f.float())
            .to(dtype=o_mem_0.dtype)
            .permute(0, 1, 3, 2, 4)
            .reshape(B, N, mixer.d_attn)
        )
        vt_f = v_tail_raw.view(B, T - 1, K_t, H, D).permute(0, 1, 3, 2, 4)
        o_spt = (
            mixer._head_rms_norm(o_mem_t.float() + skip_s * vt_f.float())
            .to(dtype=o_mem_t.dtype)
            .permute(0, 1, 3, 2, 4)
            .reshape(B, (T - 1) * K_t, mixer.d_attn)
        )
        parts = [o_pre_4d.reshape(B, R, mixer.d_attn), o_sp0, o_spt] if R > 0 else [o_sp0, o_spt]
        o_flat = torch.cat(parts, dim=1)

    return mixer.wo(o_flat) if mixer.wo is not None else o_flat


def _run_sparse_block(
    blk: nn.Module,
    x_cat: torch.Tensor,
    *,
    T: int,
    N: int,
    K_t: int,
    R: int,
    cos_sub: torch.Tensor | None,
    sin_sub: torch.Tensor | None,
    v0: torch.Tensor | None,
    need_v0: bool,
    use_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Execute `'G'` or `'A'` block on sparse `[B, L_sub, C]` with full `P0-K2`/`P0-K3` stacking!"""
    if blk.kind not in ("G", "A"):
        raise ValueError(
            f"SPRINT sparse block execution only supports kind in ('G', 'A'), got {blk.kind!r}"
        )
    B, L_sub, _C = x_cat.shape
    dp = float(getattr(blk, "drop_path", 0.0))
    p0k3_qkv_fn = _get_p0k3_shared_qkv_fn()

    def _fn(xc: torch.Tensor, v0_in: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        can_p0k3 = (
            p0k3_qkv_fn is not None
            and hasattr(blk, "_can_use_fused_qkv")
            and callable(blk._can_use_fused_qkv)
            and blk._can_use_fused_qkv(xc, B * L_sub)
        )
        if can_p0k3:
            h_cat, q_f, k_f, v_f = p0k3_qkv_fn(
                xc,
                blk.norm1.weight,     # type: ignore[union-attr]
                blk.mixer.wq.weight,  # type: ignore[union-attr]
                blk.mixer.wk.weight,  # type: ignore[union-attr]
                blk.mixer.wv.weight,  # type: ignore[union-attr]
                eps=blk.norm1.eps,    # type: ignore[union-attr]
                return_y=(blk.kind == "G"),
            )
        else:
            h_cat = blk.norm1(xc)  # type: ignore[operator]
            q_f = blk.mixer.wq(h_cat)  # type: ignore[union-attr]
            k_f = blk.mixer.wk(h_cat)  # type: ignore[union-attr]
            v_f = blk.mixer.wv(h_cat)  # type: ignore[union-attr]

        kv_out: tuple[torch.Tensor, torch.Tensor] | None = None
        if blk.kind == "G":
            assert h_cat is not None
            mix_raw = _gdn2_sparse_post_qkv(
                blk.mixer,  # type: ignore[arg-type]
                h_cat,
                q_f,
                k_f,
                v_f,
                B=B,
                T=T,
                N=N,
                K_t=K_t,
                R=R,
                cos_sub=cos_sub,
                sin_sub=sin_sub,
            )
        elif blk.kind == "A":
            use_vr = bool(getattr(blk, "use_value_resid", False))
            sp_mask = (
                _build_sparse_block_causal_mask(T, N, K_t, R, q_f.device)
                if (bool(getattr(blk, "causal_temporal", False)) and T > 1)
                else None
            )
            mix_raw, kv_out = _fa3d_sparse_post_qkv(
                blk.mixer,  # type: ignore[arg-type]
                q_f,
                k_f,
                v_f,
                B=B,
                L_sub=L_sub,
                R=R,
                cos_sub=cos_sub,
                sin_sub=sin_sub,
                attn_mask=sp_mask,
                v0_resid=v0_in if use_vr else None,
                v_resid_lambda=getattr(blk, "v_resid_logit", None) if use_vr else None,
                return_kv=need_v0,
            )
            # DDP find_unused_parameters=False guard if AsymKVFlashAttention3D(pool_mode="dwconv") is stacked!
            dw_pool = getattr(blk.mixer, "dw_pool", None)
            if blk.training and isinstance(dw_pool, nn.Module):
                dw_params = [p for p in dw_pool.parameters() if p.requires_grad]
                if dw_params:
                    dw_touch = sum(
                        (p.sum().float() for p in dw_params),
                        start=mix_raw.new_zeros((), dtype=torch.float32),
                    )
                    mix_raw = mix_raw + (dw_touch.to(dtype=mix_raw.dtype) * 0.0)

        mix_cat = _drop_path(mix_raw, dp, blk.training)
        run_norm2_mlp = getattr(blk, "_run_norm2_mlp", None)
        if callable(run_norm2_mlp):
            out_cat = run_norm2_mlp(xc, mix_cat)
        else:
            x_sum, h2 = blk.norm2.add_norm(xc, mix_cat)  # type: ignore[operator]
            out_cat = x_sum + _drop_path(blk.mlp(h2), dp, blk.training)  # type: ignore[operator]
        v_ret = kv_out[1] if (need_v0 and kv_out is not None) else v0_in
        return out_cat, v_ret

    if not use_ckpt:
        return _fn(x_cat, v0)
    if need_v0:
        out_cat, v_cap = grad_ckpt(lambda xc_i: _fn(xc_i, None), x_cat, use_reentrant=False)
        return out_cat, v_cap
    if v0 is not None and getattr(blk, "use_value_resid", False):
        out_cat = grad_ckpt(lambda xc_i, v0_i: _fn(xc_i, v0_i)[0], x_cat, v0, use_reentrant=False)
        return out_cat, v0
    out_cat = grad_ckpt(lambda xc_i: _fn(xc_i, None)[0], x_cat, use_reentrant=False)
    return out_cat, v0


def _run_dense_flat_block(
    blk: nn.Module,
    x_cat: torch.Tensor,
    grid_thw: tuple[int, int, int],
    R: int,
    v0: torch.Tensor | None,
    need_v0: bool,
    use_ckpt: bool,
    prompt_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Dense flat `[B, R + L, C]` block runner (P1-2 + P0-K3 stacked) used in cooldown & eval."""
    dp = float(getattr(blk, "drop_path", 0.0))
    orig_blk = getattr(blk, "_orig_mod", blk)
    blk_kind = getattr(orig_blk, "kind", None)
    pass_pm = prompt_mask is not None and blk_kind == "Y"

    def _fn(
        xc: torch.Tensor,
        v0_in: torch.Tensor | None,
        pm_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        fwd_flat = getattr(blk, "forward_flat_registers", None)
        if callable(fwd_flat):
            fwd_kw: dict[str, Any] = {
                "grid_thw": grid_thw,
                "n_prefix_tokens": R,
                "v0_resid": v0_in,
                "return_kv": need_v0,
            }
            if pass_pm:
                fwd_kw["prompt_mask"] = pm_in
            res = fwd_flat(xc, **fwd_kw)
            if need_v0:
                out_cat, kv_out = res
                return out_cat, (kv_out[1] if kv_out is not None else v0_in)
            return res, v0_in

        h_cat = blk.norm1(xc)  # type: ignore[operator]
        kv_out: Any = None
        if blk.kind == "G":
            mix_raw = blk.mixer(h_cat, grid_thw=grid_thw, n_prefix_tokens=R)  # type: ignore[operator]
        elif blk.kind == "Y":
            mix_raw = blk.mixer(  # type: ignore[operator]
                h_cat,
                grid_thw=grid_thw,
                n_prefix_tokens=R,
                prompt_mask=pm_in,
            )
        elif blk.kind == "A":
            fa_kw: dict[str, Any] = {"grid_thw": grid_thw, "n_prefix_tokens": R}
            if getattr(blk, "use_value_resid", False) and v0_in is not None:
                fa_kw["v0_resid"] = v0_in
                fa_kw["v_resid_lambda"] = blk.v_resid_logit
            if need_v0:
                mix_raw, kv_out = blk.mixer(h_cat, return_kv=True, **fa_kw)  # type: ignore[operator]
            else:
                mix_raw = blk.mixer(h_cat, **fa_kw)  # type: ignore[operator]
        else:
            raise ValueError(
                f"Unsupported VOSHybridBlock kind={blk.kind!r} in _run_dense_flat_block"
            )
        mix_cat = _drop_path(mix_raw, dp, blk.training)
        x_sum, h2 = blk.norm2.add_norm(xc, mix_cat)  # type: ignore[operator]
        out_cat = x_sum + _drop_path(blk.mlp(h2), dp, blk.training)  # type: ignore[operator]
        return out_cat, (kv_out[1] if (need_v0 and kv_out is not None) else v0_in)

    if not use_ckpt:
        return _fn(x_cat, v0, prompt_mask if pass_pm else None)
    if need_v0:
        out_cat, v_cap = grad_ckpt(lambda xc_i: _fn(xc_i, None, None), x_cat, use_reentrant=False)
        return out_cat, v_cap
    if v0 is not None and getattr(blk, "use_value_resid", False):
        out_cat = grad_ckpt(lambda xc_i, v0_i: _fn(xc_i, v0_i, None)[0], x_cat, v0, use_reentrant=False)
        return out_cat, v0
    if pass_pm:
        out_cat = grad_ckpt(
            lambda xc_i, pm_i: _fn(xc_i, None, pm_i)[0], x_cat, prompt_mask, use_reentrant=False
        )
        return out_cat, v0
    out_cat = grad_ckpt(lambda xc_i: _fn(xc_i, None, None)[0], x_cat, use_reentrant=False)
    return out_cat, v0


# =============================================================================
# 4. Drop-In `CorrHyena4DV2.forward` with Prompt-Protected `SPRINT-VOS`
# =============================================================================


def _should_use_sprint(self: CorrHyena4DV2, T: int, N: int) -> bool:
    cfg: SprintConfig = self._sprint_cfg  # type: ignore[attr-defined]
    if not self.training or not cfg.active:
        return False
    if self.use_mhc2 or len(self.blocks) < 3:
        return False
    if T <= 1 or N < cfg.min_tokens_per_frame or cfg.keep_ratio >= 1.0:
        return False
    if cfg.require_even_grid and (N % 2 != 0):
        return False
    return True


def _corrgdn2_sprint_forward(
    self: CorrHyena4DV2,
    frames_rgb: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    return_aux: bool = False,
) -> dict[str, Any]:
    """`CorrHyena4DV2.forward` with Prompt-Protected `SPRINT-VOS` + Sparse-Dense Residual Fusion.

    - `blocks[0]` runs 100% dense (`x_dense_0` cached as dense highway).
    - When `sprint_active=True` & `training=True` & valid grid:
      `blocks[1 .. n_blocks-2]` run sparse on `[regs (R), t=0 dense (N), t>0 kept ((T-1)*K_t)]`
      (`L_sub = 4,616` @ `512^2`, exact `MXFP8 %32==0`!). Any interior `'H'` block (on un-reordered
      `H-G-A-A-H-G-A-A`) cleanly scatters -> dense runs -> re-gathers automatically.
    - Before `blocks[n_blocks - 1]` (`blk7`), scatters sparse tokens + applies `sprint_fusion`
      Sparse-Dense Residual Fusion and runs `blocks[n_blocks - 1]` 100% dense!
    - When `sprint_active=False` (15% dense cooldown) or `eval` or odd-aspect val grid:
      runs 100% dense (with `P1-2` flat register concat + identical `sprint_fusion` highway) with
      ZERO Dynamo recompiles!
    """
    B, T = frames_rgb.shape[0], frames_rgb.shape[1]
    H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
    f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)
    x = self.patch_embed(frames_rgb, prompt_mask)  # (B, T, Hp, Wp, D)
    Hp, Wp = x.shape[2], x.shape[3]
    N = Hp * Wp
    L_tok = T * N
    C_dim = x.shape[4]

    meta_parts: list[torch.Tensor] = []
    if self.anchor_tok is not None:
        f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
        meta_parts.append(self.anchor_tok.encode(f_s4_t0, prompt_mask).to(dtype=x.dtype))
    if self.registers is not None:
        meta_parts.append(self.registers.expand(B, -1, -1).to(dtype=x.dtype))
    regs: torch.Tensor | None = torch.cat(meta_parts, dim=1) if meta_parts else None
    R = int(regs.shape[1]) if regs is not None else 0

    phi_map = self.corr_enc(f_s4)
    if phi_map.shape[-2:] != (Hp, Wp):
        phi_map = F.interpolate(phi_map, size=(Hp, Wp), mode="bilinear", align_corners=False)
    phi_in = phi_map.view(B, T, -1, Hp, Wp).permute(0, 1, 3, 4, 2).contiguous()
    phi_in_n = F.normalize(phi_in.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_in.dtype)

    cv_in = self.anchor_cv_in(
        phi_in_n, prompt_mask, compute_f_warp=True, pre_normalized=True, return_corr_aux=return_aux
    )
    e_adj_in, adj_aux_in = self.adj_corr_in(phi_in_n, pre_normalized=True)
    corr_cat = torch.cat([cv_in["dense"], e_adj_in, adj_aux_in], dim=-1)
    gamma_in = torch.tanh(self.gamma_in.float()).to(dtype=x.dtype)
    x = x + gamma_in * self.corr_to_trunk(self.corr_in_norm(corr_cat))

    corr_aux_list: list[dict[str, Any]] = []
    if return_aux and "corr_aux" in cv_in:
        corr_aux_list.append(cv_in["corr_aux"])
    u_flow_s16: torch.Tensor = cv_in["u_flow"]
    occ_stats_in: torch.Tensor = cv_in["occ_stats"]
    occ_stats_mid: torch.Tensor | None = None

    taps: list[torch.Tensor] = []
    tap_set = set(self.tap_indices)
    v0: torch.Tensor | None = None
    use_ckpt = bool(self.config.grad_checkpoint and self.training)
    n_blocks = len(self.blocks)
    fusion: SprintDenseResidualFusion = self.sprint_fusion  # type: ignore[attr-defined]
    use_sprint = _should_use_sprint(self, T, N)

    if self.use_mhc2 and self.mhc2_mixers is not None:
        s0, s1 = x, x
        x_dense_0 = x
        for idx, blk in enumerate(self.blocks):
            mhc = self.mhc2_mixers[idx]
            x_in = mhc.read(s0, s1)
            need_v0 = self.use_value_resid and (idx == self.first_a_idx)
            x_blk, regs, v0 = self._run_block(blk, x_in, regs, prompt_mask, v0, need_v0)
            s0, s1 = mhc.mix_and_write(s0, s1, x_blk - x_in)
            if idx == 0:
                x_dense_0 = 0.5 * (s0 + s1)
            if self.mid_corr_block is not None and idx == self.mid_requery_idx:
                x_mid = 0.5 * (s0 + s1)
                dx_mid, uf_m, os_m, caux_m = self.mid_corr_block(
                    x_mid, prompt_mask, return_corr_aux=return_aux
                )
                s0 = s0 + dx_mid
                s1 = s1 + dx_mid
                u_flow_s16 = uf_m
                occ_stats_mid = os_m
                if return_aux and caux_m is not None:
                    corr_aux_list.append(caux_m)
            if idx == n_blocks - 2:
                s0 = fusion.fuse_before_final_block(s0, x_dense_0, sparse_used=False)
                s1 = fusion.fuse_before_final_block(s1, x_dense_0, sparse_used=False)
            if idx in tap_set:
                x_tap = 0.5 * (s0 + s1)
                taps.append(self.norm_f(x_tap) if idx == n_blocks - 1 else x_tap)
    elif not use_sprint:
        # 100% DENSE path (cooldown / eval / odd-aspect val) with P1-2 flat register concat + identical highway!
        x_cat: torch.Tensor | None = None
        x_dense_highway: torch.Tensor | None = None
        for idx, blk in enumerate(self.blocks):
            need_v0 = self.use_value_resid and (idx == self.first_a_idx)
            blk_kind = getattr(getattr(blk, "_orig_mod", blk), "kind", "H")

            # Apply SPRINT dense highway fusion right before final dense block (identical to sparse!)
            if idx == n_blocks - 1 and x_dense_highway is not None:
                if x_cat is not None:
                    regs = x_cat[:, :R]
                    x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                    x_cat = None
                x = fusion.fuse_before_final_block(x, x_dense_highway, sparse_used=False)

            if regs is None or blk_kind == "H":
                if x_cat is not None:
                    regs = x_cat[:, :R]
                    x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                    x_cat = None
                x, regs, v0 = self._run_block(blk, x, regs, prompt_mask, v0, need_v0)
            else:
                if x_cat is None:
                    x_cat = torch.cat([regs, x.reshape(B, L_tok, C_dim)], dim=1)
                x_cat, v0 = _run_dense_flat_block(
                    blk,
                    x_cat,
                    (T, Hp, Wp),
                    R,
                    v0,
                    need_v0,
                    use_ckpt,
                    prompt_mask=prompt_mask,
                )

            if idx == 0:
                x_dense_highway = x_cat[:, R:].view(B, T, Hp, Wp, C_dim) if x_cat is not None else x

            if self.mid_corr_block is not None and idx == self.mid_requery_idx:
                if x_cat is not None:
                    regs = x_cat[:, :R]
                    # Contiguous 5D input matches sparse scatter stride -> ZERO mid_corr_block recompiles on cooldown!
                    x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim).contiguous()
                    x_cat = None
                dx_mid, uf_m, os_m, caux_m = self.mid_corr_block(
                    x, prompt_mask, return_corr_aux=return_aux
                )
                x = x + dx_mid
                if x_dense_highway is not None:
                    x_dense_highway = x_dense_highway + dx_mid
                u_flow_s16 = uf_m
                occ_stats_mid = os_m
                if return_aux and caux_m is not None:
                    corr_aux_list.append(caux_m)

            if idx in tap_set:
                # Contiguous 5D tap matches sparse scatter stride -> ZERO decoder recompiles on cooldown!
                x_tap = x_cat[:, R:].view(B, T, Hp, Wp, C_dim).contiguous() if x_cat is not None else x
                taps.append(self.norm_f(x_tap) if idx == n_blocks - 1 else x_tap)
    else:
        # PROMPT-PROTECTED SPRINT-VOS SPARSE PATH!
        # 1. Block 0: 100% DENSE
        blk0 = self.blocks[0]
        need_v0_0 = self.use_value_resid and (0 == self.first_a_idx)
        x, regs, v0 = self._run_block(blk0, x, regs, prompt_mask, v0, need_v0_0)
        x_dense_highway = x
        if 0 in tap_set:
            taps.append(x)

        # 2. Zero-cost prompt-protected saliency selection -> constant L_sub = R + N + (T-1)*K_t!
        scfg: SprintConfig = self._sprint_cfg  # type: ignore[attr-defined]
        keep_idx_tail, K_t = select_sprint_tokens(
            cv_in,
            adj_aux_in,
            prompt_mask,
            keep_ratio=scfg.keep_ratio,
            salient_frac=scfg.salient_frac,
        )
        rev_idx_tail = build_sprint_rev_idx(keep_idx_tail, N)
        # Record last selection metadata for unit-test / telemetry inspection (no graph refs!)
        self._last_sprint_info = {  # type: ignore[attr-defined]
            "sparse_active": True,
            "L_full": R + L_tok,
            "L_sub": R + N + (T - 1) * K_t,
            "N": N,
            "K_t": K_t,
            "keep_idx_tail": keep_idx_tail,
        }

        x_sub: torch.Tensor | None = gather_sprint_tokens(x, regs, keep_idx_tail)  # [B, L_sub, D]
        rope_sub_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}

        # 3. Middle Blocks `blocks[1 .. n_blocks - 2]` on sparse `[B, L_sub, D]`!
        for idx in range(1, n_blocks - 1):
            blk = self.blocks[idx]
            need_v0 = self.use_value_resid and (idx == self.first_a_idx)
            blk_kind = getattr(getattr(blk, "_orig_mod", blk), "kind", "H")

            if blk_kind not in ("G", "A"):
                # Graceful dense detour if an interior 'H' or 'Y' block exists (e.g. un-reordered H-G-A-A or H-Y-A-A)
                assert x_sub is not None
                regs = x_sub[:, :R] if R > 0 else None
                x_full = fusion.scatter_sparse_to_dense(
                    x_sub[:, R:],
                    x_dense_highway,
                    keep_idx_tail,
                    rev_idx_tail=rev_idx_tail,
                    use_mask_token=True,
                )
                x_full, regs, v0 = self._run_block(blk, x_full, regs, prompt_mask, v0, need_v0)
                x_dense_highway = x_full
                x_sub = gather_sprint_tokens(x_full, regs, keep_idx_tail)
            else:
                assert x_sub is not None
                mixer = getattr(getattr(blk, "_orig_mod", blk), "mixer", None)
                if blk_kind == "G" and getattr(mixer, "use_2d_rope", False):
                    cos_sub, sin_sub = gather_sprint_rope(
                        mixer, (T, Hp, Wp), keep_idx_tail, x_sub.device, rope_sub_cache
                    )
                elif blk_kind == "A" and getattr(mixer, "use_3d_rope", False):
                    cos_sub, sin_sub = gather_sprint_rope(
                        mixer, (T, Hp, Wp), keep_idx_tail, x_sub.device, rope_sub_cache
                    )
                else:
                    cos_sub = sin_sub = None

                x_sub, v0 = _run_sparse_block(
                    blk,
                    x_sub,
                    T=T,
                    N=N,
                    K_t=K_t,
                    R=R,
                    cos_sub=cos_sub,
                    sin_sub=sin_sub,
                    v0=v0,
                    need_v0=need_v0,
                    use_ckpt=use_ckpt,
                )

            cached_dense_at_idx: torch.Tensor | None = None
            if self.mid_corr_block is not None and idx == self.mid_requery_idx:
                assert x_sub is not None
                x_mid = fusion.scatter_sparse_to_dense(
                    x_sub[:, R:],
                    x_dense_highway,
                    keep_idx_tail,
                    rev_idx_tail=rev_idx_tail,
                    use_mask_token=False,
                )
                dx_mid, uf_m, os_m, caux_m = self.mid_corr_block(
                    x_mid, prompt_mask, return_corr_aux=return_aux
                )
                # Propagate mid-trunk correspondence update to BOTH kept sparse tokens AND dense highway!
                dx_kept = _gather_spatial_only(dx_mid, keep_idx_tail)
                if R > 0:
                    x_sub = torch.cat([x_sub[:, :R], x_sub[:, R:] + dx_kept], dim=1)
                else:
                    x_sub = x_sub + dx_kept
                x_dense_highway = x_dense_highway + dx_mid
                cached_dense_at_idx = x_mid + dx_mid
                u_flow_s16 = uf_m
                occ_stats_mid = os_m
                if return_aux and caux_m is not None:
                    corr_aux_list.append(caux_m)

            if idx in tap_set:
                if cached_dense_at_idx is not None:
                    taps.append(cached_dense_at_idx)
                else:
                    assert x_sub is not None
                    taps.append(
                        fusion.scatter_sparse_to_dense(
                            x_sub[:, R:],
                            x_dense_highway,
                            keep_idx_tail,
                            rev_idx_tail=rev_idx_tail,
                            use_mask_token=False,
                        )
                    )

        # 4. SPRINT Sparse-Dense Residual Fusion -> Dense Final Block `blocks[n_blocks - 1]` (`blk7`)!
        assert x_sub is not None
        regs = x_sub[:, :R] if R > 0 else None
        x_scattered = fusion.scatter_sparse_to_dense(
            x_sub[:, R:],
            x_dense_highway,
            keep_idx_tail,
            rev_idx_tail=rev_idx_tail,
            use_mask_token=True,
        )
        x_last_in = fusion.fuse_before_final_block(x_scattered, x_dense_highway, sparse_used=True)

        last_idx = n_blocks - 1
        blk_last = self.blocks[last_idx]
        need_v0_last = self.use_value_resid and (last_idx == self.first_a_idx)
        # Guard v0 shape if last block is dense 'A' (un-reordered H-G-A-A-H-G-A-A) while v0 was sparse!
        v0_last = v0 if (v0 is not None and v0.shape[1] == R + L_tok) else None
        x_last, regs, _ = self._run_block(blk_last, x_last_in, regs, prompt_mask, v0_last, need_v0_last)
        # DDP find_unused_parameters=False guard: if dense blk_last bypassed v_resid_logit due to sparse v0!
        if self.training and v0_last is None and getattr(blk_last, "use_value_resid", False):
            v_logit_last = getattr(blk_last, "v_resid_logit", None)
            if isinstance(v_logit_last, torch.Tensor) and v_logit_last.requires_grad:
                x_last = x_last + (v_logit_last.sum().to(dtype=x_last.dtype) * 0.0)
        if last_idx in tap_set:
            taps.append(self.norm_f(x_last))

    if not use_sprint:
        self._last_sprint_info = {  # type: ignore[attr-defined]
            "sparse_active": False,
            "L_full": R + L_tok,
            "L_sub": R + L_tok,
            "N": N,
            "K_t": N,
            "keep_idx_tail": None,
        }

    occ_stats = (
        torch.cat([occ_stats_in, occ_stats_mid], dim=-1)
        if occ_stats_mid is not None
        else occ_stats_in
    )
    need_pr = getattr(self, "pointrend_head", None) is not None
    out = self.decoder(
        taps,
        f_s2,
        f_s4,
        (H, W),
        prompt_mask=prompt_mask,
        return_aux=return_aux,
        frames_rgb=frames_rgb,
        u_flow_s16=u_flow_s16,
        occ_stats=occ_stats,
        return_feats=need_pr,
    )
    if need_pr and self.pointrend_head is not None:
        f2_dec = out.pop("_f2", None)
        f4_dec = out.pop("_f4", None)
        sobel_mag = out.pop("_sobel_mag", None)
        if f2_dec is not None and f4_dec is not None:
            pr_out = self.pointrend_head(
                out["mask_logits"],
                f2_dec,
                f4_dec,
                frames_rgb,
                sobel_mag=sobel_mag,
                occ_logits=out["occ_logits"],
            )
            out["mask_logits"] = pr_out["mask_logits"]
            if "point_logits" in pr_out:
                out["point_logits"] = pr_out["point_logits"]
                out["point_coords"] = pr_out["point_coords"]
                if "point_valid" in pr_out:
                    out["point_valid"] = pr_out["point_valid"]
    if return_aux and corr_aux_list:
        out["corr_aux"] = corr_aux_list
    return out


# =============================================================================
# 5. Public Patcher, Runtime Cooldown Toggle, & SPRINT-Optimal Preset Builders
# =============================================================================


def _unwrap_model(model: nn.Module) -> nn.Module:
    cur: nn.Module = model
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        cur = getattr(cur, "module", getattr(cur, "_orig_mod"))
    return cur


def patch_sprint_vos(
    model: nn.Module,
    *,
    keep_ratio: float = 0.5,
    salient_frac: float = 0.875,
    min_tokens_per_frame: int = 16,
    require_even_grid: bool = True,
    active: bool = True,
    dense_init_gamma: float = 0.05,
) -> dict[str, Any]:
    """Patch `CorrHyena4DV2` in-place with Prompt-Protected `SPRINT-VOS` + Sparse-Dense Residual Fusion.

    Call in `pre_fp8` (BEFORE `partition_vos_model`, `DDP`, `PowerModelEMA`, and `apply_regional_compile`)
    so `model.sprint_fusion` parameters are properly registered with optimizer & DDP!
    Order-independent with `patch_rmsnorm2d_stem_decoder`, `patch_flat_register_concat`, `P0-K2`, `P0-K3`.
    """
    raw = _unwrap_model(model)
    if not isinstance(raw, CorrHyena4DV2):
        raise TypeError(f"patch_sprint_vos expects CorrHyena4DV2, got {type(raw).__name__}")

    ref_p = next(raw.parameters())
    cfg = SprintConfig(
        keep_ratio=float(keep_ratio),
        salient_frac=float(salient_frac),
        min_tokens_per_frame=int(min_tokens_per_frame),
        require_even_grid=bool(require_even_grid),
        active=bool(active),
        dense_init_gamma=float(dense_init_gamma),
    )
    if not hasattr(raw, "sprint_fusion") or not isinstance(getattr(raw, "sprint_fusion"), SprintDenseResidualFusion):
        raw.sprint_fusion = SprintDenseResidualFusion(
            raw.config.d_model,
            eps=float(raw.config.rms_norm_eps),
            init_gamma=cfg.dense_init_gamma,
        ).to(device=ref_p.device, dtype=ref_p.dtype)

    raw._sprint_cfg = cfg  # type: ignore[attr-defined]
    if not getattr(raw, "_sprint_vos_patched", False):
        raw._orig_forward_before_sprint = raw.forward  # type: ignore[attr-defined]
        raw.forward = types.MethodType(_corrgdn2_sprint_forward, raw)  # type: ignore[method-assign]
        raw._sprint_vos_patched = True  # type: ignore[attr-defined]
        # `_corrgdn2_sprint_forward` already integrates P1-2 flat register concat on both dense & sparse paths,
        # preventing a later `patch_rmsnorm2d_stem_decoder(..., fuse_register_concat=True)` from overwriting it!
        raw._flat_reg_concat_patched = True  # type: ignore[attr-defined]
        # Skip `regional_compile`'s dense-only GDN2 prologue on SPRINT middle blocks so switching
        # `sprint_active=True -> False` at cooldown triggers 0 Dynamo recompiles (does NOT block `gdn2_fast`!).
        for blk in raw.blocks[1:-1]:
            mx = getattr(getattr(blk, "_orig_mod", blk), "mixer", None)
            if isinstance(mx, FrameChunkGatedDeltaNet2) and not getattr(mx, "_gdn2_prologue_compiled", False):
                mx._gdn2_prologue_compiled = True  # type: ignore[attr-defined]

    middle_kinds = [
        getattr(getattr(b, "_orig_mod", b), "kind", "?") for b in raw.blocks[1:-1]
    ]
    return {
        "patched": True,
        "keep_ratio": cfg.keep_ratio,
        "salient_frac": cfg.salient_frac,
        "active": cfg.active,
        "middle_kinds": middle_kinds,
        "all_middle_sparse": all(k in ("G", "A") for k in middle_kinds),
        "n_fusion_params": sum(p.numel() for p in raw.sprint_fusion.parameters()),
    }


def set_sprint_active(model: nn.Module, active: bool) -> bool:
    """Toggle `SPRINT-VOS` token dropping at runtime (e.g. `False` for final 15% dense WSD cooldown).

    Triggers ZERO Dynamo recompiles under `apply_regional_compile`!
    """
    raw = _unwrap_model(model)
    cfg = getattr(raw, "_sprint_cfg", None)
    if cfg is None:
        return False
    prev = bool(cfg.active)
    cfg.active = bool(active)
    return prev


def is_sprint_active(model: nn.Module) -> bool:
    raw = _unwrap_model(model)
    cfg = getattr(raw, "_sprint_cfg", None)
    return bool(cfg is not None and cfg.active)


def register_sprint_presets() -> tuple[str, ...]:
    """Register SPRINT-optimal presets (`H-G-A-A-G-A-A-H` & `H-G-G-A-G-G-A-H`) in `VOS_PRESETS`."""
    base = dict(VOS_PRESETS["corrgdn2_v2_2048_l8"])
    if "corrgdn2_sprint_2048_l8" not in VOS_PRESETS:
        spec = dict(base)
        spec["layer_pattern"] = PATTERN_SPRINT_2H2G4A
        VOS_PRESETS["corrgdn2_sprint_2048_l8"] = spec
    if "corrgdn2_sprint_2h4g2a_2048_l8" not in VOS_PRESETS:
        spec31 = dict(base)
        spec31["layer_pattern"] = PATTERN_SPRINT_2H4G2A
        VOS_PRESETS["corrgdn2_sprint_2h4g2a_2048_l8"] = spec31
    return ("corrgdn2_sprint_2048_l8", "corrgdn2_sprint_2h4g2a_2048_l8")


def build_corrgdn2_sprint_2048_l8(
    *,
    t_len: int = 8,
    img_size: int = 512,
    keep_ratio: float = 0.5,
    salient_frac: float = 0.875,
    apply_sprint: bool = True,
    **overrides: Any,
) -> CorrHyena4DV2:
    """Build SPRINT-ordered `H-G-A-A-G-A-A-H` (`~396.60M`, `48` Tier-1 mats, `1.0000x` ZeRO-1)."""
    spec = dict(VOS_PRESETS["corrgdn2_v2_2048_l8"])
    spec["layer_pattern"] = PATTERN_SPRINT_2H2G4A
    spec["t_len"] = int(t_len)
    spec["img_size"] = int(img_size)
    spec.update(overrides)
    model = CorrHyena4DV2(VOSModelConfig(**spec))
    if apply_sprint:
        patch_sprint_vos(model, keep_ratio=keep_ratio, salient_frac=salient_frac)
    return model


def build_corrgdn2_sprint_2h4g2a_2048_l8(
    *,
    t_len: int = 8,
    img_size: int = 512,
    keep_ratio: float = 0.5,
    salient_frac: float = 0.875,
    apply_sprint: bool = True,
    **overrides: Any,
) -> CorrHyena4DV2:
    """Build SPRINT-ordered `3:1` `H-G-G-A-G-G-A-H` (`~396.82M`, `48` Tier-1 mats, `1.0000x` ZeRO-1)."""
    spec = dict(VOS_PRESETS["corrgdn2_v2_2048_l8"])
    spec["layer_pattern"] = PATTERN_SPRINT_2H4G2A
    spec["t_len"] = int(t_len)
    spec["img_size"] = int(img_size)
    spec.update(overrides)
    model = CorrHyena4DV2(VOSModelConfig(**spec))
    if apply_sprint:
        patch_sprint_vos(model, keep_ratio=keep_ratio, salient_frac=salient_frac)
    return model


__all__ = [
    "PATTERN_SPRINT_2H2G4A",
    "PATTERN_SPRINT_2H4G2A",
    "SprintConfig",
    "SprintDenseResidualFusion",
    "apply_batched_norm_and_rope",
    "apply_batched_norm_and_rope_pytorch",
    "build_corrgdn2_sprint_2048_l8",
    "build_corrgdn2_sprint_2h4g2a_2048_l8",
    "build_sprint_rev_idx",
    "compute_sprint_keep_counts",
    "gather_sprint_rope",
    "gather_sprint_tokens",
    "is_sprint_active",
    "patch_sprint_vos",
    "register_sprint_presets",
    "select_sprint_tokens",
    "set_sprint_active",
]
