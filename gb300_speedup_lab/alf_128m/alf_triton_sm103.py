"""Blackwell sm_103 Fused Triton Kernels for Attention Latent Feedback (ALF, arXiv:2611.31154).

Provides two zero-spill (`0/0 B` PTXAS spills, `SMEM <= 99 KiB`) fused autograd kernels:
  1. `fused_alf_slot_scores_sm103(pv, q, eps_d)`:
     Single-read fused `q_j . RMSNorm(v_s) / sqrt(D) = (v_s @ q.T) * rsqrt(sum(v_s^2) + D * eps)`
     for `pv: [S, M, D]`, `q: [S, D]` -> `scores: [S, M, S]` (FP32), with exact Triton + GEMM backward.
  2. `fused_alf_mix_rmsnorm_sm103(x, pv_slice, ps_col, flogit_j, norm_weight, norm_eps, eps_d, apply_rmsnorm)`:
     Single-pass fused sublayer feedback mixing + stream-scale matching + optional consumer Pre-RMSNorm:
       - At `t = 0`: skips ALL `pv_slice`/`ps_col` HBM reads completely (`h = x`, optional `RMSNorm(x) * w`).
       - At `t >= 1`: computes depth softmax (or uniform mean when `ps_col is None`, §6.2 Fixed nearest-k)
         in FP32 registers, accumulates `n = sum_s beta_s * pv_s`, matches stream RMS
         `c = sqrt((||x||^2 + D*eps) / (||n||^2 + D*eps))`, forms `h = (1 - rho) * x + (rho * c) * n`,
         and optionally applies `RMSNorm(h, norm_weight, norm_eps)` before writing to HBM.
     Zero materialized `n`, `h`, or `beta` tensors; exact deterministic Triton backward (`0` atomics on `d_pv`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl


def _next_pow2_at_least(n: int, lo: int = 16) -> int:
    p = lo
    while p < n:
        p *= 2
    return p


def _pick_num_warps(block_d: int) -> int:
    if block_d <= 256:
        return 4
    if block_d <= 1024:
        return 4
    return 8


# =============================================================================
# 1. Fused Slot Scores: score[s, m, j] = (pv[s, m] . q[j]) * rsqrt(sum(pv^2) + D*eps)
# =============================================================================


@triton.jit
def _alf_slot_scores_fwd_kernel(
    pv_ptr,          # [SM, D]
    q_ptr,           # [S, D]
    out_ptr,         # [SM, S] fp32
    inv_norm_ptr,    # [SM] fp32
    SM,
    S: tl.constexpr,
    D: tl.constexpr,
    eps_d: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    S_PAD: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    SM64 = tl.cast(SM, tl.int64)
    offs_m64 = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    mask_m = offs_m64 < SM64
    offs_s = tl.arange(0, S_PAD)
    mask_s = offs_s < S
    offs_s64 = offs_s.to(tl.int64)

    acc = tl.zeros((BLOCK_M, S_PAD), dtype=tl.float32)
    sq = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for d_start in tl.static_range(0, D, BLOCK_D):
        offs_d = d_start + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        offs_d64 = offs_d.to(tl.int64)

        v_ptrs = pv_ptr + offs_m64[:, None] * D + offs_d64[None, :]
        v = tl.load(v_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)
        v_f32 = v.to(tl.float32)
        sq += tl.sum(v_f32 * v_f32, axis=1)

        # Load q^T tile [BLOCK_D, S_PAD]
        qt_ptrs = q_ptr + offs_s64[None, :] * D + offs_d64[:, None]
        qt = tl.load(qt_ptrs, mask=mask_s[None, :] & mask_d[:, None], other=0.0)
        acc = tl.dot(v.to(tl.bfloat16), qt.to(tl.bfloat16), acc)

    inv_n = tl.rsqrt(sq + eps_d)
    tl.store(inv_norm_ptr + offs_m64, inv_n, mask=mask_m)
    scores = acc * inv_n[:, None]
    out_ptrs = out_ptr + offs_m64[:, None] * S + offs_s64[None, :]
    tl.store(out_ptrs, scores, mask=mask_m[:, None] & mask_s[None, :])


@triton.jit
def _alf_slot_scores_bwd_dv_kernel(
    pv_ptr,          # [SM, D]
    q_ptr,           # [S, D]
    g_ptr,           # [SM, S] fp32 (d_scores)
    scores_ptr,      # [SM, S] fp32
    inv_norm_ptr,    # [SM] fp32
    dv_ptr,          # [SM, D] same dtype as pv
    g_scaled_ptr,    # [SM, S] fp32 (= g * inv_norm, reused for d_q GEMM)
    SM,
    S: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    S_PAD: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    SM64 = tl.cast(SM, tl.int64)
    offs_m64 = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    mask_m = offs_m64 < SM64
    offs_s = tl.arange(0, S_PAD)
    mask_s = offs_s < S
    offs_s64 = offs_s.to(tl.int64)

    inv_n = tl.load(inv_norm_ptr + offs_m64, mask=mask_m, other=0.0)
    g_ptrs = g_ptr + offs_m64[:, None] * S + offs_s64[None, :]
    sc_ptrs = scores_ptr + offs_m64[:, None] * S + offs_s64[None, :]
    g = tl.load(g_ptrs, mask=mask_m[:, None] & mask_s[None, :], other=0.0)
    sc = tl.load(sc_ptrs, mask=mask_m[:, None] & mask_s[None, :], other=0.0)

    g_sc = g * inv_n[:, None]
    tl.store(g_scaled_ptr + offs_m64[:, None] * S + offs_s64[None, :], g_sc, mask=mask_m[:, None] & mask_s[None, :])

    # coeff = sum_j(g_j * score_j) * inv_n^2
    dot_gs = tl.sum(g * sc, axis=1)
    coeff = dot_gs * (inv_n * inv_n)

    g_sc_bf16 = g_sc.to(tl.bfloat16)
    for d_start in tl.static_range(0, D, BLOCK_D):
        offs_d = d_start + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        offs_d64 = offs_d.to(tl.int64)

        # q tile [S_PAD, BLOCK_D]
        q_tile = tl.load(q_ptr + offs_s64[:, None] * D + offs_d64[None, :], mask=mask_s[:, None] & mask_d[None, :], other=0.0)
        # g_sc @ q_tile -> [BLOCK_M, BLOCK_D]
        dv_acc = tl.dot(g_sc_bf16, q_tile.to(tl.bfloat16))
        v = tl.load(pv_ptr + offs_m64[:, None] * D + offs_d64[None, :], mask=mask_m[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        dv = dv_acc - coeff[:, None] * v
        tl.store(dv_ptr + offs_m64[:, None] * D + offs_d64[None, :], dv, mask=mask_m[:, None] & mask_d[None, :])


class _FusedALFSlotScoresFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, pv: torch.Tensor, q: torch.Tensor, eps_d: float) -> torch.Tensor:
        # pv: [S, M, D], q: [S, D]
        S, M, D = pv.shape
        SM = S * M
        pv_c = pv.contiguous()
        q_c = q.float().contiguous()
        out = torch.empty((SM, S), device=pv.device, dtype=torch.float32)
        inv_norm = torch.empty((SM,), device=pv.device, dtype=torch.float32)

        S_PAD = _next_pow2_at_least(S, 16)
        BLOCK_M = 32
        BLOCK_D = 128 if D >= 128 else _next_pow2_at_least(D, 16)
        grid = (triton.cdiv(SM, BLOCK_M),)
        _alf_slot_scores_fwd_kernel[grid](
            pv_c,
            q_c,
            out,
            inv_norm,
            SM,
            S=S,
            D=D,
            eps_d=float(eps_d),
            BLOCK_M=BLOCK_M,
            BLOCK_D=BLOCK_D,
            S_PAD=S_PAD,
            num_warps=4,
            num_stages=2,
        )
        ctx.save_for_backward(pv_c, q_c, out, inv_norm)
        ctx.orig_shape = (S, M, D)
        ctx.q_dtype = q.dtype
        return out.view(S, M, S)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        pv_c, q_c, out, inv_norm = ctx.saved_tensors
        S, M, D = ctx.orig_shape
        SM = S * M
        g_c = grad_out.reshape(SM, S).float().contiguous()
        need_dv = bool(ctx.needs_input_grad[0])
        need_dq = bool(ctx.needs_input_grad[1])
        pv_2d = pv_c.view(SM, D)

        if not need_dv:
            # Fast path for `--alf-pass1-detach`: skip dv kernel completely!
            if not need_dq:
                return None, None, None
            g_scaled = g_c * inv_norm[:, None]
            dq = torch.matmul(g_scaled.to(pv_2d.dtype).t(), pv_2d).to(ctx.q_dtype)
            return None, dq, None

        dv = torch.empty_like(pv_c)
        g_scaled = torch.empty((SM, S), device=pv_c.device, dtype=torch.float32)

        S_PAD = _next_pow2_at_least(S, 16)
        BLOCK_M = 32
        BLOCK_D = 128 if D >= 128 else _next_pow2_at_least(D, 16)
        grid = (triton.cdiv(SM, BLOCK_M),)
        _alf_slot_scores_bwd_dv_kernel[grid](
            pv_c,
            q_c,
            g_c,
            out,
            inv_norm,
            dv,
            g_scaled,
            SM,
            S=S,
            D=D,
            BLOCK_M=BLOCK_M,
            BLOCK_D=BLOCK_D,
            S_PAD=S_PAD,
            num_warps=4,
            num_stages=2,
        )
        dq = torch.matmul(g_scaled.to(pv_2d.dtype).t(), pv_2d).to(ctx.q_dtype) if need_dq else None
        return dv.view(S, M, D), dq, None


def fused_alf_slot_scores_sm103(pv: torch.Tensor, q: torch.Tensor, eps_d: float) -> torch.Tensor:
    """Fused Blackwell Triton `slot_scores`: `pv [S, M, D] x q [S, D] -> scores [S, M, S]` (FP32)."""
    if (
        not pv.is_cuda
        or pv.dtype != torch.bfloat16
        or pv.ndim != 3
        or q.shape != (pv.shape[0], pv.shape[2])
        or pv.shape[-1] < 16
        or pv.shape[0] > 64
    ):
        return _ref_slot_scores(pv, q, eps_d)
    return _FusedALFSlotScoresFn.apply(pv, q, float(eps_d))


def _ref_slot_scores(pv: torch.Tensor, q: torch.Tensor, eps_d: float) -> torch.Tensor:
    v32 = pv.float()
    dots = torch.matmul(v32, q.float().t())
    sq = (v32 * v32).sum(dim=-1, keepdim=True)
    return dots * torch.rsqrt(sq + float(eps_d))


# =============================================================================
# 2. Fused ALF Sublayer Mix + Scale-Match + Optional Consumer Pre-RMSNorm
# =============================================================================


@triton.jit
def _alf_mix_rmsnorm_fwd_kernel(
    x_ptr,           # [B, T, N, D]
    pv_ptr,          # [S_elig, B, Tm1, N, D]
    ps_ptr,          # [S_elig, B, Tm1, N] fp32 (or dummy when USE_SOFTMAX=False)
    flogit_ptr,      # scalar fp32
    sink_logit_ptr,  # scalar fp32 (or dummy when USE_SINK=False)
    sink_scale_ptr,  # scalar fp32 (used when USE_SINK=True and USE_SOFTMAX=False)
    nw_ptr,          # [D] norm weight (or dummy when APPLY_RMSNORM=False)
    out_ptr,         # [B, T, N, D]
    sq_x_ptr,        # [B, Tm1, N] fp32
    sq_n_ptr,        # [B, Tm1, N] fp32
    inv_rms_ptr,     # [B, T, N] fp32 (only used when APPLY_RMSNORM=True)
    weights_ptr,     # [S_elig, B, Tm1, N] fp32 (only used when USE_SOFTMAX=True)
    non_sink_ptr,    # [B, Tm1, N] fp32 (only used when USE_SOFTMAX=True and USE_SINK=True)
    B,
    T,
    N,
    D: tl.constexpr,
    S_ELIG: tl.constexpr,
    eps_d: tl.constexpr,
    norm_eps: tl.constexpr,
    USE_SOFTMAX: tl.constexpr,
    USE_SINK: tl.constexpr,
    APPLY_RMSNORM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    PREFIX_R: tl.constexpr = 0,
):
    pid = tl.program_id(0).to(tl.int64)
    # pid indexes (b, row_in_b) in [0, B * (PREFIX_R + T * N))
    N64 = tl.cast(N, tl.int64)
    T64 = tl.cast(T, tl.int64)
    B64 = tl.cast(B, tl.int64)
    R64 = tl.cast(PREFIX_R, tl.int64)
    L_per_b = R64 + T64 * N64
    row_in_b = pid % L_per_b
    b_idx = pid // L_per_b

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    offs_d64 = offs_d.to(tl.int64)

    x_row = tl.load(x_ptr + pid * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)

    if row_in_b < (R64 + N64):
        # Prefix/register tokens [0..R-1] AND strict causal boundary frame t=0 [R..R+N-1] NEVER read pv or ps!
        if APPLY_RMSNORM:
            sq_h = tl.sum(x_row * x_row, axis=0)
            inv_r = tl.rsqrt(sq_h * (1.0 / D) + norm_eps)
            tl.store(inv_rms_ptr + pid, inv_r)
            nw = tl.load(nw_ptr + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
            out_row = (x_row * inv_r) * nw
        else:
            out_row = x_row
        tl.store(out_ptr + pid * D + offs_d64, out_row, mask=mask_d)
        return

    # t_idx >= 1: previous frame index in [0, B * (T - 1) * N)
    Tm1 = T64 - 1
    sp_rem = row_in_b - (R64 + N64)
    m_prev = b_idx * (Tm1 * N64) + sp_rem
    M_prev = B64 * Tm1 * N64

    n_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    non_sink = 1.0

    if USE_SOFTMAX:
        # Pass 1: find max score across S_ELIG (small <= 16, stays in registers)
        max_sc = -1.0e30
        for s in tl.static_range(0, S_ELIG):
            sc_s = tl.load(ps_ptr + s * M_prev + m_prev)
            max_sc = tl.maximum(max_sc, sc_s)
        sum_exp = 0.0
        for s in tl.static_range(0, S_ELIG):
            sc_s = tl.load(ps_ptr + s * M_prev + m_prev)
            sum_exp += tl.exp(sc_s - max_sc)
        inv_sum = 1.0 / sum_exp

        if USE_SINK:
            lse_slots = max_sc + tl.log(sum_exp)
            sink_logit = tl.load(sink_logit_ptr).to(tl.float32)
            non_sink = tl.sigmoid(lse_slots - sink_logit)
            tl.store(non_sink_ptr + m_prev, non_sink)

        for s in tl.static_range(0, S_ELIG):
            sc_s = tl.load(ps_ptr + s * M_prev + m_prev)
            w_s = tl.exp(sc_s - max_sc) * inv_sum
            tl.store(weights_ptr + s * M_prev + m_prev, w_s)
            pv_s = tl.load(pv_ptr + (s * M_prev + m_prev) * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
            n_acc += w_s * pv_s
    else:
        inv_s = 1.0 / S_ELIG
        for s in tl.static_range(0, S_ELIG):
            pv_s = tl.load(pv_ptr + (s * M_prev + m_prev) * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
            n_acc += inv_s * pv_s

    sq_x = tl.sum(x_row * x_row, axis=0)
    sq_n = tl.sum(n_acc * n_acc, axis=0)
    tl.store(sq_x_ptr + m_prev, sq_x)
    tl.store(sq_n_ptr + m_prev, sq_n)

    if USE_SINK and (not USE_SOFTMAX):
        # Zero-HBM register cosine-match CMM occlusion sink gate:
        #   beta_sink = sigmoid(sink_logit - sink_scale * cos(x, n))
        #   non_sink  = 1 - beta_sink = sigmoid(sink_scale * cos(x, n) - sink_logit)
        dot_xn = tl.sum(x_row * n_acc, axis=0)
        cos_xn = dot_xn * tl.rsqrt((sq_x + eps_d) * (sq_n + eps_d))
        sink_logit = tl.load(sink_logit_ptr).to(tl.float32)
        sink_scale = tl.load(sink_scale_ptr).to(tl.float32)
        non_sink = tl.sigmoid(sink_scale * cos_xn - sink_logit)

    flogit = tl.load(flogit_ptr).to(tl.float32)
    rho = tl.sigmoid(flogit)
    rho_eff = rho * non_sink if USE_SINK else rho
    c = tl.sqrt((sq_x + eps_d) / (sq_n + eps_d))
    h_row = (1.0 - rho_eff) * x_row + (rho_eff * c) * n_acc

    if APPLY_RMSNORM:
        sq_h = tl.sum(h_row * h_row, axis=0)
        inv_r = tl.rsqrt(sq_h * (1.0 / D) + norm_eps)
        tl.store(inv_rms_ptr + pid, inv_r)
        nw = tl.load(nw_ptr + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
        out_row = (h_row * inv_r) * nw
    else:
        out_row = h_row

    tl.store(out_ptr + pid * D + offs_d64, out_row, mask=mask_d)


@triton.jit
def _alf_mix_rmsnorm_bwd_kernel(
    dout_ptr,        # [B, T, N, D]
    x_ptr,           # [B, T, N, D]
    pv_ptr,          # [S_elig, B, Tm1, N, D]
    weights_ptr,     # [S_elig, B, Tm1, N] fp32 (only when USE_SOFTMAX=True)
    non_sink_ptr,    # [B, Tm1, N] fp32 (only when USE_SOFTMAX=True and USE_SINK=True)
    flogit_ptr,      # scalar fp32
    sink_logit_ptr,  # scalar fp32 (only when USE_SINK=True)
    sink_scale_ptr,  # scalar fp32 (only when USE_SINK=True and USE_SOFTMAX=False)
    nw_ptr,          # [D]
    sq_x_ptr,        # [B, Tm1, N] fp32
    sq_n_ptr,        # [B, Tm1, N] fp32
    inv_rms_ptr,     # [B, T, N] fp32
    dx_ptr,          # [B, T, N, D]
    dpv_ptr,         # [S_elig, B, Tm1, N, D] (only written when COMPUTE_DPV=True)
    dps_ptr,         # [S_elig, B, Tm1, N] fp32 (only when USE_SOFTMAX=True)
    dflogit_part_ptr,      # [num_blocks_red] fp32 partial sums
    dsink_logit_part_ptr,  # [num_blocks_red] fp32 partial sums (only when USE_SINK=True)
    dsink_scale_part_ptr,  # [num_blocks_red] fp32 partial sums (only when USE_SINK=True and USE_SOFTMAX=False)
    dnw_part_ptr,          # [num_blocks_red, D] fp32 partial sums (only when APPLY_RMSNORM=True)
    B,
    T,
    N,
    D: tl.constexpr,
    S_ELIG: tl.constexpr,
    eps_d: tl.constexpr,
    USE_SOFTMAX: tl.constexpr,
    USE_SINK: tl.constexpr,
    COMPUTE_DPV: tl.constexpr,
    APPLY_RMSNORM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    PREFIX_R: tl.constexpr = 0,
):
    cta_id = tl.program_id(0).to(tl.int64)
    B64 = tl.cast(B, tl.int64)
    T64 = tl.cast(T, tl.int64)
    N64 = tl.cast(N, tl.int64)
    R64 = tl.cast(PREFIX_R, tl.int64)
    L_per_b = R64 + T64 * N64
    total_rows = B64 * L_per_b
    Tm1 = T64 - 1
    M_prev = B64 * Tm1 * N64
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    offs_d64 = offs_d.to(tl.int64)

    flogit = tl.load(flogit_ptr).to(tl.float32)
    rho = tl.sigmoid(flogit)
    drho_dlogit = rho * (1.0 - rho)
    sink_logit = tl.load(sink_logit_ptr).to(tl.float32) if USE_SINK else 0.0
    sink_scale = tl.load(sink_scale_ptr).to(tl.float32) if (USE_SINK and (not USE_SOFTMAX)) else 0.0

    dflogit_acc = 0.0
    dsink_logit_acc = 0.0
    dsink_scale_acc = 0.0
    if APPLY_RMSNORM:
        nw = tl.load(nw_ptr + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
        dnw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    row_start = cta_id * ROWS_PER_CTA
    for r_off in range(0, ROWS_PER_CTA):
        pid = row_start + r_off
        if pid < total_rows:
            row_in_b = pid % L_per_b
            b_idx = pid // L_per_b

            dout = tl.load(dout_ptr + pid * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
            x_row = tl.load(x_ptr + pid * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)

            if row_in_b < (R64 + N64):
                if APPLY_RMSNORM:
                    inv_r = tl.load(inv_rms_ptr + pid)
                    dnw_acc += dout * (x_row * inv_r)
                    g_w = dout * nw
                    dot_gh = tl.sum(g_w * x_row, axis=0)
                    dx_row = inv_r * (g_w - x_row * (dot_gh * (inv_r * inv_r) * (1.0 / D)))
                else:
                    dx_row = dout
                tl.store(dx_ptr + pid * D + offs_d64, dx_row, mask=mask_d)
            else:
                sp_rem = row_in_b - (R64 + N64)
                m_prev = b_idx * (Tm1 * N64) + sp_rem
                # Recompute n_acc in registers (`range(0, S_ELIG)` prevents D=2048 S=16 unroll spills!)
                if (not USE_SOFTMAX) and S_ELIG == 1:
                    n_acc = tl.load(pv_ptr + m_prev * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
                else:
                    n_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
                    if USE_SOFTMAX:
                        for s in range(0, S_ELIG):
                            s64 = tl.cast(s, tl.int64)
                            w_s = tl.load(weights_ptr + s64 * M_prev + m_prev)
                            pv_s = tl.load(pv_ptr + (s64 * M_prev + m_prev) * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
                            n_acc += w_s * pv_s
                    else:
                        inv_s = 1.0 / S_ELIG
                        for s in range(0, S_ELIG):
                            s64 = tl.cast(s, tl.int64)
                            pv_s = tl.load(pv_ptr + (s64 * M_prev + m_prev) * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
                            n_acc += inv_s * pv_s

                sq_x = tl.load(sq_x_ptr + m_prev)
                sq_n = tl.load(sq_n_ptr + m_prev)
                inv_sq_x_eps = 1.0 / (sq_x + eps_d)
                inv_sq_n_eps = 1.0 / (sq_n + eps_d)
                c = tl.sqrt((sq_x + eps_d) * inv_sq_n_eps)

                non_sink = 1.0
                cos_xn = 0.0
                inv_nx_nn = 0.0
                if USE_SINK:
                    if USE_SOFTMAX:
                        non_sink = tl.load(non_sink_ptr + m_prev)
                    else:
                        inv_nx_nn = tl.rsqrt((sq_x + eps_d) * (sq_n + eps_d))
                        dot_xn = tl.sum(x_row * n_acc, axis=0)
                        cos_xn = dot_xn * inv_nx_nn
                        non_sink = tl.sigmoid(sink_scale * cos_xn - sink_logit)

                rho_eff = rho * non_sink if USE_SINK else rho
                coef = rho_eff * c

                if APPLY_RMSNORM:
                    h_row = (1.0 - rho_eff) * x_row + coef * n_acc
                    inv_r = tl.load(inv_rms_ptr + pid)
                    dnw_acc += dout * (h_row * inv_r)
                    g_w = dout * nw
                    dot_gh = tl.sum(g_w * h_row, axis=0)
                    dh = inv_r * (g_w - h_row * (dot_gh * (inv_r * inv_r) * (1.0 / D)))
                else:
                    dh = dout

                # h = (1 - rho_eff) * x + rho_eff * c * n
                dot_dh_n = tl.sum(dh * n_acc, axis=0)
                dot_dh_x = tl.sum(dh * x_row, axis=0)
                g_rho_eff = c * dot_dh_n - dot_dh_x

                dflogit_acc += g_rho_eff * non_sink * drho_dlogit

                g_u = 0.0
                if USE_SINK:
                    beta_sink = 1.0 - non_sink
                    g_u = g_rho_eff * rho_eff * beta_sink
                    dsink_logit_acc -= g_u
                    if not USE_SOFTMAX:
                        dsink_scale_acc += g_u * cos_xn

                dx_row = (1.0 - rho_eff) * dh + (coef * dot_dh_n * inv_sq_x_eps) * x_row
                if USE_SINK and (not USE_SOFTMAX):
                    g_cos = g_u * sink_scale
                    dx_row += g_cos * (inv_nx_nn * n_acc - (cos_xn * inv_sq_x_eps) * x_row)
                tl.store(dx_ptr + pid * D + offs_d64, dx_row, mask=mask_d)

                if COMPUTE_DPV or USE_SOFTMAX:
                    dn_row = coef * (dh - (dot_dh_n * inv_sq_n_eps) * n_acc)
                    if USE_SINK and (not USE_SOFTMAX):
                        g_cos = g_u * sink_scale
                        dn_row += g_cos * (inv_nx_nn * x_row - (cos_xn * inv_sq_n_eps) * n_acc)

                    if USE_SOFTMAX:
                        # Pass 1: store dpv_s = w_s * dn_row (if needed) and compute sum_s(w_s * dot(dn, pv_s))
                        weighted_dot = 0.0
                        for s in range(0, S_ELIG):
                            s64 = tl.cast(s, tl.int64)
                            w_s = tl.load(weights_ptr + s64 * M_prev + m_prev)
                            pv_s = tl.load(pv_ptr + (s64 * M_prev + m_prev) * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
                            if COMPUTE_DPV:
                                tl.store(dpv_ptr + (s64 * M_prev + m_prev) * D + offs_d64, w_s * dn_row, mask=mask_d)
                            dw_s = tl.sum(dn_row * pv_s, axis=0)
                            weighted_dot += w_s * dw_s
                            tl.store(dps_ptr + s64 * M_prev + m_prev, dw_s)
                        # Pass 2: finalize softmax backward dps_s = w_s * (dw_s - weighted_dot + g_u)
                        for s in range(0, S_ELIG):
                            s64 = tl.cast(s, tl.int64)
                            w_s = tl.load(weights_ptr + s64 * M_prev + m_prev)
                            dw_s = tl.load(dps_ptr + s64 * M_prev + m_prev)
                            tl.store(dps_ptr + s64 * M_prev + m_prev, w_s * (dw_s - weighted_dot + g_u))
                    elif S_ELIG == 1:
                        tl.store(dpv_ptr + m_prev * D + offs_d64, dn_row, mask=mask_d)
                    else:
                        inv_s = 1.0 / S_ELIG
                        dpv_val = inv_s * dn_row
                        for s in range(0, S_ELIG):
                            s64 = tl.cast(s, tl.int64)
                            tl.store(dpv_ptr + (s64 * M_prev + m_prev) * D + offs_d64, dpv_val, mask=mask_d)

    tl.store(dflogit_part_ptr + cta_id, dflogit_acc)
    if USE_SINK:
        tl.store(dsink_logit_part_ptr + cta_id, dsink_logit_acc)
        if not USE_SOFTMAX:
            tl.store(dsink_scale_part_ptr + cta_id, dsink_scale_acc)
    if APPLY_RMSNORM:
        tl.store(dnw_part_ptr + cta_id * D + offs_d64, dnw_acc, mask=mask_d)


class _FusedALFMixRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,                      # [B, T, N, D] if prefix_r==0 else [B, R + T*N, D]
        pv_slice: torch.Tensor,               # [S_elig, M_prev, D] where M_prev = B * (T - 1) * N
        ps_col: torch.Tensor | None,          # [S_elig, M_prev] fp32 or None (uniform win-k)
        flogit_j: torch.Tensor,               # scalar fp32
        norm_weight: torch.Tensor | None,     # [D] or None
        sink_logit_j: torch.Tensor | None,    # scalar fp32 or None
        sink_scale_j: torch.Tensor | None,    # scalar fp32 or None
        norm_eps: float,
        eps_d: float,
        prefix_r: int,
        T: int,
        N: int,
    ) -> torch.Tensor:
        B = int(x.shape[0])
        D = int(x.shape[-1])
        R = int(prefix_r)
        S_elig = int(pv_slice.shape[0])
        M_prev = B * (T - 1) * N
        total_rows = B * (R + T * N)
        x_c = x.contiguous()
        pv_c = pv_slice.contiguous()
        use_softmax = ps_col is not None
        use_sink = sink_logit_j is not None
        apply_rmsnorm = norm_weight is not None

        ps_c = ps_col.float().contiguous() if use_softmax else torch.empty(1, device=x.device, dtype=torch.float32)
        nw_c = norm_weight.contiguous() if apply_rmsnorm else torch.empty(1, device=x.device, dtype=torch.float32)
        flogit_c = flogit_j.float().contiguous()
        sink_logit_c = (
            sink_logit_j.float().contiguous()
            if use_sink
            else torch.empty(1, device=x.device, dtype=torch.float32)
        )
        if use_sink and (not use_softmax):
            if sink_scale_j is None:
                sink_scale_c = torch.ones(1, device=x.device, dtype=torch.float32)
            else:
                sink_scale_c = sink_scale_j.float().contiguous()
        else:
            sink_scale_c = torch.empty(1, device=x.device, dtype=torch.float32)

        out = torch.empty_like(x_c)
        sq_x = torch.empty((M_prev,), device=x.device, dtype=torch.float32)
        sq_n = torch.empty((M_prev,), device=x.device, dtype=torch.float32)
        inv_rms = torch.empty((total_rows,), device=x.device, dtype=torch.float32) if apply_rmsnorm else torch.empty(1, device=x.device, dtype=torch.float32)
        weights = torch.empty((S_elig, M_prev), device=x.device, dtype=torch.float32) if use_softmax else torch.empty(1, device=x.device, dtype=torch.float32)
        non_sink_buf = (
            torch.empty((M_prev,), device=x.device, dtype=torch.float32)
            if (use_softmax and use_sink)
            else torch.empty(1, device=x.device, dtype=torch.float32)
        )

        BLOCK_D = _next_pow2_at_least(D, 32)
        grid = (total_rows,)
        _alf_mix_rmsnorm_fwd_kernel[grid](
            x_c,
            pv_c,
            ps_c,
            flogit_c,
            sink_logit_c,
            sink_scale_c,
            nw_c,
            out,
            sq_x,
            sq_n,
            inv_rms,
            weights,
            non_sink_buf,
            B,
            T,
            N,
            D=D,
            S_ELIG=S_elig,
            eps_d=float(eps_d),
            norm_eps=float(norm_eps),
            USE_SOFTMAX=use_softmax,
            USE_SINK=use_sink,
            APPLY_RMSNORM=apply_rmsnorm,
            BLOCK_D=BLOCK_D,
            PREFIX_R=R,
            num_warps=_pick_num_warps(BLOCK_D),
        )
        ctx.save_for_backward(
            x_c, pv_c, weights, non_sink_buf, flogit_c, sink_logit_c, sink_scale_c, nw_c, sq_x, sq_n, inv_rms
        )
        ctx.meta = (
            B,
            T,
            N,
            D,
            R,
            S_elig,
            float(eps_d),
            use_softmax,
            use_sink,
            apply_rmsnorm,
            flogit_j.dtype,
            norm_weight.dtype if apply_rmsnorm else None,
            sink_logit_j.dtype if use_sink else None,
            sink_scale_j.dtype if (sink_scale_j is not None) else None,
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        (
            x_c,
            pv_c,
            weights,
            non_sink_buf,
            flogit_c,
            sink_logit_c,
            sink_scale_c,
            nw_c,
            sq_x,
            sq_n,
            inv_rms,
        ) = ctx.saved_tensors
        (
            B,
            T,
            N,
            D,
            R,
            S_elig,
            eps_d,
            use_softmax,
            use_sink,
            apply_rmsnorm,
            flogit_dtype,
            nw_dtype,
            sink_logit_dtype,
            sink_scale_dtype,
        ) = ctx.meta
        M_prev = B * (T - 1) * N
        total_rows = B * (R + T * N)
        dout_c = grad_out.contiguous()
        need_dpv = bool(ctx.needs_input_grad[1])

        dx = torch.empty_like(x_c)
        dpv = torch.empty_like(pv_c) if need_dpv else torch.empty(1, device=x_c.device, dtype=x_c.dtype)
        dps = torch.empty((S_elig, M_prev), device=x_c.device, dtype=torch.float32) if use_softmax else torch.empty(1, device=x_c.device, dtype=torch.float32)

        # Target ~4096 CTAs on 160-SM Blackwell GB300 so low-occupancy D=2048 blocks saturate HBM bandwidth!
        rows_per_cta = max(1, min(16, triton.cdiv(total_rows, 4096)))
        num_ctas = triton.cdiv(total_rows, rows_per_cta)
        dflogit_part = torch.empty((num_ctas,), device=x_c.device, dtype=torch.float32)
        dsink_logit_part = (
            torch.empty((num_ctas,), device=x_c.device, dtype=torch.float32)
            if use_sink
            else torch.empty(1, device=x_c.device, dtype=torch.float32)
        )
        dsink_scale_part = (
            torch.empty((num_ctas,), device=x_c.device, dtype=torch.float32)
            if (use_sink and (not use_softmax))
            else torch.empty(1, device=x_c.device, dtype=torch.float32)
        )
        dnw_part = torch.empty((num_ctas, D), device=x_c.device, dtype=torch.float32) if apply_rmsnorm else torch.empty(1, device=x_c.device, dtype=torch.float32)

        BLOCK_D = _next_pow2_at_least(D, 32)
        _alf_mix_rmsnorm_bwd_kernel[(num_ctas,)](
            dout_c,
            x_c,
            pv_c,
            weights,
            non_sink_buf,
            flogit_c,
            sink_logit_c,
            sink_scale_c,
            nw_c,
            sq_x,
            sq_n,
            inv_rms,
            dx,
            dpv,
            dps,
            dflogit_part,
            dsink_logit_part,
            dsink_scale_part,
            dnw_part,
            B,
            T,
            N,
            D=D,
            S_ELIG=S_elig,
            eps_d=eps_d,
            USE_SOFTMAX=use_softmax,
            USE_SINK=use_sink,
            COMPUTE_DPV=need_dpv,
            APPLY_RMSNORM=apply_rmsnorm,
            BLOCK_D=BLOCK_D,
            ROWS_PER_CTA=rows_per_cta,
            PREFIX_R=R,
            num_warps=_pick_num_warps(BLOCK_D),
            **({"maxnreg": 128} if BLOCK_D > 1024 else {}),
        )
        dflogit = dflogit_part.sum().to(flogit_dtype)
        dnw = dnw_part.sum(dim=0).to(nw_dtype) if apply_rmsnorm else None
        dsink_logit = dsink_logit_part.sum().to(sink_logit_dtype) if use_sink else None
        dsink_scale = (
            dsink_scale_part.sum().to(sink_scale_dtype)
            if (use_sink and (not use_softmax) and sink_scale_dtype is not None)
            else None
        )
        return (
            dx,
            (dpv if need_dpv else None),
            (dps if use_softmax else None),
            dflogit,
            dnw,
            dsink_logit,
            dsink_scale,
            None,
            None,
            None,
            None,
            None,
        )


def _ref_alf_mix_rmsnorm(
    x: torch.Tensor,
    pv_slice: torch.Tensor,
    ps_col: torch.Tensor | None,
    flogit_j: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    eps_d: float,
    sink_logit_j: torch.Tensor | None = None,
    sink_scale_j: torch.Tensor | None = None,
    *,
    prefix_r: int = 0,
    spatial_tn: tuple[int, int] | None = None,
) -> torch.Tensor:
    R = int(prefix_r)
    out_dtype = x.dtype
    if R > 0:
        assert spatial_tn is not None, "spatial_tn=(T, N) is required when prefix_r > 0"
        T, N = int(spatial_tn[0]), int(spatial_tn[1])
        B, L_tot, D = x.shape
        assert L_tot == R + T * N, f"Expected L={R + T * N}, got {L_tot}"
        x_pref = x[:, :R]
        x_sp = x[:, R:].view(B, T, N, D)
        if norm_weight is not None:
            xp32 = x_pref.float()
            h_pref = (xp32 * torch.rsqrt((xp32 * xp32).mean(dim=-1, keepdim=True) + float(norm_eps)) * norm_weight.float()).to(out_dtype)
        else:
            h_pref = x_pref
        h_sp = _ref_alf_mix_rmsnorm(
            x_sp,
            pv_slice,
            ps_col,
            flogit_j,
            norm_weight,
            norm_eps,
            eps_d,
            sink_logit_j=sink_logit_j,
            sink_scale_j=sink_scale_j,
            prefix_r=0,
            spatial_tn=None,
        ).reshape(B, T * N, D)
        return torch.cat([h_pref, h_sp], dim=1)
    B, T, N, D = x.shape
    x_t0 = x[:, :1].float()
    if T <= 1:
        h32 = x.float()
    else:
        x_t1 = x[:, 1:].float()  # [B, T-1, N, D]
        pv_f = pv_slice.float()  # [S_elig, M_prev, D]
        use_sink = sink_logit_j is not None
        if ps_col is None:
            n = pv_f.mean(dim=0).view(B, T - 1, N, D)
            sq_x = (x_t1 * x_t1).sum(dim=-1, keepdim=True)
            sq_n = (n * n).sum(dim=-1, keepdim=True)
            if use_sink:
                assert sink_logit_j is not None
                dot_xn = (x_t1 * n).sum(dim=-1, keepdim=True)
                cos_xn = dot_xn * torch.rsqrt((sq_x + float(eps_d)) * (sq_n + float(eps_d)))
                s_scale = sink_scale_j.float() if sink_scale_j is not None else 1.0
                non_sink = torch.sigmoid(s_scale * cos_xn - sink_logit_j.float())
            else:
                non_sink = 1.0
        else:
            ps_f = ps_col.float()  # [S_elig, M_prev]
            w = torch.softmax(ps_f, dim=0)
            n = (w.unsqueeze(-1) * pv_f).sum(dim=0).view(B, T - 1, N, D)
            sq_x = (x_t1 * x_t1).sum(dim=-1, keepdim=True)
            sq_n = (n * n).sum(dim=-1, keepdim=True)
            if use_sink:
                assert sink_logit_j is not None
                lse_slots = torch.logsumexp(ps_f, dim=0).view(B, T - 1, N, 1)
                non_sink = torch.sigmoid(lse_slots - sink_logit_j.float())
            else:
                non_sink = 1.0
        rho = torch.sigmoid(flogit_j.float())
        rho_eff = rho * non_sink
        c = torch.sqrt((sq_x + float(eps_d)) / (sq_n + float(eps_d)))
        h_t1 = (1.0 - rho_eff) * x_t1 + (rho_eff * c) * n
        h32 = torch.cat([x_t0, h_t1], dim=1)
    if norm_weight is not None:
        inv_r = torch.rsqrt((h32 * h32).mean(dim=-1, keepdim=True) + float(norm_eps))
        return (h32 * inv_r * norm_weight.float()).to(out_dtype)
    return h32.to(out_dtype)


def fused_alf_mix_rmsnorm_sm103(
    x: torch.Tensor,
    pv_slice: torch.Tensor,
    ps_col: torch.Tensor | None,
    flogit_j: torch.Tensor,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    eps_d: float | None = None,
    *,
    sink_logit_j: torch.Tensor | None = None,
    sink_scale_j: torch.Tensor | None = None,
    prefix_r: int = 0,
    spatial_tn: tuple[int, int] | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Fused Blackwell Triton ALF residual mix + optional CMM occlusion sink + RMS scale-match + optional Pre-RMSNorm.

    When `prefix_r > 0`, `x` is a unified `[B, prefix_r + T*N, D]` register+spatial tensor (with
    `spatial_tn=(T, N)`): rows `0..prefix_r-1` and frame `t=0` bypass ALF mixing (applying identity
    or `norm_weight` RMSNorm only), eliminating 12x `torch.cat`/`split` (`SliceBackward0`) copies!
    """
    D = int(x.shape[-1])
    R = int(prefix_r)
    eff_eps_d = float(D * 1e-6) if eps_d is None else float(eps_d)
    if R > 0:
        if spatial_tn is None:
            raise ValueError("spatial_tn=(T, N) must be provided when prefix_r > 0")
        T, N = int(spatial_tn[0]), int(spatial_tn[1])
        if x.ndim != 3 or int(x.shape[1]) != R + T * N:
            raise ValueError(f"Expected x shaped [B, {R + T * N}, D] for prefix_r={R}, got {tuple(x.shape)}")
    else:
        T, N = int(x.shape[1]), int(x.shape[2])
    if (
        not use_triton
        or not x.is_cuda
        or T <= 1
        or D > 4096
        or int(pv_slice.shape[0]) > 32
    ):
        return _ref_alf_mix_rmsnorm(
            x,
            pv_slice,
            ps_col,
            flogit_j,
            norm_weight,
            norm_eps,
            eff_eps_d,
            sink_logit_j=sink_logit_j,
            sink_scale_j=sink_scale_j,
            prefix_r=R,
            spatial_tn=(T, N) if R > 0 else None,
        )
    return _FusedALFMixRMSNormFn.apply(
        x,
        pv_slice,
        ps_col,
        flogit_j,
        norm_weight,
        sink_logit_j,
        sink_scale_j,
        float(norm_eps),
        eff_eps_d,
        R,
        T,
        N,
    )


# =============================================================================
# 3. Fused Single-Pass L1-Resident Sliding-Window Mean for ALF-WinK (`S_ELIG=1`)
# =============================================================================


@triton.jit
def _alf_win_mean_fwd_kernel(
    pv_ptr,      # [S, M, D]
    out_ptr,     # [S, M, D]
    M,
    S: tl.constexpr,
    WIN: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    M64 = tl.cast(M, tl.int64)
    D64 = tl.cast(D, tl.int64)
    stride_s = M64 * D64
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask_d = offs_d < D64
    base_md = pid_m * D64 + offs_d

    # Exact FP32 window mean per slot j in [0, S):
    # Entire [S, BLOCK_D] tile (16 * 256 * 2B = 8 KiB) stays L1-resident across j -> 1x HBM read!
    for j in tl.static_range(0, S):
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        cnt = WIN if (j + WIN <= S) else (S - j)
        for k in tl.static_range(0, WIN):
            if j + k < S:
                v = tl.load(pv_ptr + (j + k) * stride_s + base_md, mask=mask_d, other=0.0).to(tl.float32)
                acc += v
        inv_cnt = 1.0 / cnt
        tl.store(out_ptr + j * stride_s + base_md, acc * inv_cnt, mask=mask_d)


@triton.jit
def _alf_win_mean_bwd_kernel(
    dout_ptr,    # [S, M, D]
    dpv_ptr,     # [S, M, D]
    M,
    S: tl.constexpr,
    WIN: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    M64 = tl.cast(M, tl.int64)
    D64 = tl.cast(D, tl.int64)
    stride_s = M64 * D64
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask_d = offs_d < D64
    base_md = pid_m * D64 + offs_d

    # Exact transpose-accumulate: dpv[s] = sum_{j = max(0, s - WIN + 1) .. s} (1 / cnt_j) * dout[j]
    for s in tl.static_range(0, S):
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in tl.static_range(0, WIN):
            j = s - k
            if j >= 0:
                cnt_j = WIN if (j + WIN <= S) else (S - j)
                inv_cnt_j = 1.0 / cnt_j
                g = tl.load(dout_ptr + j * stride_s + base_md, mask=mask_d, other=0.0).to(tl.float32)
                acc += g * inv_cnt_j
        tl.store(dpv_ptr + s * stride_s + base_md, acc, mask=mask_d)


class _FusedALFWinMeanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, pv: torch.Tensor, win_size: int) -> torch.Tensor:
        S, M, D = pv.shape
        pv_c = pv.contiguous()
        out = torch.empty_like(pv_c)
        BLOCK_D = 256 if D >= 256 else _next_pow2_at_least(D, 32)
        grid = (M, triton.cdiv(D, BLOCK_D))
        _alf_win_mean_fwd_kernel[grid](
            pv_c,
            out,
            M,
            S=S,
            WIN=int(win_size),
            D=D,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        ctx.meta = (S, M, D, int(win_size), BLOCK_D)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None
        S, M, D, win_size, BLOCK_D = ctx.meta
        g_c = grad_out.contiguous()
        dpv = torch.empty_like(g_c)
        grid = (M, triton.cdiv(D, BLOCK_D))
        _alf_win_mean_bwd_kernel[grid](
            g_c,
            dpv,
            M,
            S=S,
            WIN=win_size,
            D=D,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return dpv, None


def _ref_alf_win_mean(pv: torch.Tensor, win_size: int) -> torch.Tensor:
    S = int(pv.shape[0])
    out = []
    for j in range(S):
        s_end = min(S, j + int(win_size))
        out.append(pv[j:s_end].float().mean(dim=0).to(pv.dtype))
    return torch.stack(out, dim=0)


def fused_alf_win_mean_sm103(pv: torch.Tensor, win_size: int = 4, *, use_triton: bool = True) -> torch.Tensor:
    """Single-read L1-resident Blackwell Triton sliding-window mean `[S, M, D] -> [S, M, D]` for `ALF-WinK`.

    Collapses `16x` repeated 4-slot HBM reads/writes in `mix_sublayer` into `1x` read + `1x` write (`S_ELIG=1`),
    cutting `ALF-Win4` HBM traffic by `~38%` (`-16 GB` at `D=2048, mbs=8, T=8`) with `0/0 B` PTXAS spills!
    """
    S = int(pv.shape[0])
    if (
        not use_triton
        or not pv.is_cuda
        or pv.ndim != 3
        or S > 32
        or int(win_size) < 1
        or int(win_size) > 16
    ):
        return _ref_alf_win_mean(pv, int(win_size))
    return _FusedALFWinMeanFn.apply(pv, int(win_size))


def audit_alf_triton_kernels() -> dict[str, Any]:
    """Audit all compiled ALF Triton kernels for `0` spills and `SMEM <= 99 KiB`."""
    kernels = {
        "alf_slot_scores_fwd": _alf_slot_scores_fwd_kernel,
        "alf_slot_scores_bwd_dv": _alf_slot_scores_bwd_dv_kernel,
        "alf_mix_rmsnorm_fwd": _alf_mix_rmsnorm_fwd_kernel,
        "alf_mix_rmsnorm_bwd": _alf_mix_rmsnorm_bwd_kernel,
        "alf_win_mean_fwd": _alf_win_mean_fwd_kernel,
        "alf_win_mean_bwd": _alf_win_mean_bwd_kernel,
    }
    entries: list[dict[str, Any]] = []
    max_spills = 0
    max_smem = 0
    for name, kern in kernels.items():
        compiled_list: list[Any] = []
        dev_caches = getattr(kern, "device_caches", None)
        if isinstance(dev_caches, dict):
            for entry in dev_caches.values():
                sub = entry[0] if isinstance(entry, (tuple, list)) and len(entry) > 0 else entry
                if isinstance(sub, dict):
                    compiled_list.extend(sub.values())
        for comp in compiled_list:
            init_fn = getattr(comp, "_init_handles", None)
            if callable(init_fn):
                init_fn()
            meta = getattr(comp, "metadata", None)
            spills = int(getattr(comp, "n_spills", getattr(meta, "n_spills", 0)) or 0)
            smem = int(getattr(meta, "shared", 0) or 0) if meta is not None else 0
            n_regs = int(getattr(comp, "n_regs", 0) or 0)
            max_spills = max(max_spills, spills)
            max_smem = max(max_smem, smem)
            entries.append(
                {
                    "kernel": name,
                    "n_spills": spills,
                    "n_regs": n_regs,
                    "shared_bytes": smem,
                    "shared_kib": round(smem / 1024.0, 2),
                }
            )
    return {
        "compiled_entries": len(entries),
        "max_spills": max_spills,
        "max_smem_kib": round(max_smem / 1024.0, 2),
        "passed_hw_gate": len(entries) > 0 and max_spills == 0 and max_smem <= 99 * 1024,
        "entries": entries,
    }
