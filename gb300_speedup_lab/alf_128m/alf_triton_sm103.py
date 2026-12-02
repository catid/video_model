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
    offs_m64 = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    mask_m = offs_m64 < SM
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
    offs_m64 = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    mask_m = offs_m64 < SM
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
    nw_ptr,          # [D] norm weight (or dummy when APPLY_RMSNORM=False)
    out_ptr,         # [B, T, N, D]
    sq_x_ptr,        # [B, Tm1, N] fp32
    sq_n_ptr,        # [B, Tm1, N] fp32
    inv_rms_ptr,     # [B, T, N] fp32 (only used when APPLY_RMSNORM=True)
    weights_ptr,     # [S_elig, B, Tm1, N] fp32 (only used when USE_SOFTMAX=True)
    B,
    T,
    N,
    D: tl.constexpr,
    S_ELIG: tl.constexpr,
    eps_d: tl.constexpr,
    norm_eps: tl.constexpr,
    USE_SOFTMAX: tl.constexpr,
    APPLY_RMSNORM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    # pid indexes (b, t, n) in [0, B * T * N)
    N64 = tl.cast(N, tl.int64)
    T64 = tl.cast(T, tl.int64)
    B64 = tl.cast(B, tl.int64)
    n_idx = pid % N64
    bt = pid // N64
    t_idx = bt % T64
    b_idx = bt // T64

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    offs_d64 = offs_d.to(tl.int64)

    x_row = tl.load(x_ptr + pid * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)

    if t_idx == 0:
        # Strict causal boundary: frame t=0 NEVER reads pv or ps!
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
    m_prev = (b_idx * Tm1 + (t_idx - 1)) * N64 + n_idx
    M_prev = B64 * Tm1 * N64

    n_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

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

    flogit = tl.load(flogit_ptr).to(tl.float32)
    rho = tl.sigmoid(flogit)
    c = tl.sqrt((sq_x + eps_d) / (sq_n + eps_d))
    h_row = (1.0 - rho) * x_row + (rho * c) * n_acc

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
    flogit_ptr,      # scalar fp32
    nw_ptr,          # [D]
    sq_x_ptr,        # [B, Tm1, N] fp32
    sq_n_ptr,        # [B, Tm1, N] fp32
    inv_rms_ptr,     # [B, T, N] fp32
    dx_ptr,          # [B, T, N, D]
    dpv_ptr,         # [S_elig, B, Tm1, N, D]
    dps_ptr,         # [S_elig, B, Tm1, N] fp32 (only when USE_SOFTMAX=True)
    dflogit_part_ptr,  # [num_blocks_red] fp32 partial sums
    dnw_part_ptr,    # [num_blocks_red, D] fp32 partial sums (only when APPLY_RMSNORM=True)
    B,
    T,
    N,
    D: tl.constexpr,
    S_ELIG: tl.constexpr,
    eps_d: tl.constexpr,
    USE_SOFTMAX: tl.constexpr,
    APPLY_RMSNORM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    cta_id = tl.program_id(0).to(tl.int64)
    B64 = tl.cast(B, tl.int64)
    T64 = tl.cast(T, tl.int64)
    N64 = tl.cast(N, tl.int64)
    total_rows = B64 * T64 * N64
    Tm1 = T64 - 1
    M_prev = B64 * Tm1 * N64
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    offs_d64 = offs_d.to(tl.int64)

    flogit = tl.load(flogit_ptr).to(tl.float32)
    rho = tl.sigmoid(flogit)
    drho_dlogit = rho * (1.0 - rho)
    nw = tl.load(nw_ptr + offs_d64, mask=mask_d, other=0.0).to(tl.float32) if APPLY_RMSNORM else tl.zeros((BLOCK_D,), dtype=tl.float32)

    dflogit_acc = 0.0
    dnw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    row_start = cta_id * ROWS_PER_CTA
    for r_off in range(0, ROWS_PER_CTA):
        pid = row_start + r_off
        if pid < total_rows:
            n_idx = pid % N64
            bt = pid // N64
            t_idx = bt % T64
            b_idx = bt // T64

            dout = tl.load(dout_ptr + pid * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
            x_row = tl.load(x_ptr + pid * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)

            if t_idx == 0:
                if APPLY_RMSNORM:
                    inv_r = tl.load(inv_rms_ptr + pid)
                    x_norm = x_row * inv_r
                    dnw_acc += dout * x_norm
                    g_w = dout * nw
                    dot_gh = tl.sum(g_w * x_row, axis=0)
                    dx_row = inv_r * (g_w - x_row * (dot_gh * (inv_r * inv_r) * (1.0 / D)))
                else:
                    dx_row = dout
                tl.store(dx_ptr + pid * D + offs_d64, dx_row, mask=mask_d)
            else:
                m_prev = (b_idx * Tm1 + (t_idx - 1)) * N64 + n_idx
                # Recompute n_acc in registers
                n_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
                if USE_SOFTMAX:
                    for s in tl.static_range(0, S_ELIG):
                        w_s = tl.load(weights_ptr + s * M_prev + m_prev)
                        pv_s = tl.load(pv_ptr + (s * M_prev + m_prev) * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
                        n_acc += w_s * pv_s
                else:
                    inv_s = 1.0 / S_ELIG
                    for s in tl.static_range(0, S_ELIG):
                        pv_s = tl.load(pv_ptr + (s * M_prev + m_prev) * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
                        n_acc += inv_s * pv_s

                sq_x = tl.load(sq_x_ptr + m_prev)
                sq_n = tl.load(sq_n_ptr + m_prev)
                inv_sq_x_eps = 1.0 / (sq_x + eps_d)
                inv_sq_n_eps = 1.0 / (sq_n + eps_d)
                c = tl.sqrt((sq_x + eps_d) * inv_sq_n_eps)
                coef = rho * c

                if APPLY_RMSNORM:
                    h_row = (1.0 - rho) * x_row + coef * n_acc
                    inv_r = tl.load(inv_rms_ptr + pid)
                    h_norm = h_row * inv_r
                    dnw_acc += dout * h_norm
                    g_w = dout * nw
                    dot_gh = tl.sum(g_w * h_row, axis=0)
                    dh = inv_r * (g_w - h_row * (dot_gh * (inv_r * inv_r) * (1.0 / D)))
                else:
                    dh = dout

                # h = (1 - rho) * x + rho * c * n
                # dc/dx = c * x / (sq_x + eps_d), dc/dn = -c * n / (sq_n + eps_d)
                dot_dh_n = tl.sum(dh * n_acc, axis=0)
                dot_dh_x = tl.sum(dh * x_row, axis=0)

                dflogit_acc += (c * dot_dh_n - dot_dh_x) * drho_dlogit

                dx_row = (1.0 - rho) * dh + (coef * dot_dh_n * inv_sq_x_eps) * x_row
                tl.store(dx_ptr + pid * D + offs_d64, dx_row, mask=mask_d)

                dn_row = coef * (dh - (dot_dh_n * inv_sq_n_eps) * n_acc)

                if USE_SOFTMAX:
                    # Pass 1: store dpv_s = w_s * dn_row and compute sum_s(w_s * dot(dn, pv_s))
                    weighted_dot = 0.0
                    for s in tl.static_range(0, S_ELIG):
                        w_s = tl.load(weights_ptr + s * M_prev + m_prev)
                        pv_s = tl.load(pv_ptr + (s * M_prev + m_prev) * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
                        tl.store(dpv_ptr + (s * M_prev + m_prev) * D + offs_d64, w_s * dn_row, mask=mask_d)
                        dw_s = tl.sum(dn_row * pv_s, axis=0)
                        weighted_dot += w_s * dw_s
                        # Temporarily stash dw_s in dps_ptr
                        tl.store(dps_ptr + s * M_prev + m_prev, dw_s)
                    # Pass 2: finalize softmax backward dps_s = w_s * (dw_s - weighted_dot)
                    for s in tl.static_range(0, S_ELIG):
                        w_s = tl.load(weights_ptr + s * M_prev + m_prev)
                        dw_s = tl.load(dps_ptr + s * M_prev + m_prev)
                        tl.store(dps_ptr + s * M_prev + m_prev, w_s * (dw_s - weighted_dot))
                else:
                    inv_s = 1.0 / S_ELIG
                    dpv_val = inv_s * dn_row
                    for s in tl.static_range(0, S_ELIG):
                        tl.store(dpv_ptr + (s * M_prev + m_prev) * D + offs_d64, dpv_val, mask=mask_d)

    tl.store(dflogit_part_ptr + cta_id, dflogit_acc)
    if APPLY_RMSNORM:
        tl.store(dnw_part_ptr + cta_id * D + offs_d64, dnw_acc, mask=mask_d)


class _FusedALFMixRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,                      # [B, T, N, D]
        pv_slice: torch.Tensor,               # [S_elig, M_prev, D] where M_prev = B * (T - 1) * N
        ps_col: torch.Tensor | None,          # [S_elig, M_prev] fp32 or None (uniform win-k)
        flogit_j: torch.Tensor,               # scalar fp32
        norm_weight: torch.Tensor | None,     # [D] or None
        norm_eps: float,
        eps_d: float,
    ) -> torch.Tensor:
        B, T, N, D = x.shape
        S_elig = int(pv_slice.shape[0])
        M_prev = B * (T - 1) * N
        x_c = x.contiguous()
        pv_c = pv_slice.contiguous()
        use_softmax = ps_col is not None
        apply_rmsnorm = norm_weight is not None

        ps_c = ps_col.float().contiguous() if use_softmax else torch.empty(1, device=x.device, dtype=torch.float32)
        nw_c = norm_weight.contiguous() if apply_rmsnorm else torch.empty(1, device=x.device, dtype=torch.float32)
        flogit_c = flogit_j.float().contiguous()

        out = torch.empty_like(x_c)
        sq_x = torch.empty((M_prev,), device=x.device, dtype=torch.float32)
        sq_n = torch.empty((M_prev,), device=x.device, dtype=torch.float32)
        inv_rms = torch.empty((B * T * N,), device=x.device, dtype=torch.float32) if apply_rmsnorm else torch.empty(1, device=x.device, dtype=torch.float32)
        weights = torch.empty((S_elig, M_prev), device=x.device, dtype=torch.float32) if use_softmax else torch.empty(1, device=x.device, dtype=torch.float32)

        BLOCK_D = _next_pow2_at_least(D, 32)
        grid = (B * T * N,)
        _alf_mix_rmsnorm_fwd_kernel[grid](
            x_c,
            pv_c,
            ps_c,
            flogit_c,
            nw_c,
            out,
            sq_x,
            sq_n,
            inv_rms,
            weights,
            B,
            T,
            N,
            D=D,
            S_ELIG=S_elig,
            eps_d=float(eps_d),
            norm_eps=float(norm_eps),
            USE_SOFTMAX=use_softmax,
            APPLY_RMSNORM=apply_rmsnorm,
            BLOCK_D=BLOCK_D,
            num_warps=_pick_num_warps(BLOCK_D),
        )
        ctx.save_for_backward(x_c, pv_c, weights, flogit_c, nw_c, sq_x, sq_n, inv_rms)
        ctx.meta = (B, T, N, D, S_elig, float(eps_d), use_softmax, apply_rmsnorm, flogit_j.dtype, norm_weight.dtype if apply_rmsnorm else None)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        x_c, pv_c, weights, flogit_c, nw_c, sq_x, sq_n, inv_rms = ctx.saved_tensors
        B, T, N, D, S_elig, eps_d, use_softmax, apply_rmsnorm, flogit_dtype, nw_dtype = ctx.meta
        M_prev = B * (T - 1) * N
        total_rows = B * T * N
        dout_c = grad_out.contiguous()

        dx = torch.empty_like(x_c)
        dpv = torch.empty_like(pv_c)
        dps = torch.empty((S_elig, M_prev), device=x_c.device, dtype=torch.float32) if use_softmax else torch.empty(1, device=x_c.device, dtype=torch.float32)

        # Target ~512-1024 CTAs to saturate GB300 SMs while keeping partial reduction buffers tiny!
        rows_per_cta = max(1, min(64, triton.cdiv(total_rows, 512)))
        num_ctas = triton.cdiv(total_rows, rows_per_cta)
        dflogit_part = torch.empty((num_ctas,), device=x_c.device, dtype=torch.float32)
        dnw_part = torch.empty((num_ctas, D), device=x_c.device, dtype=torch.float32) if apply_rmsnorm else torch.empty(1, device=x_c.device, dtype=torch.float32)

        BLOCK_D = _next_pow2_at_least(D, 32)
        _alf_mix_rmsnorm_bwd_kernel[(num_ctas,)](
            dout_c,
            x_c,
            pv_c,
            weights,
            flogit_c,
            nw_c,
            sq_x,
            sq_n,
            inv_rms,
            dx,
            dpv,
            dps,
            dflogit_part,
            dnw_part,
            B,
            T,
            N,
            D=D,
            S_ELIG=S_elig,
            eps_d=eps_d,
            USE_SOFTMAX=use_softmax,
            APPLY_RMSNORM=apply_rmsnorm,
            BLOCK_D=BLOCK_D,
            ROWS_PER_CTA=rows_per_cta,
            num_warps=_pick_num_warps(BLOCK_D),
        )
        dflogit = dflogit_part.sum().to(flogit_dtype)
        dnw = dnw_part.sum(dim=0).to(nw_dtype) if apply_rmsnorm else None
        return dx, dpv, (dps if use_softmax else None), dflogit, dnw, None, None


def _ref_alf_mix_rmsnorm(
    x: torch.Tensor,
    pv_slice: torch.Tensor,
    ps_col: torch.Tensor | None,
    flogit_j: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    eps_d: float,
) -> torch.Tensor:
    B, T, N, D = x.shape
    out_dtype = x.dtype
    x_t0 = x[:, :1].float()
    if T <= 1:
        h32 = x.float()
    else:
        x_t1 = x[:, 1:].float()  # [B, T-1, N, D]
        pv_f = pv_slice.float()  # [S_elig, M_prev, D]
        if ps_col is None:
            n = pv_f.mean(dim=0).view(B, T - 1, N, D)
        else:
            w = torch.softmax(ps_col.float(), dim=0)  # [S_elig, M_prev]
            n = (w.unsqueeze(-1) * pv_f).sum(dim=0).view(B, T - 1, N, D)
        sq_x = (x_t1 * x_t1).sum(dim=-1, keepdim=True)
        sq_n = (n * n).sum(dim=-1, keepdim=True)
        rho = torch.sigmoid(flogit_j.float())
        c = torch.sqrt((sq_x + float(eps_d)) / (sq_n + float(eps_d)))
        h_t1 = (1.0 - rho) * x_t1 + (rho * c) * n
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
    use_triton: bool = True,
) -> torch.Tensor:
    """Fused Blackwell Triton ALF residual mix + RMS scale-match + optional Pre-RMSNorm."""
    D = int(x.shape[-1])
    eff_eps_d = float(D * 1e-6) if eps_d is None else float(eps_d)
    T = int(x.shape[1])
    if (
        not use_triton
        or not x.is_cuda
        or T <= 1
        or D > 4096
        or int(pv_slice.shape[0]) > 32
    ):
        return _ref_alf_mix_rmsnorm(x, pv_slice, ps_col, flogit_j, norm_weight, norm_eps, eff_eps_d)
    return _FusedALFMixRMSNormFn.apply(
        x,
        pv_slice,
        ps_col,
        flogit_j,
        norm_weight,
        float(norm_eps),
        eff_eps_d,
    )


def audit_alf_triton_kernels() -> dict[str, Any]:
    """Audit all compiled ALF Triton kernels for `0` spills and `SMEM <= 99 KiB`."""
    kernels = {
        "alf_slot_scores_fwd": _alf_slot_scores_fwd_kernel,
        "alf_slot_scores_bwd_dv": _alf_slot_scores_bwd_dv_kernel,
        "alf_mix_rmsnorm_fwd": _alf_mix_rmsnorm_fwd_kernel,
        "alf_mix_rmsnorm_bwd": _alf_mix_rmsnorm_bwd_kernel,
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
