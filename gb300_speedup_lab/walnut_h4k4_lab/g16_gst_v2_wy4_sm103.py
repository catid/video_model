#!/usr/bin/env python3
"""Task G16-A1: cleanroom sm_103a `G_st-v2` exact M=4 unrolled WY recurrence (kernels + autograd op + block).

Recurrence (per batch b, head h; FP32 state `S [D, D]`, rows = key dim, cols = value dim). For frame t:

    S <- diag(alpha_t) S_{t-1}
    for m = 1..4 (in order):      S <- S - beta_m k_m (k_m^T S) + w_m k_m v_m^T          (k_m unit-L2)

Exact closed form (UT / WY transform of the 4 sequential rank-1 updates): with K = [k_1..k_4] (D x 4),
V = [v_1..v_4]^T (4 x D), L strictly lower (L_mj = k_m . k_j, j < m) and the lower-UNItriangular
T = I + diag(beta) L,

    R   = T^{-1} (diag(beta) K^T S - diag(w) V)          (4 x D, unrolled forward substitution)
    S_t = S - K R

The homogeneous map is prod_m (I - beta_m k_m k_m^T) diag(alpha): with beta in [0, 2], ||k|| = 1 and alpha in (0, 1]
every factor has spectral norm <= 1 (non-expansive), so ||S_t||_2 <= ||S_{t-1}||_2 + sum_m w_m ||v_m||_2 and, with
alpha < 1, S stays bounded over arbitrarily long videos. Readout: o_t = q_t S_t.

Every column block of S evolves independently given (K, beta, w, alpha) -> the kernels split the value dim across
CTAs (grid = (B*H, D / BV)); parameter gradients that sum over columns are written as per-column-block partials and
reduced deterministically (0 float atomics).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

M_SLOTS = 4

# =============================================================================
# 1. References (FP64-capable, pure torch)
# =============================================================================


def wy4_states_reference(k_slots: torch.Tensor, v_slots: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor,
                         w: torch.Tensor, S0: torch.Tensor | None = None, *, sequential: bool = False
                         ) -> torch.Tensor:
    """All per-frame states `S_all [B, T, H, D, D]` in the inputs' dtype (use float64 for the exact reference).

    `sequential=True` applies the 4 rank-1 updates one after another (definition); False uses the closed-form WY
    solve (what the kernels implement). Both are differentiable by autograd."""
    B, T, H, M, D = k_slots.shape
    dt = k_slots.dtype
    S = torch.zeros(B, H, D, D, dtype=dt, device=k_slots.device) if S0 is None else S0.to(dt)
    out = []
    for t in range(T):
        S = alpha[:, t].to(dt).unsqueeze(-1) * S                            # rows scaled
        K = k_slots[:, t].to(dt)                                            # [B, H, M, D]
        V = v_slots[:, t].to(dt)
        be = beta[:, t].to(dt)                                              # [B, H, M]
        ww = w[:, t].to(dt)
        if sequential:
            for m in range(M):
                km = K[:, :, m]                                             # [B, H, D]
                u = torch.einsum("bhd,bhde->bhe", km, S)
                S = S - be[:, :, m, None, None] * km.unsqueeze(-1) * u.unsqueeze(-2) \
                    + ww[:, :, m, None, None] * km.unsqueeze(-1) * V[:, :, m].unsqueeze(-2)
        else:
            U = torch.einsum("bhmd,bhde->bhme", K, S)                       # K^T S  [B, H, M, D]
            Y = be.unsqueeze(-1) * U - ww.unsqueeze(-1) * V
            Lm = torch.einsum("bhmd,bhjd->bhmj", K, K).tril(-1)
            Tm = torch.eye(M, dtype=dt, device=K.device) + be.unsqueeze(-1) * Lm
            R = torch.linalg.solve_triangular(Tm, Y, upper=False, unitriangular=True)
            S = S - torch.einsum("bhmd,bhme->bhde", K, R)
        out.append(S)
    return torch.stack(out, 1)


def gst_v2_wy4_reference(q, k_slots, v_slots, alpha, beta, w, S0=None, *, sequential: bool = False):
    """Reference `(o, S_T)` with the same contract as `gst_v2_wy4_recurrence` (dtype of the inputs)."""
    S_all = wy4_states_reference(k_slots, v_slots, alpha, beta, w, S0, sequential=sequential)
    return torch.matmul(q.to(S_all.dtype), S_all), S_all[:, -1]


def effective_rank(S: torch.Tensor) -> torch.Tensor:
    """`exp(H(p))`, p = normalised singular values, over the last two dims (FP64 SVD)."""
    sv = torch.linalg.svdvals(S.double())
    p = sv / sv.sum(-1, keepdim=True).clamp_min(1e-300)
    h = -(p * torch.log(p.clamp_min(1e-300))).sum(-1)
    return torch.exp(h)


# =============================================================================
# 1b. Shared slot / gate semantics (used by BOTH the hyena_attn_128m block and the GDN2 mixer port)
# =============================================================================

GATE_BIAS_ALPHA = 2.2      # alpha ~ 0.90 at init
GATE_BIAS_BETA = -0.85     # beta = 2 sigmoid(.) ~ 0.60 at init (v1's sb^2)
GATE_BIAS_W = 0.0          # w ~ 0.50 at init


def wy4_form_slots(k_tok: torch.Tensor, v_tok: torch.Tensor, sal_logits: torch.Tensor
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """Salience-weighted slot aggregation.

    k_tok / v_tok: [B, T, H, N, D] (k_tok unit-L2 + RoPE'd); sal_logits: [B, T, N, H, M] (any float dtype).
    pi_m = softmax_N(sal_logits[..., m]); k_m = normalize(sum_n pi_m,n k_n); v_m = sum_n pi_m,n v_n.
    Returns FP32 `k_slots, v_slots [B, T, H, M, D]` (k unit-L2)."""
    pi = torch.softmax(sal_logits.float(), dim=2).permute(0, 1, 3, 4, 2)          # [B, T, H, M, N]
    with torch.autocast(device_type=k_tok.device.type, enabled=False):
        ks = torch.matmul(pi, k_tok.float())                                     # [B, T, H, M, D]
        vs = torch.matmul(pi, v_tok.float())
    return F.normalize(ks, p=2.0, dim=-1, eps=1e-6), vs


def wy4_gates(raw: torch.Tensor, vis: torch.Tensor | None, D: int, M: int = M_SLOTS
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """raw: [..., H, D + 2M] gate logits; vis: broadcastable to [..., H, 1] in [0, 1] (or None).
    alpha = sigmoid(raw[:D]) in (0, 1); beta = vis * 2 sigmoid(raw[D:D+M]) in [0, 2]; w = vis * sigmoid(raw[D+M:])."""
    r = raw.float()
    alpha = torch.sigmoid(r[..., :D])
    beta = 2.0 * torch.sigmoid(r[..., D:D + M])
    w = torch.sigmoid(r[..., D + M:D + 2 * M])
    if vis is not None:
        beta = vis.float() * beta
        w = vis.float() * w
    return alpha, beta, w


def init_wy4_gate_bias_(bias: torch.Tensor, H: int, D: int, M: int = M_SLOTS) -> None:
    with torch.no_grad():
        b = bias.view(H, D + 2 * M)
        b[:, :D].fill_(GATE_BIAS_ALPHA)
        b[:, D:D + M].fill_(GATE_BIAS_BETA)
        b[:, D + M:].fill_(GATE_BIAS_W)


# =============================================================================
# 2. sm_103a Triton kernels (column-split WY recurrence; FP32; 0 atomics)
# =============================================================================

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _ld4(base, off, D: tl.constexpr):
        return (tl.load(base + off), tl.load(base + D + off), tl.load(base + 2 * D + off),
                tl.load(base + 3 * D + off))

    @triton.jit
    def _wy4_fwd_kernel(K, V, A, BE, W, S0, SALL, T, H, D: tl.constexpr, BV: tl.constexpr):
        """grid (B*H, D // BV). S0 may alias SALL when T == 1 (in-place streaming step): every CTA reads its own
        column block completely before writing it."""
        pid_bh = tl.program_id(0)
        pid_c = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        rows = tl.arange(0, D)
        cols = pid_c * BV + tl.arange(0, BV)
        blk = rows[:, None] * D + cols[None, :]
        S = tl.load(S0 + pid_bh * D * D + blk)
        for t in range(T):
            bth = (b * T + t) * H + h
            a = tl.load(A + bth * D + rows)
            k0, k1, k2, k3 = _ld4(K + bth * 4 * D, rows, D)
            v0, v1, v2, v3 = _ld4(V + bth * 4 * D, cols, D)
            b0 = tl.load(BE + bth * 4)
            b1 = tl.load(BE + bth * 4 + 1)
            b2 = tl.load(BE + bth * 4 + 2)
            b3 = tl.load(BE + bth * 4 + 3)
            w0 = tl.load(W + bth * 4)
            w1 = tl.load(W + bth * 4 + 1)
            w2 = tl.load(W + bth * 4 + 2)
            w3 = tl.load(W + bth * 4 + 3)
            S = a[:, None] * S
            u0 = tl.sum(k0[:, None] * S, axis=0)
            u1 = tl.sum(k1[:, None] * S, axis=0)
            u2 = tl.sum(k2[:, None] * S, axis=0)
            u3 = tl.sum(k3[:, None] * S, axis=0)
            l10 = tl.sum(k1 * k0, axis=0)
            l20 = tl.sum(k2 * k0, axis=0)
            l21 = tl.sum(k2 * k1, axis=0)
            l30 = tl.sum(k3 * k0, axis=0)
            l31 = tl.sum(k3 * k1, axis=0)
            l32 = tl.sum(k3 * k2, axis=0)
            r0 = b0 * u0 - w0 * v0
            r1 = b1 * u1 - w1 * v1 - (b1 * l10) * r0
            r2 = b2 * u2 - w2 * v2 - b2 * (l20 * r0 + l21 * r1)
            r3 = b3 * u3 - w3 * v3 - b3 * (l30 * r0 + l31 * r1 + l32 * r2)
            S = S - k0[:, None] * r0[None, :] - k1[:, None] * r1[None, :] - k2[:, None] * r2[None, :] \
                - k3[:, None] * r3[None, :]
            tl.store(SALL + bth * D * D + blk, S)

    @triton.jit
    def _wy4_bwd_kernel(K, V, A, BE, W, S0, SALL, DSALL, DS0, DKP, DV, DAP, DBP, DWP, T, H, BTH,
                        D: tl.constexpr, BV: tl.constexpr):
        """Reverse recurrence (column-local) + per-column-block partial parameter grads:
        DKP [NCB, BTH, 4, D], DAP [NCB, BTH, D], DBP / DWP [NCB, BTH, 4]; DV [BTH, 4, D] (exact column slices)."""
        pid_bh = tl.program_id(0)
        pid_c = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        rows = tl.arange(0, D)
        cols = pid_c * BV + tl.arange(0, BV)
        blk = rows[:, None] * D + cols[None, :]
        G = tl.zeros((D, BV), dtype=tl.float32)
        for i in range(T):
            t = T - 1 - i
            bth = (b * T + t) * H + h
            G = G + tl.load(DSALL + bth * D * D + blk)
            prev = tl.where(t > 0, SALL + (bth - H) * D * D, S0 + pid_bh * D * D)
            Sp = tl.load(prev + blk)
            a = tl.load(A + bth * D + rows)
            k0, k1, k2, k3 = _ld4(K + bth * 4 * D, rows, D)
            v0, v1, v2, v3 = _ld4(V + bth * 4 * D, cols, D)
            b0 = tl.load(BE + bth * 4)
            b1 = tl.load(BE + bth * 4 + 1)
            b2 = tl.load(BE + bth * 4 + 2)
            b3 = tl.load(BE + bth * 4 + 3)
            w0 = tl.load(W + bth * 4)
            w1 = tl.load(W + bth * 4 + 1)
            w2 = tl.load(W + bth * 4 + 2)
            w3 = tl.load(W + bth * 4 + 3)
            St = a[:, None] * Sp
            u0 = tl.sum(k0[:, None] * St, axis=0)
            u1 = tl.sum(k1[:, None] * St, axis=0)
            u2 = tl.sum(k2[:, None] * St, axis=0)
            u3 = tl.sum(k3[:, None] * St, axis=0)
            l10 = tl.sum(k1 * k0, axis=0)
            l20 = tl.sum(k2 * k0, axis=0)
            l21 = tl.sum(k2 * k1, axis=0)
            l30 = tl.sum(k3 * k0, axis=0)
            l31 = tl.sum(k3 * k1, axis=0)
            l32 = tl.sum(k3 * k2, axis=0)
            r0 = b0 * u0 - w0 * v0
            r1 = b1 * u1 - w1 * v1 - (b1 * l10) * r0
            r2 = b2 * u2 - w2 * v2 - b2 * (l20 * r0 + l21 * r1)
            r3 = b3 * u3 - w3 * v3 - b3 * (l30 * r0 + l31 * r1 + l32 * r2)
            # S_t = St - K R  ->  dSt += G ; dK += -G R^T ; dR = -K^T G
            dr0 = -tl.sum(k0[:, None] * G, axis=0)
            dr1 = -tl.sum(k1[:, None] * G, axis=0)
            dr2 = -tl.sum(k2[:, None] * G, axis=0)
            dr3 = -tl.sum(k3[:, None] * G, axis=0)
            # R = T^{-1} Y  ->  dY = T^{-T} dR (back substitution, T^T upper unitriangular)
            dy3 = dr3
            dy2 = dr2 - (b3 * l32) * dy3
            dy1 = dr1 - (b2 * l21) * dy2 - (b3 * l31) * dy3
            dy0 = dr0 - (b1 * l10) * dy1 - (b2 * l20) * dy2 - (b3 * l30) * dy3
            # dT = -dY R^T (strictly-lower entries), T_mj = beta_m L_mj
            dt10 = -tl.sum(dy1 * r0, axis=0)
            dt20 = -tl.sum(dy2 * r0, axis=0)
            dt21 = -tl.sum(dy2 * r1, axis=0)
            dt30 = -tl.sum(dy3 * r0, axis=0)
            dt31 = -tl.sum(dy3 * r1, axis=0)
            dt32 = -tl.sum(dy3 * r2, axis=0)
            dl10 = dt10 * b1
            dl20 = dt20 * b2
            dl21 = dt21 * b2
            dl30 = dt30 * b3
            dl31 = dt31 * b3
            dl32 = dt32 * b3
            # Y_m = beta_m U_m - w_m V_m
            db0 = tl.sum(dy0 * u0, axis=0)
            db1 = tl.sum(dy1 * u1, axis=0) + dt10 * l10
            db2 = tl.sum(dy2 * u2, axis=0) + dt20 * l20 + dt21 * l21
            db3 = tl.sum(dy3 * u3, axis=0) + dt30 * l30 + dt31 * l31 + dt32 * l32
            dw0 = -tl.sum(dy0 * v0, axis=0)
            dw1 = -tl.sum(dy1 * v1, axis=0)
            dw2 = -tl.sum(dy2 * v2, axis=0)
            dw3 = -tl.sum(dy3 * v3, axis=0)
            du0 = b0 * dy0
            du1 = b1 * dy1
            du2 = b2 * dy2
            du3 = b3 * dy3
            dvb = DV + bth * 4 * D
            tl.store(dvb + cols, -w0 * dy0)
            tl.store(dvb + D + cols, -w1 * dy1)
            tl.store(dvb + 2 * D + cols, -w2 * dy2)
            tl.store(dvb + 3 * D + cols, -w3 * dy3)
            # dK: -G R^T + St dU^T + L-terms
            dk0 = -tl.sum(G * r0[None, :], axis=1) + tl.sum(St * du0[None, :], axis=1) \
                + dl10 * k1 + dl20 * k2 + dl30 * k3
            dk1 = -tl.sum(G * r1[None, :], axis=1) + tl.sum(St * du1[None, :], axis=1) \
                + dl10 * k0 + dl21 * k2 + dl31 * k3
            dk2 = -tl.sum(G * r2[None, :], axis=1) + tl.sum(St * du2[None, :], axis=1) \
                + dl20 * k0 + dl21 * k1 + dl32 * k3
            dk3 = -tl.sum(G * r3[None, :], axis=1) + tl.sum(St * du3[None, :], axis=1) \
                + dl30 * k0 + dl31 * k1 + dl32 * k2
            pb = pid_c * BTH + bth
            dkb = DKP + pb * 4 * D
            tl.store(dkb + rows, dk0)
            tl.store(dkb + D + rows, dk1)
            tl.store(dkb + 2 * D + rows, dk2)
            tl.store(dkb + 3 * D + rows, dk3)
            tl.store(DBP + pb * 4, db0)
            tl.store(DBP + pb * 4 + 1, db1)
            tl.store(DBP + pb * 4 + 2, db2)
            tl.store(DBP + pb * 4 + 3, db3)
            tl.store(DWP + pb * 4, dw0)
            tl.store(DWP + pb * 4 + 1, dw1)
            tl.store(DWP + pb * 4 + 2, dw2)
            tl.store(DWP + pb * 4 + 3, dw3)
            # dSt = G + K dU ; St = diag(a) Sp
            dSt = G + k0[:, None] * du0[None, :] + k1[:, None] * du1[None, :] + k2[:, None] * du2[None, :] \
                + k3[:, None] * du3[None, :]
            tl.store(DAP + pb * D + rows, tl.sum(dSt * Sp, axis=1))
            G = a[:, None] * dSt
        tl.store(DS0 + pid_bh * D * D + blk, G)


def _cfg(D: int) -> tuple[int, int, int]:
    """(BV, fwd warps, bwd warps) per head dim (ptxas-audited: 0/0/0 B spills)."""
    if D == 64:
        return 16, 4, 4
    if D == 128:
        return 16, 4, 8
    raise ValueError(f"gst_v2_wy4 kernels support D in (64, 128), got {D}")


def kernels_supported(t: torch.Tensor, D: int) -> bool:
    return _HAS_TRITON and t.is_cuda and D in (64, 128)


def _launch_fwd(k, v, alpha, beta, w, S0, S_all) -> None:
    B, T, H, _M, D = k.shape
    BV, nw, _ = _cfg(D)
    _wy4_fwd_kernel[(B * H, D // BV)](k, v, alpha, beta, w, S0, S_all, T, H, D=D, BV=BV, num_warps=nw)


@torch.library.custom_op("g16wy4::states_fwd", mutates_args=())
def _states_fwd_op(k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor, w: torch.Tensor,
                   S0: torch.Tensor) -> torch.Tensor:
    B, T, H, _M, D = k.shape
    S_all = torch.empty((B, T, H, D, D), device=k.device, dtype=torch.float32)
    _launch_fwd(k, v, alpha, beta, w, S0, S_all)
    return S_all


@_states_fwd_op.register_fake
def _(k, v, alpha, beta, w, S0):
    B, T, H, _M, D = k.shape
    return k.new_empty((B, T, H, D, D), dtype=torch.float32)


@torch.library.custom_op("g16wy4::states_bwd", mutates_args=())
def _states_bwd_op(dS_all: torch.Tensor, S_all: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor,
                   beta: torch.Tensor, w: torch.Tensor, S0: torch.Tensor
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, M, D = k.shape
    BV, _, nw = _cfg(D)
    ncb = D // BV
    bth = B * T * H
    dev = k.device
    dkp = torch.empty((ncb, B, T, H, M, D), device=dev, dtype=torch.float32)
    dap = torch.empty((ncb, B, T, H, D), device=dev, dtype=torch.float32)
    dbp = torch.empty((ncb, B, T, H, M), device=dev, dtype=torch.float32)
    dwp = torch.empty((ncb, B, T, H, M), device=dev, dtype=torch.float32)
    dv = torch.empty((B, T, H, M, D), device=dev, dtype=torch.float32)
    dS0 = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
    _wy4_bwd_kernel[(B * H, ncb)](k, v, alpha, beta, w, S0, S_all, dS_all, dS0, dkp, dv, dap, dbp, dwp, T, H, bth,
                                  D=D, BV=BV, num_warps=nw)
    # deterministic fixed-order reduction of the column-block partials (no float atomics anywhere)
    return dkp.sum(0), dv, dap.sum(0), dbp.sum(0), dwp.sum(0), dS0


@_states_bwd_op.register_fake
def _(dS_all, S_all, k, v, alpha, beta, w, S0):
    return (torch.empty_like(k), torch.empty_like(v), torch.empty_like(alpha), torch.empty_like(beta),
            torch.empty_like(w), torch.empty_like(S0))


def _states_setup(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    ctx.save_for_backward(*inputs, output)


def _states_backward(ctx: Any, dS_all: torch.Tensor):
    k, v, alpha, beta, w, S0, S_all = ctx.saved_tensors
    if dS_all is None:
        dS_all = torch.zeros_like(S_all)
    return _states_bwd_op(dS_all.float().contiguous(), S_all, k, v, alpha, beta, w, S0)


_states_fwd_op.register_autograd(_states_backward, setup_context=_states_setup)


# =============================================================================
# 3. Public API
# =============================================================================


def _check(q, k_slots, v_slots, alpha, beta, w):
    B, T, H, M, D = k_slots.shape
    if M != M_SLOTS:
        raise ValueError(f"k_slots must have {M_SLOTS} slots, got {M}")
    if v_slots.shape != k_slots.shape or alpha.shape != (B, T, H, D) or beta.shape != (B, T, H, M) \
            or w.shape != (B, T, H, M) or q.shape[:3] != (B, T, H) or q.shape[-1] != D:
        raise ValueError("gst_v2_wy4: shape mismatch "
                         f"q{tuple(q.shape)} k{tuple(k_slots.shape)} v{tuple(v_slots.shape)} a{tuple(alpha.shape)} "
                         f"b{tuple(beta.shape)} w{tuple(w.shape)}")
    return B, T, H, D


def readout(q: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """`o = q @ S` in q's dtype (S cast like the v1 block does); identical in clip and step paths."""
    return torch.matmul(q, S.to(q.dtype))


def gst_v2_wy4_recurrence(q, k_slots, v_slots, alpha, beta, w, S0=None):
    """`(o [B,T,H,N,D] in q.dtype, S_T [B,H,D,D] FP32)`; see module docstring. Differentiable in every input."""
    B, T, H, D = _check(q, k_slots, v_slots, alpha, beta, w)
    f32 = lambda x: x.float().contiguous()
    S0f = torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32) if S0 is None else f32(S0)
    S_all = wy4_states(f32(k_slots), f32(v_slots), f32(alpha), f32(beta), f32(w), S0f)
    return readout(q, S_all), S_all[:, -1]


def wy4_states(k, v, alpha, beta, w, S0):
    """FP32 `S_all [B,T,H,D,D]`: sm_103a kernel op on CUDA (D in {64, 128}), torch WY reference otherwise."""
    if kernels_supported(k, int(k.shape[-1])):
        return _states_fwd_op(k, v, alpha, beta, w, S0)
    with torch.autocast(device_type=k.device.type, enabled=False):
        return wy4_states_reference(k, v, alpha, beta, w, S0)


_STEP_SCRATCH: dict[tuple, torch.Tensor] = {}


@torch.no_grad()
def gst_v2_wy4_step_1frame(q, k_slots, v_slots, alpha, beta, w, S, out=None):
    """Single-frame streaming step: q [B,H,N,D], k/v [B,H,4,D], alpha [B,H,D], beta/w [B,H,4]; S [B,H,D,D] FP32
    contiguous, updated IN PLACE; returns o [B,H,N,D] (written into `out` when given). With `out` given and FP32
    gates / slots the CUDA path allocates nothing after the first call (CUDA-graph safe)."""
    B, H, D = S.shape[0], S.shape[1], S.shape[-1]
    if S.dtype != torch.float32 or not S.is_contiguous():
        raise ValueError("gst_v2_wy4_step_1frame: S must be contiguous FP32 (updated in place)")
    f32 = lambda x: x if (x.dtype == torch.float32 and x.is_contiguous()) else x.float().contiguous()
    if kernels_supported(S, D):
        BV, nw, _ = _cfg(D)
        _wy4_fwd_kernel[(B * H, D // BV)](f32(k_slots), f32(v_slots), f32(alpha), f32(beta), f32(w), S, S, 1, H,
                                         D=D, BV=BV, num_warps=nw)
    else:
        S.copy_(wy4_states_reference(k_slots.float()[:, None], v_slots.float()[:, None], alpha.float()[:, None],
                                     beta.float()[:, None], w.float()[:, None], S)[:, 0])
    if q.dtype == torch.float32:
        Sq = S
    else:
        key = (S.shape, q.dtype, S.device)
        Sq = _STEP_SCRATCH.get(key)
        if Sq is None:
            Sq = _STEP_SCRATCH[key] = torch.empty(S.shape, dtype=q.dtype, device=S.device)
        Sq.copy_(S)
    if out is not None:
        return torch.matmul(q, Sq, out=out)
    return torch.matmul(q, Sq)


# =============================================================================
# 4. G_st-v2 WY4 block: mixin (works on the real hyena_attn_128m v1 class via in-place class swap) + a
#    dependency-free cleanroom block with the identical interface
# =============================================================================


class WY4State:
    """`O(1)` infinite-horizon state (FP32 `S [B, H, D, D]`), interface-compatible with v1's `CausalGDN2State`."""

    def __init__(self, S: torch.Tensor) -> None:
        self.S = S


def _st_dtype(x: torch.Tensor) -> torch.dtype:
    dev = "cuda" if x.is_cuda else "cpu"
    return torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else x.dtype


class _WY4Mixin:
    """M=4 WY4 recurrence on top of a v1-style `G_st` block (needs: dim, num_heads, head_dim, gate_rank, norm1, wq,
    wk, wv, wo, gate_down, vis_proj, head_norm, d_skip, ls1, ls2, _apply_2d_rope, _mlp_per_frame, _mlp_regs,
    _drop_path). `_wy4_setup` replaces v1's `gate_up` (3*dim) / `salience_proj` (H) with `wy4_gate_up`
    (H*(D+2M), alpha rows copied from v1's retention rows) / `slot_salience` (H*M, slot 0 = v1 salience)."""

    n_slots = M_SLOTS
    _wy4_v1_class: Any = None

    def _wy4_setup(self, gen: torch.Generator | None = None) -> None:
        H, D, dim, R, M = self.num_heads, self.head_dim, self.dim, self.gate_rank, M_SLOTS
        old_up, old_sal = self.gate_up, self.salience_proj
        dev, dt = old_up.weight.device, old_up.weight.dtype
        up = nn.Linear(R, H * (D + 2 * M), bias=True, device=dev, dtype=dt)
        sal = nn.Linear(dim, H * M, bias=False, device=dev, dtype=old_sal.weight.dtype)
        with torch.no_grad():
            up.weight.zero_()
            init_wy4_gate_bias_(up.bias, H, D, M)
            up.weight.view(H, D + 2 * M, R)[:, :D].copy_(old_up.weight.view(H, 3, D, R)[:, 0])
            up.bias.view(H, D + 2 * M)[:, :D].copy_(old_up.bias.view(H, 3, D)[:, 0])
            noise = torch.randn((H, M, dim), generator=gen, dtype=torch.float32) * (2.0 / math.sqrt(dim))
            noise[:, 0].zero_()
            sal.weight.view(H, M, dim).copy_(old_sal.weight.view(H, 1, dim).float().cpu() + noise)
        up.weight._no_muon = True  # type: ignore[attr-defined]
        up.bias._no_weight_decay = True  # type: ignore[attr-defined]
        sal.weight._no_muon = True  # type: ignore[attr-defined]
        self.__dict__["_wy4_stash"] = (old_up, old_sal)
        del self.gate_up
        del self.salience_proj
        self.wy4_gate_up = up
        self.slot_salience = sal

    def _wy4_gates_slots(self, x_norm, x_pool, k, v, vis_override=None):
        """x_norm [B, T, N, C]; x_pool [B, T, C]; k / v [B, T, H, N, D] -> (alpha, beta, w, k_slots, v_slots)."""
        b, t, n, _c = x_norm.shape
        nh, hd = self.num_heads, self.head_dim
        raw = self.wy4_gate_up(F.silu(self.gate_down(x_pool))).reshape(b, t, nh, hd + 2 * M_SLOTS)
        vis = torch.sigmoid(self.vis_proj(x_pool).float()).reshape(b, t, 1, 1) if vis_override is None else vis_override
        alpha, beta, w = wy4_gates(raw, vis, hd)
        sal = self.slot_salience(x_norm).reshape(b, t, n, nh, M_SLOTS)
        k_slots, v_slots = wy4_form_slots(k, v, sal)
        return alpha, beta, w, k_slots, v_slots

    def _wy4_qkv(self, x_norm, h, w, dt):
        b, t, n, _c = x_norm.shape
        nh, hd = self.num_heads, self.head_dim
        q_raw = self.wq(x_norm).reshape(b, t, n, nh, hd)
        k_raw = self.wk(x_norm).reshape(b, t, n, nh, hd)
        v_raw = self.wv(x_norm).reshape(b, t, n, nh, hd)
        dt = v_raw.dtype if dt is None else dt
        q = F.normalize(F.silu(q_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=dt)
        k = F.normalize(F.silu(k_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=dt)
        q = self._apply_2d_rope(q, h, w).permute(0, 1, 3, 2, 4).contiguous()     # [B, T, H, N, D]
        k = self._apply_2d_rope(k, h, w).permute(0, 1, 3, 2, 4).contiguous()
        v = v_raw.to(dtype=dt).permute(0, 1, 3, 2, 4).contiguous()
        return q, k, v

    def _wy4_reg_q(self, regs, dt):
        b, t, r_cnt, _c = regs.shape
        nh, hd = self.num_heads, self.head_dim
        r_norm = self.norm1(regs).contiguous()
        rq_raw = self.wq(r_norm).reshape(b, t, r_cnt, nh, hd)
        rv_raw = self.wv(r_norm).reshape(b, t, r_cnt, nh, hd)
        dt = rv_raw.dtype if dt is None else dt
        rq = F.normalize(F.silu(rq_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=dt).permute(0, 1, 3, 2, 4)
        rv = rv_raw.to(dtype=dt).permute(0, 1, 3, 2, 4).contiguous()
        return rq.contiguous(), rv

    def _wy4_epilogue(self, x, o_mem, v, regs, ro_mem, rv, return_delta):
        b, t, h, w, c = x.shape
        nh = self.num_heads
        orig_dtype = x.dtype
        skip_s = self.d_skip.to(dtype=o_mem.dtype).view(1, 1, nh, 1, 1)
        o_sp = self.head_norm(o_mem + skip_s * v)
        o_flat = o_sp.permute(0, 1, 3, 2, 4).reshape(b, t, h, w, c).contiguous()
        d_g = self._drop_path(self.wo(o_flat).to(dtype=orig_dtype) * self.ls1)
        x = x + d_g
        m_out = self._mlp_per_frame(x.reshape(b * t, h, w, c)).reshape(b, t, h, w, c).to(dtype=orig_dtype)
        d_m = self._drop_path(m_out * self.ls2)
        out_x = (d_g + d_m) if return_delta else (x + d_m)
        if regs is not None:
            r_cnt = regs.shape[2]
            r_dt = regs.dtype
            ro_sp = self.head_norm(ro_mem + skip_s.to(dtype=ro_mem.dtype) * rv)
            ro_flat = ro_sp.permute(0, 1, 3, 2, 4).reshape(b, t, r_cnt, c).contiguous()
            regs = regs + self._drop_path(self.wo(ro_flat).to(dtype=r_dt) * self.ls1)
            rm = self._mlp_regs(regs.reshape(b * t, r_cnt, c)).reshape(b, t, r_cnt, c).to(dtype=r_dt)
            regs = regs + self._drop_path(rm * self.ls2)
        return out_x, regs

    def _wy4_core(self, x, regs, S0, dt):
        b, t, h, w, c = x.shape
        n = h * w
        x_norm = self.norm1(x).reshape(b, t, n, c).contiguous()
        q, k, v = self._wy4_qkv(x_norm, h, w, dt)
        x_pool = x_norm.float().mean(dim=2).to(dtype=x_norm.dtype).contiguous()
        alpha, beta, wg, ks, vs = self._wy4_gates_slots(x_norm, x_pool, k, v)
        rq = rv = None
        q_all = q
        if regs is not None:
            rq, rv = self._wy4_reg_q(regs, q.dtype)
            q_all = torch.cat([q, rq], dim=3)
        return q_all, (alpha, beta, wg, ks, vs), v, rv, n

    def forward_clip(self, x: torch.Tensor, regs: torch.Tensor | None = None, return_delta: bool = False):
        """Strictly causal clip forward `x [B, T, H, W, C]` (+ optional `regs [B, T, R, C]`)."""
        q_all, (alpha, beta, wg, ks, vs), v, rv, n = self._wy4_core(x, regs, None, None)
        o_all, _S_T = gst_v2_wy4_recurrence(q_all, ks, vs, alpha, beta, wg, None)
        return self._wy4_epilogue(x, o_all[..., :n, :], v, regs, o_all[..., n:, :] if regs is not None else None,
                                  rv, return_delta)

    def forward_step(self, x_frame: torch.Tensor, state: Any, regs_frame: torch.Tensor | None = None,
                     return_delta: bool = False):
        """Causal single-frame step `[B, H, W, C]` (+ `regs_frame [B, R, C]`) with the `O(1)` FP32 state."""
        dt = _st_dtype(x_frame)
        x = x_frame.unsqueeze(1)
        regs = regs_frame.unsqueeze(1) if regs_frame is not None else None
        q_all, (alpha, beta, wg, ks, vs), v, rv, n = self._wy4_core(x, regs, None, dt)
        S_prev = state.S.float().contiguous()
        if torch.is_grad_enabled() and any(p.requires_grad for p in (alpha, beta, wg, ks, vs, q_all, S_prev)):
            o_all, S_new = gst_v2_wy4_recurrence(q_all, ks, vs, alpha, beta, wg, S_prev)
        else:
            S_new = S_prev.clone()
            o_all = gst_v2_wy4_step_1frame(q_all[:, 0], ks[:, 0], vs[:, 0], alpha[:, 0], beta[:, 0], wg[:, 0],
                                           S_new)[:, None]
        out_x, regs_o = self._wy4_epilogue(x, o_all[..., :n, :], v, regs,
                                           o_all[..., n:, :] if regs is not None else None, rv, return_delta)
        return out_x[:, 0], (regs_o[:, 0] if regs_o is not None else None), type(state)(S=S_new)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class _GRN(nn.Module):
    """Global response norm over every axis except batch (0) and channels (-1)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dims = tuple(range(1, x.ndim - 1))
        gx = torch.linalg.vector_norm(x.float(), ord=2, dim=dims, keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        return (self.gamma * (x * nx.to(x.dtype)) + self.beta + x).to(x.dtype)


def _rotate_half_2axis(x: torch.Tensor, d_y: int, d_x: int) -> torch.Tensor:
    xy, xx = x[..., :d_y], x[..., d_y:]
    hy, hx = d_y // 2, d_x // 2
    return torch.cat([-xy[..., hy:], xy[..., :hy], -xx[..., hx:], xx[..., :hx]], dim=-1)


def _rope_2d_angles(h: int, w: int, d_y: int, d_x: int, base: float, device) -> torch.Tensor:
    def axis(pos, d):
        inv = base ** (-torch.arange(0, d // 2, device=device, dtype=torch.float32) / max(1, d // 2))
        a = pos[:, None] * inv[None, :]
        return torch.cat([a, a], dim=-1)
    ay = axis(torch.arange(h, device=device, dtype=torch.float32), d_y)
    ax = axis(torch.arange(w, device=device, dtype=torch.float32), d_x)
    return torch.cat([ay[:, None, :].expand(h, w, d_y), ax[None, :, :].expand(h, w, d_x)], -1).reshape(h * w, -1)


class _GStV1Like(nn.Module):
    """Dependency-free v1-shaped `G_st` module skeleton (v1 parameter names / shapes / init and helpers; no
    recurrence of its own). `GStV2WY4Block` = WY4 mixin on top of it."""

    def __init__(self, dim: int, num_heads: int, ref_hw: tuple[int, int] = (24, 40), gate_rank: int = 8,
                 rope_base: float = 10000.0, mlp_ratio: float = 4.0, layer_scale_init: float = 1e-4,
                 drop_path: float = 0.0, use_swiglu: bool = False, rope_orthogonal: bool = False) -> None:
        super().__init__()
        del rope_orthogonal
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim, self.num_heads = int(dim), int(num_heads)
        self.head_dim = self.dim // self.num_heads
        if self.head_dim % 4 or self.head_dim < 8:
            raise ValueError(f"head_dim must be divisible by 4 and >= 8, got {self.head_dim}")
        self.d_y = (self.head_dim // 2 // 2) * 2
        self.d_x = self.head_dim - self.d_y
        self.ref_hw = (int(ref_hw[0]), int(ref_hw[1]))
        self.gate_rank = max(4, min(int(gate_rank), self.dim))
        self.rope_base = float(rope_base)
        self.drop_path_prob = float(drop_path)
        self.use_swiglu = bool(use_swiglu)
        ang = _rope_2d_angles(self.ref_hw[0], self.ref_hw[1], self.d_y, self.d_x, self.rope_base, "cpu")
        self.register_buffer("_ref_cos", ang.cos(), persistent=False)
        self.register_buffer("_ref_sin", ang.sin(), persistent=False)
        self.norm1 = _RMSNorm(self.dim)
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(self.dim, self.dim, bias=False) for _ in range(4))
        for lin in (self.wq, self.wk, self.wv, self.wo):
            nn.init.trunc_normal_(lin.weight, std=0.02)
        self.gate_down = nn.Linear(self.dim, self.gate_rank, bias=False)
        nn.init.normal_(self.gate_down.weight, std=0.02)
        self.gate_down.weight._no_muon = True  # type: ignore[attr-defined]
        # v1-shaped modules, converted by `_wy4_setup` exactly like a patched v1 block
        self.gate_up = nn.Linear(self.gate_rank, 3 * self.dim, bias=True)
        nn.init.zeros_(self.gate_up.weight)
        with torch.no_grad():
            bv = self.gate_up.bias.view(self.num_heads, 3, self.head_dim)
            bv[:, 0].fill_(GATE_BIAS_ALPHA)
            bv[:, 1].fill_(GATE_BIAS_BETA)
            bv[:, 2].fill_(GATE_BIAS_W)
        self.salience_proj = nn.Linear(self.dim, self.num_heads, bias=False)
        nn.init.zeros_(self.salience_proj.weight)
        self.vis_proj = nn.Linear(self.dim, 1, bias=True)
        nn.init.zeros_(self.vis_proj.weight)
        nn.init.constant_(self.vis_proj.bias, 2.2)
        self.vis_proj.weight._no_muon = True  # type: ignore[attr-defined]
        self.head_norm = _RMSNorm(self.head_dim)
        self.d_skip = nn.Parameter(torch.full((self.num_heads,), 0.5))
        self.ls1 = nn.Parameter(torch.full((self.dim,), layer_scale_init))
        self.norm2 = _RMSNorm(self.dim)
        hidden = int(round(self.dim * mlp_ratio))
        self.fc1 = nn.Linear(self.dim, (2 if self.use_swiglu else 1) * hidden, bias=False)
        self.grn = _GRN(hidden)
        self.fc2 = nn.Linear(hidden, self.dim, bias=False)
        self.ls2 = nn.Parameter(torch.full((self.dim,), layer_scale_init))
        nn.init.trunc_normal_(self.fc1.weight, std=0.02)
        nn.init.trunc_normal_(self.fc2.weight, std=0.02)

    def _drop_path(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_path_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_path_prob
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * (mask / keep)

    def _apply_2d_rope(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        if (h, w) == self.ref_hw:
            cos, sin = self._ref_cos.to(x.dtype), self._ref_sin.to(x.dtype)
        else:
            ang = _rope_2d_angles(h, w, self.d_y, self.d_x, self.rope_base, x.device)
            cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        cos = cos.view(1, h * w, 1, self.head_dim)
        sin = sin.view(1, h * w, 1, self.head_dim)
        if x.ndim == 5:
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        return x * cos + _rotate_half_2axis(x, self.d_y, self.d_x) * sin

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        xi = self.norm2(x).contiguous()
        if self.use_swiglu:
            g, v = self.fc1(xi).chunk(2, dim=-1)
            return self.fc2(self.grn(F.silu(g) * v))
        return self.fc2(self.grn(F.gelu(self.fc1(xi))))

    def _mlp_per_frame(self, x: torch.Tensor) -> torch.Tensor:
        return self._mlp(x)

    def _mlp_regs(self, r: torch.Tensor) -> torch.Tensor:
        return self._mlp(r)

    def init_state(self, batch_size: int, h: int, w: int, device, dtype=None) -> WY4State:
        del h, w, dtype
        return WY4State(torch.zeros((batch_size, self.num_heads, self.head_dim, self.head_dim), device=device,
                                    dtype=torch.float32))


class GStV2WY4Block(_WY4Mixin, _GStV1Like):
    """Dependency-free cleanroom `G_st-v2` block (M=4 exact WY recurrence) with v1's constructor and interface
    (`init_state`, `forward_clip(x, regs=None, return_delta=False)`, `forward_step(x_frame, state, regs_frame=None,
    return_delta=False)`); FP32 state; per-frame MLP + GRN epilogue like v1."""

    def __init__(self, dim: int, num_heads: int, ref_hw: tuple[int, int] = (24, 40), gate_rank: int = 8,
                 rope_base: float = 10000.0, mlp_ratio: float = 4.0, layer_scale_init: float = 1e-4,
                 drop_path: float = 0.0, use_swiglu: bool = False, rope_orthogonal: bool = False,
                 n_slots: int = M_SLOTS, seed: int = 0) -> None:
        if n_slots != M_SLOTS:
            raise ValueError(f"GStV2WY4Block supports exactly n_slots={M_SLOTS}")
        super().__init__(dim, num_heads, ref_hw, gate_rank, rope_base, mlp_ratio, layer_scale_init, drop_path,
                         use_swiglu, rope_orthogonal)
        self._wy4_setup(torch.Generator().manual_seed(int(seed)))


# =============================================================================
# 5. Patcher: hyena_attn_128m v1 blocks (duck-typed class swap) + Walnut GDN2 mixers (g16_gst_v2_wy4_gdn2)
# =============================================================================

_V1_NAME = "CausalSTGatedDeltaNetBlock"
_SWAP_CLASSES: dict[type, type] = {}


def _wy4_class_for(cls: type) -> type:
    if cls not in _SWAP_CLASSES:
        _SWAP_CLASSES[cls] = type(f"GStV2WY4_{cls.__name__}", (_WY4Mixin, cls), {"_wy4_v1_class": cls})
    return _SWAP_CLASSES[cls]


def patch_student_128m_with_gst_v2_wy4(model: nn.Module, *, n_slots: int = M_SLOTS, seed: int = 0,
                                       gdn2: bool = True) -> dict[str, Any]:
    """In place: every hyena_attn_128m `CausalSTGatedDeltaNetBlock` (detected by class name; class-swapped to a
    WY4 subclass so `isinstance` dispatch is unchanged) and every Walnut `FrameChunkGatedDeltaNet2` (via
    `g16_gst_v2_wy4_gdn2.convert_gdn2_to_wy4_`) becomes M=4 WY4. Kept parameters are the SAME objects."""
    if n_slots != M_SLOTS:
        raise ValueError(f"only n_slots={M_SLOTS} is supported")
    rep: dict[str, Any] = {"v1_blocks": [], "gdn2": None}
    for i, (name, m) in enumerate(list(model.named_modules())):
        if type(m).__name__ == _V1_NAME and not isinstance(m, _WY4Mixin):
            m.__class__ = _wy4_class_for(type(m))
            m._wy4_setup(torch.Generator().manual_seed(int(seed) * 100003 + i))
            rep["v1_blocks"].append(name)
    if gdn2:
        try:
            from gb300_speedup_lab.walnut_h4k4_lab import g16_gst_v2_wy4_gdn2 as GD
        except ImportError as ex:  # pragma: no cover
            rep["gdn2"] = f"unavailable: {ex}"
        else:
            rep["gdn2"] = GD.convert_gdn2_to_wy4_(model, seed=seed)
    return rep


def unpatch_student_128m_with_gst_v2_wy4(model: nn.Module) -> dict[str, Any]:
    rep: dict[str, Any] = {"v1_blocks": [], "gdn2": None}
    for name, m in list(model.named_modules()):
        v1 = getattr(type(m), "_wy4_v1_class", None)
        if isinstance(m, _WY4Mixin) and v1 is not None and "_wy4_stash" in m.__dict__:
            old_up, old_sal = m.__dict__.pop("_wy4_stash")
            del m.wy4_gate_up
            del m.slot_salience
            m.gate_up = old_up
            m.salience_proj = old_sal
            m.__class__ = v1
            rep["v1_blocks"].append(name)
    try:
        from gb300_speedup_lab.walnut_h4k4_lab import g16_gst_v2_wy4_gdn2 as GD
    except ImportError:  # pragma: no cover
        return rep
    rep["gdn2"] = GD.unconvert_gdn2_from_wy4_(model)
    return rep


# =============================================================================
# 6. Rank-lift / contractivity protocol (M=1 tr(G_t)=1 v1 baseline vs M=4 WY4)
# =============================================================================


def gst_v1_m1_states_reference(k_tok, v_tok, pi, a, sb, w):
    """v1 `CausalSTGatedDeltaNetBlock` recurrence (st_blocks.py L1887-1901, cleanroom): G = sum_n pi_n k_n k_n^T
    (tr = 1), U = sum_n pi_n k_n v_n^T, S <- a S - sb (G (sb a S)) + U w. k/v [B,T,H,N,D], pi [B,T,H,N],
    a / sb / w [B,T,H,D] (a, sb scale rows; w scales columns)."""
    sp = pi.sqrt().unsqueeze(-1)
    kw, vw = k_tok * sp, v_tok * sp
    Gm = kw.transpose(-1, -2) @ kw
    Um = kw.transpose(-1, -2) @ vw
    B, T, H, _N, D = k_tok.shape
    S = torch.zeros(B, H, D, D, dtype=k_tok.dtype, device=k_tok.device)
    out = []
    for t in range(T):
        Sd = a[:, t].unsqueeze(-1) * S
        sbc = sb[:, t].unsqueeze(-1)
        S = Sd - sbc * (Gm[:, t] @ (sbc * Sd)) + Um[:, t] * w[:, t].unsqueeze(-2)
        out.append(S)
    return torch.stack(out, 1)


def persistent_multi_object_tokens(*, T: int = 128, N: int = 576, C: int = 256, n_obj: int = 12, seed: int = 0,
                                   dtype=torch.float64):
    """Synthetic multi-object token stream with PERSISTENT objects (fixed appearance, smooth area changes,
    visibility intervals; one static background object; small per-token noise). -> X [1, T, N, C]."""
    g = torch.Generator().manual_seed(int(seed))
    feat = F.normalize(torch.randn(n_obj + 1, C, generator=g, dtype=dtype), dim=-1)
    start = torch.randint(0, T // 2, (n_obj,), generator=g)
    length = torch.randint(T // 3, T, (n_obj,), generator=g)
    phase = torch.rand(n_obj, generator=g) * 6.283
    freq = torch.rand(n_obj, generator=g) * 0.05 + 0.01
    frames = []
    for t in range(T):
        vis = [(i, 0.5 + 0.4 * math.sin(float(phase[i]) + float(freq[i]) * t)) for i in range(n_obj)
               if int(start[i]) <= t < int(start[i]) + int(length[i])]
        tot = sum(a for _, a in vis) + 1.0                                   # background weight 1.0
        cnt = [int(N * 0.8 * a / tot) for _, a in vis]
        toks = [feat[i].expand(c, C) for (i, _), c in zip(vis, cnt)]
        toks.append(feat[n_obj].expand(N - sum(cnt), C))
        frames.append(torch.cat(toks, 0))
    X = torch.stack(frames)[None]
    return X + 0.02 * torch.randn(X.shape, generator=g, dtype=dtype)


def rank_lift_protocol(*, D: int = 64, H: int = 4, T: int = 128, N: int = 576, C: int = 256, n_obj: int = 12,
                       sharpness: float = 8.0, retention: float = 0.9, seed: int = 0, device="cpu",
                       burn_in: int = 32) -> dict[str, float]:
    """Identical tokens / projections / gate values for both models; v1 uses ONE salience head, WY4 four heads of
    the SAME logit scale (`sharpness` x unit features). Erase sb^2 = beta = 0.6, write w = 0.5 (v1 / WY4 init).
    Returns mean effective rank exp(H(sv)) of S_t over t >= burn_in, and max ||S_t||_2."""
    dt = torch.float64
    g = torch.Generator().manual_seed(int(seed) + 7)
    X = persistent_multi_object_tokens(T=T, N=N, C=C, n_obj=n_obj, seed=seed).to(device)
    Wk = (torch.randn(H, C, D, generator=g, dtype=dt) / math.sqrt(C)).to(device)
    Wv = (torch.randn(H, C, D, generator=g, dtype=dt) / math.sqrt(C)).to(device)
    Ws = (torch.randn(H, M_SLOTS, C, generator=g, dtype=dt) * float(sharpness)).to(device)
    k_tok = F.normalize(F.silu(torch.einsum("btnc,hcd->bthnd", X, Wk)), dim=-1)
    v_tok = torch.einsum("btnc,hcd->bthnd", X, Wv)
    sal = torch.einsum("btnc,hmc->btnhm", X, Ws)
    a = torch.full((1, T, H, D), float(retention), dtype=dt, device=device)
    beta = torch.full((1, T, H, M_SLOTS), 0.6, dtype=dt, device=device)
    w = torch.full((1, T, H, M_SLOTS), 0.5, dtype=dt, device=device)
    ks, vs = wy4_form_slots(k_tok, v_tok, sal)
    S_wy4 = wy4_states_reference(ks.double(), vs.double(), a, beta, w)
    pi = torch.softmax(sal[..., 0], dim=2).permute(0, 1, 3, 2)                 # v1 single salience head
    S_v1 = gst_v1_m1_states_reference(k_tok, v_tok, pi, a, torch.full_like(a, math.sqrt(0.6)),
                                      torch.full_like(a, 0.5))
    er_w = float(effective_rank(S_wy4[:, burn_in:]).mean())
    er_1 = float(effective_rank(S_v1[:, burn_in:]).mean())
    return {"eff_rank_wy4": er_w, "eff_rank_v1_m1": er_1, "ratio": er_w / max(er_1, 1e-30),
            "max_spec_norm_wy4": float(torch.linalg.matrix_norm(S_wy4, ord=2).max()),
            "max_spec_norm_v1": float(torch.linalg.matrix_norm(S_v1, ord=2).max()),
            "D": D, "T": T, "sharpness": float(sharpness), "retention": float(retention)}


__all__ = [
    "GStV2WY4Block",
    "M_SLOTS",
    "WY4State",
    "effective_rank",
    "gst_v2_wy4_recurrence",
    "gst_v2_wy4_reference",
    "gst_v2_wy4_step_1frame",
    "init_wy4_gate_bias_",
    "kernels_supported",
    "patch_student_128m_with_gst_v2_wy4",
    "readout",
    "unpatch_student_128m_with_gst_v2_wy4",
    "wy4_form_slots",
    "wy4_gates",
    "wy4_states",
    "wy4_states_reference",
]


# =============================================================================
# 7. Benchmark / gate JSON (`python -m ...g16_gst_v2_wy4_sm103 --out <json>`; CPU `--audit-dir` merges the PTX audit)
# =============================================================================


def _cuda_ms(fn, iters: int = 50, warmup: int = 5) -> float:
    import statistics

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    return float(statistics.median(ts))


def _rand_layer_inputs(B, T, H, N, D, device, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    k_tok = F.normalize(torch.randn(B, T, H, N, D, generator=g, device=device), dim=-1).bfloat16()
    v_tok = torch.randn(B, T, H, N, D, generator=g, device=device).bfloat16()
    q = F.normalize(torch.randn(B, T, H, N, D, generator=g, device=device), dim=-1).bfloat16()
    sal = torch.randn(B, T, N, H, M_SLOTS, generator=g, device=device)
    raw = torch.randn(B, T, H, D + 2 * M_SLOTS, generator=g, device=device)
    return q, k_tok, v_tok, sal, raw


def bench_layer(B, T, H, N, D, device="cuda") -> dict[str, float]:
    """Recurrence-layer cost (everything between q/k/v tokens and the per-token readout), fwd and fwd+bwd, BF16
    tokens: WY4 (slot formation + kernel + readout) vs the v1 M=1 math (Gram G / U over N tokens + FP32 T-loop +
    readout, st_blocks.py L1883-1904)."""
    q, k_tok, v_tok, sal, raw = _rand_layer_inputs(B, T, H, N, D, device)
    leaves = [x.requires_grad_(True) for x in (q, k_tok, v_tok, sal, raw)]

    def wy4():
        al, be, w = wy4_gates(raw, None, D)
        ks, vs = wy4_form_slots(k_tok, v_tok, sal)
        o, _ = gst_v2_wy4_recurrence(q, ks, vs, al, be, w)
        return o

    def v1():
        pi = torch.softmax(sal[..., 0], dim=2).permute(0, 1, 3, 2)
        sp = pi.sqrt().unsqueeze(-1).to(k_tok.dtype)
        kw, vw = k_tok * sp, v_tok * sp
        with torch.autocast(device_type="cuda", enabled=False):
            Gm = torch.matmul(kw.transpose(-1, -2).float(), kw.float())
            Um = torch.matmul(kw.transpose(-1, -2).float(), vw.float())
            a = torch.sigmoid(raw[..., :D])
            sb = torch.sqrt(2 * torch.sigmoid(raw[..., :D] - 3.0))
            w = torch.sigmoid(raw[..., :D] + 1.0)
            S = torch.zeros(B, H, D, D, device=device)
            st = []
            for t in range(T):
                Sd = a[:, t, :, :, None] * S
                X = sb[:, t, :, :, None] * Sd
                S = Sd - sb[:, t, :, :, None] * torch.matmul(Gm[:, t], X) + Um[:, t] * w[:, t, :, None, :]
                st.append(S.to(v_tok.dtype))
            S_all = torch.stack(st, 1)
        return torch.matmul(q, S_all)

    res = {}
    for name, fn in (("wy4", wy4), ("v1_m1", v1)):
        with torch.no_grad():
            res[f"{name}_fwd_ms"] = _cuda_ms(fn)
        do = torch.randn(B, T, H, N, D, device=device, dtype=torch.bfloat16)

        def fb(fn=fn):
            for x in leaves:
                x.grad = None
            fn().backward(do)
        res[f"{name}_fwd_bwd_ms"] = _cuda_ms(fb, iters=30)
    S_k = torch.zeros(B, H, D, D, device=device)
    kk = F.normalize(torch.randn(B, T, H, M_SLOTS, D, device=device), dim=-1)
    vv = torch.randn(B, T, H, M_SLOTS, D, device=device)
    aa = torch.rand(B, T, H, D, device=device)
    bb = torch.rand(B, T, H, M_SLOTS, device=device) * 2
    ww = torch.rand(B, T, H, M_SLOTS, device=device)
    with torch.no_grad():
        res["wy4_kernel_only_fwd_ms"] = _cuda_ms(lambda: wy4_states(kk, vv, aa, bb, ww, S_k))
    S_all = wy4_states(kk, vv, aa, bb, ww, S_k)
    dS = torch.randn_like(S_all)
    res["wy4_kernel_only_bwd_ms"] = _cuda_ms(lambda: _states_bwd_op(dS, S_all, kk, vv, aa, bb, ww, S_k))
    return res


def bench_step(B, H, N, D, device="cuda") -> dict[str, float]:
    """Graphed single-frame step latency: WY4 kernel step (+ readout) vs v1 M=1 per-frame math."""
    q = F.normalize(torch.randn(B, H, N, D, device=device), dim=-1).bfloat16()
    k = F.normalize(torch.randn(B, H, M_SLOTS, D, device=device), dim=-1)
    v = torch.randn(B, H, M_SLOTS, D, device=device)
    a = torch.rand(B, H, D, device=device)
    be = torch.rand(B, H, M_SLOTS, device=device) * 2
    w = torch.rand(B, H, M_SLOTS, device=device)
    S = torch.zeros(B, H, D, D, device=device)
    out = torch.empty(B, H, N, D, device=device, dtype=torch.bfloat16)
    k_tok = F.normalize(torch.randn(B, H, N, D, device=device), dim=-1).bfloat16()
    v_tok = torch.randn(B, H, N, D, device=device).bfloat16()
    pi = torch.softmax(torch.randn(B, H, N, device=device), -1)
    S1 = torch.zeros(B, H, D, D, device=device)

    def wy4():
        gst_v2_wy4_step_1frame(q, k, v, a, be, w, S, out=out)

    def v1():
        sp = pi.sqrt().unsqueeze(-1).to(k_tok.dtype)
        kw, vw = k_tok * sp, v_tok * sp
        Gm = torch.matmul(kw.transpose(-1, -2).float(), kw.float())
        Um = torch.matmul(kw.transpose(-1, -2).float(), vw.float())
        Sd = a[:, :, :, None] * S1
        X = (0.77 * Sd).contiguous()
        S1.copy_(Sd - 0.77 * torch.matmul(Gm, X) + Um * w[:, :, :1, None])
        out.copy_(torch.matmul(q, S1.to(q.dtype)))

    res = {}
    for name, fn in (("wy4", wy4), ("v1_m1", v1)):
        fn()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        res[f"{name}_step_graphed_us"] = _cuda_ms(graph.replay, iters=200) * 1e3
    return res


def gate_checks(device="cuda") -> dict[str, Any]:
    """Provable invariants (coordinator #2576): homogeneous spectral norm <= 1 (random + adversarial beta),
    bounded ||S_t|| over T >= 100, absolute effective rank >= 20/64, exact erasure (1 - beta_m) vs v1 (1 - beta/4)."""
    out: dict[str, Any] = {}
    g = torch.Generator().manual_seed(1)
    worst = 0.0
    for trial in range(8):
        D = 64 if trial % 2 == 0 else 128
        k = F.normalize(torch.randn(4, 8, M_SLOTS, D, generator=g, dtype=torch.float64), dim=-1)
        if trial >= 4:
            k = F.normalize(k[:, :, :1] + 0.05 * torch.randn(k.shape, generator=g, dtype=torch.float64), dim=-1)
        b = torch.rand(4, 8, M_SLOTS, generator=g, dtype=torch.float64) * 2
        b[0], b[1] = 2.0, 0.0
        b[2, :, ::2] = 2.0
        Bn, Hn = 4, 8
        S0 = torch.eye(D, device=device).expand(Bn, Hn, D, D).contiguous()
        P = wy4_states(k[:, None].float().to(device).contiguous(), torch.zeros(Bn, 1, Hn, M_SLOTS, D, device=device),
                       torch.ones(Bn, 1, Hn, D, device=device), b[:, None].float().to(device).contiguous(),
                       torch.zeros(Bn, 1, Hn, M_SLOTS, device=device), S0)[:, 0]
        worst = max(worst, float(torch.linalg.matrix_norm(P.double(), ord=2).max()))
    out["homogeneous_spec_norm_max"] = worst
    out["contractive"] = worst <= 1.0 + 2e-6
    # bounded over T = 256 on the kernel path
    T, H, D = 256, 4, 64
    k = F.normalize(torch.randn(1, T, H, M_SLOTS, D, device=device), dim=-1)
    v = torch.randn(1, T, H, M_SLOTS, D, device=device)
    a = torch.rand(1, T, H, D, device=device) * 0.25 + 0.7                  # alpha in [0.70, 0.95]
    b = torch.rand(1, T, H, M_SLOTS, device=device) * 2
    w = torch.rand(1, T, H, M_SLOTS, device=device)
    S_all = wy4_states(k, v, a, b, w, torch.zeros(1, H, D, D, device=device))
    n = torch.linalg.matrix_norm(S_all.double(), ord=2)
    bound = float((w * torch.linalg.vector_norm(v, dim=-1)).sum(-1).max()) / (1 - float(a.max()))
    out["long_horizon"] = {"T": T, "max_spec_norm": float(n.max()), "theoretical_bound": bound,
                           "bounded": bool(torch.isfinite(S_all).all()) and float(n.max()) <= bound * (1 + 1e-5)}
    # erasure dilution
    D, H = 64, 3
    Qm = torch.linalg.qr(torch.randn(H, D, D, generator=g, dtype=torch.float64))[0]
    kk = Qm[:, :, :4].transpose(-1, -2)[None].contiguous()
    bb = torch.tensor([0.3, 0.9, 1.5, 2.0], dtype=torch.float64).expand(1, H, 4).contiguous()
    S0 = torch.eye(D, device=device).expand(1, H, D, D).contiguous()
    P = wy4_states(kk[:, None].float().to(device), torch.zeros(1, 1, H, 4, D, device=device),
                   torch.ones(1, 1, H, D, device=device), bb[:, None].float().to(device),
                   torch.zeros(1, 1, H, 4, device=device), S0)[:, 0].double().cpu()
    eig = torch.stack([torch.einsum("hde,hd->he", P[0], kk[0, :, m]).mul(kk[0, :, m]).sum(-1) for m in range(4)], -1)
    G1 = 0.25 * torch.einsum("hmd,hme->hde", kk[0], kk[0])
    eig_v1 = torch.stack([torch.einsum("hde,hd->he", torch.eye(D, dtype=torch.float64) - 2.0 * G1, kk[0, :, m])
                          .mul(kk[0, :, m]).sum(-1) for m in range(4)], -1)
    out["erasure"] = {"beta": [0.3, 0.9, 1.5, 2.0], "wy4_eigs_along_slots": eig[0].tolist(),
                      "wy4_expected_1_minus_beta": [0.7, 0.1, -0.5, -1.0],
                      "wy4_max_err": float((eig - (1 - bb[:, :1].new_tensor([0.3, 0.9, 1.5, 2.0]))).abs().max()),
                      "v1_eigs_beta2": eig_v1[0].tolist(), "v1_expected_1_minus_beta_over_4": 0.5}
    out["erasure"]["exact"] = out["erasure"]["wy4_max_err"] < 1e-5
    return out


def main() -> None:
    import argparse
    import json
    import os
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--audit-dir", default="")
    a = ap.parse_args()
    if a.audit_dir:
        from gb300_speedup_lab.walnut_h4k4_lab.g15_phase8_400m_e2e_verify import audit_compiled_ptx

        res = json.load(open(a.out)) if os.path.exists(a.out) else {}
        pa = audit_compiled_ptx(a.audit_dir)
        rows = [r for r in pa["rows"] if "wy4" in r["kernel"]]
        for r in rows:
            meta = os.path.join(a.audit_dir, r["path"].split(os.sep)[-2], r["kernel"] + ".json")
            try:
                m = json.load(open(meta))
                r["shared_bytes"], r["num_warps"] = int(m.get("shared", 0)), int(m.get("num_warps", 0))
            except OSError:
                r["shared_bytes"] = None
        res.setdefault("ptx_audit", {})[os.path.basename(os.path.normpath(a.audit_dir))] = {
                            "n_wy4_ptx": len(rows), "rows": rows,
                            "spilling": sorted({r["kernel"] for r in rows if r.get("stack") or r.get("spill_st")
                                                or r.get("spill_ld")}),
                            "scan_findings": sorted({r["kernel"] for r in rows if r.get("scan_findings")}),
                            "float_atomics": sorted({r["kernel"] for r in rows if r.get("float_atomics")}),
                            "max_shared_bytes": max([r.get("shared_bytes") or 0 for r in rows] or [0]),
                            "errors": sum(1 for r in rows if "error" in r)}
        res["files_sha256_at_audit"] = _files_sha256()
        res["files_sha256_audit_matches_run"] = res["files_sha256_at_audit"] == res.get("files_sha256")
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1, default=str)
        last = res["ptx_audit"][os.path.basename(os.path.normpath(a.audit_dir))]
        print("[g16] ptx", json.dumps({k: v for k, v in last.items() if k != "rows"}), flush=True)
        return
    import triton as _tr

    torch.backends.cuda.matmul.allow_tf32 = False
    res: dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "triton": _tr.__version__,
                           "files_sha256": _files_sha256(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    res["gates"] = gate_checks()
    res["rank_lift_grid"] = [rank_lift_protocol(D=64, H=2, sharpness=sc, retention=ret)
                             for ret in (0.9, 0.97, 0.99) for sc in (0.0, 4.0, 8.0, 16.0)]
    res["gates"]["abs_eff_rank_max"] = max(r["eff_rank_wy4"] for r in res["rank_lift_grid"])
    res["gates"]["abs_eff_rank_ge_20"] = res["gates"]["abs_eff_rank_max"] >= 20.0
    res["gates"]["rank_ratio_max_random_init"] = max(r["ratio"] for r in res["rank_lift_grid"])
    res["gates"]["rank_ratio_10x_note"] = ("not reproducible from random weights (Home Cluster 2.1->25.45 reflects "
                                           "trained Wave-34 salience); full grid reported, coordinator #2576")
    res["layer_bench"] = {}
    for tag, (B, T, H, N, D) in {"hgaa_768_h12_384": (2, 8, 12, 576, 64), "hgaa_768_h12_512": (2, 8, 12, 1024, 64),
                                 "walnut_g_h8_d128_384": (2, 8, 8, 576, 128),
                                 "walnut_g_h8_d128_512": (2, 8, 8, 1024, 128),
                                 "walnut_g_h8_d128_512_T16": (2, 16, 8, 1024, 128)}.items():
        res["layer_bench"][tag] = {"B": B, "T": T, "H": H, "N": N, "D": D, **bench_layer(B, T, H, N, D)}
        print("[g16]", tag, res["layer_bench"][tag], flush=True)
    res["step_bench"] = {tag: {"B": B, "H": H, "N": N, "D": D, **bench_step(B, H, N, D)}
                         for tag, (B, H, N, D) in {"hgaa_384": (1, 12, 576, 64), "hgaa_512": (1, 12, 1024, 64),
                                                   "walnut_384": (1, 8, 576, 128),
                                                   "walnut_512": (1, 8, 1024, 128)}.items()}
    print("[g16] step", res["step_bench"], flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=str)
    print("[g16] gates", json.dumps(res["gates"]), flush=True)


def _files_sha256() -> dict[str, str]:
    import hashlib
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    out = {}
    for fn in ("g16_gst_v2_wy4_sm103.py", "test_g16_gst_v2_wy4_sm103.py", "g16_gst_v2_wy4_gdn2.py",
               "test_g16_gst_v2_wy4_gdn2.py"):
        p = os.path.join(here, fn)
        if os.path.exists(p):
            out[fn] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


if __name__ == "__main__":
    main()
