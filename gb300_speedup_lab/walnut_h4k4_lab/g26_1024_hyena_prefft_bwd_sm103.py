#!/usr/bin/env python3
"""Task G26-B: 1024^2 Hyena pre-FFT backward fusions on sm_103a (cleanroom Triton).

Pilot 1: fused 3-stream depthwise 3x3 spatial-conv backward (dgrad + wgrad in ONE pass over (X, dY)).
Upstream (G1 saved path) runs `_q3_dw2d_qkv_3stream_conv_kernel(SIGN=-1)` (dgrad: reads dY, writes dX) and then
`_q3_dw2d_qkv_dw_nobarrier_kernel` (wgrad: re-reads dY and X once per kernel row) = ~6.4 GB/call at 1024:16.
The fused kernel streams each (X, dY) row once (rolling 3-row windows in registers; 4 row loads: dY at W shifts -1/0/+1
+ X centre) and emits dX (bitwise == upstream) + per-program FP32 dW partials (fixed-order reduction; 0 atomics in the
G26 kernels): ~4.8 GB/call.

Pilot 2: temporal 3-tap dw1d_t kernels rolling over T (fused q/k/v fwd; QK gate bwd; V bwd) + drop-in bodies for the
G1 saved-path custom ops (see "Drop-in" below).
"""
from __future__ import annotations

import copy
import hashlib
import threading
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl

_HERE = Path(__file__).resolve().parent

OWN_FILES = ("g26_1024_hyena_prefft_bwd_sm103.py", "tests/test_g26_1024_hyena_prefft_bwd_sm103.py")


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in OWN_FILES if (_HERE / f).exists()}


@triton.jit
def _g26_dw2d_bwd_fused_kernel(
    q_ptr, k_ptr, v_ptr,            # X  [BT, H, W, C] (forward inputs of the 3x3 dwconv)
    dq_ptr, dk_ptr, dv_ptr,         # dY [BT, H, W, C]
    w_ptr,                          # [3, 9, C] taps (row-major kh*3+kw)
    oq_ptr, ok_ptr, ov_ptr,         # dX [BT, H, W, C]
    dw_part_ptr,                    # [3, BT, n_w, 9, C] FP32
    BT, H, W, C, n_w,
    BLOCK_W: tl.constexpr, BLOCK_C: tl.constexpr, NS: tl.constexpr,
):
    pid_cw = tl.program_id(0)
    pid_sbt = tl.program_id(1).to(tl.int64)
    pid_w = pid_cw % n_w
    pid_c = pid_cw // n_w
    BT64 = tl.full((), BT, tl.int64)
    s = pid_sbt // BT64
    bt = pid_sbt % BT64
    C64 = tl.full((), C, tl.int64)
    WC = W * C
    bt_base = bt * (tl.full((), H, tl.int64) * WC)
    x_ptr = tl.where(s == 0, q_ptr, tl.where(s == 1, k_ptr, v_ptr))
    g_ptr = tl.where(s == 0, dq_ptr, tl.where(s == 1, dk_ptr, dv_ptr))
    y_ptr = tl.where(s == 0, oq_ptr, tl.where(s == 1, ok_ptr, ov_ptr))

    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = c_offs < C
    wb = s * (9 * C64)
    # dgrad uses the flipped kernel
    f00 = tl.load(w_ptr + wb + 8 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
    f01 = tl.load(w_ptr + wb + 7 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
    f02 = tl.load(w_ptr + wb + 6 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
    f10 = tl.load(w_ptr + wb + 5 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
    f11 = tl.load(w_ptr + wb + 4 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
    f12 = tl.load(w_ptr + wb + 3 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
    f20 = tl.load(w_ptr + wb + 2 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
    f21 = tl.load(w_ptr + wb + 1 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
    f22 = tl.load(w_ptr + wb + 0 * C + c_offs, mask=cm, other=0.0).to(tl.float32)

    w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    wm_0 = w_offs < W
    m_m1 = (wm_0 & (w_offs > 0))[:, None] & cm[None, :]
    m_0 = wm_0[:, None] & cm[None, :]
    m_p1 = ((w_offs + 1) < W)[:, None] & cm[None, :]
    off_0 = w_offs[:, None] * C + c_offs[None, :]

    # NB: every loop-carried tensor gets its OWN initializer (several carries sharing one zeros value miscompiles
    # the loop carries -- seen here as an all-zero kh=0 dW row with a 2-deep rolling X window)
    acc_cur = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    acc_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    b_m1 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    b_0 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    b_p1 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    g_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    d00 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    d01 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    d02 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    d10 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    d11 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    d12 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    d20 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    d21 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    d22 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    for i in tl.range(0, H + 2, num_stages=NS):
        rr = i - 1                                            # row being loaded: -1 .. H
        rv = (rr >= 0) & (rr < H)
        rb = bt_base + rr * WC
        gm1 = tl.load(g_ptr + rb + (off_0 - C), mask=m_m1 & rv, other=0.0).to(tl.float32)
        g0 = tl.load(g_ptr + rb + off_0, mask=m_0 & rv, other=0.0).to(tl.float32)
        gp1 = tl.load(g_ptr + rb + (off_0 + C), mask=m_p1 & rv, other=0.0).to(tl.float32)
        c_0 = tl.load(x_ptr + rb + off_0, mask=m_0 & rv, other=0.0).to(tl.float32)
        # ---- dgrad (rolling stencil on dY with the flipped kernel), output row rr-1
        # upstream `_q3_dw2d_qkv_3stream_conv(SIGN=-1)` FMA chains, pinned explicitly (bitwise-equal dX)
        y_prev = tl.fma(gp1, f22[None, :], tl.fma(g0, f21[None, :], tl.fma(gm1, f20[None, :], acc_prev)))
        next_prev = tl.fma(gp1, f12[None, :], tl.fma(g0, f11[None, :], tl.fma(gm1, f10[None, :], acc_cur)))
        next_cur = tl.fma(gp1, f02[None, :], tl.fma(g0, f01[None, :], gm1 * f00[None, :]))
        ro = rr - 1
        tl.store(y_ptr + bt_base + ro * WC + off_0, y_prev.to(y_ptr.dtype.element_ty), mask=m_0 & (i >= 2))
        acc_prev = next_prev
        acc_cur = next_cur
        # ---- wgrad in X-centred form (4 loads/row: dY at 3 shifts, which dgrad needs anyway, + X centre):
        # dW[kh, kw] = sum_r sum_w X[r + kh - 1, w + kw - 1] dY[r, w] = sum_r sum_w' X[r + kh - 1, w'] dY[r, w' + 1 - kw],
        # each CTA owning the X columns w' of its block (every (w', w) pair counted exactly once). In hand: X row rr
        # (c_0) and rr-1 (g_prev), dY row rr at shifts +1/0/-1 (gp1/g0/gm1) and row rr-1 (b_p1/b_0/b_m1):
        # kh=2 <- (X rr, dY rr-1), kh=1 <- (X rr, dY rr), kh=0 <- (X rr-1, dY rr)
        d00 += g_prev * gp1
        d01 += g_prev * g0
        d02 += g_prev * gm1
        d10 += c_0 * gp1
        d11 += c_0 * g0
        d12 += c_0 * gm1
        d20 += c_0 * b_p1
        d21 += c_0 * b_0
        d22 += c_0 * b_m1
        b_m1 = gm1
        b_0 = g0
        b_p1 = gp1
        g_prev = c_0
    base = ((s * BT64 + bt) * n_w + pid_w) * (9 * C64)
    tl.store(dw_part_ptr + base + 0 * C64 + c_offs, tl.sum(d00, axis=0), mask=cm)
    tl.store(dw_part_ptr + base + 1 * C64 + c_offs, tl.sum(d01, axis=0), mask=cm)
    tl.store(dw_part_ptr + base + 2 * C64 + c_offs, tl.sum(d02, axis=0), mask=cm)
    tl.store(dw_part_ptr + base + 3 * C64 + c_offs, tl.sum(d10, axis=0), mask=cm)
    tl.store(dw_part_ptr + base + 4 * C64 + c_offs, tl.sum(d11, axis=0), mask=cm)
    tl.store(dw_part_ptr + base + 5 * C64 + c_offs, tl.sum(d12, axis=0), mask=cm)
    tl.store(dw_part_ptr + base + 6 * C64 + c_offs, tl.sum(d20, axis=0), mask=cm)
    tl.store(dw_part_ptr + base + 7 * C64 + c_offs, tl.sum(d21, axis=0), mask=cm)
    tl.store(dw_part_ptr + base + 8 * C64 + c_offs, tl.sum(d22, axis=0), mask=cm)


# =============================================================================
# Temporal 3-tap depthwise conv (dw1d_t) kernels. Every CTA owns one (b, S-block, C-block) tile and rolls over T, so
# each BTSC element is read from HBM exactly once (upstream: one CTA per (b, t) re-reading 3 time slices, or an S-loop
# per (b, t) with per-step cross-warp reductions). BTCS tensors (z, dz) go through an in-CTA transpose.
#
# Pipelining rule (Triton 3.9): the software pipeliner (cp.async ring, `num_stages=NS`) silently skips a loop in which a
# load result is carried more than one iteration as a pure copy (`a = b; b = loaded`). So the raw 16-bit load is
# carried exactly one iteration and the older tap is carried as the (computed) FP32 conversion of it.
# =============================================================================

@triton.jit
def _g26_dw1d_qkv_fwd_kernel(
    qs_ptr, ks_ptr, vs_ptr,         # [B, T, S, C]
    wt_ptr,                         # [3, 3, C] (rows 0..2 q, 3..5 k, 6..8 v)
    z_ptr,                          # [B*T, C, S]  (unnormalised q_t * silu(k_t), BTCHW)
    v_out_ptr,                      # [B, T, S, C]
    ql2_part_ptr, u2_part_ptr,      # [B, T, S, n_c] FP32
    T, S, C, n_c,
    T_SHIFT: tl.constexpr, HAS_V: tl.constexpr,
    BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr, NS: tl.constexpr,
):
    pid_c = tl.program_id(0)                 # C-block fastest: co-resident CTAs stream whole contiguous S*C rows
    pid_s = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    # NB: .to(int64) keeps the divisibility facts of the specialised int args (tl.full() would erase them)
    S64 = S.to(tl.int64)
    C64 = C.to(tl.int64)
    SC64 = S64 * C64
    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    sm = s_offs < S
    cm = c_offs < C
    m_sc = sm[:, None] & cm[None, :]
    m_cs = cm[:, None] & sm[None, :]
    sc = s_offs[:, None] * C + c_offs[None, :]
    cs = c_offs[:, None] * S + s_offs[None, :]
    b_base = pid_b * T * SC64

    wq0 = tl.load(wt_ptr + 0 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    wq1 = tl.load(wt_ptr + 1 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    wq2 = tl.load(wt_ptr + 2 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    wk0 = tl.load(wt_ptr + 3 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    wk1 = tl.load(wt_ptr + 4 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    wk2 = tl.load(wt_ptr + 5 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    wv0 = tl.load(wt_ptr + 6 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    wv1 = tl.load(wt_ptr + 7 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    wv2 = tl.load(wt_ptr + 8 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]

    # window of output t: taps t - T_SHIFT (a: FP32, computed carry), t + 1 - T_SHIFT (b: raw carry), t + 2 - T_SHIFT (n)
    qa = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    ka = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    va = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    m_b = m_sc & (T_SHIFT == 1)
    rqb = tl.load(qs_ptr + b_base + sc, mask=m_b, other=0.0)
    rkb = tl.load(ks_ptr + b_base + sc, mask=m_b, other=0.0)
    if HAS_V:
        rvb = tl.load(vs_ptr + b_base + sc, mask=m_b, other=0.0)
    else:
        rvb = tl.zeros((BLOCK_S, BLOCK_C), dtype=vs_ptr.dtype.element_ty)
    for t in tl.range(0, T, num_stages=NS):
        tn = t + 2 - T_SHIFT
        nm = m_sc & (tn < T)
        noff = b_base + tn * SC64 + sc
        rqn = tl.load(qs_ptr + noff, mask=nm, other=0.0)
        rkn = tl.load(ks_ptr + noff, mask=nm, other=0.0)
        qb = rqb.to(tl.float32)
        kb = rkb.to(tl.float32)
        # upstream accumulation order, pinned with explicit FMAs (tap 0, then fma tap 1, fma tap 2)
        qv = tl.fma(rqn.to(tl.float32), wq2, tl.fma(qb, wq1, qa * wq0))
        kv = tl.fma(rkn.to(tl.float32), wk2, tl.fma(kb, wk1, ka * wk0))
        uv = qv * (kv * tl.sigmoid(kv))
        bt = pid_b * T + t
        tl.store(z_ptr + bt * SC64 + cs, tl.trans(uv).to(z_ptr.dtype.element_ty), mask=m_cs)
        p_off = (bt * S64 + s_offs) * n_c + pid_c
        tl.store(ql2_part_ptr + p_off, tl.sum(qv * qv, axis=1), mask=sm)
        tl.store(u2_part_ptr + p_off, tl.sum(uv * uv, axis=1), mask=sm)
        qa = qb
        ka = kb
        rqb = rqn
        rkb = rkn
        if HAS_V:
            rvn = tl.load(vs_ptr + noff, mask=nm, other=0.0)
            vb = rvb.to(tl.float32)
            vv = tl.fma(rvn.to(tl.float32), wv2, tl.fma(vb, wv1, va * wv0))
            tl.store(v_out_ptr + b_base + t * SC64 + sc, vv.to(v_out_ptr.dtype.element_ty), mask=m_sc)
            va = vb
            rvb = rvn


@triton.jit
def _g26_dw1d_qk_bwd_kernel(
    qs_ptr, ks_ptr,                 # [B, T, S, C]
    wt_ptr,                         # [3, 3, C] (rows 0..2 q taps, 3..5 k taps)
    inw_ptr,                        # [C]
    dz_ptr,                         # [B, T, C, S] (BTCHW)
    iq_ptr, rs_ptr, cr_ptr, dqs_ptr,  # [B, T*S] FP32 stats (inv_ql2, rstd, crms, dotq)
    dq_out_ptr, dk_out_ptr,         # [B, T, S, C]
    dwt_part_ptr,                   # [B * n_sb, 2, 3, C] FP32
    dinw_part_ptr,                  # [B * n_sb, C] FP32
    T, S, C, n_sb,
    T_SHIFT: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr, NS: tl.constexpr,
):
    """QK inner-gate (q_t * silu(k_t) -> inner RMS norm) + dw1d_t backward; upstream per-element math / op order,
    per-channel dw_t / d_inw accumulated element-wise in registers and reduced over S once at the end."""
    pid_c = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    S64 = S.to(tl.int64)
    C64 = C.to(tl.int64)
    SC64 = S64 * C64
    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    sm = s_offs < S
    cm = c_offs < C
    m_sc = sm[:, None] & cm[None, :]
    m_cs = cm[:, None] & sm[None, :]
    sc = s_offs[:, None] * C + c_offs[None, :]
    cs = c_offs[:, None] * S + s_offs[None, :]
    b_base = pid_b * T * SC64
    st_b = pid_b * T * S

    wq0 = tl.load(wt_ptr + 0 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    wq1 = tl.load(wt_ptr + 1 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    wq2 = tl.load(wt_ptr + 2 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    wk0 = tl.load(wt_ptr + 3 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    wk1 = tl.load(wt_ptr + 4 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    wk2 = tl.load(wt_ptr + 5 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    inw = tl.load(inw_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]

    aq0 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    aq1 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    aq2 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    ak0 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    ak1 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    ak2 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    ainw = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    adq_p = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    adq_c = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    adk_p = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    adk_c = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    q0 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    k0 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    m_b = m_sc & (T_SHIFT == 1)
    rq1 = tl.load(qs_ptr + b_base + sc, mask=m_b, other=0.0)
    rk1 = tl.load(ks_ptr + b_base + sc, mask=m_b, other=0.0)
    for t in tl.range(0, T, num_stages=NS):
        tn = t + 2 - T_SHIFT
        nm = m_sc & (tn < T)
        noff = b_base + tn * SC64 + sc
        rq2 = tl.load(qs_ptr + noff, mask=nm, other=0.0)
        rk2 = tl.load(ks_ptr + noff, mask=nm, other=0.0)
        dz_t = tl.trans(tl.load(dz_ptr + b_base + t * SC64 + cs, mask=m_cs, other=0.0).to(tl.float32))
        so = st_b + t * S64 + s_offs                       # int64: T * S may exceed int32
        iq = tl.load(iq_ptr + so, mask=sm, other=0.0)[:, None]
        rs = tl.load(rs_ptr + so, mask=sm, other=0.0)[:, None]
        cr = tl.load(cr_ptr + so, mask=sm, other=0.0)[:, None]
        dq_s = tl.load(dqs_ptr + so, mask=sm, other=0.0)[:, None]
        q1 = rq1.to(tl.float32)
        k1 = rk1.to(tl.float32)
        q2 = rq2.to(tl.float32)
        k2 = rk2.to(tl.float32)

        qv = q0 * wq0 + q1 * wq1 + q2 * wq2
        kv = k0 * wk0 + k1 * wk1 + k2 * wk2
        sig = tl.sigmoid(kv)
        sk = kv * sig
        qh = qv * iq
        uh = qh * sk * rs
        ainw += dz_t * uh
        du = (dz_t * inw - uh * cr) * rs
        dq_t = (du * sk - qh * dq_s) * iq
        dk_t = du * qh * (sig * (1.0 + kv * (1.0 - sig)))
        aq0 += dq_t * q0
        aq1 += dq_t * q1
        aq2 += dq_t * q2
        ak0 += dk_t * k0
        ak1 += dk_t * k1
        ak2 += dk_t * k2

        te = t - T_SHIFT
        om = m_sc & (te >= 0)
        eoff = b_base + te * SC64 + sc
        tl.store(dq_out_ptr + eoff, (adq_p + dq_t * wq0).to(dq_out_ptr.dtype.element_ty), mask=om)
        tl.store(dk_out_ptr + eoff, (adk_p + dk_t * wk0).to(dk_out_ptr.dtype.element_ty), mask=om)
        adq_p = adq_c + dq_t * wq1
        adq_c = dq_t * wq2
        adk_p = adk_c + dk_t * wk1
        adk_c = dk_t * wk2
        q0 = q1
        k0 = k1
        rq1 = rq2
        rk1 = rk2

    te = T - T_SHIFT
    eoff = b_base + te * SC64 + sc
    tl.store(dq_out_ptr + eoff, adq_p.to(dq_out_ptr.dtype.element_ty), mask=m_sc & (te >= 0))
    tl.store(dk_out_ptr + eoff, adk_p.to(dk_out_ptr.dtype.element_ty), mask=m_sc & (te >= 0))
    if T_SHIFT == 2:
        eoff = b_base + (T - 1) * SC64 + sc
        tl.store(dq_out_ptr + eoff, adq_c.to(dq_out_ptr.dtype.element_ty), mask=m_sc)
        tl.store(dk_out_ptr + eoff, adk_c.to(dk_out_ptr.dtype.element_ty), mask=m_sc)

    row = pid_b * n_sb + pid_s
    tl.store(dinw_part_ptr + row * C64 + c_offs, tl.sum(ainw, axis=0), mask=cm)
    base = row * (6 * C64)
    tl.store(dwt_part_ptr + base + 0 * C64 + c_offs, tl.sum(aq0, axis=0), mask=cm)
    tl.store(dwt_part_ptr + base + 1 * C64 + c_offs, tl.sum(aq1, axis=0), mask=cm)
    tl.store(dwt_part_ptr + base + 2 * C64 + c_offs, tl.sum(aq2, axis=0), mask=cm)
    tl.store(dwt_part_ptr + base + 3 * C64 + c_offs, tl.sum(ak0, axis=0), mask=cm)
    tl.store(dwt_part_ptr + base + 4 * C64 + c_offs, tl.sum(ak1, axis=0), mask=cm)
    tl.store(dwt_part_ptr + base + 5 * C64 + c_offs, tl.sum(ak2, axis=0), mask=cm)


@triton.jit
def _g26_dw1d_v_bwd_kernel(
    vs_ptr, dv_ptr,                 # [B, T, S, C]
    wv_ptr,                         # [3, C]
    dvs_ptr,                        # [B, T, S, C]
    dwv_part_ptr,                   # [B * n_sb, 3, C] FP32
    T, S, C, n_sb,
    T_SHIFT: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr, NS: tl.constexpr,
):
    """dx + dw of the V 3-tap temporal depthwise conv; dx uses upstream's tap order (pinned FMAs)."""
    pid_c = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    S64 = S.to(tl.int64)
    C64 = C.to(tl.int64)
    SC64 = S64 * C64
    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = c_offs < C
    m_sc = (s_offs < S)[:, None] & cm[None, :]
    sc = s_offs[:, None] * C + c_offs[None, :]
    b_base = pid_b * T * SC64
    w0 = tl.load(wv_ptr + 0 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    w1 = tl.load(wv_ptr + 1 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]
    w2 = tl.load(wv_ptr + 2 * C + c_offs, mask=cm, other=0.0).to(tl.float32)[None, :]

    a0 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    a1 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    a2 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    # dv window of step t: g_m (FP32 carry) = dv[t + T_SHIFT - 2], rg_c (raw carry) = dv[t + T_SHIFT - 1],
    #                      newest dv[t + T_SHIFT];  dv[t] is g_c (T_SHIFT = 1) or g_m (T_SHIFT = 2)
    # vs window of step t: x_a (FP32 carry) = vs[t - T_SHIFT], rx_b (raw carry) = vs[t + 1 - T_SHIFT], newest vs[t + 2 - T_SHIFT]
    x_a = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    m_one = m_sc & (T_SHIFT == 1)
    rx_b = tl.load(vs_ptr + b_base + sc, mask=m_one, other=0.0)
    if T_SHIFT == 1:
        g_m = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        rg_c = tl.load(dv_ptr + b_base + sc, mask=m_sc, other=0.0)
    else:
        g_m = tl.load(dv_ptr + b_base + sc, mask=m_sc, other=0.0).to(tl.float32)
        rg_c = tl.load(dv_ptr + b_base + SC64 + sc, mask=m_sc & (T > 1), other=0.0)
    for t in tl.range(0, T, num_stages=NS):
        tg = t + T_SHIFT
        rg_n = tl.load(dv_ptr + b_base + tg * SC64 + sc, mask=m_sc & (tg < T), other=0.0)
        tx = t + 2 - T_SHIFT
        rx_n = tl.load(vs_ptr + b_base + tx * SC64 + sc, mask=m_sc & (tx < T), other=0.0)
        g_c = rg_c.to(tl.float32)
        g_n = rg_n.to(tl.float32)
        if T_SHIFT == 1:
            g_t = g_c                      # dv[t]
            acc = tl.fma(g_m, w2, tl.fma(g_n, w0, g_c * w1))
        else:
            g_t = g_m                      # dv[t]
            acc = tl.fma(g_n, w0, tl.fma(g_c, w1, g_m * w2))
        tl.store(dvs_ptr + b_base + t * SC64 + sc, acc.to(dvs_ptr.dtype.element_ty), mask=m_sc)
        x_b = rx_b.to(tl.float32)
        a0 += x_a * g_t
        a1 += x_b * g_t
        a2 += rx_n.to(tl.float32) * g_t
        g_m = g_c
        rg_c = rg_n
        x_a = x_b
        rx_b = rx_n
    row = pid_b * n_sb + pid_s
    base = row * (3 * C64)
    tl.store(dwv_part_ptr + base + 0 * C64 + c_offs, tl.sum(a0, axis=0), mask=cm)
    tl.store(dwv_part_ptr + base + 1 * C64 + c_offs, tl.sum(a1, axis=0), mask=cm)
    tl.store(dwv_part_ptr + base + 2 * C64 + c_offs, tl.sum(a2, axis=0), mask=cm)


LAST_COMPILED: dict[str, Any] = {}
DW2D_CFG = {"BLOCK_W": 8, "BLOCK_C": 64, "NS": 6, "num_warps": 4}
QKV_FWD_CFG = {"BLOCK_S": 32, "BLOCK_C": 64, "NS": 4, "num_warps": 4}
QK_BWD_CFG = {"BLOCK_S": 16, "BLOCK_C": 64, "NS": 4, "num_warps": 4}
V_BWD_CFG = {"BLOCK_S": 32, "BLOCK_C": 64, "NS": 5, "num_warps": 4}

_ACT_DTYPES = (torch.bfloat16, torch.float16)
_W_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_GRID_YZ_MAX = 65535
AUDITED_CC = (10, 3)                     # sm_103a: the arch every specialisation was ptxas-audited on


def _aligned(*ts: torch.Tensor) -> bool:
    """Contiguous, materialised (no ZeroTensor / null storage / lazy neg- or conj-view) and 16-byte-aligned operands
    only: keeps launches inside the audited pointer-specialisation set and avoids any staging copy. Data-dependent, so
    the drop-in only evaluates it inside the opaque custom-op bodies."""
    return all(isinstance(t, torch.Tensor) and t.is_contiguous() and not t._is_zerotensor() and not t.is_neg()
               and not t.is_conj() and t.data_ptr() != 0 and t.data_ptr() % 16 == 0 for t in ts)


def _materialize(t: torch.Tensor) -> torch.Tensor:
    """Kernel-ready operand (only ever called inside the opaque custom-op bodies): resolves ZeroTensor / lazy neg- and
    conj-views, makes it contiguous (upstream's `.contiguous()`: a no-op for production operands) and re-allocates the
    rare contiguous-but-misaligned view, so the G26 path -- and its numerics -- never depend on operand strides."""
    if t._is_zerotensor():
        t = torch.zeros(t.shape, dtype=t.dtype, device=t.device)
    t = t.resolve_conj().resolve_neg().contiguous()
    if t.data_ptr() % 16 != 0:
        t = t.clone(memory_format=torch.contiguous_format)
    return t


def _require(ok: bool, what: str) -> None:
    if not ok:
        raise ValueError(f"g26 launcher precondition violated: {what}")


def _check_launch(acts: tuple[torch.Tensor, ...], ws: tuple[torch.Tensor, ...] = (), stats: tuple[torch.Tensor, ...] = ()) -> None:
    """Standalone-launcher guard (the drop-in only calls launchers on gated operands): same device, BF16/FP16 activations
    of one dtype, float weights, FP32 stats, all `_aligned` -- so direct callers can never compile an unaudited
    (unaligned / mixed-dtype) specialisation or read a lazy view's raw storage."""
    dev = acts[0].device
    _require(all(t.is_cuda and t.device == dev for t in acts + ws + stats), "all operands on one CUDA device")
    _require(acts[0].dtype in _ACT_DTYPES and all(t.dtype == acts[0].dtype for t in acts), "BF16/FP16 activations, one dtype")
    _require(all(t.dtype in _W_DTYPES for t in ws), "float weights")
    _require(all(t.dtype == torch.float32 for t in stats), "FP32 stats")
    _require(_aligned(*acts, *ws, *stats), "contiguous, materialised, 16-byte-aligned operands")


def _check_grid(*dims: int) -> None:
    _require(all(1 <= int(d) <= _GRID_YZ_MAX for d in dims), "grid y/z <= 65535")


def dw2d_bwd_fused(qc, kc, vc, dqs, dks, dvs, w2d_3_9_c, cfg: dict | None = None):
    """X = (qc, kc, vc), dY = (dqs, dks, dvs) [B, T, H, W, C]; w2d_3_9_c [3, 9, C] ->
    (dq_proj, dk_proj, dv_proj, dw2_sum [3, 9, C] FP32)."""
    cfg = {**DW2D_CFG, **(cfg or {})}
    B, T, H, W, C = qc.shape
    _check_launch((qc, kc, vc, dqs, dks, dvs), (w2d_3_9_c,))
    _require(all(tuple(t.shape) == (B, T, H, W, C) for t in (kc, vc, dqs, dks, dvs)), "X / dY shapes")
    _require(tuple(w2d_3_9_c.shape) == (3, 9, C) and H * W * C < 2 ** 31, "w2d_3_9_c shape / S*C < 2^31")
    BT = B * T
    _check_grid(3 * BT)
    n_w = triton.cdiv(W, cfg["BLOCK_W"])
    dq_proj, dk_proj, dv_proj = torch.empty_like(qc), torch.empty_like(kc), torch.empty_like(vc)
    part = torch.empty((3, BT, n_w, 9, C), device=qc.device, dtype=torch.float32)
    LAST_COMPILED["dw2d"] = _g26_dw2d_bwd_fused_kernel[(triton.cdiv(C, cfg["BLOCK_C"]) * n_w, 3 * BT)](
        qc, kc, vc, dqs, dks, dvs, w2d_3_9_c, dq_proj, dk_proj, dv_proj, part, BT, H, W, C, n_w,
        BLOCK_W=cfg["BLOCK_W"], BLOCK_C=cfg["BLOCK_C"], NS=cfg["NS"], num_warps=cfg["num_warps"])
    return dq_proj, dk_proj, dv_proj, part.sum(dim=(1, 2))


def dw1d_qkv_fwd(qs, ks, vs, wt_3_3_c, t_shift: int, cfg: dict | None = None):
    """qs/ks/vs [B, T, S, C] (vs may be None) -> (z [B, T, C, S] unnormalised, v_out [B, T, S, C] or None, ql2_part,
    u2_part, n_c)."""
    cfg = {**QKV_FWD_CFG, **(cfg or {})}
    B, T, S, C = qs.shape
    has_v = vs is not None
    _check_launch((qs, ks) + ((vs,) if has_v else ()), (wt_3_3_c,))
    _require(tuple(ks.shape) == (B, T, S, C) and (not has_v or tuple(vs.shape) == (B, T, S, C)), "q/k/v shapes")
    _require(tuple(wt_3_3_c.shape) == (3, 3, C) and int(t_shift) in (1, 2) and S * C < 2 ** 31, "wt / t_shift / S*C")
    n_c = triton.cdiv(C, cfg["BLOCK_C"])
    n_s = triton.cdiv(S, cfg["BLOCK_S"])
    _check_grid(n_s, B)
    z = torch.empty((B, T, C, S), device=qs.device, dtype=qs.dtype)
    v_out = torch.empty_like(vs) if has_v else None
    ql2 = torch.empty((B, T, S, n_c), device=qs.device, dtype=torch.float32)
    u2 = torch.empty((B, T, S, n_c), device=qs.device, dtype=torch.float32)
    LAST_COMPILED["qkv_fwd"] = _g26_dw1d_qkv_fwd_kernel[(n_c, n_s, B)](
        qs, ks, vs if has_v else qs, wt_3_3_c, z, v_out if has_v else z, ql2, u2, T, S, C, n_c,
        T_SHIFT=int(t_shift), HAS_V=has_v, BLOCK_S=cfg["BLOCK_S"], BLOCK_C=cfg["BLOCK_C"], NS=cfg["NS"],
        num_warps=cfg["num_warps"])
    return z, v_out, ql2, u2, n_c


def dw1d_qk_bwd(qs, ks, wt_3_3_c, inw, dz, iq, rs, cr, dotq, t_shift: int, cfg: dict | None = None):
    """qs/ks [B, T, S, C], dz [B, T, C, S], stats [B, T*S] FP32 -> (dqs, dks, dwt_qk [2, 3, C] FP32, d_inw [C] FP32)."""
    cfg = {**QK_BWD_CFG, **(cfg or {})}
    B, T, S, C = qs.shape
    _check_launch((qs, ks, dz), (wt_3_3_c, inw), (iq, rs, cr, dotq))
    _require(tuple(ks.shape) == (B, T, S, C) and tuple(dz.shape) == (B, T, C, S), "q/k/dz shapes")
    _require(all(tuple(t.shape) == (B, T * S) for t in (iq, rs, cr, dotq)), "stats [B, T*S]")
    _require(tuple(wt_3_3_c.shape) == (3, 3, C) and tuple(inw.shape) == (C,) and int(t_shift) in (1, 2)
             and S * C < 2 ** 31, "wt / inw / t_shift / S*C")
    n_sb = triton.cdiv(S, cfg["BLOCK_S"])
    _check_grid(n_sb, B)
    dqs, dks = torch.empty_like(qs), torch.empty_like(ks)
    dwt = torch.empty((B * n_sb, 2, 3, C), device=qs.device, dtype=torch.float32)
    dinw = torch.empty((B * n_sb, C), device=qs.device, dtype=torch.float32)
    LAST_COMPILED["qk_bwd"] = _g26_dw1d_qk_bwd_kernel[(triton.cdiv(C, cfg["BLOCK_C"]), n_sb, B)](
        qs, ks, wt_3_3_c, inw, dz, iq, rs, cr, dotq, dqs, dks, dwt, dinw, T, S, C, n_sb,
        T_SHIFT=int(t_shift), BLOCK_S=cfg["BLOCK_S"], BLOCK_C=cfg["BLOCK_C"], NS=cfg["NS"], num_warps=cfg["num_warps"])
    return dqs, dks, dwt.sum(dim=0), dinw.sum(dim=0)


def dw1d_v_bwd(vs, dv, wv_3_c, t_shift: int, cfg: dict | None = None):
    """vs/dv [B, T, S, C], wv_3_c [3, C] -> (dvs, dwt_v [3, C] FP32)."""
    cfg = {**V_BWD_CFG, **(cfg or {})}
    B, T, S, C = vs.shape
    _check_launch((vs, dv), (wv_3_c,))
    _require(tuple(dv.shape) == (B, T, S, C) and tuple(wv_3_c.shape) == (3, C) and int(t_shift) in (1, 2)
             and S * C < 2 ** 31, "dv / wv / t_shift / S*C")
    n_sb = triton.cdiv(S, cfg["BLOCK_S"])
    _check_grid(n_sb, B)
    dvs = torch.empty_like(vs)
    part = torch.empty((B * n_sb, 3, C), device=vs.device, dtype=torch.float32)
    LAST_COMPILED["v_bwd"] = _g26_dw1d_v_bwd_kernel[(triton.cdiv(C, cfg["BLOCK_C"]), n_sb, B)](
        vs, dv, wv_3_c, dvs, part, T, S, C, n_sb,
        T_SHIFT=int(t_shift), BLOCK_S=cfg["BLOCK_S"], BLOCK_C=cfg["BLOCK_C"], NS=cfg["NS"],
        num_warps=cfg["num_warps"])
    return dvs, part.sum(dim=0)


# =============================================================================
# Drop-in: swap the bodies of the G1 saved-path custom ops `walnut_g1::pre_fft_btchw_saved_{fwd,bwd}_v1`
# (`hyena_a_to_h_and_seam_fusions._impl_pre_fft_btchw_saved_{fwd,bwd}`, looked up by name at every op call). The custom
# ops themselves -- schema, register_fake, autograd, AutocastCUDA impls -- stay upstream's, so torch.compile / DDP see
# exactly the same opaque ops (no retrace, no recompile). Ineligible calls run the original body unchanged.
# =============================================================================

G26_STATS: dict[str, int] = {}


def _stat(name: str) -> None:
    G26_STATS[name] = G26_STATS.get(name, 0) + 1


def eligible_meta(shape: tuple[int, ...], dtype: torch.dtype, same_qkv: bool, w_numels: tuple[int, int, int],
                  w_dtypes: tuple[torch.dtype, torch.dtype], cc: tuple[int, int],
                  inw_shape: tuple[int, ...] | None = None, inw_dtype: torch.dtype = torch.float32) -> bool:
    """Pure shape/dtype rule of the audited specialisation set:
      * BF16/FP16 [B, T, H, W, C] activations (q/k/v identical shape + dtype);
      * C % 64 == 0 and 64 <= C <= 8192 (whole BLOCK_C tiles; in-norm NC_PAD <= 128), H * W % 32 == 0, W % 8 == 0;
      * S * C < 2^31 (int32 in-slice offsets), B * T * S < 2^31 (stat rows), 3 * B * T <= 65535 (dw2d / in-norm grid
        dims), S // 16 <= 65535 (dw1d grid.y);
      * w_2d / w_t numels 27C / 9C of one float dtype, in_norm_w of shape (C,) and float dtype;
      * compute capability == AUDITED_CC (sm_103a)."""
    if len(shape) != 5 or dtype not in _ACT_DTYPES or not same_qkv:
        return False
    B, T, H, W, C = (int(x) for x in shape)
    S = H * W
    if min(B, T, H, W, C) < 1 or C % 64 or C > 8192 or S % 32 or W % 8:
        return False
    if S * C >= 2 ** 31 or B * T * S >= 2 ** 31 or 3 * B * T > _GRID_YZ_MAX or S // 16 > _GRID_YZ_MAX:
        return False
    if tuple(int(n) for n in w_numels) != (27 * C, 9 * C, C):
        return False
    if w_dtypes[0] not in _W_DTYPES or w_dtypes[1] != w_dtypes[0] or inw_dtype not in _W_DTYPES:
        return False
    if inw_shape is not None and tuple(int(x) for x in inw_shape) != (C,):
        return False
    return tuple(int(x) for x in cc) == AUDITED_CC


def eligible(q_proj: torch.Tensor, k_proj: torch.Tensor, v_proj: torch.Tensor, w_2d: torch.Tensor, w_t: torch.Tensor,
             in_norm_w: torch.Tensor) -> bool:
    """Metadata-only gate (see `eligible_meta`); all operands CUDA tensors on one device."""
    ts = (q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w)
    if not all(isinstance(t, torch.Tensor) and t.is_cuda for t in ts) or any(t.device != q_proj.device for t in ts):
        return False
    same = k_proj.shape == q_proj.shape == v_proj.shape and k_proj.dtype == q_proj.dtype == v_proj.dtype
    return eligible_meta(tuple(q_proj.shape), q_proj.dtype, same, (w_2d.numel(), w_t.numel(), in_norm_w.numel()),
                         (w_2d.dtype, w_t.dtype), torch.cuda.get_device_capability(q_proj.device),
                         tuple(in_norm_w.shape), in_norm_w.dtype)


def _bwd_saved_ok(q_proj, z_btchw, inv_ql2, rstd, qs_saved, ks_saved, vs_saved, dz_btchw, dv_blh) -> bool:
    """Metadata of every saved / incoming backward tensor: same device, exact shapes, activation dtype (FP32 stats)."""
    B, T, H, W, C = q_proj.shape
    dev, dt = q_proj.device, q_proj.dtype
    acts = ((z_btchw, (B, T, C, H, W)), (dz_btchw, (B, T, C, H, W)), (dv_blh, (B, T, H, W, C)),
            (qs_saved, (B, T, H, W, C)), (ks_saved, (B, T, H, W, C)), (vs_saved, (B, T, H, W, C)))
    stats = ((inv_ql2, (B, T, H * W)), (rstd, (B, T, H * W)))
    return (all(isinstance(t, torch.Tensor) and t.device == dev and t.dtype == dt and tuple(t.shape) == s for t, s in acts)
            and all(isinstance(t, torch.Tensor) and t.device == dev and t.dtype == torch.float32 and tuple(t.shape) == s
                    for t, s in stats))


def _w2d_3_9_c(w_2d: torch.Tensor, C: int) -> torch.Tensor:
    return w_2d.contiguous().view(3, C, 9).transpose(1, 2).contiguous()


def _wt_3_3_c(w_t: torch.Tensor, C: int) -> torch.Tensor:
    return w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()


def g26_pre_fft_btchw_saved_fwd(orig: Any, q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal,
                                save_qkv_spatial):
    """Same contract as `_impl_pre_fft_btchw_saved_fwd`: upstream spatial dw2d (SIGN=1), then ONE fused rolling
    dw1d_t(q, k, v) + q*silu(k) kernel (bitwise-equal v_blh / pre-norm z), then upstream in-norm. Every metadata-eligible
    call takes this path; odd layouts are materialised in here (like upstream's `.contiguous()`)."""
    if not eligible(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w):
        _stat("fwd_fallback")
        return orig(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal, save_qkv_spatial)
    from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as so

    q3 = so._get_q3_shared()
    B, T, H, W, C = q_proj.shape
    S, BT = H * W, B * T
    t_shift = 2 if causal_temporal else 1
    qc, kc, vc, in_norm_w = (_materialize(t) for t in (q_proj, k_proj, v_proj, in_norm_w))
    w2d_3_9_c = _w2d_3_9_c(_materialize(w_2d), C)
    wt_3_3_c = _wt_3_3_c(_materialize(w_t), C)
    qs, ks, vs = torch.empty_like(qc), torch.empty_like(kc), torch.empty_like(vc)
    BH_2D, BW_2D, BC_2D = (32 if H >= 32 else 16), 16, 128
    nw_2d, nh_2d = triton.cdiv(W, BW_2D), triton.cdiv(H, BH_2D)
    q3["dw2d_3stream"][(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        qc, kc, vc, w2d_3_9_c, qs, ks, vs, BT, H, W, C, nw_2d,
        SIGN=1, BLOCK_H=BH_2D, BLOCK_W=BW_2D, BLOCK_C=BC_2D, NS=4, num_warps=4)
    z, v_out, ql2, u2, n_c = dw1d_qkv_fwd(qs.view(B, T, S, C), ks.view(B, T, S, C), vs.view(B, T, S, C), wt_3_3_c,
                                         t_shift)
    inv_ql2 = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)
    rstd = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)
    q3["in_norm_bhl"][(triton.cdiv(S, 32), BT)](
        z.view(BT, C, S), ql2.view(BT, S, n_c), u2.view(BT, S, n_c), in_norm_w, inv_ql2.view(BT, S),
        rstd.view(BT, S), C, S, n_c, NC_PAD=max(16, triton.next_power_of_2(n_c)), eps=float(eps),
        BLOCK_N=32, BLOCK_C=64, num_warps=2)
    _stat(f"fwd_ts{t_shift}")
    z_btchw, v_blh = z.view(B, T, C, H, W), v_out.view(B, T, H, W, C)
    if save_qkv_spatial:
        return z_btchw, v_blh, inv_ql2, rstd, qs, ks, vs
    # three DISTINCT empty outputs (custom_op outputs must not alias each other)
    return (z_btchw, v_blh, inv_ql2, rstd, torch.empty((0,), device=qc.device, dtype=qc.dtype),
            torch.empty((0,), device=qc.device, dtype=qc.dtype), torch.empty((0,), device=qc.device, dtype=qc.dtype))


def g26_pre_fft_btchw_saved_bwd(orig: Any, q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd,
                                qs_saved, ks_saved, vs_saved, has_saved_qkv, dz_btchw, dv_blh, eps, causal_temporal):
    """Same contract as `_impl_pre_fft_btchw_saved_bwd` (saved-spatial path): upstream crms, then the rolling qk
    gate+dw1d_t bwd (bitwise dq/dk vs G12), rolling v dw1d_t bwd (bitwise dvs) and ONE fused spatial dw2d dgrad+wgrad
    pass (bitwise dX); FP32 weight-gradient partials reduced in a fixed order (0 atomics in the G26 kernels)."""
    args = (q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd, qs_saved, ks_saved, vs_saved,
            has_saved_qkv, dz_btchw, dv_blh, eps, causal_temporal)
    if not (has_saved_qkv and eligible(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w)
            and _bwd_saved_ok(q_proj, z_btchw, inv_ql2, rstd, qs_saved, ks_saved, vs_saved, dz_btchw, dv_blh)):
        _stat("bwd_fallback")
        return orig(*args)
    from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as so

    q3 = so._get_q3_shared()
    B, T, H, W, C = q_proj.shape
    S, BT = H * W, B * T
    t_shift = 2 if causal_temporal else 1
    w_shape_2d, w_shape_t, inw_meta = w_2d, w_t, in_norm_w             # output metadata (view_as / dtype) sources
    (q_proj, k_proj, v_proj, in_norm_w, z_btchw, dz_btchw, dv_blh, qs_saved, ks_saved, vs_saved, inv_ql2,
     rstd) = (_materialize(t) for t in (q_proj, k_proj, v_proj, in_norm_w, z_btchw, dz_btchw, dv_blh, qs_saved,
                                        ks_saved, vs_saved, inv_ql2, rstd))
    wt_3_3_c = _wt_3_3_c(_materialize(w_t), C)
    crms = torch.empty((B, T, S), device=q_proj.device, dtype=torch.float32)
    dotq = torch.empty((B, T, S), device=q_proj.device, dtype=torch.float32)
    q3["crms_bhl"][(triton.cdiv(S, 32), BT)](
        z_btchw.view(BT, C, S), dz_btchw.view(BT, C, S), inv_ql2.view(BT, S), rstd.view(BT, S), crms.view(BT, S),
        dotq.view(BT, S), C, S, eps=float(eps), BLOCK_N=32, BLOCK_C=64, num_warps=2)
    dqs, dks, dwt_qk, d_inw = dw1d_qk_bwd(qs_saved.view(B, T, S, C), ks_saved.view(B, T, S, C), wt_3_3_c, in_norm_w,
                                          dz_btchw.view(B, T, C, S), inv_ql2.view(B, T * S), rstd.view(B, T * S),
                                          crms.view(B, T * S), dotq.view(B, T * S), t_shift)
    del crms, dotq
    dvs, dwt_v = dw1d_v_bwd(vs_saved.view(B, T, S, C), dv_blh.view(B, T, S, C), wt_3_3_c[2], t_shift)
    dq_proj, dk_proj, dv_proj, dw2 = dw2d_bwd_fused(q_proj, k_proj, v_proj, dqs.view(B, T, H, W, C),
                                                    dks.view(B, T, H, W, C), dvs.view(B, T, H, W, C),
                                                    _w2d_3_9_c(_materialize(w_2d), C))
    del dqs, dks, dvs
    dw_2d = dw2.transpose(1, 2).contiguous().view(w_shape_2d.shape).to(dtype=w_shape_2d.dtype)
    dw_t = torch.cat((dwt_qk, dwt_v[None]), dim=0).transpose(1, 2).contiguous().view(w_shape_t.shape).to(dtype=w_shape_t.dtype)
    _stat(f"bwd_ts{t_shift}")
    return dq_proj, dk_proj, dv_proj, dw_2d, dw_t, d_inw.view(inw_meta.shape).to(dtype=inw_meta.dtype)


class _G26ImplShim:
    """Callable stand-in for an upstream impl function: active -> the G26 body (which itself falls back to `orig` for
    ineligible calls), inactive -> `orig` (pass-through, e.g. while buried under a later wrapper)."""

    def __init__(self, name: str, orig: Any, new: Any):
        self.name = name
        self.orig = orig
        self.new = new
        self.active = True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.active and not kwargs:                 # the op bodies call the impls positionally
            return self.new(self.orig, *args)
        return self.orig(*args, **kwargs)

    def __copy__(self) -> "_G26ImplShim":       # process-wide singleton: copies alias the live shim
        return self

    def __deepcopy__(self, memo: dict) -> "_G26ImplShim":
        return self


_PARTS = ("fwd", "bwd")
_IMPLS = {"fwd": ("_impl_pre_fft_btchw_saved_fwd", g26_pre_fft_btchw_saved_fwd),
          "bwd": ("_impl_pre_fft_btchw_saved_bwd", g26_pre_fft_btchw_saved_bwd)}
_LOCK = threading.RLock()
# shims: part -> live shim; buried: part -> the foreign object found on top of our (deactivated) shim at release time
_STATE: dict[str, Any] = {"refs": 0, "parts": (), "shims": {}, "buried": {}, "epoch": 0, "live_tokens": set()}


def _haf() -> Any:
    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as haf

    return haf


def _norm_parts(parts: Any) -> tuple[str, ...]:
    names = tuple(parts) if not isinstance(parts, str) else (parts,)
    if not names or any(p not in _PARTS for p in names):
        raise ValueError(f"parts must be a non-empty subset of {_PARTS}, got {parts!r}")
    return tuple(p for p in _PARTS if p in names)


def patch_g26_hyena_prefft(model: Any = None, parts: tuple[str, ...] = _PARTS) -> dict[str, Any]:
    """Install the G26-B bodies (process-wide, refcounted). Nested installs must request the same `parts` (else
    ValueError, nothing changes). Atomic: attribute preflight, then commit with rollback on any error. Buried-safe: if an
    earlier release left our inactive shim under a foreign wrapper that is STILL on top, the shim is re-activated in
    place; if the attribute is our shim / the original, the shim is (re)installed; anything else is wrapped by a fresh
    shim (the detached old shim stays an inactive pass-through wherever it still is)."""
    with _LOCK:
        names = _norm_parts(parts)
        if _STATE["refs"] > 0:
            if names != _STATE["parts"]:
                raise ValueError(f"G26-B already installed with parts={_STATE['parts']}, requested {names}")
            _STATE["refs"] += 1
            return _report()
        haf = _haf()
        cur = {p: getattr(haf, _IMPLS[p][0]) for p in names}           # preflight: AttributeError -> nothing changed
        assert all(callable(c) for c in cur.values()), "impl attributes must be callable"
        undo: list[tuple[str, Any, Any, bool, Any]] = []               # (attr, old_value, shim, shim_was_active, old_state)
        try:
            for part in names:
                attr, new = _IMPLS[part]
                old_shim = _STATE["shims"].get(part)
                c = cur[part]
                undo.append((attr, c, old_shim, bool(old_shim.active) if old_shim else False, _STATE["buried"].get(part)))
                if old_shim is not None and (c is old_shim or c is _STATE["buried"].get(part)):
                    shim = old_shim                                    # our shim on top, or still buried in place
                elif old_shim is not None and c is old_shim.orig:
                    shim = old_shim
                    setattr(haf, attr, shim)
                elif isinstance(c, _G26ImplShim):
                    shim = c
                else:
                    shim = _G26ImplShim(part, c, new)
                    setattr(haf, attr, shim)
                shim.active = True
                _STATE["shims"][part] = shim
                _STATE["buried"].pop(part, None)
        except BaseException:
            for attr, old_value, old_shim, was_active, old_buried in reversed(undo):
                part = "fwd" if attr == _IMPLS["fwd"][0] else "bwd"
                live = _STATE["shims"].get(part)
                if live is not None and live is not old_shim:
                    live.active = False
                setattr(haf, attr, old_value)
                if old_shim is not None:
                    old_shim.active = was_active
                    _STATE["shims"][part] = old_shim
                else:
                    _STATE["shims"].pop(part, None)
                if old_buried is not None:
                    _STATE["buried"][part] = old_buried
            raise
        _STATE["parts"] = names
        _STATE["refs"] = 1
        return _report()


def _report() -> dict[str, Any]:
    return {"refs": _STATE["refs"], "parts": list(_STATE["parts"]), "epoch": _STATE["epoch"],
            "cfg": {"dw2d": dict(DW2D_CFG), "qkv_fwd": dict(QKV_FWD_CFG), "qk_bwd": dict(QK_BWD_CFG),
                    "v_bwd": dict(V_BWD_CFG)}}


def unpatch_g26_hyena_prefft(model: Any = None) -> dict[str, Any]:
    """Drop one reference; at zero, first deactivate EVERY shim (so nothing stays live even if restoring an attribute
    fails), then restore attributes still pointing at our shims and remember foreign wrappers burying the others."""
    with _LOCK:
        if _STATE["refs"] == 0:
            return {"refs": 0, "restored": 0, "buried": 0}
        if _STATE["refs"] > 1:
            _STATE["refs"] -= 1
            return {"refs": _STATE["refs"], "restored": 0, "buried": 0}
        shims = {p: _STATE["shims"].get(p) for p in _STATE["parts"]}
        for shim in shims.values():
            if shim is not None:
                shim.active = False
        _STATE["refs"] = 0
        _STATE["epoch"] += 1                       # handles of the released epoch become inert
        _STATE["live_tokens"].clear()
        restored = buried = 0
        haf = _haf()
        try:
            for part, shim in shims.items():
                if shim is None:
                    continue
                attr = _IMPLS[part][0]
                cur = getattr(haf, attr, None)
                if cur is shim:
                    setattr(haf, attr, shim.orig)
                    restored += 1
                    _STATE["shims"].pop(part, None)
                    _STATE["buried"].pop(part, None)
                else:
                    _STATE["buried"][part] = cur
                    buried += 1
        finally:
            _STATE["parts"] = ()
        return {"refs": 0, "restored": restored, "buried": buried}


class G26BHandle:
    """Single-release, epoch-stamped, `copy`/`deepcopy`-safe handle / context manager returned by `install_g26b`
    (copies carry no release token, so only the original handle can drop its reference, exactly once)."""

    def __init__(self, report: dict[str, Any], *, _token: object | None = None) -> None:
        self.report = report
        self._epoch = int(report["epoch"])
        self._token = _token

    def uninstall(self) -> int:
        with _LOCK:
            tok, self._token = self._token, None
            if tok is None or _STATE["refs"] <= 0 or self._epoch != int(_STATE["epoch"]) \
                    or tok not in _STATE["live_tokens"]:
                return int(_STATE["refs"])
            _STATE["live_tokens"].discard(tok)
            return int(unpatch_g26_hyena_prefft()["refs"])

    def __copy__(self) -> "G26BHandle":
        return G26BHandle(copy.deepcopy(self.report), _token=None)

    def __deepcopy__(self, memo: dict[int, Any]) -> "G26BHandle":
        return G26BHandle(copy.deepcopy(self.report, memo), _token=None)

    def __enter__(self) -> "G26BHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.uninstall()


def install_g26b(model: Any = None, parts: tuple[str, ...] = _PARTS) -> G26BHandle:
    """Preferred entry point: `with install_g26b(): ...` or `h = install_g26b(); ...; h.uninstall()`."""
    with _LOCK:
        rep = patch_g26_hyena_prefft(model, parts)
        tok = object()
        _STATE["live_tokens"].add(tok)
        return G26BHandle(rep, _token=tok)


def reset_g26_stats() -> None:
    G26_STATS.clear()


__all__ = ["AUDITED_CC", "G26BHandle", "G26_STATS", "install_g26b", "reset_g26_stats", "dw1d_qk_bwd", "dw1d_qkv_fwd",
           "dw1d_v_bwd", "dw2d_bwd_fused", "eligible", "eligible_meta", "files_sha256", "g26_pre_fft_btchw_saved_bwd",
           "g26_pre_fft_btchw_saved_fwd", "patch_g26_hyena_prefft", "unpatch_g26_hyena_prefft"]
