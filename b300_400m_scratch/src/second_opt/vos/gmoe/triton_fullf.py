"""Full-F fused expert kernels: one program owns a 128-row tile and ALL of F (F <= 4*64), holding up to
4 (ReLU^2) / 8 (SwiGLU) [128 x 64] fp32 accumulators (<= 512 TMEM columns on sm_100/103).

vs the N-chunked kernels in triton_grouped.py:
  * gathered A rows (X for fc1, dY for fc2-dgrad) are loaded ONCE per K-chunk instead of once per F-chunk;
  * the SonicMoE dgate row-dot is completed in-register (no [R, n_chunks] partial buffer + extra reduction).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

SMEM_CAP = 99 * 1024


def _cfgs_full(_unused=None):
    return [triton.Config({"BK": bk}, num_warps=8, num_stages=st) for bk in (32, 64) for st in (2, 3)]


def _prune(configs, named_args, **kw):
    nch = kw.get("NCH", named_args.get("NCH", 4))
    act = kw.get("ACT", named_args.get("ACT", 0))
    nmat = nch * (2 if act == 0 else 1)
    keep = []
    for c in configs:
        bk, st = c.kwargs["BK"], c.num_stages
        if st * (128 * bk * 2 + nmat * bk * 64 * 2) <= SMEM_CAP:
            keep.append(c)
    return keep or configs[:1]


@triton.jit
def _fc1_epi(accg, accu, rows64, om_r, n, Fdim, h_ptr, a_ptr, stride_h, stride_a,
             SAVE_H: tl.constexpr, ACT: tl.constexpr):
    nm = n < Fdim
    om = om_r[:, None] & nm[None, :]
    hg = accg.to(h_ptr.dtype.element_ty)
    if SAVE_H:
        hp = h_ptr + rows64[:, None] * stride_h + n[None, :]
        tl.store(hp, hg, mask=om)
        if ACT == 0:
            tl.store(hp + Fdim, accu.to(h_ptr.dtype.element_ty), mask=om)
    g = hg.to(tl.float32)
    if ACT == 0:
        u = accu.to(h_ptr.dtype.element_ty).to(tl.float32)
        a = g * tl.sigmoid(g) * u
    else:
        rl = tl.where(g != g, g, tl.maximum(g, 0.0))  # relu that propagates NaN
        a = rl * rl
    tl.store(a_ptr + rows64[:, None] * stride_a + n[None, :], a.to(a_ptr.dtype.element_ty), mask=om)


@triton.autotune(configs=_cfgs_full(None), key=["D", "Fdim", "ACT", "NCH"], prune_configs_by={"early_config_prune": _prune})
@triton.jit
def _fc1_full_kernel(x_ptr, src_ptr, w1_ptr, offs_ptr, te_ptr, ts_ptr, h_ptr, a_ptr,
                     D, Fdim, stride_x, stride_w1e, stride_h, stride_a,
                     BM: tl.constexpr, BK: tl.constexpr, NCH: tl.constexpr,
                     SAVE_H: tl.constexpr, ACT: tl.constexpr):
    BN: tl.constexpr = 64
    pid_m = tl.program_id(0)
    e = tl.load(te_ptr + pid_m)
    if e < 0:
        return
    r0 = tl.load(ts_ptr + pid_m)
    r1 = tl.load(offs_ptr + e)
    rows = r0 + tl.arange(0, BM)
    rm = rows < r1
    src = tl.load(src_ptr + rows, mask=rm, other=0).to(tl.int64)
    n = tl.arange(0, BN)
    wbase = w1_ptr + e.to(tl.int64) * stride_w1e
    g0 = tl.zeros([BM, BN], dtype=tl.float32)
    g1 = tl.zeros([BM, BN], dtype=tl.float32)
    g2 = tl.zeros([BM, BN], dtype=tl.float32)
    g3 = tl.zeros([BM, BN], dtype=tl.float32)
    u0 = tl.zeros([BM, BN], dtype=tl.float32)
    u1 = tl.zeros([BM, BN], dtype=tl.float32)
    u2 = tl.zeros([BM, BN], dtype=tl.float32)
    u3 = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, D, BK):
        kk = k0 + tl.arange(0, BK)
        km = kk < D
        xa = tl.load(x_ptr + src[:, None] * stride_x + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0)
        wp = wbase + kk[:, None]
        n0 = n
        g0 = tl.dot(xa, tl.load(wp + n0[None, :] * D, mask=km[:, None] & (n0 < Fdim)[None, :], other=0.0), g0)
        if ACT == 0:
            u0 = tl.dot(xa, tl.load(wp + (n0 + Fdim)[None, :] * D, mask=km[:, None] & (n0 < Fdim)[None, :],
                                    other=0.0), u0)
        if NCH > 1:
            n1 = n + BN
            g1 = tl.dot(xa, tl.load(wp + n1[None, :] * D, mask=km[:, None] & (n1 < Fdim)[None, :], other=0.0), g1)
            if ACT == 0:
                u1 = tl.dot(xa, tl.load(wp + (n1 + Fdim)[None, :] * D, mask=km[:, None] & (n1 < Fdim)[None, :],
                                        other=0.0), u1)
        if NCH > 2:
            n2 = n + 2 * BN
            g2 = tl.dot(xa, tl.load(wp + n2[None, :] * D, mask=km[:, None] & (n2 < Fdim)[None, :], other=0.0), g2)
            if ACT == 0:
                u2 = tl.dot(xa, tl.load(wp + (n2 + Fdim)[None, :] * D, mask=km[:, None] & (n2 < Fdim)[None, :],
                                        other=0.0), u2)
        if NCH > 3:
            n3 = n + 3 * BN
            g3 = tl.dot(xa, tl.load(wp + n3[None, :] * D, mask=km[:, None] & (n3 < Fdim)[None, :], other=0.0), g3)
            if ACT == 0:
                u3 = tl.dot(xa, tl.load(wp + (n3 + Fdim)[None, :] * D, mask=km[:, None] & (n3 < Fdim)[None, :],
                                        other=0.0), u3)
    rows64 = rows.to(tl.int64)
    _fc1_epi(g0, u0, rows64, rm, n, Fdim, h_ptr, a_ptr, stride_h, stride_a, SAVE_H, ACT)
    if NCH > 1:
        _fc1_epi(g1, u1, rows64, rm, n + BN, Fdim, h_ptr, a_ptr, stride_h, stride_a, SAVE_H, ACT)
    if NCH > 2:
        _fc1_epi(g2, u2, rows64, rm, n + 2 * BN, Fdim, h_ptr, a_ptr, stride_h, stride_a, SAVE_H, ACT)
    if NCH > 3:
        _fc1_epi(g3, u3, rows64, rm, n + 3 * BN, Fdim, h_ptr, a_ptr, stride_h, stride_a, SAVE_H, ACT)


@triton.jit
def _dau_epi(acc, rows64, rm, n, Fdim, h_ptr, gr, dh_ptr, aw_ptr, stride_h, stride_dh, stride_aw,
             ACT: tl.constexpr):
    nm = n < Fdim
    om = rm[:, None] & nm[None, :]
    hp = h_ptr + rows64[:, None] * stride_h + n[None, :]
    g = tl.load(hp, mask=om, other=0.0).to(tl.float32)
    dhp = dh_ptr + rows64[:, None] * stride_dh + n[None, :]
    if ACT == 0:
        u = tl.load(hp + Fdim, mask=om, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        silu = g * s
        a = silu * u
        da_ = tl.where(gr[:, None] == 0, 0.0, acc * gr[:, None])  # gate=0 -> exact 0 (no inf*0)
        fg = u * (s * (1.0 + g * (1.0 - s)))  # da * (u * silu'): a zero factor gives exact 0 (no inf*0)
        tl.store(dhp, tl.where((da_ == 0.0) | (fg == 0.0), 0.0, da_ * fg).to(dh_ptr.dtype.element_ty), mask=om)
        tl.store(dhp + Fdim, tl.where((da_ == 0.0) | (silu == 0.0), 0.0, da_ * silu).to(dh_ptr.dtype.element_ty), mask=om)
    else:
        rl = tl.where(g != g, g, tl.maximum(g, 0.0))  # relu that propagates NaN
        a = rl * rl
        da_ = tl.where(gr[:, None] == 0, 0.0, acc * gr[:, None])  # gate=0 -> exact 0 (no inf*0)
        tl.store(dhp, tl.where((g <= 0.0) | (da_ == 0.0), 0.0, da_ * 2.0 * rl).to(dh_ptr.dtype.element_ty), mask=om)
    a = a.to(aw_ptr.dtype.element_ty).to(tl.float32)
    tl.store(aw_ptr + rows64[:, None] * stride_aw + n[None, :],
             tl.where(gr[:, None] == 0, 0.0, a * gr[:, None]).to(aw_ptr.dtype.element_ty), mask=om)
    return tl.sum(tl.where((a != 0.0) & (acc != 0.0), acc * a, 0.0), axis=1)  # a=0 (incl. masked rows/cols) -> exact 0


@triton.autotune(configs=_cfgs_full(None), key=["Dout", "Fdim", "ACT", "NCH"],
                 prune_configs_by={"early_config_prune": _prune})
@triton.jit
def _dau_full_kernel(dy_ptr, src_ptr, w2_ptr, offs_ptr, te_ptr, ts_ptr, h_ptr, gate_ptr, dh_ptr, aw_ptr, dg_ptr,
                     Dout, Fdim, stride_dy, stride_w2e, stride_h, stride_dh, stride_aw,
                     BM: tl.constexpr, BK: tl.constexpr, NCH: tl.constexpr, ACT: tl.constexpr):
    BN: tl.constexpr = 64
    pid_m = tl.program_id(0)
    e = tl.load(te_ptr + pid_m)
    if e < 0:
        return
    r0 = tl.load(ts_ptr + pid_m)
    r1 = tl.load(offs_ptr + e)
    rows = r0 + tl.arange(0, BM)
    rm = rows < r1
    src = tl.load(src_ptr + rows, mask=rm, other=0).to(tl.int64)
    n = tl.arange(0, BN)
    wbase = w2_ptr + e.to(tl.int64) * stride_w2e
    d0 = tl.zeros([BM, BN], dtype=tl.float32)
    d1 = tl.zeros([BM, BN], dtype=tl.float32)
    d2 = tl.zeros([BM, BN], dtype=tl.float32)
    d3 = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, Dout, BK):
        kk = k0 + tl.arange(0, BK)
        km = kk < Dout
        da = tl.load(dy_ptr + src[:, None] * stride_dy + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0)
        wp = wbase + kk[:, None] * Fdim
        d0 = tl.dot(da, tl.load(wp + n[None, :], mask=km[:, None] & (n < Fdim)[None, :], other=0.0), d0)
        if NCH > 1:
            d1 = tl.dot(da, tl.load(wp + (n + BN)[None, :], mask=km[:, None] & ((n + BN) < Fdim)[None, :],
                                    other=0.0), d1)
        if NCH > 2:
            d2 = tl.dot(da, tl.load(wp + (n + 2 * BN)[None, :], mask=km[:, None] & ((n + 2 * BN) < Fdim)[None, :],
                                    other=0.0), d2)
        if NCH > 3:
            d3 = tl.dot(da, tl.load(wp + (n + 3 * BN)[None, :], mask=km[:, None] & ((n + 3 * BN) < Fdim)[None, :],
                                    other=0.0), d3)
    rows64 = rows.to(tl.int64)
    gr = tl.load(gate_ptr + rows64, mask=rm, other=0.0).to(tl.float32)
    dsum = _dau_epi(d0, rows64, rm, n, Fdim, h_ptr, gr, dh_ptr, aw_ptr, stride_h, stride_dh, stride_aw, ACT)
    if NCH > 1:
        dsum += _dau_epi(d1, rows64, rm, n + BN, Fdim, h_ptr, gr, dh_ptr, aw_ptr, stride_h, stride_dh, stride_aw, ACT)
    if NCH > 2:
        dsum += _dau_epi(d2, rows64, rm, n + 2 * BN, Fdim, h_ptr, gr, dh_ptr, aw_ptr, stride_h, stride_dh,
                         stride_aw, ACT)
    if NCH > 3:
        dsum += _dau_epi(d3, rows64, rm, n + 3 * BN, Fdim, h_ptr, gr, dh_ptr, aw_ptr, stride_h, stride_dh,
                         stride_aw, ACT)
    tl.store(dg_ptr + rows64, dsum, mask=rm)


MAX_F = 4 * 64


def fc1_full(x, src, w1, offs, tile_map, save_h, act):
    r = src.numel()
    e, hw, d = w1.shape
    f = hw // 2 if act == 0 else hw
    a = x.new_empty(r, f)
    h = x.new_empty(r, hw) if save_h else a
    if r == 0:
        return (h if save_h else None), a
    te, ts = tile_map
    _fc1_full_kernel[(te.numel(),)](x, src, w1, offs, te, ts, h, a, d, f, x.stride(0), w1.stride(0), h.stride(0),
                                    a.stride(0), BM=128, NCH=triton.cdiv(f, 64), SAVE_H=save_h, ACT=act)
    return (h if save_h else None), a


def dau_full(dy, src, w2, offs, h, gate_r, tile_map, act):
    r = src.numel()
    e, dout, f = w2.shape
    dh = torch.empty_like(h)
    aw = h.new_empty(r, f)
    dg = torch.zeros(r, device=h.device, dtype=torch.float32)  # rows >= offs[-1] (sentinel) stay 0
    if r == 0:
        return dh, aw, dg
    te, ts = tile_map
    _dau_full_kernel[(te.numel(),)](dy, src, w2, offs, te, ts, h, gate_r, dh, aw, dg, dout, f, dy.stride(0),
                                    w2.stride(0), h.stride(0), dh.stride(0), aw.stride(0), BM=128,
                                    NCH=triton.cdiv(f, 64), ACT=act)
    return dh, aw, dg
