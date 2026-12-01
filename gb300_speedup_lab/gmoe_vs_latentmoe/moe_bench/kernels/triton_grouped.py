"""Triton grouped-GEMM kernels with fused row-gather and SwiGLU epilogues (sm_100/sm_103: tl.dot -> tcgen05).

Tile scheduling is fully device-side: tile p maps to expert ``e = searchsorted(tile_offs, p, right)`` and row
start ``offs_prev[e] + (p - tile_offs_prev[e]) * BM``; the grid is the static upper bound
``cdiv(R, BM) + E`` so no host sync / CUDA-graph safe.  Invalid tiles exit immediately.

Kernels
  gather_fc1_swiglu : H = X[src] @ W1_e^T  (+ A = silu(Hg) * Hu)          fwd fc1 (saves H, writes A)
  gather_dau_dswiglu: dAu = dY[src] @ W2_e ; fused SwiGLU-bwd epilogue    bwd fc2-dgrad
                      -> dH, Aw = g*A, dgate partials (per F-chunk, summed deterministically)
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


SMEM_CAP = 99 * 1024  # AGENTS.md cap
# F <= 256: one program per row tile covers all of F (triton_fullf.py). Measured on GB300 (T128 GMoE shape):
# fc1 chunked 0.566 ms vs full 0.733 ms; dau chunked 1.273 ms vs full 0.985 ms.
FULL_F_FC1 = False
FULL_F_DAU = True


def _cfgs(bks, warps, stages, bns=(None,), smem_fn=None):
    out = []
    for bk in bks:
        for bn in bns:
            for w in warps:
                for st in stages:
                    kw = dict(BK=bk) if bn is None else dict(BK=bk, BN=bn)
                    if smem_fn is not None and smem_fn(bk, bn) * st > SMEM_CAP:
                        continue
                    out.append(triton.Config(kw, num_warps=w, num_stages=st))
    return out


@triton.jit
def _tile_map_kernel(offs_ptr, te_ptr, ts_ptr, E, P, BM: tl.constexpr, BLOCK_E: tl.constexpr,
                     BLOCK_J: tl.constexpr):
    """Program e writes expert e's row tiles; also writes one padding (-1) slot. Single launch, no memset."""
    e = tl.program_id(0)
    i = tl.arange(0, BLOCK_E)
    m = i < E
    o = tl.load(offs_ptr + i, mask=m, other=0)
    prev = tl.load(offs_ptr + i - 1, mask=m & (i > 0), other=0)
    tiles = tl.where(m, (o - prev + BM - 1) // BM, 0)
    incl = tl.cumsum(tiles, 0)
    total = tl.sum(tiles, 0)
    sel = i == e
    my_tiles = tl.sum(tl.where(sel, tiles, 0), 0)
    start = tl.sum(tl.where(sel, incl, 0), 0) - my_tiles
    row0 = tl.sum(tl.where(sel, prev, 0), 0)
    for j0 in range(0, my_tiles, BLOCK_J):
        j = j0 + tl.arange(0, BLOCK_J)
        jm = j < my_tiles
        tl.store(te_ptr + start + j, tl.zeros([BLOCK_J], dtype=tl.int32) + e, mask=jm)
        tl.store(ts_ptr + start + j, (row0 + j * BM).to(tl.int32), mask=jm)
    pad = total + e
    if pad < P:
        tl.store(te_ptr + pad, -1)
        tl.store(ts_ptr + pad, 0)


def build_tile_map(offs: torch.Tensor, r: int, bm: int):
    """Device-only tile map. Returns (tile_e int32 [P], tile_s int32 [P]) with tile_e = -1 for padding tiles.

    P = cdiv(R, bm) + E is a static upper bound on sum_e cdiv(count_e, bm), so the padding count is <= E."""
    e = offs.numel()
    p = triton.cdiv(r, bm) + e
    # -1 prefill: robust even for partial routes (offs[-1] < r) where padding could exceed E slots
    te = torch.full((p,), -1, device=offs.device, dtype=torch.int32)
    ts = torch.zeros(p, device=offs.device, dtype=torch.int32)
    if offs.is_cuda and e <= 8192:
        _tile_map_kernel[(e,)](offs, te, ts, e, p, BM=bm, BLOCK_E=triton.next_power_of_2(e), BLOCK_J=128,
                               num_warps=4)
        return te, ts
    return build_tile_map_torch(offs, r, bm)


def build_tile_map_torch(offs: torch.Tensor, r: int, bm: int):
    e = offs.numel()
    p = triton.cdiv(r, bm) + e
    counts = torch.diff(offs, prepend=offs.new_zeros(1))
    tiles = (counts + bm - 1) // bm
    tile_offs = torch.cumsum(tiles, 0, dtype=torch.int32)
    pid = torch.arange(p, device=offs.device, dtype=torch.int32)
    te = torch.searchsorted(tile_offs, pid, right=True).to(torch.int32)
    valid = te < e
    te_c = te.clamp_max(e - 1).long()
    prev_tiles = (tile_offs - tiles)[te_c]
    prev_rows = (offs - counts)[te_c]
    ts = (prev_rows + (pid - prev_tiles) * bm).to(torch.int32)
    te = torch.where(valid, te, torch.full_like(te, -1))
    ts = torch.where(valid, ts, torch.zeros_like(ts))
    return te, ts


# 8 warps only: BM=128 x BN=64 tiles with 2-3 live fp32 tiles in the epilogue spill at 4 warps
@triton.autotune(configs=_cfgs((32, 64), (8,), (2, 3, 4), smem_fn=lambda bk, bn: bk * (128 * 2 + 2 * 64 * 2)),
                 key=["D", "Fdim", "ACT"])
@triton.jit
def _gather_fc1_swiglu_kernel(x_ptr, src_ptr, w1_ptr, offs_ptr, te_ptr, ts_ptr, h_ptr, a_ptr,
                              D, Fdim, stride_x, stride_w1e, stride_h, stride_a,
                              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                              GATHER: tl.constexpr, SAVE_H: tl.constexpr, ACT: tl.constexpr):
    # ACT: 0 = SwiGLU (W1 rows [gate | up], H has 2F cols), 1 = ReLU^2 (H has F cols)
    # 1D grid, N-chunk fastest: all N-chunks of one row tile run back-to-back -> gathered rows hit L2
    nch = tl.cdiv(Fdim, BN)
    pid = tl.program_id(0)
    pid_m = pid // nch
    pid_n = pid % nch
    e = tl.load(te_ptr + pid_m)
    if e < 0:
        return
    r0 = tl.load(ts_ptr + pid_m)
    r1 = tl.load(offs_ptr + e)
    rows = r0 + tl.arange(0, BM)
    rm = rows < r1
    if GATHER:
        src = tl.load(src_ptr + rows, mask=rm, other=0).to(tl.int64)
    else:
        src = rows.to(tl.int64)
    n = pid_n * BN + tl.arange(0, BN)
    nm = n < Fdim
    wbase = w1_ptr + e.to(tl.int64) * stride_w1e
    accg = tl.zeros([BM, BN], dtype=tl.float32)
    accu = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, D, BK):
        kk = k0 + tl.arange(0, BK)
        km = kk < D
        xa = tl.load(x_ptr + src[:, None] * stride_x + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0)
        wg = tl.load(wbase + n[None, :] * D + kk[:, None], mask=km[:, None] & nm[None, :], other=0.0)
        accg = tl.dot(xa, wg, accg)
        if ACT == 0:
            wu = tl.load(wbase + (n + Fdim)[None, :] * D + kk[:, None], mask=km[:, None] & nm[None, :], other=0.0)
            accu = tl.dot(xa, wu, accu)
    om = rm[:, None] & nm[None, :]
    rows64 = rows.to(tl.int64)
    hg = accg.to(h_ptr.dtype.element_ty)
    hu = accu.to(h_ptr.dtype.element_ty)
    if SAVE_H:
        hp = h_ptr + rows64[:, None] * stride_h + n[None, :]
        tl.store(hp, hg, mask=om)
        if ACT == 0:
            tl.store(hp + Fdim, hu, mask=om)
    # activation from the *rounded* H so forward A matches the backward recompute bit-for-bit
    g = hg.to(tl.float32)
    if ACT == 0:
        u = hu.to(tl.float32)
        a = g * tl.sigmoid(g) * u
    else:
        rl = tl.where(g != g, g, tl.maximum(g, 0.0))  # relu that propagates NaN
        a = rl * rl
    tl.store(a_ptr + rows64[:, None] * stride_a + n[None, :], a.to(a_ptr.dtype.element_ty), mask=om)


@triton.autotune(configs=_cfgs((32, 64), (8,), (2, 3, 4), smem_fn=lambda bk, bn: bk * (128 * 2 + 64 * 2)),
                 key=["Dout", "Fdim", "ACT"])
@triton.jit
def _gather_dau_dswiglu_kernel(dy_ptr, src_ptr, w2_ptr, offs_ptr, te_ptr, ts_ptr, h_ptr, gate_ptr,
                               dh_ptr, aw_ptr, dgp_ptr,
                               Dout, Fdim, stride_dy, stride_w2e, stride_h, stride_dh, stride_aw, n_chunks,
                               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GATHER: tl.constexpr,
                               ACT: tl.constexpr):
    """dAu[rows, n] = dY[src[rows]] @ W2_e[:, n]   (W2_e is [Dout, F] row-major) + SwiGLU-bwd epilogue."""
    pid = tl.program_id(0)
    pid_m = pid // n_chunks
    pid_n = pid % n_chunks
    e = tl.load(te_ptr + pid_m)
    if e < 0:
        return
    r0 = tl.load(ts_ptr + pid_m)
    r1 = tl.load(offs_ptr + e)
    rows = r0 + tl.arange(0, BM)
    rm = rows < r1
    if GATHER:
        src = tl.load(src_ptr + rows, mask=rm, other=0).to(tl.int64)
    else:
        src = rows.to(tl.int64)
    n = pid_n * BN + tl.arange(0, BN)
    nm = n < Fdim
    wbase = w2_ptr + e.to(tl.int64) * stride_w2e
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, Dout, BK):
        kk = k0 + tl.arange(0, BK)
        km = kk < Dout
        da = tl.load(dy_ptr + src[:, None] * stride_dy + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0)
        w = tl.load(wbase + kk[:, None] * Fdim + n[None, :], mask=km[:, None] & nm[None, :], other=0.0)
        acc = tl.dot(da, w, acc)
    om = rm[:, None] & nm[None, :]
    rows64 = rows.to(tl.int64)
    hp = h_ptr + rows64[:, None] * stride_h + n[None, :]
    g = tl.load(hp, mask=om, other=0.0).to(tl.float32)
    gr = tl.load(gate_ptr + rows64, mask=rm, other=0.0).to(tl.float32)
    if ACT == 0:
        u = tl.load(hp + Fdim, mask=om, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        silu = g * s
        a = silu * u
    else:
        rl = tl.where(g != g, g, tl.maximum(g, 0.0))  # relu that propagates NaN
        a = rl * rl
    dau = acc
    part = tl.sum(tl.where((a != 0.0) & (dau != 0.0), dau * a, 0.0), axis=1)  # a=0 -> exact 0 (no inf*0)
    tl.store(dgp_ptr + rows64 * n_chunks + pid_n, part, mask=rm)
    da_ = tl.where(gr[:, None] == 0, 0.0, dau * gr[:, None])  # gate=0 -> exact 0 (no inf*0)
    dhp = dh_ptr + rows64[:, None] * stride_dh + n[None, :]
    if ACT == 0:
        fg = u * (s * (1.0 + g * (1.0 - s)))  # da * (u * silu'): zero factor -> exact 0
        dg = tl.where((da_ == 0.0) | (fg == 0.0), 0.0, da_ * fg)
        du = tl.where((da_ == 0.0) | (silu == 0.0), 0.0, da_ * silu)
        tl.store(dhp, dg.to(dh_ptr.dtype.element_ty), mask=om)
        tl.store(dhp + Fdim, du.to(dh_ptr.dtype.element_ty), mask=om)
    else:
        tl.store(dhp, tl.where((g <= 0.0) | (da_ == 0.0), 0.0, da_ * 2.0 * rl).to(dh_ptr.dtype.element_ty), mask=om)
    tl.store(aw_ptr + rows64[:, None] * stride_aw + n[None, :],
             tl.where(gr[:, None] == 0, 0.0, a * gr[:, None]).to(aw_ptr.dtype.element_ty), mask=om)


def _cfg(fdim):
    # fc1 keeps two B tiles (gate+up): BM=128,BN=64,BK=64 -> 32 KiB/stage x 3 stages = 96 KiB SMEM (<= 99 KiB)
    return 128, 64, 64


def gather_fc1_swiglu(x, src, w1, offs, save_h=True, tile_map=None, act=0):
    """x [S,D] bf16, src [R] int (sorted dispatched -> source row), w1 [E,2F|F,D] -> (H [R,2F|F] | None, A [R,F])."""
    r = src.numel()
    e, two_f, d = w1.shape
    f = two_f // 2 if act == 0 else two_f
    a = x.new_empty(r, f)
    h = x.new_empty(r, two_f) if save_h else a
    if r == 0:
        return (h if save_h else None), a
    bm, bn, _ = _cfg(f)
    te, ts = tile_map if tile_map is not None else build_tile_map(offs, r, bm)
    if FULL_F_FC1 and f <= 256:
        from .triton_fullf import fc1_full
        return fc1_full(x, src, w1, offs, (te, ts), save_h, act)
    grid = (te.numel() * triton.cdiv(f, bn),)
    _gather_fc1_swiglu_kernel[grid](x, src, w1, offs, te, ts, h, a, d, f, x.stride(0), w1.stride(0),
                                    h.stride(0), a.stride(0), BM=bm, BN=bn, GATHER=True, SAVE_H=save_h, ACT=act)
    return (h if save_h else None), a


def gather_dau_dswiglu(dy, src, w2, offs, h, gate_r, tile_map=None, act=0):
    """dy [S,Dout], w2 [E,Dout,F], h [R,2F], gate_r [R] fp32 -> (dH [R,2F], Aw [R,F], dgate_r [R] fp32)."""
    r = src.numel()
    e, dout, f = w2.shape
    dh = torch.empty_like(h)
    aw = h.new_empty(r, f)
    if r == 0:
        return dh, aw, torch.zeros(0, device=h.device, dtype=torch.float32)
    bm, _, bk = _cfg(f)
    # full-F holds NCH accumulators live through the epilogue. With the zero-factor guards the SwiGLU epilogue
    # (2 tiles/chunk) spills under ptxas --regAllocOptLevel=2 even at NCH=1-2, so SwiGLU always uses the chunked
    # kernel (also faster at F=192: 0.86 vs 1.13 ms on GB300). ReLU^2 full-F stays 0-spill up to F=256.
    if FULL_F_DAU and f % 64 == 0 and act == 1 and f <= 256:
        from .triton_fullf import dau_full
        return dau_full(dy, src, w2, offs, h, gate_r, tile_map or build_tile_map(offs, r, bm), act)
    bn = 64  # epilogue holds dAu, Hg, Hu, dH, Aw tiles -> BN=128 spills (30 regs) at BM=128
    nch = triton.cdiv(f, bn)
    dgp = torch.zeros(r, nch, device=h.device, dtype=torch.float32)  # rows >= offs[-1] (sentinel) stay 0
    te, ts = tile_map if tile_map is not None else build_tile_map(offs, r, bm)
    _gather_dau_dswiglu_kernel[(te.numel() * nch,)](dy, src, w2, offs, te, ts, h, gate_r, dh, aw, dgp,
                                                    dout, f, dy.stride(0), w2.stride(0), h.stride(0), dh.stride(0),
                                                    aw.stride(0), nch, BM=bm, BN=bn, GATHER=True, ACT=act)
    return dh, aw, dgp.sum(1)


# ----------------------------------------------------------------------------------------------
# Plain row-grouped GEMM (no 1024-group limit, unlike torch._grouped_mm):  out[rows_e] = a[rows_e] @ B_e
#   B_e element (k, n) at b_ptr + e*stride_be + k*stride_bk + n*stride_bn
# ----------------------------------------------------------------------------------------------
@triton.autotune(configs=_cfgs((32, 64), (4, 8), (2, 3, 4), bns=(64, 128),
                               smem_fn=lambda bk, bn: bk * (128 * 2 + bn * 2)), key=["K", "N"])
@triton.jit
def _grouped_rows_kernel(a_ptr, b_ptr, out_ptr, offs_ptr, te_ptr, ts_ptr, K, N,
                         stride_a, stride_be, stride_bk, stride_bn, stride_o,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    nch = tl.cdiv(N, BN)
    pid = tl.program_id(0)
    pid_m = pid // nch
    pid_n = pid % nch
    e = tl.load(te_ptr + pid_m)
    if e < 0:
        return
    r0 = tl.load(ts_ptr + pid_m)
    r1 = tl.load(offs_ptr + e)
    rows = r0 + tl.arange(0, BM)
    rm = rows < r1
    rows64 = rows.to(tl.int64)
    n = pid_n * BN + tl.arange(0, BN)
    nm = n < N
    bbase = b_ptr + e.to(tl.int64) * stride_be
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + tl.arange(0, BK)
        km = kk < K
        a = tl.load(a_ptr + rows64[:, None] * stride_a + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0)
        b = tl.load(bbase + kk[:, None] * stride_bk + n[None, :] * stride_bn, mask=km[:, None] & nm[None, :],
                    other=0.0)
        acc = tl.dot(a, b, acc)
    tl.store(out_ptr + rows64[:, None] * stride_o + n[None, :], acc.to(out_ptr.dtype.element_ty),
             mask=rm[:, None] & nm[None, :])


def grouped_rows(a, b, offs, stride_bk, stride_bn, n_out, k_dim, tile_map=None):
    r = a.shape[0]
    out = a.new_empty(r, n_out)
    if r == 0:
        return out
    bm = 128
    te, ts = tile_map if tile_map is not None else build_tile_map(offs, r, bm)
    _grouped_rows_kernel[lambda meta: (te.numel() * triton.cdiv(n_out, meta["BN"]),)](
        a, b, out, offs, te, ts, k_dim, n_out, a.stride(0), b.stride(0), stride_bk, stride_bn, out.stride(0), BM=bm)
    return out


def fc2_rows(a, w2, offs, tile_map=None):
    """a [R,F] @ w2_e^T -> [R,Dout]   (w2 [E,Dout,F] contiguous)."""
    e, dout, f = w2.shape
    return grouped_rows(a, w2, offs, stride_bk=1, stride_bn=f, n_out=dout, k_dim=f, tile_map=tile_map)


def dgrad_fc1_rows(dh, w1, offs, tile_map=None):
    """dh [R,2F] @ w1_e -> [R,D]   (w1 [E,2F,D] contiguous)."""
    e, two_f, d = w1.shape
    return grouped_rows(dh, w1, offs, stride_bk=d, stride_bn=1, n_out=d, k_dim=two_f, tile_map=tile_map)


# ----------------------------------------------------------------------------------------------
# K-grouped weight-gradient GEMM with optional fused row gather on either operand:
#   dW[e] (M x N) = sum_{r in rows_e} A[ga(r)]^T  B[gb(r)]
# ----------------------------------------------------------------------------------------------
@triton.autotune(configs=_cfgs((32, 64, 128), (4, 8), (2, 3), bns=(64, 128),
                               smem_fn=lambda bk, bn: bk * (128 * 2 + bn * 2)), key=["M", "N", "GA", "GB"])
@triton.jit
def _wgrad_kernel(a_ptr, b_ptr, srca_ptr, srcb_ptr, offs_ptr, out_ptr, M, N, stride_a, stride_b,
                  stride_oe, stride_om, a_rows,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GA: tl.constexpr, GB: tl.constexpr):
    e = tl.program_id(0)
    pid = tl.program_id(1)
    nt_n = tl.cdiv(N, BN)
    pm = pid // nt_n
    pn = pid % nt_n
    r_end = tl.load(offs_ptr + e)
    r_beg = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    mm = m < M
    nm = n < N
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for r0 in range(r_beg, r_end, BK):
        rows = r0 + tl.arange(0, BK)
        rk = rows < r_end
        if GA:
            ra = tl.load(srca_ptr + rows, mask=rk, other=0).to(tl.int64)
            rka = rk & (ra >= 0) & (ra < a_rows)  # src_a >= a_rows marks a dropped row (reads as 0)
        else:
            ra = rows.to(tl.int64)
            rka = rk
        if GB:
            rb = tl.load(srcb_ptr + rows, mask=rk, other=0).to(tl.int64)
        else:
            rb = rows.to(tl.int64)
        at = tl.load(a_ptr + ra[None, :] * stride_a + m[:, None], mask=mm[:, None] & rka[None, :], other=0.0)
        b = tl.load(b_ptr + rb[:, None] * stride_b + n[None, :], mask=rk[:, None] & nm[None, :], other=0.0)
        acc = tl.dot(at, b, acc)
    tl.store(out_ptr + e.to(tl.int64) * stride_oe + m[:, None] * stride_om + n[None, :],
             acc.to(out_ptr.dtype.element_ty), mask=mm[:, None] & nm[None, :])


def wgrad(a, b, offs, e, src_a=None, src_b=None, out_dtype=None):
    """dW [E, M, N] with M = a.shape[1], N = b.shape[1]; rows of a/b optionally gathered via src_a/src_b.
    src_a entries outside [0, a.shape[0]) contribute exact zeros (used to drop gate==0 rows from dW2)."""
    m_dim, n_dim = a.shape[1], b.shape[1]
    out = torch.empty(e, m_dim, n_dim, device=b.device, dtype=out_dtype or b.dtype)
    if e == 0:
        return out
    bm = 128
    dummy = offs
    grid = lambda meta: (e, triton.cdiv(m_dim, bm) * triton.cdiv(n_dim, meta["BN"]))  # noqa: E731
    _wgrad_kernel[grid](a, b, src_a if src_a is not None else dummy, src_b if src_b is not None else dummy, offs,
                        out, m_dim, n_dim, a.stride(0), b.stride(0), out.stride(0), out.stride(1), a.shape[0],
                        BM=bm, GA=src_a is not None, GB=src_b is not None)
    return out
