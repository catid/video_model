"""Fused routed-expert SwiGLU training op for Blackwell sm_103 (GB300 / B300).

Design (SonicMoE-style IO-aware backward on top of CUTLASS grouped GEMM):

forward
    meta    : stable argsort of flat expert ids -> perm, inv, offs (device only, no host sync)
    gather  : Xs = x[perm // k]                                   [R, Din]   (R = S*k)
    fc1     : H  = grouped_mm(Xs, W1^T, offs)                      [R, 2F]    (saved)
    act     : A  = silu(H_g) * H_u                                 [R, F]     (Triton, not saved)
    fc2     : O  = grouped_mm(A, W2^T, offs)                       [R, Dout]  (not saved)
    combine : out[s] = sum_j gate[s,j] * O[inv[s*k+j]]             [S, Dout]  (Triton, fp32 acc,
              deterministic gather-sum, no atomics)
backward
    dOg     = dout[perm // k]                                      [R, Dout]
    dAu     = grouped_mm(dOg, W2, offs)                            [R, F]
    fused   : A = swiglu(H); dgate_r = <dAu, A>  (SonicMoE dS trick, O never stored)
              dH = dswiglu(gate_r * dAu, H);  Aw = gate_r * A      (one Triton pass)
    dW2     = grouped_mm(dOg^T, Aw, offs)    (K-grouped)            [E, Dout, F]
    dXs     = grouped_mm(dH, W1, offs)                              [R, Din]
    dW1     = grouped_mm(dH^T, Xs, offs)     (K-grouped)            [E, 2F, Din]
    dx[s]   = sum_j dXs[inv[s*k+j]]           (Triton gather-sum)
    dgate   = dgate_r[inv]

Activation memory saved per layer: H (R*2F) + int metadata; independent of expert count.

Non-BF16 inputs (FP32/FP64, used by gradcheck/parity tests) run the same Triton
elementwise kernels with FP64/FP32 math and a per-expert matmul loop in place of
grouped_mm (host sync; test-only path).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

NS = "second_opt"

# "triton": fused gather+fc1+SwiGLU fwd and fused gather+fc2-dgrad+SwiGLU-bwd (triton_grouped.py) for BF16 CUDA;
# "gmm": materialized gathers + CUTLASS F.grouped_mm + separate Triton elementwise kernels.
BACKEND = "triton"
ACT_SWIGLU, ACT_RELU2 = 0, 1
ACTS = {"swiglu": ACT_SWIGLU, "relu2": ACT_RELU2}

# ----------------------------------------------------------------------------
# Triton kernels
# ----------------------------------------------------------------------------


@triton.jit
def _act_fwd_kernel(h_ptr, a_ptr, R, Fdim, stride_h, stride_a,
                    BLOCK_R: tl.constexpr, BLOCK_F: tl.constexpr, F64: tl.constexpr, ACT: tl.constexpr):
    """ACT 0: A = silu(H[:, :F]) * H[:, F:2F];  ACT 1: A = relu(H)^2."""
    pid_r = tl.program_id(0)
    pid_f = tl.program_id(1)
    rows = (pid_r * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
    cols = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
    m = (rows[:, None] < R) & (cols[None, :] < Fdim)
    hp = h_ptr + rows[:, None] * stride_h + cols[None, :]
    if F64:
        g = tl.load(hp, mask=m, other=0.0).to(tl.float64)
    else:
        g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
    if ACT == 0:
        if F64:
            u = tl.load(hp + Fdim, mask=m, other=0.0).to(tl.float64)
            s = 1.0 / (1.0 + tl.exp(-g))
        else:
            u = tl.load(hp + Fdim, mask=m, other=0.0).to(tl.float32)
            s = tl.sigmoid(g)
        a = g * s * u
    else:
        rl = tl.where(g != g, g, tl.maximum(g, 0.0))  # relu that propagates NaN
        a = rl * rl
    tl.store(a_ptr + rows[:, None] * stride_a + cols[None, :], a.to(a_ptr.dtype.element_ty), mask=m)


@triton.jit
def _act_bwd_kernel(h_ptr, dau_ptr, gate_ptr, dh_ptr, aw_ptr, dgate_ptr,
                    R, Fdim, stride_h, stride_dau, stride_dh, stride_aw,
                    BLOCK_R: tl.constexpr, BLOCK_F: tl.constexpr, F64: tl.constexpr, ACT: tl.constexpr):
    """One program owns BLOCK_R full rows (loops over F) so the row-dot is exact & deterministic."""
    pid = tl.program_id(0)
    rows = (pid * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
    rm = rows < R
    if F64:
        gr = tl.load(gate_ptr + rows, mask=rm, other=0.0).to(tl.float64)
        acc = tl.zeros([BLOCK_R], dtype=tl.float64)
    else:
        gr = tl.load(gate_ptr + rows, mask=rm, other=0.0).to(tl.float32)
        acc = tl.zeros([BLOCK_R], dtype=tl.float32)
    for f0 in range(0, Fdim, BLOCK_F):
        cols = f0 + tl.arange(0, BLOCK_F)
        m = rm[:, None] & (cols[None, :] < Fdim)
        hp = h_ptr + rows[:, None] * stride_h + cols[None, :]
        if F64:
            g = tl.load(hp, mask=m, other=0.0).to(tl.float64)
            dau = tl.load(dau_ptr + rows[:, None] * stride_dau + cols[None, :], mask=m, other=0.0).to(tl.float64)
        else:
            g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
            dau = tl.load(dau_ptr + rows[:, None] * stride_dau + cols[None, :], mask=m, other=0.0).to(tl.float32)
        dhp = dh_ptr + rows[:, None] * stride_dh + cols[None, :]
        if ACT == 0:
            if F64:
                u = tl.load(hp + Fdim, mask=m, other=0.0).to(tl.float64)
                s = 1.0 / (1.0 + tl.exp(-g))
            else:
                u = tl.load(hp + Fdim, mask=m, other=0.0).to(tl.float32)
                s = tl.sigmoid(g)
            silu = g * s
            a = silu * u
            a_fwd = a.to(h_ptr.dtype.element_ty).to(tl.float64 if F64 else tl.float32)
            acc += tl.sum(tl.where((a_fwd != 0.0) & (dau != 0.0), dau * a_fwd, 0.0), axis=1)  # a=0 -> exact 0 (no inf*0)
            da = tl.where(gr[:, None] == 0, 0.0, dau * gr[:, None])  # gate=0 -> exact 0 (no inf*0)
            fg = u * (s * (1.0 + g * (1.0 - s)))  # da * (u * silu'): zero factor -> exact 0
            dg = tl.where((da == 0.0) | (fg == 0.0), 0.0, da * fg)
            du = tl.where((da == 0.0) | (silu == 0.0), 0.0, da * silu)
            tl.store(dhp, dg.to(dh_ptr.dtype.element_ty), mask=m)
            tl.store(dhp + Fdim, du.to(dh_ptr.dtype.element_ty), mask=m)
        else:
            rl = tl.where(g != g, g, tl.maximum(g, 0.0))  # relu that propagates NaN
            a = rl * rl
            a_fwd = a.to(h_ptr.dtype.element_ty).to(tl.float64 if F64 else tl.float32)
            acc += tl.sum(tl.where((a_fwd != 0.0) & (dau != 0.0), dau * a_fwd, 0.0), axis=1)  # a=0 -> exact 0 (no inf*0)
            da = tl.where(gr[:, None] == 0, 0.0, dau * gr[:, None])  # gate=0 -> exact 0 (no inf*0)
            tl.store(dhp, tl.where((g <= 0.0) | (da == 0.0), 0.0, da * 2.0 * rl).to(dh_ptr.dtype.element_ty), mask=m)
        tl.store(aw_ptr + rows[:, None] * stride_aw + cols[None, :],
                 tl.where(gr[:, None] == 0, 0.0, a_fwd * gr[:, None]).to(aw_ptr.dtype.element_ty), mask=m)
    tl.store(dgate_ptr + rows, acc.to(dgate_ptr.dtype.element_ty), mask=rm)


@triton.jit
def _combine_kernel(o_ptr, inv_ptr, gate_ptr, out_ptr, offs_ptr, S, D, E, stride_o, stride_out,
                    K: tl.constexpr, HAS_GATE: tl.constexpr, HAS_LIMIT: tl.constexpr,
                    BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr, F64: tl.constexpr,
                    GATE_MASK_ONLY: tl.constexpr = False):
    """out[s, :] = sum_j gate[s, j] * o[inv[s*K + j], :]   (fixed j order -> bitwise deterministic).
    HAS_LIMIT: sorted rows >= offs[E-1] are zero-expert (sentinel idx == E) slots and contribute exactly 0.
    GATE_MASK_ONLY: mask out `gate == 0` rows without scaling live rows (NaN-safe backward `dX` combine)."""
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)
    rows = (pid_s * BLOCK_S + tl.arange(0, BLOCK_S)).to(tl.int64)
    cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    rm = rows < S
    m = rm[:, None] & (cols[None, :] < D)
    if F64:
        acc = tl.zeros([BLOCK_S, BLOCK_D], dtype=tl.float64)
    else:
        acc = tl.zeros([BLOCK_S, BLOCK_D], dtype=tl.float32)
    if HAS_LIMIT:
        nvalid = tl.load(offs_ptr + (E - 1)).to(tl.int64)
    for j in range(K):  # runtime loop (K up to 48 for LatentMoE) - fixed order, deterministic
        src = tl.load(inv_ptr + rows * K + j, mask=rm, other=0).to(tl.int64)
        mj = m
        if HAS_LIMIT:
            mj = m & (src < nvalid)[:, None]
        if HAS_GATE:
            gw = tl.load(gate_ptr + rows * K + j, mask=rm, other=0.0)
            if F64:
                gw = gw.to(tl.float64)
            else:
                gw = gw.to(tl.float32)
            mj = mj & (gw[:, None] != 0.0)
        v = tl.load(o_ptr + src[:, None] * stride_o + cols[None, :], mask=mj, other=0.0)
        if F64:
            v = v.to(tl.float64)
        else:
            v = v.to(tl.float32)
        if HAS_GATE:
            if GATE_MASK_ONLY:
                v = tl.where(mj, v, 0.0)
            else:
                v = tl.where(mj, v * gw[:, None], 0.0)
        acc += v
    tl.store(out_ptr + rows[:, None] * stride_out + cols[None, :], acc.to(out_ptr.dtype.element_ty), mask=m)


def _f64(t):
    return t.dtype == torch.float64


def _ffn_width(two_f: int, act: int) -> int:
    return two_f // 2 if act == ACT_SWIGLU else two_f


def act_fwd(h: torch.Tensor, act: int = 0) -> torch.Tensor:
    r, hw = h.shape
    f = _ffn_width(hw, act)
    a = h.new_empty(r, f)
    if r == 0 or f == 0:
        return a
    BR, BF = 16, 128
    _act_fwd_kernel[(triton.cdiv(r, BR), triton.cdiv(f, BF))](
        h, a, r, f, h.stride(0), a.stride(0), BLOCK_R=BR, BLOCK_F=BF, F64=_f64(h), ACT=act, num_warps=4)
    return a


def act_bwd(h, dau, gate_r, act: int = 0):
    r, hw = h.shape
    f = _ffn_width(hw, act)
    dh = torch.empty_like(h)
    aw = h.new_empty(r, f)
    dgate = torch.empty(r, device=h.device, dtype=torch.float64 if _f64(h) else torch.float32)
    if r == 0:
        return dh, aw, dgate
    BR = 8 if _f64(h) else 16
    BF = 32 if _f64(h) else 64  # Keeps sm_103a ptxas-blackwell at 0/0/0 B spills under -O3 & RA2
    _act_bwd_kernel[(triton.cdiv(r, BR),)](
        h, dau, gate_r, dh, aw, dgate, r, f, h.stride(0), dau.stride(0), dh.stride(0), aw.stride(0),
        BLOCK_R=BR, BLOCK_F=BF, F64=_f64(h), ACT=act, num_warps=4)
    return dh, aw, dgate


def combine(o: torch.Tensor, inv: torch.Tensor, gate: torch.Tensor | None, s: int, k: int, out_dtype,
            offs: torch.Tensor | None = None, gate_mask_only: bool = False):
    d = o.shape[1]
    out = torch.empty(s, d, device=o.device, dtype=out_dtype)
    if s == 0 or d == 0:
        return out
    if o.shape[0] == 0:
        return out.zero_()
    f64 = _f64(o) or out_dtype == torch.float64
    BS, BD = (8, 64) if f64 else (8, 128)  # max 56 regs & 0/0/0 B sm_103a -O3 spills across aligned & unaligned strides
    has_limit = offs is not None and offs.numel() > 0
    _combine_kernel[(triton.cdiv(s, BS), triton.cdiv(d, BD))](
        o, inv, gate if gate is not None else inv, out, offs if has_limit else inv, s, d,
        offs.numel() if has_limit else 1, o.stride(0), out.stride(0),
        K=k, HAS_GATE=gate is not None, HAS_LIMIT=has_limit, BLOCK_S=BS, BLOCK_D=BD, F64=f64,
        GATE_MASK_ONLY=bool(gate_mask_only), num_warps=4)
    return out


# ----------------------------------------------------------------------------
# Grouped GEMM dispatch (CUTLASS sm100 kernel via torch for BF16; loop fallback otherwise)
# ----------------------------------------------------------------------------


def _use_native(t: torch.Tensor) -> bool:
    return t.is_cuda and t.dtype == torch.bfloat16


def _gmm_rows(a, b_ekn, offs, counts_host=None, out_dtype: torch.dtype | None = None):
    """Row-grouped: out[rows_e] = a[rows_e] @ b_ekn[e]   (a [R,K], b [E,K,N]) -> [R,N]."""
    odt = out_dtype if out_dtype is not None else a.dtype
    if a.shape[0] == 0:
        return a.new_zeros((0, b_ekn.shape[2]), dtype=odt)
    if _use_native(a) and odt == a.dtype:
        return F.grouped_mm(a, b_ekn, offs=offs)
    r, n = a.shape[0], b_ekn.shape[2]
    out = a.new_zeros((r, n), dtype=odt)
    starts = [0] + offs.tolist()
    a_work = a.to(odt) if a.dtype != odt else a
    b_work = b_ekn.to(odt) if b_ekn.dtype != odt else b_ekn
    for e in range(b_ekn.shape[0]):
        s0, s1 = starts[e], starts[e + 1]
        if s1 > s0:
            out[s0:s1] = a_work[s0:s1] @ b_work[e]
    return out


def _gmm_k(a_t, b, offs, e, out_dtype: torch.dtype | None = None):
    """K-grouped (weight grads): out[e] = a_t[:, rows_e] @ b[rows_e]  (a_t [M,R], b [R,N]) -> [E,M,N].

    Always zeros empty expert slices (`offs[ex] <= offs[ex-1]`) because CUDA `F.grouped_mm` uses
    `empty_strided` without zeroing empty groups. Uses direct FP32 Triton `wgrad_exact` when
    `out_dtype == torch.float32` on BF16 CUDA inputs (torch 2.15 `F.grouped_mm` cannot emit FP32
    from BF16 operands).
    """
    odt = out_dtype if out_dtype is not None else b.dtype
    if e == 0:
        return b.new_zeros((0, a_t.shape[0], b.shape[1]), dtype=odt)
    if b.shape[0] == 0:
        return b.new_zeros((e, a_t.shape[0], b.shape[1]), dtype=odt)
    if _use_native(b) and a_t.dtype == torch.bfloat16:
        if odt == torch.float32:
            from .triton_grouped import wgrad_exact

            a_rm = a_t.t()
            if not a_rm.is_contiguous():
                a_rm = a_rm.contiguous()
            b_rn = b if b.is_contiguous() else b.contiguous()
            return wgrad_exact(a_rm, b_rn, offs, e, out_dtype=torch.float32)
        dw = F.grouped_mm(a_t, b, offs=offs)
        counts = torch.diff(offs, prepend=offs.new_zeros(1))
        dw = torch.where((counts > 0)[:, None, None], dw, torch.zeros_like(dw))
        return dw.to(odt) if dw.dtype != odt else dw
    out = b.new_zeros((e, a_t.shape[0], b.shape[1]), dtype=odt)
    starts = [0] + offs.tolist()
    a_work = a_t.to(odt) if a_t.dtype != odt else a_t
    b_work = b.to(odt) if b.dtype != odt else b
    for ex in range(e):
        s0, s1 = starts[ex], starts[ex + 1]
        if s1 > s0:
            out[ex] = a_work[:, s0:s1] @ b_work[s0:s1]
    return out


def _route_meta(idx: torch.Tensor, e: int):
    flat = idx.reshape(-1)
    r = flat.numel()
    if idx.is_cuda and r > 0:
        from .fused_router_sort import fused_counting_sort_route_meta

        # E+1 buckets include the optional id == E zero-expert sentinel (sorts last, rows >= offs[-1]).
        perm, _st, _ss, inv, offs_ep1, _cnt = fused_counting_sort_route_meta(idx, e + 1)
        return perm, inv, offs_ep1[:e]
    flat64 = flat.to(torch.int64)
    perm = torch.argsort(flat64, stable=True)
    inv = torch.empty(r, device=idx.device, dtype=torch.int32)
    inv[perm] = torch.arange(r, device=idx.device, dtype=torch.int32)
    # scatter_add (not bincount: bincount syncs the host to size its output) -> CUDA-graph safe.
    # E+1 slots: id == E is a zero-expert sentinel; sentinels sort last (rows >= offs[-1]) and do no work.
    if flat64.is_cuda and not torch.cuda.is_current_stream_capturing():  # assert is not graph-capturable
        torch._assert_async(((flat64 >= 0) & (flat64 <= e)).all(), "expert id out of range [0, E]")
    counts = torch.zeros(e + 1, device=idx.device, dtype=torch.int32).scatter_add_(
        0, flat64, torch.ones(r, device=idx.device, dtype=torch.int32))
    offs = torch.cumsum(counts[:e], 0, dtype=torch.int32)
    return perm, inv, offs


# ----------------------------------------------------------------------------
# Custom ops
# ----------------------------------------------------------------------------


@torch.library.custom_op(f"{NS}::gmoe_expert_ffn_fwd", mutates_args=())
def expert_ffn_fwd(x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
                   act: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                                      torch.Tensor, torch.Tensor]:
    from .triton_grouped import build_tile_map
    s, k = idx.shape
    e = w1.shape[0]
    perm, inv, offs = _route_meta(idx, e)
    src = perm // k
    tm = build_tile_map(offs, src.numel(), 128)  # reused by the backward (saved)
    w1_c = w1.to(x.dtype).contiguous() if w1.dtype != x.dtype else w1
    w2_c = w2.to(x.dtype).contiguous() if w2.dtype != x.dtype else w2
    if BACKEND == "triton" and _use_native(x):
        from .triton_grouped import fc2_rows, gather_fc1_swiglu
        h, a = gather_fc1_swiglu(x, src, w1_c, offs, save_h=True, tile_map=tm, act=act)
        o = fc2_rows(a, w2_c, offs, tile_map=tm)
    else:
        xs = x.index_select(0, src)
        h = _gmm_rows(xs, w1_c.transpose(1, 2), offs)
        a = act_fwd(h, act)
        o = _gmm_rows(a, w2_c.transpose(1, 2), offs)
    out = combine(o, inv, gate.reshape(-1).contiguous(), s, k, x.dtype, offs)
    return out, h, perm, inv, offs, tm[0], tm[1]


@expert_ffn_fwd.register_fake
def _(x, idx, gate, w1, w2, act):
    s, k = idx.shape
    r = s * k
    out = x.new_empty(s, w2.shape[1])
    h = x.new_empty(r, w1.shape[1])
    perm = idx.new_empty(r, dtype=torch.int64)
    inv = idx.new_empty(r, dtype=torch.int32)
    offs = idx.new_empty(w1.shape[0], dtype=torch.int32)
    p = (r + 127) // 128 + w1.shape[0]
    return out, h, perm, inv, offs, idx.new_empty(p, dtype=torch.int32), idx.new_empty(p, dtype=torch.int32)


@torch.library.custom_op(f"{NS}::gmoe_expert_ffn_bwd", mutates_args=())
def expert_ffn_bwd(dout: torch.Tensor, x: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
                   h: torch.Tensor, perm: torch.Tensor, inv: torch.Tensor, offs: torch.Tensor,
                   te: torch.Tensor, ts: torch.Tensor,
                   k: int, act: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s = dout.shape[0]
    e = w1.shape[0]
    dout = dout.to(x.dtype).contiguous()
    src = perm // k
    gate_r = gate.reshape(-1).index_select(0, perm).contiguous()
    w1_c = w1.to(x.dtype).contiguous() if w1.dtype != x.dtype else w1
    w2_c = w2.to(x.dtype).contiguous() if w2.dtype != x.dtype else w2
    if BACKEND == "triton" and _use_native(x):
        from .triton_grouped import dgrad_fc1_rows, gather_dau_dswiglu, wgrad_exact
        tm = (te, ts)
        dh, aw, dgate_r = gather_dau_dswiglu(dout, src, w2_c, offs, h, gate_r, tile_map=tm, act=act)
        # gate==0 rows are dropped from both dW2 and dW1 (src -> -1 reads as exact 0, NaN-safe)
        src_live = torch.where(gate_r == 0, torch.full_like(src, -1), src)
        dw2 = wgrad_exact(dout, aw, offs, e, src_a=src_live, out_dtype=w2.dtype)   # [E, Dout, F]
        dxs = dgrad_fc1_rows(dh, w1_c, offs, tile_map=tm)                          # [R, Din]
        dw1 = wgrad_exact(dh, x, offs, e, src_b=src_live, out_dtype=w1.dtype)      # [E, H, Din]
    else:
        dog = dout.index_select(0, src)
        if _use_native(x):
            from .triton_grouped import gather_dau_dswiglu

            dh, aw, dgate_r = gather_dau_dswiglu(dout, src, w2_c, offs, h, gate_r, tile_map=(te, ts), act=act)
        else:
            dau_dt = torch.float32 if x.dtype == torch.bfloat16 else x.dtype
            dau = _gmm_rows(dog, w2_c, offs, out_dtype=dau_dt)  # [R, F]
            dh, aw, dgate_r = act_bwd(h, dau, gate_r, act)      # [R,H], [R,F], [R]
        g0_mask = (gate_r == 0)[:, None]
        dw2 = _gmm_k(dog.masked_fill(g0_mask, 0).t(), aw, offs, e, out_dtype=w2.dtype)  # [E, Dout, F]
        dxs = _gmm_rows(dh, w1_c, offs)                  # [R, Din]
        xs = x.index_select(0, src).masked_fill(g0_mask, 0)
        dw1 = _gmm_k(dh.t(), xs, offs, e, out_dtype=w1.dtype)                           # [E, H, Din]
    dx = combine(dxs, inv, gate.reshape(-1).contiguous(), s, k, x.dtype, offs, gate_mask_only=True)
    inv_l = inv.long()
    if dgate_r.shape[0] > 0:
        dg = dgate_r.index_select(0, inv_l.clamp(0, dgate_r.shape[0] - 1))
    else:
        dg = dgate_r.new_zeros(inv_l.shape)
    if e > 0:  # zero-expert sentinel & OOB slots get exactly zero gate gradient
        valid_inv = (inv_l >= 0) & (inv_l < offs[-1].long())
        dg = torch.where(valid_inv, dg, torch.zeros_like(dg))
    dgate = dg.view(s, k).to(gate.dtype)
    return dx, dgate, dw1.to(w1.dtype), dw2.to(w2.dtype)


@expert_ffn_bwd.register_fake
def _(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act):
    # real impl returns fresh contiguous tensors -> fake must not inherit input strides
    return x.new_empty(x.shape), gate.new_empty(gate.shape), w1.new_empty(w1.shape), w2.new_empty(w2.shape)


def _setup_ctx(ctx, inputs, output):
    x, idx, gate, w1, w2, act = inputs
    _, h, perm, inv, offs, te, ts = output
    ctx.mark_non_differentiable(h, perm, inv, offs, te, ts)  # only `out` carries gradient
    ctx.set_materialize_grads(False)  # never memset zero grads for h (805 MiB/layer at T128)
    ctx.save_for_backward(x, gate, w1, w2, h, perm, inv, offs, te, ts)
    ctx.k = idx.shape[1]
    ctx.act = act


def _backward(ctx, dout, _dh, _dperm, _dinv, _doffs, _dte, _dts):
    x, gate, w1, w2, h, perm, inv, offs, te, ts = ctx.saved_tensors
    if dout is None:
        dout = torch.zeros(x.shape[0], w2.shape[1], device=x.device, dtype=x.dtype)
    dx, dgate, dw1, dw2 = expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, ctx.k, ctx.act)
    return dx, None, dgate, dw1, dw2, None


expert_ffn_fwd.register_autograd(_backward, setup_context=_setup_ctx)


def _route_meta_full(idx: torch.Tensor, e: int):
    """Device-only counting sort returning `(perm, src, slot, inv, offs)` without extra `perm // k`."""
    flat = idx.reshape(-1)
    r = flat.numel()
    k = int(idx.shape[1]) if idx.ndim == 2 else 1
    if idx.is_cuda and r > 0:
        from .fused_router_sort import fused_counting_sort_route_meta

        perm, src, slot, inv, offs_ep1, _cnt = fused_counting_sort_route_meta(idx, e + 1)
        return perm, src, slot, inv, offs_ep1[:e]
    perm, inv, offs = _route_meta(idx, e)
    src = (perm // max(k, 1)).to(torch.int32)
    slot = (perm % max(k, 1)).to(torch.int32)
    return perm, src, slot, inv, offs


def _extract_presorted_route(
    route: dict[str, torch.Tensor] | None,
    s: int,
    k: int,
    e: int,
    device: torch.device,
) -> tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    empty_i = torch.empty((0,), device=device, dtype=torch.int32)
    if route is None:
        return False, empty_i, empty_i, empty_i, empty_i
    src = route.get("sorted_tok")
    slot = route.get("sorted_slot")
    inv = route.get("inv")
    offs = route.get("offs")
    if (
        isinstance(src, torch.Tensor)
        and isinstance(slot, torch.Tensor)
        and isinstance(inv, torch.Tensor)
        and isinstance(offs, torch.Tensor)
        and src.device == device
        and slot.device == device
        and inv.device == device
        and offs.device == device
        and src.numel() == s * k
        and slot.numel() == s * k
        and inv.numel() == s * k
        and offs.numel() >= e
    ):
        return (
            True,
            src.to(torch.int32).reshape(-1).contiguous(),
            slot.to(torch.int32).reshape(-1).contiguous(),
            inv.to(torch.int32).reshape(-1).contiguous(),
            offs[:e].to(torch.int32).contiguous(),
        )
    return False, empty_i, empty_i, empty_i, empty_i


@triton.jit
def _fast_gather_rows_pow2_kernel(
    x_ptr, src_ptr, out_ptr, R, S, D: tl.constexpr, stride_x, stride_o, BR: tl.constexpr
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BR + tl.arange(0, BR).to(tl.int64)
    rm = rows < R
    src32 = tl.load(src_ptr + rows, mask=rm, other=-1)
    ok = rm & (src32 >= 0) & (src32 < S)
    src = tl.where(ok, src32, 0).to(tl.int64)
    cols = tl.arange(0, D)
    v = tl.load(x_ptr + src[:, None] * stride_x + cols[None, :], mask=ok[:, None], other=0.0)
    tl.store(out_ptr + rows[:, None] * stride_o + cols[None, :], v, mask=rm[:, None])


@triton.jit
def _fast_gather_rows_tiled_kernel(
    x_ptr, src_ptr, out_ptr, R, S, D, stride_x, stride_o, BR: tl.constexpr, BD: tl.constexpr
):
    pid_r = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1)
    rows = pid_r * BR + tl.arange(0, BR).to(tl.int64)
    rm = rows < R
    src32 = tl.load(src_ptr + rows, mask=rm, other=-1)
    ok = rm & (src32 >= 0) & (src32 < S)
    src = tl.where(ok, src32, 0).to(tl.int64)
    cols = pid_d * BD + tl.arange(0, BD)
    cm = cols < D
    v = tl.load(x_ptr + src[:, None] * stride_x + cols[None, :], mask=ok[:, None] & cm[None, :], other=0.0)
    tl.store(out_ptr + rows[:, None] * stride_o + cols[None, :], v, mask=rm[:, None] & cm[None, :])


def _fast_gather_rows(x: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Bandwidth-saturated Triton row gather (`out[r] = x[src[r]]`, masked to 0 outside `[0, S)`)."""
    r = int(src.numel())
    s, d = int(x.shape[0]), int(x.shape[1])
    out = x.new_empty(r, d)
    if r == 0 or d == 0:
        return out
    if x.is_cuda and src.is_cuda:
        src_i32 = src if src.dtype == torch.int32 else src.to(torch.int32)
        if d <= 512 and (d & (d - 1)) == 0:
            br = 4
            _fast_gather_rows_pow2_kernel[(triton.cdiv(r, br),)](
                x, src_i32, out, r, s, d, x.stride(0), out.stride(0), BR=br, num_warps=4
            )
            return out
        br, bd = 8, 128
        _fast_gather_rows_tiled_kernel[(triton.cdiv(r, br), triton.cdiv(d, bd))](
            x, src_i32, out, r, s, d, x.stride(0), out.stride(0), BR=br, BD=bd, num_warps=4
        )
        return out
    ok = (src >= 0) & (src < s)
    safe = torch.where(ok, src.long(), torch.zeros_like(src, dtype=torch.int64))
    out.copy_(x.index_select(0, safe))
    if not bool(ok.all()):
        out.masked_fill_(~ok[:, None], 0)
    return out


@triton.jit
def _act_bwd_direct_kernel(
    h_ptr, dau_ptr, gate_ptr, src_ptr, slot_ptr, offs_ptr,
    dh_ptr, aw_ptr, dgate_out_ptr, dog_ptr,
    S, R, E, K_slots, Fdim, Dout,
    stride_h, stride_dau, stride_dh, stride_aw, stride_dog,
    BLOCK_R: tl.constexpr, BLOCK_F: tl.constexpr, ACT: tl.constexpr, ZERO_DOG_ON_G0: tl.constexpr,
):
    """Fused activation backward + direct `gate[src*K+slot]` load + direct `dgate_out` scatter
    + lazy zeroing of `dog` on rare `gate == 0` rows (0 extra traffic when `gate != 0`)."""
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    R64 = tl.full((), 0, tl.int64) + R
    has_e = E > 0
    raw_nv = tl.load(offs_ptr + tl.maximum(E - 1, 0), mask=has_e, other=0).to(tl.int64)
    nvalid = tl.where(has_e, tl.minimum(tl.maximum(raw_nv, 0), R64), 0)
    rm = rows < R64
    live = rm & (rows < nvalid)
    src32 = tl.load(src_ptr + rows, mask=live, other=-1)
    slot32 = tl.load(slot_ptr + rows, mask=live, other=-1)
    ok = live & (src32 >= 0) & (src32 < S) & (slot32 >= 0) & (slot32 < K_slots)
    src = tl.where(ok, src32, 0).to(tl.int64)
    slot = tl.where(ok, slot32, 0).to(tl.int64)
    g_off = src * (tl.full((), 0, tl.int64) + K_slots) + slot
    gr = tl.where(ok, tl.load(gate_ptr + g_off, mask=ok, other=0.0).to(tl.float32), 0.0)
    acc = tl.zeros([BLOCK_R], dtype=tl.float32)
    for f0 in range(0, Fdim, BLOCK_F):
        cols = f0 + tl.arange(0, BLOCK_F)
        m = rm[:, None] & (cols[None, :] < Fdim)
        lm = live[:, None] & (cols[None, :] < Fdim)
        hp = h_ptr + rows[:, None] * stride_h + cols[None, :]
        g = tl.load(hp, mask=lm, other=0.0).to(tl.float32)
        dau = tl.load(dau_ptr + rows[:, None] * stride_dau + cols[None, :], mask=lm, other=0.0).to(tl.float32)
        dhp = dh_ptr + rows[:, None] * stride_dh + cols[None, :]
        if ACT == 0:
            u = tl.load(hp + Fdim, mask=lm, other=0.0).to(tl.float32)
            s = tl.sigmoid(g)
            silu = g * s
            a = silu * u
            a_fwd = a.to(h_ptr.dtype.element_ty).to(tl.float32)
            acc += tl.sum(tl.where(lm & (a_fwd != 0.0) & (dau != 0.0), dau * a_fwd, 0.0), axis=1)
            da = tl.where((gr[:, None] == 0.0) | (~live[:, None]), 0.0, dau * gr[:, None])
            fg = u * (s * (1.0 + g * (1.0 - s)))
            dg = tl.where((da == 0.0) | (fg == 0.0), 0.0, da * fg)
            du = tl.where((da == 0.0) | (silu == 0.0), 0.0, da * silu)
            tl.store(dhp, dg.to(dh_ptr.dtype.element_ty), mask=m)
            tl.store(dhp + Fdim, du.to(dh_ptr.dtype.element_ty), mask=m)
        else:
            rl = tl.where(g != g, g, tl.maximum(g, 0.0))
            a = rl * rl
            a_fwd = a.to(h_ptr.dtype.element_ty).to(tl.float32)
            acc += tl.sum(tl.where(lm & (a_fwd != 0.0) & (dau != 0.0), dau * a_fwd, 0.0), axis=1)
            da = tl.where((gr[:, None] == 0.0) | (~live[:, None]), 0.0, dau * gr[:, None])
            tl.store(dhp, tl.where((g <= 0.0) | (da == 0.0), 0.0, da * 2.0 * rl).to(dh_ptr.dtype.element_ty), mask=m)
        tl.store(
            aw_ptr + rows[:, None] * stride_aw + cols[None, :],
            tl.where((gr[:, None] == 0.0) | (~live[:, None]), 0.0, a_fwd * gr[:, None]).to(aw_ptr.dtype.element_ty),
            mask=m,
        )
    tl.store(dgate_out_ptr + g_off, acc, mask=ok)
    if ZERO_DOG_ON_G0:
        zmask = live & (gr == 0.0)
        if tl.sum(zmask.to(tl.int32), axis=0) > 0:
            for d0 in range(0, Dout, BLOCK_F):
                dcols = d0 + tl.arange(0, BLOCK_F)
                dm = zmask[:, None] & (dcols[None, :] < Dout)
                tl.store(dog_ptr + rows[:, None] * stride_dog + dcols[None, :], 0.0, mask=dm)


def act_bwd_direct(
    h: torch.Tensor,
    dau: torch.Tensor,
    gate: torch.Tensor,
    src: torch.Tensor,
    slot: torch.Tensor,
    offs: torch.Tensor,
    s: int,
    k: int,
    act: int = 0,
    dog_zero_on_gate0: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r, hw = int(h.shape[0]), int(h.shape[1])
    f = _ffn_width(hw, act)
    dh = torch.empty_like(h)
    aw = h.new_empty(r, f)
    dgate_out = torch.zeros((s, k), device=h.device, dtype=torch.float32)
    if r == 0 or f == 0:
        if r > 0:
            dh.zero_()
            aw.zero_()
        return dh, aw, dgate_out
    gate_f32 = (gate if gate.dtype == torch.float32 else gate.float()).reshape(-1).contiguous()
    src_i32 = src if src.dtype == torch.int32 else src.to(torch.int32)
    slot_i32 = slot if slot.dtype == torch.int32 else slot.to(torch.int32)
    br, bf = 16, 128
    has_dog = dog_zero_on_gate0 is not None
    dog_t = dog_zero_on_gate0 if has_dog else h
    dout = int(dog_t.shape[1]) if has_dog else 0
    _act_bwd_direct_kernel[(triton.cdiv(r, br),)](
        h, dau, gate_f32, src_i32, slot_i32, offs,
        dh, aw, dgate_out, dog_t,
        int(s), r, int(offs.numel()), int(k), f, dout,
        h.stride(0), dau.stride(0), dh.stride(0), aw.stride(0), dog_t.stride(0),
        BLOCK_R=br, BLOCK_F=bf, ACT=act, ZERO_DOG_ON_G0=has_dog, num_warps=4,
    )
    return dh, aw, dgate_out


def _should_use_gmm_fast(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, r: int) -> bool:
    """True when Blackwell CUTLASS 2CTA `F.grouped_mm` beats `triton_grouped` (~2x faster at large R/E)."""
    if not _use_native(x) or r < 4096:
        return False
    e = int(w1.shape[0])
    if e <= 0 or (r // e) < 256:
        return False
    d_in = int(w1.shape[2])
    d_out = int(w2.shape[1])
    fdim = int(w2.shape[2])
    return (d_in % 16 == 0) and (d_out % 16 == 0) and (fdim % 16 == 0)


@torch.library.custom_op(f"{NS}::gmoe_expert_ffn_fast_fwd", mutates_args=())
def expert_ffn_fast_fwd(
    x: torch.Tensor,
    idx: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    has_bf16_shadow: bool,
    has_route: bool,
    r_src: torch.Tensor,
    r_slot: torch.Tensor,
    r_inv: torch.Tensor,
    r_offs: torch.Tensor,
    act: int,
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
    torch.Tensor,
]:
    """Zero-double-cast, presorted-route-aware Blackwell sm_103 routed-expert forward.

    Dispatches large-M/per-expert shapes (`R/E >= 256`) to Blackwell CUTLASS 2CTA `F.grouped_mm`
    with bandwidth-saturated Triton row gather (`~2.0x` faster than `triton_grouped` at `M=65,568`),
    and small-M shapes to autotuned `triton_grouped`, while preserving FP32 `w1`/`w2` at the
    autograd boundary and reusing persistent ZeRO-1 BF16 weight shadows when valid.
    """
    from .triton_grouped import build_tile_map

    s, k = idx.shape
    e = w1.shape[0]
    if has_route:
        src, slot, inv, offs = r_src, r_slot, r_inv, r_offs
        empty_i = idx.new_empty((0,), dtype=torch.int32)
        o_src, o_slot, o_inv, o_offs = empty_i, idx.new_empty((0,), dtype=torch.int32), idx.new_empty((0,), dtype=torch.int32), idx.new_empty((0,), dtype=torch.int32)
    else:
        _perm, src, slot, inv, offs = _route_meta_full(idx, e)
        o_src, o_slot, o_inv, o_offs = src, slot, inv, offs
    if has_bf16_shadow and w1_bf16.dtype == x.dtype and w1_bf16.is_contiguous():
        w1_c = w1_bf16
        o_w1_c = x.new_empty((0,))
    elif w1.dtype == x.dtype and w1.is_contiguous():
        w1_c = w1
        o_w1_c = x.new_empty((0,))
    else:
        w1_c = w1.to(x.dtype).contiguous()
        o_w1_c = w1_c
    if has_bf16_shadow and w2_bf16.dtype == x.dtype and w2_bf16.is_contiguous():
        w2_c = w2_bf16
        o_w2_c = x.new_empty((0,))
    elif w2.dtype == x.dtype and w2.is_contiguous():
        w2_c = w2
        o_w2_c = x.new_empty((0,))
    else:
        w2_c = w2.to(x.dtype).contiguous()
        o_w2_c = w2_c

    r = int(src.numel())
    if _should_use_gmm_fast(x, w1_c, w2_c, r):
        xs = _fast_gather_rows(x, src)
        h = F.grouped_mm(xs, w1_c.transpose(1, 2), offs=offs)
        a = act_fwd(h, act)
        o = F.grouped_mm(a, w2_c.transpose(1, 2), offs=offs)
        out = combine(o, inv, gate.reshape(-1).contiguous(), s, k, x.dtype, offs)
        empty_t = idx.new_empty((0,), dtype=torch.int32)
        return out, h, o_w1_c, o_w2_c, o_src, o_slot, o_inv, o_offs, empty_t, idx.new_empty((0,), dtype=torch.int32), xs

    tm = build_tile_map(offs, r, 128)
    if BACKEND == "triton" and _use_native(x):
        from .triton_grouped import fc2_rows, gather_fc1_swiglu

        h, a = gather_fc1_swiglu(x, src, w1_c, offs, save_h=True, tile_map=tm, act=act)
        o = fc2_rows(a, w2_c, offs, tile_map=tm)
    else:
        xs_ref = x.index_select(0, src.long())
        h = _gmm_rows(xs_ref, w1_c.transpose(1, 2), offs)
        a = act_fwd(h, act)
        o = _gmm_rows(a, w2_c.transpose(1, 2), offs)
    out = combine(o, inv, gate.reshape(-1).contiguous(), s, k, x.dtype, offs)
    return out, h, o_w1_c, o_w2_c, o_src, o_slot, o_inv, o_offs, tm[0], tm[1], x.new_empty((0,))


@expert_ffn_fast_fwd.register_fake
def _(x, idx, gate, w1, w2, w1_bf16, w2_bf16, has_bf16_shadow, has_route, r_src, r_slot, r_inv, r_offs, act):
    s, k = idx.shape
    r = s * k
    e = w1.shape[0]
    use_gmm = _should_use_gmm_fast(x, w1, w2, r)
    p = 0 if use_gmm else ((r + 127) // 128 + e)
    alloc_w1 = not ((has_bf16_shadow and w1_bf16.dtype == x.dtype and w1_bf16.is_contiguous()) or (w1.dtype == x.dtype and w1.is_contiguous()))
    alloc_w2 = not ((has_bf16_shadow and w2_bf16.dtype == x.dtype and w2_bf16.is_contiguous()) or (w2.dtype == x.dtype and w2.is_contiguous()))
    return (
        x.new_empty(s, w2.shape[1]),
        x.new_empty(r, w1.shape[1]),
        x.new_empty(w1.shape) if alloc_w1 else x.new_empty((0,)),
        x.new_empty(w2.shape) if alloc_w2 else x.new_empty((0,)),
        idx.new_empty((0,), dtype=torch.int32) if has_route else idx.new_empty(r, dtype=torch.int32),
        idx.new_empty((0,), dtype=torch.int32) if has_route else idx.new_empty(r, dtype=torch.int32),
        idx.new_empty((0,), dtype=torch.int32) if has_route else idx.new_empty(r, dtype=torch.int32),
        idx.new_empty((0,), dtype=torch.int32) if has_route else idx.new_empty(e, dtype=torch.int32),
        idx.new_empty(p, dtype=torch.int32),
        idx.new_empty(p, dtype=torch.int32),
        x.new_empty(r, w1.shape[2]) if use_gmm else x.new_empty((0,)),
    )


@torch.library.custom_op(f"{NS}::gmoe_expert_ffn_fast_bwd", mutates_args=())
def expert_ffn_fast_bwd(
    dout: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    w1_c: torch.Tensor,
    w2_c: torch.Tensor,
    h: torch.Tensor,
    src: torch.Tensor,
    slot: torch.Tensor,
    inv: torch.Tensor,
    offs: torch.Tensor,
    te: torch.Tensor,
    ts: torch.Tensor,
    xs_saved: torch.Tensor,
    k: int,
    act: int,
    dw1_is_fp32: bool,
    dw2_is_fp32: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s = dout.shape[0]
    e = w1_c.shape[0]
    r = int(src.numel())
    dout = dout.to(x.dtype).contiguous()
    dw1_dt = torch.float32 if dw1_is_fp32 else w1_c.dtype
    dw2_dt = torch.float32 if dw2_is_fp32 else w2_c.dtype
    if _should_use_gmm_fast(x, w1_c, w2_c, r):
        from .triton_grouped import gather_dau_dswiglu_fast, wgrad_exact

        # Compute dAu in FP32 registers (no premature BF16 truncation of dAu before dgate!),
        # and emit `src_w2` (-1 on gate==0 / dead rows) for NaN-safe dW2/dW1.
        dh, aw, dgate_f32, src_w2 = gather_dau_dswiglu_fast(
            dout, src, slot, w2_c, offs, h, gate, s, k, act=act
        )
        if dw2_is_fp32:
            dw2 = wgrad_exact(dout, aw, offs, e, src_a=src_w2, out_dtype=torch.float32)
        else:
            dog_masked = _fast_gather_rows(dout, src_w2)
            dw2 = _gmm_k(dog_masked.t(), aw, offs, e, out_dtype=dw2_dt)
            del dog_masked
        dxs = F.grouped_mm(dh, w1_c, offs=offs)
        if dw1_is_fp32:
            dw1 = wgrad_exact(dh, x, offs, e, src_b=src_w2, out_dtype=torch.float32)
        else:
            if xs_saved.ndim == 2 and xs_saved.shape[0] == r:
                xs = torch.where((src_w2 >= 0)[:, None], xs_saved, torch.zeros_like(xs_saved))
            else:
                xs = _fast_gather_rows(x, src_w2)
            dw1 = _gmm_k(dh.t(), xs, offs, e, out_dtype=dw1_dt)
            del xs
        dx = combine(dxs, inv, gate.reshape(-1).contiguous(), s, k, x.dtype, offs, gate_mask_only=True)
        return dx, dgate_f32.to(gate.dtype), dw1, dw2

    if BACKEND == "triton" and _use_native(x):
        from .triton_grouped import build_tile_map, dgrad_fc1_rows, gather_dau_dswiglu, wgrad_exact

        tm = (te, ts) if te.numel() > 0 else build_tile_map(offs, r, 128)
        perm = src.long() * int(k) + slot.long()
        gate_r = gate.reshape(-1).index_select(0, perm).contiguous()
        dh, aw, dgate_r = gather_dau_dswiglu(dout, src, w2_c, offs, h, gate_r, tile_map=tm, act=act)
        src_live = torch.where(gate_r == 0, torch.full_like(src, -1), src)
        dw2 = wgrad_exact(dout, aw, offs, e, src_a=src_live, out_dtype=dw2_dt)
        dxs = dgrad_fc1_rows(dh, w1_c, offs, tile_map=tm)
        dw1 = wgrad_exact(dh, x, offs, e, src_b=src_live, out_dtype=dw1_dt)
        dx = combine(dxs, inv, gate.reshape(-1).contiguous(), s, k, x.dtype, offs, gate_mask_only=True)
        inv_l = inv.long()
        if dgate_r.shape[0] > 0:
            dg = dgate_r.index_select(0, inv_l.clamp(0, dgate_r.shape[0] - 1))
        else:
            dg = dgate_r.new_zeros(inv_l.shape)
        if e > 0:
            valid_inv = (inv_l >= 0) & (inv_l < offs[-1].long())
            dg = torch.where(valid_inv, dg, torch.zeros_like(dg))
        return dx, dg.view(s, k).to(gate.dtype), dw1, dw2

    perm = src.long() * int(k) + slot.long()
    gate_r = gate.reshape(-1).index_select(0, perm).contiguous()
    dog = dout.index_select(0, src.long())
    if _use_native(x):
        from .triton_grouped import build_tile_map, gather_dau_dswiglu

        tm = (te, ts) if te.numel() > 0 else build_tile_map(offs, r, 128)
        dh, aw, dgate_r = gather_dau_dswiglu(dout, src, w2_c, offs, h, gate_r, tile_map=tm, act=act)
    else:
        dau_dt = torch.float32 if x.dtype == torch.bfloat16 else x.dtype
        dau = _gmm_rows(dog, w2_c, offs, out_dtype=dau_dt)
        dh, aw, dgate_r = act_bwd(h, dau, gate_r, act)
    g0_mask = (gate_r == 0)[:, None]
    dw2 = _gmm_k(dog.masked_fill(g0_mask, 0).t(), aw, offs, e, out_dtype=dw2_dt)
    dxs = _gmm_rows(dh, w1_c, offs)
    xs = x.index_select(0, src.long()).masked_fill(g0_mask, 0)
    dw1 = _gmm_k(dh.t(), xs, offs, e, out_dtype=dw1_dt)
    dx = combine(dxs, inv, gate.reshape(-1).contiguous(), s, k, x.dtype, offs, gate_mask_only=True)
    inv_l = inv.long()
    if dgate_r.shape[0] > 0:
        dg = dgate_r.index_select(0, inv_l.clamp(0, dgate_r.shape[0] - 1))
    else:
        dg = dgate_r.new_zeros(inv_l.shape)
    if e > 0:
        valid_inv = (inv_l >= 0) & (inv_l < offs[-1].long())
        dg = torch.where(valid_inv, dg, torch.zeros_like(dg))
    dgate = dg.view(s, k).to(gate.dtype)
    return dx, dgate, dw1, dw2


@expert_ffn_fast_bwd.register_fake
def _(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, xs_saved, k, act, dw1_is_fp32, dw2_is_fp32):
    dw1_dt = torch.float32 if dw1_is_fp32 else w1_c.dtype
    dw2_dt = torch.float32 if dw2_is_fp32 else w2_c.dtype
    return (
        x.new_empty(x.shape),
        gate.new_empty(gate.shape),
        w1_c.new_empty(w1_c.shape, dtype=dw1_dt),
        w2_c.new_empty(w2_c.shape, dtype=dw2_dt),
    )


def _fast_setup_ctx(ctx, inputs, output):
    x, idx, gate, w1, w2, w1_bf16, w2_bf16, has_bf16_shadow, has_route, r_src, r_slot, r_inv, r_offs, act = inputs
    _, h, o_w1_c, o_w2_c, o_src, o_slot, o_inv, o_offs, te, ts, xs_saved = output
    ctx.mark_non_differentiable(h, o_w1_c, o_w2_c, o_src, o_slot, o_inv, o_offs, te, ts, xs_saved)
    ctx.set_materialize_grads(False)
    if has_bf16_shadow and w1_bf16.dtype == x.dtype and w1_bf16.is_contiguous():
        w1_c = w1_bf16
    elif w1.dtype == x.dtype and w1.is_contiguous():
        w1_c = w1
    else:
        w1_c = o_w1_c
    if has_bf16_shadow and w2_bf16.dtype == x.dtype and w2_bf16.is_contiguous():
        w2_c = w2_bf16
    elif w2.dtype == x.dtype and w2.is_contiguous():
        w2_c = w2
    else:
        w2_c = o_w2_c
    src = r_src if has_route else o_src
    slot = r_slot if has_route else o_slot
    inv = r_inv if has_route else o_inv
    offs = r_offs if has_route else o_offs
    ctx.save_for_backward(x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, xs_saved)
    ctx.k = int(idx.shape[1])
    ctx.act = int(act)
    ctx.w1_dtype = w1.dtype
    ctx.w2_dtype = w2.dtype


def _fast_backward(ctx, dout, *_unused):
    x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, xs_saved = ctx.saved_tensors
    if dout is None:
        dout = torch.zeros(x.shape[0], w2_c.shape[1], device=x.device, dtype=x.dtype)
    dx, dgate, dw1, dw2 = expert_ffn_fast_bwd(
        dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, xs_saved, ctx.k, ctx.act,
        ctx.w1_dtype == torch.float32, ctx.w2_dtype == torch.float32,
    )
    if dw1.dtype != ctx.w1_dtype:
        dw1 = dw1.to(ctx.w1_dtype)
    if dw2.dtype != ctx.w2_dtype:
        dw2 = dw2.to(ctx.w2_dtype)
    return dx, None, dgate, dw1, dw2, None, None, None, None, None, None, None, None, None


expert_ffn_fast_fwd.register_autograd(_fast_backward, setup_context=_fast_setup_ctx)


# ---- public AutocastCUDA registration (FP64/FP32-preserving outside autocast) ----
_AUTOCAST_LIB = torch.library.Library(NS, "IMPL")


def _ac_cast(t, dt):
    return t.to(dt) if t.dtype in (torch.float16, torch.bfloat16, torch.float32) else t  # FP64 preserved


def _fwd_autocast(x, idx, gate, w1, w2, act):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return expert_ffn_fwd(_ac_cast(x, dt), idx, gate if gate.dtype == torch.float64 else gate.float(),
                              _ac_cast(w1, dt), _ac_cast(w2, dt), act)


def _bwd_autocast(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act):
    with torch.amp.autocast("cuda", enabled=False):
        return expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act)


def _fast_fwd_autocast(x, idx, gate, w1, w2, w1_bf16, w2_bf16, has_bf16_shadow, has_route, r_src, r_slot, r_inv, r_offs, act):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        # Keep w1/w2 in their native FP32 storage dtype so autograd backward outputs FP32 dw1/dw2 directly!
        return expert_ffn_fast_fwd(
            _ac_cast(x, dt),
            idx,
            gate if gate.dtype == torch.float64 else gate.float(),
            w1,
            w2,
            w1_bf16,
            w2_bf16,
            has_bf16_shadow,
            has_route,
            r_src,
            r_slot,
            r_inv,
            r_offs,
            act,
        )


def _fast_bwd_autocast(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, xs_saved, k, act, dw1_is_fp32, dw2_is_fp32):
    with torch.amp.autocast("cuda", enabled=False):
        return expert_ffn_fast_bwd(
            dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, xs_saved, k, act, dw1_is_fp32, dw2_is_fp32
        )


_AUTOCAST_LIB.impl("gmoe_expert_ffn_fwd", _fwd_autocast, "AutocastCUDA")
_AUTOCAST_LIB.impl("gmoe_expert_ffn_bwd", _bwd_autocast, "AutocastCUDA")
_AUTOCAST_LIB.impl("gmoe_expert_ffn_fast_fwd", _fast_fwd_autocast, "AutocastCUDA")
_AUTOCAST_LIB.impl("gmoe_expert_ffn_fast_bwd", _fast_bwd_autocast, "AutocastCUDA")


def expert_ffn(
    x: torch.Tensor,
    idx: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    act: str | int = "swiglu",
    *,
    route: dict[str, torch.Tensor] | None = None,
    w1_bf16: torch.Tensor | None = None,
    w2_bf16: torch.Tensor | None = None,
) -> torch.Tensor:
    """Routed experts. x [S,Din], idx [S,k] int32 flat ids, gate [S,k] fp32,
    w1 [E,2F,Din] (swiglu: rows [gate|up]) or [E,F,Din] (relu2), w2 [E,Dout,F] -> [S,Dout] (dtype of x).
    idx == E is a zero-expert sentinel (MoE++-style null expert): no FLOPs, contributes 0, zero gate grad."""
    a = ACTS[act] if isinstance(act, str) else int(act)
    if w1.shape[0] == 0:  # E == 0: every slot is a zero-expert sentinel -> exact zeros (graph-connected)
        tie = x.reshape(-1)[:0].sum() + gate.reshape(-1)[:0].sum() + w1.reshape(-1)[:0].sum() + w2.reshape(-1)[:0].sum()
        return x.new_zeros(x.shape[0], w2.shape[1]) + tie.to(x.dtype)
    if not x.is_cuda:
        from .reference import expert_ffn_reference
        return expert_ffn_reference(x, idx, gate, w1, w2, a)
    if (not torch.compiler.is_compiling()) and idx.is_cuda and idx.numel() and not torch.cuda.is_current_stream_capturing():
        torch._assert_async(((idx >= 0) & (idx <= w1.shape[0])).all(), "expert id out of range [0, E]")
    # out-of-range ids (including int32 under graph capture) become zero-expert sentinels, never alias expert 0
    idx = torch.where((idx < 0) | (idx > w1.shape[0]), torch.full_like(idx, w1.shape[0]), idx).to(torch.int32)
    # kernels index rows with int64 but per-expert weight offsets / row counts with int32
    if idx.numel() > 2 ** 31 - 4096 or w1.shape[1] * w1.shape[2] >= 2 ** 31 or w2.shape[1] * w2.shape[2] >= 2 ** 31:
        raise ValueError("expert_ffn: routed rows and per-expert weight size must be < 2^31")
    eff_bf16 = bool(
        x.dtype == torch.bfloat16
        or (
            torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and x.dtype != torch.float64
        )
    )
    if eff_bf16 or route is not None or w1_bf16 is not None:
        s, k = int(idx.shape[0]), int(idx.shape[1])
        e = int(w1.shape[0])
        has_route, r_src, r_slot, r_inv, r_offs = _extract_presorted_route(route, s, k, e, x.device)
        has_shadow = bool(
            w1_bf16 is not None
            and w2_bf16 is not None
            and w1_bf16.device == x.device
            and w2_bf16.device == x.device
            and w1_bf16.shape == w1.shape
            and w2_bf16.shape == w2.shape
        )
        empty_w = x.new_empty((0,))
        return expert_ffn_fast_fwd(
            x.contiguous(),
            idx.contiguous(),
            gate.contiguous(),
            w1.contiguous(),
            w2.contiguous(),
            w1_bf16.contiguous() if has_shadow and w1_bf16 is not None else empty_w,
            w2_bf16.contiguous() if has_shadow and w2_bf16 is not None else empty_w,
            has_shadow,
            has_route,
            r_src,
            r_slot,
            r_inv,
            r_offs,
            a,
        )[0]
    return expert_ffn_fwd(x.contiguous(), idx.contiguous(), gate.contiguous(), w1.contiguous(),
                          w2.contiguous(), a)[0]


def expert_swiglu(x, idx, gate, w1, w2):
    return expert_ffn(x, idx, gate, w1, w2, ACT_SWIGLU)


def expert_relu2(x, idx, gate, w1, w2):
    return expert_ffn(x, idx, gate, w1, w2, ACT_RELU2)


# ----------------------------------------------------------------------------
# Fused single-launch SwiGLU activation for dense shared FFN (eliminates chunk+silu+mul HBM)
# ----------------------------------------------------------------------------


@triton.jit
def _swiglu_bwd_kernel(
    h_ptr, dy_ptr, dh_ptr, R, Fdim, stride_h, stride_dy, stride_dh,
    BLOCK_R: tl.constexpr, BLOCK_F: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_f = tl.program_id(1)
    rows = (pid_r * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
    cols = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
    m = (rows[:, None] < R) & (cols[None, :] < Fdim)
    hp = h_ptr + rows[:, None] * stride_h + cols[None, :]
    g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
    u = tl.load(hp + Fdim, mask=m, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + rows[:, None] * stride_dy + cols[None, :], mask=m, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    silu = g * s
    fg = u * (s * (1.0 + g * (1.0 - s)))
    dg = tl.where((dy == 0.0) | (fg == 0.0), 0.0, dy * fg)
    du = tl.where((dy == 0.0) | (silu == 0.0), 0.0, dy * silu)
    dhp = dh_ptr + rows[:, None] * stride_dh + cols[None, :]
    tl.store(dhp, dg.to(dh_ptr.dtype.element_ty), mask=m)
    tl.store(dhp + Fdim, du.to(dh_ptr.dtype.element_ty), mask=m)


@torch.library.custom_op(f"{NS}::gmoe_fused_swiglu_fwd", mutates_args=())
def _fused_swiglu_fwd_op(h: torch.Tensor) -> torch.Tensor:
    if h.ndim < 1 or (h.shape[-1] % 2) != 0:
        raise ValueError(f"fused_swiglu expects even last dim, got {tuple(h.shape)}")
    fdim = h.shape[-1] // 2
    out_shape = (*h.shape[:-1], fdim)
    if (not h.is_cuda) or h.dtype == torch.float64 or h.numel() == 0:
        g, u = h.chunk(2, dim=-1)
        return (F.silu(g) * u).contiguous()
    h2 = h.reshape(-1, 2 * fdim).contiguous()
    out = act_fwd(h2, ACT_SWIGLU)
    return out.view(out_shape)


@_fused_swiglu_fwd_op.register_fake
def _(h):
    if h.ndim < 1 or (h.shape[-1] % 2) != 0:
        raise ValueError(f"fused_swiglu expects even last dim, got {tuple(h.shape)}")
    return h.new_empty((*h.shape[:-1], h.shape[-1] // 2))


@torch.library.custom_op(f"{NS}::gmoe_fused_swiglu_bwd", mutates_args=())
def _fused_swiglu_bwd_op(dy: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    fdim = h.shape[-1] // 2
    if (not h.is_cuda) or h.dtype == torch.float64 or dy.dtype == torch.float64 or h.numel() == 0:
        g, u = h.chunk(2, dim=-1)
        s = torch.sigmoid(g)
        silu = g * s
        dg = dy * u * (s * (1.0 + g * (1.0 - s)))
        du = dy * silu
        return torch.cat((dg, du), dim=-1).to(h.dtype).contiguous()
    h2 = h.reshape(-1, 2 * fdim).contiguous()
    dy2 = dy.reshape(-1, fdim).to(h.dtype).contiguous()
    r = int(h2.shape[0])
    dh = torch.empty_like(h2)
    br, bf = 16, 128
    _swiglu_bwd_kernel[(triton.cdiv(r, br), triton.cdiv(fdim, bf))](
        h2, dy2, dh, r, fdim, h2.stride(0), dy2.stride(0), dh.stride(0),
        BLOCK_R=br, BLOCK_F=bf, num_warps=4,
    )
    return dh.view(h.shape)


@_fused_swiglu_bwd_op.register_fake
def _(dy, h):
    return h.new_empty(h.shape)


def _swiglu_setup_ctx(ctx, inputs, output):
    (h,) = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(h)


def _swiglu_backward(ctx, dy):
    if dy is None:
        return (None,)
    (h,) = ctx.saved_tensors
    return (_fused_swiglu_bwd_op(dy, h),)


_fused_swiglu_fwd_op.register_autograd(_swiglu_backward, setup_context=_swiglu_setup_ctx)


def _ac_swiglu_fwd(h):
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_swiglu_fwd_op(h)


def _ac_swiglu_bwd(dy, h):
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_swiglu_bwd_op(dy, h)


_AUTOCAST_LIB.impl("gmoe_fused_swiglu_fwd", _ac_swiglu_fwd, "AutocastCUDA")
_AUTOCAST_LIB.impl("gmoe_fused_swiglu_bwd", _ac_swiglu_bwd, "AutocastCUDA")


def fused_swiglu(h: torch.Tensor) -> torch.Tensor:
    """1-launch Triton SwiGLU activation (`silu(h[..., :F]) * h[..., F:]`), FP64-exact on CPU."""
    return _fused_swiglu_fwd_op(h)
