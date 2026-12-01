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
            acc += tl.sum(tl.where((a != 0.0) & (dau != 0.0), dau * a, 0.0), axis=1)  # a=0 -> exact 0 (no inf*0)
            da = tl.where(gr[:, None] == 0, 0.0, dau * gr[:, None])  # gate=0 -> exact 0 (no inf*0)
            fg = u * (s * (1.0 + g * (1.0 - s)))  # da * (u * silu'): zero factor -> exact 0
            dg = tl.where((da == 0.0) | (fg == 0.0), 0.0, da * fg)
            du = tl.where((da == 0.0) | (silu == 0.0), 0.0, da * silu)
            tl.store(dhp, dg.to(dh_ptr.dtype.element_ty), mask=m)
            tl.store(dhp + Fdim, du.to(dh_ptr.dtype.element_ty), mask=m)
        else:
            rl = tl.where(g != g, g, tl.maximum(g, 0.0))  # relu that propagates NaN
            a = rl * rl
            acc += tl.sum(tl.where((a != 0.0) & (dau != 0.0), dau * a, 0.0), axis=1)  # a=0 -> exact 0 (no inf*0)
            da = tl.where(gr[:, None] == 0, 0.0, dau * gr[:, None])  # gate=0 -> exact 0 (no inf*0)
            tl.store(dhp, tl.where((g <= 0.0) | (da == 0.0), 0.0, da * 2.0 * rl).to(dh_ptr.dtype.element_ty), mask=m)
        tl.store(aw_ptr + rows[:, None] * stride_aw + cols[None, :],
                 tl.where(gr[:, None] == 0, 0.0, a * gr[:, None]).to(aw_ptr.dtype.element_ty), mask=m)
    tl.store(dgate_ptr + rows, acc.to(dgate_ptr.dtype.element_ty), mask=rm)


@triton.jit
def _combine_kernel(o_ptr, inv_ptr, gate_ptr, out_ptr, offs_ptr, S, D, E, stride_o, stride_out,
                    K: tl.constexpr, HAS_GATE: tl.constexpr, HAS_LIMIT: tl.constexpr,
                    BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr, F64: tl.constexpr):
    """out[s, :] = sum_j gate[s, j] * o[inv[s*K + j], :]   (fixed j order -> bitwise deterministic).
    HAS_LIMIT: sorted rows >= offs[E-1] are zero-expert (sentinel idx == E) slots and contribute exactly 0."""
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
        v = tl.load(o_ptr + src[:, None] * stride_o + cols[None, :], mask=mj, other=0.0)
        if F64:
            v = v.to(tl.float64)
        else:
            v = v.to(tl.float32)
        if HAS_GATE:
            gw = tl.load(gate_ptr + rows * K + j, mask=rm, other=0.0)
            if F64:
                gw = gw.to(tl.float64)
            else:
                gw = gw.to(tl.float32)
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
    BF = 32 if _f64(h) else 128  # FP64: BF=64 spilled 4 B for ReLU^2 under --regAllocOptLevel=2
    _act_bwd_kernel[(triton.cdiv(r, BR),)](
        h, dau, gate_r, dh, aw, dgate, r, f, h.stride(0), dau.stride(0), dh.stride(0), aw.stride(0),
        BLOCK_R=BR, BLOCK_F=BF, F64=_f64(h), ACT=act, num_warps=4)
    return dh, aw, dgate


def combine(o: torch.Tensor, inv: torch.Tensor, gate: torch.Tensor | None, s: int, k: int, out_dtype,
            offs: torch.Tensor | None = None):
    d = o.shape[1]
    out = torch.empty(s, d, device=o.device, dtype=out_dtype)
    if s == 0 or d == 0:
        return out
    if o.shape[0] == 0:
        return out.zero_()
    f64 = _f64(o) or out_dtype == torch.float64
    BS, BD = (16, 64) if f64 else (32, 128)
    has_limit = offs is not None and offs.numel() > 0
    _combine_kernel[(triton.cdiv(s, BS), triton.cdiv(d, BD))](
        o, inv, gate if gate is not None else inv, out, offs if has_limit else inv, s, d,
        offs.numel() if has_limit else 1, o.stride(0), out.stride(0),
        K=k, HAS_GATE=gate is not None, HAS_LIMIT=has_limit, BLOCK_S=BS, BLOCK_D=BD, F64=f64, num_warps=4)
    return out


# ----------------------------------------------------------------------------
# Grouped GEMM dispatch (CUTLASS sm100 kernel via torch for BF16; loop fallback otherwise)
# ----------------------------------------------------------------------------


def _use_native(t: torch.Tensor) -> bool:
    return t.is_cuda and t.dtype == torch.bfloat16


def _gmm_rows(a, b_ekn, offs, counts_host=None):
    """Row-grouped: out[rows_e] = a[rows_e] @ b_ekn[e]   (a [R,K], b [E,K,N]) -> [R,N]."""
    if a.shape[0] == 0:
        return a.new_zeros(0, b_ekn.shape[2])
    if _use_native(a):
        return F.grouped_mm(a, b_ekn, offs=offs)
    r, n = a.shape[0], b_ekn.shape[2]
    out = a.new_zeros(r, n)
    starts = [0] + offs.tolist()
    for e in range(b_ekn.shape[0]):
        s0, s1 = starts[e], starts[e + 1]
        if s1 > s0:
            out[s0:s1] = a[s0:s1] @ b_ekn[e]
    return out


def _gmm_k(a_t, b, offs, e):
    """K-grouped (weight grads): out[e] = a_t[:, rows_e] @ b[rows_e]  (a_t [M,R], b [R,N]) -> [E,M,N]."""
    if _use_native(b):
        if b.shape[0] == 0:
            return b.new_zeros(e, a_t.shape[0], b.shape[1])
        return F.grouped_mm(a_t, b, offs=offs)
    out = b.new_zeros(e, a_t.shape[0], b.shape[1])
    starts = [0] + offs.tolist()
    for ex in range(e):
        s0, s1 = starts[ex], starts[ex + 1]
        if s1 > s0:
            out[ex] = a_t[:, s0:s1] @ b[s0:s1]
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
    if BACKEND == "triton" and _use_native(x):
        from .triton_grouped import fc2_rows, gather_fc1_swiglu
        h, a = gather_fc1_swiglu(x, src, w1, offs, save_h=True, tile_map=tm, act=act)
        o = fc2_rows(a, w2, offs, tile_map=tm)
    else:
        xs = x.index_select(0, src)
        h = _gmm_rows(xs, w1.transpose(1, 2), offs)
        a = act_fwd(h, act)
        o = _gmm_rows(a, w2.transpose(1, 2), offs)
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
    if BACKEND == "triton" and _use_native(x):
        from .triton_grouped import dgrad_fc1_rows, gather_dau_dswiglu, wgrad
        tm = (te, ts)
        dh, aw, dgate_r = gather_dau_dswiglu(dout, src, w2, offs, h, gate_r, tile_map=tm, act=act)
        # gate==0 rows are dropped from dW2 (src -> s reads as 0): exact-zero grad even if dY is non-finite
        src_w2 = torch.where(gate_r == 0, torch.full_like(src, s), src)
        dw2 = wgrad(dout, aw, offs, e, src_a=src_w2)     # [E, Dout, F]   (dY rows gathered in-kernel)
        dxs = dgrad_fc1_rows(dh, w1, offs, tile_map=tm)  # [R, Din]
        dw1 = wgrad(dh, x, offs, e, src_b=src)           # [E, H, Din]    (X rows gathered in-kernel)
    else:
        dog = dout.index_select(0, src)
        dau = _gmm_rows(dog, w2, offs)                   # [R, F]
        dh, aw, dgate_r = act_bwd(h, dau, gate_r, act)   # [R,H], [R,F], [R]
        dw2 = _gmm_k(dog.masked_fill((gate_r == 0)[:, None], 0).t(), aw, offs, e)  # [E, Dout, F]
        dxs = _gmm_rows(dh, w1, offs)                    # [R, Din]
        xs = x.index_select(0, src)
        dw1 = _gmm_k(dh.t(), xs, offs, e)                # [E, H, Din]
    dx = combine(dxs, inv, None, s, k, x.dtype, offs)
    dg = dgate_r.index_select(0, inv.long())
    if e > 0:  # zero-expert sentinel slots (sorted rows >= offs[-1]) get exactly zero gate gradient
        dg = torch.where(inv.long() >= offs[-1].long(), torch.zeros_like(dg), dg)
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


_AUTOCAST_LIB.impl("gmoe_expert_ffn_fwd", _fwd_autocast, "AutocastCUDA")
_AUTOCAST_LIB.impl("gmoe_expert_ffn_bwd", _bwd_autocast, "AutocastCUDA")


def expert_ffn(x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
               act: str | int = "swiglu") -> torch.Tensor:
    """Routed experts. x [S,Din], idx [S,k] int32 flat ids, gate [S,k] fp32,
    w1 [E,2F,Din] (swiglu: rows [gate|up]) or [E,F,Din] (relu2), w2 [E,Dout,F] -> [S,Dout] (dtype of x).
    idx == E is a zero-expert sentinel (MoE++-style null expert): no FLOPs, contributes 0, zero gate grad."""
    a = ACTS[act] if isinstance(act, str) else int(act)
    if w1.shape[0] == 0:  # E == 0: every slot is a zero-expert sentinel -> exact zeros (graph-connected)
        tie = x[:0].sum() + gate[:0].sum() + w1.sum() * 0 + w2.sum() * 0
        return x.new_zeros(x.shape[0], w2.shape[1]) + tie.to(x.dtype)
    if not x.is_cuda:
        from .reference import expert_ffn_reference
        return expert_ffn_reference(x, idx, gate, w1, w2, a)
    if idx.dtype != torch.int32:
        if idx.is_cuda and idx.numel() and not torch.cuda.is_current_stream_capturing():
            torch._assert_async(((idx >= 0) & (idx <= w1.shape[0])).all(), "expert id out of range [0, E]")
        # out-of-range ids (only reachable under graph capture) become zero-expert sentinels, never alias expert 0
        idx = torch.where((idx < 0) | (idx > w1.shape[0]), torch.full_like(idx, w1.shape[0]), idx).to(torch.int32)
    # kernels index rows with int64 but per-expert weight offsets / row counts with int32
    if idx.numel() > 2 ** 31 - 4096 or w1.shape[1] * w1.shape[2] >= 2 ** 31 or w2.shape[1] * w2.shape[2] >= 2 ** 31:
        raise ValueError("expert_ffn: routed rows and per-expert weight size must be < 2^31")
    return expert_ffn_fwd(x.contiguous(), idx.contiguous(), gate.contiguous(), w1.contiguous(),
                          w2.contiguous(), a)[0]


def expert_swiglu(x, idx, gate, w1, w2):
    return expert_ffn(x, idx, gate, w1, w2, ACT_SWIGLU)


def expert_relu2(x, idx, gate, w1, w2):
    return expert_ffn(x, idx, gate, w1, w2, ACT_RELU2)
