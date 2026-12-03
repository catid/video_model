"""Task G8 Part A: faster GMoE routed-expert kernels for the 400M H4-K4 GMoE layers (L4..L7), lossless.

Profiled on GB300 (sm_103a), one GMoE layer at 8x8x512 (R = 1,048,576 routed rows, D = 512, F = 384, E = 256):

    production kernel                         ms      what limits it
    _gather_dau_dswiglu (bwd)                 3.49    fused mainloop + SwiGLU-bwd epilogue: 148 regs/thread, ~2 CTAs/SM,
                                                      epilogue never overlaps the MMA (mainloop alone 0.97, epilogue
                                                      alone 0.85 ms)
    _gather_fc1_swiglu (fwd)                  1.65    same structure (2 accumulators + SwiGLU epilogue)
    _grouped_rows (fwd fc2)                   0.76    pointer loads, BK=64
    _combine (fwd out + bwd dx)          2 x  0.41    32x128 tiles, K-loop of strided gathers

G8 replacements (each bit-identical to the production kernel it replaces unless noted):

  * dAu + SwiGLU-bwd split into two kernels sharing ONE buffer:
      - `_g8_dau32_kernel`: TMA (host `TensorDescriptor`) row-grouped GEMM dAu = dOg @ W2_e, fp32 accumulate, fp32
        result written straight into the dH allocation viewed as fp32 [R, F] (same bytes as bf16 [R, 2F]) -> no extra
        memory; 0.73 ms.
      - `_g8_dswiglu_inplace_kernel`: production SwiGLU-bwd epilogue math (same op order: sigmoid, zero-factor
        guards, gate==0 exact-0) on full rows; each program loads all of its rows' fp32 dAu, `debug_barrier`, then
        overwrites them with bf16 dH; writes Aw and the row-dot dgate; 0.87 ms.
      dH / Aw / dgate_r bit-identical to `gather_dau_dswiglu` (dgate: the same 64-column FP32 partials into a
      zeroed [R, F/64] buffer + the same `dgp.sum(1)`).  ~1.6 ms vs 3.49 ms.  dOg is gathered unmasked (dAu / dgate need the raw dY rows,
      exactly as production) and gate==0 rows are zeroed in place afterwards for dW2 (G4's `_zero_gate_rows_`).
  * fc1 stays on the production fused gather+fc1+SwiGLU kernel: a TMA-gather (`desc.gather`) rewrite was
    bit-identical but not faster on realistic (skewed top-k) routing (1.70 vs 1.61 ms).
  * fc2: TMA row-grouped GEMM (BK=32, 4 stages): 0.57 vs 0.76 ms, bit-identical.
  * combine: 4x512 tiles, static K loop: 0.27 vs 0.41 ms, bit-identical (same fixed j order / FP32 accumulate).

The CUTLASS dW1 / dW2 / dXs grouped GEMMs of G4 (4d453a2) are kept unchanged (and G5-B's empty-expert zeroing applies
through the G4 module global `_gmm_k`).

Public API: `patch_walnut_h4k4_g8_gmoe(model)`, `unpatch_walnut_h4k4_g8_gmoe(model)`, `g8_expert_ffn(...)`.
"""
from __future__ import annotations

import types
from typing import Any

import torch
import torch.nn as nn

from second_opt.vos.gmoe import expert_ops as _so_eo
from second_opt.vos.gmoe import triton_grouped as _so_tg
from second_opt.vos.gmoe.layers import RoutedExperts as _SoRoutedExperts

from gb300_speedup_lab.walnut_h4k4_lab import gmoe_bf16_align128_bwd_dw as _g4

try:
    import triton
    import triton.language as tl
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

NS = "walnut_g8"
_G8_COMPILED_KERNELS: dict[Any, Any] = {}
BM = 128  # tile-map row block shared by every row-grouped kernel (production builds the tile map with 128)


def get_g8_compiled_kernels() -> dict[Any, Any]:
    return dict(_G8_COMPILED_KERNELS)


def _record(key: Any, ck: Any) -> None:
    if ck is not None and not torch.cuda.is_current_stream_capturing():
        _G8_COMPILED_KERNELS.setdefault(key, ck)


# =============================================================================
# 1. Triton kernels
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _g8_dau32_kernel(a_desc, b_desc, offs_ptr, te_ptr, ts_ptr, out_ptr, Dout, Fdim, n_chunks,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """out[rows_e, n] (fp32, row stride Fdim) = dOg[rows_e] @ W2_e[:, n]   (W2 viewed [E*Dout, F])."""
        pid = tl.program_id(0)
        pid_m = pid // n_chunks
        pid_n = pid % n_chunks
        e = tl.load(te_ptr + pid_m)
        r0 = tl.load(ts_ptr + pid_m)
        valid = e >= 0
        e = tl.maximum(e, 0)
        r1 = tl.where(valid, tl.load(offs_ptr + e), r0)  # invalid (padding) tiles store nothing
        n0 = pid_n * BN
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, Dout, BK):
            a = a_desc.load([r0, k0])
            b = b_desc.load([e * Dout + k0, n0])
            acc = tl.dot(a, b, acc)
        rows = r0 + tl.arange(0, BM)
        n = n0 + tl.arange(0, BN)
        tl.store(out_ptr + rows.to(tl.int64)[:, None] * Fdim + n[None, :], acc,
                 mask=(rows < r1)[:, None] & (n < Fdim)[None, :])

    @triton.jit
    def _g8_dswiglu_chunk(h_ptr, buf_ptr, aw_ptr, dgp_ptr, rows, rm, gr, dau, fi, Fdim, n64,
                          BLOCK_R: tl.constexpr, BLOCK_F: tl.constexpr):
        cols = fi * BLOCK_F + tl.arange(0, BLOCK_F)
        m = rm[:, None] & (cols[None, :] < Fdim)
        hp = h_ptr + rows[:, None] * (2 * Fdim) + cols[None, :]
        g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
        u = tl.load(hp + Fdim, mask=m, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        silu = g * s
        a = silu * u
        prod = tl.where((a != 0.0) & (dau != 0.0), dau * a, 0.0)  # a=0 -> exact 0 (no inf*0)
        # production stores one partial per 64-column chunk and sums them with torch afterwards (`dgp.sum(1)`)
        part = tl.sum(tl.reshape(prod, [BLOCK_R, BLOCK_F // 64, 64]), axis=2)
        pc = fi * (BLOCK_F // 64) + tl.arange(0, BLOCK_F // 64)
        tl.store(dgp_ptr + rows[:, None] * n64 + pc[None, :], part, mask=rm[:, None])
        da_ = tl.where(gr[:, None] == 0, 0.0, dau * gr[:, None])  # gate=0 -> exact 0 (no inf*0)
        fg = u * (s * (1.0 + g * (1.0 - s)))  # da * (u * silu'): zero factor -> exact 0
        dg = tl.where((da_ == 0.0) | (fg == 0.0), 0.0, da_ * fg)
        du = tl.where((da_ == 0.0) | (silu == 0.0), 0.0, da_ * silu)
        dhp = buf_ptr + rows[:, None] * (2 * Fdim) + cols[None, :]
        tl.store(dhp, dg.to(buf_ptr.dtype.element_ty), mask=m)
        tl.store(dhp + Fdim, du.to(buf_ptr.dtype.element_ty), mask=m)
        tl.store(aw_ptr + rows[:, None] * Fdim + cols[None, :],
                 tl.where(gr[:, None] == 0, 0.0, a * gr[:, None]).to(aw_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _g8_load_dau(d32_ptr, rows, rm, fi, Fdim, BLOCK_F: tl.constexpr):
        cols = fi * BLOCK_F + tl.arange(0, BLOCK_F)
        m = rm[:, None] & (cols[None, :] < Fdim)
        return tl.load(d32_ptr + rows[:, None] * Fdim + cols[None, :], mask=m, other=0.0)

    @triton.jit
    def _g8_dswiglu_inplace_kernel(h_ptr, buf_ptr, gate_ptr, aw_ptr, dgp_ptr, offs_ptr, E, Fdim, n64,
                                   BLOCK_R: tl.constexpr, BLOCK_F: tl.constexpr, NF: tl.constexpr):
        """buf: dH allocation [R, 2F] bf16 whose bytes hold fp32 dAu [R, F] on entry and bf16 dH on exit.

        Production `_gather_dau_dswiglu_kernel` epilogue math (ACT=0, SwiGLU) on BLOCK_R full rows (NF <= 4 chunks
        of BLOCK_F). Rows >= offs[E-1] (zero-expert sentinel slots) are skipped: dH / Aw are left uninitialized
        exactly like production (every consumer is bounded by offs: K-grouped dW GEMMs, row-grouped dXs, combine
        `src < nvalid`, dgate masked by the caller) and their dgate partials stay 0 in the zero-initialized `dgp`."""
        pid = tl.program_id(0)
        rows = (pid * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
        nvalid = tl.load(offs_ptr + (E - 1)).to(tl.int64)
        rm = rows < nvalid
        gr = tl.load(gate_ptr + rows, mask=rm, other=0.0).to(tl.float32)
        d32_ptr = buf_ptr.to(tl.pointer_type(tl.float32))
        # phase 1: every fp32 dAu value this program owns
        d0 = _g8_load_dau(d32_ptr, rows, rm, 0, Fdim, BLOCK_F)
        if NF > 1:
            d1 = _g8_load_dau(d32_ptr, rows, rm, 1, Fdim, BLOCK_F)
        if NF > 2:
            d2 = _g8_load_dau(d32_ptr, rows, rm, 2, Fdim, BLOCK_F)
        if NF > 3:
            d3 = _g8_load_dau(d32_ptr, rows, rm, 3, Fdim, BLOCK_F)
        tl.debug_barrier()  # all dAu reads of this CTA complete before any dH byte of these rows is overwritten
        # phase 2: SwiGLU-bwd epilogue, overwrite in place
        _g8_dswiglu_chunk(h_ptr, buf_ptr, aw_ptr, dgp_ptr, rows, rm, gr, d0, 0, Fdim, n64, BLOCK_R, BLOCK_F)
        if NF > 1:
            _g8_dswiglu_chunk(h_ptr, buf_ptr, aw_ptr, dgp_ptr, rows, rm, gr, d1, 1, Fdim, n64, BLOCK_R, BLOCK_F)
        if NF > 2:
            _g8_dswiglu_chunk(h_ptr, buf_ptr, aw_ptr, dgp_ptr, rows, rm, gr, d2, 2, Fdim, n64, BLOCK_R, BLOCK_F)
        if NF > 3:
            _g8_dswiglu_chunk(h_ptr, buf_ptr, aw_ptr, dgp_ptr, rows, rm, gr, d3, 3, Fdim, n64, BLOCK_R, BLOCK_F)

    @triton.jit
    def _g8_rows_kernel(a_desc, b_desc, offs_ptr, te_ptr, ts_ptr, out_ptr, Kdim, N, n_chunks,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """out[rows_e] = A[rows_e] @ W_e^T   (W [E, N, K] viewed [E*N, K]); production `fc2_rows` semantics."""
        pid = tl.program_id(0)
        pid_m = pid // n_chunks
        pid_n = pid % n_chunks
        e = tl.load(te_ptr + pid_m)
        r0 = tl.load(ts_ptr + pid_m)
        valid = e >= 0
        e = tl.maximum(e, 0)
        r1 = tl.where(valid, tl.load(offs_ptr + e), r0)
        n0 = pid_n * BN
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, Kdim, BK):
            a = a_desc.load([r0, k0])
            b = b_desc.load([e * N + n0, k0])
            acc = tl.dot(a, tl.trans(b), acc)
        rows = r0 + tl.arange(0, BM)
        n = n0 + tl.arange(0, BN)
        tl.store(out_ptr + rows.to(tl.int64)[:, None] * N + n[None, :], acc.to(out_ptr.dtype.element_ty),
                 mask=(rows < r1)[:, None] & (n < N)[None, :])

    @triton.jit
    def _g8_combine_kernel(o_ptr, inv_ptr, gate_ptr, out_ptr, offs_ptr, S, D, E, stride_o, stride_out,
                           K: tl.constexpr, HAS_GATE: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
        """out[s] = sum_j gate[s,j] * o[inv[s*K+j]] (fixed j order, FP32 acc; rows >= offs[E-1] contribute 0)."""
        pid_s = tl.program_id(0)
        pid_d = tl.program_id(1)
        rows = (pid_s * BLOCK_S + tl.arange(0, BLOCK_S)).to(tl.int64)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        rm = rows < S
        m = rm[:, None] & (cols[None, :] < D)
        acc = tl.zeros([BLOCK_S, BLOCK_D], dtype=tl.float32)
        nvalid = tl.load(offs_ptr + (E - 1)).to(tl.int64)
        for j in tl.static_range(K):
            src = tl.load(inv_ptr + rows * K + j, mask=rm, other=0).to(tl.int64)
            mj = m & (src < nvalid)[:, None]
            v = tl.load(o_ptr + src[:, None] * stride_o + cols[None, :], mask=mj, other=0.0).to(tl.float32)
            if HAS_GATE:
                gw = tl.load(gate_ptr + rows * K + j, mask=rm, other=0.0).to(tl.float32)
                v = tl.where(mj, v * gw[:, None], 0.0)
            acc += v
        tl.store(out_ptr + rows[:, None] * stride_out + cols[None, :], acc.to(out_ptr.dtype.element_ty), mask=m)


# Tiles measured on GB300 at R = 1,048,576 (0 B spills, SMEM <= 99 KiB): see module docstring.
_DAU_CFG = dict(BN=128, BK=64, num_warps=4, num_stages=3)
_EPI_CFG = dict(BLOCK_R=8, BLOCK_F=128, num_warps=4)
_FC2_CFG = dict(BN=128, BK=32, num_warps=4, num_stages=4)
_COMBINE_CFG = dict(BLOCK_S=4, num_warps=4)


def _aligned(*ts: torch.Tensor) -> bool:
    return all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in ts)


def _fast_ok(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, act: int, k: int) -> bool:
    if not (_HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16 and w1.dtype == torch.bfloat16
            and w2.dtype == torch.bfloat16 and act == 0):
        return False
    e, two_f, d = (int(v) for v in w1.shape)
    e2, dout, f = (int(v) for v in w2.shape)
    if e != e2 or two_f != 2 * f or e == 0 or e > 65535 or k > 64:
        return False
    return (f % _FC2_CFG["BK"] == 0
            and dout % _FC2_CFG["BN"] == 0 and dout % _DAU_CFG["BK"] == 0 and f % _DAU_CFG["BN"] == 0
            and f % _EPI_CFG["BLOCK_F"] == 0 and f // _EPI_CFG["BLOCK_F"] <= 4 and d * 2 % 16 == 0)


# =============================================================================
# 2. Kernel wrappers
# =============================================================================


def g8_combine(o: torch.Tensor, inv: torch.Tensor, gate: torch.Tensor | None, s: int, k: int, out_dtype,
               offs: torch.Tensor) -> torch.Tensor:
    d = int(o.shape[1])
    if not (_HAS_TRITON and o.is_cuda and o.stride(1) == 1 and offs.numel() > 0 and k <= 64
            and out_dtype in (torch.bfloat16, torch.float16, torch.float32) and o.dtype != torch.float64):
        return _so_eo.combine(o, inv, gate, s, k, out_dtype, offs)
    out = torch.empty(s, d, device=o.device, dtype=out_dtype)
    if s == 0 or d == 0:
        return out
    if o.shape[0] == 0:
        return out.zero_()
    bd = min(512, triton.next_power_of_2(d))
    bs = _COMBINE_CFG["BLOCK_S"]
    ck = _g8_combine_kernel[(triton.cdiv(s, bs), triton.cdiv(d, bd))](
        o, inv, gate if gate is not None else inv, out, offs, s, d, offs.numel(), o.stride(0), out.stride(0),
        K=k, HAS_GATE=gate is not None, BLOCK_S=bs, BLOCK_D=bd, num_warps=_COMBINE_CFG["num_warps"])
    _record(("g8_combine", o.dtype, out_dtype, k, gate is not None, bd), ck)
    return out


def g8_rows(a: torch.Tensor, w: torch.Tensor, offs: torch.Tensor, tm) -> torch.Tensor:
    """a [R, K] @ w_e^T with w [E, N, K] contiguous -> [R, N]  (== production fc2_rows)."""
    r, kdim = int(a.shape[0]), int(a.shape[1])
    e, n_out, _ = (int(v) for v in w.shape)
    out = a.new_empty(r, n_out)
    if r == 0:
        return out
    te, ts = tm
    bn, bk = _FC2_CFG["BN"], _FC2_CFG["BK"]
    ad = TensorDescriptor.from_tensor(a, block_shape=[BM, bk])
    bd = TensorDescriptor.from_tensor(w.view(e * n_out, kdim), block_shape=[bn, bk])
    nch = n_out // bn
    ck = _g8_rows_kernel[(te.numel() * nch,)](ad, bd, offs, te, ts, out, kdim, n_out, nch, BM=BM, BN=bn, BK=bk,
                                               num_warps=_FC2_CFG["num_warps"], num_stages=_FC2_CFG["num_stages"])
    _record(("g8_rows", kdim, n_out), ck)
    return out


def g8_dau_dswiglu(dog: torch.Tensor, w2: torch.Tensor, offs: torch.Tensor, tm, h: torch.Tensor,
                   gate_r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """dog [R, Dout] (contiguous, UNMASKED gathered dY), w2 [E, Dout, F], h [R, 2F], gate_r [R] fp32
    -> (dH [R, 2F] bf16, Aw [R, F] bf16, dgate_r [R] fp32)  ==  production `gather_dau_dswiglu`."""
    r = int(dog.shape[0])
    e, dout, f = (int(v) for v in w2.shape)
    dh = torch.empty_like(h, memory_format=torch.contiguous_format)
    aw = h.new_empty(r, f)
    if r == 0:
        return dh, aw, torch.zeros(0, device=h.device, dtype=torch.float32)
    te, ts = tm
    bn, bk = _DAU_CFG["BN"], _DAU_CFG["BK"]
    ad = TensorDescriptor.from_tensor(dog, block_shape=[BM, bk])
    bd = TensorDescriptor.from_tensor(w2.view(e * dout, f), block_shape=[bk, bn])
    nch = f // bn
    d32 = dh.view(torch.float32)  # [R, F] fp32 aliasing the dH bytes
    ck = _g8_dau32_kernel[(te.numel() * nch,)](ad, bd, offs, te, ts, d32, dout, f, nch, BM=BM, BN=bn, BK=bk,
                                                num_warps=_DAU_CFG["num_warps"], num_stages=_DAU_CFG["num_stages"])
    _record(("g8_dau32", dout, f), ck)
    br, bf = _EPI_CFG["BLOCK_R"], _EPI_CFG["BLOCK_F"]
    n64 = f // 64
    dgp = torch.zeros(r, n64, device=h.device, dtype=torch.float32)  # rows >= offs[-1] (sentinel) stay 0
    ck = _g8_dswiglu_inplace_kernel[(triton.cdiv(r, br),)](h, dh, gate_r, aw, dgp, offs, e, f, n64,
                                                            BLOCK_R=br, BLOCK_F=bf, NF=f // bf,
                                                            num_warps=_EPI_CFG["num_warps"])
    _record(("g8_dswiglu_inplace", f), ck)
    return dh, aw, dgp.sum(1)  # same 64-column partials + same torch reduction as production


# =============================================================================
# 3. Custom ops (same contract as G4 / production: forward outputs + saved metadata)
# =============================================================================


@torch.library.custom_op(f"{NS}::gmoe_expert_ffn_fwd_v1", mutates_args=())
def g8_expert_ffn_fwd(
    x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, act: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s, k = (int(v) for v in idx.shape)
    if not (_fast_ok(x, w1, w2, act, k) and _aligned(x, w1, w2)):
        return _so_eo.expert_ffn_fwd(x, idx, gate, w1, w2, act)
    e = int(w1.shape[0])
    perm, inv, offs = _so_eo._route_meta(idx, e)
    tm = _so_tg.build_tile_map(offs, perm.numel(), BM)
    h, a = _so_tg.gather_fc1_swiglu(x, perm // k, w1, offs, save_h=True, tile_map=tm, act=act)  # production fc1
    o = g8_rows(a, w2, offs, tm)
    del a
    out = g8_combine(o, inv, gate.reshape(-1).contiguous(), s, k, x.dtype, offs)
    return out, h, perm, inv, offs, tm[0], tm[1]


@g8_expert_ffn_fwd.register_fake
def _(x, idx, gate, w1, w2, act):
    s, k = idx.shape
    r = s * k
    p = (r + BM - 1) // BM + w1.shape[0]
    return (x.new_empty(s, w2.shape[1]), x.new_empty(r, w1.shape[1]), idx.new_empty(r, dtype=torch.int64),
            idx.new_empty(r, dtype=torch.int32), idx.new_empty(w1.shape[0], dtype=torch.int32),
            idx.new_empty(p, dtype=torch.int32), idx.new_empty(p, dtype=torch.int32))


def _bwd_impl(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act):
    s = int(dout.shape[0])
    e = int(w1.shape[0])
    dout = dout.to(x.dtype).contiguous()
    src = perm // k
    gate_r = gate.reshape(-1).index_select(0, perm).contiguous()
    dog, xs = _g4._gather2(dout, x, src)                  # UNMASKED dOg: dAu / dgate see raw dY rows (production)
    dh, aw, dgate_r = g8_dau_dswiglu(dog, w2, offs, (te, ts), h, gate_r)
    _g4._zero_gate_rows_(dog, gate_r)                     # gate==0 rows dropped from dW2 (production, NaN-safe)
    dw2 = _g4._gmm_k(dog.t(), aw, offs, e)
    del dog, aw
    dw1 = _g4._gmm_k(dh.t(), xs, offs, e)
    del xs
    dxs = _g4._gmm_rows(dh, w1, offs)
    dx = g8_combine(dxs, inv, None, s, k, x.dtype, offs)
    dg = dgate_r.index_select(0, inv.long())
    if e > 0:
        dg = torch.where(inv.long() >= offs[-1].long(), torch.zeros_like(dg), dg)
    return dx, dg.view(s, k).to(gate.dtype), dw1.to(w1.dtype), dw2.to(w2.dtype)


@torch.library.custom_op(f"{NS}::gmoe_expert_ffn_bwd_v1", mutates_args=())
def g8_expert_ffn_bwd(
    dout: torch.Tensor, x: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, h: torch.Tensor,
    perm: torch.Tensor, inv: torch.Tensor, offs: torch.Tensor, te: torch.Tensor, ts: torch.Tensor, k: int, act: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (_fast_ok(x, w1, w2, act, k) and _aligned(x, w1, w2, h)):
        return _g4.g4_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act, False)
    return _bwd_impl(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act)


@g8_expert_ffn_bwd.register_fake
def _(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act):
    return x.new_empty(x.shape), gate.new_empty(gate.shape), w1.new_empty(w1.shape), w2.new_empty(w2.shape)


def _setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x, idx, gate, w1, w2, act = inputs
    _, h, perm, inv, offs, te, ts = output
    ctx.mark_non_differentiable(h, perm, inv, offs, te, ts)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, gate, w1, w2, h, perm, inv, offs, te, ts)
    ctx.k = int(idx.shape[1])
    ctx.act = int(act)


def _backward(ctx: Any, dout, _dh, _dperm, _dinv, _doffs, _dte, _dts):
    x, gate, w1, w2, h, perm, inv, offs, te, ts = ctx.saved_tensors
    if dout is None:
        dout = torch.zeros(x.shape[0], w2.shape[1], device=x.device, dtype=x.dtype)
    if not (x.is_cuda and x.dtype == torch.bfloat16):
        dx, dgate, dw1, dw2 = _so_eo.expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, ctx.k, ctx.act)
    else:
        dx, dgate, dw1, dw2 = g8_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, ctx.k, ctx.act)
    return dx, None, dgate, dw1, dw2, None


g8_expert_ffn_fwd.register_autograd(_backward, setup_context=_setup_ctx)

_AUTOCAST_LIB = torch.library.Library(NS, "IMPL")


def _ac_cast(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dt) if t.dtype in (torch.float16, torch.bfloat16, torch.float32) else t


def _fwd_autocast(x, idx, gate, w1, w2, act):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return g8_expert_ffn_fwd(_ac_cast(x, dt), idx, gate if gate.dtype == torch.float64 else gate.float(),
                                 _ac_cast(w1, dt), _ac_cast(w2, dt), act)


def _bwd_autocast(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act):
    with torch.amp.autocast("cuda", enabled=False):
        return g8_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act)


_AUTOCAST_LIB.impl("gmoe_expert_ffn_fwd_v1", _fwd_autocast, "AutocastCUDA")
_AUTOCAST_LIB.impl("gmoe_expert_ffn_bwd_v1", _bwd_autocast, "AutocastCUDA")


def g8_expert_ffn(x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
                  act: str | int = "swiglu") -> torch.Tensor:
    """Drop-in for `expert_ffn` / G4 `g4_expert_ffn(dau_mode="exact")` with the G8 kernels."""
    a = _so_eo.ACTS[act] if isinstance(act, str) else int(act)
    if w1.shape[0] == 0 or not x.is_cuda:
        return _so_eo.expert_ffn(x, idx, gate, w1, w2, a)
    if idx.dtype != torch.int32:
        if idx.is_cuda and idx.numel() and not torch.cuda.is_current_stream_capturing():
            torch._assert_async(((idx >= 0) & (idx <= w1.shape[0])).all(), "expert id out of range [0, E]")
        idx = torch.where((idx < 0) | (idx > w1.shape[0]), torch.full_like(idx, w1.shape[0]), idx).to(torch.int32)
    if idx.numel() > 2 ** 31 - 4096 or w1.shape[1] * w1.shape[2] >= 2 ** 31 or w2.shape[1] * w2.shape[2] >= 2 ** 31:
        raise ValueError("g8_expert_ffn: routed rows and per-expert weight size must be < 2^31")
    return g8_expert_ffn_fwd(x.contiguous(), idx.contiguous(), gate.contiguous(), w1.contiguous(), w2.contiguous(), a)[0]


# =============================================================================
# 4. Reversible instance-level patcher
# =============================================================================

_TAG = "_g8_gmoe_orig_forward"


def _g8_routed_experts_forward(self: nn.Module, x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, *,
                               route: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
    use_gluon = bool(getattr(self, "use_gluon_fc2_combine_tma", False)) or (
        bool(getattr(self, "use_gluon_infer_resident", False)) and (not self.training) and (not torch.is_grad_enabled())
    )
    if (use_gluon or not (x.is_cuda and x.dtype == torch.bfloat16) or not bool(getattr(self, "_g8_enabled", True))
            or int(getattr(self, "act", 0)) != 0 or str(getattr(self, "_g4_dau_mode", "exact")) == "fast"):
        return self.__dict__[_TAG](x, idx, gate, route=route)
    w1 = self.w1.to(x.dtype) if self.w1.dtype != x.dtype else self.w1
    w2 = self.w2.to(x.dtype) if self.w2.dtype != x.dtype else self.w2
    return g8_expert_ffn(x, idx, gate, w1, w2, self.act)


def patch_walnut_h4k4_g8_gmoe(model: nn.Module, *, enabled: bool = True) -> dict[str, Any]:
    """Route every `RoutedExperts` (SwiGLU, BF16 CUDA) through the G8 kernels; G4 `dau_mode="fast"` instances and
    Gluon / non-BF16 paths fall through to whatever forward was installed before (G4 or production)."""
    raw = _g4._unwrap(model)
    n = 0
    for mod in raw.modules():
        if isinstance(mod, _SoRoutedExperts):
            if _TAG not in mod.__dict__:
                mod.__dict__[_TAG] = mod.forward
                mod.forward = types.MethodType(_g8_routed_experts_forward, mod)
            mod._g8_enabled = bool(enabled)
            n += 1
    return {"patched_routed_experts": n, "enabled": bool(enabled)}


def unpatch_walnut_h4k4_g8_gmoe(model: nn.Module) -> dict[str, Any]:
    raw = _g4._unwrap(model)
    n = 0
    for mod in raw.modules():
        if isinstance(mod, _SoRoutedExperts) and _TAG in mod.__dict__:
            prev = mod.__dict__.pop(_TAG)
            if isinstance(prev, types.MethodType) and prev.__self__ is mod and prev.__func__ is _SoRoutedExperts.forward:
                mod.__dict__.pop("forward", None)
            else:
                mod.forward = prev
            mod.__dict__.pop("_g8_enabled", None)
            n += 1
    return {"unpatched_routed_experts": n}
