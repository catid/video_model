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
                           K: tl.constexpr, HAS_GATE: tl.constexpr, MASK_G0: tl.constexpr, GATE_MASK_ONLY: tl.constexpr,
                           BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
        """out[s] = sum_j gate[s,j] * o[inv[s*K+j]] (fixed j order, FP32 acc; rows >= offs[E-1] contribute 0).

        MASK_G0: `gate == 0` routes are masked out (never loaded) instead of multiplied by 0 -> NaN/Inf-safe
        (Walnut `_combine_kernel` semantics). GATE_MASK_ONLY: mask `gate == 0` routes but do not scale (dX combine)."""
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
            mj = m & (src < nvalid)[:, None] & (src >= 0)[:, None]
            if HAS_GATE:
                gw = tl.load(gate_ptr + rows * K + j, mask=rm, other=0.0).to(tl.float32)
                if MASK_G0:
                    mj = mj & (gw != 0.0)[:, None]
            v = tl.load(o_ptr + src[:, None] * stride_o + cols[None, :], mask=mj, other=0.0).to(tl.float32)
            if HAS_GATE:
                if GATE_MASK_ONLY:
                    v = tl.where(mj, v, 0.0)
                else:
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
               offs: torch.Tensor, *, mask_gate0: bool = False, gate_mask_only: bool = False) -> torch.Tensor:
    """`mask_gate0`: gate==0 routes masked instead of scaled by 0 (NaN-safe fwd); `gate_mask_only`: dX combine that
    only masks gate==0 routes (both Walnut semantics; identical values for finite inputs)."""
    d = int(o.shape[1])
    if gate_mask_only:
        assert gate is not None
        mask_gate0 = True
    if not (_HAS_TRITON and o.is_cuda and o.stride(1) == 1 and offs.numel() > 0 and k <= 64
            and out_dtype in (torch.bfloat16, torch.float16, torch.float32) and o.dtype != torch.float64):
        if mask_gate0 and gate is not None:
            g0 = gate.reshape(-1) == 0
            o_m = o.index_select(0, inv.long().clamp(0, max(int(o.shape[0]) - 1, 0))) if o.shape[0] else o
            if o.shape[0]:
                live = (~g0) & (inv.long() < offs[-1].long()) & (inv.long() >= 0)
                gw = gate.reshape(-1).to(o_m.dtype if o_m.dtype == torch.float64 else torch.float32)
                o_m = torch.where(live[:, None], o_m.to(gw.dtype) * (1.0 if gate_mask_only else gw[:, None]), 0.0)
                return o_m.view(s, k, d).sum(1).to(out_dtype)
            return torch.zeros(s, d, device=o.device, dtype=out_dtype)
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
        K=k, HAS_GATE=gate is not None, MASK_G0=bool(mask_gate0 and gate is not None),
        GATE_MASK_ONLY=bool(gate_mask_only), BLOCK_S=bs, BLOCK_D=bd, num_warps=_COMBINE_CFG["num_warps"])
    _record(("g8_combine", o.dtype, out_dtype, k, gate is not None, bool(mask_gate0), bool(gate_mask_only), bd), ck)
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
    out = g8_combine(o, inv, gate.reshape(-1).contiguous(), s, k, x.dtype, offs, mask_gate0=True)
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
    _g4._zero_gate_rows_(xs, gate_r)                      # ... and from dW1 (their dH rows are exact 0 anyway)
    dw2 = _g4._gmm_k(dog.t(), aw, offs, e)
    del dog, aw
    dw1 = _g4._gmm_k(dh.t(), xs, offs, e)
    del xs
    dxs = _g4._gmm_rows(dh, w1, offs)
    dx = g8_combine(dxs, inv, gate.reshape(-1).contiguous(), s, k, x.dtype, offs, gate_mask_only=True)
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
# 3b. v2 op (Task G9-A): FP32 master weights at the autograd boundary (direct FP32 dW1 / dW2), persistent BF16
#     weight shadows, presorted-route reuse, NaN-safe gate==0 / sentinel masking  (Walnut `expert_ffn_fast_*` contract)
# =============================================================================
#
# dau_impl: 0 = G8 split dAu + in-place dSwiGLU (default), 1 = production fused `gather_dau_dswiglu` (G4 exact),
#           2 = CUTLASS BF16 dAu + upstream `act_bwd` (G4 fast; dAu rounded to BF16 before the router-grad dot).
DAU_G8, DAU_PROD_FUSED, DAU_CUTLASS_BF16 = 0, 1, 2


def _empty_i32(ref: torch.Tensor) -> torch.Tensor:
    return torch.empty((0,), device=ref.device, dtype=torch.int32)


def _compute_weight(w: torch.Tensor, sh: torch.Tensor, has_shadow: bool, dt: torch.dtype) -> tuple[torch.Tensor, bool]:
    """(BF16 compute copy, allocated?) -- valid shadow, else `w` itself when already BF16 contiguous, else a cast."""
    if has_shadow and sh.dtype == dt and sh.is_contiguous() and sh.shape == w.shape:
        return sh, False
    if w.dtype == dt and w.is_contiguous():
        return w, False
    return w.to(dt).contiguous(), True


def _route_full(idx: torch.Tensor, e: int, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    perm, inv, offs = _so_eo._route_meta(idx, e)
    src = torch.div(perm, k, rounding_mode="floor").to(torch.int32)
    slot = (perm - src.to(perm.dtype) * k).to(torch.int32)
    return src, slot, inv.to(torch.int32), offs.to(torch.int32)


@torch.library.custom_op(f"{NS}::gmoe_expert_ffn_fwd_v2", mutates_args=())
def g8_expert_ffn_fwd_v2(
    x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    w1_bf16: torch.Tensor, w2_bf16: torch.Tensor, has_shadow: bool, has_route: bool,
    r_src: torch.Tensor, r_slot: torch.Tensor, r_inv: torch.Tensor, r_offs: torch.Tensor, act: int, dau_impl: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (out, h, w1_c*, w2_c*, src*, slot*, inv*, offs*, tile_e, tile_s); `*` outputs are empty when they would
    alias an input (shadow / BF16 master reused, presorted route reused) -- setup_context picks the input instead."""
    s, k = (int(v) for v in idx.shape)
    e = int(w1.shape[0])
    if has_route:
        src, slot, inv, offs = r_src, r_slot, r_inv, r_offs
        o_src, o_slot, o_inv, o_offs = _empty_i32(idx), _empty_i32(idx), _empty_i32(idx), _empty_i32(idx)
    else:
        src, slot, inv, offs = _route_full(idx, e, k)
        o_src, o_slot, o_inv, o_offs = src, slot, inv, offs
    w1_c, a1 = _compute_weight(w1, w1_bf16, has_shadow, x.dtype)
    w2_c, a2 = _compute_weight(w2, w2_bf16, has_shadow, x.dtype)
    o_w1 = w1_c if a1 else x.new_empty((0,))
    o_w2 = w2_c if a2 else x.new_empty((0,))
    r = int(src.numel())
    tm = _so_tg.build_tile_map(offs, r, BM)
    gflat = gate.reshape(-1).contiguous()
    if _fast_ok(x, w1_c, w2_c, act, k) and _aligned(x, w1_c, w2_c):
        h, a = _so_tg.gather_fc1_swiglu(x, src, w1_c, offs, save_h=True, tile_map=tm, act=act)
        o = g8_rows(a, w2_c, offs, tm)
        del a
    else:  # FP32 / FP64 / ReLU^2 / odd dims: exact upstream kernels on the same routing
        xs = x.index_select(0, src.long())
        h = _so_eo._gmm_rows(xs, w1_c.transpose(1, 2), offs)
        o = _so_eo._gmm_rows(_so_eo.act_fwd(h, act), w2_c.transpose(1, 2), offs)
    out = g8_combine(o, inv, gflat if gflat.dtype != torch.float64 else gflat, s, k, x.dtype, offs, mask_gate0=True)
    return out, h, o_w1, o_w2, o_src, o_slot, o_inv, o_offs, tm[0], tm[1]


@g8_expert_ffn_fwd_v2.register_fake
def _(x, idx, gate, w1, w2, w1_bf16, w2_bf16, has_shadow, has_route, r_src, r_slot, r_inv, r_offs, act, dau_impl):
    s, k = idx.shape
    r = s * k
    e = w1.shape[0]
    p = (r + BM - 1) // BM + e

    def _alloc(w, sh):
        reuse = (has_shadow and sh.dtype == x.dtype and sh.is_contiguous() and sh.shape == w.shape) or (
            w.dtype == x.dtype and w.is_contiguous())
        return x.new_empty((0,)) if reuse else x.new_empty(w.shape)

    ri = (lambda n: idx.new_empty((0,), dtype=torch.int32)) if has_route else (
        lambda n: idx.new_empty((n,), dtype=torch.int32))
    return (x.new_empty(s, w2.shape[1]), x.new_empty(r, w1.shape[1]), _alloc(w1, w1_bf16), _alloc(w2, w2_bf16),
            ri(r), ri(r), ri(r), ri(e), idx.new_empty(p, dtype=torch.int32), idx.new_empty(p, dtype=torch.int32))


def _wgrad(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, e: int, fp32: bool) -> torch.Tensor:
    """dW[e] = a[rows_e]^T @ b[rows_e] (a [R,M], b [R,N] contiguous); empty experts are exact zeros on every path."""
    return _g4._gmm_k(a.t(), b, offs, e, out_dtype=(torch.float32 if fp32 else None))


def _bwd_v2_impl(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl, dw1_fp32, dw2_fp32):
    s = int(dout.shape[0])
    e = int(w1_c.shape[0])
    dout = dout.to(x.dtype).contiguous()
    perm = src.long() * int(k) + slot.long()
    gflat = gate.reshape(-1).contiguous()
    gate_r = gflat.index_select(0, perm).float().contiguous()
    fast = _fast_ok(x, w1_c, w2_c, act, k) and _aligned(x, w1_c, w2_c, h)
    if not fast:
        # FP32 / FP64 / ReLU^2 / odd dims: upstream row-grouped GEMMs + `act_bwd` on the same routing, with the same
        # NaN-safe masking as the fast path (gate==0 rows out of dW1/dW2/dX; sentinel rows never enter a group) and
        # dW accumulated / emitted in the masters' precision (empty experts exact 0).
        src_l = src.long()
        dead = (gate_r == 0)[:, None]
        dog = dout.index_select(0, src_l)
        dau = _so_eo._gmm_rows(dog, w2_c, offs)
        dh, aw, dgate_r = _so_eo.act_bwd(h, dau, gate_r.to(dau.dtype) if dau.dtype == torch.float64 else gate_r, act)
        del dau
        dh = dh.masked_fill(dead, 0)
        dog = dog.masked_fill(dead, 0)
        xs = x.index_select(0, src_l)
        dw2 = _wgrad(dog, aw, offs, e, dw2_fp32 and aw.dtype != torch.float64)
        dw1 = _wgrad(dh, xs, offs, e, dw1_fp32 and xs.dtype != torch.float64)
        del dog, aw, xs
        dxs = _so_eo._gmm_rows(dh, w1_c, offs)
        dx = g8_combine(dxs, inv, gflat, s, int(k), x.dtype, offs, gate_mask_only=True)
        inv_l = inv.long()
        dg = dgate_r.index_select(0, inv_l.clamp(0, max(int(dgate_r.shape[0]) - 1, 0)))
        if e > 0:
            dg = torch.where((inv_l >= 0) & (inv_l < offs[-1].long()), dg, torch.zeros_like(dg))
        return dx, dg.view(s, int(k)).to(gate.dtype), dw1, dw2
    dog, xs = _g4._gather2(dout, x, src)                  # UNMASKED dOg: dAu / dgate see raw dY rows (production)
    if dau_impl == DAU_PROD_FUSED:
        dh, aw, dgate_r = _so_tg.gather_dau_dswiglu(dout, src, w2_c, offs, h, gate_r, tile_map=(te, ts), act=act)
    elif dau_impl == DAU_CUTLASS_BF16:
        dau = _g4._gmm_rows(dog, w2_c, offs)
        dh, aw, dgate_r = _so_eo.act_bwd(h, dau, gate_r, act)
        del dau
    else:
        dh, aw, dgate_r = g8_dau_dswiglu(dog, w2_c, offs, (te, ts), h, gate_r)
    # NaN/Inf-safe dW: gate==0 (dropped) routes contribute exact 0 to dW2 AND dW1 (Walnut `src_w2 = -1` semantics);
    # sentinel rows >= offs[-1] never enter a K-group.
    _g4._zero_gate_rows_(dog, gate_r)
    _g4._zero_gate_rows_(xs, gate_r)
    dw2 = _wgrad(dog, aw, offs, e, dw2_fp32)
    del dog, aw
    dw1 = _wgrad(dh, xs, offs, e, dw1_fp32)
    del xs
    dxs = _g4._gmm_rows(dh, w1_c, offs)
    dx = g8_combine(dxs, inv, gflat, s, int(k), x.dtype, offs, gate_mask_only=True)
    inv_l = inv.long()
    dg = dgate_r.index_select(0, inv_l.clamp(0, max(int(dgate_r.shape[0]) - 1, 0)))
    if e > 0:
        dg = torch.where((inv_l >= 0) & (inv_l < offs[-1].long()), dg, torch.zeros_like(dg))
    return dx, dg.view(s, int(k)).to(gate.dtype), dw1, dw2


@torch.library.custom_op(f"{NS}::gmoe_expert_ffn_bwd_v2", mutates_args=())
def g8_expert_ffn_bwd_v2(
    dout: torch.Tensor, x: torch.Tensor, gate: torch.Tensor, w1_c: torch.Tensor, w2_c: torch.Tensor, h: torch.Tensor,
    src: torch.Tensor, slot: torch.Tensor, inv: torch.Tensor, offs: torch.Tensor, te: torch.Tensor, ts: torch.Tensor,
    k: int, act: int, dau_impl: int, dw1_fp32: bool, dw2_fp32: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _bwd_v2_impl(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl, dw1_fp32,
                        dw2_fp32)


@g8_expert_ffn_bwd_v2.register_fake
def _(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl, dw1_fp32, dw2_fp32):
    return (x.new_empty(x.shape), gate.new_empty(gate.shape),
            w1_c.new_empty(w1_c.shape, dtype=torch.float32 if dw1_fp32 else w1_c.dtype),
            w2_c.new_empty(w2_c.shape, dtype=torch.float32 if dw2_fp32 else w2_c.dtype))


def _setup_ctx_v2(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    (x, idx, gate, w1, w2, w1_bf16, w2_bf16, has_shadow, has_route, r_src, r_slot, r_inv, r_offs, act,
     dau_impl) = inputs
    _, h, o_w1, o_w2, o_src, o_slot, o_inv, o_offs, te, ts = output
    ctx.mark_non_differentiable(h, o_w1, o_w2, o_src, o_slot, o_inv, o_offs, te, ts)
    ctx.set_materialize_grads(False)
    w1_c = o_w1 if o_w1.numel() else (w1_bf16 if (has_shadow and w1_bf16.dtype == x.dtype and w1_bf16.is_contiguous()
                                                     and w1_bf16.shape == w1.shape) else w1)
    w2_c = o_w2 if o_w2.numel() else (w2_bf16 if (has_shadow and w2_bf16.dtype == x.dtype and w2_bf16.is_contiguous()
                                                     and w2_bf16.shape == w2.shape) else w2)
    if has_route:
        src, slot, inv, offs = r_src, r_slot, r_inv, r_offs
    else:
        src, slot, inv, offs = o_src, o_slot, o_inv, o_offs
    ctx.save_for_backward(x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts)
    ctx.k = int(idx.shape[1])
    ctx.act = int(act)
    ctx.dau_impl = int(dau_impl)
    ctx.w_dtypes = (w1.dtype, w2.dtype)


def _backward_v2(ctx: Any, dout, *_unused):
    x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts = ctx.saved_tensors
    if dout is None:
        dout = torch.zeros(x.shape[0], w2_c.shape[1], device=x.device, dtype=x.dtype)
    w1_dt, w2_dt = ctx.w_dtypes
    dx, dgate, dw1, dw2 = g8_expert_ffn_bwd_v2(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, ctx.k,
                                               ctx.act, ctx.dau_impl, w1_dt == torch.float32, w2_dt == torch.float32)
    if dw1.dtype != w1_dt:
        dw1 = dw1.to(w1_dt)
    if dw2.dtype != w2_dt:
        dw2 = dw2.to(w2_dt)
    return dx, None, dgate, dw1, dw2, None, None, None, None, None, None, None, None, None, None


g8_expert_ffn_fwd_v2.register_autograd(_backward_v2, setup_context=_setup_ctx_v2)


def _fwd_v2_autocast(x, idx, gate, w1, w2, w1_bf16, w2_bf16, has_shadow, has_route, r_src, r_slot, r_inv, r_offs,
                     act, dau_impl):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        # master weights keep their storage dtype across the autograd boundary -> backward emits FP32 dW directly
        return g8_expert_ffn_fwd_v2(_ac_cast(x, dt), idx, gate if gate.dtype == torch.float64 else gate.float(),
                                    w1, w2, w1_bf16, w2_bf16, has_shadow, has_route, r_src, r_slot, r_inv, r_offs,
                                    act, dau_impl)


def _bwd_v2_autocast(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl, dw1_fp32,
                     dw2_fp32):
    with torch.amp.autocast("cuda", enabled=False):
        return g8_expert_ffn_bwd_v2(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl,
                                    dw1_fp32, dw2_fp32)


_AUTOCAST_LIB.impl("gmoe_expert_ffn_fwd_v2", _fwd_v2_autocast, "AutocastCUDA")
_AUTOCAST_LIB.impl("gmoe_expert_ffn_bwd_v2", _bwd_v2_autocast, "AutocastCUDA")


def _extract_presorted_route(route: dict[str, torch.Tensor] | None, s: int, k: int, e: int,
                             device: torch.device) -> tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Walnut `fused_grouped_topk_route(compute_sort=True)` metadata (`sorted_tok`, `sorted_slot`, `inv`, `offs`)."""
    empty_i = torch.empty((0,), device=device, dtype=torch.int32)
    if route is None:
        return False, empty_i, empty_i, empty_i, empty_i
    src, slot, inv, offs = (route.get(n) for n in ("sorted_tok", "sorted_slot", "inv", "offs"))
    if all(isinstance(t, torch.Tensor) and t.device == device for t in (src, slot, inv, offs)) and (
        src.numel() == s * k and slot.numel() == s * k and inv.numel() == s * k and offs.numel() >= e
    ):
        return (True, src.to(torch.int32).reshape(-1).contiguous(), slot.to(torch.int32).reshape(-1).contiguous(),
                inv.to(torch.int32).reshape(-1).contiguous(), offs[:e].to(torch.int32).contiguous())
    return False, empty_i, empty_i, empty_i, empty_i


def g8_expert_ffn_v2(x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
                     act: str | int = "swiglu", *, route: dict[str, torch.Tensor] | None = None,
                     w1_bf16: torch.Tensor | None = None, w2_bf16: torch.Tensor | None = None,
                     dau_impl: int = DAU_G8) -> torch.Tensor:
    """Routed experts with FP32 (or any) master weights `w1`/`w2` at the autograd boundary: forward computes on the
    valid BF16 shadows (else one cast), backward returns dW in the masters' dtype (FP32 accumulate, FP32 out)."""
    a = _so_eo.ACTS[act] if isinstance(act, str) else int(act)
    if w1.shape[0] == 0 or not x.is_cuda or x.shape[0] == 0:
        return _so_eo.expert_ffn(x, idx, gate, w1.to(x.dtype) if w1.dtype != x.dtype else w1,
                                 w2.to(x.dtype) if w2.dtype != x.dtype else w2, a)
    if (not torch.compiler.is_compiling()) and idx.numel() and not torch.cuda.is_current_stream_capturing():
        torch._assert_async(((idx >= 0) & (idx <= w1.shape[0])).all(), "expert id out of range [0, E]")
    idx = torch.where((idx < 0) | (idx > w1.shape[0]), torch.full_like(idx, w1.shape[0]), idx).to(torch.int32)
    if idx.numel() > 2 ** 31 - 4096 or w1.shape[1] * w1.shape[2] >= 2 ** 31 or w2.shape[1] * w2.shape[2] >= 2 ** 31:
        raise ValueError("g8_expert_ffn_v2: routed rows and per-expert weight size must be < 2^31")
    s, k = int(idx.shape[0]), int(idx.shape[1])
    has_route, r_src, r_slot, r_inv, r_offs = _extract_presorted_route(route, s, k, int(w1.shape[0]), x.device)
    has_shadow = bool(w1_bf16 is not None and w2_bf16 is not None and w1_bf16.device == x.device
                      and w2_bf16.device == x.device and w1_bf16.shape == w1.shape and w2_bf16.shape == w2.shape)
    empty_w = x.new_empty((0,))
    return g8_expert_ffn_fwd_v2(
        x.contiguous(), idx.contiguous(), gate.contiguous(), w1.contiguous(), w2.contiguous(),
        w1_bf16.contiguous() if has_shadow else empty_w, w2_bf16.contiguous() if has_shadow else empty_w,
        has_shadow, has_route, r_src, r_slot, r_inv, r_offs, a, int(dau_impl))[0]


def _gluon_dims_ok(mod: nn.Module) -> bool:
    """Walnut `RoutedExperts.forward` (layers.py:529): Gluon tcgen05 kernels only engage when d_in/d_out/d_ff <= 256."""
    return (int(getattr(mod, "d_in", 1 << 30)) <= 256 and int(getattr(mod, "d_out", 1 << 30)) <= 256
            and int(getattr(mod, "d_ff", 1 << 30)) <= 256)


def routed_experts_uses_gluon(mod: nn.Module, x: torch.Tensor) -> bool:
    ok = _gluon_dims_ok(mod)
    return bool(ok and (bool(getattr(mod, "use_gluon_fc2_combine_tma", False)) or (
        bool(getattr(mod, "use_gluon_infer_resident", False)) and (not mod.training) and (not torch.is_grad_enabled()))))


def valid_bf16_shadows(mod: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    fn = getattr(mod, "_get_valid_bf16_shadows", None)
    if callable(fn):
        try:
            return fn(x.device, x.dtype)
        except Exception:  # pragma: no cover
            return None, None
    return None, None


# =============================================================================
# 4. Reversible instance-level patcher
# =============================================================================

_TAG = "_g8_gmoe_orig_forward"


def _g8_routed_experts_forward(self: nn.Module, x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, *,
                               route: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
    if (routed_experts_uses_gluon(self, x) or not (x.is_cuda and x.dtype == torch.bfloat16)
            or not bool(getattr(self, "_g8_enabled", True)) or int(getattr(self, "act", 0)) != 0
            or str(getattr(self, "_g4_dau_mode", "exact")) == "fast"):
        return self.__dict__[_TAG](x, idx, gate, route=route)
    w1_sh, w2_sh = valid_bf16_shadows(self, x)
    if torch.is_grad_enabled() and not bool(getattr(self, "_g8_fp32_wgrad", True)):
        # opt-in legacy mode: BF16 dW through the BF16 cast (CUTLASS grouped_mm), as shipped in 28bdca0
        w1 = self.w1.to(x.dtype) if self.w1.dtype != x.dtype else self.w1
        w2 = self.w2.to(x.dtype) if self.w2.dtype != x.dtype else self.w2
        return g8_expert_ffn_v2(x, idx, gate, w1, w2, self.act, route=route, dau_impl=DAU_G8)
    return g8_expert_ffn_v2(x, idx, gate, self.w1, self.w2, self.act, route=route, w1_bf16=w1_sh, w2_bf16=w2_sh,
                            dau_impl=DAU_G8)


def patch_walnut_h4k4_g8_gmoe(model: nn.Module, *, enabled: bool = True, fp32_wgrad: bool = True) -> dict[str, Any]:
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
            mod._g8_fp32_wgrad = bool(fp32_wgrad)
            n += 1
    return {"patched_routed_experts": n, "enabled": bool(enabled), "fp32_wgrad": bool(fp32_wgrad)}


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
            mod.__dict__.pop("_g8_fp32_wgrad", None)
            n += 1
    return {"unpatched_routed_experts": n}
