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

import sys
import types
from typing import Any

import torch
import torch.nn as nn

from second_opt.vos.gmoe import expert_ops as _so_eo
from second_opt.vos.gmoe import triton_grouped as _so_tg
from second_opt.vos.gmoe.layers import RoutedExperts as _SoRoutedExperts

from second_opt.vos.sm103_speedups import gmoe_bf16_align128_bwd_dw as _g4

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
        a_fwd = a.to(buf_ptr.dtype.element_ty).to(tl.float32)
        # Stage-0 inactive-route finite guard (`reference.py:52`): when gate == 0, isolate nonfinite
        # inactive expert outputs (`a_fwd`) while preserving exact analytical dgate for healthy finite
        # zero-gate experts (and matching production NaN propagation when upstream `dout`/`dau` is NaN).
        a_fin = (a_fwd == a_fwd) & (tl.abs(a_fwd) < float("inf"))
        a_eff = tl.where((gr[:, None] == 0.0) & (~a_fin), 0.0, a_fwd)
        # Preserve exact bitwise parity with production `triton_grouped.py:207` on finite inputs (identical
        # +0.0 / non-FMA reduction rounding) while propagating IEEE 0.0 * Inf/NaN -> NaN on active routes
        # (`reference.py:52`; `gate == 0` routes are refined post-W2).
        dau_fin = (dau == dau) & (tl.abs(dau) < float("inf"))
        a_eff_fin = (a_eff == a_eff) & (tl.abs(a_eff) < float("inf"))
        zero_fin = ((a_eff == 0.0) & dau_fin) | ((dau == 0.0) & a_eff_fin)
        prod = tl.where(zero_fin, 0.0, dau * a_eff)
        # production stores one partial per 64-column chunk and sums them with torch afterwards (`dgp.sum(1)`)
        part = tl.sum(tl.reshape(prod, [BLOCK_R, BLOCK_F // 64, 64]), axis=2)
        pc = fi * (BLOCK_F // 64) + tl.arange(0, BLOCK_F // 64)
        tl.store(dgp_ptr + rows[:, None] * n64 + pc[None, :], part, mask=rm[:, None])
        da_ = tl.where(gr[:, None] == 0, 0.0, dau * gr[:, None])  # gate=0 -> exact 0 (no inf*0)
        fg = u * (s * (1.0 + g * (1.0 - s)))
        # Preserve bitwise parity with production on finite inputs while propagating active 0 * Inf/NaN -> NaN
        # (`reference.py:41`) and strictly isolating gate == 0 rows (`reference.py:52`).
        dead_g = gr[:, None] == 0.0
        da_fin = (da_ == da_) & (tl.abs(da_) < float("inf"))
        fg_fin = (fg == fg) & (tl.abs(fg) < float("inf"))
        silu_fin = (silu == silu) & (tl.abs(silu) < float("inf"))
        dg = tl.where(dead_g | ((da_ == 0.0) & fg_fin) | ((fg == 0.0) & da_fin), 0.0, da_ * fg)
        du = tl.where(dead_g | ((da_ == 0.0) & silu_fin) | ((silu == 0.0) & da_fin), 0.0, da_ * silu)
        dhp = buf_ptr + rows[:, None] * (2 * Fdim) + cols[None, :]
        tl.store(dhp, dg.to(buf_ptr.dtype.element_ty), mask=m)
        tl.store(dhp + Fdim, du.to(buf_ptr.dtype.element_ty), mask=m)
        tl.store(aw_ptr + rows[:, None] * Fdim + cols[None, :],
                 tl.where(gr[:, None] == 0, 0.0, a_fwd * gr[:, None]).to(aw_ptr.dtype.element_ty), mask=m)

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
                mj = mj & tl.where(MASK_G0, (gw != 0.0)[:, None], True)
            v = tl.load(o_ptr + src[:, None] * stride_o + cols[None, :], mask=mj, other=0.0).to(tl.float32)
            if HAS_GATE:
                scale = tl.where(GATE_MASK_ONLY, 1.0, gw[:, None])
                v = tl.where(mj, v * scale, 0.0)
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
    if not (_HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16
            and w1.dtype in (torch.bfloat16, torch.float32)
            and w2.dtype in (torch.bfloat16, torch.float32) and act == 0):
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
               offs: torch.Tensor, gate_mask_only: bool = False, *, mask_gate0: bool = True) -> torch.Tensor:
    """`mask_gate0`: gate==0 routes masked instead of scaled by 0 (NaN-safe fwd, default True);
    `gate_mask_only`: dX combine that only masks gate==0 routes (both Walnut semantics)."""
    d = int(o.shape[1])
    if gate_mask_only:
        assert gate is not None
        mask_gate0 = True
    if not (_HAS_TRITON and o.is_cuda and o.stride(1) == 1 and offs.numel() > 0 and k <= 64
            and out_dtype in (torch.bfloat16, torch.float16, torch.float32) and o.dtype != torch.float64
            and (gate is None or gate.dtype != torch.float64)):
        if mask_gate0 and gate is not None:
            g0 = gate.reshape(-1) == 0
            o_m = o.index_select(0, inv.long().clamp(0, max(int(o.shape[0]) - 1, 0))) if o.shape[0] else o
            if o.shape[0]:
                live = (~g0) & (inv.long() < offs[-1].long()) & (inv.long() >= 0)
                acc_dt = torch.float64 if (gate.dtype == torch.float64 or o_m.dtype == torch.float64) else torch.float32
                gw = gate.reshape(-1).to(acc_dt)
                o_m = torch.where(live[:, None], o_m.to(acc_dt) * (1.0 if gate_mask_only else gw[:, None]), 0.0)
                return o_m.view(s, k, d).sum(1).to(out_dtype)
            return torch.zeros(s, d, device=o.device, dtype=out_dtype)
        return _so_eo.combine(o, inv, gate, s, k, out_dtype, offs, gate_mask_only=gate_mask_only)
    out = torch.empty(s, d, device=o.device, dtype=out_dtype)
    if s == 0 or d == 0:
        return out
    if o.shape[0] == 0:
        return out.zero_()
    bd = min(512, triton.next_power_of_2(d))
    bs = _COMBINE_CFG["BLOCK_S"]
    inv_c = inv.contiguous()
    ck = _g8_combine_kernel[(triton.cdiv(s, bs), triton.cdiv(d, bd))](
        o, inv_c, gate if gate is not None else inv_c, out, offs, s, d, offs.numel(), o.stride(0), out.stride(0),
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


def _g8_dswiglu_from_dau(
    h: torch.Tensor, dau: torch.Tensor, gate_r: torch.Tensor, offs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run `_g8_dswiglu_inplace_kernel` on an externally computed `dau` (`[R, F]`) so ALL BF16 backward modes
    preserve active SwiGLU `0 * Inf -> NaN` propagation without modifying Stage-0 `expert_ops.py`/`triton_grouped.py`."""
    r = int(h.shape[0])
    f = int(h.shape[1]) // 2
    dh = torch.empty_like(h, memory_format=torch.contiguous_format)
    aw = h.new_empty(r, f)
    if r == 0:
        return dh, aw, torch.zeros(0, device=h.device, dtype=torch.float32)
    dh.view(torch.float32).copy_(dau)
    br, bf = _EPI_CFG["BLOCK_R"], _EPI_CFG["BLOCK_F"]
    n64 = f // 64
    dgp = torch.zeros(r, n64, device=h.device, dtype=torch.float32)
    ck = _g8_dswiglu_inplace_kernel[(triton.cdiv(r, br),)](
        h, dh, gate_r, aw, dgp, offs, int(offs.numel()), f, n64,
        BLOCK_R=br, BLOCK_F=bf, NF=f // bf, num_warps=_EPI_CFG["num_warps"],
    )
    _record(("g8_dswiglu_inplace", f), ck)
    return dh, aw, dgp.sum(1)


# =============================================================================
# 3. Custom ops (same contract as G4 / production: forward outputs + saved metadata)
# =============================================================================


def _validate_expert_shapes(
    op_name: str, x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor,
    w1: torch.Tensor, w2: torch.Tensor, act: int,
) -> None:
    if x.ndim != 2:
        raise ValueError(f"{op_name}: x must be 2-D [S, D], got {tuple(x.shape)}")
    if idx.ndim != 2:
        raise ValueError(f"{op_name}: idx must be 2-D [S, K], got {tuple(idx.shape)}")
    if gate.shape != idx.shape:
        raise ValueError(f"{op_name}: gate shape {tuple(gate.shape)} != idx shape {tuple(idx.shape)}")
    if int(x.shape[0]) != int(idx.shape[0]):
        raise ValueError(f"{op_name}: x rows {int(x.shape[0])} != idx rows {int(idx.shape[0])}")
    if w1.ndim != 3 or w2.ndim != 3:
        raise ValueError(f"{op_name}: w1/w2 must be 3-D, got {tuple(w1.shape)} / {tuple(w2.shape)}")
    if int(w1.shape[0]) != int(w2.shape[0]) or int(x.shape[1]) != int(w1.shape[2]):
        raise ValueError(
            f"{op_name}: incompatible shapes x={tuple(x.shape)}, w1={tuple(w1.shape)}, w2={tuple(w2.shape)}"
        )
    if int(act) == 0 and int(w1.shape[1]) % 2 != 0:
        raise ValueError(f"{op_name}: SwiGLU w1.shape[1] must be even, got {int(w1.shape[1])}")
    exp_f = int(w1.shape[1]) // 2 if int(act) == 0 else int(w1.shape[1])
    if int(w2.shape[2]) != exp_f:
        raise ValueError(
            f"{op_name}: expert hidden width mismatch (w1 produces {exp_f} for act={int(act)}, w2 expects {int(w2.shape[2])})"
        )


@torch.library.custom_op(f"{NS}::gmoe_expert_ffn_fwd_v1", mutates_args=())
def g8_expert_ffn_fwd(
    x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, act: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate_expert_shapes("g8_expert_ffn_fwd", x, idx, gate, w1, w2, int(act))
    s, k = (int(v) for v in idx.shape)
    w1_c = w1.to(x.dtype).contiguous() if w1.dtype != x.dtype else w1
    w2_c = w2.to(x.dtype).contiguous() if w2.dtype != x.dtype else w2
    if gate.dtype == torch.float64 and x.dtype != torch.float64:
        return _g4._fwd_fp64_gate(x, idx, gate, w1_c, w2_c, act)
    if not (_fast_ok(x, w1_c, w2_c, act, k) and _aligned(x, w1_c, w2_c)):
        return _so_eo.expert_ffn_fwd(x, idx, gate, w1_c, w2_c, act)
    e = int(w1_c.shape[0])
    perm, inv, offs = _so_eo._route_meta(idx, e)
    tm = _so_tg.build_tile_map(offs, perm.numel(), BM)
    h, a = _so_tg.gather_fc1_swiglu(x, perm // k, w1_c, offs, save_h=True, tile_map=tm, act=act)  # production fc1
    o = g8_rows(a, w2_c, offs, tm)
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
    w1_c = w1.to(x.dtype).contiguous() if w1.dtype != x.dtype else w1
    w2_c = w2.to(x.dtype).contiguous() if w2.dtype != x.dtype else w2
    src = perm // k
    gate_r = gate.reshape(-1).index_select(0, perm).contiguous()
    # UNMASKED dOg for dAu / dgate (production), gate==0 masked xs for NaN-safe dW1 in ONE launch
    dog, xs = _g4._gather2(dout, x, src, gate_r, mask_a=False, mask_b=True)
    dh, aw, dgate_r = g8_dau_dswiglu(dog, w2_c, offs, (te, ts), h, gate_r)
    # [CF-2] `_g8_dswiglu_inplace_kernel` already propagates active non-finites; only `gate_r == 0` rows need post-W2 refinement.
    _g4.refine_zero_gate_dgate_(dgate_r, h, w2_c, dout, src, offs, gate_r, act, check_active_nonfinite=False)
    _g4._zero_gate_rows_(dog, gate_r)                     # gate==0 rows dropped from dW2 (production, NaN-safe)
    dw2 = _g4._gmm_k_fp32(dog, aw, offs, e) if w2.dtype == torch.float32 else _g4._gmm_k(dog.t(), aw, offs, e)
    del dog, aw
    dw1 = _g4._gmm_k_fp32(dh, xs, offs, e) if w1.dtype == torch.float32 else _g4._gmm_k(dh.t(), xs, offs, e)
    del xs
    dxs = _g4._gmm_rows(dh, w1_c, offs)
    dx = g8_combine(dxs, inv, gate.reshape(-1).contiguous(), s, k, x.dtype, offs, gate_mask_only=True)
    inv_l = inv.long()
    if dgate_r.shape[0] > 0:
        dg = dgate_r.index_select(0, inv_l.clamp(0, dgate_r.shape[0] - 1))
    else:
        dg = dgate_r.new_zeros(inv_l.shape)
    if e > 0:
        valid_inv = (inv_l >= 0) & (inv_l < offs[-1].long())
        dg = torch.where(valid_inv, dg, torch.zeros_like(dg))
    return dx, dg.view(s, k).to(gate.dtype), dw1.to(w1.dtype) if dw1.dtype != w1.dtype else dw1, dw2.to(w2.dtype) if dw2.dtype != w2.dtype else dw2


@torch.library.custom_op(f"{NS}::gmoe_expert_ffn_bwd_v1", mutates_args=())
def g8_expert_ffn_bwd(
    dout: torch.Tensor, x: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, h: torch.Tensor,
    perm: torch.Tensor, inv: torch.Tensor, offs: torch.Tensor, te: torch.Tensor, ts: torch.Tensor, k: int, act: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _g4._needs_wide_gate_bwd(x.dtype, gate.dtype):
        src = torch.div(perm, int(k), rounding_mode="floor").to(torch.int32)
        slot = (perm - src.to(perm.dtype) * int(k)).to(torch.int32)
        w1_c = w1.to(x.dtype).contiguous() if w1.dtype != x.dtype else w1
        w2_c = w2.to(x.dtype).contiguous() if w2.dtype != x.dtype else w2
        dx, dgate, dw1, dw2 = _bwd_v2_impl(
            dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts,
            int(k), int(act), DAU_G8, w1.dtype == torch.float32, w2.dtype == torch.float32,
        )
        if dw1.dtype != w1.dtype:
            dw1 = dw1.to(w1.dtype)
        if dw2.dtype != w2.dtype:
            dw2 = dw2.to(w2.dtype)
        return dx, dgate, dw1, dw2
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
    if _g4._needs_wide_gate_bwd(x.dtype, gate.dtype):
        dx, dgate, dw1, dw2 = g8_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, ctx.k, ctx.act)
    elif not (x.is_cuda and x.dtype == torch.bfloat16):
        dx, dgate, dw1, dw2 = _so_eo.expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, ctx.k, ctx.act)
        dgate = _g4._refine_dgate_for_upstream_bwd(dgate, dout, x, gate, w2, h, perm, inv, offs, ctx.k, ctx.act)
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
        w1_in = w1 if (dt == torch.bfloat16 and w1.dtype == torch.float32) else _ac_cast(w1, dt)
        w2_in = w2 if (dt == torch.bfloat16 and w2.dtype == torch.float32) else _ac_cast(w2, dt)
        return g8_expert_ffn_fwd(_ac_cast(x, dt), idx, gate if gate.dtype == torch.float64 else gate.float(),
                                 w1_in, w2_in, act)


def _bwd_autocast(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act):
    with torch.amp.autocast("cuda", enabled=False):
        return g8_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act)


_AUTOCAST_LIB.impl("gmoe_expert_ffn_fwd_v1", _fwd_autocast, "AutocastCUDA")
_AUTOCAST_LIB.impl("gmoe_expert_ffn_bwd_v1", _bwd_autocast, "AutocastCUDA")


def g8_expert_ffn(x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
                  act: str | int = "swiglu") -> torch.Tensor:
    """Drop-in for `expert_ffn` / G4 `g4_expert_ffn(dau_mode="exact")` with the G8 kernels."""
    a = _so_eo.ACTS[act] if isinstance(act, str) else int(act)
    _validate_expert_shapes("g8_expert_ffn", x, idx, gate, w1, w2, a)
    if w1.shape[0] == 0 or not x.is_cuda:
        return _so_eo.expert_ffn(x, idx, gate, w1, w2, a)
    if (not torch.compiler.is_compiling()) and idx.is_cuda and idx.numel() and not torch.cuda.is_current_stream_capturing():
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
    """Returns (out, h, w1_c*, w2_c*, src, slot*, inv*, offs, tile_e, tile_s); `*` outputs are empty when they would
    alias an input (shadow / BF16 master reused, presorted route reused) -- setup_context picks the input instead."""
    _validate_expert_shapes("g8_expert_ffn_fwd_v2", x, idx, gate, w1, w2, int(act))
    s, k = (int(v) for v in idx.shape)
    e = int(w1.shape[0])
    r_expected = s * k
    if has_route:
        if r_src.ndim != 1 or r_slot.ndim != 1 or r_inv.ndim != 1:
            raise ValueError("g8_expert_ffn_fwd_v2: presorted route src/slot/inv must be 1-D")
        if int(r_src.numel()) != r_expected or int(r_slot.numel()) != r_expected or int(r_inv.numel()) != r_expected:
            raise ValueError(
                f"g8_expert_ffn_fwd_v2: presorted route length mismatch (expected {r_expected}, "
                f"got src={int(r_src.numel())}, slot={int(r_slot.numel())}, inv={int(r_inv.numel())})"
            )
        if r_offs.ndim != 1 or int(r_offs.numel()) != e:
            raise ValueError(
                f"g8_expert_ffn_fwd_v2: presorted route offs must be 1-D with length {e}, got {tuple(r_offs.shape)}"
            )
        src = (
            r_src.to(torch.int32).clamp(0, s - 1).reshape(-1).contiguous()
            if s > 0
            else r_src.to(torch.int32).clone().reshape(-1).contiguous()
        )
        slot_reuse = r_slot.dtype == torch.int32 and r_slot.is_contiguous()
        inv_reuse = r_inv.dtype == torch.int32 and r_inv.is_contiguous()
        slot = r_slot if slot_reuse else r_slot.to(torch.int32, copy=True).reshape(-1).contiguous()
        inv = r_inv if inv_reuse else r_inv.to(torch.int32, copy=True).reshape(-1).contiguous()
        offs = (
            torch.cummax(r_offs.to(torch.int32).clamp(0, r_expected), dim=0).values.reshape(-1).contiguous()
            if e > 0
            else r_offs.to(torch.int32).clone().reshape(-1).contiguous()
        )
        o_src = src
        o_slot = _empty_i32(idx) if slot_reuse else slot
        o_inv = _empty_i32(idx) if inv_reuse else inv
        o_offs = offs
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
    if w1_c.dtype == torch.bfloat16 and w2_c.dtype == torch.bfloat16 and _fast_ok(x, w1_c, w2_c, act, k) and _aligned(x, w1_c, w2_c):
        _g13g = sys.modules.get("second_opt.vos.sm103_speedups.g13_gmoe_fc1_gluon_sm103")
        if _g13g is not None and hasattr(_g13g, "_mark_trusted_tile_map"):
            _g13g._mark_trusted_tile_map(tm[0], tm[1], offs, r)
        h, a = _so_tg.gather_fc1_swiglu(x, src, w1_c, offs, save_h=True, tile_map=tm, act=act)
        o = g8_rows(a, w2_c, offs, tm)
        del a
    else:  # FP32 / FP64 / ReLU^2 / odd dims: exact capture-safe kernels on the same routing (handles non-16B-aligned widths!)
        xs = x.index_select(0, src.long()) if s > 0 else x.new_empty((r, x.shape[1]))
        h = _gmm_rows_exact(xs, w1_c.transpose(1, 2), offs, out_dtype=x.dtype, tile_map=tm)
        o = _gmm_rows_exact(_so_eo.act_fwd(h, act), w2_c.transpose(1, 2), offs, out_dtype=x.dtype, tile_map=tm)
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

    ri_slot = (
        idx.new_empty((0,), dtype=torch.int32)
        if (has_route and r_slot.dtype == torch.int32 and r_slot.is_contiguous())
        else idx.new_empty((r,), dtype=torch.int32)
    )
    ri_inv = (
        idx.new_empty((0,), dtype=torch.int32)
        if (has_route and r_inv.dtype == torch.int32 and r_inv.is_contiguous())
        else idx.new_empty((r,), dtype=torch.int32)
    )
    return (x.new_empty(s, w2.shape[1]), x.new_empty(r, w1.shape[1]), _alloc(w1, w1_bf16), _alloc(w2, w2_bf16),
            idx.new_empty((r,), dtype=torch.int32), ri_slot, ri_inv, idx.new_empty((e,), dtype=torch.int32),
            idx.new_empty(p, dtype=torch.int32), idx.new_empty(p, dtype=torch.int32))


def _wgrad(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, e: int, fp32: bool) -> torch.Tensor:
    """dW[e] = a[rows_e]^T @ b[rows_e] (a [R,M], b [R,N] contiguous); empty experts are exact zeros on every path."""
    return _g4._gmm_k(a.t(), b, offs, e, out_dtype=(torch.float32 if fp32 else None))


def _act_bwd_exact_py(h: torch.Tensor, dau: torch.Tensor, gate_r: torch.Tensor, act: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch activation backward preserving forward activation dtype, active `0*Inf -> NaN`, & gate==0 isolation."""
    h_dt = torch.float64 if h.dtype == torch.float64 else torch.float32
    acc_dt = torch.float64 if (gate_r.dtype == torch.float64 or h.dtype == torch.float64 or dau.dtype == torch.float64) else torch.float32
    wide_gate = _g4._needs_wide_gate_bwd(h.dtype, gate_r.dtype)
    gr = gate_r.to(acc_dt)
    dau_c = dau.to(acc_dt)
    dead = (gr == 0)
    if act == 0:
        f = h.shape[1] // 2
        g = h[:, :f].to(h_dt)
        u = h[:, f:].to(h_dt)
        s = torch.sigmoid(g)
        silu = g * s
        a = silu * u
        a_fwd = a.to(h.dtype).to(acc_dt)
        a_eff = torch.where(dead[:, None] & (~torch.isfinite(a_fwd)), torch.zeros_like(a_fwd), a_fwd)
        dgate_r = (dau_c * a_eff).sum(dim=1)
        da = torch.where(dead[:, None], torch.zeros_like(dau_c), dau_c * gr[:, None])
        fg = u * (s * (1.0 + g * (1.0 - s)))
        dg = torch.where(dead[:, None], torch.zeros_like(da), da * fg.to(acc_dt))
        du = torch.where(dead[:, None], torch.zeros_like(da), da * silu.to(acc_dt))
        dh = torch.cat((dg, du), dim=1).to(h.dtype)
    else:
        g = h.to(h_dt)
        rl = torch.where(g != g, g, g.clamp_min(0.0))
        a = rl * rl
        a_fwd = a.to(h.dtype).to(acc_dt)
        a_eff = torch.where(dead[:, None] & (~torch.isfinite(a_fwd)), torch.zeros_like(a_fwd), a_fwd)
        dgate_r = (dau_c * a_eff).sum(dim=1)
        da = torch.where(dead[:, None], torch.zeros_like(dau_c), dau_c * gr[:, None])
        dh = torch.where(dead[:, None] | (g <= 0), torch.zeros_like(da), da * (2.0 * rl).to(acc_dt)).to(h.dtype)
    aw_raw = torch.where(dead[:, None], torch.zeros_like(a_fwd), a_fwd * gr[:, None])
    aw = aw_raw if wide_gate else aw_raw.to(h.dtype)
    return dh, aw, dgate_r


def _gmm_rows_exact(
    a: torch.Tensor,
    b_ekn: torch.Tensor,
    offs: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
    tile_map: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Device-only capture-safe row-grouped GEMM supporting FP16/BF16/FP32/FP64 & odd widths on CUDA (zero `offs.tolist()`)."""
    r = int(a.shape[0])
    k_dim = int(b_ekn.shape[1])
    n_out = int(b_ekn.shape[2])
    odt = out_dtype if out_dtype is not None else a.dtype
    if r == 0:
        return a.new_zeros((0, n_out), dtype=odt)
    if odt == torch.float64 or a.dtype == torch.float64 or b_ekn.dtype == torch.float64:
        return _g4.g4_gmm_rows_exact(a, b_ekn, offs, out_dtype=odt)
    if _HAS_TRITON and a.is_cuda and a.dtype == torch.bfloat16 and b_ekn.dtype == torch.bfloat16:
        if odt == torch.float32:
            out = torch.empty((r, n_out), device=a.device, dtype=torch.float32)
            te, ts = tile_map if tile_map is not None else _so_tg.build_tile_map(offs, r, 128)
            _so_tg._grouped_rows_kernel[lambda meta: (te.numel() * triton.cdiv(n_out, meta["BN"]),)](
                a, b_ekn, out, offs, te, ts, k_dim, n_out,
                a.stride(0), b_ekn.stride(0), b_ekn.stride(1), b_ekn.stride(2), out.stride(0),
                BM=128,
            )
            return out
        # `F.grouped_mm` requires 16-byte aligned row strides and pointers (k % 8 == 0 and n % 8 == 0 for BF16).
        a_16b = (a.stride(1) == 1) and ((a.stride(0) * a.element_size()) % 16 == 0) and (a.data_ptr() % 16 == 0)
        b_16b = (
            ((b_ekn.stride(1) == 1 and (b_ekn.stride(2) * b_ekn.element_size()) % 16 == 0)
             or (b_ekn.stride(2) == 1 and (b_ekn.stride(1) * b_ekn.element_size()) % 16 == 0))
            and (b_ekn.data_ptr() % 16 == 0)
        )
        if odt == torch.bfloat16 and (k_dim % 8 != 0 or n_out % 8 != 0 or not (a_16b and b_16b)):
            return _so_tg.grouped_rows(
                a, b_ekn, offs, b_ekn.stride(1), b_ekn.stride(2), n_out, k_dim, tile_map=tile_map
            )
        return torch.nn.functional.grouped_mm(a, b_ekn, offs=offs)
    if _HAS_TRITON and a.is_cuda:
        return _g4.g4_gmm_rows_exact(a, b_ekn, offs, out_dtype=odt)
    # CPU path: promote operands BEFORE matmul whenever `odt` is wider (e.g. FP16 operands + FP32 gate -> FP32 dAu).
    compute_dt = torch.promote_types(torch.promote_types(a.dtype, b_ekn.dtype), odt)
    return _so_eo._gmm_rows(a.to(compute_dt), b_ekn.to(compute_dt), offs, out_dtype=odt)


def _bwd_v2_impl(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl, dw1_fp32, dw2_fp32):
    s = int(dout.shape[0])
    e = int(w1_c.shape[0])
    dout = dout.to(x.dtype).contiguous()
    gflat = gate.reshape(-1).contiguous()
    r_tot = int(gflat.numel())
    perm = (src.long().clamp(0, max(s - 1, 0)) * int(k) + slot.long().clamp(0, max(int(k) - 1, 0))).clamp(
        0, max(r_tot - 1, 0)
    )
    gate_r_raw = gflat.index_select(0, perm).contiguous() if r_tot > 0 else gflat.new_empty((0,))
    gate_r = gate_r_raw if gate_r_raw.dtype == torch.float64 else gate_r_raw.float().contiguous()
    fast = (w1_c.dtype == torch.bfloat16 and w2_c.dtype == torch.bfloat16 and gate.dtype != torch.float64
            and _fast_ok(x, w1_c, w2_c, act, k) and _aligned(x, w1_c, w2_c, h))
    if not fast:
        # FP16 / FP32 / FP64 / ReLU^2 / odd dims / wide gate: device-only capture-safe exact `reference.py:41-53`
        # backward (multiplies `d(o) = dout * gate` FIRST in >=FP32/FP64 to prevent FP16 dAu overflow & BF16 aw
        # underflow, reconstructs forward activation strictly in `h.dtype` precision, and computes post-W2 `dgate`
        # for BOTH active and zero-gate routes with zero host syncs).
        src_l = src.long().clamp(0, max(s - 1, 0))
        dead = (gate_r_raw == 0)[:, None]
        dog_raw = dout.index_select(0, src_l) if s > 0 else dout.new_empty((0, dout.shape[1]))
        h_dt = torch.float64 if h.dtype == torch.float64 else torch.float32
        out_dt = torch.promote_types(x.dtype, gate_r_raw.dtype)
        acc_dt = torch.float64 if out_dt == torch.float64 else torch.float32
        if int(act) == 0:
            f_h = h.shape[1] // 2
            g_h = h[:, :f_h].to(h_dt)
            u_h = h[:, f_h:].to(h_dt)
            s_h = torch.sigmoid(g_h)
            silu_h = g_h * s_h
            a_fwd = (silu_h * u_h).to(h.dtype)
        else:
            g_h = h.to(h_dt)
            rl_h = torch.where(g_h != g_h, g_h, g_h.clamp_min(0.0))
            a_fwd = (rl_h * rl_h).to(h.dtype)
        # 1. Exact post-W2 `dgate` matching `reference.py:41-53` for BOTH active and zero-gate routes.
        y_out = _gmm_rows_exact(a_fwd, w2_c.transpose(1, 2), offs, out_dtype=x.dtype, tile_map=(te, ts))
        a_bad = ~torch.isfinite(a_fwd).all(dim=1)
        y_clean = torch.where(dead & (a_bad[:, None] | (~torch.isfinite(y_out))), torch.zeros_like(y_out), y_out)
        dgate_r = (y_clean.to(acc_dt) * dog_raw.to(acc_dt)).sum(dim=1)
        # 2. Scale upstream gradient by gate FIRST (`do_w = dout * gate` in acc_dt >= FP32) before W2 / dW2.
        do_w = torch.where(
            dead,
            torch.zeros(dog_raw.shape, device=dog_raw.device, dtype=acc_dt),
            dog_raw.to(acc_dt) * gate_r_raw.to(acc_dt)[:, None],
        )
        da = _gmm_rows_exact(do_w, w2_c.to(acc_dt), offs, out_dtype=acc_dt, tile_map=(te, ts))
        if int(act) == 0:
            fg_h = u_h * (s_h * (1.0 + g_h * (1.0 - s_h)))
            dg_h = torch.where(dead, torch.zeros_like(da), da * fg_h.to(acc_dt))
            du_h = torch.where(dead, torch.zeros_like(da), da * silu_h.to(acc_dt))
            dh = torch.cat((dg_h, du_h), dim=1).to(h.dtype)
        else:
            dh = torch.where(dead | (g_h <= 0), torch.zeros_like(da), da * (2.0 * rl_h).to(acc_dt)).to(h.dtype)
        del da
        a_live = a_fwd.masked_fill(dead, 0)
        xs = (x.index_select(0, src_l) if s > 0 else x.new_empty((0, x.shape[1]))).masked_fill(dead, 0)
        dw2_wide = _g4.g4_wgrad_exact(do_w, a_live.to(acc_dt), offs, e, out_dtype=acc_dt)
        dw2_tgt = torch.float32 if (dw2_fp32 and w2_c.dtype != torch.float64) else w2_c.dtype
        dw2 = dw2_wide.to(dw2_tgt) if dw2_wide.dtype != dw2_tgt else dw2_wide
        dw1 = _wgrad(dh, xs, offs, e, dw1_fp32 and xs.dtype != torch.float64)
        del do_w, a_live, xs
        dxs = _gmm_rows_exact(dh, w1_c, offs, out_dtype=dh.dtype, tile_map=(te, ts))
        dx = g8_combine(dxs, inv, gflat, s, int(k), x.dtype, offs, gate_mask_only=True)
        inv_l = inv.long()
        if dgate_r.shape[0] > 0:
            dg = dgate_r.index_select(0, inv_l.clamp(0, int(dgate_r.shape[0]) - 1))
        else:
            dg = dgate_r.new_zeros(inv_l.shape)
        if e > 0:
            dg = torch.where((inv_l >= 0) & (inv_l < offs[-1].long()), dg, torch.zeros_like(dg))
        return dx, dg.view(s, int(k)).to(gate.dtype), dw1, dw2
    # UNMASKED dOg for dAu / dgate (production), gate==0 masked xs for NaN-safe dW1 in ONE launch
    dog, xs = _g4._gather2(dout, x, src, gate_r, mask_a=False, mask_b=True)
    if dau_impl == DAU_CUTLASS_BF16:
        dau = _g4._gmm_rows(dog, w2_c, offs)
        dh, aw, dgate_r = _g8_dswiglu_from_dau(h, dau, gate_r, offs)
        del dau
    else:  # DAU_G8 and DAU_PROD_FUSED both use FP32 dAu + active-NaN-preserving `_g8_dswiglu_inplace_kernel`
        dh, aw, dgate_r = g8_dau_dswiglu(dog, w2_c, offs, (te, ts), h, gate_r)
    # [CF-2] `_g8_dswiglu_inplace_kernel` already propagates active non-finites; only `gate_r == 0` rows need post-W2 refinement.
    _g4.refine_zero_gate_dgate_(
        dgate_r, h, w2_c, dout, src, offs, gate_r, act, check_active_nonfinite=False
    )
    # NaN/Inf-safe dW: gate==0 (dropped) routes contribute exact 0 to dW2 AND dW1 (Walnut `src_w2 = -1` semantics);
    # sentinel rows >= offs[-1] never enter a K-group.
    _g4._zero_gate_rows_(dog, gate_r)
    dw2 = _wgrad(dog, aw, offs, e, dw2_fp32)
    del dog, aw
    dw1 = _wgrad(dh, xs, offs, e, dw1_fp32)
    del xs
    dxs = _g4._gmm_rows(dh, w1_c, offs)
    dx = g8_combine(dxs, inv, gflat, s, int(k), x.dtype, offs, gate_mask_only=True)
    inv_l = inv.long()
    if dgate_r.shape[0] > 0:
        dg = dgate_r.index_select(0, inv_l.clamp(0, int(dgate_r.shape[0]) - 1))
    else:
        dg = dgate_r.new_zeros(inv_l.shape)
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
        src = o_src
        slot = o_slot if o_slot.numel() else r_slot
        inv = o_inv if o_inv.numel() else r_inv
        offs = o_offs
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
                             device: torch.device, *, idx: torch.Tensor | None = None
                             ) -> tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Walnut `fused_grouped_topk_route(compute_sort=True)` metadata (`sorted_tok`, `sorted_slot`, `inv`, `offs`).

    Uses a zero-host-sync fast path ONLY for the private one-shot handoff token stamped inside `VideoGroupedMoE.forward`
    (popped on consumption; holds direct tensor references, never accesses `._version`, so `torch.inference_mode()` and
    `VideoGroupedMoE` CUDA Graph capture both work cleanly). ALL external / caller-supplied routes (including direct
    `fused_grouped_topk_route` outputs, storage-alias mutations, or pre-capture dicts) are rejected during compile /
    CUDA Graph capture and otherwise strictly validated for raw bounds, exact live/sentinel bijection, and `idx`
    expert-bucket content agreement before reuse.
    """
    from second_opt.vos.gmoe.layers import _INTERNAL_FRESH_ROUTE_TOKEN

    empty_i = torch.empty((0,), device=device, dtype=torch.int32)
    if route is None or not isinstance(route, dict):
        return False, empty_i, empty_i, empty_i, empty_i
    # Always pop any one-shot internal token immediately so it can never be replayed across calls.
    tok_sig = route.pop("_internal_fresh_route_token", None)
    src, slot, inv, offs = (route.get(n) for n in ("sorted_tok", "sorted_slot", "inv", "offs"))
    r = s * k
    int_dts = (torch.int32, torch.int64)
    if not (
        all(isinstance(t, torch.Tensor) and t.device == device and t.dtype in int_dts for t in (src, slot, inv, offs))
        and src.numel() == r and slot.numel() == r and inv.numel() == r and offs.numel() >= e
    ):
        return False, empty_i, empty_i, empty_i, empty_i
    # Private one-shot fast path exclusively for freshly computed `VideoGroupedMoE.forward` routing.
    if (
        idx is not None
        and not torch.compiler.is_compiling()
        and isinstance(tok_sig, tuple)
        and len(tok_sig) == 7
        and tok_sig[0] is _INTERNAL_FRESH_ROUTE_TOKEN
        and tok_sig[1] is idx
        and tok_sig[2] is src
        and tok_sig[3] is slot
        and tok_sig[4] is inv
        and tok_sig[5] is offs
        and tok_sig[6] == int(e)
        and offs.numel() == e
    ):
        return (
            True,
            src.to(torch.int32).reshape(-1).contiguous(),
            slot.to(torch.int32).reshape(-1).contiguous(),
            inv.to(torch.int32).reshape(-1).contiguous(),
            offs[:e].to(torch.int32).contiguous(),
        )
    # Untrusted / caller-supplied route: never accept unchecked during compile or CUDA graph capture.
    if idx is None or torch.compiler.is_compiling() or (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
        return False, empty_i, empty_i, empty_i, empty_i
    # Validate raw values BEFORE int32 narrowing (prevents int64 wrap-around spoofing).
    o64 = offs[:e].to(torch.int64).contiguous()
    s64 = src.to(torch.int64).reshape(-1).contiguous()
    sl64 = slot.to(torch.int64).reshape(-1).contiguous()
    i64 = inv.to(torch.int64).reshape(-1).contiguous()
    ok = torch.tensor(True, device=device)
    if e > 0:
        ok = ok & (o64[0] >= 0) & (o64[-1] <= r)
        if e > 1:
            ok = ok & (o64[1:] >= o64[:-1]).all()
    if r > 0:
        ok = ok & ((s64 >= 0) & (s64 < s)).all() & ((sl64 >= 0) & (sl64 < k)).all()
        ok = ok & ((i64 >= -1) & (i64 < r)).all()
    if not bool(ok.item()):
        return False, empty_i, empty_i, empty_i, empty_i
    # Content verification against `idx`: exact live/sentinel bijection AND expert-bucket agreement.
    flat_i = idx.reshape(-1).to(torch.int64)
    live_idx = (flat_i >= 0) & (flat_i < e)
    n_act = int(o64[-1].item()) if e > 0 else 0
    if int(live_idx.sum().item()) != n_act:
        return False, empty_i, empty_i, empty_i, empty_i
    if n_act > 0:
        perm = s64[:n_act] * k + sl64[:n_act]
        pos = torch.arange(n_act, device=device, dtype=torch.int64)
        live_inv = (i64 >= 0) & (i64 < n_act)
        ok_bi = (
            (i64.index_select(0, perm) == pos).all()
            & (live_inv == live_idx).all()
            & ((~live_idx) == (i64 == -1)).all()
        )
        counts = torch.diff(o64, prepend=o64.new_zeros(1))
        exp_ids = torch.repeat_interleave(torch.arange(e, device=device, dtype=torch.int64), counts)
        ok_exp = (flat_i.index_select(0, perm) == exp_ids).all()
        if not bool((ok_bi & ok_exp).item()):
            return False, empty_i, empty_i, empty_i, empty_i
    elif r > 0 and not bool((i64 == -1).all().item()):
        return False, empty_i, empty_i, empty_i, empty_i
    return True, s64.to(torch.int32), sl64.to(torch.int32), i64.to(torch.int32), o64.to(torch.int32)


def _ref_act_exact(h: torch.Tensor, act: int) -> torch.Tensor:
    """Exact `second_opt.vos.gmoe.reference._act` in `h.dtype`."""
    if int(act) == 0:
        f = h.shape[-1] // 2
        return torch.nn.functional.silu(h[..., :f]) * h[..., f:]
    return torch.relu(h).square()


class _CpuFp32MasterExpertFFNFn(torch.autograd.Function):
    """Exact CPU / empty fallback using `reference.py:41-56` autograd while preserving un-rounded FP32/FP64 master dW."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
                act: int, dau_impl: int) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            s, k = int(idx.shape[0]), int(idx.shape[1])
            e = int(w1.shape[0])
            ctx.act = int(act)
            ctx.dau_impl = int(dau_impl)
            ctx.k = k
            ctx.w_dtypes = (w1.dtype, w2.dtype)
            if e == 0 or s == 0 or k == 0:
                ctx.empty = True
                ctx.save_for_backward(x, gate, w1, w2)
                return x.new_zeros((s, int(w2.shape[1])))
            ctx.empty = False
            idx_safe = torch.where((idx < 0) | (idx > e), torch.full_like(idx, e), idx).to(torch.int64)
            w1_c = w1.detach().to(x.dtype).contiguous() if w1.dtype != x.dtype else w1.detach().contiguous()
            w2_c = w2.detach().to(x.dtype).contiguous() if w2.dtype != x.dtype else w2.detach().contiguous()
            out_dt = torch.promote_types(x.dtype, gate.dtype)
            out = x.new_zeros((s, int(w2_c.shape[1])), dtype=out_dt)
            flat = idx_safe.reshape(-1)
            rows = torch.arange(s, device=x.device, dtype=torch.int64).repeat_interleave(k)
            gflat = gate.detach().reshape(-1)
            x_d = x.detach()
            for ex in range(e):
                m_nz = (flat == ex) & (gflat != 0)
                if not bool(m_nz.any()):
                    continue
                r = rows[m_nz]
                a = _ref_act_exact(x_d.index_select(0, r) @ w1_c[ex].t(), int(act))
                o = a @ w2_c[ex].t()
                out.index_add_(0, r, o.to(out_dt) * gflat[m_nz].unsqueeze(-1).to(out_dt))
            ctx.save_for_backward(x_d, idx_safe, gate.detach(), w1_c, w2_c)
            return out.to(x.dtype)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        w1_dt, w2_dt = ctx.w_dtypes
        if ctx.empty:
            x, gate, w1, w2 = ctx.saved_tensors
            return torch.zeros_like(x), None, torch.zeros_like(gate), torch.zeros_like(w1), torch.zeros_like(w2), None, None
        x, idx_safe, gate, w1_c, w2_c = ctx.saved_tensors
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            s = int(x.shape[0])
            k = int(ctx.k)
            e = int(w1_c.shape[0])
            act = int(ctx.act)
            dout_c = dout.to(x.dtype).contiguous()
            out_dt = torch.promote_types(x.dtype, gate.dtype)
            flat = idx_safe.reshape(-1)
            rows = torch.arange(s, device=x.device, dtype=torch.int64).repeat_interleave(k)
            gflat = gate.reshape(-1)
            dx = torch.zeros_like(x)
            dgate_flat = torch.zeros_like(gflat)
            dw1 = torch.zeros(w1_c.shape, device=x.device, dtype=w1_dt)
            dw2 = torch.zeros(w2_c.shape, device=x.device, dtype=w2_dt)
            w1_master = w1_dt != x.dtype and w1_dt in (torch.float32, torch.float64)
            w2_master = w2_dt != x.dtype and w2_dt in (torch.float32, torch.float64)
            for ex in range(e):
                m_ex = flat == ex
                if not bool(m_ex.any()):
                    continue
                m_nz = m_ex & (gflat != 0)
                if bool(m_nz.any()):
                    r = rows[m_nz]
                    with torch.enable_grad():
                        x_e = x.index_select(0, r).detach().requires_grad_(True)
                        g_e = gflat[m_nz].detach().requires_grad_(True)
                        w1_e = w1_c[ex].detach().requires_grad_(True)
                        w2_e = w2_c[ex].detach().requires_grad_(True)
                        h_e = x_e @ w1_e.t()
                        if w1_master:
                            h_e.retain_grad()
                        a_e = _ref_act_exact(h_e, act)
                        o_e = a_e @ w2_e.t()
                        o_p = o_e.to(out_dt)
                        if w2_master:
                            o_p.retain_grad()
                        y_e = o_p * g_e.unsqueeze(-1).to(out_dt)
                        y_e.backward(dout_c.index_select(0, r).to(out_dt))
                    if x_e.grad is not None:
                        dx.index_add_(0, r, x_e.grad)
                    if g_e.grad is not None:
                        dgate_flat[m_nz] = g_e.grad.to(gate.dtype)
                    if w1_master and h_e.grad is not None:
                        acc1 = torch.float64 if (h_e.grad.dtype == torch.float64 or w1_dt == torch.float64) else torch.float32
                        dw1[ex] = (h_e.grad.detach().to(acc1).t() @ x_e.detach().to(acc1)).to(w1_dt)
                    elif w1_e.grad is not None:
                        dw1[ex] = w1_e.grad.to(w1_dt) if w1_e.grad.dtype != w1_dt else w1_e.grad
                    if w2_master and o_p.grad is not None:
                        acc2 = torch.float64 if (o_p.grad.dtype == torch.float64 or w2_dt == torch.float64) else torch.float32
                        dw2[ex] = (o_p.grad.detach().to(acc2).t() @ a_e.detach().to(acc2)).to(w2_dt)
                    elif w2_e.grad is not None:
                        dw2[ex] = w2_e.grad.to(w2_dt) if w2_e.grad.dtype != w2_dt else w2_e.grad
                m_z = m_ex & (gflat == 0)
                if bool(m_z.any()):
                    r_z = rows[m_z]
                    with torch.no_grad():
                        a_z = _ref_act_exact(x.index_select(0, r_z) @ w1_c[ex].t(), act)
                        o_z = a_z @ w2_c[ex].t()
                        o_z_fin = torch.where(torch.isfinite(o_z), o_z, torch.zeros_like(o_z))
                        dg_z = (o_z_fin.to(out_dt) * dout_c.index_select(0, r_z).to(out_dt)).sum(dim=1).to(gate.dtype)
                    dgate_flat[m_z] = dg_z
            return dx, None, dgate_flat.view(s, k), dw1, dw2, None, None


def g8_expert_ffn_v2(x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
                     act: str | int = "swiglu", *, route: dict[str, torch.Tensor] | None = None,
                     w1_bf16: torch.Tensor | None = None, w2_bf16: torch.Tensor | None = None,
                     dau_impl: int = DAU_G8) -> torch.Tensor:
    """Routed experts with FP32 (or any) master weights `w1`/`w2` at the autograd boundary: forward computes on the
    valid BF16 shadows (else one cast), backward returns dW in the masters' dtype (FP32 accumulate, FP32 out)."""
    a = _so_eo.ACTS[act] if isinstance(act, str) else int(act)
    _validate_expert_shapes("g8_expert_ffn_v2", x, idx, gate, w1, w2, a)
    if w1.shape[0] == 0 or not x.is_cuda or x.shape[0] == 0:
        return _CpuFp32MasterExpertFFNFn.apply(x, idx, gate, w1, w2, a, int(dau_impl))
    idx_orig = idx
    if (not torch.compiler.is_compiling()) and idx.numel() and not torch.cuda.is_current_stream_capturing():
        torch._assert_async(((idx >= 0) & (idx <= w1.shape[0])).all(), "expert id out of range [0, E]")
    idx = torch.where((idx < 0) | (idx > w1.shape[0]), torch.full_like(idx, w1.shape[0]), idx).to(torch.int32)
    if idx.numel() > 2 ** 31 - 4096 or w1.shape[1] * w1.shape[2] >= 2 ** 31 or w2.shape[1] * w2.shape[2] >= 2 ** 31:
        raise ValueError("g8_expert_ffn_v2: routed rows and per-expert weight size must be < 2^31")
    s, k = int(idx.shape[0]), int(idx.shape[1])
    has_route, r_src, r_slot, r_inv, r_offs = _extract_presorted_route(route, s, k, int(w1.shape[0]), x.device, idx=idx_orig)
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
