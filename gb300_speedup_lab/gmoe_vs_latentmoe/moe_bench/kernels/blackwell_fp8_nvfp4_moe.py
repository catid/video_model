"""Blackwell sm_103 fused routed-expert FFN with BF16 / MXFP8 / W4A8 (MXFP4 weights) expert GEMMs.

Owner: ``@fp8-kernels``. Read-only consumer of ``expert_ops`` / ``triton_grouped`` (``@moe-kernels``) contracts:
``x [S, Din]``, ``idx [S, k]`` int32 flat expert ids, ``gate [S, k]`` fp32, ``w1 [E, 2F | F, Din]`` (SwiGLU rows
``[gate | up]`` or ReLU^2), ``w2 [E, Dout, F]``, ``act`` 0 = SwiGLU, 1 = ReLU^2.

Why a *fused* kernel (``_fused_expert_ffn_kernel``)
---------------------------------------------------
``expert_ops`` (BF16) runs fc1 -> writes ``H [R, 2F]`` + ``A [R, F]`` to HBM -> fc2 reads ``A``.  Here every program
owns one ``BM``-row tile of ONE expert and loops over ``F`` in ``BF`` chunks::

    for f-chunk:  Hc = X_tile @ W1[e, f-chunk]^T      (tcgen05, fp32 acc)
                  Ac = act(Hc)                         (registers only)
                  O_tile += Ac @ W2[e, :, f-chunk]^T   (tcgen05, fp32 acc)

so ``H``/``A`` never touch HBM (``-R*(2F+F)*2`` bytes write + ``-R*F*2`` read vs the unfused path), the tile map
puts all row tiles of an expert back-to-back so its weights stay L2-resident (GB300 L2 = 115 MiB holds a whole
video GMoE layer: 512 experts x 128 KiB BF16 = 64 MiB, or 34 MiB in MXFP8), and no saved activations are needed
for the backward (recompute; see below) -> the GMoE/LatentMoE ``G*k'*2F``-per-token activation-memory bottleneck
(SPEC.md §6.7) disappears.

Weight / activation formats (``wfmt``)
--------------------------------------
* ``0`` BF16:  ``tl.dot`` (tcgen05 kind::f16).
* ``1`` MXFP8 (W8A8): weights pre-quantized ``e4m3`` + ``e8m0`` 1x32 (along K) scales; activations ``X`` and
  ``A`` are quantized **in-register** per 1x32 K-group (ceil-log2 e8m0 scale, no clipping) and fed to
  ``tl.dot_scaled(e4m3, e4m3)`` (tcgen05 kind::mxf8f6f4).
* ``2`` W4A8 (MXFP4 weights ``e2m1`` packed along K + ``e8m0`` 1x32, MXFP8 activations):
  ``tl.dot_scaled(e4m3, e2m1)``.  A ReLU^2 ``256x256`` GMoE-G4 expert is ``2*256*256*(0.5 + 1/32)`` = 68 KiB.

Training contract (``moe_sm103_bw::fused_expert_ffn_fwd`` / ``fused_expert_ffn_bwd``)
-----------------------------------------------------------------------------------
Forward = fused kernel in the requested format (weights re-quantized per call from the FP32/BF16 masters, since
they change every step).  Backward (CroissAttn F1/F2 contract):

* BF16: recompute ``H`` with ``triton_grouped.gather_fc1_swiglu`` + ``expert_ops.expert_ffn_bwd`` (bitwise equal
  to the unfused op's gradients).
* MXFP8 / W4A8: **exact forward-payload replay** — the same kernel in ``EMIT`` mode re-runs the identical fc1
  instruction stream and stores the BF16-rounded ``H`` and the dequantized ``A_q`` the forward fed to fc2;
  ``X_q``/``W_q`` come from bit-exact torch twins of the quantizers (identical IEEE-exponent ceil scales).  The
  gradients are those of the quantized forward with straight-through quantizers: ``dgate = <dy, o_q>`` with the
  BF16 expert output ``o_q`` replayed by the forward kernel (router sees exactly the ``e_q`` that was combined),
  ``dH = act'(H) * g W2_q^T dy``, ``dW1 = dH^T X_q``,
  ``dW2 = (g dy)^T A_q`` — BF16 GEMMs with FP32 accumulation, nothing re-quantized in the backward.
Nothing but the routing metadata is saved between forward and backward.

Inference contract: ``ExpertWeightCache`` quantizes once per weight version and calls the no-grad op
``moe_sm103_bw::fused_expert_ffn_q_fwd`` on the cached tensors.
"""
from __future__ import annotations

import math
import weakref

import torch
import triton
import triton.language as tl

from . import expert_ops as _eo
from .triton_grouped import build_tile_map, dgrad_fc1_rows, gather_fc1_swiglu, grouped_rows, wgrad

NS = "moe_sm103_bw"
SMEM_CAP = 99 * 1024  # AGENTS.md

WFMT_BF16, WFMT_MXFP8, WFMT_W4A8 = 0, 1, 2
WFMTS = {"bf16": WFMT_BF16, "mxfp8": WFMT_MXFP8, "w4a8": WFMT_W4A8}
ACT_SWIGLU, ACT_RELU2 = 0, 1
ACTS = {"swiglu": ACT_SWIGLU, "relu2": ACT_RELU2}

FP8_MAX = 448.0
FP4_MAX = 6.0
_E2M1_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_VALS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


# =====================================================================================================
# 1. Weight quantizers (torch, vectorized; [E, N, K] -> per-row 1x32 groups along K)
# =====================================================================================================


_E4M3_ZERO_FLUSH = 2.0 ** -10  # |v| <= 2^-10 rounds (RNE) to 0 in e4m3 -> force canonical +0 (never 0x80)
_E8M0_NAN = 255
# ceil(log2(amax / qmax)) == e(amax) - EOFF + (mantissa(amax) > MTHR) exactly, with qmax = 1.75*2^8 (e4m3) or 1.5*2^2 (e2m1)
_EXP_RULE = {FP8_MAX: (8, 0x600000), FP4_MAX: (2, 0x400000)}
_CONST_CACHE: dict = {}


def _dev_const(name: str, vals: tuple, device: torch.device) -> torch.Tensor:
    key = (name, device)
    t = _CONST_CACHE.get(key)
    if t is None:
        t = torch.tensor(vals, dtype=torch.float32, device=device)
        _CONST_CACHE[key] = t
    return t


def _block_scale(wf: torch.Tensor, qmax: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-1x32-block e8m0 scale: returns ``(s int32 in [-127,126], fin bool [...,32], bad bool [...])``.

    Bit-exact ``ceil(log2(amax/qmax))`` from the IEEE exponent/mantissa of the *finite* amax (no log2, no division,
    exact for subnormal amax); blocks with any non-finite element are flagged (stored scale = 255 = NaN, OCP MX)."""
    fin = torch.isfinite(wf)
    amax = torch.where(fin, wf.abs(), torch.zeros_like(wf)).amax(-1).contiguous()
    bits = amax.view(torch.int32)
    eoff, mthr = _EXP_RULE[qmax]
    s = ((bits >> 23) & 0xFF) - 127 - eoff + ((bits & 0x7FFFFF) > mthr).to(torch.int32)
    return s.clamp(-127, 126), fin, ~fin.all(-1)


def _e8m0_store(s: torch.Tensor, bad: torch.Tensor) -> torch.Tensor:
    return torch.where(bad, torch.full_like(s, _E8M0_NAN), s + 127).to(torch.uint8).contiguous()


def _q_scale_apply(wf: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return torch.ldexp(wf, (-s).unsqueeze(-1).to(torch.int32))


def _decode_scale(q3: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    out = torch.ldexp(q3, (s.to(torch.int32) - 127).unsqueeze(-1))
    return torch.where((s == _E8M0_NAN).unsqueeze(-1), torch.full_like(out, float("nan")), out)


def _e4m3_top_cap(s: torch.Tensor) -> torch.Tensor:
    """Largest e4m3 payload whose decode ``q * 2^s`` stays finite in FP32/BF16 (#1049-3): 448 for s < 120, else
    ``240 * 2^(120 - s)`` (the grid floor of FLT_MAX * 2^-s; RNE would otherwise round the top bin up to 2^128)."""
    return torch.where(s >= 120, torch.ldexp(torch.full_like(s, 240, dtype=torch.float32), (120 - s).to(torch.int32)),
                       torch.full_like(s, FP8_MAX, dtype=torch.float32))


def quantize_mxfp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``w [..., K]`` -> ``(q e4m3 [..., K], s uint8 e8m0 [..., K/32])``, 1x32 blocks along the last dim.

    Ceil scale (no clipping), exact power-of-two rescale, RNE e4m3, canonical +0, non-finite block -> scale 255."""
    k = w.shape[-1]
    if k % 32:
        raise ValueError(f"MXFP8 needs K % 32 == 0, got {k}")
    wf = w.float().unflatten(-1, (k // 32, 32))
    s, fin, bad = _block_scale(wf, FP8_MAX)
    cap = _e4m3_top_cap(s).unsqueeze(-1)
    qf = torch.maximum(torch.minimum(_q_scale_apply(torch.where(fin, wf, torch.zeros_like(wf)), s), cap), -cap)
    qf = torch.where(qf.abs() <= _E4M3_ZERO_FLUSH, torch.zeros_like(qf), qf)
    return qf.to(torch.float8_e4m3fn).flatten(-2).contiguous(), _e8m0_store(s, bad)


def dequantize_mxfp8(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    k = q.shape[-1]
    return _decode_scale(q.float().unflatten(-1, (k // 32, 32)), s).flatten(-2)


def quantize_mxfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``w [..., K]`` -> ``(q uint8 [..., K/2] packed e2m1 (element 2j low nibble), s uint8 e8m0 [..., K/32])``.

    Round-to-nearest-even onto the e2m1 grid (ties to the even code), canonical +0, non-finite block -> scale 255."""
    k = w.shape[-1]
    if k % 32:
        raise ValueError(f"MXFP4 needs K % 32 == 0, got {k}")
    wf = w.float().unflatten(-1, (k // 32, 32))
    s, fin, bad = _block_scale(wf, FP4_MAX)
    v = _q_scale_apply(torch.where(fin, wf, torch.zeros_like(wf)), s).flatten(-2)
    mids = _dev_const("e2m1_mids", _E2M1_MIDS, w.device)
    cap4 = torch.where(s >= 126, 3.0, FP4_MAX).repeat_interleave(32, dim=-1)  # #1049-3: finite top-bin decode
    av = torch.minimum(v.abs(), cap4)
    code = torch.bucketize(av, mids)  # ties -> lower code
    tie = (code < len(_E2M1_MIDS)) & (av == mids[code.clamp_max(len(_E2M1_MIDS) - 1)]) & ((code & 1) == 1)
    code = (code + tie.to(code.dtype)).to(torch.uint8)
    code = code | (((v < 0) & (code > 0)).to(torch.uint8) << 3)  # canonical +0 (never emit -0)
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    return packed.contiguous(), _e8m0_store(s, bad)


def dequantize_mxfp4(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    lut = _dev_const("e2m1_lut", _E2M1_VALS + tuple(-v for v in _E2M1_VALS), q.device)
    lo, hi = (q & 0xF).long(), (q >> 4).long()
    v = torch.stack([lut[lo], lut[hi]], -1).flatten(-2)
    k = v.shape[-1]
    return _decode_scale(v.unflatten(-1, (k // 32, 32)), s).flatten(-2)


def quantize_expert_weights(w1: torch.Tensor, w2: torch.Tensor, wfmt: int):
    """Returns ``(w1q, w1s, w2q, w2s)``; BF16 returns the weights themselves with empty scales."""
    if wfmt == WFMT_BF16:
        e = torch.empty(0, device=w1.device, dtype=torch.uint8)
        return w1.to(torch.bfloat16).contiguous(), e, w2.to(torch.bfloat16).contiguous(), e
    qf = quantize_mxfp8 if wfmt == WFMT_MXFP8 else quantize_mxfp4
    w1q, w1s = qf(w1)
    w2q, w2s = qf(w2)
    return w1q, w1s, w2q, w2s


# =====================================================================================================
# 2. Fused gather -> fc1 -> act -> fc2 Triton kernel (tcgen05 via tl.dot / tl.dot_scaled)
# =====================================================================================================


@triton.jit
def _mx8_quant_tile(x, BM: tl.constexpr, BK: tl.constexpr):
    """In-register MXFP8 quantization of an fp32 ``[BM, BK]`` tile -> (e4m3 ``[BM, BK]``, e8m0 ``[BM, BK/32]``).

    Bit-exact twin of torch ``quantize_mxfp8``: finite-amax IEEE-exponent ceil scale (exact for subnormals),
    exact power-of-two rescale, RNE e4m3 with canonical +0, non-finite block -> scale 255 (NaN) + zero payload."""
    x3 = tl.reshape(x, [BM, BK // 32, 32])
    fin = (x3 == x3) & (tl.abs(x3) < float("inf"))
    amax = tl.max(tl.where(fin, tl.abs(x3), 0.0), axis=2)
    bad = tl.max(tl.where(fin, 0, 1), axis=2) > 0
    bits = amax.to(tl.int32, bitcast=True)
    sexp = ((bits >> 23) & 0xFF) - 135 + ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)
    sexp = tl.minimum(tl.maximum(sexp, -127), 126)
    inv = ((127 - sexp) << 23).to(tl.float32, bitcast=True)  # exact 2^-sexp
    # finite top-bin decode (#1049-3): payload cap 240 * 2^(120 - s) for s >= 120 (twin of _e4m3_top_cap)
    cap = tl.where(sexp >= 120, 240.0 * ((247 - sexp) << 23).to(tl.float32, bitcast=True), 448.0)
    q3 = tl.where(fin, x3, 0.0) * inv[:, :, None]
    q3 = tl.maximum(tl.minimum(q3, cap[:, :, None]), -cap[:, :, None])
    q3 = tl.where(tl.abs(q3) <= 0.0009765625, 0.0, q3)  # |v| <= 2^-10 rounds to 0 -> canonical +0
    q = tl.reshape(q3, [BM, BK]).to(tl.float8e4nv)
    return q, tl.where(bad, 255, sexp + 127).to(tl.uint8)


@triton.jit
def _mx8_dequant_tile(q, s, BM: tl.constexpr, BK: tl.constexpr):
    """Exact fp32 value of an MXFP8 tile (e4m3 * 2^(s-127); s = 255 -> NaN)."""
    si = s.to(tl.int32)
    sc = tl.where(si == 0, 5.877471754111438e-39, (si << 23).to(tl.float32, bitcast=True))  # 2^(s-127)
    sc = tl.where(si == 255, float("nan"), sc)
    q3 = tl.reshape(q.to(tl.float32), [BM, BK // 32, 32])
    return tl.reshape(q3 * sc[:, :, None], [BM, BK])


@triton.jit
def _fused_expert_ffn_kernel(
    x_ptr, src_ptr, offs_ptr, te_ptr, ts_ptr,
    w1_ptr, w1s_ptr, w2_ptr, w2s_ptr, o_ptr, h_ptr, aqd_ptr, xs_ptr,
    D, Fdim, Dout,
    stride_x, stride_w1e, stride_w1n, stride_w1se, stride_w1sn,
    stride_w2e, stride_w2n, stride_w2se, stride_w2sn, stride_o, stride_h, stride_aqd, stride_xs,
    BM: tl.constexpr, BDO: tl.constexpr, BF: tl.constexpr, BK: tl.constexpr,
    ACT: tl.constexpr, WFMT: tl.constexpr, EMIT: tl.constexpr,
):
    """One program = (row tile of one expert) x (BDO-wide output chunk).  H / A never leave registers.

    ``EMIT=True`` (backward replay, CroissAttn F1): instead of fc2, store the exact forward payloads — the
    BF16-rounded ``H`` and the dequantized MXFP8 ``A_q`` (exact in BF16) — using the identical fc1 instruction
    sequence, so the backward differentiates the function the forward actually evaluated."""
    if EMIT:
        n_out = 1
    else:
        n_out = tl.cdiv(Dout, BDO)
    pid = tl.program_id(0)
    pid_m = pid // n_out
    pid_o = pid % n_out
    e = tl.load(te_ptr + pid_m)
    if e < 0:
        return
    r0 = tl.load(ts_ptr + pid_m)
    r1 = tl.load(offs_ptr + e)
    rows = r0 + tl.arange(0, BM)
    rm = rows < r1
    rows64 = rows.to(tl.int64)
    src = tl.load(src_ptr + rows, mask=rm, other=0).to(tl.int64)
    e64 = e.to(tl.int64)
    o_cols = (pid_o * BDO + tl.arange(0, BDO)).to(tl.int64)  # int64: o_cols * stride_w2n must not wrap
    om_c = o_cols < Dout

    acc_o = tl.zeros([BM, BDO], dtype=tl.float32)
    for f0 in range(0, Fdim, BF):
        fn = (f0 + tl.arange(0, BF)).to(tl.int64)  # int64: (fn + Fdim) * stride_w1n must not wrap
        fm = fn < Fdim
        acc_g = tl.zeros([BM, BF], dtype=tl.float32)
        acc_u = tl.zeros([BM, BF], dtype=tl.float32)
        for k0 in range(0, D, BK):
            kk = k0 + tl.arange(0, BK)
            km = kk < D
            if WFMT == 0:
                xa = tl.load(x_ptr + src[:, None] * stride_x + kk[None, :], mask=rm[:, None] & km[None, :],
                             other=0.0)
                wg = tl.load(w1_ptr + e64 * stride_w1e + fn[None, :] * stride_w1n + kk[:, None],
                             mask=km[:, None] & fm[None, :], other=0.0)
                acc_g = tl.dot(xa, wg, acc_g)
                if ACT == 0:
                    wu = tl.load(w1_ptr + e64 * stride_w1e + (fn + Fdim)[None, :] * stride_w1n + kk[:, None],
                                 mask=km[:, None] & fm[None, :], other=0.0)
                    acc_u = tl.dot(xa, wu, acc_u)
            else:
                # X pre-quantized ONCE per token row (bit-exact twin of the in-register quantizer) instead of
                # re-quantizing it for every (expert slot x F-chunk x out-chunk) program
                xq = tl.load(x_ptr + src[:, None] * stride_x + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0)
                ks = k0 // 32 + tl.arange(0, BK // 32)
                ksm = ks < D // 32
                xs = tl.load(xs_ptr + src[:, None] * stride_xs + ks[None, :], mask=rm[:, None] & ksm[None, :],
                             other=127)
                kh = k0 // 2 + tl.arange(0, BK // 2)
                khm = kh < D // 2
                if WFMT == 1:
                    wg = tl.load(w1_ptr + e64 * stride_w1e + fn[None, :] * stride_w1n + kk[:, None],
                                 mask=km[:, None] & fm[None, :], other=0.0)
                else:
                    wg = tl.load(w1_ptr + e64 * stride_w1e + fn[None, :] * stride_w1n + kh[:, None],
                                 mask=khm[:, None] & fm[None, :], other=0)
                sg = tl.load(w1s_ptr + e64 * stride_w1se + fn[:, None] * stride_w1sn + ks[None, :],
                             mask=fm[:, None] & ksm[None, :], other=127)
                if WFMT == 1:
                    acc_g = tl.dot_scaled(xq, xs, "e4m3", wg, sg, "e4m3", acc_g)
                else:
                    acc_g = tl.dot_scaled(xq, xs, "e4m3", wg, sg, "e2m1", acc_g)
                if ACT == 0:
                    if WFMT == 1:
                        wu = tl.load(w1_ptr + e64 * stride_w1e + (fn + Fdim)[None, :] * stride_w1n + kk[:, None],
                                     mask=km[:, None] & fm[None, :], other=0.0)
                    else:
                        wu = tl.load(w1_ptr + e64 * stride_w1e + (fn + Fdim)[None, :] * stride_w1n + kh[:, None],
                                     mask=khm[:, None] & fm[None, :], other=0)
                    su = tl.load(w1s_ptr + e64 * stride_w1se + (fn + Fdim)[:, None] * stride_w1sn + ks[None, :],
                                 mask=fm[:, None] & ksm[None, :], other=127)
                    if WFMT == 1:
                        acc_u = tl.dot_scaled(xq, xs, "e4m3", wu, su, "e4m3", acc_u)
                    else:
                        acc_u = tl.dot_scaled(xq, xs, "e4m3", wu, su, "e2m1", acc_u)
        # activation from BF16-rounded H (bitwise-identical to the recompute in expert_ops' backward for WFMT=0)
        g = acc_g.to(tl.bfloat16).to(tl.float32)
        if ACT == 0:
            u = acc_u.to(tl.bfloat16).to(tl.float32)
            a = g * tl.sigmoid(g) * u
        else:
            rl = tl.maximum(g, 0.0, propagate_nan=tl.PropagateNan.ALL)  # relu(NaN)^2 = NaN (#910 P1-1)
            a = rl * rl
        a = tl.where(fm[None, :], a, 0.0)
        if EMIT:
            om2 = rm[:, None] & fm[None, :]
            hp = h_ptr + rows64[:, None] * stride_h + fn[None, :]
            tl.store(hp, acc_g.to(tl.bfloat16), mask=om2)
            if ACT == 0:
                tl.store(hp + Fdim, acc_u.to(tl.bfloat16), mask=om2)
            aq, asc = _mx8_quant_tile(a, BM, BF)
            tl.store(aqd_ptr + rows64[:, None] * stride_aqd + fn[None, :],
                     _mx8_dequant_tile(aq, asc, BM, BF).to(tl.bfloat16), mask=om2)
        elif WFMT == 0:
            w2t = tl.load(w2_ptr + e64 * stride_w2e + o_cols[None, :] * stride_w2n + fn[:, None],
                          mask=fm[:, None] & om_c[None, :], other=0.0)
            acc_o = tl.dot(a.to(tl.bfloat16), w2t, acc_o)
        else:
            aq, asc = _mx8_quant_tile(a, BM, BF)
            fs = f0 // 32 + tl.arange(0, BF // 32)
            s2 = tl.load(w2s_ptr + e64 * stride_w2se + o_cols[:, None] * stride_w2sn + fs[None, :],
                         mask=om_c[:, None] & (fs < Fdim // 32)[None, :], other=127)
            if WFMT == 1:
                w2t = tl.load(w2_ptr + e64 * stride_w2e + o_cols[None, :] * stride_w2n + fn[:, None],
                              mask=fm[:, None] & om_c[None, :], other=0.0)
                acc_o = tl.dot_scaled(aq, asc, "e4m3", w2t, s2, "e4m3", acc_o)
            else:
                fh = f0 // 2 + tl.arange(0, BF // 2)
                w2t = tl.load(w2_ptr + e64 * stride_w2e + o_cols[None, :] * stride_w2n + fh[:, None],
                              mask=(fh < Fdim // 2)[:, None] & om_c[None, :], other=0)
                acc_o = tl.dot_scaled(aq, asc, "e4m3", w2t, s2, "e2m1", acc_o)
    if not EMIT:
        tl.store(o_ptr + rows64[:, None] * stride_o + o_cols[None, :], acc_o.to(o_ptr.dtype.element_ty),
                 mask=rm[:, None] & om_c[None, :])


@triton.jit
def _act_bwd_q_kernel(h_ptr, dag_ptr, dh_ptr, R, Fdim, stride_h, stride_dag, stride_dh,
                      BLOCK_R: tl.constexpr, BLOCK_F: tl.constexpr, ACT: tl.constexpr):
    """Act backward from the forward's replayed BF16 ``H`` (row-owned, deterministic, no atomics).

    ``dag = BF16(g * dy) @ W2_q`` is already gate-weighted (the gate is applied to ``dy`` *before* the fc2
    backward, #910 P1-2: no ``inf * 0 = NaN`` when ``g = 0`` and no FP32 overflow of an ungated ``dy @ W2``).
      SwiGLU: dG = dag * u * silu'(g), dU = dag * silu(g);  ReLU^2: dH = where(g <= 0, 0, dag * 2 relu(g))
    (NaN-propagating, #910 P1-1)."""
    pid = tl.program_id(0)
    rows = (pid.to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
    rm = rows < R
    for f0 in range(0, Fdim, BLOCK_F):
        cols = f0 + tl.arange(0, BLOCK_F)
        m = rm[:, None] & (cols[None, :] < Fdim)
        hp = h_ptr + rows[:, None] * stride_h + cols[None, :]
        g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
        da = tl.load(dag_ptr + rows[:, None] * stride_dag + cols[None, :], mask=m, other=0.0).to(tl.float32)
        dhp = dh_ptr + rows[:, None] * stride_dh + cols[None, :]
        if ACT == 0:
            u = tl.load(hp + Fdim, mask=m, other=0.0).to(tl.float32)
            s = tl.sigmoid(g)
            silu = g * s
            # da * (u * silu'(g)): u * silu' is the (finite) exact partial; da * u first overflows (#1049 P2)
            # da == 0 -> exactly 0 (u * silu' may overflow to inf for u ~ bf16.max, #1126 P2)
            tl.store(dhp, tl.where(da == 0.0, 0.0, da * (u * (s * (1.0 + g * (1.0 - s))))).to(dh_ptr.dtype.element_ty),
                     mask=m)
            tl.store(dhp + Fdim, tl.where(da == 0.0, 0.0, da * silu).to(dh_ptr.dtype.element_ty), mask=m)
        else:
            rl = tl.maximum(g, 0.0, propagate_nan=tl.PropagateNan.ALL)
            tl.store(dhp, tl.where(g <= 0.0, 0.0, da * (2.0 * rl)).to(dh_ptr.dtype.element_ty), mask=m)


# (BM, BDO, BF, BK, num_warps, num_stages) per format; verified 0 spills & SMEM <= 99 KiB on GB300 (tests).
_CFG = {
    WFMT_BF16: (64, 256, 64, 64, 8, 2),
    WFMT_MXFP8: (128, 128, 64, 64, 8, 2),
    WFMT_W4A8: (128, 128, 64, 64, 8, 2),
}
# ReLU^2 MX override: full-Dout chunk (no fc1 recompute across output chunks) + BK=128.  GB300 A/B, CorrGDN2
# video_train fwd: MXFP8 5.20 -> 3.47 ms, W4A8 5.10 -> 3.40 ms; 0 spills (SwiGLU at BDO=256 spills 8-16 regs).
_CFG_ACT = {
    (WFMT_MXFP8, ACT_RELU2): (128, 256, 64, 128, 8, 2),
    (WFMT_W4A8, ACT_RELU2): (128, 256, 64, 128, 8, 2),
}


def _cfg(wfmt: int, act: int):
    return _CFG_ACT.get((wfmt, act), _CFG[wfmt])


def _pow2_cap(n: int, cap: int) -> int:
    return min(cap, max(16, triton.next_power_of_2(int(n))))


def _check_expert_shapes(din: int, w1q, w1s, w2q, w2s, ffn: int, act: int, wfmt: int) -> None:
    """Validate packed/quantized weight shapes against ``(ffn, act, wfmt)`` (prevents OOB weight reads)."""
    e = w1q.shape[0]
    h_rows = (2 if act == ACT_SWIGLU else 1) * ffn
    kpack = 2 if wfmt == WFMT_W4A8 else 1
    dout = w2q.shape[1]
    ok = (w1q.ndim == 3 and w2q.ndim == 3 and w2q.shape[0] == e and tuple(w1q.shape[1:]) == (h_rows, din // kpack)
          and w2q.shape[2] == ffn // kpack)
    if wfmt != WFMT_BF16:
        ok = ok and din % 32 == 0 and ffn % 32 == 0 and tuple(w1s.shape) == (e, h_rows, din // 32) \
            and tuple(w2s.shape) == (e, dout, ffn // 32)
    if not ok:
        raise ValueError(f"expert weight shapes {tuple(w1q.shape)}/{tuple(w2q.shape)} inconsistent with "
                         f"Din={din}, F={ffn}, act={act}, wfmt={wfmt} (SwiGLU w1 is [E, 2F, Din]; MX needs %32)")


_I32_ROW_LIMIT = 2 ** 31 - 4096


def _check_int32_limits(r: int, *ws: torch.Tensor) -> None:
    """Routed rows and per-expert weight sizes must stay inside the kernels' int32 row / tile arithmetic (#1049-2)."""
    if r > _I32_ROW_LIMIT:
        raise ValueError(f"routed rows R={r} exceed the int32-safe limit {_I32_ROW_LIMIT}")
    for w in ws:
        if w.dim() == 3 and w.shape[1] * w.shape[2] >= 2 ** 31:
            raise ValueError(f"per-expert weight {tuple(w.shape[1:])} exceeds 2^31 elements")


def _launch_fused(x, src, offs, w1q, w1s, w2q, w2s, ffn, act, wfmt, out, h, aqd, emit, tile_map):
    r = src.numel()
    din = x.shape[1]
    dout = w2q.shape[1]
    _check_int32_limits(r)
    _check_expert_shapes(din, w1q, w1s, w2q, w2s, ffn, act, wfmt)
    bm, bdo, bf, bk, nw, ns = _cfg(wfmt, act)
    bdo = _pow2_cap(dout, bdo)
    if dout % 32 or din % 32 or ffn % 32:
        # ragged widths (e.g. Dout=129): narrow tiles -> 0 spills under maxnreg=232 (#1049 P2, offline-verified)
        bdo, bf, bk = 32, 32, 32
    te, ts = tile_map if tile_map is not None else build_tile_map(offs, r, bm)
    grid = (te.numel() * (1 if emit else triton.cdiv(dout, bdo)),)
    has_s = wfmt != WFMT_BF16
    w1s_ = w1s if has_s else w1q
    w2s_ = w2s if has_s else w2q
    if has_s:
        xk, xs = quantize_mxfp8(x)  # once per token row; bit-exact twin of _mx8_quant_tile
    else:
        xk, xs = x, x
    _fused_expert_ffn_kernel[grid](
        xk, src, offs, te, ts, w1q, w1s_, w2q, w2s_, out, h, aqd, xs,
        din, ffn, dout,
        xk.stride(0), w1q.stride(0), w1q.stride(1),
        w1s_.stride(0) if has_s else 0, w1s_.stride(1) if has_s else 0,
        w2q.stride(0), w2q.stride(1),
        w2s_.stride(0) if has_s else 0, w2s_.stride(1) if has_s else 0,
        out.stride(0), h.stride(0), aqd.stride(0), xs.stride(0) if has_s else 0,
        BM=bm, BDO=bdo, BF=bf, BK=bk, ACT=act, WFMT=wfmt, EMIT=emit, num_warps=nw, num_stages=ns,
        # explicit register cap (audited 0 spills in tests): left to its heuristic, ptxas capped the ReLU^2 MX
        # variants at 128 regs (2-8 spills) and a narrow-Dout BF16 SwiGLU variant at 64 regs (2 spills); a 128 cap
        # spills the main BF16 SwiGLU tile.  232 regs x 256 threads = 59 K regs (<= 64 K/SM).
        maxnreg=232,
    )


def fused_expert_ffn_rows(x, src, offs, w1q, w1s, w2q, w2s, ffn: int, act: int, wfmt: int, tile_map=None):
    """Sorted-row output ``O [R, Dout]`` (row ``r`` = dispatched slot ``r``) of the fused FFN.  ``x`` BF16."""
    r = src.numel()
    out = x.new_empty(r, w2q.shape[1])
    if r == 0 or offs.numel() == 0:
        return out
    _launch_fused(x, src, offs, w1q, w1s, w2q, w2s, ffn, act, wfmt, out, out, out, False, tile_map)
    return out


def fused_expert_ffn_emit(x, src, offs, w1q, w1s, w2q, w2s, ffn: int, act: int, wfmt: int, tile_map=None):
    """Backward replay of the quantized forward: ``(H [R, 2F|F] bf16, A_q [R, F] bf16 = dequant(MXFP8(act(H))))``,
    produced by the same fc1 instruction stream as the forward (bitwise payload replay)."""
    if wfmt == WFMT_BF16:
        raise ValueError("emit replay is only used for quantized formats")
    r = src.numel()
    h = x.new_empty(r, (2 if act == ACT_SWIGLU else 1) * ffn)
    aqd = x.new_empty(r, ffn)
    if r == 0 or offs.numel() == 0:
        return h, aqd
    _launch_fused(x, src, offs, w1q, w1s, w2q, w2s, ffn, act, wfmt, aqd, h, aqd, True, tile_map)
    return h, aqd


def act_bwd_q(h, dag, act: int):
    """``dH`` from replayed ``H`` and the gate-weighted ``dag = BF16(g dy) @ W2_q`` (see ``_act_bwd_q_kernel``)."""
    h, dag = h.contiguous(), dag.contiguous()
    r = h.shape[0]
    dh = torch.empty_like(h)
    if r == 0:
        return dh
    br, bf = 16, 128
    _act_bwd_q_kernel[(triton.cdiv(r, br),)](h, dag, dh, r, _ffn_width(h.shape[1], act), h.stride(0),
                                            dag.stride(0), dh.stride(0), BLOCK_R=br, BLOCK_F=bf, ACT=act,
                                            num_warps=4)
    return dh


def route_meta(idx: torch.Tensor, e: int):
    """Host-sync-free routing metadata (stable argsort + scatter_add) -> ``perm i64, inv i32, offs i32``."""
    flat = idx.reshape(-1).to(torch.int64)
    r = flat.numel()
    perm = torch.argsort(flat, stable=True)
    inv = torch.empty(r, device=idx.device, dtype=torch.int32)
    inv[perm] = torch.arange(r, device=idx.device, dtype=torch.int32)
    counts = torch.zeros(e, device=idx.device, dtype=torch.int32).scatter_add_(
        0, flat, torch.ones(r, device=idx.device, dtype=torch.int32))
    return perm, inv, torch.cumsum(counts, 0, dtype=torch.int32)


def _ffn_width(w1_rows: int, act: int) -> int:
    return w1_rows // 2 if act == ACT_SWIGLU else w1_rows


# ---- schema-adaptive shims over @moe-kernels' ops (5-output fwd / 11-arg bwd  ->  7-output / 13-arg with te, ts) ----
def _eo_bwd_takes_tile_map() -> bool:
    return any(a.name == "te" for a in _eo.expert_ffn_bwd._opoverload._schema.arguments)


def _eo_fwd(x, idx, gate, w1, w2, act):
    """-> (out, h, perm, inv, offs, te_ts | None)."""
    res = _eo.expert_ffn_fwd(x, idx, gate, w1, w2, act)
    return res[0], res[1], res[2], res[3], res[4], (tuple(res[5:7]) if len(res) >= 7 else None)


def _eo_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, k, act, te_ts=None):
    if _eo_bwd_takes_tile_map():
        if te_ts is None:
            te_ts = build_tile_map(offs, perm.numel(), 128)
        return _eo.expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te_ts[0], te_ts[1], k, act)
    return _eo.expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, k, act)


def _fused_forward(x, idx, gate, w1q, w1s, w2q, w2s, ffn, act, wfmt, out_dtype):
    s, k = idx.shape
    e = w1q.shape[0]
    perm, inv, offs = route_meta(idx, e)
    src = perm // k
    xb = x.to(torch.bfloat16).contiguous()
    o = fused_expert_ffn_rows(xb, src, offs, w1q, w1s, w2q, w2s, ffn, act, wfmt)
    out = _eo.combine(o, inv, gate.reshape(-1).to(torch.float32).contiguous(), s, k, out_dtype)
    return out, perm, inv, offs


# =====================================================================================================
# 3. Custom ops: training (fwd in wfmt, BF16-recompute bwd) and inference (pre-quantized, no grad)
# =====================================================================================================


@torch.library.custom_op(f"{NS}::fused_expert_ffn_fwd", mutates_args=())
def fused_expert_ffn_fwd(x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor,
                         w2: torch.Tensor, act: int, wfmt: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                                         torch.Tensor]:
    s, k = idx.shape
    e = w1.shape[0]
    ffn = _ffn_width(w1.shape[1], act)
    _check_int32_limits(idx.numel(), w1, w2)  # before route_meta / any kernel (#1126-A)
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        # exact (FP32/FP64) path: reuse the unfused op; formats are a BF16-only feature
        out, _h, perm, inv, offs, _tt = _eo_fwd(x, idx, gate, w1, w2, act)
        return out, perm, inv, offs
    w1q, w1s, w2q, w2s = quantize_expert_weights(w1, w2, wfmt)
    if e == 0 or s == 0:
        perm, inv, offs = route_meta(idx, e)
        return x.new_zeros(s, w2.shape[1]), perm, inv, offs
    return _fused_forward(x, idx, gate, w1q, w1s, w2q, w2s, ffn, act, wfmt, x.dtype)


@fused_expert_ffn_fwd.register_fake
def _(x, idx, gate, w1, w2, act, wfmt):
    s, k = idx.shape
    r = s * k
    return (x.new_empty(s, w2.shape[1]), idx.new_empty(r, dtype=torch.int64), idx.new_empty(r, dtype=torch.int32),
            idx.new_empty(w1.shape[0], dtype=torch.int32))


def _setup_ctx(ctx, inputs, output):
    x, idx, gate, w1, w2, act, wfmt = inputs
    _, perm, inv, offs = output
    ctx.save_for_backward(x, idx, gate, w1, w2, perm, inv, offs)
    ctx.act = act
    ctx.wfmt = wfmt


def _bwd_quantized(dout, x, idx, gate, w1, w2, perm, inv, offs, act, wfmt):
    """CroissAttn F1/F2-consistent backward of the MXFP8 / W4A8 forward (STE through the RTN quantizers).

    Payloads are replayed exactly: ``H`` and ``A_q`` from the forward's own fc1 instruction stream (EMIT mode),
    ``X_q`` / ``W1_q`` / ``W2_q`` via the bit-exact torch twins of the quantizers (all exactly BF16-representable).
      dO = BF16(g dy) ; dA = dO W2_q ; dgate = <dy, o_q> (o_q replayed) ; dH = act'(H) dA ; dX = dH W1_q ;
      dW1 = dH^T X_q ; dW2 = dO^T A_q     — BF16 GEMMs with FP32 accumulation, no backward re-quantization
    (so no token-axis scale blocks can straddle experts and no SR is needed: CroissAttn F4/F5 not applicable).
    Weight grads accumulate straight into the master dtype (FP32 masters -> FP32 ``wgrad`` output).
    Documented limit: the replayed ``A_q`` backward operand is BF16 (exact for every MXFP8 value with
    |v| >= 2^-133, i.e. all but ~1e-40-scale activations), as in any BF16-operand backward GEMM."""
    s, k = idx.shape
    e = w1.shape[0]
    ffn = _ffn_width(w1.shape[1], act)
    r = perm.numel()
    if r == 0:
        return x.new_zeros(x.shape), gate.new_zeros(gate.shape), w1.new_zeros(w1.shape), w2.new_zeros(w2.shape)
    _check_int32_limits(r, w1, w2)  # wgrad / grouped_rows are called directly (bypassing expert_ops' guard)
    x = x.contiguous()
    w1q, w1s, w2q, w2s = quantize_expert_weights(w1, w2, wfmt)
    deq = dequantize_mxfp8 if wfmt == WFMT_MXFP8 else dequantize_mxfp4
    w1d = deq(w1q, w1s).to(torch.bfloat16).contiguous()
    w2d = deq(w2q, w2s).to(torch.bfloat16).contiguous()
    xd = dequantize_mxfp8(*quantize_mxfp8(x)).to(torch.bfloat16).contiguous()
    src = perm // k
    tm_f = build_tile_map(offs, r, _cfg(wfmt, act)[0])
    h, aqd = fused_expert_ffn_emit(x, src, offs, w1q, w1s, w2q, w2s, ffn, act, wfmt, tile_map=tm_f)
    # exact replay of the BF16 expert outputs the forward combined -> dgate = <dy, o_q> (CroissAttn F2 D*)
    o_rep = fused_expert_ffn_rows(x, src, offs, w1q, w1s, w2q, w2s, ffn, act, wfmt, tile_map=tm_f)
    dout = dout.to(torch.bfloat16).contiguous()
    gate_r = gate.reshape(-1).to(torch.float32).index_select(0, perm).contiguous()
    tm = build_tile_map(offs, r, 128)
    dog = dout.index_select(0, src)
    dgate_r = (dog.float() * o_rep.float()).sum(1)                        # D*: <dy, o_q> (FP32)
    # gate applied to dy BEFORE the fc2 backward (#910 P1-2): do = BF16(g * dy), exactly autograd's dO
    dog = (dog.float() * gate_r[:, None]).to(torch.bfloat16).contiguous()
    dag = grouped_rows(dog, w2d, offs, stride_bk=w2d.stride(1), stride_bn=1, n_out=ffn, k_dim=w2d.shape[1],
                       tile_map=tm)                                        # [R, F]  = (g dy) @ W2_q[e]
    dh = act_bwd_q(h, dag, act)
    dw2 = wgrad(dog, aqd, offs, e, out_dtype=w2.dtype)                    # [E, Dout, F] = (g dy)^T A_q
    dxs = dgrad_fc1_rows(dh, w1d, offs, tile_map=tm)                      # [R, Din]
    dw1 = wgrad(dh, xd, offs, e, src_b=src, out_dtype=w1.dtype)            # [E, H, Din]
    dx = _eo.combine(dxs, inv, None, s, k, x.dtype)
    dgate = dgate_r.index_select(0, inv.long()).view(s, k).to(gate.dtype)
    return dx, dgate, dw1, dw2


@torch.library.custom_op(f"{NS}::fused_expert_ffn_bwd", mutates_args=())
def fused_expert_ffn_bwd(dout: torch.Tensor, x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor,
                         w1: torch.Tensor, w2: torch.Tensor, perm: torch.Tensor, inv: torch.Tensor,
                         offs: torch.Tensor, act: int, wfmt: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                                           torch.Tensor]:
    """Backward of ``fused_expert_ffn_fwd``.  BF16: recompute ``H`` + ``expert_ops.expert_ffn_bwd`` (bitwise equal to
    the unfused op).  MXFP8 / W4A8: exact forward-payload replay (``_bwd_quantized``)."""
    k = idx.shape[1]
    _check_int32_limits(perm.numel(), w1, w2)  # BF16 delegate path too (#1126-A)
    if x.is_cuda and x.dtype == torch.bfloat16 and wfmt != WFMT_BF16:
        return _bwd_quantized(dout, x, idx, gate, w1, w2, perm, inv, offs, act, wfmt)
    w1c = w1.to(x.dtype).contiguous()
    w2c = w2.to(x.dtype).contiguous()
    tt = None
    if x.is_cuda and x.dtype == torch.bfloat16 and perm.numel() > 0:
        src = perm // k
        tt = build_tile_map(offs, src.numel(), 128)
        h, _a = gather_fc1_swiglu(x, src, w1c, offs, save_h=True, tile_map=tt, act=act)
    else:
        _o, h, perm, inv, offs, tt = _eo_fwd(x, idx, gate, w1c, w2c, act)
    dx, dgate, dw1, dw2 = _eo_bwd(dout, x, gate, w1c, w2c, h, perm, inv, offs, k, act, tt)
    return dx, dgate, dw1.to(w1.dtype), dw2.to(w2.dtype)


@fused_expert_ffn_bwd.register_fake
def _(dout, x, idx, gate, w1, w2, perm, inv, offs, act, wfmt):
    return x.new_empty(x.shape), gate.new_empty(gate.shape), w1.new_empty(w1.shape), w2.new_empty(w2.shape)


def _backward(ctx, dout, _dperm, _dinv, _doffs):
    x, idx, gate, w1, w2, perm, inv, offs = ctx.saved_tensors
    if dout is None:
        return None, None, None, None, None, None, None
    dx, dgate, dw1, dw2 = fused_expert_ffn_bwd(dout.contiguous(), x, idx, gate, w1, w2, perm, inv, offs, ctx.act,
                                               ctx.wfmt)
    return dx, None, dgate, dw1, dw2, None, None


fused_expert_ffn_fwd.register_autograd(_backward, setup_context=_setup_ctx)


@torch.library.custom_op(f"{NS}::fused_expert_ffn_q_fwd", mutates_args=())
def fused_expert_ffn_q_fwd(x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1q: torch.Tensor,
                           w1s: torch.Tensor, w2q: torch.Tensor, w2s: torch.Tensor, ffn: int, act: int,
                           wfmt: int) -> torch.Tensor:
    s, _k = idx.shape
    if s == 0 or w1q.shape[0] == 0:
        return x.new_zeros(s, w2q.shape[1])
    _check_int32_limits(idx.numel(), w1q, w2q)  # before route_meta (#1126-A)
    # raw-op callers may pass non-unit inner strides (#1049 P2): kernels assume dense rows
    x, idx, gate = x.contiguous(), idx.contiguous(), gate.contiguous()
    w1q, w1s, w2q, w2s = (t.contiguous() for t in (w1q, w1s, w2q, w2s))
    return _fused_forward(x, idx, gate, w1q, w1s, w2q, w2s, ffn, act, wfmt, x.dtype)[0]


@fused_expert_ffn_q_fwd.register_fake
def _(x, idx, gate, w1q, w1s, w2q, w2s, ffn, act, wfmt):
    return x.new_empty(idx.shape[0], w2q.shape[1])


# ---- public AutocastCUDA (FP64 preserved; FP32 -> autocast dtype; never silent FP32) ----
_AUTOCAST_LIB = torch.library.Library(NS, "IMPL")


def _ac(t, dt):
    return t.to(dt) if t.dtype in (torch.float16, torch.bfloat16, torch.float32) else t


def _ac_fwd(x, idx, gate, w1, w2, act, wfmt):
    dt = torch.get_autocast_dtype("cuda")
    xa = _ac(x, dt)
    if xa.dtype == torch.bfloat16 and wfmt != WFMT_BF16:
        # MX formats quantize straight from the (FP32) master weights - never FP32 -> BF16 -> MXFP8 double rounding
        wc = (lambda t: t)
    else:
        # BF16 format, FP16 autocast (formats are a BF16-only feature -> exact unfused path) or FP64: weights follow
        # the activation dtype so the exact path never sees mixed operand dtypes
        wc = (lambda t: t.to(xa.dtype) if t.dtype in (torch.float16, torch.bfloat16, torch.float32) else t)
    with torch.amp.autocast("cuda", enabled=False):
        return fused_expert_ffn_fwd(xa, idx, gate if gate.dtype == torch.float64 else gate.float(),
                                    wc(w1), wc(w2), act, wfmt)


def _ac_q_fwd(x, idx, gate, w1q, w1s, w2q, w2s, ffn, act, wfmt):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return fused_expert_ffn_q_fwd(_ac(x, dt), idx, gate.float(), w1q, w1s, w2q, w2s, ffn, act, wfmt)


def _ac_bwd(dout, x, idx, gate, w1, w2, perm, inv, offs, act, wfmt):
    with torch.amp.autocast("cuda", enabled=False):
        return fused_expert_ffn_bwd(dout, x, idx, gate, w1, w2, perm, inv, offs, act, wfmt)


_AUTOCAST_LIB.impl("fused_expert_ffn_fwd", _ac_fwd, "AutocastCUDA")
_AUTOCAST_LIB.impl("fused_expert_ffn_q_fwd", _ac_q_fwd, "AutocastCUDA")
_AUTOCAST_LIB.impl("fused_expert_ffn_bwd", _ac_bwd, "AutocastCUDA")


# =====================================================================================================
# 4. Python API
# =====================================================================================================


def _parse(act, wfmt):
    a = ACTS[act] if isinstance(act, str) else int(act)
    w = WFMTS[wfmt] if isinstance(wfmt, str) else int(wfmt)
    return a, w


def fused_expert_ffn(x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
                     act: str | int = "swiglu", wfmt: str | int = "bf16") -> torch.Tensor:
    """Drop-in for ``expert_ops.expert_ffn`` (same tensors / semantics / default ``act``) with fused fc1->act->fc2 and
    optional MXFP8 / W4A8 expert GEMMs in the forward (exact forward-payload-replay backward)."""
    a, w = _parse(act, wfmt)
    if not x.is_cuda:
        from .reference import expert_ffn_reference
        out = expert_ffn_reference(x, idx, gate, w1, w2, a)
        ins = (x, gate, w1, w2)
        if torch.is_grad_enabled() and not out.requires_grad and any(t.requires_grad for t in ins):
            # empty route (S == 0 or k == 0): attach a zero-valued graph so autograd yields zero grads (#1049 P2)
            out = out + sum((t.sum() * 0).to(out.dtype) for t in ins if t.requires_grad)
        return out
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    return fused_expert_ffn_fwd(x.contiguous(), idx.contiguous(), gate.contiguous(), w1.contiguous(),
                                w2.contiguous(), a, w)[0]


class ExpertWeightCache:
    """Inference-time quantized expert weights, refreshed only when the parameter version / storage changes.

    Limitation: writes through an independent alias of the same storage (``t.set_(w.untyped_storage(), ...)`` or
    ``w.data``) do not bump ``w._version``; call ``invalidate()`` after such writes."""

    def __init__(self, wfmt: str | int = "mxfp8", act: str | int = "swiglu"):
        self.act, self.wfmt = _parse(act, wfmt)
        self._key = None
        self._refs = None
        self._q = None

    def invalidate(self) -> None:
        """Drop the cached quantized weights (next call re-quantizes)."""
        self._key = None
        self._refs = None
        self._q = None

    @staticmethod
    def _version(t: torch.Tensor):
        try:
            return t._version
        except RuntimeError:  # inference tensors carry no version counter (and cannot be mutated in place)
            return None

    def _refresh(self, w1, w2):
        key = tuple((t.data_ptr(), self._version(t), t.dtype, tuple(t.shape), t.stride()) for t in (w1, w2))
        # inference tensors (created under torch.inference_mode) have no version counter yet CAN be mutated in place
        # inside inference_mode -> never trust a cached copy for them (re-quantize every call).  The weakref identity
        # check guards allocator address reuse (a new tensor at the same data_ptr with an equal _version, #1049-1).
        same_objs = self._refs is not None and self._refs[0]() is w1 and self._refs[1]() is w2
        if any(k[1] is None for k in key) or key != self._key or not same_objs:
            with torch.no_grad():
                self._q = quantize_expert_weights(w1.detach(), w2.detach(), self.wfmt)
            self._key = key
            self._refs = (weakref.ref(w1), weakref.ref(w2))
        return self._q

    def weight_bytes(self) -> int:
        return 0 if self._q is None else sum(t.numel() * t.element_size() for t in self._q)

    @torch.no_grad()
    def __call__(self, x, idx, gate, w1, w2):
        w1q, w1s, w2q, w2s = self._refresh(w1, w2)
        ffn = _ffn_width(w1.shape[1], self.act)
        if idx.dtype != torch.int32:
            idx = idx.to(torch.int32)
        return fused_expert_ffn_q_fwd(x.contiguous(), idx.contiguous(), gate.contiguous(), w1q, w1s, w2q, w2s,
                                      ffn, self.act, self.wfmt)


def get_fused_kernels():
    """Triton JITFunctions owned by this module (for 0-spill / SMEM audits)."""
    return [_fused_expert_ffn_kernel, _act_bwd_q_kernel]


__all__ = [
    "ExpertWeightCache", "WFMT_BF16", "WFMT_MXFP8", "WFMT_W4A8", "dequantize_mxfp4", "dequantize_mxfp8",
    "fused_expert_ffn", "fused_expert_ffn_rows", "get_fused_kernels", "quantize_expert_weights",
    "quantize_mxfp4", "quantize_mxfp8", "route_meta",
]

_ = math  # keep import for downstream numerics helpers
