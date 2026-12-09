#!/usr/bin/env python3
"""Task G24-A1: 64x64 Hyena 2D long-conv on sm_103a Tensor Cores (cleanroom Triton DFT-as-GEMM).

Drop-in for `second_opt.vos.hyena_nd.nvsubq_fused_fftconv2d_btchw` at H = W = 64 (the 1024^2 H4-K4 Hyena mixers),
replacing the CUDA-core FP16x2 FFT kernels `fused_fft_conv2d_{fwd,bwd}_h2_kernel` (owned nvsubq ext).

Math (per channel image x [64, 64], grouped real filter k [KH, KW] -> k_circ [128, 128] circularly shifted by crop):
    y = IDFT2_128( DFT2_128(x_pad) * Kf )[:64, :64] + shortcut[c] * x,   Kf = FFT2(k_circ)          (alias-free)
Two channels of one filter group are packed as one complex image z = x_a + i x_b; the filter is real, so
conv(z) = conv(x_a) + i conv(x_b) exactly and every transform is a plain complex 128-point DFT executed as real GEMMs
on Tensor Cores (`tl.dot`, FP16 operands / FP32 accumulate).  DFT matrices are unitary (1/sqrt(128) per axis) and Kf is
stored normalised per group (`Kf / s_g`, s_g re-applied in FP32), so FP16 operands stay far from overflow.
Frequency-major ("cat") formulation, real & imaginary parts fused along K / N:
    W[kw, (ri, h)]   = B1^T @ R,   R[(ab, w), (ri, h)] = (x_a, x_b ; x_b, -x_a)[h, w]               (128 x 128 x 128)
    O[kw, (kh, ri)]  = W @ S2[:, kh-block]                                                          (128 x 2KB x 128)
    P = O * Kf_hat (complex, FP32)
    Q[kw, (h, ri)]  += P @ T2[kh-block, :]                                                          (128 x 128 x 2KB)
    y^T[(ab, w), h]  = C1^T @ Q_r + C2^T @ Q_i                                                      (2 x 128 x 64 x 128)
Backward: dx = the same kernel with conj(Kf) on dy (+ shortcut * dy, + deterministic per-(bt, c) dshortcut partials);
dK: Sum_n G_n * conj(X_n) over (bt, channel pairs of the group) accumulated in registers per (kw-block, group,
bt-split) program (x and dy pairs stacked along M for the w-stage and along N for the h-stage; 0 atomics), then
Re(IFFT2) of the 256 group spectra in FP32 (the pair packing contributes S + iD with S, D spectra of real signals, so
Re(IFFT2) is exactly the wanted correlation).
Every channel pair is scaled by a power of two (max |.| in (0.5, 1]) before the FP16 cast and unscaled in FP32, so tiny
gradients (dy ~ 1e-7) never hit FP16 subnormals and large activations never overflow.
Ineligible calls (H, W != 64, FiLM per-sample filters, an odd group size, FP32 inputs, non sm_100-class GPUs or
< 176 KiB opt-in SMEM) fall through to the previous implementation unchanged.
"""
from __future__ import annotations

import hashlib
import math
import sys
import threading
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OWN_FILES = ("g24_hyena64_tc_fft_sm103.py", "tests/test_g24_hyena64_tc_fft_sm103.py")
N_FFT = 128
HW = 64
# tuned on GB300 (pilot, [2, 16, 2048, 64, 64]): see the G24-A1 bench JSON
FWD_CFG = {"KB": 32, "num_warps": 4, "num_stages": 2}
DK_CFG = {"KWB": 64, "NSPLIT": 4, "num_warps": 8, "num_stages": 3}
MIN_OPTIN_SMEM = 176 * 1024          # conv 112 KiB, dK 168 KiB dynamic SMEM (sm_100 / sm_103 class GPUs only; #2946)


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in OWN_FILES if (_HERE / f).exists()}


# =============================================================================
# 1. DFT matrices (float64 -> FP16, cached per device)
# =============================================================================

_MATS: dict[Any, dict[str, torch.Tensor]] = {}


def dft_mats_f64() -> dict[str, torch.Tensor]:
    n, s = N_FFT, 1.0 / math.sqrt(N_FFT)
    sp = torch.arange(HW, dtype=torch.float64)
    fr = torch.arange(n, dtype=torch.float64)
    th = 2.0 * math.pi * sp[:, None] * fr[None, :] / n          # [64 spatial, 128 freq]
    c, si = torch.cos(th) * s, torch.sin(th) * s
    b1 = torch.cat([c, si], 0)                                   # [128 (ab, w), 128 kw]: W_r = x_a c + x_b si
    s2 = torch.zeros(2, HW, n, 2, dtype=torch.float64)           # [ri_in, h, kh, ri_out]
    s2[0, :, :, 0], s2[1, :, :, 0], s2[0, :, :, 1], s2[1, :, :, 1] = c, si, -si, c
    t2 = torch.zeros(n, 2, HW, 2, dtype=torch.float64)           # [kh, ri_in, h, ri_out]
    t2[:, 0, :, 0], t2[:, 0, :, 1], t2[:, 1, :, 0], t2[:, 1, :, 1] = c.t(), si.t(), -si.t(), c.t()
    c1 = torch.cat([c.t(), si.t()], 1)                           # [128 kw, 128 (ab, w)]
    c2 = torch.cat([-si.t(), c.t()], 1)
    s2 = s2.reshape(2 * HW, 2 * n)
    return {"b1": b1, "b1t": b1.t(), "s2": s2, "ct": c.t(), "sit": si.t(), "t2": t2.reshape(2 * n, 2 * HW), "c1t": c1.t(), "c2t": c2.t()}


def dft_mats(device: torch.device) -> dict[str, torch.Tensor]:
    key = (device.type, device.index)
    if key not in _MATS:
        with torch.inference_mode(False):                # never cache inference tensors process-wide
            _MATS[key] = {k: v.to(device=device, dtype=torch.float16).contiguous() for k, v in dft_mats_f64().items()}
    return _MATS[key]


# =============================================================================
# 2. Filter spectrum (FP32 torch.fft on the C_k group filters only)
# =============================================================================


def _circ_index(kh: int, kw: int, crop_h: int, crop_w: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return (torch.arange(kh, device=dev) - int(crop_h)) % N_FFT, (torch.arange(kw, device=dev) - int(crop_w)) % N_FFT


def build_kf_hat(kern_hw: torch.Tensor, crop_h: int, crop_w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """kern_hw [1, C_k, KH, KW] -> (Kf / s_g as FP16 [C_k, 2, 128, 128] (re, im; [kh, kw]), s_g FP32 [C_k])."""
    _, ck, kh, kw = kern_hw.shape
    uh, uw = _circ_index(kh, kw, crop_h, crop_w, kern_hw.device)
    k_circ = torch.zeros((ck, N_FFT, N_FFT), device=kern_hw.device, dtype=torch.float32)
    k_circ[:, uh[:, None], uw[None, :]] = kern_hw[0].float()
    kf = torch.fft.fft2(k_circ)
    kri = torch.stack([kf.real, kf.imag], 1)
    sg = kri.abs().amax(dim=(1, 2, 3)).clamp_min(1e-30)
    return (kri / sg[:, None, None, None]).to(torch.float16).contiguous(), sg.contiguous()


# =============================================================================
# 3. Kernels
# =============================================================================


@triton.jit
def _g24_conv_kernel(in_ptr, out_ptr, aux_ptr, dsc_ptr, kf_ptr, sg_ptr, sc_ptr, b1t_ptr, s2_ptr, t2_ptr, c1t_ptr,
                     c2t_ptr, C, GS, HAS_SC: tl.constexpr, CONJ: tl.constexpr, DSC: tl.constexpr, KB: tl.constexpr):
    """One channel pair (c0, c0+1) of one (b, t) per program.  out = conv(in) [conj filter if CONJ] * s_g + sc * in;
    DSC: dsc[bt, c] = sum_{h,w} in * aux (deterministic partials)."""
    pid = tl.program_id(0)
    half_c = C // 2
    bt = pid // half_c
    c0 = (pid % half_c) * 2
    grp = c0 // GS
    base = (bt * C + c0).to(tl.int64) * 4096

    r64 = tl.arange(0, 64)
    r128 = tl.arange(0, 128)
    r2kb = tl.arange(0, 2 * KB)
    rkb = tl.arange(0, KB)
    m128 = r128[:, None] * 128 + r128[None, :]
    ab = r128 // 64
    ri = r128 // 64
    # R[(ab, w), (ri, h)] = sign * x_{ab ^ ri}[h, w], sign = -1 iff ab = ri = 1
    chan = ab[:, None] ^ ri[None, :]
    roff = chan * 4096 + (r128 % 64)[None, :] * 64 + (r128 % 64)[:, None]
    rv = tl.load(in_ptr + base + roff).to(tl.float32)
    # independent power-of-two scale per channel (the filter is real: conv(s_a x_a + i s_b x_b) = s_a y_a + i s_b y_b),
    # so a small channel never inherits its partner's FP16 rounding; an all-zero channel gets scale 0 (exact 0 out)
    av = tl.abs(rv)
    am_a = tl.max(tl.where(chan == 0, av, 0.0))
    am_b = tl.max(tl.where(chan == 1, av, 0.0))
    e_a = tl.ceil(tl.log2(tl.maximum(am_a, 1e-38)))
    e_b = tl.ceil(tl.log2(tl.maximum(am_b, 1e-38)))
    ps_a = tl.where(am_a > 0, tl.exp2(-e_a), 0.0)
    ps_b = tl.where(am_b > 0, tl.exp2(-e_b), 0.0)
    inv_a = tl.where(am_a > 0, tl.exp2(e_a), 0.0)
    inv_b = tl.where(am_b > 0, tl.exp2(e_b), 0.0)
    rv = tl.where((ab[:, None] & ri[None, :]) == 1, -rv, rv) * tl.where(chan == 0, ps_a, ps_b)
    wcat = tl.dot(tl.load(b1t_ptr + m128), rv.to(tl.float16)).to(tl.float16)           # [128 kw, 128 (ri, h)]

    qcat = tl.zeros((128, 128), dtype=tl.float32)                                       # [128 kw, 128 (h, ri)]
    kbase = grp.to(tl.int64) * 32768
    for kb0 in tl.range(0, 128, KB):
        s2b = tl.load(s2_ptr + r128[:, None] * 256 + (2 * kb0 + r2kb)[None, :])        # [128, 2KB]
        o_r, o_i = tl.split(tl.reshape(tl.dot(wcat, s2b), (128, KB, 2)))               # [128 kw, KB kh]
        k_off = (kb0 + rkb)[None, :] * 128 + r128[:, None]                               # Kf^T [128 kw, KB kh]
        k_r = tl.load(kf_ptr + kbase + k_off).to(tl.float32)
        k_i = tl.load(kf_ptr + kbase + 16384 + k_off).to(tl.float32)
        if CONJ:
            k_i = -k_i
        pcat = tl.reshape(tl.join(o_r * k_r - o_i * k_i, o_r * k_i + o_i * k_r), (128, 2 * KB)).to(tl.float16)
        t2b = tl.load(t2_ptr + (2 * kb0 + r2kb)[:, None] * 128 + r128[None, :])         # [2KB, 128]
        qcat = tl.dot(pcat, t2b, qcat)
    q_r, q_i = tl.split(tl.reshape(qcat, (128, 64, 2)))
    ypt = tl.dot(tl.load(c1t_ptr + m128), q_r.to(tl.float16))
    ypt = tl.dot(tl.load(c2t_ptr + m128), q_i.to(tl.float16), ypt)                      # [128 (ab, w), 64 h]
    ypt = ypt * (tl.load(sg_ptr + grp) * tl.where(ab == 1, inv_b, inv_a))[:, None]
    yoff = base + (ab * 4096 + (r128 % 64))[:, None] + r64[None, :] * 64
    if HAS_SC or DSC:
        xin = tl.load(in_ptr + yoff).to(tl.float32)
    if HAS_SC:
        sc = tl.load(sc_ptr + c0 + ab).to(tl.float32)
        ypt = ypt + xin * sc[:, None]
    if DSC:
        prod = tl.sum(xin * tl.load(aux_ptr + yoff).to(tl.float32), axis=1)            # [128 (ab, w)]
        part = tl.sum(tl.reshape(prod, (2, 64)), axis=1)                                 # [2]
        tl.store(dsc_ptr + bt * C + c0 + tl.arange(0, 2), part)
    tl.store(out_ptr + yoff, ypt.to(out_ptr.dtype.element_ty))


@triton.jit
def _g24_dk_kernel(x_ptr, g_ptr, acc_ptr, b1_ptr, ct_ptr, sit_ptr, C, GS, CK, BT, BTS, KWB: tl.constexpr):
    """acc[s, grp, ri, kh, kw-block] = sum_{bt in split s, pairs of grp} G * conj(X) (unitary-DFT spectra).
    Per iteration the x pair and the dy pair are stacked along M for the w-stage (M = 128) and along N for the
    h-stage (N = 2 KWB); the four planes are loaded as plain vectorised tiles (G25-A: no pointer-select gather);
    each channel is power-of-two scaled into FP16 (see below).  kw-block is the fastest grid axis so the
    programs sharing one (x, dy) pair run together (L2 reuse)."""
    jb = tl.program_id(0)
    grp = tl.program_id(1)
    sp = tl.program_id(2)
    npair = GS // 2

    r64 = tl.arange(0, 64)
    r128 = tl.arange(0, 128)
    rkw = tl.arange(0, KWB)
    o64 = r64[:, None] * 64 + r64[None, :]                                               # one [64 h, 64 w] plane
    boff = r64[:, None] * 128 + (jb * KWB + rkw)[None, :]
    c_b = tl.load(b1_ptr + boff)                                                         # [64 w, KWB]  cos
    si_b = tl.load(b1_ptr + 64 * 128 + boff)                                             # [64 w, KWB]  sin
    nsi_b = -si_b
    toff = r128[:, None] * 64 + r64[None, :]
    ct = tl.load(ct_ptr + toff)                                                          # [128 kh, 64 h]
    sit = tl.load(sit_ptr + toff)
    nsit = -sit
    acc_r = tl.zeros((128, KWB), dtype=tl.float32)
    acc_i = tl.zeros((128, KWB), dtype=tl.float32)
    for it in tl.range(0, BTS * npair):
        bt = sp * BTS + it // npair
        c0 = grp * GS + 2 * (it % npair)
        ok = bt < BT
        base = (bt * C + c0).to(tl.int64) * 4096
        # four plain (vectorised) plane loads: x_a, x_b, dy_a, dy_b
        xa = tl.load(x_ptr + base + o64, mask=ok, other=0.0).to(tl.float32)
        xb = tl.load(x_ptr + base + 4096 + o64, mask=ok, other=0.0).to(tl.float32)
        ga = tl.load(g_ptr + base + o64, mask=ok, other=0.0).to(tl.float32)
        gb = tl.load(g_ptr + base + 4096 + o64, mask=ok, other=0.0).to(tl.float32)
        # Per-channel, per-source power-of-two scales with a common product per channel (s_x,c * s_g,c = 2^-(Ex+Eg)
        # for both channels, so G_c conj(X_c) stays exactly weighted); each channel's (x, dy) exponents are balanced
        # by a reciprocal geometric shift d_c, and a channel with an all-zero x or dy (zero dK contribution) is
        # dropped so its magnitude can never swamp its partner in FP16.
        am_xa = tl.max(tl.abs(xa))
        am_xb = tl.max(tl.abs(xb))
        am_ga = tl.max(tl.abs(ga))
        am_gb = tl.max(tl.abs(gb))
        act_a = (am_xa > 0) & (am_ga > 0)
        act_b = (am_xb > 0) & (am_gb > 0)
        e_xa = tl.ceil(tl.log2(tl.maximum(am_xa, 1e-38)))
        e_ga = tl.ceil(tl.log2(tl.maximum(am_ga, 1e-38)))
        e_xb = tl.ceil(tl.log2(tl.maximum(am_xb, 1e-38)))
        e_gb = tl.ceil(tl.log2(tl.maximum(am_gb, 1e-38)))
        d_a = tl.floor((e_xa - e_ga) * 0.5)
        d_b = tl.floor((e_xb - e_gb) * 0.5)
        e_tx = tl.maximum(tl.where(act_a, e_xa - d_a, -1e30), tl.where(act_b, e_xb - d_b, -1e30))
        e_tg = tl.maximum(tl.where(act_a, e_ga + d_a, -1e30), tl.where(act_b, e_gb + d_b, -1e30))
        any_act = act_a | act_b
        e_tx = tl.where(any_act, e_tx, 0.0)
        e_tg = tl.where(any_act, e_tg, 0.0)
        s_xa = tl.where(act_a, tl.exp2(-(d_a + e_tx)), 0.0)
        s_ga = tl.where(act_a, tl.exp2(d_a - e_tg), 0.0)
        s_xb = tl.where(act_b, tl.exp2(-(d_b + e_tx)), 0.0)
        s_gb = tl.where(act_b, tl.exp2(d_b - e_tg), 0.0)
        # stack (x, dy) along M: rows (src, h)
        a16 = tl.reshape(tl.permute(tl.join((xa * s_xa).to(tl.float16), (ga * s_ga).to(tl.float16)), (2, 0, 1)), (128, 64))
        b16 = tl.reshape(tl.permute(tl.join((xb * s_xb).to(tl.float16), (gb * s_gb).to(tl.float16)), (2, 0, 1)), (128, 64))
        wr = tl.dot(a16, c_b)
        wr = tl.dot(b16, si_b, wr)                                                      # [128 (src, h), KWB]
        wi = tl.dot(b16, c_b)
        wi = tl.dot(a16, nsi_b, wi)
        # [(src, h), kw] -> [h, (kw, src)]
        wr2 = tl.reshape(tl.permute(tl.reshape(wr.to(tl.float16), (2, 64, KWB)), (1, 2, 0)), (64, 2 * KWB))
        wi2 = tl.reshape(tl.permute(tl.reshape(wi.to(tl.float16), (2, 64, KWB)), (1, 2, 0)), (64, 2 * KWB))
        o_r = tl.dot(ct, wr2)
        o_r = tl.dot(sit, wi2, o_r)                                                     # [128 kh, (kw, src)]
        o_i = tl.dot(ct, wi2)
        o_i = tl.dot(nsit, wr2, o_i)
        x_r, g_r = tl.split(tl.reshape(o_r, (128, KWB, 2)))
        x_i, g_i = tl.split(tl.reshape(o_i, (128, KWB, 2)))
        inv = tl.where(any_act, tl.exp2(e_tx + e_tg), 0.0)
        acc_r += (g_r * x_r + g_i * x_i) * inv
        acc_i += (g_i * x_r - g_r * x_i) * inv
    obase = (sp * CK + grp).to(tl.int64) * 32768
    ooff = r128[:, None] * 128 + (jb * KWB + rkw)[None, :]
    tl.store(acc_ptr + obase + ooff, acc_r)
    tl.store(acc_ptr + obase + 16384 + ooff, acc_i)


# =============================================================================
# 4. Launchers
# =============================================================================

LAST_COMPILED: dict[str, Any] = {}


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """16-byte aligned contiguous view of t (a fresh copy only for a misaligned / non-contiguous view), so only the
    ptxas-verified aligned kernel specialisations are ever launched (#2948 P3).  Runs inside the custom-op bodies,
    which Dynamo treats as opaque, so `eligible()` stays metadata-only and fullgraph-traceable (#2967 P2)."""
    if t.numel() == 0:
        return t
    t = t.contiguous()
    return t if t.data_ptr() % 16 == 0 else t.clone(memory_format=torch.contiguous_format)


def _check(x: torch.Tensor, ck: int) -> tuple[int, int, int, int]:
    B, T, C, H, W = x.shape
    if (H, W) != (HW, HW) or not x.is_contiguous() or C % ck != 0 or (C // ck) % 2 != 0:
        raise ValueError(f"g24 tc-fft: unsupported shape {tuple(x.shape)} / C_k={ck}")
    return B, T, C, C // ck


def conv_launch(inp: torch.Tensor, kfh: torch.Tensor, sg: torch.Tensor, shortcut: torch.Tensor, *, conj: bool,
                aux: torch.Tensor | None = None, cfg: dict[str, int] | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
    cfg = {**FWD_CFG, **(cfg or {})}
    inp = _aligned(inp)
    aux = _aligned(aux) if aux is not None else None
    B, T, C, gs = _check(inp, int(kfh.shape[0]))
    m = dft_mats(inp.device)
    out = torch.empty_like(inp)
    has_sc = shortcut.numel() > 0
    if has_sc:
        shortcut = _aligned(shortcut.reshape(-1))
    dsc = torch.empty((B * T, C), device=inp.device, dtype=torch.float32) if aux is not None else None
    LAST_COMPILED["conv"] = _g24_conv_kernel[(B * T * C // 2,)](
        inp, out, aux if aux is not None else inp, dsc if dsc is not None else sg, kfh, sg, shortcut if has_sc else sg,
        m["b1t"], m["s2"], m["t2"], m["c1t"], m["c2t"], C, gs,
        HAS_SC=has_sc, CONJ=bool(conj), DSC=aux is not None, KB=cfg["KB"], num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"])
    return out, dsc


def dk_launch(x: torch.Tensor, dy: torch.Tensor, ck: int, cfg: dict[str, int] | None = None) -> torch.Tensor:
    """-> complex64 [C_k, 128, 128] = sum G * conj(X) over (b, t, channels of the group) (unitary spectra)."""
    cfg = {**DK_CFG, **(cfg or {})}
    x, dy = _aligned(x), _aligned(dy)
    B, T, C, gs = _check(x, ck)
    bt = B * T
    nsplit = max(1, min(int(cfg["NSPLIT"]), bt))
    bts = -(-bt // nsplit)
    m = dft_mats(x.device)
    acc = torch.empty((nsplit, ck, 2, N_FFT, N_FFT), device=x.device, dtype=torch.float32)
    LAST_COMPILED["dk"] = _g24_dk_kernel[(N_FFT // cfg["KWB"], ck, nsplit)](
        x, dy, acc, m["b1"], m["ct"], m["sit"], C, gs, ck, bt, bts, KWB=cfg["KWB"], num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"])
    a = acc.sum(0)
    return torch.complex(a[:, 0], a[:, 1])


def tc_fftconv2d_fwd(x: torch.Tensor, kern_hw: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int,
                     cfg: dict[str, int] | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kfh, sg = build_kf_hat(kern_hw, crop_h, crop_w)
    y, _ = conv_launch(x.contiguous(), kfh, sg, shortcut, conj=False, cfg=cfg)
    return y, kfh, sg


def tc_fftconv2d_bwd(x: torch.Tensor, dy: torch.Tensor, kfh: torch.Tensor, sg: torch.Tensor, shortcut: torch.Tensor,
                     kh: int, kw: int, crop_h: int, crop_w: int, k_dtype: torch.dtype,
                     cfg: dict[str, int] | None = None, dk_cfg: dict[str, int] | None = None
                     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dy, x = dy.contiguous(), x.contiguous()
    dx, dsc_part = conv_launch(dy, kfh, sg, shortcut, conj=True, aux=x, cfg=cfg)
    ck = int(kfh.shape[0])
    dkf = dk_launch(x, dy, ck, dk_cfg)
    dk_circ = torch.fft.ifft2(dkf * float(N_FFT * N_FFT)).real
    uh, uw = _circ_index(kh, kw, crop_h, crop_w, x.device)
    dk = dk_circ[:, uh[:, None], uw[None, :]].unsqueeze(0).to(k_dtype).contiguous()
    if shortcut.numel() > 0:
        dsc = dsc_part.sum(0).to(shortcut.dtype).reshape(shortcut.shape)
    else:
        dsc = torch.empty_like(shortcut)
    return dx, dk, dsc


# =============================================================================
# 5. Custom ops (compile-safe, exact fakes, autocast-aware)
# =============================================================================

_DT_CODE = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
_CODE_DT = {v: k for k, v in _DT_CODE.items()}


@torch.library.custom_op("g24::hyena64_tc_fwd", mutates_args=())
def _fwd_op(x: torch.Tensor, kern_hw: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return tc_fftconv2d_fwd(x, kern_hw, shortcut, crop_h, crop_w)


@_fwd_op.register_fake
def _fwd_fake(x, kern_hw, shortcut, crop_h, crop_w):
    ck = kern_hw.shape[1]
    return (torch.empty_like(x, memory_format=torch.contiguous_format), x.new_empty((ck, 2, N_FFT, N_FFT), dtype=torch.float16),
            x.new_empty((ck,), dtype=torch.float32))


@torch.library.custom_op("g24::hyena64_tc_bwd", mutates_args=())
def _bwd_op(x: torch.Tensor, dy: torch.Tensor, kfh: torch.Tensor, sg: torch.Tensor, shortcut: torch.Tensor, kh: int,
            kw: int, crop_h: int, crop_w: int, k_dtype_code: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return tc_fftconv2d_bwd(x, dy, kfh, sg, shortcut, kh, kw, crop_h, crop_w, _CODE_DT[int(k_dtype_code)])


@_bwd_op.register_fake
def _bwd_fake(x, dy, kfh, sg, shortcut, kh, kw, crop_h, crop_w, k_dtype_code):
    return (torch.empty_like(x, memory_format=torch.contiguous_format),
            x.new_empty((1, kfh.shape[0], kh, kw), dtype=_CODE_DT[int(k_dtype_code)]), torch.empty_like(shortcut))


def _setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x, kern_hw, shortcut, crop_h, crop_w = inputs
    _y, kfh, sg = output
    ctx.save_for_backward(x, kfh, sg, shortcut)
    ctx.meta = (int(kern_hw.shape[2]), int(kern_hw.shape[3]), int(crop_h), int(crop_w), _DT_CODE[kern_hw.dtype])


def _bwd_dispatch(ctx: Any, dy: torch.Tensor | None, _dkfh: Any, _dsg: Any):
    if dy is None:
        return (None,) * 5
    x, kfh, sg, shortcut = ctx.saved_tensors
    kh, kw, crop_h, crop_w, code = ctx.meta
    dx, dk, dsc = _bwd_op(x, dy.to(x.dtype), kfh, sg, shortcut, kh, kw, crop_h, crop_w, code)
    return (dx if ctx.needs_input_grad[0] else None, dk if ctx.needs_input_grad[1] else None,
            dsc if ctx.needs_input_grad[2] else None, None, None)


_fwd_op.register_autograd(_bwd_dispatch, setup_context=_setup_ctx)

_AC_LIB = torch.library.Library("g24", "IMPL")


def _fwd_ac(x, kern_hw, shortcut, crop_h, crop_w):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        xx = x.to(dt) if x.dtype not in (torch.bfloat16, torch.float16) else x
        return _fwd_op(xx, kern_hw, shortcut, crop_h, crop_w)


def _bwd_ac(x, dy, kfh, sg, shortcut, kh, kw, crop_h, crop_w, k_dtype_code):
    with torch.amp.autocast("cuda", enabled=False):
        return _bwd_op(x, dy, kfh, sg, shortcut, kh, kw, crop_h, crop_w, k_dtype_code)


_AC_LIB.impl("hyena64_tc_fwd", _fwd_ac, "AutocastCUDA")
_AC_LIB.impl("hyena64_tc_bwd", _bwd_ac, "AutocastCUDA")


def g24_hyena64_conv(z: torch.Tensor, kern_hw: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int) -> torch.Tensor:
    """Autograd-enabled TC-DFT 2D conv on z [B, T, C, 64, 64] (BF16/FP16)."""
    return _fwd_op(z, kern_hw, shortcut, int(crop_h), int(crop_w))[0]


# =============================================================================
# 6. Drop-in for `hyena_nd.nvsubq_fused_fftconv2d_btchw` (refcounted, reversible, buried-safe)
# =============================================================================

_STATE: dict[str, Any] = {"refs": 0, "orig": None, "buried": False}
_LOCK = threading.Lock()
G24_STATS = {"tc": 0, "fallback": 0}


def eligible(z: torch.Tensor, kern_hw: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int, fft_size: int) -> bool:
    if not (z.is_cuda and z.dim() == 5 and z.dtype in (torch.bfloat16, torch.float16) and z.is_contiguous()):
        return False
    B, T, C, H, W = z.shape
    if B <= 0 or T <= 0 or C <= 0 or (H, W) != (HW, HW) or int(fft_size) != N_FFT or kern_hw.dim() != 4 or int(kern_hw.shape[0]) != 1:
        return False
    if kern_hw.device != z.device:
        return False
    ck, kh, kw = int(kern_hw.shape[1]), int(kern_hw.shape[2]), int(kern_hw.shape[3])
    if ck <= 0 or C % ck != 0 or (C // ck) % 2 != 0 or kern_hw.dtype not in _DT_CODE:
        return False
    if not (0 <= int(crop_h) < kh <= N_FFT and 0 <= int(crop_w) < kw <= N_FFT):
        return False
    # alias-free circular embedding (same bounds as the owned nvsubq kernel)
    if HW + int(crop_h) > N_FFT or HW + kh - 1 - int(crop_h) > N_FFT or HW + int(crop_w) > N_FFT or HW + kw - 1 - int(crop_w) > N_FFT:
        return False
    if shortcut.numel() not in (0, C):
        return False
    if shortcut.numel() > 0 and (shortcut.device != z.device or shortcut.dtype not in _DT_CODE or not shortcut.is_contiguous()):
        return False
    return _device_ok(z.device)


_DEV_OK: dict[Any, bool] = {}


def _device_ok(dev: torch.device) -> bool:
    key = (dev.type, dev.index)
    if key not in _DEV_OK:
        cap = torch.cuda.get_device_capability(dev)
        smem = int(getattr(torch.cuda.get_device_properties(dev), "shared_memory_per_block_optin", 0))
        _DEV_OK[key] = cap[0] == 10 and smem >= MIN_OPTIN_SMEM
    return _DEV_OK[key]


def _upstream_conv():
    from second_opt.vos.sm103_speedups.hyena_nvsubq_sm103 import nvsubq_fused_fftconv2d_btchw

    return nvsubq_fused_fftconv2d_btchw


def g24_tc_fftconv2d_btchw(z: torch.Tensor, kern_hw: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int,
                           fft_size: int) -> torch.Tensor:
    """Drop-in for `nvsubq_fused_fftconv2d_btchw` (same signature / semantics; ineligible calls fall through)."""
    passthrough = _STATE["buried"] and _STATE["refs"] == 0
    if (not passthrough) and eligible(z, kern_hw, shortcut, int(crop_h), int(crop_w), int(fft_size)):
        if not torch.compiler.is_compiling():          # eager-only telemetry (no guard / recompile under compile)
            G24_STATS["tc"] += 1
        return g24_hyena64_conv(z, kern_hw, shortcut, int(crop_h), int(crop_w))
    if not torch.compiler.is_compiling():
        G24_STATS["fallback"] += 1
    orig = _STATE["orig"] or _upstream_conv()
    return orig(z, kern_hw, shortcut, crop_h, crop_w, fft_size)


def patch_g24_hyena64_tc_fft(model: Any = None) -> dict[str, Any]:
    """Swap `second_opt.vos.hyena_nd.nvsubq_fused_fftconv2d_btchw` (the HyenaND / G1 call site) process-wide."""
    from second_opt.vos import hyena_nd as hnd

    with _LOCK:
        if _STATE["refs"] == 0:
            cur = hnd.nvsubq_fused_fftconv2d_btchw
            if cur is not g24_tc_fftconv2d_btchw and _STATE["orig"] is None:
                _STATE["orig"] = cur
                hnd.nvsubq_fused_fftconv2d_btchw = g24_tc_fftconv2d_btchw
            elif cur is not g24_tc_fftconv2d_btchw:
                pass                                   # buried inside a later wrapper's chain: re-activate in place
            elif _STATE["orig"] is None:
                _STATE["orig"] = _upstream_conv()
            _STATE["buried"] = False
        _STATE["refs"] += 1
        return {"refs": _STATE["refs"], "orig": getattr(_STATE["orig"], "__name__", str(_STATE["orig"]))}


def unpatch_g24_hyena64_tc_fft(model: Any = None) -> int:
    from second_opt.vos import hyena_nd as hnd

    with _LOCK:
        if _STATE["refs"] == 0:
            return 0
        _STATE["refs"] -= 1
        if _STATE["refs"] == 0:
            if hnd.nvsubq_fused_fftconv2d_btchw is g24_tc_fftconv2d_btchw:
                hnd.nvsubq_fused_fftconv2d_btchw = _STATE["orig"] or _upstream_conv()
                _STATE["orig"] = None
            else:
                _STATE["buried"] = True
        return _STATE["refs"]


# =============================================================================
# 7. FP32 reference (owned nvsubq torch.fft reference math, fft_size = 128)
# =============================================================================


def ref_conv(x: torch.Tensor, kern_hw: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int) -> torch.Tensor:
    """Differentiable FP32 torch.fft reference: y = irfft2(rfft2(x) * rfft2(k_circ))[:64, :64] + sc * x."""
    B, T, C, H, W = x.shape
    ck, kh, kw = kern_hw.shape[1], kern_hw.shape[2], kern_hw.shape[3]
    uh, uw = _circ_index(kh, kw, crop_h, crop_w, x.device)
    k_circ = x.new_zeros((ck, N_FFT, N_FFT), dtype=torch.float32).index_put(
        (torch.arange(ck, device=x.device)[:, None, None], uh[None, :, None], uw[None, None, :]), kern_hw[0].float())
    kf = torch.fft.rfft2(k_circ).repeat_interleave(C // ck, dim=0)
    y = torch.fft.irfft2(torch.fft.rfft2(x.float(), s=(N_FFT, N_FFT)) * kf, s=(N_FFT, N_FFT))[..., :H, :W]
    if shortcut.numel() > 0:
        y = y + x.float() * shortcut.float().view(1, 1, C, 1, 1)
    return y


__all__ = ["dft_mats", "dft_mats_f64", "build_kf_hat", "conv_launch", "dk_launch", "tc_fftconv2d_fwd",
           "tc_fftconv2d_bwd", "g24_hyena64_conv", "g24_tc_fftconv2d_btchw", "eligible", "patch_g24_hyena64_tc_fft",
           "unpatch_g24_hyena64_tc_fft", "ref_conv", "files_sha256", "FWD_CFG", "DK_CFG", "G24_STATS"]
