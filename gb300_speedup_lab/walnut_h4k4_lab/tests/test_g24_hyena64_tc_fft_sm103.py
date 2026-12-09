#!/usr/bin/env python3
"""Tests + GB300 gates for Task G24-A1 (64x64 Hyena 2D long-conv on sm_103a Tensor Cores).

CPU (pytest -p no:cacheprovider <this file>): float64 emulation of the exact kernel math vs torch.fft, DFT-matrix
identities, eligibility, refcounted / buried-safe patcher, register_fake shapes.
GPU modes (run under `flock -E 98 -w 3600 /tmp/gb300_gpu1.lock`):
  parity   op-level y / dx / dk / dsc vs the FP32 torch.fft reference (and the nvsubq kernel) over shapes, groupings,
           magnitudes (tiny dy ~1e-7, large x ~1e3, all-zero planes), + torch.autograd.gradcheck-style FP64 check
  micro    op-level fwd / bwd ms vs nvsubq on the real 1024^2 shape [2, 16, 2048, 64, 64]
  mixer    real 400M H4-K4 Hyena mixers at 1024:16 (captured inputs): fwd / bwd ms + y / dx / dW vs nvsubq
  ab       interleaved in-process A/B on the real 400M H4-K4 step (G23-B FP8-SDPA@1024 on in both arms):
           A0 = nvsubq, A1 = + G24 TC-DFT (process-wide patch toggled per arm)
  gate     regional fullgraph compile + DDP(static_graph=True) (ga=1) with G24 on: graph breaks, finite loss
  spills   ptxas 0/0/0 B (-O3 and -O3 -lineinfo --regAllocOptLevel=2), divergent barriers, atomics, SMEM per kernel
  traj     same-seed loss trajectory of a fresh trainer with G24 off / on (--g24 0|1)
  gradcos  same weights / batch: per-group parameter-gradient cosine G24 vs nvsubq (+ rerun floor)
  mixer_profile  G25-A pilot 2: kernel/category profile of one real Hyena mixer fwd+bwd (G24 on), x calls/step
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g24_hyena64_tc_fft_sm103 as M  # noqa: E402


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    rec = {**rec, "files_sha256": M.files_sha256(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": os.uname().nodename,
           "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))
    os.replace(tmp, p)


def _rel(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    a, b = a.detach().double().flatten(), b.detach().double().flatten()
    nb = b.norm()
    return {"rel_l2": float((a - b).norm() / nb.clamp_min(1e-300)), "cos": float(torch.dot(a, b) / (a.norm() * nb).clamp_min(1e-300)),
            "max_abs": float((a - b).abs().max()) if a.numel() else 0.0}


# =============================================================================
# CPU tests
# =============================================================================


def emulate_conv_f64(x: torch.Tensor, kern_hw: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int,
                     conj: bool = False) -> torch.Tensor:
    """float64 emulation of `_g24_conv_kernel` (pair packing, "cat" matrices, kh blocks, Kf normalisation)."""
    m = M.dft_mats_f64()
    B, T, C, H, W = x.shape
    ck = kern_hw.shape[1]
    gs = C // ck
    uh, uw = M._circ_index(kern_hw.shape[2], kern_hw.shape[3], crop_h, crop_w, x.device)
    k_circ = torch.zeros((ck, 128, 128), dtype=torch.float64)
    k_circ[:, uh[:, None], uw[None, :]] = kern_hw[0].double()
    kf = torch.fft.fft2(k_circ)
    kf = kf.conj() if conj else kf
    out = torch.empty_like(x, dtype=torch.float64)
    xd = x.double()
    for bt in range(B * T):
        b, t = divmod(bt, T)
        for c0 in range(0, C, 2):
            xa, xb = xd[b, t, c0], xd[b, t, c0 + 1]
            R = torch.cat([torch.cat([xa.t(), xb.t()], 1), torch.cat([xb.t(), -xa.t()], 1)], 0)   # [(ab,w),(ri,h)]
            wcat = m["b1t"] @ R                                                                  # [kw, (ri, h)]
            o = (wcat @ m["s2"]).reshape(128, 128, 2)                                            # [kw, kh, ri]
            kk = kf[c0 // gs].t()                                                                # [kw, kh]
            p = torch.view_as_real(torch.view_as_complex(o.contiguous()) * kk)                   # [kw, kh, 2]
            q = (p.reshape(128, 256) @ m["t2"]).reshape(128, 64, 2)                              # [kw, h, ri]
            ypt = m["c1t"] @ q[..., 0] + m["c2t"] @ q[..., 1]                                    # [(ab, w), h]
            out[b, t, c0], out[b, t, c0 + 1] = ypt[:64].t(), ypt[64:].t()
    if shortcut.numel() > 0:
        out = out + xd * shortcut.double().view(1, 1, C, 1, 1)
    return out


def emulate_dk_f64(x: torch.Tensor, dy: torch.Tensor, ck: int) -> torch.Tensor:
    """float64 emulation of `_g24_dk_kernel` (quadrant stage 1/2 + Sum G conj X) -> complex [C_k, kh, kw]."""
    m = M.dft_mats_f64()
    B, T, C, H, W = x.shape
    gs = C // ck
    c, si = m["b1"][:64], m["b1"][64:]
    ct, sit = m["ct"], m["sit"]
    acc = torch.zeros((ck, 128, 128), dtype=torch.complex128)

    def spec(a, b):
        wr, wi = a @ c + b @ si, b @ c - a @ si
        return torch.complex(ct @ wr + sit @ wi, ct @ wi - sit @ wr)

    for bt in range(B * T):
        b_, t = divmod(bt, T)
        for c0 in range(0, C, 2):
            X = spec(x[b_, t, c0].double(), x[b_, t, c0 + 1].double())
            G = spec(dy[b_, t, c0].double(), dy[b_, t, c0 + 1].double())
            acc[c0 // gs] += G * X.conj()
    return acc


def _q16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.float16).to(torch.float32)


def _p2(am: torch.Tensor) -> torch.Tensor:
    return torch.ceil(torch.log2(torch.clamp(am, min=1e-38)))


def emulate_conv_fp16(xa: torch.Tensor, xb: torch.Tensor, kf_hat: torch.Tensor, sg: float, *, per_channel: bool = True
                      ) -> tuple[torch.Tensor, torch.Tensor]:
    """FP16-operand / FP32-accumulate emulation of `_g24_conv_kernel` for one pair ([64,64] each, FP32 inputs);
    kf_hat [128 kh, 128 kw] complex (normalised).  per_channel=False reproduces the pre-#2934 shared pair scale."""
    m = {k: _q16(v.float()) for k, v in M.dft_mats_f64().items()}
    am_a, am_b = xa.abs().max(), xb.abs().max()
    if per_channel:
        sa = torch.where(am_a > 0, torch.exp2(-_p2(am_a)), torch.zeros(()))
        sb = torch.where(am_b > 0, torch.exp2(-_p2(am_b)), torch.zeros(()))
    else:
        sa = sb = torch.exp2(-_p2(torch.maximum(am_a, am_b)))
    R = torch.cat([torch.cat([xa.t() * sa, xb.t() * sb], 1), torch.cat([xb.t() * sb, -xa.t() * sa], 1)], 0)
    wcat = _q16(m["b1t"] @ _q16(R))
    o = (wcat @ m["s2"]).reshape(128, 128, 2)
    kk = torch.complex(_q16(kf_hat.real.float()), _q16(kf_hat.imag.float())).t()
    p = torch.view_as_real(torch.view_as_complex(o.contiguous()) * kk)
    q = (_q16(p.reshape(128, 256)) @ m["t2"]).reshape(128, 64, 2)
    ypt = m["c1t"] @ _q16(q[..., 0]) + m["c2t"] @ _q16(q[..., 1])
    ya = ypt[:64].t() * sg / sa if float(sa) > 0 else torch.zeros_like(xa)
    yb = ypt[64:].t() * sg / sb if float(sb) > 0 else torch.zeros_like(xb)
    return ya, yb


def emulate_dk_pair_fp16(xa, xb, ga, gb, *, balanced: bool = True) -> torch.Tensor:
    """FP16 emulation of one `_g24_dk_kernel` iteration (full kw): returns the pair's G conj(X) contribution.
    balanced=False reproduces the pre-#2934 shared per-source scale."""
    m = {k: _q16(v.float()) for k, v in M.dft_mats_f64().items()}
    c, si, ct, sit = m["b1"][:64], m["b1"][64:], m["ct"], m["sit"]
    if balanced:
        am = [t.abs().max() for t in (xa, ga, xb, gb)]
        act_a, act_b = bool(am[0] > 0 and am[1] > 0), bool(am[2] > 0 and am[3] > 0)
        e = [_p2(v) for v in am]
        d_a, d_b = torch.floor((e[0] - e[1]) / 2), torch.floor((e[2] - e[3]) / 2)
        tx = [e[0] - d_a if act_a else torch.tensor(-1e30), e[2] - d_b if act_b else torch.tensor(-1e30)]
        tg = [e[1] + d_a if act_a else torch.tensor(-1e30), e[3] + d_b if act_b else torch.tensor(-1e30)]
        etx, etg = (torch.maximum(*tx), torch.maximum(*tg)) if (act_a or act_b) else (torch.zeros(()), torch.zeros(()))
        s = [torch.exp2(-(d_a + etx)) if act_a else 0.0, torch.exp2(d_a - etg) if act_a else 0.0,
             torch.exp2(-(d_b + etx)) if act_b else 0.0, torch.exp2(d_b - etg) if act_b else 0.0]
        inv = torch.exp2(etx + etg) if (act_a or act_b) else torch.zeros(())
    else:
        ex, eg = _p2(torch.maximum(xa.abs().max(), xb.abs().max())), _p2(torch.maximum(ga.abs().max(), gb.abs().max()))
        s = [torch.exp2(-ex), torch.exp2(-eg), torch.exp2(-ex), torch.exp2(-eg)]
        inv = torch.exp2(ex + eg)

    def spec(a, b):
        a16, b16 = _q16(a), _q16(b)
        wr, wi = _q16(a16 @ c + b16 @ si), _q16(b16 @ c - a16 @ si)
        return torch.complex(ct @ wr + sit @ wi, ct @ wi - sit @ wr)

    X = spec(xa * s[0], xb * s[2])
    G = spec(ga * s[1], gb * s[3])
    return G * X.conj() * inv


def _pair_dk_ref(xa, xb, ga, gb) -> torch.Tensor:
    # S = G_a conj X_a + G_b conj X_b  (real-signal spectra) -- computed with torch.fft for clarity
    def F(a):
        z = torch.zeros(128, 128, dtype=torch.float64)
        z[:64, :64] = a.double()
        return torch.fft.fft2(z) / 128.0
    return F(ga) * F(xa).conj() + F(gb) * F(xb).conj()


def test_fp16_per_channel_scale_skew() -> None:
    g = torch.Generator().manual_seed(7)
    k = torch.randn(1, 1, 127, 127, generator=g) * 0.05
    kfh, sg = M.build_kf_hat(k, 63, 63)
    kf = torch.complex(kfh[0, 0].float(), kfh[0, 1].float())
    for skew in (1.0, 1e2, 1e4, 1e6):
        xa = torch.randn(64, 64, generator=g) * skew
        xb = torch.randn(64, 64, generator=g)
        ref = M.ref_conv(torch.stack([xa, xb])[None, None], k, torch.zeros(0), 63, 63)[0, 0]
        ya, yb = emulate_conv_fp16(xa, xb, kf, float(sg[0]))
        assert _rel(yb, ref[1])["rel_l2"] < 5e-3 and _rel(ya, ref[0])["rel_l2"] < 5e-3, (skew, _rel(yb, ref[1]))
        if skew >= 1e4:                                        # the old shared pair scale must fail this test
            _, yb_old = emulate_conv_fp16(xa, xb, kf, float(sg[0]), per_channel=False)
            assert _rel(yb_old, ref[1])["rel_l2"] > 5e-2
    ya, yb = emulate_conv_fp16(torch.randn(64, 64, generator=g) * 1e3, torch.zeros(64, 64), kf, float(sg[0]))
    assert float(yb.abs().max()) == 0.0                        # all-zero partner plane -> exact zero


def test_fp16_dk_balanced_scale_skew_and_dead_channel() -> None:
    g = torch.Generator().manual_seed(8)
    r = lambda s: torch.randn(64, 64, generator=g) * s            # noqa: E731
    cases = {"plain": (r(1), r(1), r(1), r(1)), "anti_skew_1e4": (r(1e4), r(1), r(1e-4), r(1)),
             "anti_skew_1e6_opp": (r(1), r(1e6), r(1), r(1e-6)), "dead_dy_a": (r(1e6), r(1), torch.zeros(64, 64), r(1)),
             "skew_x_1e3": (r(1e3), r(1), r(1), r(1))}
    for name, (xa, xb, ga, gb) in cases.items():
        ref = _pair_dk_ref(xa, xb, ga, gb)
        # compare Re(IFFT(.)) -- the only part dK uses (the pair cross terms live in the imaginary part)
        want = torch.fft.ifft2(ref).real
        got = torch.fft.ifft2(emulate_dk_pair_fp16(xa, xb, ga, gb).to(torch.complex128)).real
        assert _rel(got, want)["rel_l2"] < 5e-3, (name, _rel(got, want))
    xa, xb, ga, gb = cases["dead_dy_a"]
    old = torch.fft.ifft2(emulate_dk_pair_fp16(xa, xb, ga, gb, balanced=False).to(torch.complex128)).real
    assert _rel(old, torch.fft.ifft2(_pair_dk_ref(xa, xb, ga, gb)).real)["rel_l2"] > 5e-2   # discriminates


def _small_case(C=8, ck=2, kh=127, crop=63, BT=(1, 2), seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(*BT, C, 64, 64, generator=g)
    k = torch.randn(1, ck, kh, kh, generator=g) * 0.05
    sc = torch.randn(C, generator=g)
    return x, k, sc


def test_emulated_conv_matches_fft_reference() -> None:
    for (C, ck, kh, crop, conj) in ((4, 2, 127, 63, False), (8, 2, 127, 63, True), (4, 1, 127, 63, False), (6, 3, 65, 32, False)):
        if (C // ck) % 2:
            continue
        x, k, sc = _small_case(C, ck, kh, crop)
        y = emulate_conv_f64(x, k, sc, crop, crop, conj=conj)
        kk = k.flip(-1, -2) if conj else k
        cc = (kh - 1 - crop) if conj else crop
        yr = M.ref_conv(x.double().float(), kk, sc, cc, cc).double()
        assert _rel(y, yr)["rel_l2"] < 2e-6, (C, ck, kh, crop, conj, _rel(y, yr))


def test_emulated_dk_matches_autograd_reference() -> None:
    x, k, sc = _small_case(4, 2, 127, 63, BT=(1, 2), seed=3)
    dy = torch.randn(x.shape, generator=torch.Generator().manual_seed(4))
    kr = k.clone().requires_grad_(True)
    M.ref_conv(x, kr, sc, 63, 63).backward(dy)
    acc = emulate_dk_f64(x, dy, 2)
    dk_circ = torch.fft.ifft2(acc * 16384.0).real
    uh, uw = M._circ_index(127, 127, 63, 63, x.device)
    dk = dk_circ[:, uh[:, None], uw[None, :]].unsqueeze(0)
    assert _rel(dk, kr.grad)["rel_l2"] < 1e-5, _rel(dk, kr.grad)


def test_dft_matrices_unitary_blocks() -> None:
    m = M.dft_mats_f64()
    c, si = m["b1"][:64], m["b1"][64:]
    F = torch.complex(c, -si)                       # [64 w, 128 k] = exp(-i th) / sqrt(128)
    full = torch.fft.fft(torch.eye(128, dtype=torch.complex128), dim=0)[:, :64].t() / math.sqrt(128)   # [64, 128]
    assert torch.allclose(F, full, atol=1e-12)
    G = torch.complex(c, si)                        # inverse (+i)
    assert torch.allclose(F @ G.t(), torch.eye(64, dtype=torch.complex128), atol=1e-12)        # F F^H = I (rows orthonormal)
    assert m["s2"].shape == (128, 256) and m["t2"].shape == (256, 128) and m["c1t"].shape == (128, 128)


def test_eligibility_rules() -> None:
    class _Fake:
        def __init__(self, shape, dtype=torch.bfloat16, cuda=True, contig=True):
            self.shape, self.dtype, self.is_cuda = shape, dtype, cuda
            self.device = torch.device("cpu")          # matches the CPU kernel / shortcut tensors below
            self._c = contig
            self._ptr = 0

        def data_ptr(self):
            return self._ptr

        def dim(self):
            return len(self.shape)

        def is_contiguous(self):
            return self._c

    k = torch.zeros(1, 256, 127, 127)
    sc = torch.zeros(2048)
    orig = M._device_ok
    M._device_ok = lambda dev: True
    try:
        ok = _Fake((2, 16, 2048, 64, 64))
        assert M.eligible(ok, k, sc, 63, 63, 128)
        assert not M.eligible(_Fake((2, 16, 2048, 40, 40)), k, sc, 39, 39, 128)        # 640^2 keeps Wave-10 / nvsubq
        assert not M.eligible(_Fake((2, 16, 2048, 32, 32)), k, sc, 31, 31, 64)
        assert not M.eligible(ok, k, sc, 63, 63, 64)
        assert not M.eligible(_Fake((2, 16, 2048, 64, 64), dtype=torch.float32), k, sc, 63, 63, 128)
        assert not M.eligible(_Fake((2, 16, 2048, 64, 64), cuda=False), k, sc, 63, 63, 128)
        assert not M.eligible(_Fake((2, 16, 2048, 64, 64), contig=False), k, sc, 63, 63, 128)
        assert not M.eligible(_Fake((2, 16, 256, 64, 64)), k, torch.zeros(256), 63, 63, 128)      # gs = 1 (no pair)
        assert not M.eligible(ok, torch.zeros(4, 256, 127, 127), sc, 63, 63, 128)                  # FiLM per-sample
        assert M.eligible(ok, k, sc, 64, 63, 128) and not M.eligible(ok, k, sc, 65, 63, 128)          # aliasing bound
        assert M.eligible(ok, k, torch.zeros(0), 63, 63, 128)
        mis = _Fake((2, 16, 2048, 64, 64))
        mis._ptr = 2                                     # metadata-only gate: alignment is fixed inside the op
        assert M.eligible(mis, k, sc, 63, 63, 128) and M.eligible(ok, k, torch.zeros(2049)[1:], 63, 63, 128)
        M._device_ok = lambda dev: False
        assert not M.eligible(ok, k, sc, 63, 63, 128)
    finally:
        M._device_ok = orig


def test_patcher_refcount_and_buried() -> None:
    from second_opt.vos import hyena_nd as hnd

    base = hnd.nvsubq_fused_fftconv2d_btchw
    assert M.patch_g24_hyena64_tc_fft()["refs"] == 1
    assert hnd.nvsubq_fused_fftconv2d_btchw is M.g24_tc_fftconv2d_btchw and M._STATE["orig"] is base
    assert M.patch_g24_hyena64_tc_fft()["refs"] == 2
    assert M.unpatch_g24_hyena64_tc_fft() == 1 and hnd.nvsubq_fused_fftconv2d_btchw is M.g24_tc_fftconv2d_btchw
    assert M.unpatch_g24_hyena64_tc_fft() == 0 and hnd.nvsubq_fused_fftconv2d_btchw is base
    assert M.unpatch_g24_hyena64_tc_fft() == 0
    # buried: another wrapper installed on top of ours, then we unpatch -> ours becomes a pass-through
    M.patch_g24_hyena64_tc_fft()
    calls = []

    def outer(*a):
        calls.append(1)
        return M.g24_tc_fftconv2d_btchw(*a)

    hnd.nvsubq_fused_fftconv2d_btchw = outer
    try:
        assert M.unpatch_g24_hyena64_tc_fft() == 0 and M._STATE["buried"] and hnd.nvsubq_fused_fftconv2d_btchw is outer
        seen = []
        M._STATE["orig"] = lambda *a: seen.append(a) or "orig"
        assert M.g24_tc_fftconv2d_btchw(torch.zeros(1, 1, 2, 64, 64), torch.zeros(1, 1, 127, 127), torch.zeros(2), 63, 63, 128) == "orig"
        assert seen, "buried drop-in must pass through"
        M.patch_g24_hyena64_tc_fft()                       # re-activate in place (no re-wrap)
        assert not M._STATE["buried"] and hnd.nvsubq_fused_fftconv2d_btchw is outer
        M.unpatch_g24_hyena64_tc_fft()
    finally:
        hnd.nvsubq_fused_fftconv2d_btchw = base
        M._STATE.update(refs=0, orig=None, buried=False)


def test_eligible_metadata_only_and_aligned_helper() -> None:
    import inspect

    assert "data_ptr" not in inspect.getsource(M.eligible)           # Dynamo-traceable (#2967 P2)
    base = torch.arange(200, dtype=torch.float32)
    v = base[1:129]                                                 # 4-byte offset view
    assert v.data_ptr() % 16 != 0
    a = M._aligned(v)
    assert a.data_ptr() % 16 == 0 and torch.equal(a, v)
    t = torch.arange(64, dtype=torch.float32)
    assert M._aligned(t) is t                                       # aligned contiguous: no copy
    nc = torch.arange(128.).reshape(8, 16).t()
    assert M._aligned(nc).is_contiguous() and torch.equal(M._aligned(nc), nc)
    assert M._aligned(torch.empty(0)).numel() == 0


def test_dropin_fullgraph_trace_cpu_fallthrough() -> None:
    """`g24_tc_fftconv2d_btchw` (eligibility + fall-through) traces under fullgraph with no graph break."""
    from torch._dynamo.utils import counters

    seen = []

    def fake_orig(z, k, s, ch, cw, fs):
        seen.append(1)
        return z * 2.0

    old = M._STATE["orig"]
    M._STATE["orig"] = fake_orig
    try:
        torch._dynamo.reset()
        counters.clear()
        f = torch.compile(lambda z, k, s: M.g24_tc_fftconv2d_btchw(z, k, s, 63, 63, 128), backend="eager", fullgraph=True)
        z = torch.randn(1, 1, 2, 64, 64)
        out = f(z, torch.randn(1, 1, 127, 127), torch.randn(2))
        out2 = f(z, torch.randn(1, 1, 127, 127), torch.randn(2))
        assert torch.equal(out, z * 2.0) and torch.equal(out2, z * 2.0)
        assert sum(counters["graph_break"].values()) == 0
    finally:
        M._STATE["orig"] = old
        torch._dynamo.reset()


def test_register_fake_shapes() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty(2, 3, 8, 64, 64, dtype=torch.bfloat16)
        k = torch.empty(1, 4, 127, 127)
        sc = torch.empty(8)
        y, kfh, sg = torch.ops.g24.hyena64_tc_fwd(x, k, sc, 63, 63)
        assert y.shape == x.shape and y.dtype == x.dtype and kfh.shape == (4, 2, 128, 128) and kfh.dtype == torch.float16
        assert sg.shape == (4,) and sg.dtype == torch.float32
        dx, dk, dsc = torch.ops.g24.hyena64_tc_bwd(x, x, kfh, sg, sc, 127, 127, 63, 63, 0)
        assert dx.shape == x.shape and dk.shape == (1, 4, 127, 127) and dk.dtype == torch.float32 and dsc.shape == (8,)


def test_kf_hat_normalisation_cpu() -> None:
    x, k, sc = _small_case(4, 2)
    kfh, sg = M.build_kf_hat(k, 63, 63)
    assert kfh.shape == (2, 2, 128, 128) and float(kfh.float().abs().max()) <= 1.0 + 1e-3
    uh, uw = M._circ_index(127, 127, 63, 63, k.device)
    kc = torch.zeros(2, 128, 128)
    kc[:, uh[:, None], uw[None, :]] = k[0]
    kf = torch.fft.fft2(kc)
    rec = torch.complex(kfh[:, 0].float(), kfh[:, 1].float()) * sg[:, None, None]
    assert _rel(torch.view_as_real(rec), torch.view_as_real(kf))["rel_l2"] < 1e-3


# =============================================================================
# GPU modes
# =============================================================================


def _mk(BT: int, C: int, ck: int, kh: int = 127, xs: float = 1.0, ks: float = 0.05, seed: int = 0, dev: str = "cuda"):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = (torch.randn(1, BT, C, 64, 64, device=dev, generator=g) * xs).to(torch.bfloat16)
    yy, xx = torch.meshgrid(torch.arange(kh, device=dev) - kh // 2, torch.arange(kh, device=dev) - kh // 2, indexing="ij")
    env = torch.exp(-(yy ** 2 + xx ** 2).float() / (2 * 20.0 ** 2))
    k = (torch.randn(1, ck, kh, kh, device=dev, generator=g) * env * ks).float()
    sc = torch.randn(C, device=dev, generator=g) * 0.5
    return x, k, sc


def _plane_worst(o: torch.Tensor, r: torch.Tensor, plane_dims: int) -> float:
    """Worst per-plane rel-L2 over planes (trailing `plane_dims` dims) whose reference is non-zero."""
    o = o.detach().double().reshape(-1, *o.shape[o.dim() - plane_dims:]).flatten(1)
    r = r.detach().double().reshape(-1, *r.shape[r.dim() - plane_dims:]).flatten(1)
    nr = r.norm(dim=1)
    keep = nr > 0
    if not bool(keep.any()):
        return 0.0
    return float(((o - r).norm(dim=1)[keep] / nr[keep]).max())


def parity(a: Any) -> dict[str, Any]:
    from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as NV

    NV.load_owned_fft2d_kernels()

    def skew(x, dy):
        x[:, :, 0::2] *= 1e4
        return x, dy

    def anti(x, dy):
        x[:, :, 0::2] *= 1e3
        dy[:, :, 0::2] *= 1e-3
        dy[:, :, 1::2] *= 1e2
        return x, dy

    def dead(x, dy):
        x[:, :, 0::2] *= 1e4
        dy[:, :, 0::2] = 0
        return x, dy

    cases = [("real_shape_bt2", 2, 2048, 256, 127, 1.0, 1.0, 1.0, None), ("bt3_C512_ck64", 3, 512, 64, 127, 1.0, 1.0, 1.0, None),
             ("gs2_C64_ck32", 2, 64, 32, 127, 1.0, 1.0, 1.0, None), ("gs16_C256_ck16", 2, 256, 16, 127, 1.0, 1.0, 1.0, None),
             ("tiny_dy_1e-7", 2, 512, 64, 127, 1.0, 1e-7, 1.0, None), ("large_x_1e3", 2, 512, 64, 127, 1e3, 1.0, 1.0, None),
             ("small_k_65", 2, 512, 64, 65, 1.0, 1.0, 1.0, None), ("tiny_k_1e-6", 2, 512, 64, 127, 1.0, 1.0, 1e-6, None),
             ("pair_skew_x_1e4", 2, 512, 64, 127, 1.0, 1.0, 1.0, skew),
             ("pair_anti_skew_x1e3_dy1e-3", 2, 512, 64, 127, 1.0, 1.0, 1.0, anti),
             ("dead_dy_even_x1e4", 2, 512, 64, 127, 1.0, 1.0, 1.0, dead)]
    res: dict[str, Any] = {}
    for name, BT, C, ck, kh, xs, gsc, ksc, mod in cases:
        crop = kh // 2
        x, k, sc = _mk(BT, C, ck, kh, xs=xs, ks=0.05 * ksc, seed=len(res))
        x[0, 0, 1].zero_()                                   # an all-zero plane (scale guard)
        dy = (torch.randn(x.shape, device=x.device) * gsc).to(torch.bfloat16)
        if mod is not None:
            x, dy = mod(x.float(), dy.float())
            x, dy = x.to(torch.bfloat16), dy.to(torch.bfloat16)
        out = {}
        for tag, fn in (("tc", lambda xx, kk, ss: M.g24_hyena64_conv(xx, kk, ss, crop, crop)),
                        ("nvsubq", lambda xx, kk, ss: NV.nvsubq_fused_fftconv2d_btchw(xx, kk, ss, crop, crop, 128)),
                        ("ref", lambda xx, kk, ss: M.ref_conv(xx, kk, ss, crop, crop))):
            xx, kk, ss = (t.detach().clone().requires_grad_(True) for t in (x, k, sc))
            y = fn(xx, kk, ss)
            y.backward(dy.to(y.dtype))
            out[tag] = (y.detach(), xx.grad, kk.grad, ss.grad)
        r = {}
        for tag in ("tc", "nvsubq"):
            r[tag] = {nm: _rel(o, rf) for nm, o, rf in zip(("y", "dx", "dk", "dsc"), out[tag], out["ref"])}
            r[tag + "_plane_worst"] = {"y": _plane_worst(out[tag][0], out["ref"][0], 2),
                                       "dx": _plane_worst(out[tag][1], out["ref"][1], 2),
                                       "dk": _plane_worst(out[tag][2], out["ref"][2], 2),
                                       "dsc": _plane_worst(out[tag][3].reshape(-1, 1), out["ref"][3].reshape(-1, 1), 1)}
        r["finite"] = all(bool(torch.isfinite(t).all()) for t in out["tc"])
        r["zero_plane_exact"] = bool(float(out["tc"][0][0, 0, 1].float().abs().max()) == 0.0)   # x plane 0 -> y plane exactly 0
        res[name] = r
        print("[g24] parity", name, json.dumps({t: {k2: round(v["rel_l2"], 6) for k2, v in r[t].items()} for t in ("tc", "nvsubq")}),
              "plane_worst tc", json.dumps({k2: round(v, 5) for k2, v in r["tc_plane_worst"].items()}),
              "nvsubq", json.dumps({k2: round(v, 5) for k2, v in r["nvsubq_plane_worst"].items()}), flush=True)
    x, k, sc = _mk(1, 4, 2, seed=11)
    y_tc = M.g24_hyena64_conv(x, k, sc, 63, 63)
    y_em = emulate_conv_f64(x.cpu(), k.cpu(), sc.cpu(), 63, 63)
    res["tc_vs_f64_emulation_y"] = _rel(y_tc.cpu(), y_em)
    names = [c[0] for c in cases]
    for tag in ("tc", "nvsubq"):
        res[f"worst_rel_l2_{tag}"] = {nm: max(res[c][tag][nm]["rel_l2"] for c in names) for nm in ("y", "dx", "dk", "dsc")}
        res[f"worst_plane_rel_l2_{tag}"] = {nm: max(res[c][tag + "_plane_worst"][nm] for c in names) for nm in ("y", "dx", "dk", "dsc")}
    res["pass_lt_0p005"] = (all(v < 5e-3 for v in res["worst_rel_l2_tc"].values())
                            and all(v < 5e-3 for v in res["worst_plane_rel_l2_tc"].values())
                            and all(res[c]["finite"] and res[c]["zero_plane_exact"] for c in names))
    print("[g24] parity worst tc", res["worst_rel_l2_tc"], "plane", res["worst_plane_rel_l2_tc"], "| nvsubq", res["worst_rel_l2_nvsubq"],
          "plane", res["worst_plane_rel_l2_nvsubq"], "pass", res["pass_lt_0p005"], flush=True)
    return res


def _bench(fn, n: int = 10, warm: int = 3) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n


def micro(a: Any) -> dict[str, Any]:
    from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as NV

    NV.load_owned_fft2d_kernels()
    res: dict[str, Any] = {}
    for BT in (32, 16):
        x, k, sc = _mk(BT, 2048, 256)
        dy = torch.randn(x.shape, device=x.device).to(torch.bfloat16)
        kfh, sg = M.build_kf_hat(k, 63, 63)
        kf_nv = NV._OWNED_FFT2D_EXT.build_kf(k, 63, 63, 128)
        r = {"tc_fwd_total": _bench(lambda: M.tc_fftconv2d_fwd(x, k, sc, 63, 63)),
             "tc_kf_build": _bench(lambda: M.build_kf_hat(k, 63, 63)),
             "tc_fwd_kernel": _bench(lambda: M.conv_launch(x, kfh, sg, sc, conj=False)),
             "tc_dx_kernel": _bench(lambda: M.conv_launch(dy, kfh, sg, sc, conj=True, aux=x)),
             "tc_dk_kernel": _bench(lambda: M.dk_launch(x, dy, 256)),
             "tc_bwd_total": _bench(lambda: M.tc_fftconv2d_bwd(x, dy, kfh, sg, sc, 127, 127, 63, 63, torch.float32)),
             "nv_fwd_total": _bench(lambda: NV._hyena_owned_fft2d_train_fwd_op(x, k, sc, 63, 63, 128, True)),
             "nv_fwd_kernel": _bench(lambda: NV._OWNED_FFT2D_EXT.fwd(x, kf_nv, sc, 128, 1, 256, True)),
             "nv_bwd_total": _bench(lambda: NV._OWNED_FFT2D_EXT.bwd(x, dy, kf_nv, sc, 128, 1, 256, 127, 127, 63, 63, True))}
        r = {kk: round(v, 4) for kk, v in r.items()}
        r["fwd_plus_bwd_speedup"] = round((r["nv_fwd_total"] + r["nv_bwd_total"]) / (r["tc_fwd_total"] + r["tc_bwd_total"]), 3)
        r["saved_ms_per_call"] = round(r["nv_fwd_total"] + r["nv_bwd_total"] - r["tc_fwd_total"] - r["tc_bwd_total"], 4)
        res[f"BT{BT}"] = r
        print("[g24] micro", BT, json.dumps(r), flush=True)
    res["kernel_meta"] = {nm: {"n_regs": ck.n_regs, "n_spills": ck.n_spills, "shared": ck.metadata.shared,
                               "tmem": getattr(ck.metadata, "tmem_size", None)} for nm, ck in M.LAST_COMPILED.items()}
    res["cfg"] = {"FWD_CFG": M.FWD_CFG, "DK_CFG": M.DK_CFG}
    return res


def _trainer(a: Any, *, ga: int, ema: bool = True, compile_regions: bool = True):
    from gb300_speedup_lab.walnut_h4k4_lab import g23_1024_hotspot_fusions_sm103 as G23

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    cfg = G23.G23Cfg(img=a.img, T=a.T, mbs=a.mbs, ga=ga, precision=a.precision, compile_regions=compile_regions, ema=ema)
    tr = G23.Trainer23(cfg, dev, pre_ddp_hook=lambda m: G23.install_g23b(m, img=a.img, T=a.T))
    return tr, G23


def mixer(a: Any) -> dict[str, Any]:
    """Real Hyena mixers at 1024:16 (captured inputs, real weights): fwd / bwd ms + y / dx / dW, G24 vs nvsubq."""
    tr, G23 = _trainer(a, ga=1, ema=False, compile_regions=False)
    sys.path.insert(0, str(_HERE))
    import test_g23_1024_hotspot_fusions_sm103 as T23  # noqa: E402

    dev = tr.dev
    res: dict[str, Any] = {}
    for li, blk in enumerate(tr.model.blocks):
        mix = blk.mixer
        if "Hyena" not in type(getattr(mix, "_orig_mod", mix)).__name__:
            continue
        args, kwargs = T23._capture_call(tr, mix, 50 + li)
        outs = {}
        for mode in ("nvsubq", "g24"):
            if mode == "g24":
                M.patch_g24_hyena64_tc_fft()
            n0 = dict(M.G24_STATS)
            try:
                def run():
                    x = args[0].detach().clone().requires_grad_(True)
                    mix.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        y = mix(x, *args[1:], **kwargs)
                    return x, (y[0] if isinstance(y, tuple) else y)

                x, y = run()
                gw = torch.randn(y.shape, device=dev, dtype=torch.float32, generator=torch.Generator(device=dev).manual_seed(9))
                (y.float() * gw).sum().backward()
                outs[mode] = {"y": y.detach().float(), "dx": x.grad.detach().float(),
                              "dW": {n: p.grad.detach().float().clone() for n, p in mix.named_parameters() if p.grad is not None}}
                for _ in range(2):
                    x, y = run()
                    (y.float() * gw).sum().backward()
                torch.cuda.synchronize()
                ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                fw = bw = 0.0
                for _ in range(5):
                    ev[0].record(); x, y = run(); ev[1].record(); (y.float() * gw).sum().backward(); ev[2].record()
                    torch.cuda.synchronize()
                    fw += ev[0].elapsed_time(ev[1]); bw += ev[1].elapsed_time(ev[2])
                outs[mode]["ms"] = [round(fw / 5, 3), round(bw / 5, 3)]
                outs[mode]["tc_calls"] = M.G24_STATS["tc"] - n0["tc"]
            finally:
                if mode == "g24":
                    M.unpatch_g24_hyena64_tc_fft()
        a_, b_ = outs["g24"], outs["nvsubq"]
        dw = {n: _rel(a_["dW"][n], b_["dW"][n]) for n in b_["dW"] if n in a_["dW"]}
        r = {"nvsubq_ms": b_["ms"], "g24_ms": a_["ms"], "g24_tc_calls": a_["tc_calls"], "y": _rel(a_["y"], b_["y"]),
             "dx": _rel(a_["dx"], b_["dx"]), "dW_worst_rel_l2": max(v["rel_l2"] for v in dw.values()),
             "dW_min_cos": min(v["cos"] for v in dw.values())}
        res[f"blk{li}"] = r
        print("[g24] mixer", f"blk{li}", json.dumps(r), flush=True)
    return res


def _kcat(name: str) -> str:
    n = name.lower()
    for cat, keys in (("g24_tc_fft", ("_g24_", "fft2", "fft_c2c", "fft_r2c", "fft_c2r", "vector_fft", "regular_fft")),
                      ("gemm", ("nvjet", "gemm", "cutlass", "sm100_xmma", "sm90_xmma", "xmma_")),
                      ("dwconv_short_temporal", ("dw1d", "dw2d", "dwconv", "conv1d", "conv_t")), ("q3_pre_post_gate", ("_q3_",)),
                      ("norm", ("rmsnorm", "rms_norm", "layer_norm")), ("reduce", ("reduce",)),
                      ("elementwise_copy", ("elementwise", "copy", "fill", "cat", "index"))):
        if any(k in n for k in keys):
            return cat
    return "other"


def mixer_profile(a: Any) -> dict[str, Any]:
    """Pilot 2 (G25-A): CUDA-kernel profile of ONE real Hyena mixer fwd+bwd at 1024:16 with G24-A1 on (the mixers
    run eagerly outside the regional-compile regions in production, so this is the production kernel mix);
    per-category / per-kernel ms per call and x(calls per step)."""
    from torch.profiler import ProfilerActivity, profile

    tr, G23 = _trainer(a, ga=1, ema=False, compile_regions=False)
    sys.path.insert(0, str(_HERE))
    import test_g23_1024_hotspot_fusions_sm103 as T23  # noqa: E402

    dev = tr.dev
    hy = [b.mixer for b in tr.model.blocks if "Hyena" in type(getattr(b.mixer, "_orig_mod", b.mixer)).__name__]
    calls_per_step = len(hy) * 2                                  # ga = 2 in production
    mix = hy[0]
    args, kwargs = T23._capture_call(tr, mix, 77)
    M.patch_g24_hyena64_tc_fft()
    try:
        def run():
            x = args[0].detach().clone().requires_grad_(True)
            mix.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = mix(x, *args[1:], **kwargs)
            y = y[0] if isinstance(y, tuple) else y
            y.backward(torch.ones_like(y) * 1e-3)

        for _ in range(3):
            run()
        torch.cuda.synchronize()
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        ev[0].record()
        for _ in range(5):
            run()
        ev[1].record()
        torch.cuda.synchronize()
        wall = ev[0].elapsed_time(ev[1]) / 5
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            run()
            torch.cuda.synchronize()
    finally:
        M.unpatch_g24_hyena64_tc_fft()
    agg: dict[str, list[float]] = {}
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA and not e.name.startswith(("DistributedDataParallel.", "Optimizer.", "## ")):
            v = agg.setdefault(e.name, [0.0, 0])
            v[0] += (getattr(e, "device_time_total", None) or e.cuda_time_total) / 1000.0
            v[1] += 1
    rows = sorted(({"kernel": k[:140], "ms_per_call": round(v[0], 4), "count": v[1], "cat": _kcat(k)} for k, v in agg.items()),
                  key=lambda r: -r["ms_per_call"])
    cats: dict[str, float] = {}
    for r in rows:
        cats[r["cat"]] = cats.get(r["cat"], 0.0) + r["ms_per_call"]
    total = sum(cats.values())
    res = {"calls_per_step": calls_per_step, "wall_ms_per_call_fwd_bwd": round(wall, 3), "kernel_ms_per_call": round(total, 3),
           "categories_ms_per_call": {k: round(v, 3) for k, v in sorted(cats.items(), key=lambda kv: -kv[1])},
           "categories_ms_per_step": {k: round(v * calls_per_step, 2) for k, v in sorted(cats.items(), key=lambda kv: -kv[1])},
           "non_fft_ms_per_step": round((total - cats.get("g24_tc_fft", 0.0)) * calls_per_step, 2),
           "top_kernels": rows[:40]}
    res["candidates_ge_10ms_per_step"] = [r for r in rows if r["cat"] != "g24_tc_fft" and r["ms_per_call"] * calls_per_step >= 10.0]
    print("[g24] mixer_profile", json.dumps({k: res[k] for k in ("wall_ms_per_call_fwd_bwd", "kernel_ms_per_call", "categories_ms_per_step",
                                                                "non_fft_ms_per_step")}), flush=True)
    for r in rows[:25]:
        print("   ", round(r["ms_per_call"] * calls_per_step, 2), "ms/step", r["count"], r["cat"], r["kernel"][:110], flush=True)
    return res


def ab(a: Any) -> dict[str, Any]:
    tr, G23 = _trainer(a, ga=a.ga)
    for i in range(int(a.warmup)):
        tr.step(100 + i)
    times: dict[str, list[float]] = {"A0": [], "A1": []}
    parts: dict[str, list[dict[str, float]]] = {"A0": [], "A1": []}
    calls = {"A0": 0, "A1": 0}
    seed = 1000
    for r in range(int(a.rounds)):
        for arm in ("A0", "A1"):
            if arm == "A1":
                M.patch_g24_hyena64_tc_fft()
            try:
                tr.step(seed)
                seed += 1
                n0 = M.G24_STATS["tc"]
                for _ in range(int(a.steps)):
                    s = tr.step(seed)
                    seed += 1
                    times[arm].append(s["total_ms"])
                    parts[arm].append({k: s[k] for k in ("fwd_ms", "bwd_ms", "opt_ms")})
                calls[arm] += M.G24_STATS["tc"] - n0
            finally:
                if arm == "A1":
                    M.unpatch_g24_hyena64_tc_fft()
            print("[g24] ab", r, arm, [round(x, 1) for x in times[arm][-int(a.steps):]], flush=True)
    med = statistics.median
    out = {"cfg": vars(a), "median_total_ms": {k: round(med(v), 2) for k, v in times.items()},
           "median_parts_ms": {k: {p: round(med([x[p] for x in v]), 2) for p in ("fwd_ms", "bwd_ms", "opt_ms")} for k, v in parts.items()},
           "all_total_ms": {k: [round(x, 2) for x in v] for k, v in times.items()}, "g24_tc_calls": calls,
           "ranges_overlap": not (max(times["A1"]) < min(times["A0"]))}
    m0 = out["median_total_ms"]["A0"]
    out["speedup_vs_A0_pct"] = round(100.0 * (m0 - out["median_total_ms"]["A1"]) / m0, 2)
    out["saved_ms_per_step"] = round(m0 - out["median_total_ms"]["A1"], 2)
    print("[g24] ab result", json.dumps({k: out[k] for k in ("median_total_ms", "speedup_vs_A0_pct", "g24_tc_calls")}), flush=True)
    return out


def gate(a: Any) -> dict[str, Any]:
    from torch._dynamo.utils import counters

    M.patch_g24_hyena64_tc_fft()
    try:
        tr, G23 = _trainer(a, ga=1)
        losses, ms = [], []
        n0 = M.G24_STATS["tc"]
        for i in range(int(a.steps)):
            s = tr.step(2000 + i)
            losses.append(s["loss"])
            ms.append(round(s["total_ms"], 1))
        r = {"ddp_static_graph": bool(tr.static_graph), "graph_breaks": int(sum(counters["graph_break"].values())),
             "unique_graphs": int(counters["stats"].get("unique_graphs", 0)), "losses": losses, "step_ms": ms,
             "losses_finite": all(all(math.isfinite(v) for v in l) for l in losses), "g24_tc_calls": M.G24_STATS["tc"] - n0}
    finally:
        M.unpatch_g24_hyena64_tc_fft()
    # compile the op itself under fullgraph (custom-op + fake + autograd path)
    x, k, sc = _mk(1, 64, 8)
    xx, kk, ss = (t.detach().clone().requires_grad_(True) for t in (x, k, sc))
    f = torch.compile(lambda u, v, w: M.g24_hyena64_conv(u, v, w, 63, 63).float().square().sum(), fullgraph=True)
    f(xx, kk, ss).backward()
    xr, kr, sr = (t.detach().clone().requires_grad_(True) for t in (x, k, sc))
    M.g24_hyena64_conv(xr, kr, sr, 63, 63).float().square().sum().backward()
    r["op_compile_fullgraph_grad_match"] = {n: _rel(p.grad, q.grad)["rel_l2"] for n, p, q in (("x", xx, xr), ("k", kk, kr), ("sc", ss, sr))}
    # the patched drop-in entry point itself (eligible() + custom op) under fullgraph, twice (no recompile)
    M.patch_g24_hyena64_tc_fft()
    try:
        torch._dynamo.reset()
        counters.clear()
        fd = torch.compile(lambda u, v, w: M.g24_tc_fftconv2d_btchw(u, v, w, 63, 63, 128).float().square().sum(), fullgraph=True)
        xd, kd, sd = (t.detach().clone().requires_grad_(True) for t in (x, k, sc))
        fd(xd, kd, sd).backward()
        fd(xd.detach().clone().requires_grad_(True), kd, sd)
        r["dropin_compile_fullgraph"] = {"graph_breaks": int(sum(counters["graph_break"].values())),
                                         "frames_compiled": int(counters["stats"].get("unique_graphs", 0)),
                                         "grad_vs_eager_rel_l2": {n: _rel(p.grad, q.grad)["rel_l2"] for n, p, q in (("x", xd, xr), ("k", kd, kr), ("sc", sd, sr))}}
    finally:
        M.unpatch_g24_hyena64_tc_fft()
    r["pass"] = r["graph_breaks"] == 0 and r["losses_finite"] and r["ddp_static_graph"] and r["g24_tc_calls"] > 0 and \
        max(r["op_compile_fullgraph_grad_match"].values()) < 1e-5 and r["dropin_compile_fullgraph"]["graph_breaks"] == 0 and \
        r["dropin_compile_fullgraph"]["frames_compiled"] == 1 and max(r["dropin_compile_fullgraph"]["grad_vs_eager_rel_l2"].values()) < 1e-5
    print("[g24] gate", json.dumps(r), flush=True)
    return r


def spills(a: Any) -> dict[str, Any]:
    import glob
    import re
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    root = Path("/home/catid/gb300_runs/alf_128m/cache/tmp_g24") / f"spills_{os.getpid()}"
    tdir = root / "triton"
    tdir.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TRITON_CACHE_DIR=str(tdir))
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "spills_inner"], env=env, check=True, timeout=1800,
                   stdin=subprocess.DEVNULL)
    ptxs = sorted(glob.glob(os.path.join(str(tdir), "**", "*.ptx"), recursive=True))

    def one(ptx: str) -> dict[str, Any] | None:
        txt = Path(ptx).read_text()
        name = re.search(r"\.entry\s+(\w+)", txt).group(1)
        if not name.startswith("_g24_"):
            return None
        st = {tag: ptxas_stats(ptx, flag_sets=(f,), arch="sm_103a", tmp_dir=str(root))
              for tag, f in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))}
        meta = json.loads(Path(ptx).with_suffix(".json").read_text())
        atomics = len(re.findall(r"^\s*(?:@%p\d+\s+)?(?:atom|red)\.", txt, flags=re.M))
        return {"kernel": name, "regs": max(v[0] for v in st.values()), "worst_bytes": max(max(v[1:]) for v in st.values()),
                "stats": st, "barriers": len(scan(txt)), "atomics": atomics, "smem": meta.get("shared", 0),
                "tmem": meta.get("tmem_size")}

    with ThreadPoolExecutor(8) as ex:
        rows = [r for r in ex.map(one, ptxs) if r is not None]
    assert rows, "no g24 PTX emitted"
    res = {"kernels": rows, "spill_free": all(r["worst_bytes"] == 0 for r in rows), "barrier_free": all(r["barriers"] == 0 for r in rows),
           "atomic_free": all(r["atomics"] == 0 for r in rows), "max_smem": max(r["smem"] for r in rows),
           "smem_note": f"dynamic SMEM up to {max(r['smem'] for r in rows)} B > 99 KiB: guarded by MIN_OPTIN_SMEM={M.MIN_OPTIN_SMEM} in eligible()"}
    print("[g24] spills", json.dumps({k: v for k, v in res.items() if k != "kernels"}),
          [(r["kernel"], r["regs"], r["worst_bytes"], r["barriers"], r["smem"]) for r in rows], flush=True)
    return res


def spills_inner() -> None:
    for (BT, C, ck) in ((32, 2048, 256), (2, 2048, 256), (1, 64, 32)):          # BT=32 = production BTS=8
        x, k, sc = _mk(BT, C, ck)
        xx, kk, ss = (t.detach().clone().requires_grad_(True) for t in (x, k, sc))
        M.g24_hyena64_conv(xx, kk, ss, 63, 63).float().sum().backward()
        M.conv_launch(x, *M.build_kf_hat(k, 63, 63), torch.empty(0, device=x.device), conj=False)
    torch.cuda.synchronize()


def traj(a: Any) -> dict[str, Any]:
    """Same-seed loss trajectory of a fresh trainer (G23-B on) with G24 off (--g24 0) or on (--g24 1)."""
    if a.g24:
        M.patch_g24_hyena64_tc_fft()
    try:
        tr, _ = _trainer(a, ga=a.ga)
        out = [tr.step(3000 + i) for i in range(int(a.steps))]
    finally:
        if a.g24:
            M.unpatch_g24_hyena64_tc_fft()
    r = {"g24": int(a.g24), "loss": [s["loss"] for s in out], "total_ms": [round(s["total_ms"], 1) for s in out],
         "peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2), "g24_tc_calls": M.G24_STATS["tc"]}
    print("[g24] traj", json.dumps(r), flush=True)
    return r


def gradcos(a: Any) -> dict[str, Any]:
    """Same weights / same batch, one fwd+bwd of the real model (G23-B on): parameter-gradient cosine / rel-L2 per
    top-level group, G24 vs nvsubq, plus an nvsubq-vs-nvsubq rerun floor."""
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    tr, G23 = _trainer(a, ga=1, ema=False)
    b = G23.make_batch(a.mbs, a.T, a.img, tr.dev, 4242)

    def grads() -> tuple[dict[str, torch.Tensor], float]:
        tr.model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
            out = tr.model(b["frames"], b["prompt"], return_aux=True)
            lv, _ = tr.crit(out["mask_logits"], b["targets"], occ_logits=out.get("occ_logits"),
                            valid_frame_mask=b["valid_frame_mask"], aux_mask_logits=out.get("aux_mask_logits"),
                            corr_aux_dict=out.get("corr_aux"), pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
                            unc_logits=out.get("unc_logits"), unc_weight=0.15, pass1_aux_weight=0.25, return_metrics=False)
            loss = lv + aux_acc.value(device=tr.dev) / float(max(1, aux_acc.count))
        loss.backward()
        return {n: p.grad.detach().float().clone() for n, p in tr.model.named_parameters() if p.grad is not None}, float(loss)

    tr.step(1)                                      # warm (compile, rings) -- then freeze weights
    g0, l0 = grads()
    g0b, l0b = grads()
    M.patch_g24_hyena64_tc_fft()
    try:
        g1, l1 = grads()
    finally:
        M.unpatch_g24_hyena64_tc_fft()

    def group(n: str) -> str:
        p = n.split(".")
        return ".".join(p[:3]) if p[0] == "blocks" else p[0]

    def compare(ga_: dict[str, torch.Tensor], gb_: dict[str, torch.Tensor]) -> dict[str, Any]:
        groups: dict[str, list[str]] = {}
        for n in gb_:
            groups.setdefault(group(n), []).append(n)
        per = {}
        for gname, names in sorted(groups.items()):
            a_ = torch.cat([ga_[n].flatten() for n in names]).double()
            b_ = torch.cat([gb_[n].flatten() for n in names]).double()
            per[gname] = {"cos": float(torch.dot(a_, b_) / (a_.norm() * b_.norm()).clamp_min(1e-300)),
                          "rel_l2": float((a_ - b_).norm() / b_.norm().clamp_min(1e-300))}
        a_ = torch.cat([ga_[n].flatten() for n in gb_]).double()
        b_ = torch.cat([gb_[n].flatten() for n in gb_]).double()
        return {"global_cos": float(torch.dot(a_, b_) / (a_.norm() * b_.norm())), "global_rel_l2": float((a_ - b_).norm() / b_.norm()),
                "min_group_cos": min(v["cos"] for v in per.values()), "min_group": min(per, key=lambda k: per[k]["cos"]), "groups": per}

    r = {"loss": {"nvsubq": l0, "nvsubq_rerun": l0b, "g24": l1}, "g24_vs_nvsubq": compare(g1, g0), "rerun_floor": compare(g0b, g0)}
    print("[g24] gradcos", json.dumps({k: (v if k == "loss" else {kk: vv for kk, vv in v.items() if kk != "groups"}) for k, v in r.items()}), flush=True)
    return r


def cpu_pytest(a: Any) -> dict[str, Any]:
    import subprocess

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", str(Path(__file__).resolve())],
                       env=env, capture_output=True, text=True, timeout=1800, stdin=subprocess.DEVNULL)
    tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
    print("[g24] pytest", p.returncode, tail, flush=True)
    return {"returncode": p.returncode, "tail": tail}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("parity", "micro", "mixer", "ab", "gate", "spills", "spills_inner", "traj", "gradcos", "mixer_profile", "cpu_pytest"))
    ap.add_argument("--g24", type=int, default=1)
    ap.add_argument("--json", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--img", type=int, default=1024)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--mbs", type=int, default=2)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--precision", default="bf16_fp8sdpa")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    if a.mode == "spills_inner":
        spills_inner()
        sys.exit(0)
    try:
        r = {"parity": parity, "micro": micro, "mixer": mixer, "ab": ab, "gate": gate, "spills": spills,
             "traj": traj, "gradcos": gradcos, "mixer_profile": mixer_profile, "cpu_pytest": cpu_pytest}[a.mode](a)
    except BaseException:
        traceback.print_exc()
        raise
    if a.json:
        _write(a.json, a.key or a.mode, {"result": r})
    print(f"[g24] {a.mode} done", flush=True)
