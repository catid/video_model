#!/usr/bin/env python3
"""Tests + GB300 live gates & A/B benchmarks for Task G25-B1 (1024^2 compiled Decoder + Stem fusions on sm_103a).

Modes:
  cpu     [--json OUT]   hygiene, refcounted/reversible/buried-safe patch lifecycle, hook fallback, chunked BMM + FP64
                         gradcheck, FakeTensor exact metadata/stride parity across all 8 custom ops, Dynamo fullgraph=True
                         trace (0 breaks, 1 frame across 2 calls), and stamped JSON integrity check
  gpu     --json OUT     Rank #2A.1 (s4_proto_aff + DualPathS4PromptSkip + DecoderIterCorr2Pass), Rank #2A.2 (conv1x1_c1
                         C in 1..256 incl. C=48), Rank #2B (ConvNeXt PW-MLP + Resid C in {32,64,128,256}), opcheck,
                         autocast, stride parity, and compiled real 400M H4-K4 stem + decoder region A/B
  ptxas   --json OUT     sm_103a ptxas gate (-O3 and -O3 -lineinfo --regAllocOptLevel=2) across all 9 _g25_* Triton kernels
                         (0/0/0 B stack/spills, 0 atomics, 0 divergent barriers, SMEM <= 99 KiB)
  ddp     --json OUT     ws=1 DDP(static_graph=True) (ga=1) + G23-B + G24-A1 + G24-A2 + G25-B1 + regional fullgraph compile
  bench   --json OUT     Production Trainer23 1024:{16,8} mbs=2 ga=2 E2E step (bf16_fp8sdpa and mxfp8_nvfp4mlp_fp8sdpa)
  compare --json OUT     A/B medians, bucket deltas, grad cosines, SHA-256 stamp audit, and summary gate
"""
from __future__ import annotations

import argparse
import contextlib
import inspect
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
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g25_1024_decoder_stem_fusions_sm103 as G  # noqa: E402

RESULTS: dict[str, Any] = {}
CACHE = Path(os.environ.get("G25B1_CACHE", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k/g25_gate"))
DEFAULT_BENCH_JSON = Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g25b1_1024_decoder_stem_gb300_bench.json")

WANT_KERNELS: set[str] = {
    "_g25_s4_proto_aff_fwd_kernel",
    "_g25_s4_proto_aff_bwd_kernel",
    "_g25_conv1x1_c1_fwd_kernel",
    "_g25_conv1x1_c1_bwd_kernel",
    "_g25_cnx64_fwd_kernel",
    "_g25_cnx64_bwd_kernel",
    "_g25_cnx_reduce_2w_kernel",
    "_g25_fast_gelu_fwd_1d_kernel",
    "_g25_fast_gelu_bwd_1d_kernel",
}


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().double(), b.detach().double()
    if not (torch.isfinite(af).all() and torch.isfinite(bf).all()):
        return float("inf")
    return float((af - bf).norm() / bf.norm().clamp_min(1e-30))


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().double().reshape(-1), b.detach().double().reshape(-1)
    if not (torch.isfinite(af).all() and torch.isfinite(bf).all()):
        return -1.0
    na, nb = float(af.norm()), float(bf.norm())
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float((af @ bf) / (na * nb))


def _unique_graphs(du: Any) -> int:
    return int(du.counters["stats"].get("unique_graphs", 0))


# =============================================================================
# 1. CPU / Pytest Suite ($0.00 Rule-1 Gate)
# =============================================================================


class _CompositeCPUModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from second_opt.vos.models import ConvNeXtBlock2D, DecoderIterCorr2Pass, DualPathS4PromptSkip

        self.s4_skip = DualPathS4PromptSkip(c4=32, sim_dim=32)
        nn.init.normal_(self.s4_skip.aff_fuse[1].weight, std=0.02)
        self.ic2_fast = DecoderIterCorr2Pass(d4=32, c_corr=32, radius=1, fast_v2=True)
        self.ic2_legacy = DecoderIterCorr2Pass(d4=32, c_corr=32, radius=1, fast_v2=False)
        self.head48 = nn.Conv2d(48, 1, kernel_size=1, bias=True)
        self.head17 = nn.Conv2d(17, 1, kernel_size=1, bias=False)
        self.head64_s19 = nn.Conv2d(64, 1, kernel_size=1, bias=True)
        self.head64_s19._s19_c1k1_patched = True  # type: ignore[attr-defined]
        self.cnx64 = ConvNeXtBlock2D(dim=64)
        self.cnx128 = ConvNeXtBlock2D(dim=128)
        self.cnx256 = ConvNeXtBlock2D(dim=256)

    def forward(
        self,
        f_s4: torch.Tensor,
        pm: torch.Tensor,
        occ: torch.Tensor,
        x48: torch.Tensor,
        x17: torch.Tensor,
        x64: torch.Tensor,
        x128: torch.Tensor,
        x256: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        B, T = int(pm.shape[0]), int(f_s4.shape[0]) // int(pm.shape[0])
        y_skip = self.s4_skip(f_s4, pm, B, T)
        y_ic_f, l1_f, u1_f = self.ic2_fast(y_skip, pm, occ, B=B, T=T)
        y_ic_l, l1_l, u1_l = self.ic2_legacy(y_ic_f, pm, occ, B=B, T=T)
        y48 = self.head48(x48)
        y17 = self.head17(x17)
        y64_s19 = self.head64_s19(x64)
        y_c64 = self.cnx64(x64)
        y_c128 = self.cnx128(x128)
        y_c256 = self.cnx256(x256)
        return y_ic_l, l1_f + l1_l, u1_f + u1_l, y48, y17, y64_s19, y_c64, y_c128, y_c256


def test_cpu_hygiene() -> None:
    src = (_LAB / "g25_1024_decoder_stem_fusions_sm103.py").read_text() + Path(__file__).read_text()
    forbidden = [
        "." + "gemini",
        "subquadratic_ops" + "_torch",
        "apache-tvm" + "-ffi",
        "warp" + "-lang",
        "import " + "quack",
        "nvSub" + "quadratic",
        "sam" + "3",
        "gpt-6-" + "astra",
    ]
    assert not [f for f in forbidden if f in src]
    assert set(G.files_sha256()) == set(G.TOUCHED)
    for fn in (
        G._make_s4_prompt_skip_forward,
        G._make_iter_corr_forward,
        G._make_conv1x1_c1_forward,
        G._make_convnext_forward,
    ):
        assert "data_ptr" not in inspect.getsource(fn)
    RESULTS["hygiene"] = True


def test_cpu_patch_lifecycle_refcount_buried_and_hooks() -> None:
    torch.manual_seed(7)
    m = _CompositeCPUModel().eval()
    B, T, H4, W4 = 2, 2, 8, 8
    inputs = (
        torch.randn(B * T, 32, H4, W4),
        (torch.rand(B, 1, H4 * 4, W4 * 4) > 0.5).float(),
        torch.randn(B, T),
        torch.randn(2, 48, 6, 6),
        torch.randn(2, 17, 6, 6),
        torch.randn(2, 64, 6, 6),
        torch.randn(2, 128, 4, 4),
        torch.randn(2, 256, 4, 4),
    )
    y_ref = m(*inputs)
    assert G.g25b1_status(m) == {"installed": False, "refs": 0}

    exp_cnx = sum(1 for sub in m.modules() if type(sub).__name__ == "ConvNeXtBlock2D")
    assert exp_cnx == 5  # cnx64 + cnx128 + cnx256 + 2x iter_corr.iter_fb_s4 ConvNeXtBlock2D
    h1 = G.install_g25b1(m)
    assert h1.report["s4_prompt_skip"] == 1
    assert h1.report["iter_corr"] == 2
    assert h1.report["conv1x1_c1"] == 6  # head48 + head17 + 2x (pass1_mask_head, unc_head[-1])
    assert h1.report["conv1x1_c1_skipped_s19"] == 1
    assert h1.report["convnext_pw"] == exp_cnx
    exp_tot = 1 + 2 + 6 + exp_cnx
    assert h1.report["total_patched"] == exp_tot
    assert G.g25b1_status(m)["refs"] == 1

    # CPU fallback preserves exact bitwise outputs
    y_patched = m(*inputs)
    assert all(torch.equal(a, b) for a, b in zip(y_ref, y_patched))

    # Refcount increment + mismatched options guard
    h2 = G.install_g25b1(m)
    assert G.g25b1_status(m)["refs"] == 2
    try:
        G.install_g25b1(m, enable_proto_bmm=False)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError on mismatched install_g25b1 options")

    # Release first ref (still installed with refs=1), plus idempotent second call on same handle
    r1 = h2.uninstall()
    assert r1["refs"] == 1 and G.g25b1_status(m)["installed"] is True
    assert h2.uninstall()["already_released"] is True
    assert G.g25b1_status(m)["refs"] == 1

    # Final release restores zero __dict__ residue on every submodule
    r0 = G.uninstall_g25b1(m)
    assert r0["refs"] == 0 and r0["uninstalled"] == exp_tot and r0["buried"] == 0
    assert G.g25b1_status(m) == {"installed": False, "refs": 0}
    for sub in m.modules():
        assert "forward" not in sub.__dict__
    assert h1.uninstall()["refs"] == 0  # idempotent after uninstall_g25b1(m)

    # Context-manager + buried foreign wrapper passthrough
    calls = {"outer": 0, "hook": 0}
    with G.install_g25b1(m) as h_ctx:
        assert h_ctx.report["total_patched"] == exp_tot
        inner = m.head48.forward

        def outer_fwd(x: torch.Tensor) -> torch.Tensor:
            calls["outer"] += 1
            return inner(x)

        m.head48.forward = outer_fwd  # type: ignore[method-assign]
        hk = m.cnx64.register_forward_pre_hook(lambda _mod, _inp: calls.__setitem__("hook", calls["hook"] + 1))
        try:
            y_hooked = m(*inputs)
            assert calls["outer"] == 1 and calls["hook"] == 1
            assert all(torch.equal(a, b) for a, b in zip(y_ref, y_hooked))
        finally:
            hk.remove()
    # After exiting context, head48's foreign outer_fwd stays intact & calls through our deactivated passthrough
    assert m.head48.__dict__.get("forward") is outer_fwd
    assert "forward" not in m.cnx64.__dict__
    y_after_buried = m(*inputs)
    assert calls["outer"] == 2
    assert all(torch.equal(a, b) for a, b in zip(y_ref, y_after_buried))
    del m.head48.__dict__["forward"]
    RESULTS["lifecycle"] = True


def test_cpu_chunked_bmm_and_fp64_gradcheck() -> None:
    gen = torch.Generator().manual_seed(19)
    # 1. chunked_bmm_split_m & chunked_bmm_split_k across divisible, prime, small, and zero-sized shapes
    for B, M, C, P in ((2, 16384, 32, 4), (3, 4096, 16, 2), (2, 2053, 16, 3), (1, 17, 8, 2), (0, 4096, 16, 2), (2, 0, 16, 2)):
        phi1 = torch.randn(B, M, C, dtype=torch.float64, generator=gen, requires_grad=(B * M > 0))
        pr1 = torch.randn(B, C, P, dtype=torch.float64, generator=gen, requires_grad=(B * M > 0))
        phi2 = phi1.detach().clone().requires_grad_(B * M > 0)
        pr2 = pr1.detach().clone().requires_grad_(B * M > 0)
        y1 = G.chunked_bmm_split_m(phi1, pr1, min_chunk=256)
        y2 = torch.bmm(phi2, pr2)
        assert y1.shape == y2.shape
        if y1.numel() > 0:
            assert _rel(y1, y2) <= 1e-12
            g = torch.randn_like(y1)
            (y1 * g).sum().backward()
            (y2 * g).sum().backward()
            assert _rel(phi1.grad, phi2.grad) <= 1e-12 and _rel(pr1.grad, pr2.grad) <= 1e-12

    for B, P, K, C in ((2, 2, 15360, 32), (2, 2, 3001, 16), (1, 2, 33, 8), (0, 2, 4096, 16), (2, 2, 0, 16)):
        req = B > 0 and K > 0
        w1 = torch.randn(B, P, K, dtype=torch.float64, generator=gen, requires_grad=req)
        ph1 = torch.randn(B, K, C, dtype=torch.float64, generator=gen, requires_grad=req)
        w2 = w1.detach().clone().requires_grad_(req)
        ph2 = ph1.detach().clone().requires_grad_(req)
        o1 = G.chunked_bmm_split_k(w1, ph1, min_chunk=256)
        o2 = torch.bmm(w2, ph2)
        assert o1.shape == o2.shape
        if req:
            assert _rel(o1, o2) <= 1e-12
            g = torch.randn_like(o1)
            (o1 * g).sum().backward()
            (o2 * g).sum().backward()
            assert _rel(w1.grad, w2.grad) <= 1e-12 and _rel(ph1.grad, ph2.grad) <= 1e-12
        else:
            assert torch.equal(o1, o2)

    # 2. FP64 autograd gradcheck on s4_proto_aff, g25_conv1x1_c1, and g25_convnext_pw_mlp_resid
    for cl in (True, False):
        emb = torch.randn(2, 2, 3, 3, 8, dtype=torch.float64, generator=gen, requires_grad=True)
        fg = F.normalize(torch.randn(2, 8, dtype=torch.float64, generator=gen), dim=-1).detach().requires_grad_(True)
        bg = F.normalize(torch.randn(2, 8, dtype=torch.float64, generator=gen), dim=-1).detach().requires_grad_(True)
        assert torch.autograd.gradcheck(lambda e, f, b: G.s4_proto_aff(e, f, b, out_channels_last=cl), (emb, fg, bg), eps=1e-6, atol=1e-4)

    for C, H, W, cl, hb in ((8, 3, 4, True, True), (5, 3, 2, False, False), (7, 1, 1, True, True), (1, 3, 3, False, True)):
        mf = torch.channels_last if cl else torch.contiguous_format
        x = torch.randn(2, C, H, W, dtype=torch.float64, generator=gen).to(memory_format=mf).requires_grad_(True)
        w = torch.randn(1, C, 1, 1, dtype=torch.float64, generator=gen).to(memory_format=mf).requires_grad_(True)
        b = torch.randn(1, dtype=torch.float64, generator=gen, requires_grad=True) if hb else None
        if hb:
            assert torch.autograd.gradcheck(lambda xx, ww, bb: G.g25_conv1x1_c1(xx, ww, bb), (x, w, b), eps=1e-6, atol=1e-4)
        else:
            assert torch.autograd.gradcheck(lambda xx, ww: G.g25_conv1x1_c1(xx, ww, None), (x, w), eps=1e-6, atol=1e-4)

    for C, cl, approx in ((4, True, "none"), (6, False, "tanh")):
        mf = torch.channels_last if cl else torch.contiguous_format
        h = (torch.randn(2, C, 2, 3, dtype=torch.float64, generator=gen) * 0.5).to(memory_format=mf).requires_grad_(True)
        x = (torch.randn(2, C, 2, 3, dtype=torch.float64, generator=gen) * 0.5).to(memory_format=mf).requires_grad_(True)
        w1 = (torch.randn(2 * C, C, 1, 1, dtype=torch.float64, generator=gen) * 0.3).to(memory_format=mf).requires_grad_(True)
        w2 = (torch.randn(C, 2 * C, 1, 1, dtype=torch.float64, generator=gen) * 0.3).to(memory_format=mf).requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda hh, xx, a1, a2: G.g25_convnext_pw_mlp_resid(hh, xx, a1, a2, gelu_approximate=approx),
            (h, x, w1, w2),
            eps=1e-6,
            atol=1e-4,
        )
    RESULTS["gradcheck_fp64"] = True


def _assert_fake_matches_real(op: Any, args: tuple[Any, ...]) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    real = op(*args)
    with FakeTensorMode(allow_non_fake_inputs=True) as mode:
        fake_args = tuple(mode.from_tensor(t) if isinstance(t, torch.Tensor) else t for t in args)
        fake = op(*fake_args)
    reals = real if isinstance(real, tuple) else (real,)
    fakes = fake if isinstance(fake, tuple) else (fake,)
    assert len(reals) == len(fakes)
    in_ptrs = {t.data_ptr() for t in args if isinstance(t, torch.Tensor) and t.numel() > 0}
    out_ptrs: set[int] = set()
    for r, f in zip(reals, fakes):
        assert r.shape == f.shape and r.dtype == f.dtype and r.stride() == f.stride(), (
            op,
            r.shape,
            f.shape,
            r.stride(),
            f.stride(),
        )
        if r.numel() > 0:
            assert r.data_ptr() not in in_ptrs, f"Output aliases input in {op}"
            assert r.data_ptr() not in out_ptrs, f"Outputs alias each other in {op}"
            out_ptrs.add(r.data_ptr())


def test_cpu_fake_tensor_and_dynamo_fullgraph() -> None:
    # 1. Exact FakeTensor shape/dtype/stride/non-aliasing across normal, unit-spatial, size-1, C=1, and zero-element shapes
    for B, T, H, W, C, cl in ((2, 3, 4, 4, 32, True), (1, 1, 4, 4, 64, False), (2, 1, 1, 1, 32, True), (0, 2, 4, 4, 32, True)):
        emb = torch.randn(B, T, H, W, C)
        fg = torch.randn(B, C)
        bg = torch.randn(B, C)
        _assert_fake_matches_real(torch.ops.g25_sm103.s4_proto_aff_fwd.default, (emb, fg, bg, cl, 1))
        daff = torch.empty((B * T, 3, H, W), dtype=torch.bfloat16, memory_format=torch.channels_last if cl else torch.contiguous_format).normal_()
        for ne, nfg, nbg in ((True, True, True), (True, False, False), (False, True, False), (False, False, False)):
            _assert_fake_matches_real(torch.ops.g25_sm103.s4_proto_aff_bwd.default, (daff, emb, fg, bg, ne, nfg, nbg))

    for N, C, H, W, cl, hb in (
        (2, 48, 4, 5, True, True),
        (1, 48, 1, 1, True, True),
        (1, 48, 1, 1, False, False),
        (2, 1, 4, 4, False, True),
        (2, 1, 4, 4, True, False),
        (0, 48, 4, 4, True, True),
        (2, 48, 0, 4, False, True),
    ):
        mf = torch.channels_last if cl else torch.contiguous_format
        x = torch.empty((N, C, H, W), dtype=torch.float32, memory_format=mf).normal_()
        w = torch.empty((1, C, 1, 1), dtype=torch.float32, memory_format=mf).normal_()
        b = torch.randn(1) if hb else None
        _assert_fake_matches_real(torch.ops.g25_sm103.conv1x1_c1_fwd.default, (x, w, b))
        dy = torch.empty((N, 1, H, W), dtype=torch.float32, memory_format=mf).normal_()
        for ndx, ndw, ndb in ((True, True, True), (False, True, False), (False, False, False)):
            _assert_fake_matches_real(torch.ops.g25_sm103.conv1x1_c1_bwd.default, (dy, x, w, hb, ndx, ndw, ndb, 0))

    for N, C, H, W, cl in ((2, 64, 4, 4, True), (1, 64, 1, 1, True), (1, 128, 2, 3, False), (0, 64, 4, 4, True)):
        mf = torch.channels_last if cl else torch.contiguous_format
        h = torch.empty((N, C, H, W), dtype=torch.bfloat16, memory_format=mf).normal_()
        x = torch.empty((N, C, H, W), dtype=torch.bfloat16, memory_format=mf).normal_()
        w1 = torch.empty((2 * C, C, 1, 1), dtype=torch.bfloat16, memory_format=mf).normal_()
        w2 = torch.empty((C, 2 * C, 1, 1), dtype=torch.bfloat16, memory_format=mf).normal_()
        _assert_fake_matches_real(torch.ops.g25_sm103.cnx64_pw_mlp_resid_fwd.default, (h, x, w1, w2))
        _assert_fake_matches_real(torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_fwd.default, (h, x, w1, w2, 1))
        dy = torch.empty((N, C, H, W), dtype=torch.bfloat16, memory_format=mf).normal_()
        z2 = torch.randn(N * H * W, 2 * C, dtype=torch.bfloat16)
        for ndh, ndw1, ndw2 in ((True, True, True), (False, True, False), (False, False, False)):
            _assert_fake_matches_real(torch.ops.g25_sm103.cnx64_pw_mlp_resid_bwd.default, (dy, h, w1, w2, ndh, ndw1, ndw2))
            _assert_fake_matches_real(
                torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_bwd.default, (dy, h, z2, w1, w2, 1, ndh, ndw1, ndw2)
            )

    # Zero-channel (M > 0, C == 0) and zero-hidden (M > 0, MID == 0) FakeTensor parity [P2-4]
    for N, C, MID, H, W, cl in ((2, 0, 8, 4, 4, True), (2, 0, 0, 3, 3, False), (2, 4, 0, 4, 4, True)):
        mf = torch.channels_last if cl else torch.contiguous_format
        hz = torch.empty((N, C, H, W), dtype=torch.bfloat16, memory_format=mf)
        xz = torch.empty((N, C, H, W), dtype=torch.bfloat16, memory_format=mf)
        w1z = torch.empty((MID, C, 1, 1), dtype=torch.bfloat16, memory_format=mf)
        w2z = torch.empty((C, MID, 1, 1), dtype=torch.bfloat16, memory_format=mf)
        _assert_fake_matches_real(torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_fwd.default, (hz, xz, w1z, w2z, 1))
        dyz = torch.empty((N, C, H, W), dtype=torch.bfloat16, memory_format=mf)
        z2z = torch.empty((N * H * W, MID), dtype=torch.bfloat16)
        _assert_fake_matches_real(
            torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_bwd.default, (dyz, hz, z2z, w1z, w2z, 1, True, True, True)
        )

    # 2. inference_mode() + torch.compile(backend="eager", fullgraph=True) cold-graph 0-break 1-frame check
    with torch.inference_mode():
        _ = G.s4_proto_aff(torch.randn(1, 2, 4, 4, 32), torch.randn(1, 32), torch.randn(1, 32))
        _ = G.g25_conv1x1_c1(torch.randn(2, 48, 4, 4), torch.randn(1, 48, 1, 1), torch.randn(1))
        _ = G.g25_convnext_pw_mlp_resid(torch.randn(2, 64, 4, 4), torch.randn(2, 64, 4, 4), torch.randn(128, 64, 1, 1), torch.randn(64, 128, 1, 1))

    import torch._dynamo as dynamo
    import torch._dynamo.utils as du

    def _fn(e: torch.Tensor, fg: torch.Tensor, bg: torch.Tensor, x48: torch.Tensor, w48: torch.Tensor, h64: torch.Tensor, x64: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        a = G.s4_proto_aff(e, fg, bg, out_channels_last=True)
        c = G.g25_conv1x1_c1(x48, w48, None)
        p = G.g25_convnext_pw_mlp_resid(h64, x64, w1, w2)
        return a.sum() + c.sum() + p.sum()

    dynamo.reset()
    du.counters.clear()
    cfn = torch.compile(_fn, backend="eager", fullgraph=True)
    args = (
        torch.randn(2, 2, 4, 4, 32, requires_grad=True),
        torch.randn(2, 32, requires_grad=True),
        torch.randn(2, 32, requires_grad=True),
        torch.randn(2, 48, 4, 4).to(memory_format=torch.channels_last).detach().requires_grad_(True),
        torch.randn(1, 48, 1, 1).to(memory_format=torch.channels_last).detach().requires_grad_(True),
        torch.randn(2, 64, 4, 4).to(memory_format=torch.channels_last).detach().requires_grad_(True),
        torch.randn(2, 64, 4, 4).to(memory_format=torch.channels_last).detach().requires_grad_(True),
        torch.randn(128, 64, 1, 1).to(memory_format=torch.channels_last).detach().requires_grad_(True),
        torch.randn(64, 128, 1, 1).to(memory_format=torch.channels_last).detach().requires_grad_(True),
    )
    cfn(*args).backward()
    ug_after_1 = _unique_graphs(du)
    cfn(*args).backward()
    ug_after_2 = _unique_graphs(du)
    assert int(sum(du.counters["graph_break"].values())) == 0
    assert ug_after_1 == 1 and ug_after_2 - ug_after_1 == 0

    # Positive control [P1-2]: verify _unique_graphs(du) delta detects a forced shape-guard recompile on PyTorch 2.15
    dynamo.reset()
    du.counters.clear()
    c_pos = torch.compile(lambda t: t + 1, backend="eager", fullgraph=True, dynamic=False)
    _ = c_pos(torch.randn(2, 4))
    ug_pos_before = _unique_graphs(du)
    assert ug_pos_before == 1
    _ = c_pos(torch.randn(3, 5))
    ug_pos_after = _unique_graphs(du)
    assert ug_pos_after - ug_pos_before >= 1, f"Positive-control recompile not detected: {ug_pos_before} -> {ug_pos_after}"
    dynamo.reset()
    RESULTS["fake_and_dynamo"] = True


def test_cpu_v2_stride_validation_deepcopy_and_materialization() -> None:
    import copy
    import itertools
    import types

    from second_opt.vos.models import ConvNeXtBlock2D, DecoderIterCorr2Pass, DualPathS4PromptSkip

    # 1. [P1-3] Pure-Python stride formulas vs torch.empty across 0D..5D & 256 4D combinations (incl. zero-sized dims)
    for sh in ((), (0,), (1,), (5,), (2, 0, 4), (1, 3, 1, 5), (2, 1, 4, 1, 3)):
        assert G._contig_strides(sh) == torch.empty(sh, memory_format=torch.contiguous_format).stride(), sh
    for N, C, H, W in itertools.product((0, 1, 2, 3), (0, 1, 2, 48), (0, 1, 4), (0, 1, 5)):
        sh4 = (N, C, H, W)
        assert G._contig_strides(sh4) == torch.empty(sh4, memory_format=torch.contiguous_format).stride(), sh4
        assert G._cl4d_strides(N, C, H, W) == torch.empty(sh4, memory_format=torch.channels_last).stride(), sh4

    # Fast-path zero-copy data_ptr preservation
    t2 = torch.randn(16, 8)
    t4_cl = torch.empty((2, 8, 2, 4), memory_format=torch.channels_last).normal_()
    assert G._canon_contig(t2).data_ptr() == t2.data_ptr()
    assert G._match_4d_layout(t4_cl, True).data_ptr() == t4_cl.data_ptr()
    assert G._2d_to_4d(t2, 2, 8, 2, 4, True).data_ptr() == t2.data_ptr()

    # 2. [P1-4a] Shape & rank validation on all custom ops before kernel launch (no OOB [1, C] proto reads)
    def _expect_val_err(fn: Any, *a: Any) -> None:
        try:
            fn(*a)
        except ValueError:
            return
        raise AssertionError(f"Expected ValueError from {fn} with shapes {[tuple(x.shape) if isinstance(x, torch.Tensor) else x for x in a]}")

    e_b2 = torch.randn(2, 2, 4, 4, 32)
    fg_b2 = torch.randn(2, 32)
    bg_b2 = torch.randn(2, 32)
    _expect_val_err(G.s4_proto_aff, e_b2, torch.randn(1, 32), bg_b2)  # [1, C] broadcast attempt when B=2
    _expect_val_err(G.s4_proto_aff, e_b2, fg_b2, torch.randn(2, 16))
    _expect_val_err(G.s4_proto_aff, torch.randn(4, 4, 4, 32), fg_b2, bg_b2)
    _expect_val_err(torch.ops.g25_sm103.s4_proto_aff_bwd.default, torch.randn(4, 2, 4, 4), e_b2, fg_b2, bg_b2, True, True, True)
    _expect_val_err(torch.ops.g25_sm103.s4_proto_aff_bwd.default, torch.randn(3, 3, 4, 4), e_b2, fg_b2, bg_b2, True, True, True)

    x48 = torch.randn(2, 48, 4, 4)
    w48 = torch.randn(1, 48, 1, 1)
    _expect_val_err(G.g25_conv1x1_c1, x48, torch.randn(2, 48, 1, 1), None)
    _expect_val_err(G.g25_conv1x1_c1, x48, torch.randn(1, 32, 1, 1), None)
    _expect_val_err(G.g25_conv1x1_c1, x48, torch.randn(1, 48, 3, 3), None)
    _expect_val_err(G.g25_conv1x1_c1, x48, w48, torch.randn(2))
    _expect_val_err(torch.ops.g25_sm103.conv1x1_c1_bwd.default, torch.randn(2, 2, 4, 4), x48, w48, False, True, True, False, 0)

    h64 = torch.randn(2, 64, 4, 4)
    w1_64 = torch.randn(128, 64, 1, 1)
    w2_64 = torch.randn(64, 128, 1, 1)
    _expect_val_err(torch.ops.g25_sm103.cnx64_pw_mlp_resid_fwd.default, h64, torch.randn(2, 64, 4, 5), w1_64, w2_64)
    _expect_val_err(torch.ops.g25_sm103.cnx64_pw_mlp_resid_fwd.default, h64, h64, torch.randn(128, 32, 1, 1), w2_64)
    _expect_val_err(torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_fwd.default, h64, h64, w1_64, torch.randn(64, 64, 1, 1), 1)
    _expect_val_err(
        torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_bwd.default,
        h64,
        h64,
        torch.randn(16, 128),  # wrong M != 32
        w1_64,
        w2_64,
        1,
        True,
        True,
        True,
    )

    # 3. [P1-4b] cnx_wide zero-a2-save + mark_non_differentiable(z2) + set_materialize_grads(False)
    hw = torch.randn(2, 64, 3, 3, requires_grad=True)
    xw = torch.randn(2, 64, 3, 3, requires_grad=True)
    w1w = torch.randn(128, 64, 1, 1, requires_grad=True)
    w2w = torch.randn(64, 128, 1, 1, requires_grad=True)
    yw, z2w = torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_fwd.default(hw, xw, w1w, w2w, 1)
    assert yw.requires_grad and (not z2w.requires_grad) and (z2w.grad_fn is None)
    yw.sum().backward()
    assert hw.grad is not None and xw.grad is not None and w1w.grad is not None and w2w.grad is not None

    class _MockCtx:
        def __init__(self) -> None:
            self.non_diff: tuple[Any, ...] = ()
            self.mat_grads: bool | None = None
            self.saved: tuple[Any, ...] = ()

        def mark_non_differentiable(self, *tensors: Any) -> None:
            self.non_diff = tensors

        def set_materialize_grads(self, val: bool) -> None:
            self.mat_grads = val

        def save_for_backward(self, *tensors: Any) -> None:
            self.saved = tensors

    mctx = _MockCtx()
    G._cnx_wide_setup(mctx, (hw, xw, w1w, w2w, 1), (yw, z2w))
    assert mctx.non_diff == (z2w,) and mctx.mat_grads is False and len(mctx.saved) == 4

    # 4. [P2-1, P2-2] copy.deepcopy isolation across all 4 patched module types, conv(input=x), & stale G25B1Handle
    c1 = nn.Conv2d(48, 1, kernel_size=1, bias=False)
    nn.init.ones_(c1.weight)
    hc1 = G.install_g25b1(c1)
    c2 = copy.deepcopy(c1)
    with torch.no_grad():
        c2.weight.zero_()
    x_one = torch.ones(1, 48, 2, 2)
    assert c1(input=x_one).detach().abs().max().item() == 48.0  # keyword `input=` + original weights intact
    assert c2(input=x_one).detach().abs().max().item() == 0.0   # deep-copied module uses its own zeroed weights
    hc1.uninstall()

    blk1 = ConvNeXtBlock2D(dim=64).eval()
    hblk = G.install_g25b1(blk1)
    blk2 = copy.deepcopy(blk1)
    with torch.no_grad():
        for p in blk2.parameters():
            p.zero_()
    xb = torch.ones(1, 64, 4, 4)
    assert not torch.allclose(blk1(xb), xb)
    assert torch.equal(blk2(xb), xb)  # zeroed ConvNeXt residual block returns identity x
    # [P2-5] Custom forward on sub-layer pw1 triggers clean fallback instead of bypassing pw1.forward
    pw1_called = {"n": 0}
    orig_pw1_fwd = blk1.pw1.forward
    blk1.pw1.forward = lambda t: (pw1_called.__setitem__("n", pw1_called["n"] + 1) or orig_pw1_fwd(t))  # type: ignore[method-assign]
    _ = blk1(xb)
    assert pw1_called["n"] == 1
    del blk1.pw1.__dict__["forward"]
    hblk.uninstall()

    s4_1 = DualPathS4PromptSkip(c4=32, sim_dim=32).eval()
    nn.init.normal_(s4_1.aff_fuse[1].weight, std=0.05)
    hs4 = G.install_g25b1(s4_1)
    s4_2 = copy.deepcopy(s4_1)
    with torch.no_grad():
        for p in s4_2.parameters():
            p.zero_()
    fs4 = torch.randn(2, 32, 8, 8)
    pms4 = (torch.rand(1, 1, 32, 32) > 0.5).float()
    assert not torch.allclose(s4_1(fs4, pms4, 1, 2), fs4)
    assert torch.equal(s4_2(fs4, pms4, 1, 2), fs4)
    hs4.uninstall()

    # Stale G25B1Handle generation guard
    ha = G.install_g25b1(c1)
    assert G.uninstall_g25b1(c1)["refs"] == 0
    hb = G.install_g25b1(c1)
    r_stale = ha.uninstall()
    assert r_stale.get("stale_handle") is True and G.g25b1_status(c1)["installed"] is True and G.g25b1_status(c1)["refs"] == 1
    assert hb.uninstall()["refs"] == 0 and G.g25b1_status(c1)["installed"] is False

    # 5. [P2-3] _g9_iter_corr_2pass_forward symbol detection on DecoderIterCorr2Pass
    ic = DecoderIterCorr2Pass(d4=32, c_corr=32, radius=1, fast_v2=False).eval()
    cls_fwd = type(ic).forward

    def _g9_iter_corr_2pass_forward(self: Any, *a: Any, **kw: Any) -> Any:
        return cls_fwd(self, *a, **kw)

    ic.forward = types.MethodType(_g9_iter_corr_2pass_forward, ic)  # type: ignore[method-assign]
    with G.install_g25b1(ic):
        freevars = ic.forward.__func__.__code__.co_freevars  # type: ignore[attr-defined]
        cells = {k: c.cell_contents for k, c in zip(freevars, ic.forward.__func__.__closure__ or ())}  # type: ignore[attr-defined]
        assert cells.get("prev_was_g9") is True
    assert ic.forward.__func__ is _g9_iter_corr_2pass_forward  # type: ignore[attr-defined]
    RESULTS["v2_regressions"] = True


def test_cpu_v3_autocast_zerotensor_zerodim_overlap_and_dynamic() -> None:
    import copy

    import torch._dynamo as dynamo
    import torch._dynamo.utils as du

    # 1. [P1-2] ZeroTensor (data_ptr() == 0) & lazy _neg_view (is_neg() == True) across all 4 ops (fwd + bwd)
    zt_e = torch._efficientzerotensor((2, 2, 3, 3, 32), dtype=torch.float32)
    neg_fg = torch._neg_view(torch.ones(2, 32, dtype=torch.float32))
    neg_bg = torch._neg_view(torch.ones(2, 32, dtype=torch.float32))
    assert torch._is_zerotensor(zt_e) and zt_e.data_ptr() == 0 and neg_fg.is_neg() and neg_bg.is_neg()
    y_s4_zt = G.s4_proto_aff(zt_e, neg_fg, neg_bg, out_channels_last=True)
    assert torch.isfinite(y_s4_zt).all() and y_s4_zt.abs().max().item() == 0.0
    e_pos = torch.ones(2, 2, 3, 3, 32, dtype=torch.float32, requires_grad=True)
    fg_pos = torch.full((2, 32), 0.25, dtype=torch.float32, requires_grad=True)
    bg_pos = torch.full((2, 32), 0.5, dtype=torch.float32, requires_grad=True)
    e_req = torch._neg_view(e_pos)
    fg_req = torch._neg_view(fg_pos)
    assert e_req.is_neg() and fg_req.is_neg()
    y_s4_n = G.s4_proto_aff(e_req, fg_req, bg_pos, out_channels_last=True)
    y_s4_r = G.s4_proto_aff_reference(e_req.detach().clone(), fg_req.detach().clone(), bg_pos.detach().clone(), out_channels_last=True, out_dtype=torch.float32)
    assert torch.allclose(y_s4_n, y_s4_r, atol=1e-5)
    y_s4_n.backward(torch._neg_view(torch.ones_like(y_s4_n)))
    assert e_pos.grad is not None and torch.isfinite(e_pos.grad).all()
    e_pos2 = torch.ones(2, 2, 3, 3, 32, dtype=torch.float32, requires_grad=True)
    y_s4_z = G.s4_proto_aff(e_pos2, fg_pos.detach(), bg_pos.detach(), out_channels_last=True)
    y_s4_z.backward(torch._efficientzerotensor(y_s4_z.shape, dtype=y_s4_z.dtype))
    assert e_pos2.grad is not None and e_pos2.grad.abs().max().item() == 0.0

    zt_x = torch._efficientzerotensor((2, 16, 3, 3), dtype=torch.float32)
    neg_w = torch._neg_view(torch.ones(1, 16, 1, 1, dtype=torch.float32))
    neg_b = torch._neg_view(torch.tensor([2.5], dtype=torch.float32))
    assert neg_w.is_neg() and neg_b.is_neg()
    y_c1_zt = G.g25_conv1x1_c1(zt_x, neg_w, neg_b)
    assert torch.allclose(y_c1_zt, torch.full_like(y_c1_zt, -2.5))
    x_nv = torch._neg_view(torch.ones(2, 16, 3, 3, dtype=torch.float32))
    assert x_nv.is_neg()
    assert torch.allclose(G.g25_conv1x1_c1(x_nv, neg_w, neg_b), torch.full_like(y_c1_zt, 16.0 - 2.5))

    zt_h = torch._efficientzerotensor((2, 32, 2, 2), dtype=torch.float32)
    neg_x = torch._neg_view(torch.full((2, 32, 2, 2), 1.75, dtype=torch.float32))
    w1_32 = torch._neg_view(torch.ones(64, 32, 1, 1, dtype=torch.float32))
    w2_32 = torch._neg_view(torch.ones(32, 64, 1, 1, dtype=torch.float32))
    assert neg_x.is_neg() and w1_32.is_neg() and w2_32.is_neg()
    assert torch.allclose(torch.ops.g25_sm103.cnx64_pw_mlp_resid_fwd.default(zt_h, neg_x, w1_32, w2_32), neg_x.clone())
    assert torch.allclose(G.g25_convnext_pw_mlp_resid(zt_h, neg_x, w1_32, w2_32), neg_x.clone())

    # 2. [P1-3] AutocastCPU eager vs torch.compile(backend="eager", fullgraph=True) dtype + value + grad parity
    def _ac_probe(x_c1: torch.Tensor, w_c1: torch.Tensor, h_w: torch.Tensor, x_w: torch.Tensor, w1_w: torch.Tensor, w2_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            yc = torch.ops.g25_sm103.conv1x1_c1_fwd.default(x_c1, w_c1, None)
            y64 = torch.ops.g25_sm103.cnx64_pw_mlp_resid_fwd.default(h_w, x_w, w1_w, w2_w)
            yw, zw = torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_fwd.default(h_w, x_w, w1_w, w2_w, 1)
            return yc, y64, yw, zw

    dynamo.reset()
    c_ac = torch.compile(_ac_probe, backend="eager", fullgraph=True)
    ac_in = (
        torch.randn(2, 16, 3, 3, dtype=torch.float32, requires_grad=True),
        torch.randn(1, 16, 1, 1, dtype=torch.float32, requires_grad=True),
        torch.randn(2, 32, 3, 3, dtype=torch.float32, requires_grad=True),
        torch.randn(2, 32, 3, 3, dtype=torch.float32, requires_grad=True),
        torch.randn(64, 32, 1, 1, dtype=torch.float32, requires_grad=True),
        torch.randn(32, 64, 1, 1, dtype=torch.float32, requires_grad=True),
    )
    ac_in_c = tuple(t.detach().clone().requires_grad_(True) for t in ac_in)
    re_outs = _ac_probe(*ac_in)
    rc_outs = c_ac(*ac_in_c)
    for te, tc in zip(re_outs, rc_outs):
        assert te.dtype == torch.bfloat16 and tc.dtype == torch.bfloat16
        assert torch.allclose(te.float(), tc.float(), atol=1e-4)
    (re_outs[0].float().sum() + re_outs[1].float().sum() + re_outs[2].float().sum()).backward()
    (rc_outs[0].float().sum() + rc_outs[1].float().sum() + rc_outs[2].float().sum()).backward()
    for ta, tb in zip(ac_in, ac_in_c):
        assert ta.grad is not None and tb.grad is not None and torch.allclose(ta.grad, tb.grad, atol=1e-4)

    # 3. [P1-4] Non-empty zero-channel / zero-hidden exact outputs + cnx_wide fallback backward weight-rounding
    y_s4_c0 = G.s4_proto_aff(torch.empty((2, 2, 3, 3, 0)), torch.empty((2, 0)), torch.empty((2, 0)), out_channels_last=True)
    assert y_s4_c0.shape == (4, 3, 3, 3) and torch.isfinite(y_s4_c0).all() and y_s4_c0.abs().max().item() == 0.0

    b_c0 = torch.tensor([7.25], dtype=torch.float32, requires_grad=True)
    x_c0 = torch.empty((2, 0, 2, 2), dtype=torch.float32, requires_grad=True)
    w_c0 = torch.empty((1, 0, 1, 1), dtype=torch.float32, requires_grad=True)
    y_c0 = G.g25_conv1x1_c1(x_c0, w_c0, b_c0)
    assert y_c0.shape == (2, 1, 2, 2) and torch.allclose(y_c0, torch.full((2, 1, 2, 2), 7.25))
    y_c0.sum().backward()
    assert b_c0.grad is not None and b_c0.grad.item() == 8.0
    y_c0_nb = G.g25_conv1x1_c1(torch.empty((2, 0, 2, 2)), torch.empty((1, 0, 1, 1)), None)
    assert torch.isfinite(y_c0_nb).all() and y_c0_nb.abs().max().item() == 0.0

    x_mid0 = torch.full((2, 16, 2, 2), 3.5, dtype=torch.float32)
    y_cnx64_mid0 = torch.ops.g25_sm103.cnx64_pw_mlp_resid_fwd.default(
        torch.ones((2, 16, 2, 2)), x_mid0, torch.empty((0, 16, 1, 1)), torch.empty((16, 0, 1, 1))
    )
    assert torch.equal(y_cnx64_mid0, x_mid0)

    # Sub-FP16 weight values (1e-8 -> rounds to 0.0 in FP16 forward, so backward wrt h must also see 0.0 rounded weights)
    h_fp16 = torch.ones((1, 2, 1, 1), dtype=torch.float16, requires_grad=True)
    x_fp16 = torch.zeros((1, 2, 1, 1), dtype=torch.float16, requires_grad=True)
    w1_sub = torch.full((2, 2, 1, 1), 1e-8, dtype=torch.float32, requires_grad=True)
    w2_sub = torch.ones((2, 2, 1, 1), dtype=torch.float32, requires_grad=True)
    y_sub, _ = torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_fwd.default(h_fp16, x_fp16, w1_sub, w2_sub, 1)
    y_sub.float().sum().backward()
    assert h_fp16.grad is not None and h_fp16.grad.abs().max().item() == 0.0

    # 4. [#2992 P2s] Positive-stride overlapping weight view, non-contig _2d_to_4d, deepcopy(G25B1Handle), gelu_mode, BMM shapes, dynamic=True
    w_base1 = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float32)
    w1_ov = w_base1.as_strided((2, 2, 1, 1), (1, 1, 1, 1)).requires_grad_(True)
    w2_ov = w_base1.as_strided((2, 2, 1, 1), (1, 1, 1, 1)).requires_grad_(True)
    h_ov = torch.randn(1, 2, 2, 2, dtype=torch.float32, requires_grad=True)
    x_ov = torch.randn(1, 2, 2, 2, dtype=torch.float32, requires_grad=True)
    _assert_fake_matches_real(torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_bwd.default, (h_ov.detach(), h_ov.detach(), torch.randn(4, 2), w1_ov.detach(), w2_ov.detach(), 1, True, True, True))
    y_ov = G.g25_convnext_pw_mlp_resid(h_ov, x_ov, w1_ov, w2_ov)
    y_ov.sum().backward()
    w1_ov_r = w1_ov.detach().clone().requires_grad_(True)
    w2_ov_r = w2_ov.detach().clone().requires_grad_(True)
    G.convnext_pw_mlp_resid_reference(h_ov.detach(), x_ov.detach(), w1_ov_r, w2_ov_r).sum().backward()
    assert w1_ov.grad is not None and torch.allclose(w1_ov.grad, w1_ov_r.grad, atol=1e-5)
    assert w2_ov.grad is not None and torch.allclose(w2_ov.grad, w2_ov_r.grad, atol=1e-5)

    t2d_big = torch.arange(2 * 4 * 12, dtype=torch.float32).reshape(8, 12)
    t2d_slice = t2d_big[:, :8]
    assert not t2d_slice.is_contiguous()
    for cl_flag in (True, False):
        r4 = G._2d_to_4d(t2d_slice, 2, 8, 2, 2, cl_flag)
        assert torch.equal(r4, t2d_slice.contiguous().view(2, 2, 2, 8).permute(0, 3, 1, 2))

    c_hd = nn.Conv2d(16, 1, kernel_size=1)
    h_orig = G.install_g25b1(c_hd)
    h_second = G.install_g25b1(c_hd)
    assert G.g25b1_status(c_hd)["refs"] == 2
    h_dc = copy.deepcopy(h_orig)
    h_sc = copy.copy(h_orig)
    assert h_orig.uninstall()["refs"] == 1
    assert h_dc.uninstall()["already_released"] is True and G.g25b1_status(c_hd)["refs"] == 1
    assert h_sc.uninstall()["already_released"] is True and G.g25b1_status(c_hd)["refs"] == 1
    assert h_second.uninstall()["refs"] == 0 and G.g25b1_status(c_hd)["installed"] is False

    for bad_fn, bad_args in (
        (torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_fwd.default, (torch.randn(1, 4, 2, 2), torch.randn(1, 4, 2, 2), torch.randn(8, 4, 1, 1), torch.randn(4, 8, 1, 1), 99)),
        (G.chunked_bmm_split_m, (torch.randn(2, 8, 4), torch.randn(3, 4, 2))),
        (G.chunked_bmm_split_m, (torch.randn(2, 8, 4), torch.randn(2, 5, 2))),
        (G.chunked_bmm_split_k, (torch.randn(2, 3, 8), torch.randn(2, 9, 4))),
    ):
        try:
            bad_fn(*bad_args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError from {bad_fn}")

    # SymInt dynamic=True fullgraph compile across changing (B, H, W) shapes -> 0 breaks, 1 graph
    def _dyn_fn(e: torch.Tensor, fg: torch.Tensor, bg: torch.Tensor, xc: torch.Tensor, wc: torch.Tensor, hc: torch.Tensor, w1d: torch.Tensor, w2d: torch.Tensor) -> torch.Tensor:
        return (
            G.s4_proto_aff(e, fg, bg, out_channels_last=True).sum()
            + G.g25_conv1x1_c1(xc, wc, None).sum()
            + G.g25_convnext_pw_mlp_resid(hc, hc, w1d, w2d).sum()
        )

    dynamo.reset()
    du.counters.clear()
    c_dyn = torch.compile(_dyn_fn, backend="eager", fullgraph=True, dynamic=True)
    wc_d = torch.randn(1, 16, 1, 1, requires_grad=True)
    w1_d = torch.randn(64, 32, 1, 1, requires_grad=True)
    w2_d = torch.randn(32, 64, 1, 1, requires_grad=True)
    c_dyn(torch.randn(2, 3, 4, 5, 32, requires_grad=True), torch.randn(2, 32), torch.randn(2, 32), torch.randn(6, 16, 4, 5, requires_grad=True), wc_d, torch.randn(6, 32, 4, 5, requires_grad=True), w1_d, w2_d).backward()
    ug_d1 = _unique_graphs(du)
    c_dyn(torch.randn(5, 4, 7, 9, 32, requires_grad=True), torch.randn(5, 32), torch.randn(5, 32), torch.randn(20, 16, 7, 9, requires_grad=True), wc_d, torch.randn(20, 32, 7, 9, requires_grad=True), w1_d, w2_d).backward()
    ug_d2 = _unique_graphs(du)
    assert int(sum(du.counters["graph_break"].values())) == 0 and ug_d1 == 1 and ug_d2 - ug_d1 == 0
    dynamo.reset()
    RESULTS["v3_regressions"] = True


def test_cpu_v4_aot_eager_mixed_layout_symbolic_expand_and_rounding() -> None:
    import copy

    import torch._dynamo as dynamo

    # 1. [#2997 + #3001 P1-1] aot_eager fullgraph=True + opcheck across BOTH same-layout CL (.sum() expanded dy)
    #    AND mixed-layout (h_CL, x_NCHW) / (h_NCHW, x_CL), with FP32 and CPU BF16 autocast, plus compiled *_reference
    for C in (64, 128):
        for h_cl, x_cl in ((True, True), (True, False), (False, True)):
            mf_h = torch.channels_last if h_cl else torch.contiguous_format
            mf_x = torch.channels_last if x_cl else torch.contiguous_format
            h0 = torch.randn(2, C, 3, 3, dtype=torch.float32).to(memory_format=mf_h).detach().requires_grad_(True)
            x0 = torch.randn(2, C, 3, 3, dtype=torch.float32).to(memory_format=mf_x).detach().requires_grad_(True)
            w1_0 = torch.randn(2 * C, C, 1, 1, dtype=torch.float32).to(memory_format=mf_h).detach().requires_grad_(True)
            w2_0 = torch.randn(C, 2 * C, 1, 1, dtype=torch.float32).to(memory_format=mf_h).detach().requires_grad_(True)
            if C == 64:
                torch.library.opcheck(torch.ops.g25_sm103.cnx64_pw_mlp_resid_fwd.default, (h0, x0, w1_0, w2_0))
            torch.library.opcheck(torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_fwd.default, (h0, x0, w1_0, w2_0, 2))

            for use_ac in (False, True):
                def _f_aot(hh: torch.Tensor, xx: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor) -> torch.Tensor:
                    if use_ac:
                        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                            out = (
                                torch.ops.g25_sm103.cnx64_pw_mlp_resid_fwd.default(hh, xx, a1, a2)
                                if C == 64
                                else G.g25_convnext_pw_mlp_resid(hh, xx, a1, a2)
                            )
                            return out.float().sum()
                    out = (
                        torch.ops.g25_sm103.cnx64_pw_mlp_resid_fwd.default(hh, xx, a1, a2)
                        if C == 64
                        else G.g25_convnext_pw_mlp_resid(hh, xx, a1, a2)
                    )
                    return out.sum()

                dynamo.reset()
                cf = torch.compile(_f_aot, backend="aot_eager", fullgraph=True)
                ins_e = tuple(t.detach().clone().requires_grad_(True) for t in (h0, x0, w1_0, w2_0))
                ins_c = tuple(t.detach().clone().requires_grad_(True) for t in (h0, x0, w1_0, w2_0))
                le = _f_aot(*ins_e)
                lc = cf(*ins_c)
                assert torch.allclose(le, lc, atol=1e-3)
                le.backward()
                lc.backward()
                assert ins_c[1].grad is not None and G._is_cl_4d(ins_c[1].grad) is x_cl
                for te, tc in zip(ins_e, ins_c):
                    assert te.grad is not None and tc.grad is not None and torch.allclose(te.grad, tc.grad, atol=1e-3)

    # Direct fullgraph compile of reference helpers (no data_ptr / _is_zerotensor breaks)
    dynamo.reset()
    cref_cnx = torch.compile(G.convnext_pw_mlp_resid_reference, backend="aot_eager", fullgraph=True)
    cref_c1 = torch.compile(G.conv1x1_c1_reference, backend="aot_eager", fullgraph=True)
    _ = cref_cnx(torch.randn(2, 8, 3, 3), torch.randn(2, 8, 3, 3), torch.randn(16, 8, 1, 1), torch.randn(8, 16, 1, 1))
    _ = cref_c1(torch.randn(2, 8, 3, 3), torch.randn(1, 8, 1, 1), torch.randn(1))

    # 2. [#3001 P1-3 + P2-3] Expanded w1 under dynamic=True + exact 2-axis non-overlapping stride (2, 3, 1, 1)
    def _exp_w_bwd_fn(dy_e: torch.Tensor, hh: torch.Tensor, z_e: torch.Tensor, w1_raw: torch.Tensor, w2_e: torch.Tensor) -> torch.Tensor:
        w1_exp = w1_raw.expand(w2_e.shape[1], -1, -1, -1)
        _, dw1, _ = torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_bwd.default(dy_e, hh, z_e, w1_exp, w2_e, 1, True, True, True)
        return dw1

    dynamo.reset()
    c_exp_bwd = torch.compile(_exp_w_bwd_fn, backend="aot_eager", fullgraph=True, dynamic=True)
    he = torch.randn(2, 3, 2, 2)
    dye = torch.randn(2, 3, 2, 2)
    ze = torch.randn(8, 4)
    w1r = torch.ones(1, 3, 1, 1)
    w2e = torch.randn(3, 4, 1, 1)
    dw1_eager = _exp_w_bwd_fn(dye, he, ze, w1r, w2e)
    dw1_comp = c_exp_bwd(dye, he, ze, w1r, w2e)
    assert dw1_eager.stride() == dw1_comp.stride() == (3, 1, 1, 1) and torch.allclose(dw1_eager, dw1_comp, atol=1e-5)

    # Also test end-to-end fwd+bwd under dynamic=True when leaf parameter/input is expanded
    w1_leaf_e = torch.ones(1, 3, 1, 1).expand(4, -1, -1, -1).detach().requires_grad_(True)
    w1_leaf_c = torch.ones(1, 3, 1, 1).expand(4, -1, -1, -1).detach().requires_grad_(True)
    G.g25_convnext_pw_mlp_resid(he, he, w1_leaf_e, w2e).sum().backward()
    torch.compile(lambda hh, w1x, w2x: G.g25_convnext_pw_mlp_resid(hh, hh, w1x, w2x).sum(), backend="aot_eager", fullgraph=True, dynamic=True)(
        he, w1_leaf_c, w2e
    ).backward()
    assert w1_leaf_e.grad is not None and w1_leaf_c.grad is not None
    assert w1_leaf_e.grad.stride() == w1_leaf_c.grad.stride() == (3, 1, 1, 1) and torch.allclose(w1_leaf_e.grad, w1_leaf_c.grad, atol=1e-5)

    # Exact 2-axis non-overlapping stride (2, 2, 1, 1) with stride (2, 3, 1, 1) visits {0, 2, 3, 5}
    buf6 = torch.arange(6, dtype=torch.float32)
    w_non_ov = buf6.as_strided((2, 2, 1, 1), (2, 3, 1, 1))
    assert G._has_overlapping_or_nonpositive_stride(w_non_ov) is False
    dw_matched = G._match_1x1_weight_grad(torch.ones((2, 2), dtype=torch.float32), w_non_ov)
    assert dw_matched.stride() == (2, 3, 1, 1)
    _assert_fake_matches_real(
        torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_bwd.default,
        (torch.randn(1, 2, 2, 2), torch.randn(1, 2, 2, 2), torch.randn(4, 2), w_non_ov, w_non_ov, 1, True, True, True),
    )

    # 3. [#3001 P1-4] cnx64 fallback fwd-vs-bwd weight-rounding consistency + cnx_wide direct FP64 dy bwd
    h_64_r = torch.full((1, 2, 1, 1), 10000.0, dtype=torch.float16, requires_grad=True)
    x_64_r = torch.zeros((1, 2, 1, 1), dtype=torch.float16, requires_grad=True)
    w1_64_r = torch.full((2, 2, 1, 1), 1e-8, dtype=torch.float32, requires_grad=True)
    w2_64_r = torch.full((2, 2, 1, 1), 10000.0, dtype=torch.float32, requires_grad=True)
    y_64_r = torch.ops.g25_sm103.cnx64_pw_mlp_resid_fwd.default(h_64_r, x_64_r, w1_64_r, w2_64_r)
    assert y_64_r.float().abs().max().item() == 0.0
    y_64_r.float().sum().backward()
    assert h_64_r.grad is not None and h_64_r.grad.float().abs().max().item() == 0.0
    assert w2_64_r.grad is not None and w2_64_r.grad.abs().max().item() == 0.0

    dh_w64, _, _ = torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_bwd.default(
        torch.ones((1, 2, 1, 1), dtype=torch.float64),
        torch.ones((1, 2, 1, 1), dtype=torch.float16),
        torch.zeros((1, 2), dtype=torch.float16),
        torch.full((2, 2, 1, 1), 1e-8, dtype=torch.float32),
        torch.ones((2, 2, 1, 1), dtype=torch.float32),
        1,
        True,
        True,
        True,
    )
    assert dh_w64.float().abs().max().item() == 0.0

    # 4. [#3001 P2-2, P2-4, P2-5] Mixed-device autocast ValueError (no RecursionError), _cos(zeros, ones), deepcopy(handle).report
    with torch.amp.autocast("cpu", dtype=torch.bfloat16), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=False):
        try:
            torch.ops.g25_sm103.conv1x1_c1_fwd.default(torch.randn(1, 4, 2, 2), torch.randn(1, 4, 1, 1, device="meta"), None)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError on mixed-device conv1x1_c1_fwd under autocast")

    assert _cos(torch.zeros(4), torch.zeros(4)) == 1.0
    assert _cos(torch.zeros(4), torch.ones(4)) == 0.0
    assert _cos(torch.ones(4), torch.zeros(4)) == 0.0

    m_rep = nn.Conv2d(16, 1, kernel_size=1)
    h_rep = G.install_g25b1(m_rep)
    h_rep_dc = copy.deepcopy(h_rep)
    h_rep_dc.report["opts"]["enable_proto_bmm"] = False
    assert h_rep.report["opts"]["enable_proto_bmm"] is True
    assert G.g25b1_status(m_rep)["report"]["opts"]["enable_proto_bmm"] is True
    h_rep.uninstall()
    dynamo.reset()
    RESULTS["v4_regressions"] = True


def test_cpu_json_stamp_integrity() -> None:
    if not DEFAULT_BENCH_JSON.exists():
        return
    d = json.loads(DEFAULT_BENCH_JSON.read_text())
    cur = G.files_sha256()
    secs = {k: v for k, v in d.items() if isinstance(v, dict) and k != "summary"}
    stale = sorted(k for k, v in secs.items() if v.get("files_sha256") != cur)
    assert stale == [], f"Stale bench JSON sections: {stale}"
    assert d.get("summary", {}).get("pass") is True
    assert d.get("summary", {}).get("stale_sections") == []


# =============================================================================
# 2. GB300 GPU Parity, Opcheck, Autocast, & Compiled Region A/B
# =============================================================================


def _cuda_ms(fn: Any, *, warmup: int = 4, reps: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts: list[float] = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return float(statistics.median(ts))


def gpu_proto_bmm_parity_and_speed() -> dict[str, Any]:
    from second_opt.vos.models import DecoderIterCorr2Pass, DualPathS4PromptSkip

    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=dev).manual_seed(25)
    out: dict[str, Any] = {}

    # 1. Direct s4_proto_aff opcheck + parity across C in {32, 64, 128}, layouts, dtypes, and partial requires_grad
    torch.library.opcheck(
        torch.ops.g25_sm103.s4_proto_aff_fwd.default,
        (
            torch.randn(2, 2, 8, 8, 64, device=dev, dtype=torch.bfloat16, requires_grad=True),
            F.normalize(torch.randn(2, 64, device=dev, dtype=torch.float32), dim=-1).requires_grad_(True),
            F.normalize(torch.randn(2, 64, device=dev, dtype=torch.float32), dim=-1).requires_grad_(True),
            True,
            1,
        ),
    )

    gen_nd = torch.Generator(device=dev).manual_seed(250)
    op_cases: dict[str, Any] = {}
    for name, B, T, H, W, C, dt, cl, req in (
        ("bf16_cl_c64_256x256_T4", 2, 4, 256, 256, 64, torch.bfloat16, True, (True, True, True)),
        ("bf16_nchw_c32_portrait", 2, 3, 24, 40, 32, torch.bfloat16, False, (True, True, True)),
        ("fp16_cl_c128_T1", 2, 1, 32, 24, 128, torch.float16, True, (True, False, True)),
        ("fp32_cl_c64", 1, 2, 32, 32, 64, torch.float32, True, (False, True, False)),
        ("fp64_fallback", 1, 2, 8, 8, 64, torch.float64, True, (True, True, True)),
        ("bf16_nchw_c64_nondiv16_5x13", 2, 3, 5, 13, 64, torch.bfloat16, False, (True, True, True)),
        ("bf16_nchw_c128_nondiv16_7x11", 2, 3, 7, 11, 128, torch.bfloat16, False, (True, True, True)),
    ):
        g_cur = gen_nd if "nondiv16" in name else gen
        e0 = torch.randn(B, T, H, W, C, device=dev, generator=g_cur, dtype=dt)
        fg0 = F.normalize(torch.randn(B, C, device=dev, generator=g_cur, dtype=torch.float64 if dt == torch.float64 else torch.float32), dim=-1)
        bg0 = F.normalize(torch.randn(B, C, device=dev, generator=g_cur, dtype=torch.float64 if dt == torch.float64 else torch.float32), dim=-1)
        dy = torch.empty((B * T, 3, H, W), device=dev, dtype=dt, memory_format=torch.channels_last if cl else torch.contiguous_format).normal_(generator=g_cur)

        ea, fa, ba = e0.clone().requires_grad_(req[0]), fg0.clone().requires_grad_(req[1]), bg0.clone().requires_grad_(req[2])
        ya = G.s4_proto_aff(ea, fa, ba, out_channels_last=cl, out_dtype=dt)
        assert ya.stride() == dy.stride()
        if any(req):
            (ya.float() * dy.float()).sum().backward()

        eb, fb, bb = e0.clone().requires_grad_(req[0]), fg0.clone().requires_grad_(req[1]), bg0.clone().requires_grad_(req[2])
        yb = G.s4_proto_aff_reference(eb, fb, bb, out_channels_last=cl, out_dtype=dt)
        if any(req):
            (yb.float() * dy.float()).sum().backward()

        rec = {
            "y_rel_l2": _rel(ya, yb),
            "de_rel_l2": _rel(ea.grad, eb.grad) if req[0] else 0.0,
            "dfg_rel_l2": _rel(fa.grad, fb.grad) if req[1] else 0.0,
            "dbg_rel_l2": _rel(ba.grad, bb.grad) if req[2] else 0.0,
            "stride_match": ya.stride() == yb.stride(),
        }
        rec["pass"] = bool(rec["stride_match"] and max(rec["y_rel_l2"], rec["de_rel_l2"], rec["dfg_rel_l2"], rec["dbg_rel_l2"]) < 5e-3)
        op_cases[name] = rec
    out["s4_proto_aff_cases"] = op_cases

    # 2. DualPathS4PromptSkip & DecoderIterCorr2Pass(fast_v2=True) compiled parity + 1024:16 speedup
    mod_s4 = DualPathS4PromptSkip(c4=128, sim_dim=64).to(device=dev, memory_format=torch.channels_last)
    nn.init.normal_(mod_s4.aff_fuse[1].weight, std=0.02)
    f_s4_0 = torch.randn(32, 128, 256, 256, device=dev, generator=gen, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    pm_0 = (torch.rand(2, 1, 1024, 1024, device=dev, generator=gen) > 0.5).to(torch.bfloat16)
    dy_s4 = torch.randn_like(f_s4_0)

    def _run_s4(mod: nn.Module) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        mod.zero_grad(set_to_none=True)
        x = f_s4_0.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = mod(x, pm_0, 2, 16)
        (y.float() * dy_s4.float()).sum().backward()
        return y.detach(), x.grad.detach(), {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}

    y_u, dx_u, dw_u = _run_s4(mod_s4)
    c_base = torch.compile(mod_s4, fullgraph=True)
    ms_s4_base = _cuda_ms(lambda: _run_s4(c_base), warmup=3, reps=6)

    with G.install_g25b1(mod_s4):
        y_p, dx_p, dw_p = _run_s4(mod_s4)
        c_g25 = torch.compile(mod_s4, fullgraph=True)
        ms_s4_g25 = _cuda_ms(lambda: _run_s4(c_g25), warmup=3, reps=6)

    s4_dw_max = max(_rel(dw_p[k], dw_u[k]) for k in dw_u)
    out["s4_module_1024_t16"] = {
        "y_rel_l2": _rel(y_p, y_u),
        "dx_rel_l2": _rel(dx_p, dx_u),
        "dw_max_rel_l2": s4_dw_max,
        "ms_compiled_base": round(ms_s4_base, 3),
        "ms_compiled_g25": round(ms_s4_g25, 3),
        "pass": bool(max(_rel(y_p, y_u), _rel(dx_p, dx_u), s4_dw_max) < 5e-3 and ms_s4_g25 < ms_s4_base),
    }
    del mod_s4, f_s4_0, dy_s4, y_u, y_p, dx_u, dx_p

    # DecoderIterCorr2Pass(fast_v2=True) parity (T=16, T=1, prompt_mask=None) + compiled 1024:16 speedup
    mod_ic = DecoderIterCorr2Pass(d4=128, c_corr=64, radius=2, fast_v2=True).to(device=dev, memory_format=torch.channels_last)
    nn.init.normal_(mod_ic.iter_fb_s4[2].weight, std=0.02)  # un-zero residual proj so full backward flows through sims4 & proto_dyn_sum
    ic_cases: dict[str, Any] = {}
    for cname, B, T, H4, W4, has_pm in (("1024_t16", 2, 16, 256, 256, True), ("t1_portrait", 2, 1, 48, 64, True), ("no_prompt", 2, 4, 64, 64, False)):
        f0 = torch.randn(B * T, 128, H4, W4, device=dev, generator=gen, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        pm = (torch.rand(B, 1, H4 * 4, W4 * 4, device=dev, generator=gen) > 0.5).to(torch.bfloat16) if has_pm else None
        occ = torch.randn(B, T, device=dev, generator=gen, dtype=torch.bfloat16)
        g0 = torch.randn_like(f0)
        gl1 = torch.randn(B, T, 1, H4, W4, device=dev, generator=gen, dtype=torch.bfloat16)
        gu1 = torch.randn(B, T, 1, H4, W4, device=dev, generator=gen, dtype=torch.bfloat16)

        def _run_ic(fn: Any) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
            mod_ic.zero_grad(set_to_none=True)
            x = f0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y, l1, u1 = fn(x, pm, occ, B=B, T=T)
            assert l1.shape == (B, T, 1, H4, W4) and u1.shape == (B, T, 1, H4, W4), (l1.shape, u1.shape)
            ((y.float() * g0.float()).sum() + (l1.float() * gl1.float()).sum() * 0.25 + (u1.float() * gu1.float()).sum() * 0.15).backward()
            return y.detach(), x.grad.detach(), {n: p.grad.detach().clone() for n, p in mod_ic.named_parameters() if p.grad is not None}

        yu, dxu, dwu = _run_ic(mod_ic)
        with G.install_g25b1(mod_ic, enable_proto_bmm=True, enable_conv1x1_c1=False, enable_convnext_pw=False):
            yp_bmm, dxp_bmm, dwp_bmm = _run_ic(mod_ic)
        with G.install_g25b1(mod_ic):
            yp, dxp, dwp = _run_ic(mod_ic)
        dwm_bmm = max(_rel(dwp_bmm[k], dwu[k]) for k in dwu)
        dwm_full = max(_rel(dwp[k], dwu[k]) for k in dwu)
        dw_cos_full = min(_cos(dwp[k], dwu[k]) for k in dwu)
        rec_ic: dict[str, Any] = {
            "proto_bmm_only_vs_unpatched": {
                "y_rel_l2": _rel(yp_bmm, yu),
                "dx_rel_l2": _rel(dxp_bmm, dxu),
                "dw_max_rel_l2": dwm_bmm,
            },
            "full_g25_4ops_cascaded_vs_bf16_unpatched": {
                "y_rel_l2": _rel(yp, yu),
                "dx_rel_l2": _rel(dxp, dxu),
                "dw_max_rel_l2": dwm_full,
                "dw_min_cos": dw_cos_full,
                "note": "4 cascaded ops (iter_corr BMM + pass1_mask_head + unc_head[1] FP32-weight conv1x1_c1 + iter_fb_s4 ConvNeXt)",
            },
        }
        # Rank #2A.1b isolated BMM op gated at strict < 5e-3; 4-op cascaded compound module gated at y/dx < 5e-3, dw < 1.5e-2 & cos > 0.9998
        parity_ok = bool(
            max(_rel(yp_bmm, yu), _rel(dxp_bmm, dxu), dwm_bmm) < 5e-3
            and max(_rel(yp, yu), _rel(dxp, dxu)) < 5e-3
            and dwm_full < 1.5e-2
            and dw_cos_full > 0.9998
        )
        if cname == "1024_t16":
            cb = torch.compile(mod_ic, fullgraph=True)
            ms_b = _cuda_ms(lambda: _run_ic(cb), warmup=3, reps=5)
            with G.install_g25b1(mod_ic):
                cg = torch.compile(mod_ic, fullgraph=True)
                ms_g = _cuda_ms(lambda: _run_ic(cg), warmup=3, reps=5)
            rec_ic["ms_compiled_base"] = round(ms_b, 3)
            rec_ic["ms_compiled_g25"] = round(ms_g, 3)
            rec_ic["pass"] = bool(parity_ok and ms_g < ms_b)
        else:
            rec_ic["pass"] = parity_ok
        ic_cases[cname] = rec_ic
        del f0, g0, gl1, gu1, yu, yp_bmm, yp, dxu, dxp_bmm, dxp

    out["iter_corr_cases"] = ic_cases
    out["pass"] = bool(
        all(v["pass"] for v in op_cases.values())
        and out["s4_module_1024_t16"]["pass"]
        and all(v["pass"] for v in ic_cases.values())
    )
    torch.cuda.empty_cache()
    return out


def gpu_conv1x1_c1_parity_and_speed() -> dict[str, Any]:
    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=dev).manual_seed(31)
    out: dict[str, Any] = {}

    # opcheck on C=48 channels_last
    x_oc = torch.randn(2, 48, 8, 8, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    w_oc = torch.randn(1, 48, 1, 1, device=dev, dtype=torch.float32).to(memory_format=torch.channels_last).requires_grad_(True)
    b_oc = torch.randn(1, device=dev, dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(torch.ops.g25_sm103.conv1x1_c1_fwd.default, (x_oc, w_oc, b_oc))

    # Direct AutocastCUDA dispatch + inference_mode check
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xf = torch.randn(2, 48, 8, 8, device=dev, dtype=torch.float32, requires_grad=True)
        wf = torch.randn(1, 48, 1, 1, device=dev, dtype=torch.float32, requires_grad=True)
        yf = torch.ops.g25_sm103.conv1x1_c1_fwd.default(xf, wf, None)
        assert yf.dtype == torch.bfloat16
        yf.float().sum().backward()
        assert xf.grad is not None and xf.grad.dtype == torch.float32 and wf.grad is not None and wf.grad.dtype == torch.float32
    with torch.inference_mode():
        _ = G.g25_conv1x1_c1(x_oc.detach(), w_oc.detach(), b_oc.detach())

    cases: dict[str, Any] = {}
    for C, H, W, cl, hb, dt in (
        (1, 16, 16, True, True, torch.bfloat16),
        (1, 16, 16, False, False, torch.bfloat16),
        (17, 15, 19, True, True, torch.bfloat16),
        (32, 32, 32, False, True, torch.float16),
        (48, 64, 64, True, True, torch.bfloat16),
        (48, 32, 32, True, True, torch.float32),
        (48, 1, 1, True, True, torch.bfloat16),
        (64, 32, 24, True, False, torch.bfloat16),
        (96, 20, 28, True, True, torch.bfloat16),
        (128, 16, 16, False, True, torch.bfloat16),
        (129, 5, 13, False, True, torch.bfloat16),
        (192, 12, 16, True, True, torch.float16),
        (256, 16, 16, True, False, torch.bfloat16),
    ):
        mf = torch.channels_last if cl else torch.contiguous_format
        nbatch = 32 if (H == 1 and W == 1) else 3
        conv = nn.Conv2d(C, 1, kernel_size=1, bias=hb, device=dev, dtype=torch.float32).to(memory_format=mf)
        x0 = torch.randn(nbatch, C, H, W, device=dev, generator=gen, dtype=dt).to(memory_format=mf)
        dy = torch.empty((nbatch, 1, H, W), device=dev, dtype=dt, memory_format=mf).normal_(generator=gen)

        xa = x0.clone().requires_grad_(True)
        wa = conv.weight.detach().clone().requires_grad_(True)
        ba = conv.bias.detach().clone().requires_grad_(True) if hb else None
        ya = G.conv1x1_c1_reference(xa, wa, ba)
        (ya.float() * dy.float()).sum().backward()
        dwa = wa.grad.detach().clone()
        dba = ba.grad.detach().clone() if hb else None

        with G.install_g25b1(conv):
            conv.zero_grad(set_to_none=True)
            xb = x0.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=dt):
                yb = conv(input=xb) if (C == 48 and hb) else conv(xb)
            (yb.float() * dy.float()).sum().backward()
            dwb = conv.weight.grad.detach().clone()
            dbb = conv.bias.grad.detach().clone() if hb else None

        key = f"C{C}_{H}x{W}_{'cl' if cl else 'nchw'}_{'b' if hb else 'nb'}_{str(dt)[6:]}"
        rec = {
            "y_rel_l2": _rel(yb, ya),
            "dx_rel_l2": _rel(xb.grad, xa.grad),
            "dw_rel_l2": _rel(dwb, dwa),
            "db_rel_l2": _rel(dbb, dba) if hb else 0.0,
            "dw_stride_match": dwb.stride() == conv.weight.stride(),
            "y_stride_match": yb.stride() == dy.stride(),
        }
        rec["pass"] = bool(
            rec["dw_stride_match"]
            and rec["y_stride_match"]
            and max(rec["y_rel_l2"], rec["dx_rel_l2"], rec["dw_rel_l2"], rec["db_rel_l2"]) < 5e-3
        )
        cases[key] = rec

    # [P1-2] GPU ZeroTensor + lazy _neg_view materialization smoke across all 4 Triton kernel families
    zt_g_x = torch._efficientzerotensor((2, 48, 8, 8), device=dev, dtype=torch.bfloat16)
    neg_g_w = torch._neg_view(torch.ones(1, 48, 1, 1, device=dev, dtype=torch.float32))
    neg_g_b = torch._neg_view(torch.tensor([1.25], device=dev, dtype=torch.float32))
    assert torch._is_zerotensor(zt_g_x) and zt_g_x.data_ptr() == 0 and neg_g_w.is_neg() and neg_g_b.is_neg()
    y_zt_g = G.g25_conv1x1_c1(zt_g_x, neg_g_w, neg_g_b)
    assert torch.isfinite(y_zt_g).all() and torch.allclose(y_zt_g.float(), torch.full_like(y_zt_g.float(), -1.25))
    neg_g_x = torch._neg_view(torch.ones(2, 48, 8, 8, device=dev, dtype=torch.bfloat16))
    assert neg_g_x.is_neg() and torch.allclose(G.g25_conv1x1_c1(neg_g_x, neg_g_w, neg_g_b).float(), torch.full_like(y_zt_g.float(), 46.75))
    zt_g_e = torch._efficientzerotensor((2, 2, 8, 8, 64), device=dev, dtype=torch.bfloat16)
    y_s4_g = G.s4_proto_aff(zt_g_e, torch._neg_view(torch.ones(2, 64, device=dev)), torch._neg_view(torch.ones(2, 64, device=dev)))
    assert torch.isfinite(y_s4_g).all() and y_s4_g.float().abs().max().item() == 0.0
    for c_zt in (64, 128):
        zt_h_g = torch._efficientzerotensor((2, c_zt, 8, 8), device=dev, dtype=torch.bfloat16)
        neg_x_g = torch._neg_view(torch.full((2, c_zt, 8, 8), 2.0, device=dev, dtype=torch.bfloat16))
        y_cnx_g = G.g25_convnext_pw_mlp_resid(
            zt_h_g,
            neg_x_g,
            torch._neg_view(torch.ones(2 * c_zt, c_zt, 1, 1, device=dev, dtype=torch.bfloat16)),
            torch._neg_view(torch.ones(c_zt, 2 * c_zt, 1, 1, device=dev, dtype=torch.bfloat16)),
        )
        assert torch.isfinite(y_cnx_g).all() and torch.allclose(y_cnx_g.float(), torch.full_like(y_cnx_g.float(), -2.0))

    # Production [32, 48, 512, 512] NHWC compiled speedup check
    conv48 = nn.Conv2d(48, 1, kernel_size=1, bias=True, device=dev, dtype=torch.float32).to(memory_format=torch.channels_last)
    x512 = torch.randn(32, 48, 512, 512, device=dev, generator=gen, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    dy512 = torch.empty((32, 1, 512, 512), device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last).normal_(generator=gen)

    def _step48(fn: Any) -> None:
        conv48.zero_grad(set_to_none=True)
        x = x512.detach().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = fn(x)
        y.backward(dy512)

    cb = torch.compile(conv48, fullgraph=True)
    ms_base = _cuda_ms(lambda: _step48(cb), warmup=3, reps=8)
    with G.install_g25b1(conv48):
        cg = torch.compile(conv48, fullgraph=True)
        ms_g25 = _cuda_ms(lambda: _step48(cg), warmup=3, reps=8)

    out["cases"] = cases
    out["mask_head_s2_512_ab"] = {
        "ms_compiled_base": round(ms_base, 3),
        "ms_compiled_g25": round(ms_g25, 3),
        "speedup_x": round(ms_base / max(ms_g25, 1e-6), 2),
        "pass": bool(ms_g25 < ms_base),
    }
    out["pass"] = bool(all(v["pass"] for v in cases.values()) and out["mask_head_s2_512_ab"]["pass"])
    del x512, dy512
    torch.cuda.empty_cache()
    return out


def gpu_convnext_pw_parity_and_speed() -> dict[str, Any]:
    from second_opt.vos.models import ConvNeXtBlock2D

    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=dev).manual_seed(43)
    out: dict[str, Any] = {}

    # [P1-3] GPU 0-byte allocation regression check on _2d_to_4d, _canon_contig, _match_4d_layout fast paths
    t2d_mem = torch.randn(4 * 128 * 128, 64, device=dev, dtype=torch.bfloat16)
    t4d_cl = torch.empty((4, 64, 128, 128), device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last).normal_()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    m0_bytes = torch.cuda.memory_allocated()
    _v1 = G._2d_to_4d(t2d_mem, 4, 64, 128, 128, True)
    _v2 = G._canon_contig(t2d_mem)
    _v3 = G._match_4d_layout(t4d_cl, True)
    torch.cuda.synchronize()
    zero_alloc_bytes = int(torch.cuda.max_memory_allocated() - m0_bytes)
    assert zero_alloc_bytes == 0 and _v1.data_ptr() == t2d_mem.data_ptr() and _v2.data_ptr() == t2d_mem.data_ptr() and _v3.data_ptr() == t4d_cl.data_ptr()
    out["layout_fastpath_alloc_bytes"] = zero_alloc_bytes
    del t2d_mem, t4d_cl, _v1, _v2, _v3

    # opcheck on both cnx64 and cnx_wide custom ops
    for C, op in ((64, torch.ops.g25_sm103.cnx64_pw_mlp_resid_fwd.default), (128, torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_fwd.default)):
        h_o = (torch.randn(2, C, 8, 8, device=dev, dtype=torch.bfloat16) * 0.5).to(memory_format=torch.channels_last).requires_grad_(True)
        x_o = (torch.randn(2, C, 8, 8, device=dev, dtype=torch.bfloat16) * 0.5).to(memory_format=torch.channels_last).requires_grad_(True)
        w1_o = (torch.randn(2 * C, C, 1, 1, device=dev, dtype=torch.bfloat16) * 0.1).to(memory_format=torch.channels_last).requires_grad_(True)
        w2_o = (torch.randn(C, 2 * C, 1, 1, device=dev, dtype=torch.bfloat16) * 0.1).to(memory_format=torch.channels_last).requires_grad_(True)
        args_o = (h_o, x_o, w1_o, w2_o) if C == 64 else (h_o, x_o, w1_o, w2_o, 1)
        torch.library.opcheck(op, args_o)

    cases: dict[str, Any] = {}
    for name, N, C, H, W, cl, approx, dt, req in (
        ("c32_small_noprefetch", 2, 32, 8, 8, True, "none", torch.bfloat16, (True, True, True, True)),
        ("c64_prefetch_cl", 4, 64, 128, 128, True, "none", torch.bfloat16, (True, True, True, True)),
        ("c64_unaligned_7x9", 1, 64, 7, 9, True, "none", torch.bfloat16, (True, True, True, True)),
        ("c64_tanh_wide_path", 2, 64, 16, 16, False, "tanh", torch.float16, (True, False, True, False)),
        ("c128_cl_bf16", 2, 128, 128, 128, True, "none", torch.bfloat16, (True, True, True, True)),
        ("c128_nchw_fp16", 2, 128, 32, 24, False, "tanh", torch.float16, (False, True, False, True)),
        ("c256_cl_128", 2, 256, 64, 64, True, "none", torch.bfloat16, (True, True, True, True)),
    ):
        mf = torch.channels_last if cl else torch.contiguous_format
        h0 = (torch.randn(N, C, H, W, device=dev, generator=gen, dtype=dt) * 0.5).to(memory_format=mf)
        x0 = (torch.randn(N, C, H, W, device=dev, generator=gen, dtype=dt) * 0.5).to(memory_format=mf)
        w1_0 = (torch.randn(2 * C, C, 1, 1, device=dev, generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(C))).to(memory_format=mf)
        w2_0 = (torch.randn(C, 2 * C, 1, 1, device=dev, generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(2 * C))).to(memory_format=mf)
        dy = torch.empty((N, C, H, W), device=dev, dtype=dt, memory_format=mf).normal_(generator=gen)

        ha, xa = h0.clone().requires_grad_(req[0]), x0.clone().requires_grad_(req[1])
        w1a, w2a = w1_0.clone().requires_grad_(req[2]), w2_0.clone().requires_grad_(req[3])
        with torch.amp.autocast("cuda", dtype=dt):
            ya = G.g25_convnext_pw_mlp_resid(ha, xa, w1a, w2a, gelu_approximate=approx)
        (ya.float() * dy.float()).sum().backward()

        hb, xb = h0.clone().requires_grad_(req[0]), x0.clone().requires_grad_(req[1])
        w1b, w2b = w1_0.clone().requires_grad_(req[2]), w2_0.clone().requires_grad_(req[3])
        yb = G.convnext_pw_mlp_resid_reference(hb, xb, w1b.to(dt), w2b.to(dt), gelu_approximate=approx)
        (yb.float() * dy.float()).sum().backward()

        rec = {
            "y_rel_l2": _rel(ya, yb),
            "dh_rel_l2": _rel(ha.grad, hb.grad) if req[0] else 0.0,
            "dx_rel_l2": _rel(xa.grad, xb.grad) if req[1] else 0.0,
            "dw1_rel_l2": _rel(w1a.grad, w1b.grad) if req[2] else 0.0,
            "dw2_rel_l2": _rel(w2a.grad, w2b.grad) if req[3] else 0.0,
            "dw1_stride_match": (not req[2]) or (w1a.grad.stride() == w1_0.stride()),
            "dw2_stride_match": (not req[3]) or (w2a.grad.stride() == w2_0.stride()),
            "y_stride_match": ya.stride() == dy.stride(),
        }
        rec["pass"] = bool(
            rec["dw1_stride_match"]
            and rec["dw2_stride_match"]
            and rec["y_stride_match"]
            and max(rec["y_rel_l2"], rec["dh_rel_l2"], rec["dx_rel_l2"], rec["dw1_rel_l2"], rec["dw2_rel_l2"]) < 5e-3
        )
        cases[name] = rec
    out["cases"] = cases

    # Real compiled ConvNeXtBlock2D A/B on [32, 64, 512, 512] and [32, 128, 256, 256]
    block_ab: dict[str, Any] = {}
    for btag, C, H, W in (("stem_512_c64", 64, 512, 512), ("s4_256_c128", 128, 256, 256), ("s8_128_c256", 256, 128, 128)):
        blk = ConvNeXtBlock2D(dim=C).to(device=dev, memory_format=torch.channels_last)
        xb0 = torch.randn(32, C, H, W, device=dev, generator=gen, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        dyb = torch.randn_like(xb0)

        def _bstep(fn: Any) -> None:
            blk.zero_grad(set_to_none=True)
            x = xb0.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = fn(x)
            y.backward(dyb)

        cb = torch.compile(blk, fullgraph=True)
        ms_b = _cuda_ms(lambda: _bstep(cb), warmup=3, reps=6)
        with G.install_g25b1(blk):
            cg = torch.compile(blk, fullgraph=True)
            ms_g = _cuda_ms(lambda: _bstep(cg), warmup=3, reps=6)
        block_ab[btag] = {
            "ms_compiled_base": round(ms_b, 3),
            "ms_compiled_g25": round(ms_g, 3),
            "saved_ms": round(ms_b - ms_g, 3),
            "pass": bool(ms_g < ms_b),
        }
        del blk, xb0, dyb
        torch.cuda.empty_cache()

    out["block_compiled_ab"] = block_ab
    out["pass"] = bool(all(v["pass"] for v in cases.values()) and all(v["pass"] for v in block_ab.values()))
    return out


def gpu_compiled_stem_decoder_region_ab() -> dict[str, Any]:
    """Compiled fullgraph=True A/B on the real 400M H4-K4 `stem` and `decoder` regions at 1024:16 mbs=2."""
    import torch._dynamo as dynamo
    import torch._dynamo.utils as du

    from gb300_speedup_lab.walnut_h4k4_lab import g23_mxfp8_m_align_sm103 as G23A

    dev = torch.device("cuda", torch.cuda.current_device())
    tr = G23A.Trainer23A(G23A.Trainer23ACfg(img=1024, T=16, mbs=2, ga=1, precision="bf16_fp8sdpa", compile_regions=False), dev)
    try:
        # Capture real stem & decoder inputs from one eager forward
        cap: dict[str, Any] = {}
        b = G23A.make_batch(2, 16, 1024, dev, 77)

        from torch.utils._pytree import tree_leaves, tree_map

        def _cap_hook(tag: str):
            def _h(_m: Any, a: tuple[Any, ...], kw: dict[str, Any]) -> None:
                if tag not in cap:
                    cap[tag] = (
                        tree_map(lambda t: t.detach().clone() if isinstance(t, torch.Tensor) else t, a),
                        tree_map(lambda t: t.detach().clone() if isinstance(t, torch.Tensor) else t, kw),
                    )

            return _h

        h_st = tr.model.stem.register_forward_pre_hook(_cap_hook("stem"), with_kwargs=True)
        h_dc = tr.model.decoder.register_forward_pre_hook(_cap_hook("decoder"), with_kwargs=True)
        try:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = tr.model(b["frames"], b["prompt"], return_aux=True)
        finally:
            h_st.remove()
            h_dc.remove()
        del b
        torch.cuda.empty_cache()

        out: dict[str, Any] = {}
        for rname, mod in (("stem", tr.model.stem), ("decoder", tr.model.decoder)):
            a0, kw0 = cap[rname]
            gen = torch.Generator(device=dev).manual_seed(91)
            g_cache: list[torch.Tensor] = []

            def _grad_outs(res: Any) -> list[torch.Tensor]:
                return [t for t in tree_leaves(res) if isinstance(t, torch.Tensor) and t.is_floating_point() and t.requires_grad]

            def _prep_in(obj: Any, *, clone: bool) -> Any:
                def _f(t: Any) -> Any:
                    if not isinstance(t, torch.Tensor):
                        return t
                    z = t.detach().clone() if clone else t.detach()
                    return z.requires_grad_(z.is_floating_point())

                return tree_map(_f, obj)

            def _eval_once(fn: Any) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, torch.Tensor]]:
                mod.zero_grad(set_to_none=True)
                aa = _prep_in(a0, clone=True)
                kk = _prep_in(kw0, clone=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    res = fn(*aa, **kk)
                outs = _grad_outs(res)
                assert len(outs) > 0, f"No differentiable tensor outputs from {rname}"
                if not g_cache:
                    for t in outs:
                        mf = torch.channels_last if (t.ndim == 4 and t.is_contiguous(memory_format=torch.channels_last)) else torch.contiguous_format
                        g_cache.append(torch.empty(t.shape, device=dev, dtype=t.dtype, memory_format=mf).normal_(generator=gen))
                assert [t.shape for t in outs] == [g.shape for g in g_cache]
                torch.autograd.backward(outs, g_cache)
                igrads = [t.grad.detach().clone() for t in tree_leaves((aa, kk)) if isinstance(t, torch.Tensor) and t.grad is not None]
                pgrads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
                return [t.detach().clone() for t in outs], igrads, pgrads

            # Eager FP32/BF16 reference + Compiled baseline
            dynamo.reset()
            du.counters.clear()
            c_base = torch.compile(mod, fullgraph=True)
            yo_b, ig_b, pg_b = _eval_once(c_base)
            gb_base = int(sum(du.counters["graph_break"].values()))

            def _t_step(fn: Any) -> None:
                mod.zero_grad(set_to_none=True)
                aa = _prep_in(a0, clone=False)
                kk = _prep_in(kw0, clone=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    res = fn(*aa, **kk)
                outs = _grad_outs(res)
                torch.autograd.backward(outs, g_cache)

            ms_base = _cuda_ms(lambda: _t_step(c_base), warmup=2, reps=5)
            torch.cuda.reset_peak_memory_stats()
            base_alloc = torch.cuda.memory_allocated()
            _t_step(c_base)
            torch.cuda.synchronize()
            mem_base = (torch.cuda.max_memory_allocated() - base_alloc) / 2**30

            # Compiled G25-B1
            with G.install_g25b1(mod) as h_reg:
                dynamo.reset()
                du.counters.clear()
                c_g25 = torch.compile(mod, fullgraph=True)
                yo_g, ig_g, pg_g = _eval_once(c_g25)
                gb_g25 = int(sum(du.counters["graph_break"].values()))
                ms_g25 = _cuda_ms(lambda: _t_step(c_g25), warmup=2, reps=5)
                torch.cuda.reset_peak_memory_stats()
                base_alloc2 = torch.cuda.memory_allocated()
                _t_step(c_g25)
                torch.cuda.synchronize()
                mem_g25 = (torch.cuda.max_memory_allocated() - base_alloc2) / 2**30
                rep = dict(h_reg.report)

            y_rel = max(_rel(a, b_) for a, b_ in zip(yo_g, yo_b))
            y_cos = min(_cos(a, b_) for a, b_ in zip(yo_g, yo_b))
            ig_rel = max((_rel(a, b_) for a, b_ in zip(ig_g, ig_b)), default=0.0)
            ig_cos = min((_cos(a, b_) for a, b_ in zip(ig_g, ig_b)), default=1.0)
            pg_rel = max((_rel(pg_g[k], pg_b[k]) for k in pg_b), default=0.0)
            pg_cos = min((_cos(pg_g[k], pg_b[k]) for k in pg_b), default=1.0)
            # stem (2 ops) gated at strict < 5e-3; full 25-layer decoder (7 cascaded ops incl. FP32-weight mask_head_s2 vs BF16-cast base) gated at < 1.5e-2 & cos > 0.9998
            rel_cap = 5e-3 if rname == "stem" else 1.5e-2
            mem_delta = mem_g25 - mem_base
            out[rname] = {
                "patch_report": rep,
                "graph_breaks_base": gb_base,
                "graph_breaks_g25": gb_g25,
                "out_max_rel_l2": y_rel,
                "out_min_cos": y_cos,
                "in_grad_max_rel_l2": ig_rel,
                "in_grad_min_cos": ig_cos,
                "param_grad_max_rel_l2": pg_rel,
                "param_grad_min_cos": pg_cos,
                "ms_compiled_base_ga1": round(ms_base, 3),
                "ms_compiled_g25_ga1": round(ms_g25, 3),
                "saved_ms_ga2_est": round(2.0 * (ms_base - ms_g25), 3),
                "peak_extra_GiB_base": round(mem_base, 3),
                "peak_extra_GiB_g25": round(mem_g25, 3),
                "peak_extra_delta_GiB": round(mem_delta, 3),
                "pass": bool(
                    gb_base == 0
                    and gb_g25 == 0
                    and max(y_rel, ig_rel, pg_rel) < rel_cap
                    and min(y_cos, ig_cos, pg_cos) > 0.9998
                    and ms_g25 < ms_base
                    and (rname != "stem" or mem_delta <= 0.15)
                ),
            }
            del yo_b, yo_g, ig_b, ig_g, pg_b, pg_g, c_base, c_g25
            dynamo.reset()
            torch.cuda.empty_cache()

        out["total_saved_ms_ga2_est"] = round(out["stem"]["saved_ms_ga2_est"] + out["decoder"]["saved_ms_ga2_est"], 2)
        out["pass"] = bool(out["stem"]["pass"] and out["decoder"]["pass"])
        return out
    finally:
        tr.close()
        del tr
        torch.cuda.empty_cache()


# =============================================================================
# 3. sm_103a ptxas & Barrier/Atomic Gate Across All 9 _g25_* Triton Kernels
# =============================================================================

PTXAS_FLAG_SETS = (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))
SMEM_CAP = 99 * 1024


def ptxas_inner() -> None:
    """Launch all 9 _g25_* Triton kernels across 100% of eligible dtypes, BLOCK_C buckets, div16 & non-div16 M, layouts, & grad flags."""
    dev = torch.device("cuda", torch.cuda.current_device())
    launched: list[str] = []

    # 1-2. _g25_s4_proto_aff_{fwd,bwd}_kernel: C in {32, 64, 128}, OUT_CL/IN_CL in {True, False}, dt in {bf16, fp16, fp32},
    #      BOTH div16 (T=2, 32x32 -> M=2048) AND non-div16 (T=1, 5x13 -> M=HW=65) [P1-2]
    for T_s4, H_s4, W_s4 in ((2, 32, 32), (1, 5, 13)):
        for C in (32, 64, 128):
            for dt in (torch.bfloat16, torch.float16, torch.float32):
                for cl in (True, False):
                    mf_y = torch.channels_last if cl else torch.contiguous_format
                    for ne, nf in ((True, True), (True, False), (False, True)):
                        e = torch.randn(2, T_s4, H_s4, W_s4, C, device=dev, dtype=dt, requires_grad=ne)
                        fg = torch.randn(2, C, device=dev, dtype=torch.float32, requires_grad=nf)
                        bg = torch.randn(2, C, device=dev, dtype=torch.float32, requires_grad=nf)
                        y = G.s4_proto_aff(e, fg, bg, out_channels_last=cl, out_dtype=dt)
                        gy = torch.empty(y.shape, device=dev, dtype=y.dtype, memory_format=mf_y).fill_(1.0)
                        assert G._is_cl_4d(gy) is cl, (C, dt, cl, gy.stride())
                        y.backward(gy)
                        launched.append(f"s4_proto_aff T={T_s4} {H_s4}x{W_s4} C={C} dt={dt} cl={cl} ne={ne} nf={nf}")

    # 3-4. _g25_conv1x1_c1_{fwd,bwd}_kernel: ALL 5 BLOCK_C buckets {16, 32, 64, 128, 256} incl. partial-mask & full-mask
    #      C in {1, 24, 48, 80, 128, 129, 256} across BOTH div16 (2, 32, 32 -> M=2048) AND non-div16 (1, 5, 13 -> M=65),
    #      ALL eligible dtypes {bf16, fp16, fp32} + mixed (x=fp32/dy=bf16 and x=bf16/dy=fp32) [P1-1, P1-2]
    for N_c, H_c, W_c in ((2, 32, 32), (1, 5, 13)):
        for C in (1, 24, 48, 80, 128, 129, 256):
            for dt in (torch.bfloat16, torch.float16, torch.float32):
                for hb in (True, False):
                    for ndx, ndw in ((True, True), (True, False), (False, True)):
                        x = torch.randn(N_c, C, H_c, W_c, device=dev, dtype=dt).to(memory_format=torch.channels_last).requires_grad_(ndx)
                        w = torch.randn(1, C, 1, 1, device=dev, dtype=torch.float32, requires_grad=ndw)
                        b = torch.randn(1, device=dev, dtype=torch.float32, requires_grad=hb) if hb else None
                        y = G.g25_conv1x1_c1(x, w, b)
                        y.backward(torch.ones_like(y))
                        launched.append(f"conv1x1_c1 {N_c}x{H_c}x{W_c} C={C} dt={dt} bias={hb} ndx={ndx} ndw={ndw}")
        for C_mix in (48, 80, 129, 256):
            for x_dt, dy_dt in ((torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)):
                _ = torch.ops.g25_sm103.conv1x1_c1_bwd.default(
                    torch.ones(N_c, 1, H_c, W_c, device=dev, dtype=dy_dt).to(memory_format=torch.channels_last),
                    torch.randn(N_c, C_mix, H_c, W_c, device=dev, dtype=x_dt).to(memory_format=torch.channels_last),
                    torch.randn(1, C_mix, 1, 1, device=dev, dtype=torch.float32),
                    True,
                    True,
                    True,
                    True,
                    0,
                )
                launched.append(f"conv1x1_c1_bwd {N_c}x{H_c}x{W_c} C={C_mix} x={x_dt} dy={dy_dt}")

    # 5-7. _g25_cnx64_{fwd,bwd}_kernel + _g25_cnx_reduce_2w_kernel: C in {32, 64}, dt in {bf16, fp16}, w_dt in {dt, fp32},
    #      PREFETCH in {False, True} incl. tail-tile M=80 (1x5x16)
    for C in (32, 64):
        for dt in (torch.bfloat16, torch.float16):
            for N, H, W, ptag in ((2, 8, 8, "noprefetch"), (1, 5, 16, "tail80"), (4, 128, 128, "prefetch")):
                for ndh, ndw in ((True, True), (True, False), (False, True)):
                    h = torch.randn(N, C, H, W, device=dev, dtype=dt).to(memory_format=torch.channels_last).requires_grad_(ndh)
                    x = torch.randn(N, C, H, W, device=dev, dtype=dt).to(memory_format=torch.channels_last)
                    w1 = torch.randn(2 * C, C, 1, 1, device=dev, dtype=dt, requires_grad=ndw)
                    w2 = torch.randn(C, 2 * C, 1, 1, device=dev, dtype=dt, requires_grad=ndw)
                    y = G.g25_convnext_pw_mlp_resid(h, x, w1, w2)
                    y.backward(torch.ones_like(y))
                    launched.append(f"cnx64 C={C} dt={dt} {ptag} ndh={ndh} ndw={ndw}")
            with torch.amp.autocast("cuda", dtype=dt):
                ha = torch.randn(2, C, 8, 8, device=dev, dtype=dt).to(memory_format=torch.channels_last).requires_grad_(True)
                xa = torch.randn(2, C, 8, 8, device=dev, dtype=dt).to(memory_format=torch.channels_last)
                w1a = torch.randn(2 * C, C, 1, 1, device=dev, dtype=torch.float32, requires_grad=True)
                w2a = torch.randn(C, 2 * C, 1, 1, device=dev, dtype=torch.float32, requires_grad=True)
                ya = G.g25_convnext_pw_mlp_resid(ha, xa, w1a, w2a)
            ya.backward(torch.ones_like(ya))
            launched.append(f"cnx64_fp32w C={C} dt={dt}")

    # Exact production M = 8,388,608 [32, 64, 512, 512] specialization
    hp = torch.randn(32, 64, 512, 512, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    xp = torch.randn(32, 64, 512, 512, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    w1p = torch.randn(128, 64, 1, 1, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w2p = torch.randn(64, 128, 1, 1, device=dev, dtype=torch.bfloat16, requires_grad=True)
    yp = G.g25_convnext_pw_mlp_resid(hp, xp, w1p, w2p)
    yp.backward(xp)
    del hp, xp, yp
    launched.append("cnx64_prod_32x64x512x512")

    # 8-9. _g25_fast_gelu_{fwd,bwd}_1d_kernel: MODE in {1 (exact), 2 (tanh)} across {bf16, fp16, fp32} & div16/non-div16 lengths
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        for H_w, W_w in ((16, 16), (3, 3)):
            for C, approx in ((128, "none"), (128, "tanh"), (256, "none")):
                hw = torch.randn(1, C, H_w, W_w, device=dev, dtype=dt).to(memory_format=torch.channels_last).requires_grad_(True)
                xw = torch.randn(1, C, H_w, W_w, device=dev, dtype=dt).to(memory_format=torch.channels_last)
                w1w = torch.randn(2 * C, C, 1, 1, device=dev, dtype=dt, requires_grad=True)
                w2w = torch.randn(C, 2 * C, 1, 1, device=dev, dtype=dt, requires_grad=True)
                yw = G.g25_convnext_pw_mlp_resid(hw, xw, w1w, w2w, gelu_approximate=approx)
                yw.backward(torch.ones_like(yw))
                launched.append(f"cnx_wide {H_w}x{W_w} C={C} dt={dt} approx={approx}")

    torch.cuda.synchronize()
    Path(os.environ["TRITON_CACHE_DIR"]).parent.joinpath("launched.json").write_text(json.dumps(launched, indent=1))


def run_ptxas(a: Any) -> int:
    import glob
    import re
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    root = CACHE / "ptx" / f"run_{os.getpid()}"
    tdir = root / "triton"
    tdir.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TRITON_CACHE_DIR=str(tdir), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "ptxas_inner"],
        env=env,
        check=True,
        timeout=1800,
        stdin=subprocess.DEVNULL,
    )
    atom = re.compile(r"\batom\.|\bred\.")
    div64 = re.compile(r"\b(?:div|rem)\.[su]64\b")

    def one(ptx: str) -> dict[str, Any] | None:
        txt = Path(ptx).read_text()
        m = re.search(r"\.entry\s+(\w+)", txt)
        if m is None:
            return None
        name = m.group(1)
        if not name.startswith("_g25_"):
            return None
        st = {tag: list(ptxas_stats(ptx, flag_sets=(f,), arch="sm_103a", tmp_dir=str(root))) for tag, f in PTXAS_FLAG_SETS}
        meta = json.loads(Path(ptx).with_suffix(".json").read_text())
        static_smem = sum(int(v) for v in re.findall(r"\.shared\s+[^\n;]*?\.b8\s+\w+\[(\d+)\]", txt))
        loads_hw_param = bool(re.search(r"ld\.param\.[^\n]*_g25_s4_proto_aff_bwd_kernel_param_8\]", txt))
        return {
            "kernel": name,
            "cache_key": Path(ptx).parent.name[:16],
            "ptx_path": ptx,
            "num_warps": meta.get("num_warps"),
            "num_stages": meta.get("num_stages"),
            "regs": max(v[0] for v in st.values()),
            "regs_O3": st["O3"][0],
            "regs_RA2": st["RA2_lineinfo"][0],
            "stack_spill_O3": st["O3"][1:],
            "stack_spill_RA2": st["RA2_lineinfo"][1:],
            "worst_bytes": max(max(v[1:]) for v in st.values()),
            "atomics": len(atom.findall(txt)),
            "div64_ops": len(div64.findall(txt)),
            "divergent_barriers": len(scan(txt)),
            "smem_bytes": max(int(meta.get("shared", 0) or 0), static_smem),
            "loads_hw_param": loads_hw_param,
        }

    ptxs = sorted(glob.glob(os.path.join(str(tdir), "**", "*.ptx"), recursive=True))
    with ThreadPoolExecutor(16) as ex:
        rows = [r for r in ex.map(one, ptxs) if r is not None]
    names = sorted({r["kernel"] for r in rows})
    s4_bwd_rows = [r for r in rows if r["kernel"] == "_g25_s4_proto_aff_bwd_kernel"]
    s4_bwd_in_cl_true = sum(1 for r in s4_bwd_rows if not r["loads_hw_param"])
    s4_bwd_in_cl_false = sum(1 for r in s4_bwd_rows if r["loads_hw_param"])
    res = {
        "flag_sets": {k: list(v) for k, v in PTXAS_FLAG_SETS},
        "arch": "sm_103a",
        "triton_cache_dir": str(tdir),
        "n_variants": len(rows),
        "s4_bwd_variants": len(s4_bwd_rows),
        "s4_bwd_in_cl_true": s4_bwd_in_cl_true,
        "s4_bwd_in_cl_false": s4_bwd_in_cl_false,
        "s4_bwd_both_layouts_covered": bool(len(s4_bwd_rows) == 108 and s4_bwd_in_cl_true == 54 and s4_bwd_in_cl_false == 54),
        "launched_configs": json.loads((root / "launched.json").read_text()),
        "kernels_covered": names,
        "missing_kernels": sorted(WANT_KERNELS - set(names)),
        "all_kernels_covered": WANT_KERNELS <= set(names),
        "kernels": rows,
        "spill_free": all(r["worst_bytes"] == 0 for r in rows),
        "atomic_free": all(r["atomics"] == 0 for r in rows),
        "div64_free": all(r["div64_ops"] == 0 for r in rows),
        "barrier_free": all(r["divergent_barriers"] == 0 for r in rows),
        "max_smem_bytes": max((r["smem_bytes"] for r in rows), default=0),
        "max_regs": max((r["regs"] for r in rows), default=0),
    }
    res["smem_ok"] = res["max_smem_bytes"] <= SMEM_CAP
    res["pass"] = bool(
        rows
        and res["all_kernels_covered"]
        and res["s4_bwd_both_layouts_covered"]
        and res["spill_free"]
        and res["atomic_free"]
        and res["div64_free"]
        and res["barrier_free"]
        and res["smem_ok"]
    )
    for r in rows:
        print(
            f"[g25b1] ptxas {r['kernel']:32s} nw={r['num_warps']} ns={r['num_stages']} "
            f"regs={r['regs_O3']:3d}/{r['regs_RA2']:3d} O3={r['stack_spill_O3']} RA2={r['stack_spill_RA2']} "
            f"atom={r['atomics']} bar={r['divergent_barriers']} smem={r['smem_bytes']}",
            flush=True,
        )
    print("[g25b1] ptxas_summary", json.dumps({k: v for k, v in res.items() if k not in ("kernels", "launched_configs")}), flush=True)
    if a.json:
        _write(a.json, "ptxas", res)
    return 0 if res["pass"] else 1


# =============================================================================
# 4. DDP(static_graph=True) + Full Production Stack Smoke Gate
# =============================================================================


def _grads_by_group(model: nn.Module) -> dict[str, torch.Tensor]:
    groups: dict[str, list[torch.Tensor]] = {}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        clean = n.replace("._orig_mod", "")
        parts = clean.split(".")
        key = ".".join(parts[:2]) if parts[0] == "blocks" else parts[0]
        groups.setdefault(key, []).append(p.grad.detach().float().reshape(-1))
    return {k: torch.cat(v) for k, v in groups.items()}


def _close_trainer23(tr: Any) -> None:
    for attr in ("h",):
        obj = getattr(tr, attr, None)
        if obj is not None and hasattr(obj, "uninstall"):
            with contextlib.suppress(Exception):
                obj.uninstall()


def run_ddp(a: Any) -> int:
    import torch._dynamo.utils as du
    import torch.distributed as dist

    from gb300_speedup_lab.walnut_h4k4_lab import (
        g23_1024_hotspot_fusions_sm103 as G23,
        g23_mxfp8_m_align_sm103 as G23A,
        g24_1024_gmoe_decoder_opt_sm103 as G24A2,
        g24_hyena64_tc_fft_sm103 as G24A1,
    )

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    handles: list[Any] = []
    rel_relax = G23A.install_g23_geometry_relax() if a.precision.startswith("mxfp8") else None
    G24A1.patch_g24_hyena64_tc_fft()
    tr = None
    try:

        def _hook(m: nn.Module) -> dict[str, Any]:
            r23 = G23.install_g23b(m, img=1024, T=8)
            h24 = G24A2.patch_gmoe_fused_sigmoid_router(m)
            h25 = G.install_g25b1(m)
            handles.extend([h24, h25])
            return {"g23b": r23, "g24a2": h24.report, "g25b1": h25.report}

        du.counters.clear()
        cfg = G23.G23Cfg(img=1024, T=8, mbs=2, ga=1, precision=a.precision, compile_regions=True, ema=True)
        tr = G23.Trainer23(cfg, dev, pre_ddp_hook=_hook)
        s0 = tr.step(seed=21)
        graphs_before = _unique_graphs(du)
        s1 = tr.step(seed=22)
        s2 = tr.step(seed=23)
        graphs_after = _unique_graphs(du)
        recomp_steady = graphs_after - graphs_before
        gb = int(sum(du.counters["graph_break"].values()))
        steps = [s0, s1, s2]
        losses = [x for st in steps for x in st["loss"]]
        rep25 = tr.patch_report["g25b1"]
        rec = {
            "ddp_type": type(tr.ddp).__name__,
            "static_graph": bool(tr.static_graph),
            "world_size": dist.get_world_size() if dist.is_initialized() else None,
            "img": 1024,
            "T": 8,
            "mbs": 2,
            "ga": 1,
            "precision": a.precision,
            "g25b1_report": rep25,
            "losses": losses,
            "step_ms": [round(st["total_ms"], 2) for st in steps],
            "graph_breaks": gb,
            "recompiles_steady": int(recomp_steady),
            "unique_graphs_before_steady": graphs_before,
            "unique_graphs_after_steady": graphs_after,
            "unique_graphs": graphs_after,
        }
        n_cnx = len({id(getattr(sub, "_orig_mod", sub)) for sub in tr.model.modules() if type(getattr(sub, "_orig_mod", sub)).__name__ == "ConvNeXtBlock2D"})
        rec["pass"] = bool(
            rec["ddp_type"] == "DistributedDataParallel"
            and rec["static_graph"] is True
            and gb == 0
            and recomp_steady == 0
            and rep25["s4_prompt_skip"] == 1
            and rep25["iter_corr"] == 1
            and rep25["conv1x1_c1"] >= 1
            and rep25["convnext_pw"] == n_cnx >= 6
            and all(math.isfinite(float(x)) for x in losses)
        )
        print("[g25b1] ddp", json.dumps(rec), flush=True)
        if a.json:
            _write(a.json, "ddp_static_graph_smoke", rec)
        return 0 if rec["pass"] else 1
    finally:
        for h in reversed(handles):
            with contextlib.suppress(Exception):
                h.uninstall()
        if tr is not None:
            with contextlib.suppress(Exception):
                G23.uninstall_g23b(tr.model)
            _close_trainer23(tr)
        G24A1.unpatch_g24_hyena64_tc_fft()
        if rel_relax is not None:
            rel_relax()
        if dist.is_initialized():
            dist.destroy_process_group()


# =============================================================================
# 5. Production Trainer23 E2E A/B Benchmarks & Compare Gate
# =============================================================================


def run_bench(a: Any) -> int:
    import torch._dynamo.utils as du
    import torch.distributed as dist

    from gb300_speedup_lab.walnut_h4k4_lab import (
        g23_1024_hotspot_fusions_sm103 as G23,
        g23_mxfp8_m_align_sm103 as G23A,
        g24_1024_gmoe_decoder_opt_sm103 as G24A2,
        g24_hyena64_tc_fft_sm103 as G24A1,
    )

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    torch.cuda.reset_peak_memory_stats()
    handles: list[Any] = []
    rel_relax = G23A.install_g23_geometry_relax() if a.precision.startswith("mxfp8") else None
    G24A1.patch_g24_hyena64_tc_fft()
    tr = None
    try:

        def _hook(m: nn.Module) -> dict[str, Any]:
            r23 = G23.install_g23b(m, img=1024, T=a.T)
            h24 = G24A2.patch_gmoe_fused_sigmoid_router(m)
            handles.append(h24)
            rep: dict[str, Any] = {"g23b": r23, "g24a2": h24.report}
            if a.arm == "g25b1":
                h25 = G.install_g25b1(m)
                handles.append(h25)
                rep["g25b1"] = h25.report
            return rep

        du.counters.clear()
        cfg = G23.G23Cfg(img=1024, T=a.T, mbs=2, ga=2, precision=a.precision, compile_regions=True, ema=True)
        tr = G23.Trainer23(cfg, dev, pre_ddp_hook=_hook)

        # Step 0: capture initial loss & parameter-group gradients before warmup
        r0 = tr.step(seed=100, timed=False)
        grads0 = {k: v.cpu() for k, v in _grads_by_group(tr.model).items()}

        # Warmup steps (completes any compile / allocator stabilization)
        warm_steps = [tr.step(seed=101 + i, timed=False) for i in range(max(1, int(a.warmup) - 1))]
        graphs_before = _unique_graphs(du)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        # Steady-state untimed production steps
        steady = [tr.step(seed=200 + i, timed=False) for i in range(int(a.steps))]
        graphs_after = _unique_graphs(du)
        peak_alloc = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        peak_res = round(torch.cuda.max_memory_reserved() / 2**30, 2)
        gb = int(sum(du.counters["graph_break"].values()))

        # 1 final BucketTimer breakdown step (stem & decoder attribution)
        timed_step = tr.step(seed=999, timed=True)
        buckets = G23.bucketize(timed_step["buckets"])

        med = {k: round(statistics.median(s[k] for s in steady), 2) for k in ("total_ms", "fwd_ms", "bwd_ms", "opt_ms")}
        tag = f"{a.arm}_{a.precision}_1024_{a.T}"
        gp = CACHE / f"grads_{tag}.pt"
        torch.save({"grads": grads0}, gp)
        rec = {
            "arm": a.arm,
            "precision": a.precision,
            "img": 1024,
            "T": int(a.T),
            "mbs": 2,
            "ga": 2,
            "warmup_steps": int(a.warmup),
            "measured_steps": int(a.steps),
            "median_ms": med,
            "steady_total_ms": [round(s["total_ms"], 2) for s in steady],
            "steady_steps": steady,
            "warmup_total_ms": [round(r0["total_ms"], 2)] + [round(s["total_ms"], 2) for s in warm_steps],
            "loss0": r0["loss"],
            "loss_traj": [s["loss"] for s in steady],
            "buckets_ms": buckets,
            "peak_alloc_GB": peak_alloc,
            "peak_reserved_GB": peak_res,
            "grads_file": str(gp),
            "patch_report": tr.patch_report,
            "graph_breaks": gb,
            "recompiles_steady": int(graphs_after - graphs_before),
            "unique_graphs_before_steady": graphs_before,
            "unique_graphs_after_steady": graphs_after,
            "unique_graphs": _unique_graphs(du),
        }
        print(
            f"[g25b1] bench {tag}",
            json.dumps(
                {
                    "median_ms": med,
                    "stem_ms": buckets.get("1_stem", {}).get("total_ms"),
                    "decoder_ms": buckets.get("4c_decoder", {}).get("total_ms"),
                    "peak_alloc_GB": peak_alloc,
                    "graph_breaks": gb,
                    "recompiles_steady": rec["recompiles_steady"],
                }
            ),
            flush=True,
        )
        if a.json:
            _write(a.json, f"bench_{tag}", rec)
        return 0 if (gb == 0 and rec["recompiles_steady"] == 0) else 1
    finally:
        for h in reversed(handles):
            with contextlib.suppress(Exception):
                h.uninstall()
        if tr is not None:
            with contextlib.suppress(Exception):
                G23.uninstall_g23b(tr.model)
            _close_trainer23(tr)
        G24A1.unpatch_g24_hyena64_tc_fft()
        if rel_relax is not None:
            rel_relax()
        if dist.is_initialized():
            dist.destroy_process_group()


def run_compare(a: Any) -> int:
    from gb300_speedup_lab.walnut_h4k4_lab import g23_mxfp8_m_align_sm103 as G23A

    d = json.loads(Path(a.json).read_text())
    out: dict[str, Any] = {}
    pairs_seen = 0
    for key in sorted(k for k in d if k.startswith("bench_g25b1_")):
        base_key = key.replace("bench_g25b1_", "bench_base_", 1)
        base = d.get(base_key)
        arm = d[key]
        if not isinstance(base, dict):
            continue
        pairs_seen += 1
        ga_ = torch.load(arm["grads_file"], map_location="cpu", weights_only=True)["grads"]
        gb_ = torch.load(base["grads_file"], map_location="cpu", weights_only=True)["grads"]
        assert set(ga_.keys()) == set(gb_.keys()) and len(ga_) > 0, (key, set(ga_) ^ set(gb_))
        cos = G23A.grad_cosines(ga_, gb_)
        keys_c = sorted(ga_.keys())
        va_all = torch.cat([ga_[k].double() for k in keys_c])
        vb_all = torch.cat([gb_[k].double() for k in keys_c])
        global_cos = float((va_all @ vb_all) / (va_all.norm() * vb_all.norm()))
        b_tot = float(base["median_ms"]["total_ms"])
        g_tot = float(arm["median_ms"]["total_ms"])
        b_stem = float(base.get("buckets_ms", {}).get("1_stem", {}).get("total_ms", 0.0))
        g_stem = float(arm.get("buckets_ms", {}).get("1_stem", {}).get("total_ms", 0.0))
        b_dec = float(base.get("buckets_ms", {}).get("4c_decoder", {}).get("total_ms", 0.0))
        g_dec = float(arm.get("buckets_ms", {}).get("4c_decoder", {}).get("total_ms", 0.0))
        l0_b = [float(x) for x in base["loss0"]]
        l0_g = [float(x) for x in arm["loss0"]]
        assert len(l0_b) == len(l0_g) and len(l0_b) > 0, (key, len(l0_b), len(l0_g))
        l0_rel = max(abs(x - y) / max(abs(y), 1e-12) for x, y in zip(l0_g, l0_b))
        label = key.replace("bench_g25b1_", "", 1)
        out[label] = {
            "ms_base": b_tot,
            "ms_g25b1": g_tot,
            "saved_ms_per_step": round(b_tot - g_tot, 2),
            "change_pct": round(100.0 * (g_tot / b_tot - 1.0), 2),
            "fwd_ms": [base["median_ms"]["fwd_ms"], arm["median_ms"]["fwd_ms"]],
            "bwd_ms": [base["median_ms"]["bwd_ms"], arm["median_ms"]["bwd_ms"]],
            "opt_ms": [base["median_ms"]["opt_ms"], arm["median_ms"]["opt_ms"]],
            "stem_bucket_ms": [b_stem, g_stem, round(b_stem - g_stem, 2)],
            "decoder_bucket_ms": [b_dec, g_dec, round(b_dec - g_dec, 2)],
            "stem_plus_decoder_saved_ms": round((b_stem + b_dec) - (g_stem + g_dec), 2),
            "ranges_non_overlapping": bool(max(arm["steady_total_ms"]) < min(base["steady_total_ms"])),
            "peak_alloc_GB": [base["peak_alloc_GB"], arm["peak_alloc_GB"]],
            "peak_reserved_GB": [base["peak_reserved_GB"], arm["peak_reserved_GB"]],
            "loss0_base": l0_b,
            "loss0_g25b1": l0_g,
            "loss0_max_rel_diff": l0_rel,
            "global_grad_cosine": round(global_cos, 6),
            "stem_grad_cosine": round(cos["stem"], 6),
            "decoder_grad_cosine": round(cos["decoder"], 6),
            "grad_cosine_min": min(cos.values()) if cos else None,
            "grad_cosine_min_ge16": round(min((v for k, v in cos.items() if ga_[k].numel() >= 16), default=1.0), 6),
            "grad_cosines": {k: round(v, 6) for k, v in cos.items()},
        }
    out["pilot_ablations"] = G.PILOT_ABLATIONS
    print(json.dumps(out, indent=1), flush=True)
    _write(a.json, "compare", out)

    d = json.loads(Path(a.json).read_text())
    cur = G.files_sha256()
    secs = {k: v for k, v in d.items() if isinstance(v, dict) and k != "summary"}
    stale = sorted(k for k, v in secs.items() if v.get("files_sha256") != cur)
    bench_secs = [v for k, v in secs.items() if k.startswith("bench_")]
    pair_items = [(k, v) for k, v in out.items() if isinstance(v, dict) and "ms_base" in v]
    passes = {
        "cpu": d.get("cpu", {}).get("fails") == 0,
        "gpu": d.get("gpu", {}).get("result", {}).get("fails") == [],
        "ptxas": bool(d.get("ptxas", {}).get("pass")),
        "ddp_static_graph_smoke": bool(d.get("ddp_static_graph_smoke", {}).get("pass")),
        "bench_pairs_ge_4": pairs_seen >= 4,
        "bench_graph_breaks_0": bool(bench_secs) and all(v.get("graph_breaks") == 0 for v in bench_secs),
        "bench_recompiles_steady_0": bool(bench_secs) and all(v.get("recompiles_steady") == 0 for v in bench_secs),
        "bench_all_speedups_positive": bool(pair_items) and all(v["saved_ms_per_step"] > 0 for _, v in pair_items),
        "bench_loss0_parity": bool(pair_items) and all(v["loss0_max_rel_diff"] < 5e-3 for _, v in pair_items),
        "bench_grad_cosines_ok": bool(pair_items)
        and all(
            v["stem_grad_cosine"] > 0.999
            and v["decoder_grad_cosine"] > 0.997
            and v["global_grad_cosine"] > (0.95 if "nvfp4" in k else 0.99)
            for k, v in pair_items
        ),
    }
    summ = {
        "stale_sections": stale,
        "sections": sorted(secs),
        "n_sections": len(secs),
        "checks": passes,
        "pass": bool(not stale and all(passes.values())),
    }
    print("[g25b1] summary", json.dumps(summ), flush=True)
    _write(a.json, "summary", summ)
    return 0 if summ["pass"] else 1


# =============================================================================
# 6. CLI Dispatch & Atomic JSON Section Writer
# =============================================================================


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    import fcntl

    rec = {
        **rec,
        "files_sha256": G.files_sha256(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch": torch.__version__,
        "host": os.uname().nodename,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    p = Path(out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    lck = p.with_name(f".{p.name}.lock")
    with open(lck, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            old = json.loads(p.read_text()) if p.exists() else {}
            old[key] = rec
            tmp = p.with_name(f".{p.name}.{os.getpid()}.{time.time_ns()}.tmp")
            tmp.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))
            os.replace(tmp, p)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def run_cpu(out_json: str | None) -> int:
    names = [n for n in globals() if n.startswith("test_cpu_") and n != "test_cpu_json_stamp_integrity"]
    res, fails = {}, 0
    for n in names:
        t0 = time.perf_counter()
        try:
            globals()[n]()
            st = "pass"
        except BaseException:  # noqa: BLE001
            st, fails = "FAIL", fails + 1
            traceback.print_exc()
        res[n] = {"status": st, "sec": round(time.perf_counter() - t0, 2)}
        print(f"{st:5s} {res[n]['sec']:7.2f}s {n}", flush=True)
    print(f"{len(names) - fails}/{len(names)} ok", flush=True)
    if out_json:
        _write(out_json, "cpu", {"results": res, "fails": fails, "metrics": RESULTS})
    return 1 if fails else 0


def run_gpu(a: Any) -> int:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    res: dict[str, Any] = {}
    for name, fn in (
        ("proto_bmm_parity_and_speed", gpu_proto_bmm_parity_and_speed),
        ("conv1x1_c1_parity_and_speed", gpu_conv1x1_c1_parity_and_speed),
        ("convnext_pw_parity_and_speed", gpu_convnext_pw_parity_and_speed),
        ("compiled_stem_decoder_region_ab", gpu_compiled_stem_decoder_region_ab),
    ):
        if a.only and name not in a.only.split(","):
            continue
        t0 = time.time()
        try:
            res[name] = fn()
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            res[name] = {"pass": False, "error": repr(e)[:500]}
        res[name]["sec"] = round(time.time() - t0, 1)
        print(f"[g25b1] {name} pass={res[name].get('pass')} ({res[name]['sec']} s)", flush=True)
    res["fails"] = [k for k, v in res.items() if isinstance(v, dict) and not v.get("pass")]
    if a.json:
        _write(a.json, "gpu" if not a.only else f"gpu_{a.only.replace(',', '_')}", {"result": res})
    print("[g25b1] fails", res["fails"], flush=True)
    return 1 if res["fails"] else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu", "ptxas", "ptxas_inner", "ddp", "bench", "compare"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--arm", default="g25b1", choices=("base", "g25b1"))
    ap.add_argument("--precision", default="bf16_fp8sdpa")
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=9)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.mode == "cpu":
        return run_cpu(a.json)
    if a.mode == "gpu":
        return run_gpu(a)
    if a.mode == "ptxas":
        return run_ptxas(a)
    if a.mode == "ptxas_inner":
        ptxas_inner()
        return 0
    if a.mode == "ddp":
        return run_ddp(a)
    if a.mode == "bench":
        return run_bench(a)
    return run_compare(a)


if __name__ == "__main__":
    sys.exit(main())
