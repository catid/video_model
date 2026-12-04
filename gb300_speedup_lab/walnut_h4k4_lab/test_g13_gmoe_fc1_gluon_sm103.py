"""Tests for the G13-B increment `g13_gmoe_fc1_gluon_sm103` (bit-exact Gluon GMoE gather-fc1-SwiGLU drop-in)."""
from __future__ import annotations

import ast
import copy
import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g13_gmoe_fc1_gluon_sm103 as g13g

CUDA = torch.cuda.is_available()
CACHE_TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k"))


def _tg():
    from second_opt.vos.gmoe import triton_grouped as tg

    return tg


def test_source_hygiene() -> None:
    src = Path(g13g.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "b300_400m_scratch/",
                ".gemini"):
        assert bad not in src, bad
    for fn in ast.walk(ast.parse(src)):
        if isinstance(fn, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in fn.decorator_list):
            assert "atomic" not in ast.unparse(fn), fn.name


def _inputs(s, seed, sigma=1.2, n_empty=8, sentinel_frac=0.01, x_scale=1.0, w_scale=None, e=256, k=4, d=512, f=384):
    """Heavy-tailed top-k routing (lognormal expert popularity, forced-empty experts, zero-expert sentinels), routed
    exactly like production (`g8_gmoe_gather_opt._route_full`)."""
    from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as g8

    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    x = (torch.randn(s, d, device=dev, generator=g) * x_scale).to(torch.bfloat16)
    w1 = (torch.randn(e, 2 * f, d, device=dev, generator=g) * (w_scale or d ** -0.5)).to(torch.bfloat16).contiguous()
    logp = torch.randn(e, device=dev, generator=g) * sigma
    logp[torch.randperm(e, device=dev, generator=g)[:n_empty]] = -float("inf")
    idx = torch.empty(s, k, device=dev, dtype=torch.int64)
    for i in range(0, s, 65536):
        u = torch.rand(min(65536, s - i), e, device=dev, generator=g).clamp_min(1e-20)
        idx[i:i + 65536] = torch.topk(logp[None, :] - torch.log(-torch.log(u)), k, dim=1).indices
    if sentinel_frac > 0:
        idx[torch.rand(s, k, device=dev, generator=g) < sentinel_frac] = e
    src, _slot, _inv, offs = g8._route_full(idx, e, k)
    return x, w1, src, offs


CASES = [  # (name, kwargs)
    ("prod_skew", dict(s=524288, seed=0)),
    ("prod_xpad", dict(s=524544, seed=1)),
    ("extreme_skew", dict(s=262144, seed=2, sigma=3.0, n_empty=40)),
    ("uniform", dict(s=131072, seed=3, sigma=0.0, n_empty=0, sentinel_frac=0.0)),
    ("many_sentinels", dict(s=65536, seed=4, sentinel_frac=0.25)),
    ("tiny", dict(s=1000, seed=5, n_empty=200)),
    ("odd_s", dict(s=77777, seed=6, sigma=2.0, n_empty=17)),
    ("large_vals", dict(s=65536, seed=7, x_scale=8.0, w_scale=0.5)),
]


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_bit_identical_to_production(case) -> None:
    tg = _tg()
    x, w1, src, offs = _inputs(**case[1])
    r, nr = src.numel(), int(offs[-1])
    tm = tg.build_tile_map(offs, r, 128)
    h0, a0 = tg.gather_fc1_swiglu(x, src, w1, offs, save_h=True, tile_map=tm, act=0)
    g13g.G13G_STATS.clear()
    h1, a1 = g13g.g13_gather_fc1_swiglu(x, src, w1, offs, save_h=True, tile_map=tm, act=0)
    assert g13g.G13G_STATS == {"gmoe_fc1": 1}, g13g.G13G_STATS
    eq = lambda u, v: torch.equal(u.view(torch.int16), v.view(torch.int16))  # noqa: E731
    assert eq(h0[:nr], h1[:nr]) and eq(a0[:nr], a1[:nr])
    # rows >= offs[-1] (zero-expert sentinels) are never written, exactly like production
    canary = 0x7FA5
    h2 = torch.full((r, w1.shape[1]), canary, dtype=torch.int16, device=x.device).view(torch.bfloat16)
    a2 = torch.full((r, w1.shape[1] // 2), canary, dtype=torch.int16, device=x.device).view(torch.bfloat16)
    g13g._launch(x, src, w1, offs, tm[0], tm[1], h2, a2, dict(g13g.DEFAULT_CFG))
    torch.cuda.synchronize()
    assert eq(h0[:nr], h2[:nr]) and eq(a0[:nr], a2[:nr])
    assert bool((h2[nr:].view(torch.int16) == canary).all()) and bool((a2[nr:].view(torch.int16) == canary).all())


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_fallbacks_and_patcher() -> None:
    import inspect

    tg = _tg()
    orig = tg.gather_fc1_swiglu
    x, w1, src, offs = _inputs(s=16384, seed=9)
    tm = tg.build_tile_map(offs, src.numel(), 128)
    nr = int(offs[-1])
    assert g13g.install_g13_gmoe_fc1()["refs"] == 1 and g13g.install_g13_gmoe_fc1()["refs"] == 2
    assert tg.gather_fc1_swiglu is g13g._dropin
    assert inspect.signature(tg.gather_fc1_swiglu).parameters.keys() == inspect.signature(orig).parameters.keys()
    try:
        g13g.G13G_STATS.clear()
        for kw in (dict(save_h=False, act=0), dict(save_h=True, act=1)):  # unsupported -> the recorded original
            w = w1 if kw["act"] == 0 else w1[:, :384].contiguous()
            r0 = orig(x, src, w, offs, tile_map=tm, **kw)
            r1 = tg.gather_fc1_swiglu(x, src, w, offs, tile_map=tm, **kw)
            assert torch.equal(r0[1][:nr].view(torch.int16), r1[1][:nr].view(torch.int16))
            assert (r0[0] is None) == (r1[0] is None)
        assert g13g.G13G_STATS == {"gmoe_fc1_fallback": 2}, g13g.G13G_STATS
        # in-function `from .triton_grouped import gather_fc1_swiglu` callers resolve the patched attribute
        from second_opt.vos.gmoe.triton_grouped import gather_fc1_swiglu as late_bound
        assert late_bound is g13g._dropin
    finally:
        assert g13g.uninstall_g13_gmoe_fc1()["refs"] == 1
        assert g13g.uninstall_g13_gmoe_fc1() == {"refs": 0, "restored": 1, "buried": 0}
    assert tg.gather_fc1_swiglu is orig
    # FULL_F_FC1 routing pin: if production would route f <= 256 to triton_fullf.fc1_full, the drop-in defers to it
    xs, ws, ss, os_ = _inputs(s=1024, seed=3, e=16, f=256)
    assert g13g.supported(xs, ss, ws, os_, True, 0)
    saved = tg.FULL_F_FC1
    try:
        tg.FULL_F_FC1 = True
        assert not g13g.supported(xs, ss, ws, os_, True, 0)
        assert g13g.supported(x, src, w1, offs, True, 0)  # f=384 > 256 stays on the chunked kernel in production
    finally:
        tg.FULL_F_FC1 = saved
    # buried: a later wrapper delegating to our drop-in at uninstall time
    g13g.install_g13_gmoe_fc1()
    ours = tg.gather_fc1_swiglu
    wrap = lambda *a, **k: ours(*a, **k)  # noqa: E731
    tg.gather_fc1_swiglu = wrap
    try:
        assert g13g.uninstall_g13_gmoe_fc1() == {"refs": 0, "restored": 0, "buried": 1}
        g13g.G13G_STATS.clear()
        r1 = wrap(x, src, w1, offs, save_h=True, tile_map=tm, act=0)  # inactive -> pass-through to the original
        r0 = orig(x, src, w1, offs, save_h=True, tile_map=tm, act=0)
        assert torch.equal(r0[0][:nr].view(torch.int16), r1[0][:nr].view(torch.int16))
        assert g13g.G13G_STATS == {"gmoe_fc1_passthrough": 1}
        g13g.install_g13_gmoe_fc1()  # re-activates in place, no re-wrap
        assert tg.gather_fc1_swiglu is wrap
        wrap(x, src, w1, offs, save_h=True, tile_map=tm, act=0)
        assert g13g.G13G_STATS.get("gmoe_fc1") == 1
        g13g.uninstall_g13_gmoe_fc1()
    finally:
        while g13g._STATE["refs"] > 0:
            g13g.uninstall_g13_gmoe_fc1()
        tg.gather_fc1_swiglu = orig
        g13g._STATE["orig"] = None


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_e2e_g8_expert_ffn_bitwise_and_ddp_static_graph() -> None:
    """Production G8 GMoE expert FFN (FP32 masters, BF16 compute) through the drop-in: fwd + bwd bitwise equal."""
    from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as g8

    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    s, k, e, d, f = 8192, 4, 256, 512, 384
    x0 = torch.randn(s, d, device=dev).to(torch.bfloat16)
    idx = torch.randint(0, e, (s, k), device=dev)
    gate = torch.rand(s, k, device=dev)
    w1 = (torch.randn(e, 2 * f, d, device=dev) * d ** -0.5).requires_grad_(True)
    w2 = (torch.randn(e, d, f, device=dev) * f ** -0.5).requires_grad_(True)
    dy = torch.randn(s, d, device=dev).to(torch.bfloat16)

    def run():
        x = x0.clone().requires_grad_(True)
        w1.grad = w2.grad = None
        y = g8.g8_expert_ffn_v2(x, idx, gate, w1, w2, "swiglu")
        y.backward(dy)
        return y.detach(), x.grad.detach(), w1.grad.detach().clone(), w2.grad.detach().clone()

    ref = run()
    g13g.G13G_STATS.clear()
    g13g.install_g13_gmoe_fc1()
    try:
        out = run()
        assert g13g.G13G_STATS.get("gmoe_fc1", 0) >= 1, g13g.G13G_STATS
        assert all(torch.equal(a, b) for a, b in zip(ref, out))

        class Ffn(nn.Module):
            def __init__(self):
                super().__init__()
                self.w1 = nn.Parameter(w1.detach().clone())
                self.w2 = nn.Parameter(w2.detach().clone())

            def forward(self, x):
                return g8.g8_expert_ffn_v2(x, idx, gate, self.w1, self.w2, "swiglu")

        m = Ffn().to(dev)
        did_init = False
        if not dist.is_initialized():
            with socket.socket() as sk:
                sk.bind(("127.0.0.1", 0))
                port = sk.getsockname()[1]
            dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
            did_init = True
        try:
            ddp = nn.parallel.DistributedDataParallel(m, device_ids=[dev.index or 0], static_graph=True)
            opt = torch.optim.AdamW(ddp.parameters(), lr=1e-4)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                loss = ddp(x0).float().square().mean()
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
        finally:
            if did_init and dist.is_initialized():
                dist.destroy_process_group()
    finally:
        g13g.uninstall_g13_gmoe_fc1()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_ptxas_sm103a_zero_spills_and_scan() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    x, w1, src, offs = _inputs(s=65536, seed=11)
    g13g.g13_gather_fc1_swiglu(x, src, w1, offs, save_h=True, tile_map=None, act=0)
    torch.cuda.synchronize()
    ks = g13g.get_g13g_compiled_kernels()
    assert len(ks) >= 1
    out_dir = CACHE_TMP / "ptxas_audit_g13g"
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, ck in ks.items():
        assert int(ck.metadata.shared) <= 227 * 1024, key  # persistent 1-CTA/SM tcgen05 GEMM rule (#2392)
        ptx = ck.asm["ptx"]
        import re
        assert not re.search(r"^\s*(@!?%p\d+\s+)?(atom|red)\.", ptx, re.M), key  # no atomic / reduction instrs
        found = scan(ptx)  # only the warp_specialize partition dispatch around named barrier 1 (waived, #2426)
        assert len(found) <= 1 and all(all(b.split()[-1].rstrip(";") == "1" for b in f[2]) for f in found), found
        assert tuple(ptxas_stats(ptx, tmp_dir=str(out_dir))[1:]) == (0, 0, 0), key
