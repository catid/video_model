"""Tests for Task G12-B (`g12_kernel_opt_sm103`): fused GMoE router per-group RMSNorm, misaligned-K Linear padding."""
from __future__ import annotations

import ast
import copy
import os
import socket
import types
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.walnut_h4k4_lab import g12_kernel_opt_sm103 as g12

CUDA = torch.cuda.is_available()
CACHE_TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k"))


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach(), b.detach()
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))


def test_source_hygiene() -> None:
    src = Path(g12.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "b300_400m_scratch/",
                ".gemini"):
        assert bad not in src, bad
    tree = ast.parse(src)
    n = 0
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in fn.decorator_list):
            n += 1
            assert "atomic_" not in ast.unparse(fn), fn.name
            for node in ast.walk(fn):
                assert not isinstance(node, ast.While), fn.name
                if isinstance(node, ast.If):  # constexpr specialization only
                    assert ast.unparse(node.test) == "NEED_DW", (fn.name, ast.unparse(node.test))
    assert n == 2


# -------------------------------------------------------------------------------------------------------------------
# (1) per-group RMSNorm x affine
# -------------------------------------------------------------------------------------------------------------------

def _grms_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    t, G, D = x.shape[0], w.shape[0], w.shape[1]
    return (F.rms_norm(x.view(t, G, D), (D,), None, eps) * w.view(1, G, D)).reshape(t, G * D)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("shape", [(4099, 4, 512), (257, 2, 64), (33, 8, 128), (5, 1, 16), (0, 4, 512)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_group_rmsnorm_matches_reference(shape, dtype) -> None:
    t, G, D = shape
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(1)
    x0 = (torch.randn(t, G * D, device=dev, generator=g) * 3).to(dtype)
    nw = (1 + 0.1 * torch.randn(G * D, device=dev, generator=g)).requires_grad_(True)
    dz = torch.randn(t, G * D, device=dev, generator=g).to(dtype)
    res = []
    for fused in (False, True):
        x = x0.clone().requires_grad_(True)
        nw.grad = None
        w = nw.to(dtype) * 2.0
        z = g12.g12_group_rmsnorm_affine(x, w.view(G, D), 1e-6) if fused else _grms_ref(x, w.view(G, D), 1e-6)
        z.backward(dz)
        res.append((z.detach(), x.grad.detach() if t else None, nw.grad.detach().clone()))
    (zr, dxr, dwr), (zg, dxg, dwg) = res
    assert zg.dtype == dtype and zg.shape == zr.shape
    if t == 0:
        assert torch.equal(dwg, torch.zeros_like(dwg)) or float(dwg.abs().max()) == 0.0
        return
    # forward: the reference's double rounding is reproduced; only an rstd ulp can flip the rounded z_unit by one ulp,
    # which the second rounding (x |w| ~ 2) can carry to at most 2 output ulps
    ulp = {torch.bfloat16: 2 ** -7, torch.float16: 2 ** -10, torch.float32: 2 ** -22}[dtype]
    diff = (zr.float() - zg.float()).abs()
    if dtype != torch.float32:  # FP32: no output rounding absorbs the rstd ulp, every element may move a few ulps
        assert float((diff > 0).float().mean()) < 1e-3, float((diff > 0).float().mean())
    assert float((diff / zr.float().abs().clamp_min(1e-30)).max()) <= 2.01 * ulp
    # backward vs FP64 of the same (rounded-weight) function: at least as accurate as the reference aten path
    xd = x0.double().requires_grad_(True)
    nwd = nw.detach().double().requires_grad_(True)
    wd = (nwd.to(dtype).double() * 2.0).view(1, G, D)
    zd = (xd.view(t, G, D) * torch.rsqrt(xd.view(t, G, D).pow(2).mean(-1, keepdim=True) + 1e-6) * wd).reshape(t, -1)
    zd.backward(dz.double())
    tol = {torch.bfloat16: 1.15, torch.float16: 1.15, torch.float32: 1.5}[dtype]
    floor = {torch.bfloat16: 1e-6, torch.float16: 1e-6, torch.float32: 1e-9}[dtype]
    assert _rel(dxg, xd.grad) <= tol * _rel(dxr, xd.grad) + floor, (_rel(dxg, xd.grad), _rel(dxr, xd.grad))
    assert _rel(dwg, nwd.grad) <= tol * _rel(dwr, nwd.grad) + floor, (_rel(dwg, nwd.grad), _rel(dwr, nwd.grad))


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_group_rmsnorm_opcheck_compile_determinism_and_autocast() -> None:
    dev = torch.device("cuda")
    x = torch.randn(300, 4 * 64, device=dev).to(torch.bfloat16)
    w = (1 + 0.1 * torch.randn(4, 64, device=dev)).to(torch.bfloat16)
    dz = torch.randn_like(x)
    torch.library.opcheck(g12.g12_group_rmsnorm_affine_fwd, (x, w, 1e-6))
    z, rstd = g12.g12_group_rmsnorm_affine_fwd(x, w, 1e-6)
    torch.library.opcheck(g12.g12_group_rmsnorm_affine_bwd, (dz, x, w, rstd, True))
    torch.library.opcheck(g12.g12_group_rmsnorm_affine_bwd, (dz, x, w, rstd, False))
    a = g12.g12_group_rmsnorm_affine_bwd(dz, x, w, rstd, True)
    b = g12.g12_group_rmsnorm_affine_bwd(dz, x, w, rstd, True)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), "fixed-order dw: bitwise deterministic"
    assert g12.g12_group_rmsnorm_affine_bwd(dz, x, w, rstd, False)[1].numel() == 0
    # fullgraph compile over the op + its autograd
    torch._dynamo.reset()
    f = torch.compile(lambda a_, b_: g12.g12_group_rmsnorm_affine(a_, b_, 1e-6), fullgraph=True)
    xc, wc = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    f(xc, wc).backward(dz)
    xe, we = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    g12.g12_group_rmsnorm_affine(xe, we, 1e-6).backward(dz)
    assert torch.equal(xc.grad, xe.grad) and torch.equal(wc.grad, we.grad)
    torch._dynamo.reset()
    # autocast contract: dtype-preserving, runs un-autocast (FP32 in -> FP32 out, like the reference norm + mul)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        za = g12.g12_group_rmsnorm_affine(x.float(), w.float(), 1e-6)
    assert za.dtype == torch.float32
    assert torch.equal(za, g12.g12_group_rmsnorm_affine(x.float(), w.float(), 1e-6))
    for (G_, D_) in ((3, 32), (16, 64), (4, 24), (1, 8), (8, 2048)):  # non-pow2 / G > 8 / D < 16 / G*D > 8192
        with pytest.raises(ValueError):
            g12.g12_group_rmsnorm_affine_fwd(torch.zeros(3, G_ * D_, device=dev), torch.zeros(G_, D_, device=dev), 1e-6)


def _moe(dev, per_group=True, d_model=256, groups=4):
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    torch.manual_seed(0)
    m = VideoGroupedMoE(d_model=d_model, groups=groups, experts_per_group=16, top_k=2, expert_ffn=64, shared_ffn=128,
                        aux_coef=0.0).to(dev)
    m.per_group_norm = per_group
    m.router_logit_scale = 1.0
    m.router_logit_softcap = 3.5
    m.strict_fp32_router = False
    with torch.no_grad():
        m.inner_norm.weight.copy_(1 + 0.1 * torch.randn_like(m.inner_norm.weight))
    return m


class _Wrap(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("stack", ["g5", "g5+b2"])
def test_router_dropin_matches_installed_router(stack) -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5
    from gb300_speedup_lab.walnut_h4k4_lab import g8_trunk_bw_fusions as b2

    dev = torch.device("cuda")
    model = _Wrap(_moe(dev))
    moe = model.m
    g5.patch_walnut_h4k4_g5_elem_fusions(model)
    if stack == "g5+b2":
        b2.patch_walnut_h4k4_g8_trunk_bw(model)
    try:
        z_pre0 = (torch.randn(1000, 256, device=dev) * 2).to(torch.bfloat16)
        dz_out = torch.randn(1000, 256, device=dev).to(torch.bfloat16)
        dlog = torch.randn(1000, 4, 16, device=dev)

        def run():
            z_pre = z_pre0.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z, logits = moe._router_logits(z_pre)
            torch.autograd.backward((z, logits), (dz_out, dlog))
            return z.detach(), logits.detach(), z_pre.grad.detach()

        ref = run()
        rep = g12.patch_walnut_h4k4_g12_router_norm(model)
        assert rep["router_modules"] == 1
        try:
            g12.G12_STATS.update(router_fused=0, router_fallback=0)
            out = run()
            assert g12.G12_STATS["router_fused"] == 1, g12.G12_STATS
            assert out[0].dtype == ref[0].dtype and out[1].dtype == ref[1].dtype == torch.float32
            assert float((out[0] != ref[0]).float().mean()) < 2e-3
            r1, r2 = _rel(out[1], ref[1]), _rel(out[2], ref[2])
            assert r1 < 2e-3 and r2 < 5e-3, (r1, r2)
            # ineligible -> exactly the installed router: per_group_norm off, FP32 input
            moe.per_group_norm = False
            r_off = run()
            assert g12.G12_STATS["router_fallback"] == 1
            g12.unpatch_walnut_h4k4_g12_router_norm(model)
            assert all(torch.equal(a, b) for a, b in zip(r_off, run()))
            moe.per_group_norm = True
            g12.patch_walnut_h4k4_g12_router_norm(model)
            z32 = z_pre0.float()
            with torch.no_grad():
                a = moe._router_logits(z32)
                prev = moe.__dict__[g12._ROUTER_TAG]
                b = prev(z32)
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        finally:
            while g12._STATE["router"]["refs"] > 0:
                g12.unpatch_walnut_h4k4_g12_router_norm(model)
        assert "_router_logits" not in moe.__dict__ or not (
            isinstance(moe.__dict__["_router_logits"], types.MethodType)
            and moe.__dict__["_router_logits"].__func__ is g12._g12_router_logits)
        assert all(torch.equal(a, b) for a, b in zip(ref, run())), "unpatch restores the installed router exactly"
    finally:
        if stack == "g5+b2":
            b2.unpatch_walnut_h4k4_g8_trunk_bw(model)
        g5.unpatch_walnut_h4k4_g5_elem_fusions(model)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_router_dropin_requires_per_group_aware_router() -> None:
    """The ae84b63 class method ignores `per_group_norm`; the drop-in must then not apply it either."""
    dev = torch.device("cuda")
    moe = _moe(dev)
    g12.patch_walnut_h4k4_g12_router_norm(moe)
    try:
        z_pre = torch.randn(64, 256, device=dev).to(torch.bfloat16)
        g12.G12_STATS.update(router_fused=0, router_fallback=0)
        with torch.no_grad():
            a = moe._router_logits(z_pre)
            b = type(moe)._router_logits(moe, z_pre)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and g12.G12_STATS["router_fallback"] == 1
    finally:
        g12.unpatch_walnut_h4k4_g12_router_norm(moe)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_router_patcher_refcount_and_buried() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5

    dev = torch.device("cuda")
    model = _Wrap(_moe(dev))
    moe = model.m
    g5.patch_walnut_h4k4_g5_elem_fusions(model)
    try:
        before = moe.__dict__["_router_logits"]
        assert g12.patch_walnut_h4k4_g12_router_norm(model)["refs"] == 1
        assert g12.patch_walnut_h4k4_g12_router_norm(model)["refs"] == 2
        assert moe.__dict__["_router_logits"].__func__ is g12._g12_router_logits
        assert g12.unpatch_walnut_h4k4_g12_router_norm(model)["refs"] == 1
        assert g12.unpatch_walnut_h4k4_g12_router_norm(model) == {"refs": 0, "restored": 1, "buried": 0}
        assert moe.__dict__["_router_logits"] == before
        # buried: a later wrapper on top of ours at unpatch time -> ours stays in its chain as a pass-through
        g12.patch_walnut_h4k4_g12_router_norm(model)
        ours = moe._router_logits
        moe._router_logits = lambda zp: ours(zp)
        assert g12.unpatch_walnut_h4k4_g12_router_norm(model)["buried"] == 1
        z_pre = torch.randn(64, 256, device=dev).to(torch.bfloat16)
        g12.G12_STATS.update(router_fused=0, router_fallback=0)
        with torch.no_grad():
            a = moe._router_logits(z_pre)
            b = before(z_pre)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and g12.G12_STATS["router_fused"] == 0
        g12.patch_walnut_h4k4_g12_router_norm(model)  # re-activates in place
        with torch.no_grad():
            moe._router_logits(z_pre)
        assert g12.G12_STATS["router_fused"] == 1
        g12.unpatch_walnut_h4k4_g12_router_norm(model)
        moe.__dict__["_router_logits"] = ours
        g12.patch_walnut_h4k4_g12_router_norm(model)
        g12.unpatch_walnut_h4k4_g12_router_norm(model)
        assert moe.__dict__["_router_logits"] == before
    finally:
        while g12._STATE["router"]["refs"] > 0:
            g12.unpatch_walnut_h4k4_g12_router_norm(model)
        g5.unpatch_walnut_h4k4_g5_elem_fusions(model)


# -------------------------------------------------------------------------------------------------------------------
# (2) misaligned-K Linear
# -------------------------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("k,n,bias", [(463, 256, False), (441, 128, True), (97, 64, True)])
def test_padk_linear_exact_semantics(k, n, bias) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(k, n, bias=bias), nn.Linear(256, 64), nn.Linear(13, 64), nn.Linear(100, 3)).to(dev)
    lin = model[0]
    x0 = torch.randn(4, 333, k, device=dev).to(torch.bfloat16)
    dy = torch.randn(4, 333, n, device=dev).to(torch.bfloat16)

    def run():
        x = x0.clone().requires_grad_(True)
        lin.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = lin(x)
        y.backward(dy)
        return y.detach(), x.grad.detach(), lin.weight.grad.detach(), (lin.bias.grad.detach() if bias else None)

    ref = run()
    rep = g12.patch_walnut_h4k4_g12_padk_linear(model)
    try:
        assert rep["padk_linears"] == [f"0({k}->{n})"], rep  # K % 8 == 0, K < 64 and N % 8 != 0 are left alone
        g12.G12_STATS.update(padk=0, padk_fallback=0)
        out = run()
        assert g12.G12_STATS["padk"] == 1
        assert out[0].dtype == torch.bfloat16 and out[0].shape == ref[0].shape and out[1].shape == x0.shape
        assert out[2].dtype == lin.weight.dtype and out[2].shape == lin.weight.shape
        # vs FP64 of the same BF16 operands: within BF16 output rounding (never worse than the align1 reference)
        wb = lin.weight.detach().to(torch.bfloat16).double()
        y64 = x0.double() @ wb.t() + (lin.bias.detach().to(torch.bfloat16).double() if bias else 0)
        gx64 = dy.double() @ wb
        gw64 = (dy.double().reshape(-1, n).t() @ x0.double().reshape(-1, k))
        for o, r, r64 in ((out[0], ref[0], y64), (out[1], ref[1], gx64), (out[2], ref[2], gw64)):
            assert _rel(o, r64) <= max(1.05 * _rel(r, r64), 2.5e-3), (_rel(o, r64), _rel(r, r64))
        if bias:
            assert _rel(out[3], ref[3]) < 1e-5
        # FP32 (no autocast) path: exact up to FP32 accumulation order
        assert type(lin) is g12._G12PadKLinear and all(type(m_) is nn.Linear for m_ in model[1:])
        with torch.no_grad():
            xf = x0.float()
            assert _rel(lin(xf), F.linear(xf, lin.weight, lin.bias)) < 1e-6
    finally:
        assert g12.unpatch_walnut_h4k4_g12_padk_linear(model)["restored"] == 1
    assert type(lin) is nn.Linear and "forward" not in lin.__dict__
    assert all(torch.equal(a, b) for a, b in zip(ref[:3], run()[:3])), "unpatch restores nn.Linear exactly"


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_padk_linear_compile_guards_stay_bounded() -> None:
    """Inside a fullgraph-compiled region, patch / unpatch toggles must hit two cached graphs (class guard), not
    recompile every time (instance `forward` patching did: Dynamo recompile limit in the 400M A/B)."""
    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(441, 256), nn.GELU()).to(dev)
    x = torch.randn(64, 441, device=dev)
    torch._dynamo.reset()
    cnt = {"n": 0}

    def backend(gm, ex):
        cnt["n"] += 1
        return gm.forward

    f = torch.compile(model, backend=backend, fullgraph=True)
    ref = model(x)
    try:
        for _ in range(6):
            g12.patch_walnut_h4k4_g12_padk_linear(model)
            assert _rel(f(x), ref) < 1e-6
            g12.unpatch_walnut_h4k4_g12_padk_linear(model)
            assert _rel(f(x), ref) < 1e-6
        assert cnt["n"] == 2, cnt
    finally:
        while g12._STATE["padk"]["refs"] > 0:
            g12.unpatch_walnut_h4k4_g12_padk_linear(model)
        torch._dynamo.reset()


# -------------------------------------------------------------------------------------------------------------------
# end-to-end mini model: fullgraph regional compile + DDP(static_graph)
# -------------------------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_e2e_mini_moe_ddp_static_graph() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5
    from gb300_speedup_lab.walnut_h4k4_lab import g8_trunk_bw_fusions as b2

    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(441, 256), _moe(dev), nn.Linear(256, 64)).to(dev)
    model = _Wrap(net)
    m_ref = copy.deepcopy(model)
    for mm in (model, m_ref):
        g5.patch_walnut_h4k4_g5_elem_fusions(mm)
        b2.patch_walnut_h4k4_g8_trunk_bw(mm)
    x = torch.randn(512, 441, device=dev)

    def step(mm):
        mm.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = mm(x)
        loss = y.float().square().mean()
        loss.backward()
        return y.detach().float(), {n: p.grad for n, p in mm.named_parameters()}

    y0, g0 = step(m_ref)
    rep = g12.patch_walnut_h4k4_g12(model)
    try:
        assert rep["router_norm"]["router_modules"] == 1 and len(rep["padk_linear"]["padk_linears"]) == 1
        g12.G12_STATS.update(router_fused=0, padk=0)
        y1, g1_ = step(model)
        assert g12.G12_STATS["router_fused"] >= 1 and g12.G12_STATS["padk"] >= 1
        cos = float((y0.flatten() @ y1.flatten()) / (y0.norm() * y1.norm()))
        assert cos > 0.999, cos
        for n_, gr in g0.items():
            if gr is not None and float(gr.norm()) > 0:
                assert g1_[n_] is not None and torch.isfinite(g1_[n_]).all(), n_
        did_init = False
        if not dist.is_initialized():
            with socket.socket() as sk:
                sk.bind(("127.0.0.1", 0))
                port = sk.getsockname()[1]
            dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
            did_init = True
        try:
            ddp = nn.parallel.DistributedDataParallel(model, device_ids=[dev.index or 0], static_graph=True,
                                                      find_unused_parameters=False)
            opt = torch.optim.AdamW([p for p in ddp.parameters() if p.requires_grad], lr=1e-4)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = ddp(x)
                loss = out.float().square().mean()
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
        finally:
            if did_init and dist.is_initialized():
                dist.destroy_process_group()
    finally:
        g12.unpatch_walnut_h4k4_g12(model, rep)
        for mm in (model, m_ref):
            b2.unpatch_walnut_h4k4_g8_trunk_bw(mm)
            g5.unpatch_walnut_h4k4_g5_elem_fusions(mm)


# -------------------------------------------------------------------------------------------------------------------
# ptxas: 0/0/0 B spills under -O3 and RA2, no divergent barriers, no atomics, SMEM <= 99 KiB
# -------------------------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_ptxas_sm103a_zero_spills_and_no_divergent_barriers() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    dev = torch.device("cuda")
    for (G, D) in ((4, 512), (2, 64), (8, 128), (1, 16)):
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            x = torch.randn(64, G * D, device=dev).to(dt)
            w = torch.randn(G, D, device=dev).to(dt)
            z, r = g12.g12_group_rmsnorm_affine_fwd(x, w, 1e-6)
            for nd in (True, False):
                g12.g12_group_rmsnorm_affine_bwd(x, x, w, r, nd)
    torch.cuda.synchronize()
    ks = g12.get_g12_compiled_kernels()
    assert len(ks) >= 24, list(ks)
    out_dir = CACHE_TMP / "ptxas_audit_g12"
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, ck in ks.items():
        assert int(ck.metadata.shared) <= 99 * 1024, key
        ptx = ck.asm["ptx"]
        assert "atom." not in ptx, key
        assert scan(ptx) == [], (key, "divergent barrier")
        assert tuple(ptxas_stats(ptx, tmp_dir=str(out_dir))[1:]) == (0, 0, 0), key
