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


def _drain_g12() -> None:
    """Test cleanup: drop every outstanding acquisition through the legacy process-wide path."""
    for kind, un in (("router", g12.unpatch_walnut_h4k4_g12_router_norm),
                     ("padk", g12.unpatch_walnut_h4k4_g12_padk_linear)):
        while g12._STATE[kind]["refs"] > 0:
            un(None)
        assert g12._STATE[kind]["acq"] == [] and g12._STATE[kind]["anon"] == 0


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
            _drain_g12()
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
    """A router class method that ignores `per_group_norm` (like ae84b63) must never get the per-group drop-in."""
    dev = torch.device("cuda")
    moe = _moe(dev)
    if g12._prev_honors_per_group(type(moe)._router_logits):
        # On newer PR-2K trees whose native class method honors `per_group_norm`, test a local unaware subclass.
        class _UnawareMoE(type(moe)):
            def _router_logits(self, z_pre):
                z = self.inner_norm(z_pre)
                rin = z.float().view(int(z.shape[0]), int(self.groups), int(self.d_g))
                return z, torch.einsum("tgd,gnd->tgn", rin, self.router_w.to(rin.dtype))

        moe.__class__ = _UnawareMoE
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
        assert g12.unpatch_walnut_h4k4_g12_router_norm(model) == {"refs": 0, "restored": 1, "buried": 0,
                                                                  "model_refs": 0}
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
        _drain_g12()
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
        # FP32 without autocast uses the original linear.
        assert type(lin) is g12._G12PadKLinear and all(type(m_) is nn.Linear for m_ in model[1:])
        with torch.no_grad():
            xf = x0.float()
            assert torch.equal(lin(xf), F.linear(xf, lin.weight, lin.bias))
    finally:
        assert g12.unpatch_walnut_h4k4_g12_padk_linear(model)["restored"] == 1
    assert type(lin) is nn.Linear and "forward" not in lin.__dict__
    assert all(torch.equal(a, b) for a, b in zip(ref[:3], run()[:3])), "unpatch restores nn.Linear exactly"


_PADK_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA, reason="CUDA required"))]


class _PadKCPUInput(torch.Tensor):
    """Exercise the CUDA dispatch predicate on CPU. All operators still use real CPU storage and kernels."""
    __torch_function__ = torch._C._disabled_torch_function_impl

    @property
    def is_cuda(self):
        return True


@pytest.mark.filterwarnings("ignore:Initializing zero-element tensors is a no-op:UserWarning")
@pytest.mark.parametrize("k,shape", [(0, (128, 0)), (97, (97,)), (97, (0, 97)), (97, (2, 0, 97))])
def test_padk_linear_zero_width_vector_and_empty_fallback(k, shape):
    lin = g12._G12PadKLinear(k, 16, dtype=torch.bfloat16)
    x = torch.randn(shape, dtype=torch.bfloat16).as_subclass(_PadKCPUInput)
    expected = F.linear(x, lin.weight, lin.bias)
    g12.G12_STATS.update(padk=0, padk_fallback=0)
    assert torch.equal(lin(x), expected)
    assert g12.G12_STATS["padk"] == 0 and g12.G12_STATS["padk_fallback"] == 1
    compiled = torch.compile(lin, backend="eager", fullgraph=True)
    assert torch.equal(compiled(x), expected)


@pytest.mark.parametrize("shape", [(), (256, 98)], ids=["scalar", "wrong_final_dim"])
def test_padk_linear_preserves_native_shape_error(shape):
    lin = g12._G12PadKLinear(97, 16, dtype=torch.bfloat16)
    x = torch.randn(shape, dtype=torch.bfloat16).as_subclass(_PadKCPUInput)
    with pytest.raises(RuntimeError) as native:
        F.linear(x, lin.weight, lin.bias)
    g12.G12_STATS.update(padk=0, padk_fallback=0)
    with pytest.raises(RuntimeError) as actual:
        lin(x)
    assert str(actual.value) == str(native.value)
    assert g12.G12_STATS["padk"] == 0 and g12.G12_STATS["padk_fallback"] == 1


@pytest.mark.parametrize("dev", _PADK_DEVICES)
def test_padk_linear_dynamic_fullgraph_row_threshold(dev):
    lin = g12._G12PadKLinear(97, 16, device=dev, dtype=torch.bfloat16)
    executed = []

    def backend(gm, example_inputs):
        pads = sum(getattr(node.target, "__name__", None) == "pad" for node in gm.graph.nodes)

        def run(*args):
            # Record the selected graph on every call, including cached graph reuse.
            executed.append(pads)
            return gm(*args)

        return run

    torch._dynamo.reset()
    try:
        compiled = torch.compile(lin, backend=backend, fullgraph=True, dynamic=True)
        for rows in (127, 128, 129, 127):
            x = torch.randn(rows, 97, device=dev, dtype=torch.bfloat16)
            if dev == "cpu":
                x = x.as_subclass(_PadKCPUInput)
            assert torch.equal(compiled(x), lin(x))
        assert executed == [0, 2, 2, 0]
    finally:
        torch._dynamo.reset()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_padk_linear_fp16_input_cuda_bf16_autocast_grad_parity():
    torch.manual_seed(79)
    lin = g12._G12PadKLinear(97, 64, device="cuda")
    x = torch.randn(256, 97, device="cuda", dtype=torch.float16, requires_grad=True)
    dy = torch.randn(256, 64, device="cuda", dtype=torch.bfloat16)
    g12.G12_STATS.update(padk=0, padk_fallback=0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = F.linear(x, lin.weight, lin.bias)
        actual = lin(x)
    assert g12.G12_STATS["padk"] == 1 and g12.G12_STATS["padk_fallback"] == 0
    assert actual.dtype == expected.dtype == torch.bfloat16
    targets = (x, lin.weight, lin.bias)
    ref_grads = torch.autograd.grad(expected, targets, dy)
    grads = torch.autograd.grad(actual, targets, dy)
    for a, r in zip((actual, *grads), (expected, *ref_grads)):
        assert a.dtype == r.dtype and a.shape == r.shape
        assert _rel(a, r) < 5e-3


@pytest.mark.parametrize("dev", _PADK_DEVICES)
@pytest.mark.parametrize("shape,dtype,amp,pad", [
    ((3, 16), torch.bfloat16, False, False),
    ((127,), torch.float16, False, False),
    ((48,), torch.float32, True, False),
    ((512,), torch.float32, False, False),
    ((512,), torch.float64, True, False),
    ((4, 32), torch.bfloat16, False, True),
    ((256,), torch.float16, False, True),
    ((3, 77), torch.float32, True, True),
])
def test_padk_linear_skips_fp32_and_small_rows_and_preserves_bf16_large_rows(dev, shape, dtype, amp, pad):
    lin = nn.Linear(390, 128, device=dev, dtype=dtype)
    x = torch.randn(*shape, 390, device=dev, dtype=dtype)
    if dev == "cpu":
        x = x.as_subclass(_PadKCPUInput)
        pad = pad and not amp  # CPU autocast must never enable CUDA padding.
    g12.patch_walnut_h4k4_g12_padk_linear(lin)
    try:
        g12.G12_STATS.update(padk=0, padk_fallback=0)
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            actual = lin(x)
            if pad:
                expected = F.linear(F.pad(x, (0, 2)), F.pad(lin.weight, (0, 2)), lin.bias)
            else:
                expected = F.linear(x, lin.weight, lin.bias)
        assert torch.equal(actual, expected)
        assert g12.G12_STATS["padk"] == int(pad)
        assert g12.G12_STATS["padk_fallback"] == int(not pad)
    finally:
        assert g12.unpatch_walnut_h4k4_g12_padk_linear(lin)["restored"] == 1


@pytest.mark.parametrize("dev", _PADK_DEVICES)
def test_padk_linear_double_weight_preserves_dtype_error(dev):
    lin = nn.Linear(390, 128, device=dev, dtype=torch.float64)
    x = torch.randn(128, 390, device=dev, dtype=torch.bfloat16)
    if dev == "cpu":
        x = x.as_subclass(_PadKCPUInput)
    g12.patch_walnut_h4k4_g12_padk_linear(lin)
    try:
        g12.G12_STATS.update(padk=0, padk_fallback=0)
        with torch.autocast(dev, dtype=torch.bfloat16), pytest.raises(RuntimeError, match="dtype"):
            lin(x)
        assert g12.G12_STATS["padk"] == 0 and g12.G12_STATS["padk_fallback"] == 1
    finally:
        g12.unpatch_walnut_h4k4_g12_padk_linear(lin)


@pytest.mark.parametrize("dev", _PADK_DEVICES)
def test_padk_linear_compile_guards_stay_bounded(dev) -> None:
    """Inside a fullgraph-compiled region, patch / unpatch toggles must hit two cached graphs (class guard), not
    recompile every time (instance `forward` patching did: Dynamo recompile limit in the 400M A/B)."""
    _check_padk_compile_guards(dev, 64, torch.float32, padded=False)


@pytest.mark.parametrize("dev", _PADK_DEVICES)
def test_padk_linear_compile_guards_stay_bounded_bf16_active_path(dev) -> None:
    _check_padk_compile_guards(dev, 256, torch.bfloat16, padded=True)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_padk_linear_compile_guards_cuda_autocast() -> None:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _check_padk_compile_guards("cuda", 256, torch.float32, padded=True)


def _check_padk_compile_guards(dev, rows, dtype, *, padded):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(441, 256), nn.GELU()).to(device=dev, dtype=dtype)
    x = torch.randn(rows, 441, device=dev, dtype=dtype)
    if dev == "cpu" and padded:
        x = x.as_subclass(_PadKCPUInput)
    torch._dynamo.reset()
    cnt = {"n": 0}
    pad_counts = []

    def backend(gm, ex):
        cnt["n"] += 1
        pad_counts.append(sum(getattr(node.target, "__name__", None) == "pad" for node in gm.graph.nodes))
        return gm.forward

    f = torch.compile(model, backend=backend, fullgraph=True)
    ref = model(x)
    patched_ref = ref
    if padded:
        patched_ref = model[1](F.linear(F.pad(x, (0, 7)), F.pad(model[0].weight, (0, 7)), model[0].bias))
    try:
        for _ in range(6):
            g12.patch_walnut_h4k4_g12_padk_linear(model)
            assert torch.equal(f(x), patched_ref)
            g12.unpatch_walnut_h4k4_g12_padk_linear(model)
            assert torch.equal(f(x), ref)
        assert cnt["n"] == 2, cnt
        assert pad_counts == [2 if padded else 0, 0]
    finally:
        _drain_g12()
        torch._dynamo.reset()


@pytest.mark.parametrize("dev", _PADK_DEVICES)
@pytest.mark.parametrize("b,k,t", [(1, 3, 16), (4, 4, 16)])
def test_padk_linear_objbank_presence_and_compic2_inductor_zero_nan_grads(dev, b, k, t):
    """G79-A2: keep the FP32 cat -> LayerNorm -> fc1 path intact for amax backward under outer BF16 AMP."""
    from second_opt.vos.object_bank_v1 import DecoderCompIC2Branch, DecoupledPresenceHead

    torch.manual_seed(79)
    heads = nn.ModuleDict({
        "pos_drm_presence": DecoupledPresenceHead(16, hidden_dim=128),
        "decoder_compic2": DecoderCompIC2Branch(16, 8, comp_dim=8, hidden_dim=8),
        # The real head has only fc1 and scalar readouts. Exercise a second eligible
        # projection on its hidden state and auxiliary logit without replacing the head.
        "fc2": nn.Linear(129, 16),
    }).to(dev)
    rows = b * k * t
    tap = torch.randn(b, t, 4, 4, 16, device=dev, requires_grad=True)
    f4 = torch.randn(rows, 16, 4, 4, device=dev, requires_grad=True)
    f8 = torch.randn(rows, 8, 4, 4, device=dev, requires_grad=True)
    inputs = dict(taps=[tap], f4=f4, f8=f8, B=b, K=k, T=t, out_hw=(4, 4),
                  logits_full=torch.randn(rows, 1, 4, 4, device=dev),
                  occ_logits=torch.randn(b * k, t, 1, device=dev),
                  prompt_mask=torch.rand(b * k, 1, 4, 4, device=dev))

    def decode(inputs):
        comp = heads["decoder_compic2"](**inputs)
        mid = dict(comp, r_trig=inputs["occ_logits"])
        pres = heads["pos_drm_presence"](**inputs, objbank_mid_out=mid)
        with torch.autocast(dev, enabled=False):
            projected = heads["fc2"](torch.cat([pres["presence_hidden"], pres["aux_presence_logit"]], dim=-1))
        # Both residual heads start at zero. Supervise the auxiliary outputs to drive upstream gradients.
        return (pres["aux_presence_logit"], pres["occ_logits"], comp["logits_full"],
                comp["occ_logits"], comp["comp_hidden"], projected)

    # Compiled code skips G12_STATS. Inspect the actual operands sent to Inductor instead.
    inductor = torch._dynamo.lookup_backend("inductor")
    projections = []

    def backend(gm, example_inputs):
        for node in gm.graph.nodes:
            if node.target is F.linear:
                x = node.args[0].meta["example_value"]
                if x.shape[-1] >= 128:
                    projections.append((x.numel() // x.shape[-1], x.shape[-1], x.dtype))
        return inductor(gm, example_inputs)

    def step():
        with torch.autocast(dev, dtype=torch.bfloat16):
            outputs = compiled(inputs)
        assert outputs[0].dtype == outputs[-1].dtype == torch.float32
        loss = sum(y.float().square().mean() for y in outputs)
        targets = dict(tap=tap, f4=f4, f8=f8, **dict(heads.named_parameters()))
        grads = torch.autograd.grad(loss, tuple(targets.values()))
        assert grads[0].count_nonzero() > 0
        result = {f"output_{i}": y.detach() for i, y in enumerate(outputs)}
        result.update(zip(targets, grads))
        for name, value in result.items():
            assert torch.isfinite(value).all(), name
        return result

    _drain_g12()
    torch._dynamo.reset()
    try:
        compiled = torch.compile(decode, backend=backend, fullgraph=True)
        ref = step()
        projections.clear()
        report = g12.patch_walnut_h4k4_g12_padk_linear(heads)
        try:
            assert report["padk_linears"] == ["pos_drm_presence.fc1(390->128)", "fc2(129->16)"]
            actual = step()
            assert (rows, 390, torch.float32) in projections
            assert (rows, 129, torch.float32) in projections
            for name, value in ref.items():
                if dev == "cuda" and ".conv" in name:
                    # cuDNN Conv2d weight backward uses nondeterministic atomics on CUDA.
                    torch.testing.assert_close(actual[name], value, rtol=1e-4, atol=1e-5)
                else:
                    assert torch.equal(actual[name], value), name
        finally:
            released = g12.unpatch_walnut_h4k4_g12_padk_linear(heads)
        assert released == {"restored": 2, "refs": 0, "model_refs": 0}
        assert type(heads["pos_drm_presence"].fc1) is type(heads["fc2"]) is nn.Linear
        assert not g12._STATE["padk"]["mods"] and not g12._STATE["padk"]["acq"]
    finally:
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


# -------------------------------------------------------------------------------------------------------------------
# G17-A1 Fix #5: per-module refcounting (CPU-runnable state machine, GPU bit-identity) + torch.inference_mode()
# -------------------------------------------------------------------------------------------------------------------

DEVS = ["cpu"] + (["cuda"] if CUDA else [])
_UN_R = g12.unpatch_walnut_h4k4_g12_router_norm
_P_R = g12.patch_walnut_h4k4_g12_router_norm
_UN_K = g12.unpatch_walnut_h4k4_g12_padk_linear
_P_K = g12.patch_walnut_h4k4_g12_padk_linear


def _mk(dev):
    """Model with one GMoE router (`m[1]`) and one padK-eligible Linear (`m[0]`, 441 -> 256)."""
    torch.manual_seed(0)
    return _Wrap(nn.Sequential(nn.Linear(441, 256), _moe(dev)).to(dev))


def _snap(model) -> tuple:
    """Exact instance surface of the two patch targets: the router module's `__dict__` keys + router object, and the
    Linear's class + `__dict__` keys."""
    moe, lin = model.m[1], model.m[0]
    return (frozenset(moe.__dict__), moe.__dict__.get("_router_logits"), type(lin), frozenset(lin.__dict__))


def _router_active(moe) -> bool:
    return g12._ROUTER_TAG in moe.__dict__ and "_g12_router_off" not in moe.__dict__


def _padk_on(lin) -> bool:
    return type(lin) is g12._G12PadKLinear


def _assert_state(models: dict, counts: dict, clean: dict) -> None:
    for k, m in models.items():
        on = counts[k] > 0
        assert _router_active(m.m[1]) == on and _padk_on(m.m[0]) == on, (k, counts)
        if not on:
            assert _snap(m) == clean[k], k  # exact original restored: zero residue on the instance


@pytest.mark.parametrize("dev", DEVS)
def test_per_model_refcount_unpatch_a_never_touches_b(dev) -> None:
    _drain_g12()
    A, B = _mk(dev), _mk(dev)
    ca, cb = _snap(A), _snap(B)
    try:
        assert _P_R(A) == {"router_modules": 1, "refs": 1, "model_refs": 1}
        assert _P_K(A)["padk_linears"] == ["m.0(441->256)"]
        assert _P_R(B) == {"router_modules": 1, "refs": 2, "model_refs": 1}
        _P_K(B)
        sb = _snap(B)
        assert _UN_R(A) == {"restored": 1, "buried": 0, "refs": 1, "model_refs": 0}
        assert _UN_K(A) == {"restored": 1, "refs": 1, "model_refs": 0}
        assert _snap(A) == ca and "_router_logits" not in A.m[1].__dict__, "A fully restored"
        assert _snap(B) == sb and _router_active(B.m[1]) and _padk_on(B.m[0]), "B untouched"
        # releasing A again is a no-op (A holds nothing): never steals B's reference
        assert _UN_R(A) == {"restored": 0, "buried": 0, "refs": 1, "model_refs": 0}
        assert _UN_K(A) == {"restored": 0, "refs": 1, "model_refs": 0}
        assert _snap(B) == sb
        assert _UN_R(B)["restored"] == 1 and _UN_K(B)["restored"] == 1
        assert _snap(B) == cb
        for kind in ("router", "padk"):
            st = g12._STATE[kind]
            assert st["refs"] == 0 and st["acq"] == [] and st["anon"] == 0 and st["mods"] == {}
    finally:
        _drain_g12()


@pytest.mark.parametrize("dev", DEVS)
def test_per_model_refcount_interleaved_orders(dev) -> None:
    import itertools

    _drain_g12()
    models = {"A": _mk(dev), "B": _mk(dev), "C": _mk(dev)}
    clean = {k: _snap(m) for k, m in models.items()}
    acqs = ["A", "B", "A", "C", "B"]
    try:
        for p_order in itertools.permutations(range(len(acqs)), len(acqs)):
            if p_order[0] > 1:  # 48 patch orders x matching release orders is plenty (all release orders below)
                continue
            counts = {k: 0 for k in models}
            for i in p_order:
                k = acqs[i]
                rep = g12.patch_walnut_h4k4_g12(models[k])
                counts[k] += 1
                assert rep["router_norm"]["model_refs"] == counts[k] == rep["padk_linear"]["model_refs"]
                assert rep["router_norm"]["refs"] == sum(counts.values())
                _assert_state(models, counts, clean)
            rel = [acqs[i] for i in reversed(p_order)] if p_order[1] % 2 else [acqs[i] for i in p_order]
            for k in rel:
                rep = g12.unpatch_walnut_h4k4_g12(models[k])
                counts[k] -= 1
                assert rep["router_norm"]["model_refs"] == counts[k] == rep["padk_linear"]["model_refs"]
                assert rep["router_norm"]["refs"] == sum(counts.values()) == g12._STATE["padk"]["refs"]
                _assert_state(models, counts, clean)
            assert all(_snap(m) == clean[k] for k, m in models.items())
            assert g12._STATE["router"]["mods"] == {} and g12._STATE["padk"]["mods"] == {}
    finally:
        _drain_g12()


@pytest.mark.parametrize("dev", DEVS)
def test_model_none_keeps_legacy_process_wide_semantics(dev) -> None:
    """`unpatch(None)` == the old single global refcount, step for step (randomized patch / None-release sequences,
    plus the mixed model / None sequences whose legacy outcome is fixed)."""
    import random

    _drain_g12()
    models = {"A": _mk(dev), "B": _mk(dev)}
    clean = {k: _snap(m) for k, m in models.items()}
    rng = random.Random(1234)
    try:
        g, live = 0, set()  # legacy model: global count g; models patched since the last g == 0
        for _ in range(160):
            if rng.random() < 0.5:
                k = rng.choice("AB")
                rep = g12.patch_walnut_h4k4_g12(models[k])
                g += 1
                live.add(k)
                assert rep["router_norm"]["refs"] == g == rep["padk_linear"]["refs"]
            else:
                rep = g12.unpatch_walnut_h4k4_g12(None)
                if g == 0:
                    assert rep["router_norm"] == {"refs": 0, "restored": 0, "buried": 0}
                    assert rep["padk_linear"] == {"refs": 0, "restored": 0}
                else:
                    g -= 1
                    n_live = len(live)
                    if g == 0:
                        live.clear()
                    assert rep["router_norm"]["refs"] == g == rep["padk_linear"]["refs"]
                    assert rep["router_norm"]["restored"] == (n_live if g == 0 else 0)
            _assert_state(models, {k: int(k in live) for k in models}, clean)
        _drain_g12()
        assert all(_snap(m) == clean[k] for k, m in models.items())
        # mixed: legacy restored everything when the global count hit 0, whoever released last
        A, B = models["A"], models["B"]
        _P_R(A), _P_R(B)
        assert _UN_R(None) == {"restored": 0, "buried": 0, "refs": 1}
        assert _router_active(A.m[1]) and _router_active(B.m[1])
        assert _UN_R(A) == {"restored": 2, "buried": 0, "refs": 0, "model_refs": 0}
        assert _snap(A)[:2] == clean["A"][:2] and _snap(B)[:2] == clean["B"][:2]
        _P_K(A), _P_K(A)
        assert _UN_K(A) == {"restored": 0, "refs": 1, "model_refs": 1}
        assert _UN_K(None) == {"restored": 1, "refs": 0}
        assert _UN_K(None) == {"restored": 0, "refs": 0}
    finally:
        _drain_g12()


@pytest.mark.parametrize("dev", DEVS)
def test_shared_module_wrapper_matching_and_unrelated_noop(dev) -> None:
    _drain_g12()
    torch.manual_seed(0)
    moe = _moe(dev)
    k0 = frozenset(moe.__dict__)
    try:
        A, B = _Wrap(moe), _Wrap(moe)  # two models sharing one GMoE
        _P_R(A), _P_R(B)
        assert g12._STATE["router"]["mods"][id(moe)][1] == 2
        assert _UN_R(A)["restored"] == 0 and _router_active(moe), "shared module stays patched while B holds it"
        assert _UN_R(B)["restored"] == 1 and frozenset(moe.__dict__) == k0
        # a fresh temporary wrapper matches the acquisition whose modules it contains; an outer wrapper matches the root
        _P_R(_Wrap(moe))
        assert _UN_R(_Wrap(moe)) == {"restored": 1, "buried": 0, "refs": 0, "model_refs": 0}
        _P_R(moe)
        assert _UN_R(nn.Sequential(_Wrap(moe)))["restored"] == 1 and frozenset(moe.__dict__) == k0
        # an unrelated model releases nothing
        _P_R(A)
        C = _Wrap(_moe(dev))
        assert _UN_R(C) == {"restored": 0, "buried": 0, "refs": 1, "model_refs": 0} and _router_active(moe)
        # DDP / torch.compile-style wrappers unwrap to the same root
        class _DDPLike(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.module = m
        assert _UN_R(_DDPLike(A))["restored"] == 1 and frozenset(moe.__dict__) == k0
    finally:
        _drain_g12()


@pytest.mark.parametrize("dev", DEVS)
def test_per_model_buried_and_legacy_retry(dev) -> None:
    _drain_g12()
    A, B = _mk(dev), _mk(dev)
    ca, cb = _snap(A), _snap(B)
    try:
        _P_R(A), _P_R(B)
        ours_b = B.m[1]._router_logits
        B.m[1]._router_logits = lambda zp: ours_b(zp)  # a later third-party wrapper on top of ours (B only)
        assert _UN_R(B) == {"restored": 0, "buried": 1, "refs": 1, "model_refs": 0}
        assert not _router_active(B.m[1]) and g12._ROUTER_TAG in B.m[1].__dict__ and _router_active(A.m[1])
        assert _UN_R(A) == {"restored": 1, "buried": 0, "refs": 0, "model_refs": 0}
        assert _snap(A) == ca and "_g12_router_off" in B.m[1].__dict__, "A's release never retries B's buried entry"
        B.m[1].__dict__["_router_logits"] = ours_b  # third party unwinds: ours on top again (still a pass-through)
        _P_R(B)
        assert _router_active(B.m[1])
        assert _UN_R(B)["restored"] == 1 and _snap(B) == cb
        # legacy: a process-wide release that drops the count to 0 retries every buried entry (pass-through -> exact)
        _P_R(B)
        ours_b = B.m[1]._router_logits
        B.m[1]._router_logits = lambda zp: ours_b(zp)
        assert _UN_R(B)["buried"] == 1
        B.m[1].__dict__["_router_logits"] = ours_b
        _P_R(A)
        assert _UN_R(None) == {"restored": 2, "buried": 0, "refs": 0}
        assert _snap(A) == ca and _snap(B) == cb and g12._STATE["router"]["mods"] == {}
    finally:
        _drain_g12()


@pytest.mark.parametrize("dev", DEVS)
def test_deepcopy_twin_is_decoupled_and_adoptable(dev) -> None:
    _drain_g12()
    A = _mk(dev)
    ca = _snap(A)
    try:
        g12.patch_walnut_h4k4_g12(A)
        T = copy.deepcopy(A)
        tm = T.m[1]
        assert _router_active(tm) and _padk_on(T.m[0])
        assert tm.__dict__[g12._ROUTER_TAG].__self__ is tm and tm.__dict__["_router_logits"].__self__ is tm
        st_t = _snap(T)
        rep = g12.unpatch_walnut_h4k4_g12(A)
        assert rep["router_norm"]["restored"] == 1 and rep["padk_linear"]["restored"] == 1 and _snap(A) == ca
        assert _snap(T) == st_t and _router_active(tm) and _padk_on(T.m[0]), "twin keeps its inherited patch"
        assert g12._STATE["router"]["refs"] == 0 and g12._STATE["router"]["mods"] == {}
        prev_t = tm.__dict__[g12._ROUTER_TAG]
        rep = g12.patch_walnut_h4k4_g12(T)  # adopt (no double wrap)
        assert rep["router_norm"]["model_refs"] == 1 and tm.__dict__[g12._ROUTER_TAG] is prev_t
        rep = g12.unpatch_walnut_h4k4_g12(T)
        assert rep["router_norm"]["restored"] == 1 and rep["padk_linear"]["restored"] == 1
        assert _snap(T) == ca, "twin restored to the exact unpatched surface"
        # and the reverse: unpatching the twin never touches the source
        g12.patch_walnut_h4k4_g12(A)
        T2 = copy.deepcopy(A)
        g12.patch_walnut_h4k4_g12(T2)
        g12.unpatch_walnut_h4k4_g12(T2)
        assert _router_active(A.m[1]) and _padk_on(A.m[0]) and _snap(T2) == ca
        g12.unpatch_walnut_h4k4_g12(A)
        assert _snap(A) == ca
    finally:
        _drain_g12()


def _router_run(moe, z_pre0, dz_out, dlog):
    z_pre = z_pre0.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        z, logits = moe._router_logits(z_pre)
    torch.autograd.backward((z, logits), (dz_out, dlog))
    return z.detach(), logits.detach(), z_pre.grad.detach()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_gpu_unpatch_a_keeps_b_bit_identical_and_restores_a_exactly() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5

    _drain_g12()
    dev = torch.device("cuda")
    A, B = _mk(dev), _mk(dev)
    g5.patch_walnut_h4k4_g5_elem_fusions(A)
    g5.patch_walnut_h4k4_g5_elem_fusions(B)
    gen = torch.Generator(device=dev).manual_seed(3)
    z0 = (torch.randn(1000, 256, device=dev, generator=gen) * 2).to(torch.bfloat16)
    dz = torch.randn(1000, 256, device=dev, generator=gen).to(torch.bfloat16)
    dl = torch.randn(1000, 4, 16, device=dev, generator=gen)
    x = torch.randn(3, 77, 441, device=dev, generator=gen).to(torch.bfloat16)
    dy = torch.randn(3, 77, 256, device=dev, generator=gen).to(torch.bfloat16)

    def lin_run(m):
        xx = x.clone().requires_grad_(True)
        m.m[0].zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = m.m[0](xx)
        y.backward(dy)
        return y.detach(), xx.grad.detach(), m.m[0].weight.grad.detach()

    try:
        ref_a = _router_run(A.m[1], z0, dz, dl) + lin_run(A)
        g12.patch_walnut_h4k4_g12(A)
        g12.patch_walnut_h4k4_g12(B)
        g12.G12_STATS.update(router_fused=0, padk=0)
        out_b = _router_run(B.m[1], z0, dz, dl) + lin_run(B)
        assert g12.G12_STATS["router_fused"] == 1 and g12.G12_STATS["padk"] == 1
        g12.unpatch_walnut_h4k4_g12(A)
        out_b2 = _router_run(B.m[1], z0, dz, dl) + lin_run(B)
        assert g12.G12_STATS["router_fused"] == 2 and g12.G12_STATS["padk"] == 2, "B still fused after A's release"
        assert all(torch.equal(a, b) for a, b in zip(out_b, out_b2)), "B bit-identical across A's unpatch"
        out_a = _router_run(A.m[1], z0, dz, dl) + lin_run(A)
        assert g12.G12_STATS["router_fused"] == 2 and g12.G12_STATS["padk"] == 2, "A no longer fused"
        assert all(torch.equal(a, b) for a, b in zip(ref_a, out_a)), "A restored exactly (bit-identical to pre-G12)"
        # deepcopy twin of B: decoupled from B's release, bit-identical to B while fused
        T = copy.deepcopy(B)
        out_t = _router_run(T.m[1], z0, dz, dl) + lin_run(T)
        assert all(torch.equal(a, b) for a, b in zip(out_b, out_t))
        g12.unpatch_walnut_h4k4_g12(B)
        out_t2 = _router_run(T.m[1], z0, dz, dl) + lin_run(T)
        assert all(torch.equal(a, b) for a, b in zip(out_t, out_t2)), "twin unaffected by B's release"
    finally:
        _drain_g12()
        g5.unpatch_walnut_h4k4_g5_elem_fusions(B)
        g5.unpatch_walnut_h4k4_g5_elem_fusions(A)


def _no_tensor_globals() -> None:
    """g12 keeps no module-level tensor state (so nothing created under inference_mode can leak into grad mode)."""
    for k, v in vars(g12).items():
        assert not isinstance(v, torch.Tensor), k
        if isinstance(v, dict):
            assert not any(isinstance(t, torch.Tensor) for t in v.values()), k


@pytest.mark.parametrize("dev", DEVS)
def test_inference_mode_patcher_and_forward(dev) -> None:
    """Patch / forward / unpatch entirely under `torch.inference_mode()` (no `_version` / in-place on inference
    tensors anywhere in g12), outputs == no_grad outputs bitwise, then a grad-mode step still works."""
    _drain_g12()
    m = _mk(dev)
    clean = _snap(m)
    torch.manual_seed(5)
    x = torch.randn(4, 441, device=dev)
    z = torch.randn(64, 256, device=dev)
    try:
        with torch.no_grad():
            g12.patch_walnut_h4k4_g12(m)
            ref_y, ref_r = m.m[0](x), m.m[1]._router_logits(z)
            g12.unpatch_walnut_h4k4_g12(m)
        with torch.inference_mode():
            rep = g12.patch_walnut_h4k4_g12(m)
            assert rep["router_norm"]["router_modules"] == 1 and len(rep["padk_linear"]["padk_linears"]) == 1
            y, r = m.m[0](x), m.m[1]._router_logits(z)
            assert y.is_inference() and torch.equal(y, ref_y)
            assert torch.equal(r[0], ref_r[0]) and torch.equal(r[1], ref_r[1])
            g12.unpatch_walnut_h4k4_g12(m)
        assert _snap(m) == clean
        assert not any(p.is_inference() for p in m.parameters()) and not any(b.is_inference() for b in m.buffers())
        g12.patch_walnut_h4k4_g12(m)
        xg = x.clone().requires_grad_(True)
        m.m[0](xg).square().mean().backward()
        assert xg.grad is not None and torch.isfinite(xg.grad).all()
        _no_tensor_globals()
    finally:
        _drain_g12()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_gpu_inference_mode_custom_ops_and_fused_paths() -> None:
    """GPU-only paths under `torch.inference_mode()`: the fused fwd / bwd custom ops (eager + fullgraph compile), the
    fused router (on G5 + G8-B2), padK under autocast, and the full mini model; all == no_grad bitwise; then a
    grad-mode step afterwards on the same model / process state."""
    from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5
    from gb300_speedup_lab.walnut_h4k4_lab import g8_trunk_bw_fusions as b2

    _drain_g12()
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(7)
    x = (torch.randn(300, 4 * 64, device=dev, generator=gen) * 2).to(torch.bfloat16)
    w = (1 + 0.1 * torch.randn(4, 64, device=dev, generator=gen)).to(torch.bfloat16)
    dz = torch.randn_like(x)
    with torch.no_grad():
        z_ref, r_ref = g12.g12_group_rmsnorm_affine_fwd(x, w, 1e-6)
        b_ref = g12.g12_group_rmsnorm_affine_bwd(dz, x, w, r_ref, True)
    with torch.inference_mode():
        xi, wi, dzi = x.clone(), w.clone(), dz.clone()  # inference tensors as op inputs
        z_i, r_i = g12.g12_group_rmsnorm_affine_fwd(xi, wi, 1e-6)
        b_i = g12.g12_group_rmsnorm_affine_bwd(dzi, xi, wi, r_i, True)
        assert z_i.is_inference() and torch.equal(z_i, z_ref) and torch.equal(r_i, r_ref)
        assert torch.equal(b_i[0], b_ref[0]) and torch.equal(b_i[1], b_ref[1])
        torch._dynamo.reset()
        f = torch.compile(lambda a_, b_: g12.g12_group_rmsnorm_affine(a_, b_, 1e-6), fullgraph=True)
        assert torch.equal(f(xi, wi), z_ref)
    torch._dynamo.reset()
    # grad mode after inference-mode first use of the ops: autograd still works and matches eager-before
    xg, wg = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    g12.g12_group_rmsnorm_affine(xg, wg, 1e-6).backward(dz)
    assert torch.equal(xg.grad, b_ref[0]) and torch.equal(wg.grad, b_ref[1])

    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(441, 256), _moe(dev), nn.Linear(256, 64)).to(dev)
    model = _Wrap(net)
    g5.patch_walnut_h4k4_g5_elem_fusions(model)
    b2.patch_walnut_h4k4_g8_trunk_bw(model)
    xin = torch.randn(512, 441, device=dev, generator=gen)
    z0 = (torch.randn(1000, 256, device=dev, generator=gen) * 2).to(torch.bfloat16)
    try:
        g12.patch_walnut_h4k4_g12(model)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_ng = model(xin)
            r_ng = net[1]._router_logits(z0)
            l_ng = net[0](xin)
        g12.G12_STATS.update(router_fused=0, padk=0)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_im = model(xin)
            r_im = net[1]._router_logits(z0)
            l_im = net[0](xin)
        assert g12.G12_STATS["router_fused"] >= 2 and g12.G12_STATS["padk"] >= 2, g12.G12_STATS
        assert y_im.is_inference() and torch.equal(y_im, y_ng)
        assert torch.equal(r_im[0], r_ng[0]) and torch.equal(r_im[1], r_ng[1]) and torch.equal(l_im, l_ng)
        # training step after inference: no inference tensor leaked into params / buffers / process state
        assert not any(p.is_inference() for p in model.parameters())
        assert not any(b.is_inference() for b in model.buffers())
        _no_tensor_globals()
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(xin).float().square().mean()
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters()
                                            if p.grad is not None)
    finally:
        _drain_g12()
        b2.unpatch_walnut_h4k4_g8_trunk_bw(model)
        g5.unpatch_walnut_h4k4_g5_elem_fusions(model)
