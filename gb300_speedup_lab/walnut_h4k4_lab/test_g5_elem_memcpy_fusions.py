"""Bug-gate test suite for Task G5 Part B (`g5_elem_memcpy_fusions.py`).

1. Hygiene: no forbidden deps, atomic-free Triton kernels, no data-dependent while loops, CPU-only patch roundtrip.
2. Fused SwiGLU op: forward + backward BIT-IDENTICAL to eager `F.silu(g) * u` autograd (BF16 / FP16 / FP32, odd sizes,
   3D leading dims, extreme magnitudes incl. +-inf/NaN propagation), FP64 gradcheck of the registered autograd,
   AutocastCUDA dtype contract, `SwiGLUMLP` module-level bit parity (output + every grad).
3. Router cast-view op: `VideoGroupedMoE` forward + every grad bit-identical to upstream; strided-cast op vs reference.
4. G4 `_gmm_k` empty-expert masked zeroing: bit-identical to the `torch.where` version (leading / trailing / all /
   no empty experts) and the G4 BF16 backward op is bit-identical with the swap installed.
5. G1 materialize-grads wrapper: installed / restored with refcounts; mini-model grads bit-identical.
6. Patcher: idempotent, reversible, refcounted across two models.
7. `torch.compile(fullgraph=True)` + `DDP(static_graph=True)` multi-step on mini GMoE CorrHyena (HHAA + HAHA)
   with G1 ALL + G4 + G5 stacked, grads vs the G1+G4 stack.
8. Offline `ptxas-blackwell -arch=sm_103a`: 0 B stack / spill stores / spill loads + 0 divergent barriers
   (`ptx_barrier_scan.scan`) for every G5 specialization.
"""

from __future__ import annotations

import ast
import copy
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.gmoe.layers import SwiGLUMLP, VideoGroupedMoE

from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k"))
CUDA = torch.cuda.is_available()


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype in (torch.bfloat16, torch.float16):
        return bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))
    if a.dtype == torch.float32:
        return bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))
    return bool(torch.equal(a, b))


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().double().reshape(-1), b.detach().double().reshape(-1)
    return float(torch.dot(af, bf) / (af.norm() * bf.norm()).clamp_min(1e-30))


# =============================================================================
# 1. Hygiene
# =============================================================================


def test_source_hygiene_and_no_divergent_atomics() -> None:
    src = Path(g5.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "super().apply("):
        assert bad not in src, bad
    tree = ast.parse(src)
    n_jit = 0
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in fn.decorator_list):
            n_jit += 1
            body = ast.unparse(fn)
            assert "atomic_" not in body and "debug_barrier" not in body, fn.name
            for node in ast.walk(fn):
                assert not isinstance(node, (ast.While, ast.If)), f"{fn.name}: branch-free kernels only"
                if isinstance(node, ast.For):
                    assert "range" in ast.unparse(node.iter)
    assert n_jit == 4


def test_cpu_only_subprocess_patch_roundtrip() -> None:
    CACHE_TMP.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(CACHE_TMP),
               PYTHONPATH=f"{REPO_ROOT}:{REPO_ROOT / 'b300_400m_scratch' / 'src'}")
    code = """
import torch, torch.nn as nn
from second_opt.vos.gmoe.layers import SwiGLUMLP, VideoGroupedMoE
from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5
m = nn.ModuleList([SwiGLUMLP(32, 24), VideoGroupedMoE(d_model=32, groups=2, experts_per_group=4, top_k=2,
                   expert_ffn=8, shared_ffn=16, score="sigmoid", norm_topk=True)])
ref = [p.detach().clone() for p in m.parameters()]
x = torch.randn(10, 32, requires_grad=True)
y0 = m[0](x); y0.sum().backward(); g0 = x.grad.clone(); x.grad = None
rep = g5.patch_walnut_h4k4_g5_elem_fusions(m)
assert rep["swiglu"] == 2 and rep["router_cast"] == 1, rep
y1 = m[0](x); y1.sum().backward()
assert torch.equal(y0, y1) and torch.equal(g0, x.grad)
m.train(); out = m[1](torch.randn(2, 5, 32))
assert out.shape == (2, 5, 32)
g5.unpatch_walnut_h4k4_g5_elem_fusions(m)
assert all("forward" not in mm.__dict__ and "_router_logits" not in mm.__dict__ for mm in m.modules())
print("CPU_OK")
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0 and "CPU_OK" in res.stdout, res.stderr[-3000:]


# =============================================================================
# 2. Fused SwiGLU
# =============================================================================


def _eager_swiglu_grads(h: torch.Tensor, da: torch.Tensor):
    hr = h.detach().clone().requires_grad_(True)
    g, u = hr.chunk(2, dim=-1)
    a = F.silu(g) * u
    a.backward(da)
    return a.detach(), hr.grad


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(4100, 2 * 2176), (3, 7, 2 * 100), (1, 2), (513, 2 * 129), (65, 2 * 2048)])
def test_swiglu_bit_exact_vs_eager(dt: torch.dtype, shape: tuple[int, ...]) -> None:
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(hash((str(dt), shape)) % 1000)
    scale = 4.0 if dt != torch.float16 else 2.0
    h = (torch.randn(*shape, device=dev, generator=g) * scale).to(dt)
    da = torch.randn(*shape[:-1], shape[-1] // 2, device=dev, generator=g).to(dt)
    a_ref, dh_ref = _eager_swiglu_grads(h, da)
    hn = h.detach().clone().requires_grad_(True)
    a = g5.g5_swiglu(hn)
    a.backward(da)
    assert _bits_equal(a.detach(), a_ref), "fwd must be bit-identical"
    assert _bits_equal(hn.grad, dh_ref), "bwd must be bit-identical"


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_swiglu_extreme_values_and_nonfinite() -> None:
    dev = torch.device("cuda")
    vals = torch.tensor([0.0, -0.0, 1e-30, -1e-30, 88.0, -88.0, 89.0, -89.0, 100.0, -100.0, 3e38, -3e38,
                         float("inf"), float("-inf"), float("nan"), 1.0, -1.0, 20.0, -20.0, 1e-3], device=dev)
    for dt in (torch.bfloat16, torch.float32, torch.float16):
        v = vals.to(dt)
        g_, u_ = torch.meshgrid(v, v, indexing="ij")
        h = torch.cat((g_.reshape(-1, 1), u_.reshape(-1, 1)), dim=1).contiguous()
        da = torch.randn(h.shape[0], 1, device=dev).to(dt)
        da[::5] = float("inf")
        a_ref, dh_ref = _eager_swiglu_grads(h, da)
        hn = h.clone().requires_grad_(True)
        a = g5.g5_swiglu(hn)
        a.backward(da)
        # NaN payloads may differ; compare NaN masks + bits elsewhere
        for x, y in ((a.detach(), a_ref), (hn.grad, dh_ref)):
            assert torch.equal(torch.isnan(x), torch.isnan(y)), dt
            fin = ~torch.isnan(y)
            assert _bits_equal(x[fin].contiguous(), y[fin].contiguous()), dt


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_swiglu_fp64_gradcheck_and_registered_autograd() -> None:
    dev = torch.device("cuda")
    h = torch.randn(6, 10, device=dev, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: g5._g5_swiglu_fwd_op(t), (h,), eps=1e-6, atol=1e-6)
    # opcheck: schema / fake / autograd registration consistency
    torch.library.opcheck(g5._g5_swiglu_fwd_op, (torch.randn(8, 64, device=dev, dtype=torch.bfloat16),))
    torch.library.opcheck(g5._g5_swiglu_bwd_op, (torch.randn(8, 32, device=dev, dtype=torch.bfloat16),
                                                 torch.randn(8, 64, device=dev, dtype=torch.bfloat16)))


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_swiglu_autocast_contract() -> None:
    dev = torch.device("cuda")
    h32 = torch.randn(64, 256, device=dev)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        a = g5.g5_swiglu(h32)
        hb = h32.to(torch.bfloat16)
        a_b = g5.g5_swiglu(hb)
    assert a.dtype == torch.bfloat16 and a_b.dtype == torch.bfloat16, "autocast dtype, never silent FP32"
    assert _bits_equal(a, _swiglu_ref_eager(h32.to(torch.bfloat16)))
    assert _bits_equal(a_b, _swiglu_ref_eager(hb))


def _swiglu_ref_eager(h):
    g, u = h.chunk(2, dim=-1)
    return F.silu(g) * u


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("lead", [(4096,), (2, 3, 5, 7)])
def test_swiglu_mlp_module_bit_parity(lead: tuple[int, ...]) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(3)
    m_ref = SwiGLUMLP(256, 200).to(dev)
    m = copy.deepcopy(m_ref)
    holder = nn.ModuleList([m])
    rep = g5.patch_walnut_h4k4_g5_elem_fusions(holder, router_cast=False, g4_empty_expert_zero=False,
                                               g1_no_materialize=False)
    assert rep["swiglu"] == 1
    x = torch.randn(*lead, 256, device=dev, requires_grad=True)
    xr = x.detach().clone().requires_grad_(True)
    for mm, xx in ((m, x), (m_ref, xr)):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = mm(xx)
        (y.float().square().mean() + y.float().sum() * 1e-3).backward()
        mm._y = y.detach()
    assert _bits_equal(m._y, m_ref._y)
    assert _bits_equal(x.grad, xr.grad)
    for (n0, p0), (n1, p1) in zip(m_ref.named_parameters(), m.named_parameters()):
        assert _bits_equal(p1.grad, p0.grad), n0
    g5.unpatch_walnut_h4k4_g5_elem_fusions(holder)
    assert "forward" not in m.__dict__


# =============================================================================
# 3. Router cast-view
# =============================================================================


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("perm", [(0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 1, 0)])
@pytest.mark.parametrize("dts", [(torch.float32, torch.bfloat16), (torch.float32, torch.float16),
                                 (torch.bfloat16, torch.float32)])
def test_strided_cast_op(perm, dts) -> None:
    dev = torch.device("cuda")
    shp = (1000, 4, 72)
    base_shape = [shp[i] for i in perm]
    base = torch.randn(*base_shape, device=dev).to(dts[0])
    inv = [perm.index(i) for i in range(3)]
    g3 = base.permute(*inv)
    assert tuple(g3.shape) == shp
    out = g5._g5_strided_cast3_op(g3, dts[1])
    ref = g3.reshape(shp[0], -1).to(dts[1])
    assert out.is_contiguous() and _bits_equal(out, ref)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_cast_view_noncontiguous_input_and_fp32_h_under_autocast() -> None:
    dev = torch.device("cuda")
    base = torch.randn(512, 300, device=dev).to(torch.bfloat16)
    z_nc = base.t()[:256]  # [256, 512] non-contiguous view
    assert not z_nc.is_contiguous()
    for dt in (torch.float32, torch.bfloat16):
        y = g5._g5_cast_view3_op(z_nc, 4, dt)
        assert y.is_contiguous() and tuple(y.shape) == (256, 4, 128) and y.data_ptr() != z_nc.data_ptr()
        assert _bits_equal(y, z_nc.to(dt).reshape(256, 4, 128))

    class _F32(nn.Module):  # an fc1 that returns FP32 even under autocast
        def __init__(self, lin):
            super().__init__()
            self.lin = lin

        def forward(self, x):
            with torch.amp.autocast("cuda", enabled=False):
                return self.lin(x.float())

    m_ref = SwiGLUMLP(64, 48).to(dev)
    m_ref.fc1 = _F32(m_ref.fc1)
    m = copy.deepcopy(m_ref)
    g5.patch_walnut_h4k4_g5_elem_fusions(nn.ModuleList([m]), router_cast=False, g4_empty_expert_zero=False,
                                         g1_no_materialize=False, g1_below_5b_scope=False)
    x = torch.randn(100, 64, device=dev)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        assert _bits_equal(m(x), m_ref(x)), "fp32 h under autocast must keep eager FP32 silu*mul"


def _mk_gmoe(dev, d_model=256, seed=0):
    torch.manual_seed(seed)
    return VideoGroupedMoE(d_model=d_model, groups=4, experts_per_group=16, top_k=4, expert_ffn=48, shared_ffn=136,
                           score="sigmoid", norm_topk=True, bias_mode="prop", bias_clip=0.4, routed_scale=1.5,
                           w2_mult=4.0, router_z_loss_coef=1e-3).to(dev)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("with_g4", [False, True])
def test_gmoe_layer_bit_parity_router_and_shared(with_g4: bool) -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import gmoe_bf16_align128_bwd_dw as g4

    dev = torch.device("cuda")
    m_ref = _mk_gmoe(dev)
    m = copy.deepcopy(m_ref)
    if with_g4:
        g4.patch_gmoe_bf16_bwd_dw(m_ref)
        g4.patch_gmoe_bf16_bwd_dw(m)
    rep = g5.patch_walnut_h4k4_g5_elem_fusions(m, g1_no_materialize=False)
    assert rep["swiglu"] == 1 and rep["router_cast"] == 1
    try:
        x = torch.randn(2, 3, 16, 16, 256, device=dev)
        outs = []
        for mm in (m_ref, m_ref, m):
            mm.zero_grad(set_to_none=True)
            xx = x.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y, aux = mm(xx, return_aux=True)
            loss = y.float().square().mean() + aux.float()
            loss.backward()
            outs.append((y.detach(), aux.detach(), xx.grad, {n: p.grad for n, p in mm.named_parameters()}))
        (y0, a0, gx0, gp0), (_, _, gxb, gpb), (y1, a1, gx1, gp1) = outs
        assert _bits_equal(y1, y0) and _bits_equal(a1, a0)
        assert _bits_equal(gx1, gx0) or not _bits_equal(gxb, gx0)
        n_bit = 0
        for n in gp0:
            if gp0[n] is None:
                assert gp1[n] is None, n
            elif _bits_equal(gpb[n], gp0[n]):  # deterministic upstream grad -> G5 must be bit-identical
                assert _bits_equal(gp1[n], gp0[n]), n
                n_bit += 1
            else:
                assert _cos(gp1[n], gp0[n]) > 0.99999, n
        assert n_bit >= 2 and all(_bits_equal(gp1[n], gp0[n]) for n in gp0 if n.startswith("shared."))
    finally:
        g5.unpatch_walnut_h4k4_g5_elem_fusions(m)
        if with_g4:
            g4.unpatch_gmoe_bf16_bwd_dw(m)
            g4.unpatch_gmoe_bf16_bwd_dw(m_ref)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_router_fp32_input_and_strict_router_fallbacks() -> None:
    dev = torch.device("cuda")
    m_ref = _mk_gmoe(dev, seed=2)
    m = copy.deepcopy(m_ref)
    m.strict_fp32_router = m_ref.strict_fp32_router = True
    g5.patch_walnut_h4k4_g5_elem_fusions(m, g1_no_materialize=False, g4_empty_expert_zero=False)
    try:
        for dt, ac in ((torch.float32, False), (torch.bfloat16, True)):
            x = torch.randn(512, 256, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
                z0, l0 = m_ref._router_logits(m_ref.proj(x))
                z1, l1 = m._router_logits(m.proj(x))
            assert _bits_equal(z1, z0) and _bits_equal(l1, l0), dt
    finally:
        g5.unpatch_walnut_h4k4_g5_elem_fusions(m)


def _walnut_router_logits_ref(self, z_pre, fused_router_gemm):
    """Verbatim transcription of Walnut `second/src/second_opt/vos/gmoe/layers.py:752-805` (G9-A router parity)."""
    t = z_pre.shape[0]
    dev_type = z_pre.device.type
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        nw = self.inner_norm.weight
        if self.per_group_norm:
            zg = z_pre.view(t, self.groups, self.d_g)
            z_unit = F.rms_norm(zg, (self.d_g,), None, self.inner_norm.eps)
            if nw is not None:
                nw_g = (nw.to(z_pre.dtype) * self.scale_g).view(1, self.groups, self.d_g)
                z = (z_unit * nw_g).reshape(t, self.d_model)
            else:
                z = (z_unit * self.scale_g).reshape(t, self.d_model)
        else:
            if nw is not None:
                nw_scaled = (nw.to(z_pre.dtype) * self.scale_g)
                z = F.rms_norm(z_pre, (self.d_model,), nw_scaled, self.inner_norm.eps)
            else:
                z = F.rms_norm(z_pre, (self.d_model,), None, self.inner_norm.eps) * self.scale_g
        if (
            fused_router_gemm is not None
            and (not self.strict_fp32_router)
            and dev_type == "cuda"
            and z.dtype == torch.bfloat16
            and self.router_w.dtype == torch.float32
            and self.d_g >= 16
            and self.experts_per_group >= 16
            and t >= 64
        ):
            logits = fused_router_gemm(z.view(t, self.groups, self.d_g), self.router_w)
        else:
            z_rtr = z.float() if z.dtype in (torch.bfloat16, torch.float16) else z
            rin = z_rtr.view(t, self.groups, self.d_g)
            rw_f = self.router_w.to(z_rtr.dtype)
            if self.strict_fp32_router and dev_type == "cuda" and z_rtr.dtype == torch.float32:
                prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            else:
                logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
        if self.router_logit_scale != 1.0:
            logits = logits * self.router_logit_scale
        if self.router_logit_softcap > 0.0:
            logits = self.router_logit_softcap * torch.tanh(logits / self.router_logit_softcap)
    return z, logits


def _fake_fused_router_gemm(zv, w):
    """Stand-in for Walnut's `fused_router_gemm` (BF16 z x FP32 W -> FP32 logits), differentiable, distinct numerics."""
    return torch.einsum("tgd,gnd->tgn", zv.float(), w.to(torch.bfloat16).float())


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("per_group_norm", [False, True])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_router_mirror_walnut_parity(monkeypatch, per_group_norm: bool, strict: bool, fused: bool) -> None:
    dev = torch.device("cuda")
    m = _mk_gmoe(dev, seed=4)
    m.per_group_norm = per_group_norm
    m.strict_fp32_router = strict
    m.router_logit_scale = 1.7
    m.router_logit_softcap = 3.5
    frg = _fake_fused_router_gemm if fused else None
    calls = {"n": 0}

    def _spy(zv, w):
        calls["n"] += 1
        return frg(zv, w)

    monkeypatch.setattr(g5, "_fused_router_gemm_fn", lambda: (_spy if fused else None))
    m_ref = copy.deepcopy(m)
    rep = g5.patch_walnut_h4k4_g5_elem_fusions(m, g1_no_materialize=False, g4_empty_expert_zero=False)
    assert rep["router_cast"] == 1
    try:
        for ac, gm in ((True, True), (True, False), (False, True)):
            x = torch.randn(512, 256, device=dev)
            outs = []
            for mm, fn in ((m_ref, lambda z: _walnut_router_logits_ref(m_ref, z, frg)), (m, m._router_logits)):
                mm.zero_grad(set_to_none=True)
                xx = x.clone().requires_grad_(True)
                with torch.set_grad_enabled(gm), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
                    z, lg = fn(mm.proj(xx))
                if gm:
                    (lg.float().square().mean() + z.float().square().mean()).backward()
                outs.append((z.detach(), lg.detach(), xx.grad, mm.router_w.grad, mm.inner_norm.weight.grad))
            for a, b in zip(*outs):
                assert (a is None and b is None) or _bits_equal(a, b), (ac, gm)
            assert float(outs[0][1].abs().max()) <= 3.5
        expect_fused = fused and not strict
        assert (calls["n"] > 0) == expect_fused, calls
    finally:
        g5.unpatch_walnut_h4k4_g5_elem_fusions(m)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_router_unknown_variant_left_unpatched() -> None:
    dev = torch.device("cuda")

    class _NewRouter(VideoGroupedMoE):
        def _router_logits(self, z_pre):  # newer upstream variant using an unknown attribute
            z, lg = super()._router_logits(z_pre)
            return z, lg * self.some_new_temperature

    torch.manual_seed(0)
    m = _NewRouter(d_model=256, groups=4, experts_per_group=16, top_k=4, expert_ffn=48, shared_ffn=136).to(dev)
    m.some_new_temperature = 2.0
    assert not g5.router_logits_mirrorable(m)
    rep = g5.patch_walnut_h4k4_g5_elem_fusions(m, g1_no_materialize=False, g4_empty_expert_zero=False)
    assert rep["router_cast"] == 0 and "_router_logits" not in m.__dict__
    g5.unpatch_walnut_h4k4_g5_elem_fusions(m)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_swiglu_auto_skip_nvfp4_and_fused_classes(monkeypatch) -> None:
    dev = torch.device("cuda")

    def fused_swiglu(h):  # name matches Walnut's fused activation
        g, u = h.chunk(2, dim=-1)
        return F.silu(g) * u

    class _FusedSwiGLU(SwiGLUMLP):
        def forward(self, x):
            return self.fc2(fused_swiglu(self.fc1(x)))

    plain, nv_mod, nv_fc1, fused = (SwiGLUMLP(64, 96).to(dev), SwiGLUMLP(64, 96).to(dev), SwiGLUMLP(64, 96).to(dev),
                                    _FusedSwiGLU(64, 96).to(dev))
    nv_mod._nvfp4_enabled = True
    nv_fc1.fc1._nvfp4_enabled = True
    holder = nn.ModuleList([plain, nv_mod, nv_fc1, fused])
    rep = g5.patch_walnut_h4k4_g5_elem_fusions(holder, router_cast=False, g4_empty_expert_zero=False,
                                               g1_no_materialize=False)
    assert rep["swiglu"] == 1 and "forward" in plain.__dict__
    assert all("forward" not in mm.__dict__ for mm in (nv_mod, nv_fc1, fused))
    # NVFP4 switched on AFTER patching: the patched forward defers to the class (NVFP4) path
    seen = {"n": 0}
    orig = SwiGLUMLP.forward

    def spy(self, x):
        seen["n"] += 1
        return orig(self, x)

    monkeypatch.setattr(SwiGLUMLP, "forward", spy)
    plain._nvfp4_enabled = plain._nvfp4_active = True
    x = torch.randn(32, 64, device=dev)
    plain(x)
    assert seen["n"] == 1
    plain._nvfp4_active = False
    plain(x)
    assert seen["n"] == 1
    g5.unpatch_walnut_h4k4_g5_elem_fusions(holder)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_g5_gmm_k_fp32_out_delegates_to_g4() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import gmoe_bf16_align128_bwd_dw as g4

    dev = torch.device("cuda")
    e, m_, n_, r = 8, 128, 256, 4096
    counts = torch.tensor([0, 700, 0, 900, 1000, 0, 1496, 0], device=dev)
    offs = torch.cumsum(counts, 0).to(torch.int32)
    a = torch.randn(r, m_, device=dev).to(torch.bfloat16)
    b = torch.randn(r, n_, device=dev).to(torch.bfloat16)
    out = g5._g5_gmm_k(a.t(), b, offs, e, out_dtype=torch.float32)
    ref = g4._gmm_k(a.t(), b, offs, e, out_dtype=torch.float32)
    assert out.dtype == torch.float32 and torch.equal(out, ref) and (out[counts == 0] == 0).all()


# =============================================================================
# 4. G4 `_gmm_k` empty-expert masked zeroing
# =============================================================================


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("pattern", ["none", "lead", "trail", "middle", "all_but_one", "all"])
def test_g4_gmm_k_masked_zero_bit_exact(pattern: str) -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import gmoe_bf16_align128_bwd_dw as g4

    dev = torch.device("cuda")
    e, m, n = 24, 96, 80
    counts = torch.randint(1, 50, (e,))
    if pattern == "lead":
        counts[:3] = 0
    elif pattern == "trail":
        counts[-4:] = 0
    elif pattern == "middle":
        counts[5:9] = 0
        counts[13] = 0
    elif pattern == "all_but_one":
        counts[:] = 0
        counts[7] = 33
    elif pattern == "all":
        counts[:] = 0
        counts[0] = 0
    offs = torch.cumsum(counts, 0).to(torch.int32).to(dev)
    r = max(int(offs[-1]), 1)
    rr = r + 5 if pattern != "all" else 1  # rows beyond offs[-1] are ignored
    a_t = torch.randn(rr, m, device=dev).to(torch.bfloat16).t()  # production layout: dOg.t() / dH.t()
    b = torch.randn(rr, n, device=dev).to(torch.bfloat16)
    orig = g5._GLOBAL_STATE["g4_orig"] or g4._gmm_k
    ref = orig(a_t, b, offs, e)
    for _ in range(2):  # poison the allocator so unwritten slices would hold garbage
        junk = torch.full((e, m, n), float("nan"), device=dev, dtype=torch.bfloat16)
        del junk
    new = g5._g5_gmm_k(a_t, b, offs, e)
    assert _bits_equal(new, ref)
    empty = torch.diff(offs, prepend=offs.new_zeros(1)) <= 0
    if bool(empty.any()):
        assert (new[empty].view(torch.int16) == 0).all(), "empty experts must hold exact +0.0"


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_g4_bwd_bit_identical_with_swap_and_refcount() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import gmoe_bf16_align128_bwd_dw as g4
    from gb300_speedup_lab.walnut_h4k4_lab.test_gmoe_bf16_align128_bwd_dw import _routing

    dev = torch.device("cuda")
    s, k, e, d, f = 3000, 2, 24, 64, 48
    idx, gate = _routing(s, k, e, skew=1.0, dev=dev, empty_experts=5, sentinel_frac=0.05)
    x = torch.randn(s, d, device=dev, dtype=torch.bfloat16)
    w1 = (torch.randn(e, 2 * f, d, device=dev) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(e, d, f, device=dev) * 0.05).to(torch.bfloat16)
    dout = torch.randn(s, d, device=dev, dtype=torch.bfloat16)
    out, h, perm, inv, offs, te, ts = g4.g4_expert_ffn_fwd(x, idx, gate, w1, w2, 0)
    orig = g4._gmm_k
    ref = g4.g4_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, 0, False)
    ma, mb = nn.Module(), nn.Module()
    g5.patch_walnut_h4k4_g5_elem_fusions(ma)
    g5.patch_walnut_h4k4_g5_elem_fusions(mb)
    assert g4._gmm_k is g5._g5_gmm_k
    new = g4.g4_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, 0, False)
    for a, b in zip(new, ref):
        assert _bits_equal(a, b)
    g5.unpatch_walnut_h4k4_g5_elem_fusions(ma)
    assert g4._gmm_k is g5._g5_gmm_k, "refcounted: still installed for mb"
    g5.unpatch_walnut_h4k4_g5_elem_fusions(mb)
    assert g4._gmm_k is orig


# =============================================================================
# 5/6. G1 wrapper + patcher semantics
# =============================================================================


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_g1_wrapper_install_restore_and_patcher_idempotent() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1

    origs = {n: getattr(g1, n)._setup_context_fn for n in g5._G1_SAVED_OPS}
    dev = torch.device("cuda")
    holder = nn.ModuleList([SwiGLUMLP(64, 32), _mk_gmoe(dev, d_model=64)]).to(dev)
    rep = g5.patch_walnut_h4k4_g5_elem_fusions(holder)
    assert rep["g1_no_materialize"] == 2 and rep["swiglu"] == 2 and rep["router_cast"] == 1
    assert g5.patch_walnut_h4k4_g5_elem_fusions(holder) == rep, "idempotent"
    for n in g5._G1_SAVED_OPS:
        assert getattr(g1, n)._setup_context_fn._g5_wrapped is origs[n]
    assert holder[0].__dict__[g5._SWIGLU_TAG] is None
    g5.unpatch_walnut_h4k4_g5_elem_fusions(holder)
    for n in g5._G1_SAVED_OPS:
        assert getattr(g1, n)._setup_context_fn is origs[n]
    assert all(g5._SWIGLU_TAG not in mm.__dict__ and g5._ROUTER_TAG not in mm.__dict__ for mm in holder.modules())
    assert g5.unpatch_walnut_h4k4_g5_elem_fusions(holder) == {"swiglu": 0, "router_cast": 0}
    # foreign instance forward is never wrapped
    s = SwiGLUMLP(32, 16)
    s.forward = lambda x: x
    assert g5.patch_walnut_h4k4_g5_elem_fusions(nn.ModuleList([s]), g1_no_materialize=False,
                                                g4_empty_expert_zero=False)["swiglu"] == 0


# =============================================================================
# 7. Mini CorrHyena: G1 ALL + G4 + G5 parity, compile fullgraph, DDP static_graph
# =============================================================================


def _mini_model(pattern, dev):
    from gb300_speedup_lab.walnut_h4k4_lab.test_hyena_a_to_h_and_seam_fusions import _build_mini_corrgdn2

    return _build_mini_corrgdn2(pattern, device=dev, d_model=128, d_ff=256, with_gmoe=True, fp8_and_nvfp4=False,
                                extra={"gmoe_preset": "debug_g12a", "gmoe_act": "swiglu"})


def _loss(out, aux_acc, dev):
    loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
    for key in ("pass1_mask_logits_s4", "unc_logits"):
        if out.get(key) is not None:
            loss = loss + 0.01 * out[key].float().square().mean()
    for aux_t in out.get("aux_mask_logits") or []:
        loss = loss + 0.01 * aux_t.float().square().mean()
    if aux_acc is not None:
        loss = loss + aux_acc.value(device=dev) / float(max(1, aux_acc.count))
    return loss


def _grads(m, frames, prompt, dev):
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    m.zero_grad(set_to_none=True)
    torch.manual_seed(5)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
        out = m(frames, prompt, return_aux=True)
        loss = _loss(out, aux_acc, dev)
    loss.backward()
    return float(loss.detach()), {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in m.named_parameters()}


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("pattern", [tuple("HHAAHHAA"), tuple("HAHAHAHA")])
def test_e2e_mini_bit_parity_compile_and_ddp_static_graph(pattern) -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import gmoe_bf16_align128_bwd_dw as g4
    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1

    dev = torch.device("cuda", torch.cuda.current_device())
    m_ref = _mini_model(pattern, dev)
    g1.patch_walnut_h4k4_g1_fusions(m_ref)
    g4.patch_gmoe_bf16_bwd_dw(m_ref)
    m_g5 = _mini_model(pattern, dev)
    m_g5.load_state_dict(m_ref.state_dict())
    g1.patch_walnut_h4k4_g1_fusions(m_g5)
    g4.patch_gmoe_bf16_bwd_dw(m_g5)
    frames = torch.randn(2, 4, 3, 128, 128, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 128, 128, device=dev) > 0.7).float()
    l_a, g_a = _grads(m_ref, frames, prompt, dev)
    l_b, g_b = _grads(m_ref, frames, prompt, dev)  # run-to-run determinism reference of the baseline
    rep = g5.patch_walnut_h4k4_g5_elem_fusions(m_g5)
    assert rep["swiglu"] >= 1 and rep["router_cast"] >= 1 and rep["g4_empty_expert_zero"]
    try:
        l_c, g_c = _grads(m_g5, frames, prompt, dev)
        n_bit, n_cmp = 0, 0
        g_max = max(float(v.norm()) for v in g_a.values() if v is not None)
        for n in g_a:
            assert (g_a[n] is None) == (g_c[n] is None), n
            if g_a[n] is None:
                continue
            if _bits_equal(g_a[n], g_b[n]):  # deterministic baseline grad -> G5 must be bit-identical
                assert _bits_equal(g_c[n], g_a[n]), n
                n_bit += 1
            elif float(g_a[n].norm()) > 1e-5 * g_max:
                assert _cos(g_c[n], g_a[n]) > 0.9999, (n, _cos(g_c[n], g_a[n]))
                n_cmp += 1
        assert n_bit >= 10, (n_bit, n_cmp)
        assert any(".shared." in n for n in g_a if g_a[n] is not None)

        # compile(fullgraph=True) on the patched GMoE layers (the shared SwiGLU + router cast-view ops)
        torch._dynamo.reset()
        sh = [mm for mm in m_g5.modules() if isinstance(mm, SwiGLUMLP)][0]
        xin = torch.randn(512, sh.d_model, device=dev, requires_grad=True)

        def fn(x_):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = sh(x_)
                r = g5.g5_cast_view_fp32(z, 2)
                return z.float().square().mean() + r.square().mean()

        y = torch.compile(fn, fullgraph=True, dynamic=False)(xin)
        y.backward()
        xr = xin.detach().clone().requires_grad_(True)
        fn(xr).backward()
        assert torch.isfinite(xin.grad).all() and _cos(xin.grad, xr.grad) > 0.99999
        torch._dynamo.reset()

        did_init = False
        if not dist.is_initialized():
            with socket.socket() as sk:
                sk.bind(("127.0.0.1", 0))
                port = sk.getsockname()[1]
            dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
            did_init = True
        try:
            ddp = nn.parallel.DistributedDataParallel(m_g5, device_ids=[dev.index or 0], static_graph=True)
            opt = torch.optim.AdamW(ddp.parameters(), lr=1e-4)
            from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
                    out = ddp(frames, prompt, return_aux=True)
                    loss = _loss(out, aux_acc, dev)
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
        finally:
            if did_init and dist.is_initialized():
                dist.destroy_process_group()
    finally:
        g5.unpatch_walnut_h4k4_g5_elem_fusions(m_g5)
        g4.unpatch_gmoe_bf16_bwd_dw(m_g5)
        g4.unpatch_gmoe_bf16_bwd_dw(m_ref)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_g1_below_5b_scope_reversible_and_norm2_add_norm_opt_in() -> None:
    from gb300_speedup_lab.compile_stem.fused_resid_add_and_memset_sm103 import patch_fused_resid_add_and_memset_sm103
    from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_hyena_sm103 as gh
    from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as g3
    from gb300_speedup_lab.walnut_h4k4_lab import gmoe_bf16_align128_bwd_dw as g4
    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1

    dev = torch.device("cuda", torch.cuda.current_device())
    m = _mini_model(tuple("HHAAHHAA"), dev)
    patch_fused_resid_add_and_memset_sm103(m)
    g1.patch_walnut_h4k4_g1_fusions(m)  # shipped seq=3 order: raw G1 above the 5b root scope (#2118)
    g4.patch_gmoe_bf16_bwd_dw(m)
    before = g3._chain_labels(m)
    assert before[0] == "G1" and "5B_SCOPE" in before, before
    frames = torch.randn(2, 4, 3, 128, 128, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 128, 128, device=dev) > 0.7).float()
    l_a, g_a = _grads(m, frames, prompt, dev)
    l_b, g_b = _grads(m, frames, prompt, dev)
    orig_n2 = gh._gluon_run_unfused_norm2_mlp
    _tmp = nn.Module()
    assert g5.patch_walnut_h4k4_g5_elem_fusions(_tmp)["g1_below_5b_scope"] is None  # opt-in (default off)
    g5.unpatch_walnut_h4k4_g5_elem_fusions(_tmp)
    rep = g5.patch_walnut_h4k4_g5_elem_fusions(m, g1_below_5b_scope=True, norm2_add_norm=True)
    assert rep["g1_below_5b_scope"] == before
    assert g3._chain_labels(m)[:2] == ["5B_SCOPE", "G1"], g3._chain_labels(m)
    assert rep["norm2_add_norm"] >= 1 and gh._gluon_run_unfused_norm2_mlp is g5._g5_run_unfused_norm2_mlp
    l_c, g_c = _grads(m, frames, prompt, dev)
    n_bit = 0
    for n in g_a:
        if g_a[n] is None:
            assert g_c[n] is None, n
        elif _bits_equal(g_a[n], g_b[n]):
            assert _bits_equal(g_c[n], g_a[n]), n  # G1-below-5b + default G5: bit-identical
            n_bit += 1
    assert n_bit >= 10

    # opt-in norm2 add_norm: direct dispatch parity on every 5b-wrapped block (fwd bit-exact, bwd BF16-ulp level)
    blks = [b for b in m.modules() if b.__dict__.get("_g5_norm2_add_norm", False)]
    assert blks
    for blk in blks:
        d = blk.norm2.weight.shape[0]
        xb = torch.randn(2, 4, 8, 8, d, device=dev, dtype=torch.bfloat16)
        md = torch.randn_like(xb) * 0.3
        res = []
        for fn in (orig_n2, g5._g5_run_unfused_norm2_mlp):
            torch.manual_seed(11)
            a_, b_ = xb.clone().requires_grad_(True), md.clone().requires_grad_(True)
            blk.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xs, mo = fn(blk, a_, b_, 0.0)
                loss = (xs.float() * 0.7).sum() + mo.float().square().sum()
            loss.backward()
            res.append((xs.detach(), mo.detach(), a_.grad, b_.grad, blk.norm2.weight.grad))
        (xs0, mo0, ga0, gb0, gw0), (xs1, mo1, ga1, gb1, gw1) = res
        assert _bits_equal(xs1, xs0) and _bits_equal(mo1, mo0), "norm2 add_norm forward must be bit-identical"
        for x0, x1 in ((ga0, ga1), (gb0, gb1)) + (((gw0, gw1),) if gw0 is not None else ()):
            assert _cos(x1, x0) > 0.99999 and float((x1.double() - x0.double()).abs().max()) <= \
                4e-3 * float(x0.double().abs().max()) + 1e-6
    rep_u = g5.unpatch_walnut_h4k4_g5_elem_fusions(m)
    assert rep_u.get("g1_below_5b_scope_restored") is True
    assert g3._chain_labels(m) == before and gh._gluon_run_unfused_norm2_mlp is orig_n2
    assert not any("_g5_norm2_add_norm" in b.__dict__ for b in m.modules())
    l_d, g_d = _grads(m, frames, prompt, dev)
    assert all(g_d[n] is None if g_a[n] is None else (_bits_equal(g_d[n], g_a[n]) or not _bits_equal(g_a[n], g_b[n]))
               for n in g_a)
    g4.unpatch_gmoe_bf16_bwd_dw(m)


# =============================================================================
# 8. Offline ptxas sm_103a: 0 B stack / spill
# =============================================================================


def _ptxas() -> str:
    cand = Path(torch.__file__).resolve().parents[1] / "triton" / "backends" / "nvidia" / "bin" / "ptxas-blackwell"
    if cand.is_file():
        return str(cand)
    p = shutil.which("ptxas-blackwell") or shutil.which("ptxas")
    assert p is not None
    return p


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_ptxas_sm103a_zero_spills() -> None:
    dev = torch.device("cuda")
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        h = torch.randn(70, 2 * 300, device=dev).to(dt).requires_grad_(True)
        g5.g5_swiglu(h).sum().backward()
    for dts in ((torch.float32, torch.bfloat16), (torch.float32, torch.float16), (torch.bfloat16, torch.float32)):
        g5._g5_strided_cast3_op(torch.randn(4, 300, 512, device=dev).to(dts[0]).transpose(0, 1), dts[1])
    offs = torch.tensor([0, 5, 5, 9], device=dev, dtype=torch.int32)
    g5._g5_gmm_k(torch.randn(16, 32, device=dev).to(torch.bfloat16).t(),
                 torch.randn(16, 16, device=dev).to(torch.bfloat16), offs, 4)
    torch.cuda.synchronize()
    compiled = g5.get_g5_compiled_kernels()
    assert len(compiled) >= 7, list(compiled)
    ptxas = _ptxas()
    rx = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
    out_dir = CACHE_TMP / "ptxas_audit_g5"
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (key, ck) in enumerate(compiled.items()):
        assert int(getattr(ck, "n_spills", 0)) == 0, key
        assert int(ck.metadata.shared) <= 99 * 1024, key
        ptx_src = ck.asm["ptx"]
        assert "atom." not in ptx_src, key
        from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import scan as _barrier_scan

        assert _barrier_scan(ptx_src) == [], (key, "divergent bar.sync")
        ptx = out_dir / f"k{i}.ptx"
        ptx.write_text(ptx_src, encoding="utf-8")
        for flags in (["-O3"], ["-O3", "-lineinfo", "--regAllocOptLevel=2"]):
            p = subprocess.run([ptxas, "-arch=sm_103a", "-v", *flags, str(ptx), "-o", str(out_dir / f"k{i}.cubin")],
                               capture_output=True, text=True, timeout=60)
            assert p.returncode == 0, p.stderr
            m = rx.findall(p.stderr + p.stdout)
            assert m and all(tuple(map(int, t)) == (0, 0, 0) for t in m), (key, flags, m)
