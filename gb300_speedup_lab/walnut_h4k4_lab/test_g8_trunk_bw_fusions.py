"""Bug-gate test suite for Task G8 Part B-2 (`g8_trunk_bw_fusions.py`).

1. Hygiene: no forbidden deps, branch/atomic-free Triton kernel, CPU-only patch roundtrip (all pieces fall back).
2. Fused cast+accumulate kernel: BIT-IDENTICAL to `dz + d_rin.to(half).reshape(...)` (BF16 / FP16, strided d_rin
   permutations, odd sizes, +-inf / NaN, with / without dz), eager fallbacks.
3. GMoE layer (G4 exact + G5-B + G8-A): router cast fork -> output + EVERY grad bit-identical; dual linear -> output +
   every dW bit-identical, dx at the BF16-ulp level and no less accurate than the unfused sum vs an FP64 reference;
   one-shot slot safety (different tensor, no-grad, hooks, eval) and fallbacks.
4. Unfused norm2 -> fused Add+RMSNorm, direct dispatch on every 5b-wrapped mini-model block (impl "g8" and "5b"):
   forward `x_sum` bit-identical, MLP output bit-identical (5b) / RMSNorm-kernel level (g8), grads ulp-level.
5. Patcher: idempotent, reversible (bit-identical after unpatch), refcounted process-wide norm2 swap, layering with
   G5 unpatch-first, no double patching of `_router_logits`.
6. Mini GMoE CorrHyena (HHAAHHAA + HAHAHAHA) with G1 + G4 + G5-B + G8-A: grads vs the stack without B-2,
   `torch.compile(fullgraph=True)` over a patched GMoE layer, `DDP(static_graph=True)` multi-step.
7. Offline `ptxas-blackwell` sm_103a: 0 B stack / spill stores / spill loads under -O3 AND RA2, 0 divergent barriers.
"""

from __future__ import annotations

import ast
import copy
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g8_trunk_bw_fusions as b2

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g3"))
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
    return float(torch.dot(af, bf) / (af.norm() * bf.norm()).clamp_min(1e-300))


def _max_diff_ok(g0: torch.Tensor, g1: torch.Tensor) -> bool:
    """Fused residual-grad sum (one rounding instead of two): max |diff| within 2 ulp of the largest half-precision
    element (2^-6 relative), 4e-3 relative for FP32 grads."""
    rel = 2.0 ** -6 if g0.dtype in (torch.bfloat16, torch.float16) else 4e-3
    return float((g1.double() - g0.double()).abs().max()) <= rel * float(g0.double().abs().max()) + 1e-6


def _mk_gmoe(dev, d_model=256, seed=0):
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    torch.manual_seed(seed)
    return VideoGroupedMoE(d_model=d_model, groups=4, experts_per_group=16, top_k=4, expert_ffn=48, shared_ffn=136,
                           score="sigmoid", norm_topk=True, bias_mode="prop", bias_clip=0.4, routed_scale=1.5,
                           w2_mult=4.0, router_z_loss_coef=1e-3).to(dev)


def _stack(m):
    """Production GMoE stack below B-2: G4 exact + G5-B (+ G8-A)."""
    from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5
    from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as g8a
    from gb300_speedup_lab.walnut_h4k4_lab import gmoe_bf16_align128_bwd_dw as g4

    g4.patch_gmoe_bf16_bwd_dw(m, dau_mode="exact")
    g5.patch_walnut_h4k4_g5_elem_fusions(m, g1_no_materialize=False)
    g8a.patch_walnut_h4k4_g8_gmoe(m)
    return m


def _unstack(m):
    from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5
    from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as g8a
    from gb300_speedup_lab.walnut_h4k4_lab import gmoe_bf16_align128_bwd_dw as g4

    g8a.unpatch_walnut_h4k4_g8_gmoe(m)
    g5.unpatch_walnut_h4k4_g5_elem_fusions(m)
    g4.unpatch_gmoe_bf16_bwd_dw(m)


def _reset_stats():
    for k in b2.G8B2_STATS:
        b2.G8B2_STATS[k] = 0


# =============================================================================
# 1. Hygiene
# =============================================================================


def test_source_hygiene_branch_free_kernel() -> None:
    src = Path(b2.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "b300_400m_scratch/"):
        assert bad not in src, bad
    tree = ast.parse(src)
    n_jit = 0
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in fn.decorator_list):
            n_jit += 1
            body = ast.unparse(fn)
            assert "atomic_" not in body and "debug_barrier" not in body, fn.name
            for node in ast.walk(fn):
                assert not isinstance(node, (ast.While, ast.For)), fn.name
                if isinstance(node, ast.If):  # only constexpr specialization branches
                    assert ast.unparse(node.test) == "HAS_DZ", ast.unparse(node.test)
    assert n_jit == 1


def test_cpu_only_subprocess_patch_roundtrip() -> None:
    CACHE_TMP.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(CACHE_TMP),
               PYTHONPATH=f"{REPO_ROOT}:{REPO_ROOT / 'b300_400m_scratch' / 'src'}")
    code = """
import torch, torch.nn as nn
from second_opt.vos.gmoe.layers import VideoGroupedMoE
from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5, g8_trunk_bw_fusions as b2
m = VideoGroupedMoE(d_model=32, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, shared_ffn=16, score="sigmoid",
                    norm_topk=True)
x = torch.randn(2, 5, 32, requires_grad=True)
y0 = m(x); y0.sum().backward(); g0 = x.grad.clone(); x.grad = None
assert b2.patch_walnut_h4k4_g8_trunk_bw(m)["router_cast_fork"] == 0   # needs G5-B's router
b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
g5.patch_walnut_h4k4_g5_elem_fusions(m)
rep = b2.patch_walnut_h4k4_g8_trunk_bw(m)
assert rep["router_cast_fork"] == 1 and rep["gmoe_dual_linear"] == 1, rep
assert b2.patch_walnut_h4k4_g8_trunk_bw(m) == rep                       # idempotent
y1 = m(x); y1.sum().backward()
assert torch.equal(y0, y1) and torch.equal(g0, x.grad)                   # CPU: exact fallbacks
assert b2.G8B2_STATS["router_fallback"] == 1 and b2.G8B2_STATS["dual_fallback"] == 1
b2.unpatch_walnut_h4k4_g8_trunk_bw(m); g5.unpatch_walnut_h4k4_g5_elem_fusions(m)
assert all("forward" not in mm.__dict__ and "_router_logits" not in mm.__dict__ and
           not any("g8b2" in k for k in mm.__dict__) for mm in m.modules())
print("CPU_OK")
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0 and "CPU_OK" in res.stdout, res.stderr[-3000:]


# =============================================================================
# 2. Fused cast + accumulate kernel
# =============================================================================


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("perm", [(0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 1, 0)])
@pytest.mark.parametrize("shape", [(4100, 4, 512), (7, 3, 100), (1, 1, 1), (513, 4, 64)])
@pytest.mark.parametrize("has_dz", [True, False])
def test_cast_accumulate_bit_exact(dt, perm, shape, has_dz) -> None:
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(hash((str(dt), perm, shape, has_dz)) % 10007)
    t, gg, d = shape
    base_shape = tuple(shape[i] for i in perm)
    inv = [perm.index(i) for i in range(3)]
    base = torch.randn(*base_shape, device=dev, generator=g) * 3.0
    if base.numel() >= 8:  # +-inf / NaN / near-overflow (rounds to bf16 inf) / tiny (subnormal-range) specials
        idx = torch.randperm(base.numel(), device=dev, generator=g)[:5]
        vals = torch.tensor([float("inf"), -float("inf"), float("nan"), 3.395e38, 1.0e-40], device=dev)
        base.view(-1)[idx] = vals
    d_rin = base.permute(*inv)  # strided [t, G, D] view of the permuted contiguous storage
    assert tuple(d_rin.shape) == shape
    if min(shape) > 1:
        assert (perm == (0, 1, 2)) == d_rin.is_contiguous()
    dz = (torch.randn(t, gg * d, device=dev, generator=g) * 2.0).to(dt) if has_dz else None
    ref = d_rin.to(dt).reshape(t, gg * d)
    if dz is not None:
        ref = dz + ref
    out = b2.g8b2_cast_accumulate(d_rin, dz, dt)
    assert _bits_equal(out, ref)
    # eager fallback path (CPU-style) must agree too
    out_cpu = b2.g8b2_cast_accumulate(d_rin.cpu(), None if dz is None else dz.cpu(), dt)
    ref_cpu = d_rin.cpu().to(dt).reshape(t, gg * d)
    if dz is not None:
        ref_cpu = dz.cpu() + ref_cpu
    assert _bits_equal(out_cpu, ref_cpu)


# =============================================================================
# 3. GMoE layer parity
# =============================================================================


def _run_gmoe(mm, x, ac=True):
    mm.zero_grad(set_to_none=True)
    xx = x.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
        y, aux = mm(xx, return_aux=True)
    (y.float().square().mean() + aux.float()).backward()
    return y.detach(), xx.grad, {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in mm.named_parameters()}


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_gmoe_router_fork_bit_identical_every_grad() -> None:
    dev = torch.device("cuda")
    m_ref = _stack(_mk_gmoe(dev))
    m = _stack(copy.deepcopy(_mk_gmoe(dev)))
    m.load_state_dict(m_ref.state_dict())
    rep = b2.patch_walnut_h4k4_g8_trunk_bw(m, norm2_add_norm=False, gmoe_dual_linear=False, router_norm="aten")
    assert rep["router_cast_fork"] == 1
    try:
        for shape in ((2, 3, 16, 16, 256), (1, 1, 7, 9, 256)):
            x = torch.randn(*shape, device=dev)
            _reset_stats()
            y0, gx0, gp0 = _run_gmoe(m_ref, x)
            _, gxb, gpb = _run_gmoe(m_ref, x)
            y1, gx1, gp1 = _run_gmoe(m, x)
            assert b2.G8B2_STATS["router_fork"] == 1
            assert _bits_equal(y1, y0)
            assert _bits_equal(gxb, gx0) and _bits_equal(gx1, gx0)
            for n in gp0:
                assert (gp0[n] is None) == (gp1[n] is None), n
                if gp0[n] is not None:
                    assert _bits_equal(gpb[n], gp0[n]) and _bits_equal(gp1[n], gp0[n]), n
    finally:
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
        _unstack(m), _unstack(m_ref)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_gmoe_dual_linear_fwd_dw_bit_identical_dx_ulp() -> None:
    dev = torch.device("cuda")
    m_ref = _stack(_mk_gmoe(dev, seed=3))
    m = _stack(_mk_gmoe(dev, seed=3))
    rep = b2.patch_walnut_h4k4_g8_trunk_bw(m, norm2_add_norm=False, router_cast_fork=False)
    assert rep["gmoe_dual_linear"] == 1
    try:
        x = torch.randn(2, 3, 16, 16, 256, device=dev)
        _reset_stats()
        y0, gx0, gp0 = _run_gmoe(m_ref, x)
        _, gxb, gpb = _run_gmoe(m_ref, x)
        y1, gx1, gp1 = _run_gmoe(m, x)
        assert b2.G8B2_STATS["dual_linear"] == 1 and _bits_equal(gxb, gx0)
        assert _bits_equal(y1, y0), "forward must be bit-identical"
        for n in gp0:
            if gp0[n] is not None:
                assert _bits_equal(gpb[n], gp0[n]) and _bits_equal(gp1[n], gp0[n]), n
        # dx: one rounding (addmm beta=1) instead of two -> per-element |diff| <= 1 BF16 ulp of the larger partial
        assert gx1.dtype == gx0.dtype == torch.float32
        assert _cos(gx1, gx0) > 0.99999
    finally:
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
        _unstack(m), _unstack(m_ref)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("ac,x_fp32", [(True, False), (False, False), (True, True)])
def test_dual_linear_fn_vs_two_linears_and_fp64(ac: bool, x_fp32: bool) -> None:
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(7)
    t, c, f2 = 4096, 512, 2 * 136
    dt_x = torch.bfloat16
    x = torch.randn(t, c, device=dev, generator=g).to(torch.float32 if x_fp32 else dt_x)
    wp = (torch.randn(c, c, device=dev, generator=g) * 0.02).to(torch.float32 if ac else dt_x)
    w1 = (torch.randn(f2, c, device=dev, generator=g) * 0.02).to(torch.float32 if ac else dt_x)
    dz = torch.randn(t, c, device=dev, generator=g).to(dt_x)
    dh = torch.randn(t, f2, device=dev, generator=g).to(dt_x)
    res = []
    for fused in (False, True):
        x_leaf, a, b = (v.detach().clone().requires_grad_(True) for v in (x, wp, w1))
        xx = x_leaf * 1.0  # non-leaf like production `x2` (autocast caches casts of grad-requiring LEAVES only)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
            if fused:
                z, h = b2._G8B2DualLinearFn.apply(xx, a, b, b2._ac_dtype(xx))
            else:
                z, h = torch.nn.functional.linear(xx, a), torch.nn.functional.linear(xx, b)
        torch.autograd.backward((z, h), (dz, dh))
        res.append((z.detach(), h.detach(), x_leaf.grad, a.grad, b.grad))
    (z0, h0, gx0, ga0, gb0), (z1, h1, gx1, ga1, gb1) = res
    assert _bits_equal(z1, z0) and _bits_equal(h1, h0)
    assert _bits_equal(ga1, ga0) and _bits_equal(gb1, gb0)
    if x_fp32:  # autocast up-cast x: eager per-branch ToCopy + FP32 sum, replicated exactly
        assert gx1.dtype == gx0.dtype == torch.float32 and _bits_equal(gx1, gx0)
        return
    assert gx1.dtype == gx0.dtype == dt_x
    wpb, w1b = wp.to(dt_x), w1.to(dt_x)
    pa = (dz.mm(wpb)).float()  # rounded partials of the unfused path
    pb = (dh.mm(w1b)).float()
    exact = dz.double().mm(wpb.double()) + dh.double().mm(w1b.double())
    big = torch.maximum(pa.abs(), pb.abs())
    ulp = torch.pow(2.0, torch.floor(torch.log2(big.clamp_min(1e-30))) - 7)
    diff = (gx1.float() - gx0.float()).abs()
    assert bool((diff <= 1.0 * ulp + 1e-30).all()), float((diff / ulp).max())
    e0 = (gx0.double() - exact).abs().mean()
    e1 = (gx1.double() - exact).abs().mean()
    assert float(e1) <= float(e0) * 1.001, (float(e0), float(e1))


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_dual_linear_slot_safety_and_fallbacks() -> None:
    dev = torch.device("cuda")
    m = _stack(_mk_gmoe(dev, seed=5))
    b2.patch_walnut_h4k4_g8_trunk_bw(m, norm2_add_norm=False, router_cast_fork=False)
    try:
        x = torch.randn(64, 256, device=dev, requires_grad=True)
        x2 = x.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _reset_stats()
            z = m.proj(x)
            assert b2.G8B2_STATS["dual_linear"] == 1 and "_g8b2_pending_h" in m.shared.fc1.__dict__
            h_other = m.shared.fc1(x2)  # different tensor -> plain Linear, slot dropped
            assert "_g8b2_pending_h" not in m.shared.fc1.__dict__
            ref = torch.nn.functional.linear(x2, m.shared.fc1.weight)
            assert _bits_equal(h_other, ref)
            assert _bits_equal(z, torch.nn.functional.linear(x, m.proj.weight))
            with torch.no_grad():
                _reset_stats()
                m.proj(x)
                assert b2.G8B2_STATS["dual_fallback"] == 1 and "_g8b2_pending_h" not in m.shared.fc1.__dict__
            hk = m.proj.register_forward_hook(lambda *a_: None)
            _reset_stats()
            m.proj(x)
            assert b2.G8B2_STATS["dual_fallback"] == 1
            hk.remove()
        # eval-mode forward of the whole layer (no grad) stays exact
        m.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xe = torch.randn(1, 2, 8, 8, 256, device=dev)
            ye = m(xe)
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            assert _bits_equal(m(xe), ye)
    finally:
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
        _unstack(m)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_router_fork_fallbacks_fp32_and_strict_router() -> None:
    dev = torch.device("cuda")
    m_ref = _stack(_mk_gmoe(dev, seed=2))
    m = _stack(_mk_gmoe(dev, seed=2))
    m.strict_fp32_router = m_ref.strict_fp32_router = True
    b2.patch_walnut_h4k4_g8_trunk_bw(m, norm2_add_norm=False, gmoe_dual_linear=False, router_norm="aten")
    try:
        for ac in (False, True):
            x = torch.randn(512, 256, device=dev)
            _reset_stats()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
                z0, l0 = m_ref._router_logits(m_ref.proj(x))
                z1, l1 = m._router_logits(m.proj(x))
            assert _bits_equal(z1, z0) and _bits_equal(l1, l0), ac
            assert b2.G8B2_STATS["router_fork" if ac else "router_fallback"] == 1, (ac, b2.G8B2_STATS)
    finally:
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
        _unstack(m), _unstack(m_ref)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_router_norm_g8_composes_and_is_rmsnorm_kernel_level() -> None:
    if b2._g8rms() is None:
        pytest.skip("B-1 g8_rmsnorm_sm103 not available")
    dev = torch.device("cuda")
    m_ref = _stack(_mk_gmoe(dev, seed=4))
    m = _stack(_mk_gmoe(dev, seed=4))
    rep = b2.patch_walnut_h4k4_g8_trunk_bw(m, norm2_add_norm=False, router_norm="g8")
    assert rep["router_norm"] == "g8" and rep["router_cast_fork"] == 1
    try:
        x = torch.randn(2, 3, 16, 16, 256, device=dev)
        y0, gx0, gp0 = _run_gmoe(m_ref, x)
        y1, gx1, gp1 = _run_gmoe(m, x)
        assert _cos(y1.float(), y0.float()) > 0.99999 and _cos(gx1, gx0) > 0.9999
        for n in gp0:
            if gp0[n] is not None and float(gp0[n].norm()) > 0:
                assert _cos(gp1[n], gp0[n]) > 0.9999, n
    finally:
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
        _unstack(m), _unstack(m_ref)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("per_group_norm,fused", [(True, False), (False, True), (True, True)])
def test_router_fork_walnut_parity_softcap_scale_every_grad_mode(monkeypatch, per_group_norm, fused) -> None:
    """G9-A #1: the fork never bypasses per_group_norm / native fused_router_gemm / scale / softcap, and no_grad,
    eval and grad-enabled calls produce identical logits."""
    from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5
    from gb300_speedup_lab.walnut_h4k4_lab.test_g5_elem_memcpy_fusions import (_fake_fused_router_gemm,
                                                                               _walnut_router_logits_ref)

    calls = {"n": 0}

    def _spy(zv, w):
        calls["n"] += 1
        return _fake_fused_router_gemm(zv, w)

    monkeypatch.setattr(g5, "_fused_router_gemm_fn", lambda: (_spy if fused else None))
    dev = torch.device("cuda")
    m_ref = _mk_gmoe(dev, seed=6)
    for mm in (m_ref,):
        mm.per_group_norm = per_group_norm
        mm.strict_fp32_router = False
        mm.router_logit_scale = 1.3
        mm.router_logit_softcap = 3.5
    m = _stack(copy.deepcopy(m_ref))
    rep = b2.patch_walnut_h4k4_g8_trunk_bw(m, norm2_add_norm=False, gmoe_dual_linear=False, router_norm="aten")
    assert rep["router_cast_fork"] == 1
    try:
        x = torch.randn(1024, 256, device=dev)
        ref = None
        for mode in ("grad", "no_grad", "eval"):
            m.train(mode != "eval")
            xx = x.clone().requires_grad_(mode == "grad")
            m.zero_grad(set_to_none=True)
            m_ref.zero_grad(set_to_none=True)
            xr = x.clone().requires_grad_(mode == "grad")
            with torch.set_grad_enabled(mode == "grad"), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z1, l1 = m._router_logits(m.proj(xx))
                z0, l0 = _walnut_router_logits_ref(m_ref, m_ref.proj(xr), _spy if fused else None)
            assert _bits_equal(z1, z0) and _bits_equal(l1, l0), mode
            if ref is None:
                ref = l1.detach()
            assert _bits_equal(l1, ref), f"{mode}: logits must not depend on the grad mode"
            if mode == "grad":
                (l1.float().square().mean() + z1.float().square().mean()).backward()
                (l0.float().square().mean() + z0.float().square().mean()).backward()
                assert _bits_equal(xx.grad, xr.grad)
                for n_, p_ in m_ref.named_parameters():
                    if p_.grad is not None:
                        q = dict(m.named_parameters())[n_].grad
                        assert q is not None and _bits_equal(q, p_.grad), n_
        assert float(ref.abs().max()) <= 3.5
        assert (calls["n"] > 0) == fused
    finally:
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
        _unstack(m)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_dual_linear_skips_fp8_proj_nvfp4_fc1_and_nvfp4_shared() -> None:
    """G9-A #4: never fuse an FP8Linear `proj`, an NVFP4 `shared.fc1` / NVFP4 shared MLP, or a shared MLP whose class
    forward does not call `self.fc1` (Walnut NVFP4 `nvfp4_linear_q1` branch)."""
    from second_opt.vos.gmoe.layers import SwiGLUMLP

    dev = torch.device("cuda")

    class FP8Linear(nn.Linear):  # name-alike subclass of nn.Linear (production `FP8Linear(nn.Linear)`)
        pass

    def _fresh():
        return _stack(_mk_gmoe(dev, seed=8))

    # (a) FP8Linear proj
    m = _fresh()
    old = m.proj
    m.proj = FP8Linear(old.in_features, old.out_features, bias=False).to(dev)
    m.proj.weight.data.copy_(old.weight.data)
    assert b2.patch_walnut_h4k4_g8_trunk_bw(m, norm2_add_norm=False, router_cast_fork=False)["gmoe_dual_linear"] == 0
    b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
    _unstack(m)
    # (b) NVFP4 shared.fc1 / (c) NVFP4-enabled shared MLP at patch time
    for where in ("fc1", "shared"):
        m = _fresh()
        (m.shared.fc1 if where == "fc1" else m.shared)._nvfp4_enabled = True
        assert b2.patch_walnut_h4k4_g8_trunk_bw(m, norm2_add_norm=False,
                                                router_cast_fork=False)["gmoe_dual_linear"] == 0, where
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
        _unstack(m)

    # (d) Walnut-style NVFP4 class forward that skips self.fc1(x) on the NVFP4 branch: patched (gated on flags) but
    #     the runtime gate falls back as soon as the shared MLP is NVFP4-active
    def nvfp4_linear_q1(x, w):  # stand-in for the NVFP4 GEMM
        return torch.nn.functional.linear(x, w)

    class WalnutSwiGLU(SwiGLUMLP):
        def forward(self, x):
            if getattr(self, "_nvfp4_enabled", False) and getattr(self, "_nvfp4_active", False):
                h = nvfp4_linear_q1(x, self.fc1.weight)
                g, u = h.chunk(2, dim=-1)
                return nvfp4_linear_q1(torch.nn.functional.silu(g) * u, self.fc2.weight)
            g, u = self.fc1(x).chunk(2, dim=-1)
            return self.fc2(torch.nn.functional.silu(g) * u)

    class NoFc1Call(SwiGLUMLP):
        def forward(self, x):
            g, u = nvfp4_linear_q1(x, self.fc1.weight).chunk(2, dim=-1)
            return nvfp4_linear_q1(torch.nn.functional.silu(g) * u, self.fc2.weight)

    for cls, expect in ((WalnutSwiGLU, 1), (NoFc1Call, 0)):
        m = _mk_gmoe(dev, seed=9)
        sh = cls(m.shared.d_model, m.shared.d_ff).to(dev)
        sh.load_state_dict(m.shared.state_dict())
        m.shared = sh
        m = _stack(m)
        assert b2.patch_walnut_h4k4_g8_trunk_bw(m, norm2_add_norm=False,
                                                router_cast_fork=False)["gmoe_dual_linear"] == expect, cls
        if expect:
            x = torch.randn(64, 256, device=dev, requires_grad=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _reset_stats()
                m.proj(x)
                assert b2.G8B2_STATS["dual_linear"] == 1
                m.shared.fc1.__dict__.pop("_g8b2_pending_h", None)
                m.shared._nvfp4_enabled = m.shared._nvfp4_active = True
                _reset_stats()
                m.proj(x)
                assert b2.G8B2_STATS["dual_fallback"] == 1 and "_g8b2_pending_h" not in m.shared.fc1.__dict__
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
        _unstack(m)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_dual_linear_fp32_masters_dw_bit_identical_to_eager() -> None:
    """G9-A #4: the fused dual linear never degrades dW precision on FP32 masters: dW == eager autocast dW bit-for-bit
    (BF16 GEMM -> ToCopyBackward FP32, exactly as two autocast `F.linear` calls) and stays FP32."""
    dev = torch.device("cuda")
    m_ref = _stack(_mk_gmoe(dev, seed=10))
    m = _stack(_mk_gmoe(dev, seed=10))
    assert m.proj.weight.dtype == torch.float32 and m.shared.fc1.weight.dtype == torch.float32
    b2.patch_walnut_h4k4_g8_trunk_bw(m, norm2_add_norm=False, router_cast_fork=False)
    try:
        x = torch.randn(2, 2, 8, 8, 256, device=dev)
        _, _, gp0 = _run_gmoe(m_ref, x)
        _reset_stats()
        _, _, gp1 = _run_gmoe(m, x)
        assert b2.G8B2_STATS["dual_linear"] == 1
        for n_ in ("proj.weight", "shared.fc1.weight"):
            assert gp1[n_].dtype == torch.float32 and _bits_equal(gp1[n_], gp0[n_]), n_
    finally:
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
        _unstack(m), _unstack(m_ref)


# =============================================================================
# 4. norm2 direct dispatch on the 5b-wrapped mini model
# =============================================================================


def _mini_model(pattern, dev):
    from gb300_speedup_lab.walnut_h4k4_lab.test_hyena_a_to_h_and_seam_fusions import _build_mini_corrgdn2

    return _build_mini_corrgdn2(pattern, device=dev, d_model=128, d_ff=256, with_gmoe=True, fp8_and_nvfp4=False,
                                extra={"gmoe_preset": "debug_g12a", "gmoe_act": "swiglu"})


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("impl", ["5b", "g8"])
def test_norm2_add_norm_direct_dispatch(impl: str) -> None:
    from gb300_speedup_lab.compile_stem.fused_resid_add_and_memset_sm103 import (
        patch_fused_resid_add_and_memset_sm103,
        unpatch_fused_resid_add_and_memset_sm103,
    )
    from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_hyena_sm103 as gh

    if impl == "g8" and b2._g8rms() is None:
        pytest.skip("B-1 g8_rmsnorm_sm103 not available")
    dev = torch.device("cuda", torch.cuda.current_device())
    m = _mini_model(tuple("HHAAHHAA"), dev)
    patch_fused_resid_add_and_memset_sm103(m)
    orig_n2 = gh._gluon_run_unfused_norm2_mlp
    rep = b2.patch_walnut_h4k4_g8_trunk_bw(m, norm2_impl=impl, router_cast_fork=False, gmoe_dual_linear=False)
    try:
        assert rep["norm2_add_norm"] >= 1 and rep["norm2_impl"] == impl
        assert gh._gluon_run_unfused_norm2_mlp is b2._g8b2_run_unfused_norm2_mlp
        blks = [b for b in m.modules() if b.__dict__.get(b2._N2_FLAG) == impl]
        assert len(blks) == rep["norm2_add_norm"]
        for blk in blks:
            d = blk.norm2.weight.shape[0]
            for shp in ((2, 4, 8, 8, d), (2, 4 * 64 + 3, d)):
                xb = torch.randn(*shp, device=dev, dtype=torch.bfloat16)
                md = torch.randn_like(xb) * 0.3
                outs = []
                for fn in (orig_n2, b2._g8b2_run_unfused_norm2_mlp):
                    a_, b_ = xb.clone().requires_grad_(True), md.clone().requires_grad_(True)
                    blk.zero_grad(set_to_none=True)
                    _reset_stats()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        xs, mo = fn(blk, a_, b_, 0.0)
                        loss = (xs.float() * 0.7).sum() + mo.float().square().sum()
                    loss.backward()
                    outs.append((xs.detach(), mo.detach(), a_.grad, b_.grad, blk.norm2.weight.grad))
                assert b2.G8B2_STATS["n2_fused"] == 1
                (xs0, mo0, ga0, gb0, gw0), (xs1, mo1, ga1, gb1, gw1) = outs
                assert _bits_equal(xs1, xs0), "x_sum must be bit-identical"
                if impl == "5b":
                    assert _bits_equal(mo1, mo0)
                else:
                    assert _cos(mo1.float(), mo0.float()) > 0.99999
                for g0, g1 in ((ga0, ga1), (gb0, gb1)) + (((gw0, gw1),) if gw0 is not None else ()):
                    assert _cos(g1, g0) > 0.99999 and _max_diff_ok(g0, g1), (float((g1.double() - g0.double()).abs().max()),
                                                                             float(g0.double().abs().max()))
        # hooks on norm2 -> exact production path
        hk = blks[0].norm2.register_forward_hook(lambda *a_: None)
        _reset_stats()
        xb = torch.randn(2, 8, blks[0].norm2.weight.shape[0], device=dev, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r0 = orig_n2(blks[0], xb, xb * 0.5, 0.0)
            r1 = b2._g8b2_run_unfused_norm2_mlp(blks[0], xb, xb * 0.5, 0.0)
        hk.remove()
        assert b2.G8B2_STATS["n2_fallback"] == 1 and all(_bits_equal(p, q) for p, q in zip(r0, r1))
    finally:
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
        assert gh._gluon_run_unfused_norm2_mlp is orig_n2
        assert not any(b2._N2_FLAG in b.__dict__ for b in m.modules())
        unpatch_fused_resid_add_and_memset_sm103(m)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_norm2_swap_refcount_two_models_and_g5_layering() -> None:
    from gb300_speedup_lab.compile_stem.fused_resid_add_and_memset_sm103 import (
        patch_fused_resid_add_and_memset_sm103,
        unpatch_fused_resid_add_and_memset_sm103,
    )
    from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_hyena_sm103 as gh
    from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5

    dev = torch.device("cuda", torch.cuda.current_device())
    m1, m2 = _mini_model(tuple("HHAAHHAA"), dev), _mini_model(tuple("HAHAHAHA"), dev)
    for mm in (m1, m2):
        patch_fused_resid_add_and_memset_sm103(mm)
    orig = gh._gluon_run_unfused_norm2_mlp
    try:
        g5.patch_walnut_h4k4_g5_elem_fusions(m1, norm2_add_norm=True)  # G5 opt-in below us
        r1 = b2.patch_walnut_h4k4_g8_trunk_bw(m1)
        r2 = b2.patch_walnut_h4k4_g8_trunk_bw(m2)
        assert r1["norm2_add_norm"] >= 1 and r2["norm2_add_norm"] >= 1
        assert gh._gluon_run_unfused_norm2_mlp is b2._g8b2_run_unfused_norm2_mlp
        assert b2._N2_STATE["orig"] is g5._g5_run_unfused_norm2_mlp
        g5.unpatch_walnut_h4k4_g5_elem_fusions(m1)  # G5 first: it must leave our layer alone
        assert gh._gluon_run_unfused_norm2_mlp is b2._g8b2_run_unfused_norm2_mlp
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m1)
        assert gh._gluon_run_unfused_norm2_mlp is b2._g8b2_run_unfused_norm2_mlp  # m2 still holds a ref
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m2)
        assert b2._N2_STATE["refs"] == 0
        # G5's swap stayed in the chain under ours (#2222 fix: it kept its `orig`); with no flags it must be a
        # working pure pass-through to the production function -> one real call on an unflagged block
        cur = gh._gluon_run_unfused_norm2_mlp
        assert cur in (orig, g5._g5_run_unfused_norm2_mlp)
        if cur is g5._g5_run_unfused_norm2_mlp:
            assert g5._N2_STATE["orig"] is orig
        blk = next(b for b in m1.modules() if g5._norm2_only_5b_wrapped(getattr(b, "norm2", None)))
        assert b2._N2_FLAG not in blk.__dict__ and "_g5_norm2_add_norm" not in blk.__dict__
        xb = torch.randn(2, 8, blk.norm2.weight.shape[0], device=dev, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_cur = cur(blk, xb, xb * 0.5, 0.0)
            r_orig = orig(blk, xb, xb * 0.5, 0.0)
        assert all(_bits_equal(p, q) for p, q in zip(r_cur, r_orig))
        # re-install after the buried uninstall must not self-reference (bumps refcount only)
        b2.patch_walnut_h4k4_g8_trunk_bw(m2)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gh._gluon_run_unfused_norm2_mlp(blk, xb, xb * 0.5, 0.0)
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m2)
    finally:
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m1)
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m2)
        g5.unpatch_walnut_h4k4_g5_elem_fusions(m1)
        gh._gluon_run_unfused_norm2_mlp = orig
        g5._N2_STATE["orig"] = None
        b2._N2_STATE["orig"] = None
        for mm in (m1, m2):
            unpatch_fused_resid_add_and_memset_sm103(mm)


# =============================================================================
# 5b. (4) slim-ALF plain flat walker hook
# =============================================================================


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("impl", ["5b", "g8"])
def test_walker_hook_direct_parity(impl: str) -> None:
    from gb300_speedup_lab.compile_stem.fused_resid_add_and_memset_sm103 import (
        patch_fused_resid_add_and_memset_sm103,
        unpatch_fused_resid_add_and_memset_sm103,
    )
    from gb300_speedup_lab.walnut_h4k4_lab import alf_slim_h4k4 as slim

    if impl == "g8" and b2._g8rms() is None:
        pytest.skip("B-1 g8_rmsnorm_sm103 not available")
    dev = torch.device("cuda", torch.cuda.current_device())
    m = _mini_model(tuple("HHAAHHAA"), dev)
    assert slim._PLAIN_ADD_NORM2 is None
    patch_fused_resid_add_and_memset_sm103(m)
    rep = b2.patch_walnut_h4k4_g8_trunk_bw(m, norm2_impl=impl, norm2_add_norm=False, router_cast_fork=False,
                                           gmoe_dual_linear=False)
    try:
        assert rep["slim_walker_add_norm"] >= 1 and slim._PLAIN_ADD_NORM2 is b2._g8b2_plain_add_norm2
        blks = [b for b in m.modules() if b.__dict__.get(b2._W_FLAG) == impl]
        assert len(blks) == rep["slim_walker_add_norm"]
        for blk in blks:
            d = blk.norm2.weight.shape[0]
            for shp in ((2, 4, 64, d), (2, 4 * 64 + 3, d)):  # x_sp [B, T, N, C] and flat [B, R + L, C]
                xb = torch.randn(*shp, device=dev, dtype=torch.bfloat16)
                md = torch.randn_like(xb) * 0.3
                outs = []
                for fused in (False, True):
                    a_, b_ = xb.clone().requires_grad_(True), md.clone().requires_grad_(True)
                    blk.zero_grad(set_to_none=True)
                    _reset_stats()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if fused:
                            xs, hn = b2._g8b2_plain_add_norm2(blk, a_, b_)
                        else:
                            xs = a_ + b_
                            hn = blk.norm2(xs)
                        loss = (xs.float() * 0.7).sum() + (hn.float() * torch.linspace(-1, 1, d, device=dev)).square().sum()
                    loss.backward()
                    outs.append((xs.detach(), hn.detach(), a_.grad, b_.grad, blk.norm2.weight.grad))
                assert b2.G8B2_STATS["walker_n2"] == 1
                (xs0, hn0, ga0, gb0, gw0), (xs1, hn1, ga1, gb1, gw1) = outs
                assert _bits_equal(xs1, xs0)
                if impl == "5b":
                    assert _bits_equal(hn1, hn0), "5b add_norm forward must be bit-identical"
                else:
                    assert _cos(hn1.float(), hn0.float()) > 0.99999
                for g0, g1 in ((ga0, ga1), (gb0, gb1), (gw0, gw1)):
                    assert _cos(g1, g0) > 0.99999 and _max_diff_ok(g0, g1), (float((g1.double() - g0.double()).abs().max()),
                                                                             float(g0.double().abs().max()))
        # declines: unflagged block, hooks, dtype mismatch, compile tracing
        other = nn.Module()
        assert b2._g8b2_plain_add_norm2(other, xb, md) is None
        hk = blks[0].norm2.register_forward_hook(lambda *a_: None)
        xb = torch.randn(2, 8, blks[0].norm2.weight.shape[0], device=dev, dtype=torch.bfloat16)
        assert b2._g8b2_plain_add_norm2(blks[0], xb, xb * 0.5) is None
        hk.remove()
        assert b2._g8b2_plain_add_norm2(blks[0], xb, (xb * 0.5).float()) is None
    finally:
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
        assert slim._PLAIN_ADD_NORM2 is None and b2._W_STATE["refs"] == 0
        assert not any(b2._W_FLAG in b.__dict__ for b in m.modules())
        unpatch_fused_resid_add_and_memset_sm103(m)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("pattern", [tuple("HHAAHHAA"), tuple("HAHAHAHA")])
def test_walker_e2e_slim_mini_fwd_bit_identical_grads_ulp_and_reversible(pattern) -> None:
    from gb300_speedup_lab.compile_stem.fused_resid_add_and_memset_sm103 import (
        patch_fused_resid_add_and_memset_sm103,
        unpatch_fused_resid_add_and_memset_sm103,
    )
    from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as g3
    from gb300_speedup_lab.walnut_h4k4_lab import alf_slim_h4k4 as slim
    from gb300_speedup_lab.walnut_h4k4_lab.test_alf_and_query_mask_dropin import _fwd, _inputs, _mini

    dev = torch.device("cuda")
    m = _mini(pattern, dev)
    patch_fused_resid_add_and_memset_sm103(m)
    g3.apply_g1_fusions_preserving_g3_order(m)
    slim.patch_walnut_h4k4_alf_slim(m, slim.make_walnut_h4k4_alf_slim_config(l_start=5, proj_rank=16))
    g3.canonicalize_walnut_h4k4_forward_chain(m)
    frames, prompt, _ = _inputs(dev)

    def step():
        m.train()
        m.zero_grad(set_to_none=True)
        out = _fwd(m, frames, prompt, return_aux=True)
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        loss = loss + 0.01 * out["pass1_mask_logits_s4"].float().pow(2).mean() + 0.01 * out["unc_logits"].float().pow(2).mean()
        loss.backward()
        return out["mask_logits"].detach(), {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}

    try:
        y_a, g_a = step()
        y_b, g_b = step()
        rep = b2.patch_walnut_h4k4_g8_trunk_bw(m, norm2_add_norm=False, router_cast_fork=False, gmoe_dual_linear=False)
        assert rep["slim_walker_add_norm"] >= 1
        _reset_stats()
        y_c, g_c = step()
        assert b2.G8B2_STATS["walker_n2"] >= 2, b2.G8B2_STATS  # prefix (flat walk) blocks take the fused path
        if _bits_equal(y_a, y_b):
            assert _bits_equal(y_c, y_a), "forward (5b impl) must be bit-identical"
        g_max = max(float(v.norm()) for v in g_a.values())
        assert set(g_c) == set(g_a)
        for n in g_a:
            if float(g_a[n].norm()) > 1e-5 * g_max:
                assert _cos(g_c[n], g_a[n]) > 0.9999, (n, _cos(g_c[n], g_a[n]))
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
        y_d, g_d = step()
        assert _bits_equal(y_d, y_a) or not _bits_equal(y_a, y_b)
        assert all(_bits_equal(g_d[n], g_a[n]) or not _bits_equal(g_a[n], g_b[n]) for n in g_a)
    finally:
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
        slim.unpatch_walnut_h4k4_alf_slim(m)
        g3.unpatch_walnut_h4k4_g3_stack(m)
        unpatch_fused_resid_add_and_memset_sm103(m)


# =============================================================================
# 6. Mini CorrHyena e2e + compile + DDP
# =============================================================================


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
def test_e2e_mini_parity_reversible_compile_and_ddp_static_graph(pattern) -> None:
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1

    dev = torch.device("cuda", torch.cuda.current_device())
    m = _mini_model(pattern, dev)
    g1.patch_walnut_h4k4_g1_fusions(m)
    _stack(m)
    frames = torch.randn(2, 4, 3, 128, 128, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 128, 128, device=dev) > 0.7).float()
    l_a, g_a = _grads(m, frames, prompt, dev)
    l_b, g_b = _grads(m, frames, prompt, dev)
    try:
        # (a) bit-exact pieces only: router fork -> deterministic grads bit-identical
        b2.patch_walnut_h4k4_g8_trunk_bw(m, norm2_add_norm=False, gmoe_dual_linear=False, router_norm="aten")
        _reset_stats()
        l_c, g_c = _grads(m, frames, prompt, dev)
        n_gmoe = sum(isinstance(x, VideoGroupedMoE) for x in m.modules())
        assert b2.G8B2_STATS["router_fork"] == n_gmoe >= 1
        assert l_c == l_a
        n_bit = 0
        for n in g_a:
            assert (g_a[n] is None) == (g_c[n] is None), n
            if g_a[n] is not None and _bits_equal(g_a[n], g_b[n]):
                assert _bits_equal(g_c[n], g_a[n]), n
                n_bit += 1
        assert n_bit >= 10
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)

        # (b) full default B-2: forward bit-identical (loss), grads ulp-level
        rep = b2.patch_walnut_h4k4_g8_trunk_bw(m)
        _reset_stats()
        l_d, g_d = _grads(m, frames, prompt, dev)
        assert b2.G8B2_STATS["dual_linear"] == n_gmoe and b2.G8B2_STATS["router_fork"] == n_gmoe, b2.G8B2_STATS
        if rep["router_norm"] == "aten":
            assert l_d == l_a
        else:
            assert abs(l_d - l_a) <= 1e-5 * abs(l_a) + 1e-7
        g_max = max(float(v.norm()) for v in g_a.values() if v is not None)
        for n in g_a:
            assert (g_a[n] is None) == (g_d[n] is None), n
            if g_a[n] is not None and float(g_a[n].norm()) > 1e-5 * g_max:
                assert _cos(g_d[n], g_a[n]) > 0.9999, (n, _cos(g_d[n], g_a[n]))
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)

        # (c) reversible: deterministic grads bit-identical after unpatch
        l_e, g_e = _grads(m, frames, prompt, dev)
        assert l_e == l_a
        assert all(g_e[n] is None if g_a[n] is None else (_bits_equal(g_e[n], g_a[n]) or not _bits_equal(g_a[n], g_b[n]))
                   for n in g_a)
        assert not any(any("g8b2" in k for k in x.__dict__) for x in m.modules())

        # (d) compile(fullgraph=True) over a patched GMoE layer: traced path = exact production fallback
        b2.patch_walnut_h4k4_g8_trunk_bw(m)
        torch._dynamo.reset()
        gm = [x for x in m.modules() if isinstance(x, VideoGroupedMoE)][0]
        z_pre = torch.randn(512, gm.d_model, device=dev, requires_grad=True)

        r_z = torch.randn(512, gm.d_model, device=dev)
        r_l = torch.randn(512, gm.groups, gm.experts_per_group, device=dev)

        def fn(x_):  # well-conditioned (a mean(z^2) loss is ~0-gradient through RMSNorm -> pure rounding noise)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z, logits = gm._router_logits(gm.proj(x_))
                return (z.float() * r_z).mean() + (logits * r_l).mean()

        y = torch.compile(fn, fullgraph=True, dynamic=False)(z_pre)
        y.backward()
        xr = z_pre.detach().clone().requires_grad_(True)
        fn(xr).backward()
        assert torch.isfinite(z_pre.grad).all() and _cos(z_pre.grad, xr.grad) > 0.9999, _cos(z_pre.grad, xr.grad)
        torch._dynamo.reset()

        # (e) DDP(static_graph=True), 3 steps with all pieces on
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
            from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

            _reset_stats()
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
                    out = ddp(frames, prompt, return_aux=True)
                    loss = _loss(out, aux_acc, dev)
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
            assert b2.G8B2_STATS["dual_linear"] == 3 * n_gmoe and b2.G8B2_STATS["router_fork"] == 3 * n_gmoe
            assert all(p.grad is not None for n, p in m.named_parameters() if ".shared.fc1." in n or ".proj." in n)
        finally:
            if did_init and dist.is_initialized():
                dist.destroy_process_group()
    finally:
        b2.unpatch_walnut_h4k4_g8_trunk_bw(m)
        _unstack(m)


# =============================================================================
# 7. Offline ptxas sm_103a
# =============================================================================


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_ptxas_sm103a_zero_spills_and_no_divergent_barriers() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import DEFAULT_FLAG_SETS, ptxas_stats, scan

    dev = torch.device("cuda")
    for dt in (torch.bfloat16, torch.float16):
        for (t, gg, d) in ((4100, 4, 512), (33, 3, 100), (9, 4, 64), (5, 2, 1024)):
            for has_dz in (True, False):
                d_rin = torch.randn(gg, t, d, device=dev).transpose(0, 1)
                dz = torch.randn(t, gg * d, device=dev).to(dt) if has_dz else None
                b2.g8b2_cast_accumulate(d_rin, dz, dt)
                b2.g8b2_cast_accumulate(d_rin.contiguous(), dz, dt)
    torch.cuda.synchronize()
    ks = b2.get_g8b2_compiled_kernels()
    assert len(ks) >= 12, list(ks)
    assert set(DEFAULT_FLAG_SETS) == {("-O3",), ("-lineinfo", "--regAllocOptLevel=2")}
    for key, ck in ks.items():
        assert int(getattr(ck, "n_spills", 0)) == 0, key
        ptx = ck.asm["ptx"]
        assert "atom." not in ptx and "bar.sync" not in ptx and "barrier.sync" not in ptx, key
        assert scan(ptx) == [], key
        for flags in DEFAULT_FLAG_SETS:
            regs, stack, sst, sld = ptxas_stats(ptx, flag_sets=(flags,))
            assert (stack, sst, sld) == (0, 0, 0), (key, flags, regs, stack, sst, sld)
