"""Tests for moe_bench/kernels/parallel_shared_moe.py (CPU + GB300 GPU).

CPU:  CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_parallel_shared_moe.py -p no:cacheprovider
GPU:  gpu_lock.sh -- python -m pytest -q tests/test_parallel_shared_moe.py -p no:cacheprovider
"""
from __future__ import annotations

import gc
import os
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(ROOT))
for p in (ROOT, REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
_SO_SRC = os.path.join(REPO_ROOT, "b300_400m_scratch", "src")
if _SO_SRC not in sys.path:
    sys.path.append(_SO_SRC)

from moe_bench.kernels import parallel_shared_moe as psm  # noqa: E402
from moe_bench.layers.moe_layers import GroupedMoE, LatentMoE  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
DEVS = ["cpu"] + (["cuda"] if HAS_CUDA else [])
SRC = os.path.join(ROOT, "moe_bench", "kernels", "parallel_shared_moe.py")
BENCH_SRC = os.path.join(ROOT, "bench", "bench_parallel_shared_moe.py")


def _gen(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def _randn(shape, seed=0, dtype=torch.float32, dev="cpu"):
    return torch.randn(shape, generator=_gen(seed), dtype=torch.float64).to(device=dev, dtype=dtype)


def _video_classes():
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE, VideoLatentMoE
    return VideoLatentMoE, VideoGroupedMoE


def _pair(build, dev="cpu"):
    ref = build().to(dev)
    mod = build().to(dev)
    mod.load_state_dict(ref.state_dict())
    return ref, mod


def _assert_grads_equal(ref, mod, rtol=1e-4, atol=1e-5):
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), mod.named_parameters()):
        assert n1 == n2
        if p1.grad is None:
            assert p2.grad is None, n1
        else:
            torch.testing.assert_close(p2.grad, p1.grad, rtol=rtol, atol=atol, msg=f"grad mismatch {n1}")


# ----------------------------------------------------------------------------- static hygiene


def test_static_hygiene():
    for path in (SRC, BENCH_SRC):
        src = open(path).read()
        for tok in (".item(", "bincount", ".amax(", "QuACK", "/home/catid/second", "torch.save(", "RMSNorm2D"):
            assert tok not in src, (path, tok)


# ----------------------------------------------------------------------------- horizontal_linear


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("with_bias", [False, True])
def test_horizontal_linear_parity_and_grads(dev, with_bias):
    x = _randn((19, 32), seed=1, dev=dev).requires_grad_()
    w1 = _randn((16, 32), seed=2, dev=dev).requires_grad_()
    w2 = _randn((48, 32), seed=3, dev=dev).requires_grad_()
    b1 = _randn((16,), seed=4, dev=dev).requires_grad_() if with_bias else None
    b2 = _randn((48,), seed=5, dev=dev).requires_grad_() if with_bias else None
    y1, y2 = psm.horizontal_linear(x, w1, w2, b1, b2)
    g1, g2 = _randn((19, 16), seed=6, dev=dev), _randn((19, 48), seed=7, dev=dev)
    ((y1 * g1).sum() + (y2 * g2).sum()).backward()
    cl = [t.detach().clone().requires_grad_() if t is not None else None for t in (x, w1, w2, b1, b2)]
    ((F.linear(cl[0], cl[1], cl[3]) * g1).sum() + (F.linear(cl[0], cl[2], cl[4]) * g2).sum()).backward()
    torch.testing.assert_close(y1, F.linear(x, w1, b1).detach(), rtol=1e-5, atol=1e-5)
    for a, b in zip((x, w1, w2, b1, b2), cl):
        if a is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-5)


def test_horizontal_linear_fp64_gradcheck_partial_grads_and_double_backward_guard():
    x = _randn((5, 6), seed=10, dtype=torch.float64).requires_grad_()
    w1 = _randn((4, 6), seed=11, dtype=torch.float64).requires_grad_()
    w2 = _randn((7, 6), seed=12, dtype=torch.float64).requires_grad_()
    b1 = _randn((4,), seed=13, dtype=torch.float64).requires_grad_()
    b2 = _randn((7,), seed=14, dtype=torch.float64).requires_grad_()
    assert torch.autograd.gradcheck(lambda *a: psm.horizontal_linear(*a), (x, w1, w2, b1, b2),
                                    eps=1e-6, atol=1e-6, rtol=1e-4)
    _, y2 = psm.horizontal_linear(x, w1, w2, b1, b2)
    gx, gw1, gw2, gb1, gb2 = torch.autograd.grad(y2.sum(), (x, w1, w2, b1, b2), allow_unused=True)
    assert gw1 is None and gb1 is None and gx is not None and gw2 is not None and gb2 is not None
    # #1219 P2 #3 / #1239: higher derivatives fail loudly (never silently detached or dropped)
    y1, _ = psm.horizontal_linear(x, w1, w2)
    with pytest.raises(RuntimeError, match="double backward"):
        torch.autograd.grad(y1.sum(), (w1,), create_graph=True)


def test_1219_unused_branch_mutation_matches_native_and_empty_tokens():
    # P2 #13: mutating only the unused weight must not break backward (native per-branch semantics)
    x = _randn((4, 6), seed=20).requires_grad_()
    w1 = _randn((3, 6), seed=21).requires_grad_()
    w2 = _randn((5, 6), seed=22).requires_grad_()
    y1, _ = psm.horizontal_linear(x, w1, w2)
    with torch.no_grad():
        w2.add_(1.0)
    y1.sum().backward()
    torch.testing.assert_close(x.grad, w1.detach().sum(0).expand(4, 6))
    # ... while mutating a USED weight raises the standard version error
    x2 = _randn((4, 6), seed=23).requires_grad_()
    y1b, _ = psm.horizontal_linear(x2, w1, w2)
    with torch.no_grad():
        w1.add_(1.0)
    with pytest.raises(RuntimeError, match="inplace"):
        y1b.sum().backward()
    # zero tokens
    x0 = torch.empty((0, 6), requires_grad=True)
    w3 = _randn((3, 6), seed=24).requires_grad_()
    w4 = _randn((5, 6), seed=25).requires_grad_()
    a, b = psm.horizontal_linear(x0, w3, w4)
    (a.sum() + b.sum()).backward()
    assert x0.grad.shape == (0, 6) and torch.equal(w3.grad, torch.zeros_like(w3))


def test_1219_dtype_policy_bias_rounding_and_compile_unused_grad():
    # P2 #5: complex & mixed dtypes delegate to native semantics
    xc = torch.tensor([[1 + 2j]], requires_grad=True)
    wc1 = torch.tensor([[3 + 4j]], requires_grad=True)
    wc2 = torch.tensor([[1 - 1j]], requires_grad=True)
    y1, y2 = psm.horizontal_linear(xc, wc1, wc2)
    (y1.real.sum() + y2.real.sum()).backward()
    xr, w1r, w2r = (t.detach().clone().requires_grad_() for t in (xc, wc1, wc2))
    (F.linear(xr, w1r).real.sum() + F.linear(xr, w2r).real.sum()).backward()
    torch.testing.assert_close(wc1.grad, w1r.grad)
    with pytest.raises(RuntimeError):
        psm.horizontal_linear(torch.ones(2, 3), torch.ones(4, 3, dtype=torch.float64), torch.ones(5, 3))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y64, _ = psm.horizontal_linear(torch.full((1, 1), 1.0001, dtype=torch.float64),
                                       torch.full((1, 1), 1.0001, dtype=torch.float64),
                                       torch.ones(1, 1, dtype=torch.float64))
    assert y64.dtype == torch.float64
    # P2 #6: bias added inside the GEMM (single rounding) on the inference path
    xb = torch.full((1, 1), 1.0078125, dtype=torch.bfloat16)
    wb = torch.full((1, 1), 1.0078125, dtype=torch.bfloat16)
    bb = torch.full((1,), -1.015625, dtype=torch.bfloat16)
    with torch.no_grad():
        yb, _ = psm.horizontal_linear(xb, wb, wb, bb, bb, cache=psm.HorizontalWeightCache())
    assert torch.equal(yb, F.linear(xb, wb, bb))
    pk = psm.PackedInputProj(1, 1, 1, bias1=True, bias2=True, dtype=torch.bfloat16)
    with torch.no_grad():
        pk.weight.fill_(1.0078125)
        pk.bias1.fill_(-1.015625)
        pk.bias2.fill_(-1.015625)
        assert torch.equal(pk(xb)[0], F.linear(xb, wb, bb))
    # P1 #7: compiled training keeps undefined grad for the unused branch (no weight-decay drift)
    x = torch.ones(3, 4, requires_grad=True)
    w1 = torch.ones(2, 4, requires_grad=True)
    w2 = torch.ones(5, 4, requires_grad=True)
    cf = torch.compile(lambda a, b, c: psm.horizontal_linear(a, b, c)[0].sum(), fullgraph=True, backend="eager")
    cf(x, w1, w2).backward()
    assert w2.grad is None
    opt = torch.optim.AdamW([w1, w2], lr=0.1, weight_decay=0.5)
    opt.step()
    assert torch.equal(w2.detach(), torch.ones(5, 4))


@pytest.mark.parametrize("dev", DEVS)
def test_horizontal_linear_validation(dev):
    w1 = _randn((8, 16), seed=21, dev=dev)
    w2 = _randn((12, 16), seed=22, dev=dev)
    with pytest.raises(ValueError):
        psm.horizontal_linear(torch.empty((2, 3, 16), device=dev), w1, w2)
    with pytest.raises(ValueError):
        psm.horizontal_linear(torch.empty((2, 16), device=dev), torch.empty((8, 15), device=dev), w2)


# ----------------------------------------------------------------------------- weight cache


def test_weight_cache_version_weakref_refresh_capacity_and_inference_mode():
    cache = psm.HorizontalWeightCache(max_entries=4)
    x = _randn((4, 16), seed=30)
    w1, w2 = _randn((8, 16), seed=31), _randn((12, 16), seed=32)
    with torch.no_grad():
        psm.horizontal_linear(x, w1, w2, cache=cache)
        psm.horizontal_linear(x, w1, w2, cache=cache)
        assert (cache.misses, cache.hits) == (1, 1)
        w1.add_(0.5)
        y1, _ = psm.horizontal_linear(x, w1, w2, cache=cache)
        assert cache.misses == 2
        torch.testing.assert_close(y1, F.linear(x, w1))
        ptr = cache.get(w1, w2, x.dtype).data_ptr()
        w1.add_(0.25)
        assert cache.refresh_inplace() == 1
        assert cache.get(w1, w2, x.dtype).data_ptr() == ptr
        torch.testing.assert_close(psm.horizontal_linear(x, w1, w2, cache=cache)[0], F.linear(x, w1))
        # P2 #1 (#1215): resized source -> evicted, never crashes or blesses bad geometry
        w2.resize_(6, 16)
        assert cache.refresh_inplace() == 0 and cache.stats()["entries"] == 0
        del w1, w2
        gc.collect()
        assert cache.stats()["entries"] == 0
        ws = [(_randn((4, 16), seed=40 + i), _randn((6, 16), seed=60 + i)) for i in range(6)]
        for a, b in ws:
            psm.horizontal_linear(x, a, b, cache=cache)
        assert cache.stats()["entries"] <= 4
    # P2 #12: capacity 0 disables caching; negative rejected
    c0 = psm.HorizontalWeightCache(0)
    with torch.no_grad():
        psm.horizontal_linear(x, ws[0][0], ws[0][1], cache=c0)
    assert c0.stats()["entries"] == 0
    with pytest.raises(ValueError):
        psm.HorizontalWeightCache(-1)
    # P1 #4 (#1219): inference_mode tensors bypass versioned caching; cache built in inference mode refreshes
    c1 = psm.HorizontalWeightCache()
    wa, wb = _randn((3, 16), seed=70), _randn((5, 16), seed=71)
    with torch.inference_mode():
        wi1, wi2 = wa.clone(), wb.clone()
        psm.horizontal_linear(x, wi1, wi2, cache=c1)
        assert c1.stats()["entries"] == 0
        psm.horizontal_linear(x, wa, wb, cache=c1)
    assert c1.stats()["entries"] == 1
    with torch.no_grad():
        wa.add_(1.0)
    assert c1.refresh_inplace() == 1
    with torch.no_grad():
        torch.testing.assert_close(psm.horizontal_linear(x, wa, wb, cache=c1)[0], F.linear(x, wa))
    # FakeTensorMode bypass + direct get under compile
    from torch._subclasses.fake_tensor import FakeTensorMode
    c2 = psm.HorizontalWeightCache()
    with FakeTensorMode(), torch.no_grad():
        f1, f2 = psm.horizontal_linear(torch.empty(5, 16), torch.empty(8, 16), torch.empty(12, 16), cache=c2)
        assert f1.shape == (5, 8) and f2.shape == (5, 12)
    assert c2.stats()["entries"] == 0
    cg = torch.compile(lambda a, b: c2.get(a, b, a.dtype).sum(), fullgraph=True, backend="eager")
    assert torch.isfinite(cg(wa, wb))


def test_packed_input_proj_roundtrip():
    lin1, lin2 = nn.Linear(16, 8, bias=True), nn.Linear(16, 12, bias=False)
    packed = psm.PackedInputProj.from_linears(lin1, lin2)
    x = _randn((7, 16), seed=50)
    y1, y2 = packed(x)
    torch.testing.assert_close(y1, lin1(x))
    torch.testing.assert_close(y2, lin2(x))
    with torch.no_grad():
        packed.weight.mul_(2.0)
    packed.export_to_linears(lin1, lin2)
    torch.testing.assert_close(packed(x)[0], lin1(x))


# ----------------------------------------------------------------------------- Stage-1 T128 parity


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("mode", psm.VALID_MODES)
@pytest.mark.parametrize("norm_mode", ["global", "per_group"])
@pytest.mark.parametrize("act", ["swiglu", "relu2"])
def test_t128_grouped_moe_train_and_eval_parity(dev, mode, norm_mode, act):
    torch.manual_seed(101)
    ref, mod = _pair(lambda: GroupedMoE(d_model=32, groups=4, experts_per_group=8, top_k=2, expert_ffn=16,
                                        shared_ffn=16, norm_mode=norm_mode, act=act, aux_coef_base=1e-2), dev)
    with torch.no_grad():
        ref.route_bias.copy_(_randn((4, 8), seed=102, dev=dev) * 0.02)
        mod.route_bias.copy_(ref.route_bias)
    assert psm.patch_parallel_shared_moe(mod, mode=mode) == 1
    xr = _randn((2, 7, 32), seed=103, dev=dev).requires_grad_()
    xm = xr.detach().clone().requires_grad_()
    yr, ym = ref(xr), mod(xm)
    torch.testing.assert_close(ym, yr, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(mod.aux_loss, ref.aux_loss, rtol=1e-4, atol=1e-6)
    assert torch.equal(mod.last_counts, ref.last_counts)
    gw = _randn((2, 7, 32), seed=104, dev=dev)
    ((yr * gw).sum() + ref.aux_loss).backward()
    ((ym * gw).sum() + mod.aux_loss).backward()
    torch.testing.assert_close(xm.grad, xr.grad, rtol=1e-4, atol=1e-5)
    _assert_grads_equal(ref, mod)
    ref.eval()
    mod.eval()
    with torch.no_grad():
        xe = _randn((3, 5, 32), seed=105, dev=dev)
        torch.testing.assert_close(mod(xe), ref(xe), rtol=1e-4, atol=1e-5)
    assert psm.patch_parallel_shared_moe(mod, mode="seq") == 1
    assert psm.unpatch_parallel_shared_moe(mod) == 1
    assert "forward" not in mod.__dict__ and not hasattr(mod, "_parallel_shared_orig_forward")


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("mode", psm.VALID_MODES)
@pytest.mark.parametrize("shared_gate", [False, True])
@pytest.mark.parametrize("has_latent", [True, False])
def test_t128_latent_moe_train_parity(dev, mode, shared_gate, has_latent):
    torch.manual_seed(201)
    lat = 16 if has_latent else 32
    ref, mod = _pair(lambda: LatentMoE(d_model=32, latent_dim=lat, num_experts=12, top_k=3, expert_ffn=16,
                                       shared_ffn=16, shared_gate=shared_gate, latent_norm=has_latent,
                                       latent_scale=2.0 if has_latent else 1.0, aux_coef=1e-2), dev)
    if shared_gate:
        with torch.no_grad():
            for m in (ref, mod):
                m.shared_gate.weight.copy_(_randn((1, 32), seed=203, dev=dev) * 0.2)
                m.shared_gate.bias.fill_(0.3)
    assert psm.patch_parallel_shared_moe(mod, mode=mode) == 1
    xr = _randn((2, 6, 32), seed=204, dev=dev).requires_grad_()
    xm = xr.detach().clone().requires_grad_()
    yr, ym = ref(xr), mod(xm)
    torch.testing.assert_close(ym, yr, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(mod.aux_loss, ref.aux_loss, rtol=1e-4, atol=1e-6)
    gw = _randn((2, 6, 32), seed=205, dev=dev)
    ((yr * gw).sum() + ref.aux_loss).backward()
    ((ym * gw).sum() + mod.aux_loss).backward()
    torch.testing.assert_close(xm.grad, xr.grad, rtol=1e-4, atol=1e-5)
    _assert_grads_equal(ref, mod)


def test_1219_t128_stock_semantics_fp64_gate_telemetry_router_input_and_inference_mode():
    # P2 #7: FP64 shared-gate precision matches stock exactly (stock gate code runs unmodified)
    ref, mod = _pair(lambda: LatentMoE(d_model=2, latent_dim=2, num_experts=2, top_k=1, expert_ffn=2,
                                       shared_ffn=2, shared_gate=True).double())
    with torch.no_grad():
        for m in (ref, mod):
            m.shared_gate.weight.copy_(torch.tensor([[2.0 ** 30, -2.0 ** 30]], dtype=torch.float64))
    psm.patch_parallel_shared_moe(mod, mode="both")
    xg = torch.tensor([[1 + 2 ** -30, 1.0]], dtype=torch.float64)
    assert torch.equal(mod(xg), ref(xg))
    # P2 #11: empty-input telemetry identical to stock (NaN convention)
    ref2, mod2 = _pair(lambda: LatentMoE(d_model=16, latent_dim=8, num_experts=4, top_k=2, expert_ffn=8,
                                         shared_ffn=8))
    psm.patch_parallel_shared_moe(mod2, mode="both")
    LatentMoE.collect_stats = True
    try:
        ref2(torch.empty(0, 16))
        mod2(torch.empty(0, 16))
        assert torch.equal(torch.isnan(ref2.last_latent_rms), torch.isnan(mod2.last_latent_rms))
    finally:
        LatentMoE.collect_stats = False
    # router_input="x" diagnostic and frozen-gain norm handled by stock code
    ref3, mod3 = _pair(lambda: GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8,
                                          shared_ffn=8, router_input="x", norm_affine=False))
    psm.patch_parallel_shared_moe(mod3, mode="both")
    x = _randn((2, 5, 16), seed=300)
    torch.testing.assert_close(mod3(x), ref3(x), rtol=1e-5, atol=1e-6)
    # P1 #4: patched hgemm inside torch.inference_mode works and matches stock
    with torch.inference_mode():
        ref4, mod4 = _pair(lambda: GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8,
                                              shared_ffn=8))
        ref4.eval()
        mod4.eval()
        psm.patch_parallel_shared_moe(mod4, mode="hgemm")
        torch.testing.assert_close(mod4(x), ref4(x), rtol=1e-5, atol=1e-6)
    # shared_ffn=0 + sigmoid scoring
    ref5, mod5 = _pair(lambda: GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8,
                                          shared_ffn=0, score="sigmoid"))
    psm.patch_parallel_shared_moe(mod5, mode="both")
    torch.testing.assert_close(mod5(x), ref5(x), rtol=1e-5, atol=1e-6)


def test_pack_unpack_param_count_flags_dtype_optimizer_guards():
    x = _randn((2, 5, 16), seed=300)
    m2, m2_ref = _pair(lambda: GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8,
                                          shared_ffn=8))
    n0 = sum(p.numel() for p in m2.parameters())
    with pytest.raises(RuntimeError, match="patch_parallel_shared_moe"):
        psm.pack_moe_input_projections(m2)
    psm.patch_parallel_shared_moe(m2, mode="seq")
    assert psm.pack_moe_input_projections(m2) == 1
    assert sum(p.numel() for p in m2.parameters()) == n0
    assert m2.proj is None and m2.shared.fc1 is None
    opt = torch.optim.SGD(m2.parameters(), lr=0.1)
    y = m2(x)
    torch.testing.assert_close(y, m2_ref(x), rtol=1e-4, atol=1e-5)
    y.square().sum().backward()
    assert m2.packed_input_proj.weight.grad is not None
    opt.step()
    # P2 #10: unpack refuses while a live optimizer still references packed params
    with pytest.raises(RuntimeError, match="optimizer"):
        psm.unpatch_parallel_shared_moe(m2, optimizer=opt)
    assert hasattr(m2, "packed_input_proj")
    psm.unpatch_parallel_shared_moe(m2)
    assert m2.proj is not None and m2.shared.fc1 is not None and sum(p.numel() for p in m2.parameters()) == n0
    assert float((m2.proj.weight.detach() - m2_ref.proj.weight.detach()).abs().max()) > 0.0
    # P1 #7/#8: frozen / mixed-trainability / mixed-dtype pairs
    mf = GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, shared_ffn=8)
    mf.proj.weight.requires_grad_(False)
    mf.shared.fc1.weight.requires_grad_(False)
    psm.patch_parallel_shared_moe(mf)
    assert psm.pack_moe_input_projections(mf) == 1 and mf.packed_input_proj.weight.requires_grad is False
    psm.unpatch_parallel_shared_moe(mf)
    assert mf.proj.weight.requires_grad is False and mf.shared.fc1.weight.requires_grad is False
    mm = GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, shared_ffn=8)
    mm.proj.weight.requires_grad_(False)
    psm.patch_parallel_shared_moe(mm)
    assert psm.pack_moe_input_projections(mm) == 0
    md = GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, shared_ffn=8)
    md.shared.fc1.double()
    psm.patch_parallel_shared_moe(md)
    assert psm.pack_moe_input_projections(md) == 0
    # pack with a pre-built optimizer referencing the linears is rejected
    mo = GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, shared_ffn=8)
    psm.patch_parallel_shared_moe(mo)
    with pytest.raises(RuntimeError, match="optimizer"):
        psm.pack_moe_input_projections(mo, optimizer=torch.optim.SGD(mo.parameters(), lr=0.1))


# ----------------------------------------------------------------------------- Stage-2 Video parity


def _video_builders():
    VL, VG = _video_classes()
    return {
        # V2b aligned settings (latent_norm, frozen gain, scale 2.0, bias_rate 2.5e-5) as registered
        "V2b": lambda: VL(d_model=32, latent_dim=16, num_experts=8, top_k=2, expert_ffn=16, shared_ffn=16,
                          latent_norm=True, latent_norm_affine=False, latent_scale=2.0, bias_rate=2.5e-5),
        "V3": lambda: VG(d_model=32, groups=4, experts_per_group=8, top_k=2, expert_ffn=16, shared_ffn=16),
        "A1": lambda: VG(d_model=32, groups=4, experts_per_group=8, top_k=2, expert_ffn=16, shared_ffn=16,
                         frame_subset_m=4),
        "A2": lambda: VG(d_model=32, groups=4, experts_per_group=8, top_k=2, expert_ffn=16, shared_ffn=16,
                         num_zero_experts=2),
    }


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("mode", psm.VALID_MODES)
@pytest.mark.parametrize("arm", ["V2b", "V3", "A1", "A2"])
def test_stage2_video_moe_parity(dev, mode, arm):
    torch.manual_seed(401)
    ref, mod = _pair(_video_builders()[arm], dev)
    assert psm.patch_parallel_shared_moe(mod, mode=mode) == 1
    kw = {} if arm == "V2b" else {"num_frames": 2, "num_prefix": 2}
    xa = _randn((2, 10, 32), seed=405, dev=dev).requires_grad_()
    xb = xa.detach().clone().requires_grad_()
    ya, yb = ref(xa, **kw), mod(xb, **kw)
    torch.testing.assert_close(yb, ya, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(mod.aux_loss, ref.aux_loss, rtol=1e-4, atol=1e-6)
    assert torch.equal(mod.last_counts, ref.last_counts)
    (ya.square().sum() + ref.aux_loss).backward()
    (yb.square().sum() + mod.aux_loss).backward()
    torch.testing.assert_close(xb.grad, xa.grad, rtol=1e-4, atol=1e-5)
    _assert_grads_equal(ref, mod)
    for a in ("_pending_counts", "_pending_frame_counts", "_pending_eligible_counts"):
        ra, ma = getattr(ref, a, None), getattr(mod, a, None)
        assert (ra is None) == (ma is None), a
        if ra is not None:
            assert torch.equal(ra, ma), a


@pytest.mark.parametrize("arm", ["V2b", "V3"])
@pytest.mark.parametrize("mode", ["seq", "both"])
def test_1219_checkpoint_recompute_never_reverses_bias_updates(arm, mode):
    # P1 #1: non-reentrant checkpoint + ordinary microbatch must accumulate pending counts exactly like stock
    from torch.utils.checkpoint import checkpoint
    torch.manual_seed(0)
    ref, mod = _pair(_video_builders()[arm])
    for m in (ref, mod):
        m.aux_coef = 0.0
    psm.patch_parallel_shared_moe(mod, mode=mode)
    kw = {} if arm == "V2b" else {"num_frames": 1, "num_prefix": 0}
    x1 = _randn((1, 4, 32), seed=1).requires_grad_()
    x2 = _randn((1, 6, 32), seed=2).requires_grad_()
    for m in (ref, mod):
        a = x1.detach().clone().requires_grad_()
        b = x2.detach().clone().requires_grad_()
        (checkpoint(lambda t, _m=m: _m(t, **kw), a, use_reentrant=False).sum() + _m_call(m, b, kw).sum()).backward()
    assert torch.equal(mod._pending_counts, ref._pending_counts)
    # A failing shared forward leaves no partially committed pending counts (stock order), in every mode
    _, bad = _pair(_video_builders()[arm])
    psm.patch_parallel_shared_moe(bad, mode=mode)

    class Boom(nn.Module):
        def forward(self, t):
            raise RuntimeError("shared boom")

    bad.shared.fc2 = Boom()
    with pytest.raises(RuntimeError, match="shared boom"):
        bad(x1, **kw)
    assert getattr(bad, "_pending_counts", None) is None


def _m_call(m, t, kw):
    return m(t, **kw)


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("arm", ["latent_a4_n128", "gmoe_g4_n128", "gmoe_g4_fs_n128"])
@pytest.mark.parametrize("mode", psm.VALID_MODES)
def test_video_ffn_stack_parity_and_eager_delegation(dev, arm, mode):
    import bench_infer_parity as bip
    torch.manual_seed(501)
    stack = bip.VideoFFNStack(arm, layers=2, scale=0.0625).to(dev).eval()
    x = _randn((12, stack.d), seed=502, dev=dev)
    if dev == "cuda":
        stack, x = stack.bfloat16(), x.bfloat16()
    paths = ["fused", "fused_compact"] if arm.startswith("gmoe_g4_fs") else ["fused"]
    with torch.no_grad():
        for path in paths:
            y_ref = stack(x, path)
            assert psm.patch_parallel_shared_moe(stack, mode=mode) == 1
            y_mod = stack(x, path)
            assert psm.unpatch_parallel_shared_moe(stack) == 1
            rel = float((y_mod.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-12))
            assert rel < (5e-3 if dev == "cuda" else 1e-5), (arm, mode, path, rel)
        # #1219 P2 #9: patched path="eager" delegates to the original forward exactly
        blk = stack.blocks[1]
        blk.last_active_experts = None
        y_e = stack(x, "eager")
        psm.patch_parallel_shared_moe(stack, mode=mode)
        blk.last_active_experts = None
        y_pe = stack(x, "eager")
        assert torch.equal(y_e, y_pe)
        if arm.startswith("gmoe_g4_fs"):
            assert blk.last_active_experts is None
        psm.unpatch_parallel_shared_moe(stack)


# ----------------------------------------------------------------------------- side-stream helper (CPU semantics)


def test_1235_child_hooks_fire_thread_safety_attr_delegation_and_deepcopy():
    import copy
    import threading
    # P1 #1b: hooks on proj / shared / shared.fc1 still fire in hgemm/both (fused GEMM auto-disabled)
    for mode in ("hgemm", "both"):
        ref, mod = _pair(lambda: GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8,
                                            shared_ffn=8))
        fired = []
        for name, sub in (("proj", mod.proj), ("shared", mod.shared), ("fc1", mod.shared.fc1)):
            sub.register_forward_hook(lambda *_a, _n=name: fired.append(_n))
        psm.patch_parallel_shared_moe(mod, mode=mode)
        x = _randn((2, 5, 16), seed=800)
        torch.testing.assert_close(mod(x), ref(x), rtol=1e-5, atol=1e-6)
        assert sorted(fired) == ["fc1", "proj", "shared"], (mode, fired)
    # P1 #1a: concurrent callers on one packed+patched module never clobber each other's stubs
    ref, mod = _pair(lambda: GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8,
                                        shared_ffn=8))
    ref.eval()
    mod.eval()
    psm.patch_parallel_shared_moe(mod, mode="both")
    psm.pack_moe_input_projections(mod)
    xs = [_randn((2, 5, 16), seed=810 + i) for i in range(4)]
    with torch.no_grad():
        want = [ref(x) for x in xs]
    errs: list[BaseException] = []

    def worker(i):
        try:
            with torch.no_grad():
                for _ in range(25):
                    torch.testing.assert_close(mod(xs[i]), want[i], rtol=1e-5, atol=1e-6)
        except BaseException as ex:  # noqa: BLE001
            errs.append(ex)

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    assert not errs, errs[:1]
    assert "shared" not in mod.__dict__ and "proj" not in mod.__dict__
    # stubs forward attribute access to the real submodule
    stub = psm._OneShotStub(torch.zeros(1, 1), lambda: None, lambda t: t, nn.Linear(3, 4))
    assert stub.out_features == 4
    # deepcopy (e.g. EMA copies) of a patched module still works (no lock objects stored on the module)
    m3 = GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, shared_ffn=8)
    psm.patch_parallel_shared_moe(m3, mode="both")
    with torch.no_grad():
        m3(xs[0])
        m4 = copy.deepcopy(m3)
        torch.testing.assert_close(m4(xs[0]), m3(xs[0]))


def test_1239_reentrant_saved_hooks_tied_parametrized_stream_hooks_and_exact_split():
    from torch.nn.utils import parametrize
    # P1 #1: single-thread re-entrant call (from an expert pre-hook) keeps the outer call's stubs
    ref, mod = _pair(lambda: GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8,
                                        shared_ffn=8))
    psm.patch_parallel_shared_moe(mod, mode="both")
    psm.pack_moe_input_projections(mod)
    x, x_in = _randn((2, 5, 16), seed=950), _randn((1, 3, 16), seed=951)
    state = {"busy": False}

    def reenter(_m, _inp):
        if not state["busy"]:
            state["busy"] = True
            mod(x_in)
            state["busy"] = False

    for m in (ref, mod):
        state["busy"] = False
        m.experts.register_forward_pre_hook(lambda mm, inp, _m=m: reenter(_m, inp) if _m is mod else None)
    torch.testing.assert_close(mod(x), ref(x), rtol=1e-4, atol=1e-5)
    assert "shared" not in mod.__dict__ and "proj" not in mod.__dict__
    # P1 #2: under saved_tensors_hooks the fused path delegates to native linears (correct dx)
    xa = torch.ones(1, 1, requires_grad=True)
    wa, wb = torch.ones(1, 1, requires_grad=True), torch.ones(1, 1, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach().clone(), lambda t: t):
        ya, _ = psm.horizontal_linear(xa, wa, wb)
    wa.data.fill_(9.0)
    ya.sum().backward()
    assert float(xa.grad) == 1.0
    # P1 #3: tied and parametrized linears are never packed (no untie, no lost parametrization state)
    mt = GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, shared_ffn=16)
    mt.shared.fc1.weight = mt.proj.weight
    psm.patch_parallel_shared_moe(mt)
    n0 = len(list(mt.parameters()))
    assert psm.pack_moe_input_projections(mt) == 0 and len(list(mt.parameters())) == n0

    class Scale(nn.Module):
        def forward(self, w):
            return w * 2.0

    mp_ref, mp = _pair(lambda: GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8,
                                          shared_ffn=8))
    for m in (mp_ref, mp):
        parametrize.register_parametrization(m.proj, "weight", Scale())
    psm.patch_parallel_shared_moe(mp, mode="both")
    assert psm.pack_moe_input_projections(mp) == 0
    torch.testing.assert_close(mp(x), mp_ref(x), rtol=1e-5, atol=1e-6)
    # P1 #4: a hook on `shared` that reads routing telemetry observes stock ordering in stream/both
    for mode in ("stream", "both"):
        r2, m2 = _pair(lambda: GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8,
                                          shared_ffn=8))
        obs = {id(r2): [], id(m2): []}
        for m in (r2, m2):
            m.shared.register_forward_hook(
                lambda mm, i, o, _m=m: obs[id(_m)].append(None if _m.last_counts is None else _m.last_counts.clone()))
        psm.patch_parallel_shared_moe(m2, mode=mode)
        for xi in (x, x_in):
            torch.testing.assert_close(m2(xi), r2(xi), rtol=1e-5, atol=1e-6)
        for a, b in zip(obs[id(r2)], obs[id(m2)]):
            assert (a is None and b is None) or torch.equal(a, b)
    # P2: refresh requires the exact (c1, c2) split, not just c1 + c2
    cache = psm.HorizontalWeightCache()
    w1, w2 = _randn((2, 16), seed=960), _randn((2, 16), seed=961)
    with torch.no_grad():
        psm.horizontal_linear(_randn((3, 16), seed=962), w1, w2, cache=cache)
        w1.resize_(1, 16)
        w2.resize_(3, 16)
    assert cache.refresh_inplace() == 0 and cache.stats()["entries"] == 0


def test_1238_inference_weights_pack_two_pass_unpack_mode_unpatched_ffn_and_bench_bias_grads():
    import importlib.util
    # P1 #4: inference-tensor w2 + trainable w1 delegates to native linears (no version-counter crash)
    w1 = _randn((3, 6), seed=900).requires_grad_()
    with torch.inference_mode():
        wi2 = _randn((5, 6), seed=901)
    x = _randn((4, 6), seed=902)
    y1, y2 = psm.horizontal_linear(x, w1, wi2)
    torch.testing.assert_close(y2, F.linear(x, wi2))
    y1.sum().backward()
    assert w1.grad is not None
    # P1 #3: saved-tensor hooks (non-reentrant checkpoint) are detected -> no side-stream fork there
    from torch.utils.checkpoint import checkpoint
    seen = []
    checkpoint(lambda t: seen.append(psm._saved_tensor_hooks_active()) or t * 2,
               torch.ones(2, requires_grad=True), use_reentrant=False)
    assert seen == [True] and psm._saved_tensor_hooks_active() is False
    # P2 #4: CPU device filter
    psm.join_side_streams(torch.device("cpu"))
    # P2 #1: pack is all-or-nothing when a later layer is referenced by the optimizer
    two = nn.Sequential(*[GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8,
                                     shared_ffn=8) for _ in range(2)])
    psm.patch_parallel_shared_moe(two)
    with pytest.raises(RuntimeError, match="optimizer"):
        psm.pack_moe_input_projections(two, optimizer=torch.optim.SGD(two[1].parameters(), lr=0.1))
    assert all(isinstance(m.proj, nn.Linear) for m in two)
    # P2 #2: unpack restores the CURRENT train/eval mode
    m = two[0]
    m.train()
    psm.pack_moe_input_projections(m)
    m.eval()
    psm.unpack_moe_input_projections(m)
    assert m.proj.training is False and m.shared.fc1.training is False
    # P2 #3: public VideoFFN helper works on an UNPATCHED block (eager / seq delegate to class forward)
    import bench_infer_parity as bip
    stack = bip.VideoFFNStack("gmoe_g4_n128", layers=2, scale=0.0625).eval()
    blk = stack.blocks[1]
    xf = _randn((6, stack.d), seed=903)
    with torch.no_grad():
        torch.testing.assert_close(psm.parallel_video_ffn_forward(blk, xf, path="eager"), blk(xf, "eager"))
        torch.testing.assert_close(psm.parallel_video_ffn_forward(blk, xf, mode="seq"), blk(xf, "fused"))
    # #1235 P2 #1: bench _named_grads maps packed biases back to stock names
    spec = importlib.util.spec_from_file_location("bench_psm", BENCH_SRC)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    mb = GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, shared_ffn=8)
    mb.proj = nn.Linear(16, 16, bias=True)
    mb.shared.fc1 = nn.Linear(16, 16, bias=True)
    psm.patch_parallel_shared_moe(mb)
    psm.pack_moe_input_projections(mb)
    mb(_randn((2, 3, 16), seed=904)).square().sum().backward()
    keys = set(bench._named_grads(mb))
    assert {"proj.weight", "proj.bias", "shared.fc1.weight", "shared.fc1.bias"} <= keys


def test_run_parallel_branches_cpu_sequential_and_exception():
    yr, ys = psm.run_parallel_branches(lambda: torch.ones(2), lambda t: t * 3, (torch.ones(2),))
    assert torch.equal(yr, torch.ones(2)) and torch.equal(ys, torch.full((2,), 3.0))
    with pytest.raises(RuntimeError, match="boom"):
        psm.run_parallel_branches(lambda: (_ for _ in ()).throw(RuntimeError("boom")), lambda t: t, (torch.ones(1),))
    psm.join_side_streams()  # no-op without CUDA side streams


# ----------------------------------------------------------------------------- GPU-only concurrency / graphs / safety


@gpu
def test_cuda_side_stream_execution_grads_and_exceptions():
    dev = torch.device("cuda")
    side = psm.get_side_stream(dev)
    seen = {}
    a = _randn((16, 32), seed=601, dev="cuda").requires_grad_()
    h = _randn((16, 32), seed=602, dev="cuda").requires_grad_()
    f = _randn((16, 32), seed=603, dev="cuda")

    def routed():
        seen["routed"] = torch.cuda.current_stream()
        return a * 2.0

    def shared(hi, fi):
        seen["shared"] = torch.cuda.current_stream()
        return hi * 3.0 + fi

    yr, ys = psm.run_parallel_branches(routed, shared, (h, f))
    assert seen["shared"] == side and seen["routed"] != side
    (yr + ys).sum().backward()
    torch.testing.assert_close(a.grad, torch.full_like(a, 2.0))
    torch.testing.assert_close(h.grad, torch.full_like(h, 3.0))
    assert f.grad is None
    x = _randn((64, 64), seed=610, dev="cuda")
    w = _randn((64, 64), seed=611, dev="cuda")
    with pytest.raises(RuntimeError, match="routed boom"):
        psm.run_parallel_branches(lambda: (_ for _ in ()).throw(RuntimeError("routed boom")),
                                  lambda z: F.linear(z, w), (x,), side_params=(w,))
    with pytest.raises(RuntimeError, match="shared boom"):
        psm.run_parallel_branches(lambda: F.linear(x, w),
                                  lambda z: (_ for _ in ()).throw(RuntimeError("shared boom")), (x,))
    # Frozen input + trainable side weights: autograd leaf-stream sync gives exact grads, no manual sync
    xf = _randn((16, 32), seed=612, dev="cuda")
    wr = _randn((32, 32), seed=613, dev="cuda").requires_grad_()
    ws = _randn((32, 32), seed=614, dev="cuda").requires_grad_()
    yr, ys = psm.run_parallel_branches(lambda: F.linear(xf, wr), lambda z: F.linear(z, ws), (xf,), side_params=(ws,))
    (yr + ys).sum().backward()
    wr2, ws2 = wr.detach().clone().requires_grad_(), ws.detach().clone().requires_grad_()
    (F.linear(xf, wr2) + F.linear(xf, ws2)).sum().backward()
    torch.testing.assert_close(wr.grad, wr2.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(ws.grad, ws2.grad, rtol=1e-4, atol=1e-5)
    psm.join_side_streams(dev)
    torch.cuda.synchronize()


@gpu
@pytest.mark.parametrize("mode", ["stream", "hgemm", "both"])
def test_cuda_graph_capture_replay_t128_decode(mode):
    from moe_bench.model import GPT, ModelConfig
    psm.HORIZONTAL_WEIGHT_CACHE.clear()
    cfg = ModelConfig(vocab_size=256, d_model=128, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=32, seq_len=64,
                      first_moe_layer=0, moe="gmoe", groups=4, num_experts=16, top_k=4, expert_ffn=32,
                      shared_ffn=64)
    torch.manual_seed(701)
    model = GPT(cfg).cuda().bfloat16().eval()
    prefix = torch.randint(0, 256, (4, 16), device="cuda")
    tok1 = torch.randint(0, 256, (4, 1), device="cuda")
    tok2 = torch.randint(0, 256, (4, 1), device="cuda")
    with torch.no_grad():
        c_ref = model.make_cache(4, 17, "cuda")
        model(prefix, caches=c_ref, pos=0)
        ref1 = model(tok1, caches=c_ref, pos=16).float().clone()
        ref2 = model(tok2, caches=c_ref, pos=16).float().clone()
    psm.patch_parallel_shared_moe(model, mode=mode)
    caches = model.make_cache(4, 17, "cuda")
    tok = tok1.clone()
    with torch.no_grad():
        model(prefix, caches=caches, pos=0)
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(2):
                model(tok, caches=caches, pos=16)  # warms the weight cache outside capture
        torch.cuda.current_stream().wait_stream(st)
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph):
            out = model(tok, caches=caches, pos=16)
        gph.replay()
        torch.cuda.synchronize()
        got1 = out.float().clone()
        tok.copy_(tok2)
        gph.replay()
        torch.cuda.synchronize()
        got2 = out.float().clone()
    torch.testing.assert_close(got1, ref1, rtol=2e-2, atol=5e-2)
    torch.testing.assert_close(got2, ref2, rtol=2e-2, atol=5e-2)
    if mode != "stream":
        # #1219 P1 #2 / #1235 P1 #2: captured cache hits are retained by THIS graph; eviction/invalidate
        # can never free graph memory, and destroying the graph releases them (no global pin leak).
        assert psm.HORIZONTAL_WEIGHT_CACHE.stats()["pins"] > 0
        psm.HORIZONTAL_WEIGHT_CACHE.invalidate()
        gc.collect()
        torch.cuda.empty_cache()
        tok.copy_(tok1)
        gph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out.float(), ref1, rtol=2e-2, atol=5e-2)
    del gph
    gc.collect()
    assert psm.HORIZONTAL_WEIGHT_CACHE.stats()["pins"] == 0


@gpu
def test_cuda_cache_capture_pin_refresh_and_reject():
    cache = psm.HorizontalWeightCache()
    x = _randn((8, 32), seed=720, dev="cuda", dtype=torch.bfloat16)
    w1 = _randn((16, 32), seed=721, dev="cuda", dtype=torch.bfloat16)
    w2 = _randn((32, 32), seed=722, dev="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        psm.horizontal_linear(x, w1, w2, cache=cache)  # warm (insert) outside capture
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph):
            y1, _ = psm.horizontal_linear(x, w1, w2, cache=cache)
            with pytest.raises(RuntimeError):
                cache.refresh_inplace()
    # (the failed refresh invalidated nothing: graph capture still completes cleanly above)
    assert cache.stats()["pins"] == 1
    gph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y1, F.linear(x, w1), rtol=1e-2, atol=1e-2)
    with torch.no_grad():
        w1.add_(1.0)
    psm.horizontal_linear(x, w1, w2, cache=cache)  # version miss -> new entry; graph keeps the old buffer alive
    cache.refresh_inplace()  # refreshes BOTH the new entry and the graph-retained buffer
    gph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y1, F.linear(x, w1), rtol=1e-2, atol=1e-2)
    # #1235 P1 #2: a second graph on the same cache entry; destroying the FIRST must not unpin the SECOND
    with torch.no_grad():
        psm.horizontal_linear(x, w1, w2, cache=cache)
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2):
            y2, _ = psm.horizontal_linear(x, w1, w2, cache=cache)
    del gph
    gc.collect()
    cache.invalidate()
    cache.release_pins()
    gc.collect()
    torch.cuda.empty_cache()
    g2.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y2, F.linear(x, w1), rtol=1e-2, atol=1e-2)
    del g2
    gc.collect()
    assert cache.stats()["pins"] == 0
    # failed capture: retained objects die with the failed graph (no leaked pins)
    with torch.no_grad():
        psm.horizontal_linear(x, w1, w2, cache=cache)
        g3 = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="capture boom"):
            with torch.cuda.graph(g3):
                psm.horizontal_linear(x, w1, w2, cache=cache)
                raise RuntimeError("capture boom")
    del g3
    gc.collect()
    cache.invalidate()  # drop the live entry's own strong ref; only a leaked graph retention could keep w_cat alive
    gc.collect()
    assert cache.stats()["pins"] == 0


@gpu
@pytest.mark.parametrize("mode", ["stream", "hgemm", "both"])
def test_cuda_autocast_bf16_training_parity(mode):
    torch.manual_seed(730)
    ref, mod = _pair(lambda: GroupedMoE(d_model=128, groups=4, experts_per_group=16, top_k=4, expert_ffn=32,
                                        shared_ffn=64, aux_coef_base=1e-2), "cuda")
    psm.patch_parallel_shared_moe(mod, mode=mode)
    xr = _randn((2, 32, 128), seed=731, dev="cuda").requires_grad_()
    xm = xr.detach().clone().requires_grad_()
    gw = _randn((2, 32, 128), seed=732, dev="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        yr, ym = ref(xr), mod(xm)
        lr = (yr.float() * gw).sum() + ref.aux_loss
        lm = (ym.float() * gw).sum() + mod.aux_loss
    lr.backward()
    lm.backward()
    torch.cuda.synchronize()
    rel = lambda a, b: float((a.detach().float() - b.detach().float()).norm() / b.detach().float().norm().clamp_min(1e-6))  # noqa: E731
    assert rel(ym, yr) < 5e-3 and rel(xm.grad, xr.grad) < 1e-2
    for (n1, p1), (_, p2) in zip(ref.named_parameters(), mod.named_parameters()):
        assert rel(p2.grad, p1.grad) < 2e-2, (mode, n1)


def test_bench_parallel_shared_dry_run():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, BENCH_SRC, "--dry-run"], capture_output=True, text=True, env=env, timeout=240)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "DRY-RUN OK" in r.stdout
