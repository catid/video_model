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

from moe_bench.kernels import parallel_shared_moe as psm  # noqa: E402
from moe_bench.layers.moe_layers import GroupedMoE, LatentMoE  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
DEVS = ["cpu"] + (["cuda"] if HAS_CUDA else [])
SRC = os.path.join(ROOT, "moe_bench", "kernels", "parallel_shared_moe.py")
BENCH_SRC = os.path.join(ROOT, "bench", "bench_parallel_shared_moe.py")


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def _randn(shape, seed=0, dtype=torch.float32, dev="cpu"):
    return torch.randn(shape, generator=_gen(seed), dtype=torch.float64).to(device=dev, dtype=dtype)


# ----------------------------------------------------------------------------- static hygiene


def test_static_hygiene():
    for path in (SRC, BENCH_SRC):
        src = open(path).read()
        for tok in (".item(", "bincount", ".amax(", "QuACK", "/home/catid/second", "torch.save(", "RMSNorm2D"):
            assert tok not in src, (path, tok)


# ----------------------------------------------------------------------------- horizontal_linear & cache


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("with_bias", [False, True])
def test_horizontal_linear_parity_and_grads(dev, with_bias):
    x = _randn((19, 32), seed=1, dev=dev).requires_grad_()
    w1 = _randn((16, 32), seed=2, dev=dev).requires_grad_()
    w2 = _randn((48, 32), seed=3, dev=dev).requires_grad_()
    b1 = _randn((16,), seed=4, dev=dev).requires_grad_() if with_bias else None
    b2 = _randn((48,), seed=5, dev=dev).requires_grad_() if with_bias else None

    y1, y2 = psm.horizontal_linear(x, w1, w2, b1, b2)
    g1 = _randn((19, 16), seed=6, dev=dev)
    g2 = _randn((19, 48), seed=7, dev=dev)
    ((y1 * g1).sum() + (y2 * g2).sum()).backward()

    xr = x.detach().clone().requires_grad_()
    w1r = w1.detach().clone().requires_grad_()
    w2r = w2.detach().clone().requires_grad_()
    b1r = None if b1 is None else b1.detach().clone().requires_grad_()
    b2r = None if b2 is None else b2.detach().clone().requires_grad_()
    r1 = F.linear(xr, w1r, b1r)
    r2 = F.linear(xr, w2r, b2r)
    ((r1 * g1).sum() + (r2 * g2).sum()).backward()

    torch.testing.assert_close(y1, r1, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(y2, r2, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x.grad, xr.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w1.grad, w1r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w2.grad, w2r.grad, rtol=1e-5, atol=1e-5)
    assert w1.grad.is_contiguous() and w2.grad.is_contiguous()
    if with_bias:
        torch.testing.assert_close(b1.grad, b1r.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(b2.grad, b2r.grad, rtol=1e-5, atol=1e-5)


def test_horizontal_linear_fp64_gradcheck_and_partial_grads():
    x = _randn((5, 6), seed=10, dtype=torch.float64).requires_grad_()
    w1 = _randn((4, 6), seed=11, dtype=torch.float64).requires_grad_()
    w2 = _randn((7, 6), seed=12, dtype=torch.float64).requires_grad_()
    b1 = _randn((4,), seed=13, dtype=torch.float64).requires_grad_()
    b2 = _randn((7,), seed=14, dtype=torch.float64).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda a, b, c, d, e: psm.horizontal_linear(a, b, c, d, e),
        (x, w1, w2, b1, b2),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )
    # Partial grad: only y2 differentiated -> w1 gets None, w2 gets exact grad
    y1, y2 = psm.horizontal_linear(x, w1, w2, b1, b2)
    gx, gw1, gw2, gb1, gb2 = torch.autograd.grad(y2.sum(), (x, w1, w2, b1, b2), allow_unused=True)
    assert gw1 is None and gb1 is None
    assert gx is not None and gw2 is not None and gb2 is not None
    # Partial grad: only y1 differentiated
    y1b, y2b = psm.horizontal_linear(x, w1, w2, b1, b2)
    gx2, gw1_2, gw2_2 = torch.autograd.grad(y1b.sum(), (x, w1, w2), allow_unused=True)
    assert gw2_2 is None and gx2 is not None and gw1_2 is not None


@pytest.mark.parametrize("dev", DEVS)
def test_horizontal_linear_empty_and_validation(dev):
    x0 = torch.empty((0, 16), device=dev, requires_grad=True)
    w1 = _randn((8, 16), seed=21, dev=dev).requires_grad_()
    w2 = _randn((12, 16), seed=22, dev=dev).requires_grad_()
    y1, y2 = psm.horizontal_linear(x0, w1, w2)
    assert y1.shape == (0, 8) and y2.shape == (0, 12)
    (y1.sum() + y2.sum()).backward()
    assert x0.grad.shape == (0, 16)
    assert torch.equal(w1.grad, torch.zeros_like(w1))
    assert torch.equal(w2.grad, torch.zeros_like(w2))

    with torch.no_grad():
        ye1, ye2 = psm.horizontal_linear(torch.empty((0, 16), device=dev), w1, w2)
        assert ye1.shape == (0, 8) and ye2.shape == (0, 12)

    with pytest.raises(ValueError):
        psm.horizontal_linear(torch.empty((2, 3, 16), device=dev), w1, w2)
    with pytest.raises(ValueError):
        psm.horizontal_linear(torch.empty((2, 16), device=dev), torch.empty((8, 15), device=dev), w2)


def test_horizontal_weight_cache_version_weakref_and_invalidate():
    cache = psm.HorizontalWeightCache(max_entries=4)
    x = _randn((4, 16), seed=30)
    w1 = _randn((8, 16), seed=31)
    w2 = _randn((12, 16), seed=32)

    with torch.no_grad():
        y1a, y2a = psm.horizontal_linear(x, w1, w2, cache=cache)
        assert cache.misses == 1 and cache.hits == 0
        y1b, y2b = psm.horizontal_linear(x, w1, w2, cache=cache)
        assert cache.misses == 1 and cache.hits == 1
        torch.testing.assert_close(y1a, y1b)
        torch.testing.assert_close(y2a, y2b)

        # In-place mutation bumps _version -> automatic cache miss & fresh result
        w1.add_(0.5)
        y1c, _ = psm.horizontal_linear(x, w1, w2, cache=cache)
        assert cache.misses == 2
        torch.testing.assert_close(y1c, F.linear(x, w1))

        # refresh_inplace updates cached w_cat in place (preserving data_ptr for CUDAGraphs)
        old_wcat = cache.get(w1, w2, x.dtype)
        old_ptr = old_wcat.data_ptr()
        w1.add_(0.25)
        assert cache.refresh_inplace() == 1
        new_wcat = cache.get(w1, w2, x.dtype)
        assert new_wcat.data_ptr() == old_ptr
        y1d, _ = psm.horizontal_linear(x, w1, w2, cache=cache)
        torch.testing.assert_close(y1d, F.linear(x, w1))

        # Manual invalidation
        cache.invalidate(w2)
        _ = psm.horizontal_linear(x, w1, w2, cache=cache)
        assert cache.misses == 3

        # Weakref guards against freed-weight address reuse
        old_entries = cache.stats()["entries"]
        assert old_entries == 1
        del w1, w2
        gc.collect()
        assert cache.stats()["entries"] == 0

        # Bounded eviction
        ws = [(_randn((4, 16), seed=40 + i), _randn((6, 16), seed=60 + i)) for i in range(6)]
        for a, b in ws:
            psm.horizontal_linear(x, a, b, cache=cache)
        assert cache.stats()["entries"] <= 4

    # FakeTensorMode must bypass cache cleanly without polluting entries
    from torch._subclasses.fake_tensor import FakeTensorMode
    cache.clear()
    with FakeTensorMode(), torch.no_grad():
        fy1, fy2 = psm.horizontal_linear(torch.empty(5, 16), torch.empty(8, 16), torch.empty(12, 16), cache=cache)
        assert fy1.shape == (5, 8) and fy2.shape == (5, 12)
    assert cache.stats()["entries"] == 0


def test_packed_input_proj_roundtrip_and_parity():
    lin1 = nn.Linear(16, 8, bias=True)
    lin2 = nn.Linear(16, 12, bias=False)
    packed = psm.PackedInputProj.from_linears(lin1, lin2)
    x = _randn((7, 16), seed=50)
    y1, y2 = packed(x)
    torch.testing.assert_close(y1, lin1(x))
    torch.testing.assert_close(y2, lin2(x))
    with torch.no_grad():
        packed.weight.mul_(2.0)
        packed.bias1.add_(1.0)
    packed.export_to_linears(lin1, lin2)
    y1b, y2b = packed(x)
    torch.testing.assert_close(y1b, lin1(x))
    torch.testing.assert_close(y2b, lin2(x))


def test_horizontal_linear_torch_compile_fullgraph_cpu():
    x = _randn((9, 16), seed=55).requires_grad_()
    w1 = _randn((8, 16), seed=56).requires_grad_()
    w2 = _randn((12, 16), seed=57).requires_grad_()

    def fn(a, b, c):
        y1, y2 = psm.horizontal_linear(a, b, c)
        return y1.sum() + y2.square().sum()

    cf = torch.compile(fn, fullgraph=True, backend="eager")
    out_c = cf(x, w1, w2)
    out_e = fn(x, w1, w2)
    torch.testing.assert_close(out_c, out_e)
    out_c.backward()


# ----------------------------------------------------------------------------- Stage-1 T128 MoE parity


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("mode", psm.VALID_MODES)
@pytest.mark.parametrize("norm_mode", ["global", "per_group"])
@pytest.mark.parametrize("act", ["swiglu", "relu2"])
def test_t128_grouped_moe_train_and_eval_parity(dev, mode, norm_mode, act):
    torch.manual_seed(101)
    ref = GroupedMoE(
        d_model=32, groups=4, experts_per_group=8, top_k=2, expert_ffn=16,
        shared_ffn=16, norm_mode=norm_mode, act=act, aux_coef_base=1e-2,
    ).to(dev)
    ref.route_bias.copy_(_randn((4, 8), seed=102, dev=dev) * 0.02)

    mod = GroupedMoE(
        d_model=32, groups=4, experts_per_group=8, top_k=2, expert_ffn=16,
        shared_ffn=16, norm_mode=norm_mode, act=act, aux_coef_base=1e-2,
    ).to(dev)
    mod.load_state_dict(ref.state_dict())
    assert psm.patch_parallel_shared_moe(mod, mode=mode, use_fused_router=True) == 1

    # Training fwd + bwd parity (output, aux_loss, counts, ALL parameter & input grads)
    x_ref = _randn((2, 7, 32), seed=103, dev=dev).requires_grad_()
    x_mod = x_ref.detach().clone().requires_grad_()
    y_ref = ref(x_ref)
    y_mod = mod(x_mod)
    torch.testing.assert_close(y_mod, y_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(mod.aux_loss, ref.aux_loss, rtol=1e-4, atol=1e-6)
    assert torch.equal(mod.last_counts, ref.last_counts)

    gw = _randn((2, 7, 32), seed=104, dev=dev)
    ((y_ref * gw).sum() + ref.aux_loss).backward()
    ((y_mod * gw).sum() + mod.aux_loss).backward()
    torch.testing.assert_close(x_mod.grad, x_ref.grad, rtol=1e-4, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), mod.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-4, atol=1e-5, msg=f"grad mismatch on {n1}")

    # Eval parity + idempotent re-patch + unpatch
    ref.eval()
    mod.eval()
    with torch.no_grad():
        xe = _randn((3, 5, 32), seed=105, dev=dev)
        torch.testing.assert_close(mod(xe), ref(xe), rtol=1e-4, atol=1e-5)
    assert psm.patch_parallel_shared_moe(mod, mode="seq") == 1
    assert psm.unpatch_parallel_shared_moe(mod) == 1
    assert not hasattr(mod, "_parallel_shared_orig_forward")
    assert "forward" not in mod.__dict__


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("mode", psm.VALID_MODES)
@pytest.mark.parametrize("shared_gate", [False, True])
@pytest.mark.parametrize("has_latent", [True, False])
def test_t128_latent_moe_train_and_eval_parity(dev, mode, shared_gate, has_latent):
    torch.manual_seed(201)
    lat_dim = 16 if has_latent else 32
    ref = LatentMoE(
        d_model=32, latent_dim=lat_dim, num_experts=12, top_k=3, expert_ffn=16,
        shared_ffn=16, shared_gate=shared_gate, latent_norm=has_latent,
        latent_scale=2.0 if has_latent else 1.0, aux_coef=1e-2,
    ).to(dev)
    ref.route_bias.copy_(_randn((12,), seed=202, dev=dev) * 0.02)
    if shared_gate:
        with torch.no_grad():
            ref.shared_gate.weight.copy_(_randn((1, 32), seed=203, dev=dev) * 0.2)
            ref.shared_gate.bias.fill_(0.3)

    mod = LatentMoE(
        d_model=32, latent_dim=lat_dim, num_experts=12, top_k=3, expert_ffn=16,
        shared_ffn=16, shared_gate=shared_gate, latent_norm=has_latent,
        latent_scale=2.0 if has_latent else 1.0, aux_coef=1e-2,
    ).to(dev)
    mod.load_state_dict(ref.state_dict())
    assert psm.patch_parallel_shared_moe(mod, mode=mode, use_fused_router=True) == 1

    x_ref = _randn((2, 6, 32), seed=204, dev=dev).requires_grad_()
    x_mod = x_ref.detach().clone().requires_grad_()
    y_ref = ref(x_ref)
    y_mod = mod(x_mod)
    torch.testing.assert_close(y_mod, y_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(mod.aux_loss, ref.aux_loss, rtol=1e-4, atol=1e-6)
    assert torch.equal(mod.last_counts, ref.last_counts)

    gw = _randn((2, 6, 32), seed=205, dev=dev)
    ((y_ref * gw).sum() + ref.aux_loss).backward()
    ((y_mod * gw).sum() + mod.aux_loss).backward()
    torch.testing.assert_close(x_mod.grad, x_ref.grad, rtol=1e-4, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), mod.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-4, atol=1e-5, msg=f"grad mismatch on {n1}")


def test_t128_edge_cases_shared_none_sigmoid_and_packed_proj():
    # shared_ffn=0 + sigmoid routing
    ref = GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8,
                     shared_ffn=0, score="sigmoid")
    mod = GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8,
                     shared_ffn=0, score="sigmoid")
    mod.load_state_dict(ref.state_dict())
    psm.patch_parallel_shared_moe(mod, mode="both")
    x = _randn((2, 5, 16), seed=300)
    torch.testing.assert_close(mod(x), ref(x), rtol=1e-5, atol=1e-5)

    # packed_input_proj: exact parameter count (0 duplicates), optimizer updates live weight, clean unpack
    m2 = GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, shared_ffn=8)
    m2_ref = GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, shared_ffn=8)
    m2_ref.load_state_dict(m2.state_dict())
    n_params_before = sum(p.numel() for p in m2.parameters())
    assert psm.pack_moe_input_projections(m2) == 1
    assert sum(p.numel() for p in m2.parameters()) == n_params_before
    assert m2.proj is None and m2.shared.fc1 is None and hasattr(m2, "packed_input_proj")
    psm.patch_parallel_shared_moe(m2, mode="both")
    opt = torch.optim.SGD(m2.parameters(), lr=0.1)
    y2 = m2(x)
    torch.testing.assert_close(y2, m2_ref(x), rtol=1e-4, atol=1e-5)
    y2.square().sum().backward()
    assert m2.packed_input_proj.weight.grad is not None
    opt.step()
    psm.unpatch_parallel_shared_moe(m2)
    assert not hasattr(m2, "packed_input_proj") and m2.proj is not None and m2.shared.fc1 is not None
    assert sum(p.numel() for p in m2.parameters()) == n_params_before
    assert float((m2.proj.weight.detach() - m2_ref.proj.weight.detach()).abs().max()) > 0.0
    assert float((m2.shared.fc1.weight.detach() - m2_ref.shared.fc1.weight.detach()).abs().max()) > 0.0

    # #1194 [P1] #3: FP32 forward + BF16-autocast backward must stay FP32 (no silent BF16 downcast!)
    xf = _randn((9, 16), seed=310).requires_grad_()
    w1f = _randn((8, 16), seed=311).requires_grad_()
    w2f = _randn((12, 16), seed=312).requires_grad_()
    g1f = _randn((9, 8), seed=313)
    g2f = _randn((9, 12), seed=314)
    y1f, y2f = psm.horizontal_linear(xf, w1f, w2f)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        gx_ac, gw1_ac, gw2_ac = torch.autograd.grad((y1f * g1f).sum() + (y2f * g2f).sum(), (xf, w1f, w2f))
    gx_ref = g1f @ w1f + g2f @ w2f
    torch.testing.assert_close(gx_ac, gx_ref, rtol=1e-5, atol=1e-6)

    # #1194 [P2] #3: t==0 partial grad returns None for unused branch (matches t>0)
    x0 = torch.empty((0, 16), requires_grad=True)
    y1_0, y2_0 = psm.horizontal_linear(x0, w1f, w2f)
    gx0, gw1_0, gw2_0 = torch.autograd.grad(y2_0.sum(), (x0, w1f, w2f), allow_unused=True)
    assert gw1_0 is None and gx0 is not None and gw2_0 is not None

    # #1194 [P2] #1: weight=None on inner_norm / latent_norm
    m_nw = GroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, shared_ffn=8)
    m_nw.inner_norm = nn.RMSNorm(16, eps=1e-6, elementwise_affine=False)
    psm.patch_parallel_shared_moe(m_nw, mode="both")
    assert torch.isfinite(m_nw(x)).all()
    ml_nw = LatentMoE(d_model=16, latent_dim=8, num_experts=4, top_k=2, expert_ffn=8, shared_ffn=8, latent_norm=True)
    ml_nw.latent_norm = nn.RMSNorm(8, eps=1e-6, elementwise_affine=False)
    psm.patch_parallel_shared_moe(ml_nw, mode="both")
    assert torch.isfinite(ml_nw(x)).all()

    # #1194 [P2] #2: _import_experts_ref resolves even without ROOT on sys.path
    assert callable(psm._import_experts_ref())


# ----------------------------------------------------------------------------- Stage-2 Video MoE parity


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("mode", psm.VALID_MODES)
def test_stage2_video_moe_v2b_v3_a1_a2_parity(dev, mode):
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE, VideoLatentMoE

    torch.manual_seed(401)
    # 1. V2b VideoLatentMoE
    v2_ref = VideoLatentMoE(d_model=32, latent_dim=16, num_experts=8, top_k=2, expert_ffn=16, shared_ffn=16).to(dev)
    v2_mod = VideoLatentMoE(d_model=32, latent_dim=16, num_experts=8, top_k=2, expert_ffn=16, shared_ffn=16).to(dev)
    v2_mod.load_state_dict(v2_ref.state_dict())
    assert psm.patch_parallel_shared_moe(v2_mod, mode=mode) == 1

    x = _randn((2, 6, 32), seed=402, dev=dev).requires_grad_()
    x2 = x.detach().clone().requires_grad_()
    y_ref = v2_ref(x)
    y_mod = v2_mod(x2)
    torch.testing.assert_close(y_mod, y_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(v2_mod.aux_loss, v2_ref.aux_loss, rtol=1e-4, atol=1e-6)
    (y_ref.square().sum() + v2_ref.aux_loss).backward()
    (y_mod.square().sum() + v2_mod.aux_loss).backward()
    torch.testing.assert_close(x2.grad, x.grad, rtol=1e-4, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(v2_ref.named_parameters(), v2_mod.named_parameters()):
        torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-4, atol=1e-5, msg=f"V2b grad {n1}")

    # 2. V3, A1 (GMoE-FS), A2 (Zero-Experts) VideoGroupedMoE
    for kw in (
        dict(groups=4, experts_per_group=8, top_k=2, expert_ffn=16, shared_ffn=16),
        dict(groups=4, experts_per_group=8, top_k=2, expert_ffn=16, shared_ffn=16, frame_subset_m=4),
        dict(groups=4, experts_per_group=8, top_k=2, expert_ffn=16, shared_ffn=16, num_zero_experts=2),
    ):
        vg_ref = VideoGroupedMoE(d_model=32, **kw).to(dev)
        vg_mod = VideoGroupedMoE(d_model=32, **kw).to(dev)
        vg_mod.load_state_dict(vg_ref.state_dict())
        assert psm.patch_parallel_shared_moe(vg_mod, mode=mode) == 1

        # B=2, R=2 prefix + T=2 frames * N_frame=4 = 10 tokens
        xa = _randn((2, 10, 32), seed=405, dev=dev).requires_grad_()
        xb = xa.detach().clone().requires_grad_()
        ya = vg_ref(xa, num_frames=2, num_prefix=2)
        yb = vg_mod(xb, num_frames=2, num_prefix=2)
        torch.testing.assert_close(yb, ya, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(vg_mod.aux_loss, vg_ref.aux_loss, rtol=1e-4, atol=1e-6)
        assert torch.equal(vg_mod.last_counts, vg_ref.last_counts)
        if vg_ref.last_frame_counts is not None:
            assert torch.equal(vg_mod.last_frame_counts, vg_ref.last_frame_counts)
        (ya.square().sum() + vg_ref.aux_loss).backward()
        (yb.square().sum() + vg_mod.aux_loss).backward()
        torch.testing.assert_close(xb.grad, xa.grad, rtol=1e-4, atol=1e-5)
        for (n1, p1), (n2, p2) in zip(vg_ref.named_parameters(), vg_mod.named_parameters()):
            torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-4, atol=1e-5, msg=f"VG grad {n1}")


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("arm", ["latent_a4_n128", "gmoe_g4_n128", "gmoe_g4_fs_n128"])
@pytest.mark.parametrize("mode", psm.VALID_MODES)
def test_video_ffn_stack_parity(dev, arm, mode):
    import bench_infer_parity as bip

    torch.manual_seed(501)
    stack = bip.VideoFFNStack(arm, layers=2, scale=0.0625).to(dev).eval()
    x = _randn((12, stack.d), seed=502, dev=dev)
    if dev == "cuda":
        stack = stack.bfloat16()
        x = x.bfloat16()
    paths = ["fused", "fused_compact"] if arm.startswith("gmoe_g4_fs") else ["fused"]
    with torch.no_grad():
        for path in paths:
            y_ref = stack(x, path)
            assert psm.patch_parallel_shared_moe(stack, mode=mode) == 1
            y_mod = stack(x, path)
            assert psm.unpatch_parallel_shared_moe(stack) == 1
            rel = float((y_mod.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-12))
            assert rel < (5e-3 if dev == "cuda" else 1e-5), (arm, mode, path, rel)


# ----------------------------------------------------------------------------- GPU-only concurrency, CUDAGraph & safety


@gpu
def test_cuda_side_stream_execution_and_mixed_requires_grad():
    side = psm.get_side_stream(torch.device("cuda"))
    seen_streams = []

    def routed_fn():
        seen_streams.append(("routed", torch.cuda.current_stream()))
        return a * 2.0

    def shared_fn(h_in, f_in):
        seen_streams.append(("shared", torch.cuda.current_stream()))
        assert h_in.requires_grad and (not f_in.requires_grad)
        return h_in * 3.0 + f_in

    a = _randn((16, 32), seed=601, dev="cuda").requires_grad_()
    h = _randn((16, 32), seed=602, dev="cuda").requires_grad_()
    f_no_grad = _randn((16, 32), seed=603, dev="cuda")  # requires_grad=False

    yr, ys = psm.run_parallel_branches(routed_fn, shared_fn, (h, f_no_grad), enable_stream=True)
    assert dict(seen_streams)["shared"] == side
    assert dict(seen_streams)["routed"] != side
    (yr + ys).sum().backward()
    torch.testing.assert_close(a.grad, torch.full_like(a, 2.0))
    torch.testing.assert_close(h.grad, torch.full_like(h, 3.0))
    assert f_no_grad.grad is None


@gpu
def test_cuda_exception_in_routed_or_shared_still_joins_side_stream():
    x = _randn((64, 64), seed=610, dev="cuda")
    w = _randn((64, 64), seed=611, dev="cuda")

    def boom():
        raise RuntimeError("forced routed failure")

    with pytest.raises(RuntimeError, match="forced routed failure"):
        psm.run_parallel_branches(boom, lambda z: F.linear(z, w), (x,), enable_stream=True)

    def shared_boom(z):
        _ = F.linear(z, w)
        raise RuntimeError("forced shared failure")

    with pytest.raises(RuntimeError, match="forced shared failure"):
        psm.run_parallel_branches(lambda: F.linear(x, w), shared_boom, (x,), enable_stream=True)

    # Frozen-input training backward (x.requires_grad=False, shared weight requires_grad=True)
    x_froz = _randn((16, 32), seed=612, dev="cuda")
    w_r = _randn((32, 32), seed=613, dev="cuda").requires_grad_()
    w_s = _randn((32, 32), seed=614, dev="cuda").requires_grad_()
    yr, ys = psm.run_parallel_branches(
        lambda: F.linear(x_froz, w_r),
        lambda z: F.linear(z, w_s),
        (x_froz,),
        enable_stream=True,
    )
    (yr + ys).sum().backward()
    # Must match exact grads without manual synchronize before reading
    wr_ref = w_r.detach().clone().requires_grad_()
    ws_ref = w_s.detach().clone().requires_grad_()
    (F.linear(x_froz, wr_ref) + F.linear(x_froz, ws_ref)).sum().backward()
    torch.testing.assert_close(w_r.grad, wr_ref.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(w_s.grad, ws_ref.grad, rtol=1e-4, atol=1e-5)

    # Stream state must remain clean for subsequent CUDA work
    y = F.linear(x, w)
    torch.cuda.synchronize()
    assert bool(torch.isfinite(y).all())


@gpu
@pytest.mark.parametrize("mode", ["stream", "hgemm", "both"])
def test_cuda_graph_capture_replay_t128_and_video(mode):
    from moe_bench.model import GPT, ModelConfig

    psm.HORIZONTAL_WEIGHT_CACHE.clear()
    cfg = ModelConfig(
        vocab_size=256, d_model=128, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=32, seq_len=64,
        first_moe_layer=0, moe="gmoe", groups=4, num_experts=16, top_k=4,
        expert_ffn=32, shared_ffn=64,
    )
    torch.manual_seed(701)
    model = GPT(cfg).cuda().bfloat16().eval()
    psm.patch_parallel_shared_moe(model, mode="seq", use_fused_router=True)
    caches_ref = model.make_cache(4, 17, "cuda")
    prefix = torch.randint(0, 256, (4, 16), device="cuda")
    tok1 = torch.randint(0, 256, (4, 1), device="cuda")
    tok2 = torch.randint(0, 256, (4, 1), device="cuda")
    with torch.no_grad():
        model(prefix, caches=caches_ref, pos=0)
        ref1 = model(tok1, caches=caches_ref, pos=16).float().clone()
        ref2 = model(tok2, caches=caches_ref, pos=16).float().clone()

    psm.patch_parallel_shared_moe(model, mode=mode, use_fused_router=True)
    caches = model.make_cache(4, 17, "cuda")
    tok_buf = tok1.clone()
    with torch.no_grad():
        model(prefix, caches=caches, pos=0)
        # Warmup populates cache & Triton kernels on capture stream
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(2):
                model(tok_buf, caches=caches, pos=16)
        torch.cuda.current_stream().wait_stream(st)

        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph):
            out = model(tok_buf, caches=caches, pos=16)
        gph.replay()
        torch.cuda.synchronize()
        got1 = out.float().clone()

        tok_buf.copy_(tok2)
        gph.replay()
        torch.cuda.synchronize()
        got2 = out.float().clone()

    torch.testing.assert_close(got1, ref1, rtol=2e-2, atol=5e-2)
    torch.testing.assert_close(got2, ref2, rtol=2e-2, atol=5e-2)
    assert not torch.equal(got1, got2)


@gpu
def test_cuda_cache_never_stores_graph_captured_allocation():
    cache = psm.HorizontalWeightCache()
    x = _randn((8, 32), seed=720, dev="cuda", dtype=torch.bfloat16)
    w1 = _randn((16, 32), seed=721, dev="cuda", dtype=torch.bfloat16)
    w2 = _randn((32, 32), seed=722, dev="cuda", dtype=torch.bfloat16)
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        # Warm up cuBLAS without populating our private cache
        F.linear(x, torch.cat([w1, w2], dim=0))
    torch.cuda.current_stream().wait_stream(st)
    gph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(gph):
        y1, y2 = psm.horizontal_linear(x, w1, w2, cache=cache)
    gph.replay()
    torch.cuda.synchronize()
    assert cache.stats()["entries"] == 0, "graph-captured w_cat leaked into persistent cache"
    torch.testing.assert_close(y1, F.linear(x, w1), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(y2, F.linear(x, w2), rtol=1e-2, atol=1e-2)


@gpu
@pytest.mark.parametrize("mode", ["stream", "hgemm", "both"])
def test_cuda_autocast_bf16_training_parity_and_bwd_overlap(mode):
    torch.manual_seed(730)
    ref = GroupedMoE(
        d_model=128, groups=4, experts_per_group=16, top_k=4, expert_ffn=32, shared_ffn=64, aux_coef_base=1e-2
    ).cuda()
    mod = GroupedMoE(
        d_model=128, groups=4, experts_per_group=16, top_k=4, expert_ffn=32, shared_ffn=64, aux_coef_base=1e-2
    ).cuda()
    mod.load_state_dict(ref.state_dict())
    psm.patch_parallel_shared_moe(mod, mode=mode, use_fused_router=True)

    xr = _randn((2, 32, 128), seed=731, dev="cuda").requires_grad_()
    xm = xr.detach().clone().requires_grad_()
    gw = _randn((2, 32, 128), seed=732, dev="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        yr = ref(xr)
        ym = mod(xm)
        lr = (yr.float() * gw).sum() + ref.aux_loss
        lm = (ym.float() * gw).sum() + mod.aux_loss
    lr.backward()
    lm.backward()
    torch.cuda.synchronize()

    rel_y = float((ym.float() - yr.float()).norm() / yr.float().norm().clamp_min(1e-12))
    rel_dx = float((xm.grad.float() - xr.grad.float()).norm() / xr.grad.float().norm().clamp_min(1e-12))
    assert rel_y < 5e-3, (mode, rel_y)
    assert rel_dx < 1e-2, (mode, rel_dx)
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), mod.named_parameters()):
        rel_p = float((p2.grad.float() - p1.grad.float()).norm() / p1.grad.float().norm().clamp_min(1e-6))
        assert rel_p < 2e-2, (mode, n1, rel_p)


def test_bench_parallel_shared_dry_run():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run(
        [sys.executable, BENCH_SRC, "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "DRY-RUN OK" in r.stdout
