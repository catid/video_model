"""Tests for moe_bench/kernels/fused_router_sort.py (CPU + GB300 GPU).

CPU:  CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_fused_router_sort.py
GPU:  gpu_lock.sh -- python -m pytest -q tests/test_fused_router_sort.py
"""
import os
import re
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from moe_bench.kernels import fused_router_sort as frs  # noqa: E402
from moe_bench.kernels.expert_ops import _route_meta  # noqa: E402
from moe_bench.layers.routing import grouped_topk_route, load_balance_aux_loss, topk_route  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
SRC = os.path.join(ROOT, "moe_bench", "kernels", "fused_router_sort.py")
DEVS = ["cpu"] + (["cuda"] if HAS_CUDA else [])


def _gen(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def _logits(shape, seed=0, dtype=torch.float32, dev="cpu", scale=2.0):
    return (torch.randn(shape, generator=_gen(seed), dtype=torch.float64) * scale).to(dev, dtype)


def _sorted_rows(idx):
    return torch.sort(idx.long(), dim=-1).values


# ----------------------------------------------------------------------------- static hygiene


def test_static_hygiene():
    src = open(SRC).read()
    for tok in (".item(", "bincount", "atomic_add", ".amax(", "QuACK", "/home/catid/second", "torch.save(",
                "nonzero(", ".tolist(", ".cpu()"):
        assert tok not in src, tok
    assert len(re.findall(r'custom_op\(f"\{NS\}::', src)) == 5
    for op in ("counting_sort_route_meta", "fused_softmax_topk_fwd", "fused_softmax_topk_bwd",
               "gmoe_fs_route_fwd", "select_topk"):
        assert f'_ROUTER_AUTOCAST_LIB.impl("{op}"' in src
        assert hasattr(torch.ops.gb300_moe_router, op)


# ----------------------------------------------------------------------------- counting sort


def _idx_case(mode, s, k, e, seed=0):
    g = _gen(seed)
    if s == 0:
        return torch.zeros(0, k, dtype=torch.int32)
    if mode == "rand":
        return torch.stack([torch.randperm(e, generator=g)[:k] for _ in range(s)]).int() if e >= k else \
            torch.randint(0, e, (s, k), generator=g).int()
    if mode == "dup":     # repeated ids allowed (stress stability)
        return torch.randint(0, e, (s, k), generator=g).int()
    if mode == "one":
        return torch.zeros(s, k, dtype=torch.int32)
    if mode == "last":
        return torch.full((s, k), e - 1, dtype=torch.int32)
    if mode == "skew":
        p = 1.0 / torch.arange(1, e + 1, dtype=torch.float64) ** 1.5
        return torch.multinomial(p, s * k, replacement=True, generator=g).view(s, k).int()
    raise ValueError(mode)


SORT_CASES = [
    (0, 4, 16, "rand"), (1, 1, 1, "one"), (31, 1, 4, "dup"), (32, 1, 4, "dup"), (33, 1, 4, "dup"),
    (7, 3, 16, "rand"), (100, 8, 1024, "rand"), (513, 12, 512, "skew"), (1000, 4, 64, "one"),
    (1000, 4, 64, "last"), (4096, 8, 2048, "rand"), (2000, 3, 5000, "dup"), (3000, 8, 9000, "skew"),
    (16384, 12, 512, "dup"), (65536, 1, 1, "one"), (32768, 4, 4096, "skew"),
]


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("s,k,e,mode", SORT_CASES)
def test_counting_sort_matches_route_meta(dev, s, k, e, mode):
    if dev == "cpu" and s * k > 20000:
        pytest.skip("large case GPU only")
    idx = _idx_case(mode, s, k, e).to(dev)
    perm, st, ss, inv, offs, counts = frs.fused_counting_sort_route_meta(idx, e)
    rp, ri, ro = _route_meta(idx, e)
    assert torch.equal(perm, rp) and torch.equal(inv, ri) and torch.equal(offs, ro)
    assert perm.dtype == torch.int64 and inv.dtype == torch.int32 and offs.dtype == torch.int32
    assert torch.equal(st, (rp // max(k, 1)).int()) and torch.equal(ss, (rp % max(k, 1)).int())
    assert torch.equal(counts, torch.diff(ro, prepend=ro.new_zeros(1)))


@gpu
def test_counting_sort_noncontiguous_and_int64():
    base = torch.randint(0, 300, (5000, 16), device="cuda", dtype=torch.int64)
    view = base[:, ::2]  # non-contiguous [S, 8]
    assert not view.is_contiguous()
    out = frs.fused_counting_sort_route_meta(view, 300)
    rp, ri, ro = _route_meta(view.contiguous(), 300)
    assert torch.equal(out[0], rp) and torch.equal(out[3], ri) and torch.equal(out[4], ro)


# ----------------------------------------------------------------------------- router forward parity


ROUTER_CASES = [  # (T, G, N, K)
    (1, 1, 1024, 32), (8, 1, 1024, 48), (77, 1, 384, 12), (1, 4, 256, 8), (64, 4, 256, 8), (333, 4, 128, 12),
    (50, 2, 12, 3), (40, 3, 96, 96), (17, 4, 2048, 8), (5, 1, 3000, 4),
]


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("t,g,n,k", ROUTER_CASES)
@pytest.mark.parametrize("use_bias", [False, True])
def test_grouped_router_matches_routing_py(dev, t, g, n, k, use_bias):
    x = _logits((t, g, n), seed=t + n, dev=dev)
    bias = (_logits((g, n), seed=7, dev=dev, scale=1e-3) if use_bias else None)
    out = frs.fused_grouped_topk_route(x, k, bias=bias, aux_coef_base=1e-3)
    ridx, rgate, rprobs = grouped_topk_route(x, k, bias)
    o = torch.argsort(out["flat_idx"].long(), dim=-1)
    ro = torch.argsort(ridx.long(), dim=-1)
    assert torch.equal(out["flat_idx"].long().gather(-1, o), ridx.long().gather(-1, ro))
    torch.testing.assert_close(out["gate"].gather(-1, o), rgate.gather(-1, ro), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out["probs_mean"], rprobs.mean(0), rtol=1e-5, atol=1e-7)
    cnt = torch.zeros(g * n, dtype=torch.int64, device=dev).scatter_add_(
        0, ridx.reshape(-1).long(), torch.ones(ridx.numel(), dtype=torch.int64, device=dev)).view(g, n)
    assert torch.equal(out["counts"], cnt)
    raux = (1e-3 / g ** 0.5) * n * ((cnt.float() / t) * rprobs.mean(0)).sum()
    torch.testing.assert_close(out["aux_loss"], raux, rtol=1e-5, atol=1e-8)
    ref_lse = torch.logsumexp(x.float(), -1).reshape(-1)
    torch.testing.assert_close(out["lse"], ref_lse, rtol=1e-5, atol=1e-5)
    # sorted order of selections: descending selection score, lowest-index tie-break
    sel = rprobs.reshape(t * g, n) + (bias.repeat(t, 1) if use_bias else 0)
    loc = out["flat_idx"].long() - (torch.arange(t * g, device=dev) % g * n).unsqueeze(-1)
    sv = sel.gather(-1, loc)
    assert bool((sv[:, :-1] >= sv[:, 1:]).all())


@pytest.mark.parametrize("dev", DEVS)
def test_latent_router_matches_topk_route_and_aux(dev):
    t, e, k = 300, 1024, 32
    x = _logits((t, e), seed=3, dev=dev)
    out = frs.fused_topk_route(x, k, aux_coef=1e-3, compute_sort=True)
    ridx, rgate, rprobs = topk_route(x, k)
    assert torch.equal(_sorted_rows(out["idx"]), _sorted_rows(ridx))
    raux = 1e-3 * load_balance_aux_loss(rprobs, ridx, e)
    torch.testing.assert_close(out["aux_loss"], raux, rtol=1e-5, atol=1e-8)
    rp, ri, ro = _route_meta(out["idx"], e)
    assert torch.equal(out["perm"], rp) and torch.equal(out["inv"], ri) and torch.equal(out["offs"], ro)


@pytest.mark.parametrize("dev", DEVS)
def test_ties_lowest_index(dev):
    x = torch.zeros(9, 2, 64, device=dev)
    out = frs.fused_grouped_topk_route(x, 5)
    exp = (torch.arange(5, device=dev).view(1, 5) + (torch.arange(18, device=dev) % 2 * 64).view(18, 1)).int()
    assert torch.equal(out["flat_idx"], exp)
    assert torch.equal(frs.select_topk(x, 5), exp)


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("norm_topk", [False, True])
def test_norm_topk_and_with_stats_false(dev, norm_topk):
    x = _logits((40, 4, 256), seed=11, dev=dev)
    a = frs.fused_grouped_topk_route(x, 8, norm_topk=norm_topk, with_stats=False)
    assert "probs_mean" not in a
    _ri, rg, _ = grouped_topk_route(x, 8, None, "softmax", norm_topk)
    torch.testing.assert_close(torch.sort(a["gate"], -1).values, torch.sort(rg, -1).values, rtol=1e-5, atol=1e-6)
    if norm_topk:
        torch.testing.assert_close(a["gate"].sum(-1), torch.ones(160, device=dev), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("shape,k", [((500, 256), 8), ((300, 4, 256), 8), ((100, 1024), 32), ((7, 2, 12), 3)])
@pytest.mark.parametrize("mode", ["probs", "logits"])
def test_select_topk_dropin(dev, shape, k, mode):
    x = _logits(shape, seed=5, dev=dev)
    n = shape[-1]
    bias = _logits(shape[1:] if len(shape) == 3 else (n,), seed=6, dev=dev, scale=1e-3)
    if mode == "probs":
        p = torch.softmax(x, -1)
        got = frs.select_topk(p, k, bias)
        ref = torch.topk(p + bias, k, dim=-1).indices
    else:
        got = frs.select_topk(x, k, bias, softmax=True)
        ref = torch.topk(torch.softmax(x, -1) + bias, k, dim=-1).indices
    if len(shape) == 3:
        ref = (ref + (torch.arange(shape[1], device=dev) * n).view(1, -1, 1)).reshape(-1, k)
    assert got.dtype == torch.int32
    assert torch.equal(got.long(), ref.long())  # sorted descending in both (no ties w.p. 1)


# ----------------------------------------------------------------------------- gradients


def _gc(fn, *inputs):
    return torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("norm_topk", [False, True])
@pytest.mark.parametrize("use_bias", [False, True])
def test_gradcheck_fp64_router(norm_topk, use_bias):
    x = _logits((6, 3, 10), seed=1, dtype=torch.float64).requires_grad_()
    bias = _logits((3, 10), seed=2, dtype=torch.float64, scale=1e-2) if use_bias else None
    gw = _logits((18, 4), seed=9, dtype=torch.float64)

    def fn(z):
        o = frs.fused_grouped_topk_route(z, 4, bias=bias, norm_topk=norm_topk, aux_coef_base=0.3)
        return (o["gate"] * gw).sum() + o["aux_loss"] + (o["probs_mean"] ** 2).sum()

    assert _gc(fn, x)
    x2 = _logits((7, 9), seed=4, dtype=torch.float64).requires_grad_()
    assert _gc(lambda z: (frs.fused_topk_route(z, 3, norm_topk=norm_topk, aux_coef=0.5)["gate"] ** 2).sum()
               + frs.fused_topk_route(z, 3, aux_coef=0.5)["aux_loss"], x2)


@pytest.mark.parametrize("bf", [1, 3])
@pytest.mark.parametrize("norm_topk", [False, True])
def test_gradcheck_fp64_gmoe_fs(bf, norm_topk):
    x = _logits((bf, 5, 2, 12), seed=bf, dtype=torch.float64).requires_grad_()
    gw = _logits((bf * 5 * 2, 3), seed=8, dtype=torch.float64)
    pw = _logits((bf, 2, 12), seed=10, dtype=torch.float64)

    def fn(z):
        o = frs.fused_gmoe_fs_route(z, 6, 3, norm_topk=norm_topk, aux_coef_base=0.2)
        return (o["gate"] * gw).sum() + o["aux_loss"] + (o["frame_pbar"] * pw).sum()

    assert _gc(fn, x)


def _ref_router_loss(x, k, norm_topk, bias, gw, coef):
    t, g, n = x.shape
    idx, gate, probs = grouped_topk_route(x, k, bias, "softmax", norm_topk)
    cnt = torch.zeros(g * n, device=x.device).scatter_add_(0, idx.reshape(-1).long(),
                                                          torch.ones(idx.numel(), device=x.device)).view(g, n)
    aux = coef * n * ((cnt / t) * probs.mean(0)).sum()
    o = torch.argsort(idx.long(), -1)
    return (gate.gather(-1, o) * gw).sum() + aux


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("t,g,n,k", [(64, 4, 256, 8), (33, 1, 1024, 32), (20, 2, 96, 7)])
@pytest.mark.parametrize("norm_topk", [False, True])
def test_fp32_backward_parity(dev, t, g, n, k, norm_topk):
    x = _logits((t, g, n), seed=21, dev=dev)
    gw = _logits((t * g, k), seed=22, dev=dev)
    xa = x.clone().requires_grad_()
    o = frs.fused_grouped_topk_route(xa, k, norm_topk=norm_topk, aux_coef_base=0.5)
    order = torch.argsort(o["flat_idx"].long(), -1)
    ((o["gate"].gather(-1, order) * gw).sum() + o["aux_loss"]).backward()
    xb = x.clone().requires_grad_()
    _ref_router_loss(xb, k, norm_topk, None, gw, 0.5 / g ** 0.5).backward()
    torch.testing.assert_close(xa.grad, xb.grad, rtol=1e-4, atol=1e-6)


# ----------------------------------------------------------------------------- GMoE-FS semantics


def _fs_reference_naive(x, m, k, tb=None, fb=None):
    """Independent loop reference of SPEC_VIDEO_MOE 8.2 (fp64)."""
    bf, tf, g, n = x.shape
    p = torch.softmax(x.double(), -1)
    gidx = torch.zeros(bf, tf, g, k, dtype=torch.long)
    act = torch.zeros(bf, g, m, dtype=torch.long)
    for f in range(bf):
        for gg in range(g):
            pb = p[f, :, gg].mean(0) + (fb[gg].double() if fb is not None else 0)
            a = torch.sort(pb, descending=True, stable=True).indices[:m]
            act[f, gg] = a
            a_sorted = torch.sort(a).values  # token ties break by lowest global expert ID (SPEC_VIDEO_MOE 8.2)
            for t in range(tf):
                s = p[f, t, gg, a_sorted] + (tb[gg, a_sorted].double() if tb is not None else 0)
                gidx[f, t, gg] = a_sorted[torch.sort(s, descending=True, stable=True).indices[:k]] + gg * n
    return gidx.reshape(-1, k), act


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("bf,tf,g,n,m,k", [(1, 1028, 4, 128, 32, 12), (2, 37, 4, 256, 32, 12), (3, 9, 2, 12, 5, 2),
                                           (1, 50, 4, 1024, 32, 12), (2, 20, 1, 64, 64, 8)])
@pytest.mark.parametrize("use_bias", [False, True])
def test_gmoe_fs_semantics(dev, bf, tf, g, n, m, k, use_bias):
    x = _logits((bf, tf, g, n), seed=bf * 100 + n, dev=dev)
    tb = _logits((g, n), seed=1, dev=dev, scale=1e-3) if use_bias else None
    fb = _logits((g, n), seed=2, dev=dev, scale=1e-3) if use_bias else None
    o = frs.fused_gmoe_fs_route(x, m, k, tok_bias=tb, frame_bias=fb, compute_sort=True)
    if bf * tf * g * n <= 300000:
        rg, ra = _fs_reference_naive(x.cpu(), m, k, None if tb is None else tb.cpu(), None if fb is None else fb.cpu())
        assert torch.equal(o["active_experts"].long().cpu(), ra)
        assert torch.equal(o["global_idx"].long().cpu(), rg)
    s = bf * tf * g
    act = o["active_experts"].long()
    # compact ids reconstruct global ids through the frame's active set
    rows = torch.arange(s, device=dev)
    f_of = rows // (tf * g)
    g_of = rows % g
    cl = o["compact_idx"].long() - (g_of * m).unsqueeze(-1)
    assert bool(((cl >= 0) & (cl < m)).all())
    rec = act[f_of.unsqueeze(-1), g_of.unsqueeze(-1), cl] + (g_of * n).unsqueeze(-1)
    assert torch.equal(rec, o["global_idx"].long())
    p = torch.softmax(x.double(), -1).reshape(s, n)
    torch.testing.assert_close(o["gate"].double(), p.gather(-1, o["global_idx"].long() - (g_of * n).unsqueeze(-1)),
                               rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(o["frame_pbar"].double(), torch.softmax(x.double(), -1).mean(1), rtol=1e-5, atol=1e-7)
    assert int(o["frame_counts"].sum()) == bf * g * m and int(o["tok_counts"].sum()) == s * k
    # unrestricted top-1 miss count
    sel = p + (tb.double().repeat(bf * tf, 1) if tb is not None else 0)
    top1 = torch.sort(sel, dim=-1, descending=True, stable=True).indices[:, 0]
    a_rows = act[f_of, g_of]
    miss = (~(a_rows == top1.unsqueeze(-1)).any(-1)).sum()
    assert int(o["subset_miss_count"]) == int(miss)
    if bf == 1:
        assert o["sort_num_experts"] == g * m
        rp, ri, ro = _route_meta(o["compact_idx"], g * m)
        assert torch.equal(o["perm"], rp) and torch.equal(o["inv"], ri) and torch.equal(o["offs"], ro)


@pytest.mark.parametrize("dev", DEVS)
def test_gmoe_fs_frame_causality_and_full_subset(dev):
    x = _logits((3, 40, 4, 128), seed=5, dev=dev)
    a = frs.fused_gmoe_fs_route(x, 32, 12)
    y = x.clone()
    y[1:] += _logits((2, 40, 4, 128), seed=6, dev=dev)
    b = frs.fused_gmoe_fs_route(y, 32, 12)
    r0 = slice(0, 40 * 4)
    assert torch.equal(a["active_experts"][0], b["active_experts"][0])
    for key in ("global_idx", "compact_idx", "gate"):
        assert torch.equal(a[key][r0], b[key][r0]), key
    assert torch.equal(a["frame_pbar"][0], b["frame_pbar"][0])
    full = frs.fused_gmoe_fs_route(x, 128, 12)
    assert int(full["subset_miss_count"]) == 0 and float(full["subset_miss_rate"]) == 0.0
    plain = frs.fused_grouped_topk_route(x.reshape(120, 4, 128), 12)
    assert torch.equal(_sorted_rows(full["global_idx"]), _sorted_rows(plain["flat_idx"]))


@pytest.mark.parametrize("dev", DEVS)
def test_gmoe_fs_backward_parity_multiframe(dev):
    x = _logits((2, 64, 4, 256), seed=12, dev=dev)
    gw = _logits((2 * 64 * 4, 12), seed=13, dev=dev)
    xa = x.clone().requires_grad_()
    o = frs.fused_gmoe_fs_route(xa, 32, 12, aux_coef_base=0.4)
    ((o["gate"] * gw).sum() + o["aux_loss"] + o["frame_pbar"][1].square().sum()).backward()
    xb = x.clone().double().requires_grad_()
    ob = frs.fused_gmoe_fs_route(xb, 32, 12, aux_coef_base=0.4)  # fp64 -> reference path
    assert torch.equal(ob["global_idx"], o["global_idx"])
    ((ob["gate"] * gw.double()).sum() + ob["aux_loss"] + ob["frame_pbar"][1].square().sum()).backward()
    torch.testing.assert_close(xa.grad.double(), xb.grad, rtol=1e-4, atol=1e-7)


# ----------------------------------------------------------------------------- fake tensors / compile


def test_fake_tensor_shapes():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty(10, 4, 64)
        o = frs.fused_grouped_topk_route(x, 8, aux_coef_base=1e-3, compute_sort=True)
        assert o["flat_idx"].shape == (40, 8) and o["perm"].shape == (320,) and o["offs"].shape == (256,)
        o2 = frs.fused_gmoe_fs_route(torch.empty(2, 5, 4, 64), 16, 4, compute_sort=True)
        assert o2["active_experts"].shape == (2, 4, 16) and o2["compact_idx"].shape == (40, 4)
        assert frs.select_topk(torch.empty(0, 32), 4).shape == (0, 4)
        e = frs.fused_counting_sort_route_meta(torch.empty(0, 4, dtype=torch.int32), 8)
        assert e[0].shape == (0,) and e[4].shape == (8,)


def test_empty_inputs_cpu():
    o = frs.fused_grouped_topk_route(torch.empty(0, 4, 16), 2, aux_coef_base=1e-3)
    assert o["flat_idx"].shape == (0, 2) and float(o["aux_loss"]) == 0.0 and int(o["counts"].sum()) == 0
    o2 = frs.fused_gmoe_fs_route(torch.empty(1, 0, 2, 16), 4, 2)
    assert o2["global_idx"].shape == (0, 2)


@pytest.mark.parametrize("dev", DEVS)
def test_torch_compile_fullgraph(dev, monkeypatch):
    # custom-op schema edits can be shadowed by a shared inductor FX cache (#858): never replay cached graphs here
    import torch._inductor.config as icfg
    monkeypatch.setattr(icfg, "fx_graph_cache", False, raising=False)
    import torch._functorch.config as fcfg
    monkeypatch.setattr(fcfg, "enable_autograd_cache", False, raising=False)
    torch._dynamo.reset()

    def f(x, xf, b):
        a = frs.fused_grouped_topk_route(x, 8, bias=b, aux_coef_base=1e-3, compute_sort=True)
        c = frs.fused_gmoe_fs_route(xf, 32, 12, compute_sort=True)
        s = frs.select_topk(x, 8, b)
        return a["gate"].sum() + a["aux_loss"] + c["gate"].sum(), a["perm"], c["perm"], s

    x = _logits((50, 4, 256), seed=1, dev=dev).requires_grad_()
    xf = _logits((1, 60, 4, 128), seed=2, dev=dev).requires_grad_()
    b = torch.zeros(4, 256, device=dev)
    cf = torch.compile(f, fullgraph=True, backend="eager" if dev == "cpu" else "inductor")
    l1, p1, q1, s1 = cf(x, xf, b)
    l2, p2, q2, s2 = f(x, xf, b)
    torch.testing.assert_close(l1, l2)
    assert torch.equal(p1, p2) and torch.equal(q1, q2) and torch.equal(s1, s2)
    l1.backward()


# ----------------------------------------------------------------------------- GPU-only


@gpu
def test_autocast_bf16_router_stays_fp32():
    x = _logits((128, 4, 256), seed=3, dev="cuda").to(torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        xa = x.clone().requires_grad_()
        o = frs.fused_grouped_topk_route(xa, 8, aux_coef_base=1e-3)
        assert o["gate"].dtype == torch.float32 and o["probs_mean"].dtype == torch.float32
        (o["gate"].sum() + o["aux_loss"]).backward()
    assert xa.grad.dtype == torch.bfloat16
    r = frs.fused_grouped_topk_route(x.float(), 8)
    assert torch.equal(o["flat_idx"], r["flat_idx"])
    torch.testing.assert_close(o["gate"], r["gate"])


@gpu
def test_bitwise_determinism():
    x = _logits((4111, 4, 256), seed=4, dev="cuda")
    gw = _logits((4111 * 4, 8), seed=5, dev="cuda")
    res = []
    for _ in range(3):
        xa = x.clone().requires_grad_()
        o = frs.fused_grouped_topk_route(xa, 8, aux_coef_base=1e-3, compute_sort=True)
        ((o["gate"] * gw).sum() + o["aux_loss"]).backward()
        res.append([o[k_] for k_ in ("flat_idx", "gate", "probs_mean", "counts", "aux_loss", "perm", "inv", "offs")]
                   + [xa.grad])
    for r in res[1:]:
        for a, b in zip(res[0], r):
            assert torch.equal(a, b)


@gpu
def test_cuda_graph_capture_replay():
    x = _logits((1028, 4, 256), seed=6, dev="cuda")
    xf = _logits((1, 1028, 4, 1024), seed=7, dev="cuda")

    def step():
        a = frs.fused_grouped_topk_route(x, 12, with_stats=False, compute_sort=True)
        b = frs.fused_gmoe_fs_route(xf, 32, 12, compute_sort=True)
        s = frs.select_topk(x, 12)
        return a["perm"], a["offs"], b["perm"], b["offs"], b["gate"], s

    ref = step()
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(2):
            step()
    torch.cuda.current_stream().wait_stream(st)
    gph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gph):
        outs = step()
    x.copy_(_logits((1028, 4, 256), seed=60, dev="cuda"))
    gph.replay()
    torch.cuda.synchronize()
    ref2 = step()
    for a, b in zip(outs, ref2):
        assert torch.equal(a, b)
    assert not torch.equal(outs[0], ref[0])


@gpu
def test_compiled_kernel_audit_zero_spills():
    frs.clear_fused_router_caches()
    for (t, g, n, k) in [(512, 4, 128, 12), (512, 4, 256, 8), (256, 1, 1024, 32), (256, 1, 1024, 48),
                         (64, 4, 384, 12), (64, 4, 512, 12), (16, 4, 2048, 8),
                         (17, 3, 1023, 47), (9, 2, 511, 511)]:
        x = _logits((t, g, n), seed=1, dev="cuda").requires_grad_()
        for nt in (False, True):
            o = frs.fused_grouped_topk_route(x, k, norm_topk=nt, aux_coef_base=1e-3, compute_sort=True)
            (o["gate"].sum() + o["aux_loss"]).backward()
        frs.select_topk(x, k)
    for n in (128, 256, 1024):
        xf = _logits((1, 300, 4, n), seed=2, dev="cuda").requires_grad_()
        for tb in (None, torch.zeros(4, n, device="cuda")):
            o = frs.fused_gmoe_fs_route(xf, 32, 12, tok_bias=tb, frame_bias=tb, compute_sort=True)
            o["gate"].sum().backward()
    for e in (128, 512, 1024, 4096, 9000):
        frs.fused_counting_sort_route_meta(torch.randint(0, e, (5000, 8), device="cuda", dtype=torch.int32), e)
    kernels = frs.get_fused_router_compiled_kernels()
    assert len(kernels) >= 20
    bad = []
    for key, ck in kernels.items():
        if hasattr(ck, "_init_handles"):  # Triton 3.9: n_spills/n_regs populated lazily
            ck._init_handles()
        assert hasattr(ck, "n_spills") and hasattr(ck, "metadata"), (key, type(ck))
        spills = int(ck.n_spills)
        smem = int(ck.metadata.shared)
        if spills != 0 or smem > 99 * 1024:
            bad.append((key, spills, smem))
    assert not bad, bad


def test_bench_dry_run():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "bench_infer_parity.py"), "--dry-run"],
                       capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "DRY-RUN OK" in r.stdout


# ----------------------------------------------------------------------------- Astra #905 regressions


@pytest.mark.parametrize("dev", DEVS)
def test_large_logits_exact_softmax(dev):
    x = torch.tensor([[[1e8, 1e8]], [[0.0, 4.0]]], device=dev)  # [T=2, G=1, N=2]
    xa = x.clone().requires_grad_()
    o = frs.fused_grouped_topk_route(xa, 1, aux_coef_base=1.0, recalibrate_aux=False)
    torch.testing.assert_close(o["gate"].flatten()[0], torch.tensor(0.5, device=dev))
    torch.testing.assert_close(o["probs_mean"][0, 0], torch.tensor((0.5 + torch.softmax(x[1, 0], -1)[0]).item() / 2,
                                                                 device=dev), rtol=1e-6, atol=1e-7)
    (o["gate"].sum() + o["aux_loss"]).backward()
    assert bool(torch.isfinite(xa.grad).all())
    # [1e8, 1e8] has exact p=[.5,.5]: dgate on the selected expert gives (0.25, -0.25)
    torch.testing.assert_close(xa.grad[0, 0, 0].abs(), xa.grad[0, 0, 1].abs(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dev", DEVS)
def test_nonfinite_scores_never_duplicate_experts(dev):
    n = k = 3
    x = torch.zeros(5, 1, n, device=dev)
    bias = torch.tensor([[0.0, float("-inf"), float("-inf")]], device=dev)
    ids = frs.fused_grouped_topk_route(x, k, bias=bias)["flat_idx"]
    for r in range(5):
        assert sorted(ids[r].tolist()) == [0, 1, 2]
    xn = torch.zeros(4, 1, 8, device=dev)
    xn[1, 0, 3] = float("nan")
    sel = frs.select_topk(xn, 8, softmax=False)
    for r in range(4):
        assert sorted(sel[r].tolist()) == list(range(8))


@pytest.mark.parametrize("dev", DEVS)
def test_gmoe_fs_full_subset_tie_parity_with_plain_gmoe(dev):
    x = torch.zeros(1, 33, 2, 16, device=dev)            # all ties
    x[0, :, :, 5] = 0.0
    fs = frs.fused_gmoe_fs_route(x, 16, 4)
    plain = frs.fused_grouped_topk_route(x.reshape(33, 2, 16), 4)
    assert torch.equal(fs["global_idx"], plain["flat_idx"])


def test_counting_sort_rejects_out_of_range_ids_cpu():
    for bad in (
        torch.tensor([[0, 5], [1, 99]], dtype=torch.int32),
        torch.tensor([[0, 1 << 32]], dtype=torch.int64),
        torch.tensor([[-1, 0]], dtype=torch.int32),
    ):
        with pytest.raises(ValueError, match="outside"):
            frs.fused_counting_sort_route_meta(bad, 8)
    with pytest.raises(TypeError):
        frs.fused_counting_sort_route_meta(torch.zeros((2, 2), dtype=torch.float32), 8)


@gpu
def test_counting_sort_rejects_out_of_range_ids_cuda_subprocess():
    # Run in a child process so a tripped CUDA device-side assert never poisons the parent pytest context.
    code = (
        f"import sys, torch; sys.path.insert(0, {ROOT!r}); "
        "from moe_bench.kernels import fused_router_sort as frs; "
        "bad = torch.tensor([[0, 1 << 32]], device='cuda', dtype=torch.int64); "
        "frs.fused_counting_sort_route_meta(bad, 8); torch.cuda.synchronize()"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert r.returncode != 0


# ----------------------------------------------------------------------------- Astra #989 / #1055 / s1 P2 regressions


@pytest.mark.parametrize("dev", DEVS)
def test_gmoe_fs_sort_is_compact_flag(dev):
    # #1055 #4: B_f=2, G=1, N=4, M=2 has sort_num_experts == 4 == active_experts.numel() (global sort!)
    x2 = _logits((2, 7, 1, 4), seed=31, dev=dev)
    o2 = frs.fused_gmoe_fs_route(x2, 2, 1, compute_sort=True, sort_compact=True)
    assert o2["sort_num_experts"] == 4 and o2["sort_is_compact"] is False
    # B_f=1, G=1, N=4, M=4 with sort_compact=False vs True both have sort_num_experts == 4
    x1 = _logits((1, 7, 1, 4), seed=32, dev=dev)
    o_glob = frs.fused_gmoe_fs_route(x1, 4, 2, compute_sort=True, sort_compact=False)
    o_comp = frs.fused_gmoe_fs_route(x1, 4, 2, compute_sort=True, sort_compact=True)
    assert o_glob["sort_num_experts"] == 4 and o_glob["sort_is_compact"] is False
    assert o_comp["sort_num_experts"] == 4 and o_comp["sort_is_compact"] is True
    with pytest.raises(ValueError, match="\\[1, G, M\\]"):
        frs.gather_active_expert_weights(torch.zeros((4, 2, 2), device=dev), o2["active_experts"], 4)


@pytest.mark.parametrize("dev", DEVS)
def test_norm_topk_below_floor_grad(dev):
    # s1_router_infer [P2]: bias picks expert whose prob < 1e-20 -> clamp floor is constant in backward
    x = torch.tensor([[[0.0, -47.0]]], device=dev, dtype=torch.float32)
    bias = torch.tensor([[0.0, 2.0]], device=dev, dtype=torch.float32)
    xa = x.clone().requires_grad_()
    o = frs.fused_grouped_topk_route(xa, 1, bias=bias, norm_topk=True)
    o["gate"].sum().backward()
    xb = x.clone().requires_grad_()
    _, rgate, _ = grouped_topk_route(xb, 1, bias, "softmax", True)
    rgate.sum().backward()
    torch.testing.assert_close(o["gate"], rgate, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(xa.grad, xb.grad, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dev", DEVS)
def test_lse_backward_exact(dev):
    # #989 [P2] / s1_router_infer [P2]: public lse output propagates exact softmax gradient
    x = _logits((5, 3, 8), seed=41, dev=dev)
    xa = x.clone().requires_grad_()
    frs.fused_grouped_topk_route(xa, 2)["lse"].sum().backward()
    torch.testing.assert_close(xa.grad, torch.softmax(x, dim=-1), rtol=1e-5, atol=1e-6)

    xf = _logits((2, 4, 2, 8), seed=42, dev=dev)
    xfa = xf.clone().requires_grad_()
    w = _logits((2 * 4 * 2,), seed=43, dev=dev)
    (frs.fused_gmoe_fs_route(xfa, 4, 2)["lse"] * w).sum().backward()
    ref = torch.softmax(xf, dim=-1) * w.view(2, 4, 2, 1)
    torch.testing.assert_close(xfa.grad, ref, rtol=1e-5, atol=1e-6)

    # Combined gate + lse + aux gradcheck in FP64
    if dev == "cpu":
        x64 = _logits((3, 2, 6), seed=44, dtype=torch.float64).requires_grad_()
        assert _gc(lambda z: frs.fused_grouped_topk_route(z, 2, aux_coef_base=0.2)["gate"].sum()
                   + 0.3 * frs.fused_grouped_topk_route(z, 2)["lse"].sum(), x64)


def test_fake_tensor_strides_and_validation_and_zero_groups():
    from torch._subclasses.fake_tensor import FakeTensorMode

    x_perm = torch.randn(7, 3, 2).permute(1, 2, 0)  # non-contiguous [3, 2, 7]
    o = frs.fused_grouped_topk_route(x_perm, 3)
    assert o["flat_idx"].is_contiguous() and o["gate"].is_contiguous() and o["lse"].is_contiguous()
    assert frs.select_topk(x_perm, 3).is_contiguous()
    dx_op = torch.ops.gb300_moe_router.fused_softmax_topk_bwd(
        torch.ones_like(o["gate"]), torch.empty(0), False, x_perm, o["lse"], o["flat_idx"], o["gate"], False, 3
    )
    assert dx_op.is_contiguous() and dx_op.shape == x_perm.shape
    with FakeTensorMode():
        fx_perm = torch.empty(7, 3, 2).permute(1, 2, 0)
        fo = frs.fused_grouped_topk_route(fx_perm, 3)
        fdx = torch.ops.gb300_moe_router.fused_softmax_topk_bwd(
            torch.empty_like(fo["gate"]), torch.empty(0), False, fx_perm, fo["lse"], fo["flat_idx"], fo["gate"],
            False, 3,
        )
        assert fo["flat_idx"].stride() == o["flat_idx"].stride()
        assert fo["gate"].stride() == o["gate"].stride()
        assert fdx.stride() == dx_op.stride()

    with FakeTensorMode():
        with pytest.raises(ValueError):
            frs.fused_grouped_topk_route(torch.empty(2, 2, 2), 3)
        with pytest.raises(ValueError):
            frs.select_topk(torch.empty(2, 2, 2), 3)
        with pytest.raises(ValueError):
            frs.fused_gmoe_fs_route(torch.empty(1, 2, 2, 2), 3, 1)
        with pytest.raises(ValueError):
            frs.fused_counting_sort_route_meta(torch.empty(1 << 31, 1, dtype=torch.int32), 4)
        # Empty E=0 / k=0 sort allowed; non-empty E=0 rejected
        e0 = frs.fused_counting_sort_route_meta(torch.empty(0, 1, dtype=torch.int32), 0)
        assert e0[0].shape == (0,) and e0[4].shape == (0,)
        with pytest.raises(ValueError):
            frs.fused_counting_sort_route_meta(torch.empty(2, 1, dtype=torch.int32), 0)

    # Zero-group inputs (G == 0) must not ZeroDivisionError
    xg0 = torch.empty(2, 0, 7, requires_grad=True)
    og0 = frs.fused_grouped_topk_route(xg0, 2, aux_coef_base=1e-3)
    assert og0["flat_idx"].shape == (0, 2) and float(og0["aux_loss"]) == 0.0
    og0["gate"].sum().backward()
    assert xg0.grad is not None and xg0.grad.shape == (2, 0, 7)

    xfs0 = torch.empty(2, 3, 0, 7, requires_grad=True)
    ofs0 = frs.fused_gmoe_fs_route(xfs0, 4, 2, aux_coef_base=1e-3)
    assert ofs0["global_idx"].shape == (0, 2)
    ofs0["gate"].sum().backward()
    assert xfs0.grad is not None and xfs0.grad.shape == (2, 3, 0, 7)

    # Empty counting sort with E=0 or k=0
    es = frs.fused_counting_sort_route_meta(torch.empty(0, 1, dtype=torch.int32), 0)
    assert es[0].shape == (0,) and es[4].shape == (0,)
    es2 = frs.fused_counting_sort_route_meta(torch.empty(2, 0, dtype=torch.int32), 3)
    assert es2[0].shape == (0,) and es2[4].shape == (3,) and int(es2[5].sum()) == 0


def test_counting_sort_offline_sm103_ptx_int64_and_zero_spills():
    # #989 #4 + #1085 [P2] #8/#9: compile real sm_103a PTX for *i32/*i64 counting sort, router fwd/bwd
    # (covering odd widths (257,3,1023,47) and (257,3,511,511)), and GMoE-FS kernels, and assert 0 B spills
    # via real ptxas-blackwell --gpu-name=sm_103a -v + <=99 KiB SMEM + 64-bit chunk arithmetic.
    import tempfile
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas-blackwell")
    assert os.path.isfile(ptxas), f"missing ptxas-blackwell at {ptxas}"
    target = GPUTarget("cuda", 103, 32)
    spill_re = re.compile(r"(\d+) bytes spill stores, (\d+) bytes spill loads")

    specs = []
    for dt in ("*i32", "*i64"):
        specs.append((f"csort_hist_{dt}", frs._csort_chunk_hist_kernel,
                      {"idx_ptr": dt, "hist_ptr": "*i32", "R": "i32", "E": "i32", "chunk_len": "i32"},
                      {"TILE": 32}, 1, True))
        specs.append((f"csort_scatter_{dt}", frs._csort_stable_scatter_kernel,
                      {"idx_ptr": dt, "cursor_ptr": "*i32", "offs_ptr": "*i32", "counts_ptr": "*i32",
                       "perm_ptr": "*i64", "stok_ptr": "*i32", "sslot_ptr": "*i32", "inv_ptr": "*i32",
                       "R": "i32", "E": "i32", "K": "i32", "chunk_len": "i32"},
                      {"TILE": 32}, 1, True))
    for n_pad in (512, 1024):
        for ws in (False, True):
            bt, nw = frs._topk_cfg(n_pad, ws)
            specs.append((f"router_fwd_n{n_pad}_s{int(ws)}", frs._router_fwd_kernel,
                          {"x_ptr": "*bf16", "bias_ptr": "*fp32", "idx_ptr": "*i32", "gate_ptr": "*fp32",
                           "lse_ptr": "*fp32", "psum_ptr": "*fp32", "pcnt_ptr": "*i32",
                           "T": "i32", "G": "i32", "N": "i32", "K": "i32",
                           "stride_xt": "i64", "stride_xg": "i64", "chunk_rows": "i32"},
                          {"HAS_BIAS": True, "SOFTMAX": True, "NORM_TOPK": True, "WITH_STATS": ws,
                           "STORE_GATE": True, "FLAT_IDS": True, "BT": bt, "N_PAD": n_pad}, nw, True))
            if not ws:
                specs.append((f"select_topk_n{n_pad}", frs._router_fwd_kernel,
                              {"x_ptr": "*bf16", "bias_ptr": "*fp32", "idx_ptr": "*i32", "gate_ptr": "*fp32",
                               "lse_ptr": "*fp32", "psum_ptr": "*fp32", "pcnt_ptr": "*i32",
                               "T": "i32", "G": "i32", "N": "i32", "K": "i32",
                               "stride_xt": "i64", "stride_xg": "i64", "chunk_rows": "i32"},
                              {"HAS_BIAS": True, "SOFTMAX": True, "NORM_TOPK": False, "WITH_STATS": False,
                               "STORE_GATE": False, "FLAT_IDS": True, "BT": bt, "N_PAD": n_pad}, nw, True))
    bs, bw = frs.BWD_CFG[1024]
    specs.append(("router_bwd_n1024", frs._router_bwd_kernel,
                  {"x_ptr": "*fp32", "lse_ptr": "*fp32", "idx_ptr": "*i32", "gate_ptr": "*fp32",
                   "dgate_ptr": "*fp32", "dpm_ptr": "*fp32", "dx_ptr": "*fp32",
                   "S": "i32", "G": "i32", "N": "i32", "K": "i32", "T_f": "i32",
                   "stride_xs": "i64", "stride_dxs": "i64"},
                  {"HAS_DPMEAN": True, "NORM_TOPK": True, "BS": bs, "N_PAD": 1024}, bw, False))
    bt_fs, nw_fs = frs._topk_cfg(1024, True)
    specs.append(("fs_stats_n1024", frs._gmoe_fs_stats_kernel,
                  {"x_ptr": "*bf16", "tb_ptr": "*fp32", "lse_ptr": "*fp32", "rmax_ptr": "*fp32",
                   "rse_ptr": "*fp32", "top1_ptr": "*i32", "psum_ptr": "*fp32",
                   "T_f": "i32", "G": "i32", "N": "i32", "C": "i32", "chunk_rows": "i32",
                   "stride_xf": "i64", "stride_xt": "i64", "stride_xg": "i64"},
                  {"HAS_TOK_BIAS": True, "BT": bt_fs, "N_PAD": 1024}, nw_fs, True))
    specs.append(("fs_topm_n1024", frs._gmoe_fs_topm_kernel,
                  {"pbar_ptr": "*fp32", "fb_ptr": "*fp32", "active_ptr": "*i32",
                   "G": "i32", "N": "i32", "M": "i32"},
                  {"HAS_FRAME_BIAS": True, "N_PAD": 1024}, 4, False))
    bt2, nw2 = frs.FS_TOKEN_CFG[512]
    specs.append(("fs_token_m512", frs._gmoe_fs_token_kernel,
                  {"x_ptr": "*bf16", "rmax_ptr": "*fp32", "rse_ptr": "*fp32", "active_ptr": "*i32",
                   "tb_ptr": "*fp32", "top1_ptr": "*i32", "gidx_ptr": "*i32", "cidx_ptr": "*i32",
                   "gate_ptr": "*fp32", "miss_ptr": "*i32",
                   "T_f": "i32", "G": "i32", "N": "i32", "M": "i32", "K": "i32", "NB": "i32",
                   "stride_xf": "i64", "stride_xt": "i64", "stride_xg": "i64"},
                  {"HAS_TOK_BIAS": True, "NORM_TOPK": True, "BT": bt2, "M_PAD": 512}, nw2, False))

    with tempfile.TemporaryDirectory() as td:
        for name, fn, sig, cexpr, nw, check_s64 in specs:
            ck = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=cexpr),
                                target=target, options={"num_warps": nw})
            ptx = ck.asm["ptx"]
            if check_s64:
                assert "add.s64" in ptx and "min.s64" in ptx, f"{name} missing 64-bit chunk bounds in PTX"
            if name.endswith("*i64"):
                ld_m = re.search(r"ld\.global\.b64\s*\{\s*(%rd\d+)\s*\}", ptx)
                assert ld_m is not None, f"{name} missing 64-bit expert-id load in PTX"
                reg = ld_m.group(1)
                gt_m = re.search(rf"setp\.(?:gt|ge)\.s64\s+%p\d+,\s*{re.escape(reg)}\b", ptx)
                lt_m = re.search(rf"setp\.lt\.s64\s+%p\d+,\s*{re.escape(reg)}\b", ptx)
                assert gt_m is not None and lt_m is not None, f"{name} missing pre-narrowing 64-bit bounds check on {reg}"
                cvt_m = re.search(rf"cvt\.u32\.u64\s+%r\d+,\s*{re.escape(reg)}\b", ptx)
                if cvt_m is not None:
                    assert gt_m.start() < cvt_m.start() and lt_m.start() < cvt_m.start(), (
                        f"{name} narrowed {reg} before 64-bit bounds check")
            assert int(ck.metadata.shared) <= 99 * 1024, (name, ck.metadata.shared)
            ptx_path = os.path.join(td, f"{name}.ptx")
            with open(ptx_path, "w") as f:
                f.write(ptx)
            r = subprocess.run([ptxas, "--gpu-name=sm_103a", "-v", ptx_path, "-o", "/dev/null"],
                               capture_output=True, text=True, timeout=60)
            assert r.returncode == 0, (name, r.stderr)
            m = spill_re.search(r.stderr)
            assert m is not None, f"{name} missing spill report in ptxas-blackwell stderr: {r.stderr}"
            s_st, s_ld = int(m.group(1)), int(m.group(2))
            assert s_st == 0 and s_ld == 0, f"{name} spilled on sm_103a: {s_st}B st / {s_ld}B ld"


# ----------------------------------------------------------------------------- Astra #1085 regressions


@pytest.mark.parametrize("dev", DEVS)
def test_nonfinite_ieee754_neg_flt_max_vs_neg_inf(dev):
    # #1085 [P2] #6: exact IEEE-754 order +inf > finite > -FLT_MAX > -inf == NaN (lowest-index tie-break)
    fmax = torch.finfo(torch.float32).max
    vals = torch.tensor([[[-float("inf"), -fmax, float("nan"), float("inf")]]], device=dev, dtype=torch.float32)
    want = torch.tensor([[3, 1, 0, 2]], device=dev, dtype=torch.int32)
    assert torch.equal(frs.select_topk(vals, 4, softmax=False), want)
    # Via bias in fused_grouped_topk_route (x=0 -> p=0.25, +bias preserves exact ordering)
    x0 = torch.zeros(2, 1, 4, device=dev, dtype=torch.float32)
    bias = vals.reshape(1, 4)
    got_g = frs.fused_grouped_topk_route(x0, 4, bias=bias)["flat_idx"]
    assert torch.equal(got_g, want.expand(2, 4))
    # Via frame_bias in GMoE-FS
    xf0 = torch.zeros(1, 3, 1, 4, device=dev, dtype=torch.float32)
    got_fs = frs.fused_gmoe_fs_route(xf0, 4, 4, tok_bias=bias, frame_bias=bias)
    assert torch.equal(got_fs["active_experts"].reshape(1, 4), want)
    assert torch.equal(got_fs["global_idx"], want.expand(3, 4))


@pytest.mark.parametrize("dev", DEVS)
def test_gmoe_fs_partial_subset_global_id_tie_break(dev):
    # Frame bias ranks expert 3 > 1 > 0, so active_experts=[3, 1]; on tied token scores, lowest global ID (1) wins.
    x = torch.zeros(1, 4, 1, 4, device=dev, dtype=torch.float32)
    fb = torch.tensor([[0.0, 1.0, -1.0, 2.0]], device=dev, dtype=torch.float32)
    o = frs.fused_gmoe_fs_route(x, 2, 1, frame_bias=fb)
    rg, ra = _fs_reference_naive(x.cpu(), 2, 1, None, fb.cpu())
    assert torch.equal(o["active_experts"].long().cpu(), ra)
    assert ra.tolist() == [[[3, 1]]]
    assert torch.equal(o["global_idx"].long().cpu(), rg)
    assert rg.tolist() == [[1], [1], [1], [1]]


@pytest.mark.parametrize("dev", DEVS)
def test_odd_width_large_k_parity_and_cuda(dev):
    # #1085 [P2] #8: K_PAD-free kernels support odd N and arbitrarily large K <= N with 0 spills & exact parity
    cases = [(257, 3, 1023, 47), (33, 2, 511, 511)] if dev == "cuda" else [(7, 3, 1023, 47), (5, 2, 511, 511)]
    for t, g, n, k in cases:
        x = _logits((t, g, n), seed=t + n + k, dev=dev)
        o = frs.fused_grouped_topk_route(x, k, norm_topk=True, aux_coef_base=1e-3, compute_sort=True)
        ridx, rgate, _ = grouped_topk_route(x, k, None, "softmax", True)
        ao = torch.argsort(o["flat_idx"].long(), -1)
        ro = torch.argsort(ridx.long(), -1)
        assert torch.equal(o["flat_idx"].long().gather(-1, ao), ridx.long().gather(-1, ro))
        torch.testing.assert_close(o["gate"].gather(-1, ao), rgate.gather(-1, ro), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dev", DEVS)
def test_gmoe_fs_empty_tf_valid_active_and_canonical_stride(dev):
    # #1085 [P2] #3 & #4: tf==0 produces valid [0, N) active_experts + frame_counts; [1,3,1,4] stride == (2,2,1)
    from torch._subclasses.fake_tensor import FakeTensorMode

    x0 = torch.empty(1, 0, 3, 8, device=dev)
    o0 = frs.fused_gmoe_fs_route(x0, 4, 2)
    act0 = o0["active_experts"]
    assert act0.shape == (1, 3, 4) and act0.dtype == torch.int32
    assert bool(((act0 >= 0) & (act0 < 8)).all())
    assert int(o0["frame_counts"].sum()) == 12
    w_all = torch.randn(3 * 8, 2, 2, device=dev)
    w_sub = frs.gather_active_expert_weights(w_all, act0, 8)
    assert w_sub.shape == (3 * 4, 2, 2)

    xs = _logits((1, 3, 1, 4), seed=51, dev=dev)
    os_ = frs.fused_gmoe_fs_route(xs, 2, 1)
    with FakeTensorMode():
        fo = frs.fused_gmoe_fs_route(torch.empty(1, 3, 1, 4, device=dev), 2, 1)
        assert os_["active_experts"].stride() == fo["active_experts"].stride() == (2, 2, 1)


@pytest.mark.parametrize("dev", DEVS)
def test_zero_group_stats_only_autograd(dev):
    # #1085 [P2] #5: G==0 stats-only autograd.grad must return valid empty grad, not RuntimeError/None
    xg = torch.empty(2, 0, 7, device=dev, requires_grad=True)
    og = frs.fused_grouped_topk_route(xg, 2)
    (gx,) = torch.autograd.grad(og["probs_mean"].sum(), xg)
    assert gx.shape == (2, 0, 7)

    xfs = torch.empty(2, 3, 0, 7, device=dev, requires_grad=True)
    ofs = frs.fused_gmoe_fs_route(xfs, 4, 2)
    (gxf,) = torch.autograd.grad(ofs["frame_pbar"].sum(), xfs)
    assert gxf.shape == (2, 3, 0, 7)


def test_fake_rejects_bad_bias_and_rank2_bwd():
    # #1085 [P2] #7: shared concrete + FakeTensorMode validation rejects bad bias numel and rank-2 bwd logits
    from torch._subclasses.fake_tensor import FakeTensorMode

    for fake in (False, True):
        ctx = FakeTensorMode() if fake else pytest.MonkeyPatch.context()
        with ctx:
            x3 = torch.empty(2, 2, 4)
            bad_b = torch.empty(2, 5)
            with pytest.raises(ValueError):
                torch.ops.gb300_moe_router.fused_softmax_topk_fwd(x3, bad_b, True, 2, False, False)
            with pytest.raises(ValueError):
                torch.ops.gb300_moe_router.select_topk(x3, bad_b, True, 2, True, True)
            with pytest.raises(ValueError):
                torch.ops.gb300_moe_router.gmoe_fs_route_fwd(torch.empty(1, 2, 2, 4), bad_b, True,
                                                             torch.empty(0), False, 2, 1, False)
            with pytest.raises(ValueError):
                torch.ops.gb300_moe_router.gmoe_fs_route_fwd(torch.empty(1, 2, 2, 4), torch.empty(0), False,
                                                             bad_b, True, 2, 1, False)
            with pytest.raises(ValueError):
                torch.ops.gb300_moe_router.fused_softmax_topk_bwd(
                    torch.empty(4, 2), torch.empty(0), False, torch.empty(4, 4),
                    torch.empty(4), torch.empty(4, 2, dtype=torch.int32), torch.empty(4, 2), False, 2)


def test_bench_per_group_norm_and_failed_eager_guard(monkeypatch):
    # #1085 [P1] #1 & [P2] #1: _fused_moe_forward matches GroupedMoE(norm_mode="per_group", route_bias!=0)
    # and LatentMoE(shared_gate!=None); bench_video never admits fast paths when eager fails.
    import types
    import torch.nn.functional as F
    import bench_infer_parity as bip
    from moe_bench.layers.moe_layers import GroupedMoE, LatentMoE

    def _cpu_presorted(xs, gate, w1, w2, route, act_name):
        offs = route["offs"].tolist()
        st = route["sorted_tok"].long()
        o = torch.empty((st.numel(), w2.shape[1]), dtype=xs.dtype, device=xs.device)
        prev = 0
        for ei, end in enumerate(offs):
            if end > prev:
                h = xs[st[prev:end]] @ w1[ei].t()
                a, b = h.chunk(2, dim=-1)
                h_act = F.silu(a) * b if act_name == "swiglu" else F.relu(a).square() * b
                o[prev:end] = h_act @ w2[ei].t()
            prev = end
        s, k = gate.shape
        return (o[route["inv"].long()].view(s, k, -1) * gate.to(xs.dtype).unsqueeze(-1)).sum(1)

    monkeypatch.setattr(bip, "_experts_presorted_act", _cpu_presorted)
    torch.manual_seed(0)
    for norm_mode in ("global", "per_group"):
        m = GroupedMoE(d_model=32, groups=4, experts_per_group=8, top_k=2, expert_ffn=16,
                       shared_ffn=16, norm_mode=norm_mode).eval()
        m.route_bias.copy_(torch.randn_like(m.route_bias) * 0.05)
        x = torch.randn(2, 7, 32)
        with torch.no_grad():
            y_stock = m(x)
            y_fused = types.MethodType(bip._fused_moe_forward, m)(x)
        torch.testing.assert_close(y_fused, y_stock, rtol=1e-4, atol=1e-5)

    ml = LatentMoE(d_model=32, latent_dim=16, num_experts=8, top_k=2, expert_ffn=16,
                   shared_ffn=16, shared_gate=True).eval()
    ml.route_bias.copy_(torch.randn_like(ml.route_bias) * 0.05)
    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        yl_stock = ml(x)
        yl_fused = types.MethodType(bip._fused_moe_forward, ml)(x)
    torch.testing.assert_close(yl_fused, yl_stock, rtol=1e-4, atol=1e-5)

    # Verify bench_video admission gate rejects fast paths if eager raises
    monkeypatch.setattr(bip, "VIDEO_TOKENS", {"tiny": 4})
    monkeypatch.setattr(bip, "D_VIDEO", 16)

    class _FakeBlock(torch.nn.Module):
        kind = "gmoe_g4"

        def forward(self, x, path):
            if path == "eager":
                raise RuntimeError("forced eager failure")
            return x

    class _FakeModel(torch.nn.Module):
        def __init__(self, arm):
            super().__init__()
            self.blocks = torch.nn.ModuleList([_FakeBlock()])

        def param_counts(self):
            return 1000, 100

        def forward(self, x, path):
            return self.blocks[0](x, path)

    monkeypatch.setattr(bip, "VideoFFNStack", _FakeModel)
    monkeypatch.setattr(bip, "_graph_ms", lambda fn, iters=30: (0.123, fn()))
    monkeypatch.setattr(torch, "device", lambda *a, **kw: pytest.MonkeyPatch.context())
    orig_randn = torch.randn
    monkeypatch.setattr(torch, "randn", lambda *a, **kw: orig_randn(*a, **{k: v for k, v in kw.items() if k != "device"}))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    args = types.SimpleNamespace(video_arms="gmoe_g4_n128")
    rows = bip.bench_video(args)
    assert len(rows) == 1
    assert "eager_error" in rows[0] and "fused_ms" in rows[0]
    assert "winning_path" not in rows[0] and "best_ms" not in rows[0]

    # #1116 [P2] #1: failure during o.detach().float().clone() must not leave stale *_ms without outs[path]
    class _BadClone:
        def detach(self):
            return self

        def float(self):
            return self

        def clone(self):
            raise RuntimeError("forced OOM on clone")

    monkeypatch.setattr(bip, "_graph_ms", lambda fn, iters=30: (0.123, _BadClone()))
    rows2 = bip.bench_video(args)
    assert len(rows2) == 1
    assert "eager_error" in rows2[0] and "eager_ms" not in rows2[0]
    assert "winning_path" not in rows2[0] and "best_ms" not in rows2[0]


@gpu
def test_counting_sort_capture_oob_zero_init_cuda():
    # #1085 [P1] #2 + #1116 [P1]: under CUDA-graph capture, OOB expert IDs are skipped, perm/sorted_* are
    # zero-initialized, and inv uses sentinel r so OOB slots never alias valid sorted row 0 in combine().
    for bad in (
        torch.tensor([[0, 1 << 32], [3, -5]], device="cuda", dtype=torch.int64),
        torch.tensor([[0, 999], [3, -1]], device="cuda", dtype=torch.int32),
    ):
        r = bad.numel()
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(st):
            # warmup kernel compilation with valid IDs outside capture
            frs.fused_counting_sort_route_meta(torch.zeros_like(bad), 8)
        torch.cuda.current_stream().wait_stream(st)
        with torch.cuda.graph(gph):
            outs = frs.fused_counting_sort_route_meta(bad, 8)
        gph.replay()
        torch.cuda.synchronize()
        perm, stok, sslot, inv, offs, counts = outs
        assert int(counts.sum()) == 2 and int(offs[-1]) == 2
        assert perm.tolist() == [0, 2, 0, 0]
        assert stok.tolist() == [0, 1, 0, 0]
        assert sslot.tolist() == [0, 0, 0, 0]
        assert inv.tolist() == [0, r, 1, r]
