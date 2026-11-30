"""GB300 (sm_103) GPU parity / gradcheck / adversarial / determinism / compile / spill tests for moe_sm103 ops.

Run:  gpu_lock.sh -- python -m pytest -q tests/test_gpu_kernels.py
"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from moe_bench.kernels import expert_ops  # noqa: E402
from moe_bench.kernels.expert_ops import expert_ffn, expert_swiglu  # noqa: E402
from moe_bench.kernels.reference import expert_ffn_reference, expert_swiglu_reference  # noqa: E402
from moe_bench.layers.moe_layers import GroupedMoE, LatentMoE  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
DEV = "cuda"


@pytest.fixture(autouse=True, params=["triton", "gmm"])
def backend(request):
    old = expert_ops.BACKEND
    expert_ops.BACKEND = request.param
    yield request.param
    expert_ops.BACKEND = old


def _problem(s, din, dout, f, e, k, dtype, seed=0, mode="rand", act=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(s, din, generator=g, dtype=torch.float64)
    if s == 0:
        idx = torch.zeros(0, k, dtype=torch.int32)
    elif mode == "one":      # every row -> experts 0..k-1 ; all others empty
        idx = (torch.zeros(s, k, dtype=torch.int32) + torch.arange(k, dtype=torch.int32))
    elif mode == "skew":     # zipf-ish skew, some experts empty
        p = 1.0 / torch.arange(1, e + 1, dtype=torch.float64) ** 1.5
        idx = torch.stack([torch.multinomial(p, k, replacement=False, generator=g) for _ in range(s)]).int()
    elif mode == "lastonly":  # only the last k experts used (empty leading groups)
        idx = (torch.zeros(s, k, dtype=torch.int32) + torch.arange(e - k, e, dtype=torch.int32))
    else:
        idx = torch.stack([torch.randperm(e, generator=g)[:k] for _ in range(s)]).int()
    gate = torch.rand(s, k, generator=g, dtype=torch.float64)
    w1 = torch.randn(e, (2 if act == 0 else 1) * f, din, generator=g, dtype=torch.float64) / math.sqrt(din)
    w2 = torch.randn(e, dout, f, generator=g, dtype=torch.float64) / math.sqrt(f)
    cast = lambda t: t.to(DEV, dtype)  # noqa: E731
    return cast(x), idx.to(DEV), gate.to(DEV, torch.float32 if dtype != torch.float64 else torch.float64), cast(w1), cast(w2)


def _run(fn, x, idx, gate, w1, w2, dout_seed=1):
    ts = [t.detach().clone().requires_grad_() for t in (x, gate, w1, w2)]
    y = fn(ts[0], idx, ts[1], ts[2], ts[3])
    gy = torch.randn(y.shape, generator=torch.Generator(device="cpu").manual_seed(dout_seed), dtype=torch.float64).to(y)
    y.backward(gy)
    return y, [t.grad for t in ts]


@pytest.mark.parametrize("act", [0, 1])
def test_gradcheck_fp64(act):
    x, idx, gate, w1, w2 = _problem(11, 8, 8, 8, 4, 2, torch.float64, mode="skew", act=act)
    for t in (x, gate, w1, w2):
        t.requires_grad_()
    assert torch.autograd.gradcheck(lambda a, b, c, d: expert_ffn(a, idx, b, c, d, act), (x, gate, w1, w2),
                                    eps=1e-6, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("act", [0, 1])
@pytest.mark.parametrize("mode", ["rand", "one", "skew", "lastonly"])
def test_fp32_parity_vs_reference(mode, act):
    x, idx, gate, w1, w2 = _problem(77, 24, 16, 40, 8, 3, torch.float32, mode=mode, act=act)
    y, g = _run(lambda *a_: expert_ffn(*a_, act), x, idx, gate, w1, w2)
    yr, gr = _run(lambda *a_: expert_ffn_reference(*a_, act), x, idx, gate, w1, w2)
    torch.testing.assert_close(y, yr, rtol=1e-4, atol=1e-5)
    for a, b in zip(g, gr):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


SHAPES = [
    # S,   Din, Dout, F,  E,  k,  mode
    (4096, 256, 256, 256, 128, 6, "rand"),     # GMoE tier-S style (d_sub=256)
    (1000, 128, 128, 192, 64, 8, "skew"),      # non-multiple-of-tile rows, skewed
    (513, 64, 64, 64, 32, 4, "one"),           # 28 empty experts
    (257, 128, 64, 96, 16, 2, "lastonly"),     # leading empty experts, Din != Dout
    (3, 64, 64, 64, 512, 24, "rand"),          # tiny S, huge E (mostly empty)
    (1, 32, 32, 32, 1, 1, "rand"),             # degenerate E=1, k=1
    (2048, 192, 192, 192, 1024, 32, "rand"),   # T128 LatentMoE a=4 (E=1024 > torch grouped_mm limit)
    (4096, 192, 192, 192, 1024, 8, "skew"),    # T128 GMoE G=4 flat experts
    (700, 96, 80, 320, 12, 3, "skew"),         # F > 256 -> N-chunked kernel path
]


@pytest.mark.parametrize("act", [0, 1])
@pytest.mark.parametrize("s,din,dout,f,e,k,mode", SHAPES)
def test_bf16_parity_vs_fp64_reference(s, din, dout, f, e, k, mode, backend, act):
    if e >= 1024 and backend == "gmm":
        pytest.skip("torch._grouped_mm: Can't process more than 1024 groups")
    x, idx, gate, w1, w2 = _problem(s, din, dout, f, e, k, torch.bfloat16, mode=mode, act=act)
    y, g = _run(lambda *a_: expert_ffn(*a_, act), x, idx, gate, w1, w2)
    # fp64 reference evaluated on the same bf16-rounded inputs
    x64, g64, w164, w264 = (t.double() for t in (x, gate, w1, w2))
    yr, gr = _run(lambda *a_: expert_ffn_reference(*a_, act), x64, idx, g64, w164, w264)
    assert torch.isfinite(y).all()
    assert _rel(y, yr) < 1.5e-2, _rel(y, yr)
    for name, a, b in zip(("dx", "dgate", "dw1", "dw2"), g, gr):
        assert a.shape == b.shape and a.dtype == (torch.float32 if name == "dgate" else torch.bfloat16)
        assert torch.isfinite(a).all(), name
        assert _rel(a, b) < 2e-2, (name, _rel(a, b))


def test_empty_expert_weight_grads_are_exact_zero():
    x, idx, gate, w1, w2 = _problem(300, 64, 64, 64, 16, 2, torch.bfloat16, mode="one")
    _, (dx, dg, dw1, dw2) = _run(expert_swiglu, x, idx, gate, w1, w2)
    used = torch.zeros(16, dtype=torch.bool, device=DEV)
    used[idx.long().view(-1)] = True
    assert (dw1[~used] == 0).all() and (dw2[~used] == 0).all()


def test_zero_rows():
    x, idx, gate, w1, w2 = _problem(0, 64, 64, 64, 8, 2, torch.bfloat16)
    y, (dx, dg, dw1, dw2) = _run(expert_swiglu, x, idx, gate, w1, w2)
    assert y.shape == (0, 64) and dx.shape == (0, 64) and (dw1 == 0).all() and (dw2 == 0).all()


def test_bitwise_determinism():
    x, idx, gate, w1, w2 = _problem(2048, 128, 128, 128, 64, 6, torch.bfloat16, mode="skew")
    y1, g1 = _run(expert_swiglu, x, idx, gate, w1, w2)
    y2, g2 = _run(expert_swiglu, x, idx, gate, w1, w2)
    assert torch.equal(y1, y2)
    for a, b in zip(g1, g2):
        assert torch.equal(a, b)


def test_autocast_path():
    x, idx, gate, w1, w2 = _problem(256, 64, 64, 64, 8, 2, torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = expert_swiglu(x, idx, gate, w1, w2)
    assert y.dtype == torch.bfloat16


def test_torch_compile_fullgraph():
    x, idx, gate, w1, w2 = _problem(512, 64, 64, 64, 8, 2, torch.bfloat16)
    f = torch.compile(lambda a, i, b, c, d: expert_swiglu(a, i, b, c, d), fullgraph=True)
    y, g = _run(f, x, idx, gate, w1, w2)
    yr, gr = _run(expert_swiglu, x, idx, gate, w1, w2)
    assert torch.equal(y, yr)
    for a, b in zip(g, gr):
        assert torch.equal(a, b)


@pytest.mark.parametrize("cls", ["latent", "gmoe"])
def test_module_bf16_vs_fp64(cls):
    torch.manual_seed(0)
    if cls == "latent":
        m = LatentMoE(256, 64, 64, 8, 64, shared_ffn=128)
    else:
        m = GroupedMoE(256, 4, 16, 2, 64, shared_ffn=128)
    m = m.to(DEV)
    x = torch.randn(4, 128, 256, device=DEV)
    import copy
    m64 = copy.deepcopy(m).double()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = m(x)
    y64 = m64(x.double())
    # routing can differ for near-ties under bf16; compare with loose relative norm
    assert _rel(y.float(), y64) < 5e-2


def test_triton_kernels_zero_spills():
    """Compile every Triton specialization used above and audit spills / shared memory."""
    shapes = [(1024, 128, 32, 4, 256), (256, 768, 256, 8, 192), (300, 96, 12, 3, 320)]
    if expert_ops.BACKEND == "triton":  # E=1024 exceeds torch._grouped_mm's group limit
        shapes += [(512, 192, 1024, 8, 192), (256, 192, 1024, 32, 192)]
    for (s_, d_, e_, k_, f_) in shapes:
        for act in (0, 1):
            x, idx, gate, w1, w2 = _problem(s_, d_, d_, f_, e_, k_, torch.bfloat16, act=act)
            _run(lambda *a_: expert_ffn(*a_, act), x, idx, gate, w1, w2)
    xd, idd, gd, w1d, w2d = _problem(64, 16, 16, 16, 4, 2, torch.float64)
    _run(expert_swiglu, xd, idd, gd, w1d, w2d)
    n = 0
    from moe_bench.kernels import topk_select as tks
    from moe_bench.kernels import triton_fullf as tf
    from moe_bench.kernels import triton_grouped as tg
    tks.topk_select(torch.rand(300, 1024, device=DEV), 32)
    tks.topk_select(torch.rand(300 * 4, 256, device=DEV), 8, torch.zeros(4, 256, device=DEV), 4)
    kerns = [expert_ops._combine_kernel, tks._topk_select_kernel, tg._tile_map_kernel]
    kerns += [expert_ops._act_fwd_kernel, expert_ops._act_bwd_kernel] if expert_ops.BACKEND == "gmm" else \
        [tg._gather_fc1_swiglu_kernel, tg._gather_dau_dswiglu_kernel, tg._grouped_rows_kernel, tg._wgrad_kernel,
         tf._fc1_full_kernel, tf._dau_full_kernel]
    import triton
    best = {}
    for kern in kerns:
        if isinstance(kern, triton.runtime.Autotuner):
            best[kern.fn.fn.__name__] = [str(c) for c in kern.cache.values()]
            kern = kern.fn
        for dev_cache in kern.device_caches.values():
            for ck in dev_cache[0].values():
                ck._init_handles()
                n += 1
                assert ck.n_spills == 0, (kern.fn.__name__, ck.n_spills)
                assert ck.metadata.shared <= 99 * 1024, (kern.fn.__name__, ck.metadata.shared)
                print(kern.fn.__name__, "spills", ck.n_spills, "regs", ck.n_regs, "smem", ck.metadata.shared)
    print("autotune picks:", best)
    assert n >= 3


@pytest.mark.parametrize("s_,n,k,g", [(1000, 256, 8, 4), (777, 1024, 32, 1), (64, 192, 6, 2), (5, 8, 8, 1), (0, 64, 4, 1)])
def test_topk_select_matches_torch(s_, n, k, g, backend):
    from moe_bench.kernels.topk_select import topk_select
    torch.manual_seed(0)
    # unique scores per row (torch.rand has 2^-24 granularity -> ties at N=1024; tie order is tested separately)
    sc = (torch.argsort(torch.rand(s_ * g, n, device=DEV), dim=-1).float() + 1.0) / n
    b = (torch.argsort(torch.rand(g, n, device=DEV), dim=-1).float()) / (n * n * 4)  # never creates new ties
    for bias in (None, b):
        idx = topk_select(sc, k, bias, g)
        ref = sc if bias is None else (sc.view(-1, g, n) + b.view(1, g, n)).view(-1, n)
        r = torch.topk(ref, k, -1, sorted=True).indices.int()
        assert torch.equal(idx, r)


def test_topk_select_ties_lowest_index(backend):
    from moe_bench.kernels.topk_select import topk_select
    sc = torch.zeros(3, 16, device=DEV)
    sc[:, 5] = 1.0
    idx = topk_select(sc, 4)
    assert idx.tolist() == [[5, 0, 1, 2]] * 3


@pytest.mark.parametrize("mode", ["rand", "one", "skew", "lastonly"])
@pytest.mark.parametrize("r,e", [(1000, 8), (1, 1), (0, 4), (70000, 1024), (300, 4096)])
def test_tile_map_kernel_matches_torch(r, e, mode, backend):
    from moe_bench.kernels import triton_grouped as tg
    g = torch.Generator(device="cpu").manual_seed(r + e)
    if mode == "one":
        counts = torch.zeros(e, dtype=torch.int64); counts[0] = r
    elif mode == "lastonly":
        counts = torch.zeros(e, dtype=torch.int64); counts[-1] = r
    else:
        w = torch.rand(e, generator=g) ** (4 if mode == "skew" else 1)
        counts = torch.distributions.Multinomial(r, w / w.sum()).sample().long() if r else torch.zeros(e).long()
    offs = torch.cumsum(counts, 0).to(torch.int32).to(DEV)
    te, ts = tg.build_tile_map(offs, r, 128)
    te2, ts2 = tg.build_tile_map_torch(offs, r, 128)
    assert torch.equal(te, te2) and torch.equal(ts[te >= 0], ts2[te2 >= 0])


def test_topk_select_nonfinite_distinct_ids(backend):
    from moe_bench.kernels.topk_select import topk_select
    sc = torch.tensor([[0.5, float("nan"), 0.1, float("-inf")], [float("nan")] * 4], device=DEV)
    b = torch.tensor([[0.0, 0.0, float("-inf"), 0.0]], device=DEV)
    for bias in (None, b):
        idx = topk_select(sc, 4, bias, 1)
        for row in idx.tolist():
            assert sorted(row) == [0, 1, 2, 3], row  # always k distinct experts
    assert topk_select(sc, 4)[0, 0].item() == 0


@pytest.mark.parametrize("act", [0, 1])
def test_gate_zero_huge_dy_no_nan(act, backend):
    """gate=0 rows must contribute exact zeros even if dY@W2 overflows fp32 (Astra #1049 P1-4)."""
    x, idx, gate, w1, w2 = _problem(64, 64, 64, 64, 8, 2, torch.bfloat16, act=act)
    gate = torch.zeros_like(gate)
    w2 = (w2 * 2.0 ** 60).to(torch.bfloat16)
    ts = [t.detach().clone().requires_grad_() for t in (x, gate, w1, w2)]
    y = expert_ffn(ts[0], idx, ts[1], ts[2], ts[3], act)
    y.backward(torch.full_like(y, 2.0 ** 100))
    assert torch.isfinite(ts[0].grad).all() and (ts[0].grad == 0).all()
    assert torch.isfinite(ts[2].grad).all() and (ts[2].grad == 0).all()
    assert torch.isfinite(ts[3].grad).all() and (ts[3].grad == 0).all()  # dW2: gate=0 rows dropped (Astra #1174)


@pytest.mark.parametrize("act", [0, 1])
def test_zero_activation_huge_dy_no_nan(act, backend):
    """x=0 -> A=0 with dY@W2 = inf: every zero-factor product is exact 0 (Astra #1174 delegated P1)."""
    x, idx, gate, w1, w2 = _problem(64, 64, 64, 64, 8, 2, torch.bfloat16, act=act)
    x = torch.zeros_like(x)
    gate = gate + 0.1
    w2 = (w2 * 2.0 ** 60).to(torch.bfloat16)
    ts = [t.detach().clone().requires_grad_() for t in (x, gate, w1, w2)]
    y = expert_ffn(ts[0], idx, ts[1], ts[2], ts[3], act)
    assert (y == 0).all()
    y.backward(torch.full_like(y, 2.0 ** 80))
    for i in range(4):
        assert torch.isfinite(ts[i].grad).all() and (ts[i].grad == 0).all(), i


def test_tile_map_partial_route_all_slots_defined(backend):
    from moe_bench.kernels import triton_grouped as tg
    offs = torch.tensor([1, 1], device=DEV, dtype=torch.int32)  # only 1 of r=513 rows routed
    te, ts = tg.build_tile_map(offs, 513, 128)
    assert te.numel() == 7 and int((te >= 0).sum()) == 1 and bool(((te == -1) | (te == 0)).all())


@pytest.mark.parametrize("act", [0, 1])
def test_zero_expert_sentinel(act, backend):
    """idx == E marks a zero-FLOP 'zero expert' slot: contributes 0, gets 0 gate grad (MoE++ / A2 arms)."""
    x, idx, gate, w1, w2 = _problem(300, 64, 64, 64, 8, 3, torch.bfloat16, mode="skew", act=act)
    g = torch.Generator(device="cpu").manual_seed(7)
    sent = (torch.rand(idx.shape, generator=g) < 0.3).to(DEV)
    idx_s = torch.where(sent, torch.full_like(idx, 8), idx)
    y, gr = _run(lambda *a_: expert_ffn(*a_, act), x, idx_s, gate, w1, w2)
    # reference: same computation with sentinel gates forced to 0 on a real expert id
    gate0 = torch.where(sent, torch.zeros_like(gate), gate)
    idx0 = torch.where(sent, torch.zeros_like(idx), idx)
    x64, g64, w164, w264 = (t.double() for t in (x, gate0, w1, w2))
    yr, grr = _run(lambda *a_: expert_ffn_reference(*a_, act), x64, idx0, g64, w164, w264)
    assert torch.isfinite(y).all() and _rel(y, yr) < 1.5e-2
    assert (gr[1][sent] == 0).all() and torch.isfinite(gr[1]).all()
    assert _rel(gr[0], grr[0]) < 2e-2 and _rel(gr[2], grr[2]) < 2e-2 and _rel(gr[3], grr[3]) < 2e-2
    yall, gall = _run(lambda *a_: expert_ffn(*a_, act), x, torch.full_like(idx, 8), gate, w1, w2)
    assert (yall == 0).all() and (gall[0] == 0).all() and (gall[2] == 0).all()
    assert (gall[1] == 0).all() and (gall[3] == 0).all()
