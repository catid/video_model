"""Tests for ``moe_bench/kernels/blackwell_fp8_nvfp4_moe.py`` (fused BF16 / MXFP8 / W4A8 routed-expert FFN).

CPU:  CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_blackwell_fp8_nvfp4_moe.py
GPU:  gpu_lock.sh -- python -m pytest -q tests/test_blackwell_fp8_nvfp4_moe.py
"""
import inspect
import math
import os
import sys

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from moe_bench.kernels import blackwell_fp8_nvfp4_moe as bw  # noqa: E402
from moe_bench.kernels.expert_ops import expert_ffn  # noqa: E402
from moe_bench.kernels.reference import expert_ffn_reference  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
_GPU = pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
DEV = "cuda"


def _problem(s, din, dout, f, e, k, dtype, seed=0, mode="rand", act=1, device=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(s, din, generator=g, dtype=torch.float64)
    if s == 0:
        idx = torch.zeros(0, k, dtype=torch.int32)
    elif mode == "one":
        idx = torch.zeros(s, k, dtype=torch.int32) + torch.arange(k, dtype=torch.int32)
    elif mode == "skew":
        p = 1.0 / torch.arange(1, e + 1, dtype=torch.float64) ** 1.5
        idx = torch.stack([torch.multinomial(p, k, replacement=False, generator=g) for _ in range(s)]).int()
    elif mode == "lastonly":
        idx = torch.zeros(s, k, dtype=torch.int32) + torch.arange(e - k, e, dtype=torch.int32)
    elif mode == "grouped":  # GMoE layout: row r belongs to group r % G, picks k of its N' = E / G experts
        groups = 4
        n = e // groups
        loc = torch.stack([torch.randperm(n, generator=g)[:k] for _ in range(s)])
        idx = (loc + (torch.arange(s) % groups).view(-1, 1) * n).int()
    else:
        idx = torch.stack([torch.randperm(e, generator=g)[:k] for _ in range(s)]).int()
    gate = torch.rand(s, k, generator=g, dtype=torch.float64)
    w1 = torch.randn(e, (2 if act == 0 else 1) * f, din, generator=g, dtype=torch.float64) / math.sqrt(din)
    w2 = torch.randn(e, dout, f, generator=g, dtype=torch.float64) / math.sqrt(f)
    dev = device or (DEV if HAS_CUDA else "cpu")
    cast = lambda t: t.to(dev, dtype)  # noqa: E731
    gdt = torch.float64 if dtype == torch.float64 else torch.float32
    return cast(x), idx.to(dev), gate.to(dev, gdt), cast(w1), cast(w2)


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def _run(fn, x, idx, gate, w1, w2, seed=1):
    ts = [t.detach().clone().requires_grad_() for t in (x, gate, w1, w2)]
    y = fn(ts[0], idx, ts[1], ts[2], ts[3])
    gy = torch.randn(y.shape, generator=torch.Generator(device="cpu").manual_seed(seed), dtype=torch.float64).to(y)
    y.backward(gy)
    return y, [t.grad for t in ts]


# =====================================================================================================
# CPU
# =====================================================================================================


def test_static_hygiene_and_registration():
    src = inspect.getsource(bw)
    for bad in ("QuACK", "_scaled_grouped_mm", "atomic_add", "torch.library._defs", "bincount", ".item()"):
        assert bad not in src, bad
    assert 'torch.library.Library(NS, "IMPL")' in src
    assert hasattr(torch.ops.moe_sm103_bw, "fused_expert_ffn_fwd")
    assert hasattr(torch.ops.moe_sm103_bw, "fused_expert_ffn_bwd")
    assert hasattr(torch.ops.moe_sm103_bw, "fused_expert_ffn_q_fwd")


def test_mxfp8_quantizer_roundtrip_and_edges():
    g = torch.Generator().manual_seed(3)
    w = torch.randn(3, 40, 256, generator=g) * torch.logspace(-4, 3, 256)
    q, s = bw.quantize_mxfp8(w)
    assert q.dtype == torch.float8_e4m3fn and s.dtype == torch.uint8 and s.shape == (3, 40, 8)
    deq = bw.dequantize_mxfp8(q, s)
    blk = w.unflatten(-1, (8, 32))
    err = (deq.unflatten(-1, (8, 32)) - blk).abs().amax(-1) / blk.abs().amax(-1)
    assert err.max().item() <= 2 ** -3 + 1e-6  # e4m3 half-ULP at the top binade, no clipping
    assert q.float().abs().max().item() <= 448.0
    z, zs = bw.quantize_mxfp8(torch.zeros(2, 64))
    assert (bw.dequantize_mxfp8(z, zs) == 0).all()
    assert (z.view(torch.uint8) == 0).all()  # canonical +0 (CroissAttn F8)
    # bit-exact ceil scale: amax == 448 * 2^k -> exponent exactly k (no log2 rounding), amax just above -> k + 1
    for kexp in (-20, 0, 3):
        blk = torch.zeros(1, 32)
        blk[0, 5] = 448.0 * 2.0 ** kexp
        assert int(bw.quantize_mxfp8(blk)[1]) == 127 + kexp
        blk[0, 5] = torch.nextafter(blk[0, 5], torch.tensor(1e30))
        assert int(bw.quantize_mxfp8(blk)[1]) == 128 + kexp
    blk4 = torch.full((1, 32), -0.1)
    blk4[0, 0] = 6.0  # scale 2^0 -> every -0.1 rounds to zero and must be encoded as +0 (code 0x0, never 0x8)
    zq4, _ = bw.quantize_mxfp4(blk4)
    nib = torch.stack([zq4 & 0xF, zq4 >> 4], -1).flatten()
    assert int(nib[0]) == 7 and (nib[1:] == 0).all()


def test_quantizer_edge_semantics_rne_negzero_subnormal_nan():
    # MXFP8: negative values that RNE-round to zero must be +0 (0x00), never 0x80
    blk = torch.zeros(1, 32)
    blk[0, 0], blk[0, 1], blk[0, 2] = 448.0, -0.0, -(2.0 ** -12)
    q, s = bw.quantize_mxfp8(blk)
    assert int(s) == 127 and (q.view(torch.uint8)[0, 1:] == 0).all()
    # subnormal amax: amax = 448 * 2^-127 needs scale 2^-127 (byte 0) so 2^-136 survives
    sub = torch.zeros(1, 32)
    sub[0, 0] = 448.0 * 2.0 ** -127
    assert int(bw.quantize_mxfp8(sub)[1]) == 0
    # MXFP4 RNE: ties go to the even code: 0.25->0, 0.75->1.0, 1.25->1.0, 1.75->2.0, 2.5->2.0, 3.5->4.0, 5->4.0
    ties = torch.tensor([6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] + [0.0] * 24).view(1, 32)
    deq = bw.dequantize_mxfp4(*bw.quantize_mxfp4(ties))
    assert deq[0, :8].tolist() == [6.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]
    # non-finite block -> reserved e8m0 255 (NaN) in both quantizers; finite neighbours' blocks unaffected
    bad = torch.ones(1, 64)
    bad[0, 3] = float("nan")
    bad[0, 40] = float("inf")
    for qf, dq in ((bw.quantize_mxfp8, bw.dequantize_mxfp8), (bw.quantize_mxfp4, bw.dequantize_mxfp4)):
        bq, bs = qf(bad)
        assert bs.tolist() == [[255, 255]]
        assert torch.isnan(dq(bq, bs)).all()
        good = bad.clone()
        good[0, 40] = 1.0
        gq, gs = qf(good)
        assert int(gs[0, 0]) == 255 and int(gs[0, 1]) != 255 and torch.equal(dq(gq, gs)[0, 32:], good[0, 32:])


def test_mxfp4_quantizer_exact_on_grid_and_roundtrip():
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    w = torch.cat([grid, -grid, grid, -grid]).view(1, 32)  # amax 6 -> e8m0 scale 2^0, every value on grid
    q, s = bw.quantize_mxfp4(w)
    assert q.shape == (1, 16) and s.shape == (1, 1) and s.item() == 127
    assert torch.equal(bw.dequantize_mxfp4(q, s), w)
    assert torch.equal(bw.dequantize_mxfp4(*bw.quantize_mxfp4(w * 8.0)), w * 8.0)  # pure power-of-2 rescale
    g = torch.Generator().manual_seed(4)
    w = torch.randn(5, 64, 192, generator=g)
    deq = bw.dequantize_mxfp4(*bw.quantize_mxfp4(w))
    assert _rel(deq, w) < 0.12


def test_fake_tensor_shapes_non_aliasing():
    with FakeTensorMode():
        x = torch.empty(10, 64, dtype=torch.bfloat16)
        idx = torch.empty(10, 3, dtype=torch.int32)
        gate = torch.empty(10, 3)
        w1 = torch.empty(8, 96, 64, dtype=torch.bfloat16)
        w2 = torch.empty(8, 32, 96, dtype=torch.bfloat16)
        out, perm, inv, offs = torch.ops.moe_sm103_bw.fused_expert_ffn_fwd(x, idx, gate, w1, w2, 1, 1)
        assert out.shape == (10, 32) and perm.shape == (30,) and perm.dtype == torch.int64
        assert inv.dtype == torch.int32 and offs.shape == (8,)
        assert out.untyped_storage() is not x.untyped_storage()
        w1q = torch.empty(8, 96, 64, dtype=torch.float8_e4m3fn)
        w1s = torch.empty(8, 96, 2, dtype=torch.uint8)
        w2q = torch.empty(8, 32, 96, dtype=torch.float8_e4m3fn)
        w2s = torch.empty(8, 32, 3, dtype=torch.uint8)
        y = torch.ops.moe_sm103_bw.fused_expert_ffn_q_fwd(x, idx, gate, w1q, w1s, w2q, w2s, 96, 1, 1)
        assert y.shape == (10, 32)


@pytest.mark.parametrize("act", [0, 1])
def test_cpu_fallback_matches_reference(act):
    x, idx, gate, w1, w2 = _problem(17, 64, 32, 64, 6, 2, torch.float64, act=act, device="cpu")
    torch.testing.assert_close(bw.fused_expert_ffn(x, idx, gate, w1, w2, act, "mxfp8"),
                               expert_ffn_reference(x, idx, gate, w1, w2, act))


# =====================================================================================================
# GPU (GB300 sm_103)
# =====================================================================================================

SHAPES = [
    # S,     Din, Dout, F,   E,    k,  mode,      act
    (4112, 256, 256, 256, 512, 12, "grouped", 1),   # CorrGDN2-128M GMoE-G4 ReLU^2, one 512^2 frame (4 x 1028)
    (8192, 192, 192, 192, 1024, 8, "grouped", 0),   # T128 GMoE-G4 SwiGLU (E = 1024 > torch grouped_mm limit)
    (2048, 192, 192, 192, 1024, 32, "rand", 0),     # T128 LatentMoE-a4 (top-32 of 1024)
    (1000, 128, 128, 192, 64, 8, "skew", 1),        # ragged tiles, skewed load, empty experts
    (513, 64, 64, 64, 32, 4, "one", 0),             # 28 empty experts
    (257, 128, 64, 96, 16, 2, "lastonly", 1),       # leading empty experts, Din != Dout, F % 64 != 0
    (3, 64, 64, 64, 512, 24, "rand", 1),            # tiny S, huge E
    (1, 32, 32, 32, 1, 1, "rand", 0),               # degenerate
]


@_GPU
@pytest.mark.parametrize("s,din,dout,f,e,k,mode,act", SHAPES)
def test_bf16_fused_forward_vs_fp64_reference(s, din, dout, f, e, k, mode, act):
    x, idx, gate, w1, w2 = _problem(s, din, dout, f, e, k, torch.bfloat16, mode=mode, act=act)
    y = bw.fused_expert_ffn(x, idx, gate, w1, w2, act, "bf16")
    yr = expert_ffn_reference(x.double(), idx, gate.double(), w1.double(), w2.double(), act)
    y_unfused = expert_ffn(x, idx, gate, w1, w2, act)
    assert y.dtype == torch.bfloat16 and torch.isfinite(y).all()
    assert _rel(y, yr) < 1.5e-2
    assert _rel(y, y_unfused) < 1e-2


@_GPU
@pytest.mark.parametrize("wfmt", ["mxfp8", "w4a8"])
@pytest.mark.parametrize("s,din,dout,f,e,k,mode,act", SHAPES[:6])
def test_quantized_fused_forward_vs_reference(s, din, dout, f, e, k, mode, act, wfmt):
    x, idx, gate, w1, w2 = _problem(s, din, dout, f, e, k, torch.bfloat16, mode=mode, act=act)
    y = bw.fused_expert_ffn(x, idx, gate, w1, w2, act, wfmt)
    w = bw.WFMTS[wfmt]
    w1q, w1s, w2q, w2s = bw.quantize_expert_weights(w1, w2, w)
    deq = bw.dequantize_mxfp8 if w == bw.WFMT_MXFP8 else bw.dequantize_mxfp4
    w1d, w2d = deq(w1q, w1s).double(), deq(w2q, w2s).double()
    y_wq = expert_ffn_reference(x.double(), idx, gate.double(), w1d, w2d, act)       # weight-quant only
    y_ref = expert_ffn_reference(x.double(), idx, gate.double(), w1.double(), w2.double(), act)
    assert torch.isfinite(y).all()
    # remaining error = in-register MXFP8 activation quantization of X and A
    assert _rel(y, y_wq) < 6e-2, _rel(y, y_wq)
    assert _rel(y, y_ref) < (7e-2 if w == bw.WFMT_MXFP8 else 0.25), _rel(y, y_ref)


@_GPU
@pytest.mark.parametrize("act", [0, 1])
def test_bf16_training_backward_bitwise_equals_unfused(act):
    x, idx, gate, w1, w2 = _problem(1500, 256, 256, 256, 64, 6, torch.bfloat16, mode="skew", act=act)
    y, g = _run(lambda *a: bw.fused_expert_ffn(*a, act, "bf16"), x, idx, gate, w1, w2)
    yr, gr = _run(lambda *a: expert_ffn(*a, act), x, idx, gate, w1, w2)
    for name, a, b in zip(("dx", "dgate", "dw1", "dw2"), g, gr):
        assert a.dtype == b.dtype and torch.equal(a, b), name


def _ste(t, q):
    return t + (q - t).detach()


def _quantized_ste_reference(x, idx, gate, w1, w2, act, wfmt):
    """FP64 emulation of the quantized forward with straight-through quantizers (CroissAttn F1/F2 target)."""
    w = bw.WFMTS[wfmt]
    deq_w = (lambda t: bw.dequantize_mxfp8(*bw.quantize_mxfp8(t))) if w == bw.WFMT_MXFP8 else \
        (lambda t: bw.dequantize_mxfp4(*bw.quantize_mxfp4(t)))
    xq = _ste(x, bw.dequantize_mxfp8(*bw.quantize_mxfp8(x.detach())).to(x.dtype))
    w1q = _ste(w1, deq_w(w1.detach()).to(w1.dtype))
    w2q = _ste(w2, deq_w(w2.detach()).to(w2.dtype))
    s, k = idx.shape
    out = x.new_zeros(s, w2.shape[1])
    flat = idx.reshape(-1).long()
    rows = torch.arange(s, device=x.device).repeat_interleave(k)
    gflat = gate.reshape(-1)
    for ex in range(w1.shape[0]):
        m = flat == ex
        if not bool(m.any()):
            continue
        r = rows[m]
        hh = xq[r] @ w1q[ex].t()
        hh = _ste(hh, hh.detach().to(torch.bfloat16).to(hh.dtype))
        if act == 0:
            f = hh.shape[1] // 2
            a = torch.nn.functional.silu(hh[:, :f]) * hh[:, f:]
        else:
            a = torch.relu(hh).square()
        aq = _ste(a, bw.dequantize_mxfp8(*bw.quantize_mxfp8(a.detach().float())).to(a.dtype))
        o = aq @ w2q[ex].t()
        o = _ste(o, o.detach().to(torch.bfloat16).to(o.dtype))  # forward stores the expert output in BF16
        out = out.index_add(0, r, o * gflat[m].unsqueeze(-1))
    return out


@_GPU
@pytest.mark.parametrize("wfmt", ["mxfp8", "w4a8"])
@pytest.mark.parametrize("act", [0, 1])
def test_quantized_backward_matches_fp64_ste_reference(wfmt, act):
    """F1/F2 regression: the MXFP8/W4A8 backward must differentiate the quantized forward (not a BF16 one)."""
    x, idx, gate, w1, w2 = _problem(1200, 128, 128, 128, 32, 4, torch.bfloat16, mode="skew", act=act)
    y, g = _run(lambda *a: bw.fused_expert_ffn(*a, act, wfmt), x, idx, gate, w1, w2)
    x64, g64, w164, w264 = (t.double() for t in (x, gate, w1, w2))
    yr, gr = _run(lambda *a: _quantized_ste_reference(*a, act, wfmt), x64, idx, g64, w164, w264)
    _, gb = _run(lambda *a: expert_ffn(*a, act), x, idx, gate, w1, w2)  # BF16-model gradients (old behaviour)
    assert _rel(y, yr) < 1e-2, _rel(y, yr)
    for name, a, b, c in zip(("dx", "dgate", "dw1", "dw2"), g, gr, gb):
        assert torch.isfinite(a).all(), name
        assert _rel(a, b) < 2e-2, (name, _rel(a, b))
    # router gradient must see the quantized expert outputs e_q (D* consistency): strictly closer than BF16 grads
    assert _rel(g[1], gr[1]) < 0.5 * _rel(gb[1], gr[1]), (_rel(g[1], gr[1]), _rel(gb[1], gr[1]))


@_GPU
@pytest.mark.parametrize("wfmt", ["mxfp8", "w4a8"])
def test_emit_replay_reproduces_forward(wfmt):
    """EMIT payloads (H, A_q) times W2_q must reproduce the fused forward output (same instruction stream)."""
    x, idx, gate, w1, w2 = _problem(700, 128, 128, 192, 16, 4, torch.bfloat16, act=1)
    w = bw.WFMTS[wfmt]
    w1q, w1s, w2q, w2s = bw.quantize_expert_weights(w1, w2, w)
    perm, inv, offs = bw.route_meta(idx, 16)
    src = perm // 4
    o = bw.fused_expert_ffn_rows(x, src, offs, w1q, w1s, w2q, w2s, 192, 1, w)
    h, aqd = bw.fused_expert_ffn_emit(x, src, offs, w1q, w1s, w2q, w2s, 192, 1, w)
    h2, aqd2 = bw.fused_expert_ffn_emit(x, src, offs, w1q, w1s, w2q, w2s, 192, 1, w)
    assert torch.equal(h, h2) and torch.equal(aqd, aqd2)
    # A_q must be exactly the MXFP8 quantization of act(H) (bit-exact torch twin of the in-register quantizer)
    a_ref = torch.relu(h.float()).square()
    assert torch.equal(aqd.float(), bw.dequantize_mxfp8(*bw.quantize_mxfp8(a_ref)))
    deq = bw.dequantize_mxfp8 if w == bw.WFMT_MXFP8 else bw.dequantize_mxfp4
    w2d = deq(w2q, w2s)
    e_of_row = torch.searchsorted(offs.long(), torch.arange(src.numel(), device=offs.device), right=True)
    o_ref = torch.einsum("rf,rof->ro", aqd.float(), w2d[e_of_row])
    assert _rel(o, o_ref) < 5e-3, _rel(o, o_ref)


@_GPU
def test_fp64_gradcheck_exact_path():
    x, idx, gate, w1, w2 = _problem(11, 32, 32, 32, 4, 2, torch.float64, mode="skew", act=1)
    for t in (x, gate, w1, w2):
        t.requires_grad_()
    assert torch.autograd.gradcheck(lambda a, b, c, d: bw.fused_expert_ffn(a, idx, b, c, d, 1, "mxfp8"),
                                    (x, gate, w1, w2), eps=1e-6, atol=1e-5, rtol=1e-4)


@_GPU
def test_zero_rows_and_empty_experts():
    x, idx, gate, w1, w2 = _problem(0, 64, 64, 64, 8, 2, torch.bfloat16)
    for wfmt in ("bf16", "mxfp8", "w4a8"):
        y, (dx, dg, dw1, dw2) = _run(lambda *a: bw.fused_expert_ffn(*a, 1, wfmt), x, idx, gate, w1, w2)
        assert y.shape == (0, 64) and dx.shape == (0, 64) and (dw1 == 0).all() and (dw2 == 0).all()


@_GPU
@pytest.mark.parametrize("wfmt", ["bf16", "mxfp8", "w4a8"])
def test_bitwise_determinism(wfmt):
    x, idx, gate, w1, w2 = _problem(2048, 256, 256, 256, 64, 6, torch.bfloat16, mode="skew")
    ys = [bw.fused_expert_ffn(x, idx, gate, w1, w2, 1, wfmt) for _ in range(3)]
    assert torch.equal(ys[0], ys[1]) and torch.equal(ys[0], ys[2])


@_GPU
def test_autocast_fp32_inputs_and_fp64_preserved():
    x, idx, gate, w1, w2 = _problem(256, 64, 64, 64, 8, 2, torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = bw.fused_expert_ffn(x, idx, gate, w1, w2, 1, "mxfp8")
    assert y.dtype == torch.bfloat16
    x64, idx64, g64, w164, w264 = _problem(64, 32, 32, 32, 4, 2, torch.float64)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y64 = bw.fused_expert_ffn(x64, idx64, g64, w164, w264, 1, "bf16")
    assert y64.dtype == torch.float64
    torch.testing.assert_close(y64, expert_ffn_reference(x64, idx64, g64, w164, w264, 1))


@_GPU
@pytest.mark.parametrize("wfmt", ["bf16", "mxfp8"])
def test_torch_compile_fullgraph(wfmt):
    x, idx, gate, w1, w2 = _problem(512, 128, 128, 128, 16, 2, torch.bfloat16)
    f = torch.compile(lambda a, i, b, c, d: bw.fused_expert_ffn(a, i, b, c, d, 1, wfmt), fullgraph=True)
    y, g = _run(f, x, idx, gate, w1, w2)
    yr, gr = _run(lambda a, i, b, c, d: bw.fused_expert_ffn(a, i, b, c, d, 1, wfmt), x, idx, gate, w1, w2)
    assert torch.equal(y, yr)
    for a, b in zip(g, gr):
        assert torch.equal(a, b)


@_GPU
def test_expert_weight_cache_reuse_and_refresh():
    x, idx, gate, w1, w2 = _problem(1028, 256, 256, 256, 64, 12, torch.bfloat16)
    cache = bw.ExpertWeightCache("w4a8", "relu2")
    y1 = cache(x, idx, gate, w1, w2)
    q_first = cache._q
    y2 = cache(x, idx, gate, w1, w2)
    assert cache._q is q_first and torch.equal(y1, y2)
    torch.testing.assert_close(y1, bw.fused_expert_ffn(x, idx, gate, w1, w2, 1, "w4a8"), rtol=0, atol=0)
    # W4A8 ReLU^2 256x256 expert = 2*256*256*(0.5 + 1/32) bytes = 68 KiB
    assert cache.weight_bytes() == 64 * 2 * 256 * 256 * 17 // 32
    with torch.no_grad():
        w1.mul_(2.0)
    cache(x, idx, gate, w1, w2)
    assert cache._q is not q_first


@_GPU
def test_zero_spills_and_smem_cap():
    for wfmt in (0, 1, 2):
        for act in (0, 1):
            for (din, dout, f) in ((256, 256, 256), (192, 192, 192), (128, 64, 96), (32, 129, 32)):
                x, idx, gate, w1, w2 = _problem(300, din, dout, f, 16, 4, torch.bfloat16, act=act)
                bw.fused_expert_ffn(x, idx, gate, w1, w2, act, wfmt)
    torch.cuda.synchronize()
    n = 0
    for kern in bw.get_fused_kernels():
        for dev_cache in kern.device_caches.values():
            for ck in dev_cache[0].values():
                ck._init_handles()
                n += 1
                assert ck.n_spills == 0, (kern.fn.__name__, ck.n_spills, ck.n_regs)
                assert ck.metadata.shared <= 99 * 1024, (kern.fn.__name__, ck.metadata.shared)
    assert n >= 6


import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def _quant_tile_probe_kernel(x_ptr, q_ptr, s_ptr, BM: tl.constexpr, BK: tl.constexpr):
    r = tl.arange(0, BM)
    c = tl.arange(0, BK)
    x = tl.load(x_ptr + r[:, None] * BK + c[None, :])
    q, s = bw._mx8_quant_tile(x, BM, BK)
    tl.store(q_ptr + r[:, None] * BK + c[None, :], q.to(tl.uint8, bitcast=True))
    cs = tl.arange(0, BK // 32)
    tl.store(s_ptr + r[:, None] * (BK // 32) + cs[None, :], s)


@_GPU
def test_triton_in_register_quantizer_bitwise_equals_torch_twin():
    """The in-register MXFP8 quantizer (forward activations) must be the bit-exact twin of torch quantize_mxfp8,
    including adversarial blocks: NaN / Inf, negative values rounding to zero, subnormal amax, exact 448*2^k."""
    g = torch.Generator().manual_seed(11)
    x = torch.randn(16, 64, generator=g) * torch.logspace(-30, 30, 16).view(-1, 1)
    x[0, 3] = float("nan")
    x[1, 40] = float("inf")
    x[2, :32] = 0.0
    x[2, 0], x[2, 1], x[2, 2] = 448.0, -0.0, -(2.0 ** -12)
    x[3, :32] = 0.0
    x[3, 0] = 448.0 * 2.0 ** -127
    x[4, :32] = 448.0 * 2.0 ** 5
    x[5, :] = 0.0
    x[6, :32] = 3.3895313892515355e38  # bf16.max -> s = 120 top bin: payload capped at 240 (finite decode, #1049-3)
    x[6, 32:] = -2.9e38
    xc = x.cuda()
    q = torch.empty(16, 64, device="cuda", dtype=torch.uint8)
    s = torch.empty(16, 2, device="cuda", dtype=torch.uint8)
    _quant_tile_probe_kernel[(1,)](xc, q, s, BM=16, BK=64, num_warps=4)
    qt, st = bw.quantize_mxfp8(xc)
    assert torch.equal(s, st)
    assert torch.equal(q, qt.view(torch.uint8))
    assert not (q == 0x80).any()


@_GPU
def test_shape_validation_rejects_mismatched_act():
    x, idx, gate, w1, w2 = _problem(64, 64, 64, 64, 4, 2, torch.bfloat16, act=0)  # SwiGLU-shaped w1 [E, 2F, D]
    with pytest.raises(ValueError):
        bw.fused_expert_ffn(x, idx, gate, w1, w2[:, :, :32].contiguous(), "swiglu", "mxfp8")
    y = bw.fused_expert_ffn(x, idx, gate, w1, w2, wfmt="mxfp8")  # default act matches expert_ffn ("swiglu")
    assert torch.isfinite(y).all()


@_GPU
@pytest.mark.parametrize("wfmt", ["bf16", "mxfp8", "w4a8"])
def test_relu2_propagates_nan_row_local(wfmt):
    """#910 P1-1: relu(NaN)^2 must be NaN (tl.maximum drops NaN by default), and only in the poisoned row."""
    x, idx, gate, w1, w2 = _problem(300, 128, 64, 96, 8, 2, torch.bfloat16, act=1)
    x = x.clone()
    x[5] = float("nan")
    y = bw.fused_expert_ffn(x, idx, gate, w1, w2, 1, wfmt)
    assert torch.isnan(y[5]).all()
    keep = torch.ones(300, dtype=torch.bool, device=y.device)
    keep[5] = False
    assert torch.isfinite(y[keep]).all()


@_GPU
def test_act_bwd_relu2_nan_and_inf_times_zero():
    """#910 P1-1: dH = where(g <= 0, 0, dA * 2 relu(g)) -- no inf*0 NaN for g <= 0, NaN g propagates."""
    h = torch.tensor([[-1.0, 0.0, 2.0, float("nan"), -0.0, 3.0]], device=DEV, dtype=torch.bfloat16)
    dag = torch.tensor([[float("inf"), float("inf"), 1.0, 1.0, float("-inf"), 0.5]], device=DEV,
                       dtype=torch.bfloat16)
    dh = bw.act_bwd_q(h, dag, 1).float().cpu()
    assert dh[0, :3].tolist() == [0.0, 0.0, 4.0] and math.isnan(dh[0, 3]) and dh[0, 4] == 0 and dh[0, 5] == 3.0


@_GPU
@pytest.mark.parametrize("wfmt", ["bf16", "mxfp8", "w4a8"])  # bf16 delegates to expert_ops (#1052 fix)
@pytest.mark.parametrize("act", [0, 1])
def test_quantized_backward_gate_zero_huge_dy_is_exact_zero(wfmt, act):
    """#910 P1-2: the gate multiplies dy BEFORE the fc2 backward, so gate = 0 gives exact-zero dx/dW1/dW2
    even when an ungated ``dy @ W2`` would overflow FP32 (old order: inf * 0 = NaN)."""
    x, idx, gate, w1, w2 = _problem(256, 128, 128, 128, 8, 2, torch.bfloat16, act=act)
    w2 = (w2.float() * 2.0 ** 60).to(torch.bfloat16)
    gate = torch.zeros_like(gate)
    ts = [t.detach().clone().requires_grad_() for t in (x, gate, w1, w2)]
    y = bw.fused_expert_ffn(ts[0], idx, ts[1], ts[2], ts[3], act, wfmt)
    y.backward(torch.full_like(y, 2.0 ** 100))
    for name, t in zip(("dx", "dw1", "dw2"), (ts[0], ts[2], ts[3])):
        assert torch.isfinite(t.grad).all() and (t.grad == 0).all(), name


@_GPU
def test_expert_weight_cache_inference_tensors_never_stale():
    """#989-5: inference tensors carry no version counter -> an in-place update must not be served from the cache."""
    x, idx, gate, w1, w2 = _problem(256, 128, 128, 128, 8, 2, torch.bfloat16, act=1)
    with torch.inference_mode():
        w1i, w2i = w1.clone(), w2.clone()
        cache = bw.ExpertWeightCache("mxfp8", act=1)
        y0 = cache(x, idx, gate, w1i, w2i)
        w2i.mul_(4.0)
        y1 = cache(x, idx, gate, w1i, w2i)
    assert _rel(y1, 4.0 * y0) < 1e-6


@_GPU
@pytest.mark.parametrize("wfmt", ["bf16", "mxfp8"])
def test_fp16_autocast_with_fp32_masters(wfmt):
    """#989 P2: FP16 autocast + FP32 masters must not hit mixed-dtype operands (formats are BF16-only)."""
    x, idx, gate, w1, w2 = _problem(200, 64, 64, 64, 8, 2, torch.float32, act=0)
    ts = [t.clone().requires_grad_() for t in (x, gate, w1, w2)]
    with torch.autocast("cuda", dtype=torch.float16):
        y = bw.fused_expert_ffn(ts[0], idx, ts[1], ts[2], ts[3], 0, wfmt)
    assert y.dtype == torch.float16 and torch.isfinite(y).all()
    y.float().sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in ts)
    assert ts[2].grad.dtype == torch.float32


def test_mx_top_bin_decodes_finite_cpu():
    """#1049-3: bf16.max used to quantize to 256 * 2^120 (e4m3) / 4 * 2^126 (e2m1) = 2^128 -> Inf on decode."""
    big = torch.tensor([[3.3895313892515355e38] * 16 + [-3.3895313892515355e38] * 16])
    for q, dq in ((bw.quantize_mxfp8, bw.dequantize_mxfp8), (bw.quantize_mxfp4, bw.dequantize_mxfp4)):
        d = dq(*q(big))
        assert torch.isfinite(d).all() and torch.isfinite(d.to(torch.bfloat16)).all()
        assert (d[0, :16] > 2.5e38).all() and (d[0, 16:] < -2.5e38).all()


def test_int32_limit_guard_and_empty_route_cpu_grads():
    with pytest.raises(ValueError):
        bw._check_int32_limits(2 ** 31)
    x, idx, gate, w1, w2 = _problem(0, 32, 32, 32, 4, 2, torch.float32, act=1, device="cpu")
    ts = [t.clone().requires_grad_() for t in (x, gate, w1, w2)]
    y = bw.fused_expert_ffn(ts[0], idx, ts[1], ts[2], ts[3], 1)
    assert y.shape == (0, 32) and y.requires_grad
    y.sum().backward()
    assert all(t.grad is not None and (t.grad == 0).all() for t in ts)


@_GPU
def test_expert_weight_cache_address_reuse_identity():
    """#1049-1: a new tensor at a recycled data_ptr with an equal _version must not hit the stale cache entry."""
    x, idx, gate, w1, w2 = _problem(128, 64, 64, 64, 4, 2, torch.bfloat16, act=1)
    cache = bw.ExpertWeightCache("mxfp8", act=1)
    w2a = torch.full_like(w2, 0.01)
    y0 = cache(x, idx, gate, w1, w2a)
    del w2a
    w2b = torch.full_like(w2, 0.07)  # likely the same caching-allocator block, same _version
    y1 = cache(x, idx, gate, w1, w2b)
    ref = bw.ExpertWeightCache("mxfp8", act=1)(x, idx, gate, w1, w2b)
    assert torch.equal(y1, ref) and not torch.equal(y0, y1)


@_GPU
def test_raw_q_fwd_accepts_non_unit_inner_stride():
    x, idx, gate, w1, w2 = _problem(96, 64, 64, 64, 4, 2, torch.bfloat16, act=1)
    w1q, w1s, w2q, w2s = bw.quantize_expert_weights(w1, w2, bw.WFMT_MXFP8)
    xs = torch.stack([x, torch.zeros_like(x)], -1)[..., 0]  # stride (128, 2)
    assert xs.stride(-1) == 2
    y_s = bw.fused_expert_ffn_q_fwd(xs, idx, gate, w1q, w1s, w2q, w2s, 64, 1, bw.WFMT_MXFP8)
    y_c = bw.fused_expert_ffn_q_fwd(x, idx, gate, w1q, w1s, w2q, w2s, 64, 1, bw.WFMT_MXFP8)
    assert torch.equal(y_s, y_c)
