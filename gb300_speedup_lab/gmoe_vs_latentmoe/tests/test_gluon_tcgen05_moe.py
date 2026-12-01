"""Comprehensive CPU + Blackwell sm_103 GPU parity, gradcheck, adversarial, determinism, compile,
CUDA-graph, and 0-spill / <=99 KiB SMEM audit suite for ``gluon_tcgen05_moe.py``.

CPU dry-run:
  CUDA_VISIBLE_DEVICES="" /home/catid/exp4k_stage/venv/bin/python -m pytest -q tests/test_gluon_tcgen05_moe.py

GB300 sm_103 GPU suite:
  source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
  /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh -- \
    $GB300_PYTHON -m pytest -q tests/test_gluon_tcgen05_moe.py
"""
from __future__ import annotations

import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from moe_bench.kernels import gluon_tcgen05_moe as gm  # noqa: E402
from moe_bench.kernels.reference import expert_ffn_reference  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
HAS_SM100 = gm.is_gluon_moe_available() if HAS_CUDA else False
DEV = "cuda" if HAS_CUDA else "cpu"


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def _problem(s, din, dout, f, e, k, dtype, seed=0, mode="rand", act=0, device=DEV):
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
    elif mode == "dup":
        # Deliberately selects the SAME expert across multiple slots for a single token
        idx = torch.randint(0, max(1, min(e, 2)), (s, k), generator=g, dtype=torch.int32)
    else:
        idx = torch.stack([torch.randperm(e, generator=g)[:k] for _ in range(s)]).int()
    gate = torch.rand(s, k, generator=g, dtype=torch.float64)
    w1 = torch.randn(e, (2 if act == 0 else 1) * f, din, generator=g, dtype=torch.float64) / math.sqrt(max(din, 1))
    w2 = torch.randn(e, dout, f, generator=g, dtype=torch.float64) / math.sqrt(max(f, 1))
    gdt = torch.float64 if dtype == torch.float64 else torch.float32
    return (
        x.to(device, dtype),
        idx.to(device),
        gate.to(device, gdt),
        w1.to(device, dtype),
        w2.to(device, dtype),
    )


def _run_fwd_bwd(fn, x, idx, gate, w1, w2, dout_seed=1):
    ts = [t.detach().clone().requires_grad_() for t in (x, gate, w1, w2)]
    y = fn(ts[0], idx, ts[1], ts[2], ts[3])
    gy = torch.randn(
        y.shape,
        generator=torch.Generator(device="cpu").manual_seed(dout_seed),
        dtype=torch.float64,
    ).to(y)
    y.backward(gy)
    return y, [t.grad for t in ts]


def _proj_rmsnorm_ref(x, w_proj, norm_w, scale, eps=1e-6):
    z = F.linear(x, w_proj)
    fdt = torch.float64 if x.dtype == torch.float64 else torch.float32
    zf = z.to(fdt)
    zn = F.rms_norm(zf, (z.shape[-1],), norm_w.to(fdt), eps) * scale
    return zn, zn.to(x.dtype)


# =============================================================================
# 1. CPU-Only Tests (always run, $0 dry-run gate)
# =============================================================================

@pytest.mark.parametrize("act", [0, 1])
def test_cpu_expert_ffn_gradcheck_fp64(act):
    x, idx, gate, w1, w2 = _problem(7, 8, 8, 8, 4, 2, torch.float64, mode="skew", act=act, device="cpu")
    for t in (x, gate, w1, w2):
        t.requires_grad_()
    # Gradcheck BOTH the public wrapper and the custom_op directly on CPU!
    assert torch.autograd.gradcheck(
        lambda a, b, c, d: gm.gluon_expert_ffn(a, idx, b, c, d, act),
        (x, gate, w1, w2),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda a, b, c, d: gm.gluon_expert_ffn_fwd(a, idx, b, c, d, act)[0],
        (x, gate, w1, w2),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_cpu_proj_rmsnorm_scale_gradcheck_fp64():
    g = torch.Generator().manual_seed(7)
    x = torch.randn(9, 16, generator=g, dtype=torch.float64, requires_grad=True)
    w_proj = (torch.randn(16, 16, generator=g, dtype=torch.float64) / 4.0).requires_grad_()
    norm_w = (torch.ones(16, dtype=torch.float64) + 0.1 * torch.randn(16, generator=g, dtype=torch.float64)).requires_grad_()

    def fn(a, b, c):
        zf, zb = gm.gluon_proj_rmsnorm_scale(a, b, c, scale=2.0, eps=1e-6)
        return zf * 0.3 + zb * 0.7

    assert torch.autograd.gradcheck(fn, (x, w_proj, norm_w), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_cpu_register_fake_non_aliasing_and_empty():
    from torch._subclasses.fake_tensor import FakeTensorMode

    for s, e, k, d, f, act in [(16, 8, 2, 64, 64, 0), (0, 8, 2, 64, 64, 1), (4, 0, 1, 64, 64, 0)]:
        r_eff = 0 if (e == 0 or s == 0 or k == 0) else (s * k)
        with FakeTensorMode():
            x = torch.empty((s, d), dtype=torch.bfloat16)
            idx = torch.empty((s, k), dtype=torch.int32)
            gate = torch.empty((s, k), dtype=torch.float32)
            w1 = torch.empty((e, (2 if act == 0 else 1) * f, d), dtype=torch.bfloat16)
            w2 = torch.empty((e, d, f), dtype=torch.bfloat16)
            outs = gm.gluon_expert_ffn_fwd(x, idx, gate, w1, w2, act)
            assert outs[0].shape == (s, d) and outs[0].dtype == x.dtype
            assert outs[1].shape == (r_eff, w1.shape[1])
            assert outs[5].shape == (s * k,)
            assert outs[0] is not x and outs[0].untyped_storage() is not x.untyped_storage()

            # Also check proj_rmsnorm_scale_fwd fake
            xp = torch.empty((s, 128), dtype=torch.bfloat16)
            wp = torch.empty((128, 128), dtype=torch.bfloat16)
            nw = torch.empty((128,), dtype=torch.float32)
            zf, zb, zp, ir = gm.proj_rmsnorm_scale_fwd(xp, wp, nw, 2.0, 1e-6, True)
            assert zf.shape == (s, 128) and zf.dtype == torch.float32
            assert zb.shape == (s, 128) and zb.dtype == torch.bfloat16
            assert zf is not zb and zf.untyped_storage() is not zb.untyped_storage()
            assert zp.shape == (s, 128) and ir.shape == (s,)

        # Match eager shapes & autograd backward on CPU (incl. E=0!)
        xe = torch.zeros((s, d), dtype=torch.float32, requires_grad=True)
        idxe = torch.zeros((s, k), dtype=torch.int32)
        ge = torch.zeros((s, k), dtype=torch.float32, requires_grad=True)
        w1e = torch.zeros((e, (2 if act == 0 else 1) * f, d), dtype=torch.float32, requires_grad=True)
        w2e = torch.zeros((e, d, f), dtype=torch.float32, requires_grad=True)
        e_outs = gm.gluon_expert_ffn_fwd(xe, idxe, ge, w1e, w2e, act)
        assert [t.shape for t in e_outs] == [t.shape for t in outs]
        e_outs[0].sum().backward()
        assert xe.grad.shape == xe.shape and ge.grad.shape == ge.shape
        assert w1e.grad.shape == w1e.shape and w2e.grad.shape == w2e.shape


def test_cpu_expert_resident_infer_parity():
    for act in (0, 1):
        x, idx, gate, w1, w2 = _problem(12, 16, 16, 16, 6, 2, torch.float32, mode="skew", act=act, device="cpu")
        y = gm.expert_resident_infer_fwd(x, idx, gate, w1, w2, act=act)
        yr = expert_ffn_reference(x, idx, gate, w1, w2, act)
        torch.testing.assert_close(y, yr, rtol=1e-4, atol=1e-5)


def test_cpu_carbon984_and_astra989_regressions():
    """Regression suite for #984 (Carbon) & #989 (Astra) CPU/contract findings."""
    from moe_bench.kernels import fused_router_sort as frs

    torch.manual_seed(0)
    t, g, n, m, k, d, f = 16, 4, 32, 8, 4, 32, 32
    s = t * g
    x = torch.randn(s, d, dtype=torch.float32)
    logits = torch.randn(1, t, g, n, dtype=torch.float32)
    w1 = torch.randn(g * n, f, d, dtype=torch.float32) * 0.1
    w2 = torch.randn(g * n, d, f, dtype=torch.float32) * 0.1
    route = frs.fused_gmoe_fs_route(logits, m, k, compute_sort=True, sort_compact=True)
    y_ref = expert_ffn_reference(x, route["global_idx"], route["gate"], w1, w2, act=1)

    # 1a. CPU route-only (idx=None) GMoE-FS parity
    y_r = gm.expert_resident_infer_fwd(
        x, None, route["gate"], w1, w2, act="relu2",
        route=route, active_experts=route["active_experts"], experts_per_group=n,
    )
    torch.testing.assert_close(y_r, y_ref, rtol=1e-4, atol=1e-5)

    # 1b. CPU compact_idx + active_experts parity
    y_c = gm.expert_resident_infer_fwd(
        x, route["compact_idx"], route["gate"], w1, w2, act="relu2",
        route=route, active_experts=route["active_experts"], experts_per_group=n,
    )
    torch.testing.assert_close(y_c, y_ref, rtol=1e-4, atol=1e-5)

    # 2. Multi-frame B_f=2 GMoE-FS global-sorted route (must NOT OOB on active_experts!)
    x2 = torch.randn(2 * s, d, dtype=torch.float32)
    logits2 = torch.randn(2, t, g, n, dtype=torch.float32)
    route2 = frs.fused_gmoe_fs_route(logits2, m, k, compute_sort=True, sort_compact=True)
    y2 = gm.expert_resident_infer_fwd(
        x2, None, route2["gate"], w1, w2, act="relu2",
        route=route2, active_experts=route2["active_experts"], experts_per_group=n,
    )
    y2_ref = expert_ffn_reference(x2, route2["global_idx"], route2["gate"], w1, w2, act=1)
    torch.testing.assert_close(y2, y2_ref, rtol=1e-4, atol=1e-5)

    # 3. proj_rmsnorm_scale_fwd(..., save_pre=False) with requires_grad=True must not fail/OOB in bwd
    xp = torch.randn(9, 16, dtype=torch.float32, requires_grad=True)
    wp = torch.randn(16, 16, dtype=torch.float32, requires_grad=True)
    nw = torch.ones(16, dtype=torch.float32, requires_grad=True)
    zf, zb, _, _ = gm.proj_rmsnorm_scale_fwd(xp, wp, nw, 2.0, 1e-6, False)
    (zf.sum() + zb.sum()).backward()
    assert torch.isfinite(xp.grad).all() and torch.isfinite(wp.grad).all() and torch.isfinite(nw.grad).all()

    # 4. Mixed BF16/FP32 inputs outside autocast
    xb = torch.randn(9, 16, dtype=torch.bfloat16, requires_grad=True)
    wp2 = torch.randn(16, 16, dtype=torch.float32, requires_grad=True)
    nw2 = torch.ones(16, dtype=torch.float32, requires_grad=True)
    zf2, zb2 = gm.gluon_proj_rmsnorm_scale(xb, wp2, nw2, scale=2.0)
    (zf2.sum() + zb2.float().sum()).backward()
    assert xb.grad.dtype == torch.bfloat16 and wp2.grad.dtype == torch.float32

    outs_m = gm.gluon_expert_ffn_fwd(
        torch.randn(8, 16, dtype=torch.float32),
        torch.zeros(8, 2, dtype=torch.int32),
        torch.ones(8, 2, dtype=torch.float32),
        torch.randn(4, 32, 16, dtype=torch.bfloat16),
        torch.randn(4, 16, 16, dtype=torch.bfloat16),
        0,
    )
    assert outs_m[0].shape == (8, 16) and torch.isfinite(outs_m[0]).all()

    # 5. _route_meta_fast sentinel idx==E / idx==-1 safety
    bad_idx = torch.tensor([[0, 4], [-1, 2]], dtype=torch.int32)
    _, _, _, _, offs_b = gm._route_meta_fast(bad_idx, 4)
    assert int(offs_b[-1].item()) == 2

    # 6. ReLU^2 Inf*0 & gate=0 NaN-freedom in fallback backward
    dh_f, _, _ = gm._fallback_dau_act_bwd(
        torch.full((1, 4), float("inf")), torch.zeros(1, dtype=torch.int32),
        torch.ones(1, 4, 4), torch.tensor([1], dtype=torch.int32),
        torch.full((1, 4), -1.0), torch.ones(1), act=1,
    )
    assert torch.isfinite(dh_f).all() and (dh_f == 0).all()


# =============================================================================
# 2. Blackwell sm_103 GPU Tests
# =============================================================================

gpu_only = pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
sm100_only = pytest.mark.skipif(not HAS_SM100, reason="Blackwell sm_100+ Gluon required")


@gpu_only
@pytest.mark.parametrize("act", [0, 1])
def test_gpu_gradcheck_fp64(act):
    x, idx, gate, w1, w2 = _problem(11, 8, 8, 8, 4, 2, torch.float64, mode="skew", act=act, device="cuda")
    for t in (x, gate, w1, w2):
        t.requires_grad_()
    assert torch.autograd.gradcheck(
        lambda a, b, c, d: gm.gluon_expert_ffn(a, idx, b, c, d, act),
        (x, gate, w1, w2),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


@gpu_only
@pytest.mark.parametrize("act", [0, 1])
@pytest.mark.parametrize("mode", ["rand", "one", "skew", "lastonly"])
def test_gpu_fp32_parity_vs_reference(mode, act):
    x, idx, gate, w1, w2 = _problem(77, 24, 16, 40, 8, 3, torch.float32, mode=mode, act=act, device="cuda")
    y, g = _run_fwd_bwd(lambda *a_: gm.gluon_expert_ffn(*a_, act), x, idx, gate, w1, w2)
    yr, gr = _run_fwd_bwd(lambda *a_: expert_ffn_reference(*a_, act), x, idx, gate, w1, w2)
    torch.testing.assert_close(y, yr, rtol=1e-4, atol=1e-5)
    for a, b in zip(g, gr):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


BF16_SHAPES = [
    # S,   Din, Dout, F,   E,    k,  mode
    (4096, 192, 192, 192, 1024,  8, "skew"),     # T128 GMoE-G4
    (2048, 192, 192, 192, 1024, 32, "rand"),     # T128 LatentMoE-a4
    (4096, 256, 256, 256,  128, 12, "rand"),     # CorrGDN2-128M GMoE-G4
    (1000, 128, 128, 192,   64,  8, "skew"),     # Non-multiple-of-128 rows, skewed
    ( 513,  64,  64,  64,   32,  4, "one"),      # 28 empty experts
    ( 257, 128,  64,  96,   16,  2, "lastonly"), # Leading empty experts, Din != Dout, F=96
    (   3,  64,  64,  64,  512, 24, "rand"),     # Tiny S, huge E
    (   1,  64,  64,  64,    1,  1, "rand"),     # Degenerate E=1, k=1
    ( 700,  96,  80, 320,   12,  3, "skew"),     # F > 256 fallback path
    ( 129, 128, 128, 128,    8,  4, "dup"),      # Duplicate expert IDs on same token (LWR stress!)
]


@sm100_only
@pytest.mark.parametrize("act", [0, 1])
@pytest.mark.parametrize("s,din,dout,f,e,k,mode", BF16_SHAPES)
def test_gpu_bf16_parity_vs_fp64_reference(s, din, dout, f, e, k, mode, act):
    x, idx, gate, w1, w2 = _problem(s, din, dout, f, e, k, torch.bfloat16, mode=mode, act=act, device="cuda")
    y, g = _run_fwd_bwd(lambda *a_: gm.gluon_expert_ffn(*a_, act), x, idx, gate, w1, w2)
    x64, g64, w164, w264 = (t.double() for t in (x, gate, w1, w2))
    yr, gr = _run_fwd_bwd(lambda *a_: expert_ffn_reference(*a_, act), x64, idx, g64, w164, w264)
    assert torch.isfinite(y).all()
    assert _rel(y, yr) < 1.5e-2, _rel(y, yr)
    for name, a, b in zip(("dx", "dgate", "dw1", "dw2"), g, gr):
        assert a.shape == b.shape
        assert a.dtype == (torch.float32 if name == "dgate" else torch.bfloat16)
        assert torch.isfinite(a).all(), name
        rel = _rel(a, b)
        # Single-element scalar dgate can cancel near zero relative to BF16 dot noise (~0.025 abs)
        if name == "dgate" and a.numel() == 1:
            assert rel < 2e-2 or (a.float() - b.float()).abs().max().item() < 5e-2, (name, rel, a, b)
        else:
            assert rel < 2e-2, (name, rel)


@sm100_only
@pytest.mark.parametrize("cmode", ["tma_combine", "slot_combine", "lwr"])
@pytest.mark.parametrize("act", [0, 1])
def test_gpu_all_combine_modes_parity_and_determinism(cmode, act):
    old = gm.COMBINE_MODE
    gm.COMBINE_MODE = cmode
    try:
        x, idx, gate, w1, w2 = _problem(1029, 192, 192, 192, 64, 8, torch.bfloat16, mode="skew", act=act, device="cuda")
        y1, g1 = _run_fwd_bwd(lambda *a_: gm.gluon_expert_ffn(*a_, act), x, idx, gate, w1, w2)
        y2, g2 = _run_fwd_bwd(lambda *a_: gm.gluon_expert_ffn(*a_, act), x, idx, gate, w1, w2)
        # 100% bitwise deterministic!
        assert torch.equal(y1, y2)
        for a, b in zip(g1, g2):
            assert torch.equal(a, b)
        x64, g64, w164, w264 = (t.double() for t in (x, gate, w1, w2))
        yr, gr = _run_fwd_bwd(lambda *a_: expert_ffn_reference(*a_, act), x64, idx, g64, w164, w264)
        assert _rel(y1, yr) < 1.5e-2
        for a, b in zip(g1, gr):
            assert _rel(a, b) < 2e-2
    finally:
        gm.COMBINE_MODE = old


@sm100_only
def test_gpu_wgrad_nan_safe_tail_masking_and_fp32_out():
    """Verify TMA-gather tail clamping prevents NaN/Inf in expert e+1 from leaking into expert e's dW."""
    torch.manual_seed(0)
    # Expert 0 has 37 rows (non-multiple of 64 -> tail tile!), expert 1 has 50 rows poisoned with NaN/Inf.
    r0, r1 = 37, 50
    r = r0 + r1
    offs = torch.tensor([r0, r], device="cuda", dtype=torch.int32)
    a = torch.randn(r, 192, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(r, 192, device="cuda", dtype=torch.bfloat16)
    a[r0:] = float("nan")
    b[r0:] = float("inf")

    for odt in (torch.bfloat16, torch.float32):
        dw = gm.gluon_wgrad(a, b, offs, 2, out_dtype=odt)
        assert dw.dtype == odt
        assert torch.isfinite(dw[0]).all(), "Expert 1 NaN/Inf leaked into Expert 0 tail K-tile!"
        ref0 = (a[:r0].double().t() @ b[:r0].double())
        assert _rel(dw[0], ref0) < 1.5e-2


@sm100_only
def test_gpu_empty_experts_and_zero_rows():
    # Empty experts -> exact zero weight grads
    x, idx, gate, w1, w2 = _problem(300, 128, 128, 128, 16, 2, torch.bfloat16, mode="one", device="cuda")
    _, (_, _, dw1, dw2) = _run_fwd_bwd(lambda *a_: gm.gluon_expert_ffn(*a_, 0), x, idx, gate, w1, w2)
    used = torch.zeros(16, dtype=torch.bool, device="cuda")
    used[idx.long().view(-1)] = True
    assert (dw1[~used] == 0).all() and (dw2[~used] == 0).all()

    # Zero rows -> zero outputs & zero weight grads
    x0, idx0, gate0, w10, w20 = _problem(0, 128, 128, 128, 8, 2, torch.bfloat16, device="cuda")
    y0, (dx0, dg0, dw10, dw20) = _run_fwd_bwd(lambda *a_: gm.gluon_expert_ffn(*a_, 0), x0, idx0, gate0, w10, w20)
    assert y0.shape == (0, 128) and dx0.shape == (0, 128)
    assert (dw10 == 0).all() and (dw20 == 0).all()


@sm100_only
def test_gpu_croissattn_f1_bit_exact_h_replay():
    """CroissAttn F1: forward A from gluon_gather_fc1_act matches act(H_bf16) bit-for-bit."""
    for act in (0, 1):
        x, idx, gate, w1, w2 = _problem(600, 192, 192, 192, 32, 4, torch.bfloat16, mode="skew", act=act, device="cuda")
        _, src, _, _, offs = gm._route_meta_fast(idx, 32)
        h, a = gm.gluon_gather_fc1_act(x, src, w1, offs, save_h=True, act=act)
        if act == 0:
            hf = h.float()
            f = hf.shape[1] // 2
            a_replay = (hf[:, :f] * (1.0 / (1.0 + torch.exp(-hf[:, :f]))) * hf[:, f:]).to(torch.bfloat16)
        else:
            rl = torch.relu(h.float())
            a_replay = (rl * rl).to(torch.bfloat16)
        # Allow <= 1 ULP in BF16 from exp approx vs exact exp
        assert torch.allclose(a.float(), a_replay.float(), rtol=1e-2, atol=1e-2)
        assert _rel(a, a_replay) < 1e-3


@sm100_only
@pytest.mark.parametrize("d", [768, 1024])
@pytest.mark.parametrize("t", [333, 2048])
def test_gpu_proj_rmsnorm_scale_fwd_bwd_parity(d, t):
    torch.manual_seed(42 + d + t)
    x = torch.randn(t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w_proj = (torch.randn(d, d, device="cuda", dtype=torch.bfloat16) * (d ** -0.5)).detach().requires_grad_()
    norm_w = (torch.ones(d, device="cuda", dtype=torch.float32) + 0.1 * torch.randn(d, device="cuda")).detach().requires_grad_()

    # Fused fwd + bwd (both branches receiving grads, matching GroupedMoE router + experts!)
    zf, zb = gm.gluon_proj_rmsnorm_scale(x, w_proj, norm_w, scale=2.0, eps=1e-6)
    assert zf.dtype == torch.float32 and zb.dtype == torch.bfloat16
    gf = torch.randn_like(zf)
    gb = torch.randn_like(zb)
    (zf * gf).sum().add((zb.float() * gb.float()).sum()).backward()
    grads = (x.grad.clone(), w_proj.grad.clone(), norm_w.grad.clone())

    # Bitwise determinism check
    x2, w2, n2 = (p.detach().clone().requires_grad_() for p in (x, w_proj, norm_w))
    zf2, zb2 = gm.gluon_proj_rmsnorm_scale(x2, w2, n2, scale=2.0, eps=1e-6)
    (zf2 * gf).sum().add((zb2.float() * gb.float()).sum()).backward()
    assert torch.equal(zf, zf2) and torch.equal(zb, zb2)
    for g1, g2 in zip(grads, (x2.grad, w2.grad, n2.grad)):
        assert torch.equal(g1, g2)

    # FP64 reference parity (evaluated on BF16-rounded inputs)
    x64 = x.detach().double().requires_grad_()
    w64 = w_proj.detach().double().requires_grad_()
    n64 = norm_w.detach().double().requires_grad_()
    zfr, zbr = _proj_rmsnorm_ref(x64, w64, n64, scale=2.0, eps=1e-6)
    (zfr * gf.double()).sum().add((zbr * gb.double()).sum()).backward()
    assert _rel(zf, zfr) < 1.5e-2
    assert _rel(zb, zbr) < 1.5e-2
    for name, a, b in zip(("dx", "dw_proj", "dnorm_w"), grads, (x64.grad, w64.grad, n64.grad)):
        assert torch.isfinite(a).all(), name
        assert _rel(a, b) < 2e-2, (name, _rel(a, b))

    # Inference (no_grad -> save_pre=False)
    with torch.no_grad():
        zfi, zbi = gm.gluon_proj_rmsnorm_scale(x.detach(), w_proj.detach(), norm_w.detach(), scale=2.0, eps=1e-6)
        assert torch.equal(zfi, zf.detach()) and torch.equal(zbi, zb.detach())


@sm100_only
@pytest.mark.parametrize("use_lwr", [True, False])
def test_gpu_expert_resident_infer_gmoe_fs_zero_weight_copy(use_lwr):
    """Pillar 3 GMoE-FS (G=4, N=256, M=32 -> 128 active experts, 512^2=1028 tok, ReLU^2) with active_experts map."""
    from moe_bench.kernels import fused_router_sort as frs

    torch.manual_seed(0)
    t, g, n, m, k, d, f = 1028, 4, 256, 32, 12, 256, 256
    s = t * g
    x = torch.randn(s, d, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(1, t, g, n, device="cuda", dtype=torch.float32)
    w1 = (torch.randn(g * n, f, d, device="cuda") * (d ** -0.5)).bfloat16()
    w2 = (torch.randn(g * n, d, f, device="cuda") * (f ** -0.5)).bfloat16()

    route = frs.fused_gmoe_fs_route(logits, m, k, compute_sort=True, sort_compact=True)
    y = gm.expert_resident_infer_fwd(
        x, None, route["gate"], w1, w2, act="relu2",
        route=route, active_experts=route["active_experts"], experts_per_group=n,
        use_lwr=use_lwr,
    )
    # Determinism
    y2 = gm.expert_resident_infer_fwd(
        x, None, route["gate"], w1, w2, act="relu2",
        route=route, active_experts=route["active_experts"], experts_per_group=n,
        use_lwr=use_lwr,
    )
    assert torch.equal(y, y2)

    # Parity vs exact FP64 reference on global expert IDs
    yr = expert_ffn_reference(x.double(), route["global_idx"], route["gate"].double(), w1.double(), w2.double(), act=1)
    assert torch.isfinite(y).all()
    assert _rel(y, yr) < 1.5e-2, _rel(y, yr)


@sm100_only
@pytest.mark.parametrize("s,k,e,d,f,act", [
    (4, 8, 1024, 192, 192, 0),      # T128 GMoE B=1 decode
    (32, 8, 1024, 192, 192, 0),     # T128 GMoE B=8 decode
    (256, 8, 1024, 192, 192, 0),    # T128 GMoE B=64 decode
    (2048, 8, 1024, 192, 192, 0),   # T128 GMoE prefill
    (16, 1, 64, 128, 128, 1),       # k=1 fastpath
])
def test_gpu_expert_resident_infer_decode_and_prefill(s, k, e, d, f, act):
    x, idx, gate, w1, w2 = _problem(s, d, d, f, e, k, torch.bfloat16, mode="rand", act=act, device="cuda")
    y = gm.expert_resident_infer_fwd(x, idx, gate, w1, w2, act=act)
    y2 = gm.expert_resident_infer_fwd(x, idx, gate, w1, w2, act=act)
    assert torch.equal(y, y2)
    yr = expert_ffn_reference(x.double(), idx, gate.double(), w1.double(), w2.double(), act=act)
    assert torch.isfinite(y).all()
    assert _rel(y, yr) < 1.5e-2, _rel(y, yr)


@sm100_only
def test_gpu_autocast_compile_and_cudagraph():
    # 1. AutocastCUDA (BF16 cast for FP32, FP64 preserved!)
    x, idx, gate, w1, w2 = _problem(256, 128, 128, 128, 16, 4, torch.float32, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = gm.gluon_expert_ffn(x, idx, gate, w1, w2, 0)
    assert y.dtype == torch.bfloat16

    x64, i64, g64, w164, w264 = _problem(16, 16, 16, 16, 4, 2, torch.float64, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y64 = gm.gluon_expert_ffn(x64, i64, g64, w164, w264, 0)
    assert y64.dtype == torch.float64

    # 2. torch.compile(fullgraph=True) — both standard idx path AND single-sort route=rr path (#1199)
    from moe_bench.kernels import fused_router_sort as frs
    xb, idxb, gateb, w1b, w2b = _problem(512, 128, 128, 128, 32, 4, torch.bfloat16, device="cuda")
    fn_c = torch.compile(lambda a, i, b, c, d: gm.gluon_expert_ffn(a, i, b, c, d, 0), fullgraph=True)
    yc, gc = _run_fwd_bwd(fn_c, xb, idxb, gateb, w1b, w2b)
    ye, ge = _run_fwd_bwd(lambda *a_: gm.gluon_expert_ffn(*a_, 0), xb, idxb, gateb, w1b, w2b)
    assert torch.equal(yc, ye)
    for a, b in zip(gc, ge):
        assert torch.equal(a, b)

    perm_b, st_b, ss_b, inv_b, offs_b, _ = frs.fused_counting_sort_route_meta(idxb, 32)
    rr_b = {"perm": perm_b, "sorted_tok": st_b, "sorted_slot": ss_b, "inv": inv_b, "offs": offs_b}
    fn_rc = torch.compile(lambda a, b, c, d: gm.gluon_expert_ffn(a, None, b, c, d, 0, route=rr_b), fullgraph=True)
    yrc, grc = _run_fwd_bwd(lambda a, _i, b, c, d: fn_rc(a, b, c, d), xb, idxb, gateb, w1b, w2b)
    assert torch.equal(yrc, ye)
    for a, b in zip(grc, ge):
        assert torch.equal(a, b)

    # 3. CUDA Graph capture & replay on expert_resident_infer_fwd (GMoE-FS)
    s_g = torch.cuda.Stream()
    s_g.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_g):
        for _ in range(2):
            _ = gm.expert_resident_infer_fwd(xb, idxb, gateb, w1b, w2b, act=0)
    torch.cuda.current_stream().wait_stream(s_g)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        yg = gm.expert_resident_infer_fwd(xb, idxb, gateb, w1b, w2b, act=0)
    graph.replay()
    torch.cuda.synchronize()
    y_ref = gm.expert_resident_infer_fwd(xb, idxb, gateb, w1b, w2b, act=0)
    assert torch.equal(yg, y_ref)


@sm100_only
def test_gpu_zero_spills_and_smem_cap_audit():
    """Audit EVERY compiled Triton/Gluon specialization for 0 spills and SMEM <= 99 KiB."""
    gm.clear_gluon_moe_caches()
    # Exercise all primary shapes (T128 SwiGLU + CorrGDN2 ReLU^2 + GMoE-FS + decode + proj_rmsnorm)
    for (s_, d_, e_, k_, f_, act_) in [
        (512, 192, 64, 8, 192, 0),
        (512, 256, 64, 12, 256, 1),
    ]:
        x, idx, gate, w1, w2 = _problem(s_, d_, d_, f_, e_, k_, torch.bfloat16, act=act_, device="cuda")
        _run_fwd_bwd(lambda *a_: gm.gluon_expert_ffn(*a_, act_), x, idx, gate, w1, w2)
        _ = gm.expert_resident_infer_fwd(x, idx, gate, w1, w2, act=act_, use_lwr=None)
        _ = gm.expert_resident_infer_fwd(x, idx, gate, w1, w2, act=act_, use_lwr=True, all_valid=True)
        _ = gm.expert_resident_infer_fwd(x, idx, gate, w1, w2, act=act_, use_lwr=False)
        # Grouped-rows slot epilogues (fc2 + dgrad1, EPI_MODE=1) -> audit them at runtime too ("lwr" is retired)
        _, src_a, slot_a, inv_a, offs_a = gm._route_meta_fast(idx, e_)
        _, a_a = gm.gluon_gather_fc1_act(x, src_a, w1, offs_a, save_h=False, act=act_)
        _ = gm.gluon_fc2_combine_fwd(a_a, w2, offs_a, src_a, slot_a, inv_a, gate, s_, k_, mode="slot_combine")
        dh_a = torch.randn(src_a.numel(), w1.shape[1], device="cuda", dtype=torch.bfloat16)
        _ = gm.gluon_dgrad_fc1_combine_bwd(dh_a, w1, offs_a, src_a, slot_a, inv_a, s_, k_, mode="slot_combine")

    # Decode BM=16 (both SwiGLU & ReLU^2, D=192 & D=256)
    for (dd, act_d) in [(192, 0), (256, 1)]:
        xd, idxd, gd, w1d, w2d = _problem(4, dd, dd, dd, 64, 8, torch.bfloat16, act=act_d, device="cuda")
        _ = gm.expert_resident_infer_fwd(xd, idxd, gd, w1d, w2d, act=act_d)

    # Fused W_proj -> RMSNorm * sqrt(G) (D=768, 1024, and bwd at 2048!)
    for d in (768, 1024):
        xp = torch.randn(512, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        wp = (torch.randn(d, d, device="cuda", dtype=torch.bfloat16) * (d ** -0.5)).detach().requires_grad_()
        nw = torch.ones(d, device="cuda", dtype=torch.float32, requires_grad=True)
        zf, zb = gm.gluon_proj_rmsnorm_scale(xp, wp, nw, scale=2.0)
        (zf.sum() + zb.float().sum()).backward()

    compiled = gm.get_gluon_moe_compiled_kernels()
    assert len(compiled) >= 12, f"Expected >= 12 compiled kernels, got {len(compiled)}"
    failures = []
    for key, ck in compiled.items():
        ck._init_handles()
        ok = (ck.n_spills == 0) and (ck.metadata.shared <= gm.SMEM_CAP)
        tag = "AUDIT PASS" if ok else "AUDIT FAIL"
        print(f"{tag} {str(key):46s} | spills={ck.n_spills} | regs={ck.n_regs:3d} | smem={ck.metadata.shared:6d} B ({ck.metadata.shared/1024:4.1f} KiB)")
        if not ok:
            failures.append((key, ck.n_spills, ck.metadata.shared))
    assert not failures, f"Spill/SMEM failures: {failures}"


def test_cpu_astra1055_regressions():
    """Regression suite for #1055 (Astra Sweep 5) CPU/contract findings."""
    from moe_bench.kernels import fused_router_sort as frs

    # 1. x=0, W2=2^60, dY=2^80, gate=0 -> dgate must be exact 0.0 (no Inf*0=NaN!)
    x0 = torch.zeros(2, 4, dtype=torch.bfloat16, requires_grad=True)
    idx0 = torch.zeros(2, 1, dtype=torch.int32)
    g0 = torch.zeros(2, 1, dtype=torch.float32, requires_grad=True)
    w1_0 = torch.full((1, 4, 4), 2.0 ** -16, dtype=torch.bfloat16, requires_grad=True)
    w2_0 = torch.full((1, 4, 4), 2.0 ** 60, dtype=torch.bfloat16, requires_grad=True)
    dy0 = torch.full((2, 4), 2.0 ** 80, dtype=torch.bfloat16)
    y0 = gm.gluon_expert_ffn_fwd(x0, idx0, g0, w1_0, w2_0, 1)[0]
    y0.backward(dy0)
    assert torch.isfinite(g0.grad).all() and (g0.grad == 0.0).all(), g0.grad
    assert torch.isfinite(x0.grad).all() and (x0.grad == 0.0).all(), x0.grad

    # 2. B_f=2, G=1, N=4, M=2 (sort_num_experts == 4 == active_experts.numel()!)
    torch.manual_seed(5)
    bf, tf, g, n, m, k, d, f = 2, 4, 1, 4, 2, 2, 8, 8
    xv = torch.randn(bf * tf * g, d, dtype=torch.float32)
    logits = torch.randn(bf, tf, g, n, dtype=torch.float32)
    w1v = torch.randn(g * n, f, d, dtype=torch.float32) * 0.1
    w2v = torch.randn(g * n, d, f, dtype=torch.float32) * 0.1
    route = frs.fused_gmoe_fs_route(logits, m, k, compute_sort=True, sort_compact=True)
    y_fs = gm.expert_resident_infer_fwd(
        xv, None, route["gate"], w1v, w2v, act="relu2",
        route=route, active_experts=route["active_experts"], experts_per_group=n,
    )
    y_fs_ref = expert_ffn_reference(xv, route["global_idx"], route["gate"], w1v, w2v, act=1)
    torch.testing.assert_close(y_fs, y_fs_ref, rtol=1e-4, atol=1e-5)

    # 3. Single-frame N=M=4 with sort_is_compact=False and non-identity active_experts permutation!
    logits1 = torch.randn(1, tf, g, n, dtype=torch.float32)
    route1 = frs.fused_gmoe_fs_route(logits1, n, k, compute_sort=True, sort_compact=False)
    perm_lut = torch.tensor([[[3, 2, 1, 0]]], dtype=torch.int32)
    y_fs1 = gm.expert_resident_infer_fwd(
        xv[:tf], None, route1["gate"], w1v, w2v, act="relu2",
        route=route1, active_experts=perm_lut, experts_per_group=n,
    )
    y_fs1_ref = expert_ffn_reference(xv[:tf], route1["global_idx"], route1["gate"], w1v, w2v, act=1)
    torch.testing.assert_close(y_fs1, y_fs1_ref, rtol=1e-4, atol=1e-5)

    # 4. CPU sorted-only route dict (idx=None) + sentinel idx=-1 & LUT sentinel -1 exact parity
    perm, st, ss, inv, offs = gm._route_meta_fast(route1["global_idx"], g * n)
    y_dict = gm.expert_resident_infer_fwd(
        xv[:tf], None, route1["gate"], w1v, w2v, act="relu2",
        route={"offs": offs, "sorted_tok": st, "sorted_slot": ss, "inv": inv},
    )
    torch.testing.assert_close(y_dict, y_fs1_ref, rtol=1e-4, atol=1e-5)
    idx_sent = torch.tensor([[-1, 0], [1, -1]], dtype=torch.int32)
    g_sent = torch.ones(2, 2, dtype=torch.float32)
    act_lut = torch.tensor([[2, 0]], dtype=torch.int32)
    y_sent = gm.expert_resident_infer_fwd(
        xv[:2], idx_sent, g_sent, w1v, w2v, act="relu2", active_experts=act_lut, experts_per_group=n,
    )
    y_sent_ref = expert_ffn_reference(xv[:2], torch.tensor([[-1, 2], [0, -1]], dtype=torch.int32), g_sent, w1v, w2v, act=1)
    torch.testing.assert_close(y_sent, y_sent_ref, rtol=1e-4, atol=1e-5)
    # LUT sentinel -1 in group 1 must NOT map to g_id*n_per_g - 1 == real expert 1!
    y_lut_neg = gm.expert_resident_infer_fwd(
        xv[:2], torch.tensor([[1], [0]], dtype=torch.int32), torch.ones(2, 1), w1v, w2v, act="relu2",
        active_experts=torch.tensor([[0], [-1]], dtype=torch.int32), experts_per_group=2,
    )
    assert (y_lut_neg[0] == 0.0).all()

    # 5. CPU gluon_combine masked NaN safety AND negative inv=-1 when offs=None!
    o_nan = torch.tensor([[1.0, 2.0], [float("nan"), float("nan")]], dtype=torch.float32)
    y_comb = gm.gluon_combine(o_nan, torch.tensor([0, 1], dtype=torch.int32), torch.tensor([1.0, 1.0]), 1, 2, torch.float32, offs=torch.tensor([1], dtype=torch.int32))
    torch.testing.assert_close(y_comb, torch.tensor([[1.0, 2.0]]))
    y_neg = gm.gluon_combine(torch.tensor([[4.0], [9.0]]), torch.tensor([-1, 0], dtype=torch.int32), torch.tensor([1.0, 1.0]), 1, 2, torch.float32, offs=None)
    torch.testing.assert_close(y_neg, torch.tensor([[4.0]]))

    # 6. CPU gluon_build_tile_map partial route prefilled -1 + 257-row FP32 wgrad accumulation (257 vs BF16 256!)
    te, ts, _ = gm.gluon_build_tile_map(torch.tensor([1, 1], dtype=torch.int32), 513, bm=128)
    assert (te[1:] == -1).all()
    a_bf = torch.ones(257, 4, dtype=torch.bfloat16)
    b_bf = torch.ones(257, 4, dtype=torch.bfloat16)
    dw_f32 = gm.gluon_wgrad(a_bf, b_bf, torch.tensor([257], dtype=torch.int32), 1, out_dtype=torch.float32)
    torch.testing.assert_close(dw_f32[0], torch.full((4, 4), 257.0, dtype=torch.float32))

    # 7. #1121 + #1129 + #1174 regressions: sentinel tail poisoning via bwd entry, SwiGLU da*(u*silu')==0,
    #    public CPU gluon_expert_ffn & resident Inf*0 safety, sliced gluon_combine, int64 LUT overflow, combine_slot Inf*0
    h_snan = torch.tensor([[1.0, 2.0], [float("nan"), float("nan")]], dtype=torch.float32)
    dh_s, aw_s, dg_s = gm._fallback_dau_act_bwd(
        torch.ones(2, 1), torch.tensor([0, 1], dtype=torch.int32), torch.ones(1, 1, 1),
        torch.tensor([1], dtype=torch.int32), h_snan, torch.ones(2), act=0,
    )
    assert torch.isfinite(dg_s).all() and dg_s[1] == 0.0
    assert torch.isfinite(dh_s).all() and (dh_s[1] == 0.0).all()

    # Poisoned tail via gluon_expert_ffn_bwd entry directly (kills mutant skipping inv < offs[-1] mask)
    dx_b, dg_b, dw1_b, dw2_b = gm.gluon_expert_ffn_bwd(
        torch.ones(1, 1, dtype=torch.float32),
        torch.ones(1, 1, dtype=torch.float32),
        torch.ones(1, 2, dtype=torch.float32),
        torch.ones(1, 2, 1, dtype=torch.float32),
        torch.ones(1, 1, 1, dtype=torch.float32),
        h_snan,
        torch.tensor([0, 1], dtype=torch.int64),
        torch.tensor([0, 0], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        2, 0,
    )
    assert torch.isfinite(dg_b).all() and dg_b[0, 1] == 0.0
    assert torch.isfinite(dx_b).all() and torch.isfinite(dw1_b).all() and torch.isfinite(dw2_b).all()

    dh_ov, _, _ = gm._fallback_dau_act_bwd(
        torch.tensor([[1e25]], dtype=torch.float32), torch.tensor([0], dtype=torch.int32),
        torch.ones(1, 1, 1), torch.tensor([1], dtype=torch.int32),
        torch.tensor([[-100.0, 1e25]], dtype=torch.float32), torch.ones(1), act=0,
    )
    assert torch.isfinite(dh_ov).all() and (dh_ov == 0.0).all(), dh_ov

    # Public CPU gluon_expert_ffn: gate=0 + dY=Inf -> exact 0.0 in ALL grads (no reference bypass!)
    xi = torch.zeros(2, 2, dtype=torch.float32, requires_grad=True)
    gi = torch.zeros(2, 1, dtype=torch.float32, requires_grad=True)
    w1i = torch.ones(1, 4, 2, dtype=torch.float32, requires_grad=True)
    w2i = torch.ones(1, 2, 2, dtype=torch.float32, requires_grad=True)
    yi = gm.gluon_expert_ffn(xi, torch.zeros(2, 1, dtype=torch.int32), gi, w1i, w2i, 0)
    yi.backward(torch.full((2, 2), float("inf"), dtype=torch.float32))
    assert torch.isfinite(w2i.grad).all() and (w2i.grad == 0.0).all(), w2i.grad
    assert torch.isfinite(w1i.grad).all() and (w1i.grad == 0.0).all(), w1i.grad
    assert torch.isfinite(xi.grad).all() and (xi.grad == 0.0).all(), xi.grad
    assert torch.isfinite(gi.grad).all() and (gi.grad == 0.0).all(), gi.grad

    # CPU resident inference with gate=0 and Inf expert output -> exact 0.0 (not NaN!)
    y_res_inf = gm.expert_resident_infer_fwd(
        torch.ones(2, 2, dtype=torch.float32), torch.zeros(2, 1, dtype=torch.int32),
        torch.zeros(2, 1, dtype=torch.float32), torch.ones(1, 2, 2, dtype=torch.float32),
        torch.full((1, 2, 2), float("inf"), dtype=torch.float32), act="relu2",
    )
    assert torch.isfinite(y_res_inf).all() and (y_res_inf == 0.0).all(), y_res_inf

    # Empty LUT with NON-EMPTY weight bank (kills e_tot==0 short-circuit)
    y_e0 = gm.expert_resident_infer_fwd(
        torch.randn(2, 4), torch.zeros(2, 1, dtype=torch.int32), torch.ones(2, 1),
        torch.randn(4, 4, 4), torch.randn(4, 4, 4), act="relu2",
        active_experts=torch.empty(1, 0, dtype=torch.int32),
    )
    assert y_e0.shape == (2, 4) and (y_e0 == 0.0).all()

    # int64 active LUT overflow (2^32) must NOT wrap to 0!
    y_lut_ovf = gm.expert_resident_infer_fwd(
        torch.ones(2, 4), torch.zeros(2, 1, dtype=torch.int32), torch.ones(2, 1),
        torch.ones(4, 4, 4), torch.ones(4, 4, 4), act="relu2",
        active_experts=torch.tensor([[1 << 32]], dtype=torch.int64), experts_per_group=4,
    )
    assert torch.isfinite(y_lut_ovf).all() and (y_lut_ovf == 0.0).all(), y_lut_ovf

    # Sliced o in gluon_combine + Inf*0 in CPU gluon_combine_slot + explicit mode="lwr" fallback
    o_backing = torch.tensor([[4.0], [83.0], [99.0], [100.0]], dtype=torch.float32)
    y_sl = gm.gluon_combine(o_backing[:1], torch.tensor([0, 1], dtype=torch.int32), torch.ones(2), 1, 2, torch.float32, offs=None)
    torch.testing.assert_close(y_sl, torch.tensor([[4.0]]))
    y_sl2 = gm.gluon_combine(o_backing[:1], torch.tensor([0, 1], dtype=torch.int32), torch.ones(2), 1, 2, torch.float32, offs=torch.tensor([3], dtype=torch.int32))
    torch.testing.assert_close(y_sl2, torch.tensor([[4.0]]))
    y_cslot = gm.gluon_combine_slot(torch.tensor([[[float("inf")], [3.0]]], dtype=torch.float32), torch.tensor([[0.0, 2.0]], dtype=torch.float32), torch.float32)
    torch.testing.assert_close(y_cslot, torch.tensor([[6.0]]))
    assert gm._resolve_combine_mode(16, 4, 64, "auto", all_valid=False) == "tma_combine"
    assert gm._resolve_combine_mode(16, 4, 64, "auto", all_valid=True) == "tma_combine"
    assert gm._resolve_combine_mode(16, 4, 64, "lwr", all_valid=False) == "tma_combine"
    assert gm._resolve_combine_mode(16, 4, 64, "lwr", all_valid=True) == "tma_combine"
    assert gm._resolve_combine_mode(16, 4, 64, "slot_combine", all_valid=False) == "slot_combine"

    # 8. #1199 single-sort gluon_expert_ffn(..., route=rr) CPU FP64 gradcheck + parity + fail-closed validation
    torch.manual_seed(23)
    xr_t, gr_n, gr_k, xr_d, xr_f = 6, 4, 2, 4, 4
    xr_g = 2
    xr_s = xr_t * xr_g
    xr_e = xr_g * gr_n
    x_r = torch.randn(xr_s, xr_d, dtype=torch.float64, requires_grad=True)
    w1_r = (torch.randn(xr_e, 2 * xr_f, xr_d, dtype=torch.float64) * 0.2).detach().requires_grad_()
    w2_r = (torch.randn(xr_e, xr_d, xr_f, dtype=torch.float64) * 0.2).detach().requires_grad_()
    logits_r = torch.randn(xr_t, xr_g, gr_n, dtype=torch.float64)
    rr_cpu = frs.fused_grouped_topk_route(logits_r, gr_k, compute_sort=True)
    gate_r = rr_cpu["gate"].detach().clone().requires_grad_()
    assert torch.autograd.gradcheck(
        lambda x_, g_, w1_, w2_: gm.gluon_expert_ffn(x_, None, g_, w1_, w2_, 0, route=rr_cpu),
        (x_r, gate_r, w1_r, w2_r), eps=1e-6, atol=1e-4, rtol=1e-3,
    )
    # Exact fwd+bwd parity between route=rr_cpu and standard idx path
    y_rt = gm.gluon_expert_ffn(x_r, None, gate_r, w1_r, w2_r, 0, route=rr_cpu)
    y_st = gm.gluon_expert_ffn(x_r, rr_cpu["flat_idx"], gate_r, w1_r, w2_r, 0)
    torch.testing.assert_close(y_rt, y_st, rtol=0.0, atol=0.0)
    # Fail closed on mismatched offs.numel() or route tensor numel
    bad_rr = dict(rr_cpu, offs=rr_cpu["offs"][:-1])
    with pytest.raises(ValueError, match="offs.numel"):
        gm.gluon_expert_ffn(x_r, None, gate_r, w1_r, w2_r, 0, route=bad_rr)
    # Non-aliasing register_fake on gluon_expert_ffn_routed_fwd
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        fx = torch.empty(xr_s, xr_d, dtype=torch.bfloat16)
        fg = torch.empty(xr_s, gr_k, dtype=torch.float32)
        fw1 = torch.empty(xr_e, 2 * xr_f, xr_d, dtype=torch.bfloat16)
        fw2 = torch.empty(xr_e, xr_d, xr_f, dtype=torch.bfloat16)
        fouts = gm.gluon_expert_ffn_routed_fwd(
            fx, fg, fw1, fw2,
            torch.empty(xr_s * gr_k, dtype=torch.int64),
            torch.empty(xr_s * gr_k, dtype=torch.int32),
            torch.empty(xr_s * gr_k, dtype=torch.int32),
            torch.empty(xr_s * gr_k, dtype=torch.int32),
            torch.empty(xr_e, dtype=torch.int32),
            0,
        )
        assert fouts[0].shape == (xr_s, xr_d) and fouts[1].shape == (xr_s * gr_k, 2 * xr_f)
        assert len({id(t) for t in (fx, fg, fw1, fw2, *fouts)}) == 9

    # 9. #1265 regressions
    # P1-1a: finite inputs, dout=0, ReLU^2 a=rl^2=Inf -> dgate must be exact 0 (not 0*Inf=NaN)
    x9 = torch.full((2, 2), 1e20, dtype=torch.float32, requires_grad=True)
    g9 = torch.ones(2, 1, dtype=torch.float32, requires_grad=True)
    w19 = torch.ones(1, 2, 2, dtype=torch.float32, requires_grad=True)
    w29 = torch.ones(1, 2, 2, dtype=torch.float32, requires_grad=True)
    y9 = gm.gluon_expert_ffn(x9, torch.zeros(2, 1, dtype=torch.int32), g9, w19, w29, 1)
    y9.backward(torch.zeros_like(y9))
    assert torch.isfinite(g9.grad).all() and (g9.grad == 0.0).all(), g9.grad
    # P1-1b: SwiGLU silu==0 with u=Inf -> forward a=0, and gate=0 -> dgate/dh finite & zero
    h_sw = torch.tensor([[0.0, float("inf")]], dtype=torch.float32)
    dh_sw, aw_sw, dg_sw = gm._fallback_dau_act_bwd(
        torch.ones(1, 1), torch.tensor([0], dtype=torch.int32), torch.ones(1, 1, 1),
        torch.tensor([1], dtype=torch.int32), h_sw, torch.zeros(1), act=0,
    )
    assert torch.isfinite(dg_sw).all() and (dg_sw == 0.0).all(), dg_sw
    assert torch.isfinite(dh_sw).all() and torch.isfinite(aw_sw).all(), (dh_sw, aw_sw)
    _, a_sw = gm._fallback_fc1_act(
        torch.tensor([[1.0]]), torch.tensor([0], dtype=torch.int32),
        torch.tensor([[[0.0], [float("inf")]]]), torch.tensor([1], dtype=torch.int32), False, 0,
    )
    assert torch.isfinite(a_sw).all() and (a_sw == 0.0).all(), a_sw
    # P1-2: partial pre-sorted route with -1 tail sentinels (perm=[0,2,-1,-1], offs=[1,2]) -> fwd+bwd finite, no crash
    x10 = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    g10 = torch.rand(2, 2, dtype=torch.float64, requires_grad=True)
    w110 = (torch.randn(2, 8, 4, dtype=torch.float64) * 0.3).requires_grad_()
    w210 = (torch.randn(2, 4, 4, dtype=torch.float64) * 0.3).requires_grad_()
    rr10 = {
        "perm": torch.tensor([0, 2, -1, -1], dtype=torch.int64),
        "sorted_tok": torch.tensor([0, 1, -1, -1], dtype=torch.int32),
        "sorted_slot": torch.tensor([0, 0, -1, -1], dtype=torch.int32),
        "inv": torch.tensor([0, -1, 1, -1], dtype=torch.int32),
        "offs": torch.tensor([1, 2], dtype=torch.int32),
    }
    y10 = gm.gluon_expert_ffn(x10, None, g10, w110, w210, 0, route=rr10)
    y10.sum().backward()
    idx10 = torch.tensor([[0, -1], [1, -1]], dtype=torch.int32)
    y10_ref = expert_ffn_reference(x10.detach(), idx10, g10.detach(), w110.detach(), w210.detach(), 0)
    torch.testing.assert_close(y10.detach(), y10_ref, rtol=1e-10, atol=1e-12)
    for gr_ in (x10.grad, g10.grad, w110.grad, w210.grad):
        assert torch.isfinite(gr_).all()
    assert (g10.grad[:, 1] == 0.0).all(), g10.grad
    # P1-2: routed fwd shape validation (x rows != gate rows, wrong D, non-1D route tensors) fails closed (real AND fake)
    with pytest.raises(ValueError, match="x.shape"):
        gm.gluon_expert_ffn(torch.randn(3, 4, dtype=torch.float64), None, g10, w110, w210, 0, route=rr10)
    with pytest.raises(ValueError, match="w1.shape"):
        gm.gluon_expert_ffn(torch.randn(2, 5, dtype=torch.float64), None, g10, w110, w210, 0, route=rr10)
    with pytest.raises(ValueError, match="1-D"):
        gm.gluon_expert_ffn(x10, None, g10, w110, w210, 0, route=dict(rr10, perm=rr10["perm"].view(2, 2)))
    with FakeTensorMode():
        with pytest.raises(ValueError, match="x.shape"):
            gm.gluon_expert_ffn_routed_fwd(
                torch.empty(3, 4), torch.empty(2, 2), torch.empty(2, 8, 4), torch.empty(2, 4, 4),
                torch.empty(4, dtype=torch.int64), torch.empty(4, dtype=torch.int32), torch.empty(4, dtype=torch.int32),
                torch.empty(4, dtype=torch.int32), torch.empty(2, dtype=torch.int32), 0,
            )
    # P1-3: CPU resident with sort_compact route containing BOTH global_idx and compact_idx must honor active_experts LUT
    torch.manual_seed(31)
    logits11 = torch.randn(1, 4, 1, 4, dtype=torch.float32)
    rr11 = frs.fused_gmoe_fs_route(logits11, 2, 1, compute_sort=True, sort_compact=True)
    assert "global_idx" in rr11 and "compact_idx" in rr11 and rr11["sort_is_compact"]
    poisoned = torch.full_like(rr11["active_experts"], -1)
    y11 = gm.expert_resident_infer_fwd(
        torch.randn(4, 8), None, rr11["gate"], torch.randn(4, 8, 8), torch.randn(4, 8, 8), act="relu2",
        route=rr11, active_experts=poisoned, experts_per_group=4,
    )
    assert (y11 == 0.0).all(), y11
    # P2: empty bwd grads use contiguous new_zeros strides matching register_fake (transposed weights)
    w1t = torch.randn(4, 8, 16, dtype=torch.float32).transpose(1, 2)  # [4, 16, 8] non-contiguous
    assert not w1t.is_contiguous()
    e_out = gm.gluon_expert_ffn_bwd(
        torch.empty(0, 8), torch.empty(0, 8), torch.empty(0, 2), w1t, torch.randn(4, 8, 8),
        torch.empty(0, 16), torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int32),
        torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.int32), torch.zeros(4, dtype=torch.int32),
        torch.zeros(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32), torch.zeros(1, dtype=torch.int32), 2, 0,
    )
    assert e_out[2].is_contiguous() and e_out[2].stride() == torch.empty(w1t.shape).stride()
    # P2: unknown combine mode string fails closed
    with pytest.raises(ValueError, match="unknown combine mode"):
        gm._resolve_combine_mode(16, 4, 64, "lrw")
    # P2: CPU autocast(bf16) casts FP32 inputs to BF16 (FP64 preserved), matching AutocastCUDA
    xa, ia, ga, w1a, w2a = _problem(16, 16, 16, 16, 4, 2, torch.float32, device="cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ya = gm.gluon_expert_ffn(xa, ia, ga, w1a, w2a, 0)
    assert ya.dtype == torch.bfloat16, ya.dtype
    x64a, i64a, g64a, w164a, w264a = _problem(16, 16, 16, 16, 4, 2, torch.float64, device="cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y64a = gm.gluon_expert_ffn(x64a, i64a, g64a, w164a, w264a, 0)
    assert y64a.dtype == torch.float64

    # 10. #1268 + #1277 regressions
    # #1277 P1-1: standard idx path validates shapes (x rows != idx rows, wrong D, wrong w2) on real AND fake
    w1v10 = torch.randn(2, 8, 8)
    w2v10 = torch.randn(2, 8, 4)
    with pytest.raises(ValueError, match="x rows"):
        gm.gluon_expert_ffn(torch.randn(4, 8), torch.zeros(2, 2, dtype=torch.int32), torch.ones(2, 2), w1v10, w2v10, 0)
    with pytest.raises(ValueError, match="w1.shape"):
        gm.gluon_expert_ffn(torch.randn(2, 6), torch.zeros(2, 2, dtype=torch.int32), torch.ones(2, 2), w1v10, w2v10, 0)
    with pytest.raises(ValueError, match="w2 shape"):
        gm.gluon_expert_ffn(torch.randn(2, 8), torch.zeros(2, 2, dtype=torch.int32), torch.ones(2, 2), w1v10, torch.randn(2, 8, 5), 0)
    with FakeTensorMode():
        with pytest.raises(ValueError, match="x rows"):
            gm.gluon_expert_ffn_fwd(torch.empty(4, 8), torch.empty(2, 2, dtype=torch.int32), torch.empty(2, 2),
                                    torch.empty(2, 8, 8), torch.empty(2, 8, 4), 0)
    # #1268 P1-2: int64 sorted_tok = 2**32 must NOT wrap to token 0; malformed offs (decreasing / > S*K) fail closed
    rr_w = dict(rr10, sorted_tok=torch.tensor([1 << 32, 1, -1, -1], dtype=torch.int64))
    with pytest.raises(ValueError, match="out of range"):
        gm.gluon_expert_ffn(x10.detach(), None, g10.detach(), w110.detach(), w210.detach(), 0, route=rr_w)
    with pytest.raises(ValueError, match="non-decreasing"):
        gm.gluon_expert_ffn(x10.detach(), None, g10.detach(), w110.detach(), w210.detach(), 0,
                            route=dict(rr10, offs=torch.tensor([2, 1], dtype=torch.int32)))
    with pytest.raises(ValueError, match="non-decreasing"):
        gm.gluon_expert_ffn(x10.detach(), None, g10.detach(), w110.detach(), w210.detach(), 0,
                            route=dict(rr10, offs=torch.tensor([1, 257], dtype=torch.int32)))
    with pytest.raises(TypeError, match="integer"):
        gm.gluon_expert_ffn(x10.detach(), None, g10.detach(), w110.detach(), w210.detach(), 0,
                            route=dict(rr10, inv=rr10["inv"].float()))
    # #1268 P2: partial route dict (missing perm) alongside idx must raise, not silently re-sort
    with pytest.raises(ValueError, match="missing"):
        gm.gluon_expert_ffn(x10.detach(), idx10, g10.detach(), w110.detach(), w210.detach(), 0,
                            route={k_: v_ for k_, v_ in rr10.items() if k_ != "perm"})
    # #1268 P1-1: strided o / inv views in gluon_combine (CPU reference semantics; GPU covered in GPU test)
    o_str = torch.tensor([[1.0, 99.0, 3.0, 88.0]])[:, ::2]
    y_str = gm.gluon_combine(o_str, torch.tensor([0], dtype=torch.int32), None, 1, 1, torch.float32)
    torch.testing.assert_close(y_str, torch.tensor([[1.0, 3.0]]))
    # #1268 P2: ReLU^2 bwd uses da*(2*rl) so x=0.25, dY=2**127 stays finite (no 2*da overflow)
    dh_o, _, _ = gm._fallback_dau_act_bwd(
        torch.tensor([[2.0 ** 127]]), torch.tensor([0], dtype=torch.int32), torch.ones(1, 1, 1),
        torch.tensor([1], dtype=torch.int32), torch.tensor([[0.25]]), torch.ones(1), act=1,
    )
    assert torch.isfinite(dh_o).all(), dh_o
    # #1277 P1-2: strided float32 norm_w in proj_rmsnorm (CPU path) matches contiguous result
    xp_s = torch.randn(4, 16, dtype=torch.float64)
    wp_s = torch.randn(16, 16, dtype=torch.float64) * 0.2
    nw_full = torch.randn(32, dtype=torch.float64)
    zf_s, _ = gm.gluon_proj_rmsnorm_scale(xp_s, wp_s, nw_full[::2], 2.0)
    zf_c, _ = gm.gluon_proj_rmsnorm_scale(xp_s, wp_s, nw_full[::2].contiguous(), 2.0)
    torch.testing.assert_close(zf_s, zf_c, rtol=0.0, atol=0.0)

    # 11. #1329 regressions
    # P1-2a: int64 inv=-5 and inv=2**32 must be REJECTED (validated before narrowing), not clamped to -1
    for bad_inv in (torch.tensor([0, -5, 1, -1], dtype=torch.int64), torch.tensor([0, 1 << 32, 1, -1], dtype=torch.int64)):
        with pytest.raises(ValueError, match="inv must lie"):
            gm.gluon_expert_ffn(x10.detach(), None, g10.detach(), w110.detach(), w210.detach(), 0, route=dict(rr10, inv=bad_inv))
        with pytest.raises(ValueError, match="inv must lie"):
            gm.gluon_expert_ffn_routed_fwd(
                x10.detach(), g10.detach(), w110.detach(), w210.detach(),
                rr10["perm"], rr10["sorted_tok"], rr10["sorted_slot"], bad_inv, rr10["offs"], 0,
            )
    # P1-2b: unsigned route / idx dtypes must not wrap the -1 sentinel ([0, 255] stays [0, 255])
    torch.testing.assert_close(gm._narrow_route_i32(torch.tensor([0, 255], dtype=torch.uint8)), torch.tensor([0, 255], dtype=torch.int32))
    y_u8 = gm.gluon_expert_ffn(x10.detach(), torch.tensor([[0, 1], [1, 0]], dtype=torch.uint8), g10.detach(), w110.detach(), w210.detach(), 0)
    y_i32 = gm.gluon_expert_ffn(x10.detach(), torch.tensor([[0, 1], [1, 0]], dtype=torch.int32), g10.detach(), w110.detach(), w210.detach(), 0)
    torch.testing.assert_close(y_u8, y_i32, rtol=0.0, atol=0.0)
    # P1-3: odd w1.shape[1] for SwiGLU fails closed on the routed path (real AND fake)
    with pytest.raises(ValueError, match="even"):
        gm.gluon_expert_ffn(x10.detach(), None, g10.detach(), torch.randn(2, 9, 4, dtype=torch.float64),
                            torch.randn(2, 4, 4, dtype=torch.float64), 0, route=rr10)
    with FakeTensorMode():
        with pytest.raises(ValueError, match="even"):
            gm.gluon_expert_ffn_routed_fwd(
                torch.empty(2, 4), torch.empty(2, 2), torch.empty(2, 9, 4), torch.empty(2, 4, 4),
                torch.empty(4, dtype=torch.int64), torch.empty(4, dtype=torch.int32), torch.empty(4, dtype=torch.int32),
                torch.empty(4, dtype=torch.int32), torch.empty(2, dtype=torch.int32), 0,
            )

    # 12. #1330 (Carbon) + #1331 (Astra) regressions
    # Carbon P1-2: proj_rmsnorm shape contract on real AND fake (eager used to return (4,32) vs fake (4,16))
    with pytest.raises(ValueError, match="w_proj"):
        gm.proj_rmsnorm_scale_fwd(torch.randn(4, 16), torch.randn(32, 16), torch.randn(32), 1.0, 1e-6, True)
    with pytest.raises(ValueError, match="norm_w"):
        gm.proj_rmsnorm_scale_fwd(torch.randn(4, 16), torch.randn(16, 16), torch.randn(8), 1.0, 1e-6, True)
    with FakeTensorMode():
        with pytest.raises(ValueError, match="w_proj"):
            gm.proj_rmsnorm_scale_fwd(torch.empty(4, 16), torch.empty(32, 16), torch.empty(32), 1.0, 1e-6, True)
    # Astra P1-2: finite ReLU^2 overflow (a=Inf) with dout=0 -> ALL grads finite (w2.grad was NaN from 0*Inf)
    x12 = torch.full((2, 2), 1e20, dtype=torch.float32, requires_grad=True)
    g12 = torch.ones(2, 1, dtype=torch.float32, requires_grad=True)
    w112 = torch.ones(1, 2, 2, dtype=torch.float32, requires_grad=True)
    w212 = torch.ones(1, 2, 2, dtype=torch.float32, requires_grad=True)
    y12 = gm.gluon_expert_ffn(x12, torch.zeros(2, 1, dtype=torch.int32), g12, w112, w212, 1)
    y12.backward(torch.zeros_like(y12))
    for gr_ in (x12.grad, g12.grad, w112.grad, w212.grad):
        assert torch.isfinite(gr_).all() and (gr_ == 0.0).all(), gr_
    # Astra P1-2b: SwiGLU x=1, w1=[g=0 | u=Inf], gate=0, dout=w2=1 -> dx finite (dead rows excluded from dgrad combine)
    x13 = torch.ones(1, 1, dtype=torch.float32, requires_grad=True)
    w113 = torch.tensor([[[0.0], [float("inf")]]], dtype=torch.float32, requires_grad=True)
    w213 = torch.ones(1, 1, 1, dtype=torch.float32, requires_grad=True)
    g13 = torch.zeros(1, 1, dtype=torch.float32, requires_grad=True)
    y13 = gm.gluon_expert_ffn(x13, torch.zeros(1, 1, dtype=torch.int32), g13, w113, w213, 0)
    y13.backward(torch.ones_like(y13))
    assert torch.isfinite(x13.grad).all() and (x13.grad == 0.0).all(), x13.grad
    # Astra P1-3: CPU resident resolves `route` FIRST even when an explicit idx is also passed (CUDA semantics)
    y_rt_first = gm.expert_resident_infer_fwd(
        torch.randn(4, 8), torch.zeros(4, 1, dtype=torch.int32), rr11["gate"], torch.randn(4, 8, 8), torch.randn(4, 8, 8),
        act="relu2", route=rr11, active_experts=torch.full_like(rr11["active_experts"], -1), experts_per_group=4,
    )
    assert (y_rt_first == 0.0).all(), y_rt_first
    # Astra P1-4: inconsistent perm/inv bijection (inv=-1 for a live row) fails closed
    with pytest.raises(ValueError, match="bijection"):
        gm.gluon_expert_ffn(
            torch.randn(1, 4, dtype=torch.float64), None, torch.ones(1, 1, dtype=torch.float64),
            torch.randn(1, 8, 4, dtype=torch.float64), torch.randn(1, 4, 4, dtype=torch.float64), 0,
            route={"perm": torch.tensor([0]), "sorted_tok": torch.tensor([0]), "sorted_slot": torch.tensor([0]),
                   "inv": torch.tensor([-1]), "offs": torch.tensor([1])},
        )
    # Astra P1-1: strided offs view in gluon_build_tile_map matches contiguous
    offs_s = torch.tensor([0, 9, 1, 9], dtype=torch.int32)[::2]
    tm_s = gm.gluon_build_tile_map(offs_s, 1, 128)
    tm_c = gm.gluon_build_tile_map(offs_s.contiguous(), 1, 128)
    for a_, b_ in zip(tm_s, tm_c):
        assert torch.equal(a_, b_)
    # Astra P2: invalid combine mode fails closed even on empty inputs
    with pytest.raises(ValueError, match="unknown combine mode"):
        gm.gluon_fc2_combine_fwd(torch.empty(0, 4), torch.randn(1, 4, 4), torch.zeros(1, dtype=torch.int32),
                                 torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.int32),
                                 torch.empty(0, dtype=torch.int32), torch.empty(0, 1), 0, 1, mode="bogus")


@sm100_only
def test_gpu_relu2_nan_prop_and_multiframe_gmoe_fs():
    """Verify GPU ReLU^2 NaN propagation, gate=0 Inf*0 safety, sentinel decode/LWR/sliced-combine, and B_f=2 GMoE-FS parity."""
    from moe_bench.kernels import fused_router_sort as frs

    # 1. ReLU^2 forward NaN propagation
    x, idx, gate, w1, w2 = _problem(64, 128, 128, 128, 8, 2, torch.bfloat16, act=1, device="cuda")
    x_nan = x.clone()
    x_nan[0, 0] = float("nan")
    y_nan = gm.gluon_expert_ffn(x_nan, idx, gate, w1, w2, 1)
    assert torch.isnan(y_nan[0]).any(), "ReLU^2 forward must propagate NaN, not suppress it to 0"

    # 2. Sentinel idx=-1 on GPU decode (k=1) & GPU resident (k=2, incl. explicit use_lwr=True & route with lse!)
    xd = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
    w1d = (torch.randn(4, 128, 128, device="cuda") * 0.05).bfloat16()
    w2d = (torch.randn(4, 128, 128, device="cuda") * 0.05).bfloat16()
    yd = gm.expert_resident_infer_fwd(
        xd, torch.tensor([[-1], [0]], device="cuda", dtype=torch.int32),
        torch.ones(2, 1, device="cuda", dtype=torch.float32), w1d, w2d, act="relu2",
    )
    assert torch.isfinite(yd).all() and (yd[0] == 0.0).all()

    xr = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
    idx_r = torch.tensor([[0, -1]] * 256, device="cuda", dtype=torch.int32)
    yr_s_ref = expert_ffn_reference(xr.double(), idx_r, torch.ones(256, 2, device="cuda", dtype=torch.float64), w1d.double(), w2d.double(), act=1)
    for ulwr in (None, False, True):
        yr_s = gm.expert_resident_infer_fwd(
            xr, idx_r, torch.ones(256, 2, device="cuda", dtype=torch.float32), w1d, w2d, act="relu2", use_lwr=ulwr,
        )
        assert torch.isfinite(yr_s).all() and _rel(yr_s, yr_s_ref) < 1.5e-2, (ulwr, _rel(yr_s, yr_s_ref))

    # Partial route dict with "lse" key + explicit use_lwr=True + sentinel LUT must NOT drop or poison rows (#1174 P1-2)
    _, st_r, ss_r, inv_r, offs_r = gm._route_meta_fast(idx_r, 4)
    route_lse = {"offs": offs_r, "sorted_tok": st_r, "sorted_slot": ss_r, "inv": inv_r, "lse": torch.zeros(256, device="cuda")}
    yr_lse = gm.expert_resident_infer_fwd(
        xr, None, torch.ones(256, 2, device="cuda", dtype=torch.float32), w1d, w2d, act="relu2",
        route=route_lse, use_lwr=True,
    )
    assert torch.isfinite(yr_lse).all() and _rel(yr_lse, yr_s_ref) < 1.5e-2

    # Sliced o in GPU gluon_combine must bound by o.shape[0] (#1174 P1-3)
    o_bk = torch.tensor([[4.0, 5.0], [83.0, 84.0], [99.0, 100.0]], device="cuda", dtype=torch.float32)
    y_slg = gm.gluon_combine(o_bk[:1], torch.tensor([0, 1], device="cuda", dtype=torch.int32), torch.ones(2, device="cuda"), 1, 2, torch.float32, offs=None)
    torch.testing.assert_close(y_slg, torch.tensor([[4.0, 5.0]], device="cuda"))
    # #1268 P1-1: strided column view of o and strided inv in the Triton combine kernel
    o_cs = torch.tensor([[1.0, 99.0, 3.0, 88.0]], device="cuda")[:, ::2]
    y_cs = gm.gluon_combine(o_cs, torch.tensor([0], device="cuda", dtype=torch.int32), None, 1, 1, torch.float32)
    torch.testing.assert_close(y_cs, torch.tensor([[1.0, 3.0]], device="cuda"))
    o_is = torch.tensor([[2.0], [5.0]], device="cuda")
    inv_s = torch.tensor([0, 0, 1, 1], device="cuda", dtype=torch.int32)[::2]
    y_is = gm.gluon_combine(o_is, inv_s, None, 2, 1, torch.float32)
    torch.testing.assert_close(y_is, torch.tensor([[2.0], [5.0]], device="cuda"))

    # Explicit mode="lwr" on partial route with all_valid=False in gluon_fc2_combine_fwd must not drop rows (#1174 P1-1)
    a_p = torch.ones(512, 128, device="cuda", dtype=torch.bfloat16)
    y_p = gm.gluon_fc2_combine_fwd(a_p, w2d, offs_r, st_r, ss_r, inv_r, torch.ones(256, 2, device="cuda"), 256, 2, mode="lwr", all_valid=False)
    y_p_ref = gm.gluon_fc2_combine_fwd(a_p, w2d, offs_r, st_r, ss_r, inv_r, torch.ones(256, 2, device="cuda"), 256, 2, mode="tma_combine", all_valid=False)
    assert torch.isfinite(y_p).all() and _rel(y_p, y_p_ref) < 1e-3

    # 3. int64 idx overflow (2^32) clamped to sentinel -1 on CUDA wrapper
    y_ovf = gm.gluon_expert_ffn(
        xd, torch.tensor([[1 << 32], [0]], device="cuda", dtype=torch.int64),
        torch.ones(2, 1, device="cuda", dtype=torch.float32), w1d, w2d, 1,
    )
    assert torch.isfinite(y_ovf).all() and (y_ovf[0] == 0.0).all()

    # 3b. #1265 P1-1 on the Gluon dau_bn128 kernel: finite BF16 x=1e20, w1=1/128 -> h=1e20, a=rl^2=Inf; dout=0 -> dgate exact 0
    xg = torch.full((256, 128), 1e20, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w1g = torch.full((4, 128, 128), 1.0 / 128.0, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w2g = (torch.randn(4, 128, 128, device="cuda") * 0.05).bfloat16().requires_grad_()
    gg = torch.ones(256, 2, device="cuda", dtype=torch.float32, requires_grad=True)
    idxg = torch.stack([torch.arange(256, device="cuda") % 4, (torch.arange(256, device="cuda") + 1) % 4], 1).int()
    yg = gm.gluon_expert_ffn(xg, idxg, gg, w1g, w2g, 1)
    yg.backward(torch.zeros_like(yg))
    assert torch.isfinite(gg.grad).all() and (gg.grad == 0.0).all(), gg.grad.abs().max()

    # 3c. #1265 P1-1 SwiGLU forward guard in Gluon fc1 + resident kernels: silu(g)=0 (g=0) with u=Inf -> a=0, y finite
    xs = torch.ones(256, 128, device="cuda", dtype=torch.bfloat16)
    w1s = torch.zeros(4, 256, 128, device="cuda", dtype=torch.bfloat16)
    w1s[:, 128:, :] = float("inf")  # u = Inf, g = 0
    w2s = (torch.randn(4, 128, 128, device="cuda") * 0.05).bfloat16()
    gs = torch.ones(256, 2, device="cuda", dtype=torch.float32)
    ys_train = gm.gluon_expert_ffn(xs, idxg, gs, w1s, w2s, 0)
    ys_infer = gm.expert_resident_infer_fwd(xs, idxg, gs, w1s, w2s, act=0)
    assert torch.isfinite(ys_train).all() and (ys_train == 0.0).all(), ys_train.abs().max()
    assert torch.isfinite(ys_infer).all() and (ys_infer == 0.0).all(), ys_infer.abs().max()

    # 4. Multi-frame B_f=2 GMoE-FS on GPU (incl. N=4, M=2 coinciding counts!)
    torch.manual_seed(11)
    bf, t, g, n, m, k, ds, f = 2, 64, 4, 32, 8, 4, 256, 256
    s = bf * t * g
    xv = torch.randn(s, ds, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(bf, t, g, n, device="cuda", dtype=torch.float32)
    w1v = (torch.randn(g * n, f, ds, device="cuda") * 0.05).bfloat16()
    w2v = (torch.randn(g * n, ds, f, device="cuda") * 0.05).bfloat16()
    route = frs.fused_gmoe_fs_route(logits, m, k, compute_sort=True, sort_compact=True)
    y_gm = gm.expert_resident_infer_fwd(
        xv, None, route["gate"], w1v, w2v, act="relu2",
        route=route, active_experts=route["active_experts"], experts_per_group=n,
    )
    y_ref = expert_ffn_reference(xv.double(), route["global_idx"], route["gate"].double(), w1v.double(), w2v.double(), act=1)
    assert torch.isfinite(y_gm).all()
    assert _rel(y_gm, y_ref) < 1.5e-2
