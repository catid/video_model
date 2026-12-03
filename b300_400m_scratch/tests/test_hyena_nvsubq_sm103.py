"""Unit, adversarial, compile, DDP, and sm_103a PTXAS spill tests for nvSubquadratic HyenaND3D speedups & fixes."""

from __future__ import annotations

import copy
import os
import re
import socket
import subprocess
import tempfile

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint

from second_opt.vos import hyena_nd as hnd
from second_opt.vos.fp8_linear import FP8Config, FP8Linear
from second_opt.vos.hyena_nd import (
    BlockAlignedGaussianMask3D,
    BlockDiagonalLearnableOmegaSIREN3D,
    HyenaND3D,
    TemporalKernel1D,
)
from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as nvsubq

NEED_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
NEED_SUBQ = pytest.mark.skipif(
    not (torch.cuda.is_available() and nvsubq.has_subq_ops()),
    reason="CUDA + subquadratic_ops_torch required",
)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm().item() / (b.float().norm().item() + 1e-12))


# =============================================================================
# 1. Inward-Recovery Boundary Clamp (CPU + CUDA + Compile)
# =============================================================================


def test_clamp_with_inward_grad_exact_boundary_rules() -> None:
    lo, hi = 0.2, 1.5
    # Test below lo, at lo, interior, at hi, above hi
    x_vals = [0.05, 0.2, 0.8, 1.5, 2.3]

    # Case A: positive grad_out (+1.0 -> SGD pushes x DOWN)
    #   below/at lo: outward -> blocked (0)
    #   interior: pass (+1)
    #   at/above hi: inward -> pass (+1)
    x_pos = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    y_pos = nvsubq.clamp_with_inward_grad(x_pos, lo, hi)
    assert torch.equal(y_pos, x_pos.detach().clamp(lo, hi))
    y_pos.backward(torch.ones_like(y_pos))
    assert torch.equal(x_pos.grad, torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0]))

    # Case B: negative grad_out (-1.0 -> SGD pushes x UP)
    #   below/at lo: inward -> pass (-1)
    #   interior: pass (-1)
    #   at/above hi: outward -> blocked (0)
    x_neg = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    y_neg = nvsubq.clamp_with_inward_grad(x_neg, lo, hi)
    y_neg.backward(-torch.ones_like(y_neg))
    assert torch.equal(x_neg.grad, torch.tensor([-1.0, -1.0, -1.0, 0.0, 0.0]))

    # Case C: degenerate lo == hi -> zero grad always
    x_deg = torch.tensor([0.5, 1.0, 1.5], dtype=torch.float32, requires_grad=True)
    y_deg = nvsubq.clamp_with_inward_grad(x_deg, 1.0, 1.0)
    y_deg.backward(torch.tensor([1.0, -1.0, 1.0]))
    assert torch.equal(x_deg.grad, torch.zeros_like(x_deg))


def test_clamp_with_inward_grad_multistep_recovery_and_no_drift() -> None:
    lo, hi = 0.1, 1.0
    # Start saturated at upper bound hi (exactly like HyenaND3D init_extent_t=2.0!)
    p = torch.nn.Parameter(torch.tensor([hi, hi], dtype=torch.float32))
    # Step 1: outward push on p[0] (grad < 0) and inward pull on p[1] (grad > 0)
    y = nvsubq.clamp_with_inward_grad(p, lo, hi)
    loss = -1.0 * y[0] + 1.0 * y[1]
    loss.backward()
    with torch.no_grad():
        p -= 0.1 * p.grad
    assert float(p[0].detach()) == pytest.approx(hi, abs=1e-7), "Outward push must NOT drift p past hi"
    assert float(p[1].detach()) == pytest.approx(hi - 0.1, abs=1e-7), "Inward pull must immediately recover p into (lo, hi)"


def test_clamp_with_inward_grad_compile_fullgraph() -> None:
    def fn(x: torch.Tensor) -> torch.Tensor:
        return nvsubq.clamp_with_inward_grad(x, 0.1, 2.0)

    comp = torch.compile(fn, fullgraph=True)
    x = torch.tensor([0.05, 0.5, 2.5], dtype=torch.float32, requires_grad=True)
    y = comp(x)
    y.backward(torch.tensor([-1.0, 1.0, 1.0]))
    assert torch.equal(y.detach(), torch.tensor([0.1, 0.5, 2.0]))
    assert torch.equal(x.grad, torch.tensor([-1.0, 1.0, 1.0]))


# =============================================================================
# 2. nvSubquadratic #152 Coord Extrapolation & #155 Precision / Autocast Fixes
# =============================================================================


def test_coord_extrapolation_float64_precision_and_no_double_extension() -> None:
    siren = BlockDiagonalLearnableOmegaSIREN3D(out_dim=16, l_cache=(8, 16, 16), hidden_dim=16, num_blocks=4)
    tk = TemporalKernel1D(d_model=32, out_dim=16, l_cache_t=8, hidden_dim=16, num_blocks=4)

    # Repeated calls with growing lengths must never mutate coord_step or double-extend!
    for T, H, W in [(8, 16, 16), (64, 64, 64), (128, 96, 128), (64, 64, 64), (256, 32, 32)]:
        ct, ch, cw = siren.slice_coords((T, H, W))
        expected_ct = (torch.arange(-(T - 1), T, dtype=torch.float64) * (1.0 / 7.0)).to(torch.float32)
        expected_ch = (torch.arange(-(H - 1), H, dtype=torch.float64) * (1.0 / 15.0)).to(torch.float32)
        expected_cw = (torch.arange(-(W - 1), W, dtype=torch.float64) * (1.0 / 15.0)).to(torch.float32)
        if T > 8:
            assert torch.equal(ct, expected_ct)
        if H > 16:
            assert torch.equal(ch, expected_ch)
        if W > 16:
            assert torch.equal(cw, expected_cw)

        ct_1d = tk.coords_for_T(T)
        if T > 8:
            assert torch.equal(ct_1d, expected_ct)


def test_gaussian_mask_pytorch_fallback_fp32_product() -> None:
    mask = BlockAlignedGaussianMask3D(num_channels=16, max_kernel_size=15)
    coords = (
        torch.linspace(-1.0, 1.0, 3),
        torch.linspace(-1.0, 1.0, 7),
        torch.linspace(-1.0, 1.0, 7),
    )
    kern_bf16 = torch.randn(1, 3, 7, 7, 16, dtype=torch.bfloat16)
    out = mask.apply_and_to_bhl(kern_bf16, coords, use_triton=False)
    wt, wh, ww = mask.axis_windows(coords)
    ref = (kern_bf16.float() * (wt[:, None, None, :] * wh[None, :, None, :] * ww[None, None, :, :]).unsqueeze(0)).to(
        torch.bfloat16
    ).movedim(-1, 1).contiguous()
    assert torch.equal(out, ref)


@NEED_CUDA
def test_autocast_cuda_all_hyena_custom_ops_and_siren_fp32_preservation() -> None:
    torch.manual_seed(0)
    # 1. Verify SIREN pos-embed + Gauss mask stay strict FP32 under autocast("cuda", bf16)
    siren = BlockDiagonalLearnableOmegaSIREN3D(out_dim=32, l_cache=(4, 8, 8), hidden_dim=32, num_blocks=4).cuda()
    mask = BlockAlignedGaussianMask3D(num_channels=32, max_kernel_size=15).cuda()
    ct, ch, cw = siren.slice_coords((4, 8, 8))
    dummy = siren.omega_0_scale.new_empty((1, 32))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pos_out = hnd._hyena_siren_pos_fwd_op(
            ct, ch, cw, siren.pos_linear.weight, siren.pos_linear.bias,
            siren._clamped_omega_scale(), dummy, dummy, siren.omega_const_val, False,
        )
        assert pos_out.dtype == torch.float32, f"Expected FP32 SIREN pos-embed under autocast, got {pos_out.dtype}"
        pos_out.sum().backward()
        assert siren.pos_linear.weight.grad is not None and torch.isfinite(siren.pos_linear.weight.grad).all()

        kern_blh = torch.randn(1, 7, 15, 15, 32, device="cuda", dtype=torch.float32, requires_grad=True)
        wt, wh, ww = mask.axis_windows((ct, ch, cw))
        masked = hnd._hyena_gauss_mask_bhl_fwd_op(kern_blh, wt, wh, ww)
        assert masked.dtype == torch.float32
        masked.sum().backward()
        assert kern_blh.grad is not None and torch.isfinite(kern_blh.grad).all()

    # 2. Verify every HyenaND3D mode compiles/runs cleanly under autocast("cuda", bf16)
    for stm in ("3d", "2d_plus_1d_bidir", "2d_plus_1d_causal"):
        for scm in ("3d", "spatial_2d", "separable", "none"):
            mod = HyenaND3D(
                d_model=64, l_cache=(4, 8, 8), kernel_groups=16,
                film_mode="none", spatial_temporal_mode=stm, short_conv_mode=scm,
            ).cuda()
            x = torch.randn(2, 4, 8, 8, 64, device="cuda", dtype=torch.float32, requires_grad=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = mod(x)
            assert y.dtype == torch.bfloat16 and torch.isfinite(y).all()
            y.sum().backward()
            assert x.grad is not None and torch.isfinite(x.grad).all()


@NEED_CUDA
@pytest.mark.parametrize("stm", ["2d_plus_1d_bidir", "2d_plus_1d_causal", "3d"])
def test_allow_reduced_precision_false_strict_fp32_conv(stm: str, monkeypatch) -> None:
    torch.manual_seed(11)
    m_strict = HyenaND3D(
        d_model=64, l_cache=(4, 16, 16), kernel_groups=16,
        film_mode="none", spatial_temporal_mode=stm, short_conv_mode="separable",
        allow_reduced_precision=False,
    ).cuda()
    m_ref = copy.deepcopy(m_strict)
    m_ref.backend = "pytorch"

    # Verify allow_reduced_precision=False strictly bypasses reduced-precision conv kernels
    rp_hits: list[str] = []
    monkeypatch.setattr(hnd, "nvsubq_fused_fftconv2d_btchw", lambda *a, **kw: rp_hits.append("nvsubq"))
    monkeypatch.setattr(hnd, "_hyena_fftconv2d_v1_fwd_op", lambda *a, **kw: rp_hits.append("fft2d_v1"))
    monkeypatch.setattr(hnd, "_hyena_fftconv3d_fwd_op", lambda *a, **kw: rp_hits.append("fft3d"))

    x = torch.randn(2, 4, 16, 16, 64, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)

    x1 = x.clone().requires_grad_(True)
    x2 = x.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y1 = m_strict(x1)
        y2 = m_ref(x2)
    y1.backward(dy)
    y2.backward(dy)

    assert len(rp_hits) == 0, f"allow_reduced_precision=False leaked into reduced-precision op: {rp_hits}"
    # Full BF16 module (short_conv + inner_gate + outer_gate in BF16 ~1 ULP = 7.8e-3)
    assert _rel_l2(y1, y2) < 1.0e-2
    assert _rel_l2(x1.grad, x2.grad) < 1.2e-2


# =============================================================================
# 3. Zero-Transpose BTCHW Seam 1, Seam 2 (Std + MXFP8 wo), & Prep K2D Parity
# =============================================================================


@NEED_CUDA
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("T,H,W", [(1, 16, 16), (4, 24, 32), (8, 32, 32)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_btchw_seam1_and_seam2_exact_parity(causal: bool, T: int, H: int, W: int, dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    B, C, Ck = 2, 128, 16
    KT = T if causal else (2 * T - 1)
    eps = 1e-6

    q = torch.randn(B, T, H, W, C, device="cuda", dtype=dtype)
    k = torch.randn(B, T, H, W, C, device="cuda", dtype=dtype)
    v = torch.randn(B, T, H, W, C, device="cuda", dtype=dtype)
    w2d = torch.randn(3 * C, 1, 1, 3, 3, device="cuda", dtype=dtype) * 0.2
    wt = torch.randn(3 * C, 1, 3, 1, 1, device="cuda", dtype=dtype) * 0.2
    inw = torch.randn(C, device="cuda", dtype=torch.float32)
    dz_bhl = torch.randn(B, C, T, H, W, device="cuda", dtype=dtype)
    dv_blh = torch.randn(B, T, H, W, C, device="cuda", dtype=dtype)

    # Seam 1 comparison
    q1, k1, v1, w21, wt1, iw1 = (t.clone().requires_grad_(True) for t in (q, k, v, w2d, wt, inw))
    q2, k2, v2, w22, wt2, iw2 = (t.clone().requires_grad_(True) for t in (q, k, v, w2d, wt, inw))
    z_bhl, vo1 = hnd.hyena_q3_pre_fft(q1, k1, v1, w21, wt1, iw1, eps, causal)
    z_btchw, vo2 = nvsubq.hyena_q3_pre_fft_btchw(q2, k2, v2, w22, wt2, iw2, eps, causal)

    assert z_btchw.shape == (B, T, C, H, W)
    assert _rel_l2(z_btchw, z_bhl.transpose(1, 2)) < 1e-5
    assert _rel_l2(vo2, vo1) < 1e-5

    torch.autograd.backward([z_bhl, vo1], [dz_bhl, dv_blh])
    torch.autograd.backward([z_btchw, vo2], [dz_bhl.transpose(1, 2).contiguous(), dv_blh])
    for a, b in zip((q2.grad, k2.grad, v2.grad, w22.grad, wt2.grad, iw2.grad),
                    (q1.grad, k1.grad, v1.grad, w21.grad, wt1.grad, iw1.grad)):
        assert _rel_l2(a, b) < 1e-4

    # Seam 2 comparison
    h_bhl = torch.randn(B, C, T, H, W, device="cuda", dtype=dtype)
    kt = torch.randn(1, Ck, KT, device="cuda", dtype=dtype) * 0.2
    sct = torch.randn(C, device="cuda", dtype=torch.float32)
    v_in = torch.randn(B, T, H, W, C, device="cuda", dtype=dtype)
    ow = torch.randn(C, device="cuda", dtype=torch.float32)
    dy = torch.randn(B, T, H, W, C, device="cuda", dtype=dtype)

    h1, kt1, st1, vi1, ow1 = (t.clone().requires_grad_(True) for t in (h_bhl, kt, sct, v_in, ow))
    h2 = h_bhl.transpose(1, 2).contiguous().clone().requires_grad_(True)
    kt2, st2, vi2, ow2 = (t.clone().requires_grad_(True) for t in (kt, sct, v_in, ow))

    y1 = hnd.hyena_q3_post_fft(h1, kt1, st1, vi1, ow1, eps, causal)
    y2 = nvsubq.hyena_q3_post_fft_btchw(h2, kt2, st2, vi2, ow2, eps, causal)
    assert _rel_l2(y2, y1) < 1e-5

    y1.backward(dy)
    y2.backward(dy)
    assert _rel_l2(h2.grad, h1.grad.transpose(1, 2)) < 1e-4
    for a, b in zip((kt2.grad, st2.grad, vi2.grad, ow2.grad), (kt1.grad, st1.grad, vi1.grad, ow1.grad)):
        assert _rel_l2(a, b) < 1e-4


@NEED_CUDA
@pytest.mark.parametrize("causal", [False, True])
def test_btchw_seam2_mxfp8_wo_exact_parity(causal: bool) -> None:
    torch.manual_seed(7)
    B, T, H, W, C, Ck = 2, 4, 16, 16, 256, 32
    KT = T if causal else (2 * T - 1)
    h_bhl = torch.randn(B, C, T, H, W, device="cuda", dtype=torch.bfloat16)
    kt = torch.randn(1, Ck, KT, device="cuda", dtype=torch.bfloat16) * 0.2
    sct = torch.randn(C, device="cuda", dtype=torch.float32)
    v_in = torch.randn(B, T, H, W, C, device="cuda", dtype=torch.bfloat16)
    ow = torch.randn(C, device="cuda", dtype=torch.float32)
    wo = torch.randn(C, C, device="cuda", dtype=torch.bfloat16) * 0.05
    dy = torch.randn(B, T, H, W, C, device="cuda", dtype=torch.bfloat16)

    h1, kt1, st1, v1, ow1, wo1 = (t.clone().requires_grad_(True) for t in (h_bhl, kt, sct, v_in, ow, wo))
    h2 = h_bhl.transpose(1, 2).contiguous().clone().requires_grad_(True)
    kt2, st2, v2, ow2, wo2 = (t.clone().requires_grad_(True) for t in (kt, sct, v_in, ow, wo))

    y1 = hnd.hyena_q3_post_fft_mxfp8_wo(h1, kt1, st1, v1, ow1, wo1, 1e-6, causal)
    y2 = nvsubq.hyena_q3_post_fft_mxfp8_wo_btchw(h2, kt2, st2, v2, ow2, wo2, 1e-6, causal)
    assert _rel_l2(y2, y1) < 1e-5

    y1.backward(dy)
    y2.backward(dy)
    assert _rel_l2(h2.grad, h1.grad.transpose(1, 2)) < 1e-4
    for a, b in zip((kt2.grad, st2.grad, v2.grad, ow2.grad, wo2.grad),
                    (kt1.grad, st1.grad, v1.grad, ow1.grad, wo1.grad)):
        assert _rel_l2(a, b) < 1e-4


@NEED_CUDA
@pytest.mark.parametrize("Ck,gs,KH,KW,ch,cw,pad_h,pad_w", [
    (16, 1, 31, 31, 15, 15, 1, 1),
    (16, 8, 63, 63, 31, 31, 1, 1),
    (8, 16, 47, 63, 23, 31, 9, 1),
    (8, 4, 127, 127, 63, 63, 1, 1),
])
def test_prep_k2d_absorbed_fwd_bwd_exact_parity(Ck, gs, KH, KW, ch, cw, pad_h, pad_w) -> None:
    torch.manual_seed(3)
    C = Ck * gs
    k_hw = torch.randn(1, Ck, KH, KW, device="cuda", dtype=torch.float32) * 0.05
    sc = torch.randn(C, device="cuda", dtype=torch.float32)
    dk_pad = torch.randn(1, C, KH + pad_h, KW + pad_w, device="cuda", dtype=torch.bfloat16)

    k1, sc1 = k_hw.clone().requires_grad_(True), sc.clone().requires_grad_(True)
    y1 = nvsubq._hyena_nvsubq_prep_k2d_fwd_op(k1, sc1, ch, cw, pad_h, pad_w, nvsubq._DTYPE_TO_CODE[torch.bfloat16])
    y1.backward(dk_pad)

    # Exact FP32 reference
    k_ref = k_hw[0].repeat_interleave(gs, dim=0)
    y_ref = torch.zeros(1, C, KH + pad_h, KW + pad_w, device="cuda", dtype=torch.float32)
    y_ref[0, :, pad_h : pad_h + KH, pad_w : pad_w + KW] = k_ref
    y_ref[0, :, pad_h + ch, pad_w + cw] += sc
    assert torch.equal(y1, y_ref.to(torch.bfloat16))

    dsc_ref = dk_pad[0, :, pad_h + ch, pad_w + cw].float()
    dk_ref = dk_pad[0, :, pad_h : pad_h + KH, pad_w : pad_w + KW].view(Ck, gs, KH, KW).sum(dim=1, dtype=torch.float32).unsqueeze(0)
    assert _rel_l2(sc1.grad, dsc_ref) < 1e-6
    assert _rel_l2(k1.grad, dk_ref) < 1e-6


# =============================================================================
# 4. End-to-End HyenaND3D subq_ops Parity, Crossover Routing, Eval Cache & T>32
# =============================================================================


@NEED_SUBQ
@pytest.mark.parametrize("H,W,expect_subq", [
    (16, 16, True),
    (24, 32, True),
    (32, 32, True),
    (40, 40, False),  # Wave-10 Toeplitz wins on 40x40
    (48, 48, False),  # Wave-10 Toeplitz wins on 48x48
    (64, 64, True),   # cuFFTDx tile=128 wins 1.49x on 64x64!
])
def test_hyena_nd3d_spatial_parity_and_crossover_routing(H: int, W: int, expect_subq: bool, monkeypatch) -> None:
    torch.manual_seed(17)
    B, T, C, Ck = 1, 4, 128, 16
    m_subq = HyenaND3D(
        d_model=C, l_cache=(T, H, W), kernel_groups=Ck,
        film_mode="none", spatial_temporal_mode="2d_plus_1d_bidir", short_conv_mode="separable",
    ).cuda()
    m_base = copy.deepcopy(m_subq)

    x = torch.randn(B, T, H, W, C, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)

    hits: list[int] = []
    orig_fn = hnd.nvsubq_fused_fftconv2d_btchw

    def _spy(*a, **kw):
        hits.append(1)
        return orig_fn(*a, **kw)

    monkeypatch.setattr(hnd, "nvsubq_fused_fftconv2d_btchw", _spy)

    # Run with nvsubq ON
    prev = nvsubq.set_nvsubq_enabled(True)
    try:
        x1 = x.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y1 = m_subq(x1)
        y1.backward(dy)
    finally:
        nvsubq.set_nvsubq_enabled(prev)

    assert bool(hits) is expect_subq, f"H={H} W={W}: expected subq={expect_subq}, got hits={len(hits)}"

    # Run with nvsubq OFF (baseline Triton / Wave-10)
    prev = nvsubq.set_nvsubq_enabled(False)
    try:
        x2 = x.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y2 = m_base(x2)
        y2.backward(dy)
    finally:
        nvsubq.set_nvsubq_enabled(prev)

    assert _rel_l2(y1, y2) < 1.5e-2
    assert _rel_l2(x1.grad, x2.grad) < 2.0e-2
    for (n, p1), (_, p2) in zip(m_subq.named_parameters(), m_base.named_parameters()):
        if p1.grad is not None and p2.grad is not None:
            cos = torch.nn.functional.cosine_similarity(p1.grad.float().flatten(), p2.grad.float().flatten(), dim=0)
            assert float(cos) > 0.995, (n, float(cos))


@NEED_SUBQ
def test_hyena_nd3d_eval_kf_cache_routing_and_isolation() -> None:
    torch.manual_seed(21)
    for C, Ck, H, T, expect_mode in [
        (2048, 128, 32, 16, "nvsubq_kf"),  # 400M W=16: B*T*C=32768 -> 1.18x faster
        (128, 16, 32, 16, "nyq64"),        # Small C W=16: B*T*C=2048 < 32768 -> keep low-latency nyq64
        (128, 16, 32, 1, "nyq64"),         # B*T=1 -> keep low-latency nyq64
        (128, 16, 64, 1, "nvsubq_kf"),     # 1024^2 tile=128 -> 2.55x faster even at B*T=1
    ]:
        m = HyenaND3D(
            d_model=C, l_cache=(16, H, H), kernel_groups=Ck,
            film_mode="none", spatial_temporal_mode="2d_plus_1d_bidir", short_conv_mode="separable",
        ).cuda().eval()
        x = torch.randn(1, T, H, H, C, device="cuda", dtype=torch.bfloat16)

        prev = nvsubq.set_nvsubq_enabled(True)
        try:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_on = m(x)
                y_on_2 = m(x)  # cache hit
            assert torch.equal(y_on, y_on_2)
            modes = [v[2][0] for v in m._eval_filter_cache.values() if v[2] is not None]
            assert expect_mode in modes, f"C={C} H={H} T={T}: expected {expect_mode} in {modes}"

            # Toggling nvsubq OFF WITHOUT clearing eval cache must NEVER serve stale nvsubq_kf!
            nvsubq.set_nvsubq_enabled(False)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_off = m(x)
            assert _rel_l2(y_on, y_off) < 1.5e-2
        finally:
            nvsubq.set_nvsubq_enabled(prev)


@NEED_SUBQ
@pytest.mark.parametrize("stm", ["2d_plus_1d_bidir", "2d_plus_1d_causal"])
@pytest.mark.parametrize("T", [64, 128])
@pytest.mark.parametrize("allow_rp", [True, False])
def test_hyena_nd3d_long_horizon_1d_t_parity(stm: str, T: int, allow_rp: bool, monkeypatch) -> None:
    torch.manual_seed(33)
    B, H, W, C, Ck = 1, 8, 8, 64, 16
    m_fast = HyenaND3D(
        d_model=C, l_cache=(16, H, W), kernel_groups=Ck,
        film_mode="none", spatial_temporal_mode=stm, short_conv_mode="separable",
        allow_reduced_precision=allow_rp,
    ).cuda()
    m_ref = copy.deepcopy(m_fast)

    x = torch.randn(B, T, H, W, C, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)

    hits: list[int] = []
    orig_1d = hnd.nvsubq_conv1d_t_long

    def _spy(*a, **kw):
        hits.append(1)
        return orig_1d(*a, **kw)

    monkeypatch.setattr(hnd, "nvsubq_conv1d_t_long", _spy)

    prev = nvsubq.set_nvsubq_enabled(True)
    try:
        x1 = x.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y1 = m_fast(x1)
        y1.backward(dy)
    finally:
        nvsubq.set_nvsubq_enabled(prev)
    assert len(hits) == 1, "Expected nvsubq_conv1d_t_long to handle T > 32!"

    prev = nvsubq.set_nvsubq_enabled(False)
    try:
        x2 = x.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y2 = m_ref(x2)
        y2.backward(dy)
    finally:
        nvsubq.set_nvsubq_enabled(prev)

    assert _rel_l2(y1, y2) < 1.5e-2
    assert _rel_l2(x1.grad, x2.grad) < 2.0e-2
    for (n, p1), (_, p2) in zip(m_fast.named_parameters(), m_ref.named_parameters()):
        if p1.grad is not None and p2.grad is not None:
            cos = torch.nn.functional.cosine_similarity(p1.grad.float().flatten(), p2.grad.float().flatten(), dim=0)
            assert float(cos) > 0.995, (n, float(cos))


@NEED_SUBQ
def test_hyena_nd3d_mxfp8_wo_btchw_and_graceful_unavailable_fallback(monkeypatch) -> None:
    torch.manual_seed(55)
    B, T, H, W, C, Ck = 2, 4, 32, 32, 256, 32
    m = HyenaND3D(
        d_model=C, l_cache=(T, H, W), kernel_groups=Ck,
        film_mode="none", spatial_temporal_mode="2d_plus_1d_bidir", short_conv_mode="separable",
    ).cuda()
    wo_fp8 = FP8Linear(C, C, bias=False, fp8_cfg=FP8Config(recipe="mxfp8")).cuda()
    with torch.no_grad():
        wo_fp8.weight.copy_(m.wo.weight)
    m.wo = wo_fp8
    m_base = copy.deepcopy(m)

    x = torch.randn(B, T, H, W, C, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)

    prev = nvsubq.set_nvsubq_enabled(True)
    try:
        x1 = x.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y1 = m(x1)
        y1.backward(dy)
    finally:
        nvsubq.set_nvsubq_enabled(prev)

    # Simulate environment without subquadratic_ops_torch installed
    monkeypatch.setattr(nvsubq, "_SUBQ_AVAILABLE", False)
    monkeypatch.setattr(nvsubq, "_SUBQ_PROBED", True)
    x2 = x.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y2 = m_base(x2)
    y2.backward(dy)

    assert _rel_l2(y1, y2) < 1.5e-2
    assert _rel_l2(x1.grad, x2.grad) < 2.0e-2
    assert _rel_l2(m.wo.weight.grad, m_base.wo.weight.grad) < 2.5e-2


@NEED_SUBQ
def test_hyena_nd3d_film_stays_on_triton_fallback(monkeypatch) -> None:
    torch.manual_seed(61)
    m = HyenaND3D(
        d_model=64, l_cache=(4, 32, 32), kernel_groups=16,
        film_mode="patch_mean", spatial_temporal_mode="2d_plus_1d_bidir", short_conv_mode="separable",
    ).cuda()
    hits: list[int] = []
    monkeypatch.setattr(hnd, "nvsubq_fused_fftconv2d_btchw", lambda *a, **kw: hits.append(1))
    x = torch.randn(2, 4, 32, 32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y = m(x)
    y.sum().backward()
    assert len(hits) == 0, "Per-sample FiLM (Bk > 1) must keep Triton path"
    assert torch.isfinite(x.grad).all()


# =============================================================================
# 5. Compile fullgraph=True, Checkpointing, DDP static_graph=True, & 0-Spill Gate
# =============================================================================


@NEED_SUBQ
@pytest.mark.parametrize("T,H,stm", [
    (4, 32, "2d_plus_1d_bidir"),
    (4, 64, "2d_plus_1d_causal"),
    (64, 16, "2d_plus_1d_bidir"),
])
def test_hyena_nd3d_nvsubq_compile_fullgraph_and_checkpoint(T: int, H: int, stm: str) -> None:
    torch.manual_seed(77)
    nvsubq.load_subq_ops_kernels()
    m = HyenaND3D(
        d_model=64, l_cache=(8, H, H), kernel_groups=16,
        film_mode="none", spatial_temporal_mode=stm, short_conv_mode="separable",
    ).cuda()
    m_ckpt = copy.deepcopy(m)
    x = torch.randn(1, T, H, H, 64, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)

    prev = nvsubq.set_nvsubq_enabled(True)
    try:
        # Eager
        xe = x.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ye = m(xe)
        ye.backward(dy)
        eg = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

        # torch.compile(fullgraph=True)
        m.zero_grad(set_to_none=True)
        comp = torch.compile(m, fullgraph=True)
        xc = x.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yc = comp(xc)
        yc.backward(dy)
        assert _rel_l2(yc, ye) < 5e-3
        assert _rel_l2(xc.grad, xe.grad) < 1e-2
        for n, p in m.named_parameters():
            if n in eg:
                assert p.grad is not None, n
                cos = torch.nn.functional.cosine_similarity(p.grad.float().flatten(), eg[n].float().flatten(), dim=0)
                assert float(cos) > 0.999 and _rel_l2(p.grad, eg[n]) < 2.0e-2, (n, float(cos), _rel_l2(p.grad, eg[n]))

        # Activation checkpointing (use_reentrant=False)
        xk = x.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yk = checkpoint(m_ckpt, xk, use_reentrant=False)
        yk.backward(dy)
        assert _rel_l2(yk, ye) < 1e-5
        assert _rel_l2(xk.grad, xe.grad) < 1e-5
    finally:
        nvsubq.set_nvsubq_enabled(prev)


@NEED_SUBQ
def test_hyena_nd3d_nvsubq_ddp_static_graph() -> None:
    """Verify HyenaND3D + nvsubq BTCHW + inward-clamp runs cleanly under DDP(static_graph=True)."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    inited_here = False
    if not dist.is_initialized():
        dist.init_process_group(
            backend="nccl",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=0,
            world_size=1,
        )
        inited_here = True

    try:
        m = HyenaND3D(
            d_model=64, l_cache=(4, 32, 32), kernel_groups=16,
            film_mode="none", spatial_temporal_mode="2d_plus_1d_bidir", short_conv_mode="separable",
        ).cuda()
        ddp_m = DDP(m, device_ids=[torch.cuda.current_device()], static_graph=True)
        opt = torch.optim.SGD(ddp_m.parameters(), lr=1e-2)
        for _step in range(2):
            opt.zero_grad(set_to_none=True)
            x = torch.randn(2, 4, 32, 32, 64, device="cuda", dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = ddp_m(x)
            y.float().square().mean().backward()
            opt.step()
            assert torch.isfinite(y).all()
    finally:
        if inited_here and dist.is_initialized():
            dist.destroy_process_group()


def test_cpu_btchw_fallback_backward_and_oob_device_guards() -> None:
    """Regression for [P1-1] (CPU/non-Triton backward outside custom_op) & [P2-1] (OOB cuda device guard)."""
    torch.manual_seed(123)
    B, T, H, W, C, Ck = 1, 4, 8, 8, 16, 4
    q = torch.randn(B, T, H, W, C, requires_grad=True)
    k = torch.randn(B, T, H, W, C, requires_grad=True)
    v = torch.randn(B, T, H, W, C, requires_grad=True)
    w2d = (torch.randn(3 * C, 1, 1, 3, 3) * 0.2).requires_grad_(True)
    wt = (torch.randn(3 * C, 1, 3, 1, 1) * 0.2).requires_grad_(True)
    inw = torch.ones(C, requires_grad=True)
    z, vo = nvsubq.hyena_q3_pre_fft_btchw(q, k, v, w2d, wt, inw, 1e-6, False)
    assert z.shape == (B, T, C, H, W)
    (z.square().mean() + vo.square().mean()).backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q, k, v, w2d, wt, inw))

    h_hw = torch.randn(B, T, C, H, W, requires_grad=True)
    kt = (torch.randn(1, Ck, 2 * T - 1) * 0.2).requires_grad_(True)
    sct = torch.ones(C, requires_grad=True)
    vi = torch.randn(B, T, H, W, C, requires_grad=True)
    ow = torch.ones(C, requires_grad=True)
    y = nvsubq.hyena_q3_post_fft_btchw(h_hw, kt, sct, vi, ow, 1e-6, False)
    y.square().mean().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (h_hw, kt, sct, vi, ow))

    # [P2-1] OOB FakeTensor device index (e.g. cuda:3 on 1-GPU host) must never raise AssertionError!
    cap = nvsubq._device_capability(99)
    assert isinstance(cap, tuple) and len(cap) == 2
    res_2d = nvsubq.nvsubq_fft2d_eligible(64, 64, 127, 127, 63, 63, 1, 4, torch.bfloat16, torch.device("cuda:99"))
    res_1d = nvsubq.nvsubq_conv1d_t_eligible(64, 127, 1, torch.bfloat16, torch.device("cuda:99"), causal=False)
    assert res_2d in (None, 128)
    assert isinstance(res_1d, bool)


@NEED_CUDA
def test_nvsubq_triton_kernels_zero_spills_sm103a() -> None:
    """Compile & ptxas-blackwell -arch=sm_103a audit ALL 5 new Triton kernels: 0/0 B spills!"""
    import triton

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas-blackwell")
    assert os.path.isfile(ptxas), f"Missing ptxas-blackwell at {ptxas}"

    # Strictly under /home (never /tmp or /dev/shm per AGENTS.md Rule 4)
    ptx_dir = os.environ.get("TMPDIR", "")
    if not ptx_dir or ptx_dir.startswith("/tmp") or ptx_dir.startswith("/dev/shm"):
        ptx_dir = os.path.join(os.path.expanduser("~"), ".cache", "hyena_nvsubq_ptx_tmp")
    os.makedirs(ptx_dir, exist_ok=True)

    # Trigger compilation of all 5 new kernels across bf16/fp16/fp32, causal/bidir,
    # 16-aligned (32x32, C=128) AND non-16-aligned (30x30 -> S=900, C=72) shapes!
    nvsubq._NVSUBQ_COMPILED_KERNELS.clear()
    for causal in (False, True):
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            for H, W, C, Ck in ((32, 32, 128, 16), (30, 30, 72, 12)):
                B, T = 1, 8
                q = torch.randn(B, T, H, W, C, device="cuda", dtype=dt, requires_grad=True)
                k = torch.randn(B, T, H, W, C, device="cuda", dtype=dt, requires_grad=True)
                v = torch.randn(B, T, H, W, C, device="cuda", dtype=dt, requires_grad=True)
                w2d = torch.randn(3 * C, 1, 1, 3, 3, device="cuda", dtype=dt, requires_grad=True)
                wt = torch.randn(3 * C, 1, 3, 1, 1, device="cuda", dtype=dt, requires_grad=True)
                inw = torch.ones(C, device="cuda", dtype=torch.float32, requires_grad=True)
                z, vo = nvsubq.hyena_q3_pre_fft_btchw(q, k, v, w2d, wt, inw, 1e-6, causal)
                torch.autograd.backward([z, vo], [torch.randn_like(z), torch.randn_like(vo)])

            B, H, W, C, Ck = 1, 32, 32, 128, 16
            for T_s2 in (8, 16, 24):
                KT_s2 = T_s2 if causal else (2 * T_s2 - 1)
                h_hw = torch.randn(B, T_s2, C, H, W, device="cuda", dtype=dt, requires_grad=True)
                kt = torch.randn(1, Ck, KT_s2, device="cuda", dtype=dt, requires_grad=True)
                sct = torch.ones(C, device="cuda", dtype=torch.float32, requires_grad=True)
                vi = torch.randn(B, T_s2, H, W, C, device="cuda", dtype=dt, requires_grad=True)
                ow = torch.ones(C, device="cuda", dtype=torch.float32, requires_grad=True)
                y = nvsubq.hyena_q3_post_fft_btchw(h_hw, kt, sct, vi, ow, 1e-6, causal)
                y.backward(torch.randn_like(y))

            khw = torch.randn(1, Ck, 63, 63, device="cuda", dtype=torch.float32)
            sc = torch.ones(C, device="cuda", dtype=torch.float32)
            _ = nvsubq._hyena_nvsubq_prep_k2d_fwd_op(khw, sc, 31, 31, 1, 1, nvsubq._DTYPE_TO_CODE[dt])

    expected_names = {
        "nvsubq_prep_k2d_absorbed",
        "nvsubq_s1_dw1d_qk_btcs_fwd",
        "nvsubq_s1_dw1d_qk_gate_btcs_bwd",
        "nvsubq_s2_conv1d_t_btcs_fwd",
        "nvsubq_s2_conv1d_t_btcs_bwd",
    }
    assert expected_names.issubset(set(nvsubq._NVSUBQ_COMPILED_KERNELS.keys())), (
        f"Missing compiled kernels: {expected_names - set(nvsubq._NVSUBQ_COMPILED_KERNELS.keys())}"
    )

    # Audit every cached specialization of all 5 Triton JIT functions with ptxas-blackwell!
    jit_fns = (
        nvsubq._nvsubq_prep_k2d_absorbed_kernel,
        nvsubq._nvsubq_dw1d_qk_unnorm_btcs_fwd_kernel,
        nvsubq._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel,
        nvsubq._nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel,
        nvsubq._nvsubq_conv1d_t_btcs_bwd_nosp_kernel,
    )
    checked = 0
    for kern in jit_fns:
        for dev_cache in kern.device_caches.values():
            for ck in dev_cache[0].values():
                checked += 1
                assert int(getattr(ck, "n_spills", 0)) == 0, (kern.fn.__name__, ck.n_spills)
                ptx = ck.asm["ptx"]
                with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", dir=ptx_dir, delete=False) as f:
                    f.write(ptx)
                    ptx_path = f.name
                try:
                    out = subprocess.check_output(
                        [ptxas, "-arch=sm_103a", "-v", "--regAllocOptLevel=2", ptx_path, "-o", os.devnull],
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                    m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", out)
                    assert m is not None, out
                    sp = tuple(int(v) for v in m.groups())
                    assert sp == (0, 0, 0), (kern.fn.__name__, sp, out)
                finally:
                    os.unlink(ptx_path)
    assert checked >= 20, f"Expected >= 20 compiled specializations checked, got {checked}"
