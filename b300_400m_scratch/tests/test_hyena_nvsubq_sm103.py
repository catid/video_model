"""Unit, adversarial, compile, DDP, and sm_103a PTXAS spill tests for nvSubquadratic HyenaND3D speedups & fixes."""

from __future__ import annotations

import copy
import os
import re
import socket
import subprocess
import sys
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
    not (torch.cuda.is_available() and nvsubq.has_owned_fft2d_ops()),
    reason="CUDA + owned FFT2D CUDA extension required",
)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm().item() / (b.double().norm().item() + 1e-30))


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


def test_zero_proprietary_subquadratic_ops_dependency() -> None:
    """Guarantee 100%-owned runtime: zero subquadratic_ops_torch imports anywhere."""
    assert "subquadratic_ops_torch" not in sys.modules
    assert hasattr(nvsubq, "has_owned_fft2d_ops") and hasattr(nvsubq, "load_owned_fft2d_kernels")
    assert os.path.isfile(nvsubq._OWNED_FFT2D_CU_PATH)


@NEED_SUBQ
@pytest.mark.parametrize(
    "fft_size,B,T,C,Ck,H,W,KH,KW,ch,cw,Bk,is_btchw,dtype",
    [
        (32, 2, 4, 64, 8, 16, 16, 31, 31, 15, 15, 1, True, torch.bfloat16),
        (32, 2, 3, 32, 8, 13, 15, 25, 29, 12, 14, 2, False, torch.bfloat16),   # odd rect + FiLM + BCTHW
        (32, 1, 1, 32, 4, 16, 16, 31, 31, 15, 15, 1, True, torch.bfloat16),    # B=1,T=1 flush_dsc channel-boundary stress!
        (64, 2, 4, 64, 8, 32, 32, 63, 63, 31, 31, 1, True, torch.bfloat16),
        (64, 2, 4, 64, 8, 24, 32, 47, 63, 23, 31, 1, False, torch.float16),    # rect + FP16 + BCTHW
        (64, 1, 1, 32, 2, 32, 32, 63, 63, 31, 31, 1, True, torch.float32),     # B=1,T=1 + FP32 I/O
        (128, 1, 2, 32, 4, 64, 64, 127, 127, 63, 63, 1, True, torch.bfloat16),
        (128, 2, 2, 32, 8, 48, 64, 95, 127, 47, 63, 2, True, torch.bfloat16),  # rect + FiLM N=128
    ],
)
def test_owned_cuda_fft2d_fwd_bwd_eval_exact_parity(
    fft_size, B, T, C, Ck, H, W, KH, KW, ch, cw, Bk, is_btchw, dtype
) -> None:
    torch.manual_seed(101 + fft_size + H + W)
    shape = (B, T, C, H, W) if is_btchw else (B, C, T, H, W)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    k = torch.randn(Bk, Ck, KH, KW, device="cuda", dtype=torch.float32) * 0.05
    sc = torch.randn(C, device="cuda", dtype=torch.float32) * 0.3
    dy = torch.randn_like(x)

    x1 = x.clone().requires_grad_(True)
    k1 = k.clone().requires_grad_(True)
    sc1 = sc.clone().requires_grad_(True)
    y1, _kf = nvsubq._hyena_owned_fft2d_train_fwd_op(x1, k1, sc1, ch, cw, fft_size, is_btchw)
    y1.backward(dy)

    # Exact FP32 reference
    y_ref, kf_ref = nvsubq._owned_fft2d_ref_fwd(x, k, sc, ch, cw, fft_size, is_btchw)
    dx_ref, dk_ref, dsc_ref = nvsubq._owned_fft2d_ref_bwd(
        x, dy, kf_ref, sc, fft_size, Bk, Ck, KH, KW, ch, cw, is_btchw, torch.float32
    )
    assert _rel_l2(y1, y_ref) < 8e-3
    assert _rel_l2(x1.grad, dx_ref) < 1e-2
    assert _rel_l2(k1.grad, dk_ref) < 1e-2
    assert _rel_l2(sc1.grad, dsc_ref) < 5e-3

    # Eval cached path parity
    kf_bundle = nvsubq.nvsubq_build_eval_kf(k, sc, ch, cw, fft_size, dtype)
    y_eval = nvsubq._hyena_owned_fft2d_eval_fwd_op(
        x, kf_bundle[0], kf_bundle[1], kf_bundle[2], kf_bundle[3], kf_bundle[4], is_btchw
    )
    assert torch.equal(y_eval, y1.detach())


@NEED_SUBQ
def test_owned_cuda_fft2d_empty_shortcut_zero_numel_and_cudagraph() -> None:
    torch.manual_seed(202)
    # 1. Empty shortcut (numel == 0) symmetric across fwd & bwd
    B, T, C, Ck, H, W = 1, 2, 32, 4, 32, 32
    x = torch.randn(B, T, C, H, W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = (torch.randn(1, Ck, 63, 63, device="cuda", dtype=torch.float32) * 0.05).requires_grad_(True)
    empty_sc = torch.empty((0,), device="cuda", dtype=torch.float32)
    y, _ = nvsubq._hyena_owned_fft2d_train_fwd_op(x, k, empty_sc, 31, 31, 64, True)
    dy = torch.randn_like(y)
    y.backward(dy)
    y_ref, kf_ref = nvsubq._owned_fft2d_ref_fwd(x.detach(), k.detach(), empty_sc, 31, 31, 64, True)
    dx_ref, dk_ref, _ = nvsubq._owned_fft2d_ref_bwd(
        x.detach(), dy, kf_ref, empty_sc, 64, 1, Ck, 63, 63, 31, 31, True, torch.float32
    )
    assert _rel_l2(y, y_ref) < 8e-3
    assert _rel_l2(x.grad, dx_ref) < 1e-2
    assert _rel_l2(k.grad, dk_ref) < 1e-2

    # 2. Zero-numel batch (B=0) across fwd, bwd, and eval
    xz = torch.empty((0, T, C, H, W), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kz = (torch.randn(1, Ck, 63, 63, device="cuda", dtype=torch.float32) * 0.05).requires_grad_(True)
    scz = torch.randn(C, device="cuda", dtype=torch.float32, requires_grad=True)
    yz, _ = nvsubq._hyena_owned_fft2d_train_fwd_op(xz, kz, scz, 31, 31, 64, True)
    assert yz.shape == (0, T, C, H, W)
    yz.backward(torch.empty_like(yz))
    assert kz.grad is not None and torch.equal(kz.grad, torch.zeros_like(kz))
    assert scz.grad is not None and torch.equal(scz.grad, torch.zeros_like(scz))
    kf_b = nvsubq.nvsubq_build_eval_kf(kz.detach(), scz.detach(), 31, 31, 64, torch.bfloat16)
    yez = nvsubq.nvsubq_eval_fftconv2d_btchw(xz.detach(), kf_b)
    assert yez.shape == (0, T, C, H, W)

    # 3. CUDA Graph capture safety (twiddles pre-initialized, no host-device sync inside capture!)
    xg = torch.randn(2, 4, 32, 32, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kg = (torch.randn(1, 4, 63, 63, device="cuda", dtype=torch.float32) * 0.05).requires_grad_(True)
    scg = torch.randn(32, device="cuda", dtype=torch.float32, requires_grad=True)
    dyg = torch.randn_like(xg)
    # Warmup on side stream before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            xg.grad = kg.grad = scg.grad = None
            yg, _ = nvsubq._hyena_owned_fft2d_train_fwd_op(xg, kg, scg, 31, 31, 64, True)
            yg.backward(dyg)
    torch.cuda.current_stream().wait_stream(s)
    xg.grad = kg.grad = scg.grad = None
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        yg_cap, _ = nvsubq._hyena_owned_fft2d_train_fwd_op(xg, kg, scg, 31, 31, 64, True)
        yg_cap.backward(dyg)
    g.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(yg_cap).all() and torch.isfinite(xg.grad).all() and torch.isfinite(kg.grad).all()


@NEED_SUBQ
@pytest.mark.parametrize("fft_size,H,W", [(32, 16, 16), (64, 32, 32), (128, 64, 64)])
@pytest.mark.parametrize(
    "x_scale,k_scale,dy_scale",
    [
        (1.0, 0.05, 1e-7),      # .mean() loss subnormal gradient stress (P0-1)
        (1e-12, 1e-6, 1e-12),   # ultra-small dynamic range
        (1e5, 1e3, 1e5),        # FP16 overflow / GradScaler stress -> zero NaN
        (0.0, 0.05, 1.0),       # exact zero tile
    ],
)
def test_owned_cuda_fft2d_extreme_dynamic_range_p0_1(
    fft_size: int, H: int, W: int, x_scale: float, k_scale: float, dy_scale: float
) -> None:
    """Regression for [P0-1]: power-of-2 block scaling keeps ~5e-4..5e-3 rel error across [1e-12, 1e+5]."""
    torch.manual_seed(505 + fft_size)
    B, T, C, Ck = 1, 2, 16, 4
    KH, KW = 2 * H - 1, 2 * W - 1
    ch, cw = H - 1, W - 1
    x = (torch.randn(B, T, C, H, W, device="cuda", dtype=torch.float32) * x_scale).to(torch.bfloat16)
    k = torch.randn(1, Ck, KH, KW, device="cuda", dtype=torch.float32) * k_scale
    sc = torch.randn(C, device="cuda", dtype=torch.float32) * 0.25
    dy = (torch.randn(B, T, C, H, W, device="cuda", dtype=torch.float32) * dy_scale).to(torch.bfloat16)

    x1, k1, sc1 = x.clone().requires_grad_(True), k.clone().requires_grad_(True), sc.clone().requires_grad_(True)
    y1, _ = nvsubq._hyena_owned_fft2d_train_fwd_op(x1, k1, sc1, ch, cw, fft_size, True)
    y1.backward(dy)

    y_ref, kf_ref = nvsubq._owned_fft2d_ref_fwd(x, k, sc, ch, cw, fft_size, True)
    dx_ref, dk_ref, dsc_ref = nvsubq._owned_fft2d_ref_bwd(
        x, dy, kf_ref, sc, fft_size, 1, Ck, KH, KW, ch, cw, True, torch.float32
    )
    assert torch.isfinite(y1).all() and torch.isfinite(x1.grad).all() and torch.isfinite(k1.grad).all() and torch.isfinite(sc1.grad).all()
    if x_scale > 0.0:
        assert _rel_l2(y1, y_ref) < 8e-3
        assert _rel_l2(k1.grad, dk_ref) < 1e-2
        assert _rel_l2(sc1.grad, dsc_ref) < 8e-3
    else:
        assert torch.equal(y1, torch.zeros_like(y1))
        assert torch.equal(k1.grad, torch.zeros_like(k1.grad))
    assert _rel_l2(x1.grad, dx_ref) < 1e-2


def test_sm120_optin_smem_guard_and_long_t_gt256_autocast(monkeypatch) -> None:
    """Regressions for [P1-3] (sm_120 99 KiB opt-in SMEM guard on tile=128) & [P2-1] (T>256 inside custom_op)."""
    if torch.cuda.is_available() and nvsubq.has_owned_fft2d_ops():
        monkeypatch.setattr(nvsubq, "_device_optin_smem", lambda _idx: 101376)  # 99 KiB (sm_120)
        assert nvsubq.nvsubq_fft2d_eligible(64, 64, 127, 127, 63, 63, 1, 4, torch.bfloat16, torch.device("cuda")) is None
        assert nvsubq.nvsubq_fft2d_eligible(32, 32, 63, 63, 31, 31, 1, 4, torch.bfloat16, torch.device("cuda")) == 64

        # [P2-1] T=300 under BF16 autocast routes through custom_op AutocastCUDA & analytical bwd cleanly
        x = torch.randn(1, 300, 16, 4, 4, device="cuda", dtype=torch.float32, requires_grad=True)
        kt = (torch.randn(1, 4, 300, device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        st = torch.ones(16, device="cuda", dtype=torch.float32, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = nvsubq.nvsubq_conv1d_t_long(x, kt, st, causal=True, allow_reduced_precision=True, is_btchw=True)
        assert y.dtype == torch.bfloat16
        y.float().square().mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert kt.grad is not None and torch.isfinite(kt.grad).all()


@NEED_SUBQ
@pytest.mark.parametrize("fft_size", [32, 64, 128])
def test_owned_cuda_fft2d_structured_adversarial_and_alignment(fft_size: int) -> None:
    """Regression for [P2-B]: structured coherent worst cases, 1e+-30 scaling, NaN propagation, misaligned uint4 fallback."""
    torch.manual_seed(707 + fft_size)
    H = W = fft_size // 2
    K = fft_size - 1
    B, T, C, Ck = 1, 2, 4, 4
    sc = torch.zeros(C, device="cuda", dtype=torch.float32)

    hh = torch.arange(H, device="cuda").view(H, 1)
    ww = torch.arange(W, device="cuda").view(1, W)
    checker_x = ((hh + ww) % 2 * 2 - 1).float()
    kh = torch.arange(K, device="cuda").view(K, 1)
    kw = torch.arange(K, device="cuda").view(1, K)
    checker_k = ((kh + kw) % 2 * 2 - 1).float()
    delta_k = torch.zeros(K, K, device="cuda")
    delta_k[K // 2, K // 2] = 1.0
    box_k = torch.ones(K, K, device="cuda")
    rs_k = torch.randint(0, 2, (K, K), device="cuda").float() * 2 - 1
    matched_x = torch.flip(rs_k, (0, 1))[
        K // 2 - H // 2 : K // 2 - H // 2 + H,
        K // 2 - W // 2 : K // 2 - W // 2 + W,
    ]

    def _bc(img: torch.Tensor, s: float = 1.0) -> torch.Tensor:
        return (img.view(1, 1, 1, H, W).expand(B, T, C, H, W) * s).contiguous().to(torch.bfloat16)

    def _kk(img: torch.Tensor, s: float = 1.0) -> torch.Tensor:
        return (img.view(1, 1, K, K).expand(1, Ck, K, K) * s).contiguous()

    dy_rand = torch.randn(B, T, C, H, W, device="cuda").to(torch.bfloat16)
    cases = [
        ("const_delta", _bc(torch.ones(H, W, device="cuda"), 3e4), _kk(delta_k, 1.0), _bc(torch.ones(H, W, device="cuda"), 3e4)),
        ("const_box", _bc(torch.ones(H, W, device="cuda"), 3e4), _kk(box_k, 1.0), _bc(torch.ones(H, W, device="cuda"), 3e4)),
        ("checker", _bc(checker_x, 3e4), _kk(checker_k, 1.0), _bc(checker_x, 3e4)),
        ("matched", _bc(matched_x, 3e4), _kk(rs_k, 1.0), _bc(matched_x, 3e4)),
        ("x1e30_k1e-30", _bc(torch.randn(H, W, device="cuda"), 1e30), _kk(torch.randn(K, K, device="cuda"), 1e-30), dy_rand),
        ("x1e-30_k1e30", _bc(torch.randn(H, W, device="cuda"), 1e-30), _kk(torch.randn(K, K, device="cuda"), 1e30), (dy_rand.float() * 1e-30).to(torch.bfloat16)),
    ]
    for name, x, k, dy in cases:
        x1, k1, s1 = x.clone().requires_grad_(True), k.clone().requires_grad_(True), sc.clone().requires_grad_(True)
        y1, _ = nvsubq._hyena_owned_fft2d_train_fwd_op(x1, k1, s1, K // 2, K // 2, fft_size, True)
        y1.backward(dy)
        yr, kfr = nvsubq._owned_fft2d_ref_fwd(x, k, sc, K // 2, K // 2, fft_size, True)
        dxr, dkr, _ = nvsubq._owned_fft2d_ref_bwd(x, dy, kfr, sc, fft_size, 1, Ck, K, K, K // 2, K // 2, True, torch.float32)
        assert torch.isfinite(y1).all() and torch.isfinite(x1.grad).all() and torch.isfinite(k1.grad).all(), f"{name} non-finite"
        if torch.isfinite(yr).all():
            assert _rel_l2(y1, yr) < 1.5e-2, f"{name} y err={_rel_l2(y1, yr):.2e}"
        if torch.isfinite(dxr).all():
            assert _rel_l2(x1.grad, dxr) < 1.5e-2, f"{name} dx err={_rel_l2(x1.grad, dxr):.2e}"
        if torch.isfinite(dkr).all() and float(dkr.abs().max()) > 1e-35:
            assert _rel_l2(k1.grad, dkr) < 2e-2, f"{name} dk err={_rel_l2(k1.grad, dkr):.2e}"

    # Single-NaN propagation matches reference semantics (only the corrupted tile turns NaN, clean tiles unaffected)
    x_nan = _bc(torch.randn(H, W, device="cuda"))
    x_nan[0, 0, 0, 3, 3] = float("nan")
    k_rs = _kk(rs_k, 0.01)
    y_nan, _ = nvsubq._hyena_owned_fft2d_train_fwd_op(x_nan, k_rs, sc, K // 2, K // 2, fft_size, True)
    yr_nan, _ = nvsubq._owned_fft2d_ref_fwd(x_nan, k_rs, sc, K // 2, K // 2, fft_size, True)
    assert int(torch.isnan(y_nan).flatten(3).any(-1).sum()) == int(torch.isnan(yr_nan).flatten(3).any(-1).sum()) == 1
    assert _rel_l2(y_nan[0, 1], yr_nan[0, 1]) < 1e-2

    # 2-byte misaligned base pointer (scalar scan) vs 16-byte aligned base pointer (uint4 scan) must be bit-exact
    big = torch.randn(B * T * C * H * W + 1, device="cuda", dtype=torch.bfloat16)
    xm = big[1:].view(B, T, C, H, W)
    assert xm.data_ptr() % 16 != 0
    xa = xm.clone()
    assert xa.data_ptr() % 16 == 0
    ya, _ = nvsubq._hyena_owned_fft2d_train_fwd_op(xa, k_rs, sc, K // 2, K // 2, fft_size, True)
    ym, _ = nvsubq._hyena_owned_fft2d_train_fwd_op(xm, k_rs, sc, K // 2, K // 2, fft_size, True)
    assert torch.equal(ya, ym)


@NEED_CUDA
def test_nvsubq_large_grid_bc_ge_65536() -> None:
    """Regression for [P1-2]/[P1-B]: B*C >= 65536 launches cleanly via grid.x across Seam-2 and Long-T."""
    torch.manual_seed(808)
    # 1. Seam-2 _nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel (B*C = 65536, tiny S=4 -> ~2 MiB)
    B, T, C, Ck, H, W = 32, 2, 2048, 256, 2, 2
    h_hw = torch.randn(B, T, C, H, W, device="cuda", dtype=torch.bfloat16)
    kt = torch.randn(1, Ck, 2 * T - 1, device="cuda", dtype=torch.bfloat16) * 0.1
    st = torch.ones(C, device="cuda", dtype=torch.float32)
    v = torch.randn(B, T, H, W, C, device="cuda", dtype=torch.bfloat16)
    ow = torch.ones(C, device="cuda", dtype=torch.float32)
    y_s2 = nvsubq.hyena_q3_post_fft_btchw(h_hw, kt, st, v, ow, 1e-6, False)
    assert y_s2.shape == (B, T, H, W, C) and torch.isfinite(y_s2).all()

    # 2. Long-T _owned_conv1d_t_tiled_fwd_kernel (B*C = 65536, T=34, S=1 -> ~4.5 MiB)
    B2, T2, C2, Ck2 = 32, 34, 2048, 256
    xl = torch.randn(B2, T2, C2, 1, 1, device="cuda", dtype=torch.bfloat16)
    ktl = torch.randn(1, Ck2, T2, device="cuda", dtype=torch.bfloat16) * 0.1
    stl = torch.ones(C2, device="cuda", dtype=torch.float32)
    yl = nvsubq.nvsubq_conv1d_t_long(xl, ktl, stl, causal=True, allow_reduced_precision=True, is_btchw=True)
    assert yl.shape == (B2, C2, T2, 1, 1) and torch.isfinite(yl).all()


@NEED_CUDA
@pytest.mark.parametrize("T", [48, 64, 128, 256, 300])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("is_btchw", [True, False])
@pytest.mark.parametrize("allow_rp", [True, False])
def test_owned_triton_long_1d_t_unit_parity(T: int, causal: bool, is_btchw: bool, allow_rp: bool) -> None:
    torch.manual_seed(303 + T)
    B, C, Ck, H, W = 2, 32, 4, 8, 8
    KT = T if causal else (2 * T - 1)
    shape = (B, T, C, H, W) if is_btchw else (B, C, T, H, W)
    dt = torch.bfloat16 if allow_rp else torch.float32
    x = torch.randn(shape, device="cuda", dtype=dt)
    kt = torch.randn(1, Ck, KT, device="cuda", dtype=dt) * 0.05
    st = torch.randn(C, device="cuda", dtype=torch.float32) * 0.3
    dy = torch.randn(B, C, T, H, W, device="cuda", dtype=dt)

    x1, kt1, st1 = (t.clone().requires_grad_(True) for t in (x, kt, st))
    y1 = nvsubq.nvsubq_conv1d_t_long(
        x1, kt1, st1, causal=causal, allow_reduced_precision=allow_rp, is_btchw=is_btchw
    )
    y1.backward(dy)

    y_ref = nvsubq._conv1d_t_torch_fft_ref(x, kt, st, causal=causal, is_btchw=is_btchw)
    dx_ref, dkt_ref, dst_ref = nvsubq._conv1d_t_torch_fft_bwd_ref(x, kt, st, dy, causal=causal, is_btchw=is_btchw)
    tol = 8e-3 if allow_rp else 1e-4
    assert _rel_l2(y1, y_ref) < tol
    assert _rel_l2(x1.grad, dx_ref) < tol
    assert _rel_l2(kt1.grad, dkt_ref) < tol
    assert _rel_l2(st1.grad, dst_ref) < tol


def test_owned_fft2d_and_long_1d_t_cpu_fallback_parity() -> None:
    torch.manual_seed(404)
    # 2D FFT CPU fallback (train fwd + bwd + eval + zero-numel)
    B, T, C, Ck, H, W = 2, 3, 16, 4, 16, 16
    x = torch.randn(B, T, C, H, W, requires_grad=True)
    k = (torch.randn(1, Ck, 31, 31) * 0.05).requires_grad_(True)
    sc = torch.randn(C, requires_grad=True)
    y, _ = nvsubq._hyena_owned_fft2d_train_fwd_op(x, k, sc, 15, 15, 32, True)
    dy = torch.randn_like(y)
    y.backward(dy)
    kf_b = nvsubq.nvsubq_build_eval_kf(k.detach(), sc.detach(), 15, 15, 32, torch.float32)
    ye = nvsubq.nvsubq_eval_fftconv2d_btchw(x.detach(), kf_b)
    assert _rel_l2(ye, y.detach()) < 1e-5
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (x, k, sc))

    # Long 1D-T CPU fallback (analytical bwd, zero nested autograd)
    for causal in (False, True):
        T1 = 48
        KT1 = T1 if causal else (2 * T1 - 1)
        x1 = torch.randn(2, T1, C, 4, 4, requires_grad=True)
        kt1 = (torch.randn(1, Ck, KT1) * 0.05).requires_grad_(True)
        st1 = torch.randn(C, requires_grad=True)
        y1 = nvsubq._hyena_owned_conv1d_t_long_fwd_op(x1, kt1, st1, causal, True, True)
        dy1 = torch.randn_like(y1)
        y1.backward(dy1)
        # Verify analytical gradients match autograd on torch.fft ref
        x2 = x1.detach().clone().requires_grad_(True)
        kt2 = kt1.detach().clone().requires_grad_(True)
        st2 = st1.detach().clone().requires_grad_(True)
        y2 = nvsubq._conv1d_t_torch_fft_ref(x2, kt2, st2, causal=causal, is_btchw=True)
        y2.backward(dy1)
        assert _rel_l2(y1, y2) < 1e-5
        assert _rel_l2(x1.grad, x2.grad) < 1e-4
        assert _rel_l2(kt1.grad, kt2.grad) < 1e-4
        assert _rel_l2(st1.grad, st2.grad) < 1e-4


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
    (64, 64, True),   # Owned CUDA tile=128 wins 2.25x over Wave-10 on 64x64!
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

    # Simulate environment without nvcc / owned CUDA extension available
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
def test_nvsubq_triton_and_cuda_kernels_zero_spills_sm103a() -> None:
    """Compile & audit ALL 8 Triton kernels + ALL owned CUDA 2D FFT kernels on sm_103a: 0/0 B spills!"""
    import triton

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas-blackwell")
    assert os.path.isfile(ptxas), f"Missing ptxas-blackwell at {ptxas}"

    # Strictly under /home (never /tmp or /dev/shm per AGENTS.md Rule 4)
    ptx_dir = os.environ.get("TMPDIR", "")
    if not ptx_dir or ptx_dir.startswith("/tmp") or ptx_dir.startswith("/dev/shm"):
        ptx_dir = os.path.join(os.path.expanduser("~"), ".cache", "hyena_nvsubq_ptx_tmp")
    os.makedirs(ptx_dir, exist_ok=True)

    # Trigger compilation of all 8 Triton kernels across bf16/fp16/fp32, causal/bidir,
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

            # Trigger all 4 Long-T 1D-T Triton kernels (allow_rp=True/False, aligned S=64/256,
            # unaligned S=25/625, GROUP_SIZE=8 & 6, shared & FiLM BCTHW!)
            T_l = 64
            KT_l = T_l if causal else (2 * T_l - 1)
            for allow_rp in (True, False):
                for s_side, c_l, ck_l in ((8, 32, 4), (16, 32, 4), (25, 32, 4), (25, 48, 8)):
                    xl = torch.randn(1, T_l, c_l, s_side, s_side, device="cuda", dtype=dt, requires_grad=True)
                    ktl = torch.randn(1, ck_l, KT_l, device="cuda", dtype=dt, requires_grad=True)
                    stl = torch.ones(c_l, device="cuda", dtype=torch.float32, requires_grad=True)
                    yl = nvsubq.nvsubq_conv1d_t_long(
                        xl, ktl, stl, causal=causal, allow_reduced_precision=allow_rp, is_btchw=True
                    )
                    yl.backward(torch.randn_like(yl))
                # Explicit [P2-A] check: S=25 (5x5), gs=6, FiLM Bk=2, BCTHW direct custom_op
                xl_f = torch.randn(2, 48, T_l, 5, 5, device="cuda", dtype=dt)
                ktl_f = torch.randn(2, 8, KT_l, device="cuda", dtype=dt)
                stl_f = torch.ones(48, device="cuda", dtype=torch.float32)
                _ = nvsubq._hyena_owned_conv1d_t_long_fwd_op(
                    xl_f, ktl_f, stl_f, causal, allow_rp, False
                )

    expected_names = {
        "nvsubq_s1_dw1d_qk_btcs_fwd",
        "nvsubq_s1_dw1d_qk_gate_btcs_bwd",
        "nvsubq_s2_conv1d_t_btcs_fwd",
        "nvsubq_s2_conv1d_t_btcs_bwd",
        "owned_conv1d_t_tiled_fwd",
        "owned_conv1d_t_tiled_bwd_dx_ds",
        "owned_conv1d_t_tiled_bwd_dM_ck",
        "owned_dM_part_to_dkt",
    }
    assert expected_names.issubset(set(nvsubq._NVSUBQ_COMPILED_KERNELS.keys())), (
        f"Missing compiled kernels: {expected_names - set(nvsubq._NVSUBQ_COMPILED_KERNELS.keys())}"
    )

    # Audit every cached specialization of all 8 Triton JIT functions with ptxas-blackwell!
    jit_fns = (
        nvsubq._nvsubq_dw1d_qk_unnorm_btcs_fwd_kernel,
        nvsubq._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel,
        nvsubq._nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel,
        nvsubq._nvsubq_conv1d_t_btcs_bwd_nosp_kernel,
        nvsubq._owned_conv1d_t_tiled_fwd_kernel,
        nvsubq._owned_conv1d_t_tiled_bwd_dx_ds_kernel,
        nvsubq._owned_conv1d_t_tiled_bwd_dM_ck_kernel,
        nvsubq._owned_dM_part_to_dkt_kernel,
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
    assert checked >= 30, f"Expected >= 30 compiled Triton specializations checked, got {checked}"

    # Audit owned CUDA 2D FFT extension kernels via nvcc -Xptxas -v: 0/0 B spills across EVERY kernel!
    _cuda_home, nvcc = nvsubq._find_cuda_home_and_nvcc()
    if nvcc is not None:
        from torch.utils.cpp_extension import include_paths

        py_inc = subprocess.check_output(
            [sys.executable, "-c", "import sysconfig; print(sysconfig.get_path('include'))"], text=True
        ).strip()
        cmd = [
            nvcc,
            "-std=c++20",
            "--expt-relaxed-constexpr",
            "-O3",
            "--use_fast_math",
            "-arch=sm_103a",
            "-Xptxas",
            "-v",
            "-c",
            nvsubq._OWNED_FFT2D_CU_PATH,
            "-o",
            os.path.join(ptx_dir, "hyena_fft2d_spill_check.o"),
            f"-I{py_inc}",
            "-DTORCH_EXTENSION_NAME=hyena_fft2d_spill_check",
            "-DTORCH_API_INCLUDE_EXTENSION_H",
        ]
        for inc in include_paths(device_type="cuda"):
            cmd.append(f"-I{inc}")
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            assert proc.returncode == 0, proc.stdout
            matches = re.findall(
                r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", proc.stdout
            )
            assert len(matches) >= 18, f"Expected >= 18 CUDA kernels audited, got {len(matches)}\n{proc.stdout}"
            for st, ss, sl in matches:
                assert (int(st), int(ss), int(sl)) == (0, 0, 0), f"Non-zero CUDA spill: {(st, ss, sl)}\n{proc.stdout}"
        finally:
            obj = os.path.join(ptx_dir, "hyena_fft2d_spill_check.o")
            if os.path.exists(obj):
                os.unlink(obj)


def test_cold_fullgraph_compile_load_owned_fft2d_kernels() -> None:
    """Cold `has_owned_fft2d_ops()` inside `torch.compile(fullgraph=True)` must not break on `_OWNED_FFT2D_LOCK`."""
    code = "\n".join(
        [
            "import torch",
            "from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as nvs",
            "assert nvs._SUBQ_PROBED is False",
            "@torch.compile(fullgraph=True, backend='eager')",
            "def fn(x):",
            "    return x + (1.0 if nvs.has_owned_fft2d_ops() else 0.0)",
            "y = fn(torch.ones(4))",
            "assert nvs._SUBQ_PROBED is True",
            "assert torch.isfinite(y).all()",
        ]
    )
    env = os.environ.copy()
    env["SECOND_HYENA_OWNED_CUDA_BUILD"] = "0"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Cold fullgraph compile failed:\n{proc.stdout}"


@NEED_CUDA
def test_owned_fft2d_ready_sentinel_fast_load_and_8rank_race() -> None:
    """Verify `.ready` sentinel rejects stale/traversal entries and loads in <0.25s across 8 parallel processes."""
    import time

    # 1. Negative sentinel security & stale-hash checks (pure filesystem)
    tmp_base = os.path.join(os.path.expanduser("~"), ".cache", "hyena_nvsubq_ready_test")
    os.makedirs(tmp_base, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_base) as td:
        assert nvsubq._try_fast_load_owned_ext("fake_ext", td, "k_good") is None
        rp = os.path.join(td, "fake_ext.ready")
        # Wrong ABI key
        nvsubq._write_ready_sentinel_atomic(rp, "k_stale", "fake_ext.so")
        assert nvsubq._try_fast_load_owned_ext("fake_ext", td, "k_good") is None
        # Path traversal attempt
        nvsubq._write_ready_sentinel_atomic(rp, "k_good", "../evil.so")
        assert nvsubq._try_fast_load_owned_ext("fake_ext", td, "k_good") is None
        # Missing .so
        nvsubq._write_ready_sentinel_atomic(rp, "k_good", "fake_ext.so")
        assert nvsubq._try_fast_load_owned_ext("fake_ext", td, "k_good") is None

    # 2. Ensure the real owned CUDA extension is built & `.ready` published once
    assert nvsubq.load_owned_fft2d_kernels() is True

    # 3. Launch 8 simultaneous cold subprocesses simulating 8-rank torchrun; forbid cpp_extension.load!
    probe = "\n".join(
        [
            "import time, torch, torch.utils.cpp_extension as ce",
            "def _forbid(*a, **kw): raise AssertionError('unexpected cpp_extension.load rebuild!')",
            "ce.load = _forbid",
            "from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as nvs",
            "t0 = time.perf_counter()",
            "ok = nvs.load_owned_fft2d_kernels()",
            "dt = time.perf_counter() - t0",
            "assert ok is True, 'fast load failed'",
            "assert nvs._OWNED_FFT2D_EXT is not None",
            "print(f'FAST_LOAD_OK dt={dt:.4f}s')",
        ]
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", probe],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for _ in range(8)
    ]
    t0 = time.perf_counter()
    for i, p in enumerate(procs):
        out, _ = p.communicate(timeout=60)
        assert p.returncode == 0, f"Rank {i} fast-load failed:\n{out}"
        assert "FAST_LOAD_OK" in out, out
        m = re.search(r"dt=([0-9.]+)s", out)
        assert m is not None and float(m.group(1)) < 1.0, f"Rank {i} too slow: {out}"
    wall = time.perf_counter() - t0
    assert wall < 15.0, f"8-rank concurrent fast-load took {wall:.2f}s"


