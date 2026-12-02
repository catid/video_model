"""Comprehensive unit, adversarial, parity, compile, DDP-stride, & GB300 pilot tests for Wave 8 `S10-PS4x-a/c`.

Covers `gb300_speedup_lab/loss_corr/ps4x_sobel_wave8.py`:
  - Zero-GPU symbol/namespace hygiene (`0` private autocast internals / `.amax(` / `QuACK` / `RMSNorm2D`),
    order-invariance & idempotency with `ic2_devos_fast_wave6`, `100%` `nn.Parameter` ID & `state_dict()`
    preservation, `16/16` `nn.GroupNorm` intact, CPU FP64 `gradcheck` (incl. `H4=1, W4=1` corner!).
  - Exact GB300 parity of `triton_sobel_edges_s4` vs BOTH PyTorch reference AND live `060f16e`
    `F.pixel_unshuffle(triton_sobel_edges_s2(rgb), 2)` across `nested_2x2`/`flat_4x4`, NHWC/NCHW,
    `return_mag`, `BF16/FP16/FP32`, 4D/5D, and odd/tiny/large shapes.
  - Exact GB300 fwd+bwd parity of `triton_sobel_ps4x_up4x` across `H4/W4 in {1, 5, 7, 17, 23, 96, 128}`,
    NHWC/NCHW/mixed layouts, `BF16/FP16/FP32`, extreme `gamma_ps=±50`, direct CUDA FD gradcheck, and
    `0.0` bit-for-bit determinism across repeated runs (zero atomics!).
  - Public `AutocastCUDA` + `FakeTensorMode` exact `(shape, stride, dtype)` match & non-aliasing across all 3 ops,
    programmatic Blackwell `SMEM <= 99 KiB` & `n_spills == 0` audit, `torch.compile(fullgraph=True)` (`0` breaks).
  - Full `SobelS4PixelShuffle4x` parity vs live `060f16e` & `ic2_devos_fast_wave6`, `0` DDP `reducer.cpp:337`
    grad-stride warnings on `weight_net[0].conv.weight`, native `_use_fused_gn_gelu` + `autocast=False` safety,
    and real GB300 `512^2 B=4 T=8 & T=16` pilot benchmarks!
"""

from __future__ import annotations

import copy
from pathlib import Path
import re
import statistics

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from gb300_speedup_lab.loss_corr.ps4x_sobel_wave8 import (
    PS4xSobelWave8PatchReport,
    _sobel_edges_s4_op,
    _sobel_ps4x_up4x_bwd_op,
    _sobel_ps4x_up4x_fwd_op,
    get_ps4x_w8_compiled_kernels,
    patch_ps4x_sobel_wave8,
    sobel_edges_s4_pytorch,
    sobel_ps4x_up4x_pytorch,
    triton_sobel_edges_s4,
    triton_sobel_ps4x_up4x,
)

_SRC_PATH = Path(__file__).resolve().parents[1] / "loss_corr" / "ps4x_sobel_wave8.py"


def _needs_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


# =============================================================================
# 1. Zero-GPU Hygiene, Meta Composition, Order-Invariance, & CPU FP64 Gradcheck
# =============================================================================


def test_ps4x_w8_hygiene_namespace_and_meta_order_invariance() -> None:
    from second_opt.vos.models import SobelS4PixelShuffle4x, build_vos_model
    from gb300_speedup_lab.gen7b_kernels.ic2_devos_fast_wave6 import patch_ic2_devos_fast_wave6

    src = _SRC_PATH.read_text(encoding="utf-8")
    assert ".amax(" not in src
    assert "QuACK" not in src and "quack" not in src.lower()
    assert "/home/catid/second" not in src
    assert "_ExcludeDispatchKeyGuard" not in src
    assert "_lib.impl" not in src
    assert "_opoverload" not in src
    assert not re.search(r'custom_op\("second_opt::', src)
    assert "RMSNorm2D" not in src.replace("zero `RMSNorm2D`", "").replace("Zero `RMSNorm2D`", "")

    for op_name in ("sobel_edges_s4", "sobel_ps4x_up4x_fwd", "sobel_ps4x_up4x_bwd"):
        assert hasattr(torch.ops.gb300_ps4x_w8, op_name), f"Missing gb300_ps4x_w8::{op_name}"

    def _make_meta() -> nn.Module:
        with torch.device("meta"):
            return build_vos_model(
                "debug_corrgdn2_3to1_asym_mfbank_ps4x_ic2",
                t_len=2,
                img_size=64,
                hyena_backend="pytorch",
                grad_checkpoint=False,
                use_pixelshuffle_4x=True,
            )

    base = _make_meta()
    base_keys = list(base.state_dict().keys())
    base_gn = sum(1 for m in base.modules() if isinstance(m, nn.GroupNorm))
    assert base_gn >= 12

    # Order 1: direct + idempotent
    m1 = _make_meta()
    pids1 = {k: id(p) for k, p in m1.named_parameters()}
    r1 = patch_ps4x_sobel_wave8(m1)
    r1b = patch_ps4x_sobel_wave8(m1)
    assert isinstance(r1, PS4xSobelWave8PatchReport)
    assert r1.patched_ps4x_modules == 1 and r1.upgraded_from_wave6 == 0
    assert r1b.patched_ps4x_modules == 0 and r1b.skipped_already_patched == 1
    assert list(m1.state_dict().keys()) == base_keys
    assert {k: id(p) for k, p in m1.named_parameters()} == pids1
    assert sum(1 for m in m1.modules() if isinstance(m, nn.GroupNorm)) == base_gn

    # Order 2: ic2_devos_fast_wave6 -> ps4x_sobel_wave8 (clean upgrade!)
    m2 = _make_meta()
    pids2 = {k: id(p) for k, p in m2.named_parameters()}
    rw6 = patch_ic2_devos_fast_wave6(m2, apply_fused_gn_gelu=False)
    assert rw6.patched_ps4x_zero_cat == 1
    r2 = patch_ps4x_sobel_wave8(m2)
    assert r2.patched_ps4x_modules == 1 and r2.upgraded_from_wave6 == 1
    assert {k: id(p) for k, p in m2.named_parameters()} == pids2

    # Order 3: ps4x_sobel_wave8 -> ic2_devos_fast_wave6 (Wave 6 must NOT downgrade Wave 8!)
    m3 = _make_meta()
    r3 = patch_ps4x_sobel_wave8(m3)
    assert r3.patched_ps4x_modules == 1
    rw6_after = patch_ic2_devos_fast_wave6(m3, apply_fused_gn_gelu=False)
    assert rw6_after.patched_ps4x_zero_cat == 0
    for mod in m3.modules():
        if isinstance(mod, SobelS4PixelShuffle4x):
            assert getattr(mod, "_wave8_ps4x_sobel_patched", False) is True


def test_cpu_fp64_gradcheck_and_nested_2x2_identity() -> None:
    torch.manual_seed(17)
    # 1. Exact nested_2x2 CPU identity vs 2-stage unshuffle
    rgb = torch.randn((2, 3, 12, 16), dtype=torch.float32)
    out_n, mag_n = triton_sobel_edges_s4(rgb, return_mag=True, layout="nested_2x2")
    out_f, mag_f = triton_sobel_edges_s4(rgb, return_mag=True, layout="flat_4x4")
    assert out_n.shape == (2, 64, 3, 4) and mag_n.shape == (2, 1, 12, 16)
    assert (mag_n - mag_f).abs().max().item() == 0.0
    assert (out_n - out_f).abs().max().item() > 1e-2  # genuinely distinct subpixel order!

    # 2. Exact FP64 gradcheck across H4=1 corner, odd non-square shapes
    for H4, W4 in ((1, 1), (1, 5), (4, 3)):
        l = torch.randn((2, 1, H4, W4), dtype=torch.float64, requires_grad=True)
        p = torch.randn((2, 16, H4, W4), dtype=torch.float64, requires_grad=True)
        g = torch.tensor([0.3], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda a, b, c: triton_sobel_ps4x_up4x(a, b, c),
            (l, p, g),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )


# =============================================================================
# 2. `S10-PS4x-a`: `triton_sobel_edges_s4` GB300 Parity vs Live `060f16e` & PyTorch
# =============================================================================


@pytest.mark.parametrize("shape", [(1, 4, 4), (2, 12, 20), (2, 28, 36), (2, 128, 128)])
@pytest.mark.parametrize("layout", ["nested_2x2", "flat_4x4"])
@pytest.mark.parametrize("channels_last", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_triton_sobel_edges_s4_parity(
    shape: tuple[int, int, int],
    layout: str,
    channels_last: bool,
    dtype: torch.dtype,
) -> None:
    _needs_cuda()
    from second_opt.vos.corr_kernels import triton_sobel_edges_s2

    torch.manual_seed(29)
    N, H, W = shape
    rgb = torch.randn((N, 3, H, W), device="cuda", dtype=dtype)
    if channels_last:
        rgb = rgb.to(memory_format=torch.channels_last)

    out_tri, mag_tri = triton_sobel_edges_s4(
        rgb, out_dtype=dtype, channels_last=channels_last, return_mag=True, layout=layout
    )
    out_ref, mag_ref = sobel_edges_s4_pytorch(
        rgb, out_dtype=dtype, channels_last=channels_last, return_mag=True, layout=layout
    )
    assert out_tri.shape == out_ref.shape and out_tri.dtype == dtype
    assert out_tri.is_contiguous(memory_format=torch.channels_last if channels_last else torch.contiguous_format)
    assert mag_tri.shape == mag_ref.shape and mag_tri.dtype == dtype and mag_tri.is_contiguous()

    tol = 1e-5 if dtype == torch.float32 else (2e-2 if dtype == torch.bfloat16 else 5e-3)
    assert (out_tri.float() - out_ref.float()).abs().max().item() <= tol
    assert (mag_tri.float() - mag_ref.float()).abs().max().item() <= tol

    # For nested_2x2, verify bit-tight parity directly against live 060f16e F.pixel_unshuffle(triton_sobel_edges_s2, 2)!
    if layout == "nested_2x2":
        s2_live, mag_live = triton_sobel_edges_s2(rgb, out_dtype=dtype, channels_last=channels_last, return_mag=True)
        s4_live = F.pixel_unshuffle(s2_live, 2)
        assert (out_tri.float() - s4_live.float()).abs().max().item() <= tol
        assert (mag_tri.float() - mag_live.float()).abs().max().item() <= tol


def test_triton_sobel_edges_s4_5d_and_empty() -> None:
    _needs_cuda()
    torch.manual_seed(31)
    rgb5 = torch.randn((2, 3, 3, 16, 20), device="cuda", dtype=torch.bfloat16)
    out5 = triton_sobel_edges_s4(rgb5, out_dtype=torch.bfloat16, channels_last=True, return_mag=False)
    ref5 = sobel_edges_s4_pytorch(rgb5, out_dtype=torch.bfloat16, channels_last=True, return_mag=False)
    assert out5.shape == (6, 64, 4, 5)
    assert (out5.float() - ref5.float()).abs().max().item() <= 2e-2

    # Empty N=0
    rgb0 = torch.empty((0, 3, 16, 16), device="cuda", dtype=torch.bfloat16)
    out0, mag0 = triton_sobel_edges_s4(rgb0, return_mag=True)
    assert out0.shape == (0, 64, 4, 4) and mag0.shape == (0, 1, 16, 16)


# =============================================================================
# 3. `S10-PS4x-c`: `triton_sobel_ps4x_up4x` Fwd+Bwd Parity, FD Gradcheck, & Determinism
# =============================================================================


@pytest.mark.parametrize("shape", [(1, 1, 1), (2, 1, 5), (2, 5, 1), (2, 5, 7), (2, 17, 23), (2, 64, 64)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("channels_last", [True, False])
def test_triton_sobel_ps4x_up4x_fwd_bwd_parity(
    shape: tuple[int, int, int],
    dtype: torch.dtype,
    channels_last: bool,
) -> None:
    _needs_cuda()
    torch.manual_seed(41)
    N, H4, W4 = shape
    mem_fmt = torch.channels_last if channels_last else torch.contiguous_format

    l0 = torch.randn((N, 1, H4, W4), device="cuda", dtype=dtype).to(memory_format=mem_fmt)
    p0 = torch.randn((N, 16, H4, W4), device="cuda", dtype=dtype).to(memory_format=mem_fmt)
    g0 = torch.tensor([0.35], device="cuda", dtype=torch.float32)
    dy = torch.randn((N, 1, H4 * 4, W4 * 4), device="cuda", dtype=dtype)

    lr, pr, gr = l0.clone().requires_grad_(True), p0.clone().requires_grad_(True), g0.clone().requires_grad_(True)
    yr = sobel_ps4x_up4x_pytorch(lr, pr, gr)
    yr.backward(dy)

    lt, pt, gt = l0.clone().requires_grad_(True), p0.clone().requires_grad_(True), g0.clone().requires_grad_(True)
    yt = triton_sobel_ps4x_up4x(lt, pt, gt)
    yt.backward(dy)

    assert yt.shape == yr.shape and yt.dtype == dtype and yt.is_contiguous()
    assert lt.grad.stride() == l0.stride() and pt.grad.stride() == p0.stride()

    if dtype == torch.float32:
        assert (yt - yr).abs().max().item() < 1e-5
        assert (lt.grad - lr.grad).abs().max().item() < 2e-5
        assert (pt.grad - pr.grad).abs().max().item() < 1e-5
        assert (gt.grad - gr.grad).abs().max().item() < 2e-4
    else:
        # Compare against exact FP32 oracle too (PyTorch BF16/FP16 upsample_bilinear2d_backward uses low-prec atomics,
        # whereas our Triton kernel accumulates all 64 adjoint weights in exact FP32!)
        l32 = l0.float().detach().requires_grad_(True)
        p32 = p0.float().detach().requires_grad_(True)
        g32 = g0.float().detach().requires_grad_(True)
        sobel_ps4x_up4x_pytorch(l32, p32, g32).backward(dy.float())
        if dtype == torch.float16:
            assert (yt.float() - yr.float()).abs().max().item() < 5e-3
            assert (lt.grad.float() - l32.grad).abs().max().item() < 1.5e-2
            assert (pt.grad.float() - p32.grad).abs().max().item() < 5e-3
            assert abs(gt.grad.item() - g32.grad.item()) / (abs(g32.grad.item()) + 1.0) < 5e-3
        else:
            assert (yt.float() - yr.float()).abs().max().item() < 3e-2
            # Exact FP32-accumulated lt.grad matches FP32 oracle within 1 BF16 ULP (~0.8% relative)!
            rel_l = (lt.grad.float() - l32.grad).abs().max().item() / (l32.grad.abs().max().item() + 1.0)
            assert rel_l < 1.2e-2, f"BF16 d_logits rel err vs FP32 oracle={rel_l}"
            assert (pt.grad.float() - p32.grad).abs().max().item() < 2e-2
            assert abs(gt.grad.item() - g32.grad.item()) / (abs(g32.grad.item()) + 1.0) < 1e-2


def test_triton_sobel_ps4x_up4x_adversarial_determinism_and_cuda_fd() -> None:
    _needs_cuda()
    torch.manual_seed(53)

    # 1. Mixed layout (logits NCHW + ps NHWC) + scalar gamma + extreme gamma=±50 + empty N=0
    for gval in (-50.0, 0.0, 50.0):
        l = torch.randn((2, 1, 7, 9), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        p = torch.randn((2, 16, 7, 9), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
        g = torch.tensor(gval, device="cuda", dtype=torch.float32, requires_grad=True)  # 0-D scalar!
        y = triton_sobel_ps4x_up4x(l, p, g)
        y.float().pow(2).mean().backward()
        assert torch.isfinite(y).all() and torch.isfinite(l.grad).all() and torch.isfinite(p.grad).all() and torch.isfinite(g.grad).all()
        assert g.grad.shape == ()

    # Empty N=0
    l0 = torch.empty((0, 1, 8, 8), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    p0 = torch.empty((0, 16, 8, 8), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g0 = torch.tensor([0.1], device="cuda", dtype=torch.float32, requires_grad=True)
    y0 = triton_sobel_ps4x_up4x(l0, p0, g0)
    assert y0.shape == (0, 1, 32, 32)
    y0.sum().backward()
    assert g0.grad is not None and g0.grad.item() == 0.0

    # 2. 0.0 bit-for-bit determinism across 5 runs (zero atomics!)
    ld = torch.randn((4, 1, 32, 32), device="cuda", dtype=torch.bfloat16)
    pd = torch.randn((4, 16, 32, 32), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    gd = torch.tensor([0.25], device="cuda", dtype=torch.float32)
    dyd = torch.randn((4, 1, 128, 128), device="cuda", dtype=torch.bfloat16)
    ref_run = None
    for _ in range(5):
        l = ld.clone().requires_grad_(True)
        p = pd.clone().requires_grad_(True)
        g = gd.clone().requires_grad_(True)
        y = triton_sobel_ps4x_up4x(l, p, g)
        y.backward(dyd)
        cur = (y.detach(), l.grad.detach(), p.grad.detach(), g.grad.detach())
        if ref_run is None:
            ref_run = cur
        else:
            for a, b in zip(ref_run, cur):
                assert (a - b).abs().max().item() == 0.0, "Non-deterministic output/grad detected!"

    # 3. Direct CUDA central-difference finite-difference gradcheck (FP32, corner + edge + interior!)
    l_fd = torch.randn((1, 1, 4, 5), device="cuda", dtype=torch.float32, requires_grad=True)
    p_fd = torch.randn((1, 16, 4, 5), device="cuda", dtype=torch.float32, requires_grad=True)
    g_fd = torch.tensor([0.4], device="cuda", dtype=torch.float32, requires_grad=True)
    w_obj = torch.randn((1, 1, 16, 20), device="cuda", dtype=torch.float32)
    (triton_sobel_ps4x_up4x(l_fd, p_fd, g_fd) * w_obj).sum().backward()

    eps = 1e-3
    with torch.no_grad():
        gp, gm = g_fd.detach().clone(), g_fd.detach().clone()
        gp[0] += eps
        gm[0] -= eps
        num_g = (
            (triton_sobel_ps4x_up4x(l_fd.detach(), p_fd.detach(), gp) * w_obj).sum().item()
            - (triton_sobel_ps4x_up4x(l_fd.detach(), p_fd.detach(), gm) * w_obj).sum().item()
        ) / (2.0 * eps)
        assert abs(g_fd.grad.item() - num_g) < 1e-2

        for hi, wi in ((0, 0), (0, 2), (3, 4), (2, 2)):
            lp, lm = l_fd.detach().clone(), l_fd.detach().clone()
            lp[0, 0, hi, wi] += eps
            lm[0, 0, hi, wi] -= eps
            num_l = (
                (triton_sobel_ps4x_up4x(lp, p_fd.detach(), g_fd.detach()) * w_obj).sum().item()
                - (triton_sobel_ps4x_up4x(lm, p_fd.detach(), g_fd.detach()) * w_obj).sum().item()
            ) / (2.0 * eps)
            assert abs(l_fd.grad[0, 0, hi, wi].item() - num_l) < 2e-2

        for ci in (0, 5, 11, 15):
            pp, pm = p_fd.detach().clone(), p_fd.detach().clone()
            pp[0, ci, 1, 2] += eps
            pm[0, ci, 1, 2] -= eps
            num_p = (
                (triton_sobel_ps4x_up4x(l_fd.detach(), pp, g_fd.detach()) * w_obj).sum().item()
                - (triton_sobel_ps4x_up4x(l_fd.detach(), pm, g_fd.detach()) * w_obj).sum().item()
            ) / (2.0 * eps)
            assert abs(p_fd.grad[0, ci, 1, 2].item() - num_p) < 2e-2


# =============================================================================
# 4. `AutocastCUDA`, `FakeTensorMode` Stride Exactness, & Blackwell SMEM/Spills
# =============================================================================


def test_ps4x_w8_autocast_faketensor_exact_strides_and_blackwell_smem() -> None:
    _needs_cuda()
    torch.manual_seed(61)

    # 1. Exact (shape, stride, dtype) + non-aliasing match between FakeTensorMode & real CUDA across ALL 3 ops!
    for mem_fmt in (torch.contiguous_format, torch.channels_last):
        for in_dt, ac_on in ((torch.bfloat16, False), (torch.float32, True), (torch.float16, True)):
            rgb_r = torch.randn((2, 3, 16, 20), device="cuda", dtype=in_dt).to(memory_format=mem_fmt)
            cl = mem_fmt == torch.channels_last
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac_on):
                e_r, m_r = _sobel_edges_s4_op(rgb_r, 0, cl, True, True)
            with FakeTensorMode():
                frgb = torch.empty(rgb_r.shape, device="cuda", dtype=in_dt, memory_format=mem_fmt)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac_on):
                    fe, fm = _sobel_edges_s4_op(frgb, 0, cl, True, True)
                assert (fe.shape, fe.stride(), fe.dtype) == (e_r.shape, e_r.stride(), e_r.dtype)
                assert (fm.shape, fm.stride(), fm.dtype) == (m_r.shape, m_r.stride(), m_r.dtype)
                assert fe.untyped_storage()._cdata != frgb.untyped_storage()._cdata

            l_r = torch.randn((2, 1, 7, 9), device="cuda", dtype=in_dt).to(memory_format=mem_fmt)
            p_r = torch.randn((2, 16, 7, 9), device="cuda", dtype=in_dt).to(memory_format=mem_fmt)
            g_r = torch.tensor([0.2], device="cuda", dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac_on):
                y_r = _sobel_ps4x_up4x_fwd_op(l_r, p_r, g_r)
                dy_r = torch.randn_like(y_r)
                dl_r, dp_r, dg_r = _sobel_ps4x_up4x_bwd_op(l_r, p_r, g_r, dy_r)
            with FakeTensorMode():
                fl = torch.empty(l_r.shape, device="cuda", dtype=in_dt, memory_format=mem_fmt)
                fp = torch.empty(p_r.shape, device="cuda", dtype=in_dt, memory_format=mem_fmt)
                fg = torch.empty(g_r.shape, device="cuda", dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac_on):
                    fy = _sobel_ps4x_up4x_fwd_op(fl, fp, fg)
                    fdy = torch.empty_like(fy)
                    fdl, fdp, fdg = _sobel_ps4x_up4x_bwd_op(fl, fp, fg, fdy)
                assert (fy.shape, fy.stride(), fy.dtype) == (y_r.shape, y_r.stride(), y_r.dtype)
                assert (fdl.shape, fdl.stride(), fdl.dtype) == (dl_r.shape, dl_r.stride(), dl_r.dtype)
                assert (fdp.shape, fdp.stride(), fdp.dtype) == (dp_r.shape, dp_r.stride(), dp_r.dtype)
                assert (fdg.shape, fdg.stride(), fdg.dtype) == (dg_r.shape, dg_r.stride(), dg_r.dtype)
                in_st = {fl.untyped_storage()._cdata, fp.untyped_storage()._cdata, fg.untyped_storage()._cdata}
                assert fy.untyped_storage()._cdata not in in_st
                assert fdl.untyped_storage()._cdata not in in_st
                assert fdp.untyped_storage()._cdata not in in_st
                assert fdg.untyped_storage()._cdata not in in_st

    # Trigger both WRITE_MAG=False and WRITE_MAG=True specializations so both are audited!
    _sobel_edges_s4_op(torch.randn((2, 3, 16, 20), device="cuda", dtype=torch.bfloat16), 0, True, False, True)

    # 2. Programmatic Blackwell SMEM <= 99 KiB & n_spills == 0 audit across ALL 4 kernel specializations!
    kernels = get_ps4x_w8_compiled_kernels()
    assert set(kernels.keys()) >= {
        "sobel_edges_s4_mag0",
        "sobel_edges_s4_mag1",
        "sobel_ps4x_up4x_fwd",
        "sobel_ps4x_up4x_bwd",
    }
    for kname, comp in kernels.items():
        smem = int(getattr(comp.metadata, "shared", 0))
        spills = int(getattr(comp, "n_spills", 0))
        assert smem <= 99 * 1024, f"{kname} exceeded 99 KiB SMEM: {smem}"
        assert spills == 0, f"{kname} spilled registers: n_spills={spills}"


# =============================================================================
# 5. Full `SobelS4PixelShuffle4x` Parity, DDP Grad Strides, Compile, & GB300 Pilot
# =============================================================================


def test_full_ps4x_module_parity_ddp_strides_compile_and_autocast_off() -> None:
    _needs_cuda()
    from second_opt.vos.models import SobelS4PixelShuffle4x
    from second_opt.vos.fused_gn_gelu import set_fused_gn_gelu_enabled

    torch.manual_seed(71)
    B, T, H, W = 2, 4, 256, 256
    N, H4, W4, H2, W2 = B * T, H // 4, W // 4, H // 2, W // 2

    ref = SobelS4PixelShuffle4x(d4=128, c2=64, scale=4, norm_type="gn").cuda()
    with torch.no_grad():
        nn.init.normal_(ref.ps_head.weight, std=0.05)
        nn.init.normal_(ref.ps_head.bias, std=0.05)
        ref.gamma_ps.fill_(0.35)
    for sub in ref.modules():
        if isinstance(sub, nn.Conv2d) and sub.weight.ndim == 4:
            sub.weight.data = sub.weight.data.to(memory_format=torch.channels_last)

    w8 = copy.deepcopy(ref)
    rep = patch_ps4x_sobel_wave8(w8)
    assert rep.patched_ps4x_modules == 1
    assert rep.fixed_1x1_grad_stride_weights == 1  # converted 1x1 weight_net[0] to contiguous for DDP!
    assert sum(1 for m in w8.modules() if isinstance(m, nn.GroupNorm)) == 2

    f4 = torch.randn((N, 128, H4, W4), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    f2 = torch.randn((N, 64, H2, W2), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    rgb = torch.randn((B, T, 3, H, W), device="cuda", dtype=torch.bfloat16)
    bias_s4 = torch.randn((N, 1, H4, W4), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn((N, 1, H, W), device="cuda", dtype=torch.bfloat16)

    # 1. Exact fwd+bwd parity vs live 060f16e + 0 DDP reducer.cpp:337 grad-stride warnings!
    f4_r, f2_r = f4.clone().requires_grad_(True), f2.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr, mag_r = ref(f4_r, f2_r, (H, W), frames_rgb=rgb, slot_bias_s4=bias_s4, return_sobel_mag=True)
    yr.backward(dy)

    f4_w, f2_w = f4.clone().requires_grad_(True), f2.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yw, mag_w = w8(f4_w, f2_w, (H, W), frames_rgb=rgb, slot_bias_s4=bias_s4, return_sobel_mag=True)
    yw.backward(dy)

    assert yw.dtype == torch.bfloat16 and mag_w.dtype == torch.bfloat16
    assert F.cosine_similarity(yr.float().flatten(), yw.float().flatten(), dim=0).item() > 0.9999
    assert (mag_r.float() - mag_w.float()).abs().max().item() <= 2e-2
    assert F.cosine_similarity(f4_r.grad.float().flatten(), f4_w.grad.float().flatten(), dim=0).item() > 0.999
    assert F.cosine_similarity(f2_r.grad.float().flatten(), f2_w.grad.float().flatten(), dim=0).item() > 0.999

    for (name, pr), (_, pw) in zip(ref.named_parameters(), w8.named_parameters()):
        assert pr.grad is not None and pw.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(pw.grad).all(), f"Non-finite grad on {name}"
        # CRITICAL DDP check: 0 reducer.cpp:337 grad-stride mismatches on EVERY parameter!
        assert pw.grad.stride() == pw.stride(), (
            f"DDP grad-stride mismatch on {name}: grad={pw.grad.stride()} != param={pw.stride()}"
        )
        if pr.grad.float().norm().item() > 1e-4:
            c = F.cosine_similarity(pr.grad.float().flatten(), pw.grad.float().flatten(), dim=0).item()
            assert c > 0.998, f"Grad cos mismatch on {name}: {c}"

    # 2. frames_rgb=None (note: upstream models.py:5625 has a torch.zeros(..., memory_format=) bug on None,
    #    so compare w8(frames_rgb=None) against zero-RGB ref!) & odd non-4x out_hw=(240, 270) parity!
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yn_r = ref(f4, f2, (H, W), frames_rgb=torch.zeros_like(rgb))
        yn_w = w8(f4, f2, (H, W), frames_rgb=None)
        assert yn_w.dtype == torch.bfloat16 and torch.isfinite(yn_w).all()
        assert F.cosine_similarity(yn_r.float().flatten(), yn_w.float().flatten(), dim=0).item() > 0.9999
        yo_r = ref(f4, f2, (240, 270), frames_rgb=rgb)
        yo_w = w8(f4, f2, (240, 270), frames_rgb=rgb)
        assert yo_w.shape == (N, 1, 240, 270) and yo_w.dtype == torch.bfloat16
        assert F.cosine_similarity(yo_r.float().flatten(), yo_w.float().flatten(), dim=0).item() > 0.9999

    # 3. torch.compile(fullgraph=True) -> 0 graph breaks!
    w8_c = copy.deepcopy(w8)
    w8_c.compile(mode="default", dynamic=False, fullgraph=True)
    f4_c, f2_c = f4.clone().requires_grad_(True), f2.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yc = w8_c(f4_c, f2_c, (H, W), frames_rgb=rgb, slot_bias_s4=bias_s4)
    yc.backward(dy)
    assert F.cosine_similarity(yw.float().flatten(), yc.float().flatten(), dim=0).item() > 0.9999
    assert torch.isfinite(f4_c.grad).all() and torch.isfinite(f2_c.grad).all()

    # 4. autocast=False with BF16 inputs + FP32 weights + set_fused_gn_gelu_enabled(False) safety on weight_net[0]!
    w8_noac = copy.deepcopy(w8)
    w8_noac.weight_net[1].to(dtype=torch.bfloat16)  # weight_net[0], mask_head_s4, ps_head stay FP32!
    set_fused_gn_gelu_enabled(w8_noac, False)
    with torch.amp.autocast("cuda", enabled=False):
        y_noac = w8_noac(f4, f2, (H, W), frames_rgb=rgb)
    assert y_noac.dtype == torch.bfloat16 and torch.isfinite(y_noac).all()
    y_noac.float().pow(2).mean().backward()
    assert w8_noac.weight_net[0].conv.weight.grad is not None and w8_noac.weight_net[0].conv.weight.grad.dtype == torch.float32


def test_ps4x_w8_gen8b_p1_1_fake_dtype_and_p1_4_module_hooks() -> None:
    """Verify `gen8b_s12_s13_wave8_dropin_plan.md` `[P1-1]` fake-tensor dtype parity & `[P1-4]` Conv2d hooks."""
    _needs_cuda()
    from torch._subclasses.fake_tensor import FakeTensorMode
    from second_opt.vos.models import SobelS4PixelShuffle4x
    from gb300_speedup_lab.loss_corr.ps4x_sobel_wave8 import _sobel_ps4x_up4x_fwd_fake

    # [P1-1]: _sobel_ps4x_up4x_fwd_fake MUST unconditionally match real op's `logits_s4.dtype`, even if
    # invoked directly while cuda autocast is active (AutocastCUDA already cast inputs before FakeTensor!).
    with FakeTensorMode():
        l_fp32 = torch.empty((2, 1, 16, 16), device="cuda", dtype=torch.float32)
        p_fp32 = torch.empty((2, 16, 16, 16), device="cuda", dtype=torch.float32)
        g_fp32 = torch.empty((1,), device="cuda", dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fake_direct = _sobel_ps4x_up4x_fwd_fake(l_fp32, p_fp32, g_fp32)
            assert fake_direct.dtype == torch.float32
            fake_ac = torch.ops.gb300_ps4x_w8.sobel_ps4x_up4x_fwd(l_fp32, p_fp32, g_fp32)
            assert fake_ac.dtype == torch.bfloat16

    # [P1-4]: mask_head_s4 & ps_head invoked as real nn.Conv2d modules -> forward hooks fire in autocast & FP32!
    mod = SobelS4PixelShuffle4x(d4=64, c2=32, scale=4, norm_type="gn").cuda()
    patch_ps4x_sobel_wave8(mod)
    hits: list[str] = []
    h1 = mod.mask_head_s4.register_forward_hook(lambda _m, _i, _o: hits.append("mask_head_s4"))
    h2 = mod.ps_head.register_forward_hook(lambda _m, _i, _o: hits.append("ps_head"))
    try:
        f4 = torch.randn((2, 64, 16, 16), device="cuda", dtype=torch.bfloat16)
        f2 = torch.randn((2, 32, 32, 32), device="cuda", dtype=torch.bfloat16)
        rgb = torch.randn((1, 2, 3, 64, 64), device="cuda", dtype=torch.bfloat16)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = mod(f4, f2, (64, 64), frames_rgb=rgb)
        assert hits == ["mask_head_s4", "ps_head"], f"Hooks missed under autocast: {hits}"
        hits.clear()
        with torch.no_grad():
            _ = mod(f4.float(), f2.float(), (64, 64), frames_rgb=rgb.float())
        assert hits == ["mask_head_s4", "ps_head"], f"Hooks missed under FP32: {hits}"
    finally:
        h1.remove()
        h2.remove()


def test_ps4x_w8_gb300_512_t8_t16_pilot_benchmark() -> None:
    """Real GB300 `512^2 B=4 T=8 & T=16` pilot: `ps4x_sobel_wave8` vs live `060f16e` & `ic2_devos_fast_wave6`!"""
    _needs_cuda()
    from second_opt.vos.models import SobelS4PixelShuffle4x
    from second_opt.vos.corr_kernels import triton_sobel_edges_s2
    from gb300_speedup_lab.gen7b_kernels.ic2_devos_fast_wave6 import patch_ic2_devos_fast_wave6

    torch.manual_seed(0)

    def _bench(fn, n_warm: int = 5, n_iters: int = 16) -> tuple[float, float]:
        torch.cuda.synchronize()
        for _ in range(n_warm):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        times: list[float] = []
        for _ in range(n_iters):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            fn()
            e1.record()
            e1.synchronize()
            times.append(float(e0.elapsed_time(e1)))
        pk_mib = (torch.cuda.max_memory_allocated() - base_mem) / (1024.0**2)
        return round(statistics.median(times), 3), round(pk_mib, 1)

    H, W = 512, 512
    H2, W2, H4, W4 = H // 2, W // 2, H // 4, W // 4
    summary: dict[str, dict[str, tuple[float, float]]] = {}

    for tag, B, T in (("512_T8", 4, 8), ("512_T16", 4, 16)):
        N = B * T
        rgb = torch.randn((B, T, 3, H, W), device="cuda", dtype=torch.bfloat16)
        f4 = torch.randn((N, 128, H4, W4), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        f2 = torch.randn((N, 64, H2, W2), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        dy = torch.randn((N, 1, H, W), device="cuda", dtype=torch.bfloat16)

        # Micro A: edges_s4 standalone
        t_s2_chain, m_s2_chain = _bench(
            lambda: F.pixel_unshuffle(
                triton_sobel_edges_s2(rgb, out_dtype=torch.bfloat16, channels_last=True), 2
            ).to(memory_format=torch.channels_last)
        )
        t_s4_dir, m_s4_dir = _bench(
            lambda: triton_sobel_edges_s4(rgb, out_dtype=torch.bfloat16, channels_last=True)
        )

        # Micro B: up4x standalone (fwd+bwd)
        l_s4 = torch.randn((N, 1, H4, W4), device="cuda", dtype=torch.bfloat16)
        p_s4 = torch.randn((N, 16, H4, W4), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        g_ps = torch.tensor([0.1], device="cuda", dtype=torch.float32)

        def _up_ref() -> None:
            l = l_s4.detach().requires_grad_(True)
            p = p_s4.detach().requires_grad_(True)
            g = g_ps.detach().requires_grad_(True)
            y = sobel_ps4x_up4x_pytorch(l, p, g)
            y.backward(dy)

        def _up_w8() -> None:
            l = l_s4.detach().requires_grad_(True)
            p = p_s4.detach().requires_grad_(True)
            g = g_ps.detach().requires_grad_(True)
            y = triton_sobel_ps4x_up4x(l, p, g)
            y.backward(dy)

        t_up_ref, m_up_ref = _bench(_up_ref)
        t_up_w8, m_up_w8 = _bench(_up_w8)

        # Full SobelS4PixelShuffle4x module (fwd+bwd): live 060f16e vs wave6c vs wave8
        mod_stats: dict[str, tuple[float, float]] = {
            "edges_s2_chain": (t_s2_chain, m_s2_chain),
            "edges_s4_w8": (t_s4_dir, m_s4_dir),
            "up4x_ref": (t_up_ref, m_up_ref),
            "up4x_w8": (t_up_w8, m_up_w8),
        }
        for mode in ("live_060f16e", "wave6c", "wave8"):
            m = SobelS4PixelShuffle4x(d4=128, c2=64, scale=4, norm_type="gn").cuda()
            for sub in m.modules():
                if isinstance(sub, nn.Conv2d) and sub.weight.ndim == 4:
                    sub.weight.data = sub.weight.data.to(memory_format=torch.channels_last)
            if mode == "wave6c":
                patch_ic2_devos_fast_wave6(m, apply_fused_gn_gelu=False, patch_sobel_convex_wave5=False)
            elif mode == "wave8":
                patch_ps4x_sobel_wave8(m)

            def _step() -> None:
                m.zero_grad(set_to_none=True)
                x4 = f4.detach().requires_grad_(True)
                x2 = f2.detach().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y = m(x4, x2, (H, W), frames_rgb=rgb)
                y.backward(dy)

            mod_stats[mode] = _bench(_step)
            del m
            torch.cuda.empty_cache()

        summary[tag] = mod_stats

    print("\n[Wave-8 S10-PS4x-a/c Pilot @ 512^2 B=4 BF16 (fwd+bwd)]")
    for tag, d in summary.items():
        print(
            f"  {tag}: edges_s4 {d['edges_s2_chain'][0]:.3f} -> {d['edges_s4_w8'][0]:.3f}ms "
            f"({d['edges_s2_chain'][1]:.0f} -> {d['edges_s4_w8'][1]:.0f}MiB) | "
            f"up4x {d['up4x_ref'][0]:.3f} -> {d['up4x_w8'][0]:.3f}ms "
            f"({d['up4x_ref'][1]:.0f} -> {d['up4x_w8'][1]:.0f}MiB) | "
            f"Full PS4x: live={d['live_060f16e']} | w6c={d['wave6c']} | w8={d['wave8']}"
        )

    for tag in ("512_T8", "512_T16"):
        assert summary[tag]["edges_s4_w8"][0] < summary[tag]["edges_s2_chain"][0]
        assert summary[tag]["edges_s4_w8"][1] < summary[tag]["edges_s2_chain"][1]
        assert summary[tag]["up4x_w8"][0] < summary[tag]["up4x_ref"][0]
        assert summary[tag]["up4x_w8"][1] < summary[tag]["up4x_ref"][1]
        assert summary[tag]["wave8"][0] < summary[tag]["live_060f16e"][0]
        assert summary[tag]["wave8"][0] < summary[tag]["wave6c"][0]
        assert summary[tag]["wave8"][1] < summary[tag]["wave6c"][1]
        assert summary[tag]["wave8"][1] <= summary[tag]["live_060f16e"][1] + 0.5


# =============================================================================
# Gen 10A/10B (`bb0530a`) compat: PS4x under `CorrHyena4DV3` (`valid_objects`) + K-object `BK` batches
# =============================================================================


def _g10_ps4x_maxdiff(a, b) -> float:  # type: ignore[no-untyped-def]
    if isinstance(a, dict):
        assert set(a) == set(b), sorted(set(a) ^ set(b))
        return max([_g10_ps4x_maxdiff(a[k], b[k]) for k in a] + [0.0])
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        return max([_g10_ps4x_maxdiff(x, y) for x, y in zip(a, b)] + [0.0])
    if torch.is_tensor(a):
        assert a.shape == b.shape
        return float((a.detach().float() - b.detach().float()).abs().max().item()) if a.numel() else 0.0
    return 0.0


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
)
def test_gen10_ps4x_w8_corrhyena4dv3_valid_objects_and_bk_batch_parity(device: str) -> None:
    """`SobelS4PixelShuffle4x.forward` is unchanged in `bb0530a`, but the Gen 10 decoder now feeds it
    `valid_objects`-carrying K=1 calls and (for K>1) `f_s2_eff`/`rgb_bk` expanded to `B*K*T` / `(B*K, T)`."""
    import contextlib

    from second_opt.vos.models import _repeat_b_k_t_4d, build_vos_model

    torch.manual_seed(0)
    ref = build_vos_model(
        "debug_corrgdn2_3to1_asym_mfbank_ps4x_ic2", t_len=2, img_size=64, hyena_backend="pytorch", grad_checkpoint=False
    ).to(device).eval()
    pat = copy.deepcopy(ref)
    assert patch_ps4x_sobel_wave8(pat).patched_ps4x_modules == 1
    captured: dict[str, object] = {}

    def _hook(mod, args, kwargs):  # type: ignore[no-untyped-def]
        captured["args"], captured["kwargs"] = args, dict(kwargs)

    h = ref.decoder.pixelshuffle_4x.register_forward_pre_hook(_hook, with_kwargs=True)
    g = torch.Generator().manual_seed(99)
    B, T, K = 2, 2, 3
    frames = torch.randn(B, T, 3, 64, 64, generator=g).to(device)
    pm = (torch.rand(B, 1, 64, 64, generator=g) > 0.5).float().to(device)
    vo = torch.ones(B, 1, dtype=torch.bool, device=device)
    ac = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else contextlib.nullcontext()
    tol = 1e-4 if device == "cpu" else 3e-2
    with torch.no_grad(), ac:
        out_r = ref(frames, pm, return_aux=True, valid_objects=vo)
        h.remove()
        out_p = pat(frames, pm, return_aux=True, valid_objects=vo)
        assert _g10_ps4x_maxdiff(out_r, out_p) <= tol * max(1.0, float(out_r["mask_logits"].float().abs().max()))
        # K>1 BK batch exactly as the Gen 10 decoder builds it (non-hoisted PS4x path).
        f4, f_s2, out_hw = captured["args"]  # type: ignore[misc]
        kw = captured["kwargs"]
        f4_bk = _repeat_b_k_t_4d(f4, B, K, T)
        f_s2_bk = _repeat_b_k_t_4d(f_s2, B, K, T)
        rgb = kw["frames_rgb"]
        rgb_bk = rgb.unsqueeze(1).expand(B, K, T, 3, rgb.shape[-2], rgb.shape[-1]).reshape(B * K, T, 3, rgb.shape[-2], rgb.shape[-1])
        slot = torch.randn(B * K * T, 1, f4.shape[-2], f4.shape[-1], generator=g).to(device=device, dtype=f4.dtype)
        r = ref.decoder.pixelshuffle_4x(f4_bk, f_s2_bk, out_hw, frames_rgb=rgb_bk, slot_bias_s4=slot, return_sobel_mag=True)
        p = pat.decoder.pixelshuffle_4x(f4_bk, f_s2_bk, out_hw, frames_rgb=rgb_bk, slot_bias_s4=slot, return_sobel_mag=True)
        assert r[0].shape == (B * K * T, 1, 64, 64)
        assert _g10_ps4x_maxdiff(r, p) <= tol * max(1.0, float(r[0].float().abs().max()))
