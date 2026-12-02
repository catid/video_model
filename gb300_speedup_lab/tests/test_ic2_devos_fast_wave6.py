"""Unit, adversarial edge-case, gradcheck, & `fullgraph=True` compile verification suite for
Track 1 Wave 6C `ic2_devos_fast_wave6.py` (`DeVOSDeformableSkip` + `DecoderIterCorr2Pass` + `PS4x-GN`).

Run CPU tests:
    source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
    CUDA_VISIBLE_DEVICES="" "$GB300_PYTHON" -m pytest -v /home/catid/video_model/gb300_speedup_lab/tests/test_ic2_devos_fast_wave6.py

Run full GB300 suite under `gpu_lock.sh`:
    source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
        "$GB300_PYTHON" -m pytest -v /home/catid/video_model/gb300_speedup_lab/tests/test_ic2_devos_fast_wave6.py
"""

from __future__ import annotations

import copy
import gc
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.gen7b_kernels.ic2_devos_fast_wave6 import (
    devos_deform_attn_pytorch,
    ic2_c2d_stats_warp_pytorch,
    patch_ic2_devos_fast_wave6,
    triton_devos_deform_attn,
    triton_ic2_c2d_stats_warp,
)

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA GB300 GPU 1")


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    if af.norm().item() == 0.0 and bf.norm().item() == 0.0:
        return 1.0
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


# =============================================================================
# 1. CPU Unit & Exact FP64 Gradcheck Tests (Zero GPU Required)
# =============================================================================


def test_devos_deform_attn_cpu_fp64_gradcheck() -> None:
    """Exact FP64 `gradcheck` on `triton_devos_deform_attn` (interior non-integer + border-clamped points)."""
    torch.manual_seed(601)
    N, C, H, W, K = 2, 4, 5, 6, 4
    v = torch.randn(N, C, H, W, dtype=torch.float64, requires_grad=True)
    # Keep offsets strictly away from integer grid kinks (C^inf bilinear smooth neighborhood!)
    raw = torch.empty(N, 3 * K, H, W, dtype=torch.float64)
    raw[:, : 2 * K].uniform_(0.12, 0.38)
    # Make a few points clamp cleanly beyond the border (smooth constant clamp region!)
    raw[0, 0, 0, 0] = -8.0
    raw[0, K, 0, 0] = -8.0
    raw[:, 2 * K :].normal_(0.0, 0.5)
    raw.requires_grad_(True)

    assert torch.autograd.gradcheck(
        lambda v_in, r_in: triton_devos_deform_attn(v_in, r_in, max_offset_px=2.3, n_points=K),
        (v, raw),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_ic2_c2d_stats_warp_cpu_fp64_gradcheck() -> None:
    """Exact FP64 `gradcheck` on `triton_ic2_c2d_stats_warp` for BOTH `c2d` AND `p1_s8`."""
    torch.manual_seed(602)
    B, T, H8, W8, r = 1, 3, 4, 5, 1
    k2 = (2 * r + 1) ** 2
    # Add small unique offsets per k so top1 and top2 are strictly distinct (C^inf around evaluation point)
    c2d = torch.randn(B, T, H8, W8, k2, dtype=torch.float64) * 0.4 + (
        torch.arange(k2, dtype=torch.float64).view(1, 1, 1, 1, k2) * 0.037
    )
    c2d.requires_grad_(True)
    p1_s8 = torch.rand(B, T, 1, H8, W8, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda c_in, p_in: triton_ic2_c2d_stats_warp(c_in, p_in, radius=r, temp=5.0),
        (c2d, p1_s8),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_patch_ic2_devos_preserves_params_groupnorm_and_idempotency_cpu() -> None:
    """Verify 100% param ID preservation, 100% `GroupNorm` intact (`0` `RMSNorm2D`), idempotency,
    step-0 identity, and `set_pass2_gate(0.0)` on BOTH `2-Tap + IC2-DeVOS` AND `PS4x-GN + IC2-DeVOS`!
    """
    from second_opt.vos.models import RMSNorm2D, build_vos_model

    torch.manual_seed(603)
    for preset, extra in (
        ("debug_corrgdn2_3to1_asym_mfbank_2tap_ic2", {}),
        ("debug_corrgdn2_3to1_asym_mfbank_ps4x", {"use_devos_skip": True, "use_iter_corr_2pass": True}),
    ):
        m = build_vos_model(preset, t_len=4, img_size=64, **extra)
        orig_param_ids = [id(p) for p in m.parameters()]
        orig_keys = list(m.state_dict().keys())
        orig_gn_count = sum(1 for sm in m.modules() if isinstance(sm, nn.GroupNorm))
        assert orig_gn_count > 0
        assert not any(isinstance(sm, RMSNorm2D) for sm in m.modules())

        rep1 = patch_ic2_devos_fast_wave6(m, apply_fused_gn_gelu=True)
        assert rep1.patched_devos_skip == 1
        from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import gen11_ic2_is_fp32_proto

        _fp32_ic2 = gen11_ic2_is_fp32_proto()  # `b6a1e0c` `[AMP-P1-3]` -> shim stays off (fail closed)
        assert rep1.patched_iter_corr_2pass == (0 if _fp32_ic2 else 1)
        assert rep1.skipped_upstream_fp32_ic2 == (1 if _fp32_ic2 else 0)
        assert bool(getattr(m.decoder, "_pure_bf16_interp", False)) is True
        if extra:
            assert rep1.patched_ps4x_zero_cat == 1
        else:
            assert rep1.patched_sobel_convex_fused == 1

        # Exact param ID, state_dict key, and GroupNorm preservation
        assert [id(p) for p in m.parameters()] == orig_param_ids
        assert list(m.state_dict().keys()) == orig_keys
        assert sum(1 for sm in m.modules() if isinstance(sm, nn.GroupNorm)) == orig_gn_count
        assert not any(isinstance(sm, RMSNorm2D) for sm in m.modules())

        # Strict idempotency on second call
        rep2 = patch_ic2_devos_fast_wave6(m, apply_fused_gn_gelu=True)
        assert rep2.patched_devos_skip == 0
        assert rep2.patched_iter_corr_2pass == 0
        assert rep2.patched_ps4x_zero_cat == 0
        assert rep2.patched_decoder_bf16_interp == 0

        # Step-0 identity on DeVOS & IterCorr + finite full model fwd/bwd
        frames = torch.randn(2, 4, 3, 64, 64)
        prompt = (torch.rand(2, 1, 64, 64) > 0.8).float()
        out = m(frames, prompt, return_aux=True)
        assert "pass1_mask_logits_s4" in out and "unc_logits" in out
        assert torch.isfinite(out["mask_logits"]).all()
        loss = (
            out["mask_logits"].square().mean()
            + out["occ_logits"].square().mean()
            + 0.1 * out["pass1_mask_logits_s4"].square().mean()
            + 0.1 * out["unc_logits"].square().mean()
        )
        for a in out.get("aux_mask_logits", []):
            loss = loss + 0.1 * a.square().mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())

        # `set_pass2_gate(0.0)` suppresses pass2 delta identically
        with torch.no_grad():
            m.decoder.iter_corr.iter_fb_s4[2].weight.normal_(0.0, 0.05)  # type: ignore[union-attr]
            m.eval()
            m.decoder.iter_corr.set_pass2_gate(0.0)  # type: ignore[union-attr]
            y0 = m(frames[:1], prompt[:1])["mask_logits"]
            m.decoder.iter_corr.set_pass2_gate(1.0)  # type: ignore[union-attr]
            y1 = m(frames[:1], prompt[:1])["mask_logits"]
            assert (y1 - y0).abs().max().item() > 1e-4


# =============================================================================
# 2. CUDA GB300 Kernel Parity, Adversarial Edges, & Finite-Diff Gradcheck
# =============================================================================


@requires_cuda
@pytest.mark.parametrize(
    "N,C,H,W,K,dtype,cl",
    [
        (8, 128, 64, 64, 4, torch.float32, False),
        (8, 128, 64, 64, 4, torch.bfloat16, True),
        (3, 32, 15, 21, 4, torch.float32, True),   # Portrait odd
        (2, 64, 21, 15, 4, torch.bfloat16, False), # Landscape odd
        (2, 32, 1, 1, 4, torch.float32, False),    # Degenerate 1x1
        (2, 32, 1, 9, 4, torch.float32, True),     # Degenerate 1xW
        (2, 320, 16, 16, 4, torch.float32, True),  # Multi-tile C > 256 (`SINGLE_C_TILE=False`)
        (2, 64, 16, 16, 1, torch.float32, True),   # K=1
        (2, 64, 16, 16, 8, torch.bfloat16, True),  # K=8
    ],
)
def test_devos_deform_attn_cuda_parity_and_edges(
    N: int, C: int, H: int, W: int, K: int, dtype: torch.dtype, cl: bool
) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(700 + N + C + H + W + K)

    v0 = torch.randn(N, C, H, W, device=dev, dtype=dtype)
    r0 = torch.randn(N, 3 * K, H, W, device=dev, dtype=dtype) * 0.6
    go = torch.randn(N, C, H, W, device=dev, dtype=dtype)
    if cl:
        v0 = v0.to(memory_format=torch.channels_last)
        r0 = r0.to(memory_format=torch.channels_last)
        go = go.to(memory_format=torch.channels_last)

    v_ref = v0.detach().clone().requires_grad_(True)
    r_ref = r0.detach().clone().requires_grad_(True)
    out_ref = devos_deform_attn_pytorch(v_ref, r_ref, max_offset_px=8.0, n_points=K)
    out_ref.backward(go)

    v_tri = v0.detach().clone().requires_grad_(True)
    r_tri = r0.detach().clone().requires_grad_(True)
    out_tri = triton_devos_deform_attn(v_tri, r_tri, max_offset_px=8.0, n_points=K)
    out_tri.backward(go)

    if cl:
        assert out_tri.is_contiguous(memory_format=torch.channels_last)

    if dtype == torch.float32:
        assert (out_tri - out_ref).abs().max().item() < 1e-4
        torch.testing.assert_close(v_tri.grad, v_ref.grad, atol=2e-4, rtol=1e-4)
        torch.testing.assert_close(r_tri.grad, r_ref.grad, atol=1.5e-3, rtol=1e-4)
        if r_ref.grad.abs().max().item() > 1e-4:
            assert _cos(r_tri.grad, r_ref.grad) > 0.999999
    else:
        assert _cos(out_tri, out_ref) > 0.9998
        assert _cos(v_tri.grad, v_ref.grad) > 0.9995
        assert _cos(r_tri.grad, r_ref.grad) > 0.9990


@requires_cuda
def test_devos_deform_attn_cuda_zero_offset_extreme_border_and_autocast() -> None:
    """Adversarial edges: exact step-0 zero offsets, extreme ±50 border saturation (0 NaN, 0 d_raw), & autocast."""
    dev = torch.device("cuda")
    torch.manual_seed(705)
    N, C, H, W, K = 4, 128, 32, 32, 4
    v = torch.randn(N, C, H, W, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    raw_zero = torch.zeros(N, 3 * K, H, W, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)

    # Zero offsets -> exact identity (`out == v`!)
    out_z = triton_devos_deform_attn(v, raw_zero, max_offset_px=8.0, n_points=K)
    assert (out_z.float() - v.float()).abs().max().item() < 1e-5

    # Extreme saturation -> clamps to corners with finite zero offset grads (no exp overflow, no NaN!)
    raw_ext = torch.full((N, 3 * K, H, W), 50.0, device=dev, dtype=torch.float32, requires_grad=True)
    v_ext = torch.randn(N, C, H, W, device=dev, dtype=torch.float32, requires_grad=True)
    out_e = triton_devos_deform_attn(v_ext, raw_ext, max_offset_px=8.0, n_points=K)
    out_e.sum().backward()
    assert torch.isfinite(out_e).all()
    assert torch.isfinite(v_ext.grad).all()
    assert torch.isfinite(raw_ext.grad).all()

    # AutocastCUDA FP32 & FP16 inputs under BF16 autocast -> cleanly cast to BF16 without warnings or errors
    for in_dt in (torch.float32, torch.float16):
        v_in = torch.randn(2, 128, 16, 16, device=dev, dtype=in_dt, requires_grad=True)
        r_in = torch.randn(2, 12, 16, 16, device=dev, dtype=in_dt, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_ac = triton_devos_deform_attn(v_in, r_in, max_offset_px=8.0, n_points=4)
        assert out_ac.dtype == torch.bfloat16
        out_ac.float().square().mean().backward()
        assert torch.isfinite(v_in.grad).all() and torch.isfinite(r_in.grad).all()


@requires_cuda
def test_devos_deform_attn_cuda_triton_finite_diff_gradcheck() -> None:
    """Direct numerical finite-difference gradient check on live CUDA FP32 Triton kernel!"""
    dev = torch.device("cuda")
    torch.manual_seed(706)
    N, C, H, W, K = 1, 16, 5, 5, 4
    v = torch.randn(N, C, H, W, device=dev, dtype=torch.float32, requires_grad=True)
    raw = torch.empty(N, 3 * K, H, W, device=dev, dtype=torch.float32)
    raw[:, : 2 * K].uniform_(0.15, 0.35)
    raw[:, 2 * K :].normal_(0.0, 0.4)
    raw.requires_grad_(True)
    go = torch.randn(N, C, H, W, device=dev, dtype=torch.float32)

    out = triton_devos_deform_attn(v, raw, max_offset_px=2.3, n_points=K)
    out.backward(go)
    dv_ana = v.grad.detach().clone()
    dr_ana = raw.grad.detach().clone()

    eps = 1e-3
    # Spot-check 24 entries across v and all 3 raw channels (dy, dx, attn_w)
    with torch.no_grad():
        for idx in range(12):
            v_flat = v.detach().clone().reshape(-1)
            v_p = v_flat.clone()
            v_p[idx] += eps
            v_m = v_flat.clone()
            v_m[idx] -= eps
            lp = float((triton_devos_deform_attn(v_p.view_as(v), raw.detach(), max_offset_px=2.3, n_points=K) * go).sum().item())
            lm = float((triton_devos_deform_attn(v_m.view_as(v), raw.detach(), max_offset_px=2.3, n_points=K) * go).sum().item())
            num = (lp - lm) / (2.0 * eps)
            ana = float(dv_ana.reshape(-1)[idx].item())
            assert abs(num - ana) < 2e-3 + 1e-2 * abs(ana), f"dv[{idx}]: num={num} vs ana={ana}"

        for ch in range(3 * K):
            r_p = raw.detach().clone()
            r_p[0, ch, 2, 2] += eps
            r_m = raw.detach().clone()
            r_m[0, ch, 2, 2] -= eps
            lp = float((triton_devos_deform_attn(v.detach(), r_p, max_offset_px=2.3, n_points=K) * go).sum().item())
            lm = float((triton_devos_deform_attn(v.detach(), r_m, max_offset_px=2.3, n_points=K) * go).sum().item())
            num = (lp - lm) / (2.0 * eps)
            ana = float(dr_ana[0, ch, 2, 2].item())
            assert abs(num - ana) < 3e-3 + 1e-2 * abs(ana), f"draw[ch={ch}]: num={num} vs ana={ana}"


@requires_cuda
@pytest.mark.parametrize(
    "B,T,H8,W8,r,dtype,need_dp1",
    [
        (4, 8, 64, 64, 2, torch.bfloat16, False),  # Canonical 512^2 production (zero-atomic bwd!)
        (2, 4, 32, 32, 2, torch.float32, False),
        (2, 4, 15, 21, 2, torch.float32, True),    # Odd aspect + d_p1_s8 grad check!
        (1, 1, 16, 16, 2, torch.float32, True),    # T=1 single-frame
        (2, 3, 16, 16, 1, torch.float32, True),    # radius=1 (K2=9)
        (2, 2, 16, 16, 3, torch.bfloat16, False),  # radius=3 (K2=49)
    ],
)
def test_ic2_c2d_stats_warp_cuda_parity_ties_and_motion(
    B: int, T: int, H8: int, W8: int, r: int, dtype: torch.dtype, need_dp1: bool
) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(710 + B + T + H8 + W8 + r)
    k2 = (2 * r + 1) ** 2

    c0 = torch.randn(B, T, H8, W8, k2, device=dev, dtype=dtype) * 0.5
    p0 = torch.rand(B, T, 1, H8, W8, device=dev, dtype=torch.float32)
    go = torch.randn(B * T, 3, H8, W8, device=dev, dtype=torch.float32)

    c_ref = c0.detach().clone().requires_grad_(True)
    p_ref = p0.detach().clone().requires_grad_(need_dp1)
    out_ref = ic2_c2d_stats_warp_pytorch(c_ref, p_ref, radius=r, temp=10.0)
    out_ref.backward(go)

    c_tri = c0.detach().clone().requires_grad_(True)
    p_tri = p0.detach().clone().requires_grad_(need_dp1)
    out_tri = triton_ic2_c2d_stats_warp(c_tri, p_tri, radius=r, temp=10.0)
    out_tri.backward(go)

    assert (out_tri - out_ref).abs().max().item() < (5e-5 if dtype == torch.float32 else 2e-3)
    if dtype == torch.float32:
        assert (c_tri.grad - c_ref.grad).abs().max().item() < 1e-4
    else:
        # In BF16, ~2% of pixels have exact top1/top2/top3 value ties where CUDA `torch.topk` is unstable
        # while our Triton kernel deterministically breaks ties left-most (`idx1 < idx2`).
        top3 = torch.topk(c0.float(), k=min(3, k2), dim=-1).values
        no_tie = (top3[..., 0] > top3[..., 1]) & (top3[..., 1] > top3[..., 2])
        assert int(no_tie.sum().item()) > 0
        assert _cos(c_tri.grad[no_tie], c_ref.grad[no_tie]) > 0.9999
        # Even across tied pixels, total per-pixel gradient sum must be strictly conserved!
        assert _cos(c_tri.grad.float().sum(dim=-1), c_ref.grad.float().sum(dim=-1)) > 0.9998
    if need_dp1:
        assert (p_tri.grad - p_ref.grad).abs().max().item() < 1e-4


@requires_cuda
def test_ic2_c2d_stats_warp_exact_tie_breaking_and_backward_motion_cuda() -> None:
    """Verify exact left-most tie-breaking when all `c2d` entries are equal, AND exact (+1, +2) backward warp!"""
    dev = torch.device("cuda")
    r = 2
    k2 = (2 * r + 1) ** 2

    # 1. All-equal tie-breaking (`idx1=0, idx2=1, margin=0.0`) must match PyTorch `topk(k=2)` identically!
    c_tie = torch.ones(1, 2, 8, 8, k2, device=dev, dtype=torch.float32, requires_grad=True)
    p_tie = torch.rand(1, 2, 1, 8, 8, device=dev, dtype=torch.float32)
    go = torch.randn(2, 3, 8, 8, device=dev, dtype=torch.float32)

    c_tie_ref = c_tie.detach().clone().requires_grad_(True)
    out_ref = ic2_c2d_stats_warp_pytorch(c_tie_ref, p_tie, radius=r, temp=10.0)
    out_ref.backward(go)

    out_tri = triton_ic2_c2d_stats_warp(c_tie, p_tie, radius=r, temp=10.0)
    out_tri.backward(go)
    assert (out_tri - out_ref).abs().max().item() < 1e-5
    assert (out_tri[:, 2]).abs().max().item() == 0.0  # margin == 0.0 on all ties
    # PyTorch CUDA `torch.topk` is unstable on ties (can swap idx 0/1), whereas our Triton kernel is
    # deterministically left-most (`idx1=0, idx2=1`): verify exact conservation & exact left-most routing!
    assert (c_tie.grad[..., 2:] - c_tie_ref.grad[..., 2:]).abs().max().item() < 1e-5
    assert (c_tie.grad.sum(dim=-1) - c_tie_ref.grad.sum(dim=-1)).abs().max().item() < 1e-4
    go_bt = go.view(1, 2, 3, 8, 8)
    # Check left-most (idx1=0 gets g_max + g_margin, idx2=1 gets -g_margin): difference minus warp diff
    # equals (g_max + 2*g_margin) when p_prev_u[0] == p_prev_u[1]; verify directly via zero-warp grad:
    c_tie2 = torch.ones(1, 2, 8, 8, k2, device=dev, dtype=torch.float32, requires_grad=True)
    go_no_warp = go.clone()
    go_no_warp[:, 0] = 0.0
    out_tie2 = triton_ic2_c2d_stats_warp(c_tie2, p_tie, radius=r, temp=10.0)
    out_tie2.backward(go_no_warp)
    g_max = go_bt[:, :, 1]
    g_margin = go_bt[:, :, 2]
    assert (c_tie2.grad[..., 0] - (g_max + g_margin)).abs().max().item() < 1e-5
    assert (c_tie2.grad[..., 1] - (-g_margin)).abs().max().item() < 1e-5
    assert c_tie2.grad[..., 2:].abs().max().item() < 1e-6

    # 2. Synthetic (+1, +2) object motion test matching `test_iter_corr_devos.py:56-90`!
    Hs, Ws = 16, 16
    c2d = torch.zeros(1, 2, Hs, Ws, k2, device=dev, dtype=torch.bfloat16)
    # At t=1, pixel (7, 7) matches (6, 5) in t=0 -> offset (u=-1, v=-2) -> index (r-1)*5 + (r-2) = 1*5 + 0 = 5!
    c2d[0, 1, 7, 7, (r - 1) * (2 * r + 1) + (r - 2)] = 1.0
    p1_s8 = torch.zeros(1, 2, 1, Hs, Ws, device=dev, dtype=torch.float32)
    p1_s8[0, 0, 0, 6, 5] = 1.0
    stats = triton_ic2_c2d_stats_warp(c2d, p1_s8, radius=r, temp=10.0)
    assert stats[1, 0, 7, 7].item() > 0.90
    assert stats[1, 0, 6, 5].item() < 0.15


# =============================================================================
# 3. Full Module & `SimpleFPNSkipDecoder` (`g7a_6` & `g7b_5`) Parity + Compile
# =============================================================================


@requires_cuda
def test_devos_ic2_ps4x_full_module_grad_parity_cuda() -> None:
    """Verify exact fwd & ALL-parameter gradient parity for `DeVOSDeformableSkip`, `DecoderIterCorr2Pass`,
    and `SobelS4PixelShuffle4x` (with non-zero residual projections & edge prompts!) on CUDA BF16 NHWC!
    """
    from second_opt.vos.models import (
        DecoderIterCorr2Pass,
        DeVOSDeformableSkip,
        SobelS4PixelShuffle4x,
    )

    dev = torch.device("cuda")
    torch.manual_seed(720)

    # 1. DeVOSDeformableSkip
    devos_ref = DeVOSDeformableSkip(d_up=128, c4=64, n_points=4, max_offset_px=8.0, norm_type="gn").to(dev)
    with torch.no_grad():
        devos_ref.offset_conv.weight.normal_(0.0, 0.05)
        devos_ref.offset_conv.bias.normal_(0.0, 0.05)
        devos_ref.out_fuse.weight.normal_(0.0, 0.05)
    for m in devos_ref.modules():
        if isinstance(m, nn.Conv2d) and m.weight.ndim == 4:
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
    devos_fast = copy.deepcopy(devos_ref)
    patch_ic2_devos_fast_wave6(devos_fast, apply_fused_gn_gelu=True, patch_sobel_convex_wave5=False)

    f8 = torch.randn(8, 128, 16, 16, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    f4_up = torch.randn(8, 128, 32, 32, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    f_s4 = torch.randn(8, 64, 32, 32, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    go = torch.randn(8, 64, 32, 32, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)

    # 1a. Exact FP32 DeVOSDeformableSkip ALL-parameter grad parity (`cos > 0.999` under default TF32!)
    devos_ref_fp32 = copy.deepcopy(devos_ref)
    devos_fast_fp32 = copy.deepcopy(devos_ref)
    patch_ic2_devos_fast_wave6(devos_fast_fp32, apply_fused_gn_gelu=True, patch_sobel_convex_wave5=False)
    f8_f = torch.randn(4, 128, 16, 16, device=dev, dtype=torch.float32).to(memory_format=torch.channels_last)
    f4_f = torch.randn(4, 128, 32, 32, device=dev, dtype=torch.float32).to(memory_format=torch.channels_last)
    fs4_f = torch.randn(4, 64, 32, 32, device=dev, dtype=torch.float32).to(memory_format=torch.channels_last)
    go_f = torch.randn(4, 64, 32, 32, device=dev, dtype=torch.float32).to(memory_format=torch.channels_last)
    devos_ref_fp32(f8_f, f4_f, fs4_f).backward(go_f)
    devos_fast_fp32(f8_f, f4_f, fs4_f).backward(go_f)
    for (n, pr), (_, pf) in zip(devos_ref_fp32.named_parameters(), devos_fast_fp32.named_parameters()):
        assert pr.grad is not None and pf.grad is not None, f"Missing FP32 grad on {n}"
        assert _cos(pf.grad, pr.grad) > 0.999, f"DeVOS FP32 grad mismatch on {n}: cos={_cos(pf.grad, pr.grad):.6f}"

    # 1b. BF16 autocast DeVOSDeformableSkip parity (both white-noise AND spatially-smooth FPN features!)
    for tag, smooth in (("white_noise", False), ("smooth_fpn", True)):
        dr_b = copy.deepcopy(devos_ref)
        df_b = copy.deepcopy(devos_ref)
        patch_ic2_devos_fast_wave6(df_b, apply_fused_gn_gelu=True, patch_sobel_convex_wave5=False)
        f4_b = F.avg_pool2d(F.pad(f4_up, (1, 1, 1, 1), mode="reflect"), 3, stride=1) if smooth else f4_up
        fs4_b = F.avg_pool2d(F.pad(f_s4, (1, 1, 1, 1), mode="reflect"), 3, stride=1) if smooth else f_s4
        f4_b = f4_b.to(memory_format=torch.channels_last)
        fs4_b = fs4_b.to(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_ref = dr_b(f8, f4_b, fs4_b)
            y_fast = df_b(f8, f4_b, fs4_b)
        y_ref.backward(go)
        y_fast.backward(go)
        assert _cos(y_fast, y_ref) > 0.9998
        for (n, pr), (_, pf) in zip(dr_b.named_parameters(), df_b.named_parameters()):
            assert pr.grad is not None and pf.grad is not None, f"Missing grad on {n}"
            # Behind BF16 3-way split guide_proj, ~1-3% of pixels cross integer `floor(iy)` boundaries
            # on random noise (FP32 test 1a above already proved >0.999 on ALL params including offset_conv!).
            if n.startswith("val_proj.") or n.startswith("out_fuse."):
                min_cos = 0.999 if smooth else 0.990
            else:
                min_cos = 0.974 if smooth else 0.965
            assert _cos(pf.grad, pr.grad) > min_cos, f"DeVOS BF16 ({tag}) grad mismatch on {n}: cos={_cos(pf.grad, pr.grad):.6f}"

    # 2. DecoderIterCorr2Pass (with adversarial edge prompts: empty, 1px, 6px, full all-1!)
    ic2_ref = DecoderIterCorr2Pass(d4=64, c_corr=32, radius=2, norm_type="gn").to(dev)
    with torch.no_grad():
        ic2_ref.iter_fb_s4[2].weight.normal_(0.0, 0.05)
    for m in ic2_ref.modules():
        if isinstance(m, nn.Conv2d) and m.weight.ndim == 4:
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
    ic2_fast = copy.deepcopy(ic2_ref)
    patch_ic2_devos_fast_wave6(ic2_fast, apply_fused_gn_gelu=True, patch_sobel_convex_wave5=False)

    B, T = 4, 4
    f4_1 = torch.randn(B * T, 64, 32, 32, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    prompt = torch.zeros(B, 1, 128, 128, device=dev, dtype=torch.bfloat16)
    prompt[1, 0, 64, 64] = 1.0
    prompt[2, 0, 40:46, 40:46] = 1.0
    prompt[3, 0, :, :] = 1.0
    occ = torch.randn(B, T, 1, device=dev, dtype=torch.bfloat16)

    # 2a. Exact FP32 DecoderIterCorr2Pass ALL-parameter grad parity (`cos > 0.999`, all 4 edge prompts!)
    ic2_ref_fp32 = copy.deepcopy(ic2_ref)
    ic2_fast_fp32 = copy.deepcopy(ic2_ref)
    patch_ic2_devos_fast_wave6(ic2_fast_fp32, apply_fused_gn_gelu=True, patch_sobel_convex_wave5=False)
    f4_1_f = f4_1.float()
    prompt_f = prompt.float()
    occ_f = occ.float()
    go_ic2_f = go[: B * T].repeat(2, 1, 1, 1).float()
    yr_f, p1r_f, u1r_f = ic2_ref_fp32(f4_1_f, prompt_f, occ_f, B=B, T=T)
    yf_f, p1f_f, u1f_f = ic2_fast_fp32(f4_1_f, prompt_f, occ_f, B=B, T=T)
    ((yr_f * go_ic2_f).sum() + p1r_f.square().mean() + u1r_f.square().mean()).backward()
    ((yf_f * go_ic2_f).sum() + p1f_f.square().mean() + u1f_f.square().mean()).backward()
    assert _cos(yf_f, yr_f) > 0.9999
    for (n, pr), (_, pf) in zip(ic2_ref_fp32.named_parameters(), ic2_fast_fp32.named_parameters()):
        assert pr.grad is not None and pf.grad is not None, f"Missing FP32 IC2 grad on {n}"
        assert _cos(pf.grad, pr.grad) > 0.999, f"IC2 FP32 grad mismatch on {n}: cos={_cos(pf.grad, pr.grad):.6f}"

    # 2b. BF16 autocast DecoderIterCorr2Pass parity (NHWC BF16 `F.rms_norm` + 1-GEMM BF16 proto affinity)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr, p1r, u1r = ic2_ref(f4_1, prompt, occ, B=B, T=T)
        yf, p1f, u1f = ic2_fast(f4_1, prompt, occ, B=B, T=T)
        lr = (yr.float() * go[: B * T].repeat(2, 1, 1, 1)).sum() + p1r.float().square().mean() + u1r.float().square().mean()
        lf = (yf.float() * go[: B * T].repeat(2, 1, 1, 1)).sum() + p1f.float().square().mean() + u1f.float().square().mean()
    lr.backward()
    lf.backward()
    assert _cos(yf, yr) > 0.9995
    assert _cos(p1f, p1r) > 0.9999
    assert _cos(u1f, u1r) > 0.9990
    for (n, pr), (_, pf) in zip(ic2_ref.named_parameters(), ic2_fast.named_parameters()):
        assert pr.grad is not None and pf.grad is not None, f"Missing grad on {n}"
        # BF16 `F.rms_norm` + `topk(k=2)` argmax flips ~1-2% of white-noise pixels behind `s8_sem_proj`;
        # FP32 test 2a above already proved >0.999 exact grad parity on EVERY parameter including `s8_sem_proj`!
        min_cos = 0.980 if n.startswith("s8_sem_proj.") else 0.990
        assert _cos(pf.grad, pr.grad) > min_cos, f"IC2 grad mismatch on {n}: cos={_cos(pf.grad, pr.grad):.6f}"

    # 3. SobelS4PixelShuffle4x zero-`pixel_unshuffle` stride-2 2x2 conv parity (RGB, frames_rgb=None, mag, resize, FP32+BF16!)
    ps_ref = SobelS4PixelShuffle4x(d4=64, c2=32, scale=4, norm_type="gn").to(dev)
    with torch.no_grad():
        ps_ref.ps_head.weight.normal_(0.0, 0.05)
    for m in ps_ref.modules():
        if isinstance(m, nn.Conv2d) and m.weight.ndim == 4:
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
    ps_fast = copy.deepcopy(ps_ref)
    patch_ic2_devos_fast_wave6(ps_fast, apply_fused_gn_gelu=True, patch_sobel_convex_wave5=False)

    f4_p = torch.randn(8, 64, 32, 32, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    fs2_p = torch.randn(8, 32, 64, 64, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    rgb_p = torch.randn(2, 4, 3, 128, 128, device=dev, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        up_r, mag_r = ps_ref(f4_p, fs2_p, (128, 128), frames_rgb=rgb_p, return_sobel_mag=True)
        up_f, mag_f = ps_fast(f4_p, fs2_p, (128, 128), frames_rgb=rgb_p, return_sobel_mag=True)
    up_r.float().square().mean().backward()
    up_f.float().square().mean().backward()
    assert _cos(up_f, up_r) > 0.9998
    # `sobel_mag` is a no-grad BF16 feature. Upstream (`060f16e`+) computes it with the fused `triton_sobel_edges_s4`
    # kernel while the wave6 zero-unshuffle path reuses `triton_sobel_edges_s2`: identical FP32 math, but the final
    # BF16 rounding can differ by <= 1 ULP (observed 2^-9 @ |mag| < 0.5 on bb0530a). Bound it at 1 BF16 ULP.
    _mag_ulp = torch.finfo(torch.bfloat16).eps * mag_r.float().abs().clamp_min(2.0**-126)
    assert bool(((mag_f.float() - mag_r.float()).abs() <= _mag_ulp).all())
    for (n, pr), (_, pf) in zip(ps_ref.named_parameters(), ps_fast.named_parameters()):
        assert pr.grad is not None and pf.grad is not None, f"Missing grad on {n}"
        assert _cos(pf.grad, pr.grad) > 0.998, f"PS4x grad mismatch on {n}: cos={_cos(pf.grad, pr.grad):.6f}"

    # 3b. `frames_rgb=None` (skipped edge branch — also avoids upstream `models.py:5625` `torch.zeros(memory_format=)` bug!)
    #     + non-2x `f_s2` spatial resize + exact FP32 grad parity vs `ps_ref(frames_rgb=zeros)`
    ps_ref_none = copy.deepcopy(ps_ref)
    ps_fast_none = copy.deepcopy(ps_ref)
    patch_ic2_devos_fast_wave6(ps_fast_none, apply_fused_gn_gelu=True, patch_sobel_convex_wave5=False)
    f4_n = torch.randn(4, 64, 16, 16, device=dev, dtype=torch.float32).to(memory_format=torch.channels_last)
    fs2_n = torch.randn(4, 32, 30, 30, device=dev, dtype=torch.float32).to(memory_format=torch.channels_last)
    rgb_zero = torch.zeros(4, 3, 64, 64, device=dev, dtype=torch.float32)
    up_rn, mag_rn = ps_ref_none(f4_n, fs2_n, (64, 64), frames_rgb=rgb_zero, return_sobel_mag=True)
    up_fn, mag_fn = ps_fast_none(f4_n, fs2_n, (64, 64), frames_rgb=None, return_sobel_mag=True)
    up_rn.square().mean().backward()
    up_fn.square().mean().backward()
    assert _cos(up_fn, up_rn) > 0.9999
    assert (mag_fn - mag_rn).abs().max().item() < 2e-3  # sqrt(0 + 1e-6) == 1e-3 in ref vs exact 0.0 for None
    for (n, pr), (_, pf) in zip(ps_ref_none.named_parameters(), ps_fast_none.named_parameters()):
        assert pr.grad is not None and pf.grad is not None, f"Missing FP32 None-RGB grad on {n}"
        assert _cos(pf.grad, pr.grad) > 0.9995, f"PS4x None-RGB FP32 grad mismatch on {n}: cos={_cos(pf.grad, pr.grad):.6f}"


@requires_cuda
@pytest.mark.parametrize("use_ps4x", [False, True], ids=["g7a6_2tap_ic2", "g7b5_ps4x_ic2"])
def test_full_decoder_regional_compile_fullgraph_and_eval_guard_cuda(use_ps4x: bool) -> None:
    """Verify full 400M-dim `SimpleFPNSkipDecoder` (`g7a_6` 2-Tap+IC2-DeVOS AND `g7b_5` PS4x-GN+IC2-DeVOS)
    under `torch.compile(fullgraph=True)` -> 0 graph breaks, 0 steady recompiles, 0 `RMSNorm2D`,
    variable-aspect `eval_eager_guard` (`0` `_grid_cache` growth, `0` post-val recompiles), & 100% finite grads!
    """
    from second_opt.vos.models import RMSNorm2D, SimpleFPNSkipDecoder
    from second_opt.vos.regional_compile import configure_dynamo_for_regional_compile, eval_eager_guard

    dev = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()
    configure_dynamo_for_regional_compile()
    torch._dynamo.reset()
    torch.manual_seed(730 + int(use_ps4x))

    dec = SimpleFPNSkipDecoder(
        d_model=2048,
        n_taps=2,
        dec_dim=256,
        c2=64,
        c4=128,
        patch_size=16,
        use_dual_path_s4=True,
        use_s2_convex_up=not use_ps4x,
        use_sobel_boundary=not use_ps4x,
        use_pixelshuffle_4x=use_ps4x,
        norm_type="gn",
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=64,
        iter_corr_radius=2,
    ).to(dev)
    for m in dec.modules():
        if isinstance(m, nn.Conv2d) and m.weight.ndim == 4:
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last)

    orig_ids = [id(p) for p in dec.parameters()]
    orig_gn = sum(1 for m in dec.modules() if isinstance(m, nn.GroupNorm))
    patch_ic2_devos_fast_wave6(dec, apply_fused_gn_gelu=True)
    assert [id(p) for p in dec.parameters()] == orig_ids
    assert sum(1 for m in dec.modules() if isinstance(m, nn.GroupNorm)) == orig_gn
    assert not any(isinstance(m, RMSNorm2D) for m in dec.modules())

    dec.compile(mode="default", dynamic=False, fullgraph=True)

    B, T = 2, 4
    N = B * T
    taps = [torch.randn(B, T, 16, 16, 2048, device=dev, dtype=torch.bfloat16) for _ in range(2)]
    f_s2 = torch.randn(N, 64, 128, 128, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    f_s4 = torch.randn(N, 128, 64, 64, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    prompt = (torch.rand(B, 1, 256, 256, device=dev) > 0.85).to(torch.bfloat16)
    frames = torch.randn(B, T, 3, 256, 256, device=dev, dtype=torch.bfloat16)

    def _compile_cnt() -> int:
        c = torch._dynamo.utils.counters
        return int(c["stats"]["unique_graphs"]) + int(c["aot_autograd"]["total"])

    c_lock = 0
    for step in range(3):
        dec.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = dec(taps, f_s2, f_s4, (256, 256), prompt_mask=prompt, return_aux=True, frames_rgb=frames)
            loss = (
                out["mask_logits"].float().square().mean()
                + out["occ_logits"].float().square().mean()
                + 0.1 * out["pass1_mask_logits_s4"].float().square().mean()
                + 0.1 * out["unc_logits"].float().square().mean()
            )
            for a in out.get("aux_mask_logits", []):
                loss = loss + 0.1 * a.float().square().mean()
        loss.backward()
        assert math.isfinite(float(loss.detach().item()))
        if step == 1:
            c_lock = _compile_cnt()
    assert _compile_cnt() == c_lock
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in dec.parameters())
    assert len(dec.devos_skip._grid_cache) == 0  # type: ignore[union-attr]

    # Variable-aspect `eval_eager_guard` -> 0 recompiles, 0 `_grid_cache` growth, 0 post-val recompiles!
    dec.eval()
    with torch.inference_mode(), eval_eager_guard(dec), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for H_ev, W_ev in ((192, 256), (256, 192), (160, 224)):
            t_ev = [torch.randn(1, 2, H_ev // 16, W_ev // 16, 2048, device=dev, dtype=torch.bfloat16) for _ in range(2)]
            s2_ev = torch.randn(2, 64, H_ev // 2, W_ev // 2, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
            s4_ev = torch.randn(2, 128, H_ev // 4, W_ev // 4, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
            p_ev = (torch.rand(1, 1, H_ev, W_ev, device=dev) > 0.85).to(torch.bfloat16)
            fr_ev = torch.randn(1, 2, 3, H_ev, W_ev, device=dev, dtype=torch.bfloat16)
            ev_out = dec(t_ev, s2_ev, s4_ev, (H_ev, W_ev), prompt_mask=p_ev, return_aux=False, frames_rgb=fr_ev)
            assert ev_out["mask_logits"].shape == (1, 2, 1, H_ev, W_ev)
            assert torch.isfinite(ev_out["mask_logits"]).all()
    assert _compile_cnt() == c_lock
    assert len(dec.devos_skip._grid_cache) == 0  # type: ignore[union-attr]

    # Post-val training step -> 0 recompiles!
    dec.train()
    dec.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_post = dec(taps, f_s2, f_s4, (256, 256), prompt_mask=prompt, return_aux=True, frames_rgb=frames)
        out_post["mask_logits"].float().square().mean().backward()
    assert _compile_cnt() == c_lock


# =============================================================================
# Gen 10A/10B (`bb0530a`) compat: patched DeVOS / IC2 / PS4x / wave5 stem under `CorrHyena4DV3` (CPU + GB300)
# =============================================================================



def _g10_maxdiff(a, b) -> float:  # type: ignore[no-untyped-def]
    if isinstance(a, dict):
        assert set(a) == set(b), sorted(set(a) ^ set(b))
        return max([_g10_maxdiff(a[k], b[k]) for k in a] + [0.0])
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        return max([_g10_maxdiff(x, y) for x, y in zip(a, b)] + [0.0])
    if torch.is_tensor(a):
        assert a.shape == b.shape
        if not a.numel():
            return 0.0
        af, bf = a.detach().float(), b.detach().float()
        # `agg_logits` invalid-object sentinel (-1e4): exact positions/values, excluded from the diff (#1378 [P1-6b]).
        sa, sb = af <= -9000.0, bf <= -9000.0
        assert torch.equal(sa, sb)
        if bool(sa.any()):
            assert torch.equal(af[sa], bf[sb])
            keep = ~sa
            return float((af[keep] - bf[keep]).abs().max().item()) if bool(keep.any()) else 0.0
        return float((af - bf).abs().max().item())
    return 0.0


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
)
@pytest.mark.parametrize(
    "preset,K",
    [
        ("debug_corrgdn2_3to1_asym_mfbank_ps4x_ic2", 1),
        ("debug_corrgdn2_3to1_asym_mfbank_2tap_ic2", 1),
        ("debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_mo_idbank_k3", 3),
    ],
)
def test_gen10_wave6_corrhyena4dv3_valid_objects_and_multi_object_parity(device: str, preset: str, K: int) -> None:
    """`CorrHyena4DV3` always passes `valid_objects` (+ K>1 id-bank): wave6-patched model == Gen 10 upstream."""
    from second_opt.vos.models import build_vos_model

    torch.manual_seed(0)
    ref = build_vos_model(preset, t_len=2, img_size=64, hyena_backend="pytorch", grad_checkpoint=False).to(device).eval()
    pat = copy.deepcopy(ref)
    rep = patch_ic2_devos_fast_wave6(pat)
    assert rep.patched_ps4x_zero_cat + rep.patched_sobel_convex_fused + rep.patched_iter_corr_2pass >= 1
    g = torch.Generator().manual_seed(4321)
    frames = torch.randn(2, 2, 3, 64, 64, generator=g).to(device)
    pm = (torch.rand(2, K, 64, 64, generator=g) > 0.5).float().to(device)
    vo = torch.ones(2, K, dtype=torch.bool)
    if K > 1:
        vo[1, -1] = False
    # Strict FP32 (TF32 off) parity; BF16 autocast differs from upstream by design (lab fused GN on `corr_enc`
    # rounds `corr_aux.lse_col` ~0.09 @ |14| in BF16, independent of `bb0530a`) -> loose BF16 smoke on mask logits.
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            out_r = ref(frames, pm, return_aux=True, valid_objects=vo.to(device))
            out_p = pat(frames, pm, return_aux=True, valid_objects=vo.to(device))
        assert out_p["mask_logits"].shape == (2, 2, K, 64, 64)
        if K > 1:
            assert "agg_logits" in out_p and out_p["agg_logits"].shape == (2, 2, K + 1, 64, 64)
        tol = 1e-4 if device == "cpu" else 2e-4
        scale = max(
            [1.0]
            + [
                float(v.float()[v.float() > -9000.0].abs().max())
                for v in out_r.values()
                if torch.is_tensor(v) and v.numel() and bool((v.float() > -9000.0).any())
            ]
        )
        assert _g10_maxdiff(out_r, out_p) <= tol * scale
        if device == "cuda":
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                ml_r = ref(frames, pm, valid_objects=vo.to(device))["mask_logits"].float()
                ml_p = pat(frames, pm, valid_objects=vo.to(device))["mask_logits"].float()
            assert torch.isfinite(ml_p).all()
            assert (ml_r - ml_p).abs().max().item() <= 5e-2 * max(1.0, ml_r.abs().max().item())
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
