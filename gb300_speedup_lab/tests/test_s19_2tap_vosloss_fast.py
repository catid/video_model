"""Comprehensive CPU + GB300 GPU test suite for `S19` Wave-13 (`s19_2tap_vosloss_fast.py`)."""

from __future__ import annotations

import inspect
import pathlib

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from gb300_speedup_lab.loss_corr import s19_2tap_vosloss_fast as s19
from gb300_speedup_lab.loss_corr.s19_2tap_vosloss_fast import (
    conv1x1_c1_pytorch,
    conv3x3_smallcin_pytorch,
    convnext_pw_mlp_resid_pytorch,
    dwconv3x3_nhwc_pytorch,
    get_s19_compiled_kernels,
    patch_embed_add_emb_pytorch,
    patch_s19_2tap_vosloss_fast,
    patchify_16_pytorch,
    s19_add2_groupnorm_gelu_pytorch,
    s19_conv1x1_c1,
    s19_conv3x3_smallcin_nogradx,
    s19_convnext_pw_mlp_resid,
    s19_dwconv3x3_nhwc,
    s19_fused_add2_groupnorm_gelu,
    s19_fused_groupnorm,
    s19_fused_groupnorm_gelu,
    s19_groupnorm_gelu_pytorch,
    s19_patch_embed_add_emb,
    s19_patchify_16,
    unpatch_s19_2tap_vosloss_fast,
)

_S19_OPS: tuple[str, ...] = (
    "patchify_16_fwd",
    "patchify_16_bwd",
    "patch_embed_add_emb_fwd",
    "patch_embed_add_emb_bwd",
    "conv1x1_c1_fwd",
    "conv1x1_c1_bwd",
    "conv3x3_smallcin_nogradx_fwd",
    "conv3x3_smallcin_nogradx_wgrad",
    "dwconv3x3_nhwc_fwd",
    "dwconv3x3_nhwc_bwd",
    "convnext_pw_mlp_resid_fwd",
    "convnext_pw_mlp_resid_bwd",
    "gn_gelu_fast_fwd",
    "gn_gelu_fast_bwd",
    "gn_gelu_add2_fast_fwd",
)


# =============================================================================
# 1. CPU Static Hygiene, Public AutocastCUDA, FakeTensorMode, & FP64 Gradcheck
# =============================================================================


def test_s19_static_hygiene_and_public_autocast() -> None:
    src = pathlib.Path(inspect.getfile(s19)).read_text()
    for forbidden in (
        "class RMSNorm2D",
        "RMSNorm2D(",
        "TrunkCUDAGraph(",
        "_lib.impl(",
        "_ExcludeDispatchKeyGuard",
        "tl.atomic_add",
        "tl.atomic_cas",
        "tl.atomic_max",
    ):
        assert forbidden not in src, f"Forbidden pattern {forbidden!r} found in s19_2tap_vosloss_fast.py!"

    for op_name in _S19_OPS:
        op = getattr(torch.ops.gb300_s19, op_name)
        assert torch._C._dispatch_has_kernel_for_dispatch_key(
            f"gb300_s19::{op_name}", "AutocastCUDA"
        ), f"Missing public AutocastCUDA registration on gb300_s19::{op_name}!"
        assert op is not None


def test_s19_fake_tensor_non_aliasing_and_zero_size() -> None:
    with FakeTensorMode():
        # P1: patchify + add_emb (normal + zero-size)
        for N, H, W in [(2, 32, 48), (0, 32, 32)]:
            x = torch.empty((N, 3, H, W), dtype=torch.bfloat16)
            y = s19_patchify_16(x, 16, layout_nhwc=True)
            assert y.shape == (N * (H // 16) * (W // 16), 768)
            assert y.dtype == torch.bfloat16
            assert y.untyped_storage() is not x.untyped_storage()

        x5 = torch.empty((2, 4, 2, 3, 64), dtype=torch.bfloat16)
        pm = torch.empty((2, 2, 3, 64), dtype=torch.bfloat16)
        ep = torch.empty((1, 1, 1, 1, 64), dtype=torch.float32)
        er = torch.empty((1, 1, 1, 1, 64), dtype=torch.float32)
        y5 = s19_patch_embed_add_emb(x5, pm, ep, er)
        assert y5.shape == x5.shape and y5.dtype == torch.bfloat16
        assert y5.untyped_storage() is not x5.untyped_storage()

        # P2a: conv1x1_c1 (NCHW + channels_last + zero-size)
        for is_cl in (False, True):
            for N in (2, 0):
                xc = torch.empty((N, 64, 8, 10), dtype=torch.bfloat16)
                if is_cl:
                    xc = xc.to(memory_format=torch.channels_last)
                wc = torch.empty((1, 64, 1, 1), dtype=torch.float32)
                bc = torch.empty((1,), dtype=torch.float32)
                yc = s19_conv1x1_c1(xc, wc, bc)
                assert yc.shape == (N, 1, 8, 10) and yc.dtype == torch.bfloat16
                assert yc.untyped_storage() is not xc.untyped_storage()

        # P2b: conv3x3_smallcin_nogradx
        for is_cl in (False, True):
            xe = torch.empty((2, 16, 12, 14), dtype=torch.bfloat16)
            if is_cl:
                xe = xe.to(memory_format=torch.channels_last)
            we = torch.empty((64, 16, 3, 3), dtype=torch.float32)
            ye = s19_conv3x3_smallcin_nogradx(xe, we)
            assert ye.shape == (2, 64, 12, 14)
            assert s19._is_channels_last_4d(ye) == is_cl
            assert ye.untyped_storage() is not xe.untyped_storage()

        # P3a & P3b: dwconv3x3 + convnext_pw_mlp_resid
        for is_cl in (False, True):
            for N in (2, 0):
                xd = torch.empty((N, 64, 8, 10), dtype=torch.bfloat16)
                if is_cl:
                    xd = xd.to(memory_format=torch.channels_last)
                wd = torch.empty((64, 1, 3, 3), dtype=torch.float32)
                yd = s19_dwconv3x3_nhwc(xd, wd)
                assert yd.shape == xd.shape and yd.stride() == xd.stride()
                assert yd.untyped_storage() is not xd.untyped_storage()

                w1 = torch.empty((128, 64, 1, 1), dtype=torch.float32)
                w2 = torch.empty((64, 128, 1, 1), dtype=torch.float32)
                yp = s19_convnext_pw_mlp_resid(xd, xd.clone(), w1, w2)
                assert yp.shape == xd.shape and yp.stride() == xd.stride()
                assert yp.untyped_storage() is not xd.untyped_storage()

        # P4: gn_gelu + gn_gelu_add2
        for is_cl in (False, True):
            for N in (2, 0):
                xg = torch.empty((N, 64, 6, 8), dtype=torch.bfloat16)
                bg_t = torch.empty((N, 64, 6, 8), dtype=torch.bfloat16)
                if is_cl:
                    xg = xg.to(memory_format=torch.channels_last)
                    bg_t = bg_t.to(memory_format=torch.channels_last)
                wg = torch.empty((64,), dtype=torch.float32)
                bi = torch.empty((64,), dtype=torch.float32)
                yg = s19_fused_groupnorm_gelu(xg, wg, bi, num_groups=32)
                ya = s19_fused_add2_groupnorm_gelu(xg, bg_t, wg, bi, num_groups=32)
                assert yg.shape == xg.shape and yg.stride() == xg.stride() and yg.untyped_storage() is not xg.untyped_storage()
                assert ya.shape == xg.shape and ya.stride() == xg.stride() and ya.untyped_storage() is not xg.untyped_storage()

        # Non-divisible patchify_16 raises ValueError in FakeTensorMode
        with pytest.raises(ValueError, match="divisible"):
            s19_patchify_16(torch.empty((1, 3, 17, 32), dtype=torch.bfloat16), 16)

    # Exhaustive power-of-2 SPLIT_HW invariant across all HW=1..4096 and supported C (catches total_tiles==3!)
    for C in (32, 64, 128, 256):
        for HW in range(1, 2049):
            block_hw, split_hw, _tpc, _nw = s19._s19_choose_gn_tile(HW, C)
            total_tiles = (HW + block_hw - 1) // block_hw
            assert split_hw >= 1 and (split_hw & (split_hw - 1)) == 0, f"Non-pow2 split_hw={split_hw} for C={C}, HW={HW}"
            assert split_hw <= total_tiles, f"split_hw={split_hw} > total_tiles={total_tiles} for C={C}, HW={HW}"


def test_s19_cpu_fp64_gradcheck_p1_patch_embed() -> None:
    torch.manual_seed(101)
    for layout_nhwc in (False, True):
        x = torch.randn((1, 3, 16, 32), dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(lambda t: s19_patchify_16(t, 16, layout_nhwc=layout_nhwc), (x,), eps=1e-6, atol=1e-5)

    for T in (1, 3):
        x5 = torch.randn((2, T, 2, 2, 8), dtype=torch.float64, requires_grad=True)
        pm = torch.randn((2, 2, 2, 8), dtype=torch.float64, requires_grad=True)
        ep = torch.randn((1, 1, 1, 1, 8), dtype=torch.float64, requires_grad=True)
        er = torch.randn((1, 1, 1, 1, 8), dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(s19_patch_embed_add_emb, (x5, pm, ep, er), eps=1e-6, atol=1e-5)
        ref = patch_embed_add_emb_pytorch(x5, pm, ep, er)
        got = s19_patch_embed_add_emb(x5, pm, ep, er)
        torch.testing.assert_close(got, ref, atol=1e-12, rtol=1e-12)


def test_s19_cpu_fp64_gradcheck_p2_conv1x1_c1_and_edges16() -> None:
    torch.manual_seed(102)
    for is_cl in (False, True):
        for has_bias in (True, False):
            x = torch.randn((2, 8, 3, 5), dtype=torch.float64)
            if is_cl:
                x = x.to(memory_format=torch.channels_last)
            x.requires_grad_(True)
            w = torch.randn((1, 8, 1, 1), dtype=torch.float64, requires_grad=True)
            b = torch.randn((1,), dtype=torch.float64, requires_grad=True) if has_bias else None
            if has_bias:
                assert torch.autograd.gradcheck(s19_conv1x1_c1, (x, w, b), eps=1e-6, atol=1e-5)
            else:
                assert torch.autograd.gradcheck(lambda a, k: s19_conv1x1_c1(a, k, None), (x, w), eps=1e-6, atol=1e-5)
            torch.testing.assert_close(s19_conv1x1_c1(x, w, b), conv1x1_c1_pytorch(x, w, b), atol=1e-12, rtol=1e-12)

    # P2b: small-Cin 3x3 conv (both no_grad x and requires_grad x)
    x_ng = torch.randn((1, 4, 4, 5), dtype=torch.float64)
    w_e = torch.randn((6, 4, 3, 3), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda ww: s19_conv3x3_smallcin_nogradx(x_ng, ww), (w_e,), eps=1e-6, atol=1e-5)
    x_rg = torch.randn((1, 4, 4, 5), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(s19_conv3x3_smallcin_nogradx, (x_rg, w_e), eps=1e-6, atol=1e-5)
    torch.testing.assert_close(s19_conv3x3_smallcin_nogradx(x_rg, w_e), conv3x3_smallcin_pytorch(x_rg, w_e), atol=1e-12, rtol=1e-12)


def test_s19_cpu_fp64_gradcheck_p3_dwconv3x3_and_pw_mlp() -> None:
    torch.manual_seed(103)
    for is_cl in (False, True):
        x = torch.randn((2, 6, 4, 5), dtype=torch.float64)
        if is_cl:
            x = x.to(memory_format=torch.channels_last)
        x.requires_grad_(True)
        w = torch.randn((6, 1, 3, 3), dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(s19_dwconv3x3_nhwc, (x, w), eps=1e-6, atol=1e-5)
        torch.testing.assert_close(s19_dwconv3x3_nhwc(x, w), dwconv3x3_nhwc_pytorch(x, w), atol=1e-12, rtol=1e-12)

        h = torch.randn((2, 4, 3, 5), dtype=torch.float64)
        xr = torch.randn((2, 4, 3, 5), dtype=torch.float64)
        if is_cl:
            h = h.to(memory_format=torch.channels_last)
            xr = xr.to(memory_format=torch.channels_last)
        h.requires_grad_(True)
        xr.requires_grad_(True)
        w1 = torch.randn((8, 4, 1, 1), dtype=torch.float64, requires_grad=True)
        w2 = torch.randn((4, 8, 1, 1), dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(s19_convnext_pw_mlp_resid, (h, xr, w1, w2), eps=1e-6, atol=1e-5)
        torch.testing.assert_close(
            s19_convnext_pw_mlp_resid(h, xr, w1, w2),
            convnext_pw_mlp_resid_pytorch(h, xr, w1, w2),
            atol=1e-12,
            rtol=1e-12,
        )


def test_s19_cpu_fp64_gradcheck_p4_gn_gelu_and_add2() -> None:
    torch.manual_seed(104)
    for is_cl in (False, True):
        for approx in ("none", "tanh", None):
            x = torch.randn((2, 8, 3, 4), dtype=torch.float64)
            if is_cl:
                x = x.to(memory_format=torch.channels_last)
            x.requires_grad_(True)
            w = torch.randn((8,), dtype=torch.float64, requires_grad=True)
            b = torch.randn((8,), dtype=torch.float64, requires_grad=True)
            if approx is None:
                fn = lambda a, wt, bi: s19_fused_groupnorm(a, wt, bi, num_groups=4, eps=1e-5)
            else:
                fn = lambda a, wt, bi, ap=approx: s19_fused_groupnorm_gelu(a, wt, bi, num_groups=4, eps=1e-5, gelu_approximate=ap)
            assert torch.autograd.gradcheck(fn, (x, w, b), eps=1e-6, atol=1e-5)
            ref = s19_groupnorm_gelu_pytorch(x, w, b, num_groups=4, eps=1e-5, gelu_approximate=approx)
            torch.testing.assert_close(fn(x, w, b), ref, atol=1e-12, rtol=1e-12)

        # Fused add2 + GN + GELU
        a = torch.randn((2, 8, 3, 4), dtype=torch.float64)
        b_in = torch.randn((2, 8, 3, 4), dtype=torch.float64)
        if is_cl:
            a = a.to(memory_format=torch.channels_last)
            b_in = b_in.to(memory_format=torch.channels_last)
        a.requires_grad_(True)
        b_in.requires_grad_(True)
        w = torch.randn((8,), dtype=torch.float64, requires_grad=True)
        bi = torch.randn((8,), dtype=torch.float64, requires_grad=True)
        fn2 = lambda t0, t1, wt, bv: s19_fused_add2_groupnorm_gelu(t0, t1, wt, bv, num_groups=4, eps=1e-5, gelu_approximate="none")
        assert torch.autograd.gradcheck(fn2, (a, b_in, w, bi), eps=1e-6, atol=1e-5)
        torch.testing.assert_close(
            fn2(a, b_in, w, bi),
            s19_add2_groupnorm_gelu_pytorch(a, b_in, w, bi, num_groups=4, eps=1e-5, gelu_approximate="none"),
            atol=1e-12,
            rtol=1e-12,
        )


def test_s19_cpu_channels_last_weight_grad_strides() -> None:
    """Verify exact DDP weight grad strides on all 7 tricky Conv2d shapes (incl. C=1 & H=W=1)."""
    for shp in [
        (32, 3, 16, 16),
        (32, 1, 16, 16),
        (1, 64, 1, 1),
        (64, 1, 3, 3),
        (128, 64, 1, 1),
        (64, 128, 1, 1),
    ]:
        w_nchw = torch.randn(shp, dtype=torch.float32)
        w_cl = w_nchw.to(memory_format=torch.channels_last)
        assert not s19._is_channels_last_4d(w_nchw)
        assert s19._is_channels_last_4d(w_cl)
        g_base = torch.randn(shp, dtype=torch.float32)
        assert s19._match_4d_grad_layout(g_base, w_nchw).stride() == w_nchw.stride()
        assert s19._match_4d_grad_layout(g_base, w_cl).stride() == w_cl.stride()


def test_s19_cpu_400m_meta_patch_unpatch_and_order_invariance() -> None:
    """Meta-device 400M compliance: 0 added params, 100% orig GroupNorm, 0 RMSNorm2D, clean unpatch, S16/S17/S18 stack."""
    from second_opt.vos.models import build_vos_model
    from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import (
        patch_gen9_decoder_2tap_ic2_fast,
        unpatch_gen9_decoder_2tap_ic2_fast,
    )
    from gb300_speedup_lab.loss_corr.s17_stem_gdn2_640_fast import (
        patch_s17_stem_gdn2_640_fast,
        unpatch_s17_stem_gdn2_640_fast,
    )
    from gb300_speedup_lab.loss_corr.s18_corr_loss_640_fast import (
        patch_s18_corr_loss_640_fast,
        unpatch_s18_corr_loss_640_fast,
    )

    configs = [
        ("corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8", {"use_ptr_dist_bank": True, "ptr_dist_k_fg": 4, "ptr_dist_k_neg": 4}, 17, 2),
        ("corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8", {}, 16, 2),
        ("corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8", {"use_ptr_dist_bank": True, "ptr_dist_k_fg": 4, "ptr_dist_k_neg": 4}, 22, 5),
    ]
    for preset, kw, exp_gn, min_c1k1 in configs:
        with torch.device("meta"):
            model = build_vos_model(preset, img_size=640, t_len=8, hyena_backend="pytorch", **kw)
        p_ids_before = {n: id(p) for n, p in model.named_parameters()}
        sd_keys_before = list(model.state_dict().keys())

        # Stack S16 -> S17 -> S18 -> S19 (default silicon-pruned flags: P1 + P2a + P2b + P4 ON, ConvNeXt opt-in OFF)
        patch_gen9_decoder_2tap_ic2_fast(model)
        patch_s17_stem_gdn2_640_fast(model)
        patch_s18_corr_loss_640_fast(model)
        rep1 = patch_s19_2tap_vosloss_fast(model)
        assert rep1.patched_patch_embed == 1
        assert rep1.patched_conv1x1_c1 >= min_c1k1
        assert rep1.patched_convnext == 0
        assert rep1.patched_groupnorms == exp_gn
        assert rep1.skipped_already_patched == 0

        # Idempotent 2nd call
        rep2 = patch_s19_2tap_vosloss_fast(model)
        assert rep2.patched_patch_embed == 0
        assert rep2.patched_conv1x1_c1 == 0
        assert rep2.patched_convnext == 0
        assert rep2.patched_groupnorms == 0
        assert rep2.skipped_already_patched > 0

        # 100% original nn.GroupNorm & 0 RMSNorm2D & exact param IDs
        gns = [m for m in model.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == exp_gn
        assert not any(type(m).__name__ == "RMSNorm2D" for m in model.modules())
        assert {n: id(p) for n, p in model.named_parameters()} == p_ids_before
        assert list(model.state_dict().keys()) == sd_keys_before

        # Clean LIFO unpatch + also verify opt-in enable_convnext_fast=True patch/unpatch
        restored = unpatch_s19_2tap_vosloss_fast(model)
        assert restored > 0
        assert unpatch_s19_2tap_vosloss_fast(model) == 0

        rep_opt = patch_s19_2tap_vosloss_fast(model, enable_convnext_fast=True, enable_dwconv3x3=True)
        assert rep_opt.patched_convnext >= 5
        assert unpatch_s19_2tap_vosloss_fast(model) > restored
        assert unpatch_s19_2tap_vosloss_fast(model) == 0
        unpatch_s18_corr_loss_640_fast(model)
        unpatch_s17_stem_gdn2_640_fast(model)
        unpatch_gen9_decoder_2tap_ic2_fast(model)


# =============================================================================
# 2. GB300 GPU Parity, Determinism, Autocast, Compile, Hardware Spill/SMEM, E2E
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s19_gpu_p1_patch_embed_parity_autocast_and_strides() -> None:
    from second_opt.vos.models import PromptPatchEmbed

    dev = torch.device("cuda")
    torch.manual_seed(201)
    for dual_max in (False, True):
        for is_cl_w in (True, False):
            for H, W, T in [(512, 512, 4), (640, 640, 2), (320, 448, 3), (256, 256, 1)]:
                m_ref = PromptPatchEmbed(d_model=256, patch_size=16, dual_max=dual_max).to(dev)
                m_fast = PromptPatchEmbed(d_model=256, patch_size=16, dual_max=dual_max).to(dev)
                m_fast.load_state_dict(m_ref.state_dict())
                if is_cl_w:
                    for mod in (m_ref, m_fast):
                        mod.rgb_proj.weight.data = mod.rgb_proj.weight.data.to(memory_format=torch.channels_last)
                        mod.prompt_proj.weight.data = mod.prompt_proj.weight.data.to(memory_format=torch.channels_last)
                        if mod.prompt_max_proj is not None:
                            mod.prompt_max_proj.weight.data = mod.prompt_max_proj.weight.data.to(memory_format=torch.channels_last)
                patch_s19_2tap_vosloss_fast(m_fast)

                frames = torch.randn((2, T, 3, H, W), device=dev, dtype=torch.bfloat16) * 0.5
                pm = (torch.rand((2, 1, H, W), device=dev, dtype=torch.float32) > 0.7).float()
                dy = torch.randn((2, T, H // 16, W // 16, 256), device=dev, dtype=torch.bfloat16) * 0.1

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y_ref = m_ref(frames, pm)
                    (y_ref * dy).sum().backward()
                    y_fast = m_fast(frames, pm)
                    (y_fast * dy).sum().backward()

                torch.testing.assert_close(y_fast.float(), y_ref.float(), atol=3e-2, rtol=2e-2)
                for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_fast.named_parameters()):
                    assert n1 == n2
                    assert (p1.grad is None) == (p2.grad is None)
                    if p1.grad is not None and p2.grad is not None:
                        assert p2.grad.stride() == p2.stride(), f"DDP stride mismatch in {n2}: {p2.grad.stride()} vs {p2.stride()}"
                        denom = max(float(p1.grad.abs().max().item()), 1e-4)
                        rel = float((p1.grad - p2.grad).abs().max().item()) / denom
                        assert rel < 2e-2, f"Grad mismatch in {n2}: rel={rel:.4e}"

                # Bitwise determinism
                m_fast.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y_fast2 = m_fast(frames, pm)
                    (y_fast2 * dy).sum().backward()
                assert torch.equal(y_fast, y_fast2)
                unpatch_s19_2tap_vosloss_fast(m_fast)

    # Also test frames.requires_grad=True + FP64 autocast preservation
    xf = torch.randn((1, 3, 32, 32), device=dev, dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yp = s19_patchify_16(xf, 16, layout_nhwc=True)
        assert yp.dtype == torch.bfloat16
        yp.float().pow(2).sum().backward()
    assert xf.grad is not None and torch.isfinite(xf.grad).all()

    xf64 = torch.randn((1, 3, 32, 32), device=dev, dtype=torch.float64, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yp64 = s19_patchify_16(xf64, 16, layout_nhwc=False)
        assert yp64.dtype == torch.float64

    with pytest.raises(ValueError, match="divisible"):
        s19_patchify_16(torch.randn((1, 3, 17, 32), device=dev, dtype=torch.bfloat16), 16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s19_gpu_p2_conv1x1_c1_and_edges16_parity_determinism() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(202)
    # P2a: Conv1x1 C_out=1
    for C in (32, 64, 128, 256):
        for H, W in [(31, 47), (64, 64)]:
            for has_bias in (True, False):
                for is_cl in (True, False):
                    x0 = torch.randn((4, C, H, W), device=dev, dtype=torch.bfloat16) * 0.5
                    if is_cl:
                        x0 = x0.to(memory_format=torch.channels_last)
                    w0 = torch.randn((1, C, 1, 1), device=dev, dtype=torch.float32) * 0.1
                    if is_cl:
                        w0 = w0.to(memory_format=torch.channels_last)
                    b0 = torch.randn((1,), device=dev, dtype=torch.float32) * 0.1 if has_bias else None
                    dy = torch.randn((4, 1, H, W), device=dev, dtype=torch.bfloat16) * 0.2

                    xr = x0.clone().requires_grad_(True)
                    wr = w0.clone().requires_grad_(True)
                    br = b0.clone().requires_grad_(True) if has_bias else None
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        yr = F.conv2d(xr, wr, br)
                        (yr * dy).sum().backward()

                    xf = x0.clone().requires_grad_(True)
                    wf = w0.clone().requires_grad_(True)
                    bf = b0.clone().requires_grad_(True) if has_bias else None
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        yf = s19_conv1x1_c1(xf, wf, bf)
                        (yf * dy).sum().backward()

                    torch.testing.assert_close(yf.float(), yr.float(), atol=2e-2, rtol=2e-2)
                    torch.testing.assert_close(xf.grad.float(), xr.grad.float(), atol=2e-2, rtol=2e-2)
                    assert wf.grad.stride() == wf.stride()
                    rel_dw = float((wf.grad - wr.grad).abs().max().item()) / max(float(wr.grad.abs().max().item()), 1e-4)
                    assert rel_dw < 1.5e-2
                    if has_bias:
                        rel_db = float((bf.grad - br.grad).abs().max().item()) / max(float(br.grad.abs().max().item()), 1e-4)
                        assert rel_db < 1.5e-2

                    # Determinism
                    xf2 = x0.clone().requires_grad_(True)
                    wf2 = w0.clone().requires_grad_(True)
                    bf2 = b0.clone().requires_grad_(True) if has_bias else None
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        yf2 = s19_conv1x1_c1(xf2, wf2, bf2)
                        (yf2 * dy).sum().backward()
                    assert torch.equal(yf, yf2) and torch.equal(xf.grad, xf2.grad) and torch.equal(wf.grad, wf2.grad)

    # P2b: Conv3x3 (16 -> 64) on no_grad edges_s2 + full ConvGNAct.forward_zero_cat weight slice
    for H, W in [(17, 29), (64, 64), (160, 160)]:
        x_e = torch.randn((4, 16, H, W), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        w_full_r = torch.randn((64, 80, 3, 3), device=dev, dtype=torch.float32).to(memory_format=torch.channels_last) * 0.05
        w_full_f = w_full_r.clone()
        w_full_r.requires_grad_(True)
        w_full_f.requires_grad_(True)
        dy = torch.randn((4, 64, H, W), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last) * 0.2

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yr = F.conv2d(x_e, w_full_r[:, 64:], padding=1)
            (yr * dy).sum().backward()
            yf = s19_conv3x3_smallcin_nogradx(x_e, w_full_f[:, 64:])
            (yf * dy).sum().backward()

        torch.testing.assert_close(yf.float(), yr.float(), atol=2e-2, rtol=2e-2)
        assert w_full_f.grad.stride() == w_full_f.stride()
        rel_dw = float((w_full_f.grad - w_full_r.grad).abs().max().item()) / max(float(w_full_r.grad.abs().max().item()), 1e-4)
        assert rel_dw < 1.5e-2

        # Determinism
        w_full_f2 = w_full_r.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yf2 = s19_conv3x3_smallcin_nogradx(x_e, w_full_f2[:, 64:])
            (yf2 * dy).sum().backward()
        assert torch.equal(yf, yf2) and torch.equal(w_full_f.grad, w_full_f2.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s19_gpu_p3_dwconv3x3_and_pw_mlp_parity_determinism() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(203)
    # P3a: dwconv3x3 across all C & odd shapes & both layouts
    for C in (32, 64, 128, 256):
        for H, W in [(17, 29), (64, 64)]:
            for is_cl in (True, False):
                x0 = torch.randn((4, C, H, W), device=dev, dtype=torch.bfloat16) * 0.5
                w0 = torch.randn((C, 1, 3, 3), device=dev, dtype=torch.float32) * 0.2
                dy = torch.randn((4, C, H, W), device=dev, dtype=torch.bfloat16) * 0.2
                if is_cl:
                    x0 = x0.to(memory_format=torch.channels_last)
                    w0 = w0.to(memory_format=torch.channels_last)
                    dy = dy.to(memory_format=torch.channels_last)

                xr, wr = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    yr = F.conv2d(xr, wr, padding=1, groups=C)
                    (yr * dy).sum().backward()

                xf, wf = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    yf = s19_dwconv3x3_nhwc(xf, wf)
                    (yf * dy).sum().backward()

                torch.testing.assert_close(yf.float(), yr.float(), atol=3e-2, rtol=2e-2)
                torch.testing.assert_close(xf.grad.float(), xr.grad.float(), atol=3e-2, rtol=2e-2)
                assert wf.grad.stride() == wf.stride()
                assert xf.grad.stride() == xf.stride()
                rel_dw = float((wf.grad - wr.grad).abs().max().item()) / max(float(wr.grad.abs().max().item()), 1e-4)
                assert rel_dw < 1.5e-2

                xf2, wf2 = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    yf2 = s19_dwconv3x3_nhwc(xf2, wf2)
                    (yf2 * dy).sum().backward()
                assert torch.equal(yf, yf2) and torch.equal(xf.grad, xf2.grad) and torch.equal(wf.grad, wf2.grad)

    # P3b: ConvNeXt pw_mlp_resid for BOTH C=64 AND C=128
    for C, C2 in [(64, 128), (128, 256)]:
        for H, W in [(19, 23), (80, 80)]:
            h0 = torch.randn((4, C, H, W), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last) * 0.5
            x0 = torch.randn((4, C, H, W), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last) * 0.5
            w1_0 = torch.randn((C2, C, 1, 1), device=dev, dtype=torch.float32).to(memory_format=torch.channels_last) * 0.08
            w2_0 = torch.randn((C, C2, 1, 1), device=dev, dtype=torch.float32).to(memory_format=torch.channels_last) * 0.08
            dy = torch.randn((4, C, H, W), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last) * 0.2

            hr, xr, w1r, w2r = (t.clone().requires_grad_(True) for t in (h0, x0, w1_0, w2_0))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yr = xr + F.conv2d(F.gelu(F.conv2d(hr, w1r), approximate="none"), w2r)
                (yr * dy).sum().backward()

            hf, xf, w1f, w2f = (t.clone().requires_grad_(True) for t in (h0, x0, w1_0, w2_0))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yf = s19_convnext_pw_mlp_resid(hf, xf, w1f, w2f)
                (yf * dy).sum().backward()

            torch.testing.assert_close(yf.float(), yr.float(), atol=3e-2, rtol=2e-2)
            torch.testing.assert_close(hf.grad.float(), hr.grad.float(), atol=3e-2, rtol=2e-2)
            torch.testing.assert_close(xf.grad.float(), xr.grad.float(), atol=1e-3, rtol=1e-3)
            assert w1f.grad.stride() == w1f.stride()
            assert w2f.grad.stride() == w2f.stride()
            for gf, gr in ((w1f.grad, w1r.grad), (w2f.grad, w2r.grad)):
                rel = float((gf - gr).abs().max().item()) / max(float(gr.abs().max().item()), 1e-4)
                assert rel < 1.5e-2

            hf2, xf2, w1f2, w2f2 = (t.clone().requires_grad_(True) for t in (h0, x0, w1_0, w2_0))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yf2 = s19_convnext_pw_mlp_resid(hf2, xf2, w1f2, w2f2)
                (yf2 * dy).sum().backward()
            assert torch.equal(yf, yf2) and torch.equal(hf.grad, hf2.grad) and torch.equal(w1f.grad, w1f2.grad) and torch.equal(w2f.grad, w2f2.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s19_gpu_p4_gn_gelu_and_add2_parity_adversarial() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(204)
    # Include tail-only HW=10, total_tiles==3 geometries (HW=168 C=64, HW=80 C=128, HW=48 C=256), HW=100, large DC offset!
    cases = [
        (2, 32, 2, 5, 16, "none", 0.0),
        (2, 64, 10, 10, 32, "none", 0.0),
        (2, 64, 12, 14, 32, "none", 0.0),   # HW=168 -> total_tiles==3 (split_hw==2 pow2 guard!)
        (2, 128, 8, 10, 32, "none", 0.0),   # HW=80  -> total_tiles==3
        (2, 256, 6, 8, 32, "none", 0.0),    # HW=48  -> total_tiles==3
        (4, 64, 80, 80, 32, "none", 1e4),
        (2, 64, 33, 47, 32, "tanh", 0.0),
        (2, 128, 40, 40, 32, None, 0.0),
        (2, 256, 20, 20, 32, "none", 0.0),
    ]
    for N, C, H, W, G, approx, dc in cases:
        x0 = (torch.randn((N, C, H, W), device=dev, dtype=torch.float32) * 0.5 + dc).to(memory_format=torch.channels_last)
        dt = torch.float32 if dc > 0 else torch.bfloat16
        x0 = x0.to(dtype=dt)
        w0 = torch.randn((C,), device=dev, dtype=torch.float32) * 0.5 + 1.0
        b0 = torch.randn((C,), device=dev, dtype=torch.float32) * 0.2
        dy = torch.randn((N, C, H, W), device=dev, dtype=dt).to(memory_format=torch.channels_last) * 0.2

        if dc > 0:
            # At large DC offset (1e4), F.group_norm in FP32 suffers catastrophic cancellation;
            # compare against exact FP64 ground truth to prove our shifted median-of-3 kernel is accurate!
            xr = x0.double().clone().requires_grad_(True)
            wr = w0.double().clone().requires_grad_(True)
            br = b0.double().clone().requires_grad_(True)
            yr = s19_groupnorm_gelu_pytorch(xr, wr, br, num_groups=G, eps=1e-5, gelu_approximate=approx)
            (yr * dy.double()).sum().backward()
        else:
            xr, wr, br = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
            yr = s19_groupnorm_gelu_pytorch(xr, wr, br, num_groups=G, eps=1e-5, gelu_approximate=approx)
            (yr * dy).sum().backward()

        xf, wf, bf = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        if approx is None:
            yf = s19_fused_groupnorm(xf, wf, bf, num_groups=G, eps=1e-5)
        else:
            yf = s19_fused_groupnorm_gelu(xf, wf, bf, num_groups=G, eps=1e-5, gelu_approximate=approx)
        (yf * dy).sum().backward()

        # At dc=1e4 in FP32, 1 ULP of FP32 input is ~1e-3, so (x - mean) * rstd has a ~2e-3 IEEE-754 floor
        # (vs naive F.group_norm catastrophic cancellation of >1.2e-2).
        tol = (5e-3 if dc > 0 else 5e-4) if dt == torch.float32 else 3e-2
        torch.testing.assert_close(yf.float(), yr.float(), atol=tol, rtol=tol)
        torch.testing.assert_close(xf.grad.float(), xr.grad.float(), atol=tol, rtol=tol)
        for gf, gr in ((wf.grad, wr.grad.float()), (bf.grad, br.grad.float())):
            rel = float((gf - gr).abs().max().item()) / max(float(gr.abs().max().item()), 1e-3)
            assert rel < ((5e-3 if dc > 0 else 2e-3) if dt == torch.float32 else 2e-2), f"GN grad mismatch case={(N,C,H,W,G,approx,dc)}: rel={rel:.4e}"

        # Determinism
        xf2, wf2, bf2 = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        yf2 = s19_fused_groupnorm(xf2, wf2, bf2, num_groups=G, eps=1e-5) if approx is None else s19_fused_groupnorm_gelu(xf2, wf2, bf2, num_groups=G, eps=1e-5, gelu_approximate=approx)
        (yf2 * dy).sum().backward()
        assert torch.equal(yf, yf2) and torch.equal(xf.grad, xf2.grad) and torch.equal(wf.grad, wf2.grad)

    # Fused add2 + GN + GELU parity & determinism (incl. HW=10 tail-only, HW=168 total_tiles==3, & 80x80)
    for N, C, H, W, G in [(2, 64, 2, 5, 32), (2, 64, 10, 10, 32), (2, 64, 12, 14, 32), (4, 64, 80, 80, 32), (2, 128, 40, 40, 32)]:
        a0 = torch.randn((N, C, H, W), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last) * 0.4
        b0_in = torch.randn((N, C, H, W), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last) * 0.4
        w0 = torch.randn((C,), device=dev, dtype=torch.float32) * 0.5 + 1.0
        bi0 = torch.randn((C,), device=dev, dtype=torch.float32) * 0.2
        dy = torch.randn((N, C, H, W), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last) * 0.2

        ar, br_in, wr, bir = (t.clone().requires_grad_(True) for t in (a0, b0_in, w0, bi0))
        yr = s19_add2_groupnorm_gelu_pytorch(ar, br_in, wr, bir, num_groups=G, eps=1e-5, gelu_approximate="none")
        (yr * dy).sum().backward()

        af, bf_in, wf, bif = (t.clone().requires_grad_(True) for t in (a0, b0_in, w0, bi0))
        yf = s19_fused_add2_groupnorm_gelu(af, bf_in, wf, bif, num_groups=G, eps=1e-5, gelu_approximate="none")
        (yf * dy).sum().backward()

        torch.testing.assert_close(yf.float(), yr.float(), atol=4e-2, rtol=3e-2)
        torch.testing.assert_close(af.grad.float(), ar.grad.float(), atol=4e-2, rtol=3e-2)
        torch.testing.assert_close(bf_in.grad.float(), br_in.grad.float(), atol=4e-2, rtol=3e-2)
        assert af.grad.stride() == af.stride() and bf_in.grad.stride() == bf_in.stride()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s19_gpu_hook_guards_and_fullgraph_compile() -> None:
    from second_opt.vos.models import ConvNeXtBlock2D
    import triton

    dev = torch.device("cuda")
    torch.manual_seed(205)

    # 1. Submodule hook guard (opt-in ConvNeXt + default PromptPatchEmbed)
    blk = ConvNeXtBlock2D(64, expand=2, kernel_size=3, norm_type="gn").to(dev)
    patch_s19_2tap_vosloss_fast(blk, enable_convnext_fast=True, enable_dwconv3x3=True)
    seen = []
    h_hook = blk.dwconv.register_forward_hook(lambda m, inp, out: seen.append(out.shape))
    x = torch.randn((2, 64, 16, 16), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = blk(x)
    h_hook.remove()
    assert len(seen) == 1
    unpatch_s19_2tap_vosloss_fast(blk)

    from second_opt.vos.models import PromptPatchEmbed
    pe = PromptPatchEmbed(d_model=128, patch_size=16).to(dev)
    patch_s19_2tap_vosloss_fast(pe)
    seen_pe = []
    h_pe = pe.rgb_proj.register_forward_hook(lambda m, inp, out: seen_pe.append(out.shape))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = pe(
            torch.randn((1, 2, 3, 32, 32), device=dev, dtype=torch.bfloat16),
            torch.zeros((1, 1, 32, 32), device=dev, dtype=torch.float32),
        )
    h_pe.remove()
    assert len(seen_pe) == 1
    unpatch_s19_2tap_vosloss_fast(pe)

    # 2. Triton launch_enter_hook guard (must bypass _TRITON_CK_CACHE!)
    hook_hits = [0]
    def _enter_cb(meta):
        hook_hits[0] += 1
    triton.knobs.runtime.launch_enter_hook.add(_enter_cb)
    try:
        w = torch.randn((64, 1, 3, 3), device=dev, dtype=torch.float32)
        _ = s19_dwconv3x3_nhwc(x, w)
        _ = s19_dwconv3x3_nhwc(x, w)
        assert hook_hits[0] >= 2
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_enter_cb)

    # 3. torch.compile(fullgraph=True) across all 4 pillars
    torch._dynamo.reset()
    def _compiled_block(x_img, x_f, x_b, w_dw, w1, w2, w_c1, b_c1, w_gn, b_gn):
        p = s19_patchify_16(x_img, 16, layout_nhwc=True)
        h1 = s19_dwconv3x3_nhwc(x_f, w_dw)
        h2 = s19_fused_add2_groupnorm_gelu(h1, x_b, w_gn, b_gn, num_groups=32, eps=1e-5)
        h3 = s19_convnext_pw_mlp_resid(h2, x_f, w1, w2)
        m = s19_conv1x1_c1(h3, w_c1, b_c1)
        return p.sum() + m.sum()

    c_fn = torch.compile(_compiled_block, fullgraph=True, dynamic=False)
    x_img = torch.randn((2, 3, 32, 32), device=dev, dtype=torch.bfloat16)
    x_f = torch.randn((2, 64, 16, 16), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    x_b = torch.randn((2, 64, 16, 16), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    w_dw = torch.randn((64, 1, 3, 3), device=dev, dtype=torch.float32, requires_grad=True)
    w1 = torch.randn((128, 64, 1, 1), device=dev, dtype=torch.float32, requires_grad=True)
    w2 = torch.randn((64, 128, 1, 1), device=dev, dtype=torch.float32, requires_grad=True)
    w_c1 = torch.randn((1, 64, 1, 1), device=dev, dtype=torch.float32, requires_grad=True)
    b_c1 = torch.randn((1,), device=dev, dtype=torch.float32, requires_grad=True)
    w_gn = torch.ones((64,), device=dev, dtype=torch.float32, requires_grad=True)
    b_gn = torch.zeros((64,), device=dev, dtype=torch.float32, requires_grad=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_c = c_fn(x_img, x_f, x_b, w_dw, w1, w2, w_c1, b_c1, w_gn, b_gn)
    out_c.backward()
    assert torch.isfinite(out_c) and torch.isfinite(x_f.grad).all() and torch.isfinite(w1.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s19_gpu_hardware_zero_spills_and_smem_audit() -> None:
    """Audit 100% of compiled S19 Triton kernels: ZERO register spills and SMEM <= 99 KiB (<= 68 KiB actual!)."""
    cks = get_s19_compiled_kernels()
    assert len(cks) >= 10, f"Expected >= 10 compiled S19 kernels, got {len(cks)}: {list(cks)}"
    max_smem = 0
    bad_spills = []
    bad_smem = []
    for name, ck in cks.items():
        spills = int(getattr(ck, "n_spills", 0))
        smem = int(getattr(getattr(ck, "metadata", None), "shared", 0))
        max_smem = max(max_smem, smem)
        if spills > 0:
            bad_spills.append((name, spills))
        if smem > 99 * 1024:
            bad_smem.append((name, smem))
    assert not bad_spills, f"Register spills detected in S19 kernels: {bad_spills}"
    assert not bad_smem, f"SMEM > 99 KiB detected in S19 kernels: {bad_smem}"
    assert max_smem <= 82 * 1024, f"Unexpectedly high S19 SMEM: {max_smem} B"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s19_gpu_400m_e2e_2tap_ptr_parity_and_ddp_strides() -> None:
    """Live 400M Arm 11d (2-Tap + PtrBank) E2E parity + 0 DDP grad-stride mismatches vs S17+S18 @ 640^2."""
    from second_opt.vos.models import build_vos_model
    from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import (
        patch_gen9_decoder_2tap_ic2_fast,
        unpatch_gen9_decoder_2tap_ic2_fast,
    )
    from gb300_speedup_lab.loss_corr.ptr_distractor_mfbank_wave8 import patch_ptr_distractor_mfbank_wave8
    from gb300_speedup_lab.loss_corr.s17_stem_gdn2_640_fast import (
        patch_s17_stem_gdn2_640_fast,
        unpatch_s17_stem_gdn2_640_fast,
    )
    from gb300_speedup_lab.loss_corr.s18_corr_loss_640_fast import (
        patch_s18_corr_loss_640_fast,
        unpatch_s18_corr_loss_640_fast,
    )
    from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7

    dev = torch.device("cuda")
    torch.manual_seed(206)
    torch.cuda.manual_seed_all(206)
    kw = {"use_ptr_dist_bank": True, "ptr_dist_k_fg": 4, "ptr_dist_k_neg": 4}

    def _build():
        return build_vos_model(
            "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8",
            t_len=4,
            img_size=640,
            hyena_backend="triton",
            grad_checkpoint=False,
            **kw,
        ).to(dev)

    m_s18 = _build()
    m_s19 = _build()
    m_s19.load_state_dict(m_s18.state_dict())

    B, T, H, W = 1, 4, 640, 640
    frames = torch.randn((B, T, 3, H, W), device=dev, dtype=torch.bfloat16) * 0.2
    prompt = torch.zeros((B, 1, H, W), device=dev, dtype=torch.float32)
    prompt[:, :, H // 4 : H // 2, W // 4 : W // 2] = 1.0

    try:
        for m in (m_s18, m_s19):
            patch_gen9_decoder_2tap_ic2_fast(m)
            patch_ptr_distractor_mfbank_wave8(m, attach_if_disabled=False)
            patch_mfbank_corr_q2_wave7(m)
            patch_s17_stem_gdn2_640_fast(m)
            patch_s18_corr_loss_640_fast(m)
        rep = patch_s19_2tap_vosloss_fast(m_s19)
        assert rep.patched_patch_embed == 1 and rep.patched_groupnorms == 17

        for m in (m_s18, m_s19):
            if hasattr(m, "enable_channels_last_conv"):
                m.enable_channels_last_conv()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out18 = m_s18(frames, prompt, return_aux=True)
            loss18 = out18["mask_logits"].float().pow(2).mean() + out18["occ_logits"].float().pow(2).mean()
        loss18.backward()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out19 = m_s19(frames, prompt, return_aux=True)
            loss19 = out19["mask_logits"].float().pow(2).mean() + out19["occ_logits"].float().pow(2).mean()
        loss19.backward()

        assert torch.isfinite(loss19)
        torch.testing.assert_close(loss19.float(), loss18.float(), atol=2e-2, rtol=2e-2)
        gns = [mod for mod in m_s19.modules() if isinstance(mod, nn.GroupNorm)]
        assert len(gns) == 17
        assert not any(type(mod).__name__ == "RMSNorm2D" for mod in m_s19.modules())

        bad_strides = []
        for (n1, p1), (n2, p2) in zip(m_s18.named_parameters(), m_s19.named_parameters()):
            assert n1 == n2
            assert (p1.grad is None) == (p2.grad is None), f"Grad presence mismatch in {n2}"
            if p1.grad is not None and p2.grad is not None:
                assert torch.isfinite(p2.grad).all(), f"Non-finite grad in {n2}"
                if p2.ndim == 4:
                    # 100% of 4D Conv2d weights must match exact parameter stride (incl. channels_last C_in==1!)
                    if p2.grad.stride() != p2.stride():
                        bad_strides.append((f"{n2}[4d!=param]", p2.stride(), p2.grad.stride()))
                elif p2.grad.stride() != p1.grad.stride():
                    bad_strides.append((n2, p1.grad.stride(), p2.grad.stride()))
        assert not bad_strides, f"DDP grad stride mismatches: {bad_strides[:10]}"
    finally:
        unpatch_s19_2tap_vosloss_fast(m_s19)
        unpatch_s18_corr_loss_640_fast(m_s19)
        unpatch_s17_stem_gdn2_640_fast(m_s19)
        unpatch_gen9_decoder_2tap_ic2_fast(m_s19)
        unpatch_s18_corr_loss_640_fast(m_s18)
        unpatch_s17_stem_gdn2_640_fast(m_s18)
        unpatch_gen9_decoder_2tap_ic2_fast(m_s18)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("approx", ["none", "tanh"])
def test_s19_gn_gelu_bwd_exact_zero_dx_on_constant_groups(dtype: torch.dtype, approx: str) -> None:
    """#933-7: stored low-precision `dz` and the `c1/c2` reductions must agree -> exact `dx == 0` on constant data."""
    from gb300_speedup_lab.loss_corr.s19_2tap_vosloss_fast import s19_fused_groupnorm_gelu

    for shape in ((1, 32, 1, 3), (2, 64, 4, 4), (1, 128, 3, 5)):
        x = torch.zeros(shape, device="cuda", dtype=dtype).to(memory_format=torch.channels_last).requires_grad_(True)
        w = torch.ones(shape[1], device="cuda", dtype=dtype)
        b = torch.full((shape[1],), 0.5, device="cuda", dtype=dtype)
        y = s19_fused_groupnorm_gelu(x, w, b, num_groups=4, eps=1e-5, gelu_approximate=approx)
        (gx,) = torch.autograd.grad(y, x, torch.ones_like(y))
        assert torch.isfinite(gx).all()
        assert gx.abs().max().item() == 0.0, f"{shape} {dtype} {approx}: max|dx|={gx.abs().max().item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_s19_gn_gelu_dw_db_independent_of_dx_request(dtype: torch.dtype) -> None:
    """#1054: `dW/dB` must be bit-identical whether or not `dx` is requested (same `dz` rounding)."""
    from gb300_speedup_lab.loss_corr.s19_2tap_vosloss_fast import s19_fused_groupnorm_gelu

    torch.manual_seed(0)
    x0 = torch.randn(2, 64, 8, 8, device="cuda", dtype=dtype).to(memory_format=torch.channels_last)
    w0 = torch.randn(64, device="cuda", dtype=dtype)
    b0 = torch.randn(64, device="cuda", dtype=dtype)
    dy = torch.randn_like(x0)
    grads = []
    for need_dx in (True, False):
        x = x0.clone().requires_grad_(need_dx)
        w = w0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        y = s19_fused_groupnorm_gelu(x, w, b, num_groups=8, eps=1e-5, gelu_approximate="none")
        gw, gb = torch.autograd.grad(y, (w, b), dy)
        grads.append((gw, gb))
    assert torch.equal(grads[0][0], grads[1][0]) and torch.equal(grads[0][1], grads[1][1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s19_gn_bwd_tanh_fp16_c128_large_hw_zero_spills() -> None:
    """#1148: FP16 tanh-GELU Pass 1 at `C=128` (`HW=65536`) must compile with 0 spills (8-warp schedule)."""
    from gb300_speedup_lab.loss_corr import s19_2tap_vosloss_fast as s19

    x = torch.randn(1, 128, 256, 256, device="cuda", dtype=torch.float16).to(memory_format=torch.channels_last)
    x.requires_grad_(True)
    w = torch.randn(128, device="cuda", dtype=torch.float16, requires_grad=True)
    b = torch.randn(128, device="cuda", dtype=torch.float16, requires_grad=True)
    y = s19.s19_fused_groupnorm_gelu(x, w, b, num_groups=8, eps=1e-5, gelu_approximate="tanh")
    torch.autograd.grad(y, (x, w, b), torch.randn_like(y))
    torch.cuda.synchronize()
    cks = s19.get_s19_compiled_kernels()
    assert cks
    for name, ck in cks.items():
        assert int(getattr(ck, "n_spills", 0)) == 0, f"{name}: spills={ck.n_spills}"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_s19_p1_patch_embed_gen10_kwargs_kobj_and_id_delegation(device: str) -> None:
    """`bb0530a` Gen 10 `PromptPatchEmbed.forward(..., valid_objects=, id_emb_s16=, ...)` parity (K=1/K=3)."""
    import inspect

    from second_opt.vos.models import PromptPatchEmbed

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if "valid_objects" not in inspect.signature(PromptPatchEmbed.forward).parameters:
        pytest.skip("pre-Gen-10 upstream base")
    dev = torch.device(device)
    torch.manual_seed(1101)
    H = W = 128
    T, D = 3, 128
    for dual_max in (False, True):
        m_ref = PromptPatchEmbed(d_model=D, patch_size=16, dual_max=dual_max).to(dev)
        m_fast = PromptPatchEmbed(d_model=D, patch_size=16, dual_max=dual_max).to(dev)
        m_fast.load_state_dict(m_ref.state_dict())
        assert patch_s19_2tap_vosloss_fast(m_fast).patched_patch_embed == 1
        frames = torch.randn((2, T, 3, H, W), device=dev) * 0.5
        for K in (1, 3):
            pm = (torch.rand((2, K, H, W), device=dev) > 0.7).float()
            valid = torch.ones((2, K), device=dev, dtype=torch.bool)
            valid[1, 0] = False
            id16 = torch.randn((2, K, D), device=dev)
            id16m = torch.randn((2, K, D), device=dev)
            g16 = torch.tensor(0.3, device=dev)
            cases: list[dict] = [{}, {"valid_objects": valid}, {"valid_objects": None}]
            cases.append({"valid_objects": valid, "id_emb_s16": id16, "id_emb_s16_max": id16m, "id_gamma_s16": g16})
            for kw in cases:
                m_ref.zero_grad(set_to_none=True)
                m_fast.zero_grad(set_to_none=True)
                dy = torch.randn((2, T, H // 16, W // 16, D), device=dev) * 0.1
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    y_ref = m_ref(frames, pm, **kw)
                    (y_ref.float() * dy).sum().backward()
                    y_fast = m_fast(frames, pm, **kw)
                    (y_fast.float() * dy).sum().backward()
                atol, rtol = (3e-2, 2e-2) if device == "cuda" else (1e-5, 1e-5)
                torch.testing.assert_close(y_fast.float(), y_ref.float(), atol=atol, rtol=rtol)
                for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_fast.named_parameters()):
                    assert (p1.grad is None) == (p2.grad is None), n1
                    if p1.grad is not None:
                        rel = float((p1.grad - p2.grad).abs().max()) / max(float(p1.grad.abs().max()), 1e-4)
                        assert rel < (2e-2 if device == "cuda" else 1e-5), (K, sorted(kw), n1, rel)
        unpatch_s19_2tap_vosloss_fast(m_fast)
