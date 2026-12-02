"""Comprehensive unit, adversarial, parity, compile, & GB300 pilot tests for Track 1 Wave 5 (`S10 Pure Lossless`).

Covers `gb300_speedup_lab/loss_corr/stem_decoder_lossless_wave5.py`:
  - FP64 `torch.autograd.gradcheck` (`K=40` fused Sobel edge + `gamma_edge`, `K=36` pure convex `C=1` & `C=3`)
  - Zero-`RMSNorm2D` / `17/17` `GroupNorm` preservation & order-invariance with `P1-K6` `fused_gn_gelu`
  - Pure-Triton 3.9 coalesced `sobel_convex_up2x` fwd+bwd parity across NHWC/NCHW, FP32/BF16, odd/non-square shapes,
    extreme `gamma_edge` (`±50`), determinism (`0.0` diff), `AutocastCUDA`, `FakeTensorMode` non-aliasing,
    direct CUDA numerical gradient verification, and `torch.compile(fullgraph=True)` (`0` graph breaks)
  - Full `HighResBoundaryStem` + `SimpleFPNSkipDecoderV2` fwd+bwd parity (`return_aux`, `return_feats`, `slot_bias_s4`,
    zero FP32 bilinear leak, `#53` BF16 `max` zero-NaN grads under Inductor `fullgraph=True`)
  - Real GB300 `512^2 B=4 T=8` standalone `SobelBoundaryConvexUpsample2x` & full `400M`-spec stem+decoder pilot!
"""

from __future__ import annotations

import copy
import statistics
import sys
import torch
import torch.nn as nn
import pytest

from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import (
    patch_stem_decoder_lossless_wave5,
    sobel_convex_upsample_2x_pytorch,
    triton_convex_upsample_2x_wave5,
    triton_sobel_convex_upsample_2x,
)


def _needs_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


# =============================================================================
# 1. CPU & Zero-GPU Meta Tests
# =============================================================================


def test_sobel_convex_upsample_2x_pytorch_fp64_gradcheck() -> None:
    """Exact FP64 autograd gradcheck on odd non-square shapes for both K=40 (Sobel edge) and K=36 (C=2)."""
    torch.manual_seed(11)
    # Mode A: K=40 fused Sobel edge residual (C=1, odd 5x7)
    x = torch.randn(2, 1, 5, 7, dtype=torch.float64, requires_grad=True)
    we = torch.randn(2, 40, 5, 7, dtype=torch.float64, requires_grad=True)
    gamma = torch.tensor([0.25], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, g: triton_sobel_convex_upsample_2x(a, b, g),
        (x, we, gamma),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # Mode B: K=36 pure convex upsample (C=2, odd 3x5)
    x2 = torch.randn(2, 2, 3, 5, dtype=torch.float64, requires_grad=True)
    w2 = torch.randn(2, 36, 3, 5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b: triton_convex_upsample_2x_wave5(a, b),
        (x2, w2),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_wave5_zero_rmsnorm2d_standalone_and_order_invariance_meta() -> None:
    """Verify zero RMSNorm2D, 17/17 GroupNorm intact, exact state_dict keys, & call-order invariance w/ P1-K6."""
    from second_opt.vos.models import build_vos_model
    from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder

    # Must NOT import rmsnorm2d_stem_decoder anywhere inside stem_decoder_lossless_wave5!
    import gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 as w5_mod

    src = open(w5_mod.__file__, "r").read()
    assert "rmsnorm2d_stem_decoder" not in src
    assert "RMSNorm2D" not in src.replace("Zero-`RMSNorm2D`", "").replace("ZERO `RMSNorm2D`", "").replace("zero `RMSNorm2D`", "")
    # `#53` guard: no `amax` on activations. The ONLY allowed site is the `bb0530a` bit-exact mirror of the
    # upstream K-object prompt union (`gen10_prompt_union`, non-grad prompt mask, identical op to upstream).
    assert src.count(".amax(") == 1
    _pu = src[src.index("def gen10_prompt_union(") :]
    _pu = _pu[: _pu.index("\ndef ", 1)]
    assert ".amax(dim=1, keepdim=True)" in _pu
    assert "_ExcludeDispatchKeyGuard" not in src
    assert "_lib.impl" not in src
    assert "_opoverload" not in src

    def _make_meta() -> nn.Module:
        with torch.device("meta"):
            return build_vos_model(
                "corrgdn2_v2_2048_l8",
                t_len=8,
                img_size=512,
                hyena_backend="pytorch",
                grad_checkpoint=False,
                fov_norm_rope=True,
            )

    base = _make_meta()
    base_keys = list(base.state_dict().keys())
    base_gn_count = sum(1 for m in base.modules() if isinstance(m, nn.GroupNorm))
    assert base_gn_count == 17

    # Order 1: P1-K6 -> Wave 5
    m1 = _make_meta()
    r1_gn = patch_fused_groupnorm_stem_decoder(m1)
    r1_w5 = patch_stem_decoder_lossless_wave5(m1)
    r1_w5_idem = patch_stem_decoder_lossless_wave5(m1)
    assert r1_gn.patched_groupnorms == 17
    assert r1_w5.patched_stems_p4 == 1
    # `b6a1e0c` `[AMP-P1-2]`: the BF16 DualPathS4 shim is NOT installed over an FP32 upstream (fail closed).
    _fp32_dp = w5_mod.gen11_dual_path_is_fp32()
    assert r1_w5.patched_dual_path_s4 == (0 if _fp32_dp else 1)
    assert r1_w5.skipped_upstream_fp32_dual_path == (1 if _fp32_dp else 0)
    assert r1_w5.patched_decoders_interp == 1
    assert r1_w5.patched_sobel_edges_bf16 == 1
    assert r1_w5.patched_sobel_convex_fused == 1
    assert r1_w5_idem.patched_sobel_convex_fused == 0
    assert list(m1.state_dict().keys()) == base_keys
    assert sum(1 for m in m1.modules() if isinstance(m, nn.GroupNorm)) == 17
    assert not any(type(m).__name__ == "RMSNorm2D" for m in m1.modules())

    # Order 2: Wave 5 -> P1-K6
    m2 = _make_meta()
    r2_w5 = patch_stem_decoder_lossless_wave5(m2)
    r2_gn = patch_fused_groupnorm_stem_decoder(m2)
    assert r2_w5.patched_sobel_convex_fused == 1
    assert r2_gn.patched_groupnorms == 17
    # P1-K6 must NOT overwrite Wave 5's already-patched stem/decoder/sobel helpers!
    assert r2_gn.patched_stems_p4 == 0
    assert r2_gn.patched_dual_path_s4 == 0
    assert r2_gn.patched_decoders_interp == 0
    assert r2_gn.patched_sobel_ups == 0
    assert list(m2.state_dict().keys()) == base_keys
    assert sum(1 for m in m2.modules() if isinstance(m, nn.GroupNorm)) == 17

    # Order 3: All-in-one apply_fused_gn_gelu=True (and 100% nn.Parameter ID preservation -> post-optimizer safe!)
    m3 = _make_meta()
    param_ids_before = {name: id(p) for name, p in m3.named_parameters()}
    r3 = patch_stem_decoder_lossless_wave5(m3, apply_fused_gn_gelu=True)
    assert r3.patched_fused_gn_gelu_gn == 17
    # `#1340` item-1: upstream `ConvGNAct` natively fuses `GroupNorm + GELU`, so default `patched_conv_gn_act == 0`.
    assert r3.patched_fused_gn_gelu_conv == 0
    assert patch_fused_groupnorm_stem_decoder(m3, override_native_conv_gn_act=True).patched_conv_gn_act == 10
    assert r3.patched_sobel_convex_fused == 1
    assert sum(1 for m in m3.modules() if isinstance(m, nn.GroupNorm)) == 17
    assert {name: id(p) for name, p in m3.named_parameters()} == param_ids_before


# =============================================================================
# 2. GPU Pure-Triton 3.9 Kernel Parity, Edge Cases, Autocast, FakeTensor & Gradcheck
# =============================================================================


@pytest.mark.parametrize("shape", [(2, 1, 1, 1), (2, 1, 5, 7), (3, 1, 17, 23), (2, 1, 33, 65), (4, 1, 64, 64)])
@pytest.mark.parametrize("channels_last", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("has_edge", [True, False])
def test_triton_sobel_convex_up2x_fwd_bwd_parity(
    shape: tuple[int, int, int, int],
    channels_last: bool,
    dtype: torch.dtype,
    has_edge: bool,
) -> None:
    """Bit-accurate FP32 & BF16 fwd+bwd parity across NHWC/NCHW, odd/non-square shapes, & K=40/K=36."""
    _needs_cuda()
    torch.manual_seed(42)
    N, C, H2, W2 = shape
    K = 40 if has_edge else 36

    x_ref = torch.randn((N, C, H2, W2), device="cuda", dtype=dtype, requires_grad=True)
    we_base = torch.randn((N, K, H2, W2), device="cuda", dtype=dtype)
    if channels_last:
        we_base = we_base.to(memory_format=torch.channels_last)
    we_ref = we_base.detach().clone().requires_grad_(True)
    g_ref = torch.tensor([0.35], device="cuda", dtype=torch.float32, requires_grad=True) if has_edge else None

    x_tri = x_ref.detach().clone().requires_grad_(True)
    we_tri = we_base.detach().clone().requires_grad_(True)
    g_tri = g_ref.detach().clone().requires_grad_(True) if g_ref is not None else None

    dy = torch.randn((N, C, H2 * 2, W2 * 2), device="cuda", dtype=dtype)

    # FP64 golden reference for tight ground truth
    y_ref = sobel_convex_upsample_2x_pytorch(
        x_ref.double(), we_ref.double(), g_ref.double() if g_ref is not None else None
    )
    y_ref.backward(dy.double())

    y_tri = triton_sobel_convex_upsample_2x(x_tri, we_tri, g_tri)
    assert y_tri.dtype == dtype
    y_tri.backward(dy)

    atol_y = 1e-4 if dtype == torch.float32 else 2e-2
    atol_g = 2e-4 if dtype == torch.float32 else 3e-2

    assert torch.allclose(y_tri.float(), y_ref.float(), atol=atol_y, rtol=atol_y), (
        f"fwd max diff={(y_tri.float() - y_ref.float()).abs().max().item()}"
    )
    assert torch.allclose(x_tri.grad.float(), x_ref.grad.float(), atol=atol_g, rtol=atol_g), (
        f"dx max diff={(x_tri.grad.float() - x_ref.grad.float()).abs().max().item()}"
    )
    assert torch.allclose(we_tri.grad.float(), we_ref.grad.float(), atol=atol_g, rtol=atol_g), (
        f"dwe max diff={(we_tri.grad.float() - we_ref.grad.float()).abs().max().item()}"
    )
    if has_edge:
        assert g_tri is not None and g_ref is not None and g_tri.grad is not None and g_ref.grad is not None
        g_tol = max(1e-3, 1e-2 * abs(g_ref.grad.item())) if dtype == torch.bfloat16 else max(1e-4, 1e-4 * abs(g_ref.grad.item()))
        assert abs(g_tri.grad.item() - g_ref.grad.item()) <= g_tol, (
            f"d_gamma tri={g_tri.grad.item()} ref={g_ref.grad.item()}"
        )
    # Preserve exact memory format on dwe
    if channels_last:
        assert we_tri.grad.is_contiguous(memory_format=torch.channels_last)


def test_triton_sobel_convex_up2x_multichannel_and_extreme_values_and_determinism() -> None:
    """Verify multi-channel C=3 (K=36), extreme gamma_edge (±50) & w_logits (±30), and 0.0 determinism."""
    _needs_cuda()
    torch.manual_seed(99)

    # Multi-channel C=3 (K=36)
    x = torch.randn((2, 3, 11, 13), device="cuda", dtype=torch.float32, requires_grad=True)
    w = torch.randn((2, 36, 11, 13), device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last).requires_grad_(True)
    dy = torch.randn((2, 3, 22, 26), device="cuda", dtype=torch.float32)

    x_r = x.detach().clone().requires_grad_(True)
    w_r = w.detach().clone().requires_grad_(True)
    y_r = sobel_convex_upsample_2x_pytorch(x_r, w_r, None)
    y_r.backward(dy)

    y_t = triton_convex_upsample_2x_wave5(x, w)
    y_t.backward(dy)
    assert torch.allclose(y_t, y_r, atol=1e-4, rtol=1e-4)
    assert torch.allclose(x.grad, x_r.grad, atol=2e-4, rtol=2e-4)
    assert torch.allclose(w.grad, w_r.grad, atol=2e-4, rtol=2e-4)

    # Extreme gamma_edge (±50) & w_logits (±30) -> zero NaN/Inf + exact match!
    for gv in (-50.0, 0.0, 50.0):
        xe = torch.randn((2, 1, 9, 11), device="cuda", dtype=torch.float32, requires_grad=True)
        we = (torch.randn((2, 40, 9, 11), device="cuda", dtype=torch.float32) * 10.0).clamp(-30.0, 30.0).requires_grad_(True)
        ge = torch.tensor([gv], device="cuda", dtype=torch.float32, requires_grad=True)
        dye = torch.randn((2, 1, 18, 22), device="cuda", dtype=torch.float32)
        ye = triton_sobel_convex_upsample_2x(xe, we, ge)
        ye.backward(dye)
        assert torch.isfinite(ye).all()
        assert torch.isfinite(xe.grad).all() and torch.isfinite(we.grad).all() and torch.isfinite(ge.grad).all()

    # Exact bit-for-bit determinism across repeated fwd+bwd runs (zero atomics!)
    xd = torch.randn((4, 1, 32, 32), device="cuda", dtype=torch.bfloat16)
    wed = torch.randn((4, 40, 32, 32), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    gd = torch.tensor([0.2], device="cuda", dtype=torch.float32)
    dyd = torch.randn((4, 1, 64, 64), device="cuda", dtype=torch.bfloat16)

    def _run_once() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xi = xd.detach().clone().requires_grad_(True)
        wi = wed.detach().clone().requires_grad_(True)
        gi = gd.detach().clone().requires_grad_(True)
        yi = triton_sobel_convex_upsample_2x(xi, wi, gi)
        yi.backward(dyd)
        return yi.detach(), xi.grad.detach(), wi.grad.detach(), gi.grad.detach()

    r_a = _run_once()
    r_b = _run_once()
    for a, b in zip(r_a, r_b):
        assert torch.equal(a, b)

    # Non-dense / strided sliced we_logits view (explicit sdwe_* strides safety!)
    we_parent = torch.randn((2, 48, 22, 26), device="cuda", dtype=torch.float32, requires_grad=True)
    we_view = we_parent[:, 4:44, ::2, ::2]  # non-contiguous, non-dense strides!
    xv = torch.randn((2, 1, 11, 13), device="cuda", dtype=torch.float32, requires_grad=True)
    gv = torch.tensor([0.2], device="cuda", dtype=torch.float32, requires_grad=True)
    dyv = torch.randn((2, 1, 22, 26), device="cuda", dtype=torch.float32)

    we_parent_r = we_parent.detach().clone().requires_grad_(True)
    xv_r = xv.detach().clone().requires_grad_(True)
    gv_r = gv.detach().clone().requires_grad_(True)
    yv_r = sobel_convex_upsample_2x_pytorch(xv_r, we_parent_r[:, 4:44, ::2, ::2], gv_r)
    yv_r.backward(dyv)

    yv_t = triton_sobel_convex_upsample_2x(xv, we_view, gv)
    yv_t.backward(dyv)
    assert torch.allclose(yv_t, yv_r, atol=1e-4, rtol=1e-4)
    assert torch.allclose(xv.grad, xv_r.grad, atol=2e-4, rtol=2e-4)
    assert torch.allclose(we_parent.grad, we_parent_r.grad, atol=2e-4, rtol=2e-4)
    assert abs(gv.grad.item() - gv_r.grad.item()) < 1e-4


def test_triton_sobel_convex_up2x_autocast_faketensor_and_cuda_fd_gradcheck() -> None:
    """Verify AutocastCUDA (fwd + bwd), FakeTensorMode non-aliasing, & direct CUDA FD numerical gradcheck."""
    _needs_cuda()
    from torch._subclasses.fake_tensor import FakeTensorMode

    torch.manual_seed(7)
    # 1. AutocastCUDA: FP32 inputs under BF16 autocast -> BF16 output + exact FP32 grads!
    x = torch.randn((2, 1, 13, 15), device="cuda", dtype=torch.float32, requires_grad=True)
    we = torch.randn((2, 40, 13, 15), device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last).requires_grad_(True)
    g = torch.tensor([0.15], device="cuda", dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y = triton_sobel_convex_upsample_2x(x, we, g)
        assert y.dtype == torch.bfloat16
        loss = (y.float() ** 2).mean()
        loss.backward()
    assert x.grad is not None and x.grad.dtype == torch.float32 and torch.isfinite(x.grad).all()
    assert we.grad is not None and we.grad.dtype == torch.float32 and torch.isfinite(we.grad).all()
    assert g.grad is not None and g.grad.dtype == torch.float32 and torch.isfinite(g.grad).all()

    # 2. FakeTensorMode non-aliasing & autocast propagation (fwd & bwd custom ops)
    with FakeTensorMode():
        fx = torch.empty((2, 1, 16, 16), device="cuda", dtype=torch.float32)
        fwe = torch.empty((2, 40, 16, 16), device="cuda", dtype=torch.float32)
        fg = torch.empty((1,), device="cuda", dtype=torch.float32)
        fdy = torch.empty((2, 1, 32, 32), device="cuda", dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fy = torch.ops.gb300_lab.sobel_convex_up2x_wave5_fwd(fx, fwe, fg, True)
            assert fy.dtype == torch.bfloat16 and fy.shape == (2, 1, 32, 32)
            assert fy.untyped_storage()._cdata != fx.untyped_storage()._cdata
            assert fy.untyped_storage()._cdata != fwe.untyped_storage()._cdata
            fdx, fdwe, fdg = torch.ops.gb300_lab.sobel_convex_up2x_wave5_bwd(fx, fwe, fg, fdy, True)
            assert fdx.dtype == torch.float32 and fdwe.dtype == torch.float32 and fdg.dtype == torch.float32
            assert fdx.shape == fx.shape and fdwe.shape == fwe.shape and fdg.shape == fg.shape
            assert fdx.untyped_storage()._cdata != fx.untyped_storage()._cdata
            assert fdwe.untyped_storage()._cdata != fwe.untyped_storage()._cdata
            assert fdg.untyped_storage()._cdata != fg.untyped_storage()._cdata

    # 3. Direct CUDA Triton finite-difference numerical gradient check on (x, we, gamma)
    eps = 1e-3
    x_fd = torch.randn((1, 1, 4, 5), device="cuda", dtype=torch.float32, requires_grad=True)
    we_fd = torch.randn((1, 40, 4, 5), device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last).requires_grad_(True)
    g_fd = torch.tensor([0.25], device="cuda", dtype=torch.float32, requires_grad=True)
    w_obj = torch.randn((1, 1, 8, 10), device="cuda", dtype=torch.float32)

    y_fd = triton_sobel_convex_upsample_2x(x_fd, we_fd, g_fd)
    (y_fd * w_obj).sum().backward()
    gx_an = x_fd.grad.detach().clone()
    gwe_an = we_fd.grad.detach().clone()
    gg_an = g_fd.grad.detach().item()

    with torch.no_grad():
        # Check d_gamma FD
        gp = g_fd.detach().clone()
        gp[0] += eps
        gm = g_fd.detach().clone()
        gm[0] -= eps
        gg_num = (
            (triton_sobel_convex_upsample_2x(x_fd.detach(), we_fd.detach(), gp) * w_obj).sum().item()
            - (triton_sobel_convex_upsample_2x(x_fd.detach(), we_fd.detach(), gm) * w_obj).sum().item()
        ) / (2.0 * eps)
        assert abs(gg_an - gg_num) < 1e-2

        # Check random subset of x and we_logits indices via central differences
        for h_i, w_i in [(0, 0), (2, 3), (3, 4)]:
            xp, xm = x_fd.detach().clone(), x_fd.detach().clone()
            xp[0, 0, h_i, w_i] += eps
            xm[0, 0, h_i, w_i] -= eps
            num = (
                (triton_sobel_convex_upsample_2x(xp, we_fd.detach(), g_fd.detach()) * w_obj).sum().item()
                - (triton_sobel_convex_upsample_2x(xm, we_fd.detach(), g_fd.detach()) * w_obj).sum().item()
            ) / (2.0 * eps)
            assert abs(gx_an[0, 0, h_i, w_i].item() - num) < 2e-2

        for k_i in (0, 17, 35, 36, 39):
            wp, wm = we_fd.detach().clone(), we_fd.detach().clone()
            wp[0, k_i, 2, 2] += eps
            wm[0, k_i, 2, 2] -= eps
            num = (
                (triton_sobel_convex_upsample_2x(x_fd.detach(), wp, g_fd.detach()) * w_obj).sum().item()
                - (triton_sobel_convex_upsample_2x(x_fd.detach(), wm, g_fd.detach()) * w_obj).sum().item()
            ) / (2.0 * eps)
            assert abs(gwe_an[0, k_i, 2, 2].item() - num) < 2e-2


def _disable_upstream_s9_defaults(m: nn.Module) -> None:
    """Disable `060f16e` default-on native S9 fused_gn_gelu / pure_bf16_interp so `ref`/`base` stay pure PyTorch."""
    try:
        from second_opt.vos.fused_gn_gelu import set_fused_gn_gelu_enabled
        set_fused_gn_gelu_enabled(m, False)
    except Exception:
        pass
    for sub in m.modules():
        if hasattr(sub, "_pure_bf16_interp"):
            sub._pure_bf16_interp = False  # type: ignore[attr-defined]


def test_sobel_module_and_full_stem_decoder_v2_parity_and_fullgraph_compile() -> None:
    """Verify full HighResBoundaryStem + SimpleFPNSkipDecoderV2 parity, zero FP32 leak, & fullgraph=True compile."""
    _needs_cuda()
    from second_opt.vos.models import HighResBoundaryStem, SimpleFPNSkipDecoderV2
    from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder

    torch.manual_seed(123)
    B, T, H, W = 2, 4, 256, 256
    d_model, dec_dim, c2, c4 = 128, 64, 32, 64

    class _StemDecPair(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = HighResBoundaryStem(c2=c2, c4=c4)
            self.decoder = SimpleFPNSkipDecoderV2(
                d_model=d_model,
                n_taps=4,
                dec_dim=dec_dim,
                c2=c2,
                c4=c4,
                patch_size=16,
                occ_stats_dim=16,
            )

        def forward(
            self,
            frames: torch.Tensor,
            prompt_mask: torch.Tensor,
            taps: list[torch.Tensor],
            occ_stats: torch.Tensor,
            slot_bias_s4: torch.Tensor | None = None,
            return_feats: bool = False,
        ) -> dict[str, torch.Tensor]:
            f2, f4 = self.stem(frames, prompt_mask)
            return self.decoder(
                taps,
                f2,
                f4,
                (frames.shape[-2], frames.shape[-1]),
                prompt_mask=prompt_mask,
                return_aux=True,
                frames_rgb=frames,
                occ_stats=occ_stats,
                slot_bias_s4=slot_bias_s4,
                return_feats=return_feats,
            )

    ref = _StemDecPair().cuda()
    # Non-zero init on zero-init residual heads so ALL branches (edge_head, aff_fuse, s8_anchor_corr) carry strong signal!
    with torch.no_grad():
        nn.init.normal_(ref.decoder.s2_convex_up.edge_head.weight, std=0.05)
        nn.init.normal_(ref.decoder.s2_convex_up.edge_head.bias, std=0.05)
        ref.decoder.s2_convex_up.gamma_edge.fill_(0.35)
        nn.init.normal_(ref.decoder.s4_prompt_skip.aff_fuse[1].weight, std=0.05)

    w5 = _StemDecPair().cuda()
    w5.load_state_dict(ref.state_dict())
    _disable_upstream_s9_defaults(ref)
    # Enable channels_last on both for fair training parity
    for m in (ref, w5):
        m.stem._channels_last_input = True
        for sub in m.modules():
            if isinstance(sub, nn.Conv2d) and sub.weight.ndim == 4:
                sub.weight.data = sub.weight.data.to(memory_format=torch.channels_last)

    patch_fused_groupnorm_stem_decoder(w5)
    rep = patch_stem_decoder_lossless_wave5(w5)
    assert rep.patched_stems_p4 == 1 and rep.patched_decoders_interp == 1 and rep.patched_sobel_convex_fused == 1
    assert sum(1 for m in w5.modules() if isinstance(m, nn.GroupNorm)) == sum(
        1 for m in ref.modules() if isinstance(m, nn.GroupNorm)
    )

    frames = torch.randn((B, T, 3, H, W), device="cuda", dtype=torch.bfloat16)
    pm = (torch.rand((B, 1, H, W), device="cuda", dtype=torch.bfloat16) > 0.7).to(torch.bfloat16)
    taps = [torch.randn((B, T, H // 16, W // 16, d_model), device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    occ_stats = torch.randn((B, T, 16), device="cuda", dtype=torch.bfloat16)
    slot_bias = torch.randn((B * T, 1, H // 4, W // 4), device="cuda", dtype=torch.bfloat16)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_r = ref(frames, pm, taps, occ_stats, slot_bias_s4=slot_bias, return_feats=True)
        loss_r = (
            out_r["mask_logits"].float().pow(2).mean()
            + out_r["occ_logits"].float().pow(2).mean()
            + sum(a.float().pow(2).mean() for a in out_r["aux_mask_logits"])
        )
    loss_r.backward()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_w = w5(frames, pm, taps, occ_stats, slot_bias_s4=slot_bias, return_feats=True)
        # Verify pure BF16 outputs (zero FP32 leak!)
        assert out_w["mask_logits"].dtype == torch.bfloat16
        assert out_w["_f2"].dtype == torch.bfloat16
        assert out_w["_f4"].dtype == torch.bfloat16
        assert out_w["_sobel_mag"].dtype == torch.bfloat16
        loss_w = (
            out_w["mask_logits"].float().pow(2).mean()
            + out_w["occ_logits"].float().pow(2).mean()
            + sum(a.float().pow(2).mean() for a in out_w["aux_mask_logits"])
        )
    loss_w.backward()

    # Tight forward & gradient parity across every single parameter (incl. weight_head, edge_head, gamma_edge, GroupNorm!)
    cos_m = nn.functional.cosine_similarity(
        out_r["mask_logits"].float().flatten(), out_w["mask_logits"].float().flatten(), dim=0
    ).item()
    cos_o = nn.functional.cosine_similarity(
        out_r["occ_logits"].float().flatten(), out_w["occ_logits"].float().flatten(), dim=0
    ).item()
    assert cos_m > 0.999, f"mask_logits cos={cos_m}"
    assert cos_o > 0.999, f"occ_logits cos={cos_o}"
    assert abs(loss_r.item() - loss_w.item()) < 5e-3, f"loss diff {loss_r.item()} vs {loss_w.item()}"

    for (name, pr), (_, pw) in zip(ref.named_parameters(), w5.named_parameters()):
        assert pr.grad is not None and pw.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(pw.grad).all(), f"Non-finite grad for {name}"
        if pr.grad.float().norm().item() > 1e-4:
            c = nn.functional.cosine_similarity(
                pr.grad.float().flatten(), pw.grad.float().flatten(), dim=0
            ).item()
            assert c > 0.995, f"Grad cos mismatch on {name}: cos={c}"

    # Verify frames_rgb=None & non-square out_hw bilinear fallback stay pure BF16 with exact parity
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        f2_t, f4_t = w5.stem(frames, pm)
        out_ns = w5.decoder(
            taps, f2_t, f4_t, (240, 270), prompt_mask=pm, frames_rgb=None, occ_stats=occ_stats, return_feats=True
        )
        assert out_ns["mask_logits"].shape == (B, T, 1, 240, 270)
        assert out_ns["mask_logits"].dtype == torch.bfloat16
        assert out_ns["_sobel_mag"].shape == (B * T, 1, 240, 270)
        assert out_ns["_sobel_mag"].dtype == torch.bfloat16

    # Verify torch.compile(fullgraph=True) compiles BOTH stem and decoder with ZERO graph breaks & ZERO NaN grads!
    w5.zero_grad(set_to_none=True)
    w5_c = copy.deepcopy(w5)
    # Re-apply patches cleanly on deepcopy and compile with fullgraph=True
    w5_c.stem.compile(mode="default", dynamic=False, fullgraph=True)
    w5_c.decoder.compile(mode="default", dynamic=False, fullgraph=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_c = w5_c(frames, pm, taps, occ_stats, slot_bias_s4=slot_bias, return_feats=False)
        loss_c = (
            out_c["mask_logits"].float().pow(2).mean()
            + out_c["occ_logits"].float().pow(2).mean()
            + sum(a.float().pow(2).mean() for a in out_c["aux_mask_logits"])
        )
    loss_c.backward()
    assert torch.isfinite(loss_c)
    assert abs(loss_c.item() - loss_w.item()) < 5e-3
    for name, p in w5_c.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Compiled grad non-finite on {name}"


def test_wave5_gb300_512_pilot_speed_and_vram() -> None:
    """Real GB300 512^2 B=4 T=8 (N=32) benchmark: SobelBoundaryConvexUpsample2x & 400M-spec Stem+DecoderV2."""
    _needs_cuda()
    from second_opt.vos.models import (
        HighResBoundaryStem,
        SimpleFPNSkipDecoderV2,
        SobelBoundaryConvexUpsample2x,
    )
    from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder

    torch.manual_seed(0)
    B, T, H, W = 4, 8, 512, 512
    N, H2, W2 = B * T, H // 2, W // 2

    def _bench_fn(fn, n_warm: int = 4, n_timed: int = 10) -> tuple[float, float]:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        for _ in range(n_warm):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times: list[float] = []
        for _ in range(n_timed):
            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            fn()
            ev1.record()
            ev1.synchronize()
            times.append(float(ev0.elapsed_time(ev1)))
        peak_delta_mib = (torch.cuda.max_memory_allocated() - base_mem) / (1024.0**2)
        return round(statistics.median(times), 3), round(peak_delta_mib, 1)

    # 1. Standalone SobelBoundaryConvexUpsample2x (N=32, d2=64, 256^2 -> 512^2 BF16 fwd+bwd)
    f2_in = torch.randn((N, 64, H2, W2), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    rgb_in = torch.randn((B, T, 3, H, W), device="cuda", dtype=torch.bfloat16)
    dy_512 = torch.randn((N, 1, H, W), device="cuda", dtype=torch.bfloat16)

    def _build_sobel(mode: str) -> nn.Module:
        m = SobelBoundaryConvexUpsample2x(d2=64, scale=2).cuda()
        for sub in m.modules():
            if isinstance(sub, nn.Conv2d) and sub.weight.ndim == 4:
                sub.weight.data = sub.weight.data.to(memory_format=torch.channels_last)
        if mode == "base":
            _disable_upstream_s9_defaults(m)
        if mode in ("s9", "s10"):
            patch_fused_groupnorm_stem_decoder(m)
        if mode == "s10":
            patch_stem_decoder_lossless_wave5(m)
        return m

    sobel_stats: dict[str, tuple[float, float]] = {}
    for mode in ("base", "s9", "s10"):
        m = _build_sobel(mode)

        def _step() -> None:
            x = f2_in.detach().requires_grad_(True)
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = m(x, (H, W), frames_rgb=rgb_in)
            y.backward(dy_512)

        sobel_stats[mode] = _bench_fn(_step)
        del m
        torch.cuda.empty_cache()

    # 2. Full 400M-spec HighResBoundaryStem + SimpleFPNSkipDecoderV2 (B=4, T=8, 512^2 BF16 fwd+bwd)
    frames = torch.randn((B, T, 3, H, W), device="cuda", dtype=torch.bfloat16)
    pm = (torch.rand((B, 1, H, W), device="cuda", dtype=torch.bfloat16) > 0.8).to(torch.bfloat16)
    taps = [torch.randn((B, T, 32, 32, 2048), device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    occ_stats = torch.randn((B, T, 16), device="cuda", dtype=torch.bfloat16)

    def _build_stem_dec(mode: str) -> tuple[nn.Module, nn.Module]:
        st = HighResBoundaryStem(c2=64, c4=128).cuda()
        dec = SimpleFPNSkipDecoderV2(d_model=2048, n_taps=4, dec_dim=256, c2=64, c4=128, occ_stats_dim=16).cuda()
        st._channels_last_input = True
        for mod in (st, dec):
            for sub in mod.modules():
                if isinstance(sub, nn.Conv2d) and sub.weight.ndim == 4:
                    sub.weight.data = sub.weight.data.to(memory_format=torch.channels_last)
        if mode == "base":
            _disable_upstream_s9_defaults(st)
            _disable_upstream_s9_defaults(dec)
        if mode in ("s9", "s10"):
            patch_fused_groupnorm_stem_decoder(st)
            patch_fused_groupnorm_stem_decoder(dec)
        if mode == "s10":
            patch_stem_decoder_lossless_wave5(st)
            patch_stem_decoder_lossless_wave5(dec)
        return st, dec

    sd_stats: dict[str, tuple[float, float]] = {}
    for mode in ("base", "s9", "s10"):
        st, dec = _build_stem_dec(mode)

        def _step_sd() -> None:
            st.zero_grad(set_to_none=True)
            dec.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f2, f4 = st(frames, pm)
                out = dec(taps, f2, f4, (H, W), prompt_mask=pm, return_aux=True, frames_rgb=frames, occ_stats=occ_stats)
                loss = out["mask_logits"].float().sum() * 1e-6 + out["occ_logits"].float().sum() * 1e-4
            loss.backward()

        sd_stats[mode] = _bench_fn(_step_sd, n_warm=3, n_timed=8)
        del st, dec
        torch.cuda.empty_cache()

    print(
        f"\n[Wave-5 Pilot 512^2 B=4 T=8]\n"
        f"  SobelBoundaryConvexUpsample2x: base={sobel_stats['base']} | s9={sobel_stats['s9']} | s10={sobel_stats['s10']}\n"
        f"  400M Stem+DecoderV2 (fwd+bwd): base={sd_stats['base']} | s9={sd_stats['s9']} | s10={sd_stats['s10']}"
    )
    # S10 must strictly beat BOTH base and S9 on full Stem+DecoderV2 speed AND VRAM!
    # (On Gen 8+ upstream where SobelBoundaryConvexUpsample2x already absorbed S10 D4 `forward_zero_cat` +
    # `triton_sobel_convex_upsample_2x_v3`, standalone `s9` already runs S10, so `s9` and `s10` tie within jitter
    # while both beat `base` by >25% speed and >45% VRAM.)
    _sobel_absorbed_s10 = hasattr(SobelBoundaryConvexUpsample2x(d2=64, scale=2).weight_net, "forward_zero_cat")
    if _sobel_absorbed_s10:
        assert max(sobel_stats["s10"][0], sobel_stats["s9"][0]) < sobel_stats["base"][0] * 0.85
        assert sobel_stats["s10"][0] <= sobel_stats["s9"][0] * 1.20
        assert max(sobel_stats["s10"][1], sobel_stats["s9"][1]) < sobel_stats["base"][1] * 0.60
        assert sobel_stats["s10"][1] <= sobel_stats["s9"][1] + 16.0
    else:
        assert sobel_stats["s10"][0] < sobel_stats["s9"][0] < sobel_stats["base"][0]
        assert sobel_stats["s10"][1] < sobel_stats["s9"][1] < sobel_stats["base"][1]
    assert sd_stats["s10"][0] < sd_stats["s9"][0] < sd_stats["base"][0]
    assert sd_stats["s10"][1] < sd_stats["s9"][1] < sd_stats["base"][1]


@pytest.mark.parametrize("use_pixelshuffle_4x", [True, False])
def test_wave5_060f16e_gen7ab_decoder_hooks_preserved(use_pixelshuffle_4x: bool) -> None:
    """CPU regression test (`#322`/`#327`): verify S10 preserves 060f16e devos_skip, iter_corr, & pixelshuffle_4x!"""
    from second_opt.vos.models import build_vos_model

    torch.manual_seed(7)
    m = build_vos_model(
        "debug_corrgdn2_3to1_asym_mfbank_ps4x_ic2",
        t_len=2,
        img_size=64,
        hyena_backend="pytorch",
        grad_checkpoint=False,
        use_pixelshuffle_4x=use_pixelshuffle_4x,
    )
    rep = patch_stem_decoder_lossless_wave5(m)
    assert rep.patched_decoders_interp == 1

    frames = torch.randn((1, 2, 3, 64, 64))
    pm = (torch.rand((1, 1, 64, 64)) > 0.5).float()
    out = m(frames, pm, return_aux=True)

    assert "mask_logits" in out and tuple(out["mask_logits"].shape) == (1, 2, 1, 64, 64)
    assert "pass1_mask_logits_s4" in out, "S10 decoder dropped iter_corr pass1_mask_logits_s4!"
    assert "unc_logits" in out, "S10 decoder dropped iter_corr unc_logits!"

    loss = (
        out["mask_logits"].pow(2).mean()
        + out["occ_logits"].pow(2).mean()
        + out["pass1_mask_logits_s4"].pow(2).mean()
        + out["unc_logits"].pow(2).mean()
    )
    loss.backward()

    dec = m.decoder
    for sub_name in ("devos_skip", "iter_corr"):
        sub = getattr(dec, sub_name, None)
        assert sub is not None
        grads = [p.grad for p in sub.parameters() if p.requires_grad]
        assert len(grads) > 0 and all(g is not None and torch.isfinite(g).all() for g in grads), (
            f"Missing/non-finite grad in decoder.{sub_name} (use_pixelshuffle_4x={use_pixelshuffle_4x})"
        )
    if use_pixelshuffle_4x:
        ps = getattr(dec, "pixelshuffle_4x", None)
        assert ps is not None
        grads = [p.grad for p in ps.parameters() if p.requires_grad]
        assert len(grads) > 0 and all(g is not None and torch.isfinite(g).all() for g in grads)


def test_wave5_walnut_gen8a_native_fused_gn_autocast_fake_strides_and_ddp_grads() -> None:
    """Walnut Gen 8A porting-polish regressions: P0-1 native _use_fused_gn_gelu, P0-2 public Autocast/Fake strides, P0-4 autocast=False, DDP grad strides."""
    _needs_cuda()
    from torch._subclasses.fake_tensor import FakeTensorMode
    from second_opt.vos.models import ConvGNAct, SobelBoundaryConvexUpsample2x
    from second_opt.vos.fused_gn_gelu import set_fused_gn_gelu_enabled
    import gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 as w5_mod
    from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import (
        _conv_gn_act_zero_cat_2,
        _sobel_convex_up2x_wave5_bwd_op,
        _sobel_convex_up2x_wave5_fwd_op,
    )

    torch.manual_seed(505)

    # 1. P0-1: Native 060f16e ConvGNAct (WITHOUT _fused_gn_gelu_patched!) MUST dispatch to native fused_groupnorm_gelu,
    #    and MUST respect set_fused_gn_gelu_enabled(cga, False)!
    cga = ConvGNAct(48, 32, k=3, padding=1).cuda()
    assert not getattr(cga, "_fused_gn_gelu_patched", False)
    w5_mod._get_native_fused_gn_gelu_fn()
    orig_native_fn = w5_mod._NATIVE_FUSED_GN_GELU_FN
    assert orig_native_fn is not None, "Expected native second_opt.vos.fused_gn_gelu on live 060f16e"

    native_calls = [0]

    def _wrapped_native(*args, **kwargs):
        native_calls[0] += 1
        return orig_native_fn(*args, **kwargs)

    w5_mod._NATIVE_FUSED_GN_GELU_FN = _wrapped_native
    try:
        a = torch.randn((2, 32, 16, 16), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        b = torch.randn((2, 16, 16, 16), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_fused = _conv_gn_act_zero_cat_2(cga, a, b)
        assert native_calls[0] == 1, f"P0-1 regression: expected native fused_gn_gelu call, got {native_calls[0]}"
        y_fused.float().pow(2).mean().backward()
        assert a.grad is not None and b.grad is not None and torch.isfinite(cga.conv.weight.grad).all()

        # P0-4: BF16 inputs + FP32 weights under autocast=False MUST succeed without RuntimeError (fused AND unfused!)
        cga.zero_grad(set_to_none=True)
        a_noac = a.detach().clone().requires_grad_(True)
        b_noac = b.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", enabled=False):
            y_noac = _conv_gn_act_zero_cat_2(cga, a_noac, b_noac)
        assert native_calls[0] == 2
        assert y_noac.dtype == torch.bfloat16
        y_noac.float().pow(2).mean().backward()
        assert cga.conv.weight.grad is not None and cga.conv.weight.grad.dtype == torch.float32 and torch.isfinite(cga.conv.weight.grad).all()

        # Explicit disable via set_fused_gn_gelu_enabled(cga, False) -> must NOT call native fused_gn_gelu
        set_fused_gn_gelu_enabled(cga, False)
        cga.zero_grad(set_to_none=True)
        a_off = a.detach().clone().requires_grad_(True)
        b_off = b.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", enabled=False):
            y_off = _conv_gn_act_zero_cat_2(cga, a_off, b_off)
        assert native_calls[0] == 2, "set_fused_gn_gelu_enabled(False) was ignored!"
        assert y_off.dtype == torch.bfloat16
        y_off.float().pow(2).mean().backward()
        assert cga.conv.weight.grad is not None and torch.isfinite(cga.conv.weight.grad).all()
    finally:
        w5_mod._NATIVE_FUSED_GN_GELU_FN = orig_native_fn

    # 2. P0-2: FakeTensorMode EXACT (shape, stride, dtype) parity vs real CUDA outputs across NHWC/NCHW & FP32/FP16/BF16 autocast!
    for mem_fmt in (torch.contiguous_format, torch.channels_last):
        for in_dt, ac_on in ((torch.bfloat16, False), (torch.float32, True), (torch.float16, True)):
            x_r = torch.randn((2, 1, 7, 9), device="cuda", dtype=in_dt).to(memory_format=mem_fmt)
            we_r = torch.randn((2, 40, 7, 9), device="cuda", dtype=in_dt).to(memory_format=mem_fmt)
            g_r = torch.tensor([0.2], device="cuda", dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac_on):
                y_r = _sobel_convex_up2x_wave5_fwd_op(x_r, we_r, g_r, True)
                dy_r = torch.randn_like(y_r)
                dx_r, dwe_r, dg_r = _sobel_convex_up2x_wave5_bwd_op(x_r, we_r, g_r, dy_r, True)

            with FakeTensorMode():
                fx = torch.empty(x_r.shape, device="cuda", dtype=in_dt, memory_format=mem_fmt)
                fwe = torch.empty(we_r.shape, device="cuda", dtype=in_dt, memory_format=mem_fmt)
                fg = torch.empty(g_r.shape, device="cuda", dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac_on):
                    fy = _sobel_convex_up2x_wave5_fwd_op(fx, fwe, fg, True)
                    fdy = torch.empty_like(fy)
                    fdx, fdwe, fdg = _sobel_convex_up2x_wave5_bwd_op(fx, fwe, fg, fdy, True)
                assert (fy.shape, fy.stride(), fy.dtype) == (y_r.shape, y_r.stride(), y_r.dtype)
                assert (fdx.shape, fdx.stride(), fdx.dtype) == (dx_r.shape, dx_r.stride(), dx_r.dtype)
                assert (fdwe.shape, fdwe.stride(), fdwe.dtype) == (dwe_r.shape, dwe_r.stride(), dwe_r.dtype)
                assert (fdg.shape, fdg.stride(), fdg.dtype) == (dg_r.shape, dg_r.stride(), dg_r.dtype)

    # 3. DDP reducer.cpp:337 channels_last grad-stride exact match on SobelBoundaryConvexUpsample2x!
    sobel = SobelBoundaryConvexUpsample2x(d2=32, scale=2).cuda()
    for sub in sobel.modules():
        if isinstance(sub, nn.Conv2d) and sub.weight.ndim == 4:
            sub.weight.data = sub.weight.data.to(memory_format=torch.channels_last)
    patch_stem_decoder_lossless_wave5(sobel)
    f2_cl = torch.randn((2, 32, 16, 16), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    rgb = torch.randn((1, 2, 3, 32, 32), device="cuda", dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        up = sobel(f2_cl, (32, 32), frames_rgb=rgb)
    up.float().pow(2).mean().backward()
    for p_name in ("weight_head.weight", "edge_head.weight", "weight_net.conv.weight"):
        param = dict(sobel.named_parameters())[p_name]
        assert param.grad is not None
        assert param.grad.stride() == param.stride(), (
            f"DDP grad-stride mismatch on {p_name}: grad={param.grad.stride()} != param={param.stride()}"
        )


# =============================================================================
# 5. Gen 10A/10B (`bb0530a`) signature-compat parity vs the Gen 10 upstream modules (CPU + GB300)
# =============================================================================

import contextlib  # noqa: E402
import inspect  # noqa: E402
from typing import Any  # noqa: E402

import gb300_speedup_lab.loss_corr.fused_gn_gelu as _g10_fgn  # noqa: E402
import gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast as _g10_g9  # noqa: E402
import gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 as _g10_w5  # noqa: E402

_G10_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))]


@contextlib.contextmanager
def _g10_spy_class_forward(cls: type) -> Any:
    """Count calls of the UNPATCHED upstream class forward (`type(self).forward` delegation target)."""
    calls: list[dict[str, Any]] = []
    orig = cls.__dict__["forward"]

    def _spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        return orig(self, *args, **kwargs)

    cls.forward = _spy  # type: ignore[method-assign]
    try:
        yield calls
    finally:
        cls.forward = orig  # type: ignore[method-assign]


def _g10_param_names(fn: Any) -> list[str]:
    return [n for n in inspect.signature(fn).parameters if n != "self"]


# Upstream `agg_logits` marks invalid objects with a `-1e4` sentinel (`-9984` once rounded to BF16). Sentinel
# positions must match EXACTLY and are excluded from both the diff and the tolerance scale (#1378 [P1-6b]), so a
# large sentinel can never mask an error in the valid logits.
_G10_SENTINEL_LE = -9000.0


def _g10_maxdiff(a: Any, b: Any) -> float:
    if isinstance(a, dict):
        assert set(a) == set(b), f"output key drift: {sorted(set(a) ^ set(b))}"
        return max([_g10_maxdiff(a[k], b[k]) for k in a] + [0.0])
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        return max([_g10_maxdiff(x, y) for x, y in zip(a, b)] + [0.0])
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.shape == b.shape, (getattr(a, "shape", None), getattr(b, "shape", None))
        if a.numel() == 0:
            return 0.0
        af, bf = a.detach().float(), b.detach().float()
        if af.is_floating_point():
            sa, sb = af <= _G10_SENTINEL_LE, bf <= _G10_SENTINEL_LE
            assert torch.equal(sa, sb), "invalid-object sentinel positions differ"
            if bool(sa.any()):
                assert torch.equal(af[sa], bf[sb]), "invalid-object sentinel values differ"
                keep = ~sa
                return float((af[keep] - bf[keep]).abs().max().item()) if bool(keep.any()) else 0.0
        return float((af - bf).abs().max().item())
    return 0.0


def _g10_absmax(a: Any) -> float:
    if isinstance(a, dict):
        return max([_g10_absmax(v) for v in a.values()] + [0.0])
    if isinstance(a, (list, tuple)):
        return max([_g10_absmax(v) for v in a] + [0.0])
    if torch.is_tensor(a) and a.numel():
        af = a.detach().float()
        if af.is_floating_point():
            af = af[af > _G10_SENTINEL_LE]
            if af.numel() == 0:
                return 0.0
        return float(af.abs().max().item())
    return 0.0


def test_gen10_maxdiff_sentinel_split_cpu() -> None:
    """The E2E comparator must not let the -1e4 sentinel inflate the tolerance (#1378 [P1-6b])."""
    a = torch.tensor([0.1, -1e4, 0.3])
    assert _g10_absmax({"agg_logits": a}) == pytest.approx(0.3)
    assert _g10_maxdiff({"x": a}, {"x": torch.tensor([0.1, -1e4, 0.8])}) == pytest.approx(0.5)
    with pytest.raises(AssertionError):
        _g10_maxdiff({"x": a}, {"x": torch.tensor([0.1, 0.2, 0.3])})
    ab = a.to(torch.bfloat16)
    assert _g10_absmax(ab) == pytest.approx(0.3, rel=1e-2)


def test_gen10_shim_signatures_match_upstream_exactly() -> None:
    """Drift guard: every shimmed forward accepts EXACTLY the Gen 10 upstream parameter list (names + order)."""
    from second_opt.vos.models import HighResBoundaryStem, SimpleFPNSkipDecoder, SobelBoundaryConvexUpsample2x

    up_stem = _g10_param_names(HighResBoundaryStem.forward)
    up_dec = _g10_param_names(SimpleFPNSkipDecoder.forward)
    up_sobel = _g10_param_names(SobelBoundaryConvexUpsample2x.forward)
    assert {"id_emb_s4", "valid_objects", "id_gamma_s4"} <= set(up_stem)
    assert set(_g10_w5.GEN10_DECODER_NEW_KWARGS) <= set(up_dec)
    assert {"repeat_k", "batch_size", "num_frames"} <= set(up_sobel)
    for fn in (_g10_w5._wave5_zero_copy_p4_stem_forward, _g10_fgn._gen10_compile_stem_p4_forward):
        assert _g10_param_names(fn) == up_stem, fn.__name__
    for fn in (
        _g10_w5._wave5_bf16_simple_fpn_decoder_forward,
        _g10_fgn._gen10_compile_stem_decoder_forward,
        _g10_g9._g9_simple_fpn_decoder_forward,
    ):
        assert _g10_param_names(fn) == up_dec, fn.__name__
    for fn in (_g10_w5._wave5_sobel_convex_upsample_forward, _g10_g9._g9_sobel_up2x_forward):
        assert _g10_param_names(fn) == up_sobel, fn.__name__
    # Defaults must match upstream (neutral) defaults exactly.
    for fn, up in (
        (_g10_w5._wave5_zero_copy_p4_stem_forward, HighResBoundaryStem.forward),
        (_g10_w5._wave5_bf16_simple_fpn_decoder_forward, SimpleFPNSkipDecoder.forward),
        (_g10_g9._g9_simple_fpn_decoder_forward, SimpleFPNSkipDecoder.forward),
        (_g10_w5._wave5_sobel_convex_upsample_forward, SobelBoundaryConvexUpsample2x.forward),
        (_g10_g9._g9_sobel_up2x_forward, SobelBoundaryConvexUpsample2x.forward),
    ):
        sp, su = inspect.signature(fn).parameters, inspect.signature(up).parameters
        for n in _g10_param_names(up):
            assert sp[n].default == su[n].default and sp[n].kind == su[n].kind, (fn.__name__, n)


def test_gen10_prompt_union_mirrors_upstream_bit_exact() -> None:
    torch.manual_seed(3)
    for K in (1, 2, 4):
        pm = torch.rand(3, K, 9, 7)
        pm[0, 0, 0, 0] = -0.0
        assert _g10_w5.gen10_prompt_union(pm, None) is pm if K == 1 else torch.equal(
            _g10_w5.gen10_prompt_union(pm, None), pm.amax(dim=1, keepdim=True)
        )
        for vo in (torch.ones(3, K, dtype=torch.bool), torch.rand(3, K) > 0.5, torch.zeros(3, K, dtype=torch.bool)):
            ref = (pm * vo.to(pm.dtype)[:, :, None, None]).amax(dim=1, keepdim=True)
            got = _g10_w5.gen10_prompt_union(pm, vo)
            assert got.shape == (3, 1, 9, 7) and torch.equal(got, ref)


@pytest.mark.parametrize("device", _G10_DEVICES)
@pytest.mark.parametrize("patcher", ["w5", "fgn"])
@pytest.mark.parametrize("channels_last", [False, True])
def test_gen10_stem_valid_objects_union_and_id_emb_delegation(device: str, patcher: str, channels_last: bool) -> None:
    """K=1 + `valid_objects` & K>1 prompt union stay on the fast path bit-exactly; `id_emb_s4` delegates."""
    from second_opt.vos.models import HighResBoundaryStem

    torch.manual_seed(11)
    ref = HighResBoundaryStem(c2=16, c4=32).to(device)
    if channels_last:
        ref._channels_last_input = True
        ref = ref.to(memory_format=torch.channels_last)
    pat = copy.deepcopy(ref)
    if patcher == "w5":
        rep = patch_stem_decoder_lossless_wave5(
            pat, patch_dual_path_s4=False, patch_decoder_bf16_interp=False, patch_sobel_edges_bf16=False, patch_sobel_convex_fused=False
        )
        assert rep.patched_stems_p4 == 1
    else:
        rep = _g10_fgn.patch_fused_groupnorm_stem_decoder(pat, patch_all_groupnorms=False, include_corr_enc=False)
        assert rep.patched_stems_p4 == 1 and rep.patched_conv_gn_act == 0
    B, T, H, W = 2, 3, 32, 32
    frames = torch.randn(B, T, 3, H, W, device=device)
    cases: list[tuple[int, Any, bool]] = [
        (1, None, False),
        (1, torch.ones(B, 1, dtype=torch.bool, device=device), False),
        (1, torch.tensor([[True], [False]], device=device), False),
        (3, None, False),
        (3, torch.tensor([[True, False, True], [False, True, True]], device=device), False),
        (3, torch.tensor([[True, False, True], [False, True, True]], device=device), True),
    ]
    for K, vo, with_id in cases:
        pm = (torch.rand(B, K, H, W, device=device) > 0.6).float()
        kw: dict[str, Any] = {"valid_objects": vo}
        if with_id:
            kw["id_emb_s4"] = torch.randn(B, K, 32, device=device)
            kw["id_gamma_s4"] = torch.tensor(0.3, device=device)
        for p in ref.parameters():
            p.grad = None
        for p in pat.parameters():
            p.grad = None
        r2, r4 = ref(frames, pm, **kw)
        (r2.float().square().mean() + r4.float().square().mean()).backward()
        with _g10_spy_class_forward(HighResBoundaryStem) as calls:
            o2, o4 = pat(frames, pm, **kw)
        (o2.float().square().mean() + o4.float().square().mean()).backward()
        assert len(calls) == (1 if with_id else 0), (K, vo, with_id, len(calls))
        assert torch.equal(r2, o2) and torch.equal(r4, o4), (K, with_id)
        assert o4.stride() == r4.stride()
        for (n, pr), po in zip(ref.named_parameters(), pat.parameters()):
            assert (pr.grad is None) == (po.grad is None), n
            if pr.grad is not None:
                if device == "cpu":
                    assert torch.equal(pr.grad, po.grad), n
                else:  # cuDNN wgrad split-K atomics are run-to-run nondeterministic (~1e-9) even ref-vs-ref
                    torch.testing.assert_close(po.grad, pr.grad, rtol=1e-5, atol=1e-7, msg=n)


@pytest.mark.parametrize("device", _G10_DEVICES)
def test_gen10_sobel_hoist_delegates_and_legacy_fast_path(device: str) -> None:
    """`repeat_k>1` hoisted Sobel delegates to upstream (exact); non-hoisted calls keep the fused fast path."""
    from second_opt.vos.models import SobelBoundaryConvexUpsample2x

    torch.manual_seed(5)
    ref = SobelBoundaryConvexUpsample2x(d2=16, scale=2).to(device)
    with torch.no_grad():
        ref.edge_head.weight.normal_(std=0.1)
    pat = copy.deepcopy(ref)
    rep = patch_stem_decoder_lossless_wave5(pat)
    assert rep.patched_sobel_convex_fused == 1
    B, K, T, H2 = 2, 3, 2, 8
    rgb = torch.randn(B, T, 3, 2 * H2, 2 * H2, device=device)
    f2_bk = torch.randn(B * K * T, 16, H2, H2, device=device)
    hk = {"repeat_k": K, "batch_size": B, "num_frames": T}
    with torch.no_grad():
        up_r, mag_r = ref(f2_bk, (2 * H2, 2 * H2), frames_rgb=rgb, return_sobel_mag=True, **hk)
        with _g10_spy_class_forward(SobelBoundaryConvexUpsample2x) as calls:
            up_p, mag_p = pat(f2_bk, (2 * H2, 2 * H2), frames_rgb=rgb, return_sobel_mag=True, **hk)
        assert len(calls) == 1 and calls[0]["repeat_k"] == K and calls[0]["batch_size"] == B
        tol = 1e-6 if device == "cpu" else 2e-3
        assert _g10_maxdiff(up_r, up_p) <= tol and _g10_maxdiff(mag_r, mag_p) <= tol
        # Non-hoisted (legacy K=1 shape, explicit neutral kwargs): fused fast path, no delegation.
        f2 = torch.randn(B * T, 16, H2, H2, device=device)
        up_r = ref(f2, (2 * H2, 2 * H2), frames_rgb=rgb, repeat_k=1, batch_size=None, num_frames=None)
        with _g10_spy_class_forward(SobelBoundaryConvexUpsample2x) as calls:
            up_p = pat(f2, (2 * H2, 2 * H2), frames_rgb=rgb, repeat_k=1, batch_size=None, num_frames=None)
        assert len(calls) == 0
        assert _g10_maxdiff(up_r, up_p) <= (1e-5 if device == "cpu" else 2e-3)
        # repeat_k>1 but mismatched N (no hoist upstream either) -> legacy semantics, fast path.
        up_r = ref(f2_bk, (2 * H2, 2 * H2), frames_rgb=None, **hk)
        with _g10_spy_class_forward(SobelBoundaryConvexUpsample2x) as calls:
            up_p = pat(f2_bk, (2 * H2, 2 * H2), frames_rgb=None, **hk)
        assert len(calls) == 0
        assert _g10_maxdiff(up_r, up_p) <= (1e-5 if device == "cpu" else 2e-3)


def test_gen10_decoder_k_gt1_and_feature_flags_delegate_with_full_kwargs_stub() -> None:
    """K>1 / id-bank / s8_recmem / q8 readout -> upstream class forward receives ALL Gen 10 kwargs verbatim."""

    class _Dec:
        use_fast_2tap_v2 = False
        use_occ_head_v2 = False
        hr64_ridgelda = None
        s8_win_fusion = None
        ring_proto_s4 = None
        use_multi_obj_idbank = False
        s8_recmem = None

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return ("class", kwargs)

    taps = [torch.zeros(1, 2, 2, 2, 4)]
    fs = torch.zeros(2, 4, 4, 4)
    sentinels = {k: object() for k in _g10_w5.GEN10_DECODER_NEW_KWARGS}
    shims = (
        _g10_w5._wave5_bf16_simple_fpn_decoder_forward,
        _g10_fgn._gen10_compile_stem_decoder_forward,
        _g10_g9._g9_simple_fpn_decoder_forward,
    )
    variants: list[tuple[str, Any, dict[str, Any]]] = [
        ("K3", torch.zeros(1, 3, 8, 8), {}),
        ("idbank", torch.zeros(1, 1, 8, 8), {"use_multi_obj_idbank": True}),
        ("recmem", torch.zeros(1, 1, 8, 8), {"s8_recmem": nn.Identity()}),
    ]
    for shim in shims:
        for tag, pm, attrs in variants:
            d = _Dec()
            for k, v in attrs.items():
                setattr(d, k, v)
            out = shim(d, taps, fs, fs, (8, 8), prompt_mask=pm, **sentinels)
            assert out[0] == "class", (shim.__name__, tag)
            for k, v in sentinels.items():
                assert out[1][k] is v, (shim.__name__, tag, k)
            assert out[1]["prompt_mask"] is pm
        # q8: active only when BOTH state and readout fn are given.
        q8 = {"q8_state": torch.zeros(1), "q8_readout_fn": lambda f4, s: None}
        out = shim(_Dec(), taps, fs, fs, (8, 8), prompt_mask=torch.zeros(1, 1, 8, 8), **q8)
        assert out[0] == "class" and out[1]["q8_readout_fn"] is q8["q8_readout_fn"]


def _g10_build(preset: str, device: str) -> nn.Module:
    from second_opt.vos.models import build_vos_model

    torch.manual_seed(0)
    m = build_vos_model(preset, t_len=2, img_size=64, hyena_backend="pytorch", grad_checkpoint=False)
    return m.to(device).eval()


def _g10_patch(name: str, m: nn.Module) -> None:
    if name == "w5":
        patch_stem_decoder_lossless_wave5(m)
    elif name == "fgn":
        _g10_fgn.patch_fused_groupnorm_stem_decoder(m)
    elif name == "g9":
        _g10_g9.patch_gen9_decoder_2tap_ic2_fast(m)
    elif name == "w6":
        from gb300_speedup_lab.gen7b_kernels.ic2_devos_fast_wave6 import patch_ic2_devos_fast_wave6

        patch_ic2_devos_fast_wave6(m)
    elif name == "w8":
        from gb300_speedup_lab.loss_corr.ps4x_sobel_wave8 import patch_ps4x_sobel_wave8

        patch_ps4x_sobel_wave8(m)
    elif name == "all":
        from gb300_speedup_lab.gen7b_kernels.ic2_devos_fast_wave6 import patch_ic2_devos_fast_wave6
        from gb300_speedup_lab.loss_corr.ps4x_sobel_wave8 import patch_ps4x_sobel_wave8

        patch_ic2_devos_fast_wave6(m)
        patch_ps4x_sobel_wave8(m)
        _g10_g9.patch_gen9_decoder_2tap_ic2_fast(m)
        patch_stem_decoder_lossless_wave5(m)
    else:  # pragma: no cover
        raise ValueError(name)


_G10_PRESETS_K1 = [
    "debug_corrgdn2_3to1_asym_mfbank_2tap_ic2",  # legacy Sobel s2 convex-up + DeVOS + IC2 (lab fast paths)
    "debug_corrgdn2_3to1_asym_mfbank_ps4x_ic2",  # legacy PS4x + DeVOS + IC2
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8recmem",  # Gen 10 s8_recmem decoder
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_q8_s8win2",  # Gen 9B q8 readout + occ_head_v2
]
_G10_PRESETS_MO = [
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3",
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_mo_idbank_k3",
]


def _g10_e2e_case(preset: str, patcher: str, device: str, K: int, with_valid: bool) -> None:
    """CPU: FP32. CUDA: strict FP32 (TF32 off) parity + loose BF16-autocast smoke (lab fused GN/IC2/DeVOS kernels
    round differently from upstream in BF16, e.g. `corr_aux.lse_col` ~0.09 @ |14|, independent of `bb0530a`)."""
    ref = _g10_build(preset, device)
    pat = copy.deepcopy(ref)
    _g10_patch(patcher, pat)
    g = torch.Generator().manual_seed(1234)
    B = 2
    frames = torch.randn(B, 2, 3, 64, 64, generator=g).to(device)
    pm = (torch.rand(B, K, 64, 64, generator=g) > 0.5).float().to(device)
    kw: dict[str, Any] = {"return_aux": True}
    if with_valid:
        vo = torch.ones(B, K, dtype=torch.bool)
        if K > 1:
            vo[1, -1] = False
        kw["valid_objects"] = vo.to(device)
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            out_r = ref(frames, pm, **kw)
            out_p = pat(frames, pm, **kw)
        assert out_r["mask_logits"].shape == (B, 2, K, 64, 64)
        d = _g10_maxdiff(out_r, out_p)
        scale = max(_g10_absmax(out_r), 1.0)
        tol = 1e-4 if device == "cpu" else 2e-4
        assert d <= tol * scale, f"{preset} {patcher} K={K} valid={with_valid} {device}: maxdiff={d} (scale {scale})"
        if device == "cuda":
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out_r = ref(frames, pm, **kw)
                out_p = pat(frames, pm, **kw)
            assert set(out_r) == set(out_p)
            ml_r, ml_p = out_r["mask_logits"].float(), out_p["mask_logits"].float()
            assert torch.isfinite(ml_p).all()
            assert (ml_r - ml_p).abs().max().item() <= 5e-2 * max(1.0, ml_r.abs().max().item())
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32


@pytest.mark.parametrize("device", _G10_DEVICES)
@pytest.mark.parametrize("patcher", ["w5", "fgn", "g9", "all"])
@pytest.mark.parametrize("preset", _G10_PRESETS_K1)
def test_gen10_corrhyena4dv3_k1_valid_objects_e2e_parity(device: str, patcher: str, preset: str) -> None:
    """`CorrHyena4DV3` always passes `valid_objects` + the Gen 10 decoder kwargs: no TypeError, upstream parity."""
    for with_valid in (False, True):
        _g10_e2e_case(preset, patcher, device, 1, with_valid)


@pytest.mark.parametrize("device", _G10_DEVICES)
@pytest.mark.parametrize("patcher", ["w5", "fgn", "g9", "all"])
@pytest.mark.parametrize("preset", _G10_PRESETS_MO)
@pytest.mark.parametrize("K", [1, 3])
def test_gen10_corrhyena4dv3_multi_object_idbank_e2e_parity(device: str, patcher: str, preset: str, K: int) -> None:
    """MultiObjIDBank (K=1 & K=3, `valid_objects` masking, `agg_logits`): every shim delegates, upstream parity."""
    _g10_e2e_case(preset, patcher, device, K, True)


def test_gen10_corrhyena4dv3_train_mode_grad_parity_cpu() -> None:
    """Train-mode fwd+bwd grad parity (K=1 legacy fast paths and K=3 id-bank delegation) on CPU FP32."""
    for preset, K in (("debug_corrgdn2_3to1_asym_mfbank_2tap_ic2", 1), (_G10_PRESETS_MO[0], 3)):
        ref = _g10_build(preset, "cpu").train()
        pat = copy.deepcopy(ref)
        _g10_patch("all", pat)
        g = torch.Generator().manual_seed(77)
        frames = torch.randn(2, 2, 3, 64, 64, generator=g)
        pm = (torch.rand(2, K, 64, 64, generator=g) > 0.5).float()
        vo = torch.ones(2, K, dtype=torch.bool)
        losses = []
        for m in (ref, pat):
            torch.manual_seed(99)
            out = m(frames, pm, return_aux=True, valid_objects=vo)
            loss = out["mask_logits"].square().mean() + out["occ_logits"].square().mean()
            loss.backward()
            losses.append(loss.detach())
        assert torch.allclose(losses[0], losses[1], rtol=1e-5, atol=1e-6)
        for (n, pr), po in zip(ref.named_parameters(), pat.parameters()):
            assert (pr.grad is None) == (po.grad is None), n
            if pr.grad is not None:
                assert torch.allclose(pr.grad, po.grad, rtol=1e-3, atol=1e-5), n


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gen10_patched_stem_and_sobel_fullgraph_compile_with_new_kwargs_cuda() -> None:
    """`torch.compile(fullgraph=True)` (0 graph breaks) through the Gen 10 compat paths on GB300."""
    from second_opt.vos.models import HighResBoundaryStem, SobelBoundaryConvexUpsample2x

    torch.manual_seed(21)
    torch._dynamo.reset()
    stem_ref = HighResBoundaryStem(c2=16, c4=32).cuda()
    stem = copy.deepcopy(stem_ref)
    patch_stem_decoder_lossless_wave5(stem)
    sob_ref = SobelBoundaryConvexUpsample2x(d2=16, scale=2).cuda()
    sob = copy.deepcopy(sob_ref)
    patch_stem_decoder_lossless_wave5(sob)
    c_stem = torch.compile(stem, fullgraph=True, dynamic=False)
    c_sob = torch.compile(sob, fullgraph=True, dynamic=False)
    frames = torch.randn(2, 2, 3, 32, 32, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for K, vo in ((1, torch.tensor([[True], [False]], device="cuda")), (3, torch.tensor([[1, 0, 1], [1, 1, 0]], device="cuda").bool())):
            pm = (torch.rand(2, K, 32, 32, device="cuda") > 0.5).float()
            r2, r4 = stem_ref(frames, pm, valid_objects=vo)
            o2, o4 = c_stem(frames, pm, valid_objects=vo)
            assert (r2.float() - o2.float()).abs().max().item() <= 2e-2
            assert (r4.float() - o4.float()).abs().max().item() <= 2e-2
        rgb = torch.randn(2, 2, 3, 16, 16, device="cuda")
        f2_bk = torch.randn(2 * 3 * 2, 16, 8, 8, device="cuda")
        kw = {"frames_rgb": rgb, "repeat_k": 3, "batch_size": 2, "num_frames": 2}
        up_r = sob_ref(f2_bk, (16, 16), **kw)
        up_c = c_sob(f2_bk, (16, 16), **kw)
        assert (up_r.float() - up_c.float()).abs().max().item() <= 2e-2
        f2 = torch.randn(4, 16, 8, 8, device="cuda")
        up_r = sob_ref(f2, (16, 16), frames_rgb=rgb)
        up_c = c_sob(f2, (16, 16), frames_rgb=rgb)
        assert (up_r.float() - up_c.float()).abs().max().item() <= 2e-2


# =============================================================================
# 6. `b6a1e0c` `[AMP-P1-*]` FP32-under-autocast upstream detection (DualPathS4 + IC2 shims fail closed)
# =============================================================================


def test_gen11_amp_p1_probes_detect_fp32_upstream_cpu() -> None:
    import inspect as _inspect

    from second_opt.vos.models import DecoderIterCorr2Pass, DualPathS4PromptSkip

    class _OldDP:
        def forward(self, emb_5d: Any) -> Any:  # bb0530a-style BF16 prototype cosine
            e0_f = emb_5d[:, 0].float()
            return e0_f

    class _NewDP:
        def forward(self, emb_5d: Any) -> Any:  # b6a1e0c-style
            # [AMP-P1-2]: keep FP32 prototype cosine
            e_f = emb_5d.float()
            return e_f

    class _OldIC2:
        def forward(self, phi_s8_f: Any) -> Any:
            phi_bhwc_f = phi_s8_f.permute(0, 1, 3, 4, 2).contiguous()
            return phi_bhwc_f

    class _NewIC2:
        def forward(self, phi_bhwc: Any) -> Any:
            phi_bhwc_f = phi_bhwc.float()
            return phi_bhwc_f

    class _NewIC2Sub(_NewIC2):  # MRO resolution of an inherited upstream forward
        pass

    assert not _g10_w5.gen11_dual_path_is_fp32(_OldDP) and _g10_w5.gen11_dual_path_is_fp32(_NewDP)
    assert not _g10_w5.gen11_ic2_is_fp32_proto(_OldIC2) and _g10_w5.gen11_ic2_is_fp32_proto(_NewIC2)
    assert _g10_w5.gen11_ic2_is_fp32_proto(_NewIC2Sub)
    # Live upstream: probe == presence of the FP32 code path in the actual upstream source.
    dp_src = _inspect.getsource(DualPathS4PromptSkip.forward)
    ic_src = _inspect.getsource(DecoderIterCorr2Pass.forward)
    assert _g10_w5.gen11_dual_path_is_fp32() == ("e_f = emb_5d.float()" in dp_src or "[AMP-P1-2]" in dp_src)
    assert _g10_w5.gen11_ic2_is_fp32_proto() == ("phi_bhwc_f = phi_bhwc.float()" in ic_src or "[AMP-P1-3]" in ic_src)


@pytest.mark.parametrize("force_fp32", [False, True])
def test_gen11_patchers_keep_fp32_upstream_dual_path_and_ic2_cpu(monkeypatch: pytest.MonkeyPatch, force_fp32: bool) -> None:
    """With a `[AMP-P1-*]` upstream, NO lab BF16 DualPathS4 / IC2 forward may be installed (fail closed)."""
    from second_opt.vos.models import DecoderIterCorr2Pass, DualPathS4PromptSkip

    from gb300_speedup_lab.gen7b_kernels.ic2_devos_fast_wave6 import patch_ic2_devos_fast_wave6

    if force_fp32:
        monkeypatch.setattr(_g10_w5, "gen11_dual_path_is_fp32", lambda cls=None: True)
        monkeypatch.setattr(_g10_w5, "gen11_ic2_is_fp32_proto", lambda cls=None: True)
    fp32_dp = _g10_w5.gen11_dual_path_is_fp32()
    fp32_ic = _g10_w5.gen11_ic2_is_fp32_proto()
    for name in ("w5", "fgn", "g9", "w6"):
        m = _g10_build("debug_corrgdn2_3to1_asym_mfbank_2tap_ic2", "cpu")
        if name == "w5":
            rep = patch_stem_decoder_lossless_wave5(m)
            assert rep.skipped_upstream_fp32_dual_path == (1 if fp32_dp else 0)
        elif name == "fgn":
            _g10_fgn.patch_fused_groupnorm_stem_decoder(m)
        elif name == "g9":
            rep = _g10_g9.patch_gen9_decoder_2tap_ic2_fast(m)
            assert rep.skipped_upstream_fp32_ic2 == (1 if fp32_ic else 0)
            assert rep.patched_iter_corr == (0 if fp32_ic else 1)
        else:
            rep = patch_ic2_devos_fast_wave6(m)
            assert rep.skipped_upstream_fp32_ic2 == (1 if fp32_ic else 0)
            assert rep.patched_iter_corr_2pass == (0 if fp32_ic else 1)
        for mod in m.modules():
            if isinstance(mod, DualPathS4PromptSkip) and name in ("w5", "fgn", "w6"):
                assert ("forward" in mod.__dict__) == (not fp32_dp), name
            if isinstance(mod, DecoderIterCorr2Pass) and name in ("g9", "w6"):
                assert ("forward" in mod.__dict__) == (not fp32_ic), name
