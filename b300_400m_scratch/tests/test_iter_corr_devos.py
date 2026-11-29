"""Unit tests for Gen 7 decoder-internal `DeVOSDeformableSkip` & `DecoderIterCorr2Pass`."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import second_opt.vos.models as vos_models
from second_opt.vos.models import (
    DecoderIterCorr2Pass,
    DeVOSDeformableSkip,
    RMSNorm2D,
    build_vos_model,
    partition_vos_model,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_devos_and_iter_corr_step0_identity_and_backward_corr_direction() -> None:
    """Verify exact step-0 identity, `align_corners=False` pixel-center grid, & exact backward `t -> t-1` warp direction."""
    dev = _device()
    torch.manual_seed(710)

    # 1. DeVOSDeformableSkip exact step-0 identity (`f_s4_aligned == f_s4`) & pixel-center grid check
    devos = DeVOSDeformableSkip(d_up=64, c4=32, n_points=4, max_offset_px=8.0, norm_type="gn").to(dev)
    B, T, H8, W8 = 2, 4, 8, 12
    H4, W4 = H8 * 2, W8 * 2
    N = B * T
    f8 = torch.randn(N, 64, H8, W8, device=dev)
    f4_up = torch.randn(N, 64, H4, W4, device=dev)
    f_s4 = torch.randn(N, 32, H4, W4, device=dev)
    with torch.no_grad():
        out0 = devos(f8, f4_up, f_s4)
    assert torch.equal(out0, f_s4), f"DeVOS step-0 delta non-zero: {(out0 - f_s4).abs().max().item()}"

    # Pixel-center align_corners=False identity check: sampling `f_s4` at zero offset recovers exact `f_s4` (<1e-5 FP32)
    base_x, base_y = devos._get_base_xy(H4, W4, dev)
    grid0 = torch.stack([base_x.expand(N, -1, -1), base_y.expand(N, -1, -1)], dim=-1)
    sampled = F.grid_sample(f_s4.float(), grid0, mode="bilinear", padding_mode="border", align_corners=False)
    assert (sampled - f_s4.float()).abs().max().item() < 1e-5

    # Non-zero DeVOSDeformableSkip Triton path vs PyTorch grid_sample fallback exact parity
    if dev.type == "cuda":
        with torch.no_grad():
            devos.offset_conv.weight.normal_(0.0, 0.05)
            devos.out_fuse.weight.normal_(0.0, 0.05)
        devos_ref = DeVOSDeformableSkip(d_up=64, c4=32, n_points=4, max_offset_px=8.0, norm_type="gn").to(dev)
        devos_ref.load_state_dict(devos.state_dict())
        a1, b1, c1 = f8.clone().requires_grad_(True), f4_up.clone().requires_grad_(True), f_s4.clone().requires_grad_(True)
        a2, b2, c2 = f8.clone().requires_grad_(True), f4_up.clone().requires_grad_(True), f_s4.clone().requires_grad_(True)
        y1 = devos(a1, b1, c1)
        orig_fgn = vos_models._get_fused_gn
        vos_models._get_fused_gn = lambda: None
        try:
            y2 = devos_ref(a2, b2, c2)
        finally:
            vos_models._get_fused_gn = orig_fgn
        cos_fwd = float(F.cosine_similarity(y1.float().reshape(1, -1), y2.float().reshape(1, -1)).item())
        assert cos_fwd >= 0.9999, f"DeVOS Triton vs grid_sample fwd cos={cos_fwd:.6f}"
        g_d = torch.randn_like(y1)
        (y1 * g_d).sum().backward()
        (y2 * g_d).sum().backward()
        cos_dc = float(F.cosine_similarity(c1.grad.float().reshape(1, -1), c2.grad.float().reshape(1, -1)).item())
        assert cos_dc >= 0.9995, f"DeVOS Triton vs grid_sample df_s4 cos={cos_dc:.6f}"

    # 2. DecoderIterCorr2Pass exact step-0 identity (`f4_2 == f4_1`)
    ic2 = DecoderIterCorr2Pass(d4=32, c_corr=32, radius=2, norm_type="gn").to(dev)
    f4_1 = torch.randn(N, 32, H4, W4, device=dev)
    prompt = (torch.rand(B, 1, H4 * 4, W4 * 4, device=dev) > 0.8).float()
    occ_logits = torch.randn(B, T, device=dev)
    with torch.no_grad():
        f4_2, p1_logits, unc_logits = ic2(f4_1, prompt, occ_logits, B=B, T=T)
    assert torch.equal(f4_2, f4_1), f"IterCorr step-0 delta non-zero: {(f4_2 - f4_1).abs().max().item()}"
    assert p1_logits.shape == (B, T, 1, H4, W4) and unc_logits.shape == (B, T, 1, H4, W4)

    # 3. Synthetic 2-frame (+1, +2) object motion proof that backward `t -> t-1` warp aligns `p1_prev` to `t=1`!
    # Object sits at (y=6, x=5) at t=0, moves by (+1, +2) to (y=7, x=7) at t=1.
    # Backward lookup from (7, 7) at t=1 MUST find its matching feature at (6, 5) in t=0 and warp p1(t=0, 6, 5)=1.0
    # directly onto (7, 7) at t=1 (> 0.90), while (6, 5) at t=1 stays background (< 0.15)!
    C_c, Hs, Ws, r = 64, 16, 16, 2
    k2 = (2 * r + 1) ** 2
    # Orthogonal foreground & background feature codes
    fg_feat = torch.zeros(C_c, device=dev)
    fg_feat[0] = 1.0
    bg_feat = torch.zeros(C_c, device=dev)
    bg_feat[1] = 1.0
    phi = bg_feat.view(1, 1, 1, 1, C_c).repeat(1, 2, Hs, Ws, 1).contiguous()
    phi[0, 0, 6, 5] = fg_feat
    phi[0, 1, 7, 7] = fg_feat
    phi_prev = torch.cat([phi[:, :1], phi[:, :-1]], dim=1).contiguous()

    ck = vos_models._get_corr_kernels()
    if ck is not None and hasattr(ck, "triton_local_4d_corr") and phi.is_cuda:
        _, c2d = ck.triton_local_4d_corr(phi.to(torch.bfloat16), phi_prev.to(torch.bfloat16), radius=r, return_c2d=True)
    else:
        pa_n = phi.reshape(2, Hs, Ws, C_c).permute(0, 3, 1, 2)
        pb_n = phi_prev.reshape(2, Hs, Ws, C_c).permute(0, 3, 1, 2)
        pb_u = F.pad(pb_n, (r, r, r, r)).unfold(2, Hs, 1).unfold(3, Ws, 1)
        c2d = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(2, k2, Hs, Ws).permute(0, 2, 3, 1).unsqueeze(0)

    c2d_nchw = c2d.reshape(2, Hs, Ws, k2).permute(0, 3, 1, 2).float()
    p1_s8 = torch.zeros(1, 2, 1, Hs, Ws, device=dev)
    p1_s8[0, 0, 0, 6, 5] = 1.0
    p1_prev_s8 = torch.cat([p1_s8[:, :1], p1_s8[:, :-1]], dim=1).reshape(2, 1, Hs, Ws)
    p1_prev_u = F.pad(p1_prev_s8, (r, r, r, r)).unfold(2, Hs, 1).unfold(3, Ws, 1).reshape(2, k2, Hs, Ws)
    p1_warp_adj = (torch.softmax(10.0 * c2d_nchw, dim=1) * p1_prev_u).sum(dim=1, keepdim=True)

    # If correlation direction were inverted (t-1 -> t), (7, 7) would look up (8, 9) and miss the object!
    assert p1_warp_adj[1, 0, 7, 7].item() > 0.90, f"Backward warp missed object: {p1_warp_adj[1, 0, 7, 7].item():.4f}"
    assert p1_warp_adj[1, 0, 6, 5].item() < 0.15, f"Backward warp leaked onto old pos: {p1_warp_adj[1, 0, 6, 5].item():.4f}"


def test_iter_corr_devos_edge_prompts_odd_aspects_and_pass2_gate() -> None:
    """Verify edge prompts (empty/1px/6px/full), T=1, odd aspects (60x84, 384x512), `set_pass2_gate`, & 100% grads."""
    dev = _device()
    torch.manual_seed(711)

    for dp in ("debug_corrgdn2_3to1_asym_mfbank_2tap_ic2", "debug_corrgdn2_sprint_3to1_mfbank_2tap_ic2"):
        dm = build_vos_model(dp, t_len=4, img_size=128).to(dev)
        assert dm.decoder.devos_skip is not None and dm.decoder.iter_corr is not None

        # 1. Edge prompts at (B=4, T=4, 64x64): empty, 1px, 6x6 box, full all-1
        frames = torch.randn(4, 4, 3, 64, 64, device=dev)
        prompt = torch.zeros(4, 1, 64, 64, device=dev)
        prompt[1, 0, 32, 32] = 1.0  # 1px tiny prompt
        prompt[2, 0, 20:26, 20:26] = 1.0  # 6x6 prompt
        prompt[3, 0, :, :] = 1.0  # full all-1 prompt

        out = dm(frames, prompt, return_aux=True)
        assert "pass1_mask_logits_s4" in out and "unc_logits" in out
        assert out["pass1_mask_logits_s4"].shape == (4, 4, 1, 16, 16)
        assert out["unc_logits"].shape == (4, 4, 1, 16, 16)
        assert torch.isfinite(out["mask_logits"]).all()
        assert torch.isfinite(out["pass1_mask_logits_s4"]).all()
        assert torch.isfinite(out["unc_logits"]).all()

        # Non-zero zero-init heads to ensure gradients flow into upstream guide/corr branches as well!
        loss = (
            out["mask_logits"].float().square().mean()
            + out["occ_logits"].float().square().mean()
            + 0.1 * out["pass1_mask_logits_s4"].float().square().mean()
            + 0.1 * out["unc_logits"].float().square().mean()
        )
        for a in out.get("aux_mask_logits", []):
            loss = loss + 0.1 * a.float().square().mean()
        loss.backward()
        missing = [n for n, p in dm.named_parameters() if p.grad is None]
        assert not missing, f"{dp}: missing grads {missing}"
        bad = [n for n, p in dm.named_parameters() if not torch.isfinite(p.grad).all()]
        assert not bad, f"{dp}: non-finite grads {bad}"

        # 2. set_pass2_gate(0.0) freezes pass2 delta identically to 0 even with non-zero iter_fb_s4[2]
        with torch.no_grad():
            dm.decoder.iter_corr.iter_fb_s4[2].weight.normal_(0.0, 0.05)
        dm.eval()
        with torch.no_grad():
            dm.decoder.iter_corr.set_pass2_gate(0.0)
            out_g0 = dm(frames[:1], prompt[:1])
            dm.decoder.iter_corr.set_pass2_gate(1.0)
            out_g1 = dm(frames[:1], prompt[:1])
            assert (out_g1["mask_logits"] - out_g0["mask_logits"]).abs().max().item() > 1e-4

            # 3. T=1 single-frame & odd aspect ratios (60x84, 96x128)
            for T_ev, H_ev, W_ev in ((1, 64, 64), (2, 60, 84), (2, 96, 128)):
                fr_ev = torch.randn(1, T_ev, 3, H_ev, W_ev, device=dev)
                pr_ev = (torch.rand(1, 1, H_ev, W_ev, device=dev) > 0.8).float()
                ev = dm(fr_ev, pr_ev)
                assert ev["mask_logits"].shape == (1, T_ev, 1, H_ev, W_ev)
                assert torch.isfinite(ev["mask_logits"]).all()


def test_iter_corr_devos_params_sharding_optimizer_tags_and_w3_4_hook() -> None:
    """Verify exact param deltas (+262,413 DeVOS, +302,754 IterCorr), optimizer tags, GN-only, and W3-4 hook."""
    from second_opt.distributed import build_sharding_plan

    # Exact module param counts at full 400M dims (d_up=256, d4=c4=128, c_corr=64, radius=2)
    devos_full = DeVOSDeformableSkip(d_up=256, c4=128, n_points=4, max_offset_px=8.0, norm_type="gn")
    ic2_full = DecoderIterCorr2Pass(d4=128, c_corr=64, radius=2, norm_type="gn")
    n_devos = sum(p.numel() for p in devos_full.parameters())
    n_ic2 = sum(p.numel() for p in ic2_full.parameters())
    assert n_devos == 262_413, f"Expected DeVOSDeformableSkip=262,413 params, got {n_devos:,}"
    assert n_ic2 == 302_754, f"Expected DecoderIterCorr2Pass=302,754 params, got {n_ic2:,}"
    assert n_devos + n_ic2 == 565_167

    # Exact optimizer tags on offset_conv: _no_weight_decay=True, _lr_scale=0.2, _cautious=False
    for p in (devos_full.offset_conv.weight, devos_full.offset_conv.bias):
        assert getattr(p, "_no_weight_decay", False) is True
        assert getattr(p, "_lr_scale", None) == pytest.approx(0.2)
        assert getattr(p, "_cautious", True) is False

    # ZERO RMSNorm2D anywhere
    for mod in (devos_full, ic2_full):
        assert not [mn for mn, sm in mod.named_modules() if isinstance(sm, RMSNorm2D)]

    # Full ~400M preset sharding & Tier-1 matrix count unchanged (48/48, [6]*8)
    m = build_vos_model("corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8")
    part = partition_vos_model(m)
    assert len(part.matrix_params) == 48
    plan = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
    assert plan.is_uniform_numel() and [len(s) for s in plan.specs_by_rank] == [6] * 8

    # W3-4 `_pre_trunk_wait_fn` fires strictly after stem and before blocks[0]
    dev = _device()
    dm = build_vos_model("debug_corrgdn2_3to1_asym_mfbank_2tap_ic2", t_len=4, img_size=64).to(dev)
    events: list[str] = []
    h_stem = dm.stem.register_forward_hook(lambda _m, _i, _o: events.append("stem"))
    h_blk0 = dm.blocks[0].register_forward_pre_hook(lambda _m, _i: events.append("blocks[0]"))
    dm._pre_trunk_wait_fn = lambda: events.append("pre_trunk_wait")
    try:
        with torch.no_grad():
            dm(torch.randn(1, 4, 3, 64, 64, device=dev), (torch.rand(1, 1, 64, 64, device=dev) > 0.8).float())
    finally:
        h_stem.remove()
        h_blk0.remove()
        dm._pre_trunk_wait_fn = None
    assert events == ["stem", "pre_trunk_wait", "blocks[0]"], f"Unexpected hook order: {events}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_iter_corr_devos_512_compiled_mxfp8_parity() -> None:
    """Verify full ~400M `corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8` compiled fullgraph + MXFP8 + eval(384x512)."""
    from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8
    from second_opt.vos.regional_compile import apply_regional_compile, eval_eager_guard

    dev = torch.device("cuda")
    torch._dynamo.reset()
    torch.manual_seed(712)
    m = build_vos_model("corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8", t_len=8, img_size=512).to(dev)
    m.enable_channels_last_conv()
    replace_linear_with_fp8(
        m, FP8Config(recipe="mxfp8", min_in_features=1024, min_dim=1024, min_m=2048, fp8_eval=False)
    )
    m = apply_regional_compile(m, criterion=None, mode="default", patch_1x1_channels_last=True, fullgraph=True)

    frames = torch.randn(2, 8, 3, 512, 512, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 512, 512, device=dev) > 0.85).float()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m(frames, prompt, return_aux=True)
        loss = (
            out["mask_logits"].float().square().mean()
            + out["occ_logits"].float().square().mean()
            + 0.1 * out["pass1_mask_logits_s4"].float().square().mean()
            + 0.1 * out["unc_logits"].float().square().mean()
        )
        for a in out.get("aux_mask_logits", []):
            loss = loss + 0.1 * a.float().square().mean()
    loss.backward()
    assert out["pass1_mask_logits_s4"].shape == (2, 8, 1, 128, 128)
    assert out["unc_logits"].shape == (2, 8, 1, 128, 128)
    assert torch.isfinite(loss).all()
    bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, f"Non-finite grads: {bad[:5]}"

    m.eval()
    with torch.no_grad(), eval_eager_guard(m), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ev = m(
            torch.randn(1, 4, 3, 384, 512, device=dev, dtype=torch.bfloat16),
            (torch.rand(1, 1, 384, 512, device=dev) > 0.8).float(),
        )
        assert ev["mask_logits"].shape == (1, 4, 1, 384, 512) and torch.isfinite(ev["mask_logits"]).all()

    del m
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Gen 8 Wave-6C/S10 Triton tests")
def test_wave6c_devos_deform_attn_ic2_stats_and_sobel_up2x_parity() -> None:
    """Verify Wave-6C `devos_deform_attn`, `triton_ic2_c2d_stats_warp`, & S10 `triton_sobel_convex_upsample_2x` parity + compile."""
    from second_opt.vos import corr_kernels as ck
    from second_opt.vos import fused_gn_gelu as fgn

    dev = torch.device("cuda")
    torch.manual_seed(801)

    # 1. Wave-6C 1-pass coalesced NHWC devos_deform_attn vs PyTorch ref (FP32 & BF16 + fullgraph compile)
    N, C, H, W, K = 4, 64, 16, 20, 4
    for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
        v_tri = torch.randn(N, C, H, W, device=dev, dtype=dt).to(memory_format=torch.channels_last).requires_grad_(True)
        r_tri = torch.randn(N, 3 * K, H, W, device=dev, dtype=dt).to(memory_format=torch.channels_last).requires_grad_(True)
        v_ref = v_tri.detach().clone().requires_grad_(True)
        r_ref = r_tri.detach().clone().requires_grad_(True)
        go = torch.randn(N, C, H, W, device=dev, dtype=dt)

        y_tri = fgn.devos_deform_attn(v_tri, r_tri, max_offset_px=8.0, n_points=K)
        y_ref = fgn.devos_deform_attn_pytorch(v_ref, r_ref, max_offset_px=8.0, n_points=K)
        assert (y_tri.float() - y_ref.float()).abs().max().item() < tol
        (y_tri * go).sum().backward()
        (y_ref * go).sum().backward()
        cos_dv = float(F.cosine_similarity(v_tri.grad.float().reshape(1, -1), v_ref.grad.float().reshape(1, -1)).item())
        cos_dr = float(F.cosine_similarity(r_tri.grad.float().reshape(1, -1), r_ref.grad.float().reshape(1, -1)).item())
        assert cos_dv >= 0.9995, f"devos_deform_attn ({dt}) dv cos={cos_dv:.6f}"
        assert cos_dr >= 0.9995, f"devos_deform_attn ({dt}) draw cos={cos_dr:.6f}"

    # 2. Wave-6C zero-atomic triton_ic2_c2d_stats_warp vs PyTorch ref (need_dp1=False & need_dp1=True)
    B, T, H8, W8, r = 2, 4, 16, 20, 2
    k2 = (2 * r + 1) ** 2
    for need_dp1 in (False, True):
        c2d_tri = torch.randn(B, T, H8, W8, k2, device=dev, dtype=torch.float32, requires_grad=True)
        p1_tri = torch.rand(B, T, 1, H8, W8, device=dev, dtype=torch.float32, requires_grad=need_dp1)
        c2d_ref = c2d_tri.detach().clone().requires_grad_(True)
        p1_ref = p1_tri.detach().clone().requires_grad_(need_dp1)
        go = torch.randn(B * T, 3, H8, W8, device=dev, dtype=torch.float32)

        s_tri = ck.triton_ic2_c2d_stats_warp(c2d_tri, p1_tri, radius=r, temp=10.0)
        # Reference
        c2d_nchw = c2d_ref.reshape(B * T, H8, W8, k2).permute(0, 3, 1, 2)
        top2 = torch.topk(c2d_nchw, k=2, dim=1).values
        c2d_max = top2[:, 0:1]
        c2d_margin = top2[:, 0:1] - top2[:, 1:2]
        p1_prev = torch.cat([p1_ref[:, :1], p1_ref[:, :-1]], dim=1).reshape(B * T, 1, H8, W8)
        p1_u = F.pad(p1_prev, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1).reshape(B * T, k2, H8, W8)
        p1_warp = (torch.softmax(10.0 * c2d_nchw, dim=1) * p1_u).sum(dim=1, keepdim=True)
        s_ref = torch.cat([p1_warp, c2d_max, c2d_margin], dim=1)

        assert (s_tri - s_ref).abs().max().item() < 1e-4
        (s_tri * go).sum().backward()
        (s_ref * go).sum().backward()
        assert (c2d_tri.grad - c2d_ref.grad).abs().max().item() < 2e-4
        if need_dp1:
            assert p1_tri.grad is not None and (p1_tri.grad - p1_ref.grad).abs().max().item() < 2e-4

    # 3. S10 coalesced triton_sobel_convex_upsample_2x (K=36 & K=40) vs PyTorch unfold+softmax+pixel_shuffle
    for with_edge in (False, True):
        K_ch = 40 if with_edge else 36
        x_tri = torch.randn(4, 1, 24, 28, device=dev, dtype=torch.float32, requires_grad=True)
        we_tri = torch.randn(4, K_ch, 24, 28, device=dev, dtype=torch.float32).to(
            memory_format=torch.channels_last
        ).requires_grad_(True)
        g_tri = torch.tensor([0.15], device=dev, dtype=torch.float32, requires_grad=True) if with_edge else None
        x_ref = x_tri.detach().clone().requires_grad_(True)
        we_ref = we_tri.detach().clone().requires_grad_(True)
        g_ref = g_tri.detach().clone().requires_grad_(True) if g_tri is not None else None
        go = torch.randn(4, 1, 48, 56, device=dev, dtype=torch.float32)

        y_tri = ck.triton_sobel_convex_upsample_2x(x_tri, we_tri, gamma_edge=g_tri)
        w = torch.softmax(we_ref[:, :36].view(4, 9, 2, 2, 24, 28), dim=1)
        unf = F.unfold(x_ref, kernel_size=3, padding=1).view(4, 9, 1, 1, 24, 28)
        y_ref = (w * unf).sum(dim=1).permute(0, 3, 1, 4, 2).reshape(4, 1, 48, 56)
        if with_edge:
            assert g_ref is not None
            y_ref = y_ref + torch.tanh(g_ref) * F.pixel_shuffle(we_ref[:, 36:], 2)

        assert (y_tri - y_ref).abs().max().item() < 1e-4
        (y_tri * go).sum().backward()
        (y_ref * go).sum().backward()
        assert (x_tri.grad - x_ref.grad).abs().max().item() < 2e-4
        assert (we_tri.grad - we_ref.grad).abs().max().item() < 2e-4
        if with_edge:
            assert g_tri is not None and g_ref is not None
            assert (g_tri.grad - g_ref.grad).abs().max().item() < 2e-4

    # 4. torch.compile(fullgraph=True) verification for all 3 custom ops
    def _compiled_fn(v_in: torch.Tensor, r_in: torch.Tensor, c2d_in: torch.Tensor, p1_in: torch.Tensor, x_in: torch.Tensor, we_in: torch.Tensor, ge: torch.Tensor):
        a = fgn.devos_deform_attn(v_in, r_in, max_offset_px=8.0, n_points=4)
        b = ck.triton_ic2_c2d_stats_warp(c2d_in, p1_in, radius=2, temp=10.0)
        c = ck.triton_sobel_convex_upsample_2x(x_in, we_in, gamma_edge=ge)
        return a.sum() + b.sum() + c.sum()

    torch._dynamo.reset()
    fn_c = torch.compile(_compiled_fn, fullgraph=True)
    v_c = torch.randn(2, 32, 8, 8, device=dev, dtype=torch.bfloat16, requires_grad=True)
    r_c = torch.randn(2, 12, 8, 8, device=dev, dtype=torch.bfloat16, requires_grad=True)
    c2d_c = torch.randn(1, 2, 8, 8, 25, device=dev, dtype=torch.bfloat16, requires_grad=True)
    p1_c = torch.rand(1, 2, 1, 8, 8, device=dev, dtype=torch.float32)
    x_c = torch.randn(2, 1, 8, 8, device=dev, dtype=torch.bfloat16, requires_grad=True)
    we_c = torch.randn(2, 40, 8, 8, device=dev, dtype=torch.bfloat16, requires_grad=True)
    ge_c = torch.tensor([0.1], device=dev, dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_c = fn_c(v_c, r_c, c2d_c, p1_c, x_c, we_c, ge_c)
    out_c.backward()
    assert torch.isfinite(out_c).all() and v_c.grad is not None and c2d_c.grad is not None and ge_c.grad is not None


def test_wave6c_zero_cat_conv_gn_act_and_ps4x_stride2_contracts() -> None:
    """Verify `ConvGNAct.forward_zero_cat` under autocast=True/False (BF16 in + FP32 w) & PS4x 0.0 stride-2 parity."""
    dev = _device()
    torch.manual_seed(802)

    # 1. ConvGNAct.forward_zero_cat exact parity (FP32, and BF16 inputs + FP32 weights under autocast=False!)
    cga = vos_models.ConvGNAct(48, 32, k=3, stride=1, padding=1, norm_type="gn").to(dev)
    x1 = torch.randn(2, 32, 12, 16, device=dev, requires_grad=True)
    x2 = torch.randn(2, 16, 12, 16, device=dev, requires_grad=True)
    orig_tf32 = torch.backends.cudnn.allow_tf32 if dev.type == "cuda" else True
    if dev.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    try:
        y_zc = cga.forward_zero_cat(x1, x2)
        y_cat = cga(torch.cat([x1, x2], dim=1))
        assert (y_zc - y_cat).abs().max().item() < 5e-5
    finally:
        if dev.type == "cuda":
            torch.backends.cudnn.allow_tf32 = orig_tf32

    if dev.type == "cuda":
        # P0-4 regression test: BF16 inputs + FP32 conv weights with autocast DISABLED must NOT crash!
        x1_bf = x1.detach().to(dtype=torch.bfloat16).requires_grad_(True)
        x2_bf = x2.detach().to(dtype=torch.bfloat16).requires_grad_(True)
        with torch.amp.autocast("cuda", enabled=False):
            y_bf = cga.forward_zero_cat(x1_bf, x2_bf)
        y_bf.float().sum().backward()
        assert torch.isfinite(y_bf).all() and cga.conv.weight.grad is not None

    # 2. SobelS4PixelShuffle4x stride-2 2x2 conv exact parity & zero 4D grad-stride mismatch (#731 P0-3)
    ps = vos_models.SobelS4PixelShuffle4x(d4=64, c2=32, scale=4, norm_type="gn").to(dev)
    with torch.no_grad():
        ps.ps_head.weight.normal_(0.0, 0.05)
    f4 = torch.randn(4, 64, 16, 16, device=dev, requires_grad=True)
    f_s2 = torch.randn(4, 32, 32, 32, device=dev, requires_grad=True)
    rgb = torch.randn(2, 2, 3, 64, 64, device=dev)

    y_fast = ps(f4, f_s2, (64, 64), frames_rgb=rgb)
    # Reference using explicit pixel_unshuffle + torch.cat
    s2_un = F.pixel_unshuffle(f_s2, 2)
    edges_s4, _ = ps._compute_edges_s4(rgb, 4, 16, 16, f4, return_mag=False)
    fused_ref = ps.weight_net(torch.cat([f4, s2_un, edges_s4], dim=1))
    y_ref = F.interpolate(ps.mask_head_s4(f4), size=(64, 64), mode="bilinear", align_corners=False) + (
        torch.tanh(ps.gamma_ps) * F.pixel_shuffle(ps.ps_head(fused_ref), 4)
    )
    assert (y_fast - y_ref).abs().max().item() < 1e-4
    y_fast.sum().backward()
    w0 = ps.weight_net[0].conv.weight
    assert w0.grad is not None and w0.stride() == w0.grad.stride(), (
        f"PS4x weight_net[0].conv stride mismatch: w={w0.stride()} grad={w0.grad.stride()}"
    )


def test_object_pointer_distractor_mfbank_causality_edge_masks_and_compile() -> None:
    """Verify Gen 8 `ObjectPointerDistractorMFBank`: exact +26ch, strict causality, edge masks, & fullgraph compile."""
    dev = _device()
    torch.manual_seed(803)

    bank = vos_models.SelfBootstrappedMultiFrameBank(
        d_in=64, c_mf=32, occ_stats_in_dim=8, use_ptr_dist_bank=True, ptr_k_fg=4, ptr_k_neg=4
    ).to(dev)
    assert bank.out_dim == 32 + 6 + 26

    B, T, Hp, Wp = 4, 8, 8, 8
    x_mid = torch.randn(B, T, Hp, Wp, 64, device=dev, requires_grad=True)
    phi_mid = torch.randn(B, T, Hp, Wp, 32, device=dev, requires_grad=True)
    # Edge prompts: empty, 1px tiny, normal box, full all-1 (strict_bg empty!)
    prompt = torch.zeros(B, 1, Hp * 4, Wp * 4, device=dev)
    prompt[1, 0, 16, 16] = 1.0
    prompt[2, 0, 8:16, 8:16] = 1.0
    prompt[3, 0, :, :] = 1.0

    out = bank(x_mid, phi_mid, prompt)
    assert out["dense"].shape == (B, T, Hp, Wp, bank.out_dim)
    assert torch.isfinite(out["dense"]).all()
    (out["dense"].float().square().mean() + out["mid_mask_logits"].float().square().mean()).backward()
    missing = [n for n, p in bank.named_parameters() if p.grad is None]
    assert not missing, f"ObjectPointerDistractorMFBank missing grads: {missing}"
    bad = [n for n, p in bank.named_parameters() if not torch.isfinite(p.grad).all()]
    assert not bad, f"ObjectPointerDistractorMFBank non-finite grads: {bad}"

    # Strict causality check on _compute_ptr_dist_features: perturbing frames 4..7 MUST NOT change frames 0..3!
    with torch.no_grad():
        phi_a = F.normalize(torch.randn(2, 8, 64, 32, device=dev), dim=-1)
        phi_b = phi_a.clone()
        phi_b[:, 4:] = F.normalize(torch.randn(2, 4, 64, 32, device=dev), dim=-1)
        p_a = torch.rand(2, 8, 8, 8, device=dev)
        p_b = p_a.clone()
        p_b[:, 4:] = torch.rand(2, 4, 8, 8, device=dev)
        conf_a = torch.rand(2, 8, device=dev)
        conf_a[:, 0] = 1.0
        conf_b = conf_a.clone()
        conf_b[:, 4:] = torch.rand(2, 4, device=dev)
        # Build strictly causal t_prev_idx
        t_idx = torch.arange(8, device=dev)
        lag = (t_idx[:, None] - 1 - t_idx[None, :]).clamp_min(0).float()
        prev_mask = t_idx[None, :] < t_idx[:, None]
        prev_mask[0, 0] = True
        sc_a = (conf_a.unsqueeze(1) - (0.08 * lag.clamp_max(6.0) + 1e-4 * lag).unsqueeze(0)).masked_fill(~prev_mask.unsqueeze(0), -1e4)
        sc_b = (conf_b.unsqueeze(1) - (0.08 * lag.clamp_max(6.0) + 1e-4 * lag).unsqueeze(0)).masked_fill(~prev_mask.unsqueeze(0), -1e4)
        tp_a = sc_a.argmax(dim=-1)
        tp_b = sc_b.argmax(dim=-1)

        pf_a = bank._compute_ptr_dist_features(phi_a, phi_a, p_a, p_a, conf_a, tp_a, Hp=8, Wp=8, dtype=torch.float32)
        pf_b = bank._compute_ptr_dist_features(phi_b, phi_b, p_b, p_b, conf_b, tp_b, Hp=8, Wp=8, dtype=torch.float32)
        assert torch.equal(pf_a[:, :4], pf_b[:, :4]), (
            f"PtrDistMFBank causality leak: max diff={(pf_a[:, :4] - pf_b[:, :4]).abs().max().item()}"
        )

    # Fullgraph compile verification (zero D2H syncs / zero graph breaks!)
    if dev.type == "cuda":
        torch._dynamo.reset()
        bank_c = torch.compile(bank, fullgraph=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_c = bank_c(x_mid.detach(), phi_mid.detach(), prompt)
        assert torch.isfinite(out_c["dense"]).all()
