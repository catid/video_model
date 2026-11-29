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
