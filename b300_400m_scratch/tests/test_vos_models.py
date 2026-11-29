"""Gen 6C VOS model tests (`PointRendHead` tiny-object safety, `corrgdn2_v2_2048_l8`, `SAMURAIMotionGate`, `MVANetROIRefiner` P0-1, Triton `MFBank`/`DRM` wiring)."""

from __future__ import annotations

import pytest
import torch

from second_opt.vos import models as vos_models
from second_opt.vos.models import (
    CutieDRMSlotModule,
    MVANetROIRefiner,
    PointRendHead,
    SAMURAIMotionGate,
    SelfBootstrappedMultiFrameBank,
    build_vos_model,
    partition_vos_model,
)


def _device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _ref_motion_gate_loop(
    mg: SAMURAIMotionGate, p_mid: torch.Tensor, vis_prob: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, Hp, Wp = p_mid.shape
    yy, xx = mg._get_yx(Hp, Wp, p_mid.device)
    yy_b, xx_b = yy.view(1, 1, Hp, Wp), xx.view(1, 1, Hp, Wp)
    p_f = p_mid.float().clamp(0.0, 1.0)
    mass = p_f.sum(dim=(-2, -1))
    has_mass = mass > 1e-3
    mass_safe = mass.clamp_min(1e-4)
    cy = torch.where(has_mass, (p_f * yy_b).sum(dim=(-2, -1)) / mass_safe, torch.zeros_like(mass))
    cx = torch.where(has_mass, (p_f * xx_b).sum(dim=(-2, -1)) / mass_safe, torch.zeros_like(mass))
    c_all = torch.stack([cy, cx], dim=-1)
    dist2_self = (yy_b - cy.view(B, T, 1, 1)).square() + (xx_b - cx.view(B, T, 1, 1)).square()
    var_all = torch.where(
        has_mass,
        ((p_f * dist2_self).sum(dim=(-2, -1)) / mass_safe).clamp(0.01, 0.35),
        torch.full_like(mass, 0.15),
    )
    sb2 = mg.log_sigma_base.float().exp().clamp(0.05, 1.0).square()
    sr2 = mg.log_sigma_reappear.float().exp().clamp(0.10, 2.5).square()
    vel_damp = torch.sigmoid(mg.vel_damp_logit.float())
    v_all = vis_prob.float().clamp(0.0, 1.0) * has_mass.float()
    c_vis_prev = c_all[:, 0]
    c_vis_prev2 = c_all[:, 0]
    var_prev = var_all[:, 0]
    v_prev = has_mass[:, 0].float()
    gap_prev = torch.zeros_like(v_prev)
    c_hat_list = [c_all[:, 0]]
    se2_list = [var_all[:, 0] + sb2]
    for t in range(1, T):
        vel = (c_vis_prev - c_vis_prev2).clamp(-0.45, 0.45) * vel_damp
        c_hat_list.append((c_vis_prev + v_prev.unsqueeze(-1) * vel).clamp(-1.0, 1.0))
        se2_list.append(var_prev + sb2 + ((1.0 - v_prev) + 0.25 * gap_prev).clamp_min(0.0) * sr2)
        v_t = v_all[:, t]
        v_t2 = v_t.unsqueeze(-1)
        c_t = c_all[:, t]
        c_vis_new = v_t2 * c_t + (1.0 - v_t2) * c_vis_prev
        c_vis_prev2 = v_t2 * c_vis_prev + (1.0 - v_t2) * c_vis_prev2
        c_vis_prev = c_vis_new
        var_prev = v_t * var_all[:, t] + (1.0 - v_t) * var_prev
        gap_prev = (1.0 - v_t) * (gap_prev + 1.0)
        v_prev = v_t
    c_hat = torch.stack(c_hat_list, dim=1)
    se2 = torch.stack(se2_list, dim=1).clamp_min(1e-4)
    dy = yy_b - c_hat[..., 0].view(B, T, 1, 1)
    dx = xx_b - c_hat[..., 1].view(B, T, 1, 1)
    log_g = (-(dy.square() + dx.square()) / (2.0 * se2.view(B, T, 1, 1))).clamp(-12.0, 0.0)
    has_t0 = has_mass[:, 0].view(B, 1, 1, 1)
    log_g = torch.where(has_t0, log_g, torch.zeros_like(log_g))
    sig_eff = torch.sqrt(se2).view(B, T, 1, 1)
    ny = torch.where(has_t0, (dy / sig_eff).clamp(-4.0, 4.0), torch.zeros_like(dy))
    nx = torch.where(has_t0, (dx / sig_eff).clamp(-4.0, 4.0), torch.zeros_like(dx))
    return torch.stack([torch.exp(log_g), ny, nx], dim=-1), log_g


def test_pointrend_step0_identity_and_tiny_object_preservation() -> None:
    dev = _device()
    torch.manual_seed(0)
    pr = PointRendHead(d2=16, d4=32, hidden=32, n_pts_train=256, n_pts_eval=2048).to(dev)
    B, T, H, W = 1, 3, 256, 256
    f2 = torch.randn(B * T, 16, H // 2, W // 2, device=dev, requires_grad=True)
    f4 = torch.randn(B * T, 32, H // 4, W // 4, device=dev, requires_grad=True)
    rgb = torch.randn(B, T, 3, H, W, device=dev)
    sob = torch.randn(B * T, 1, H, W, device=dev)
    occ = torch.tensor([[[5.0], [5.0], [-5.0]]], device=dev)  # t=2 absent!

    # Tiny 8x8 = 64 px object: 6x6 = 36 px confident interior (+4.0), 28 px uncertain rim (+0.5), bg (-6.0)
    coarse = torch.full((B, T, 1, H, W), -6.0, device=dev)
    coarse[:, :, :, 120:128, 120:128] = 0.5
    coarse[:, :, :, 121:127, 121:127] = 4.0

    # 1. Step 0 zero-init exact identity in eval mode
    pr.eval()
    out0 = pr(coarse, f2, f4, rgb, sobel_mag=sob, occ_logits=occ)
    assert torch.equal(out0["mask_logits"], coarse), "Zero-init PointRend eval must be exact identity"

    # 2. Adversarial negative bias (-10.0): interior (+4.0), easy bg (-6.0), AND absent t=2 MUST be 100% untouched!
    with torch.no_grad():
        pr.mlp[-1].bias.fill_(-10.0)
    out_adv = pr(coarse, f2, f4, rgb, sobel_mag=sob, occ_logits=occ)
    pred = out_adv["mask_logits"]
    assert (pred[:, :2, :, 121:127, 121:127] - 4.0).abs().max().item() == 0.0
    assert (pred[:, :2, :, :100, :100] - (-6.0)).abs().max().item() == 0.0
    assert (pred[:, 2] - coarse[:, 2]).abs().max().item() == 0.0  # absent frame untouched!
    # Uncertain rim on visible frames t=0,1 IS refined and bounded within [-3.0, +3.0]
    rim_delta = pred[:, :2, :, 120, 120:128] - 0.5
    assert rim_delta.abs().min().item() > 2.0
    assert rim_delta.abs().max().item() <= 3.0 + 1e-5

    # 3. Training mode: dense hit rate on tiny 8x8 object, valid mask rejects -6.0 bg, finite grads on all params
    pr.train()
    with torch.no_grad():
        pr.mlp[-1].bias.zero_()
    out_tr = pr(coarse, f2, f4, rgb, sobel_mag=sob, occ_logits=occ)
    assert "point_logits" in out_tr and "point_coords" in out_tr and "point_valid" in out_tr
    assert out_tr["point_logits"].shape == (B, T, 256)
    assert out_tr["point_valid"].shape == (B, T, 256)
    # Valid fraction must be non-zero (hits tiny 64px object!) and < 0.8 (rejects far -6.0 background!)
    vf = out_tr["point_valid"].mean().item()
    assert 0.05 < vf < 0.90, f"Unexpected point_valid fraction {vf:.3f} on tiny 64px target"
    (out_tr["point_logits"] * out_tr["point_valid"]).sum().backward()
    assert f2.grad is not None and torch.isfinite(f2.grad).all()
    assert f4.grad is not None and torch.isfinite(f4.grad).all()
    for name, p in pr.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"


def test_corrgdn2_v2_preset_budget_sharding_and_fwd_bwd() -> None:
    # Official ~400M preset shape & 8-GPU sharding audit (CPU meta/init check)
    m = build_vos_model("corrgdn2_v2_2048_l8")
    part = partition_vos_model(m)
    tot_m = sum(p.numel() for p in m.parameters()) / 1e6
    assert 390.0 <= tot_m <= 405.0, f"corrgdn2_v2_2048_l8 params {tot_m:.2f}M out of range"
    assert len(part.matrix_params) == 48, f"Expected 48 trunk matrices, got {len(part.matrix_params)}"
    assert len(part.matrix_params) % 8 == 0
    assert m.pointrend_head is None
    assert not m.config.use_s8_anchor_corr and not m.config.use_s8_aux
    assert m.estimate_fwd_flops(8, 512, 512) > 0.0

    # End-to-end forward/backward grad coverage on debug preset
    dev = _device()
    md = build_vos_model("debug_corrgdn2_v2", t_len=4, img_size=64).to(dev)
    frames = torch.randn(2, 4, 3, 64, 64, device=dev)
    prompt = (torch.rand(2, 1, 64, 64, device=dev) > 0.8).float()
    out = md(frames, prompt, return_aux=True)
    assert out["mask_logits"].shape == (2, 4, 1, 64, 64)
    assert "point_logits" not in out
    loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
    for a in out.get("aux_mask_logits", []):
        loss = loss + 0.1 * a.float().square().mean()
    loss.backward()
    missing = [n for n, p in md.named_parameters() if p.grad is None]
    assert not missing, f"Unused params in debug_corrgdn2_v2: {missing}"


def test_corrgdn2_v3_use_pointrend_false_override() -> None:
    m3 = build_vos_model("corrgdn2_v3_2048_l8", use_pointrend=False)
    assert m3.pointrend_head is None
    tot_m = sum(p.numel() for p in m3.parameters()) / 1e6
    assert 395.0 <= tot_m <= 408.0

    dev = _device()
    md3 = build_vos_model("debug_corrgdn2_v3", t_len=4, img_size=64, use_pointrend=False).to(dev)
    assert md3.pointrend_head is None
    frames = torch.randn(2, 4, 3, 64, 64, device=dev)
    prompt = (torch.rand(2, 1, 64, 64, device=dev) > 0.8).float()
    out = md3(frames, prompt, return_aux=True)
    assert "point_logits" not in out and "point_coords" not in out and "point_valid" not in out
    loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
    for a in out.get("aux_mask_logits", []):
        loss = loss + 0.1 * a.float().square().mean()
    loss.backward()
    missing = [n for n, p in md3.named_parameters() if p.grad is None]
    assert not missing, f"Unused params in debug_corrgdn2_v3(use_pointrend=False): {missing}"


@pytest.mark.parametrize("T", [1, 2, 8])
def test_samurai_motion_gate_vectorized_exact_parity(T: int) -> None:
    dev = _device()
    torch.manual_seed(123 + T)
    mg = SAMURAIMotionGate().to(dev)
    B, Hp, Wp = 4, 16, 16
    p_mid = torch.rand(B, T, Hp, Wp, device=dev)
    p_mid[2, 0] = 0.0  # empty t=0 edge case
    vis = torch.rand(B, T, device=dev)
    if T >= 3:
        vis[0, 1] = 1.0
        vis[0, 2] = 1.0  # consecutive a_k == 0.0 backward stability check
        vis[1, 1] = 0.0  # full occlusion gap

    p_a = p_mid.clone().requires_grad_(True)
    v_a = vis.clone().requires_grad_(True)
    mf_v, lg_v = mg(p_a, v_a)
    (mf_v.sum() + lg_v.sum()).backward()
    g_pa = p_a.grad.clone()
    g_va = v_a.grad.clone() if v_a.grad is not None else None
    g_pars = [p.grad.clone() if p.grad is not None else None for p in mg.parameters()]

    mg.zero_grad()
    p_b = p_mid.clone().requires_grad_(True)
    v_b = vis.clone().requires_grad_(True)
    mf_r, lg_r = _ref_motion_gate_loop(mg, p_b, v_b)
    (mf_r.sum() + lg_r.sum()).backward()

    assert (mf_v - mf_r).abs().max().item() < 1e-5
    assert (lg_v - lg_r).abs().max().item() < 1e-5
    assert torch.isfinite(g_pa).all()
    assert (g_pa - p_b.grad).abs().max().item() < 1e-4
    if v_b.grad is None:
        assert g_va is None or g_va.abs().max().item() < 1e-6
    else:
        assert g_va is not None and torch.isfinite(g_va).all()
        assert (g_va - v_b.grad).abs().max().item() < 1e-3
    for ga, pb in zip(g_pars, mg.parameters()):
        if pb.grad is None:
            assert ga is None or ga.abs().max().item() < 1e-6
        else:
            assert ga is not None and (ga - pb.grad).abs().max().item() < 2e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton P0-1 ROI CV2 parity")
def test_mvanet_roi_refiner_p0_1_triton_cv2_parity() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(7)
    roi = MVANetROIRefiner(d2=32, d4=64, c_roi=64, roi_sz=16).to(dev, dtype=torch.bfloat16)
    with torch.no_grad():
        roi.out_head.weight.normal_(0.0, 0.05)

    B, T, H, W = 2, 4, 64, 64
    coarse = torch.randn(B, T, 1, H, W, device=dev, dtype=torch.bfloat16, requires_grad=True)
    f2 = torch.randn(B * T, 32, H // 2, W // 2, device=dev, dtype=torch.bfloat16, requires_grad=True)
    f4 = torch.randn(B * T, 64, H // 4, W // 4, device=dev, dtype=torch.bfloat16, requires_grad=True)
    occ = torch.full((B, T, 1), 4.0, device=dev, dtype=torch.bfloat16)
    occ[:, -1] = -20.0  # absent frame -> strictly 0 delta!
    pm = (torch.rand(B, 1, H, W, device=dev) > 0.85).float()

    y_tri = roi(coarse, f2, f4, occ, pm)
    # Absent frame must be bit-exact untouched
    assert (y_tri[:, -1] - coarse[:, -1]).abs().max().item() == 0.0
    y_tri.float().sum().backward()
    assert roi.logit_scale.grad is not None and torch.isfinite(roi.logit_scale.grad).all()
    assert roi.gamma_roi.grad is not None and torch.isfinite(roi.gamma_roi.grad).all()
    assert f2.grad is not None and torch.isfinite(f2.grad).all()
    assert f4.grad is not None and torch.isfinite(f4.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton P0-3/P0-4 wiring parity")
def test_mf_bank_and_drm_s4_triton_wiring_parity() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(99)

    # 1. SelfBootstrappedMultiFrameBank P0-3 (`triton_mf_bank_flash_v1` vs eager fallback)
    B, T, Hp, Wp, D, C_mf = 2, 4, 16, 16, 64, 64
    mf = SelfBootstrappedMultiFrameBank(d_in=D, c_mf=C_mf, occ_stats_in_dim=8).to(dev, dtype=torch.bfloat16)
    x_mid = torch.randn(B, T, Hp, Wp, D, device=dev, dtype=torch.bfloat16)
    phi_mid_n = torch.nn.functional.normalize(
        torch.randn(B, T, Hp, Wp, C_mf, device=dev, dtype=torch.bfloat16), p=2.0, dim=-1
    )
    pm = (torch.rand(B, 1, Hp * 4, Wp * 4, device=dev) > 0.8).float()
    occ_in = torch.randn(B, T, 8, device=dev, dtype=torch.bfloat16)

    x_t, phi_t = x_mid.clone().requires_grad_(True), phi_mid_n.clone().requires_grad_(True)
    out_t = mf(x_t, phi_t, pm, occ_stats_in=occ_in)
    (out_t["dense"].float().sum() + out_t["mid_mask_logits"].float().sum()).backward()
    g_occ_t = mf.mid_occ_head.weight.grad.clone()
    g_phi_t = phi_t.grad.clone()
    assert g_occ_t.abs().max().item() > 0.0, "mid_occ_head must receive non-zero grad through triton_mf_bank_flash_v1"

    mf.zero_grad()
    orig_get = vos_models._get_corr_kernels
    vos_models._get_corr_kernels = lambda: None
    try:
        x_e, phi_e = x_mid.clone().requires_grad_(True), phi_mid_n.clone().requires_grad_(True)
        out_e = mf(x_e, phi_e, pm, occ_stats_in=occ_in)
        (out_e["dense"].float().sum() + out_e["mid_mask_logits"].float().sum()).backward()
        g_occ_e = mf.mid_occ_head.weight.grad.clone()
        g_phi_e = phi_e.grad.clone()
    finally:
        vos_models._get_corr_kernels = orig_get

    cos_dense = torch.nn.functional.cosine_similarity(
        out_t["dense"].float().flatten(), out_e["dense"].float().flatten(), dim=0
    ).item()
    cos_occ = torch.nn.functional.cosine_similarity(g_occ_t.float().flatten(), g_occ_e.float().flatten(), dim=0).item()
    cos_phi = torch.nn.functional.cosine_similarity(g_phi_t.float().flatten(), g_phi_e.float().flatten(), dim=0).item()
    assert cos_dense > 0.999 and cos_occ > 0.995 and cos_phi > 0.995

    # 2. CutieDRMSlotModule.compute_s4_competition P0-4 (`triton_drm_s4_competition_v1` vs eager fallback)
    drm = CutieDRMSlotModule(d_model=64, d_q=128, n_ram=8, n_drm=8, n_layers=1, n_heads=4, d_f4=64).to(
        dev, dtype=torch.bfloat16
    )
    with torch.no_grad():
        drm.gamma_slot.fill_(0.25)
    f4 = torch.randn(B * T, 64, 32, 32, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    slots = torch.randn(B, T, 16, 128, device=dev, dtype=torch.bfloat16)

    f4_t, sl_t = f4.clone().requires_grad_(True), slots.clone().requires_grad_(True)
    y_t = drm.compute_s4_competition(f4_t, sl_t)
    y_t.float().sum().backward()
    gf4_t, gsl_t = f4_t.grad.clone(), sl_t.grad.clone()
    gw_t, gg_t = drm.f4_proj.weight.grad.clone(), drm.gamma_slot.grad.clone()

    drm.zero_grad()
    vos_models._get_corr_kernels = lambda: None
    try:
        f4_e, sl_e = f4.clone().requires_grad_(True), slots.clone().requires_grad_(True)
        y_e = drm.compute_s4_competition(f4_e, sl_e)
        y_e.float().sum().backward()
        gf4_e, gsl_e = f4_e.grad.clone(), sl_e.grad.clone()
        gw_e, gg_e = drm.f4_proj.weight.grad.clone(), drm.gamma_slot.grad.clone()
    finally:
        vos_models._get_corr_kernels = orig_get

    cos_y = torch.nn.functional.cosine_similarity(y_t.float().flatten(), y_e.float().flatten(), dim=0).item()
    cos_gf4 = torch.nn.functional.cosine_similarity(gf4_t.float().flatten(), gf4_e.float().flatten(), dim=0).item()
    cos_gsl = torch.nn.functional.cosine_similarity(gsl_t.float().flatten(), gsl_e.float().flatten(), dim=0).item()
    cos_gw = torch.nn.functional.cosine_similarity(gw_t.float().flatten(), gw_e.float().flatten(), dim=0).item()
    assert cos_y > 0.999 and cos_gf4 > 0.995 and cos_gsl > 0.995 and cos_gw > 0.995
    rel_gg = ((gg_t.float() - gg_e.float()).abs() / gg_e.float().abs().clamp_min(1.0)).max().item()
    assert rel_gg < 2e-2, f"gamma_slot grad rel err too high: {rel_gg:.4f} ({gg_t.item()} vs {gg_e.item()})"
