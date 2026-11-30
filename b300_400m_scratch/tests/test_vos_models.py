"""Gen 6C VOS model tests (`PointRendHead` tiny-object safety, `corrgdn2_v2_2048_l8`, `SAMURAIMotionGate`, `MVANetROIRefiner` P0-1, Triton `MFBank`/`DRM` wiring)."""

from __future__ import annotations

import math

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


# =============================================================================
# Gen 6D Drop-In Speedup + 3:1 Architecture Sprint Tests
# =============================================================================


def test_gen6d_3to1_presets_budget_sharding_rmsnorm2d_and_channels_last() -> None:
    pat_3to1 = ("H", "G", "G", "A", "H", "G", "G", "A")
    presets = [
        ("corrgdn2_3to1_v2_2048_l8", pat_3to1, "gn", False, False),
        ("corrgdn2_3to1_asym_v2_2048_l8", pat_3to1, "rmsnorm2d", True, False),
        ("corrgdn2_3to1_mfbank_2048_l8", pat_3to1, "rmsnorm2d", True, True),
    ]
    flops_by_name: dict[str, float] = {}
    for name, pat, expect_norm, expect_asym, expect_mf in presets:
        m = build_vos_model(name)
        part = partition_vos_model(m)
        tot_m = sum(p.numel() for p in m.parameters()) / 1e6
        assert 390.0 <= tot_m <= 405.0, f"{name} params {tot_m:.2f}M out of ~400M budget"
        assert m.config.layer_pattern == pat
        assert m.config.stem_norm == expect_norm
        assert m.config.asym_kv_pool is expect_asym
        assert m.config.use_mf_bank is expect_mf
        assert m.config.use_motion_gate is expect_mf
        assert not m.config.use_cutie_drm and not m.config.use_pointrend
        assert not m.config.use_s8_anchor_corr and not m.config.use_s8_aux
        assert m.config.num_registers + m.config.delta_num_anchors == 8
        assert len(part.matrix_params) == 48, f"{name}: expected 48 trunk matrices, got {len(part.matrix_params)}"
        assert len(part.matrix_params) % 8 == 0

        if expect_norm == "rmsnorm2d":
            # Zero GroupNorm remaining in stem/corr_enc/decoder; all RMSNorm2D weights routed to aux_no_wd
            for sub_name in ("stem", "corr_enc", "decoder"):
                sub = getattr(m, sub_name)
                gns = [n for n, mod in sub.named_modules() if isinstance(mod, torch.nn.GroupNorm)]
                assert not gns, f"{name}.{sub_name} still has GroupNorms: {gns}"
            rms2d_ids = {
                id(mod.weight)
                for mod in m.modules()
                if isinstance(mod, vos_models.RMSNorm2D)
            }
            assert len(rms2d_ids) >= 10, f"{name}: expected >=10 RMSNorm2D layers, got {len(rms2d_ids)}"
            no_wd_ids = {id(p) for _, p in part.vos_aux_groups["aux_no_wd"]}
            assert rms2d_ids.issubset(no_wd_ids), f"{name}: some RMSNorm2D weights missed aux_no_wd"

        # Channels-last conversion folds ALL 4D Conv2d (including 1x1!) and preserves nn.Parameter identities
        pre_ids = {n: id(p) for n, p in m.named_parameters()}
        m.enable_channels_last_conv()
        post_ids = {n: id(p) for n, p in m.named_parameters()}
        assert pre_ids == post_ids, f"{name}: enable_channels_last_conv mutated parameter identities"
        non_cl_4d = [
            f"{sub_n}.{mn}"
            for sub_n in ("stem", "corr_enc", "decoder")
            for mn, mod in getattr(m, sub_n).named_modules()
            if isinstance(mod, torch.nn.Conv2d)
            and mod.weight.ndim == 4
            and not mod.weight.is_contiguous(memory_format=torch.channels_last)
        ]
        assert not non_cl_4d, f"{name}: non-channels-last Conv2d weights remain: {non_cl_4d}"

        flops_by_name[name] = m.estimate_fwd_flops(8, 512, 512)
        assert flops_by_name[name] > 0.0

    assert flops_by_name["corrgdn2_3to1_asym_v2_2048_l8"] < flops_by_name["corrgdn2_3to1_v2_2048_l8"]


@pytest.mark.parametrize("T", [1, 4])
def test_gen6d_zero_copy_p4_and_rmsnorm2d_bf16_parity(T: int) -> None:
    dev = _device()
    torch.manual_seed(42 + T)
    stem = vos_models.HighResBoundaryStem(c2=32, c4=64, norm_type="rmsnorm2d").to(dev)
    frames = torch.randn(2, T, 3, 64, 64, device=dev, requires_grad=True)
    prompt = (torch.rand(2, 1, 64, 64, device=dev) > 0.7).float()

    # Compare zero-copy slice-add output against reference zeros_like formulation
    if dev.type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f2, f4 = stem(frames, prompt)
        assert f2.dtype == torch.bfloat16, f"RMSNorm2D stem f2 leaked dtype {f2.dtype}"
        assert f4.dtype == torch.bfloat16, f"RMSNorm2D stem f4 leaked dtype {f4.dtype}"
    else:
        f2, f4 = stem(frames, prompt)

    with torch.no_grad():
        B, T_, C, H, W = frames.shape
        x = frames.reshape(B * T_, C, H, W)
        if dev.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f2_ref = stem.s2_blk(stem.s2_in(x))
                f4_raw = stem.s4_blk(stem.s4_in(f2_ref))
                p4 = stem.prompt_s4(prompt.to(dtype=f4_raw.dtype))
                p4_pad = torch.zeros_like(f4_raw.view(B, T_, *f4_raw.shape[1:]))
                p4_pad[:, 0] = p4.to(dtype=f4_raw.dtype)
                f4_ref = f4_raw + p4_pad.reshape(B * T_, *f4_raw.shape[1:])
        else:
            f2_ref = stem.s2_blk(stem.s2_in(x))
            f4_raw = stem.s4_blk(stem.s4_in(f2_ref))
            p4 = stem.prompt_s4(prompt.to(dtype=f4_raw.dtype))
            p4_pad = torch.zeros_like(f4_raw.view(B, T_, *f4_raw.shape[1:]))
            p4_pad[:, 0] = p4.to(dtype=f4_raw.dtype)
            f4_ref = f4_raw + p4_pad.reshape(B * T_, *f4_raw.shape[1:])
    assert torch.equal(f4, f4_ref), "Zero-copy p4 slice-add must be bit-identical to zeros_like pad"
    (f2.float().sum() + f4.float().sum()).backward()
    assert frames.grad is not None and torch.isfinite(frames.grad).all()
    for n, p in stem.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on stem.{n}"


@pytest.mark.parametrize("preset", ["debug_corrgdn2_3to1_asym", "debug_corrgdn2_3to1_mfbank"])
def test_gen6d_debug_3to1_presets_fwd_bwd_grad_coverage(preset: str) -> None:
    dev = _device()
    torch.manual_seed(17)
    m = build_vos_model(preset, t_len=4, img_size=64).to(dev)
    m.enable_channels_last_conv()
    frames = torch.randn(2, 4, 3, 64, 64, device=dev)
    prompt = (torch.rand(2, 1, 64, 64, device=dev) > 0.8).float()
    if dev.type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(frames, prompt, return_aux=True)
    else:
        out = m(frames, prompt, return_aux=True)
    assert out["mask_logits"].shape == (2, 4, 1, 64, 64)
    assert torch.isfinite(out["mask_logits"]).all()
    loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
    for a in out.get("aux_mask_logits", []):
        loss = loss + 0.1 * a.float().square().mean()
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing, f"Unused params in {preset}: {missing}"
    nonfinite = [n for n, p in m.named_parameters() if not torch.isfinite(p.grad).all()]
    assert not nonfinite, f"Non-finite grads in {preset}: {nonfinite}"


def test_compilable_vos_loss_exact_parity_and_dynamic_ohem() -> None:
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.regional_compile import CompilableVOSLoss

    dev = _device()
    torch.manual_seed(2026)
    eager_loss = VOSLoss(
        loss_version="v2",
        ohem_weight=1.0,
        ohem_top_frac=0.5,
        lovasz_weight=1.0,
        tversky_weight=0.75,
        empty_max_logit_weight=0.25,
        joint_empty_weight=0.25,
        occ_weight=0.5,
        aux_weight=0.4,
        corr_aux_weight=0.1,
        pointrend_weight=0.5,
    )
    comp_loss = CompilableVOSLoss(eager_loss, device=dev, compile_core=False)

    B, T, H, W = 2, 4, 32, 32
    masks_gt = (torch.rand(B, T, 1, H, W, device=dev) > 0.75).float()
    masks_gt[1, 2] = 0.0  # empty occluded frame

    base_logits = torch.randn(B, T, 1, H, W, device=dev)
    base_occ = torch.randn(B, T, 1, device=dev)
    base_aux = [torch.randn(B, T, 1, H // 4, W // 4, device=dev)]

    for frac in (1.0, 0.5, 0.25):
        eager_loss.set_ohem_top_frac(frac)
        comp_loss.set_ohem_top_frac(frac)

        l_e = base_logits.clone().requires_grad_(True)
        o_e = base_occ.clone().requires_grad_(True)
        a_e = [t.clone().requires_grad_(True) for t in base_aux]
        loss_e, m_e = eager_loss(l_e, masks_gt, occ_logits=o_e, aux_mask_logits=a_e, return_metrics=True)
        loss_e.backward()

        l_c = base_logits.clone().requires_grad_(True)
        o_c = base_occ.clone().requires_grad_(True)
        a_c = [t.clone().requires_grad_(True) for t in base_aux]
        loss_c, m_c = comp_loss(l_c, masks_gt, occ_logits=o_c, aux_mask_logits=a_c, return_metrics=True)
        loss_c.backward()

        assert abs(loss_e.item() - loss_c.item()) < 1e-4, f"frac={frac} loss mismatch: {loss_e.item()} vs {loss_c.item()}"
        for k in ("loss_total", "loss_bce_focal", "loss_dice", "loss_occ", "loss_empty", "loss_joint_empty", "loss_aux"):
            if k in m_e and k in m_c:
                diff = abs(float(m_e[k]) - float(m_c[k]))
                assert diff < 1e-4, f"frac={frac} key={k} mismatch: eager={m_e[k]} vs comp={m_c[k]}"
        assert (l_e.grad - l_c.grad).abs().max().item() < 1e-4
        assert (o_e.grad - o_c.grad).abs().max().item() < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for regional torch.compile")
@pytest.mark.parametrize("preset", ["debug_corrgdn2_3to1_asym", "debug_corrgdn2_3to1_mfbank"])
def test_regional_compile_fullgraph_no_orig_mod_and_eval_eager_guard(preset: str) -> None:
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.regional_compile import apply_regional_compile, eval_eager_guard

    dev = torch.device("cuda")
    torch.manual_seed(31)
    m = build_vos_model(preset, t_len=4, img_size=96).to(dev)
    crit = VOSLoss(
        loss_version="v2",
        ohem_weight=1.0,
        ohem_top_frac=0.5,
        lovasz_weight=1.0,
        tversky_weight=0.75,
        empty_max_logit_weight=0.25,
        joint_empty_weight=0.25,
        occ_weight=0.5,
        aux_weight=0.4,
    )
    m, comp_crit = apply_regional_compile(
        m,
        criterion=crit,
        mode="default",
        patch_1x1_channels_last=True,
        fullgraph=True,
    )
    report = m._regional_compile_report
    assert report.compiled_criterion is True
    assert report.channels_last_1x1_convs > 20
    assert len(report.compiled_regions) >= 4
    assert not any("blocks." in r for r in report.compiled_regions), "blocks must stay eager for BF16 cooldown"
    assert not any("_orig_mod" in k for k in m.state_dict()), "in-place compile must not add _orig_mod keys"

    frames = torch.randn(2, 4, 3, 64, 64, device=dev)
    prompt = (torch.rand(2, 1, 64, 64, device=dev) > 0.8).float()
    masks_gt = (torch.rand(2, 4, 1, 64, 64, device=dev) > 0.8).float()
    masks_gt[1, 2] = 0.0

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m(frames, prompt, return_aux=True)
        loss, _metrics = comp_crit(
            out["mask_logits"],
            masks_gt,
            occ_logits=out.get("occ_logits"),
            aux_mask_logits=out.get("aux_mask_logits"),
            return_metrics=True,
        )
    loss.backward()
    assert torch.isfinite(loss).all()

    # Variable-aspect eval under eval_eager_guard must execute cleanly with zero cache pollution
    m.eval()
    with torch.no_grad(), eval_eager_guard(m), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for h, w in ((64, 64), (64, 96), (96, 64), (48, 80)):
            ev_out = m(
                torch.randn(1, 3, 3, h, w, device=dev),
                (torch.rand(1, 1, h, w, device=dev) > 0.8).float(),
            )
            assert ev_out["mask_logits"].shape == (1, 3, 1, h, w)
            assert torch.isfinite(ev_out["mask_logits"]).all()

    # Post-eval train step resumes seamlessly on the cached compiled regions
    m.train()
    m.zero_grad()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out2 = m(frames, prompt, return_aux=True)
        loss2, _ = comp_crit(
            out2["mask_logits"],
            masks_gt,
            occ_logits=out2.get("occ_logits"),
            aux_mask_logits=out2.get("aux_mask_logits"),
            return_metrics=True,
        )
    loss2.backward()
    assert torch.isfinite(loss2).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for native MXFP8 fused dispatch")
def test_native_fp8_fused_dispatch_and_bf16_cooldown_parity() -> None:
    from second_opt.vos import fp8_fused
    from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8, set_fp8_enabled

    dev = torch.device("cuda")
    torch.manual_seed(77)

    for kind, asym in (("A", False), ("A", True), ("G", False), ("H", False)):
        blk = vos_models.VOSHybridBlock(
            d_model=256,
            d_ff=512,
            kind=kind,
            l_cache=(4, 8, 8),
            mlp_type="relu2",
            head_dim=64,
            film_mode="none",
            asym_kv_pool=asym,
            asym_kv_min_hw=0,
        ).to(dev)
        replace_linear_with_fp8(
            blk,
            FP8Config(recipe="mxfp8", min_in_features=128, min_dim=128, min_m=64, fp8_eval=False),
        )
        assert type(blk) is vos_models.VOSHybridBlock
        assert type(blk.mlp) is vos_models.VOSMLP

        x = torch.randn(2, 4, 8, 8, 256, device=dev, dtype=torch.bfloat16)
        assert fp8_fused.can_use_fused_add_rmsnorm_mlp(blk.norm2, blk.mlp, x) == (True, True)
        if asym:
            assert not fp8_fused.can_use_fused_rmsnorm_qkv(blk.norm1, blk.mixer, x)
            assert fp8_fused.can_use_fused_rmsnorm_asym_qkv(blk.norm1, blk.mixer, x, thw=(4, 8, 8))
        elif hasattr(blk.mixer, "_forward_from_qkv"):
            assert fp8_fused.can_use_fused_rmsnorm_qkv(blk.norm1, blk.mixer, x)

        # Fused MXFP8 fwd+bwd vs unfused FP8Linear reference (by disabling _get_fp8_fused temporarily)
        x_f = x.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_f = blk(x_f)
        y_f.float().sum().backward()
        gx_f = x_f.grad.clone()
        gw1_f = blk.mlp.w1.weight.grad.clone()

        blk.zero_grad()
        orig_get = vos_models._get_fp8_fused
        vos_models._get_fp8_fused = lambda: None
        try:
            x_u = x.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_u = blk(x_u)
            y_u.float().sum().backward()
            gx_u = x_u.grad.clone()
            gw1_u = blk.mlp.w1.weight.grad.clone()
        finally:
            vos_models._get_fp8_fused = orig_get

        cos_y = torch.nn.functional.cosine_similarity(y_f.float().flatten(), y_u.float().flatten(), dim=0).item()
        cos_gx = torch.nn.functional.cosine_similarity(gx_f.float().flatten(), gx_u.float().flatten(), dim=0).item()
        cos_gw1 = torch.nn.functional.cosine_similarity(gw1_f.float().flatten(), gw1_u.float().flatten(), dim=0).item()
        assert cos_y > 0.995 and cos_gx > 0.99 and cos_gw1 > 0.99, (
            f"kind={kind} asym={asym} parity failed: cos_y={cos_y:.4f} cos_gx={cos_gx:.4f} cos_gw1={cos_gw1:.4f}"
        )

        # Single source of truth BF16 cooldown: set_fp8_enabled(False) disables ALL fused MXFP8 paths!
        set_fp8_enabled(blk, False)
        assert fp8_fused.can_use_fused_add_rmsnorm_mlp(blk.norm2, blk.mlp, x) == (False, False)
        assert fp8_fused.can_use_fused_rmsnorm_qkv(blk.norm1, blk.mixer, x) is False
        assert fp8_fused.can_use_fused_rmsnorm_asym_qkv(blk.norm1, blk.mixer, x, thw=(4, 8, 8)) is False
        assert fp8_fused.can_use_fused_relu2_mxfp8_mlp(blk.mlp, x) is False
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_cd = blk(x)
            vos_models._get_fp8_fused = lambda: None
            try:
                y_cd_ref = blk(x)
            finally:
                vos_models._get_fp8_fused = orig_get
        assert torch.equal(y_cd, y_cd_ref), f"kind={kind} asym={asym}: BF16 cooldown must be bit-exact"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for compiled RMSNorm2D regression test")
@pytest.mark.parametrize("preset", ["corrgdn2_3to1_asym_v2_2048_l8", "corrgdn2_3to1_mfbank_2048_l8"])
def test_gen6d_rmsnorm2d_compiled_512_zero_nan_and_zero_stride_mismatch(preset: str) -> None:
    """Exact #611 regression test: 397M RMSNorm2D presets + MXFP8 + regional_compile @ 512^2 -> 0 NaN grads & 0 4D stride mismatches."""
    from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8
    from second_opt.vos.regional_compile import apply_regional_compile

    dev = torch.device("cuda")
    torch._dynamo.reset()
    torch.manual_seed(0)
    m = build_vos_model(preset, t_len=8, img_size=512).to(dev)
    m.enable_channels_last_conv()
    replace_linear_with_fp8(
        m, FP8Config(recipe="mxfp8", min_in_features=1024, min_dim=1024, min_m=4096, fp8_eval=False)
    )
    m = apply_regional_compile(m, criterion=None, mode="default", patch_1x1_channels_last=True, fullgraph=True)

    frames = torch.randn(4, 8, 3, 512, 512, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(4, 1, 512, 512, device=dev) > 0.85).float()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m(frames, prompt, return_aux=True)
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        for a in out.get("aux_mask_logits", []):
            loss = loss + 0.1 * a.float().square().mean()
    loss.backward()

    assert torch.isfinite(loss).all(), f"{preset}: non-finite loss"
    bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, f"{preset}: non-finite backward grads ({len(bad)}): {bad[:5]} ... {bad[-5:]}"
    mismatches = [
        (n, list(p.shape), list(p.stride()), list(p.grad.stride()))
        for n, p in m.named_parameters()
        if p.grad is not None and p.ndim == 4 and p.stride() != p.grad.stride()
    ]
    assert not mismatches, f"{preset}: 4D weight/grad stride mismatches (reducer.cpp:337): {mismatches}"
    del m
    torch.cuda.empty_cache()


# =============================================================================
# Gen 6E (`S5b` Flat-Reg Concat, `GDN2-M3`, `2-Tap Decoder`, 5 Clean-GN Presets)
# =============================================================================


def test_gen6e_five_presets_budget_sharding_and_config_flags() -> None:
    from second_opt.distributed import build_sharding_plan

    pat_3to1 = ("H", "G", "G", "A", "H", "G", "G", "A")
    specs = [
        ("corrgdn2_3to1_mfbank_gn_2048_l8", False, False, False, True),
        ("corrgdn2_3to1_asym_gn_2048_l8", True, False, False, False),
        ("corrgdn2_m3_3to1_v2_2048_l8", False, True, False, False),
        ("corrgdn2_m3_3to1_mfbank_gn_2048_l8", False, True, False, True),
        ("corrgdn2_3to1_mfbank_2tap_2048_l8", False, False, True, True),
    ]
    for name, expect_asym, expect_m3, expect_2tap, expect_mf in specs:
        m = build_vos_model(name)
        part = partition_vos_model(m)
        tot_m = sum(p.numel() for p in m.parameters()) / 1e6
        assert 390.0 <= tot_m <= 405.0, f"{name}: {tot_m:.2f}M outside ~400M budget"
        assert m.config.layer_pattern == pat_3to1
        assert m.config.stem_norm == "gn"
        assert m.config.asym_kv_pool is expect_asym
        assert m.config.use_m3 is expect_m3
        assert m.config.two_tap_decoder is expect_2tap
        assert m.config.use_mf_bank is expect_mf
        assert m.config.use_motion_gate is expect_mf
        assert not m.config.use_s8_anchor_corr and not m.config.use_s8_aux
        assert not m.config.use_cutie_drm and not m.config.use_pointrend
        assert m.config.num_registers + m.config.delta_num_anchors == 8
        assert len(part.matrix_params) == 48, f"{name}: expected 48 trunk matrices, got {len(part.matrix_params)}"
        plan = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
        assert plan.is_uniform_numel(), f"{name}: non-uniform 8-GPU sharding numel"
        assert [len(s) for s in plan.specs_by_rank] == [6] * 8

        if expect_2tap:
            assert m.tap_indices == [3, 7]
            assert len(m.decoder.tap_projs) == 2
            assert len(m.decoder.aux_heads) == 1
        else:
            assert m.tap_indices == [1, 3, 5, 7]
            assert len(m.decoder.tap_projs) == 4

        pre_ids = {n: id(p) for n, p in m.named_parameters()}
        m.enable_channels_last_conv()
        assert pre_ids == {n: id(p) for n, p in m.named_parameters()}
        non_cl = [
            f"{sub_n}.{mn}"
            for sub_n in ("stem", "patch_embed", "corr_enc", "decoder")
            for mn, mod in getattr(m, sub_n).named_modules()
            if isinstance(mod, torch.nn.Conv2d)
            and mod.weight.ndim == 4
            and not mod.weight.is_contiguous(memory_format=torch.channels_last)
        ]
        assert not non_cl, f"{name}: non-channels-last Conv2d weights remain: {non_cl}"


@pytest.mark.parametrize(
    "preset",
    [
        "debug_corrgdn2_v2",
        "debug_corrgdn2_3to1_asym",
        "debug_corrgdn2_m3_3to1_mfbank",
        "debug_corrgdn2_3to1_mfbank_2tap",
    ],
)
@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_gen6e_s5b_flat_register_concat_exact_parity(preset: str, grad_ckpt: bool) -> None:
    """Bit-exact fwd+bwd parity of S5b `gaa_flat_concat` vs per-block concat + 100% grad coverage."""
    dev = _device()
    torch.manual_seed(101)
    m = build_vos_model(preset, t_len=4, img_size=64, grad_checkpoint=grad_ckpt).to(dev)
    frames = torch.randn(2, 4, 3, 64, 64, device=dev)
    prompt = (torch.rand(2, 1, 64, 64, device=dev) > 0.8).float()

    # 1. Flat register concat (S5b default)
    m._use_flat_reg_concat = True
    f_a = frames.clone().requires_grad_(True)
    out_a = m(f_a, prompt, return_aux=True)
    loss_a = out_a["mask_logits"].float().square().mean() + out_a["occ_logits"].float().square().mean()
    for a in out_a.get("aux_mask_logits", []):
        loss_a = loss_a + 0.1 * a.float().square().mean()
    loss_a.backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing, f"{preset} (ckpt={grad_ckpt}): unused params {missing}"
    grads_a = {n: p.grad.detach().clone() for n, p in m.named_parameters()}
    gf_a = f_a.grad.detach().clone()

    # 2. Legacy per-block register concat reference
    m.zero_grad(set_to_none=True)
    m._use_flat_reg_concat = False
    f_b = frames.clone().requires_grad_(True)
    out_b = m(f_b, prompt, return_aux=True)
    loss_b = out_b["mask_logits"].float().square().mean() + out_b["occ_logits"].float().square().mean()
    for a in out_b.get("aux_mask_logits", []):
        loss_b = loss_b + 0.1 * a.float().square().mean()
    loss_b.backward()

    assert (out_a["mask_logits"] - out_b["mask_logits"]).abs().max().item() < 1e-5
    assert (out_a["occ_logits"] - out_b["occ_logits"]).abs().max().item() < 1e-5
    assert (gf_a - f_b.grad).abs().max().item() < 1e-4
    for n, p in m.named_parameters():
        diff = (grads_a[n] - p.grad).abs().max().item()
        assert diff < 1e-4, f"{preset} (ckpt={grad_ckpt}) param {n} grad diff {diff:.2e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Gen 6E 512^2 compiled verification")
@pytest.mark.parametrize(
    "preset",
    [
        "corrgdn2_3to1_mfbank_gn_2048_l8",
        "corrgdn2_3to1_asym_gn_2048_l8",
        "corrgdn2_m3_3to1_v2_2048_l8",
        "corrgdn2_m3_3to1_mfbank_gn_2048_l8",
        "corrgdn2_3to1_mfbank_2tap_2048_l8",
    ],
)
def test_gen6e_five_presets_512_compiled_zero_nan_and_zero_stride_mismatch(preset: str) -> None:
    """Verify all 5 Gen 6E ~400M presets under MXFP8 + regional_compile + eval_eager_guard at 512^2."""
    from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8
    from second_opt.vos.regional_compile import apply_regional_compile, eval_eager_guard

    dev = torch.device("cuda")
    torch._dynamo.reset()
    torch.manual_seed(0)
    m = build_vos_model(preset, t_len=8, img_size=512).to(dev)
    m.enable_channels_last_conv()
    replace_linear_with_fp8(
        m, FP8Config(recipe="mxfp8", min_in_features=1024, min_dim=1024, min_m=4096, fp8_eval=False)
    )
    m = apply_regional_compile(m, criterion=None, mode="default", patch_1x1_channels_last=True, fullgraph=True)

    frames = torch.randn(2, 8, 3, 512, 512, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 512, 512, device=dev) > 0.85).float()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m(frames, prompt, return_aux=True)
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        for a in out.get("aux_mask_logits", []):
            loss = loss + 0.1 * a.float().square().mean()
    loss.backward()

    assert torch.isfinite(loss).all(), f"{preset}: non-finite loss"
    bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, f"{preset}: non-finite grads ({len(bad)}): {bad[:5]}"
    mismatches = [
        (n, list(p.shape), list(p.stride()), list(p.grad.stride()))
        for n, p in m.named_parameters()
        if p.grad is not None and p.ndim == 4 and p.stride() != p.grad.stride()
    ]
    assert not mismatches, f"{preset}: 4D stride mismatches: {mismatches}"

    m.eval()
    with torch.no_grad(), eval_eager_guard(m), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ev = m(torch.randn(1, 4, 3, 384, 512, device=dev, dtype=torch.bfloat16), (torch.rand(1, 1, 384, 512, device=dev) > 0.8).float())
        assert ev["mask_logits"].shape == (1, 4, 1, 384, 512) and torch.isfinite(ev["mask_logits"]).all()

    del m
    torch.cuda.empty_cache()


# =============================================================================
# Gen 6E 600s Mega-Showdown: 4 Super-Presets, `MFBank` `t_prev_vis`, & `_pre_trunk_wait_fn`
# =============================================================================


def test_gen6e_four_super_presets_budget_sharding_and_pre_trunk_hook() -> None:
    """Verify all 4 new Clean-GN ~400M super-presets, 4 debug twins, and `_pre_trunk_wait_fn` on V2 & V3."""
    from second_opt.distributed import build_sharding_plan

    pat_3to1 = ("H", "G", "G", "A", "H", "G", "G", "A")
    specs = [
        ("corrgdn2_3to1_asym_mfbank_gn_2048_l8", "corr_gdn2_v3", True, False, False, True),
        ("corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8", "corr_gdn2_v3", True, True, False, True),
        ("corrgdn2_3to1_asym_mfbank_2tap_2048_l8", "corr_gdn2_v3", True, False, True, True),
        ("corrgdn2_m3_3to1_asym_2tap_2048_l8", "corr_4d_v2", True, True, True, False),
    ]
    for name, expect_fam, expect_asym, expect_m3, expect_2tap, expect_mf in specs:
        m = build_vos_model(name)
        part = partition_vos_model(m)
        tot_m = sum(p.numel() for p in m.parameters()) / 1e6
        assert 394.0 <= tot_m <= 400.0, f"{name}: {tot_m:.2f}M outside 394-400M budget"
        assert m.config.family == expect_fam
        assert m.config.layer_pattern == pat_3to1
        assert m.config.stem_norm == "gn"
        assert m.config.asym_kv_pool is expect_asym
        assert m.config.use_m3 is expect_m3
        assert m.config.two_tap_decoder is expect_2tap
        assert m.config.use_mf_bank is expect_mf
        assert m.config.num_registers + m.config.delta_num_anchors == 8
        assert getattr(m, "_pre_trunk_wait_fn", "MISSING") is None
        assert len(part.matrix_params) == 48, f"{name}: expected 48 trunk matrices, got {len(part.matrix_params)}"
        plan = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
        assert plan.is_uniform_numel(), f"{name}: non-uniform 8-GPU sharding numel"
        assert [len(s) for s in plan.specs_by_rank] == [6] * 8
        assert m.tap_indices == ([3, 7] if expect_2tap else [1, 3, 5, 7])
        pre_ids = {n: id(p) for n, p in m.named_parameters()}
        m.enable_channels_last_conv()
        assert pre_ids == {n: id(p) for n, p in m.named_parameters()}

    # Debug twins: full fwd+bwd 100% grad coverage + exact `_pre_trunk_wait_fn` ordering (after stem, before blocks[0])
    dev = _device()
    debug_presets = [
        "debug_corrgdn2_3to1_asym_mfbank_gn",
        "debug_corrgdn2_m3_3to1_asym_mfbank_gn",
        "debug_corrgdn2_3to1_asym_mfbank_2tap",
        "debug_corrgdn2_m3_3to1_asym_2tap",
    ]
    for dp in debug_presets:
        torch.manual_seed(654)
        dm = build_vos_model(dp, t_len=4, img_size=64).to(dev)
        events: list[str] = []
        h_stem = dm.stem.register_forward_hook(lambda _m, _i, _o: events.append("stem"))
        h_blk0 = dm.blocks[0].register_forward_pre_hook(lambda _m, _i: events.append("blocks[0]"))
        dm._pre_trunk_wait_fn = lambda: events.append("pre_trunk_wait")
        try:
            frames = torch.randn(2, 4, 3, 64, 64, device=dev)
            prompt = (torch.rand(2, 1, 64, 64, device=dev) > 0.8).float()
            out = dm(frames, prompt, return_aux=True)
            loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
            for a in out.get("aux_mask_logits", []):
                loss = loss + 0.1 * a.float().square().mean()
            loss.backward()
        finally:
            h_stem.remove()
            h_blk0.remove()
            dm._pre_trunk_wait_fn = None

        assert events == ["stem", "pre_trunk_wait", "blocks[0]"], f"{dp}: unexpected hook order {events}"
        missing = [n for n, p in dm.named_parameters() if p.grad is None]
        assert not missing, f"{dp}: missing grads {missing}"
        bad = [n for n, p in dm.named_parameters() if not torch.isfinite(p.grad).all()]
        assert not bad, f"{dp}: non-finite grads {bad}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Gen 6E 600s 512^2 compiled verification")
@pytest.mark.parametrize(
    "preset",
    [
        "corrgdn2_3to1_asym_mfbank_gn_2048_l8",
        "corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8",
        "corrgdn2_3to1_asym_mfbank_2tap_2048_l8",
        "corrgdn2_m3_3to1_asym_2tap_2048_l8",
    ],
)
def test_gen6e_four_super_presets_512_compiled_zero_nan_and_zero_stride_mismatch(preset: str) -> None:
    """Verify all 4 new ~400M super-presets under MXFP8 (min_m=2048) + regional_compile + eval_eager_guard + hook."""
    from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8
    from second_opt.vos.regional_compile import apply_regional_compile, eval_eager_guard

    dev = torch.device("cuda")
    torch._dynamo.reset()
    torch.manual_seed(0)
    m = build_vos_model(preset, t_len=8, img_size=512).to(dev)
    m.enable_channels_last_conv()
    replace_linear_with_fp8(
        m, FP8Config(recipe="mxfp8", min_in_features=1024, min_dim=1024, min_m=2048, fp8_eval=False)
    )
    m = apply_regional_compile(m, criterion=None, mode="default", patch_1x1_channels_last=True, fullgraph=True)

    wait_calls = [0]
    m._pre_trunk_wait_fn = lambda: wait_calls.__setitem__(0, wait_calls[0] + 1)

    frames = torch.randn(2, 8, 3, 512, 512, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 512, 512, device=dev) > 0.85).float()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m(frames, prompt, return_aux=True)
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        for a in out.get("aux_mask_logits", []):
            loss = loss + 0.1 * a.float().square().mean()
    loss.backward()

    assert wait_calls[0] == 1, f"{preset}: expected _pre_trunk_wait_fn called once, got {wait_calls[0]}"
    assert torch.isfinite(loss).all(), f"{preset}: non-finite loss"
    bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, f"{preset}: non-finite grads ({len(bad)}): {bad[:5]}"
    mismatches = [
        (n, list(p.shape), list(p.stride()), list(p.grad.stride()))
        for n, p in m.named_parameters()
        if p.grad is not None and p.ndim == 4 and p.stride() != p.grad.stride()
    ]
    assert not mismatches, f"{preset}: 4D stride mismatches: {mismatches}"

    m._pre_trunk_wait_fn = None
    m.eval()
    with torch.no_grad(), eval_eager_guard(m), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ev = m(torch.randn(1, 4, 3, 384, 512, device=dev, dtype=torch.bfloat16), (torch.rand(1, 1, 384, 512, device=dev) > 0.8).float())
        assert ev["mask_logits"].shape == (1, 4, 1, 384, 512) and torch.isfinite(ev["mask_logits"]).all()

    del m
    torch.cuda.empty_cache()


def test_mfbank_t_prev_vis_causal_occlusion_bridge_and_compile() -> None:
    """Verify `MFBank` `t_prev_vis` strictly causal selection across T={1,8,16}, occlusion gaps, grad flow, and fullgraph compile."""
    dev = _device()
    torch.manual_seed(655)
    c_mf = 32
    occ_dim = 8
    mf = vos_models.SelfBootstrappedMultiFrameBank(d_in=64, c_mf=c_mf, occ_stats_in_dim=occ_dim).to(dev)

    # Configure mid_occ_head so conf_raw[:, t] = sigmoid(occ_stats_in[:, t, 0]) exactly (deterministic control!)
    with torch.no_grad():
        mf.mid_occ_head.weight.zero_()
        mf.mid_occ_head.bias.zero_()
        mf.mid_occ_head.weight[0, c_mf] = 1.0

    captured: list[torch.Tensor] = []
    ck = vos_models._get_corr_kernels()
    flash_attr = (
        "triton_mf_bank_flash_q2"
        if (ck is not None and getattr(ck, "triton_mf_bank_flash_q2", None) is not None)
        else "triton_mf_bank_flash_v1"
    )
    orig_flash = getattr(ck, flash_attr, None) if ck is not None else None

    def _run_and_capture_prev_idx(conf_target: list[float]) -> torch.Tensor:
        T = len(conf_target)
        B, Hp, Wp = 1, 8, 8
        x_mid = torch.randn(B, T, Hp, Wp, 64, device=dev)
        phi_mid_n = torch.nn.functional.normalize(torch.randn(B, T, Hp, Wp, c_mf, device=dev), dim=-1)
        prompt = (torch.rand(B, 1, Hp * 4, Wp * 4, device=dev) > 0.7).float()
        occ_in = torch.zeros(B, T, occ_dim, device=dev)
        for t, c_val in enumerate(conf_target):
            c_clamped = min(max(c_val, 1e-4), 1.0 - 1e-4)
            occ_in[0, t, 0] = math.log(c_clamped / (1.0 - c_clamped))

        captured.clear()
        if ck is not None and orig_flash is not None and x_mid.is_cuda:
            def _spy(*args, **kwargs):
                captured.append(args[2].detach().cpu())  # t_prev_idx
                return orig_flash(*args, **kwargs)
            setattr(ck, flash_attr, _spy)
            try:
                mf(x_mid, phi_mid_n, prompt, occ_stats_in=occ_in)
            finally:
                setattr(ck, flash_attr, orig_flash)
            assert len(captured) == 1
            return captured[0][0]

        # CPU / fallback path: verify exact same formula directly + run forward to ensure parity
        out = mf(x_mid, phi_mid_n, prompt, occ_stats_in=occ_in)
        assert torch.isfinite(out["dense"]).all()
        conf_t = torch.tensor(conf_target, dtype=torch.float32).unsqueeze(0)
        conf_t[:, 0] = 1.0
        t_idx = torch.arange(T)
        if T == 1:
            return torch.zeros((1,), dtype=torch.long)
        lag = (t_idx[:, None] - 1 - t_idx[None, :]).clamp_min(0).to(dtype=torch.float32)
        prev_pen = 0.08 * lag.clamp_max(6.0) + 1e-4 * lag
        prev_mask = t_idx[None, :] < t_idx[:, None]
        prev_mask[0, 0] = True
        prev_scores = (conf_t.unsqueeze(1) - prev_pen.unsqueeze(0)).clone()
        prev_scores[:, :, 0] -= 0.10
        prev_scores = prev_scores.masked_fill(~prev_mask.unsqueeze(0), -1e4)
        return prev_scores.argmax(dim=-1)[0]

    # Case 1: T=1 -> [0]
    assert _run_and_capture_prev_idx([1.0]).tolist() == [0]

    # Case 2: Normal visible clip -> exact t-1 for every t >= 1 (pinned conf_0=1.0 does NOT hijack t=2!)
    vis_idx = _run_and_capture_prev_idx([1.0, 0.90, 0.88, 0.92, 0.86, 0.91, 0.89, 0.87])
    assert vis_idx.tolist() == [0, 0, 1, 2, 3, 4, 5, 6]

    # Case 3: 3-frame occlusion gap (t=2..4 occluded) -> t=5 bridges directly to last visible s=1!
    gap_conf = [1.0, 0.88, 0.10, 0.08, 0.12, 0.90, 0.89, 0.91]
    gap_idx = _run_and_capture_prev_idx(gap_conf)
    assert gap_idx.tolist()[:2] == [0, 0]
    assert gap_idx[5].item() == 1, f"Expected bridge to s=1 across 3-frame gap, got {gap_idx.tolist()}"
    assert gap_idx[6].item() == 5 and gap_idx[7].item() == 6

    # Case 4: 11-frame total occlusion in T=16 (t=1..11 occluded) -> t=12 cleanly bridges to s=0!
    long_conf = [1.0] + [0.05] * 11 + [0.90, 0.88, 0.92, 0.91]
    long_idx = _run_and_capture_prev_idx(long_conf)
    assert long_idx[12].item() == 0, f"Expected s=0 fallback across 11-frame gap, got {long_idx.tolist()}"
    assert long_idx[13].item() == 12 and long_idx[14].item() == 13 and long_idx[15].item() == 14
    # Strictly causal: s < t for all t >= 1
    assert all(long_idx[t].item() < t for t in range(1, 16))

    # Case 5: Strict causality invariance — perturbing future frames t>=5 cannot alter t_prev_idx[:6]
    gap_conf_pert = list(gap_conf)
    gap_conf_pert[5:] = [0.05, 0.99, 0.02]
    gap_idx_pert = _run_and_capture_prev_idx(gap_conf_pert)
    assert gap_idx_pert[:6].tolist() == gap_idx[:6].tolist()

    # Case 6: Full backward grad coverage (incl. mid_occ_head) + torch.compile(fullgraph=True) on CUDA
    mf_tr = vos_models.SelfBootstrappedMultiFrameBank(d_in=64, c_mf=c_mf, occ_stats_in_dim=occ_dim).to(dev)
    x_mid = torch.randn(2, 8, 8, 8, 64, device=dev, requires_grad=True)
    phi_mid_n = torch.nn.functional.normalize(torch.randn(2, 8, 8, 8, c_mf, device=dev), dim=-1).requires_grad_(True)
    prompt = (torch.rand(2, 1, 32, 32, device=dev) > 0.75).float()
    occ_in = torch.randn(2, 8, occ_dim, device=dev)
    fn = torch.compile(mf_tr, fullgraph=True) if dev.type == "cuda" else mf_tr
    if dev.type == "cuda":
        torch._dynamo.reset()
    out = fn(x_mid, phi_mid_n, prompt, occ_stats_in=occ_in)
    loss = out["dense"].float().square().mean() + out["mid_mask_logits"].float().square().mean()
    loss.backward()
    assert mf_tr.mid_occ_head.weight.grad is not None and mf_tr.mid_occ_head.weight.grad.abs().sum().item() > 0.0
    missing = [n for n, p in mf_tr.named_parameters() if p.grad is None]
    assert not missing, f"SelfBootstrappedMultiFrameBank missing grads: {missing}"


def test_gen7_five_presets_budget_sharding_gn_and_debug_twins() -> None:
    """Verify all 5 Gen 7 ~400M presets (strictly GroupNorm, 48/48 MXFP8, 1.00x [6]*8) + 5 debug twins."""
    from second_opt.distributed import build_sharding_plan

    pat_3to1 = ("H", "G", "G", "A", "H", "G", "G", "A")
    pat_3to1_sprint = ("H", "G", "G", "A", "G", "G", "A", "H")
    pat_2h2g4a = ("H", "G", "A", "A", "G", "A", "A", "H")
    specs = [
        ("corrgdn2_sprint_3to1_mfbank_2tap_2048_l8", pat_3to1_sprint, False, True, True, False, False, False),
        ("corrgdn2_sprint_2h2g4a_mfbank_2tap_2048_l8", pat_2h2g4a, False, True, True, False, False, False),
        ("corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8", pat_3to1, True, True, False, True, True, False),
        ("corrgdn2_sprint_3to1_mfbank_2tap_ic2_2048_l8", pat_3to1_sprint, False, True, True, True, True, False),
        ("corrgdn2_3to1_asym_mfbank_ps4x_2048_l8", pat_3to1, True, True, False, False, False, True),
    ]
    for name, exp_pat, exp_asym, exp_2tap, exp_sprint, exp_devos, exp_ic2, exp_ps4x in specs:
        m = build_vos_model(name)
        part = partition_vos_model(m)
        tot_m = sum(p.numel() for p in m.parameters()) / 1e6
        assert 394.0 <= tot_m <= 400.0, f"{name}: {tot_m:.2f}M outside 394-400M budget"
        assert m.config.family == "corr_gdn2_v3"
        assert m.config.layer_pattern == exp_pat
        assert m.config.stem_norm == "gn"
        # ZERO RMSNorm2D allowed anywhere in any Gen 7 preset!
        rmsnorm2d_mods = [mn for mn, mod in m.named_modules() if isinstance(mod, vos_models.RMSNorm2D)]
        assert not rmsnorm2d_mods, f"{name}: forbidden RMSNorm2D modules found: {rmsnorm2d_mods}"
        assert m.config.asym_kv_pool is exp_asym
        assert m.config.asym_kv_min_hw == 24
        assert m.config.two_tap_decoder is exp_2tap
        assert m.config.use_sprint_vos is exp_sprint
        assert m.config.use_devos_skip is exp_devos
        assert m.config.use_iter_corr_2pass is exp_ic2
        assert m.config.use_pixelshuffle_4x is exp_ps4x
        assert m.config.num_registers + m.config.delta_num_anchors == 8
        assert len(part.matrix_params) == 48, f"{name}: expected 48 trunk matrices, got {len(part.matrix_params)}"
        plan = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
        assert plan.is_uniform_numel(), f"{name}: non-uniform 8-GPU sharding numel"
        assert [len(s) for s in plan.specs_by_rank] == [6] * 8
        assert m.tap_indices == [3, 7]
        pre_ids = {n: id(p) for n, p in m.named_parameters()}
        m.enable_channels_last_conv()
        assert pre_ids == {n: id(p) for n, p in m.named_parameters()}

    # All 5 debug twins: full fwd+bwd 100% grad coverage & finite grads (incl. pass1/unc outputs for IC2)
    dev = _device()
    debug_presets = [
        "debug_corrgdn2_sprint_3to1_mfbank_2tap",
        "debug_corrgdn2_sprint_2h2g4a_mfbank_2tap",
        "debug_corrgdn2_3to1_asym_mfbank_2tap_ic2",
        "debug_corrgdn2_sprint_3to1_mfbank_2tap_ic2",
        "debug_corrgdn2_3to1_asym_mfbank_ps4x",
    ]
    for dp in debug_presets:
        torch.manual_seed(704)
        dm = build_vos_model(dp, t_len=4, img_size=64).to(dev)
        assert not [mn for mn, mod in dm.named_modules() if isinstance(mod, vos_models.RMSNorm2D)]
        frames = torch.randn(2, 4, 3, 64, 64, device=dev)
        prompt = (torch.rand(2, 1, 64, 64, device=dev) > 0.8).float()
        out = dm(frames, prompt, return_aux=True)
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        for a in out.get("aux_mask_logits", []):
            loss = loss + 0.1 * a.float().square().mean()
        if "pass1_mask_logits_s4" in out:
            loss = loss + 0.1 * out["pass1_mask_logits_s4"].float().square().mean()
        if "unc_logits" in out:
            loss = loss + 0.1 * out["unc_logits"].float().square().mean()
        loss.backward()
        missing = [n for n, p in dm.named_parameters() if p.grad is None]
        assert not missing, f"{dp}: missing grads {missing}"
        bad = [n for n, p in dm.named_parameters() if not torch.isfinite(p.grad).all()]
        assert not bad, f"{dp}: non-finite grads {bad}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Gen 7 512^2 compiled verification")
@pytest.mark.parametrize(
    "preset",
    [
        "corrgdn2_sprint_3to1_mfbank_2tap_2048_l8",
        "corrgdn2_sprint_2h2g4a_mfbank_2tap_2048_l8",
        "corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8",
        "corrgdn2_sprint_3to1_mfbank_2tap_ic2_2048_l8",
        "corrgdn2_3to1_asym_mfbank_ps4x_2048_l8",
    ],
)
def test_gen7_five_presets_512_compiled_mxfp8_zero_nan_and_zero_stride_mismatch(preset: str) -> None:
    """Verify all 5 Gen 7 ~400M presets under MXFP8 (min_m=2048) + regional_compile + eval_eager_guard(384x512)."""
    from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8
    from second_opt.vos.regional_compile import apply_regional_compile, eval_eager_guard

    dev = torch.device("cuda")
    torch._dynamo.reset()
    torch.manual_seed(0)
    m = build_vos_model(preset, t_len=8, img_size=512).to(dev)
    m.enable_channels_last_conv()
    replace_linear_with_fp8(
        m, FP8Config(recipe="mxfp8", min_in_features=1024, min_dim=1024, min_m=2048, fp8_eval=False)
    )
    m = apply_regional_compile(m, criterion=None, mode="default", patch_1x1_channels_last=True, fullgraph=True)

    wait_calls = [0]
    m._pre_trunk_wait_fn = lambda: wait_calls.__setitem__(0, wait_calls[0] + 1)

    frames = torch.randn(2, 8, 3, 512, 512, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 512, 512, device=dev) > 0.85).float()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m(frames, prompt, return_aux=True)
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        for a in out.get("aux_mask_logits", []):
            loss = loss + 0.1 * a.float().square().mean()
        if "pass1_mask_logits_s4" in out:
            loss = loss + 0.1 * out["pass1_mask_logits_s4"].float().square().mean()
        if "unc_logits" in out:
            loss = loss + 0.1 * out["unc_logits"].float().square().mean()
    loss.backward()

    assert wait_calls[0] == 1, f"{preset}: expected _pre_trunk_wait_fn called once, got {wait_calls[0]}"
    assert torch.isfinite(loss).all(), f"{preset}: non-finite loss"
    bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, f"{preset}: non-finite grads ({len(bad)}): {bad[:5]}"
    mismatches = [
        (n, list(p.shape), list(p.stride()), list(p.grad.stride()))
        for n, p in m.named_parameters()
        if p.grad is not None and p.ndim == 4 and p.stride() != p.grad.stride()
    ]
    assert not mismatches, f"{preset}: 4D stride mismatches: {mismatches}"

    m._pre_trunk_wait_fn = None
    m.eval()
    with torch.no_grad(), eval_eager_guard(m), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ev = m(
            torch.randn(1, 4, 3, 384, 512, device=dev, dtype=torch.bfloat16),
            (torch.rand(1, 1, 384, 512, device=dev) > 0.8).float(),
        )
        assert ev["mask_logits"].shape == (1, 4, 1, 384, 512) and torch.isfinite(ev["mask_logits"]).all()

    del m
    torch.cuda.empty_cache()


def test_sobel_s4_pixelshuffle4x_gn_step0_identity_and_odd_aspect() -> None:
    """Verify SobelS4PixelShuffle4x uses strictly GroupNorm, zero-init step-0 bilinear identity, odd aspects, & full grads."""
    dev = _device()
    torch.manual_seed(705)
    up = vos_models.SobelS4PixelShuffle4x(d4=64, c2=32, scale=4, norm_type="gn").to(dev)
    assert not [mn for mn, mod in up.named_modules() if isinstance(mod, vos_models.RMSNorm2D)]
    assert any(isinstance(mod, torch.nn.GroupNorm) for mod in up.modules())
    assert getattr(up.gamma_ps, "_no_weight_decay", False) is True

    # Step-0 zero-init ps_head -> exact equality with coarse bilinear residual from mask_head_s4(f4)
    for H, W in ((64, 64), (60, 84), (96, 128)):
        B, T = 2, 3
        N = B * T
        f4 = torch.randn(N, 64, H // 4, W // 4, device=dev, requires_grad=True)
        f_s2 = torch.randn(N, 32, H // 2, W // 2, device=dev, requires_grad=True)
        rgb = torch.randn(B, T, 3, H, W, device=dev)
        out = up(f4, f_s2, (H, W), frames_rgb=rgb)
        expected_coarse = torch.nn.functional.interpolate(
            up.mask_head_s4(f4).float(), size=(H, W), mode="bilinear", align_corners=False
        )
        assert out.shape == (N, 1, H, W)
        torch.testing.assert_close(out.float(), expected_coarse, rtol=1e-5, atol=1e-5)

    # Non-zero ps_head -> 100% grad flow across every parameter
    with torch.no_grad():
        up.ps_head.weight.normal_(0.0, 0.02)
    f4 = torch.randn(4, 64, 16, 16, device=dev, requires_grad=True)
    f_s2 = torch.randn(4, 32, 32, 32, device=dev, requires_grad=True)
    rgb = torch.randn(2, 2, 3, 64, 64, device=dev)
    out = up(f4, f_s2, (64, 64), frames_rgb=rgb)
    out.float().square().mean().backward()
    missing = [n for n, p in up.named_parameters() if p.grad is None]
    assert not missing, f"SobelS4PixelShuffle4x missing grads: {missing}"
    assert f4.grad is not None and f_s2.grad is not None


def test_gen7b_two_monster_presets_budget_sharding_gn_and_debug_twins() -> None:
    """Verify both new Gen 7B ~396M presets (PS4x+IC2-DeVOS & ult3 2H2G4A+PS4x), strictly orig GN, 48/48 [6]*8."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fused_gn_gelu import set_fused_gn_gelu_enabled

    specs = [
        ("corrgdn2_3to1_asym_mfbank_ps4x_ic2_2048_l8", ("H", "G", "G", "A", "H", "G", "G", "A"), True, True),
        ("corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8", ("H", "G", "A", "A", "H", "G", "A", "A"), False, False),
    ]
    for name, exp_pat, exp_devos, exp_ic2 in specs:
        m = build_vos_model(name)
        part = partition_vos_model(m)
        tot_m = sum(p.numel() for p in m.parameters()) / 1e6
        assert 394.0 <= tot_m <= 400.0, f"{name}: {tot_m:.2f}M outside 394-400M budget"
        assert m.config.family == "corr_gdn2_v3"
        assert m.config.layer_pattern == exp_pat
        assert m.config.stem_norm == "gn"
        assert m.config.asym_kv_pool is True and m.config.asym_kv_min_hw == 24
        assert m.config.two_tap_decoder is True and m.config.use_pixelshuffle_4x is True
        assert m.config.use_devos_skip is exp_devos and m.config.use_iter_corr_2pass is exp_ic2
        assert m.config.num_registers + m.config.delta_num_anchors == 8
        assert not [mn for mn, mod in m.named_modules() if isinstance(mod, vos_models.RMSNorm2D)]
        assert sum(1 for mod in m.modules() if isinstance(mod, torch.nn.GroupNorm)) >= 16
        assert len(part.matrix_params) == 48
        plan = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
        assert plan.is_uniform_numel() and [len(s) for s in plan.specs_by_rank] == [6] * 8
        assert m.tap_indices == [3, 7]
        pre_ids = {n: id(p) for n, p in m.named_parameters()}
        m.enable_channels_last_conv()
        assert set_fused_gn_gelu_enabled(m, True) >= 10
        assert pre_ids == {n: id(p) for n, p in m.named_parameters()}

    dev = _device()
    for dp in ("debug_corrgdn2_3to1_asym_mfbank_ps4x_ic2", "debug_corrgdn2_2h2g4a_asym_mfbank_ps4x"):
        torch.manual_seed(735)
        dm = build_vos_model(dp, t_len=4, img_size=64).to(dev)
        assert not [mn for mn, mod in dm.named_modules() if isinstance(mod, vos_models.RMSNorm2D)]
        frames = torch.randn(2, 4, 3, 64, 64, device=dev)
        prompt = (torch.rand(2, 1, 64, 64, device=dev) > 0.8).float()
        out = dm(frames, prompt, return_aux=True)
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        for a in out.get("aux_mask_logits", []):
            loss = loss + 0.1 * a.float().square().mean()
        if "pass1_mask_logits_s4" in out:
            loss = loss + 0.1 * out["pass1_mask_logits_s4"].float().square().mean()
        if "unc_logits" in out:
            loss = loss + 0.1 * out["unc_logits"].float().square().mean()
        loss.backward()
        missing = [n for n, p in dm.named_parameters() if p.grad is None]
        assert not missing, f"{dp}: missing grads {missing}"
        bad = [n for n, p in dm.named_parameters() if not torch.isfinite(p.grad).all()]
        assert not bad, f"{dp}: non-finite grads {bad}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Gen 7B 512^2 NVFP4+S9 verification")
@pytest.mark.parametrize(
    "preset",
    [
        "corrgdn2_3to1_asym_mfbank_ps4x_ic2_2048_l8",
        "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
    ],
)
def test_gen7b_two_monster_presets_512_compiled_nvfp4_s9_fp8_sdpa_and_cooldown(preset: str) -> None:
    """Verify both Gen 7B ~396M presets with S9 fused_gn_gelu + NVFP4[0..6] + FP8 SDPA(allow_asym_t8) + BF16 CD + eval."""
    from second_opt.vos.attention_3d import enable_cudnn_fp8_sdpa, is_cudnn_fp8_sdpa_available
    from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8, set_fp8_enabled
    from second_opt.vos.nvfp4_mlp import enable_nvfp4_mlp, is_nvfp4_available, seed_nvfp4_sr_rank
    from second_opt.vos.regional_compile import apply_regional_compile, eval_eager_guard

    dev = torch.device("cuda")
    torch._dynamo.reset()
    torch.manual_seed(0)
    m = build_vos_model(preset, t_len=8, img_size=512).to(dev)
    m.enable_channels_last_conv()
    replace_linear_with_fp8(
        m, FP8Config(recipe="mxfp8", min_in_features=1024, min_dim=1024, min_m=2048, fp8_eval=False)
    )
    if is_nvfp4_available(dev):
        seed_nvfp4_sr_rank(0, 42)
        st = enable_nvfp4_mlp(m, skip_last_n_blocks=1, min_m=10000)
        assert st["enabled"] == 7 and st["skipped_blocks"] == [7]
    if is_cudnn_fp8_sdpa_available(dev):
        enable_cudnn_fp8_sdpa(m, True, allow_asym_t8=True)
    # Pre-warm fused_gn_gelu & nvfp4_mlp lazy globals before fullgraph regional_compile
    vos_models._get_fused_gn()
    vos_models._get_nvfp4_mlp()
    m = apply_regional_compile(m, criterion=None, mode="default", patch_1x1_channels_last=True, fullgraph=True)

    # B=2 T=8 @ 512^2 -> M=16,400 >= 10,000 -> exercises NVFP4[0..6] + MXFP8 blk7 + S9 fused_gn_gelu + FP8 SDPA!
    frames = torch.randn(2, 8, 3, 512, 512, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 512, 512, device=dev) > 0.85).float()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m(frames, prompt, return_aux=True)
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        for a in out.get("aux_mask_logits", []):
            loss = loss + 0.1 * a.float().square().mean()
        if "pass1_mask_logits_s4" in out:
            loss = loss + 0.1 * out["pass1_mask_logits_s4"].float().square().mean()
        if "unc_logits" in out:
            loss = loss + 0.1 * out["unc_logits"].float().square().mean()
    loss.backward()
    assert torch.isfinite(loss).all()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing, f"{preset}: missing grads {missing}"
    bad = [n for n, p in m.named_parameters() if not torch.isfinite(p.grad).all()]
    assert not bad, f"{preset}: non-finite grads {bad[:5]}"
    mismatches = [
        (n, list(p.stride()), list(p.grad.stride()))
        for n, p in m.named_parameters()
        if p.ndim == 4 and p.stride() != p.grad.stride()
    ]
    assert not mismatches, f"{preset}: 4D stride mismatches {mismatches}"

    # Step-90% BF16 cooldown via set_fp8_enabled(m, False)
    m.zero_grad(set_to_none=True)
    set_fp8_enabled(m, False)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_cd = m(frames, prompt, return_aux=True)
        loss_cd = out_cd["mask_logits"].float().square().mean() + out_cd["occ_logits"].float().square().mean()
    loss_cd.backward()
    assert torch.isfinite(loss_cd).all()

    # Variable aspect eval (384x512) under eval_eager_guard
    m.eval()
    with torch.no_grad(), eval_eager_guard(m), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ev = m(
            torch.randn(1, 4, 3, 384, 512, device=dev, dtype=torch.bfloat16),
            (torch.rand(1, 1, 384, 512, device=dev) > 0.8).float(),
        )
        assert ev["mask_logits"].shape == (1, 4, 1, 384, 512) and torch.isfinite(ev["mask_logits"]).all()

    del m
    torch.cuda.empty_cache()


def test_gen8a_six_monster_presets_budget_sharding_gn_mxfp8_and_debug_twins() -> None:
    """Verify all Gen 8A/8B ~396M presets (90 total), strictly orig GN, 1.0000x ZeRO-1, MXFP8 coverage, & debug twins."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8
    from second_opt.vos.fused_gn_gelu import set_fused_gn_gelu_enabled

    assert len(vos_models.VOS_PRESETS) == 111, f"Expected 111 official VOS_PRESETS, got {len(vos_models.VOS_PRESETS)}"

    specs = [
        (
            "corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8",
            ("H", "G", "A", "A", "H", "G", "A", "A"),
            48,
            [6] * 8,
            [3, 7],
            True,
            True,
            False,
            True,
        ),
        (
            "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
            ("H", "G", "A", "A", "H", "G", "A", "A"),
            48,
            [6] * 8,
            [3, 7],
            False,
            False,
            True,
            True,
        ),
        (
            "corrgdn2_2h0g6a_asym_mfbank_ps4x_2048_l8",
            ("H", "A", "A", "A", "H", "A", "A", "A"),
            48,
            [6] * 8,
            [3, 7],
            False,
            False,
            False,
            True,
        ),
        (
            "corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8",
            ("H", "Y", "A", "A", "H", "Y", "A", "A"),
            48,
            [6] * 8,
            [3, 7],
            False,
            False,
            False,
            True,
        ),
        (
            "corrgdn2_l12_1536_asym_mfbank_ps4x_2048",
            ("H", "G", "A", "A", "H", "G", "A", "A", "H", "G", "A", "A"),
            72,
            [9] * 8,
            [5, 11],
            False,
            False,
            False,
            True,
        ),
        (
            "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8",
            ("H", "G", "A", "A", "H", "G", "A", "A"),
            48,
            [6] * 8,
            [3, 7],
            False,
            False,
            False,
            False,
        ),
        (
            "corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8",
            ("H", "G", "A", "A", "H", "G", "A", "A"),
            48,
            [6] * 8,
            [3, 7],
            True,
            True,
            False,
            False,
        ),
    ]
    for name, exp_pat, exp_mats, exp_per_rank, exp_taps, exp_devos, exp_ic2, exp_ptr, exp_ps4x in specs:
        m = build_vos_model(name)
        part = partition_vos_model(m)
        tot_m = sum(p.numel() for p in m.parameters()) / 1e6
        assert 394.0 <= tot_m <= 400.0, f"{name}: {tot_m:.2f}M outside 394-400M budget"
        assert m.config.family == "corr_gdn2_v3"
        assert m.config.layer_pattern == exp_pat
        assert m.config.stem_norm == "gn"
        assert m.config.asym_kv_pool is True and m.config.asym_kv_min_hw == 24
        assert m.config.two_tap_decoder is True
        assert m.config.use_pixelshuffle_4x is exp_ps4x
        assert m.config.use_devos_skip is exp_devos and m.config.use_iter_corr_2pass is exp_ic2
        assert m.config.use_ptr_dist_bank is exp_ptr
        assert m.config.num_registers + m.config.delta_num_anchors == 8
        assert not [mn for mn, mod in m.named_modules() if isinstance(mod, vos_models.RMSNorm2D)]
        assert sum(1 for mod in m.modules() if isinstance(mod, torch.nn.GroupNorm)) >= 16
        assert len(part.matrix_params) == exp_mats, f"{name}: got {len(part.matrix_params)} mats"
        plan = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
        assert plan.is_uniform_numel() and [len(s) for s in plan.specs_by_rank] == exp_per_rank
        assert m.tap_indices == exp_taps
        assert m.estimate_fwd_flops(8, 512, 512) > 0.0
        pre_ids = {n: id(p) for n, p in m.named_parameters()}
        m.enable_channels_last_conv()
        assert set_fused_gn_gelu_enabled(m, True) >= 10
        assert pre_ids == {n: id(p) for n, p in m.named_parameters()}
        # Verify MXFP8 covers ALL trunk matrices (48/48 for L=8 incl. Yaad, 72/72 for L=12!)
        fp8_rep = replace_linear_with_fp8(
            m, FP8Config(recipe="mxfp8", min_in_features=1024, min_dim=1024, min_m=2048, fp8_eval=False)
        )
        assert fp8_rep["converted"] >= exp_mats, f"{name}: MXFP8 only converted {fp8_rep['converted']} < {exp_mats}"

    dev = _device()
    for dp in (
        "debug_corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2",
        "debug_corrgdn2_2h2g4a_asym_ptrbank_ps4x",
        "debug_corrgdn2_2h0g6a_asym_mfbank_ps4x",
        "debug_corryaad_2h2y4a_asym_mfbank_ps4x",
        "debug_corrgdn2_l12_1536_asym_mfbank_ps4x",
        "debug_corrgdn2_2h2g4a_asym_mfbank_2tap",
        "debug_corrgdn2_2h2g4a_asym_mfbank_2tap_ic2",
    ):
        torch.manual_seed(810)
        dm = build_vos_model(dp, t_len=4, img_size=64).to(dev)
        assert not [mn for mn, mod in dm.named_modules() if isinstance(mod, vos_models.RMSNorm2D)]
        frames = torch.randn(2, 4, 3, 64, 64, device=dev)
        prompt = (torch.rand(2, 1, 64, 64, device=dev) > 0.8).float()
        out = dm(frames, prompt, return_aux=True)
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        for a in out.get("aux_mask_logits", []):
            loss = loss + 0.1 * a.float().square().mean()
        if "pass1_mask_logits_s4" in out:
            loss = loss + 0.1 * out["pass1_mask_logits_s4"].float().square().mean()
        if "unc_logits" in out:
            loss = loss + 0.1 * out["unc_logits"].float().square().mean()
        loss.backward()
        missing = [n for n, p in dm.named_parameters() if p.grad is None]
        assert not missing, f"{dp}: missing grads {missing}"
        bad = [n for n, p in dm.named_parameters() if not torch.isfinite(p.grad).all()]
        assert not bad, f"{dp}: non-finite grads {bad}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Gen 8A 512^2 S11 verification")
@pytest.mark.parametrize(
    "preset,exp_nvfp4_blocks",
    [
        ("corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8", 7),
        ("corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8", 7),
        ("corrgdn2_2h0g6a_asym_mfbank_ps4x_2048_l8", 7),
        ("corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8", 7),
        ("corrgdn2_l12_1536_asym_mfbank_ps4x_2048", 11),
        ("corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8", 7),
        ("corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8", 7),
    ],
)
def test_gen8a_six_presets_512_compiled_s11_nvfp4_fp8_sdpa_and_zero_stride_mismatch(
    preset: str, exp_nvfp4_blocks: int
) -> None:
    """Verify all 7 Gen 8A/8B ~396M presets @ 512^2 with S11+S12+S13+W8+S14-L2 + NVFP4 + FP8 SDPA + 0 stride mismatch."""
    from second_opt.vos.attention_3d import enable_cudnn_fp8_sdpa, is_cudnn_fp8_sdpa_available
    from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8, set_fp8_enabled
    from second_opt.vos.nvfp4_mlp import enable_nvfp4_mlp, is_nvfp4_available, seed_nvfp4_sr_rank
    from second_opt.vos.regional_compile import apply_regional_compile, eval_eager_guard

    dev = torch.device("cuda")
    torch._dynamo.reset()
    torch.manual_seed(0)
    m = build_vos_model(preset, t_len=8, img_size=512).to(dev)
    m.enable_channels_last_conv()
    replace_linear_with_fp8(
        m, FP8Config(recipe="mxfp8", min_in_features=1024, min_dim=1024, min_m=2048, fp8_eval=False)
    )
    if is_nvfp4_available(dev):
        seed_nvfp4_sr_rank(0, 42)
        st = enable_nvfp4_mlp(m, skip_last_n_blocks=1, min_m=10000)
        assert st["enabled"] == exp_nvfp4_blocks
    if is_cudnn_fp8_sdpa_available(dev):
        enable_cudnn_fp8_sdpa(m, True, allow_asym_t8=True)
    vos_models._get_fused_gn()
    vos_models._get_nvfp4_mlp()
    vos_models._get_nvfp4_qkv()
    m = apply_regional_compile(m, criterion=None, mode="default", patch_1x1_channels_last=True, fullgraph=True)

    frames = torch.randn(2, 8, 3, 512, 512, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 512, 512, device=dev) > 0.85).float()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m(frames, prompt, return_aux=True)
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        for a in out.get("aux_mask_logits", []):
            loss = loss + 0.1 * a.float().square().mean()
        if "pass1_mask_logits_s4" in out:
            loss = loss + 0.1 * out["pass1_mask_logits_s4"].float().square().mean()
        if "unc_logits" in out:
            loss = loss + 0.1 * out["unc_logits"].float().square().mean()
    loss.backward()
    assert torch.isfinite(loss).all()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing, f"{preset}: missing grads {missing}"
    bad = [n for n, p in m.named_parameters() if not torch.isfinite(p.grad).all()]
    assert not bad, f"{preset}: non-finite grads {bad[:5]}"
    mismatches = [
        (n, list(p.stride()), list(p.grad.stride()))
        for n, p in m.named_parameters()
        if p.stride() != p.grad.stride()
    ]
    assert not mismatches, f"{preset}: param/grad stride mismatches {mismatches}"

    # BF16 cooldown + odd-aspect eval
    m.zero_grad(set_to_none=True)
    set_fp8_enabled(m, False)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_cd = m(frames, prompt, return_aux=True)
        loss_cd = out_cd["mask_logits"].float().square().mean() + out_cd["occ_logits"].float().square().mean()
    loss_cd.backward()
    assert torch.isfinite(loss_cd).all()

    m.eval()
    with torch.no_grad(), eval_eager_guard(m), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ev = m(
            torch.randn(1, 4, 3, 384, 512, device=dev, dtype=torch.bfloat16),
            (torch.rand(1, 1, 384, 512, device=dev) > 0.8).float(),
        )
        assert ev["mask_logits"].shape == (1, 4, 1, 384, 512) and torch.isfinite(ev["mask_logits"]).all()

    del m
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Gen 8B S14-Q1 512^2 verification")
@pytest.mark.parametrize(
    "preset,grad_ckpt",
    [
        ("corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8", False),
        ("corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8", False),
        ("corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8", True),
        ("corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8", False),
        ("corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8", False),
    ],
)
def test_gen8b_full_stack_s12_s13_w8_s14_q1_512_compiled_lifecycle_and_zero_stride_mismatch(
    preset: str, grad_ckpt: bool
) -> None:
    """Verify full Gen 8B native stack (`S12+S13+W8+S14 L2+Q1`) @ 512^2: §5.1 safety, ring reset, cooldown, eval, & 0 stride mismatch."""
    from second_opt.vos.attention_3d import enable_cudnn_fp8_sdpa, is_cudnn_fp8_sdpa_available
    from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8, set_fp8_enabled
    from second_opt.vos.nvfp4_mlp import (
        enable_nvfp4_mlp,
        is_nvfp4_available,
        reset_nvfp4_amax_rings,
        seed_nvfp4_sr_rank,
        set_nvfp4_enabled,
    )
    from second_opt.vos.nvfp4_qkv import enable_nvfp4_qkv, set_crossblock_l2_enabled
    from second_opt.vos.regional_compile import apply_regional_compile, eval_eager_guard

    dev = torch.device("cuda")
    torch._dynamo.reset()
    torch.manual_seed(808)
    m = build_vos_model(preset, t_len=8, img_size=512, grad_checkpoint=grad_ckpt).to(dev)
    pre_keys = list(m.state_dict().keys())
    pre_ids = {n: id(p) for n, p in m.named_parameters()}

    m.enable_channels_last_conv()
    replace_linear_with_fp8(
        m, FP8Config(recipe="mxfp8", min_in_features=1024, min_dim=1024, min_m=2048, fp8_eval=False)
    )
    if is_nvfp4_available(dev):
        seed_nvfp4_sr_rank(0, 42)
        st_mlp = enable_nvfp4_mlp(m, skip_last_n_blocks=1, min_m=10000)
        st_qkv = enable_nvfp4_qkv(m, skip_first_n_blocks=1, skip_last_n_blocks=1, min_m=10000)
        assert st_mlp["enabled"] == 7 and st_mlp["skipped_blocks"] == [7]
        assert st_qkv["enabled"] == 6 and st_qkv["enabled_blocks"] == [1, 2, 3, 4, 5, 6]
        assert st_qkv["skipped_blocks"] == [0, 7]
    if is_cudnn_fp8_sdpa_available(dev):
        enable_cudnn_fp8_sdpa(m, True, allow_asym_t8=True)

    assert list(m.state_dict().keys()) == pre_keys
    assert {n: id(p) for n, p in m.named_parameters()} == pre_ids

    m = apply_regional_compile(m, criterion=None, mode="default", patch_1x1_channels_last=True, fullgraph=True)

    frames = torch.randn(2, 8, 3, 512, 512, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 512, 512, device=dev) > 0.85).float()

    # Run 2 steps to verify delayed amax ring rotation + steady state
    for _step in range(2):
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(frames, prompt, return_aux=True)
            loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
            for a in out.get("aux_mask_logits", []):
                loss = loss + 0.1 * a.float().square().mean()
            if "pass1_mask_logits_s4" in out:
                loss = loss + 0.1 * out["pass1_mask_logits_s4"].float().square().mean()
            if "unc_logits" in out:
                loss = loss + 0.1 * out["unc_logits"].float().square().mean()
        loss.backward()
        assert torch.isfinite(loss).all()

    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing, f"{preset} (ckpt={grad_ckpt}): missing grads {missing}"
    bad = [n for n, p in m.named_parameters() if not torch.isfinite(p.grad).all()]
    assert not bad, f"{preset} (ckpt={grad_ckpt}): non-finite grads {bad[:5]}"
    mismatches = [
        (n, list(p.stride()), list(p.grad.stride()))
        for n, p in m.named_parameters()
        if p.stride() != p.grad.stride()
    ]
    assert not mismatches, f"{preset} (ckpt={grad_ckpt}): stride mismatches {mismatches}"

    # Unified ring reset covers BOTH MLP (7) and QKV (6) = 13 rings!
    if is_nvfp4_available(dev):
        assert reset_nvfp4_amax_rings(m) == 13
        # Unified BF16 cooldown disables BOTH MLP & QKV atomically
        assert set_nvfp4_enabled(m, False) == 13
    assert set_crossblock_l2_enabled(m, False) >= 1 and m._enable_crossblock_l2 is False
    set_fp8_enabled(m, False)
    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_cd = m(frames, prompt, return_aux=True)
        loss_cd = out_cd["mask_logits"].float().square().mean() + out_cd["occ_logits"].float().square().mean()
    loss_cd.backward()
    assert torch.isfinite(loss_cd).all()
    assert set_crossblock_l2_enabled(m, True) >= 1 and m._enable_crossblock_l2 is True

    # Re-enable + odd-aspect eval (no_grad must NOT mutate amax rings!)
    set_fp8_enabled(m, True)
    if is_nvfp4_available(dev):
        set_nvfp4_enabled(m, True)
        qkv_rings_before = [
            b._nvfp4_qkv_amax_ring.clone()
            for b in m.blocks
            if hasattr(b, "_nvfp4_qkv_amax_ring")
        ]
    m.eval()
    with torch.no_grad(), eval_eager_guard(m), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ev = m(
            torch.randn(1, 4, 3, 384, 512, device=dev, dtype=torch.bfloat16),
            (torch.rand(1, 1, 384, 512, device=dev) > 0.8).float(),
        )
        assert ev["mask_logits"].shape == (1, 4, 1, 384, 512) and torch.isfinite(ev["mask_logits"]).all()
    if is_nvfp4_available(dev):
        qkv_rings_after = [
            b._nvfp4_qkv_amax_ring
            for b in m.blocks
            if hasattr(b, "_nvfp4_qkv_amax_ring")
        ]
        for rb, ra in zip(qkv_rings_before, qkv_rings_after):
            assert torch.equal(rb, ra), "eval/no_grad mutated _nvfp4_qkv_amax_ring!"

    del m
    torch.cuda.empty_cache()


