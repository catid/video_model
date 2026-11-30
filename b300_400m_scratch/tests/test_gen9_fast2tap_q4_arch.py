"""Gen 9A Lane-3 Verification Suite: Fast2Tap-v2, FastIC2, Q4 Loss, B1-B3 Kernels & Gen 9A Frontier Presets."""

from __future__ import annotations

import inspect
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.optimizers.common import _is_aux_conv_normuon_eligible, partition_generic_model
from second_opt.vos.models import (
    CausalObjDistQ8,
    ConvGNAct,
    ConvNeXtBlock2D,
    DecoderIterCorr2Pass,
    DeVOSDeformableSkip,
    FastSplitConvGNAct,
    FastUpsampleFuse2x,
    HR64RidgeLDAMatcher,
    RingProtoS4Gate,
    S8WindowFusionV2,
    SAMURAIMotionGate,
    SobelBoundaryConvexUpsample2x,
    VOS_PRESETS,
    build_vos_model,
    fold_conv3x3_bilinear2x_weight,
)

GEN9A_OFFICIAL_PRESETS = [
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8",
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_2048_l8",
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_2048_l8",
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_hr64_asymtopk_2048_l8",
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_gdnfreeze_q8_2048_l8",
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8win2_2048_l8",
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_chimera_2048_l8",
]

GEN9A_DEBUG_PRESETS = [
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2",
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb",
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2",
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_hr64_asymtopk",
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_gdnfreeze_q8",
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8win2",
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_chimera",
]


def _need_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


# =============================================================================
# 1. Exact Algebraic Folding & Warm-Start Parity (D1-D4 & C1)
# =============================================================================


def test_d1_conv3x3_bilinear2x_exact_fp64_folding() -> None:
    torch.manual_seed(0)
    x_lo = torch.randn(2, 16, 12, 12, dtype=torch.float64)
    w = torch.randn(8, 16, 3, 3, dtype=torch.float64)
    ref = F.conv2d(
        F.interpolate(x_lo, scale_factor=2.0, mode="bilinear", align_corners=False),
        w,
        padding=1,
    )
    w_eff = fold_conv3x3_bilinear2x_weight(w)
    y4 = F.conv2d(x_lo, w_eff, padding=1)
    y = y4.view(2, 2, 2, 8, 12, 12).permute(0, 3, 4, 1, 5, 2).reshape(2, 8, 24, 24)
    err = (ref[:, :, 2:-2, 2:-2] - y[:, :, 2:-2, 2:-2]).abs().max().item()
    assert err < 1e-12, f"Interior fold error {err:.3e}"


def test_fast_upsample_fuse2x_and_split_conv_warmstart_parity() -> None:
    torch.manual_seed(1)
    in_up, in_skip, out_c = 16, 16, 16
    legacy = ConvGNAct(in_up + in_skip, out_c, k=3, stride=1, padding=1, norm_type="gn").double()
    legacy._use_fused_gn_gelu = False
    fast = FastUpsampleFuse2x(in_up, in_skip, out_c, norm_type="gn", has_skip=True).double()
    fast._use_fused_gn_gelu = False
    fast.load_from_legacy_conv_gn_act(legacy)

    x_lo = torch.randn(2, in_up, 8, 8, dtype=torch.float64)
    x_sk = torch.randn(2, in_skip, 16, 16, dtype=torch.float64)
    x_up = F.interpolate(x_lo, scale_factor=2.0, mode="bilinear", align_corners=False)
    ref = legacy.forward_zero_cat(x_up, x_sk)
    out = fast(x_lo, x_sk)
    # GroupNorm normalizes across full HxW so border pixels perturb group stats slightly; check tight agreement
    assert (ref[:, :, 2:-2, 2:-2] - out[:, :, 2:-2, 2:-2]).abs().mean().item() < 0.08

    # Exact parity on FastSplitConvGNAct
    leg_s = ConvGNAct(16 + 16, 16, k=3, stride=1, padding=1, norm_type="gn").double()
    leg_s._use_fused_gn_gelu = False
    fast_s = FastSplitConvGNAct(16, 16, 16, k=3, stride=1, padding=1, norm_type="gn").double()
    fast_s._use_fused_gn_gelu = False
    fast_s.load_from_legacy_conv_gn_act(leg_s)
    xa = torch.randn(2, 16, 12, 12, dtype=torch.float64)
    xb = torch.randn(2, 16, 12, 12, dtype=torch.float64)
    assert (leg_s.forward_zero_cat(xa, xb) - fast_s(xa, xb)).abs().max().item() < 1e-12


def test_c1_adj_s8_conv_exact_fp64_parity() -> None:
    torch.manual_seed(2)
    ic_leg = DecoderIterCorr2Pass(d4=32, c_corr=16, radius=2, fast_v2=False).double()
    ic_fast = DecoderIterCorr2Pass(d4=32, c_corr=16, radius=2, fast_v2=True).double()
    ic_fast.load_adj_from_legacy_mlp(ic_leg.adj_s8_mlp)  # type: ignore[arg-type]
    c2d = torch.randn(2, 25, 8, 8, dtype=torch.float64)
    c4d = F.unfold(c2d, kernel_size=3, padding=1).transpose(1, 2).reshape(2, 8, 8, 225)
    e_leg = ic_leg.adj_s8_mlp(c4d).permute(0, 3, 1, 2)  # type: ignore[misc]
    e_fast = ic_fast.adj_s8_conv(c2d)  # type: ignore[misc]
    assert (e_leg - e_fast).abs().max().item() < 1e-12


# =============================================================================
# 2. Gen 9A Frontier Architecture Step-0 Identity & 2048-L8 Partition Contract
# =============================================================================


def test_gen9a_frontier_modules_exact_step0_identity() -> None:
    torch.manual_seed(3)
    B, T, H8, W8 = 2, 3, 8, 8
    N = B * T
    f8 = torch.randn(N, 32, H8, W8)
    f_s4 = torch.randn(N, 32, H8 * 2, W8 * 2)
    pm = torch.zeros(B, 1, H8 * 8, W8 * 8)
    pm[:, :, 16:48, 16:48] = 1.0
    u_flow = torch.zeros(B, T, H8 // 2, W8 // 2, 2)

    hr64 = HR64RidgeLDAMatcher(c4=32, d_lda=16, dec_dim=32)
    f8_hr, lda_stats = hr64(f8, f_s4, pm, B, T)
    assert torch.equal(f8_hr, f8)
    assert lda_stats.shape == (B, T, 4) and torch.isfinite(lda_stats).all()

    s8win = S8WindowFusionV2(dec_dim=32, c4=32, win_dim=32, win_size=8)
    f8_win, s8_max = s8win(f8, f_s4, pm, u_flow, B, T)
    assert torch.equal(f8_win, f8)
    assert s8_max.shape == (B, T) and torch.isfinite(s8_max).all()

    ring = RingProtoS4Gate(d4=32, c_ring=16, use_own_probe=True)
    ring_2, delta_r = ring(f_s4, None)
    assert ring_2.shape == (N, 2, H8 * 2, W8 * 2)
    assert torch.all(delta_r == 0.0)

    q8 = CausalObjDistQ8(d_in=64, d_q=32, c_lda=16)
    assert getattr(q8.gate_fg.weight, "_no_weight_decay", False) is True
    assert getattr(q8.gate_bg.weight, "_no_weight_decay", False) is True
    assert getattr(q8.base_queries, "_no_weight_decay", False) is True
    x_norm = torch.randn(B, T, 4, 4, 64)
    p_mid = torch.rand(B, T, 4, 4)
    conf = torch.ones(B, T)
    delta_q8, margin_q8 = q8(x_norm, pm, p_mid, conf)
    assert torch.all(delta_q8 == 0.0)
    assert margin_q8.shape == (B, T, 4, 4) and torch.isfinite(margin_q8).all()

    devos_fast = DeVOSDeformableSkip(d_up=32, c4=32, n_points=4, fast_v2=True)
    f_s4_aligned = devos_fast(f8, None, f_s4)
    assert torch.equal(f_s4_aligned, f_s4)

    ic_fast = DecoderIterCorr2Pass(d4=32, c_corr=16, radius=2, fast_v2=True)
    f4_2, p1_l, u_l = ic_fast(f_s4, pm, torch.zeros(B, T, 1), B=B, T=T)
    assert torch.equal(f4_2, f_s4)
    assert p1_l.shape == (B, T, 1, H8 * 2, W8 * 2) and u_l.shape == (B, T, 1, H8 * 2, W8 * 2)

    mot = SAMURAIMotionGate(adaptive=True)
    mf, lg = mot(p_mid, conf)
    assert mf.shape == (B, T, 4, 4, 3) and lg.shape == (B, T, 4, 4)
    assert torch.isfinite(mf).all() and torch.isfinite(lg).all()


def test_all_7_official_2048_presets_meta_partition_and_groupnorm() -> None:
    with torch.device("meta"):
        base = build_vos_model("corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8")
        base_gn = sum(1 for mod in base.modules() if isinstance(mod, nn.GroupNorm))
        base_part = partition_generic_model(base, min_matrix_dim=base.config.min_matrix_dim)
        base_mat_names = {s.name for s in base_part.matrix_params}
        base_blk_mat = {n for n in base_mat_names if n.startswith("blocks.")}
        assert len(base_blk_mat) == 48
        assert base_gn == 17

        for preset in GEN9A_OFFICIAL_PRESETS:
            assert preset in VOS_PRESETS
            m = build_vos_model(preset)
            n_gn = sum(1 for mod in m.modules() if isinstance(mod, nn.GroupNorm))
            part = partition_generic_model(m, min_matrix_dim=m.config.min_matrix_dim)
            mat_names = {s.name for s in part.matrix_params}
            assert mat_names == base_mat_names, f"Phase-1 spill on {preset}: {mat_names ^ base_mat_names}"
            aux_conv_names = [
                n for n, p in m.named_parameters() if n not in mat_names and _is_aux_conv_normuon_eligible(n, p)
            ]
            assert not any("weight_net" in n for n in aux_conv_names), f"weight_net leaked on {preset}"
            pdict = dict(m.named_parameters())
            for k in (
                "mid_corr_block.obj_dist_q8.gate_fg.weight",
                "mid_corr_block.obj_dist_q8.gate_bg.weight",
                "mid_corr_block.obj_dist_q8.base_queries",
            ):
                if k in pdict:
                    assert getattr(pdict[k], "_no_weight_decay", False) is True
            if preset == "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8":
                assert n_gn == 17


# =============================================================================
# 3. CUDA Kernels: Fast2Tap-v2 (D1-D4) & FastIC2 (C1-C6) Parity
# =============================================================================


def test_fast2tap_v2_and_fastic2_triton_kernels_cuda_parity() -> None:
    _need_cuda()
    import second_opt.vos.fused_gn_gelu as fgn

    torch.manual_seed(10)
    device = torch.device("cuda")

    # D1: fused_ps2_add_gn_gelu (with and without skip)
    N, C, H, W = 4, 64, 32, 32
    up_4c = torch.randn(N, 4 * C, H, W, device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    skip = torch.randn(N, C, H * 2, W * 2, device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    gw = torch.ones(C, device=device, dtype=torch.bfloat16, requires_grad=True)
    gb = torch.zeros(C, device=device, dtype=torch.bfloat16, requires_grad=True)
    out = fgn.fused_ps2_add_gn_gelu(up_4c, skip, gw, gb, num_groups=8, eps=1e-5)
    g_out = torch.randn_like(out)
    out.backward(g_out)

    up_r = up_4c.detach().float().requires_grad_(True)
    sk_r = skip.detach().float().requires_grad_(True)
    gw_r = gw.detach().float().requires_grad_(True)
    gb_r = gb.detach().float().requires_grad_(True)
    h_up_r = up_r.view(N, 2, 2, C, H, W).permute(0, 3, 4, 1, 5, 2).reshape(N, C, H * 2, W * 2)
    ref = F.gelu(F.group_norm(h_up_r + sk_r, 8, gw_r, gb_r, 1e-5))
    ref.backward(g_out.float())
    assert (out.float() - ref).abs().max().item() < 3e-2
    assert (up_4c.grad.float() - up_r.grad).abs().max().item() < 5e-2
    assert (skip.grad.float() - sk_r.grad).abs().max().item() < 5e-2

    # D4: fused_add_groupnorm_gelu
    ha = torch.randn(N, C, 64, 64, device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    hb = torch.randn(N, C, 64, 64, device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    gw2 = torch.ones(C, device=device, dtype=torch.bfloat16, requires_grad=True)
    gb2 = torch.zeros(C, device=device, dtype=torch.bfloat16, requires_grad=True)
    o_ag = fgn.fused_add_groupnorm_gelu(ha, hb, gw2, gb2, num_groups=8, eps=1e-5)
    g2 = torch.randn_like(o_ag)
    o_ag.backward(g2)
    ha_r = ha.detach().float().requires_grad_(True)
    hb_r = hb.detach().float().requires_grad_(True)
    ref_ag = F.gelu(F.group_norm(ha_r + hb_r, 8, gw2.detach().float(), gb2.detach().float(), 1e-5))
    ref_ag.backward(g2.float())
    assert (o_ag.float() - ref_ag).abs().max().item() < 3e-2
    assert (ha.grad.float() - ha_r.grad).abs().max().item() < 5e-2

    # D2 + D3: ConvNeXtBlock2D fused DW3x3+GN & PW1-GELU-PW2+Resid
    blk_fast = ConvNeXtBlock2D(64, expand=2, norm_type="gn").to(device=device, dtype=torch.bfloat16)
    blk_ref = ConvNeXtBlock2D(64, expand=2, norm_type="gn").to(device=device, dtype=torch.float32)
    blk_ref.load_state_dict({k: v.float() for k, v in blk_fast.state_dict().items()})
    blk_ref._use_fused_gn_gelu = False
    blk_ref._use_fused_convnext_pw = False
    x_cn = torch.randn(N, 64, 32, 32, device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    x_cn_r = x_cn.detach().float().requires_grad_(True)
    y_cn = blk_fast(x_cn)
    y_cn_r = blk_ref(x_cn_r)
    g_cn = torch.randn_like(y_cn)
    y_cn.backward(g_cn)
    y_cn_r.backward(g_cn.float())
    assert (y_cn.float() - y_cn_r).abs().max().item() < 6e-2
    assert (x_cn.grad.float() - x_cn_r.grad).abs().max().item() < 8e-2

    # D4: triton_sobel_convex_upsample_2x_v3
    logits_s2 = torch.randn(N, 1, 32, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
    we_logits = torch.randn(N, 40, 32, 32, device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    gamma = torch.tensor([0.1], device=device, dtype=torch.float32, requires_grad=True)
    y_sob = fgn.triton_sobel_convex_upsample_2x_v3(logits_s2, we_logits, gamma)
    g_sob = torch.randn_like(y_sob)
    y_sob.backward(g_sob)
    ls_r = logits_s2.detach().float().requires_grad_(True)
    we_r = we_logits.detach().float().requires_grad_(True)
    gm_r = gamma.detach().float().requires_grad_(True)
    w = torch.softmax(we_r[:, :36].view(N, 9, 2, 2, 32, 32), dim=1)
    unf = F.unfold(ls_r, kernel_size=3, padding=1).view(N, 9, 1, 1, 32, 32)
    ref_sob = (w * unf).sum(dim=1).permute(0, 3, 1, 4, 2).reshape(N, 1, 64, 64) + torch.tanh(gm_r) * F.pixel_shuffle(we_r[:, 36:], 2)
    ref_sob.backward(g_sob.float())
    assert (y_sob.float() - ref_sob).abs().max().item() < 4e-2
    assert (logits_s2.grad.float() - ls_r.grad).abs().max().item() < 5e-2
    assert (gamma.grad.float() - gm_r.grad).abs().max().item() < 5e-2

    # C1: triton_local_2d_corr_only + C6: triton_bilinear_2x
    pa = F.normalize(torch.randn(2, 3, 16, 16, 64, device=device, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
    pb = F.normalize(torch.randn(2, 3, 16, 16, 64, device=device, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
    c2d = fgn.triton_local_2d_corr_only(pa, pb, radius=2)
    g_c2 = torch.randn_like(c2d)
    c2d.backward(g_c2)
    pa_r = pa.detach().float().requires_grad_(True)
    pb_r = pb.detach().float().requires_grad_(True)
    pa_n = pa_r.reshape(6, 16, 16, 64).permute(0, 3, 1, 2)
    pb_n = pb_r.reshape(6, 16, 16, 64).permute(0, 3, 1, 2)
    pb_u = F.pad(pb_n, (2, 2, 2, 2)).unfold(2, 16, 1).unfold(3, 16, 1)
    c2d_ref = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(6, 25, 16, 16).permute(0, 2, 3, 1).reshape(2, 3, 16, 16, 25)
    c2d_ref.backward(g_c2.float())
    assert (c2d.float() - c2d_ref).abs().max().item() < 3e-2
    assert (pa.grad.float() - pa_r.grad).abs().max().item() < 5e-2

    x_b = torch.randn(N, 41, 32, 32, device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    y_b = fgn.triton_bilinear_2x(x_b)
    g_b = torch.randn_like(y_b)
    y_b.backward(g_b)
    x_br = x_b.detach().float().requires_grad_(True)
    y_br = F.interpolate(x_br, scale_factor=2.0, mode="bilinear", align_corners=False)
    y_br.backward(g_b.float())
    assert (y_b.float() - y_br).abs().max().item() < 3e-2
    assert (x_b.grad.float() - x_br.grad).abs().max().item() < 5e-2


# =============================================================================
# 4. Q4 Loss (loss_kernels_q4.py & loss_kernels.py) Parity, Ops & Determinism
# =============================================================================


def test_q4_loss_parity_all_terms_determinism_and_cache_clear() -> None:
    _need_cuda()
    from second_opt.vos.loss_kernels import (
        clear_vos_q4_caches,
        make_vos_loss_q4,
    )
    from second_opt.vos.metrics import VOSLoss

    device = torch.device("cuda")
    torch.manual_seed(42)

    # Verify custom op namespace is second_opt::vos_q4_* (ZERO gemini1_vos_q4 / gb300_gen7b ops!)
    so_ops = [k for k in dir(torch.ops.second_opt) if k.startswith("vos_q4_")]
    assert len(so_ops) >= 10, f"Expected >=10 second_opt::vos_q4_* ops, got {so_ops}"
    assert not [k for k in dir(torch.ops.gemini1_vos_q4) if not k.startswith("_") and k != "name"]
    assert not [k for k in dir(torch.ops.gb300_gen7b) if not k.startswith("_") and k != "name"]

    base_loss = VOSLoss(
        bce_weight=1.0,
        dice_weight=1.0,
        boundary_weight=0.5,
        occ_weight=0.25,
        ohem_weight=0.5,
        ohem_top_frac=0.5,
        lovasz_weight=0.25,
        tversky_weight=0.25,
        distractor_loss_weight=0.15,
    ).to(device)

    loss_q4 = make_vos_loss_q4(
        base_loss,
        device=device,
        compile_core=False,
        ohem_max_frac=0.5,
        fixed_lovasz_seed=True,
        enable_distractor_schedule=True,
        enable_proto_schedule=True,
        enable_flicker_schedule=True,
        enable_occ_brier_schedule=True,
        distractor_topk_pixels=512,
        distractor_topk_blend=0.5,
        proto_loss_weight=0.05,
        proto_margin_same=0.2,
        proto_margin_anc=0.15,
        flicker_loss_weight=0.05,
        flicker_occ_weight=0.05,
        occ_brier_weight=0.05,
    )

    B, T, H, W = 2, 4, 128, 128
    logits = torch.randn(B, T, 1, H, W, device=device, dtype=torch.bfloat16, requires_grad=True)
    occ_logits = torch.randn(B, T, 1, device=device, dtype=torch.bfloat16, requires_grad=True)
    target = (torch.rand(B, T, 1, H, W, device=device) > 0.65).float()
    # Make one frame absent to test occlusion/empty-frame safety
    target[0, 2] = 0.0
    valid = torch.ones(B, T, device=device)
    dist_mask = (torch.rand(B, T, 1, H, W, device=device) > 0.85).float() * (1.0 - target)
    aux_l = [
        torch.randn(B, T, 1, 16, 16, device=device, dtype=torch.bfloat16, requires_grad=True),
        torch.randn(B, T, 1, 16, 16, device=device, dtype=torch.bfloat16, requires_grad=True),
    ]
    corr_aux = [
        {
            "q": F.normalize(torch.randn(B, T, 8, 8, 32, device=device, dtype=torch.bfloat16), dim=-1).requires_grad_(True),
            "k": F.normalize(torch.randn(B, 8, 8, 32, device=device, dtype=torch.bfloat16), dim=-1).requires_grad_(True),
        }
    ]

    # Base loss parity (without Lovasz random sampling variance, disable Lovasz for tight parity vs eager VOSLoss)
    base_det = VOSLoss(
        bce_weight=1.0,
        dice_weight=1.0,
        boundary_weight=0.5,
        occ_weight=0.25,
        ohem_weight=0.5,
        ohem_top_frac=0.5,
        lovasz_weight=0.0,
        tversky_weight=0.25,
    ).to(device)
    loss_q4_base = make_vos_loss_q4(base_det, device=device, compile_core=False, ohem_max_frac=0.5)
    t_q4, _ = loss_q4_base(
        logits,
        target,
        occ_logits=occ_logits,
        valid_frame_mask=valid,
        aux_mask_logits=aux_l,
        return_metrics=True,
    )
    t_ref, _ = base_det(
        logits,
        target,
        occ_logits=occ_logits,
        valid_frame_mask=valid,
        aux_mask_logits=aux_l,
    )
    assert torch.isfinite(t_q4) and torch.isfinite(t_ref)
    assert abs(t_q4.item() - t_ref.item()) < 5e-2, f"Q4 base vs ref mismatch: {t_q4.item()} vs {t_ref.item()}"

    # Full Gen9 Q4 loss with L_dist v2 + L_proto + L_flicker + L_occ_brier + 0.0 determinism
    def _run_full() -> tuple[torch.Tensor, torch.Tensor]:
        l_in = logits.detach().clone().requires_grad_(True)
        o_in = occ_logits.detach().clone().requires_grad_(True)
        a_in = [a.detach().clone().requires_grad_(True) for a in aux_l]
        c_in = [{"q": corr_aux[0]["q"].detach().clone().requires_grad_(True), "k": corr_aux[0]["k"].detach().clone().requires_grad_(True)}]
        tot, metrics = loss_q4(
            l_in,
            target,
            occ_logits=o_in,
            valid_frame_mask=valid,
            aux_mask_logits=a_in,
            corr_aux_dict=c_in,
            distractor_mask=dist_mask,
            distractor_loss_weight=0.15,
            proto_loss_weight=0.05,
            flicker_loss_weight=0.05,
            flicker_occ_weight=0.05,
            occ_brier_weight=0.05,
            return_metrics=True,
        )
        assert torch.isfinite(tot)
        assert isinstance(metrics, dict)
        tot.backward()
        assert torch.isfinite(l_in.grad).all()
        assert torch.isfinite(o_in.grad).all()
        return tot.detach(), l_in.grad.detach()

    t1, g1 = _run_full()
    t2, g2 = _run_full()
    assert (t1 - t2).abs().item() == 0.0, "Q4 loss non-deterministic forward!"
    assert (g1 - g2).abs().max().item() == 0.0, "Q4 loss non-deterministic backward!"

    clear_vos_q4_caches()


# =============================================================================
# 5. B1 (_scaled_mm_v2 / amax reset), B2 (Q1-v2 Hybrid), B3 (GDN2 Cache + OccFreeze)
# =============================================================================


def test_b1_b2_q1v2_hybrid_and_b3_gdn2_cache_occ_freeze() -> None:
    _need_cuda()
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2
    from second_opt.vos.nvfp4_mlp import enable_nvfp4_mlp, reset_nvfp4_amax_rings
    from second_opt.vos.nvfp4_qkv import enable_nvfp4_qkv

    device = torch.device("cuda")
    torch.manual_seed(77)

    # B3: GDN2 cached intermediates parity + grad_checkpoint auto-off + use_occ_freeze
    gdn_cache = FrameChunkGatedDeltaNet2(d_model=256, head_dim=64, use_occ_freeze=True).to(device=device, dtype=torch.bfloat16)
    gdn_ref = FrameChunkGatedDeltaNet2(d_model=256, head_dim=64, use_occ_freeze=True).to(device=device, dtype=torch.bfloat16)
    gdn_ref.load_state_dict(gdn_cache.state_dict())

    x = torch.randn(2, 4, 4, 4, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_r = x.detach().clone().requires_grad_(True)
    occ_vis = torch.full((2, 4), 10.0, device=device, dtype=torch.float32)
    occ_frz = torch.tensor([[10.0, -10.0, -10.0, 10.0], [10.0, 10.0, -10.0, 10.0]], device=device, dtype=torch.float32)

    y1 = gdn_cache(x, occ_logit=occ_vis)
    g_y = torch.randn_like(y1)
    y1.backward(g_y)

    # Check grad_checkpoint disables intermediate caching cleanly with identical output
    gdn_ref._disable_cache_for_test = False
    y2 = torch.utils.checkpoint.checkpoint(
        lambda t, o: gdn_ref(t, occ_logit=o), x_r, occ_vis, use_reentrant=False
    )
    y2.backward(g_y)
    assert (y1.float() - y2.float()).abs().max().item() < 2e-2
    assert (x.grad.float() - x_r.grad.float()).abs().max().item() < 3e-2

    # Check occ_freeze modulates output when frames are occluded vs visible
    with torch.no_grad():
        y_vis = gdn_cache(x.detach(), occ_logit=occ_vis)
        y_frz = gdn_cache(x.detach(), occ_logit=occ_frz)
        assert torch.isfinite(y_frz).all()
        assert (y_vis.float() - y_frz.float()).abs().max().item() > 1e-4

    # B1 + B2: Q1-v2 Hybrid (H/G NVFP4 + A strictly MXFP8) + reset_nvfp4_amax_rings
    m = build_vos_model("debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2").to(device=device, dtype=torch.bfloat16)
    enable_nvfp4_mlp(m)
    qkv_sig = inspect.signature(enable_nvfp4_qkv).parameters
    qkv_kw = {}
    if "hybrid_hg_only" in qkv_sig:
        qkv_kw["hybrid_hg_only"] = True
    elif "skip_attention_qkv" in qkv_sig:
        qkv_kw["skip_attention_qkv"] = True
    enable_nvfp4_qkv(m, **qkv_kw)
    for blk in m.blocks:
        ob = getattr(blk, "_orig_mod", blk)
        if getattr(ob, "kind", None) == "A":
            assert not bool(getattr(ob, "_use_nvfp4_qkv", False)), "A-block QKV must stay MXFP8 in Q1-v2 Hybrid!"
    reset_nvfp4_amax_rings(m)


# =============================================================================
# 6. Full CUDA End-to-End Fwd+Bwd, Grad-Stride & Grad-Checkpoint on ALL 7 Debug Presets
# =============================================================================


@pytest.mark.parametrize("preset", GEN9A_DEBUG_PRESETS)
def test_all_7_gen9a_presets_cuda_fwd_bwd_and_grad_strides(preset: str) -> None:
    _need_cuda()
    device = torch.device("cuda")
    torch.manual_seed(123)

    for grad_ckpt in (False, True):
        m = build_vos_model(preset, grad_checkpoint=grad_ckpt).to(device=device)
        m = m.to(memory_format=torch.channels_last) if False else m
        x = torch.randn(1, 4, 3, 64, 64, device=device, dtype=torch.bfloat16)
        pm = torch.zeros(1, 1, 64, 64, device=device, dtype=torch.float32)
        pm[:, :, 16:48, 16:48] = 1.0
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = m(x, pm, return_aux=True)
            loss = (
                out["mask_logits"].float().mean()
                + out["occ_logits"].float().mean()
                + sum(a.float().mean() for a in out.get("aux_mask_logits", []))
            )
            if "pass1_mask_logits_s4" in out:
                loss = loss + out["pass1_mask_logits_s4"].float().mean() + out["unc_logits"].float().mean()
        assert torch.isfinite(loss), f"Non-finite loss on {preset} (grad_ckpt={grad_ckpt})"
        loss.backward()
        unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert not unused, f"Unused params on {preset} (grad_ckpt={grad_ckpt}): {unused}"
        # Exact DDP reducer.cpp:337 stride check: non-trivial dims (size > 1) must match param strides!
        bad_strides = [
            (n, tuple(p.shape), tuple(p.stride()), tuple(p.grad.stride()))
            for n, p in m.named_parameters()
            if p.grad is not None
            and any(p.shape[d] > 1 and p.grad.stride(d) != p.stride(d) for d in range(p.ndim))
        ]
        assert not bad_strides, f"Grad stride mismatch on {preset}: {bad_strides[:5]}"
        nan_grads = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not nan_grads, f"NaN grads on {preset}: {nan_grads[:5]}"


def test_8layer_asym_kv_topk_value_resid_no_length_mismatch() -> None:
    """Regression guard: 8-layer HHGGAAAA with pre-mid A (k=0) and post-mid A (k>0) must not mismatch v0_resid."""
    _need_cuda()
    device = torch.device("cuda")
    m = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_chimera",
        n_layers=8,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        asym_kv_topk_k=16,
        use_value_resid=True,
    ).to(device=device)
    x = torch.randn(1, 4, 3, 64, 64, device=device, dtype=torch.bfloat16)
    pm = torch.zeros(1, 1, 64, 64, device=device, dtype=torch.float32)
    pm[:, :, 16:48, 16:48] = 1.0
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = m(x, pm, return_aux=True)
        loss = (
            out["mask_logits"].float().mean()
            + out["occ_logits"].float().mean()
            + sum(a.float().mean() for a in out.get("aux_mask_logits", []))
            + out["pass1_mask_logits_s4"].float().mean()
            + out["unc_logits"].float().mean()
        )
    assert torch.isfinite(loss)
    loss.backward()
    unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"Unused params in 8-layer Chimera TopK: {unused}"


def test_gate5a_ring_proto_zero_empty_grad_safety_and_normuon_shield() -> None:
    """Gen 9A `#853` Gate 5a regression guard: zero-NaN empty/uniform grads + NorMuon shielding."""
    _need_cuda()
    device = torch.device("cuda")
    torch.manual_seed(0)

    ring = RingProtoS4Gate(d4=64, c_ring=32, use_own_probe=False).to(device=device)
    ring.out_proj.weight.data.normal_(0.0, 0.1)
    for name, f4_val, p_val in [
        ("empty_p0", torch.randn(4, 64, 32, 32, device=device), torch.zeros(4, 1, 32, 32, device=device)),
        ("uniform_p1", torch.randn(4, 64, 32, 32, device=device), torch.ones(4, 1, 32, 32, device=device)),
        ("zero_f4", torch.zeros(4, 64, 32, 32, device=device), torch.rand(4, 1, 32, 32, device=device)),
        ("near_zero_p", torch.randn(4, 64, 32, 32, device=device) * 1e-4, torch.full((4, 1, 32, 32), 1e-6, device=device)),
    ]:
        f4 = f4_val.clone().requires_grad_(True)
        r2, df4 = ring(f4, p_val)
        ((r2 * r2).sum() + (df4 * df4).sum()).backward()
        assert torch.isfinite(r2).all() and torch.isfinite(df4).all(), f"Non-finite fwd on {name}"
        assert torch.isfinite(f4.grad).all(), f"Non-finite grad on {name}"
        if name in ("empty_p0", "zero_f4"):
            assert r2.abs().max().item() == 0.0
            assert f4.grad.abs().max().item() == 0.0, f"Expected exact 0 grad on {name}"

    # Verify HR64RidgeLDAMatcher and CausalObjDistQ8 are also NaN-free on empty/all-FG prompts
    hr64 = HR64RidgeLDAMatcher(c4=32, d_lda=16, dec_dim=32).to(device=device)
    hr64.out_proj[1].weight.data.normal_(0.0, 0.05)
    for pm_val in (0.0, 1.0):
        f8 = torch.randn(4, 32, 8, 8, device=device, requires_grad=True)
        fs4 = torch.randn(4, 32, 16, 16, device=device, requires_grad=True)
        pm = torch.full((2, 1, 32, 32), pm_val, device=device)
        out_f8, stats = hr64(f8, fs4, pm, B=2, T=2)
        (out_f8.sum() + stats.sum()).backward()
        assert torch.isfinite(out_f8).all() and torch.isfinite(f8.grad).all() and torch.isfinite(fs4.grad).all()

    q8 = CausalObjDistQ8(d_in=32, d_q=16, c_lda=8).to(device=device)
    q8.q8_out_proj.weight.data.normal_(0.0, 0.05)
    for pm_val in (0.0, 1.0):
        xn = torch.randn(2, 2, 4, 4, 32, device=device, requires_grad=True)
        pm = torch.full((2, 1, 32, 32), pm_val, device=device)
        dq, mm = q8(xn, pm, torch.zeros(2, 2, 4, 4, device=device), torch.ones(2, 2, device=device))
        (dq.sum() + mm.sum()).backward()
        assert torch.isfinite(dq).all() and torch.isfinite(mm).all() and torch.isfinite(xn.grad).all()

    # Verify shielded tiny/zero-init params NEVER leak into aux_conv_normuon
    shielded_tokens = (
        "ring_proto_s4.",
        "s8_win_fusion.out_proj",
        "s8_win_fusion.qkv",
        "s8_win_fusion.coarse_s8_head",
        "s8_win_fusion.mask_fuse",
        "hr64_ridgelda.out_proj.1",
        "obj_dist_q8.q8_out_proj",
    )
    with torch.device("meta"):
        for preset in (
            "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8win2_2048_l8",
            "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_hr64_asymtopk_2048_l8",
            "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_gdnfreeze_q8_2048_l8",
        ):
            m = build_vos_model(preset)
            leaks = [
                n for n, p in m.named_parameters()
                if _is_aux_conv_normuon_eligible(n, p) and any(tok in n for tok in shielded_tokens)
            ]
            assert not leaks, f"Shielded params leaked into aux_conv_normuon on {preset}: {leaks}"


def test_compilable_vos_loss_gen9_fp32_parity_and_zero_recompiles() -> None:
    """Gen 9A `#853`: CompilableVOSLoss FP32 parity (L_dist v2, L_proto, L_flicker, L_occ_brier) + 0 recompiles."""
    _need_cuda()
    from torch._dynamo.utils import counters
    from second_opt.vos.loss_kernels import CompilableVOSLoss, make_compilable_vos_loss
    from second_opt.vos.loss_kernels_q4 import (
        compute_distractor_v2_loss,
        compute_flicker_loss,
        compute_occ_brier_loss,
        compute_proto_margin_loss,
    )
    from second_opt.vos.metrics import VOSLoss

    device = torch.device("cuda")
    torch.manual_seed(42)
    B, T, H, W = 2, 5, 64, 64
    z1 = torch.randn(B, T, 1, H, W, device=device, dtype=torch.bfloat16, requires_grad=True)
    z2 = z1.detach().clone().requires_grad_(True)
    o1 = torch.randn(B, T, device=device, dtype=torch.bfloat16, requires_grad=True)
    o2 = o1.detach().clone().requires_grad_(True)
    q1 = torch.randn(B, T, 16, 16, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
    q2 = q1.detach().clone().requires_grad_(True)
    k1 = torch.randn(B, 1, 16, 16, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
    k2 = k1.detach().clone().requires_grad_(True)
    y = (torch.rand(B, T, 1, H, W, device=device) > 0.7).float()
    y[0, 2] = 0.0
    dist = torch.rand(B, T, 1, H, W, device=device) > 0.8
    vf = torch.ones(B, T, device=device)
    vf[1, 4] = 0.0
    sw = torch.tensor([1.0, 1.5], device=device)

    base = VOSLoss(
        loss_version="v2",
        ohem_weight=0.0,
        lovasz_weight=0.0,
        tversky_weight=0.0,
        boundary_tversky_weight=0.0,
        empty_max_logit_weight=0.0,
        occ_weight=0.0,
        joint_empty_weight=0.0,
        prompt_recon_weight=0.0,
        aux_weight=0.0,
        corr_aux_weight=0.0,
        distractor_loss_weight=0.15,
        distractor_margin=0.5,
        distractor_gamma=1.0,
    )
    crit = make_compilable_vos_loss(
        base,
        device=device,
        compile_core=True,
        fullgraph=True,
        enable_distractor_schedule=True,
        enable_proto_schedule=True,
        enable_flicker_schedule=True,
        enable_occ_brier_schedule=True,
        distractor_topk_pixels=64,
        distractor_topk_blend=0.5,
        distractor_min_pixels=4.0,
        proto_loss_weight=0.05,
        proto_margin_same=0.25,
        proto_margin_anc=0.20,
        flicker_loss_weight=0.10,
        flicker_occ_weight=0.05,
        occ_brier_weight=0.25,
    )
    assert isinstance(crit, CompilableVOSLoss)

    loss_c, met_c = crit(
        z1,
        y,
        occ_logits=o1,
        valid_frame_mask=vf,
        sample_weights=sw,
        corr_aux_dict={"q": q1, "k": k1, "hw": (16, 16)},
        distractor_mask=dist,
        return_metrics=True,
    )
    loss_c.backward()

    l_dist_ref = compute_distractor_v2_loss(
        z2, y, dist, valid_frame_mask=vf, sample_weights=sw,
        margin=0.5, gamma=1.0, guard_radius=2, min_pixels=4.0,
        topk_pixels=64, topk_blend=0.5, slice_prop=True,
    )
    l_proto_ref = compute_proto_margin_loss(
        {"q": q2, "k": k2, "hw": (16, 16)}, y, distractor_mask=dist,
        valid_frame_mask=vf, sample_weights=sw, margin_same=0.25, margin_anc=0.20,
    )
    l_fl_ref, l_flo_ref = compute_flicker_loss(
        z2, y, occ_logits=o2, valid_frame_mask=vf, sample_weights=sw, slice_prop=True,
    )
    gt_vis_prop = (y[:, 1:].sum(dim=(2, 3, 4)) > 0.5).float()
    l_ob_ref = compute_occ_brier_loss(o2[:, 1:], gt_vis_prop, vf[:, 1:], sw)
    loss_ref = 0.15 * l_dist_ref + 0.05 * l_proto_ref + 0.10 * l_fl_ref + 0.05 * l_flo_ref + 0.25 * l_ob_ref
    loss_ref.backward()

    assert abs(loss_c.item() - loss_ref.item()) < 1e-4
    assert abs(met_c["loss_distractor"] - l_dist_ref.item()) < 1e-4
    assert abs(met_c["loss_proto"] - l_proto_ref.item()) < 1e-4
    assert abs(met_c["loss_flicker"] - l_fl_ref.item()) < 1e-4
    assert abs(met_c["loss_flicker_occ"] - l_flo_ref.item()) < 1e-4
    assert abs(met_c["loss_occ_brier"] - l_ob_ref.item()) < 1e-4
    assert (z1.grad - z2.grad).abs().max().item() < 1e-4
    assert (o1.grad - o2.grad).abs().max().item() < 1e-4
    assert (q1.grad - q2.grad).abs().max().item() < 1e-4
    assert (k1.grad - k2.grad).abs().max().item() < 1e-4

    # Verify aux_f16 fallback parity for L_proto when corr_aux_dict is None
    f16_1 = torch.randn(B, T, 16, 16, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
    f16_2 = f16_1.detach().clone().requires_grad_(True)
    crit_f16 = make_compilable_vos_loss(
        base, device=device, compile_core=False, proto_loss_weight=0.05, distractor_topk_pixels=0,
    )
    crit_f16.set_distractor_loss_weight(0.0)
    l_f16, m_f16 = crit_f16(
        z1.detach(), y, valid_frame_mask=vf, sample_weights=sw, aux_f16=f16_1, distractor_mask=dist, return_metrics=True,
    )
    l_f16.backward()
    l_f16_ref = 0.05 * compute_proto_margin_loss(
        {"q": f16_2, "k": f16_2[:, 0], "hw": (16, 16)}, y, distractor_mask=dist, valid_frame_mask=vf, sample_weights=sw,
    )
    l_f16_ref.backward()
    assert abs(l_f16.item() - l_f16_ref.item()) < 1e-4
    assert (f16_1.grad - f16_2.grad).abs().max().item() < 1e-4

    # Verify ZERO mid-run Dynamo recompiles across dynamic schedule updates + None/Tensor distractor_mask
    torch._dynamo.reset()
    crit_dyn = make_compilable_vos_loss(
        base,
        device=device,
        compile_core=True,
        fullgraph=True,
        enable_distractor_schedule=True,
        enable_proto_schedule=True,
        enable_flicker_schedule=True,
        enable_occ_brier_schedule=True,
        distractor_topk_pixels=64,
        distractor_topk_blend=0.5,
        proto_loss_weight=0.0,
        flicker_loss_weight=0.0,
        flicker_occ_weight=0.0,
        occ_brier_weight=0.0,
    )
    frames_after_0 = 0
    for step, (dw, pw, fw, fow, obw, dm) in enumerate([
        (0.0, 0.0, 0.0, 0.0, 0.0, None),
        (0.15, 0.05, 0.10, 0.05, 0.25, dist),
        (0.05, 0.02, 0.05, 0.02, 0.10, None),
        (0.0, 0.0, 0.0, 0.0, 0.0, dist),
    ]):
        crit_dyn.set_distractor_loss_weight(dw)
        crit_dyn.set_proto_loss_weight(pw)
        crit_dyn.set_flicker_loss_weight(fw)
        crit_dyn.set_flicker_occ_weight(fow)
        crit_dyn.set_occ_brier_weight(obw)
        zl = z1.detach().clone().requires_grad_(True)
        ol = o1.detach().clone().requires_grad_(True)
        ql = q1.detach().clone().requires_grad_(True)
        kl = k1.detach().clone().requires_grad_(True)
        loss_s, _ = crit_dyn(
            zl, y, occ_logits=ol, valid_frame_mask=vf, sample_weights=sw,
            corr_aux_dict={"q": ql, "k": kl, "hw": (16, 16)}, distractor_mask=dm, return_metrics=False,
        )
        loss_s.backward()
        if step == 0:
            frames_after_0 = counters["frames"]["ok"]
    assert counters["frames"]["ok"] == frames_after_0, f"Unexpected recompile: {frames_after_0} -> {counters['frames']['ok']}"


def test_d2_convnext_pw_mlp_resid_c_le_64_gate_parity() -> None:
    """Gen 9A `#856`/`#857`: D2 Triton kernel strictly gated to C<=64; C>=128 uses fast cuDNN fallback with exact parity."""
    _need_cuda()
    import second_opt.vos.fused_gn_gelu as fgn

    device = torch.device("cuda")
    torch.manual_seed(7)
    for C, H, W in ((64, 32, 32), (128, 16, 16), (256, 16, 16)):
        M_mid = 2 * C
        h = torch.randn(4, C, H, W, device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
        x = torch.randn(4, C, H, W, device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
        w1 = (torch.randn(M_mid, C, 1, 1, device=device, dtype=torch.bfloat16) * 0.05).to(memory_format=torch.channels_last).requires_grad_(True)
        w2 = (torch.randn(C, M_mid, 1, 1, device=device, dtype=torch.bfloat16) * 0.05).to(memory_format=torch.channels_last).requires_grad_(True)
        y = fgn.fused_convnext_pw_mlp_resid(h, x, w1, w2)
        assert y.is_contiguous(memory_format=torch.channels_last)
        gy = torch.randn_like(y)
        y.backward(gy)

        hr = h.detach().float().requires_grad_(True)
        xr = x.detach().float().requires_grad_(True)
        w1r = w1.detach().float().requires_grad_(True)
        w2r = w2.detach().float().requires_grad_(True)
        yr = xr + F.conv2d(F.gelu(F.conv2d(hr, w1r)), w2r)
        yr.backward(gy.float())
        assert (y.float() - yr).abs().max().item() < 5e-2
        assert (h.grad.float() - hr.grad).abs().max().item() < 8e-2
        assert (x.grad.float() - xr.grad).abs().max().item() < 5e-2


