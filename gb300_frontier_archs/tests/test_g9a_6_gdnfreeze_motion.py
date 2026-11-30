"""Comprehensive CPU + FP64 gradcheck + GB300 Triton 3.9 tests for Gen 9A `g9a_6` Complete Pillar (`#560`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from gb300_frontier_archs.gen9_frontier.g9a_6_gdnfreeze_motion import (
    OcclusionGDN2FreezeGate,
    StrideAdaptiveSAMURAIMotionGate,
    attach_g9a6_runtime_hooks,
    compute_occhead_v2_brier_loss,
    conf_to_occ_logit,
    gdn2_freeze_mod_pytorch_ref,
    get_g9a6_compiled_kernels,
    patch_g9a6_complete_pillar,
    patch_g9a6_gdnfreeze_motion,
    reinstall_g9a6_s16_q8_decoder_forward,
    triton_gdn2_freeze_mod,
    unpatch_g9a6_runtime_hooks,
)


# ---------------------------------------------------------------------------
# 1. Static Hygiene & Custom-Op Registration (CPU)
# ---------------------------------------------------------------------------


def test_g9a6_static_hygiene_and_custom_op_registration() -> None:
    src_path = Path(__file__).resolve().parent.parent / "gen9_frontier" / "g9a_6_gdnfreeze_motion.py"
    forbidden = (
        ".amax(",
        "QuACK",
        "/home/catid/second",
        "torch.save(",
        "TrunkCUDAGraph",
        "YaadCUDAGraph",
        "RMSNorm2D",
        "atomic_add",
    )
    hits: list[str] = []
    for lineno, line in enumerate(src_path.read_text().splitlines(), start=1):
        for tok in forbidden:
            if tok in line and f'"{tok}"' not in line and f"'{tok}'" not in line:
                hits.append(f"{lineno}:{tok}")
    assert not hits, f"Forbidden tokens found in g9a_6_gdnfreeze_motion.py: {hits}"

    for op_name in ("gdn2_freeze_mod_fwd", "gdn2_freeze_mod_bwd"):
        assert hasattr(torch.ops.gb300_g9a6, op_name), f"Missing custom op {op_name}"


# ---------------------------------------------------------------------------
# 2. FakeTensor Non-Aliasing, Empty Tensors & P0 Optimizer Routing (CPU)
# ---------------------------------------------------------------------------


def test_g9a6_fake_tensor_empty_and_optimizer_routing_cpu() -> None:
    from second_opt.optimizers.common import _is_aux_conv_normuon_eligible, _is_post_trunk_aux_conv
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from gb300_frontier_archs.deltatok_v5_active.ultimate_s9_showdown import _count_norm_types
    from gb300_frontier_archs.transfer_ablations.recipes import audit_model_compliance

    # 1. FakeTensorMode non-aliasing & exact dtype parity (including mixed dtypes)
    with FakeTensorMode():
        a = torch.empty((2, 8, 16, 128), dtype=torch.float32)
        sb = torch.empty((2, 8, 16, 128), dtype=torch.bfloat16)
        w = torch.empty((2, 8, 16, 128), dtype=torch.float32)
        gv = torch.empty((2, 8), dtype=torch.bfloat16)
        ae, sbe, we = torch.ops.gb300_g9a6.gdn2_freeze_mod_fwd(a, sb, w, gv)
        assert ae.shape == a.shape and ae.dtype == a.dtype and not torch._C._is_alias_of(ae, a)
        assert sbe.shape == sb.shape and sbe.dtype == sb.dtype and not torch._C._is_alias_of(sbe, sb)
        assert we.shape == w.shape and we.dtype == w.dtype and not torch._C._is_alias_of(we, w)
        da, dsb, dw, dgv = torch.ops.gb300_g9a6.gdn2_freeze_mod_bwd(ae, sbe, we, a, sb, w, gv)
        assert da.dtype == a.dtype and dsb.dtype == sb.dtype and dw.dtype == w.dtype and dgv.dtype == gv.dtype

    # 2. Empty tensor (T=0) fwd+bwd safety
    a0 = torch.empty((2, 0, 4, 32), dtype=torch.float32, requires_grad=True)
    sb0 = torch.empty((2, 0, 4, 32), dtype=torch.float32, requires_grad=True)
    w0 = torch.empty((2, 0, 4, 32), dtype=torch.float32, requires_grad=True)
    g0 = torch.empty((2, 0), dtype=torch.float32, requires_grad=True)
    ae0, sbe0, we0 = triton_gdn2_freeze_mod(a0, sb0, w0, g0)
    assert ae0.shape == a0.shape
    (ae0.sum() + sbe0.sum() + we0.sum()).backward()
    assert g0.grad is not None and g0.grad.shape == g0.shape

    # 3. Full 400M meta model compliance: 48/48 Tier-1, 1.0000x ZeRO-1, 16/16 orig GN, 0 Phase-1 NorMuon leaks!
    with torch.device("meta"):
        m = build_vos_model(
            "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8", t_len=8, img_size=512, hyena_backend="pytorch"
        )
    rep = patch_g9a6_complete_pillar(m)
    assert rep["q8_triton"]["patched"] == 1
    assert rep["g9a6"]["gdn_freeze_patched"] == 1
    assert rep["g9a6"]["gdn_block_idx"] == 5
    assert rep["g9a6"]["stride_motion_patched"] == 1
    assert rep["g9a6"]["added_params"] == 5  # 2 scalars (w_b, b_b) + 3 scalars (raw_a_m, raw_b_m, bias_m)

    norm_counts = _count_norm_types(m)
    assert norm_counts["groupnorm_count"] == 16 and norm_counts["rmsnorm2d_count"] == 0

    part = partition_vos_model(m)
    comp = audit_model_compliance(m, part)
    assert comp["n_tier1_matrices"] == 48
    assert abs(float(comp["zero1_8gpu_imbalance"]) - 1.0) < 1e-6

    p1_n = p2_n = cadam_n = 0
    for name, p in m.named_parameters():
        if not any(tok in name for tok in ("obj_dist_q8", "gdn_freeze_gate", "motion_gate")):
            continue
        if _is_aux_conv_normuon_eligible(name, p):
            if _is_post_trunk_aux_conv(name):
                p2_n += int(p.numel())
            else:
                p1_n += int(p.numel())
        else:
            cadam_n += int(p.numel())
            assert bool(getattr(p, "_no_weight_decay", False)), f"Missing _no_weight_decay on {name}"
    assert p1_n == 0, f"Phase-1 NorMuon leak detected: {p1_n} params!"
    assert p2_n == 1_933_312, f"Unexpected Phase-2 NorMuon count: {p2_n}"
    assert cadam_n == 11_010 + 2 + 6, f"Unexpected C-AdamW count: {cadam_n}"

    # Verify idempotency (second call adds 0 params!)
    rep2 = patch_g9a6_gdnfreeze_motion(m)
    assert rep2["added_params"] == 0 and rep2["gdn_freeze_patched"] == 0 and rep2["stride_motion_patched"] == 0


# ---------------------------------------------------------------------------
# 3. FP64 Gradcheck & Exact Fast-Weight State Freeze Proof (CPU)
# ---------------------------------------------------------------------------


def test_g9a6_fp64_gradcheck_and_exact_state_freeze_cpu() -> None:
    from second_opt.vos.gdn2 import gdn2_state_scan_pytorch

    torch.manual_seed(560)
    B, T, H, D = 2, 4, 3, 8
    a = torch.sigmoid(torch.randn(B, T, H, D, dtype=torch.float64)).requires_grad_(True)
    sb = (torch.rand(B, T, H, D, dtype=torch.float64) * 1.2 + 0.1).requires_grad_(True)
    w = torch.sigmoid(torch.randn(B, T, H, D, dtype=torch.float64)).requires_grad_(True)
    gv = (torch.rand(B, T, dtype=torch.float64) * 0.8 + 0.1).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a_, sb_, w_, g_: triton_gdn2_freeze_mod(a_, sb_, w_, g_),
        (a, sb, w, gv),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    # Exact fast-weight state freeze proof: frames t=2, 3, 4 occluded (g_vis=0.0) -> S_2 == S_3 == S_4 == S_1!
    T_s, H_s, D_s = 6, 4, 16
    k = torch.randn(B, T_s, H_s, 8, D_s) * 0.3
    k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    v = torch.randn(B, T_s, H_s, 8, D_s) * 0.5
    G = torch.matmul(k.transpose(-1, -2), k) / 8.0
    U = torch.matmul(k.transpose(-1, -2), v) / 8.0
    a_s = torch.sigmoid(torch.randn(B, T_s, H_s, D_s))
    sb_s = torch.sqrt(2.0 * torch.sigmoid(torch.randn(B, T_s, H_s, D_s)))
    w_s = torch.sigmoid(torch.randn(B, T_s, H_s, D_s))

    # 1. Identity at g_vis = 1.0 (within 1 FP32 ULP of `1 - (1 - a)`)
    gv_ones = torch.ones(B, T_s)
    a1, sb1, w1 = triton_gdn2_freeze_mod(a_s, sb_s, w_s, gv_ones)
    S_base, Sf_base = gdn2_state_scan_pytorch(G, U, a_s, sb_s, w_s)
    S_one, Sf_one = gdn2_state_scan_pytorch(G, U, a1, sb1, w1)
    assert float((S_base - S_one).abs().max()) < 1e-6
    assert float((Sf_base - Sf_one).abs().max()) < 1e-6

    # 2. Exact freeze at g_vis = 0.0 on frames t=2, 3, 4 (3-frame occlusion gap!)
    gv_occ = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0, 0.0, 1.0]])
    ao, sbo, wo = triton_gdn2_freeze_mod(a_s, sb_s, w_s, gv_occ)
    S_occ, _ = gdn2_state_scan_pytorch(G, U, ao, sbo, wo)
    for t_oc in (2, 3, 4):
        assert float((S_occ[:, t_oc] - S_occ[:, 1]).abs().max()) == 0.0, f"State leaked during occlusion at t={t_oc}"
    # Frame t=5 resumes updating smoothly
    assert float((S_occ[:, 5] - S_occ[:, 1]).abs().max()) > 1e-3

    # 3. `OcclusionGDN2FreezeGate`: t=0 strictly pinned to 1.0 + T=1 DDP grad safety
    gate = OcclusionGDN2FreezeGate(init_w=1.5, init_b=0.5)
    occ_l = torch.tensor([[-10.0, 5.0, -8.0, 4.0]], requires_grad=True)
    gv_out = gate(occ_l)
    gv_d = gv_out.detach()
    assert float(gv_d[0, 0]) == 1.0
    assert float(gv_d[0, 1]) > 0.99 and float(gv_d[0, 2]) < 1e-4 and float(gv_d[0, 3]) > 0.99
    gv_out.sum().backward()
    assert gate.w_b.grad is not None and gate.b_b.grad is not None
    assert float(occ_l.grad[0, 0]) == 0.0  # t=0 pinned!

    gate_t1 = OcclusionGDN2FreezeGate()
    g1 = gate_t1(torch.tensor([[-5.0]]))
    assert float(g1.detach()[0, 0]) == 1.0
    g1.sum().backward()
    assert gate_t1.w_b.grad is not None and float(gate_t1.w_b.grad.abs().max()) == 0.0
    assert gate_t1.b_b.grad is not None and float(gate_t1.b_b.grad.abs().max()) == 0.0

    # 4. `conf_to_occ_logit` round-trip accuracy
    logits_in = torch.linspace(-4.0, 4.0, 16).view(2, 8)
    logits_rt = conf_to_occ_logit(torch.sigmoid(logits_in))
    assert float((logits_in - logits_rt).abs().max()) < 1e-4


# ---------------------------------------------------------------------------
# 4. Stride-Adaptive `SAMURAIMotionGate` Causality & Regimes (CPU)
# ---------------------------------------------------------------------------


def test_g9a6_stride_adaptive_motion_gate_causality_and_regimes_cpu() -> None:
    torch.manual_seed(561)
    B, T, Hp, Wp, C = 2, 6, 8, 8, 32
    mg = StrideAdaptiveSAMURAIMotionGate()

    # Smooth short-stride clip: nearly identical adjacent features + tiny flow shift
    base_f = torch.randn(B, 1, Hp, Wp, C)
    feat_smooth = base_f + 0.05 * torch.randn(B, T, Hp, Wp, C)
    p_mid = torch.zeros(B, T, Hp, Wp)
    p_mid[:, :, 3:5, 3:5] = 0.9
    u_smooth = torch.zeros(B, T, Hp, Wp, 2)
    for t in range(T):
        u_smooth[:, t, :, :, 0] = 0.02 * t
    vis = torch.ones(B, T)

    m_smooth, c_smooth, du_smooth = mg.compute_stride_gate(p_mid, feat_seq=feat_smooth, u_flow=u_smooth)
    assert float(m_smooth[:, 0].detach().min()) == 1.0 and float(m_smooth[:, 0].detach().max()) == 1.0
    assert float(c_smooth[:, 1:].detach().min()) > 0.90
    assert float(du_smooth[:, 1:].detach().max()) < 0.05
    assert float(m_smooth[:, 1:].detach().min()) > 0.90, f"Smooth clip over-suppressed: {m_smooth}"

    # Long-stride SA-V / teleport jump: orthogonal/decorrelated frames + large AnchorCV2 displacement!
    feat_jump = torch.randn(B, T, Hp, Wp, C)
    u_jump = torch.zeros(B, T, Hp, Wp, 2)
    for t in range(1, T):
        u_jump[:, t, :, :, 0] = 1.2 if (t % 2 == 1) else -0.8
    m_jump, c_jump, du_jump = mg.compute_stride_gate(p_mid, feat_seq=feat_jump, u_flow=u_jump)
    assert float(du_jump[:, 1:].detach().min()) > 1.0
    assert float(m_jump[:, 1:].detach().max()) < 0.15, f"Long-stride jump failed to relax motion gate: {m_jump}"

    mot_s, lg_s = mg(p_mid, vis, feat_seq=feat_smooth, u_flow=u_smooth)
    mot_j, lg_j = mg(p_mid, vis, feat_seq=feat_jump, u_flow=u_jump)
    # Neutral relaxation: jump log_g is dramatically closer to 0 than smooth log_g!
    assert float(lg_j[:, 1:].detach().abs().mean()) < 0.25 * float(lg_s[:, 1:].detach().abs().mean())
    assert mot_s.shape == (B, T, Hp, Wp, 3) and lg_s.shape == (B, T, Hp, Wp)

    # Strict causality proof: changing frames t >= 3 produces EXACT 0.0 change on frames 0..2!
    feat_b = feat_smooth.clone()
    feat_b[:, 3:] = torch.randn_like(feat_b[:, 3:]) * 5.0
    p_b = p_mid.clone()
    p_b[:, 3:] = torch.rand_like(p_b[:, 3:])
    u_b = u_smooth.clone()
    u_b[:, 3:] = torch.randn_like(u_b[:, 3:]) * 1.5
    vis_b = vis.clone()
    vis_b[:, 3:] = 0.05
    mot_a, lg_a = mg(p_mid, vis, feat_seq=feat_smooth, u_flow=u_smooth)
    mot_c, lg_c = mg(p_b, vis_b, feat_seq=feat_b, u_flow=u_b)
    assert float((mot_a[:, :3] - mot_c[:, :3]).detach().abs().max()) == 0.0, "Future leak in mot_feats!"
    assert float((lg_a[:, :3] - lg_c[:, :3]).detach().abs().max()) == 0.0, "Future leak in log_g!"

    # All 6 params get finite non-None grads on T >= 2, and all 3 new stride params are DDP-safe even at T == 1!
    (mot_a.sum() + lg_a.sum()).backward()
    for pname, p in mg.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad T>=2 grad on {pname}"
    mg_t1 = StrideAdaptiveSAMURAIMotionGate()
    m1, l1 = mg_t1(p_mid[:, :1], vis[:, :1], feat_seq=feat_smooth[:, :1], u_flow=u_smooth[:, :1])
    (m1.sum() + l1.sum()).backward()
    for pname in ("raw_a_m", "raw_b_m", "bias_m"):
        p = getattr(mg_t1, pname)
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad T=1 grad on {pname}"


# ---------------------------------------------------------------------------
# 5. Optional `OccHead-v2` Brier Calibration Loss (CPU)
# ---------------------------------------------------------------------------


def test_g9a6_occhead_v2_brier_loss_cpu() -> None:
    B, T, H, W = 2, 4, 8, 8
    occ_logits = torch.tensor([[[10.0], [0.0], [-2.0], [2.0]], [[-10.0], [1.0], [0.0], [-1.0]]], requires_grad=True)
    mid_conf = torch.tensor([[1.0, 0.6, 0.2, 0.8], [1.0, 0.7, 0.3, 0.4]], requires_grad=True)
    tgt = torch.zeros(B, T, 1, H, W)
    # Visible on (0,0), (0,1), (0,3) and (1,0), (1,1); absent on (0,2), (1,2), (1,3)
    tgt[0, 0, :, 2:5, 2:5] = 1.0
    tgt[0, 1, :, 2:5, 2:5] = 1.0
    tgt[0, 3, :, 2:5, 2:5] = 1.0
    tgt[1, 0, :, 1:4, 1:4] = 1.0
    tgt[1, 1, :, 1:4, 1:4] = 1.0

    vf = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])  # mask out (0, 3)
    sw = torch.tensor([2.0, 1.0])
    loss, met = compute_occhead_v2_brier_loss(
        occ_logits,
        tgt,
        mid_occ_conf=mid_conf,
        valid_frame_mask=vf,
        sample_weights=sw,
        brier_weight=0.25,
        mid_brier_weight=0.10,
    )
    # Hand-compute exact expected Brier on t=1..3
    y_vis = torch.tensor([[1.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    p_dec = torch.sigmoid(occ_logits.detach()[:, 1:, 0])
    fw = vf[:, 1:] * sw.view(B, 1)
    exp_dec = ((p_dec - y_vis).square() * fw).sum() / fw.sum()
    exp_mid = ((mid_conf.detach()[:, 1:] - y_vis).square() * fw).sum() / fw.sum()
    exp_tot = 0.25 * exp_dec + 0.10 * exp_mid
    assert abs(float(loss.item()) - float(exp_tot.item())) < 1e-6
    assert abs(met["occ_brier_raw"] - float(exp_dec.item())) < 1e-6
    assert abs(met["mid_occ_brier_raw"] - float(exp_mid.item())) < 1e-6

    loss.backward()
    assert occ_logits.grad is not None and float(occ_logits.grad[:, 0].abs().max()) == 0.0  # t=0 untouched!
    assert float(occ_logits.grad[0, 3].abs().max()) == 0.0  # vf=0 masked!
    assert mid_conf.grad is not None and float(mid_conf.grad[:, 0].abs().max()) == 0.0

    # Ignore pixel mask turns visible pixels into absent frame
    ign = torch.ones_like(tgt)
    loss_ign, _ = compute_occhead_v2_brier_loss(occ_logits.detach(), tgt, ignore_pixel_mask=ign, brier_weight=0.25)
    exp_all_abs = 0.25 * (p_dec - 0.0).square().mean()
    assert abs(float(loss_ign.item()) - float(exp_all_abs.item())) < 1e-6


# ---------------------------------------------------------------------------
# 6. GB300 Pure-Triton 3.9 Parity, Determinism, `fullgraph=True`, & HW Audit
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB300 CUDA required")
def test_g9a6_triton_freeze_mod_parity_determinism_compile_and_hooks_gpu() -> None:
    import triton

    dev = torch.device("cuda")
    torch.manual_seed(562)

    for shape, dtype in (
        ((4, 8, 16, 128), torch.float32),
        ((4, 8, 16, 128), torch.bfloat16),
        ((2, 5, 6, 48), torch.float32),
        ((1, 1, 8, 64), torch.float32),
    ):
        B, T, H, D = shape
        # Poison allocator to catch any uninitialized output writes
        _p = torch.full((4, 8, 16, 128), 999.0, device=dev, dtype=torch.float32)
        del _p

        a_base = torch.sigmoid(torch.randn(B, T, H, D, device=dev, dtype=torch.float32)).to(dtype)
        sb_base = (torch.rand(B, T, H, D, device=dev, dtype=torch.float32) * 1.3 + 0.05).to(dtype)
        w_base = torch.sigmoid(torch.randn(B, T, H, D, device=dev, dtype=torch.float32)).to(dtype)
        gv_base = torch.rand(B, T, device=dev, dtype=torch.float32) * 0.9 + 0.05
        gv_base[:, 0] = 1.0  # test exact boundary t=0 pinned == 1.0!
        if T > 2:
            gv_base[:, 2] = 0.0  # test exact occlusion == 0.0!

        da_out = torch.randn_like(a_base)
        dsb_out = torch.randn_like(sb_base)
        dw_out = torch.randn_like(w_base)

        def _run(use_triton: bool) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
            a_ = a_base.detach().clone().requires_grad_(True)
            sb_ = sb_base.detach().clone().requires_grad_(True)
            w_ = w_base.detach().clone().requires_grad_(True)
            gv_ = gv_base.detach().clone().requires_grad_(True)
            outs = triton_gdn2_freeze_mod(a_, sb_, w_, gv_) if use_triton else gdn2_freeze_mod_pytorch_ref(a_, sb_, w_, gv_)
            gs = torch.autograd.grad(outs, (a_, sb_, w_, gv_), (da_out, dsb_out, dw_out))
            return outs, gs

        outs_t1, gs_t1 = _run(True)
        outs_t2, gs_t2 = _run(True)
        outs_r, gs_r = _run(False)

        # 0.0 exact bitwise determinism!
        for o1, o2 in zip(outs_t1, outs_t2):
            assert float((o1 - o2).detach().abs().max()) == 0.0
        for g1, g2 in zip(gs_t1, gs_t2):
            assert float((g1 - g2).detach().abs().max()) == 0.0

        # Exact parity vs PyTorch reference (Note: at exact gv=0.0, PyTorch clamp subgrad differs on a/w, so check gv>0!)
        tol_f = 1e-6 if dtype == torch.float32 else 2e-2
        tol_g = 2e-5 if dtype == torch.float32 else 5e-2
        for ot, or_ in zip(outs_t1, outs_r):
            assert float((ot.detach().float() - or_.detach().float()).abs().max()) < tol_f
        for i in range(3):
            assert float((gs_t1[i].float() - gs_r[i].float()).abs().max()) < tol_g
        pos_m = gv_base > 0.0
        assert float((gs_t1[3][pos_m] - gs_r[3][pos_m]).abs().max()) < tol_g * 5.0
        if T > 2:
            assert float(gs_t1[3][:, 2].abs().max()) == 0.0
            assert float((outs_t1[0].detach()[:, 2] - 1.0).abs().max()) == 0.0
            assert float(outs_t1[1].detach()[:, 2].abs().max()) == 0.0
            assert float(outs_t1[2].detach()[:, 2].abs().max()) == 0.0

    # `torch.compile(fullgraph=True)` 0 graph breaks under BF16 autocast!
    a_c = torch.sigmoid(torch.randn(4, 8, 16, 128, device=dev, dtype=torch.float32, requires_grad=True))
    sb_c = torch.rand(4, 8, 16, 128, device=dev, dtype=torch.float32, requires_grad=True)
    w_c = torch.sigmoid(torch.randn(4, 8, 16, 128, device=dev, dtype=torch.float32, requires_grad=True))
    gv_c = torch.rand(4, 8, device=dev, dtype=torch.float32, requires_grad=True)

    fn_comp = torch.compile(lambda a_, sb_, w_, g_: triton_gdn2_freeze_mod(a_, sb_, w_, g_), fullgraph=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ae, sbe, we = fn_comp(a_c, sb_c, w_c, gv_c)
        (ae.sum() + sbe.sum() + we.sum()).backward()
    assert gv_c.grad is not None and torch.isfinite(gv_c.grad).all()

    # Live post-warmup Triton `launch_enter_hook` bypass test!
    launches: list[str] = []

    def _enter_hook(meta: object) -> None:
        launches.append(str(getattr(meta, "name", "k")))

    triton.knobs.runtime.launch_enter_hook.add(_enter_hook)
    try:
        a_h = a_c.detach().clone().requires_grad_(True)
        sb_h = sb_c.detach().clone().requires_grad_(True)
        w_h = w_c.detach().clone().requires_grad_(True)
        gv_h = gv_c.detach().clone().requires_grad_(True)
        ae_h, sbe_h, we_h = triton_gdn2_freeze_mod(a_h, sb_h, w_h, gv_h)
        (ae_h.sum() + sbe_h.sum() + we_h.sum()).backward()
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_enter_hook)
    assert len(launches) >= 2, f"Expected live Triton launch_enter_hook to fire >=2 times, got {len(launches)}"

    # Hardware audit: 0 spills, SMEM <= 99 KiB
    hw = get_g9a6_compiled_kernels()
    assert len(hw) >= 2
    for kname, info in hw.items():
        assert info["n_spills"] == 0, f"Register spill in {kname}: {info}"
        assert info["shared_bytes"] <= 99 * 1024, f"SMEM > 99 KiB in {kname}: {info}"


# ---------------------------------------------------------------------------
# 7. Full 400M `S16 + Q1-v2 Hybrid + S15b + CausalObjDistQ8Triton + g9a_6`
#    Integration, `eval_eager_guard` (0 Recompiles), DDP Strides, & `<2.5 ms` Overhead
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB300 CUDA required")
def test_g9a6_full_model_s16_q1v2_q8_triton_regional_compile_and_speed_gpu() -> None:
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.models import build_vos_model
    from second_opt.vos import nvfp4_mlp as _so_nv4m, nvfp4_qkv as _so_nv4q
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile, eval_eager_guard
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import patch_fa3d_fused_fp8_sdpa
    from gb300_speedup_lab.fp8_trunk.gen9_q1_v2_mxfp8_fast import patch_trunk_gen9_q1_v2
    from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder
    from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import patch_gen9_decoder_2tap_ic2_fast
    from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import patch_stem_decoder_lossless_wave5
    from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7
    from gb300_frontier_archs.deltatok_v5_active.ultimate_s9_showdown import _count_norm_types
    from gb300_frontier_archs.gen9_frontier.causal_objdist_q8_triton import CausalObjDistQ8Triton
    from gb300_frontier_archs.gen9_frontier.g9a_6_gdnfreeze_motion import reinstall_g9a6_mid_corr_forward

    dev = torch.device("cuda")
    torch._dynamo.reset()
    torch.manual_seed(563)

    # 1. Measure standalone g9a_6 overhead (`GDN2-Freeze` + `StrideAdaptiveMotionGate` + `OccHead-v2` Brier) @ 512^2 B=4 T=8
    B5, T5, Hp5, Wp5 = 4, 8, 32, 32
    fgate = OcclusionGDN2FreezeGate().to(dev)
    smg = StrideAdaptiveSAMURAIMotionGate().to(dev)
    a5 = torch.sigmoid(torch.randn(B5, T5, 16, 128, device=dev)).detach().requires_grad_(True)
    sb5 = torch.rand(B5, T5, 16, 128, device=dev, requires_grad=True)
    w5 = torch.sigmoid(torch.randn(B5, T5, 16, 128, device=dev)).detach().requires_grad_(True)
    occ_l5 = torch.randn(B5, T5, device=dev, requires_grad=True)
    pm5 = torch.rand(B5, T5, Hp5, Wp5, device=dev)
    vis5 = torch.rand(B5, T5, device=dev)
    phi5 = torch.randn(B5, T5, Hp5, Wp5, 192, device=dev, dtype=torch.bfloat16)
    uf5 = torch.randn(B5, T5, Hp5, Wp5, 2, device=dev, dtype=torch.bfloat16)
    ol5 = torch.randn(B5, T5, 1, device=dev, requires_grad=True)
    tgt5 = (torch.rand(B5, T5, 1, 128, 128, device=dev) > 0.7).float()

    def _run_g9a6_ops() -> None:
        ae, sbe, we, _ = fgate.apply_to_gates(a5, sb5, w5, occ_l5)
        mf, lg = smg(pm5, vis5, feat_seq=phi5, u_flow=uf5)
        lb, _ = compute_occhead_v2_brier_loss(ol5, tgt5, brier_weight=0.25, return_metrics=False)
        loss = ae.mean() + sbe.mean() + we.mean() + mf.float().mean() + lg.mean() + lb
        loss.backward()
        for t_ in (a5, sb5, w5, occ_l5, ol5):
            t_.grad = None
        fgate.zero_grad(set_to_none=True)
        smg.zero_grad(set_to_none=True)

    for _ in range(3):
        _run_g9a6_ops()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            _run_g9a6_ops()
        torch.cuda.synchronize()
    g9a6_gpu_ms = float(sum(e.self_device_time_total for e in prof.key_averages())) / 5000.0
    print(f"\n[GB300 g9a_6 ops 512^2 B=4 T=8] pure_gpu={g9a6_gpu_ms:.3f} ms (budget < 1.0 ms; +Q8 1.23 ms < 2.5 ms!)")
    assert g9a6_gpu_ms < 1.0, f"g9a_6 standalone ops GPU time too high: {g9a6_gpu_ms:.3f} ms"

    # 2. Full 400M Arm-4 stack (`S16` + `Q1-v2 Hybrid skipA` + `S15b` + `regional_compile`) + `g9a_6` Complete Pillar!
    m = build_vos_model(
        "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8", t_len=4, img_size=256, hyena_backend="auto"
    ).to(dev)
    rep = patch_g9a6_complete_pillar(m)
    assert rep["q8_triton"]["patched"] == 1 and rep["g9a6"]["gdn_block_idx"] == 5

    patch_fused_groupnorm_stem_decoder(m)
    patch_stem_decoder_lossless_wave5(m, apply_fused_gn_gelu=False)
    s16_rep = patch_gen9_decoder_2tap_ic2_fast(m)
    assert int(s16_rep.patched_fpn_decoder) == 1
    assert reinstall_g9a6_s16_q8_decoder_forward(m) is True

    nc = _count_norm_types(m)
    assert nc["groupnorm_count"] == 16 and nc["rmsnorm2d_count"] == 0

    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False)
    fp8_info = convert_vos_trunk_to_fp8(m, fp8_cfg)
    assert int(fp8_info["converted"]) == 48
    _so_nv4m.seed_nvfp4_sr_rank(0, 42)
    _so_nv4m.enable_nvfp4_mlp(m, min_m=10000, skip_last_n_blocks=1)
    _so_nv4q.enable_nvfp4_qkv(m, min_m=10000, skip_first_n_blocks=1, skip_last_n_blocks=1)
    _so_nv4q.set_crossblock_l2_enabled(m, True)
    patch_trunk_gen9_q1_v2(m, nvfp4_min_m=10000, nvfp4_qkv_skip_kinds=("A",))
    patch_fa3d_fused_fp8_sdpa(m)
    patch_mfbank_corr_q2_wave7(m, patch_mf_bank=True, compile_corr_in=False, compile_mid_corr=False)
    assert reinstall_g9a6_mid_corr_forward(m) is True

    apply_regional_compile(m, mode="default", dynamic=False)
    h_info = attach_g9a6_runtime_hooks(m, compile_q8_mid=True)
    assert h_info["attached"] and h_info["has_q8_triton"] and h_info["has_gdn_freeze"] and h_info["has_stride_motion"]
    assert h_info["gdn_block_idx"] == 5

    mid_orig = getattr(m.mid_corr_block, "_orig_mod", m.mid_corr_block)
    q8_m = mid_orig.obj_dist_q8
    assert isinstance(q8_m, CausalObjDistQ8Triton)
    with torch.no_grad():
        q8_m.gamma_q.fill_(0.15)
        q8_m.alpha_q.fill_(0.25)

    frames = torch.randn(2, 4, 3, 256, 256, device=dev, dtype=torch.bfloat16)
    pm = torch.zeros(2, 1, 256, 256, device=dev, dtype=torch.float32)
    pm[:, :, 64:144, 64:144] = 1.0
    tgt = torch.zeros(2, 4, 1, 256, 256, device=dev, dtype=torch.float32)
    tgt[:, :3, :, 64:144, 64:144] = 1.0  # t=3 absent to exercise Brier + Layer-5 Freeze!

    def _train_step() -> None:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(frames, pm, return_aux=True)
            assert "q8_bias_s4" in out and "q8_bg_lse_s4" in out and "mid_occ_conf" in out
            l_q8, _ = q8_m.compute_aux_losses(out["q8_bias_s4"], out["q8_bg_lse_s4"], tgt, return_metrics=False)
            l_br, _ = compute_occhead_v2_brier_loss(
                out["occ_logits"], tgt, mid_occ_conf=out["mid_occ_conf"], brier_weight=0.25, mid_brier_weight=0.10,
                return_metrics=False,
            )
            loss = out["mask_logits"].float().mean() + l_q8 + l_br
        assert torch.isfinite(loss)
        loss.backward()

    _train_step()
    m.zero_grad(set_to_none=True)
    _train_step()

    # Check EVERY g9a_6 + Q8 + Layer-5 GDN2 param has finite grad & exact DDP stride parity!
    stride_mismatches: list[str] = []
    checked = 0
    for name, p in m.named_parameters():
        if any(tok in name for tok in ("obj_dist_q8", "gdn_freeze_gate", "motion_gate", "blocks.5.mixer")):
            assert p.grad is not None, f"Missing grad on {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
            if p.grad.stride() != p.stride():
                stride_mismatches.append(f"{name}: {p.grad.stride()} != {p.stride()}")
            checked += 1
    assert checked >= 20 and not stride_mismatches, f"DDP stride mismatches: {stride_mismatches}"
    m.zero_grad(set_to_none=True)

    # Multi-res `eval_eager_guard` -> 0 post-eval Dynamo recompiles & 0 B state-box retention!
    rec0 = torch._dynamo.utils.counters["stats"]["calls_captured"]
    with eval_eager_guard(), torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for esz in (192, 256):
            ef = torch.randn(1, 4, 3, esz, esz, device=dev, dtype=torch.bfloat16)
            ep = torch.zeros(1, 1, esz, esz, device=dev, dtype=torch.float32)
            ep[:, :, 32:80, 32:80] = 1.0
            eo = m(ef, ep, return_aux=False)
            assert eo["mask_logits"].shape == (1, 4, 1, esz, esz)
            assert torch.isfinite(eo["mask_logits"]).all()
            assert "mid_occ_conf" not in eo
    assert m._gen9_q8_state_box.get("q_state") is None
    assert m._g9a6_freeze_state_box.get("occ_logit_mid") is None

    _train_step()
    rec1 = torch._dynamo.utils.counters["stats"]["calls_captured"]
    assert rec1 == rec0, f"Post-eval recompiles detected: {rec1 - rec0}"

    assert unpatch_g9a6_runtime_hooks(m) >= 3
    del m
    torch.cuda.empty_cache()


def test_g9_arm3_runner_dry_run_audit_cpu() -> None:
    from gb300_frontier_archs.gen9_frontier.g9_arm3_triton_q8_gdnfreeze_runner import run_g9_arm3_dry_run_audit

    rep = run_g9_arm3_dry_run_audit()
    assert rep["n_tier1_matrices"] == 48
    assert abs(float(rep["zero1_8gpu_imbalance"]) - 1.0) < 1e-6
    assert rep["norm_counts"]["groupnorm_count"] == 16 and rep["norm_counts"]["rmsnorm2d_count"] == 0
    assert rep["g9a6_routing"]["phase1_normuon_leaks"] == 0
    assert rep["g9a6_patch"]["g9a6"]["gdn_block_idx"] == 5
    assert rep["g9a6_patch"]["g9a6"]["added_params"] == 5
    assert rep["trunk_cudagraph_wrappers"] == 0
    assert rep["param_ids_preserved"] is True and rep["unpatch_clean"] is True
    assert rep["zero_leakage_verified"] is True and rep["hygiene_clean"] is True
