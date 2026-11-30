"""CPU & GB300 GPU verification suite for Gen 9A `g9a_7` (`S8WindowFusionV2Fast` & `RingProtoPS4xFast`)."""

from __future__ import annotations

import statistics
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from gb300_frontier_archs.gen9_frontier.s8_window_fusion_v2_fast import (
    RingProtoPS4xFast,
    S8WindowFusionV2Fast,
    _ring_proto_margin_bwd_pytorch,
    _ring_proto_margin_fwd_pytorch,
    _s8_warp_cues_pytorch,
    audit_g9a7_phase1_normuon_zero_leaks,
    compute_ring_proto_coarse_loss,
    compute_s8_warp_prior_cues,
    patch_g9a7_complete_pillar,
    reinstall_g9a7_decoder_forward,
    ring_proto_margin_triton,
    s8_warp_cues_triton,
    unpatch_g9a7_decoder_forward,
)


def _gpu_available() -> bool:
    return torch.cuda.is_available()


# ---------------------------------------------------------------------------
# Test 1: Policy & Hygiene Invariants + FakeTensorMode Parity (CPU)
# ---------------------------------------------------------------------------


def test_g9a7_policy_hygiene_and_faketensor_cpu() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    src = Path(__file__).resolve().parent.parent / "gen9_frontier" / "s8_window_fusion_v2_fast.py"
    text = src.read_text(encoding="utf-8")
    for tok in (".amax(", "QuACK", "/home/catid/second", "torch.save(", "TrunkCUDAGraph", "YaadCUDAGraph"):
        assert tok not in text, f"Forbidden token `{tok}` found in {src.name}!"
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#") or s.startswith('"') or s.startswith("'") or "ZERO" in s or "0`" in s:
            continue
        assert "RMSNorm2D(" not in s and "import RMSNorm2D" not in s, f"RMSNorm2D usage found: {s}"

    # Verify custom-op FakeTensorMode parity including empty B==0 / T==0
    with FakeTensorMode():
        for B, T, H, W in ((2, 4, 16, 16), (0, 4, 16, 16), (2, 0, 16, 16)):
            m0 = torch.empty((B, 1, H * 8, W * 8), dtype=torch.float32)
            uf = torch.empty((B, T, max(1, H // 2), max(1, W // 2), 2), dtype=torch.bfloat16)
            ml = torch.empty((B, T, 1, max(1, H // 2), max(1, W // 2)), dtype=torch.bfloat16)
            cues = s8_warp_cues_triton(
                prompt_mask=m0, u_flow_s16=uf, mid_mask_logits=ml, occ_stats=None,
                B=B, T=T, H8=H, W8=W, out_dtype=torch.bfloat16,
            )
            assert cues.shape == (B * T, H, W, 8) and cues.dtype == torch.bfloat16

            e = torch.empty((B * T, H, W, 32), dtype=torch.bfloat16, requires_grad=True)
            wf = torch.empty((B * T, H, W), dtype=torch.float32, requires_grad=True)
            wr = torch.empty((B * T, H, W), dtype=torch.float32, requires_grad=True)
            pr = torch.empty((B * T, H, W), dtype=torch.float32, requires_grad=True)
            cr = torch.empty((B * T, H, W), dtype=torch.float32, requires_grad=True)
            ro = ring_proto_margin_triton(e, wf, wr, pr, cr)
            assert ro.shape == (B * T, H, W, 8) and ro.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# Test 2: Exact 0.0 Step-0 Identity, Gradient Flow, and FP64 Gradcheck (CPU)
# ---------------------------------------------------------------------------


def test_s8_win_v2_and_ring_proto_identity_and_grads_cpu() -> None:
    torch.manual_seed(7)
    B, T, H8, W8 = 2, 4, 16, 16
    H4, W4 = 32, 32
    H, W = 128, 128
    Hp, Wp = 8, 8

    # 1. FP64 gradcheck directly on `ring_proto_margin_triton` across ALL 5 inputs!
    e64 = torch.randn((2, 4, 4, 16), dtype=torch.float64, requires_grad=True)
    wf64 = torch.rand((2, 4, 4), dtype=torch.float64).clamp(0.05, 0.95).requires_grad_(True)
    wr64 = torch.rand((2, 4, 4), dtype=torch.float64).clamp(0.05, 0.95).requires_grad_(True)
    pr64 = torch.rand((2, 4, 4), dtype=torch.float64).clamp(0.05, 0.95).requires_grad_(True)
    cr64 = (torch.randn((2, 4, 4), dtype=torch.float64) * 2.0).requires_grad_(True)
    assert torch.autograd.gradcheck(
        ring_proto_margin_triton, (e64, wf64, wr64, pr64, cr64), eps=1e-6, atol=1e-5
    ), "FP64 gradcheck failed on `ring_proto_margin_triton`!"

    # 2. `S8WindowFusionV2Fast` step-0 exact identity + full non-zero grad flow
    mod = S8WindowFusionV2Fast(dec_dim=32, c4=16, c_w=16, n_heads=2, causal=False)
    f8 = torch.randn((B * T, 32, H8, W8), requires_grad=True)
    f_s4 = torch.randn((B * T, 16, H4, W4), requires_grad=True)
    pm = torch.zeros((B, 1, H, W))
    pm[:, :, 32:80, 32:80] = 1.0
    u_flow = torch.randn((B, T, Hp, Wp, 2)) * 0.1
    mid_logits = torch.randn((B, T, 1, Hp, Wp))
    occ_stats = torch.rand((B, T, 16)) * 0.3

    out0 = mod(f8, f_s4, pm, u_flow, B, T, mid_mask_logits=mid_logits, occ_stats=occ_stats)
    assert out0.shape == f8.shape
    assert float((out0 - f8).abs().max().item()) == 0.0, "S8WindowFusionV2Fast must be exact 0.0 identity at step 0!"

    with torch.no_grad():
        mod.gamma_s8.fill_(0.25)
    out = mod(f8, f_s4, pm, u_flow, B, T, mid_mask_logits=mid_logits, occ_stats=occ_stats)
    assert float((out - f8).abs().max().item()) > 1e-4
    (out * torch.randn_like(out)).sum().backward()
    assert f8.grad is not None and torch.isfinite(f8.grad).all()
    assert f_s4.grad is not None and torch.isfinite(f_s4.grad).all()
    for pname, p in mod.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on S8WindowFusionV2Fast.{pname}"
        assert float(p.grad.abs().sum().item()) > 0.0, f"Zero grad on S8WindowFusionV2Fast.{pname}"

    out_none = mod(f8.detach(), f_s4.detach(), pm, None, B, T)
    assert torch.isfinite(out_none).all() and out_none.shape == f8.shape

    # FP64 gradcheck on tiny `S8WindowFusionV2Fast`
    mod64 = S8WindowFusionV2Fast(dec_dim=4, c4=4, c_w=4, n_heads=2, causal=False).double()
    mod64.fuse_s8_gn._use_fused_gn_gelu = False
    with torch.no_grad():
        mod64.gamma_s8.fill_(0.3)
        nn.init.normal_(mod64.cue_proj.weight, std=0.1)
    x8_64 = torch.randn((2, 4, 8, 8), dtype=torch.float64, requires_grad=True)
    x4_64 = torch.randn((2, 4, 16, 16), dtype=torch.float64, requires_grad=True)
    pm8_64 = torch.zeros((1, 1, 64, 64), dtype=torch.float64)
    pm8_64[:, :, 16:48, 16:48] = 1.0
    uf_64 = torch.randn((1, 2, 4, 4, 2), dtype=torch.float64) * 0.1
    ml_64 = torch.randn((1, 2, 1, 4, 4), dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda a, b: mod64(a, b, pm8_64, uf_64, 1, 2, mid_mask_logits=ml_64),
        (x8_64, x4_64),
        eps=1e-6,
        atol=1e-4,
    )

    # 3. `RingProtoPS4xFast` step-0 exact identity + full non-zero grad flow + FP64 gradcheck
    ring = RingProtoPS4xFast(d4=32, c_in=16, c_proto=16, c_hidden=16)
    f4_in = torch.randn((B * T, 32, H4, W4), requires_grad=True)
    f_rgb = torch.randn((B * T, 16, H4, W4), requires_grad=True)
    f4_0, coarse0 = ring(f4_in, pm, B, T, f_s4_rgb=f_rgb)
    assert f4_0.shape == f4_in.shape and coarse0.shape == (B, T, 1, H4, W4)
    assert float((f4_0 - f4_in).abs().max().item()) == 0.0, "RingProtoPS4xFast must be exact 0.0 identity at step 0!"

    with torch.no_grad():
        ring.gamma_ring.fill_(0.25)
    f4_1, coarse1 = ring(f4_in, pm, B, T, f_s4_rgb=f_rgb)
    tgt = pm.unsqueeze(1).expand(B, T, 1, H, W).clone()
    tgt[1, :, :, 10:12, 10:12] = 1.0
    tgt[1, :, :, 32:80, 32:80] = 0.0
    l_coarse = compute_ring_proto_coarse_loss(coarse1, tgt, weight=0.10)
    assert torch.isfinite(l_coarse) and float(l_coarse.item()) > 0.0
    ((f4_1 * torch.randn_like(f4_1)).sum() + l_coarse).backward()
    for pname, p in ring.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on RingProtoPS4xFast.{pname}"
        assert float(p.grad.abs().sum().item()) > 0.0, f"Zero grad on RingProtoPS4xFast.{pname}"

    ring64 = RingProtoPS4xFast(d4=8, c_in=8, c_proto=16, c_hidden=8).double()
    ring64.ring_gn._use_fused_gn_gelu = False
    with torch.no_grad():
        ring64.gamma_ring.fill_(0.3)
    x64 = torch.randn((2, 8, 6, 6), dtype=torch.float64, requires_grad=True)
    pm64 = torch.zeros((1, 1, 24, 24), dtype=torch.float64)
    pm64[:, :, 4:16, 4:16] = 1.0
    assert torch.autograd.gradcheck(lambda x: ring64(x, pm64, 1, 2)[0], (x64,), eps=1e-6, atol=1e-4)


# ---------------------------------------------------------------------------
# Test 3: Exact Flow Warp Geometry & Strict Causality (`0.0` Future Leak!)
# ---------------------------------------------------------------------------


def test_s8_warp_geometry_and_strict_causality_cpu() -> None:
    torch.manual_seed(11)
    B, T = 1, 4
    Hp, Wp = 16, 16
    H8, W8 = 32, 32
    H, W = 256, 256

    pm = torch.zeros((B, 1, H, W), dtype=torch.float32)
    pm[:, :, 104:152, 72:120] = 1.0

    u_flow = torch.zeros((B, T, Hp, Wp, 2), dtype=torch.float32)
    step_dx_s16 = 2.0 * (2.0 / float(Wp - 1))
    for t in range(1, T):
        u_flow[:, t, :, :, 1] = -float(t) * step_dx_s16

    cues = compute_s8_warp_prior_cues(
        prompt_mask=pm, u_flow_s16=u_flow, mid_mask_logits=None, occ_stats=None,
        B=B, T=T, H8=H8, W8=W8, out_dtype=torch.float32,
    ).view(B, T, 8, H8, W8)

    assert float((cues[:, 0, 0] - cues[:, 0, 1]).abs().max().item()) == 0.0
    assert float((cues[:, 0, 0] - cues[:, 0, 2]).abs().max().item()) == 0.0
    assert float(cues[:, 1:, 0].abs().max().item()) == 0.0

    xs = torch.arange(W8, dtype=torch.float32).view(1, 1, W8)
    centers = []
    for t in range(T):
        w_t = cues[0, t, 1]
        centers.append(float((w_t * xs[0]).sum().item() / w_t.sum().clamp_min(1e-6).item()))
    for t in range(1, T):
        shift_x = centers[t] - centers[t - 1]
        assert abs(shift_x - 4.0) < 0.25, f"Expected +4.0 s8 px shift at t={t}, got {shift_x:.3f}"

    # Strict causality (`causal=True`): perturbing `t >= 2` must produce `0.0` exact delta on `t < 2`!
    mod_c = S8WindowFusionV2Fast(dec_dim=16, c4=8, c_w=16, n_heads=2, causal=True)
    with torch.no_grad():
        mod_c.gamma_s8.fill_(0.5)
        nn.init.normal_(mod_c.cue_proj.weight, std=0.1)

    f8_a = torch.randn((B, T, 16, 16, 16))
    f4_a = torch.randn((B, T, 8, 32, 32))
    uf_a = torch.randn((B, T, 8, 8, 2)) * 0.1
    ml_a = torch.randn((B, T, 1, 8, 8))
    os_a = torch.rand((B, T, 16)) * 0.3

    f8_b, f4_b, uf_b, ml_b, os_b = f8_a.clone(), f4_a.clone(), uf_a.clone(), ml_a.clone(), os_a.clone()
    f8_b[:, 2:] = torch.randn_like(f8_b[:, 2:]) * 5.0
    f4_b[:, 2:] = torch.randn_like(f4_b[:, 2:]) * 5.0
    uf_b[:, 2:] = torch.randn_like(uf_b[:, 2:]) * 0.5
    ml_b[:, 2:] = torch.randn_like(ml_b[:, 2:]) * 5.0
    os_b[:, 2:] = torch.rand_like(os_b[:, 2:])

    with torch.no_grad():
        y_a = mod_c(f8_a.reshape(B * T, 16, 16, 16), f4_a.reshape(B * T, 8, 32, 32), pm, uf_a, B, T, mid_mask_logits=ml_a, occ_stats=os_a).view(B, T, 16, 16, 16)
        y_b = mod_c(f8_b.reshape(B * T, 16, 16, 16), f4_b.reshape(B * T, 8, 32, 32), pm, uf_b, B, T, mid_mask_logits=ml_b, occ_stats=os_b).view(B, T, 16, 16, 16)
    assert float((y_a[:, :2] - y_b[:, :2]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# Test 4: Adversarial Odd-Aspect, T=1, Empty T=0, Empty/Full Mask Safety (CPU)
# ---------------------------------------------------------------------------


def test_g9a7_adversarial_edge_cases_cpu() -> None:
    torch.manual_seed(19)
    mod = S8WindowFusionV2Fast(dec_dim=16, c4=8, c_w=16, n_heads=2, causal=False)
    mod_c = S8WindowFusionV2Fast(dec_dim=16, c4=8, c_w=16, n_heads=2, causal=True)
    with torch.no_grad():
        mod.gamma_s8.fill_(0.3)
        mod_c.gamma_s8.fill_(0.3)

    for B, T, H8, W8 in ((1, 3, 13, 19), (1, 3, 19, 13), (2, 2, 4, 4), (1, 1, 13, 11), (1, 1, 16, 16)):
        H4, W4 = H8 * 2, W8 * 2
        Hp, Wp = max(1, H8 // 2), max(1, W8 // 2)
        f8 = torch.randn((B * T, 16, H8, W8), requires_grad=True)
        f4 = torch.randn((B * T, 8, H4, W4), requires_grad=True)
        pm = torch.zeros((B, 1, H8 * 8, W8 * 8))
        pm[:, :, : max(1, H8 * 4), : max(1, W8 * 4)] = 1.0
        uf = torch.randn((B, T, Hp, Wp, 2)) * 0.2
        ml = torch.randn((B, T, 1, Hp, Wp))
        for m in (mod, mod_c):
            m.zero_grad(set_to_none=True)
            f8.grad = None
            f4.grad = None
            y = m(f8, f4, pm, uf, B, T, mid_mask_logits=ml)
            assert y.shape == f8.shape and torch.isfinite(y).all()
            y.sum().backward()
            assert f8.grad is not None and torch.isfinite(f8.grad).all()
            assert f4.grad is not None and torch.isfinite(f4.grad).all()

    f8_empty = torch.empty((0, 16, 16, 16))
    y_empty = mod(f8_empty, torch.empty((0, 8, 32, 32)), torch.empty((1, 1, 128, 128)), None, 1, 0)
    assert y_empty.shape == f8_empty.shape

    ring = RingProtoPS4xFast(d4=16, c_in=16, c_proto=16, c_hidden=8)
    with torch.no_grad():
        ring.gamma_ring.fill_(0.3)
    for fill_val in (0.0, 1.0):
        ring.zero_grad(set_to_none=True)
        f4_e = torch.randn((2, 16, 16, 16), requires_grad=True)
        pm_f = torch.full((1, 1, 64, 64), fill_val)
        y4, c4 = ring(f4_e, pm_f, 1, 2)
        assert torch.isfinite(y4).all() and torch.isfinite(c4).all()
        (y4.sum() + c4.sum()).backward()
        assert f4_e.grad is not None and torch.isfinite(f4_e.grad).all()
        for pname, p in ring.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"NaN grad at fill={fill_val} on {pname}"


# ---------------------------------------------------------------------------
# Test 5: Full 400M Compliance on BOTH `2-Tap` AND `PS4x` (`meta` CPU, 0 GPU!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "preset",
    [
        "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8",
        "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
    ],
)
def test_full_400m_g9a7_compliance_meta_cpu(preset: str) -> None:
    from gb300_frontier_archs.deltatok_v5_active.ultimate_s9_showdown import _count_norm_types
    from gb300_frontier_archs.gen9_frontier.g9a_6_gdnfreeze_motion import patch_g9a6_complete_pillar
    from gb300_frontier_archs.transfer_ablations.recipes import audit_model_compliance
    from second_opt.vos.models import build_vos_model, partition_vos_model

    with torch.device("meta"):
        model = build_vos_model(preset, t_len=8, img_size=512, hyena_backend="pytorch", grad_checkpoint=False)
        base_norms = _count_norm_types(model)
        patch_g9a6_complete_pillar(model)
        rep = patch_g9a7_complete_pillar(model, enable_s8_win_v2=True, enable_ring_proto=True)

    assert rep["s8_win_v2"]["patched"] == 1
    assert rep["ring_proto_s4"]["patched"] == 1
    assert rep["routing_audit"]["phase1_normuon_leaks"] == 0
    assert audit_g9a7_phase1_normuon_zero_leaks(model)["phase1_normuon_leaks"] == 0

    pids = [id(p) for _, p in model.named_parameters()]
    assert len(pids) == len(set(pids)), "Duplicate parameter reference detected after g9a_7 patch!"

    norms = _count_norm_types(model)
    assert norms["rmsnorm2d_count"] == 0
    assert norms["groupnorm_count"] == base_norms["groupnorm_count"] + 2

    part = partition_vos_model(model)
    comp = audit_model_compliance(model, part)
    assert comp["n_tier1_matrices"] == 48
    assert abs(float(comp["zero1_8gpu_imbalance"]) - 1.0) < 1e-6

    s8m = model.decoder.s8_win_fusion
    for p in (s8m.gamma_s8, s8m.norm_a1, s8m.norm_a2, s8m.cue_proj.weight):
        assert getattr(p, "_no_weight_decay", False) is True
    assert getattr(model.decoder.ring_proto_s4.gamma_ring, "_no_weight_decay", False) is True

    assert unpatch_g9a7_decoder_forward(model) is True
    assert reinstall_g9a7_decoder_forward(model) is True


# ---------------------------------------------------------------------------
# Test 6: GB300 GPU — Triton Parity, 0 Spills/SMEM Audit, 0.0 Det, `fullgraph=True`, `640^2`!
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _gpu_available(), reason="CUDA required")
def test_g9a7_gpu_triton_parity_spills_det_and_fullgraph() -> None:
    import triton
    from gb300_frontier_archs.gen9_frontier.s8_window_fusion_v2_fast import get_g9a7_compiled_kernels

    dev = torch.device("cuda")
    torch.manual_seed(23)

    # 1. Exact CUDA Triton vs PyTorch parity on `s8_warp_cues_v1` & `ring_proto_margin_v1` (warming fast cache first!)
    B, T, H8, W8, Hp, Wp = 2, 4, 32, 32, 16, 16
    pm = torch.zeros((B, 1, 256, 256), device=dev, dtype=torch.float32)
    pm[:, :, 64:160, 64:160] = 1.0
    uf = torch.randn((B, T, Hp, Wp, 2), device=dev, dtype=torch.float32) * 0.15
    ml = torch.randn((B, T, 1, Hp, Wp), device=dev, dtype=torch.float32)
    os_t = torch.rand((B, T, 16), device=dev, dtype=torch.float32) * 0.4

    m0_s8 = torch.nn.functional.interpolate(pm, size=(H8, W8), mode="area").squeeze(1)
    fc = (1.0 - os_t[..., -1]).clamp(0.0, 1.0)
    c_tri = s8_warp_cues_triton(
        prompt_mask=pm, u_flow_s16=uf, mid_mask_logits=ml, occ_stats=os_t,
        B=B, T=T, H8=H8, W8=W8, out_dtype=torch.float32,
    )
    c_ref = _s8_warp_cues_pytorch(
        m0_s8, uf, torch.sigmoid(ml.squeeze(2)), fc, B, T, H8, W8, True, True, torch.float32
    )
    diff_warp = float((c_tri - c_ref).abs().max().item())
    assert diff_warp < 2e-5, f"Triton s8_warp_cues_v1 parity mismatch: {diff_warp}"

    # Verify second call hits `_TRITON_CK_CACHE` fast path with exact `0.0` diff!
    c_tri2 = s8_warp_cues_triton(
        prompt_mask=pm, u_flow_s16=uf, mid_mask_logits=ml, occ_stats=os_t,
        B=B, T=T, H8=H8, W8=W8, out_dtype=torch.float32,
    )
    assert float((c_tri2 - c_tri).abs().max().item()) == 0.0

    # Exact CUDA Triton vs PyTorch fwd + bwd parity on `ring_proto_margin_v1` (FP32)
    e_in = torch.randn((4, 32, 32, 32), device=dev, dtype=torch.float32, requires_grad=True)
    wf_in = torch.rand((4, 32, 32), device=dev, dtype=torch.float32, requires_grad=True)
    wr_in = torch.rand((4, 32, 32), device=dev, dtype=torch.float32, requires_grad=True)
    pr_in = torch.rand((4, 32, 32), device=dev, dtype=torch.float32, requires_grad=True)
    cr_in = (torch.randn((4, 32, 32), device=dev, dtype=torch.float32) * 2.0).requires_grad_(True)
    go = torch.randn((4, 32, 32, 8), device=dev, dtype=torch.float32)

    y_tri = ring_proto_margin_triton(e_in, wf_in, wr_in, pr_in, cr_in)
    y_tri.backward(go)
    g_tri = [t.grad.detach().clone() for t in (e_in, wf_in, wr_in, pr_in, cr_in)]

    y_ref, mu_ref, st_ref = _ring_proto_margin_fwd_pytorch(
        e_in.detach(), wf_in.detach(), wr_in.detach(), pr_in.detach(), cr_in.detach()
    )
    g_ref = _ring_proto_margin_bwd_pytorch(
        go, e_in.detach(), wf_in.detach(), wr_in.detach(), pr_in.detach(), cr_in.detach(), mu_ref, st_ref
    )
    assert float((y_tri.detach() - y_ref).abs().max().item()) < 2e-5
    for idx, (gt, gr) in enumerate(zip(g_tri, g_ref)):
        d = float((gt - gr).abs().max().item())
        assert d < 3e-5, f"Triton ring_proto_margin_bwd_v1 grad[{idx}] mismatch: {d}"

    # Regression test for Triton 3.9 `equal_to_1` specialization (`#623` P1):
    # Verify `T=1 -> T=1 -> T=8 -> T=1` on `s8_warp_cues_triton` AND `HW=1 -> HW=1 -> HW=5 -> HW=1`
    # on `ring_proto_margin_triton` WITHOUT clearing `_TRITON_CK_CACHE`!
    pm_r = torch.zeros((1, 1, 128, 128), device=dev, dtype=torch.float32)
    pm_r[:, :, 32:96, 32:96] = 1.0
    m0_r = torch.nn.functional.interpolate(pm_r, size=(16, 16), mode="area").squeeze(1)
    for t_seq in (1, 1, 8, 1):
        uf_r = torch.randn((1, t_seq, 8, 8, 2), device=dev, dtype=torch.float32) * 0.2
        ml_r = torch.randn((1, t_seq, 1, 8, 8), device=dev, dtype=torch.float32)
        os_r = torch.rand((1, t_seq, 16), device=dev, dtype=torch.float32) * 0.4
        fc_r = (1.0 - os_r[..., -1]).clamp(0.0, 1.0)
        got = s8_warp_cues_triton(
            prompt_mask=pm_r, u_flow_s16=uf_r, mid_mask_logits=ml_r, occ_stats=os_r,
            B=1, T=t_seq, H8=16, W8=16, out_dtype=torch.float32,
        )
        ref = _s8_warp_cues_pytorch(
            m0_r, uf_r, torch.sigmoid(ml_r.squeeze(2)), fc_r, 1, t_seq, 16, 16, True, True, torch.float32
        )
        err = float((got - ref).abs().max().item())
        assert err < 2e-5, f"equal_to_1 regression on s8_warp_cues_triton T={t_seq}: max_abs={err}"

    for hw_seq in ((1, 1), (1, 1), (1, 5), (1, 1)):
        hh, ww = hw_seq
        er = torch.randn((2, hh, ww, 32), device=dev, dtype=torch.float32, requires_grad=True)
        wfr = torch.rand((2, hh, ww), device=dev, dtype=torch.float32, requires_grad=True)
        wrr = torch.rand((2, hh, ww), device=dev, dtype=torch.float32, requires_grad=True)
        prr = torch.rand((2, hh, ww), device=dev, dtype=torch.float32, requires_grad=True)
        crr = torch.randn((2, hh, ww), device=dev, dtype=torch.float32, requires_grad=True)
        gor = torch.randn((2, hh, ww, 8), device=dev, dtype=torch.float32)
        yr = ring_proto_margin_triton(er, wfr, wrr, prr, crr)
        yr.backward(gor)
        y_rf, mu_rf, st_rf = _ring_proto_margin_fwd_pytorch(er.detach(), wfr.detach(), wrr.detach(), prr.detach(), crr.detach())
        g_rf = _ring_proto_margin_bwd_pytorch(gor, er.detach(), wfr.detach(), wrr.detach(), prr.detach(), crr.detach(), mu_rf, st_rf)
        assert float((yr.detach() - y_rf).abs().max().item()) < 2e-5, f"equal_to_1 fwd regression HW={hh*ww}"
        for gi, (gt_i, gr_i) in enumerate(zip((er.grad, wfr.grad, wrr.grad, prr.grad, crr.grad), g_rf)):
            assert float((gt_i - gr_i).abs().max().item()) < 3e-5, f"equal_to_1 bwd[{gi}] regression HW={hh*ww}"

    # Verify live post-warmup Triton `launch_enter_hook` bypass fires on ALL 7 kernels!
    hook_launches: list[str] = []

    def _enter_hook(meta: object) -> None:
        hook_launches.append(str(getattr(meta, "name", "k")))

    triton.knobs.runtime.launch_enter_hook.add(_enter_hook)
    try:
        _ = s8_warp_cues_triton(
            prompt_mask=pm, u_flow_s16=uf, mid_mask_logits=ml, occ_stats=os_t,
            B=B, T=T, H8=H8, W8=W8, out_dtype=torch.float32,
        )
        for t in (e_in, wf_in, wr_in, pr_in, cr_in):
            t.grad = None
        y_h = ring_proto_margin_triton(e_in, wf_in, wr_in, pr_in, cr_in)
        y_h.backward(go)
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_enter_hook)

    assert len(hook_launches) >= 7, f"Expected >=7 live launch_enter_hook hits, got {len(hook_launches)}"
    hw = get_g9a7_compiled_kernels()
    assert len(hw) >= 7, f"Expected >=7 compiled g9a_7 kernels, got {len(hw)}"
    max_spills = max(v["n_spills"] for v in hw.values())
    max_smem = max(v["shared_bytes"] for v in hw.values())
    print(f"\n[g9a_7 Triton audit] kernels={len(hw)}, hook_hits={len(hook_launches)}, max_spills={max_spills}, max_smem={max_smem} B")
    assert max_spills == 0, f"Register spills detected: {hw}"
    assert max_smem <= 16384, f"SMEM exceeded 16 KiB: {max_smem} B"

    # 2. `0.0` bitwise determinism + channels_last + `640^2` + `torch.compile(fullgraph=True)`!
    B, T = 2, 8
    for img_sz in (512, 640):
        H8, W8 = img_sz // 8, img_sz // 8
        H4, W4 = img_sz // 4, img_sz // 4
        Hp, Wp = img_sz // 16, img_sz // 16

        mod = S8WindowFusionV2Fast(dec_dim=256, c4=128, c_w=128, n_heads=2, causal=False).to(dev)
        ring = RingProtoPS4xFast(d4=128, c_in=128, c_proto=32, c_hidden=32).to(dev)
        with torch.no_grad():
            mod.gamma_s8.fill_(0.2)
            nn.init.normal_(mod.cue_proj.weight, std=0.05)
            ring.gamma_ring.fill_(0.2)
        for m in (mod, ring):
            for sub in m.modules():
                if isinstance(sub, nn.Conv2d):
                    sub.weight.data = sub.weight.data.to(memory_format=torch.channels_last)

        f8 = torch.randn((B * T, 256, H8, W8), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        f4 = torch.randn((B * T, 128, H4, W4), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        pm = torch.zeros((B, 1, img_sz, img_sz), device=dev, dtype=torch.float32)
        pm[:, :, img_sz // 4 : img_sz // 2, img_sz // 4 : img_sz // 2] = 1.0
        uf = torch.randn((B, T, Hp, Wp, 2), device=dev, dtype=torch.bfloat16) * 0.1
        ml = torch.randn((B, T, 1, Hp, Wp), device=dev, dtype=torch.bfloat16)
        os_t = torch.rand((B, T, 16), device=dev, dtype=torch.bfloat16) * 0.3
        g_out = torch.randn_like(f8)
        g_f4 = torch.randn_like(f4)

        def _run_once():
            mod.zero_grad(set_to_none=True)
            ring.zero_grad(set_to_none=True)
            x8 = f8.detach().clone().requires_grad_(True)
            x4 = f4.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y8 = mod(x8, x4, pm, uf, B, T, mid_mask_logits=ml, occ_stats=os_t)
                y4, c4 = ring(x4, pm, B, T, f_s4_rgb=x4)
                loss = (y8 * g_out).sum() + (y4 * g_f4).sum() + c4.sum() * 1e-3
            loss.backward()
            return (
                y8.detach().clone(),
                y4.detach().clone(),
                x8.grad.detach().clone(),
                x4.grad.detach().clone(),
                [p.grad.detach().clone() for p in mod.parameters()],
                [p.grad.detach().clone() for p in ring.parameters()],
            )

        r1 = _run_once()
        r2 = _run_once()
        assert r1[0].is_contiguous(memory_format=torch.channels_last)
        assert r1[1].is_contiguous(memory_format=torch.channels_last)
        assert float((r1[0] - r2[0]).abs().max().item()) == 0.0
        assert float((r1[1] - r2[1]).abs().max().item()) == 0.0
        assert float((r1[2] - r2[2]).abs().max().item()) == 0.0
        assert float((r1[3] - r2[3]).abs().max().item()) == 0.0
        for g1, g2 in zip(r1[4], r2[4]):
            assert float((g1 - g2).abs().max().item()) == 0.0
        for g1, g2 in zip(r1[5], r2[5]):
            assert float((g1 - g2).abs().max().item()) == 0.0

    torch._dynamo.reset()
    c_mod = torch.compile(mod, fullgraph=True)
    c_ring = torch.compile(ring, fullgraph=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y8_c = c_mod(f8, f4, pm, uf, B, T, mid_mask_logits=ml, occ_stats=os_t)
        y4_c, c4_c = c_ring(f4, pm, B, T, f_s4_rgb=f4)
    assert torch.isfinite(y8_c).all() and torch.isfinite(y4_c).all() and torch.isfinite(c4_c).all()
    torch._dynamo.reset()


# ---------------------------------------------------------------------------
# Test 7: GB300 GPU — Sub-`2.0 ms/step` Latency Gate @ `512^2 B=4 T=8` vs v1!
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _gpu_available(), reason="CUDA required")
def test_g9a7_gpu_sub2ms_speed_gate() -> None:
    from gb300_frontier_archs.gen9_frontier.arch_pillars import S8WindowFusion

    dev = torch.device("cuda")
    torch.manual_seed(31)
    B, T = 4, 8
    img_sz = 512
    H8, W8 = 64, 64
    H4, W4 = 128, 128
    Hp, Wp = 32, 32

    f8 = torch.randn((B * T, 256, H8, W8), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    f4 = torch.randn((B * T, 128, H4, W4), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    pm = torch.zeros((B, 1, img_sz, img_sz), device=dev, dtype=torch.float32)
    pm[:, :, 128:256, 128:256] = 1.0
    uf = torch.randn((B, T, Hp, Wp, 2), device=dev, dtype=torch.bfloat16) * 0.1
    ml = torch.randn((B, T, 1, Hp, Wp), device=dev, dtype=torch.bfloat16)
    os_t = torch.rand((B, T, 16), device=dev, dtype=torch.bfloat16) * 0.3

    v2 = S8WindowFusionV2Fast(dec_dim=256, c4=128, c_w=128, n_heads=2).to(dev)
    v1 = S8WindowFusion(dec_dim=256, c4=128, c8=128, c_w=128, n_heads=2).to(dev)
    ring = RingProtoPS4xFast(d4=128, c_in=128, c_proto=32, c_hidden=32).to(dev)
    with torch.no_grad():
        v2.gamma_s8.fill_(0.2)
        v1.gamma_s8.fill_(0.2)
        ring.gamma_ring.fill_(0.2)
    for m in (v2, v1, ring):
        for sub in m.modules():
            if isinstance(sub, nn.Conv2d):
                sub.weight.data = sub.weight.data.to(memory_format=torch.channels_last)

    torch._dynamo.reset()
    v2_c = torch.compile(v2, fullgraph=True)
    v1_c = torch.compile(v1, fullgraph=True)
    ring_c = torch.compile(ring, fullgraph=True)

    def _bench(mod_ref: nn.Module, fn, *, n_warm: int = 5, n_iters: int = 8) -> tuple[float, float]:
        for _ in range(n_warm):
            mod_ref.zero_grad(set_to_none=True)
            x8 = f8.detach().requires_grad_(True)
            x4 = f4.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = fn(x8, x4)
            y.sum().backward()
        torch.cuda.synchronize()
        # Exact CUDA device kernel time via torch.profiler (matching g9a_5 & g9a_6 methodology!)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(n_iters):
                mod_ref.zero_grad(set_to_none=True)
                x8 = f8.detach().requires_grad_(True)
                x4 = f4.detach().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y = fn(x8, x4)
                y.sum().backward()
            torch.cuda.synchronize()
        pure_gpu = float(sum(e.self_device_time_total for e in prof.key_averages())) / (1000.0 * float(n_iters))

        walls = []
        for _ in range(8):
            mod_ref.zero_grad(set_to_none=True)
            x8 = f8.detach().requires_grad_(True)
            x4 = f4.detach().requires_grad_(True)
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = fn(x8, x4)
            y.sum().backward()
            e1.record()
            e1.synchronize()
            walls.append(float(e0.elapsed_time(e1)))
        return pure_gpu, float(statistics.median(walls))

    v2_gpu, v2_wall = _bench(v2, lambda x8, x4: v2_c(x8, x4, pm, uf, B, T, mid_mask_logits=ml, occ_stats=os_t))
    v1_gpu, v1_wall = _bench(v1, lambda x8, x4: v1_c(x8, x4, pm, B, T))
    rg_gpu, rg_wall = _bench(ring, lambda x8, x4: ring_c(x4, pm, B, T, f_s4_rgb=x4)[0])
    print(
        f"\n[g9a_7 GB300 512^2 B=4 T=8 fwd+bwd] "
        f"S8WinV2Fast pure_gpu={v2_gpu:.3f} ms (wall {v2_wall:.3f}) vs v1 pure_gpu={v1_gpu:.3f} ms (wall {v1_wall:.3f}) | "
        f"RingProtoPS4x pure_gpu={rg_gpu:.3f} ms (wall {rg_wall:.3f})"
    )
    assert v2_gpu < 2.0, f"S8WindowFusionV2Fast exceeded sub-2.0 ms pure_gpu budget: {v2_gpu:.3f} ms!"
    assert v2_gpu < v1_gpu * 0.65, f"S8WindowFusionV2Fast did not beat v1 by >1.5x: {v2_gpu:.3f} vs {v1_gpu:.3f} ms"
    assert rg_gpu < 1.25, f"RingProtoPS4xFast exceeded 1.25 ms pure_gpu budget: {rg_gpu:.3f} ms!"
    torch._dynamo.reset()


# ---------------------------------------------------------------------------
# Test 8: GB300 GPU — Full 400M `S16 + Q8 Triton + g9a_6 + g9a_7` E2E Smoke!
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _gpu_available(), reason="CUDA required")
def test_full_400m_g9a7_e2e_composition_gpu() -> None:
    from gb300_frontier_archs.gen8a_frontier.gen8a_l12_runner import _check_ddp_grad_stride_parity
    from gb300_frontier_archs.gen9_frontier.g9a_6_gdnfreeze_motion import (
        attach_g9a6_runtime_hooks,
        patch_g9a6_complete_pillar,
        reinstall_g9a6_mid_corr_forward,
        unpatch_g9a6_runtime_hooks,
    )
    from gb300_speedup_lab.compile_stem.regional_compile import (
        apply_regional_compile,
        eval_eager_guard,
        patch_channels_last_1x1,
    )
    from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import patch_gen9_decoder_2tap_ic2_fast
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import dynamo_compile_count, snapshot_dynamic_caches
    from second_opt.vos.models import build_vos_model

    dev = torch.device("cuda")
    torch._dynamo.reset()
    torch.manual_seed(42)

    raw_model = build_vos_model(
        "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8",
        t_len=8,
        img_size=512,
        hyena_backend="triton",
        grad_checkpoint=False,
    ).to(dev)
    patch_g9a6_complete_pillar(raw_model)
    patch_g9a7_complete_pillar(raw_model, enable_s8_win_v2=True, enable_ring_proto=True)
    with torch.no_grad():
        raw_model.decoder.s8_win_fusion.gamma_s8.fill_(0.15)
        raw_model.decoder.ring_proto_s4.gamma_ring.fill_(0.15)

    patch_gen9_decoder_2tap_ic2_fast(raw_model)
    reinstall_g9a6_mid_corr_forward(raw_model)
    reinstall_g9a7_decoder_forward(raw_model)
    raw_model.enable_channels_last_conv()
    patch_channels_last_1x1(raw_model)

    apply_regional_compile(raw_model, mode="default", dynamic=False, patch_1x1_channels_last=True)
    attach_g9a6_runtime_hooks(raw_model)

    try:
        B, T, sz = 1, 4, 256
        frames = torch.randn((B, T, 3, sz, sz), device=dev, dtype=torch.bfloat16)
        pm = torch.zeros((B, 1, sz, sz), device=dev, dtype=torch.float32)
        pm[:, :, 64:128, 64:128] = 1.0

        raw_model.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = raw_model(frames, pm, return_aux=True)
        assert "mask_logits" in out and torch.isfinite(out["mask_logits"]).all()
        assert "q8_bias_s4" in out and torch.isfinite(out["q8_bias_s4"]).all()
        assert "ring_coarse_logits_s4" in out and torch.isfinite(out["ring_coarse_logits_s4"]).all()
        loss = (
            out["mask_logits"].sum() * 1e-4
            + out["q8_bias_s4"].sum() * 1e-4
            + out["ring_coarse_logits_s4"].sum() * 1e-4
        )
        loss.backward()

        ddp_mismatches = _check_ddp_grad_stride_parity(raw_model)
        assert not ddp_mismatches, f"DDP grad stride mismatches: {ddp_mismatches}"
        for pname, p in raw_model.named_parameters():
            if "s8_win_fusion" in pname or "ring_proto_s4" in pname:
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {pname}"

        c0 = dynamo_compile_count()
        snap0, _ = snapshot_dynamic_caches(raw_model)
        raw_model.eval()
        with eval_eager_guard(raw_model), torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for eh, ew in ((288, 352), (384, 512)):
                ef = torch.randn((1, 3, 3, eh, ew), device=dev, dtype=torch.bfloat16)
                ep = torch.zeros((1, 1, eh, ew), device=dev, dtype=torch.float32)
                ep[:, :, 32:96, 32:96] = 1.0
                eo = raw_model(ef, ep, return_aux=False)
                assert torch.isfinite(eo["mask_logits"]).all()
        assert int(dynamo_compile_count() - c0) == 0, "Eval triggered Dynamo recompile!"
        snap1, _ = snapshot_dynamic_caches(raw_model)
        assert int(snap1 - snap0) == 0, f"Eval mutated dynamic caches: delta={snap1 - snap0}"
    finally:
        unpatch_g9a6_runtime_hooks(raw_model)
        unpatch_g9a7_decoder_forward(raw_model)
        del raw_model
        torch._dynamo.reset()
        torch.cuda.empty_cache()
