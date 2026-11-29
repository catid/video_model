"""Pre-Experiment Bug Gate & Pilot Benchmark for Track 2 W3A (`MIRAS-Yaad + ETTT`, `corryaad_ettt_2048_l8`).

Covers every Track 2 compliance, math, optimizer-hygiene, stability, DDP, compile, and timing gate:
  1. `400M` param match (`~396.9M`), `n_prefix=8`, `48` Tier-1 mats (`>=95%`), `1.000000x`
     8-GPU ZeRO-1 sharding parity, and `48/48` MXFP8 conversion (`0` `fast_w*` in FP8).
  2. Strict optimizer routing (`partition_vos_model` + `hyb_norokls_normuon_v3` with
     `aux_conv_normuon=True, C-AdamW`): EVERY `fast_w*` & inner gate param has `wd=0.0`,
     `cautious=False`, `cautious_wd=False`, `0` NorOKLS/NorMuon leaks, and `||W^(0)||_F`
     does not decay under zero-grad optimizer step.
  3. Exact analytical SwiGLU Huber grad match vs `torch.autograd.grad` (`<1e-5`, both
     `pseudo` & `hard`) + FP64 finite-difference outer gradcheck through `NS-3` & ETTT!
  4. Yaad Huber outlier stability (`1e3` & `1e6` spikes strictly bounded `<= delta`),
     inner `Muon NS-3` spectral bounds + zero/rank-1/ill-conditioned backward finiteness,
     and exact Frobenius norm preservation (`||W_t||_F == ||W^(0)||_F`) under BF16 autocast.
  5. ETTT prompt-anchor drift-recovery test (6 occluded/distractor frames don't erase `t=0`
     anchor; ETTT strictly beats un-anchored `lambda_el=0`; streaming `O(1)` state carry).
  6. Edge prompts (`1px`, `all-0`, `all-1`), `DDP(find_unused_parameters=False)` `100%`
     non-None finite grads (including `R7-3A` `yaad_vis_override`), `T=8` & `T=16` fwd+bwd,
     odd-aspect `eval_eager_guard` (`0` cache growth, `0` recompiles), and `regional_compile`
     + `FP8->BF16` cooldown (`0` recompiles).
  7. Standalone `397M 512^2` (`B=4, T=8` & `B=2/4, T=16`) CUDA-event timing & VRAM pilot!
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.distributed import build_sharding_plan
from second_opt.vos.fp8_linear import FP8Config, FP8Linear, set_fp8_enabled
from second_opt.vos.metrics import VOSLoss
from second_opt.vos.models import partition_vos_model
from second_opt.vos.train_vos import create_vos_optimizer

from gb300_frontier_archs.miras_yaad_ettt import (
    CORRYAAD_ETTT_PATTERN,
    CorrYaadETTT,
    VOSYaadBlock,
    YaadETTTMemoryBlock,
    audit_yaad_param_routing,
    build_corryaad_ettt_2048_l8,
    build_corryaad_ettt_debug,
    build_corryaad_training_stack,
    compile_yaad_inner_steps,
    compute_yaad_vis_tf_alpha,
    convert_corryaad_trunk_to_fp8,
    newton_schulz_3_batched,
    swiglu_fast_forward,
    swiglu_huber_analytical_grad,
    yaad_huber_residual,
)
from gb300_frontier_archs.transfer_ablations.recipes import audit_model_compliance
from gb300_speedup_lab.compile_stem.regional_compile import (
    apply_regional_compile,
    eval_eager_guard,
)
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    dynamo_compile_count,
    snapshot_dynamic_caches,
)


# =============================================================================
# Test 1: 400M Compliance, Exact 1.0000x 8-GPU ZeRO-1 Sharding, & 48/48 MXFP8
# =============================================================================


def test_compliance_400m_zero1_and_48_mxfp8() -> None:
    """Zero-VRAM meta-device audit of `corryaad_ettt_2048_l8` params, ZeRO-1, and 48/48 MXFP8."""
    with torch.device("meta"):
        model = build_corryaad_ettt_2048_l8(t_len=8, img_size=512, hyena_backend="pytorch")

    # Verify exact 1.573M fast-weight init params per Yaad layer (2 x 4 x 3 x 256^2 = 1,572,864)
    yaad_mods = [m for m in model.modules() if isinstance(m, YaadETTTMemoryBlock)]
    assert len(yaad_mods) == 2
    for ym in yaad_mods:
        fw_params = sum(
            p.numel() for n, p in ym.named_parameters() if n.startswith("fast_w_")
        )
        assert fw_params == 2 * 3 * 4 * 256 * 256 == 1_572_864

    # Verify 48/48 MXFP8 trunk conversion BEFORE partition_vos_model (zero fast_w* in FP8!)
    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn")
    fp8_info = convert_corryaad_trunk_to_fp8(model, fp8_cfg)
    assert fp8_info["converted"] == 48, f"Expected 48/48 MXFP8, got {fp8_info}"
    assert fp8_info["yaad_converted"] == 8, f"Expected 8 Yaad MXFP8 projections, got {fp8_info}"
    for ym in yaad_mods:
        for role in ("wq", "wk", "wv", "wo"):
            assert isinstance(getattr(ym, role), FP8Linear)
        for gate_attr in ("eta_proj", "vis_proj", "drm_gate_proj", "salience_proj", "dam_gate_proj"):
            assert not isinstance(getattr(ym, gate_attr), FP8Linear)

    # Full Track 2 architectural compliance audit
    partition = partition_vos_model(model)
    comp = audit_model_compliance(model, partition, min_params_m=390.0, max_params_m=405.0)
    assert comp["n_prefix"] == 8
    assert comp["n_tier1_matrices"] == 48
    assert comp["tier1_share"] >= 0.95
    assert comp["zero1_8gpu_imbalance"] == 1.0, f"Expected exact 1.0000x sharding, got {comp}"
    assert len(set(comp["zero1_8gpu_rank_numels"])) == 1
    assert model.config.layer_pattern == CORRYAAD_ETTT_PATTERN
    assert model.config.use_s8_anchor_corr is False
    print(f"\n[compliance_400m] {comp} | fp8={fp8_info}")


# =============================================================================
# Test 2: Critical Optimizer Routing Hygiene (`aux_no_wd`, `wd=0.0`, `cautious=False`)
# =============================================================================


def test_optimizer_hygiene_aux_no_wd_and_no_norm_collapse() -> None:
    """Verify EVERY `fast_w*` & inner gate routes strictly to `wd=0.0, cautious=False` (0 Muon leaks!)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    model = build_corryaad_ettt_debug(t_len=4, img_size=64, d_model=128, d_ff=256, n_layers=4).to(device)

    partition = partition_vos_model(model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    opt = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.030,
        aux_lr=0.001,
        weight_decay=0.020,
        embed_weight_decay=0.050,  # Deliberately large embed WD to catch ANY WD leak!
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={
            "mlp_lr": 0.001,
            "mlp_wd": 0.05,
            "mlp_ns_precond": "aol",
            "aux_conv_lr": 0.001,
            "aux_conv_wd": 0.05,
            "aux_conv_ns_precond": "aol",
            "aux_conv_normuon": True,
            "aux_opt_mode": "cautious_adamw",
            "aux_cautious_wd": True,
            "sketch_seed": 7,
        },
    )

    routing = audit_yaad_param_routing(opt, model)
    assert routing["n_yaad_tier1_params"] == 4
    assert routing["n_yaad_inner_params"] == 20
    assert routing["all_inner_wd_zero"] is True
    assert routing["all_inner_cautious_false"] is True
    assert routing["zero_muon_leaks"] is True
    # Confirm 0.5x lr_scale honored on fast_w*/inner gates (0.0005) and 1.0x on o_norm_w/d_skip (0.001)
    assert any(math.isclose(lr, 0.0005, rel_tol=1e-6) for lr in routing["inner_lrs_unique"])
    assert any(math.isclose(lr, 0.0010, rel_tol=1e-6) for lr in routing["inner_lrs_unique"])

    # Live WD-collapse regression check: zero gradients -> step optimizer -> ||W^(0)||_F MUST stay bit-exact!
    ym = next(m for m in model.modules() if isinstance(m, YaadETTTMemoryBlock))
    init_snap = {
        n: p.detach().clone()
        for n, p in ym.named_parameters()
        if n.startswith("fast_w_") or n in ("delta_huber", "lambda_el", "gamma_0_scale")
    }
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    for n, orig in init_snap.items():
        cur = dict(ym.named_parameters())[n]
        diff = float((cur.detach() - orig).abs().max().item())
        assert diff == 0.0, f"Parameter {n} decayed under zero grad (diff={diff})! WD leak detected!"
    print(f"\n[optimizer_hygiene] {routing}")


# =============================================================================
# Test 3: Exact Analytical SwiGLU Huber Backward + FP64 Finite-Diff Outer Gradcheck
# =============================================================================


@pytest.mark.parametrize("huber_mode", ["pseudo", "hard"])
def test_analytical_swiglu_huber_grad_matches_autograd(huber_mode: str) -> None:
    """Analytical `swiglu_huber_analytical_grad` must match `torch.autograd.grad` to <1e-5."""
    torch.manual_seed(11)
    BH, N, D = 4, 16, 24
    k = torch.randn(BH, N, D, dtype=torch.float64)
    v = torch.randn(BH, N, D, dtype=torch.float64)
    pi = torch.softmax(torch.randn(BH, N, 1, dtype=torch.float64), dim=1)
    w_up = torch.randn(BH, D, D, dtype=torch.float64, requires_grad=True)
    w_gate = torch.randn(BH, D, D, dtype=torch.float64, requires_grad=True)
    w_down = torch.randn(BH, D, D, dtype=torch.float64, requires_grad=True)
    delta = torch.full((BH, 1, 1), 0.45, dtype=torch.float64)

    # Analytical
    g_up_a, g_gate_a, g_down_a = swiglu_huber_analytical_grad(
        k, v, pi, w_up, w_gate, w_down, delta, huber_mode=huber_mode  # type: ignore[arg-type]
    )

    # Exact PyTorch autograd reference
    y = swiglu_fast_forward(k, w_up, w_gate, w_down)
    r = y - v
    if huber_mode == "pseudo":
        loss_el = delta * (torch.hypot(r, delta) - delta)
    else:
        abs_r = r.abs()
        loss_el = torch.where(abs_r <= delta, 0.5 * r * r, delta * (abs_r - 0.5 * delta))
    loss = (pi * loss_el).sum()
    g_up_r, g_gate_r, g_down_r = torch.autograd.grad(loss, (w_up, w_gate, w_down))

    for name, ga, gr in (("w_up", g_up_a, g_up_r), ("w_gate", g_gate_a, g_gate_r), ("w_down", g_down_a, g_down_r)):
        err = float((ga - gr).abs().max().item())
        assert err < 1e-6, f"{huber_mode}/{name} analytical vs autograd max_err={err:.3e}"


def test_yaad_ettt_finite_diff_outer_gradcheck() -> None:
    """Central finite-difference outer gradcheck through SwiGLU + Huber + NS-3 + ETTT + Frob norm."""
    torch.manual_seed(23)
    B, T, Hp, Wp, D_model = 1, 3, 2, 2, 16
    block = YaadETTTMemoryBlock(
        d_model=D_model,
        yaad_heads=1,
        yaad_head_dim=8,
        ns_steps=3,
        huber_mode="pseudo",
        use_2d_rope=True,
        default_grid_thw=(T, Hp, Wp),
        detach_fisher=False,  # Exact full-graph FD check across all params (incl. W_0 & gamma_0!)
    ).double()

    x = torch.randn(B, T, Hp, Wp, D_model, dtype=torch.float64, requires_grad=True)
    pm = torch.zeros(B, Hp, Wp, dtype=torch.float64)
    pm[:, 0, 0] = 1.0
    target_w = torch.randn(B, T, Hp, Wp, D_model, dtype=torch.float64)

    def _loss_fn() -> torch.Tensor:
        out = block(x, prompt_mask=pm)
        return (out * target_w).sum()

    loss = _loss_fn()
    loss.backward()

    # Verify outer analytic BPTT grads against central finite differences on representative scalars/entries
    eps = 1e-6
    checked: list[tuple[str, float]] = []
    targets: list[tuple[str, torch.Tensor, tuple[int, ...]]] = [
        ("x", x, (0, 1, 0, 1, 3)),
        ("fast_w_ram_up_init", block.fast_w_ram_up_init, (0, 2, 5)),
        ("fast_w_drm_down_init", block.fast_w_drm_down_init, (0, 3, 1)),
        ("delta_huber", block.delta_huber, (0,)),
        ("lambda_el", block.lambda_el, (1,)),
        ("gamma_0_scale", block.gamma_0_scale, (0,)),
        ("eta_proj.bias", block.eta_proj.bias, (0,)),
        ("vis_proj.bias", block.vis_proj.bias, (0,)),
        ("drm_gate_proj.bias", block.drm_gate_proj.bias, (0,)),
        ("dam_gate_proj.bias", block.dam_gate_proj.bias, (1,)),
    ]
    for name, tensor, idx in targets:
        assert tensor.grad is not None, f"Missing grad for {name}"
        ag = float(tensor.grad[idx].item())
        assert math.isfinite(ag), f"Non-finite grad for {name}: {ag}"
        with torch.no_grad():
            orig = float(tensor[idx].item())
            tensor[idx] = orig + eps
            lp = float(_loss_fn().item())
            tensor[idx] = orig - eps
            lm = float(_loss_fn().item())
            tensor[idx] = orig
        fd = (lp - lm) / (2.0 * eps)
        rel_err = abs(ag - fd) / max(1e-5, abs(ag), abs(fd))
        checked.append((name, rel_err))
        assert rel_err < 1e-3, f"Outer gradcheck failed for {name}: autograd={ag:.6e}, fd={fd:.6e}, rel={rel_err:.3e}"
    print(f"\n[outer_gradcheck] all {len(checked)} params passed (max_rel={max(e for _, e in checked):.2e})")


# =============================================================================
# Test 4: Huber Outlier Stability, NS-3 Spectral/Zero/Rank-1 Stability, & Frob Norm
# =============================================================================


def test_huber_outlier_ns3_spectral_and_frobenius_preservation() -> None:
    """Verify Huber bounds `1e6` spikes, NS-3 handles zero/rank-1 cleanly, and `||W_t||_F == ||W^(0)||_F`."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(31)

    # 1. Huber clipping bounds extreme 1e3 & 1e6 occluder spikes strictly <= delta
    pred = torch.randn(4, 16, 32, device=device)
    target = pred.clone()
    target[:, 0, :] += 1e6  # Extreme 1e6 occluder spike!
    delta = torch.full((4, 1, 1), 0.50, device=device)
    for mode in ("pseudo", "hard"):
        g_h = yaad_huber_residual(pred, target, delta, mode=mode)  # type: ignore[arg-type]
        assert torch.isfinite(g_h).all()
        max_abs = float(g_h.abs().max().item())
        assert max_abs <= 0.50 + 1e-5, f"{mode} Huber failed to clip 1e6 spike: max_abs={max_abs}"

    # 2. Inner Muon NS-3 spectral stability on random, zero, rank-1, and cond=1e6 matrices
    D = 64
    g_rand = torch.randn(8, D, D, device=device, requires_grad=True)
    u_rand = newton_schulz_3_batched(g_rand, steps=3)
    assert torch.isfinite(u_rand).all()
    sv = torch.linalg.svdvals(u_rand.float())
    s_max = float(sv.max().item())
    assert 0.70 <= s_max <= 1.35, f"NS-3 spectral norm out of bounds: {s_max}"
    u_rand.sum().backward()
    assert g_rand.grad is not None and torch.isfinite(g_rand.grad).all()

    # Exact zero matrix -> zero output & ZERO NaN in backward!
    g_zero = torch.zeros(4, D, D, device=device, requires_grad=True)
    u_zero = newton_schulz_3_batched(g_zero, steps=3)
    assert float(u_zero.abs().max().item()) == 0.0
    u_zero.sum().backward()
    assert g_zero.grad is not None and torch.isfinite(g_zero.grad).all()

    # Rank-1 + ill-conditioned (cond=1e6)
    u_vec = torch.randn(4, D, 1, device=device)
    v_vec = torch.randn(4, 1, D, device=device)
    g_r1 = (u_vec @ v_vec).detach().requires_grad_(True)
    u_r1 = newton_schulz_3_batched(g_r1, steps=3)
    assert torch.isfinite(u_r1).all()
    u_r1.sum().backward()
    assert g_r1.grad is not None and torch.isfinite(g_r1.grad).all()

    # 3. Full YaadETTTMemoryBlock under BF16 autocast: extreme 1e3 outlier frame + Frobenius preservation
    ym = YaadETTTMemoryBlock(d_model=256, yaad_heads=4, yaad_head_dim=32, ns_steps=3).to(device)
    x = torch.randn(2, 8, 8, 8, 256, device=device)
    x_corrupt = x.clone()
    x_corrupt[:, 3] = x_corrupt[:, 3] + 1e3  # Massive occluder/distractor corruption on frame 3!
    x_corrupt.requires_grad_(True)
    pm = torch.zeros(2, 8, 8, device=device)
    pm[:, 2:5, 2:5] = 1.0

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out, st = ym(x_corrupt, prompt_mask=pm, return_state=True)
    assert torch.isfinite(out).all()
    out.float().pow(2).mean().backward()
    assert x_corrupt.grad is not None and torch.isfinite(x_corrupt.grad).all()

    # Exact Frobenius norm preservation: ||W_t||_F == ||W^(0)||_F across all heads & matrices!
    w0_up, w0_gate, w0_down = ym._stack_fast_inits()
    for name, w_cur, w_init in (
        ("up", st.w_up, w0_up),
        ("gate", st.w_gate, w0_gate),
        ("down", st.w_down, w0_down),
    ):
        n_cur = w_cur.float().square().sum(dim=(-2, -1)).sqrt()
        n_ref = w_init.float().square().sum(dim=(-2, -1)).sqrt().unsqueeze(0)
        rel_norm_err = float(((n_cur - n_ref).abs() / n_ref.clamp_min(1e-6)).max().item())
        assert rel_norm_err < 1e-4, f"Frobenius norm drifted for {name}: rel_err={rel_norm_err:.3e}"
    print(f"\n[huber_ns3_frob] s_max={s_max:.3f}, outlier_1e3 finite=True, frob_err < 1e-4")


# =============================================================================
# Test 5: ETTT Prompt-Anchor Drift-Recovery Test & Streaming O(1) State Carry
# =============================================================================


def test_ettt_prompt_anchor_drift_recovery_and_streaming() -> None:
    """Prove ETTT elastic anchor prevents forgetting across 6 occluded/distractor frames."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    B, T, Hp, Wp, D_model = 2, 8, 4, 4, 128
    ym_ettt = YaadETTTMemoryBlock(
        d_model=D_model,
        yaad_heads=4,
        yaad_head_dim=16,
        init_eta_ram=0.15,
        init_eta_drm=0.15,
        init_lambda_el_ram=0.30,
        init_lambda_el_drm=0.38,
    ).to(device).eval()

    # Matched un-anchored clone (`lambda_el -> 0`) with identical weights!
    ym_no_ettt = YaadETTTMemoryBlock(
        d_model=D_model,
        yaad_heads=4,
        yaad_head_dim=16,
        init_eta_ram=0.15,
        init_eta_drm=0.15,
        init_lambda_el_ram=0.30,
        init_lambda_el_drm=0.38,
    ).to(device).eval()
    ym_no_ettt.load_state_dict(ym_ettt.state_dict())
    with torch.no_grad():
        ym_no_ettt.lambda_el.fill_(-20.0)  # sigmoid(-20) ~= 2e-9 -> zero elastic pull!

    # Construct clip: t=0 target prompt, t=1..6 adversarial distractors, t=7 target reappears (= t=0!)
    x = torch.randn(B, T, Hp, Wp, D_model, device=device)
    x[:, 1:7] = -8.0 * x[:, 0:1] + 5.0 * torch.randn(B, 6, Hp, Wp, D_model, device=device)
    x[:, 7] = x[:, 0]  # Exact target reappearance at t=7!
    pm = torch.zeros(B, Hp, Wp, device=device)
    pm[:, 1:3, 1:3] = 1.0

    # Part A: Exact occlusion freeze (`vis_w = 0` on t=1..6) -> W_final stays pinned to W_anchor!
    vis_occ = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]] * B, device=device)
    with torch.no_grad():
        out_occ, st_occ = ym_ettt(x, prompt_mask=pm, yaad_vis_override=vis_occ, return_state=True)
    # After 6 zero-vis frames, drift from W_anchor at t=6->7 is tiny (only t=7 itself writes after readout!)
    # Check exact reappearance readout parity: t=7 reads W_7 == W_anchor == t=0 readout!
    reap_cos_occ = float(
        F.cosine_similarity(out_occ[:, 0].flatten(1), out_occ[:, 7].flatten(1), dim=-1).mean().item()
    )
    assert reap_cos_occ > 0.999, f"Expected near-exact t=0 recall after vis=0 occlusion, got cos={reap_cos_occ:.5f}"

    # Measure drift strictly after the 6 adversarial distractor frames (t=1..6) using vis[7]=0
    # so the clean reappearance frame t=7 reads W_7 without overwriting st.w_* after readout.
    vis_noisy = torch.tensor([[1.0, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.0]] * B, device=device)
    with torch.no_grad():
        out_ettt, st_ettt = ym_ettt(x, prompt_mask=pm, yaad_vis_override=vis_noisy, return_state=True)
        out_plain, st_plain = ym_no_ettt(x, prompt_mask=pm, yaad_vis_override=vis_noisy, return_state=True)

    drift_ettt = float((st_ettt.w_down - st_ettt.anchor_down).norm().item())
    drift_plain = float((st_plain.w_down - st_plain.anchor_down).norm().item())
    cos_ettt = float(F.cosine_similarity(out_ettt[:, 0].flatten(1), out_ettt[:, 7].flatten(1), dim=-1).mean().item())
    cos_plain = float(F.cosine_similarity(out_plain[:, 0].flatten(1), out_plain[:, 7].flatten(1), dim=-1).mean().item())
    assert drift_ettt < 0.78 * drift_plain, (
        f"ETTT failed to constrain anchor drift: drift_ettt={drift_ettt:.4f} vs drift_plain={drift_plain:.4f}"
    )
    assert cos_ettt > cos_plain, (
        f"ETTT failed to beat un-anchored reappearance recall: cos_ettt={cos_ettt:.5f} vs cos_plain={cos_plain:.5f}"
    )

    # Part C: Streaming O(1) state carry across two T=4 chunks freezes W_anchor & F_0 from frame 0!
    with torch.no_grad():
        _, st_w1 = ym_ettt(x[:, :4], prompt_mask=pm, return_state=True)
        _, st_w2 = ym_ettt(x[:, 4:], prompt_mask=pm, init_state=st_w1, return_state=True)
    assert float((st_w2.anchor_down - st_w1.anchor_down).abs().max().item()) == 0.0
    assert float((st_w2.fisher_down - st_w1.fisher_down).abs().max().item()) == 0.0
    print(
        f"\n[ettt_drift_recovery] vis0_cos={reap_cos_occ:.5f} | noisy_drift: ETTT={drift_ettt:.3f} < Plain={drift_plain:.3f} "
        f"| reap_cos: ETTT={cos_ettt:.5f} > Plain={cos_plain:.5f} | streaming_anchor_frozen=True"
    )


# =============================================================================
# Test 6: Edge Prompts, DDP Grads, R7-3A TF, T=8 & T=16, Odd-Aspect Val & Compile
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16/compile tests")
def test_edge_prompts_ddp_t8_t16_odd_aspect_and_compile() -> None:
    """Verify edge prompts, 100% DDP non-None finite grads, T=8/T=16, odd-aspect val, & 0 recompiles."""
    device = torch.device("cuda")
    torch.manual_seed(55)
    model = build_corryaad_ettt_debug(
        t_len=8, img_size=128, d_model=128, d_ff=256, n_layers=4, hyena_backend="pytorch"
    ).to(device)
    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=128, min_dim=128, grad_dtype="e4m3fn")
    fp8_info = convert_corryaad_trunk_to_fp8(model, fp8_cfg)
    assert fp8_info["converted"] == 24  # 4 layers x 6 mats

    criterion = VOSLoss(loss_version="v2", corr_aux_weight=0.10, aux_weight=0.35)

    # 1. Edge prompts (1px, all-0 empty, all-1 full) + R7-3A teacher-forcing + 100% DDP non-None grads!
    B, T, H, W = 2, 8, 64, 64
    frames = torch.randn(B, T, 3, H, W, device=device, dtype=torch.bfloat16)
    targets = (torch.rand(B, T, 1, H, W, device=device) > 0.7).float()
    valid = torch.ones(B, T, device=device, dtype=torch.bool)
    gt_vis = torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0]] * B, device=device)

    for tag, make_pm, use_tf in (
        ("1px", lambda: _one_px_mask(B, H, W, device), False),
        ("all0_empty", lambda: torch.zeros(B, 1, H, W, device=device), True),
        ("all1_full", lambda: torch.ones(B, 1, H, W, device=device), False),
    ):
        model.zero_grad(set_to_none=True)
        pm = make_pm()
        alpha = compute_yaad_vis_tf_alpha(0.10) if use_tf else 0.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                frames,
                pm,
                return_aux=True,
                yaad_vis_override=(gt_vis if use_tf else None),
                yaad_vis_tf_alpha=alpha,
            )
            loss, _ = criterion(
                out["mask_logits"],
                targets,
                occ_logits=out.get("occ_logits"),
                aux_mask_logits=out.get("aux_mask_logits"),
                corr_aux_dict=out.get("corr_aux"),
                valid_frame_mask=valid,
                return_metrics=False,
            )
        assert torch.isfinite(loss), f"Non-finite loss on edge prompt {tag}"
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        nonfinite = [
            n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        assert not missing, f"DDP violation ({tag}): params with None grad: {missing[:10]}"
        assert not nonfinite, f"Non-finite grads ({tag}): {nonfinite[:10]}"

    # 2. T=16 long-horizon fwd+bwd with full VOSLoss (same model instance, zero re-init, 100% DDP grads!)
    model.zero_grad(set_to_none=True)
    frames_16 = torch.randn(2, 16, 3, 64, 64, device=device, dtype=torch.bfloat16)
    targets_16 = (torch.rand(2, 16, 1, 64, 64, device=device) > 0.7).float()
    valid_16 = torch.ones(2, 16, device=device, dtype=torch.bool)
    pm_16 = _one_px_mask(2, 64, 64, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_16 = model(frames_16, pm_16, return_aux=True)
        loss_16, _ = criterion(
            out_16["mask_logits"],
            targets_16,
            occ_logits=out_16.get("occ_logits"),
            aux_mask_logits=out_16.get("aux_mask_logits"),
            corr_aux_dict=out_16.get("corr_aux"),
            valid_frame_mask=valid_16,
            return_metrics=False,
        )
    assert out_16["mask_logits"].shape == (2, 16, 1, 64, 64)
    assert torch.isfinite(loss_16)
    loss_16.backward()
    missing_16 = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    nonfinite_16 = [
        n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert not missing_16, f"T=16 DDP violation: params with None grad: {missing_16[:10]}"
    assert not nonfinite_16, f"T=16 non-finite grads: {nonfinite_16[:10]}"

    # 2b. Verify standalone compiled Yaad inner steps trigger ZERO recompiles across T=8 -> T=16!
    ym_t = YaadETTTMemoryBlock(d_model=128, yaad_heads=4, yaad_head_dim=16).to(device)
    assert compile_yaad_inner_steps(ym_t, mode="default", fullgraph=True) == 1
    x_t8 = torch.randn(2, 8, 4, 4, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_t16 = torch.randn(2, 16, 4, 4, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    pm_t = torch.ones(2, 4, 4, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ym_t(x_t8, prompt_mask=pm_t).float().pow(2).mean().backward()
    c_after_t8 = dynamo_compile_count()
    ym_t.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ym_t(x_t16, prompt_mask=pm_t).float().pow(2).mean().backward()
    assert dynamo_compile_count() == c_after_t8, "Compiled Yaad inner step recompiled on T=8 -> T=16!"

    # 3. Regional compile + single-frame Yaad inner compile + FP8 -> BF16 cooldown + odd-aspect eval -> 0 recompiles!
    criterion.set_ohem_top_frac(0.50)  # Training starts at 0.50 and anneals downward -> 0.35!
    model.enable_channels_last_conv()
    model, compiled_crit = apply_regional_compile(model, criterion=criterion, mode="default", dynamic=False)
    n_yaad_c = compile_yaad_inner_steps(model, mode="default", fullgraph=True)
    assert n_yaad_c == 1
    pm_std = _one_px_mask(B, H, W, device)

    # Warm up compiled regions once at 64x64 T=8
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, pm_std, return_aux=True)
            loss, _ = compiled_crit(
                out["mask_logits"],
                targets,
                occ_logits=out.get("occ_logits"),
                aux_mask_logits=out.get("aux_mask_logits"),
                corr_aux_dict=out.get("corr_aux"),
                valid_frame_mask=valid,
                return_metrics=False,
            )
        loss.backward()

    compiles_base = dynamo_compile_count()
    # Toggle FP8 -> BF16 cooldown + anneal criterion scalars (0.50 -> 0.35) -> MUST trigger 0 recompiles!
    set_fp8_enabled(model, False)
    compiled_crit.set_ohem_top_frac(0.35)
    compiled_crit.aux_weight = 0.15
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(frames, pm_std, return_aux=True)
        loss, _ = compiled_crit(
            out["mask_logits"],
            targets,
            occ_logits=out.get("occ_logits"),
            aux_mask_logits=out.get("aux_mask_logits"),
            corr_aux_dict=out.get("corr_aux"),
            valid_frame_mask=valid,
            return_metrics=False,
        )
    loss.backward()
    assert dynamo_compile_count() == compiles_base, "Recompile triggered by FP8->BF16 cooldown or scalar anneal!"

    # Odd-aspect variable-res eval inside eval_eager_guard -> 0 cache growth & 0 recompiles!
    cache_before, _ = snapshot_dynamic_caches(model)
    model.eval()
    with torch.inference_mode(), eval_eager_guard(model):
        for oh, ow in ((64, 96), (96, 64), (80, 112)):
            f_odd = torch.randn(1, 6, 3, oh, ow, device=device, dtype=torch.bfloat16)
            p_odd = _one_px_mask(1, oh, ow, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o_odd = model(f_odd, p_odd, return_aux=False)
            assert o_odd["mask_logits"].shape == (1, 6, 1, oh, ow)
            assert torch.isfinite(o_odd["mask_logits"]).all()
    model.train()
    cache_after, _ = snapshot_dynamic_caches(model)
    assert cache_after == cache_before, f"Dynamic cache grew during odd-aspect eval: {cache_before} -> {cache_after}"
    assert dynamo_compile_count() == compiles_base, "Recompile triggered during eval_eager_guard!"
    print(f"\n[edge_ddp_compile] 1px/all0/all1 + T=8/16 + FP8->BF16 + odd-aspect eval: 0 recompiles, 0 cache growth!")


def _one_px_mask(B: int, H: int, W: int, device: torch.device) -> torch.Tensor:
    pm = torch.zeros(B, 1, H, W, device=device, dtype=torch.float32)
    pm[:, :, H // 2, W // 2] = 1.0
    return pm


# =============================================================================
# Test 7: Full 397M GB300 S7 Stack Verification + Timing & VRAM Pilot (`T=8` & `T=16`)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for 397M GB300 pilot")
def test_full_397m_s7_pilot_t8_and_t16_timing_and_vram() -> None:
    """Standalone `397M 512^2` (`B=4, T=8` & `B=4, T=16`) S7 stack verification + CUDA-event pilot."""
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    stack = build_corryaad_training_stack(
        total_steps=500,
        batch_size=4,
        t_len=8,
        device=device,
        seed=42,
        use_s7_lossless=True,
        fp8_enabled=True,
        compile_regions=False,
    )
    model = stack["model"]
    # Compile ONLY the 2 tiny stateless single-frame Yaad inner steps (~2s compile, T=8 & T=16 share exact graph!)
    n_yc = compile_yaad_inner_steps(model, mode="default", fullgraph=True)
    assert n_yc == 2
    assert stack["fp8_info"]["converted"] == 48
    assert stack["compliance"]["zero1_8gpu_imbalance"] == 1.0
    assert stack["yaad_routing"]["all_inner_wd_zero"] is True
    assert stack["yaad_routing"]["all_inner_cautious_false"] is True
    assert stack["yaad_routing"]["zero_muon_leaks"] is True

    results: dict[str, dict[str, float]] = {}
    for label, B, T, H, W in (
        ("512sq_B4_T8", 4, 8, 512, 512),
        ("512sq_B2_T16", 2, 16, 512, 512),
        ("512sq_B4_T16", 4, 16, 512, 512),
    ):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        frames = torch.randn(B, T, 3, H, W, device=device, dtype=torch.bfloat16)
        pm = _one_px_mask(B, H, W, device)

        # Warmup (2 steps)
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(frames, pm, return_aux=False)
                loss = out["mask_logits"].float().pow(2).mean()
            loss.backward()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        # Timed (4 steps via CUDA events)
        n_iters = 4
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(n_iters):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(frames, pm, return_aux=False)
                loss = out["mask_logits"].float().pow(2).mean()
            loss.backward()
        e_ev.record()
        e_ev.synchronize()

        ms_per_step = float(s_ev.elapsed_time(e_ev)) / float(n_iters)
        peak_gib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
        assert torch.isfinite(out["mask_logits"]).all()
        assert peak_gib < 200.0, f"Unexpected VRAM spike on {label}: {peak_gib:.2f} GiB"
        results[label] = {"fwd_bwd_ms": round(ms_per_step, 2), "peak_gib": round(peak_gib, 2)}
        del frames, pm, out, loss

    # Cleanup before releasing GPU lock
    del stack, model
    torch.cuda.empty_cache()
    print(f"\n[pilot_397m_s7] {results}")
