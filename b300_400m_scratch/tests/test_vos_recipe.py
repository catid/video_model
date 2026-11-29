"""CPU-only unit tests for Gen 6C / R7-4 recipe, PointRend loss fix, HMM-Bayes, and FP8 min_features wiring."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from second_opt.vos.fp8_linear import FP8Config, FP8Linear, convert_vos_trunk_to_fp8
from second_opt.vos.metrics import (
    VOSLoss,
    apply_bayesian_occ_gating,
    compute_pointrend_loss,
    hmm_bayesian_occ_gating,
    hmm_smooth_occ_posterior,
    viterbi_smooth_occ,
)
from second_opt.vos.train_vos import (
    DistContext,
    SyntheticVOSValLoader,
    _compute_pointrend_loss_dispatch,
    build_vos_arg_parser,
    evaluate_vos_validation,
)


def test_pointrend_loss_zero_grad_on_absent_frames_and_tiny_fg_balance() -> None:
    """Gen 6C PointRend loss fix: strict gt_vis==1 zero-grad (even when gt_vis=None) + balanced Focal-BCE + Soft-Dice."""
    # Enforce zero D2H syncs
    for fn_name, fn in [
        ("compute_pointrend_loss", compute_pointrend_loss),
        ("hmm_smooth_occ_posterior", hmm_smooth_occ_posterior),
        ("hmm_bayesian_occ_gating", hmm_bayesian_occ_gating),
    ]:
        src = inspect.getsource(fn)
        assert ".any()" not in src, f"D2H sync `.any()` found in {fn_name}"
        assert ".item()" not in src, f"D2H sync `.item()` found in {fn_name}"

    torch.manual_seed(123)
    b, t, h, w, n_pt = 2, 5, 32, 32, 64
    targets = torch.zeros((b, t, 1, h, w), dtype=torch.float32)
    # Clip 0: visible on t=0..2 (small 4x4=16px FG square), ABSENT on t=3..4!
    targets[0, 0:3, 0, 14:18, 14:18] = 1.0
    # Clip 1: visible on t=0 only, ABSENT on ALL propagation frames t=1..4!
    targets[1, 0, 0, 14:18, 14:18] = 1.0

    # Sample 4 FG points near center (0.0, 0.0) and 60 BG points at corners (-0.8, -0.8)
    coords = torch.full((b, t, n_pt, 2), -0.8, dtype=torch.float32)
    coords[:, :, :4, :] = 0.0
    p_valid = torch.ones((b, t, n_pt), dtype=torch.bool)
    p_valid[0, 1, 56:] = False  # mark last 8 points invalid on clip 0 frame 1

    # 1. Direct call WITHOUT passing gt_vis -> absent frames MUST STILL get exact 0.0 grad!
    p_log = torch.zeros((b, t, n_pt), dtype=torch.float32, requires_grad=True)
    loss = compute_pointrend_loss(p_log, coords, targets, point_valid=p_valid)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()
    assert torch.isfinite(p_log.grad).all()
    assert float(p_log.grad[:, 0].abs().max().item()) == 0.0       # t=0 untouched
    assert float(p_log.grad[0, 3:].abs().max().item()) == 0.0      # clip 0 absent frames untouched!
    assert float(p_log.grad[1].abs().max().item()) == 0.0          # clip 1 absent clip untouched!
    assert float(p_log.grad[0, 1, 56:].abs().max().item()) == 0.0  # point_valid=False untouched!
    assert float(p_log.grad[0, 1, :56].abs().sum().item()) > 0.0   # visible valid points supervised

    # 2. Verify tiny-object positive-balance prevents negative-bias collapse:
    # Under constant p_log = 0.0 (50/50 prior) with 4 FG vs 60 BG points (93.75% BG),
    # unweighted BCE would push mean grad sharply POSITIVE (pushing logits negative by 14x!).
    # With capped pos_weight=4.0 + 0.50*Soft-Dice, FG points get strong negative grad (pushing logits UP).
    fg_grad_mag = float(p_log.grad[0, 2, :4].abs().mean().item())
    bg_grad_mag = float(p_log.grad[0, 2, 4:].abs().mean().item())
    assert fg_grad_mag > 3.5 * bg_grad_mag, f"Expected FG grad >> BG grad on tiny object, got {fg_grad_mag} vs {bg_grad_mag}"
    assert float(p_log.grad[0, 2, :4].mean().item()) < 0.0  # FG logits pushed upward

    # 3. All-absent batch returns exact 0.0 loss & exact 0.0 grad (no NaN / division by zero)
    t_empty = torch.zeros_like(targets)
    t_empty[:, 0, 0, 14:18, 14:18] = 1.0
    p_log_emp = torch.randn((b, t, n_pt), dtype=torch.float32, requires_grad=True)
    loss_emp = compute_pointrend_loss(p_log_emp, coords, t_empty)
    assert float(loss_emp.item()) == 0.0
    loss_emp.backward()
    assert float(p_log_emp.grad.abs().max().item()) == 0.0

    # 4. Dispatch helper matches metrics.compute_pointrend_loss identically & zero-grads absent frames
    p_log_d = p_log.detach().clone().requires_grad_(True)
    loss_d = _compute_pointrend_loss_dispatch(p_log_d, coords, targets, point_valid=p_valid)
    assert torch.allclose(loss_d, loss.detach(), atol=1e-6)
    loss_d.backward()
    assert float(p_log_d.grad[1].abs().max().item()) == 0.0

    # 5. VOSLoss integration accepts optional point_valid cleanly
    crit = VOSLoss(loss_version="v2", pointrend_weight=0.25, ohem_min_pixels=16, lovasz_num_points=64)
    logits = torch.zeros((b, t, 1, h, w), dtype=torch.float32, requires_grad=True)
    p_log_v = torch.zeros((b, t, n_pt), dtype=torch.float32, requires_grad=True)
    tot, stats = crit(
        logits,
        targets,
        point_logits=p_log_v,
        point_coords=coords,
        point_valid=p_valid,
        return_metrics=True,
    )
    assert stats["loss_pointrend"] == pytest.approx(float(loss.item()), rel=1e-5)
    tot.backward()
    assert float(p_log_v.grad[1].abs().max().item()) == 0.0
    assert float(p_log_v.grad[0, 1, 56:].abs().max().item()) == 0.0


def test_hmm_bayes_passes_three_of_three_clinical_cases_and_long_horizon_stability() -> None:
    """Gen 6C / R7-4 Forward-Backward HMM-Bayes passes 3/3 clinical cases from docs/gen7_recipe_spec.md §3.1."""
    # Case 1: Custom Val 1-frame occlusion flicker (p_occ drops to 0.25 on t=4, p_mask=0.88 -> MUST KEEP!)
    occ_flicker = torch.tensor([[0.99, 0.95, 0.95, 0.95, 0.25, 0.95, 0.95, 0.95]], dtype=torch.float32)
    mask_flicker = torch.full((1, 8, 1, 2, 2), 0.88, dtype=torch.float32)
    # Memoryless Bayes fails Case 1 (0.25 * 0.88 = 0.22 < 0.50 -> False!)
    memless_1 = apply_bayesian_occ_gating(mask_flicker, occ_flicker, gamma=1.0, thresh=0.5)
    assert bool(memless_1[0, 4, 0, 0, 0].item()) is False
    # HMM-Bayes (stay=0.80, gamma=0.75) rescues the 1-frame flicker cleanly!
    p_hmm_1 = hmm_smooth_occ_posterior(occ_flicker, stay_prob=0.80, from_logits=False, pin_t0_visible=True)
    assert float(p_hmm_1[0, 4].item()) > 0.78  # ~0.833 per §3.1
    hb_1 = hmm_bayesian_occ_gating(mask_flicker, occ_flicker, gamma=0.75, stay_prob=0.80, thresh=0.5)
    assert bool(hb_1[0, 4, 0, 0, 0].item()) is True

    # Case 2: SA-V 3-frame occlusion (p_occ=[.45, .30, .42] on t=3..5, p_mask=0.62 -> MUST KILL ALL 3!)
    occ_3fr = torch.tensor([[0.99, 0.92, 0.90, 0.45, 0.30, 0.42, 0.90, 0.92]], dtype=torch.float32)
    mask_3fr = torch.full((1, 8, 1, 2, 2), 0.62, dtype=torch.float32)
    # Hard Viterbi (stay=0.92) fails Case 2 (misses all 3 absent frames!)
    vit_2 = viterbi_smooth_occ(occ_3fr, stay_prob=0.92, from_logits=False, pin_t0_visible=True)
    assert all(bool(vit_2[0, t_i].item()) for t_i in (3, 4, 5))
    # HMM-Bayes kills ALL 3 absent frames cleanly!
    hb_2 = hmm_bayesian_occ_gating(mask_3fr, occ_3fr, gamma=0.75, stay_prob=0.80, thresh=0.5)
    assert [bool(hb_2[0, t_i, 0, 0, 0].item()) for t_i in (3, 4, 5)] == [False, False, False]

    # Case 3: SA-V sharp 1-frame occlusion (p_occ=0.05 on t=4, p_mask=0.58 -> MUST KILL!)
    occ_1fr = torch.tensor([[0.99, 0.92, 0.90, 0.85, 0.05, 0.85, 0.90, 0.92]], dtype=torch.float32)
    mask_1fr = torch.full((1, 8, 1, 2, 2), 0.58, dtype=torch.float32)
    # Hard Viterbi (stay=0.92) fails Case 3 (requires p_occ < 0.0075 to switch V->A->V!)
    vit_3 = viterbi_smooth_occ(occ_1fr, stay_prob=0.92, from_logits=False, pin_t0_visible=True)
    assert bool(vit_3[0, 4].item()) is True
    # HMM-Bayes kills the sharp 1-frame occlusion cleanly!
    p_hmm_3 = hmm_smooth_occ_posterior(occ_1fr, stay_prob=0.80, from_logits=False, pin_t0_visible=True)
    assert float(p_hmm_3[0, 4].item()) < 0.50
    hb_3 = hmm_bayesian_occ_gating(mask_1fr, occ_1fr, gamma=0.75, stay_prob=0.80, thresh=0.5)
    assert bool(hb_3[0, 4, 0, 0, 0].item()) is False

    # Logits vs probs exact numerical parity + t=0 preservation
    occ_logits = torch.logit(occ_flicker.clamp(1e-5, 1.0 - 1e-5))
    mask_logits = torch.logit(mask_flicker.clamp(1e-5, 1.0 - 1e-5))
    p_hmm_log = hmm_smooth_occ_posterior(occ_logits, stay_prob=0.80, from_logits=True, pin_t0_visible=True)
    assert torch.allclose(p_hmm_log, p_hmm_1, atol=1e-5)
    hb_log = hmm_bayesian_occ_gating(mask_logits, occ_logits, gamma=0.75, stay_prob=0.80, thresh=0.5, from_logits=True)
    assert torch.equal(hb_log, hb_1)
    assert float(p_hmm_1[0, 0].item()) == pytest.approx(1.0)

    # Long-horizon T=1024 stability check (zero NaN/Inf under extreme logits)
    torch.manual_seed(7)
    long_occ = torch.randn((2, 1024, 1), dtype=torch.float32) * 8.0
    p_long = hmm_smooth_occ_posterior(long_occ, stay_prob=0.80, from_logits=True, pin_t0_visible=True)
    assert p_long.shape == (2, 1024, 1)
    assert torch.isfinite(p_long).all()
    assert float(p_long.min().item()) >= 0.0 and float(p_long.max().item()) <= 1.0
    assert torch.allclose(p_long[:, 0, 0], torch.ones(2))


def test_eval_hmm_bayes_single_pass_logging_and_fp8_min_features_cli() -> None:
    """Verify single-pass HMM-Bayes logging in evaluate_vos_validation & --fp8-min-features wiring."""
    # 1. Single-pass evaluate_vos_validation with eval_hmm_bayes=True
    class _DummyVOS(nn.Module):
        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            b, t, _, h, w = frames.shape
            mask_logits = prompt.unsqueeze(1).expand(b, t, 1, h, w).float() * 4.0 - 2.0
            occ_logits = torch.full((b, t, 1), 1.5, device=frames.device, dtype=torch.float32)
            return {"mask_logits": mask_logits, "occ_logits": occ_logits}

    ctx = DistContext(is_distributed=False, rank=0, local_rank=0, world_size=1, device=torch.device("cpu"))
    val_loader = SyntheticVOSValLoader(num_batches=2, batch_size=2, t_len=4, height=32, width=32, device=torch.device("cpu"))
    crit = VOSLoss(loss_version="v2", ohem_min_pixels=16, lovasz_num_points=64)
    res = evaluate_vos_validation(
        _DummyVOS(),
        val_loader,
        crit,
        ctx,
        amp_dtype=None,
        dataset_names=list(val_loader.dataset_names),
        occ_gate_threshold=0.5,
        occ_gate_sweep=(0.50, 0.65),
        occ_joint_gamma_sweep=(0.25, 0.50),
        eval_hmm_bayes=True,
        hmm_bayes_stay=0.80,
        hmm_bayes_gamma_sweep=(0.25, 0.35, 0.50, 0.75),
    )
    assert res["hmm_bayes_stay"] == pytest.approx(0.80)
    assert set(res["hmm_bayes_by_gamma"].keys()) == {"0.25", "0.35", "0.5", "0.75"}
    assert res["hmm_bayes_best_gamma"] in (0.25, 0.35, 0.50, 0.75)
    assert res["hmm_bayes_best_jf"] == pytest.approx(
        max(v["J_and_F"] for v in res["hmm_bayes_by_gamma"].values())
    )

    # 2. train_vos CLI parser defaults & overrides for HMM-Bayes + --fp8-min-features
    parser = build_vos_arg_parser()
    ns_def = parser.parse_args(["--run-name", "unit_def"])
    assert ns_def.eval_hmm_bayes is True
    assert ns_def.hmm_bayes_stay == pytest.approx(0.80)
    assert ns_def.hmm_bayes_gamma_sweep == "0.25,0.35,0.50,0.75"
    assert ns_def.fp8_min_features == 0

    ns_ov = parser.parse_args([
        "--run-name", "unit_ov",
        "--no-eval-hmm-bayes",
        "--hmm-bayes-stay", "0.85",
        "--hmm-bayes-gamma-sweep", "0.15,0.25,0.35,0.50",
        "--fp8-min-features", "1024",
    ])
    assert ns_ov.eval_hmm_bayes is False
    assert ns_ov.hmm_bayes_stay == pytest.approx(0.85)
    assert ns_ov.hmm_bayes_gamma_sweep == "0.15,0.25,0.35,0.50"
    assert ns_ov.fp8_min_features == 1024

    # 3. FP8 min_dim=1024 skips dim=512 hi_blocks while converting dim=2048 trunk matrices!
    class _DualScaleBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_bu = nn.Linear(512, 2048, bias=False)   # min(512, 2048)=512 -> skipped at 1024!
            self.wo = nn.Linear(2048, 2048, bias=False)    # min(2048, 2048)=2048 -> converted!

    blk = _DualScaleBlock()
    info_512 = convert_vos_trunk_to_fp8(blk, FP8Config(enabled=True, recipe="mxfp8", min_dim=512))
    assert info_512 == {"converted": 2, "skipped": 0}
    assert isinstance(blk.w_bu, FP8Linear) and isinstance(blk.wo, FP8Linear)

    blk2 = _DualScaleBlock()
    info_1024 = convert_vos_trunk_to_fp8(blk2, FP8Config(enabled=True, recipe="mxfp8", min_dim=1024))
    assert info_1024 == {"converted": 1, "skipped": 1}
    assert not isinstance(blk2.w_bu, FP8Linear) and isinstance(blk2.wo, FP8Linear)

    # 4. run_vos_study.py wiring: fp8_min_features affects calib cache key, HMM-Bayes does NOT!
    sys.path.insert(0, "/home/catid/second/scripts")
    import run_vos_study as rvs

    sp_base = rvs.VOSRunSpec(
        run_name="r_base",
        phase="custom",
        model_preset="corrdelta_v4_2048_l8_1to3",
        optimizer="hyb_norokls_normuon_v2",
        lr=0.03,
        fp8_linear=True,
        fp8_recipe="mxfp8",
    )
    sp_minf = rvs.VOSRunSpec(
        run_name="r_minf",
        phase="custom",
        model_preset="corrdelta_v4_2048_l8_1to3",
        optimizer="hyb_norokls_normuon_v2",
        lr=0.03,
        fp8_linear=True,
        fp8_recipe="mxfp8",
        fp8_min_features=1024,
    )
    sp_hmm = rvs.VOSRunSpec(
        run_name="r_hmm",
        phase="custom",
        model_preset="corrdelta_v4_2048_l8_1to3",
        optimizer="hyb_norokls_normuon_v2",
        lr=0.03,
        fp8_linear=True,
        fp8_recipe="mxfp8",
        eval_hmm_bayes=True,
        hmm_bayes_stay=0.80,
        hmm_bayes_gamma_sweep="0.15,0.25,0.35,0.50",
    )
    assert rvs._calib_cache_key(sp_base, 8) != rvs._calib_cache_key(sp_minf, 8)
    assert rvs._calib_cache_key(sp_base, 8) == rvs._calib_cache_key(sp_hmm, 8)

    cmd_minf = rvs.build_torchrun_command(
        sp_minf,
        output_dir=Path("/tmp/unit_out"),
        train_manifest="/tmp/tr.json",
        val_manifest="/tmp/va.json",
        nproc=8,
    )
    assert "--fp8-min-features" in cmd_minf and cmd_minf[cmd_minf.index("--fp8-min-features") + 1] == "1024"

    cmd_hmm = rvs.build_torchrun_command(
        sp_hmm,
        output_dir=Path("/tmp/unit_out"),
        train_manifest="/tmp/tr.json",
        val_manifest="/tmp/va.json",
        nproc=8,
    )
    assert "--eval-hmm-bayes" in cmd_hmm
    assert "--hmm-bayes-stay" in cmd_hmm and cmd_hmm[cmd_hmm.index("--hmm-bayes-stay") + 1] == "0.8"
    assert "--hmm-bayes-gamma-sweep" in cmd_hmm and cmd_hmm[cmd_hmm.index("--hmm-bayes-gamma-sweep") + 1] == "0.15,0.25,0.35,0.50"
