"""Tests for Track 2 Gen 9A Loss v2 + `HexaPowerEMASWA` + `Q1-v2 Hybrid` Controlled `180s` A/B (`#512`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from gb300_frontier_archs.synthetic_t16.curriculum import HORIZON_PRESETS
from gb300_frontier_archs.transfer_ablations.gen9_lossv2_hexa_ab_runner import (
    DEFAULT_G8B_ARM4_ANCHOR_JSON,
    G9_LOSSV2_ARM1,
    G9_LOSSV2_ARM2,
    G9_LOSSV2_ARM3,
    G9_LOSSV2_ARM4,
    GEN8A_CURRICULUM_NAME,
    GEN9_LOSSV2_SPECS,
    HexaAveragerAdapter,
    _parse_args,
    build_comparison_vs_anchor,
    compute_gen9_staged_loss_weights,
    compute_gen9_stationary_ldist_v2_weight,
    compute_stationary_cooldown_remain,
    compute_stationary_r14_aug_params,
    main as runner_main,
    resolve_gen9_lossv2_arm_name,
    run_gen9_lossv2_dry_run_audit,
    run_gen9_lossv2_gpu_smoke,
)
from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import build_gen9_hexa_ema_swa

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


# =============================================================================
# 1. Zero-GPU CPU Unit & Meta-Model Readiness Tests
# =============================================================================


def test_gen9_lossv2_arm_spec_and_stationary_schedules_cpu() -> None:
    assert resolve_gen9_lossv2_arm_name("arm1") == G9_LOSSV2_ARM1
    assert resolve_gen9_lossv2_arm_name("lossv2_hexa") == G9_LOSSV2_ARM1
    assert resolve_gen9_lossv2_arm_name("arm2") == G9_LOSSV2_ARM2
    assert resolve_gen9_lossv2_arm_name("ldistv2_only") == G9_LOSSV2_ARM2
    assert resolve_gen9_lossv2_arm_name("arm3") == G9_LOSSV2_ARM3
    assert resolve_gen9_lossv2_arm_name("staged_proto_flicker") == G9_LOSSV2_ARM3
    assert resolve_gen9_lossv2_arm_name("arm4") == G9_LOSSV2_ARM4
    assert resolve_gen9_lossv2_arm_name("s16_g9s3_ldistv2") == G9_LOSSV2_ARM4
    with pytest.raises(ValueError, match="Unknown Gen 9A Loss v2 arm"):
        resolve_gen9_lossv2_arm_name("does_not_exist")

    # Verify Arm 4 (`S16 + G9-S3` on Arm 2) spec & CLI flag parsing
    s4 = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM4]
    assert s4.use_s16_decoder is True and s4.use_g9_s3_okls is True
    assert s4.proto_loss_weight == 0.0 and s4.flicker_mask_weight == 0.0 and s4.flicker_occ_weight == 0.0
    assert GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM2].use_s16_decoder is False
    assert GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM2].use_g9_s3_okls is False
    pa_def = _parse_args(["--arm", "arm4"])
    assert pa_def.use_s16_decoder is None and pa_def.use_g9_s3_okls is None
    pa_on = _parse_args(["--arm", "arm2", "--use-s16-decoder", "--use-g9-s3-okls"])
    assert pa_on.use_s16_decoder is True and pa_on.use_g9_s3_okls is True
    pa_off = _parse_args(["--arm", "arm4", "--no-use-s16-decoder", "--no-use-g9-s3-okls"])
    assert pa_off.use_s16_decoder is False and pa_off.use_g9_s3_okls is False

    spec = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM1]
    assert spec.expected_tier1 == 48
    assert spec.expected_gn == 16
    assert spec.nvfp4_qkv_skip_kinds == ("A",)
    assert spec.aug_cooldown_end_frac == 0.90

    # Verify Arm 2 (`L_dist v2` ONLY) and Arm 3 (ProgRes-staged `L_proto` @ 384+ & `L_flicker` @ 512+) schedules!
    s2 = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM2]
    for prog, sz, exp_ld in ((0.05, 256, 0.0), (0.25, 384, 0.15), (0.55, 512, 0.15), (0.95, 512, 0.06)):
        w2 = compute_gen9_staged_loss_weights(s2, prog, sz)
        assert w2["ldist_w"] == pytest.approx(exp_ld)
        assert w2["proto_w"] == 0.0 and w2["flicker_mask_w"] == 0.0 and w2["flicker_occ_w"] == 0.0

    s3 = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM3]
    w3_256 = compute_gen9_staged_loss_weights(s3, 0.05, 256)
    w3_384 = compute_gen9_staged_loss_weights(s3, 0.25, 384)
    w3_512 = compute_gen9_staged_loss_weights(s3, 0.55, 512)
    w3_cd = compute_gen9_staged_loss_weights(s3, 0.95, 512)
    assert w3_256 == {"ldist_w": 0.0, "proto_w": 0.0, "flicker_mask_w": 0.0, "flicker_occ_w": 0.0}
    assert w3_384 == {"ldist_w": 0.15, "proto_w": 0.03, "flicker_mask_w": 0.0, "flicker_occ_w": 0.0}
    assert w3_512 == {"ldist_w": 0.15, "proto_w": 0.03, "flicker_mask_w": 0.03, "flicker_occ_w": 0.03}
    assert w3_cd == {"ldist_w": 0.06, "proto_w": 0.03, "flicker_mask_w": 0.03, "flicker_occ_w": 0.03}

    # Stationary cooldown remain: 1.0 on [0, 0.65], linear 1->0 on [0.65, 0.90], exact 0.0 on [0.90, 1.00]!
    assert compute_stationary_cooldown_remain(0.00) == pytest.approx(1.0)
    assert compute_stationary_cooldown_remain(0.65) == pytest.approx(1.0)
    assert compute_stationary_cooldown_remain(0.775) == pytest.approx(0.5, abs=1e-6)
    assert compute_stationary_cooldown_remain(0.90) == pytest.approx(0.0)
    assert compute_stationary_cooldown_remain(0.95) == pytest.approx(0.0)
    assert compute_stationary_cooldown_remain(1.00) == pytest.approx(0.0)

    # L_dist v2 stationary schedule: 0.0 on [0, 0.15), 0.15 on [0.15, 0.65], cosine 0.15->0.06 on [0.65, 0.90], 0.06 on [0.90, 1.00]!
    assert compute_gen9_stationary_ldist_v2_weight(0.00) == 0.0
    assert compute_gen9_stationary_ldist_v2_weight(0.149) == 0.0
    assert compute_gen9_stationary_ldist_v2_weight(0.15) == pytest.approx(0.15)
    assert compute_gen9_stationary_ldist_v2_weight(0.65) == pytest.approx(0.15)
    assert compute_gen9_stationary_ldist_v2_weight(0.775) == pytest.approx(0.105, abs=1e-5)
    assert compute_gen9_stationary_ldist_v2_weight(0.90) == pytest.approx(0.06)
    assert compute_gen9_stationary_ldist_v2_weight(0.95) == pytest.approx(0.06)
    assert compute_gen9_stationary_ldist_v2_weight(1.00) == pytest.approx(0.06)

    # Stationary R14 aug params: tsp==0.0 everywhere, stationary tail over [0.90, 1.00]!
    cur = HORIZON_PRESETS[GEN8A_CURRICULUM_NAME]
    p_early = compute_stationary_r14_aug_params(cur, 0.05)
    p_mid = compute_stationary_r14_aug_params(cur, 0.50)
    p_cd90 = compute_stationary_r14_aug_params(cur, 0.90)
    p_cd98 = compute_stationary_r14_aug_params(cur, 0.98)
    for d in (p_early, p_mid, p_cd90, p_cd98):
        assert d["temporal_stride_prob"] == 0.0
    assert p_early["tiny_zoom_prob"] == 0.0  # 256^2 guard preserved
    assert p_mid["scale_jitter_prob"] == pytest.approx(0.25)
    assert p_cd90["scale_jitter_prob"] == 0.0 and p_cd98["scale_jitter_prob"] == 0.0
    assert p_cd90["copy_paste_prob"] == 0.0 and p_cd98["copy_paste_prob"] == 0.0
    assert p_cd90["occ_aug_prob"] == pytest.approx(p_cd98["occ_aug_prob"])
    assert p_cd90["empty_max_logit_weight"] == pytest.approx(p_cd98["empty_max_logit_weight"])


def test_hexa_averager_adapter_cpu() -> None:
    """Verify HexaAveragerAdapter omits duplicate 'live', blends 0.5*ema_0.030+0.5*swa_95, & restores 0.0 live."""
    torch.manual_seed(7)

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(16, 16))
            self.cache_invalidations = 0

        def invalidate_eval_filter_cache(self) -> None:
            self.cache_invalidations += 1

    m = _ToyModel()
    hexa = build_gen9_hexa_ema_swa(m, preset="gen9_cd10", shard_ema=False, lazy_swa=True)
    adapter = HexaAveragerAdapter(hexa, blend_pair=("ema_0.030", "swa_95", 0.5))

    # Simulate 20 steps with progress moving into SWA 85/90/95 tail
    for step in range(1, 21):
        with torch.no_grad():
            m.w.add_(0.05)
        adapter.update(step, progress=float(step) / 20.0)

    tags = adapter.active_tags()
    assert "live" not in tags, "active_tags() must omit 'live' so evaluate_full_dual_val never double-evals live!"
    for req in ("ema_0.015", "ema_0.030", "ema_0.060", "swa_85", "swa_90", "swa_95", "blend_ema_0.030_swa_95"):
        assert req in tags, f"Missing tag {req} in {tags}"

    live_before = m.w.detach().clone()
    with adapter.swap_in_tag("ema_0.030") as ok_e:
        assert ok_e is True
        w_ema = m.w.detach().clone()
    with adapter.swap_in_tag("swa_95") as ok_s:
        assert ok_s is True
        w_swa = m.w.detach().clone()
    inv_before = m.cache_invalidations
    with adapter.swap_in_tag("blend_ema_0.030_swa_95") as ok_b:
        assert ok_b is True
        w_blend = m.w.detach().clone()
    assert m.cache_invalidations >= inv_before + 2
    assert torch.allclose(w_blend, 0.5 * w_ema + 0.5 * w_swa, atol=1e-6)
    assert torch.equal(m.w.detach(), live_before), "Live weights must restore with exact 0.0 diff!"

    with adapter.swap_in_tag("nonexistent_tag") as ok_missing:
        assert ok_missing is False
    assert torch.equal(m.w.detach(), live_before)


def test_dry_run_audit_meta_and_hygiene_cpu() -> None:
    rep = run_gen9_lossv2_dry_run_audit("all")
    assert rep["zero_leakage_verified"] is True
    assert rep["hygiene_clean"] is True
    assert rep["sibling_coverage"]["coverage_pct"] > 50.0
    for arm_id in (G9_LOSSV2_ARM1, G9_LOSSV2_ARM2, G9_LOSSV2_ARM3, G9_LOSSV2_ARM4):
        a = rep["arms"][arm_id]
        assert a["n_tier1_matrices"] == 48
        assert abs(float(a["zero1_8gpu_imbalance"]) - 1.0) < 1e-6
        assert a["norm_counts"]["groupnorm_count"] == 16
        assert a["norm_counts"]["rmsnorm2d_count"] == 0
        assert a["trunk_cudagraph_wrappers"] == 0
        assert a["native_nvfp4_mlp"]["enabled"] == 7
        assert a["gen9_q1_v2"]["blocks_patched"] == 8
        assert a["gen9_q1_v2"]["fa3d_wo_patched"] == 4
        assert a["s15b_fp8_sdpa"]["patched"] == 4
        assert a["param_ids_preserved"] is True and a["unpatch_clean"] is True
        if arm_id == G9_LOSSV2_ARM4:
            assert a["use_s16_decoder"] is True and a["use_g9_s3_okls"] is True
            assert a["gen9_decoder_2tap_ic2_fast"]["patched_fpn_decoder"] == 1
            assert a["gen9_decoder_2tap_ic2_fast"]["patched_convnext_s2"] == 1
        else:
            assert a["use_s16_decoder"] is False and a["use_g9_s3_okls"] is False

    # File size & static hygiene check on BOTH runner & test
    runner_p = Path(__file__).resolve().parent / "gen9_lossv2_hexa_ab_runner.py"
    test_p = Path(__file__).resolve()
    for p in (runner_p, test_p):
        assert p.stat().st_size < 5 * 1024 * 1024

    # Comparison helper against real committed g8b_arm4 anchor JSON (if present)
    if DEFAULT_G8B_ARM4_ANCHOR_JSON.exists():
        dummy_res = {
            "arm": G9_LOSSV2_ARM1,
            "total_steps": 1350,
            "peak_vram_gib": 72.0,
            "stage_median_step_ms": {"512_T8": 138.0, "512_T16": 195.0},
            "dual_val": {"headline": {"best_pri_hmm_JF": 0.410}},
            "eval_v3": {
                "primary": {
                    "legacy_heads": {"composed_s2l_rz_hmm_bayes": {"jf": 0.405}},
                    "eval_v2_heads": {
                        "tta_hflip_full_composed_s2l_rz_hmm_bayes": {
                            "jf": 0.415,
                            "per_dataset_jf": {"davis2017": 0.52, "sav": 0.36, "lvos_v2": 0.37},
                        }
                    },
                    "eval_v3_heads": {},
                },
                "custom": {
                    "legacy_heads": {"composed_s2l_rz_hmm_bayes": {"jf": 0.67}},
                    "eval_v2_heads": {
                        "tta_hflip_full_composed_s2l_rz_hmm_bayes": {
                            "jf": 0.68,
                            "m24_no_aot_fred_jf": 0.678,
                            "m23_multiclip_jf": 0.688,
                            "micro_jf": 0.66,
                            "per_dataset_jf": {"dancetrack": 0.44},
                        }
                    },
                    "eval_v3_heads": {},
                },
            },
            "t16_eval": {"live": {"hmm_bayes_best_JF": 0.42}},
            "t16_tta_eval": {"live": {"hmm_bayes_best_JF": 0.44, "hmm_bayes_best_reappear_J": 0.23}},
        }
        cmp = build_comparison_vs_anchor(dummy_res, DEFAULT_G8B_ARM4_ANCHOR_JSON)
        assert cmp is not None
        assert cmp["pri_composed_tta_full_pp"]["delta"] > 0.0
        assert cmp["dancetrack_tta_full_pp"]["delta"] > 0.0


def test_cli_guard_rejects_multi_arm_gpu_cpu() -> None:
    with pytest.raises(ValueError, match="strictly 1 arm"):
        runner_main(["--arm", "all"])
    with pytest.raises(ValueError, match="strictly 1 arm"):
        runner_main(["--smoke", "--arm", "all"])


# =============================================================================
# 2. GB300 CUDA End-to-End Smoke Verification
# =============================================================================


@requires_cuda
@pytest.mark.parametrize("arm_id", [G9_LOSSV2_ARM4])
def test_gen9_lossv2_hexa_gpu_smoke_cuda(arm_id: str) -> None:
    """Verify Arm 4 (`S16 + G9-S3` stacked on Arm 2 `L_dist v2` only) on GB300 (`0` recompiles, `0` stride drift)."""
    import json

    res = run_gen9_lossv2_gpu_smoke(arm_id, seed=42)
    print(f"\n=== GPU SMOKE TELEMETRY ({arm_id}) ===\n" + json.dumps(res, indent=2))
    assert res["all_finite"] is True
    assert res["use_s16_decoder"] is True
    assert res["use_g9_s3_okls"] is True
    assert res["gen9_decoder_2tap_ic2_fast"]["patched_fpn_decoder"] == 1
    assert res["gen9_decoder_2tap_ic2_fast"]["patched_convnext_s2"] == 1
    assert res["opt_wave5_gen9_okls"]["patched_count"] >= 1
    assert res["opt_wave5_gen9_okls"]["refresh_freq"] == 32
    assert res["opt_wave5_gen9_okls"]["max_chunks"] == 8
    assert res["q1_v2_hybrid_active_blocks"] == [(1, "G"), (4, "H"), (5, "G")]
    by_res = res["loss_terms_verified_by_res"]
    assert by_res["256_T8"]["loss_distractor_v2"] == 0.0
    assert by_res["384_T8"]["loss_distractor_v2"] > 0.0
    assert by_res["512_T8"]["loss_distractor_v2"] > 0.0
    if arm_id in (G9_LOSSV2_ARM2, G9_LOSSV2_ARM4):
        for rk in ("256_T8", "384_T8", "512_T8"):
            assert by_res[rk]["loss_proto"] == 0.0
            assert by_res[rk]["loss_flicker_mask"] == 0.0
            assert by_res[rk]["loss_flicker_occ"] == 0.0
    elif arm_id == G9_LOSSV2_ARM3:
        assert by_res["256_T8"]["loss_proto"] == 0.0
        assert by_res["256_T8"]["loss_flicker_mask"] == 0.0 and by_res["256_T8"]["loss_flicker_occ"] == 0.0
        assert by_res["384_T8"]["loss_proto"] > 0.0
        assert by_res["384_T8"]["loss_flicker_mask"] == 0.0 and by_res["384_T8"]["loss_flicker_occ"] == 0.0
        assert by_res["512_T8"]["loss_proto"] > 0.0
        assert by_res["512_T8"]["loss_flicker_mask"] > 0.0 and by_res["512_T8"]["loss_flicker_occ"] > 0.0
    assert res["interleave_recompiles"] == 0, f"Interleave recompiles: {res}"
    assert res["cooldown_recompiles"] == 0, f"BF16 cooldown recompiles: {res}"
    assert res["ddp_grad_stride_mismatches"] == [], f"DDP grad stride mismatches: {res['ddp_grad_stride_mismatches']}"
    assert res["hexa_max_restore_diff"] == 0.0
    assert res["hexa_triton_launches"] > 0
    assert res["eval_recompiles"] == 0
    assert res["eval_cache_delta"] == 0
