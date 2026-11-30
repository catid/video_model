"""Tests for Track 2 Gen 9A Loss v2 + `HexaPowerEMASWA` + `Q1-v2 Hybrid` Controlled `180s` A/B (`#512`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from gb300_frontier_archs.synthetic_t16.curriculum import HORIZON_PRESETS
from gb300_frontier_archs.transfer_ablations.gen9_lossv2_hexa_ab_runner import (
    DEFAULT_G8B_ARM4_ANCHOR_JSON,
    DEFAULT_G9_ARM4_NOBRIER_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM5_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM7_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM8_600S_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM9_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM10_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM11A_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM11B_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM11C_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM11D_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM12A_ANCHOR_JSON,
    DEFAULT_G9_ARM9_UNHOLD_ANCHOR_JSON,
    DEFAULT_G9_ARM9B_ISO1390_ANCHOR_JSON,
    DEFAULT_Q1_ARM4_600S_ANCHOR_JSON,
    G9_LOSSV2_ARM1,
    G9_LOSSV2_ARM2,
    G9_LOSSV2_ARM3,
    G9_LOSSV2_ARM4,
    G9_LOSSV2_ARM5,
    G9_LOSSV2_ARM6,
    G9_LOSSV2_ARM7,
    G9_LOSSV2_ARM8,
    G9_LOSSV2_ARM8_600S,
    G9_LOSSV2_ARM9,
    G9_LOSSV2_ARM10,
    G9_LOSSV2_ARM11A,
    G9_LOSSV2_ARM11B,
    G9_LOSSV2_ARM11C,
    G9_LOSSV2_ARM11D,
    G9_LOSSV2_ARM12A,
    G9_LOSSV2_ARM13,
    GEN8A_CURRICULUM_NAME,
    GEN9_COSWSD35_SCHEDULE_NAME,
    GEN9_LOSSV2_SPECS,
    GEN9_STAGE4_640_CURRICULUM_NAME,
    GEN9_STAGE5_T16_640_CURRICULUM_NAME,
    HexaAveragerAdapter,
    _is_fp8_sdpa_bwd_source_fixed,
    _next_stage_batch_upsample_safe,
    _parse_args,
    _upsample_vos_batch_gpu,
    _validate_speed_hw_audits,
    audit_fixed_fp8_sdpa_bwd_sources,
    build_b1_config_for_spec,
    build_comparison_vs_anchor,
    compute_gen9_staged_loss_weights,
    compute_gen9_stationary_ldist_v2_weight,
    compute_occ_brier_loss,
    compute_stationary_cooldown_remain,
    compute_stationary_r14_aug_params,
    main as runner_main,
    resolve_arm_budget_s,
    resolve_arm_curriculum,
    resolve_arm_opt_hparams,
    resolve_gen9_lossv2_arm_name,
    run_gen9_lossv2_dry_run_audit,
    run_gen9_lossv2_gpu_smoke,
    validate_arm_curriculum_with_schedule,
)
from gb300_frontier_archs.transfer_ablations.schedules import SCHEDULE_PRESETS, compute_lr_scale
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
    assert resolve_gen9_lossv2_arm_name("arm5") == G9_LOSSV2_ARM5
    assert resolve_gen9_lossv2_arm_name("640_stage4_s16_hyena640") == G9_LOSSV2_ARM5
    assert resolve_gen9_lossv2_arm_name("g9a_8") == G9_LOSSV2_ARM5
    assert resolve_gen9_lossv2_arm_name("arm6") == G9_LOSSV2_ARM6
    assert resolve_gen9_lossv2_arm_name("brier_coswsd35_s16") == G9_LOSSV2_ARM6
    assert resolve_gen9_lossv2_arm_name("clean_g9a_3") == G9_LOSSV2_ARM6
    assert resolve_gen9_lossv2_arm_name("arm7") == G9_LOSSV2_ARM7
    assert resolve_gen9_lossv2_arm_name("b1_longstride_s16") == G9_LOSSV2_ARM7
    assert resolve_gen9_lossv2_arm_name("g9a_1") == G9_LOSSV2_ARM7
    assert resolve_gen9_lossv2_arm_name("arm8") == G9_LOSSV2_ARM8
    assert resolve_gen9_lossv2_arm_name("chimera_b1_g9a6_q8") == G9_LOSSV2_ARM8
    assert resolve_gen9_lossv2_arm_name("chimera") == G9_LOSSV2_ARM8
    assert resolve_gen9_lossv2_arm_name("arm8_600s") == G9_LOSSV2_ARM8_600S
    assert resolve_gen9_lossv2_arm_name("chimera_600s") == G9_LOSSV2_ARM8_600S
    assert resolve_gen9_lossv2_arm_name("g9_lossv2_arm8_600s") == G9_LOSSV2_ARM8_600S
    assert resolve_gen9_lossv2_arm_name("arm9") == G9_LOSSV2_ARM9
    assert resolve_gen9_lossv2_arm_name("chimera_640_emptyfloor") == G9_LOSSV2_ARM9
    assert resolve_gen9_lossv2_arm_name("g9b_5") == G9_LOSSV2_ARM9
    assert resolve_gen9_lossv2_arm_name("arm10") == G9_LOSSV2_ARM10
    assert resolve_gen9_lossv2_arm_name("chimera_5stage_t16_640") == G9_LOSSV2_ARM10
    assert resolve_gen9_lossv2_arm_name("p0_law4_cure") == G9_LOSSV2_ARM10
    assert resolve_gen9_lossv2_arm_name("arm11") == G9_LOSSV2_ARM11A
    assert resolve_gen9_lossv2_arm_name("arm11a") == G9_LOSSV2_ARM11A
    assert resolve_gen9_lossv2_arm_name("chimera_gluon_empty25") == G9_LOSSV2_ARM11A
    assert resolve_gen9_lossv2_arm_name("arm11b") == G9_LOSSV2_ARM11B
    assert resolve_gen9_lossv2_arm_name("chimera_2tap_clean") == G9_LOSSV2_ARM11B
    assert resolve_gen9_lossv2_arm_name("2tap_chimera") == G9_LOSSV2_ARM11B
    assert resolve_gen9_lossv2_arm_name("arm11c") == G9_LOSSV2_ARM11C
    assert resolve_gen9_lossv2_arm_name("chimera_empty25_clean") == G9_LOSSV2_ARM11C
    assert resolve_gen9_lossv2_arm_name("empty25_clean") == G9_LOSSV2_ARM11C
    assert resolve_gen9_lossv2_arm_name("arm11d") == G9_LOSSV2_ARM11D
    assert resolve_gen9_lossv2_arm_name("chimera_2tap_600s") == G9_LOSSV2_ARM11D
    assert resolve_gen9_lossv2_arm_name("2tap_600s") == G9_LOSSV2_ARM11D
    assert resolve_gen9_lossv2_arm_name("arm12") == G9_LOSSV2_ARM12A
    assert resolve_gen9_lossv2_arm_name("arm12a") == G9_LOSSV2_ARM12A
    assert resolve_gen9_lossv2_arm_name("chimera_2tap_s18_optw6_cos35") == G9_LOSSV2_ARM12A
    assert resolve_gen9_lossv2_arm_name("2tap_s18_optw6_cos35") == G9_LOSSV2_ARM12A
    assert resolve_gen9_lossv2_arm_name("arm13") == G9_LOSSV2_ARM13
    assert resolve_gen9_lossv2_arm_name("g9_lossv2_arm13") == G9_LOSSV2_ARM13
    assert resolve_gen9_lossv2_arm_name("chimera_s18_gluon_v2_optw6_fp8sdpa_fix") == G9_LOSSV2_ARM13
    assert resolve_gen9_lossv2_arm_name("post_fix_rebaseline") == G9_LOSSV2_ARM13
    with pytest.raises(ValueError, match="Unknown Gen 9A Loss v2 arm"):
        resolve_gen9_lossv2_arm_name("does_not_exist")

    # Verify Arm 13 (`#791`: Post-`a077ac9` + fixed FP8 SDPA bwd champion re-baseline = exact `c56de53` + `Opt Wave-6`!)
    from dataclasses import asdict as _asdict

    s8_d = _asdict(GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM8])
    s13_d = _asdict(GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM13])
    diff_keys = {k for k in s8_d if s8_d[k] != s13_d[k]}
    assert diff_keys == {
        "name",
        "short",
        "description",
        "use_s17_pure_lossless",
        "use_s18_pure_lossless",
        "use_gluon_sm103",
        "use_opt_wave6",
        "eval_v3_b43",
        "eval_v35_t16",
        "require_fixed_fp8_sdpa_bwd",
    }, f"Unexpected confounder keys in Arm 13 vs Arm 8: {diff_keys}"
    s13 = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM13]
    assert s13.preset == "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8"
    assert s13.expected_gn == 16 and s13.expect_ps4x is True and s13.model_kwargs == ()
    assert s13.use_s17_pure_lossless is True and s13.use_s18_pure_lossless is True
    assert s13.use_gluon_sm103 is True and s13.use_opt_wave6 is True
    assert s13.eval_v3_b43 is True and s13.eval_v35_t16 is True and s13.require_fixed_fp8_sdpa_bwd is True
    assert s13.schedule_name == "cos_wsd_30_d2z" and s13.occ_brier_weight == 0.0
    assert s13.empty_logit_cooldown_floor is None and s13.base_empty_max_logit_weight == pytest.approx(0.30)
    assert resolve_arm_budget_s("arm13", None) == pytest.approx(180.0)
    args_13 = _parse_args(["--arm", "arm13", "--steps", "1390"])
    assert args_13.arm == "arm13" and args_13.steps == 1390
    assert DEFAULT_G9_LOSSV2_ARM12A_ANCHOR_JSON.is_file()
    assert DEFAULT_G9_ARM9B_ISO1390_ANCHOR_JSON.is_file()

    # Verify P0 FP8 SDPA backward ordering source-check & SMEM registry bounds on CPU!
    buggy_src = "add(_mk_pw(_PW_MUL, S0, S1, ts[21]))\nadd(_mk_pw(_PW_MUL, S1, S2, ts[22]))\nadd(_mk_pw(_PW_MUL, S2, S3, attn_sc))"
    fixed_src = "add(_mk_pw(_PW_MUL, S0, S1, attn_sc))\nadd(_mk_pw(_PW_MUL, S1, S2, ts[21]))\nadd(_mk_pw(_PW_MUL, S2, S3, ts[22]))"
    fixed_upstream_src = "add(_cudnn_mk_pw(_CUDNN_PW_MUL, S0, S1, attn_sc))\nadd(_cudnn_mk_pw(_CUDNN_PW_MUL, S1, S2, ts[21]))"
    assert _is_fp8_sdpa_bwd_source_fixed(buggy_src) is False
    assert _is_fp8_sdpa_bwd_source_fixed(fixed_src) is True
    assert _is_fp8_sdpa_bwd_source_fixed(fixed_upstream_src) is True
    src_aud = audit_fixed_fp8_sdpa_bwd_sources()
    assert set(src_aud.keys()) >= {"probe_bwd_fixed", "upstream_a077ac9_bwd_fixed", "both_fixed"}
    assert src_aud["both_fixed"] == (src_aud["probe_bwd_fixed"] and src_aud["upstream_a077ac9_bwd_fixed"])
    _validate_speed_hw_audits(
        G9_LOSSV2_ARM13,
        {
            "s17": {"max_spills": 0, "max_smem_kib": 36.0},
            "s18": {"max_spills": 0, "max_smem_kib": 97.77},
            "opt_wave6": {"max_spills": 0, "max_smem_kib": 48.05},
            "gluon_v2": {"max_spills": 0, "max_smem_kib": 112.51},
        },
    )
    with pytest.raises(RuntimeError, match="hardware audit failed on s18"):
        _validate_speed_hw_audits(G9_LOSSV2_ARM13, {"s18": {"max_spills": 0, "max_smem_kib": 100.0}})
    with pytest.raises(RuntimeError, match="hardware audit failed on gluon_v2"):
        _validate_speed_hw_audits(G9_LOSSV2_ARM13, {"gluon_v2": {"max_spills": 1, "max_smem_kib": 112.51}})

    # Verify Arm 12a (`#775`: 2-Tap+PtrBank + S17 + S18 + Opt Wave-6 + clean cosWSD(0.35), 0 Gluon, occ_brier=0.0!)
    s12a = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM12A]
    assert s12a.preset == "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8"
    assert dict(s12a.model_kwargs) == {"use_ptr_dist_bank": True, "ptr_dist_k_fg": 4, "ptr_dist_k_neg": 4}
    assert s12a.expected_gn == 17 and s12a.expect_ps4x is False and s12a.use_gluon_sm103 is False
    assert s12a.use_s16_decoder is True and s12a.use_g9_s3_okls is True
    assert s12a.use_s17_pure_lossless is True and s12a.use_s18_pure_lossless is True and s12a.use_opt_wave6 is True
    assert s12a.eval_v3_b43 is True and s12a.eval_v35_t16 is True
    assert s12a.curriculum_name == GEN8A_CURRICULUM_NAME and s12a.schedule_name == GEN9_COSWSD35_SCHEDULE_NAME
    assert s12a.occ_brier_weight == 0.0 and s12a.occ_pos_weight == pytest.approx(0.75)
    assert s12a.base_empty_max_logit_weight == pytest.approx(0.30) and s12a.empty_logit_cooldown_floor is None
    assert s12a.use_b1_longstride_aug is True and s12a.b1_longstride_prob == pytest.approx(0.40)
    assert s12a.use_g9a6_pillar is True and s12a.default_budget_s == pytest.approx(180.0)
    assert s12a.use_dynamic_horizon_law_wd is False
    assert resolve_arm_budget_s("arm12a", None) == pytest.approx(180.0)
    assert DEFAULT_G9_LOSSV2_ARM11C_ANCHOR_JSON.is_file()
    assert DEFAULT_G9_LOSSV2_ARM11D_ANCHOR_JSON.is_file()
    assert DEFAULT_G9_ARM9_UNHOLD_ANCHOR_JSON.is_file()

    # Verify Arm 11c (`#700` pure 1-var empty_floor=0.25 on clean Arm 8 PS4x) & Arm 11d (600s 2-Tap + PtrBank Flagship!)
    s11c = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM11C]
    assert s11c.preset == "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8"
    assert s11c.use_gluon_sm103 is False and s11c.expect_ps4x is True and s11c.expected_gn == 16
    assert s11c.model_kwargs == () and s11c.default_budget_s == pytest.approx(180.0)
    assert s11c.use_dynamic_horizon_law_wd is False
    assert s11c.occ_pos_weight == pytest.approx(0.75) and s11c.occ_brier_weight == 0.0
    assert s11c.base_empty_max_logit_weight == pytest.approx(0.35)
    assert s11c.empty_logit_cooldown_floor == pytest.approx(0.25)

    s11d = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM11D]
    assert s11d.preset == "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8"
    assert dict(s11d.model_kwargs) == {"use_ptr_dist_bank": True, "ptr_dist_k_fg": 4, "ptr_dist_k_neg": 4}
    assert s11d.use_gluon_sm103 is False and s11d.expect_ps4x is False and s11d.expected_gn == 17
    assert s11d.default_budget_s == pytest.approx(600.0) and s11d.use_dynamic_horizon_law_wd is True
    assert s11d.occ_pos_weight == pytest.approx(0.75) and s11d.occ_brier_weight == 0.0
    assert s11d.base_empty_max_logit_weight == pytest.approx(0.30) and s11d.empty_logit_cooldown_floor is None
    assert resolve_arm_budget_s("arm11c", None) == pytest.approx(180.0)
    assert resolve_arm_budget_s("arm11d", None) == pytest.approx(600.0)
    hp_11d = resolve_arm_opt_hparams(s11d, 3900)
    assert hp_11d["dynamic"] is True and hp_11d["used_fallback"] is False
    assert hp_11d["attn_wd"] == pytest.approx(30.12 / 3900.0, abs=1e-6)
    assert hp_11d["mlp_wd"] == pytest.approx(109.1 / 3900.0, abs=1e-6)
    assert hp_11d["aux_conv_wd"] == pytest.approx(76.4 / 3900.0, abs=1e-6)
    assert DEFAULT_G9_LOSSV2_ARM8_600S_ANCHOR_JSON.is_file()
    assert DEFAULT_G9_LOSSV2_ARM11A_ANCHOR_JSON.is_file()
    assert DEFAULT_G9_LOSSV2_ARM11B_ANCHOR_JSON.is_file()

    # Verify Arm 11a (`c894017`, HOLD) & clean Arm 11b (`#687`: unconfounded 1-var 2-Tap + PtrBank vs Arm 8 PS4x!)
    s11a = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM11A]
    assert s11a.preset == "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8"
    assert s11a.init_img_size == 512 and s11a.use_hyena_640_wave10 is False
    assert s11a.use_gluon_sm103 is True and s11a.expect_ps4x is True and s11a.expected_gn == 16
    assert s11a.model_kwargs == ()
    assert s11a.curriculum_name == GEN8A_CURRICULUM_NAME and s11a.schedule_name == "cos_wsd_30_d2z"
    assert s11a.use_b1_longstride_aug is True and s11a.b1_longstride_prob == pytest.approx(0.40)
    assert s11a.use_g9a6_pillar is True and s11a.occ_brier_weight == 0.0
    assert s11a.occ_pos_weight == pytest.approx(0.75)
    assert s11a.base_empty_max_logit_weight == pytest.approx(0.35)
    assert s11a.empty_logit_cooldown_floor == pytest.approx(0.25)
    assert s11a.stage5_t16_interleave_every == 0

    s11b = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM11B]
    assert s11b.preset == "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8"
    assert dict(s11b.model_kwargs) == {"use_ptr_dist_bank": True, "ptr_dist_k_fg": 4, "ptr_dist_k_neg": 4}
    assert s11b.init_img_size == 512 and s11b.use_hyena_640_wave10 is False
    assert s11b.use_gluon_sm103 is False and s11b.expect_ps4x is False and s11b.expected_gn == 17
    assert s11b.curriculum_name == GEN8A_CURRICULUM_NAME and s11b.schedule_name == "cos_wsd_30_d2z"
    assert s11b.use_b1_longstride_aug is True and s11b.b1_longstride_prob == pytest.approx(0.40)
    assert s11b.use_g9a6_pillar is True and s11b.occ_brier_weight == 0.0
    assert s11b.occ_pos_weight == pytest.approx(0.75)
    assert s11b.base_empty_max_logit_weight == pytest.approx(0.30)
    assert s11b.empty_logit_cooldown_floor is None
    assert DEFAULT_G9_LOSSV2_ARM10_ANCHOR_JSON.is_file()

    # Verify Arm 10 (`#660` P0 Law #4 Cure: 5-stage 512_T16 -> 640_T8+512_T16 + empty_floor=0.25 + occ_pos=0.75!)
    s10 = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM10]
    assert s10.init_img_size == 640 and s10.use_hyena_640_wave10 is True
    assert s10.curriculum_name == GEN9_STAGE5_T16_640_CURRICULUM_NAME
    assert s10.eval_pure_640_primary is True and s10.ldist_stage1_end == pytest.approx(0.10)
    assert s10.use_b1_longstride_aug is True and s10.b1_longstride_prob == pytest.approx(0.40)
    assert s10.use_g9a6_pillar is True and s10.q8_aux_weight == pytest.approx(0.15) and s10.q8_dist_weight == pytest.approx(0.10)
    assert s10.occ_brier_weight == 0.0 and s10.occ_pos_weight == pytest.approx(0.75)
    assert s10.base_empty_max_logit_weight == pytest.approx(0.35)
    assert s10.empty_logit_cooldown_floor == pytest.approx(0.25)
    assert s10.stage5_t16_interleave_every == 3
    cur10 = resolve_arm_curriculum(s10.curriculum_name)
    assert len(cur10.stages) == 5
    assert [(st.img_size, st.t_len, st.use_synth_t16, st.is_polish) for st in cur10.stages] == [
        (256, 8, False, False),
        (384, 8, False, False),
        (512, 8, False, False),
        (512, 16, True, False),
        (640, 8, False, True),
    ]
    validate_arm_curriculum_with_schedule(cur10, SCHEDULE_PRESETS[s10.schedule_name])
    geom10 = cur10.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)
    assert len(geom10) == 5 and all(row["M_mod_32"] == 0 and row["mxfp8_active"] for row in geom10)
    assert cur10.is_horizon_transition(0.64, 0.66) is True
    assert cur10.is_horizon_transition(0.84, 0.86) is True
    assert DEFAULT_G9_LOSSV2_ARM9_ANCHOR_JSON.is_file()

    # Verify Arm 9 (`#640` Super-Chimera 640^2 Stage-4 + empty_max_logit floor 0.25 + occ_pos_weight=0.60!)
    s9 = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM9]
    assert s9.init_img_size == 640 and s9.use_hyena_640_wave10 is True
    assert s9.curriculum_name == GEN9_STAGE4_640_CURRICULUM_NAME
    assert s9.eval_pure_640_primary is True and s9.ldist_stage1_end == pytest.approx(0.10)
    assert s9.use_b1_longstride_aug is True and s9.b1_longstride_prob == pytest.approx(0.40)
    assert s9.use_g9a6_pillar is True and s9.q8_aux_weight == pytest.approx(0.15) and s9.q8_dist_weight == pytest.approx(0.10)
    assert s9.occ_brier_weight == 0.0 and s9.occ_pos_weight == pytest.approx(0.60)
    assert s9.base_empty_max_logit_weight == pytest.approx(0.35)
    assert s9.empty_logit_cooldown_floor == pytest.approx(0.25)
    cur9 = resolve_arm_curriculum(s9.curriculum_name)
    assert compute_stationary_r14_aug_params(
        cur9, 0.50, base_empty_max_logit_weight=s9.base_empty_max_logit_weight, empty_logit_cooldown_floor=s9.empty_logit_cooldown_floor
    )["empty_max_logit_weight"] == pytest.approx(0.35)
    assert compute_stationary_r14_aug_params(
        cur9, 0.90, base_empty_max_logit_weight=s9.base_empty_max_logit_weight, empty_logit_cooldown_floor=s9.empty_logit_cooldown_floor
    )["empty_max_logit_weight"] == pytest.approx(0.25)
    assert compute_stationary_r14_aug_params(
        cur9, 1.00, base_empty_max_logit_weight=s9.base_empty_max_logit_weight, empty_logit_cooldown_floor=s9.empty_logit_cooldown_floor
    )["empty_max_logit_weight"] == pytest.approx(0.25)

    # Verify Arm 8 600s (`#628` Crown-Jewel Flagship: 600.0s default + exact `#798` Dynamic Horizon-Law WDs!)
    s8_600 = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM8_600S]
    assert s8_600.default_budget_s == pytest.approx(600.0)
    assert s8_600.use_dynamic_horizon_law_wd is True
    assert s8_600.use_b1_longstride_aug is True and s8_600.b1_longstride_prob == pytest.approx(0.40)
    assert s8_600.use_g9a6_pillar is True and s8_600.occ_brier_weight == 0.0
    assert resolve_arm_budget_s("arm8", None) == pytest.approx(180.0)
    assert resolve_arm_budget_s("arm8_600s", None) == pytest.approx(600.0)
    assert resolve_arm_budget_s("arm8_600s", 300.0) == pytest.approx(300.0)
    # Exact `#798` cosWSD(0.30) Horizon-Law WDs (`30.12/T`, `109.1/T`, `76.4/T`) + safe `<1000` fallback!
    hp_4600 = resolve_arm_opt_hparams(s8_600, 4600)
    hp_4400 = resolve_arm_opt_hparams(s8_600, 4400)
    hp_probe = resolve_arm_opt_hparams(s8_600, 100)
    assert hp_4600["dynamic"] is True and hp_4600["used_fallback"] is False
    assert hp_4600["attn_wd"] == pytest.approx(30.12 / 4600.0, abs=1e-6)
    assert hp_4600["mlp_wd"] == pytest.approx(109.1 / 4600.0, abs=1e-6)
    assert hp_4600["aux_conv_wd"] == pytest.approx(76.4 / 4600.0, abs=1e-6)
    assert hp_4400["attn_wd"] * 4400.0 == pytest.approx(hp_4600["attn_wd"] * 4600.0, abs=1e-2)
    assert hp_probe["used_fallback"] is True and hp_probe["effective_T"] == 4600
    assert hp_probe["attn_wd"] == pytest.approx(hp_4600["attn_wd"])
    hp_static = resolve_arm_opt_hparams(GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM8], 1390)
    assert hp_static["dynamic"] is False and hp_static["attn_wd"] == pytest.approx(0.0052)

    # Verify Arm 8 (Chimera: `g9a_1` B1 p_b1=0.40 + `g9a_6` GDN2-Freeze/SAMURAI/Triton-Q8, occ_brier=0!)
    s8 = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM8]
    assert s8.use_b1_longstride_aug is True and s8.b1_longstride_prob == pytest.approx(0.40)
    assert s8.b1_mode == "v8_clean" and s8.b1_compile_gpu_aug is True
    assert s8.use_g9a6_pillar is True
    assert s8.g9a6_enable_q8_triton is True and s8.g9a6_enable_gdn_freeze is True and s8.g9a6_enable_stride_motion is True
    assert s8.q8_aux_weight == pytest.approx(0.15) and s8.q8_dist_weight == pytest.approx(0.10)
    assert s8.use_s16_decoder is True and s8.use_g9_s3_okls is True
    assert s8.init_img_size == 512 and s8.use_hyena_640_wave10 is False
    assert s8.curriculum_name == GEN8A_CURRICULUM_NAME and s8.schedule_name == "cos_wsd_30_d2z"
    assert s8.proto_loss_weight == 0.0 and s8.flicker_mask_weight == 0.0 and s8.flicker_occ_weight == 0.0
    assert s8.occ_brier_weight == 0.0 and s8.aug_cooldown_end_frac == pytest.approx(0.90)
    b1_cfg8 = build_b1_config_for_spec(s8)
    assert b1_cfg8 is not None and b1_cfg8.b1_longstride_prob == pytest.approx(0.40)
    assert b1_cfg8.b1_occ_prob == pytest.approx(0.65) and b1_cfg8.b1_dist_paste_prob == pytest.approx(0.55)
    assert b1_cfg8.b1_paste_to_distractor is True
    assert b1_cfg8.enforce_zero_self_clone is True and b1_cfg8.enforce_zero_temporal_stride is True

    # Verify Arm 7 (`g9a_1` B1 online long-stride aug) is exact 1-var stack on Arm 4!
    s7 = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM7]
    assert s7.use_b1_longstride_aug is True and s7.b1_longstride_prob == pytest.approx(0.50)
    assert s7.b1_mode == "v8_clean" and s7.b1_compile_gpu_aug is True
    assert s7.use_s16_decoder is True and s7.use_g9_s3_okls is True
    assert s7.init_img_size == 512 and s7.use_hyena_640_wave10 is False
    assert s7.curriculum_name == GEN8A_CURRICULUM_NAME and s7.schedule_name == "cos_wsd_30_d2z"
    assert s7.proto_loss_weight == 0.0 and s7.flicker_mask_weight == 0.0 and s7.flicker_occ_weight == 0.0
    assert s7.occ_brier_weight == 0.0 and s7.aug_cooldown_end_frac == pytest.approx(0.90)
    b1_cfg7 = build_b1_config_for_spec(s7)
    assert b1_cfg7 is not None
    assert b1_cfg7.b1_longstride_prob == pytest.approx(0.50)
    assert b1_cfg7.b1_occ_prob == pytest.approx(0.65)
    assert b1_cfg7.b1_dist_paste_prob == pytest.approx(0.55)
    assert b1_cfg7.b1_paste_to_distractor is True
    assert b1_cfg7.enforce_zero_self_clone is True and b1_cfg7.enforce_zero_temporal_stride is True
    assert build_b1_config_for_spec(GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM4]) is None

    # Verify Arm 5 (`g9a_8` 640^2 Stage-4 Polish) & Arm 6 (Clean `g9a_3` cosWSD 0.35 + Brier 0.25) specs!
    s5 = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM5]
    assert s5.init_img_size == 640 and s5.use_hyena_640_wave10 is True
    assert s5.use_s16_decoder is True and s5.use_g9_s3_okls is True
    assert s5.curriculum_name == GEN9_STAGE4_640_CURRICULUM_NAME
    assert s5.proto_loss_weight == 0.0 and s5.flicker_mask_weight == 0.0 and s5.flicker_occ_weight == 0.0
    assert s5.occ_brier_weight == 0.0 and s5.eval_pure_640_primary is True
    cur5 = resolve_arm_curriculum(s5.curriculum_name)
    validate_arm_curriculum_with_schedule(cur5, SCHEDULE_PRESETS[s5.schedule_name])
    geom5 = cur5.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)
    assert [(g["img_size"], g["t_len"], g["frac"], g["M_total"], g["M_mod_32"]) for g in geom5] == [
        (256, 8, 0.10, 8224, 0),
        (384, 8, 0.25, 18464, 0),
        (512, 8, 0.50, 32800, 0),
        (640, 8, 0.15, 51232, 0),
    ]
    # Verify Stage-3 512^2 preserves tiny_zoom_prob (>0, matching Arm 4) on Arm 5 while 256/384 disable it!
    cur4 = resolve_arm_curriculum(GEN8A_CURRICULUM_NAME)
    assert compute_stationary_r14_aug_params(cur5, 0.05)["tiny_zoom_prob"] == 0.0
    assert compute_stationary_r14_aug_params(cur5, 0.20)["tiny_zoom_prob"] == 0.0
    assert compute_stationary_r14_aug_params(cur5, 0.50)["tiny_zoom_prob"] == pytest.approx(
        compute_stationary_r14_aug_params(cur4, 0.50)["tiny_zoom_prob"]
    )
    assert compute_stationary_r14_aug_params(cur5, 0.50)["tiny_zoom_prob"] > 0.0
    assert compute_stationary_r14_aug_params(cur5, 0.92)["scale_jitter_prob"] == 0.0
    assert compute_gen9_staged_loss_weights(s5, 0.09, 256)["ldist_w"] == 0.0
    assert compute_gen9_staged_loss_weights(s5, 0.10, 384)["ldist_w"] == pytest.approx(0.15)

    s6 = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM6]
    assert s6.init_img_size == 512 and s6.use_hyena_640_wave10 is False
    assert s6.use_s16_decoder is True and s6.use_g9_s3_okls is True
    assert s6.schedule_name == GEN9_COSWSD35_SCHEDULE_NAME
    assert s6.occ_brier_weight == pytest.approx(0.25)
    assert s6.proto_loss_weight == 0.0 and s6.flicker_mask_weight == 0.0 and s6.flicker_occ_weight == 0.0
    # Verify cosWSD(0.35) starts decaying earlier than cosWSD(0.30) (at progress=0.65 vs 0.70)
    sc30 = SCHEDULE_PRESETS["cos_wsd_30_d2z"]
    sc35 = SCHEDULE_PRESETS[GEN9_COSWSD35_SCHEDULE_NAME]
    assert compute_lr_scale(sc35, 680, 1000) < compute_lr_scale(sc30, 680, 1000)
    assert compute_lr_scale(sc35, 1000, 1000) < 1e-4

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


def test_occ_brier_loss_exact_formula_and_edge_cases_cpu() -> None:
    """Verify `compute_occ_brier_loss` exact value, FP32/FP64 analytical gradients, ignore_pixel_mask, & 0-valid safety."""
    # 1. Analytical exactness + gradient check (t=0 must get strictly 0.0 gradient!)
    occ = torch.tensor([[[0.5], [1.2], [-0.8], [0.0]], [[-1.0], [0.4], [-2.0], [1.5]]], dtype=torch.float32, requires_grad=True)
    tgt = torch.zeros((2, 4, 1, 8, 8), dtype=torch.float32)
    tgt[0, 1, :, 2:4, 2:4] = 1.0   # vis=1
    tgt[0, 3, :, 1:2, 1:2] = 1.0   # vis=1
    tgt[1, 1, :, 0:2, 0:2] = 1.0   # vis=1 (will be ignored by ignore_pixel_mask below!)
    tgt[1, 3, :, 4:6, 4:6] = 1.0   # vis=1
    ign = torch.zeros((2, 4, 1, 8, 8), dtype=torch.bool)
    ign[1, 1, :, 0:2, 0:2] = True  # covers all FG pixels on (b=1, t=1) -> gt_vis becomes 0.0!
    vfm = torch.tensor([[True, True, True, False], [True, True, True, True]])
    sw = torch.tensor([2.0, 1.0], dtype=torch.float32)

    loss = compute_occ_brier_loss(occ, tgt, valid_frame_mask=vfm, ignore_pixel_mask=ign, sample_weights=sw)
    # Manual reference on t=1..3:
    # gt_vis: b=0 -> [1, 0, 1(invalid)], b=1 -> [0(ignored), 0, 1]
    p = torch.sigmoid(occ.detach()[:, 1:, 0])
    y_ref = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    w_ref = torch.tensor([[2.0, 2.0, 0.0], [1.0, 1.0, 1.0]])
    expected = (((p - y_ref) ** 2) * w_ref).sum() / w_ref.sum()
    assert float(loss.item()) == pytest.approx(float(expected.item()), abs=1e-6)

    loss.backward()
    assert occ.grad is not None and torch.isfinite(occ.grad).all()
    assert float(occ.grad[:, 0].abs().max().item()) == 0.0  # t=0 untouched!
    assert float(occ.grad[0, 3].abs().max().item()) == 0.0  # invalid frame untouched!
    # Analytical d/dz (sigmoid(z)-y)^2 = 2*(p-y)*p*(1-p)
    grad_ref = (2.0 * (p - y_ref) * p * (1.0 - p) * w_ref) / w_ref.sum()
    assert torch.allclose(occ.grad[:, 1:, 0], grad_ref, atol=1e-6)

    # 2. All-invalid frames -> exact 0.0 loss & exact 0.0 finite grad (zero 0/0 NaN!)
    occ2 = torch.randn((2, 4), requires_grad=True)
    vfm_zero = torch.zeros((2, 4), dtype=torch.bool)
    l_zero = compute_occ_brier_loss(occ2, tgt[:, :, 0], valid_frame_mask=vfm_zero)
    l_zero.backward()
    assert float(l_zero.item()) == 0.0 and torch.isfinite(occ2.grad).all() and float(occ2.grad.abs().max().item()) == 0.0

    # 3. None occ_logits or T=1 -> exact 0.0
    assert float(compute_occ_brier_loss(None, tgt).item()) == 0.0
    occ_t1 = torch.randn((2, 1, 1), requires_grad=True)
    l_t1 = compute_occ_brier_loss(occ_t1, tgt[:, :1])
    l_t1.backward()
    assert float(l_t1.item()) == 0.0 and float(occ_t1.grad.abs().max().item()) == 0.0


def test_upsample_vos_batch_gpu_unbiased_640_cpu() -> None:
    """Verify `_upsample_vos_batch_gpu` (`512 -> 640`) eliminates +1 px area dilation & rescues 1x1 tiny masks."""
    from second_opt.vos.data import VOSBatch

    H, th = 512, 640
    scale = th / float(H)

    def _iou(pred: torch.Tensor, gt: torch.Tensor) -> float:
        p = pred > 0.5
        g = gt > 0.5
        inter = float((p & g).sum().item())
        union = float((p | g).sum().item())
        return inter / max(1.0, union)

    # 1. All 4 phase offsets y0 % 4 on 4x4 boxes (mean IoU > 0.90 & mean area ~26.25 vs old 33.25!)
    box_ious: list[float] = []
    box_areas: list[float] = []
    for phase in range(4):
        y0, x0 = 100 + phase, 120 + phase
        pm = torch.zeros((1, 1, H, H), dtype=torch.float32)
        pm[0, 0, y0 : y0 + 4, x0 : x0 + 4] = 1.0
        dist = torch.zeros((1, 2, 1, H, H), dtype=torch.bool)
        dist[0, :, 0, y0 : y0 + 4, x0 + 4 : x0 + 8] = True  # directly adjacent distractor!
        ign = torch.zeros((1, 2, 1, H, H), dtype=torch.bool)
        ign[0, :, 0, 200 + phase : 204 + phase, 200 + phase : 204 + phase] = True
        b = VOSBatch(
            frames=torch.randn((1, 2, 3, H, H), dtype=torch.bfloat16),
            prompt_mask=pm,
            target_masks=pm.unsqueeze(1).expand(1, 2, 1, H, H).clone(),
            present_mask=torch.ones((1, 2), dtype=torch.bool),
            dataset_ids=torch.zeros((1,), dtype=torch.long),
            valid_frame_mask=torch.ones((1, 2), dtype=torch.bool),
            ignore_pixel_mask=ign,
            distractor_mask=dist,
            sample_weights=torch.ones((1,), dtype=torch.float32),
        )
        b_up = _upsample_vos_batch_gpu(b, th)
        assert b_up.frames.shape == (1, 2, 3, th, th) and b_up.frames.dtype == torch.bfloat16
        # Analytic 640^2 box at [y0*1.25, (y0+4)*1.25]
        yy = (torch.arange(th, dtype=torch.float32) + 0.5) / scale
        gt640 = ((yy >= y0) & (yy < y0 + 4)).unsqueeze(1) & ((yy >= x0) & (yy < x0 + 4)).unsqueeze(0)
        box_ious.append(_iou(b_up.prompt_mask[0, 0], gt640))
        box_areas.append(float(b_up.prompt_mask.sum().item()))
        assert float(b_up.ignore_pixel_mask[0, 0, 0].sum().item()) <= 26.0
        assert int((b_up.distractor_mask & (b_up.target_masks > 0.5)).sum().item()) == 0
    assert sum(box_ious) / len(box_ious) > 0.90, f"Mean 4x4 box IoU={sum(box_ious)/len(box_ious):.4f} <= 0.90"
    assert sum(box_areas) / len(box_areas) <= 27.0, f"Mean 4x4 box area={sum(box_areas)/len(box_areas):.2f} > 27.0"

    # 2. Analytic circles r=3 & r=10 + 1x1 tiny mask rescue!
    yy512 = torch.arange(H, dtype=torch.float32) + 0.5
    yy640 = (torch.arange(th, dtype=torch.float32) + 0.5) / scale
    cy, cx = 256.3, 256.7
    for radius, min_iou in ((3.0, 0.84), (10.0, 0.90)):
        c512 = (((yy512[:, None] - cy) ** 2 + (yy512[None, :] - cx) ** 2) <= radius**2).float()
        c640 = (((yy640[:, None] - cy) ** 2 + (yy640[None, :] - cx) ** 2) <= radius**2).float()
        pm_c = c512.view(1, 1, H, H)
        b_c = VOSBatch(
            frames=torch.zeros((1, 2, 3, H, H), dtype=torch.bfloat16),
            prompt_mask=pm_c,
            target_masks=pm_c.unsqueeze(1).expand(1, 2, 1, H, H).clone(),
            present_mask=torch.ones((1, 2), dtype=torch.bool),
            dataset_ids=torch.zeros((1,), dtype=torch.long),
            valid_frame_mask=torch.ones((1, 2), dtype=torch.bool),
            ignore_pixel_mask=None,
            sample_weights=torch.ones((1,), dtype=torch.float32),
        )
        b_c_up = _upsample_vos_batch_gpu(b_c, th)
        iou_c = _iou(b_c_up.prompt_mask[0, 0], c640)
        assert iou_c > min_iou, f"circle r={radius} IoU={iou_c:.4f} <= {min_iou}"

    # 3. 1x1 tiny pixel rescue across all 4 phases (never drops to 0!)
    for phase in range(4):
        pm1 = torch.zeros((1, 1, H, H), dtype=torch.float32)
        pm1[0, 0, 50 + phase, 70 + phase] = 1.0
        b1 = VOSBatch(
            frames=torch.zeros((1, 2, 3, H, H), dtype=torch.bfloat16),
            prompt_mask=pm1,
            target_masks=pm1.unsqueeze(1).expand(1, 2, 1, H, H).clone(),
            present_mask=torch.ones((1, 2), dtype=torch.bool),
            dataset_ids=torch.zeros((1,), dtype=torch.long),
            valid_frame_mask=torch.ones((1, 2), dtype=torch.bool),
            ignore_pixel_mask=None,
            sample_weights=torch.ones((1,), dtype=torch.float32),
        )
        b1_up = _upsample_vos_batch_gpu(b1, th)
        assert float(b1_up.prompt_mask.sum().item()) >= 1.0
        assert float(b1_up.target_masks[0, 1].sum().item()) >= 1.0

    # 4. Verify `_next_stage_batch_upsample_safe` dispatches to `_upsample_vos_batch_gpu` at 640^2
    class _FakePref:
        def next_batch(self) -> VOSBatch:
            return b1

    class _FakeAdapter:
        prefetcher = _FakePref()

    st640 = resolve_arm_curriculum(GEN9_STAGE4_640_CURRICULUM_NAME).stages[-1]
    out_b, out_meta = _next_stage_batch_upsample_safe(_FakeAdapter(), st640, return_metadata=True)  # type: ignore[arg-type]
    assert out_meta is None and out_b.frames.shape == (1, 2, 3, 640, 640)
    assert float(out_b.prompt_mask.sum().item()) >= 1.0


def test_dry_run_audit_meta_and_hygiene_cpu() -> None:
    rep = run_gen9_lossv2_dry_run_audit("all")
    assert rep["zero_leakage_verified"] is True
    assert rep["hygiene_clean"] is True
    assert rep["sibling_coverage"]["coverage_pct"] > 50.0
    for arm_id in (
        G9_LOSSV2_ARM1,
        G9_LOSSV2_ARM2,
        G9_LOSSV2_ARM3,
        G9_LOSSV2_ARM4,
        G9_LOSSV2_ARM5,
        G9_LOSSV2_ARM6,
        G9_LOSSV2_ARM7,
        G9_LOSSV2_ARM8,
        G9_LOSSV2_ARM8_600S,
        G9_LOSSV2_ARM9,
        G9_LOSSV2_ARM10,
        G9_LOSSV2_ARM11A,
        G9_LOSSV2_ARM11B,
        G9_LOSSV2_ARM11C,
        G9_LOSSV2_ARM11D,
        G9_LOSSV2_ARM12A,
        G9_LOSSV2_ARM13,
    ):
        a = rep["arms"][arm_id]
        is_2tap = arm_id in (G9_LOSSV2_ARM11B, G9_LOSSV2_ARM11D, G9_LOSSV2_ARM12A)
        assert a["n_tier1_matrices"] == 48
        assert abs(float(a["zero1_8gpu_imbalance"]) - 1.0) < 1e-6
        assert a["norm_counts"]["groupnorm_count"] == (17 if is_2tap else 16)
        assert a["norm_counts"]["rmsnorm2d_count"] == 0
        assert a["trunk_cudagraph_wrappers"] == 0
        assert a["native_nvfp4_mlp"]["enabled"] == 7
        assert a["gen9_q1_v2"]["blocks_patched"] == 8
        assert a["gen9_q1_v2"]["fa3d_wo_patched"] == 4
        assert a["s15b_fp8_sdpa"]["patched"] == 4
        assert a["param_ids_preserved"] is True and a["unpatch_clean"] is True
        if arm_id in (
            G9_LOSSV2_ARM4,
            G9_LOSSV2_ARM5,
            G9_LOSSV2_ARM6,
            G9_LOSSV2_ARM7,
            G9_LOSSV2_ARM8,
            G9_LOSSV2_ARM8_600S,
            G9_LOSSV2_ARM9,
            G9_LOSSV2_ARM10,
            G9_LOSSV2_ARM11A,
            G9_LOSSV2_ARM11B,
            G9_LOSSV2_ARM11C,
            G9_LOSSV2_ARM11D,
            G9_LOSSV2_ARM12A,
            G9_LOSSV2_ARM13,
        ):
            assert a["use_s16_decoder"] is True and a["use_g9_s3_okls"] is True
            assert a["gen9_decoder_2tap_ic2_fast"]["patched_fpn_decoder"] == 1
            assert a["gen9_decoder_2tap_ic2_fast"]["patched_convnext_s2"] == (2 if is_2tap else 1)
            assert a["gen9_decoder_2tap_ic2_fast"]["patched_sobel_up2x"] == (1 if is_2tap else 0)
        else:
            assert a["use_s16_decoder"] is False and a["use_g9_s3_okls"] is False
        if arm_id in (G9_LOSSV2_ARM12A, G9_LOSSV2_ARM13):
            assert a["use_s17_pure_lossless"] is True and a["use_s18_pure_lossless"] is True
            assert a["use_opt_wave6"] is True and a["eval_v3_b43"] is True and a["eval_v35_t16"] is True
            assert a["s17_stem_gdn2_640_fast"]["patched_groupnorms"] == (17 if is_2tap else 16)
            assert a["s17_stem_gdn2_640_fast"]["patched_conv_gn_act"] == 10
            assert a["s17_stem_gdn2_640_fast"]["patched_convnext_gn"] == (7 if is_2tap else 6)
            assert a["s17_stem_gdn2_640_fast"]["patched_hyena_640"] == 2
            assert a["s18_corr_loss_640_fast"]["patched_hyena_q3_pre_fft"] == 1
            assert a["s18_corr_loss_640_fast"]["patched_anchor_bwd_warp"] == 1
            assert a["s18_corr_loss_640_fast"]["patched_anchor_cv"] == 2
            assert a["schedule_name"] == (
                GEN9_COSWSD35_SCHEDULE_NAME if arm_id == G9_LOSSV2_ARM12A else "cos_wsd_30_d2z"
            )
            assert a["require_fixed_fp8_sdpa_bwd"] is (arm_id == G9_LOSSV2_ARM13)
            if arm_id == G9_LOSSV2_ARM13:
                assert a["fp8_sdpa_bwd_fix_audit"] is not None
            else:
                assert a["fp8_sdpa_bwd_fix_audit"] is None
        else:
            assert a["use_s17_pure_lossless"] is False and a["use_s18_pure_lossless"] is False
            assert a["use_opt_wave6"] is False and a["eval_v3_b43"] is False and a["eval_v35_t16"] is False
            assert a["require_fixed_fp8_sdpa_bwd"] is False
        if arm_id in (G9_LOSSV2_ARM11A, G9_LOSSV2_ARM13):
            assert a["use_gluon_sm103"] is True
            assert a["gluon_sm103"] == {"blocks_patched": 8, "hyena_patched": 2}
        else:
            assert a["use_gluon_sm103"] is False
            assert a["gluon_sm103"] is None
        if is_2tap:
            assert a["expect_ps4x"] is False
            assert a["ps4x_sobel_wave8"]["patched_ps4x_modules"] == 0
        else:
            assert a["expect_ps4x"] is True
            assert a["ps4x_sobel_wave8"]["patched_ps4x_modules"] == 1
        if arm_id in (G9_LOSSV2_ARM5, G9_LOSSV2_ARM9, G9_LOSSV2_ARM10):
            assert a["init_img_size"] == 640
            assert a["hyena_lcaches"] == [[1, 40, 40], [1, 40, 40]]
            assert a["use_hyena_640_wave10"] is True
            assert a["hyena_640_wave10"]["patched_modules"] == 2
        else:
            assert a["init_img_size"] == 512
            assert a["hyena_lcaches"] == [[1, 32, 32], [1, 32, 32]]
            assert a["use_hyena_640_wave10"] is False
        if arm_id == G9_LOSSV2_ARM6:
            assert a["schedule_name"] == GEN9_COSWSD35_SCHEDULE_NAME
            assert a["occ_brier_weight"] == pytest.approx(0.25)
            assert a["occ_brier_cpu_check"] == pytest.approx(0.25)
        else:
            assert a["occ_brier_weight"] == 0.0
        if arm_id in (
            G9_LOSSV2_ARM7,
            G9_LOSSV2_ARM8,
            G9_LOSSV2_ARM8_600S,
            G9_LOSSV2_ARM9,
            G9_LOSSV2_ARM10,
            G9_LOSSV2_ARM11A,
            G9_LOSSV2_ARM11B,
            G9_LOSSV2_ARM11C,
            G9_LOSSV2_ARM11D,
            G9_LOSSV2_ARM12A,
            G9_LOSSV2_ARM13,
        ):
            assert a["use_b1_longstride_aug"] is True
            b1c = a["b1_cpu_check"]
            assert b1c is not None
            assert 0.15 <= b1c["b1_active_frac"] <= 0.80
            assert b1c["t0_intact"] is True
            assert b1c["dist_union_px"] > 0 and b1c["dist_fg_overlap_px"] == 0
            assert b1c["eval_refusal_verified"] is True
            exp_peak = 0.50 if arm_id == G9_LOSSV2_ARM7 else 0.40
            assert b1c["cd_p0.00"]["b1_longstride_prob"] == pytest.approx(exp_peak)
            assert b1c["cd_p0.90"]["b1_longstride_prob"] == pytest.approx(0.15)
            assert b1c["cd_p1.00"]["b1_longstride_prob"] == pytest.approx(0.15)
        else:
            assert a["use_b1_longstride_aug"] is False
        if arm_id in (
            G9_LOSSV2_ARM8,
            G9_LOSSV2_ARM8_600S,
            G9_LOSSV2_ARM9,
            G9_LOSSV2_ARM10,
            G9_LOSSV2_ARM11A,
            G9_LOSSV2_ARM11B,
            G9_LOSSV2_ARM11C,
            G9_LOSSV2_ARM11D,
            G9_LOSSV2_ARM12A,
            G9_LOSSV2_ARM13,
        ):
            assert a["use_g9a6_pillar"] is True
            assert a["g9a6_routing"]["phase1_normuon_leaks"] == 0
            assert a["g9a6_routing"]["phase2_normuon_params"] > 0
            assert a["g9a6_patch"] is not None
        else:
            assert a["use_g9a6_pillar"] is False
        if arm_id in (G9_LOSSV2_ARM8_600S, G9_LOSSV2_ARM11D):
            assert a["default_budget_s"] == pytest.approx(600.0)
            assert a["use_dynamic_horizon_law_wd"] is True
            assert a["resolved_opt_hparams_ref"]["dynamic"] is True
        else:
            assert a["default_budget_s"] == pytest.approx(180.0)
            assert a["use_dynamic_horizon_law_wd"] is False
        if arm_id == G9_LOSSV2_ARM9:
            assert a["occ_pos_weight"] == pytest.approx(0.60)
            assert a["base_empty_max_logit_weight"] == pytest.approx(0.35)
            assert a["empty_logit_cooldown_floor"] == pytest.approx(0.25)
            assert a["stage5_t16_interleave_every"] == 0
        elif arm_id == G9_LOSSV2_ARM10:
            assert a["occ_pos_weight"] == pytest.approx(0.75)
            assert a["base_empty_max_logit_weight"] == pytest.approx(0.35)
            assert a["empty_logit_cooldown_floor"] == pytest.approx(0.25)
            assert a["stage5_t16_interleave_every"] == 3
        elif arm_id in (G9_LOSSV2_ARM11A, G9_LOSSV2_ARM11C):
            assert a["occ_pos_weight"] == pytest.approx(0.75)
            assert a["base_empty_max_logit_weight"] == pytest.approx(0.35)
            assert a["empty_logit_cooldown_floor"] == pytest.approx(0.25)
            assert a["stage5_t16_interleave_every"] == 0
        else:
            assert a["occ_pos_weight"] == pytest.approx(0.75)
            assert a["base_empty_max_logit_weight"] == pytest.approx(0.30)
            assert a["empty_logit_cooldown_floor"] is None
            assert a["stage5_t16_interleave_every"] == 0
    assert DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON.exists()
    assert DEFAULT_G9_LOSSV2_ARM5_ANCHOR_JSON.exists()
    assert DEFAULT_G9_LOSSV2_ARM7_ANCHOR_JSON.exists()
    assert DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON.exists()
    assert DEFAULT_G9_LOSSV2_ARM8_600S_ANCHOR_JSON.exists()
    assert DEFAULT_G9_LOSSV2_ARM9_ANCHOR_JSON.exists()
    assert DEFAULT_G9_LOSSV2_ARM10_ANCHOR_JSON.exists()
    assert DEFAULT_G9_LOSSV2_ARM11A_ANCHOR_JSON.exists()
    assert DEFAULT_G9_LOSSV2_ARM11B_ANCHOR_JSON.exists()
    assert DEFAULT_G9_ARM4_NOBRIER_ANCHOR_JSON.exists()
    assert DEFAULT_Q1_ARM4_600S_ANCHOR_JSON.exists()
    assert rep["g9_lossv2_arm4_anchor_present"] is True
    assert rep["g9_lossv2_arm5_anchor_present"] is True
    assert rep["g9_lossv2_arm7_anchor_present"] is True
    assert rep["g9_lossv2_arm8_anchor_present"] is True
    assert rep["g9_lossv2_arm8_600s_anchor_present"] is True
    assert rep["g9_lossv2_arm9_anchor_present"] is True
    assert rep["g9_lossv2_arm10_anchor_present"] is True
    assert rep["g9_lossv2_arm11a_anchor_present"] is True
    assert rep["g9_lossv2_arm11b_anchor_present"] is True
    assert rep["g9_lossv2_arm11c_anchor_present"] is True
    assert rep["g9_lossv2_arm11d_anchor_present"] is True
    assert rep["g9_lossv2_arm12a_anchor_present"] is True
    assert rep["g9_arm9_unhold_anchor_present"] is True
    assert rep["g9_arm9b_iso1390_anchor_present"] is True
    assert rep["eval_v3_b43_and_v35_available"] is True
    assert rep["g9_arm4_nobrier_anchor_present"] is True
    assert rep["q1_arm4_600s_anchor_present"] is True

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
    if DEFAULT_Q1_ARM4_600S_ANCHOR_JSON.exists():
        dummy_600 = {
            "arm": G9_LOSSV2_ARM8_600S,
            "total_steps": 4600,
            "peak_vram_gib": 74.9,
            "stage_median_step_ms": {"512_T8": 150.0, "512_T16": 197.0},
            "dual_val": {"headline": {"best_pri_hmm_JF": 0.500}},
            "t16_eval": {"live": {"hmm_bayes_best_JF": 0.540}},
        }
        cmp600 = build_comparison_vs_anchor(dummy_600, DEFAULT_Q1_ARM4_600S_ANCHOR_JSON)
        assert cmp600 is not None
        assert cmp600["pri_dual_val_hmm_pp"]["anchor"] == pytest.approx(45.0791, abs=1e-2)
        assert cmp600["t16_std_hmm_pp"]["anchor"] == pytest.approx(50.8033, abs=1e-2)
        assert cmp600["t16_std_hmm_pp"]["delta"] > 0.0
    if DEFAULT_G9_ARM9_UNHOLD_ANCHOR_JSON.exists():
        dummy_12a = {
            "arm": G9_LOSSV2_ARM12A,
            "total_steps": 1350,
            "eval_v3_b43": {
                "primary_512": {"eval_v3_b43_hmm_v2_jf": 0.440},
                "primary_ms640": {"eval_v3_b43_hmm_v2_jf": 0.455},
                "custom_ms640": {
                    "eval_v3_b43_hmm_v2_jf": 0.700,
                    "eval_v3_b43_hmm_v2": {"m24_no_aot_fred_jf": 0.695, "m23_multiclip_jf": 0.710},
                },
            },
            "eval_v35_t16": {
                "primary": {
                    "arms": {
                        "arm1_baseline_t16_tta_hmm": {"jf": 0.435},
                        "arm2_t16_e2a_b42_b43": {"jf": 0.460, "reappear_J": 0.270},
                        "arm3_t8win_e2a_b42_b43": {"jf": 0.455, "reappear_J": 0.295},
                    }
                }
            },
        }
        cmp12a = build_comparison_vs_anchor(dummy_12a, DEFAULT_G9_ARM9_UNHOLD_ANCHOR_JSON)
        assert cmp12a is not None
        assert cmp12a["eval_v3_b43_ms640_pri_pp"]["delta"] > 0.0
        assert cmp12a["eval_v3_b43_ms640_cust_m23_pp"]["anchor"] > 60.0
        assert cmp12a["eval_v3_b43_ms640_cust_m23_pp"]["delta"] > 0.0
        assert cmp12a["eval_v35_t16_arm2_pp"]["delta"] > 0.0
    if DEFAULT_G9_ARM9B_ISO1390_ANCHOR_JSON.exists() and DEFAULT_G9_LOSSV2_ARM12A_ANCHOR_JSON.exists():
        dummy_13 = {
            "arm": G9_LOSSV2_ARM13,
            "total_steps": 1390,
            "eval_v3_b43": {
                "primary_512": {"eval_v3_b43_hmm_v2_jf": 0.450},
                "primary_ms640": {"eval_v3_b43_hmm_v2_jf": 0.460},
                "custom_ms640": {
                    "eval_v3_b43_hmm_v2_jf": 0.700,
                    "eval_v3_b43_hmm_v2": {"m24_no_aot_fred_jf": 0.695, "m23_multiclip_jf": 0.710},
                },
            },
            "eval_v35_t16": {
                "primary": {
                    "arms": {
                        "arm1_baseline_t16_tta_hmm": {"jf": 0.445},
                        "arm2_t16_e2a_b42_b43": {"jf": 0.460, "reappear_J": 0.280},
                        "arm3_t8win_e2a_b42_b43": {"jf": 0.455, "reappear_J": 0.300},
                    }
                }
            },
        }
        cmp_9b = build_comparison_vs_anchor(dummy_13, DEFAULT_G9_ARM9B_ISO1390_ANCHOR_JSON)
        cmp_12a = build_comparison_vs_anchor(dummy_13, DEFAULT_G9_LOSSV2_ARM12A_ANCHOR_JSON)
        assert cmp_9b is not None and cmp_9b["eval_v3_b43_ms640_pri_pp"]["delta"] > 0.0
        assert cmp_12a is not None and cmp_12a["eval_v3_b43_ms640_pri_pp"]["delta"] > 0.0


def test_cli_guard_rejects_multi_arm_gpu_cpu() -> None:
    with pytest.raises(ValueError, match="strictly 1 arm"):
        runner_main(["--arm", "all"])
    with pytest.raises(ValueError, match="strictly 1 arm"):
        runner_main(["--smoke", "--arm", "all"])


# =============================================================================
# 2. GB300 CUDA End-to-End Smoke Verification
# =============================================================================


@requires_cuda
@pytest.mark.parametrize("arm_id", [G9_LOSSV2_ARM12A])
def test_gen9_lossv2_hexa_gpu_smoke_cuda(arm_id: str) -> None:
    """Verify Arm 12a (2-Tap+PtrBank + Pure-Lossless S17 + S18 + Opt Wave-6 + clean cosWSD(0.35), NO Gluon) on GB300!"""
    import json

    res = run_gen9_lossv2_gpu_smoke(arm_id, seed=42)
    print(f"\n=== GPU SMOKE TELEMETRY ({arm_id}) ===\n" + json.dumps(res, indent=2))
    assert res["all_finite"] is True
    assert res["use_s16_decoder"] is True
    assert res["use_g9_s3_okls"] is True
    is_2tap_gpu = arm_id in (G9_LOSSV2_ARM11B, G9_LOSSV2_ARM11D, G9_LOSSV2_ARM12A)
    assert res["gen9_decoder_2tap_ic2_fast"]["patched_fpn_decoder"] == 1
    assert res["gen9_decoder_2tap_ic2_fast"]["patched_convnext_s2"] == (2 if is_2tap_gpu else 1)
    assert res["gen9_decoder_2tap_ic2_fast"]["patched_sobel_up2x"] == (1 if is_2tap_gpu else 0)
    assert res["norm_counts"]["groupnorm_count"] == (17 if is_2tap_gpu else 16)
    assert res["norm_counts"]["rmsnorm2d_count"] == 0
    assert res["opt_wave5_gen9_okls"]["patched_count"] >= 1
    assert res["opt_wave5_gen9_okls"]["refresh_freq"] == 32
    assert res["opt_wave5_gen9_okls"]["max_chunks"] == 8
    assert res["q1_v2_hybrid_active_blocks"] == [(1, "G"), (4, "H"), (5, "G")]
    by_res = res["loss_terms_verified_by_res"]
    assert by_res["256_T8"]["loss_distractor_v2"] == 0.0
    assert by_res["384_T8"]["loss_distractor_v2"] > 0.0
    assert by_res["512_T8"]["loss_distractor_v2"] > 0.0
    if arm_id in (G9_LOSSV2_ARM7, G9_LOSSV2_ARM8, G9_LOSSV2_ARM9, G9_LOSSV2_ARM10, G9_LOSSV2_ARM11A, G9_LOSSV2_ARM11B, G9_LOSSV2_ARM11C, G9_LOSSV2_ARM11D, G9_LOSSV2_ARM12A):
        assert res["use_b1_longstride_aug"] is True
        assert res["occ_brier_weight"] == 0.0
        check_rks = (
            ("256_T8", "384_T8", "512_T8", "640_T8")
            if arm_id in (G9_LOSSV2_ARM9, G9_LOSSV2_ARM10)
            else ("256_T8", "384_T8", "512_T8")
        )
        for rk in check_rks:
            assert by_res[rk]["loss_proto"] == 0.0
            assert by_res[rk]["loss_flicker_mask"] == 0.0
            assert by_res[rk]["loss_flicker_occ"] == 0.0
        b1s = res["b1_gpu_smoke"]
        assert b1s is not None
        assert b1s["patch_report"]["patched"] is True
        assert b1s["patch_report"]["compile_gpu_aug"] is True
        assert b1s["pref_recompiles"] == 0, f"B1 prefetcher recompiles: {b1s}"
        assert b1s["pref_dist_nonempty_batches"] >= 1
        assert b1s["pref_dist_fg_overlap_max"] == 0
        assert b1s["pref_t0_all_present"] is True
        assert b1s["unpatched_ok"] is True
        assert 0.15 <= b1s["cuda_b1_active_frac"] <= 0.80
        assert b1s["cuda_t0_intact"] is True
        assert b1s["cuda_dist_union_px"] > 0 and b1s["cuda_dist_fg_overlap_px"] == 0
    if arm_id in (G9_LOSSV2_ARM8, G9_LOSSV2_ARM9, G9_LOSSV2_ARM10, G9_LOSSV2_ARM11A, G9_LOSSV2_ARM11B, G9_LOSSV2_ARM11C, G9_LOSSV2_ARM11D, G9_LOSSV2_ARM12A):
        assert res["use_g9a6_pillar"] is True
        assert res["g9a6_routing_audit"]["phase1_normuon_leaks"] == 0
        assert res["q8_aux_seen"] is True
        assert res["checked_g9a6_params"] >= 20
        assert res["g9a6_state_boxes_clean"] is True
    if arm_id == G9_LOSSV2_ARM12A:
        assert res["schedule_name"] == GEN9_COSWSD35_SCHEDULE_NAME
        assert res["use_s17_pure_lossless"] is True and res["use_s18_pure_lossless"] is True
        assert res["use_opt_wave6"] is True
        assert res["s17_stem_gdn2_640_fast"]["patched_groupnorms"] == 17
        assert res["s17_stem_gdn2_640_fast"]["patched_hyena_640"] == 2
        assert res["s18_corr_loss_640_fast"]["patched_hyena_q3_pre_fft"] == 1
        assert res["s18_corr_loss_640_fast"]["patched_anchor_bwd_warp"] == 1
        assert res["s18_corr_loss_640_fast"]["patched_anchor_cv"] == 2
        w6 = res["opt_wave6_fused_step"]
        assert w6["zclip_patched"] is True and w6["cadamw_upgraded"] >= 1
        assert len(w6["okls_targets"]) >= 1 and w6["hybrid_overlap_patched"] is True
        assert res["opt_wave6_cg_pre_cd"]["okls_steady_captures"] == 1
        assert res["opt_wave6_cg_pre_cd"]["cadamw_cg_captures"] == 1
        assert res["opt_wave6_cg_post_cd"]["cadamw_cg_captures"] == 1
        hw = res["speed_hw_audits"]
        assert set(hw.keys()) == {"s17", "s18", "opt_wave6"}
        for rname, audit in hw.items():
            assert audit["n_kernels"] >= 2, f"Too few kernels in {rname}: {audit}"
            assert audit["max_spills"] == 0, f"Spills > 0 in {rname}: {audit}"
            assert audit["max_smem_kib"] <= 99.0, f"SMEM > 99 KiB in {rname}: {audit}"
        assert any(t.startswith("s18_q3_") for t in hw["s18"]["kernel_tags"]), f"Missing S18 Pillar 1: {hw['s18']}"
        assert any(t.startswith("s18_bwd_warp_") for t in hw["s18"]["kernel_tags"]), f"Missing S18 Pillar 2: {hw['s18']}"
        assert any(t.startswith("s18_acv_") for t in hw["s18"]["kernel_tags"]), f"Missing S18 Pillar 3: {hw['s18']}"
        assert res["eval_v3_b43_1b_smoke"] is not None
        assert res["eval_v3_b43_1b_smoke"]["eval_recompiles"] == 0
        assert res["eval_v3_b43_1b_smoke"]["cache_delta"] == 0
        assert res["eval_v35_t16_1b_smoke"] is not None
        assert res["eval_v35_t16_1b_smoke"]["eval_recompiles"] == 0
        assert res["eval_v35_t16_1b_smoke"]["cache_delta"] == 0
    if arm_id == G9_LOSSV2_ARM11A:
        assert res["use_gluon_sm103"] is True
        assert res["gluon_sm103"] == {"blocks_patched": 8, "hyena_patched": 2}
        for req_tag in ("hnd_fft64_fwd", "hnd_fft64_bwd", "nv4_dtma72k", "nv4_b3_tma40k", "nv4_tma40k"):
            assert req_tag in res["gluon_compiled_tags"], (
                f"Missing Gluon sm_103 kernel tag {req_tag!r} in {res['gluon_compiled_tags']}"
            )
    if arm_id in (G9_LOSSV2_ARM11B, G9_LOSSV2_ARM11C, G9_LOSSV2_ARM11D, G9_LOSSV2_ARM12A):
        assert res["use_gluon_sm103"] is False
        assert res["gluon_sm103"] is None
        assert res["gluon_compiled_tags"] == []
        assert res["expect_ps4x"] is (arm_id == G9_LOSSV2_ARM11C)
    if arm_id in (G9_LOSSV2_ARM11A, G9_LOSSV2_ARM11B, G9_LOSSV2_ARM11C, G9_LOSSV2_ARM11D, G9_LOSSV2_ARM12A):
        assert [8200, 2824] in res["cudnn_fp8_fwd_plan_lens"]
        assert [16392, 4872] in res["cudnn_fp8_fwd_plan_lens"]
        assert res["peak_vram_gib"] <= 76.5
    if arm_id in (G9_LOSSV2_ARM9, G9_LOSSV2_ARM10):
        assert res["init_img_size"] == 640 and res["use_hyena_640_wave10"] is True
        assert res["hyena_640_wave10"]["patched_modules"] == 2
        assert by_res["640_T8"]["loss_distractor_v2"] > 0.0
        assert [12808, 4408] in res["cudnn_fp8_fwd_plan_lens"]
        assert [12808, 4408] in res["cudnn_fp8_bwd_plan_lens"]
    if arm_id == G9_LOSSV2_ARM9:
        assert res["peak_vram_gib"] <= 65.0
    if arm_id == G9_LOSSV2_ARM10:
        assert "512_T16" in res["step_ms"] and "640_T8" in res["step_ms"]
        assert [16392, 4872] in res["cudnn_fp8_fwd_plan_lens"]
        assert [16392, 4872] in res["cudnn_fp8_bwd_plan_lens"]
        assert res["peak_vram_gib"] <= 76.5
    assert res["interleave_recompiles"] == 0, f"Steady/interleave recompiles: {res}"
    assert res["cooldown_recompiles"] == 0, f"BF16 cooldown recompiles: {res}"
    assert res["ddp_grad_stride_mismatches"] == [], f"DDP grad stride mismatches: {res['ddp_grad_stride_mismatches']}"
    assert res["hexa_max_restore_diff"] == 0.0
    assert res["hexa_triton_launches"] > 0
    assert res["eval_recompiles"] == 0
    assert res["eval_cache_delta"] == 0


@requires_cuda
def test_arm13_post_fix_gpu_smoke_cuda() -> None:
    """Post-`a077ac9` + fixed FP8 SDPA bwd (`dQ/dK/dV cos_sim >= 0.99`) live GB300 smoke for Arm 13."""
    import json

    src_aud = audit_fixed_fp8_sdpa_bwd_sources()
    if not src_aud["both_fixed"]:
        pytest.skip(f"Arm 13 requires post-a077ac9 rebase + @fp8-kernels FP8 SDPA bwd fix: {src_aud}")

    res = run_gen9_lossv2_gpu_smoke(G9_LOSSV2_ARM13, seed=42)
    print(f"\n=== GPU SMOKE TELEMETRY ({G9_LOSSV2_ARM13}) ===\n" + json.dumps(res, indent=2))
    assert res["all_finite"] is True
    assert res["require_fixed_fp8_sdpa_bwd"] is True
    gate = res["fp8_sdpa_bwd_gate"]
    assert gate is not None
    for name in ("dQ", "dK", "dV"):
        assert gate[name]["cos_sim"] >= 0.99 and 0.90 <= gate[name]["norm_ratio"] <= 1.10
    assert res["norm_counts"] == {"groupnorm_count": 16, "rmsnorm2d_count": 0}
    assert res["use_s17_pure_lossless"] is True and res["use_s18_pure_lossless"] is True
    assert res["use_gluon_sm103"] is True and res["use_opt_wave6"] is True
    assert res["gluon_sm103"] == {"blocks_patched": 8, "hyena_patched": 2}
    assert res["opt_wave6_cg_pre_cd"] == {"okls_steady_captures": 1, "cadamw_cg_captures": 1}
    assert res["opt_wave6_cg_post_cd"]["cadamw_cg_captures"] == 1
    hw = res["speed_hw_audits"]
    assert set(hw.keys()) == {"s17", "s18", "opt_wave6", "gluon_v2"}
    for rname, audit in hw.items():
        assert audit["n_kernels"] >= 2 and audit["max_spills"] == 0, f"Bad hw audit on {rname}: {audit}"
    assert hw["s17"]["max_smem_kib"] <= 99.0 and hw["s18"]["max_smem_kib"] <= 99.0
    assert hw["opt_wave6"]["max_smem_kib"] <= 99.0 and hw["gluon_v2"]["max_smem_kib"] <= 128.0
    assert any(t.startswith("s18_q3_") for t in hw["s18"]["kernel_tags"])
    assert any(t.startswith("s18_bwd_warp_") for t in hw["s18"]["kernel_tags"])
    assert any(t.startswith("s18_acv_") for t in hw["s18"]["kernel_tags"])
    for req_tag in ("hnd_fft64_fwd", "hnd_fft64_bwd", "nv4_dtma72k", "nv4_b3_tma40k"):
        assert req_tag in res["gluon_compiled_tags"], f"Missing Gluon v2 tag {req_tag!r}: {res['gluon_compiled_tags']}"
    assert res["interleave_recompiles"] == 0 and res["cooldown_recompiles"] == 0
    assert res["eval_recompiles"] == 0 and res["eval_cache_delta"] == 0
    assert res["ddp_grad_stride_mismatches"] == [] and res["hexa_max_restore_diff"] == 0.0
    assert res["eval_v3_b43_1b_smoke"]["eval_recompiles"] == 0 and res["eval_v3_b43_1b_smoke"]["cache_delta"] == 0
    assert res["eval_v35_t16_1b_smoke"]["eval_recompiles"] == 0 and res["eval_v35_t16_1b_smoke"]["cache_delta"] == 0
