"""Comprehensive unit, dry-run, composition, & GB300 smoke tests for `g9_arm9_chimera_s18_gluon_v2_unhold` (`#752`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from gb300_frontier_archs.gen9_frontier.g9_arm9_chimera_s18_gluon_v2_unhold_runner import (
    ARM8_BASELINE_512_T8_MS,
    ARM8_EXPECTED_POST_MID_GDN2_IDX,
    ARM8_EXPECTED_Q1V2_ACTIVE_BLOCKS,
    G9_ARM9_UNHOLD_NAME,
    build_g9_arm9_unhold_stack,
    get_g9_arm9_unhold_spec,
    run_g9_arm9_unhold_dry_run_audit,
    run_g9_arm9_unhold_gpu_smoke,
)
from gb300_frontier_archs.synthetic_t16.curriculum import compute_calibrated_steps_multistage
from gb300_frontier_archs.transfer_ablations.gen9_lossv2_hexa_ab_runner import (
    G9_LOSSV2_ARM8,
    GEN9_LOSSV2_SPECS,
)
from gb300_speedup_lab.loss_corr.s18_corr_loss_640_fast import unpatch_s18_corr_loss_640_fast


def test_g9_arm9_unhold_static_hygiene_and_arm8_recipe_lock() -> None:
    runner_path = (
        Path(__file__).resolve().parent.parent
        / "gen9_frontier"
        / "g9_arm9_chimera_s18_gluon_v2_unhold_runner.py"
    )
    src = runner_path.read_text(encoding="utf-8")
    forbidden = (
        ".amax(",
        "QuACK",
        "/home/catid/second",
        "torch.save(",
        "TrunkCUDAGraph",
        "YaadCUDAGraph",
        "RMSNorm2D",
    )
    hits: list[str] = []
    for lineno, line in enumerate(src.splitlines(), start=1):
        for tok in forbidden:
            if tok in line and f'"{tok}"' not in line and f"'{tok}'" not in line:
                hits.append(f"{runner_path.name}:{lineno}:{tok}")
    assert not hits, f"Forbidden tokens found in runner: {hits}"

    spec = get_g9_arm9_unhold_spec()
    arm8 = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM8]
    assert spec.name == G9_ARM9_UNHOLD_NAME
    # Strict 1:1 Arm 8 recipe lock (ZERO confounders!)
    for fld in (
        "preset",
        "n_layers",
        "expected_tier1",
        "expected_gn",
        "expected_nvfp4_mlps",
        "expected_h",
        "expected_g",
        "expected_a",
        "layer_pattern",
        "expected_mf_out_dim",
        "nvfp4_qkv_skip_kinds",
        "nvfp4_min_m",
        "use_s16_decoder",
        "use_g9_s3_okls",
        "ldist_stage1_end",
        "ldist_peak_weight",
        "ldist_cooldown_floor",
        "proto_loss_weight",
        "flicker_mask_weight",
        "flicker_occ_weight",
        "hexa_preset",
        "aug_cooldown_frac",
        "aug_cooldown_end_frac",
        "lr",
        "attn_wd",
        "mlp_lr",
        "mlp_wd",
        "aux_conv_lr",
        "aux_conv_wd",
        "aux_lr",
        "embed_wd",
        "init_img_size",
        "curriculum_name",
        "schedule_name",
        "occ_brier_weight",
        "occ_pos_weight",
        "base_empty_max_logit_weight",
        "empty_logit_cooldown_floor",
        "use_b1_longstride_aug",
        "b1_mode",
        "b1_longstride_prob",
        "use_g9a6_pillar",
        "g9a6_enable_q8_triton",
        "g9a6_enable_gdn_freeze",
        "g9a6_enable_stride_motion",
        "q8_aux_weight",
        "q8_dist_weight",
        "expect_ps4x",
    ):
        assert getattr(spec, fld) == getattr(arm8, fld), f"Arm 8 drift on {fld}: {getattr(spec, fld)} != {getattr(arm8, fld)}"
    assert spec.empty_logit_cooldown_floor is None
    assert spec.base_empty_max_logit_weight == pytest.approx(0.30)


def test_g9_arm9_unhold_zero_gpu_dry_run_readiness_audit() -> None:
    rep = run_g9_arm9_unhold_dry_run_audit()
    assert rep["arm"] == G9_ARM9_UNHOLD_NAME
    assert rep["d_model"] == 2048 and rep["n_layers"] == 8 and rep["d_ff"] == 7680
    assert rep["gdn_freeze_block_idx"] == ARM8_EXPECTED_POST_MID_GDN2_IDX == 5
    assert 395.0 <= float(rep["params_m"]) <= 400.0
    assert rep["n_tier1_matrices"] == 48
    assert float(rep["zero1_8gpu_imbalance"]) == pytest.approx(1.0, abs=1e-6)
    assert rep["norm_counts"]["groupnorm_count"] == 16
    assert rep["norm_counts"]["rmsnorm2d_count"] == 0
    assert rep["fp8_info"]["converted"] == 48
    assert rep["native_nvfp4_mlp"]["enabled"] == 7
    assert rep["gen9_q1_v2"]["blocks_patched"] == 8
    assert rep["s15b_fp8_sdpa"]["patched"] == 4
    assert rep["s17_stem_gdn2_640_fast"]["patched_conv_gn_act"] == 10
    assert rep["s17_stem_gdn2_640_fast"]["patched_convnext_gn"] == 6
    assert rep["s17_stem_gdn2_640_fast"]["patched_groupnorms"] == 16
    assert rep["s17_stem_gdn2_640_fast"]["patched_hyena_640"] == 2
    assert rep["s18_corr_loss_640_fast"]["eligible_hyena_modules"] == 2
    assert rep["s18_corr_loss_640_fast"]["patched_anchor_cv"] == 2
    assert rep["gluon_sm103"]["blocks_patched"] == 8
    assert rep["gluon_sm103"]["hyena_patched"] == 2
    assert rep["g9a6_routing"]["phase1_normuon_leaks"] == 0
    assert rep["empty_logit_cooldown_floor"] is None
    assert rep["zero_leakage_verified"] is True
    assert rep["param_ids_preserved"] is True
    assert rep["unpatch_clean"] is True
    assert rep["hygiene_clean"] is True
    assert rep["arm8_anchor_present"] is True


def test_g9_arm9_unhold_cpu_stack_s17_s18_gluon_composition() -> None:
    """Verify full CPU stack composes `S17 + S18 + 79a303c Gluon v2 + g9a_6` cleanly & unpatches module hooks."""
    stack = build_g9_arm9_unhold_stack(
        total_steps=40,
        device="cpu",
        seed=42,
        fp8_enabled=True,
        compile_regions=False,
    )
    raw_model = stack["raw_model"]
    try:
        assert stack["compliance"]["n_tier1_matrices"] == 48
        assert float(stack["compliance"]["zero1_8gpu_imbalance"]) == pytest.approx(1.0, abs=1e-6)
        assert stack["norm_counts"]["groupnorm_count"] == 16
        assert stack["norm_counts"]["rmsnorm2d_count"] == 0
        assert stack["stack_info"]["g9a6_routing_audit"]["phase1_normuon_leaks"] == 0
        assert stack["stack_info"]["g9a6_runtime_hooks"]["gdn_block_idx"] == 5

        s17_gn = sum(1 for m in raw_model.modules() if getattr(m, "_s17_gn_patched", False))
        s17_h = sum(1 for m in raw_model.modules() if getattr(m, "_s17_hyena_640_patched", False))
        s18_acv = sum(1 for m in raw_model.modules() if getattr(m, "_s18_acv_patched", False))
        gl_blk = sum(1 for m in raw_model.modules() if getattr(m, "_gluon_sm103_blk_patched", False))
        gl_h = sum(1 for m in raw_model.modules() if getattr(m, "_gluon_sm103_hyena_patched", False))
        assert s17_gn == 16 and s17_h == 2
        assert s18_acv == 2
        assert gl_blk == 8 and gl_h == 2

        n_st, b_ms = compute_calibrated_steps_multistage(
            180.0,
            {(256, 8): 118.0, (384, 8): 130.0, (512, 8): 142.0, (512, 16): 186.0},
            stack["curriculum"],
            sprint_dense_cooldown_frac=0.0,
        )
        assert n_st > 1200 and 120.0 < b_ms < 160.0
    finally:
        unpatch_s18_corr_loss_640_fast(raw_model, restore_module_hooks=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 smoke")
def test_g9_arm9_unhold_gb300_gpu_smoke() -> None:
    rep = run_g9_arm9_unhold_gpu_smoke(seed=42)
    assert rep["all_finite"] is True
    assert rep["n_tier1_matrices"] == 48
    assert float(rep["zero1_8gpu_imbalance"]) == pytest.approx(1.0, abs=1e-6)
    assert rep["norm_counts"]["groupnorm_count"] == 16
    assert rep["norm_counts"]["rmsnorm2d_count"] == 0
    assert rep["trunk_cudagraph_wrappers"] == 0
    assert [tuple(x) for x in rep["q1_v2_active_blocks"]] == list(ARM8_EXPECTED_Q1V2_ACTIVE_BLOCKS)
    assert rep["gdn_freeze_block_idx"] == 5
    assert rep["g9a6_routing_audit"]["phase1_normuon_leaks"] == 0
    assert rep["q8_aux_seen"] is True
    assert rep["checked_g9a6_params"] > 0
    assert rep["g9a6_state_boxes_clean"] is True
    for reg_name, max_kib in (("s17", 99.0), ("s18", 99.0), ("gluon_v2", 128.0)):
        hw = rep["speed_hw_audits"][reg_name]
        assert hw["n_kernels"] > 0
        assert hw["max_spills"] == 0
        assert float(hw["max_smem_kib"]) <= max_kib
    assert float(rep["step_ms"]["512_T8"]) < ARM8_BASELINE_512_T8_MS
    assert rep["interleave_recompiles"] == 0
    assert rep["cooldown_recompiles"] == 0
    assert rep["eval_recompiles"] == 0
    assert rep["eval_cache_delta"] == 0
    assert rep["b1_pref_recompiles"] == 0
    assert rep["hexa_max_restore_diff"] == 0.0
    assert rep["ddp_grad_stride_mismatches"] == []
    assert rep["cooldown_info"]["fp8_linears_toggled"] == 48
    assert rep["cooldown_info"]["native_nvfp4_toggled"] == 13  # 7 NVFP4 MLPs [0..6] + 6 QKV blocks [1..6]
    assert rep["cooldown_info"]["s15_fp8_sdpa_toggled"] == 4
    assert rep["eval_v3_b43_1b_smoke"]["eval_recompiles"] == 0
    assert rep["eval_v3_b43_1b_smoke"]["cache_delta"] == 0
    assert rep["eval_v35_t16_1b_smoke"]["eval_recompiles"] == 0
    assert rep["eval_v35_t16_1b_smoke"]["cache_delta"] == 0
