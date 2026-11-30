"""Comprehensive unit, dry-run, causality, & GB300 smoke tests for `g9_arm8_chimera_2tap_l12_1536` (`#740`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from gb300_frontier_archs.gen9_frontier.g9_arm8_chimera_2tap_l12_1536_runner import (
    G9_ARM8_2TAP_L12_NAME,
    L12_EXPECTED_POST_MID_GDN2_IDX,
    L12_EXPECTED_Q1V2_ACTIVE_BLOCKS,
    L12_LAYER_PATTERN,
    build_g9_arm8_2tap_l12_stack,
    get_g9_arm8_2tap_l12_spec,
    run_g9_arm8_2tap_l12_dry_run_audit,
    run_g9_arm8_2tap_l12_gpu_smoke,
)


def test_g9_arm8_2tap_l12_static_hygiene_and_spec_invariants() -> None:
    runner_path = (
        Path(__file__).resolve().parent.parent
        / "gen9_frontier"
        / "g9_arm8_chimera_2tap_l12_1536_runner.py"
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

    spec = get_g9_arm8_2tap_l12_spec()
    assert spec.name == G9_ARM8_2TAP_L12_NAME
    assert spec.preset == "corrgdn2_l12_1536_asym_mfbank_ps4x_2048"
    assert spec.n_layers == 12
    assert spec.expected_tier1 == 72
    assert spec.expected_gn == 17
    assert spec.expected_nvfp4_mlps == 11
    assert spec.expected_h == 3 and spec.expected_g == 3 and spec.expected_a == 6
    assert spec.layer_pattern == L12_LAYER_PATTERN
    assert spec.use_s16_decoder is True
    assert spec.use_g9_s3_okls is True
    assert spec.use_gluon_sm103 is False
    assert spec.expect_ps4x is False
    assert spec.occ_brier_weight == 0.0
    assert spec.proto_loss_weight == 0.0
    assert spec.flicker_mask_weight == 0.0
    assert spec.flicker_occ_weight == 0.0
    assert spec.occ_pos_weight == pytest.approx(0.75)
    assert spec.base_empty_max_logit_weight == pytest.approx(0.30)
    assert spec.empty_logit_cooldown_floor is None
    assert spec.use_b1_longstride_aug is True
    assert spec.b1_longstride_prob == pytest.approx(0.40)
    assert spec.use_g9a6_pillar is True
    assert spec.g9a6_enable_q8_triton is True
    assert spec.g9a6_enable_gdn_freeze is True
    assert spec.g9a6_enable_stride_motion is True
    assert spec.q8_aux_weight == pytest.approx(0.15)
    assert spec.q8_dist_weight == pytest.approx(0.10)
    mk = dict(spec.model_kwargs)
    assert mk["use_pixelshuffle_4x"] is False
    assert mk["use_s2_convex_up"] is True
    assert mk["use_sobel_boundary"] is True
    assert mk["use_ptr_dist_bank"] is True
    assert mk["ptr_dist_k_fg"] == 4 and mk["ptr_dist_k_neg"] == 4


def test_g9_arm8_2tap_l12_zero_gpu_dry_run_readiness_audit() -> None:
    rep = run_g9_arm8_2tap_l12_dry_run_audit()
    assert rep["arm"] == G9_ARM8_2TAP_L12_NAME
    assert rep["d_model"] == 1536
    assert rep["n_layers"] == 12
    assert rep["d_ff"] == 7424
    assert tuple(rep["layer_pattern"]) == L12_LAYER_PATTERN
    assert rep["mid_requery_idx"] == 5
    assert rep["gdn_freeze_block_idx"] == L12_EXPECTED_POST_MID_GDN2_IDX == 9
    assert 394.0 <= float(rep["params_m"]) <= 400.0
    assert rep["n_tier1_matrices"] == 72
    assert float(rep["zero1_8gpu_imbalance"]) == pytest.approx(1.0, abs=1e-6)
    assert rep["norm_counts"]["groupnorm_count"] == 17
    assert rep["norm_counts"]["rmsnorm2d_count"] == 0
    assert rep["fp8_info"]["converted"] == 72
    assert rep["native_nvfp4_mlp"]["enabled"] == 11
    assert rep["gen9_q1_v2"]["blocks_patched"] == 12
    assert rep["s15b_fp8_sdpa"]["patched"] == 6
    assert rep["gen9_decoder_2tap_ic2_fast"]["patched_fpn_decoder"] == 1
    assert rep["gen9_decoder_2tap_ic2_fast"]["patched_convnext_s2"] == 2
    assert rep["gen9_decoder_2tap_ic2_fast"]["patched_sobel_up2x"] == 1
    assert rep["s17_stem_gdn2_640_fast"]["patched_conv_gn_act"] == 10
    assert rep["s17_stem_gdn2_640_fast"]["patched_convnext_gn"] == 7
    assert rep["s17_stem_gdn2_640_fast"]["patched_groupnorms"] == 17
    assert rep["s17_stem_gdn2_640_fast"]["patched_hyena_640"] == 3
    assert rep["g9a6_routing"]["phase1_normuon_leaks"] == 0
    assert rep["use_gluon_sm103"] is False
    assert rep["zero_leakage_verified"] is True
    assert rep["param_ids_preserved"] is True
    assert rep["unpatch_clean"] is True
    assert rep["hygiene_clean"] is True
    assert rep["arm11b_anchor_present"] is True
    assert rep["arm8_anchor_present"] is True


def test_g9_arm8_2tap_l12_cpu_stack_post_mid_freeze_wiring() -> None:
    """Verify full CPU stack wires post-mid `GDN2` freeze strictly onto `blocks[9]` (leaving `blocks[1, 5]` untouched)."""
    stack = build_g9_arm8_2tap_l12_stack(
        total_steps=40,
        device="cpu",
        seed=42,
        fp8_enabled=True,
        compile_regions=False,
    )
    raw_model = stack["raw_model"]
    assert stack["compliance"]["n_tier1_matrices"] == 72
    assert float(stack["compliance"]["zero1_8gpu_imbalance"]) == pytest.approx(1.0, abs=1e-6)
    assert stack["norm_counts"]["groupnorm_count"] == 17
    assert stack["norm_counts"]["rmsnorm2d_count"] == 0
    assert stack["stack_info"]["g9a6_routing_audit"]["phase1_normuon_leaks"] == 0
    assert stack["stack_info"]["g9a6_runtime_hooks"]["gdn_block_idx"] == 9

    # Only blocks[9] carries the freeze gate reference & state box; blocks[1] and blocks[5] remain standard GDN2!
    assert "_g9a6_freeze_gate_ref" not in raw_model.blocks[1].mixer.__dict__
    assert "_g9a6_freeze_gate_ref" not in raw_model.blocks[5].mixer.__dict__
    assert "_g9a6_freeze_gate_ref" in raw_model.blocks[9].mixer.__dict__
    assert "_g9a6_freeze_state_box" in raw_model.blocks[9].mixer.__dict__
    assert getattr(raw_model.blocks[9].mixer, "_orig_g9a6_forward_from_qkv", None) is not None

    # Verify all 17 nn.GroupNorm modules & all 3 HyenaND3D blocks carry S17 pure-lossless patches!
    s17_gn = sum(1 for m in raw_model.modules() if getattr(m, "_s17_gn_patched", False))
    s17_hyena = sum(1 for m in raw_model.modules() if getattr(m, "_s17_hyena_640_patched", False))
    assert s17_gn == 17
    assert s17_hyena == 3

    # Verify multi-stage calibration step calculation signature & ordering
    from gb300_frontier_archs.synthetic_t16.curriculum import compute_calibrated_steps_multistage

    n_st, b_ms = compute_calibrated_steps_multistage(
        180.0,
        {(256, 8): 140.0, (384, 8): 155.0, (512, 8): 168.0, (512, 16): 225.0},
        stack["curriculum"],
        sprint_dense_cooldown_frac=0.0,
    )
    assert n_st > 900 and 150.0 < b_ms < 200.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 smoke")
def test_g9_arm8_2tap_l12_gb300_gpu_smoke() -> None:
    rep = run_g9_arm8_2tap_l12_gpu_smoke(seed=42)
    assert rep["all_finite"] is True
    assert rep["n_tier1_matrices"] == 72
    assert float(rep["zero1_8gpu_imbalance"]) == pytest.approx(1.0, abs=1e-6)
    assert rep["norm_counts"]["groupnorm_count"] == 17
    assert rep["norm_counts"]["rmsnorm2d_count"] == 0
    assert rep["trunk_cudagraph_wrappers"] == 0
    assert [tuple(x) for x in rep["q1_v2_active_blocks"]] == list(L12_EXPECTED_Q1V2_ACTIVE_BLOCKS)
    assert rep["gdn_freeze_block_idx"] == 9
    assert rep["g9a6_routing_audit"]["phase1_normuon_leaks"] == 0
    assert rep["q8_aux_seen"] is True
    assert rep["checked_g9a6_params"] > 0
    assert rep["g9a6_state_boxes_clean"] is True
    assert rep["s17_hw_audit"]["max_spills"] == 0
    assert float(rep["s17_hw_audit"]["max_smem_kib"]) <= 99.0
    assert rep["interleave_recompiles"] == 0
    assert rep["cooldown_recompiles"] == 0
    assert rep["eval_recompiles"] == 0
    assert rep["eval_cache_delta"] == 0
    assert rep["b1_pref_recompiles"] == 0
    assert rep["hexa_max_restore_diff"] == 0.0
    assert rep["ddp_grad_stride_mismatches"] == []
    assert rep["cooldown_info"]["fp8_linears_toggled"] == 72
    assert rep["cooldown_info"]["native_nvfp4_toggled"] == 21  # 11 NVFP4 MLPs [0..10] + 10 QKV blocks [1..10]
    assert rep["cooldown_info"]["s15_fp8_sdpa_toggled"] == 6
    assert rep["eval_v3_b43_1b_smoke"]["eval_recompiles"] == 0
    assert rep["eval_v3_b43_1b_smoke"]["cache_delta"] == 0
    assert rep["eval_v35_t16_1b_smoke"]["eval_recompiles"] == 0
    assert rep["eval_v35_t16_1b_smoke"]["cache_delta"] == 0
