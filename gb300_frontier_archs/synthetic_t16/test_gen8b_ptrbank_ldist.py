"""Tests for Track 2 Gen 8B Pillar-2 (`#422`): `PtrBank-W8 + L_dist + S14 Q1/L2` Runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from gb300_frontier_archs.synthetic_t16 import gen8b_ptrbank_ldist_runner as runner


def test_ptrbank_ldist_cpu_readiness_audit_and_hygiene() -> None:
    """Zero-GPU comprehensive audit across both `ptrbank_q1` and `ptrbank_l2` arms + `L_dist` + hygiene."""
    rep = runner.run_ptrbank_ldist_readiness_audit("all")
    txt = json.dumps(rep)
    roundtrip = json.loads(txt)
    assert roundtrip["zero_leakage_verified"] is True
    assert roundtrip["hygiene_clean"] is True
    assert roundtrip["anchor_json_present"] is True

    sib = roundtrip["sibling_coverage"]
    assert sib["n_total"] >= 2000
    assert sib["coverage_pct"] >= 75.0

    ld = roundtrip["ldist_cpu_check"]
    assert ld["t0_max_grad"] == 0.0
    assert ld["r2_halo_max_grad"] == 0.0
    assert ld["far_sibling_min_grad"] > 0.0
    assert ld["loss"] > 0.0

    q1 = roundtrip["arms"][runner.G8B_PTR_Q1_NAME]
    assert q1["n_tier1_matrices"] == 48
    assert abs(float(q1["zero1_8gpu_imbalance"]) - 1.0) < 1e-6
    assert q1["norm_counts"] == {"groupnorm_count": 16, "rmsnorm2d_count": 0}
    assert q1["wave6_nvfp4_mlp_count"] == 7
    assert q1["q1_active_block_indices"] == [1, 2, 3, 4, 5, 6]
    assert q1["mf_bank_out_dim"] == 160
    assert q1["ptr_distractor_mfbank_wave8"]["patched_native_ptr_banks"] == 1
    assert q1["ptr_distractor_mfbank_wave8"]["added_params"] == 0
    assert q1["mfbank_corr_q2_wave7"]["patched_mf_bank"] == 0
    assert q1["mfbank_corr_q2_wave7"]["patched_anchor_cv"] == 2
    assert q1["mfbank_corr_q2_wave7"]["patched_adj_corr"] == 2
    assert q1["mfbank_corr_q2_wave7"]["patched_mid_corr_v3"] == 1
    assert q1["ps4x_sobel_wave8"]["patched_ps4x_modules"] == 1
    assert q1["trunk_cudagraph_wrappers"] == 0
    assert q1["param_ids_preserved"] is True
    assert q1["unpatch_clean"] is True

    l2 = roundtrip["arms"][runner.G8B_PTR_L2_NAME]
    assert l2["q1_active_block_indices"] == []
    assert l2["n_tier1_matrices"] == 48
    assert l2["ptr_distractor_mfbank_wave8"]["patched_native_ptr_banks"] == 1

    # Verify `--arm all` is strictly blocked for full 180s GPU runs (1 arm per gpu_lock.sh hold!)
    with pytest.raises(ValueError, match="Strictly 1 arm per gpu_lock.sh hold"):
        runner.main(["--arm", "all", "--budget-s", "180"])

    # Verify `_build_ptrbank_train_prefetcher` constructs cleanly & emits real `distractor_mask` on CPU!
    pref = runner._build_ptrbank_train_prefetcher(
        runner.DEFAULT_TRAIN_MANIFEST,
        batch_size=2,
        device=torch.device("cpu"),
        seed=42,
        augment=False,
        load_siblings=True,
    )
    try:
        batch = pref.next_batch()
        assert batch.distractor_mask is not None
        assert tuple(batch.distractor_mask.shape) == tuple(batch.target_masks.shape)
    finally:
        pref.close()


def test_ptrbank_comparison_helper_against_committed_g8a_arm1() -> None:
    """Zero-GPU check that `build_comparison_vs_g8a_arm1` parses committed `01438af` JSON cleanly."""
    assert runner.DEFAULT_G8A_ANCHOR_JSON.exists()
    ref = json.loads(Path(runner.DEFAULT_G8A_ANCHOR_JSON).read_text())
    cmp = runner.build_comparison_vs_g8a_arm1(ref)
    assert cmp is not None
    assert cmp["anchor_arm"] == "g8a_arm1_l8_d2048_s14_t16"
    for k in (
        "total_steps",
        "pri_hmm_JF",
        "pri_composed_JF",
        "cust_raw_macro26",
        "cust_raw_m24",
        "cust_composed_macro26",
        "cust_composed_m24",
        "t16_live_hmm_JF",
        "dancetrack_composed",
        "mosev2_composed",
    ):
        assert cmp[k] is not None and abs(float(cmp[k]["delta"])) < 1e-6, f"Self-delta failed on {k}: {cmp[k]}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 smoke")
def test_ptrbank_ldist_s14_q1_gb300_full_lifecycle_smoke() -> None:
    """Full GB300 lifecycle smoke on `g8b_ptrbank_ldist_s14_q1_t16` (256/384/512 T=8&T=16 + L_dist + CD + odd eval)."""
    rep = runner.run_ptrbank_ldist_gpu_smoke(runner.G8B_PTR_Q1_NAME)
    print("\n[Gen8B PtrBank-W8 + L_dist + S14 Q1 Smoke]", json.dumps(
        {
            "stage_median_ms": rep["stage_median_ms"],
            "peak_vram_gib": rep["peak_vram_gib"],
            "ldist_mean_loss": rep["ldist_mean_loss"],
            "interleave_recompiles": rep["interleave_recompiles"],
            "cooldown_recompiles": rep["cooldown_recompiles"],
            "eval_recompiles": rep["eval_recompiles"],
            "eval_cache_delta": rep["eval_cache_delta"],
            "ptr_grid_cache_len": rep["ptr_grid_cache_len"],
        }
    ))

    assert rep["all_finite"] is True
    assert rep["ptr_grads_verified"] is True
    assert rep["ldist_nonzero"] is True
    assert rep["trunk_cudagraph_wrappers"] == 0
    assert rep["ddp_grad_stride_mismatches"] == []
    assert rep["interleave_recompiles"] == 0
    assert rep["cooldown_recompiles"] == 0
    assert rep["q1_active_after_cooldown"] == []
    assert rep["eval_recompiles"] == 0
    assert rep["eval_cache_delta"] == 0
    assert rep["ptr_grid_cache_len"] == 0
    assert rep["eval_shapes_ok"] is True

    assert len(rep["ring_reset_log"]) == 2
    for ev in rep["ring_reset_log"]:
        assert ev == {"wave6_mlp_rings_reset": 7, "wave7_qkv_rings_reset": 6}

    cd = rep["cooldown_info"]
    assert cd["fp8_toggled"] == 48
    assert cd["nvfp4_toggled"] == 7
    assert cd["wave7_q1_qkv_toggled"] == 6
    assert cd["cudnn_fp8_sdpa_toggled"] == 4
    assert cd["okls_refreshed"] == 3

    assert rep["cudnn_fp8_fwd_plan_lens"] == [[8200, 2824], [16392, 4872]]
    assert rep["cudnn_fp8_bwd_plan_lens"] == [[8200, 2824], [16392, 4872]]

    s14 = rep["s14_info"]
    assert s14["ptr_distractor_mfbank_wave8"]["patched_native_ptr_banks"] == 1
    assert s14["ptr_distractor_mfbank_wave8"]["added_params"] == 0
    assert s14["mfbank_corr_q2_wave7"]["patched_mf_bank"] == 0
    assert s14["mfbank_corr_q2_wave7"]["compiled_corr_in_mods"] == 2
    assert s14["ps4x_sobel_wave8"]["patched_ps4x_modules"] == 1
