"""CPU & GB300 GPU verification suite for `g9_arm6_chimera_plus_ringproto_runner.py` (`#655` Item #3)."""

from __future__ import annotations

import pytest
import torch

from gb300_frontier_archs.gen9_frontier.g9_arm6_chimera_plus_ringproto_runner import (
    G9_ARM6_NAME,
    get_g9_arm6_spec,
    run_g9_arm6_dry_run_audit,
    run_g9_arm6_gpu_smoke,
)
from gb300_frontier_archs.transfer_ablations.gen9_lossv2_hexa_ab_runner import (
    G9_LOSSV2_ARM8,
    GEN9_LOSSV2_SPECS,
)


def test_g9_arm6_spec_is_exact_1var_delta_over_arm8_chimera_cpu() -> None:
    """Prove `g9_arm6` differs from `44.20%` Chimera `Arm 8` strictly in `expected_gn=17` (+1 `ring_proto_s4`)."""
    arm8 = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM8]
    arm6 = get_g9_arm6_spec()
    assert arm6.name == G9_ARM6_NAME
    assert arm6.preset == arm8.preset
    assert arm6.expected_gn == 17 and arm8.expected_gn == 16
    assert arm6.expected_tier1 == arm8.expected_tier1 == 48
    assert arm6.use_s16_decoder is True
    assert arm6.use_g9_s3_okls is True
    assert arm6.use_b1_longstride_aug is True
    assert arm6.b1_longstride_prob == pytest.approx(0.40)
    assert arm6.b1_compile_gpu_aug is True
    assert arm6.use_g9a6_pillar is True
    assert arm6.g9a6_enable_q8_triton is True
    assert arm6.g9a6_enable_gdn_freeze is True
    assert arm6.g9a6_enable_stride_motion is True
    assert arm6.q8_aux_weight == pytest.approx(0.15)
    assert arm6.q8_dist_weight == pytest.approx(0.10)
    assert arm6.occ_brier_weight == 0.0
    assert arm6.proto_loss_weight == 0.0
    assert arm6.flicker_mask_weight == 0.0
    assert arm6.flicker_occ_weight == 0.0
    assert arm6.lr == arm8.lr and arm6.attn_wd == arm8.attn_wd
    assert arm6.mlp_lr == arm8.mlp_lr and arm6.mlp_wd == arm8.mlp_wd
    assert arm6.aux_conv_lr == arm8.aux_conv_lr and arm6.aux_conv_wd == arm8.aux_conv_wd


def test_g9_arm6_dry_run_audit_cpu() -> None:
    """Verify full zero-GPU compliance: `17/17` orig GN, `+10,690` params, `0` Phase-1 leaks, `1.0000x` ZeRO-1."""
    rep = run_g9_arm6_dry_run_audit()
    assert rep["arm"] == G9_ARM6_NAME
    assert rep["n_tier1_matrices"] == 48
    assert rep["zero1_8gpu_imbalance"] == pytest.approx(1.0, abs=1e-6)
    assert rep["norm_counts"] == {"groupnorm_count": 17, "rmsnorm2d_count": 0}
    assert rep["g9a6_routing"]["phase1_normuon_leaks"] == 0
    assert rep["g9a7_routing"]["phase1_normuon_leaks"] == 0
    assert rep["g9a7_patch"]["added_params"] == 10690
    assert rep["ring_gn_fused_gn_gelu"] is True
    assert rep["ring_coarse_loss_cpu_check"] > 0.0
    assert rep["trunk_cudagraph_wrappers"] == 0
    assert rep["param_ids_preserved"] is True
    assert rep["unpatch_clean"] is True
    assert rep["zero_leakage_verified"] is True
    assert rep["hygiene_clean"] is True
    assert rep["arm8_anchor_present"] is True
    assert rep["arm5_s8win_v2_anchor_present"] is True
    assert rep["b1_cpu_check"]["t0_intact"] is True
    assert rep["b1_cpu_check"]["dist_fg_overlap_px"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 smoke test")
def test_g9_arm6_gpu_smoke() -> None:
    """Verify GB300 E2E smoke: `0` steady/CD/eval/B1 recompiles, `0` DDP mismatches, non-zero RingProto grads."""
    rep = run_g9_arm6_gpu_smoke(seed=42)
    print(
        f"\n[g9_arm6 smoke] params={rep['params_m']}M step_ms={rep['step_ms']} "
        f"vram={rep['peak_vram_gib']}G recomp={rep['interleave_recompiles']}/{rep['cooldown_recompiles']}/"
        f"{rep['eval_recompiles']}/{rep['eval_cache_delta']}/b1={rep['b1_pref_recompiles']} "
        f"ring_grads={rep['ring_nonzero_grad_params']}/{rep['checked_ring_params']} "
        f"ring_scalars={rep['g9a7_learned_scalars']} loss_terms={rep['loss_terms_verified']}"
    )
    assert rep["all_finite"] is True
    assert rep["norm_counts"] == {"groupnorm_count": 17, "rmsnorm2d_count": 0}
    assert rep["g9a6_routing_audit"]["phase1_normuon_leaks"] == 0
    assert rep["g9a7_routing_audit"]["phase1_normuon_leaks"] == 0
    assert rep["g9a7_ring_proto"]["ring_gn_fused_gn_gelu"] is True
    assert rep["q8_aux_seen"] is True
    assert rep["ring_coarse_seen"] is True
    assert rep["loss_terms_verified"].get("loss_ring_coarse", 0.0) > 0.0
    assert rep["checked_g9a6_params"] > 0
    assert rep["checked_ring_params"] > 0
    assert rep["ring_nonzero_grad_params"] == rep["checked_ring_params"]
    assert abs(rep["g9a7_learned_scalars"]["ring_proto_s4"]["gamma_ring"]) > 0.0
    assert rep["interleave_recompiles"] == 0
    assert rep["cooldown_recompiles"] == 0
    assert rep["eval_recompiles"] == 0
    assert rep["eval_cache_delta"] == 0
    assert rep["b1_pref_recompiles"] == 0
    assert rep["b1_unpatched_ok"] is True
    assert rep["ddp_grad_stride_mismatches"] == []
    assert rep["hexa_max_restore_diff"] == 0.0
    assert rep["g9a6_state_boxes_clean"] is True
