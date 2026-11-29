"""Unit, parity, hygiene, and GB300 smoke tests for Gen 8B All-Pillars (Arm 4) & Preset #90 (Arm 5)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from gb300_frontier_archs.gen8a_frontier.gen8b_flagship_p90_runner import (
    DEFAULT_G8B_ARM3_ANCHOR_JSON,
    G8B_ARM4_ALL_PILLARS,
    G8B_ARM5_PRESET90,
    GEN8B_FLAGSHIP_SPECS,
    _build_flagship_r14_prefetcher,
    build_comparison_vs_g8b_arm3,
    main as runner_main,
    resolve_flagship_arm_name,
    run_flagship_dry_run_audit,
    run_flagship_gpu_smoke,
)
from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import (
    G8B_ARM3_R14_H6500,
    GEN8B_ARM_SPECS,
)
from gb300_frontier_archs.synthetic_t16.curriculum import HORIZON_PRESETS, SyntheticT16BatchAdapter
from gb300_frontier_archs.transfer_ablations.recipes import DEFAULT_TRAIN_MANIFEST
from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
    patch_vos_loss_q4_wave7,
    unpatch_vos_loss_q4_wave7,
)
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import apply_annealed_loss_scalars


_RUNNER_PATH = (
    Path(__file__).resolve().parent.parent
    / "gen8a_frontier"
    / "gen8b_flagship_p90_runner.py"
)


def test_flagship_static_hygiene_and_spec_parity() -> None:
    src = _RUNNER_PATH.read_text()
    forbidden = (
        ".amax(",
        "QuACK",
        "/home/catid/second",
        "torch.save(",
        "TrunkCUDAGraph",
        "YaadCUDAGraph",
        "RMSNorm2D",
    )
    for tok in forbidden:
        # Allow string literals inside the runner's own hygiene check list only
        occurrences = [ln for ln in src.splitlines() if tok in ln and f'"{tok}"' not in ln and f"'{tok}'" not in ln]
        assert not occurrences, f"Forbidden token {tok!r} in runner: {occurrences}"

    # Verify exact 1:1 R14 + 6500st Horizon-Law WD parity against committed g8b_arm3
    arm3 = GEN8B_ARM_SPECS[G8B_ARM3_R14_H6500]
    arm4 = GEN8B_FLAGSHIP_SPECS[G8B_ARM4_ALL_PILLARS]
    arm5 = GEN8B_FLAGSHIP_SPECS[G8B_ARM5_PRESET90]

    for sp in (arm4, arm5):
        assert sp.scale_jitter_prob == arm3.scale_jitter_prob == 0.25
        assert sp.scale_jitter_range == arm3.scale_jitter_range == (0.70, 1.65)
        assert sp.zoom_out_mean_pad == arm3.zoom_out_mean_pad is True
        assert sp.lr == arm3.lr == 0.030
        assert sp.attn_wd == arm3.attn_wd == 0.0052
        assert sp.mlp_lr == arm3.mlp_lr == 1.05e-3
        assert sp.mlp_wd == arm3.mlp_wd == 0.019
        assert sp.aux_conv_lr == arm3.aux_conv_lr == 1.0e-3
        assert sp.aux_conv_wd == arm3.aux_conv_wd == 0.0130
        assert sp.aux_lr == arm3.aux_lr == 1.10e-3
        assert sp.embed_wd == arm3.embed_wd == 0.026

    # Arm 4: All-Pillars (2H:2G:4A + PtrBank-W8 + L_dist=0.20 + siblings)
    assert arm4.layer_pattern == ("H", "G", "A", "A", "H", "G", "A", "A")
    assert arm4.use_ptrbank_w8 is True
    assert arm4.distractor_loss_weight == 0.20
    assert arm4.load_siblings is True
    assert arm4.expected_mf_out_dim == 160

    # Arm 5: Preset #90 (2H:0G:6A + MFBank + L_dist=0.0)
    assert arm5.layer_pattern == ("H", "A", "A", "A", "H", "A", "A", "A")
    assert arm5.use_ptrbank_w8 is False
    assert arm5.distractor_loss_weight == 0.0
    assert arm5.load_siblings is False
    assert arm5.expected_mf_out_dim == 134
    assert arm5.expected_a == 6
    assert arm5.expected_g == 0


def test_flagship_cli_and_alias_guards() -> None:
    assert resolve_flagship_arm_name("arm4") == G8B_ARM4_ALL_PILLARS
    assert resolve_flagship_arm_name("all_pillars") == G8B_ARM4_ALL_PILLARS
    assert resolve_flagship_arm_name("arm5") == G8B_ARM5_PRESET90
    assert resolve_flagship_arm_name("preset90") == G8B_ARM5_PRESET90
    assert resolve_flagship_arm_name("2h0g6a") == G8B_ARM5_PRESET90

    with pytest.raises(ValueError, match="Unknown Gen 8B flagship arm"):
        resolve_flagship_arm_name("invalid_arm")

    # Enforce 1 arm per gpu_lock.sh hold
    with pytest.raises(ValueError, match="strictly 1 arm"):
        runner_main(["--arm", "all", "--steps", "2"])


def test_flagship_dry_run_audit_cpu() -> None:
    rep = run_flagship_dry_run_audit("all")
    assert rep["zero_leakage_verified"] is True
    assert rep["hygiene_clean"] is True
    assert rep["arm3_anchor_present"] is True
    assert rep["sibling_coverage"]["coverage_pct"] > 75.0

    a4 = rep["arms"][G8B_ARM4_ALL_PILLARS]
    assert a4["n_tier1_matrices"] == 48
    assert abs(a4["zero1_8gpu_imbalance"] - 1.0) < 1e-6
    assert a4["norm_counts"] == {"groupnorm_count": 16, "rmsnorm2d_count": 0}
    assert a4["wave6_nvfp4_mlp_count"] == 7
    assert a4["q1_active_block_indices"] == [1, 2, 3, 4, 5, 6]
    assert a4["asymkv_mixers_patched"] == 4
    assert a4["cudnn_fp8_sdpa_patched"] == 4
    assert a4["gdn2_core_wave6_patched"] == 2
    assert a4["hyena_q3_patched"] == 2
    assert a4["mf_bank_out_dim"] == 160
    assert a4["mfbank_corr_q2_wave7"]["patched_mf_bank"] == 1
    assert a4["ptr_distractor_mfbank_wave8"]["patched_native_ptr_banks"] == 1
    assert a4["ptr_distractor_mfbank_wave8"]["added_params"] == 0
    assert a4["trunk_cudagraph_wrappers"] == 0
    assert a4["param_ids_preserved"] is True

    a5 = rep["arms"][G8B_ARM5_PRESET90]
    assert a5["n_tier1_matrices"] == 48
    assert abs(a5["zero1_8gpu_imbalance"] - 1.0) < 1e-6
    assert a5["norm_counts"] == {"groupnorm_count": 16, "rmsnorm2d_count": 0}
    assert a5["wave6_nvfp4_mlp_count"] == 7
    assert a5["q1_active_block_indices"] == [1, 2, 3, 4, 5, 6]
    assert a5["asymkv_mixers_patched"] == 6
    assert a5["cudnn_fp8_sdpa_patched"] == 6
    assert a5["gdn2_core_wave6_patched"] == 0
    assert a5["hyena_q3_patched"] == 2
    assert a5["mf_bank_out_dim"] == 134
    assert a5["mfbank_corr_q2_wave7"]["patched_mf_bank"] == 1
    assert a5["ptr_distractor_mfbank_wave8"] is None
    assert a5["trunk_cudagraph_wrappers"] == 0
    assert a5["param_ids_preserved"] is True


def test_comparison_vs_g8b_arm3_exact() -> None:
    assert DEFAULT_G8B_ARM3_ANCHOR_JSON.exists()
    arm3_data = json.loads(DEFAULT_G8B_ARM3_ANCHOR_JSON.read_text())
    cmp = build_comparison_vs_g8b_arm3(arm3_data)
    assert cmp is not None
    assert cmp["anchor_arm"] == G8B_ARM3_R14_H6500
    assert cmp["total_steps"]["delta"] == 0.0
    assert cmp["pri_composed_tta_full_pp"]["delta"] == 0.0
    assert cmp["t16_tta_hmm_pp"]["delta"] == 0.0
    assert cmp["cust_tta_full_m24_pp"]["delta"] == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB300 CUDA required")
def test_gpu_vos_loss_q4_native_ldist_and_none_parity() -> None:
    from second_opt.vos.metrics import VOSLoss

    dev = torch.device("cuda")
    torch.manual_seed(123)

    base = VOSLoss(
        loss_version="v2",
        bce_weight=1.0,
        focal_weight=2.0,
        dice_weight=1.0,
        occ_weight=0.5,
        prompt_recon_weight=0.05,
        aux_weight=0.35,
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        corr_aux_weight=0.10,
        occ_focal_gamma=1.5,
        occ_pos_weight=0.75,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
        distractor_loss_weight=0.20,
    ).to(dev)
    base.set_ohem_top_frac(0.35)
    q4 = patch_vos_loss_q4_wave7(base, device=dev, compile_core=False, lovasz_seed=1337, fixed_lovasz_seed=True)

    # Check annealed scalar updates update in-place cleanly
    sc = apply_annealed_loss_scalars(q4, 0.5)
    assert abs(float(q4._buf_ohem_top_frac.item()) - sc["ohem_top_frac"]) < 1e-6
    assert abs(float(q4._buf_corr_aux_weight.item()) - sc["corr_aux_weight"]) < 1e-6
    apply_annealed_loss_scalars(base, 0.5)

    B, T, H, W = 2, 4, 64, 64
    logits_ref = torch.randn((B, T, 1, H, W), device=dev, dtype=torch.bfloat16, requires_grad=True)
    logits_q4 = logits_ref.detach().clone().requires_grad_(True)
    occ_ref = torch.randn((B, T, 1), device=dev, dtype=torch.bfloat16, requires_grad=True)
    occ_q4 = occ_ref.detach().clone().requires_grad_(True)
    tgt = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.float32)
    tgt[:, :, :, 8:20, 8:20] = 1.0
    dist = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.bool)
    dist[:, :, :, 40:52, 40:52] = True
    vfm = torch.ones((B, T), device=dev, dtype=torch.bool)
    sw = torch.ones((B,), device=dev, dtype=torch.float32)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l_ref, m_ref = base(
            logits_ref, tgt, occ_logits=occ_ref, valid_frame_mask=vfm, sample_weights=sw,
            distractor_mask=dist, return_metrics=True,
        )
        l_q4, m_q4 = q4(
            logits_q4, tgt, occ_logits=occ_q4, valid_frame_mask=vfm, sample_weights=sw,
            distractor_mask=dist, return_metrics=True,
        )
    l_ref.backward()
    l_q4.backward()
    assert m_q4["loss_distractor"] > 0.0
    assert abs(m_q4["loss_distractor"] - m_ref["loss_distractor"]) < 1e-3
    assert abs(float(l_q4.item()) - float(l_ref.item())) < 2e-2
    assert torch.isfinite(logits_q4.grad).all()

    # Verify T=16 synthetic batch with distractor_mask=None yields exact 0.0 distractor loss & finite grads
    l16 = torch.randn((2, 16, 1, 64, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    t16 = torch.zeros((2, 16, 1, 64, 64), device=dev, dtype=torch.float32)
    t16[:, :, :, 10:22, 10:22] = 1.0
    o16 = torch.randn((2, 16, 1), device=dev, dtype=torch.bfloat16, requires_grad=True)
    v16 = torch.ones((2, 16), device=dev, dtype=torch.bool)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss16, m16 = q4(
            l16, t16, occ_logits=o16, valid_frame_mask=v16, sample_weights=sw,
            distractor_mask=None, return_metrics=True,
        )
    loss16.backward()
    assert m16["loss_distractor"] == 0.0
    assert torch.isfinite(loss16) and torch.isfinite(l16.grad).all()

    # Verify unpatch round-trip for eval
    ev = unpatch_vos_loss_q4_wave7(q4)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        el, _ = ev(l16[:, :8].detach(), t16[:, :8], occ_logits=o16[:, :8].detach(), return_metrics=False)
    assert torch.isfinite(el)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB300 CUDA required")
def test_gpu_r14_prefetcher_with_siblings_and_t16_stages() -> None:
    dev = torch.device("cuda")
    pref = _build_flagship_r14_prefetcher(
        DEFAULT_TRAIN_MANIFEST,
        batch_size=4,
        device=dev,
        seed=42,
        augment=True,
        load_siblings=True,
        scale_jitter_prob=0.25,
        scale_jitter_range=(0.70, 1.65),
        zoom_out_mean_pad=True,
    )
    adapter = SyntheticT16BatchAdapter(pref, seed=1042)
    cur = HORIZON_PRESETS["r7_4stage_15_25_45_15_fwd_interleave50"]
    try:
        # Stage 0 (256, T=8) & Stage 2 (512, T=8): distractor_mask resized & populated
        b256 = adapter.next_stage_batch(cur.stages[0], return_metadata=False)
        assert tuple(b256.frames.shape) == (4, 8, 3, 256, 256)
        assert b256.distractor_mask is not None
        assert tuple(b256.distractor_mask.shape) == (4, 8, 1, 256, 256)

        b512 = adapter.next_stage_batch(cur.stages[2], return_metadata=False)
        assert tuple(b512.frames.shape) == (4, 8, 3, 512, 512)
        assert b512.distractor_mask is not None
        assert tuple(b512.distractor_mask.shape) == (4, 8, 1, 512, 512)

        # Stage 3 forced T=16: distractor_mask is None (cleanly zero-masked inside VOSLossQ4!)
        b16, meta = adapter.next_stage_batch(cur.stages[3], return_metadata=True, force_synth=True)
        assert tuple(b16.frames.shape) == (4, 16, 3, 512, 512)
        assert meta is not None
        assert getattr(b16, "distractor_mask", None) is None
    finally:
        pref.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB300 CUDA required")
def test_gpu_smoke_arm4_all_pillars_ptrbank_ldist_q4() -> None:
    rep = run_flagship_gpu_smoke(G8B_ARM4_ALL_PILLARS, seed=42)
    assert rep["all_finite"] is True
    assert rep["ptr_grads_verified"] is True
    assert rep["ldist_nonzero"] is True
    assert rep["trunk_cudagraph_wrappers"] == 0
    assert rep["ddp_grad_stride_mismatches"] == []
    assert rep["interleave_recompiles"] == 0
    assert rep["cooldown_recompiles"] == 0
    assert rep["eval_recompiles"] == 0
    assert rep["eval_cache_delta"] == 0
    assert rep["ptr_grid_cache_len"] == 0
    assert rep["q1_active_after_cooldown"] == []
    assert rep["eval_shapes_ok"] is True
    assert rep["cooldown_info"]["cudnn_fp8_sdpa_toggled"] == 4
    assert rep["cudnn_fp8_fwd_plan_lens"] == [[8200, 2824], [16392, 4872]]
    assert rep["cudnn_fp8_bwd_plan_lens"] == [[8200, 2824], [16392, 4872]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB300 CUDA required")
def test_gpu_smoke_arm5_preset90_2h0g6a_q4() -> None:
    rep = run_flagship_gpu_smoke(G8B_ARM5_PRESET90, seed=42)
    assert rep["all_finite"] is True
    assert rep["ptr_grads_verified"] is True
    assert rep["trunk_cudagraph_wrappers"] == 0
    assert rep["ddp_grad_stride_mismatches"] == []
    assert rep["interleave_recompiles"] == 0
    assert rep["cooldown_recompiles"] == 0
    assert rep["eval_recompiles"] == 0
    assert rep["eval_cache_delta"] == 0
    assert rep["q1_active_after_cooldown"] == []
    assert rep["eval_shapes_ok"] is True
    assert rep["s14_info"]["asymkv_fused_mxfp8"]["mixers_patched"] == 6
    assert rep["s14_info"]["gdn2_core_wave6"]["patched"] == 0
    assert rep["cooldown_info"]["cudnn_fp8_sdpa_toggled"] == 6
    assert rep["cudnn_fp8_fwd_plan_lens"] == [[8200, 2824], [16392, 4872]]
    assert rep["cudnn_fp8_bwd_plan_lens"] == [[8200, 2824], [16392, 4872]]
