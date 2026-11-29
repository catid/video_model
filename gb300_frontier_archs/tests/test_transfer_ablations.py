"""Comprehensive CPU + GB300 Pre-Experiment Bug Gate Test Suite for Track 2 Workstream 1
(`gb300_frontier_archs/transfer_ablations/`).

Run on GB300 GPU 1 via:
    source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
        "$GB300_PYTHON" -m pytest -v /home/catid/video_model/gb300_frontier_archs/tests/test_transfer_ablations.py
"""

from __future__ import annotations

import gc
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from gb300_frontier_archs.transfer_ablations import (
    DEFAULT_CUSTOM_VAL_MANIFEST,
    DEFAULT_PRIMARY_VAL_MANIFEST,
    DEFAULT_TRAIN_MANIFEST,
    PROGRES_PRESETS,
    SCHEDULE_PRESETS,
    TRANSFER_ABLATION_ARMS,
    CachedVOSValSplit,
    DualAveragerTracker,
    ProgResCurriculum,
    ProgResStage,
    analyze_schedule_integrals,
    build_ablation_stack,
    evaluate_full_dual_val,
    validate_progres_geometry,
)
from gb300_frontier_archs.transfer_ablations.dual_val import _accumulate_raw_and_occ50_bitexact
from gb300_frontier_archs.transfer_ablations.recipes import R6_STAR_BASE_AUG
from gb300_frontier_archs.transfer_ablations.run_transfer_ablations import (
    run_ablation_arm,
    run_dry_run_audit,
)

CUDA_AVAILABLE = torch.cuda.is_available()
HAS_STAGED_DATA = (
    Path(DEFAULT_TRAIN_MANIFEST).is_file()
    and Path(DEFAULT_PRIMARY_VAL_MANIFEST).is_file()
    and Path(DEFAULT_CUSTOM_VAL_MANIFEST).is_file()
)
requires_staged_data = pytest.mark.skipif(
    not (CUDA_AVAILABLE and HAS_STAGED_DATA),
    reason="Requires GB300 CUDA + staged /dev/shm/gb300_vos/manifests/*.json",
)


# =============================================================================
# 1. CPU Unit Tests (Schedules, 3-Stage ProgRes Guards, DualAverager, Bit-Exact Eval)
# =============================================================================


def test_coswsd30_vs_sqrtwsd22_exact_integrals() -> None:
    """Verify `transfer_opt_schedule_audit.md §4.1`: identical E[m^2] (~1.008x) & >=3.4x cooler final 5%."""
    sqrt22 = analyze_schedule_integrals(SCHEDULE_PRESETS["sqrt_wsd_22"], total_steps=2779)
    cos30 = analyze_schedule_integrals(
        SCHEDULE_PRESETS["cos_wsd_30_d2z"], total_steps=2779, ref_e_m2=sqrt22["E_m2"]
    )
    assert abs(sqrt22["E_m2"] - 0.765) < 0.005
    assert abs(cos30["E_m2"] - 0.759) < 0.005
    assert 0.99 <= cos30["wd_parity_ratio"] <= 1.02
    # Final 5% BF16 basin MUST be >= 3.4x quieter than sqrtWSD(0.22)!
    assert sqrt22["avg_last_5pct"] / max(1e-9, cos30["avg_last_5pct"]) >= 3.4
    assert cos30["at_90pct"] == pytest.approx(0.248, abs=0.01)


def test_progres_3stage_safety_guards_and_mxfp8_geometry() -> None:
    """Verify ALL 4 mandatory `256^2` guards + exact `M % 32 == 0` / `M >= 4096` MXFP8 alignment."""
    safe = PROGRES_PRESETS["three_stage_safe"]
    safe.validate_with_schedule(SCHEDULE_PRESETS["cos_wsd_30_d2z"])

    geom = validate_progres_geometry(safe, batch_size=4, t_len=8, n_prefix=8)
    assert [g["img_size"] for g in geom] == [256, 384, 512]
    # 256^2: 16x16 grid, L=2056, M=8224 (8224 % 32 == 0 and >= 4096 -> 100% MXFP8 active + 32-pt Hyena SRAM!)
    assert geom[0]["grid_hw"] == (16, 16)
    assert geom[0]["M_tokens"] == 8224
    assert geom[0]["M_mod_32"] == 0
    assert geom[0]["mxfp8_active"] is True
    assert geom[0]["hyena_sram_32pt"] is True
    assert geom[0]["asymkv_M_mod_32"] == 0
    assert all(g["M_mod_32"] == 0 and g["mxfp8_active"] for g in geom)

    # Guard #2 & #3 checks across Stage-1 (256^2), Stage-2 (384^2), Stage-3 (512^2), and WSD cooldown
    p_s1 = safe.stage_aug_params(0.05, R6_STAR_BASE_AUG, aug_cooldown_frac=0.25)
    assert p_s1["img_size"] == 256
    assert p_s1["tiny_zoom_prob"] == 0.0
    assert p_s1["tiny_zoom_in_prob"] == pytest.approx(0.35)
    assert p_s1["prompt_jitter_radius"] == 1

    p_s2 = safe.stage_aug_params(0.25, R6_STAR_BASE_AUG, aug_cooldown_frac=0.25)
    assert p_s2["img_size"] == 384
    assert p_s2["tiny_zoom_prob"] == 0.0
    assert p_s2["tiny_zoom_in_prob"] == pytest.approx(0.20)
    assert p_s2["prompt_jitter_radius"] == 2

    p_s3 = safe.stage_aug_params(0.60, R6_STAR_BASE_AUG, aug_cooldown_frac=0.25)
    assert p_s3["img_size"] == 512
    assert p_s3["tiny_zoom_prob"] == pytest.approx(0.15)
    assert p_s3["prompt_jitter_radius"] == 2

    p_cd = safe.stage_aug_params(0.99, R6_STAR_BASE_AUG, aug_cooldown_frac=0.25)
    assert p_cd["occ_aug_prob"] >= 0.35 - 1e-6
    assert p_cd["empty_max_logit_weight"] >= 0.30 - 1e-6

    # Reject unsafe 256^2 > 25% bootstrap OR 512^2 starting > 50% with cosWSD(0.30)
    unsafe_256 = ProgResCurriculum(
        name="bad_256",
        stages=(ProgResStage(256, 0.45), ProgResStage(512, 0.55)),
    )
    with pytest.raises(ValueError, match="Guard #1 violated"):
        unsafe_256.validate_with_schedule(SCHEDULE_PRESETS["sqrt_wsd_22"])

    late_512 = ProgResCurriculum(
        name="late_512",
        stages=(ProgResStage(256, 0.20), ProgResStage(384, 0.40), ProgResStage(512, 0.40)),
    )
    with pytest.raises(ValueError, match="insufficient full-LR 512"):
        late_512.validate_with_schedule(SCHEDULE_PRESETS["cos_wsd_30_d2z"])


def test_dual_averager_tracker_paired_and_swa_only_bitexact_restore() -> None:
    """Verify paired EMA + LateTailSWA(85/90) lazy activation and bit-exact 0.0 live restore."""
    m = nn.Linear(16, 16, bias=False)
    with torch.no_grad():
        m.weight.fill_(1.0)

    tracker = DualAveragerTracker(
        m, mode="paired", total_steps=20, ema_update_every=2, swa_dtype=torch.float32
    )
    assert tracker.swas["swa_85"].shadows is None
    assert tracker.swas["swa_90"].shadows is None

    for step in range(1, 21):
        with torch.no_grad():
            m.weight.fill_(float(step))
        tracker.update(step)

    tags = tracker.active_tags()
    assert tags == ["ema_0.025", "ema_0.060", "ema_0.105", "swa_85", "swa_90"]
    live_ref = m.weight.detach().clone()

    for tag in tags:
        with tracker.swap_in_tag(tag) as swapped:
            assert swapped is True
            assert not torch.equal(m.weight.detach(), live_ref)
        # Bit-exact restore after every single swap!
        assert torch.equal(m.weight.detach(), live_ref)


def test_fast_dual_val_occ50_bitexact_zero_ulp_parity() -> None:
    """Verify closed-form Occ@0.50 bypass matches naive masked-logits `VOSMetricAccumulator` to 0.0 ULP."""
    from second_opt.vos.metrics import VOSMetricAccumulator

    torch.manual_seed(77)
    B, T, H, W = 6, 8, 64, 64
    ds_names = ["davis2017", "sav", "lvos_v2"]
    mask_logits = torch.randn((B, T, 1, H, W), dtype=torch.float32) * 2.0
    targets = (torch.randn((B, T, 1, H, W)) > 0.7).to(torch.float32)
    # Include empty GT frames, tiny masks, padded clip, and partial valid frames!
    targets[1, 3:] = 0.0
    targets[2, 5, 0, :, :] = 0.0
    targets[2, 5, 0, 10:12, 10:12] = 1.0
    occ_logits = torch.randn((B, T, 1), dtype=torch.float32) * 2.5
    occ_logits[1, 4:] = -4.0  # confidently occluded
    valid = torch.ones((B, T), dtype=torch.bool)
    valid[3, -2:] = False
    is_pad = torch.tensor([False, False, False, False, False, True], dtype=torch.bool)
    ds_ids = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64)

    # Reference path (exact `train_vos.py:1380-1398`)
    acc_raw_ref = VOSMetricAccumulator(ds_names, threshold=0.5)
    acc_occ_ref = VOSMetricAccumulator(ds_names, threshold=0.5)
    acc_raw_ref.update_batch(
        mask_logits, targets, ds_ids, valid_frame_mask=valid, occ_logits=occ_logits, is_pad=is_pad, from_logits=True
    )
    vis_gate = torch.sigmoid(occ_logits) >= 0.50
    vis_gate[:, 0:1] = True
    eval_logits = torch.where(vis_gate.view(B, T, 1, 1, 1), mask_logits, torch.full_like(mask_logits, -20.0))
    acc_occ_ref.update_batch(
        eval_logits, targets, ds_ids, valid_frame_mask=valid, occ_logits=occ_logits, is_pad=is_pad, from_logits=True
    )

    # Fast closed-form bypass path
    acc_raw_fast = VOSMetricAccumulator(ds_names, threshold=0.5)
    acc_occ_fast = VOSMetricAccumulator(ds_names, threshold=0.5)
    _accumulate_raw_and_occ50_bitexact(
        acc_raw_fast,
        acc_occ_fast,
        mask_logits,
        targets,
        ds_ids,
        valid_frame_mask=valid,
        occ_logits=occ_logits,
        is_pad=is_pad,
        threshold=0.5,
        occ_gate_threshold=0.50,
    )

    r_ref, r_fast = acc_raw_ref.summarize(), acc_raw_fast.summarize()
    o_ref, o_fast = acc_occ_ref.summarize(), acc_occ_fast.summarize()
    for k in ("J", "F", "J_and_F", "micro_JF", "occ_acc", "occ_f1"):
        assert abs(float(r_fast[k]) - float(r_ref[k])) == 0.0, f"Raw mismatch on {k}"
        assert abs(float(o_fast[k]) - float(o_ref[k])) == 0.0, f"Occ@0.50 mismatch on {k}"


def test_dry_run_audit_all_arms_succeeds() -> None:
    rep = run_dry_run_audit()
    assert len(rep) == len(TRANSFER_ABLATION_ARMS)
    for name in (
        "arm0_ctrl",
        "arm1_coswsd30",
        "arm2_swa_only",
        "arm3_low_wd_aux_lr",
        "arm4_progres3_safe",
        "arm5_arch_tier1",
        "arm6_stacked_champion",
        "arm7_proven_winner_stack",
        "arm8_2h4g2a_only",
        "arm9_asymkv_only",
        "arm10_gn_asymkv_w1",
        "arm11_gn_2h4g2a_asymkv_w1",
        "arm12_s8_trunkcg_arm10",
        "arm13_s8_asymkv_minhw24",
        "arm14_s8_dense_w1",
    ):
        assert name in rep


def test_asymkv_min_hw_24_guard_dense_16x16_pooled_24x24_32x32() -> None:
    """Verify `apply_asymkv_min_hw_guard(min_hw=24)` routes `16x16` & odd `<24` grids to dense
    `FlashAttention3D` (`L_kv == L_q`, 0.0 diff vs dense) while pooling `24x24` and `32x32` via
    `AsymKVFlashAttention3D` (0.0 diff vs unguarded AsymKV), including `ResFormer v0_resid` parity
    and `arm13`/`arm14` 400M architectural isolation invariants.
    """
    from gb300_speedup_lab.compile_stem.arch_speedups import AsymKVFlashAttention3D
    from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import RMSNorm2D
    from gb300_frontier_archs.transfer_ablations.recipes import apply_asymkv_min_hw_guard
    from second_opt.vos.attention_3d import FlashAttention3D

    torch.manual_seed(123)
    d_model = 64
    B, T, R = 1, 4, 8

    # Build 3 identical-weight FA3D modules: dense reference, unguarded AsymKV, and min_hw=24 guarded AsymKV
    base_dense = FlashAttention3D(
        d_model, n_heads=4, n_kv_heads=2, head_dim=16, use_3d_rope=True, fov_norm_rope=True, backend="pytorch"
    ).eval()
    asym_unguarded = FlashAttention3D(
        d_model, n_heads=4, n_kv_heads=2, head_dim=16, use_3d_rope=True, fov_norm_rope=True, backend="pytorch"
    ).eval()
    asym_guarded = FlashAttention3D(
        d_model, n_heads=4, n_kv_heads=2, head_dim=16, use_3d_rope=True, fov_norm_rope=True, backend="pytorch"
    ).eval()
    asym_unguarded.load_state_dict(base_dense.state_dict())
    asym_guarded.load_state_dict(base_dense.state_dict())

    asym_unguarded = AsymKVFlashAttention3D.from_flash_attention_3d(asym_unguarded, pool_mode="avg")
    asym_guarded = AsymKVFlashAttention3D.from_flash_attention_3d(asym_guarded, pool_mode="avg")
    wrap = nn.ModuleList([asym_guarded])
    assert apply_asymkv_min_hw_guard(wrap, min_hw=24) == 1
    assert getattr(asym_guarded, "_skip_fused_shared_qkv", False) is True
    assert isinstance(asym_guarded, AsymKVFlashAttention3D)
    assert isinstance(asym_guarded, FlashAttention3D)

    with torch.no_grad():
        # 1. Stage-1 256^2 (16x16) and odd narrow eval (15x27): MUST stay 100% dense (L_kv == L_q, 0.0 diff vs dense!)
        for H, W in ((16, 16), (15, 27)):
            L = R + T * H * W
            x = torch.randn((B, L, d_model), dtype=torch.float32)
            y_dense, (k_dense, v_dense) = base_dense(x, grid_thw=(T, H, W), n_prefix_tokens=R, return_kv=True)
            y_guard, (k_guard, v_guard) = asym_guarded(x, grid_thw=(T, H, W), n_prefix_tokens=R, return_kv=True)
            assert k_guard.shape[1] == L and v_guard.shape[1] == L
            assert float((y_guard - y_dense).abs().max()) == 0.0
            # Verify downstream ResFormer v0_resid consumer block parity at dense shape!
            y_dense2 = base_dense(x, grid_thw=(T, H, W), n_prefix_tokens=R, v0_resid=v_dense, v_resid_lambda=0.0)
            y_guard2 = asym_guarded(x, grid_thw=(T, H, W), n_prefix_tokens=R, v0_resid=v_guard, v_resid_lambda=0.0)
            assert float((y_guard2 - y_dense2).abs().max()) == 0.0

        # 2. Stage-2 384^2 (24x24) and Stage-3 512^2 (32x32): MUST activate AsymKV pooling (0.0 diff vs AsymKV!)
        for H, W in ((24, 24), (32, 32)):
            L = R + T * H * W
            exp_l_kv = R + H * W + (T - 1) * (H // 2) * (W // 2)
            x = torch.randn((B, L, d_model), dtype=torch.float32)
            y_asym, (k_asym, v_asym) = asym_unguarded(x, grid_thw=(T, H, W), n_prefix_tokens=R, return_kv=True)
            y_guard, (k_guard, v_guard) = asym_guarded(x, grid_thw=(T, H, W), n_prefix_tokens=R, return_kv=True)
            assert k_guard.shape[1] == exp_l_kv and v_guard.shape[1] == exp_l_kv
            assert k_guard.shape[1] < L
            assert float((y_guard - y_asym).abs().max()) == 0.0
            # Downstream ResFormer v0_resid consumer parity at pooled L_kv!
            y_asym2 = asym_unguarded(x, grid_thw=(T, H, W), n_prefix_tokens=R, v0_resid=v_asym, v_resid_lambda=0.0)
            y_guard2 = asym_guarded(x, grid_thw=(T, H, W), n_prefix_tokens=R, v0_resid=v_guard, v_resid_lambda=0.0)
            assert float((y_guard2 - y_asym2).abs().max()) == 0.0

    # 3. Verify 400M model isolation invariants for arm13 & arm14 (orig GroupNorm, 0 RMSNorm2D, exact S8/min_hw flags)
    for arm_name, exp_asym, exp_min_hw in (
        ("arm13_s8_asymkv_minhw24", 4, 24),
        ("arm14_s8_dense_w1", 0, 0),
    ):
        cfg = TRANSFER_ABLATION_ARMS[arm_name]
        assert cfg.use_rmsnorm2d_stem_decoder is False
        assert cfg.use_preset_2h4g2a is False
        assert cfg.use_s8_wave3_cg is True
        assert cfg.asymkv_min_hw == exp_min_hw
        assert cfg.schedule_name == "cos_wsd_30_d2z"
        assert cfg.progres_name == "three_stage_safe"
        assert cfg.averager_mode == "paired"
        assert cfg.attn_wd == pytest.approx(0.008)
        assert cfg.aux_lr == pytest.approx(0.00135)
        assert cfg.gdn2_gate_no_wd is True

        b = build_ablation_stack(
            arm_name, total_steps=100, use_s7_lossless=False, fp8_enabled=False, device="cpu"
        )
        raw = b.raw_model
        assert sum(isinstance(m, nn.GroupNorm) for m in raw.modules()) > 0
        assert sum(isinstance(m, RMSNorm2D) for m in raw.modules()) == 0
        asym_mods = [m for m in raw.modules() if isinstance(m, AsymKVFlashAttention3D)]
        assert len(asym_mods) == exp_asym
        if exp_min_hw > 0:
            assert b.meta["asymkv_min_hw_guard"] == {"min_hw": exp_min_hw, "guarded": exp_asym}
            assert all(int(getattr(m, "_asymkv_min_hw", 0)) == exp_min_hw for m in asym_mods)
        assert b.compliance["n_prefix"] == 8
        assert b.compliance["zero1_8gpu_imbalance"] == pytest.approx(1.0)
        del b
        gc.collect()


def test_arm10_arm11_arm12_groupnorm_champion_invariants_cpu() -> None:
    """Verify GroupNorm-intact champion arms (`arm10`..`arm12`): original GroupNorm, 0 RMSNorm2D, exact AsymKV/S8 flags."""
    from gb300_speedup_lab.compile_stem.arch_speedups import AsymKVFlashAttention3D, PATTERN_2H4G2A
    from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import RMSNorm2D
    from gb300_frontier_archs.transfer_ablations.recipes import S8_WAVE3_CG_EXTRA

    for arm_name, exp_2h4g2a, exp_pat_a, exp_asym, exp_s8 in (
        ("arm10_gn_asymkv_w1", False, 4, 4, False),
        ("arm11_gn_2h4g2a_asymkv_w1", True, 2, 2, False),
        ("arm12_s8_trunkcg_arm10", False, 4, 4, True),
    ):
        cfg = TRANSFER_ABLATION_ARMS[arm_name]
        assert cfg.use_rmsnorm2d_stem_decoder is False
        assert cfg.use_preset_2h4g2a is exp_2h4g2a
        assert cfg.use_asymkv_fa3d is True
        assert cfg.use_s8_wave3_cg is exp_s8
        assert cfg.schedule_name == "cos_wsd_30_d2z"
        assert cfg.progres_name == "three_stage_safe"
        assert cfg.averager_mode == "paired"
        assert cfg.attn_wd == pytest.approx(0.008)
        assert cfg.aux_lr == pytest.approx(0.00135)
        assert cfg.gdn2_gate_no_wd is True

        b = build_ablation_stack(
            arm_name, total_steps=100, use_s7_lossless=False, fp8_enabled=False, device="cpu"
        )
        raw = b.raw_model
        pat = tuple(raw.config.layer_pattern)
        assert pat.count("A") == exp_pat_a
        if exp_2h4g2a:
            assert pat == PATTERN_2H4G2A
        assert sum(isinstance(m, nn.GroupNorm) for m in raw.modules()) > 0
        assert sum(isinstance(m, RMSNorm2D) for m in raw.modules()) == 0
        assert sum(isinstance(m, AsymKVFlashAttention3D) for m in raw.modules()) == exp_asym
        assert b.compliance["n_prefix"] == 8
        assert b.compliance["zero1_8gpu_imbalance"] == pytest.approx(1.0)
        assert b.opt_hyperparams["attn_wd"] == pytest.approx(0.008)
        assert b.opt_hyperparams["cadamw_max_lr"] == pytest.approx(0.00135)
        assert b.meta["gdn2_gates_no_wd_tagged"] >= (12 if exp_2h4g2a else 6)
        del b
        gc.collect()

    assert set(S8_WAVE3_CG_EXTRA) == {"hyena_wave3", "vos_loss_wave3", "trunk_cudagraph"}


def test_arm7_arm8_arm9_isolation_invariants_cpu() -> None:
    """Verify exact architectural isolation for `arm7_proven_winner_stack`, `arm8_2h4g2a_only`, and `arm9_asymkv_only`."""
    from gb300_speedup_lab.compile_stem.arch_speedups import AsymKVFlashAttention3D, PATTERN_2H4G2A
    from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import RMSNorm2D

    # Verify declarative flags first
    a7 = TRANSFER_ABLATION_ARMS["arm7_proven_winner_stack"]
    assert (a7.use_preset_2h4g2a, a7.use_asymkv_fa3d, a7.use_rmsnorm2d_stem_decoder) == (False, False, False)
    assert a7.schedule_name == "cos_wsd_30_d2z"
    assert a7.progres_name == "three_stage_safe"
    assert a7.averager_mode == "paired"
    assert a7.attn_wd == pytest.approx(0.008)
    assert a7.aux_lr == pytest.approx(0.00135)
    assert a7.gdn2_gate_no_wd is True

    a8 = TRANSFER_ABLATION_ARMS["arm8_2h4g2a_only"]
    assert (a8.use_preset_2h4g2a, a8.use_asymkv_fa3d, a8.use_rmsnorm2d_stem_decoder) == (True, False, False)
    assert a8.schedule_name == "sqrt_wsd_22"
    assert a8.progres_name == "two_stage_40_60"
    assert a8.attn_wd == pytest.approx(0.015)
    assert a8.aux_lr == pytest.approx(0.0009)
    assert a8.gdn2_gate_no_wd is False

    a9 = TRANSFER_ABLATION_ARMS["arm9_asymkv_only"]
    assert (a9.use_preset_2h4g2a, a9.use_asymkv_fa3d, a9.use_rmsnorm2d_stem_decoder) == (False, True, False)
    assert a9.schedule_name == "sqrt_wsd_22"
    assert a9.progres_name == "two_stage_40_60"
    assert a9.attn_wd == pytest.approx(0.015)
    assert a9.aux_lr == pytest.approx(0.0009)
    assert a9.gdn2_gate_no_wd is False

    # Verify real constructed module isolation (GroupNorm intact, 0 RMSNorm2D, exact AsymKV / layer_pattern counts)
    for arm_name, exp_pat_a, exp_asym in (
        ("arm7_proven_winner_stack", 4, 0),
        ("arm8_2h4g2a_only", 2, 0),
        ("arm9_asymkv_only", 4, 4),
    ):
        b = build_ablation_stack(
            arm_name, total_steps=100, use_s7_lossless=False, fp8_enabled=False, device="cpu"
        )
        raw = b.raw_model
        pat = tuple(raw.config.layer_pattern)
        assert pat.count("A") == exp_pat_a
        if arm_name == "arm8_2h4g2a_only":
            assert pat == PATTERN_2H4G2A
        n_gn = sum(isinstance(m, nn.GroupNorm) for m in raw.modules())
        n_rms2d = sum(isinstance(m, RMSNorm2D) for m in raw.modules())
        n_asym = sum(isinstance(m, AsymKVFlashAttention3D) for m in raw.modules())
        assert n_gn > 0, f"{arm_name} must preserve original GroupNorm layers"
        assert n_rms2d == 0, f"{arm_name} must NOT contain RMSNorm2D"
        assert n_asym == exp_asym, f"{arm_name} expected {exp_asym} AsymKV blocks, got {n_asym}"
        assert b.compliance["n_prefix"] == 8
        assert b.compliance["zero1_8gpu_imbalance"] == pytest.approx(1.0)
        del b
        gc.collect()


# =============================================================================
# 2. GB300 Real-Data GPU Smoke & Compliance Gate Tests (< 55s Total)
# =============================================================================


@requires_staged_data
def test_arm3_optimizer_hyperparams_and_gdn2_no_wd_on_gb300() -> None:
    """Verify exact optimizer routing for control vs `arm3_low_wd_aux_lr` (`attn_wd=0.008`, `aux_lr=1.35e-3`,
    `aux_conv_lr=1.0e-3` unchanged, zero-init GDN2 gates routed to `wd=0.0`), plus `~400M` / `n_prefix=8` / `1.000x` ZeRO-1!
    """
    torch.cuda.empty_cache()
    gc.collect()

    b_ctrl = build_ablation_stack("arm0_ctrl", total_steps=100, use_s7_lossless=False, device="cuda")
    hp_ctrl = b_ctrl.opt_hyperparams
    assert hp_ctrl["attn_wd"] == pytest.approx(0.015)
    assert hp_ctrl["cadamw_max_lr"] == pytest.approx(0.0009)
    assert hp_ctrl["aux_conv_lr"] == pytest.approx(0.001)
    assert b_ctrl.compliance["n_prefix"] == 8
    assert b_ctrl.compliance["zero1_8gpu_imbalance"] == pytest.approx(1.0)
    ctrl_no_wd = hp_ctrl["cadamw_no_wd_params"]
    del b_ctrl
    torch.cuda.empty_cache()

    b_arm3 = build_ablation_stack("arm3_low_wd_aux_lr", total_steps=100, use_s7_lossless=False, device="cuda")
    hp_arm3 = b_arm3.opt_hyperparams
    assert hp_arm3["attn_wd"] == pytest.approx(0.008)
    assert hp_arm3["cadamw_max_lr"] == pytest.approx(0.00135)
    assert hp_arm3["aux_conv_lr"] == pytest.approx(0.001)  # aux_conv_normuon LR strictly unchanged!
    assert hp_arm3["mlp_lr"] == pytest.approx(0.00105)
    assert b_arm3.meta["gdn2_gates_no_wd_tagged"] >= 6  # 2 GDN2 blocks x (gate_up, gate_down, salience_proj)
    assert hp_arm3["cadamw_no_wd_params"] >= ctrl_no_wd
    # Directly confirm every GDN2 gate param carries `_no_weight_decay=True` and lands in a `wd=0.0` group
    gdn2_gate_ids = {
        id(p)
        for n, p in b_arm3.raw_model.named_parameters()
        if any(tok in n for tok in ("gate_up", "gate_down", "salience_proj"))
    }
    assert len(gdn2_gate_ids) >= 6
    zero_wd_ids: set[int] = set()
    aux_opt = b_arm3.optimizer.aux_opt
    for sub in getattr(aux_opt, "sub_optimizers", [aux_opt]):
        for g in getattr(sub, "param_groups", []):
            if float(g.get("weight_decay", 0.0)) == 0.0:
                zero_wd_ids.update(id(p) for p in g.get("params", []))
    assert gdn2_gate_ids.issubset(zero_wd_ids)
    assert b_arm3.compliance["zero1_8gpu_imbalance"] == pytest.approx(1.0)
    del b_arm3
    torch.cuda.empty_cache()


@requires_staged_data
def test_arm6_stacked_3stage_progres_tier1_arch_s7_and_dual_val_smoke() -> None:
    """End-to-end GB300 Bug Gate on `arm6_stacked_champion`:
    - `2H:4GDN2:2A` (`3:1`) + `AsymKV-FA3D` + BF16 `RMSNorm2D` stem/decoder (`~396.9M`, `n_prefix=8`, `1.0000x` 8-GPU ZeRO-1)
    - Uniform **S7 Pure Lossless** (`S6 + corr_hyena_fast`)
    - Guarded **3-stage `256^2 -> 384^2 -> 512^2` ProgRes** (zero unexpected recompiles inside each stage!)
    - `cosWSD(0.30, min=0.00)` + `attn_wd=0.008` + `aux_lr=1.35e-3` + `GDN2` gate `no_wd`
    - Step-90% BF16 cooldown (`0` recompiles) + pure-BF16 Philox-SR `LateTailSWA (swa_85, swa_90)`
    - Strict **Dual-Val** on real `val_videos_local.json` (Primary DAVIS17/SA-V/LVOS_v2) +
      `custom_val_videos_local.json` (26 custom domains), `Raw + Occ@0.50 + HMM-Bayes`, `0` cache growth, `0` eval recompiles!
    """
    torch.cuda.empty_cache()
    gc.collect()

    # 20 steps across 256^2 (3 st) -> 384^2 (6 st) -> 512^2 (11 st, BF16 cooldown steps 19..20, SWA_85 steps 18..20, SWA_90 steps 19..20)
    rep = run_ablation_arm(
        "arm6_stacked_champion",
        steps=20,
        batch_size=4,
        seed=42,
        val_batch_size=16,
        val_max_batches=2,  # 32 stratified real Primary clips + 32 stratified real Custom clips across all 26 domains!
        augment=True,
        use_s7_lossless=True,
    )
    assert rep["all_finite"] is True
    assert rep["compliance"]["n_prefix"] == 8
    assert rep["compliance"]["zero1_8gpu_imbalance"] == pytest.approx(1.0)
    assert 390.0 <= rep["compliance"]["params_m"] <= 405.0
    assert rep["opt_hyperparams"]["attn_wd"] == pytest.approx(0.008)
    assert rep["opt_hyperparams"]["cadamw_max_lr"] == pytest.approx(0.00135)
    # All 3 ProgRes stages executed cleanly with 0 steady recompiles and 0 cooldown recompiles!
    assert rep["stage_steps"]["256"] == 3
    assert rep["stage_steps"]["384"] == 6
    assert rep["stage_steps"]["512"] == 11
    assert rep["stage_steady_recompiles"]["256"] == 0
    assert rep["stage_steady_recompiles"]["384"] == 0
    assert rep["stage_steady_recompiles"]["512"] == 0
    assert rep["cooldown_recompiles"] == 0
    assert rep["cooldown_info"]["fp8_toggled"] == 48
    assert "swa_85" in rep["active_averagers"]
    assert "swa_90" in rep["active_averagers"]

    # Verify full Dual-Val structure (Primary + Custom 26 domains, Raw + Occ@0.50 + HMM-Bayes, 0.0 restore)
    dv = rep["dual_val"]
    assert dv is not None
    assert dv["max_restore_diff"] == 0.0
    assert dv["custom_domains"] == 26
    assert set(dv["weight_sets"].keys()) == {"live", "swa_85", "swa_90"}
    for tag, split_res in dv["weight_sets"].items():
        for sp_name in ("primary", "custom"):
            sr = split_res[sp_name]
            assert sr["cache_delta"] == 0
            assert sr["eval_recompiles"] == 0
            assert 0.0 <= sr["raw_JF"] <= 1.0
            assert 0.0 <= sr["occ50_JF"] <= 1.0
            assert 0.0 <= sr["hmm_bayes_best_JF"] <= 1.0
            assert math.isfinite(sr["val_loss"])


@requires_staged_data
def test_arm13_s8_asymkv_minhw24_3stage_zero_recompile_smoke() -> None:
    """End-to-end GB300 Bug Gate for `arm13_s8_asymkv_minhw24`:
    Verifies S8 (`hyena_wave3 + vos_loss_wave3 + trunk_cudagraph`) + `AsymKV(min_hw=24)` across
    `256^2` (dense `16x16` K/V) -> `384^2` (AsymKV `12x12` K/V) -> `512^2` (AsymKV `16x16` K/V)
    + Step-90% BF16 cooldown + paired EMA/SWA + Dual-Val with `0` recompiles, `0` cache growth,
    `0.0` restore diff, and `< 42 GiB` peak VRAM!
    """
    torch.cuda.empty_cache()
    gc.collect()

    rep = run_ablation_arm(
        "arm13_s8_asymkv_minhw24",
        steps=15,
        batch_size=4,
        seed=42,
        val_batch_size=16,
        val_max_batches=1,
        augment=True,
        use_s7_lossless=True,
    )
    assert rep["all_finite"] is True
    assert rep["compliance"]["n_prefix"] == 8
    assert rep["compliance"]["zero1_8gpu_imbalance"] == pytest.approx(1.0)
    assert rep["stage_steps"]["256"] >= 2
    assert rep["stage_steps"]["384"] >= 4
    assert rep["stage_steps"]["512"] >= 8
    assert rep["stage_steady_recompiles"] == {"256": 0, "384": 0, "512": 0}
    assert rep["cooldown_recompiles"] == 0
    assert rep["cooldown_info"]["fp8_toggled"] == 48
    assert rep["peak_vram_gib"] < 42.0

    dv = rep["dual_val"]
    assert dv is not None
    assert dv["max_restore_diff"] == 0.0
    for split_res in dv["weight_sets"].values():
        for sp_name in ("primary", "custom"):
            sr = split_res[sp_name]
            assert sr["cache_delta"] == 0
            assert sr["eval_recompiles"] == 0
            assert math.isfinite(sr["val_loss"])
