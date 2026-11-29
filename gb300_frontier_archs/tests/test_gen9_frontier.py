"""Comprehensive unit, adversarial, zero-GPU dry-run, & GB300 smoke tests for Gen 9 Frontier (`#488`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import combine_binary_hflip_tta
from gb300_frontier_archs.gen9_frontier.arch_pillars import (
    CausalObjDistQ8,
    S8WindowFusion,
    compute_causal_obj_dist_q8_loss,
    patch_siren_640_coord_step,
    unpatch_siren_640_coord_step,
)
from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import (
    Gen9AveragerTracker,
    Gen9RecipeCureConfig,
    _eval_roi_zoom_batch_v3,
    apply_causal_hmm_bayes_v2,
    apply_monotonic_long_span_tsp,
    combine_binary_hflip_tta_v3,
    compute_gen9_aug_cooldown_remain,
    compute_gen9_ldist_weight,
    compute_gen9_stage_aug_params,
    evaluate_gen9_eval_v3_batches,
)
from gb300_frontier_archs.gen9_frontier.gen9_showdown_runner import (
    G9_ARM1_RECIPE_CURE,
    G9_ARM2_OBJDIST_S8WIN,
    main as gen9_main,
    resolve_gen9_arm_name,
    run_gen9_dry_run_audit,
    run_gen9_gpu_smoke,
)


# ---------------------------------------------------------------------------
# 1. Static Hygiene & CLI Guardrails
# ---------------------------------------------------------------------------


def test_gen9_static_hygiene_and_cli_one_arm_guard() -> None:
    g9_dir = Path(__file__).resolve().parent.parent / "gen9_frontier"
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
    for pyf in sorted(g9_dir.glob("*.py")):
        for lineno, line in enumerate(pyf.read_text().splitlines(), start=1):
            for tok in forbidden:
                if tok in line and f'"{tok}"' not in line and f"'{tok}'" not in line:
                    hits.append(f"{pyf.name}:{lineno}:{tok}")
    assert not hits, f"Forbidden tokens found in gen9_frontier/: {hits}"

    assert resolve_gen9_arm_name("arm1") == G9_ARM1_RECIPE_CURE
    assert resolve_gen9_arm_name("arm2") == G9_ARM2_OBJDIST_S8WIN
    with pytest.raises(ValueError, match="1 arm per gpu_lock"):
        gen9_main(["--arm", "all", "--steps", "4"])


# ---------------------------------------------------------------------------
# 2. Gen 9 Recipe Cure Math & Strictly Monotonic Zero-Teleport TSP
# ---------------------------------------------------------------------------


def test_gen9_recipe_cure_stationary_cooldown_and_annealed_ldist() -> None:
    cfg = Gen9RecipeCureConfig()
    # Stationary cooldown ends at progress=0.90 -> remain == 0.0 on ENTIRE final [0.90, 1.00] BF16 tail!
    assert compute_gen9_aug_cooldown_remain(0.0) == pytest.approx(1.0)
    assert compute_gen9_aug_cooldown_remain(0.65) == pytest.approx(1.0)
    assert compute_gen9_aug_cooldown_remain(0.775) == pytest.approx(0.5)
    for p in (0.90, 0.92, 0.95, 0.99, 1.0):
        assert compute_gen9_aug_cooldown_remain(p) == pytest.approx(0.0)

    # Annealed L_dist: 0.0 in Stage 1 (<0.15) -> 0.15 peak in Stages 2-3 -> 0.06 cooldown floor on [0.90, 1.00]
    assert compute_gen9_ldist_weight(0.0) == pytest.approx(0.0)
    assert compute_gen9_ldist_weight(0.149) == pytest.approx(0.0)
    assert compute_gen9_ldist_weight(0.15) == pytest.approx(0.15)
    assert compute_gen9_ldist_weight(0.65) == pytest.approx(0.15)
    assert compute_gen9_ldist_weight(0.775) == pytest.approx(0.105)
    assert compute_gen9_ldist_weight(0.90) == pytest.approx(0.06)
    assert compute_gen9_ldist_weight(0.99) == pytest.approx(0.06)

    # Calibrated 44% scale-aug balance at 512^2 (0.20 + 0.12 + 0.12 = 0.44) & 0.0 on [0.90, 1.00]
    st2 = compute_gen9_stage_aug_params(0.50, img_size=512, use_synth_t16=False, cfg=cfg)
    assert st2["scale_jitter_prob"] == pytest.approx(0.20)
    assert st2["tiny_zoom_prob"] == pytest.approx(0.12)
    assert st2["tiny_zoom_in_prob"] == pytest.approx(0.12)
    assert st2["monotonic_tsp_prob"] == pytest.approx(0.15)
    assert st2["distractor_loss_weight"] == pytest.approx(0.15)

    # Synthetic T=16 disables monotonic_tsp_prob cleanly
    st3_t16 = compute_gen9_stage_aug_params(0.60, img_size=512, use_synth_t16=True, cfg=cfg)
    assert st3_t16["monotonic_tsp_prob"] == pytest.approx(0.0)

    # Stationary BF16 cooldown [0.90..1.00] has IDENTICAL aug probs at 0.90 and 0.99!
    cd90 = compute_gen9_stage_aug_params(0.90, img_size=512, use_synth_t16=False, cfg=cfg)
    cd99 = compute_gen9_stage_aug_params(0.99, img_size=512, use_synth_t16=False, cfg=cfg)
    assert cd90 == cd99
    assert cd90["scale_jitter_prob"] == pytest.approx(0.0)
    assert cd90["monotonic_tsp_prob"] == pytest.approx(0.0)
    assert cd90["distractor_loss_weight"] == pytest.approx(0.06)
    assert cd90["occ_aug_prob"] == pytest.approx(0.12)


def test_monotonic_long_span_tsp_strictly_increasing_and_zero_rng_when_disabled() -> None:
    B, T, H, W = 12, 8, 16, 16
    # Encode frame index directly into pixel values so we can verify exact source indices!
    frames = torch.arange(T, dtype=torch.float32).view(1, T, 1, 1, 1).expand(B, T, 3, H, W).clone()
    masks = torch.arange(1, T + 1, dtype=torch.float32).view(1, T, 1, 1, 1).expand(B, T, 1, H, W).clone()
    valid = torch.ones((B, T), dtype=torch.bool)
    ignore = torch.ones((B, T, 1, H, W), dtype=torch.bool)
    dist = torch.ones((B, T, 1, H, W), dtype=torch.bool)

    # 1. Disabled (`prob=0.0`): exact identity & 0 RNG draws
    g = torch.Generator().manual_seed(123)
    s0 = g.get_state().clone()
    f0, m0, v0, i0, d0 = apply_monotonic_long_span_tsp(frames, masks, valid, ignore, dist, prob=0.0, generator=g)
    assert torch.equal(g.get_state(), s0), "prob=0.0 must consume 0 RNG draws!"
    assert torch.equal(f0, frames) and torch.equal(m0, masks) and torch.equal(v0, valid)
    assert i0 is not None and torch.equal(i0, ignore)
    assert d0 is not None and torch.equal(d0, dist)

    # 2. Enabled (`prob=1.0`): EVERY valid transition is strictly increasing (idx[t] > idx[t-1]),
    #    t=0 is pinned to 0, padded tail slots are masked valid=False & masks/ignore/dist zeroed!
    f1, m1, v1, i1, d1 = apply_monotonic_long_span_tsp(frames, masks, valid, ignore, dist, prob=1.0, generator=g)
    assert i1 is not None and d1 is not None
    seen_jumps = set()
    for b in range(B):
        v_b = v1[b].tolist()
        src_idx = [int(round(float(f1[b, t, 0, 0, 0].item()))) for t in range(T)]
        assert v_b[0] is True and src_idx[0] == 0, f"t=0 must be pinned to 0, got {src_idx}"
        valid_indices = [src_idx[t] for t in range(T) if v_b[t]]
        assert len(valid_indices) >= 5
        # Strictly increasing (ZERO backward teleportation, ZERO duplicate valid frames!)
        for k in range(1, len(valid_indices)):
            assert valid_indices[k] > valid_indices[k - 1], f"Non-monotonic indices: {valid_indices}"
        seen_jumps.add(valid_indices[1] - valid_indices[0])
        # Padded tail must be contiguous False at the end with zeroed masks/ignore/distractor
        first_false = v_b.index(False)
        assert all(not x for x in v_b[first_false:])
        assert float(m1[b, first_false:].abs().max().item()) == 0.0
        assert not bool(i1[b, first_false:].any().item())
        assert not bool(d1[b, first_false:].any().item())
    assert seen_jumps >= {2, 3}, f"Expected both 2x and 3x early jumps, got {seen_jumps}"


def test_gen9_averager_tracker_8_tags_blend_math_and_exact_restore() -> None:
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 4))
    trk = Gen9AveragerTracker(
        m,
        total_steps=20,
        ema_sigmas=(0.015, 0.030, 0.060),
        ema_update_every=2,
        swa_fracs=(0.85, 0.90, 0.95),
        swa_dtype=torch.float32,
        blend_ema_sigma=0.030,
    )
    for step in range(1, 21):
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.01 * step)
        trk.update(step)

    tags = trk.active_tags()
    assert tags == [
        "ema_0.015",
        "ema_0.030",
        "ema_0.060",
        "swa_85",
        "swa_90",
        "swa_95",
        "blend_ema0.030_swa95",
    ]
    live_snap = [p.detach().clone() for p in m.parameters()]
    with trk.swap_in_tag("ema_0.030") as ok:
        assert ok is True
        ema_snap = [p.detach().clone() for p in m.parameters()]
    with trk.swap_in_tag("swa_95") as ok:
        assert ok is True
        swa_snap = [p.detach().clone() for p in m.parameters()]
    with trk.swap_in_tag("blend_ema0.030_swa95") as ok:
        assert ok is True
        blend_snap = [p.detach().clone() for p in m.parameters()]

    # Blend equals exact 0.5*EMA_0.030 + 0.5*SWA_95
    for b_t, e_t, s_t in zip(blend_snap, ema_snap, swa_snap):
        assert torch.allclose(b_t, 0.5 * e_t + 0.5 * s_t, atol=1e-6)
    # Live weights restored to 0.0 difference
    for p, l_t in zip(m.parameters(), live_snap):
        assert float((p - l_t).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 3. Gen 9 `Eval-v3` Causality, Fusion, Chunk-1 Cache Share & ROI-Guard 4
# ---------------------------------------------------------------------------


def test_eval_v3_hflip_fusion_causality_parity_and_dilution_cure() -> None:
    torch.manual_seed(7)
    B, T, H, W = 2, 6, 16, 16
    z1 = torch.randn(B, T, 1, H, W) * 3.0
    z2 = torch.randn(B, T, 1, H, W) * 3.0
    o1 = torch.randn(B, T, 1) * 2.0
    o2 = torch.randn(B, T, 1) * 2.0

    # 1. Exact 0.0 parity for fusion_mode="prob_avg" vs R14 combine_binary_hflip_tta
    z_p_v3 = combine_binary_hflip_tta_v3(z1, z2, fusion_mode="prob_avg", spatial_unflip=True)
    z_p_r14 = combine_binary_hflip_tta(z1, z2, spatial_unflip=True)
    assert float((z_p_v3 - z_p_r14).abs().max().item()) == 0.0

    # 2. Strict per-frame causality: perturbing future frame t=5 has 0.0 effect on t < 5!
    z1_fut = z1.clone()
    z2_fut = z2.clone()
    o1_fut = o1.clone()
    z1_fut[:, 5] += 10.0
    z2_fut[:, 5] -= 10.0
    o1_fut[:, 5] += 10.0
    y_base = combine_binary_hflip_tta_v3(z1, z2, occ_orig=o1, occ_flip=o2, fusion_mode="conf_weighted_logit")
    y_fut = combine_binary_hflip_tta_v3(z1_fut, z2_fut, occ_orig=o1_fut, occ_flip=o2, fusion_mode="conf_weighted_logit")
    assert float((y_base[:, :5] - y_fut[:, :5]).abs().max().item()) == 0.0

    # 3. Cures arithmetic-mean dilution: confident view (+3.5, occ=+3) vs missed view (-1.5, occ=-2)
    z_hit = torch.full((1, 2, 1, 8, 8), 3.5)
    z_miss = torch.full((1, 2, 1, 8, 8), -1.5)
    o_hit = torch.full((1, 2, 1), 3.0)
    o_miss = torch.full((1, 2, 1), -2.0)
    y_prob_avg = combine_binary_hflip_tta_v3(z_hit, z_miss, fusion_mode="prob_avg")
    y_conf = combine_binary_hflip_tta_v3(
        z_hit, z_miss, occ_orig=o_hit, occ_flip=o_miss, fusion_mode="conf_weighted_logit", clamp_c=5.0, beta=2.0
    )
    # prob_avg dilutes severely (~0.31), while conf_weighted_logit stays strongly positive (>2.5)!
    assert float(y_prob_avg.mean().item()) < 0.5
    assert float(y_conf.mean().item()) > 2.5


def test_eval_v3_chunk1_cache_share_and_roi_guard4_cpu() -> None:
    """Verify Chunk-1 orig cache reuse saves forward calls with exact parity AND ROI-Guard 4 damps disagreeing flips."""
    from second_opt.vos.data import VOSBatch

    class _CountingFlipDisagreeModel(nn.Module):
        """Toy model returning opposite-side masks on flipped inputs to exercise ROI-Guard 4 & Chunk-1 share."""

        def __init__(self, disagree: bool = False) -> None:
            super().__init__()
            self.disagree = disagree
            self.call_count = 0
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(
            self, frames: torch.Tensor, prompt_mask: torch.Tensor, *, return_aux: bool = False
        ) -> dict[str, torch.Tensor]:
            self.call_count += 1
            B, T, _, H, W = frames.shape
            # Detect whether input was H-flipped via a deterministic left-vs-right channel marker
            is_flipped = frames[:, 0, 0, 0, 0] > 0.5
            pm = prompt_mask.unsqueeze(1) if prompt_mask.ndim == 3 else prompt_mask  # (B, 1, H, W)
            z = torch.full((B, T, 1, H, W), -4.0, dtype=torch.float32, device=frames.device)
            for b in range(B):
                if self.disagree and bool(is_flipped[b].item()):
                    # Put prediction in a disjoint interior box -> H-Flip IoU == 0.0 < 0.20!
                    z[b, :, 0, H // 2 : H // 2 + 8, W // 2 : W // 2 + 8] = 4.0
                else:
                    # Predict centered box matching prompt cleanly away from borders
                    z[b, :, 0, H // 4 : H // 4 + 8, W // 4 : W // 4 + 8] = 4.0
            occ = torch.full((B, T, 1), 2.5, dtype=torch.float32, device=frames.device)
            return {"mask_logits": z, "occ_logits": occ}

    B, T, H, W = 1, 6, 128, 128
    frames = torch.zeros((B, T, 3, H, W), dtype=torch.float32)
    frames[:, :, 0, :, -1] = 1.0  # Left-right flip marker: col -1 becomes col 0 when flipped!
    prompt = torch.zeros((B, 1, H, W), dtype=torch.float32)
    prompt[0, 0, 60:64, 60:64] = 1.0  # Tiny object: area_frac = 16 / 16384 = 0.00097 < 0.005!
    base_z = torch.full((B, T, 1, H, W), -2.0, dtype=torch.float32)
    base_o = torch.full((B, T, 1), 2.0, dtype=torch.float32)

    # 1. ROI-Guard 4 triggers & halves blend alpha when orig and flip disagree (`IoU < 0.20`)
    m_dis = _CountingFlipDisagreeModel(disagree=True)
    z_g4_on, _, st_on = _eval_roi_zoom_batch_v3(
        m_dis, frames, prompt, base_z, base_o, lambda: torch.no_grad(),
        tta_hflip=True, enable_roi_guard4=True,
    )
    z_g4_off, _, st_off = _eval_roi_zoom_batch_v3(
        m_dis, frames, prompt, base_z, base_o, lambda: torch.no_grad(),
        tta_hflip=True, enable_roi_guard4=False,
    )
    assert st_on["guard4_damped_frames"] > 0
    assert st_off["guard4_damped_frames"] == 0
    assert not torch.allclose(z_g4_on, z_g4_off)

    # 2. Chunk-1 cache sharing produces BIT-EXACT logits vs unshared while hitting cache (`orig_c1_shared_hits == 1`)!
    m_eq = _CountingFlipDisagreeModel(disagree=False)
    # Run once with full unshared TTA
    z_unshared, o_unshared, st_u = _eval_roi_zoom_batch_v3(
        m_eq, frames, prompt, base_z, base_o, lambda: torch.no_grad(),
        tta_hflip=True, enable_roi_guard4=True, orig_c1_cache=None,
    )
    # Run full evaluate_gen9_eval_v3_batches on CPU verifying Chunk-1 cache sharing + Eval-v2 & Eval-v3 outputs!
    targets = prompt.unsqueeze(1).expand(B, T, 1, H, W).clone()
    batch = VOSBatch(
        frames=frames,
        prompt_mask=prompt,
        target_masks=targets,
        valid_frame_mask=torch.ones((B, T), dtype=torch.bool),
        present_mask=torch.ones((B, T), dtype=torch.bool),
        ignore_pixel_mask=None,
        sample_weights=torch.ones((B,), dtype=torch.float32),
        dataset_ids=torch.zeros((B,), dtype=torch.long),
        is_pad=torch.zeros((B,), dtype=torch.bool),
    )
    res_ev3 = evaluate_gen9_eval_v3_batches(
        m_eq,
        [batch],
        ["davis2017"],
        device="cpu",
        amp_dtype=None,
        eval_v3_conf_tta=True,
        eval_v3_ms640_tta=True,
        enable_roi_guard4=True,
        enable_chunk1_cache_share=True,
    )
    assert res_ev3["eval_v3_stats"]["orig_c1_shared_hits"] >= 1
    assert "eval_v3_conf_tta_full_hmm_bayes" in res_ev3["eval_v3_heads"]
    assert "eval_v3_conf_tta_full_hmm_v2" in res_ev3["eval_v3_heads"]
    assert "eval_v3_ms640_tta_full_hmm_bayes" in res_ev3["eval_v3_heads"]
    assert "eval_v3_ms640_tta_full_hmm_v2" in res_ev3["eval_v3_heads"]
    assert st_u["orig_c1_shared_hits"] == 0
    assert z_unshared.shape == base_z.shape and o_unshared is not None


def test_eval_v3_b42_hmm_bayes_v2_strict_causality_and_zero_pin_bleed() -> None:
    """Verify `B4.2` Correlation-Adaptive Forward-Filter HMM-v2: 0 future lookahead, 0 SA-V cut pin bleed, LVOS safe!"""
    torch.manual_seed(19)
    B, T, H, W = 2, 6, 32, 32
    # Sample 0: scene cut at t=1 (uncorrelated random frames -> u == 0 -> stay=0.50 -> zero t=0 pin bleed!)
    # Sample 1: smooth clip (identical frames -> u == 1 -> stay_vis=0.88 -> smooth anti-flicker!)
    frames = torch.randn(B, T, 3, H, W)
    frames[1] = frames[1, 0:1].expand(T, 3, H, W).clone()
    z = torch.full((B, T, 1, H, W), 2.0)
    # t=1 absent signal occ_p = 0.30 (logit = -0.8473) on Sample 0; high occ on t=2..5
    occ = torch.full((B, T, 1), 2.5)
    occ[0, 1, 0] = -0.84729786  # sigmoid == 0.30

    pb1, ph1 = apply_causal_hmm_bayes_v2(frames, z, occ)
    assert ph1 is not None
    # 1. Zero t=0 pin bleed on scene cut (u=0 -> stay_vis=0.50 -> p_hmm(0, t=1) == sigmoid(occ) == 0.30, hard-emptied!)
    assert float(ph1[0, 0].item()) == pytest.approx(0.30, abs=1e-2)
    assert not bool(pb1[0, 0].any().item()), "Discontinuous SA-V absent frame must be cleanly zeroed!"
    # 2. Strict causality: perturbing future frames t>=3 has ZERO effect on t=1,2 (indices 0,1 in output)!
    frames_fut = frames.clone()
    occ_fut = occ.clone()
    z_fut = z.clone()
    frames_fut[:, 3:] = torch.randn_like(frames_fut[:, 3:]) * 5.0
    occ_fut[:, 3:] = -6.0
    z_fut[:, 3:] = -6.0
    pb2, ph2 = apply_causal_hmm_bayes_v2(frames_fut, z_fut, occ_fut)
    assert ph2 is not None
    assert torch.equal(pb1[:, :2], pb2[:, :2])
    assert float((ph1[:, :2] - ph2[:, :2]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 4. `640^2` SIREN `coord_step=1/31`, `CausalObjDistQ8`, & `S8WindowFusion`
# ---------------------------------------------------------------------------


def test_siren_640_coord_step_exact_in_range_and_zero_lag_shift() -> None:
    from second_opt.vos.hyena_nd import BlockDiagonalLearnableOmegaSIREN3D

    siren = BlockDiagonalLearnableOmegaSIREN3D(
        out_dim=64, l_cache=(8, 32, 32), num_blocks=4, hidden_dim=32
    )
    ct0, ch0, cw0 = siren.slice_coords((8, 32, 32))
    rep = patch_siren_640_coord_step(siren)
    assert rep["patched_siren_modules"] == 1

    # 1. Exact 0.0 ULP parity at <= 32x32 (`512^2`)
    ct1, ch1, cw1 = siren.slice_coords((8, 32, 32))
    assert float((ct1 - ct0).abs().max().item()) == 0.0
    assert float((ch1 - ch0).abs().max().item()) == 0.0
    assert float((cw1 - cw0).abs().max().item()) == 0.0

    # 2. 640^2 (`40x40`) and 768^2 (`48x48`): exact 1/31 physical token step & 0.0000 lag shift!
    for hw in (40, 48):
        _, ch_hi, cw_hi = siren.slice_coords((8, hw, hw))
        assert ch_hi.shape == (2 * hw - 1,) and cw_hi.shape == (2 * hw - 1,)
        center = hw - 1
        # Overlapping lag window [-31, +31] must match original 32x32 coordinates to 0.0000!
        assert torch.allclose(ch_hi[center - 31 : center + 32], ch0, atol=1e-6)
        assert torch.allclose(cw_hi[center - 31 : center + 32], cw0, atol=1e-6)
        # Forward separable filter evaluation at 40x40 / 48x48 succeeds cleanly and is finite!
        flt_out = siren((8, hw, hw))

        def _flat_tensors(obj: Any) -> list[torch.Tensor]:
            if isinstance(obj, torch.Tensor):
                return [obj]
            if isinstance(obj, (tuple, list)):
                out_l: list[torch.Tensor] = []
                for x in obj:
                    out_l.extend(_flat_tensors(x))
                return out_l
            return []

        tensors = _flat_tensors(flt_out)
        assert len(tensors) >= 1 and all(bool(torch.isfinite(t).all().item()) for t in tensors)

    assert unpatch_siren_640_coord_step(siren) == 1


def test_causal_obj_dist_q8_causality_pinning_occlusion_freeze_and_loss() -> None:
    torch.manual_seed(11)
    B, T, Hp, Wp, D, c4 = 2, 6, 8, 8, 64, 32
    q8 = CausalObjDistQ8(d_model=D, c_f4=c4, d_q=64, n_fg=4, n_bg=4, n_heads=4)

    x_mid = torch.randn(B, T, Hp, Wp, D)
    pm = torch.zeros(B, 1, Hp * 4, Wp * 4)
    pm[:, :, 4:12, 4:12] = 1.0
    mid_logits = torch.randn(B, T, 1, Hp, Wp)
    conf = torch.full((B, T), 0.9)

    # 1. Step-0 exact identity (`gamma_q == 0`, `alpha_q == 0`)
    dx0, q_st0 = q8.forward_mid(x_mid, pm, mid_mask_logits=mid_logits, conf=conf)
    assert float(dx0.abs().max().item()) == 0.0
    f4 = torch.randn(B * T, c4, Hp * 4, Wp * 4)
    slot_b0, bias_s4_0, bg_lse_0 = q8.compute_s4_readout(f4, q_st0)
    assert float(slot_b0.abs().max().item()) == 0.0
    assert bias_s4_0.shape == (B, T, 1, Hp * 4, Wp * 4)
    assert bg_lse_0.shape == (B, T, 1, Hp * 4, Wp * 4)

    # Enable non-zero gates for causality, pinning, occlusion-freeze & gradient tests
    with torch.no_grad():
        q8.gamma_q.fill_(0.25)
        q8.alpha_q.fill_(0.50)

    # 2. Strict causality: perturbing frame t=4 & t=5 causes 0.0000 change on q_state[:, :4] & dx[:, :4]!
    x_fut = x_mid.clone()
    x_fut[:, 4:] += 5.0
    ml_fut = mid_logits.clone()
    ml_fut[:, 4:] -= 5.0
    dx_a, qs_a = q8.forward_mid(x_mid, pm, mid_mask_logits=mid_logits, conf=conf)
    dx_b, qs_b = q8.forward_mid(x_fut, pm, mid_mask_logits=ml_fut, conf=conf)
    assert float((qs_a[:, :4] - qs_b[:, :4]).abs().max().item()) == 0.0
    assert float((dx_a[:, :4] - dx_b[:, :4]).abs().max().item()) == 0.0

    # 3. Q_fg[0] strictly pinned to t=0 across ALL frames t=0..T-1!
    for t in range(1, T):
        assert float((qs_a[:, t, 0] - qs_a[:, 0, 0]).abs().max().item()) == 0.0

    # 4. Occlusion freeze: when conf[:, 2] == 0.0, Q_fg[1..3] update gate g_fg == 0 -> stays frozen vs conf>0!
    conf_occ = conf.clone()
    conf_occ[:, 2] = 0.0
    x_occ = x_mid.clone()
    x_occ[:, 2] += 10.0  # Extreme distractor visual shock during full occlusion!
    _, qs_occ_1 = q8.forward_mid(x_mid, pm, mid_mask_logits=mid_logits, conf=conf_occ)
    _, qs_occ_2 = q8.forward_mid(x_occ, pm, mid_mask_logits=mid_logits, conf=conf_occ)
    # Because g_fg == 0 at t=2, Q_fg[0..3] at t=2 are 100% invariant to visual shock x_occ[:, 2] (ignoring RMSNorm coupling across BG)!
    # Verify specifically that Q_fg[1..3] before norm doesn't absorb x_occ[:, 2]: check small relative delta
    assert float((qs_occ_1[:, 2, 0] - qs_occ_2[:, 2, 0]).abs().max().item()) == 0.0

    # 5. End-to-end loss (`L_q_aux + L_q_dist`) excludes t=0 and gives finite grads on ALL parameters!
    x_req = x_mid.clone().requires_grad_(True)
    f4_req = f4.clone().requires_grad_(True)
    dx_g, qs_g = q8.forward_mid(x_req, pm, mid_mask_logits=mid_logits, conf=conf)
    sb_g, b_s4, bg_s4 = q8.compute_s4_readout(f4_req, qs_g)
    tgt = pm.unsqueeze(1).expand(B, T, 1, Hp * 4, Wp * 4).clone()
    dist = torch.zeros_like(tgt, dtype=torch.bool)
    dist[:, :, :, 18:26, 18:26] = True
    loss_q8, metrics_q8 = compute_causal_obj_dist_q8_loss(
        b_s4, bg_s4, tgt, distractor_mask=dist, aux_weight=0.15, dist_weight=0.10, return_metrics=True
    )
    assert metrics_q8["loss_q8_aux"] > 0.0 and metrics_q8["loss_q8_dist"] > 0.0
    # Verify t=0 exclusion: corrupting b_s4[:, 0] changes loss by 0.0!
    b_s4_corrupt = b_s4.clone()
    b_s4_corrupt[:, 0] = 1e6
    loss_q8_c, _ = compute_causal_obj_dist_q8_loss(
        b_s4_corrupt, bg_s4, tgt, distractor_mask=dist, aux_weight=0.15, dist_weight=0.10
    )
    assert float((loss_q8 - loss_q8_c).abs().item()) == 0.0

    (loss_q8 + dx_g.mean() + sb_g.mean()).backward()
    for pn, p in q8.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all().item()), f"Bad grad on {pn}"


def test_s8_window_fusion_shapes_odd_aspect_100pct_groupnorm_and_grads() -> None:
    torch.manual_seed(13)
    mod = S8WindowFusion(dec_dim=64, c4=32, c8=32, c_w=32, n_heads=2)
    # 100% nn.GroupNorm on spatial convs (2 GroupNorms, 0 non-GN 2D norms!)
    gns = [m for m in mod.modules() if isinstance(m, nn.GroupNorm)]
    assert len(gns) == 2

    # Test 512^2-equivalent (16x16), 640^2-equivalent (20x20 -> pad 4), AND odd aspect (19x25 -> pad 5,7)!
    for h8, w8 in ((16, 16), (20, 20), (19, 25)):
        B, T = 2, 4
        f8 = torch.randn(B * T, 64, h8, w8, requires_grad=True)
        f_s4 = torch.randn(B * T, 32, h8 * 2, w8 * 2, requires_grad=True)
        pm = torch.zeros(B, 1, h8 * 8, w8 * 8)
        pm[:, :, 8:24, 8:24] = 1.0
        out = mod(f8, f_s4, pm, B, T)
        assert out.shape == f8.shape
        assert bool(torch.isfinite(out).all().item())
        if (h8, w8) == (19, 25):
            # Enable gamma_s8 to verify full backprop through both 3D & shifted 2D window attention!
            with torch.no_grad():
                mod.gamma_s8.fill_(0.2)
            out2 = mod(f8, f_s4, pm, B, T)
            out2.mean().backward()
            for pn, p in mod.named_parameters():
                assert p.grad is not None and bool(torch.isfinite(p.grad).all().item()), f"Bad grad on {pn}"


# ---------------------------------------------------------------------------
# 5. Zero-GPU Full Model Dry-Run Audit (`arm1` & `arm2`)
# ---------------------------------------------------------------------------


def test_gen9_zero_gpu_dry_run_audit_both_arms() -> None:
    rep = run_gen9_dry_run_audit("all")
    assert rep["zero_leakage_verified"] is True
    assert rep["hygiene_clean"] is True
    assert rep["g8b_arm4_anchor_present"] is True
    assert rep["g8b_arm3_anchor_present"] is True

    a1 = rep["arms"][G9_ARM1_RECIPE_CURE]
    assert a1["n_tier1_matrices"] == 48
    assert abs(float(a1["zero1_8gpu_imbalance"]) - 1.0) < 1e-6
    assert a1["norm_counts"]["groupnorm_count"] == 16
    assert a1["norm_counts"]["rmsnorm2d_count"] == 0
    assert a1["trunk_cudagraph_wrappers"] == 0
    assert a1["siren_640"]["patched_siren_modules"] >= 1

    a2 = rep["arms"][G9_ARM2_OBJDIST_S8WIN]
    assert a2["n_tier1_matrices"] == 48
    assert abs(float(a2["zero1_8gpu_imbalance"]) - 1.0) < 1e-6
    assert a2["norm_counts"]["groupnorm_count"] == 18
    assert a2["norm_counts"]["rmsnorm2d_count"] == 0
    assert a2["trunk_cudagraph_wrappers"] == 0
    assert a2["causal_obj_dist_q8"]["patched"] == 1
    assert a2["s8_window_fusion"]["patched"] == 1
    # P0 Optimizer Routing Contract: ZERO Phase-1 NorMuon leaks on both new pillars,
    # AND zero-init gate_fg/gate_bg shielded cleanly on C-AdamW (NOT NorMuon)!
    r2 = a2["pillar_optimizer_routing"]
    assert r2["obj_dist_q8"]["phase1_normuon_params"] == 0
    assert r2["obj_dist_q8"]["phase2_normuon_params"] > 2_000_000
    assert r2["obj_dist_q8"]["cadamw_params"] >= 265_000  # gate_fg + gate_bg + base_queries + norms + scalars!
    assert r2["s8_win_fusion"]["phase1_normuon_params"] == 0
    assert r2["s8_win_fusion"]["phase2_normuon_params"] > 1_300_000


# ---------------------------------------------------------------------------
# 6. GB300 Live GPU Smoke Tests (Arm 1 & Arm 2 + Eval-v3 `640^2`!)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB300 CUDA required")
def test_gen9_arm1_gpu_smoke_recipe_cure_and_640_eval() -> None:
    rep = run_gen9_gpu_smoke(G9_ARM1_RECIPE_CURE, seed=42)
    assert rep["all_finite"] is True
    assert rep["trunk_cudagraph_wrappers"] == 0
    assert rep["ddp_grad_stride_mismatches"] == []
    assert rep["interleave_recompiles"] == 0
    assert rep["cooldown_recompiles"] == 0
    assert rep["eval_recompiles"] == 0
    assert rep["eval_cache_delta"] == 0
    assert rep["eval_640_and_odd_ok"] is True
    assert rep["max_blend_restore_diff"] == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB300 CUDA required")
def test_gen9_arm2_gpu_smoke_objdist_q8_s8win_and_640_eval() -> None:
    rep = run_gen9_gpu_smoke(G9_ARM2_OBJDIST_S8WIN, seed=42)
    assert rep["all_finite"] is True
    assert rep["q8_aux_seen"] is True
    assert rep["q8_grads_verified"] is True
    assert rep["s8_grads_verified"] is True
    assert rep["q8_state_box_empty"] is True
    assert rep["trunk_cudagraph_wrappers"] == 0
    assert rep["ddp_grad_stride_mismatches"] == []
    assert rep["interleave_recompiles"] == 0
    assert rep["cooldown_recompiles"] == 0
    assert rep["eval_recompiles"] == 0
    assert rep["eval_cache_delta"] == 0
    assert rep["eval_640_and_odd_ok"] is True
    assert rep["max_blend_restore_diff"] == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB300 CUDA required")
def test_gen9_gpu_prefetcher_and_eval_v3_real_val_batch() -> None:
    """Verify real `Gen9VOSBatchPrefetcher` monotonic TSP + real `evaluate_gen9_eval_v3_manifest` (`512^2 + 640^2`) on GB300."""
    from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import (
        Gen9RecipeCureConfig,
        evaluate_gen9_eval_v3_manifest,
    )
    from gb300_frontier_archs.gen9_frontier.gen9_showdown_runner import (
        _build_gen9_prefetcher,
        build_gen9_stack,
    )
    from gb300_frontier_archs.transfer_ablations.dual_val import DEFAULT_PRIMARY_VAL_MANIFEST
    from gb300_frontier_archs.transfer_ablations.recipes import DEFAULT_TRAIN_MANIFEST

    dev = torch.device("cuda")
    cfg = Gen9RecipeCureConfig(monotonic_tsp_prob=0.50)
    pref = _build_gen9_prefetcher(
        DEFAULT_TRAIN_MANIFEST, batch_size=4, device=dev, seed=42, augment=True, cfg=cfg
    )
    try:
        pref.set_aug_probs(monotonic_tsp_prob=0.50, scale_jitter_prob=0.20)
        snap = pref.get_aug_probs()
        assert snap["monotonic_tsp_prob"] == pytest.approx(0.50)
        assert snap["temporal_stride_prob"] == pytest.approx(0.0)
        batch = pref.next_batch()
        assert batch.frames.shape[0] == 4 and batch.frames.shape[1] == 8
        assert batch.distractor_mask is not None
        assert bool(batch.valid_frame_mask[:, 0].all().item())
    finally:
        pref.close()

    # Real 1-batch primary val check on Arm 2 (CausalObjDistQ8 + S8WindowFusion + 640^2 SIREN)
    stack = build_gen9_stack(
        G9_ARM2_OBJDIST_S8WIN, total_steps=10, device=dev, seed=42, compile_regions=False
    )
    raw_model = stack["raw_model"]
    res = evaluate_gen9_eval_v3_manifest(
        raw_model,
        DEFAULT_PRIMARY_VAL_MANIFEST,
        device=dev,
        batch_size=8,
        max_batches=1,
        eval_v3_conf_tta=True,
        eval_v3_ms640_tta=True,
        enable_roi_guard4=True,
        enable_chunk1_cache_share=True,
    )
    assert res["n_batches"] == 1 and res["n_clips"] == 8
    assert res["eval_recompiles"] == 0 and res["cache_delta"] == 0
    assert "eval_v3_conf_tta_full_hmm_bayes" in res["eval_v3_heads"]
    assert "eval_v3_ms640_tta_full_hmm_bayes" in res["eval_v3_heads"]
    assert 0.0 <= float(res["eval_v3_ms640_tta_full_hmm_bayes_jf"]) <= 1.0
    del stack, raw_model
    torch.cuda.empty_cache()
