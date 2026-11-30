"""Exhaustive CPU causality (`t_pert in 1..15`), `#708` peak-filtered `1x1/2x2` centroid parity,
windowing invariants, multi-arm comparator, & GB300 zero-recompile tests for
`gb300_frontier_archs/gen9_frontier/eval_v35_t16_causal_memory.py` (`#723`).
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from gb300_frontier_archs.gen9_frontier.eval_v3_b43_roizoom import (
    EvalV3B43Config,
    build_causal_tracked_roi_tubes,
)
from gb300_frontier_archs.gen9_frontier.eval_v35_t16_causal_memory import (
    EvalV35T16Config,
    build_t0_anchored_windows,
    evaluate_eval_v35_t16_comparator,
    evaluate_long_video_causal_v35,
    forward_t0_anchored_windows_e2a,
    fuse_causal_multi_predictions,
)


# ---------------------------------------------------------------------------
# 1. Static Hygiene & Complete Import Verification
# ---------------------------------------------------------------------------


def test_eval_v35_static_hygiene_and_all_imports() -> None:
    mod_path = (
        Path(__file__).resolve().parent.parent
        / "gen9_frontier"
        / "eval_v35_t16_causal_memory.py"
    )
    assert mod_path.is_file()
    src = mod_path.read_text()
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
                hits.append(f"{mod_path.name}:{lineno}:{tok}")
    assert not hits, f"Forbidden tokens found in eval_v35_t16_causal_memory.py: {hits}"

    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            mod = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(mod, alias.name), f"Missing symbol {node.module}.{alias.name}"


# ---------------------------------------------------------------------------
# 2. `t=0`-Anchored Overlapping Window Layout Invariants
# ---------------------------------------------------------------------------


def test_build_t0_anchored_windows_invariants_arbitrary_t() -> None:
    # Exact #723 T=16 layout: [0, 1..7], [0, 5..11], [0, 9..15]
    w16 = build_t0_anchored_windows(16, window_t=8, overlap=3)
    assert w16 == [
        (0, 1, 2, 3, 4, 5, 6, 7),
        (0, 5, 6, 7, 8, 9, 10, 11),
        (0, 9, 10, 11, 12, 13, 14, 15),
    ]

    for t_len in (1, 2, 4, 7, 8, 9, 12, 16, 18, 20, 24, 33, 64):
        for ov in (0, 2, 3, 5):
            wins = build_t0_anchored_windows(t_len, window_t=8, overlap=ov)
            assert len(wins) >= 1
            seen_frames: set[int] = set()
            seen_wins: set[tuple[int, ...]] = set()
            exp_len = min(t_len, 8)
            for w in wins:
                assert w[0] == 0, f"Window must pin t=0 at slot 0: {w}"
                assert len(w) == exp_len, f"Expected len {exp_len}, got {len(w)} for T={t_len}"
                for k in range(1, len(w)):
                    assert w[k] > w[k - 1], f"Non-increasing window breaks causality: {w}"
                assert w not in seen_wins, f"Duplicate window {w}"
                seen_wins.add(w)
                seen_frames.update(w)
            assert seen_frames == set(range(t_len)), f"Uncovered frames for T={t_len}, ov={ov}"


# ---------------------------------------------------------------------------
# 3. Causal Confidence-Weighted Clamped-Logit Multi-Prediction Fusion
# ---------------------------------------------------------------------------


def test_fuse_causal_multi_predictions_math_causality_and_dilution_cure() -> None:
    torch.manual_seed(31)
    B, T, H, W = 2, 8, 16, 16
    z1 = torch.randn(B, T, 1, H, W) * 3.0
    z2 = torch.randn(B, T, 1, H, W) * 3.0
    o1 = torch.randn(B, T, 1) * 2.0
    o2 = torch.randn(B, T, 1) * 2.0

    # 1. M == 1 exact identity
    z_id, o_id = fuse_causal_multi_predictions([(z1, o1)])
    assert torch.equal(z_id, z1) and o_id is not None and torch.equal(o_id, o1)

    # 2. Outlier immunity + dilution cure: confident (+4.0, occ=+3.0) vs drifted (-1.5, occ=-2.0)
    z_good = torch.full((1, 2, 1, 8, 8), 4.0)
    z_bad = torch.full((1, 2, 1, 8, 8), -1.5)
    o_good = torch.full((1, 2, 1), 3.0)
    o_bad = torch.full((1, 2, 1), -2.0)
    zf, of = fuse_causal_multi_predictions(
        [(z_good, o_good), (z_bad, o_bad)], clamp_c=5.0, beta=2.0
    )
    assert float(zf.mean().item()) > 3.0  # Strongly favors confident reappearance view!
    assert of is not None and float(of.mean().item()) == pytest.approx(0.5, abs=1e-5)  # Symmetric occ mean

    # 3. Outlier clamping at [-C, C]
    z_huge = torch.full((1, 2, 1, 8, 8), 40.0)
    z_out, _ = fuse_causal_multi_predictions([(z_huge, o_good), (z_bad, o_bad)], clamp_c=5.0, beta=2.0)
    assert float(z_out.max().item()) <= 5.0 + 1e-6

    # 4. Works with 2D occ_logits (B, T) and occ_logits=None
    z_2d, o_2d = fuse_causal_multi_predictions([(z1, o1.squeeze(-1)), (z2, o2.squeeze(-1))])
    assert z_2d.shape == z1.shape and o_2d is not None and o_2d.shape == (B, T)
    z_no_occ, o_no_occ = fuse_causal_multi_predictions([(z1, None), (z2, None)])
    assert z_no_occ.shape == z1.shape and o_no_occ is None

    # 5. Strict per-frame causality across ALL t_pert in 1..T-1
    y0, oy0 = fuse_causal_multi_predictions([(z1, o1), (z2, o2)])
    assert oy0 is not None
    for t_pert in range(1, T):
        z1_p, z2_p, o1_p, o2_p = z1.clone(), z2.clone(), o1.clone(), o2.clone()
        z1_p[:, t_pert:] += 15.0
        z2_p[:, t_pert:] -= 15.0
        o1_p[:, t_pert:] -= 10.0
        o2_p[:, t_pert:] += 10.0
        yp, oyp = fuse_causal_multi_predictions([(z1_p, o1_p), (z2_p, o2_p)])
        assert oyp is not None
        assert float((y0[:, :t_pert] - yp[:, :t_pert]).abs().max().item()) == 0.0
        assert float((oy0[:, :t_pert] - oyp[:, :t_pert]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 4. Exhaustive `t_pert in 1..15` `0.0`-Leak Causality Proof Across ALL Arms!
# ---------------------------------------------------------------------------


class _CausalWindowTrackingToyVOS(nn.Module):
    """Strictly-causal toy VOS model recording every input `T` length seen."""

    def __init__(self) -> None:
        super().__init__()
        self.seen_t_lengths: list[int] = []
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(
        self, frames: torch.Tensor, prompt_mask: torch.Tensor, *, return_aux: bool = False
    ) -> dict[str, torch.Tensor]:
        B, T, _, H, W = frames.shape
        self.seen_t_lengths.append(int(T))
        # Causal cumulative EMA along temporal axis ONLY (frame k sees ONLY 0..k!)
        c_sum = torch.cumsum(frames[:, :, 0:1].float(), dim=1)
        denom = torch.arange(1, T + 1, device=frames.device, dtype=torch.float32).view(1, T, 1, 1, 1)
        feat = c_sum / denom
        # Blend prompt spatial prior causally with running feature so objects move cleanly
        pm = prompt_mask.unsqueeze(1) if prompt_mask.ndim == 3 else prompt_mask  # (B, 1, H, W)
        z = -3.0 + 4.5 * torch.sigmoid(feat) + 2.5 * pm.unsqueeze(1).float()
        # Keep outer 6px border negative so Guard 1 doesn't mask causal signals
        z[:, :, :, :6, :] = -4.0
        z[:, :, :, -6:, :] = -4.0
        z[:, :, :, :, :6] = -4.0
        z[:, :, :, :, -6:] = -4.0
        occ = 1.2 + 0.8 * feat.mean(dim=(-3, -2, -1)).unsqueeze(-1)
        return {"mask_logits": z, "occ_logits": occ}


def test_eval_v35_exhaustive_causality_t_pert_1_to_15_all_arms() -> None:
    torch.manual_seed(43)
    B, T, H, W = 2, 16, 64, 64
    b43_small = EvalV3B43Config(
        crop_size_ultra=32,
        crop_size_tiny=32,
        crop_size_medium=48,
        max_crop_size=48,
        feather_px=2,
    )
    cfg = EvalV35T16Config(
        window_t=8,
        window_overlap=3,
        b43_cfg=b43_small,
        enable_b43=True,
        tta_hflip=True,
    )
    frames = torch.randn(B, T, 3, H, W)
    prompt = torch.zeros(B, 1, H, W)
    prompt[0, 0, 12:16, 12:16] = 1.0  # 16/4096 = 0.39% (<0.5% tiny)
    prompt[1, 0, 28:34, 28:34] = 1.0  # 36/4096 = 0.88% (0.5-1.0% medium-tiny)

    model = _CausalWindowTrackingToyVOS()

    # Verify Arm 3 (`t8win_e2a_b42_b43`) NEVER invokes model with T != 8!
    model.seen_t_lengths.clear()
    r3_base = evaluate_long_video_causal_v35(
        model, frames, prompt, lambda: torch.no_grad(), mode="t8win_e2a_b42_b43", cfg=cfg
    )
    assert model.seen_t_lengths and all(tl == 8 for tl in model.seen_t_lengths), (
        f"Arm 3 must run strictly at T=8, saw {set(model.seen_t_lengths)}"
    )

    # Compute baseline outputs for ALL 4 production modes + bare windowing
    modes = ("t16_e2a_b42_b43", "t8win_e2a_b42_b43", "mh_pre_b43", "mh_post_b43")
    base_res = {
        m: evaluate_long_video_causal_v35(
            model, frames, prompt, lambda: torch.no_grad(), mode=m, cfg=cfg
        )
        for m in modes
    }
    w_z0, w_o0, _ = forward_t0_anchored_windows_e2a(
        model, frames, prompt, lambda: torch.no_grad(), cfg=cfg
    )

    # Exhaustive EVERY single t_pert in 1..15!
    for t_pert in range(1, T):
        fr_p = frames.clone()
        fr_p[:, t_pert:] = torch.randn_like(fr_p[:, t_pert:]) * 10.0

        # 1. Bare t=0-anchored overlapping T=8 windowing
        w_zp, w_op, _ = forward_t0_anchored_windows_e2a(
            model, fr_p, prompt, lambda: torch.no_grad(), cfg=cfg
        )
        assert float((w_z0[:, :t_pert] - w_zp[:, :t_pert]).abs().max().item()) == 0.0, (
            f"Windowing mask causality leak at t_pert={t_pert}"
        )
        assert w_o0 is not None and w_op is not None
        assert float((w_o0[:, :t_pert] - w_op[:, :t_pert]).abs().max().item()) == 0.0, (
            f"Windowing occ causality leak at t_pert={t_pert}"
        )

        # 2. All 4 full Eval-v3.5 modes (E2a + B4.3 + B4.2)!
        for m in modes:
            rp = evaluate_long_video_causal_v35(
                model, fr_p, prompt, lambda: torch.no_grad(), mode=m, cfg=cfg
            )
            rb = base_res[m]
            assert float((rb["mask_logits"][:, :t_pert] - rp["mask_logits"][:, :t_pert]).abs().max().item()) == 0.0, (
                f"{m} mask_logits causality leak at t_pert={t_pert}"
            )
            assert rb["occ_logits"] is not None and rp["occ_logits"] is not None
            assert float((rb["occ_logits"][:, :t_pert] - rp["occ_logits"][:, :t_pert]).abs().max().item()) == 0.0, (
                f"{m} occ_logits causality leak at t_pert={t_pert}"
            )
            if t_pert > 1:
                assert torch.equal(rb["pred_bool"][:, : t_pert - 1], rp["pred_bool"][:, : t_pert - 1]), (
                    f"{m} pred_bool (B4.2) causality leak at t_pert={t_pert}"
                )

    # Also verify arbitrary multi-chunk T=20 (4 windows of T=8) stays strictly T=8 & causal!
    fr20 = torch.randn(1, 20, 3, H, W)
    pm20 = prompt[:1]
    model.seen_t_lengths.clear()
    r20_0 = evaluate_long_video_causal_v35(
        model, fr20, pm20, lambda: torch.no_grad(), mode="t8win_e2a_b42_b43", cfg=cfg
    )
    assert all(tl == 8 for tl in model.seen_t_lengths)
    for t_pert in (1, 5, 9, 13, 17, 19):
        fr20_p = fr20.clone()
        fr20_p[:, t_pert:] = torch.randn_like(fr20_p[:, t_pert:]) * 8.0
        r20_p = evaluate_long_video_causal_v35(
            model, fr20_p, pm20, lambda: torch.no_grad(), mode="t8win_e2a_b42_b43", cfg=cfg
        )
        assert float((r20_0["mask_logits"][:, :t_pert] - r20_p["mask_logits"][:, :t_pert]).abs().max().item()) == 0.0
        if t_pert > 1:
            assert torch.equal(r20_0["pred_bool"][:, : t_pert - 1], r20_p["pred_bool"][:, : t_pert - 1])


# ---------------------------------------------------------------------------
# 5. `#708` Peak-Filtered `1x1` / `2x2` Centroid Parity Across `T=16` Double Occlusion
# ---------------------------------------------------------------------------


def test_eval_v35_t16_peak_filtered_1x1_2x2_centroid_parity() -> None:
    B, T, H, W = 4, 16, 512, 512
    prompt = torch.zeros((B, 1, H, W), dtype=torch.float32)
    prompt[:, 0, 40:44, 40:44] = 1.0  # 16 px < 0.2% -> base_s = 192

    base_z = torch.full((B, T, 1, H, W), -3.0, dtype=torch.float32)
    base_o = torch.full((B, T, 1), 3.0, dtype=torch.float32)

    # Gap 1: t=3..4 occluded; Reappear at (450, 450) on t=5..9; Gap 2: t=10..11 occluded; Reappear at (60, 440) on t=12..15
    base_o[:, 3:5, 0] = -4.0
    base_o[:, 10:12, 0] = -4.0
    base_z[:, 1:3, 0, 40:44, 40:44] = 4.0

    # Clip 0: 1x1 visible (z=+2.0)
    base_z[0, 5:10, 0, 450, 450] = 2.0
    base_z[0, 12:16, 0, 60, 440] = 2.0
    # Clip 1: 2x2 visible (z=+0.5)
    base_z[1, 5:10, 0, 450:452, 450:452] = 0.5
    base_z[1, 12:16, 0, 60:62, 440:442] = 0.5
    # Clip 2: 2x2 dim (z=-0.4 -> p=0.401 >= 0.30, < 0.50!)
    base_z[2, 5:10, 0, 450:452, 450:452] = -0.4
    base_z[2, 12:16, 0, 60:62, 440:442] = -0.4
    # Clip 3: 20x20 E2a-clamped C=5.0 flat plateau
    base_z[3, 5:10, 0, 440:460, 440:460] = 5.0
    base_z[3, 12:16, 0, 50:70, 430:450] = 5.0

    tubes = build_causal_tracked_roi_tubes(prompt, base_z, base_o, cfg=EvalV3B43Config())
    assert len(tubes) == 4
    for b_idx, tb in enumerate(tubes):
        # Gap 1 (t=3,4) and Gap 2 (t=10,11) expanded cleanly (no snap during occlusion)
        assert tb.states[3] == "occluded_expand" and tb.states[4] == "occluded_expand"
        assert tb.states[10] == "occluded_expand" and tb.states[11] == "occluded_expand"
        # Reappearance 1 (t=5) snapped dead-center on (450, 450) with tight 192x192 box!
        assert tb.snapped[5] is True, f"Clip {b_idx} failed to snap on Gap 1 reappearance"
        y0_5, y1_5, x0_5, x1_5 = tb.boxes[5]
        assert (y1_5 - y0_5) == 192 and (x1_5 - x0_5) == 192, f"Clip {b_idx} crop exploded to {y1_5 - y0_5}"
        sc5 = tb.snap_centers[5]
        assert sc5 is not None and abs(sc5[0] - 450.0) <= 1.5 and abs(sc5[1] - 450.0) <= 1.5
        # Reappearance 2 (t=12) snapped dead-center on (60, 440) with tight 192x192 box!
        assert tb.snapped[12] is True, f"Clip {b_idx} failed to snap on Gap 2 reappearance"
        y0_12, y1_12, x0_12, x1_12 = tb.boxes[12]
        assert (y1_12 - y0_12) == 192 and (x1_12 - x0_12) == 192
        sc12 = tb.snap_centers[12]
        assert sc12 is not None and abs(sc12[0] - 60.0) <= 1.5 and abs(sc12[1] - 440.0) <= 1.5


# ---------------------------------------------------------------------------
# 6. End-to-End CPU 4-Arm `T=16` Comparator & Production Parity Test
# ---------------------------------------------------------------------------


def test_eval_v35_t16_comparator_cpu_end_to_end_and_prod_parity() -> None:
    from gb300_frontier_archs.synthetic_t16.generator import SyntheticT16Metadata
    from second_opt.vos.data import VOSBatch

    torch.manual_seed(55)
    B, T, H, W = 3, 16, 64, 64
    frames = torch.randn(B, T, 3, H, W)
    targets = torch.zeros(B, T, 1, H, W)
    targets[0, :, 0, 26:30, 26:30] = 1.0  # tiny <0.5%
    targets[1, :, 0, 24:30, 24:30] = 1.0  # medium-tiny 0.5-1.0%
    targets[2, :, 0, 16:48, 16:48] = 1.0  # large >1.0%
    # Synthetic occlusion gaps on t=3..4 and t=10..11
    targets[:, 3:5] = 0.0
    targets[:, 10:12] = 0.0
    prompt = targets[:, 0]
    valid = torch.ones((B, T), dtype=torch.bool)
    present = targets.sum(dim=(2, 3, 4)) > 0.5
    weights = torch.ones((B,), dtype=torch.float32)
    ds_ids = torch.tensor([0, 1, 2], dtype=torch.long)

    batch = VOSBatch(
        frames=frames,
        prompt_mask=prompt,
        target_masks=targets,
        valid_frame_mask=valid,
        present_mask=present,
        ignore_pixel_mask=None,
        sample_weights=weights,
        dataset_ids=ds_ids,
        is_pad=None,
    )
    is_occ = torch.zeros((B, T), dtype=torch.bool)
    is_occ[:, 3:5] = True
    is_occ[:, 10:12] = True
    is_reapp = torch.zeros((B, T), dtype=torch.bool)
    is_reapp[:, 5:10] = True
    is_reapp[:, 12:16] = True
    is_first = torch.zeros((B, T), dtype=torch.bool)
    is_first[:, 5] = True
    is_first[:, 12] = True
    gap_idx = torch.zeros((B, T), dtype=torch.long)
    gap_idx[:, 5:10] = 1
    gap_idx[:, 12:16] = 2
    is_cross = torch.zeros((B, T), dtype=torch.bool)
    is_cross[1, 6:9] = True
    meta = SyntheticT16Metadata(
        mode_ids=torch.tensor([0, 1, 2], dtype=torch.long),
        is_occluded_frame=is_occ,
        is_reappearance_frame=is_reapp,
        is_reappear_first_frame=is_first,
        gap_index=gap_idx,
        is_distractor_crossing_frame=is_cross,
        occlusion_coverage=is_occ.float(),
        yaad_vis_gt=(~is_occ).float(),
    )

    cfg = EvalV35T16Config(
        window_t=8,
        window_overlap=3,
        b43_cfg=EvalV3B43Config(
            crop_size_ultra=32,
            crop_size_tiny=32,
            crop_size_medium=48,
            max_crop_size=48,
            feather_px=2,
        ),
        enable_b43=True,
        tta_hflip=True,
    )
    model = _CausalWindowTrackingToyVOS()
    ds_names = ["davis2017", "lvos_v2", "sav"]

    res = evaluate_eval_v35_t16_comparator(
        model,
        device="cpu",
        amp_dtype=None,
        cfg=cfg,
        batch_iter=[(batch, meta)],
        dataset_names=ds_names,
    )
    assert res["n_clips"] == 3
    assert res["eval_recompiles"] == 0 and res["cache_delta"] == 0
    assert res["b43_stats"]["arm2_b43"]["active_clips"] == 2
    assert res["b43_stats"]["arm3_b43"]["active_clips"] == 2
    assert res["b43_stats"]["arm4a_b43"]["active_clips"] == 2

    for k in (
        "arm1_baseline_t16_tta_raw",
        "arm1_baseline_t16_tta_hmm",
        "arm2_t16_e2a_b42_no_b43",
        "arm2_t16_e2a_b42_b43",
        "arm3_t8win_e2a_b42_no_b43",
        "arm3_t8win_e2a_b42_b43",
        "arm4_mh_e2a_b42_no_b43",
        "arm4a_mh_pre_b43_b42",
        "arm4b_mh_post_b43_b42",
    ):
        assert k in res["arms"], f"Missing arm {k}"
        lh = res["arms"][k]["long_horizon"]
        assert lh["gap1_reappear_frames"] > 0
        assert lh["gap2_reappear_frames"] > 0
        assert lh["reappear_first_frames"] > 0
        assert lh["crossing_frames"] > 0
        assert lh["absent_frames"] > 0

    # Verify exact 0.0 production vs comparator parity on Arm 2, Arm 3, Arm 4a, Arm 4b!
    from second_opt.vos.metrics import VOSMetricAccumulator, compute_vos_frame_jf_torch

    gt_eval = targets[:, 1:, 0] > 0.5
    for mode_nm, arm_key in (
        ("t16_e2a_b42_b43", "arm2_t16_e2a_b42_b43"),
        ("t8win_e2a_b42_b43", "arm3_t8win_e2a_b42_b43"),
        ("mh_pre_b43", "arm4a_mh_pre_b43_b42"),
        ("mh_post_b43", "arm4b_mh_post_b43_b42"),
    ):
        out_p = evaluate_long_video_causal_v35(
            model, frames, prompt, lambda: torch.no_grad(), mode=mode_nm, cfg=cfg
        )
        acc = VOSMetricAccumulator(ds_names, threshold=0.5)
        j_p, f_p, pany_p, gt_any = compute_vos_frame_jf_torch(out_p["pred_bool"], gt_eval)
        ov_p = (out_p["p_hmm_v2"] >= 0.5) if out_p["p_hmm_v2"] is not None else pany_p
        acc.update_batch_from_jf(j_p, f_p, gt_any, ov_p, ds_ids, valid_frame_mask=valid, is_pad=None)
        jf_prod = round(float(acc.summarize()["J_and_F"]), 6)
        assert jf_prod == pytest.approx(res["arms"][arm_key]["jf"], abs=1e-6), (
            f"Prod vs comparator mismatch for {mode_nm}: {jf_prod} vs {res['arms'][arm_key]['jf']}"
        )


# ---------------------------------------------------------------------------
# 7. GB300 Real 400M Zero-Recompile & Post-Eval Parity Smoke Test (<45s)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires GB300 CUDA GPU")
def test_eval_v35_t16_gb300_400m_zero_recompiles_and_post_eval_parity() -> None:
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import dynamo_compile_count
    from second_opt.vos.models import build_vos_model

    val_pri = Path("/dev/shm/gb300_vos/manifests/val_videos_local.json")
    if not val_pri.is_file():
        pytest.skip("Local val_videos_local.json not staged in /dev/shm/gb300_vos")

    dev = torch.device("cuda")
    torch._dynamo.reset()
    torch.manual_seed(42)
    model = build_vos_model(
        "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        t_len=8,
        img_size=512,
        hyena_backend="triton",
        grad_checkpoint=False,
    ).to(dev)
    apply_regional_compile(model, mode="default", dynamic=False)

    # Warm up 2 steps at 512^2 T=8 so upstream `_FUSED_GN_CHECKED` lazy flag settles
    fr_w = torch.randn((2, 8, 3, 512, 512), device=dev, dtype=torch.bfloat16)
    pm_w = torch.zeros((2, 1, 512, 512), device=dev, dtype=torch.bfloat16)
    pm_w[:, :, 250:260, 250:260] = 1.0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model(fr_w, pm_w, return_aux=False)
        _ = model(fr_w, pm_w, return_aux=False)
    torch.cuda.synchronize(dev)

    c_pre_eval = dynamo_compile_count()
    res = evaluate_eval_v35_t16_comparator(
        model,
        val_manifest=val_pri,
        val_batch_size=4,
        max_batches=2,
        synth_config="default_r7",
        target_t=16,
        seed=2026,
        device=dev,
        amp_dtype=torch.bfloat16,
    )
    assert res["eval_recompiles"] == 0, f"T=16 eval recompiled: {res['eval_recompiles']}"
    assert res["cache_delta"] == 0, f"T=16 eval cache leaked: {res['cache_delta']}"
    assert dynamo_compile_count() == c_pre_eval
    assert res["n_clips"] == 8
    assert res["b43_stats"]["arm2_b43"]["active_clips"] > 0

    # Post-eval compiled 512^2 T=8 forward MUST trigger ZERO re-tracing!
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_post = model(fr_w, pm_w, return_aux=False)
    torch.cuda.synchronize(dev)
    assert torch.isfinite(out_post["mask_logits"]).all()
    assert dynamo_compile_count() == c_pre_eval, "Post-eval compiled 512^2 T=8 re-traced!"
