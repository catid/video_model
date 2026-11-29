"""Pre-Experiment Bug Gate Test Suite for Track 2 W3B (`gb300_frontier_archs/synthetic_t16/`).

Verifies:
  1. Zero eval leakage between `train_manifest_v4_local_subset.json` and frozen `val_videos_local.json`
     + `custom_val_videos_local.json` (plus adversarial leak rejection).
  2. Exact `Synthetic-T16` invariants across all 4 modes (`double_occ_reappear`, `pingpong_crossing`,
     `cut_reentry`, `clean_long`) + `T=12` + `B=1`, odd-aspect `(H, W)`, `1px` / empty / full masks,
     and zero-ignore fast-path preservation.
  3. `HorizonCurriculum` 4 tiny-object guards, exact `MXFP8 M % 32 == 0` alignment (rejecting `mbs=2 T=16`),
     `T=8 -> T=16` transition hook (`G6`), multi-stage step calibrator, and `R7-3A` forward-kwarg adapter
     for BOTH `corrgdn2_v2_2048_l8` and `corryaad_ettt_2048_l8`.
  4. Long-horizon `T=16` `reappear_J` evaluator (`gap1_reappear_J`, `gap2_reappear_J`,
     `reappear_first_frame_J`, `crossing_JF`, `absent_empty_acc`, `SA-V`/`LVOS_v2`/`DAVIS17`) and
     `R7-4` anchor-pinned sliding-window rollout (oracle `1.0` vs post-gap-forgetting `0.0`).
  5. GB300 GPU pilot: `torch.cuda.set_sync_debug_mode("error")` zero-sync proof, `< 0.5 ms/batch`
     latency at `B=4, T=16, 512^2` on real `train_v4` clips, and `0` cache growth / `0` recompiles on
     real `val_videos_local.json` (`SA-V / LVOS_v2 / DAVIS17`) with both native `T=16` and sliding-window!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from second_opt.vos.data import VOSBatch

from gb300_frontier_archs.synthetic_t16 import (
    HORIZON_PRESETS,
    MODE_CLEAN_LONG,
    MODE_CUT_REENTRY,
    MODE_DOUBLE_OCC_REAPPEAR,
    MODE_PINGPONG_CROSSING,
    SYNTH_T16_PRESETS,
    HorizonCurriculum,
    HorizonStage,
    SyntheticT16BatchAdapter,
    SyntheticT16Config,
    build_model_forward_kwargs,
    compare_t8_vs_t16_reappear,
    compute_calibrated_steps_multistage,
    compute_yaad_vis_tf_alpha,
    evaluate_anchor_pinned_sliding_window,
    evaluate_long_horizon_t16,
    synthesize_long_horizon_clip_gpu,
    verify_zero_eval_leakage,
)
from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_CUSTOM_VAL_MANIFEST,
    DEFAULT_PRIMARY_VAL_MANIFEST,
    CachedVOSValSplit,
)
from gb300_frontier_archs.transfer_ablations.recipes import (
    DEFAULT_TRAIN_MANIFEST,
    R6_STAR_BASE_AUG,
)
from gb300_frontier_archs.transfer_ablations.schedules import SCHEDULE_PRESETS


def _make_synthetic_vos_batch(
    *,
    B: int = 4,
    T: int = 8,
    H: int = 64,
    W: int = 64,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    with_ignore: bool = False,
    seed: int = 7,
) -> VOSBatch:
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    frames = torch.randn((B, T, 3, H, W), generator=gen, dtype=torch.float32).to(dev, dtype=dtype)
    # Give each clip & frame a distinct moving square target so affine drift & crossing are unmistakable
    masks = torch.zeros((B, T, 1, H, W), dtype=torch.float32)
    for b in range(B):
        cy0 = H // 4 + ((b * 7) % max(1, H // 2))
        cx0 = W // 4 + ((b * 11) % max(1, W // 2))
        rad = max(4, min(H, W) // 8)
        for t in range(T):
            cy = min(H - rad - 1, max(rad, cy0 + t))
            cx = min(W - rad - 1, max(rad, cx0 + t))
            masks[b, t, 0, cy - rad : cy + rad, cx - rad : cx + rad] = 1.0
    masks = masks.to(dev)
    valid = torch.ones((B, T), device=dev, dtype=torch.bool)
    present = masks.sum(dim=(2, 3, 4)) > 0.5
    ignore = (
        (torch.rand((B, T, 1, H, W), generator=gen) > 0.95).to(dev) if with_ignore else None
    )
    return VOSBatch(
        frames=frames,
        prompt_mask=masks[:, 0].contiguous(),
        target_masks=masks,
        valid_frame_mask=valid,
        present_mask=present,
        ignore_pixel_mask=ignore,
        sample_weights=torch.ones((B,), device=dev, dtype=torch.float32),
        dataset_ids=torch.arange(B, device=dev, dtype=torch.int64) % 3,
        is_pad=torch.zeros((B,), device=dev, dtype=torch.bool),
    )


class _DummyValSplit:
    """In-memory deterministic val split mimicking `CachedVOSValSplit` for fast CPU/GPU oracle tests."""

    def __init__(self, batches: list[VOSBatch], dataset_names: list[str]) -> None:
        self._batches = batches
        self.dataset_names = list(dataset_names)
        self.n_eval_clips = sum(int((~b.is_pad).sum().item()) if b.is_pad is not None else b.frames.shape[0] for b in batches)

    def iter_gpu_batches(self, device: torch.device | str, *, dtype: torch.dtype = torch.float32):
        dev = torch.device(device)
        for b in self._batches:
            yield VOSBatch(
                frames=b.frames.to(dev, dtype=dtype),
                prompt_mask=b.prompt_mask.to(dev),
                target_masks=b.target_masks.to(dev),
                valid_frame_mask=b.valid_frame_mask.to(dev),
                present_mask=b.present_mask.to(dev),
                ignore_pixel_mask=b.ignore_pixel_mask.to(dev) if b.ignore_pixel_mask is not None else None,
                sample_weights=b.sample_weights.to(dev),
                dataset_ids=b.dataset_ids.to(dev),
                is_pad=b.is_pad.to(dev) if b.is_pad is not None else None,
            )


class _OracleOrForgettingModel(nn.Module):
    """Test model reading exact ground-truth masks stored on `self._gt_ref` (oracle or post-gap amnesia)."""

    def __init__(self, *, forget_after_t: int | None = None) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.forget_after_t = forget_after_t
        self._gt_masks: torch.Tensor | None = None
        self._gt_vis: torch.Tensor | None = None

    def set_gt(self, masks: torch.Tensor, vis: torch.Tensor) -> None:
        self._gt_masks = masks
        self._gt_vis = vis

    def forward(
        self,
        frames: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, torch.Tensor]:
        assert self._gt_masks is not None and self._gt_vis is not None
        B, T, _C, H, W = frames.shape
        # Match frames to target masks (for sliding window, derive from batch length cleanly)
        gt_m = self._gt_masks[:, :T].to(device=frames.device, dtype=torch.float32)
        gt_v = self._gt_vis[:, :T].to(device=frames.device, dtype=torch.float32)
        logits = torch.where(gt_m > 0.5, torch.full_like(gt_m, 10.0), torch.full_like(gt_m, -10.0))
        occ = torch.where(gt_v > 0.5, torch.full_like(gt_v, 10.0), torch.full_like(gt_v, -10.0)).unsqueeze(-1)
        if self.forget_after_t is not None and T > self.forget_after_t:
            logits = logits.clone()
            logits[:, self.forget_after_t :] = -10.0
        return {"mask_logits": logits, "occ_logits": occ}


# =============================================================================
# 1. Zero Eval Leakage Verification (Real Local Manifests + Adversarial Leak)
# =============================================================================


def test_zero_eval_leakage_real_manifests(tmp_path: Path) -> None:
    train_p = Path(DEFAULT_TRAIN_MANIFEST)
    pri_p = Path(DEFAULT_PRIMARY_VAL_MANIFEST)
    cust_p = Path(DEFAULT_CUSTOM_VAL_MANIFEST)
    if not (train_p.exists() and pri_p.exists() and cust_p.exists()):
        pytest.skip("Local /dev/shm/gb300_vos manifests not mounted")

    rep = verify_zero_eval_leakage(train_p, [pri_p, cust_p], raise_on_leak=True)
    assert rep["zero_leakage_verified"] is True
    assert rep["total_leaks"] == 0
    assert rep["train_clips"] > 1000
    assert rep["per_eval"][pri_p.name]["clip_id_overlaps"] == 0
    assert rep["per_eval"][pri_p.name]["recording_key_overlaps"] == 0
    assert rep["per_eval"][cust_p.name]["clip_id_overlaps"] == 0
    assert rep["per_eval"][cust_p.name]["recording_key_overlaps"] == 0

    # Adversarial leak injection test: verify raise_on_leak catches even 1 leaked recording!
    fake_train = tmp_path / "fake_train.json"
    fake_val = tmp_path / "fake_val.json"
    fake_train.write_text(
        json.dumps(
            {
                "T": 8,
                "H": 512,
                "W": 512,
                "shards": [
                    {
                        "path": "s0",
                        "num_clips": 1,
                        "clips": [
                            {"clip_id": "c_tr_1", "dataset": "sav", "video": "v_leak", "recording_key": "sav:v_leak"}
                        ],
                    }
                ],
            }
        )
    )
    fake_val.write_text(
        json.dumps(
            {
                "T": 8,
                "H": 512,
                "W": 512,
                "shards": [
                    {
                        "path": "s0",
                        "num_clips": 1,
                        "clips": [
                            {"clip_id": "c_val_9", "dataset": "sav", "video": "v_leak", "recording_key": "sav:v_leak"}
                        ],
                    }
                ],
            }
        )
    )
    with pytest.raises(AssertionError, match="Eval leakage detected"):
        verify_zero_eval_leakage(fake_train, [fake_val], raise_on_leak=True)


# =============================================================================
# 2. Pure-GPU Synthetic-T16 Invariants Across All 4 Modes & Edge Cases
# =============================================================================


@pytest.mark.parametrize(
    "preset,expected_t",
    [
        ("double_occ_only", 16),
        ("crossing_only", 16),
        ("cut_reentry_only", 16),
        ("clean_long_only", 16),
        ("default_r7", 16),
        ("balanced_eval_density", 16),
        ("t12_fast", 12),
    ],
)
@pytest.mark.parametrize("with_ignore", [False, True])
def test_synth_t16_all_modes_exact_invariants(preset: str, expected_t: int, with_ignore: bool) -> None:
    batch_a = _make_synthetic_vos_batch(B=4, T=8, H=64, W=64, with_ignore=with_ignore, seed=11)
    batch_b = _make_synthetic_vos_batch(B=4, T=8, H=64, W=64, with_ignore=with_ignore, seed=29)
    gen = torch.Generator(device="cpu").manual_seed(101)

    out, meta = synthesize_long_horizon_clip_gpu(
        batch_a, batch_b, config=preset, return_metadata=True, generator=gen
    )

    assert out.frames.shape == (4, expected_t, 3, 64, 64)
    assert out.target_masks.shape == (4, expected_t, 1, 64, 64)
    assert out.valid_frame_mask.shape == (4, expected_t)
    assert out.present_mask.shape == (4, expected_t)
    assert torch.isfinite(out.frames).all()

    # Exact t=0 invariants
    assert torch.equal(out.frames[:, 0], batch_a.frames[:, 0])
    assert torch.equal(out.target_masks[:, 0], batch_a.target_masks[:, 0])
    assert torch.equal(out.prompt_mask, batch_a.prompt_mask)
    assert out.valid_frame_mask[:, 0].all()
    assert not meta.is_occluded_frame[:, 0].any()
    assert not meta.is_reappearance_frame[:, 0].any()
    assert (meta.gap_index[:, 0] == 0).all()
    assert torch.equal(meta.yaad_vis_gt[:, 0], torch.ones(4))

    # Strict binary masks & exact present_mask sync
    uniq = torch.unique(out.target_masks)
    assert all(float(v) in (0.0, 1.0) for v in uniq.tolist())
    expected_present = out.target_masks.sum(dim=(2, 3, 4)) > 0.5
    assert torch.equal(out.present_mask, expected_present)

    # Zero-ignore fast-path invariant
    if not with_ignore:
        assert out.ignore_pixel_mask is None
    else:
        assert out.ignore_pixel_mask is not None
        assert out.ignore_pixel_mask.shape == (4, expected_t, 1, 64, 64)
        assert out.ignore_pixel_mask.dtype == torch.bool

    # Mode-specific ground-truth checks
    if preset == "double_occ_only":
        assert (meta.mode_ids == MODE_DOUBLE_OCC_REAPPEAR).all()
        # Gap 1: t=4,5,6; Gap 2: t=11,12 -> forced absent!
        assert (out.target_masks[:, 4:7] == 0.0).all()
        assert (~out.present_mask[:, 4:7]).all()
        assert meta.is_occluded_frame[:, 4:7].all()
        assert (out.target_masks[:, 11:13] == 0.0).all()
        assert (~out.present_mask[:, 11:13]).all()
        assert meta.is_occluded_frame[:, 11:13].all()
        # Reappearance 1: t=7..10 -> gap_index==1 & t=7 first frame!
        assert out.present_mask[:, 7:11].all()
        assert meta.is_reappearance_frame[:, 7:11].all()
        assert meta.is_reappear_first_frame[:, 7].all()
        assert (meta.gap_index[:, 7:11] == 1).all()
        # Reappearance 2 + crossing tail: t=13..15 -> gap_index>=2 & crossing=True!
        assert meta.is_distractor_crossing_frame[:, 13:16].all()
        assert (meta.gap_index[:, 13:16] >= 2).all()
        if with_ignore and out.ignore_pixel_mask is not None:
            assert (~out.ignore_pixel_mask[:, 4:7]).all()
            assert (~out.ignore_pixel_mask[:, 11:13]).all()
    elif preset == "crossing_only":
        assert (meta.mode_ids == MODE_PINGPONG_CROSSING).all()
        assert meta.is_distractor_crossing_frame[:, 6:12].all()
        assert not meta.is_distractor_crossing_frame[:, :6].any()
        assert (meta.occlusion_coverage >= 0.0).all() and (meta.occlusion_coverage <= 1.0).all()
        # Tail frames t=12..15 must NOT be pixel-exact mirrors of t=3..0 (progressive affine drift!)
        assert not torch.equal(out.frames[:, 15], batch_a.frames[:, 0])
    elif preset == "cut_reentry_only":
        assert (meta.mode_ids == MODE_CUT_REENTRY).all()
        assert (out.target_masks[:, 8:12] == 0.0).all()
        assert (~out.present_mask[:, 8:12]).all()
        assert meta.is_occluded_frame[:, 8:12].all()
        assert torch.equal(out.frames[:, 8:12], batch_b.frames[:, 0:4])
        assert (meta.gap_index[:, 12:16] == 1).all()
    elif preset == "clean_long_only":
        assert (meta.mode_ids == MODE_CLEAN_LONG).all()
        assert not meta.is_occluded_frame.any()
        assert not meta.is_distractor_crossing_frame.any()
        assert not torch.equal(out.frames[:, 15], batch_a.frames[:, 0])


def test_synth_t16_edge_cases_odd_aspect_b1_1px_empty_full() -> None:
    # 1. B=1 + non-square aspect ratio (48x80) + batch_b=None (rolled/flipped fallback)
    b1 = _make_synthetic_vos_batch(B=1, T=8, H=48, W=80, seed=5)
    out1, meta1 = synthesize_long_horizon_clip_gpu(b1, None, config="double_occ_only", return_metadata=True)
    assert out1.frames.shape == (1, 16, 3, 48, 80)
    assert torch.isfinite(out1.frames).all()
    assert torch.equal(out1.prompt_mask, b1.prompt_mask)

    # 2. T_in=4 short clip + 1px target, all-0 empty, all-1 full masks
    b_edge = _make_synthetic_vos_batch(B=3, T=4, H=32, W=48, seed=9)
    b_edge.target_masks.zero_()
    b_edge.target_masks[0, :, 0, 16, 24] = 1.0  # 1px target
    # clip 1: all-0 empty
    b_edge.target_masks[2, :, 0, :, :] = 1.0  # all-1 full
    b_edge.prompt_mask = b_edge.target_masks[:, 0].contiguous()
    b_edge.present_mask = b_edge.target_masks.sum(dim=(2, 3, 4)) > 0.5

    for preset in ("double_occ_only", "crossing_only", "cut_reentry_only"):
        out_e, meta_e = synthesize_long_horizon_clip_gpu(b_edge, None, config=preset, return_metadata=True)
        assert out_e.frames.shape == (3, 16, 3, 32, 48)
        assert torch.isfinite(out_e.frames).all()
        assert torch.isfinite(meta_e.occlusion_coverage).all()
        assert torch.equal(out_e.present_mask, out_e.target_masks.sum(dim=(2, 3, 4)) > 0.5)


# =============================================================================
# 3. HorizonCurriculum Guards, MXFP8 Alignment, Calibrator, & R7-3A Adapter
# =============================================================================


def test_horizon_curriculum_guards_mxfp8_and_calibrator() -> None:
    for name, cur in HORIZON_PRESETS.items():
        geom = cur.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)
        assert len(geom) == len(cur.stages)
        for row in geom:
            assert row["M_mod_32"] == 0, f"{name} failed M%32==0: {row}"
            assert row["mxfp8_active"] is True
        cur.validate_with_schedule(SCHEDULE_PRESETS["sqrt_wsd_22"])
        cur.validate_with_schedule(SCHEDULE_PRESETS["cos_wsd_30_d2z"])

    # Trap check: mbs=2 at T=16, 512^2 with n_prefix=8 gives M = 2*(16*1024+8) = 32784 (%32 == 16 != 0!)
    bad_cur = HorizonCurriculum(
        name="bad_mbs2_t16",
        stages=(
            HorizonStage(512, 8, 0.80, mbs=4, use_synth_t16=False),
            HorizonStage(512, 16, 0.20, mbs=2, use_synth_t16=True),
        ),
    )
    with pytest.raises(ValueError, match="M % 32 == 16"):
        bad_cur.validate_mxfp8_geometry(patch_size=16, n_prefix=8)

    # Verify all 4 256^2 tiny-object guards on 4-stage curriculum
    c4 = HORIZON_PRESETS["r7_4stage_15_25_45_15_t16"]
    a_256 = c4.stage_aug_params(0.05, R6_STAR_BASE_AUG)
    assert a_256["img_size"] == 256 and a_256["t_len"] == 8 and not a_256["use_synth_t16"]
    assert a_256["tiny_zoom_prob"] == 0.0
    assert a_256["tiny_zoom_in_prob"] == 0.35
    assert a_256["prompt_jitter_radius"] == 1

    a_384 = c4.stage_aug_params(0.25, R6_STAR_BASE_AUG)
    assert a_384["img_size"] == 384 and a_384["tiny_zoom_prob"] == 0.0 and a_384["prompt_jitter_radius"] == 2

    a_512_t8 = c4.stage_aug_params(0.60, R6_STAR_BASE_AUG)
    assert a_512_t8["img_size"] == 512 and a_512_t8["t_len"] == 8 and a_512_t8["tiny_zoom_prob"] == 0.15

    a_512_t16 = c4.stage_aug_params(0.90, R6_STAR_BASE_AUG)
    assert a_512_t16["img_size"] == 512 and a_512_t16["t_len"] == 16 and a_512_t16["use_synth_t16"]

    # Exact horizon transition boundary (`G6`: fire optimizer.on_precision_switch() ONCE!)
    transitions = [
        step
        for step in range(1, 101)
        if c4.is_horizon_transition((step - 2) / 100.0 if step > 1 else None, (step - 1) / 100.0)
    ]
    assert len(transitions) == 1 and transitions[0] == 86  # progress crosses 0.85 -> T=16!

    # Multi-stage step calibrator
    c3 = HORIZON_PRESETS["r7_3stage_35_50_15_t16"]
    n_st, bld_ms = compute_calibrated_steps_multistage(
        budget_s=600.0,
        warmup_s=20.0,
        stage_ms={(384, 8): 100.0, (512, 8): 160.0, (512, 16): 340.0},
        curriculum=c3,
    )
    expected_bld = 0.35 * 100.0 + 0.50 * 160.0 + 0.15 * 340.0  # 166.0 ms
    assert abs(bld_ms - expected_bld) < 1e-6
    assert n_st == int(math.floor(580_000.0 / expected_bld))


def test_r7_3a_model_forward_kwargs_and_batch_adapter() -> None:
    class _StandardVOS(nn.Module):
        def forward(self, frames: torch.Tensor, prompt_mask: torch.Tensor, *, return_aux: bool = False):
            return {"mask_logits": prompt_mask.unsqueeze(1)}

    class _YaadVOS(nn.Module):
        def forward(
            self,
            frames: torch.Tensor,
            prompt_mask: torch.Tensor,
            *,
            return_aux: bool = False,
            yaad_vis_override: torch.Tensor | None = None,
            yaad_vis_tf_alpha: float = 0.70,
        ):
            return {"mask_logits": prompt_mask.unsqueeze(1)}

    batch = _make_synthetic_vos_batch(B=2, T=8, H=32, W=32)
    m_std = _StandardVOS()
    m_yaad = _YaadVOS()

    # Standard corrgdn2_v2 never receives unknown yaad_vis_override kwarg
    kw_std = build_model_forward_kwargs(m_std, batch, progress=0.0, training=True)
    assert kw_std == {"return_aux": True}

    # Yaad receives annealed teacher-forcing during progress < 0.25 and strictly NONE after or in eval
    kw_y0 = build_model_forward_kwargs(m_yaad, batch, progress=0.0, yaad_vis_tf_frac=0.25, training=True)
    assert "yaad_vis_override" in kw_y0
    assert kw_y0["yaad_vis_override"].shape == (2, 8)
    assert torch.equal(kw_y0["yaad_vis_override"][:, 0], torch.ones(2))
    assert abs(kw_y0["yaad_vis_tf_alpha"] - 0.70) < 1e-6

    kw_y_mid = build_model_forward_kwargs(m_yaad, batch, progress=0.125, yaad_vis_tf_frac=0.25, training=True)
    assert abs(kw_y_mid["yaad_vis_tf_alpha"] - 0.35) < 1e-6
    assert compute_yaad_vis_tf_alpha(0.25, tf_frac=0.25) == 0.0

    kw_y_late = build_model_forward_kwargs(m_yaad, batch, progress=0.30, yaad_vis_tf_frac=0.25, training=True)
    assert "yaad_vis_override" not in kw_y_late

    kw_y_eval = build_model_forward_kwargs(m_yaad, batch, progress=0.0, yaad_vis_tf_frac=0.25, training=False)
    assert "yaad_vis_override" not in kw_y_eval

    # SyntheticT16BatchAdapter wraps any T=8 prefetcher cleanly
    class _FakePrefetcher:
        def next_batch(self) -> VOSBatch:
            return _make_synthetic_vos_batch(B=2, T=8, H=64, W=64)

    adapter = SyntheticT16BatchAdapter(_FakePrefetcher(), config="double_occ_only", seed=42)
    b_s1, m_s1 = adapter.next_stage_batch(HorizonStage(32, 8, 0.5, use_synth_t16=False), return_metadata=True)
    assert b_s1.frames.shape == (2, 8, 3, 32, 32) and m_s1 is None
    b_s3, m_s3 = adapter.next_stage_batch(HorizonStage(64, 16, 0.5, use_synth_t16=True), return_metadata=True)
    assert b_s3.frames.shape == (2, 16, 3, 64, 64) and m_s3 is not None


def test_calib_clean50_polish_curriculum_and_dual_horizon_switches() -> None:
    """Verify calib_clean50 (50% clean_long) + r7_5stage_calib_clean50_polish (final 5% clean T=8 polish)."""
    from gb300_frontier_archs.synthetic_t16.generator import SYNTH_T16_PRESETS
    from gb300_frontier_archs.transfer_ablations.schedules import SCHEDULE_PRESETS

    cfg = SYNTH_T16_PRESETS["calib_clean50"]
    assert cfg.normalized_mode_probs() == pytest.approx((0.25, 0.15, 0.10, 0.50), abs=1e-6)

    cur = HORIZON_PRESETS["r7_5stage_calib_clean50_polish"]
    cur.validate_with_schedule(SCHEDULE_PRESETS["cos_wsd_30_d2z"])
    geom = cur.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)
    assert len(geom) == 5
    assert all(r["M_mod_32"] == 0 for r in geom)
    assert [r["t_len"] for r in geom] == [8, 8, 8, 16, 8]

    # Exact dual horizon transitions (G6 OKLS flush on BOTH T=8->T=16 at 0.80 AND T=16->T=8 polish at 0.95)
    assert cur.is_horizon_transition(0.79, 0.80) is True
    assert cur.is_horizon_transition(0.85, 0.90) is False
    assert cur.is_horizon_transition(0.94, 0.95) is True

    # Polish stage keeps occ_aug minimal (0.05) while non-polish T=16 keeps 0.10
    aug_t16 = cur.stage_aug_params(0.85, {"occ_aug_prob": 0.40}, aug_cooldown_frac=0.25)
    aug_pol = cur.stage_aug_params(0.97, {"occ_aug_prob": 0.40}, aug_cooldown_frac=0.25)
    assert aug_t16["use_synth_t16"] is True and aug_t16["synth_preset"] == "calib_clean50"
    assert aug_t16["occ_aug_prob"] == pytest.approx(0.10, abs=1e-6)
    assert aug_pol["use_synth_t16"] is False and aug_pol["t_len"] == 8
    assert aug_pol["occ_aug_prob"] == pytest.approx(0.05, abs=1e-6)

    # Non-polish decreasing t_len must still be rejected!
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        HorizonCurriculum(
            name="bad_drop",
            stages=(
                HorizonStage(512, 16, 0.5, use_synth_t16=True),
                HorizonStage(512, 8, 0.5, use_synth_t16=False, is_polish=False),
            ),
        )


def test_fwd_interleave50_curriculum_cadence_and_calibrator() -> None:
    """Verify r7_4stage_15_25_45_15_fwd_interleave50 exact 50/50 T=8/T=16 cadence & blended calibration."""
    from gb300_frontier_archs.synthetic_t16.generator import SYNTH_T16_PRESETS
    from gb300_frontier_archs.transfer_ablations.schedules import SCHEDULE_PRESETS

    cfg = SYNTH_T16_PRESETS["fwd_interleave_r7"]
    assert cfg.normalized_mode_probs() == pytest.approx((0.45, 0.25, 0.15, 0.15), abs=1e-6)

    cur = HORIZON_PRESETS["r7_4stage_15_25_45_15_fwd_interleave50"]
    cur.validate_with_schedule(SCHEDULE_PRESETS["cos_wsd_30_d2z"])
    geom = cur.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)
    assert all(r["M_mod_32"] == 0 for r in geom)
    # Exactly ONE horizon switch at 0.85 (ZERO late progress=0.95 curvature flush!)
    assert cur.is_horizon_transition(0.84, 0.85) is True
    assert cur.is_horizon_transition(0.94, 0.95) is False

    # Calibrator blends Stage-3 50/50 between (512, 16) and (512, 8)
    n_st, b_ms = compute_calibrated_steps_multistage(
        180.0,
        {(256, 8): 110.0, (384, 8): 120.0, (512, 8): 170.0, (512, 16): 350.0},
        cur,
    )
    expected_blended = 0.15 * 110.0 + 0.25 * 120.0 + 0.45 * 170.0 + 0.15 * (0.5 * 350.0 + 0.5 * 170.0)
    assert abs(b_ms - expected_blended) < 1e-2
    assert n_st == int(180000.0 // expected_blended)

    # Exact deterministic 50/50 alternating cadence (T=8, T=16, T=8, T=16, ...) + force_synth override
    class _FakePref:
        def next_batch(self) -> VOSBatch:
            return _make_synthetic_vos_batch(B=2, T=8, H=64, W=64)

    adapter = SyntheticT16BatchAdapter(_FakePref(), seed=7)
    st3 = HorizonStage(64, 16, 0.15, use_synth_t16=True, synth_preset="fwd_interleave_r7", synth_interleave_prob=0.50)
    t_seq = [adapter.next_stage_batch(st3, return_metadata=True)[0].frames.shape[1] for _ in range(8)]
    assert t_seq == [8, 16, 8, 16, 8, 16, 8, 16]
    b_force, m_force = adapter.next_stage_batch(st3, return_metadata=True, force_synth=True)
    assert b_force.frames.shape[1] == 16 and m_force is not None

    # SPRINT 20% dense cooldown exact interval-overlap calibration (40% 512_sp + 5% 512_dn + 15% 50/50 dn)
    n_sp, b_sp = compute_calibrated_steps_multistage(
        180.0,
        {
            (256, 8): 66.0,
            (384, 8): 98.0,
            (512, 8): 144.0,
            (512, 8, "dense"): 162.0,
            (512, 16, "dense"): 340.0,
        },
        cur,
        sprint_dense_cooldown_frac=0.20,
    )
    expected_sp = (
        0.15 * 66.0
        + 0.25 * 98.0
        + 0.40 * 144.0
        + 0.05 * 162.0
        + 0.15 * (0.5 * 340.0 + 0.5 * 162.0)
    )
    assert abs(b_sp - expected_sp) < 1e-2
    assert n_sp == int(180000.0 // expected_sp)


# =============================================================================
# 4. Long-Horizon T=16 `reappear_J` Evaluator & Anchor-Pinned Sliding Window
# =============================================================================


def test_long_horizon_evaluator_oracle_vs_forgetting_and_sliding_window() -> None:
    b0 = _make_synthetic_vos_batch(B=3, T=8, H=64, W=64, seed=17)
    b0.dataset_ids = torch.tensor([0, 1, 2], dtype=torch.int64)
    split = _DummyValSplit([b0], ["davis2017", "lvos_v2", "sav"])

    # Pre-synthesize exact matching GT with same seed=2026 to feed our deterministic oracle test model!
    gen_ref = torch.Generator(device="cpu").manual_seed(2026)
    b16_ref, _ = synthesize_long_horizon_clip_gpu(
        b0, None, config="double_occ_only", target_t=16, return_metadata=True, generator=gen_ref
    )

    oracle = _OracleOrForgettingModel(forget_after_t=None)
    oracle.set_gt(b16_ref.target_masks, b16_ref.present_mask)
    res_oracle = evaluate_long_horizon_t16(
        oracle,
        split,
        synth_config="double_occ_only",
        target_t=16,
        seed=2026,
        device="cpu",
        amp_dtype=torch.float32,
        check_zero_cache_growth=True,
    )
    assert res_oracle["n_clips"] == 3
    assert res_oracle["cache_delta"] == 0 and res_oracle["eval_recompiles"] == 0
    assert abs(res_oracle["raw_JF"] - 1.0) < 1e-6
    assert abs(res_oracle["occ50_JF"] - 1.0) < 1e-6
    assert abs(res_oracle["hmm_bayes_best_JF"] - 1.0) < 1e-6
    assert abs(res_oracle["raw_reappear_J"] - 1.0) < 1e-6
    lh_o = res_oracle["long_horizon_raw"]
    assert abs(lh_o["gap1_reappear_J"] - 1.0) < 1e-6 and lh_o["gap1_reappear_frames"] == 12
    assert abs(lh_o["gap2_reappear_J"] - 1.0) < 1e-6 and lh_o["gap2_reappear_frames"] > 0
    assert abs(lh_o["reappear_first_frame_J"] - 1.0) < 1e-6
    assert abs(lh_o["absent_empty_acc"] - 1.0) < 1e-6
    assert set(res_oracle["per_dataset_reappear_J_raw"].keys()) == {"davis2017", "lvos_v2", "sav"}

    # Post-gap forgetting model: forgets target after Gap #1 (t >= 7 -> predicts all-empty!)
    forgetful = _OracleOrForgettingModel(forget_after_t=7)
    forgetful.set_gt(b16_ref.target_masks, b16_ref.present_mask)
    res_forget = evaluate_long_horizon_t16(
        forgetful,
        split,
        synth_config="double_occ_only",
        target_t=16,
        seed=2026,
        device="cpu",
        amp_dtype=torch.float32,
    )
    assert res_forget["raw_reappear_J"] == 0.0
    assert res_forget["long_horizon_raw"]["gap1_reappear_J"] == 0.0
    assert res_forget["long_horizon_raw"]["gap2_reappear_J"] == 0.0
    assert res_forget["long_horizon_raw"]["reappear_first_frame_J"] == 0.0
    assert abs(res_forget["long_horizon_raw"]["absent_empty_acc"] - 1.0) < 1e-6

    cmp = compare_t8_vs_t16_reappear(res_forget, res_oracle)
    assert abs(cmp["delta_raw_reappear_J_pp"] - 100.0) < 1e-3
    assert abs(cmp["delta_gap1_reappear_J_pp"] - 100.0) < 1e-3
    assert abs(cmp["delta_gap2_reappear_J_pp"] - 100.0) < 1e-3

    # Test R7-4 anchor-pinned sliding-window rollout on T=20 clip with window_t=8!
    class _WindowAwareOracle(nn.Module):
        def forward(self, frames: torch.Tensor, prompt_mask: torch.Tensor, *, return_aux: bool = False):
            # Encode ground truth cleanly in frame channel 0 (> 0.5 => foreground) for sliding window test
            B, Tw, _C, H, W = frames.shape
            fg = (frames[:, :, 0:1] > 0.5).float()
            vis = (fg.sum(dim=(2, 3, 4)) > 0.5).float().unsqueeze(-1)
            return {
                "mask_logits": torch.where(fg > 0.5, torch.full_like(fg, 8.0), torch.full_like(fg, -8.0)),
                "occ_logits": torch.where(vis > 0.5, torch.full_like(vis, 8.0), torch.full_like(vis, -8.0)),
            }

    b_long = _make_synthetic_vos_batch(B=2, T=20, H=32, W=32, seed=41)
    b_long.target_masks[:, 6:9] = 0.0  # inject occlusion gap
    b_long.frames[:, :, 0:1] = b_long.target_masks
    sw_out = evaluate_anchor_pinned_sliding_window(
        _WindowAwareOracle(),
        b_long.frames,
        b_long.prompt_mask,
        window_t=8,
        overlap=2,
        use_dynamic_ram_drm=True,
        amp_dtype=torch.float32,
    )
    assert sw_out["mask_logits"].shape == (2, 20, 1, 32, 32)
    assert sw_out["occ_logits"].shape == (2, 20, 1)
    assert torch.equal((sw_out["mask_logits"] > 0.0).float(), b_long.target_masks)


# =============================================================================
# 5. GB300 GPU Zero-Sync Throughput Pilot & Real Manifest + Model Evaluation
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_synth_t16_gpu_zero_sync_speed_and_real_train_v4() -> None:
    dev = torch.device("cuda")
    train_p = Path(DEFAULT_TRAIN_MANIFEST)
    if train_p.exists():
        split_tr = CachedVOSValSplit(train_p, batch_size=4, max_batches=2)
        batches = list(split_tr.iter_gpu_batches(dev, dtype=torch.bfloat16))
        batch_a = batches[0]
        batch_b = batches[1] if len(batches) > 1 else None
    else:
        batch_a = _make_synthetic_vos_batch(B=4, T=8, H=512, W=512, device=dev, dtype=torch.bfloat16)
        batch_b = _make_synthetic_vos_batch(B=4, T=8, H=512, W=512, device=dev, dtype=torch.bfloat16, seed=99)

    gen = torch.Generator(device=dev).manual_seed(123)

    # 1. Warmup
    for _ in range(5):
        _ = synthesize_long_horizon_clip_gpu(batch_a, batch_b, config="default_r7", return_metadata=True, generator=gen)
    torch.cuda.synchronize(dev)

    # 2. Prove ZERO implicit D2H synchronizations via PyTorch sync debug mode!
    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        out_sync, meta_sync = synthesize_long_horizon_clip_gpu(
            batch_a, batch_b, config="default_r7", return_metadata=True, generator=gen
        )
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)
    torch.cuda.synchronize(dev)

    assert out_sync.frames.shape == (4, 16, 3, 512, 512)
    assert out_sync.frames.dtype == torch.bfloat16
    assert torch.equal(out_sync.frames[:, 0], batch_a.frames[:, 0])
    assert torch.equal(out_sync.prompt_mask, batch_a.prompt_mask)
    assert torch.equal(out_sync.present_mask, out_sync.target_masks.sum(dim=(2, 3, 4)) > 0.5)
    assert meta_sync.yaad_vis_gt.shape == (4, 16)

    # 3. Benchmark GPU synthesis latency at B=4, T=16, 512x512 BF16 (target < 0.30 ms; assert < 0.50 ms)
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    iters = 40
    s.record()
    for _ in range(iters):
        _ = synthesize_long_horizon_clip_gpu(batch_a, batch_b, config="default_r7", return_metadata=True, generator=gen)
    e.record()
    torch.cuda.synchronize(dev)
    ms_per_batch = float(s.elapsed_time(e)) / float(iters)

    # Also benchmark zero-copy batch_b=None fast path (training single-batch mode!)
    for _ in range(3):
        _ = synthesize_long_horizon_clip_gpu(batch_a, None, config="default_r7", return_metadata=True, generator=gen)
    torch.cuda.synchronize(dev)
    s2, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
    s2.record()
    for _ in range(iters):
        _ = synthesize_long_horizon_clip_gpu(batch_a, None, config="default_r7", return_metadata=True, generator=gen)
    e2.record()
    torch.cuda.synchronize(dev)
    ms_none = float(s2.elapsed_time(e2)) / float(iters)

    print(
        f"\n[Synthetic-T16 GPU Pilot] B=4 T=16 512x512 BF16 latency: "
        f"pair={ms_per_batch:.3f} ms/batch, self-donor(zero-copy)={ms_none:.3f} ms/batch (0 syncs)"
    )
    assert ms_per_batch < 0.50, f"Synthetic-T16 pair too slow: {ms_per_batch:.3f} ms/batch"
    assert ms_none < 0.50, f"Synthetic-T16 self-donor too slow: {ms_none:.3f} ms/batch"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_t16_evaluator_on_real_corrgdn2_and_real_val_split_cuda() -> None:
    from second_opt.vos.models import VOS_PRESETS, VOSModelConfig, CorrHyena4DV2

    dev = torch.device("cuda")
    # Build fast debug-width CorrHyena4DV2 (`corrgdn2_v2` architecture: H-G-A-A x 2, n_prefix=8, fov_norm_rope=True)
    spec = dict(VOS_PRESETS["corrgdn2_v2_2048_l8"])
    spec.update(
        preset_name="debug_corrgdn2_t16_test",
        d_model=128,
        d_ff=256,
        n_layers=4,
        layer_pattern=("H", "G", "A", "A"),
        head_dim=32,
        kernel_groups=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        dec_dim=64,
        stem_c2=16,
        stem_c4=32,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        t_len=8,
        img_size=512,
        hyena_backend="triton",
        is_debug=True,
    )
    model = CorrHyena4DV2(VOSModelConfig(**spec)).to(dev)

    pri_p = Path(DEFAULT_PRIMARY_VAL_MANIFEST)
    if pri_p.exists():
        val_split = CachedVOSValSplit(pri_p, batch_size=4, max_batches=2)
    else:
        b0 = _make_synthetic_vos_batch(B=4, T=8, H=128, W=128, device="cpu", seed=3)
        val_split = _DummyValSplit([b0], ["davis2017", "lvos_v2", "sav"])

    # 1. Native T=16 evaluation (reproducible across two calls, 0 cache growth, 0 recompiles!)
    r1 = evaluate_long_horizon_t16(
        model, val_split, synth_config="double_occ_only", target_t=16, seed=2026, device=dev
    )
    r2 = evaluate_long_horizon_t16(
        model, val_split, synth_config="double_occ_only", target_t=16, seed=2026, device=dev
    )
    assert r1["cache_delta"] == 0 and r1["eval_recompiles"] == 0
    assert r1["raw_JF"] == r2["raw_JF"]
    assert r1["raw_reappear_J"] == r2["raw_reappear_J"]
    assert r1["long_horizon_raw"]["gap1_reappear_frames"] > 0
    assert r1["long_horizon_raw"]["gap2_reappear_frames"] > 0
    assert r1["long_horizon_raw"]["absent_frames"] > 0

    # 2. Anchor-pinned sliding-window evaluation (window_t=8 on T=16 clips!)
    r_sw = evaluate_long_horizon_t16(
        model,
        val_split,
        synth_config="double_occ_only",
        target_t=16,
        seed=2026,
        device=dev,
        use_sliding_window=True,
        sliding_window_t=8,
    )
    assert r_sw["cache_delta"] == 0 and r_sw["eval_recompiles"] == 0
    assert r_sw["use_sliding_window"] is True
    assert 0.0 <= r_sw["raw_JF"] <= 1.0

    # 3. Verify T=8 -> T=16 training fwd+bwd step runs cleanly with finite grads!
    model.train()
    b_tr = next(val_split.iter_gpu_batches(dev, dtype=torch.bfloat16))
    b_t16 = synthesize_long_horizon_clip_gpu(b_tr, None, config="default_r7")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(b_t16.frames, b_t16.prompt_mask, return_aux=True)
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        for aux_t in out.get("aux_mask_logits", []):
            loss = loss + 0.1 * aux_t.float().square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    non_fin = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not missing, f"Missing grads: {missing[:5]}"
    assert not non_fin, f"Non-finite grads: {non_fin[:5]}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_synth_t16_triton_all_modes_invariants_and_visual_sanity_cuda() -> None:
    """Verify Triton CUDA kernel across all 4 modes + ignore + odd-aspect + real train_v4 visual mask sanity."""
    dev = torch.device("cuda")
    # 1. All 4 modes + T=12 + ignore on Triton CUDA
    ba = _make_synthetic_vos_batch(B=4, T=8, H=128, W=160, device=dev, dtype=torch.bfloat16, with_ignore=True, seed=19)
    bb = _make_synthetic_vos_batch(B=4, T=8, H=128, W=160, device=dev, dtype=torch.bfloat16, with_ignore=True, seed=31)
    for preset, exp_t in [
        ("double_occ_only", 16),
        ("crossing_only", 16),
        ("cut_reentry_only", 16),
        ("clean_long_only", 16),
        ("default_r7", 16),
        ("t12_fast", 12),
    ]:
        gen = torch.Generator(device=dev).manual_seed(77)
        out, meta = synthesize_long_horizon_clip_gpu(
            ba, bb, config=preset, return_metadata=True, generator=gen, use_triton=True
        )
        assert out.frames.shape == (4, exp_t, 3, 128, 160)
        assert out.target_masks.shape == (4, exp_t, 1, 128, 160)
        assert out.ignore_pixel_mask is not None and out.ignore_pixel_mask.shape == (4, exp_t, 1, 128, 160)
        assert torch.isfinite(out.frames).all()
        # Bit-exact t=0 on Triton path!
        assert torch.equal(out.frames[:, 0], ba.frames[:, 0])
        assert torch.equal(out.target_masks[:, 0], ba.target_masks[:, 0])
        assert torch.equal(out.prompt_mask, ba.prompt_mask)
        # Strict binary masks & exact fused atomic present_mask + metadata parity!
        uniq = torch.unique(out.target_masks)
        assert all(float(v) in (0.0, 1.0) for v in uniq.tolist())
        assert torch.equal(out.present_mask, out.target_masks.sum(dim=(2, 3, 4)) > 0.5)
        from gb300_frontier_archs.synthetic_t16.generator import _compute_reappearance_flags
        ref_reapp, ref_first, ref_gap = _compute_reappearance_flags(out.present_mask, out.valid_frame_mask)
        assert torch.equal(meta.is_reappearance_frame, ref_reapp)
        assert torch.equal(meta.is_reappear_first_frame, ref_first)
        assert torch.equal(meta.gap_index, ref_gap)
        if preset == "double_occ_only":
            assert (out.target_masks[:, 4:7] == 0.0).all()
            assert (out.target_masks[:, 11:13] == 0.0).all()
            assert (~out.present_mask[:, 4:7]).all()
            assert (~out.present_mask[:, 11:13]).all()
            assert out.present_mask[:, 7:11].all()
            assert meta.is_reappearance_frame[:, 7:11].all()
            assert meta.is_reappear_first_frame[:, 7].all()
            assert (meta.gap_index[:, 13:16] >= 2).all()
        elif preset == "cut_reentry_only":
            assert (out.target_masks[:, 8:12] == 0.0).all()
            assert torch.equal(out.frames[:, 8:12], bb.frames[:, 0:4])
        elif preset == "clean_long_only":
            assert not meta.is_occluded_frame.any()
            assert not torch.equal(out.frames[:, 15], ba.frames[:, 0])

    # 1b. Zero-copy `batch_b=None` donor indexing (`(b + 1) % B` for B>1; flip for B=1) + return_metadata=False
    out_self = synthesize_long_horizon_clip_gpu(
        ba, None, config="cut_reentry_only", return_metadata=False, generator=torch.Generator(device=dev).manual_seed(5)
    )
    assert isinstance(out_self, VOSBatch)
    assert torch.equal(out_self.frames[:, 8:12], torch.roll(ba.frames, shifts=-1, dims=0)[:, 0:4])
    ba1 = _make_synthetic_vos_batch(B=1, T=8, H=112, W=144, device=dev, dtype=torch.bfloat16, seed=23)
    out_b1, meta_b1 = synthesize_long_horizon_clip_gpu(
        ba1, None, config="double_occ_only", return_metadata=True, generator=torch.Generator(device=dev).manual_seed(9)
    )
    assert out_b1.frames.shape == (1, 16, 3, 112, 144)
    assert torch.equal(out_b1.present_mask, out_b1.target_masks.sum(dim=(2, 3, 4)) > 0.5)
    assert (meta_b1.gap_index[:, 13:16] >= 2).all()

    # 2. Exact visual-mask-sanity check on real decoded train_v4 clips:
    #    Verify RGB-to-mask spatial correlation stays high on visible reappearance frames
    #    (proving zero coordinate-swap or frame-shift bugs!)
    train_p = Path(DEFAULT_TRAIN_MANIFEST)
    if train_p.exists():
        split_tr = CachedVOSValSplit(train_p, batch_size=4, max_batches=2)
        batches = list(split_tr.iter_gpu_batches(dev, dtype=torch.bfloat16))
        b_a = batches[0]
        b_b = batches[1] if len(batches) > 1 else None
        gen_v = torch.Generator(device=dev).manual_seed(2026)
        b16, m16 = synthesize_long_horizon_clip_gpu(
            b_a, b_b, config="double_occ_only", return_metadata=True, generator=gen_v, use_triton=True
        )
        # Reappearance frames t=7..10 must be bit-exact A[4..7] RGB AND masks!
        assert torch.equal(b16.frames[:, 7:11], b_a.frames[:, 4:8])
        assert torch.equal(b16.target_masks[:, 7:11], b_a.target_masks[:, 4:8])
        # Occluded gaps t=4..6 and t=11..12 must be 100% zero mask & changed pixels vs A[3]/A[7]
        assert (b16.target_masks[:, 4:7] == 0.0).all()
        assert (b16.target_masks[:, 11:13] == 0.0).all()
        assert (b16.frames[:, 4:7].float() - b_a.frames[:, 3:4].float()).abs().mean() > 1e-2
