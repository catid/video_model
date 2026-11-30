"""Tests & GB300 SymInt / Zero-Sync / Microbench Verification for Gen 9A `B1` Online Long-Stride Aug (`g9a_1`)."""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gb300_frontier_archs.synthetic_t16 import b1_longstride_aug as b1_mod
from gb300_frontier_archs.synthetic_t16.b1_longstride_aug import (
    B1LongStrideConfig,
    B1_AUG_PROB_IDX,
    B1_IDX_DIST_PASTE,
    B1_IDX_LONGSTRIDE,
    B1_IDX_OCC,
    B1_PROB_SLOTS,
    build_b1_skip_ds_lut,
    build_compiled_b1_aug,
    compute_b1_cooldown_probs,
    gpu_vos_augment_b1,
    lookup_b1_skip_mask,
    mark_b1_dynamic_hw,
    pack_b1_probs_buffer,
    patch_prefetcher_b1_aug,
    unpatch_prefetcher_b1_aug,
    verify_b1_upstream_read_only,
)
from second_opt.vos import data as vos_data


def _make_synthetic_batch(
    bsz: int = 4,
    t_len: int = 8,
    h: int = 128,
    w: int = 128,
    *,
    device: str | torch.device = "cpu",
    box_radius: int = 16,
    drift_px: int = 1,
    seed: int = 1234,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build deterministic RGB uint8 + smooth-moving binary masks + valid + ignore + distractor tensors."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rgb_u8 = torch.randint(20, 235, (bsz, t_len, h, w, 3), dtype=torch.uint8, generator=gen)
    masks = torch.zeros((bsz, t_len, h, w), dtype=torch.float32)
    ignore = torch.zeros((bsz, t_len, h, w), dtype=torch.bool)
    dist = torch.zeros((bsz, t_len, h, w), dtype=torch.bool)
    valid = torch.ones((bsz, t_len), dtype=torch.bool)

    for b in range(bsz):
        cy0 = h // 2 + ((b % 2) * 2 - 1) * max(4, h // 10)
        cx0 = w // 2 + (((b // 2) % 2) * 2 - 1) * max(4, w // 10)
        for t in range(t_len):
            cy = max(box_radius + 2, min(h - box_radius - 3, cy0 + drift_px * t))
            cx = max(box_radius + 2, min(w - box_radius - 3, cx0 + drift_px * t))
            masks[b, t, cy - box_radius : cy + box_radius, cx - box_radius : cx + box_radius] = 1.0
            # Distinct textured color on object so bilinear warp checks are meaningful
            rgb_u8[b, t, cy - box_radius : cy + box_radius, cx - box_radius : cx + box_radius, 0] = 220
            rgb_u8[b, t, cy - box_radius : cy + box_radius, cx - box_radius : cx + box_radius, 1] = 40 + 30 * (b % 4)
            # Corner ignore & sibling patches disjoint from target
            ignore[b, t, 2:8, 2:8] = True
            dist[b, t, h - 14 : h - 4, w - 14 : w - 4] = True

    dev = torch.device(device)
    return (
        rgb_u8.to(dev),
        masks.to(dev),
        valid.to(dev),
        ignore.to(dev),
        dist.to(dev),
    )


def _mean_adj_iou(masks_bt1hw: torch.Tensor) -> torch.Tensor:
    """Compute per-clip mean adjacent-frame mask IoU over `t=0..T-2` (returns `(B,)`)."""
    m = masks_bt1hw[:, :, 0] > 0.5
    m_prev = m[:, :-1]
    m_next = m[:, 1:]
    inter = (m_prev & m_next).sum(dim=(-2, -1)).to(torch.float32)
    union = (m_prev | m_next).sum(dim=(-2, -1)).to(torch.float32)
    valid_pair = union > 0.5
    iou = torch.where(valid_pair, inter / union.clamp(min=1.0), torch.zeros_like(inter))
    return iou.mean(dim=1)


# ---------------------------------------------------------------------------
# 1. Static Hygiene, Slot Layout & Cooldown Schedule (CPU)
# ---------------------------------------------------------------------------

def test_b1_static_hygiene_and_slot_parity() -> None:
    info = verify_b1_upstream_read_only()
    assert info["prefix_0_16_exact_match"] is True
    assert info["base_slots"] == 17
    assert info["b1_total_slots"] == 22
    assert B1_AUG_PROB_IDX["b1_longstride_prob"] == B1_IDX_LONGSTRIDE == 19
    assert B1_AUG_PROB_IDX["b1_occ_prob"] == B1_IDX_OCC == 20
    assert B1_AUG_PROB_IDX["b1_dist_paste_prob"] == B1_IDX_DIST_PASTE == 21

    # Static AST guard: zero `.item()`, zero `affine_grid`, zero `synchronize` calls in `gpu_vos_augment_b1`!
    aug_src = inspect.getsource(gpu_vos_augment_b1)
    tree = ast.parse(aug_src)
    forbidden_attrs = {"item", "affine_grid", "synchronize"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr not in forbidden_attrs, (
                f"Forbidden call `.{node.func.attr}()` found inside gpu_vos_augment_b1!"
            )

    cfg_v8 = B1LongStrideConfig.for_mode("v8_clean")
    assert (cfg_v8.b1_longstride_prob, cfg_v8.b1_occ_prob, cfg_v8.b1_dist_paste_prob) == (0.50, 0.65, 0.55)
    assert cfg_v8.b1_paste_to_distractor is True
    assert cfg_v8.enforce_zero_self_clone is True
    assert cfg_v8.enforce_zero_temporal_stride is True

    cfg_v9 = B1LongStrideConfig.for_mode("v9")
    assert (cfg_v9.b1_longstride_prob, cfg_v9.b1_occ_prob, cfg_v9.b1_dist_paste_prob) == (0.35, 0.55, 0.50)

    with pytest.raises(ValueError):
        B1LongStrideConfig(b1_longstride_prob=1.5).validate()
    with pytest.raises(ValueError):
        B1LongStrideConfig(b1_small_s_lo=0.40).validate()
    with pytest.raises(ValueError):
        B1LongStrideConfig.for_mode("unknown_mode")


def test_b1_wsd_cooldown_schedule() -> None:
    for mode, expected_peaks, expected_floors in (
        ("v8_clean", (0.50, 0.65, 0.55), (0.15, 0.20, 0.15)),
        ("v9", (0.35, 0.55, 0.50), (0.05, 0.15, 0.10)),
    ):
        for prog in (0.0, 0.30, 0.65):
            p = compute_b1_cooldown_probs(prog, mode=mode)
            assert math.isclose(p["b1_longstride_prob"], expected_peaks[0], abs_tol=1e-7)
            assert math.isclose(p["b1_occ_prob"], expected_peaks[1], abs_tol=1e-7)
            assert math.isclose(p["b1_dist_paste_prob"], expected_peaks[2], abs_tol=1e-7)

        mid = compute_b1_cooldown_probs(0.775, mode=mode)
        assert math.isclose(mid["b1_longstride_prob"], 0.5 * (expected_peaks[0] + expected_floors[0]), abs_tol=1e-6)
        assert math.isclose(mid["b1_occ_prob"], 0.5 * (expected_peaks[1] + expected_floors[1]), abs_tol=1e-6)
        assert math.isclose(mid["b1_dist_paste_prob"], 0.5 * (expected_peaks[2] + expected_floors[2]), abs_tol=1e-6)

        for prog in (0.90, 0.95, 1.00):
            fl = compute_b1_cooldown_probs(prog, mode=mode)
            assert math.isclose(fl["b1_longstride_prob"], expected_floors[0], abs_tol=1e-7)
            assert math.isclose(fl["b1_occ_prob"], expected_floors[1], abs_tol=1e-7)
            assert math.isclose(fl["b1_dist_paste_prob"], expected_floors[2], abs_tol=1e-7)

    buf = np.zeros((B1_PROB_SLOTS,), dtype=np.float32)
    pack_b1_probs_buffer(
        buf,
        {"hflip_prob": 0.5, "occ_aug_prob": 0.25, "copy_paste_prob": 0.35},
        pj_prob=0.40,
        pj_rad=2,
        ppd_prob=0.10,
        eff_min_px=8,
        b1_cfg=B1LongStrideConfig.for_mode("v8_clean"),
    )
    assert math.isclose(float(buf[0]), 0.5, abs_tol=1e-6)
    assert math.isclose(float(buf[15]), 0.40, abs_tol=1e-6)
    assert math.isclose(float(buf[17]), 2.0, abs_tol=1e-6)
    assert math.isclose(float(buf[18]), 8.0, abs_tol=1e-6)
    assert math.isclose(float(buf[B1_IDX_LONGSTRIDE]), 0.50, abs_tol=1e-6)
    assert math.isclose(float(buf[B1_IDX_OCC]), 0.65, abs_tol=1e-6)
    assert math.isclose(float(buf[B1_IDX_DIST_PASTE]), 0.55, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# 2. Bit-Exact `0.0` Legacy Parity & Zero Eval Leakage (CPU)
# ---------------------------------------------------------------------------

def test_b1_bit_exact_legacy_parity_and_eval_bypass() -> None:
    rgb, masks, valid, ign, dist = _make_synthetic_batch(bsz=4, t_len=8, h=96, w=96, seed=77)
    common_kw = dict(
        training=True,
        dtype=torch.float32,
        hflip_prob=0.5,
        affine_prob=0.75,
        scale_range=(0.80, 1.25),
        max_rotation_deg=10.0,
        color_jitter_prob=0.75,
        temporal_reverse_prob=0.25,
        occ_aug_prob=0.35,
        occ_aug_v2=True,
        copy_paste_prob=0.45,
        hard_distractor_prob=0.0,
        tiny_zoom_prob=0.20,
        tiny_zoom_in_prob=0.20,
        scale_jitter_prob=0.25,
        zoom_out_mean_pad=True,
        aniso_ar_prob=0.20,
        anchor_swap_prob=0.20,
        temporal_stride_prob=0.0,
        frame_photo_drift_prob=0.30,
        frame_blur_prob=0.25,
        distractor_bool=dist,
        return_distractor=True,
    )
    g_ref = torch.Generator().manual_seed(2026)
    g_b1 = torch.Generator().manual_seed(2026)
    f_ref, m_ref, v_ref, i_ref, d_ref = vos_data.gpu_vos_augment(
        rgb.clone(), masks.clone(), valid.clone(), ign.clone(), generator=g_ref, **common_kw
    )
    f_b1, m_b1, v_b1, i_b1, d_b1 = gpu_vos_augment_b1(
        rgb.clone(),
        masks.clone(),
        valid.clone(),
        ign.clone(),
        generator=g_b1,
        b1_longstride_prob=0.0,
        b1_paste_to_distractor=False,
        **common_kw,
    )
    assert torch.equal(f_ref, f_b1), f"frames diff={(f_ref - f_b1).abs().max().item()}"
    assert torch.equal(m_ref, m_b1), f"masks diff={(m_ref - m_b1).abs().max().item()}"
    assert torch.equal(v_ref, v_b1)
    assert i_ref is not None and i_b1 is not None and torch.equal(i_ref, i_b1)
    assert d_ref is not None and d_b1 is not None and torch.equal(d_ref, d_b1)

    # Eval/inference (`training=False`): 0.0 diff even when B1 probs are all 1.0!
    f_eval_ref, m_eval_ref, v_eval_ref, i_eval_ref, d_eval_ref = vos_data.gpu_vos_augment(
        rgb.clone(), masks.clone(), valid.clone(), ign.clone(),
        training=False, dtype=torch.float32, distractor_bool=dist, return_distractor=True,
    )
    f_eval_b1, m_eval_b1, v_eval_b1, i_eval_b1, d_eval_b1 = gpu_vos_augment_b1(
        rgb.clone(), masks.clone(), valid.clone(), ign.clone(),
        training=False, dtype=torch.float32, distractor_bool=dist, return_distractor=True,
        b1_longstride_prob=1.0, b1_occ_prob=1.0, b1_dist_paste_prob=1.0, b1_paste_to_distractor=True,
    )
    assert torch.equal(f_eval_ref, f_eval_b1)
    assert torch.equal(m_eval_ref, m_eval_b1)
    assert torch.equal(v_eval_ref, v_eval_b1)
    assert i_eval_ref is not None and i_eval_b1 is not None and torch.equal(i_eval_ref, i_eval_b1)
    assert d_eval_ref is not None and d_eval_b1 is not None and torch.equal(d_eval_ref, d_eval_b1)


# ---------------------------------------------------------------------------
# 3. Sub-Mechanism A: `t=0` Invariance, Exact Target-Preserving Centroids, Tiny Guard & Absent Frame Pan
# ---------------------------------------------------------------------------

def test_b1_t0_invariance_and_target_preserving_centroids() -> None:
    rgb, masks, valid, ign, dist = _make_synthetic_batch(bsz=6, t_len=8, h=128, w=128, box_radius=12, seed=99)
    # Baseline normalized frames with no aug
    f_clean, m_clean, _, _ = gpu_vos_augment_b1(
        rgb.clone(), masks.clone(), valid.clone(), ign.clone(),
        training=False, dtype=torch.float32,
    )
    gen = torch.Generator().manual_seed(31415)
    f_out, m_out, v_out, i_out, d_out, dbg = gpu_vos_augment_b1(
        rgb.clone(), masks.clone(), valid.clone(), ign.clone(),
        training=True,
        dtype=torch.float32,
        hflip_prob=0.0,
        affine_prob=0.0,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        occ_aug_prob=0.0,
        copy_paste_prob=0.0,
        zoom_out_mean_pad=True,
        distractor_bool=dist,
        return_distractor=True,
        b1_longstride_prob=1.0,
        b1_occ_prob=0.0,
        b1_dist_paste_prob=0.0,
        b1_paste_to_distractor=False,
        return_b1_debug=True,
        generator=gen,
    )
    assert dbg["do_b1"].all()
    assert dbg["b1_keep_warp"].all()
    # t=0 prompt mask AND t=0 RGB must be 100% bitwise invariant!
    assert torch.equal(m_out[:, 0], m_clean[:, 0])
    assert torch.equal(f_out[:, 0], f_clean[:, 0])

    # Every t=1..T-1 mask must remain non-empty and land right on `b1_d_out_rest`!
    d_target = dbg["b1_d_out_rest"]  # (B, T-1, 2)
    ys = torch.arange(128, dtype=torch.float32).view(1, 1, 128)
    xs = torch.arange(128, dtype=torch.float32).view(1, 1, 128)
    m_rest = m_out[:, 1:, 0]
    area = m_rest.sum(dim=(-2, -1))
    assert (area >= 40.0).all(), f"Object lost during B1 warp! min_area={area.min().item()}"
    cy_out = ((m_rest.sum(dim=-1) * ys).sum(dim=-1) / area + 0.5) * (2.0 / 128.0) - 1.0
    cx_out = ((m_rest.sum(dim=-2) * xs).sum(dim=-1) / area + 0.5) * (2.0 / 128.0) - 1.0
    err_x = (cx_out - d_target[..., 0]).abs().max().item()
    err_y = (cy_out - d_target[..., 1]).abs().max().item()
    assert err_x < 0.05 and err_y < 0.05, f"Centroid mismatch: err_x={err_x:.4f}, err_y={err_y:.4f}"


def test_b1_tiny_object_scale_guard_and_absent_frame_pan() -> None:
    bsz, t_len, h, w = 8, 8, 256, 256
    rgb = torch.randint(30, 220, (bsz, t_len, h, w, 3), dtype=torch.uint8)
    masks = torch.zeros((bsz, t_len, h, w), dtype=torch.float32)
    valid = torch.ones((bsz, t_len), dtype=torch.bool)
    # Clips 0..3: tiny 12x12 = 144 px (< 256 px and < 0.5% area)
    masks[:4, :, 120:132, 120:132] = 1.0
    # Clips 4..7: large 80x80 = 6400 px (~9.8% area)
    masks[4:, :, 88:168, 88:168] = 1.0
    # Clip 5 has a naturally absent frame at t=3
    masks[5, 3] = 0.0

    gen = torch.Generator().manual_seed(42)
    f_out, m_out, _, _, dbg = gpu_vos_augment_b1(
        rgb, masks, valid,
        training=True,
        dtype=torch.float32,
        hflip_prob=0.5,
        affine_prob=0.5,
        scale_jitter_prob=0.5,
        zoom_out_mean_pad=True,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        occ_aug_prob=0.25,
        occ_aug_v2=True,
        copy_paste_prob=0.0,
        b1_longstride_prob=1.0,
        b1_occ_prob=1.0,
        b1_dist_paste_prob=0.0,
        return_b1_debug=True,
        generator=gen,
    )
    assert torch.isfinite(f_out).all() and torch.isfinite(m_out).all()
    is_small = dbg["b1_is_small_t0"]
    assert is_small[:4].all() and (~is_small[4:]).all()
    s_rest = dbg["b1_s_rest"]
    # Tiny-object scale guard: s_t >= 0.85 strictly for tiny clips!
    assert (s_rest[:4] >= 0.85 - 1e-6).all(), f"Tiny object shrunk below 0.85: {s_rest[:4].min().item()}"
    # Large clips freely sample below 0.85 (down to 0.55)
    assert (s_rest[4:] < 0.85).any(), "Expected large clips to sample scale < 0.85!"
    # Clip 5 already had an absent frame -> MUST NOT be double-occluded!
    assert bool(dbg["already_has_absent"][5].item()) is True
    assert bool(dbg["do_occ_clip"][5].item()) is False
    assert m_out[5, 3].sum().item() == 0.0


# ---------------------------------------------------------------------------
# 4. Sub-Mechanism B: Interior Reappearance & `0%` Mode 3 Box Artifacts
# ---------------------------------------------------------------------------

def test_b1_submechanism_b_interior_reappearance_and_zero_mode3() -> None:
    rgb, masks, valid, _, _ = _make_synthetic_batch(bsz=32, t_len=8, h=96, w=96, box_radius=12, seed=55)
    gen = torch.Generator().manual_seed(1337)
    _, m_out, _, _, dbg = gpu_vos_augment_b1(
        rgb, masks, valid,
        training=True,
        dtype=torch.float32,
        hflip_prob=0.0,
        affine_prob=0.0,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        occ_aug_prob=0.25,
        occ_aug_v2=True,
        occ_min_frames=1,
        occ_max_frames=3,
        copy_paste_prob=0.0,
        b1_longstride_prob=1.0,
        b1_occ_prob=1.0,
        b1_dist_paste_prob=0.0,
        return_b1_debug=True,
        generator=gen,
    )
    occ_mask = dbg["occ_frame_mask"]  # (B, T)
    assert dbg["do_occ_clip"].all()
    # Both t=0 AND t=T-1 are strictly un-occluded -> guaranteed 1 -> 0+ -> 1 interior reappearance!
    assert not occ_mask[:, 0].any(), "t=0 prompt frame was occluded!"
    assert not occ_mask[:, -1].any(), "t=T-1 frame was occluded on B1 clip (breaks interior reappearance)!"
    assert occ_mask[:, 1:-1].any(dim=1).all(), "Every B1-occluded clip must occlude at least 1 interior frame!"
    # Mode mix on B1 clips: 0% Mode 3, both Mode 1 and Mode 2 active!
    assert not dbg["occ_is_m3"].any(), "Mode 3 box artifact fired on B1 clip!"
    assert dbg["occ_is_m1"].any() and dbg["occ_is_m2"].any()
    # Verify real 1 -> 0+ -> 1 reappearance episodes in output masks
    present = m_out.sum(dim=(2, 3, 4)) > 0.5  # (B, T)
    has_reappear = present[:, 0] & (~present[:, 1:-1]).any(dim=1) & present[:, -1]
    assert has_reappear.sum().item() >= 10, f"Too few full reappearance episodes: {has_reappear.sum().item()}/32"

    # Short-clip edge case: T=4 with occ_max_frames=3 must clamp k_run_b1 <= 2 so t=3 stays un-occluded!
    rgb4, masks4, valid4, _, _ = _make_synthetic_batch(bsz=16, t_len=4, h=64, w=64, box_radius=10, seed=56)
    _, _, _, _, dbg4 = gpu_vos_augment_b1(
        rgb4, masks4, valid4,
        training=True,
        dtype=torch.float32,
        hflip_prob=0.0,
        affine_prob=0.0,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        occ_aug_prob=0.25,
        occ_aug_v2=True,
        occ_min_frames=1,
        occ_max_frames=3,
        copy_paste_prob=0.0,
        b1_longstride_prob=1.0,
        b1_occ_prob=1.0,
        b1_dist_paste_prob=0.0,
        return_b1_debug=True,
        generator=torch.Generator().manual_seed(9),
    )
    assert not dbg4["occ_frame_mask"][:, 0].any()
    assert not dbg4["occ_frame_mask"][:, -1].any()


# ---------------------------------------------------------------------------
# 5. Sub-Mechanism C: `L_dist` Union Fix, `t=0` Guard, Pop-In & `b1_skip_mask`
# ---------------------------------------------------------------------------

def test_b1_submechanism_c_ldist_union_and_skip_mask() -> None:
    rgb, masks, valid, ign, _ = _make_synthetic_batch(bsz=16, t_len=8, h=96, w=96, box_radius=12, seed=88)
    gen = torch.Generator().manual_seed(2027)
    # Pass distractor_bool=None (no disk siblings!) and verify B1 copy-paste populates distractor_out!
    f_out, m_out, _, _, d_out, dbg = gpu_vos_augment_b1(
        rgb, masks, valid, ign,
        training=True,
        dtype=torch.float32,
        hflip_prob=0.5,
        affine_prob=0.5,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        occ_aug_prob=0.0,
        copy_paste_prob=0.0,
        distractor_bool=None,
        return_distractor=True,
        b1_longstride_prob=1.0,
        b1_occ_prob=0.0,
        b1_dist_paste_prob=1.0,
        b1_paste_to_distractor=True,
        return_b1_debug=True,
        generator=gen,
    )
    assert dbg["do_cp"].all()
    assert d_out is not None and d_out.dtype == torch.bool
    assert d_out.sum().item() > 0, "Expected non-empty pasted distractor_out even with disk distractor_bool=None!"
    # Strict disjointness: distractor_mask MUST NEVER overlap target mask!
    assert (d_out & (m_out > 0.5)).sum().item() == 0
    # t=0 target mask strictly never overlapped by d_m_clean[:, 0]!
    assert (dbg["d_m_clean"][:, 0] * m_out[:, 0]).sum().item() == 0.0
    # 50% pop-in on t=0: some clips have d_m_clean[:, 0] == 0 while still pasting on t>=1!
    t0_empty_clips = (dbg["d_m_clean"][:, 0].sum(dim=(1, 2, 3)) < 0.5)
    t1_nonempty_clips = (dbg["d_m_clean"][:, 1:].sum(dim=(1, 2, 3, 4)) > 0.5)
    assert t0_empty_clips.any() and (~t0_empty_clips).any(), "Expected ~50% pop-in mix on t=0!"
    assert t1_nonempty_clips.all()

    # Test `b1_skip_mask` LUT: sav_long & lvos_v2 skipped, davis2017 & mosev2 active!
    ds_names = ["davis2017", "sav_long", "mosev2", "lvos_v2"]
    lut = build_b1_skip_ds_lut(ds_names, ("sav_long", "lvos_v2"))
    ds_ids = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
    skip_mask = lookup_b1_skip_mask(ds_ids, lut, 8, torch.device("cpu"))
    assert skip_mask.tolist() == [False, True, False, True, False, True, False, True]

    rgb8, masks8, valid8, _, _ = _make_synthetic_batch(bsz=8, t_len=8, h=96, w=96, box_radius=12, seed=89)
    _, _, _, _, dbg_sk = gpu_vos_augment_b1(
        rgb8, masks8, valid8,
        training=True,
        dtype=torch.float32,
        hflip_prob=0.0,
        affine_prob=0.0,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        occ_aug_prob=0.0,
        copy_paste_prob=0.0,
        b1_longstride_prob=1.0,
        b1_occ_prob=0.0,
        b1_dist_paste_prob=0.0,
        b1_skip_mask=skip_mask,
        return_b1_debug=True,
        generator=torch.Generator().manual_seed(11),
    )
    assert dbg_sk["do_b1"].tolist() == [True, False, True, False, True, False, True, False]


# ---------------------------------------------------------------------------
# 6. Empirical 50/50 Smooth vs Long-Stride Motion & Reappearance Split (CPU)
# ---------------------------------------------------------------------------

def test_b1_empirical_50_50_motion_and_reappearance_split() -> None:
    rgb, masks, valid, _, _ = _make_synthetic_batch(bsz=40, t_len=8, h=128, w=128, box_radius=14, drift_px=1, seed=101)
    _, m_out, _, _, dbg = gpu_vos_augment_b1(
        rgb, masks, valid,
        training=True,
        dtype=torch.float32,
        hflip_prob=0.0,
        affine_prob=0.0,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        occ_aug_prob=0.0,
        occ_aug_v2=True,
        copy_paste_prob=0.0,
        b1_longstride_prob=0.50,
        b1_occ_prob=0.65,
        b1_dist_paste_prob=0.55,
        b1_paste_to_distractor=True,
        return_b1_debug=True,
        generator=torch.Generator().manual_seed(2028),
    )
    do_b1 = dbg["do_b1"]
    n_b1 = int(do_b1.sum().item())
    assert 10 <= n_b1 <= 30, f"Expected ~50% B1 split out of 40, got {n_b1}"
    adj_iou = _mean_adj_iou(m_out)
    smooth_iou = float(adj_iou[~do_b1].mean().item())
    b1_iou = float(adj_iou[do_b1].mean().item())
    assert smooth_iou > 0.85, f"Smooth half should preserve high adj_IoU (>0.85), got {smooth_iou:.3f}"
    assert b1_iou < 0.40, f"B1 half should exhibit large inter-frame motion (<0.40), got {b1_iou:.3f}"


# ---------------------------------------------------------------------------
# 7. Prefetcher Patch / Unpatch Lifecycle & Eval Guard (CPU)
# ---------------------------------------------------------------------------

def test_b1_prefetcher_patch_unpatch_and_eval_guard() -> None:
    import queue
    import threading

    # Build a minimal fake training prefetcher mirroring `AsyncVOSBatchPrefetcher` attributes
    bsz, t_len, h, w = 4, 8, 64, 64
    rgb, masks, valid, _, _ = _make_synthetic_batch(bsz=bsz, t_len=t_len, h=h, w=w, box_radius=10, seed=12)
    packed_m = np.packbits((masks.numpy() > 0.5).astype(np.uint8), axis=-1, bitorder="little")

    def _make_fake_pref(*, training: bool = True, augment: bool = True) -> Any:
        pref = SimpleNamespace()
        pref.training = training
        pref.augment = augment
        pref.device = torch.device("cpu")
        pref.is_cuda = False
        pref.dtype = torch.float32
        pref._copy_stream = None
        pref._compile_gpu_aug = False
        pref.load_distractors = False
        pref._dataset_has_ignore = False
        pref._aug_lock = threading.Lock()
        pref._target_hw = None
        pref.aug_kwargs = {"occ_aug_prob": 0.25, "copy_paste_prob": 0.35, "occ_aug_v2": True}
        pref.prompt_jitter_prob = 0.0
        pref.prompt_jitter_radius = 1
        pref.prompt_part_drop_prob = 0.0
        pref._ever_enabled_augs = {"hflip_prob", "affine_prob", "occ_aug_prob", "copy_paste_prob"}
        pref._pj_radius_cap = 3
        pref._compiled_aug_fn = None
        pref._compiled_aug_sig = None
        pref._probs_host_pin = None
        pref._probs_host_np = None
        pref._probs_gpu = None
        pref.loader = SimpleNamespace(
            dataset=SimpleNamespace(width=w, height=h, t_len=t_len, dataset_names=["davis2017", "sav_long", "mosev2"])
        )
        slot = SimpleNamespace(
            rgb=rgb.clone(),
            masks_p=torch.from_numpy(packed_m.copy()),
            valid=valid.to(torch.uint8),
            ignore_p=torch.zeros_like(torch.from_numpy(packed_m)),
            distractor_p=None,
            weights=torch.ones((bsz,), dtype=torch.float32),
            ds_ids=torch.tensor([0, 1, 2, 0], dtype=torch.long),
            has_ignore=False,
            has_distractor=False,
        )
        pref._slots = [slot]
        pref._ready_q = queue.Queue()
        pref._free_q = queue.Queue()
        pref._ready_q.put(0)

        def _snapshot():
            with pref._aug_lock:
                return (
                    dict(pref.aug_kwargs),
                    float(pref.prompt_jitter_prob),
                    int(pref.prompt_jitter_radius),
                    float(pref.prompt_part_drop_prob),
                    pref._target_hw,
                    frozenset(pref._ever_enabled_augs),
                    int(pref._pj_radius_cap),
                )

        def _set_aug_probs(**kw):
            with pref._aug_lock:
                for k, v in kw.items():
                    if v is not None:
                        pref.aug_kwargs[k] = float(v)

        def _get_aug_probs():
            with pref._aug_lock:
                return {k: float(v) for k, v in pref.aug_kwargs.items() if isinstance(v, (int, float))}

        pref._snapshot_aug_state = _snapshot
        pref.set_aug_probs = _set_aug_probs
        pref.get_aug_probs = _get_aug_probs
        pref._get_or_build_compiled_aug = lambda *a, **k: None
        pref._build_gpu_batch_async = lambda **k: None
        pref.next_batch = lambda: None
        pref.flush_gpu_queue = lambda: 0
        return pref

    # Hard zero-eval-leakage guard!
    with pytest.raises(ValueError, match="eval/non-training"):
        patch_prefetcher_b1_aug(_make_fake_pref(training=False, augment=True))
    with pytest.raises(ValueError, match="augment=False"):
        patch_prefetcher_b1_aug(_make_fake_pref(training=True, augment=False))

    pref = _make_fake_pref(training=True, augment=True)
    cfg = B1LongStrideConfig.for_mode("v8_clean", b1_longstride_prob=1.0, b1_dist_paste_prob=1.0, b1_occ_prob=0.0)
    rep = patch_prefetcher_b1_aug(pref, cfg)
    assert rep["patched"] is True
    assert rep["n_skip_datasets_matched"] == 1  # sav_long
    assert pref.get_aug_probs()["b1_longstride_prob"] == 1.0

    # Self-clone and temporal-stride locks enforced!
    with pytest.raises(ValueError, match="hard_distractor_prob"):
        pref.set_aug_probs(hard_distractor_prob=0.1)
    with pytest.raises(ValueError, match="temporal_stride_prob"):
        pref.set_aug_probs(temporal_stride_prob=0.1)

    batch = pref.next_batch()
    assert batch.distractor_mask is not None
    assert (batch.distractor_mask & (batch.target_masks > 0.5)).sum().item() == 0

    pref.set_aug_probs(b1_longstride_prob=0.15, b1_occ_prob=0.20, b1_dist_paste_prob=0.15)
    assert math.isclose(pref.get_aug_probs()["b1_longstride_prob"], 0.15, abs_tol=1e-6)

    assert unpatch_prefetcher_b1_aug(pref) is True
    assert "b1_longstride_prob" not in pref.aug_kwargs
    assert unpatch_prefetcher_b1_aug(pref) is False


def test_b1_zoom_out_mean_pad_per_frame_oob_and_dynamic_probs_tensor() -> None:
    """Verify per-frame `zoom_out_mean_pad` OOB uses `grid_bt` (0 reflected ghosts!) & dynamic 22-slot probs work."""
    bsz, t_len, h, w = 4, 6, 96, 96
    # Bright solid-white frame (RGB=255 -> normalized >> 1.5 everywhere); any OOB ImageNet-mean pixel becomes ~0.0!
    rgb_u8 = torch.full((bsz, t_len, h, w, 3), 255, dtype=torch.uint8)
    masks = torch.zeros((bsz, t_len, h, w), dtype=torch.float32)
    masks[:, :, 36:60, 36:60] = 1.0
    valid = torch.ones((bsz, t_len), dtype=torch.bool)

    probs = torch.zeros((B1_PROB_SLOTS,), dtype=torch.float32)
    probs[18] = 8.0  # min_prompt_pixels
    probs[B1_IDX_LONGSTRIDE] = 1.0
    probs[B1_IDX_OCC] = 0.0
    probs[B1_IDX_DIST_PASTE] = 0.0

    f_pad, _, _, _, dbg = gpu_vos_augment_b1(
        rgb_u8,
        masks,
        valid,
        training=True,
        dtype=torch.float32,
        hflip_prob=0.0,
        affine_prob=0.0,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        occ_aug_prob=0.0,
        copy_paste_prob=0.0,
        zoom_out_mean_pad=True,
        probs_tensor=probs,
        min_prompt_pixels_tensor=probs[18],
        b1_longstride_prob=1.0,
        b1_occ_prob=1.0,
        b1_dist_paste_prob=1.0,
        b1_s_lo=0.55,
        b1_s_hi=0.60,
        return_b1_debug=True,
        generator=torch.Generator().manual_seed(7),
    )
    assert dbg["do_b1"].all()
    # t=0 had NO zoom-out so all pixels are white (normalized > 1.5); t>=1 zoomed out 0.55..0.60x so OOB pixels are 0.0!
    assert (f_pad[:, 0] > 1.5).all(), "t=0 should have zero OOB padding when clip affine is identity!"
    oob_zero_frac = (f_pad[:, 1:].abs().amax(dim=2) < 1e-4).to(torch.float32).mean().item()
    assert oob_zero_frac > 0.35, f"Expected per-frame OOB ImageNet-mean fill on zoomed-out B1 frames, got {oob_zero_frac:.3f}"

    # Flip probs[19] -> 0.0 dynamically with static b1_longstride_prob=1.0: do_b1 becomes all-False!
    probs[B1_IDX_LONGSTRIDE] = 0.0
    f_off, m_off, _, _, dbg_off = gpu_vos_augment_b1(
        rgb_u8,
        masks,
        valid,
        training=True,
        dtype=torch.float32,
        hflip_prob=0.0,
        affine_prob=0.0,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        occ_aug_prob=0.0,
        copy_paste_prob=0.0,
        zoom_out_mean_pad=True,
        probs_tensor=probs,
        min_prompt_pixels_tensor=probs[18],
        b1_longstride_prob=1.0,
        b1_occ_prob=1.0,
        b1_dist_paste_prob=1.0,
        return_b1_debug=True,
        generator=torch.Generator().manual_seed(7),
    )
    assert not dbg_off["do_b1"].any()
    assert (f_off > 1.5).all()
    assert torch.equal(m_off[:, :, 0], masks)


# ---------------------------------------------------------------------------
# 8. GB300 GPU: SymInt Zero-Recompile (256->384->512->640), Zero D2H Syncs & Microbenchmark
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 SymInt & speed verification")
def test_b1_gb300_symint_zero_recompile_zero_sync_and_microbench() -> None:
    device = torch.device("cuda")
    bsz, t_len = 4, 8

    aug_kw = {
        "hflip_prob": 0.5,
        "affine_prob": 0.75,
        "color_jitter_prob": 0.75,
        "temporal_reverse_prob": 0.25,
        "occ_aug_prob": 0.25,
        "occ_aug_v2": True,
        "occ_max_frames": 3,
        "copy_paste_prob": 0.35,
        "hard_distractor_prob": 0.0,
        "tiny_zoom_prob": 0.15,
        "tiny_zoom_in_prob": 0.15,
        "scale_jitter_prob": 0.25,
        "scale_jitter_range": (0.70, 1.65),
        "zoom_out_mean_pad": True,
        "aniso_ar_prob": 0.15,
        "anchor_swap_prob": 0.20,
        "anchor_swap_monotonic": True,
        "temporal_stride_prob": 0.0,
        "frame_photo_drift_prob": 0.30,
        "frame_blur_prob": 0.20,
    }
    ever_on = frozenset(k for k, v in aug_kw.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0.0) | {
        "prompt_jitter_prob",
        "prompt_part_drop_prob",
        "b1_longstride_prob",
    }
    b1_cfg = B1LongStrideConfig.for_mode("v8_clean")

    # Pre-create GPU inputs for all 4 progressive training resolutions!
    res_inputs: dict[int, tuple[torch.Tensor, ...]] = {}
    for hw in (256, 384, 512, 640):
        rgb_u8, masks_f, valid_b, ign_b, dist_b = _make_synthetic_batch(
            bsz=bsz, t_len=t_len, h=hw, w=hw, device=device, box_radius=max(12, hw // 16), seed=hw
        )
        fr_in = rgb_u8.permute(0, 1, 4, 2, 3).contiguous().to(dtype=torch.float32).mul_(1.0 / 255.0)
        mk_in = masks_f.unsqueeze(2)
        ig_in = ign_b.unsqueeze(2).to(dtype=torch.float32)
        ds_in = dist_b.unsqueeze(2).to(dtype=torch.float32)
        res_inputs[hw] = (fr_in, mk_in, valid_b, ig_in, ds_in)

    probs_pin = torch.zeros((B1_PROB_SLOTS,), dtype=torch.float32, pin_memory=True)
    probs_np = probs_pin.numpy()
    probs_gpu = torch.zeros((B1_PROB_SLOTS,), dtype=torch.float32, device=device)
    skip_mask_gpu = torch.tensor([False, True, False, False], dtype=torch.bool, device=device)

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    compiled_b1 = build_compiled_b1_aug(
        aug_kw=aug_kw,
        ever_on=ever_on,
        b1_cfg=b1_cfg,
        pj_cap=3,
        out_dtype=torch.bfloat16,
    )

    # Initial trace on 256x256
    pack_b1_probs_buffer(probs_np, aug_kw, pj_prob=0.40, pj_rad=1, ppd_prob=0.10, eff_min_px=4, b1_cfg=b1_cfg)
    probs_gpu.copy_(probs_pin, non_blocking=True)
    fr0, mk0, vo0, ig0, ds0 = res_inputs[256]
    mark_b1_dynamic_hw(fr0, mk0, ig0, ds0)
    out0 = compiled_b1(fr0, mk0, vo0, ig0, ds0, probs_gpu, skip_mask_gpu)
    torch.cuda.synchronize()
    frames_after_256 = int(torch._dynamo.utils.counters["frames"]["total"])
    assert frames_after_256 == 1, f"Expected 1 compiled graph at 256^2, got {frames_after_256}"

    # Sweep 256 -> 384 -> 512 -> 640 with live WSD cooldown & skip-mask mutations under STRICT zero-sync error mode!
    res_schedule = [
        (256, 0.20, 1, [False, False, False, False]),
        (384, 0.55, 2, [False, True, False, False]),
        (512, 0.775, 3, [True, False, True, False]),
        (640, 0.95, 3, [False, False, False, True]),
    ]
    prev_sync_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for hw, progress, pj_r, skip_list in res_schedule:
            cd = compute_b1_cooldown_probs(progress, mode="v8_clean")
            step_kw = {**aug_kw, **cd}
            pack_b1_probs_buffer(
                probs_np, step_kw, pj_prob=0.35, pj_rad=pj_r, ppd_prob=0.10, eff_min_px=8, b1_cfg=b1_cfg
            )
            probs_gpu.copy_(probs_pin, non_blocking=True)
            skip_mask_gpu.copy_(torch.tensor(skip_list, dtype=torch.bool), non_blocking=True)
            fr_i, mk_i, vo_i, ig_i, ds_i = res_inputs[hw]
            mark_b1_dynamic_hw(fr_i, mk_i, ig_i, ds_i)
            fr_o, pm_o, mk_o, v_o, pres_o, ig_o, ds_o = compiled_b1(
                fr_i, mk_i, vo_i, ig_i, ds_i, probs_gpu, skip_mask_gpu
            )
            assert fr_o.shape == (bsz, t_len, 3, hw, hw) and fr_o.dtype == torch.bfloat16
            assert pm_o.shape == (bsz, 1, hw, hw)
            assert mk_o.shape == (bsz, t_len, 1, hw, hw)
            assert ds_o is not None and ds_o.shape == (bsz, t_len, 1, hw, hw)
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync_mode)

    torch.cuda.synchronize()
    frames_after_sweep = int(torch._dynamo.utils.counters["frames"]["total"])
    assert frames_after_sweep == 1, (
        f"SymInt recompile detected across 256->384->512->640! frames={frames_after_sweep}"
    )

    # Verify Triton coalesced affine_grid_2d parity (including odd non-pow2 shapes!), autocast & 0 register spills!
    for th_h, th_w in ((256, 256), (384, 384), (257, 333), (640, 640)):
        th_test = torch.randn(4, 2, 3, device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g_tri = b1_mod._b1_affine_grid_2d_op(th_test, th_h, th_w)
        g_ref = vos_data._affine_grid_2d(th_test, th_h, th_w)
        assert g_tri.dtype == torch.float32 and (g_tri - g_ref).abs().max().item() < 1e-6
    if b1_mod._HAS_TRITON_B1:
        th_c = torch.randn(4, 2, 3, device=device, dtype=torch.float32).contiguous()
        out_c = th_c.new_empty((4, 512, 512, 2))
        ck = b1_mod._b1_affine_grid_2d_kernel[(4 * 512, 2)](th_c, out_c, 4, 512, 512, BLOCK_W=256, num_warps=4)
        n_spills = int(getattr(ck, "n_spills", getattr(ck.metadata, "n_spills", 0)))
        smem = int(getattr(ck.metadata, "shared", 0))
        assert n_spills == 0 and smem <= 99 * 1024, f"spills={n_spills} smem={smem}"

    # Check disjointness on the 640^2 output after sync
    assert (ds_o & (mk_o > 0.5)).sum().item() == 0
    assert torch.isfinite(fr_o).all() and torch.isfinite(mk_o).all()

    # Microbenchmark compiled B1 vs compiled baseline (`b1_longstride_prob=0.0`) at 512^2 and 640^2!
    base_cfg = B1LongStrideConfig(
        b1_longstride_prob=0.0,
        b1_occ_prob=0.0,
        b1_dist_paste_prob=0.0,
        b1_paste_to_distractor=False,
    )
    ever_on_base = ever_on - {"b1_longstride_prob"}
    compiled_base = build_compiled_b1_aug(
        aug_kw=aug_kw,
        ever_on=ever_on_base,
        b1_cfg=base_cfg,
        pj_cap=3,
        out_dtype=torch.bfloat16,
    )
    pack_b1_probs_buffer(probs_np, aug_kw, pj_prob=0.40, pj_rad=3, ppd_prob=0.10, eff_min_px=8, b1_cfg=b1_cfg)
    probs_gpu.copy_(probs_pin, non_blocking=True)
    skip_zero = torch.zeros((bsz,), dtype=torch.bool, device=device)

    def _bench(fn, hw: int, n_warm: int = 10, n_it: int = 40) -> float:
        fr_i, mk_i, vo_i, ig_i, ds_i = res_inputs[hw]
        for _ in range(n_warm):
            mark_b1_dynamic_hw(fr_i, mk_i, ig_i, ds_i)
            fn(fr_i, mk_i, vo_i, ig_i, ds_i, probs_gpu, skip_zero)
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(n_it):
            mark_b1_dynamic_hw(fr_i, mk_i, ig_i, ds_i)
            fn(fr_i, mk_i, vo_i, ig_i, ds_i, probs_gpu, skip_zero)
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) / float(n_it)

    base_512_ms = _bench(compiled_base, 512)
    b1_512_ms = _bench(compiled_b1, 512)
    delta_512_ms = b1_512_ms - base_512_ms
    base_640_ms = _bench(compiled_base, 640)
    b1_640_ms = _bench(compiled_b1, 640)
    delta_640_ms = b1_640_ms - base_640_ms
    print(
        f"\n[B1 GB300 Microbench B=4 T=8] "
        f"512^2: base={base_512_ms:.3f}ms B1={b1_512_ms:.3f}ms (delta={delta_512_ms:+.3f}ms) | "
        f"640^2: base={base_640_ms:.3f}ms B1={b1_640_ms:.3f}ms (delta={delta_640_ms:+.3f}ms)"
    )
    assert delta_512_ms < 0.40, f"B1 512^2 overhead exceeded <0.40 ms gate: {delta_512_ms:+.3f} ms"
    assert delta_640_ms < 0.60, f"B1 640^2 overhead too high: {delta_640_ms:+.3f} ms"
