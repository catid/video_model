"""Adversarial, invariant, and Wave-22-parity CPU tests for Wave-23 VOS Augmentations.

Covers `src/data/vos_dataset.py` Wave-23 additions:
  1. Strict Wave-22 bit-exact parity & ZERO extra RNG draws when all Wave-23 knobs are OFF
     (comparing directly against live `/home/catid/distill_vos/src/data/vos_dataset.py`), plus
     `object.__new__(VOSTrainClipDataset)` test-stub compatibility.
  2. Candidate 1 (`occluder_sweep_prob`): Moving same-clip sweeping partial-occluder strip
     (`t=0` untouched, `255` void preserved, smooth monotonic sweep centroid, guaranteed
     post-sweep reappearance, `T=8` & `T=16` Chunk-Carry midpoint straddling, zero global RNG drift).
  3. Candidate 2 (`copy_paste_max_pastes`, `copy_paste_peer_scale_prob`): Multi-paste crowd boost
     (`K=1 -> K=3`), peer-scale area matching, dynamic crossing trajectories (`t_cross`),
     `max_objects` cap (`K=1`, `K=3`, `K=20`), void preservation, and CARBON-5 disjoint prompts.
  4. Candidate 3a (`adaptive_source_aug`, `adaptive_source_aug_scales`): Exact per-source family
     multipliers (`davis`, `mose`, `ytvos`, `autolabel*`), strict `0.0 -> 0.0` preservation,
     and exact-over-prefix override precedence.
  5. Candidate 3b (`temporal_boomerang_prob`): Smooth non-repeating boomerang turnaround sampling
     across short (`n=2..19`) and long videos at `T=8` & `T=16` (`indices[0] in non_empty`,
     zero consecutive frozen duplicates when `n >= 2`, genuine reversal).
  6. Combined Wave-22 + Wave-23 stress on odd/prime shapes at `T=8` and `T=16`, multi-worker
     DataLoader determinism, parameter validation, and real-clip smoke test on
     `train_distill_v3_clean_clips.json`.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.vos_dataset import (
    DEFAULT_ADAPTIVE_SOURCE_AUG_SCALES,
    VOSTrainClipDataset,
    vos_worker_init_fn,
)

REAL_TRAIN_V3_MANIFEST = Path("/home/catid/distill_vos_env/data/manifests/train_distill_v3_clean_clips.json")
LIVE_VOS_DATASET_PATH = Path("/home/catid/distill_vos/src/data/vos_dataset.py")


def _make_synthetic_vos_manifest(
    root: Path,
    *,
    num_videos: int = 5,
    num_frames: int = 20,
    hw: Tuple[int, int] = (128, 192),
    objs_per_video: int = 1,
    include_void: bool = True,
    datasets: Tuple[str, ...] = ("mose", "davis17", "ytvos19", "autolabel_v2", "autolabel_4k"),
    obj_hw_by_video: Dict[int, Tuple[int, int]] | None = None,
) -> Path:
    """Create a rich synthetic multi-source `edge_vos_v1` dataset with moving objects and void borders."""
    h, w = hw
    videos: List[Dict[str, Any]] = []
    palette = [
        (220, 50, 50),
        (45, 210, 65),
        (50, 100, 230),
        (230, 190, 40),
        (205, 60, 210),
    ]
    for vi in range(num_videos):
        uid = f"w23_vid_{vi:02d}"
        ds_name = datasets[vi % len(datasets)]
        img_dir = root / "images" / uid
        msk_dir = root / "masks" / uid
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)

        frames_meta: List[Dict[str, Any]] = []
        obj_ids = list(range(1, objs_per_video + 1))
        first_map = {str(oid): 0 for oid in obj_ids}
        bg_val = 70 + 20 * (vi % 4)
        for fi in range(num_frames):
            yy = np.linspace(0, 45, h, dtype=np.uint8)[:, None]
            xx = np.linspace(0, 45, w, dtype=np.uint8)[None, :]
            rgb = np.empty((h, w, 3), dtype=np.uint8)
            rgb[:, :, 0] = np.clip(bg_val + xx, 0, 255)
            rgb[:, :, 1] = np.clip(bg_val + yy, 0, 255)
            rgb[:, :, 2] = np.clip(bg_val + ((xx.astype(np.int32) + yy.astype(np.int32)) // 2), 0, 255)
            msk = np.zeros((h, w), dtype=np.uint8)
            present: List[int] = []

            for k_i, oid in enumerate(obj_ids):
                if obj_hw_by_video is not None and vi in obj_hw_by_video:
                    bh, bw = obj_hw_by_video[vi]
                else:
                    bh, bw = max(18, h // 4), max(22, w // 6)
                cy = int(round((0.25 + 0.45 * ((k_i + (vi % 2) * 0.30) % 1.0)) * max(h - bh - 16, 1))) + 8
                cx = int(round((0.15 + 0.35 * ((k_i * 0.37 + vi * 0.19) % 1.0)) * max(w - bw - 24, 1))) + 8 + fi
                cx = min(max(cx, 6), max(6, w - bw - 6))
                cy = min(max(cy, 6), max(6, h - bh - 6))
                msk[cy : cy + bh, cx : cx + bw] = oid
                col = palette[(vi + k_i) % len(palette)]
                rgb[cy : cy + bh, cx : cx + bw] = col
                present.append(oid)

            if include_void:
                msk[0:4, :] = 255
                msk[h - 4 : h, :] = 255
                rgb[0:4, :] = (18, 28, 215)
                rgb[h - 4 : h, :] = (18, 28, 215)

            img_rel = f"images/{uid}/{fi:05d}.jpg"
            msk_rel = f"masks/{uid}/{fi:05d}.png"
            Image.fromarray(rgb, mode="RGB").save(root / img_rel, quality=92)
            Image.fromarray(msk, mode="L").save(root / msk_rel)
            frames_meta.append(
                {
                    "frame_idx": fi,
                    "image_rel": img_rel,
                    "mask_rel": msk_rel,
                    "present_objects": present,
                }
            )

        videos.append(
            {
                "uid": uid,
                "dataset": ds_name,
                "height": h,
                "width": w,
                "num_frames": num_frames,
                "object_ids": obj_ids,
                "object_first_frame_idx": first_map,
                "frames": frames_meta,
            }
        )

    manifest_path = root / "manifest_w23.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump({"schema": "edge_vos_v1", "videos": videos}, fh)
    return manifest_path


def _load_live_vos_dataset_cls() -> type:
    spec = importlib.util.spec_from_file_location("live_vos_dataset_w22_ref", LIVE_VOS_DATASET_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.VOSTrainClipDataset


def test_wave23_off_bit_exact_parity_against_live_wave22(tmp_path: Path) -> None:
    """When all Wave-23 knobs are OFF, staged code MUST match live Wave-22 bit-for-bit + 0 extra RNG draws."""
    manifest = _make_synthetic_vos_manifest(tmp_path, num_videos=4, num_frames=16, hw=(96, 160), objs_per_video=2)
    LiveDataset = _load_live_vos_dataset_cls()

    for label, w22_kwargs in (
        ("legacy_all_off", {}),
        (
            "wave22_all_on_wave23_off",
            dict(
                camera_affine_prob=0.50,
                copy_paste_prob=0.50,
                video_photo_aug_prob=0.50,
                var_stride_prob=0.40,
                prompt_mask_jitter_prob=0.40,
            ),
        ),
    ):
        common = dict(
            manifest_path=manifest,
            data_root=tmp_path,
            clip_len=8,
            crop_hw=(80, 128),
            max_objects=3,
            temporal_stride_mix=True,
            tiny_zoom_prob=0.20,
            scale_jitter_prob=0.25,
            prompt_part_drop_prob=0.15,
            dataset_weights={"mose": 1, "davis17": 1, "ytvos19": 1, "autolabel_v2": 1},
            **w22_kwargs,
        )
        ds_live = LiveDataset(**common)
        ds_staged = VOSTrainClipDataset(**common)

        random.seed(20261130)
        live_items = [ds_live[i] for i in range(12)]
        live_rng_state = random.getstate()

        random.seed(20261130)
        staged_items = [ds_staged[i] for i in range(12)]
        staged_rng_state = random.getstate()

        assert staged_rng_state == live_rng_state, f"RNG state diverged for {label}!"
        for idx, (a, b) in enumerate(zip(live_items, staged_items)):
            assert torch.equal(a["frames"], b["frames"]), f"frames mismatch at idx={idx} ({label})"
            assert torch.equal(a["masks"], b["masks"]), f"masks mismatch at idx={idx} ({label})"
            assert torch.equal(a["prompt_masks"], b["prompt_masks"]), f"prompt_masks mismatch at idx={idx} ({label})"
            assert torch.equal(a["has_prompt"], b["has_prompt"]), f"has_prompt mismatch at idx={idx} ({label})"
            assert torch.equal(a["valid_objects"], b["valid_objects"]), f"valid_objects mismatch at idx={idx} ({label})"

    # `object.__new__` stub compatibility check (mirrors test_wave13_distill.py:781)
    stub = object.__new__(VOSTrainClipDataset)
    assert stub.occluder_sweep_prob == 0.0
    assert stub.copy_paste_max_pastes == 1
    assert stub.copy_paste_peer_scale_prob == 0.0
    assert stub.adaptive_source_aug is False
    assert stub.temporal_boomerang_prob == 0.0


@pytest.mark.parametrize("t_len", [8, 16])
def test_candidate1_occluder_sweep_invariants_t8_and_t16(tmp_path: Path, t_len: int) -> None:
    """Candidate 1: same-clip sweeping strip preserves t=0 & void-255, sweeps monotonically, guarantees reappearance."""
    manifest = _make_synthetic_vos_manifest(tmp_path, num_videos=2, num_frames=20, hw=(96, 160), objs_per_video=1)
    ds = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=tmp_path,
        clip_len=t_len,
        crop_hw=(96, 160),
        occluder_sweep_prob=1.0,
        occluder_sweep_feather_px=1,
        dataset_weights={"mose": 1, "davis17": 1},
    )

    h, w = 96, 160
    # Construct clean clip with a stationary centered target and void borders
    base_rgbs = []
    base_masks = np.zeros((t_len, h, w), dtype=np.uint8)
    for t in range(t_len):
        rgb = np.full((h, w, 3), 100, dtype=np.uint8)
        rgb[:, :, 0] = np.clip(60 + np.linspace(0, 80, w, dtype=np.uint8)[None, :], 0, 255)
        rgb[32:64, 62:98] = (230, 40, 40)
        rgb[0:4, :] = (10, 20, 200)
        base_masks[t, 32:64, 62:98] = 1
        base_masks[t, 0:4, :] = 255
        base_rgbs.append(rgb)

    torch.manual_seed(77)
    np.random.seed(77)
    t_state_before = torch.get_rng_state()
    np_state_before = np.random.get_state()[1].copy()

    cross_midpoint_hits = 0
    monotonic_hits = 0
    swept_trials = 0
    for seed_i in range(25):
        rng = random.Random(900 + seed_i)
        out_rgbs, out_masks, eff_prio = ds._apply_moving_occluder_sweep(
            cropped_rgbs_np=[r.copy() for r in base_rgbs],
            raw_masks=base_masks.copy(),
            priority_oid=None,
            rng=rng,
        )
        assert eff_prio == 1
        # Frame 0 MUST be 100% bit-for-bit untouched
        assert np.array_equal(out_rgbs[0], base_rgbs[0])
        assert np.array_equal(out_masks[0], base_masks[0])
        # Void-255 pixels MUST be 100% preserved across all T frames (RGB and mask!)
        for t in range(t_len):
            void_t = base_masks[t] == 255
            assert np.all(out_masks[t][void_t] == 255)
            assert np.array_equal(out_rgbs[t][void_t], base_rgbs[t][void_t])

        # Identify frames where the sweeping strip actually painted pixels
        changed_ts = [t for t in range(t_len) if not np.array_equal(out_rgbs[t], base_rgbs[t])]
        assert len(changed_ts) >= 2
        assert changed_ts[0] >= 1
        assert changed_ts[-1] <= t_len - 2
        # Post-sweep reappearance: target MUST remain cleanly visible on t > t_e
        reappear_area = max(int(np.count_nonzero(out_masks[t] == 1)) for t in range(changed_ts[-1] + 1, t_len))
        assert reappear_area >= 32 * 36  # untouched post-sweep frames!
        # Target pixels actually occluded during sweep
        occ_tgt_px = sum(
            int(np.count_nonzero((base_masks[t] == 1) & (out_masks[t] == 0))) for t in changed_ts
        )
        assert occ_tgt_px >= 8
        # Verify GT zeroed wherever strip overlaps target
        for t in changed_ts:
            strip_px = np.any(out_rgbs[t] != base_rgbs[t], axis=-1)
            # Every interior occluded target pixel must have mask == 0
            assert not np.any(strip_px & (out_masks[t] == 1) & (base_masks[t] == 1))

        # Check smooth monotonic centroid progression across swept frames!
        centroids = []
        for t in changed_ts:
            diff_m = np.any(out_rgbs[t] != base_rgbs[t], axis=-1)
            ys_d, xs_d = np.nonzero(diff_m)
            if ys_d.size > 0:
                centroids.append((float(ys_d.mean()), float(xs_d.mean())))
        if len(centroids) >= 2:
            dxs = [centroids[i + 1][1] - centroids[i][1] for i in range(len(centroids) - 1)]
            dys = [centroids[i + 1][0] - centroids[i][0] for i in range(len(centroids) - 1)]
            total_disp = math.hypot(centroids[-1][1] - centroids[0][1], centroids[-1][0] - centroids[0][0])
            assert total_disp >= 3.0, f"Sweep did not move smoothly (disp={total_disp:.2f})"
            # Dominant axis displacements should be monotonic in sign
            dom = dxs if abs(centroids[-1][1] - centroids[0][1]) >= abs(centroids[-1][0] - centroids[0][0]) else dys
            if all(d >= -1.0 for d in dom) or all(d <= 1.0 for d in dom):
                monotonic_hits += 1
        if t_len >= 12 and changed_ts[0] < (t_len // 2) <= changed_ts[-1]:
            cross_midpoint_hits += 1
        swept_trials += 1

    assert swept_trials == 25
    assert monotonic_hits >= 22, f"Expected monotonic constant-velocity sweeps, got {monotonic_hits}/25"
    if t_len == 16:
        assert cross_midpoint_hits >= 6, f"Expected cross-chunk T=8+8 sweeps, got {cross_midpoint_hits}/25"

    # Zero global Torch / NumPy RNG side effects
    assert torch.equal(torch.get_rng_state(), t_state_before)
    assert np.array_equal(np.random.get_state()[1], np_state_before)

    # Edge case: T=3 too short -> safe no-op
    short_rgbs, short_masks, _ = ds._apply_moving_occluder_sweep(
        cropped_rgbs_np=[r.copy() for r in base_rgbs[:3]],
        raw_masks=base_masks[:3].copy(),
        priority_oid=1,
        rng=random.Random(1),
    )
    assert np.array_equal(short_masks, base_masks[:3])
    assert all(np.array_equal(a, b) for a, b in zip(short_rgbs, base_rgbs[:3]))


def test_candidate2_multi_paste_crowd_boost_and_peer_scale_crossing(tmp_path: Path) -> None:
    """Candidate 2: copy_paste_max_pastes=2 boosts K=1->K=3; peer_scale matches area & synthesizes crossing."""
    # Video 0 has a medium 36x36 host object; Videos 1..4 have tiny (12x12) and large (54x68) donor objects
    manifest = _make_synthetic_vos_manifest(
        tmp_path,
        num_videos=5,
        num_frames=12,
        hw=(128, 192),
        objs_per_video=1,
        include_void=True,
        obj_hw_by_video={0: (36, 36), 1: (14, 14), 2: (56, 68), 3: (16, 16), 4: (52, 60)},
    )

    # 1. Multi-paste crowd boost (K=1 -> K=3) + CARBON-5 disjoint prompt check + void preservation
    ds_crowd = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=tmp_path,
        clip_len=8,
        crop_hw=(128, 192),
        max_objects=3,
        copy_paste_prob=1.0,
        copy_paste_distractor_prob=0.0,
        copy_paste_max_pastes=2,
        copy_paste_peer_scale_prob=0.0,
        prompt_mask_jitter_prob=0.80,
        dataset_weights={"mose": 1, "davis17": 1, "ytvos19": 1, "autolabel_v2": 1, "autolabel_4k": 1},
    )
    k3_hits = 0
    for s in range(15):
        random.seed(400 + s)
        item = ds_crowd[0]
        k_val = int(item["valid_objects"].sum().item())
        assert 1 <= k_val <= 3
        if k_val == 3:
            k3_hits += 1
        # CARBON-5: zero multi-object prompt overlap & zero void bleed
        pm_sum = item["prompt_masks"].sum(dim=1)  # [T, H, W]
        assert float(pm_sum.max().item()) <= 1.0 + 1e-6
        void_m = item["masks"] == 255
        if void_m.any():
            assert float(pm_sum[void_m].max().item()) == 0.0
    assert k3_hits >= 10, f"Expected K=1->K=3 crowd boost via copy_paste_max_pastes=2, got {k3_hits}/15"

    # 2. Max objects cap check: max_objects=1 and max_objects=20
    for k_cap in (1, 20):
        ds_cap = VOSTrainClipDataset(
            manifest_path=manifest,
            data_root=tmp_path,
            clip_len=8,
            crop_hw=(128, 192),
            max_objects=k_cap,
            copy_paste_prob=1.0,
            copy_paste_distractor_prob=0.0,
            copy_paste_max_pastes=3,
            dataset_weights={"mose": 1, "davis17": 1, "ytvos19": 1, "autolabel_v2": 1, "autolabel_4k": 1},
        )
        random.seed(500 + k_cap)
        it = ds_cap[0]
        assert it["valid_objects"].shape == (k_cap,)
        assert int(it["valid_objects"].sum().item()) <= k_cap
        if k_cap == 1:
            assert int(it["valid_objects"].sum().item()) == 1

    # 3. Peer-scale matching & dynamic crossing trajectory check
    ds_peer = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=tmp_path,
        clip_len=8,
        crop_hw=(128, 192),
        max_objects=3,
        copy_paste_prob=1.0,
        copy_paste_distractor_prob=0.0,
        copy_paste_occlude_prob=1.0,
        copy_paste_max_pastes=1,
        copy_paste_peer_scale_prob=1.0,
        dataset_weights={"mose": 1, "davis17": 1, "ytvos19": 1, "autolabel_v2": 1, "autolabel_4k": 1},
    )
    h, w = 128, 192
    host_rgbs = [np.full((h, w, 3), 90, dtype=np.uint8) for _ in range(8)]
    host_masks = np.zeros((8, h, w), dtype=np.uint8)
    host_masks[:, 46:82, 78:114] = 1  # 36x36 = 1296 px centered at (64, 96)
    host_masks[:, 0:4, :] = 255

    area_ratios: List[float] = []
    approached_or_crossed = 0
    for s in range(20):
        rng = random.Random(700 + s)
        out_rgbs, out_masks, _ = ds_peer._apply_cross_video_copy_paste(
            cropped_rgbs_np=[r.copy() for r in host_rgbs],
            raw_masks=host_masks.copy(),
            priority_oid=1,
            vid_idx=0,
            rng=rng,
        )
        # Void-255 preserved strictly
        assert np.all(out_masks[:, 0:4, :] == 255)
        new_oids = [int(x) for x in np.unique(out_masks[0]) if x not in (0, 1, 255)]
        assert len(new_oids) == 1
        d_oid = new_oids[0]
        d_area0 = int(np.count_nonzero(out_masks[0] == d_oid))
        ratio = float(d_area0) / float(36 * 36)
        area_ratios.append(ratio)

        # Measure distance from donor centroid to host center (64, 96) at t=0 vs minimum over t=1..7
        ys0, xs0 = np.nonzero(out_masks[0] == d_oid)
        dist0 = math.hypot(float(ys0.mean()) - 64.0, float(xs0.mean()) - 96.0)
        min_mid_dist = dist0
        for t in range(1, 8):
            yst, xst = np.nonzero(out_masks[t] == d_oid)
            if yst.size > 0:
                dt = math.hypot(float(yst.mean()) - 64.0, float(xst.mean()) - 96.0)
                min_mid_dist = min(min_mid_dist, dt)
        if min_mid_dist < dist0 * 0.65 or min_mid_dist < 22.0:
            approached_or_crossed += 1

    med_ratio = float(np.median(area_ratios))
    assert 0.65 <= med_ratio <= 1.40, f"Peer-scale median area ratio out of range: {med_ratio:.3f}"
    assert approached_or_crossed >= 16, f"Expected dynamic crossing toward peer host, got {approached_or_crossed}/20"


def test_candidate3a_adaptive_source_aug_scaling_and_zero_preservation(tmp_path: Path) -> None:
    """Candidate 3a: Exact per-source multipliers, strict 0.0->0.0 preservation, custom override precedence."""
    manifest = _make_synthetic_vos_manifest(tmp_path, num_videos=3, num_frames=10, hw=(80, 128))
    ds = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=tmp_path,
        clip_len=8,
        crop_hw=(80, 128),
        adaptive_source_aug=True,
        dataset_weights={"mose": 1, "davis17": 1, "ytvos19": 1},
    )

    # Strict 0.0 -> 0.0 preservation across all sources
    for src in ("davis17", "mose", "ytvos19", "autolabel_v2", "autolabel_4k"):
        for knob in ("camera_affine_prob", "copy_paste_prob", "occluder_sweep_prob", "video_degrade_prob"):
            assert ds._eff_aug_prob(knob, 0.0, src) == 0.0

    # Exact default multipliers + clamping at 1.0
    assert math.isclose(ds._eff_aug_prob("camera_affine_prob", 0.40, "davis17"), 0.50, rel_tol=1e-6)
    assert math.isclose(ds._eff_aug_prob("camera_affine_prob", 0.90, "davis17"), 1.00, rel_tol=1e-6)
    assert math.isclose(ds._eff_aug_prob("copy_paste_prob", 0.30, "mose"), 0.375, rel_tol=1e-6)
    assert math.isclose(ds._eff_aug_prob("occluder_sweep_prob", 0.20, "mose"), 0.25, rel_tol=1e-6)
    assert math.isclose(ds._eff_aug_prob("video_degrade_prob", 0.40, "autolabel_v2"), 0.26, rel_tol=1e-6)
    assert math.isclose(ds._eff_aug_prob("prompt_mask_jitter_prob", 0.40, "autolabel_4k"), 0.26, rel_tol=1e-6)
    assert math.isclose(ds._eff_aug_prob("var_stride_prob", 0.30, "autolabel_video"), 0.375, rel_tol=1e-6)
    assert math.isclose(ds._eff_aug_prob("temporal_boomerang_prob", 0.20, "autolabel_v2"), 0.25, rel_tol=1e-6)
    assert math.isclose(ds._eff_aug_prob("copy_paste_prob", 0.30, "unknown_ds"), 0.30, rel_tol=1e-6)

    # Disabled adaptive_source_aug returns base_prob verbatim
    ds_off = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=tmp_path,
        clip_len=8,
        crop_hw=(80, 128),
        adaptive_source_aug=False,
        dataset_weights={"mose": 1, "davis17": 1, "ytvos19": 1},
    )
    assert ds_off._eff_aug_prob("video_degrade_prob", 0.40, "autolabel_v2") == 0.40
    assert ds_off._eff_aug_prob("camera_affine_prob", 0.40, "davis17") == 0.40

    # Custom exact-over-prefix override precedence (`autolabel_4k` overrides `autolabel`)
    ds_custom = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=tmp_path,
        clip_len=8,
        crop_hw=(80, 128),
        adaptive_source_aug=True,
        adaptive_source_aug_scales={"autolabel_4k": {"video_degrade_prob": 0.90}},
        dataset_weights={"mose": 1, "davis17": 1, "ytvos19": 1},
    )
    assert math.isclose(ds_custom._eff_aug_prob("video_degrade_prob", 0.40, "autolabel_4k"), 0.36, rel_tol=1e-6)
    assert math.isclose(ds_custom._eff_aug_prob("video_degrade_prob", 0.40, "autolabel_v2"), 0.26, rel_tol=1e-6)
    assert set(DEFAULT_ADAPTIVE_SOURCE_AUG_SCALES.keys()) == {"davis", "mose", "ytvos", "autolabel"}


@pytest.mark.parametrize("t_len", [2, 4, 8, 16])
def test_candidate3b_temporal_boomerang_sampling_t8_and_t16(tmp_path: Path, t_len: int) -> None:
    """Candidate 3b: Boomerang sampling guarantees non-empty start, zero consecutive duplicates, smooth reversal."""
    manifest = _make_synthetic_vos_manifest(tmp_path, num_videos=2, num_frames=10, hw=(80, 128))
    ds = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=tmp_path,
        clip_len=t_len,
        crop_hw=(80, 128),
        temporal_boomerang_prob=1.0,
        dataset_weights={"mose": 1, "davis17": 1},
    )

    # Edge case n=1
    vid1 = {"_num_frames": 1, "_non_empty_indices": [0], "dataset": "autolabel_v2"}
    assert ds._sample_frame_indices(vid1, random.Random(1)) == [0] * t_len

    for n in (2, 3, 5, 10, 15, 19, 45):
        non_empty = list(range(1, n)) if n >= 4 else list(range(n))
        vid = {"_num_frames": n, "_non_empty_indices": non_empty, "dataset": "autolabel_v2"}
        reversals = 0
        for s in range(30):
            idxs = ds._sample_frame_indices(vid, random.Random(1000 + n * 50 + s))
            assert len(idxs) == t_len
            assert idxs[0] in non_empty
            assert all(0 <= x < n for x in idxs)
            # Strictly ZERO consecutive duplicate frames whenever n >= 2!
            deltas = [idxs[k] - idxs[k - 1] for k in range(1, t_len)]
            assert all(d != 0 for d in deltas), f"Consecutive duplicate in boomerang n={n}, T={t_len}: {idxs}"
            assert all(abs(d) <= 3 for d in deltas), f"Oversized step in boomerang n={n}, T={t_len}: {idxs}"
            if t_len >= 4 and n >= 3 and (min(deltas) < 0 < max(deltas)):
                reversals += 1
        if t_len >= 4 and n >= 3:
            assert reversals == 30, f"Expected turnaround on every boomerang clip (n={n}, T={t_len}), got {reversals}/30"

    # Specifically verify T=16 on short 14-frame autolabel clip avoids frozen tail-clamping
    if t_len == 16:
        vid_short = {"_num_frames": 14, "_non_empty_indices": list(range(14)), "dataset": "autolabel_v2"}
        uniq_counts = [len(set(ds._sample_frame_indices(vid_short, random.Random(s)))) for s in range(30)]
        assert float(np.mean(uniq_counts)) >= 8.0


@pytest.mark.parametrize("t_len", [8, 16])
def test_wave23_combined_stress_nondivisible_t8_t16_and_dataloader_determinism(tmp_path: Path, t_len: int) -> None:
    """Combined Wave-22 + Wave-23 stress on prime/odd shape (137, 223) at T=8 & T=16 + multi-worker determinism."""
    manifest = _make_synthetic_vos_manifest(
        tmp_path, num_videos=5, num_frames=18, hw=(137, 223), objs_per_video=2, include_void=True
    )
    ds = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=tmp_path,
        clip_len=t_len,
        crop_hw=(137, 223),
        max_objects=3,
        temporal_stride_mix=True,
        tiny_zoom_prob=0.25,
        scale_jitter_prob=0.25,
        prompt_part_drop_prob=0.20,
        camera_affine_prob=0.50,
        copy_paste_prob=0.60,
        copy_paste_max_pastes=2,
        copy_paste_peer_scale_prob=0.60,
        video_photo_aug_prob=0.60,
        var_stride_prob=0.30,
        prompt_mask_jitter_prob=0.50,
        occluder_sweep_prob=0.60,
        adaptive_source_aug=True,
        temporal_boomerang_prob=0.35,
        dataset_weights={"mose": 1, "davis17": 1, "ytvos19": 1, "autolabel_v2": 1, "autolabel_4k": 1},
    )

    for i in range(10):
        random.seed(2026 + t_len * 100 + i)
        item = ds[i]
        assert item["frames"].shape == (t_len, 3, 137, 223)
        assert item["masks"].shape == (t_len, 137, 223)
        assert item["prompt_masks"].shape == (t_len, 3, 137, 223)
        assert item["has_prompt"].shape == (t_len, 3)
        assert item["valid_objects"].shape == (3,)
        assert torch.isfinite(item["frames"]).all()
        assert torch.isfinite(item["prompt_masks"]).all()
        assert bool(item["valid_objects"].any().item())
        # Valid labels strictly in {0..K} U {255}
        k_valid = int(item["valid_objects"].sum().item())
        uniq_m = set(int(x) for x in torch.unique(item["masks"]).tolist())
        assert uniq_m.issubset(set(range(0, k_valid + 1)) | {255})
        # CARBON-5 disjoint prompts & zero void bleed
        pm_sum = item["prompt_masks"].sum(dim=1)
        assert float(pm_sum.max().item()) <= 1.0 + 1e-6
        void_m = item["masks"] == 255
        if void_m.any():
            assert float(pm_sum[void_m].max().item()) == 0.0

    # Deterministic multi-worker DataLoader check (T=8 only to keep test fast)
    if t_len == 8:
        def _collect_two_batches() -> List[Dict[str, Any]]:
            g = torch.Generator()
            g.manual_seed(12345)
            dl = DataLoader(
                ds,
                batch_size=2,
                shuffle=True,
                num_workers=2,
                worker_init_fn=vos_worker_init_fn,
                generator=g,
            )
            out = []
            for bi, b in enumerate(dl):
                out.append(b)
                if bi >= 1:
                    break
            return out

        run_a = _collect_two_batches()
        run_b = _collect_two_batches()
        for ba, bb in zip(run_a, run_b):
            assert torch.equal(ba["frames"], bb["frames"])
            assert torch.equal(ba["masks"], bb["masks"])
            assert torch.equal(ba["prompt_masks"], bb["prompt_masks"])


def test_wave23_parameter_validation(tmp_path: Path) -> None:
    """Every Wave-23 parameter validates finiteness and bounds cleanly."""
    manifest = _make_synthetic_vos_manifest(tmp_path, num_videos=2, num_frames=8, hw=(64, 96))
    base = dict(manifest_path=manifest, data_root=tmp_path, clip_len=4, crop_hw=(64, 96))

    bad_cases = [
        {"occluder_sweep_prob": -0.1},
        {"occluder_sweep_prob": 1.2},
        {"occluder_sweep_prob": float("nan")},
        {"occluder_sweep_width_range": (0.05, 1.0)},
        {"occluder_sweep_width_range": (1.2, 0.8)},
        {"occluder_sweep_width_range": (0.5, float("inf"))},
        {"occluder_sweep_max_tilt_deg": -1.0},
        {"occluder_sweep_max_tilt_deg": 60.0},
        {"occluder_sweep_feather_px": -1},
        {"occluder_sweep_feather_px": 4},
        {"copy_paste_max_pastes": 0},
        {"copy_paste_max_pastes": 5},
        {"copy_paste_peer_scale_prob": -0.05},
        {"copy_paste_peer_scale_prob": 1.05},
        {"temporal_boomerang_prob": -0.2},
        {"temporal_boomerang_prob": float("inf")},
        {"adaptive_source_aug_scales": {"": {"copy_paste_prob": 1.0}}},
        {"adaptive_source_aug_scales": {"mose": {"copy_paste_prob": -0.5}}},
        {"adaptive_source_aug_scales": {"mose": {"copy_paste_prob": float("nan")}}},
    ]
    for bad_kw in bad_cases:
        with pytest.raises(ValueError):
            VOSTrainClipDataset(**base, **bad_kw)


@pytest.mark.skipif(not REAL_TRAIN_V3_MANIFEST.is_file(), reason="Real v3 clean manifest unavailable")
@pytest.mark.parametrize("t_len", [8, 16])
def test_wave23_real_v3_clean_manifest_smoke_t8_and_t16(t_len: int) -> None:
    """Fast real-data smoke test on 0-leak `train_distill_v3_clean_clips.json` across file & TAR entries."""
    ds = VOSTrainClipDataset(
        manifest_path=REAL_TRAIN_V3_MANIFEST,
        clip_len=t_len,
        crop_hw=(384, 640),
        max_objects=3,
        temporal_stride_mix=True,
        camera_affine_prob=0.35,
        copy_paste_prob=0.35,
        copy_paste_max_pastes=2,
        copy_paste_peer_scale_prob=0.50,
        video_photo_aug_prob=0.50,
        var_stride_prob=0.30,
        prompt_mask_jitter_prob=0.25,
        occluder_sweep_prob=0.35,
        adaptive_source_aug=True,
        temporal_boomerang_prob=0.25,
        verify_roots=True,
    )
    # Sample 4 diverse indices spanning DAVIS/MOSE/YTVOS file entries and autolabel_v2 TAR entries
    seen_ds = set()
    pick_indices: List[int] = []
    for pool_i, v_idx in enumerate(ds.index_pool):
        dname = str(ds.videos[v_idx].get("dataset", ""))
        if dname not in seen_ds:
            seen_ds.add(dname)
            pick_indices.append(pool_i)
            if len(pick_indices) >= 4:
                break

    random.seed(2300 + t_len)
    for pi in pick_indices:
        item = ds[pi]
        assert item["frames"].shape == (t_len, 3, 384, 640)
        assert item["masks"].shape == (t_len, 384, 640)
        assert torch.isfinite(item["frames"]).all()
        assert bool(item["valid_objects"].any().item())
        pm_sum = item["prompt_masks"].sum(dim=1)
        assert float(pm_sum.max().item()) <= 1.0 + 1e-6
        void_m = item["masks"] == 255
        if void_m.any():
            assert float(pm_sum[void_m].max().item()) == 0.0
