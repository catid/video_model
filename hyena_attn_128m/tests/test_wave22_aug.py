"""Adversarial, invariant, and legacy-parity CPU tests for Wave-22 4-Pillar VOS Augmentations.

Covers `src/data/vos_dataset.py` Wave-22 additions:
  1. Strict legacy bit-exact parity & ZERO extra RNG draws when all Wave-22 probs == 0.0
     (both against default kwargs and against live `/home/catid/distill_vos/src/data/vos_dataset.py`).
  2. Pillar 1 (`camera_affine_prob`): single-pass smooth temporal camera-trajectory affine
     (clip rot/shear/aspect + smooth pan/zoom/roll drift), exact identity alignment,
     void-255 border fill, ImageNet-mean RGB fill, strict frame-0 target & ROI survival.
  3. Pillar 2 (`copy_paste_prob`): temporally-coherent cross-video multi-object Copy-Paste,
     Behind vs Occluding Z-order invariants, void-255 preservation, tracked new-ID crowd boost
     vs distractor mode, max_objects cap (`K=1` and `K=20`), 1px soft RGB feather vs exact mask.
  4. Pillar 3 (`video_photo_aug_prob` + `grayscale_prob`, `temporal_color_drift_prob`,
     `video_degrade_prob`): clip grayscale, smooth temporal lighting/AWB/gamma drift,
     `t>=1`-only directional motion blur / defocus / JPEG+noise (`t=0` untouched, masks untouched).
  5. Pillar 4 (`var_stride_prob`, `prompt_mask_jitter_prob`): non-uniform variable jumps
     (incl. 19-frame `autolabel_v2`-length clips), monotonic & `t=0` non-empty invariants,
     1-3px prompt-mask boundary jitter strictly on `prompt_masks` (`t>=0` GT `masks` untouched!),
     tiny-object survival guards, and zero global Torch/NumPy RNG side effects.
  6. Combined all-4-pillars stress on non-divisible shapes, multi-worker DataLoader determinism,
     parameter validation, and real-clip smoke check on `train_distill_v2_clips.json`.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.vos_dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    VOSTrainClipDataset,
    vos_worker_init_fn,
)

REAL_TRAIN_MANIFEST = Path("/home/catid/distill_vos_env/data/manifests/train_distill_v2_clips.json")
LIVE_VOS_DATASET_PATH = Path("/home/catid/distill_vos/src/data/vos_dataset.py")


def _make_synthetic_vos_manifest(
    root: Path,
    *,
    num_videos: int = 4,
    num_frames: int = 12,
    hw: Tuple[int, int] = (96, 160),
    objs_per_video: int = 1,
    include_void: bool = True,
    tiny_obj: bool = False,
) -> Path:
    """Create a rich synthetic multi-video `edge_vos_v1` dataset with moving objects and void borders."""
    h, w = hw
    videos: List[Dict[str, Any]] = []
    palette = [
        (225, 45, 45),
        (40, 215, 65),
        (45, 95, 230),
        (230, 195, 35),
        (210, 55, 215),
    ]
    for vi in range(num_videos):
        uid = f"w22_vid_{vi:02d}"
        img_dir = root / "images" / uid
        msk_dir = root / "masks" / uid
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)

        frames_meta: List[Dict[str, Any]] = []
        obj_ids = list(range(1, objs_per_video + 1))
        first_map = {str(oid): 0 for oid in obj_ids}
        bg_val = 75 + 25 * (vi % 4)
        for fi in range(num_frames):
            # Textured gradient background so motion blur / affine / lighting shifts are measurable
            yy = np.linspace(0, 40, h, dtype=np.uint8)[:, None]
            xx = np.linspace(0, 40, w, dtype=np.uint8)[None, :]
            rgb = np.empty((h, w, 3), dtype=np.uint8)
            rgb[:, :, 0] = np.clip(bg_val + xx, 0, 255)
            rgb[:, :, 1] = np.clip(bg_val + yy, 0, 255)
            rgb[:, :, 2] = np.clip(bg_val + ((xx.astype(np.int32) + yy.astype(np.int32)) // 2), 0, 255)
            msk = np.zeros((h, w), dtype=np.uint8)
            present: List[int] = []

            for k_i, oid in enumerate(obj_ids):
                # Optional mid-clip absence on donor video 3 frame 4 to test partial visibility
                if vi == 3 and k_i == 0 and fi == 4:
                    continue
                if tiny_obj and k_i == 0:
                    bh, bw = 6, 6
                else:
                    bh, bw = max(14, h // 4), max(18, w // 6)
                cy = int(round((0.25 + 0.50 * ((k_i + (vi % 2) * 0.35) % 1.0)) * (h - bh - 12))) + 6
                cx = int(round((0.15 + 0.45 * ((k_i * 0.37 + vi * 0.19) % 1.0)) * (w - bw - 20))) + 8 + fi * 2
                cx = min(max(cx, 6), max(6, w - bw - 6))
                cy = min(max(cy, 6), max(6, h - bh - 6))
                msk[cy : cy + bh, cx : cx + bw] = oid
                col = palette[(vi + k_i) % len(palette)]
                rgb[cy : cy + bh, cx : cx + bw] = col
                # Split half of box to a brighter stripe for directional/flip asymmetry
                if bw >= 4:
                    rgb[cy : cy + bh, cx : cx + bw // 2] = (
                        min(255, col[0] + 20),
                        min(255, col[1] + 20),
                        max(0, col[2] - 20),
                    )
                present.append(oid)

            if include_void:
                msk[0:4, :] = 255
                msk[h - 4 : h, :] = 255
                rgb[0:4, :] = (20, 25, 210)
                rgb[h - 4 : h, :] = (20, 25, 210)

            img_rel = f"images/{uid}/{fi:04d}.png"
            msk_rel = f"masks/{uid}/{fi:04d}.png"
            Image.fromarray(rgb, mode="RGB").save(root / img_rel)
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
                "dataset": "mose" if vi % 2 == 0 else "davis17",
                "height": h,
                "width": w,
                "num_frames": num_frames,
                "object_ids": obj_ids,
                "object_first_frame_idx": first_map,
                "frames": frames_meta,
            }
        )
    manifest = {
        "schema_version": "edge_vos_v1",
        "split": "train",
        "data_root": str(root),
        "recommended_dataset_weights": {"mose": 1, "davis17": 1},
        "videos": videos,
    }
    mp = root / "w22_manifest.json"
    mp.write_text(json.dumps(manifest), encoding="utf-8")
    return mp


def _unnorm_01(frames: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=frames.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=frames.dtype).view(1, 3, 1, 1)
    return frames * std + mean


# ---------------------------------------------------------------------------
# 1. Strict Legacy Bit-Exactness & Zero Extra RNG Draws
# ---------------------------------------------------------------------------


def test_legacy_zero_prob_bit_exact_parity_and_zero_extra_rng(tmp_path: Path) -> None:
    """When all Wave-22 probs == 0.0, outputs & post-call RNG state MUST match live vos_dataset.py bit-for-bit."""
    data_root = tmp_path / "data"
    manifest = _make_synthetic_vos_manifest(data_root, num_videos=3, num_frames=10, hw=(80, 128), objs_per_video=2)

    common_kwargs: Dict[str, Any] = dict(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=6,
        crop_hw=(64, 96),
        max_objects=3,
        temporal_stride_mix=True,
        tiny_zoom_prob=0.2,
        scale_jitter_prob=0.25,
        prompt_part_drop_prob=0.1,
        synth_occlusion_prob=0.2,
        lookalike_paste_prob=0.25,
        seed=101,
        verify_roots=False,
    )
    ds_default = VOSTrainClipDataset(**common_kwargs)
    ds_explicit_zero = VOSTrainClipDataset(
        **common_kwargs,
        camera_affine_prob=0.0,
        copy_paste_prob=0.0,
        video_photo_aug_prob=0.0,
        grayscale_prob=0.0,
        temporal_color_drift_prob=0.0,
        video_degrade_prob=0.0,
        var_stride_prob=0.0,
        prompt_mask_jitter_prob=0.0,
    )

    live_cls = None
    if LIVE_VOS_DATASET_PATH.is_file():
        spec = importlib.util.spec_from_file_location("_live_vos_dataset_ref", str(LIVE_VOS_DATASET_PATH))
        assert spec is not None and spec.loader is not None
        live_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(live_mod)
        live_cls = live_mod.VOSTrainClipDataset
    ds_live = live_cls(**common_kwargs) if live_cls is not None else None

    for idx in range(6):
        seed_i = 2026 + idx * 17
        random.seed(seed_i)
        s_def = ds_default[idx]
        rng_state_def = random.getstate()

        random.seed(seed_i)
        s_zero = ds_explicit_zero[idx]
        rng_state_zero = random.getstate()

        assert rng_state_def == rng_state_zero
        for k in ("frames", "masks", "prompt_masks", "has_prompt", "valid_objects"):
            assert torch.equal(s_def[k], s_zero[k]), f"Mismatch on {k} between default and explicit-zero"

        if ds_live is not None:
            random.seed(seed_i)
            s_live = ds_live[idx]
            rng_state_live = random.getstate()
            assert rng_state_def == rng_state_live, "Wave-22 OFF consumed extra RNG calls vs live vos_dataset.py!"
            for k in ("frames", "masks", "prompt_masks", "has_prompt", "valid_objects"):
                assert torch.equal(s_def[k], s_live[k]), f"Mismatch on {k} vs live vos_dataset.py!"


# ---------------------------------------------------------------------------
# 2. Pillar 1: Smooth Temporal Camera-Trajectory Affine
# ---------------------------------------------------------------------------


def test_pillar1_camera_affine_identity_and_smooth_trajectory(tmp_path: Path) -> None:
    """Verify exact identity alignment, smooth temporal trajectory drift, void-255 border, & f0 survival."""
    data_root = tmp_path / "data"
    manifest = _make_synthetic_vos_manifest(data_root, num_videos=2, num_frames=8, hw=(96, 160), objs_per_video=2)

    # 1. Exact zero-amplitude identity check (zero half-pixel shift!)
    ds_id = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=4,
        crop_hw=(96, 160),
        camera_affine_prob=1.0,
        camera_affine_max_deg=0.0,
        camera_affine_max_shear=0.0,
        camera_affine_aspect_range=(1.0, 1.0),
        camera_affine_pan_frac=0.0,
        camera_affine_zoom_drift=0.0,
        camera_affine_roll_drift_deg=0.0,
        verify_roots=False,
    )
    h, w = 96, 160
    rgb_arr = np.zeros((h, w, 3), dtype=np.uint8)
    rgb_arr[20:60, 40:100] = (200, 120, 60)
    msk_arr = np.zeros((h, w), dtype=np.uint8)
    msk_arr[20:60, 40:100] = 1
    rgb_list = [Image.fromarray(rgb_arr, mode="RGB") for _ in range(4)]
    msk_list = [msk_arr.copy() for _ in range(4)]
    aff_id = ds_id._apply_camera_trajectory_affine(
        rgb_list=rgb_list,
        mask_list=msk_list,
        base_scale=1.0,
        min_scale=1.0,
        do_hflip=False,
        do_zoom_out=False,
        roi_oid=1,
        tiny_oid=None,
        rng=random.Random(42),
    )
    assert aff_id is not None
    w_rgbs, w_msks, placed_roi, pan_ang = aff_id
    assert placed_roi is True and pan_ang is None
    for ti in range(4):
        assert np.array_equal(w_msks[ti], msk_arr), f"Identity affine shifted mask on frame {ti}"
        assert np.array_equal(np.asarray(w_rgbs[ti]), rgb_arr), f"Identity affine shifted RGB on frame {ti}"

    # 2. Active temporal pan/zoom/roll on static object -> smooth centroid displacement across t=0..T-1!
    ds_pan = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=8,
        crop_hw=(96, 160),
        camera_affine_prob=1.0,
        camera_affine_max_deg=15.0,
        camera_affine_max_shear=6.0,
        camera_affine_aspect_range=(0.90, 1.11),
        camera_affine_pan_frac=0.14,
        camera_affine_zoom_drift=0.15,
        camera_affine_roll_drift_deg=8.0,
        verify_roots=False,
    )
    static_rgbs = [Image.fromarray(rgb_arr, mode="RGB") for _ in range(8)]
    static_msks = [msk_arr.copy() for _ in range(8)]
    moved_trials = 0
    for s in range(10):
        res = ds_pan._apply_camera_trajectory_affine(
            rgb_list=static_rgbs,
            mask_list=static_msks,
            base_scale=1.05,
            min_scale=1.0,
            do_hflip=False,
            do_zoom_out=False,
            roi_oid=1,
            tiny_oid=None,
            rng=random.Random(100 + s),
        )
        assert res is not None
        out_rgbs, out_msks, _, _ = res
        assert int(np.count_nonzero(out_msks[0] == 1)) >= 16, "Frame-0 ROI target dropped!"
        # Check centroid moves smoothly from t=0 to t=7
        cents = []
        for ti in range(8):
            ys, xs = np.nonzero(out_msks[ti] == 1)
            if ys.size > 0:
                cents.append((float(ys.mean()), float(xs.mean())))
        assert len(cents) >= 6
        total_disp = math.hypot(cents[-1][0] - cents[0][0], cents[-1][1] - cents[0][1])
        step_disps = [math.hypot(cents[i + 1][0] - cents[i][0], cents[i + 1][1] - cents[i][1]) for i in range(len(cents) - 1)]
        if total_disp >= 3.0:
            moved_trials += 1
            # Smoothness: no single step should wildly exceed total trajectory
            assert max(step_disps) <= total_disp + 4.0
    assert moved_trials >= 7, f"Expected smooth camera drift across trials, got {moved_trials}/10"

    # 3. Zoom-out border fill check: out-of-bounds pixels MUST be void-255 in mask & ImageNet-mean in RGB!
    res_zo = ds_pan._apply_camera_trajectory_affine(
        rgb_list=static_rgbs,
        mask_list=static_msks,
        base_scale=0.65,
        min_scale=1.0,
        do_hflip=False,
        do_zoom_out=True,
        roi_oid=1,
        tiny_oid=None,
        rng=random.Random(555),
    )
    assert res_zo is not None
    zo_rgbs, zo_msks, _, _ = res_zo
    oob0 = zo_msks[0] == 255
    assert oob0.any(), "Zoom-out affine should expose void-255 border pixels"
    zo_rgb0 = np.asarray(zo_rgbs[0], dtype=np.uint8)
    # Corner pixels strictly outside original frame should be ImageNet mean (124, 116, 104), NOT black (0,0,0)!
    mean_oob = zo_rgb0[oob0].mean(axis=0)
    assert np.allclose(mean_oob, np.array([124.0, 116.0, 104.0]), atol=15.0), f"Unexpected OOB RGB mean {mean_oob}"

    # 4. End-to-end __getitem__ with tiny target & odd non-divisible crop_hw
    manifest_tiny = _make_synthetic_vos_manifest(
        tmp_path / "tiny", num_videos=2, num_frames=8, hw=(96, 160), objs_per_video=1, tiny_obj=True
    )
    ds_tiny = VOSTrainClipDataset(
        manifest_path=manifest_tiny,
        data_root=tmp_path / "tiny",
        clip_len=4,
        crop_hw=(67, 113),
        tiny_zoom_prob=0.5,
        scale_jitter_prob=0.5,
        camera_affine_prob=1.0,
        verify_roots=False,
    )
    for idx in range(8):
        random.seed(300 + idx)
        item = ds_tiny[idx]
        assert item["frames"].shape == (4, 3, 67, 113)
        assert torch.isfinite(item["frames"]).all()
        assert item["valid_objects"].any()
        assert item["prompt_masks"][0].sum().item() > 0, "Tiny target lost on frame 0 under camera_affine!"


def test_pillar1_camera_affine_antialiased_downscale_and_alignment(tmp_path: Path) -> None:
    """W22-AUG-1 regression test: >1.15x RGB downscale must be antialiased (no Moire HF spike) & mask-aligned."""
    data_root = tmp_path / "data"
    manifest = _make_synthetic_vos_manifest(data_root, num_videos=2, num_frames=4, hw=(64, 96))

    def _hf_energy(a: np.ndarray) -> float:
        g = a.astype(np.float32).mean(-1)
        lap = 4.0 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
        return float(np.abs(lap).mean())

    # 1. Synthetic 1080p high-frequency texture + crisp box target downscaled ~2.8x to 384x640
    h_hi, w_hi = 1080, 1920
    yy, xx = np.mgrid[0:h_hi, 0:w_hi]
    # Fine 2-px checkerboard texture that severely aliases without pre-filtering
    bg_tex = (((yy // 2) + (xx // 2)) % 2).astype(np.uint8) * 180 + 35
    rgb_hi = np.stack([bg_tex, bg_tex, bg_tex], axis=-1)
    msk_hi = np.zeros((h_hi, w_hi), dtype=np.uint8)
    msk_hi[260:820, 560:1360] = 1
    rgb_hi[260:820, 560:1360] = (230, 30, 30)  # solid red target for exact RGB-vs-mask alignment check

    ds_aa = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=4,
        crop_hw=(384, 640),
        camera_affine_prob=1.0,
        camera_affine_max_deg=0.0,
        camera_affine_max_shear=0.0,
        camera_affine_aspect_range=(1.0, 1.0),
        camera_affine_pan_frac=0.0,
        camera_affine_zoom_drift=0.0,
        camera_affine_roll_drift_deg=0.0,
        verify_roots=False,
    )
    s_min = max(384.0 / h_hi, 640.0 / w_hi)
    pil_hi = Image.fromarray(rgb_hi, mode="RGB")
    ref_nw, ref_nh = int(round(w_hi * s_min)), int(round(h_hi * s_min))
    ref_crop = np.asarray(
        pil_hi.resize((ref_nw, ref_nh), Image.BILINEAR).crop(
            ((ref_nw - 640) // 2, (ref_nh - 384) // 2, (ref_nw - 640) // 2 + 640, (ref_nh - 384) // 2 + 384)
        )
    )
    res_aa = ds_aa._apply_camera_trajectory_affine(
        rgb_list=[pil_hi] * 4,
        mask_list=[msk_hi] * 4,
        base_scale=s_min,
        min_scale=s_min,
        do_hflip=False,
        do_zoom_out=False,
        roi_oid=1,
        tiny_oid=None,
        rng=random.Random(123),
    )
    assert res_aa is not None
    aa_rgbs, aa_msks, _, _ = res_aa
    aa_np = np.asarray(aa_rgbs[0], dtype=np.uint8)
    # Without antialiasing, 2px checkerboard downscaled 2.8x explodes HF energy (>5x legacy); antialiased stays close!
    hf_ref = max(_hf_energy(ref_crop), 1e-4)
    hf_aa = _hf_energy(aa_np)
    assert hf_aa <= 1.25 * hf_ref, f"Checkerboard downscale aliased: hf_aa={hf_aa:.2f} vs hf_ref={hf_ref:.2f}"

    # 2. Exact RGB-vs-mask edge alignment under full rotation + shear + aspect + pan + zoom + hflip @ 1080p -> 384x640
    ds_rot = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=4,
        crop_hw=(384, 640),
        camera_affine_prob=1.0,
        camera_affine_max_deg=15.0,
        camera_affine_max_shear=6.0,
        camera_affine_aspect_range=(0.90, 1.11),
        camera_affine_pan_frac=0.10,
        camera_affine_zoom_drift=0.14,
        camera_affine_roll_drift_deg=6.0,
        verify_roots=False,
    )
    res_rot = ds_rot._apply_camera_trajectory_affine(
        rgb_list=[pil_hi] * 4,
        mask_list=[msk_hi] * 4,
        base_scale=s_min,
        min_scale=s_min,
        do_hflip=True,
        do_zoom_out=False,
        roi_oid=1,
        tiny_oid=None,
        rng=random.Random(777),
    )
    assert res_rot is not None
    r_rgbs, r_msks, _, _ = res_rot
    for ti in range(4):
        arr = np.asarray(r_rgbs[ti], dtype=np.int16)
        red_region = (arr[:, :, 0] - arr[:, :, 1]) > 100
        msk_region = r_msks[ti] == 1
        inter = int(np.count_nonzero(red_region & msk_region))
        union = int(np.count_nonzero(red_region | msk_region))
        iou = inter / max(union, 1)
        assert iou >= 0.96, f"Frame {ti}: pre-resized RGB misaligned with NEAREST mask (IoU={iou:.4f})!"

    # 3. Real MOSE frames HF energy check (directly reproduces & verifies W22-AUG-1 fix!)
    mose_paths = sorted(Path("/home/catid/edge_video_env/data/mose/train/JPEGImages").glob("*/00000.jpg"))[:12]
    if mose_paths:
        ds_mose_id = VOSTrainClipDataset(
            manifest_path=manifest,
            data_root=data_root,
            clip_len=2,
            crop_hw=(448, 768),
            camera_affine_prob=1.0,
            camera_affine_max_deg=0.0,
            camera_affine_max_shear=0.0,
            camera_affine_aspect_range=(1.0, 1.0),
            camera_affine_pan_frac=0.0,
            camera_affine_zoom_drift=0.0,
            camera_affine_roll_drift_deg=0.0,
            verify_roots=False,
        )
        hf_refs, hf_affs = [], []
        for mp in mose_paths:
            im = Image.open(mp).convert("RGB")
            mw, mh = im.size
            ms = max(448.0 / mh, 768.0 / mw)
            rnw, rnh = int(round(mw * ms)), int(round(mh * ms))
            rc = np.asarray(
                im.resize((rnw, rnh), Image.BILINEAR).crop(
                    ((rnw - 768) // 2, (rnh - 448) // 2, (rnw - 768) // 2 + 768, (rnh - 448) // 2 + 448)
                )
            )
            dm = np.zeros((mh, mw), dtype=np.uint8)
            dm[mh // 4 : (3 * mh) // 4, mw // 4 : (3 * mw) // 4] = 1
            r_m = ds_mose_id._apply_camera_trajectory_affine(
                rgb_list=[im, im],
                mask_list=[dm, dm],
                base_scale=ms,
                min_scale=ms,
                do_hflip=False,
                do_zoom_out=False,
                roi_oid=1,
                tiny_oid=None,
                rng=random.Random(1),
            )
            assert r_m is not None
            hf_refs.append(_hf_energy(rc))
            hf_affs.append(_hf_energy(np.asarray(r_m[0][0], dtype=np.uint8)))
        ratio = float(np.mean(hf_affs) / max(float(np.mean(hf_refs)), 1e-6))
        assert 0.80 <= ratio <= 1.12, f"Real MOSE HF energy ratio out of antialiased band: {ratio:.3f}x"


# ---------------------------------------------------------------------------
# 3. Pillar 2: Temporally-Coherent Cross-Video Multi-Object Copy-Paste
# ---------------------------------------------------------------------------


def test_pillar2_copy_paste_z_order_tracked_crowd_boost_and_void_safety(tmp_path: Path) -> None:
    """Verify Behind vs Occlude Z-order invariants, K crowd boost, distractor mode, & void-255 preservation."""
    data_root = tmp_path / "data"
    manifest = _make_synthetic_vos_manifest(
        data_root, num_videos=4, num_frames=10, hw=(96, 160), objs_per_video=1, include_void=True
    )

    # A. Behind Z-order + Tracked mode (K=1 -> K=2 boost, ZERO host FG or void overwrites!)
    ds_behind = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=6,
        crop_hw=(96, 160),
        max_objects=3,
        copy_paste_prob=1.0,
        copy_paste_occlude_prob=0.0,
        copy_paste_distractor_prob=0.0,
        copy_paste_feather_px=1,
        verify_roots=False,
    )
    boosted_behind = 0
    for s in range(8):
        t_len, h, w = 6, 96, 160
        host_rgbs = [np.full((h, w, 3), 90, dtype=np.uint8) for _ in range(t_len)]
        host_masks = np.zeros((t_len, h, w), dtype=np.uint8)
        host_masks[:, 24:56, 20:52] = 1
        host_masks[:, 0:4, :] = 255
        for ti in range(t_len):
            host_rgbs[ti][24:56, 20:52] = (220, 30, 30)
            host_rgbs[ti][0:4, :] = (15, 25, 200)
        before_masks = host_masks.copy()
        out_rgbs, out_masks, prio = ds_behind._apply_cross_video_copy_paste(
            cropped_rgbs_np=host_rgbs,
            raw_masks=host_masks,
            priority_oid=1,
            vid_idx=0,
            rng=random.Random(700 + s),
        )
        # Void-255 pixels strictly preserved in BOTH mask and RGB!
        assert np.array_equal(out_masks == 255, before_masks == 255)
        for ti in range(t_len):
            assert np.array_equal(out_rgbs[ti][before_masks[ti] == 255], host_rgbs[ti][before_masks[ti] == 255])
            # Behind mode: NEVER touch host foreground object 1!
            fg_before = before_masks[ti] == 1
            assert np.all(out_masks[ti][fg_before] == 1), "Behind copy-paste overwrote host FG mask!"
            assert np.array_equal(out_rgbs[ti][fg_before], host_rgbs[ti][fg_before]), "Behind copy-paste overwrote host FG RGB!"
        f0_oids = [int(x) for x in np.unique(out_masks[0]) if 0 < int(x) < 255]
        if len(f0_oids) == 2:
            boosted_behind += 1
        assert prio == 1
    assert boosted_behind >= 6, f"Expected tracked Copy-Paste to boost K=1 -> K=2, got {boosted_behind}/8"

    # B. Occluding Z-order + Tracked mode (exact GT mask update, host f0 survival >= 32px, void preserved)
    ds_occ_tr = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=6,
        crop_hw=(96, 160),
        max_objects=3,
        copy_paste_prob=1.0,
        copy_paste_occlude_prob=1.0,
        copy_paste_distractor_prob=0.0,
        copy_paste_feather_px=0,
        verify_roots=False,
    )
    boosted_occ = 0
    for s in range(8):
        random.seed(800 + s)
        item = ds_occ_tr[0]
        k_val = int(item["valid_objects"].sum().item())
        if k_val >= 2:
            boosted_occ += 1
        # Valid IDs strictly in {0..K, 255}
        uniq = set(int(x) for x in torch.unique(item["masks"]).tolist())
        assert uniq.issubset(set(range(k_val + 1)) | {255})
        # Every valid frame-0 object survives cleanly
        for slot in range(k_val):
            if item["has_prompt"][0, slot]:
                assert item["prompt_masks"][0, slot].sum().item() >= 32
    assert boosted_occ >= 6, f"Expected occluding tracked Copy-Paste to boost K in __getitem__, got {boosted_occ}/8"

    # C. Distractor mode & max_objects=1 cap (never exceeds max_objects; zeroes occluded host pixels cleanly)
    ds_dist = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=6,
        crop_hw=(96, 160),
        max_objects=1,
        copy_paste_prob=1.0,
        copy_paste_occlude_prob=1.0,
        copy_paste_distractor_prob=0.0,  # Still forced to distractor since K_f0==1 == max_objects!
        verify_roots=False,
    )
    for s in range(6):
        random.seed(900 + s)
        item = ds_dist[0]
        assert int(item["valid_objects"].sum().item()) == 1
        assert item["prompt_masks"][0, 0].sum().item() >= 32
        uniq = set(int(x) for x in torch.unique(item["masks"]).tolist())
        assert uniq.issubset({0, 1, 255})

    # D. Single-video dataset safe no-op
    m1 = _make_synthetic_vos_manifest(tmp_path / "onevid", num_videos=1, num_frames=8, hw=(64, 96))
    ds_one = VOSTrainClipDataset(
        manifest_path=m1, data_root=tmp_path / "onevid", clip_len=4, crop_hw=(64, 96), copy_paste_prob=1.0, verify_roots=False
    )
    random.seed(11)
    item_one = ds_one[0]
    assert torch.isfinite(item_one["frames"]).all() and item_one["valid_objects"].any()


# ---------------------------------------------------------------------------
# 4. Pillar 3: Video Photometric Drift, Grayscale & t>=1 Degradation
# ---------------------------------------------------------------------------


def test_pillar3_grayscale_temporal_drift_and_t_ge_1_degradation(tmp_path: Path) -> None:
    """Verify clip grayscale, temporal lighting drift, and t>=1-only blur/JPEG (t=0 & masks untouched)."""
    data_root = tmp_path / "data"
    manifest = _make_synthetic_vos_manifest(data_root, num_videos=2, num_frames=8, hw=(64, 96), objs_per_video=2)

    def _same_mask_partition(m_a: torch.Tensor, m_b: torch.Tensor) -> bool:
        """Return True iff m_a and m_b have identical BG, void-255, and object mask sets (modulo slot shuffle)."""
        if not torch.equal(m_a == 0, m_b == 0):
            return False
        if not torch.equal(m_a == 255, m_b == 255):
            return False
        oids_a = [int(x) for x in torch.unique(m_a).tolist() if 0 < int(x) < 255]
        oids_b = [int(x) for x in torch.unique(m_b).tolist() if 0 < int(x) < 255]
        if len(oids_a) != len(oids_b):
            return False
        matched_b = set()
        for oa in oids_a:
            ma = m_a == oa
            found = False
            for ob in oids_b:
                if ob not in matched_b and torch.equal(ma, m_b == ob):
                    matched_b.add(ob)
                    found = True
                    break
            if not found:
                return False
        return True

    # A. Pure grayscale: R == G == B across all T frames, masks bit-exact identical to OFF!
    ds_off = VOSTrainClipDataset(
        manifest_path=manifest, data_root=data_root, clip_len=6, crop_hw=(64, 96), verify_roots=False
    )
    ds_gray = VOSTrainClipDataset(
        manifest_path=manifest, data_root=data_root, clip_len=6, crop_hw=(64, 96), grayscale_prob=1.0, verify_roots=False
    )
    random.seed(404)
    it_off = ds_off[0]
    random.seed(404)
    it_gray = ds_gray[0]
    assert _same_mask_partition(it_off["masks"], it_gray["masks"])
    u01 = _unnorm_01(it_gray["frames"])
    assert (u01[:, 0] - u01[:, 1]).abs().max().item() < 1e-5
    assert (u01[:, 1] - u01[:, 2]).abs().max().item() < 1e-5
    assert u01.min().item() >= -1e-5 and u01.max().item() <= 1.0 + 1e-5

    # B. Pure temporal color drift: frame means shift smoothly across time while masks stay untouched
    ds_drift = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=6,
        crop_hw=(64, 96),
        temporal_color_drift_prob=1.0,
        verify_roots=False,
    )
    drift_changed = 0
    for s in range(6):
        random.seed(500 + s)
        b0 = ds_off[0]
        random.seed(500 + s)
        b1 = ds_drift[0]
        assert _same_mask_partition(b0["masks"], b1["masks"])
        assert torch.isfinite(b1["frames"]).all()
        u_dr = _unnorm_01(b1["frames"])
        assert u_dr.min().item() >= -1e-5 and u_dr.max().item() <= 1.0 + 1e-5
        if (b0["frames"][1:] - b1["frames"][1:]).abs().max().item() > 1e-3:
            drift_changed += 1
    assert drift_changed >= 5

    # C. Pure t>=1 degradation: frame 0 MUST be 100% bit-exact unmodified; >=1 frame t>=1 modified;
    #    raw_masks 100% bit-exact unmodified; zero mutation of global NumPy/Torch RNG!
    ds_deg = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=6,
        crop_hw=(64, 96),
        video_degrade_prob=1.0,
        verify_roots=False,
    )
    torch_state_before = torch.get_rng_state()
    np_state_before = np.random.get_state()
    changed_t_ge_1 = 0
    # Also verify raw_masks exact equality directly via _apply_paired_augmentations
    v0 = ds_off.videos[0]
    raw_rgbs_pil = [Image.open(v0["_resolved_root"] / fm["image_rel"]).convert("RGB") for fm in v0["frames"][:6]]
    raw_msks_np = [np.asarray(Image.open(v0["_resolved_root"] / fm["mask_rel"]), dtype=np.uint8) for fm in v0["frames"][:6]]
    for s in range(15):
        fr_off, mk_off, _ = ds_off._apply_paired_augmentations(raw_rgbs_pil, raw_msks_np, random.Random(600 + s))
        fr_deg, mk_deg, _ = ds_deg._apply_paired_augmentations(raw_rgbs_pil, raw_msks_np, random.Random(600 + s))
        assert np.array_equal(mk_off, mk_deg), "video_degrade mutated raw_masks!"
        assert torch.equal(fr_off[0], fr_deg[0]), f"Seed {600+s}: video_degrade modified frame 0!"
        assert torch.isfinite(fr_deg).all()
        u_dg = _unnorm_01(fr_deg)
        assert u_dg.min().item() >= -1e-5 and u_dg.max().item() <= 1.0 + 1e-5
        if (fr_off[1:] - fr_deg[1:]).abs().max().item() > 1e-4:
            changed_t_ge_1 += 1
    assert changed_t_ge_1 == 15
    assert torch.equal(torch.get_rng_state(), torch_state_before), "Pillar 3 mutated global Torch RNG!"
    assert np.array_equal(np.random.get_state()[1], np_state_before[1]), "Pillar 3 mutated global NumPy RNG!"

    # D. Directional motion blur kernel normalization & master bundle toggle
    for k_len in (3, 5, 7):
        for deg in (0, 30, 45, 90, 135):
            kern = VOSTrainClipDataset._build_directional_blur_kernel(k_len, math.radians(deg))
            assert kern.shape == (3, 1, k_len, k_len)
            assert torch.isfinite(kern).all() and (kern >= 0.0).all()
            assert torch.allclose(kern.sum(dim=(1, 2, 3)), torch.ones(3), atol=1e-5)

    # E. Tiny odd crop_hw + clip_len=2 bundle check
    ds_bundle = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=2,
        crop_hw=(17, 23),
        video_photo_aug_prob=1.0,
        verify_roots=False,
    )
    for s in range(6):
        random.seed(777 + s)
        it = ds_bundle[0]
        assert it["frames"].shape == (2, 3, 17, 23) and torch.isfinite(it["frames"]).all()


# ---------------------------------------------------------------------------
# 5. Pillar 4: Non-Uniform Variable Strides & Prompt-Mask Boundary Jitter
# ---------------------------------------------------------------------------


def test_pillar4_var_stride_invariants_and_short_clip_jumps() -> None:
    """Verify variable stride monotonicity, f0 non-empty anchor, & non-uniform jumps on 19-frame clips."""
    ds_stub = object.__new__(VOSTrainClipDataset)
    ds_stub.clip_len = 8
    ds_stub.max_stride = 5
    ds_stub.reverse_prob = 0.35
    ds_stub.temporal_stride_mix = True
    ds_stub.temporal_stride_choices = (1, 2, 3, 4)
    ds_stub.var_stride_prob = 1.0
    ds_stub.var_stride_max_jump = 8

    rng = random.Random(2026)

    # 19-frame autolabel_v2-like video: MUST produce non-uniform deltas & jumps >= 3!
    vid_19 = {"_num_frames": 19, "_non_empty_indices": list(range(19))}
    non_uniform_cnt = 0
    big_jump_cnt = 0
    seen_rev = 0
    for _ in range(100):
        idxs = ds_stub._sample_frame_indices(vid_19, rng)
        assert len(idxs) == 8
        assert idxs[0] in vid_19["_non_empty_indices"]
        assert all(0 <= x < 19 for x in idxs)
        diffs = [idxs[i + 1] - idxs[i] for i in range(7)]
        assert all(d > 0 for d in diffs) or all(d < 0 for d in diffs), f"Non-strictly-monotonic: {idxs}"
        if diffs[0] < 0:
            seen_rev += 1
        abs_d = [abs(d) for d in diffs]
        if len(set(abs_d)) >= 2:
            non_uniform_cnt += 1
        if max(abs_d) >= 3:
            big_jump_cnt += 1
    assert non_uniform_cnt >= 60, f"Expected mostly non-uniform jumps on 19f clip, got {non_uniform_cnt}/100"
    assert big_jump_cnt >= 50, f"Expected frequent >=3 leaps on 19f clip, got {big_jump_cnt}/100"
    assert 10 <= seen_rev <= 65

    # Short video (n=5 < clip_len=8) & single mid-only anchor
    vid_short = {"_num_frames": 5, "_non_empty_indices": [1, 2, 3]}
    for _ in range(30):
        idxs = ds_stub._sample_frame_indices(vid_short, rng)
        assert len(idxs) == 8 and idxs[0] in vid_short["_non_empty_indices"]
        diffs = [idxs[i + 1] - idxs[i] for i in range(7)]
        assert all(d >= 0 for d in diffs) or all(d <= 0 for d in diffs)

    vid_mid = {"_num_frames": 10, "_non_empty_indices": [5]}
    for _ in range(20):
        idxs = ds_stub._sample_frame_indices(vid_mid, rng)
        assert len(idxs) == 8 and idxs[0] == 5
        assert idxs == [5, 4, 3, 2, 1, 0, 0, 0]

    # Single-frame degenerate video
    assert ds_stub._sample_frame_indices({"_num_frames": 1, "_non_empty_indices": [0]}, rng) == [0] * 8


def test_pillar4_prompt_mask_jitter_gt_untouched_and_boundary_bounded(tmp_path: Path) -> None:
    """Verify prompt_mask_jitter NEVER touches GT masks (t>=0), stays within <=max_radius, & guards tiny objs."""
    data_root = tmp_path / "data"
    manifest = _make_synthetic_vos_manifest(data_root, num_videos=2, num_frames=8, hw=(96, 160), objs_per_video=2)

    ds_off = VOSTrainClipDataset(
        manifest_path=manifest, data_root=data_root, clip_len=6, crop_hw=(96, 160), verify_roots=False
    )
    ds_jit = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=6,
        crop_hw=(96, 160),
        prompt_mask_jitter_prob=1.0,
        prompt_mask_jitter_max_radius=3,
        verify_roots=False,
    )

    torch_state_before = torch.get_rng_state()
    np_state_before = np.random.get_state()

    changed_prompts = 0
    for s in range(15):
        random.seed(1200 + s)
        it_off = ds_off[0]
        random.seed(1200 + s)
        it_jit = ds_jit[0]

        # CRITICAL INVARIANT: frames, masks (ALL t=0..T-1!), has_prompt, valid_objects MUST be BIT-EXACT!
        assert torch.equal(it_off["frames"], it_jit["frames"])
        assert torch.equal(it_off["masks"], it_jit["masks"]), "prompt_mask_jitter corrupted GT masks!"
        assert torch.equal(it_off["has_prompt"], it_jit["has_prompt"])
        assert torch.equal(it_off["valid_objects"], it_jit["valid_objects"])

        # Prompt masks strictly binary {0, 1}, non-empty, and bounded within r<=3 of original mask
        pm_off = it_off["prompt_masks"]
        pm_jit = it_jit["prompt_masks"]
        assert torch.all((pm_jit == 0.0) | (pm_jit == 1.0))
        if not torch.equal(pm_off, pm_jit):
            changed_prompts += 1
        for slot in range(int(it_jit["valid_objects"].sum().item())):
            ts = torch.nonzero(it_jit["has_prompt"][:, slot], as_tuple=False).flatten().tolist()
            assert len(ts) == 1
            ft = ts[0]
            p0 = pm_off[ft, slot]
            p1 = pm_jit[ft, slot]
            assert p1.sum().item() >= max(8.0, 0.5 * p0.sum().item())
            # Every pixel in p1 must lie within dilation(p0, r=3); every pixel in erosion(p0, r=3) must lie in p1
            dil3 = F.max_pool2d(p0[None, None], kernel_size=7, stride=1, padding=3)[0, 0] > 0.5
            ero3 = (-F.max_pool2d(-p0[None, None], kernel_size=7, stride=1, padding=3))[0, 0] > 0.5
            assert torch.all(dil3[p1 > 0.5]), "Prompt jitter exceeded max_radius=3 outside boundary!"
            assert torch.all((p1 > 0.5)[ero3]), "Prompt jitter eroded deeper than max_radius=3 inside boundary!"

    assert changed_prompts >= 12
    assert torch.equal(torch.get_rng_state(), torch_state_before), "prompt_mask_jitter mutated global Torch RNG!"
    assert np.array_equal(np.random.get_state()[1], np_state_before[1]), "prompt_mask_jitter mutated global NumPy RNG!"

    # Tiny-object safety: <16px strictly unchanged; 25px (5x5) never emptied & retains >= 12px!
    tiny10 = np.zeros((32, 32), dtype=bool)
    tiny10[10:12, 10:15] = True  # 10 px
    out10 = VOSTrainClipDataset._apply_prompt_mask_jitter(tiny10, prob=1.0, max_radius=3, rng=random.Random(9))
    assert np.array_equal(out10, tiny10)

    small25 = np.zeros((32, 32), dtype=bool)
    small25[10:15, 10:15] = True  # 25 px
    small25_copy = small25.copy()
    for s in range(25):
        out25 = VOSTrainClipDataset._apply_prompt_mask_jitter(small25, prob=1.0, max_radius=3, rng=random.Random(s))
        assert np.array_equal(small25, small25_copy), "Input mask was mutated in-place!"
        assert out25.dtype == np.bool_ and int(out25.sum()) >= 12


def test_pillar4_prompt_mask_jitter_disjoint_and_void_safe(tmp_path: Path) -> None:
    """CARBON-5 regression test: prompt_mask_jitter MUST keep multi-object prompts disjoint & 0 void-255 bleed."""
    h, w = 64, 96
    data_root = tmp_path / "touching"
    img_dir = data_root / "images" / "v0"
    msk_dir = data_root / "masks" / "v0"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)

    frames_meta: List[Dict[str, Any]] = []
    for fi in range(6):
        rgb = np.full((h, w, 3), 90, dtype=np.uint8)
        msk = np.zeros((h, w), dtype=np.uint8)
        # Void-255 top/bottom borders touching objects directly at y=4 and y=h-4!
        msk[:4, :] = 255
        msk[h - 4 :, :] = 255
        # Three mutually-touching objects sharing vertical edges x=34 and x=58 + touching void y=4
        msk[4:40, 10:34] = 1
        msk[4:40, 34:58] = 2
        msk[4:40, 58:82] = 3
        rgb[4:40, 10:34] = (220, 40, 40)
        rgb[4:40, 34:58] = (40, 210, 50)
        rgb[4:40, 58:82] = (40, 80, 220)
        img_rel = f"images/v0/{fi:04d}.png"
        msk_rel = f"masks/v0/{fi:04d}.png"
        Image.fromarray(rgb, mode="RGB").save(data_root / img_rel)
        Image.fromarray(msk, mode="L").save(data_root / msk_rel)
        frames_meta.append(
            {"frame_idx": fi, "image_rel": img_rel, "mask_rel": msk_rel, "present_objects": [1, 2, 3]}
        )

    manifest = {
        "schema_version": "edge_vos_v1",
        "split": "train",
        "data_root": str(data_root),
        "recommended_dataset_weights": {"mose": 1},
        "videos": [
            {
                "uid": "v0",
                "dataset": "mose",
                "height": h,
                "width": w,
                "num_frames": 6,
                "object_ids": [1, 2, 3],
                "object_first_frame_idx": {"1": 0, "2": 0, "3": 0},
                "frames": frames_meta,
            }
        ],
    }
    mp = data_root / "touching.json"
    mp.write_text(json.dumps(manifest), encoding="utf-8")

    # 1. Direct staticmethod check with allowed_mask across 50 seeds (exact CARBON-5 geometry)
    raw_t0 = np.zeros((64, 64), dtype=np.uint8)
    raw_t0[:4, :] = 255
    raw_t0[4:36, 10:32] = 1
    raw_t0[4:36, 32:54] = 2
    for seed in range(50):
        rng = random.Random(seed)
        claimed = np.zeros((64, 64), dtype=bool)
        outs = []
        for oid in (1, 2):
            obj_m = raw_t0 == oid
            allowed = ((raw_t0 == 0) & (~claimed)) | obj_m
            p = VOSTrainClipDataset._apply_prompt_mask_jitter(
                obj_m, prob=1.0, max_radius=3, rng=rng, allowed_mask=allowed
            )
            claimed |= p
            outs.append(p)
        assert int((outs[0] & outs[1]).sum()) == 0, f"Seed {seed}: prompt overlap with allowed_mask!"
        assert int(((outs[0] | outs[1]) & (raw_t0 == 255)).sum()) == 0, f"Seed {seed}: void-255 bleed!"

    # 2. Full __getitem__ across 40 seeds with touching objects + void + camera_affine + prompt_part_drop!
    ds = VOSTrainClipDataset(
        manifest_path=mp,
        data_root=data_root,
        clip_len=4,
        crop_hw=(64, 96),
        max_objects=3,
        camera_affine_prob=0.5,
        prompt_part_drop_prob=0.5,
        prompt_mask_jitter_prob=1.0,
        prompt_mask_jitter_max_radius=3,
        verify_roots=False,
    )
    saw_jittered = 0
    for s in range(40):
        random.seed(9000 + s)
        item = ds[0]
        pm = item["prompt_masks"]  # [T, K, H, W]
        mk = item["masks"]  # [T, H, W]
        hp = item["has_prompt"]  # [T, K]
        vo = item["valid_objects"]  # [K]

        # Strict mutual exclusion across all K slots at every (t, y, x) pixel
        pm_sum = pm.sum(dim=1)  # [T, H, W]
        assert float(pm_sum.max().item()) <= 1.0 + 1e-6, f"Seed {s}: multi-object prompt overlap detected!"
        # Strict zero void-255 bleed
        void_bleed = (pm_sum > 0.5) & (mk == 255)
        assert not bool(void_bleed.any().item()), f"Seed {s}: prompt_masks bled into void-255 pixels!"
        # Every valid prompted object survives and never claims another object's GT pixels
        for slot in range(int(vo.sum().item())):
            ts = torch.nonzero(hp[:, slot], as_tuple=False).flatten().tolist()
            assert len(ts) == 1
            ft = ts[0]
            p_slot = pm[ft, slot] > 0.5
            gt_slot = mk[ft] == (slot + 1)
            other_fg = (mk[ft] > 0) & (mk[ft] < 255) & (mk[ft] != (slot + 1))
            assert int(p_slot.sum().item()) > 0
            assert not bool((p_slot & other_fg).any().item()), f"Seed {s}: slot {slot} bled onto another object!"
            if not torch.equal(p_slot, gt_slot):
                saw_jittered += 1
    assert saw_jittered >= 30, f"Expected prompt jitter to actively perturb boundaries, saw {saw_jittered}"


# ---------------------------------------------------------------------------
# 6. Combined All-4-Pillars Stress, Edge Cases, Validation & Worker Determinism
# ---------------------------------------------------------------------------


def test_combined_all_pillars_stress_k20_odd_shape_and_worker_determinism(tmp_path: Path) -> None:
    """Verify all 4 pillars + legacy augs together on odd shapes, K=20, & deterministic multi-worker DataLoader."""
    data_root = tmp_path / "data"
    manifest = _make_synthetic_vos_manifest(
        data_root, num_videos=4, num_frames=14, hw=(97, 163), objs_per_video=4, include_void=True
    )

    ds = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=6,
        crop_hw=(83, 131),
        max_objects=20,
        temporal_stride_mix=True,
        tiny_zoom_prob=0.25,
        scale_jitter_prob=0.30,
        prompt_part_drop_prob=0.25,
        synth_occlusion_prob=0.30,
        lookalike_paste_prob=0.30,
        camera_affine_prob=0.60,
        copy_paste_prob=0.60,
        video_photo_aug_prob=0.80,
        var_stride_prob=0.50,
        prompt_mask_jitter_prob=0.50,
        samples_per_epoch=12,
        seed=42,
        verify_roots=False,
    )

    for idx in range(12):
        random.seed(4200 + idx)
        item = ds[idx]
        assert item["frames"].shape == (6, 3, 83, 131)
        assert item["masks"].shape == (6, 83, 131)
        assert item["prompt_masks"].shape == (6, 20, 83, 131)
        assert item["has_prompt"].shape == (6, 20)
        assert item["valid_objects"].shape == (20,)
        assert torch.isfinite(item["frames"]).all()
        assert item["frames"].min().item() >= -4.0 and item["frames"].max().item() <= 4.0
        k_val = int(item["valid_objects"].sum().item())
        assert 1 <= k_val <= 20
        uniq = set(int(x) for x in torch.unique(item["masks"]).tolist())
        assert uniq.issubset(set(range(k_val + 1)) | {255})
        # CARBON-5 invariants under full combined stack: 0 multi-object prompt overlap & 0 void-255 bleed
        pm_sum = item["prompt_masks"].sum(dim=1)
        assert float(pm_sum.max().item()) <= 1.0 + 1e-6
        assert not bool(((pm_sum > 0.5) & (item["masks"] == 255)).any().item())
        # Every valid slot has exactly 1 prompt frame; invalid slots have 0
        for s_i in range(20):
            if item["valid_objects"][s_i]:
                assert int(item["has_prompt"][:, s_i].sum().item()) == 1
            else:
                assert int(item["has_prompt"][:, s_i].sum().item()) == 0
                assert item["prompt_masks"][:, s_i].sum().item() == 0.0

    # Multi-worker DataLoader bit-exact determinism across two independent runs!
    def _collect_batches() -> List[Dict[str, torch.Tensor]]:
        g = torch.Generator()
        g.manual_seed(98765)
        dl = DataLoader(
            ds,
            batch_size=2,
            shuffle=True,
            num_workers=2,
            worker_init_fn=vos_worker_init_fn,
            generator=g,
        )
        return list(dl)

    b_run1 = _collect_batches()
    b_run2 = _collect_batches()
    assert len(b_run1) == len(b_run2) == 6
    for b1, b2 in zip(b_run1, b_run2):
        for key in ("frames", "masks", "prompt_masks", "has_prompt", "valid_objects"):
            assert torch.equal(b1[key], b2[key]), f"Non-deterministic DataLoader batch on {key}!"


def test_wave22_parameter_validation(tmp_path: Path) -> None:
    """Verify invalid probabilities & ranges raise clear ValueErrors."""
    data_root = tmp_path / "data"
    manifest = _make_synthetic_vos_manifest(data_root, num_videos=2, num_frames=6, hw=(64, 96))
    base = dict(manifest_path=manifest, data_root=data_root, clip_len=4, crop_hw=(64, 96), verify_roots=False)

    for prob_key in (
        "camera_affine_prob",
        "copy_paste_prob",
        "copy_paste_distractor_prob",
        "copy_paste_occlude_prob",
        "video_photo_aug_prob",
        "grayscale_prob",
        "temporal_color_drift_prob",
        "video_degrade_prob",
        "var_stride_prob",
        "prompt_mask_jitter_prob",
    ):
        for bad in (-0.1, 1.2, float("nan"), float("inf")):
            with pytest.raises(ValueError, match=prob_key):
                VOSTrainClipDataset(**base, **{prob_key: bad})

    with pytest.raises(ValueError, match="camera_affine_aspect_range"):
        VOSTrainClipDataset(**base, camera_affine_aspect_range=(1.1, 1.2))
    with pytest.raises(ValueError, match="copy_paste_feather_px"):
        VOSTrainClipDataset(**base, copy_paste_feather_px=5)
    with pytest.raises(ValueError, match="var_stride_max_jump"):
        VOSTrainClipDataset(**base, var_stride_max_jump=1)
    with pytest.raises(ValueError, match="prompt_mask_jitter_max_radius"):
        VOSTrainClipDataset(**base, prompt_mask_jitter_max_radius=0)


# ---------------------------------------------------------------------------
# 7. Real-Corpus Smoke Test (`train_distill_v2_clips.json`, TAR + File)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not REAL_TRAIN_MANIFEST.is_file(), reason="Real train_distill_v2_clips.json not available")
def test_real_corpus_smoke_and_legacy_parity() -> None:
    """Smoke-test real TAR+file clips with all 4 Wave-22 pillars ON, plus exact OFF parity vs live dataset."""
    ds_off = VOSTrainClipDataset(
        REAL_TRAIN_MANIFEST,
        clip_len=8,
        crop_hw=(384, 640),
        max_objects=3,
        temporal_stride_mix=True,
        tiny_zoom_prob=0.20,
        scale_jitter_prob=0.25,
        prompt_part_drop_prob=0.10,
        verify_roots=True,
    )
    ds_all = VOSTrainClipDataset(
        REAL_TRAIN_MANIFEST,
        clip_len=8,
        crop_hw=(384, 640),
        max_objects=3,
        temporal_stride_mix=True,
        tiny_zoom_prob=0.20,
        scale_jitter_prob=0.25,
        prompt_part_drop_prob=0.10,
        camera_affine_prob=0.50,
        copy_paste_prob=0.50,
        video_photo_aug_prob=0.60,
        var_stride_prob=0.50,
        prompt_mask_jitter_prob=0.50,
        verify_roots=True,
    )

    # Pick a diverse mix of indices spanning file-based (davis/mose/ytvos) & TAR (autolabel_v2) clips
    probe_idxs = [0, len(ds_off) // 4, len(ds_off) // 2, (3 * len(ds_off)) // 4, len(ds_off) - 1, 13, 137, 2021]

    if LIVE_VOS_DATASET_PATH.is_file():
        spec = importlib.util.spec_from_file_location("_live_vos_real_ref", str(LIVE_VOS_DATASET_PATH))
        assert spec is not None and spec.loader is not None
        live_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(live_mod)
        ds_live = live_mod.VOSTrainClipDataset(
            REAL_TRAIN_MANIFEST,
            clip_len=8,
            crop_hw=(384, 640),
            max_objects=3,
            temporal_stride_mix=True,
            tiny_zoom_prob=0.20,
            scale_jitter_prob=0.25,
            prompt_part_drop_prob=0.10,
            verify_roots=True,
        )
        for p_idx in probe_idxs[:4]:
            random.seed(5000 + p_idx)
            a = ds_off[p_idx]
            random.seed(5000 + p_idx)
            b = ds_live[p_idx]
            for k in ("frames", "masks", "prompt_masks", "has_prompt", "valid_objects"):
                assert torch.equal(a[k], b[k]), f"Real-clip legacy mismatch at idx={p_idx} key={k}"

    for p_idx in probe_idxs:
        random.seed(6000 + p_idx)
        item = ds_all[p_idx]
        assert item["frames"].shape == (8, 3, 384, 640)
        assert torch.isfinite(item["frames"]).all()
        assert item["frames"].min().item() >= -4.0 and item["frames"].max().item() <= 4.0
        k_val = int(item["valid_objects"].sum().item())
        assert 1 <= k_val <= 3
        uniq = set(int(x) for x in torch.unique(item["masks"]).tolist())
        assert uniq.issubset(set(range(k_val + 1)) | {255})
