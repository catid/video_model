"""Wave-27 CPU verification suite for `wave27_data_reader.patch` (#982 / #983).

Verifies BOTH permanent `#982` data-reader fixes:
  1. `src/data/tar_vos_reader.py` Missing-Mask Void Guard:
     - Any selected surviving positive track (`hard_positive` / `soft_positive`) that has a visible
       box on frame `fn` with `masks[pos_i] is None` (or 0-area RLE / `mask_supervision_weight<=0`)
       paints void `255` (NEVER pure background `0`) during training (`allow_void_ignore=True, val_mode=False`).
     - Preserves other surviving foreground tracks (`1..K`), handles `k_cap` overflow-dropped tracks
       cleanly (post-LUT application), scales boxes accurately under `scheme_d1_4k` (`full_hw != out_hw`),
       keeps `verified_absent` frames pure background `0`, keeps `val_mode=True` / `allow_void_ignore=False`
       strictly void-free, and feeds zero false-background gradient into `HardVOSLoss`.
  2. `src/data/vos_dataset.py` Long-Horizon `6 fps` Stride Scaling:
     - Strictly 100% bit-for-bit identical (indices + RNG state) on ALL `<60f` (`<=32f` `v3_clean`)
       clips AND ALL `1.5 fps` clips (explicit `fps <= 2.5` or legacy `reid__*` naming).
     - On `n >= 60` long `6 fps` clips (`F3`, `SA-V`, `LVOS`, `Pillar B`, `MOSE`), expands
       `stride_mix`, `var_stride`, and `max_stride` fallback to cover BOTH smooth short motion
       (`stride 1..4`) AND true long-horizon occlusion spans (`stride 5..min(20, (n-1)//(T-1))` = `9–23s`),
       restoring `emp_t>0` disappearance/reappearance supervision on `150f @ 6 fps` clips.
"""

from __future__ import annotations

import io
import json
import random
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import pytest
import torch

from src.data.rle import encode_coco_rle
from src.data.tar_vos_reader import (
    PreadFilePool,
    _box_xywh_to_out_xyxy,
    _is_positive_mask_obs,
    _is_positive_tier_obs,
    load_tar_clip_rgb_and_masks,
)
from src.data.vos_dataset import VOSTrainClipDataset
from src.losses.distill_loss import HardVOSLoss


def _write_synthetic_ustar_clip(
    root: Path,
    *,
    num_frames: int,
    full_hw: Tuple[int, int],
    ctx_hw: Optional[Tuple[int, int]] = None,
    tracks: Sequence[Dict[str, Any]],
    uid: str = "autolabel_v2/synth__clip__f000000",
    dataset: str = "autolabel_v2",
) -> Tuple[Dict[str, Any], Path]:
    """Create a real 512B-aligned USTAR TAR + JSONL clip on disk for zero-extraction reader tests."""
    full_h, full_w = full_hw
    is_4k = ctx_hw is not None and ctx_hw != full_hw
    out_h, out_w = ctx_hw if is_4k else full_hw

    tar_name = "shard_0000.tar"
    tar_path = root / tar_name
    byte_index: List[List[int]] = []

    with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tf:
        for fn in range(num_frames):
            img = Image.fromarray(
                np.full((out_h, out_w, 3), fill_value=(fn * 17) % 256, dtype=np.uint8),
                mode="RGB",
            )
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            jb = buf.getvalue()
            ti = tarfile.TarInfo(name=f"f{fn:06d}.jpg")
            ti.size = len(jb)
            tf.addfile(ti, io.BytesIO(jb))

    # Extract exact payload byte offsets inside the TAR
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            byte_index.append([int(m.offset_data), int(m.size)])

    rec: Dict[str, Any] = {
        "uid": uid,
        "tar_shard": tar_name,
        "height": full_h,
        "width": full_w,
        "num_frames": num_frames,
        "tracks": list(tracks),
    }
    if is_4k:
        rec["tile_streams"] = {"dummy": True}
        rec["ctx_byte_index"] = byte_index
    else:
        rec["frame_byte_index"] = byte_index

    jsonl_path = root / "clips.jsonl"
    raw_line = (json.dumps(rec) + "\n").encode("utf-8")
    jsonl_path.write_bytes(raw_line)

    non_empty = sorted(
        {
            int(fn)
            for tr in tracks
            for i, fn in enumerate(tr.get("frames") or ())
            if _is_positive_mask_obs(tr, i)
        }
    )
    video_meta: Dict[str, Any] = {
        "uid": uid,
        "video_id": uid.split("/", 1)[-1],
        "dataset": dataset,
        "storage": "ustar_tar",
        "data_root": str(root),
        "jsonl_rel": "clips.jsonl",
        "jsonl_offset": 0,
        "jsonl_size": len(raw_line),
        "frames_dir_rel": ".",
        "tar_shard": tar_name,
        "height": out_h,
        "width": out_w,
        "native_height": full_h,
        "native_width": full_w,
        "num_frames": num_frames,
        "num_objects": len(tracks),
        "non_empty_frames": non_empty,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps({"videos": [video_meta]}))
    return video_meta, manifest_path


def _rect_rle(h: int, w: int, x0: int, y0: int, x1: int, y1: int) -> Dict[str, Any]:
    m = np.zeros((h, w), dtype=np.uint8)
    m[y0:y1, x0:x1] = 1
    return encode_coco_rle(m)


def test_tar_reader_swiss_cheese_missing_mask_paints_void_255_and_protects_loss(tmp_path: Path) -> None:
    """Part (a): Swiss-cheese `hard_positive`/`soft_positive` `mask=None` frames paint void 255, never bg 0."""
    h, w, t_len = 96, 128, 6
    rle_a0 = _rect_rle(h, w, 10, 12, 34, 40)
    rle_b = _rect_rle(h, w, 25, 20, 55, 50)  # Overlaps track A's missing-mask box on frames 2..3!
    rle_empty = encode_coco_rle(np.zeros((h, w), dtype=np.uint8))

    # Track A: Swiss-cheese (`1 . . . . .` + empty-RLE on f1, None on f2 (hard_positive) & f3 (soft_positive),
    #          verified_absent on f4, msw=0 with RLE on f5!)
    tr_a = {
        "name": "person",
        "frames": [0, 1, 2, 3, 4, 5],
        "boxes": [
            [10.0, 12.0, 24.0, 28.0],
            [12.0, 14.0, 24.0, 26.0],  # f1: empty RLE -> void box
            [14.0, 16.0, 30.0, 24.0],  # f2: hard_positive + mask=None -> void box (overlaps B!)
            [16.0, 18.0, 28.0, 22.0],  # f3: soft_positive + mask=None -> void box
            [60.0, 60.0, 20.0, 20.0],  # f4: verified_absent + mask=None -> MUST STAY bg 0!
            [70.0, 10.0, 20.0, 20.0],  # f5: hard_positive + RLE + msw=0.0 -> void silhouette!
        ],
        "masks": [rle_a0, rle_empty, None, None, None, _rect_rle(h, w, 72, 12, 88, 28)],
        "tiers": [
            "hard_positive",
            "hard_positive",
            "hard_positive",
            "soft_positive",
            "verified_absent",
            "hard_positive",
        ],
        "mask_supervision_weights": [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
    }
    # Track B: Clean fully-masked surviving track overlapping track A's box on f2
    tr_b = {
        "name": "dog",
        "frames": [0, 1, 2, 3, 4, 5],
        "boxes": [[25.0, 20.0, 30.0, 30.0]] * 6,
        "masks": [rle_b] * 6,
        "tiers": ["hard_positive"] * 6,
    }

    video_meta, manifest_path = _write_synthetic_ustar_clip(
        tmp_path, num_frames=t_len, full_hw=(h, w), tracks=[tr_a, tr_b]
    )
    pool = PreadFilePool()
    try:
        # 1. Training mode (`allow_void_ignore=True, val_mode=False`)
        _rgbs, masks, oids, first_map = load_tar_clip_rgb_and_masks(
            pool, video_meta, tmp_path, list(range(t_len)), max_objects=3, rng=None, allow_void_ignore=True, val_mode=False
        )
        assert oids == [1, 2]
        assert first_map == {1: 0, 2: 0}

        # f1 (empty RLE): entire box [12:36, 14:40] has 0 background pixels (all 255 or track B)
        roi_f1 = masks[1][14:40, 12:36]
        assert int((roi_f1 == 0).sum()) == 0, "Empty-RLE positive box leaked false background 0!"
        assert int((roi_f1 == 255).sum()) > 0

        # f2 (hard_positive + mask=None): 0 background pixels inside box [14:44, 16:40], AND Track B (oid=1 or 2) untouched!
        roi_f2 = masks[2][16:40, 14:44]
        assert int((roi_f2 == 0).sum()) == 0, "hard_positive mask=None box leaked false background 0!"
        assert int((roi_f2 == 255).sum()) > 0
        # Track B's exact [20:50, 25:55] region must remain 100% Track B (NEVER overwritten by void 255!)
        b_oid = int(masks[2][45, 50])
        assert b_oid in (1, 2)
        assert bool((masks[2][20:50, 25:55] == b_oid).all()), "Void box overwrote another surviving object's mask!"

        # f3 (soft_positive + mask=None): 0 background pixels inside box [16:44, 18:40]
        roi_f3 = masks[3][18:40, 16:44]
        assert int((roi_f3 == 0).sum()) == 0, "soft_positive mask=None box leaked false background 0!"
        assert int((roi_f3 == 255).sum()) > 0

        # f4 (verified_absent + mask=None): MUST remain pure background 0 inside [60:80, 60:80]!
        roi_f4 = masks[4][60:80, 60:80]
        assert bool((roi_f4 == 0).all()), "verified_absent frame was erroneously painted void 255!"

        # f5 (msw=0.0 with RLE): tight silhouette [12:28, 72:88] painted void 255; box corners outside RLE stay 0!
        assert bool((masks[5][12:28, 72:88] == 255).all())
        assert int(masks[5][10, 70]) == 0

        # 2. Validation mode (`val_mode=True`) and `allow_void_ignore=False`: STRICTLY 0 void pixels!
        _, masks_val, _, _ = load_tar_clip_rgb_and_masks(
            pool, video_meta, tmp_path, list(range(t_len)), max_objects=3, rng=None, allow_void_ignore=True, val_mode=True
        )
        assert all(int((m == 255).sum()) == 0 for m in masks_val), "val_mode=True must have 0 void pixels!"

        _, masks_novoid, _, _ = load_tar_clip_rgb_and_masks(
            pool, video_meta, tmp_path, list(range(t_len)), max_objects=3, rng=None, allow_void_ignore=False, val_mode=False
        )
        assert all(int((m == 255).sum()) == 0 for m in masks_novoid), "allow_void_ignore=False must have 0 void pixels!"

        # 3. End-to-end HardVOSLoss gradient check: ZERO false-background gradient inside void-255 box!
        tgt = torch.stack([torch.from_numpy(m.astype(np.int64)) for m in masks], dim=0).unsqueeze(0)  # [1, T, H, W]
        k_obj = 2
        obj_logits = torch.randn((1, t_len, k_obj, h, w), requires_grad=True)
        has_prompt = torch.zeros((1, t_len, k_obj), dtype=torch.bool)
        has_prompt[:, 0, :] = True
        valid_obj = torch.ones((1, k_obj), dtype=torch.bool)
        loss_fn = HardVOSLoss(
            bootstrapped_top_p=0.15,
            warmup_steps=0,
            empty_max_logit_weight=0.3,
            boundary_loss_weight=0.2,
            chunk_frames=4,
        )
        out = loss_fn({"obj_logits": obj_logits}, tgt, has_prompt, valid_obj)
        out["loss"].backward()
        assert obj_logits.grad is not None and torch.isfinite(obj_logits.grad).all()
        # Every pixel painted void 255 on f2 MUST receive exact 0.0 gradient (zero false-bg supervision!)
        void_mask_f2 = tgt[0, 2] == 255
        assert void_mask_f2.any()
        assert obj_logits.grad[0, 2, :, void_mask_f2].abs().max().item() == 0.0

        # 4. End-to-end VOSTrainClipDataset.__getitem__ on the synthetic TAR clip (void 255 flows cleanly!)
        ds = VOSTrainClipDataset(
            manifest_path=manifest_path,
            data_root=tmp_path,
            clip_len=t_len,
            crop_hw=(h, w),
            max_objects=3,
            max_stride=1,
            reverse_prob=0.0,
            verify_roots=False,
        )
        random.seed(123)
        sample = ds[0]
        assert sample["masks"].shape == (t_len, h, w)
        assert int((sample["masks"] == 255).sum().item()) > 0
    finally:
        pool.close()


def test_tar_reader_overflow_dropped_track_and_4k_scaling_edge_cases(tmp_path: Path) -> None:
    """Verify post-LUT void-box application (overflow k_cap drop) & `scheme_d1_4k` coordinate scaling."""
    # Case 1: Overflow k_cap=1 drops Track B (`lut[2]=0`), while Track A (`slot=1`, surviving) has
    # missing-mask box overlapping Track B's mask -> overlapped region MUST become 255 (NOT 0!),
    # AND dropped Track B's own missing-mask box on f3 MUST NOT pollute background with 255!
    h, w = 64, 64
    tr_a = {
        "frames": [0, 1, 2, 3],
        "boxes": [[5, 5, 20, 20], [5, 5, 20, 20], [5, 5, 30, 30], [5, 5, 20, 20]],
        "masks": [_rect_rle(h, w, 5, 5, 25, 25), _rect_rle(h, w, 5, 5, 25, 25), None, _rect_rle(h, w, 5, 5, 25, 25)],
        "tiers": ["hard_positive"] * 4,
    }
    tr_b = {
        "frames": [0, 1, 2, 3],
        "boxes": [[10, 10, 15, 15], [10, 10, 15, 15], [10, 10, 15, 15], [40, 40, 15, 15]],
        "masks": [_rect_rle(h, w, 10, 10, 25, 25), _rect_rle(h, w, 10, 10, 25, 25), _rect_rle(h, w, 10, 10, 25, 25), None],
        "tiers": ["hard_positive"] * 4,
    }
    sub = tmp_path / "ovf_clean"
    sub.mkdir()
    vm, _ = _write_synthetic_ustar_clip(sub, num_frames=4, full_hw=(h, w), tracks=[tr_a, tr_b])
    pool = PreadFilePool()
    try:
        # With rng=None, pos_f0 sorts by (-len, -med_area, tr_idx): tr_a has 3 pos (area 400), tr_b has 3 pos (area 225) -> tr_a wins k_cap=1!
        _, masks, oids, _ = load_tar_clip_rgb_and_masks(
            pool, vm, sub, [0, 1, 2, 3], max_objects=1, rng=None, allow_void_ignore=True, val_mode=False
        )
        assert oids == [1]
        # On f2: Track B's dropped mask region [10:25, 10:25] inside Track A's missing-mask box [5:35, 5:35] MUST be 255 (ZERO 0 hole!)
        assert bool((masks[2][5:35, 5:35] == 255).all())
        # On f3: Dropped Track B's missing-mask box [40:55, 40:55] MUST remain 0 (unselected overflow track didn't pollute bg!)
        assert bool((masks[3][40:55, 40:55] == 0).all())
    finally:
        pool.close()

    # Case 2: `scheme_d1_4k` (full_hw=(2160, 3840) -> ctx_hw=(108, 192), exact 1/20x scale!)
    sub4k = tmp_path / "d1_4k"
    sub4k.mkdir()
    tr_4k = {
        "frames": [0, 1, 2],
        "boxes": [
            [400.0, 200.0, 800.0, 600.0],
            [800.0, 400.0, 400.0, 400.0],  # scaled to x=[40..60], y=[20..40]
            [-100.0, -50.0, 300.0, 250.0],  # partially offscreen -> clipped to x=[0..10], y=[0..10]
        ],
        "masks": [_rect_rle(2160, 3840, 400, 200, 1200, 800), None, None],
        "tiers": ["hard_positive"] * 3,
    }
    vm4k, _ = _write_synthetic_ustar_clip(
        sub4k, num_frames=3, full_hw=(2160, 3840), ctx_hw=(108, 192), tracks=[tr_4k]
    )
    pool4k = PreadFilePool()
    try:
        _, m4k, oids4k, _ = load_tar_clip_rgb_and_masks(
            pool4k, vm4k, sub4k, [0, 1, 2], max_objects=2, rng=None, allow_void_ignore=True, val_mode=False
        )
        assert oids4k == [1] and m4k[1].shape == (108, 192)
        assert bool((m4k[1][20:40, 40:60] == 255).all())
        assert int(m4k[1][19, 40]) == 0 and int(m4k[1][40, 60]) == 0
        assert bool((m4k[2][0:10, 0:10] == 255).all())
    finally:
        pool4k.close()

    # Case 3: Malformed / offscreen / NaN boxes safely return None
    assert _box_xywh_to_out_xyxy(None, 100, 100, 100, 100) is None
    assert _box_xywh_to_out_xyxy([10, 10], 100, 100, 100, 100) is None
    assert _box_xywh_to_out_xyxy([10, 10, 0, 10], 100, 100, 100, 100) is None
    assert _box_xywh_to_out_xyxy([float("nan"), 10, 10, 10], 100, 100, 100, 100) is None
    assert _box_xywh_to_out_xyxy([-50, -50, 20, 20], 100, 100, 100, 100) is None
    assert _box_xywh_to_out_xyxy([120, 120, 20, 20], 100, 100, 100, 100) is None


def _make_stub_dataset(
    *,
    clip_len: int = 8,
    max_stride: int = 5,
    temporal_stride_mix: bool = True,
    var_stride_prob: float = 0.35,
    long_horizon_max_stride: int = 20,
    long_horizon_min_frames: int = 60,
    long_horizon_short_prob: float = 0.25,
) -> VOSTrainClipDataset:
    ds = object.__new__(VOSTrainClipDataset)
    ds.clip_len = clip_len
    ds.max_stride = max_stride
    ds.reverse_prob = 0.25
    ds.temporal_stride_mix = temporal_stride_mix
    ds.temporal_stride_choices = (1, 2, 3, 4)
    ds.var_stride_prob = var_stride_prob
    ds.var_stride_max_jump = 8
    ds.temporal_boomerang_prob = 0.0
    ds.adaptive_source_aug = False
    ds.long_horizon_min_frames = long_horizon_min_frames
    ds.long_horizon_max_stride = long_horizon_max_stride
    ds.long_horizon_short_prob = long_horizon_short_prob
    return ds


def test_long_horizon_bit_exact_preservation_on_short_and_1p5fps_clips() -> None:
    """Part (b): Bit-for-bit identical indices AND RNG state on ALL `<60f` and `1.5 fps` (`reid__*`) clips."""
    for stride_mix in (True, False):
        for var_p in (0.0, 0.35, 1.0):
            ds_w27 = _make_stub_dataset(
                temporal_stride_mix=stride_mix, var_stride_prob=var_p, long_horizon_max_stride=20
            )
            ds_leg = _make_stub_dataset(
                temporal_stride_mix=stride_mix, var_stride_prob=var_p, long_horizon_max_stride=0
            )
            # Test short clips (<=32f & <60f), legacy 1.5 fps `reid__*` clips (n=72, 96), and explicit fps=1.5!
            test_videos = [
                {"_num_frames": 1, "_non_empty_indices": [0], "dataset": "autolabel_v2", "video_id": "v_n1"},
                {"_num_frames": 19, "_non_empty_indices": list(range(19)), "dataset": "autolabel_v2", "video_id": "sav__x_n19"},
                {"_num_frames": 32, "_non_empty_indices": list(range(32)), "dataset": "ytvos19", "video_id": "yt_n32"},
                {"_num_frames": 59, "_non_empty_indices": list(range(59)), "dataset": "mose", "video_id": "mose_n59"},
                {
                    "_num_frames": 72,
                    "_non_empty_indices": list(range(72)),
                    "dataset": "autolabel_v2",
                    "video_id": "reid__mosev2__abc__f000000_n72",
                    "uid": "autolabel_v2/reid__mosev2__abc__f000000_n72",
                },
                {
                    "_num_frames": 96,
                    "_non_empty_indices": list(range(96)),
                    "dataset": "autolabel_v2",
                    "video_id": "reid__sav__xyz__f000000_n96",
                    "uid": "autolabel_v2/reid__sav__xyz__f000000_n96",
                },
                {
                    "_num_frames": 120,
                    "_non_empty_indices": list(range(120)),
                    "dataset": "custom_lowfps",
                    "video_id": "clip_lowfps_n120",
                    "fps": 1.5,
                },
            ]
            for vid in test_videos:
                for seed in range(25):
                    r1 = random.Random(seed + 1000 * vid["_num_frames"])
                    r2 = random.Random(seed + 1000 * vid["_num_frames"])
                    idx_w27 = ds_w27._sample_frame_indices(vid, r1)
                    idx_leg = ds_leg._sample_frame_indices(vid, r2)
                    assert idx_w27 == idx_leg, f"Diverged on {vid['video_id']} (sm={stride_mix}, vp={var_p}): {idx_w27} vs {idx_leg}"
                    assert r1.getstate() == r2.getstate(), f"Extra RNG draw on {vid['video_id']}!"


@pytest.mark.parametrize("stride_mix", [True, False])
def test_long_horizon_6fps_150f_span_dual_regime_and_emp_recovery(stride_mix: bool) -> None:
    """Part (b): On 150f @ 6 fps clips, cover BOTH smooth short (1..4) AND 9–23s occlusion spans + emp_t>0 recovery."""
    ds_w27 = _make_stub_dataset(clip_len=8, max_stride=5, temporal_stride_mix=stride_mix, var_stride_prob=0.35)
    ds_leg = _make_stub_dataset(
        clip_len=8, max_stride=5, temporal_stride_mix=stride_mix, var_stride_prob=0.35, long_horizon_max_stride=0
    )

    # Realistic 150f @ 6 fps (25s) clip: object visible on [0..49] and [75..149], OCCLUDED during [50..74] (4.2s gap!)
    occluded_set = set(range(50, 75))
    non_empty = [i for i in range(150) if i not in occluded_set]
    vid_150 = {
        "_num_frames": 150,
        "_non_empty_indices": non_empty,
        "dataset": "autolabel_v2_f3_mosev2",
        "video_id": "mosev2_s1__002b4dce__f000000_n150",
        "uid": "autolabel_v2_f3_mosev2/mosev2_s1__002b4dce__f000000_n150",
    }

    rng_w27 = random.Random(2027)
    rng_leg = random.Random(2027)
    spans_w27: List[float] = []
    spans_leg: List[float] = []
    short_motion_cnt = 0
    long_horizon_cnt = 0
    emp_w27 = 0
    emp_leg = 0
    reentry_w27 = 0
    reentry_leg = 0
    n_trials = 600

    for _ in range(n_trials):
        idx_n = ds_w27._sample_frame_indices(vid_150, rng_w27)
        idx_o = ds_leg._sample_frame_indices(vid_150, rng_leg)

        # Strict invariants on every sampled clip
        assert len(idx_n) == 8
        assert idx_n[0] in non_empty, f"Frame 0 not visible: {idx_n}"
        assert all(0 <= x < 150 for x in idx_n)
        diffs = [idx_n[i + 1] - idx_n[i] for i in range(7)]
        assert all(d > 0 for d in diffs) or all(d < 0 for d in diffs), f"Non-strictly-monotonic: {idx_n}"

        span_s_n = abs(idx_n[-1] - idx_n[0]) / 6.0
        span_s_o = abs(idx_o[-1] - idx_o[0]) / 6.0
        spans_w27.append(span_s_n)
        spans_leg.append(span_s_o)

        max_step_n = max(abs(d) for d in diffs)
        if max_step_n <= 4:
            short_motion_cnt += 1
        if span_s_n >= 9.0:
            long_horizon_cnt += 1

        # Track genuine occlusion (`emp_t>0`) AND disappearance -> reappearance events!
        occ_n = [x in occluded_set for x in idx_n[1:]]
        occ_o = [x in occluded_set for x in idx_o[1:]]
        if any(occ_n):
            emp_w27 += 1
            first_occ = occ_n.index(True)
            if any(not v for v in occ_n[first_occ + 1 :]):
                reentry_w27 += 1
        if any(occ_o):
            emp_leg += 1
            first_occ = occ_o.index(True)
            if any(not v for v in occ_o[first_occ + 1 :]):
                reentry_leg += 1

    med_n = float(np.median(spans_w27))
    p90_n = float(np.percentile(spans_w27, 90))
    med_o = float(np.median(spans_leg))
    assert med_n >= 9.0, f"Expected median real-time span >= 9.0s on 150f @ 6 fps, got {med_n:.2f}s (legacy={med_o:.2f}s)"
    assert p90_n >= 18.0, f"Expected p90 real-time span >= 18.0s on 150f @ 6 fps, got {p90_n:.2f}s"
    assert max(spans_w27) <= 23.5, f"Exceeded 20*7/6=23.33s stride cap? max={max(spans_w27):.2f}s"
    # Dual regime: BOTH smooth short motion (stride 1..4) AND >=9s long-horizon spans richly present!
    assert short_motion_cnt >= int(0.10 * n_trials), f"Too few smooth short-motion clips: {short_motion_cnt}/{n_trials}"
    assert long_horizon_cnt >= int(0.50 * n_trials), f"Too few >=9s long-horizon clips: {long_horizon_cnt}/{n_trials}"
    # Recovery of emp_t>0 AND full occlusion->reappearance events vs collapsed legacy!
    assert emp_w27 > int(1.8 * max(emp_leg, 1)), f"Expected strong emp_t>0 recovery: w27={emp_w27} vs leg={emp_leg}"
    assert reentry_w27 > int(3.0 * max(reentry_leg, 1)), (
        f"Expected >=3x disappearance->reappearance recovery: w27={reentry_w27} vs leg={reentry_leg}"
    )


def test_long_horizon_boundary_shapes_t16_fps_scaling_and_stub_compat() -> None:
    """Verify `T=16`, explicit FPS scaling (`1.5/3.0/6.0/24.0`), boundary anchors, and `object.__new__` stub."""
    # 1. `object.__new__` stub compatibility (zero AttributeError without calling __init__!)
    stub = object.__new__(VOSTrainClipDataset)
    assert stub.long_horizon_min_frames == 60
    assert stub.long_horizon_max_stride == 20
    assert stub.long_horizon_short_prob == 0.25

    # 2. Explicit FPS scaling behavior
    ds = _make_stub_dataset(clip_len=8, temporal_stride_mix=True, var_stride_prob=0.0)
    assert ds._resolve_long_horizon_max_stride({"fps": 1.5}, 150, 8) == 0
    assert ds._resolve_long_horizon_max_stride({"fps": 3.0}, 150, 8) == 10
    assert ds._resolve_long_horizon_max_stride({"fps": 6.0}, 150, 8) == 20
    assert ds._resolve_long_horizon_max_stride({"fps": 24.0}, 150, 8) == 20
    assert ds._resolve_long_horizon_max_stride({"fps": 6.0, "video_id": "reid__override"}, 150, 8) == 20
    assert ds._resolve_long_horizon_max_stride({"video_id": "reid__mosev2__x"}, 150, 8) == 0
    assert ds._resolve_long_horizon_max_stride({"video_id": "mosev2_s1__x"}, 96, 8) == 13
    assert ds._resolve_long_horizon_max_stride({"video_id": "mosev2_s1__x"}, 60, 16) == 3

    # 3. T=16 Chunk-Carry TBPTT on 150f @ 6 fps + sparse mid-clip anchors
    ds16 = _make_stub_dataset(clip_len=16, temporal_stride_mix=True, var_stride_prob=0.35)
    rng = random.Random(77)
    for non_empty in (list(range(150)), [75], list(range(135, 150)), list(range(0, 10))):
        vid = {"_num_frames": 150, "_non_empty_indices": non_empty, "video_id": "sav_long_n150"}
        for _ in range(40):
            idxs = ds16._sample_frame_indices(vid, rng)
            assert len(idxs) == 16
            assert idxs[0] in non_empty
            assert all(0 <= x < 150 for x in idxs)
            diffs = [idxs[i + 1] - idxs[i] for i in range(15)]
            assert all(d >= 0 for d in diffs) or all(d <= 0 for d in diffs)


def test_w27_bug1_ignore_tier_null_mask_and_post_lut_rings(tmp_path: Path) -> None:
    """Regression test for W27-BUG-1 (P1): `tier=='ignore'` with `mask=None` + visible box paints void `255`,
    AND both `tier=='ignore'` RLEs and `mask_ignore_rings` are applied post-LUT strictly for surviving tracks.
    """
    h, w = 96, 128
    rle_a = _rect_rle(h, w, 10, 20, 50, 60)
    rle_ign = _rect_rle(h, w, 15, 25, 45, 55)
    rle_b = _rect_rle(h, w, 20, 30, 40, 50)  # dropped by k_cap=1, overlaps A's ignore box & ignore RLE!
    rle_ring_b = _rect_rle(h, w, 80, 10, 100, 30)  # dropped track B's ignore ring must NOT pollute bg!

    tr_a = {
        "frames": [0, 1, 2, 3, 4],
        "tiers": ["hard_positive", "ignore", "ignore", "hard_positive", "hard_positive"],
        "masks": [rle_a, None, rle_ign, rle_a, rle_a],
        "boxes": [[10.0, 20.0, 40.0, 40.0]] * 5,
    }
    tr_b = {
        "frames": [0, 1, 2, 3, 4],
        "tiers": ["hard_positive", "hard_positive", "hard_positive", "ignore", "verified_absent"],
        "masks": [rle_b, rle_b, rle_b, None, None],
        "boxes": [
            [20.0, 30.0, 20.0, 20.0],
            [20.0, 30.0, 20.0, 20.0],
            [20.0, 30.0, 20.0, 20.0],
            [80.0, 60.0, 20.0, 20.0],
            [80.0, 60.0, 20.0, 20.0],
        ],
        "mask_ignore_rings": [rle_ring_b, None, None, None, None],
    }
    vm, _ = _write_synthetic_ustar_clip(tmp_path, num_frames=5, full_hw=(h, w), tracks=[tr_a, tr_b])
    pool = PreadFilePool()
    try:
        # With max_objects=1 & rng=None, both have 3 positive frames; tr_a (area=1600) beats tr_b (area=400)!
        _, masks, oids, _ = load_tar_clip_rgb_and_masks(
            pool, vm, tmp_path, [0, 1, 2, 3, 4], max_objects=1, rng=None, allow_void_ignore=True, val_mode=False
        )
        assert oids == [1]
        # f1: tr_a tier=='ignore' + mask=None + box [10:50, 20:60] -> ALL 1600 px void 255 (even where dropped tr_b overlapped!)
        roi_f1 = masks[1][20:60, 10:50]
        assert int((roi_f1 == 0).sum()) == 0 and int((roi_f1 == 255).sum()) == 1600
        # f2: tr_a tier=='ignore' + rle_ign [15:45, 25:55] -> ALL 900 px void 255 (post-LUT covers dropped tr_b overlap!)
        roi_f2 = masks[2][25:55, 15:45]
        assert int((roi_f2 == 0).sum()) == 0 and int((roi_f2 == 255).sum()) == 900
        # f0 & f3: dropped tr_b's mask_ignore_ring & ignore-box MUST NOT pollute background with void 255!
        assert bool((masks[0][10:30, 80:100] == 0).all())
        assert bool((masks[3][60:80, 80:100] == 0).all())
    finally:
        pool.close()


def test_w27_bug2_var_stride_respects_long_horizon_short_prob() -> None:
    """Regression test for W27-BUG-2 (P1/P2): `long_horizon_short_prob=1.0` strictly caps var_stride at `var_stride_max_jump`."""
    ds = _make_stub_dataset(
        clip_len=8,
        max_stride=5,
        temporal_stride_mix=False,
        var_stride_prob=1.0,
        long_horizon_max_stride=20,
        long_horizon_short_prob=1.0,
    )
    ds.reverse_prob = 0.0
    vid = {"_num_frames": 150, "_non_empty_indices": list(range(150)), "video_id": "mosev2_s1__x"}
    rng = random.Random(42)
    jumps = [
        max(abs(idxs[i + 1] - idxs[i]) for i in range(7))
        for idxs in (ds._sample_frame_indices(vid, rng) for _ in range(200))
    ]
    assert max(jumps) <= ds.var_stride_max_jump, (
        f"long_horizon_short_prob=1.0 leaked long-horizon jump: max={max(jumps)} > {ds.var_stride_max_jump}"
    )


def test_w27_bug3_explicit_stride_1_not_overridden_on_long_clips() -> None:
    """Regression test for W27-BUG-3 (P2): explicit `max_stride=1` or `temporal_stride_choices=(1,)` is NEVER overridden."""
    vid = {"_num_frames": 150, "_non_empty_indices": list(range(150)), "video_id": "mosev2_s1__x"}
    for sm, choices in ((False, (1, 2, 3, 4)), (True, (1,))):
        ds = _make_stub_dataset(
            clip_len=8,
            max_stride=1,
            temporal_stride_mix=sm,
            var_stride_prob=0.0,
            long_horizon_max_stride=20,
            long_horizon_short_prob=0.25,
        )
        ds.reverse_prob = 0.0
        ds.temporal_stride_choices = choices
        rng = random.Random(42)
        for _ in range(100):
            idxs = ds._sample_frame_indices(vid, rng)
            diffs = [idxs[i + 1] - idxs[i] for i in range(7)]
            assert all(d == 1 for d in diffs), f"Explicit stride=1 overridden (sm={sm}, choices={choices}): {idxs}"


def test_w27_carbon1_t16_no_single_stride_spike_and_t8_invariance() -> None:
    """Regression test for W27-CARBON-1 (P2): smooth pool-ratio guard prevents 75% single-stride spike at T=16."""
    from collections import Counter

    def _measure(n: int, t: int, sm: bool, ms: int, sp: float = 0.25) -> Counter:
        ds = _make_stub_dataset(
            clip_len=t,
            max_stride=ms,
            temporal_stride_mix=sm,
            var_stride_prob=0.0,
            long_horizon_max_stride=20,
            long_horizon_short_prob=sp,
        )
        ds.reverse_prob = 0.0
        rng = random.Random(2027)
        vid = {"_num_frames": n, "_non_empty_indices": list(range(n)), "video_id": "mosev2_s1__x"}
        c: Counter = Counter()
        for _ in range(2000):
            ix = ds._sample_frame_indices(vid, rng)
            c[ix[1] - ix[0]] += 1
        return c

    # 1. T=16, n=85 (stride_mix=True, len(long_elig)=1 -> s=5 only) & T=16, n=96 (F3 median, stride_mix=False -> s=6 only)
    c_sm = _measure(n=85, t=16, sm=True, ms=5)
    c_ms = _measure(n=96, t=16, sm=False, ms=5)
    assert 0.30 <= (c_sm[5] / 2000.0) <= 0.48, f"Unexpected s=5 spike at T=16 n=85: {dict(c_sm)}"
    assert 0.30 <= (c_ms[6] / 2000.0) <= 0.45, f"Unexpected s=6 spike at T=16 n=96: {dict(c_ms)}"

    # 2. T=8, n=150 unchanged (~25% short share) & sp in {0.0, 1.0} exact boundary invariance!
    c_t8 = _measure(n=150, t=8, sm=True, ms=5, sp=0.25)
    short_t8 = sum(c_t8[k] for k in (1, 2, 3, 4)) / 2000.0
    assert 0.21 <= short_t8 <= 0.29, f"T=8 n=150 short share shifted: {short_t8:.3f}"

    c_sp0 = _measure(n=85, t=16, sm=True, ms=5, sp=0.0)
    assert c_sp0[5] == 2000, f"sp=0.0 must stay 100% long_elig, got {dict(c_sp0)}"
    c_sp1 = _measure(n=85, t=16, sm=True, ms=5, sp=1.0)
    assert c_sp1[5] == 0 and sum(c_sp1[k] for k in (1, 2, 3, 4)) == 2000, f"sp=1.0 must stay 100% short_elig, got {dict(c_sp1)}"
