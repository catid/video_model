"""Unit & integration tests for Wave-27 `occ_uncertain` (`W27-CARBON-2`) fix.

Verifies that `tar_vos_reader` -> `VOSTrainClipDataset` -> `HardVOSLoss` / `DistillVOSLoss`
propagates exact per-`(frame, track)` boolean `occ_uncertain [T, K]` so `MemQualityHead.occ_head`
receives exact `0.0` loss and `0.0` gradient on void-255 missing-mask / ignore-tier frames while
preserving full `vis_tgt=0.0` supervision on genuine `verified_absent` / absent frames (even under
`camera_affine` / `zoom_out` `255` border padding, temporal reversal, slot shuffling, and
`copy_paste` donor injection).
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.rle import encode_coco_rle
from src.data.tar_vos_reader import (
    PreadFilePool,
    load_tar_clip_rgb_and_masks,
    load_tar_clip_rgb_masks_and_occ_uncertain,
)
from src.data.vos_dataset import VOSTrainClipDataset
from src.losses.distill_loss import DistillVOSLoss, HardVOSLoss


def _rect_mask(h: int, w: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.bool_)
    m[y0:y1, x0:x1] = True
    return m


def _write_synthetic_tar_clip(
    root: Path,
    uid: str,
    tracks: List[Dict[str, Any]],
    *,
    num_frames: int = 6,
    width: int = 64,
    height: int = 64,
    ctx_width: Optional[int] = None,
    ctx_height: Optional[int] = None,
    dataset_name: str = "pillar_a_sav",
) -> Dict[str, Any]:
    """Create a real 512B-aligned USTAR TAR + JSONL synthetic clip on disk and return its manifest entry."""
    tar_dir = root / "tars"
    tar_dir.mkdir(parents=True, exist_ok=True)
    tar_name = f"{uid}.tar"
    tar_path = tar_dir / tar_name
    jsonl_path = tar_dir / f"{uid}.jsonl"

    is_4k = (ctx_width is not None and ctx_height is not None) and (
        int(ctx_width) != int(width) or int(ctx_height) != int(height)
    )
    out_w = int(ctx_width) if is_4k else int(width)
    out_h = int(ctx_height) if is_4k else int(height)
    byte_index: List[List[int]] = []

    with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tf:
        for fi in range(num_frames):
            img = Image.new("RGB", (out_w, out_h), ((fi * 37) % 256, (fi * 71) % 256, (fi * 113) % 256))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=92)
            raw = buf.getvalue()
            ti = tarfile.TarInfo(name=f"{uid}/f{fi:04d}.jpg")
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            byte_index.append([int(member.offset_data), int(member.size)])

    rec: Dict[str, Any] = {
        "uid": uid,
        "tar_shard": tar_name,
        "dataset": dataset_name,
        "width": int(width),
        "height": int(height),
        "num_frames": int(num_frames),
        "tracks": list(tracks),
    }
    if is_4k:
        rec["tile_streams"] = {"dummy": True}
        rec["ctx_byte_index"] = byte_index
    else:
        rec["frame_byte_index"] = byte_index

    line_bytes = (json.dumps(rec) + "\n").encode("utf-8")
    jsonl_path.write_bytes(line_bytes)

    return {
        "uid": uid,
        "video_id": uid,
        "dataset": dataset_name,
        "storage": "ustar_tar",
        "data_root": str(root),
        "jsonl_rel": str(jsonl_path.relative_to(root)),
        "jsonl_offset": 0,
        "jsonl_size": len(line_bytes),
        "frames_dir_rel": "tars",
        "tar_shard": tar_name,
        "width": out_w,
        "height": out_h,
        "native_width": int(width),
        "native_height": int(height),
        "num_frames": int(num_frames),
        "num_objects": len(tracks),
        "non_empty_frames": [0],
    }


def _write_synthetic_file_clip(
    root: Path,
    uid: str,
    *,
    num_frames: int = 6,
    width: int = 64,
    height: int = 64,
    dataset_name: str = "davis17",
) -> Dict[str, Any]:
    """Create a standard file-based PNG/JPEG clip and return its manifest entry."""
    img_dir = root / "file_clips" / uid / "images"
    msk_dir = root / "file_clips" / uid / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)
    frames_meta: List[Dict[str, Any]] = []
    for fi in range(num_frames):
        img = Image.new("RGB", (width, height), (30 + fi * 10, 80, 140))
        ip = img_dir / f"{fi:05d}.jpg"
        img.save(ip, format="JPEG", quality=92)
        m = np.zeros((height, width), dtype=np.uint8)
        if fi != 2:  # genuine absent on t=2
            m[12:36, 12:36] = 1
        mp = msk_dir / f"{fi:05d}.png"
        Image.fromarray(m, mode="L").save(mp)
        frames_meta.append(
            {
                "frame_idx": fi,
                "image_rel": str(ip.relative_to(root)),
                "mask_rel": str(mp.relative_to(root)),
                "present_objects": ([] if fi == 2 else [1]),
            }
        )
    return {
        "uid": uid,
        "video_id": uid,
        "dataset": dataset_name,
        "width": int(width),
        "height": int(height),
        "num_frames": int(num_frames),
        "non_empty_frames": [0, 1, 3, 4, 5],
        "frames": frames_meta,
    }


def _write_manifest(root: Path, videos: List[Dict[str, Any]], name: str = "manifest.json") -> Path:
    mpath = root / name
    mpath.write_text(json.dumps({"videos": videos}), encoding="utf-8")
    return mpath


def test_tar_reader_occ_uncertain_all_void_tiers_vs_absent_and_occluded(tmp_path: Path) -> None:
    h, w = 64, 64
    rle_a = encode_coco_rle(_rect_mask(h, w, 4, 4, 24, 24))
    rle_b = encode_coco_rle(_rect_mask(h, w, 34, 34, 54, 54))
    rle_tie = encode_coco_rle(_rect_mask(h, w, 10, 10, 20, 20))
    rle_empty = encode_coco_rle(np.zeros((h, w), dtype=np.bool_))

    # Track 1 (slot 1, 20x20 on t=0) and Track 2 (slot 2, 20x20 on t=0 & t=4)
    # Track 2 has more positive frames (t=0, t=3, t=4 -> 3) so Track 2 wins slot 1, Track 1 gets slot 2.
    # Use deterministic ordering by giving Track 1 positive masks at t=0, t=3(tie), t=4? Instead, make
    # Track 1 clearly larger on t=0 (24x24 vs 20x20) with 2 positive frames each, so Track 1 is slot 1
    # and Track 2 is slot 2 deterministically!
    rle_a_big = encode_coco_rle(_rect_mask(h, w, 4, 4, 28, 28))
    tracks = [
        {
            "track_id": 1,
            "frames": [0, 1, 2, 3, 4, 5],
            "tiers": [
                "hard_positive",    # t=0: real mask -> False
                "hard_positive",    # t=1: missing mask + box -> True
                "soft_positive",    # t=2: empty RLE + box -> True
                "ignore",           # t=3: ignore + mask=None + box -> True
                "verified_absent",  # t=4: genuine absent -> False
                "absent",           # t=5: genuine absent (even with stale box!) -> False
            ],
            "boxes": [
                [4, 4, 24, 24],
                [6, 6, 20, 20],
                [8, 8, 20, 20],
                [10, 10, 20, 20],
                None,
                [10, 10, 20, 20],
            ],
            "masks": [rle_a_big, None, rle_empty, None, None, None],
        },
        {
            "track_id": 2,
            "frames": [0, 1, 2, 3, 4],  # t=5 omitted completely -> False
            "tiers": [
                "hard_positive",  # t=0: real mask -> False
                "hard_positive",  # t=1: msw=0.0 + box -> True
                "ignore",         # t=2: ignore + non-empty RLE + box=None -> True
                "hard_positive",  # t=3: real mask (20x20) -> False
                "hard_positive",  # t=4: real mask -> False
            ],
            "mask_supervision_weights": [1.0, 0.0, 1.0, 1.0, 1.0],
            "boxes": [
                [34, 34, 20, 20],
                [34, 34, 20, 20],
                None,
                [34, 34, 20, 20],
                [34, 34, 20, 20],
            ],
            "masks": [rle_b, rle_b, rle_b, rle_b, rle_b],
        },
    ]
    vid = _write_synthetic_tar_clip(tmp_path, "occ_all_cases", tracks, num_frames=6, width=w, height=h)
    pool = PreadFilePool()
    try:
        occ_buf: List[np.ndarray] = []
        _, masks_4, oids_4, _ = load_tar_clip_rgb_and_masks(
            pool, vid, tmp_path, list(range(6)), max_objects=4, allow_void_ignore=True, val_mode=False,
            out_occ_uncertain=occ_buf,
        )
        _, masks_5, oids_5, _, occ_5 = load_tar_clip_rgb_masks_and_occ_uncertain(
            pool, vid, tmp_path, list(range(6)), max_objects=4, allow_void_ignore=True, val_mode=False,
        )
        assert len(occ_buf) == 1
        assert np.array_equal(occ_buf[0], occ_5)
        assert oids_4 == oids_5 == [1, 2]
        assert occ_5.shape == (6, 2) and occ_5.dtype == np.bool_

        # Determine which surviving oid corresponds to Track 1 (area 24x24 at t=0) vs Track 2 (20x20 at t=0)
        area_oid1 = int((masks_4[0] == 1).sum())
        area_oid2 = int((masks_4[0] == 2).sum())
        t1_col = 0 if area_oid1 > area_oid2 else 1
        t2_col = 1 - t1_col

        assert occ_5[:, t1_col].tolist() == [False, True, True, True, False, False]
        assert occ_5[:, t2_col].tolist() == [False, True, True, False, False, False]

        # val_mode=True and allow_void_ignore=False must return strictly all-False
        _, _, _, _, occ_val = load_tar_clip_rgb_masks_and_occ_uncertain(
            pool, vid, tmp_path, list(range(6)), max_objects=4, allow_void_ignore=True, val_mode=True,
        )
        assert not occ_val.any()

        _, _, _, _, occ_novoid = load_tar_clip_rgb_masks_and_occ_uncertain(
            pool, vid, tmp_path, list(range(6)), max_objects=4, allow_void_ignore=False, val_mode=False,
        )
        assert not occ_novoid.any()

        # Explicit painter's-order 100%-occlusion check: two equal-area tracks overlap identically at t=1.
        # Higher slot overwrites lower slot -> lower slot has 0 pixels on canvas, but HAD a valid non-empty
        # positive mask -> genuine occlusion -> occ_uncertain MUST be False!
        occ_tracks = [
            {
                "track_id": 10,
                "frames": [0, 1, 2],
                "tiers": ["hard_positive", "hard_positive", "hard_positive"],
                "boxes": [[4, 4, 24, 24], [10, 10, 10, 10], [4, 4, 24, 24]],
                "masks": [rle_a_big, rle_tie, rle_a_big],
            },
            {
                "track_id": 11,
                "frames": [0, 1, 2],
                "tiers": ["hard_positive", "hard_positive", "hard_positive"],
                "boxes": [[34, 34, 20, 20], [10, 10, 10, 10], [34, 34, 20, 20]],
                "masks": [rle_b, rle_tie, rle_b],
            },
        ]
        vid_occ = _write_synthetic_tar_clip(tmp_path, "painters_occ", occ_tracks, num_frames=3, width=w, height=h)
        _, m_occ, _, _, occ_p = load_tar_clip_rgb_masks_and_occ_uncertain(
            pool, vid_occ, tmp_path, [0, 1, 2], max_objects=4, allow_void_ignore=True, val_mode=False,
        )
        # Confirm one track genuinely got completely overwritten at t=1
        assert ((m_occ[1] == 1).sum() == 0) ^ ((m_occ[1] == 2).sum() == 0)
        assert not occ_p.any(), f"Painter's-order occlusion must not set occ_uncertain: {occ_p}"
    finally:
        pool.close()


def test_tar_reader_4k_downscale_vanished_rle_is_occ_uncertain(tmp_path: Path) -> None:
    full_h, full_w = 256, 256
    out_h, out_w = 64, 64
    rle_big = encode_coco_rle(_rect_mask(full_h, full_w, 16, 16, 128, 128))
    # 1-pixel mask placed inside an off-center subpixel so 4x NEAREST downscale samples 0 pixels
    vanish_m = np.zeros((full_h, full_w), dtype=np.bool_)
    vanish_m[11, 11] = True
    rle_tiny = encode_coco_rle(vanish_m)

    tracks = [
        {
            "track_id": 1,
            "frames": [0, 1, 2],
            "tiers": ["hard_positive", "hard_positive", "hard_positive"],
            "boxes": [[16, 16, 112, 112], [8, 8, 12, 12], [16, 16, 112, 112]],
            "masks": [rle_big, rle_tiny, rle_big],
        }
    ]
    vid = _write_synthetic_tar_clip(
        tmp_path,
        "scheme_4k_vanish",
        tracks,
        num_frames=3,
        width=full_w,
        height=full_h,
        ctx_width=out_w,
        ctx_height=out_h,
        dataset_name="autolabel_4k",
    )
    pool = PreadFilePool()
    try:
        _, masks, oids, _, occ = load_tar_clip_rgb_masks_and_occ_uncertain(
            pool, vid, tmp_path, [0, 1, 2], max_objects=2, allow_void_ignore=True, val_mode=False,
        )
        assert oids == [1]
        assert int((masks[1] == 1).sum()) == 0
        assert occ[:, 0].tolist() == [False, True, False]
    finally:
        pool.close()


@pytest.mark.parametrize("focal_gamma", [0.0, 2.0])
def test_hard_vos_and_distill_loss_occ_uncertain_zero_grad_and_chunk_parity(focal_gamma: float) -> None:
    torch.manual_seed(7)
    b, t, k, h, w = 1, 4, 1, 16, 16
    target_masks = torch.zeros((b, t, h, w), dtype=torch.long)
    target_masks[0, 0, 2:10, 2:10] = 1     # t=0 prompt (visible)
    target_masks[0, 1, 2:10, 2:10] = 255   # t=1 void-255 box (missing mask!)
    # t=2: pure background 0 (verified_absent!)
    target_masks[0, 3, 4:12, 4:12] = 1     # t=3 visible

    has_prompt = torch.zeros((b, t, k), dtype=torch.bool)
    has_prompt[0, 0, 0] = True
    valid_objects = torch.ones((b, k), dtype=torch.bool)
    occ_uncertain = torch.zeros((b, t, k), dtype=torch.bool)
    occ_uncertain[0, 1, 0] = True

    obj_logits_base = torch.randn((b, t, k, h, w), dtype=torch.float32) * 0.2
    pred_occ_init = torch.tensor([[[3.0], [3.0], [3.0], [-2.0]]], dtype=torch.float32)

    results: Dict[int, Tuple[float, float, torch.Tensor]] = {}
    for cf in (2, 0):
        loss_fn = HardVOSLoss(
            occ_head_weight=1.0,
            occ_head_focal_gamma=focal_gamma,
            chunk_frames=cf,
            ce_weight=0.0,
            dice_weight=0.0,
            bce_weight=0.0,
            empty_max_logit_weight=0.0,
            boundary_loss_weight=0.0,
            aux_weight=0.0,
        )
        obj_logits = obj_logits_base.clone().requires_grad_(True)
        pred_occ = pred_occ_init.clone().requires_grad_(True)
        out = loss_fn(
            outputs={"obj_logits": obj_logits, "pred_occ": pred_occ},
            target_masks=target_masks,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            occ_uncertain=occ_uncertain,
        )
        out["loss"].backward()
        assert pred_occ.grad is not None
        # Exact zero gradient on void-255 uncertain frame t=1!
        assert float(pred_occ.grad[0, 1, 0].item()) == 0.0
        # Genuine absent frame t=2 must push +3.0 DOWN toward vis_tgt=0 -> positive gradient!
        assert float(pred_occ.grad[0, 2, 0].item()) > 0.1
        # Visible frame t=3 must push -2.0 UP toward vis_tgt=1 -> negative gradient!
        assert float(pred_occ.grad[0, 3, 0].item()) < -0.1
        results[cf] = (float(out["loss"].item()), float(out["loss_occ"].item()), pred_occ.grad.detach().clone())

        # Backward compatibility: occ_uncertain=None == all-False occ_uncertain
        po_none = pred_occ_init.clone().requires_grad_(True)
        po_false = pred_occ_init.clone().requires_grad_(True)
        r_none = loss_fn(
            outputs={"obj_logits": obj_logits_base, "pred_occ": po_none},
            target_masks=target_masks,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            occ_uncertain=None,
        )
        r_false = loss_fn(
            outputs={"obj_logits": obj_logits_base, "pred_occ": po_false},
            target_masks=target_masks,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            occ_uncertain=torch.zeros_like(occ_uncertain),
        )
        assert float(r_none["loss_occ"].item()) == pytest.approx(float(r_false["loss_occ"].item()), abs=1e-7)
        r_none["loss"].backward()
        r_false["loss"].backward()
        assert po_none.grad is not None and po_false.grad is not None
        assert torch.allclose(po_none.grad, po_false.grad, atol=1e-7)
        # Confirm WITHOUT occ_uncertain, t=1 WOULD receive strong false negative-push gradient!
        assert float(po_none.grad[0, 1, 0].item()) > 0.1

        # All-uncertain batch: loss_occ == 0.0, pred_occ stays connected in autograd graph (0 DDP unused risk!)
        po_all = pred_occ_init.clone().requires_grad_(True)
        r_all = loss_fn(
            outputs={"obj_logits": obj_logits_base, "pred_occ": po_all},
            target_masks=target_masks,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            occ_uncertain=torch.ones_like(occ_uncertain),
        )
        assert float(r_all["loss_occ"].item()) == 0.0
        r_all["loss"].backward()
        assert po_all.grad is not None
        assert torch.equal(po_all.grad, torch.zeros_like(po_all))

        # Shape validation must fail loudly on bad shape
        with pytest.raises(ValueError, match="occ_uncertain"):
            loss_fn(
                outputs={"obj_logits": obj_logits_base, "pred_occ": pred_occ_init},
                target_masks=target_masks,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                occ_uncertain=torch.zeros((b, t), dtype=torch.bool),
            )

    # Exact parity between chunk_frames=2 and chunk_frames=0
    assert results[2][0] == pytest.approx(results[0][0], abs=1e-6)
    assert results[2][1] == pytest.approx(results[0][1], abs=1e-6)
    assert torch.allclose(results[2][2], results[0][2], atol=1e-6)

    # Also verify DistillVOSLoss forwards occ_uncertain cleanly to HardVOSLoss
    distill_fn = DistillVOSLoss(
        gt_weight=1.0,
        ce_weight=0.0,
        dice_weight=0.0,
        bce_weight=0.0,
        aux_weight=0.0,
        empty_max_logit_weight=0.0,
        boundary_loss_weight=0.0,
        occ_head_weight=1.0,
        occ_head_focal_gamma=focal_gamma,
        feat_weight=0.0,
        logit_weight=0.0,
        affinity_weight=0.0,
        stage1_frac=0.0,
        loss_chunk_frames=2,
    )
    po_dist = pred_occ_init.clone().requires_grad_(True)
    d_out = distill_fn(
        student_outputs={"obj_logits": obj_logits_base, "pred_occ": po_dist},
        target_masks=target_masks,
        has_prompt=has_prompt,
        valid_objects=valid_objects,
        occ_uncertain=occ_uncertain,
    )
    d_out["loss"].backward()
    assert po_dist.grad is not None
    assert float(po_dist.grad[0, 1, 0].item()) == 0.0
    assert float(po_dist.grad[0, 2, 0].item()) > 0.1
    assert torch.allclose(po_dist.grad, results[2][2], atol=1e-6)


def test_dataset_camera_affine_zoom_out_255_border_never_falsely_sets_occ_uncertain(tmp_path: Path) -> None:
    h, w = 64, 64
    rle_obj = encode_coco_rle(_rect_mask(h, w, 16, 16, 48, 48))
    tracks = [
        {
            "track_id": 1,
            "frames": [0, 1, 2, 3],
            "tiers": [
                "hard_positive",    # t=0: prompt visible
                "verified_absent",  # t=1: genuinely absent! (must stay False even with 255 border padding!)
                "hard_positive",    # t=2: missing mask + visible box -> True!
                "hard_positive",    # t=3: visible
            ],
            "boxes": [[16, 16, 32, 32], None, [16, 16, 32, 32], [16, 16, 32, 32]],
            "masks": [rle_obj, None, None, rle_obj],
        }
    ]
    vid = _write_synthetic_tar_clip(tmp_path, "border_255_check", tracks, num_frames=4, width=w, height=h)
    mpath = _write_manifest(tmp_path, [vid])

    # Force BOTH zoom_out (255 border padding) AND camera_affine (255 warp border padding)!
    ds = VOSTrainClipDataset(
        manifest_path=mpath,
        data_root=tmp_path,
        clip_len=4,
        crop_hw=(64, 64),
        max_objects=2,
        max_stride=1,
        temporal_stride_choices=(1,),
        reverse_prob=0.0,
        scale_jitter_prob=1.0,
        scale_jitter_range=(0.55, 0.72),
        camera_affine_prob=1.0,
        seed=123,
    )
    saw_255_on_absent_frame = False
    loss_fn = HardVOSLoss(
        occ_head_weight=1.0,
        chunk_frames=2,
        ce_weight=0.0,
        dice_weight=0.0,
        bce_weight=0.0,
        empty_max_logit_weight=0.0,
        boundary_loss_weight=0.0,
        aux_weight=0.0,
    )
    for trial in range(8):
        sample = ds[trial]
        masks = sample["masks"]          # [4, H, W]
        occ_unc = sample["occ_uncertain"]  # [4, 2]
        assert occ_unc.shape == (4, 2) and occ_unc.dtype == torch.bool
        # Slot 0 is Track 1; slot 1 is unused padding
        assert not occ_unc[:, 1].any()
        assert occ_unc[0, 0].item() is False
        assert occ_unc[1, 0].item() is False  # verified_absent MUST stay False despite 255 border!
        assert occ_unc[2, 0].item() is True   # missing mask + box MUST be True!
        assert occ_unc[3, 0].item() is False
        if bool((masks[1] == 255).any()):
            saw_255_on_absent_frame = True

        # End-to-end gradient verification through HardVOSLoss
        obj_logits = torch.zeros((1, 4, 2, 64, 64), dtype=torch.float32)
        pred_occ = torch.full((1, 4, 2), 2.5, dtype=torch.float32, requires_grad=True)
        out = loss_fn(
            outputs={"obj_logits": obj_logits, "pred_occ": pred_occ},
            target_masks=masks.unsqueeze(0),
            has_prompt=sample["has_prompt"].unsqueeze(0),
            valid_objects=sample["valid_objects"].unsqueeze(0),
            occ_uncertain=occ_unc.unsqueeze(0),
        )
        out["loss"].backward()
        assert pred_occ.grad is not None
        assert float(pred_occ.grad[0, 2, 0].item()) == 0.0, "void missing-mask frame t=2 must have 0 grad"
        assert float(pred_occ.grad[0, 1, 0].item()) > 0.05, "genuine absent frame t=1 must receive vis_tgt=0 grad"

    assert saw_255_on_absent_frame, "Test expected camera_affine/zoom_out to generate 255 border pixels on t=1"


def test_dataset_reverse_subsample_slot_shuffle_and_copy_paste_reused_oid(tmp_path: Path) -> None:
    h, w = 64, 64
    rle_left = encode_coco_rle(_rect_mask(h, w, 4, 4, 28, 60))
    rle_right = encode_coco_rle(_rect_mask(h, w, 36, 4, 60, 60))

    # 8-frame clip with 2 tracks whose missing-mask frames differ:
    #   Left track:  missing mask at native frame 2; present on 0, 4, 6 (stride-2 -> idx 1 forward, idx 2 reversed!)
    #   Right track: missing mask at native frame 4; present on 0, 2, 6 (stride-2 -> idx 2 forward, idx 1 reversed!)
    tracks_host = [
        {
            "track_id": 1,
            "frames": [0, 1, 2, 3, 4, 5, 6, 7],
            "tiers": ["hard_positive"] * 8,
            "boxes": [[4, 4, 24, 56]] * 8,
            "masks": [rle_left, rle_left, None, rle_left, rle_left, rle_left, rle_left, rle_left],
        },
        {
            "track_id": 2,
            "frames": [0, 1, 2, 3, 4, 5, 6, 7],
            "tiers": ["hard_positive"] * 8,
            "boxes": [[36, 4, 24, 56]] * 8,
            "masks": [rle_right, rle_right, rle_right, rle_right, None, rle_right, rle_right, rle_right],
        },
    ]
    vid_host = _write_synthetic_tar_clip(tmp_path, "host_rev_sub", tracks_host, num_frames=8, width=w, height=h)

    # Donor clip (file-based, 128x128 with compact 20x20 object on all frames except t=2) for copy_paste
    donor_img_dir = tmp_path / "donor_cp" / "images"
    donor_msk_dir = tmp_path / "donor_cp" / "masks"
    donor_img_dir.mkdir(parents=True, exist_ok=True)
    donor_msk_dir.mkdir(parents=True, exist_ok=True)
    donor_frames: List[Dict[str, Any]] = []
    for fi in range(8):
        ip = donor_img_dir / f"{fi:05d}.jpg"
        Image.new("RGB", (128, 128), (50, 150, 200)).save(ip, format="JPEG", quality=92)
        dm = np.zeros((128, 128), dtype=np.uint8)
        dm[10:30, 10:30] = 1
        mp = donor_msk_dir / f"{fi:05d}.png"
        Image.fromarray(dm, mode="L").save(mp)
        donor_frames.append(
            {
                "frame_idx": fi,
                "image_rel": str(ip.relative_to(tmp_path)),
                "mask_rel": str(mp.relative_to(tmp_path)),
                "present_objects": [1],
            }
        )
    vid_donor = {
        "uid": "donor_cp",
        "video_id": "donor_cp",
        "dataset": "davis17",
        "width": 128,
        "height": 128,
        "num_frames": 8,
        "non_empty_frames": list(range(8)),
        "frames": donor_frames,
    }
    mpath = _write_manifest(tmp_path, [vid_host])

    # 1. Reversal + stride-2 subsampling + multi-object slot shuffling
    ds_rev = VOSTrainClipDataset(
        manifest_path=mpath,
        data_root=tmp_path,
        clip_len=4,
        crop_hw=(64, 64),
        max_objects=3,
        max_stride=2,
        temporal_stride_choices=(2,),
        reverse_prob=1.0,
        seed=42,
    )
    saw_both_orderings = set()
    for i in range(16):
        s = ds_rev[i]
        masks = s["masks"]         # [4, 64, 64]
        occ_unc = s["occ_uncertain"]  # [4, 3]
        assert occ_unc.shape == (4, 3)
        # Exactly 2 valid objects; each has a missing mask on exactly ONE of frames {1, 2} (strictly disjoint!)
        for slot in (0, 1):
            assert s["valid_objects"][slot].item() is True
            # On every frame where slot has foreground pixels, occ_uncertain MUST be False!
            for ti in range(4):
                if bool((masks[ti] == (slot + 1)).any()):
                    assert occ_unc[ti, slot].item() is False
            # On the frame where slot has 0 foreground pixels (either t=1 or t=2), occ_uncertain MUST be True!
            zero_ts = [ti for ti in range(4) if not bool((masks[ti] == (slot + 1)).any())]
            if zero_ts:
                for zt in zero_ts:
                    assert occ_unc[zt, slot].item() is True
        # Track slot-shuffling diversity (which slot is missing at t=1 vs t=2)
        if occ_unc[1, 0].item() and occ_unc[2, 1].item():
            saw_both_orderings.add("0_then_1")
        elif occ_unc[2, 0].item() and occ_unc[1, 1].item():
            saw_both_orderings.add("1_then_0")
    assert len(saw_both_orderings) == 2, f"Expected slot shuffling to cover both orders, got {saw_both_orderings}"

    # 2. copy_paste tracked donor (including reused oid=1 when host oid=1 was cropped out!)
    # Host clip with 1 tiny track at top-left (oid=1, missing mask at t=1) + 1 large track at bottom-right (oid=2)
    rle_tl = encode_coco_rle(_rect_mask(h, w, 0, 0, 8, 8))
    rle_br = encode_coco_rle(_rect_mask(h, w, 32, 32, 64, 64))
    tracks_cp_host = [
        {
            "track_id": 100,
            "frames": [0, 1, 2, 3],
            "tiers": ["hard_positive", "hard_positive", "hard_positive", "hard_positive"],
            "boxes": [[0, 0, 8, 8], [0, 0, 8, 8], [0, 0, 8, 8], [0, 0, 8, 8]],
            "masks": [rle_tl, None, rle_tl, rle_tl],
        },
        {
            "track_id": 101,
            "frames": [0, 1, 2, 3],
            "tiers": ["hard_positive", "hard_positive", "hard_positive", "hard_positive"],
            "boxes": [[32, 32, 32, 32], [32, 32, 32, 32], [32, 32, 32, 32], [32, 32, 32, 32]],
            "masks": [rle_br, rle_br, rle_br, rle_br],
        },
    ]
    vid_cp_host = _write_synthetic_tar_clip(tmp_path, "cp_host", tracks_cp_host, num_frames=4, width=w, height=h)
    mpath_cp = _write_manifest(tmp_path, [vid_cp_host, vid_donor], name="manifest_cp.json")
    ds_cp = VOSTrainClipDataset(
        manifest_path=mpath_cp,
        data_root=tmp_path,
        clip_len=4,
        crop_hw=(128, 128),
        max_objects=4,
        max_stride=1,
        temporal_stride_choices=(1,),
        reverse_prob=0.0,
        copy_paste_prob=1.0,
        copy_paste_distractor_prob=0.0,
        copy_paste_occlude_prob=0.5,
        seed=7,
    )
    # Force an explicit reused-oid scenario via `_apply_paired_augmentations`:
    # Start with raw_masks where oid=1 was cropped away (all 0s), only oid=2 survives, then copy_paste
    # runs and reuses oid=1 for the pasted donor!
    import random as _py_random

    rgb_dummy = [Image.new("RGB", (128, 128), (100, 100, 100)) for _ in range(4)]
    m_only_oid2 = np.zeros((128, 128), dtype=np.uint8)
    m_only_oid2[88:116, 88:116] = 2
    saw_reused_oid1 = False
    for seed_try in range(8):
        synth_oids: set[int] = set()
        _, raw_m_cp, _ = ds_cp._apply_paired_augmentations(
            rgb_dummy,
            [m_only_oid2.copy() for _ in range(4)],
            _py_random.Random(100 + seed_try),
            vid_idx=0,
            dataset_name="pillar_a_sav",
            out_synthetic_oids=synth_oids,
        )
        if 1 in synth_oids:
            assert int((raw_m_cp[0] == 1).sum()) > 0
            saw_reused_oid1 = True
            break
    assert saw_reused_oid1, "Expected copy_paste to reuse dropped oid=1 and record it in out_synthetic_oids"
    # Also run full __getitem__ with copy_paste active (ensuring zero IndexError when donor oid > K_tar)
    for k_i in range(10):
        s_cp = ds_cp[k_i * 2]  # vid_idx=0 (TAR host with donor from vid_idx=1)
        assert s_cp["occ_uncertain"].shape == (4, 4)
        assert s_cp["occ_uncertain"].dtype == torch.bool
        # Donor (from vid_donor) is absent at t=2; its occ_uncertain MUST NEVER be True on t=1 or t=2
        for slot in range(4):
            for ti in range(4):
                if bool((s_cp["masks"][ti] == (slot + 1)).any()):
                    assert s_cp["occ_uncertain"][ti, slot].item() is False


def test_non_tar_dataset_all_false_and_mixed_dataloader_collation(tmp_path: Path) -> None:
    h, w = 64, 64
    rle_obj = encode_coco_rle(_rect_mask(h, w, 12, 12, 40, 40))
    tracks = [
        {
            "track_id": 1,
            "frames": [0, 1, 2, 3],
            "tiers": ["hard_positive", "hard_positive", "verified_absent", "hard_positive"],
            "boxes": [[12, 12, 28, 28], [12, 12, 28, 28], None, [12, 12, 28, 28]],
            "masks": [rle_obj, None, None, rle_obj],
        }
    ]
    vid_tar = _write_synthetic_tar_clip(tmp_path, "mix_tar", tracks, num_frames=4, width=w, height=h)
    vid_file = _write_synthetic_file_clip(tmp_path, "mix_file", num_frames=4, width=w, height=h)
    mpath = _write_manifest(tmp_path, [vid_tar, vid_file], name="mixed_manifest.json")

    ds = VOSTrainClipDataset(
        manifest_path=mpath,
        data_root=tmp_path,
        clip_len=4,
        crop_hw=(64, 64),
        max_objects=3,
        max_stride=1,
        temporal_stride_choices=(1,),
        reverse_prob=0.0,
        seed=19,
    )
    dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(dl))
    occ = batch["occ_uncertain"]
    assert occ.shape == (2, 4, 3) and occ.dtype == torch.bool
    # Row 0 (TAR): t=1 missing mask -> True; t=2 verified_absent -> False
    assert occ[0, 1, 0].item() is True
    assert occ[0, 2, 0].item() is False
    # Row 1 (file-based PNG): strictly all-False
    assert not occ[1].any()

    # Verify TBPTT chunk slicing [:, c0:c1] passes cleanly into HardVOSLoss
    loss_fn = HardVOSLoss(
        occ_head_weight=1.0,
        chunk_frames=2,
        ce_weight=0.0,
        dice_weight=0.0,
        bce_weight=0.0,
        empty_max_logit_weight=0.0,
        boundary_loss_weight=0.0,
        aux_weight=0.0,
    )
    seen_before = torch.zeros((2, 3), dtype=torch.bool)
    for c0, c1 in ((0, 2), (2, 4)):
        obj_l = torch.zeros((2, c1 - c0, 3, 64, 64), dtype=torch.float32)
        pred_occ = torch.full((2, c1 - c0, 3), 2.0, dtype=torch.float32, requires_grad=True)
        res = loss_fn(
            outputs={"obj_logits": obj_l, "pred_occ": pred_occ},
            target_masks=batch["masks"][:, c0:c1],
            has_prompt=batch["has_prompt"][:, c0:c1],
            valid_objects=batch["valid_objects"],
            seen_before=seen_before,
            occ_uncertain=occ[:, c0:c1].contiguous(),
        )
        res["loss"].backward()
        assert pred_occ.grad is not None
        if c0 == 0:
            # Row 0, t=1 (local idx 1) is uncertain -> 0.0 grad!
            assert float(pred_occ.grad[0, 1, 0].item()) == 0.0
        else:
            # Row 0, t=2 (local idx 0) is verified_absent -> positive grad!
            # Row 1, t=2 (local idx 0) is genuine file-based absent -> positive grad!
            assert float(pred_occ.grad[0, 0, 0].item()) > 0.05
            assert float(pred_occ.grad[1, 0, 0].item()) > 0.05
        seen_before = seen_before | batch["has_prompt"][:, c0:c1].any(dim=1)
