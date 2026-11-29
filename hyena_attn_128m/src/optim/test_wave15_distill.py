"""Wave-15 CPU-Verified Distillation, Data & Loss Unit Tests.

Covers all 3 Wave-15 R&D breakthroughs:
  1. Realistic Synthetic Mid-Clip Occlusion & Re-Entry (`--synth-occlusion-prob`)
     in `src/data/vos_dataset.py` (0 RNG overhead when disabled, T>=6 guard,
     t=0..1 prompt/tracking preservation, real cross-video & same-clip distractor
     patches [never black boxes], void-255 preservation, genuine late re-entry,
     and real `train_distill_v2_clips.json` TAR+file audit).
  2. Stage-2 High-Res (`448x768`) Teacher-Anchored Distillation (`facebook/sam2.1-hiera-large`
     at native `28x48` s16 grid + `--img-size` & `--teacher-hw` CLI overrides) AND
     Pass-1 Coarse-Mask + Multi-Object Margin Uncertainty Auxiliary Loss
     (`--aux-pass1-weight`, `--aux-pass1-unc-boost`, tiny-object-safe GT downsampling,
     `aux_logits_8` fallback, explicit `coarse_logits` / `unc_logits` support,
     absent-frame guard, and `DDP(static_graph=True)` zero-touch safety).
  3. End-to-end CPU `src.train_distill` subprocess smoke with all Wave-15 flags +
     `OPTIMIZATION_REPORT.md §9.2` constant alignment.
"""

from __future__ import annotations

import copy
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_textured_vos_dataset(
    root: Path,
    *,
    num_videos: int = 2,
    num_frames: int = 10,
    hw: Tuple[int, int] = (96, 128),
    add_void_stripe: bool = False,
) -> Tuple[Path, Path]:
    """Create a multi-video textured synthetic VOS dataset (non-black distinct per-video textures)."""
    h, w = hw
    root.mkdir(parents=True, exist_ok=True)
    videos = []
    yy, xx = np.mgrid[:h, :w]

    for v_idx in range(num_videos):
        vid_id = f"vid_{v_idx:02d}"
        img_dir = root / "JPEGImages" / vid_id
        ann_dir = root / "Annotations" / vid_id
        img_dir.mkdir(parents=True, exist_ok=True)
        ann_dir.mkdir(parents=True, exist_ok=True)
        frames_meta = []

        # Distinct non-black textured background per video
        base_r = (60 + 55 * v_idx + (xx * 3 + yy * 2) % 90).astype(np.uint8)
        base_g = (90 + 40 * ((v_idx + 1) % 3) + (xx * 2 + yy * 5) % 80).astype(np.uint8)
        base_b = (120 + 35 * ((v_idx + 2) % 3) + (xx * 5 + yy) % 70).astype(np.uint8)

        for t in range(num_frames):
            rgb = np.stack(
                [
                    np.clip(base_r.astype(np.int32) + t * 2, 20, 245).astype(np.uint8),
                    np.clip(base_g.astype(np.int32) + t, 20, 245).astype(np.uint8),
                    np.clip(base_b.astype(np.int32) - t, 20, 245).astype(np.uint8),
                ],
                axis=-1,
            )
            mask = np.zeros((h, w), dtype=np.uint8)

            # Object 1: moving textured square near center-left
            y0 = 24 + (t % 3) * 2
            x0 = 28 + t * 2
            y1 = min(h - 12, y0 + 28)
            x1 = min(w - 12, x0 + 28)
            mask[y0:y1, x0:x1] = 1
            rgb[y0:y1, x0:x1] = np.array([230, 45, 55], dtype=np.uint8)

            # Object 2: smaller target on right side
            mask[18:40, w - 42 : w - 18] = 2
            rgb[18:40, w - 42 : w - 18] = np.array([40, 210, 80], dtype=np.uint8)

            if add_void_stripe:
                # Place void-255 right across the upper edge of Object 1 so occlusion patches pass over it!
                mask[22:28, 30:56] = 255

            img_rel = f"JPEGImages/{vid_id}/{t:05d}.png"
            mask_rel = f"Annotations/{vid_id}/{t:05d}.png"
            Image.fromarray(rgb, mode="RGB").save(root / img_rel)
            Image.fromarray(mask, mode="L").save(root / mask_rel)
            frames_meta.append({"image_rel": img_rel, "mask_rel": mask_rel, "present_objects": [1, 2]})

        videos.append(
            {
                "uid": f"synth/{vid_id}",
                "dataset": "davis17",
                "num_frames": num_frames,
                "height": h,
                "width": w,
                "object_ids": [1, 2],
                "object_first_frame_idx": {"1": 0, "2": 0},
                "frames": frames_meta,
            }
        )

    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"videos": videos}, indent=2), encoding="utf-8")
    return manifest, root


# =============================================================================
# 1. Config Backward Compatibility & Doc Alignment
# =============================================================================


def test_wave15_base_distill_defaults_strictly_backward_compatible() -> None:
    cfg_path = REPO_ROOT / "configs" / "base_distill.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    # Wave-15 defaults strictly OFF / legacy-identical
    assert cfg["data"]["synth_occlusion_prob"] == 0.0
    assert cfg["loss"]["aux_pass1_weight"] == 0.0
    assert cfg["loss"]["aux_pass1_unc_boost"] == 2.0
    # Prior Wave-12/13/14 defaults preserved
    assert cfg["data"]["tiny_zoom_prob"] == 0.0
    assert cfg["data"]["scale_jitter_prob"] == 0.0
    assert cfg["data"]["prompt_part_drop_prob"] == 0.0
    assert cfg["data"]["temporal_stride_mix"] is False
    assert cfg["loss"]["empty_max_logit_weight"] == 0.0
    assert cfg["loss"]["boundary_loss_weight"] == 0.0
    assert cfg["loss"]["tiny_obj_loss_boost"] == 1.0
    assert cfg["train"]["init_strict"] is True
    assert cfg["train"]["freeze_backbone_frac"] == 0.0
    assert cfg["train"]["channels_last"] is False
    assert cfg["eval"]["hmm_bayes"] is False
    assert cfg["eval"]["tta_hflip"] is False


def test_wave15_optimization_report_doc_nit_fixed() -> None:
    report = (REPO_ROOT / "OPTIMIZATION_REPORT.md").read_text(encoding="utf-8")
    idx = report.find("### 9.2 ")
    assert idx != -1
    sec = report[idx : idx + 1200]
    for expected in ("(0.70, 1.65)", "256 px", "0.5%", "(0.72, 0.88)", "512 px", "64 px"):
        assert expected in sec, f"Expected exact vos_dataset constant {expected!r} in §9.2"
    for stale in ("[0.75, 1.30]", "0.015", "[0.20, 0.40]", "400 px"):
        assert stale not in sec, f"Found stale draft constant {stale!r} in §9.2"


# =============================================================================
# 2. Realistic Synthetic Mid-Clip Occlusion & Re-Entry (`vos_dataset.py`)
# =============================================================================


def test_synth_occlusion_disabled_zero_extra_rng_bit_identical(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset

    manifest, root = _make_textured_vos_dataset(tmp_path, num_videos=2, num_frames=10, hw=(96, 128))
    ds_a = VOSTrainClipDataset(
        manifest_path=manifest, data_root=root, clip_len=8, crop_hw=(96, 128),
        synth_occlusion_prob=0.0,
    )
    ds_b = VOSTrainClipDataset(
        manifest_path=manifest, data_root=root, clip_len=8, crop_hw=(96, 128),
    )

    for seed in range(10):
        random.seed(1500 + seed)
        item_a = ds_a[seed % 2]
        st_a = random.getstate()

        random.seed(1500 + seed)
        item_b = ds_b[seed % 2]
        st_b = random.getstate()

        assert torch.equal(item_a["frames"], item_b["frames"])
        assert torch.equal(item_a["masks"], item_b["masks"])
        assert torch.equal(item_a["prompt_masks"], item_b["prompt_masks"])
        assert torch.equal(item_a["has_prompt"], item_b["has_prompt"])
        assert torch.equal(item_a["valid_objects"], item_b["valid_objects"])
        assert st_a == st_b


def test_synth_occlusion_short_clip_skipped_cleanly(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset

    manifest, root = _make_textured_vos_dataset(tmp_path, num_videos=2, num_frames=8, hw=(96, 128))
    ds_short_on = VOSTrainClipDataset(
        manifest_path=manifest, data_root=root, clip_len=4, crop_hw=(96, 128),
        synth_occlusion_prob=1.0,
    )
    ds_short_off = VOSTrainClipDataset(
        manifest_path=manifest, data_root=root, clip_len=4, crop_hw=(96, 128),
        synth_occlusion_prob=0.0,
    )
    for seed in range(6):
        random.seed(1510 + seed)
        a = ds_short_on[0]
        random.seed(1510 + seed)
        b = ds_short_off[0]
        assert torch.equal(a["frames"], b["frames"])
        assert torch.equal(a["masks"], b["masks"])


def test_synth_occlusion_full_and_partial_invariants_and_reentry(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset

    manifest, root = _make_textured_vos_dataset(
        tmp_path, num_videos=2, num_frames=10, hw=(96, 128), add_void_stripe=True,
    )
    ds_clean = VOSTrainClipDataset(
        manifest_path=manifest, data_root=root, clip_len=8, crop_hw=(96, 128),
        max_stride=1, reverse_prob=0.0, synth_occlusion_prob=0.0,
    )
    ds_full = VOSTrainClipDataset(
        manifest_path=manifest, data_root=root, clip_len=8, crop_hw=(96, 128),
        max_stride=1, reverse_prob=0.0,
        synth_occlusion_prob=1.0, synth_occlusion_len_range=(1, 3),
        synth_occlusion_full_prob=1.0, synth_occlusion_cross_video_prob=0.5,
    )
    ds_partial = VOSTrainClipDataset(
        manifest_path=manifest, data_root=root, clip_len=8, crop_hw=(96, 128),
        max_stride=1, reverse_prob=0.0,
        synth_occlusion_prob=1.0, synth_occlusion_len_range=(1, 3),
        synth_occlusion_full_prob=0.0, synth_occlusion_cross_video_prob=0.5,
    )

    saw_full_reentry = 0
    saw_partial_occ = 0
    saw_void_preserved = 0
    mean_rgb = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std_rgb = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    for seed in range(12):
        random.seed(1520 + seed)
        item_c = ds_clean[0]
        random.seed(1520 + seed)
        item_f = ds_full[0]

        # 1. t=0 and t=1 strictly untouched!
        assert torch.equal(item_f["frames"][:2], item_c["frames"][:2])
        assert torch.equal(item_f["masks"][:2] == 255, item_c["masks"][:2] == 255)
        # Void-255 preserved bit-identically on ALL frames (even where occluder ellipse overlaps void!)
        assert torch.equal(item_f["masks"] == 255, item_c["masks"] == 255)
        if (item_c["masks"] == 255).any():
            saw_void_preserved += 1

        # 2. Check occluded object slot has: visible at t=0,1 -> 1..3 consecutive 0-px frames in t=2..6 -> re-entry!
        masks_f = item_f["masks"]
        frames_uint8 = ((item_f["frames"] * std_rgb + mean_rgb) * 255.0).clamp(0, 255)
        found_slot = False
        for slot in range(3):
            if not item_f["valid_objects"][slot]:
                continue
            areas = [(masks_f[t] == (slot + 1)).sum().item() for t in range(8)]
            zeros_mid = [t for t in range(2, 7) if areas[t] == 0]
            if areas[0] > 0 and areas[1] > 0 and 1 <= len(zeros_mid) <= 3:
                # Must be consecutive and followed by genuine late re-entry!
                assert zeros_mid == list(range(zeros_mid[0], zeros_mid[-1] + 1))
                assert any(areas[t] >= 8 for t in range(zeros_mid[-1] + 1, 8))
                # Occluded pixels RGB must NOT be naive black box (0,0,0)!
                for t_occ in zeros_mid:
                    changed = (item_f["frames"][t_occ] - item_c["frames"][t_occ]).abs().sum(dim=0) > 1e-4
                    assert changed.any(), "Full occlusion must modify RGB on occluded frames!"
                    pasted_rgb = frames_uint8[t_occ][:, changed]  # [3, N]
                    assert float(pasted_rgb.mean()) > 15.0, "Occluder patch looks like a black box!"
                    assert float(pasted_rgb.std()) > 1.0, "Occluder patch should have real image texture!"
                found_slot = True
                break
        if found_slot:
            saw_full_reentry += 1

        # 3. Partial occlusion check
        random.seed(1520 + seed)
        item_p = ds_partial[0]
        assert torch.equal(item_p["frames"][:2], item_c["frames"][:2])
        assert torch.equal(item_p["masks"] == 255, item_c["masks"] == 255)
        diff_mid = (item_p["frames"][2:7] - item_c["frames"][2:7]).abs().sum(dim=(1, 2, 3))
        if (diff_mid > 1e-2).any():
            saw_partial_occ += 1

    assert saw_full_reentry >= 10, f"Expected full occlusion + re-entry on nearly all clips, got {saw_full_reentry}/12"
    assert saw_partial_occ >= 10, f"Expected partial occlusion on nearly all clips, got {saw_partial_occ}/12"
    assert saw_void_preserved >= 8, f"Expected void-255 overlap preservation checks, got {saw_void_preserved}/12"


def test_synth_occlusion_same_clip_and_cross_video_sources(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset

    manifest2, root2 = _make_textured_vos_dataset(tmp_path / "two", num_videos=2, num_frames=10, hw=(96, 128))
    manifest1, root1 = _make_textured_vos_dataset(tmp_path / "one", num_videos=1, num_frames=10, hw=(96, 128))

    # Cross-video, same-clip, and single-video fallback all succeed cleanly
    for label, mf, rt, cv_prob in (
        ("cross_video", manifest2, root2, 1.0),
        ("same_clip", manifest2, root2, 0.0),
        ("single_video_fallback", manifest1, root1, 1.0),
    ):
        ds = VOSTrainClipDataset(
            manifest_path=mf, data_root=rt, clip_len=8, crop_hw=(96, 128),
            max_stride=1, reverse_prob=0.0,
            synth_occlusion_prob=1.0, synth_occlusion_full_prob=1.0,
            synth_occlusion_cross_video_prob=cv_prob,
        )
        random.seed(1533)
        item = ds[0]
        assert torch.isfinite(item["frames"]).all(), f"{label}: non-finite frames"
        assert item["has_prompt"][0, 0].item() is True, f"{label}: frame-0 prompt corrupted"
        areas = [(item["masks"][t] == 1).sum().item() for t in range(8)]
        assert any(a == 0 for a in areas[2:7]), f"{label}: expected mid-clip occlusion, got areas={areas}"
        last_zero = max(t for t in range(2, 7) if areas[t] == 0)
        assert any(areas[t] >= 8 for t in range(last_zero + 1, 8)), f"{label}: missing late re-entry"


def test_synth_occlusion_real_train_distill_v2_clips_audit() -> None:
    from src.data.vos_dataset import VOSTrainClipDataset

    mf = Path("/home/catid/distill_vos_env/data/manifests/train_distill_v2_clips.json")
    if not mf.is_file():
        pytest.skip("train_distill_v2_clips.json not present")

    ds = VOSTrainClipDataset(
        manifest_path=mf,
        data_root="/home/catid/edge_video_env/data",
        clip_len=8,
        crop_hw=(384, 640),
        max_objects=3,
        synth_occlusion_prob=1.0,
        synth_occlusion_full_prob=0.65,
        synth_occlusion_cross_video_prob=0.50,
    )
    random.seed(1542)
    np.random.seed(1542)
    stride = max(len(ds) // 24, 1)
    n_checked = 0
    n_with_mid_empty = 0
    t0 = time.perf_counter()
    for i in range(24):
        item = ds[(i * stride) % len(ds)]
        assert item["frames"].shape == (8, 3, 384, 640)
        assert torch.isfinite(item["frames"]).all()
        assert item["masks"].shape == (8, 384, 640)
        assert item["valid_objects"].any()
        # Verify prompt-frame alignment: every prompted pixel is non-void and matches target slot!
        for slot in range(3):
            if not item["valid_objects"][slot]:
                continue
            pts = torch.nonzero(item["has_prompt"][:, slot], as_tuple=False).flatten().tolist()
            assert len(pts) == 1
            pt = pts[0]
            pm = item["prompt_masks"][pt, slot] > 0.5
            if pm.any():
                assert (item["masks"][pt][pm] == (slot + 1)).all()
            areas = [(item["masks"][t] == (slot + 1)).sum().item() for t in range(8)]
            if pt <= 1 and any(a == 0 for a in areas[2:7]) and any(a > 0 for a in areas[3:]):
                n_with_mid_empty += 1
        n_checked += 1
    dt = time.perf_counter() - t0
    assert n_checked == 24
    assert n_with_mid_empty >= 4, f"Expected real clips with full mid-clip occlusion + re-entry, got {n_with_mid_empty}"
    assert dt < 60.0, f"Real-data audit unexpectedly slow: {dt:.2f}s"


# =============================================================================
# 3. Pass-1 Coarse-Mask & Margin Uncertainty Auxiliary Loss (`distill_loss.py`)
# =============================================================================


def test_aux_pass1_disabled_bit_exact_wave14_parity_and_ddp_zero_touch() -> None:
    from src.losses.distill_loss import HardVOSLoss

    g = torch.Generator().manual_seed(1550)
    b, t, k, h, w = 2, 4, 2, 32, 32
    obj_logits = torch.randn((b, t, k, h, w), generator=g, requires_grad=True)
    aux8 = torch.randn((b, t, k, h // 8, w // 8), generator=g, requires_grad=True)
    coarse = torch.randn((b, t, k, h // 4, w // 4), generator=g, requires_grad=True)
    unc = torch.randn((b, t, 1, h // 4, w // 4), generator=g, requires_grad=True)
    targets = torch.zeros((b, t, h, w), dtype=torch.long)
    targets[:, :, 4:14, 4:14] = 1
    targets[:, :, 16:28, 16:28] = 2
    hp = torch.zeros((b, t, k), dtype=torch.bool)
    hp[:, 0, :] = True
    vo = torch.ones((b, k), dtype=torch.bool)

    loss_fn = HardVOSLoss(aux_pass1_weight=0.0)
    res_base = loss_fn({"obj_logits": obj_logits, "aux_logits_8": aux8}, targets, hp, vo)
    res_with_opt = loss_fn(
        {"obj_logits": obj_logits, "aux_logits_8": aux8, "coarse_logits": coarse, "unc_logits": unc},
        targets, hp, vo,
    )
    assert float((res_base["loss"] - res_with_opt["loss"]).abs().item()) == 0.0
    assert float(res_with_opt["loss_aux_pass1"].item()) == 0.0
    assert float(res_with_opt["loss_unc"].item()) == 0.0

    # Zero-touch DDP static_graph safety: optional heads get exact 0.0 finite grad (NOT None!)
    res_with_opt["loss"].backward()
    assert coarse.grad is not None and torch.equal(coarse.grad, torch.zeros_like(coarse))
    assert unc.grad is not None and torch.equal(unc.grad, torch.zeros_like(unc))


def test_aux_pass1_coarse_logits_and_aux8_fallback_zero_leakage() -> None:
    from src.losses.distill_loss import HardVOSLoss

    g = torch.Generator().manual_seed(1555)
    b, t, k, h, w = 2, 5, 2, 32, 32
    targets = torch.zeros((b, t, h, w), dtype=torch.long)
    targets[:, :, 4:14, 4:14] = 1
    targets[:, 2:, 18:28, 18:28] = 2
    targets[:, :, 0:4, :] = 255  # void stripe
    hp = torch.zeros((b, t, k), dtype=torch.bool)
    hp[:, 0, 0] = True
    hp[:, 2, 1] = True  # mid-video prompt entry for object 2!
    vo = torch.ones((b, k), dtype=torch.bool)

    loss_fn = HardVOSLoss(aux_pass1_weight=0.40, aux_pass1_unc_boost=2.0)

    for mode in ("coarse_obj", "coarse_mc", "aux8_fallback"):
        obj_l = torch.randn((b, t, k, h, w), generator=g, requires_grad=True)
        aux8 = torch.randn((b, t, k, h // 8, w // 8), generator=g, requires_grad=True)
        outs = {"obj_logits": obj_l, "aux_logits_8": aux8}
        if mode == "coarse_obj":
            c_l = torch.randn((b, t, k, h // 4, w // 4), generator=g, requires_grad=True)
            outs["coarse_logits"] = c_l
        elif mode == "coarse_mc":
            c_l = torch.randn((b, t, k + 1, h // 4, w // 4), generator=g, requires_grad=True)
            outs["coarse_logits"] = c_l
        else:
            c_l = aux8

        res = loss_fn(outs, targets, hp, vo)
        assert torch.isfinite(res["loss"]) and float(res["loss_aux_pass1"]) > 0.0
        res["loss"].backward()

        # Zero prompt leakage on t=0 (all slots) AND mid-video prompt slot 1 at t=2!
        assert float(obj_l.grad[:, 0].abs().max()) == 0.0, f"{mode}: t=0 grad leak on obj_logits"
        assert float(obj_l.grad[:, 2, 1].abs().max()) == 0.0, f"{mode}: mid-entry prompt grad leak"
        assert float(obj_l.grad[:, :, :, 0:4, :].abs().max()) == 0.0, f"{mode}: void-255 grad leak"
        assert float(c_l.grad[:, 0].abs().max()) == 0.0, f"{mode}: t=0 grad leak on pass1 logits"
        if mode != "coarse_mc":
            assert float(c_l.grad[:, 2, 1].abs().max()) == 0.0, f"{mode}: mid-entry prompt leak on pass1"
        else:
            assert float(c_l.grad[:, 2, 2].abs().max()) == 0.0, f"{mode}: mid-entry prompt leak on coarse_mc"
        # Supervised frames have genuine non-zero grad
        assert float(c_l.grad[:, 3:].abs().max()) > 0.0, f"{mode}: expected non-zero pass1 grad on t>=3"


def test_aux_pass1_tiny_object_rescue_no_erasure() -> None:
    from src.losses.distill_loss import HardVOSLoss, _downsample_gt_tiny_safe

    # Tiny 2x2 px object on 64x64 (at s=8 -> 4/64 = 0.0625 < 0.25 -> naive avg_pool erases it!)
    n_sup, k, h, w = 2, 2, 64, 64
    target_bin = torch.zeros((n_sup, k, h, w), dtype=torch.float32)
    target_bin[0, 0, 10:12, 10:12] = 1.0  # tiny 2x2 object visible on frame 0
    # object 1 on frame 0 and both objects on frame 1 are strictly absent!
    vp_f = torch.ones((n_sup, 1, h, w), dtype=torch.float32)
    is_vis = torch.tensor([[True, False], [False, False]])

    for sz in ((16, 16), (8, 8)):
        tce, ybin, vpc = _downsample_gt_tiny_safe(target_bin, vp_f, is_vis, sz)
        assert float(ybin[0, 0].sum()) >= 1.0, f"Tiny 2x2 object erased at {sz}!"
        assert int((tce[0] == 1).sum()) >= 1
        assert float(ybin[0, 1].sum()) == 0.0 and float(ybin[1].sum()) == 0.0

    # End-to-end HardVOSLoss produces non-zero gradient on tiny 2x2 target via s=8 coarse head
    targets = torch.zeros((1, 2, h, w), dtype=torch.long)
    targets[0, :, 10:12, 10:12] = 1
    hp = torch.tensor([[[True], [False]]])
    vo = torch.ones((1, 1), dtype=torch.bool)
    obj_l = torch.zeros((1, 2, 1, h, w), requires_grad=True)
    coarse_8 = torch.zeros((1, 2, 1, 8, 8), requires_grad=True)
    loss_fn = HardVOSLoss(ce_weight=0.0, dice_weight=0.0, bce_weight=0.0, aux_weight=0.0, aux_pass1_weight=1.0, aux_pass1_unc_boost=0.0)
    res = loss_fn({"obj_logits": obj_l, "coarse_logits": coarse_8}, targets, hp, vo)
    res["loss"].backward()
    assert float(coarse_8.grad[0, 1, 0, 1, 1].abs()) > 0.0


def test_aux_pass1_uncertainty_focus_and_explicit_unc_logits_absent_guard() -> None:
    from src.losses.distill_loss import HardVOSLoss

    b, t, k, h, w = 1, 3, 2, 32, 32
    targets = torch.zeros((b, t, h, w), dtype=torch.long)
    targets[:, :, 4:28, 4:28] = 1
    hp = torch.zeros((b, t, k), dtype=torch.bool)
    hp[:, 0, :] = True
    vo = torch.ones((b, k), dtype=torch.bool)

    # Left half of object: Pass-1 is maximally uncertain (coarse=0.0 -> p=[0.5, 0.5] -> u1=1.0)
    # Right half of object: Pass-1 is super confident (coarse=+8.0 -> p~1.0 -> u1~0.0)
    coarse = torch.full((b, t, k, h // 4, w // 4), -8.0)
    coarse[:, :, 0, :, :4] = 0.0
    coarse[:, :, 0, :, 4:] = 8.0

    obj_l = torch.zeros((b, t, k, h, w), requires_grad=True)
    loss_fn = HardVOSLoss(ce_weight=0.0, dice_weight=0.0, bce_weight=0.0, aux_weight=0.0, aux_pass1_weight=1.0, aux_pass1_unc_boost=4.0)
    res = loss_fn({"obj_logits": obj_l, "coarse_logits": coarse}, targets, hp, vo)
    res["loss"].backward()
    grad_left = float(obj_l.grad[0, 1, 0, 8:24, 6:14].abs().mean())
    grad_right = float(obj_l.grad[0, 1, 0, 8:24, 18:26].abs().mean())
    assert grad_left > 2.5 * grad_right, f"Expected higher grad on uncertain pixels: left={grad_left} vs right={grad_right}"

    # Explicit `unc_logits` absent-frame guard (Gen-7 #537): 100% absent target -> exact 0.0 loss_unc & grad!
    for unc_c in (1, k):
        targets_abs = torch.zeros((b, t, h, w), dtype=torch.long)
        targets_abs[:, 0, 4:12, 4:12] = 1  # visible only at t=0 prompt; absent at t=1,2!
        unc_l = torch.zeros((b, t, unc_c, h // 4, w // 4), requires_grad=True)
        obj_a = torch.zeros((b, t, k, h, w), requires_grad=True)
        res_abs = loss_fn({"obj_logits": obj_a, "coarse_logits": coarse, "unc_logits": unc_l}, targets_abs, hp, vo)
        assert float(res_abs["loss_unc"].item()) == 0.0
        res_abs["loss"].backward()
        assert float(unc_l.grad.abs().max()) == 0.0

        # Visible frame with Pass-1 error -> positive finite loss_unc and non-zero grad!
        unc_v = torch.zeros((b, t, unc_c, h // 4, w // 4), requires_grad=True)
        obj_v = torch.zeros((b, t, k, h, w), requires_grad=True)
        res_vis = loss_fn({"obj_logits": obj_v, "coarse_logits": coarse, "unc_logits": unc_v}, targets, hp, vo)
        assert float(res_vis["loss_unc"].item()) > 0.0
        res_vis["loss"].backward()
        assert float(unc_v.grad[:, 1:].abs().max()) > 0.0
        assert float(unc_v.grad[:, 0].abs().max()) == 0.0


# =============================================================================
# 4. Stage-2 High-Res (`448x768`) Real SAM-2.1 Teacher-Anchored Distillation
# =============================================================================


def test_stage2_448x768_teacher_anchored_real_sam21_cpu() -> None:
    from src.losses.distill_loss import DistillVOSLoss, FeatureProjectorBank, ScaleFeatureProjector
    from src.teacher.teacher_wrapper import Sam2VideoTeacher

    hf_home = Path("/home/catid/distill_vos_env/cache/hf")
    if not hf_home.is_dir():
        pytest.skip("HF cache not available")

    teacher = Sam2VideoTeacher(
        model_id="facebook/sam2.1-hiera-large",
        device="cpu",
        dtype=torch.bfloat16,
        teacher_hw=(448, 768),
        local_files_only=True,
        cache_dir=str(hf_home),
        return_high_res_s8=True,
    )
    assert teacher._effective_vision_chunk_size(448, 768) == 32

    frames = torch.randn((1, 2, 3, 448, 768), dtype=torch.float32)
    t_out = teacher.extract_features(frames, return_high_res_s8=True)
    assert t_out["feat_4"].shape == (1, 2, 256, 112, 192)
    assert t_out["feat_8"].shape == (1, 2, 256, 56, 96)
    assert t_out["feat_16"].shape == (1, 2, 256, 28, 48)
    assert t_out["high_res_s8"].shape == (1, 2, 64, 56, 96)
    for k_t, v_t in t_out.items():
        assert torch.isfinite(v_t).all(), f"Non-finite SAM-2.1 448x768 {k_t}"

    # Verify teacher_hw=None auto-matches (448, 768) bit-identically
    teacher.teacher_hw = None
    t_out_auto = teacher.extract_features(frames, return_high_res_s8=True)
    for k_t in t_out:
        assert torch.equal(t_out[k_t], t_out_auto[k_t])

    # Pair with FeatureProjectorBank + s8 projector + DistillVOSLoss (SpatialAffinity 28x48 + aux_pass1)
    proj_bank = FeatureProjectorBank(
        student_dims={"feat_4": 128, "feat_8": 256, "feat_16": 256},
        teacher_dims={"feat_4": 256, "feat_8": 256, "feat_16": 256},
    )
    s8_proj = ScaleFeatureProjector(256, 64, proj_norm="ln", proj_type="conv1x1")
    criterion = DistillVOSLoss(
        gt_weight=1.5,
        feat_weight=1.5,
        logit_weight=0.0,
        affinity_weight=0.25,
        teacher_s8_weight=0.5,
        aux_pass1_weight=0.30,
        teacher_stop_frac=0.50,
    )

    # Mock student outputs at exact 448x768 strides (1/4, 1/8, 1/16)
    s_f4 = torch.randn((1, 2, 128, 112, 192), requires_grad=True)
    s_f8 = torch.randn((1, 2, 256, 56, 96), requires_grad=True)
    s_f16 = torch.randn((1, 2, 256, 28, 48), requires_grad=True)
    s_obj = torch.randn((1, 2, 2, 448, 768), requires_grad=True)
    s_coarse = torch.randn((1, 2, 2, 112, 192), requires_grad=True)
    s_out = {
        "feat_4": s_f4, "feat_8": s_f8, "feat_16": s_f16,
        "obj_logits": s_obj, "coarse_logits": s_coarse,
    }
    proj_out = proj_bank({"feat_4": s_f4, "feat_8": s_f8, "feat_16": s_f16})
    proj_out["high_res_s8"] = s8_proj(s_f8.reshape(2, 256, 56, 96)).reshape(1, 2, 64, 56, 96)

    targets = torch.zeros((1, 2, 448, 768), dtype=torch.long)
    targets[:, :, 80:200, 120:300] = 1
    hp = torch.tensor([[[True, False], [False, False]]])
    vo = torch.tensor([[True, False]])

    # Progress 0.25 -> Teacher ON
    ld_on = criterion(
        student_outputs=s_out, target_masks=targets, has_prompt=hp, valid_objects=vo,
        teacher_outputs=t_out, projected_student_feats=proj_out, step=1, progress=0.25,
    )
    assert torch.isfinite(ld_on["loss"])
    assert float(ld_on["loss_feat"]) > 0.0 and float(ld_on["loss_s8_feat"]) > 0.0
    assert float(ld_on["loss_affinity"]) > 0.0 and float(ld_on["loss_aux_pass1"]) > 0.0
    ld_on["loss"].backward()
    for t_in in (s_f4, s_f8, s_f16, s_obj, s_coarse):
        assert t_in.grad is not None and torch.isfinite(t_in.grad).all() and float(t_in.grad.abs().max()) > 0.0

    # Progress 0.60 >= teacher_stop_frac -> Teacher cleanly OFF
    ld_off = criterion(
        student_outputs={k: v.detach() for k, v in s_out.items()},
        target_masks=targets, has_prompt=hp, valid_objects=vo,
        teacher_outputs=None, projected_student_feats=None, step=2, progress=0.60,
    )
    assert float(ld_off["loss_feat"]) == 0.0 and float(ld_off["loss_affinity"]) == 0.0
    assert float(ld_off["loss_s8_feat"]) == 0.0 and float(ld_off["loss_gt"]) > 0.0


# =============================================================================
# 5. End-to-End CPU `src.train_distill` Subprocess Smoke & Invalid Args
# =============================================================================


def test_train_distill_cli_e2e_cpu_wave15_flags(tmp_path: Path) -> None:
    manifest, root = _make_textured_vos_dataset(
        tmp_path / "data", num_videos=2, num_frames=10, hw=(64, 96), add_void_stripe=True,
    )
    base_cfg = {
        "data": {
            "data_root": str(root),
            "train_manifest": str(manifest),
            "clip_len": 6,
            "stage1_clip_len": 6,
            "crop_h": 64,
            "crop_w": 64,
            "max_objects": 2,
            "max_stride": 1,
            "reverse_prob": 0.0,
            "num_workers": 0,
        },
        "model": {"arch": "toy_video_vos"},
        "teacher": {"enabled": True, "model_id": "mock", "compile_mode": "none", "features_only": True},
        "loss": {"gt_weight": 1.0, "feat_weight": 0.5, "logit_weight": 0.0, "affinity_weight": 0.0, "teacher_stop_frac": 0.5},
        "ema": {"enabled": True, "variants": [{"name": "power_s03", "mode": "power", "sigma_rel": 0.03}]},
        "train": {
            "seed": 42,
            "time_budget_sec": 0,
            "total_steps": 4,
            "batch_size": 1,
            "grad_accum": 1,
            "lr": 1e-3,
            "bf16": False,
            "compile_mode": "none",
            "log_every": 1,
            "val_every": 0,
            "save_every": 0,
        },
        "eval": {
            "val_davis_manifest": str(manifest),
            "val_davis_data_root": str(root),
            "max_short_side": 64,
            "max_long_side": 96,
            "window_size": 4,
        },
    }
    cfg_p = tmp_path / "smoke_w15.yaml"
    cfg_p.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["DISTILL_VOS_ENV_ROOT"] = "/home/catid/distill_vos_env"
    env["PYTHONPATH"] = f"{REPO_ROOT}:/home/catid/multidim:/home/catid/multidim/nvSubquadratic"
    env["TMPDIR"] = "/home/catid/distill_vos_env/tmp"

    run_dir = tmp_path / "run_w15"
    cmd = [
        sys.executable, "-m", "src.train_distill",
        "--config", str(cfg_p), "--run-dir", str(run_dir),
        "--img-size", "64", "96",
        "--teacher-hw", "64", "96",
        "--synth-occlusion-prob", "0.75",
        "--aux-pass1-weight", "0.30",
        "--aux-pass1-unc-boost", "2.0",
        "--optimizer", "muon", "--lr-schedule", "wsd",
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"Wave-15 smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["nan_skips"] == 0 and summary["steps_completed"] == 4
    assert summary["crop_hw"] == [64, 96]
    assert summary["teacher_hw"] == [64, 96]
    assert summary["synth_occlusion_prob"] == 0.75
    assert summary["aux_pass1_weight"] == 0.3
    assert summary["aux_pass1_unc_boost"] == 2.0

    rows = [json.loads(ln) for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 4
    assert all("loss_aux_pass1" in r and np.isfinite(r["loss_aux_pass1"]) and r["loss_aux_pass1"] > 0.0 for r in rows)


def test_wave15_adversarial_invalid_args(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset
    from src.losses.distill_loss import HardVOSLoss

    manifest, root = _make_textured_vos_dataset(tmp_path, num_videos=1, num_frames=8, hw=(64, 64))
    with pytest.raises(ValueError):
        VOSTrainClipDataset(manifest, root, synth_occlusion_prob=-0.1)
    with pytest.raises(ValueError):
        VOSTrainClipDataset(manifest, root, synth_occlusion_prob=1.2)
    with pytest.raises(ValueError):
        VOSTrainClipDataset(manifest, root, synth_occlusion_len_range=(0, 2))
    with pytest.raises(ValueError):
        VOSTrainClipDataset(manifest, root, synth_occlusion_len_range=(3, 1))
    with pytest.raises(ValueError):
        VOSTrainClipDataset(manifest, root, synth_occlusion_full_prob=1.5)
    with pytest.raises(ValueError):
        VOSTrainClipDataset(manifest, root, synth_occlusion_cross_video_prob=-0.2)
    with pytest.raises(ValueError):
        HardVOSLoss(aux_pass1_weight=-0.1)
    with pytest.raises(ValueError):
        HardVOSLoss(aux_pass1_unc_boost=-0.5)


def test_wave15_cuda_aux_pass1_and_sam21_448x768() -> None:
    """When CUDA is available, verify BF16 GPU HardVOSLoss(aux_pass1) & real SAM-2.1 448x768 features_only."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from src.losses.distill_loss import HardVOSLoss
    from src.teacher.teacher_wrapper import Sam2VideoTeacher

    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(1599)
    b, t, k, h, w = 2, 4, 2, 64, 96
    obj_l = torch.randn((b, t, k, h, w), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
    coarse_l = torch.randn((b, t, k, h // 4, w // 4), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
    unc_l = torch.randn((b, t, 1, h // 4, w // 4), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.zeros((b, t, h, w), dtype=torch.long, device=dev)
    targets[:, :, 12:36, 16:48] = 1
    targets[:, :, 40:56, 56:80] = 2
    targets[:, :, 0:4, :] = 255
    hp = torch.zeros((b, t, k), dtype=torch.bool, device=dev)
    hp[:, 0, :] = True
    vo = torch.ones((b, k), dtype=torch.bool, device=dev)

    loss_fn = HardVOSLoss(aux_pass1_weight=0.25, aux_pass1_unc_boost=2.0).to(dev)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res = loss_fn({"obj_logits": obj_l, "coarse_logits": coarse_l, "unc_logits": unc_l}, targets, hp, vo)
    assert res["loss"].dtype == torch.float32 and torch.isfinite(res["loss"])
    assert float(res["loss_aux_pass1"]) > 0.0 and float(res["loss_unc"]) > 0.0
    res["loss"].backward()
    for t_in in (obj_l, coarse_l, unc_l):
        assert t_in.grad is not None and torch.isfinite(t_in.grad).all()
        assert float(t_in.grad[:, 0].abs().max()) == 0.0
        assert float(t_in.grad[:, 1:].abs().max()) > 0.0

    # Real SAM-2.1 Hiera-Large on CUDA BF16 @ 448x768 (`28x48` s16 grid)
    hf_home = Path("/home/catid/distill_vos_env/cache/hf")
    if hf_home.is_dir():
        teacher = Sam2VideoTeacher(
            model_id="facebook/sam2.1-hiera-large",
            device=dev,
            dtype=torch.bfloat16,
            teacher_hw=(448, 768),
            local_files_only=True,
            cache_dir=str(hf_home),
            return_high_res_s8=True,
        )
        x = torch.randn((2, 4, 3, 448, 768), device=dev, dtype=torch.bfloat16)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tout = teacher.extract_features(x, return_high_res_s8=True)
        assert tout["feat_4"].shape == (2, 4, 256, 112, 192)
        assert tout["feat_8"].shape == (2, 4, 256, 56, 96)
        assert tout["feat_16"].shape == (2, 4, 256, 28, 48)
        assert tout["high_res_s8"].shape == (2, 4, 64, 56, 96)
        for v in tout.values():
            assert torch.isfinite(v).all()
        del teacher, tout, x
        torch.cuda.empty_cache()

