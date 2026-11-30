"""CPU-fast Wave-20 unit & E2E tests for MOSE-targeting augmentation, teacher tapering & Tversky-Dice.

Covers:
1. Identical-Lookalike Distractor Copy-Paste (`VOSTrainClipDataset.lookalike_paste_prob`):
   - Exact bit-for-bit legacy parity & zero extra RNG calls when `prob == 0.0`.
   - Horizontally-flipped, laterally-shifted clone painted strictly onto pure BG (`mask == 0`),
     persisting cleanly even on occluded target frames, while NEVER mutating ANY foreground
     object pixel, DAVIS void-255 pixel, `raw_masks`, or `t=0` prompts.
2. Smooth Cosine Teacher Weight Tapering (`DistillVOSLoss` `teacher_decay_mode='cosine'`,
   `teacher_taper_start`):
   - Exact bit-for-bit parity when `teacher_decay_mode == 'step'`.
   - Flat `1.0` on `[0, taper_start]`, smooth C1 cosine `1.0 -> 0.0` over `(taper_start, stop)`,
     exact `0.0` at & after `teacher_stop_frac`, leaving `w_gt` untouched.
3. Recall-Balanced Gentle Tversky-Dice (`SoftDiceLoss` / `HardVOSLoss` / `DistillVOSLoss`
   `tversky_beta`):
   - Exact bit-for-bit standard Dice parity at `beta == 0.50`.
   - Strict FN > FP penalty asymmetry for `beta > 0.50`, exact `[0, 1]` bounds, void-255 guard,
     and clean composition with Wave-19 Online Hard-Frame Mining.
4. Exact Wave-19 backward-compatible defaults in `base_distill.yaml` & real CPU E2E
   `python -m src.train_distill` subprocess verification.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import pytest
import torch

from src.data.vos_dataset import VOSTrainClipDataset
from src.losses.distill_loss import DistillVOSLoss, HardVOSLoss, SoftDiceLoss
from src.train_distill import _load_yaml_with_base, build_student_model

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_distinct_color_vos_manifest(
    root: Path,
    *,
    num_videos: int = 2,
    num_frames: int = 6,
    hw: tuple[int, int] = (64, 96),
) -> Path:
    """Create a synthetic `edge_vos_v1` clip with asymmetric target colors, BG, occluded frame, & void-255."""
    h, w = hw
    videos: List[Dict[str, Any]] = []
    for vi in range(num_videos):
        uid = f"w20_vid_{vi:02d}"
        img_dir = root / "images" / uid
        msk_dir = root / "masks" / uid
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)
        frames_meta = []
        for fi in range(num_frames):
            rgb = np.full((h, w, 3), 100, dtype=np.uint8)
            msk = np.zeros((h, w), dtype=np.uint8)
            present: List[int] = []
            # Object 1: asymmetric red/yellow box on left-ish side (absent on frame 3 to test carry!)
            if fi != 3:
                x0 = 10 + fi * 2
                msk[14:32, x0 : x0 + 16] = 1
                rgb[14:32, x0 : x0 + 8] = (230, 30, 30)
                rgb[14:32, x0 + 8 : x0 + 16] = (230, 210, 30)
                present.append(1)
            # Object 2: green box near bottom-right
            if fi >= 1:
                msk[40:56, 68:86] = 2
                rgb[40:56, 68:86] = (30, 220, 40)
                present.append(2)
            # Void-255 top & bottom borders (blue)
            msk[0:4, :] = 255
            msk[h - 4 : h, :] = 255
            rgb[0:4, :] = (20, 30, 220)
            rgb[h - 4 : h, :] = (20, 30, 220)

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
                "dataset": "davis17",
                "height": h,
                "width": w,
                "num_frames": num_frames,
                "object_ids": [1, 2],
                "object_first_frame_idx": {"1": 0, "2": 1},
                "frames": frames_meta,
            }
        )
    manifest = {
        "schema_version": "edge_vos_v1",
        "split": "train",
        "data_root": str(root),
        "recommended_dataset_weights": {"davis17": 1},
        "videos": videos,
    }
    manifest_path = root / "w20_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


def test_lookalike_paste_zero_prob_bit_exact_parity(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    manifest = _make_distinct_color_vos_manifest(data_root, num_videos=2, num_frames=6, hw=(64, 96))

    ds_def = VOSTrainClipDataset(
        manifest_path=manifest, data_root=data_root, clip_len=4, crop_hw=(64, 96), seed=77, verify_roots=False
    )
    ds_zero = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=4,
        crop_hw=(64, 96),
        seed=77,
        lookalike_paste_prob=0.0,
        verify_roots=False,
    )
    for idx in range(2):
        random.seed(77 + idx)
        s0 = ds_def[idx]
        random.seed(77 + idx)
        s1 = ds_zero[idx]
        assert torch.equal(s0["frames"], s1["frames"])
        assert torch.equal(s0["masks"], s1["masks"])
        assert torch.equal(s0["prompt_masks"], s1["prompt_masks"])
        assert torch.equal(s0["has_prompt"], s1["has_prompt"])
        assert torch.equal(s0["valid_objects"], s1["valid_objects"])


def test_lookalike_paste_invariants_bg_only_void_and_prompt_preserved(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    manifest = _make_distinct_color_vos_manifest(data_root, num_videos=2, num_frames=6, hw=(64, 96))

    ds_on = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=6,
        crop_hw=(64, 96),
        seed=99,
        lookalike_paste_prob=1.0,
        verify_roots=False,
    )
    ds_off = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=data_root,
        clip_len=6,
        crop_hw=(64, 96),
        seed=99,
        lookalike_paste_prob=0.0,
        verify_roots=False,
    )

    # 1. Direct unit audit on raw uint8 RGBs + masks with occluded frame t=3 & void borders
    t_len, h, w = 6, 64, 96
    raw_rgbs: List[np.ndarray] = []
    raw_masks = np.zeros((t_len, h, w), dtype=np.uint8)
    for ti in range(t_len):
        rgb = np.full((h, w, 3), 100, dtype=np.uint8)
        if ti != 3:
            raw_masks[ti, 14:32, 10:26] = 1
            rgb[14:32, 10:18] = (230, 30, 30)
            rgb[14:32, 18:26] = (230, 210, 30)
        raw_masks[ti, 40:56, 68:86] = 2
        rgb[40:56, 68:86] = (30, 220, 40)
        raw_masks[ti, 0:4, :] = 255
        raw_masks[ti, h - 4 : h, :] = 255
        rgb[0:4, :] = (20, 30, 220)
        rgb[h - 4 : h, :] = (20, 30, 220)
        raw_rgbs.append(rgb)

    raw_masks_before = raw_masks.copy()
    pasted_rgbs, pasted_prio = ds_on._apply_lookalike_distractor_paste(
        cropped_rgbs_np=raw_rgbs,
        raw_masks=raw_masks,
        priority_oid=1,
        rng=random.Random(1234),
    )
    assert pasted_prio == 1
    # When priority_oid is None, cloned object must be returned as priority_oid so it is tracked
    _, auto_prio = ds_on._apply_lookalike_distractor_paste(
        cropped_rgbs_np=raw_rgbs,
        raw_masks=raw_masks,
        priority_oid=None,
        rng=random.Random(1234),
    )
    assert auto_prio in (1, 2)

    # Masks must be 100% unmodified!
    assert np.array_equal(raw_masks, raw_masks_before)

    changed_bg_total = 0
    for ti in range(t_len):
        diff = np.any(pasted_rgbs[ti] != raw_rgbs[ti], axis=-1)
        fg_mask = (raw_masks[ti] > 0) & (raw_masks[ti] < 255)
        void_mask = raw_masks[ti] == 255
        bg_mask = raw_masks[ti] == 0
        assert not np.any(diff & fg_mask), f"Frame {ti}: lookalike paste overwrote real foreground!"
        assert not np.any(diff & void_mask), f"Frame {ti}: lookalike paste overwrote void-255 pixels!"
        changed_bg_t = int(np.count_nonzero(diff & bg_mask))
        assert changed_bg_t >= 16, f"Frame {ti} (incl occluded t=3) should carry lookalike onto BG, got {changed_bg_t}"
        changed_bg_total += changed_bg_t
    assert changed_bg_total >= 6 * 16

    # 2. Full __getitem__ parity: prompt_masks, masks, has_prompt, valid_objects identical!
    random.seed(2026)
    item_off = ds_off[0]
    random.seed(2026)
    item_on = ds_on[0]
    assert torch.equal(item_off["masks"], item_on["masks"])
    assert torch.equal(item_off["prompt_masks"], item_on["prompt_masks"])
    assert torch.equal(item_off["has_prompt"], item_on["has_prompt"])
    assert torch.equal(item_off["valid_objects"], item_on["valid_objects"])
    # RGB must differ strictly on BG pixels (masks == 0), never on FG or void-255
    frame_diff = (item_off["frames"] - item_on["frames"]).abs().max(dim=1).values > 1e-6  # [T, H, W]
    assert frame_diff.any(), "Expected lookalike_paste_prob=1.0 to paint distractor pixels in __getitem__"
    assert not (frame_diff & (item_off["masks"] != 0)).any(), (
        "lookalike_paste_prob must NEVER touch foreground or void-255 pixels!"
    )

    # 3. Giant object (>35% frame area) safe no-op & validation guards
    giant_masks = np.zeros((2, h, w), dtype=np.uint8)
    giant_masks[:, 4 : h - 4, 4 : w - 4] = 1
    giant_rgbs = [np.full((h, w, 3), 50, dtype=np.uint8) for _ in range(2)]
    out_giant, giant_prio = ds_on._apply_lookalike_distractor_paste(
        cropped_rgbs_np=giant_rgbs, raw_masks=giant_masks, priority_oid=1, rng=random.Random(7)
    )
    assert giant_prio == 1
    assert all(np.array_equal(a, b) for a, b in zip(giant_rgbs, out_giant))

    for bad_p in (-0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="lookalike_paste_prob"):
            VOSTrainClipDataset(
                manifest_path=manifest,
                data_root=data_root,
                clip_len=4,
                crop_hw=(64, 96),
                lookalike_paste_prob=bad_p,
                verify_roots=False,
            )


def test_smooth_cosine_teacher_tapering_schedule_and_parity() -> None:
    # 1. Exact parity for default teacher_decay_mode='step'
    crit_def = DistillVOSLoss(
        gt_weight=1.5,
        feat_weight=2.5,
        feat_schedule="cosine",
        feat_min_ratio=0.2,
        affinity_weight=0.25,
        teacher_stop_frac=0.65,
    )
    crit_step = DistillVOSLoss(
        gt_weight=1.5,
        feat_weight=2.5,
        feat_schedule="cosine",
        feat_min_ratio=0.2,
        affinity_weight=0.25,
        teacher_stop_frac=0.65,
        teacher_decay_mode="step",
        teacher_taper_start=0.45,
    )
    for p in (0.0, 0.20, 0.45, 0.55, 0.649, 0.65, 0.85, 1.0):
        s0 = crit_def.current_stage_state(p)
        s1 = crit_step.current_stage_state(p)
        assert s0 == s1

    # 2. Smooth cosine tapering over [0.45, 0.65] with constant base schedules
    crit_cos = DistillVOSLoss(
        gt_weight=1.5,
        feat_weight=2.5,
        feat_schedule="constant",
        affinity_weight=0.25,
        logit_weight=0.0,
        self_kd_logit_weight=0.50,
        teacher_stop_frac=0.65,
        teacher_decay_mode="cosine",
        teacher_taper_start=0.45,
    )
    # Flat 1.0 on [0, 0.45]
    for p in (0.0, 0.25, 0.45):
        st = crit_cos.current_stage_state(p)
        assert st["teacher_active"] is True
        assert math.isclose(st["teacher_taper_mult"], 1.0, abs_tol=1e-7)
        assert math.isclose(st["w_feat"], 2.5, abs_tol=1e-7)
        assert math.isclose(st["w_affinity"], 0.25, abs_tol=1e-7)
        assert math.isclose(st["w_self_kd_logit"], 0.50, abs_tol=1e-7)
        assert math.isclose(st["w_gt"], 1.5, abs_tol=1e-7)

    # Midpoint p=0.55 -> exact 0.5x cosine taper
    st_mid = crit_cos.current_stage_state(0.55)
    assert st_mid["teacher_active"] is True
    assert math.isclose(st_mid["teacher_taper_mult"], 0.5, abs_tol=1e-6)
    assert math.isclose(st_mid["w_feat"], 1.25, abs_tol=1e-6)
    assert math.isclose(st_mid["w_affinity"], 0.125, abs_tol=1e-6)
    assert math.isclose(st_mid["w_self_kd_logit"], 0.25, abs_tol=1e-6)
    assert math.isclose(st_mid["w_gt"], 1.5, abs_tol=1e-7)

    # Strictly monotonically decreasing over [0.45, 0.65) and smooth near 0 right before drop
    prev = 1.01
    for p in (0.45, 0.48, 0.52, 0.55, 0.59, 0.63, 0.649):
        cur = crit_cos.current_stage_state(p)["teacher_taper_mult"]
        assert cur < prev
        prev = cur
    assert 0.0 < crit_cos.current_stage_state(0.649)["w_feat"] < 0.001

    # Clean exact 0.0 drop at & after teacher_stop_frac
    for p in (0.65, 0.80, 1.0):
        st = crit_cos.current_stage_state(p)
        assert st["teacher_active"] is False
        assert st["teacher_taper_mult"] == 0.0
        assert st["w_feat"] == 0.0 and st["w_affinity"] == 0.0 and st["w_self_kd_logit"] == 0.0
        assert math.isclose(st["w_gt"], 1.5, abs_tol=1e-7)

    # Validation guards
    with pytest.raises(ValueError, match="teacher_decay_mode"):
        DistillVOSLoss(teacher_decay_mode="linear")
    with pytest.raises(ValueError, match="teacher_taper_start"):
        DistillVOSLoss(teacher_stop_frac=0.65, teacher_decay_mode="cosine", teacher_taper_start=0.65)
    with pytest.raises(ValueError, match="teacher_taper_start"):
        DistillVOSLoss(teacher_stop_frac=0.65, teacher_decay_mode="cosine", teacher_taper_start=-0.1)


def test_tversky_dice_exact_parity_at_05_and_recall_asymmetry() -> None:
    # 1. Exact bit-for-bit parity at tversky_beta == 0.50
    torch.manual_seed(61)
    p = torch.rand((3, 2, 16, 16), requires_grad=True)
    p2 = p.detach().clone().requires_grad_(True)
    y = (torch.rand((3, 2, 16, 16)) > 0.6).float()
    vp = torch.ones((3, 1, 16, 16), dtype=torch.bool)
    vp[:, :, 0:2, :] = False

    d_def = SoftDiceLoss(smooth=1.0)
    d_05 = SoftDiceLoss(smooth=1.0, tversky_beta=0.5)
    l0 = d_def(p, y, valid_pixels=vp)
    l1 = d_05(p2, y, valid_pixels=vp)
    assert torch.equal(l0, l1)
    l0.backward()
    l1.backward()
    assert torch.equal(p.grad, p2.grad)
    assert p.grad[:, :, 0:2, :].abs().max().item() == 0.0, "Void pixels must have exact 0 grad"

    # 2. Recall asymmetry: beta=0.60 penalizes FN strictly harder than FP (identical TP=10, error=10)
    y_bin = torch.zeros((1, 1, 8, 8))
    y_bin[0, 0, 0:4, 0:5] = 1.0  # 20 FG pixels

    # Case FN: predicts only 10 of the 20 FG pixels (TP=10, FN=10, FP=0)
    p_fn = torch.zeros_like(y_bin)
    p_fn[0, 0, 0:2, 0:5] = 1.0
    # Case FP: predicts 10 FG + 10 BG (Wait: for TP=10, FP=10, FN=0 use 10-px GT + 10-px extra FP!)
    y_fp = torch.zeros((1, 1, 8, 8))
    y_fp[0, 0, 0:2, 0:5] = 1.0  # 10 FG pixels
    p_fp = torch.zeros_like(y_fp)
    p_fp[0, 0, 0:4, 0:5] = 1.0  # TP=10, FP=10, FN=0

    d_sym = SoftDiceLoss(smooth=1.0, tversky_beta=0.50)
    d_rec = SoftDiceLoss(smooth=1.0, tversky_beta=0.60)
    assert math.isclose(float(d_sym(p_fn, y_bin).item()), float(d_sym(p_fp, y_fp).item()), abs_tol=1e-7)
    loss_fn_rec = float(d_rec(p_fn, y_bin).item())
    loss_fp_rec = float(d_rec(p_fp, y_fp).item())
    assert 0.0 <= loss_fp_rec < loss_fn_rec <= 1.0, (
        f"Expected Tversky(0.60) FN loss ({loss_fn_rec:.4f}) > FP loss ({loss_fp_rec:.4f})"
    )
    # Exact 0.0 loss on perfect match
    assert float(d_rec(y_bin, y_bin).item()) == 0.0

    # 3. HardVOSLoss exact parity at 0.50 + clean composition with hard_frame_mine_alpha=0.5
    b, t, k, h, w = 1, 3, 1, 16, 16
    target = torch.zeros((b, t, h, w), dtype=torch.long)
    target[:, :, 4:10, 4:10] = 1
    target[:, :, 0:2, :] = 255
    has_prompt = torch.zeros((b, t, k), dtype=torch.bool)
    has_prompt[:, 0, 0] = True
    valid_objects = torch.ones((b, k), dtype=torch.bool)
    o_a = torch.randn((b, t, k, h, w), requires_grad=True)
    o_b = o_a.detach().clone().requires_grad_(True)
    hv_def = HardVOSLoss(aux_weight=0.0, hard_frame_mine_alpha=0.5)
    hv_05 = HardVOSLoss(aux_weight=0.0, hard_frame_mine_alpha=0.5, tversky_beta=0.5)
    assert torch.equal(
        hv_def({"obj_logits": o_a}, target, has_prompt, valid_objects)["loss"],
        hv_05({"obj_logits": o_b}, target, has_prompt, valid_objects)["loss"],
    )

    o_tv = o_a.detach().clone().requires_grad_(True)
    hv_tv = HardVOSLoss(aux_weight=0.0, hard_frame_mine_alpha=0.5, tversky_beta=0.58)
    r_tv = hv_tv({"obj_logits": o_tv}, target, has_prompt, valid_objects)
    assert torch.isfinite(r_tv["loss"])
    r_tv["loss"].backward()
    assert o_tv.grad is not None and torch.isfinite(o_tv.grad).all()
    assert o_tv.grad[:, 0].abs().max().item() == 0.0
    assert o_tv.grad[:, :, :, 0:2, :].abs().max().item() == 0.0

    # Validation guards
    for bad_b in (0.0, 1.0, -0.2, 1.5, float("nan")):
        with pytest.raises(ValueError, match="tversky_beta"):
            SoftDiceLoss(tversky_beta=bad_b)
        with pytest.raises(ValueError, match="tversky_beta"):
            HardVOSLoss(tversky_beta=bad_b)


def test_wave20_e2e_cli_lookalike_cosine_taper_and_tversky_cpu(tmp_path: Path) -> None:
    import yaml

    # 1. Verify base_distill.yaml Wave-20 opt-in defaults are OFF / exact Wave-19 parity
    base_cfg_path = REPO_ROOT / "configs" / "base_distill.yaml"
    base_cfg = _load_yaml_with_base(base_cfg_path)
    assert float(base_cfg["data"]["lookalike_paste_prob"]) == 0.0
    assert base_cfg["loss"]["teacher_decay_mode"] == "step"
    assert math.isclose(float(base_cfg["loss"]["teacher_taper_start"]), 0.45, abs_tol=1e-7)
    assert math.isclose(float(base_cfg["loss"]["tversky_beta"]), 0.50, abs_tol=1e-7)

    # 2. Real 6-step CPU E2E train_distill subprocess exercising all 3 Wave-20 features together
    data_root = tmp_path / "data"
    manifest = _make_distinct_color_vos_manifest(data_root, num_videos=2, num_frames=6, hw=(64, 96))

    cfg_path = tmp_path / "w20_smoke.yaml"
    cfg_data = {
        "base_config": str(base_cfg_path),
        "data": {
            "data_root": str(data_root),
            "train_manifest": str(manifest),
            "clip_len": 4,
            "stage1_clip_len": 4,
            "crop_h": 64,
            "crop_w": 96,
            "num_workers": 0,
            "max_objects": 2,
        },
        "model": {"arch": "toy_video_vos_w18", "window_t": 8},
        "teacher": {"enabled": True, "model_id": "mock", "compile_mode": "none", "features_only": True},
        "train": {
            "bf16": False,
            "compile_mode": "none",
            "batch_size": 1,
            "grad_accum": 1,
            "time_budget_sec": 0,
            "total_steps": 6,
            "log_every": 1,
            "save_every": 3,
            "val_every": 0,
            "val_every_sec": 0,
            "save_every_sec": 0,
        },
        "eval": {
            "val_davis_manifest": str(manifest),
            "val_davis_data_root": str(data_root),
            "val_mose_manifest": "",
            "val_ytvos_manifest": "",
            "val_autolabel_manifest": "",
            "val_autolabel_v2_manifest": "",
            "max_short_side": 64,
            "max_long_side": 96,
            "max_videos": 2,
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["DISTILL_VOS_ENV_ROOT"] = str(tmp_path / "env_root")
    env["TMPDIR"] = str(tmp_path / "env_root" / "tmp")
    (tmp_path / "env_root" / "tmp").mkdir(parents=True, exist_ok=True)

    run_w20 = tmp_path / "run_w20"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train_distill",
            "--config",
            str(cfg_path),
            "--run-dir",
            str(run_w20),
            "--lookalike-paste-prob",
            "0.50",
            "--teacher-stop-frac",
            "0.67",
            "--teacher-decay-mode",
            "cosine",
            "--teacher-taper-start",
            "0.25",
            "--tversky-beta",
            "0.58",
            "--hard-frame-mine-alpha",
            "0.35",
            "--ema-mode",
            "hexa_swa",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "lkp=0.5" in proc.stdout and "tversky=0.58" in proc.stdout and "taper=cos(0.25->0.67)" in proc.stdout

    summary = json.loads((run_w20 / "summary.json").read_text(encoding="utf-8"))
    assert summary["nan_skips"] == 0
    assert math.isclose(float(summary["lookalike_paste_prob"]), 0.50, abs_tol=1e-5)
    assert summary["teacher_decay_mode"] == "cosine"
    assert math.isclose(float(summary["teacher_taper_start"]), 0.25, abs_tol=1e-5)
    assert math.isclose(float(summary["tversky_beta"]), 0.58, abs_tol=1e-5)

    recs = [
        json.loads(line)
        for line in (run_w20 / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and '"loss_feat"' in line
    ]
    assert len(recs) == 6
    # Steps 1..4 (progress 0.0, 0.167, 0.333, 0.50 < 0.67) active; steps 5..6 (0.667/0.833 >= 0.67) dropped
    assert recs[0]["loss_feat"] > 0.0 and recs[1]["loss_feat"] > 0.0 and recs[2]["loss_feat"] > 0.0
    assert recs[5]["loss_feat"] == 0.0

    # Pure-student checkpoint strict=True verification
    last_ck = torch.load(run_w20 / "last.ckpt", map_location="cpu", weights_only=False)
    fresh = build_student_model({"arch": "toy_video_vos_w18"}, (64, 96), 4)
    fresh.load_state_dict(last_ck["model"], strict=True)
