"""Comprehensive Unit & Integration Test Suite for Wave-13 Distillation Upgrades (CPU + CUDA).

Verifies:
1. Boundary-Band + Small-Object-Weighted GT Loss (`src/losses/distill_loss.py`)
2. Multi-Stride Temporal Sampling `{1,2,3,4}` (`src/data/vos_dataset.py`)
3. Cautious-AdamW + Dual-Width Spectral-muP Muon Scaling (`src/optim/muon.py`)
4. End-to-End CLI/YAML integration & 100% backward-compatibility (`src/train_distill.py`, `configs/base_distill.yaml`)
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_synthetic_vos_dataset(
    root: Path,
    *,
    num_videos: int = 2,
    num_frames: int = 36,
    hw: Tuple[int, int] = (128, 128),
    objects: List[Tuple[int, Tuple[int, int, int, int], Tuple[int, int, int]]] | None = None,
    absent_frames: Dict[int, List[int]] | None = None,
) -> Tuple[Path, Path]:
    h, w = hw
    if objects is None:
        objects = [(1, (16, 16, 26, 26), (240, 25, 25))]
    absent_frames = absent_frames or {}

    videos_meta: List[Dict[str, Any]] = []
    for v_idx in range(num_videos):
        uid = f"synth_w13_{v_idx}"
        img_dir = root / "JPEGImages" / uid
        msk_dir = root / "Annotations" / uid
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)

        frames_meta: List[Dict[str, Any]] = []
        first_frame_idx: Dict[str, int] = {}
        for t in range(num_frames):
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            rgb[:, :, 2] = 200
            mask = np.zeros((h, w), dtype=np.uint8)
            present: List[int] = []
            for oid, (y0, x0, y1, x1), color in objects:
                if t in absent_frames.get(oid, []):
                    continue
                dx = min(t, max(0, w - x1))
                yy0, yy1 = max(0, y0), min(h, y1)
                xx0, xx1 = max(0, x0 + dx), min(w, x1 + dx)
                if yy1 > yy0 and xx1 > xx0:
                    rgb[yy0:yy1, xx0:xx1] = color
                    mask[yy0:yy1, xx0:xx1] = oid
                    present.append(oid)
                    if str(oid) not in first_frame_idx:
                        first_frame_idx[str(oid)] = t
            img_rel = f"JPEGImages/{uid}/{t:05d}.png"
            msk_rel = f"Annotations/{uid}/{t:05d}.png"
            Image.fromarray(rgb, mode="RGB").save(root / img_rel)
            Image.fromarray(mask, mode="L").save(root / msk_rel)
            frames_meta.append({"image_rel": img_rel, "mask_rel": msk_rel, "present_objects": present})

        videos_meta.append(
            {
                "uid": uid,
                "dataset": "davis17",
                "num_frames": num_frames,
                "height": h,
                "width": w,
                "object_ids": [oid for oid, _, _ in objects],
                "object_first_frame_idx": first_frame_idx,
                "frames": frames_meta,
            }
        )

    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps({"videos": videos_meta}, indent=2), encoding="utf-8")
    return manifest_path, root


# =============================================================================
# 0. Isolation & Defaults
# =============================================================================


def test_wave13_repo_imports_clean() -> None:
    import src.data.vos_dataset as vd
    import src.losses.distill_loss as dl
    import src.optim.muon as mu
    import src.train_distill as td

    repo_dir = str(REPO_ROOT.resolve())
    for mod in (vd, dl, mu, td):
        real_p = os.path.realpath(mod.__file__)
        assert real_p.startswith(repo_dir), f"Expected repo import under {repo_dir}, got {real_p}"


def test_base_config_wave13_defaults_backward_compatible() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text())
    assert cfg["data"]["temporal_stride_mix"] is False
    assert cfg["loss"]["boundary_loss_weight"] == 0.0
    assert cfg["loss"]["boundary_kernel"] == 5
    assert cfg["loss"]["tiny_obj_loss_boost"] == 1.0
    assert cfg["loss"]["tiny_obj_area_thresh"] == 0.025
    assert cfg["train"]["muon_scale_mode"] == "spectral"
    assert cfg["train"]["muon_mup_d_ref"] == 768
    assert cfg["train"]["adamw_cautious"] is False


# =============================================================================
# 1. Boundary-Band + Small-Object-Weighted GT Loss Tests
# =============================================================================


def test_boundary_loss_and_tiny_boost_disabled_exact_legacy_parity() -> None:
    from src.losses.distill_loss import HardVOSLoss



    g = torch.Generator().manual_seed(1301)
    B, T, K, H, W = 2, 4, 2, 32, 32
    has_prompt = torch.zeros((B, T, K), dtype=torch.bool)
    has_prompt[:, 0, 0] = True
    has_prompt[0, 2, 1] = True
    has_prompt[1, 0, 1] = True
    valid_objects = torch.ones((B, K), dtype=torch.bool)

    tm = torch.zeros((B, T, H, W), dtype=torch.long)
    tm[:, :, 4:10, 4:10] = 1
    tm[:, :, 16:28, 16:28] = 2
    tm[0, 1, 0:4, 0:4] = 255
    tm[1, 2, 4:10, 4:10] = 0  # absent frame

    z_new = torch.randn((B, T, K, H, W), generator=g, requires_grad=True)
    z_old = z_new.detach().clone().requires_grad_(True)
    a_new = torch.randn((B, T, K + 1, H // 2, W // 2), generator=g, requires_grad=True)
    a_old = a_new.detach().clone().requires_grad_(True)

    loss_new = HardVOSLoss(boundary_loss_weight=0.0, tiny_obj_loss_boost=1.0)
    loss_old = HardVOSLoss()

    r_new = loss_new({"obj_logits": z_new, "aux_logits_8": a_new}, tm, has_prompt, valid_objects)
    r_old = loss_old({"obj_logits": z_old, "aux_logits_8": a_old}, tm, has_prompt, valid_objects)

    assert float(r_new["loss_boundary"].item()) == 0.0
    assert torch.equal(r_new["loss"], r_old["loss"])
    assert torch.equal(r_new["loss_dice"], r_old["loss_dice"])
    assert torch.equal(r_new["loss_bce"], r_old["loss_bce"])
    assert torch.equal(r_new["loss_aux"], r_old["loss_aux"])

    r_new["loss"].backward()
    r_old["loss"].backward()
    assert torch.equal(z_new.grad, z_old.grad)
    assert torch.equal(a_new.grad, a_old.grad)


def test_boundary_band_loss_strictly_contour_only_zero_leakage_and_edge_cases() -> None:
    from src.losses.distill_loss import DistillVOSLoss, HardVOSLoss

    B, T, K, H, W = 1, 4, 2, 32, 32
    # Obj 0 prompted t=0, visible t=1 & t=2 (square [8:24, 8:24]), ABSENT t=3.
    # Obj 1 prompted mid-video t=2 ([22:28, 22:28], overlaps corner near obj 0!), visible t=3.
    # Void-255 stripe placed across top edge [6:11, 10:16] on t=1!
    has_prompt = torch.zeros((B, T, K), dtype=torch.bool)
    has_prompt[0, 0, 0] = True
    has_prompt[0, 2, 1] = True
    valid_objects = torch.ones((B, K), dtype=torch.bool)

    tm = torch.zeros((B, T, H, W), dtype=torch.long)
    tm[0, 0, 8:24, 8:24] = 1
    tm[0, 1, 8:24, 8:24] = 1
    tm[0, 1, 6:11, 10:16] = 255  # DAVIS void-255 across contour!
    tm[0, 2, 8:24, 8:24] = 1
    tm[0, 2, 22:28, 22:28] = 2   # Obj 1 prompt pixels on t=2 (must have 0 grad for BOTH objects!)
    tm[0, 3, 22:28, 22:28] = 2   # Obj 0 absent on t=3, Obj 1 visible!

    z = torch.zeros((B, T, K, H, W), requires_grad=True)
    loss_fn = HardVOSLoss(
        ce_weight=0.0,
        dice_weight=0.0,
        bce_weight=0.0,
        aux_weight=0.0,
        boundary_loss_weight=1.0,
        boundary_kernel=5,  # pad = 2 -> band strictly within 2 px of contour!
    )
    res = loss_fn({"obj_logits": z}, tm, has_prompt, valid_objects)
    assert float(res["loss_boundary"].item()) > 0.0
    res["loss"].backward()
    grad = z.grad
    assert grad is not None and torch.isfinite(grad).all()

    # 1. Prompt frames: exact 0.0 grad!
    assert float(grad[0, 0].abs().max().item()) == 0.0
    assert float(grad[0, 2, 1].abs().max().item()) == 0.0
    # 2. Absent object-frame (t=3, obj 0): exact 0.0 grad!
    assert float(grad[0, 3, 0].abs().max().item()) == 0.0
    # 3. DAVIS void-255 pixels on t=1: exact 0.0 grad!
    assert float(grad[0, 1, 0, 6:11, 10:16].abs().max().item()) == 0.0
    # 4. Concurrently prompted obj 1 pixels on t=2: exact 0.0 grad on obj 0!
    assert float(grad[0, 2, 0, 22:28, 22:28].abs().max().item()) == 0.0
    # 5. Deep interior (>2 px inside [8:24, 8:24], i.e. [13:21, 13:21] away from void) -> EXACT 0.0 grad!
    assert float(grad[0, 1, 0, 13:21, 13:21].abs().max().item()) == 0.0
    # 6. Far background (>2 px outside [8:24, 8:24], i.e. [0:5, :] and [27:32, :]) -> EXACT 0.0 grad!
    assert float(grad[0, 1, 0, 0:5, :].abs().max().item()) == 0.0
    assert float(grad[0, 1, 0, 27:32, :].abs().max().item()) == 0.0
    # 7. Active contour pixels right on left edge (x=8 is FG -> grad < 0 pushes logit UP; x=7 is BG -> grad > 0 pushes DOWN)!
    assert (grad[0, 1, 0, 14:20, 8] < 0.0).all()
    assert (grad[0, 1, 0, 14:20, 7] > 0.0).all()

    # 8. Edge cases: 100%-filled FG mask (no contour -> band == 0) & 100%-void frame -> 0.0 loss, 0 NaNs
    hp_edge = torch.zeros((1, 2, 1), dtype=torch.bool)
    hp_edge[0, 0, 0] = True
    for fill_val in (1, 255):
        tm_edge = torch.full((1, 2, 16, 16), fill_val, dtype=torch.long)
        tm_edge[0, 0, 2:6, 2:6] = 1
        ze = torch.zeros((1, 2, 1, 16, 16), requires_grad=True)
        re = loss_fn({"obj_logits": ze}, tm_edge, hp_edge)
        assert float(re["loss_boundary"].item()) == 0.0
        re["loss"].backward()
        assert torch.isfinite(ze.grad).all() and float(ze.grad.abs().max().item()) == 0.0

    # 9. DistillVOSLoss exposure check
    dloss = DistillVOSLoss(feat_weight=0.0, logit_weight=0.0, affinity_weight=0.0, boundary_loss_weight=0.5)
    dout = dloss({"obj_logits": z.detach()}, target_masks=tm, has_prompt=hp_edge.new_ones((B, T, K)) & has_prompt, valid_objects=valid_objects)
    assert "loss_boundary" in dout and float(dout["loss_boundary"].item()) > 0.0


def test_tiny_obj_loss_boost_inverse_area_weighting_and_bounds() -> None:
    from src.losses.distill_loss import HardVOSLoss

    B, T, K, H, W = 1, 2, 2, 64, 64  # total_px = 4096
    has_prompt = torch.zeros((B, T, K), dtype=torch.bool)
    has_prompt[0, 0, :] = True
    valid_objects = torch.ones((B, K), dtype=torch.bool)

    tm = torch.zeros((B, T, H, W), dtype=torch.long)
    # Obj 0: LARGE 32x32 = 1024 px = 25.0% (> 2.5% -> weight 1.0x)
    tm[0, :, 0:32, 0:32] = 1
    # Obj 1: TINY 4x4 = 16 px = 0.3906% (< 2.5% -> sqrt(0.025 / 0.00390625) = sqrt(6.4) = 2.5298 -> capped at boost=2.5!)
    tm[0, :, 40:44, 40:44] = 2

    z_base = torch.zeros((B, T, K, H, W), requires_grad=True)
    z_boost = torch.zeros((B, T, K, H, W), requires_grad=True)

    l_base = HardVOSLoss(ce_weight=0.0, dice_weight=0.0, bce_weight=1.0, aux_weight=0.0, tiny_obj_loss_boost=1.0)
    l_boost = HardVOSLoss(
        ce_weight=0.0, dice_weight=0.0, bce_weight=1.0, aux_weight=0.0,
        tiny_obj_loss_boost=2.5, tiny_obj_area_thresh=0.025,
    )

    l_base({"obj_logits": z_base}, tm, has_prompt, valid_objects)["loss"].backward()
    l_boost({"obj_logits": z_boost}, tm, has_prompt, valid_objects)["loss"].backward()

    # Exact ratio of (tiny grad norm / large grad norm) MUST increase by exact factor 2.500x!
    r_base = z_base.grad[0, 1, 1].abs().sum().item() / z_base.grad[0, 1, 0].abs().sum().item()
    r_boost = z_boost.grad[0, 1, 1].abs().sum().item() / z_boost.grad[0, 1, 0].abs().sum().item()
    assert math.isclose(r_boost / r_base, 2.5, rel_tol=1e-4), f"Expected 2.5x ratio, got {r_boost/r_base:.4f}"

    # Verify 1-pixel target is strictly capped at tiny_obj_loss_boost (zero explosion!)
    tm_1px = tm.clone()
    tm_1px[0, 1, 40:44, 40:44] = 0
    tm_1px[0, 1, 40, 40] = 2
    z_1px = torch.zeros((B, T, K, H, W), requires_grad=True)
    l_boost({"obj_logits": z_1px}, tm_1px, has_prompt, valid_objects)["loss"].backward()
    r_1px = z_1px.grad[0, 1, 1].abs().sum().item() / z_1px.grad[0, 1, 0].abs().sum().item()
    assert math.isclose(r_1px / r_base, 2.5, rel_tol=1e-4)

    # Validation checks
    with pytest.raises(ValueError):
        HardVOSLoss(boundary_loss_weight=-0.1)
    with pytest.raises(ValueError):
        HardVOSLoss(boundary_kernel=4)
    with pytest.raises(ValueError):
        HardVOSLoss(tiny_obj_loss_boost=0.5)
    with pytest.raises(ValueError):
        HardVOSLoss(tiny_obj_area_thresh=0.0)


# =============================================================================
# 2. Multi-Stride Temporal Sampling Tests
# =============================================================================


def test_temporal_stride_mix_disabled_exact_legacy_parity(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset

    manifest, root = _make_synthetic_vos_dataset(tmp_path, num_videos=1, num_frames=36)
    ds_new = VOSTrainClipDataset(
        manifest_path=manifest, data_root=root, clip_len=8, crop_hw=(64, 64), temporal_stride_mix=False
    )
    vid = ds_new.videos[0]
    n = int(vid["_num_frames"])
    non_empty = vid["_non_empty_indices"]
    t = ds_new.clip_len

    for seed in range(20):
        rng_new = random.Random(500 + seed)
        rng_ref = random.Random(500 + seed)
        idx_new = ds_new._sample_frame_indices(vid, rng_new)
        # Exact legacy Wave-12 formula & RNG draw sequence
        max_useful_stride = max(1, (n - 1) // max(t - 1, 1) + 1)
        stride = rng_ref.randint(1, min(ds_new.max_stride, max_useful_stride))
        reverse = rng_ref.random() < ds_new.reverse_prob
        anchor = rng_ref.choice(non_empty)
        if not reverse:
            max_start = max(0, n - 1 - stride * (t - 1))
            if anchor <= max_start:
                start = anchor
            else:
                cands = [i for i in non_empty if i <= max_start]
                start = rng_ref.choice(cands) if cands else max_start
            idx_ref = [min(start + i * stride, n - 1) for i in range(t)]
        else:
            min_start = min(n - 1, stride * (t - 1))
            if anchor >= min_start:
                start = anchor
            else:
                cands = [i for i in non_empty if i >= min_start]
                start = rng_ref.choice(cands) if cands else min_start
            idx_ref = [max(start - i * stride, 0) for i in range(t)]
        assert idx_new == idx_ref
        assert rng_new.getstate() == rng_ref.getstate(), "temporal_stride_mix=False consumed extra RNG!"


def test_temporal_stride_mix_covers_strides_1_to_4_monotonic_and_frame0_visible(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset

    manifest, root = _make_synthetic_vos_dataset(tmp_path, num_videos=1, num_frames=40)
    ds = VOSTrainClipDataset(
        manifest_path=manifest, data_root=root, clip_len=8, crop_hw=(64, 64),
        reverse_prob=0.25, temporal_stride_mix=True,
    )

    # 1. Long 60-frame video (T=8): hits ALL strides {1, 2, 3, 4}, covers 8..29 frames, 0 tail repeats!
    vid_long = {"_num_frames": 60, "_non_empty_indices": list(range(5, 55))}
    seen_strides = set()
    seen_dirs = set()
    rng = random.Random(2026)
    for _ in range(200):
        idxs = ds._sample_frame_indices(vid_long, rng)
        assert len(idxs) == 8
        assert idxs[0] in vid_long["_non_empty_indices"]
        assert all(0 <= x < 60 for x in idxs)
        diffs = [idxs[i + 1] - idxs[i] for i in range(7)]
        assert len(set(diffs)) == 1, f"Non-uniform stride in long clip: {idxs}"
        step = diffs[0]
        assert abs(step) in {1, 2, 3, 4}
        seen_strides.add(abs(step))
        seen_dirs.add(1 if step > 0 else -1)
    assert seen_strides == {1, 2, 3, 4}, f"Expected all strides {{1,2,3,4}}, got {seen_strides}"
    assert seen_dirs == {-1, 1}

    # 2. Medium 18-frame video (T=8 -> max stride = (18-1)//7 = 2): caps cleanly to {1, 2}, 0 tail repeats!
    vid_med = {"_num_frames": 18, "_non_empty_indices": list(range(18))}
    med_strides = set()
    for _ in range(100):
        idxs = ds._sample_frame_indices(vid_med, rng)
        assert idxs[0] in vid_med["_non_empty_indices"]
        diffs = [idxs[i + 1] - idxs[i] for i in range(7)]
        assert len(set(diffs)) == 1 and abs(diffs[0]) in {1, 2}
        med_strides.add(abs(diffs[0]))
    assert med_strides == {1, 2}

    # 3. Late-entry video (n=30, visible ONLY on frames 24..29 -> forward cannot fit T=8, MUST auto-flip reverse & keep frame 0 visible!)
    vid_late = {"_num_frames": 30, "_non_empty_indices": list(range(24, 30))}
    for _ in range(50):
        idxs = ds._sample_frame_indices(vid_late, rng)
        assert idxs[0] in vid_late["_non_empty_indices"], f"Lost frame-0 visibility on late-entry clip: {idxs}"
        diffs = [idxs[i + 1] - idxs[i] for i in range(7)]
        assert all(d < 0 for d in diffs) and len(set(diffs)) == 1

    # 4. Ultra-short video (n=5 < T=8, non_empty=[2, 3]) & n=1: monotonic, in-bounds, frame-0 visible!
    vid_short = {"_num_frames": 5, "_non_empty_indices": [2, 3]}
    for _ in range(40):
        idxs = ds._sample_frame_indices(vid_short, rng)
        assert len(idxs) == 8
        assert idxs[0] in vid_short["_non_empty_indices"]
        assert all(0 <= x < 5 for x in idxs)
        is_inc = all(idxs[i] <= idxs[i + 1] for i in range(7))
        is_dec = all(idxs[i] >= idxs[i + 1] for i in range(7))
        assert is_inc or is_dec

    assert ds._sample_frame_indices({"_num_frames": 1, "_non_empty_indices": [0]}, rng) == [0] * 8

    with pytest.raises(ValueError):
        VOSTrainClipDataset(manifest_path=manifest, data_root=root, temporal_stride_choices=(0, 1))


# =============================================================================
# 3. Dual-Width Spectral-muP Muon + Cautious-AdamW Tests
# =============================================================================


def _make_pyramid_net() -> nn.Module:
    torch.manual_seed(1313)
    return nn.Sequential(
        nn.Linear(128, 128, bias=True),   # Stage 0 narrow
        nn.GELU(),
        nn.Linear(128, 256, bias=False),  # Transition
        nn.LayerNorm(256),
        nn.Linear(256, 768, bias=False),  # Transition to anchor
        nn.Linear(768, 3072, bias=False), # FFN up
        nn.GELU(),
        nn.Linear(3072, 768, bias=False), # FFN down
        nn.LayerNorm(768),
    )


def test_muon_scale_mode_spectral_exact_legacy_parity() -> None:
    from src.optim.muon import build_muon_optimizer


    m_new = _make_pyramid_net()
    m_old = _make_pyramid_net()
    m_old.load_state_dict(m_new.state_dict())

    opt_new = build_muon_optimizer(
        m_new, lr=5e-4, muon_lr=1.8e-3, weight_decay=0.05,
        muon_scale_mode="spectral", adamw_cautious=False, fused_adamw=False,
    )
    opt_old = build_muon_optimizer(
        m_old, lr=5e-4, muon_lr=1.8e-3, weight_decay=0.05, fused_adamw=False,
    )

    g = torch.Generator().manual_seed(808)
    for _ in range(6):
        x = torch.randn((2, 128), generator=g)
        opt_new.zero_grad()
        opt_old.zero_grad()
        m_new(x).square().mean().backward()
        m_old(x).square().mean().backward()
        opt_new.step()
        opt_old.step()

    for (n1, p1), (n2, p2) in zip(m_new.named_parameters(), m_old.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)
    from src.optim.muon import compute_muon_update_scale
    for o, i in ((128, 128), (768, 768), (768, 3072), (3072, 768)):
        assert math.isclose(
            compute_muon_update_scale(o, i, rms_scale=0.2, scale_mode="spectral"),
            0.2 * math.sqrt(float(max(o, i))),
            rel_tol=1e-12,
        )


def test_muon_dual_width_spectral_mup_pyramid_compensation_and_downproj_damping() -> None:
    from src.optim.muon import (
        build_muon_optimizer,
        compute_muon_update_scale,
        normalize_muon_scale_mode,
    )

    assert normalize_muon_scale_mode("spectral") == "spectral"
    assert normalize_muon_scale_mode("mup") == "mup"
    with pytest.raises(ValueError):
        normalize_muon_scale_mode("unknown_scale")

    # 1. Exact 1.0x LR transfer at anchor 768x768
    s_spec_768 = compute_muon_update_scale(768, 768, rms_scale=0.2, scale_mode="spectral")
    s_mup_768 = compute_muon_update_scale(768, 768, rms_scale=0.2, scale_mode="mup", mup_d_ref=768)
    assert math.isclose(s_mup_768, s_spec_768, rel_tol=1e-9)

    # 2. Width-invariant spectral step across pyramid widths 256, 512, 768, 896!
    for w in (256, 512, 768, 896):
        s_w = compute_muon_update_scale(w, w, rms_scale=0.2, scale_mode="mup", mup_d_ref=768)
        assert math.isclose(s_w, s_spec_768, rel_tol=1e-9), f"Expected width invariance at {w}: {s_w} vs {s_spec_768}"

    # 3. Stage-0 narrow 128x128 boosted cleanly by exact 2.0x (capped safely at 2.0!)
    s_spec_128 = compute_muon_update_scale(128, 128, rms_scale=0.2, scale_mode="spectral")
    s_mup_128 = compute_muon_update_scale(128, 128, rms_scale=0.2, scale_mode="mup", mup_d_ref=768)
    assert math.isclose(s_mup_128, 2.0 * s_spec_128, rel_tol=1e-9)

    # 4. Wide fan-in FFN down-projection (768 x 3072) damped exact 0.5x vs Moonlight!
    s_spec_down = compute_muon_update_scale(768, 3072, rms_scale=0.2, scale_mode="spectral")
    s_mup_down = compute_muon_update_scale(768, 3072, rms_scale=0.2, scale_mode="mup", mup_d_ref=768)
    assert math.isclose(s_mup_down, 0.5 * s_spec_down, rel_tol=1e-9)

    # 5. FFN up-projection (3072 x 768) preserves 2.0x fan-out ratio
    s_mup_up = compute_muon_update_scale(3072, 768, rms_scale=0.2, scale_mode="mup", mup_d_ref=768)
    assert math.isclose(s_mup_up, 2.0 * s_mup_768, rel_tol=1e-9)

    # 6. Multi-width pyramid optimizer steps cleanly with 0 NaNs and 0 extra buffers
    m = _make_pyramid_net()
    opt = build_muon_optimizer(m, lr=5e-4, muon_lr=1.8e-3, muon_scale_mode="mup", muon_mup_d_ref=768, fused_adamw=False)
    g = torch.Generator().manual_seed(909)
    for _ in range(4):
        opt.zero_grad()
        m(torch.randn((2, 128), generator=g)).square().mean().backward()
        opt.step()
    for p in m.parameters():
        assert torch.isfinite(p).all()
    for group in opt.param_groups:
        if group.get("use_muon", False):
            for p in group["params"]:
                assert set(opt.state[p].keys()) == {"momentum_buffer"}


def test_cautious_adamw_zero_extra_vram_monotonic_descent_and_edge_cases() -> None:
    from src.optim.muon import CautiousAdamW, build_muon_optimizer

    # 1. Step-1 parity with standard torch.optim.AdamW when all grad coords are non-zero!
    torch.manual_seed(77)
    p_c = nn.Parameter(torch.randn(64))
    p_s = nn.Parameter(p_c.detach().clone())
    opt_c = CautiousAdamW([p_c], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
    opt_s = torch.optim.AdamW([p_s], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
    g1 = torch.randn(64)
    g1[g1 == 0] = 0.1
    p_c.grad = g1.clone()
    p_s.grad = g1.clone()
    opt_c.step()
    opt_s.step()
    assert torch.allclose(p_c.detach(), p_s.detach(), atol=1e-6, rtol=1e-6)
    # Zero extra state buffers (exact same 3 keys as AdamW!)
    assert set(opt_c.state[p_c].keys()) == {"step", "exp_avg", "exp_avg_sq"}

    # 2. Strict Monotonic Hamiltonian Descent when momentum opposes gradient on 50% of coordinates!
    p = nn.Parameter(torch.zeros(100))
    opt = CautiousAdamW([p], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    # Build strong positive momentum on all 100 coords
    for _ in range(5):
        p.grad = torch.ones(100)
        opt.step()
    # Now flip gradient to NEGATIVE on first 50 coords (opposing momentum!) and keep POSITIVE on last 50 coords
    p_before = p.detach().clone()
    g_half = torch.cat([-torch.ones(50), torch.ones(50)])
    p.grad = g_half.clone()
    opt.step()
    delta = p.detach() - p_before
    # Opposing coords [0:50]: EXACT 0.0 update (zero uphill movement!)
    assert float(delta[:50].abs().max().item()) == 0.0
    # Aligned coords [50:100]: strictly moving DOWNHILL (-g < 0) with 2.0x rescale!
    assert (delta[50:] < 0.0).all()
    assert float(torch.dot(delta, g_half).item()) < 0.0

    # 3. 100% opposing gradient (0% alignment) & identically-zero gradient & empty tensor: exact 0.0 update, 0 NaN!
    p_before2 = p.detach().clone()
    p.grad = -torch.ones(100) * 0.5  # momentum still > 0 everywhere -> m * g < 0 everywhere!
    opt.step()
    assert torch.equal(p.detach(), p_before2) and torch.isfinite(p).all()

    p.grad = torch.zeros(100)
    opt.step()
    assert torch.equal(p.detach(), p_before2) and torch.isfinite(p).all()

    p_empty = nn.Parameter(torch.empty(0))
    opt_e = CautiousAdamW([p_empty], lr=1e-2)
    p_empty.grad = torch.empty(0)
    opt_e.step()
    assert p_empty.numel() == 0

    # 4. MuonWithAuxAdamW(..., adamw_cautious=True) + checkpoint resume parity!
    m1 = _make_pyramid_net()
    m2 = _make_pyramid_net()
    m2.load_state_dict(copy.deepcopy(m1.state_dict()))
    opt1 = build_muon_optimizer(
        m1, lr=1e-3, muon_lr=2e-3, muon_scale_mode="mup", adamw_cautious=True, fused_adamw=False
    )
    opt2 = build_muon_optimizer(
        m2, lr=1e-3, muon_lr=2e-3, muon_scale_mode="mup", adamw_cautious=True, fused_adamw=False
    )
    rng = torch.Generator().manual_seed(4242)
    batches = [torch.randn((2, 128), generator=rng) for _ in range(6)]
    for x in batches[:3]:
        opt1.zero_grad()
        m1(x).square().mean().backward()
        opt1.step()
    # Verify Aux-AdamW state keys have ZERO extra tensors!
    for g in opt1.param_groups:
        if not g.get("use_muon", False):
            assert g["cautious"] is True
            for p_a in g["params"]:
                assert set(opt1.state[p_a].keys()) == {"step", "exp_avg", "exp_avg_sq"}
    m2.load_state_dict(copy.deepcopy(m1.state_dict()))
    opt2.load_state_dict(copy.deepcopy(opt1.state_dict()))
    for x in batches[3:]:
        opt1.zero_grad()
        opt2.zero_grad()
        m1(x).square().mean().backward()
        m2(x).square().mean().backward()
        opt1.step()
        opt2.step()
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)


# =============================================================================
# 4. End-to-End CPU Trainer Smoke Tests (Muon-muP+Cautious & Standalone Cautious-AdamW)
# =============================================================================


def test_train_distill_cli_wave13_e2e_cpu_smoke_muon_and_adamw(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    manifest, root = _make_synthetic_vos_dataset(
        data_dir,
        num_videos=2,
        num_frames=36,
        hw=(128, 128),
        objects=[(1, (10, 10, 22, 22), (240, 20, 20))],
        absent_frames={1: [12, 13]},
    )

    base_cfg = {
        "data": {
            "data_root": str(root),
            "train_manifest": str(manifest),
            "clip_len": 4,
            "stage1_clip_len": 4,
            "crop_h": 64,
            "crop_w": 64,
            "max_objects": 2,
            "max_stride": 4,
            "reverse_prob": 0.25,
            "num_workers": 0,
        },
        "model": {"arch": "toy_video_vos"},
        "teacher": {"enabled": True, "model_id": "mock", "compile_mode": "none", "features_only": True},
        "loss": {"gt_weight": 1.0, "feat_weight": 0.5, "logit_weight": 0.0, "affinity_weight": 0.0},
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
            "log_every": 2,
            "val_every": 0,
            "save_every": 0,
        },
        "eval": {
            "val_davis_manifest": str(manifest),
            "val_davis_data_root": str(root),
            "max_short_side": 64,
            "max_long_side": 64,
            "window_size": 4,
        },
    }
    cfg_path = tmp_path / "smoke_w13.yaml"
    cfg_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["DISTILL_VOS_ENV_ROOT"] = "/home/catid/distill_vos_env"
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["TMPDIR"] = "/home/catid/distill_vos_env/tmp"

    # Run A: Full Wave-13 Muon (mup + aol + mars0.5 + cautious aux-adamw + boundary + tiny_boost + stride_mix)
    run_a = tmp_path / "run_w13_muon"
    cmd_a = [
        sys.executable, "-m", "src.train_distill",
        "--config", str(cfg_path), "--run-dir", str(run_a),
        "--optimizer", "muon", "--muon-scale-mode", "mup", "--muon-mup-d-ref", "768",
        "--muon-precond", "aol", "--muon-nesterov-alpha", "0.5", "--adamw-cautious",
        "--boundary-loss-weight", "0.5", "--boundary-kernel", "5",
        "--tiny-obj-loss-boost", "2.5", "--tiny-obj-area-thresh", "0.025",
        "--temporal-stride-mix", "--empty-max-logit-weight", "0.2",
        "--tiny-zoom-prob", "0.5", "--eval-hmm-bayes",
    ]
    proc_a = subprocess.run(cmd_a, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert proc_a.returncode == 0, f"Run A failed:\nSTDOUT:\n{proc_a.stdout}\nSTDERR:\n{proc_a.stderr}"
    sum_a = json.loads((run_a / "summary.json").read_text())
    assert sum_a["nan_skips"] == 0 and sum_a["steps_completed"] == 4
    assert sum_a["muon_scale_mode"] == "mup" and sum_a["muon_mup_d_ref"] == 768
    assert sum_a["adamw_cautious"] is True and sum_a["temporal_stride_mix"] is True
    assert sum_a["boundary_loss_weight"] == 0.5 and sum_a["boundary_kernel"] == 5
    assert sum_a["tiny_obj_loss_boost"] == 2.5
    recs_a = [json.loads(l) for l in (run_a / "metrics.jsonl").read_text().splitlines() if l.strip()]
    train_a = [r for r in recs_a if r.get("type") == "train"]
    assert len(train_a) >= 1 and all("loss_boundary" in r and r["loss_boundary"] > 0.0 for r in train_a)

    # Run B: Standalone Cautious-AdamW + Wave-13 loss/data flags
    run_b = tmp_path / "run_w13_adamw"
    cmd_b = [
        sys.executable, "-m", "src.train_distill",
        "--config", str(cfg_path), "--run-dir", str(run_b),
        "--optimizer", "adamw", "--adamw-cautious",
        "--boundary-loss-weight", "0.25", "--tiny-obj-loss-boost", "2.0",
        "--temporal-stride-mix",
    ]
    proc_b = subprocess.run(cmd_b, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert proc_b.returncode == 0, f"Run B failed:\nSTDOUT:\n{proc_b.stdout}\nSTDERR:\n{proc_b.stderr}"
    sum_b = json.loads((run_b / "summary.json").read_text())
    assert sum_b["nan_skips"] == 0 and sum_b["optimizer"] == "adamw" and sum_b["adamw_cautious"] is True
    assert sum_b["boundary_loss_weight"] == 0.25 and sum_b["tiny_obj_loss_boost"] == 2.0


def test_wave13_adversarial_edge_cases_and_checkpoint_interop() -> None:
    """Adversarial validation: AdamW<->CautiousAdamW state_dict interop, bf16 tiny-grad masking,
    invalid-argument guards, 2x2 boundary kernels, full-frame object zero-contour, and t==1 sampling."""
    from src.data.vos_dataset import VOSTrainClipDataset
    from src.losses.distill_loss import HardVOSLoss
    from src.optim.muon import CautiousAdamW, compute_muon_update_scale, normalize_muon_scale_mode

    # 1. Exact bidirectional state_dict compatibility between torch.optim.AdamW and CautiousAdamW
    p_std = nn.Parameter(torch.randn(16, 16))
    p_cau = nn.Parameter(p_std.detach().clone())
    opt_std = torch.optim.AdamW([p_std], lr=1e-2, weight_decay=0.01)
    opt_cau = CautiousAdamW([p_cau], lr=1e-2, weight_decay=0.01)
    for _ in range(3):
        g = torch.randn_like(p_std)
        p_std.grad = g.clone()
        opt_std.step()
    # Load AdamW state into CautiousAdamW and step cleanly
    p_cau.data.copy_(p_std.data)
    opt_cau.load_state_dict(copy.deepcopy(opt_std.state_dict()))
    p_cau.grad = torch.randn_like(p_cau)
    opt_cau.step()
    assert torch.isfinite(p_cau).all()
    assert set(opt_cau.state[p_cau].keys()) == {"step", "exp_avg", "exp_avg_sq"}
    # Load CautiousAdamW state back into standard AdamW and step cleanly
    p_std.data.copy_(p_cau.data)
    opt_std.load_state_dict(copy.deepcopy(opt_cau.state_dict()))
    p_std.grad = torch.randn_like(p_std)
    opt_std.step()
    assert torch.isfinite(p_std).all()

    # 2. Low-precision bf16/fp16 tiny gradients do NOT underflow cautious sign alignment
    p_bf16 = nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    opt_bf16 = CautiousAdamW([p_bf16], lr=1e-2, weight_decay=0.0, eps=1e-8)
    p_bf16.grad = torch.full((8,), 1e-4, dtype=torch.bfloat16)
    opt_bf16.step()
    # Second step with aligned tiny grad (1e-4 * 1e-4 would underflow fp16 without sign-based mask)
    before = p_bf16.detach().float().clone()
    p_bf16.grad = torch.full((8,), 1e-4, dtype=torch.bfloat16)
    opt_bf16.step()
    assert torch.isfinite(p_bf16).all()
    assert (p_bf16.detach().float() < before).all(), "Aligned tiny bf16 grads must still descend"

    # 3. Invalid parameter rejection across all 3 upgrades
    with pytest.raises(ValueError):
        HardVOSLoss(boundary_loss_weight=-0.1)
    with pytest.raises(ValueError):
        HardVOSLoss(boundary_kernel=4)
    with pytest.raises(ValueError):
        HardVOSLoss(tiny_obj_loss_boost=0.5)
    with pytest.raises(ValueError):
        HardVOSLoss(tiny_obj_area_thresh=0.0)
    with pytest.raises(ValueError):
        normalize_muon_scale_mode("not_a_mode")
    with pytest.raises(ValueError):
        compute_muon_update_scale(0, 64, scale_mode="mup")
    with pytest.raises(ValueError):
        CautiousAdamW([nn.Parameter(torch.ones(2))], lr=-1e-3)
    with pytest.raises(ValueError):
        CautiousAdamW([nn.Parameter(torch.ones(2))], betas=(1.0, 0.999))

    # 4. Tiny 2x2 spatial grid with boundary_kernel=5 + full-frame object (zero contour band)
    loss_fn = HardVOSLoss(boundary_loss_weight=1.0, boundary_kernel=5, tiny_obj_loss_boost=3.0)
    obj_logits = torch.randn(1, 2, 1, 2, 2, requires_grad=True)
    target = torch.ones(1, 2, 2, 2, dtype=torch.long)  # full-frame object -> band==0 everywhere
    has_prompt = torch.tensor([[[True], [False]]])
    valid_objects = torch.tensor([[True]])
    out = loss_fn({"obj_logits": obj_logits}, target, has_prompt, valid_objects=valid_objects)
    assert torch.isfinite(out["loss"]) and float(out["loss_boundary"].item()) == 0.0
    out["loss"].backward()
    assert obj_logits.grad is not None and torch.isfinite(obj_logits.grad).all()

    # 5. Degenerate temporal_stride_mix edge cases: t==1 and single middle-only anchor
    ds_stub = object.__new__(VOSTrainClipDataset)
    ds_stub.clip_len = 1
    ds_stub.max_stride = 5
    ds_stub.reverse_prob = 0.5
    ds_stub.temporal_stride_mix = True
    ds_stub.temporal_stride_choices = (1, 2, 3, 4)
    rng = random.Random(123)
    for _ in range(20):
        idxs = ds_stub._sample_frame_indices({"_num_frames": 10, "_non_empty_indices": [9]}, rng)
        assert idxs == [9]
    ds_stub.clip_len = 8
    for _ in range(20):
        idxs = ds_stub._sample_frame_indices({"_num_frames": 10, "_non_empty_indices": [5]}, rng)
        assert len(idxs) == 8 and idxs[0] == 5
        # Monotonic and chooses reverse (6 unique frames: 5,4,3,2,1,0,0,0) over forward (5 unique)
        assert idxs == [5, 4, 3, 2, 1, 0, 0, 0]


def test_wave13_cuda_parity_bf16_and_zero_d2h_cautious_step() -> None:
    """When CUDA is available, verify CPU==CUDA parity for Boundary+Tiny loss, Spectral-muP Muon,
    zero-D2H Cautious-AdamW (CPU step scalar), and fused-AdamW -> CautiousAdamW CUDA ckpt resume."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from src.losses.distill_loss import HardVOSLoss
    from src.optim.muon import CautiousAdamW, build_muon_optimizer

    dev = torch.device("cuda:0")
    g = torch.Generator().manual_seed(1313)

    # 1. Boundary + Tiny-Obj loss CPU vs CUDA parity + bf16 autocast finiteness
    B, T, K, H, W = 2, 4, 2, 32, 32
    has_prompt = torch.zeros((B, T, K), dtype=torch.bool)
    has_prompt[:, 0, 0] = True
    has_prompt[:, 1, 1] = True
    valid_objects = torch.ones((B, K), dtype=torch.bool)
    tm = torch.zeros((B, T, H, W), dtype=torch.long)
    tm[:, :, 2:6, 2:6] = 1
    tm[:, :, 12:28, 12:28] = 2
    tm[:, 2, 0:4, 0:4] = 255

    z_cpu = torch.randn((B, T, K, H, W), generator=g, requires_grad=True)
    z_gpu = z_cpu.detach().to(dev).requires_grad_(True)
    loss_fn = HardVOSLoss(boundary_loss_weight=0.5, boundary_kernel=5, tiny_obj_loss_boost=2.5)
    r_cpu = loss_fn({"obj_logits": z_cpu}, tm, has_prompt, valid_objects)
    r_gpu = loss_fn({"obj_logits": z_gpu}, tm.to(dev), has_prompt.to(dev), valid_objects.to(dev))
    assert abs(float(r_cpu["loss"].item()) - float(r_gpu["loss"].item())) < 1e-5
    assert abs(float(r_cpu["loss_boundary"].item()) - float(r_gpu["loss_boundary"].item())) < 1e-5
    r_cpu["loss"].backward()
    r_gpu["loss"].backward()
    assert torch.allclose(z_cpu.grad, z_gpu.grad.cpu(), atol=1e-5, rtol=1e-4)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        z_bf = z_cpu.detach().to(dev).requires_grad_(True)
        r_bf = loss_fn({"obj_logits": z_bf}, tm.to(dev), has_prompt.to(dev), valid_objects.to(dev))
        assert torch.isfinite(r_bf["loss"]) and float(r_bf["loss_boundary"].item()) > 0.0
        r_bf["loss"].backward()
        assert torch.isfinite(z_bf.grad).all()

    # 2. Cautious-AdamW CPU vs CUDA parity + CPU step scalar (zero D2H sync)
    p_cpu = nn.Parameter(torch.randn((32, 64), generator=g))
    p_gpu = nn.Parameter(p_cpu.detach().to(dev))
    opt_cpu = CautiousAdamW([p_cpu], lr=5e-3, weight_decay=0.02)
    opt_gpu = CautiousAdamW([p_gpu], lr=5e-3, weight_decay=0.02)
    for _ in range(5):
        grad = torch.randn((32, 64), generator=g)
        p_cpu.grad = grad.clone()
        p_gpu.grad = grad.to(dev)
        opt_cpu.step()
        opt_gpu.step()
    assert torch.allclose(p_cpu, p_gpu.cpu(), atol=1e-5, rtol=1e-4)
    assert opt_gpu.state[p_gpu]["step"].device.type == "cpu", "CautiousAdamW step must stay on CPU!"

    # 3. Fused CUDA AdamW -> CautiousAdamW checkpoint resume (CUDA step migrates cleanly to CPU)
    p_fused = nn.Parameter(torch.randn((16, 16), device=dev))
    opt_fused = torch.optim.AdamW([p_fused], lr=1e-3, fused=True)
    p_fused.grad = torch.randn_like(p_fused)
    opt_fused.step()
    assert opt_fused.state[p_fused]["step"].device.type == "cuda"
    p_resumed = nn.Parameter(p_fused.detach().clone())
    opt_resumed = CautiousAdamW([p_resumed], lr=1e-3)
    opt_resumed.load_state_dict(copy.deepcopy(opt_fused.state_dict()))
    p_resumed.grad = torch.randn_like(p_resumed)
    opt_resumed.step()
    assert torch.isfinite(p_resumed).all()
    assert opt_resumed.state[p_resumed]["step"].device.type == "cpu"

    # 4. MuonWithAuxAdamW (mup + aol + mars0.5 + cautious) on CUDA
    net = _make_pyramid_net().to(dev)
    opt_m = build_muon_optimizer(
        net, lr=4.5e-4, muon_lr=1.8e-3, weight_decay=0.05,
        muon_precond="aol", muon_nesterov_alpha=0.5,
        muon_scale_mode="mup", muon_mup_d_ref=768,
        adamw_cautious=True, fused_adamw=True,
    )
    for _ in range(4):
        opt_m.zero_grad()
        x = torch.randn((2, 128), device=dev)
        net(x).square().mean().backward()
        opt_m.step()
    for p in net.parameters():
        assert torch.isfinite(p).all()
    for grp in opt_m.param_groups:
        if not grp.get("use_muon", False):
            for p in grp["params"]:
                assert opt_m.state[p]["step"].device.type == "cpu"
