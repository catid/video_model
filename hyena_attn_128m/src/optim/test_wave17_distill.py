"""Wave-17 CPU unit, regression, and adversarial tests for:
  1. IoU-Quality (`pred_iou`), Occlusion-Presence (`pred_occ`), and Hard-Distractor
     Cosine Margin (`disc_s16_feats` / `feat_16`) supervision in `HardVOSLoss` &
     `DistillVOSLoss` (with strict `DDP(static_graph=True)` zero-touch safety when OFF).
  2. Learned `pred_occ`-powered `HMM-Bayes` (`model._last_predict_occ`) and OOM-proof
     streaming Multi-Scale (+ H-Flip) TTA (`--eval-tta-scales`) in `src/optim/eval_utils.py`.
  3. Deliverable 3 (`#454` nit): persisting top-level `ref_hw` & `window_t` into `last.ckpt`
     and full E2E CPU CLI verification of `src/train_distill.py`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from src.losses.distill_loss import DistillVOSLoss, HardVOSLoss, soft_aggregate_logits
from src.optim.eval_utils import (
    _extract_learned_occ_logits,
    _infer_video_items,
    _resize_video_for_tta_scale,
    apply_hmm_bayes_to_multiobj_logits,
    decode_hflip_tta_streaming,
    decode_multiscale_tta_streaming,
    get_vos_metrics_funcs,
    parse_eval_tta_scales,
)
from src.train_distill import _ToyWave17VideoVOSForTests, _infer_warmstart_ref_hw


def _make_tiny_vos_manifest(
    root: Path,
    *,
    num_videos: int = 2,
    num_frames: int = 6,
    hw: Tuple[int, int] = (64, 96),
) -> Path:
    """Create a minimal synthetic `edge_vos_v1` manifest with visible, occluded, and void-255 pixels."""
    h, w = hw
    rng = np.random.default_rng(202617)
    videos: List[Dict[str, Any]] = []
    for vi in range(num_videos):
        uid = f"w17_vid_{vi:02d}"
        img_dir = root / "images" / uid
        msk_dir = root / "masks" / uid
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)
        frames_meta = []
        for ti in range(num_frames):
            rgb = rng.integers(25, 230, size=(h, w, 3), dtype=np.uint8)
            mask = np.zeros((h, w), dtype=np.uint8)
            present: List[int] = []
            # Object 1 visible on all frames except occluded at ti == 3
            if ti != 3:
                y0 = min(h - 18, 8 + ti * 2)
                x0 = min(w - 22, 10 + ti * 3)
                mask[y0 : y0 + 16, x0 : x0 + 20] = 1
                present.append(1)
            # Object 2 appears on ti >= 1
            if ti >= 1:
                mask[h - 24 : h - 8, w - 28 : w - 8] = 2
                present.append(2)
            # Small DAVIS-style void-255 border stripe
            mask[0:3, :] = 255

            img_rel = f"images/{uid}/{ti:04d}.png"
            msk_rel = f"masks/{uid}/{ti:04d}.png"
            Image.fromarray(rgb, mode="RGB").save(root / img_rel)
            Image.fromarray(mask, mode="L").save(root / msk_rel)
            frames_meta.append(
                {
                    "frame_idx": ti,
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
    mpath = root / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    return mpath


# ---------------------------------------------------------------------------
# 1. Config Defaults & Backward-Compatible Zero-Touch Parity
# ---------------------------------------------------------------------------


def test_base_distill_yaml_wave17_defaults_off() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text(encoding="utf-8"))
    loss_cfg = cfg["loss"]
    eval_cfg = cfg["eval"]
    assert float(loss_cfg["iou_head_weight"]) == 0.0
    assert float(loss_cfg["iou_head_beta"]) == pytest.approx(0.1)
    assert float(loss_cfg["occ_head_weight"]) == 0.0
    assert float(loss_cfg["occ_head_focal_gamma"]) == pytest.approx(2.0)
    assert float(loss_cfg["distractor_margin_weight"]) == 0.0
    assert float(loss_cfg["distractor_margin"]) == pytest.approx(0.25)
    assert int(loss_cfg["distractor_topk"]) == 32
    assert eval_cfg["hmm_use_learned_occ"] is True
    assert str(eval_cfg["tta_scales"]) == "1.0"
    assert parse_eval_tta_scales(eval_cfg["tta_scales"]) == (1.0,)


def test_wave17_losses_off_exact_parity_and_ddp_zero_touch() -> None:
    torch.manual_seed(7)
    b, t, k, h, w = 2, 4, 3, 32, 32
    obj_logits = torch.randn(b, t, k, h, w, requires_grad=True)
    pred_iou = torch.sigmoid(torch.randn(b, t, k)).detach().requires_grad_(True)
    pred_occ = torch.randn(b, t, k, requires_grad=True)
    disc_s16 = torch.randn(b, t, 64, 2, 2, requires_grad=True)

    target_masks = torch.zeros(b, t, h, w, dtype=torch.long)
    target_masks[:, :, 4:14, 4:14] = 1
    target_masks[:, 1:, 18:28, 18:28] = 2
    has_prompt = torch.zeros(b, t, k, dtype=torch.bool)
    has_prompt[:, 0, 0] = True
    has_prompt[:, 0, 1] = True
    valid_objects = torch.tensor([[True, True, False], [True, True, True]])

    # Exact parity when Wave-17 heads present vs absent with weights == 0.0
    hard = HardVOSLoss()
    res_plain = hard(
        outputs={"obj_logits": obj_logits.detach().clone().requires_grad_(True)},
        target_masks=target_masks,
        has_prompt=has_prompt,
        valid_objects=valid_objects,
    )
    res_w17 = hard(
        outputs={
            "obj_logits": obj_logits,
            "pred_iou": pred_iou,
            "pred_occ": pred_occ,
            "disc_s16_feats": disc_s16,
        },
        target_masks=target_masks,
        has_prompt=has_prompt,
        valid_objects=valid_objects,
    )
    assert float(res_w17["loss"].item()) == pytest.approx(float(res_plain["loss"].item()), abs=1e-6)
    assert float(res_w17["loss_iou"].item()) == 0.0
    assert float(res_w17["loss_occ"].item()) == 0.0
    assert float(res_w17["loss_dist"].item()) == 0.0
    res_w17["loss"].backward()
    for name, ten in (("pred_iou", pred_iou), ("pred_occ", pred_occ), ("disc_s16", disc_s16)):
        assert ten.grad is not None, f"DDP static_graph violation: {name}.grad is None"
        assert float(ten.grad.abs().max().item()) == 0.0

    # All-prompt n_sup == 0 edge case STILL zero-touches Wave-17 heads
    all_prompt = torch.ones(b, t, k, dtype=torch.bool)
    obj2 = torch.randn(b, t, k, h, w, requires_grad=True)
    pi2 = torch.sigmoid(torch.randn(b, t, k)).detach().requires_grad_(True)
    po2 = torch.randn(b, t, k, requires_grad=True)
    ds2 = torch.randn(b, t, 64, 2, 2, requires_grad=True)
    hard_on = HardVOSLoss(iou_head_weight=0.5, occ_head_weight=0.5, distractor_margin_weight=0.5)
    res_ns0 = hard_on(
        outputs={"obj_logits": obj2, "pred_iou": pi2, "pred_occ": po2, "disc_s16_feats": ds2},
        target_masks=target_masks,
        has_prompt=all_prompt,
        valid_objects=valid_objects,
    )
    assert float(res_ns0["loss"].item()) == 0.0
    res_ns0["loss"].backward()
    for ten in (pi2, po2, ds2):
        assert ten.grad is not None
        assert float(ten.grad.abs().max().item()) == 0.0

    # DistillVOSLoss when HardVOSLoss is skipped (backbone_only_mode=True) STILL zero-touches Wave-17 heads
    crit = DistillVOSLoss(
        iou_head_weight=0.5,
        occ_head_weight=0.5,
        distractor_margin_weight=0.5,
        feat_weight=0.0,
        logit_weight=0.0,
        affinity_weight=0.0,
    )
    obj3 = torch.randn(b, t, k, h, w, requires_grad=True)
    pi3 = torch.sigmoid(torch.randn(b, t, k)).detach().requires_grad_(True)
    po3 = torch.randn(b, t, k, requires_grad=True)
    ds3 = torch.randn(b, t, 64, 2, 2, requires_grad=True)
    res_bb = crit(
        student_outputs={"obj_logits": obj3, "pred_iou": pi3, "pred_occ": po3, "disc_s16_feats": ds3},
        target_masks=target_masks,
        has_prompt=has_prompt,
        valid_objects=valid_objects,
        backbone_only_mode=True,
    )
    res_bb["loss"].backward()
    for ten in (pi3, po3, ds3):
        assert ten.grad is not None
        assert float(ten.grad.abs().max().item()) == 0.0


def test_wave17_loss_validation_errors() -> None:
    with pytest.raises(ValueError, match="iou_head_weight"):
        HardVOSLoss(iou_head_weight=-0.1)
    with pytest.raises(ValueError, match="iou_head_beta"):
        HardVOSLoss(iou_head_beta=0.0)
    with pytest.raises(ValueError, match="occ_head_weight"):
        HardVOSLoss(occ_head_weight=-0.2)
    with pytest.raises(ValueError, match="occ_head_focal_gamma"):
        HardVOSLoss(occ_head_focal_gamma=-1.0)
    with pytest.raises(ValueError, match="distractor_margin_weight"):
        HardVOSLoss(distractor_margin_weight=-0.1)
    with pytest.raises(ValueError, match="distractor_margin"):
        HardVOSLoss(distractor_margin=0.0)
    with pytest.raises(ValueError, match="distractor_topk"):
        HardVOSLoss(distractor_topk=0)

    b, t, k, h, w = 1, 3, 2, 16, 16
    obj = torch.zeros(b, t, k, h, w)
    tgt = torch.zeros(b, t, h, w, dtype=torch.long)
    tgt[:, :, 2:6, 2:6] = 1
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 0, 0] = True
    with pytest.raises(ValueError, match="pred_iou"):
        HardVOSLoss(iou_head_weight=0.5)(
            {"obj_logits": obj, "pred_iou": torch.zeros(b, t, k + 1)}, tgt, hp
        )
    with pytest.raises(ValueError, match="pred_occ"):
        HardVOSLoss(occ_head_weight=0.5)(
            {"obj_logits": obj, "pred_occ": torch.zeros(b, t)}, tgt, hp
        )
    with pytest.raises(ValueError, match="disc_s16_feats"):
        HardVOSLoss(distractor_margin_weight=0.5)(
            {"obj_logits": obj, "disc_s16_feats": torch.zeros(b, 64, 2, 2)}, tgt, hp
        )


# ---------------------------------------------------------------------------
# 2. Wave-17 `loss_iou` Supervision (Exact Formula, Void-255, Zero Leakage)
# ---------------------------------------------------------------------------


def test_loss_iou_exact_formula_void255_and_zero_leak() -> None:
    b, t, k, h, w = 1, 4, 3, 16, 16
    # Default background everywhere (negative obj_logits)
    obj_logits = torch.full((b, t, k, h, w), -5.0, requires_grad=True)
    # Construct deterministic mutually-exclusive predictions on detached copy, then copy
    with torch.no_grad():
        # t=1: obj 1 GT=[0:8, 0:8] (64px), pred=[0:8, 0:4] (32px) -> exact IoU = 32/64 = 0.5
        obj_logits[0, 1, 0, 0:8, 0:4] = +5.0
        # t=1: obj 2 is OCCLUDED (gt_vis==0), even though model predicts it -> MUST be excluded from loss_iou!
        obj_logits[0, 1, 1, 8:14, 8:14] = +5.0
        # t=2: obj 1 GT=[0:8, 0:8] with rows [0:4, :] marked VOID-255!
        # Non-void GT is [4:8, 0:8] (32px); pred is [0:8, 0:6] -> non-void pred is [4:8, 0:6] (24px)
        # Non-void inter=24, union=32 -> exact IoU = 24/32 = 0.75!
        obj_logits[0, 2, 0, 0:8, 0:6] = +5.0
        # t=3: obj 3 gets a mid-video prompt; obj 1 visible with exact match -> IoU = 1.0
        obj_logits[0, 3, 0, 0:8, 0:8] = +5.0
        obj_logits[0, 3, 2, 8:12, 8:12] = -5.0  # wrong on prompt frame, MUST NOT be supervised

    target_masks = torch.zeros(b, t, h, w, dtype=torch.long)
    target_masks[0, 0, 0:8, 0:8] = 1
    target_masks[0, 0, 8:12, 8:12] = 2
    target_masks[0, 1, 0:8, 0:8] = 1
    # obj 2 absent on t=1
    target_masks[0, 2, 0:8, 0:8] = 1
    target_masks[0, 2, 0:4, :] = 255  # void-255 stripe cuts obj 1 in half
    target_masks[0, 3, 0:8, 0:8] = 1
    target_masks[0, 3, 8:12, 8:12] = 3

    has_prompt = torch.zeros(b, t, k, dtype=torch.bool)
    has_prompt[0, 0, 0] = True
    has_prompt[0, 0, 1] = True
    has_prompt[0, 3, 2] = True  # mid-video prompt for obj 3
    valid_objects = torch.tensor([[True, True, True]])

    pred_iou = torch.full((b, t, k), 0.25, requires_grad=True)
    loss_fn = HardVOSLoss(
        ce_weight=0.0,
        dice_weight=0.0,
        bce_weight=0.0,
        aux_weight=0.0,
        iou_head_weight=1.0,
        iou_head_beta=0.1,
    )
    res = loss_fn(
        outputs={"obj_logits": obj_logits, "pred_iou": pred_iou},
        target_masks=target_masks,
        has_prompt=has_prompt,
        valid_objects=valid_objects,
    )

    # Exact hand-computed expected SmoothL1 over the 3 supervised visible (t, k) slots:
    #   (t=1, k=0): pred=0.25, gt=0.50
    #   (t=2, k=0): pred=0.25, gt=0.75
    #   (t=3, k=0): pred=0.25, gt=1.00
    expected = (
        F.smooth_l1_loss(torch.tensor(0.25), torch.tensor(0.50), beta=0.1)
        + F.smooth_l1_loss(torch.tensor(0.25), torch.tensor(0.75), beta=0.1)
        + F.smooth_l1_loss(torch.tensor(0.25), torch.tensor(1.00), beta=0.1)
    ) / 3.0
    assert float(res["loss_iou"].item()) == pytest.approx(float(expected.item()), abs=1e-6)
    res["loss"].backward()

    # Exact detached gt_iou: obj_logits must receive ZERO gradient from loss_iou!
    assert obj_logits.grad is None or float(obj_logits.grad.abs().max().item()) == 0.0
    g = pred_iou.grad
    assert g is not None
    # Strictly zero on t=0 prompts, occluded (t=1, k=1), unseen (t=1..2, k=2), and mid-video prompt (t=3, k=2)!
    assert float(g[0, 0, :].abs().max().item()) == 0.0
    assert float(g[0, 1, 1].item()) == 0.0
    assert float(g[0, 1, 2].item()) == 0.0
    assert float(g[0, 2, 1].item()) == 0.0
    assert float(g[0, 2, 2].item()) == 0.0
    assert float(g[0, 3, 1].item()) == 0.0
    assert float(g[0, 3, 2].item()) == 0.0
    # Strictly negative grad (pushing pred_iou UP from 0.25 toward 0.5/0.75/1.0) on visible (t=1..3, k=0)
    assert float(g[0, 1, 0].item()) < 0.0
    assert float(g[0, 2, 0].item()) < 0.0
    assert float(g[0, 3, 0].item()) < 0.0


def test_loss_iou_all_occluded_returns_zero_with_zero_grad() -> None:
    b, t, k, h, w = 1, 3, 2, 16, 16
    obj = torch.zeros(b, t, k, h, w, requires_grad=True)
    pred_iou = torch.full((b, t, k), 0.7, requires_grad=True)
    tgt = torch.zeros(b, t, h, w, dtype=torch.long)
    tgt[0, 0, 2:6, 2:6] = 1  # present ONLY on prompt frame t=0; absent on t=1,2!
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[0, 0, 0] = True
    res = HardVOSLoss(
        ce_weight=0.0, dice_weight=0.0, bce_weight=0.0, aux_weight=0.0, iou_head_weight=1.0
    )({"obj_logits": obj, "pred_iou": pred_iou}, tgt, hp)
    assert float(res["loss_iou"].item()) == 0.0
    res["loss"].backward()
    assert pred_iou.grad is not None
    assert float(pred_iou.grad.abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 3. Wave-17 `loss_occ` Supervision (Symmetric Calibration & Void Protection)
# ---------------------------------------------------------------------------


def test_loss_occ_symmetric_calibration_and_all_void_exclusion() -> None:
    b, t, k, h, w = 1, 4, 2, 16, 16
    obj = torch.zeros(b, t, k, h, w)
    pred_occ = torch.zeros(b, t, k, requires_grad=True)  # exact z=0 -> P(vis)=0.5
    tgt = torch.zeros(b, t, h, w, dtype=torch.long)
    tgt[0, 0, 2:6, 2:6] = 1
    tgt[0, 0, 8:12, 8:12] = 2
    # t=1: obj 1 visible (1), obj 2 occluded (0)
    tgt[0, 1, 2:6, 2:6] = 1
    # t=2: ENTIRE frame is void-255 -> MUST be excluded from loss_occ!
    tgt[0, 2, :, :] = 255
    # t=3: obj 1 occluded (0), obj 2 visible (1)
    tgt[0, 3, 8:12, 8:12] = 2

    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[0, 0, 0] = True
    hp[0, 0, 1] = True

    loss_fn = HardVOSLoss(
        ce_weight=0.0,
        dice_weight=0.0,
        bce_weight=0.0,
        aux_weight=0.0,
        occ_head_weight=1.0,
        occ_head_focal_gamma=2.0,
    )
    res = loss_fn({"obj_logits": obj, "pred_occ": pred_occ}, tgt, hp)
    # At z=0, BCE=ln(2), pt=0.5, (1-pt)^2 = 0.25 for BOTH y=1 and y=0!
    expected = 0.25 * float(np.log(2.0))
    assert float(res["loss_occ"].item()) == pytest.approx(expected, abs=1e-6)
    res["loss"].backward()
    g = pred_occ.grad
    assert g is not None
    # t=0 prompt frame and t=2 all-void frame MUST have exact 0.0 gradient
    assert float(g[0, 0, :].abs().max().item()) == 0.0
    assert float(g[0, 2, :].abs().max().item()) == 0.0
    # Exact anti-symmetry at z=0: visible (y=1) pulls logit UP (-g), occluded (y=0) pulls logit DOWN (+g)
    assert float(g[0, 1, 0].item()) == pytest.approx(-float(g[0, 1, 1].item()), abs=1e-6)
    assert float(g[0, 1, 0].item()) < 0.0
    assert float(g[0, 1, 1].item()) > 0.0
    assert float(g[0, 3, 0].item()) == pytest.approx(-float(g[0, 3, 1].item()), abs=1e-6)

    # Pure BCE mode (focal_gamma == 0.0)
    pred_occ_bce = torch.zeros(b, t, k, requires_grad=True)
    res_bce = HardVOSLoss(
        ce_weight=0.0,
        dice_weight=0.0,
        bce_weight=0.0,
        aux_weight=0.0,
        occ_head_weight=1.0,
        occ_head_focal_gamma=0.0,
    )({"obj_logits": obj, "pred_occ": pred_occ_bce}, tgt, hp)
    assert float(res_bce["loss_occ"].item()) == pytest.approx(float(np.log(2.0)), abs=1e-6)


# ---------------------------------------------------------------------------
# 4. Wave-17 `loss_dist` Hard-Distractor Cosine Margin Loss
# ---------------------------------------------------------------------------


def test_loss_dist_separates_lookalike_distractor_instances() -> None:
    b, t, k, h, w = 1, 2, 2, 64, 64  # s16 is 4x4
    h16, w16, d = 4, 4, 16
    obj = torch.zeros(b, t, k, h, w)
    tgt = torch.zeros(b, t, h, w, dtype=torch.long)
    # Obj 1 top-left quadrant, Obj 2 bottom-right quadrant (both visible at t=0,1)
    tgt[:, :, 0:32, 0:32] = 1
    tgt[:, :, 32:64, 32:64] = 2
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 0, :] = True

    # Adversarial init: Obj 1 & Obj 2 have IDENTICAL features (cos=1.0!), BG is orthogonal
    init_feat = torch.zeros(b, t, d, h16, w16)
    init_feat[:, :, 1, :, :] = 1.0  # BG axis e_1
    init_feat[:, :, 0, 0:2, 0:2] = 1.0
    init_feat[:, :, 1, 0:2, 0:2] = 0.0
    # Slight noise break so Obj 1 & Obj 2 gradients aren't perfectly symmetric-cancelled
    init_feat[:, :, 0, 2:4, 2:4] = 0.99
    init_feat[:, :, 2, 2:4, 2:4] = 0.14
    init_feat[:, :, 1, 2:4, 2:4] = 0.0
    disc = nn.Parameter(init_feat.clone())

    loss_fn = HardVOSLoss(
        ce_weight=0.0,
        dice_weight=0.0,
        bce_weight=0.0,
        aux_weight=0.0,
        distractor_margin_weight=1.0,
        distractor_margin=0.25,
        distractor_topk=4,
    )
    opt = torch.optim.SGD([disc], lr=0.5)
    loss0 = float(loss_fn({"obj_logits": obj, "disc_s16_feats": disc}, tgt, hp)["loss_dist"].item())
    assert loss0 > 0.20

    for _ in range(25):
        opt.zero_grad()
        res = loss_fn({"obj_logits": obj, "disc_s16_feats": disc}, tgt, hp)
        res["loss"].backward()
        opt.step()

    loss_end = float(loss_fn({"obj_logits": obj, "disc_s16_feats": disc}, tgt, hp)["loss_dist"].item())
    assert loss_end < 0.05
    # Verify inter-instance cosine similarity dropped sharply (< 0.75 vs ~0.99 initial)
    fn = F.normalize(disc[0, 1].detach(), dim=0)
    p1 = F.normalize(fn[:, 0:2, 0:2].mean(dim=(-2, -1)), dim=0)
    p2 = F.normalize(fn[:, 2:4, 2:4].mean(dim=(-2, -1)), dim=0)
    assert float(torch.dot(p1, p2).item()) < 0.75


def test_loss_dist_fallback_feat16_void255_tiny_and_degenerate_edges() -> None:
    b, t, k, h, w = 1, 2, 1, 64, 64
    h16, w16, d = 4, 4, 8
    obj = torch.zeros(b, t, k, h, w)
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 0, 0] = True

    # 1) Fallback to feat_16 + void-255 adversarial clone MUST be ignored!
    tgt = torch.zeros(b, t, h, w, dtype=torch.long)
    tgt[:, :, 0:16, 0:16] = 1        # s16 cell (0, 0) = FG
    tgt[:, :, 0:16, 16:32] = 255     # s16 cell (0, 1) = VOID-255
    feat16 = torch.zeros(b, t, d, h16, w16)
    feat16[:, :, 1, :, :] = 1.0      # non-void BG orthogonal (cos=0) -> satisfies margin 0.25!
    feat16[:, :, 0, 0, 0] = 1.0      # FG vector e_0
    feat16[:, :, 1, 0, 0] = 0.0
    feat16[:, :, 0, 0, 1] = 1.0      # VOID-255 cell holds EXACT clone e_0 (cos=1.0)!
    feat16[:, :, 1, 0, 1] = 0.0
    feat16.requires_grad_(True)

    loss_fn = HardVOSLoss(
        ce_weight=0.0,
        dice_weight=0.0,
        bce_weight=0.0,
        aux_weight=0.0,
        distractor_margin_weight=1.0,
        distractor_margin=0.25,
        distractor_topk=8,
    )
    res_void = loss_fn({"obj_logits": obj, "feat_16": feat16}, tgt, hp)
    # Because void-255 clone is excluded, max non-void neg sim is 0.0, pos_sim is 1.0 -> viol = relu(0 - 1 + 0.25) = 0!
    assert float(res_void["loss_dist"].item()) == pytest.approx(0.0, abs=1e-6)

    # Now make a NON-void BG pixel (0, 2) hold a near-clone (cos ~ 0.95) -> loss_dist > 0 & pushes apart on feat_16 fallback!
    feat16_bad = feat16.detach().clone()
    feat16_bad[:, :, 0, 0, 2] = 0.95
    feat16_bad[:, :, 1, 0, 2] = 0.31
    feat16_bad.requires_grad_(True)
    res_fb = loss_fn({"obj_logits": obj, "feat_16": feat16_bad}, tgt, hp)
    assert float(res_fb["loss_dist"].item()) > 0.0
    res_fb["loss"].backward()
    assert feat16_bad.grad is not None and float(feat16_bad.grad.abs().sum().item()) > 0.0

    # 2) Tiny 3x3 object rescued by _downsample_gt_tiny_safe at s16
    tgt_tiny = torch.zeros(b, t, h, w, dtype=torch.long)
    tgt_tiny[:, :, 2:5, 2:5] = 1  # only 9/256 = 3.5% of s16 cell -> rescued by max-pool fallback!
    disc_same = torch.ones(b, t, d, h16, w16, requires_grad=True)
    res_tiny = loss_fn({"obj_logits": obj, "disc_s16_feats": disc_same}, tgt_tiny, hp)
    assert float(res_tiny["loss_dist"].item()) == pytest.approx(0.25, abs=1e-5)

    # 3) Degenerate all-FG, all-BG, and exact-zero-vector features -> finite 0.0 & finite grads (zero NaN/Inf!)
    for name, tgt_edge, feat_edge in (
        ("all_fg", torch.ones(b, t, h, w, dtype=torch.long), torch.randn(b, t, d, h16, w16)),
        ("all_bg", torch.zeros(b, t, h, w, dtype=torch.long), torch.randn(b, t, d, h16, w16)),
        ("zero_vec", tgt, torch.zeros(b, t, d, h16, w16)),
    ):
        fe = feat_edge.clone().requires_grad_(True)
        r = loss_fn({"obj_logits": obj, "disc_s16_feats": fe}, tgt_edge, hp)
        assert torch.isfinite(r["loss"]), f"Non-finite loss on {name}"
        r["loss"].backward()
        assert fe.grad is not None and torch.isfinite(fe.grad).all(), f"Non-finite grad on {name}"


# ---------------------------------------------------------------------------
# 5. Learned `pred_occ`-Powered `HMM-Bayes` & Multi-Scale Streaming TTA
# ---------------------------------------------------------------------------


def test_parse_eval_tta_scales_valid_and_invalid() -> None:
    assert parse_eval_tta_scales(None) == (1.0,)
    assert parse_eval_tta_scales("") == (1.0,)
    assert parse_eval_tta_scales("1.0") == (1.0,)
    assert parse_eval_tta_scales("1.0,1.15") == (1.0, 1.15)
    assert parse_eval_tta_scales("0.85, 1.0, 1.25") == (0.85, 1.0, 1.25)
    assert parse_eval_tta_scales([1.0, 1.2]) == (1.0, 1.2)
    assert parse_eval_tta_scales(1.15) == (1.15,)

    for bad in ("0.0", "-0.5", "3.0", "1.0,1.0", "1.0,,1.15", "nan", "inf", True, []):
        with pytest.raises((ValueError, TypeError)):
            parse_eval_tta_scales(bad)  # type: ignore[arg-type]


def test_resize_video_for_tta_scale_alignment_and_tiny_prompt_rescue() -> None:
    frames = torch.randn(1, 3, 3, 96, 160)
    prompts = torch.zeros(1, 3, 2, 96, 160)
    # 1-pixel tiny prompt for obj 0 at t=0, normal box for obj 1 at t=1
    prompts[0, 0, 0, 11, 13] = 1.0
    prompts[0, 1, 1, 40:56, 60:80] = 1.0

    # scale=1.0 -> exact zero-copy identity
    f1, p1 = _resize_video_for_tta_scale(frames, prompts, 1.0)
    assert f1 is frames and p1 is prompts

    # Upscale 1.15 -> stride-16 aligned
    fu, pu = _resize_video_for_tta_scale(frames, prompts, 1.15)
    assert fu.shape[-2] % 16 == 0 and fu.shape[-1] % 16 == 0
    assert fu.shape[-2] > 96 and fu.shape[-1] > 160
    assert pu.shape[-2:] == fu.shape[-2:]

    # Downscale 0.5 & 0.75 -> centroid rescue preserves 1-pixel prompt without collapsing!
    for sc in (0.75, 0.5):
        fd, pd = _resize_video_for_tta_scale(frames, prompts, sc)
        assert fd.shape[-2] % 16 == 0 and fd.shape[-1] % 16 == 0
        assert float(pd[0, 0, 0].sum().item()) >= 1.0, f"Tiny prompt collapsed at scale={sc}"
        assert float(pd[0, 1, 1].sum().item()) >= 1.0
        # Empty slices remain strictly empty!
        assert float(pd[0, 0, 1].sum().item()) == 0.0
        assert float(pd[0, 2, :].sum().item()) == 0.0


def test_decode_multiscale_tta_streaming_parity_and_averaging() -> None:
    torch.manual_seed(17)
    t_len, kp1 = 6, 3
    orig_hw = (40, 56)
    dev = torch.device("cpu")

    # 1) Exact parity with full-tensor reference across heterogeneous scales + flips (HMM OFF & ON)
    passes = [
        torch.randn(t_len, kp1, 32, 48),
        torch.randn(t_len, kp1, 32, 48),
        torch.randn(t_len, kp1, 48, 64),
        torch.randn(t_len, kp1, 48, 64),
    ]
    flips = [False, True, False, True]
    occ_custom = torch.randn(t_len, kp1 - 1)

    # Full-tensor reference (`128M-P1-09` fix: resize logits to `orig_hw` BEFORE softmax)
    p_ref = torch.zeros((t_len, kp1, orig_hw[0], orig_hw[1]), dtype=torch.float32)
    for z, is_f in zip(passes, flips):
        z_u = torch.flip(z, dims=(-1,)) if is_f else z
        z_up = F.interpolate(z_u.float(), size=orig_hw, mode="bilinear", align_corners=False)
        p_up = F.softmax(z_up, dim=1)
        p_ref = p_ref + p_up / len(passes)
    ref_slots_raw = p_ref.argmax(dim=1).to(dtype=torch.uint8).numpy()

    got_slots_raw = decode_multiscale_tta_streaming(
        passes, flips, orig_hw, dev, eval_hmm_bayes=False, chunk_t=2
    )
    np.testing.assert_array_equal(got_slots_raw, ref_slots_raw)

    # With HMM-Bayes + heuristic presence logits (W25-CARBON-D3 eps=1e-30 + W25-DISTILL-3 area-scaled top-k)
    log_p_ref = torch.log(p_ref.clamp_min(1e-30))
    z_ref = log_p_ref - log_p_ref[:, :1]
    eff_topk_17 = max(1, min(orig_hw[0] * orig_hw[1], int(round(16.0 * (orig_hw[0] * orig_hw[1]) / (32.0 * 48.0)))))
    z_hmm_heur, _ = apply_hmm_bayes_to_multiobj_logits(
        z_ref, object_first_frames=[0, 1], stay_prob=0.80, gamma=0.50, thresh=0.50, presence_topk=eff_topk_17
    )
    ref_slots_heur = z_hmm_heur.argmax(dim=1).to(dtype=torch.uint8).numpy()
    got_slots_heur = decode_multiscale_tta_streaming(
        passes,
        flips,
        orig_hw,
        dev,
        eval_hmm_bayes=True,
        object_first_frames=[0, 1],
        hmm_stay_prob=0.80,
        hmm_gamma=0.50,
        hmm_thresh=0.50,
        hmm_presence_topk=16,
        chunk_t=2,
    )
    np.testing.assert_array_equal(got_slots_heur, ref_slots_heur)

    # With HMM-Bayes + explicit learned occ_logits_tk
    z_hmm_occ, _ = apply_hmm_bayes_to_multiobj_logits(
        z_ref,
        object_first_frames=[0, 1],
        occ_logits_tk=occ_custom,
        stay_prob=0.85,
        gamma=0.75,
        thresh=0.50,
    )
    ref_slots_occ = z_hmm_occ.argmax(dim=1).to(dtype=torch.uint8).numpy()
    got_slots_occ = decode_multiscale_tta_streaming(
        passes,
        flips,
        orig_hw,
        dev,
        eval_hmm_bayes=True,
        occ_logits_tk=occ_custom,
        object_first_frames=[0, 1],
        hmm_stay_prob=0.85,
        hmm_gamma=0.75,
        hmm_thresh=0.50,
        chunk_t=2,
    )
    np.testing.assert_array_equal(got_slots_occ, ref_slots_occ)

    # 2) Exact parity between decode_hflip_tta_streaming and decode_multiscale_tta_streaming at same res
    hflip_occ = decode_hflip_tta_streaming(
        passes[0],
        passes[1],
        (32, 48),
        dev,
        eval_hmm_bayes=True,
        occ_logits_tk=occ_custom,
        object_first_frames=[0, 1],
        hmm_stay_prob=0.85,
        hmm_gamma=0.75,
        hmm_thresh=0.50,
        chunk_t=2,
    )
    ms_occ = decode_multiscale_tta_streaming(
        [passes[0], passes[1]],
        [False, True],
        (32, 48),
        dev,
        eval_hmm_bayes=True,
        occ_logits_tk=occ_custom,
        object_first_frames=[0, 1],
        hmm_stay_prob=0.85,
        hmm_gamma=0.75,
        hmm_thresh=0.50,
        chunk_t=2,
    )
    np.testing.assert_array_equal(hflip_occ, ms_occ)


class _HallucinatingWave17MockModel(nn.Module):
    """Mock Wave-17 model that hallucinates spatial FG on occluded frames while `pred_occ` knows truth."""

    def __init__(self, *, emit_occ: bool = True, corrupt_occ_nan: bool = False) -> None:
        super().__init__()
        self.emit_occ = emit_occ
        self.corrupt_occ_nan = corrupt_occ_nan
        self.clear_calls = 0
        self.predict_shapes: List[Tuple[int, int]] = []
        self._last_predict_occ: Optional[torch.Tensor] = None
        self._last_predict_iou: Optional[torch.Tensor] = None

    def clear_static_filter_cache(self) -> None:
        self.clear_calls += 1

    @torch.no_grad()
    def predict_video(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        window_size: int = 8,
    ) -> torch.Tensor:
        del has_prompt, valid_objects, window_size
        b, t, _, h, w = frames.shape
        k = prompt_masks.shape[2]
        self.predict_shapes.append((h, w))
        # Always predict a confident FG box at the frame-0 prompt region (hallucinating on occluded t=2..4!)
        base_mask = prompt_masks[:, 0]  # [B, K, H, W]
        logits = torch.zeros((b, t, k + 1, h, w), dtype=torch.float32, device=frames.device)
        # Moderate positive logit (+1.0 -> sigmoid ~ 0.73) on box on ALL frames (including occluded t=2..4)
        for ti in range(t):
            logits[:, ti, 1:] = torch.where(base_mask > 0.5, torch.full_like(base_mask, 1.0), torch.full_like(base_mask, -4.0))
        if self.emit_occ:
            # Ground-truth visibility: visible on t=0,1,5,6; occluded on t=2,3,4
            occ = torch.full((b, t, k), +6.0, dtype=torch.float32, device=frames.device)
            occ[:, 2:5, :] = -8.0
            if self.corrupt_occ_nan:
                occ[:, 3, :] = float("nan")
            self._last_predict_occ = occ
            self._last_predict_iou = torch.full((b, t, k), 0.9, dtype=torch.float32, device=frames.device)
        else:
            self._last_predict_occ = None
            self._last_predict_iou = None
        return logits


def test_learned_pred_occ_hmm_bayes_across_single_hflip_and_multiscale() -> None:
    evaluate_video_predictions, aggregate_dataset_metrics = get_vos_metrics_funcs()
    t_len, h, w = 7, 64, 96
    gt = np.zeros((t_len, h, w), dtype=np.uint8)
    for ti in (0, 1, 5, 6):
        gt[ti, 16:40, 24:56] = 1
    # Frames t=2,3,4 are occluded (GT is empty!), while mock model hallucinates FG box there.
    prompt_masks = torch.zeros((t_len, 1, h, w), dtype=torch.float32)
    prompt_masks[0, 0, 16:40, 24:56] = 1.0
    has_prompt = torch.zeros((t_len, 1), dtype=torch.bool)
    has_prompt[0, 0] = True
    item = {
        "uid": "occ_test",
        "dataset": "mose",
        "frames": torch.zeros((t_len, 3, h, w), dtype=torch.float32),
        "prompt_masks": prompt_masks,
        "has_prompt": has_prompt,
        "object_ids": [1],
        "object_first_frame_idx": {1: 0},
        "orig_hw": (h, w),
        "gt_masks_native": gt,
    }
    dev = torch.device("cpu")

    for mode_name, extra in (
        ("single", dict(eval_tta_hflip=False, eval_tta_scales="1.0")),
        ("hflip", dict(eval_tta_hflip=True, eval_tta_scales="1.0")),
        ("multiscale_hflip", dict(eval_tta_hflip=True, eval_tta_scales="1.0,1.25")),
    ):
        # Heuristic HMM (hmm_use_learned_occ=False) CANNOT suppress hallucinated +1.0 box -> misses t=2..4!
        m_heur = _HallucinatingWave17MockModel(emit_occ=True)
        res_h, _ = _infer_video_items(
            m_heur,
            [item],
            dev,
            None,
            8,
            evaluate_video_predictions,
            eval_hmm_bayes=True,
            hmm_stay_prob=0.80,
            hmm_gamma=0.75,
            hmm_use_learned_occ=False,
            **extra,
        )
        jf_heur = float(aggregate_dataset_metrics(res_h)["JF_mean"])

        # Learned pred_occ HMM (hmm_use_learned_occ=True) suppresses occluded t=2..4 cleanly -> ~1.0 J&F!
        m_occ = _HallucinatingWave17MockModel(emit_occ=True)
        res_o, _ = _infer_video_items(
            m_occ,
            [item],
            dev,
            None,
            8,
            evaluate_video_predictions,
            eval_hmm_bayes=True,
            hmm_stay_prob=0.80,
            hmm_gamma=0.75,
            hmm_use_learned_occ=True,
            **extra,
        )
        jf_occ = float(aggregate_dataset_metrics(res_o)["JF_mean"])
        assert jf_occ > jf_heur + 0.35, f"Mode {mode_name}: expected learned occ to crush heuristic ({jf_occ} vs {jf_heur})"
        assert jf_occ > 0.95, f"Mode {mode_name}: expected near-perfect occlusion suppression, got {jf_occ}"

        if mode_name == "multiscale_hflip":
            # 2 scales x 2 flips = 4 passes; clear_static_filter_cache called once per scale (=2)!
            assert len(m_occ.predict_shapes) == 4
            assert m_occ.predict_shapes[0] == (64, 96)
            assert m_occ.predict_shapes[2] == (80, 128)
            assert m_occ.clear_calls == 2

    # Non-Wave-17 (emit_occ=False) AND NaN-corrupted _last_predict_occ fall back cleanly to heuristic!
    for m_fb in (
        _HallucinatingWave17MockModel(emit_occ=False),
        _HallucinatingWave17MockModel(emit_occ=True, corrupt_occ_nan=True),
    ):
        assert _extract_learned_occ_logits(m_fb, t_len, 1, dev) is None
        res_fb, _ = _infer_video_items(
            m_fb,
            [item],
            dev,
            None,
            8,
            evaluate_video_predictions,
            eval_hmm_bayes=True,
            hmm_use_learned_occ=True,
            eval_tta_scales="1.0,1.25",
        )
        assert float(aggregate_dataset_metrics(res_fb)["JF_mean"]) > 0.4


# ---------------------------------------------------------------------------
# 6. End-to-End `train_distill.py` CPU CLI Smoke + `last.ckpt` `ref_hw` Fix
# ---------------------------------------------------------------------------


def test_e2e_train_distill_wave17_cpu_and_last_ckpt_ref_hw(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    manifest = _make_tiny_vos_manifest(data_root, num_videos=2, num_frames=6, hw=(64, 96))

    cfg_path = tmp_path / "w17_smoke.yaml"
    cfg_data = {
        "_base_": str(REPO_ROOT / "configs" / "base_distill.yaml"),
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
        "model": {
            "arch": "toy_video_vos_w17",
            "window_t": 8,
        },
        "teacher": {
            "enabled": True,
            "model_id": "mock",
            "compile_mode": "none",
            "features_only": False,
        },
        "train": {
            "bf16": False,
            "compile_mode": "none",
            "batch_size": 1,
            "grad_accum": 1,
            "time_budget_sec": 0,
            "total_steps": 2,
            "log_every": 1,
            "save_every": 1,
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

    # Run 1: ALL Wave-17 features ON + explicit --ref-hw 48 80
    run_on = tmp_path / "run_on"
    cmd_on = [
        sys.executable,
        "-m",
        "src.train_distill",
        "--config",
        str(cfg_path),
        "--run-dir",
        str(run_on),
        "--ref-hw",
        "48",
        "80",
        "--iou-head-weight",
        "0.25",
        "--occ-head-weight",
        "0.25",
        "--distractor-margin-weight",
        "0.15",
        "--eval-hmm-bayes",
        "--hmm-use-learned-occ",
        "true",
        "--eval-tta-hflip",
        "--eval-tta-scales",
        "1.0,1.25",
        "--final-full-eval",
    ]
    proc_on = subprocess.run(cmd_on, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
    assert proc_on.returncode == 0, f"STDOUT:\n{proc_on.stdout}\nSTDERR:\n{proc_on.stderr}"

    summary = json.loads((run_on / "summary.json").read_text(encoding="utf-8"))
    assert summary["nan_skips"] == 0
    assert summary["steps_completed"] == 2
    assert summary["iou_head_weight"] == pytest.approx(0.25)
    assert summary["occ_head_weight"] == pytest.approx(0.25)
    assert summary["distractor_margin_weight"] == pytest.approx(0.15)
    assert summary["hmm_use_learned_occ"] is True
    assert summary["eval_tta_hflip"] is True
    assert summary["eval_tta_scales"] == [1.0, 1.25]
    assert summary["ref_hw"] == [48, 80]
    assert summary["window_t"] == 8
    assert "davis17" in summary["final_evals"]

    # Check metrics.jsonl recorded finite Wave-17 losses
    train_recs = [
        json.loads(line)
        for line in (run_on / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(train_recs) >= 2
    for rec in train_recs:
        assert rec["loss_iou"] > 0.0
        assert rec["loss_occ"] > 0.0
        assert rec["loss_dist"] >= 0.0

    # Deliverable 3 (#454 nit): `last.ckpt` MUST persist top-level `ref_hw` & `window_t`
    last_ckpt_path = run_on / "last.ckpt"
    assert last_ckpt_path.is_file()
    last_ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=True)
    assert last_ckpt["ref_hw"] == [48, 80]
    assert last_ckpt["window_t"] == 8

    # Standalone copied last.ckpt (NO sibling JSON!) MUST still resolve ref_hw=(48, 80)!
    isolated_dir = tmp_path / "isolated_ckpt_only"
    isolated_dir.mkdir(parents=True, exist_ok=True)
    standalone_last = isolated_dir / "last.ckpt"
    shutil.copy2(last_ckpt_path, standalone_last)
    loaded_standalone = torch.load(standalone_last, map_location="cpu", weights_only=True)
    assert _infer_warmstart_ref_hw(loaded_standalone, ckpt_path=standalone_last) == (48, 80)

    # Run 2: Wave-17 model with ALL Wave-17 losses OFF (0.0) -> exact 0.0 Wave-17 losses, 0 NaNs
    run_off = tmp_path / "run_off"
    cmd_off = [
        sys.executable,
        "-m",
        "src.train_distill",
        "--config",
        str(cfg_path),
        "--run-dir",
        str(run_off),
        "--iou-head-weight",
        "0.0",
        "--occ-head-weight",
        "0.0",
        "--distractor-margin-weight",
        "0.0",
    ]
    proc_off = subprocess.run(cmd_off, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
    assert proc_off.returncode == 0, f"STDOUT:\n{proc_off.stdout}\nSTDERR:\n{proc_off.stderr}"
    sum_off = json.loads((run_off / "summary.json").read_text(encoding="utf-8"))
    assert sum_off["nan_skips"] == 0
    assert sum_off["eval_tta_scales"] == [1.0]
    recs_off = [
        json.loads(line)
        for line in (run_off / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for rec in recs_off:
        assert rec["loss_iou"] == 0.0
        assert rec["loss_occ"] == 0.0
        assert rec["loss_dist"] == 0.0


def test_loss_dist_non_w17_survives_teacher_drop_and_pure_gt(tmp_path: Path) -> None:
    """Regression test (#479): non-Wave-17 `feat_16` fallback MUST keep `loss_dist > 0`
    after `teacher_stop_frac` AND under `--teacher none` Pure-GT without running projectors."""
    from src.losses import FeatureProjectorBank
    from src.train_distill import DistillTrainWrapper, _ToyVideoVOSForTests

    # 1. Unit check: DistillTrainWrapper decouples student `return_features` from `run_projectors`
    student = _ToyVideoVOSForTests()
    projs = FeatureProjectorBank({"feat_16": 96}, {"feat_16": 64}, scales=("feat_16",))
    proj_calls = {"n": 0}
    orig_proj_fwd = projs.forward

    def _counting_fwd(*args: Any, **kwargs: Any) -> Dict[str, torch.Tensor]:
        proj_calls["n"] += 1
        return orig_proj_fwd(*args, **kwargs)

    projs.forward = _counting_fwd  # type: ignore[method-assign]
    wrap = DistillTrainWrapper(student=student, projectors=projs)
    frames = torch.randn(1, 4, 3, 64, 96)
    pm = torch.zeros(1, 4, 2, 64, 96)
    pm[0, 0, 0, 8:24, 8:24] = 1.0
    hp = torch.zeros(1, 4, 2, dtype=torch.bool)
    hp[0, 0, 0] = True
    out_s2, proj_s2 = wrap(
        frames, pm, hp, return_aux=True, return_features=True, run_projectors=False
    )
    assert "feat_16" in out_s2, "Student must still expose feat_16 when return_features=True"
    assert proj_calls["n"] == 0, "Projectors must NOT run when run_projectors=False"
    assert proj_s2 is not None and "_ddp_zero" in proj_s2 and len(proj_s2) == 1

    # 2. E2E CLI on non-Wave-17 `toy_video_vos`: post-teacher-drop AND `--teacher none` Pure-GT
    data_root = tmp_path / "data"
    manifest = _make_tiny_vos_manifest(data_root, num_videos=2, num_frames=6, hw=(64, 96))
    cfg_path = tmp_path / "w17_nonw17_dist.yaml"
    cfg_data = {
        "_base_": str(REPO_ROOT / "configs" / "base_distill.yaml"),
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
        "model": {"arch": "toy_video_vos", "window_t": 8},
        "teacher": {"enabled": True, "model_id": "mock", "compile_mode": "none", "features_only": True},
        "train": {
            "bf16": False,
            "compile_mode": "none",
            "batch_size": 1,
            "grad_accum": 1,
            "time_budget_sec": 0,
            "total_steps": 4,
            "log_every": 1,
            "save_every": 0,
            "val_every": 0,
            "val_every_sec": 0,
            "save_every_sec": 0,
        },
        "eval": {
            "val_davis_manifest": "",
            "val_mose_manifest": "",
            "val_ytvos_manifest": "",
            "val_autolabel_manifest": "",
            "val_autolabel_v2_manifest": "",
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["DISTILL_VOS_ENV_ROOT"] = str(tmp_path / "env_root")
    env["TMPDIR"] = str(tmp_path / "env_root" / "tmp")
    (tmp_path / "env_root" / "tmp").mkdir(parents=True, exist_ok=True)

    # Case A: teacher drops at 0.50 (steps 1-2 S1 feat>0, steps 3-4 S2 feat==0) -> loss_dist > 0 on ALL 4 steps!
    run_drop = tmp_path / "run_drop"
    proc_drop = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train_distill",
            "--config",
            str(cfg_path),
            "--run-dir",
            str(run_drop),
            "--teacher-stop-frac",
            "0.5",
            "--distractor-margin-weight",
            "0.20",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_drop.returncode == 0, f"STDOUT:\n{proc_drop.stdout}\nSTDERR:\n{proc_drop.stderr}"
    sum_drop = json.loads((run_drop / "summary.json").read_text(encoding="utf-8"))
    assert sum_drop["nan_skips"] == 0
    recs_drop = [
        json.loads(line)
        for line in (run_drop / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(recs_drop) == 4
    assert recs_drop[0]["loss_feat"] > 0.0 and recs_drop[1]["loss_feat"] > 0.0
    assert recs_drop[2]["loss_feat"] == 0.0 and recs_drop[3]["loss_feat"] == 0.0
    for idx, rec in enumerate(recs_drop):
        assert rec["loss_dist"] > 0.0, f"Step {idx + 1} lost loss_dist after teacher drop: {rec}"

    # Case B: Pure-GT (`--teacher none`) -> loss_dist > 0 from step 1!
    run_pgt = tmp_path / "run_pgt"
    proc_pgt = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train_distill",
            "--config",
            str(cfg_path),
            "--run-dir",
            str(run_pgt),
            "--teacher",
            "none",
            "--total-steps",
            "2",
            "--distractor-margin-weight",
            "0.20",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_pgt.returncode == 0, f"STDOUT:\n{proc_pgt.stdout}\nSTDERR:\n{proc_pgt.stderr}"
    sum_pgt = json.loads((run_pgt / "summary.json").read_text(encoding="utf-8"))
    assert sum_pgt["nan_skips"] == 0
    recs_pgt = [
        json.loads(line)
        for line in (run_pgt / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(recs_pgt) == 2
    for idx, rec in enumerate(recs_pgt):
        assert rec["loss_feat"] == 0.0
        assert rec["loss_dist"] > 0.0, f"Pure-GT step {idx + 1} had zero loss_dist: {rec}"

