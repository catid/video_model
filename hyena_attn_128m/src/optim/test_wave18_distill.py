"""Wave-18 CPU unit, regression, and adversarial tests for:
  1. SAM-2.1 Multi-Mask Oracle Winner-Takes-All Loss (`--multimask-oracle-weight`,
     `multimask_logits [B,T,K,M,Hm,Wm]` + all-`M` `multimask_iou [B,T,K,M]` SmoothL1
     calibration, strict void-255 & prompt isolation, `DDP(static_graph=True)` zero-touch).
  2. Born-Again / Cross-Family Frozen-Champion Logit Self-Distillation (`--self-kd-ckpt`,
     `--self-kd-arch`, `--self-kd-logit-weight`, `--self-kd-temp`: `ref_hw`/`window_t`
     auto-preservation, frozen `eval()`/`no_grad`, clean VRAM release at `teacher_stop_frac`,
     compatible both with SAM-2.1 `features_only` AND standalone `--teacher none`).
  3. Training-Time Short-FIFO (`--train-fifo-size 0`) wiring & `--ema-mode hexa_swa`
     (`power_s010..s03` + `swa_75/85/90` 7-shadow tracker).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.losses.distill_loss import DistillVOSLoss, HardVOSLoss
from src.optim.ema import MultiEMATracker, hexa_swa_ema_configs
from src.train_distill import (
    _ToyWave17VideoVOSForTests,
    _apply_ema_mode_override,
    build_self_kd_teacher_module,
    build_student_model,
)


def _make_tiny_vos_manifest(
    root: Path,
    *,
    num_videos: int = 2,
    num_frames: int = 6,
    hw: Tuple[int, int] = (64, 96),
) -> Path:
    """Create a minimal synthetic `edge_vos_v1` manifest with visible, occluded, and void-255 pixels."""
    h, w = hw
    rng = np.random.default_rng(202618)
    videos: List[Dict[str, Any]] = []
    for vi in range(num_videos):
        uid = f"w18_vid_{vi:02d}"
        img_dir = root / "images" / uid
        msk_dir = root / "masks" / uid
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)
        frames_meta = []
        for ti in range(num_frames):
            rgb = rng.integers(25, 230, size=(h, w, 3), dtype=np.uint8)
            mask = np.zeros((h, w), dtype=np.uint8)
            present: List[int] = []
            if ti != 3:
                y0 = min(h - 18, 8 + ti * 2)
                x0 = min(w - 22, 10 + ti * 3)
                mask[y0 : y0 + 16, x0 : x0 + 20] = 1
                present.append(1)
            if ti >= 1:
                mask[h - 24 : h - 8, w - 28 : w - 8] = 2
                present.append(2)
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
# 1. YAML Defaults, Validation & DDP(static_graph=True) Zero-Touch Parity
# ---------------------------------------------------------------------------


def test_base_distill_yaml_wave18_defaults_off() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text(encoding="utf-8"))
    assert int(cfg["model"]["train_fifo_size"]) == 0
    assert float(cfg["loss"]["multimask_oracle_weight"]) == 0.0
    assert float(cfg["loss"]["multimask_iou_weight"]) == pytest.approx(0.5)
    assert float(cfg["loss"]["multimask_iou_beta"]) == pytest.approx(0.1)
    skd = cfg["self_kd"]
    assert str(skd["ckpt"]) == ""
    assert str(skd["arch"]) == ""
    assert float(skd["logit_weight"]) == 0.0
    assert float(skd["temperature"]) == pytest.approx(2.0)


def test_multimask_off_exact_parity_and_ddp_zero_touch() -> None:
    torch.manual_seed(18)
    b, t, k, m, h, w = 2, 4, 2, 3, 32, 32
    h4, w4 = 8, 8
    obj = torch.randn(b, t, k, h, w, requires_grad=True)
    mm_logits = torch.randn(b, t, k, m, h4, w4, requires_grad=True)
    mm_iou = torch.sigmoid(torch.randn(b, t, k, m)).detach().requires_grad_(True)
    tgt = torch.zeros(b, t, h, w, dtype=torch.long)
    tgt[:, :, 4:16, 4:16] = 1
    tgt[:, 1:, 16:28, 16:28] = 2
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 0, :] = True

    hard = HardVOSLoss()
    res_plain = hard(
        {"obj_logits": obj.detach().clone().requires_grad_(True)}, tgt, hp
    )
    res_mm = hard(
        {"obj_logits": obj, "multimask_logits": mm_logits, "multimask_iou": mm_iou}, tgt, hp
    )
    assert float(res_mm["loss"].item()) == pytest.approx(float(res_plain["loss"].item()), abs=1e-6)
    assert float(res_mm["loss_multimask"].item()) == 0.0
    assert float(res_mm["loss_multimask_iou"].item()) == 0.0
    res_mm["loss"].backward()
    for name, ten in (("multimask_logits", mm_logits), ("multimask_iou", mm_iou)):
        assert ten.grad is not None, f"DDP static_graph violation: {name}.grad is None"
        assert float(ten.grad.abs().max().item()) == 0.0

    # Also zero-touch when n_sup == 0, backbone_only_mode=True, and multimask_iou_weight == 0.0
    for mode in ("all_prompt", "backbone_only", "iou_w_zero"):
        o2 = torch.randn(b, t, k, h, w, requires_grad=True)
        ml2 = torch.randn(b, t, k, m, h4, w4, requires_grad=True)
        mi2 = torch.sigmoid(torch.randn(b, t, k, m)).detach().requires_grad_(True)
        if mode == "all_prompt":
            r2 = HardVOSLoss(multimask_oracle_weight=0.5)(
                {"obj_logits": o2, "multimask_logits": ml2, "multimask_iou": mi2},
                tgt,
                torch.ones(b, t, k, dtype=torch.bool),
            )
            r2["loss"].backward()
            assert ml2.grad is not None and float(ml2.grad.abs().max().item()) == 0.0
            assert mi2.grad is not None and float(mi2.grad.abs().max().item()) == 0.0
        elif mode == "backbone_only":
            crit = DistillVOSLoss(multimask_oracle_weight=0.5, feat_weight=0.0, logit_weight=0.0, affinity_weight=0.0)
            r2 = crit(
                {"obj_logits": o2, "multimask_logits": ml2, "multimask_iou": mi2},
                target_masks=tgt,
                has_prompt=hp,
                backbone_only_mode=True,
            )
            r2["loss"].backward()
            assert ml2.grad is not None and float(ml2.grad.abs().max().item()) == 0.0
            assert mi2.grad is not None and float(mi2.grad.abs().max().item()) == 0.0
        else:
            r2 = HardVOSLoss(multimask_oracle_weight=0.5, multimask_iou_weight=0.0)(
                {"obj_logits": o2, "multimask_logits": ml2, "multimask_iou": mi2},
                tgt,
                hp,
            )
            r2["loss"].backward()
            assert ml2.grad is not None and float(ml2.grad.abs().sum().item()) > 0.0
            assert mi2.grad is not None and float(mi2.grad.abs().max().item()) == 0.0


def test_multimask_validation_errors() -> None:
    with pytest.raises(ValueError, match="multimask_oracle_weight"):
        HardVOSLoss(multimask_oracle_weight=-0.1)
    with pytest.raises(ValueError, match="multimask_iou_weight"):
        HardVOSLoss(multimask_iou_weight=-0.1)
    with pytest.raises(ValueError, match="multimask_iou_beta"):
        HardVOSLoss(multimask_iou_beta=0.0)

    b, t, k, h, w = 1, 3, 2, 16, 16
    obj = torch.zeros(b, t, k, h, w)
    tgt = torch.zeros(b, t, h, w, dtype=torch.long)
    tgt[:, :, 2:6, 2:6] = 1
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 0, 0] = True
    with pytest.raises(ValueError, match="multimask_logits"):
        HardVOSLoss(multimask_oracle_weight=0.5)(
            {"obj_logits": obj, "multimask_logits": torch.zeros(b, t, k, 4, 4)}, tgt, hp
        )
    with pytest.raises(ValueError, match="multimask_iou"):
        HardVOSLoss(multimask_oracle_weight=0.5)(
            {
                "obj_logits": obj,
                "multimask_logits": torch.zeros(b, t, k, 3, 4, 4),
                "multimask_iou": torch.zeros(b, t, k, 2),
            },
            tgt,
            hp,
        )


# ---------------------------------------------------------------------------
# 2. SAM-2.1 Multi-Mask WTA Oracle Loss & All-M IoU Calibration
# ---------------------------------------------------------------------------


def test_multimask_wta_oracle_winner_occluded_void255_and_all_m_iou() -> None:
    b, t, k, m, h, w = 1, 4, 2, 3, 32, 32
    h4, w4 = 8, 8
    obj = torch.zeros(b, t, k, h, w)
    tgt = torch.zeros(b, t, h, w, dtype=torch.long)
    # t=0: prompts for obj 1 & 2
    tgt[0, 0, 0:16, 0:16] = 1
    tgt[0, 0, 16:32, 16:32] = 2
    # t=1: obj 1 visible [0:16, 0:16] (-> [0:4, 0:4] at h4,w4 = 16px); obj 2 OCCLUDED (gt_vis == 0)
    tgt[0, 1, 0:16, 0:16] = 1
    # t=2: obj 1 visible [0:16, 0:16], with top half [0:8, :] marked VOID-255 (-> [0:2, :] void at h4,w4!)
    tgt[0, 2, 0:16, 0:16] = 1
    tgt[0, 2, 0:8, :] = 255
    # t=3: ENTIRE frame VOID-255 -> MUST receive 0.0 gradient!
    tgt[0, 3, :, :] = 255

    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[0, 0, :] = True

    mm_logits = torch.full((b, t, k, m, h4, w4), -4.0, requires_grad=True)
    with torch.no_grad():
        # t=1, obj 1: m=0 predicts wrong quadrant (IoU=0.0), m=1 predicts EXACT [0:4, 0:4] (IoU=1.0 -> WTA WINNER!),
        #             m=2 predicts half [0:4, 0:2] (IoU=0.5)
        mm_logits[0, 1, 0, 0, 4:8, 4:8] = +4.0
        mm_logits[0, 1, 0, 1, 0:4, 0:4] = +2.0  # imperfect confidence so gradient > 0, still best mask!
        mm_logits[0, 1, 0, 2, 0:4, 0:2] = +4.0
        # t=1, obj 2 (OCCLUDED): all 3 heads wrongly hallucinate -> ALL 3 must get push-down gradient!
        mm_logits[0, 1, 1, :, 4:6, 4:6] = +3.0
        # t=2, obj 1 (non-void GT is [2:4, 0:4] = 8px):
        #   m=0 predicts [0:4, 0:2] -> non-void [2:4, 0:2] (4px) -> exact non-void IoU = 4/8 = 0.5
        #   m=1 predicts [2:4, 0:4] -> non-void [2:4, 0:4] (8px) -> exact non-void IoU = 8/8 = 1.0
        #   m=2 predicts empty -> IoU = 0.0
        mm_logits[0, 2, 0, 0, 0:4, 0:2] = +4.0
        mm_logits[0, 2, 0, 1, 2:4, 0:4] = +2.0

    mm_iou = torch.full((b, t, k, m), 0.25, requires_grad=True)
    loss_fn = HardVOSLoss(
        ce_weight=0.0,
        dice_weight=0.0,
        bce_weight=0.0,
        aux_weight=0.0,
        multimask_oracle_weight=1.0,
        multimask_iou_weight=0.5,
        multimask_iou_beta=0.1,
    )
    res = loss_fn({"obj_logits": obj, "multimask_logits": mm_logits, "multimask_iou": mm_iou}, tgt, hp)
    # Exact hand-computed all-M IoU SmoothL1 over the 2 visible slots (t=1,k=0) and (t=2,k=0):
    #   (t=1,k=0): gt_iou = [0.0, 1.0, 0.5]
    #   (t=2,k=0): gt_iou = [0.5, 1.0, 0.0]
    gt_ious = torch.tensor([0.0, 1.0, 0.5, 0.5, 1.0, 0.0])
    exp_mm_iou = F.smooth_l1_loss(torch.full_like(gt_ious, 0.25), gt_ious, beta=0.1, reduction="mean")
    assert float(res["loss_multimask_iou"].item()) == pytest.approx(float(exp_mm_iou.item()), abs=1e-6)

    res["loss"].backward()
    gl = mm_logits.grad
    gi = mm_iou.grad
    assert gl is not None and gi is not None

    # t=0 prompt frame & t=3 all-void frame -> exact 0.0 grad on BOTH logits and IoU!
    assert float(gl[0, 0].abs().max().item()) == 0.0
    assert float(gl[0, 3].abs().max().item()) == 0.0
    assert float(gi[0, 0].abs().max().item()) == 0.0
    assert float(gi[0, 3].abs().max().item()) == 0.0

    # t=1, obj 1 (visible): WTA selected ONLY m=1 -> m=1 grad > 0, m=0 and m=2 exact 0.0 (zero IoU leak!)
    assert float(gl[0, 1, 0, 1].abs().sum().item()) > 0.0
    assert float(gl[0, 1, 0, 0].abs().max().item()) == 0.0
    assert float(gl[0, 1, 0, 2].abs().max().item()) == 0.0

    # t=1, obj 2 (occluded): ALL 3 masks receive gradient to suppress hallucination, while IoU head gets 0.0!
    for mi in range(m):
        assert float(gl[0, 1, 1, mi].abs().sum().item()) > 0.0
    assert float(gi[0, 1, 1].abs().max().item()) == 0.0

    # t=2, obj 1 (void-255 top rows [0:2, :]): void pixels MUST have exact 0.0 grad on winning mask m=1!
    assert float(gl[0, 2, 0, 1, 0:2, :].abs().max().item()) == 0.0
    assert float(gl[0, 2, 0, 1, 2:4, :].abs().sum().item()) > 0.0

    # ALL 3 IoU heads on visible (t=1, k=0) received calibrated signs (0.25 > 0.0 -> +grad; 0.25 < 1.0/0.5 -> -grad)!
    assert float(gi[0, 1, 0, 0].item()) > 0.0
    assert float(gi[0, 1, 0, 1].item()) < 0.0
    assert float(gi[0, 1, 0, 2].item()) < 0.0

    # Tiny 3x3 object rescued cleanly at (H4, W4)
    tgt_tiny = torch.zeros(b, t, h, w, dtype=torch.long)
    tgt_tiny[0, 0:2, 2:5, 2:5] = 1
    ml_t = torch.randn(b, t, k, m, h4, w4, requires_grad=True)
    mi_t = torch.full((b, t, k, m), 0.5, requires_grad=True)
    r_tiny = loss_fn({"obj_logits": obj, "multimask_logits": ml_t, "multimask_iou": mi_t}, tgt_tiny, hp)
    assert torch.isfinite(r_tiny["loss"]) and float(r_tiny["loss_multimask"].item()) > 0.0


# ---------------------------------------------------------------------------
# 3. Born-Again / Cross-Family Frozen-Champion Logit Self-Distillation
# ---------------------------------------------------------------------------


def test_self_kd_logit_loss_zero_floor_leak_free_and_stop_frac() -> None:
    torch.manual_seed(21)
    b, t, k, h, w = 1, 4, 2, 16, 16
    t_logits = torch.randn(b, t, k, h, w)
    tgt = torch.zeros(b, t, h, w, dtype=torch.long)
    tgt[0, :, 2:10, 2:10] = 1
    tgt[0, 2, 0:6, :] = 255  # void-255 stripe
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[0, 0, 0] = True
    valid_objects = torch.tensor([[True, False]])

    crit = DistillVOSLoss(
        gt_weight=0.0,
        feat_weight=0.0,
        logit_weight=0.0,
        affinity_weight=0.0,
        self_kd_logit_weight=1.0,
        self_kd_temperature=2.0,
        teacher_stop_frac=0.5,
    )

    # Exact 0.0 floor when student == teacher
    s_same = t_logits.clone().requires_grad_(True)
    r_same = crit(
        {"obj_logits": s_same},
        target_masks=tgt,
        has_prompt=hp,
        valid_objects=valid_objects,
        self_kd_teacher_outputs={"obj_logits": t_logits},
        progress=0.25,
    )
    assert float(r_same["loss_self_kd"].item()) == pytest.approx(0.0, abs=1e-6)

    # Non-zero loss before stop_frac, zero gradient on t=0 prompt, void-255 pixels, and invalid obj 1
    s_diff = (t_logits + 1.5).detach().requires_grad_(True)
    r_on = crit(
        {"obj_logits": s_diff},
        target_masks=tgt,
        has_prompt=hp,
        valid_objects=valid_objects,
        self_kd_teacher_outputs={"obj_logits": t_logits},
        progress=0.25,
    )
    assert float(r_on["loss_self_kd"].item()) > 0.1
    r_on["loss"].backward()
    g = s_diff.grad
    assert g is not None
    assert float(g[0, 0].abs().max().item()) == 0.0, "Prompt frame t=0 leaked!"
    assert float(g[0, :, 1].abs().max().item()) == 0.0, "Invalid object leaked!"
    assert float(g[0, 2, 0, 0:6, :].abs().max().item()) == 0.0, "Void-255 pixels leaked!"
    assert float(g[0, 1, 0].abs().sum().item()) > 0.0

    # Exact 0.0 after teacher_stop_frac
    s_post = (t_logits + 1.5).detach().requires_grad_(True)
    r_post = crit(
        {"obj_logits": s_post},
        target_masks=tgt,
        has_prompt=hp,
        valid_objects=valid_objects,
        self_kd_teacher_outputs={"obj_logits": t_logits},
        progress=0.50,
    )
    assert float(r_post["loss_self_kd"].item()) == 0.0
    assert float(r_post["w_self_kd_logit"].item()) == 0.0


def test_build_self_kd_teacher_module_ref_hw_freeze_and_validation(tmp_path: Path) -> None:
    # Disabled when logit_weight == 0.0
    m_off, info_off = build_self_kd_teacher_module(
        {"ckpt": "", "logit_weight": 0.0}, {}, (64, 96), 4, torch.device("cpu")
    )
    assert m_off is None and info_off is None

    # Fail fast on missing path or empty path with positive weight
    with pytest.raises(ValueError, match="--self-kd-ckpt"):
        build_self_kd_teacher_module(
            {"ckpt": "", "logit_weight": 0.5}, {}, (64, 96), 4, torch.device("cpu")
        )
    with pytest.raises(FileNotFoundError):
        build_self_kd_teacher_module(
            {"ckpt": str(tmp_path / "does_not_exist.ckpt"), "logit_weight": 0.5},
            {},
            (64, 96),
            4,
            torch.device("cpu"),
        )

    # Save standalone checkpoint with distinct ema_model vs model & explicit ref_hw=[48, 80]
    torch.manual_seed(99)
    src_model = _ToyWave17VideoVOSForTests()
    ema_sd = {k: (v.clone() * 0.5 if v.is_floating_point() else v.clone()) for k, v in src_model.state_dict().items()}
    ckpt_path = tmp_path / "champ.ckpt"
    torch.save(
        {
            "arch": "toy_video_vos_w17",
            "ref_hw": [48, 80],
            "window_t": 8,
            "model": src_model.state_dict(),
            "ema_model": ema_sd,
        },
        ckpt_path,
    )

    skd_model, skd_info = build_self_kd_teacher_module(
        {"ckpt": str(ckpt_path), "arch": "", "logit_weight": 0.5},
        {"fft_backend": "torch_fft"},
        crop_hw=(64, 96),
        clip_len=4,
        device=torch.device("cpu"),
    )
    assert skd_model is not None and skd_info is not None
    assert not skd_model.training
    assert all(not p.requires_grad for p in skd_model.parameters())
    assert skd_info["arch"] == "toy_video_vos_w17"
    assert skd_info["source"] == "ema_model"
    assert skd_info["ref_hw"] == [48, 80]
    assert skd_info["window_t"] == 8
    # Verify loaded ema_model (0.5x weights), NOT raw model
    for k_p, v_p in skd_model.state_dict().items():
        if v_p.is_floating_point():
            assert torch.allclose(v_p, ema_sd[k_p], atol=1e-6)


# ---------------------------------------------------------------------------
# 4. `--ema-mode hexa_swa` & `--train-fifo-size`
# ---------------------------------------------------------------------------


def test_hexa_swa_ema_mode_and_train_fifo_size() -> None:
    cfgs = hexa_swa_ema_configs()
    names = [c.name for c in cfgs]
    assert names == [
        "power_s010",
        "power_s015",
        "power_s02",
        "power_s03",
        "swa_75",
        "swa_85",
        "swa_90",
    ]
    yaml_cfg: Dict[str, Any] = {"ema": {}}
    _apply_ema_mode_override(yaml_cfg, "hexa_swa")
    assert [v["name"] for v in yaml_cfg["ema"]["variants"]] == names

    # Verify SWA start_frac behavior (0.75 vs 0.85 vs 0.90) and state_dict round-trip
    lin = torch.nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        lin.weight.fill_(2.0)
    tracker = MultiEMATracker(lin, cfgs)
    for _ in range(200):
        tracker.update(lin, progress=0.50)  # advance Power-EMA step count so beta > 0
    tracker.update(lin, progress=0.76)  # swa_75 starts averaging at 2.0; swa_85 & swa_90 stay snapped
    with torch.no_grad():
        lin.weight.fill_(4.0)
    tracker.update(lin, progress=0.80)  # swa_75 = (2+4)/2 = 3.0; swa_85 & swa_90 = 4.0
    assert float(tracker.shadows["swa_75"].shadow_params[0].mean().item()) == pytest.approx(3.0, abs=1e-5)
    assert float(tracker.shadows["swa_85"].shadow_params[0].mean().item()) == pytest.approx(4.0, abs=1e-5)
    assert float(tracker.shadows["swa_90"].shadow_params[0].mean().item()) == pytest.approx(4.0, abs=1e-5)
    # power_s010 (shorter horizon, gamma~98) moves closer to 4.0 than power_s03 (gamma~30)
    assert float(tracker.shadows["power_s010"].shadow_params[0].mean().item()) > float(
        tracker.shadows["power_s03"].shadow_params[0].mean().item()
    )

    sd = tracker.state_dict()
    tracker2 = MultiEMATracker(lin, cfgs)
    tracker2.load_state_dict(sd)
    assert float(tracker2.shadows["swa_75"].shadow_params[0].mean().item()) == pytest.approx(3.0, abs=1e-6)

    # train_fifo_size wiring & validation
    m0 = build_student_model({"arch": "toy_video_vos_w18", "train_fifo_size": 0}, (64, 96), 4)
    m2 = build_student_model({"arch": "toy_video_vos_w18", "train_fifo_size": 2}, (64, 96), 4)
    assert getattr(m0, "train_fifo_size") == 0
    assert getattr(m2, "train_fifo_size") == 2
    with pytest.raises(ValueError, match="train_fifo_size"):
        build_student_model({"arch": "toy_video_vos_w18", "train_fifo_size": -1}, (64, 96), 4)


# ---------------------------------------------------------------------------
# 5. End-to-End CPU CLI: Multi-Mask + Self-KD (Dual & Pure) + Hexa-SWA + Short-FIFO
# ---------------------------------------------------------------------------


def test_e2e_train_distill_wave18_cpu_multimask_self_kd_hexa_swa_and_fifo(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    manifest = _make_tiny_vos_manifest(data_root, num_videos=2, num_frames=6, hw=(64, 96))

    # Build a frozen champion checkpoint (`toy_video_vos_w17` with ref_hw=[48, 80])
    torch.manual_seed(123)
    champ = _ToyWave17VideoVOSForTests()
    champ_ckpt = tmp_path / "frozen_champ_w17.ckpt"
    torch.save(
        {
            "arch": "toy_video_vos_w17",
            "ref_hw": [48, 80],
            "window_t": 8,
            "model": champ.state_dict(),
            "ema_model": champ.state_dict(),
        },
        champ_ckpt,
    )

    cfg_path = tmp_path / "w18_smoke.yaml"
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
        "model": {"arch": "toy_video_vos_w18", "window_t": 8},
        "teacher": {"enabled": True, "model_id": "mock", "compile_mode": "none", "features_only": True},
        "train": {
            "bf16": False,
            "compile_mode": "none",
            "batch_size": 1,
            "grad_accum": 1,
            "time_budget_sec": 0,
            "total_steps": 4,
            "log_every": 1,
            "save_every": 2,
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

    # Run A: Dual SAM-2.1 features_only + Frozen-Champion Self-KD + Multi-Mask + Short-FIFO + Hexa-SWA
    run_dual = tmp_path / "run_dual"
    proc_a = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train_distill",
            "--config",
            str(cfg_path),
            "--run-dir",
            str(run_dual),
            "--teacher-stop-frac",
            "0.5",
            "--self-kd-ckpt",
            str(champ_ckpt),
            "--self-kd-logit-weight",
            "0.50",
            "--self-kd-temp",
            "2.0",
            "--multimask-oracle-weight",
            "0.30",
            "--iou-head-weight",
            "0.25",
            "--occ-head-weight",
            "0.25",
            "--distractor-margin-weight",
            "0.15",
            "--train-fifo-size",
            "2",
            "--ema-mode",
            "hexa_swa",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_a.returncode == 0, f"STDOUT:\n{proc_a.stdout}\nSTDERR:\n{proc_a.stderr}"
    sm_a = json.loads((run_dual / "summary.json").read_text(encoding="utf-8"))
    assert sm_a["nan_skips"] == 0
    assert sm_a["steps_completed"] == 4
    assert sm_a["multimask_oracle_weight"] == pytest.approx(0.30)
    assert sm_a["self_kd_logit_weight"] == pytest.approx(0.50)
    assert sm_a["self_kd_temp"] == pytest.approx(2.0)
    assert sm_a["self_kd_arch"] == "toy_video_vos_w17"
    assert sm_a["self_kd_info"]["ref_hw"] == [48, 80]
    assert sm_a["train_fifo_size"] == 2
    assert set(sm_a["ema_metadata"].keys()) == {
        "power_s010",
        "power_s015",
        "power_s02",
        "power_s03",
        "swa_75",
        "swa_85",
        "swa_90",
    }

    recs_a = [
        json.loads(line)
        for line in (run_dual / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(recs_a) == 4
    # Steps 1-2: BOTH SAM-2.1 feat KD AND Frozen-Champion Self-KD active; Steps 3-4: BOTH cleanly dropped!
    assert recs_a[0]["loss_feat"] > 0.0 and recs_a[1]["loss_feat"] > 0.0
    assert recs_a[0]["loss_self_kd"] > 0.0 and recs_a[1]["loss_self_kd"] > 0.0
    assert recs_a[2]["loss_feat"] == 0.0 and recs_a[3]["loss_feat"] == 0.0
    assert recs_a[2]["loss_self_kd"] == 0.0 and recs_a[3]["loss_self_kd"] == 0.0
    # Multi-mask oracle stays active across ALL 4 steps (both before & after teacher drop!)
    for rec in recs_a:
        assert rec["loss_multimask"] > 0.0

    # Verify saved pure-student checkpoint loads strict=True into toy_video_vos_w18 (zero self_kd weights leaked!)
    last_ck = torch.load(run_dual / "last.ckpt", map_location="cpu", weights_only=False)
    fresh_w18 = build_student_model({"arch": "toy_video_vos_w18"}, (64, 96), 4)
    fresh_w18.load_state_dict(last_ck["model"], strict=True)

    # Run B: Standalone Born-Again Self-KD (`--teacher none` + `--self-kd-ckpt`)
    run_born = tmp_path / "run_born"
    proc_b = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train_distill",
            "--config",
            str(cfg_path),
            "--run-dir",
            str(run_born),
            "--teacher",
            "none",
            "--teacher-stop-frac",
            "0.5",
            "--self-kd-ckpt",
            str(champ_ckpt),
            "--self-kd-logit-weight",
            "0.50",
            "--self-kd-temp",
            "2.0",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_b.returncode == 0, f"STDOUT:\n{proc_b.stdout}\nSTDERR:\n{proc_b.stderr}"
    recs_b = [
        json.loads(line)
        for line in (run_born / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(recs_b) == 4
    assert recs_b[0]["loss_feat"] == 0.0 and recs_b[1]["loss_feat"] == 0.0
    assert recs_b[0]["loss_self_kd"] > 0.0 and recs_b[1]["loss_self_kd"] > 0.0
    assert recs_b[2]["loss_self_kd"] == 0.0 and recs_b[3]["loss_self_kd"] == 0.0
