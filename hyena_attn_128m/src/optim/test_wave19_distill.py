"""CPU-fast Wave-19 unit & integration tests for distillation, loss, and ensemble eval.

Covers:
1. Dual-Champion Cross-Architecture Soft-Probability Ensemble Self-KD (`MaskLogitKDLoss` +
   `DistillVOSLoss` + `build_self_kd_teacher_pair` with independent `ref_hw` preservation,
   true soft-prob vs naive logit averaging, zero leakage, and clean S1->S2 drop).
2. Online Hard-Frame Mining (`HardVOSLoss` + `DistillVOSLoss` `--hard-frame-mine-alpha`:
   exact bit-for-bit parity at `0.0`, analytical gradient weighting ratio & `[0.5, 2.5]`
   clamp, sync-free all-void/single-frame guards, and zero prompt/void leakage).
3. Zero-Train-Cost Cross-Architecture Streaming Ensemble Eval (`src/optim/ensemble_eval.py`:
   exact single-model & duplicate parity, heterogeneous multi-resolution probability
   averaging, asymmetric weighting, H-Flip equivariance, HMM-Bayes learned `pred_occ`,
   `load_ensemble_member` `ref_hw` auto-preservation, and CLI/atomic JSON output).
4. Exact Wave-18 backward compatibility & CLI flag wiring in `base_distill.yaml` & `train_distill.py`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.losses.distill_loss import DistillVOSLoss, HardVOSLoss, MaskLogitKDLoss
from src.optim.ensemble_eval import (
    EnsembleMemberSpec,
    _write_json_atomic,
    evaluate_ensemble_items,
    load_ensemble_member,
    parse_args as ensemble_parse_args,
)
from src.optim.eval_utils import _infer_video_items, get_vos_metrics_funcs
from src.train_distill import (
    _ToyVideoVOSForTests,
    _ToyWave18VideoVOSForTests,
    _load_yaml_with_base,
    build_self_kd_teacher_pair,
    build_student_model,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_synthetic_clip(
    b: int = 1,
    t: int = 4,
    k: int = 2,
    h: int = 16,
    w: int = 16,
    *,
    mid_prompt_obj2: bool = True,
    add_void_border: bool = True,
) -> Dict[str, torch.Tensor]:
    target = torch.zeros((b, t, h, w), dtype=torch.long)
    prompt = torch.zeros((b, t, k, h, w), dtype=torch.float32)
    has_prompt = torch.zeros((b, t, k), dtype=torch.bool)
    valid_objects = torch.ones((b, k), dtype=torch.bool)

    for bi in range(b):
        for ti in range(t):
            target[bi, ti, 2:8, 2:8] = 1
            if (not mid_prompt_obj2) or ti >= 2:
                target[bi, ti, 9:14, 9:14] = 2
            if add_void_border:
                target[bi, ti, 0:2, :] = 255
        prompt[bi, 0, 0] = (target[bi, 0] == 1).float()
        has_prompt[bi, 0, 0] = True
        p2_t = 2 if mid_prompt_obj2 else 0
        prompt[bi, p2_t, 1] = (target[bi, p2_t] == 2).float()
        has_prompt[bi, p2_t, 1] = True

    return {
        "target_masks": target,
        "prompt_masks": prompt,
        "has_prompt": has_prompt,
        "valid_objects": valid_objects,
    }


def test_dual_champion_soft_prob_ensemble_self_kd_math_and_boundaries() -> None:
    torch.manual_seed(11)
    clip = _make_synthetic_clip(b=1, t=4, k=2, h=16, w=16, mid_prompt_obj2=True, add_void_border=True)
    loss_fn = MaskLogitKDLoss(
        temperature=2.0,
        binary_weight=1.0,
        multiclass_weight=0.5,
        boundary_alpha=1.0,
        boundary_kernel=3,
    )

    s_logits = torch.randn((1, 4, 2, 16, 16), requires_grad=True)
    t1_logits = torch.randn((1, 4, 2, 16, 16)) * 2.0
    t2_logits = torch.randn((1, 4, 2, 16, 16)) * 2.0

    # 1. alpha=1.0 matches single teacher t1; alpha=0.0 matches single teacher t2
    r_t1 = loss_fn(s_logits, t1_logits, clip["has_prompt"], clip["valid_objects"], clip["target_masks"])
    r_a1 = loss_fn(
        s_logits, t1_logits, clip["has_prompt"], clip["valid_objects"], clip["target_masks"],
        teacher2_obj_logits=t2_logits, ensemble_alpha=1.0,
    )
    assert torch.allclose(r_t1["loss_logit_kd"], r_a1["loss_logit_kd"], atol=1e-5, rtol=1e-5)

    r_t2 = loss_fn(s_logits, t2_logits, clip["has_prompt"], clip["valid_objects"], clip["target_masks"])
    r_a0 = loss_fn(
        s_logits, t1_logits, clip["has_prompt"], clip["valid_objects"], clip["target_masks"],
        teacher2_obj_logits=t2_logits, ensemble_alpha=0.0,
    )
    assert torch.allclose(r_t2["loss_logit_kd"], r_a0["loss_logit_kd"], atol=1e-5, rtol=1e-5)

    # 2. Identical teachers t1 == t2 match single teacher for any alpha
    r_same = loss_fn(
        s_logits, t1_logits, clip["has_prompt"], clip["valid_objects"], clip["target_masks"],
        teacher2_obj_logits=t1_logits.clone(), ensemble_alpha=0.37,
    )
    assert torch.allclose(r_t1["loss_logit_kd"], r_same["loss_logit_kd"], atol=1e-5, rtol=1e-5)

    # 3. True soft-probability ensemble averaging vs naive logit averaging (binary-only exact zero floor)
    bin_only = MaskLogitKDLoss(temperature=2.0, binary_weight=1.0, multiclass_weight=0.0, boundary_alpha=0.0)
    t1_const = torch.full((1, 4, 2, 16, 16), 6.0)
    t2_const = torch.full((1, 4, 2, 16, 16), -2.0)
    p_ens = 0.5 * torch.sigmoid(torch.tensor(6.0 / 2.0)) + 0.5 * torch.sigmoid(torch.tensor(-2.0 / 2.0))
    s_prob_opt = torch.full_like(t1_const, float(2.0 * torch.logit(p_ens)))
    s_logit_avg = torch.full_like(t1_const, 2.0)  # (6 + -2) / 2 = 2.0 != 2 * logit(p_ens)

    l_prob_opt = bin_only(
        s_prob_opt, t1_const, clip["has_prompt"], clip["valid_objects"], clip["target_masks"],
        teacher2_obj_logits=t2_const, ensemble_alpha=0.5,
    )["loss_logit_kd"]
    l_logit_avg = bin_only(
        s_logit_avg, t1_const, clip["has_prompt"], clip["valid_objects"], clip["target_masks"],
        teacher2_obj_logits=t2_const, ensemble_alpha=0.5,
    )["loss_logit_kd"]
    assert float(l_prob_opt.item()) < 1e-5, f"Expected exact zero floor at soft-prob avg, got {l_prob_opt.item()}"
    assert float(l_logit_avg.item()) > 0.05, f"Expected strictly >0 at naive logit avg, got {l_logit_avg.item()}"

    # 4. Zero prompt / mid-prompt / unseen / invalid / void leakage + spatial resize support
    valid_obj_partial = torch.tensor([[True, False]])
    s_grad_test = torch.randn((1, 4, 2, 16, 16), requires_grad=True)
    t2_half = F.avg_pool2d(t2_logits.reshape(8, 1, 16, 16), 2).reshape(1, 4, 2, 8, 8)
    r_ens = loss_fn(
        s_grad_test, t1_logits, clip["has_prompt"], valid_obj_partial, clip["target_masks"],
        teacher2_obj_logits=t2_half, ensemble_alpha=0.5,
    )
    assert torch.isfinite(r_ens["loss_logit_kd"]) and float(r_ens["loss_logit_kd"].item()) > 0.0
    r_ens["loss_logit_kd"].backward()
    g = s_grad_test.grad
    assert g is not None and torch.isfinite(g).all()
    assert g[:, 0, 0].abs().max().item() == 0.0, "Prompt frame t=0 obj 0 must have exact 0 grad"
    assert g[:, :, 1].abs().max().item() == 0.0, "Invalid object slot 1 must have exact 0 grad"
    assert g[:, :, :, 0:2, :].abs().max().item() == 0.0, "Void-255 border pixels must have exact 0 grad"
    assert g[:, 1:, 0, 2:, :].abs().sum().item() > 0.0, "Supervised non-void pixels must receive grad"

    # 5. Mid-prompt + unseen-object leakage check with both objects valid
    s_grad2 = torch.randn((1, 4, 2, 16, 16), requires_grad=True)
    r_ens2 = loss_fn(
        s_grad2, t1_logits, clip["has_prompt"], clip["valid_objects"], clip["target_masks"],
        teacher2_obj_logits=t2_logits, ensemble_alpha=0.4,
    )
    r_ens2["loss_logit_kd"].backward()
    g2 = s_grad2.grad
    assert g2 is not None
    assert g2[:, 0, 0].abs().max().item() == 0.0
    assert g2[:, 0:3, 1].abs().max().item() == 0.0, "Unseen (t=0,1) & mid-prompt (t=2) obj 2 must have 0 grad"
    assert g2[:, 3, 1, 2:, :].abs().sum().item() > 0.0, "Post-prompt t=3 obj 2 must receive grad"

    # 6. Validation guards on ensemble_alpha
    for bad_a in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            loss_fn(
                s_logits, t1_logits, clip["has_prompt"], clip["valid_objects"], clip["target_masks"],
                teacher2_obj_logits=t2_logits, ensemble_alpha=bad_a,
            )


def test_dual_champion_build_pair_ref_hw_preservation_and_teacher_drop(tmp_path: Path) -> None:
    torch.manual_seed(23)
    m1 = _ToyVideoVOSForTests()
    m2 = _ToyWave18VideoVOSForTests()
    # Perturb weights so m1 and m2 are genuinely heterogeneous
    with torch.no_grad():
        for p in m2.parameters():
            p.mul_(0.7).add_(0.05)

    ck1 = tmp_path / "champ_sprint.ckpt"
    ck2 = tmp_path / "champ_hgha.ckpt"
    torch.save({"arch": "toy_video_vos", "ref_hw": [384, 640], "window_t": 8, "ema_model": m1.state_dict()}, ck1)
    torch.save({"arch": "toy_video_vos_w18", "ref_hw": [448, 768], "window_t": 6, "ema_model": m2.state_dict()}, ck2)

    # Disabled when logit_weight == 0.0
    out_off = build_self_kd_teacher_pair(
        {"ckpt": str(ck1), "ckpt2": str(ck2), "logit_weight": 0.0, "ens_alpha": 0.5},
        student_m_cfg={"arch": "toy_video_vos_w18"},
        crop_hw=(32, 32),
        clip_len=4,
        device=torch.device("cpu"),
    )
    assert out_off == (None, None, None, None)

    # Enabled with both heterogeneous champions
    t1, info1, t2, info2 = build_self_kd_teacher_pair(
        {"ckpt": str(ck1), "ckpt2": str(ck2), "logit_weight": 0.5, "ens_alpha": 0.6},
        student_m_cfg={"arch": "toy_video_vos_w18"},
        crop_hw=(32, 32),
        clip_len=4,
        device=torch.device("cpu"),
    )
    assert t1 is not None and info1 is not None
    assert t2 is not None and info2 is not None
    assert info1["arch"] == "toy_video_vos" and info1["ref_hw"] == [384, 640] and info1["window_t"] == 8
    assert info2["arch"] == "toy_video_vos_w18" and info2["ref_hw"] == [448, 768] and info2["window_t"] == 6
    assert (not t1.training) and all(not p.requires_grad for p in t1.parameters())
    assert (not t2.training) and all(not p.requires_grad for p in t2.parameters())

    # End-to-end DistillVOSLoss S1 active -> S2 clean drop
    student = _ToyWave18VideoVOSForTests()
    clip = _make_synthetic_clip(b=1, t=4, k=2, h=32, w=32, mid_prompt_obj2=False)
    frames = torch.randn((1, 4, 3, 32, 32))
    with torch.no_grad():
        t1_out = t1(frames, clip["prompt_masks"], clip["has_prompt"], clip["valid_objects"], return_aux=False, return_features=False)
        t2_out = t2(frames, clip["prompt_masks"], clip["has_prompt"], clip["valid_objects"], return_aux=False, return_features=False)

    crit = DistillVOSLoss(
        gt_weight=1.0,
        feat_weight=0.0,
        logit_weight=0.0,
        affinity_weight=0.0,
        teacher_stop_frac=0.50,
        self_kd_logit_weight=0.50,
        self_kd_temperature=2.0,
        self_kd_ens_alpha=0.60,
    )

    s_out = student(frames, clip["prompt_masks"], clip["has_prompt"], clip["valid_objects"], return_aux=True, return_features=False)
    res_s1 = crit(
        student_outputs=s_out,
        target_masks=clip["target_masks"],
        has_prompt=clip["has_prompt"],
        valid_objects=clip["valid_objects"],
        self_kd_teacher_outputs=t1_out,
        self_kd_teacher2_outputs=t2_out,
        step=1,
        progress=0.25,
    )
    assert float(res_s1["loss_self_kd"].item()) > 0.0
    res_s1["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in student.parameters())

    student.zero_grad()
    s_out2 = student(frames, clip["prompt_masks"], clip["has_prompt"], clip["valid_objects"], return_aux=True, return_features=False)
    res_s2 = crit(
        student_outputs=s_out2,
        target_masks=clip["target_masks"],
        has_prompt=clip["has_prompt"],
        valid_objects=clip["valid_objects"],
        self_kd_teacher_outputs=None,
        self_kd_teacher2_outputs=None,
        step=5,
        progress=0.60,
    )
    assert float(res_s2["loss_self_kd"].item()) == 0.0
    assert float(res_s2["w_self_kd_logit"].item()) == 0.0

    # Guard errors
    with pytest.raises(ValueError):
        build_self_kd_teacher_pair(
            {"ckpt": "", "ckpt2": str(ck2), "logit_weight": 0.5, "ens_alpha": 0.5},
            student_m_cfg={"arch": "toy_video_vos_w18"}, crop_hw=(32, 32), clip_len=4, device=torch.device("cpu"),
        )
    with pytest.raises(FileNotFoundError):
        build_self_kd_teacher_pair(
            {"ckpt": str(ck1), "ckpt2": str(tmp_path / "missing.ckpt"), "logit_weight": 0.5, "ens_alpha": 0.5},
            student_m_cfg={"arch": "toy_video_vos_w18"}, crop_hw=(32, 32), clip_len=4, device=torch.device("cpu"),
        )
    with pytest.raises(ValueError):
        build_self_kd_teacher_pair(
            {"ckpt": str(ck1), "ckpt2": str(ck2), "logit_weight": 0.5, "ens_alpha": 1.5},
            student_m_cfg={"arch": "toy_video_vos_w18"}, crop_hw=(32, 32), clip_len=4, device=torch.device("cpu"),
        )


def test_online_hard_frame_mining_weights_gradients_and_zero_leakage() -> None:
    torch.manual_seed(31)
    b, t, k, h, w = 1, 4, 1, 16, 16
    target = torch.zeros((b, t, h, w), dtype=torch.long)
    # t=0: prompt, t=1: easy frame, t=2: hard frame, t=3: all-void-255 frame
    target[0, 0, 4:12, 4:12] = 1
    target[0, 1, 4:12, 4:12] = 1
    target[0, 2, 4:12, 4:12] = 1
    target[0, 3, :, :] = 255
    has_prompt = torch.zeros((b, t, k), dtype=torch.bool)
    has_prompt[0, 0, 0] = True
    valid_objects = torch.ones((b, k), dtype=torch.bool)

    base_obj = torch.zeros((b, t, k, h, w), dtype=torch.float32)
    gt_fg = target[:, :, None] == 1
    # t=1 easy (aligned logits +/- 3.0), t=2 hard (inverted logits -/+ 3.0)
    base_obj[:, 1] = torch.where(gt_fg[:, 1], torch.tensor(3.0), torch.tensor(-3.0))
    base_obj[:, 2] = torch.where(gt_fg[:, 2], torch.tensor(-3.0), torch.tensor(3.0))
    base_obj[:, 0] = torch.randn_like(base_obj[:, 0])
    base_obj[:, 3] = torch.randn_like(base_obj[:, 3])

    # 1. Exact bit-for-bit parity when hard_frame_mine_alpha == 0.0
    crit_off = HardVOSLoss(aux_weight=0.0, bootstrapped_top_p=1.0, hard_frame_mine_alpha=0.0)
    crit_default = HardVOSLoss(aux_weight=0.0, bootstrapped_top_p=1.0)
    o1 = base_obj.clone().requires_grad_(True)
    o2 = base_obj.clone().requires_grad_(True)
    r_off = crit_off({"obj_logits": o1}, target, has_prompt, valid_objects, step=100)
    r_def = crit_default({"obj_logits": o2}, target, has_prompt, valid_objects, step=100)
    assert torch.equal(r_off["loss"], r_def["loss"])
    r_off["loss"].backward()
    r_def["loss"].backward()
    assert torch.equal(o1.grad, o2.grad)
    base_ratio = float(o1.grad[:, 2].norm() / o1.grad[:, 1].norm().clamp_min(1e-12))

    # 2. Hard-frame mining alpha=0.5 strictly amplifies hard/easy gradient ratio & respects void/prompt guards
    crit_hfm = HardVOSLoss(aux_weight=0.0, bootstrapped_top_p=1.0, hard_frame_mine_alpha=0.5)
    o_hfm = base_obj.clone().requires_grad_(True)
    r_hfm = crit_hfm({"obj_logits": o_hfm}, target, has_prompt, valid_objects, step=100)
    assert float(r_hfm["loss"].item()) > float(r_off["loss"].item())
    r_hfm["loss"].backward()
    g = o_hfm.grad
    assert g is not None and torch.isfinite(g).all()
    assert g[:, 0].abs().max().item() == 0.0, "Prompt frame t=0 must have exact 0 grad"
    assert g[:, 3].abs().max().item() == 0.0, "All-void frame t=3 must have exact 0 grad"

    hfm_ratio = float(g[:, 2].norm() / g[:, 1].norm().clamp_min(1e-12))
    # Analytical check: with 2 valid frames (easy L1 << hard L2), ratio is strictly boosted by w2/w1 in (1, 5]
    assert hfm_ratio > base_ratio * 1.5, f"Expected hard/easy grad boost, got {hfm_ratio} vs {base_ratio}"

    # 3. Exact clamped ratio == 2.5 / 0.5 == 5.0 on 2 valid frames (t=0 prompt, t=1 easy, t=2 hard)
    t_2v = target[:, :3].clone()
    hp_2v = has_prompt[:, :3].clone()
    o_2v_base = base_obj[:, :3].clone().requires_grad_(True)
    r_2v_base = crit_off({"obj_logits": o_2v_base}, t_2v, hp_2v, valid_objects, step=100)
    r_2v_base["loss"].backward()
    ratio_2v_base = float(o_2v_base.grad[:, 2].norm() / o_2v_base.grad[:, 1].norm().clamp_min(1e-12))

    crit_ext = HardVOSLoss(aux_weight=0.0, bootstrapped_top_p=1.0, hard_frame_mine_alpha=10.0)
    o_ext = base_obj[:, :3].clone().requires_grad_(True)
    r_ext = crit_ext({"obj_logits": o_ext}, t_2v, hp_2v, valid_objects, step=100)
    r_ext["loss"].backward()
    ext_ratio = float(o_ext.grad[:, 2].norm() / o_ext.grad[:, 1].norm().clamp_min(1e-12))
    assert math.isclose(ext_ratio / ratio_2v_base, 5.0, rel_tol=1e-4), (
        f"Expected exact clamped boost ratio 5.0, got {ext_ratio / ratio_2v_base:.5f}"
    )

    # 4. Edge cases: all supervised frames void-255, and single valid frame -> finite, zero NaN
    target_all_void = torch.full_like(target, 255)
    target_all_void[:, 0] = target[:, 0]
    o_void = base_obj.clone().requires_grad_(True)
    r_void = crit_hfm({"obj_logits": o_void}, target_all_void, has_prompt, valid_objects, step=100)
    assert torch.isfinite(r_void["loss"]) and float(r_void["loss"].item()) == 0.0
    r_void["loss"].backward()
    assert o_void.grad is not None and o_void.grad.abs().max().item() == 0.0

    # Single valid frame (t=1 valid, t=2,3 void)
    target_1f = target_all_void.clone()
    target_1f[:, 1] = target[:, 1]
    o_1f = base_obj.clone().requires_grad_(True)
    r_1f = crit_hfm({"obj_logits": o_1f}, target_1f, has_prompt, valid_objects, step=100)
    assert torch.isfinite(r_1f["loss"])
    r_1f["loss"].backward()
    assert o_1f.grad is not None and torch.isfinite(o_1f.grad).all()

    # Negative alpha raises ValueError
    with pytest.raises(ValueError):
        HardVOSLoss(hard_frame_mine_alpha=-0.2)


def test_online_hard_frame_mining_via_distill_vos_loss() -> None:
    torch.manual_seed(41)
    student = _ToyWave18VideoVOSForTests()
    clip = _make_synthetic_clip(b=1, t=4, k=2, h=32, w=32, mid_prompt_obj2=False)
    frames = torch.randn((1, 4, 3, 32, 32))
    s_out = student(frames, clip["prompt_masks"], clip["has_prompt"], clip["valid_objects"], return_aux=True, return_features=True)
    t_out = {"obj_logits": torch.randn_like(s_out["obj_logits"])}
    t2_out = {"obj_logits": torch.randn_like(s_out["obj_logits"])}

    crit = DistillVOSLoss(
        gt_weight=1.0,
        feat_weight=0.0,
        logit_weight=0.0,
        affinity_weight=0.0,
        aux_pass1_weight=0.25,
        iou_head_weight=0.50,
        occ_head_weight=0.25,
        distractor_margin_weight=0.20,
        multimask_oracle_weight=0.50,
        hard_frame_mine_alpha=0.50,
        self_kd_logit_weight=0.50,
        self_kd_ens_alpha=0.50,
        teacher_stop_frac=0.65,
    )
    res = crit(
        student_outputs=s_out,
        target_masks=clip["target_masks"],
        has_prompt=clip["has_prompt"],
        valid_objects=clip["valid_objects"],
        self_kd_teacher_outputs=t_out,
        self_kd_teacher2_outputs=t2_out,
        step=2,
        progress=0.20,
    )
    assert torch.isfinite(res["loss"])
    assert float(res["loss_multimask"].item()) > 0.0
    assert float(res["loss_self_kd"].item()) > 0.0
    res["loss"].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in student.parameters())


class _ControlledPredictVideoModel(nn.Module):
    """Deterministic video predictor emitting controlled logits + optional learned pred_occ."""

    def __init__(
        self,
        logits_fn,
        occ_logits: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self._logits_fn = logits_fn
        self._occ_logits = occ_logits
        self.dummy = nn.Parameter(torch.zeros(1))
        self._last_predict_occ: Optional[torch.Tensor] = None

    def predict_video(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        window_size: int = 8,
    ) -> torch.Tensor:
        out = self._logits_fn(frames, prompt_masks, has_prompt)
        if self._occ_logits is not None:
            self._last_predict_occ = self._occ_logits.to(device=frames.device)
        else:
            self._last_predict_occ = None
        return out


def _make_val_item(h: int = 16, w: int = 16, t: int = 4) -> Dict[str, Any]:
    gt = np.zeros((t, h, w), dtype=np.uint8)
    # Asymmetric left-shifted object so H-flip is non-trivial!
    for ti in range(t):
        x0 = 2 + ti
        gt[ti, 3:11, x0 : x0 + 5] = 1
    frames = torch.zeros((t, 3, h, w), dtype=torch.float32)
    # Encode GT inside channel 0 so an equivariant test model can read flipped frames cleanly!
    frames[:, 0] = torch.from_numpy((gt == 1).astype(np.float32))
    prompt_masks = torch.zeros((t, 1, h, w), dtype=torch.float32)
    prompt_masks[0, 0] = torch.from_numpy((gt[0] == 1).astype(np.float32))
    has_prompt = torch.zeros((t, 1), dtype=torch.bool)
    has_prompt[0, 0] = True
    return {
        "uid": "synth_vid_0",
        "dataset": "mose_dev",
        "frames": frames,
        "prompt_masks": prompt_masks,
        "has_prompt": has_prompt,
        "gt_masks_native": gt,
        "object_ids": [1],
        "object_first_frame_idx": {1: 0},
        "orig_hw": (h, w),
    }


def test_ensemble_eval_single_model_and_duplicate_parity() -> None:
    torch.manual_seed(51)
    evaluate_video_predictions, aggregate_dataset_metrics = get_vos_metrics_funcs()
    item = _make_val_item(h=16, w=16, t=4)
    model = _ToyWave18VideoVOSForTests().eval()

    for hflip in (False, True):
        ref_res, ref_fr = _infer_video_items(
            model=model,
            items=[item],
            device=torch.device("cpu"),
            amp_dtype=None,
            window_size=8,
            evaluate_video_predictions=evaluate_video_predictions,
            eval_tta_hflip=hflip,
        )
        ens1_res, ens1_fr = evaluate_ensemble_items(
            models=[model],
            items=[item],
            device=torch.device("cpu"),
            amp_dtype=None,
            evaluate_video_predictions=evaluate_video_predictions,
            eval_tta_hflip=hflip,
        )
        ens2_res, ens2_fr = evaluate_ensemble_items(
            models=[model, model],
            items=[item],
            device=torch.device("cpu"),
            amp_dtype=None,
            evaluate_video_predictions=evaluate_video_predictions,
            weights=[0.7, 0.3],
            eval_tta_hflip=hflip,
        )
        assert ens1_fr == ref_fr == ens2_fr == 4
        jf_ref = aggregate_dataset_metrics(ref_res)["JF_mean"]
        jf_ens1 = aggregate_dataset_metrics(ens1_res)["JF_mean"]
        jf_ens2 = aggregate_dataset_metrics(ens2_res)["JF_mean"]
        assert math.isclose(jf_ens1, jf_ref, abs_tol=1e-7)
        assert math.isclose(jf_ens2, jf_ref, abs_tol=1e-7)


def test_ensemble_eval_heterogeneous_weighting_hflip_and_oof_resolution() -> None:
    evaluate_video_predictions, aggregate_dataset_metrics = get_vos_metrics_funcs()
    item = _make_val_item(h=16, w=16, t=4)

    # Model A: strong & right on frames 0,1,3; slightly wrong on frame 2 (p_fg=0.45)
    # Model B: outputs HALF resolution [1, T, 2, 8, 8]; slightly wrong on frame 1 (p_fg=0.45), strong & right on frame 2 (p_fg=0.98)
    def logits_a(frames: torch.Tensor, _p: torch.Tensor, _hp: torch.Tensor) -> torch.Tensor:
        fg = frames[:, :, 0]  # [1, T, H, W]
        out = torch.zeros((1, frames.shape[1], 2, frames.shape[-2], frames.shape[-1]), dtype=torch.float32)
        for ti in range(frames.shape[1]):
            if ti == 2:
                # Weak wrong confidence (bg=0.1, fg=-0.1 -> softmax fg=0.45)
                out[:, ti, 0] = 0.1
                out[:, ti, 1] = -0.1
            else:
                out[:, ti, 0] = torch.where(fg[:, ti] > 0.5, torch.tensor(-3.0), torch.tensor(3.0))
                out[:, ti, 1] = torch.where(fg[:, ti] > 0.5, torch.tensor(3.0), torch.tensor(-3.0))
        return out

    def logits_b_halfres(frames: torch.Tensor, _p: torch.Tensor, _hp: torch.Tensor) -> torch.Tensor:
        fg = frames[:, :, 0]
        fg_half = F.avg_pool2d(fg, 2)  # [1, T, H/2, W/2] -> heterogeneous resolution!
        out = torch.zeros((1, frames.shape[1], 2, fg_half.shape[-2], fg_half.shape[-1]), dtype=torch.float32)
        for ti in range(frames.shape[1]):
            if ti == 1:
                out[:, ti, 0] = 0.1
                out[:, ti, 1] = -0.1
            else:
                out[:, ti, 0] = torch.where(fg_half[:, ti] > 0.5, torch.tensor(-4.0), torch.tensor(4.0))
                out[:, ti, 1] = torch.where(fg_half[:, ti] > 0.5, torch.tensor(4.0), torch.tensor(-4.0))
        return out

    occ_a = torch.full((1, 4, 1), 3.0)
    occ_b = torch.full((1, 4, 1), 3.0)
    ma = _ControlledPredictVideoModel(logits_a, occ_logits=occ_a)
    mb = _ControlledPredictVideoModel(logits_b_halfres, occ_logits=occ_b)

    res_a, _ = evaluate_ensemble_items([ma], [item], torch.device("cpu"), None, evaluate_video_predictions)
    res_b, _ = evaluate_ensemble_items([mb], [item], torch.device("cpu"), None, evaluate_video_predictions)
    res_ens, _ = evaluate_ensemble_items(
        [ma, mb], [item], torch.device("cpu"), None, evaluate_video_predictions, weights=[0.5, 0.5]
    )
    res_ens_hflip, _ = evaluate_ensemble_items(
        [ma, mb],
        [item],
        torch.device("cpu"),
        None,
        evaluate_video_predictions,
        weights=[0.5, 0.5],
        eval_tta_hflip=True,
        eval_hmm_bayes=True,
        hmm_use_learned_occ=True,
    )

    jf_a = aggregate_dataset_metrics(res_a)["JF_mean"]
    jf_b = aggregate_dataset_metrics(res_b)["JF_mean"]
    jf_ens = aggregate_dataset_metrics(res_ens)["JF_mean"]
    jf_ens_hflip = aggregate_dataset_metrics(res_ens_hflip)["JF_mean"]
    assert jf_a < 0.85, f"Expected Model A imperfect on frame 2, got {jf_a}"
    assert jf_b < 0.85, f"Expected Model B imperfect on frame 1, got {jf_b}"
    assert jf_ens > max(jf_a, jf_b) + 0.10, (
        f"Expected ensemble ({jf_ens}) to strictly beat A ({jf_a}) and B ({jf_b})"
    )
    assert jf_ens_hflip > max(jf_a, jf_b) + 0.10

    # Asymmetric weighting heavily favoring Model A matches Model A
    res_w_a, _ = evaluate_ensemble_items(
        [ma, mb], [item], torch.device("cpu"), None, evaluate_video_predictions, weights=[0.99, 0.01]
    )
    assert math.isclose(aggregate_dataset_metrics(res_w_a)["JF_mean"], jf_a, abs_tol=1e-6)


def test_ensemble_eval_load_member_and_cli_smoke(tmp_path: Path) -> None:
    m1 = _ToyVideoVOSForTests()
    m2 = _ToyWave18VideoVOSForTests()
    ck1 = tmp_path / "m1.ckpt"
    ck2 = tmp_path / "m2.ckpt"
    torch.save({"arch": "toy_video_vos", "ref_hw": [384, 640], "window_t": 8, "ema_model": m1.state_dict()}, ck1)
    torch.save({"arch": "toy_video_vos_w18", "ref_hw": [448, 768], "window_t": 6, "ema_model": m2.state_dict()}, ck2)

    mod1, info1 = load_ensemble_member(EnsembleMemberSpec(ckpt_path=str(ck1), weight=0.6), torch.device("cpu"))
    mod2, info2 = load_ensemble_member(
        EnsembleMemberSpec(ckpt_path=str(ck2), weight=0.4), torch.device("cpu"), sequential_offload=True
    )
    assert (not mod1.training) and all(not p.requires_grad for p in mod1.parameters())
    assert (not mod2.training) and all(not p.requires_grad for p in mod2.parameters())
    assert info1["arch"] == "toy_video_vos" and info1["ref_hw"] == [384, 640] and info1["window_t"] == 8
    assert info2["arch"] == "toy_video_vos_w18" and info2["ref_hw"] == [448, 768] and info2["window_t"] == 6

    cli_args = ensemble_parse_args(
        ["--ckpts", str(ck1), str(ck2), "--weights", "0.6", "0.4", "--all-5ds", "--eval-tta-hflip", "--sequential-offload"]
    )
    assert len(cli_args.ckpts) == 2 and cli_args.all_5ds is True and cli_args.eval_tta_hflip is True
    assert cli_args.sequential_offload is True

    out_json = tmp_path / "ens_out.json"
    _write_json_atomic(out_json, {"ok": True, "members": [info1, info2]})
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["ok"] is True and len(loaded["members"]) == 2


def _make_tiny_vos_manifest(
    root: Path,
    *,
    num_videos: int = 2,
    num_frames: int = 6,
    hw: tuple[int, int] = (64, 96),
) -> Path:
    h, w = hw
    rng = np.random.default_rng(202619)
    videos: List[Dict[str, Any]] = []
    for vi in range(num_videos):
        uid = f"w19_vid_{vi:02d}"
        img_dir = root / "images" / uid
        msk_dir = root / "masks" / uid
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)
        frames_meta = []
        for fi in range(num_frames):
            rgb = rng.integers(25, 230, size=(h, w, 3), dtype=np.uint8)
            msk = np.zeros((h, w), dtype=np.uint8)
            present: List[int] = []
            if fi != 3:
                x0 = min(w - 22, 8 + fi * 3)
                msk[12:34, x0 : x0 + 20] = 1
                present.append(1)
            if fi >= 1:
                msk[36:56, 48:74] = 2
                present.append(2)
            msk[0:3, :] = 255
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
    manifest_path = root / "tiny_val.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


def test_wave19_e2e_cli_dual_self_kd_hard_frame_mine_and_ensemble_eval(tmp_path: Path) -> None:
    # 1. Verify base_distill.yaml Wave-19 opt-in defaults are OFF (100% Wave-18 backward-compatible)
    base_cfg_path = REPO_ROOT / "configs" / "base_distill.yaml"
    base_cfg = _load_yaml_with_base(base_cfg_path)
    assert base_cfg["self_kd"]["ckpt2"] == ""
    assert base_cfg["self_kd"]["arch2"] == ""
    assert float(base_cfg["self_kd"]["ens_alpha"]) == 0.5
    assert float(base_cfg["loss"]["hard_frame_mine_alpha"]) == 0.0

    # 2. Build tiny dataset + 2 heterogeneous champion checkpoints with distinct ref_hw
    data_root = tmp_path / "data"
    manifest = _make_tiny_vos_manifest(data_root, num_videos=2, num_frames=6, hw=(64, 96))

    torch.manual_seed(101)
    c1 = _ToyVideoVOSForTests()
    c2 = _ToyWave18VideoVOSForTests()
    ck1 = tmp_path / "champ1.ckpt"
    ck2 = tmp_path / "champ2.ckpt"
    torch.save({"arch": "toy_video_vos", "ref_hw": [48, 80], "window_t": 8, "ema_model": c1.state_dict()}, ck1)
    torch.save({"arch": "toy_video_vos_w18", "ref_hw": [64, 96], "window_t": 6, "ema_model": c2.state_dict()}, ck2)

    cfg_path = tmp_path / "w19_smoke.yaml"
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

    # 3. E2E train_distill with Dual-Champion Ensemble Self-KD + Online Hard-Frame Mining
    run_w19 = tmp_path / "run_w19"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train_distill",
            "--config",
            str(cfg_path),
            "--run-dir",
            str(run_w19),
            "--teacher-stop-frac",
            "0.5",
            "--self-kd-ckpt",
            str(ck1),
            "--self-kd-ckpt2",
            str(ck2),
            "--self-kd-ens-alpha",
            "0.60",
            "--self-kd-logit-weight",
            "0.50",
            "--self-kd-temp",
            "2.0",
            "--hard-frame-mine-alpha",
            "0.40",
            "--multimask-oracle-weight",
            "0.30",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    summary = json.loads((run_w19 / "summary.json").read_text(encoding="utf-8"))
    assert summary["nan_skips"] == 0
    assert summary["self_kd_arch"] == "toy_video_vos"
    assert summary["self_kd_arch2"] == "toy_video_vos_w18"
    assert math.isclose(float(summary["self_kd_ens_alpha"]), 0.60, abs_tol=1e-5)
    assert math.isclose(float(summary["hard_frame_mine_alpha"]), 0.40, abs_tol=1e-5)
    assert summary["self_kd_info"]["ref_hw"] == [48, 80]
    assert summary["self_kd_info2"]["ref_hw"] == [64, 96]

    recs = [
        json.loads(line)
        for line in (run_w19 / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and '"loss_self_kd"' in line
    ]
    assert len(recs) == 4
    assert recs[0]["loss_self_kd"] > 0.0 and recs[1]["loss_self_kd"] > 0.0
    assert recs[0]["loss_feat"] > 0.0 and recs[1]["loss_feat"] > 0.0
    assert recs[2]["loss_self_kd"] == 0.0 and recs[3]["loss_self_kd"] == 0.0
    assert recs[2]["loss_feat"] == 0.0 and recs[3]["loss_feat"] == 0.0

    # Verify saved checkpoint is 100% pure-student strict=True (zero teacher1/teacher2 weights leaked)
    last_ck = torch.load(run_w19 / "last.ckpt", map_location="cpu", weights_only=False)
    fresh = build_student_model({"arch": "toy_video_vos_w18"}, (64, 96), 4)
    fresh.load_state_dict(last_ck["model"], strict=True)

    # 4. E2E standalone CLI `python -m src.optim.ensemble_eval` across both heterogeneous checkpoints
    ens_json = tmp_path / "ens_cli.json"
    proc_e = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.optim.ensemble_eval",
            "--ckpts",
            str(ck1),
            str(ck2),
            "--weights",
            "0.6",
            "0.4",
            "--manifest",
            str(manifest),
            "--data-root",
            str(data_root),
            "--max-short-side",
            "64",
            "--max-long-side",
            "96",
            "--eval-tta-hflip",
            "--sequential-offload",
            "--out-json",
            str(ens_json),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_e.returncode == 0, f"STDOUT:\n{proc_e.stdout}\nSTDERR:\n{proc_e.stderr}"
    ens_rep = json.loads(ens_json.read_text(encoding="utf-8"))
    assert len(ens_rep["members"]) == 2
    assert ens_rep["members"][0]["ref_hw"] == [48, 80] and ens_rep["members"][1]["ref_hw"] == [64, 96]
    assert ens_rep["eval_tta_hflip"] is True and ens_rep["sequential_offload"] is True
    assert "tiny_val" in ens_rep["results"]
    assert ens_rep["results"]["tiny_val"]["num_videos"] == 2
    assert math.isfinite(float(ens_rep["results"]["tiny_val"]["JF_mean"]))
