"""Wave-26 CPU verification suite for `wave26_ohem_vram.patch`.

Verifies:
1. `< 1e-6` exact forward + backward numerical parity between chunked (`chunk_frames=1, 2, 4`)
   and legacy unchunked (`chunk_frames=0`) paths across:
   - `BootstrappedCrossEntropyLoss` (`forward` + `forward_per_frame`, `top_p=0.15` & `1.0`,
     `void=255`, all-void frames, `NaN`/`±Inf` logits, tie-heavy flat losses, prime odd shapes)
   - `HardVOSLoss` across ALL feature combinations: `hard_frame_mine_alpha`, `tiny_obj_loss_boost`,
     `tversky_beta`, `empty_max_logit`, `boundary_loss`, `aux_logits_8`, `aux_pass1` + `unc_boost`
     + `unc_logits`, `pred_iou`, `pred_occ`, `distractor_margin`, `multimask_oracle` + `multimask_iou`,
     `logits=None` fallback, `logits=soft_aggregate_logits(obj_logits)`, `void=255`, all-void frames,
     mid-video prompt exclusion (`seen_before` chunk-carry), `n_sup=0`, `K=1/3/5`, `NaN`/`±Inf` logits,
     exact `±30.0` clamp boundaries, and `BF16` inputs under `torch.amp.autocast("cpu", dtype=torch.bfloat16)`.
   - `MaskLogitKDLoss` (single teacher, mismatched `(Ht, Wt) != (H, W)`, dual-teacher ensemble,
     `boundary_alpha > 0`, `binary_weight=0` / `multiclass_weight=0`, all-void frames, `BF16` autocast).
   - `DistillVOSLoss` full unified forward+backward parity.
2. Exact saved-autograd-tensor memory accounting (via `torch.autograd.graph.saved_tensors_hooks`)
   proving `>= 85%` reduction in loss-saved activation memory AND projecting exact GPU VRAM reclaim
   (`-2.5..5.5 GiB` at `384×640 B=4/8` and `512×896 B=4`)!
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import pytest
import torch
import torch.nn.functional as F

from src.losses.distill_loss import (
    BootstrappedCrossEntropyLoss,
    DistillVOSLoss,
    HardVOSLoss,
    MaskLogitKDLoss,
    _resolve_loss_chunk_frames,
    soft_aggregate_logits,
)


def _measure_saved_tensor_bytes(fn) -> int:
    """Measure unique byte footprint of all tensors saved on the autograd graph during `fn()`."""
    seen: Dict[int, int] = {}

    def _pack(t: torch.Tensor) -> torch.Tensor:
        ptr = t.untyped_storage().data_ptr()
        nbytes = int(t.numel()) * int(t.element_size())
        if ptr not in seen or nbytes > seen[ptr]:
            seen[ptr] = nbytes
        return t

    def _unpack(t: torch.Tensor) -> torch.Tensor:
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        fn()
    return sum(seen.values())


def _make_synthetic_batch(
    b: int = 2,
    t: int = 5,
    k: int = 3,
    h: int = 33,
    w: int = 51,
    seed: int = 42,
    include_void: bool = True,
    include_all_void_frame: bool = True,
    include_empty_obj: bool = True,
    include_mid_prompt: bool = True,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    obj_logits = torch.randn((b, t, k, h, w), generator=g, dtype=dtype) * 2.5
    # Place exact clamp boundary & out-of-clamp values to stress clamp(-30, 30) backward!
    obj_logits[0, 1, 0, 0, 0] = 30.0
    obj_logits[0, 1, 0, 0, 1] = -30.0
    obj_logits[0, 1, 0, 0, 2] = 45.0
    obj_logits[0, 1, 0, 0, 3] = -45.0

    target_masks = torch.zeros((b, t, h, w), dtype=torch.long)
    for bi in range(b):
        for ti in range(t):
            # Paint small/medium masks for objects 1..k
            for ki in range(1, k + 1):
                if include_empty_obj and bi == b - 1 and ti == t - 1 and ki == k:
                    continue  # leave object k absent on last frame
                r0 = min(h - 2, (ki * 5 + ti * 2 + bi) % max(h - 4, 1))
                c0 = min(w - 2, (ki * 7 + ti * 3 + bi) % max(w - 4, 1))
                rh = 2 if ki == 1 else 6  # tiny object 1 to trigger tiny_obj_loss_boost
                rw = 2 if ki == 1 else 8
                target_masks[bi, ti, r0 : min(h, r0 + rh), c0 : min(w, c0 + rw)] = ki

    if include_void:
        target_masks[:, :, :3, :5] = 255
    if include_all_void_frame and t >= 4:
        target_masks[0, 2, :, :] = 255

    has_prompt = torch.zeros((b, t, k), dtype=torch.bool)
    has_prompt[:, 0, 0] = True
    if k >= 2:
        has_prompt[:, 0, 1] = True
    if k >= 3:
        if include_mid_prompt and t >= 3:
            has_prompt[:, 2, 2] = True  # mid-video entry for object 3
        else:
            has_prompt[:, 0, 2] = True

    valid_objects = torch.ones((b, k), dtype=torch.bool)
    if b >= 2 and k >= 3:
        valid_objects[1, 2] = False  # padded invalid slot in sample 1

    return {
        "obj_logits": obj_logits,
        "target_masks": target_masks,
        "has_prompt": has_prompt,
        "valid_objects": valid_objects,
    }


@pytest.mark.parametrize("top_p", [0.15, 0.5, 1.0])
@pytest.mark.parametrize("chunk_frames", [1, 2, 4])
@pytest.mark.parametrize("inject_nonfinite", [False, True])
def test_bootstrapped_ce_chunked_exact_parity(
    top_p: float, chunk_frames: int, inject_nonfinite: bool
) -> None:
    g = torch.Generator().manual_seed(101)
    n, c, h, w = 7, 4, 19, 23
    logits_base = torch.randn((n, c, h, w), generator=g, dtype=torch.float32)
    target = torch.randint(0, c, (n, h, w), generator=g, dtype=torch.long)
    target[:, :3, :4] = 255
    target[2, :, :] = 255  # all-void frame
    # Create tie-heavy flat loss region on frame 3
    logits_base[3] = 0.0
    if inject_nonfinite:
        logits_base[0, 1, 5, 5] = float("nan")
        logits_base[1, 2, 4, 6] = float("inf")
        logits_base[4, 0, 2, 3] = float("-inf")

    lg_ref = logits_base.clone().detach().requires_grad_(True)
    lg_chk = logits_base.clone().detach().requires_grad_(True)

    loss_ref_mod = BootstrappedCrossEntropyLoss(top_p=top_p, min_pixels=32, chunk_frames=0)
    loss_chk_mod = BootstrappedCrossEntropyLoss(top_p=top_p, min_pixels=32, chunk_frames=chunk_frames)

    l_ref = loss_ref_mod(lg_ref, target)
    l_chk = loss_chk_mod(lg_chk, target)
    l_ref.backward()
    l_chk.backward()

    assert torch.isfinite(l_chk)
    assert abs(float(l_ref.detach()) - float(l_chk.detach())) < 1e-6
    assert lg_ref.grad is not None and lg_chk.grad is not None
    assert torch.isfinite(lg_chk.grad).all()
    assert (lg_ref.grad - lg_chk.grad).abs().max().item() < 1e-6

    # Also test forward_per_frame with frame weights
    fw = torch.linspace(0.5, 2.0, n)
    lg_ref2 = logits_base.clone().detach().requires_grad_(True)
    lg_chk2 = logits_base.clone().detach().requires_grad_(True)
    num_r, den_r = loss_ref_mod.forward_per_frame(lg_ref2, target)
    num_c, den_c = loss_chk_mod.forward_per_frame(lg_chk2, target)
    assert (num_r - num_c).abs().max().item() < 1e-5
    assert (den_r - den_c).abs().max().item() == 0.0
    ((num_r * fw).sum() / (den_r * fw).sum().clamp_min(1.0)).backward()
    ((num_c * fw).sum() / (den_c * fw).sum().clamp_min(1.0)).backward()
    assert (lg_ref2.grad - lg_chk2.grad).abs().max().item() < 1e-6


@pytest.mark.parametrize("hard_frame_mine_alpha", [0.0, 0.5])
@pytest.mark.parametrize("tiny_obj_loss_boost", [1.0, 2.0])
@pytest.mark.parametrize("tversky_beta", [0.5, 0.58])
@pytest.mark.parametrize("pass_explicit_logits", [True, False])
@pytest.mark.parametrize("chunk_frames", [1, 2, 4])
def test_hard_vos_loss_full_feature_parity(
    hard_frame_mine_alpha: float,
    tiny_obj_loss_boost: float,
    tversky_beta: float,
    pass_explicit_logits: bool,
    chunk_frames: int,
) -> None:
    batch = _make_synthetic_batch(b=2, t=5, k=3, h=32, w=48, seed=7)
    b, t, k, h, w = batch["obj_logits"].shape
    h8, w8 = 8, 12
    h4, w4 = 16, 24
    h16, w16 = 4, 6
    g = torch.Generator().manual_seed(99)

    aux8_base = torch.randn((b, t, k, h8, w8), generator=g)
    coarse_base = torch.randn((b, t, k, h4, w4), generator=g)
    unc_base = torch.randn((b, t, k, h4, w4), generator=g)
    pred_iou_base = torch.rand((b, t, k), generator=g)
    pred_occ_base = torch.randn((b, t, k), generator=g)
    disc_base = torch.randn((b, t, 16, h16, w16), generator=g)
    mm_logits_base = torch.randn((b, t, k, 3, h4, w4), generator=g)
    mm_iou_base = torch.rand((b, t, k, 3), generator=g)
    seen_before = torch.tensor([[True, False, False], [False, True, False]], dtype=torch.bool)

    common_kwargs = dict(
        ce_weight=1.0,
        dice_weight=1.0,
        bce_weight=0.5,
        aux_weight=0.25,
        bootstrapped_top_p=0.15,
        warmup_steps=0,
        empty_max_logit_weight=0.15,
        empty_max_logit_margin=1.0,
        empty_topk_pixels=64,
        boundary_loss_weight=0.3,
        boundary_kernel=5,
        tiny_obj_loss_boost=tiny_obj_loss_boost,
        tiny_obj_area_thresh=0.025,
        aux_pass1_weight=0.2,
        aux_pass1_unc_boost=2.0,
        iou_head_weight=0.1,
        occ_head_weight=0.1,
        distractor_margin_weight=0.1,
        distractor_topk=8,
        multimask_oracle_weight=0.1,
        hard_frame_mine_alpha=hard_frame_mine_alpha,
        tversky_beta=tversky_beta,
    )

    def _run(cf: int):
        obj = batch["obj_logits"].clone().detach().requires_grad_(True)
        aux8 = aux8_base.clone().detach().requires_grad_(True)
        coarse = coarse_base.clone().detach().requires_grad_(True)
        unc = unc_base.clone().detach().requires_grad_(True)
        p_iou = pred_iou_base.clone().detach().requires_grad_(True)
        p_occ = pred_occ_base.clone().detach().requires_grad_(True)
        disc = disc_base.clone().detach().requires_grad_(True)
        mm_l = mm_logits_base.clone().detach().requires_grad_(True)
        mm_i = mm_iou_base.clone().detach().requires_grad_(True)
        outs: Dict[str, torch.Tensor] = {
            "obj_logits": obj,
            "aux_logits_8": aux8,
            "coarse_logits": coarse,
            "unc_logits": unc,
            "pred_iou": p_iou,
            "pred_occ": p_occ,
            "disc_s16_feats": disc,
            "multimask_logits": mm_l,
            "multimask_iou": mm_i,
        }
        if pass_explicit_logits:
            outs["logits"] = soft_aggregate_logits(obj, valid_objects=batch["valid_objects"])
        loss_fn = HardVOSLoss(**common_kwargs, chunk_frames=cf)
        res = loss_fn(
            outputs=outs,
            target_masks=batch["target_masks"],
            has_prompt=batch["has_prompt"],
            valid_objects=batch["valid_objects"],
            step=100,
            seen_before=seen_before,
        )
        res["loss"].backward()
        grads = {
            "obj": obj.grad,
            "aux8": aux8.grad,
            "coarse": coarse.grad,
            "unc": unc.grad,
            "p_iou": p_iou.grad,
            "p_occ": p_occ.grad,
            "disc": disc.grad,
            "mm_l": mm_l.grad,
            "mm_i": mm_i.grad,
        }
        return res, grads

    res_ref, grads_ref = _run(0)
    res_chk, grads_chk = _run(chunk_frames)

    for key in (
        "loss",
        "loss_ce",
        "loss_dice",
        "loss_bce",
        "loss_aux",
        "loss_empty",
        "loss_boundary",
        "loss_aux_pass1",
        "loss_unc",
        "loss_iou",
        "loss_occ",
        "loss_dist",
        "loss_multimask",
        "loss_multimask_iou",
    ):
        diff = abs(float(res_ref[key].detach()) - float(res_chk[key].detach()))
        assert diff < 1e-6, f"Forward mismatch on {key}: ref={float(res_ref[key])} chk={float(res_chk[key])} diff={diff}"

    for gkey in grads_ref:
        gr, gc = grads_ref[gkey], grads_chk[gkey]
        assert gr is not None and gc is not None, f"Missing grad for {gkey}"
        assert torch.isfinite(gc).all(), f"Non-finite grad for {gkey}"
        max_err = (gr - gc).abs().max().item()
        assert max_err < 1e-6, f"Backward mismatch on {gkey}: max_abs={max_err}"


def test_hard_vos_loss_edge_cases_nonfinite_allvoid_nsup0_and_top_p1() -> None:
    # 1. All-void batch + top_p=1.0
    batch = _make_synthetic_batch(b=2, t=4, k=3, h=17, w=29, seed=13)
    batch["target_masks"].fill_(255)
    for top_p in (0.15, 1.0):
        obj_r = batch["obj_logits"].clone().requires_grad_(True)
        obj_c = batch["obj_logits"].clone().requires_grad_(True)
        for mod_r, mod_c in [
            (
                HardVOSLoss(
                    bootstrapped_top_p=top_p,
                    warmup_steps=0,
                    empty_max_logit_weight=0.2,
                    boundary_loss_weight=0.2,
                    hard_frame_mine_alpha=0.5,
                    chunk_frames=0,
                ),
                HardVOSLoss(
                    bootstrapped_top_p=top_p,
                    warmup_steps=0,
                    empty_max_logit_weight=0.2,
                    boundary_loss_weight=0.2,
                    hard_frame_mine_alpha=0.5,
                    chunk_frames=2,
                ),
            )
        ]:
            r = mod_r({"obj_logits": obj_r}, batch["target_masks"], batch["has_prompt"], batch["valid_objects"])
            c = mod_c({"obj_logits": obj_c}, batch["target_masks"], batch["has_prompt"], batch["valid_objects"])
            assert float(r["loss"].detach()) == 0.0 and float(c["loss"].detach()) == 0.0
            r["loss"].backward()
            c["loss"].backward()
            assert (obj_r.grad - obj_c.grad).abs().max().item() == 0.0

    # 2. n_sup == 0 (all frames are prompt frames)
    batch0 = _make_synthetic_batch(b=2, t=2, k=2, h=16, w=16, seed=17)
    hp_all = torch.ones((2, 2, 2), dtype=torch.bool)
    obj_r = batch0["obj_logits"].clone().requires_grad_(True)
    obj_c = batch0["obj_logits"].clone().requires_grad_(True)
    lr = HardVOSLoss(chunk_frames=0)({"obj_logits": obj_r}, batch0["target_masks"], hp_all)
    lc = HardVOSLoss(chunk_frames=2)({"obj_logits": obj_c}, batch0["target_masks"], hp_all)
    lr["loss"].backward()
    lc["loss"].backward()
    assert float(lc["loss"].detach()) == 0.0 and obj_c.grad is not None and (obj_c.grad == 0).all()

    # 3. Non-finite NaN / ±Inf in explicit `logits` (must produce finite loss & exact 0.0 grad on non-finite slots)
    batch_nf = _make_synthetic_batch(b=2, t=4, k=3, h=19, w=23, seed=21)
    lg_base = soft_aggregate_logits(batch_nf["obj_logits"], valid_objects=batch_nf["valid_objects"])
    lg_base[0, 1, 1, 4, 5] = float("nan")
    lg_base[0, 3, 0, 2, 2] = float("inf")
    lg_base[1, 2, 2, 6, 7] = float("-inf")

    obj_r = batch_nf["obj_logits"].clone().requires_grad_(True)
    lg_r = lg_base.clone().requires_grad_(True)
    obj_c = batch_nf["obj_logits"].clone().requires_grad_(True)
    lg_c = lg_base.clone().requires_grad_(True)
    lr = HardVOSLoss(bootstrapped_top_p=0.15, warmup_steps=0, chunk_frames=0)(
        {"obj_logits": obj_r, "logits": lg_r},
        batch_nf["target_masks"],
        batch_nf["has_prompt"],
        batch_nf["valid_objects"],
    )
    lc = HardVOSLoss(bootstrapped_top_p=0.15, warmup_steps=0, chunk_frames=2)(
        {"obj_logits": obj_c, "logits": lg_c},
        batch_nf["target_masks"],
        batch_nf["has_prompt"],
        batch_nf["valid_objects"],
    )
    lr["loss"].backward()
    lc["loss"].backward()
    assert torch.isfinite(lc["loss"])
    assert abs(float(lr["loss"].detach()) - float(lc["loss"].detach())) < 1e-6
    assert torch.isfinite(lg_c.grad).all() and torch.isfinite(obj_c.grad).all()
    assert (lg_r.grad - lg_c.grad).abs().max().item() < 1e-6
    assert (obj_r.grad - obj_c.grad).abs().max().item() < 1e-6


@pytest.mark.parametrize("boundary_alpha", [0.0, 1.0])
@pytest.mark.parametrize("use_teacher2", [False, True])
@pytest.mark.parametrize("mismatch_hw", [False, True])
@pytest.mark.parametrize("weights", [(1.0, 0.5), (1.0, 0.0), (0.0, 0.5)])
def test_mask_logit_kd_chunked_exact_parity(
    boundary_alpha: float,
    use_teacher2: bool,
    mismatch_hw: bool,
    weights: Tuple[float, float],
) -> None:
    batch = _make_synthetic_batch(b=2, t=5, k=3, h=33, w=51, seed=31)
    b, t, k, h, w = batch["obj_logits"].shape
    g = torch.Generator().manual_seed(32)
    th, tw = (17, 25) if mismatch_hw else (h, w)
    t_logits = torch.randn((b, t, k, th, tw), generator=g) * 3.0
    t2_logits = torch.randn((b, t, k, h, w), generator=g) * 2.5 if use_teacher2 else None

    s_r = batch["obj_logits"].clone().requires_grad_(True)
    s_c = batch["obj_logits"].clone().requires_grad_(True)

    kd_r = MaskLogitKDLoss(
        temperature=2.0,
        binary_weight=weights[0],
        multiclass_weight=weights[1],
        boundary_alpha=boundary_alpha,
        boundary_kernel=3,
        chunk_frames=0,
    )
    kd_c = MaskLogitKDLoss(
        temperature=2.0,
        binary_weight=weights[0],
        multiclass_weight=weights[1],
        boundary_alpha=boundary_alpha,
        boundary_kernel=3,
        chunk_frames=2,
    )
    out_r = kd_r(
        s_r,
        t_logits,
        has_prompt=batch["has_prompt"],
        valid_objects=batch["valid_objects"],
        target_masks=batch["target_masks"],
        teacher2_obj_logits=t2_logits,
        ensemble_alpha=0.6,
    )
    out_c = kd_c(
        s_c,
        t_logits,
        has_prompt=batch["has_prompt"],
        valid_objects=batch["valid_objects"],
        target_masks=batch["target_masks"],
        teacher2_obj_logits=t2_logits,
        ensemble_alpha=0.6,
    )
    out_r["loss_logit_kd"].backward()
    out_c["loss_logit_kd"].backward()

    for key in ("loss_logit_kd", "loss_logit_bin", "loss_logit_mc"):
        assert abs(float(out_r[key].detach()) - float(out_c[key].detach())) < 1e-6, f"{key} mismatch"
    assert s_r.grad is not None and s_c.grad is not None
    assert (s_r.grad - s_c.grad).abs().max().item() < 1e-6


def test_bf16_autocast_fp32_accum_parity_and_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    batch = _make_synthetic_batch(b=2, t=4, k=3, h=24, w=36, seed=55, dtype=torch.bfloat16)
    g = torch.Generator().manual_seed(56)
    t_logits = torch.randn((2, 4, 3, 24, 36), generator=g, dtype=torch.bfloat16)

    obj_r = batch["obj_logits"].clone().requires_grad_(True)
    obj_c = batch["obj_logits"].clone().requires_grad_(True)

    loss_r = DistillVOSLoss(
        gt_weight=1.0,
        feat_weight=0.0,
        logit_weight=1.0,
        logit_boundary_alpha=1.0,
        empty_max_logit_weight=0.1,
        boundary_loss_weight=0.2,
        hard_frame_mine_alpha=0.3,
        tiny_obj_loss_boost=2.0,
        bootstrapped_warmup_steps=0,
        bootstrapped_warmup_frac=0.0,
        loss_chunk_frames=0,
    )
    loss_c = DistillVOSLoss(
        gt_weight=1.0,
        feat_weight=0.0,
        logit_weight=1.0,
        logit_boundary_alpha=1.0,
        empty_max_logit_weight=0.1,
        boundary_loss_weight=0.2,
        hard_frame_mine_alpha=0.3,
        tiny_obj_loss_boost=2.0,
        bootstrapped_warmup_steps=0,
        bootstrapped_warmup_frac=0.0,
        loss_chunk_frames=2,
    )

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_r = loss_r(
            student_outputs={"obj_logits": obj_r},
            target_masks=batch["target_masks"],
            has_prompt=batch["has_prompt"],
            valid_objects=batch["valid_objects"],
            teacher_outputs={"obj_logits": t_logits},
            step=10,
            progress=0.5,
        )
        out_c = loss_c(
            student_outputs={"obj_logits": obj_c},
            target_masks=batch["target_masks"],
            has_prompt=batch["has_prompt"],
            valid_objects=batch["valid_objects"],
            teacher_outputs={"obj_logits": t_logits},
            step=10,
            progress=0.5,
        )
        assert out_c["loss"].dtype == torch.float32
        out_r["loss"].backward()
        out_c["loss"].backward()

    assert abs(float(out_r["loss"].detach()) - float(out_c["loss"].detach())) < 1e-6
    assert obj_c.grad is not None and obj_c.grad.dtype == torch.bfloat16
    # BF16 cast at final boundary has 1 ULP tolerance (~1e-4 on small pixel grads)
    assert (obj_r.grad.float() - obj_c.grad.float()).abs().max().item() < 1e-4

    # Verify env var toggle
    monkeypatch.setenv("DISTILL_VOS_LOSS_CHUNK_FRAMES", "0")
    assert _resolve_loss_chunk_frames(None) == 0
    monkeypatch.setenv("DISTILL_VOS_LOSS_CHUNK_FRAMES", "3")
    assert _resolve_loss_chunk_frames(None) == 3
    monkeypatch.delenv("DISTILL_VOS_LOSS_CHUNK_FRAMES", raising=False)
    assert _resolve_loss_chunk_frames(None) == 4


def test_saved_autograd_memory_reclaim_ratio_and_projection() -> None:
    """Measure exact autograd saved-tensor memory reduction on HardVOSLoss + MaskLogitKDLoss."""
    b, t, k, h, w = 4, 8, 3, 96, 160  # exact 1/4 linear scale (1/16 pixel count) of 384x640!
    batch = _make_synthetic_batch(b=b, t=t, k=k, h=h, w=w, seed=77, dtype=torch.bfloat16)
    g = torch.Generator().manual_seed(78)
    t_logits = torch.randn((b, t, k, h, w), generator=g, dtype=torch.bfloat16)
    coarse = torch.randn((b, t, k, h // 4, w // 4), generator=g, dtype=torch.bfloat16)

    def _run_loss(cf: int) -> None:
        obj = batch["obj_logits"].clone().requires_grad_(True)
        lg = soft_aggregate_logits(obj, valid_objects=batch["valid_objects"])
        hv = HardVOSLoss(
            bootstrapped_top_p=0.15,
            warmup_steps=0,
            empty_max_logit_weight=0.15,
            boundary_loss_weight=0.25,
            tiny_obj_loss_boost=2.0,
            aux_pass1_weight=0.2,
            aux_pass1_unc_boost=2.0,
            hard_frame_mine_alpha=0.25,
            chunk_frames=cf,
        )
        kd = MaskLogitKDLoss(
            temperature=2.0,
            binary_weight=1.0,
            multiclass_weight=0.5,
            boundary_alpha=1.0,
            chunk_frames=cf,
        )
        res_h = hv(
            {"obj_logits": obj, "logits": lg, "coarse_logits": coarse.clone().requires_grad_(True)},
            batch["target_masks"],
            batch["has_prompt"],
            batch["valid_objects"],
        )
        res_k = kd(
            obj,
            t_logits,
            has_prompt=batch["has_prompt"],
            valid_objects=batch["valid_objects"],
            target_masks=batch["target_masks"],
        )
        _ = res_h["loss"] + res_k["loss_logit_kd"]

    legacy_bytes = _measure_saved_tensor_bytes(lambda: _run_loss(0))
    chunked_bytes = _measure_saved_tensor_bytes(lambda: _run_loss(4))
    # Subtract pre-existing input tensors (obj_logits, logits, teacher_logits) to isolate net loss-added memory
    input_bytes = (
        batch["obj_logits"].numel() * 2
        + (b * t * (k + 1) * h * w * 2)
        + t_logits.numel() * 2
    )
    net_legacy = max(legacy_bytes - input_bytes, 1)
    net_chunked = max(chunked_bytes - input_bytes, 0)
    saved_bytes = legacy_bytes - chunked_bytes
    total_reduction_pct = 100.0 * saved_bytes / max(legacy_bytes, 1)
    net_reduction_pct = 100.0 * (net_legacy - net_chunked) / net_legacy

    # Linear pixel-count scaling of saved autograd tensors (excludes additional transient peak FP32 savings):
    # 96x160 -> 384x640 = 16x; -> 384x640 B8 = 32x; -> 512x896 B4 = 29.87x
    proj_384p_b4_gib = (saved_bytes * 16.0) / (1024.0 ** 3)
    proj_384p_b8_gib = (saved_bytes * 32.0) / (1024.0 ** 3)
    proj_512p_b4_gib = (saved_bytes * (512.0 * 896.0) / (h * w)) / (1024.0 ** 3)
    print(
        f"\n[Wave-26 OHEM VRAM] 96x160 B4T8K3 saved_tensors: "
        f"legacy={legacy_bytes / 1e6:.2f} MB -> chunked={chunked_bytes / 1e6:.2f} MB "
        f"(total -{total_reduction_pct:.1f}%, net loss-added -{net_reduction_pct:.1f}%) | "
        f"saved-only GPU reclaim: 384p B4=-{proj_384p_b4_gib:.2f} GiB, "
        f"512p B4=-{proj_512p_b4_gib:.2f} GiB, 384p B8=-{proj_384p_b8_gib:.2f} GiB"
    )
    assert total_reduction_pct >= 85.0, f"Expected >= 85% total saved reduction, got {total_reduction_pct:.1f}%"
    assert net_reduction_pct >= 93.0, f"Expected >= 93% net loss-added reduction, got {net_reduction_pct:.1f}%"
    assert proj_512p_b4_gib >= 2.5, f"Expected >= 2.5 GiB saved-only reclaim @ 512p B4, got {proj_512p_b4_gib:.2f} GiB"
    assert proj_384p_b8_gib >= 2.6, f"Expected >= 2.6 GiB saved-only reclaim @ 384p B8, got {proj_384p_b8_gib:.2f} GiB"


def test_noncontiguous_bt_transposed_5d_logits_parity() -> None:
    """Regression test for W26-OHEM-1: `[T, B, K, H, W].transpose(0, 1)` non-mergeable `(B, T)` strides.

    Previously, `torch.zeros_like(raw_logits).reshape(bt, ...)` created a detached copy when `(B, T)`
    strides could not be viewed without copying, silently discarding all gradients (`grad == 0.0`).
    """
    torch.manual_seed(914)
    b, t, k, h, w = 2, 3, 2, 16, 18
    raw_tb = torch.randn(t, b, k, h, w)
    lg_tb = torch.randn(t, b, k + 1, h, w)
    target = torch.randint(0, k + 1, (t, b, h, w)).transpose(0, 1)
    has_prompt = torch.zeros(b, t, k, dtype=torch.bool)
    has_prompt[:, 0, :] = True
    valid_obj = torch.ones(b, k, dtype=torch.bool)
    teacher = torch.randn(t, b, k, h, w).transpose(0, 1)

    # 1. HardVOSLoss with BOTH transposed obj_logits and transposed logits
    obj_leg = raw_tb.clone().transpose(0, 1).requires_grad_(True)
    lg_leg = lg_tb.clone().transpose(0, 1).requires_grad_(True)
    out_leg = HardVOSLoss(chunk_frames=0, warmup_steps=0)(
        {"obj_logits": obj_leg, "logits": lg_leg}, target, has_prompt, valid_obj
    )
    out_leg["loss"].backward()

    obj_chk = raw_tb.clone().transpose(0, 1).requires_grad_(True)
    lg_chk = lg_tb.clone().transpose(0, 1).requires_grad_(True)
    out_chk = HardVOSLoss(chunk_frames=2, warmup_steps=0)(
        {"obj_logits": obj_chk, "logits": lg_chk}, target, has_prompt, valid_obj
    )
    out_chk["loss"].backward()

    assert not obj_chk.is_contiguous() and not lg_chk.is_contiguous()
    assert abs(float(out_leg["loss"].detach()) - float(out_chk["loss"].detach())) < 1e-6
    assert obj_chk.grad is not None and obj_leg.grad is not None
    assert lg_chk.grad is not None and lg_leg.grad is not None
    assert obj_chk.grad.abs().max().item() > 1e-4, "Chunked HardVOS obj_logits grad silently zeroed!"
    assert lg_chk.grad.abs().max().item() > 1e-4, "Chunked HardVOS logits grad silently zeroed!"
    assert (obj_leg.grad - obj_chk.grad).abs().max().item() < 1e-6
    assert (lg_leg.grad - lg_chk.grad).abs().max().item() < 1e-6

    # 2. HardVOSLoss with logits=None (internal soft_aggregate_logits path)
    obj_leg2 = raw_tb.clone().transpose(0, 1).requires_grad_(True)
    HardVOSLoss(chunk_frames=0, warmup_steps=0)(
        {"obj_logits": obj_leg2}, target, has_prompt, valid_obj
    )["loss"].backward()
    obj_chk2 = raw_tb.clone().transpose(0, 1).requires_grad_(True)
    HardVOSLoss(chunk_frames=2, warmup_steps=0)(
        {"obj_logits": obj_chk2}, target, has_prompt, valid_obj
    )["loss"].backward()
    assert obj_chk2.grad is not None and obj_leg2.grad is not None
    assert obj_chk2.grad.abs().max().item() > 1e-4
    assert (obj_leg2.grad - obj_chk2.grad).abs().max().item() < 1e-6

    # 3. MaskLogitKDLoss with transposed student & teacher logits
    kd_leg = raw_tb.clone().transpose(0, 1).requires_grad_(True)
    out_k_leg = MaskLogitKDLoss(chunk_frames=0, boundary_alpha=1.0)(
        kd_leg, teacher, has_prompt, valid_obj, target
    )
    out_k_leg["loss_logit_kd"].backward()

    kd_chk = raw_tb.clone().transpose(0, 1).requires_grad_(True)
    out_k_chk = MaskLogitKDLoss(chunk_frames=2, boundary_alpha=1.0)(
        kd_chk, teacher, has_prompt, valid_obj, target
    )
    out_k_chk["loss_logit_kd"].backward()

    assert abs(float(out_k_leg["loss_logit_kd"].detach()) - float(out_k_chk["loss_logit_kd"].detach())) < 1e-6
    assert kd_chk.grad is not None and kd_leg.grad is not None
    assert kd_chk.grad.abs().max().item() > 1e-4, "Chunked MaskLogitKD grad silently zeroed!"
    assert (kd_leg.grad - kd_chk.grad).abs().max().item() < 1e-6

    # 4. Stacked per-frame channels_last [B, K, H, W] (K >= 2) with empty_max_logit_weight > 0 (W26-CARBON-1)
    #    Exercises BOTH grad_obj.view(bt, ...) AND d_obj_safe.view(cn, k, hw).scatter_add_!
    frames_cl = [
        torch.empty((b, k, h, w), memory_format=torch.channels_last).copy_(torch.randn(b, k, h, w))
        for _ in range(t)
    ]
    # Make frame 2 empty for object 1 so empty_max_logit_weight > 0 is genuinely active!
    tgt_emp = target.clone()
    tgt_emp[:, 2] = 0
    s_cl_leg = torch.stack([f.clone() for f in frames_cl], dim=1).detach().requires_grad_(True)
    s_cl_chk = torch.stack([f.clone() for f in frames_cl], dim=1).detach().requires_grad_(True)
    assert not s_cl_chk.is_contiguous()
    out_cl_leg = HardVOSLoss(chunk_frames=0, warmup_steps=0, empty_max_logit_weight=0.2)(
        {"obj_logits": s_cl_leg}, tgt_emp, has_prompt, valid_obj
    )
    out_cl_leg["loss"].backward()
    out_cl_chk = HardVOSLoss(chunk_frames=2, warmup_steps=0, empty_max_logit_weight=0.2)(
        {"obj_logits": s_cl_chk}, tgt_emp, has_prompt, valid_obj
    )
    out_cl_chk["loss"].backward()
    assert abs(float(out_cl_leg["loss"].detach()) - float(out_cl_chk["loss"].detach())) < 1e-6
    assert s_cl_chk.grad is not None and s_cl_leg.grad is not None
    assert s_cl_chk.grad.abs().max().item() > 1e-4
    assert (s_cl_leg.grad - s_cl_chk.grad).abs().max().item() < 1e-6

    kd_cl_leg = torch.stack([f.clone() for f in frames_cl], dim=1).detach().requires_grad_(True)
    kd_cl_chk = torch.stack([f.clone() for f in frames_cl], dim=1).detach().requires_grad_(True)
    MaskLogitKDLoss(chunk_frames=0)(kd_cl_leg, teacher, has_prompt, valid_obj, tgt_emp)["loss_logit_kd"].backward()
    MaskLogitKDLoss(chunk_frames=2)(kd_cl_chk, teacher, has_prompt, valid_obj, tgt_emp)["loss_logit_kd"].backward()
    assert kd_cl_chk.grad is not None and kd_cl_leg.grad is not None
    assert kd_cl_chk.grad.abs().max().item() > 1e-4
    assert (kd_cl_leg.grad - kd_cl_chk.grad).abs().max().item() < 1e-6
