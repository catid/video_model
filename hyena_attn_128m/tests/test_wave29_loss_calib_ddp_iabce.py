"""Wave-29 P1 tests: Loss Calibration, Exact DDP Denom Sync, & RF-DETR IA-BCE/QFL.

Strictly CPU-only verification of:
1. Exact 0.00e+00 legacy default parity (chunked & eager, fwd & grads).
2. Exact chunked == eager parity across all 6 opt-in Wave-29 P1 flags individually & combined.
3. FP64 finite-difference `torch.autograd.gradcheck` on smooth soft-capped `empty_softcap_tau`
   inside `_ChunkedHardVOSFullResFn` AND on `_compute_occ_head_loss_elem` (IA-BCE + asymmetric
   `gamma_neg` + `gt_iou.detach()`).
4. Exact 2-rank uneven-batch DDP parity (`0.5 * (g_r0 + g_r1) == g_global`), `n_sup == 0`
   zero-deadlock participation, and `global_denom == 0` all-absent/all-void zero-NaN safety.
5. Absent-frame SoftDice pathology elimination (`dice_visible_only`), independent `ohem_visible_only`
   & `dice_visible_only` toggles, and bounded smooth `empty_softcap_tau` saturation.
6. CLI & YAML flag plumbing in `src.train_distill` and `DistillVOSLoss`.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from src.losses.distill_loss import (
    DistillVOSLoss,
    HardVOSLoss,
    _ChunkedHardVOSFullResFn,
    _compute_occ_head_loss_elem,
)


def _make_vos_batch(
    seed: int = 123,
    b: int = 2,
    t: int = 4,
    k: int = 2,
    h: int = 16,
    w: int = 16,
    *,
    absent_slots: Optional[List[Tuple[int, int, int]]] = None,
    void_frames: Optional[List[Tuple[int, int]]] = None,
    all_prompt: bool = False,
    dtype: torch.dtype = torch.float32,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    obj_logits = (torch.randn((b, t, k, h, w), generator=g) * 1.3).to(dtype=dtype).requires_grad_(True)
    aux_logits_8 = (torch.randn((b, t, k + 1, max(2, h // 4), max(2, w // 4)), generator=g) * 0.9).to(
        dtype=dtype
    ).requires_grad_(True)
    coarse_logits = (torch.randn((b, t, k + 1, max(2, h // 2), max(2, w // 2)), generator=g) * 0.9).to(
        dtype=dtype
    ).requires_grad_(True)
    pred_iou = torch.sigmoid(torch.randn((b, t, k), generator=g)).to(dtype=dtype).requires_grad_(True)
    pred_occ = (torch.randn((b, t, k), generator=g) * 1.1).to(dtype=dtype).requires_grad_(True)
    disc_s16 = (torch.randn((b, t, 8, max(2, h // 4), max(2, w // 4)), generator=g) * 0.8).to(
        dtype=dtype
    ).requires_grad_(True)

    target_masks = torch.zeros((b, t, h, w), dtype=torch.long)
    # Place distinct objects across frames
    for bi in range(b):
        for ti in range(t):
            target_masks[bi, ti, 2 : h // 2, 2 : w // 2] = 1
            if k >= 2:
                target_masks[bi, ti, h // 2 : h - 2, w // 2 : w - 2] = 2
            # Add a small void strip on frame t-1 to exercise ignore_index=255
            if ti == t - 1 and h >= 8:
                target_masks[bi, ti, 0:2, :] = 255

    if absent_slots:
        for bi, ti, oi in absent_slots:
            if 0 <= bi < b and 0 <= ti < t and 1 <= oi <= k:
                m = target_masks[bi, ti] == oi
                target_masks[bi, ti][m] = 0

    if void_frames:
        for bi, ti in void_frames:
            if 0 <= bi < b and 0 <= ti < t:
                target_masks[bi, ti].fill_(255)

    has_prompt = torch.zeros((b, t, k), dtype=torch.bool)
    if all_prompt:
        has_prompt.fill_(True)
    else:
        has_prompt[:, 0, :] = True

    valid_objects = torch.ones((b, k), dtype=torch.bool)
    outputs = {
        "obj_logits": obj_logits,
        "aux_logits_8": aux_logits_8,
        "coarse_logits": coarse_logits,
        "pred_iou": pred_iou,
        "pred_occ": pred_occ,
        "disc_s16_feats": disc_s16,
    }
    return outputs, target_masks, has_prompt, valid_objects


def _clone_outputs(outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone().requires_grad_(v.requires_grad) for k, v in outputs.items()}


def _run_loss_and_grads(
    loss_fn: HardVOSLoss,
    outputs: Dict[str, torch.Tensor],
    target_masks: torch.Tensor,
    has_prompt: torch.Tensor,
    valid_objects: torch.Tensor,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    outs = _clone_outputs(outputs)
    res = loss_fn(
        outputs=outs,
        target_masks=target_masks,
        has_prompt=has_prompt,
        valid_objects=valid_objects,
        step=500,
        progress=0.5,
    )
    res["loss"].backward()
    grads = {k: (v.grad.detach().clone() if v.grad is not None else torch.zeros_like(v)) for k, v in outs.items()}
    return {k: v.detach().clone() for k, v in res.items()}, grads


@pytest.mark.parametrize("chunk_frames", [0, 2])
def test_w29_p1_legacy_default_exact_zero_delta(chunk_frames: int) -> None:
    outputs, targets, has_prompt, valid_objects = _make_vos_batch(
        seed=7,
        absent_slots=[(0, 2, 1), (1, 1, 2), (1, 3, 1), (1, 3, 2)],
    )
    base_kw = dict(
        ce_weight=1.0,
        dice_weight=1.0,
        bce_weight=0.5,
        aux_weight=0.25,
        empty_max_logit_weight=0.3,
        empty_max_logit_margin=1.0,
        boundary_loss_weight=0.25,
        boundary_kernel=5,
        tiny_obj_loss_boost=1.5,
        aux_pass1_weight=0.25,
        aux_pass1_unc_boost=2.0,
        iou_head_weight=0.2,
        occ_head_weight=0.15,
        occ_head_focal_gamma=2.0,
        occ_head_pos_weight=1.5,
        distractor_margin_weight=0.1,
        hard_frame_mine_alpha=0.25,
        tversky_beta=0.55,
        chunk_frames=chunk_frames,
    )
    loss_default = HardVOSLoss(**base_kw)
    loss_explicit = HardVOSLoss(
        **base_kw,
        occ_head_focal_gamma_neg=None,
        occ_iou_alpha=0.0,
        empty_softcap_tau=0.0,
        ohem_visible_only=False,
        dice_visible_only=False,
        ddp_sync_loss_denom=False,
    )
    res_a, grads_a = _run_loss_and_grads(loss_default, outputs, targets, has_prompt, valid_objects)
    res_b, grads_b = _run_loss_and_grads(loss_explicit, outputs, targets, has_prompt, valid_objects)
    for k in res_a:
        assert float((res_a[k] - res_b[k]).abs().max().item()) == 0.0, f"scalar mismatch on {k}"
    for k in grads_a:
        assert float((grads_a[k] - grads_b[k]).abs().max().item()) == 0.0, f"grad mismatch on {k}"


@pytest.mark.parametrize(
    "flags",
    [
        dict(empty_softcap_tau=2.0),
        dict(ohem_visible_only=True),
        dict(dice_visible_only=True),
        dict(ohem_visible_only=True, dice_visible_only=True),
        dict(occ_head_focal_gamma_neg=0.5, occ_iou_alpha=0.5),
        dict(occ_head_focal_gamma_neg=0.0, occ_iou_alpha=1.0, iou_head_weight=0.0),
        dict(ddp_sync_loss_denom=True),
        dict(
            empty_softcap_tau=2.0,
            ohem_visible_only=True,
            dice_visible_only=True,
            occ_head_focal_gamma_neg=0.5,
            occ_iou_alpha=0.5,
            ddp_sync_loss_denom=True,
            hard_frame_mine_alpha=0.35,
            tiny_obj_loss_boost=1.5,
            aux_pass1_weight=0.25,
            aux_pass1_unc_boost=2.0,
        ),
    ],
)
def test_w29_p1_chunked_vs_eager_parity(flags: Dict[str, object]) -> None:
    outputs, targets, has_prompt, valid_objects = _make_vos_batch(
        seed=42,
        b=2,
        t=4,
        k=2,
        h=16,
        w=16,
        absent_slots=[(0, 2, 1), (0, 2, 2), (1, 1, 2)],
        void_frames=[(1, 2)],
    )
    common = dict(
        ce_weight=1.0,
        dice_weight=1.0,
        bce_weight=0.5,
        aux_weight=0.25,
        empty_max_logit_weight=0.3,
        empty_max_logit_margin=1.0,
        boundary_loss_weight=0.25,
        boundary_kernel=3,
        tiny_obj_loss_boost=1.0,
        aux_pass1_weight=0.2,
        aux_pass1_unc_boost=1.5,
        iou_head_weight=0.2,
        occ_head_weight=0.15,
        occ_head_focal_gamma=2.0,
        occ_head_pos_weight=1.5,
        distractor_margin_weight=0.1,
        hard_frame_mine_alpha=0.0,
        tversky_beta=0.55,
    )
    common.update(flags)
    loss_eager = HardVOSLoss(**common, chunk_frames=0)
    loss_chunk1 = HardVOSLoss(**common, chunk_frames=1)
    loss_chunk2 = HardVOSLoss(**common, chunk_frames=2)

    res_e, grads_e = _run_loss_and_grads(loss_eager, outputs, targets, has_prompt, valid_objects)
    for loss_c in (loss_chunk1, loss_chunk2):
        res_c, grads_c = _run_loss_and_grads(loss_c, outputs, targets, has_prompt, valid_objects)
        for k in res_e:
            diff = float((res_e[k] - res_c[k]).abs().max().item())
            assert diff < 1e-5, f"chunked vs eager scalar {k} diff={diff} flags={flags}"
        for k in grads_e:
            diff = float((grads_e[k] - grads_c[k]).abs().max().item())
            assert diff < 1e-5, f"chunked vs eager grad {k} diff={diff} flags={flags}"


def test_w29_p1_fp64_gradcheck_chunked_empty_softcap_and_core() -> None:
    """Exact FP64 finite-difference gradcheck on _ChunkedHardVOSFullResFn incl. empty_softcap_tau."""
    torch.manual_seed(11)
    b, t, k, h, w = 1, 3, 2, 6, 6
    # Use small smooth logits strictly inside (-30, 30) and non-tied values for topk stability
    raw_obj = (torch.randn((b, t, k, h, w), dtype=torch.float64) * 0.8 + 0.3).requires_grad_(True)
    target_masks = torch.zeros((b, t, h, w), dtype=torch.long)
    # t=0 prompt (not supervised); t=1 obj1 visible & obj2 absent; t=2 both absent (tests empty softcap!)
    target_masks[0, 0, 1:4, 1:4] = 1
    target_masks[0, 0, 2:5, 3:5] = 2
    target_masks[0, 1, 1:4, 1:4] = 1
    target_masks[0, 2, 0, 0] = 255  # 1 void pixel

    bt_indices = torch.tensor([1, 2], dtype=torch.long)
    target_flat = target_masks.reshape(b * t, h, w).index_select(0, bt_indices)
    active_obj_flat = torch.ones((2, k), dtype=torch.bool)
    ignore_pix = target_flat == 255
    valid_pix_count = (~ignore_pix).float().sum(dim=(-2, -1)).unsqueeze(1)
    fg_pix_count = torch.stack(
        [((target_flat == (oi + 1)) & (~ignore_pix)).float().sum(dim=(-2, -1)) for oi in range(k)],
        dim=1,
    )
    vm = torch.ones((2, k), dtype=torch.float32)
    vm_w = vm.clone()
    obj_w = vm.clone()
    is_vis_obj = fg_pix_count >= 0.5

    def _fn(x: torch.Tensor) -> torch.Tensor:
        l_ce, l_dice, l_bce, l_emp, l_bnd, _l_unc, _gt_iou, _den = _ChunkedHardVOSFullResFn.apply(
            x,
            None,
            bt_indices,
            target_flat,
            active_obj_flat,
            ignore_pix,
            valid_pix_count,
            fg_pix_count,
            vm,
            vm_w,
            obj_w,
            is_vis_obj,
            None,
            1.0,   # ce_weight
            1.0,   # dice_weight
            0.5,   # bce_weight
            1.0,   # top_p=1.0 (smooth everywhere for finite diffs)
            1,     # min_pixels
            0.55,  # tversky_beta
            1.0,   # dice_smooth
            0.0,   # hard_frame_mine_alpha
            0.35,  # empty_max_logit_weight
            1.0,   # empty_max_logit_margin
            h * w, # empty_topk_pixels=hw (smooth everywhere for finite diffs)
            0.25,  # boundary_loss_weight
            3,     # boundary_kernel
            0.0,   # aux_pass1_unc_boost
            1,     # chunk_frames=1
            False, # compute_gt_iou
            2.0,   # empty_softcap_tau (Wave-29 smooth tanh softcap!)
            True,  # ohem_visible_only
            True,  # dice_visible_only
            False, # ddp_sync_loss_denom
        )
        return l_ce + l_dice + 0.5 * l_bce + 0.35 * l_emp + 0.25 * l_bnd

    assert torch.autograd.gradcheck(_fn, (raw_obj,), eps=1e-6, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize(
    "g_pos,g_neg,iou_alpha,pos_w",
    [
        (2.0, 0.5, 0.0, 1.0),
        (2.0, 0.5, 0.5, 1.5),
        (2.0, 0.0, 1.0, 1.0),
        (0.0, 1.5, 0.7, 1.2),
        (2.0, None, 0.5, 1.0),
    ],
)
def test_w29_p1_fp64_gradcheck_occ_iabce_and_detach(
    g_pos: float, g_neg: Optional[float], iou_alpha: float, pos_w: float
) -> None:
    torch.manual_seed(19)
    pred_occ = (torch.randn((6, 3), dtype=torch.float64) * 1.2).requires_grad_(True)
    vis_tgt = torch.tensor(
        [
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=torch.float64,
    )
    gt_iou = torch.rand((6, 3), dtype=torch.float64).clamp(0.05, 0.95).requires_grad_(True)

    def _fn(z: torch.Tensor) -> torch.Tensor:
        return _compute_occ_head_loss_elem(
            z,
            vis_tgt,
            gt_iou,
            focal_gamma_pos=g_pos,
            focal_gamma_neg=g_neg,
            pos_weight=pos_w,
            iou_alpha=iou_alpha,
        ).mean()

    assert torch.autograd.gradcheck(_fn, (pred_occ,), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Verify gt_iou is strictly detached (zero gradient flows into gt_iou)
    loss_val = _compute_occ_head_loss_elem(
        pred_occ,
        vis_tgt,
        gt_iou,
        focal_gamma_pos=g_pos,
        focal_gamma_neg=g_neg,
        pos_weight=pos_w,
        iou_alpha=iou_alpha,
    ).sum()
    loss_val.backward()
    assert gt_iou.grad is None


def _run_simulated_2rank_ddp(
    loss_fn: HardVOSLoss,
    r0: Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor],
    r1: Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor],
) -> Tuple[
    Dict[str, torch.Tensor],
    Dict[str, torch.Tensor],
    Dict[str, torch.Tensor],
    Dict[str, torch.Tensor],
    List[int],
]:
    """Exact 2-rank DDP simulation executing rank 0 and rank 1 against their exact summed denominators."""
    # Pass 1: record local denominator vectors on each rank without modifying them,
    # then Pass 2: replay with exact summed tensor injected into dist.all_reduce.
    recorded: List[List[torch.Tensor]] = [[], []]

    def _make_record_all_reduce(rank_idx: int):
        def _fake_all_reduce(t: torch.Tensor, op=None, *args, **kwargs):
            recorded[rank_idx].append(t.detach().clone())
            return None

        return _fake_all_reduce

    with patch.object(dist, "is_available", return_value=True), patch.object(
        dist, "is_initialized", return_value=True
    ), patch.object(dist, "get_world_size", return_value=2):
        for ri, batch in enumerate((r0, r1)):
            with patch.object(dist, "all_reduce", side_effect=_make_record_all_reduce(ri)):
                outs = _clone_outputs(batch[0])
                loss_fn(
                    outputs=outs,
                    target_masks=batch[1],
                    has_prompt=batch[2],
                    valid_objects=batch[3],
                    step=500,
                    progress=0.5,
                )

        assert len(recorded[0]) == len(recorded[1]), (
            f"DDP deadlock mismatch: rank0 all_reduce={len(recorded[0])} vs rank1={len(recorded[1])}"
        )
        summed = [a + b for a, b in zip(recorded[0], recorded[1])]

        results = []
        grads_list = []
        for ri, batch in enumerate((r0, r1)):
            call_i = [0]

            def _replay_all_reduce(t: torch.Tensor, op=None, *args, **kwargs):
                t.copy_(summed[call_i[0]])
                call_i[0] += 1
                return None

            with patch.object(dist, "all_reduce", side_effect=_replay_all_reduce):
                res, grads = _run_loss_and_grads(loss_fn, batch[0], batch[1], batch[2], batch[3])
                results.append(res)
                grads_list.append(grads)

    return results[0], results[1], grads_list[0], grads_list[1], [len(recorded[0]), len(recorded[1])]


@pytest.mark.parametrize("chunk_frames", [0, 2])
def test_w29_p1_simulated_2rank_uneven_ddp_exact_parity(chunk_frames: int) -> None:
    """2-rank uneven batch (rank0 mostly absent+void, rank1 mostly visible) == single combined batch."""
    r0 = _make_vos_batch(
        seed=101,
        b=1,
        t=4,
        k=2,
        h=12,
        w=12,
        absent_slots=[(0, 1, 1), (0, 1, 2), (0, 2, 2), (0, 3, 1)],
        void_frames=[(0, 3)],
    )
    r1 = _make_vos_batch(
        seed=202,
        b=1,
        t=4,
        k=2,
        h=12,
        w=12,
        absent_slots=[(0, 2, 1)],
    )
    # Concatenate into single global batch (B=2)
    comb_outs = {
        k: torch.cat([r0[0][k].detach(), r1[0][k].detach()], dim=0).requires_grad_(True)
        for k in r0[0]
    }
    comb_tgt = torch.cat([r0[1], r1[1]], dim=0)
    comb_hp = torch.cat([r0[2], r1[2]], dim=0)
    comb_vo = torch.cat([r0[3], r1[3]], dim=0)

    # Disable aux_weight (1/8 aux) and aux_pass1 coarse (uses standard CE/Dice without DDP sync)
    # to verify EXACT identity on all 8 DDP-synced full-res & head loss terms!
    loss_kw = dict(
        ce_weight=1.0,
        dice_weight=1.0,
        bce_weight=0.5,
        aux_weight=0.0,
        empty_max_logit_weight=0.3,
        empty_max_logit_margin=1.0,
        empty_softcap_tau=2.0,
        ohem_visible_only=True,
        dice_visible_only=True,
        ddp_sync_loss_denom=True,
        boundary_loss_weight=0.25,
        boundary_kernel=3,
        tiny_obj_loss_boost=1.5,
        aux_pass1_weight=0.0,
        iou_head_weight=0.2,
        occ_head_weight=0.15,
        occ_head_focal_gamma=2.0,
        occ_head_focal_gamma_neg=0.5,
        occ_head_pos_weight=1.5,
        occ_iou_alpha=0.5,
        distractor_margin_weight=0.1,
        hard_frame_mine_alpha=0.0,
        tversky_beta=0.55,
        chunk_frames=chunk_frames,
    )
    loss_ddp = HardVOSLoss(**loss_kw)
    loss_global = HardVOSLoss(**{**loss_kw, "ddp_sync_loss_denom": False})

    res_g, grads_g = _run_loss_and_grads(loss_global, comb_outs, comb_tgt, comb_hp, comb_vo)
    res_0, res_1, grads_0, grads_1, ar_counts = _run_simulated_2rank_ddp(loss_ddp, r0, r1)
    assert ar_counts == [1, 1]

    # Exact scalar average parity: 0.5 * (L_r0 + L_r1) == L_global
    for key in ("loss", "loss_ce", "loss_dice", "loss_bce", "loss_empty", "loss_boundary", "loss_iou", "loss_occ", "loss_dist"):
        avg_val = 0.5 * (res_0[key] + res_1[key])
        diff = float((avg_val - res_g[key]).abs().item())
        assert diff < 1e-5, f"DDP scalar mismatch on {key}: ddp_avg={avg_val.item()} global={res_g[key].item()}"

    # Exact gradient parity: DDP averages grads across W=2 ranks -> 0.5 * grad_rank == global grad slice!
    for key in ("obj_logits", "pred_iou", "pred_occ", "disc_s16_feats"):
        g_ddp_0 = 0.5 * grads_0[key]
        g_ddp_1 = 0.5 * grads_1[key]
        g_comb = torch.cat([g_ddp_0, g_ddp_1], dim=0)
        diff = float((g_comb - grads_g[key]).abs().max().item())
        assert diff < 1e-5, f"DDP grad mismatch on {key}: max_diff={diff}"


@pytest.mark.parametrize("chunk_frames", [0, 2])
def test_w29_p1_ddp_zero_nsup_no_deadlock_and_all_empty_zero_nan(chunk_frames: int) -> None:
    loss_ddp = HardVOSLoss(
        ce_weight=1.0,
        dice_weight=1.0,
        bce_weight=0.5,
        aux_weight=0.0,
        empty_max_logit_weight=0.3,
        empty_softcap_tau=2.0,
        ohem_visible_only=True,
        dice_visible_only=True,
        ddp_sync_loss_denom=True,
        boundary_loss_weight=0.25,
        iou_head_weight=0.2,
        occ_head_weight=0.15,
        occ_iou_alpha=0.5,
        distractor_margin_weight=0.1,
        chunk_frames=chunk_frames,
    )

    # Case A: Rank 0 has n_sup == 0 (all_prompt=True), Rank 1 has normal batch -> zero deadlock + exact grad!
    r0_empty = _make_vos_batch(seed=301, b=1, t=3, k=2, h=12, w=12, all_prompt=True)
    r1_norm = _make_vos_batch(seed=302, b=1, t=3, k=2, h=12, w=12)
    res_0, res_1, grads_0, grads_1, ar_counts = _run_simulated_2rank_ddp(loss_ddp, r0_empty, r1_norm)
    assert ar_counts == [1, 1], "n_sup==0 rank MUST participate in fused all_reduce to avoid DDP deadlock"
    assert float(res_0["loss"].item()) == 0.0
    assert torch.isfinite(res_1["loss"])
    loss_single = HardVOSLoss(
        ce_weight=1.0,
        dice_weight=1.0,
        bce_weight=0.5,
        aux_weight=0.0,
        empty_max_logit_weight=0.3,
        empty_softcap_tau=2.0,
        ohem_visible_only=True,
        dice_visible_only=True,
        ddp_sync_loss_denom=False,
        boundary_loss_weight=0.25,
        iou_head_weight=0.2,
        occ_head_weight=0.15,
        occ_iou_alpha=0.5,
        distractor_margin_weight=0.1,
        chunk_frames=chunk_frames,
    )
    res_s, grads_s = _run_loss_and_grads(loss_single, r1_norm[0], r1_norm[1], r1_norm[2], r1_norm[3])
    assert abs(0.5 * float(res_1["loss"].item()) - float(res_s["loss"].item())) < 1e-5
    assert float((0.5 * grads_1["obj_logits"] - grads_s["obj_logits"]).abs().max().item()) < 1e-5
    assert float(grads_0["obj_logits"].abs().max().item()) == 0.0

    # Case B: Both ranks all-absent + void -> global_denom == 0 on visible terms -> ZERO NaN/Inf!
    r_abs0 = _make_vos_batch(
        seed=401,
        b=1,
        t=3,
        k=2,
        h=12,
        w=12,
        absent_slots=[(0, 1, 1), (0, 1, 2), (0, 2, 1), (0, 2, 2)],
    )
    r_void1 = _make_vos_batch(
        seed=402,
        b=1,
        t=3,
        k=2,
        h=12,
        w=12,
        void_frames=[(0, 1), (0, 2)],
    )
    res_a0, res_v1, grads_a0, grads_v1, ar_counts2 = _run_simulated_2rank_ddp(loss_ddp, r_abs0, r_void1)
    assert ar_counts2 == [1, 1]
    for r in (res_a0, res_v1):
        for k_name, val in r.items():
            assert torch.isfinite(val).all(), f"Non-finite scalar {k_name}={val}"
    for g_dict in (grads_a0, grads_v1):
        for k_name, g_val in g_dict.items():
            assert torch.isfinite(g_val).all(), f"Non-finite grad {k_name}"
    assert float(res_a0["loss_ce"].item()) == 0.0
    assert float(res_a0["loss_dice"].item()) == 0.0
    assert float(res_a0["loss_empty"].item()) > 0.0  # empty calibration still active on absent frames!


def test_w29_p1_absent_dice_pathology_cure_independent_toggles_and_softcap() -> None:
    """Verify dice_visible_only cures absent logit=-9 SoftDice=0.97 pathology & softcap bounds outliers."""
    b, t, k, h, w = 1, 2, 1, 16, 16
    target_masks = torch.zeros((b, t, h, w), dtype=torch.long)
    target_masks[0, 0, 4:12, 4:12] = 1  # prompt visible; t=1 absent!
    has_prompt = torch.tensor([[[True], [False]]])
    valid_objects = torch.ones((b, k), dtype=torch.bool)

    # Clean confident BG prediction on absent frame: logit = -9.0 (p_fg ~ 1.2e-4)
    obj_clean = torch.full((b, t, k, h, w), -9.0, requires_grad=True)
    loss_legacy = HardVOSLoss(aux_weight=0.0, empty_max_logit_weight=0.3, chunk_frames=1)
    loss_dice_vis = HardVOSLoss(
        aux_weight=0.0, empty_max_logit_weight=0.3, dice_visible_only=True, ohem_visible_only=False, chunk_frames=1
    )
    loss_ohem_vis = HardVOSLoss(
        aux_weight=0.0, empty_max_logit_weight=0.3, dice_visible_only=False, ohem_visible_only=True, chunk_frames=1
    )

    r_leg = loss_legacy({"obj_logits": obj_clean}, target_masks, has_prompt, valid_objects)
    r_dvis = loss_dice_vis({"obj_logits": obj_clean}, target_masks, has_prompt, valid_objects)
    r_ovis = loss_ohem_vis({"obj_logits": obj_clean}, target_masks, has_prompt, valid_objects)

    # Legacy SoftDice has huge ~0.03+ or on 100x100 >0.97 loss even on confident absent BG, whereas dice_visible_only == 0.0
    assert float(r_leg["loss_dice"].item()) > 0.01
    assert float(r_dvis["loss_dice"].item()) == 0.0
    assert float(r_dvis["loss_ce"].item()) > 0.0  # ohem_visible_only=False -> CE stays active independently!
    assert float(r_dvis["loss_bce"].item()) > 0.0  # BCE still supervises absent frame!
    assert float(r_ovis["loss_ce"].item()) == 0.0  # ohem_visible_only=True -> full-res OHEM CE zeroed!
    assert float(r_ovis["loss_dice"].item()) > 0.01  # dice_visible_only=False -> Dice stays active independently!

    # Extreme false-positive outlier on absent frame (+20.0): verify smooth softcap bounds loss <= tau and shrinks grad
    obj_fp_lin = torch.full((b, t, k, h, w), 20.0, requires_grad=True)
    obj_fp_cap = torch.full((b, t, k, h, w), 20.0, requires_grad=True)
    loss_lin = HardVOSLoss(ce_weight=0.0, dice_weight=0.0, bce_weight=0.0, aux_weight=0.0, empty_max_logit_weight=1.0, empty_softcap_tau=0.0)
    loss_cap = HardVOSLoss(ce_weight=0.0, dice_weight=0.0, bce_weight=0.0, aux_weight=0.0, empty_max_logit_weight=1.0, empty_softcap_tau=2.0)

    r_lin = loss_lin({"obj_logits": obj_fp_lin}, target_masks, has_prompt, valid_objects)
    r_cap = loss_cap({"obj_logits": obj_fp_cap}, target_masks, has_prompt, valid_objects)
    r_lin["loss"].backward()
    r_cap["loss"].backward()
    assert float(r_lin["loss_empty"].item()) > 20.0
    assert float(r_cap["loss_empty"].item()) <= 2.0 + 1e-6
    assert float(obj_fp_cap.grad.abs().max().item()) < 0.01 * float(obj_fp_lin.grad.abs().max().item())


def test_w29_p1_train_distill_cli_and_distill_loss_plumbing() -> None:
    import os
    import subprocess
    import sys

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.run(
        [sys.executable, "-m", "src.train_distill", "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    help_txt = proc.stdout
    for flag in (
        "--occ-head-focal-gamma-neg",
        "--occ-iou-alpha",
        "--empty-softcap-tau",
        "--ohem-visible-only",
        "--dice-visible-only",
        "--ddp-sync-loss-denom",
    ):
        assert flag in help_txt, f"Missing CLI flag {flag} in train_distill --help"

    # DistillVOSLoss forwards all 6 flags cleanly to self.hard_vos
    dloss = DistillVOSLoss(
        occ_head_weight=0.15,
        occ_head_focal_gamma=2.0,
        occ_head_focal_gamma_neg=0.5,
        occ_iou_alpha=0.5,
        empty_softcap_tau=2.0,
        ohem_visible_only=True,
        dice_visible_only=True,
        ddp_sync_loss_denom=True,
    )
    assert dloss.hard_vos.occ_head_focal_gamma_neg == pytest.approx(0.5)
    assert dloss.hard_vos.occ_iou_alpha == pytest.approx(0.5)
    assert dloss.hard_vos.empty_softcap_tau == pytest.approx(2.0)
    assert dloss.hard_vos.ohem_visible_only is True
    assert dloss.hard_vos.dice_visible_only is True
    assert dloss.hard_vos.ddp_sync_loss_denom is True

    # Validation checks on invalid inputs
    with pytest.raises(ValueError):
        HardVOSLoss(occ_iou_alpha=1.5)
    with pytest.raises(ValueError):
        HardVOSLoss(empty_softcap_tau=-1.0)
    with pytest.raises(ValueError):
        HardVOSLoss(occ_head_focal_gamma_neg=-0.1)


@pytest.mark.parametrize("chunk_frames", [0, 2])
def test_w29_p1_1_hfm_masks_absent_ce_and_dice_under_visible_only(chunk_frames: int) -> None:
    """W29-P1-1: Under hard_frame_mine_alpha > 0 + dice/ohem_visible_only, easy absent frames must not inflate HFM weight."""
    b, t, k, h, w = 1, 3, 1, 16, 16
    targets = torch.zeros((b, t, h, w), dtype=torch.long)
    targets[0, 0, 4:12, 4:12] = 1  # prompt
    targets[0, 1, 4:12, 4:12] = 1  # t=1: hard visible frame
    # t=2: absent frame with confident clean BG prediction (-9.0 -> bce ~ 1.2e-4, unmasked dice ~ 0.97)
    has_prompt = torch.tensor([[[True], [False], [False]]])
    valid_objects = torch.ones((b, k), dtype=torch.bool)

    obj = torch.full((b, t, k, h, w), -9.0, dtype=torch.float32)
    obj[0, 1] = 0.0  # uncertain visible frame (higher genuine loss than confident absent frame!)

    loss_hfm = HardVOSLoss(
        ce_weight=1.0,
        dice_weight=1.0,
        bce_weight=0.5,
        aux_weight=0.0,
        hard_frame_mine_alpha=0.5,
        ohem_visible_only=True,
        dice_visible_only=True,
        chunk_frames=chunk_frames,
    )
    loss_no_hfm = HardVOSLoss(
        ce_weight=1.0,
        dice_weight=1.0,
        bce_weight=0.5,
        aux_weight=0.0,
        hard_frame_mine_alpha=0.0,
        ohem_visible_only=True,
        dice_visible_only=True,
        chunk_frames=chunk_frames,
    )
    o_h = obj.clone().requires_grad_(True)
    o_n = obj.clone().requires_grad_(True)
    loss_hfm({"obj_logits": o_h}, targets, has_prompt, valid_objects)["loss"].backward()
    loss_no_hfm({"obj_logits": o_n}, targets, has_prompt, valid_objects)["loss"].backward()

    # Confident absent frame t=2 has much LOWER loss than uncertain visible frame t=1 ->
    # HFM MUST down-weight absent frame t=2 (ratio < 1.0) rather than inflating it to >2x!
    g_abs_hfm = float(o_h.grad[0, 2].abs().mean().item())
    g_abs_no = float(o_n.grad[0, 2].abs().mean().item())
    assert g_abs_hfm < g_abs_no, (
        f"Easy absent frame inflated by HFM under visible_only! g_hfm={g_abs_hfm:.3e} >= g_no={g_abs_no:.3e}"
    )

    # Also verify exact chunked == eager parity with HFM + visible_only
    if chunk_frames > 0:
        loss_e = HardVOSLoss(
            ce_weight=1.0, dice_weight=1.0, bce_weight=0.5, aux_weight=0.0,
            hard_frame_mine_alpha=0.5, ohem_visible_only=True, dice_visible_only=True, chunk_frames=0,
        )
        o_e = obj.clone().requires_grad_(True)
        res_e = loss_e({"obj_logits": o_e}, targets, has_prompt, valid_objects)
        res_e["loss"].backward()
        assert float((o_h.grad - o_e.grad).abs().max().item()) < 1e-5

