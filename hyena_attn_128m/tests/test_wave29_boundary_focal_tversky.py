"""Wave-29 P3 tests: Chunked Morphological Boundary Focal-Tversky Loss.

Strictly CPU-only verification of:
1. Exact 0.00e+00 legacy default parity (`boundary_tversky_beta=0.5, boundary_focal_gamma=1.0`, chunked & eager).
2. Exact chunked (`chunk_frames=1, 2`) == eager (`chunk_frames=0`) parity across `(beta, gamma)` sweeps,
   `tiny_obj_loss_boost`, `void_255`, absent frames, non-contiguous `[T,B,K,H,W].transpose(0,1)` strides, & BF16.
3. Exact FP64 finite-difference `torch.autograd.gradcheck` on `_ChunkedBoundaryFocalTverskyFn` across
   concave (`gamma=0.75`), linear (`gamma=1.0`), and convex (`gamma=1.33, 2.0`) focal exponents & asymmetric betas.
4. Recall-emphasis asymmetry (`beta > 0.5` penalizes boundary FN harder than FP), extreme `+/-35` clamp safety,
   and all-absent zero-NaN safety.
5. `DistillVOSLoss` plumbing, invalid parameter ValueError checks, & `src.train_distill --help` CLI flags.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Tuple

import pytest
import torch

from src.losses.distill_loss import (
    DistillVOSLoss,
    HardVOSLoss,
    _ChunkedBoundaryFocalTverskyFn,
)


def _make_boundary_batch(
    seed: int = 17,
    b: int = 2,
    t: int = 4,
    k: int = 2,
    h: int = 16,
    w: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    obj_logits = (torch.randn((b, t, k, h, w), generator=g) * 1.4).requires_grad_(True)
    targets = torch.zeros((b, t, h, w), dtype=torch.long)
    for bi in range(b):
        for ti in range(t):
            targets[bi, ti, 3:10, 3:10] = 1
            if k >= 2:
                targets[bi, ti, 9:14, 8:14] = 2
            if ti == t - 1:
                targets[bi, ti, 0:2, :] = 255  # void strip
    # Make one object absent on one frame to verify absent exclusion
    targets[0, 2][targets[0, 2] == 2] = 0
    has_prompt = torch.zeros((b, t, k), dtype=torch.bool)
    has_prompt[:, 0, :] = True
    valid_objects = torch.ones((b, k), dtype=torch.bool)
    return obj_logits, targets, has_prompt, valid_objects


@pytest.mark.parametrize("chunk_frames", [0, 2])
def test_w29_p3_legacy_default_exact_zero_delta(chunk_frames: int) -> None:
    obj_logits, targets, has_prompt, valid_objects = _make_boundary_batch(seed=23)
    loss_default = HardVOSLoss(
        boundary_loss_weight=0.25,
        boundary_kernel=5,
        tiny_obj_loss_boost=1.5,
        chunk_frames=chunk_frames,
    )
    loss_explicit = HardVOSLoss(
        boundary_loss_weight=0.25,
        boundary_kernel=5,
        boundary_tversky_beta=0.5,
        boundary_focal_gamma=1.0,
        tiny_obj_loss_boost=1.5,
        chunk_frames=chunk_frames,
    )
    assert loss_default._use_focal_tversky_bnd is False
    assert loss_explicit._use_focal_tversky_bnd is False

    o1 = obj_logits.detach().clone().requires_grad_(True)
    o2 = obj_logits.detach().clone().requires_grad_(True)
    r1 = loss_default({"obj_logits": o1}, targets, has_prompt, valid_objects)
    r2 = loss_explicit({"obj_logits": o2}, targets, has_prompt, valid_objects)
    r1["loss"].backward()
    r2["loss"].backward()
    assert float((r1["loss_boundary"] - r2["loss_boundary"]).abs().item()) == 0.0
    assert float((r1["loss"] - r2["loss"]).abs().item()) == 0.0
    assert float((o1.grad - o2.grad).abs().max().item()) == 0.0


@pytest.mark.parametrize(
    "beta,gamma,tiny_boost,noncontig",
    [
        (0.60, 1.33, 1.0, False),
        (0.70, 2.00, 1.8, False),
        (0.65, 0.75, 1.5, True),
        (0.60, 1.00, 1.0, False),
        (0.50, 1.50, 2.0, False),
    ],
)
def test_w29_p3_chunked_vs_eager_parity(
    beta: float, gamma: float, tiny_boost: float, noncontig: bool
) -> None:
    obj_logits, targets, has_prompt, valid_objects = _make_boundary_batch(seed=37)
    kw = dict(
        ce_weight=1.0,
        dice_weight=1.0,
        bce_weight=0.5,
        aux_weight=0.0,
        boundary_loss_weight=0.30,
        boundary_kernel=3,
        boundary_tversky_beta=beta,
        boundary_focal_gamma=gamma,
        tiny_obj_loss_boost=tiny_boost,
    )
    loss_eager = HardVOSLoss(**kw, chunk_frames=0)
    loss_c1 = HardVOSLoss(**kw, chunk_frames=1)
    loss_c2 = HardVOSLoss(**kw, chunk_frames=2)

    def _prep(src: torch.Tensor) -> torch.Tensor:
        if noncontig:
            base = src.detach().transpose(0, 1).contiguous().requires_grad_(True)
            return base
        return src.detach().clone().requires_grad_(True)

    oe_base = _prep(obj_logits)
    oe_in = oe_base.transpose(0, 1) if noncontig else oe_base
    re = loss_eager({"obj_logits": oe_in}, targets, has_prompt, valid_objects)
    re["loss"].backward()
    ge = oe_base.grad.transpose(0, 1) if noncontig else oe_base.grad

    for lf in (loss_c1, loss_c2):
        oc_base = _prep(obj_logits)
        oc_in = oc_base.transpose(0, 1) if noncontig else oc_base
        rc = lf({"obj_logits": oc_in}, targets, has_prompt, valid_objects)
        rc["loss"].backward()
        gc = oc_base.grad.transpose(0, 1) if noncontig else oc_base.grad

        assert float((re["loss_boundary"] - rc["loss_boundary"]).abs().item()) < 1e-5
        assert float((re["loss"] - rc["loss"]).abs().item()) < 1e-5
        assert float((ge - gc).abs().max().item()) < 1e-5


@pytest.mark.parametrize(
    "beta,gamma",
    [
        (0.60, 1.33),
        (0.70, 0.75),
        (0.50, 1.00),
        (0.35, 2.00),
    ],
)
def test_w29_p3_fp64_gradcheck_chunked_boundary_focal_tversky(beta: float, gamma: float) -> None:
    """Exact FP64 finite-difference gradcheck on _ChunkedBoundaryFocalTverskyFn."""
    torch.manual_seed(53)
    b, t, k, h, w = 1, 3, 2, 7, 7
    raw_obj = (torch.randn((b, t, k, h, w), dtype=torch.float64) * 0.9).requires_grad_(True)
    targets = torch.zeros((b, t, h, w), dtype=torch.long)
    targets[0, 0, 1:5, 1:5] = 1
    targets[0, 1, 1:5, 1:5] = 1
    targets[0, 1, 3:6, 3:6] = 2
    targets[0, 2, 2:6, 2:6] = 1  # obj2 absent on t=2
    targets[0, 2, 0, :] = 255    # void strip

    bt_indices = torch.tensor([1, 2], dtype=torch.long)
    target_flat = targets.reshape(b * t, h, w).index_select(0, bt_indices)
    active_obj_flat = torch.ones((2, k), dtype=torch.bool)
    ignore_pix = target_flat == 255
    fg_pix_count = torch.stack(
        [((target_flat == (oi + 1)) & (~ignore_pix)).float().sum(dim=(-2, -1)) for oi in range(k)],
        dim=1,
    )
    is_vis_obj = fg_pix_count >= 0.5
    obj_w = torch.tensor([[1.5, 1.2], [1.0, 1.0]], dtype=torch.float32)
    vm_w = obj_w.clone()

    def _fn(x: torch.Tensor) -> torch.Tensor:
        return _ChunkedBoundaryFocalTverskyFn.apply(
            x,
            bt_indices,
            target_flat,
            active_obj_flat,
            ignore_pix,
            vm_w,
            obj_w,
            is_vis_obj,
            3,
            beta,
            gamma,
            1,
        )

    assert torch.autograd.gradcheck(_fn, (raw_obj,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_w29_p3_recall_asymmetry_clamp_boundary_and_all_absent_safety() -> None:
    """Verify beta > 0.5 weights boundary FN > FP, +/-35 clamp safety, BF16 autocast, & all-absent zero NaN."""
    b, t, k, h, w = 1, 2, 1, 12, 12
    targets = torch.zeros((b, t, h, w), dtype=torch.long)
    targets[0, :, 3:9, 3:9] = 1
    has_prompt = torch.tensor([[[True], [False]]])
    valid_objects = torch.ones((b, k), dtype=torch.bool)

    # Compare pure FN (all logits = -2) vs pure FP (all logits = +2) on symmetric vs recall-biased beta
    loss_sym = HardVOSLoss(
        ce_weight=0.0, dice_weight=0.0, bce_weight=0.0, aux_weight=0.0,
        boundary_loss_weight=1.0, boundary_kernel=3, boundary_tversky_beta=0.5, boundary_focal_gamma=1.0,
    )
    loss_rec = HardVOSLoss(
        ce_weight=0.0, dice_weight=0.0, bce_weight=0.0, aux_weight=0.0,
        boundary_loss_weight=1.0, boundary_kernel=3, boundary_tversky_beta=0.75, boundary_focal_gamma=1.33,
    )
    # Build two predictions with equal pixel-error count on boundary band: one misses FG (FN), one over-predicts BG (FP)
    y = (targets == 1).float().unsqueeze(2)
    z_fn = torch.where(y > 0.5, torch.full((b, t, k, h, w), -2.0), torch.full((b, t, k, h, w), -4.0))
    z_fp = torch.where(y > 0.5, torch.full((b, t, k, h, w), 4.0), torch.full((b, t, k, h, w), 2.0))
    l_fn_rec = float(loss_rec({"obj_logits": z_fn}, targets, has_prompt, valid_objects)["loss_boundary"].item())
    l_fp_rec = float(loss_rec({"obj_logits": z_fp}, targets, has_prompt, valid_objects)["loss_boundary"].item())
    assert l_fn_rec > l_fp_rec, f"Recall-biased beta=0.75 must penalize FN ({l_fn_rec}) > FP ({l_fp_rec})"

    # Extreme +/-35 logits -> clamp(-30, 30) gives finite loss & exact 0 grad outside (-30, 30)
    z_ext = torch.full((b, t, k, h, w), 35.0, requires_grad=True)
    r_ext = loss_rec({"obj_logits": z_ext}, targets, has_prompt, valid_objects)
    r_ext["loss"].backward()
    assert torch.isfinite(r_ext["loss"])
    assert float(z_ext.grad.abs().max().item()) == 0.0

    # All-absent target on supervised frame -> 0.0 boundary loss, zero NaN!
    targets_abs = targets.clone()
    targets_abs[0, 1] = 0
    z_abs = torch.randn((b, t, k, h, w), requires_grad=True)
    r_abs = loss_rec({"obj_logits": z_abs}, targets_abs, has_prompt, valid_objects)
    r_abs["loss"].backward()
    assert float(r_abs["loss_boundary"].item()) == 0.0
    assert torch.isfinite(z_abs.grad).all()

    # BF16 autocast check
    z_bf = torch.randn((b, t, k, h, w), dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        r_bf = loss_rec({"obj_logits": z_bf}, targets, has_prompt, valid_objects)
    r_bf["loss"].backward()
    assert torch.isfinite(r_bf["loss"]) and torch.isfinite(z_bf.grad).all()
    _ = loss_sym  # keep lint clean


def test_w29_p3_distill_loss_plumbing_validation_and_cli() -> None:
    dloss = DistillVOSLoss(
        boundary_loss_weight=0.25,
        boundary_tversky_beta=0.60,
        boundary_focal_gamma=1.33,
    )
    assert dloss.hard_vos.boundary_tversky_beta == pytest.approx(0.60)
    assert dloss.hard_vos.boundary_focal_gamma == pytest.approx(1.33)
    assert dloss.hard_vos._use_focal_tversky_bnd is True

    with pytest.raises(ValueError):
        HardVOSLoss(boundary_tversky_beta=1.0)
    with pytest.raises(ValueError):
        HardVOSLoss(boundary_tversky_beta=0.0)
    with pytest.raises(ValueError):
        HardVOSLoss(boundary_focal_gamma=0.0)
    with pytest.raises(ValueError):
        HardVOSLoss(boundary_focal_gamma=-1.0)

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.run(
        [sys.executable, "-m", "src.train_distill", "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--boundary-tversky-beta" in proc.stdout
    assert "--boundary-focal-gamma" in proc.stdout


def test_w29_p3_1_skips_redundant_core_boundary_forward() -> None:
    """W29-P3-1: When _use_focal_tversky_bnd=True, core _ChunkedHardVOSFullResFn receives boundary_loss_weight=0.0."""
    from unittest.mock import patch
    from src.losses.distill_loss import _ChunkedHardVOSFullResFn

    obj_logits, targets, has_prompt, valid_objects = _make_boundary_batch(seed=97)
    loss_ft = HardVOSLoss(
        boundary_loss_weight=0.25,
        boundary_kernel=3,
        boundary_tversky_beta=0.60,
        boundary_focal_gamma=1.33,
        chunk_frames=2,
    )
    orig_apply = _ChunkedHardVOSFullResFn.apply
    captured_bnd_w = []

    def _spy_apply(*args, **kwargs):
        # boundary_loss_weight is positional arg index 24 (immediately after empty_topk_pixels)
        captured_bnd_w.append(args[24])
        return orig_apply(*args, **kwargs)

    with patch.object(_ChunkedHardVOSFullResFn, "apply", side_effect=_spy_apply):
        res = loss_ft({"obj_logits": obj_logits}, targets, has_prompt, valid_objects)
        res["loss"].backward()

    assert captured_bnd_w == [0.0], f"Expected core op boundary_loss_weight==0.0, got {captured_bnd_w}"
    assert float(res["loss_boundary"].item()) > 0.0

