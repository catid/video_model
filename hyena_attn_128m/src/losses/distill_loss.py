"""Modular Video-Native Distillation Loss Suite for ~128M HyenaND + Full Attention VOS.

All loss terms execute strictly in float32 regardless of bf16/fp16 autocast context.

Components:
1. Hard GT VOS Loss (`HardVOSLoss`):
   - Bootstrapped Top-p Multi-Object CE (official DAVIS void-255 ignore, finite -1e4 guard)
   - Per-Object Soft Dice Loss (valid-object & valid-pixel masked)
   - Per-Object Binary BCE on raw `obj_logits`
   - Optional 1/8 auxiliary supervision (`aux_logits_8`)
   - Strictly zero mid-video prompt leakage (any object on its own prompt frame is excluded
     from all supervised pixel & channel losses).
2. Multi-Scale Feature KD (`FeatureProjectorBank` + `MultiScaleFeatureKDLoss`):
   - Learnable 1x1 Conv + LayerNorm/GroupNorm projectors mapping student `(feat_4, feat_8, feat_16)`
     -> teacher `(feat_4, feat_8, feat_16)` (kept outside student weights so inference param count
     stays untouched).
   - Configurable Cosine + Smooth-L1 / Normalized-L2 + per-scale weights + video-native
     Temporal-Delta feature matching (`f_t - f_{t-1}`).
   - Optional wall-clock cosine decay schedule over training progress in `[0, 1]`.
3. Mask Logit KD (`MaskLogitKDLoss`):
   - Temperature-scaled exact zero-floor Binary KL (soft-BCE minus teacher entropy) and/or
     Multi-Object Softmax KL on strictly non-prompt, valid, seen objects and non-void pixels.
   - Optional GPU morphological boundary weighting on teacher mask edges.
4. Spatial & Spatio-Temporal Affinity / Relation KD (`SpatialAffinityKDLoss`):
   - Toggleable dimension-agnostic relation KD on `feat_16`: intra-frame self-similarity,
     cross-frame temporal correspondence (`t <-> t-1`), combined (`both`), or fg/bg prototype
     contrast.
5. Unified 2-Stage Video-Native Wrapper (`DistillVOSLoss`):
   - Supports single-stage joint video distillation OR 2-stage video-native fixed-budget
     distillation (Stage 1: video-clip feature-heavy warmup on `T >= 4` clips -> Stage 2:
     full-clip joint GT + Feature + Logit + Affinity KD).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF_LOGIT = -1e4


def soft_aggregate_logits(
    obj_logits: torch.Tensor,
    valid_objects: Optional[torch.Tensor] = None,
    seen_objects: Optional[torch.Tensor] = None,
    neg_fill: float = NEG_INF_LOGIT,
) -> torch.Tensor:
    """Exact log-space Bayes soft-aggregation: `[..., K, H, W]` -> `[..., K+1, H, W]`."""
    masked = obj_logits
    active: Optional[torch.Tensor] = None

    if valid_objects is not None:
        v = valid_objects.to(dtype=torch.bool, device=obj_logits.device)
        while v.ndim < obj_logits.ndim - 2:
            v = v.unsqueeze(1)
        active = v

    if seen_objects is not None:
        s = seen_objects.to(dtype=torch.bool, device=obj_logits.device)
        while s.ndim < obj_logits.ndim - 2:
            s = s.unsqueeze(1)
        active = s if active is None else (active & s)

    if active is not None:
        masked = torch.where(active.unsqueeze(-1).unsqueeze(-1), masked, torch.full_like(masked, neg_fill))

    bg_zeros = torch.zeros_like(masked[..., :1, :, :])
    return torch.cat([bg_zeros, masked], dim=-3)


def _compute_supervision_masks(
    target_masks: Optional[torch.Tensor],
    has_prompt: torch.Tensor,
    valid_objects: Optional[torch.Tensor],
    b: int,
    t: int,
    k: int,
    h: int,
    w: int,
    device: torch.device,
    seen_before: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute strictly leak-free per-object and per-pixel supervision masks.

    Guarantees:
    - Any object `k` on its own prompt frame (frame 0 OR mid-video entry `t > 0`) is excluded
      from `sup_obj`, so it contributes exact 0.0 gradient.
    - Official DAVIS void pixels (`target == 255`) AND pixels belonging to an object prompted
      on the current frame `t` are excluded via `ignore_pix`.
    - When `seen_before` (`[B, K]` bool, Wave-23 Chunk-Carry TBPTT) is supplied, objects
      prompted in an earlier chunk are already marked seen from `t = 0` of this chunk
      (still strictly excluded on any re-prompt frame via `~hp`).
    """
    if valid_objects is None:
        vo = torch.ones((b, k), dtype=torch.bool, device=device)
    else:
        vo = valid_objects.to(dtype=torch.bool, device=device)

    hp = has_prompt.to(device=device, dtype=torch.bool) & vo[:, None, :]
    seen_local = hp.to(dtype=torch.int64).cumsum(dim=1) > 0
    if seen_before is not None:
        sb = seen_before.to(device=device, dtype=torch.bool)
        if sb.shape != (b, k):
            raise ValueError(f"seen_before must have shape {(b, k)}, got {tuple(sb.shape)}")
        seen_obj = (seen_local | sb[:, None, :]) & vo[:, None, :]
    else:
        seen_obj = seen_local & vo[:, None, :]
    sup_obj = seen_obj & (~hp)  # [B, T, K] True iff object k was prompted on a strictly earlier frame
    sup_frames = sup_obj.any(dim=-1)  # [B, T] (False on t == 0 unless seen_before is active)

    bt_mask = sup_frames.reshape(-1)  # [B*T]
    active_obj_flat = sup_obj.reshape(b * t, k)[bt_mask]      # [N_sup, K]
    prompted_now_flat = hp.reshape(b * t, k)[bt_mask]         # [N_sup, K]
    n_sup = int(active_obj_flat.shape[0])

    if target_masks is not None:
        target_flat = target_masks.to(device=device, dtype=torch.long).reshape(b * t, h, w)[bt_mask]
        void_pix = target_flat == 255  # [N_sup, H, W]
        if n_sup > 0 and k > 0:
            obj_indices = torch.arange(1, k + 1, device=device, dtype=torch.long).view(1, k, 1, 1)
            raw_bin = target_flat.unsqueeze(1) == obj_indices  # [N_sup, K, H, W]
            prompted_pix = (raw_bin & prompted_now_flat.unsqueeze(-1).unsqueeze(-1)).any(dim=1)
        else:
            raw_bin = torch.zeros((n_sup, k, h, w), dtype=torch.bool, device=device)
            prompted_pix = torch.zeros_like(void_pix)
        ignore_pix = void_pix | prompted_pix
    else:
        target_flat = torch.zeros((n_sup, h, w), dtype=torch.long, device=device)
        raw_bin = torch.zeros((n_sup, k, h, w), dtype=torch.bool, device=device)
        ignore_pix = torch.zeros((n_sup, h, w), dtype=torch.bool, device=device)

    return seen_obj, sup_obj, bt_mask, active_obj_flat, target_flat, raw_bin, ignore_pix


class BootstrappedCrossEntropyLoss(nn.Module):
    """Online Hard Example Mining (top-p pixel) Cross-Entropy Loss in FP32."""

    def __init__(self, top_p: float = 0.15, min_pixels: int = 128, ignore_index: int = 255) -> None:
        super().__init__()
        if not (0.0 < top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        self.top_p = float(top_p)
        self.min_pixels = int(min_pixels)
        self.ignore_index = int(ignore_index)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        logits_fp32 = logits.float()
        target_long = target.long()
        if logits_fp32.shape[0] == 0:
            return logits_fp32.sum() * 0.0

        logits_safe = torch.where(
            torch.isfinite(logits_fp32),
            logits_fp32,
            torch.full_like(logits_fp32, NEG_INF_LOGIT),
        )
        per_pixel = F.cross_entropy(
            logits_safe, target_long, ignore_index=self.ignore_index, reduction="none"
        )
        valid_pix = target_long != self.ignore_index
        n = per_pixel.shape[0]
        flat = per_pixel.reshape(n, -1)
        valid_flat = valid_pix.reshape(n, -1)
        hw = flat.shape[1]

        p = self.top_p if top_p is None else float(top_p)
        if p >= 1.0:
            denom = valid_flat.float().sum().clamp_min(1.0)
            return (flat * valid_flat.float()).sum() / denom

        k = max(min(int(round(hw * p)), hw), min(self.min_pixels, hw))
        topk_vals, topk_idx = torch.topk(flat, k=k, dim=1, sorted=False)
        topk_valid = torch.gather(valid_flat.float(), 1, topk_idx)
        return (topk_vals * topk_valid).sum() / topk_valid.sum().clamp_min(1.0)

    def forward_per_frame(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        top_p: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return per-frame `(weighted_loss_sum, valid_pixel_count)` of shape `[N]` for hard-frame mining."""
        logits_fp32 = logits.float()
        target_long = target.long()
        if logits_fp32.shape[0] == 0:
            z = logits_fp32.new_zeros((0,), dtype=torch.float32)
            return z, z

        logits_safe = torch.where(
            torch.isfinite(logits_fp32),
            logits_fp32,
            torch.full_like(logits_fp32, NEG_INF_LOGIT),
        )
        per_pixel = F.cross_entropy(
            logits_safe, target_long, ignore_index=self.ignore_index, reduction="none"
        )
        valid_pix = target_long != self.ignore_index
        n = per_pixel.shape[0]
        flat = per_pixel.reshape(n, -1)
        valid_flat = valid_pix.reshape(n, -1).float()
        hw = flat.shape[1]

        p = self.top_p if top_p is None else float(top_p)
        if p >= 1.0:
            return (flat * valid_flat).sum(dim=1), valid_flat.sum(dim=1)

        k = max(min(int(round(hw * p)), hw), min(self.min_pixels, hw))
        topk_vals, topk_idx = torch.topk(flat, k=k, dim=1, sorted=False)
        topk_valid = torch.gather(valid_flat, 1, topk_idx)
        return (topk_vals * topk_valid).sum(dim=1), topk_valid.sum(dim=1)


class SoftDiceLoss(nn.Module):
    """Per-object Soft Dice / Recall-Balanced Tversky-Dice Loss in FP32 with valid masking.

    When `tversky_beta == 0.50` (default), reduces bit-for-bit to standard Soft Dice:
      `2*TP / (sum(p) + sum(y))`.
    When `tversky_beta > 0.50` (e.g. `0.58-0.60`), weights False Negatives (`beta`) harder than
    False Positives (`1 - beta`) to boost tiny/occluded MOSE object recall:
      `(2*TP + smooth) / (2*(1-beta)*sum(p) + 2*beta*sum(y) + smooth)`.
    """

    def __init__(self, smooth: float = 1.0, tversky_beta: float = 0.5) -> None:
        super().__init__()
        beta = float(tversky_beta)
        if (not math.isfinite(beta)) or not (0.0 < beta < 1.0):
            raise ValueError(f"tversky_beta must be finite and in (0, 1), got {tversky_beta}")
        self.smooth = float(smooth)
        self.tversky_beta = beta

    def forward_per_object(
        self,
        probs: torch.Tensor,
        target_binary: torch.Tensor,
        valid_pixels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return per-(frame, object) Soft Dice / Tversky-Dice loss tensor of shape `[N, K]`."""
        p = probs.float().clamp(0.0, 1.0)
        y = target_binary.float()
        if p.shape[0] == 0 or p.shape[1] == 0:
            return p.new_zeros((p.shape[0], p.shape[1]), dtype=torch.float32)

        if valid_pixels is not None:
            vp = valid_pixels.to(dtype=torch.float32, device=p.device)
            p = p * vp
            y = y * vp

        inter = (p * y).sum(dim=(-2, -1))
        if self.tversky_beta == 0.5:
            denom = p.sum(dim=(-2, -1)) + y.sum(dim=(-2, -1))
        else:
            w_p = 2.0 * (1.0 - self.tversky_beta)
            w_y = 2.0 * self.tversky_beta
            denom = w_p * p.sum(dim=(-2, -1)) + w_y * y.sum(dim=(-2, -1))
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice

    def forward(
        self,
        probs: torch.Tensor,
        target_binary: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        valid_pixels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        p = probs.float().clamp(0.0, 1.0)
        y = target_binary.float()
        if p.shape[0] == 0 or p.shape[1] == 0:
            return p.sum() * 0.0

        loss_nk = self.forward_per_object(p, y, valid_pixels=valid_pixels)

        # Exclude fully-ignored (all-void) frames from the denominator so void-only frames
        # cannot dilute Soft Dice / Tversky-Dice loss and gradients (128M-P1-10 fix), while
        # keeping genuinely labeled empty-background frames (`valid_pixels.sum() >= 1`) eligible.
        has_vp: Optional[torch.Tensor] = None
        if valid_pixels is not None:
            has_vp = (
                valid_pixels.to(dtype=torch.float32, device=loss_nk.device).sum(dim=(-2, -1)) >= 0.5
            ).to(dtype=torch.float32)

        if valid_mask is not None:
            vm = valid_mask.to(dtype=torch.float32, device=loss_nk.device)
            if has_vp is not None:
                vm = vm * has_vp
            return (loss_nk * vm).sum() / vm.sum().clamp_min(1.0)
        if has_vp is not None:
            vm = has_vp.expand_as(loss_nk)
            return (loss_nk * vm).sum() / vm.sum().clamp_min(1.0)
        return loss_nk.mean()


_PASS1_LOGIT_KEYS: Tuple[str, ...] = (
    "coarse_logits",
    "pass1_obj_logits",
    "pass1_logits",
    "pass1_mask_logits_s4",
)
_OPTIONAL_HEAD_KEYS: Tuple[str, ...] = _PASS1_LOGIT_KEYS + (
    "unc_logits",
    "pred_iou",
    "pred_occ",
    "disc_s16_feats",
    "multimask_logits",
    "multimask_iou",
)


def _extract_pass1_logits(
    outputs: Mapping[str, torch.Tensor],
) -> Tuple[Optional[str], Optional[torch.Tensor]]:
    """Discover optional Pass-1 coarse logits from model outputs, falling back to `aux_logits_8`."""
    for key in _PASS1_LOGIT_KEYS:
        val = outputs.get(key)
        if val is not None:
            return key, val
    aux8 = outputs.get("aux_logits_8")
    if aux8 is not None:
        return "aux_logits_8", aux8
    return None, None


@torch.no_grad()
def _downsample_gt_tiny_safe(
    target_bin: torch.Tensor,
    vp_f: torch.Tensor,
    is_vis_obj: torch.Tensor,
    size_hw: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Downsample binary GT masks & valid-pixel masks to `(Hc, Wc)` without erasing tiny objects.

    Uses `(area >= 0.25)` plus max-pool rescue (`y_max >= 0.5`) for any visible object (`is_vis_obj`)
    whose area-pooled mask would otherwise collapse to zero pixels (Gen-7 tiny-object guard).
    """
    n_sup, _k, h, w = target_bin.shape
    hc, wc = int(size_hw[0]), int(size_hw[1])
    if (h, w) == (hc, wc):
        vp_c = vp_f >= 0.5
        y_bin_c = target_bin * vp_c.float()
    else:
        vp_c = F.interpolate(vp_f, size=(hc, wc), mode="area") >= 0.5  # [N_sup, 1, Hc, Wc]
        y_area = F.interpolate(target_bin, size=(hc, wc), mode="area")  # [N_sup, K, Hc, Wc]
        y_max = F.adaptive_max_pool2d(target_bin, output_size=(hc, wc))  # [N_sup, K, Hc, Wc]
        y_bin_c = (y_area >= 0.25).float()
        erased = is_vis_obj & (y_bin_c.sum(dim=(-2, -1)) < 0.5)
        y_bin_c = torch.where(erased.unsqueeze(-1).unsqueeze(-1), (y_max >= 0.5).float(), y_bin_c)
        y_bin_c = y_bin_c * vp_c.float()

    target_ce_c = torch.zeros((n_sup, hc, wc), dtype=torch.long, device=target_bin.device)
    fg_any_c = y_bin_c.sum(dim=1) > 0.5
    target_ce_c = torch.where(fg_any_c, y_bin_c.argmax(dim=1) + 1, target_ce_c)
    target_ce_c = torch.where(~vp_c[:, 0], torch.full_like(target_ce_c, 255), target_ce_c)
    return target_ce_c, y_bin_c, vp_c


class HardVOSLoss(nn.Module):
    """Hard GT multi-object VOS loss (Bootstrapped CE + Soft Dice + Binary BCE + Aux 1/8).

    Exact parity with verified `edge_video` VOS loss (DAVIS void-255 handling & zero
    mid-video prompt target leakage), plus progress-based `top_p` warmup support for
    fixed-wall-clock training.
    """

    def __init__(
        self,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        bce_weight: float = 0.5,
        aux_weight: float = 0.25,
        bootstrapped_top_p: float = 0.15,
        warmup_steps: int = 2000,
        warmup_frac: Optional[float] = None,
        empty_max_logit_weight: float = 0.0,
        empty_max_logit_margin: float = 1.0,
        empty_topk_pixels: int = 1024,
        boundary_loss_weight: float = 0.0,
        boundary_kernel: int = 5,
        tiny_obj_loss_boost: float = 1.0,
        tiny_obj_area_thresh: float = 0.025,
        aux_pass1_weight: float = 0.0,
        aux_pass1_unc_boost: float = 2.0,
        iou_head_weight: float = 0.0,
        iou_head_beta: float = 0.1,
        occ_head_weight: float = 0.0,
        occ_head_focal_gamma: float = 2.0,
        distractor_margin_weight: float = 0.0,
        distractor_margin: float = 0.25,
        distractor_topk: int = 32,
        multimask_oracle_weight: float = 0.0,
        multimask_iou_weight: float = 0.5,
        multimask_iou_beta: float = 0.1,
        hard_frame_mine_alpha: float = 0.0,
        tversky_beta: float = 0.5,
    ) -> None:
        super().__init__()
        if float(empty_max_logit_weight) < 0.0:
            raise ValueError(
                f"empty_max_logit_weight must be >= 0.0, got {empty_max_logit_weight}"
            )
        if int(empty_topk_pixels) < 1:
            raise ValueError(f"empty_topk_pixels must be >= 1, got {empty_topk_pixels}")
        if float(boundary_loss_weight) < 0.0:
            raise ValueError(
                f"boundary_loss_weight must be >= 0.0, got {boundary_loss_weight}"
            )
        if int(boundary_kernel) < 3 or int(boundary_kernel) % 2 == 0:
            raise ValueError(
                f"boundary_kernel must be an odd integer >= 3, got {boundary_kernel}"
            )
        if float(tiny_obj_loss_boost) < 1.0:
            raise ValueError(
                f"tiny_obj_loss_boost must be >= 1.0, got {tiny_obj_loss_boost}"
            )
        if not (0.0 < float(tiny_obj_area_thresh) <= 1.0):
            raise ValueError(
                f"tiny_obj_area_thresh must be in (0, 1], got {tiny_obj_area_thresh}"
            )
        if float(aux_pass1_weight) < 0.0:
            raise ValueError(
                f"aux_pass1_weight must be >= 0.0, got {aux_pass1_weight}"
            )
        if float(aux_pass1_unc_boost) < 0.0:
            raise ValueError(
                f"aux_pass1_unc_boost must be >= 0.0, got {aux_pass1_unc_boost}"
            )
        if float(iou_head_weight) < 0.0:
            raise ValueError(f"iou_head_weight must be >= 0.0, got {iou_head_weight}")
        if float(iou_head_beta) <= 0.0:
            raise ValueError(f"iou_head_beta must be > 0.0, got {iou_head_beta}")
        if float(occ_head_weight) < 0.0:
            raise ValueError(f"occ_head_weight must be >= 0.0, got {occ_head_weight}")
        if float(occ_head_focal_gamma) < 0.0:
            raise ValueError(f"occ_head_focal_gamma must be >= 0.0, got {occ_head_focal_gamma}")
        if float(distractor_margin_weight) < 0.0:
            raise ValueError(
                f"distractor_margin_weight must be >= 0.0, got {distractor_margin_weight}"
            )
        if float(distractor_margin) <= 0.0:
            raise ValueError(f"distractor_margin must be > 0.0, got {distractor_margin}")
        if int(distractor_topk) < 1:
            raise ValueError(f"distractor_topk must be >= 1, got {distractor_topk}")
        if float(multimask_oracle_weight) < 0.0:
            raise ValueError(
                f"multimask_oracle_weight must be >= 0.0, got {multimask_oracle_weight}"
            )
        if float(multimask_iou_weight) < 0.0:
            raise ValueError(
                f"multimask_iou_weight must be >= 0.0, got {multimask_iou_weight}"
            )
        if float(multimask_iou_beta) <= 0.0:
            raise ValueError(
                f"multimask_iou_beta must be > 0.0, got {multimask_iou_beta}"
            )
        if not math.isfinite(float(hard_frame_mine_alpha)) or float(hard_frame_mine_alpha) < 0.0:
            raise ValueError(
                f"hard_frame_mine_alpha must be finite and >= 0.0, got {hard_frame_mine_alpha}"
            )
        if not math.isfinite(float(tversky_beta)) or not (0.0 < float(tversky_beta) < 1.0):
            raise ValueError(
                f"tversky_beta must be finite and in (0, 1), got {tversky_beta}"
            )
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.bce_weight = float(bce_weight)
        self.aux_weight = float(aux_weight)
        self.bootstrapped_top_p = float(bootstrapped_top_p)
        self.warmup_steps = int(warmup_steps)
        self.warmup_frac = None if warmup_frac is None else float(warmup_frac)
        self.empty_max_logit_weight = float(empty_max_logit_weight)
        self.empty_max_logit_margin = float(empty_max_logit_margin)
        self.empty_topk_pixels = int(empty_topk_pixels)
        self.boundary_loss_weight = float(boundary_loss_weight)
        self.boundary_kernel = int(boundary_kernel)
        self.tiny_obj_loss_boost = float(tiny_obj_loss_boost)
        self.tiny_obj_area_thresh = float(tiny_obj_area_thresh)
        self.aux_pass1_weight = float(aux_pass1_weight)
        self.aux_pass1_unc_boost = float(aux_pass1_unc_boost)
        self.iou_head_weight = float(iou_head_weight)
        self.iou_head_beta = float(iou_head_beta)
        self.occ_head_weight = float(occ_head_weight)
        self.occ_head_focal_gamma = float(occ_head_focal_gamma)
        self.distractor_margin_weight = float(distractor_margin_weight)
        self.distractor_margin = float(distractor_margin)
        self.distractor_topk = int(distractor_topk)
        self.multimask_oracle_weight = float(multimask_oracle_weight)
        self.multimask_iou_weight = float(multimask_iou_weight)
        self.multimask_iou_beta = float(multimask_iou_beta)
        self.hard_frame_mine_alpha = float(hard_frame_mine_alpha)
        self.tversky_beta = float(tversky_beta)

        self.ce_loss = BootstrappedCrossEntropyLoss(top_p=bootstrapped_top_p)
        self.dice_loss = SoftDiceLoss(smooth=1.0, tversky_beta=self.tversky_beta)

    def current_top_p(self, step: int = 0, progress: Optional[float] = None) -> float:
        if progress is not None and self.warmup_frac is not None:
            if self.warmup_frac <= 0.0 or progress >= self.warmup_frac:
                return self.bootstrapped_top_p
            frac = max(0.0, min(1.0, float(progress) / float(self.warmup_frac)))
            return 1.0 - frac * (1.0 - self.bootstrapped_top_p)
        if self.warmup_steps <= 0 or step >= self.warmup_steps:
            return self.bootstrapped_top_p
        frac = max(0.0, min(1.0, float(step) / float(self.warmup_steps)))
        return 1.0 - frac * (1.0 - self.bootstrapped_top_p)

    def forward(
        self,
        outputs: Mapping[str, torch.Tensor],
        target_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        step: int = 0,
        progress: Optional[float] = None,
        seen_before: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        obj_logits = outputs["obj_logits"].float()  # [B, T, K, H, W]
        b, t, k, h, w = obj_logits.shape
        device = obj_logits.device

        seen_obj, _sup_obj, bt_mask, active_obj_flat, target_flat, raw_bin, ignore_pix = (
            _compute_supervision_masks(
                target_masks=target_masks,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                b=b,
                t=t,
                k=k,
                h=h,
                w=w,
                device=device,
                seen_before=seen_before,
            )
        )

        if "logits" in outputs and outputs["logits"] is not None:
            logits = outputs["logits"].float()  # [B, T, K+1, H, W]
        else:
            logits = soft_aggregate_logits(obj_logits, valid_objects=valid_objects, seen_objects=seen_obj)
        kp1 = logits.shape[2]

        top_p = self.current_top_p(step=step, progress=progress)

        logits_flat = logits.reshape(b * t, kp1, h, w)[bt_mask]
        obj_logits_flat = obj_logits.reshape(b * t, k, h, w)[bt_mask]

        if logits_flat.shape[0] == 0 or k == 0:
            zero = obj_logits.sum() * 0.0
            if logits.requires_grad:
                zero = zero + logits.sum() * 0.0
            aux8 = outputs.get("aux_logits_8")
            if aux8 is not None and aux8.requires_grad:
                zero = zero + aux8.float().sum() * 0.0
            for opt_k in _OPTIONAL_HEAD_KEYS:
                opt_v = outputs.get(opt_k)
                if opt_v is not None and opt_v.requires_grad:
                    zero = zero + opt_v.float().sum() * 0.0
            return {
                "loss": zero,
                "loss_ce": zero.detach(),
                "loss_dice": zero.detach(),
                "loss_bce": zero.detach(),
                "loss_aux": zero.detach(),
                "loss_empty": zero.detach(),
                "loss_boundary": zero.detach(),
                "loss_aux_pass1": zero.detach(),
                "loss_unc": zero.detach(),
                "loss_iou": zero.detach(),
                "loss_occ": zero.detach(),
                "loss_dist": zero.detach(),
                "loss_multimask": zero.detach(),
                "loss_multimask_iou": zero.detach(),
                "top_p": torch.tensor(top_p, device=device),
            }

        valid_pix_4d = (~ignore_pix).unsqueeze(1)  # [N_sup, 1, H, W]
        target_bin = raw_bin.float().masked_fill((~active_obj_flat).unsqueeze(-1).unsqueeze(-1), 0.0)
        target_ce = torch.zeros_like(target_flat)
        fg_any = target_bin.sum(dim=1) > 0.5
        target_ce = torch.where(fg_any, target_bin.argmax(dim=1) + 1, target_ce)
        target_ce = torch.where(ignore_pix, torch.full_like(target_ce, 255), target_ce)

        fg_sup_mask = active_obj_flat.unsqueeze(-1).unsqueeze(-1)
        logits_fg_sup = torch.where(
            fg_sup_mask,
            logits_flat[:, 1:],
            torch.full_like(logits_flat[:, 1:], NEG_INF_LOGIT),
        )
        logits_sup = torch.cat([logits_flat[:, :1], logits_fg_sup], dim=1)

        # Shared valid-pixel / per-object visibility statistics & optional small-object boost.
        # Gate active object-frame reductions by `has_valid_pix` (`valid_pix_count >= 1`) so
        # fully-ignored all-void frames never dilute BCE/Dice/empty/boundary denominators
        # (128M-P1-10 fix), while keeping genuinely labeled empty-background frames eligible.
        vp_f = valid_pix_4d.float()
        valid_pix_count = vp_f.sum(dim=(-2, -1))  # [N_sup, 1]
        has_valid_pix = valid_pix_count >= 1.0    # [N_sup, 1]
        active_obj_valid = active_obj_flat & has_valid_pix  # [N_sup, K]
        vm = active_obj_valid.float()
        need_area_stats = (
            self.tiny_obj_loss_boost > 1.0
            or self.empty_max_logit_weight > 0.0
            or self.boundary_loss_weight > 0.0
            or self.aux_pass1_weight > 0.0
            or self.iou_head_weight > 0.0
            or self.occ_head_weight > 0.0
            or self.distractor_margin_weight > 0.0
            or self.multimask_oracle_weight > 0.0
            or self.hard_frame_mine_alpha > 0.0
        )
        if need_area_stats:
            fg_pix_count = (target_bin * vp_f).sum(dim=(-2, -1))  # [N_sup, K]
            is_vis_obj = active_obj_valid & (fg_pix_count >= 0.5)
        if self.tiny_obj_loss_boost > 1.0:
            area_frac = fg_pix_count / valid_pix_count.clamp_min(1.0)
            raw_boost = torch.sqrt(self.tiny_obj_area_thresh / area_frac.clamp_min(1e-6))
            boost = raw_boost.clamp(min=1.0, max=self.tiny_obj_loss_boost)
            obj_w = torch.where(is_vis_obj, boost, torch.ones_like(boost))
            vm_w = vm * obj_w
            dice_valid_mask: torch.Tensor = vm_w
        else:
            vm_w = vm
            dice_valid_mask = active_obj_valid

        # 1–3. Bootstrapped Multi-Object CE + Per-Object Soft Dice + Binary BCE
        # (Optionally weighted per supervised frame by Wave-19 Online Hard-Frame Mining.)
        logits_safe = torch.where(
            torch.isfinite(logits_sup),
            logits_sup,
            torch.full_like(logits_sup, NEG_INF_LOGIT),
        )
        probs_fg = F.softmax(logits_safe, dim=1)[:, 1:]
        obj_logits_safe = obj_logits_flat.clamp(-30.0, 30.0)
        bce_pix = F.binary_cross_entropy_with_logits(obj_logits_safe, target_bin, reduction="none")
        bce_map = (bce_pix * vp_f).sum(dim=(-2, -1)) / vp_f.sum(dim=(-2, -1)).clamp_min(1.0)

        if self.hard_frame_mine_alpha > 0.0:
            ce_num_f, ce_den_f = self.ce_loss.forward_per_frame(logits_sup, target_ce, top_p=top_p)
            dice_nk = self.dice_loss.forward_per_object(probs_fg, target_bin, valid_pixels=valid_pix_4d)
            with torch.no_grad():
                ce_f = ce_num_f / ce_den_f.clamp_min(1.0)
                vm_f_sum = vm_w.sum(dim=1).clamp_min(1.0)
                dice_f = (dice_nk * vm_w).sum(dim=1) / vm_f_sum
                bce_f = (bce_map * vm_w).sum(dim=1) / vm_f_sum
                loss_f = (
                    self.ce_weight * ce_f
                    + self.dice_weight * dice_f
                    + self.bce_weight * bce_f
                )  # [N_sup], strictly detached
                valid_f_flt = (
                    (valid_pix_count.squeeze(1) >= 1.0) & (vm.sum(dim=1) >= 0.5)
                ).float()
                n_valid_f = valid_f_flt.sum()
                mean_loss = (loss_f * valid_f_flt).sum() / n_valid_f.clamp_min(1.0)
                active_mining = (n_valid_f >= 1.5) & (mean_loss > 1e-8)
                ratio = loss_f / mean_loss.clamp_min(1e-8)
                w_raw = (1.0 + self.hard_frame_mine_alpha * (ratio - 1.0)).clamp(0.5, 2.5)
                w_frame = torch.where(active_mining, w_raw, torch.ones_like(w_raw)) * valid_f_flt

            loss_ce = (ce_num_f * w_frame).sum() / (ce_den_f * w_frame).sum().clamp_min(1.0)
            vm_wf = vm_w * w_frame.unsqueeze(1)
            vm_wf_denom = vm_wf.sum().clamp_min(1.0)
            loss_dice = (dice_nk * vm_wf).sum() / vm_wf_denom
            loss_bce = (bce_map * vm_wf).sum() / vm_wf_denom
        else:
            loss_ce = self.ce_loss(logits_sup, target_ce, top_p=top_p)
            loss_dice = self.dice_loss(
                probs_fg, target_bin, valid_mask=dice_valid_mask, valid_pixels=valid_pix_4d
            )
            loss_bce = (bce_map * vm_w).sum() / vm_w.sum().clamp_min(1.0)

        # 3b. Opt-in Empty-Frame Max-Logit Calibration (suppresses absent-frame false-positive peaks)
        # Strictly targets active supervised absent object-frames, excludes void/prompt pixels,
        # never touches visible frames, and normalizes by TOTAL active object-frames (`vm.sum()`)
        # to eliminate single-frame Dirac gradient spikes.
        loss_empty = obj_logits.sum() * 0.0
        if self.empty_max_logit_weight > 0.0:
            is_empty_obj = active_obj_flat & (fg_pix_count < 0.5) & (valid_pix_count >= 1.0)
            k_emp = min(self.empty_topk_pixels, h * w)
            emp_logits = torch.where(
                valid_pix_4d.expand_as(obj_logits_safe),
                obj_logits_safe,
                torch.full_like(obj_logits_safe, NEG_INF_LOGIT),
            ).reshape(obj_logits_safe.shape[0], k, h * w)
            top_z = torch.topk(emp_logits, k=k_emp, dim=-1, sorted=False).values
            top_pen = F.softplus(top_z + self.empty_max_logit_margin)
            k_eff = valid_pix_count.clamp(min=1.0, max=float(k_emp))
            frame_empty = top_pen.sum(dim=-1) / k_eff  # [N_sup, K]
            emp_w = is_empty_obj.float()
            loss_empty = (frame_empty * emp_w).sum() / vm.sum().clamp_min(1.0)

        # 3c. Opt-in Morphological Boundary-Band GT Loss (BCE + Soft-Dice on narrow contour band)
        # Strictly restricted to visible supervised objects (`gt_vis == 1`) & non-void/non-prompt
        # pixels (`vp_f == 1`), directly optimizing DAVIS/MOSE contour F-measure.
        loss_boundary = obj_logits.sum() * 0.0
        if self.boundary_loss_weight > 0.0:
            n_sup_cur = target_bin.shape[0]
            pad_b = self.boundary_kernel // 2
            tb_flat = target_bin.reshape(n_sup_cur * k, 1, h, w)
            with torch.no_grad():
                dil = F.max_pool2d(tb_flat, kernel_size=self.boundary_kernel, stride=1, padding=pad_b)
                ero = -F.max_pool2d(-tb_flat, kernel_size=self.boundary_kernel, stride=1, padding=pad_b)
                band = (dil - ero).clamp(0.0, 1.0).reshape(n_sup_cur, k, h, w)
                band_valid = band * vp_f
                band_pix_count = band_valid.sum(dim=(-2, -1))  # [N_sup, K]
                is_vis_bnd = is_vis_obj & (band_pix_count >= 1.0)

            bce_band = (bce_pix * band_valid).sum(dim=(-2, -1)) / band_pix_count.clamp_min(1.0)
            p_sig = torch.sigmoid(obj_logits_safe)
            inter_b = (p_sig * target_bin * band_valid).sum(dim=(-2, -1))
            denom_b = (p_sig * band_valid).sum(dim=(-2, -1)) + (target_bin * band_valid).sum(dim=(-2, -1))
            dice_band = 1.0 - (2.0 * inter_b + 1.0) / (denom_b + 1.0)
            obj_bnd_loss = 0.5 * (bce_band + dice_band)  # [N_sup, K]
            bnd_w = is_vis_bnd.float() * (obj_w if self.tiny_obj_loss_boost > 1.0 else 1.0)
            loss_boundary = (obj_bnd_loss * bnd_w).sum() / vm_w.sum().clamp_min(1.0)

        # 4. Auxiliary 1/8 supervision
        loss_aux = obj_logits.sum() * 0.0
        aux_logits_raw = outputs.get("aux_logits_8")
        if self.aux_weight > 0.0 and aux_logits_raw is not None:
            aux_logits = aux_logits_raw.float()
            _, _, aux_c, h8, w8 = aux_logits.shape
            if aux_c == k:
                # Some models may emit per-object aux logits [B, T, K, H8, W8]; aggregate cleanly.
                aux_logits = soft_aggregate_logits(aux_logits, valid_objects=valid_objects, seen_objects=seen_obj)
            aux_flat = aux_logits.reshape(b * t, kp1, h8, w8)[bt_mask]
            target_ce_8 = F.interpolate(
                target_ce.unsqueeze(1).float(), size=(h8, w8), mode="nearest"
            ).squeeze(1).long()
            target_bin_8 = F.interpolate(target_bin, size=(h8, w8), mode="nearest")
            valid_pix_8 = (target_ce_8 != 255).unsqueeze(1)
            aux_fg_sup = torch.where(
                fg_sup_mask,
                aux_flat[:, 1:],
                torch.full_like(aux_flat[:, 1:], NEG_INF_LOGIT),
            )
            aux_sup = torch.cat([aux_flat[:, :1], aux_fg_sup], dim=1)
            aux_safe = torch.where(
                torch.isfinite(aux_sup),
                aux_sup,
                torch.full_like(aux_sup, NEG_INF_LOGIT),
            )
            aux_ce = self.ce_loss(aux_safe, target_ce_8, top_p=top_p)
            aux_dice = self.dice_loss(
                F.softmax(aux_safe, dim=1)[:, 1:],
                target_bin_8,
                valid_mask=dice_valid_mask,
                valid_pixels=valid_pix_8,
            )
            loss_aux = 0.5 * (aux_ce + aux_dice)

        # 4b. Opt-in Wave-15 Pass-1 Coarse-Mask & Multi-Object Margin Uncertainty Supervision
        # Supports explicit Wave-15 `coarse_logits` / `pass1_*` heads AND gracefully falls back
        # to `aux_logits_8` on Wave-13/14 models. Optionally supervises `unc_logits` if present.
        loss_aux_pass1 = obj_logits.sum() * 0.0
        loss_unc = obj_logits.sum() * 0.0
        used_opt_keys: set[str] = set()
        if self.aux_pass1_weight > 0.0:
            p1_key, p1_raw = _extract_pass1_logits(outputs)
            if p1_raw is not None:
                if p1_key is not None and p1_key in _OPTIONAL_HEAD_KEYS:
                    used_opt_keys.add(p1_key)
                p1 = p1_raw.float()
                _, _, p1_c, hc, wc = p1.shape
                if p1_c == k:
                    p1_mc = soft_aggregate_logits(p1, valid_objects=valid_objects, seen_objects=seen_obj)
                elif p1_c == kp1:
                    p1_mc = p1
                else:
                    raise ValueError(
                        f"Expected {p1_key} channel dim {k} or {kp1}, got shape={tuple(p1.shape)}"
                    )
                p1_flat = p1_mc.reshape(b * t, kp1, hc, wc)[bt_mask]
                p1_fg_sup = torch.where(
                    fg_sup_mask,
                    p1_flat[:, 1:],
                    torch.full_like(p1_flat[:, 1:], NEG_INF_LOGIT),
                )
                p1_sup = torch.cat([p1_flat[:, :1], p1_fg_sup], dim=1)
                p1_safe = torch.where(
                    torch.isfinite(p1_sup),
                    p1_sup,
                    torch.full_like(p1_sup, NEG_INF_LOGIT),
                )

                target_ce_c, y_bin_c, vp_c = _downsample_gt_tiny_safe(
                    target_bin=target_bin,
                    vp_f=vp_f,
                    is_vis_obj=is_vis_obj,
                    size_hw=(hc, wc),
                )
                p1_ce = self.ce_loss(p1_safe, target_ce_c, top_p=top_p)
                p1_dice = self.dice_loss(
                    F.softmax(p1_safe, dim=1)[:, 1:],
                    y_bin_c,
                    valid_mask=dice_valid_mask,
                    valid_pixels=vp_c,
                )
                loss_p1_coarse = 0.5 * (p1_ce + p1_dice)

                if self.aux_pass1_unc_boost > 0.0:
                    with torch.no_grad():
                        p1_probs = F.softmax(p1_safe.detach(), dim=1)  # [N_sup, K+1, Hc, Wc]
                        if kp1 >= 2:
                            top2 = torch.topk(p1_probs, k=2, dim=1, sorted=True).values
                            u1_c = (1.0 - (top2[:, 0:1] - top2[:, 1:2]).abs()).clamp(0.0, 1.0)
                        else:
                            u1_c = torch.zeros((p1_probs.shape[0], 1, hc, wc), dtype=torch.float32, device=device)
                        if (hc, wc) != (h, w):
                            u1_full = F.interpolate(
                                u1_c, size=(h, w), mode="bilinear", align_corners=False
                            ).clamp(0.0, 1.0)
                        else:
                            u1_full = u1_c
                        w_unc_pix = (1.0 + self.aux_pass1_unc_boost * u1_full) * vp_f
                    bce_unc_map = (bce_pix * w_unc_pix).sum(dim=(-2, -1)) / w_unc_pix.sum(dim=(-2, -1)).clamp_min(1.0)
                    loss_unc_focus = (bce_unc_map * vm_w).sum() / vm_w.sum().clamp_min(1.0)
                    loss_aux_pass1 = 0.5 * loss_p1_coarse + 0.5 * loss_unc_focus
                else:
                    loss_aux_pass1 = loss_p1_coarse

                # Optional explicit `unc_logits` supervision (gt_vis-protected boundary FocalBCE)
                unc_raw = outputs.get("unc_logits")
                if unc_raw is not None:
                    used_opt_keys.add("unc_logits")
                    unc_f = unc_raw.float()
                    _, _, unc_c, hu, wu = unc_f.shape
                    unc_flat = unc_f.reshape(b * t, unc_c, hu, wu)[bt_mask].clamp(-30.0, 30.0)
                    with torch.no_grad():
                        if (hc, wc) != (hu, wu):
                            p1_u = F.interpolate(
                                p1_safe.detach(), size=(hu, wu), mode="bilinear", align_corners=False
                            )
                            tce_u, ybin_u, vp_u = _downsample_gt_tiny_safe(
                                target_bin=target_bin,
                                vp_f=vp_f,
                                is_vis_obj=is_vis_obj,
                                size_hw=(hu, wu),
                            )
                        else:
                            p1_u = p1_safe.detach()
                            tce_u, ybin_u, vp_u = target_ce_c, y_bin_c, vp_c
                        if unc_c == 1:
                            p1_pred_u = p1_u.argmax(dim=1)
                            err_tgt = ((p1_pred_u != tce_u) & vp_u[:, 0]).float().unsqueeze(1)
                            fg_u = ((tce_u > 0) & vp_u[:, 0]).float().unsqueeze(1)
                            dil_u = F.max_pool2d(fg_u, kernel_size=3, stride=1, padding=1)
                            ero_u = -F.max_pool2d(-fg_u, kernel_size=3, stride=1, padding=1)
                            w_u = (1.0 + 2.0 * (dil_u - ero_u).clamp(0.0, 1.0)) * vp_u.float()
                            vis_gate = is_vis_obj.any(dim=1).float().view(-1, 1)  # [N_sup, 1]
                            u_denom = has_valid_pix.float().sum().clamp_min(1.0)
                        elif unc_c == k:
                            err_tgt = (((p1_u[:, 1:] > 0.0).float() != ybin_u) & vp_u).float()
                            n_u = ybin_u.shape[0]
                            yb_flat = ybin_u.reshape(n_u * k, 1, hu, wu)
                            dil_u = F.max_pool2d(yb_flat, kernel_size=3, stride=1, padding=1)
                            ero_u = -F.max_pool2d(-yb_flat, kernel_size=3, stride=1, padding=1)
                            w_u = (1.0 + 2.0 * (dil_u - ero_u).clamp(0.0, 1.0).reshape(n_u, k, hu, wu)) * vp_u.float()
                            vis_gate = is_vis_obj.float()  # [N_sup, K]
                            u_denom = vm.sum().clamp_min(1.0)
                        else:
                            raise ValueError(
                                f"Expected unc_logits channel dim 1 or {k}, got shape={tuple(unc_f.shape)}"
                            )
                    bce_u = F.binary_cross_entropy_with_logits(unc_flat, err_tgt, reduction="none")
                    pt_u = torch.exp(-bce_u)
                    # Weight rare Pass-1 error pixels (err_tgt == 1) higher (0.75 vs 0.25) so unc_logits
                    # cannot collapse to predicting all-zero on high-accuracy frames.
                    alpha_u = torch.where(err_tgt > 0.5, torch.full_like(bce_u, 0.75), torch.full_like(bce_u, 0.25))
                    focal_u = alpha_u * ((1.0 - pt_u) ** 2.0) * bce_u
                    frame_u = (focal_u * w_u).sum(dim=(-2, -1)) / w_u.sum(dim=(-2, -1)).clamp_min(1.0)
                    loss_unc = (frame_u * vis_gate).sum() / u_denom
                    loss_aux_pass1 = loss_aux_pass1 + 0.25 * loss_unc

        # 4c. Opt-in Wave-17 Mask-Quality IoU Head Supervision (`pred_iou` in [0, 1] vs exact detached frame IoU)
        loss_iou = obj_logits.sum() * 0.0
        if self.iou_head_weight > 0.0:
            pred_iou_raw = outputs.get("pred_iou")
            if pred_iou_raw is not None:
                if tuple(pred_iou_raw.shape) != (b, t, k):
                    raise ValueError(
                        f"Expected pred_iou shape {(b, t, k)}, got {tuple(pred_iou_raw.shape)}"
                    )
                used_opt_keys.add("pred_iou")
                pred_iou_flat = pred_iou_raw.float().reshape(b * t, k)[bt_mask].clamp(0.0, 1.0)
                with torch.no_grad():
                    logits_safe_iou = torch.where(
                        torch.isfinite(logits_sup),
                        logits_sup,
                        torch.full_like(logits_sup, NEG_INF_LOGIT),
                    )
                    pred_cls = logits_safe_iou.detach().argmax(dim=1)  # [N_sup, H, W]
                    obj_ids_1k = torch.arange(1, k + 1, device=device, dtype=pred_cls.dtype).view(1, k, 1, 1)
                    pred_bin_k = ((pred_cls.unsqueeze(1) == obj_ids_1k) & valid_pix_4d).float()
                    gt_bin_k = target_bin * vp_f
                    inter_k = (pred_bin_k * gt_bin_k).sum(dim=(-2, -1))
                    union_k = (pred_bin_k + gt_bin_k - pred_bin_k * gt_bin_k).sum(dim=(-2, -1)).clamp_min(1.0)
                    gt_iou = (inter_k / union_k).clamp(0.0, 1.0)
                iou_valid = vm * is_vis_obj.float()  # strictly non-prompt, valid, seen, gt_vis == 1
                iou_err = F.smooth_l1_loss(
                    pred_iou_flat, gt_iou, beta=self.iou_head_beta, reduction="none"
                )
                loss_iou = (iou_err * iou_valid).sum() / iou_valid.sum().clamp_min(1.0)

        # 4d. Opt-in Wave-17 Occlusion-Presence Head Supervision (`pred_occ` visibility logits vs exact gt_vis)
        loss_occ = obj_logits.sum() * 0.0
        if self.occ_head_weight > 0.0:
            pred_occ_raw = outputs.get("pred_occ")
            if pred_occ_raw is not None:
                if tuple(pred_occ_raw.shape) != (b, t, k):
                    raise ValueError(
                        f"Expected pred_occ shape {(b, t, k)}, got {tuple(pred_occ_raw.shape)}"
                    )
                used_opt_keys.add("pred_occ")
                pred_occ_flat = pred_occ_raw.float().reshape(b * t, k)[bt_mask].clamp(-30.0, 30.0)
                vis_tgt = is_vis_obj.float()  # [N_sup, K] in {0, 1} over non-void pixels
                occ_valid = vm * (valid_pix_count >= 1.0).float()  # exclude all-void frames
                bce_occ = F.binary_cross_entropy_with_logits(pred_occ_flat, vis_tgt, reduction="none")
                if self.occ_head_focal_gamma > 0.0:
                    pt_occ = torch.exp(-bce_occ)
                    focal_occ = ((1.0 - pt_occ) ** self.occ_head_focal_gamma) * bce_occ
                else:
                    focal_occ = bce_occ
                loss_occ = (focal_occ * occ_valid).sum() / occ_valid.sum().clamp_min(1.0)

        # 4e. Opt-in Wave-17 Hard-Distractor Cosine Margin Loss (`L_dist` on `disc_s16_feats` or `feat_16`)
        loss_dist = obj_logits.sum() * 0.0
        if self.distractor_margin_weight > 0.0:
            disc_raw = outputs.get("disc_s16_feats")
            if disc_raw is not None:
                used_opt_keys.add("disc_s16_feats")
            else:
                disc_raw = outputs.get("feat_16")
            if disc_raw is not None:
                if disc_raw.ndim != 5 or disc_raw.shape[:2] != (b, t):
                    raise ValueError(
                        f"Expected 5D [B, T, D, H16, W16] disc_s16_feats/feat_16 matching {(b, t)}, "
                        f"got {tuple(disc_raw.shape)}"
                    )
                _, _, d_ch, h16, w16 = disc_raw.shape
                f_raw_f = disc_raw.float()
                f_norm = f_raw_f / (f_raw_f.pow(2).sum(dim=2, keepdim=True) + 1e-8).sqrt()
                f_sup = f_norm.reshape(b * t, d_ch, h16, w16)[bt_mask]  # [N_sup, D, H16, W16]
                n_sup = f_sup.shape[0]
                l_pix = h16 * w16
                with torch.no_grad():
                    _, y_bin_16, vp_16 = _downsample_gt_tiny_safe(
                        target_bin=target_bin,
                        vp_f=vp_f,
                        is_vis_obj=is_vis_obj,
                        size_hw=(h16, w16),
                    )
                f_flat = f_sup.reshape(n_sup, d_ch, l_pix)  # [N_sup, D, L]
                fg_m = y_bin_16.reshape(n_sup, k, l_pix)  # [N_sup, K, L]
                vp_m = vp_16.reshape(n_sup, 1, l_pix).float()  # [N_sup, 1, L]
                bg_m = ((1.0 - fg_m) * vp_m) > 0.5  # [N_sup, K, L] (non-void BG + other instances!)

                fg_cnt = fg_m.sum(dim=-1, keepdim=True)  # [N_sup, K, 1]
                # Keep L_dist prototype & cosine similarity strictly in FP32 under autocast (W25-AMP-7)
                with torch.amp.autocast(device_type=f_flat.device.type, enabled=False):
                    proto_raw = torch.bmm(fg_m.float(), f_flat.transpose(1, 2)) / fg_cnt.clamp_min(1.0)  # [N_sup, K, D]
                    proto_fg = proto_raw / (proto_raw.pow(2).sum(dim=-1, keepdim=True) + 1e-8).sqrt()
                    sim = torch.bmm(proto_fg, f_flat)  # [N_sup, K, L] in [-1, 1]

                pos_sim = (sim * fg_m).sum(dim=-1) / fg_cnt.squeeze(-1).clamp_min(1.0)  # [N_sup, K]
                q_neg = min(self.distractor_topk, l_pix)
                neg_masked = torch.where(bg_m, sim, torch.full_like(sim, -2.0))
                top_neg = torch.topk(neg_masked, k=q_neg, dim=-1, sorted=False).values  # [N_sup, K, q]
                valid_neg = (top_neg > -1.5).float()
                per_neg_viol = (
                    F.relu(top_neg - pos_sim.unsqueeze(-1) + self.distractor_margin) * valid_neg
                )
                margin_viol = per_neg_viol.sum(dim=-1) / valid_neg.sum(dim=-1).clamp_min(1.0)

                has_fg_16 = (fg_cnt.squeeze(-1) >= 0.5).float()
                has_bg_16 = bg_m.any(dim=-1).float()
                dist_valid = vm * is_vis_obj.float() * has_fg_16 * has_bg_16
                loss_dist = (margin_viol * dist_valid).sum() / dist_valid.sum().clamp_min(1.0)

        # 4f. Opt-in Wave-18 SAM-2.1 Multi-Mask Oracle Loss (`multimask_logits [B,T,K,M,Hm,Wm]` + `multimask_iou [B,T,K,M]`)
        loss_multimask = obj_logits.sum() * 0.0
        loss_mm_iou = obj_logits.sum() * 0.0
        if self.multimask_oracle_weight > 0.0:
            mm_logits_raw = outputs.get("multimask_logits")
            if mm_logits_raw is not None:
                if (
                    mm_logits_raw.ndim != 6
                    or mm_logits_raw.shape[:3] != (b, t, k)
                    or mm_logits_raw.shape[3] < 1
                ):
                    raise ValueError(
                        f"Expected 6D multimask_logits [B, T, K, M>=1, Hm, Wm] matching {(b, t, k)}, "
                        f"got {tuple(mm_logits_raw.shape)}"
                    )
                used_opt_keys.add("multimask_logits")
                _, _, _, m_cnt, hm, wm = mm_logits_raw.shape
                mm_flat = mm_logits_raw.float().reshape(b * t, k, m_cnt, hm, wm)[bt_mask].clamp(-30.0, 30.0)
                with torch.no_grad():
                    _, y_bin_m, vp_m = _downsample_gt_tiny_safe(
                        target_bin=target_bin,
                        vp_f=vp_f,
                        is_vis_obj=is_vis_obj,
                        size_hw=(hm, wm),
                    )
                vp_m_f = vp_m.float().unsqueeze(2)  # [N_sup, 1, 1, Hm, Wm]
                y_m = y_bin_m.unsqueeze(2)          # [N_sup, K, 1, Hm, Wm]

                bce_m = F.binary_cross_entropy_with_logits(
                    mm_flat, y_m.expand_as(mm_flat), reduction="none"
                )
                bce_per = (bce_m * vp_m_f).sum(dim=(-2, -1)) / vp_m_f.sum(dim=(-2, -1)).clamp_min(1.0)
                prob_m = torch.sigmoid(mm_flat) * vp_m_f
                y_mv = y_m * vp_m_f
                inter_soft = (prob_m * y_mv).sum(dim=(-2, -1))
                denom_soft = prob_m.sum(dim=(-2, -1)) + y_mv.sum(dim=(-2, -1))
                dice_per = 1.0 - (2.0 * inter_soft + 1.0) / (denom_soft + 1.0)
                mask_loss_m = 0.5 * bce_per + 0.5 * dice_per  # [N_sup, K, M]

                has_vp_m = (vp_m_f.squeeze(2).sum(dim=(-2, -1)) >= 1.0).float()  # [N_sup, 1]
                vis_f = is_vis_obj.float()
                mm_valid = vm * has_vp_m
                wta_loss = mask_loss_m.min(dim=-1).values      # Winner-Takes-All across M candidates on visible slots
                empty_loss = mask_loss_m.mean(dim=-1)          # Keep ALL M heads empty on occluded slots
                per_slot_mm = vis_f * wta_loss + (1.0 - vis_f) * empty_loss
                loss_mm_mask = (per_slot_mm * mm_valid).sum() / mm_valid.sum().clamp_min(1.0)

                mm_iou_raw = outputs.get("multimask_iou")
                if mm_iou_raw is not None and self.multimask_iou_weight > 0.0:
                    if tuple(mm_iou_raw.shape) != (b, t, k, m_cnt):
                        raise ValueError(
                            f"Expected multimask_iou shape {(b, t, k, m_cnt)}, got {tuple(mm_iou_raw.shape)}"
                        )
                    used_opt_keys.add("multimask_iou")
                    mm_iou_flat = mm_iou_raw.float().reshape(b * t, k, m_cnt)[bt_mask].clamp(0.0, 1.0)
                    with torch.no_grad():
                        pred_bin_m = (mm_flat.detach() > 0.0).float() * vp_m_f
                        inter_m = (pred_bin_m * y_mv).sum(dim=(-2, -1))
                        union_m = (pred_bin_m + y_mv - pred_bin_m * y_mv).sum(dim=(-2, -1)).clamp_min(1.0)
                        gt_mm_iou = (inter_m / union_m).clamp(0.0, 1.0)
                    mm_iou_valid = (vm * vis_f * has_vp_m).unsqueeze(-1)  # [N_sup, K, 1]
                    mm_iou_err = F.smooth_l1_loss(
                        mm_iou_flat, gt_mm_iou, beta=self.multimask_iou_beta, reduction="none"
                    )
                    loss_mm_iou = (mm_iou_err * mm_iou_valid).sum() / (
                        mm_iou_valid.sum() * float(m_cnt)
                    ).clamp_min(1.0)

                loss_multimask = loss_mm_mask + self.multimask_iou_weight * loss_mm_iou

        total = (
            self.ce_weight * loss_ce
            + self.dice_weight * loss_dice
            + self.bce_weight * loss_bce
            + self.aux_weight * loss_aux
            + self.empty_max_logit_weight * loss_empty
            + self.boundary_loss_weight * loss_boundary
            + self.aux_pass1_weight * loss_aux_pass1
            + self.iou_head_weight * loss_iou
            + self.occ_head_weight * loss_occ
            + self.distractor_margin_weight * loss_dist
            + self.multimask_oracle_weight * loss_multimask
        )
        # DDP(static_graph=True) safety: zero-touch any unused optional Wave-15/17/18 head outputs
        for opt_k in _OPTIONAL_HEAD_KEYS:
            if opt_k not in used_opt_keys:
                opt_v = outputs.get(opt_k)
                if opt_v is not None and opt_v.requires_grad:
                    total = total + opt_v.float().sum() * 0.0
        return {
            "loss": total,
            "loss_ce": loss_ce.detach(),
            "loss_dice": loss_dice.detach(),
            "loss_bce": loss_bce.detach(),
            "loss_aux": loss_aux.detach(),
            "loss_empty": loss_empty.detach(),
            "loss_boundary": loss_boundary.detach(),
            "loss_aux_pass1": loss_aux_pass1.detach(),
            "loss_unc": loss_unc.detach(),
            "loss_iou": loss_iou.detach(),
            "loss_occ": loss_occ.detach(),
            "loss_dist": loss_dist.detach(),
            "loss_multimask": loss_multimask.detach(),
            "loss_multimask_iou": loss_mm_iou.detach(),
            "top_p": torch.tensor(top_p, device=device),
        }


def _choose_gn_groups(channels: int, max_groups: int = 32) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if g <= max_groups and channels % g == 0:
            return g
    return 1


class ChannelLayerNorm2d(nn.Module):
    """Channel-wise LayerNorm over `[N, C, H, W]` tensors (pure PyTorch, compile-safe)."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.num_channels))
        self.bias = nn.Parameter(torch.zeros(self.num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_cl = x.permute(0, 2, 3, 1)
        y_cl = F.layer_norm(x_cl, (self.num_channels,), self.weight, self.bias, self.eps)
        return y_cl.permute(0, 3, 1, 2)


class ScaleFeatureProjector(nn.Module):
    """Learnable 1x1 Conv + LN/GN (or 2-layer MLP) feature projector for a single FPN scale."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        proj_norm: str = "ln",
        proj_type: str = "conv1x1",
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.proj_norm = str(proj_norm).lower()
        self.proj_type = str(proj_type).lower()

        if self.proj_type == "identity":
            if self.in_channels != self.out_channels:
                raise ValueError(
                    f"identity projector requires in_channels==out_channels, got {in_channels} vs {out_channels}"
                )
            self.net: nn.Module = nn.Identity()
            return

        if self.proj_norm == "ln":
            norm_layer: nn.Module = ChannelLayerNorm2d(out_channels)
            use_bias = False
        elif self.proj_norm == "gn":
            norm_layer = nn.GroupNorm(_choose_gn_groups(out_channels), out_channels)
            use_bias = False
        elif self.proj_norm == "none":
            norm_layer = nn.Identity()
            use_bias = True
        else:
            raise ValueError(f"Unsupported proj_norm={proj_norm!r}; expected 'ln', 'gn', or 'none'")

        if self.proj_type == "conv1x1":
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=use_bias),
                norm_layer,
            )
        elif self.proj_type == "mlp":
            hidden = max(in_channels, out_channels)
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, hidden, kernel_size=1, bias=True),
                nn.GELU(),
                nn.Conv2d(hidden, out_channels, kernel_size=1, bias=use_bias),
                norm_layer,
            )
        else:
            raise ValueError(f"Unsupported proj_type={proj_type!r}; expected 'conv1x1', 'mlp', or 'identity'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 5:
            b, t, c, h, w = x.shape
            y = self.net(x.reshape(b * t, c, h, w))
            return y.reshape(b, t, self.out_channels, y.shape[-2], y.shape[-1])
        if x.ndim == 4:
            return self.net(x)
        raise ValueError(f"Expected 4D or 5D feature tensor, got shape {tuple(x.shape)}")


class FeatureProjectorBank(nn.Module):
    """Multi-scale learnable projectors mapping student `(feat_4, feat_8, feat_16)` -> teacher dims."""

    def __init__(
        self,
        student_dims: Mapping[str, int],
        teacher_dims: Mapping[str, int],
        scales: Sequence[str] = ("feat_4", "feat_8", "feat_16"),
        proj_norm: str = "ln",
        proj_type: str = "conv1x1",
    ) -> None:
        super().__init__()
        self.scales = tuple(s for s in scales if s in student_dims and s in teacher_dims)
        if not self.scales:
            raise ValueError(
                f"No overlapping feature scales between student {dict(student_dims)} and teacher {dict(teacher_dims)}"
            )
        self.projectors = nn.ModuleDict(
            {
                scale: ScaleFeatureProjector(
                    in_channels=int(student_dims[scale]),
                    out_channels=int(teacher_dims[scale]),
                    proj_norm=proj_norm,
                    proj_type=proj_type,
                )
                for scale in self.scales
            }
        )

    def forward(self, student_feats: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        projected: Dict[str, torch.Tensor] = {}
        for scale in self.scales:
            if scale in student_feats and student_feats[scale] is not None:
                projected[scale] = self.projectors[scale](student_feats[scale])
        return projected


def _to_5d_feat(feat: torch.Tensor, batch_size: Optional[int] = None) -> torch.Tensor:
    """Normalize feature tensor to `[B, T, C, H, W]` (treating 4D `[N, C, H, W]` as `[N, 1, C, H, W]`)."""
    if feat.ndim == 5:
        return feat
    if feat.ndim == 4:
        if batch_size is not None and feat.shape[0] % batch_size == 0:
            t = feat.shape[0] // batch_size
            return feat.reshape(batch_size, t, feat.shape[1], feat.shape[2], feat.shape[3])
        return feat.unsqueeze(1)
    raise ValueError(f"Expected 4D or 5D feature tensor, got shape {tuple(feat.shape)}")


def _channel_layer_norm_4d_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free per-token channel LayerNorm in FP32 on `[N, C, H, W]`."""
    c = x.shape[1]
    x_cl = x.float().permute(0, 2, 3, 1)
    y_cl = F.layer_norm(x_cl, (c,), eps=eps)
    return y_cl.permute(0, 3, 1, 2)


class MultiScaleFeatureKDLoss(nn.Module):
    """Multi-scale dense video feature distillation loss in FP32.

    Combines:
    - Cosine directional alignment: `1 - cos(proj(s), t_ref)`
    - Magnitude/structure alignment: Smooth-L1 or Normalized-L2 against `t_ref`
    - Optional video-native Temporal-Delta matching (`f_t - f_{t-1}`) to supervise
      spatio-temporal operators (`1D-T Hyena`, `3D Hyena`, `Causal ST Attention`).
    """

    def __init__(
        self,
        scale_weights: Optional[Mapping[str, float]] = None,
        cosine_weight: float = 1.0,
        l1_weight: float = 1.0,
        l2_weight: float = 0.0,
        smooth_l1_beta: float = 0.5,
        normalize_teacher: bool = True,
        normalize_student_for_reg: bool = False,
        temporal_delta_weight: float = 0.0,
        temporal_delta_scales: Sequence[str] = ("feat_8", "feat_16"),
    ) -> None:
        super().__init__()
        self.scale_weights = dict(
            scale_weights if scale_weights is not None else {"feat_4": 0.5, "feat_8": 1.0, "feat_16": 1.5}
        )
        self.cosine_weight = float(cosine_weight)
        self.l1_weight = float(l1_weight)
        self.l2_weight = float(l2_weight)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.normalize_teacher = bool(normalize_teacher)
        self.normalize_student_for_reg = bool(normalize_student_for_reg)
        self.temporal_delta_weight = float(temporal_delta_weight)
        self.temporal_delta_scales = tuple(temporal_delta_scales)

    def forward(
        self,
        projected_student_feats: Mapping[str, torch.Tensor],
        teacher_feats: Mapping[str, torch.Tensor],
        batch_size: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        total_feat = None
        total_weight = 0.0
        total_delta = None
        delta_weight_sum = 0.0
        per_scale_logs: Dict[str, torch.Tensor] = {}

        for scale, sw in self.scale_weights.items():
            w = float(sw)
            if w <= 0.0:
                continue
            if scale not in projected_student_feats or scale not in teacher_feats:
                continue
            s_raw = projected_student_feats[scale]
            t_raw = teacher_feats[scale]
            if s_raw is None or t_raw is None:
                continue

            s5 = _to_5d_feat(s_raw, batch_size=batch_size).float()
            t5 = _to_5d_feat(t_raw.detach(), batch_size=s5.shape[0]).float()
            b, t_len, c_s, hs, ws = s5.shape
            _, _, c_t, ht, wt = t5.shape
            if c_s != c_t:
                raise ValueError(
                    f"Projected student channels ({c_s}) != teacher channels ({c_t}) at {scale}"
                )

            s4 = s5.reshape(b * t_len, c_s, hs, ws)
            t4 = t5.reshape(b * t_len, c_t, ht, wt)
            if (hs, ws) != (ht, wt):
                s4 = F.interpolate(s4, size=(ht, wt), mode="bilinear", align_corners=False)

            t_ref = _channel_layer_norm_4d_fp32(t4) if self.normalize_teacher else t4
            s_reg = _channel_layer_norm_4d_fp32(s4) if self.normalize_student_for_reg else s4

            scale_loss = s4.sum() * 0.0
            if self.cosine_weight > 0.0:
                cos_loss = (1.0 - F.cosine_similarity(s4, t_ref, dim=1, eps=1e-6)).mean()
                scale_loss = scale_loss + self.cosine_weight * cos_loss
            if self.l1_weight > 0.0:
                l1_loss = F.smooth_l1_loss(s_reg, t_ref, beta=self.smooth_l1_beta)
                scale_loss = scale_loss + self.l1_weight * l1_loss
            if self.l2_weight > 0.0:
                l2_loss = F.mse_loss(s_reg, t_ref)
                scale_loss = scale_loss + self.l2_weight * l2_loss

            per_scale_logs[f"loss_{scale}"] = scale_loss.detach()
            total_feat = scale_loss * w if total_feat is None else (total_feat + scale_loss * w)
            total_weight += w

            # Video-native temporal delta KD: match frame-to-frame feature motion
            if self.temporal_delta_weight > 0.0 and t_len >= 2 and scale in self.temporal_delta_scales:
                s_seq = s_reg.reshape(b, t_len, c_t, ht, wt)
                t_seq = t_ref.reshape(b, t_len, c_t, ht, wt)
                ds = s_seq[:, 1:] - s_seq[:, :-1]  # [B, T-1, C, H, W]
                dt = t_seq[:, 1:] - t_seq[:, :-1]
                ds_flat = ds.reshape(b * (t_len - 1), c_t, ht, wt)
                dt_flat = dt.reshape(b * (t_len - 1), c_t, ht, wt)
                dl1 = F.smooth_l1_loss(ds_flat, dt_flat, beta=self.smooth_l1_beta)
                # Mask cosine term to tokens with non-trivial motion so static frames stay exact & stable
                motion_mag = dt_flat.norm(dim=1)  # [N, H, W]
                motion_mask = (motion_mag > 1e-3).float()
                cos_map = 1.0 - F.cosine_similarity(ds_flat, dt_flat, dim=1, eps=1e-6)
                dcos = (cos_map * motion_mask).sum() / motion_mask.sum().clamp_min(1.0)
                d_loss = 0.5 * (dl1 + dcos)
                total_delta = d_loss * w if total_delta is None else (total_delta + d_loss * w)
                delta_weight_sum += w

        if total_feat is None or total_weight <= 0.0:
            ref_t = next(iter(projected_student_feats.values()))
            zero = ref_t.float().sum() * 0.0
            return {"loss_feat": zero, "loss_temp_delta": zero.detach(), **per_scale_logs}

        loss_feat = total_feat / total_weight
        if total_delta is not None and delta_weight_sum > 0.0:
            loss_delta = total_delta / delta_weight_sum
            combined = loss_feat + self.temporal_delta_weight * loss_delta
        else:
            loss_delta = loss_feat.detach() * 0.0
            combined = loss_feat

        return {
            "loss_feat": combined,
            "loss_feat_spatial": loss_feat.detach(),
            "loss_temp_delta": loss_delta.detach(),
            **per_scale_logs,
        }


class MaskLogitKDLoss(nn.Module):
    """Temperature-scaled Mask Logit KD (Binary Soft-KL + Multi-Object KL + Boundary Weighting).

    Strictly enforces zero prompt leakage and DAVIS void-255 exclusion identically to `HardVOSLoss`.
    """

    def __init__(
        self,
        temperature: float = 2.0,
        binary_weight: float = 1.0,
        multiclass_weight: float = 0.5,
        boundary_alpha: float = 0.0,
        boundary_kernel: int = 3,
    ) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.temperature = float(temperature)
        self.binary_weight = float(binary_weight)
        self.multiclass_weight = float(multiclass_weight)
        self.boundary_alpha = float(boundary_alpha)
        self.boundary_kernel = int(boundary_kernel)
        if self.boundary_kernel < 1 or self.boundary_kernel % 2 == 0:
            raise ValueError(f"boundary_kernel must be a positive odd integer, got {boundary_kernel}")

    def _compute_boundary_edge(self, teacher_probs: torch.Tensor) -> torch.Tensor:
        """Pure-GPU morphological gradient (dilate - erode) in [0, 1] along teacher mask boundaries."""
        n, k, h, w = teacher_probs.shape
        p = teacher_probs.reshape(n * k, 1, h, w)
        pad = self.boundary_kernel // 2
        dil = F.max_pool2d(p, kernel_size=self.boundary_kernel, stride=1, padding=pad)
        ero = -F.max_pool2d(-p, kernel_size=self.boundary_kernel, stride=1, padding=pad)
        return (dil - ero).clamp(0.0, 1.0).reshape(n, k, h, w)

    def forward(
        self,
        student_obj_logits: torch.Tensor,
        teacher_obj_logits: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        target_masks: Optional[torch.Tensor] = None,
        teacher2_obj_logits: Optional[torch.Tensor] = None,
        ensemble_alpha: float = 0.5,
        seen_before: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        s_obj = student_obj_logits.float()            # [B, T, K, H, W]
        t_obj = teacher_obj_logits.detach().float()   # [B, T, K, Ht, Wt]
        b, t, k, h, w = s_obj.shape
        device = s_obj.device

        use_ens = teacher2_obj_logits is not None
        ens_a = float(ensemble_alpha)
        if use_ens and (not math.isfinite(ens_a) or not (0.0 <= ens_a <= 1.0)):
            raise ValueError(f"ensemble_alpha must be finite and in [0, 1], got {ensemble_alpha}")

        _seen, _sup, bt_mask, active_obj_flat, _tflat, _rbin, ignore_pix = _compute_supervision_masks(
            target_masks=target_masks,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            b=b,
            t=t,
            k=k,
            h=h,
            w=w,
            device=device,
            seen_before=seen_before,
        )

        s_flat = s_obj.reshape(b * t, k, h, w)[bt_mask]
        if s_flat.shape[0] == 0 or k == 0:
            zero = s_obj.sum() * 0.0
            return {
                "loss_logit_kd": zero,
                "loss_logit_bin": zero.detach(),
                "loss_logit_mc": zero.detach(),
            }

        _, _, _, ht, wt = t_obj.shape
        t_flat = t_obj.reshape(b * t, k, ht, wt)[bt_mask]
        if (ht, wt) != (h, w):
            t_flat = F.interpolate(t_flat, size=(h, w), mode="bilinear", align_corners=False)

        t2_safe: Optional[torch.Tensor] = None
        if use_ens:
            assert teacher2_obj_logits is not None
            t2_obj = teacher2_obj_logits.detach().float()
            _, _, _, ht2, wt2 = t2_obj.shape
            t2_flat = t2_obj.reshape(b * t, k, ht2, wt2)[bt_mask]
            if (ht2, wt2) != (h, w):
                t2_flat = F.interpolate(t2_flat, size=(h, w), mode="bilinear", align_corners=False)
            t2_safe = t2_flat.clamp(-30.0, 30.0)

        s_safe = s_flat.clamp(-30.0, 30.0)
        t_safe = t_flat.clamp(-30.0, 30.0)
        tau = self.temperature
        tau2 = tau * tau

        valid_pix_3d = (~ignore_pix).float()          # [N_sup, H, W]
        valid_pix_4d = valid_pix_3d.unsqueeze(1)      # [N_sup, 1, H, W]
        active_4d = active_obj_flat.unsqueeze(-1).unsqueeze(-1)

        # Optional morphological boundary weights from teacher probabilities
        if self.boundary_alpha > 0.0:
            with torch.no_grad():
                if t2_safe is not None:
                    p_t_raw = ens_a * torch.sigmoid(t_safe) + (1.0 - ens_a) * torch.sigmoid(t2_safe)
                else:
                    p_t_raw = torch.sigmoid(t_safe)
                edge_nk = self._compute_boundary_edge(p_t_raw)  # [N_sup, K, H, W]
            w_bin_pix = (1.0 + self.boundary_alpha * edge_nk) * valid_pix_4d
            edge_mc = edge_nk.masked_fill(~active_4d, 0.0).max(dim=1).values
            w_mc_pix = (1.0 + self.boundary_alpha * edge_mc) * valid_pix_3d
        else:
            w_bin_pix = valid_pix_4d.expand_as(s_safe)
            w_mc_pix = valid_pix_3d

        # 1. Exact zero-floor temperature-scaled Binary KL (= Soft-BCE - H(p_T))
        loss_bin = s_obj.sum() * 0.0
        if self.binary_weight > 0.0:
            s_scaled = s_safe / tau
            t_scaled = t_safe / tau
            if t2_safe is not None:
                p_t = (
                    ens_a * torch.sigmoid(t_scaled) + (1.0 - ens_a) * torch.sigmoid(t2_safe / tau)
                ).detach()
                h_t = (torch.special.entr(p_t) + torch.special.entr(1.0 - p_t)).detach()
            else:
                p_t = torch.sigmoid(t_scaled).detach()
                h_t = F.binary_cross_entropy_with_logits(t_scaled, p_t, reduction="none").detach()
            bce_st = F.binary_cross_entropy_with_logits(s_scaled, p_t, reduction="none")
            kl_bin = tau2 * (bce_st - h_t)  # [N_sup, K, H, W], >= 0, exact 0 when s == t
            w_bin_sum = w_bin_pix.sum(dim=(-2, -1))  # [N_sup, K]
            per_obj = (kl_bin * w_bin_pix).sum(dim=(-2, -1)) / w_bin_sum.clamp_min(1.0)
            # Exclude all-void frames (0 valid pixels) from Binary Mask KD denominator (128M-P1-10 fix)
            vm = active_obj_flat.float() * (w_bin_sum > 0.0).float()
            loss_bin = (per_obj * vm).sum() / vm.sum().clamp_min(1.0)

        # 2. Temperature-scaled Multi-Object Softmax KL on soft-aggregated [bg, obj_1..K]
        loss_mc = s_obj.sum() * 0.0
        if self.multiclass_weight > 0.0:
            neg = torch.full_like(s_safe, NEG_INF_LOGIT)
            s_fg = torch.where(active_4d, s_safe / tau, neg)
            t_fg = torch.where(active_4d, t_safe / tau, neg)
            zeros_bg = torch.zeros_like(s_fg[:, :1])
            s_mc = torch.cat([zeros_bg, s_fg], dim=1)
            t_mc = torch.cat([zeros_bg, t_fg], dim=1)

            log_p_s = F.log_softmax(s_mc, dim=1)
            if t2_safe is not None:
                t2_fg = torch.where(active_4d, t2_safe / tau, neg)
                t2_mc = torch.cat([zeros_bg, t2_fg], dim=1)
                p_t_mc = (
                    ens_a * F.softmax(t_mc, dim=1) + (1.0 - ens_a) * F.softmax(t2_mc, dim=1)
                ).detach()
                ce_st_mc = -torch.where(
                    p_t_mc > 0.0, p_t_mc * log_p_s, torch.zeros_like(log_p_s)
                ).sum(dim=1)
                h_t_mc = torch.special.entr(p_t_mc).sum(dim=1).detach()
                kl_mc = tau2 * (ce_st_mc - h_t_mc)  # [N_sup, H, W]
            else:
                log_p_t = F.log_softmax(t_mc, dim=1).detach()
                p_t_mc = log_p_t.exp()
                kl_mc = tau2 * (p_t_mc * (log_p_t - log_p_s)).sum(dim=1)  # [N_sup, H, W]
            loss_mc = (kl_mc * w_mc_pix).sum() / w_mc_pix.sum().clamp_min(1.0)

        total = self.binary_weight * loss_bin + self.multiclass_weight * loss_mc
        return {
            "loss_logit_kd": total,
            "loss_logit_bin": loss_bin.detach(),
            "loss_logit_mc": loss_mc.detach(),
        }


class SpatialAffinityKDLoss(nn.Module):
    """Toggleable relation / affinity KD on `1/16` normalized features (dimension-agnostic).

    Modes:
    - `self_sim`: intra-frame normalized token cosine Gram matrix (`N x N`).
    - `temporal_sim`: cross-frame normalized token correspondence (`t <-> t-1`, `N x N`).
    - `both`: `0.5 * self_sim + 0.5 * temporal_sim` (video-native spatial + temporal affinity).
    - `proto_contrast`: fg/bg masked prototype cosine similarity matching on `feat_16`.
    """

    def __init__(
        self,
        mode: str = "both",
        scale_key: str = "feat_16",
        max_tokens: int = 1024,
        loss_type: str = "smooth_l1",
        smooth_l1_beta: float = 0.2,
    ) -> None:
        super().__init__()
        mode_l = str(mode).lower()
        if mode_l not in ("self_sim", "temporal_sim", "both", "proto_contrast"):
            raise ValueError(f"Unsupported SpatialAffinityKDLoss mode={mode!r}")
        self.mode = mode_l
        self.scale_key = str(scale_key)
        self.max_tokens = int(max_tokens)
        self.loss_type = str(loss_type).lower()
        self.smooth_l1_beta = float(smooth_l1_beta)

    def _pool_to_budget(self, feat_4d: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        ht, wt = target_hw
        if ht * wt > self.max_tokens:
            scale = math.sqrt(float(self.max_tokens) / float(ht * wt))
            ht = max(4, int(round(ht * scale)))
            wt = max(4, int(round(wt * scale)))
        if (feat_4d.shape[-2], feat_4d.shape[-1]) != (ht, wt):
            return F.adaptive_avg_pool2d(feat_4d, (ht, wt))
        return feat_4d

    def _matrix_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "mse":
            return F.mse_loss(pred, target)
        return F.smooth_l1_loss(pred, target, beta=self.smooth_l1_beta)

    def _proto_contrast(
        self,
        s_norm: torch.Tensor,
        t_norm: torch.Tensor,
        target_masks: Optional[torch.Tensor],
        b: int,
        t_len: int,
        ht: int,
        wt: int,
    ) -> torch.Tensor:
        """Match per-pixel similarity to fg/bg prototypes between student and teacher."""
        # s_norm: [B*T, C_s, H, W], t_norm: [B*T, C_t, H, W] (L2-normalized along C)
        if target_masks is None:
            # Graceful fallback to self-similarity if no masks supplied (strict FP32; W25-AMP-7)
            s_tok = s_norm.float().flatten(2).transpose(1, 2)
            t_tok = t_norm.float().flatten(2).transpose(1, 2)
            with torch.amp.autocast(device_type=s_tok.device.type, enabled=False):
                return self._matrix_loss(
                    torch.bmm(s_tok, s_tok.transpose(1, 2)),
                    torch.bmm(t_tok, t_tok.transpose(1, 2)),
                )

        m = target_masks.to(device=s_norm.device, dtype=torch.float32).reshape(b * t_len, 1, -1)
        h_orig, w_orig = target_masks.shape[-2], target_masks.shape[-1]
        m_low = F.interpolate(
            target_masks.to(device=s_norm.device, dtype=torch.float32).reshape(b * t_len, 1, h_orig, w_orig),
            size=(ht, wt),
            mode="nearest",
        ).squeeze(1).long()  # [BT, H, W]

        valid = (m_low != 255)
        fg = ((m_low > 0) & valid).float().flatten(1)  # [BT, N]
        bg = ((m_low == 0) & valid).float().flatten(1)  # [BT, N]
        valid_f = valid.float().flatten(1)

        has_both = (fg.sum(dim=1) >= 1.0) & (bg.sum(dim=1) >= 1.0)
        if not has_both.any():
            return s_norm.sum() * 0.0

        s_tok = s_norm.flatten(2)[has_both]  # [M, C_s, N]
        t_tok = t_norm.flatten(2)[has_both]  # [M, C_t, N]
        fg_m = fg[has_both]                  # [M, N]
        bg_m = bg[has_both]                  # [M, N]
        val_m = valid_f[has_both]            # [M, N]

        def _proto_scores(tok: torch.Tensor) -> torch.Tensor:
            tok_f = tok.float()
            # Keep prototype cosine einsums strictly in FP32 under autocast (W25-AMP-7)
            with torch.amp.autocast(device_type=tok_f.device.type, enabled=False):
                fg_p = F.normalize(
                    (tok_f * fg_m.unsqueeze(1)).sum(dim=-1) / fg_m.sum(dim=-1, keepdim=True).clamp_min(1.0),
                    dim=1,
                    eps=1e-6,
                )
                bg_p = F.normalize(
                    (tok_f * bg_m.unsqueeze(1)).sum(dim=-1) / bg_m.sum(dim=-1, keepdim=True).clamp_min(1.0),
                    dim=1,
                    eps=1e-6,
                )
                # Cosine similarity of every token to fg prototype and bg prototype -> [M, 2, N]
                sim_fg = torch.einsum("mcn,mc->mn", tok_f, fg_p)
                sim_bg = torch.einsum("mcn,mc->mn", tok_f, bg_p)
                return torch.stack([sim_fg, sim_bg], dim=1)

        s_scores = _proto_scores(s_tok)
        t_scores = _proto_scores(t_tok).detach()
        diff = F.smooth_l1_loss(s_scores, t_scores, beta=self.smooth_l1_beta, reduction="none")
        w = val_m.unsqueeze(1).expand_as(diff)
        return (diff * w).sum() / w.sum().clamp_min(1.0)

    def forward(
        self,
        student_feats: Mapping[str, torch.Tensor],
        teacher_feats: Mapping[str, torch.Tensor],
        target_masks: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
    ) -> torch.Tensor:
        if self.scale_key not in student_feats or self.scale_key not in teacher_feats:
            ref = next(iter(student_feats.values()))
            return ref.float().sum() * 0.0

        s5 = _to_5d_feat(student_feats[self.scale_key], batch_size=batch_size).float()
        t5 = _to_5d_feat(teacher_feats[self.scale_key].detach(), batch_size=s5.shape[0]).float()
        b, t_len, c_s, hs, ws = s5.shape
        _, _, c_t, ht, wt = t5.shape

        s4 = self._pool_to_budget(s5.reshape(b * t_len, c_s, hs, ws), (ht, wt))
        t4 = self._pool_to_budget(t5.reshape(b * t_len, c_t, ht, wt), (ht, wt))
        ha, wa = t4.shape[-2], t4.shape[-1]

        s_norm = F.normalize(s4, dim=1, eps=1e-6)
        t_norm = F.normalize(t4, dim=1, eps=1e-6).detach()

        if self.mode == "proto_contrast":
            return self._proto_contrast(s_norm, t_norm, target_masks, b, t_len, ha, wa)

        n_tok = ha * wa
        s_tok = s_norm.reshape(b * t_len, c_s, n_tok).transpose(1, 2)  # [BT, N, C_s]
        t_tok = t_norm.reshape(b * t_len, c_t, n_tok).transpose(1, 2)  # [BT, N, C_t]

        loss_self = None
        if self.mode in ("self_sim", "both") or (self.mode == "temporal_sim" and t_len < 2):
            # Keep Gram-matrix self-similarity strictly in FP32 under autocast (W25-AMP-7)
            with torch.amp.autocast(device_type=s_tok.device.type, enabled=False):
                s_gram = torch.bmm(s_tok, s_tok.transpose(1, 2))
                t_gram = torch.bmm(t_tok, t_tok.transpose(1, 2)).detach()
                loss_self = self._matrix_loss(s_gram, t_gram)

        loss_temp = None
        if self.mode in ("temporal_sim", "both") and t_len >= 2:
            s_seq = s_tok.reshape(b, t_len, n_tok, c_s)
            t_seq = t_tok.reshape(b, t_len, n_tok, c_t)
            s_cur = s_seq[:, 1:].reshape(b * (t_len - 1), n_tok, c_s)
            s_prv = s_seq[:, :-1].reshape(b * (t_len - 1), n_tok, c_s)
            t_cur = t_seq[:, 1:].reshape(b * (t_len - 1), n_tok, c_t)
            t_prv = t_seq[:, :-1].reshape(b * (t_len - 1), n_tok, c_t)
            # Keep cross-frame temporal correlation strictly in FP32 under autocast (W25-AMP-7)
            with torch.amp.autocast(device_type=s_cur.device.type, enabled=False):
                s_corr = torch.bmm(s_cur, s_prv.transpose(1, 2))
                t_corr = torch.bmm(t_cur, t_prv.transpose(1, 2)).detach()
                loss_temp = self._matrix_loss(s_corr, t_corr)

        if loss_self is not None and loss_temp is not None:
            return 0.5 * (loss_self + loss_temp)
        if loss_temp is not None:
            return loss_temp
        assert loss_self is not None
        return loss_self


class DistillVOSLoss(nn.Module):
    """Unified fixed-budget video-native VOS distillation objective.

    Supports:
    - Hard GT VOS supervision (`gt_weight`)
    - Multi-Scale Feature KD (`feat_weight` with optional wall-clock cosine decay schedule)
    - Mask Logit KD (`logit_weight`)
    - Spatial / Spatio-Temporal Affinity KD (`affinity_weight`)
    - Seamless 2-stage video-native budget split (`stage1_frac` in `[0, 1)`):
        * Stage 1 (`progress < stage1_frac`): video-clip feature-focused warmup (`T >= 4` clips,
          all temporal layers active!) with configurable `stage1_*` weights.
        * Stage 2 (`progress >= stage1_frac`): full-clip joint GT + Feature + Logit + Affinity KD.
    """

    def __init__(
        self,
        # Hard GT VOS weights
        gt_weight: float = 1.0,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        bce_weight: float = 0.5,
        aux_weight: float = 0.25,
        bootstrapped_top_p: float = 0.15,
        bootstrapped_warmup_steps: int = 2000,
        bootstrapped_warmup_frac: Optional[float] = 0.10,
        empty_max_logit_weight: float = 0.0,
        empty_max_logit_margin: float = 1.0,
        empty_topk_pixels: int = 1024,
        boundary_loss_weight: float = 0.0,
        boundary_kernel: int = 5,
        tiny_obj_loss_boost: float = 1.0,
        tiny_obj_area_thresh: float = 0.025,
        aux_pass1_weight: float = 0.0,
        aux_pass1_unc_boost: float = 2.0,
        iou_head_weight: float = 0.0,
        iou_head_beta: float = 0.1,
        occ_head_weight: float = 0.0,
        occ_head_focal_gamma: float = 2.0,
        distractor_margin_weight: float = 0.0,
        distractor_margin: float = 0.25,
        distractor_topk: int = 32,
        multimask_oracle_weight: float = 0.0,
        multimask_iou_weight: float = 0.5,
        multimask_iou_beta: float = 0.1,
        hard_frame_mine_alpha: float = 0.0,
        tversky_beta: float = 0.5,
        # Feature KD weights & schedule
        feat_weight: float = 1.0,
        feat_schedule: str = "cosine",
        feat_min_ratio: float = 0.2,
        feat_scale_weights: Optional[Mapping[str, float]] = None,
        feat_cosine_weight: float = 1.0,
        feat_l1_weight: float = 1.0,
        feat_l2_weight: float = 0.0,
        feat_smooth_l1_beta: float = 0.5,
        feat_normalize_teacher: bool = True,
        feat_normalize_student_for_reg: bool = False,
        temporal_delta_weight: float = 0.25,
        # Mask Logit KD weights & schedule
        logit_weight: float = 1.0,
        logit_schedule: str = "constant",
        logit_min_ratio: float = 0.0,
        logit_temperature: float = 2.0,
        logit_binary_weight: float = 1.0,
        logit_multiclass_weight: float = 0.5,
        logit_boundary_alpha: float = 0.0,
        logit_boundary_kernel: int = 3,
        # Spatial / ST Affinity KD weights
        affinity_weight: float = 0.0,
        affinity_mode: str = "both",
        affinity_scale_key: str = "feat_16",
        affinity_max_tokens: int = 1024,
        # Optional override to distill SAM2.1's memory-conditioned `scene_mem_feat_16` into `feat_16`
        teacher_feat16_key: str = "feat_16",
        # Optional Dual-Teacher Auxiliary Feature KD (e.g. DINOv2-Large `feat_16` semantic correspondence)
        aux_feat_weight: float = 0.0,
        aux_feat_schedule: str = "cosine",
        aux_feat_min_ratio: float = 0.2,
        aux_feat_scale_key: str = "feat_16",
        aux_temporal_delta_weight: float = 0.0,
        aux_affinity_weight: float = 0.0,
        stage1_aux_feat_weight: Optional[float] = None,
        # Optional Zero-Extra-Teacher-FLOP SAM-2.1 High-Res s8 (`conv_s1(fpn_8)`, 64ch @ 1/8) Feature KD
        teacher_s8_weight: float = 0.0,
        teacher_s8_schedule: str = "cosine",
        teacher_s8_min_ratio: float = 0.2,
        stage1_teacher_s8_weight: Optional[float] = None,
        mem_stage_teacher_s8_weight: Optional[float] = None,
        # 2-Stage fixed-budget video-native split & optional teacher-drop sharpening stage
        stage1_frac: float = 0.0,
        stage1_gt_weight: float = 0.25,
        stage1_feat_weight: float = 2.0,
        stage1_logit_weight: float = 0.0,
        stage1_affinity_weight: Optional[float] = None,
        teacher_stop_frac: float = 1.0,
        teacher_decay_mode: str = "step",
        teacher_taper_start: float = 0.45,
        # Optional 3-Stage Progressive Memory Distillation:
        #   0..stage_mem_start: features_only fast spatial imprint
        #   stage_mem_start..teacher_stop_frac: full-video SAM-2.1 scene_mem_feat_16 + boundary-logit KD
        #   teacher_stop_frac..1.0: teacher OFF, pure GT sharpening
        stage_mem_start: Optional[float] = None,
        mem_stage_feat_weight: Optional[float] = None,
        mem_stage_logit_weight: float = 0.5,
        mem_stage_use_scene_mem_feat: bool = True,
        mem_stage_affinity_weight: Optional[float] = None,
        mem_stage_aux_feat_weight: Optional[float] = None,
        # Optional Wave-18/19 Born-Again / Cross-Family / Dual-Champion Ensemble Frozen Logit Self-Distillation
        self_kd_logit_weight: float = 0.0,
        self_kd_temperature: float = 2.0,
        self_kd_binary_weight: float = 1.0,
        self_kd_multiclass_weight: float = 0.5,
        self_kd_boundary_alpha: float = 1.0,
        self_kd_boundary_kernel: int = 3,
        self_kd_schedule: str = "constant",
        self_kd_min_ratio: float = 0.0,
        self_kd_ens_alpha: float = 0.5,
    ) -> None:
        super().__init__()
        if not (0.0 <= stage1_frac < 1.0):
            raise ValueError(f"stage1_frac must be in [0, 1), got {stage1_frac}")
        if not (0.0 <= teacher_stop_frac <= 1.0):
            raise ValueError(f"teacher_stop_frac must be in [0, 1], got {teacher_stop_frac}")
        t_decay_mode = str(teacher_decay_mode).strip().lower()
        if t_decay_mode not in ("step", "cosine"):
            raise ValueError(
                f"teacher_decay_mode must be 'step' or 'cosine', got {teacher_decay_mode!r}"
            )
        t_taper_start = float(teacher_taper_start)
        if (not math.isfinite(t_taper_start)) or not (0.0 <= t_taper_start < 1.0):
            raise ValueError(
                f"teacher_taper_start must be finite and in [0, 1), got {teacher_taper_start}"
            )
        if t_decay_mode == "cosine" and teacher_stop_frac > 0.0 and t_taper_start >= teacher_stop_frac:
            raise ValueError(
                f"teacher_taper_start ({t_taper_start}) must be strictly < teacher_stop_frac ({teacher_stop_frac}) "
                f"when teacher_decay_mode='cosine'"
            )
        resolved_mem_start: Optional[float] = None
        if stage_mem_start is not None and float(stage_mem_start) > 0.0:
            resolved_mem_start = float(stage_mem_start)
            if not (0.0 < resolved_mem_start < 1.0):
                raise ValueError(f"stage_mem_start must be in (0, 1), got {resolved_mem_start}")
            if teacher_stop_frac > 0.0 and resolved_mem_start >= teacher_stop_frac:
                raise ValueError(
                    f"stage_mem_start ({resolved_mem_start}) must be strictly < teacher_stop_frac ({teacher_stop_frac})"
                )
            if resolved_mem_start < stage1_frac:
                raise ValueError(
                    f"stage_mem_start ({resolved_mem_start}) must be >= stage1_frac ({stage1_frac})"
                )

        self.gt_weight = float(gt_weight)
        self.feat_weight = float(feat_weight)
        self.feat_schedule = str(feat_schedule).lower()
        self.feat_min_ratio = float(feat_min_ratio)
        self.logit_weight = float(logit_weight)
        self.logit_schedule = str(logit_schedule).lower()
        self.logit_min_ratio = float(logit_min_ratio)
        self.affinity_weight = float(affinity_weight)
        self.teacher_feat16_key = str(teacher_feat16_key)

        self.aux_feat_weight = float(aux_feat_weight)
        self.aux_feat_schedule = str(aux_feat_schedule).lower()
        self.aux_feat_min_ratio = float(aux_feat_min_ratio)
        self.aux_feat_scale_key = str(aux_feat_scale_key)
        self.aux_affinity_weight = float(aux_affinity_weight)
        self.stage1_aux_feat_weight = (
            float(aux_feat_weight) if stage1_aux_feat_weight is None else float(stage1_aux_feat_weight)
        )

        self.teacher_s8_weight = float(teacher_s8_weight)
        self.teacher_s8_schedule = str(teacher_s8_schedule).lower()
        self.teacher_s8_min_ratio = float(teacher_s8_min_ratio)
        self.stage1_teacher_s8_weight = (
            float(teacher_s8_weight) if stage1_teacher_s8_weight is None else float(stage1_teacher_s8_weight)
        )
        self.mem_stage_teacher_s8_weight = (
            None if mem_stage_teacher_s8_weight is None else float(mem_stage_teacher_s8_weight)
        )
        if float(self_kd_logit_weight) < 0.0:
            raise ValueError(f"self_kd_logit_weight must be >= 0.0, got {self_kd_logit_weight}")
        if not math.isfinite(float(self_kd_ens_alpha)) or not (0.0 <= float(self_kd_ens_alpha) <= 1.0):
            raise ValueError(f"self_kd_ens_alpha must be finite and in [0, 1], got {self_kd_ens_alpha}")
        self.self_kd_logit_weight = float(self_kd_logit_weight)
        self.self_kd_schedule = str(self_kd_schedule).lower()
        self.self_kd_min_ratio = float(self_kd_min_ratio)
        self.self_kd_ens_alpha = float(self_kd_ens_alpha)

        for sched_name, sched_val in (
            ("feat_schedule", self.feat_schedule),
            ("logit_schedule", self.logit_schedule),
            ("aux_feat_schedule", self.aux_feat_schedule),
            ("teacher_s8_schedule", self.teacher_s8_schedule),
            ("self_kd_schedule", self.self_kd_schedule),
        ):
            if sched_val not in ("cosine", "linear", "constant"):
                raise ValueError(f"Unsupported {sched_name}={sched_val!r}; expected 'cosine', 'linear', or 'constant'")

        self.stage1_frac = float(stage1_frac)
        self.stage1_gt_weight = float(stage1_gt_weight)
        self.stage1_feat_weight = float(stage1_feat_weight)
        self.stage1_logit_weight = float(stage1_logit_weight)
        self.stage1_affinity_weight = (
            float(affinity_weight) if stage1_affinity_weight is None else float(stage1_affinity_weight)
        )
        self.teacher_stop_frac = float(teacher_stop_frac)
        self.teacher_decay_mode = t_decay_mode
        self.teacher_taper_start = t_taper_start

        self.stage_mem_start = resolved_mem_start
        self.mem_stage_feat_weight = (
            None if mem_stage_feat_weight is None else float(mem_stage_feat_weight)
        )
        self.mem_stage_logit_weight = float(mem_stage_logit_weight)
        self.mem_stage_use_scene_mem_feat = bool(mem_stage_use_scene_mem_feat)
        self.mem_stage_affinity_weight = (
            None if mem_stage_affinity_weight is None else float(mem_stage_affinity_weight)
        )
        self.mem_stage_aux_feat_weight = (
            None if mem_stage_aux_feat_weight is None else float(mem_stage_aux_feat_weight)
        )

        self.hard_vos = HardVOSLoss(
            ce_weight=ce_weight,
            dice_weight=dice_weight,
            bce_weight=bce_weight,
            aux_weight=aux_weight,
            bootstrapped_top_p=bootstrapped_top_p,
            warmup_steps=bootstrapped_warmup_steps,
            warmup_frac=bootstrapped_warmup_frac,
            empty_max_logit_weight=empty_max_logit_weight,
            empty_max_logit_margin=empty_max_logit_margin,
            empty_topk_pixels=empty_topk_pixels,
            boundary_loss_weight=boundary_loss_weight,
            boundary_kernel=boundary_kernel,
            tiny_obj_loss_boost=tiny_obj_loss_boost,
            tiny_obj_area_thresh=tiny_obj_area_thresh,
            aux_pass1_weight=aux_pass1_weight,
            aux_pass1_unc_boost=aux_pass1_unc_boost,
            iou_head_weight=iou_head_weight,
            iou_head_beta=iou_head_beta,
            occ_head_weight=occ_head_weight,
            occ_head_focal_gamma=occ_head_focal_gamma,
            distractor_margin_weight=distractor_margin_weight,
            distractor_margin=distractor_margin,
            distractor_topk=distractor_topk,
            multimask_oracle_weight=multimask_oracle_weight,
            multimask_iou_weight=multimask_iou_weight,
            multimask_iou_beta=multimask_iou_beta,
            hard_frame_mine_alpha=hard_frame_mine_alpha,
            tversky_beta=tversky_beta,
        )
        self.feature_kd = MultiScaleFeatureKDLoss(
            scale_weights=feat_scale_weights,
            cosine_weight=feat_cosine_weight,
            l1_weight=feat_l1_weight,
            l2_weight=feat_l2_weight,
            smooth_l1_beta=feat_smooth_l1_beta,
            normalize_teacher=feat_normalize_teacher,
            normalize_student_for_reg=feat_normalize_student_for_reg,
            temporal_delta_weight=temporal_delta_weight,
        )
        self.aux_feature_kd = MultiScaleFeatureKDLoss(
            scale_weights={self.aux_feat_scale_key: 1.0},
            cosine_weight=feat_cosine_weight,
            l1_weight=feat_l1_weight,
            l2_weight=feat_l2_weight,
            smooth_l1_beta=feat_smooth_l1_beta,
            normalize_teacher=feat_normalize_teacher,
            normalize_student_for_reg=feat_normalize_student_for_reg,
            temporal_delta_weight=aux_temporal_delta_weight,
            temporal_delta_scales=(self.aux_feat_scale_key,),
        )
        self.s8_feature_kd = MultiScaleFeatureKDLoss(
            scale_weights={"high_res_s8": 1.0},
            cosine_weight=feat_cosine_weight,
            l1_weight=feat_l1_weight,
            l2_weight=feat_l2_weight,
            smooth_l1_beta=feat_smooth_l1_beta,
            normalize_teacher=feat_normalize_teacher,
            normalize_student_for_reg=feat_normalize_student_for_reg,
            temporal_delta_weight=0.0,
            temporal_delta_scales=(),
        )
        self.logit_kd = MaskLogitKDLoss(
            temperature=logit_temperature,
            binary_weight=logit_binary_weight,
            multiclass_weight=logit_multiclass_weight,
            boundary_alpha=logit_boundary_alpha,
            boundary_kernel=logit_boundary_kernel,
        )
        self.self_kd_logit_loss = MaskLogitKDLoss(
            temperature=self_kd_temperature,
            binary_weight=self_kd_binary_weight,
            multiclass_weight=self_kd_multiclass_weight,
            boundary_alpha=self_kd_boundary_alpha,
            boundary_kernel=self_kd_boundary_kernel,
        )
        self.affinity_kd = SpatialAffinityKDLoss(
            mode=affinity_mode,
            scale_key=affinity_scale_key,
            max_tokens=affinity_max_tokens,
        )
        self.aux_affinity_kd = SpatialAffinityKDLoss(
            mode=affinity_mode,
            scale_key=self.aux_feat_scale_key,
            max_tokens=affinity_max_tokens,
        )

    @staticmethod
    def _schedule_mult(prog: float, schedule: str, min_ratio: float) -> float:
        if schedule == "cosine":
            return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))
        if schedule == "linear":
            return 1.0 - prog * (1.0 - min_ratio)
        if schedule == "constant":
            return 1.0
        raise ValueError(f"Unsupported schedule={schedule!r}")

    def _teacher_taper_mult(self, p: float) -> float:
        """Wave-20 smooth cosine teacher taper over `[teacher_taper_start, teacher_stop_frac]`."""
        if self.teacher_decay_mode != "cosine" or self.teacher_stop_frac <= 0.0:
            return 1.0
        if p <= self.teacher_taper_start:
            return 1.0
        if p >= self.teacher_stop_frac:
            return 0.0
        span = max(self.teacher_stop_frac - self.teacher_taper_start, 1e-8)
        u = max(0.0, min(1.0, (p - self.teacher_taper_start) / span))
        return 0.5 * (1.0 + math.cos(math.pi * u))

    def current_stage_state(self, progress: float) -> Dict[str, Any]:
        """Return full stage & loss-weight state for wall-clock `progress in [0, 1]`.

        Supports:
        - Standard 1-stage / 2-stage (`stage1_frac`, `teacher_stop_frac`)
        - Smooth Cosine Teacher Weight Tapering (`teacher_decay_mode='cosine'`, `teacher_taper_start`)
        - 3-stage Progressive Memory Distillation (`stage_mem_start` in `(0, teacher_stop_frac)`):
            * Stage 1 (`0 <= p < stage_mem_start`): `features_only` fast spatial imprint (`w_logit=0`)
            * Stage 2 (`stage_mem_start <= p < teacher_stop_frac`): Full-Video SAM-2.1
              `scene_mem_feat_16` + soft boundary-logit KD
            * Stage 3 (`p >= teacher_stop_frac`): Teacher OFF, pure GT sharpening
        """
        p = max(0.0, min(1.0, float(progress)))

        # Post-teacher-drop pure GT VOS sharpening stage
        if self.teacher_stop_frac <= 0.0 or (self.teacher_stop_frac < 1.0 and p >= self.teacher_stop_frac):
            post_stage = 3 if (self.stage1_frac > 0.0 or self.stage_mem_start is not None) else 2
            return {
                "stage": post_stage,
                "w_gt": self.gt_weight,
                "w_feat": 0.0,
                "w_logit": 0.0,
                "w_affinity": 0.0,
                "w_aux_feat": 0.0,
                "w_aux_affinity": 0.0,
                "w_s8_feat": 0.0,
                "w_self_kd_logit": 0.0,
                "teacher_taper_mult": 0.0,
                "use_scene_mem_feat": False,
                "teacher_features_only": True,
                "teacher_active": False,
            }

        taper = self._teacher_taper_mult(p)

        # 3-Stage Progressive Memory Distillation mode
        if self.stage_mem_start is not None:
            kd_span = max(self.teacher_stop_frac, 1e-6)
            kd_prog = max(0.0, min(1.0, p / kd_span))
            feat_mult = self._schedule_mult(kd_prog, self.feat_schedule, self.feat_min_ratio)
            aux_feat_mult = self._schedule_mult(kd_prog, self.aux_feat_schedule, self.aux_feat_min_ratio)
            s8_mult = self._schedule_mult(kd_prog, self.teacher_s8_schedule, self.teacher_s8_min_ratio)
            self_kd_mult = self._schedule_mult(kd_prog, self.self_kd_schedule, self.self_kd_min_ratio)

            if p < self.stage_mem_start:
                return {
                    "stage": 1,
                    "w_gt": self.gt_weight,
                    "w_feat": self.feat_weight * feat_mult * taper,
                    "w_logit": 0.0,
                    "w_affinity": self.affinity_weight * taper,
                    "w_aux_feat": self.aux_feat_weight * aux_feat_mult * taper,
                    "w_aux_affinity": self.aux_affinity_weight * taper,
                    "w_s8_feat": self.teacher_s8_weight * s8_mult * taper,
                    "w_self_kd_logit": self.self_kd_logit_weight * self_kd_mult * taper,
                    "teacher_taper_mult": taper,
                    "use_scene_mem_feat": False,
                    "teacher_features_only": True,
                    "teacher_active": True,
                }

            mem_span = max(self.teacher_stop_frac - self.stage_mem_start, 1e-6)
            mem_prog = max(0.0, min(1.0, (p - self.stage_mem_start) / mem_span))
            logit_mult = self._schedule_mult(mem_prog, self.logit_schedule, self.logit_min_ratio)
            base_mem_feat = self.feat_weight if self.mem_stage_feat_weight is None else self.mem_stage_feat_weight
            base_mem_aff = self.affinity_weight if self.mem_stage_affinity_weight is None else self.mem_stage_affinity_weight
            base_mem_aux = (
                self.aux_feat_weight if self.mem_stage_aux_feat_weight is None else self.mem_stage_aux_feat_weight
            )
            base_mem_s8 = (
                self.teacher_s8_weight
                if self.mem_stage_teacher_s8_weight is None
                else self.mem_stage_teacher_s8_weight
            )
            return {
                "stage": 2,
                "w_gt": self.gt_weight,
                "w_feat": base_mem_feat * feat_mult * taper,
                "w_logit": self.mem_stage_logit_weight * logit_mult * taper,
                "w_affinity": base_mem_aff * taper,
                "w_aux_feat": base_mem_aux * aux_feat_mult * taper,
                "w_aux_affinity": self.aux_affinity_weight * taper,
                "w_s8_feat": base_mem_s8 * s8_mult * taper,
                "w_self_kd_logit": self.self_kd_logit_weight * self_kd_mult * taper,
                "teacher_taper_mult": taper,
                "use_scene_mem_feat": self.mem_stage_use_scene_mem_feat,
                "teacher_features_only": False,
                "teacher_active": True,
            }

        # Legacy 1-stage / 2-stage video-native mode (100% bit-for-bit backward compatible when teacher_decay_mode='step')
        if self.stage1_frac > 0.0 and p < self.stage1_frac:
            return {
                "stage": 1,
                "w_gt": self.stage1_gt_weight,
                "w_feat": self.stage1_feat_weight * taper,
                "w_logit": self.stage1_logit_weight * taper,
                "w_affinity": self.stage1_affinity_weight * taper,
                "w_aux_feat": self.stage1_aux_feat_weight * taper,
                "w_aux_affinity": self.aux_affinity_weight * taper,
                "w_s8_feat": self.stage1_teacher_s8_weight * taper,
                "w_self_kd_logit": self.self_kd_logit_weight * taper,
                "teacher_taper_mult": taper,
                "use_scene_mem_feat": (self.teacher_feat16_key == "scene_mem_feat_16"),
                "teacher_features_only": (
                    self.stage1_logit_weight <= 0.0 and self.teacher_feat16_key == "feat_16"
                ),
                "teacher_active": True,
            }

        kd_span = max(self.teacher_stop_frac - self.stage1_frac, 1e-6)
        kd_prog = max(0.0, min(1.0, (p - self.stage1_frac) / kd_span))

        feat_mult = self._schedule_mult(kd_prog, self.feat_schedule, self.feat_min_ratio)
        logit_mult = self._schedule_mult(kd_prog, self.logit_schedule, self.logit_min_ratio)
        aux_feat_mult = self._schedule_mult(kd_prog, self.aux_feat_schedule, self.aux_feat_min_ratio)
        s8_mult = self._schedule_mult(kd_prog, self.teacher_s8_schedule, self.teacher_s8_min_ratio)
        self_kd_mult = self._schedule_mult(kd_prog, self.self_kd_schedule, self.self_kd_min_ratio)

        if self.stage1_frac > 0.0:
            active_stage = 2
        elif self.teacher_stop_frac < 1.0:
            active_stage = 1
        else:
            active_stage = 0

        w_logit_now = self.logit_weight * logit_mult * taper
        return {
            "stage": active_stage,
            "w_gt": self.gt_weight,
            "w_feat": self.feat_weight * feat_mult * taper,
            "w_logit": w_logit_now,
            "w_affinity": self.affinity_weight * taper,
            "w_aux_feat": self.aux_feat_weight * aux_feat_mult * taper,
            "w_aux_affinity": self.aux_affinity_weight * taper,
            "w_s8_feat": self.teacher_s8_weight * s8_mult * taper,
            "w_self_kd_logit": self.self_kd_logit_weight * self_kd_mult * taper,
            "teacher_taper_mult": taper,
            "use_scene_mem_feat": (self.teacher_feat16_key == "scene_mem_feat_16"),
            "teacher_features_only": (w_logit_now <= 0.0 and self.teacher_feat16_key == "feat_16"),
            "teacher_active": True,
        }

    def current_weights(self, progress: float) -> Tuple[int, float, float, float, float]:
        """Return `(stage, w_gt, w_feat, w_logit, w_affinity)` for wall-clock `progress in [0, 1]`."""
        st = self.current_stage_state(progress)
        return (
            int(st["stage"]),
            float(st["w_gt"]),
            float(st["w_feat"]),
            float(st["w_logit"]),
            float(st["w_affinity"]),
        )

    def forward(
        self,
        student_outputs: Mapping[str, torch.Tensor],
        target_masks: Optional[torch.Tensor] = None,
        has_prompt: Optional[torch.Tensor] = None,
        valid_objects: Optional[torch.Tensor] = None,
        teacher_outputs: Optional[Mapping[str, torch.Tensor]] = None,
        projected_student_feats: Optional[Mapping[str, torch.Tensor]] = None,
        step: int = 0,
        progress: float = 0.0,
        backbone_only_mode: bool = False,
        aux_teacher_outputs: Optional[Mapping[str, torch.Tensor]] = None,
        projected_aux_feats: Optional[Mapping[str, torch.Tensor]] = None,
        projected_s8_feats: Optional[Mapping[str, torch.Tensor]] = None,
        self_kd_teacher_outputs: Optional[Mapping[str, torch.Tensor]] = None,
        self_kd_teacher2_outputs: Optional[Mapping[str, torch.Tensor]] = None,
        seen_before: Optional[torch.Tensor] = None,
        sup_loss_scale: Optional[torch.Tensor | float] = None,
        all_frame_loss_scale: Optional[torch.Tensor | float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute total video distillation loss and full metric breakdown."""
        st = self.current_stage_state(progress)
        stage = int(st["stage"])
        w_gt = float(st["w_gt"])
        w_feat = float(st["w_feat"])
        w_logit = float(st["w_logit"])
        w_aff = float(st["w_affinity"])
        w_aux_feat = float(st["w_aux_feat"])
        w_aux_aff = float(st["w_aux_affinity"])
        w_s8_feat = float(st.get("w_s8_feat", 0.0))
        w_self_kd_logit = float(st.get("w_self_kd_logit", 0.0))
        use_scene_mem_feat = bool(st["use_scene_mem_feat"])

        # Pick a live tensor for zero initialization & device
        ref_tensor: Optional[torch.Tensor] = None
        for key in ("obj_logits", "logits", "feat_16", "feat_8", "feat_4"):
            val = student_outputs.get(key)
            if val is not None:
                ref_tensor = val
                break
        if ref_tensor is None and projected_student_feats:
            ref_tensor = next(iter(projected_student_feats.values()))
        if ref_tensor is None:
            raise ValueError("student_outputs contains no recognized tensor outputs")

        device = ref_tensor.device
        batch_size = int(ref_tensor.shape[0])
        zero = ref_tensor.float().sum() * 0.0

        total = zero
        out: Dict[str, torch.Tensor] = {
            "loss_gt": zero.detach(),
            "loss_ce": zero.detach(),
            "loss_dice": zero.detach(),
            "loss_bce": zero.detach(),
            "loss_aux": zero.detach(),
            "loss_empty": zero.detach(),
            "loss_boundary": zero.detach(),
            "loss_aux_pass1": zero.detach(),
            "loss_unc": zero.detach(),
            "loss_iou": zero.detach(),
            "loss_occ": zero.detach(),
            "loss_dist": zero.detach(),
            "loss_multimask": zero.detach(),
            "loss_multimask_iou": zero.detach(),
            "loss_feat": zero.detach(),
            "loss_aux_feat": zero.detach(),
            "loss_s8_feat": zero.detach(),
            "loss_temp_delta": zero.detach(),
            "loss_logit_kd": zero.detach(),
            "loss_logit_bin": zero.detach(),
            "loss_logit_mc": zero.detach(),
            "loss_self_kd": zero.detach(),
            "loss_affinity": zero.detach(),
            "w_gt": torch.tensor(w_gt, device=device),
            "w_feat": torch.tensor(w_feat, device=device),
            "w_aux_feat": torch.tensor(w_aux_feat, device=device),
            "w_s8_feat": torch.tensor(w_s8_feat, device=device),
            "w_logit": torch.tensor(w_logit, device=device),
            "w_self_kd_logit": torch.tensor(w_self_kd_logit, device=device),
            "w_affinity": torch.tensor(w_aff, device=device),
            "stage": torch.tensor(stage, device=device, dtype=torch.int64),
        }

        # 1. Hard GT VOS Loss (skipped only in explicit Stage-1 video-backbone-only mode)
        if not backbone_only_mode and w_gt > 0.0 and "obj_logits" in student_outputs:
            if target_masks is None or has_prompt is None:
                raise ValueError("target_masks and has_prompt are required for Hard GT VOS loss")
            gt_res = self.hard_vos(
                outputs=student_outputs,
                target_masks=target_masks,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                step=step,
                progress=progress,
                seen_before=seen_before,
            )
            gt_term = w_gt * gt_res["loss"]
            if sup_loss_scale is not None:
                gt_term = gt_term * sup_loss_scale
            total = total + gt_term
            out["loss_gt"] = gt_res["loss"].detach()
            out["loss_ce"] = gt_res["loss_ce"]
            out["loss_dice"] = gt_res["loss_dice"]
            out["loss_bce"] = gt_res["loss_bce"]
            out["loss_aux"] = gt_res["loss_aux"]
            out["loss_empty"] = gt_res["loss_empty"]
            out["loss_boundary"] = gt_res["loss_boundary"]
            out["loss_aux_pass1"] = gt_res["loss_aux_pass1"]
            out["loss_unc"] = gt_res["loss_unc"]
            out["loss_iou"] = gt_res["loss_iou"]
            out["loss_occ"] = gt_res["loss_occ"]
            out["loss_dist"] = gt_res["loss_dist"]
            out["loss_multimask"] = gt_res["loss_multimask"]
            out["loss_multimask_iou"] = gt_res["loss_multimask_iou"]
            out["top_p"] = gt_res["top_p"]
        else:
            # DDP(static_graph=True) safety when HardVOSLoss is skipped (backbone_only_mode or w_gt == 0)
            for opt_k in _OPTIONAL_HEAD_KEYS:
                opt_v = student_outputs.get(opt_k)
                if opt_v is not None and opt_v.requires_grad:
                    total = total + opt_v.float().sum() * 0.0

        # Normalize teacher feature mapping (supports distilling `scene_mem_feat_16` as `feat_16`)
        eff_feat16_key = "scene_mem_feat_16" if use_scene_mem_feat else self.teacher_feat16_key
        teacher_feats_mapped: Optional[Mapping[str, torch.Tensor]] = teacher_outputs
        if (
            teacher_outputs is not None
            and eff_feat16_key != "feat_16"
            and teacher_outputs.get(eff_feat16_key) is not None
        ):
            teacher_feats_mapped = dict(teacher_outputs)
            teacher_feats_mapped["feat_16"] = teacher_outputs[eff_feat16_key]

        # Extract auxiliary projector outputs if packed into projected_student_feats under `aux_*`
        resolved_aux_proj: Optional[Dict[str, torch.Tensor]] = None
        if projected_aux_feats is not None:
            resolved_aux_proj = dict(projected_aux_feats)
        elif projected_student_feats is not None:
            extracted = {
                k[4:]: v
                for k, v in projected_student_feats.items()
                if k.startswith("aux_") and v is not None
            }
            if extracted:
                resolved_aux_proj = extracted

        # 2. Primary Multi-Scale Feature KD (SAM-2.1 P4, P8, F16 / scene_mem_feat_16)
        used_primary_proj = False
        if teacher_feats_mapped is not None and w_feat > 0.0:
            proj_feats = projected_student_feats if projected_student_feats is not None else student_outputs
            feat_res = self.feature_kd(
                projected_student_feats=proj_feats,
                teacher_feats=teacher_feats_mapped,
                batch_size=batch_size,
            )
            feat_term = w_feat * feat_res["loss_feat"]
            if all_frame_loss_scale is not None:
                feat_term = feat_term * all_frame_loss_scale
            total = total + feat_term
            out["loss_feat"] = feat_res["loss_feat"].detach()
            out["loss_temp_delta"] = feat_res["loss_temp_delta"]
            for k_log, v_log in feat_res.items():
                if k_log.startswith("loss_feat_"):
                    out[k_log] = v_log
            used_primary_proj = True
        if (not used_primary_proj) and projected_student_feats is not None:
            for k_p, v_p in projected_student_feats.items():
                if (
                    k_p not in ("_ddp_zero", "high_res_s8")
                    and not k_p.startswith("aux_")
                    and v_p is not None
                    and v_p.requires_grad
                ):
                    total = total + v_p.float().sum() * 0.0

        # 2b. Optional Dual-Teacher Auxiliary Feature KD (e.g. DINOv2-Large F16 semantic correspondence)
        used_aux_proj = False
        if aux_teacher_outputs is not None and w_aux_feat > 0.0:
            aux_proj_in = resolved_aux_proj if resolved_aux_proj is not None else student_outputs
            aux_feat_res = self.aux_feature_kd(
                projected_student_feats=aux_proj_in,
                teacher_feats=aux_teacher_outputs,
                batch_size=batch_size,
            )
            aux_feat_term = w_aux_feat * aux_feat_res["loss_feat"]
            if all_frame_loss_scale is not None:
                aux_feat_term = aux_feat_term * all_frame_loss_scale
            total = total + aux_feat_term
            out["loss_aux_feat"] = aux_feat_res["loss_feat"].detach()
            used_aux_proj = True
        if (not used_aux_proj) and resolved_aux_proj is not None:
            for v_a in resolved_aux_proj.values():
                if v_a is not None and v_a.requires_grad:
                    total = total + v_a.float().sum() * 0.0

        # 2c. Optional Zero-Extra-Teacher-FLOP SAM-2.1 High-Res s8 (`conv_s1(fpn_8)`, 64ch @ 1/8) Feature KD
        s8_proj_tensor: Optional[torch.Tensor] = None
        if projected_s8_feats is not None and projected_s8_feats.get("high_res_s8") is not None:
            s8_proj_tensor = projected_s8_feats["high_res_s8"]
        elif projected_student_feats is not None and projected_student_feats.get("high_res_s8") is not None:
            s8_proj_tensor = projected_student_feats["high_res_s8"]

        used_s8_proj = False
        if (
            teacher_outputs is not None
            and teacher_outputs.get("high_res_s8") is not None
            and w_s8_feat > 0.0
            and s8_proj_tensor is not None
        ):
            s8_res = self.s8_feature_kd(
                projected_student_feats={"high_res_s8": s8_proj_tensor},
                teacher_feats=teacher_outputs,
                batch_size=batch_size,
            )
            s8_term = w_s8_feat * s8_res["loss_feat"]
            if all_frame_loss_scale is not None:
                s8_term = s8_term * all_frame_loss_scale
            total = total + s8_term
            out["loss_s8_feat"] = s8_res["loss_feat"].detach()
            used_s8_proj = True
        if (not used_s8_proj) and s8_proj_tensor is not None and s8_proj_tensor.requires_grad:
            total = total + s8_proj_tensor.float().sum() * 0.0

        # 3. Mask Logit KD (strictly non-prompt, valid objects, non-void pixels)
        teacher_mask_logits: Optional[torch.Tensor] = None
        if teacher_outputs is not None:
            teacher_mask_logits = teacher_outputs.get("obj_logits")
            if teacher_mask_logits is None:
                teacher_mask_logits = teacher_outputs.get("mask_logits")
            if teacher_mask_logits is None:
                teacher_mask_logits = teacher_outputs.get("mask_logits_4")

        if (
            not backbone_only_mode
            and teacher_mask_logits is not None
            and w_logit > 0.0
            and "obj_logits" in student_outputs
        ):
            if has_prompt is None:
                raise ValueError("has_prompt is required for leak-free MaskLogitKDLoss")
            lkd_res = self.logit_kd(
                student_obj_logits=student_outputs["obj_logits"],
                teacher_obj_logits=teacher_mask_logits,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                target_masks=target_masks,
                seen_before=seen_before,
            )
            lkd_term = w_logit * lkd_res["loss_logit_kd"]
            if sup_loss_scale is not None:
                lkd_term = lkd_term * sup_loss_scale
            total = total + lkd_term
            out["loss_logit_kd"] = lkd_res["loss_logit_kd"].detach()
            out["loss_logit_bin"] = lkd_res["loss_logit_bin"]
            out["loss_logit_mc"] = lkd_res["loss_logit_mc"]

        # 3b. Optional Wave-18/19 Born-Again / Cross-Family / Dual-Champion Ensemble Frozen Logit Self-Distillation
        self_kd_mask_logits: Optional[torch.Tensor] = None
        if self_kd_teacher_outputs is not None:
            self_kd_mask_logits = self_kd_teacher_outputs.get("obj_logits")
            if self_kd_mask_logits is None:
                self_kd_mask_logits = self_kd_teacher_outputs.get("mask_logits")
        self_kd_mask_logits2: Optional[torch.Tensor] = None
        if self_kd_teacher2_outputs is not None:
            self_kd_mask_logits2 = self_kd_teacher2_outputs.get("obj_logits")
            if self_kd_mask_logits2 is None:
                self_kd_mask_logits2 = self_kd_teacher2_outputs.get("mask_logits")
        if (
            not backbone_only_mode
            and self_kd_mask_logits is not None
            and w_self_kd_logit > 0.0
            and "obj_logits" in student_outputs
        ):
            if has_prompt is None:
                raise ValueError("has_prompt is required for leak-free Self-KD MaskLogitKDLoss")
            skd_res = self.self_kd_logit_loss(
                student_obj_logits=student_outputs["obj_logits"],
                teacher_obj_logits=self_kd_mask_logits,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                target_masks=target_masks,
                teacher2_obj_logits=self_kd_mask_logits2,
                ensemble_alpha=self.self_kd_ens_alpha,
                seen_before=seen_before,
            )
            skd_term = w_self_kd_logit * skd_res["loss_logit_kd"]
            if sup_loss_scale is not None:
                skd_term = skd_term * sup_loss_scale
            total = total + skd_term
            out["loss_self_kd"] = skd_res["loss_logit_kd"].detach()

        # 4. Spatial / Spatio-Temporal Affinity KD (native student features vs primary & optional aux teacher)
        aff_total_logged = zero.detach()
        if teacher_feats_mapped is not None and w_aff > 0.0:
            aff_loss = self.affinity_kd(
                student_feats=student_outputs,
                teacher_feats=teacher_feats_mapped,
                target_masks=target_masks,
                batch_size=batch_size,
            )
            aff_term = w_aff * aff_loss
            if all_frame_loss_scale is not None:
                aff_term = aff_term * all_frame_loss_scale
            total = total + aff_term
            aff_total_logged = aff_total_logged + aff_loss.detach()
        if aux_teacher_outputs is not None and w_aux_aff > 0.0:
            aux_aff_loss = self.aux_affinity_kd(
                student_feats=student_outputs,
                teacher_feats=aux_teacher_outputs,
                target_masks=target_masks,
                batch_size=batch_size,
            )
            aux_aff_term = w_aux_aff * aux_aff_loss
            if all_frame_loss_scale is not None:
                aux_aff_term = aux_aff_term * all_frame_loss_scale
            total = total + aux_aff_term
            aff_total_logged = aff_total_logged + aux_aff_loss.detach()
        out["loss_affinity"] = aff_total_logged

        out["loss"] = total
        return out
