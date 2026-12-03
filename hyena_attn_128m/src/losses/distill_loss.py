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
import os
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF_LOGIT = -1e4
_DEFAULT_LOSS_CHUNK_FRAMES = 4


def _resolve_loss_chunk_frames(chunk_frames: Optional[int] = None) -> int:
    """Resolve Wave-26 lossless frame-chunk size for full-res VOS/KD losses (`0` -> legacy unchunked).

    Controlled by explicit `chunk_frames` arg or env var `DISTILL_VOS_LOSS_CHUNK_FRAMES`
    (default `4`, cutting peak full-res FP32 autograd activations by `~2.5-5.0 GiB` with `< 1e-6` parity).
    """
    if chunk_frames is not None:
        return max(0, int(chunk_frames))
    raw = os.environ.get("DISTILL_VOS_LOSS_CHUNK_FRAMES", "").strip()
    if not raw:
        return _DEFAULT_LOSS_CHUNK_FRAMES
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_LOSS_CHUNK_FRAMES


def _sync_ddp_denoms(local_denoms: torch.Tensor) -> torch.Tensor:
    """Sync detached per-rank loss denominators across DDP via 1 fused all_reduce -> exact global avg denom `global_sum.clamp_min(1.0) / W`."""
    import torch.distributed as dist

    if (not dist.is_available()) or (not dist.is_initialized()):
        return local_denoms.clamp_min(1.0)
    world_size = int(dist.get_world_size())
    if world_size <= 1:
        return local_denoms.clamp_min(1.0)
    g = local_denoms.detach().to(dtype=torch.float32).clone()
    dist.all_reduce(g, op=dist.ReduceOp.SUM)
    return g.clamp_min(1.0) / float(world_size)


def _compute_occ_head_loss_elem(
    pred_occ_flat: torch.Tensor,
    vis_tgt: torch.Tensor,
    gt_iou: Optional[torch.Tensor],
    *,
    focal_gamma_pos: float,
    focal_gamma_neg: Optional[float],
    pos_weight: float,
    iou_alpha: float,
) -> torch.Tensor:
    """Per-(frame, obj) occlusion presence loss supporting legacy Focal-BCE, asymmetric gamma_neg, & RF-DETR IA-BCE/QFL."""
    if iou_alpha == 0.0 and focal_gamma_neg is None:
        bce_occ = F.binary_cross_entropy_with_logits(pred_occ_flat, vis_tgt, reduction="none")
        if focal_gamma_pos > 0.0:
            pt_occ = torch.exp(-bce_occ)
            focal_occ = ((1.0 - pt_occ) ** focal_gamma_pos) * bce_occ
        else:
            focal_occ = bce_occ
    else:
        g_pos = float(focal_gamma_pos)
        g_neg = g_pos if focal_gamma_neg is None else float(focal_gamma_neg)
        if iou_alpha > 0.0 and gt_iou is not None:
            q_tgt = vis_tgt * ((1.0 - iou_alpha) + iou_alpha * gt_iou.detach().clamp(0.0, 1.0))
        else:
            q_tgt = vis_tgt
        bce_occ = F.binary_cross_entropy_with_logits(pred_occ_flat, q_tgt, reduction="none")
        p_occ = torch.sigmoid(pred_occ_flat)
        gamma_eff = torch.where(
            vis_tgt > 0.5,
            torch.full_like(vis_tgt, g_pos),
            torch.full_like(vis_tgt, g_neg),
        )
        # Smooth C^inf |p - q|^gamma modulator (exact generalization of Focal Loss to continuous IA-BCE targets q in [0,1])
        diff_sq = (p_occ - q_tgt).square()
        mod = torch.where(
            gamma_eff > 0.0,
            (diff_sq + 1e-12).pow(0.5 * gamma_eff),
            torch.ones_like(p_occ),
        )
        focal_occ = mod * bce_occ

    if pos_weight != 1.0:
        pos_w = torch.where(
            vis_tgt > 0.5,
            torch.full_like(vis_tgt, pos_weight),
            torch.ones_like(vis_tgt),
        )
        focal_occ = focal_occ * pos_w
    return focal_occ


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
    need_raw_bin: bool = True,
    slot_mask_ignore: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute strictly leak-free per-object and per-pixel supervision masks.

    Guarantees:
    - Any object `k` on its own prompt frame (frame 0 OR mid-video entry `t > 0`) is excluded
      from `sup_obj`, so it contributes exact 0.0 gradient.
    - Official DAVIS void pixels (`target == 255`) AND pixels belonging to an object prompted
      on the current frame `t` (or excluded via `slot_mask_ignore`) are excluded via `ignore_pix`.
    - When `seen_before` (`[B, K]` bool, Wave-23 Chunk-Carry TBPTT) is supplied, objects
      prompted in an earlier chunk are already marked seen from `t = 0` of this chunk
      (still strictly excluded on any re-prompt frame via `~hp`).
    - When `slot_mask_ignore` (`[B, T, K]` bool, Wave-29 P4 unlocalized P0-5 `unknown_void_frames`)
      is supplied, masked `(b, t, k)` slots are excluded from `sup_obj` (exact 0.0 gradient and
      0.0 denominator contribution across ALL supervision heads) without affecting `seen_obj`
      memory tracking or co-present visible sibling slots `k' != k`.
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
    if slot_mask_ignore is not None:
        if tuple(slot_mask_ignore.shape) != (b, t, k):
            raise ValueError(
                f"Expected slot_mask_ignore shape {(b, t, k)}, got {tuple(slot_mask_ignore.shape)}"
            )
        smi = slot_mask_ignore.to(device=device, dtype=torch.bool) & vo[:, None, :]
        sup_obj = sup_obj & (~smi)
        excluded_now = hp | smi
    else:
        excluded_now = hp
    sup_frames = sup_obj.any(dim=-1)  # [B, T] (False on t == 0 unless seen_before is active)

    bt_mask = sup_frames.reshape(-1)  # [B*T]
    active_obj_flat = sup_obj.reshape(b * t, k)[bt_mask]      # [N_sup, K]
    prompted_now_flat = excluded_now.reshape(b * t, k)[bt_mask]  # [N_sup, K]
    n_sup = int(active_obj_flat.shape[0])

    if target_masks is not None:
        target_flat = target_masks.to(device=device, dtype=torch.long).reshape(b * t, h, w)[bt_mask]
        void_pix = target_flat == 255  # [N_sup, H, W]
        if n_sup > 0 and k > 0:
            if need_raw_bin:
                obj_indices = torch.arange(1, k + 1, device=device, dtype=torch.long).view(1, k, 1, 1)
                raw_bin = target_flat.unsqueeze(1) == obj_indices  # [N_sup, K, H, W]
                prompted_pix = (raw_bin & prompted_now_flat.unsqueeze(-1).unsqueeze(-1)).any(dim=1)
            else:
                raw_bin = torch.zeros((0, k, 0, 0), dtype=torch.bool, device=device)
                prompted_pix = torch.zeros_like(void_pix)
                for obj_j in range(k):
                    prompted_pix = prompted_pix | (
                        (target_flat == (obj_j + 1)) & prompted_now_flat[:, obj_j].view(n_sup, 1, 1)
                    )
        else:
            raw_bin = torch.zeros((n_sup, k, h, w), dtype=torch.bool, device=device)
            prompted_pix = torch.zeros_like(void_pix)
        ignore_pix = void_pix | prompted_pix
    else:
        target_flat = torch.zeros((n_sup, h, w), dtype=torch.long, device=device)
        raw_bin = torch.zeros((n_sup, k, h, w), dtype=torch.bool, device=device)
        ignore_pix = torch.zeros((n_sup, h, w), dtype=torch.bool, device=device)

    return seen_obj, sup_obj, bt_mask, active_obj_flat, target_flat, raw_bin, ignore_pix


class _ChunkedBootstrappedCEPerFrameFn(torch.autograd.Function):
    """Memory-optimal analytical chunked OHEM Bootstrapped Cross-Entropy in strict FP32.

    Streams `chunk_frames` frames at a time so `[N, C, H, W]` FP32 `logits_safe`, `log_softmax`,
    and `per_pixel` buffers are NEVER simultaneously retained for backward, while saving exact
    `topk_idx` for bit-identical tie breaking and exact `isfinite -> -1e4` zero-grad parity.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        logits: torch.Tensor,
        target: torch.Tensor,
        top_p: float,
        min_pixels: int,
        ignore_index: int,
        chunk_frames: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n, _c, h, w = logits.shape
        hw = h * w
        device = logits.device
        p = float(top_p)
        use_topk = p < 1.0
        k_top = max(min(int(round(hw * p)), hw), min(int(min_pixels), hw)) if use_topk else hw
        step_n = max(1, int(chunk_frames))

        ce_num = torch.empty((n,), device=device, dtype=torch.float32)
        ce_den = torch.empty((n,), device=device, dtype=torch.float32)
        idx_dtype = torch.int32 if hw < (1 << 31) else torch.int64
        topk_idx_all: Optional[torch.Tensor] = (
            torch.empty((n, k_top), device=device, dtype=idx_dtype) if use_topk else None
        )

        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
            for n0 in range(0, n, step_n):
                n1 = min(n0 + step_n, n)
                cn = n1 - n0
                lg = logits[n0:n1].float()
                tgt = target[n0:n1].long()
                lg_safe = torch.where(torch.isfinite(lg), lg, torch.full_like(lg, NEG_INF_LOGIT))
                per_pix = F.cross_entropy(lg_safe, tgt, ignore_index=ignore_index, reduction="none")
                valid_flat = (tgt != ignore_index).reshape(cn, hw).float()
                flat = per_pix.reshape(cn, hw)
                if use_topk:
                    topk_vals, topk_idx = torch.topk(flat, k=k_top, dim=1, sorted=False)
                    topk_valid = torch.gather(valid_flat, 1, topk_idx)
                    ce_num[n0:n1] = (topk_vals * topk_valid).sum(dim=1)
                    ce_den[n0:n1] = topk_valid.sum(dim=1)
                    assert topk_idx_all is not None
                    topk_idx_all[n0:n1] = topk_idx.to(dtype=idx_dtype)
                else:
                    ce_num[n0:n1] = (flat * valid_flat).sum(dim=1)
                    ce_den[n0:n1] = valid_flat.sum(dim=1)

        ctx.save_for_backward(logits, target, topk_idx_all)
        ctx.ignore_index = int(ignore_index)
        ctx.chunk_frames = step_n
        ctx.use_topk = use_topk
        ctx.mark_non_differentiable(ce_den)
        return ce_num, ce_den

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_ce_num: Optional[torch.Tensor],
        _grad_ce_den: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], None, None, None, None, None]:
        logits, target, topk_idx_all = ctx.saved_tensors
        if (not ctx.needs_input_grad[0]) or grad_ce_num is None:
            return None, None, None, None, None, None

        n, c, h, w = logits.shape
        hw = h * w
        device = logits.device
        ignore_index = int(ctx.ignore_index)
        step_n = int(ctx.chunk_frames)
        use_topk = bool(ctx.use_topk)

        grad_logits = torch.empty(logits.shape, device=device, dtype=logits.dtype)
        g_num_f = grad_ce_num.float()

        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
            for n0 in range(0, n, step_n):
                n1 = min(n0 + step_n, n)
                cn = n1 - n0
                lg = logits[n0:n1].float()
                tgt = target[n0:n1].long()
                finite_mask = torch.isfinite(lg)
                lg_safe = torch.where(finite_mask, lg, torch.full_like(lg, NEG_INF_LOGIT))
                probs = F.softmax(lg_safe, dim=1)  # [cn, C, H, W] FP32
                valid_bool = tgt != ignore_index
                valid_flat = valid_bool.reshape(cn, hw).float()

                if use_topk:
                    assert topk_idx_all is not None
                    idx = topk_idx_all[n0:n1].long()
                    v_sel = torch.gather(valid_flat, 1, idx)
                    w_pix = torch.zeros((cn, hw), device=device, dtype=torch.float32)
                    w_pix.scatter_add_(1, idx, v_sel)
                else:
                    w_pix = valid_flat

                w_pix = (w_pix * g_num_f[n0:n1].unsqueeze(1)).reshape(cn, 1, h, w)
                tgt_clamped = tgt.clamp(0, c - 1).unsqueeze(1)
                d_lg = probs * w_pix
                d_lg.scatter_add_(1, tgt_clamped, -w_pix)
                d_lg = torch.where(finite_mask, d_lg, torch.zeros_like(d_lg))
                grad_logits[n0:n1] = d_lg.to(dtype=logits.dtype)

        return grad_logits, None, None, None, None, None


class BootstrappedCrossEntropyLoss(nn.Module):
    """Online Hard Example Mining (top-p pixel) Cross-Entropy Loss in FP32."""

    def __init__(
        self,
        top_p: float = 0.15,
        min_pixels: int = 128,
        ignore_index: int = 255,
        chunk_frames: Optional[int] = None,
    ) -> None:
        super().__init__()
        if not (0.0 < top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        self.top_p = float(top_p)
        self.min_pixels = int(min_pixels)
        self.ignore_index = int(ignore_index)
        self.chunk_frames = chunk_frames

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        if logits.shape[0] == 0:
            return logits.float().sum() * 0.0
        cf = _resolve_loss_chunk_frames(self.chunk_frames)
        p = self.top_p if top_p is None else float(top_p)
        if cf > 0 and logits.ndim == 4 and logits.shape[2] * logits.shape[3] > 0:
            ce_num, ce_den = _ChunkedBootstrappedCEPerFrameFn.apply(
                logits, target, p, self.min_pixels, self.ignore_index, cf
            )
            return ce_num.sum() / ce_den.sum().clamp_min(1.0)

        logits_fp32 = logits.float()
        target_long = target.long()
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
        if logits.shape[0] == 0:
            z = logits.new_zeros((0,), dtype=torch.float32)
            return z, z
        cf = _resolve_loss_chunk_frames(self.chunk_frames)
        p = self.top_p if top_p is None else float(top_p)
        if cf > 0 and logits.ndim == 4 and logits.shape[2] * logits.shape[3] > 0:
            return _ChunkedBootstrappedCEPerFrameFn.apply(
                logits, target, p, self.min_pixels, self.ignore_index, cf
            )

        logits_fp32 = logits.float()
        target_long = target.long()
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
    "reentry_logits_16",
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


@torch.no_grad()
def _build_chunk_target_bin_and_ce(
    target_c: torch.Tensor,
    active_c: torch.Tensor,
    ignore_c: torch.Tensor,
    k: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build chunk-local `(target_bin_c [cn,K,H,W] FP32, target_ce_c [cn,H,W] int64, vp_c [cn,1,H,W] FP32)`."""
    device = target_c.device
    obj_ids = torch.arange(1, k + 1, device=device, dtype=torch.long).view(1, k, 1, 1)
    raw_bin_c = target_c.unsqueeze(1) == obj_ids
    target_bin_c = raw_bin_c.float().masked_fill((~active_c).unsqueeze(-1).unsqueeze(-1), 0.0)
    fg_any_c = target_bin_c.sum(dim=1) > 0.5
    target_ce_c = torch.where(fg_any_c, target_bin_c.argmax(dim=1) + 1, torch.zeros_like(target_c))
    target_ce_c = torch.where(ignore_c, torch.full_like(target_ce_c, 255), target_ce_c)
    vp_c = (~ignore_c).unsqueeze(1).float()
    return target_bin_c, target_ce_c, vp_c


@torch.no_grad()
def _compute_gt_stats_and_downsamples(
    target_flat: torch.Tensor,
    active_obj_flat: torch.Tensor,
    ignore_pix: torch.Tensor,
    k: int,
    chunk_frames: int,
    nearest_hw: Optional[Tuple[int, int]] = None,
    tiny_safe_hws: Sequence[Tuple[int, int]] = (),
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
]:
    """Compute `(valid_pix_count, fg_pix_count)` + downsampled GT masks chunk-by-chunk (0 full-res `target_bin`)."""
    n_sup, h, w = target_flat.shape
    device = target_flat.device
    step_n = max(1, int(chunk_frames))

    valid_pix_count = torch.empty((n_sup, 1), device=device, dtype=torch.float32)
    fg_pix_count = torch.empty((n_sup, k), device=device, dtype=torch.float32)

    nearest_bufs: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    if nearest_hw is not None:
        h8, w8 = int(nearest_hw[0]), int(nearest_hw[1])
        nearest_bufs = (
            torch.empty((n_sup, h8, w8), device=device, dtype=torch.long),
            torch.empty((n_sup, k, h8, w8), device=device, dtype=torch.float32),
            torch.empty((n_sup, 1, h8, w8), device=device, dtype=torch.bool),
        )

    unique_tiny_hws = tuple(dict.fromkeys((int(sh), int(sw)) for sh, sw in tiny_safe_hws))
    tiny_bufs: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for sh, sw in unique_tiny_hws:
        tiny_bufs[(sh, sw)] = (
            torch.empty((n_sup, sh, sw), device=device, dtype=torch.long),
            torch.empty((n_sup, k, sh, sw), device=device, dtype=torch.float32),
            torch.empty((n_sup, 1, sh, sw), device=device, dtype=torch.bool),
        )

    with torch.amp.autocast(device_type=device.type, enabled=False):
        for n0 in range(0, n_sup, step_n):
            n1 = min(n0 + step_n, n_sup)
            tb_c, tce_c, vp_c = _build_chunk_target_bin_and_ce(
                target_flat[n0:n1], active_obj_flat[n0:n1], ignore_pix[n0:n1], k
            )
            vpc_c = vp_c.sum(dim=(-2, -1))            # [cn, 1]
            fgc_c = (tb_c * vp_c).sum(dim=(-2, -1))   # [cn, K]
            valid_pix_count[n0:n1] = vpc_c
            fg_pix_count[n0:n1] = fgc_c

            if nearest_bufs is not None and nearest_hw is not None:
                h8, w8 = int(nearest_hw[0]), int(nearest_hw[1])
                tce_8 = F.interpolate(
                    tce_c.unsqueeze(1).float(), size=(h8, w8), mode="nearest"
                ).squeeze(1).long()
                tb_8 = F.interpolate(tb_c, size=(h8, w8), mode="nearest")
                vp_8 = (tce_8 != 255).unsqueeze(1)
                nearest_bufs[0][n0:n1] = tce_8
                nearest_bufs[1][n0:n1] = tb_8
                nearest_bufs[2][n0:n1] = vp_8

            if unique_tiny_hws:
                is_vis_c = active_obj_flat[n0:n1] & (vpc_c >= 1.0) & (fgc_c >= 0.5)
                for sh, sw in unique_tiny_hws:
                    tce_s, ybin_s, vp_s = _downsample_gt_tiny_safe(
                        target_bin=tb_c, vp_f=vp_c, is_vis_obj=is_vis_c, size_hw=(sh, sw)
                    )
                    tiny_bufs[(sh, sw)][0][n0:n1] = tce_s
                    tiny_bufs[(sh, sw)][1][n0:n1] = ybin_s
                    tiny_bufs[(sh, sw)][2][n0:n1] = vp_s

    return valid_pix_count, fg_pix_count, nearest_bufs, tiny_bufs


class _ChunkedHardVOSFullResFn(torch.autograd.Function):
    """Wave-26 Memory-Optimal Analytical Chunked Full-Res HardVOSLoss Core (strict FP32).

    Unifies all 6 full-resolution `(H, W)` pixel losses — Bootstrapped OHEM CE, Soft/Tversky Dice,
    Binary BCE, Empty-Frame Top-K Max-Logit, Morphological Boundary Band (BCE+Dice), and Pass-1
    Uncertainty-Weighted BCE — into a single frame-chunked forward and analytical backward pass.
    Eliminates all simultaneous `[N_sup, K/K+1, H, W]` FP32 autograd activation buffers (`-2.5..3.5 GiB`
    per GPU at `512p B=4` / `384p B=8`) while maintaining `< 1e-6` fwd+bwd parity with legacy.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        raw_obj_logits: torch.Tensor,
        raw_logits: Optional[torch.Tensor],
        bt_indices: torch.Tensor,
        target_flat: torch.Tensor,
        active_obj_flat: torch.Tensor,
        ignore_pix: torch.Tensor,
        valid_pix_count: torch.Tensor,
        fg_pix_count: torch.Tensor,
        vm: torch.Tensor,
        vm_w: torch.Tensor,
        obj_w: torch.Tensor,
        is_vis_obj: torch.Tensor,
        u1_c: Optional[torch.Tensor],
        ce_weight: float,
        dice_weight: float,
        bce_weight: float,
        top_p: float,
        min_pixels: int,
        tversky_beta: float,
        dice_smooth: float,
        hard_frame_mine_alpha: float,
        empty_max_logit_weight: float,
        empty_max_logit_margin: float,
        empty_topk_pixels: int,
        boundary_loss_weight: float,
        boundary_kernel: int,
        aux_pass1_unc_boost: float,
        chunk_frames: int,
        compute_gt_iou: bool,
        empty_softcap_tau: float,
        ohem_visible_only: bool,
        dice_visible_only: bool,
        ddp_sync_loss_denom: bool,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        b, t, k, h, w = raw_obj_logits.shape
        bt = b * t
        hw = h * w
        n_sup = int(bt_indices.shape[0])
        device = raw_obj_logits.device
        cdtype = torch.float64 if raw_obj_logits.dtype == torch.float64 else torch.float32
        step_n = max(1, int(chunk_frames))
        has_raw_logits = raw_logits is not None

        p_top = float(top_p)
        use_topk = p_top < 1.0
        k_top = max(min(int(round(hw * p_top)), hw), min(int(min_pixels), hw)) if use_topk else hw
        idx_dtype = torch.int32 if hw < (1 << 31) else torch.int64

        do_empty = float(empty_max_logit_weight) > 0.0
        k_emp = min(int(empty_topk_pixels), hw) if do_empty else 0
        do_boundary = float(boundary_loss_weight) > 0.0
        do_unc = (u1_c is not None) and (float(aux_pass1_unc_boost) > 0.0)
        do_iou = bool(compute_gt_iou)

        ce_num_f = torch.empty((n_sup,), device=device, dtype=cdtype)
        ce_den_f = torch.empty((n_sup,), device=device, dtype=cdtype)
        ce_topk_idx: Optional[torch.Tensor] = (
            torch.empty((n_sup, k_top), device=device, dtype=idx_dtype) if use_topk else None
        )

        dice_inter = torch.empty((n_sup, k), device=device, dtype=cdtype)
        dice_denom = torch.empty((n_sup, k), device=device, dtype=cdtype)
        bce_map = torch.empty((n_sup, k), device=device, dtype=cdtype)

        emp_idx: Optional[torch.Tensor] = (
            torch.empty((n_sup, k, k_emp), device=device, dtype=idx_dtype) if do_empty else None
        )
        frame_empty = torch.zeros((n_sup, k), device=device, dtype=cdtype) if do_empty else None

        bnd_inter = torch.zeros((n_sup, k), device=device, dtype=cdtype) if do_boundary else None
        bnd_denom = torch.zeros((n_sup, k), device=device, dtype=cdtype) if do_boundary else None
        bnd_pix_cnt = torch.zeros((n_sup, k), device=device, dtype=cdtype) if do_boundary else None
        obj_bnd_loss = torch.zeros((n_sup, k), device=device, dtype=cdtype) if do_boundary else None

        bce_unc_map = torch.zeros((n_sup, k), device=device, dtype=cdtype) if do_unc else None
        w_unc_den = torch.ones((n_sup, 1), device=device, dtype=cdtype) if do_unc else None

        gt_iou = torch.zeros((n_sup, k), device=device, dtype=torch.float32) if do_iou else torch.zeros(
            (0, k), device=device, dtype=torch.float32
        )

        w_p = 2.0 * (1.0 - float(tversky_beta))
        w_y = 2.0 * float(tversky_beta)
        smooth_f = float(dice_smooth)
        pad_b = int(boundary_kernel) // 2

        obj_bt = raw_obj_logits.reshape(bt, k, h, w)
        lg_bt = raw_logits.reshape(bt, k + 1, h, w) if raw_logits is not None else None
        obj_ids_1k = torch.arange(1, k + 1, device=device, dtype=torch.long).view(1, k, 1, 1)
        vpc_cd = valid_pix_count.to(dtype=cdtype)
        vm_cd = vm.to(dtype=cdtype)
        vm_w_cd = vm_w.to(dtype=cdtype)
        obj_w_cd = obj_w.to(dtype=cdtype)

        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
            for n0 in range(0, n_sup, step_n):
                n1 = min(n0 + step_n, n_sup)
                cn = n1 - n0
                idx_bt = bt_indices[n0:n1]
                act_c = active_obj_flat[n0:n1]
                act_4d = act_c.unsqueeze(-1).unsqueeze(-1)
                ign_c = ignore_pix[n0:n1]
                tb_c, tce_c, vp_c = _build_chunk_target_bin_and_ce(
                    target_flat[n0:n1].long(), act_c, ign_c, k
                )
                if cdtype != torch.float32:
                    tb_c = tb_c.to(dtype=cdtype)
                    vp_c = vp_c.to(dtype=cdtype)

                obj_raw_c = obj_bt.index_select(0, idx_bt).to(dtype=cdtype)
                if lg_bt is not None:
                    lg_raw_c = lg_bt.index_select(0, idx_bt).to(dtype=cdtype)
                    lg_fg_sup_c = torch.where(
                        act_4d, lg_raw_c[:, 1:], torch.full_like(lg_raw_c[:, 1:], NEG_INF_LOGIT)
                    )
                    lg_sup_c = torch.cat([lg_raw_c[:, :1], lg_fg_sup_c], dim=1)
                else:
                    lg_fg_sup_c = torch.where(
                        act_4d, obj_raw_c, torch.full_like(obj_raw_c, NEG_INF_LOGIT)
                    )
                    lg_sup_c = torch.cat([torch.zeros_like(obj_raw_c[:, :1]), lg_fg_sup_c], dim=1)

                lg_safe_c = torch.where(
                    torch.isfinite(lg_sup_c), lg_sup_c, torch.full_like(lg_sup_c, NEG_INF_LOGIT)
                )

                # 1. Bootstrapped CE on chunk
                per_pix = F.cross_entropy(lg_safe_c, tce_c, ignore_index=255, reduction="none")
                valid_ce_flat = (tce_c != 255).reshape(cn, hw).to(dtype=cdtype)
                flat_ce = per_pix.reshape(cn, hw)
                if use_topk:
                    topk_vals, topk_i = torch.topk(flat_ce, k=k_top, dim=1, sorted=False)
                    topk_valid = torch.gather(valid_ce_flat, 1, topk_i)
                    ce_num_f[n0:n1] = (topk_vals * topk_valid).sum(dim=1)
                    ce_den_f[n0:n1] = topk_valid.sum(dim=1)
                    assert ce_topk_idx is not None
                    ce_topk_idx[n0:n1] = topk_i.to(dtype=idx_dtype)
                else:
                    ce_num_f[n0:n1] = (flat_ce * valid_ce_flat).sum(dim=1)
                    ce_den_f[n0:n1] = valid_ce_flat.sum(dim=1)

                # 2. Soft Dice / Tversky-Dice on chunk
                probs_fg_c = F.softmax(lg_safe_c, dim=1)[:, 1:]
                p_v = probs_fg_c * vp_c
                y_v = tb_c * vp_c
                inter_c = (p_v * y_v).sum(dim=(-2, -1))
                if float(tversky_beta) == 0.5:
                    denom_c = p_v.sum(dim=(-2, -1)) + y_v.sum(dim=(-2, -1))
                else:
                    denom_c = w_p * p_v.sum(dim=(-2, -1)) + w_y * y_v.sum(dim=(-2, -1))
                dice_inter[n0:n1] = inter_c
                dice_denom[n0:n1] = denom_c

                # Optional detached GT IoU for pred_iou head (zero extra full-res pass!)
                if do_iou:
                    pred_cls = lg_safe_c.argmax(dim=1)
                    pred_bin_k = ((pred_cls.unsqueeze(1) == obj_ids_1k) & (~ign_c).unsqueeze(1)).float()
                    y_v_f = y_v.float()
                    inter_k = (pred_bin_k * y_v_f).sum(dim=(-2, -1))
                    union_k = (pred_bin_k + y_v_f - pred_bin_k * y_v_f).sum(dim=(-2, -1)).clamp_min(1.0)
                    gt_iou[n0:n1] = (inter_k / union_k).clamp(0.0, 1.0)

                # 3. Binary BCE on chunk
                obj_safe_c = obj_raw_c.clamp(-30.0, 30.0)
                bce_pix_c = F.binary_cross_entropy_with_logits(obj_safe_c, tb_c, reduction="none")
                vpc_c = vpc_cd[n0:n1].clamp_min(1.0)
                bce_map[n0:n1] = (bce_pix_c * vp_c).sum(dim=(-2, -1)) / vpc_c

                # 3b. Empty-Frame Top-K Max-Logit Calibration on chunk
                if do_empty:
                    assert emp_idx is not None and frame_empty is not None
                    emp_lg = torch.where(
                        (~ign_c).unsqueeze(1).expand_as(obj_safe_c),
                        obj_safe_c,
                        torch.full_like(obj_safe_c, NEG_INF_LOGIT),
                    ).reshape(cn, k, hw)
                    top_z, top_ei = torch.topk(emp_lg, k=k_emp, dim=-1, sorted=False)
                    emp_idx[n0:n1] = top_ei.to(dtype=idx_dtype)
                    s_pen = F.softplus(top_z + float(empty_max_logit_margin))
                    if float(empty_softcap_tau) > 0.0:
                        tau_f = float(empty_softcap_tau)
                        top_pen = tau_f * torch.tanh(s_pen / tau_f)
                    else:
                        top_pen = s_pen
                    k_eff_c = vpc_cd[n0:n1].clamp(min=1.0, max=float(k_emp))
                    frame_empty[n0:n1] = top_pen.sum(dim=-1) / k_eff_c

                # 3c. Morphological Boundary Band (BCE + Soft-Dice) on chunk
                if do_boundary:
                    assert (
                        bnd_inter is not None
                        and bnd_denom is not None
                        and bnd_pix_cnt is not None
                        and obj_bnd_loss is not None
                    )
                    tb_4d = tb_c.reshape(cn * k, 1, h, w)
                    dil = F.max_pool2d(tb_4d, kernel_size=int(boundary_kernel), stride=1, padding=pad_b)
                    ero = -F.max_pool2d(-tb_4d, kernel_size=int(boundary_kernel), stride=1, padding=pad_b)
                    band_v = (dil - ero).clamp(0.0, 1.0).reshape(cn, k, h, w) * vp_c
                    b_cnt = band_v.sum(dim=(-2, -1))
                    bce_band_c = (bce_pix_c * band_v).sum(dim=(-2, -1)) / b_cnt.clamp_min(1.0)
                    p_sig_c = torch.sigmoid(obj_safe_c)
                    ib_c = (p_sig_c * tb_c * band_v).sum(dim=(-2, -1))
                    db_c = (p_sig_c * band_v).sum(dim=(-2, -1)) + (tb_c * band_v).sum(dim=(-2, -1))
                    dice_band_c = 1.0 - (2.0 * ib_c + 1.0) / (db_c + 1.0)
                    bnd_pix_cnt[n0:n1] = b_cnt
                    bnd_inter[n0:n1] = ib_c
                    bnd_denom[n0:n1] = db_c
                    obj_bnd_loss[n0:n1] = 0.5 * (bce_band_c + dice_band_c)

                # 4b-unc. Pass-1 Uncertainty-Weighted BCE on chunk
                if do_unc:
                    assert u1_c is not None and bce_unc_map is not None and w_unc_den is not None
                    u1_sl = u1_c[n0:n1].to(dtype=cdtype)
                    if (u1_sl.shape[-2], u1_sl.shape[-1]) != (h, w):
                        u1_full_c = F.interpolate(
                            u1_sl, size=(h, w), mode="bilinear", align_corners=False
                        ).clamp(0.0, 1.0)
                    else:
                        u1_full_c = u1_sl
                    w_unc_c = (1.0 + float(aux_pass1_unc_boost) * u1_full_c) * vp_c
                    w_den_c = w_unc_c.sum(dim=(-2, -1)).clamp_min(1.0)
                    w_unc_den[n0:n1] = w_den_c
                    bce_unc_map[n0:n1] = (bce_pix_c * w_unc_c).sum(dim=(-2, -1)) / w_den_c

            # Final scalar reductions (strictly FP32 in prod, FP64 in gradcheck)
            dice_nk = 1.0 - (2.0 * dice_inter + smooth_f) / (dice_denom + smooth_f)
            vis_any_f = is_vis_obj.any(dim=1).to(dtype=cdtype)
            dice_vm_w = vm_w_cd * is_vis_obj.to(dtype=cdtype) if bool(dice_visible_only) else vm_w_cd
            if float(hard_frame_mine_alpha) > 0.0:
                ce_f = ce_num_f / ce_den_f.clamp_min(1.0)
                if bool(ohem_visible_only):
                    ce_f = ce_f * vis_any_f
                vm_f_sum = vm_w_cd.sum(dim=1).clamp_min(1.0)
                dice_f_sum = dice_vm_w.sum(dim=1).clamp_min(1.0)
                dice_f = (dice_nk * dice_vm_w).sum(dim=1) / dice_f_sum
                bce_f = (bce_map * vm_w_cd).sum(dim=1) / vm_f_sum
                loss_f = (
                    float(ce_weight) * ce_f
                    + float(dice_weight) * dice_f
                    + float(bce_weight) * bce_f
                )
                valid_f_flt = (
                    (vpc_cd.squeeze(1) >= 1.0) & (vm_cd.sum(dim=1) >= 0.5)
                ).to(dtype=cdtype)
                n_valid_f = valid_f_flt.sum()
                mean_loss = (loss_f * valid_f_flt).sum() / n_valid_f.clamp_min(1.0)
                active_mining = (n_valid_f >= 1.5) & (mean_loss > 1e-8)
                ratio = loss_f / mean_loss.clamp_min(1e-8)
                w_raw = (1.0 + float(hard_frame_mine_alpha) * (ratio - 1.0)).clamp(0.5, 2.5)
                w_frame = torch.where(active_mining, w_raw, torch.ones_like(w_raw)) * valid_f_flt
            else:
                w_frame = torch.ones((n_sup,), device=device, dtype=cdtype)

            w_ce_frame = w_frame * vis_any_f if bool(ohem_visible_only) else w_frame
            dice_wf = dice_vm_w * w_frame.unsqueeze(1)
            vm_wf = vm_w_cd * w_frame.unsqueeze(1)

            ce_raw_den = (ce_den_f * w_ce_frame).sum()
            dice_raw_den = dice_wf.sum()
            bce_raw_den = vm_wf.sum()
            vm_raw_den = vm_cd.sum()
            vm_w_raw_den = vm_w_cd.sum()

            den_floor = 1e-6 if bool(ddp_sync_loss_denom) else 1.0
            ce_total_den = ce_raw_den.clamp_min(den_floor)
            loss_ce = (ce_num_f * w_ce_frame).sum() / ce_total_den

            dice_wf_denom = dice_raw_den.clamp_min(den_floor)
            vm_wf_denom = bce_raw_den.clamp_min(den_floor)
            loss_dice = (dice_nk * dice_wf).sum() / dice_wf_denom
            loss_bce = (bce_map * vm_wf).sum() / vm_wf_denom

            vm_denom = vm_raw_den.clamp_min(den_floor)
            vm_w_denom = vm_w_raw_den.clamp_min(1.0)
            core_denoms = torch.stack([ce_raw_den, dice_raw_den, bce_raw_den, vm_raw_den, vm_w_raw_den]).detach().float()

            if do_empty:
                assert frame_empty is not None
                is_empty_obj = active_obj_flat & (fg_pix_count < 0.5) & (valid_pix_count >= 1.0)
                emp_w = is_empty_obj.to(dtype=cdtype)
                loss_empty = (frame_empty * emp_w).sum() / vm_denom
            else:
                emp_w = None
                loss_empty = torch.zeros((), device=device, dtype=cdtype)

            if do_boundary:
                assert bnd_pix_cnt is not None and obj_bnd_loss is not None
                is_vis_bnd = is_vis_obj & (bnd_pix_cnt >= 1.0)
                bnd_w = is_vis_bnd.to(dtype=cdtype) * obj_w_cd
                loss_boundary = (obj_bnd_loss * bnd_w).sum() / vm_w_denom
            else:
                bnd_w = None
                loss_boundary = torch.zeros((), device=device, dtype=cdtype)

            if do_unc:
                assert bce_unc_map is not None
                loss_unc_focus = (bce_unc_map * vm_w_cd).sum() / vm_w_denom
            else:
                loss_unc_focus = torch.zeros((), device=device, dtype=cdtype)

        target_save = (
            torch.where(
                (target_flat >= 1) & (target_flat <= k),
                target_flat,
                torch.zeros_like(target_flat),
            ).to(dtype=torch.uint8)
            if k <= 250
            else target_flat
        )

        ctx.save_for_backward(
            raw_obj_logits,
            raw_logits,
            bt_indices,
            target_save,
            active_obj_flat,
            ignore_pix,
            valid_pix_count,
            vm_w,
            vm_wf,
            dice_wf,
            w_ce_frame,
            ce_total_den,
            dice_wf_denom,
            vm_wf_denom,
            vm_denom,
            vm_w_denom,
            ce_topk_idx,
            dice_inter,
            dice_denom,
            emp_idx,
            emp_w,
            bnd_inter,
            bnd_denom,
            bnd_pix_cnt,
            bnd_w,
            u1_c,
            w_unc_den,
        )
        ctx.has_raw_logits = has_raw_logits
        ctx.use_topk = use_topk
        ctx.tversky_beta = float(tversky_beta)
        ctx.dice_smooth = smooth_f
        ctx.do_empty = do_empty
        ctx.empty_max_logit_margin = float(empty_max_logit_margin)
        ctx.empty_softcap_tau = float(empty_softcap_tau)
        ctx.k_emp = k_emp
        ctx.do_boundary = do_boundary
        ctx.boundary_kernel = int(boundary_kernel)
        ctx.do_unc = do_unc
        ctx.aux_pass1_unc_boost = float(aux_pass1_unc_boost)
        ctx.chunk_frames = step_n
        ctx.mark_non_differentiable(gt_iou, core_denoms)
        return loss_ce, loss_dice, loss_bce, loss_empty, loss_boundary, loss_unc_focus, gt_iou, core_denoms

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        g_ce: Optional[torch.Tensor],
        g_dice: Optional[torch.Tensor],
        g_bce: Optional[torch.Tensor],
        g_empty: Optional[torch.Tensor],
        g_boundary: Optional[torch.Tensor],
        g_unc_focus: Optional[torch.Tensor],
        _g_iou: Optional[torch.Tensor],
        _g_denoms: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], ...]:
        (
            raw_obj_logits,
            raw_logits,
            bt_indices,
            target_flat,
            active_obj_flat,
            ignore_pix,
            valid_pix_count,
            vm_w,
            vm_wf,
            dice_wf,
            w_ce_frame,
            ce_total_den,
            dice_wf_denom,
            vm_wf_denom,
            vm_denom,
            vm_w_denom,
            ce_topk_idx,
            dice_inter,
            dice_denom,
            emp_idx,
            emp_w,
            bnd_inter,
            bnd_denom,
            bnd_pix_cnt,
            bnd_w,
            u1_c,
            w_unc_den,
        ) = ctx.saved_tensors

        needs_obj = bool(ctx.needs_input_grad[0])
        needs_lg = bool(ctx.has_raw_logits and ctx.needs_input_grad[1])
        need_lg_path = needs_lg or ((not ctx.has_raw_logits) and needs_obj)

        n_none_tail = 31  # 33 total inputs minus (raw_obj_logits, raw_logits)
        if not (needs_obj or needs_lg):
            return (None, None) + (None,) * n_none_tail

        b, t, k, h, w = raw_obj_logits.shape
        bt = b * t
        hw = h * w
        n_sup = int(bt_indices.shape[0])
        device = raw_obj_logits.device
        cdtype = torch.float64 if raw_obj_logits.dtype == torch.float64 else torch.float32
        step_n = int(ctx.chunk_frames)

        # Allocate contiguous grad buffers so `.view(bt, ...)` is guaranteed zero-copy alias even
        # when 5D input logits have non-mergeable `(B, T)` strides (e.g. `[T,B,K,H,W].transpose(0,1)`).
        grad_obj: Optional[torch.Tensor] = (
            torch.zeros(raw_obj_logits.shape, device=device, dtype=raw_obj_logits.dtype)
            if needs_obj
            else None
        )
        grad_lg: Optional[torch.Tensor] = (
            torch.zeros(raw_logits.shape, device=device, dtype=raw_logits.dtype)
            if (needs_lg and raw_logits is not None)
            else None
        )

        do_ce_b = need_lg_path and (g_ce is not None)
        do_dice_b = need_lg_path and (g_dice is not None)
        do_bce_b = needs_obj and (g_bce is not None)
        do_empty_b = needs_obj and ctx.do_empty and (g_empty is not None)
        do_bnd_b = needs_obj and ctx.do_boundary and (g_boundary is not None)
        do_unc_b = needs_obj and ctx.do_unc and (g_unc_focus is not None)

        if not (do_ce_b or do_dice_b or do_bce_b or do_empty_b or do_bnd_b or do_unc_b):
            return (grad_obj, grad_lg) + (None,) * n_none_tail

        w_p = 2.0 * (1.0 - float(ctx.tversky_beta))
        smooth_f = float(ctx.dice_smooth)
        pad_b = int(ctx.boundary_kernel) // 2

        obj_bt = raw_obj_logits.reshape(bt, k, h, w)
        lg_bt = raw_logits.reshape(bt, k + 1, h, w) if raw_logits is not None else None
        grad_obj_bt = grad_obj.view(bt, k, h, w) if grad_obj is not None else None
        grad_lg_bt = grad_lg.view(bt, k + 1, h, w) if grad_lg is not None else None
        vpc_cd = valid_pix_count.to(dtype=cdtype)
        vm_w_cd = vm_w.to(dtype=cdtype)

        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
            g_ce_f = g_ce.to(dtype=cdtype) if g_ce is not None else None
            g_dice_f = g_dice.to(dtype=cdtype) if g_dice is not None else None
            g_bce_f = g_bce.to(dtype=cdtype) if g_bce is not None else None
            g_empty_f = g_empty.to(dtype=cdtype) if g_empty is not None else None
            g_bnd_f = g_boundary.to(dtype=cdtype) if g_boundary is not None else None
            g_unc_f = g_unc_focus.to(dtype=cdtype) if g_unc_focus is not None else None

            for n0 in range(0, n_sup, step_n):
                n1 = min(n0 + step_n, n_sup)
                cn = n1 - n0
                idx_bt = bt_indices[n0:n1]
                act_c = active_obj_flat[n0:n1]
                act_4d = act_c.unsqueeze(-1).unsqueeze(-1)
                ign_c = ignore_pix[n0:n1]
                tb_c, tce_c, vp_c = _build_chunk_target_bin_and_ce(
                    target_flat[n0:n1].long(), act_c, ign_c, k
                )
                if cdtype != torch.float32:
                    tb_c = tb_c.to(dtype=cdtype)
                    vp_c = vp_c.to(dtype=cdtype)
                obj_raw_c = obj_bt.index_select(0, idx_bt).to(dtype=cdtype)

                # --- Branch A: Softmax / Multi-Object Logits (CE + SoftDice) ---
                d_lg_from_obj: Optional[torch.Tensor] = None
                if do_ce_b or do_dice_b:
                    if lg_bt is not None:
                        lg_raw_c = lg_bt.index_select(0, idx_bt).to(dtype=cdtype)
                        lg_fg_sup_c = torch.where(
                            act_4d, lg_raw_c[:, 1:], torch.full_like(lg_raw_c[:, 1:], NEG_INF_LOGIT)
                        )
                        lg_sup_c = torch.cat([lg_raw_c[:, :1], lg_fg_sup_c], dim=1)
                    else:
                        lg_fg_sup_c = torch.where(
                            act_4d, obj_raw_c, torch.full_like(obj_raw_c, NEG_INF_LOGIT)
                        )
                        lg_sup_c = torch.cat([torch.zeros_like(obj_raw_c[:, :1]), lg_fg_sup_c], dim=1)

                    lg_fin_c = torch.isfinite(lg_sup_c)
                    lg_safe_c = torch.where(
                        lg_fin_c, lg_sup_c, torch.full_like(lg_sup_c, NEG_INF_LOGIT)
                    )
                    probs_c = F.softmax(lg_safe_c, dim=1)  # [cn, K+1, H, W]
                    d_lg_safe = torch.zeros_like(probs_c)

                    if do_ce_b:
                        assert g_ce_f is not None
                        valid_ce_flat = (tce_c != 255).reshape(cn, hw).to(dtype=cdtype)
                        if ctx.use_topk:
                            assert ce_topk_idx is not None
                            ti = ce_topk_idx[n0:n1].long()
                            v_sel = torch.gather(valid_ce_flat, 1, ti)
                            w_ce = torch.zeros((cn, hw), device=device, dtype=cdtype)
                            w_ce.scatter_add_(1, ti, v_sel)
                        else:
                            w_ce = valid_ce_flat
                        s_ce = g_ce_f * (w_ce_frame[n0:n1] / ce_total_den)
                        w_ce = (w_ce * s_ce.unsqueeze(1)).reshape(cn, 1, h, w)
                        d_ce = probs_c * w_ce
                        d_ce.scatter_add_(1, tce_c.clamp(0, k).unsqueeze(1), -w_ce)
                        d_lg_safe.add_(d_ce)

                    if do_dice_b:
                        assert g_dice_f is not None
                        s_dice = g_dice_f * (dice_wf[n0:n1] / dice_wf_denom)  # [cn, K]
                        inter_c = dice_inter[n0:n1]
                        denom_s = dice_denom[n0:n1] + smooth_f
                        a_y = (-2.0 * s_dice / denom_s).unsqueeze(-1).unsqueeze(-1)
                        a_p = (s_dice * w_p * (2.0 * inter_c + smooth_f) / (denom_s * denom_s)).unsqueeze(-1).unsqueeze(-1)
                        g_p_fg = vp_c * (a_y * tb_c + a_p)  # [cn, K, H, W]
                        probs_fg = probs_c[:, 1:]
                        dot = (probs_fg * g_p_fg).sum(dim=1, keepdim=True)
                        d_lg_safe[:, 0:1].addcmul_(probs_c[:, 0:1], dot, value=-1.0)
                        d_lg_safe[:, 1:].add_(probs_fg * (g_p_fg - dot))

                    lg_grad_mask = torch.cat([lg_fin_c[:, :1], act_4d & lg_fin_c[:, 1:]], dim=1)
                    d_lg_raw = torch.where(lg_grad_mask, d_lg_safe, torch.zeros_like(d_lg_safe))
                    if grad_lg_bt is not None:
                        grad_lg_bt.index_copy_(0, idx_bt, d_lg_raw.to(dtype=grad_lg_bt.dtype))
                    elif not ctx.has_raw_logits:
                        d_lg_from_obj = d_lg_raw[:, 1:]

                # --- Branch B: Binary Object Logits (BCE + Empty + Boundary + Pass1 Unc) ---
                if needs_obj:
                    assert grad_obj_bt is not None
                    d_obj_safe = torch.zeros(obj_raw_c.shape, device=device, dtype=cdtype)
                    obj_safe_c = obj_raw_c.clamp(-30.0, 30.0)
                    need_psig = do_bce_b or do_bnd_b or do_unc_b
                    p_sig_c = torch.sigmoid(obj_safe_c) if need_psig else None

                    if do_bce_b:
                        assert g_bce_f is not None and p_sig_c is not None
                        s_bce = (
                            g_bce_f
                            * (vm_wf[n0:n1] / vm_wf_denom)
                            / vpc_cd[n0:n1].clamp_min(1.0)
                        ).unsqueeze(-1).unsqueeze(-1)
                        d_obj_safe.add_((p_sig_c - tb_c) * vp_c * s_bce)

                    if do_unc_b:
                        assert g_unc_f is not None and p_sig_c is not None and u1_c is not None and w_unc_den is not None
                        u1_sl = u1_c[n0:n1].to(dtype=cdtype)
                        if (u1_sl.shape[-2], u1_sl.shape[-1]) != (h, w):
                            u1_full_c = F.interpolate(
                                u1_sl, size=(h, w), mode="bilinear", align_corners=False
                            ).clamp(0.0, 1.0)
                        else:
                            u1_full_c = u1_sl
                        w_unc_c = (1.0 + float(ctx.aux_pass1_unc_boost) * u1_full_c) * vp_c
                        s_unc = (
                            g_unc_f * (vm_w_cd[n0:n1] / vm_w_denom) / w_unc_den[n0:n1]
                        ).unsqueeze(-1).unsqueeze(-1)
                        d_obj_safe.add_((p_sig_c - tb_c) * w_unc_c * s_unc)

                    if do_bnd_b:
                        assert (
                            g_bnd_f is not None
                            and p_sig_c is not None
                            and bnd_inter is not None
                            and bnd_denom is not None
                            and bnd_pix_cnt is not None
                            and bnd_w is not None
                        )
                        tb_4d = tb_c.reshape(cn * k, 1, h, w)
                        dil = F.max_pool2d(tb_4d, kernel_size=int(ctx.boundary_kernel), stride=1, padding=pad_b)
                        ero = -F.max_pool2d(-tb_4d, kernel_size=int(ctx.boundary_kernel), stride=1, padding=pad_b)
                        band_v = (dil - ero).clamp(0.0, 1.0).reshape(cn, k, h, w) * vp_c
                        s_bnd = 0.5 * g_bnd_f * (bnd_w[n0:n1] / vm_w_denom)  # [cn, K]
                        s_bnd_bce = (s_bnd / bnd_pix_cnt[n0:n1].clamp_min(1.0)).unsqueeze(-1).unsqueeze(-1)
                        d_obj_safe.add_((p_sig_c - tb_c) * band_v * s_bnd_bce)
                        ib_c = bnd_inter[n0:n1]
                        db_s = bnd_denom[n0:n1] + 1.0
                        ab_y = (-2.0 * s_bnd / db_s).unsqueeze(-1).unsqueeze(-1)
                        ab_p = (s_bnd * (2.0 * ib_c + 1.0) / (db_s * db_s)).unsqueeze(-1).unsqueeze(-1)
                        d_p_sig = band_v * (ab_y * tb_c + ab_p)
                        d_obj_safe.add_(d_p_sig * p_sig_c * (1.0 - p_sig_c))

                    if do_empty_b:
                        assert g_empty_f is not None and emp_idx is not None and emp_w is not None
                        ei = emp_idx[n0:n1].long()  # [cn, K, k_emp]
                        top_z = obj_safe_c.reshape(cn, k, hw).gather(2, ei)
                        v_sel_e = (~ign_c).reshape(cn, 1, hw).expand(cn, k, hw).gather(2, ei).to(dtype=cdtype)
                        k_eff_c = vpc_cd[n0:n1].clamp(min=1.0, max=float(ctx.k_emp))
                        s_emp = (g_empty_f * (emp_w[n0:n1] / vm_denom) / k_eff_c).unsqueeze(-1)
                        z_plus_m = top_z + float(ctx.empty_max_logit_margin)
                        sig_z = torch.sigmoid(z_plus_m)
                        if float(ctx.empty_softcap_tau) > 0.0:
                            tau_f = float(ctx.empty_softcap_tau)
                            u_cap = torch.tanh(F.softplus(z_plus_m) / tau_f)
                            d_pen = (1.0 - u_cap * u_cap) * sig_z
                        else:
                            d_pen = sig_z
                        g_top = d_pen * v_sel_e * s_emp
                        d_obj_safe.view(cn, k, hw).scatter_add_(2, ei, g_top)

                    # Exact PyTorch clamp(-30, 30) backward boundary: strict (-30 < x < 30)
                    in_clamp = (obj_raw_c > -30.0) & (obj_raw_c < 30.0)
                    d_obj_raw = torch.where(in_clamp, d_obj_safe, torch.zeros_like(d_obj_safe))
                    if d_lg_from_obj is not None:
                        d_obj_raw = d_obj_raw + d_lg_from_obj
                    grad_obj_bt.index_copy_(0, idx_bt, d_obj_raw.to(dtype=grad_obj_bt.dtype))

        return (grad_obj, grad_lg) + (None,) * n_none_tail


class _ChunkedBoundaryFocalTverskyFn(torch.autograd.Function):
    """Wave-29 P3 chunked analytical autograd op for morphological boundary-band BCE + Focal-Tversky.

    Eliminates full-res `[N_sup, K, H, W]` autograd graph storage (matching `_ChunkedHardVOSFullResFn`
    VRAM savings) while supporting asymmetric boundary Tversky beta in `(0, 1)` and focal gamma > 0,
    with FP32 production compute and native FP64 precision when given FP64 inputs for `gradcheck`.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        raw_obj_logits: torch.Tensor,
        bt_indices: torch.Tensor,
        target_flat: torch.Tensor,
        active_obj_flat: torch.Tensor,
        ignore_pix: torch.Tensor,
        vm_w: torch.Tensor,
        obj_w: torch.Tensor,
        is_vis_obj: torch.Tensor,
        boundary_kernel: int,
        boundary_tversky_beta: float,
        boundary_focal_gamma: float,
        chunk_frames: int,
    ) -> torch.Tensor:
        b, t, k, h, w = raw_obj_logits.shape
        bt = b * t
        n_sup = int(bt_indices.shape[0])
        device = raw_obj_logits.device
        cdtype = torch.float64 if raw_obj_logits.dtype == torch.float64 else torch.float32
        step_n = max(1, int(chunk_frames))
        pad_b = int(boundary_kernel) // 2
        beta_b = float(boundary_tversky_beta)
        gamma_ft = float(boundary_focal_gamma)
        w_p = 2.0 * (1.0 - beta_b)
        w_y = 2.0 * beta_b

        bnd_inter = torch.zeros((n_sup, k), device=device, dtype=cdtype)
        bnd_denom = torch.zeros((n_sup, k), device=device, dtype=cdtype)
        bnd_pix_cnt = torch.zeros((n_sup, k), device=device, dtype=cdtype)
        obj_bnd_loss = torch.zeros((n_sup, k), device=device, dtype=cdtype)

        obj_bt = raw_obj_logits.reshape(bt, k, h, w)
        vm_w_cd = vm_w.to(dtype=cdtype)
        obj_w_cd = obj_w.to(dtype=cdtype)

        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
            for n0 in range(0, n_sup, step_n):
                n1 = min(n0 + step_n, n_sup)
                cn = n1 - n0
                idx_bt = bt_indices[n0:n1]
                act_c = active_obj_flat[n0:n1]
                ign_c = ignore_pix[n0:n1]
                tb_c, _, vp_c = _build_chunk_target_bin_and_ce(
                    target_flat[n0:n1].long(), act_c, ign_c, k
                )
                if cdtype != torch.float32:
                    tb_c = tb_c.to(dtype=cdtype)
                    vp_c = vp_c.to(dtype=cdtype)

                obj_safe_c = obj_bt.index_select(0, idx_bt).to(dtype=cdtype).clamp(-30.0, 30.0)
                bce_pix_c = F.binary_cross_entropy_with_logits(obj_safe_c, tb_c, reduction="none")

                tb_4d = tb_c.reshape(cn * k, 1, h, w)
                dil = F.max_pool2d(tb_4d, kernel_size=int(boundary_kernel), stride=1, padding=pad_b)
                ero = -F.max_pool2d(-tb_4d, kernel_size=int(boundary_kernel), stride=1, padding=pad_b)
                band_v = (dil - ero).clamp(0.0, 1.0).reshape(cn, k, h, w) * vp_c
                b_cnt = band_v.sum(dim=(-2, -1))
                bce_band_c = (bce_pix_c * band_v).sum(dim=(-2, -1)) / b_cnt.clamp_min(1.0)

                p_sig_c = torch.sigmoid(obj_safe_c)
                ib_c = (p_sig_c * tb_c * band_v).sum(dim=(-2, -1))
                db_c = w_p * (p_sig_c * band_v).sum(dim=(-2, -1)) + w_y * (tb_c * band_v).sum(dim=(-2, -1))
                t_idx = (2.0 * ib_c + 1.0) / (db_c + 1.0)
                if gamma_ft == 1.0:
                    ft_band_c = 1.0 - t_idx
                else:
                    ft_band_c = (1.0 - t_idx).clamp_min(1e-7).pow(gamma_ft)

                bnd_pix_cnt[n0:n1] = b_cnt
                bnd_inter[n0:n1] = ib_c
                bnd_denom[n0:n1] = db_c
                obj_bnd_loss[n0:n1] = 0.5 * (bce_band_c + ft_band_c)

            vm_w_denom = vm_w_cd.sum().clamp_min(1.0)
            is_vis_bnd = is_vis_obj & (bnd_pix_cnt >= 1.0)
            bnd_w = is_vis_bnd.to(dtype=cdtype) * obj_w_cd
            loss_boundary = (obj_bnd_loss * bnd_w).sum() / vm_w_denom

        target_save = (
            torch.where(
                (target_flat >= 1) & (target_flat <= k),
                target_flat,
                torch.zeros_like(target_flat),
            ).to(dtype=torch.uint8)
            if k <= 250
            else target_flat
        )
        ctx.save_for_backward(
            raw_obj_logits,
            bt_indices,
            target_save,
            active_obj_flat,
            ignore_pix,
            vm_w_denom,
            bnd_inter,
            bnd_denom,
            bnd_pix_cnt,
            bnd_w,
        )
        ctx.boundary_kernel = int(boundary_kernel)
        ctx.boundary_tversky_beta = beta_b
        ctx.boundary_focal_gamma = gamma_ft
        ctx.chunk_frames = step_n
        return loss_boundary

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        g_boundary: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], ...]:
        (
            raw_obj_logits,
            bt_indices,
            target_flat,
            active_obj_flat,
            ignore_pix,
            vm_w_denom,
            bnd_inter,
            bnd_denom,
            bnd_pix_cnt,
            bnd_w,
        ) = ctx.saved_tensors

        n_none_tail = 11  # 12 total inputs minus raw_obj_logits
        if (not bool(ctx.needs_input_grad[0])) or (g_boundary is None):
            return (None,) + (None,) * n_none_tail

        b, t, k, h, w = raw_obj_logits.shape
        bt = b * t
        n_sup = int(bt_indices.shape[0])
        device = raw_obj_logits.device
        cdtype = torch.float64 if raw_obj_logits.dtype == torch.float64 else torch.float32
        step_n = int(ctx.chunk_frames)
        pad_b = int(ctx.boundary_kernel) // 2
        w_p = 2.0 * (1.0 - float(ctx.boundary_tversky_beta))
        gamma_ft = float(ctx.boundary_focal_gamma)

        grad_obj = torch.zeros(raw_obj_logits.shape, device=device, dtype=raw_obj_logits.dtype)
        obj_bt = raw_obj_logits.reshape(bt, k, h, w)
        grad_obj_bt = grad_obj.view(bt, k, h, w)

        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
            g_bnd_f = g_boundary.to(dtype=cdtype)
            for n0 in range(0, n_sup, step_n):
                n1 = min(n0 + step_n, n_sup)
                cn = n1 - n0
                idx_bt = bt_indices[n0:n1]
                act_c = active_obj_flat[n0:n1]
                ign_c = ignore_pix[n0:n1]
                tb_c, _, vp_c = _build_chunk_target_bin_and_ce(
                    target_flat[n0:n1].long(), act_c, ign_c, k
                )
                if cdtype != torch.float32:
                    tb_c = tb_c.to(dtype=cdtype)
                    vp_c = vp_c.to(dtype=cdtype)

                obj_raw_c = obj_bt.index_select(0, idx_bt).to(dtype=cdtype)
                obj_safe_c = obj_raw_c.clamp(-30.0, 30.0)
                p_sig_c = torch.sigmoid(obj_safe_c)

                tb_4d = tb_c.reshape(cn * k, 1, h, w)
                dil = F.max_pool2d(tb_4d, kernel_size=int(ctx.boundary_kernel), stride=1, padding=pad_b)
                ero = -F.max_pool2d(-tb_4d, kernel_size=int(ctx.boundary_kernel), stride=1, padding=pad_b)
                band_v = (dil - ero).clamp(0.0, 1.0).reshape(cn, k, h, w) * vp_c

                s_bnd = 0.5 * g_bnd_f * (bnd_w[n0:n1] / vm_w_denom)  # [cn, K]
                s_bnd_bce = (s_bnd / bnd_pix_cnt[n0:n1].clamp_min(1.0)).unsqueeze(-1).unsqueeze(-1)
                d_obj_safe = (p_sig_c - tb_c) * band_v * s_bnd_bce

                ib_c = bnd_inter[n0:n1]
                db_s = bnd_denom[n0:n1] + 1.0
                if gamma_ft == 1.0:
                    s_t = s_bnd
                else:
                    t_err = 1.0 - (2.0 * ib_c + 1.0) / db_s
                    t_active = (t_err > 1e-7).to(dtype=cdtype)
                    s_t = s_bnd * gamma_ft * t_err.clamp_min(1e-7).pow(gamma_ft - 1.0) * t_active

                ab_y = (-2.0 * s_t / db_s).unsqueeze(-1).unsqueeze(-1)
                ab_p = (s_t * w_p * (2.0 * ib_c + 1.0) / (db_s * db_s)).unsqueeze(-1).unsqueeze(-1)
                d_p_sig = band_v * (ab_y * tb_c + ab_p)
                d_obj_safe = d_obj_safe + d_p_sig * p_sig_c * (1.0 - p_sig_c)

                in_clamp = (obj_raw_c > -30.0) & (obj_raw_c < 30.0)
                d_obj_raw = torch.where(in_clamp, d_obj_safe, torch.zeros_like(d_obj_safe))
                grad_obj_bt.index_copy_(0, idx_bt, d_obj_raw.to(dtype=grad_obj_bt.dtype))

        return (grad_obj,) + (None,) * n_none_tail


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
        boundary_tversky_beta: float = 0.5,
        boundary_focal_gamma: float = 1.0,
        tiny_obj_loss_boost: float = 1.0,
        tiny_obj_area_thresh: float = 0.025,
        aux_pass1_weight: float = 0.0,
        aux_pass1_unc_boost: float = 2.0,
        iou_head_weight: float = 0.0,
        iou_head_beta: float = 0.1,
        occ_head_weight: float = 0.0,
        occ_head_focal_gamma: float = 2.0,
        occ_head_pos_weight: float = 1.0,
        occ_head_focal_gamma_neg: Optional[float] = None,
        occ_iou_alpha: float = 0.0,
        empty_softcap_tau: float = 0.0,
        ohem_visible_only: bool = False,
        dice_visible_only: bool = False,
        ddp_sync_loss_denom: bool = False,
        distractor_margin_weight: float = 0.0,
        distractor_margin: float = 0.25,
        distractor_topk: int = 32,
        multimask_oracle_weight: float = 0.0,
        multimask_iou_weight: float = 0.5,
        multimask_iou_beta: float = 0.1,
        hard_frame_mine_alpha: float = 0.0,
        tversky_beta: float = 0.5,
        reentry_aux_weight: float = 0.0,
        chunk_frames: Optional[int] = None,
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
        if not math.isfinite(float(boundary_tversky_beta)) or not (0.0 < float(boundary_tversky_beta) < 1.0):
            raise ValueError(
                f"boundary_tversky_beta must be finite and in (0, 1), got {boundary_tversky_beta}"
            )
        if not math.isfinite(float(boundary_focal_gamma)) or float(boundary_focal_gamma) <= 0.0:
            raise ValueError(
                f"boundary_focal_gamma must be finite and > 0.0, got {boundary_focal_gamma}"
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
        if (not math.isfinite(float(occ_head_pos_weight))) or float(occ_head_pos_weight) <= 0.0:
            raise ValueError(
                f"occ_head_pos_weight must be finite and > 0.0, got {occ_head_pos_weight}"
            )
        if occ_head_focal_gamma_neg is not None and (
            (not math.isfinite(float(occ_head_focal_gamma_neg))) or float(occ_head_focal_gamma_neg) < 0.0
        ):
            raise ValueError(
                f"occ_head_focal_gamma_neg must be None or finite >= 0.0, got {occ_head_focal_gamma_neg}"
            )
        if (not math.isfinite(float(occ_iou_alpha))) or not (0.0 <= float(occ_iou_alpha) <= 1.0):
            raise ValueError(f"occ_iou_alpha must be finite in [0.0, 1.0], got {occ_iou_alpha}")
        if (not math.isfinite(float(empty_softcap_tau))) or float(empty_softcap_tau) < 0.0:
            raise ValueError(f"empty_softcap_tau must be finite >= 0.0, got {empty_softcap_tau}")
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
        if not math.isfinite(float(reentry_aux_weight)) or float(reentry_aux_weight) < 0.0:
            raise ValueError(
                f"reentry_aux_weight must be finite and >= 0.0, got {reentry_aux_weight}"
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
        self.boundary_tversky_beta = float(boundary_tversky_beta)
        self.boundary_focal_gamma = float(boundary_focal_gamma)
        self._use_focal_tversky_bnd = (
            abs(self.boundary_tversky_beta - 0.5) > 1e-9
            or abs(self.boundary_focal_gamma - 1.0) > 1e-9
        )
        self.tiny_obj_loss_boost = float(tiny_obj_loss_boost)
        self.tiny_obj_area_thresh = float(tiny_obj_area_thresh)
        self.aux_pass1_weight = float(aux_pass1_weight)
        self.aux_pass1_unc_boost = float(aux_pass1_unc_boost)
        self.iou_head_weight = float(iou_head_weight)
        self.iou_head_beta = float(iou_head_beta)
        self.occ_head_weight = float(occ_head_weight)
        self.occ_head_focal_gamma = float(occ_head_focal_gamma)
        self.occ_head_pos_weight = float(occ_head_pos_weight)
        self.occ_head_focal_gamma_neg = (
            None if occ_head_focal_gamma_neg is None else float(occ_head_focal_gamma_neg)
        )
        self.occ_iou_alpha = float(occ_iou_alpha)
        self.empty_softcap_tau = float(empty_softcap_tau)
        self.ohem_visible_only = bool(ohem_visible_only)
        self.dice_visible_only = bool(dice_visible_only)
        self.ddp_sync_loss_denom = bool(ddp_sync_loss_denom)
        self.distractor_margin_weight = float(distractor_margin_weight)
        self.distractor_margin = float(distractor_margin)
        self.distractor_topk = int(distractor_topk)
        self.multimask_oracle_weight = float(multimask_oracle_weight)
        self.multimask_iou_weight = float(multimask_iou_weight)
        self.multimask_iou_beta = float(multimask_iou_beta)
        self.hard_frame_mine_alpha = float(hard_frame_mine_alpha)
        self.tversky_beta = float(tversky_beta)
        self.reentry_aux_weight = float(reentry_aux_weight)
        self.chunk_frames = chunk_frames

        self.ce_loss = BootstrappedCrossEntropyLoss(
            top_p=bootstrapped_top_p, chunk_frames=chunk_frames
        )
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

    def _forward_chunked(
        self,
        outputs: Mapping[str, torch.Tensor],
        target_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        step: int,
        progress: Optional[float],
        seen_before: Optional[torch.Tensor],
        chunk_frames: int,
        occ_uncertain: Optional[torch.Tensor] = None,
        slot_mask_ignore: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        raw_obj = outputs["obj_logits"]  # [B, T, K, H, W] (kept in original dtype; zero upfront FP32 copy!)
        b, t, k, h, w = raw_obj.shape
        device = raw_obj.device
        if occ_uncertain is not None and tuple(occ_uncertain.shape) != (b, t, k):
            raise ValueError(
                f"Expected occ_uncertain shape {(b, t, k)}, got {tuple(occ_uncertain.shape)}"
            )

        seen_obj, _sup_obj, bt_mask, active_obj_flat, target_flat, _raw_bin, ignore_pix = (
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
                need_raw_bin=False,
                slot_mask_ignore=slot_mask_ignore,
            )
        )

        raw_logits: Optional[torch.Tensor] = outputs.get("logits")
        kp1 = k + 1
        top_p = self.current_top_p(step=step, progress=progress)

        n_sup = int(active_obj_flat.shape[0])
        if n_sup == 0 or k == 0:
            if self.ddp_sync_loss_denom:
                _sync_ddp_denoms(torch.zeros((8,), device=device, dtype=torch.float32))
            zero = raw_obj.float().sum() * 0.0
            if raw_logits is not None and raw_logits.requires_grad:
                zero = zero + raw_logits.float().sum() * 0.0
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
                "loss_reentry_aux": zero.detach(),
                "top_p": torch.tensor(top_p, device=device),
            }

        bt_indices = bt_mask.nonzero(as_tuple=False).squeeze(1)

        # Collect any low-res auxiliary/head target sizes so we compute all GT stats + downsamples
        # in one chunked pass without EVER allocating full-res [N_sup, K, H, W] FP32 `target_bin`!
        aux_logits_raw = outputs.get("aux_logits_8") if self.aux_weight > 0.0 else None
        nearest_hw: Optional[Tuple[int, int]] = None
        if aux_logits_raw is not None:
            nearest_hw = (int(aux_logits_raw.shape[-2]), int(aux_logits_raw.shape[-1]))

        tiny_safe_hws: list[Tuple[int, int]] = []
        p1_key: Optional[str] = None
        p1_raw: Optional[torch.Tensor] = None
        unc_raw: Optional[torch.Tensor] = None
        if self.aux_pass1_weight > 0.0:
            p1_key, p1_raw = _extract_pass1_logits(outputs)
            if p1_raw is not None:
                hc, wc = int(p1_raw.shape[-2]), int(p1_raw.shape[-1])
                tiny_safe_hws.append((hc, wc))
                unc_raw = outputs.get("unc_logits")
                if unc_raw is not None:
                    hu, wu = int(unc_raw.shape[-2]), int(unc_raw.shape[-1])
                    if (hu, wu) != (hc, wc):
                        tiny_safe_hws.append((hu, wu))

        disc_raw: Optional[torch.Tensor] = None
        disc_used_opt = False
        if self.distractor_margin_weight > 0.0:
            disc_raw = outputs.get("disc_s16_feats")
            if disc_raw is not None:
                disc_used_opt = True
            else:
                disc_raw = outputs.get("feat_16")
            if disc_raw is not None:
                if disc_raw.ndim != 5 or disc_raw.shape[:2] != (b, t):
                    raise ValueError(
                        f"Expected 5D [B, T, D, H16, W16] disc_s16_feats/feat_16 matching {(b, t)}, "
                        f"got {tuple(disc_raw.shape)}"
                    )
                tiny_safe_hws.append((int(disc_raw.shape[-2]), int(disc_raw.shape[-1])))

        mm_logits_raw: Optional[torch.Tensor] = None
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
                tiny_safe_hws.append((int(mm_logits_raw.shape[-2]), int(mm_logits_raw.shape[-1])))

        reentry_raw: Optional[torch.Tensor] = None
        if self.reentry_aux_weight > 0.0:
            reentry_raw = outputs.get("reentry_logits_16")
            if reentry_raw is not None:
                if reentry_raw.ndim != 5 or reentry_raw.shape[:3] != (b, t, k):
                    raise ValueError(
                        f"Expected 5D reentry_logits_16 [B, T, K, H16, W16] matching {(b, t, k)}, "
                        f"got {tuple(reentry_raw.shape)}"
                    )
                tiny_safe_hws.append((int(reentry_raw.shape[-2]), int(reentry_raw.shape[-1])))

        valid_pix_count, fg_pix_count, nearest_bufs, tiny_bufs = _compute_gt_stats_and_downsamples(
            target_flat=target_flat,
            active_obj_flat=active_obj_flat,
            ignore_pix=ignore_pix,
            k=k,
            chunk_frames=chunk_frames,
            nearest_hw=nearest_hw,
            tiny_safe_hws=tiny_safe_hws,
        )

        has_valid_pix = valid_pix_count >= 1.0  # [N_sup, 1]
        active_obj_valid = active_obj_flat & has_valid_pix  # [N_sup, K]
        vm = active_obj_valid.float()
        is_vis_obj = active_obj_valid & (fg_pix_count >= 0.5)
        if self.tiny_obj_loss_boost > 1.0:
            area_frac = fg_pix_count / valid_pix_count.clamp_min(1.0)
            raw_boost = torch.sqrt(self.tiny_obj_area_thresh / area_frac.clamp_min(1e-6))
            boost = raw_boost.clamp(min=1.0, max=self.tiny_obj_loss_boost)
            obj_w = torch.where(is_vis_obj, boost, torch.ones_like(boost))
            vm_w = vm * obj_w
            dice_valid_mask: torch.Tensor = (vm_w * is_vis_obj.float()) if self.dice_visible_only else vm_w
        else:
            obj_w = torch.ones_like(vm)
            vm_w = vm
            dice_valid_mask = is_vis_obj if self.dice_visible_only else active_obj_valid

        fg_sup_mask = active_obj_flat.unsqueeze(-1).unsqueeze(-1)
        used_opt_keys: set[str] = set()
        zero_scalar = torch.zeros((), device=device, dtype=torch.float32)

        # Compute Pass-1 coarse + optional detached u1_c BEFORE full-res core so `loss_unc_focus`
        # folds directly into the single chunked full-res pass with 0 full-res `bce_pix`/`w_unc_pix`!
        loss_p1_coarse = zero_scalar
        loss_unc = zero_scalar
        u1_c: Optional[torch.Tensor] = None
        if self.aux_pass1_weight > 0.0 and p1_raw is not None:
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
            p1_flat = p1_mc.reshape(b * t, kp1, hc, wc).index_select(0, bt_indices)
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
            target_ce_c, y_bin_c, vp_c = tiny_bufs[(hc, wc)]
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
                    p1_probs = F.softmax(p1_safe.detach(), dim=1)
                    if kp1 >= 2:
                        top2 = torch.topk(p1_probs, k=2, dim=1, sorted=True).values
                        u1_c = (1.0 - (top2[:, 0:1] - top2[:, 1:2]).abs()).clamp(0.0, 1.0)
                    else:
                        u1_c = torch.zeros((n_sup, 1, hc, wc), dtype=torch.float32, device=device)

            if unc_raw is not None:
                used_opt_keys.add("unc_logits")
                unc_f = unc_raw.float()
                _, _, unc_c, hu, wu = unc_f.shape
                unc_flat = unc_f.reshape(b * t, unc_c, hu, wu).index_select(0, bt_indices).clamp(-30.0, 30.0)
                with torch.no_grad():
                    if (hc, wc) != (hu, wu):
                        p1_u = F.interpolate(
                            p1_safe.detach(), size=(hu, wu), mode="bilinear", align_corners=False
                        )
                        tce_u, ybin_u, vp_u = tiny_bufs[(hu, wu)]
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
                        vis_gate = is_vis_obj.any(dim=1).float().view(-1, 1)
                        u_denom = has_valid_pix.float().sum().clamp_min(1.0)
                    elif unc_c == k:
                        err_tgt = (((p1_u[:, 1:] > 0.0).float() != ybin_u) & vp_u).float()
                        yb_flat = ybin_u.reshape(n_sup * k, 1, hu, wu)
                        dil_u = F.max_pool2d(yb_flat, kernel_size=3, stride=1, padding=1)
                        ero_u = -F.max_pool2d(-yb_flat, kernel_size=3, stride=1, padding=1)
                        w_u = (1.0 + 2.0 * (dil_u - ero_u).clamp(0.0, 1.0).reshape(n_sup, k, hu, wu)) * vp_u.float()
                        vis_gate = is_vis_obj.float()
                        u_denom = vm.sum().clamp_min(1.0)
                    else:
                        raise ValueError(
                            f"Expected unc_logits channel dim 1 or {k}, got shape={tuple(unc_f.shape)}"
                        )
                bce_u = F.binary_cross_entropy_with_logits(unc_flat, err_tgt, reduction="none")
                pt_u = torch.exp(-bce_u)
                alpha_u = torch.where(err_tgt > 0.5, torch.full_like(bce_u, 0.75), torch.full_like(bce_u, 0.25))
                focal_u = alpha_u * ((1.0 - pt_u) ** 2.0) * bce_u
                frame_u = (focal_u * w_u).sum(dim=(-2, -1)) / w_u.sum(dim=(-2, -1)).clamp_min(1.0)
                loss_unc = (frame_u * vis_gate).sum() / u_denom

        # Unified chunked full-res (H, W) loss core (CE + SoftDice + BCE + Empty + Boundary + Pass1Unc)
        pred_iou_raw = outputs.get("pred_iou") if self.iou_head_weight > 0.0 else None
        need_occ_iou = (
            self.occ_head_weight > 0.0
            and self.occ_iou_alpha > 0.0
            and outputs.get("pred_occ") is not None
        )
        compute_gt_iou = (pred_iou_raw is not None) or need_occ_iou
        loss_ce, loss_dice, loss_bce, loss_empty, loss_boundary, loss_unc_focus, gt_iou, core_denoms = (
            _ChunkedHardVOSFullResFn.apply(
                raw_obj,
                raw_logits,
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
                u1_c,
                self.ce_weight,
                self.dice_weight,
                self.bce_weight,
                top_p,
                self.ce_loss.min_pixels,
                self.tversky_beta,
                self.dice_loss.smooth,
                self.hard_frame_mine_alpha,
                self.empty_max_logit_weight,
                self.empty_max_logit_margin,
                self.empty_topk_pixels,
                0.0 if self._use_focal_tversky_bnd else self.boundary_loss_weight,
                self.boundary_kernel,
                self.aux_pass1_unc_boost,
                chunk_frames,
                compute_gt_iou,
                self.empty_softcap_tau,
                self.ohem_visible_only,
                self.dice_visible_only,
                self.ddp_sync_loss_denom,
            )
        )

        # Combine Pass-1 coarse + unc_focus + unc_logits identically to legacy lines 824-879
        if self.aux_pass1_weight > 0.0 and p1_raw is not None:
            if self.aux_pass1_unc_boost > 0.0:
                loss_aux_pass1 = 0.5 * loss_p1_coarse + 0.5 * loss_unc_focus
            else:
                loss_aux_pass1 = loss_p1_coarse
            if unc_raw is not None:
                loss_aux_pass1 = loss_aux_pass1 + 0.25 * loss_unc
        else:
            loss_aux_pass1 = zero_scalar

        # Wave-29 P3: opt-in chunked Focal-Tversky boundary band (replaces legacy Dice band when active,
        # leaving g_boundary=None to the core op -> zero duplicate bwd & exact DDP rescaling when stacked!)
        if self._use_focal_tversky_bnd and self.boundary_loss_weight > 0.0:
            loss_boundary = _ChunkedBoundaryFocalTverskyFn.apply(
                raw_obj,
                bt_indices,
                target_flat,
                active_obj_flat,
                ignore_pix,
                vm_w,
                obj_w,
                is_vis_obj,
                self.boundary_kernel,
                self.boundary_tversky_beta,
                self.boundary_focal_gamma,
                chunk_frames,
            )

        # 4. Auxiliary 1/8 supervision
        loss_aux = zero_scalar
        if aux_logits_raw is not None and nearest_bufs is not None:
            aux_logits = aux_logits_raw.float()
            _, _, aux_c, h8, w8 = aux_logits.shape
            if aux_c == k:
                aux_logits = soft_aggregate_logits(aux_logits, valid_objects=valid_objects, seen_objects=seen_obj)
            aux_flat = aux_logits.reshape(b * t, kp1, h8, w8).index_select(0, bt_indices)
            target_ce_8, target_bin_8, valid_pix_8 = nearest_bufs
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

        # 4c. Mask-Quality IoU Head Supervision (`gt_iou` already computed inside chunked full-res forward!)
        loss_iou = zero_scalar
        iou_raw_den = zero_scalar
        if pred_iou_raw is not None:
            if tuple(pred_iou_raw.shape) != (b, t, k):
                raise ValueError(
                    f"Expected pred_iou shape {(b, t, k)}, got {tuple(pred_iou_raw.shape)}"
                )
            used_opt_keys.add("pred_iou")
            pred_iou_flat = pred_iou_raw.float().reshape(b * t, k).index_select(0, bt_indices).clamp(0.0, 1.0)
            iou_valid = vm * is_vis_obj.float()
            iou_err = F.smooth_l1_loss(
                pred_iou_flat, gt_iou, beta=self.iou_head_beta, reduction="none"
            )
            iou_raw_den = iou_valid.sum().detach()
            iou_den_floor = 1e-6 if self.ddp_sync_loss_denom else 1.0
            loss_iou = (iou_err * iou_valid).sum() / iou_raw_den.clamp_min(iou_den_floor)

        # 4d. Occlusion-Presence Head Supervision (supports asymmetric gamma_neg & RF-DETR IA-BCE/QFL)
        loss_occ = zero_scalar
        occ_raw_den = zero_scalar
        if self.occ_head_weight > 0.0:
            pred_occ_raw = outputs.get("pred_occ")
            if pred_occ_raw is not None:
                if tuple(pred_occ_raw.shape) != (b, t, k):
                    raise ValueError(
                        f"Expected pred_occ shape {(b, t, k)}, got {tuple(pred_occ_raw.shape)}"
                    )
                used_opt_keys.add("pred_occ")
                pred_occ_flat = pred_occ_raw.float().reshape(b * t, k).index_select(0, bt_indices).clamp(-30.0, 30.0)
                vis_tgt = is_vis_obj.float()
                occ_valid = vm * (valid_pix_count >= 1.0).float()
                if occ_uncertain is not None:
                    occ_unc_flat = (
                        occ_uncertain.to(device=device, dtype=torch.bool)
                        .reshape(b * t, k)
                        .index_select(0, bt_indices)
                    )
                    occ_valid = occ_valid * (~occ_unc_flat).float()
                focal_occ = _compute_occ_head_loss_elem(
                    pred_occ_flat,
                    vis_tgt,
                    gt_iou if (self.occ_iou_alpha > 0.0 and gt_iou.shape[0] == n_sup) else None,
                    focal_gamma_pos=self.occ_head_focal_gamma,
                    focal_gamma_neg=self.occ_head_focal_gamma_neg,
                    pos_weight=self.occ_head_pos_weight,
                    iou_alpha=self.occ_iou_alpha,
                )
                occ_raw_den = occ_valid.sum().detach()
                occ_den_floor = 1e-6 if self.ddp_sync_loss_denom else 1.0
                loss_occ = (focal_occ * occ_valid).sum() / occ_raw_den.clamp_min(occ_den_floor)

        # 4e. Hard-Distractor Cosine Margin Loss
        loss_dist = zero_scalar
        dist_raw_den = zero_scalar
        if disc_raw is not None:
            if disc_used_opt:
                used_opt_keys.add("disc_s16_feats")
            _, _, d_ch, h16, w16 = disc_raw.shape
            f_raw_f = disc_raw.float()
            f_norm = f_raw_f / (f_raw_f.pow(2).sum(dim=2, keepdim=True) + 1e-8).sqrt()
            f_sup = f_norm.reshape(b * t, d_ch, h16, w16).index_select(0, bt_indices)
            l_pix = h16 * w16
            _, y_bin_16, vp_16 = tiny_bufs[(h16, w16)]
            f_flat = f_sup.reshape(n_sup, d_ch, l_pix)
            fg_m = y_bin_16.reshape(n_sup, k, l_pix)
            vp_m = vp_16.reshape(n_sup, 1, l_pix).float()
            bg_m = ((1.0 - fg_m) * vp_m) > 0.5
            fg_cnt = fg_m.sum(dim=-1, keepdim=True)
            with torch.amp.autocast(device_type=f_flat.device.type, enabled=False):
                proto_raw = torch.bmm(fg_m.float(), f_flat.transpose(1, 2)) / fg_cnt.clamp_min(1.0)
                proto_fg = proto_raw / (proto_raw.pow(2).sum(dim=-1, keepdim=True) + 1e-8).sqrt()
                sim = torch.bmm(proto_fg, f_flat)
            pos_sim = (sim * fg_m).sum(dim=-1) / fg_cnt.squeeze(-1).clamp_min(1.0)
            q_neg = min(self.distractor_topk, l_pix)
            neg_masked = torch.where(bg_m, sim, torch.full_like(sim, -2.0))
            top_neg = torch.topk(neg_masked, k=q_neg, dim=-1, sorted=False).values
            valid_neg = (top_neg > -1.5).float()
            per_neg_viol = (
                F.relu(top_neg - pos_sim.unsqueeze(-1) + self.distractor_margin) * valid_neg
            )
            margin_viol = per_neg_viol.sum(dim=-1) / valid_neg.sum(dim=-1).clamp_min(1.0)
            has_fg_16 = (fg_cnt.squeeze(-1) >= 0.5).float()
            has_bg_16 = bg_m.any(dim=-1).float()
            dist_valid = vm * is_vis_obj.float() * has_fg_16 * has_bg_16
            dist_raw_den = dist_valid.sum().detach()
            dist_den_floor = 1e-6 if self.ddp_sync_loss_denom else 1.0
            loss_dist = (margin_viol * dist_valid).sum() / dist_raw_den.clamp_min(dist_den_floor)

        if self.ddp_sync_loss_denom:
            loc_vec = torch.stack(
                [
                    core_denoms[0],
                    core_denoms[1],
                    core_denoms[2],
                    core_denoms[3],
                    core_denoms[4],
                    iou_raw_den,
                    occ_raw_den,
                    dist_raw_den,
                ]
            )
            avg_d = _sync_ddp_denoms(loc_vec)
            loss_ce = loss_ce * (core_denoms[0].clamp_min(1e-6) / avg_d[0])
            loss_dice = loss_dice * (core_denoms[1].clamp_min(1e-6) / avg_d[1])
            loss_bce = loss_bce * (core_denoms[2].clamp_min(1e-6) / avg_d[2])
            loss_empty = loss_empty * (core_denoms[3].clamp_min(1e-6) / avg_d[3])
            vm_w_scale = core_denoms[4].clamp_min(1.0) / avg_d[4]
            loss_boundary = loss_boundary * vm_w_scale
            if self.aux_pass1_weight > 0.0 and p1_raw is not None and self.aux_pass1_unc_boost > 0.0:
                loss_aux_pass1 = loss_aux_pass1 + 0.5 * loss_unc_focus * (vm_w_scale - 1.0)
            loss_iou = loss_iou * (iou_raw_den.clamp_min(1e-6) / avg_d[5])
            loss_occ = loss_occ * (occ_raw_den.clamp_min(1e-6) / avg_d[6])
            loss_dist = loss_dist * (dist_raw_den.clamp_min(1e-6) / avg_d[7])

        # 4f. SAM-2.1 Multi-Mask Oracle Loss
        loss_multimask = zero_scalar
        loss_mm_iou = zero_scalar
        if mm_logits_raw is not None:
            used_opt_keys.add("multimask_logits")
            _, _, _, m_cnt, hm, wm = mm_logits_raw.shape
            mm_flat = mm_logits_raw.float().reshape(b * t, k, m_cnt, hm, wm).index_select(0, bt_indices).clamp(-30.0, 30.0)
            _, y_bin_m, vp_m = tiny_bufs[(hm, wm)]
            vp_m_f = vp_m.float().unsqueeze(2)
            y_m = y_bin_m.unsqueeze(2)
            bce_m = F.binary_cross_entropy_with_logits(
                mm_flat, y_m.expand_as(mm_flat), reduction="none"
            )
            bce_per = (bce_m * vp_m_f).sum(dim=(-2, -1)) / vp_m_f.sum(dim=(-2, -1)).clamp_min(1.0)
            prob_m = torch.sigmoid(mm_flat) * vp_m_f
            y_mv = y_m * vp_m_f
            inter_soft = (prob_m * y_mv).sum(dim=(-2, -1))
            denom_soft = prob_m.sum(dim=(-2, -1)) + y_mv.sum(dim=(-2, -1))
            dice_per = 1.0 - (2.0 * inter_soft + 1.0) / (denom_soft + 1.0)
            mask_loss_m = 0.5 * bce_per + 0.5 * dice_per
            has_vp_m = (vp_m_f.squeeze(2).sum(dim=(-2, -1)) >= 1.0).float()
            vis_f = is_vis_obj.float()
            mm_valid = vm * has_vp_m
            wta_loss = mask_loss_m.min(dim=-1).values
            empty_loss = mask_loss_m.mean(dim=-1)
            per_slot_mm = vis_f * wta_loss + (1.0 - vis_f) * empty_loss
            loss_mm_mask = (per_slot_mm * mm_valid).sum() / mm_valid.sum().clamp_min(1.0)

            mm_iou_raw = outputs.get("multimask_iou")
            if mm_iou_raw is not None and self.multimask_iou_weight > 0.0:
                if tuple(mm_iou_raw.shape) != (b, t, k, m_cnt):
                    raise ValueError(
                        f"Expected multimask_iou shape {(b, t, k, m_cnt)}, got {tuple(mm_iou_raw.shape)}"
                    )
                used_opt_keys.add("multimask_iou")
                mm_iou_flat = mm_iou_raw.float().reshape(b * t, k, m_cnt).index_select(0, bt_indices).clamp(0.0, 1.0)
                with torch.no_grad():
                    pred_bin_m = (mm_flat.detach() > 0.0).float() * vp_m_f
                    inter_m = (pred_bin_m * y_mv).sum(dim=(-2, -1))
                    union_m = (pred_bin_m + y_mv - pred_bin_m * y_mv).sum(dim=(-2, -1)).clamp_min(1.0)
                    gt_mm_iou = (inter_m / union_m).clamp(0.0, 1.0)
                mm_iou_valid = (vm * vis_f * has_vp_m).unsqueeze(-1)
                mm_iou_err = F.smooth_l1_loss(
                    mm_iou_flat, gt_mm_iou, beta=self.multimask_iou_beta, reduction="none"
                )
                loss_mm_iou = (mm_iou_err * mm_iou_valid).sum() / (
                    mm_iou_valid.sum() * float(m_cnt)
                ).clamp_min(1.0)

            loss_multimask = loss_mm_mask + self.multimask_iou_weight * loss_mm_iou

        # 4g. Opt-in Wave-29 P2 Re-Entry Wakeup s=16 Spatial Focal BCE (`reentry_logits_16` vs `y_bin_16`)
        loss_reentry_aux = zero_scalar
        if reentry_raw is not None:
            used_opt_keys.add("reentry_logits_16")
            hr, wr = int(reentry_raw.shape[-2]), int(reentry_raw.shape[-1])
            re_flat = (
                reentry_raw.float()
                .reshape(b * t, k, hr, wr)
                .index_select(0, bt_indices)
                .clamp(-30.0, 30.0)
            )
            _, y_bin_re, vp_re = tiny_bufs[(hr, wr)]
            bce_re = F.binary_cross_entropy_with_logits(re_flat, y_bin_re, reduction="none")
            pt_re = torch.exp(-bce_re)
            alpha_re = torch.where(
                y_bin_re > 0.5, torch.full_like(bce_re, 0.75), torch.full_like(bce_re, 0.25)
            )
            focal_re = alpha_re * ((1.0 - pt_re) ** 2.0) * bce_re
            vp_re_f = vp_re.float()
            re_pix_cnt = vp_re_f.sum(dim=(-2, -1))
            frame_re = (focal_re * vp_re_f).sum(dim=(-2, -1)) / re_pix_cnt.clamp_min(1.0)
            re_valid = vm * (re_pix_cnt >= 1.0).float()
            if occ_uncertain is not None:
                re_unc_flat = (
                    occ_uncertain.to(device=device, dtype=torch.bool)
                    .reshape(b * t, k)
                    .index_select(0, bt_indices)
                )
                re_valid = re_valid * (~re_unc_flat).float()
            loss_reentry_aux = (frame_re * re_valid).sum() / re_valid.sum().clamp_min(1.0)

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
            + self.reentry_aux_weight * loss_reentry_aux
        )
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
            "loss_reentry_aux": loss_reentry_aux.detach(),
            "top_p": torch.tensor(top_p, device=device),
        }

    def forward(
        self,
        outputs: Mapping[str, torch.Tensor],
        target_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        step: int = 0,
        progress: Optional[float] = None,
        seen_before: Optional[torch.Tensor] = None,
        occ_uncertain: Optional[torch.Tensor] = None,
        slot_mask_ignore: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        cf = _resolve_loss_chunk_frames(self.chunk_frames)
        raw_obj_check = outputs["obj_logits"]
        raw_lg_check = outputs.get("logits")
        if (
            cf > 0
            and raw_obj_check.ndim == 5
            and (raw_lg_check is None or (raw_lg_check.ndim == 5 and raw_lg_check.shape[2] == raw_obj_check.shape[2] + 1))
        ):
            return self._forward_chunked(
                outputs=outputs,
                target_masks=target_masks,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                step=step,
                progress=progress,
                seen_before=seen_before,
                chunk_frames=cf,
                occ_uncertain=occ_uncertain,
                slot_mask_ignore=slot_mask_ignore,
            )

        obj_logits = outputs["obj_logits"].float()  # [B, T, K, H, W]
        b, t, k, h, w = obj_logits.shape
        device = obj_logits.device
        if occ_uncertain is not None and tuple(occ_uncertain.shape) != (b, t, k):
            raise ValueError(
                f"Expected occ_uncertain shape {(b, t, k)}, got {tuple(occ_uncertain.shape)}"
            )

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
                slot_mask_ignore=slot_mask_ignore,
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
            if self.ddp_sync_loss_denom:
                _sync_ddp_denoms(torch.zeros((8,), device=device, dtype=torch.float32))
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
                "loss_reentry_aux": zero.detach(),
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
            or self.ohem_visible_only
            or self.dice_visible_only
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
            dice_valid_mask: torch.Tensor = (vm_w * is_vis_obj.float()) if self.dice_visible_only else vm_w
        else:
            vm_w = vm
            dice_valid_mask = is_vis_obj if self.dice_visible_only else active_obj_valid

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

        den_floor = 1e-6 if self.ddp_sync_loss_denom else 1.0
        vm_raw_den = vm.sum().detach()
        vm_w_raw_den = vm_w.sum().detach()
        if self.hard_frame_mine_alpha > 0.0 or self.ohem_visible_only or self.dice_visible_only or self.ddp_sync_loss_denom:
            ce_num_f, ce_den_f = self.ce_loss.forward_per_frame(logits_sup, target_ce, top_p=top_p)
            dice_nk = self.dice_loss.forward_per_object(probs_fg, target_bin, valid_pixels=valid_pix_4d)
            vis_any_f = is_vis_obj.any(dim=1).float()
            dice_vm_w = (vm_w * is_vis_obj.float()) if self.dice_visible_only else vm_w
            if self.hard_frame_mine_alpha > 0.0:
                with torch.no_grad():
                    ce_f = ce_num_f / ce_den_f.clamp_min(1.0)
                    if self.ohem_visible_only:
                        ce_f = ce_f * vis_any_f
                    vm_f_sum = vm_w.sum(dim=1).clamp_min(1.0)
                    dice_f_sum = dice_vm_w.sum(dim=1).clamp_min(1.0)
                    dice_f = (dice_nk * dice_vm_w).sum(dim=1) / dice_f_sum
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
            else:
                w_frame = torch.ones((logits_sup.shape[0],), device=device, dtype=torch.float32)

            w_ce_frame = w_frame * vis_any_f if self.ohem_visible_only else w_frame
            dice_wf = dice_vm_w * w_frame.unsqueeze(1)
            vm_wf = vm_w * w_frame.unsqueeze(1)
            ce_raw_den = (ce_den_f * w_ce_frame).sum().detach()
            dice_raw_den = dice_wf.sum().detach()
            bce_raw_den = vm_wf.sum().detach()
            loss_ce = (ce_num_f * w_ce_frame).sum() / ce_raw_den.clamp_min(den_floor)
            loss_dice = (dice_nk * dice_wf).sum() / dice_raw_den.clamp_min(den_floor)
            loss_bce = (bce_map * vm_wf).sum() / bce_raw_den.clamp_min(den_floor)
        else:
            ce_raw_den = torch.zeros((), device=device, dtype=torch.float32)
            dice_raw_den = vm_w_raw_den
            bce_raw_den = vm_w_raw_den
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
            s_pen = F.softplus(top_z + self.empty_max_logit_margin)
            if self.empty_softcap_tau > 0.0:
                top_pen = self.empty_softcap_tau * torch.tanh(s_pen / self.empty_softcap_tau)
            else:
                top_pen = s_pen
            k_eff = valid_pix_count.clamp(min=1.0, max=float(k_emp))
            frame_empty = top_pen.sum(dim=-1) / k_eff  # [N_sup, K]
            emp_w = is_empty_obj.float()
            loss_empty = (frame_empty * emp_w).sum() / vm_raw_den.clamp_min(den_floor)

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
            if self._use_focal_tversky_bnd:
                w_pb = 2.0 * (1.0 - self.boundary_tversky_beta)
                w_yb = 2.0 * self.boundary_tversky_beta
                denom_b = (
                    w_pb * (p_sig * band_valid).sum(dim=(-2, -1))
                    + w_yb * (target_bin * band_valid).sum(dim=(-2, -1))
                )
                t_idx_b = (2.0 * inter_b + 1.0) / (denom_b + 1.0)
                if self.boundary_focal_gamma == 1.0:
                    dice_band = 1.0 - t_idx_b
                else:
                    dice_band = (1.0 - t_idx_b).clamp_min(1e-7).pow(self.boundary_focal_gamma)
            else:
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
        loss_unc_focus_e: Optional[torch.Tensor] = None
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
                    loss_unc_focus_e = (bce_unc_map * vm_w).sum() / vm_w.sum().clamp_min(1.0)
                    loss_aux_pass1 = 0.5 * loss_p1_coarse + 0.5 * loss_unc_focus_e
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
        iou_raw_den = torch.zeros((), device=device, dtype=torch.float32)
        pred_iou_raw_e = outputs.get("pred_iou") if self.iou_head_weight > 0.0 else None
        need_occ_iou_e = (
            self.occ_head_weight > 0.0
            and self.occ_iou_alpha > 0.0
            and outputs.get("pred_occ") is not None
        )
        gt_iou_e: Optional[torch.Tensor] = None
        if (pred_iou_raw_e is not None) or need_occ_iou_e:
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
                gt_iou_e = (inter_k / union_k).clamp(0.0, 1.0)

        if pred_iou_raw_e is not None:
            assert gt_iou_e is not None
            if tuple(pred_iou_raw_e.shape) != (b, t, k):
                raise ValueError(
                    f"Expected pred_iou shape {(b, t, k)}, got {tuple(pred_iou_raw_e.shape)}"
                )
            used_opt_keys.add("pred_iou")
            pred_iou_flat = pred_iou_raw_e.float().reshape(b * t, k)[bt_mask].clamp(0.0, 1.0)
            iou_valid = vm * is_vis_obj.float()  # strictly non-prompt, valid, seen, gt_vis == 1
            iou_err = F.smooth_l1_loss(
                pred_iou_flat, gt_iou_e, beta=self.iou_head_beta, reduction="none"
            )
            iou_raw_den = iou_valid.sum().detach()
            loss_iou = (iou_err * iou_valid).sum() / iou_raw_den.clamp_min(den_floor)

        # 4d. Opt-in Wave-17/29 Occlusion-Presence Head Supervision (`pred_occ` vs gt_vis / IA-BCE gt_iou)
        loss_occ = obj_logits.sum() * 0.0
        occ_raw_den = torch.zeros((), device=device, dtype=torch.float32)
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
                if occ_uncertain is not None:
                    occ_unc_flat = occ_uncertain.to(device=device, dtype=torch.bool).reshape(b * t, k)[bt_mask]
                    occ_valid = occ_valid * (~occ_unc_flat).float()
                focal_occ = _compute_occ_head_loss_elem(
                    pred_occ_flat,
                    vis_tgt,
                    gt_iou_e if self.occ_iou_alpha > 0.0 else None,
                    focal_gamma_pos=self.occ_head_focal_gamma,
                    focal_gamma_neg=self.occ_head_focal_gamma_neg,
                    pos_weight=self.occ_head_pos_weight,
                    iou_alpha=self.occ_iou_alpha,
                )
                occ_raw_den = occ_valid.sum().detach()
                loss_occ = (focal_occ * occ_valid).sum() / occ_raw_den.clamp_min(den_floor)

        # 4e. Opt-in Wave-17 Hard-Distractor Cosine Margin Loss (`L_dist` on `disc_s16_feats` or `feat_16`)
        loss_dist = obj_logits.sum() * 0.0
        dist_raw_den = torch.zeros((), device=device, dtype=torch.float32)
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
                dist_raw_den = dist_valid.sum().detach()
                loss_dist = (margin_viol * dist_valid).sum() / dist_raw_den.clamp_min(den_floor)

        if self.ddp_sync_loss_denom:
            loc_vec_e = torch.stack(
                [
                    ce_raw_den,
                    dice_raw_den,
                    bce_raw_den,
                    vm_raw_den,
                    vm_w_raw_den,
                    iou_raw_den,
                    occ_raw_den,
                    dist_raw_den,
                ]
            )
            avg_d_e = _sync_ddp_denoms(loc_vec_e)
            loss_ce = loss_ce * (ce_raw_den.clamp_min(1e-6) / avg_d_e[0])
            loss_dice = loss_dice * (dice_raw_den.clamp_min(1e-6) / avg_d_e[1])
            loss_bce = loss_bce * (bce_raw_den.clamp_min(1e-6) / avg_d_e[2])
            loss_empty = loss_empty * (vm_raw_den.clamp_min(1e-6) / avg_d_e[3])
            vm_w_scale_e = vm_w_raw_den.clamp_min(1.0) / avg_d_e[4]
            loss_boundary = loss_boundary * vm_w_scale_e
            if loss_unc_focus_e is not None:
                loss_aux_pass1 = loss_aux_pass1 + 0.5 * loss_unc_focus_e * (vm_w_scale_e - 1.0)
            loss_iou = loss_iou * (iou_raw_den.clamp_min(1e-6) / avg_d_e[5])
            loss_occ = loss_occ * (occ_raw_den.clamp_min(1e-6) / avg_d_e[6])
            loss_dist = loss_dist * (dist_raw_den.clamp_min(1e-6) / avg_d_e[7])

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

        # 4g. Opt-in Wave-29 P2 Re-Entry Wakeup s=16 Spatial Focal BCE (`reentry_logits_16` vs `y_bin_16`)
        loss_reentry_aux = obj_logits.sum() * 0.0
        if self.reentry_aux_weight > 0.0:
            reentry_raw = outputs.get("reentry_logits_16")
            if reentry_raw is not None:
                if reentry_raw.ndim != 5 or reentry_raw.shape[:3] != (b, t, k):
                    raise ValueError(
                        f"Expected 5D reentry_logits_16 [B, T, K, H16, W16] matching {(b, t, k)}, "
                        f"got {tuple(reentry_raw.shape)}"
                    )
                used_opt_keys.add("reentry_logits_16")
                hr, wr = int(reentry_raw.shape[-2]), int(reentry_raw.shape[-1])
                re_flat = reentry_raw.float().reshape(b * t, k, hr, wr)[bt_mask].clamp(-30.0, 30.0)
                is_vis_re = active_obj_valid & ((target_bin * vp_f).sum(dim=(-2, -1)) >= 0.5)
                _, y_bin_re, vp_re = _downsample_gt_tiny_safe(
                    target_bin=target_bin,
                    vp_f=vp_f,
                    is_vis_obj=is_vis_re,
                    size_hw=(hr, wr),
                )
                bce_re = F.binary_cross_entropy_with_logits(re_flat, y_bin_re, reduction="none")
                pt_re = torch.exp(-bce_re)
                alpha_re = torch.where(
                    y_bin_re > 0.5, torch.full_like(bce_re, 0.75), torch.full_like(bce_re, 0.25)
                )
                focal_re = alpha_re * ((1.0 - pt_re) ** 2.0) * bce_re
                vp_re_f = vp_re.float()
                re_pix_cnt = vp_re_f.sum(dim=(-2, -1))
                frame_re = (focal_re * vp_re_f).sum(dim=(-2, -1)) / re_pix_cnt.clamp_min(1.0)
                re_valid = vm * (re_pix_cnt >= 1.0).float()
                if occ_uncertain is not None:
                    re_unc_flat = (
                        occ_uncertain.to(device=device, dtype=torch.bool)
                        .reshape(b * t, k)[bt_mask]
                    )
                    re_valid = re_valid * (~re_unc_flat).float()
                loss_reentry_aux = (frame_re * re_valid).sum() / re_valid.sum().clamp_min(1.0)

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
            + self.reentry_aux_weight * loss_reentry_aux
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
            "loss_reentry_aux": loss_reentry_aux.detach(),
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


class _ChunkedMaskLogitKDFn(torch.autograd.Function):
    """Wave-26 Memory-Optimal Analytical Chunked MaskLogitKDLoss in strict FP32.

    Eliminates all simultaneous `[N_sup, K/K+1, H, W]` FP32 student/teacher/KL/log_softmax
    autograd activations (`-1.3..2.5 GiB` per call at `384p..512p B=4`) with `< 1e-6` fwd+bwd parity.
    """

    @staticmethod
    def _boundary_edge_chunk(teacher_probs: torch.Tensor, boundary_kernel: int) -> torch.Tensor:
        cn, k, h, w = teacher_probs.shape
        p = teacher_probs.reshape(cn * k, 1, h, w)
        pad = boundary_kernel // 2
        dil = F.max_pool2d(p, kernel_size=boundary_kernel, stride=1, padding=pad)
        ero = -F.max_pool2d(-p, kernel_size=boundary_kernel, stride=1, padding=pad)
        return (dil - ero).clamp(0.0, 1.0).reshape(cn, k, h, w)

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        student_obj_logits: torch.Tensor,
        teacher_obj_logits: torch.Tensor,
        teacher2_obj_logits: Optional[torch.Tensor],
        bt_indices: torch.Tensor,
        active_obj_flat: torch.Tensor,
        ignore_pix: torch.Tensor,
        temperature: float,
        binary_weight: float,
        multiclass_weight: float,
        boundary_alpha: float,
        boundary_kernel: int,
        ensemble_alpha: float,
        chunk_frames: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, k, h, w = student_obj_logits.shape
        bt = b * t
        n_sup = int(bt_indices.shape[0])
        device = student_obj_logits.device
        step_n = max(1, int(chunk_frames))

        tau = float(temperature)
        tau2 = tau * tau
        do_bin = float(binary_weight) > 0.0
        do_mc = float(multiclass_weight) > 0.0
        b_alpha = float(boundary_alpha)
        b_kern = int(boundary_kernel)
        ens_a = float(ensemble_alpha)
        use_ens = teacher2_obj_logits is not None

        s_bt = student_obj_logits.reshape(bt, k, h, w)
        ht, wt = int(teacher_obj_logits.shape[-2]), int(teacher_obj_logits.shape[-1])
        t_bt = teacher_obj_logits.detach().reshape(bt, k, ht, wt)
        t2_bt: Optional[torch.Tensor] = None
        ht2, wt2 = 0, 0
        if teacher2_obj_logits is not None:
            ht2, wt2 = int(teacher2_obj_logits.shape[-2]), int(teacher2_obj_logits.shape[-1])
            t2_bt = teacher2_obj_logits.detach().reshape(bt, k, ht2, wt2)

        per_obj = torch.zeros((n_sup, k), device=device, dtype=torch.float32) if do_bin else None
        w_bin_sum = torch.zeros((n_sup, k), device=device, dtype=torch.float32) if do_bin else None
        kl_mc_num = torch.zeros((n_sup,), device=device, dtype=torch.float32) if do_mc else None
        w_mc_sum = torch.zeros((n_sup,), device=device, dtype=torch.float32) if do_mc else None

        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
            for n0 in range(0, n_sup, step_n):
                n1 = min(n0 + step_n, n_sup)
                idx_bt = bt_indices[n0:n1]
                act_c = active_obj_flat[n0:n1]
                act_4d = act_c.unsqueeze(-1).unsqueeze(-1)
                vp_3d = (~ignore_pix[n0:n1]).float()
                vp_4d = vp_3d.unsqueeze(1)

                s_safe = s_bt.index_select(0, idx_bt).float().clamp(-30.0, 30.0)
                t_c = t_bt.index_select(0, idx_bt).float()
                if (ht, wt) != (h, w):
                    t_c = F.interpolate(t_c, size=(h, w), mode="bilinear", align_corners=False)
                t_safe = t_c.clamp(-30.0, 30.0)

                t2_safe: Optional[torch.Tensor] = None
                if t2_bt is not None:
                    t2_c = t2_bt.index_select(0, idx_bt).float()
                    if (ht2, wt2) != (h, w):
                        t2_c = F.interpolate(t2_c, size=(h, w), mode="bilinear", align_corners=False)
                    t2_safe = t2_c.clamp(-30.0, 30.0)

                if b_alpha > 0.0:
                    if t2_safe is not None:
                        p_t_raw = ens_a * torch.sigmoid(t_safe) + (1.0 - ens_a) * torch.sigmoid(t2_safe)
                    else:
                        p_t_raw = torch.sigmoid(t_safe)
                    edge_nk = _ChunkedMaskLogitKDFn._boundary_edge_chunk(p_t_raw, b_kern)
                    w_bin_pix = (1.0 + b_alpha * edge_nk) * vp_4d
                    edge_mc = edge_nk.masked_fill(~act_4d, 0.0).max(dim=1).values
                    w_mc_pix = (1.0 + b_alpha * edge_mc) * vp_3d
                else:
                    w_bin_pix = vp_4d.expand_as(s_safe)
                    w_mc_pix = vp_3d

                if do_bin:
                    assert per_obj is not None and w_bin_sum is not None
                    s_scaled = s_safe / tau
                    t_scaled = t_safe / tau
                    if t2_safe is not None:
                        p_t = ens_a * torch.sigmoid(t_scaled) + (1.0 - ens_a) * torch.sigmoid(t2_safe / tau)
                        h_t = torch.special.entr(p_t) + torch.special.entr(1.0 - p_t)
                    else:
                        p_t = torch.sigmoid(t_scaled)
                        h_t = F.binary_cross_entropy_with_logits(t_scaled, p_t, reduction="none")
                    bce_st = F.binary_cross_entropy_with_logits(s_scaled, p_t, reduction="none")
                    kl_bin = tau2 * (bce_st - h_t)
                    wbs_c = w_bin_pix.sum(dim=(-2, -1))
                    w_bin_sum[n0:n1] = wbs_c
                    per_obj[n0:n1] = (kl_bin * w_bin_pix).sum(dim=(-2, -1)) / wbs_c.clamp_min(1.0)

                if do_mc:
                    assert kl_mc_num is not None and w_mc_sum is not None
                    neg = torch.full_like(s_safe, NEG_INF_LOGIT)
                    s_fg = torch.where(act_4d, s_safe / tau, neg)
                    t_fg = torch.where(act_4d, t_safe / tau, neg)
                    zeros_bg = torch.zeros_like(s_fg[:, :1])
                    s_mc = torch.cat([zeros_bg, s_fg], dim=1)
                    t_mc = torch.cat([zeros_bg, t_fg], dim=1)
                    log_p_s = F.log_softmax(s_mc, dim=1)
                    if t2_safe is not None:
                        t2_fg = torch.where(act_4d, t2_safe / tau, neg)
                        t2_mc = torch.cat([zeros_bg, t2_fg], dim=1)
                        p_t_mc = ens_a * F.softmax(t_mc, dim=1) + (1.0 - ens_a) * F.softmax(t2_mc, dim=1)
                        ce_st_mc = -torch.where(
                            p_t_mc > 0.0, p_t_mc * log_p_s, torch.zeros_like(log_p_s)
                        ).sum(dim=1)
                        h_t_mc = torch.special.entr(p_t_mc).sum(dim=1)
                        kl_mc = tau2 * (ce_st_mc - h_t_mc)
                    else:
                        log_p_t = F.log_softmax(t_mc, dim=1)
                        p_t_mc = log_p_t.exp()
                        kl_mc = tau2 * (p_t_mc * (log_p_t - log_p_s)).sum(dim=1)
                    kl_mc_num[n0:n1] = (kl_mc * w_mc_pix).sum(dim=(-2, -1))
                    w_mc_sum[n0:n1] = w_mc_pix.sum(dim=(-2, -1))

            if do_bin:
                assert per_obj is not None and w_bin_sum is not None
                vm = active_obj_flat.float() * (w_bin_sum > 0.0).float()
                vm_denom = vm.sum().clamp_min(1.0)
                loss_bin = (per_obj * vm).sum() / vm_denom
            else:
                vm = None
                vm_denom = None
                loss_bin = torch.zeros((), device=device, dtype=torch.float32)

            if do_mc:
                assert kl_mc_num is not None and w_mc_sum is not None
                w_mc_denom = w_mc_sum.sum().clamp_min(1.0)
                loss_mc = kl_mc_num.sum() / w_mc_denom
            else:
                w_mc_denom = None
                loss_mc = torch.zeros((), device=device, dtype=torch.float32)

        ctx.save_for_backward(
            student_obj_logits,
            teacher_obj_logits.detach(),
            teacher2_obj_logits.detach() if teacher2_obj_logits is not None else None,
            bt_indices,
            active_obj_flat,
            ignore_pix,
            w_bin_sum,
            vm,
            vm_denom,
            w_mc_denom,
        )
        ctx.temperature = tau
        ctx.do_bin = do_bin
        ctx.do_mc = do_mc
        ctx.boundary_alpha = b_alpha
        ctx.boundary_kernel = b_kern
        ctx.ensemble_alpha = ens_a
        ctx.use_ens = use_ens
        ctx.chunk_frames = step_n
        return loss_bin, loss_mc

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        g_bin: Optional[torch.Tensor],
        g_mc: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], ...]:
        (
            student_obj_logits,
            teacher_obj_logits,
            teacher2_obj_logits,
            bt_indices,
            active_obj_flat,
            ignore_pix,
            w_bin_sum,
            vm,
            vm_denom,
            w_mc_denom,
        ) = ctx.saved_tensors
        n_none_tail = 12
        if not ctx.needs_input_grad[0]:
            return (None,) + (None,) * n_none_tail

        b, t, k, h, w = student_obj_logits.shape
        bt = b * t
        n_sup = int(bt_indices.shape[0])
        device = student_obj_logits.device
        step_n = int(ctx.chunk_frames)

        # Contiguous allocation + `.view()` guarantees zero-copy alias even for `(B, T)`-transposed inputs.
        grad_s = torch.zeros(student_obj_logits.shape, device=device, dtype=student_obj_logits.dtype)
        do_bin_b = ctx.do_bin and (g_bin is not None)
        do_mc_b = ctx.do_mc and (g_mc is not None)
        if not (do_bin_b or do_mc_b):
            return (grad_s,) + (None,) * n_none_tail

        tau = float(ctx.temperature)
        b_alpha = float(ctx.boundary_alpha)
        b_kern = int(ctx.boundary_kernel)
        ens_a = float(ctx.ensemble_alpha)

        s_bt = student_obj_logits.reshape(bt, k, h, w)
        grad_s_bt = grad_s.view(bt, k, h, w)
        ht, wt = int(teacher_obj_logits.shape[-2]), int(teacher_obj_logits.shape[-1])
        t_bt = teacher_obj_logits.reshape(bt, k, ht, wt)
        t2_bt: Optional[torch.Tensor] = None
        ht2, wt2 = 0, 0
        if teacher2_obj_logits is not None:
            ht2, wt2 = int(teacher2_obj_logits.shape[-2]), int(teacher2_obj_logits.shape[-1])
            t2_bt = teacher2_obj_logits.reshape(bt, k, ht2, wt2)

        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
            g_bin_f = g_bin.float() if g_bin is not None else None
            g_mc_f = g_mc.float() if g_mc is not None else None

            for n0 in range(0, n_sup, step_n):
                n1 = min(n0 + step_n, n_sup)
                idx_bt = bt_indices[n0:n1]
                act_c = active_obj_flat[n0:n1]
                act_4d = act_c.unsqueeze(-1).unsqueeze(-1)
                vp_3d = (~ignore_pix[n0:n1]).float()
                vp_4d = vp_3d.unsqueeze(1)

                s_raw = s_bt.index_select(0, idx_bt).float()
                s_safe = s_raw.clamp(-30.0, 30.0)
                t_c = t_bt.index_select(0, idx_bt).float()
                if (ht, wt) != (h, w):
                    t_c = F.interpolate(t_c, size=(h, w), mode="bilinear", align_corners=False)
                t_safe = t_c.clamp(-30.0, 30.0)

                t2_safe: Optional[torch.Tensor] = None
                if t2_bt is not None:
                    t2_c = t2_bt.index_select(0, idx_bt).float()
                    if (ht2, wt2) != (h, w):
                        t2_c = F.interpolate(t2_c, size=(h, w), mode="bilinear", align_corners=False)
                    t2_safe = t2_c.clamp(-30.0, 30.0)

                if b_alpha > 0.0:
                    if t2_safe is not None:
                        p_t_raw = ens_a * torch.sigmoid(t_safe) + (1.0 - ens_a) * torch.sigmoid(t2_safe)
                    else:
                        p_t_raw = torch.sigmoid(t_safe)
                    edge_nk = _ChunkedMaskLogitKDFn._boundary_edge_chunk(p_t_raw, b_kern)
                    w_bin_pix = (1.0 + b_alpha * edge_nk) * vp_4d
                    edge_mc = edge_nk.masked_fill(~act_4d, 0.0).max(dim=1).values
                    w_mc_pix = (1.0 + b_alpha * edge_mc) * vp_3d
                else:
                    w_bin_pix = vp_4d.expand_as(s_safe)
                    w_mc_pix = vp_3d

                d_s_safe = torch.zeros_like(s_safe)

                if do_bin_b:
                    assert g_bin_f is not None and vm is not None and vm_denom is not None and w_bin_sum is not None
                    p_s = torch.sigmoid(s_safe / tau)
                    if t2_safe is not None:
                        p_t = ens_a * torch.sigmoid(t_safe / tau) + (1.0 - ens_a) * torch.sigmoid(t2_safe / tau)
                    else:
                        p_t = torch.sigmoid(t_safe / tau)
                    s_bin = (
                        g_bin_f * tau * (vm[n0:n1] / vm_denom) / w_bin_sum[n0:n1].clamp_min(1.0)
                    ).unsqueeze(-1).unsqueeze(-1)
                    d_s_safe.add_((p_s - p_t) * w_bin_pix * s_bin)

                if do_mc_b:
                    assert g_mc_f is not None and w_mc_denom is not None
                    neg = torch.full_like(s_safe, NEG_INF_LOGIT)
                    s_fg = torch.where(act_4d, s_safe / tau, neg)
                    t_fg = torch.where(act_4d, t_safe / tau, neg)
                    zeros_bg = torch.zeros_like(s_fg[:, :1])
                    s_mc = torch.cat([zeros_bg, s_fg], dim=1)
                    t_mc = torch.cat([zeros_bg, t_fg], dim=1)
                    p_s_mc = F.softmax(s_mc, dim=1)
                    if t2_safe is not None:
                        t2_fg = torch.where(act_4d, t2_safe / tau, neg)
                        t2_mc = torch.cat([zeros_bg, t2_fg], dim=1)
                        p_t_mc = ens_a * F.softmax(t_mc, dim=1) + (1.0 - ens_a) * F.softmax(t2_mc, dim=1)
                    else:
                        p_t_mc = F.softmax(t_mc, dim=1)
                    s_mc_scale = (g_mc_f * tau / w_mc_denom) * w_mc_pix.unsqueeze(1)
                    d_mc_fg = torch.where(
                        act_4d, (p_s_mc[:, 1:] - p_t_mc[:, 1:]) * s_mc_scale, torch.zeros_like(s_safe)
                    )
                    d_s_safe.add_(d_mc_fg)

                in_clamp = (s_raw > -30.0) & (s_raw < 30.0)
                d_s_raw = torch.where(in_clamp, d_s_safe, torch.zeros_like(d_s_safe))
                grad_s_bt.index_copy_(0, idx_bt, d_s_raw.to(dtype=grad_s_bt.dtype))

        return (grad_s,) + (None,) * n_none_tail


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
        chunk_frames: Optional[int] = None,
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
        self.chunk_frames = chunk_frames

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
        use_ens = teacher2_obj_logits is not None
        ens_a = float(ensemble_alpha)
        if use_ens and (not math.isfinite(ens_a) or not (0.0 <= ens_a <= 1.0)):
            raise ValueError(f"ensemble_alpha must be finite and in [0, 1], got {ensemble_alpha}")

        cf = _resolve_loss_chunk_frames(self.chunk_frames)
        if cf > 0 and student_obj_logits.ndim == 5:
            b, t, k, h, w = student_obj_logits.shape
            device = student_obj_logits.device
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
                need_raw_bin=False,
            )
            if active_obj_flat.shape[0] == 0 or k == 0:
                zero = student_obj_logits.float().sum() * 0.0
                return {
                    "loss_logit_kd": zero,
                    "loss_logit_bin": zero.detach(),
                    "loss_logit_mc": zero.detach(),
                }
            bt_indices = bt_mask.nonzero(as_tuple=False).squeeze(1)
            loss_bin, loss_mc = _ChunkedMaskLogitKDFn.apply(
                student_obj_logits,
                teacher_obj_logits,
                teacher2_obj_logits,
                bt_indices,
                active_obj_flat,
                ignore_pix,
                self.temperature,
                self.binary_weight,
                self.multiclass_weight,
                self.boundary_alpha,
                self.boundary_kernel,
                ens_a,
                cf,
            )
            total = self.binary_weight * loss_bin + self.multiclass_weight * loss_mc
            return {
                "loss_logit_kd": total,
                "loss_logit_bin": loss_bin.detach(),
                "loss_logit_mc": loss_mc.detach(),
            }

        s_obj = student_obj_logits.float()            # [B, T, K, H, W]
        t_obj = teacher_obj_logits.detach().float()   # [B, T, K, Ht, Wt]
        b, t, k, h, w = s_obj.shape
        device = s_obj.device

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
        boundary_tversky_beta: float = 0.5,
        boundary_focal_gamma: float = 1.0,
        tiny_obj_loss_boost: float = 1.0,
        tiny_obj_area_thresh: float = 0.025,
        aux_pass1_weight: float = 0.0,
        aux_pass1_unc_boost: float = 2.0,
        iou_head_weight: float = 0.0,
        iou_head_beta: float = 0.1,
        occ_head_weight: float = 0.0,
        occ_head_focal_gamma: float = 2.0,
        occ_head_pos_weight: float = 1.0,
        occ_head_focal_gamma_neg: Optional[float] = None,
        occ_iou_alpha: float = 0.0,
        empty_softcap_tau: float = 0.0,
        ohem_visible_only: bool = False,
        dice_visible_only: bool = False,
        ddp_sync_loss_denom: bool = False,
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
        reentry_aux_weight: float = 0.0,
        loss_chunk_frames: Optional[int] = None,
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
            boundary_tversky_beta=boundary_tversky_beta,
            boundary_focal_gamma=boundary_focal_gamma,
            tiny_obj_loss_boost=tiny_obj_loss_boost,
            tiny_obj_area_thresh=tiny_obj_area_thresh,
            aux_pass1_weight=aux_pass1_weight,
            aux_pass1_unc_boost=aux_pass1_unc_boost,
            iou_head_weight=iou_head_weight,
            iou_head_beta=iou_head_beta,
            occ_head_weight=occ_head_weight,
            occ_head_focal_gamma=occ_head_focal_gamma,
            occ_head_pos_weight=occ_head_pos_weight,
            occ_head_focal_gamma_neg=occ_head_focal_gamma_neg,
            occ_iou_alpha=occ_iou_alpha,
            empty_softcap_tau=empty_softcap_tau,
            ohem_visible_only=ohem_visible_only,
            dice_visible_only=dice_visible_only,
            ddp_sync_loss_denom=ddp_sync_loss_denom,
            distractor_margin_weight=distractor_margin_weight,
            distractor_margin=distractor_margin,
            distractor_topk=distractor_topk,
            multimask_oracle_weight=multimask_oracle_weight,
            multimask_iou_weight=multimask_iou_weight,
            multimask_iou_beta=multimask_iou_beta,
            hard_frame_mine_alpha=hard_frame_mine_alpha,
            tversky_beta=tversky_beta,
            reentry_aux_weight=reentry_aux_weight,
            chunk_frames=loss_chunk_frames,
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
            chunk_frames=loss_chunk_frames,
        )
        self.self_kd_logit_loss = MaskLogitKDLoss(
            temperature=self_kd_temperature,
            binary_weight=self_kd_binary_weight,
            multiclass_weight=self_kd_multiclass_weight,
            boundary_alpha=self_kd_boundary_alpha,
            boundary_kernel=self_kd_boundary_kernel,
            chunk_frames=loss_chunk_frames,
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
        occ_uncertain: Optional[torch.Tensor] = None,
        slot_mask_ignore: Optional[torch.Tensor] = None,
        gt_sup_loss_scale: Optional[torch.Tensor | float] = None,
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
            "loss_reentry_aux": zero.detach(),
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
                occ_uncertain=occ_uncertain,
                slot_mask_ignore=slot_mask_ignore,
            )
            gt_term = w_gt * gt_res["loss"]
            _gt_scale = gt_sup_loss_scale if gt_sup_loss_scale is not None else sup_loss_scale
            if _gt_scale is not None:
                gt_term = gt_term * _gt_scale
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
            out["loss_reentry_aux"] = gt_res["loss_reentry_aux"]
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
