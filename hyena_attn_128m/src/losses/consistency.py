"""Wave-22 persistent mean-teacher / H-flip-TTA consistency distillation.

Problem
-------
External teachers (online ``SAM-2.1`` feature/logit KD, frozen-champion self-KD) are dropped at
``teacher_stop_frac``. After the drop, the student trains on GT only. Training never sees the two
ensemble effects that make the strongest zero-cost eval gains work:

* H-flip TTA: ``+0.87`` 5-ds on the R20 ``#1`` champion (``74.19%`` vs ``73.32%`` RAW).
* Weight averaging: in-run EMA / SWA shadows beat raw weights on most runs.

Solution (all opt-in, default OFF)
----------------------------------
``TemporalConsistencyLoss`` distills the student's per-object mask logits toward a stop-grad target
produced by an **in-run EMA teacher**: a frozen eager copy of the student refreshed from a
``MultiEMATracker`` shadow (e.g. ``swa_75``) every ``refresh_every`` optimizer steps. Options:

* ``hflip=True``: the target is the H-flip TTA average of the EMA teacher. The teacher runs on the
  original and the flipped clip; the flipped prediction is flipped back and the per-object sigmoid
  probabilities are averaged, which is the same averaging eval TTA uses. The student therefore learns
  the TTA prediction in a single pass.
* The teacher sees the clean clip while the student sees the strong view (GPU random occlusion /
  photometric augmentation), which is the classic weak→strong mean-teacher consistency setup.
* Confidence weighting (``conf_power``) and gating (``conf_thresh``) suppress ambiguous pixels.
* ``datasets`` restricts the term to clips from noisy pseudo-labeled sources (e.g.
  ``autolabel_v2``), where GT is least reliable.

Leakage guarantees are identical to ``MaskLogitKDLoss``, through the shared
``_compute_supervision_masks`` helper:
* an object contributes exactly 0 on its own prompt frame and on all frames before its first prompt,
* void-255 pixels and prompted-object pixels are ignored,
* invalid object slots are ignored.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.distill_loss import NEG_INF_LOGIT, _compute_supervision_masks

CONSISTENCY_TEACHER_PREFIX = "ema:"


def hflip_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Horizontal flip along the trailing W axis (works for ``[..., H, W]`` frames / masks / logits)."""
    return torch.flip(x, dims=(-1,))


def consistency_ramp(progress: float, start_frac: float, ramp_frac: float, end_frac: float = 1.0) -> float:
    """Piecewise-linear multiplier: 0 before ``start``, linear ramp over ``ramp_frac``, 1 until ``end``."""
    p = float(progress)
    if not math.isfinite(p) or p < float(start_frac) or p >= float(end_frac):
        return 0.0
    if float(ramp_frac) <= 0.0:
        return 1.0
    return float(min(1.0, max(0.0, (p - float(start_frac)) / float(ramp_frac))))


def parse_consistency_teacher(spec: str) -> str:
    """Validate ``ema:<shadow>`` and return the shadow name."""
    s = str(spec or "").strip()
    if not s.startswith(CONSISTENCY_TEACHER_PREFIX) or len(s) <= len(CONSISTENCY_TEACHER_PREFIX):
        raise ValueError(f"consistency.teacher must look like 'ema:<shadow_name>' (e.g. 'ema:swa_75'), got {spec!r}")
    return s[len(CONSISTENCY_TEACHER_PREFIX):]


def build_sample_mask(
    batch_datasets: Optional[Sequence[str]],
    allowed: Optional[Sequence[str]],
    batch_size: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """``[B]`` bool mask of clips whose dataset is in ``allowed`` (``None`` = all clips)."""
    if not allowed:
        return None
    allow = {str(a) for a in allowed}
    if batch_datasets is None:
        return torch.zeros(batch_size, dtype=torch.bool, device=device)
    names = [str(d) for d in batch_datasets]
    if len(names) != batch_size:
        raise ValueError(f"batch dataset list has {len(names)} entries for batch size {batch_size}")
    return torch.tensor([n in allow for n in names], dtype=torch.bool, device=device)


class TemporalConsistencyLoss(nn.Module):
    """Leak-free confidence-weighted soft mask-logit consistency (binary KL + multi-object KL)."""

    def __init__(
        self,
        temperature: float = 1.0,
        binary_weight: float = 1.0,
        multiclass_weight: float = 0.5,
        conf_thresh: float = 0.0,
        conf_power: float = 1.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {temperature}")
        if not (0.0 <= float(conf_thresh) < 1.0):
            raise ValueError(f"conf_thresh must be in [0, 1), got {conf_thresh}")
        if not math.isfinite(float(conf_power)) or float(conf_power) < 0.0:
            raise ValueError(f"conf_power must be finite and >= 0, got {conf_power}")
        if float(binary_weight) < 0.0 or float(multiclass_weight) < 0.0:
            raise ValueError("binary_weight / multiclass_weight must be >= 0")
        self.temperature = float(temperature)
        self.binary_weight = float(binary_weight)
        self.multiclass_weight = float(multiclass_weight)
        self.conf_thresh = float(conf_thresh)
        self.conf_power = float(conf_power)

    def _conf_weight(self, p: torch.Tensor) -> torch.Tensor:
        """Per-pixel confidence weight from teacher probabilities (``|2p-1|^gamma``, hard-gated)."""
        margin = (2.0 * p - 1.0).abs()
        w = margin.pow(self.conf_power) if self.conf_power > 0.0 else torch.ones_like(margin)
        if self.conf_thresh > 0.0:
            conf = torch.maximum(p, 1.0 - p)
            w = w * (conf >= self.conf_thresh).to(w.dtype)
        return w

    def forward(
        self,
        student_obj_logits: torch.Tensor,
        teacher_obj_logits: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        target_masks: Optional[torch.Tensor] = None,
        teacher_flip_unflipped_logits: Optional[torch.Tensor] = None,
        sample_mask: Optional[torch.Tensor] = None,
        seen_before: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        s_obj = student_obj_logits.float()  # [B, T, K, H, W]
        b, t, k, h, w = s_obj.shape
        device = s_obj.device
        zero = s_obj.sum() * 0.0

        vo = (
            torch.ones((b, k), dtype=torch.bool, device=device)
            if valid_objects is None
            else valid_objects.to(device=device, dtype=torch.bool)
        )
        if sample_mask is not None:
            vo = vo & sample_mask.to(device=device, dtype=torch.bool).view(b, 1)

        _seen, _sup, bt_mask, active_obj_flat, _tflat, _rbin, ignore_pix = _compute_supervision_masks(
            target_masks=target_masks,
            has_prompt=has_prompt,
            valid_objects=vo,
            b=b,
            t=t,
            k=k,
            h=h,
            w=w,
            device=device,
            seen_before=seen_before,
        )
        empty = {
            "loss_consistency": zero,
            "consistency_bin": zero.detach(),
            "consistency_mc": zero.detach(),
            "consistency_active_frac": zero.detach(),
            "consistency_mean_conf": zero.detach(),
        }
        if k == 0:
            return empty

        def _prep(x: torch.Tensor) -> torch.Tensor:
            xf = x.detach().float()
            _, _, _, hx, wx = xf.shape
            xf = xf.reshape(b * t, k, hx, wx)[bt_mask]
            if (hx, wx) != (h, w):
                xf = F.interpolate(xf, size=(h, w), mode="bilinear", align_corners=False)
            return xf.clamp(-30.0, 30.0)

        tau = self.temperature
        tau2 = tau * tau
        s_flat = s_obj.reshape(b * t, k, h, w)[bt_mask].clamp(-30.0, 30.0)
        if s_flat.shape[0] == 0:
            return empty
        t1 = _prep(teacher_obj_logits)
        t2 = _prep(teacher_flip_unflipped_logits) if teacher_flip_unflipped_logits is not None else None

        with torch.no_grad():
            p_bin = torch.sigmoid(t1 / tau)
            p_raw = torch.sigmoid(t1)
            if t2 is not None:
                p_bin = 0.5 * (p_bin + torch.sigmoid(t2 / tau))
                p_raw = 0.5 * (p_raw + torch.sigmoid(t2))
            valid_pix = (~ignore_pix).float().unsqueeze(1)  # [N, 1, H, W]
            active_4d = active_obj_flat.unsqueeze(-1).unsqueeze(-1)  # [N, K, 1, 1]
            w_bin = self._conf_weight(p_raw) * valid_pix * active_4d.float()  # [N, K, H, W]

        loss_bin = zero
        if self.binary_weight > 0.0:
            h_t = (torch.special.entr(p_bin) + torch.special.entr(1.0 - p_bin)).detach()
            bce = F.binary_cross_entropy_with_logits(s_flat / tau, p_bin, reduction="none")
            kl_bin = tau2 * (bce - h_t)
            loss_bin = (kl_bin * w_bin).sum() / w_bin.sum().clamp_min(1.0)

        loss_mc = zero
        if self.multiclass_weight > 0.0:
            neg = torch.full_like(s_flat, NEG_INF_LOGIT)
            zeros_bg = torch.zeros_like(s_flat[:, :1])
            s_mc = torch.cat([zeros_bg, torch.where(active_4d, s_flat / tau, neg)], dim=1)
            log_p_s = F.log_softmax(s_mc, dim=1)
            with torch.no_grad():
                t1_mc = torch.cat([zeros_bg, torch.where(active_4d, t1 / tau, neg)], dim=1)
                p_mc = F.softmax(t1_mc, dim=1)
                if t2 is not None:
                    t2_mc = torch.cat([zeros_bg, torch.where(active_4d, t2 / tau, neg)], dim=1)
                    p_mc = 0.5 * (p_mc + F.softmax(t2_mc, dim=1))
                h_mc = torch.special.entr(p_mc).sum(dim=1)
                # Compute confidence on unscaled (tau=1.0) teacher probabilities, matching w_bin's p_raw
                if tau != 1.0:
                    t1_mc_raw = torch.cat([zeros_bg, torch.where(active_4d, t1, neg)], dim=1)
                    p_mc_raw = F.softmax(t1_mc_raw, dim=1)
                    if t2 is not None:
                        t2_mc_raw = torch.cat([zeros_bg, torch.where(active_4d, t2, neg)], dim=1)
                        p_mc_raw = 0.5 * (p_mc_raw + F.softmax(t2_mc_raw, dim=1))
                else:
                    p_mc_raw = p_mc
                conf_mc = p_mc_raw.max(dim=1).values  # [N, H, W]
                w_mc = valid_pix.squeeze(1)
                if self.conf_power > 0.0:
                    # Rescale max-prob from [1/(k_act+1), 1] using per-frame active count (padding-invariant)
                    k_act = active_obj_flat.sum(dim=1).clamp_min(1).to(dtype=conf_mc.dtype).view(-1, 1, 1)
                    floor = 1.0 / (k_act + 1.0)
                    w_mc = w_mc * ((conf_mc - floor) / (1.0 - floor).clamp_min(1e-6)).clamp(0.0, 1.0).pow(
                        self.conf_power
                    )
                if self.conf_thresh > 0.0:
                    w_mc = w_mc * (conf_mc >= self.conf_thresh).to(w_mc.dtype)
                w_mc = w_mc * active_obj_flat.any(dim=1).float().view(-1, 1, 1)
            ce = -torch.where(p_mc > 0.0, p_mc * log_p_s, torch.zeros_like(log_p_s)).sum(dim=1)
            kl_mc = tau2 * (ce - h_mc)
            loss_mc = (kl_mc * w_mc).sum() / w_mc.sum().clamp_min(1.0)

        total = self.binary_weight * loss_bin + self.multiclass_weight * loss_mc
        with torch.no_grad():
            denom = (valid_pix * active_4d.float()).sum().clamp_min(1.0)
            active_frac = (w_bin > 0).float().sum() / denom
            mean_conf = w_bin.sum() / denom
        return {
            "loss_consistency": total,
            "consistency_bin": loss_bin.detach(),
            "consistency_mc": loss_mc.detach(),
            "consistency_active_frac": active_frac.detach(),
            "consistency_mean_conf": mean_conf.detach(),
        }


class EMATeacherRefresher:
    """Keep a frozen eager student copy synced to one ``MultiEMATracker`` shadow every N steps."""

    def __init__(self, teacher: nn.Module, shadow_name: str, refresh_every: int = 50) -> None:
        if int(refresh_every) < 1:
            raise ValueError(f"refresh_every must be >= 1, got {refresh_every}")
        self.teacher = teacher
        self.shadow_name = str(shadow_name)
        self.refresh_every = int(refresh_every)
        self.last_refresh_step: Optional[int] = None
        self.num_refreshes = 0
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def needs_refresh(self, step: int) -> bool:
        return self.last_refresh_step is None or (int(step) - int(self.last_refresh_step)) >= self.refresh_every

    @torch.no_grad()
    def refresh(self, step: int, ema_tracker: Any, raw_model: nn.Module) -> None:
        if ema_tracker is None or self.shadow_name not in list(getattr(ema_tracker, "names", [])):
            raise ValueError(
                f"consistency EMA teacher shadow {self.shadow_name!r} not tracked "
                f"(available: {list(getattr(ema_tracker, 'names', []))})"
            )
        sd = ema_tracker.export_state_dict(self.shadow_name, raw_model, cpu=False)
        tgt = self.teacher.state_dict()
        missing = [kk for kk in tgt.keys() if kk not in sd]
        if missing:
            raise KeyError(f"EMA shadow export missing {len(missing)} teacher keys, e.g. {missing[:3]}")
        for kk, dst in tgt.items():
            src = sd[kk]
            if src.shape != dst.shape:
                raise ValueError(f"EMA teacher shape mismatch for {kk}: {tuple(src.shape)} vs {tuple(dst.shape)}")
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        clear_fn = getattr(self.teacher, "clear_static_filter_cache", None)
        if callable(clear_fn):
            clear_fn()
        self.teacher.eval()
        self.last_refresh_step = int(step)
        self.num_refreshes += 1

    def maybe_refresh(self, step: int, ema_tracker: Any, raw_model: nn.Module) -> bool:
        if self.needs_refresh(step):
            self.refresh(step, ema_tracker, raw_model)
            return True
        return False

    def state_dict(self) -> Dict[str, Any]:
        return {"shadow_name": self.shadow_name, "last_refresh_step": self.last_refresh_step,
                "num_refreshes": self.num_refreshes}
