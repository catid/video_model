"""Gen 9 Phase-0 Free Inference Leap: `Eval-v3` `E2a` + `E3b` (`B4.3` Pass-1-Tracked `ROI-Zoom-v3`).

Strictly-causal, zero-recompute, training-free VOS inference drop-in implementing:
  - `E1`: Zero-recompute tube/Chunk-1 cache sharing + `2xB` batched H-Flip TTA (`0` eval recompiles).
  - `E2a`: Confidence-Weighted Clamped-Logit TTA (`C=5.0, beta=2.0`) + H-Flip self-consistency
    agreement damping (`IoU < 0.20 -> 0.5x` paste authority, `ROI-Guard 4`).
  - `E2b` (`B4.2`): Strictly-causal correlation-adaptive Forward-Filter `HMM-Bayes-v2` + Dual-Evidence
    Empty Gate (delegated directly to `apply_causal_hmm_bayes_v2`).
  - `E3b` (`B4.3`): Pass-1-Tracked `ROI-Zoom-v3` for `0 < a0 < 1.0%` tiny objects (`192/256/320`
    3-tier adaptive crops, `0.85/0.85/0.70` alphas, sequential causal Pass-1 box tracking with
    hysteresis snap + `1.25x` occlusion expansion capped at `384`, unified 1-pass `T`-frame
    zoomed object tube, and hardened 5-Gate `ROI-Guard-v3` including Guard 5 Snapped-Tube Center
    Consistency `>= 50%` FG inside the central `70%` of snapped boxes).
  - `E4`: Strictly-causal `512^2 + 640^2` (`0.35 / 0.65`) Multi-Scale TTA seamlessly composable
    with `B4.3` and `B4.2`.

References:
  - `b300_400m_scratch/docs/gen9_eval_v3_sav_breakthrough.md` (§2, §3, §4)
  - `b300_400m_scratch/docs/gen9a_screen_plan.md` (§2 `E0..E4`)
  - `b300_400m_scratch/docs/gen9_eval_v3_speed_and_train_vos_diff.md` (§5)

Invariants:
  - 100% strictly causal: frame `t` depends ONLY on `t=0` GT prompt + frames/predictions `0..t`.
  - Zero mutation to input tensors or legacy eval metric keys.
  - Zero eval Dynamo recompiles & zero dynamic-cache growth (`eval_eager_guard`).
  - Blackwell `sm_103` safe reductions and `HyenaND` `gridZ <= 65535` safe sub-batching.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import (
    combine_binary_hflip_tta,
    compute_custom_domain_aggregates,
)
from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import (
    _eval_roi_zoom_batch_v3,
    apply_causal_hmm_bayes_v2,
    combine_binary_hflip_tta_v3,
)
from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    dynamo_compile_count,
    snapshot_dynamic_caches,
)


# ---------------------------------------------------------------------------
# 1. Configuration & Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalV3B43Config:
    """Hyperparameters for `Eval-v3` `E1 + E2a + E2b (B4.2) + E3b (B4.3) + E4 (MS-640)`."""

    # E2a: Confidence-Weighted Clamped-Logit TTA + Guard 4 H-Flip Agreement Damping
    tta_fusion_mode: str = "conf_weighted_logit"
    tta_clamp_c: float = 5.0
    tta_beta: float = 2.0
    tta_batch_2x: bool = True
    tta_batch_2x_max_k: int = 8
    enable_roi_guard4: bool = True
    guard4_iou_thresh: float = 0.20
    guard4_damp_scale: float = 0.50

    # E3b (B4.3): Widened 3-Tier Tiny-Object Trigger (a0 < 1.0%)
    area_thresh: float = 0.0100
    ultra_area_thresh: float = 0.0020
    tiny_area_thresh: float = 0.0050
    crop_size_ultra: int = 192
    crop_size_tiny: int = 256
    crop_size_medium: int = 320
    crop_size_large: int = 352
    alpha_ultra: float = 0.85
    alpha_tiny: float = 0.85
    alpha_medium: float = 0.70
    alpha_large: float = 0.60
    max_crop_size: int = 384

    # E3b (B4.3): Causal Per-Frame Tracked Tube & Hysteresis Snap Guard
    snap_occ_thresh: float = 0.35
    snap_peak_thresh: float = 0.30
    snap_hysteresis_frac: float = 0.25
    snap_size_mult: float = 2.20
    occluded_expand_mult: float = 1.25
    peak_topk: int = 16

    # Hardened 5-Gate ROI-Guard-v3
    feather_px: int = 8
    border_reject_frac: float = 0.35
    guard2_min_base_px: float = 16.0
    guard2_min_inside_frac: float = 0.25
    guard3_min_occ_prob: float = 0.65
    guard3_min_base_inside: float = 4.0
    enable_roi_guard5: bool = True
    guard5_center_frac: float = 0.70
    guard5_min_center_fg_frac: float = 0.50

    # Zero-Recompute Cache Sharing & Composed S2L / B4.2 / MS-640 defaults
    enable_tube_cache_share: bool = True
    composed_s2l_min_area: float = 256.0
    hmm_v2_gamma: float = 0.75
    hmm_v2_c_lo: float = 0.55
    hmm_v2_c_hi: float = 0.90
    ms_scale_factor: float = 1.25
    ms_w512: float = 0.35
    ms_w640: float = 0.65


@dataclass(frozen=True)
class TrackedTubeSpec:
    """Strictly-causal per-clip `B4.3` tracked ROI trajectory across `t = 0 .. T-1`."""

    batch_idx: int
    area_frac: float
    base_s: int
    blend_alpha: float
    boxes: tuple[tuple[int, int, int, int], ...]
    snapped: tuple[bool, ...]
    snap_centers: tuple[tuple[float, float] | None, ...]
    states: tuple[str, ...]
    is_static: bool

    def cache_key(self) -> tuple[int, tuple[tuple[int, int, int, int], ...]]:
        return (int(self.batch_idx), self.boxes)


# ---------------------------------------------------------------------------
# 2. `E2a` Confidence-Weighted Clamped-Logit TTA + H-Flip Agreement Damping
# ---------------------------------------------------------------------------


def combine_hflip_tta_e2a(
    logits_orig: torch.Tensor,
    logits_flip_raw: torch.Tensor,
    *,
    occ_orig: torch.Tensor | None = None,
    occ_flip: torch.Tensor | None = None,
    fusion_mode: str = "conf_weighted_logit",
    clamp_c: float = 5.0,
    beta: float = 2.0,
    spatial_unflip: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Strictly-causal per-frame `E2a` H-Flip TTA combiner (`C=5.0, beta=2.0`).

    Modes:
      - `"conf_weighted_logit"` (default): delegates bit-identically to Gen 9
        `combine_binary_hflip_tta_v3` (`w_i = softmax(beta * occ_p_i * peak_p_i)` on
        clamped logits `[-C, C]`, strictly per frame `t`).
      - `"pixel_conf_clamped"`: pixelwise certainty weighting from `Eval-v3` speed diff:
        `w_i = 1 + beta * |tanh(0.5 * clamp(z_i, -C, C))|`, `z = (w1*z1 + w2*z2)/(w1 + w2)`.
      - `"clamped_logit"`: `0.5 * (clamp(z1, -C, C) + clamp(unflip(z2), -C, C))`.
      - `"prob_avg"`: bit-exact delegation to R14 `combine_binary_hflip_tta`.
    """
    mode = str(fusion_mode).strip().lower()
    if mode in ("conf_weighted_logit", "clamped_logit", "prob_avg"):
        return combine_binary_hflip_tta_v3(
            logits_orig,
            logits_flip_raw,
            occ_orig=occ_orig,
            occ_flip=occ_flip,
            fusion_mode=mode,
            clamp_c=clamp_c,
            beta=beta,
            spatial_unflip=spatial_unflip,
            eps=eps,
        )
    if mode != "pixel_conf_clamped":
        raise ValueError(
            f"Unknown fusion_mode={fusion_mode!r}; expected 'conf_weighted_logit', "
            f"'pixel_conf_clamped', 'clamped_logit', or 'prob_avg'"
        )
    c = max(1e-3, float(clamp_c))
    z1 = logits_orig.float().clamp(min=-c, max=c)
    z2 = (
        torch.flip(logits_flip_raw, dims=(-1,)).float()
        if spatial_unflip
        else logits_flip_raw.float()
    ).clamp(min=-c, max=c)
    b = max(0.0, float(beta))
    if b <= 0.0:
        return 0.5 * (z1 + z2)
    eff_b = b if z1.ndim >= 4 else min(1.0, b)
    w1 = 1.0 + eff_b * torch.tanh(0.5 * z1).abs()
    w2 = 1.0 + eff_b * torch.tanh(0.5 * z2).abs()
    return (w1 * z1 + w2 * z2) / (w1 + w2)


def compute_hflip_agreement_iou(
    logits_orig: torch.Tensor,
    logits_flip_unflipped: torch.Tensor,
    *,
    threshold: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly per-frame binary foreground IoU between unflipped H-Flip views.

    Returns `(iou, union)` over the trailing `(H, W)` spatial dimensions.
    When `union == 0` (both views agree empty), `iou` is set to `1.0` so mutual-empty
    agreement never triggers Guard 4 disagreement damping!
    """
    m1 = logits_orig.float() > float(threshold)
    m2 = logits_flip_unflipped.float() > float(threshold)
    inter = (m1 & m2).sum(dim=(-2, -1)).float()
    union = (m1 | m2).sum(dim=(-2, -1)).float()
    iou = torch.where(union > 0.0, inter / union.clamp_min(1.0), torch.ones_like(union))
    return iou, union


def _safe_eval_subbatch_size(
    eval_model: nn.Module,
    *,
    t_len: int,
    h: int,
    w: int,
    batch_2x_max_k: int,
    tta_hflip: bool,
) -> tuple[int, int]:
    """Return `(max_single_b, max_2x_b)` respecting `HyenaND` `gridZ <= 65535` & VRAM caps."""
    raw = getattr(eval_model, "_orig_mod", eval_model)
    raw = getattr(raw, "module", raw)
    d_model = int(getattr(getattr(raw, "config", None), "d_model", 2048))
    max_k = max(1, int(batch_2x_max_k))
    # For >512^2 (N_fft=128 path in hyena_nd.py), enforce hardware gridZ = B_eff * T * D <= 65535.
    if max(int(h), int(w)) > 512:
        max_single = max(1, 65535 // max(1, int(t_len) * d_model))
        max_2x = min(max_k, max_single // 2)
        return max_single, max_2x
    # For T >= 16 at 512^2, keep peak HBM comfortably bounded on single GPU.
    if int(t_len) >= 16:
        max_2x = max(1, min(max_k, 4))
        return max(4, max_2x * 2), max_2x
    return max(max_k, 16), max_k


def forward_tta_e2a(
    eval_model: nn.Module,
    frames: torch.Tensor,
    prompt_mask: torch.Tensor,
    amp_ctx_factory: Callable[[], Any],
    *,
    tta_hflip: bool = True,
    fusion_mode: str = "conf_weighted_logit",
    clamp_c: float = 5.0,
    beta: float = 2.0,
    batch_2x: bool = True,
    batch_2x_max_k: int = 8,
    orig_cached_pair: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    return_occ_pair: bool = False,
) -> tuple[Any, ...]:
    """Run eval forward with zero-recompute `orig_cached_pair` bypass & `2xB` batched `E2a` TTA.

    Returns `(z_out, o_out, z_orig, z_flip_unflipped)` (or 6-tuple adding `(o_orig, o_flip)` when
    `return_occ_pair=True`) so downstream `ROI-Guard 4` & multi-head comparators need ZERO extra
    model forwards.
    """
    B, T, _, H, W = frames.shape
    max_single_b, max_2x_b = _safe_eval_subbatch_size(
        eval_model,
        t_len=T,
        h=H,
        w=W,
        batch_2x_max_k=batch_2x_max_k,
        tta_hflip=tta_hflip,
    )

    def _run_chunked_single(
        fr_in: torch.Tensor, pm_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        n = int(fr_in.shape[0])
        if n <= max_single_b:
            with amp_ctx_factory():
                out = eval_model(fr_in, pm_in, return_aux=False)
            return out["mask_logits"], out.get("occ_logits")
        zs: list[torch.Tensor] = []
        os_: list[torch.Tensor] = []
        all_o = True
        for s0 in range(0, n, max_single_b):
            s1 = min(n, s0 + max_single_b)
            with amp_ctx_factory():
                out = eval_model(fr_in[s0:s1].contiguous(), pm_in[s0:s1].contiguous(), return_aux=False)
            zs.append(out["mask_logits"])
            oc = out.get("occ_logits")
            if oc is not None:
                os_.append(oc)
            else:
                all_o = False
        return torch.cat(zs, dim=0), (torch.cat(os_, dim=0) if (all_o and os_) else None)

    if not tta_hflip:
        if orig_cached_pair is not None:
            z1, o1 = orig_cached_pair
        else:
            z1, o1 = _run_chunked_single(frames, prompt_mask)
        if return_occ_pair:
            return z1, o1, z1, None, o1, None
        return z1, o1, z1, None

    if orig_cached_pair is not None:
        # Zero-recompute fast path: reuse cached unflipped forward, run ONLY flipped view (-50% compute!)
        z1, o1 = orig_cached_pair
        frames_f = torch.flip(frames, dims=(-1,)).contiguous()
        prompt_f = torch.flip(prompt_mask, dims=(-1,)).contiguous()
        z2, o2 = _run_chunked_single(frames_f, prompt_f)
        del frames_f, prompt_f
    elif batch_2x and max_2x_b >= 1 and B > 0:
        if B <= max_2x_b:
            fr_cat = torch.cat([frames, torch.flip(frames, dims=(-1,))], dim=0).contiguous()
            pm_cat = torch.cat([prompt_mask, torch.flip(prompt_mask, dims=(-1,))], dim=0).contiguous()
            with amp_ctx_factory():
                out_cat = eval_model(fr_cat, pm_cat, return_aux=False)
            z_all = out_cat["mask_logits"]
            o_all = out_cat.get("occ_logits")
            z1, z2 = z_all[:B], z_all[B:]
            if o_all is not None:
                o1, o2 = o_all[:B], o_all[B:]
            else:
                o1, o2 = None, None
            del fr_cat, pm_cat, out_cat
        else:
            z1_parts, z2_parts, o1_parts, o2_parts = [], [], [], []
            all_o = True
            for s0 in range(0, B, max_2x_b):
                s1 = min(B, s0 + max_2x_b)
                k = s1 - s0
                fr_s = frames[s0:s1]
                pm_s = prompt_mask[s0:s1]
                fr_cat = torch.cat([fr_s, torch.flip(fr_s, dims=(-1,))], dim=0).contiguous()
                pm_cat = torch.cat([pm_s, torch.flip(pm_s, dims=(-1,))], dim=0).contiguous()
                with amp_ctx_factory():
                    out_cat = eval_model(fr_cat, pm_cat, return_aux=False)
                z_all = out_cat["mask_logits"]
                o_all = out_cat.get("occ_logits")
                z1_parts.append(z_all[:k])
                z2_parts.append(z_all[k:])
                if o_all is not None:
                    o1_parts.append(o_all[:k])
                    o2_parts.append(o_all[k:])
                else:
                    all_o = False
                del fr_cat, pm_cat, out_cat
            z1 = torch.cat(z1_parts, dim=0)
            z2 = torch.cat(z2_parts, dim=0)
            o1 = torch.cat(o1_parts, dim=0) if (all_o and o1_parts) else None
            o2 = torch.cat(o2_parts, dim=0) if (all_o and o2_parts) else None
    else:
        z1, o1 = _run_chunked_single(frames, prompt_mask)
        frames_f = torch.flip(frames, dims=(-1,)).contiguous()
        prompt_f = torch.flip(prompt_mask, dims=(-1,)).contiguous()
        z2, o2 = _run_chunked_single(frames_f, prompt_f)
        del frames_f, prompt_f

    z2_unflip = torch.flip(z2, dims=(-1,))
    z_tta = combine_hflip_tta_e2a(
        z1,
        z2,
        occ_orig=o1,
        occ_flip=o2,
        fusion_mode=fusion_mode,
        clamp_c=clamp_c,
        beta=beta,
        spatial_unflip=True,
    ).to(dtype=z1.dtype)
    if o1 is not None and o2 is not None:
        o_tta: torch.Tensor | None = combine_hflip_tta_e2a(
            o1,
            o2,
            fusion_mode=fusion_mode,
            clamp_c=clamp_c,
            beta=beta,
            spatial_unflip=False,
        ).to(dtype=o1.dtype)
    else:
        o_tta = o1
    if return_occ_pair:
        return z_tta, o_tta, z1, z2_unflip, o1, o2
    return z_tta, o_tta, z1, z2_unflip


@torch.inference_mode()
def eval_multiscale_512_640_tta_e2a(
    raw_model: nn.Module,
    frames: torch.Tensor,
    prompt: torch.Tensor,
    z_512_tta: torch.Tensor,
    o_512_tta: torch.Tensor | None,
    amp_ctx_factory: Callable[[], Any],
    *,
    cfg: EvalV3B43Config | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Strictly-causal `512^2 + 640^2` (`0.35/0.65`) Multi-Scale `E2a` H-Flip TTA (`gridZ`-safe)."""
    c = cfg if cfg is not None else EvalV3B43Config()
    B, T, C, H, W = frames.shape
    H_hi = max(64, int(round((float(H) * float(c.ms_scale_factor)) / 16.0)) * 16)
    W_hi = max(64, int(round((float(W) * float(c.ms_scale_factor)) / 16.0)) * 16)

    fr_hi = (
        F.interpolate(
            frames.reshape(B * T, C, H, W).float(),
            size=(H_hi, W_hi),
            mode="bilinear",
            align_corners=False,
        )
        .to(dtype=frames.dtype)
        .view(B, T, C, H_hi, W_hi)
    )
    pm_4d = prompt.unsqueeze(1) if prompt.ndim == 3 else prompt
    pm_hi_f = F.interpolate(pm_4d.float(), size=(H_hi, W_hi), mode="bilinear", align_corners=False)
    pm_hi = (pm_hi_f >= 0.5).to(dtype=prompt.dtype)
    lost = (pm_4d.flatten(-2).sum(dim=-1) > 0.5) & (pm_hi.flatten(-2).sum(dim=-1) < 0.5)
    if bool(lost.any().item()):
        pm_nn = (F.interpolate(pm_4d.float(), size=(H_hi, W_hi), mode="nearest") >= 0.5).to(
            dtype=prompt.dtype
        )
        pm_hi = torch.where(lost.view(B, 1, 1, 1), pm_nn, pm_hi)
    if prompt.ndim == 3:
        pm_hi = pm_hi[:, 0]

    z_hi_tta, o_hi_tta, _, _ = forward_tta_e2a(
        raw_model,
        fr_hi,
        pm_hi,
        amp_ctx_factory,
        tta_hflip=True,
        fusion_mode=c.tta_fusion_mode,
        clamp_c=c.tta_clamp_c,
        beta=c.tta_beta,
        batch_2x=c.tta_batch_2x,
        batch_2x_max_k=c.tta_batch_2x_max_k,
    )
    z_hi_down = F.interpolate(
        z_hi_tta.reshape(B * T, 1, H_hi, W_hi).float(),
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    ).view(B, T, 1, H, W)
    z_ms = (float(c.ms_w512) * z_512_tta.float() + float(c.ms_w640) * z_hi_down).to(
        dtype=z_512_tta.dtype
    )
    if o_512_tta is not None and o_hi_tta is not None:
        o_ms: torch.Tensor | None = (
            float(c.ms_w512) * o_512_tta.float() + float(c.ms_w640) * o_hi_tta.float()
        ).to(dtype=o_512_tta.dtype)
    else:
        o_ms = o_512_tta
    return z_ms, o_ms


class _EvalV3E2aS2LWrapper(nn.Module):
    """Lightweight H-Flip TTA wrapper for `SAM2Long` using `E2a` `2xB` batched conf-weighted fusion."""

    def __init__(self, model: nn.Module, *, cfg: EvalV3B43Config) -> None:
        super().__init__()
        self.model = model
        self.cfg = cfg

    def forward(
        self,
        frames: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        z, o, _, _ = forward_tta_e2a(
            self.model,
            frames,
            prompt_mask,
            nullcontext,
            tta_hflip=True,
            fusion_mode=self.cfg.tta_fusion_mode,
            clamp_c=self.cfg.tta_clamp_c,
            beta=self.cfg.tta_beta,
            batch_2x=self.cfg.tta_batch_2x,
            batch_2x_max_k=self.cfg.tta_batch_2x_max_k,
        )
        out: dict[str, Any] = {"mask_logits": z}
        if o is not None:
            out["occ_logits"] = o
        return out


# ---------------------------------------------------------------------------
# 3. `E3b` (`B4.3`) Strictly-Causal Pass-1-Tracked `ROI-Zoom-v3`
# ---------------------------------------------------------------------------


def _ceil_mult16(val: float, *, min_val: int = 32, max_val: int | None = None) -> int:
    s = max(int(min_val), int(math.ceil(float(val) / 16.0) * 16))
    if max_val is not None:
        s = min(s, int(max_val))
    return max(1, int(s))


def _make_clamped_square_box(
    cy: float,
    cx: float,
    side: int,
    H: int,
    W: int,
) -> tuple[int, int, int, int]:
    """Build a square `[y0, y1) x [x0, x1)` box centered near `(cy, cx)`, clamped to `[0, H]x[0, W]`."""
    s = max(1, min(int(side), int(H), int(W)))
    y0 = int(round(float(cy) - 0.5 * float(s)))
    x0 = int(round(float(cx) - 0.5 * float(s)))
    y0 = max(0, min(int(H) - s, y0))
    x0 = max(0, min(int(W) - s, x0))
    return (y0, y0 + s, x0, x0 + s)


def _select_b43_tier(area_frac: float, cfg: EvalV3B43Config, *, min_hw: int) -> tuple[int, float]:
    """Select exact `B4.3` 3-tier `(base_s, blend_alpha)` strictly from `t=0` prompt area fraction."""
    af = float(area_frac)
    if af < float(cfg.ultra_area_thresh):
        raw_s, alpha = int(cfg.crop_size_ultra), float(cfg.alpha_ultra)
    elif af < float(cfg.tiny_area_thresh):
        raw_s, alpha = int(cfg.crop_size_tiny), float(cfg.alpha_tiny)
    elif af < 0.0100:
        raw_s, alpha = int(cfg.crop_size_medium), float(cfg.alpha_medium)
    else:
        raw_s, alpha = int(cfg.crop_size_large), float(cfg.alpha_large)
    base_s = min(raw_s, int(min_hw))
    return max(1, base_s), alpha


def _soft_peak_centroid_and_bbox(
    logits_hw: torch.Tensor,
    *,
    peak_topk: int = 16,
) -> tuple[float, float, float, int, int]:
    """Compute `(peak_t, cy_t, cx_t, bh_t, bw_t)` strictly from a single `(H, W)` logit map.

    - `peak_t = sigmoid(max(logits_hw))` via `torch.topk(..., sorted=True)` (Blackwell-safe!).
    - Plateau-safe soft peak centroid `(cy_t, cx_t)`:
      - When logits have a distinct peak (`z_top[0] - z_top[-1] >= 1e-3`), computes the exact
        probability-weighted mean of the top-`k` logit pixels (avoids BF16 `sigmoid` saturation!).
      - When logits hit a flat/clamped plateau (e.g. `E2a` clamped-logit `C=5.0` where dozens of
        object-core pixels tie at `+5.0`!), computes the probability-weighted mean over the tied
        plateau `logits_hw >= z_top[0] - 1e-3` so `topk` tie-breaking NEVER biases toward the
        top row of the object!
    - `(bh_t, bw_t)` = bounding box of `prob_hw >= 0.5` when non-empty, else bbox of the peak
      support so dim `0.30 <= peak_t < 0.50` targets always yield a tight valid extent.
    """
    H, W = int(logits_hw.shape[-2]), int(logits_hw.shape[-1])
    z_f = logits_hw.float()
    p_hw = torch.sigmoid(z_f)
    z_flat = z_f.reshape(-1)
    k = max(1, min(int(peak_topk), int(z_flat.numel())))
    top_z, top_idx = torch.topk(z_flat, k=k, dim=0, largest=True, sorted=True)
    z_max = float(top_z[0].item())
    peak_t = float(torch.sigmoid(top_z[0]).item())

    # Plateau guard (critical for E2a clamped-logit C=5.0 outputs & BF16-saturated cores!):
    is_plateau = k > 1 and (z_max - float(top_z[-1].item())) < 1e-3
    if is_plateau:
        py, px = torch.where(z_f >= (z_max - 1e-3))
        if py.numel() > 0:
            cy_t = float(py.float().mean().item())
            cx_t = float(px.float().mean().item())
        else:
            cy_t = float((top_idx[0] // W).item())
            cx_t = float((top_idx[0] % W).item())
        support_y, support_x = py, px
    else:
        # Filter top-k to peak-consistent foreground support so ultra-tiny 1x1 / 2x2 targets
        # (< 16 px) are NEVER pulled toward row-0 background tie-break pixels!
        top_p = torch.sigmoid(top_z)
        keep = (top_z >= (z_max - 1.5)) & (top_p >= (0.5 * peak_t))
        keep[0] = True
        kept_p = top_p[keep]
        kept_idx = top_idx[keep]
        support_y = kept_idx // W
        support_x = kept_idx % W
        w_sum = float(kept_p.sum().item())
        if w_sum > 1e-8:
            cy_t = float((kept_p * support_y.float()).sum().item() / w_sum)
            cx_t = float((kept_p * support_x.float()).sum().item() / w_sum)
        else:
            cy_t = float(support_y[0].item())
            cx_t = float(support_x[0].item())

    fg = p_hw >= 0.5
    ys, xs = torch.where(fg)
    if ys.numel() > 0:
        bh_t = int(ys.max().item()) - int(ys.min().item()) + 1
        bw_t = int(xs.max().item()) - int(xs.min().item()) + 1
    elif support_y.numel() > 0:
        bh_t = int(support_y.max().item()) - int(support_y.min().item()) + 1
        bw_t = int(support_x.max().item()) - int(support_x.min().item()) + 1
    else:
        bh_t = 1
        bw_t = 1
    return peak_t, cy_t, cx_t, max(1, bh_t), max(1, bw_t)


def _occ_prob_scalar(occ_logits: torch.Tensor | None, b_idx: int, t_idx: int) -> float:
    if occ_logits is None:
        return 1.0
    return float(torch.sigmoid(occ_logits[b_idx, t_idx].float().reshape(())).item())


@torch.inference_mode()
def build_causal_tracked_roi_tubes(
    prompt_mask: torch.Tensor,
    base_mask_logits: torch.Tensor,
    base_occ_logits: torch.Tensor | None,
    *,
    cfg: EvalV3B43Config | None = None,
) -> list[TrackedTubeSpec]:
    """Build strictly-causal `B4.3` tracked ROI box trajectories (`t = 0 .. T-1`) for tiny clips.

    Causality guarantee:
      - Trigger & `box[b, 0]` depend strictly on `prompt_mask[b]` (`t=0` GT prompt ONLY).
      - Each `box[b, t]` (`t >= 1`) depends strictly on `box[b, t-1]`, `base_mask_logits[b, t]`,
        and `base_occ_logits[b, t]` — ZERO lookahead to any `t' > t`!
    """
    from second_opt.vos.train_vos import _compute_roi_crop_box, _mask_bbox_and_center

    c = cfg if cfg is not None else EvalV3B43Config()
    B, T, _, H, W = base_mask_logits.shape
    if B == 0 or T < 2:
        return []

    prompt_4d = prompt_mask.unsqueeze(1) if prompt_mask.ndim == 3 else prompt_mask
    p0_bool = prompt_4d[:, 0] > 0.5  # (B, H, W)
    area_px = p0_bool.sum(dim=(-2, -1)).float()
    area_frac = area_px / float(max(1, H * W))
    active_mask = (area_px >= 1.0) & (area_frac < float(c.area_thresh))
    active_indices = [int(i) for i in active_mask.nonzero(as_tuple=False).flatten().cpu().tolist()]
    if not active_indices:
        return []

    min_hw = min(int(H), int(W))
    eff_max_s = min(int(c.max_crop_size), min_hw)
    tubes: list[TrackedTubeSpec] = []

    for b in active_indices:
        bb0 = _mask_bbox_and_center(p0_bool[b])
        if bb0 is None:
            continue
        by0, by1, bx0, bx1, cy0, cx0 = bb0
        af = float(area_frac[b].item())
        base_s, alpha_b = _select_b43_tier(af, c, min_hw=min_hw)
        eff_clip_max_s = max(base_s, eff_max_s)

        box0 = _compute_roi_crop_box(cy0, cx0, by1 - by0 + 1, bx1 - bx0 + 1, base_s, H, W)
        boxes: list[tuple[int, int, int, int]] = [box0]
        snapped: list[bool] = [False]
        snap_centers: list[tuple[float, float] | None] = [None]
        states: list[str] = ["prompt_t0"]

        prev_box = box0
        for t in range(1, T):
            py0, py1, px0, px1 = prev_box
            prev_s = py1 - py0
            prev_cy = 0.5 * float(py0 + py1)
            prev_cx = 0.5 * float(px0 + px1)

            occ_t = _occ_prob_scalar(base_occ_logits, b, t)
            if occ_t < float(c.snap_occ_thresh):
                # Pass-1 occluded -> skip full-frame peak scan and widen search window 1.25x (capped at 384)!
                exp_s = _ceil_mult16(
                    float(c.occluded_expand_mult) * float(prev_s),
                    min_val=base_s,
                    max_val=eff_clip_max_s,
                )
                box_t = _make_clamped_square_box(prev_cy, prev_cx, exp_s, H, W)
                boxes.append(box_t)
                snapped.append(False)
                snap_centers.append(None)
                states.append("occluded_expand")
                prev_box = box_t
                continue

            peak_t, cy_t, cx_t, bh_t, bw_t = _soft_peak_centroid_and_bbox(
                base_mask_logits[b, t, 0], peak_topk=c.peak_topk
            )
            dist_t = max(abs(cy_t - prev_cy), abs(cx_t - prev_cx))

            visible_pass1 = peak_t >= float(c.snap_peak_thresh)
            if visible_pass1 and dist_t > (float(c.snap_hysteresis_frac) * float(base_s)):
                # Hysteresis Snap: dead-center box[b, t] on (cy_t, cx_t) with adaptive clamped size!
                raw_s = max(float(base_s), float(c.snap_size_mult) * float(max(bh_t, bw_t)))
                s_t = _ceil_mult16(raw_s, min_val=base_s, max_val=eff_clip_max_s)
                box_t = _make_clamped_square_box(cy_t, cx_t, s_t, H, W)
                did_snap = box_t != prev_box
                boxes.append(box_t)
                snapped.append(did_snap)
                snap_centers.append((cy_t, cx_t) if did_snap else None)
                states.append("snapped" if did_snap else "steady_clamped")
                prev_box = box_t
            elif visible_pass1:
                # Steady target inside hysteresis deadzone -> exact static box (zero jitter on smooth clips!)
                boxes.append(prev_box)
                snapped.append(False)
                snap_centers.append(None)
                states.append("steady")
            else:
                # Pass-1 occluded / uncertain -> widen search window 1.25x around prev center, capped at 384!
                exp_s = _ceil_mult16(
                    float(c.occluded_expand_mult) * float(prev_s),
                    min_val=base_s,
                    max_val=eff_clip_max_s,
                )
                box_t = _make_clamped_square_box(prev_cy, prev_cx, exp_s, H, W)
                boxes.append(box_t)
                snapped.append(False)
                snap_centers.append(None)
                states.append("occluded_expand")
                prev_box = box_t

        boxes_tup = tuple(boxes)
        tubes.append(
            TrackedTubeSpec(
                batch_idx=b,
                area_frac=af,
                base_s=base_s,
                blend_alpha=alpha_b,
                boxes=boxes_tup,
                snapped=tuple(snapped),
                snap_centers=tuple(snap_centers),
                states=tuple(states),
                is_static=all(bx == box0 for bx in boxes_tup),
            )
        )

    return tubes


def _build_tube_frames_and_prompt(
    frames: torch.Tensor,
    prompt_4d: torch.Tensor,
    tube: TrackedTubeSpec,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop & upsample `[T, 3, H, W]` tracked object tube + `[1, H, W]` `t=0` prompt crop."""
    from second_opt.vos.train_vos import _upsample_prompt_crop

    _, T, _, H, W = frames.shape
    b = tube.batch_idx
    y0_0, y1_0, x0_0, x1_0 = tube.boxes[0]
    pm_up = _upsample_prompt_crop(prompt_4d[b : b + 1, :, y0_0:y1_0, x0_0:x1_0], (H, W)).to(
        dtype=frames.dtype
    )
    if tube.is_static:
        # Fast batched 1-call resize for smooth static tubes!
        fr_up = F.interpolate(
            frames[b, :, :, y0_0:y1_0, x0_0:x1_0].float(),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        ).to(dtype=frames.dtype)
        return fr_up, pm_up

    fr_steps: list[torch.Tensor] = []
    for t in range(T):
        y0, y1, x0, x1 = tube.boxes[t]
        fr_t = F.interpolate(
            frames[b, t : t + 1, :, y0:y1, x0:x1].float(),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        ).to(dtype=frames.dtype)
        fr_steps.append(fr_t[0])
    return torch.stack(fr_steps, dim=0), pm_up


def _guard5_center_slice(
    box: tuple[int, int, int, int],
    snap_center: tuple[float, float] | None,
    *,
    center_frac: float,
) -> tuple[int, int, int, int]:
    """Compute `(cy_lo, cy_hi, cx_lo, cx_hi)` of the central `center_frac` (`70%`) region inside `box`.

    For interior boxes where `snap_center` equals the box midpoint, this equals the exact symmetric
    central `70%` (`[0.15*sh : 0.85*sh, 0.15*sw : 0.85*sw]`). For image-boundary-clamped boxes
    where the snapped target legitimately sits near an image edge, centering the `70%` window on
    `snap_center` avoids false rejection of real image-edge objects while still rejecting opposite-
    edge distractors!
    """
    y0, y1, x0, x1 = box
    sh, sw = y1 - y0, x1 - x0
    half_f = 0.5 * max(0.05, min(1.0, float(center_frac)))
    if snap_center is not None:
        ry = max(0.0, min(float(sh - 1), float(snap_center[0]) - float(y0)))
        rx = max(0.0, min(float(sw - 1), float(snap_center[1]) - float(x0)))
    else:
        ry = 0.5 * float(sh)
        rx = 0.5 * float(sw)
    cy_lo = max(0, int(round(ry - half_f * float(sh))))
    cy_hi = min(sh, max(cy_lo + 1, int(round(ry + half_f * float(sh)))))
    cx_lo = max(0, int(round(rx - half_f * float(sw))))
    cx_hi = min(sw, max(cx_lo + 1, int(round(rx + half_f * float(sw)))))
    return cy_lo, cy_hi, cx_lo, cx_hi


@torch.inference_mode()
def eval_roi_zoom_v3_b43(
    eval_model: nn.Module,
    frames: torch.Tensor,
    prompt_mask: torch.Tensor,
    base_mask_logits: torch.Tensor,
    base_occ_logits: torch.Tensor | None,
    amp_ctx_factory: Callable[[], Any],
    *,
    cfg: EvalV3B43Config | None = None,
    tta_hflip: bool = True,
    orig_tube_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    tta_tube_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]] | None = None,
    return_debug: bool = False,
) -> tuple[Any, ...]:
    """`E3b` (`B4.3`) Strictly-Causal Pass-1-Tracked 1-Pass `ROI-Zoom-v3` with 5-Gate `ROI-Guard-v3`.

    Never mutates `frames`, `prompt_mask`, `base_mask_logits`, or `base_occ_logits`.
    Returns `(out_logits, out_occ, stats)` (or `(out_logits, out_occ, stats, tubes)` if `return_debug`).
    """
    from second_opt.vos.train_vos import _make_cosine_feather_2d

    c = cfg if cfg is not None else EvalV3B43Config()
    B, T, _, H, W = frames.shape
    stats: dict[str, int] = {
        "active_clips": 0,
        "static_tubes": 0,
        "dynamic_tubes": 0,
        "snapped_frames": 0,
        "occluded_expand_frames": 0,
        "pasted_frames": 0,
        "guard1_rejects": 0,
        "guard2_rejects": 0,
        "guard3_rejects": 0,
        "guard4_damped_frames": 0,
        "guard5_rejects": 0,
        "orig_tube_cache_hits": 0,
        "tta_tube_cache_hits": 0,
        "tube_forward_calls": 0,
        "tube_frame_forwards": 0,
    }
    if B == 0 or T <= 1:
        return (base_mask_logits, base_occ_logits, stats, []) if return_debug else (base_mask_logits, base_occ_logits, stats)

    tubes = build_causal_tracked_roi_tubes(prompt_mask, base_mask_logits, base_occ_logits, cfg=c)
    if not tubes:
        return (base_mask_logits, base_occ_logits, stats, []) if return_debug else (base_mask_logits, base_occ_logits, stats)

    stats["active_clips"] = len(tubes)
    for tb in tubes:
        if tb.is_static:
            stats["static_tubes"] += 1
        else:
            stats["dynamic_tubes"] += 1
        stats["snapped_frames"] += sum(1 for flg in tb.snapped[1:] if flg)
        stats["occluded_expand_frames"] += sum(1 for st in tb.states[1:] if st == "occluded_expand")

    prompt_4d = prompt_mask.unsqueeze(1) if prompt_mask.ndim == 3 else prompt_mask
    out_logits = base_mask_logits.clone()
    out_occ = base_occ_logits.clone() if base_occ_logits is not None else None

    # Partition active tubes into cache hits, orig-shared TTA misses (-50% compute!), and fresh misses.
    tube_res: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]] = {}
    miss_shared_fr: list[torch.Tensor] = []
    miss_shared_pm: list[torch.Tensor] = []
    miss_shared_tb: list[TrackedTubeSpec] = []
    miss_shared_orig: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    miss_fresh_fr: list[torch.Tensor] = []
    miss_fresh_pm: list[torch.Tensor] = []
    miss_fresh_tb: list[TrackedTubeSpec] = []

    use_cache = bool(c.enable_tube_cache_share)
    for tb in tubes:
        ckey = tb.cache_key()
        if use_cache and tta_hflip and tta_tube_cache is not None and ckey in tta_tube_cache:
            tube_res[tb.batch_idx] = tta_tube_cache[ckey]
            stats["tta_tube_cache_hits"] += 1
            continue
        if use_cache and (not tta_hflip) and orig_tube_cache is not None and ckey in orig_tube_cache:
            z1_c, o1_c = orig_tube_cache[ckey]
            tube_res[tb.batch_idx] = (z1_c, o1_c, z1_c, None)
            stats["orig_tube_cache_hits"] += 1
            continue

        fr_tb, pm_tb = _build_tube_frames_and_prompt(frames, prompt_4d, tb)
        if use_cache and tta_hflip and orig_tube_cache is not None and ckey in orig_tube_cache:
            miss_shared_fr.append(fr_tb)
            miss_shared_pm.append(pm_tb)
            miss_shared_tb.append(tb)
            miss_shared_orig.append(orig_tube_cache[ckey])
            stats["orig_tube_cache_hits"] += 1
        else:
            miss_fresh_fr.append(fr_tb)
            miss_fresh_pm.append(pm_tb)
            miss_fresh_tb.append(tb)

    if miss_shared_tb:
        fr_s = torch.stack(miss_shared_fr, dim=0).contiguous()
        pm_s = torch.stack(miss_shared_pm, dim=0).contiguous()
        z1_s = torch.stack([p[0] for p in miss_shared_orig], dim=0)
        o1_s = (
            torch.stack([p[1] for p in miss_shared_orig], dim=0)
            if all(p[1] is not None for p in miss_shared_orig)
            else None
        )
        z_out_s, o_out_s, z1_ret_s, z2u_s = forward_tta_e2a(
            eval_model,
            fr_s,
            pm_s,
            amp_ctx_factory,
            tta_hflip=True,
            fusion_mode=c.tta_fusion_mode,
            clamp_c=c.tta_clamp_c,
            beta=c.tta_beta,
            batch_2x=c.tta_batch_2x,
            batch_2x_max_k=c.tta_batch_2x_max_k,
            orig_cached_pair=(z1_s, o1_s),
        )
        stats["tube_forward_calls"] += 1
        stats["tube_frame_forwards"] += int(len(miss_shared_tb) * T)  # Flipped view ONLY!
        for k_i, tb in enumerate(miss_shared_tb):
            entry = (
                z_out_s[k_i].detach(),
                o_out_s[k_i].detach() if o_out_s is not None else None,
                z1_ret_s[k_i].detach() if z1_ret_s is not None else None,
                z2u_s[k_i].detach() if z2u_s is not None else None,
            )
            tube_res[tb.batch_idx] = entry
            if use_cache and tta_tube_cache is not None:
                tta_tube_cache[tb.cache_key()] = entry

    if miss_fresh_tb:
        fr_f = torch.stack(miss_fresh_fr, dim=0).contiguous()
        pm_f = torch.stack(miss_fresh_pm, dim=0).contiguous()
        z_out_f, o_out_f, z1_ret_f, z2u_f, o1_ret_f, _o2_ret_f = forward_tta_e2a(
            eval_model,
            fr_f,
            pm_f,
            amp_ctx_factory,
            tta_hflip=tta_hflip,
            fusion_mode=c.tta_fusion_mode,
            clamp_c=c.tta_clamp_c,
            beta=c.tta_beta,
            batch_2x=c.tta_batch_2x,
            batch_2x_max_k=c.tta_batch_2x_max_k,
            return_occ_pair=True,
        )
        stats["tube_forward_calls"] += 1
        stats["tube_frame_forwards"] += int(len(miss_fresh_tb) * T * (2 if tta_hflip else 1))
        for k_i, tb in enumerate(miss_fresh_tb):
            entry = (
                z_out_f[k_i].detach(),
                o_out_f[k_i].detach() if o_out_f is not None else None,
                z1_ret_f[k_i].detach() if z1_ret_f is not None else None,
                z2u_f[k_i].detach() if z2u_f is not None else None,
            )
            tube_res[tb.batch_idx] = entry
            if use_cache:
                if orig_tube_cache is not None and z1_ret_f is not None:
                    orig_tube_cache[tb.cache_key()] = (
                        z1_ret_f[k_i].detach(),
                        o1_ret_f[k_i].detach() if o1_ret_f is not None else None,
                    )
                if tta_hflip and tta_tube_cache is not None:
                    tta_tube_cache[tb.cache_key()] = entry

    # Hardened 5-Gate ROI-Guard-v3 paste for every active clip & frame t = 1 .. T-1
    for tb in tubes:
        b = tb.batch_idx
        bz, bo, bz1, bz2u = tube_res[b]
        for t in range(1, T):
            box = tb.boxes[t]
            y0, y1, x0, x1 = box
            sh, sw = y1 - y0, x1 - x0
            roi_crop = F.interpolate(
                bz[t : t + 1].float(), size=(sh, sw), mode="bilinear", align_corners=False
            )[0, 0]
            roi_bin = roi_crop > 0.0
            roi_area = float(roi_bin.sum().item())

            # Guard 1: reject crops with >35% predicted foreground touching an interior crop border
            if roi_area > 0.0:
                bw_strip = min(2, sh, sw)
                bmask = torch.zeros((sh, sw), device=roi_bin.device, dtype=torch.bool)
                if y0 > 0:
                    bmask[:bw_strip, :] = True
                if y1 < H:
                    bmask[sh - bw_strip :, :] = True
                if x0 > 0:
                    bmask[:, :bw_strip] = True
                if x1 < W:
                    bmask[:, sw - bw_strip :] = True
                if bool(bmask.any().item()):
                    if (float((roi_bin & bmask).sum().item()) / roi_area) > float(c.border_reject_frac):
                        stats["guard1_rejects"] += 1
                        continue

            # Guard 2: reject when Pass-1 confidently tracks object outside ROI box
            base_bin = base_mask_logits[b, t, 0] > 0.0
            base_total = float(base_bin.sum().item())
            base_inside = float(base_bin[y0:y1, x0:x1].sum().item())
            if base_total >= float(c.guard2_min_base_px) and (base_inside / base_total) < float(
                c.guard2_min_inside_frac
            ):
                stats["guard2_rejects"] += 1
                continue

            # Guard 3: false-occlusion guard
            base_occ_p = _occ_prob_scalar(base_occ_logits, b, t)
            if (
                base_occ_p >= float(c.guard3_min_occ_prob)
                and base_inside >= float(c.guard3_min_base_inside)
                and roi_area == 0.0
            ):
                stats["guard3_rejects"] += 1
                continue

            # Guard 5 (`B4.3`): Snapped-Tube Center Consistency — on snapped frames (box[t] != box[t-1]),
            # require >= 50% of predicted foreground inside the central 70% of box[b, t]!
            if c.enable_roi_guard5 and tb.snapped[t] and roi_area > 0.0:
                cy_lo, cy_hi, cx_lo, cx_hi = _guard5_center_slice(
                    box, tb.snap_centers[t], center_frac=c.guard5_center_frac
                )
                center_fg = float(roi_bin[cy_lo:cy_hi, cx_lo:cx_hi].sum().item())
                if (center_fg / roi_area) < float(c.guard5_min_center_fg_frac):
                    stats["guard5_rejects"] += 1
                    continue

            eff_alpha = float(tb.blend_alpha)

            # Guard 4 (`E2a`): H-Flip Self-Consistency Agreement Damping (IoU < 0.20 -> 0.5x alpha!)
            if c.enable_roi_guard4 and tta_hflip and bz1 is not None and bz2u is not None:
                iou_t, union_t = compute_hflip_agreement_iou(bz1[t : t + 1], bz2u[t : t + 1])
                if float(union_t.reshape(()).item()) > 0.0 and float(iou_t.reshape(()).item()) < float(
                    c.guard4_iou_thresh
                ):
                    eff_alpha *= float(c.guard4_damp_scale)
                    stats["guard4_damped_frames"] += 1

            w2d = _make_cosine_feather_2d(y0, y1, x0, x1, H, W, c.feather_px, frames.device)
            eff_w = eff_alpha * w2d
            base_crop = base_mask_logits[b, t, 0, y0:y1, x0:x1].float()
            out_logits[b, t, 0, y0:y1, x0:x1] = ((1.0 - eff_w) * base_crop + eff_w * roi_crop).to(
                dtype=out_logits.dtype
            )
            if out_occ is not None and bo is not None and base_occ_logits is not None:
                roi_occ_v = float(bo[t].float().reshape(()).item())
                w_occ = 0.5 * eff_alpha
                b_occ_f = base_occ_logits[b, t].float()
                out_occ[b, t] = ((1.0 - w_occ) * b_occ_f + w_occ * roi_occ_v).to(dtype=out_occ.dtype)
            stats["pasted_frames"] += 1

    if return_debug:
        return out_logits, out_occ, stats, tubes
    return out_logits, out_occ, stats


# ---------------------------------------------------------------------------
# 4. Composed `S2L + B4.3` Drop-In & Production / Comparator Evaluators
# ---------------------------------------------------------------------------


@torch.inference_mode()
def run_composed_s2l_b43_on_batch(
    raw_model: nn.Module,
    frames: torch.Tensor,
    prompt: torch.Tensor,
    base_z: torch.Tensor,
    base_o: torch.Tensor | None,
    amp_ctx_factory: Callable[[], Any],
    *,
    cfg: EvalV3B43Config | None = None,
    tta_hflip: bool = True,
    use_s2l: bool = True,
    s2l_wrapper: nn.Module | None = None,
    orig_tube_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    tta_tube_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, int]]:
    """Run strictly-causal `SAM2Long` (for `p0 >= 256 px`) + `B4.3` Tracked `ROI-Zoom-v3` (`a0 < 1.0%`)."""
    from second_opt.vos.train_vos import _eval_sam2long_batch

    c = cfg if cfg is not None else EvalV3B43Config()
    z_merged = base_z
    o_merged = base_o
    if use_s2l:
        eval_s2l_mod = (
            s2l_wrapper
            if s2l_wrapper is not None
            else (_EvalV3E2aS2LWrapper(raw_model, cfg=c) if tta_hflip else raw_model)
        )
        s2l_out = _eval_sam2long_batch(
            eval_s2l_mod,
            frames,
            base_z,
            base_o,
            amp_ctx_factory,
            return_occ=True,
        )
        assert isinstance(s2l_out, tuple)
        z_s2l, o_s2l = s2l_out
        p0_comp = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
        p0_area_px = (p0_comp[:, 0] > 0.5).sum(dim=(-2, -1)).float()
        use_s2l_b = p0_area_px >= float(c.composed_s2l_min_area)
        z_merged = torch.where(use_s2l_b.view(-1, 1, 1, 1, 1), z_s2l, base_z)
        if base_o is not None and o_s2l is not None:
            o_merged = torch.where(use_s2l_b.view(-1, *([1] * (base_o.ndim - 1))), o_s2l, base_o)
        else:
            o_merged = o_s2l if o_s2l is not None else base_o

    z_out, o_out, stats = eval_roi_zoom_v3_b43(
        raw_model,
        frames,
        prompt,
        z_merged,
        o_merged,
        amp_ctx_factory,
        cfg=c,
        tta_hflip=tta_hflip,
        orig_tube_cache=orig_tube_cache,
        tta_tube_cache=tta_tube_cache,
    )
    return z_out, o_out, stats


def _summarize_vos_acc(
    acc: Any,
    *,
    dataset_clip_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    s = acc.summarize()
    per_ds = s.get("per_dataset", {})
    aggs = compute_custom_domain_aggregates(per_ds, dataset_clip_counts=dataset_clip_counts)
    return {
        "jf": round(float(s.get("J_and_F", 0.0)), 6),
        "j": round(float(s.get("J", 0.0)), 6),
        "f": round(float(s.get("F", 0.0)), 6),
        "micro_jf": round(float(s.get("micro_JF", 0.0)), 6),
        "m24_no_aot_fred_jf": round(float(aggs["m24_no_aot_fred_jf"]), 6),
        "m23_multiclip_jf": round(float(aggs["m23_multiclip_jf"]), 6),
        "occ_acc": round(float(s.get("occ_acc", 0.0)), 6),
        "occ_f1": round(float(s.get("occ_f1", 0.0)), 6),
        "per_dataset_jf": {k: round(float(v.get("JF", 0.0)), 6) for k, v in per_ds.items()},
    }


@torch.inference_mode()
def evaluate_eval_v3_b43_production_batches(
    model: nn.Module,
    val_loader: Any,
    dataset_names: Sequence[str],
    *,
    dataset_clip_counts: Mapping[str, int] | None = None,
    device: torch.device | str = "cuda",
    amp_dtype: torch.dtype | None = torch.bfloat16,
    threshold: float = 0.5,
    use_ms640: bool = True,
    use_s2l: bool = True,
    cfg: EvalV3B43Config | None = None,
) -> dict[str, Any]:
    """Single-path production `Eval-v3` (`E1 + E2a + E2b B4.2 + E3b B4.3` + optional `E4 MS-640`).

    Designed as a zero-recompute, `0`-recompile drop-in for `walnut` & Gen 9B checkpoints!
    Runs strictly inside `eval_eager_guard(raw_model)` with `2xB` batched H-Flip TTA and 1-pass
    `B4.3` tracked object tubes.
    """
    from second_opt.vos.metrics import (
        VOSMetricAccumulator,
        build_gt_boundary_cache,
        compute_vos_frame_jf_torch,
    )

    c = cfg if cfg is not None else EvalV3B43Config()
    dev = torch.device(device)
    raw_model = getattr(model, "_orig_mod", model)
    raw_model = getattr(raw_model, "module", raw_model)
    was_training = raw_model.training
    raw_model.eval()

    ds_list = list(dataset_names)
    acc_b43_hmm_v2 = VOSMetricAccumulator(ds_list, threshold=threshold)
    acc_b43_raw = VOSMetricAccumulator(ds_list, threshold=threshold)
    s2l_wrapper = _EvalV3E2aS2LWrapper(raw_model, cfg=c)
    s2l_wrapper.eval()

    def _amp_ctx() -> Any:
        if amp_dtype is not None and dev.type == "cuda":
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return nullcontext()

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    agg_stats: dict[str, int] = {}
    n_batches = 0
    n_clips = 0
    c_before = dynamo_compile_count()
    cache_before, _ = snapshot_dynamic_caches(raw_model)
    _sync()
    t0 = time.perf_counter()

    try:
        with eval_eager_guard(raw_model):
            for batch in val_loader:
                frames = batch.frames.to(dev, non_blocking=True)
                prompt = batch.prompt_mask.to(dev, non_blocking=True).contiguous()
                targets = batch.target_masks.to(dev, non_blocking=True)
                valid = batch.valid_frame_mask.to(dev, non_blocking=True)
                is_pad_dev = batch.is_pad.to(dev, non_blocking=True) if batch.is_pad is not None else None
                ds_ids_dev = (
                    batch.dataset_ids.to(dev, non_blocking=True)
                    if isinstance(batch.dataset_ids, torch.Tensor)
                    else batch.dataset_ids
                )
                n_batches += 1
                n_clips += int((~is_pad_dev).sum().item()) if is_pad_dev is not None else int(frames.shape[0])
                if frames.shape[1] <= 1 or frames.shape[0] == 0:
                    continue

                # 1. E1+E2a Pass-1 (`2xB` batched H-Flip TTA at 512^2)
                z_p1, o_p1, _, _ = forward_tta_e2a(
                    raw_model,
                    frames,
                    prompt,
                    _amp_ctx,
                    tta_hflip=True,
                    fusion_mode=c.tta_fusion_mode,
                    clamp_c=c.tta_clamp_c,
                    beta=c.tta_beta,
                    batch_2x=c.tta_batch_2x,
                    batch_2x_max_k=c.tta_batch_2x_max_k,
                )
                # 2. Optional E4 Multi-Scale `512^2 + 640^2` (`0.35 / 0.65`)
                if use_ms640:
                    z_p1, o_p1 = eval_multiscale_512_640_tta_e2a(
                        raw_model,
                        frames,
                        prompt,
                        z_p1,
                        o_p1,
                        _amp_ctx,
                        cfg=c,
                    )

                # 3. E3b Composed `S2L + B4.3` Tracked 1-Pass `ROI-Zoom-v3` (`a0 < 1.0%`)
                z_b43, o_b43, st = run_composed_s2l_b43_on_batch(
                    raw_model,
                    frames,
                    prompt,
                    z_p1,
                    o_p1,
                    _amp_ctx,
                    cfg=c,
                    tta_hflip=True,
                    use_s2l=use_s2l,
                    s2l_wrapper=s2l_wrapper,
                )
                for k_st, v_st in st.items():
                    agg_stats[k_st] = agg_stats.get(k_st, 0) + int(v_st)

                # 4. E2b (`B4.2`) Strictly-Causal Forward-Filter `HMM-Bayes-v2`
                pb_v2, ph_v2 = apply_causal_hmm_bayes_v2(
                    frames,
                    z_b43,
                    o_b43,
                    threshold=threshold,
                    gamma=c.hmm_v2_gamma,
                    c_lo=c.hmm_v2_c_lo,
                    c_hi=c.hmm_v2_c_hi,
                )
                logit_th = math.log(max(1e-6, float(threshold)) / max(1e-6, 1.0 - float(threshold)))
                pb_raw = z_b43[:, 1:, 0] > logit_th
                gt_eval_b = targets[:, 1:, 0] > 0.5

                if z_b43.is_cuda:
                    gt_cache = build_gt_boundary_cache(gt_eval_b, bound_th=acc_b43_hmm_v2.bound_th)
                    j_v2, f_v2, pany_v2, gt_any = compute_vos_frame_jf_torch(
                        pb_v2, gt_eval_b, bound_th=acc_b43_hmm_v2.bound_th, gt_cache=gt_cache
                    )
                    ov_v2 = (ph_v2 >= 0.5) if ph_v2 is not None else pany_v2
                    acc_b43_hmm_v2.update_batch_from_jf(
                        j_v2, f_v2, gt_any, ov_v2, ds_ids_dev, valid_frame_mask=valid, is_pad=is_pad_dev
                    )
                    j_r, f_r, pany_r, _ = compute_vos_frame_jf_torch(
                        pb_raw, gt_eval_b, bound_th=acc_b43_raw.bound_th, gt_cache=gt_cache
                    )
                    ov_r = (
                        ((o_b43[:, :, 0] if o_b43.ndim == 3 else o_b43)[:, 1:] > 0.0)
                        if o_b43 is not None
                        else pany_r
                    )
                    acc_b43_raw.update_batch_from_jf(
                        j_r, f_r, gt_any, ov_r, ds_ids_dev, valid_frame_mask=valid, is_pad=is_pad_dev
                    )
                else:
                    z_tmp = torch.zeros_like(z_b43)
                    z_tmp[:, 1:, 0] = torch.where(pb_v2, 1.0, -1.0)
                    acc_b43_hmm_v2.update_batch(
                        z_tmp,
                        targets,
                        batch.dataset_ids,
                        valid_frame_mask=valid,
                        occ_logits=o_b43,
                        is_pad=batch.is_pad,
                        from_logits=True,
                    )
                    acc_b43_raw.update_batch(
                        z_b43,
                        targets,
                        batch.dataset_ids,
                        valid_frame_mask=valid,
                        occ_logits=o_b43,
                        is_pad=batch.is_pad,
                        from_logits=True,
                    )
    finally:
        if was_training:
            raw_model.train()

    _sync()
    eval_s = time.perf_counter() - t0
    eval_recompiles = int(dynamo_compile_count() - c_before)
    cache_after, _ = snapshot_dynamic_caches(raw_model)
    cache_delta = int(cache_after - cache_before)

    s_hmm_v2 = _summarize_vos_acc(acc_b43_hmm_v2, dataset_clip_counts=dataset_clip_counts)
    s_raw = _summarize_vos_acc(acc_b43_raw, dataset_clip_counts=dataset_clip_counts)
    return {
        "n_batches": int(n_batches),
        "n_clips": int(n_clips),
        "use_ms640": bool(use_ms640),
        "use_s2l": bool(use_s2l),
        "eval_v3_b43_hmm_v2_jf": s_hmm_v2["jf"],
        "eval_v3_b43_raw_jf": s_raw["jf"],
        "eval_v3_b43_hmm_v2": s_hmm_v2,
        "eval_v3_b43_raw": s_raw,
        "b43_stats": agg_stats,
        "eval_s": round(eval_s, 3),
        "eval_recompiles": int(eval_recompiles),
        "cache_delta": int(cache_delta),
    }


@torch.inference_mode()
def evaluate_eval_v3_b43_comparator_batches(
    model: nn.Module,
    val_loader: Any,
    dataset_names: Sequence[str],
    *,
    dataset_clip_counts: Mapping[str, int] | None = None,
    device: torch.device | str = "cuda",
    amp_dtype: torch.dtype | None = torch.bfloat16,
    threshold: float = 0.5,
    run_ms640: bool = True,
    run_ablations: bool = True,
    cfg: EvalV3B43Config | None = None,
) -> dict[str, Any]:
    """Apples-to-apples Phase-0 Comparator: Current `Eval-v3 MS640 + B4.2` (`RZ-v2 0.5%`) vs NEW `Eval-v3 + B4.3`.

    Evaluates ALL heads on the EXACT same batches & frozen weights with ZERO legacy key mutation
    and isolated per-method wall-clock timings:
      - `legacy_raw`, `legacy_composed_s2l_rz_hmm_bayes` (`E0`)
      - `eval_v2_tta_full_hmm_bayes` (`prob_avg` + `S2L` + `RZ-v2 0.5%` + old Knee-HMM)
      - `eval_v3_conf_rz2_hmm_v2` (Current `Eval-v3 512^2`: `E2a + S2L + RZ-v2 0.5% + B4.2`)
      - `eval_v3_ms640_rz2_hmm_v2` (Current `Eval-v3 MS640 + B4.2`: `MS640 + E2a + S2L + RZ-v2 0.5% + B4.2`)
      - `eval_v3_conf_b43_hmm_v2` (NEW `512^2`: `E2a + S2L + B4.3 1.0% + B4.2`)
      - `eval_v3_ms640_b43_hmm_v2` (NEW `MS640`: `MS640 + E2a + S2L + B4.3 1.0% + B4.2`)
      - Optional surgical ablations (`b43_a05` @ `a0<0.5%`, `b43_nog5` Guard-5 OFF, `b43_ms640_knee_hmm`)!
    """
    from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import (
        HFlipTTAModelWrapper,
        _run_composed_s2l_rz_on_batch,
    )
    from second_opt.vos import metrics as _vos_metrics
    from second_opt.vos.metrics import (
        VOSMetricAccumulator,
        build_gt_boundary_cache,
        compute_vos_frame_jf_packed_sweeps,
        compute_vos_frame_jf_torch,
    )
    from second_opt.vos.train_vos import _apply_hmm_bayesian_from_p_hmm, _eval_sam2long_batch

    c = cfg if cfg is not None else EvalV3B43Config()
    c_a05 = EvalV3B43Config(**{**asdict(c), "area_thresh": 0.0050})
    c_nog5 = EvalV3B43Config(**{**asdict(c), "enable_roi_guard5": False})

    dev = torch.device(device)
    raw_model = getattr(model, "_orig_mod", model)
    raw_model = getattr(raw_model, "module", raw_model)
    was_training = raw_model.training
    raw_model.eval()

    ds_list = list(dataset_names)
    gammas = (0.25, 0.35, 0.50, 0.75)
    logit_th = math.log(max(1e-6, float(threshold)) / max(1e-6, 1.0 - float(threshold)))

    def _make_hmm_map() -> dict[float, VOSMetricAccumulator]:
        return {g: VOSMetricAccumulator(ds_list, threshold=threshold) for g in gammas}

    acc_raw = VOSMetricAccumulator(ds_list, threshold=threshold)
    acc_comp_hmm = _make_hmm_map()
    acc_v2_tta_hmm = _make_hmm_map()

    acc_v3_512_rz2_b42 = VOSMetricAccumulator(ds_list, threshold=threshold)
    acc_v3_512_b43_b42 = VOSMetricAccumulator(ds_list, threshold=threshold)
    acc_v3_512_b43_a05_b42 = VOSMetricAccumulator(ds_list, threshold=threshold) if run_ablations else None
    acc_v3_512_b43_nog5_b42 = VOSMetricAccumulator(ds_list, threshold=threshold) if run_ablations else None

    acc_v3_ms640_rz2_b42 = VOSMetricAccumulator(ds_list, threshold=threshold) if run_ms640 else None
    acc_v3_ms640_b43_b42 = VOSMetricAccumulator(ds_list, threshold=threshold) if run_ms640 else None
    acc_v3_ms640_b43_knee = _make_hmm_map() if (run_ms640 and run_ablations) else None

    # Tiny-object slice accumulators (`a0 < 0.5%` and `0.5% <= a0 < 1.0%`) for granular forensics!
    acc_tiny05_rz2 = VOSMetricAccumulator(ds_list, threshold=threshold)
    acc_tiny05_b43 = VOSMetricAccumulator(ds_list, threshold=threshold)
    acc_tiny05_10_rz2 = VOSMetricAccumulator(ds_list, threshold=threshold)
    acc_tiny05_10_b43 = VOSMetricAccumulator(ds_list, threshold=threshold)

    v2_wrapper = HFlipTTAModelWrapper(raw_model)
    v2_wrapper.eval()
    v3_s2l_wrapper = _EvalV3E2aS2LWrapper(raw_model, cfg=c)
    v3_s2l_wrapper.eval()

    def _amp_ctx() -> Any:
        if amp_dtype is not None and dev.type == "cuda":
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return nullcontext()

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def _hmm_preds_for(
        z_logits: torch.Tensor,
        occ_logits_in: torch.Tensor | None,
        acc_map: Mapping[float, VOSMetricAccumulator],
    ) -> list[tuple[VOSMetricAccumulator, torch.Tensor, torch.Tensor | None]]:
        occ_vis_loc: torch.Tensor | None = None
        p_hmm: torch.Tensor | None = None
        if occ_logits_in is not None:
            o2 = occ_logits_in[:, :, 0] if occ_logits_in.ndim == 3 else occ_logits_in
            occ_vis_loc = o2[:, 1:] > 0.0
            p_hmm = _vos_metrics.hmm_smooth_occ_posterior(
                occ_logits_in,
                stay_prob=0.80,
                stay_vis=0.85,
                stay_abs=0.72,
                from_logits=True,
                pin_t0_visible=True,
            )
        items: list[tuple[VOSMetricAccumulator, torch.Tensor, torch.Tensor | None]] = []
        for g_val, acc_g in acc_map.items():
            if p_hmm is not None:
                ev_t, fl_t = _apply_hmm_bayesian_from_p_hmm(
                    z_logits, p_hmm, g_val, threshold=threshold, tau_vis=0.70
                )
                pb = (
                    ev_t[:, 1:, 0]
                    if ev_t.dtype == torch.bool
                    else ((ev_t[:, 1:, 0] > logit_th) if fl_t else (ev_t[:, 1:, 0] > threshold))
                )
            else:
                pb = z_logits[:, 1:, 0] > logit_th
            items.append((acc_g, pb, occ_vis_loc))
        return items

    def _s2l_merge(
        frames: torch.Tensor, prompt: torch.Tensor, base_z: torch.Tensor, base_o: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        s2l_out = _eval_sam2long_batch(
            v3_s2l_wrapper, frames, base_z, base_o, _amp_ctx, return_occ=True
        )
        assert isinstance(s2l_out, tuple)
        z_s2l, o_s2l = s2l_out
        p0_comp = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
        p0_area_px = (p0_comp[:, 0] > 0.5).sum(dim=(-2, -1)).float()
        use_s2l_b = p0_area_px >= float(c.composed_s2l_min_area)
        zm = torch.where(use_s2l_b.view(-1, 1, 1, 1, 1), z_s2l, base_z)
        if base_o is not None and o_s2l is not None:
            om = torch.where(use_s2l_b.view(-1, *([1] * (base_o.ndim - 1))), o_s2l, base_o)
        else:
            om = o_s2l if o_s2l is not None else base_o
        return zm, om

    n_batches = 0
    n_clips = 0
    timings = {
        "p1_2xb_512_s": 0.0,
        "ms640_p1_s": 0.0,
        "s2l_512_s": 0.0,
        "s2l_ms640_s": 0.0,
        "rz2_512_s": 0.0,
        "b43_512_1p0_s": 0.0,
        "b43_512_0p5_s": 0.0,
        "rz2_ms640_s": 0.0,
        "b43_ms640_1p0_s": 0.0,
    }
    b43_512_stats: dict[str, int] = {}
    b43_ms640_stats: dict[str, int] = {}
    rz2_512_stats: dict[str, int] = {}

    c_before = dynamo_compile_count()
    cache_before, _ = snapshot_dynamic_caches(raw_model)
    t_total0 = time.perf_counter()

    try:
        with eval_eager_guard(raw_model):
            for batch in val_loader:
                frames = batch.frames.to(dev, non_blocking=True)
                prompt = batch.prompt_mask.to(dev, non_blocking=True).contiguous()
                targets = batch.target_masks.to(dev, non_blocking=True)
                valid = batch.valid_frame_mask.to(dev, non_blocking=True)
                is_pad_dev = batch.is_pad.to(dev, non_blocking=True) if batch.is_pad is not None else None
                ds_ids_dev = (
                    batch.dataset_ids.to(dev, non_blocking=True)
                    if isinstance(batch.dataset_ids, torch.Tensor)
                    else batch.dataset_ids
                )
                n_batches += 1
                n_clips += int((~is_pad_dev).sum().item()) if is_pad_dev is not None else int(frames.shape[0])
                if frames.shape[1] <= 1 or frames.shape[0] == 0:
                    continue

                # --- 1. E1 + E2a `2xB` Batched Pass-1 at 512^2 (gives BOTH z1/o1 AND z2/o2 AND z_e2a/o_e2a!) ---
                _sync()
                t0 = time.perf_counter()
                z_v3_p1, o_v3_p1, z1_leg, z2_unflip, o1_leg, o2_leg = forward_tta_e2a(
                    raw_model,
                    frames,
                    prompt,
                    _amp_ctx,
                    tta_hflip=True,
                    fusion_mode=c.tta_fusion_mode,
                    clamp_c=c.tta_clamp_c,
                    beta=c.tta_beta,
                    batch_2x=c.tta_batch_2x,
                    batch_2x_max_k=c.tta_batch_2x_max_k,
                    return_occ_pair=True,
                )
                _sync()
                timings["p1_2xb_512_s"] += time.perf_counter() - t0
                assert z2_unflip is not None
                z2_raw = torch.flip(z2_unflip, dims=(-1,))

                rz_c1_cache_orig: dict[tuple[int, tuple[int, int, int, int]], tuple[torch.Tensor, torch.Tensor | None]] = {}
                comp_z, comp_o = _run_composed_s2l_rz_on_batch(
                    raw_model,
                    frames,
                    prompt,
                    z1_leg,
                    o1_leg,
                    _amp_ctx,
                    roi_zoom_mode="causal_chunked",
                    roi_zoom_area_thresh=0.005,
                    composed_rz_ultra_thresh=0.0020,
                    composed_s2l_min_area=c.composed_s2l_min_area,
                    rz_c1_cache=rz_c1_cache_orig,
                )

                # --- 2. Eval-v2 (`prob_avg` + S2L + RZ-v2 0.5%) ---
                z_v2_p1 = combine_binary_hflip_tta(z1_leg, z2_raw, spatial_unflip=True).to(dtype=z1_leg.dtype)
                o_v2_p1 = (
                    combine_binary_hflip_tta(o1_leg, o2_leg, spatial_unflip=False).to(dtype=o1_leg.dtype)
                    if (o1_leg is not None and o2_leg is not None)
                    else o1_leg
                )
                v2_comp_z, v2_comp_o = _run_composed_s2l_rz_on_batch(
                    v2_wrapper,
                    frames,
                    prompt,
                    z_v2_p1,
                    o_v2_p1,
                    _amp_ctx,
                    roi_zoom_mode="causal_chunked",
                    roi_zoom_area_thresh=0.005,
                    composed_rz_ultra_thresh=0.0020,
                    composed_s2l_min_area=c.composed_s2l_min_area,
                    rz_c1_cache={},
                )

                # --- 3. Shared E2a `S2L` at 512^2 ---
                _sync()
                t0 = time.perf_counter()
                zm_512, om_512 = _s2l_merge(frames, prompt, z_v3_p1, o_v3_p1)
                _sync()
                timings["s2l_512_s"] += time.perf_counter() - t0

                # --- 4. Current Eval-v3 `RZ-v2 (0.5%)` at 512^2 (timed cold standalone, apples-to-apples vs B4.3!) ---
                _sync()
                t0 = time.perf_counter()
                z_512_rz2, o_512_rz2, st_rz2 = _eval_roi_zoom_batch_v3(
                    raw_model,
                    frames,
                    prompt,
                    zm_512,
                    om_512,
                    _amp_ctx,
                    area_thresh=0.005,
                    ultra_area_thresh=0.0020,
                    tta_hflip=True,
                    fusion_mode=c.tta_fusion_mode if c.tta_fusion_mode != "pixel_conf_clamped" else "conf_weighted_logit",
                    clamp_c=c.tta_clamp_c,
                    beta=c.tta_beta,
                    enable_roi_guard4=c.enable_roi_guard4,
                    orig_c1_cache=None,
                    tta_c1_cache=None,
                )
                _sync()
                timings["rz2_512_s"] += time.perf_counter() - t0
                for k_st, v_st in st_rz2.items():
                    rz2_512_stats[k_st] = rz2_512_stats.get(k_st, 0) + int(v_st)

                # --- 5. NEW `B4.3` Tracked 1-Pass `ROI-Zoom-v3 (1.0%)` at 512^2 (fresh empty cache!) ---
                b43_tta_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]] = {}
                _sync()
                t0 = time.perf_counter()
                z_512_b43, o_512_b43, st_b43 = eval_roi_zoom_v3_b43(
                    raw_model,
                    frames,
                    prompt,
                    zm_512,
                    om_512,
                    _amp_ctx,
                    cfg=c,
                    tta_hflip=True,
                    tta_tube_cache=b43_tta_cache,
                )
                _sync()
                timings["b43_512_1p0_s"] += time.perf_counter() - t0
                for k_st, v_st in st_b43.items():
                    b43_512_stats[k_st] = b43_512_stats.get(k_st, 0) + int(v_st)

                # Surgical ablations at 512^2 (B4.3 @ 0.5% fresh timed + Guard 5 OFF reusing b43_tta_cache!)
                z_512_b43_a05: torch.Tensor | None = None
                o_512_b43_a05: torch.Tensor | None = None
                z_512_b43_nog5: torch.Tensor | None = None
                o_512_b43_nog5: torch.Tensor | None = None
                if run_ablations:
                    _sync()
                    t0 = time.perf_counter()
                    z_512_b43_a05, o_512_b43_a05, _ = eval_roi_zoom_v3_b43(
                        raw_model,
                        frames,
                        prompt,
                        zm_512,
                        om_512,
                        _amp_ctx,
                        cfg=c_a05,
                        tta_hflip=True,
                        tta_tube_cache={},  # Isolated fair 0.5% vs 0.5% timing!
                    )
                    _sync()
                    timings["b43_512_0p5_s"] += time.perf_counter() - t0

                    z_512_b43_nog5, o_512_b43_nog5, _ = eval_roi_zoom_v3_b43(
                        raw_model,
                        frames,
                        prompt,
                        zm_512,
                        om_512,
                        _amp_ctx,
                        cfg=c_nog5,
                        tta_hflip=True,
                        tta_tube_cache=b43_tta_cache,  # 100% cache hit -> 0 extra forwards!
                    )

                # --- 6. `MS-640`: Current `Eval-v3 MS640 + B4.2` (`RZ-v2 0.5%`) vs NEW `MS640 + B4.3 + B4.2` ---
                z_ms_rz2: torch.Tensor | None = None
                o_ms_rz2: torch.Tensor | None = None
                z_ms_b43: torch.Tensor | None = None
                o_ms_b43: torch.Tensor | None = None
                if run_ms640:
                    _sync()
                    t0 = time.perf_counter()
                    z_ms_p1, o_ms_p1 = eval_multiscale_512_640_tta_e2a(
                        raw_model,
                        frames,
                        prompt,
                        z_v3_p1,
                        o_v3_p1,
                        _amp_ctx,
                        cfg=c,
                    )
                    _sync()
                    timings["ms640_p1_s"] += time.perf_counter() - t0

                    _sync()
                    t0 = time.perf_counter()
                    zm_ms, om_ms = _s2l_merge(frames, prompt, z_ms_p1, o_ms_p1)
                    _sync()
                    timings["s2l_ms640_s"] += time.perf_counter() - t0

                    _sync()
                    t0 = time.perf_counter()
                    z_ms_rz2, o_ms_rz2, _ = _eval_roi_zoom_batch_v3(
                        raw_model,
                        frames,
                        prompt,
                        zm_ms,
                        om_ms,
                        _amp_ctx,
                        area_thresh=0.005,
                        ultra_area_thresh=0.0020,
                        tta_hflip=True,
                        fusion_mode=c.tta_fusion_mode if c.tta_fusion_mode != "pixel_conf_clamped" else "conf_weighted_logit",
                        clamp_c=c.tta_clamp_c,
                        beta=c.tta_beta,
                        enable_roi_guard4=c.enable_roi_guard4,
                        orig_c1_cache=None,
                        tta_c1_cache=None,
                    )
                    _sync()
                    timings["rz2_ms640_s"] += time.perf_counter() - t0

                    _sync()
                    t0 = time.perf_counter()
                    z_ms_b43, o_ms_b43, st_ms_b43 = eval_roi_zoom_v3_b43(
                        raw_model,
                        frames,
                        prompt,
                        zm_ms,
                        om_ms,
                        _amp_ctx,
                        cfg=c,
                        tta_hflip=True,
                        tta_tube_cache={},  # Isolated fair production MS640+B4.3 timing (no cross-head cheat!)
                    )
                    _sync()
                    timings["b43_ms640_1p0_s"] += time.perf_counter() - t0
                    for k_st, v_st in st_ms_b43.items():
                        b43_ms640_stats[k_st] = b43_ms640_stats.get(k_st, 0) + int(v_st)

                # --- 7. Packed Metric Accumulation (with Tiny-Object `0-0.5%` & `0.5-1.0%` Sub-Slices) ---
                pred_raw_b = z1_leg[:, 1:, 0] > logit_th
                gt_eval_b = targets[:, 1:, 0] > 0.5
                p0_af = ((prompt if prompt.ndim == 4 else prompt.unsqueeze(1))[:, 0] > 0.5).float().mean(dim=(-2, -1))
                pad_base = is_pad_dev if is_pad_dev is not None else torch.zeros(frames.shape[0], dtype=torch.bool, device=dev)
                pad_tiny05 = pad_base | (~((p0_af > 0.0) & (p0_af < 0.005)))
                pad_tiny05_10 = pad_base | (~((p0_af >= 0.005) & (p0_af < 0.010)))

                pb_512_rz2, ph_512_rz2 = apply_causal_hmm_bayes_v2(
                    frames, z_512_rz2, o_512_rz2, threshold=threshold, gamma=c.hmm_v2_gamma, c_lo=c.hmm_v2_c_lo, c_hi=c.hmm_v2_c_hi
                )
                pb_512_b43, ph_512_b43 = apply_causal_hmm_bayes_v2(
                    frames, z_512_b43, o_512_b43, threshold=threshold, gamma=c.hmm_v2_gamma, c_lo=c.hmm_v2_c_lo, c_hi=c.hmm_v2_c_hi
                )
                if z1_leg.is_cuda:
                    gt_cache = build_gt_boundary_cache(gt_eval_b, bound_th=acc_raw.bound_th)
                    j_raw, f_raw, pany_raw, gt_any = compute_vos_frame_jf_torch(
                        pred_raw_b, gt_eval_b, bound_th=acc_raw.bound_th, gt_cache=gt_cache
                    )
                    ov_raw = ((o1_leg[:, :, 0] if o1_leg.ndim == 3 else o1_leg)[:, 1:] > 0.0) if o1_leg is not None else pany_raw
                    acc_raw.update_batch_from_jf(j_raw, f_raw, gt_any, ov_raw, ds_ids_dev, valid_frame_mask=valid, is_pad=is_pad_dev)

                    packed: list[tuple[VOSMetricAccumulator, torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = []
                    for acc_g, pb_g, ov_g in _hmm_preds_for(comp_z, comp_o, acc_comp_hmm):
                        packed.append((acc_g, pb_g, ov_g, is_pad_dev))
                    for acc_g, pb_g, ov_g in _hmm_preds_for(v2_comp_z, v2_comp_o, acc_v2_tta_hmm):
                        packed.append((acc_g, pb_g, ov_g, is_pad_dev))
                    packed.append((acc_v3_512_rz2_b42, pb_512_rz2, (ph_512_rz2 >= 0.5) if ph_512_rz2 is not None else ov_raw, is_pad_dev))
                    packed.append((acc_v3_512_b43_b42, pb_512_b43, (ph_512_b43 >= 0.5) if ph_512_b43 is not None else ov_raw, is_pad_dev))
                    if z_512_b43_a05 is not None and acc_v3_512_b43_a05_b42 is not None:
                        pb_a05, ph_a05 = apply_causal_hmm_bayes_v2(frames, z_512_b43_a05, o_512_b43_a05, threshold=threshold, gamma=c.hmm_v2_gamma, c_lo=c.hmm_v2_c_lo, c_hi=c.hmm_v2_c_hi)
                        packed.append((acc_v3_512_b43_a05_b42, pb_a05, (ph_a05 >= 0.5) if ph_a05 is not None else ov_raw, is_pad_dev))
                    if z_512_b43_nog5 is not None and acc_v3_512_b43_nog5_b42 is not None:
                        pb_ng5, ph_ng5 = apply_causal_hmm_bayes_v2(frames, z_512_b43_nog5, o_512_b43_nog5, threshold=threshold, gamma=c.hmm_v2_gamma, c_lo=c.hmm_v2_c_lo, c_hi=c.hmm_v2_c_hi)
                        packed.append((acc_v3_512_b43_nog5_b42, pb_ng5, (ph_ng5 >= 0.5) if ph_ng5 is not None else ov_raw, is_pad_dev))

                    # Tiny slices compare MS640 heads when run_ms640 else 512^2 heads
                    pb_tiny_rz2 = pb_512_rz2
                    pb_tiny_b43 = pb_512_b43
                    if z_ms_rz2 is not None and z_ms_b43 is not None and acc_v3_ms640_rz2_b42 is not None and acc_v3_ms640_b43_b42 is not None:
                        pb_ms_rz2, ph_ms_rz2 = apply_causal_hmm_bayes_v2(frames, z_ms_rz2, o_ms_rz2, threshold=threshold, gamma=c.hmm_v2_gamma, c_lo=c.hmm_v2_c_lo, c_hi=c.hmm_v2_c_hi)
                        pb_ms_b43, ph_ms_b43 = apply_causal_hmm_bayes_v2(frames, z_ms_b43, o_ms_b43, threshold=threshold, gamma=c.hmm_v2_gamma, c_lo=c.hmm_v2_c_lo, c_hi=c.hmm_v2_c_hi)
                        packed.append((acc_v3_ms640_rz2_b42, pb_ms_rz2, (ph_ms_rz2 >= 0.5) if ph_ms_rz2 is not None else ov_raw, is_pad_dev))
                        packed.append((acc_v3_ms640_b43_b42, pb_ms_b43, (ph_ms_b43 >= 0.5) if ph_ms_b43 is not None else ov_raw, is_pad_dev))
                        pb_tiny_rz2 = pb_ms_rz2
                        pb_tiny_b43 = pb_ms_b43
                        if acc_v3_ms640_b43_knee is not None:
                            for acc_g, pb_g, ov_g in _hmm_preds_for(z_ms_b43, o_ms_b43, acc_v3_ms640_b43_knee):
                                packed.append((acc_g, pb_g, ov_g, is_pad_dev))

                    packed.append((acc_tiny05_rz2, pb_tiny_rz2, ov_raw, pad_tiny05))
                    packed.append((acc_tiny05_b43, pb_tiny_b43, ov_raw, pad_tiny05))
                    packed.append((acc_tiny05_10_rz2, pb_tiny_rz2, ov_raw, pad_tiny05_10))
                    packed.append((acc_tiny05_10_b43, pb_tiny_b43, ov_raw, pad_tiny05_10))

                    j_list, f_list, pany_list = compute_vos_frame_jf_packed_sweeps(
                        pred_raw_b, [p[1] for p in packed], gt_cache, j_raw, f_raw
                    )
                    for (acc_k, _pb_k, ov_k, pad_k), j_k, f_k, pany_k in zip(packed, j_list, f_list, pany_list):
                        acc_k.update_batch_from_jf(
                            j_k, f_k, gt_any, ov_k if ov_k is not None else pany_k, ds_ids_dev, valid_frame_mask=valid, is_pad=pad_k
                        )
                else:
                    def _upd_bool_cpu(acc_c: VOSMetricAccumulator, pb: torch.Tensor, o_c: torch.Tensor | None, pad_c: torch.Tensor | None) -> None:
                        z_t = torch.zeros_like(z1_leg)
                        z_t[:, 1:, 0] = torch.where(pb, 1.0, -1.0)
                        acc_c.update_batch(z_t, targets, batch.dataset_ids, valid_frame_mask=valid, occ_logits=o_c, is_pad=pad_c, from_logits=True)

                    acc_raw.update_batch(z1_leg, targets, batch.dataset_ids, valid_frame_mask=valid, occ_logits=o1_leg, is_pad=batch.is_pad, from_logits=True)
                    for acc_g, pb_g, _ in _hmm_preds_for(comp_z, comp_o, acc_comp_hmm):
                        _upd_bool_cpu(acc_g, pb_g, comp_o, batch.is_pad)
                    for acc_g, pb_g, _ in _hmm_preds_for(v2_comp_z, v2_comp_o, acc_v2_tta_hmm):
                        _upd_bool_cpu(acc_g, pb_g, v2_comp_o, batch.is_pad)
                    _upd_bool_cpu(acc_v3_512_rz2_b42, pb_512_rz2, o_512_rz2, batch.is_pad)
                    _upd_bool_cpu(acc_v3_512_b43_b42, pb_512_b43, o_512_b43, batch.is_pad)
                    if z_512_b43_a05 is not None and acc_v3_512_b43_a05_b42 is not None:
                        pb_a05, _ = apply_causal_hmm_bayes_v2(frames, z_512_b43_a05, o_512_b43_a05, threshold=threshold, gamma=c.hmm_v2_gamma, c_lo=c.hmm_v2_c_lo, c_hi=c.hmm_v2_c_hi)
                        _upd_bool_cpu(acc_v3_512_b43_a05_b42, pb_a05, o_512_b43_a05, batch.is_pad)
                    if z_512_b43_nog5 is not None and acc_v3_512_b43_nog5_b42 is not None:
                        pb_ng5, _ = apply_causal_hmm_bayes_v2(frames, z_512_b43_nog5, o_512_b43_nog5, threshold=threshold, gamma=c.hmm_v2_gamma, c_lo=c.hmm_v2_c_lo, c_hi=c.hmm_v2_c_hi)
                        _upd_bool_cpu(acc_v3_512_b43_nog5_b42, pb_ng5, o_512_b43_nog5, batch.is_pad)
                    pb_t_rz2, pb_t_b43 = pb_512_rz2, pb_512_b43
                    if z_ms_rz2 is not None and z_ms_b43 is not None and acc_v3_ms640_rz2_b42 is not None and acc_v3_ms640_b43_b42 is not None:
                        pb_ms_rz2, _ = apply_causal_hmm_bayes_v2(frames, z_ms_rz2, o_ms_rz2, threshold=threshold, gamma=c.hmm_v2_gamma, c_lo=c.hmm_v2_c_lo, c_hi=c.hmm_v2_c_hi)
                        pb_ms_b43, _ = apply_causal_hmm_bayes_v2(frames, z_ms_b43, o_ms_b43, threshold=threshold, gamma=c.hmm_v2_gamma, c_lo=c.hmm_v2_c_lo, c_hi=c.hmm_v2_c_hi)
                        _upd_bool_cpu(acc_v3_ms640_rz2_b42, pb_ms_rz2, o_ms_rz2, batch.is_pad)
                        _upd_bool_cpu(acc_v3_ms640_b43_b42, pb_ms_b43, o_ms_b43, batch.is_pad)
                        pb_t_rz2, pb_t_b43 = pb_ms_rz2, pb_ms_b43
                        if acc_v3_ms640_b43_knee is not None:
                            for acc_g, pb_g, _ in _hmm_preds_for(z_ms_b43, o_ms_b43, acc_v3_ms640_b43_knee):
                                _upd_bool_cpu(acc_g, pb_g, o_ms_b43, batch.is_pad)
                    _upd_bool_cpu(acc_tiny05_rz2, pb_t_rz2, o_512_rz2, pad_tiny05)
                    _upd_bool_cpu(acc_tiny05_b43, pb_t_b43, o_512_b43, pad_tiny05)
                    _upd_bool_cpu(acc_tiny05_10_rz2, pb_t_rz2, o_512_rz2, pad_tiny05_10)
                    _upd_bool_cpu(acc_tiny05_10_b43, pb_t_b43, o_512_b43, pad_tiny05_10)
    finally:
        if was_training:
            raw_model.train()

    eval_recompiles = int(dynamo_compile_count() - c_before)
    cache_after, _ = snapshot_dynamic_caches(raw_model)
    cache_delta = int(cache_after - cache_before)
    total_s = time.perf_counter() - t_total0

    def _best_hmm(acc_map: Mapping[float, VOSMetricAccumulator]) -> dict[str, Any]:
        best_g = max(acc_map, key=lambda g: float(acc_map[g].summarize().get("J_and_F", 0.0)))
        r = _summarize_vos_acc(acc_map[best_g], dataset_clip_counts=dataset_clip_counts)
        r["best_gamma"] = float(best_g)
        return r

    s_raw = _summarize_vos_acc(acc_raw, dataset_clip_counts=dataset_clip_counts)
    s_comp_hmm = _best_hmm(acc_comp_hmm)
    s_v2_tta = _best_hmm(acc_v2_tta_hmm)
    s_512_rz2 = _summarize_vos_acc(acc_v3_512_rz2_b42, dataset_clip_counts=dataset_clip_counts)
    s_512_b43 = _summarize_vos_acc(acc_v3_512_b43_b42, dataset_clip_counts=dataset_clip_counts)

    heads: dict[str, Any] = {
        "legacy_raw": s_raw,
        "legacy_composed_s2l_rz_hmm_bayes": s_comp_hmm,
        "eval_v2_tta_full_hmm_bayes": s_v2_tta,
        "eval_v3_conf_rz2_hmm_v2": s_512_rz2,
        "eval_v3_conf_b43_hmm_v2": s_512_b43,
    }
    if acc_v3_512_b43_a05_b42 is not None:
        heads["eval_v3_conf_b43_a05_hmm_v2"] = _summarize_vos_acc(acc_v3_512_b43_a05_b42, dataset_clip_counts=dataset_clip_counts)
    if acc_v3_512_b43_nog5_b42 is not None:
        heads["eval_v3_conf_b43_nog5_hmm_v2"] = _summarize_vos_acc(acc_v3_512_b43_nog5_b42, dataset_clip_counts=dataset_clip_counts)
    s_ms_rz2 = None
    s_ms_b43 = None
    if acc_v3_ms640_rz2_b42 is not None and acc_v3_ms640_b43_b42 is not None:
        s_ms_rz2 = _summarize_vos_acc(acc_v3_ms640_rz2_b42, dataset_clip_counts=dataset_clip_counts)
        s_ms_b43 = _summarize_vos_acc(acc_v3_ms640_b43_b42, dataset_clip_counts=dataset_clip_counts)
        heads["eval_v3_ms640_rz2_hmm_v2"] = s_ms_rz2
        heads["eval_v3_ms640_b43_hmm_v2"] = s_ms_b43
    if acc_v3_ms640_b43_knee is not None:
        heads["eval_v3_ms640_b43_knee_hmm"] = _best_hmm(acc_v3_ms640_b43_knee)

    tiny_slices = {
        "a0_lt_0p5_rz2": _summarize_vos_acc(acc_tiny05_rz2, dataset_clip_counts=dataset_clip_counts),
        "a0_lt_0p5_b43": _summarize_vos_acc(acc_tiny05_b43, dataset_clip_counts=dataset_clip_counts),
        "a0_0p5_to_1p0_rz2": _summarize_vos_acc(acc_tiny05_10_rz2, dataset_clip_counts=dataset_clip_counts),
        "a0_0p5_to_1p0_b43": _summarize_vos_acc(acc_tiny05_10_b43, dataset_clip_counts=dataset_clip_counts),
    }

    out: dict[str, Any] = {
        "n_batches": int(n_batches),
        "n_clips": int(n_clips),
        "heads": heads,
        "tiny_slices": tiny_slices,
        "deltas_pp": {
            "512_b43_vs_rz2": round(100.0 * (s_512_b43["jf"] - s_512_rz2["jf"]), 4),
            "512_b43_vs_eval_v2": round(100.0 * (s_512_b43["jf"] - s_v2_tta["jf"]), 4),
            "tiny_lt_0p5_b43_vs_rz2": round(100.0 * (tiny_slices["a0_lt_0p5_b43"]["jf"] - tiny_slices["a0_lt_0p5_rz2"]["jf"]), 4),
            "tiny_0p5_1p0_b43_vs_rz2": round(100.0 * (tiny_slices["a0_0p5_to_1p0_b43"]["jf"] - tiny_slices["a0_0p5_to_1p0_rz2"]["jf"]), 4),
        },
        "timings_s": {k: round(v, 3) for k, v in timings.items()},
        "prod_wall_est_s": {
            "512_rz2_b42": round(timings["p1_2xb_512_s"] + timings["s2l_512_s"] + timings["rz2_512_s"], 3),
            "512_b43_1p0_b42": round(timings["p1_2xb_512_s"] + timings["s2l_512_s"] + timings["b43_512_1p0_s"], 3),
            "512_b43_0p5_b42": round(timings["p1_2xb_512_s"] + timings["s2l_512_s"] + timings["b43_512_0p5_s"], 3),
            "ms640_rz2_b42": round(timings["p1_2xb_512_s"] + timings["ms640_p1_s"] + timings["s2l_ms640_s"] + timings["rz2_ms640_s"], 3),
            "ms640_b43_1p0_b42": round(timings["p1_2xb_512_s"] + timings["ms640_p1_s"] + timings["s2l_ms640_s"] + timings["b43_ms640_1p0_s"], 3),
        },
        "stats": {
            "rz2_512": rz2_512_stats,
            "b43_512": b43_512_stats,
            "b43_ms640": b43_ms640_stats,
        },
        "eval_s": round(total_s, 3),
        "eval_recompiles": int(eval_recompiles),
        "cache_delta": int(cache_delta),
    }
    if s_ms_rz2 is not None and s_ms_b43 is not None:
        out["deltas_pp"]["ms640_b43_vs_rz2"] = round(100.0 * (s_ms_b43["jf"] - s_ms_rz2["jf"]), 4)
        out["deltas_pp"]["ms640_b43_vs_eval_v2"] = round(100.0 * (s_ms_b43["jf"] - s_v2_tta["jf"]), 4)
    return out


def _make_manifest_loader(
    manifest_path: str | Path,
    *,
    device: torch.device,
    batch_size: int = 16,
    max_batches: int | None = None,
) -> tuple[Any, list[str], dict[str, int] | None]:
    from second_opt.vos.data import FixedVOSValidationLoader, VOSMemmapDataset

    ds = VOSMemmapDataset(manifest_path, verify_sha256=False)
    ds_clip_counts: dict[str, int] | None = None
    if hasattr(ds, "dataset_ids") and hasattr(ds, "dataset_names"):
        try:
            counts: dict[str, int] = {}
            for d_id in ds.dataset_ids:
                nm = ds.dataset_names[int(d_id)]
                counts[nm] = counts.get(nm, 0) + 1
            ds_clip_counts = counts
        except Exception:
            ds_clip_counts = None

    loader: Any = FixedVOSValidationLoader(
        ds,
        batch_size=int(batch_size),
        rank=0,
        world_size=1,
        device=device,
        dtype=torch.bfloat16,
        cache_shard=(max_batches is None),
        cache_on_gpu=False,
        num_load_threads=4,
    )
    if max_batches is not None:
        limit = max(1, int(max_batches))

        class _SlicedLoader:
            def __init__(self, inner: Any, n: int) -> None:
                self._inner = inner
                self._n = n

            def __len__(self) -> int:
                return min(len(self._inner), self._n)

            def __iter__(self):
                for i, b in enumerate(self._inner):
                    if i >= self._n:
                        break
                    yield b

        loader = _SlicedLoader(loader, limit)
    return loader, list(ds.dataset_names), ds_clip_counts


def evaluate_eval_v3_b43_manifest(
    model: nn.Module,
    manifest_path: str | Path,
    *,
    mode: str = "production",
    device: torch.device | str = "cuda",
    batch_size: int = 16,
    max_batches: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Evaluate a frozen `VOSMemmapDataset` val manifest via `production` or `comparator` mode."""
    dev = torch.device(device)
    loader, ds_names, ds_counts = _make_manifest_loader(
        manifest_path, device=dev, batch_size=batch_size, max_batches=max_batches
    )
    if str(mode).strip().lower() == "comparator":
        return evaluate_eval_v3_b43_comparator_batches(
            model, loader, ds_names, dataset_clip_counts=ds_counts, device=dev, **kwargs
        )
    return evaluate_eval_v3_b43_production_batches(
        model, loader, ds_names, dataset_clip_counts=ds_counts, device=dev, **kwargs
    )


# ---------------------------------------------------------------------------
# 5. GB300 Speed & Real Trained-Weight Benchmark CLI (`0` `torch.save`!)
# ---------------------------------------------------------------------------


def _run_gb300_trained_benchmark(
    *,
    train_steps: int = 1390,
    batch_size: int = 16,
    seed: int = 42,
    eval_custom: bool = True,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Train exact `Arm 8` Super-Chimera in memory (`0` disk ckpts!) and benchmark current
    `Eval-v3 MS640 + B4.2` (`RZ-v2 0.5%`) vs NEW `Eval-v3 + B4.3` (`1.0%` + 1-Pass Tube + Guard 5)
    apples-to-apples on ALL `598` Primary clips (and `1,285` Custom clips)!
    """
    import gc

    from gb300_frontier_archs.gen8a_frontier.gen8a_l12_runner import _cleanup_gen8a_runtime
    from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import GEN8B_BASE_AUG
    from gb300_frontier_archs.synthetic_t16.b1_longstride_aug import compute_b1_cooldown_probs
    from gb300_frontier_archs.synthetic_t16.curriculum import (
        SyntheticT16BatchAdapter,
        build_model_forward_kwargs,
    )
    from gb300_frontier_archs.transfer_ablations.dual_val import (
        DEFAULT_CUSTOM_VAL_MANIFEST,
        DEFAULT_PRIMARY_VAL_MANIFEST,
    )
    from gb300_frontier_archs.transfer_ablations.gen9_lossv2_hexa_ab_runner import (
        G9_LOSSV2_ARM8,
        _apply_gen9_cooldown_bf16,
        _apply_gen9_staged_loss_weights,
        _build_r14_prefetcher,
        _compute_optional_q8_loss,
        _next_stage_batch_upsample_safe,
        _reset_gen9_trunk_rings,
        build_b1_config_for_spec,
        build_gen9_lossv2_stack,
        compute_occ_brier_loss,
        compute_stationary_r14_aug_params,
    )
    from gb300_frontier_archs.transfer_ablations.recipes import DEFAULT_TRAIN_MANIFEST
    from gb300_frontier_archs.transfer_ablations.schedules import compute_lr_scale
    from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import clear_cudnn_fp8_sdpa_cache
    from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import unpatch_vos_loss_gen9_v2
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import unpatch_vos_loss_q4_wave7
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import apply_annealed_loss_scalars
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    dev = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    total_steps = max(40, int(train_steps))
    stack = build_gen9_lossv2_stack(
        G9_LOSSV2_ARM8,
        total_steps=total_steps,
        device=dev,
        seed=int(seed),
    )
    spec = stack["spec"]
    model = stack["model"]
    raw_model = stack["raw_model"]
    criterion = stack["criterion"]
    occ_brier_w_buf = stack["occ_brier_w_buf"]
    optimizer = stack["optimizer"]
    zclip = stack["zclip"]
    averagers = stack["averagers"]
    curriculum = stack["curriculum"]
    sched = stack["schedule"]
    has_step_async = hasattr(optimizer, "step_async")

    b1_cfg = build_b1_config_for_spec(spec)
    pref = _build_r14_prefetcher(
        DEFAULT_TRAIN_MANIFEST,
        batch_size=4,
        device=dev,
        seed=int(seed),
        augment=True,
        load_siblings=spec.load_siblings,
        scale_jitter_prob=spec.scale_jitter_prob,
        scale_jitter_range=spec.scale_jitter_range,
        zoom_out_mean_pad=spec.zoom_out_mean_pad,
        use_b1_longstride_aug=bool(spec.use_b1_longstride_aug),
        b1_cfg=b1_cfg,
        compile_gpu_aug=bool(spec.b1_compile_gpu_aug and spec.use_b1_longstride_aug),
    )
    adapter = SyntheticT16BatchAdapter(pref, seed=int(seed) + 17)

    bf16_cooldown_start = (
        total_steps - max(1, int(round(sched.fp8_cooldown_frac * total_steps))) + 1
        if sched.fp8_cooldown_frac > 0.0
        else total_steps + 1
    )
    in_bf16_cooldown = False
    prev_progress: float | None = None
    prev_img_size: int | None = None

    model.train()
    torch.cuda.synchronize(dev)
    t_train0 = time.perf_counter()
    try:
        for step in range(1, total_steps + 1):
            progress = float(step - 1) / float(max(1, total_steps))
            set_lr_scale(optimizer, compute_lr_scale(sched, step, total_steps))
            apply_annealed_loss_scalars(criterion.base_criterion, progress)
            _, cur_st = curriculum.stage_for_progress(progress)
            cur_lw = _apply_gen9_staged_loss_weights(criterion, spec, progress, int(cur_st.img_size))
            cur_ldist_w = cur_lw["ldist_w"]

            if prev_img_size is not None and int(cur_st.img_size) != prev_img_size:
                _reset_gen9_trunk_rings(raw_model)
            prev_img_size = int(cur_st.img_size)

            aug_p = compute_stationary_r14_aug_params(
                curriculum,
                progress,
                base_aug=GEN8B_BASE_AUG,
                scale_jitter_prob=spec.scale_jitter_prob,
                aug_cooldown_frac=spec.aug_cooldown_frac,
                aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                base_empty_max_logit_weight=float(spec.base_empty_max_logit_weight),
                empty_logit_cooldown_floor=spec.empty_logit_cooldown_floor,
            )
            if hasattr(criterion.base_criterion, "set_empty_max_logit_weight"):
                criterion.base_criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
            if hasattr(pref, "set_aug_probs"):
                set_kw: dict[str, Any] = dict(
                    occ_aug_prob=float(aug_p["occ_aug_prob"]),
                    copy_paste_prob=float(aug_p["copy_paste_prob"]),
                    tiny_zoom_prob=float(aug_p["tiny_zoom_prob"]),
                    tiny_zoom_in_prob=float(aug_p["tiny_zoom_in_prob"]),
                    aniso_ar_prob=float(aug_p["aniso_ar_prob"]),
                    anchor_swap_prob=float(aug_p["anchor_swap_prob"]),
                    temporal_stride_prob=0.0,
                    prompt_jitter_prob=float(aug_p["prompt_jitter_prob"]),
                    prompt_jitter_radius=int(aug_p["prompt_jitter_radius"]),
                    prompt_part_drop_prob=float(aug_p["prompt_part_drop_prob"]),
                    scale_jitter_prob=float(aug_p["scale_jitter_prob"]),
                )
                if spec.use_b1_longstride_aug:
                    b1_p = compute_b1_cooldown_probs(
                        progress,
                        aug_cooldown_frac=spec.aug_cooldown_frac,
                        aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                        mode=spec.b1_mode,
                        peaks={"b1_longstride_prob": float(spec.b1_longstride_prob)},
                    )
                    set_kw["b1_longstride_prob"] = float(b1_p["b1_longstride_prob"])
                    set_kw["b1_occ_prob"] = float(b1_p["b1_occ_prob"])
                    set_kw["b1_dist_paste_prob"] = float(b1_p["b1_dist_paste_prob"])
                pref.set_aug_probs(**set_kw)

            if curriculum.is_horizon_transition(prev_progress, progress):
                if hasattr(optimizer, "on_precision_switch"):
                    optimizer.on_precision_switch()
            if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                _apply_gen9_cooldown_bf16(raw_model, optimizer)
                in_bf16_cooldown = True
            prev_progress = progress

            batch, meta = _next_stage_batch_upsample_safe(adapter, cur_st, return_metadata=True)
            dist_m = getattr(batch, "distractor_mask", None)
            optimizer.zero_grad(set_to_none=True)
            fwd_kw = build_model_forward_kwargs(raw_model, batch, return_aux=True, progress=progress, meta=meta)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch.frames, batch.prompt_mask, **fwd_kw)
                corr_aux = out.get("corr_aux")
                if corr_aux:
                    corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                extra: dict[str, Any] = {"distractor_mask": dist_m}
                if corr_aux:
                    extra["corr_aux_dict"] = corr_aux
                loss, _ = criterion(
                    out["mask_logits"],
                    batch.target_masks,
                    occ_logits=out.get("occ_logits"),
                    valid_frame_mask=batch.valid_frame_mask,
                    ignore_pixel_mask=batch.ignore_pixel_mask,
                    sample_weights=batch.sample_weights,
                    aux_mask_logits=out.get("aux_mask_logits"),
                    return_metrics=False,
                    **extra,
                )
                l_q8_t, _, _ = _compute_optional_q8_loss(
                    spec=spec,
                    out=out,
                    target_masks=batch.target_masks,
                    distractor_mask=dist_m,
                    valid_frame_mask=batch.valid_frame_mask,
                    ignore_pixel_mask=batch.ignore_pixel_mask,
                    cur_ldist_w=cur_ldist_w,
                    return_metrics=False,
                )
                if l_q8_t is not None:
                    loss = loss + l_q8_t
                if spec.occ_brier_weight > 0.0:
                    loss = loss + occ_brier_w_buf * compute_occ_brier_loss(
                        out.get("occ_logits"),
                        batch.target_masks,
                        valid_frame_mask=batch.valid_frame_mask,
                        ignore_pixel_mask=batch.ignore_pixel_mask,
                        sample_weights=batch.sample_weights,
                    )
            loss.backward()
            zclip.clip(raw_model.parameters())
            if has_step_async:
                optimizer.step_async()
            else:
                optimizer.step()
            averagers.update(step, progress=progress)
    finally:
        pref.close()

    torch.cuda.synchronize(dev)
    train_s = time.perf_counter() - t_train0
    _apply_gen9_cooldown_bf16(raw_model, optimizer=None)
    unpatch_vos_loss_q4_wave7(unpatch_vos_loss_gen9_v2(criterion))
    _cleanup_gen8a_runtime(criterion, clear_fp8_sdpa=True)
    gc.collect()
    torch.cuda.empty_cache()

    # Run full apples-to-apples comparator on live Arm 8 weights across Primary (598) & Custom (1,285)
    from gb300_frontier_archs.gen9_frontier.arch_pillars import (
        patch_siren_640_coord_step,
        unpatch_siren_640_coord_step,
    )

    patch_siren_640_coord_step(raw_model)
    try:
        pri_res = evaluate_eval_v3_b43_manifest(
            raw_model,
            DEFAULT_PRIMARY_VAL_MANIFEST,
            mode="comparator",
            device=dev,
            batch_size=batch_size,
            run_ms640=True,
            run_ablations=True,
        )
        # Also time standalone production path (`evaluate_eval_v3_b43_production_batches`) on Primary!
        pri_prod_512 = evaluate_eval_v3_b43_manifest(
            raw_model,
            DEFAULT_PRIMARY_VAL_MANIFEST,
            mode="production",
            device=dev,
            batch_size=batch_size,
            use_ms640=False,
        )
        pri_prod_ms640 = evaluate_eval_v3_b43_manifest(
            raw_model,
            DEFAULT_PRIMARY_VAL_MANIFEST,
            mode="production",
            device=dev,
            batch_size=batch_size,
            use_ms640=True,
        )
        cus_res = (
            evaluate_eval_v3_b43_manifest(
                raw_model,
                DEFAULT_CUSTOM_VAL_MANIFEST,
                mode="comparator",
                device=dev,
                batch_size=batch_size,
                run_ms640=True,
                run_ablations=False,
            )
            if eval_custom
            else None
        )
    finally:
        unpatch_siren_640_coord_step(raw_model)

    result = {
        "benchmark": "eval_v3_b43_roizoom_gb300",
        "arm_anchor": G9_LOSSV2_ARM8,
        "weight_tag": "live",
        "train_steps": int(total_steps),
        "train_s": round(train_s, 3),
        "seed": int(seed),
        "config": asdict(EvalV3B43Config()),
        "primary": pri_res,
        "primary_production_512": {
            "eval_v3_b43_hmm_v2_jf": pri_prod_512["eval_v3_b43_hmm_v2_jf"],
            "eval_s": pri_prod_512["eval_s"],
            "eval_recompiles": pri_prod_512["eval_recompiles"],
            "cache_delta": pri_prod_512["cache_delta"],
            "b43_stats": pri_prod_512["b43_stats"],
        },
        "primary_production_ms640": {
            "eval_v3_b43_hmm_v2_jf": pri_prod_ms640["eval_v3_b43_hmm_v2_jf"],
            "eval_s": pri_prod_ms640["eval_s"],
            "eval_recompiles": pri_prod_ms640["eval_recompiles"],
            "cache_delta": pri_prod_ms640["cache_delta"],
            "b43_stats": pri_prod_ms640["b43_stats"],
        },
        "custom": cus_res,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Gen 9 Eval-v3 E2a + B4.3 ROI-Zoom-v3 Benchmark")
    parser.add_argument("--mode", choices=("speed-bench", "trained-bench"), default="speed-bench")
    parser.add_argument("--train-steps", type=int, default=1390)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-custom", action="store_true")
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args(list(argv) if argv is not None else None)

    out_path = Path(args.out_json) if args.out_json else None
    if args.mode == "trained-bench":
        res = _run_gb300_trained_benchmark(
            train_steps=int(args.train_steps),
            batch_size=int(args.batch_size),
            seed=int(args.seed),
            eval_custom=(not bool(args.no_custom)),
            out_json=out_path,
        )
        print(
            json.dumps(
                {
                    "train_steps": res["train_steps"],
                    "train_s": res["train_s"],
                    "pri_heads_jf": {k: v["jf"] for k, v in res["primary"]["heads"].items()},
                    "pri_deltas_pp": res["primary"]["deltas_pp"],
                    "pri_prod_wall_est_s": res["primary"]["prod_wall_est_s"],
                    "pri_prod_512_s": res["primary_production_512"]["eval_s"],
                    "pri_prod_ms640_s": res["primary_production_ms640"]["eval_s"],
                    "pri_recomp": res["primary"]["eval_recompiles"],
                    "pri_cache_delta": res["primary"]["cache_delta"],
                    "cus_heads_jf": (
                        {k: v["jf"] for k, v in res["custom"]["heads"].items()} if res["custom"] else None
                    ),
                    "cus_deltas_pp": res["custom"]["deltas_pp"] if res["custom"] else None,
                },
                indent=2,
            )
        )
        return res

    # Fast pure-speed / zero-recompile check on real compiled 400M model + real val manifest
    from gb300_frontier_archs.gen9_frontier.arch_pillars import (
        patch_siren_640_coord_step,
        unpatch_siren_640_coord_step,
    )
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from second_opt.vos.models import build_vos_model

    dev = torch.device("cuda")
    torch.manual_seed(int(args.seed))
    model = build_vos_model(
        "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        t_len=8,
        img_size=512,
        hyena_backend="triton",
        grad_checkpoint=False,
    ).to(dev)
    patch_siren_640_coord_step(model)
    apply_regional_compile(model, mode="default", dynamic=False)
    try:
        # Warm up compiled regions once at 512^2
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fr_w = torch.randn((2, 8, 3, 512, 512), device=dev, dtype=torch.bfloat16)
            pm_w = torch.zeros((2, 1, 512, 512), device=dev, dtype=torch.bfloat16)
            pm_w[:, :, 250:260, 250:260] = 1.0
            _ = model(fr_w, pm_w, return_aux=False)
        torch.cuda.synchronize(dev)

        val_pri = Path("/dev/shm/gb300_vos/manifests/val_videos_local.json")
        mb = int(args.max_batches) if int(args.max_batches) > 0 else None
        res = evaluate_eval_v3_b43_manifest(
            model,
            val_pri,
            mode="comparator",
            device=dev,
            batch_size=int(args.batch_size),
            max_batches=mb,
            run_ms640=True,
            run_ablations=True,
        )
    finally:
        unpatch_siren_640_coord_step(model)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({
        "n_clips": res["n_clips"],
        "prod_wall_est_s": res["prod_wall_est_s"],
        "timings_s": res["timings_s"],
        "eval_recompiles": res["eval_recompiles"],
        "cache_delta": res["cache_delta"],
        "b43_512_stats": res["stats"]["b43_512"],
    }, indent=2))
    return res


if __name__ == "__main__":
    main()
