"""Eval-v4.1 post-processing for sVOS evaluation (standalone; not wired into ``train_vos.py``).

Components
----------
- ``hmm_filter_occ_v3b`` / ``apply_hmm_bayes_v3b_gate``: identical to Eval-v3's HMM-Bayes-v2
  (``_hmm_filter_occ_adaptive`` + ``_apply_hmm_bayes_v2_gate``) except for two additions:
    (a) a causal reappearance override: when the filtered visibility at ``t-1`` is low and the raw
        occlusion head / mask peak at ``t`` show the object again, the transition prior is floored at
        ``0.50`` and the frame is exempt from hard-empty deletion;
    (b) peak protection: a frame whose top-16 mask peak is ``>= 0.78`` is never hard-deleted.
  With both additions disabled the outputs are bit-identical to HMM-Bayes-v2.
- ``roi_zoom_v41``: Path 1 is the Legacy 2-chunk ROI-Zoom-v2 (``ultra_area_thresh=0.0020``).
  Path 2 re-zooms jump / post-absence / out-of-box frames with a 2-frame ``[t=0 GT crop, t crop]``
  mini-tube around up to two mask peaks, gated by ``peak >= 0.40`` and ``occ >= 0.45``, and only
  writes the occlusion logit back when ``occ >= 0.50``.
- ``composed_eval_v41``: SAM2Long-v2 (unchanged) -> ``roi_zoom_v41``. Apply the v3b gate afterwards.

Causality
---------
``hmm_filter_occ_v3b``, ``apply_hmm_bayes_v3b_gate`` and ``roi_zoom_v41`` add no dependence on
frames after ``t``: frame ``t``'s decisions read only Pass-1 outputs at ``<= t``, frames ``<= t`` and the
``t=0`` prompt. Two caveats:
  1. SAM2Long-v2 (used by ``composed_eval_v41``, and by Legacy and Eval-v3) is NOT causal: its blend
     weight sums a path score over the whole clip tail and its anchor choice compares t=2..4.
  2. Gen 9B trunks are bidirectional, so Pass-1 itself depends on future frames.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


def _tv() -> Any:
    """Lazy import of ``train_vos`` helpers (avoids a circular import if ``train_vos`` imports this module)."""
    from second_opt.vos import train_vos

    return train_vos


def _u_from_cadj(c_adj: torch.Tensor) -> torch.Tensor:
    return ((c_adj.float() - 0.55) / 0.35).clamp(0.0, 1.0)


def mask_peak_and_area(mask_logits: torch.Tensor, k_peak: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-frame top-``k_peak`` mean mask probability and foreground pixel count, both ``(B, T)``."""
    B, T, _, H, W = mask_logits.shape
    p = torch.sigmoid(mask_logits.float())[:, :, 0]
    k = min(int(k_peak), max(1, H * W))
    p_peak = p.reshape(B, T, H * W).topk(k, dim=-1).values.mean(dim=-1)
    fg_area = (p >= 0.5).sum(dim=(-2, -1)).float()
    return p_peak, fg_area


@torch.inference_mode()
def hmm_filter_occ_v3b(
    occ_logits: torch.Tensor,
    mask_logits: torch.Tensor,
    c_adj: torch.Tensor,
    *,
    pin_t0_visible: bool = True,
    reapp_prev_thresh: float = 0.45,
    reapp_occ_hi: float = 0.52,
    reapp_occ_lo: float = 0.40,
    reapp_peak: float = 0.72,
    reapp_min_area: float = 16.0,
    reapp_prior_floor: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward-only correlation-adaptive 2-state HMM (HMM-Bayes-v2) plus a causal reappearance override.

    Returns ``(p_hmm, p_peak, reapp_override)``, each ``(B, T)``. Set ``reapp_prev_thresh=0.0`` to disable
    the override, which makes ``p_hmm`` bit-identical to ``train_vos._hmm_filter_occ_adaptive``.
    """
    occ_2d = occ_logits[:, :, 0] if occ_logits.ndim == 3 else occ_logits
    B, T = int(occ_2d.shape[0]), int(occ_2d.shape[1])
    p_raw = torch.sigmoid(occ_2d.float()).clamp(1e-5, 1.0 - 1e-5)
    p_peak, fg_area = mask_peak_and_area(mask_logits)
    u = _u_from_cadj(c_adj)
    stay_vis = 0.50 + 0.38 * u
    stay_abs = 0.50 + 0.25 * u

    p_hmm = torch.empty((B, T), device=occ_logits.device, dtype=torch.float32)
    reapp = torch.zeros((B, T), device=occ_logits.device, dtype=torch.bool)
    p_prev = torch.ones((B,), device=occ_logits.device, dtype=torch.float32) if pin_t0_visible else p_raw[:, 0]
    p_hmm[:, 0] = p_prev
    for t in range(1, T):
        prior_v = p_prev * stay_vis[:, t] + (1.0 - p_prev) * (1.0 - stay_abs[:, t])
        e_t = p_raw[:, t]
        evidence = (e_t >= float(reapp_occ_hi)) | (
            (e_t >= float(reapp_occ_lo)) & (p_peak[:, t] >= float(reapp_peak)) & (fg_area[:, t] >= float(reapp_min_area))
        )
        is_reapp = (p_prev < float(reapp_prev_thresh)) & evidence
        reapp[:, t] = is_reapp
        prior_v = torch.where(is_reapp, prior_v.clamp_min(float(reapp_prior_floor)), prior_v)
        num = prior_v * e_t
        den = num + (1.0 - prior_v) * (1.0 - e_t)
        p_prev = (num / den.clamp_min(1e-12)).clamp(0.0, 1.0)
        p_hmm[:, t] = p_prev
    return p_hmm, p_peak, reapp


@torch.inference_mode()
def apply_hmm_bayes_v3b_gate(
    mask_logits: torch.Tensor,
    p_hmm: torch.Tensor,
    p_peak: torch.Tensor,
    reapp_override: torch.Tensor,
    c_adj: torch.Tensor,
    *,
    gamma: float = 0.35,
    threshold: float = 0.5,
    peak_protect: float = 0.78,
) -> torch.Tensor:
    """HMM-Bayes-v2 knee gate with reappearance and peak protection on the hard-empty rule.

    Returns a boolean ``(B, T, 1, H, W)`` prediction. With ``reapp_override`` all False and
    ``peak_protect > 1`` this is bit-identical to ``train_vos._apply_hmm_bayes_v2_gate``.
    """
    B, T, _, H, W = mask_logits.shape
    p_mask = torch.sigmoid(mask_logits.float())
    u = _u_from_cadj(c_adj)
    is_jump = u < 0.55
    tau_vis = torch.where(is_jump, 0.85 - 0.15 * u, torch.full_like(u, 0.70))
    tau_hard = 0.52 - 0.14 * u
    empty_v2 = is_jump & ((p_hmm < tau_hard) | ((p_hmm < 0.58) & (p_peak < 0.82)))
    is_empty = empty_v2 & (~reapp_override) & (~(p_peak >= float(peak_protect)))
    if T > 0:
        is_empty[:, 0] = False
    knee = (p_hmm / tau_vis.clamp_min(1e-6)).clamp(0.0, 1.0).pow(float(gamma))
    pred = ((knee.view(B, T, 1, 1, 1) * p_mask) >= float(threshold)) & (~is_empty.view(B, T, 1, 1, 1))
    if T > 0:
        pred[:, 0] = p_mask[:, 0] >= float(threshold)
    return pred


def extract_top2_nms_peaks(
    pm_hw: torch.Tensor,
    *,
    min_peak_1: float = 0.40,
    min_peak_2: float = 0.25,
    max_peak_1_for_second: float = 0.72,
    min_sep_px: float = 96.0,
) -> list[tuple[float, float, float]]:
    """Up to two ``(peak, cy, cx)`` maxima of a ``(H, W)`` probability map (16x16 max-pool + 5x5 NMS)."""
    H, W = int(pm_hw.shape[0]), int(pm_hw.shape[1])
    stride = 16 if (H >= 64 and W >= 64) else max(1, min(H, W) // 8)
    grid = F.max_pool2d(pm_hw.view(1, 1, H, W), kernel_size=stride, stride=stride)[0, 0]
    nms_max = F.max_pool2d(grid.view(1, 1, *grid.shape), kernel_size=5, stride=1, padding=2)[0, 0]
    is_loc = (grid >= nms_max - 1e-7) & (grid >= float(min_peak_2))
    ys, xs = is_loc.nonzero(as_tuple=True)
    if ys.numel() == 0:
        return []
    vals = grid[ys, xs]
    order = torch.argsort(vals, descending=True)
    peaks: list[tuple[float, float, float]] = []
    for idx in order.tolist():
        v = float(vals[idx].item())
        cy = (float(ys[idx].item()) + 0.5) * float(stride)
        cx = (float(xs[idx].item()) + 0.5) * float(stride)
        if not peaks:
            if v < float(min_peak_1):
                break
            peaks.append((v, cy, cx))
            if v >= float(max_peak_1_for_second):
                break
        else:
            _, y0, x0 = peaks[0]
            if math.hypot(cy - y0, cx - x0) >= float(min_sep_px):
                peaks.append((v, cy, cx))
                break
    return peaks


def _bump(stats: dict[str, int] | None, key: str, n: int = 1) -> None:
    if stats is not None:
        stats[key] = stats.get(key, 0) + int(n)


@torch.inference_mode()
def roi_zoom_v41(
    eval_model: nn.Module,
    frames: torch.Tensor,
    prompt: torch.Tensor,
    base_mask_logits: torch.Tensor,
    base_occ_logits: torch.Tensor | None,
    amp_ctx_factory: Callable[[], Any],
    *,
    c_adj: torch.Tensor | None = None,
    smooth_area_thresh: float = 0.005,
    jump_area_thresh: float = 0.010,
    ultra_area_thresh: float = 0.0020,
    smooth_u_thresh: float = 0.55,
    post_abs_occ_thresh: float = 0.45,
    min_peak_1: float = 0.40,
    min_occ_curr: float = 0.45,
    occ_write_min: float = 0.50,
    border_reject_frac: float = 0.35,
    feather_px: int = 8,
    tta_hflip: bool = False,
    tta_batch_2x: bool = True,
    tta_max_batch: int = 8,
    tta_fusion: str = "conf_clamped",
    tta_clamp: float = 5.0,
    tta_conf_beta: float = 2.0,
    guard4_iou_thresh: float = 0.20,
    c1_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    orig_c1_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    enable_path2: bool = True,
    stats_out: dict[str, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    """ROI-Zoom-v4.1. Returns ``(out_logits, out_occ, path1_logits, path1_occ)``.

    Never mutates ``base_mask_logits`` / ``base_occ_logits``. ``path1_*`` may alias the base tensors when
    no clip is small enough for Path 1; treat them as read-only.
    """
    tv = _tv()
    B, T, _, H, W = base_mask_logits.shape
    if B == 0 or T < 2:
        return base_mask_logits, base_occ_logits, base_mask_logits, base_occ_logits

    c_adj_eff = c_adj if c_adj is not None else tv._compute_causal_adj_frame_corr(frames)
    u_bt = _u_from_cadj(c_adj_eff).detach().cpu()

    # ---- Path 1: Legacy 2-chunk ROI-Zoom-v2 (a0 < smooth_area_thresh) ----
    p1_l, p1_o, p1_dbg = tv._eval_roi_zoom_batch(
        eval_model, frames, prompt, base_mask_logits, base_occ_logits, amp_ctx_factory,
        mode="causal_chunked", area_thresh=float(smooth_area_thresh),
        ultra_area_thresh=float(ultra_area_thresh), border_reject_frac=border_reject_frac,
        feather_px=feather_px, return_occ=True, use_v2_tiers=True, use_v2_chunk2_anchor=True,
        c1_cache=c1_cache, orig_c1_cache=orig_c1_cache,
        tta_hflip=tta_hflip, tta_batch_2x=tta_batch_2x, tta_max_batch=tta_max_batch,
        tta_fusion=tta_fusion, tta_clamp=tta_clamp, tta_conf_beta=tta_conf_beta,
        return_debug=True,
    )
    if base_occ_logits is None:
        p1_o = None
    _bump(stats_out, "p1_c1_hits", int(p1_dbg.get("c1_cache_hits", 0)))
    if not enable_path2:
        return p1_l, p1_o, p1_l, p1_o

    out_l = p1_l.clone()
    out_o = p1_o.clone() if p1_o is not None else None

    # ---- Path 2: causal two-peak 2-frame [t=0, t] mini-tube recovery ----
    prompt_4d = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
    p0_bool = prompt_4d[:, 0] > 0.5
    area_frac = (p0_bool.sum(dim=(-2, -1)).float() / float(max(1, H * W))).cpu().tolist()
    occ_p_bt = (
        torch.sigmoid(base_occ_logits.float()).reshape(B, T).detach().cpu()
        if base_occ_logits is not None
        else torch.ones((B, T), dtype=torch.float32)
    )
    t_split = min(3, T - 1)
    mini_frames: list[torch.Tensor] = []
    mini_prompts: list[torch.Tensor] = []
    mini_meta: list[tuple[int, int, tuple[int, int, int, int], float, float, float]] = []

    for b in range(B):
        af = float(area_frac[b])
        if af <= 0.0 or af >= float(jump_area_thresh):
            continue
        bb0 = tv._mask_bbox_and_center(p0_bool[b])
        if bb0 is None:
            continue
        by0, by1, bx0, bx1, cy0, cx0 = bb0
        if af < float(ultra_area_thresh):
            base_s, alpha_b = 192, 0.85
        elif af < float(smooth_area_thresh):
            base_s, alpha_b = 256, 0.85
        else:
            base_s, alpha_b = 320, 0.70
        box0 = tv._compute_roi_crop_box(cy0, cx0, by1 - by0 + 1, bx1 - bx0 + 1, base_s, H, W)
        y0_0, y1_0, x0_0, x1_0 = box0
        fr0_up: torch.Tensor | None = None
        pm0_up: torch.Tensor | None = None
        p1_acc = set(p1_dbg.get("accepted", {}).get(b, []))
        c1_box = p1_dbg.get("chunk1_boxes", {}).get(b, box0)
        c2_box = p1_dbg.get("chunk2_boxes", {}).get(b, c1_box)

        for t in range(1, T):
            is_jump = float(u_bt[b, t].item()) < float(smooth_u_thresh)
            occ_prev = float(occ_p_bt[b, t - 1].item())
            occ_curr = float(occ_p_bt[b, t].item())
            is_post_abs = occ_prev < float(post_abs_occ_thresh)
            if af >= float(smooth_area_thresh) and (not is_jump) and (not is_post_abs):
                continue
            if occ_curr < float(min_occ_curr):
                continue
            peaks = extract_top2_nms_peaks(torch.sigmoid(base_mask_logits[b, t, 0].float()), min_peak_1=min_peak_1)
            if not peaks:
                continue
            _, p1_y, p1_x = peaks[0]
            ref_box = c1_box if t <= t_split else c2_box
            rcy = 0.5 * float(ref_box[0] + ref_box[1])
            rcx = 0.5 * float(ref_box[2] + ref_box[3])
            out_of_box = (math.hypot(p1_y - rcy, p1_x - rcx) > 0.35 * float(base_s)) or (t not in p1_acc)
            if af < float(smooth_area_thresh) and (not is_post_abs) and (not out_of_box):
                continue  # keep Path 1's accepted in-box crop
            if fr0_up is None:
                fr0_up = F.interpolate(
                    frames[b, 0:1, :, y0_0:y1_0, x0_0:x1_0].float(), size=(H, W), mode="bilinear", align_corners=False
                ).to(dtype=frames.dtype)[0]
                pm0_up = tv._upsample_prompt_crop(prompt_4d[b : b + 1, :, y0_0:y1_0, x0_0:x1_0], (H, W)).to(
                    dtype=frames.dtype
                )
            assert pm0_up is not None
            for pv, py, px in peaks:
                cbox = tv._compute_roi_crop_box(py, px, by1 - by0 + 1, bx1 - bx0 + 1, base_s, H, W)
                cy0_, cy1_, cx0_, cx1_ = cbox
                frt_up = F.interpolate(
                    frames[b, t : t + 1, :, cy0_:cy1_, cx0_:cx1_].float(), size=(H, W), mode="bilinear", align_corners=False
                ).to(dtype=frames.dtype)[0]
                mini_frames.append(torch.stack([fr0_up, frt_up], dim=0))
                mini_prompts.append(pm0_up)
                mini_meta.append((b, t, cbox, alpha_b, pv, occ_curr))

    _bump(stats_out, "mini_candidates", len(mini_frames))
    if not mini_frames:
        return out_l, out_o, p1_l, p1_o

    # 2 * mini_mb * d_model must stay <= 65535 (CUDA gridDim.y cap in HyenaND's Q3 conv1d kernel).
    mini_mb = max(4, min(12, int(tta_max_batch)))
    best: dict[tuple[int, int], tuple[float, tuple[int, int, int, int], torch.Tensor, float | None, float, float]] = {}
    M = len(mini_frames)
    for i0 in range(0, M, mini_mb):
        i1 = min(M, i0 + mini_mb)
        fr_m = torch.stack(mini_frames[i0:i1], dim=0).contiguous()
        pm_m = torch.stack(mini_prompts[i0:i1], dim=0).contiguous()
        z_m, o_m, z1_m, _, z2_m = tv._eval_model_forward_tta(
            eval_model, fr_m, pm_m, amp_ctx_factory,
            tta_hflip=tta_hflip, batch_2x=tta_batch_2x, max_batch=mini_mb,
            fusion_mode=tta_fusion, clamp_val=tta_clamp, conf_beta=tta_conf_beta,
            return_flip=True,
        )
        for k in range(i1 - i0):
            b, t, cbox, alpha_b, peak_v, base_occ_p = mini_meta[i0 + k]
            y0, y1, x0, x1 = cbox
            sh, sw = y1 - y0, x1 - x0
            roi_crop = F.interpolate(z_m[k : k + 1, 1].float(), size=(sh, sw), mode="bilinear", align_corners=False)[0, 0]
            roi_bin = roi_crop > 0.0
            roi_area = float(roi_bin.sum().item())
            if roi_area < 4.0:
                _bump(stats_out, "g3_rej")
                continue
            bw = min(2, sh, sw)
            bmask = torch.zeros((sh, sw), device=roi_bin.device, dtype=torch.bool)
            if y0 > 0:
                bmask[:bw, :] = True
            if y1 < H:
                bmask[sh - bw :, :] = True
            if x0 > 0:
                bmask[:, :bw] = True
            if x1 < W:
                bmask[:, sw - bw :] = True
            if bool(bmask.any().item()) and float((roi_bin & bmask).sum().item()) / roi_area > float(border_reject_frac):
                _bump(stats_out, "g1_rej")
                continue
            cy_lo, cy_hi = int(round(0.15 * sh)), int(round(0.85 * sh))
            cx_lo, cx_hi = int(round(0.15 * sw)), int(round(0.85 * sw))
            if cy_hi > cy_lo and cx_hi > cx_lo:
                if float(roi_bin[cy_lo:cy_hi, cx_lo:cx_hi].sum().item()) / roi_area < 0.50:
                    _bump(stats_out, "g5_rej")
                    continue
            roi_occ_logit = float(o_m[k, 1].float().reshape(()).item()) if o_m is not None else None
            roi_occ_p = 1.0 / (1.0 + math.exp(-roi_occ_logit)) if roi_occ_logit is not None else 1.0
            fg_conf = float((torch.sigmoid(roi_crop) * roi_bin.float()).sum().item()) / roi_area
            if peak_v < 0.55 and (roi_occ_p < max(0.45, base_occ_p - 0.10) or fg_conf < 0.58):
                _bump(stats_out, "g6_rej")
                continue
            eff_alpha = float(alpha_b)
            if tta_hflip and float(guard4_iou_thresh) > 0.0:
                b1c, b2c = z1_m[k, 1, 0] > 0.0, z2_m[k, 1, 0] > 0.0
                uni = float((b1c | b2c).sum().item())
                if uni > 0.0 and float((b1c & b2c).sum().item()) / uni < float(guard4_iou_thresh):
                    eff_alpha *= 0.5
                    _bump(stats_out, "g4_half")
            score = roi_occ_p * fg_conf
            prev = best.get((b, t))
            if prev is None or score > prev[0]:
                best[(b, t)] = (score, cbox, roi_crop, roi_occ_logit, eff_alpha, base_occ_p)

    _bump(stats_out, "mini_accepted", len(best))
    for (b, t), (_, cbox, roi_crop, roi_occ_logit, eff_alpha, base_occ_p) in best.items():
        y0, y1, x0, x1 = cbox
        w2d = tv._make_cosine_feather_2d(y0, y1, x0, x1, H, W, feather_px, frames.device)
        eff_w = eff_alpha * w2d
        base_crop = base_mask_logits[b, t, 0, y0:y1, x0:x1].float()
        out_l[b, t, 0] = base_mask_logits[b, t, 0]  # replace any Path-1 paste on this frame
        out_l[b, t, 0, y0:y1, x0:x1] = ((1.0 - eff_w) * base_crop + eff_w * roi_crop).to(dtype=out_l.dtype)
        if out_o is not None and base_occ_logits is not None:
            out_o[b, t] = base_occ_logits[b, t]
            if roi_occ_logit is not None and base_occ_p >= float(occ_write_min):
                w_occ = 0.5 * eff_alpha
                out_o[b, t] = ((1.0 - w_occ) * base_occ_logits[b, t].float() + w_occ * float(roi_occ_logit)).to(
                    dtype=out_o.dtype
                )
    return out_l, out_o, p1_l, p1_o


@torch.inference_mode()
def composed_eval_v41(
    eval_model: nn.Module,
    frames: torch.Tensor,
    prompt: torch.Tensor,
    mask_logits: torch.Tensor,
    occ_logits: torch.Tensor | None,
    amp_ctx_factory: Callable[[], Any],
    *,
    c_adj: torch.Tensor | None = None,
    s2l_min_area: float = 256.0,
    tta_hflip: bool = True,
    tta_batch_2x: bool = True,
    tta_max_batch: int = 8,
    tta_fusion: str = "conf_clamped",
    tta_clamp: float = 5.0,
    tta_conf_beta: float = 2.0,
    guard4_iou_thresh: float = 0.20,
    c1_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    stats_out: dict[str, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    """SAM2Long-v2 (clips with ``t=0`` prompt area ``>= s2l_min_area``) -> ``roi_zoom_v41``.

    Returns the pre-HMM ``(logits, occ, path1_logits, path1_occ)``; apply ``hmm_filter_occ_v3b`` +
    ``apply_hmm_bayes_v3b_gate`` to the first two.
    """
    tv = _tv()
    s2l_l, s2l_o = tv._eval_sam2long_batch(
        eval_model, frames, mask_logits, occ_logits, amp_ctx_factory,
        return_occ=True, tta_hflip=tta_hflip, tta_batch_2x=tta_batch_2x, tta_max_batch=tta_max_batch,
        tta_fusion=tta_fusion, tta_clamp=tta_clamp, tta_conf_beta=tta_conf_beta,
    )
    p0 = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
    use_s2l = (p0[:, 0] > 0.5).sum(dim=(-2, -1)).float() >= float(s2l_min_area)
    base_l = torch.where(use_s2l.view(-1, 1, 1, 1, 1), s2l_l, mask_logits)
    if occ_logits is not None and s2l_o is not None:
        base_o = torch.where(use_s2l.view(-1, *([1] * (occ_logits.ndim - 1))), s2l_o, occ_logits)
    else:
        base_o = s2l_o if s2l_o is not None else occ_logits
    return roi_zoom_v41(
        eval_model, frames, prompt, base_l, base_o, amp_ctx_factory,
        c_adj=c_adj, tta_hflip=tta_hflip, tta_batch_2x=tta_batch_2x, tta_max_batch=tta_max_batch,
        tta_fusion=tta_fusion, tta_clamp=tta_clamp, tta_conf_beta=tta_conf_beta,
        guard4_iou_thresh=guard4_iou_thresh, c1_cache=c1_cache, stats_out=stats_out,
    )
