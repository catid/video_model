"""LPT-sharded, uncompiled GPU VOS evaluation & Parallel Multi-EMA scoring utilities.

Reuses the verified 0-pixel-diff GPU `F.conv2d` contour-F and Jaccard metrics from
`/home/catid/edge_video/src/metrics/vos_metrics.py`, and loads validation videos via
`/home/catid/distill_vos/src/data/` (falling back cleanly to `/home/catid/edge_video/src/data/`
if `distill_vos/src/data` is not yet present).
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import importlib.util
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from src.optim.ema import MultiEMATracker

EDGE_VIDEO_SRC = Path("/home/catid/edge_video/src")


def _load_module_from_path(module_name: str, file_path: Path):
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {module_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def get_vos_metrics_funcs():
    """Return `(evaluate_video_predictions, aggregate_dataset_metrics)` from verified VOS metrics."""
    try:
        from src.metrics import aggregate_dataset_metrics, evaluate_video_predictions  # type: ignore

        return evaluate_video_predictions, aggregate_dataset_metrics
    except Exception:
        mod = _load_module_from_path(
            "_edge_video_vos_metrics", EDGE_VIDEO_SRC / "metrics" / "vos_metrics.py"
        )
        return mod.evaluate_video_predictions, mod.aggregate_dataset_metrics


def get_vos_dataset_classes():
    """Return `(VOSTrainClipDataset, VOSValVideoDataset)` preferring `distill_vos/src/data`."""
    try:
        from src.data import VOSTrainClipDataset, VOSValVideoDataset  # type: ignore

        return VOSTrainClipDataset, VOSValVideoDataset
    except Exception:
        mod = _load_module_from_path(
            "_edge_video_vos_dataset", EDGE_VIDEO_SRC / "data" / "vos_dataset.py"
        )
        return mod.VOSTrainClipDataset, mod.VOSValVideoDataset


def assign_videos_lpt(
    videos: Sequence[Mapping[str, Any]],
    world_size: int,
) -> List[List[int]]:
    """Deterministic greedy min-load LPT sharding across DDP ranks by descending `T * K`."""
    if world_size <= 1:
        return [list(range(len(videos)))]

    weighted: List[Tuple[int, int]] = []
    for idx, v in enumerate(videos):
        n_frames = max(int(v.get("num_frames", len(v.get("frames", [])))), 1)
        n_objs = max(int(v.get("num_objects", len(v.get("object_ids", [])))), 1)
        weighted.append((n_frames * n_objs, idx))
    weighted.sort(key=lambda item: (-item[0], item[1]))

    rank_bins: List[List[int]] = [[] for _ in range(world_size)]
    rank_loads = [0] * world_size
    for load, idx in weighted:
        target_rank = min(range(world_size), key=lambda r: (rank_loads[r], r))
        rank_bins[target_rank].append(idx)
        rank_loads[target_rank] += load
    return rank_bins


_VALID_HMM_MODES: Tuple[str, ...] = ("offline", "causal", "causal_v3b")


def _normalize_hmm_mode(hmm_mode: str) -> str:
    mode = str(hmm_mode or "offline").strip().lower()
    if mode not in _VALID_HMM_MODES:
        raise ValueError(
            f"hmm_mode must be one of {_VALID_HMM_MODES}, got {hmm_mode!r}"
        )
    return mode


def hmm_smooth_occ_posterior(
    occ_scores: torch.Tensor,
    stay_prob: float = 0.80,
    *,
    from_logits: bool = False,
    pin_t0_visible: bool = True,
    thresh_bias: float = 0.0,
    causal: bool = False,
) -> torch.Tensor:
    """Overflow-proof exact log-space 2-state HMM visibility posterior.

    When `causal=False` (legacy offline default), computes the exact offline Forward-Backward
    smoothed marginal `P(s_t = 1 | z_{0:T-1})` using per-step log-sum-exp normalization
    (`torch.logaddexp`, numerically stable for `T = 1..10,000+`).
    When `causal=True` (128M-P1-08 causal mode), computes the strictly causal forward-filtered
    posterior `P(s_t = 1 | z_{0:t})` with zero future-frame lookahead.

    Args:
        occ_scores: `(T,)`, `(B, T)`, or `(B, T, 1)` visibility probabilities (or logits if `from_logits=True`).
        stay_prob: self-transition probability `P(s_t == s_{t-1})` in `(0, 1)` (default `0.80`).
        from_logits: if True, treat `occ_scores` as emission log-odds; otherwise probabilities in `[0, 1]`.
        pin_t0_visible: if True, pins `P(s_0 = 1) = 1.0` (ground-truth prompt frame anchor).
        thresh_bias: optional scalar shift subtracted from emission log-odds.
        causal: if True, run strictly forward-only filtering (`0.0` future-frame leakage).
    Returns:
        `float32` tensor in `[0, 1]` matching exact `occ_scores.shape`.
    """
    sp_raw = float(stay_prob)
    if not (0.0 < sp_raw < 1.0):
        raise ValueError(f"hmm_stay_prob must be in (0, 1), got {stay_prob}")

    orig_shape = occ_scores.shape
    x = occ_scores.float()
    if x.ndim == 1:
        x = x.unsqueeze(0)
    elif x.ndim == 3 and x.shape[-1] == 1:
        x = x.squeeze(-1)
    elif x.ndim != 2:
        raise ValueError(f"Expected 1D/2D/3D occ_scores, got shape={tuple(orig_shape)}")

    bsz, t_len = x.shape
    device = x.device
    if t_len == 0:
        return torch.zeros(orig_shape, dtype=torch.float32, device=device)

    if from_logits:
        logits = x
    else:
        p = x.clamp(1e-6, 1.0 - 1e-6)
        logits = torch.log(p) - torch.log1p(-p)
    if float(thresh_bias) != 0.0:
        logits = logits - float(thresh_bias)

    if t_len == 1:
        out_1 = (
            torch.ones((bsz, 1), dtype=torch.float32, device=device)
            if pin_t0_visible
            else torch.sigmoid(logits)
        )
        return out_1.reshape(orig_shape)

    emit_1 = F.logsigmoid(logits)   # [B, T]
    emit_0 = F.logsigmoid(-logits)  # [B, T]

    sp = max(1e-6, min(1.0 - 1e-6, sp_raw))
    log_stay = math.log(sp)
    log_switch = math.log(1.0 - sp)

    # Forward pass (normalized per step via logaddexp -> overflow/underflow proof)
    if pin_t0_visible:
        a0 = torch.full((bsz,), -1e9, dtype=torch.float32, device=device)
        a1 = torch.zeros((bsz,), dtype=torch.float32, device=device)
    else:
        a0 = emit_0[:, 0]
        a1 = emit_1[:, 0]
        z0 = torch.logaddexp(a0, a1)
        a0 = a0 - z0
        a1 = a1 - z0

    alpha0: List[torch.Tensor] = [a0]
    alpha1: List[torch.Tensor] = [a1]
    for t in range(1, t_len):
        na0 = torch.logaddexp(a0 + log_stay, a1 + log_switch) + emit_0[:, t]
        na1 = torch.logaddexp(a0 + log_switch, a1 + log_stay) + emit_1[:, t]
        zt = torch.logaddexp(na0, na1)
        a0 = na0 - zt
        a1 = na1 - zt
        alpha0.append(a0)
        alpha1.append(a1)

    log_a0 = torch.stack(alpha0, dim=1)
    log_a1 = torch.stack(alpha1, dim=1)
    if causal:
        post = torch.sigmoid(log_a1 - log_a0)
        if pin_t0_visible:
            ones_t0 = torch.ones((bsz, 1), dtype=torch.float32, device=device)
            post = torch.cat([ones_t0, post[:, 1:]], dim=1)
        return post.reshape(orig_shape)

    # Offline backward pass (normalized per step)
    b0 = torch.zeros((bsz,), dtype=torch.float32, device=device)
    b1 = torch.zeros((bsz,), dtype=torch.float32, device=device)
    beta0: List[torch.Tensor] = [b0]
    beta1: List[torch.Tensor] = [b1]
    for t in range(t_len - 2, -1, -1):
        e0_next = emit_0[:, t + 1] + b0
        e1_next = emit_1[:, t + 1] + b1
        nb0 = torch.logaddexp(log_stay + e0_next, log_switch + e1_next)
        nb1 = torch.logaddexp(log_switch + e0_next, log_stay + e1_next)
        zb = torch.logaddexp(nb0, nb1)
        b0 = nb0 - zb
        b1 = nb1 - zb
        beta0.append(b0)
        beta1.append(b1)
    beta0.reverse()
    beta1.reverse()

    log_b0 = torch.stack(beta0, dim=1)
    log_b1 = torch.stack(beta1, dim=1)
    log_odds = (log_a1 + log_b1) - (log_a0 + log_b0)
    post = torch.sigmoid(log_odds)
    if pin_t0_visible:
        ones_t0 = torch.ones((bsz, 1), dtype=torch.float32, device=device)
        post = torch.cat([ones_t0, post[:, 1:]], dim=1)
    return post.reshape(orig_shape)


def compute_causal_adj_frame_continuity(
    frames_t3hw: torch.Tensor,
    *,
    c_lo: float = 0.55,
    c_hi: float = 0.90,
    pool_hw: int = 16,
) -> torch.Tensor:
    """Strictly causal adjacent-frame visual continuity `u[t-1] in [0, 1]` for `t = 1..T-1`.

    Uses downsampled `(pool_hw x pool_hw)` mean-centered cosine similarity between consecutive
    frames `(t-1, t)` only — exact `0.0` future-frame leakage. Returns shape `[max(T-1, 0)]`
    in float32. Constant/static frames map cleanly to `u = 1.0`.
    """
    if frames_t3hw.ndim != 4:
        raise ValueError(
            f"Expected 4D [T, C, H, W] frames, got shape={tuple(frames_t3hw.shape)}"
        )
    t_len = int(frames_t3hw.shape[0])
    device = frames_t3hw.device
    if t_len <= 1:
        return torch.ones((0,), dtype=torch.float32, device=device)
    p_sz = max(4, int(pool_hw))
    f_small = F.interpolate(
        frames_t3hw.float(), size=(p_sz, p_sz), mode="bilinear", align_corners=False
    ).reshape(t_len, -1)
    f_cent = f_small - f_small.mean(dim=-1, keepdim=True)
    norms = f_cent.norm(dim=-1, keepdim=True)
    prev_c, cur_c = f_cent[:-1], f_cent[1:]
    prev_n, cur_n = norms[:-1], norms[1:]
    denom = (prev_n * cur_n).squeeze(-1)
    both_static = (prev_n.squeeze(-1) < 1e-6) & (cur_n.squeeze(-1) < 1e-6)
    cos_adj = torch.where(
        both_static,
        torch.ones_like(denom),
        torch.where(
            denom > 1e-12,
            (prev_c * cur_c).sum(dim=-1) / denom.clamp_min(1e-12),
            torch.zeros_like(denom),
        ),
    )
    span = max(1e-6, float(c_hi) - float(c_lo))
    return ((cos_adj - float(c_lo)) / span).clamp(0.0, 1.0)


def hmm_filter_occ_posterior_v3b(
    occ_scores: torch.Tensor,
    adj_continuity: Optional[torch.Tensor] = None,
    *,
    from_logits: bool = False,
    pin_t0_visible: bool = True,
    thresh_bias: float = 0.0,
    stay_vis_base: float = 0.50,
    stay_vis_gain: float = 0.38,
    stay_abs_base: float = 0.50,
    stay_abs_gain: float = 0.25,
) -> torch.Tensor:
    """Strictly causal forward-only correlation-adaptive `HMM-v3b` visibility filter `P(s_t=1 | z_{0:t})`.

    Zero backward pass & exact `0.0` future-frame leakage:
      - Across abrupt cuts (`u -> 0`): `stay_vis = stay_abs = 0.50` (prevents `t=0` pin bleed).
      - On smooth motion (`u -> 1`): `stay_vis = 0.88`, `stay_abs = 0.75` (full anti-flicker).
    """
    orig_shape = occ_scores.shape
    x = occ_scores.float()
    if x.ndim == 1:
        x = x.unsqueeze(0)
    elif x.ndim == 3 and x.shape[-1] == 1:
        x = x.squeeze(-1)
    elif x.ndim != 2:
        raise ValueError(f"Expected 1D/2D/3D occ_scores, got shape={tuple(orig_shape)}")

    bsz, t_len = x.shape
    device = x.device
    if t_len == 0:
        return torch.zeros(orig_shape, dtype=torch.float32, device=device)

    if from_logits:
        logits = x
    else:
        p = x.clamp(1e-6, 1.0 - 1e-6)
        logits = torch.log(p) - torch.log1p(-p)
    if float(thresh_bias) != 0.0:
        logits = logits - float(thresh_bias)

    if t_len == 1:
        out_1 = (
            torch.ones((bsz, 1), dtype=torch.float32, device=device)
            if pin_t0_visible
            else torch.sigmoid(logits)
        )
        return out_1.reshape(orig_shape)

    if adj_continuity is None:
        u = torch.ones((bsz, t_len - 1), dtype=torch.float32, device=device)
    else:
        u_raw = adj_continuity.to(device=device, dtype=torch.float32)
        if u_raw.ndim == 1:
            if int(u_raw.shape[0]) != t_len - 1:
                raise ValueError(
                    f"adj_continuity length ({int(u_raw.shape[0])}) != T-1 ({t_len - 1})"
                )
            u = u_raw.unsqueeze(0).expand(bsz, t_len - 1)
        elif u_raw.ndim == 2 and tuple(u_raw.shape) == (bsz, t_len - 1):
            u = u_raw
        else:
            raise ValueError(
                f"Expected adj_continuity shape {(t_len - 1,)} or {(bsz, t_len - 1)}, "
                f"got {tuple(u_raw.shape)}"
            )
        u = u.clamp(0.0, 1.0)

    emit_1 = F.logsigmoid(logits)
    emit_0 = F.logsigmoid(-logits)

    if pin_t0_visible:
        a0 = torch.full((bsz,), -1e9, dtype=torch.float32, device=device)
        a1 = torch.zeros((bsz,), dtype=torch.float32, device=device)
    else:
        a0 = emit_0[:, 0]
        a1 = emit_1[:, 0]
        z0 = torch.logaddexp(a0, a1)
        a0 = a0 - z0
        a1 = a1 - z0

    p_steps: List[torch.Tensor] = [
        torch.ones((bsz,), dtype=torch.float32, device=device)
        if pin_t0_visible
        else torch.sigmoid(a1 - a0)
    ]
    for t in range(1, t_len):
        u_t = u[:, t - 1]
        sv = (float(stay_vis_base) + float(stay_vis_gain) * u_t).clamp(1e-5, 1.0 - 1e-5)
        sa = (float(stay_abs_base) + float(stay_abs_gain) * u_t).clamp(1e-5, 1.0 - 1e-5)
        na0 = torch.logaddexp(a0 + torch.log(sa), a1 + torch.log(1.0 - sv)) + emit_0[:, t]
        na1 = torch.logaddexp(a0 + torch.log(1.0 - sa), a1 + torch.log(sv)) + emit_1[:, t]
        zt = torch.logaddexp(na0, na1)
        a0 = na0 - zt
        a1 = na1 - zt
        p_steps.append(torch.sigmoid(a1 - a0))

    return torch.stack(p_steps, dim=1).reshape(orig_shape)


def _apply_hmm_gating_to_slot_logits(
    z_slot_rel: torch.Tensor,
    p_hmm_sub: torch.Tensor,
    *,
    hmm_mode: str,
    gamma: float,
    logit_thresh: float,
    u_sub: Optional[torch.Tensor] = None,
    presence_topk: int = 16,
) -> torch.Tensor:
    """Apply HMM-Bayes or strictly causal `HMM-v3b` gating to `[T_sub, H, W]` FG-vs-BG log-odds."""
    z_sub = z_slot_rel.clamp(-30.0, 30.0)
    if hmm_mode == "causal_v3b":
        t_sub, h_s, w_s = z_sub.shape
        if t_sub == 0:
            return z_sub
        u_v = (
            torch.ones((t_sub,), dtype=torch.float32, device=z_sub.device)
            if u_sub is None
            else u_sub.to(device=z_sub.device, dtype=torch.float32).clamp(0.0, 1.0)
        )
        p_mask = torch.sigmoid(z_sub)
        q_top = min(max(int(presence_topk), 1), max(h_s * w_s, 1))
        p_peak = torch.topk(p_mask.reshape(t_sub, -1), k=q_top, dim=-1, sorted=False).values.mean(dim=-1)
        tau_hard = 0.52 - 0.14 * u_v
        tau_vis = (0.85 - 0.15 * u_v).clamp_min(1e-4)
        hard_empty = (p_hmm_sub < tau_hard) | ((p_hmm_sub < 0.58) & (p_peak < 0.82))
        knee_scale = (p_hmm_sub / tau_vis).clamp(0.0, 1.0).pow(float(gamma))
        log_p_gated = torch.log(knee_scale.clamp_min(1e-7)).view(-1, 1, 1) + F.logsigmoid(z_sub)
        z_gated = (
            log_p_gated
            - torch.log((-torch.expm1(log_p_gated)).clamp_min(1e-30))
            - logit_thresh
        )
        return torch.where(hard_empty.view(-1, 1, 1), torch.full_like(z_gated, -30.0), z_gated)

    p_view = p_hmm_sub.view(-1, 1, 1)
    log_p_gated = float(gamma) * torch.log(p_view.clamp_min(1e-7)) + F.logsigmoid(z_sub)
    return log_p_gated - torch.log((-torch.expm1(log_p_gated)).clamp_min(1e-30)) - logit_thresh


def apply_causal_hmm_v3b_to_multiobj_logits(
    logits_tkp1hw: torch.Tensor,
    *,
    frames_t3hw: Optional[torch.Tensor] = None,
    object_first_frames: Optional[Sequence[int]] = None,
    occ_logits_tk: Optional[torch.Tensor] = None,
    gamma: float = 0.35,
    thresh: float = 0.50,
    presence_topk: int = 16,
    thresh_bias: float = 0.0,
    c_lo: float = 0.55,
    c_hi: float = 0.90,
    preserve_first_frame: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal forward-only `HMM-v3b` gating on multi-object VOS logits `[T, K+1, H, W]`.

    Guarantees exact `0.0` future-frame leakage: output at frame `t` depends strictly on
    frames/logits/occ `<= t` (zero backward pass). Combines correlation-adaptive forward HMM
    filtering with Dual-Evidence soft-knee attenuation and hard absent-frame ghost suppression.
    """
    return apply_hmm_bayes_to_multiobj_logits(
        logits_tkp1hw,
        object_first_frames=object_first_frames,
        occ_logits_tk=occ_logits_tk,
        stay_prob=0.80,
        gamma=gamma,
        thresh=thresh,
        presence_topk=presence_topk,
        thresh_bias=thresh_bias,
        preserve_first_frame=preserve_first_frame,
        hmm_mode="causal_v3b",
        frames_t3hw=frames_t3hw,
        c_lo=c_lo,
        c_hi=c_hi,
    )


def extract_frame_presence_logits(
    obj_logits_tkhw: torch.Tensor,
    presence_topk: int = 16,
) -> torch.Tensor:
    """Extract per-frame object presence logits `[T, K]` via top-k spatial logit mean."""
    if obj_logits_tkhw.ndim != 4:
        raise ValueError(
            f"Expected 4D [T, K, H, W] object logits, got shape={tuple(obj_logits_tkhw.shape)}"
        )
    t_len, k, h, w = obj_logits_tkhw.shape
    if t_len == 0 or k == 0:
        return torch.zeros((t_len, k), dtype=torch.float32, device=obj_logits_tkhw.device)
    q = min(max(int(presence_topk), 1), h * w)
    flat = obj_logits_tkhw.float().reshape(t_len, k, h * w)
    top_vals = torch.topk(flat, k=q, dim=-1, sorted=False).values
    return top_vals.mean(dim=-1)


def apply_hmm_bayes_to_multiobj_logits(
    logits_tkp1hw: torch.Tensor,
    *,
    object_first_frames: Optional[Sequence[int]] = None,
    occ_logits_tk: Optional[torch.Tensor] = None,
    stay_prob: float = 0.80,
    gamma: float = 0.50,
    thresh: float = 0.50,
    presence_topk: int = 16,
    thresh_bias: float = 0.0,
    preserve_first_frame: bool = True,
    hmm_mode: str = "offline",
    frames_t3hw: Optional[torch.Tensor] = None,
    c_lo: float = 0.55,
    c_hi: float = 0.90,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-train-cost `HMM-Bayes` / causal `HMM-v3b` temporal gating on `[T, K+1, H, W]` logits.

    Modes (`hmm_mode`):
      - `"offline"` (legacy default): offline Forward-Backward smoother `P(s_t=1 | z_{0:T-1})`.
      - `"causal"`: strictly causal forward-only stationary HMM filter `P(s_t=1 | z_{0:t})`.
      - `"causal_v3b"`: strictly causal forward-only correlation-adaptive `HMM-v3b` with
        Dual-Evidence soft-knee attenuation and hard absent-frame empty gating (`0.0` future leak).

    Channel `0` (background), pre-entry frames `t < t_first_k`, and prompt frames are preserved.
    """
    if logits_tkp1hw.ndim != 4 or logits_tkp1hw.shape[1] < 1:
        raise ValueError(
            f"Expected 4D [T, K+1, H, W] logits, got shape={tuple(logits_tkp1hw.shape)}"
        )
    mode = _normalize_hmm_mode(hmm_mode)
    g_val = float(gamma)
    if not math.isfinite(g_val) or g_val < 0.0:
        raise ValueError(f"hmm_gamma must be finite and >= 0.0, got {gamma}")
    th_val = float(thresh)
    if not (0.0 < th_val < 1.0):
        raise ValueError(f"hmm_thresh must be in (0, 1), got {thresh}")
    sp_val = float(stay_prob)
    if not (0.0 < sp_val < 1.0):
        raise ValueError(f"hmm_stay_prob must be in (0, 1), got {stay_prob}")

    out = logits_tkp1hw.float().clone()
    t_len, kp1, _h, _w = out.shape
    k = kp1 - 1
    device = out.device
    p_hmm_tk = torch.zeros((t_len, k), dtype=torch.float32, device=device)
    if t_len == 0 or k == 0:
        return out, p_hmm_tk

    if object_first_frames is not None and len(object_first_frames) != k:
        raise ValueError(
            f"object_first_frames length ({len(object_first_frames)}) != num_objects ({k})"
        )

    if occ_logits_tk is not None:
        if tuple(occ_logits_tk.shape) != (t_len, k):
            raise ValueError(
                f"occ_logits_tk must have shape {(t_len, k)}, got {tuple(occ_logits_tk.shape)}"
            )
        occ_tk = occ_logits_tk.to(device=device, dtype=torch.float32)
    else:
        occ_tk = extract_frame_presence_logits(
            out[:, 1:] - out[:, :1], presence_topk=presence_topk
        )

    u_adj: Optional[torch.Tensor] = None
    if mode == "causal_v3b":
        if frames_t3hw is not None and t_len >= 2:
            if int(frames_t3hw.shape[0]) != t_len:
                raise ValueError(
                    f"frames_t3hw length ({int(frames_t3hw.shape[0])}) != T ({t_len})"
                )
            u_adj = compute_causal_adj_frame_continuity(
                frames_t3hw.to(device=device), c_lo=c_lo, c_hi=c_hi
            )
        else:
            u_adj = torch.ones((max(t_len - 1, 0),), dtype=torch.float32, device=device)

    logit_thresh = math.log(th_val / (1.0 - th_val))
    for slot_idx in range(k):
        t0 = 0 if object_first_frames is None else max(0, min(int(object_first_frames[slot_idx]), t_len))
        if t0 >= t_len:
            continue
        if mode == "causal_v3b":
            assert u_adj is not None
            u_span = u_adj[t0 : t_len - 1] if (t_len - t0) >= 2 else u_adj[:0]
            p_k = hmm_filter_occ_posterior_v3b(
                occ_tk[t0:, slot_idx],
                adj_continuity=u_span,
                from_logits=True,
                pin_t0_visible=True,
                thresh_bias=thresh_bias,
            )
        else:
            p_k = hmm_smooth_occ_posterior(
                occ_tk[t0:, slot_idx],
                stay_prob=sp_val,
                from_logits=True,
                pin_t0_visible=True,
                thresh_bias=thresh_bias,
                causal=(mode == "causal"),
            )  # [T - t0]
        p_hmm_tk[t0:, slot_idx] = p_k

        gate_start = (t0 + 1) if preserve_first_frame else t0
        if gate_start >= t_len:
            continue
        z_rel = out[gate_start:, slot_idx + 1] - out[gate_start:, 0]
        p_sub = p_k[gate_start - t0 :]
        u_sub: Optional[torch.Tensor] = None
        if mode == "causal_v3b":
            assert u_adj is not None
            if gate_start == 0:
                u_sub = torch.cat(
                    [torch.ones((1,), dtype=torch.float32, device=device), u_adj], dim=0
                )
            else:
                u_sub = u_adj[gate_start - 1 : t_len - 1]
        z_gated = _apply_hmm_gating_to_slot_logits(
            z_rel,
            p_sub,
            hmm_mode=mode,
            gamma=g_val,
            logit_thresh=logit_thresh,
            u_sub=u_sub,
            presence_topk=presence_topk,
        )
        out[gate_start:, slot_idx + 1] = out[gate_start:, 0] + z_gated

    return out, p_hmm_tk


def combine_hflip_tta_probs(
    logits_orig: torch.Tensor,
    logits_flip_unflipped: torch.Tensor,
) -> torch.Tensor:
    """Average multi-object softmax probabilities from original and unflipped H-flip passes.

    Args:
        logits_orig: `[T, K+1, H, W]` multi-object logits from original orientation.
        logits_flip_unflipped: `[T, K+1, H, W]` logits from H-flipped pass, unflipped back along W.

    Returns:
        `[T, K+1, H, W]` FP32 probability tensor `0.5 * (softmax(orig) + softmax(flip_unflipped))`.
    """
    p_orig = F.softmax(logits_orig.float(), dim=1)
    p_flip = F.softmax(logits_flip_unflipped.float(), dim=1)
    return 0.5 * (p_orig + p_flip)


def combine_hflip_tta_logits(
    logits_orig: torch.Tensor,
    logits_flip_unflipped: torch.Tensor,
    *,
    eps: float = 1e-30,
) -> torch.Tensor:
    """Convert H-flip TTA averaged probabilities into background-anchored FP32 log-odds `[T, K+1, H, W]`.

    Uses `z_c = log(p_c) - log(p_0)` so channel `0` (background) is identically `0.0`,
    `softmax(z, dim=1) == p_avg`, and foreground channels `z[:, 1:]` carry exact FG-vs-BG
    log-odds compatible with both `argmax` decoding and `apply_hmm_bayes_to_multiobj_logits`.
    """
    p_avg = combine_hflip_tta_probs(logits_orig, logits_flip_unflipped).clamp_min(float(eps))
    log_p = torch.log(p_avg)
    return log_p - log_p[:, :1]


def _decode_tensor_to_slots(
    tensor_t: torch.Tensor,
    orig_hw: Tuple[int, int],
) -> np.ndarray:
    """Decode `[T, K+1, Hin, Win]` logits or probabilities to `uint8` slot indices `[T, H, W]`."""
    orig_h, orig_w = int(orig_hw[0]), int(orig_hw[1])
    t_len = int(tensor_t.shape[0])
    if t_len == 0:
        return np.zeros((0, orig_h, orig_w), dtype=np.uint8)
    if (tensor_t.shape[-2], tensor_t.shape[-1]) != (orig_h, orig_w):
        # Upsample frame-by-frame in FP32 to cap peak VRAM on long high-res MOSE clips
        pred_slots_list = []
        for t_i in range(t_len):
            up = F.interpolate(
                tensor_t[t_i : t_i + 1].float(),
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )
            pred_slots_list.append(up.argmax(dim=1)[0].to(dtype=torch.uint8).cpu().numpy())
        return np.stack(pred_slots_list, axis=0)
    return tensor_t.float().argmax(dim=1).to(dtype=torch.uint8).cpu().numpy()


def parse_eval_tta_scales(
    spec: Optional[str | float | int | Sequence[float]],
) -> Tuple[float, ...]:
    """Parse opt-in multi-scale TTA spec (e.g. `'1.0'`, `'1.0,1.15'`, `(1.0, 1.15)`) into validated floats."""
    if spec is None:
        return (1.0,)
    if isinstance(spec, bool):
        raise ValueError(f"eval_tta_scales cannot be a bool, got {spec!r}")
    if isinstance(spec, str):
        text = spec.strip()
        if not text:
            return (1.0,)
        tokens = [tok.strip() for tok in text.split(",")]
        if any(not tok for tok in tokens):
            raise ValueError(f"Empty scale token in eval_tta_scales={spec!r}")
        raw_scales = [float(tok) for tok in tokens]
    elif isinstance(spec, (int, float)):
        raw_scales = [float(spec)]
    elif isinstance(spec, Sequence):
        raw_scales = [float(x) for x in spec]
    else:
        raise TypeError(f"Unsupported eval_tta_scales type: {type(spec).__name__}")

    if not raw_scales:
        raise ValueError("eval_tta_scales must contain at least one scale")

    out: List[float] = []
    for s in raw_scales:
        if not math.isfinite(s) or not (0.1 < s <= 2.5):
            raise ValueError(
                f"Each eval_tta_scales entry must be finite in (0.1, 2.5], got {s} in {spec!r}"
            )
        if any(abs(s - prev) < 1e-6 for prev in out):
            raise ValueError(f"Duplicate scale {s} in eval_tta_scales={spec!r}")
        out.append(float(s))
    return tuple(out)


def _is_multiscale_tta(scales: Sequence[float]) -> bool:
    return not (len(scales) == 1 and abs(float(scales[0]) - 1.0) < 1e-6)


def _extract_learned_occ_logits(
    model: nn.Module,
    t_len: int,
    k: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Read detached FP32 `[T, K]` visibility logits from Wave-17 `model._last_predict_occ` if present."""
    raw = getattr(model, "_last_predict_occ", None)
    if raw is None or not isinstance(raw, torch.Tensor):
        return None
    if raw.ndim == 3 and raw.shape[0] == 1 and tuple(raw.shape[1:]) == (t_len, k):
        occ = raw[0].detach().float()
    elif raw.ndim == 2 and tuple(raw.shape) == (t_len, k):
        occ = raw.detach().float()
    else:
        return None
    if not torch.isfinite(occ).all():
        return None
    return occ.to(device=device, dtype=torch.float32)


def _resize_video_for_tta_scale(
    frames: torch.Tensor,
    prompt_masks: torch.Tensor,
    scale: float,
    align_multiple: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scale `[B, T, 3, H, W]` frames and `[B, T, K, H, W]` prompts to a stride-16-aligned TTA resolution.

    Preserves tiny objects under downscaling via centroid rescue whenever a non-empty
    prompt slice collapses to zero pixels after nearest-neighbor resizing.
    """
    sc = float(scale)
    if abs(sc - 1.0) < 1e-6:
        return frames, prompt_masks
    b, t_len, c, hin, win = frames.shape
    k = int(prompt_masks.shape[2])
    align = max(int(align_multiple), 1)
    sh = max(32, int(round(hin * sc / float(align))) * align)
    sw = max(32, int(round(win * sc / float(align))) * align)
    if (sh, sw) == (hin, win):
        return frames, prompt_masks

    f_rs = (
        F.interpolate(
            frames.reshape(b * t_len, c, hin, win).float(),
            size=(sh, sw),
            mode="bilinear",
            align_corners=False,
        )
        .to(dtype=frames.dtype)
        .reshape(b, t_len, c, sh, sw)
        .contiguous()
    )
    pm_f = prompt_masks.float()
    pm_rs = (
        F.interpolate(
            pm_f.reshape(b * t_len, k, hin, win),
            size=(sh, sw),
            mode="nearest",
        ).reshape(b, t_len, k, sh, sw)
        >= 0.5
    ).to(dtype=prompt_masks.dtype)

    orig_has = pm_f.sum(dim=(-2, -1)) > 0.5
    new_empty = pm_rs.float().sum(dim=(-2, -1)) < 0.5
    collapsed = orig_has & new_empty
    if collapsed.any():
        for idx in collapsed.nonzero(as_tuple=False).tolist():
            bi, ti, ki = int(idx[0]), int(idx[1]), int(idx[2])
            ys, xs = torch.nonzero(pm_f[bi, ti, ki] > 0.5, as_tuple=True)
            if ys.numel() == 0:
                continue
            ry = int(round((ys.float().mean().item() + 0.5) * (sh / float(hin)) - 0.5))
            rx = int(round((xs.float().mean().item() + 0.5) * (sw / float(win)) - 0.5))
            ry = max(0, min(sh - 1, ry))
            rx = max(0, min(sw - 1, rx))
            pm_rs[bi, ti, ki, ry, rx] = 1

    return f_rs, pm_rs.contiguous()


def decode_hflip_tta_streaming(
    logits_orig_cpu: torch.Tensor,
    logits_flip_raw_cpu: torch.Tensor,
    orig_hw: Tuple[int, int],
    device: torch.device,
    *,
    eval_hmm_bayes: bool = False,
    occ_logits_tk: Optional[torch.Tensor] = None,
    object_first_frames: Optional[Sequence[int]] = None,
    hmm_stay_prob: float = 0.80,
    hmm_gamma: float = 0.50,
    hmm_thresh: float = 0.50,
    hmm_presence_topk: int = 16,
    hmm_mode: str = "offline",
    frames_t3hw: Optional[torch.Tensor] = None,
    chunk_t: int = 8,
    already_unflipped: bool = False,
) -> np.ndarray:
    """Memory-bounded streaming H-flip TTA combiner & decoder (`<= 128 MiB` working VRAM).

    Aligns decoding order with raw single-pass evaluation (`128M-P1-09` fix): unflip and
    bilinearly resize logits to `orig_hw` FIRST, then softmax and average probabilities
    (matching `decode_multiscale_tta_streaming` bit-for-bit!).
    """
    if logits_orig_cpu.ndim != 4 or logits_flip_raw_cpu.shape != logits_orig_cpu.shape:
        raise ValueError(
            f"Expected matching 4D [T, K+1, H, W] tensors, got {tuple(logits_orig_cpu.shape)} "
            f"and {tuple(logits_flip_raw_cpu.shape)}"
        )
    return decode_multiscale_tta_streaming(
        pass_logits_cpu=[logits_orig_cpu, logits_flip_raw_cpu],
        pass_is_flipped=[False, not bool(already_unflipped)],
        orig_hw=orig_hw,
        device=device,
        pass_weights=[0.5, 0.5],
        eval_hmm_bayes=eval_hmm_bayes,
        occ_logits_tk=occ_logits_tk,
        object_first_frames=object_first_frames,
        hmm_stay_prob=hmm_stay_prob,
        hmm_gamma=hmm_gamma,
        hmm_thresh=hmm_thresh,
        hmm_presence_topk=hmm_presence_topk,
        hmm_mode=hmm_mode,
        frames_t3hw=frames_t3hw,
        chunk_t=chunk_t,
    )


def decode_multiscale_tta_streaming(
    pass_logits_cpu: Sequence[torch.Tensor],
    pass_is_flipped: Sequence[bool],
    orig_hw: Tuple[int, int],
    device: torch.device,
    *,
    pass_weights: Optional[Sequence[float]] = None,
    eval_hmm_bayes: bool = False,
    occ_logits_tk: Optional[torch.Tensor] = None,
    object_first_frames: Optional[Sequence[int]] = None,
    hmm_stay_prob: float = 0.80,
    hmm_gamma: float = 0.50,
    hmm_thresh: float = 0.50,
    hmm_presence_topk: int = 16,
    hmm_mode: str = "offline",
    frames_t3hw: Optional[torch.Tensor] = None,
    chunk_t: int = 4,
    eps: float = 1e-30,
) -> np.ndarray:
    """OOM-proof multi-scale / ensemble (+ optional H-flip) streaming probability combiner & decoder.

    Aligns decoding order with raw single-pass evaluation (`128M-P1-09` fix): combines
    an arbitrary list of CPU-offloaded passes `[T, K+1, H_i, W_i]` via chunked
    unflip -> bilinear resize logits to `orig_hw` -> FP32 softmax -> weighted probability
    average, strictly capping GPU working VRAM to `<= ~128 MiB` per chunk. Guarantee:
    a duplicate-model ensemble `[z, z]` matches single-pass raw `_decode_tensor_to_slots(z)`
    bit-for-bit (`0` pixel differences).
    """
    n_passes = len(pass_logits_cpu)
    if n_passes == 0:
        raise ValueError("pass_logits_cpu must contain at least one pass")
    if len(pass_is_flipped) != n_passes:
        raise ValueError(
            f"pass_is_flipped length ({len(pass_is_flipped)}) != pass_logits_cpu length ({n_passes})"
        )
    ref_shape = pass_logits_cpu[0].shape
    if pass_logits_cpu[0].ndim != 4 or ref_shape[1] < 1:
        raise ValueError(f"Expected 4D [T, K+1, H, W] logits, got shape={tuple(ref_shape)}")
    t_len, kp1 = int(ref_shape[0]), int(ref_shape[1])
    k = kp1 - 1
    for i, tensor in enumerate(pass_logits_cpu):
        if tensor.ndim != 4 or int(tensor.shape[0]) != t_len or int(tensor.shape[1]) != kp1:
            raise ValueError(
                f"Pass {i} shape {tuple(tensor.shape)} incompatible with [T={t_len}, K+1={kp1}, H, W]"
            )

    if pass_weights is None:
        weights = [1.0 / float(n_passes)] * n_passes
    else:
        if len(pass_weights) != n_passes:
            raise ValueError(
                f"pass_weights length ({len(pass_weights)}) != pass_logits_cpu length ({n_passes})"
            )
        raw_w = [float(w) for w in pass_weights]
        if any((not math.isfinite(w)) or w <= 0.0 for w in raw_w):
            raise ValueError(f"pass_weights must all be finite and > 0, got {pass_weights}")
        w_sum = sum(raw_w)
        weights = [w / w_sum for w in raw_w]

    orig_h, orig_w = int(orig_hw[0]), int(orig_hw[1])
    if t_len == 0:
        return np.zeros((0, orig_h, orig_w), dtype=np.uint8)

    bytes_per_frame = max(kp1 * orig_h * orig_w * 4, 1)
    max_chunk_bytes = 128 * 1024 * 1024
    step_t = max(1, min(max(int(chunk_t), 1), max_chunk_bytes // bytes_per_frame))
    eps_f = float(eps)

    def _combine_chunk_probs(t0: int, t1: int) -> torch.Tensor:
        p_acc: Optional[torch.Tensor] = None
        for logits_cpu, is_flip, w_i in zip(pass_logits_cpu, pass_is_flipped, weights):
            z = logits_cpu[t0:t1].to(device=device).float()
            if is_flip:
                z = torch.flip(z, dims=(-1,))
            # Resize logits to native resolution BEFORE softmax (128M-P1-09 fix)
            if (int(z.shape[-2]), int(z.shape[-1])) != (orig_h, orig_w):
                z = F.interpolate(
                    z, size=(orig_h, orig_w), mode="bilinear", align_corners=False
                )
            p = F.softmax(z, dim=1)
            del z
            if p_acc is None:
                p_acc = p * w_i
            else:
                p_acc.add_(p, alpha=w_i)
            del p
        assert p_acc is not None
        return p_acc

    mode = _normalize_hmm_mode(hmm_mode)
    # `W25-DISTILL-3` fix: scale `presence_topk` proportionally to `(orig_area / ref_area)` so
    # upsampled streaming HMM gating sees the exact same physical area fraction as single-pass `in_hw`.
    ref_area = max(int(ref_shape[2]) * int(ref_shape[3]), 1)
    orig_area = max(orig_h * orig_w, 1)
    eff_presence_topk = max(
        1,
        min(orig_area, int(round(float(hmm_presence_topk) * (float(orig_area) / float(ref_area))))),
    )
    p_hmm_tk: Optional[torch.Tensor] = None
    u_adj: Optional[torch.Tensor] = None
    gate_starts: List[int] = []
    g_val = float(hmm_gamma)
    logit_thresh = 0.0
    if eval_hmm_bayes:
        if not math.isfinite(g_val) or g_val < 0.0:
            raise ValueError(f"hmm_gamma must be finite and >= 0.0, got {hmm_gamma}")
        th_val = float(hmm_thresh)
        if not (0.0 < th_val < 1.0):
            raise ValueError(f"hmm_thresh must be in (0, 1), got {hmm_thresh}")
        sp_val = float(hmm_stay_prob)
        if not (0.0 < sp_val < 1.0):
            raise ValueError(f"hmm_stay_prob must be in (0, 1), got {hmm_stay_prob}")
        if object_first_frames is not None and len(object_first_frames) != k:
            raise ValueError(
                f"object_first_frames length ({len(object_first_frames)}) != num_objects ({k})"
            )
        logit_thresh = math.log(th_val / (1.0 - th_val))
        if mode == "causal_v3b":
            if frames_t3hw is not None and t_len >= 2:
                if int(frames_t3hw.shape[0]) != t_len:
                    raise ValueError(
                        f"frames_t3hw length ({int(frames_t3hw.shape[0])}) != T ({t_len})"
                    )
                u_adj = compute_causal_adj_frame_continuity(frames_t3hw.to(device=device))
            else:
                u_adj = torch.ones((max(t_len - 1, 0),), dtype=torch.float32, device=device)

        if occ_logits_tk is not None:
            if tuple(occ_logits_tk.shape) != (t_len, k):
                raise ValueError(
                    f"occ_logits_tk must have shape {(t_len, k)}, got {tuple(occ_logits_tk.shape)}"
                )
            occ_tk = occ_logits_tk.to(device=device, dtype=torch.float32)
        else:
            occ_chunks: List[torch.Tensor] = []
            for t0 in range(0, t_len, step_t):
                t1 = min(t0 + step_t, t_len)
                p_chunk = _combine_chunk_probs(t0, t1).clamp_min(eps_f)
                log_p = torch.log(p_chunk)
                z_chunk = log_p - log_p[:, :1]
                occ_chunks.append(
                    extract_frame_presence_logits(z_chunk[:, 1:], presence_topk=eff_presence_topk)
                )
                del p_chunk, log_p, z_chunk
            occ_tk = torch.cat(occ_chunks, dim=0)
        p_hmm_tk = torch.zeros((t_len, k), dtype=torch.float32, device=device)
        for slot_idx in range(k):
            t0_s = (
                0
                if object_first_frames is None
                else max(0, min(int(object_first_frames[slot_idx]), t_len))
            )
            gate_starts.append(t0_s + 1)  # preserve_first_frame=True
            if t0_s >= t_len:
                continue
            if mode == "causal_v3b":
                assert u_adj is not None
                u_span = u_adj[t0_s : t_len - 1] if (t_len - t0_s) >= 2 else u_adj[:0]
                p_k = hmm_filter_occ_posterior_v3b(
                    occ_tk[t0_s:, slot_idx],
                    adj_continuity=u_span,
                    from_logits=True,
                    pin_t0_visible=True,
                )
            else:
                p_k = hmm_smooth_occ_posterior(
                    occ_tk[t0_s:, slot_idx],
                    stay_prob=sp_val,
                    from_logits=True,
                    pin_t0_visible=True,
                    causal=(mode == "causal"),
                )
            p_hmm_tk[t0_s:, slot_idx] = p_k

    slot_chunks: List[np.ndarray] = []
    for t0 in range(0, t_len, step_t):
        t1 = min(t0 + step_t, t_len)
        p_chunk = _combine_chunk_probs(t0, t1)
        if eval_hmm_bayes and p_hmm_tk is not None:
            log_p = torch.log(p_chunk.clamp_min(eps_f))
            z_chunk = log_p - log_p[:, :1]
            del p_chunk, log_p
            for slot_idx in range(k):
                gs = gate_starts[slot_idx]
                rel_start = max(0, gs - t0)
                if rel_start >= (t1 - t0):
                    continue
                abs_start = t0 + rel_start
                p_sub = p_hmm_tk[abs_start:t1, slot_idx]
                u_sub: Optional[torch.Tensor] = None
                if mode == "causal_v3b":
                    assert u_adj is not None
                    if abs_start == 0:
                        u_sub = torch.cat(
                            [torch.ones((1,), dtype=torch.float32, device=device), u_adj[: max(t1 - 1, 0)]],
                            dim=0,
                        )
                    else:
                        u_sub = u_adj[abs_start - 1 : t1 - 1]
                z_gated = _apply_hmm_gating_to_slot_logits(
                    z_chunk[rel_start:, slot_idx + 1],
                    p_sub,
                    hmm_mode=mode,
                    gamma=g_val,
                    logit_thresh=logit_thresh,
                    u_sub=u_sub,
                    presence_topk=eff_presence_topk,
                )
                z_chunk[rel_start:, slot_idx + 1] = z_gated
            slot_chunks.append(z_chunk.argmax(dim=1).to(dtype=torch.uint8).cpu().numpy())
            del z_chunk
        else:
            slot_chunks.append(p_chunk.argmax(dim=1).to(dtype=torch.uint8).cpu().numpy())
            del p_chunk

    return np.concatenate(slot_chunks, axis=0)


# =============================================================================
# Opt-in Wave-25 Zero-Train-Cost Causal Pass-1-Tracked ROI-Zoom-v3 (0 < a0 < 1%)
# =============================================================================


@dataclass(frozen=True)
class ROIZoomV3Config:
    """Hyperparameters for strictly-causal 3-tier tiny-object `ROI-Zoom-v3` (`B4.3`)."""

    # 3-Tier tiny-object trigger (based strictly on first-appearance prompt area fraction a0)
    area_thresh: float = 0.0100
    ultra_area_thresh: float = 0.0020
    tiny_area_thresh: float = 0.0050
    crop_size_ultra: int = 192
    crop_size_tiny: int = 256
    crop_size_medium: int = 320
    alpha_ultra: float = 0.85
    alpha_tiny: float = 0.85
    alpha_medium: float = 0.70
    max_crop_size: int = 384
    max_zoom_infer_side: int = 512

    # Strictly-causal Pass-1 sequential box tracker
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
    enable_guard4_hflip: bool = True
    guard4_iou_thresh: float = 0.20
    guard4_damp_scale: float = 0.50
    enable_guard5_center: bool = True
    guard5_center_frac: float = 0.70
    guard5_min_center_fg_frac: float = 0.50


@dataclass(frozen=True)
class CausalROISlotTube:
    """Strictly-causal Pass-1-tracked ROI trajectory for one tiny object slot `k`."""

    slot_idx: int
    first_frame: int
    area_frac: float
    base_s: int
    blend_alpha: float
    boxes: Tuple[Tuple[int, int, int, int], ...]
    snapped: Tuple[bool, ...]
    snap_centers: Tuple[Optional[Tuple[float, float]], ...]
    states: Tuple[str, ...]
    is_static: bool


def _roi_ceil_mult16(val: float, *, min_val: int = 16, max_val: Optional[int] = None) -> int:
    s = max(int(min_val), int(math.ceil(float(val) / 16.0) * 16))
    if max_val is not None:
        s = min(s, int(max_val))
    return max(1, int(s))


def _roi_clamped_square_box(
    cy: float, cx: float, side: int, h: int, w: int
) -> Tuple[int, int, int, int]:
    s = max(1, min(int(side), int(h), int(w)))
    y0 = int(round(float(cy) - 0.5 * float(s)))
    x0 = int(round(float(cx) - 0.5 * float(s)))
    y0 = max(0, min(int(h) - s, y0))
    x0 = max(0, min(int(w) - s, x0))
    return (y0, y0 + s, x0, x0 + s)


def _roi_select_tier(
    area_frac: float, cfg: ROIZoomV3Config, *, min_hw: int
) -> Tuple[int, float, int]:
    """Select `(base_s, blend_alpha, eff_max_s)` strictly from first-appearance `area_frac`."""
    af = float(area_frac)
    if af < float(cfg.ultra_area_thresh):
        raw_s, alpha = int(cfg.crop_size_ultra), float(cfg.alpha_ultra)
    elif af < float(cfg.tiny_area_thresh):
        raw_s, alpha = int(cfg.crop_size_tiny), float(cfg.alpha_tiny)
    else:
        raw_s, alpha = int(cfg.crop_size_medium), float(cfg.alpha_medium)
    scale = min(1.0, float(min_hw) / 512.0)
    base_s = _roi_ceil_mult16(float(raw_s) * scale, min_val=16, max_val=min_hw)
    base_s = min(base_s, min_hw)
    eff_max_s = _roi_ceil_mult16(float(cfg.max_crop_size) * scale, min_val=base_s, max_val=min_hw)
    eff_max_s = max(base_s, min(eff_max_s, min_hw))
    return max(1, base_s), alpha, max(base_s, eff_max_s)


def _roi_soft_peak_centroid_and_bbox(
    logits_hw: torch.Tensor,
    *,
    peak_topk: int = 16,
) -> Tuple[float, float, float, int, int]:
    """Plateau-safe soft peak centroid `(peak_t, cy_t, cx_t, bh_t, bw_t)` strictly from 1 frame."""
    h, w = int(logits_hw.shape[-2]), int(logits_hw.shape[-1])
    z_f = logits_hw.float()
    p_hw = torch.sigmoid(z_f)
    z_flat = z_f.reshape(-1)
    k = max(1, min(int(peak_topk), int(z_flat.numel())))
    top_z, top_idx = torch.topk(z_flat, k=k, dim=0, largest=True, sorted=True)
    z_max = float(top_z[0].item())
    peak_t = float(torch.sigmoid(top_z[0]).item())

    is_plateau = k > 1 and (z_max - float(top_z[-1].item())) < 1e-3
    if is_plateau:
        py, px = torch.where(z_f >= (z_max - 1e-3))
        if py.numel() > 0:
            cy_t = float(py.float().mean().item())
            cx_t = float(px.float().mean().item())
        else:
            cy_t = float((top_idx[0] // w).item())
            cx_t = float((top_idx[0] % w).item())
        support_y, support_x = py, px
    else:
        top_p = torch.sigmoid(top_z)
        keep = (top_z >= (z_max - 1.5)) & (top_p >= (0.5 * peak_t))
        keep[0] = True
        kept_p = top_p[keep]
        kept_idx = top_idx[keep]
        support_y = kept_idx // w
        support_x = kept_idx % w
        w_sum = float(kept_p.sum().item())
        if w_sum > 1e-8:
            cy_t = float((kept_p * support_y.float()).sum().item() / w_sum)
            cx_t = float((kept_p * support_x.float()).sum().item() / w_sum)
        else:
            cy_t = float(support_y[0].item())
            cx_t = float(support_x[0].item())

    ys, xs = torch.where(p_hw >= 0.5)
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


def _make_cosine_feather_2d(
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    h: int,
    w: int,
    feather_px: int,
    device: torch.device,
) -> torch.Tensor:
    """Cosine-feathered 2D paste mask `[y1-y0, x1-x0]` (feathers interior crop edges only)."""
    sh = max(1, int(y1) - int(y0))
    sw = max(1, int(x1) - int(x0))
    wy = torch.ones((sh,), dtype=torch.float32, device=device)
    wx = torch.ones((sw,), dtype=torch.float32, device=device)
    fp = max(0, int(feather_px))
    if fp > 0:
        fy = min(fp, sh // 2)
        if fy > 0:
            ramp_y = 0.5 * (
                1.0
                - torch.cos(
                    math.pi
                    * (torch.arange(fy, dtype=torch.float32, device=device) + 0.5)
                    / float(fy)
                )
            )
            if y0 > 0:
                wy[:fy] = torch.minimum(wy[:fy], ramp_y)
            if y1 < h:
                wy[sh - fy :] = torch.minimum(wy[sh - fy :], torch.flip(ramp_y, dims=(0,)))
        fx = min(fp, sw // 2)
        if fx > 0:
            ramp_x = 0.5 * (
                1.0
                - torch.cos(
                    math.pi
                    * (torch.arange(fx, dtype=torch.float32, device=device) + 0.5)
                    / float(fx)
                )
            )
            if x0 > 0:
                wx[:fx] = torch.minimum(wx[:fx], ramp_x)
            if x1 < w:
                wx[sw - fx :] = torch.minimum(wx[sw - fx :], torch.flip(ramp_x, dims=(0,)))
    return wy[:, None] * wx[None, :]


def _upsample_prompt_mask_unbiased(
    pm_crop_11hw: torch.Tensor,
    target_hw: Tuple[int, int],
) -> torch.Tensor:
    """Unbiased binary prompt upsampling (`bilinear >= 0.5` + nearest rescue on 1-px masks)."""
    pm_f = pm_crop_11hw.float()
    up = F.interpolate(pm_f, size=target_hw, mode="bilinear", align_corners=False) >= 0.5
    if float(pm_f.sum().item()) > 0.5 and float(up.float().sum().item()) < 0.5:
        up = F.interpolate(pm_f, size=target_hw, mode="nearest") >= 0.5
    return up.to(dtype=pm_crop_11hw.dtype)


def _roi_guard5_center_slice(
    box: Tuple[int, int, int, int],
    snap_center: Optional[Tuple[float, float]],
    *,
    center_frac: float,
) -> Tuple[int, int, int, int]:
    """Central `center_frac` (`70%`) slice inside `box`, centered on `snap_center` when edge-clamped."""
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
def build_causal_roi_zoom_tubes(
    prompt_masks_tkhw: torch.Tensor,
    has_prompt_tk: torch.Tensor,
    base_logits_tkp1hw: torch.Tensor,
    base_occ_tk: Optional[torch.Tensor] = None,
    *,
    object_first_frames: Optional[Sequence[int]] = None,
    cfg: Optional[ROIZoomV3Config] = None,
) -> List[CausalROISlotTube]:
    """Build strictly-causal `ROI-Zoom-v3` box trajectories for tiny (`0 < a0 < 1.0%`) objects.

    Causality guarantee:
      - Trigger and `box[t0]` depend ONLY on object `k`'s first prompt mask at `t0`.
      - Each `box[t]` (`t > t0`) depends ONLY on `box[t-1]`, `base_logits[t]`, and `base_occ[t]`.
      - Exact `0.0` future-frame lookahead!
    """
    c = cfg if cfg is not None else ROIZoomV3Config()
    t_len, kp1, h, w = base_logits_tkp1hw.shape
    k = kp1 - 1
    if t_len < 2 or k <= 0:
        return []
    min_hw = min(int(h), int(w))
    hw_area = float(max(1, int(h) * int(w)))
    tubes: List[CausalROISlotTube] = []

    for slot_idx in range(k):
        if object_first_frames is not None:
            t0 = max(0, min(int(object_first_frames[slot_idx]), t_len))
        else:
            hp_idx = has_prompt_tk[:, slot_idx].nonzero(as_tuple=False).flatten()
            t0 = int(hp_idx[0].item()) if hp_idx.numel() > 0 else 0
        if t0 >= t_len - 1:
            continue
        p0 = prompt_masks_tkhw[t0, slot_idx] > 0.5
        ys0, xs0 = torch.where(p0)
        area_px = int(ys0.numel())
        if area_px < 1:
            continue
        area_frac = float(area_px) / hw_area
        if area_frac >= float(c.area_thresh):
            continue

        by0, by1 = int(ys0.min().item()), int(ys0.max().item())
        bx0, bx1 = int(xs0.min().item()), int(xs0.max().item())
        cy0 = 0.5 * float(by0 + by1)
        cx0 = 0.5 * float(bx0 + bx1)
        bh0 = by1 - by0 + 1
        bw0 = bx1 - bx0 + 1

        base_s, alpha_k, eff_max_s = _roi_select_tier(area_frac, c, min_hw=min_hw)
        # `W25-CARBON-D2` / `W25-DISTILL-4` fix: skip unzoomable elongated or disconnected split
        # prompts whose bounding box exceeds `eff_max_s` or whose `box0` would clip any prompt pixel.
        if max(bh0, bw0) > eff_max_s:
            continue
        s0 = _roi_ceil_mult16(max(float(base_s), 2.0 * float(max(bh0, bw0))), min_val=base_s, max_val=eff_max_s)
        box0 = _roi_clamped_square_box(cy0, cx0, s0, h, w)
        if int(p0[box0[0] : box0[1], box0[2] : box0[3]].sum().item()) < area_px:
            continue

        boxes: List[Tuple[int, int, int, int]] = [box0]
        snapped: List[bool] = [False]
        snap_centers: List[Optional[Tuple[float, float]]] = [None]
        states: List[str] = ["prompt_t0"]

        prev_box = box0
        for t in range(t0 + 1, t_len):
            py0, py1, px0, px1 = prev_box
            prev_s = py1 - py0
            prev_cy = 0.5 * float(py0 + py1)
            prev_cx = 0.5 * float(px0 + px1)

            occ_t = (
                float(torch.sigmoid(base_occ_tk[t, slot_idx].float()).item())
                if base_occ_tk is not None
                else 1.0
            )
            if occ_t < float(c.snap_occ_thresh):
                exp_s = _roi_ceil_mult16(
                    float(c.occluded_expand_mult) * float(prev_s),
                    min_val=base_s,
                    max_val=eff_max_s,
                )
                box_t = _roi_clamped_square_box(prev_cy, prev_cx, exp_s, h, w)
                boxes.append(box_t)
                snapped.append(False)
                snap_centers.append(None)
                states.append("occluded_expand")
                prev_box = box_t
                continue

            base_fg_t = base_logits_tkp1hw[t, slot_idx + 1].float() - base_logits_tkp1hw[t, 0].float()
            peak_t, cy_t, cx_t, bh_t, bw_t = _roi_soft_peak_centroid_and_bbox(
                base_fg_t, peak_topk=c.peak_topk
            )
            dist_t = max(abs(cy_t - prev_cy), abs(cx_t - prev_cx))
            visible_p1 = peak_t >= float(c.snap_peak_thresh)
            if visible_p1 and dist_t > (float(c.snap_hysteresis_frac) * float(base_s)):
                raw_s = max(float(base_s), float(c.snap_size_mult) * float(max(bh_t, bw_t)))
                s_t = _roi_ceil_mult16(raw_s, min_val=base_s, max_val=eff_max_s)
                box_t = _roi_clamped_square_box(cy_t, cx_t, s_t, h, w)
                did_snap = box_t != prev_box
                boxes.append(box_t)
                snapped.append(did_snap)
                snap_centers.append((cy_t, cx_t) if did_snap else None)
                states.append("snapped" if did_snap else "steady_clamped")
                prev_box = box_t
            elif visible_p1:
                boxes.append(prev_box)
                snapped.append(False)
                snap_centers.append(None)
                states.append("steady")
            else:
                exp_s = _roi_ceil_mult16(
                    float(c.occluded_expand_mult) * float(prev_s),
                    min_val=base_s,
                    max_val=eff_max_s,
                )
                box_t = _roi_clamped_square_box(prev_cy, prev_cx, exp_s, h, w)
                boxes.append(box_t)
                snapped.append(False)
                snap_centers.append(None)
                states.append("occluded_expand")
                prev_box = box_t

        boxes_tup = tuple(boxes)
        tubes.append(
            CausalROISlotTube(
                slot_idx=slot_idx,
                first_frame=t0,
                area_frac=area_frac,
                base_s=base_s,
                blend_alpha=alpha_k,
                boxes=boxes_tup,
                snapped=tuple(snapped),
                snap_centers=tuple(snap_centers),
                states=tuple(states),
                is_static=all(bx == box0 for bx in boxes_tup),
            )
        )
    return tubes


@torch.inference_mode()
def apply_causal_roi_zoom_v3_to_video(
    model: nn.Module,
    frames_1t3hw: torch.Tensor,
    prompt_masks_1tkhw: torch.Tensor,
    has_prompt_1tk: torch.Tensor,
    base_logits_tkp1hw: torch.Tensor,
    base_occ_tk: Optional[torch.Tensor] = None,
    *,
    base_logits_flip_raw: Optional[torch.Tensor] = None,
    object_first_frames: Optional[Sequence[int]] = None,
    window_size: int = 8,
    device: Optional[torch.device] = None,
    amp_dtype: Optional[torch.dtype] = None,
    use_amp: bool = False,
    tta_hflip: bool = False,
    cfg: Optional[ROIZoomV3Config] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, int]]:
    """Run strictly-causal 3-tier tiny-object `ROI-Zoom-v3` with 5-Gate `ROI-Guard-v3` on one video.

    Never mutates input tensors. Returns `(out_logits, out_logits_flip_raw, out_occ, stats)`.
    When no object qualifies (`0 < a0 < area_thresh`), returns inputs unchanged with `0` extra
    model forwards.
    """
    c = cfg if cfg is not None else ROIZoomV3Config()
    stats: Dict[str, int] = {
        "active_slots": 0,
        "pasted_frames": 0,
        "guard1_rejects": 0,
        "guard2_rejects": 0,
        "guard3_rejects": 0,
        "guard4_damped_frames": 0,
        "guard5_rejects": 0,
    }
    t_len, kp1, h, w = base_logits_tkp1hw.shape
    if t_len < 2 or kp1 <= 1:
        return base_logits_tkp1hw, base_logits_flip_raw, base_occ_tk, stats

    dev = device if device is not None else frames_1t3hw.device
    frames_t = frames_1t3hw[0]
    prompts_t = prompt_masks_1tkhw[0]
    hp_t = has_prompt_1tk[0]

    # Track boxes from H-flip averaged base logits when flip view is provided, still strictly causal
    if base_logits_flip_raw is not None:
        track_logits = 0.5 * (
            base_logits_tkp1hw.float() + torch.flip(base_logits_flip_raw.float(), dims=(-1,))
        )
    else:
        track_logits = base_logits_tkp1hw

    tubes = build_causal_roi_zoom_tubes(
        prompts_t,
        hp_t,
        track_logits,
        base_occ_tk=base_occ_tk,
        object_first_frames=object_first_frames,
        cfg=c,
    )
    if not tubes:
        return base_logits_tkp1hw, base_logits_flip_raw, base_occ_tk, stats

    stats["active_slots"] = len(tubes)
    out_logits = base_logits_tkp1hw.clone()
    out_logits_flip = base_logits_flip_raw.clone() if base_logits_flip_raw is not None else None
    out_occ = base_occ_tk.clone() if base_occ_tk is not None else None

    min_hw = min(int(h), int(w))
    zoom_side = _roi_ceil_mult16(
        float(min_hw), min_val=32, max_val=min(int(c.max_zoom_infer_side), max(int(h), int(w)))
    )
    zoom_hw = (zoom_side, zoom_side)
    clear_fn = getattr(model, "clear_static_filter_cache", None)

    for tb in tubes:
        slot_idx = tb.slot_idx
        t0 = tb.first_frame
        sub_t = t_len - t0

        # Build cropped & upsampled [1, sub_t, 3, zh, zw] tube + [1, sub_t, 1, zh, zw] prompts
        fr_list: List[torch.Tensor] = []
        pm_list: List[torch.Tensor] = []
        hp_sub = hp_t[t0:, slot_idx].to(device=dev, dtype=torch.bool).view(1, sub_t, 1).clone()
        hp_sub[0, 0, 0] = True
        for rel_t in range(sub_t):
            abs_t = t0 + rel_t
            y0, y1, x0, x1 = tb.boxes[rel_t]
            fr_c = F.interpolate(
                frames_t[abs_t : abs_t + 1, :, y0:y1, x0:x1].to(device=dev).float(),
                size=zoom_hw,
                mode="bilinear",
                align_corners=False,
            ).to(dtype=frames_t.dtype)
            fr_list.append(fr_c[0])
            if bool(hp_sub[0, rel_t, 0].item()):
                pm_c = _upsample_prompt_mask_unbiased(
                    prompts_t[abs_t : abs_t + 1, slot_idx : slot_idx + 1, y0:y1, x0:x1].to(device=dev),
                    zoom_hw,
                )
                pm_list.append(pm_c[0])
            else:
                pm_list.append(torch.zeros((1, zoom_hw[0], zoom_hw[1]), dtype=prompts_t.dtype, device=dev))

        tube_frames = torch.stack(fr_list, dim=0).unsqueeze(0).contiguous()
        tube_prompts = torch.stack(pm_list, dim=0).unsqueeze(0).contiguous()
        tube_valid = torch.ones((1, 1), dtype=torch.bool, device=dev)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            roi_z1_raw = model.predict_video(
                frames=tube_frames,
                prompt_masks=tube_prompts,
                has_prompt=hp_sub,
                valid_objects=tube_valid,
                window_size=window_size,
            )[0].detach().float()  # [sub_t, 2, zh, zw]
        roi_occ1 = (
            _extract_learned_occ_logits(model, sub_t, 1, dev)
            if out_occ is not None
            else None
        )
        roi_fg1 = roi_z1_raw[:, 1] - roi_z1_raw[:, 0]  # [sub_t, zh, zw]
        roi_fg2_unflip: Optional[torch.Tensor] = None
        roi_occ_comb = roi_occ1

        if tta_hflip:
            tube_frames_f = torch.flip(tube_frames, dims=(-1,)).contiguous()
            tube_prompts_f = torch.flip(tube_prompts, dims=(-1,)).contiguous()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                roi_z2_raw = model.predict_video(
                    frames=tube_frames_f,
                    prompt_masks=tube_prompts_f,
                    has_prompt=hp_sub,
                    valid_objects=tube_valid,
                    window_size=window_size,
                )[0].detach().float()
            roi_occ2 = (
                _extract_learned_occ_logits(model, sub_t, 1, dev)
                if out_occ is not None
                else None
            )
            roi_z2_u = torch.flip(roi_z2_raw, dims=(-1,))
            roi_fg2_unflip = roi_z2_u[:, 1] - roi_z2_u[:, 0]
            # Clamped symmetric logit average on zoomed tube
            roi_fg_comb = 0.5 * (roi_fg1.clamp(-10.0, 10.0) + roi_fg2_unflip.clamp(-10.0, 10.0))
            if roi_occ1 is not None and roi_occ2 is not None:
                roi_occ_comb = 0.5 * (roi_occ1 + roi_occ2)
            del tube_frames_f, tube_prompts_f, roi_z2_raw, roi_z2_u
        else:
            roi_fg_comb = roi_fg1

        if callable(clear_fn):
            clear_fn()
        del tube_frames, tube_prompts, roi_z1_raw

        out_dev = out_logits.device
        for rel_t in range(1, sub_t):
            abs_t = t0 + rel_t
            box = tb.boxes[rel_t]
            y0, y1, x0, x1 = box
            sh, sw = y1 - y0, x1 - x0
            roi_crop = F.interpolate(
                roi_fg_comb[rel_t : rel_t + 1].unsqueeze(1),
                size=(sh, sw),
                mode="bilinear",
                align_corners=False,
            )[0, 0].to(device=out_dev)
            roi_bin = roi_crop > 0.0
            roi_area = float(roi_bin.sum().item())

            # Guard 1: reject crops with >35% predicted FG touching an interior crop border
            if roi_area > 0.0:
                bw_strip = min(2, sh, sw)
                bmask = torch.zeros((sh, sw), device=out_dev, dtype=torch.bool)
                if y0 > 0:
                    bmask[:bw_strip, :] = True
                if y1 < h:
                    bmask[sh - bw_strip :, :] = True
                if x0 > 0:
                    bmask[:, :bw_strip] = True
                if x1 < w:
                    bmask[:, sw - bw_strip :] = True
                if bool(bmask.any().item()):
                    if (float((roi_bin & bmask).sum().item()) / roi_area) > float(c.border_reject_frac):
                        stats["guard1_rejects"] += 1
                        continue

            # Guard 2: reject when Pass-1 confidently tracks object outside ROI box
            base_fg_full = (
                track_logits[abs_t, slot_idx + 1].float() - track_logits[abs_t, 0].float()
            ).to(device=out_dev)
            base_bin = base_fg_full > 0.0
            base_total = float(base_bin.sum().item())
            base_inside = float(base_bin[y0:y1, x0:x1].sum().item())
            if base_total >= float(c.guard2_min_base_px) and (base_inside / base_total) < float(
                c.guard2_min_inside_frac
            ):
                stats["guard2_rejects"] += 1
                continue

            # Guard 3: false-occlusion guard
            base_occ_p = (
                float(torch.sigmoid(base_occ_tk[abs_t, slot_idx].float()).item())
                if base_occ_tk is not None
                else 1.0
            )
            if (
                base_occ_p >= float(c.guard3_min_occ_prob)
                and base_inside >= float(c.guard3_min_base_inside)
                and roi_area == 0.0
            ):
                stats["guard3_rejects"] += 1
                continue

            # Guard 5: Snapped-Tube Center Consistency (>= 50% FG inside central 70%)
            if c.enable_guard5_center and tb.snapped[rel_t] and roi_area > 0.0:
                cy_lo, cy_hi, cx_lo, cx_hi = _roi_guard5_center_slice(
                    box, tb.snap_centers[rel_t], center_frac=c.guard5_center_frac
                )
                center_fg = float(roi_bin[cy_lo:cy_hi, cx_lo:cx_hi].sum().item())
                if (center_fg / roi_area) < float(c.guard5_min_center_fg_frac):
                    stats["guard5_rejects"] += 1
                    continue

            eff_alpha = float(tb.blend_alpha)

            # Guard 4: H-Flip self-consistency agreement damping (IoU < 0.20 -> 0.5x alpha)
            if c.enable_guard4_hflip and tta_hflip and roi_fg2_unflip is not None:
                m1 = roi_fg1[rel_t] > 0.0
                m2 = roi_fg2_unflip[rel_t] > 0.0
                union_v = float((m1 | m2).sum().item())
                if union_v > 0.0:
                    iou_v = float((m1 & m2).sum().item()) / union_v
                    if iou_v < float(c.guard4_iou_thresh):
                        eff_alpha *= float(c.guard4_damp_scale)
                        stats["guard4_damped_frames"] += 1

            w2d = _make_cosine_feather_2d(y0, y1, x0, x1, h, w, c.feather_px, out_dev)
            eff_w = eff_alpha * w2d

            bg_crop = out_logits[abs_t, 0, y0:y1, x0:x1].float()
            base_rel = out_logits[abs_t, slot_idx + 1, y0:y1, x0:x1].float() - bg_crop
            blended_rel = (1.0 - eff_w) * base_rel + eff_w * roi_crop
            out_logits[abs_t, slot_idx + 1, y0:y1, x0:x1] = (bg_crop + blended_rel).to(
                dtype=out_logits.dtype
            )

            if out_logits_flip is not None:
                fx0, fx1 = w - x1, w - x0
                roi_crop_f = torch.flip(roi_crop, dims=(-1,)).to(device=out_logits_flip.device)
                eff_w_f = torch.flip(eff_w, dims=(-1,)).to(device=out_logits_flip.device)
                bg_crop_f = out_logits_flip[abs_t, 0, y0:y1, fx0:fx1].float()
                base_rel_f = out_logits_flip[abs_t, slot_idx + 1, y0:y1, fx0:fx1].float() - bg_crop_f
                blended_rel_f = (1.0 - eff_w_f) * base_rel_f + eff_w_f * roi_crop_f
                out_logits_flip[abs_t, slot_idx + 1, y0:y1, fx0:fx1] = (bg_crop_f + blended_rel_f).to(
                    dtype=out_logits_flip.dtype
                )

            if out_occ is not None and roi_occ_comb is not None and base_occ_tk is not None:
                roi_occ_v = float(roi_occ_comb[rel_t, 0].item())
                w_occ = 0.5 * eff_alpha
                out_occ[abs_t, slot_idx] = (
                    (1.0 - w_occ) * base_occ_tk[abs_t, slot_idx].float() + w_occ * roi_occ_v
                ).to(dtype=out_occ.dtype)
            stats["pasted_frames"] += 1

    return out_logits, out_logits_flip, out_occ, stats


def _predict_video_maybe_pad16(
    model: nn.Module,
    *,
    frames: torch.Tensor,
    prompt_masks: torch.Tensor,
    has_prompt: torch.Tensor,
    valid_objects: torch.Tensor,
    window_size: int,
    pad16: bool = False,
) -> torch.Tensor:
    """Run `model.predict_video` with optional right/bottom mult-of-16 padding & exact crop (`M-PAD16-1`).

    When `pad16=False` (default) or `(H % 16 == 0 and W % 16 == 0)`, passes inputs directly with
    zero overhead and bit-exact legacy behavior. When `pad16=True` on non-div-16 shapes (e.g.
    `480x854` DAVIS or `480x853` MOSE), right/bottom-pads `(frames, prompt_masks)` with `0.0` to
    `(ceil(H/16)*16, ceil(W/16)*16)` so stride-16 prompt downsampling aligns 1:1 with backbone
    `PatchMerging2D`, then crops returned `[B, T, K+1, H_pad, W_pad]` logits back to `[:H, :W]`.
    """
    in_h, in_w = int(frames.shape[-2]), int(frames.shape[-1])
    pad_h = (16 - (in_h % 16)) % 16 if pad16 else 0
    pad_w = (16 - (in_w % 16)) % 16 if pad16 else 0
    if pad_h > 0 or pad_w > 0:
        f_in = F.pad(frames, (0, pad_w, 0, pad_h), mode="constant", value=0.0).contiguous()
        p_in = F.pad(prompt_masks, (0, pad_w, 0, pad_h), mode="constant", value=0.0).contiguous()
        logits = model.predict_video(
            frames=f_in,
            prompt_masks=p_in,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            window_size=window_size,
        )
        return logits[..., :in_h, :in_w]
    return model.predict_video(
        frames=frames,
        prompt_masks=prompt_masks,
        has_prompt=has_prompt,
        valid_objects=valid_objects,
        window_size=window_size,
    )


def _infer_video_items(
    model: nn.Module,
    items: Sequence[Dict[str, Any]],
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    window_size: int,
    evaluate_video_predictions,
    *,
    eval_hmm_bayes: bool = False,
    hmm_mode: str = "causal_v3b",
    hmm_stay_prob: float = 0.80,
    hmm_gamma: float = 0.50,
    hmm_presence_topk: int = 16,
    hmm_thresh: float = 0.50,
    hmm_use_learned_occ: bool = True,
    eval_tta_hflip: bool = False,
    eval_tta_scales: Optional[str | float | int | Sequence[float]] = None,
    eval_roi_zoom_v3: bool = False,
    roi_zoom_cfg: Optional[ROIZoomV3Config] = None,
    eval_pad16: bool = False,
) -> Tuple[List[Dict[str, Any]], int]:
    """Run uncompiled `model.predict_video` over a sequence of preloaded or loaded video items."""
    local_obj_results: List[Dict[str, Any]] = []
    local_frames = 0
    tta_scales = parse_eval_tta_scales(eval_tta_scales)
    is_ms_tta = _is_multiscale_tta(tta_scales)
    eff_hmm_mode = _normalize_hmm_mode(hmm_mode)
    use_amp = (device.type == "cuda") and (amp_dtype is not None)
    eager_ctx = (
        torch.compiler.set_stance("force_eager")
        if hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance")
        else nullcontext()
    )

    with eager_ctx:
        for item in items:
            object_ids: List[int] = item["object_ids"]
            k = len(object_ids)
            if k == 0:
                continue
            has_prompt = item["has_prompt"].unsqueeze(0).to(device=device, non_blocking=True)
            valid_objects = torch.ones((1, k), dtype=torch.bool, device=device)
            orig_h, orig_w = item["orig_hw"]
            clear_fn = getattr(model, "clear_static_filter_cache", None)
            first_frame_map = item.get("object_first_frame_idx", {})
            obj_first_frames = (
                [int(first_frame_map.get(oid, 0)) for oid in object_ids]
                if (eval_hmm_bayes or eval_roi_zoom_v3)
                else None
            )
            frames_for_hmm = item["frames"] if (eval_hmm_bayes and eff_hmm_mode == "causal_v3b") else None

            if is_ms_tta:
                frames_cpu = item["frames"].unsqueeze(0)
                prompts_cpu = item["prompt_masks"].unsqueeze(0)
                t_len = int(frames_cpu.shape[1])
                pass_logits_cpu: List[torch.Tensor] = []
                pass_is_flipped: List[bool] = []
                pass_occs: List[Optional[torch.Tensor]] = []
                for sc in tta_scales:
                    f_s_cpu, p_s_cpu = _resize_video_for_tta_scale(frames_cpu, prompts_cpu, sc)
                    f_s = f_s_cpu.to(device=device, non_blocking=True).contiguous()
                    p_s = p_s_cpu.to(device=device, non_blocking=True).contiguous()
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        logits_p = _predict_video_maybe_pad16(
                            model,
                            frames=f_s,
                            prompt_masks=p_s,
                            has_prompt=has_prompt,
                            valid_objects=valid_objects,
                            window_size=window_size,
                            pad16=eval_pad16,
                        )
                    logits_p_cpu = logits_p[0].detach().cpu()
                    occ_p = (
                        _extract_learned_occ_logits(model, t_len, k, torch.device("cpu"))
                        if ((eval_hmm_bayes and hmm_use_learned_occ) or eval_roi_zoom_v3)
                        else None
                    )
                    del logits_p

                    if eval_tta_hflip:
                        f_flip = torch.flip(f_s, dims=(-1,)).contiguous()
                        p_flip = torch.flip(p_s, dims=(-1,)).contiguous()
                        del f_s, p_s
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            logits_pf = _predict_video_maybe_pad16(
                                model,
                                frames=f_flip,
                                prompt_masks=p_flip,
                                has_prompt=has_prompt,
                                valid_objects=valid_objects,
                                window_size=window_size,
                                pad16=eval_pad16,
                            )
                        logits_pf_cpu = logits_pf[0].detach().cpu()
                        occ_pf = (
                            _extract_learned_occ_logits(model, t_len, k, torch.device("cpu"))
                            if ((eval_hmm_bayes and hmm_use_learned_occ) or eval_roi_zoom_v3)
                            else None
                        )
                        del logits_pf, f_flip, p_flip
                        if eval_roi_zoom_v3:
                            occ_base_s = (
                                0.5 * (occ_p + occ_pf)
                                if (occ_p is not None and occ_pf is not None)
                                else occ_p
                            )
                            logits_p_cpu, logits_pf_cpu, occ_s_ref, _ = apply_causal_roi_zoom_v3_to_video(
                                model=model,
                                frames_1t3hw=f_s_cpu,
                                prompt_masks_1tkhw=p_s_cpu,
                                has_prompt_1tk=has_prompt,
                                base_logits_tkp1hw=logits_p_cpu,
                                base_occ_tk=occ_base_s,
                                base_logits_flip_raw=logits_pf_cpu,
                                object_first_frames=obj_first_frames,
                                window_size=window_size,
                                device=device,
                                amp_dtype=amp_dtype,
                                use_amp=use_amp,
                                tta_hflip=True,
                                cfg=roi_zoom_cfg,
                            )
                            if occ_s_ref is not None:
                                occ_p = occ_s_ref
                                occ_pf = occ_s_ref
                        pass_logits_cpu.append(logits_p_cpu)
                        pass_is_flipped.append(False)
                        pass_logits_cpu.append(logits_pf_cpu)
                        pass_is_flipped.append(True)
                        if eval_hmm_bayes and hmm_use_learned_occ:
                            pass_occs.append(occ_p)
                            pass_occs.append(occ_pf)
                    else:
                        del f_s, p_s
                        if eval_roi_zoom_v3:
                            logits_p_cpu, _, occ_p, _ = apply_causal_roi_zoom_v3_to_video(
                                model=model,
                                frames_1t3hw=f_s_cpu,
                                prompt_masks_1tkhw=p_s_cpu,
                                has_prompt_1tk=has_prompt,
                                base_logits_tkp1hw=logits_p_cpu,
                                base_occ_tk=occ_p,
                                object_first_frames=obj_first_frames,
                                window_size=window_size,
                                device=device,
                                amp_dtype=amp_dtype,
                                use_amp=use_amp,
                                tta_hflip=False,
                                cfg=roi_zoom_cfg,
                            )
                        pass_logits_cpu.append(logits_p_cpu)
                        pass_is_flipped.append(False)
                        if eval_hmm_bayes and hmm_use_learned_occ:
                            pass_occs.append(occ_p)

                    del f_s_cpu, p_s_cpu
                    if callable(clear_fn):
                        clear_fn()

                del frames_cpu, prompts_cpu
                occ_avg_tk: Optional[torch.Tensor] = None
                if (
                    eval_hmm_bayes
                    and hmm_use_learned_occ
                    and pass_occs
                    and all(o is not None for o in pass_occs)
                ):
                    occ_avg_tk = torch.stack([o for o in pass_occs if o is not None], dim=0).mean(dim=0)

                pred_slots = decode_multiscale_tta_streaming(
                    pass_logits_cpu=pass_logits_cpu,
                    pass_is_flipped=pass_is_flipped,
                    orig_hw=(orig_h, orig_w),
                    device=device,
                    eval_hmm_bayes=eval_hmm_bayes,
                    occ_logits_tk=occ_avg_tk,
                    object_first_frames=obj_first_frames,
                    hmm_stay_prob=hmm_stay_prob,
                    hmm_gamma=hmm_gamma,
                    hmm_thresh=hmm_thresh,
                    hmm_presence_topk=hmm_presence_topk,
                    hmm_mode=eff_hmm_mode,
                    frames_t3hw=frames_for_hmm,
                )
                del pass_logits_cpu, pass_occs
            else:
                frames = item["frames"].unsqueeze(0).to(device=device, non_blocking=True).contiguous()
                prompt_masks = (
                    item["prompt_masks"].unsqueeze(0).to(device=device, non_blocking=True).contiguous()
                )
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = _predict_video_maybe_pad16(
                        model,
                        frames=frames,
                        prompt_masks=prompt_masks,
                        has_prompt=has_prompt,
                        valid_objects=valid_objects,
                        window_size=window_size,
                        pad16=eval_pad16,
                    )  # [1, T, K+1, Hin, Win]
                t_len = int(logits.shape[1])

                if eval_tta_hflip:
                    occ1 = (
                        _extract_learned_occ_logits(model, t_len, k, torch.device("cpu"))
                        if ((eval_hmm_bayes and hmm_use_learned_occ) or eval_roi_zoom_v3)
                        else None
                    )
                    # Offload Pass-1 logits off GPU BEFORE Pass-2 so peak VRAM never exceeds
                    # single-pass inference on long multi-object MOSE clips (0 OOM!).
                    logits_orig_cpu = logits[0].detach().cpu()
                    del logits
                    frames_flip = torch.flip(frames, dims=(-1,)).contiguous()
                    prompts_flip = torch.flip(prompt_masks, dims=(-1,)).contiguous()
                    del frames, prompt_masks
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        logits_flip_raw = _predict_video_maybe_pad16(
                            model,
                            frames=frames_flip,
                            prompt_masks=prompts_flip,
                            has_prompt=has_prompt,
                            valid_objects=valid_objects,
                            window_size=window_size,
                            pad16=eval_pad16,
                        )
                    occ2 = (
                        _extract_learned_occ_logits(model, t_len, k, torch.device("cpu"))
                        if ((eval_hmm_bayes and hmm_use_learned_occ) or eval_roi_zoom_v3)
                        else None
                    )
                    logits_flip_cpu = logits_flip_raw[0].detach().cpu()
                    del logits_flip_raw, frames_flip, prompts_flip
                    if callable(clear_fn):
                        # Free per-resolution cached FFT filters after both passes so 200-vid YTVOS eval bounds VRAM
                        clear_fn()

                    occ_avg_tk = (
                        0.5 * (occ1 + occ2)
                        if (occ1 is not None and occ2 is not None)
                        else None
                    )
                    if eval_roi_zoom_v3:
                        logits_orig_cpu, logits_flip_cpu, occ_avg_tk, _ = apply_causal_roi_zoom_v3_to_video(
                            model=model,
                            frames_1t3hw=item["frames"].unsqueeze(0),
                            prompt_masks_1tkhw=item["prompt_masks"].unsqueeze(0),
                            has_prompt_1tk=has_prompt,
                            base_logits_tkp1hw=logits_orig_cpu,
                            base_occ_tk=occ_avg_tk,
                            base_logits_flip_raw=logits_flip_cpu,
                            object_first_frames=obj_first_frames,
                            window_size=window_size,
                            device=device,
                            amp_dtype=amp_dtype,
                            use_amp=use_amp,
                            tta_hflip=True,
                            cfg=roi_zoom_cfg,
                        )
                    pred_slots = decode_hflip_tta_streaming(
                        logits_orig_cpu=logits_orig_cpu,
                        logits_flip_raw_cpu=logits_flip_cpu,
                        orig_hw=(orig_h, orig_w),
                        device=device,
                        eval_hmm_bayes=eval_hmm_bayes,
                        occ_logits_tk=(occ_avg_tk if hmm_use_learned_occ else None),
                        object_first_frames=obj_first_frames,
                        hmm_stay_prob=hmm_stay_prob,
                        hmm_gamma=hmm_gamma,
                        hmm_thresh=hmm_thresh,
                        hmm_presence_topk=hmm_presence_topk,
                        hmm_mode=eff_hmm_mode,
                        frames_t3hw=frames_for_hmm,
                        already_unflipped=False,
                    )
                    del logits_orig_cpu, logits_flip_cpu
                else:
                    occ_tk = (
                        _extract_learned_occ_logits(model, t_len, k, device)
                        if ((eval_hmm_bayes and hmm_use_learned_occ) or eval_roi_zoom_v3)
                        else None
                    )
                    del frames, prompt_masks
                    if callable(clear_fn):
                        # Free per-resolution cached FFT filters after each video so 200-vid YTVOS eval bounds VRAM
                        clear_fn()
                    logits_t = logits[0]
                    del logits
                    if eval_roi_zoom_v3:
                        logits_t, _, occ_tk, _ = apply_causal_roi_zoom_v3_to_video(
                            model=model,
                            frames_1t3hw=item["frames"].unsqueeze(0),
                            prompt_masks_1tkhw=item["prompt_masks"].unsqueeze(0),
                            has_prompt_1tk=has_prompt,
                            base_logits_tkp1hw=logits_t,
                            base_occ_tk=occ_tk,
                            object_first_frames=obj_first_frames,
                            window_size=window_size,
                            device=device,
                            amp_dtype=amp_dtype,
                            use_amp=use_amp,
                            tta_hflip=False,
                            cfg=roi_zoom_cfg,
                        )
                    if eval_hmm_bayes:
                        logits_f32 = logits_t.float()
                        del logits_t
                        logits_f32, _ = apply_hmm_bayes_to_multiobj_logits(
                            logits_f32,
                            object_first_frames=obj_first_frames,
                            occ_logits_tk=(occ_tk if hmm_use_learned_occ else None),
                            stay_prob=hmm_stay_prob,
                            gamma=hmm_gamma,
                            thresh=hmm_thresh,
                            presence_topk=hmm_presence_topk,
                            preserve_first_frame=True,
                            hmm_mode=eff_hmm_mode,
                            frames_t3hw=frames_for_hmm,
                        )
                        pred_slots = _decode_tensor_to_slots(logits_f32, (orig_h, orig_w))
                        del logits_f32
                    else:
                        pred_slots = _decode_tensor_to_slots(logits_t, (orig_h, orig_w))
                        del logits_t

            pred_masks = np.zeros_like(pred_slots, dtype=np.uint8)
            for slot_idx, oid in enumerate(object_ids):
                pred_masks[pred_slots == (slot_idx + 1)] = oid

            exclude_last = item.get("dataset", "") == "davis17"
            vid_results = evaluate_video_predictions(
                gt_masks=item["gt_masks_native"],
                pred_masks=pred_masks,
                object_ids=object_ids,
                object_first_frame_idx=item["object_first_frame_idx"],
                exclude_last_frame=exclude_last,
                video_uid=item["uid"],
            )
            local_obj_results.extend(vid_results)
            local_frames += t_len

    return local_obj_results, local_frames


def _gather_and_summarize(
    local_obj_results: List[Dict[str, Any]],
    local_frames: int,
    num_videos: int,
    elapsed_s: float,
    manifest_path: str | Path,
    distributed: bool,
    aggregate_dataset_metrics,
) -> Dict[str, Any]:
    if distributed and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        world_size = dist.get_world_size()
        gathered_results: List[List[Dict[str, Any]]] = [None] * world_size  # type: ignore[list-item]
        gathered_frames: List[int] = [0] * world_size
        dist.all_gather_object(gathered_results, local_obj_results)
        dist.all_gather_object(gathered_frames, local_frames)
        all_obj_results = [r for sub in gathered_results for r in sub]
        total_frames = sum(gathered_frames)
    else:
        all_obj_results = local_obj_results
        total_frames = local_frames

    summary = aggregate_dataset_metrics(all_obj_results)
    summary["num_videos"] = int(num_videos)
    summary["total_frames"] = int(total_frames)
    summary["eval_seconds"] = round(elapsed_s, 3)
    summary["eval_fps"] = round(float(total_frames) / max(elapsed_s, 1e-6), 2)
    summary["manifest"] = str(manifest_path)
    return {"summary": summary, "per_object": all_obj_results}


@contextmanager
def _preserve_training_caches(model: nn.Module) -> Iterator[None]:
    """Snapshot and restore training-shape grid/mask/RoPE caches across variable-res validation.

    During variable-resolution validation (e.g., 480x854 DAVIS-17 > 384x640 train),
    `SIRENPositionalEmbeddingND._maybe_extend_grid_cache` enlarges `grid_cache` and updates
    `L_cache_per_axis` in-place, while `st_blocks._BLOCK_CAUSAL_MASK_CACHE` (cap 12) and
    `_SPATIAL_ROPE_ANGLES_CACHE` (cap 32) can evict training-shape keys. Restoring the exact
    pre-validation cache tensors/dicts on exit guarantees 0 post-validation `torch.compile`
    recompilations and immediately frees validation-resolution GPU cache buffers.
    """
    saved_grids: List[Tuple[nn.Module, Optional[torch.Tensor], Any]] = []
    for mod in model.modules():
        if "grid_cache" in mod._buffers:
            saved_grids.append(
                (mod, mod._buffers["grid_cache"], getattr(mod, "L_cache_per_axis", None))
            )

    st_blocks_mod = sys.modules.get("src.models.st_blocks")
    saved_mask_cache = None
    saved_rope_cache = None
    if st_blocks_mod is not None:
        mc = getattr(st_blocks_mod, "_BLOCK_CAUSAL_MASK_CACHE", None)
        rc = getattr(st_blocks_mod, "_SPATIAL_ROPE_ANGLES_CACHE", None)
        if isinstance(mc, dict):
            saved_mask_cache = dict(mc)
        if isinstance(rc, dict):
            saved_rope_cache = dict(rc)

    try:
        yield
    finally:
        for mod, orig_buf, orig_l in saved_grids:
            mod._buffers["grid_cache"] = orig_buf
            if orig_l is not None:
                mod.L_cache_per_axis = orig_l
        if st_blocks_mod is not None:
            mc = getattr(st_blocks_mod, "_BLOCK_CAUSAL_MASK_CACHE", None)
            if isinstance(mc, dict) and saved_mask_cache is not None:
                mc.clear()
                mc.update(saved_mask_cache)
            rc = getattr(st_blocks_mod, "_SPATIAL_ROPE_ANGLES_CACHE", None)
            if isinstance(rc, dict) and saved_rope_cache is not None:
                rc.clear()
                rc.update(saved_rope_cache)


@torch.inference_mode()
def evaluate_manifest_distill(
    model: nn.Module,
    manifest_path: str | Path,
    data_root: str | Path = "/home/catid/edge_video_env/data",
    device: torch.device = torch.device("cuda"),
    amp_dtype: Optional[torch.dtype] = torch.bfloat16,
    infer_hw: Optional[Tuple[int, int]] = None,
    max_short_side: Optional[int] = 480,
    max_long_side: Optional[int] = 960,
    window_size: int = 8,
    max_videos: Optional[int] = None,
    distributed: bool = False,
    eval_hmm_bayes: bool = False,
    hmm_mode: str = "causal_v3b",
    hmm_stay_prob: float = 0.80,
    hmm_gamma: float = 0.50,
    hmm_presence_topk: int = 16,
    hmm_thresh: float = 0.50,
    hmm_use_learned_occ: bool = True,
    eval_tta_hflip: bool = False,
    eval_tta_scales: Optional[str | float | int | Sequence[float]] = None,
    eval_roi_zoom_v3: bool = False,
    roi_zoom_cfg: Optional[ROIZoomV3Config] = None,
    eval_pad16: bool = False,
) -> Dict[str, Any]:
    """Evaluate an UNCOMPILED VOS model across a manifest JSON with LPT DDP sharding."""
    tta_scales = parse_eval_tta_scales(eval_tta_scales)
    evaluate_video_predictions, aggregate_dataset_metrics = get_vos_metrics_funcs()
    _, VOSValVideoDataset = get_vos_dataset_classes()

    was_training = model.training
    model.eval()
    enable_cache_fn = getattr(model, "enable_static_filter_cache", None)
    disable_cache_fn = getattr(model, "disable_static_filter_cache", None)

    with _preserve_training_caches(model):
        if callable(enable_cache_fn):
            enable_cache_fn()
        try:
            ds = VOSValVideoDataset(
                manifest_path=manifest_path,
                data_root=data_root,
                infer_hw=infer_hw,
                max_short_side=max_short_side,
                max_long_side=max_long_side,
                max_videos=max_videos,
            )
            if distributed and dist.is_available() and dist.is_initialized():
                rank = dist.get_rank()
                world_size = dist.get_world_size()
            else:
                rank = 0
                world_size = 1

            indices = assign_videos_lpt(ds.videos, world_size)[rank]
            t_start = time.perf_counter()

            local_obj_results: List[Dict[str, Any]] = []
            local_frames = 0
            for vid_idx in indices:
                r_obj, r_fr = _infer_video_items(
                    model=model,
                    items=[ds[vid_idx]],
                    device=device,
                    amp_dtype=amp_dtype,
                    window_size=window_size,
                    evaluate_video_predictions=evaluate_video_predictions,
                    eval_hmm_bayes=eval_hmm_bayes,
                    hmm_mode=hmm_mode,
                    hmm_stay_prob=hmm_stay_prob,
                    hmm_gamma=hmm_gamma,
                    hmm_presence_topk=hmm_presence_topk,
                    hmm_thresh=hmm_thresh,
                    hmm_use_learned_occ=hmm_use_learned_occ,
                    eval_tta_hflip=eval_tta_hflip,
                    eval_tta_scales=tta_scales,
                    eval_roi_zoom_v3=eval_roi_zoom_v3,
                    roi_zoom_cfg=roi_zoom_cfg,
                    eval_pad16=eval_pad16,
                )
                local_obj_results.extend(r_obj)
                local_frames += r_fr

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_s = max(time.perf_counter() - t_start, 1e-6)

            res = _gather_and_summarize(
                local_obj_results=local_obj_results,
                local_frames=local_frames,
                num_videos=len(ds),
                elapsed_s=elapsed_s,
                manifest_path=manifest_path,
                distributed=distributed,
                aggregate_dataset_metrics=aggregate_dataset_metrics,
            )
        finally:
            if callable(disable_cache_fn):
                disable_cache_fn()
            if was_training:
                model.train()
    return res


@torch.inference_mode()
def evaluate_multi_ema_manifest(
    raw_model: nn.Module,
    ema_tracker: Optional[MultiEMATracker],
    manifest_path: str | Path,
    data_root: str | Path = "/home/catid/edge_video_env/data",
    device: torch.device = torch.device("cuda"),
    amp_dtype: Optional[torch.dtype] = torch.bfloat16,
    infer_hw: Optional[Tuple[int, int]] = None,
    max_short_side: Optional[int] = 480,
    max_long_side: Optional[int] = 960,
    window_size: int = 8,
    max_videos: Optional[int] = None,
    distributed: bool = False,
    include_raw: bool = True,
    preload_max_frames_per_rank: int = 2500,
    eval_hmm_bayes: bool = False,
    hmm_mode: str = "causal_v3b",
    hmm_stay_prob: float = 0.80,
    hmm_gamma: float = 0.50,
    hmm_presence_topk: int = 16,
    hmm_thresh: float = 0.50,
    hmm_use_learned_occ: bool = True,
    eval_tta_hflip: bool = False,
    eval_tta_scales: Optional[str | float | int | Sequence[float]] = None,
    eval_roi_zoom_v3: bool = False,
    roi_zoom_cfg: Optional[ROIZoomV3Config] = None,
    eval_pad16: bool = False,
) -> Dict[str, Any]:
    """Score `raw` + all parallel EMA shadows on one manifest (preloading small sets like DAVIS-17 once)."""
    tta_scales = parse_eval_tta_scales(eval_tta_scales)
    evaluate_video_predictions, aggregate_dataset_metrics = get_vos_metrics_funcs()
    _, VOSValVideoDataset = get_vos_dataset_classes()

    was_training = raw_model.training
    raw_model.eval()
    enable_cache_fn = getattr(raw_model, "enable_static_filter_cache", None)
    disable_cache_fn = getattr(raw_model, "disable_static_filter_cache", None)

    with _preserve_training_caches(raw_model):
        if callable(enable_cache_fn):
            enable_cache_fn()
        try:
            ds = VOSValVideoDataset(
                manifest_path=manifest_path,
                data_root=data_root,
                infer_hw=infer_hw,
                max_short_side=max_short_side,
                max_long_side=max_long_side,
                max_videos=max_videos,
            )
            if distributed and dist.is_available() and dist.is_initialized():
                rank = dist.get_rank()
                world_size = dist.get_world_size()
            else:
                rank = 0
                world_size = 1

            indices = assign_videos_lpt(ds.videos, world_size)[rank]
            est_frames = sum(int(ds.videos[i].get("num_frames", len(ds.videos[i].get("frames", [])))) for i in indices)

            variants: List[str] = []
            if include_raw:
                variants.append("raw")
            if ema_tracker is not None:
                variants.extend(ema_tracker.names)
            if not variants:
                variants = ["raw"]

            preloaded: Optional[List[Dict[str, Any]]] = None
            if len(variants) > 1 and est_frames <= preload_max_frames_per_rank:
                preloaded = [ds[vid_idx] for vid_idx in indices]

            results_by_variant: Dict[str, Dict[str, Any]] = {}
            best_name = variants[0]
            best_jf = -1.0
            hmm_kwargs = dict(
                eval_hmm_bayes=eval_hmm_bayes,
                hmm_mode=hmm_mode,
                hmm_stay_prob=hmm_stay_prob,
                hmm_gamma=hmm_gamma,
                hmm_presence_topk=hmm_presence_topk,
                hmm_thresh=hmm_thresh,
                hmm_use_learned_occ=hmm_use_learned_occ,
                eval_tta_hflip=eval_tta_hflip,
                eval_tta_scales=tta_scales,
                eval_roi_zoom_v3=eval_roi_zoom_v3,
                roi_zoom_cfg=roi_zoom_cfg,
                eval_pad16=eval_pad16,
            )

            for vname in variants:
                t0 = time.perf_counter()
                if vname == "raw" or ema_tracker is None:
                    if preloaded is not None:
                        local_res, local_fr = _infer_video_items(
                            raw_model, preloaded, device, amp_dtype, window_size, evaluate_video_predictions,
                            **hmm_kwargs,
                        )
                    else:
                        local_res, local_fr = [], 0
                        for vid_idx in indices:
                            r_o, r_f = _infer_video_items(
                                raw_model, [ds[vid_idx]], device, amp_dtype, window_size, evaluate_video_predictions,
                                **hmm_kwargs,
                            )
                            local_res.extend(r_o)
                            local_fr += r_f
                else:
                    with ema_tracker.apply_shadow(vname, raw_model):
                        if preloaded is not None:
                            local_res, local_fr = _infer_video_items(
                                raw_model, preloaded, device, amp_dtype, window_size, evaluate_video_predictions,
                                **hmm_kwargs,
                            )
                        else:
                            local_res, local_fr = [], 0
                            for vid_idx in indices:
                                r_o, r_f = _infer_video_items(
                                    raw_model, [ds[vid_idx]], device, amp_dtype, window_size, evaluate_video_predictions,
                                    **hmm_kwargs,
                                )
                                local_res.extend(r_o)
                                local_fr += r_f

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed_s = max(time.perf_counter() - t0, 1e-6)
                v_out = _gather_and_summarize(
                    local_obj_results=local_res,
                    local_frames=local_fr,
                    num_videos=len(ds),
                    elapsed_s=elapsed_s,
                    manifest_path=manifest_path,
                    distributed=distributed,
                    aggregate_dataset_metrics=aggregate_dataset_metrics,
                )
                v_sum = v_out["summary"]
                results_by_variant[vname] = v_sum
                jf = float(v_sum["JF_mean"])
                if jf > best_jf:
                    best_jf = jf
                    best_name = vname
        finally:
            if callable(disable_cache_fn):
                disable_cache_fn()
            if was_training:
                raw_model.train()

    return {
        "best_variant": best_name,
        "best_jf": best_jf,
        "best_summary": results_by_variant[best_name],
        "variants": results_by_variant,
    }
