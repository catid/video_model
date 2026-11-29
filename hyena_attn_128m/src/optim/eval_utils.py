"""LPT-sharded, uncompiled GPU VOS evaluation & Parallel Multi-EMA scoring utilities.

Reuses the verified 0-pixel-diff GPU `F.conv2d` contour-F and Jaccard metrics from
`/home/catid/edge_video/src/metrics/vos_metrics.py`, and loads validation videos via
`/home/catid/distill_vos/src/data/` (falling back cleanly to `/home/catid/edge_video/src/data/`
if `distill_vos/src/data` is not yet present).
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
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


def hmm_smooth_occ_posterior(
    occ_scores: torch.Tensor,
    stay_prob: float = 0.80,
    *,
    from_logits: bool = False,
    pin_t0_visible: bool = True,
    thresh_bias: float = 0.0,
) -> torch.Tensor:
    """Overflow-proof exact log-space 2-state Forward-Backward HMM visibility smoother.

    Computes exact smoothed marginal visibility posteriors `P(s_t = 1 | z_{0:T-1})` using
    per-step log-sum-exp normalization (`torch.logaddexp`, numerically stable for `T = 1..10,000+`).

    Args:
        occ_scores: `(T,)`, `(B, T)`, or `(B, T, 1)` visibility probabilities (or logits if `from_logits=True`).
        stay_prob: self-transition probability `P(s_t == s_{t-1})` in `(0, 1)` (default `0.80`).
        from_logits: if True, treat `occ_scores` as emission log-odds; otherwise probabilities in `[0, 1]`.
        pin_t0_visible: if True, pins `P(s_0 = 1) = 1.0` (ground-truth prompt frame anchor).
        thresh_bias: optional scalar shift subtracted from emission log-odds.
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

    # Backward pass (normalized per step)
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

    log_a0 = torch.stack(alpha0, dim=1)
    log_a1 = torch.stack(alpha1, dim=1)
    log_b0 = torch.stack(beta0, dim=1)
    log_b1 = torch.stack(beta1, dim=1)
    log_odds = (log_a1 + log_b1) - (log_a0 + log_b0)
    post = torch.sigmoid(log_odds)
    if pin_t0_visible:
        ones_t0 = torch.ones((bsz, 1), dtype=torch.float32, device=device)
        post = torch.cat([ones_t0, post[:, 1:]], dim=1)
    return post.reshape(orig_shape)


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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-train-cost `HMM-Bayes` temporal gating on multi-object VOS logits `[T, K+1, H, W]`.

    For each object slot `k`, computes smoothed visibility posteriors `p_hmm[t, k]` strictly
    over its active span `[t_first_k : T]` (pinning `t_first_k` visible and leaving `t < t_first_k`
    untouched), then applies exact log-space Bayesian probability-product gating:
        `p_gated = (p_hmm ** gamma) * sigmoid(z)`
    mapped back to log-odds `z_gated = logit(p_gated) - logit(thresh)` so `z_gated >= 0` iff
    `p_hmm^gamma * sigmoid(z) >= thresh`. Channel `0` (background) and prompt frames are preserved.
    """
    if logits_tkp1hw.ndim != 4 or logits_tkp1hw.shape[1] < 1:
        raise ValueError(
            f"Expected 4D [T, K+1, H, W] logits, got shape={tuple(logits_tkp1hw.shape)}"
        )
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
        occ_tk = extract_frame_presence_logits(out[:, 1:], presence_topk=presence_topk)

    logit_thresh = math.log(th_val / (1.0 - th_val))
    for slot_idx in range(k):
        t0 = 0 if object_first_frames is None else max(0, min(int(object_first_frames[slot_idx]), t_len))
        if t0 >= t_len:
            continue
        p_k = hmm_smooth_occ_posterior(
            occ_tk[t0:, slot_idx],
            stay_prob=sp_val,
            from_logits=True,
            pin_t0_visible=True,
            thresh_bias=thresh_bias,
        )  # [T - t0]
        p_hmm_tk[t0:, slot_idx] = p_k

        gate_start = (t0 + 1) if preserve_first_frame else t0
        if gate_start >= t_len:
            continue
        z_sub = out[gate_start:, slot_idx + 1].clamp(-30.0, 30.0)
        p_sub = p_k[gate_start - t0 :].view(-1, 1, 1)
        log_p_gated = g_val * torch.log(p_sub.clamp_min(1e-7)) + F.logsigmoid(z_sub)
        z_gated = log_p_gated - torch.log((-torch.expm1(log_p_gated)).clamp_min(1e-30)) - logit_thresh
        out[gate_start:, slot_idx + 1] = z_gated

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
    eps: float = 1e-7,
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


def decode_hflip_tta_streaming(
    logits_orig_cpu: torch.Tensor,
    logits_flip_raw_cpu: torch.Tensor,
    orig_hw: Tuple[int, int],
    device: torch.device,
    *,
    eval_hmm_bayes: bool = False,
    object_first_frames: Optional[Sequence[int]] = None,
    hmm_stay_prob: float = 0.80,
    hmm_gamma: float = 0.50,
    hmm_thresh: float = 0.50,
    hmm_presence_topk: int = 16,
    chunk_t: int = 8,
    already_unflipped: bool = False,
) -> np.ndarray:
    """Memory-bounded streaming H-flip TTA combiner & decoder (`<= 0.5 GiB` peak GPU VRAM).

    Expects Pass-1 and Pass-2 logits already offloaded off GPU (native dtype, e.g. BF16/FP32)
    so peak GPU VRAM during H-flip TTA never exceeds single-pass inference even on long
    multi-object MOSE clips (`T=400+, K=15+`). Numerically bit-exact with full-tensor
    `combine_hflip_tta_probs` / `apply_hmm_bayes_to_multiobj_logits(combine_hflip_tta_logits)`.
    """
    if logits_orig_cpu.ndim != 4 or logits_flip_raw_cpu.shape != logits_orig_cpu.shape:
        raise ValueError(
            f"Expected matching 4D [T, K+1, H, W] tensors, got {tuple(logits_orig_cpu.shape)} "
            f"and {tuple(logits_flip_raw_cpu.shape)}"
        )
    orig_h, orig_w = int(orig_hw[0]), int(orig_hw[1])
    t_len, kp1, _hin, _win = logits_orig_cpu.shape
    k = kp1 - 1
    if t_len == 0:
        return np.zeros((0, orig_h, orig_w), dtype=np.uint8)
    step_t = max(int(chunk_t), 1)

    p_hmm_tk: Optional[torch.Tensor] = None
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
        occ_chunks: List[torch.Tensor] = []
        for t0 in range(0, t_len, step_t):
            t1 = min(t0 + step_t, t_len)
            a = logits_orig_cpu[t0:t1].to(device=device)
            b = logits_flip_raw_cpu[t0:t1].to(device=device)
            if not already_unflipped:
                b = torch.flip(b, dims=(-1,))
            z_chunk = combine_hflip_tta_logits(a, b)
            occ_chunks.append(
                extract_frame_presence_logits(z_chunk[:, 1:], presence_topk=hmm_presence_topk)
            )
        occ_tk = torch.cat(occ_chunks, dim=0)  # [T, K]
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
            p_k = hmm_smooth_occ_posterior(
                occ_tk[t0_s:, slot_idx],
                stay_prob=sp_val,
                from_logits=True,
                pin_t0_visible=True,
            )
            p_hmm_tk[t0_s:, slot_idx] = p_k

    slot_chunks: List[np.ndarray] = []
    for t0 in range(0, t_len, step_t):
        t1 = min(t0 + step_t, t_len)
        a = logits_orig_cpu[t0:t1].to(device=device)
        b = logits_flip_raw_cpu[t0:t1].to(device=device)
        if not already_unflipped:
            b = torch.flip(b, dims=(-1,))
        if eval_hmm_bayes and p_hmm_tk is not None:
            z_chunk = combine_hflip_tta_logits(a, b)
            for slot_idx in range(k):
                gs = gate_starts[slot_idx]
                rel_start = max(0, gs - t0)
                if rel_start >= (t1 - t0):
                    continue
                z_sub = z_chunk[rel_start:, slot_idx + 1].clamp(-30.0, 30.0)
                p_sub = p_hmm_tk[t0 + rel_start : t1, slot_idx].view(-1, 1, 1)
                log_p_gated = g_val * torch.log(p_sub.clamp_min(1e-7)) + F.logsigmoid(z_sub)
                z_gated = (
                    log_p_gated
                    - torch.log((-torch.expm1(log_p_gated)).clamp_min(1e-30))
                    - logit_thresh
                )
                z_chunk[rel_start:, slot_idx + 1] = z_gated
            slot_chunks.append(_decode_tensor_to_slots(z_chunk, (orig_h, orig_w)))
        else:
            p_chunk = combine_hflip_tta_probs(a, b)
            slot_chunks.append(_decode_tensor_to_slots(p_chunk, (orig_h, orig_w)))

    return np.concatenate(slot_chunks, axis=0)


def _infer_video_items(
    model: nn.Module,
    items: Sequence[Dict[str, Any]],
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    window_size: int,
    evaluate_video_predictions,
    *,
    eval_hmm_bayes: bool = False,
    hmm_stay_prob: float = 0.80,
    hmm_gamma: float = 0.50,
    hmm_presence_topk: int = 16,
    hmm_thresh: float = 0.50,
    eval_tta_hflip: bool = False,
) -> Tuple[List[Dict[str, Any]], int]:
    """Run uncompiled `model.predict_video` over a sequence of preloaded or loaded video items."""
    local_obj_results: List[Dict[str, Any]] = []
    local_frames = 0
    use_amp = (device.type == "cuda") and (amp_dtype is not None)
    eager_ctx = (
        torch.compiler.set_stance("force_eager")
        if hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance")
        else nullcontext()
    )

    with eager_ctx:
        for item in items:
            frames = item["frames"].unsqueeze(0).to(device=device, non_blocking=True).contiguous()
            prompt_masks = item["prompt_masks"].unsqueeze(0).to(device=device, non_blocking=True).contiguous()
            has_prompt = item["has_prompt"].unsqueeze(0).to(device=device, non_blocking=True)
            object_ids: List[int] = item["object_ids"]
            k = len(object_ids)
            if k == 0:
                continue
            valid_objects = torch.ones((1, k), dtype=torch.bool, device=device)
            orig_h, orig_w = item["orig_hw"]

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model.predict_video(
                    frames=frames,
                    prompt_masks=prompt_masks,
                    has_prompt=has_prompt,
                    valid_objects=valid_objects,
                    window_size=window_size,
                )  # [1, T, K+1, Hin, Win]

            clear_fn = getattr(model, "clear_static_filter_cache", None)
            if eval_tta_hflip:
                # Offload Pass-1 logits off GPU BEFORE Pass-2 so peak VRAM never exceeds
                # single-pass inference on long multi-object MOSE clips (0 OOM!).
                logits_orig_cpu = logits[0].detach().cpu()
                del logits
                frames_flip = torch.flip(frames, dims=(-1,)).contiguous()
                prompts_flip = torch.flip(prompt_masks, dims=(-1,)).contiguous()
                del frames, prompt_masks
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits_flip_raw = model.predict_video(
                        frames=frames_flip,
                        prompt_masks=prompts_flip,
                        has_prompt=has_prompt,
                        valid_objects=valid_objects,
                        window_size=window_size,
                    )
                logits_flip_cpu = logits_flip_raw[0].detach().cpu()
                del logits_flip_raw, frames_flip, prompts_flip
                if callable(clear_fn):
                    # Free per-resolution cached FFT filters after both passes so 200-vid YTVOS eval bounds VRAM
                    clear_fn()

                first_frame_map = item.get("object_first_frame_idx", {})
                obj_first_frames = (
                    [int(first_frame_map.get(oid, 0)) for oid in object_ids]
                    if eval_hmm_bayes
                    else None
                )
                t_len = int(logits_orig_cpu.shape[0])
                pred_slots = decode_hflip_tta_streaming(
                    logits_orig_cpu=logits_orig_cpu,
                    logits_flip_raw_cpu=logits_flip_cpu,
                    orig_hw=(orig_h, orig_w),
                    device=device,
                    eval_hmm_bayes=eval_hmm_bayes,
                    object_first_frames=obj_first_frames,
                    hmm_stay_prob=hmm_stay_prob,
                    hmm_gamma=hmm_gamma,
                    hmm_thresh=hmm_thresh,
                    hmm_presence_topk=hmm_presence_topk,
                    already_unflipped=False,
                )
                del logits_orig_cpu, logits_flip_cpu
            else:
                del frames, prompt_masks
                if callable(clear_fn):
                    # Free per-resolution cached FFT filters after each video so 200-vid YTVOS eval bounds VRAM
                    clear_fn()
                logits_t = logits[0]
                del logits
                t_len = int(logits_t.shape[0])
                if eval_hmm_bayes:
                    logits_f32 = logits_t.float()
                    del logits_t
                    first_frame_map = item.get("object_first_frame_idx", {})
                    obj_first_frames = [int(first_frame_map.get(oid, 0)) for oid in object_ids]
                    logits_f32, _ = apply_hmm_bayes_to_multiobj_logits(
                        logits_f32,
                        object_first_frames=obj_first_frames,
                        stay_prob=hmm_stay_prob,
                        gamma=hmm_gamma,
                        thresh=hmm_thresh,
                        presence_topk=hmm_presence_topk,
                        preserve_first_frame=True,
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
    hmm_stay_prob: float = 0.80,
    hmm_gamma: float = 0.50,
    hmm_presence_topk: int = 16,
    hmm_thresh: float = 0.50,
    eval_tta_hflip: bool = False,
) -> Dict[str, Any]:
    """Evaluate an UNCOMPILED VOS model across a manifest JSON with LPT DDP sharding."""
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
                    hmm_stay_prob=hmm_stay_prob,
                    hmm_gamma=hmm_gamma,
                    hmm_presence_topk=hmm_presence_topk,
                    hmm_thresh=hmm_thresh,
                    eval_tta_hflip=eval_tta_hflip,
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
    hmm_stay_prob: float = 0.80,
    hmm_gamma: float = 0.50,
    hmm_presence_topk: int = 16,
    hmm_thresh: float = 0.50,
    eval_tta_hflip: bool = False,
) -> Dict[str, Any]:
    """Score `raw` + all parallel EMA shadows on one manifest (preloading small sets like DAVIS-17 once)."""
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
                hmm_stay_prob=hmm_stay_prob,
                hmm_gamma=hmm_gamma,
                hmm_presence_topk=hmm_presence_topk,
                hmm_thresh=hmm_thresh,
                eval_tta_hflip=eval_tta_hflip,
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
