"""Exact VOS evaluation metrics (J, F, J&F, occlusion F1) and FP32 composite VOSLoss.

Metrics match the official DAVIS 2017 / SA-V semi-supervised VOS protocol:
  - Always evaluated on frames t = 1..T-1 (excluding the ground-truth t = 0 prompt frame).
  - Empty GT & empty prediction -> 1.0; exactly one empty -> 0.0.
  - Boundary F1 uses the official DAVIS `seg2bmap` contour extraction with circular
    disk dilation of radius `ceil(bound_th * sqrt(H^2 + W^2))` (default `bound_th=0.008`).
  - Per-track averages are aggregated per dataset (`davis2017`, `sav`, `lvos_v2`, etc.)
    and macro-averaged across datasets for the primary headline J&F score.

`VOSLoss` computes all terms strictly in FP32 (even under BF16 autocast) and strictly
zeros gradients on invalid frames (`valid_frame_mask == False`) and ignored pixels
(`ignore_pixel_mask == True`), supporting both single-scale and multi-scale/deep
auxiliary supervision heads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_DISK_KERNEL_CACHE: dict[int, np.ndarray] = {}
_DISK_KERNEL_TORCH_CACHE: dict[tuple[int, str, int | None], torch.Tensor] = {}


def _disk_kernel(radius: int) -> np.ndarray:
    """Return a circular disk structuring element of given integer radius."""
    r = max(1, int(radius))
    kernel = _DISK_KERNEL_CACHE.get(r)
    if kernel is None:
        yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
        kernel = ((xx * xx + yy * yy) <= r * r).astype(np.uint8)
        _DISK_KERNEL_CACHE[r] = kernel
    return kernel


def _disk_kernel_torch(radius: int, device: torch.device) -> torch.Tensor:
    """Return a cached FP32 `(1, 1, 2r+1, 2r+1)` circular disk kernel on `device`."""
    r = max(1, int(radius))
    key = (r, device.type, device.index)
    kernel = _DISK_KERNEL_TORCH_CACHE.get(key)
    if kernel is None:
        k_np = _disk_kernel(r).astype(np.float32)
        with torch.inference_mode(False):  # G18-C: never cache an inference tensor
            kernel = torch.from_numpy(k_np).to(device=device, dtype=torch.float32).view(1, 1, 2 * r + 1, 2 * r + 1).contiguous()
        _DISK_KERNEL_TORCH_CACHE[key] = kernel
    return kernel


def seg2bmap_torch(seg: torch.Tensor) -> torch.Tensor:
    """Vectorized PyTorch `seg2bmap` matching official DAVIS/CPU `seg2bmap` bit-for-bit.

    `seg`: `(..., H, W)` bool tensor on CPU or CUDA. Returns matching `(..., H, W)` bool tensor.
    """
    seg_b = seg if seg.dtype == torch.bool else (seg > 0.5)
    if seg_b.ndim < 2:
        raise ValueError(f"Expected >=2D mask for seg2bmap_torch, got shape={tuple(seg_b.shape)}")
    h, w = int(seg_b.shape[-2]), int(seg_b.shape[-1])
    if h == 0 or w == 0:
        return torch.zeros_like(seg_b, dtype=torch.bool)

    orig_shape = seg_b.shape
    flat = seg_b.reshape(-1, h, w)
    n = flat.shape[0]
    e = torch.empty((n, h + 1, w + 1), dtype=torch.bool, device=flat.device)
    e[:, :h, :w] = flat
    e[:, h, :w] = flat[:, h - 1, :]
    e[:, :h, w] = flat[:, :, w - 1]
    e[:, h, w] = flat[:, h - 1, w - 1]

    b = (flat ^ e[:, 1:, :w]) | (flat ^ e[:, :h, 1:]) | (flat ^ e[:, 1:, 1:])
    return b.reshape(orig_shape)


@dataclass
class GTBoundaryCache:
    """Precomputed GT binary mask, boundary contour, and disk dilation reused across val sweeps (`#563` 1B)."""

    gt_b: torch.Tensor       # (N, H, W) bool
    gt_sum: torch.Tensor     # (N,) int64
    gt_any: torch.Tensor     # (N,) bool
    gt_bmap: torch.Tensor    # (N, H, W) bool
    gt_b_sum: torch.Tensor   # (N,) int64
    gt_dil: torch.Tensor     # (N, H, W) bool
    bound_pix: int
    kernel: torch.Tensor     # (1, 1, K, K) float32
    lead_shape: tuple[int, ...]


@torch.no_grad()
def build_gt_boundary_cache(
    gt: torch.Tensor,
    bound_th: float = 0.008,
) -> GTBoundaryCache:
    """Precompute GT boundary & circular-disk dilation ONCE per batch (reused across all sweeps, 0.0 ULP)."""
    g_b = gt if gt.dtype == torch.bool else (gt > 0.5)
    lead_shape = tuple(g_b.shape[:-2])
    h, w = int(g_b.shape[-2]), int(g_b.shape[-1])
    g_flat = g_b.reshape(-1, h, w)
    dev = g_flat.device
    bound_pix = max(1, int(bound_th) if bound_th >= 1.0 else int(math.ceil(bound_th * math.hypot(h, w))))
    kernel = _disk_kernel_torch(bound_pix, dev)

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        gt_sum = g_flat.sum(dim=(-2, -1), dtype=torch.int64)
        gt_any = gt_sum > 0
        if g_flat.shape[0] == 0:
            gt_bmap = torch.empty_like(g_flat)
            gt_b_sum = gt_sum
            gt_dil = torch.empty_like(g_flat)
        else:
            gt_bmap = seg2bmap_torch(g_flat)
            gt_b_sum = gt_bmap.sum(dim=(-2, -1), dtype=torch.int64)
            gt_dil = F.conv2d(gt_bmap.unsqueeze(1).to(dtype=torch.float32), kernel, padding=bound_pix).squeeze(1) > 0.5

    return GTBoundaryCache(
        gt_b=g_flat,
        gt_sum=gt_sum,
        gt_any=gt_any,
        gt_bmap=gt_bmap,
        gt_b_sum=gt_b_sum,
        gt_dil=gt_dil,
        bound_pix=bound_pix,
        kernel=kernel,
        lead_shape=lead_shape,
    )


def _compute_jf_from_cached_gt(
    p_flat: torch.Tensor,
    gt_b: torch.Tensor,
    gt_sum: torch.Tensor,
    gt_any: torch.Tensor,
    gt_bmap: torch.Tensor,
    gt_b_sum: torch.Tensor,
    gt_dil: torch.Tensor,
    kernel: torch.Tensor,
    bound_pix: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact (J, F, pred_any) for `(N, H, W)` bool `p_flat` against cached GT arrays (1 conv2d)."""
    pred_sum = p_flat.sum(dim=(-2, -1), dtype=torch.int64)
    pred_any = pred_sum > 0
    both_empty = (~gt_any) & (~pred_any)
    one_empty = gt_any ^ pred_any

    inter = (p_flat & gt_b).sum(dim=(-2, -1), dtype=torch.int64)
    union = pred_sum + gt_sum - inter
    j_valid = inter.to(torch.float64) / union.clamp(min=1).to(torch.float64)
    j_scores = torch.where(
        both_empty,
        torch.ones_like(j_valid),
        torch.where(one_empty, torch.zeros_like(j_valid), j_valid),
    )

    fg_bmap = seg2bmap_torch(p_flat)
    fg_b_sum = fg_bmap.sum(dim=(-2, -1), dtype=torch.int64)
    fg_dil = F.conv2d(fg_bmap.unsqueeze(1).to(dtype=torch.float32), kernel, padding=bound_pix).squeeze(1) > 0.5

    fg_match = (fg_bmap & gt_dil).sum(dim=(-2, -1), dtype=torch.int64)
    gt_match = (gt_bmap & fg_dil).sum(dim=(-2, -1), dtype=torch.int64)

    precision = fg_match.to(torch.float64) / fg_b_sum.clamp(min=1).to(torch.float64)
    recall = gt_match.to(torch.float64) / gt_b_sum.clamp(min=1).to(torch.float64)
    denom = precision + recall
    f_valid = torch.where(
        denom > 0.0,
        (2.0 * precision * recall) / denom.clamp(min=1e-30),
        torch.zeros_like(denom),
    )

    both_bmap_empty = (fg_b_sum == 0) & (gt_b_sum == 0)
    one_bmap_empty = (fg_b_sum == 0) ^ (gt_b_sum == 0)
    f_nonempty = torch.where(
        both_bmap_empty,
        torch.ones_like(f_valid),
        torch.where(one_bmap_empty, torch.zeros_like(f_valid), f_valid),
    )
    f_scores = torch.where(
        both_empty,
        torch.ones_like(f_valid),
        torch.where(one_empty, torch.zeros_like(f_valid), f_nonempty),
    )
    return j_scores, f_scores, pred_any


@torch.no_grad()
def compute_vos_frame_jf_packed_sweeps(
    pred_raw_b: torch.Tensor,
    sweep_preds_b: Sequence[torch.Tensor],
    gt_cache: GTBoundaryCache,
    j_raw: torch.Tensor,
    f_raw: torch.Tensor,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Bit-exact delta-skip + single packed `F.conv2d` across `K` pixel-level eval sweeps (`#563` 1C).

    Skips frames identical to `pred_raw_b` (copies `j_raw, f_raw`) and empty frames (closed-form
    `~gt_any`), packing ONLY the remaining ~5-15% changed non-empty frames across all `K` sweeps
    into ONE `F.conv2d` launch. Strictly 0.000000 ULP identical to evaluating each sweep individually.
    """
    k_cnt = len(sweep_preds_b)
    if k_cnt == 0:
        return [], [], []
    bsz, t_e, h, w = pred_raw_b.shape
    dev = pred_raw_b.device
    gt_any_2d = gt_cache.gt_any.reshape(bsz, t_e)
    empty_jf = (~gt_any_2d).to(torch.float64)

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        all_p = torch.stack(list(sweep_preds_b), dim=0)               # (K, B, Te, H, W) bool
        same = (all_p == pred_raw_b.unsqueeze(0)).all(dim=(-2, -1))  # (K, B, Te)
        pred_any_all = all_p.any(dim=(-2, -1))                       # (K, B, Te)
        now_empty = ~pred_any_all
        need = (~same) & (~now_empty)

        j_out = torch.where(
            same,
            j_raw.unsqueeze(0).expand(k_cnt, bsz, t_e),
            empty_jf.unsqueeze(0).expand(k_cnt, bsz, t_e),
        ).clone()
        f_out = torch.where(
            same,
            f_raw.unsqueeze(0).expand(k_cnt, bsz, t_e),
            empty_jf.unsqueeze(0).expand(k_cnt, bsz, t_e),
        ).clone()

        nz = need.nonzero(as_tuple=False)  # (M, 3): (k, b, t)
        if nz.shape[0] > 0:
            k_idx = nz[:, 0]
            b_idx = nz[:, 1]
            t_idx = nz[:, 2]
            f_idx = b_idx * t_e + t_idx
            p_m = all_p[k_idx, b_idx, t_idx]  # (M, H, W) bool
            j_m, f_m, _ = _compute_jf_from_cached_gt(
                p_m,
                gt_cache.gt_b.index_select(0, f_idx),
                gt_cache.gt_sum.index_select(0, f_idx),
                gt_cache.gt_any.index_select(0, f_idx),
                gt_cache.gt_bmap.index_select(0, f_idx),
                gt_cache.gt_b_sum.index_select(0, f_idx),
                gt_cache.gt_dil.index_select(0, f_idx),
                gt_cache.kernel,
                gt_cache.bound_pix,
            )
            j_out[k_idx, b_idx, t_idx] = j_m
            f_out[k_idx, b_idx, t_idx] = f_m

    return (
        [j_out[i] for i in range(k_cnt)],
        [f_out[i] for i in range(k_cnt)],
        [pred_any_all[i] for i in range(k_cnt)],
    )


@torch.no_grad()
def compute_vos_frame_jf_torch(
    pred: torch.Tensor,
    gt: torch.Tensor,
    *,
    bound_th: float = 0.008,
    gt_cache: GTBoundaryCache | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact batched `(J, F, pred_any, gt_any)` on GPU/CPU using FP32 `F.conv2d` disk dilation.

    Matches CPU `compute_jaccard` + `compute_boundary_f1` (`cv2.dilate`) to `<1e-12` (bit-exact
    contour & disk dilation, FP64 scalar reduction) while running 100% vectorized on CUDA.
    When `gt_cache` is supplied, reuses cached GT boundary & dilation (`2x` fewer conv2ds).

    Args:
        pred, gt: matching `(..., H, W)` bool tensors (or float/uint8 thresholded at `> 0.5`).
        bound_th: DAVIS boundary tolerance fraction (`0.008`) or integer pixel radius (`>= 1.0`).
        gt_cache: optional precomputed `GTBoundaryCache` for `gt`.

    Returns:
        `(j_scores, f_scores, pred_any, gt_any)` with shape `pred.shape[:-2]` (`j`/`f` FP64, `any` bool).
    """
    if pred.shape != gt.shape or pred.ndim < 2:
        raise ValueError(f"Expected matching >=2D tensors, got pred={tuple(pred.shape)} vs gt={tuple(gt.shape)}")
    p_b = pred if pred.dtype == torch.bool else (pred > 0.5)

    lead_shape = p_b.shape[:-2]
    h, w = int(p_b.shape[-2]), int(p_b.shape[-1])
    p_flat = p_b.reshape(-1, h, w)
    n = p_flat.shape[0]
    dev = p_flat.device

    if n == 0:
        empty_f = torch.empty(lead_shape, dtype=torch.float64, device=dev)
        empty_b = torch.empty(lead_shape, dtype=torch.bool, device=dev)
        return empty_f, empty_f, empty_b, empty_b

    if gt_cache is not None and gt_cache.gt_b.shape == p_flat.shape and gt_cache.gt_b.device == dev:
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            j_scores, f_scores, pred_any = _compute_jf_from_cached_gt(
                p_flat,
                gt_cache.gt_b,
                gt_cache.gt_sum,
                gt_cache.gt_any,
                gt_cache.gt_bmap,
                gt_cache.gt_b_sum,
                gt_cache.gt_dil,
                gt_cache.kernel,
                gt_cache.bound_pix,
            )
        return (
            j_scores.reshape(lead_shape),
            f_scores.reshape(lead_shape),
            pred_any.reshape(lead_shape),
            gt_cache.gt_any.reshape(lead_shape),
        )

    g_b = gt if gt.dtype == torch.bool else (gt > 0.5)
    if g_b.device != p_b.device:
        g_b = g_b.to(device=p_b.device, non_blocking=True)
    g_flat = g_b.reshape(-1, h, w)

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        # 1. Exact Region Jaccard (J) in int64 -> float64
        pred_sum = p_flat.sum(dim=(-2, -1), dtype=torch.int64)
        gt_sum = g_flat.sum(dim=(-2, -1), dtype=torch.int64)
        pred_any = pred_sum > 0
        gt_any = gt_sum > 0
        both_empty = (~gt_any) & (~pred_any)
        one_empty = gt_any ^ pred_any

        inter = (p_flat & g_flat).sum(dim=(-2, -1), dtype=torch.int64)
        union = pred_sum + gt_sum - inter
        j_valid = inter.to(torch.float64) / union.clamp(min=1).to(torch.float64)
        j_scores = torch.where(
            both_empty,
            torch.ones_like(j_valid),
            torch.where(one_empty, torch.zeros_like(j_valid), j_valid),
        )

        # 2. Exact DAVIS Boundary F1 (F) via single batched FP32 `F.conv2d` circular disk dilation
        bound_pix = max(1, int(bound_th) if bound_th >= 1.0 else int(math.ceil(bound_th * math.hypot(h, w))))
        fg_bmap = seg2bmap_torch(p_flat)  # (N, H, W) bool
        gt_bmap = seg2bmap_torch(g_flat)  # (N, H, W) bool

        fg_b_sum = fg_bmap.sum(dim=(-2, -1), dtype=torch.int64)
        gt_b_sum = gt_bmap.sum(dim=(-2, -1), dtype=torch.int64)

        # Concatenate fg & gt contours along batch dim for 1 single cuDNN FP32 conv2d launch
        bmaps_f32 = torch.cat([fg_bmap, gt_bmap], dim=0).unsqueeze(1).to(dtype=torch.float32)  # (2N, 1, H, W)
        kernel = _disk_kernel_torch(bound_pix, dev)
        dilated = F.conv2d(bmaps_f32, kernel, padding=bound_pix).squeeze(1) > 0.5  # (2N, H, W) bool
        fg_dil = dilated[:n]
        gt_dil = dilated[n:]

        fg_match = (fg_bmap & gt_dil).sum(dim=(-2, -1), dtype=torch.int64)
        gt_match = (gt_bmap & fg_dil).sum(dim=(-2, -1), dtype=torch.int64)

        precision = fg_match.to(torch.float64) / fg_b_sum.clamp(min=1).to(torch.float64)
        recall = gt_match.to(torch.float64) / gt_b_sum.clamp(min=1).to(torch.float64)
        denom = precision + recall
        f_valid = torch.where(
            denom > 0.0,
            (2.0 * precision * recall) / denom.clamp(min=1e-30),
            torch.zeros_like(denom),
        )

        both_bmap_empty = (fg_b_sum == 0) & (gt_b_sum == 0)
        one_bmap_empty = (fg_b_sum == 0) ^ (gt_b_sum == 0)
        f_nonempty = torch.where(
            both_bmap_empty,
            torch.ones_like(f_valid),
            torch.where(one_bmap_empty, torch.zeros_like(f_valid), f_valid),
        )
        f_scores = torch.where(
            both_empty,
            torch.ones_like(f_valid),
            torch.where(one_empty, torch.zeros_like(f_valid), f_nonempty),
        )

    return (
        j_scores.reshape(lead_shape),
        f_scores.reshape(lead_shape),
        pred_any.reshape(lead_shape),
        gt_any.reshape(lead_shape),
    )


def seg2bmap(seg: np.ndarray) -> np.ndarray:
    """Convert a 2D binary segmentation mask into a 1-pixel contour map.

    Matches official `davis2017-evaluation` (`davis2017/metrics.py::seg2bmap`):
    marks pixels adjacent (8-connected) to any differing label, checking the
    bottom, right, and bottom-right neighbor differences plus their offsets.
    """
    seg_b = np.asarray(seg, dtype=bool)
    if seg_b.ndim != 2:
        raise ValueError(f"Expected 2D mask for seg2bmap, got shape={seg_b.shape}")
    h, w = seg_b.shape
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=bool)

    # Pad bottom and right by repeating the edge pixel so border transitions are exact.
    e = np.zeros((h + 1, w + 1), dtype=bool)
    e[:h, :w] = seg_b
    e[h, :w] = seg_b[h - 1, :]
    e[:h, w] = seg_b[:, w - 1]
    e[h, w] = seg_b[h - 1, w - 1]

    s = e[1:, :w]
    ea = e[:h, 1:]
    se = e[1:, 1:]

    b = (seg_b != s) | (seg_b != ea) | (seg_b != se)
    return b


def compute_jaccard(pred: np.ndarray, gt: np.ndarray) -> float:
    """Compute Region Jaccard (IoU) J for a single 2D binary mask pair."""
    p = np.asarray(pred, dtype=bool)
    g = np.asarray(gt, dtype=bool)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch in compute_jaccard: pred={p.shape} vs gt={g.shape}")
    gt_sum = int(g.sum())
    pred_sum = int(p.sum())
    if gt_sum == 0 and pred_sum == 0:
        return 1.0
    if gt_sum == 0 or pred_sum == 0:
        return 0.0
    inter = int(np.count_nonzero(p & g))
    union = pred_sum + gt_sum - inter
    return float(inter) / float(union) if union > 0 else 1.0


def compute_boundary_f1(
    pred: np.ndarray | torch.Tensor,
    gt: np.ndarray | torch.Tensor,
    bound_th: float = 0.008,
) -> float:
    """Compute DAVIS contour boundary F1-score F for a single 2D binary mask pair.

    Uses GPU float32 `F.conv2d` circular disk dilation automatically when given a CUDA tensor,
    and preserves the exact CPU `cv2.dilate` path for NumPy arrays / CPU tensors.
    """
    if isinstance(pred, torch.Tensor) and pred.is_cuda:
        gt_t = gt if isinstance(gt, torch.Tensor) else torch.as_tensor(gt, device=pred.device)
        _, f_val, _, _ = compute_vos_frame_jf_torch(pred, gt_t, bound_th=bound_th)
        return float(f_val.item())
    if isinstance(gt, torch.Tensor) and gt.is_cuda:
        pred_t = pred if isinstance(pred, torch.Tensor) else torch.as_tensor(pred, device=gt.device)
        _, f_val, _, _ = compute_vos_frame_jf_torch(pred_t, gt, bound_th=bound_th)
        return float(f_val.item())

    p = pred.detach().cpu().numpy().astype(bool) if isinstance(pred, torch.Tensor) else np.asarray(pred, dtype=bool)
    g = gt.detach().cpu().numpy().astype(bool) if isinstance(gt, torch.Tensor) else np.asarray(gt, dtype=bool)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch in compute_boundary_f1: pred={p.shape} vs gt={g.shape}")

    gt_any = bool(g.any())
    pred_any = bool(p.any())
    if not gt_any and not pred_any:
        return 1.0
    if not gt_any or not pred_any:
        return 0.0

    h, w = g.shape
    if bound_th >= 1.0:
        bound_pix = int(bound_th)
    else:
        bound_pix = int(math.ceil(bound_th * math.hypot(h, w)))
    bound_pix = max(1, bound_pix)

    fg_boundary = seg2bmap(p)
    gt_boundary = seg2bmap(g)

    fg_sum = int(fg_boundary.sum())
    gt_sum = int(gt_boundary.sum())
    if fg_sum == 0 and gt_sum == 0:
        return 1.0
    if fg_sum == 0 or gt_sum == 0:
        return 0.0

    kernel = _disk_kernel(bound_pix)
    fg_dil = cv2.dilate(fg_boundary.astype(np.uint8), kernel, iterations=1) > 0
    gt_dil = cv2.dilate(gt_boundary.astype(np.uint8), kernel, iterations=1) > 0

    fg_match = int(np.count_nonzero(fg_boundary & gt_dil))
    gt_match = int(np.count_nonzero(gt_boundary & fg_dil))

    precision = fg_match / float(fg_sum)
    recall = gt_match / float(gt_sum)
    denom = precision + recall
    return float(2.0 * precision * recall / denom) if denom > 0.0 else 0.0


@dataclass
class ClipEvalResult:
    j_mean: float
    f_mean: float
    jf_mean: float
    n_eval_frames: int
    per_frame_j: list[float]
    per_frame_f: list[float]
    early_jf: float | None
    late_jf: float | None
    occ_tp: int
    occ_fp: int
    occ_fn: int
    occ_tn: int
    reappear_j_sum: float
    reappear_count: int


def evaluate_clip_jf(
    pred_masks: np.ndarray,
    gt_masks: np.ndarray,
    valid_frame_mask: np.ndarray | None = None,
    *,
    exclude_first_frame: bool = True,
    bound_th: float = 0.008,
    pred_present: np.ndarray | None = None,
) -> ClipEvalResult:
    """Evaluate J, F, J&F, temporal drift, and occlusion stats for a single `(T, H, W)` clip.

    By default `exclude_first_frame=True` skips `t = 0` (the ground-truth prompt frame)
    so metrics strictly measure temporal propagation / segmentation accuracy on `t = 1..T-1`.
    """
    p = np.asarray(pred_masks, dtype=bool)
    g = np.asarray(gt_masks, dtype=bool)
    if p.ndim != 3 or g.ndim != 3 or p.shape != g.shape:
        raise ValueError(f"Expected matching (T, H, W) masks, got pred={p.shape}, gt={g.shape}")

    t_len = p.shape[0]
    if valid_frame_mask is None:
        valid = np.ones((t_len,), dtype=bool)
    else:
        valid = np.asarray(valid_frame_mask, dtype=bool)
        if valid.shape != (t_len,):
            raise ValueError(f"valid_frame_mask shape {valid.shape} != ({t_len},)")

    start_t = 1 if exclude_first_frame else 0
    per_frame_j: list[float] = []
    per_frame_f: list[float] = []
    eval_indices: list[int] = []

    occ_tp = occ_fp = occ_fn = occ_tn = 0
    reappear_j_sum = 0.0
    reappear_count = 0
    seen_absent = False

    for t in range(start_t, t_len):
        if not valid[t]:
            continue
        gt_t = g[t]
        pred_t = p[t]
        j_t = compute_jaccard(pred_t, gt_t)
        f_t = compute_boundary_f1(pred_t, gt_t, bound_th=bound_th)
        per_frame_j.append(j_t)
        per_frame_f.append(f_t)
        eval_indices.append(t)

        gt_vis = bool(gt_t.any())
        pred_vis = bool(pred_present[t]) if pred_present is not None else bool(pred_t.any())
        if gt_vis and pred_vis:
            occ_tp += 1
        elif (not gt_vis) and pred_vis:
            occ_fp += 1
        elif gt_vis and (not pred_vis):
            occ_fn += 1
        else:
            occ_tn += 1

        if not gt_vis:
            seen_absent = True
        elif seen_absent:
            reappear_j_sum += j_t
            reappear_count += 1

    n_eval = len(per_frame_j)
    if n_eval == 0:
        return ClipEvalResult(
            j_mean=float("nan"),
            f_mean=float("nan"),
            jf_mean=float("nan"),
            n_eval_frames=0,
            per_frame_j=[],
            per_frame_f=[],
            early_jf=None,
            late_jf=None,
            occ_tp=0,
            occ_fp=0,
            occ_fn=0,
            occ_tn=0,
            reappear_j_sum=0.0,
            reappear_count=0,
        )

    j_mean = float(np.mean(per_frame_j))
    f_mean = float(np.mean(per_frame_f))
    jf_mean = 0.5 * (j_mean + f_mean)

    # Temporal drift: split evaluated frames into early half vs late half
    if n_eval >= 2:
        mid = n_eval // 2
        early_jf = 0.5 * (float(np.mean(per_frame_j[:mid])) + float(np.mean(per_frame_f[:mid])))
        late_jf = 0.5 * (float(np.mean(per_frame_j[mid:])) + float(np.mean(per_frame_f[mid:])))
    else:
        early_jf = jf_mean
        late_jf = jf_mean

    return ClipEvalResult(
        j_mean=j_mean,
        f_mean=f_mean,
        jf_mean=jf_mean,
        n_eval_frames=n_eval,
        per_frame_j=per_frame_j,
        per_frame_f=per_frame_f,
        early_jf=early_jf,
        late_jf=late_jf,
        occ_tp=occ_tp,
        occ_fp=occ_fp,
        occ_fn=occ_fn,
        occ_tn=occ_tn,
        reappear_j_sum=reappear_j_sum,
        reappear_count=reappear_count,
    )


@dataclass
class _DatasetStats:
    j_sum: float = 0.0
    f_sum: float = 0.0
    early_jf_sum: float = 0.0
    late_jf_sum: float = 0.0
    n_clips: int = 0
    occ_tp: int = 0
    occ_fp: int = 0
    occ_fn: int = 0
    occ_tn: int = 0
    reappear_j_sum: float = 0.0
    reappear_count: int = 0


class VOSMetricAccumulator:
    """Distributed-safe VOS metric accumulator across datasets (`davis2017`, `sav`, `lvos_v2`, ...).

    Accumulates per-track mean J and F on frames `t = 1..T-1` (strictly excluding `t = 0`).
    Reports both macro-average across datasets (primary headline J&F) and micro-average across clips.
    """

    def __init__(
        self,
        dataset_names: Sequence[str],
        *,
        bound_th: float = 0.008,
        threshold: float = 0.5,
        use_gpu_metrics: bool = True,
    ) -> None:
        self.dataset_names = list(dataset_names)
        self.bound_th = float(bound_th)
        self.threshold = float(threshold)
        self.use_gpu_metrics = bool(use_gpu_metrics)
        self._stats: dict[str, _DatasetStats] = {name: _DatasetStats() for name in self.dataset_names}
        self._ds_name_to_idx: dict[str, int] = {name: i for i, name in enumerate(self.dataset_names)}
        self._gpu_stats: torch.Tensor | None = None
        self._gpu_dirty: bool = False

    def reset(self) -> None:
        for name in self._stats:
            self._stats[name] = _DatasetStats()
        self._gpu_stats = None
        self._gpu_dirty = False

    def _ensure_gpu_stats(self, device: torch.device) -> torch.Tensor:
        n_ds = max(1, len(self.dataset_names))
        if (
            self._gpu_stats is not None
            and self._gpu_stats.is_inference()
            and not torch.is_inference_mode_enabled()
        ):
            self._gpu_stats = self._gpu_stats.clone()
        if self._gpu_stats is None or self._gpu_stats.device != device:
            new_buf = torch.zeros((n_ds, 11), dtype=torch.float64, device=device)
            if self._gpu_stats is not None and self._gpu_dirty:
                old_n = min(self._gpu_stats.shape[0], n_ds)
                new_buf[:old_n].copy_(self._gpu_stats[:old_n].to(device=device))
            self._gpu_stats = new_buf
        elif self._gpu_stats.shape[0] < n_ds:
            new_buf = torch.zeros((n_ds, 11), dtype=torch.float64, device=device)
            new_buf[: self._gpu_stats.shape[0]].copy_(self._gpu_stats)
            self._gpu_stats = new_buf
        return self._gpu_stats

    def _flush_gpu_stats_to_cpu(self) -> None:
        if self._gpu_stats is None or not self._gpu_dirty:
            return
        rows = self._gpu_stats.detach().cpu().tolist()
        for i, name in enumerate(self.dataset_names):
            if i >= len(rows):
                break
            r = rows[i]
            if r[4] == 0.0 and r[5] == 0.0 and r[6] == 0.0 and r[7] == 0.0 and r[8] == 0.0:
                continue
            st = self._stats.setdefault(name, _DatasetStats())
            st.j_sum += float(r[0])
            st.f_sum += float(r[1])
            st.early_jf_sum += float(r[2])
            st.late_jf_sum += float(r[3])
            st.n_clips += int(round(r[4]))
            st.occ_tp += int(round(r[5]))
            st.occ_fp += int(round(r[6]))
            st.occ_fn += int(round(r[7]))
            st.occ_tn += int(round(r[8]))
            st.reappear_j_sum += float(r[9])
            st.reappear_count += int(round(r[10]))
        self._gpu_stats = None
        self._gpu_dirty = False

    def _resolve_ds_ids_tensor(
        self,
        dataset_ids: torch.Tensor | Sequence[int] | Sequence[str],
        device: torch.device,
    ) -> torch.Tensor:
        if isinstance(dataset_ids, torch.Tensor):
            return dataset_ids.detach().to(device=device, dtype=torch.long, non_blocking=True)
        idx_list: list[int] = []
        for entry in dataset_ids:
            if isinstance(entry, str):
                idx = self._ds_name_to_idx.get(entry)
                if idx is None:
                    idx = len(self.dataset_names)
                    self.dataset_names.append(entry)
                    self._ds_name_to_idx[entry] = idx
                    self._stats[entry] = _DatasetStats()
                idx_list.append(idx)
            else:
                idx_list.append(int(entry))
        return torch.tensor(idx_list, dtype=torch.long, device=device)

    @torch.no_grad()
    def update_batch_from_jf(
        self,
        j_gpu: torch.Tensor,
        f_gpu: torch.Tensor,
        gt_any_gpu: torch.Tensor,
        pred_vis_gpu: torch.Tensor,
        dataset_ids: torch.Tensor | Sequence[int] | Sequence[str],
        *,
        valid_frame_mask: torch.Tensor | np.ndarray | None = None,
        is_pad: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        """Zero-sync GPU-resident accumulation from precomputed `(B, T_eval)` `(J, F, gt_any, pred_vis)`.

        Strictly bit-exact in `float64` with `_accumulate_clip_frames` across arbitrary `valid_frame_mask`
        patterns, `is_pad`, occlusion confusion counts, and post-absence reappearance J (`#563` Fix 1D).
        """
        bsz, t_eval = int(j_gpu.shape[0]), int(j_gpu.shape[1])
        if bsz == 0 or t_eval == 0:
            return
        dev = j_gpu.device
        ds_ids_t = self._resolve_ds_ids_tensor(dataset_ids, dev)
        gpu_stats = self._ensure_gpu_stats(dev)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            j64 = j_gpu.to(dtype=torch.float64)
            f64 = f_gpu.to(dtype=torch.float64)
            gt_b = gt_any_gpu.to(device=dev, dtype=torch.bool)
            pr_b = pred_vis_gpu.to(device=dev, dtype=torch.bool)

            if valid_frame_mask is None:
                v_m = torch.ones((bsz, t_eval), dtype=torch.bool, device=dev)
            else:
                vt = (
                    valid_frame_mask.detach().to(device=dev, dtype=torch.bool, non_blocking=True)
                    if isinstance(valid_frame_mask, torch.Tensor)
                    else torch.as_tensor(valid_frame_mask, dtype=torch.bool, device=dev)
                )
                v_m = vt[:, 1:] if vt.shape[1] == t_eval + 1 else vt[:, :t_eval]

            if is_pad is None:
                not_pad = torch.ones((bsz,), dtype=torch.bool, device=dev)
            else:
                pt = (
                    is_pad.detach().to(device=dev, dtype=torch.bool, non_blocking=True)
                    if isinstance(is_pad, torch.Tensor)
                    else torch.as_tensor(is_pad, dtype=torch.bool, device=dev)
                )
                not_pad = ~pt

            v_f = v_m.to(dtype=torch.float64)
            n_eval = v_m.sum(dim=1, dtype=torch.int64)  # (B,)
            active = not_pad & (n_eval > 0)
            act_f = active.to(dtype=torch.float64)
            n_eval_safe = n_eval.clamp(min=1).to(dtype=torch.float64)

            j_mean = (j64 * v_f).sum(dim=1) / n_eval_safe
            f_mean = (f64 * v_f).sum(dim=1) / n_eval_safe
            jf_mean = 0.5 * (j_mean + f_mean)

            # Exact compacted-valid early/late split matching `_accumulate_clip_frames` (even with gaps!)
            valid_rank = v_m.to(dtype=torch.int64).cumsum(dim=1) - 1  # (B, Te), 0-indexed among valid
            mid = torch.div(n_eval, 2, rounding_mode="floor")         # (B,)
            late_n = n_eval - mid                                     # (B,)
            is_early = (v_m & (valid_rank < mid.unsqueeze(1))).to(dtype=torch.float64)
            is_late = (v_m & (valid_rank >= mid.unsqueeze(1))).to(dtype=torch.float64)
            mid_safe = mid.clamp(min=1).to(dtype=torch.float64)
            late_safe = late_n.clamp(min=1).to(dtype=torch.float64)
            early_2 = 0.5 * (((j64 * is_early).sum(dim=1) / mid_safe) + ((f64 * is_early).sum(dim=1) / mid_safe))
            late_2 = 0.5 * (((j64 * is_late).sum(dim=1) / late_safe) + ((f64 * is_late).sum(dim=1) / late_safe))
            ge2 = n_eval >= 2
            early_jf = torch.where(ge2, early_2, jf_mean)
            late_jf = torch.where(ge2, late_2, jf_mean)

            occ_tp = (v_m & gt_b & pr_b).sum(dim=1).to(dtype=torch.float64)
            occ_fp = (v_m & (~gt_b) & pr_b).sum(dim=1).to(dtype=torch.float64)
            occ_fn = (v_m & gt_b & (~pr_b)).sum(dim=1).to(dtype=torch.float64)
            occ_tn = (v_m & (~gt_b) & (~pr_b)).sum(dim=1).to(dtype=torch.float64)

            seen_absent = (v_m & (~gt_b)).to(dtype=torch.int64).cumsum(dim=1) > 0
            is_reappear = v_m & gt_b & seen_absent
            reapp_j_sum = (j64 * is_reappear.to(dtype=torch.float64)).sum(dim=1)
            reapp_cnt = is_reappear.sum(dim=1).to(dtype=torch.float64)

            clip_stats = torch.stack(
                [
                    j_mean,
                    f_mean,
                    early_jf,
                    late_jf,
                    torch.ones_like(j_mean),
                    occ_tp,
                    occ_fp,
                    occ_fn,
                    occ_tn,
                    reapp_j_sum,
                    reapp_cnt,
                ],
                dim=1,
            ) * act_f.unsqueeze(1)  # (B, 11)
            gpu_stats.index_add_(0, ds_ids_t, clip_stats)
            self._gpu_dirty = True

    def _accumulate_clip_frames(
        self,
        ds_name: str,
        j_vals: Sequence[float],
        f_vals: Sequence[float],
        gt_vis_vals: Sequence[bool],
        pred_vis_vals: Sequence[bool],
        valid_vals: Sequence[bool] | None,
    ) -> None:
        per_frame_j: list[float] = []
        per_frame_f: list[float] = []
        occ_tp = occ_fp = occ_fn = occ_tn = 0
        reappear_j_sum = 0.0
        reappear_count = 0
        seen_absent = False

        for idx in range(len(j_vals)):
            if valid_vals is not None and not valid_vals[idx]:
                continue
            j_t = float(j_vals[idx])
            f_t = float(f_vals[idx])
            per_frame_j.append(j_t)
            per_frame_f.append(f_t)
            gt_v = bool(gt_vis_vals[idx])
            pr_v = bool(pred_vis_vals[idx])
            if gt_v and pr_v:
                occ_tp += 1
            elif (not gt_v) and pr_v:
                occ_fp += 1
            elif gt_v and (not pr_v):
                occ_fn += 1
            else:
                occ_tn += 1

            if not gt_v:
                seen_absent = True
            elif seen_absent:
                reappear_j_sum += j_t
                reappear_count += 1

        n_eval = len(per_frame_j)
        if n_eval == 0:
            return
        j_mean = sum(per_frame_j) / n_eval
        f_mean = sum(per_frame_f) / n_eval
        jf_mean = 0.5 * (j_mean + f_mean)
        if n_eval >= 2:
            mid = n_eval // 2
            early_jf = 0.5 * ((sum(per_frame_j[:mid]) / mid) + (sum(per_frame_f[:mid]) / mid))
            late_n = n_eval - mid
            late_jf = 0.5 * ((sum(per_frame_j[mid:]) / late_n) + (sum(per_frame_f[mid:]) / late_n))
        else:
            early_jf = jf_mean
            late_jf = jf_mean

        if ds_name not in self._stats:
            self._stats[ds_name] = _DatasetStats()
            self.dataset_names.append(ds_name)
        st = self._stats[ds_name]
        st.j_sum += j_mean
        st.f_sum += f_mean
        st.early_jf_sum += early_jf
        st.late_jf_sum += late_jf
        st.n_clips += 1
        st.occ_tp += occ_tp
        st.occ_fp += occ_fp
        st.occ_fn += occ_fn
        st.occ_tn += occ_tn
        st.reappear_j_sum += reappear_j_sum
        st.reappear_count += reappear_count

    def update_batch(
        self,
        mask_logits_or_probs: torch.Tensor | np.ndarray,
        target_masks: torch.Tensor | np.ndarray,
        dataset_ids: torch.Tensor | Sequence[int] | Sequence[str],
        *,
        valid_frame_mask: torch.Tensor | np.ndarray | None = None,
        occ_logits: torch.Tensor | np.ndarray | None = None,
        is_pad: torch.Tensor | np.ndarray | None = None,
        from_logits: bool = True,
        gt_cache: GTBoundaryCache | None = None,
    ) -> None:
        """Update metrics with a batch `(B, T, 1, H, W)` or `(B, T, H, W)`.

        Fast path: when `mask_logits_or_probs` is a CUDA tensor and `use_gpu_metrics=True`,
        runs batched GPU float32 `F.conv2d` contour-F + Jaccard strictly on frames `t=1..T-1`
        and accumulates directly into GPU-resident `float64` counters with ZERO D2H syncs!
        """
        # --- Fast zero-sync vectorized CUDA float32 F.conv2d + GPU-resident accumulation path ---
        if self.use_gpu_metrics and isinstance(mask_logits_or_probs, torch.Tensor) and mask_logits_or_probs.is_cuda:
            with torch.no_grad():
                pred_t = mask_logits_or_probs.detach()
                if pred_t.ndim == 5:
                    pred_t = pred_t[:, :, 0]
                bsz, t_len = int(pred_t.shape[0]), int(pred_t.shape[1])
                if t_len <= 1 or bsz == 0:
                    return

                # Keep the fixed batch dimension `bsz` (do NOT slice out `is_pad` before conv2d)
                # so cuDNN never sees a new tail batch size and never triggers a tail-batch plan rebuild!
                pred_eval = pred_t[:, 1:]
                if pred_eval.dtype == torch.bool:
                    pred_b = pred_eval
                elif from_logits:
                    logit_th = math.log(self.threshold / max(1e-7, 1.0 - self.threshold))
                    pred_b = pred_eval > logit_th
                else:
                    pred_b = pred_eval > self.threshold

                if isinstance(target_masks, torch.Tensor):
                    gt_t = target_masks.detach()
                    if gt_t.ndim == 5:
                        gt_t = gt_t[:, :, 0]
                    if gt_t.device != pred_t.device:
                        gt_t = gt_t.to(device=pred_t.device, non_blocking=True)
                else:
                    gt_arr = np.asarray(target_masks)
                    if gt_arr.ndim == 5:
                        gt_arr = gt_arr[:, :, 0]
                    gt_t = torch.from_numpy(gt_arr).to(device=pred_t.device, non_blocking=True)

                gt_eval = gt_t[:, 1:]
                gt_b = gt_eval if gt_eval.dtype == torch.bool else (gt_eval > 0.5)

                j_gpu, f_gpu, pred_any_gpu, gt_any_gpu = compute_vos_frame_jf_torch(
                    pred_b, gt_b, bound_th=self.bound_th, gt_cache=gt_cache
                )

                if occ_logits is not None:
                    if isinstance(occ_logits, torch.Tensor):
                        occ_t = occ_logits.detach()
                        if occ_t.ndim == 3:
                            occ_t = occ_t[:, :, 0]
                        if occ_t.device != pred_t.device:
                            occ_t = occ_t.to(device=pred_t.device, non_blocking=True)
                        pred_vis_gpu = occ_t[:, 1:] > 0.0
                    else:
                        occ_arr = np.asarray(occ_logits)
                        if occ_arr.ndim == 3:
                            occ_arr = occ_arr[:, :, 0]
                        pred_vis_gpu = torch.as_tensor(occ_arr[:, 1:] > 0.0, dtype=torch.bool, device=pred_t.device)
                else:
                    pred_vis_gpu = pred_any_gpu

                self.update_batch_from_jf(
                    j_gpu,
                    f_gpu,
                    gt_any_gpu,
                    pred_vis_gpu,
                    dataset_ids,
                    valid_frame_mask=valid_frame_mask,
                    is_pad=is_pad,
                )
                return

        pad_np: np.ndarray | None = None
        if is_pad is not None:
            pad_np = (
                is_pad.detach().cpu().numpy().astype(bool)
                if isinstance(is_pad, torch.Tensor)
                else np.asarray(is_pad, dtype=bool)
            )

        if isinstance(dataset_ids, torch.Tensor):
            ds_list: list[Any] = dataset_ids.detach().cpu().tolist()
        else:
            ds_list = list(dataset_ids)

        # --- Exact CPU fallback path (`cv2.dilate` / `evaluate_clip_jf`) ---
        if isinstance(mask_logits_or_probs, torch.Tensor):
            pred_t = mask_logits_or_probs.detach()
            if pred_t.ndim == 5:
                pred_t = pred_t[:, :, 0]
            if from_logits:
                logit_th = math.log(self.threshold / max(1e-7, 1.0 - self.threshold))
                pred_np = (pred_t > logit_th).cpu().numpy()
            else:
                pred_np = (pred_t > self.threshold).cpu().numpy()
        else:
            pred_arr = np.asarray(mask_logits_or_probs)
            if pred_arr.ndim == 5:
                pred_arr = pred_arr[:, :, 0]
            if from_logits and pred_arr.dtype != bool:
                logit_th = math.log(self.threshold / max(1e-7, 1.0 - self.threshold))
                pred_np = pred_arr > logit_th
            else:
                pred_np = pred_arr > self.threshold if pred_arr.dtype != bool else pred_arr

        if isinstance(target_masks, torch.Tensor):
            gt_t = target_masks.detach()
            if gt_t.ndim == 5:
                gt_t = gt_t[:, :, 0]
            gt_np = (gt_t > 0.5).cpu().numpy()
        else:
            gt_arr = np.asarray(target_masks)
            if gt_arr.ndim == 5:
                gt_arr = gt_arr[:, :, 0]
            gt_np = gt_arr > 0.5 if gt_arr.dtype != bool else gt_arr

        valid_np: np.ndarray | None = None
        if valid_frame_mask is not None:
            valid_np = (
                valid_frame_mask.detach().cpu().numpy().astype(bool)
                if isinstance(valid_frame_mask, torch.Tensor)
                else np.asarray(valid_frame_mask, dtype=bool)
            )

        occ_pred_np: np.ndarray | None = None
        if occ_logits is not None:
            if isinstance(occ_logits, torch.Tensor):
                occ_t = occ_logits.detach()
                if occ_t.ndim == 3:
                    occ_t = occ_t[:, :, 0]
                occ_pred_np = (occ_t > 0.0).cpu().numpy()
            else:
                occ_arr = np.asarray(occ_logits)
                if occ_arr.ndim == 3:
                    occ_arr = occ_arr[:, :, 0]
                occ_pred_np = occ_arr > 0.0

        bsz = pred_np.shape[0]
        for b in range(bsz):
            if pad_np is not None and pad_np[b]:
                continue
            ds_entry = ds_list[b]
            ds_name = ds_entry if isinstance(ds_entry, str) else self.dataset_names[int(ds_entry)]
            if ds_name not in self._stats:
                self._stats[ds_name] = _DatasetStats()
                self.dataset_names.append(ds_name)

            res = evaluate_clip_jf(
                pred_np[b],
                gt_np[b],
                valid_np[b] if valid_np is not None else None,
                exclude_first_frame=True,
                bound_th=self.bound_th,
                pred_present=occ_pred_np[b] if occ_pred_np is not None else None,
            )
            if res.n_eval_frames == 0:
                continue
            st = self._stats[ds_name]
            st.j_sum += res.j_mean
            st.f_sum += res.f_mean
            st.early_jf_sum += res.early_jf if res.early_jf is not None else res.jf_mean
            st.late_jf_sum += res.late_jf if res.late_jf is not None else res.jf_mean
            st.n_clips += 1
            st.occ_tp += res.occ_tp
            st.occ_fp += res.occ_fp
            st.occ_fn += res.occ_fn
            st.occ_tn += res.occ_tn
            st.reappear_j_sum += res.reappear_j_sum
            st.reappear_count += res.reappear_count

    def _pack_stats_tensor(self, names: Sequence[str], device: torch.device) -> torch.Tensor:
        """Pack combined CPU `_stats` + GPU `_gpu_stats` into `(len(names), 11)` float64 tensor."""
        buf = torch.zeros((len(names), 11), dtype=torch.float64, device=device)
        for i, name in enumerate(names):
            st = self._stats.get(name)
            if st is not None and (st.n_clips > 0 or st.occ_tp or st.occ_fp or st.occ_fn or st.occ_tn):
                buf[i, 0] = st.j_sum
                buf[i, 1] = st.f_sum
                buf[i, 2] = st.early_jf_sum
                buf[i, 3] = st.late_jf_sum
                buf[i, 4] = float(st.n_clips)
                buf[i, 5] = float(st.occ_tp)
                buf[i, 6] = float(st.occ_fp)
                buf[i, 7] = float(st.occ_fn)
                buf[i, 8] = float(st.occ_tn)
                buf[i, 9] = st.reappear_j_sum
                buf[i, 10] = float(st.reappear_count)
        if self._gpu_stats is not None and self._gpu_dirty:
            g_src = self._gpu_stats if self._gpu_stats.device == device else self._gpu_stats.to(device=device)
            for i, name in enumerate(names):
                g_idx = self._ds_name_to_idx.get(name)
                if g_idx is not None and g_idx < g_src.shape[0]:
                    buf[i].add_(g_src[g_idx])
        return buf

    def _unpack_stats_rows(self, names: Sequence[str], rows: Sequence[Sequence[float]]) -> None:
        for i, name in enumerate(names):
            row = rows[i]
            self._stats[name] = _DatasetStats(
                j_sum=float(row[0]),
                f_sum=float(row[1]),
                early_jf_sum=float(row[2]),
                late_jf_sum=float(row[3]),
                n_clips=int(round(row[4])),
                occ_tp=int(round(row[5])),
                occ_fp=int(round(row[6])),
                occ_fn=int(round(row[7])),
                occ_tn=int(round(row[8])),
                reappear_j_sum=float(row[9]),
                reappear_count=int(round(row[10])),
            )
        self._gpu_stats = None
        self._gpu_dirty = False

    def sync_distributed(self, device: torch.device | str | None = None) -> None:
        """All-reduce accumulated counters across DDP ranks (merges GPU-resident counters with 1 sync)."""
        if not (dist.is_available() and dist.is_initialized()):
            self._flush_gpu_stats_to_cpu()
            return
        dev = torch.device(device) if device is not None else (
            torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        )
        names = sorted(self._stats.keys())
        buf = self._pack_stats_tensor(names, dev)
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        self._unpack_stats_rows(names, buf.cpu().tolist())

    @staticmethod
    def sync_many_distributed(
        accs: Sequence["VOSMetricAccumulator"],
        device: torch.device | str | None = None,
    ) -> None:
        """Batched all-reduce + single D2H transfer for `K` accumulators (`18 -> 1` collectives, `#563` 1D)."""
        if not accs:
            return
        dev = torch.device(device) if device is not None else (
            torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        )
        names = sorted({name for acc in accs for name in acc._stats.keys()})
        if not names:
            return
        stacked = torch.stack([acc._pack_stats_tensor(names, dev) for acc in accs], dim=0)  # (K, N_ds, 11)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stacked, op=dist.ReduceOp.SUM)
        cpu_all = stacked.cpu().tolist()
        for acc, rows in zip(accs, cpu_all):
            acc._unpack_stats_rows(names, rows)

    def summarize(self) -> dict[str, Any]:
        """Return full metric summary dictionary (macro & micro J, F, J&F, per-dataset, occlusion)."""
        self._flush_gpu_stats_to_cpu()
        per_dataset: dict[str, dict[str, Any]] = {}
        macro_js: list[float] = []
        macro_fs: list[float] = []
        tot_j = tot_f = tot_early = tot_late = 0.0
        tot_clips = 0
        tp = fp = fn = tn = 0
        reapp_j = 0.0
        reapp_n = 0

        for name in sorted(self._stats.keys()):
            st = self._stats[name]
            if st.n_clips == 0:
                continue
            j_val = st.j_sum / st.n_clips
            f_val = st.f_sum / st.n_clips
            jf_val = 0.5 * (j_val + f_val)
            early_val = st.early_jf_sum / st.n_clips
            late_val = st.late_jf_sum / st.n_clips
            occ_tot = st.occ_tp + st.occ_fp + st.occ_fn + st.occ_tn
            occ_acc = (st.occ_tp + st.occ_tn) / occ_tot if occ_tot > 0 else 1.0
            occ_f1_den = 2 * st.occ_tp + st.occ_fp + st.occ_fn
            occ_f1 = (2 * st.occ_tp) / occ_f1_den if occ_f1_den > 0 else 1.0

            per_dataset[name] = {
                "n_clips": st.n_clips,
                "J": round(j_val, 6),
                "F": round(f_val, 6),
                "JF": round(jf_val, 6),
                "early_JF": round(early_val, 6),
                "late_JF": round(late_val, 6),
                "temporal_drift": round(late_val - early_val, 6),
                "occ_acc": round(occ_acc, 6),
                "occ_f1": round(occ_f1, 6),
                "reappear_J": round(st.reappear_j_sum / st.reappear_count, 6) if st.reappear_count > 0 else None,
                "reappear_frames": st.reappear_count,
            }
            macro_js.append(j_val)
            macro_fs.append(f_val)
            tot_j += st.j_sum
            tot_f += st.f_sum
            tot_early += st.early_jf_sum
            tot_late += st.late_jf_sum
            tot_clips += st.n_clips
            tp += st.occ_tp
            fp += st.occ_fp
            fn += st.occ_fn
            tn += st.occ_tn
            reapp_j += st.reappear_j_sum
            reapp_n += st.reappear_count

        macro_j = float(np.mean(macro_js)) if macro_js else 0.0
        macro_f = float(np.mean(macro_fs)) if macro_fs else 0.0
        macro_jf = 0.5 * (macro_j + macro_f)
        micro_j = tot_j / tot_clips if tot_clips > 0 else 0.0
        micro_f = tot_f / tot_clips if tot_clips > 0 else 0.0
        micro_jf = 0.5 * (micro_j + micro_f)
        early_jf = tot_early / tot_clips if tot_clips > 0 else 0.0
        late_jf = tot_late / tot_clips if tot_clips > 0 else 0.0
        occ_tot = tp + fp + fn + tn
        occ_acc = (tp + tn) / occ_tot if occ_tot > 0 else 1.0
        occ_f1_den = 2 * tp + fp + fn
        occ_f1 = (2 * tp) / occ_f1_den if occ_f1_den > 0 else 1.0

        pretty_map = {"davis2017": "DAVIS17", "sav": "SA-V", "lvos_v2": "LVOS_v2"}
        summary: dict[str, Any] = {
            "J": round(macro_j, 6),
            "F": round(macro_f, 6),
            "J_and_F": round(macro_jf, 6),
            "macro_J": round(macro_j, 6),
            "macro_F": round(macro_f, 6),
            "macro_JF": round(macro_jf, 6),
            "micro_J": round(micro_j, 6),
            "micro_F": round(micro_f, 6),
            "micro_JF": round(micro_jf, 6),
            "total_clips": tot_clips,
            "early_JF": round(early_jf, 6),
            "late_JF": round(late_jf, 6),
            "temporal_drift": round(late_jf - early_jf, 6),
            "occ_acc": round(occ_acc, 6),
            "occ_f1": round(occ_f1, 6),
            "reappear_J": round(reapp_j / reapp_n, 6) if reapp_n > 0 else None,
            "reappear_frames": reapp_n,
            "per_dataset": per_dataset,
        }
        for raw_k, pretty_k in pretty_map.items():
            if raw_k in per_dataset:
                summary[pretty_k] = per_dataset[raw_k]["JF"]
        return summary


def compute_vos_jf_metrics(
    mask_logits_or_probs: torch.Tensor | np.ndarray,
    target_masks: torch.Tensor | np.ndarray,
    *,
    dataset_ids: torch.Tensor | Sequence[int] | Sequence[str] | None = None,
    dataset_names: Sequence[str] | None = None,
    valid_frame_mask: torch.Tensor | np.ndarray | None = None,
    occ_logits: torch.Tensor | np.ndarray | None = None,
    is_pad: torch.Tensor | np.ndarray | None = None,
    from_logits: bool = True,
    bound_th: float = 0.008,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """One-shot batch/dataset VOS metric computation returning J, F, J_and_F, per-dataset, occ_acc."""
    bsz = mask_logits_or_probs.shape[0]
    if dataset_ids is None:
        ds_names = list(dataset_names) if dataset_names else ["default"]
        ds_ids: Any = [0] * bsz
    else:
        ds_names = list(dataset_names) if dataset_names else []
        ds_ids = dataset_ids
    acc = VOSMetricAccumulator(ds_names, bound_th=bound_th, threshold=threshold)
    acc.update_batch(
        mask_logits_or_probs,
        target_masks,
        ds_ids,
        valid_frame_mask=valid_frame_mask,
        occ_logits=occ_logits,
        is_pad=is_pad,
        from_logits=from_logits,
    )
    return acc.summarize()


def _morphological_boundary_band(targets: torch.Tensor, radius: int = 2) -> torch.Tensor:
    """Compute a differentiable-free morphological GT boundary band `[0, 1]` via max_pool2d.

    `targets`: `(N, 1, H, W)` float32 in `{0, 1}`. Returns `(N, 1, H, W)` float32 binary band.
    """
    k = 2 * max(1, int(radius)) + 1
    dilated = F.max_pool2d(targets, kernel_size=k, stride=1, padding=radius)
    eroded = -F.max_pool2d(-targets, kernel_size=k, stride=1, padding=radius)
    return (dilated - eroded).clamp_(0.0, 1.0)


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Exact Lovász extension gradient of Jaccard error (Berman et al., CVPR 2018)."""
    gts = gt_sorted.sum(dim=-1, keepdim=True)
    intersection = gts - gt_sorted.cumsum(dim=-1)
    union = gts + (1.0 - gt_sorted).cumsum(dim=-1)
    jaccard = 1.0 - intersection / union.clamp(min=1.0)
    jaccard_prev = F.pad(jaccard[..., :-1], (1, 0), value=0.0)
    return jaccard - jaccard_prev


def _sampled_lovasz_hinge_visible(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor | None,
    n_pts: int = 16384,
    *,
    error_ordered: bool = True,
) -> torch.Tensor:
    """FG-guaranteed + error-ordered hardest-FP + uniform sampled symmetric Lovász-Hinge per frame `(N,)` (FP32, zero D2H sync).

    Guarantees 100% inclusion of GT foreground pixels up to `n_pts // 4` (prioritizing hardest
    FNs when `n_fg > k_fg`), `n_pts // 2` hardest background/distractor false positives (using
    exact signed Lovász error ordering `(1 - 2y) * z` when `error_ordered=True`), and
    `n_pts // 4` deduplicated uniform pixels, with exact zero gradient on ignored (`valid == 0`)
    pixels. Reuses a single scratch score buffer in-place to minimize HBM traffic on B300.
    """
    n_frames, hw = logits.shape
    k_total = min(int(n_pts), hw)

    if k_total >= hw:
        z = logits
        y = targets
        v = valid
    else:
        k_fg = max(1, k_total // 4)
        k_bg = max(1, k_total // 2)
        k_uni = max(0, k_total - k_fg - k_bg)
        with torch.no_grad():
            # Single reusable score buffer:
            #   - VOSLoss v2.3 (`error_ordered=True`): (1 - 2y)*z + 0.25*U(0,1) + 1e4*targets
            #     FG (y=1): prioritizes -z (hard FNs); BG (y=0): prioritizes +z (confident FP distractors!).
            #   - Legacy (`error_ordered=False`): -|z| + 0.25*U(0,1) + 1e4*targets
            score = torch.rand_like(logits)
            score.mul_(0.25)
            if error_ordered:
                score.addcmul_(1.0 - 2.0 * targets, logits)
            else:
                score.sub_(logits.abs())
            score.add_(targets, alpha=1e4)
            if valid is not None:
                score.masked_fill_(valid <= 0.5, -1e9)
            idx_fg = torch.topk(score, k=k_fg, dim=-1, largest=True, sorted=False).indices

            # Flip priority in-place from FG (+1e4) to BG (0 vs -1e4) and mask picked FG to -1e9
            score.add_(targets, alpha=-2e4)
            score.scatter_(1, idx_fg, -1e9)
            idx_bg = torch.topk(score, k=k_bg, dim=-1, largest=True, sorted=False).indices

            if k_uni > 0:
                score.scatter_(1, idx_bg, -1e9)
                idx_uni = torch.randint(0, hw, (n_frames, k_uni), device=logits.device)
                idx = torch.cat([idx_fg, idx_bg, idx_uni], dim=1)
                # Entries masked to -1e9 (invalid or already in Pool 1/2) have score < -5e8
                uni_fresh = (score.gather(1, idx_uni) > -5e8).to(dtype=torch.float32)
                if valid is None:
                    v = torch.cat(
                        [
                            torch.ones((n_frames, k_fg + k_bg), dtype=torch.float32, device=logits.device),
                            uni_fresh,
                        ],
                        dim=1,
                    )
                else:
                    v = valid.gather(1, idx)
                    v = torch.cat([v[:, : k_fg + k_bg], v[:, k_fg + k_bg :] * uni_fresh], dim=1)
            else:
                idx = torch.cat([idx_fg, idx_bg], dim=1)
                v = None if valid is None else valid.gather(1, idx)

        z = logits.gather(1, idx)
        y = targets.gather(1, idx)

    def _one_side(z_s: torch.Tensor, y_s: torch.Tensor, v_s: torch.Tensor | None) -> torch.Tensor:
        signs = 2.0 * y_s - 1.0
        raw_err = 1.0 - z_s * signs
        if v_s is not None:
            # Ignored pixels get detached -1e9 -> sort strictly LAST, relu(-1e9)=0, exact 0 grad!
            errors = torch.where(v_s > 0.5, raw_err, torch.full_like(raw_err, -1e9))
            err_sorted, perm = torch.sort(errors, dim=-1, descending=True)
            y_sorted = y_s.gather(1, perm) * v_s.gather(1, perm)
        else:
            err_sorted, perm = torch.sort(raw_err, dim=-1, descending=True)
            y_sorted = y_s.gather(1, perm)
        grad = _lovasz_grad(y_sorted)
        return (F.relu(err_sorted) * grad).sum(dim=-1)

    return 0.5 * (_one_side(z, y, v) + _one_side(-z, 1.0 - y, v))


def _normalize_corr_prob_map(
    p: torch.Tensor,
    bsz: int,
    t_len: int,
    n_tok: int | None = None,
) -> tuple[torch.Tensor, tuple[int, int] | None]:
    """Normalize `(B, T|T-1, [1,] Hp, Wp)` or `(B, T|T-1, N)` probability map to `(B, T-1, N)` FP32."""
    pf = p.float()
    hw_out: tuple[int, int] | None = None
    if pf.ndim == 5:
        if pf.shape[2] != 1:
            pf = pf[:, :, :1]
        hw_out = (int(pf.shape[-2]), int(pf.shape[-1]))
        pf = pf.squeeze(2).reshape(pf.shape[0], pf.shape[1], hw_out[0] * hw_out[1])
    elif pf.ndim == 4:
        hw_out = (int(pf.shape[-2]), int(pf.shape[-1]))
        pf = pf.reshape(pf.shape[0], pf.shape[1], hw_out[0] * hw_out[1])
    elif pf.ndim == 3:
        pass
    else:
        raise ValueError(f"Unsupported corr_aux probability tensor shape {tuple(pf.shape)}")
    if pf.shape[0] != bsz:
        raise ValueError(f"Batch mismatch in corr_aux probability map: {pf.shape[0]} vs {bsz}")
    if pf.shape[1] == t_len:
        pf = pf[:, 1:]
    elif pf.shape[1] != t_len - 1:
        raise ValueError(f"Temporal mismatch in corr_aux probability map: {pf.shape[1]} vs T={t_len}")
    if n_tok is not None and pf.shape[-1] != n_tok:
        raise ValueError(f"Token count mismatch in corr_aux probability map: {pf.shape[-1]} vs {n_tok}")
    return pf, hw_out


def compute_corr_aux_loss(
    corr_aux_dict: dict[str, Any] | Sequence[Any] | None,
    target_masks: torch.Tensor,
    gt_vis: torch.Tensor | None = None,
    *,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    eps: float = 1e-5,
    dice_eps: float = 1.0,
    return_denom: bool = False,
) -> Any:
    """Gen 5 (`R5-4`) free-transpose bidirectional cost-volume auxiliary loss (FP32, zero D2H syncs).

    Supervises `AllPairsAnchorCostVolume[V2]` cost-volume outputs strictly on visible propagation
    frames (`gt_vis == 1`, `t = 1..T-1`) using BCE + Soft Dice:
      - Forward warp (`t -> 0`): `A_{t->0} m_0 ~= y_t`
      - Backward warp (`0 -> t`): `A_{0->t}^T y_t ~= m_0` (free transpose softmax on `sim`!)

    Supports both full similarity tensors (`sim` of shape `(B, T|T-1, N, N)` or `(B, T|T-1, N, N+1)`
    with optional dustbin column) and Flash-style precomputed probability maps (`p_fwd`, optional
    `p_bwd`), provided via:
      - Nested per-stage dict: `{"in": {"sim": ..., "hw": (Hp, Wp)}, "mid": {"p_fwd": ..., "p_bwd": ...}}`
      - Flat per-stage sim dict: `{"in": sim_in, "mid": sim_mid}`
      - Single-stage dict: `{"sim": ..., "p_fwd": ..., "p_bwd": ..., "hw": (Hp, Wp)}`
      - Sequence of stage dicts or sim tensors: `[stage_in, stage_mid]`
    """
    with torch.amp.autocast(device_type=target_masks.device.type, enabled=False):
        targets = target_masks.float()
        if targets.ndim == 4:
            targets = targets.unsqueeze(2)
        bsz, t_len, _, h, w = targets.shape
        device = targets.device
        zero = torch.zeros((), dtype=torch.float32, device=device)
        if not corr_aux_dict or t_len <= 1:
            return (zero, zero) if return_denom else zero

        # Normalize stage entries into a flat list of dicts
        stages: list[dict[str, Any]] = []
        if isinstance(corr_aux_dict, dict):
            direct_keys = {"sim", "p_fwd", "p_bwd", "p_warp", "hw"}
            if any(k in corr_aux_dict for k in direct_keys):
                stages.append(corr_aux_dict)
            else:
                for val in corr_aux_dict.values():
                    if val is None:
                        continue
                    if isinstance(val, dict):
                        stages.append(val)
                    elif isinstance(val, torch.Tensor):
                        stages.append({"sim": val})
        elif isinstance(corr_aux_dict, (list, tuple)):
            for val in corr_aux_dict:
                if val is None:
                    continue
                if isinstance(val, dict):
                    stages.append(val)
                elif isinstance(val, torch.Tensor):
                    stages.append({"sim": val})
        else:
            raise TypeError(f"Unsupported corr_aux_dict type: {type(corr_aux_dict).__name__}")

        if not stages:
            return (zero, zero) if return_denom else zero

        # Strictly gate supervision to visible valid propagation frames (t = 1..T-1)
        if valid_frame_mask is None:
            vf_prop = torch.ones((bsz, t_len - 1), dtype=torch.float32, device=device)
        else:
            vf_raw = valid_frame_mask.to(device=device, dtype=torch.float32)
            vf_raw = vf_raw[:, 1:] if vf_raw.shape[1] == t_len else vf_raw
            vf_prop = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))

        if sample_weights is None:
            sw = torch.ones((bsz,), dtype=torch.float32, device=device)
        else:
            sw_raw = sample_weights.to(device=device, dtype=torch.float32)
            sw = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))

        ign_5d: torch.Tensor | None = None
        if ignore_pixel_mask is not None:
            ign_raw = ignore_pixel_mask.to(device=device, dtype=torch.float32)
            if ign_raw.ndim == 4:
                ign_raw = ign_raw.unsqueeze(2)
            ign_5d = torch.where(torch.isfinite(ign_raw), ign_raw.clamp(0.0, 1.0), torch.ones_like(ign_raw))
            if ign_5d.shape[1] == t_len - 1:
                ign_5d = torch.cat([torch.zeros((bsz, 1, 1, ign_5d.shape[-2], ign_5d.shape[-1]), dtype=torch.float32, device=device), ign_5d], dim=1)
            if ign_5d.shape[-2:] != (h, w):
                ign_5d = F.interpolate(
                    ign_5d.reshape(bsz * t_len, 1, ign_5d.shape[-2], ign_5d.shape[-1]),
                    size=(h, w),
                    mode="nearest",
                ).reshape(bsz, t_len, 1, h, w)

        frame_valid_b = (vf_prop > 0.0) & (sw.view(bsz, 1) > 0.0)
        if gt_vis is None:
            prop_pix_ok = frame_valid_b.view(bsz, t_len - 1, 1, 1, 1)
            if ign_5d is not None:
                prop_pix_ok = prop_pix_ok & (ign_5d[:, 1:] < 1.0)
            t_prop_clean = torch.where(
                prop_pix_ok,
                targets[:, 1:],
                torch.zeros_like(targets[:, 1:]),
            )
            vis_prop = (t_prop_clean.sum(dim=(2, 3, 4)) > 0.5).float()
        else:
            vis_f = gt_vis.to(device=device, dtype=torch.float32)
            vis_f = vis_f[:, 1:] if vis_f.shape[1] == t_len else vis_f
            vis_prop = torch.where(torch.isfinite(vis_f), vis_f.clamp(0.0, 1.0), torch.zeros_like(vis_f))

        fw = vis_prop * vf_prop * sw.view(bsz, 1)  # (B, T-1)
        fw_active = fw > 0.0
        fw_raw = fw.sum()
        fw_sum = fw_raw.clamp(min=1.0)
        any_vis = (fw_raw > 0.0).float()

        # Pre-sanitize targets on unsupervised frames and ignored pixels so downsampling never reads NaNs
        b_has_active = fw_active.any(dim=1)
        t0_ok = b_has_active.view(bsz, 1, 1, 1, 1)
        tp_ok = fw_active.view(bsz, t_len - 1, 1, 1, 1)
        if ign_5d is not None:
            t0_ok = t0_ok & (ign_5d[:, :1] < 1.0)
            tp_ok = tp_ok & (ign_5d[:, 1:] < 1.0)
        t0_safe = torch.where(t0_ok, targets[:, :1], torch.zeros_like(targets[:, :1]))
        t_prop_safe = torch.where(tp_ok, targets[:, 1:], torch.zeros_like(targets[:, 1:]))
        targets_safe = torch.cat([t0_safe, t_prop_safe], dim=1)

        down_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}

        def _get_downsampled(hp: int, wp: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
            key = (hp, wp)
            cached = down_cache.get(key)
            if cached is not None:
                return cached
            t_low = F.interpolate(
                targets_safe.reshape(bsz * t_len, 1, h, w),
                size=(hp, wp),
                mode="area",
            ).reshape(bsz, t_len, hp * wp)
            m0_low = t_low[:, :1]  # (B, 1, N)
            yt_low = t_low[:, 1:]  # (B, T-1, N)
            if ign_5d is not None:
                i_2d = ign_5d.reshape(bsz * t_len, 1, h, w)
                if h >= hp and w >= wp and h % hp == 0 and w % wp == 0:
                    i_low = F.max_pool2d(i_2d, kernel_size=(h // hp, w // wp), stride=(h // hp, w // wp))
                else:
                    i_low = F.adaptive_max_pool2d(i_2d, output_size=(hp, wp))
                v_low = (i_low.reshape(bsz, t_len, hp * wp) < 1.0)
                v0_low: torch.Tensor | None = v_low[:, :1]   # (B, 1, N) bool
                vt_low: torch.Tensor | None = v_low[:, 1:]   # (B, T-1, N) bool
                m0_low = torch.where(v0_low, m0_low, torch.zeros_like(m0_low))
                yt_low = torch.where(vt_low, yt_low, torch.zeros_like(yt_low))
            else:
                v0_low = None
                vt_low = None
            down_cache[key] = (m0_low, yt_low, v0_low, vt_low)
            return m0_low, yt_low, v0_low, vt_low

        def _prob_bce_dice(
            p_pred: torch.Tensor,
            y_tgt: torch.Tensor,
            tok_valid: torch.Tensor | None = None,
            frame_valid: torch.Tensor | None = None,
        ) -> torch.Tensor:
            eff_fw_active = fw_active if frame_valid is None else (fw_active & frame_valid)
            act_3d = eff_fw_active.unsqueeze(-1)
            if tok_valid is not None:
                act_3d = act_3d & tok_valid
            p_safe = torch.where(act_3d, p_pred.float(), torch.full_like(p_pred, 0.5, dtype=torch.float32))
            y_safe = torch.where(act_3d, y_tgt, torch.zeros_like(y_tgt))
            p_c = p_safe.clamp(min=eps, max=1.0 - eps)
            bce_tok = -(y_safe * torch.log(p_c) + (1.0 - y_safe) * torch.log(1.0 - p_c))
            if tok_valid is None:
                bce = bce_tok.mean(dim=-1)
                inter = (p_safe * y_safe).sum(dim=-1)
                denom = p_safe.sum(dim=-1) + y_safe.sum(dim=-1)
                frame_act_eff = eff_fw_active
            else:
                tok_cnt = act_3d.float().sum(dim=-1)
                bce = torch.where(act_3d, bce_tok, torch.zeros_like(bce_tok)).sum(dim=-1) / tok_cnt.clamp(min=1.0)
                inter = torch.where(act_3d, p_safe * y_safe, torch.zeros_like(p_safe)).sum(dim=-1)
                denom = torch.where(act_3d, p_safe + y_safe, torch.zeros_like(p_safe)).sum(dim=-1)
                frame_act_eff = eff_fw_active & (tok_cnt > 0.0)
            dice = 1.0 - (2.0 * inter + dice_eps) / (denom + dice_eps)
            frame_l = torch.where(frame_act_eff, bce + dice, torch.zeros_like(bce))  # (B, T-1)
            num = torch.where(frame_act_eff, frame_l * fw, torch.zeros_like(frame_l)).sum()
            return torch.where(any_vis > 0.0, num / fw_sum, zero)

        stage_losses: list[torch.Tensor] = []
        for st in stages:
            sim_raw = st.get("sim")
            p_fwd_raw = st.get("p_fwd", st.get("p_warp"))
            p_bwd_raw = st.get("p_bwd")
            hw_hint = st.get("hw")

            hp = wp = 0
            if hw_hint is not None:
                hp, wp = int(hw_hint[0]), int(hw_hint[1])

            p_fwd: torch.Tensor | None = None
            p_bwd: torch.Tensor | None = None

            if p_fwd_raw is not None:
                p_fwd, hw_p = _normalize_corr_prob_map(p_fwd_raw, bsz, t_len)
                if hp == 0 and hw_p is not None:
                    hp, wp = hw_p
            if p_bwd_raw is not None:
                p_bwd, hw_b = _normalize_corr_prob_map(p_bwd_raw, bsz, t_len)
                if hp == 0 and hw_b is not None:
                    hp, wp = hw_b

            fwd_frame_ok: torch.Tensor | None = None
            bwd_frame_ok: torch.Tensor | None = None
            if sim_raw is not None:
                sim_f = sim_raw.float()
                if sim_f.ndim != 4:
                    raise ValueError(f"Expected 4D sim (B, T|T-1, N, N[+1]), got {tuple(sim_f.shape)}")
                sim_prop = sim_f[:, 1:] if sim_f.shape[1] == t_len else sim_f
                if sim_prop.shape[1] != t_len - 1:
                    raise ValueError(f"Temporal mismatch in corr_aux sim: {sim_f.shape[1]} vs T={t_len}")
                sim_safe = torch.where(
                    fw_active.view(bsz, t_len - 1, 1, 1),
                    sim_prop,
                    torch.zeros_like(sim_prop),
                )
                n_tok = int(sim_safe.shape[-2])
                if hp == 0:
                    side = int(round(math.sqrt(n_tok)))
                    if side * side != n_tok:
                        raise ValueError(
                            f"Non-square token count N={n_tok} in corr_aux sim requires explicit 'hw': (Hp, Wp)"
                        )
                    hp, wp = side, side
                m0_low, yt_low, v0_low, vt_low = _get_downsampled(hp, wp)
                if p_fwd is None or ignore_pixel_mask is not None:
                    # Handle optional (N+1)-th dustbin column cleanly & isolate ignored query/anchor tokens
                    has_dust = sim_safe.shape[-1] == n_tok + 1
                    if not (has_dust or sim_safe.shape[-1] == n_tok):
                        raise ValueError(f"Invalid sim last dim {sim_safe.shape[-1]} for N={n_tok}")
                    sim_fwd_in = sim_safe
                    if vt_low is not None and v0_low is not None:
                        q_ok = vt_low.unsqueeze(-1)  # (B, T-1, N, 1)
                        k_ok_n = v0_low.unsqueeze(2)  # (B, 1, 1, N)
                        if has_dust:
                            k_ok = torch.cat([k_ok_n, torch.ones((bsz, 1, 1, 1), dtype=torch.bool, device=device)], dim=-1)
                        else:
                            k_ok = k_ok_n
                        any_k_ok = k_ok.any(dim=-1, keepdim=True)
                        row_live = q_ok & any_k_ok
                        sim_fwd_in = torch.where(
                            row_live,
                            torch.where(k_ok, sim_fwd_in, torch.full_like(sim_fwd_in, -1.0e9)),
                            torch.zeros_like(sim_fwd_in),
                        )
                    a_fwd = F.softmax(sim_fwd_in, dim=-1)[..., :n_tok] if has_dust else F.softmax(sim_fwd_in, dim=-1)
                    p_fwd = torch.matmul(a_fwd, m0_low.unsqueeze(-1)).squeeze(-1)  # (B, T-1, N)
                if p_bwd is None or ignore_pixel_mask is not None:
                    sim_nn = sim_safe[..., :n_tok]
                    if vt_low is not None and v0_low is not None:
                        q_ok = vt_low.unsqueeze(-1)   # (B, T-1, N, 1)
                        k_ok = v0_low.unsqueeze(2)    # (B, 1, 1, N)
                        any_q_ok = q_ok.any(dim=-2, keepdim=True)
                        col_live = k_ok & any_q_ok
                        sim_nn = torch.where(
                            col_live,
                            torch.where(q_ok, sim_nn, torch.full_like(sim_nn, -1.0e9)),
                            torch.zeros_like(sim_nn),
                        )
                    a_bwd = F.softmax(sim_nn, dim=-2)  # softmax over query tokens i (0 -> t)
                    p_bwd = torch.matmul(a_bwd.transpose(-1, -2), yt_low.unsqueeze(-1)).squeeze(-1)
            else:
                if p_fwd is None and p_bwd is None:
                    continue
                ref_p = p_fwd if p_fwd is not None else p_bwd
                assert ref_p is not None
                n_tok = int(ref_p.shape[-1])
                if hp == 0:
                    side = int(round(math.sqrt(n_tok)))
                    if side * side != n_tok:
                        raise ValueError(
                            f"Non-square token count N={n_tok} in corr_aux map requires explicit 'hw': (Hp, Wp)"
                        )
                    hp, wp = side, side
                m0_low, yt_low, v0_low, vt_low = _get_downsampled(hp, wp)
                # [SU-4] Guard flash `p_fwd`/`p_bwd` against ignored source tokens entering unmasked softmax LSE:
                # recompute masked backward LSE when `q,k,logit_scale` are available and `N <= 1024` (or CPU),
                # and conservatively exclude directions/frames with ignored source tokens otherwise (0 host syncs!).
                if v0_low is not None and vt_low is not None:
                    if p_fwd is not None and (not bool(st.get("p_fwd_src_masked", False))):
                        fwd_frame_ok = v0_low.all(dim=-1).expand(bsz, t_len - 1)
                    if p_bwd is not None and (not bool(st.get("p_bwd_src_masked", False))):
                        q_st = st.get("q")
                        k_st = st.get("k")
                        sc_st = st.get("logit_scale")
                        if (
                            q_st is not None
                            and k_st is not None
                            and sc_st is not None
                            and (n_tok <= 1024 or (not q_st.is_cuda))
                        ):
                            q_prop = q_st[:, 1:] if int(q_st.shape[1]) == t_len else q_st
                            k3 = k_st.squeeze(1) if k_st.ndim == 4 else k_st
                            sc_f = sc_st.float() if isinstance(sc_st, torch.Tensor) else float(sc_st)
                            sim_nn = torch.matmul(q_prop.float(), k3.float().unsqueeze(1).transpose(-1, -2)) * sc_f
                            q_ok = vt_low.unsqueeze(-1)
                            k_ok = v0_low.unsqueeze(2)
                            any_q_ok = q_ok.any(dim=-2, keepdim=True)
                            col_live = k_ok & any_q_ok
                            sim_nn = torch.where(
                                col_live,
                                torch.where(q_ok, sim_nn, torch.full_like(sim_nn, -1.0e9)),
                                torch.zeros_like(sim_nn),
                            )
                            a_bwd = F.softmax(sim_nn, dim=-2)
                            p_bwd = torch.matmul(a_bwd.transpose(-1, -2), yt_low.unsqueeze(-1)).squeeze(-1)
                        else:
                            bwd_frame_ok = vt_low.all(dim=-1)

            m0_exp = m0_low.expand(bsz, t_len - 1, hp * wp)
            v0_exp = v0_low.expand(bsz, t_len - 1, hp * wp) if v0_low is not None else None
            if p_fwd is not None and p_bwd is not None:
                stage_losses.append(
                    0.5 * (
                        _prob_bce_dice(p_fwd, yt_low, vt_low, fwd_frame_ok)
                        + _prob_bce_dice(p_bwd, m0_exp, v0_exp, bwd_frame_ok)
                    )
                )
            elif p_fwd is not None:
                stage_losses.append(_prob_bce_dice(p_fwd, yt_low, vt_low, fwd_frame_ok))
            elif p_bwd is not None:
                stage_losses.append(_prob_bce_dice(p_bwd, m0_exp, v0_exp, bwd_frame_ok))

        if not stage_losses:
            return (zero, zero) if return_denom else zero
        out = sum(stage_losses) / float(len(stage_losses))
        return (out, fw_raw.detach()) if return_denom else out


def compute_pointrend_loss(
    point_logits: torch.Tensor,
    point_coords: torch.Tensor,
    target_masks: torch.Tensor,
    gt_vis: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    *,
    ignore_pixel_mask: torch.Tensor | None = None,
    point_valid: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    coord_range: str = "neg1_1",
    focal_gamma: float = 1.0,
    max_pos_weight: float = 4.0,
    bce_weight: float = 0.5,
    dice_weight: float = 0.5,
    return_denom: bool = False,
) -> Any:
    """Gen 6C post-decoder `PointRendHead` sparse sampled-point balanced Focal-BCE + Soft-Dice loss (zero D2H syncs).

    Strictly masks supervision to visible foreground frames (`gt_vis == 1` AND `target_masks.sum > 0.5`)
    and balances foreground/background sampled points (`pos_weight` capped to `[1.0, max_pos_weight]` +
    focal modulation + scale-invariant sampled-point Soft Dice on frames with `n_pos > 0`), eliminating
    the Gen 6B negative-bias collapse on absent/tiny-object frames.

    Inputs:
      - `point_logits`: `(B, T, N_pt)`, `(B, T, 1, N_pt)`, `(B, T-1, N_pt)`, or `(B, T-1, 1, N_pt)`.
        If temporal dim equals `T` (`target_masks.shape[1] > 1`), slices `[:, 1:]` so supervision
        stays strictly on propagation frames `t = 1..T-1`.
      - `point_coords`: `(B, T, N_pt, 2)` or `(B, T-1, N_pt, 2)` `(x, y)` coordinates in `[-1, 1]`
        (standard `F.grid_sample(..., align_corners=False)` convention when `coord_range="neg1_1"`,
        or `[0, 1]` when `coord_range="zero_one"`).
      - `target_masks`: `(B, T, 1, H, W)` or `(B, T, H, W)` float/bool `{0, 1}`.
      - `gt_vis`: optional `(B, T-1)` or `(B, T)` float/bool `{0, 1}` frame visibility mask.
      - `valid_frame_mask`: optional `(B, T-1)` or `(B, T)` bool/float valid-frame mask.
      - `ignore_pixel_mask`: optional `(B, T, 1, H, W)` or `(B, T, H, W)` bool/float ignore mask.
      - `point_valid`: optional `(B, T, N_pt)` or `(B, T-1, N_pt)` bool/float per-point validity mask.
      - `sample_weights`: optional `(B,)` float32 per-clip weights.
    """
    with torch.amp.autocast(device_type=point_logits.device.type, enabled=False):
        p_log = point_logits.float()
        if p_log.ndim == 4 and p_log.shape[2] == 1:
            p_log = p_log.squeeze(2)
        if p_log.ndim != 3:
            raise ValueError(f"Expected 3D/4D point_logits, got shape={tuple(point_logits.shape)}")

        coords = point_coords.float()
        if coords.ndim != 4 or coords.shape[-1] != 2:
            raise ValueError(f"Expected (B, T_sub, N_pt, 2) point_coords, got shape={tuple(point_coords.shape)}")

        targets = target_masks.float()
        if targets.ndim == 4:
            targets = targets.unsqueeze(2)
        bsz, t_len, _, h, w = targets.shape
        device = p_log.device
        zero = p_log.reshape(-1)[:0].sum()
        zero_d = torch.zeros((), dtype=torch.float32, device=device)
        if t_len <= 1 or p_log.shape[-1] == 0:
            return (zero, zero_d) if return_denom else zero

        t_prop = t_len - 1
        if p_log.shape[1] == t_len:
            p_log_sub = p_log[:, 1:].contiguous()
        elif p_log.shape[1] == t_prop:
            p_log_sub = p_log.contiguous()
        else:
            raise ValueError(f"point_logits temporal dim {p_log.shape[1]} incompatible with T={t_len}")

        if coords.shape[1] == t_len:
            coords_sub = coords[:, 1:].contiguous()
        elif coords.shape[1] == t_prop:
            coords_sub = coords.contiguous()
        else:
            raise ValueError(f"point_coords temporal dim {coords.shape[1]} incompatible with T={t_len}")

        cr = str(coord_range).strip().lower()
        if cr in ("zero_one", "0_1", "[0,1]"):
            grid_xy = coords_sub * 2.0 - 1.0
        elif cr in ("neg1_1", "-1_1", "[-1,1]"):
            grid_xy = coords_sub
        else:
            raise ValueError(f"Unsupported coord_range={coord_range!r}; expected 'neg1_1' or 'zero_one'")

        if valid_frame_mask is None:
            vf_sub = torch.ones((bsz, t_prop), dtype=torch.float32, device=device)
        else:
            vf_raw = valid_frame_mask.to(device=device, dtype=torch.float32)
            vf_raw = vf_raw[:, 1:] if vf_raw.shape[1] == t_len else vf_raw
            vf_sub = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))

        if sample_weights is None:
            sw = torch.ones((bsz,), dtype=torch.float32, device=device)
        else:
            sw_raw = sample_weights.to(device=device, dtype=torch.float32)
            sw = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))

        if gt_vis is not None:
            gv_raw = gt_vis.to(device=device, dtype=torch.float32)
            gv_raw = gv_raw[:, 1:] if gv_raw.shape[1] == t_len else gv_raw
            gv_sub = torch.where(torch.isfinite(gv_raw), gv_raw.clamp(0.0, 1.0), torch.zeros_like(gv_raw))
        else:
            gv_sub = None

        frame_base_act = (vf_sub > 0.0) & (sw.view(bsz, 1) > 0.0)
        if gv_sub is not None:
            frame_base_act = frame_base_act & (gv_sub > 0.0)

        n_pt = int(p_log_sub.shape[-1])
        n_fr = bsz * t_prop
        with torch.no_grad():
            coords_fin = torch.isfinite(grid_xy).all(dim=-1)
            grid_xy_safe = torch.where(
                (coords_fin & frame_base_act.unsqueeze(-1)).unsqueeze(-1),
                grid_xy,
                torch.zeros_like(grid_xy),
            )
            grid_4d = grid_xy_safe.reshape(n_fr, n_pt, 1, 2)

            ign_sub_5d: torch.Tensor | None = None
            if ignore_pixel_mask is not None:
                ign = ignore_pixel_mask.to(device=device, dtype=torch.float32)
                if ign.ndim == 4:
                    ign = ign.unsqueeze(2)
                ign = torch.where(torch.isfinite(ign), ign.clamp(0.0, 1.0), torch.ones_like(ign))
                if ign.shape[-2:] != (h, w):
                    ign = F.interpolate(
                        ign.reshape(bsz * t_len, 1, ign.shape[-2], ign.shape[-1]),
                        size=(h, w),
                        mode="nearest",
                    ).reshape(bsz, t_len, 1, h, w)
                ign_sub_5d = ign[:, 1:].contiguous()

            t_prop_raw = targets[:, 1:].contiguous()
            pix_act = frame_base_act.view(bsz, t_prop, 1, 1, 1)
            if ign_sub_5d is not None:
                pix_act = pix_act & (ign_sub_5d < 1.0)
            targets_prop = torch.where(pix_act, t_prop_raw, torch.zeros_like(t_prop_raw))
            t_sub_4d = targets_prop.reshape(n_fr, 1, h, w)
            gt_pts = F.grid_sample(
                t_sub_4d,
                grid_4d,
                mode="nearest",
                padding_mode="border",
                align_corners=False,
            ).reshape(bsz, t_prop, n_pt)
            target_has_fg = (targets_prop.sum(dim=(2, 3, 4)) > 0.5).float()

            pt_valid = coords_fin.to(dtype=torch.float32)
            if ign_sub_5d is not None:
                ign_sub_4d = ign_sub_5d.reshape(n_fr, 1, h, w)
                ign_pts = F.grid_sample(
                    ign_sub_4d,
                    grid_4d,
                    mode="nearest",
                    padding_mode="border",
                    align_corners=False,
                ).reshape(bsz, t_prop, n_pt)
                pt_valid = pt_valid * (ign_pts <= 0.5).float()

            if point_valid is not None:
                pv = point_valid.to(device=device, dtype=torch.float32)
                if pv.ndim == 4 and pv.shape[2] == 1:
                    pv = pv.squeeze(2)
                pv_sub = pv[:, 1:] if pv.shape[1] == t_len else pv
                pt_valid = pt_valid * (torch.isfinite(pv_sub) & (pv_sub > 0.5)).float()

            pt_denom = pt_valid.sum(dim=-1)
            frame_has_pt = (pt_denom > 0.0).float()

            # Strictly restrict supervision to visible frames (gt_vis == 1 AND target_has_fg == 1)
            fw = frame_has_pt * target_has_fg * vf_sub * sw.view(bsz, 1)
            if gv_sub is not None:
                fw = fw * gv_sub
            fw_active = fw > 0.0
            pt_active = (pt_valid > 0.5) & fw_active.unsqueeze(-1)
            pt_valid_eff = pt_active.to(dtype=torch.float32)

        p_log_safe = torch.where(pt_active, p_log_sub, torch.zeros_like(p_log_sub))
        gt_pts_safe = torch.where(pt_active, gt_pts, torch.zeros_like(gt_pts))

        bce_pts = F.binary_cross_entropy_with_logits(p_log_safe, gt_pts_safe, reduction="none")  # (B, T-1, N_pt)
        fg_mask = (gt_pts_safe > 0.5).float()
        with torch.no_grad():
            n_pos = (fg_mask * pt_valid_eff).sum(dim=-1)
            n_neg = ((1.0 - fg_mask) * pt_valid_eff).sum(dim=-1)
            has_pos = (n_pos > 0.0).float()
            pos_w = (n_neg / n_pos.clamp(min=1.0)).clamp(min=1.0, max=max(1.0, float(max_pos_weight)))
            pos_w = torch.where(has_pos > 0.5, pos_w, torch.ones_like(pos_w)).unsqueeze(-1)
            pt_cls_w = torch.where(fg_mask > 0.5, pos_w, torch.ones_like(gt_pts_safe)) * pt_valid_eff

        fg_gamma = float(focal_gamma)
        if fg_gamma > 0.0:
            pt_prob = torch.exp(-bce_pts)
            focal_mod = (1.0 - pt_prob).clamp(min=0.0).pow(fg_gamma)
            weighted_bce = bce_pts * focal_mod * pt_cls_w
        else:
            weighted_bce = bce_pts * pt_cls_w
        frame_bce = weighted_bce.sum(dim=-1) / pt_cls_w.sum(dim=-1).clamp(min=1.0)

        w_bce = float(bce_weight)
        w_dice = float(dice_weight)
        if w_dice > 0.0:
            probs_pt = torch.sigmoid(p_log_safe) * pt_valid_eff
            gt_v = fg_mask * pt_valid_eff
            inter = (probs_pt * gt_v).sum(dim=-1)
            denom = probs_pt.sum(dim=-1) + gt_v.sum(dim=-1)
            frame_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
            frame_loss = w_bce * frame_bce + w_dice * frame_dice * has_pos
        else:
            frame_loss = w_bce * frame_bce

        fw_raw = fw.sum()
        fw_sum = fw_raw.clamp(min=1.0)
        any_valid = (fw_raw > 0.0).float()
        num = torch.where(fw_active, frame_loss * fw, torch.zeros_like(frame_loss)).sum()
        out = torch.where(any_valid > 0.0, num / fw_sum, zero)
        return (out, fw_raw.detach()) if return_denom else out


def apply_bayesian_occ_gating(
    mask_probs: torch.Tensor,
    occ_probs: torch.Tensor,
    gamma: float = 1.0,
    thresh: float = 0.5,
    *,
    from_logits: bool = False,
    preserve_t0: bool = True,
) -> torch.Tensor:
    """Gen 6 (`R6-1`) Bayesian probability-product gating: `p_occ^gamma * p_mask >= thresh`.

    Strictly Pareto-dominates 1D hard `occ_prob >= th` cliffs across `SA-V` and Custom Val
    with zero D2H syncs. Supports probability inputs (default) or raw logits (`from_logits=True`,
    evaluated via exact overflow-free `gamma * logsigmoid(z_occ) + logsigmoid(z_mask) >= log(thresh)`).

    Shapes:
      - `mask_probs`: `(B, T, 1, H, W)`, `(B, T, H, W)`, or `(T, H, W)`
      - `occ_probs`:  `(B, T, 1)`, `(B, T)`, or `(T,)` matching leading dims of `mask_probs`
    Returns:
      - `bool` foreground mask tensor with exact shape `mask_probs.shape`.
    """
    m_f = mask_probs.float()
    o_f = occ_probs.float()
    ndim = m_f.ndim
    if ndim == 5:
        if o_f.ndim == 2:
            o_b = o_f.unsqueeze(2).unsqueeze(3).unsqueeze(4)
        elif o_f.ndim == 3:
            o_b = o_f.unsqueeze(3).unsqueeze(4)
        else:
            o_b = o_f.view(m_f.shape[0], m_f.shape[1], 1, 1, 1)
        t_dim = 1
    elif ndim == 4:
        if o_f.ndim == 3 and o_f.shape[-1] == 1:
            o_f = o_f.squeeze(-1)
        o_b = o_f.unsqueeze(-1).unsqueeze(-1)
        t_dim = 1
    elif ndim == 3:
        if o_f.ndim == 2 and o_f.shape[-1] == 1:
            o_f = o_f.squeeze(-1)
        o_b = o_f.unsqueeze(-1).unsqueeze(-1)
        t_dim = 0
    else:
        raise ValueError(f"Expected 3D/4D/5D mask_probs, got shape={tuple(mask_probs.shape)}")

    g = float(gamma)
    th = max(1e-7, min(1.0 - 1e-7, float(thresh)))
    if from_logits:
        log_th = math.log(th)
        if g == 0.0:
            pred = F.logsigmoid(m_f) >= log_th
        else:
            log_p = g * F.logsigmoid(o_b) + F.logsigmoid(m_f)
            pred = log_p >= log_th
        if preserve_t0 and m_f.shape[t_dim] > 1:
            t0_th = math.log(th / (1.0 - th))
            t0_pred = (m_f.select(t_dim, 0) >= t0_th).unsqueeze(t_dim)
            rest = pred.narrow(t_dim, 1, m_f.shape[t_dim] - 1)
            pred = torch.cat([t0_pred, rest], dim=t_dim)
        return pred

    mp = m_f.clamp(0.0, 1.0)
    if g == 0.0:
        pred = mp >= th
    elif g == 1.0:
        pred = (o_b.clamp(0.0, 1.0) * mp) >= th
    else:
        pred = (o_b.clamp(min=1e-12, max=1.0).pow(g) * mp) >= th

    if preserve_t0 and m_f.shape[t_dim] > 1:
        t0_pred = (mp.select(t_dim, 0) >= th).unsqueeze(t_dim)
        rest = pred.narrow(t_dim, 1, m_f.shape[t_dim] - 1)
        pred = torch.cat([t0_pred, rest], dim=t_dim)
    return pred


def viterbi_smooth_occ(
    occ_probs: torch.Tensor,
    stay_prob: float = 0.92,
    *,
    from_logits: bool = False,
    pin_t0_visible: bool = True,
    iou_bonus: torch.Tensor | None = None,
    iou_weight: float = 0.0,
    thresh_bias: float = 0.0,
) -> torch.Tensor:
    """Gen 6 sticky 2-state Viterbi visibility decoder across `t = 0..T-1` (zero D2H syncs).

    Suppresses isolated 1-frame occlusion flickers while preserving multi-frame absence segments.
    Inputs:
      - `occ_probs`: `(B, T)`, `(B, T, 1)`, or `(T,)` visibility probabilities (or logits if `from_logits=True`).
      - `stay_prob`: sticky self-transition probability `P(s_t == s_{t-1})` in `(0, 1)` (default `0.92`).
      - `pin_t0_visible`: if `True`, pins `s_0 = True` (visible ground-truth anchor frame).
      - `iou_bonus`: optional `(B, T)` / `(T,)` adjacent-frame mask IoU bonus added with `iou_weight`.
      - `thresh_bias`: optional calibration shift subtracted from emission log-odds.
    Returns:
      - `bool` tensor matching exact `occ_probs.shape` (`True` = visible, `False` = occluded).
    """
    orig_shape = occ_probs.shape
    x = occ_probs.float()
    if x.ndim == 1:
        x = x.unsqueeze(0)
    elif x.ndim == 3 and x.shape[-1] == 1:
        x = x.squeeze(-1)
    elif x.ndim != 2:
        raise ValueError(f"Expected 1D/2D/3D occ_probs, got shape={tuple(orig_shape)}")

    bsz, t_len = x.shape
    device = x.device
    if t_len == 0:
        return torch.zeros(orig_shape, dtype=torch.bool, device=device)
    if t_len == 1:
        out_1 = torch.ones((bsz, 1), dtype=torch.bool, device=device) if pin_t0_visible else (
            (x >= 0.0) if from_logits else (x >= 0.5)
        )
        return out_1.reshape(orig_shape)

    if from_logits:
        logits = x
    else:
        p = x.clamp(1e-6, 1.0 - 1e-6)
        logits = torch.log(p) - torch.log1p(-p)

    if iou_bonus is not None and float(iou_weight) != 0.0:
        ib = iou_bonus.to(device=device, dtype=torch.float32)
        if ib.ndim == 1:
            ib = ib.unsqueeze(0)
        elif ib.ndim == 3 and ib.shape[-1] == 1:
            ib = ib.squeeze(-1)
        logits = logits + float(iou_weight) * ib
    if float(thresh_bias) != 0.0:
        logits = logits - float(thresh_bias)

    emit_vis = F.logsigmoid(logits)   # (B, T)
    emit_occ = F.logsigmoid(-logits)  # (B, T)

    sp = max(1e-6, min(1.0 - 1e-6, float(stay_prob)))
    log_stay = math.log(sp)
    log_switch = math.log(1.0 - sp)

    if pin_t0_visible:
        dp0 = torch.full((bsz,), -1e9, dtype=torch.float32, device=device)
        dp1 = torch.zeros((bsz,), dtype=torch.float32, device=device)
    else:
        dp0 = emit_occ[:, 0]
        dp1 = emit_vis[:, 0]

    bp0_list: list[torch.Tensor] = []
    bp1_list: list[torch.Tensor] = []
    for t in range(1, t_len):
        s0_from_0 = dp0 + log_stay
        s0_from_1 = dp1 + log_switch
        bp0_t = (s0_from_1 > s0_from_0).to(torch.long)
        new_dp0 = torch.maximum(s0_from_0, s0_from_1) + emit_occ[:, t]

        s1_from_0 = dp0 + log_switch
        s1_from_1 = dp1 + log_stay
        bp1_t = (s1_from_1 >= s1_from_0).to(torch.long)
        new_dp1 = torch.maximum(s1_from_0, s1_from_1) + emit_vis[:, t]

        bp0_list.append(bp0_t)
        bp1_list.append(bp1_t)
        dp0, dp1 = new_dp0, new_dp1

    state = (dp1 >= dp0).to(torch.long)  # (B,)
    rev_states: list[torch.Tensor] = [state]
    for t in range(t_len - 2, -1, -1):
        state = torch.where(state == 1, bp1_list[t], bp0_list[t])
        rev_states.append(state)
    rev_states.reverse()
    out_bool = torch.stack(rev_states, dim=1) == 1
    return out_bool.reshape(orig_shape)


def hmm_smooth_occ_posterior(
    occ_probs: torch.Tensor,
    stay_prob: float = 0.80,
    *,
    stay_vis: float | None = None,
    stay_abs: float | None = None,
    from_logits: bool = False,
    pin_t0_visible: bool = True,
    thresh_bias: float = 0.0,
) -> torch.Tensor:
    """Gen 6C/6D/7 (`R7-4` + `#582`) exact log-space 2-state Forward-Backward HMM visibility smoother (zero D2H syncs).

    Computes exact smoothed marginal visibility posteriors `P(s_t = 1 | z_{0:T-1})` using per-step
    log-sum-exp normalization (`torch.logaddexp`, overflow/underflow-proof for `T = 8..10,000`).
    Supports asymmetric transitions (`stay_vis=0.85, stay_abs=0.72` per `#582`): sticky visible state
    suppresses single-frame Custom/DAVIS flickers while responsive absent->visible exit (`0.28`) eliminates
    reappearance lag. Defaults (`stay_vis=None, stay_abs=None`) match symmetric `stay_prob` bit-for-bit.
    """
    orig_shape = occ_probs.shape
    x = occ_probs.float()
    if x.ndim == 1:
        x = x.unsqueeze(0)
    elif x.ndim == 3 and x.shape[-1] == 1:
        x = x.squeeze(-1)
    elif x.ndim != 2:
        raise ValueError(f"Expected 1D/2D/3D occ_probs, got shape={tuple(orig_shape)}")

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
        out_1 = torch.ones((bsz, 1), dtype=torch.float32, device=device) if pin_t0_visible else torch.sigmoid(logits)
        return out_1.reshape(orig_shape)

    emit_1 = F.logsigmoid(logits)   # (B, T)
    emit_0 = F.logsigmoid(-logits)  # (B, T)

    sp_vis = max(1e-6, min(1.0 - 1e-6, float(stay_prob if stay_vis is None else stay_vis)))
    sp_abs = max(1e-6, min(1.0 - 1e-6, float(stay_prob if stay_abs is None else stay_abs)))
    log_stay_1 = math.log(sp_vis)         # log P(s_t=1 | s_{t-1}=1)
    log_1to0 = math.log(1.0 - sp_vis)     # log P(s_t=0 | s_{t-1}=1)
    log_stay_0 = math.log(sp_abs)         # log P(s_t=0 | s_{t-1}=0)
    log_0to1 = math.log(1.0 - sp_abs)     # log P(s_t=1 | s_{t-1}=0)

    # Forward pass (normalized per step -> numerically exact for arbitrary T)
    if pin_t0_visible:
        a0 = torch.full((bsz,), -1e9, dtype=torch.float32, device=device)
        a1 = torch.zeros((bsz,), dtype=torch.float32, device=device)
    else:
        a0 = emit_0[:, 0]
        a1 = emit_1[:, 0]
        z0 = torch.logaddexp(a0, a1)
        a0 = a0 - z0
        a1 = a1 - z0

    alpha0: list[torch.Tensor] = [a0]
    alpha1: list[torch.Tensor] = [a1]
    for t in range(1, t_len):
        na0 = torch.logaddexp(a0 + log_stay_0, a1 + log_1to0) + emit_0[:, t]
        na1 = torch.logaddexp(a0 + log_0to1, a1 + log_stay_1) + emit_1[:, t]
        zt = torch.logaddexp(na0, na1)
        a0 = na0 - zt
        a1 = na1 - zt
        alpha0.append(a0)
        alpha1.append(a1)

    # Backward pass (normalized per step)
    b0 = torch.zeros((bsz,), dtype=torch.float32, device=device)
    b1 = torch.zeros((bsz,), dtype=torch.float32, device=device)
    beta0: list[torch.Tensor] = [b0]
    beta1: list[torch.Tensor] = [b1]
    for t in range(t_len - 2, -1, -1):
        e0_next = emit_0[:, t + 1] + b0
        e1_next = emit_1[:, t + 1] + b1
        nb0 = torch.logaddexp(log_stay_0 + e0_next, log_0to1 + e1_next)
        nb1 = torch.logaddexp(log_1to0 + e0_next, log_stay_1 + e1_next)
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


def apply_knee_bayesian_occ_gating(
    mask_probs: torch.Tensor,
    p_hmm: torch.Tensor,
    gamma: float = 0.50,
    tau_vis: float = 0.70,
    thresh: float = 0.5,
    *,
    from_logits: bool = False,
    preserve_t0: bool = True,
) -> torch.Tensor:
    """Knee-Protected Bayesian occlusion gating (`#582`): `clamp(p_hmm / tau_vis, max=1.0)^gamma * p_mask >= thresh`.

    Any frame with `p_hmm >= tau_vis` (`0.70`) gets `p_eff == 1.0` (strictly 0.00 pp erosion on confident
    visible frames in `DAVIS17`, `LVOS_v2`, and `100%`-visible Custom Val), while genuinely absent frames
    (`p_hmm < tau_vis`) receive full Bayesian false-positive suppression.
    """
    tv = max(1e-6, min(1.0, float(tau_vis)))
    p_eff = (p_hmm.float() / tv).clamp(0.0, 1.0) if tv < 1.0 else p_hmm.float().clamp(0.0, 1.0)
    p_mask = torch.sigmoid(mask_probs.float()) if from_logits else mask_probs.float()
    return apply_bayesian_occ_gating(
        p_mask,
        p_eff,
        gamma=gamma,
        thresh=thresh,
        from_logits=False,
        preserve_t0=preserve_t0,
    )


def hmm_bayesian_occ_gating(
    mask_probs: torch.Tensor,
    occ_probs: torch.Tensor,
    gamma: float = 0.50,
    stay_prob: float = 0.80,
    thresh: float = 0.5,
    *,
    stay_vis: float | None = None,
    stay_abs: float | None = None,
    tau_vis: float = 1.0,
    from_logits: bool = False,
    preserve_t0: bool = True,
    pin_t0_visible: bool = True,
    thresh_bias: float = 0.0,
) -> torch.Tensor:
    """Gen 6C/6D/7 (`R7-4` + `#582`) Forward-Backward `HMM-Bayes` soft occlusion gating.

    Supports both classic symmetric gating (`tau_vis=1.0, stay_vis=stay_abs=stay_prob`) and
    Knee-Protected Asymmetric gating (`tau_vis=0.70, stay_vis=0.85, stay_abs=0.72`).
    """
    p_hmm = hmm_smooth_occ_posterior(
        occ_probs,
        stay_prob=stay_prob,
        stay_vis=stay_vis,
        stay_abs=stay_abs,
        from_logits=from_logits,
        pin_t0_visible=pin_t0_visible,
        thresh_bias=thresh_bias,
    )
    return apply_knee_bayesian_occ_gating(
        mask_probs,
        p_hmm,
        gamma=gamma,
        tau_vis=tau_vis,
        thresh=thresh,
        from_logits=from_logits,
        preserve_t0=preserve_t0,
    )


apply_hmm_bayesian_occ_gating = hmm_bayesian_occ_gating


def compute_joint_empty_from_top_z(
    top_z: torch.Tensor,
    top_z_valid: torch.Tensor | None,
    occ_sub: torch.Tensor,
    emp_fw: torch.Tensor,
    fw_sum: torch.Tensor,
    any_emp: torch.Tensor,
    *,
    margin: float = 1.0,
) -> torch.Tensor:
    """Bit-exact `joint_empty` reusing `top_z` via monotonicity of `z_joint = logit(p_occ * sigmoid(z))` (256x faster!)."""
    bsz, t_sub = occ_sub.shape
    occ_ls = F.logsigmoid(occ_sub.float()).reshape(bsz * t_sub, 1)
    log_p = (occ_ls + F.logsigmoid(top_z)).clamp(max=-1e-6)
    z_joint = log_p - torch.log((-torch.expm1(log_p)).clamp(min=1e-7))
    if top_z_valid is not None:
        z_joint = torch.where(top_z_valid > 0.5, z_joint, torch.full_like(z_joint, -1.0e4))
    frame_jemp = F.softplus(z_joint + float(margin)).mean(dim=-1).reshape(bsz, t_sub)
    return (frame_jemp * emp_fw).sum() / fw_sum * any_emp


def _compute_joint_empty_loss(
    logits_prop: torch.Tensor,
    occ_sub: torch.Tensor,
    pixel_valid: torch.Tensor | None,
    emp_fw: torch.Tensor,
    fw_sum: torch.Tensor,
    any_emp: torch.Tensor,
    *,
    topk_pixels: int = 1024,
    margin: float = 1.0,
) -> torch.Tensor:
    """Gen 6 (`R6-1`) differentiable joint empty-frame suppression on `z_joint = logit(p_occ * p_mask)`.

    Strictly runs on absent frames (`emp_fw = fw * (1 - gt_vis)`), normalized by `fw_sum`
    (zero Dirac spikes, zero NaN/Inf across `[-20, +20]`, zero D2H syncs).
    """
    bsz, t_sub, _, h, w = logits_prop.shape
    hw = h * w
    n_frames = bsz * t_sub
    emp_act = emp_fw > 0.0
    occ_in = torch.where(emp_act, occ_sub, torch.zeros_like(occ_sub))
    logits_in = torch.where(emp_act.view(bsz, t_sub, 1, 1, 1), logits_prop, torch.zeros_like(logits_prop))
    log_p = (
        F.logsigmoid(occ_in).view(bsz, t_sub, 1, 1, 1) + F.logsigmoid(logits_in)
    ).clamp(max=-1e-6)
    z_joint = log_p - torch.log((-torch.expm1(log_p)).clamp(min=1e-7))
    if pixel_valid is not None:
        z_joint = z_joint.masked_fill(pixel_valid <= 0.5, -1e4)
    k_emp = min(max(1, int(topk_pixels)), hw)
    if k_emp >= hw:
        frame_jemp = F.softplus(z_joint + float(margin)).mean(dim=(2, 3, 4))
    else:
        top_zj = torch.topk(
            z_joint.reshape(n_frames, hw), k=k_emp, dim=-1, largest=True, sorted=False
        ).values
        frame_jemp = F.softplus(top_zj + float(margin)).mean(dim=-1).reshape(bsz, t_sub)
    return torch.where(emp_act, frame_jemp * emp_fw, torch.zeros_like(frame_jemp)).sum() / fw_sum * any_emp


def compute_uncertainty_loss(
    unc_logits: torch.Tensor,
    pass1_logits_s4: torch.Tensor,
    gt_masks_full: torch.Tensor,
    *,
    gt_vis: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    boundary_boost: float = 2.0,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    return_denom: bool = False,
) -> Any:
    """Gen 7 boundary-weighted FocalBCE supervising Pass-1 binary error map strictly on `t >= 1` visible frames (`#667`).

    Preserves `<8px` tiny objects via max-pool rescue (`gt_s4_area >= 0.25` with fallback to `gt_s4_max > 0.5`
    whenever full-res `gt_vis == 1`) and strictly zeros absent/invalid/ignored pixels (zero D2H syncs!).
    """
    with torch.amp.autocast(device_type=unc_logits.device.type, enabled=False):
        ul = unc_logits.float()
        p1 = pass1_logits_s4.detach().float()
        gt = gt_masks_full.float()
        if ul.ndim == 4:
            ul = ul.unsqueeze(2)
        if p1.ndim == 4:
            p1 = p1.unsqueeze(2)
        if gt.ndim == 4:
            gt = gt.unsqueeze(2)
        bsz, t_len, _, h4, w4 = ul.shape
        dev = ul.device
        zero = ul.reshape(-1)[:0].sum()
        zero_d = torch.zeros((), dtype=torch.float32, device=dev)
        if t_len <= 1:
            return (zero, zero_d) if return_denom else zero

        t_sub = t_len - 1
        n_fr = bsz * t_sub
        ul_prop = ul[:, 1:].contiguous()
        p1_prop = p1[:, 1:].contiguous()
        gt_prop = gt[:, 1:].contiguous()
        h_full, w_full = int(gt_prop.shape[-2]), int(gt_prop.shape[-1])

        with torch.no_grad():
            if valid_frame_mask is None:
                vf = torch.ones((bsz, t_sub), dtype=torch.float32, device=dev)
            else:
                vf_full = valid_frame_mask.to(device=dev, dtype=torch.float32)
                vf_raw = vf_full[:, 1:] if vf_full.shape[1] == t_len else vf_full
                vf = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))
            if sample_weights is None:
                sw = torch.ones((bsz,), dtype=torch.float32, device=dev)
            else:
                sw_raw = sample_weights.to(device=dev, dtype=torch.float32)
                sw = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))

            frame_act = (vf > 0.0) & (sw.view(bsz, 1) > 0.0)
            ign_sub_raw: torch.Tensor | None = None
            if ignore_pixel_mask is not None:
                ign_in = ignore_pixel_mask.to(device=dev, dtype=torch.float32)
                if ign_in.ndim == 4:
                    ign_in = ign_in.unsqueeze(2)
                ign_clean = torch.where(torch.isfinite(ign_in), ign_in.clamp(0.0, 1.0), torch.ones_like(ign_in))
                ign_sub_raw = ign_clean[:, 1:] if ign_clean.shape[1] == t_len else ign_clean
                if ign_sub_raw.shape[-2:] != (h_full, w_full):
                    ign_sub = F.interpolate(
                        ign_sub_raw.reshape(n_fr, 1, ign_sub_raw.shape[-2], ign_sub_raw.shape[-1]),
                        size=(h_full, w_full),
                        mode="nearest",
                    ).reshape(bsz, t_sub, 1, h_full, w_full)
                else:
                    ign_sub = ign_sub_raw
                ign_2d = ign_sub.reshape(n_fr, 1, h_full, w_full)
                if ign_sub_raw.shape[-2:] == (h4, w4):
                    ign_s4 = ign_sub_raw.reshape(n_fr, 1, h4, w4)
                elif h_full >= h4 and w_full >= w4 and h_full % h4 == 0 and w_full % w4 == 0:
                    ign_s4 = F.max_pool2d(
                        ign_2d,
                        kernel_size=(h_full // h4, w_full // w4),
                        stride=(h_full // h4, w_full // w4),
                    )
                else:
                    ign_s4 = F.adaptive_max_pool2d(ign_2d, output_size=(h4, w4))
                pv_s4: torch.Tensor | None = (1.0 - ign_s4.clamp(0.0, 1.0)).view(bsz, t_sub, 1, h4, w4)
                gt_clean = torch.where(
                    (ign_sub < 1.0) & frame_act.view(bsz, t_sub, 1, 1, 1),
                    gt_prop,
                    torch.zeros_like(gt_prop),
                )
            else:
                pv_s4 = None
                gt_clean = torch.where(frame_act.view(bsz, t_sub, 1, 1, 1), gt_prop, torch.zeros_like(gt_prop))

            gt_2d = gt_clean.reshape(n_fr, 1, h_full, w_full)
            gt_area = F.interpolate(gt_2d, size=(h4, w4), mode="area")
            if h_full >= h4 and w_full >= w4 and h_full % h4 == 0 and w_full % w4 == 0:
                gt_max = F.max_pool2d(
                    gt_2d,
                    kernel_size=(h_full // h4, w_full // w4),
                    stride=(h_full // h4, w_full // w4),
                )
            else:
                gt_max = F.adaptive_max_pool2d(gt_2d, output_size=(h4, w4))
            gt_bin = (gt_area >= 0.25).float()
            has_area = gt_bin.sum(dim=(-2, -1), keepdim=True) > 0.5
            # Tiny-object (<8px) rescue: if full-res mask exists but area < 0.25, keep max-pooled cell!
            gt_s4 = torch.where(has_area, gt_bin, (gt_max > 0.5).float())

            if gt_vis is None:
                gt_vis_f = (gt_2d.sum(dim=(-2, -1)) > 0.5).float().view(bsz, t_sub)
            else:
                gt_vis_raw = gt_vis.to(device=dev, dtype=torch.float32)
                if gt_vis_raw.shape[1] == t_len:
                    gt_vis_raw = gt_vis_raw[:, 1:]
                gt_vis_f = torch.where(torch.isfinite(gt_vis_raw), gt_vis_raw.clamp(0.0, 1.0), torch.zeros_like(gt_vis_raw))

            hp1, wp1 = int(p1_prop.shape[-2]), int(p1_prop.shape[-1])
            if (hp1, wp1) != (h4, w4):
                if ignore_pixel_mask is not None:
                    if ign_sub_raw is not None and ign_sub_raw.shape[-2:] == (hp1, wp1):
                        ign_p1 = ign_sub_raw.reshape(n_fr, 1, hp1, wp1)
                    elif h_full >= hp1 and w_full >= wp1 and h_full % hp1 == 0 and w_full % wp1 == 0:
                        ign_p1 = F.max_pool2d(
                            ign_2d,
                            kernel_size=(h_full // hp1, w_full // wp1),
                            stride=(h_full // hp1, w_full // wp1),
                        )
                    else:
                        ign_p1 = F.adaptive_max_pool2d(ign_2d, output_size=(hp1, wp1))
                    src_v = (1.0 - ign_p1.clamp(0.0, 1.0)).reshape(bsz, t_sub, 1, hp1, wp1)
                    p1_src = torch.where(
                        frame_act.view(bsz, t_sub, 1, 1, 1) & (src_v > 0.0) & torch.isfinite(p1_prop),
                        p1_prop,
                        torch.zeros_like(p1_prop),
                    )
                    p1_num = F.interpolate(
                        (p1_src * src_v).reshape(n_fr, 1, hp1, wp1),
                        size=(h4, w4),
                        mode="bilinear",
                        align_corners=False,
                    ).reshape(bsz, t_sub, 1, h4, w4)
                    v_interp = F.interpolate(
                        src_v.reshape(n_fr, 1, hp1, wp1),
                        size=(h4, w4),
                        mode="bilinear",
                        align_corners=False,
                    ).reshape(bsz, t_sub, 1, h4, w4)
                    v_ok = v_interp > 1.0e-6
                    p1_clean = torch.where(v_ok, p1_num / v_interp.clamp(min=1.0e-6), torch.zeros_like(p1_num))
                    if pv_s4 is not None:
                        pv_s4 = pv_s4 * v_ok.float()
                else:
                    p1_src = torch.where(
                        frame_act.view(bsz, t_sub, 1, 1, 1) & torch.isfinite(p1_prop),
                        p1_prop,
                        torch.zeros_like(p1_prop),
                    )
                    p1_clean = F.interpolate(
                        p1_src.reshape(n_fr, 1, hp1, wp1),
                        size=(h4, w4),
                        mode="bilinear",
                        align_corners=False,
                    ).reshape(bsz, t_sub, 1, h4, w4)
            else:
                p1_mask = frame_act.view(bsz, t_sub, 1, 1, 1) & torch.isfinite(p1_prop)
                if pv_s4 is not None:
                    p1_mask = p1_mask & (pv_s4 > 0.0)
                p1_clean = torch.where(p1_mask, p1_prop, torch.zeros_like(p1_prop))

            err_target = ((p1_clean > 0.0) != (gt_s4.view(bsz, t_sub, 1, h4, w4) > 0.5)).float()
            band = _morphological_boundary_band(gt_s4, radius=1).view(bsz, t_sub, 1, h4, w4)
            pix_w = 1.0 + float(boundary_boost) * band
            if pv_s4 is not None:
                pix_w = pix_w * pv_s4
            pix_denom = pix_w.sum(dim=(2, 3, 4))
            vis_fw = (pix_denom > 0.0).float() * vf * gt_vis_f * sw.view(bsz, 1)
            vis_active = vis_fw > 0.0
            pix_act_u = (pix_w > 0.0) & vis_active.view(bsz, t_sub, 1, 1, 1)

        ul_safe = torch.where(pix_act_u, ul_prop, torch.zeros_like(ul_prop))
        bce = F.binary_cross_entropy_with_logits(ul_safe, err_target, reduction="none")
        probs = torch.sigmoid(ul_safe)
        p_t = probs * err_target + (1.0 - probs) * (1.0 - err_target)
        alpha_t = float(focal_alpha) * err_target + (1.0 - float(focal_alpha)) * (1.0 - err_target)
        focal = alpha_t * ((1.0 - p_t).clamp(min=0.0).pow(float(focal_gamma))) * bce

        frame_unc = torch.where(pix_act_u, focal * pix_w, torch.zeros_like(focal)).sum(dim=(2, 3, 4)) / pix_denom.clamp(min=1.0)
        vis_raw = vis_fw.sum()
        vis_sum = vis_raw.clamp(min=1.0)
        any_vis = (vis_raw > 0.0).float()
        num = torch.where(vis_active, frame_unc * vis_fw, torch.zeros_like(frame_unc)).sum()
        out = torch.where(any_vis > 0.0, num / vis_sum, zero)
        return (out, vis_raw.detach()) if return_denom else out


def compute_distractor_loss(
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    distractor_mask: torch.Tensor,
    *,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    margin: float | torch.Tensor = 0.5,
    gamma: float | torch.Tensor = 1.0,
    guard_radius: int = 2,
    min_pixels: float = 4.0,
    slice_prop: bool = True,
) -> torch.Tensor:
    """Gen 8 (`#724` §2.3) boundary-guarded hard-negative same-video sibling distractor loss (`L_dist_logit`).

    Applies an `r`-pixel target dilation guard (`5x5` max-pool for `r=2`) so pixels within `r` px of the
    target contour are never repelled, computes focal softplus margin `p^gamma * softplus(z + margin)`
    strictly on `t >= 1` valid non-ignored sibling pixels, and normalizes by `W_tot` (total valid frames)
    for spike-free gradients (`#329` v2.1 law). 100% zero D2H syncs & `torch.compile(fullgraph=True)` clean!
    """
    with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):
        z = mask_logits.float()
        y = target_masks.float()
        s = distractor_mask.float()
        if z.ndim == 4:
            z = z.unsqueeze(2)
        if y.ndim == 4:
            y = y.unsqueeze(2)
        if s.ndim == 4:
            s = s.unsqueeze(2)

        bsz, t_full, _, h, w = z.shape
        if slice_prop:
            if t_full <= 1:
                return z.sum() * 0.0
            z = z[:, 1:].contiguous()
            y = y[:, 1:].contiguous()
            s = s[:, 1:].contiguous()
        t_sub = int(z.shape[1])
        if t_sub == 0:
            return z.sum() * 0.0

        dev = z.device
        if y.shape[-2:] != (h, w):
            y = F.interpolate(
                y.reshape(bsz * t_sub, 1, y.shape[-2], y.shape[-1]),
                size=(h, w),
                mode="nearest",
            ).reshape(bsz, t_sub, 1, h, w)
        if s.shape[-2:] != (h, w):
            s = F.interpolate(
                s.reshape(bsz * t_sub, 1, s.shape[-2], s.shape[-1]),
                size=(h, w),
                mode="nearest",
            ).reshape(bsz, t_sub, 1, h, w)

        if valid_frame_mask is None:
            vf = torch.ones((bsz, t_sub), dtype=torch.float32, device=dev)
        else:
            vf_in = valid_frame_mask.to(device=dev, dtype=torch.float32)
            vf = vf_in[:, 1:] if (slice_prop and vf_in.shape[1] == t_full) else vf_in[:, :t_sub]

        sw = (
            torch.ones((bsz,), dtype=torch.float32, device=dev)
            if sample_weights is None
            else sample_weights.to(device=dev, dtype=torch.float32)
        )

        with torch.no_grad():
            r = max(0, int(guard_radius))
            if r > 0:
                k = 2 * r + 1
                y_guard = F.max_pool2d(
                    (y > 0.5).float().reshape(bsz * t_sub, 1, h, w),
                    kernel_size=k,
                    stride=1,
                    padding=r,
                ).reshape(bsz, t_sub, 1, h, w)
            else:
                y_guard = (y > 0.5).float()

            d_clean = (s > 0.5).float() * (1.0 - y_guard)
            if ignore_pixel_mask is not None:
                ign = ignore_pixel_mask.to(device=dev, dtype=torch.float32)
                if ign.ndim == 4:
                    ign = ign.unsqueeze(2)
                if slice_prop and ign.shape[1] == t_full:
                    ign = ign[:, 1:]
                elif ign.shape[1] > t_sub:
                    ign = ign[:, :t_sub]
                if ign.shape[-2:] != (h, w):
                    ign = F.interpolate(
                        ign.reshape(bsz * t_sub, 1, ign.shape[-2], ign.shape[-1]),
                        size=(h, w),
                        mode="nearest",
                    ).reshape(bsz, t_sub, 1, h, w)
                v_pix = (1.0 - ign.clamp(0.0, 1.0))
                d_clean = d_clean * v_pix
                has_valid_pix = (v_pix.sum(dim=(2, 3, 4)) > 0.0).float() * vf
            else:
                has_valid_pix = vf

            d_area = d_clean.sum(dim=(2, 3, 4))  # (B, t_sub)
            min_px = max(1.0, float(min_pixels))
            has_dist = (d_area >= min_px).float()

        probs = torch.sigmoid(z)
        ell_pix = probs.pow(gamma) * F.softplus(z + margin)
        frame_dist = (d_clean * ell_pix).sum(dim=(2, 3, 4)) / d_area.clamp(min=min_px)

        fw = has_valid_pix * sw.view(bsz, 1)
        w_tot = fw.sum().clamp(min=1.0)
        any_valid = (fw.sum() > 0.0).float()
        return ((frame_dist * has_dist * fw).sum() / w_tot) * any_valid


class VOSLoss(nn.Module):
    """Composite FP32 VOS supervision loss with strict ignore/gap masking & deep supervision.

    Supports two versions selected by `loss_version`:
      - `"v1"` (default, 100% backward-compatible):
          1. Binary Focal + BCE loss (optionally upweighting GT boundary pixels)
          2. Soft Dice loss (computed strictly over valid non-ignored pixels)
          3. Optional occlusion/presence BCE loss on `occ_logits`
          4. Optional small `t = 0` prompt reconstruction loss (`prompt_recon_weight`)
          5. Optional multi-scale / deep auxiliary supervision (`aux_mask_logits`)
      - `"v2"` (Gen 3 small-object & empty-frame VOS recipe):
          1. Cutie Top-15% OHEM BCE (`pos_w=1.5`, `boundary_w=0.25`) across all valid frames
          2. FG-guaranteed + uncertainty-sampled `16k`-pt Symmetric Lovász-Hinge (`1.0`, direct `J`)
             strictly on visible frames (`gt_vis == 1`) with Scale-Area Weighting (`beta=0.35, cap=3.0`)
          3. Empty-Safe Tversky `(0.40 FP, 0.60 FN)` (`0.75`) strictly on visible frames (`gt_vis == 1`)
          4. Empty-Frame Suppression (`0.25 * softplus(max_logit + 1.0)`) strictly on absent frames (`gt_vis == 0`)
          5. Balanced Occlusion BCE (`occ_pos_weight=0.25`)
          6. Native-resolution `F.avg_pool2d` Deep Auxiliary supervision at `Hp x Wp` / `g x g`
          7. Zero-ignore fast path when `ignore_pixel_mask is None`
    """

    def __init__(
        self,
        *,
        loss_version: str = "v1",
        bce_weight: float = 1.0,
        focal_weight: float = 2.0,
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.25,
        dice_weight: float = 1.0,
        boundary_weight: float | None = None,
        boundary_radius: int = 2,
        occ_weight: float = 0.5,
        prompt_recon_weight: float = 0.05,
        aux_weight: float = 0.4,
        dice_eps: float = 1.0,
        # Gen 3 v2.1 parameters (#310 + #329 gradient-balance fix)
        ohem_weight: float = 1.0,
        ohem_top_frac: float = 0.25,
        ohem_min_pixels: int = 4096,
        ohem_pos_weight: float = 1.5,
        v2_boundary_weight: float | None = None,
        ohem_label_smoothing: float = 0.0,
        lovasz_weight: float = 0.35,
        lovasz_num_points: int = 16384,
        lovasz_error_ordered: bool = True,
        tversky_weight: float = 0.75,
        tversky_alpha: float = 0.40,
        tversky_beta: float = 0.60,
        boundary_tversky_weight: float = 0.0,
        corr_aux_weight: float = 0.0,
        empty_max_logit_weight: float = 0.25,
        empty_max_logit_margin: float = 1.0,
        empty_topk_pixels: int = 1024,
        scale_area_beta: float = 0.35,
        scale_area_ref: float = 0.02,
        scale_area_min: float = 0.0005,
        scale_area_max: float = 3.0,
        occ_pos_weight: float | None = None,
        occ_focal_gamma: float = 0.0,
        joint_empty_weight: float = 0.0,
        pointrend_weight: float = 0.0,
        unc_weight: float = 0.0,
        pass1_aux_weight: float = 0.0,
        distractor_loss_weight: float = 0.0,
        distractor_margin: float = 0.5,
        distractor_gamma: float = 1.0,
        distractor_guard_radius: int = 2,
        aux_native_res: bool = True,
    ) -> None:
        super().__init__()
        lv = str(loss_version).strip().lower()
        if lv not in ("v1", "v2"):
            raise ValueError(f"Unsupported VOSLoss loss_version={loss_version!r}; expected 'v1' or 'v2'")
        self.loss_version = lv

        self.bce_weight = float(bce_weight)
        self.focal_weight = float(focal_weight)
        self.focal_gamma = float(focal_gamma)
        self.focal_alpha = float(focal_alpha)
        self.dice_weight = float(dice_weight)
        if lv == "v2" and v2_boundary_weight is not None:
            self.boundary_weight = float(v2_boundary_weight)
        elif boundary_weight is not None:
            self.boundary_weight = float(boundary_weight)
        else:
            self.boundary_weight = 0.25 if lv == "v2" else 0.5
        self.boundary_radius = int(boundary_radius)
        self.occ_weight = float(occ_weight)
        self.prompt_recon_weight = float(prompt_recon_weight)
        self.aux_weight = float(aux_weight)
        self.dice_eps = float(dice_eps)

        self.ohem_weight = float(ohem_weight)
        self.ohem_top_frac = float(ohem_top_frac)
        self.ohem_min_pixels = int(ohem_min_pixels)
        self.ohem_pos_weight = float(ohem_pos_weight)
        self.ohem_label_smoothing = float(ohem_label_smoothing)
        self.lovasz_weight = float(lovasz_weight)
        self.lovasz_num_points = int(lovasz_num_points)
        self.lovasz_error_ordered = bool(lovasz_error_ordered)
        self.tversky_weight = float(tversky_weight)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.boundary_tversky_weight = float(boundary_tversky_weight)
        self.corr_aux_weight = float(corr_aux_weight)
        self.empty_max_logit_weight = float(empty_max_logit_weight)
        self.empty_max_logit_margin = float(empty_max_logit_margin)
        self.empty_topk_pixels = max(1, int(empty_topk_pixels))
        self.scale_area_beta = float(scale_area_beta)
        self.scale_area_ref = float(scale_area_ref)
        self.scale_area_min = float(scale_area_min)
        self.scale_area_max = float(scale_area_max)
        self.occ_pos_weight = float(occ_pos_weight) if occ_pos_weight is not None else 1.0
        self.occ_focal_gamma = float(max(0.0, float(occ_focal_gamma)))
        self.joint_empty_weight = float(max(0.0, float(joint_empty_weight)))
        self.pointrend_weight = float(max(0.0, float(pointrend_weight)))
        self.unc_weight = float(max(0.0, float(unc_weight)))
        self.pass1_aux_weight = float(max(0.0, float(pass1_aux_weight)))
        self.distractor_loss_weight = float(max(0.0, float(distractor_loss_weight)))
        self.distractor_margin = float(distractor_margin)
        self.distractor_gamma = float(max(0.0, float(distractor_gamma)))
        self.distractor_guard_radius = max(0, int(distractor_guard_radius))
        self.aux_native_res = bool(aux_native_res)
        self._scalar_cache: dict[tuple[torch.device, float], torch.Tensor] = {}

    def _device_scalar(self, device: torch.device, value: float) -> torch.Tensor:
        key = (device, value)
        t = self._scalar_cache.get(key)
        if t is None:
            with torch.inference_mode(False):  # G18-C: never cache an inference tensor
                t = torch.tensor(value, dtype=torch.float32, device=device)
            self._scalar_cache[key] = t
        return t

    def set_ohem_top_frac(self, frac: float) -> None:
        """Dynamically update OHEM top fraction (e.g., 0.35 -> 0.15 Gen 4 anneal; no-op on v1)."""
        self.ohem_top_frac = float(max(1e-4, min(1.0, float(frac))))

    def set_empty_max_logit_weight(self, weight: float) -> None:
        """Dynamically update empty-frame suppression weight (e.g., 0.25 -> 0.10 WSD cooldown; no-op on v1)."""
        self.empty_max_logit_weight = float(max(0.0, float(weight)))

    def set_occ_pos_weight(self, weight: float) -> None:
        """Dynamically update `occ_head` positive-class weight (`R6-1` prior calibration)."""
        self.occ_pos_weight = float(max(1e-4, float(weight)))

    def set_occ_focal_gamma(self, gamma: float) -> None:
        """Dynamically update `occ_head` focal exponent (`R6-1` decoupled focal calibration)."""
        self.occ_focal_gamma = float(max(0.0, float(gamma)))

    def set_joint_empty_weight(self, weight: float) -> None:
        """Dynamically update joint `z_joint` empty-frame suppression weight (`R6-1`)."""
        self.joint_empty_weight = float(max(0.0, float(weight)))

    def set_pointrend_weight(self, weight: float) -> None:
        """Dynamically update post-decoder `PointRendHead` sparse BCE loss weight (Gen 6)."""
        self.pointrend_weight = float(max(0.0, float(weight)))

    def set_unc_weight(self, weight: float) -> None:
        """Dynamically update Gen 7 `DecoderIterCorr2Pass` boundary-weighted FocalBCE uncertainty weight."""
        self.unc_weight = float(max(0.0, float(weight)))

    def set_pass1_aux_weight(self, weight: float) -> None:
        """Dynamically update Gen 7 `DecoderIterCorr2Pass` Pass-1 `s=4` lightweight supervision weight."""
        self.pass1_aux_weight = float(max(0.0, float(weight)))

    def set_distractor_loss_weight(self, weight: float) -> None:
        """Dynamically update Gen 8 same-video sibling distractor loss weight (`L_dist_logit`)."""
        self.distractor_loss_weight = float(max(0.0, float(weight)))

    def set_lovasz_weight(self, weight: float) -> None:
        """Dynamically update sampled Lovász-Hinge loss weight (no-op on v1)."""
        self.lovasz_weight = float(max(0.0, float(weight)))

    def set_aux_weight(self, weight: float) -> None:
        """Dynamically update deep auxiliary loss weight (e.g., 0.35 -> 0.10 cosine decay)."""
        self.aux_weight = float(max(0.0, float(weight)))

    def set_boundary_tversky_weight(self, weight: float) -> None:
        """Dynamically update Boundary-Band Tversky weight (Gen 5 R5-3; safe no-op on v1)."""
        self.boundary_tversky_weight = float(max(0.0, float(weight)))

    def set_corr_aux_weight(self, weight: float) -> None:
        """Dynamically update bidirectional cost-volume auxiliary loss weight (Gen 5 R5-4)."""
        self.corr_aux_weight = float(max(0.0, float(weight)))

    def _mask_loss_single_scale(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        pixel_valid: torch.Tensor | None,
        frame_valid: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute v1 `(bce_focal_loss, dice_loss, total_mask_loss)` in FP32 with zero-ignore fast path.

        Shapes:
          - `logits`, `targets`: `(B, T_sub, 1, H, W)` FP32
          - `pixel_valid`: `(B, T_sub, 1, H, W)` FP32 `{0, 1}` or `None` (zero-ignore fast path)
          - `frame_valid`: `(B, T_sub)` FP32 `{0, 1}`
          - `sample_weights`: `(B,)` FP32
        """
        bsz, t_sub, _, h, w = logits.shape
        zero = logits.reshape(-1)[:0].sum() * 0.0
        if t_sub == 0:
            return zero, zero, zero

        frame_act = (frame_valid > 0.0) & (sample_weights.view(bsz, 1) > 0.0)
        if pixel_valid is None:
            pix_act = frame_act.view(bsz, t_sub, 1, 1, 1).expand_as(logits)
        else:
            pix_act = (pixel_valid > 0.0) & frame_act.view(bsz, t_sub, 1, 1, 1)
        logits = torch.where(pix_act, logits, torch.zeros_like(logits))
        targets = torch.where(pix_act, targets, torch.zeros_like(targets))

        bce_raw = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)

        if self.focal_weight > 0.0:
            p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
            alpha_t = self.focal_alpha * targets + (1.0 - self.focal_alpha) * (1.0 - targets)
            focal_raw = alpha_t * ((1.0 - p_t).clamp_(min=0.0) ** self.focal_gamma) * bce_raw
            pix_loss = self.bce_weight * bce_raw + self.focal_weight * focal_raw
        else:
            pix_loss = self.bce_weight * bce_raw

        if self.boundary_weight > 0.0:
            with torch.no_grad():
                band = _morphological_boundary_band(
                    targets.reshape(bsz * t_sub, 1, h, w), radius=self.boundary_radius
                ).reshape(bsz, t_sub, 1, h, w)
                b_mult = 1.0 + self.boundary_weight * band
                pix_w: torch.Tensor | None = b_mult if pixel_valid is None else (pixel_valid * b_mult)
        else:
            pix_w = pixel_valid

        if pix_w is None:
            # Zero-ignore, zero-boundary fast path: exact spatial mean
            has_valid_pix = frame_valid
            frame_bce_focal = pix_loss.mean(dim=(2, 3, 4))
        else:
            frame_pix_denom = pix_w.sum(dim=(2, 3, 4))  # (B, T_sub)
            has_valid_pix = (frame_pix_denom > 0.0).float() * frame_valid
            frame_bce_focal = (pix_loss * pix_w).sum(dim=(2, 3, 4)) / frame_pix_denom.clamp(min=1.0)

        # Soft Dice per frame strictly over valid non-ignored pixels.
        if pixel_valid is None:
            inter = (probs * targets).sum(dim=(2, 3, 4))
            denom = probs.sum(dim=(2, 3, 4)) + targets.sum(dim=(2, 3, 4))
        else:
            p_masked = probs * pixel_valid
            t_masked = targets * pixel_valid
            inter = (p_masked * t_masked).sum(dim=(2, 3, 4))
            denom = p_masked.sum(dim=(2, 3, 4)) + t_masked.sum(dim=(2, 3, 4))
        frame_dice = 1.0 - (2.0 * inter + self.dice_eps) / (denom + self.dice_eps)

        fw = has_valid_pix * sample_weights.view(bsz, 1)
        fw_sum = fw.sum().clamp(min=1.0)
        any_valid = (fw.sum() > 0.0).float()

        loss_bf = torch.where(fw > 0.0, frame_bce_focal * fw, torch.zeros_like(frame_bce_focal)).sum() / fw_sum * any_valid
        loss_dice = torch.where(fw > 0.0, frame_dice * fw, torch.zeros_like(frame_dice)).sum() / fw_sum * any_valid
        total = loss_bf + self.dice_weight * loss_dice
        return loss_bf, loss_dice, total

    def _mask_loss_v2(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        pixel_valid: torch.Tensor | None,
        frame_valid: torch.Tensor,
        sample_weights: torch.Tensor,
        *,
        gt_vis_override: torch.Tensor | None = None,
        scale_w_override: torch.Tensor | None = None,
        is_soft_targets: bool = False,
        lightweight: bool = False,
        return_bd_tversky: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Compute v2/v2.3 `(ohem_bce, lovasz, tversky, empty_supp, total[, bd_tversky])` in FP32 (zero D2H sync).

        Shapes:
          - `logits`, `targets`: `(B, T_sub, 1, H, W)` FP32 (caller ensures contiguous slices)
          - `pixel_valid`: `(B, T_sub, 1, H, W)` FP32 `{0, 1}` or `None` (zero-ignore fast path)
          - `frame_valid`: `(B, T_sub)` FP32 `{0, 1}`
          - `sample_weights`: `(B,)` FP32
        """
        bsz, t_sub, _, h, w = logits.shape
        zero = logits.reshape(-1)[:0].sum() * 0.0
        if t_sub == 0:
            if return_bd_tversky:
                return zero, zero, zero, zero, zero, zero
            return zero, zero, zero, zero, zero

        n_frames = bsz * t_sub
        hw = h * w
        device = logits.device
        # Pre-sanitize logits & targets on ignored/invalid pixels BEFORE boundary dilation, fg_area, BCE, Lovasz, Tversky!
        frame_act = (frame_valid > 0.0) & (sample_weights.view(bsz, 1) > 0.0)
        if pixel_valid is None:
            pix_act = frame_act.view(bsz, t_sub, 1, 1, 1).expand_as(logits)
        else:
            pix_act = (pixel_valid > 0.0) & frame_act.view(bsz, t_sub, 1, 1, 1)
        logits = torch.where(pix_act, logits, torch.zeros_like(logits))
        targets = torch.where(pix_act, targets, torch.zeros_like(targets))

        with torch.no_grad():
            if pixel_valid is None:
                valid_count = torch.full((bsz, t_sub), float(hw), dtype=torch.float32, device=device)
                has_valid_pix = frame_valid
                fg_area = targets.sum(dim=(2, 3, 4)) if (gt_vis_override is None or scale_w_override is None) else None
            else:
                valid_count = pixel_valid.sum(dim=(2, 3, 4))
                has_valid_pix = (valid_count > 0.0).float() * frame_valid
                fg_area = (
                    (targets * pixel_valid).sum(dim=(2, 3, 4))
                    if (gt_vis_override is None or scale_w_override is None)
                    else None
                )

            if gt_vis_override is not None:
                gt_vis = gt_vis_override
            else:
                assert fg_area is not None
                gt_vis = (fg_area > 0.5).float()

            if scale_w_override is not None:
                scale_w = scale_w_override
            elif self.scale_area_beta > 0.0:
                assert fg_area is not None
                area_frac = (fg_area / valid_count.clamp(min=1.0)).clamp(min=self.scale_area_min)
                scale_w = (self.scale_area_ref / area_frac).pow(self.scale_area_beta).clamp(
                    1.0, self.scale_area_max
                )
            else:
                scale_w = torch.ones((bsz, t_sub), dtype=torch.float32, device=device)

        fw = has_valid_pix * sample_weights.view(bsz, 1)  # (B, T_sub)
        fw_sum = fw.sum().clamp(min=1.0)
        any_valid = (fw.sum() > 0.0).float()

        vis_fw = fw * gt_vis * scale_w
        vis_fw_sum = vis_fw.sum().clamp(min=1.0)
        any_vis = (vis_fw.sum() > 0.0).float()

        emp_fw = fw * (1.0 - gt_vis)
        emp_fw_sum = emp_fw.sum().clamp(min=1.0)
        any_emp = (emp_fw.sum() > 0.0).float()

        # Precompute morphological boundary band at most ONCE when needed by OHEM boundary_w or Boundary-Band Tversky
        need_ohem_band = (
            (not lightweight)
            and self.ohem_weight > 0.0
            and self.boundary_weight > 0.0
            and min(h, w) >= max(32, 2 * self.boundary_radius + 1)
        )
        need_bd_tversky = (
            (not lightweight)
            and self.boundary_tversky_weight > 0.0
            and min(h, w) >= (2 * self.boundary_radius + 1)
        )
        band: torch.Tensor | None = None
        if need_ohem_band or need_bd_tversky:
            with torch.no_grad():
                t_bin_bd = (targets > 0.0).float() if is_soft_targets else targets
                band = _morphological_boundary_band(
                    t_bin_bd.reshape(n_frames, 1, h, w), radius=self.boundary_radius
                ).reshape(bsz, t_sub, 1, h, w)

        # 1. Cutie Top-15% OHEM BCE (all valid frames, mild pos_w=1.5, boundary_w=0.25)
        if self.ohem_weight > 0.0:
            if self.ohem_label_smoothing > 0.0 and not is_soft_targets:
                eps = self.ohem_label_smoothing
                t_smooth = targets * (1.0 - eps) + 0.5 * eps
                t_bce = torch.where(gt_vis.view(bsz, t_sub, 1, 1, 1) > 0.5, t_smooth, targets)
            else:
                t_bce = targets

            if self.ohem_pos_weight != 1.0:
                pos_w_t = self._device_scalar(device, self.ohem_pos_weight)
                bce_raw = F.binary_cross_entropy_with_logits(
                    logits, t_bce, reduction="none", pos_weight=pos_w_t
                )
            else:
                bce_raw = F.binary_cross_entropy_with_logits(logits, t_bce, reduction="none")

            if need_ohem_band and band is not None:
                with torch.no_grad():
                    b_mult = 1.0 + self.boundary_weight * band
                    pix_w: torch.Tensor | None = b_mult if pixel_valid is None else (pixel_valid * b_mult)
            else:
                pix_w = pixel_valid

            k_ohem = min(hw, max(self.ohem_min_pixels, int(round(hw * self.ohem_top_frac))))
            if lightweight or k_ohem >= hw or self.ohem_top_frac >= 1.0:
                if pix_w is None:
                    frame_ohem = bce_raw.mean(dim=(2, 3, 4))
                else:
                    frame_ohem = (bce_raw * pix_w).sum(dim=(2, 3, 4)) / pix_w.sum(dim=(2, 3, 4)).clamp(min=1.0)
            else:
                bce_flat = bce_raw.reshape(n_frames, hw)
                if pix_w is None:
                    with torch.no_grad():
                        idx_ohem = torch.topk(
                            bce_flat, k=k_ohem, dim=-1, largest=True, sorted=False
                        ).indices
                    frame_ohem = bce_flat.gather(1, idx_ohem).mean(dim=1).reshape(bsz, t_sub)
                else:
                    pw_flat = pix_w.reshape(n_frames, hw)
                    with torch.no_grad():
                        score_ohem = bce_flat * pw_flat
                        if pixel_valid is not None:
                            score_ohem.masked_fill_(pixel_valid.reshape(n_frames, hw) <= 0.5, -1.0)
                        idx_ohem = torch.topk(
                            score_ohem, k=k_ohem, dim=-1, largest=True, sorted=False
                        ).indices
                    sel_bce = bce_flat.gather(1, idx_ohem)
                    sel_w = pw_flat.gather(1, idx_ohem)
                    frame_ohem = (
                        (sel_bce * sel_w).sum(dim=1) / sel_w.sum(dim=1).clamp(min=1.0)
                    ).reshape(bsz, t_sub)
            loss_ohem = torch.where(fw > 0.0, frame_ohem * fw, torch.zeros_like(frame_ohem)).sum() / fw_sum * any_valid
        else:
            loss_ohem = zero

        # 2. FG-guaranteed + error-ordered hardest-FP Symmetric Lovász-Hinge (strictly on gt_vis == 1)
        if (not lightweight) and self.lovasz_weight > 0.0:
            t_lov = (targets > 0.0).float() if is_soft_targets else targets
            pv_flat_lov = None if pixel_valid is None else pixel_valid.reshape(n_frames, hw)
            frame_lovasz = _sampled_lovasz_hinge_visible(
                logits.reshape(n_frames, hw),
                t_lov.reshape(n_frames, hw),
                pv_flat_lov,
                n_pts=self.lovasz_num_points,
                error_ordered=self.lovasz_error_ordered,
            ).reshape(bsz, t_sub)
            loss_lovasz = torch.where(vis_fw > 0.0, frame_lovasz * vis_fw, torch.zeros_like(frame_lovasz)).sum() / vis_fw_sum * any_vis
        else:
            loss_lovasz = zero

        # 3. Empty-Safe Tversky (0.40 FP, 0.60 FN) + Gen 5 (`R5-3`) Boundary-Band Tversky strictly on gt_vis == 1
        probs: torch.Tensor | None = None
        if self.tversky_weight > 0.0 or need_bd_tversky:
            probs = torch.sigmoid(logits)

        if self.tversky_weight > 0.0:
            assert probs is not None
            if pixel_valid is None:
                tp = (probs * targets).sum(dim=(2, 3, 4))
                fp = (probs * (1.0 - targets)).sum(dim=(2, 3, 4))
                fn = ((1.0 - probs) * targets).sum(dim=(2, 3, 4))
            else:
                p_m = probs * pixel_valid
                t_m = targets * pixel_valid
                tp = (p_m * t_m).sum(dim=(2, 3, 4))
                fp = (p_m * (1.0 - targets)).sum(dim=(2, 3, 4))
                fn = ((1.0 - probs) * t_m).sum(dim=(2, 3, 4))
            frame_tversky = 1.0 - (tp + self.dice_eps) / (
                tp + self.tversky_alpha * fp + self.tversky_beta * fn + self.dice_eps
            )
            loss_tversky = torch.where(vis_fw > 0.0, frame_tversky * vis_fw, torch.zeros_like(frame_tversky)).sum() / vis_fw_sum * any_vis
        else:
            loss_tversky = zero

        if need_bd_tversky and band is not None:
            assert probs is not None
            bw = band if pixel_valid is None else (band * pixel_valid)
            p_b = probs * bw
            t_b = targets * bw
            tp_b = (p_b * targets).sum(dim=(2, 3, 4))
            fp_b = (p_b * (1.0 - targets)).sum(dim=(2, 3, 4))
            fn_b = ((1.0 - probs) * t_b).sum(dim=(2, 3, 4))
            frame_bd_tv = 1.0 - (tp_b + self.dice_eps) / (
                tp_b + self.tversky_alpha * fp_b + self.tversky_beta * fn_b + self.dice_eps
            )
            loss_bd_tversky = torch.where(vis_fw > 0.0, frame_bd_tv * vis_fw, torch.zeros_like(frame_bd_tv)).sum() / vis_fw_sum * any_vis
        else:
            loss_bd_tversky = zero

        # 4. Empty-Frame Suppression (#329 v2.1): top-k (k=min(1024, HW)) softplus(z + 1.0) mean on absent frames,
        #    normalized by fw_sum (total valid frames, NOT emp_fw_sum!) to eliminate single-pixel Dirac grad spikes!
        #    Cache `(top_z, top_z_valid)` on `self._last_empty_top_z` so `joint_empty` reuses it bit-exactly (256x faster!).
        top_z_cached: torch.Tensor | None = None
        top_z_valid_cached: torch.Tensor | None = None
        if self.empty_max_logit_weight > 0.0 or (not lightweight and self.joint_empty_weight > 0.0):
            k_emp = min(self.empty_topk_pixels, hw)
            if pixel_valid is None:
                if k_emp >= hw:
                    top_z_cached = logits.reshape(n_frames, hw)
                else:
                    top_z_cached = torch.topk(
                        logits.reshape(n_frames, hw), k=k_emp, dim=-1, largest=True, sorted=False
                    ).values
                if self.empty_max_logit_weight > 0.0:
                    frame_empty = F.softplus(top_z_cached + self.empty_max_logit_margin).mean(dim=-1).reshape(bsz, t_sub)
                    loss_empty = torch.where(emp_fw > 0.0, frame_empty * emp_fw, torch.zeros_like(frame_empty)).sum() / fw_sum * any_emp
                else:
                    loss_empty = zero
            else:
                # Ignored pixels get detached -1e4 -> exact 0 grad & softplus(-1e4+1)=0 even if selected!
                masked_logits = logits.masked_fill(pixel_valid <= 0.5, -1e4)
                if k_emp >= hw:
                    top_z_cached = masked_logits.reshape(n_frames, hw)
                    top_z_valid_cached = pixel_valid.reshape(n_frames, hw)
                else:
                    top_res = torch.topk(
                        masked_logits.reshape(n_frames, hw), k=k_emp, dim=-1, largest=True, sorted=False
                    )
                    top_z_cached = top_res.values
                    top_z_valid_cached = pixel_valid.reshape(n_frames, hw).gather(1, top_res.indices)
                if self.empty_max_logit_weight > 0.0:
                    frame_empty = F.softplus(top_z_cached + self.empty_max_logit_margin).mean(dim=-1).reshape(bsz, t_sub)
                    loss_empty = torch.where(emp_fw > 0.0, frame_empty * emp_fw, torch.zeros_like(frame_empty)).sum() / fw_sum * any_emp
                else:
                    loss_empty = zero
        else:
            loss_empty = zero
        if return_bd_tversky:
            self._last_empty_top_z = (top_z_cached, top_z_valid_cached)

        total = (
            self.ohem_weight * loss_ohem
            + self.lovasz_weight * loss_lovasz
            + self.tversky_weight * loss_tversky
            + self.boundary_tversky_weight * loss_bd_tversky
            + self.empty_max_logit_weight * loss_empty
        )
        if return_bd_tversky:
            return loss_ohem, loss_lovasz, loss_tversky, loss_empty, total, loss_bd_tversky
        return loss_ohem, loss_lovasz, loss_tversky, loss_empty, total

    @staticmethod
    def _mask_weighted_bilinear_resize(
        logits_5d: torch.Tensor,
        ign_5d: torch.Tensor | None,
        target_hw: tuple[int, int],
        *,
        src_ign_5d: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Resize 5D logits `(B, T, C, Hs, Ws)` to `(Ht, Wt)` without leaking fully-ignored source cells."""
        bsz_r, t_r, c_r, hs, ws = logits_5d.shape
        ht, wt = int(target_hw[0]), int(target_hw[1])
        if (hs, ws) == (ht, wt):
            return logits_5d, ign_5d
        n_fr = bsz_r * t_r
        z_4d = logits_5d.float().reshape(n_fr, c_r, hs, ws)
        if ign_5d is None and src_ign_5d is None:
            out_z = F.interpolate(z_4d, size=(ht, wt), mode="bilinear", align_corners=False).reshape(
                bsz_r, t_r, c_r, ht, wt
            )
            return out_z, None
        if ign_5d is not None:
            ign_raw_4d = ign_5d.float().reshape(n_fr, 1, ht, wt)
            ign_4d = torch.where(torch.isfinite(ign_raw_4d), ign_raw_4d.clamp(0.0, 1.0), torch.ones_like(ign_raw_4d))
        else:
            ign_4d = torch.zeros((n_fr, 1, ht, wt), dtype=torch.float32, device=logits_5d.device)
        if src_ign_5d is not None and src_ign_5d.shape[-2:] == (hs, ws):
            s_raw = src_ign_5d.float().reshape(n_fr, 1, hs, ws)
            s_clean = torch.where(torch.isfinite(s_raw), s_raw.clamp(0.0, 1.0), torch.ones_like(s_raw))
            src_v = (s_clean < 1.0).float()
        else:
            valid_t = (ign_4d < 1.0).float()
            if ht >= hs and wt >= ws and (ht % hs == 0) and (wt % ws == 0):
                src_v = F.max_pool2d(valid_t, kernel_size=(ht // hs, wt // ws), stride=(ht // hs, wt // ws))
            else:
                src_v = (F.interpolate(valid_t, size=(hs, ws), mode="area") > 0.0).float()
        z_safe = torch.where(src_v > 0.0, z_4d, torch.zeros_like(z_4d))
        z_num = F.interpolate(z_safe * src_v, size=(ht, wt), mode="bilinear", align_corners=False)
        v_interp = F.interpolate(src_v, size=(ht, wt), mode="bilinear", align_corners=False)
        out_z = (z_num / v_interp.clamp(min=1.0e-6)).reshape(bsz_r, t_r, c_r, ht, wt)
        ign_eff = torch.where(v_interp > 1.0e-6, ign_4d, torch.ones_like(ign_4d)).reshape(bsz_r, t_r, 1, ht, wt)
        return out_z, ign_eff

    @staticmethod
    def _downsample_for_aux(
        targets_prop: torch.Tensor,
        ign_prop: torch.Tensor | None,
        ha: int,
        wa: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Area-downsample targets (`F.interpolate(..., mode='area')`, 6x faster than stride-32 avg_pool2d)
        and conservatively max-pool ignore masks to `(ha, wa)`.
        """
        bsz, t_sub, _, h, w = targets_prop.shape
        n_fr = bsz * t_sub
        if ign_prop is None:
            t_2d = targets_prop.reshape(n_fr, 1, h, w)
            t_low = F.interpolate(t_2d, size=(ha, wa), mode="area").reshape(bsz, t_sub, 1, ha, wa)
            return t_low, None
        i_raw = ign_prop.float()
        i_clean = torch.where(torch.isfinite(i_raw), i_raw.clamp(0.0, 1.0), torch.ones_like(i_raw))
        t_clean = torch.where(i_clean < 1.0, targets_prop.float(), torch.zeros_like(targets_prop, dtype=torch.float32))
        t_2d = t_clean.reshape(n_fr, 1, h, w)
        t_low = F.interpolate(t_2d, size=(ha, wa), mode="area").reshape(bsz, t_sub, 1, ha, wa)
        i_2d = i_clean.reshape(n_fr, 1, h, w)
        if h >= ha and w >= wa and h % ha == 0 and w % wa == 0:
            kh, kw = h // ha, w // wa
            i_low = F.max_pool2d(i_2d, kernel_size=(kh, kw), stride=(kh, kw))
        else:
            i_low = F.adaptive_max_pool2d(i_2d, output_size=(ha, wa))
        return t_low, i_low.reshape(bsz, t_sub, 1, ha, wa)

    def forward(
        self,
        mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
        *,
        occ_logits: torch.Tensor | None = None,
        valid_frame_mask: torch.Tensor | None = None,
        ignore_pixel_mask: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
        aux_mask_logits: Sequence[torch.Tensor] | None = None,
        corr_aux_dict: dict[str, Any] | Sequence[Any] | None = None,
        corr_aux_weight: float | None = None,
        point_logits: torch.Tensor | None = None,
        point_coords: torch.Tensor | None = None,
        point_valid: torch.Tensor | None = None,
        pointrend_weight: float | None = None,
        unc_logits: torch.Tensor | None = None,
        pass1_mask_logits_s4: torch.Tensor | None = None,
        unc_weight: float | None = None,
        pass1_aux_weight: float | None = None,
        distractor_mask: torch.Tensor | None = None,
        distractor_loss_weight: float | None = None,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute FP32 VOS loss (`v1` or `v2`) and detached diagnostic metrics."""
        # Force FP32 computation even inside torch.autocast("cuda", dtype=bfloat16)
        with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):
            logits = mask_logits.float()
            targets = target_masks.float()
            if logits.ndim == 4:
                logits = logits.unsqueeze(2)
            if targets.ndim == 4:
                targets = targets.unsqueeze(2)
            if logits.shape[:3] != targets.shape[:3]:
                raise ValueError(
                    f"mask_logits shape {logits.shape} incompatible with target_masks {targets.shape}"
                )

            bsz, t_len, _, h, w = targets.shape
            device = logits.device

            if valid_frame_mask is None:
                vf = torch.ones((bsz, t_len), dtype=torch.float32, device=device)
            else:
                vf_raw = valid_frame_mask.to(device=device, dtype=torch.float32)
                vf = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))

            if sample_weights is None:
                sw = torch.ones((bsz,), dtype=torch.float32, device=device)
            else:
                sw_raw = sample_weights.to(device=device, dtype=torch.float32)
                sw = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))

            # Sanitize ignore_pixel_mask ONCE before mask-weighted resize and any downstream head!
            ign_full: torch.Tensor | None
            ign_src_clean: torch.Tensor | None = None
            pv: torch.Tensor | None
            if ignore_pixel_mask is None:
                ign_full = None
                pv = None
            else:
                ign = ignore_pixel_mask.to(device=device, dtype=torch.float32)
                if ign.ndim == 4:
                    ign = ign.unsqueeze(2)
                ign = torch.where(torch.isfinite(ign), ign.clamp(0.0, 1.0), torch.ones_like(ign))
                ign_src_clean = ign
                if ign.shape[-2:] != (h, w):
                    ign = F.interpolate(
                        ign.reshape(bsz * t_len, 1, ign.shape[-2], ign.shape[-1]),
                        size=(h, w),
                        mode="nearest",
                    ).reshape(bsz, t_len, 1, h, w)
                ign_full = ign

            if logits.shape != targets.shape:
                logits, ign_eff = self._mask_weighted_bilinear_resize(
                    logits, ign_full, (h, w), src_ign_5d=ign_src_clean
                )
                if ign_eff is not None:
                    ign_full = ign_eff

            frame_sw_act = ((vf > 0.0) & (sw.view(bsz, 1) > 0.0)).view(bsz, t_len, 1, 1, 1)
            if ign_full is not None:
                pv = (1.0 - ign_full) * vf.view(bsz, t_len, 1, 1, 1)
                pix_act_all = (ign_full < 1.0) & frame_sw_act
                targets = torch.where(pix_act_all, targets, torch.zeros_like(targets))
                logits = torch.where(pix_act_all, logits, torch.zeros_like(logits))
            else:
                pix_act_all = frame_sw_act
                targets = torch.where(pix_act_all, targets, torch.zeros_like(targets))
                logits = torch.where(pix_act_all, logits, torch.zeros_like(logits))

            zero = logits.reshape(-1)[:0].sum() * 0.0
            # Slice contiguous propagation tensors once (eliminates repeated 29 MB reshape copies in v2!)
            logits_prop = logits[:, 1:].contiguous() if t_len > 1 else logits[:, 1:]
            targets_prop = targets[:, 1:].contiguous() if t_len > 1 else targets[:, 1:]
            pv_prop = None if pv is None else pv[:, 1:].contiguous()
            pv_t0 = None if pv is None else pv[:, :1].contiguous()

            # Precompute exact full-res propagation visibility & scale weights once (reused by occ + native aux)
            if t_len > 1:
                with torch.no_grad():
                    if pv_prop is None:
                        fg_prop = targets_prop.sum(dim=(2, 3, 4))
                        valid_area_prop = torch.full(
                            (bsz, t_len - 1), float(h * w), dtype=torch.float32, device=device
                        )
                    else:
                        fg_prop = (targets_prop * pv_prop).sum(dim=(2, 3, 4))
                        valid_area_prop = pv_prop.sum(dim=(2, 3, 4)).clamp(min=1.0)
                    gt_vis_prop = (fg_prop > 0.5).float()
                    if self.loss_version == "v2" and self.scale_area_beta > 0.0:
                        area_frac_prop = (fg_prop / valid_area_prop).clamp(min=self.scale_area_min)
                        scale_w_prop = (
                            (self.scale_area_ref / area_frac_prop)
                            .pow(self.scale_area_beta)
                            .clamp(1.0, self.scale_area_max)
                        )
                    else:
                        scale_w_prop = torch.ones((bsz, t_len - 1), dtype=torch.float32, device=device)
            else:
                gt_vis_prop = None
                scale_w_prop = None

            # Primary propagation loss strictly on frames t = 1..T-1
            if self.loss_version == "v1":
                if t_len > 1:
                    prop_bf, prop_dice, prop_total = self._mask_loss_single_scale(
                        logits_prop,
                        targets_prop,
                        pv_prop,
                        vf[:, 1:],
                        sw,
                    )
                else:
                    prop_bf = prop_dice = prop_total = zero
                prop_lovasz = zero
                prop_empty = zero
                prop_bd_tversky = zero
            else:
                if t_len > 1:
                    (
                        prop_bf,
                        prop_lovasz,
                        prop_dice,
                        prop_empty,
                        prop_total,
                        prop_bd_tversky,
                    ) = self._mask_loss_v2(
                        logits_prop,
                        targets_prop,
                        pv_prop,
                        vf[:, 1:],
                        sw,
                        gt_vis_override=gt_vis_prop,
                        scale_w_override=scale_w_prop,
                        is_soft_targets=False,
                        return_bd_tversky=True,
                    )
                else:
                    prop_bf = prop_lovasz = prop_dice = prop_empty = prop_total = prop_bd_tversky = zero

            total_loss = prop_total

            # Optional small t = 0 prompt reconstruction term (lightweight BCE+Tversky in v2 avoids 2ms sort overhead)
            if self.prompt_recon_weight > 0.0:
                logits_t0 = logits[:, :1].contiguous()
                targets_t0 = targets[:, :1].contiguous()
                if self.loss_version == "v1":
                    _, _, recon_loss = self._mask_loss_single_scale(
                        logits_t0,
                        targets_t0,
                        pv_t0,
                        vf[:, :1],
                        sw,
                    )
                else:
                    _, _, _, _, recon_loss = self._mask_loss_v2(
                        logits_t0,
                        targets_t0,
                        pv_t0,
                        vf[:, :1],
                        sw,
                        lightweight=True,
                    )
                total_loss = total_loss + self.prompt_recon_weight * recon_loss
            else:
                recon_loss = zero

            # Optional occlusion / presence classification loss on t = 1..T-1 (with Gen 6 R6-1 focal & prior calibration)
            occ_sub: torch.Tensor | None = None
            if occ_logits is not None and t_len > 1:
                occ_l = occ_logits.float()
                if occ_l.ndim == 3:
                    occ_l = occ_l[:, :, 0]
                occ_sub = occ_l[:, 1:]

            if occ_sub is not None and self.occ_weight > 0.0 and t_len > 1:
                assert gt_vis_prop is not None
                fw_occ = vf[:, 1:] * sw.view(bsz, 1)
                occ_act = fw_occ > 0.0
                occ_in = torch.where(occ_act, occ_sub, torch.zeros_like(occ_sub))
                if self.occ_pos_weight != 1.0:
                    occ_pw = self._device_scalar(device, self.occ_pos_weight)
                    occ_bce = F.binary_cross_entropy_with_logits(
                        occ_in, gt_vis_prop, reduction="none", pos_weight=occ_pw
                    )
                else:
                    occ_bce = F.binary_cross_entropy_with_logits(occ_in, gt_vis_prop, reduction="none")
                if self.occ_focal_gamma > 0.0:
                    occ_p = torch.sigmoid(occ_in)
                    occ_pt = occ_p * gt_vis_prop + (1.0 - occ_p) * (1.0 - gt_vis_prop)
                    occ_bce = ((1.0 - occ_pt).clamp(min=0.0) ** self.occ_focal_gamma) * occ_bce
                fw_occ_sum = fw_occ.sum().clamp(min=1.0)
                any_valid_occ = (fw_occ.sum() > 0.0).float()
                occ_loss = (
                    torch.where(occ_act, occ_bce * fw_occ, torch.zeros_like(occ_bce)).sum()
                    / fw_occ_sum
                    * any_valid_occ
                )
                total_loss = total_loss + self.occ_weight * occ_loss
            else:
                occ_loss = zero

            # Optional Gen 6 (`R6-1`) joint probability-product empty-frame suppression on absent frames
            if occ_sub is not None and self.joint_empty_weight > 0.0 and t_len > 1:
                assert gt_vis_prop is not None
                if pv_prop is None:
                    has_vp_je = vf[:, 1:]
                else:
                    has_vp_je = (pv_prop.sum(dim=(2, 3, 4)) > 0.0).float() * vf[:, 1:]
                fw_je = has_vp_je * sw.view(bsz, 1)
                fw_je_sum = fw_je.sum().clamp(min=1.0)
                emp_fw_je = fw_je * (1.0 - gt_vis_prop)
                any_emp_je = (emp_fw_je.sum() > 0.0).float()
                emp_act_je = emp_fw_je > 0.0
                occ_je = torch.where(emp_act_je, occ_sub, torch.zeros_like(occ_sub))
                cached_top = getattr(self, "_last_empty_top_z", None)
                self._last_empty_top_z = None
                if self.loss_version == "v2" and cached_top is not None and cached_top[0] is not None:
                    top_z_je = torch.where(
                        emp_act_je.reshape(bsz * (t_len - 1), 1),
                        cached_top[0],
                        torch.zeros_like(cached_top[0]),
                    )
                    joint_empty_loss = compute_joint_empty_from_top_z(
                        top_z_je,
                        cached_top[1],
                        occ_je,
                        emp_fw_je,
                        fw_je_sum,
                        any_emp_je,
                        margin=self.empty_max_logit_margin,
                    )
                else:
                    joint_empty_loss = _compute_joint_empty_loss(
                        logits_prop,
                        occ_je,
                        pv_prop,
                        emp_fw_je,
                        fw_je_sum,
                        any_emp_je,
                        topk_pixels=self.empty_topk_pixels,
                        margin=self.empty_max_logit_margin,
                    )
                total_loss = total_loss + self.joint_empty_weight * joint_empty_loss
            else:
                self._last_empty_top_z = None
                joint_empty_loss = zero

            # Optional multi-scale / deep auxiliary supervision heads
            aux_loss_total = zero
            ign_src_prop = None if (ign_src_clean is None or t_len <= 1) else ign_src_clean[:, 1:].contiguous()
            frame_sw_prop = ((vf[:, 1:] > 0.0) & (sw.view(bsz, 1) > 0.0)).view(bsz, max(0, t_len - 1), 1, 1, 1)
            if aux_mask_logits and self.aux_weight > 0.0 and t_len > 1:
                n_aux = len(aux_mask_logits)
                ign_prop = None if ign_full is None else ign_full[:, 1:].contiguous()
                for aux in aux_mask_logits:
                    aux_f = aux.float()
                    if aux_f.ndim == 4:
                        aux_f = aux_f.unsqueeze(2)
                    aux_prop = aux_f[:, 1:].contiguous()
                    aux_prop = torch.where(frame_sw_prop, aux_prop, torch.zeros_like(aux_prop))
                    ha, wa = aux_prop.shape[-2], aux_prop.shape[-1]
                    if ign_src_prop is not None and ign_src_prop.shape[-2:] == (ha, wa):
                        aux_prop = torch.where(ign_src_prop < 1.0, aux_prop, torch.zeros_like(aux_prop))
                    if self.loss_version == "v1":
                        pv_aux_in = pv_prop
                        if (ha, wa) != (h, w):
                            aux_prop, ign_aux_eff = self._mask_weighted_bilinear_resize(
                                aux_prop, ign_prop, (h, w), src_ign_5d=ign_src_prop
                            )
                            if ign_aux_eff is not None:
                                pv_aux_in = (1.0 - ign_aux_eff) * vf[:, 1:].view(bsz, t_len - 1, 1, 1, 1)
                        _, _, a_loss = self._mask_loss_single_scale(
                            aux_prop,
                            targets_prop,
                            pv_aux_in,
                            vf[:, 1:],
                            sw,
                        )
                    else:
                        if self.aux_native_res and (ha, wa) != (h, w):
                            t_aux, ign_aux = self._downsample_for_aux(
                                targets_prop, ign_prop, ha, wa
                            )
                            if ign_src_prop is not None and ign_src_prop.shape[-2:] == (ha, wa):
                                ign_aux = ign_src_prop
                            pv_aux = (
                                None
                                if ign_aux is None
                                else (1.0 - ign_aux) * vf[:, 1:].view(bsz, t_len - 1, 1, 1, 1)
                            )
                            _, _, _, _, a_loss = self._mask_loss_v2(
                                aux_prop,
                                t_aux,
                                pv_aux,
                                vf[:, 1:],
                                sw,
                                gt_vis_override=gt_vis_prop,
                                scale_w_override=scale_w_prop,
                                is_soft_targets=True,
                                lightweight=True,
                            )
                        else:
                            pv_aux_in = pv_prop
                            if (ha, wa) != (h, w):
                                aux_prop, ign_aux_eff = self._mask_weighted_bilinear_resize(
                                    aux_prop, ign_prop, (h, w), src_ign_5d=ign_src_prop
                                )
                                if ign_aux_eff is not None:
                                    pv_aux_in = (1.0 - ign_aux_eff) * vf[:, 1:].view(bsz, t_len - 1, 1, 1, 1)
                            _, _, _, _, a_loss = self._mask_loss_v2(
                                aux_prop,
                                targets_prop,
                                pv_aux_in,
                                vf[:, 1:],
                                sw,
                                gt_vis_override=gt_vis_prop,
                                scale_w_override=scale_w_prop,
                                is_soft_targets=False,
                            )
                    aux_loss_total = aux_loss_total + (a_loss / float(n_aux))
                total_loss = total_loss + self.aux_weight * aux_loss_total

            # Optional Gen 5 (`R5-4`) free-transpose bidirectional cost-volume auxiliary supervision
            eff_corr_w = self.corr_aux_weight if corr_aux_weight is None else float(max(0.0, corr_aux_weight))
            if corr_aux_dict and eff_corr_w > 0.0 and t_len > 1:
                corr_aux_loss = compute_corr_aux_loss(
                    corr_aux_dict,
                    targets,
                    gt_vis_prop,
                    valid_frame_mask=vf[:, 1:],
                    ignore_pixel_mask=ignore_pixel_mask,
                    sample_weights=sw,
                    dice_eps=self.dice_eps,
                )
                total_loss = total_loss + eff_corr_w * corr_aux_loss
            else:
                corr_aux_loss = zero

            # Optional Gen 6C post-decoder PointRend balanced Focal-BCE + Soft-Dice supervision
            eff_pr_w = self.pointrend_weight if pointrend_weight is None else float(max(0.0, pointrend_weight))
            if point_logits is not None and point_coords is not None and eff_pr_w > 0.0 and t_len > 1:
                pointrend_loss = compute_pointrend_loss(
                    point_logits,
                    point_coords,
                    targets,
                    gt_vis=gt_vis_prop,
                    valid_frame_mask=vf[:, 1:],
                    ignore_pixel_mask=ign_full,
                    point_valid=point_valid,
                    sample_weights=sw,
                )
                total_loss = total_loss + eff_pr_w * pointrend_loss
            else:
                pointrend_loss = zero

            # Optional Gen 7 DecoderIterCorr2Pass Pass-1 s=4 lightweight supervision & uncertainty error loss (`#667`)
            eff_p1_w = self.pass1_aux_weight if pass1_aux_weight is None else float(max(0.0, pass1_aux_weight))
            if pass1_mask_logits_s4 is not None and eff_p1_w > 0.0 and t_len > 1:
                p1_f = pass1_mask_logits_s4.float()
                if p1_f.ndim == 4:
                    p1_f = p1_f.unsqueeze(2)
                p1_prop = p1_f[:, 1:].contiguous()
                p1_prop = torch.where(frame_sw_prop, p1_prop, torch.zeros_like(p1_prop))
                h4_p, w4_p = int(p1_prop.shape[-2]), int(p1_prop.shape[-1])
                if ign_src_prop is not None and ign_src_prop.shape[-2:] == (h4_p, w4_p):
                    p1_prop = torch.where(ign_src_prop < 1.0, p1_prop, torch.zeros_like(p1_prop))
                ign_prop_p1 = None if ign_full is None else ign_full[:, 1:].contiguous()
                if self.loss_version == "v1":
                    pv_p1_in = pv_prop
                    if (h4_p, w4_p) != (h, w):
                        p1_up, ign_p1_eff = self._mask_weighted_bilinear_resize(
                            p1_prop, ign_prop_p1, (h, w), src_ign_5d=ign_src_prop
                        )
                        if ign_p1_eff is not None:
                            pv_p1_in = (1.0 - ign_p1_eff) * vf[:, 1:].view(bsz, t_len - 1, 1, 1, 1)
                    else:
                        p1_up = p1_prop
                    _, _, pass1_s4_loss = self._mask_loss_single_scale(
                        p1_up, targets_prop, pv_p1_in, vf[:, 1:], sw
                    )
                else:
                    t_p1, ign_p1 = self._downsample_for_aux(targets_prop, ign_prop_p1, h4_p, w4_p)
                    if ign_src_prop is not None and ign_src_prop.shape[-2:] == (h4_p, w4_p):
                        ign_p1 = ign_src_prop
                    pv_p1 = (
                        None
                        if ign_p1 is None
                        else (1.0 - ign_p1) * vf[:, 1:].view(bsz, t_len - 1, 1, 1, 1)
                    )
                    _, _, _, _, pass1_s4_loss = self._mask_loss_v2(
                        p1_prop,
                        t_p1,
                        pv_p1,
                        vf[:, 1:],
                        sw,
                        gt_vis_override=gt_vis_prop,
                        scale_w_override=scale_w_prop,
                        is_soft_targets=True,
                        lightweight=True,
                    )
                total_loss = total_loss + eff_p1_w * pass1_s4_loss
            else:
                pass1_s4_loss = zero

            eff_unc_w = self.unc_weight if unc_weight is None else float(max(0.0, unc_weight))
            if unc_logits is not None and pass1_mask_logits_s4 is not None and eff_unc_w > 0.0 and t_len > 1:
                ign_unc_in = (
                    ign_src_clean
                    if (
                        ign_src_clean is not None
                        and (
                            ign_src_clean.shape[-2:] == unc_logits.shape[-2:]
                            or ign_src_clean.shape[-2:] == pass1_mask_logits_s4.shape[-2:]
                        )
                    )
                    else ign_full
                )
                unc_loss = compute_uncertainty_loss(
                    unc_logits,
                    pass1_mask_logits_s4,
                    targets,
                    gt_vis=gt_vis_prop,
                    valid_frame_mask=vf[:, 1:],
                    ignore_pixel_mask=ign_unc_in,
                    sample_weights=sw,
                )
                total_loss = total_loss + eff_unc_w * unc_loss
            else:
                unc_loss = zero

            # Optional Gen 8 (`#724` §2.3) zero-rebuild same-video sibling distractor suppression loss (`L_dist_logit`)
            eff_dist_w = (
                self.distractor_loss_weight
                if distractor_loss_weight is None
                else float(max(0.0, distractor_loss_weight))
            )
            if distractor_mask is not None and eff_dist_w > 0.0 and t_len > 1:
                distractor_loss = compute_distractor_loss(
                    logits,
                    targets,
                    distractor_mask,
                    valid_frame_mask=vf,
                    ignore_pixel_mask=ign_full,
                    sample_weights=sw,
                    margin=self.distractor_margin,
                    gamma=self.distractor_gamma,
                    guard_radius=self.distractor_guard_radius,
                    slice_prop=True,
                )
                total_loss = total_loss + eff_dist_w * distractor_loss
            else:
                distractor_loss = zero

            if not return_metrics:
                return total_loss, {}

            metrics: dict[str, float] = {
                "loss_total": float(total_loss.detach().item()),
                "loss_bce_focal": float(prop_bf.detach().item()),
                "loss_dice": float(prop_dice.detach().item()),
                "loss_occ": float(occ_loss.detach().item()),
                "loss_joint_empty": float(joint_empty_loss.detach().item()),
                "loss_recon": float(recon_loss.detach().item()),
                "loss_aux": float(aux_loss_total.detach().item()),
                "loss_corr_aux": float(corr_aux_loss.detach().item()),
                "loss_pointrend": float(pointrend_loss.detach().item()),
                "loss_pass1_s4": float(pass1_s4_loss.detach().item()),
                "loss_unc": float(unc_loss.detach().item()),
                "loss_distractor": float(distractor_loss.detach().item()),
            }
            if self.loss_version == "v2":
                metrics["loss_ohem_bce"] = metrics["loss_bce_focal"]
                metrics["loss_lovasz"] = float(prop_lovasz.detach().item())
                metrics["loss_tversky"] = metrics["loss_dice"]
                metrics["loss_bd_tversky"] = float(prop_bd_tversky.detach().item())
                metrics["loss_empty"] = float(prop_empty.detach().item())
            return total_loss, metrics


def compute_causal_obj_dist_q8_loss(
    q8_bias_s4: torch.Tensor,
    q8_bg_lse_s4: torch.Tensor,
    target_masks: torch.Tensor,
    *,
    distractor_mask: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    aux_weight: float = 0.15,
    dist_weight: float = 0.10,
    return_metrics: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Gen 9B FP32 `s=4` competitive supervision for `CausalObjDistQ8Triton` (`L_q_aux + L_q_dist`).

    Zero `.item()` on the training hot path (`return_metrics=False`), 100% FP32 under autocast,
    and `torch.compile(fullgraph=True)` clean.
    """
    B, T, _, H4, W4 = q8_bias_s4.shape
    dev = q8_bias_s4.device
    zero = q8_bias_s4.sum().float() * 0.0
    if T <= 1:
        return zero, ({"loss_q8_aux": 0.0, "loss_q8_dist": 0.0} if return_metrics else {})

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        t_in = target_masks.unsqueeze(2) if target_masks.ndim == 4 else target_masks
        t_prop = t_in[:, 1:].float()  # [B, T-1, 1, H, W]
        t_s4 = F.interpolate(
            t_prop.reshape(B * (T - 1), 1, int(t_prop.shape[-2]), int(t_prop.shape[-1])),
            size=(H4, W4),
            mode="area",
        )
        t_s4 = (t_s4 >= 0.25).float()

        b_prop = q8_bias_s4[:, 1:].float().reshape(B * (T - 1), 1, H4, W4)
        bg_prop = q8_bg_lse_s4[:, 1:].float().reshape(B * (T - 1), 1, H4, W4)

        if valid_frame_mask is not None:
            vf = valid_frame_mask[:, 1:].reshape(B * (T - 1), 1, 1, 1).float()
        else:
            vf = torch.ones((B * (T - 1), 1, 1, 1), device=dev, dtype=torch.float32)

        if ignore_pixel_mask is not None:
            ign_in = ignore_pixel_mask.unsqueeze(2) if ignore_pixel_mask.ndim == 4 else ignore_pixel_mask
            ign_p = ign_in[:, 1:].float().reshape(B * (T - 1), 1, int(ign_in.shape[-2]), int(ign_in.shape[-1]))
            ign_s4 = (F.adaptive_max_pool2d(ign_p, (H4, W4)) > 0.5).float()
            pix_ok = vf * (1.0 - ign_s4)
        else:
            pix_ok = vf.expand_as(t_s4)

        pix_den = pix_ok.sum().clamp_min(1.0)
        bce = (F.binary_cross_entropy_with_logits(b_prop, t_s4, reduction="none") * pix_ok).sum() / pix_den

        probs = torch.sigmoid(b_prop) * pix_ok
        tgt_m = t_s4 * pix_ok
        inter = (probs * tgt_m).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + tgt_m.sum(dim=(1, 2, 3)) + 1.0
        vf_1d = vf.reshape(-1)
        dice_per = 1.0 - (2.0 * inter + 1.0) / denom
        dice = (dice_per * vf_1d).sum() / vf_1d.sum().clamp_min(1.0)
        l_q_aux = 0.5 * bce + 0.5 * dice

        if distractor_mask is not None and float(dist_weight) > 0.0:
            d_in = distractor_mask.unsqueeze(2) if distractor_mask.ndim == 4 else distractor_mask
            d_prop = d_in[:, 1:].float()
            d_s4 = (
                F.adaptive_max_pool2d(
                    d_prop.reshape(B * (T - 1), 1, int(d_prop.shape[-2]), int(d_prop.shape[-1])),
                    (H4, W4),
                )
                > 0.5
            ).float()
            t_dil = F.max_pool2d(t_s4, kernel_size=3, stride=1, padding=1)
            d_clean = d_s4 * (1.0 - t_dil)
            has_sib = (d_clean.flatten(-2).sum(dim=-1) > 0.5).float() * vf.reshape(-1, 1)
            pos_w = d_clean * pix_ok
            neg_w = t_s4 * pix_ok * has_sib.view(-1, 1, 1, 1)
            pair_w = pos_w + neg_w
            pair_tgt = pos_w.clamp(0.0, 1.0)
            l_q_dist = (
                F.binary_cross_entropy_with_logits(bg_prop, pair_tgt, reduction="none") * pair_w
            ).sum() / pair_w.sum().clamp_min(1.0)
        else:
            l_q_dist = zero

        total = float(aux_weight) * l_q_aux + float(dist_weight) * l_q_dist
        if return_metrics and not torch.compiler.is_compiling():
            vals = torch.stack([l_q_aux.detach(), l_q_dist.detach()], dim=0).tolist()
            return total, {"loss_q8_aux": float(vals[0]), "loss_q8_dist": float(vals[1])}
        return total, {}


from second_opt.vos.ws2_losses import (  # noqa: E402
    compute_distractor_compete_loss,
    compute_temp_consist_loss,
)

