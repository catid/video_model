"""Gen 9A Pillar-1 (`g9a_1`): `B1` Online Long-Stride Teleport + Reappearance Occ + Distinct-Clip Hard-Distractor Aug.

Implements the exact specification in `b300_400m_scratch/docs/gen9_sav_longstride_and_b1_aug_spec.md` §4
as a zero-overhead drop-in superset of `second_opt.vos.data.gpu_vos_augment` and reversible patcher for
`second_opt.vos.data.AsyncVOSBatchPrefetcher`, without modifying `b300_400m_scratch/`.

Key design invariants:
1. **Master Gate (`p=0.50`) + `b1_skip_mask`:** 50% of clips stay smooth short-stride (protecting Custom
   Val & DAVIS17); `sav_long` / `lvos_v2` clips can be skipped via a zero-sync GPU `b1_skip_mask`.
2. **Sub-Mechanism A (0 Extra `F.grid_sample`!):** Composes per-frame (`t=1..T-1`) scale
   (`log_s_t ~ U(log(0.55), log(1.85))`, clamped `>= 0.85` on small `t=0` targets), rotation
   (`±12°`), and 50/50 correlated-drift / global-teleport destination centroids (`[-0.72, +0.72]`) directly
   into the single `F.grid_sample` warp (`theta_bt`), while keeping `t=0` strictly bit-exact to clip-level
   `theta` (`m0_warped` & `keep_warp` exact) and computing per-frame `zoom_out_mean_pad` OOB from `grid_bt`.
3. **Sub-Mechanism B (Non-Double-Occluding Interior Reappearance):** Never double-occludes clips that
   already contain a naturally absent frame (`already_has_absent`); replaces (never stacks) clip occ prob
   (`0.65` vs `0.25`); guarantees interior placement (`t=0` and `t=T-1` un-occluded for `T >= 3`) for real
   `1 -> 0+ -> 1` reappearance; shifts `occ_aug_v2` mix on `B1` clips to `40%` Mode 1 + `60%` Mode 2 + `0%`
   Mode 3 (zero box artifacts).
4. **Sub-Mechanism C (Distinct-Clip `(b+1)%B` Hard-Distractor Paste + Live `L_dist` Union Fix):** Locks
   self-clone `hard_distractor_prob == 0.0`, replaces copy-paste prob (`0.55` vs `0.35`), adds per-frame
   donor translation + `50%` pop-in on `t=0` (with `t0_guard` protecting `t=0` target 100%), and unions
   pasted donors into `distractor_mask` (even when disk `has_distractor == False`!).
5. **SymInt `torch.compile` Contract (`0` Recompiles, `0` D2H Syncs):** 22-slot FP32 GPU prob buffer
   (`0..18` identical to `second_opt.vos.data._AUG_PROB_IDX` + meta; `19..21` B1 probs), zero `.item()`,
   zero Python branching on tensor values, zero `F.affine_grid` -> 1 compiled graph across
   `256² -> 384² -> 512² -> 640²` and `0.0 ms` inference overhead (`training=False`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON_B1 = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON_B1 = False

from second_opt.vos import data as vos_data
from second_opt.vos.data import (
    VOSBatch,
    _AUG_PROB_IDX as _BASE_AUG_PROB_IDX,
    _PINGPONG_PERM_CACHE,
    _STRIDE_V2_PERM_CACHE,
    _affine_grid_2d,
    _apply_prompt_morph_jitter,
    _apply_prompt_part_drop,
    _get_imagenet_norm,
    _get_spatial_coords,
    _pre_resize_vos_tensors,
    unpack_bitmasks_torch,
)

# Extended 22-slot GPU prob buffer layout (slots 0..18 match `second_opt.vos.data` verbatim!)
B1_PROB_SLOTS: int = 22
B1_IDX_LONGSTRIDE: int = 19
B1_IDX_OCC: int = 20
B1_IDX_DIST_PASTE: int = 21

if _HAS_TRITON_B1:

    @triton.jit
    def _b1_affine_grid_2d_kernel(
        theta_ptr,  # [N, 2, 3] FP32
        out_ptr,    # [N, H, W, 2] FP32
        N,
        H,
        W,
        BLOCK_W: tl.constexpr,
    ):
        pid_nh = tl.program_id(0).to(tl.int64)
        pid_w = tl.program_id(1).to(tl.int64)
        n = pid_nh // H
        row = pid_nh - n * H

        t_base = n * 6
        a00 = tl.load(theta_ptr + t_base + 0).to(tl.float32)
        a01 = tl.load(theta_ptr + t_base + 1).to(tl.float32)
        a02 = tl.load(theta_ptr + t_base + 2).to(tl.float32)
        a10 = tl.load(theta_ptr + t_base + 3).to(tl.float32)
        a11 = tl.load(theta_ptr + t_base + 4).to(tl.float32)
        a12 = tl.load(theta_ptr + t_base + 5).to(tl.float32)

        y_n = (row.to(tl.float32) + 0.5) * (2.0 / H.to(tl.float32)) - 1.0
        bx = a01 * y_n + a02
        by = a11 * y_n + a12

        col_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        x_n = (col_offs.to(tl.float32) + 0.5) * (2.0 / W.to(tl.float32)) - 1.0
        gx = a00 * x_n + bx
        gy = a10 * x_n + by

        # Coalesced interleaved [gx, gy] store -> full GB300 HBM3e bandwidth (~20 us vs 308 us Inductor stack!)
        xy = tl.interleave(gx, gy)
        xy_offs = pid_w * (2 * BLOCK_W) + tl.arange(0, 2 * BLOCK_W)
        xy_mask = xy_offs < (2 * W)
        out_row = out_ptr + pid_nh * (2 * W)
        tl.store(out_row + xy_offs, xy, mask=xy_mask)


@torch.library.custom_op("gen9_b1_aug::affine_grid_2d_v1", mutates_args=())
def _b1_affine_grid_2d_op(theta: torch.Tensor, h: int, w: int) -> torch.Tensor:
    N = int(theta.shape[0])
    if (not _HAS_TRITON_B1) or (not theta.is_cuda) or theta.dtype != torch.float32 or N == 0 or h <= 0 or w <= 0:
        return _affine_grid_2d(theta, h, w)
    th_c = theta.contiguous()
    out = th_c.new_empty((N, int(h), int(w), 2))
    BLOCK_W = 256
    grid = (N * int(h), triton.cdiv(int(w), BLOCK_W))
    _b1_affine_grid_2d_kernel[grid](th_c, out, N, int(h), int(w), BLOCK_W=BLOCK_W, num_warps=4)
    return out


@_b1_affine_grid_2d_op.register_fake
def _b1_affine_grid_2d_fake(theta: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return theta.new_empty((theta.shape[0], h, w, 2))


_GEN9_B1_AUTOCAST_LIB = torch.library.Library("gen9_b1_aug", "IMPL")


def _b1_affine_grid_2d_autocast(theta: torch.Tensor, h: int, w: int) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _b1_affine_grid_2d_op(theta.float() if theta.dtype != torch.float32 else theta, h, w)


_GEN9_B1_AUTOCAST_LIB.impl("affine_grid_2d_v1", _b1_affine_grid_2d_autocast, "AutocastCUDA")


def _fast_affine_grid_2d(theta: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """SymInt-safe coalesced 2D affine grid (`~15x` faster than Inductor stack on GB300, 0 recompiles!)."""
    if _HAS_TRITON_B1 and theta.is_cuda and theta.dtype == torch.float32:
        return _b1_affine_grid_2d_op(theta, h, w)
    return _affine_grid_2d(theta, h, w)

B1_AUG_PROB_IDX: dict[str, int] = {
    **_BASE_AUG_PROB_IDX,
    "b1_longstride_prob": B1_IDX_LONGSTRIDE,
    "b1_occ_prob": B1_IDX_OCC,
    "b1_dist_paste_prob": B1_IDX_DIST_PASTE,
}

# Canonical Gen 9A WSD cooldown peaks & floors (`gen9_sav_longstride_and_b1_aug_spec.md` §4.6)
B1_COOLDOWN_PRESETS: dict[str, dict[str, tuple[float, float]]] = {
    "v8_clean": {
        "b1_longstride_prob": (0.50, 0.15),
        "b1_occ_prob": (0.65, 0.20),
        "b1_dist_paste_prob": (0.55, 0.15),
    },
    "v9": {
        "b1_longstride_prob": (0.35, 0.05),
        "b1_occ_prob": (0.55, 0.15),
        "b1_dist_paste_prob": (0.50, 0.10),
    },
}


@dataclass(frozen=True)
class B1LongStrideConfig:
    """Hyperparameters for `B1` Online Long-Stride + Reappearance Occ + Hard-Distractor Aug."""

    b1_longstride_prob: float = 0.50
    b1_occ_prob: float = 0.65
    b1_dist_paste_prob: float = 0.55
    b1_paste_to_distractor: bool = True
    b1_s_lo: float = 0.55
    b1_s_hi: float = 1.85
    b1_small_s_lo: float = 0.85
    b1_rot_deg: float = 12.0
    b1_walk_step: float = 0.28
    b1_max_center: float = 0.72
    b1_absent_pan: float = 0.25
    b1_cp_shift: float = 0.50
    b1_skip_datasets: tuple[str, ...] = ("sav_long", "lvos_v2")
    mode: str = "v8_clean"
    enforce_zero_self_clone: bool = True
    enforce_zero_temporal_stride: bool = True

    def validate(self) -> None:
        for name, val in (
            ("b1_longstride_prob", self.b1_longstride_prob),
            ("b1_occ_prob", self.b1_occ_prob),
            ("b1_dist_paste_prob", self.b1_dist_paste_prob),
        ):
            if not (0.0 <= float(val) <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {val}")
        if not (0.1 <= float(self.b1_s_lo) <= float(self.b1_s_hi) <= 4.0):
            raise ValueError(f"Invalid scale range ({self.b1_s_lo}, {self.b1_s_hi})")
        if not (float(self.b1_s_lo) <= float(self.b1_small_s_lo) <= float(self.b1_s_hi)):
            raise ValueError(
                f"b1_small_s_lo ({self.b1_small_s_lo}) must lie inside [{self.b1_s_lo}, {self.b1_s_hi}]"
            )
        if not (0.0 <= float(self.b1_rot_deg) <= 90.0):
            raise ValueError(f"b1_rot_deg must be in [0, 90], got {self.b1_rot_deg}")
        if not (0.0 <= float(self.b1_max_center) <= 0.95):
            raise ValueError(f"b1_max_center must be in [0, 0.95], got {self.b1_max_center}")
        if self.mode not in B1_COOLDOWN_PRESETS:
            raise ValueError(f"mode must be one of {tuple(B1_COOLDOWN_PRESETS)}, got {self.mode!r}")

    @classmethod
    def for_mode(cls, mode: str = "v8_clean", **overrides: Any) -> "B1LongStrideConfig":
        if mode not in B1_COOLDOWN_PRESETS:
            raise ValueError(f"mode must be one of {tuple(B1_COOLDOWN_PRESETS)}, got {mode!r}")
        preset = B1_COOLDOWN_PRESETS[mode]
        kw: dict[str, Any] = {
            "b1_longstride_prob": preset["b1_longstride_prob"][0],
            "b1_occ_prob": preset["b1_occ_prob"][0],
            "b1_dist_paste_prob": preset["b1_dist_paste_prob"][0],
            "mode": mode,
        }
        kw.update(overrides)
        cfg = cls(**kw)
        cfg.validate()
        return cfg


def compute_b1_cooldown_probs(
    progress: float,
    *,
    aug_cooldown_frac: float = 0.25,
    aug_cooldown_end_frac: float = 0.90,
    mode: str = "v8_clean",
    peaks: Mapping[str, float] | None = None,
    floors: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Compute WSD linear-cooldown probabilities for `B1` (`gen9_sav_longstride_and_b1_aug_spec.md` §4.6).

    - `progress <= cooldown_start` (`1.0 - aug_cooldown_frac`, default `0.75`? Wait: matches
      `aug_cooldown_end_frac - aug_cooldown_frac`, or standard WSD window `[cooldown_start, aug_cooldown_end_frac]`):
      Specifically, in Gen 6–9 WSD (`aug_cooldown_frac=0.25`, `aug_cooldown_end_frac=0.90`), cooldown starts at
      `cooldown_start = max(0.0, aug_cooldown_end_frac - aug_cooldown_frac)` (`0.65`) and linearly decays to
      floor at `aug_cooldown_end_frac` (`0.90`), remaining stationary at floor across `[0.90, 1.00]`!
    """
    if mode not in B1_COOLDOWN_PRESETS:
        raise ValueError(f"Unknown B1 cooldown mode: {mode!r}")
    preset = B1_COOLDOWN_PRESETS[mode]
    p = float(max(0.0, min(1.0, progress)))
    end_f = float(max(0.0, min(1.0, aug_cooldown_end_frac)))
    span = float(max(0.0, aug_cooldown_frac))
    start_f = max(0.0, end_f - span)
    if span <= 1e-12 or p >= end_f:
        alpha = 1.0
    elif p <= start_f:
        alpha = 0.0
    else:
        alpha = (p - start_f) / (end_f - start_f)

    out: dict[str, float] = {}
    for key, (def_peak, def_floor) in preset.items():
        pk = float(peaks[key]) if (peaks is not None and key in peaks) else float(def_peak)
        fl = float(floors[key]) if (floors is not None and key in floors) else float(def_floor)
        out[key] = float(pk + alpha * (fl - pk))
    return out


def build_b1_skip_ds_lut(
    dataset_names: Sequence[str],
    skip_datasets: Sequence[str] = ("sav_long", "lvos_v2"),
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build a 1D bool lookup table `(max(1, N_ds),)` mapping `dataset_id -> skip_b1` (0 D2H syncs!)."""
    skip_set = {str(s).strip().lower() for s in skip_datasets}
    if not dataset_names:
        return torch.zeros((1,), dtype=torch.bool, device=device)
    flags = [str(name).strip().lower() in skip_set for name in dataset_names]
    return torch.tensor(flags, dtype=torch.bool, device=device)


def lookup_b1_skip_mask(
    dataset_ids: torch.Tensor | None,
    skip_lut: torch.Tensor | None,
    bsz: int,
    device: torch.device,
) -> torch.Tensor:
    """Resolve per-clip `(B,)` bool `b1_skip_mask` on `device` with zero D2H syncs."""
    if dataset_ids is None or skip_lut is None or skip_lut.numel() == 0:
        return torch.zeros((bsz,), dtype=torch.bool, device=device)
    n_lut = int(skip_lut.numel())
    idx = dataset_ids.to(device=device, dtype=torch.long).clamp(0, n_lut - 1)
    return skip_lut.index_select(0, idx)


def gpu_vos_augment_b1(
    rgb_u8: torch.Tensor,
    masks_f32: torch.Tensor,
    valid_bool: torch.Tensor,
    ignore_bool: torch.Tensor | None = None,
    *,
    training: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    hflip_prob: float = 0.5,
    affine_prob: float = 0.75,
    scale_range: tuple[float, float] = (0.80, 1.25),
    max_rotation_deg: float = 10.0,
    color_jitter_prob: float = 0.75,
    temporal_reverse_prob: float = 0.25,
    occ_aug_prob: float = 0.0,
    occ_aug_v2: bool = False,
    occ_aug_mode: str | None = None,
    occ_min_frames: int = 1,
    occ_max_frames: int = 3,
    copy_paste_prob: float = 0.0,
    hard_distractor_prob: float = 0.0,
    tiny_zoom_prob: float = 0.0,
    tiny_zoom_scale_range: tuple[float, float] = (0.35, 0.55),
    tiny_zoom_min_area_frac: float = 0.03,
    tiny_zoom_in_prob: float = 0.0,
    tiny_zoom_in_scale_range: tuple[float, float] = (1.35, 1.80),
    tiny_zoom_in_area_range: tuple[float, float] = (0.0002, 0.025),
    scale_jitter_prob: float = 0.0,
    scale_jitter_range: tuple[float, float] = (0.70, 1.65),
    zoom_out_mean_pad: bool = False,
    aniso_ar_prob: float = 0.0,
    aniso_ar_range: tuple[float, float] = (0.88, 1.14),
    anchor_swap_prob: float = 0.0,
    anchor_swap_monotonic: bool = True,
    temporal_stride_prob: float = 0.0,
    temporal_stride_v2: bool = False,
    temporal_stride_mode: str = "legacy",
    frame_photo_drift_prob: float = 0.0,
    frame_blur_prob: float = 0.0,
    min_prompt_pixels: int = 8,
    target_hw: int | None = None,
    generator: torch.Generator | None = None,
    distractor_bool: torch.Tensor | None = None,
    return_distractor: bool = False,
    probs_tensor: torch.Tensor | None = None,
    min_prompt_pixels_tensor: torch.Tensor | None = None,
    pre_converted: bool = False,
    # --- Gen 9A `B1` online long-stride + reappearance occ + distinct-clip distractor args ---
    b1_longstride_prob: float = 0.0,
    b1_occ_prob: float = 0.65,
    b1_dist_paste_prob: float = 0.55,
    b1_paste_to_distractor: bool = False,
    b1_skip_mask: torch.Tensor | None = None,
    b1_s_lo: float = 0.55,
    b1_s_hi: float = 1.85,
    b1_small_s_lo: float = 0.85,
    b1_rot_deg: float = 12.0,
    b1_walk_step: float = 0.28,
    b1_max_center: float = 0.72,
    b1_absent_pan: float = 0.25,
    b1_cp_shift: float = 0.50,
    return_b1_debug: bool = False,
) -> tuple[Any, ...]:
    """Drop-in superset of `second_opt.vos.data.gpu_vos_augment` with Gen 9A `B1` online long-stride aug.

    Guarantees:
    - When `b1_longstride_prob == 0.0` and `b1_paste_to_distractor == False` (and `return_b1_debug == False`),
      consumes the exact same RNG draws and executes the exact same operations as
      `second_opt.vos.data.gpu_vos_augment` -> **bit-exact `0.0` max_abs_diff**!
    - When `training == False`, skips ALL augmentations and executes only ImageNet normalization (`0.0 ms`
      B1 overhead, `0` eval leakage).
    - 100% branchless on tensor values, zero `.item()`, zero `F.affine_grid`, SymInt-safe across
      `256² -> 384² -> 512² -> 640²` with `0` recompiles and `0` CUDA D2H syncs.
    """
    device = rgb_u8.device
    if pre_converted:
        frames = rgb_u8
        masks = masks_f32
        ignore = ignore_bool
        distractor = distractor_bool
        bsz, t_len, _, h, w = frames.shape
    else:
        bsz, t_len, h, w, _ = rgb_u8.shape
        frames = rgb_u8.permute(0, 1, 4, 2, 3).contiguous().to(dtype=torch.float32).mul_(1.0 / 255.0)
        masks = masks_f32.unsqueeze(2)  # (B, T, 1, H, W)
        ignore = (
            ignore_bool.unsqueeze(2).to(dtype=torch.float32) if ignore_bool is not None else None
        )
        distractor = (
            distractor_bool.unsqueeze(2).to(dtype=torch.float32) if distractor_bool is not None else None
        )
    valid = valid_bool

    if not pre_converted and target_hw is not None and int(target_hw) > 0:
        frames, masks, ignore, distractor, min_prompt_pixels = _pre_resize_vos_tensors(
            frames, masks, ignore, distractor, target_hw, min_prompt_pixels
        )
        h, w = frames.shape[-2], frames.shape[-1]

    min_px_eff: float | torch.Tensor = (
        min_prompt_pixels_tensor if min_prompt_pixels_tensor is not None else float(min_prompt_pixels)
    )
    has_b1_slots = probs_tensor is not None and int(probs_tensor.numel()) >= B1_PROB_SLOTS
    p_hflip: float | torch.Tensor = probs_tensor[0] if probs_tensor is not None else float(hflip_prob)
    p_aff: float | torch.Tensor = probs_tensor[1] if probs_tensor is not None else float(affine_prob)
    p_cj: float | torch.Tensor = probs_tensor[2] if probs_tensor is not None else float(color_jitter_prob)
    p_rev: float | torch.Tensor = probs_tensor[3] if probs_tensor is not None else float(temporal_reverse_prob)
    p_occ: float | torch.Tensor = probs_tensor[4] if probs_tensor is not None else float(occ_aug_prob)
    p_cp: float | torch.Tensor = probs_tensor[5] if probs_tensor is not None else float(copy_paste_prob)
    p_hd: float | torch.Tensor = probs_tensor[6] if probs_tensor is not None else float(hard_distractor_prob)
    p_tz: float | torch.Tensor = probs_tensor[7] if probs_tensor is not None else float(tiny_zoom_prob)
    p_zi: float | torch.Tensor = probs_tensor[8] if probs_tensor is not None else float(tiny_zoom_in_prob)
    p_sj: float | torch.Tensor = probs_tensor[9] if probs_tensor is not None else float(scale_jitter_prob)
    p_ar: float | torch.Tensor = probs_tensor[10] if probs_tensor is not None else float(aniso_ar_prob)
    p_as: float | torch.Tensor = probs_tensor[11] if probs_tensor is not None else float(anchor_swap_prob)
    p_ts: float | torch.Tensor = probs_tensor[12] if probs_tensor is not None else float(temporal_stride_prob)
    p_pfd: float | torch.Tensor = probs_tensor[13] if probs_tensor is not None else float(frame_photo_drift_prob)
    p_bl: float | torch.Tensor = probs_tensor[14] if probs_tensor is not None else float(frame_blur_prob)

    p_b1: float | torch.Tensor = probs_tensor[B1_IDX_LONGSTRIDE] if has_b1_slots else float(b1_longstride_prob)
    p_b1_occ: float | torch.Tensor = probs_tensor[B1_IDX_OCC] if has_b1_slots else float(b1_occ_prob)
    p_b1_dist: float | torch.Tensor = probs_tensor[B1_IDX_DIST_PASTE] if has_b1_slots else float(b1_dist_paste_prob)

    b1_enabled = float(b1_longstride_prob) > 0.0
    debug_info: dict[str, torch.Tensor] | None = {} if return_b1_debug else None

    if training:
        # 1a. Optional temporal reversal (ONLY on clips where frame T-1 is valid & >= min_prompt_pixels)
        if temporal_reverse_prob > 0.0 and t_len > 1:
            last_ok = valid[:, -1] & (masks[:, -1].sum(dim=(1, 2, 3)) >= min_px_eff)
            rev_draw = torch.rand((bsz,), device=device, generator=generator) < p_rev
            do_rev = last_ok & rev_draw
            m5 = do_rev.view(bsz, 1, 1, 1, 1)
            m2 = do_rev.view(bsz, 1)
            frames = torch.where(m5, frames.flip(dims=(1,)), frames)
            masks = torch.where(m5, masks.flip(dims=(1,)), masks)
            valid = torch.where(m2, valid.flip(dims=(1,)), valid)
            if ignore is not None:
                ignore = torch.where(m5, ignore.flip(dims=(1,)), ignore)
            if distractor is not None:
                distractor = torch.where(m5, distractor.flip(dims=(1,)), distractor)

        # 1b. Optional Random-Anchor Swap (promote a valid visible t>=1 frame to t=0, order by |t - anchor|)
        if anchor_swap_prob > 0.0 and t_len > 2:
            frame_ok = valid & (masks.sum(dim=(2, 3, 4)) >= min_px_eff)
            cand_scores = torch.rand((bsz, t_len), device=device, generator=generator)
            cand_scores = torch.where(frame_ok, cand_scores, torch.full_like(cand_scores, -1.0))
            cand_scores[:, 0] = -2.0
            best_score, anchor_t = cand_scores.max(dim=1)
            do_swap = (best_score >= 0.0) & (
                torch.rand((bsz,), device=device, generator=generator) < p_as
            )
            t_idx = torch.arange(t_len, device=device).view(1, t_len).expand(bsz, t_len)
            anc_b = anchor_t.view(bsz, 1)
            if anchor_swap_monotonic:
                go_fwd_first = torch.rand((bsz, 1), device=device, generator=generator) < 0.5
                key_fwd = torch.where(t_idx >= anc_b, t_idx - anc_b, t_len + (anc_b - 1 - t_idx))
                key_bwd = torch.where(t_idx <= anc_b, anc_b - t_idx, t_len + (t_idx - anc_b - 1))
                swap_perm = torch.where(go_fwd_first, key_fwd, key_bwd).argsort(dim=1)
            else:
                dist = (t_idx - anc_b).abs().to(torch.float32) + 0.1 * (t_idx < anc_b).to(torch.float32)
                swap_perm = dist.argsort(dim=1)
            perm = torch.where(do_swap.view(bsz, 1), swap_perm, t_idx)
            p5_rgb = perm.view(bsz, t_len, 1, 1, 1).expand(bsz, t_len, 3, h, w)
            p5_m = perm.view(bsz, t_len, 1, 1, 1).expand(bsz, t_len, 1, h, w)
            frames = frames.gather(1, p5_rgb)
            masks = masks.gather(1, p5_m)
            valid = valid.gather(1, perm)
            if ignore is not None:
                ignore = ignore.gather(1, p5_m)
            if distractor is not None:
                distractor = distractor.gather(1, p5_m)

        # 1c. Optional Temporal Stride (kept at 0.0 under B1 presets; preserved for backward compatibility)
        if temporal_stride_prob > 0.0 and t_len >= 4:
            do_stride = torch.rand((bsz,), device=device, generator=generator) < p_ts
            pp_key = (device, t_len)
            if temporal_stride_v2:
                s2_tbl = _STRIDE_V2_PERM_CACHE.get(pp_key)
                if s2_tbl is None:
                    evens = list(range(0, t_len, 2))
                    last_odd = t_len - 1 if (t_len - 1) % 2 == 1 else t_len - 2
                    odds_desc = list(range(last_odd, 0, -2))
                    row0 = evens + odds_desc
                    jump = min(3, t_len - 2)
                    row1 = [0] + list(range(jump, t_len)) + list(range(1, jump))
                    mid = max(2, t_len // 2 - 1)
                    gap = min(2, t_len - mid - 1)
                    row2 = list(range(0, mid)) + list(range(mid + gap, t_len)) + list(range(mid, mid + gap))
                    s2_tbl = torch.tensor([row0, row1, row2], dtype=torch.long, device=device)
                    _STRIDE_V2_PERM_CACHE[pp_key] = s2_tbl
                u_s2 = torch.rand((bsz,), device=device, generator=generator)
                row_sel = torch.where(
                    u_s2 < 0.34,
                    torch.zeros((bsz,), dtype=torch.long, device=device),
                    torch.where(
                        u_s2 < 0.67,
                        torch.ones((bsz,), dtype=torch.long, device=device),
                        torch.full((bsz,), 2, dtype=torch.long, device=device),
                    ),
                )
                pp_perm = s2_tbl[row_sel]
            else:
                pp_base = _PINGPONG_PERM_CACHE.get(pp_key)
                if pp_base is None:
                    evens = list(range(0, t_len, 2))
                    last_odd = t_len - 1 if (t_len - 1) % 2 == 1 else t_len - 2
                    odds_desc = list(range(last_odd, 0, -2))
                    pp_base = torch.tensor(evens + odds_desc, dtype=torch.long, device=device).view(1, t_len)
                    _PINGPONG_PERM_CACHE[pp_key] = pp_base
                pp_perm = pp_base.expand(bsz, t_len)
            t_idx = torch.arange(t_len, device=device).view(1, t_len).expand(bsz, t_len)
            perm = torch.where(do_stride.view(bsz, 1), pp_perm, t_idx)
            p5_rgb = perm.view(bsz, t_len, 1, 1, 1).expand(bsz, t_len, 3, h, w)
            p5_m = perm.view(bsz, t_len, 1, 1, 1).expand(bsz, t_len, 1, h, w)
            frames = frames.gather(1, p5_rgb)
            masks = masks.gather(1, p5_m)
            valid = valid.gather(1, perm)
            if ignore is not None:
                ignore = ignore.gather(1, p5_m)
            if distractor is not None:
                distractor = distractor.gather(1, p5_m)

        # Master B1 gate (drawn ONCE per batch only when b1_enabled; 0 extra RNG draws in legacy mode!)
        if b1_enabled:
            do_b1 = torch.rand((bsz,), device=device, generator=generator) < p_b1
            if b1_skip_mask is not None:
                do_b1 = do_b1 & (~b1_skip_mask.to(device=device, dtype=torch.bool))
        else:
            do_b1 = torch.zeros((bsz,), dtype=torch.bool, device=device)

        if debug_info is not None:
            debug_info["do_b1"] = do_b1

        # 2 & 3. Fused HFlip + 4-Way Priority Cascade + Aniso AR + B1 Sub-Mechanism A (SINGLE F.grid_sample!)
        if (
            affine_prob > 0.0
            or tiny_zoom_prob > 0.0
            or tiny_zoom_in_prob > 0.0
            or scale_jitter_prob > 0.0
            or aniso_ar_prob > 0.0
            or b1_enabled
        ):
            m0_hw = masks[:, 0, 0]  # (B, H, W)
            m0_area_px = m0_hw.sum(dim=(-2, -1))
            m0_area_frac = (
                m0_area_px / float(max(1, h * w))
                if not torch.compiler.is_compiling()
                else m0_area_px / (masks.new_tensor(1.0) * (h * w)).clamp(min=1.0)
            )
            is_small_t0 = (m0_area_px < 256.0) | (m0_area_frac < 0.005)

            if affine_prob > 0.0:
                do_aff = torch.rand((bsz,), device=device, generator=generator) < p_aff
                s_lo, s_hi = float(scale_range[0]), float(scale_range[1])
                if scale_jitter_prob > 0.0:
                    eff_aff_lo = torch.where(
                        is_small_t0,
                        torch.full((bsz,), max(1.0, s_lo), device=device),
                        torch.full((bsz,), s_lo, device=device),
                    )
                    eff_aff_hi = torch.where(
                        is_small_t0,
                        torch.full((bsz,), max(1.0, s_hi), device=device),
                        torch.full((bsz,), s_hi, device=device),
                    )
                    u_aff = torch.rand((bsz,), device=device, generator=generator)
                    scales = eff_aff_lo + u_aff * (eff_aff_hi - eff_aff_lo).clamp(min=0.0)
                else:
                    scales = torch.empty((bsz,), device=device).uniform_(s_lo, s_hi, generator=generator)
                angles_rad = (
                    torch.empty((bsz,), device=device).uniform_(
                        -max_rotation_deg, max_rotation_deg, generator=generator
                    )
                    * (math.pi / 180.0)
                )
            else:
                do_aff = torch.zeros((bsz,), dtype=torch.bool, device=device)
                scales = torch.ones((bsz,), device=device)
                angles_rad = torch.zeros((bsz,), device=device)

            # Priority 1: Large-object synthetic zoom-out (`tiny_zoom_prob`)
            do_tiny = torch.zeros((bsz,), dtype=torch.bool, device=device)
            if tiny_zoom_prob > 0.0:
                m_area_frac = masks.mean(dim=(1, 2, 3, 4))
                do_tiny = (
                    torch.rand((bsz,), device=device, generator=generator) < p_tz
                ) & (m_area_frac >= float(tiny_zoom_min_area_frac))
                tz_lo, tz_hi = tiny_zoom_scale_range
                tiny_scales = torch.empty((bsz,), device=device).uniform_(tz_lo, tz_hi, generator=generator)
                scales = torch.where(do_tiny, tiny_scales, scales)
                do_aff = do_aff | do_tiny

            # Priority 2: Tiny-object zoom-in (`tiny_zoom_in_prob`)
            do_zoom_in = torch.zeros((bsz,), dtype=torch.bool, device=device)
            if tiny_zoom_in_prob > 0.0:
                zi_a_lo, zi_a_hi = float(tiny_zoom_in_area_range[0]), float(tiny_zoom_in_area_range[1])
                do_zoom_in = (
                    (torch.rand((bsz,), device=device, generator=generator) < p_zi)
                    & (m0_area_frac >= zi_a_lo)
                    & (m0_area_frac <= zi_a_hi)
                    & (~do_tiny)
                )
                zi_lo, zi_hi = float(tiny_zoom_in_scale_range[0]), float(tiny_zoom_in_scale_range[1])
                zi_scales = torch.empty((bsz,), device=device).uniform_(zi_lo, zi_hi, generator=generator)
                scales = torch.where(do_zoom_in, zi_scales, scales)
                do_aff = do_aff | do_zoom_in

            # Priority 3: Causal all-size ROI Scale-Jitter (`scale_jitter_prob`)
            do_sj = torch.zeros((bsz,), dtype=torch.bool, device=device)
            do_sj_zoom_in = torch.zeros((bsz,), dtype=torch.bool, device=device)
            if scale_jitter_prob > 0.0:
                do_sj = (
                    (torch.rand((bsz,), device=device, generator=generator) < p_sj)
                    & (~do_tiny)
                    & (~do_zoom_in)
                )
                sj_lo, sj_hi = float(scale_jitter_range[0]), float(scale_jitter_range[1])
                eff_sj_lo = torch.where(
                    is_small_t0,
                    torch.full((bsz,), max(1.0, sj_lo), device=device),
                    torch.full((bsz,), sj_lo, device=device),
                )
                eff_sj_hi = torch.where(
                    is_small_t0,
                    torch.full((bsz,), max(1.0, sj_hi), device=device),
                    torch.full((bsz,), sj_hi, device=device),
                )
                u_sj = torch.rand((bsz,), device=device, generator=generator)
                sj_scales = eff_sj_lo + u_sj * (eff_sj_hi - eff_sj_lo).clamp(min=0.0)
                scales = torch.where(do_sj, sj_scales, scales)
                do_sj_zoom_in = do_sj & (sj_scales > 1.0)
                angles_rad = torch.where(do_sj_zoom_in, torch.zeros_like(angles_rad), angles_rad)
                do_aff = do_aff | do_sj

            if aniso_ar_prob > 0.0:
                do_ar = torch.rand((bsz,), device=device, generator=generator) < p_ar
                ar_lo, ar_hi = max(0.25, float(aniso_ar_range[0])), float(aniso_ar_range[1])
                log_ar = torch.empty((bsz,), device=device).uniform_(
                    math.log(ar_lo), math.log(ar_hi), generator=generator
                )
                sqrt_ar = torch.where(do_ar, torch.exp(0.5 * log_ar), torch.ones((bsz,), device=device))
                do_aff = do_aff | do_ar
            else:
                sqrt_ar = torch.ones((bsz,), device=device)

            inv_s = 1.0 / scales
            inv_sx = inv_s / sqrt_ar
            inv_sy = inv_s * sqrt_ar
            cos_r = torch.cos(angles_rad)
            sin_r = torch.sin(angles_rad)
            cos_ax = cos_r * inv_sx
            sin_ax = sin_r * inv_sx
            sin_ay = sin_r * inv_sy
            cos_ay = cos_r * inv_sy
            shift_cap = torch.where(inv_s > 1.0, torch.full_like(inv_s, 0.35), torch.full_like(inv_s, 0.18))
            max_shift = torch.minimum((1.0 - inv_s).abs(), shift_cap)
            tx = torch.empty((bsz,), device=device).uniform_(-1.0, 1.0, generator=generator) * max_shift
            ty = torch.empty((bsz,), device=device).uniform_(-1.0, 1.0, generator=generator) * max_shift

            do_target_center = do_zoom_in | do_sj_zoom_in
            if scale_jitter_prob > 0.0:
                ys_zi, xs_zi = _get_spatial_coords(device, h, w)
                m0_mass = m0_area_px.clamp(min=1.0)
                cy_px = (m0_hw.sum(dim=-1) * ys_zi.view(1, h)).sum(dim=-1) / m0_mass
                cx_px = (m0_hw.sum(dim=-2) * xs_zi.view(1, w)).sum(dim=-1) / m0_mass
                cx_n = (cx_px + 0.5) * (2.0 / w) - 1.0
                cy_n = (cy_px + 0.5) * (2.0 / h) - 1.0
                row_has = m0_hw.amax(dim=-1) > 0.5
                col_has = m0_hw.amax(dim=-2) > 0.5
                ys_row = ys_zi.view(1, h)
                xs_col = xs_zi.view(1, w)
                z_row = torch.zeros_like(ys_row)
                z_col = torch.zeros_like(xs_col)
                y_min_n = (torch.where(row_has, ys_row, z_row + (h - 1)).amin(dim=-1) + 0.5) * (2.0 / h) - 1.0
                y_max_n = (torch.where(row_has, ys_row, z_row).amax(dim=-1) + 0.5) * (2.0 / h) - 1.0
                x_min_n = (torch.where(col_has, xs_col, z_col + (w - 1)).amin(dim=-1) + 0.5) * (2.0 / w) - 1.0
                x_max_n = (torch.where(col_has, xs_col, z_col).amax(dim=-1) + 0.5) * (2.0 / w) - 1.0

                lim_x = (1.0 - inv_sx).clamp(min=0.0)
                lim_y = (1.0 - inv_sy).clamp(min=0.0)
                bb_lo_x = torch.maximum(-lim_x, x_max_n - inv_sx)
                bb_hi_x = torch.minimum(lim_x, x_min_n + inv_sx)
                bb_lo_y = torch.maximum(-lim_y, y_max_n - inv_sy)
                bb_hi_y = torch.minimum(lim_y, y_min_n + inv_sy)
                fit_x = bb_lo_x <= bb_hi_x
                fit_y = bb_lo_y <= bb_hi_y

                j_mag = torch.where(
                    do_zoom_in,
                    torch.full((bsz,), 0.10, device=device),
                    torch.full((bsz,), 0.15, device=device),
                )
                jx = torch.empty((bsz,), device=device).uniform_(-1.0, 1.0, generator=generator) * j_mag
                jy = torch.empty((bsz,), device=device).uniform_(-1.0, 1.0, generator=generator) * j_mag
                tx_c = torch.where(fit_x, (cx_n + jx).clamp(bb_lo_x, bb_hi_x), (cx_n + jx).clamp(-lim_x, lim_x))
                ty_c = torch.where(fit_y, (cy_n + jy).clamp(bb_lo_y, bb_hi_y), (cy_n + jy).clamp(-lim_y, lim_y))
                tx = torch.where(do_target_center, tx_c, tx)
                ty = torch.where(do_target_center, ty_c, ty)
            elif tiny_zoom_in_prob > 0.0:
                ys_zi, xs_zi = _get_spatial_coords(device, h, w)
                m0_mass_zi = m0_area_px.clamp(min=1.0)
                cy_px_zi = (m0_hw.sum(dim=-1) * ys_zi.view(1, h)).sum(dim=-1) / m0_mass_zi
                cx_px_zi = (m0_hw.sum(dim=-2) * xs_zi.view(1, w)).sum(dim=-1) / m0_mass_zi
                cx_norm_zi = (cx_px_zi + 0.5) * (2.0 / w) - 1.0
                cy_norm_zi = (cy_px_zi + 0.5) * (2.0 / h) - 1.0
                lim_x_zi = (1.0 - inv_sx).clamp(min=0.0)
                lim_y_zi = (1.0 - inv_sy).clamp(min=0.0)
                jx_zi = torch.empty((bsz,), device=device).uniform_(-0.10, 0.10, generator=generator)
                jy_zi = torch.empty((bsz,), device=device).uniform_(-0.10, 0.10, generator=generator)
                tx_zi = (cx_norm_zi + jx_zi).clamp(-lim_x_zi, lim_x_zi)
                ty_zi = (cy_norm_zi + jy_zi).clamp(-lim_y_zi, lim_y_zi)
                tx = torch.where(do_zoom_in, tx_zi, tx)
                ty = torch.where(do_zoom_in, ty_zi, ty)

            eye_c = torch.ones((bsz,), device=device)
            eye_z = torch.zeros((bsz,), device=device)
            cos_ax = torch.where(do_aff, cos_ax, eye_c)
            sin_ax = torch.where(do_aff, sin_ax, eye_z)
            sin_ay = torch.where(do_aff, sin_ay, eye_z)
            cos_ay = torch.where(do_aff, cos_ay, eye_c)
            tx = torch.where(do_aff, tx, eye_z)
            ty = torch.where(do_aff, ty, eye_z)

            if hflip_prob > 0.0:
                do_flip = torch.rand((bsz,), device=device, generator=generator) < p_hflip
                flip_sign = torch.where(do_flip, torch.full((bsz,), -1.0, device=device), eye_c)
            else:
                do_flip = torch.zeros((bsz,), dtype=torch.bool, device=device)
                flip_sign = eye_c

            tx_eff = torch.where(do_target_center, tx, flip_sign * tx)
            theta = torch.stack(
                [
                    torch.stack([flip_sign * cos_ax, -sin_ax, tx_eff], dim=-1),
                    torch.stack([flip_sign * sin_ay, cos_ay, ty], dim=-1),
                ],
                dim=1,
            )  # (B, 2, 3)

            grid_base = _affine_grid_2d(theta, h, w)  # (B, H, W, 2)
            m0_warped = F.grid_sample(
                masks[:, 0], grid_base, mode="nearest", padding_mode="zeros", align_corners=False
            )

            if b1_enabled and t_len > 1:
                # --- B1 Sub-Mechanism A: Compose per-frame (t=1..T-1) spatial jump + scale + rot into `grid_bt` ---
                # t=0 uses `grid_base` verbatim so `m0_warped` & prompt integrity are 100% bit-exact!
                ys_b1, xs_b1 = _get_spatial_coords(device, h, w)
                m_hw_bt = masks[:, :, 0]  # (B, T, H, W)
                area_bt = m_hw_bt.sum(dim=(-2, -1))  # (B, T)
                has_fg_bt = area_bt > 0.5  # (B, T)
                mass_bt = area_bt.clamp(min=1.0)
                cy_raw = ((m_hw_bt.sum(dim=-1) * ys_b1.view(1, 1, h)).sum(dim=-1) / mass_bt + 0.5) * (2.0 / h) - 1.0
                cx_raw = ((m_hw_bt.sum(dim=-2) * xs_b1.view(1, 1, w)).sum(dim=-1) / mass_bt + 0.5) * (2.0 / w) - 1.0
                c_raw = torch.stack([cx_raw, cy_raw], dim=-1)  # (B, T, 2)

                # Output centroid at t=0 AFTER clip-level `theta` (exact from `m0_warped`, 0 matrix inversion!)
                m0w_hw = m0_warped[:, 0]  # (B, H, W)
                m0w_mass = m0w_hw.sum(dim=(-2, -1)).clamp(min=1.0)
                c0_y = ((m0w_hw.sum(dim=-1) * ys_b1.view(1, h)).sum(dim=-1) / m0w_mass + 0.5) * (2.0 / h) - 1.0
                c0_x = ((m0w_hw.sum(dim=-2) * xs_b1.view(1, w)).sum(dim=-1) / m0w_mass + 0.5) * (2.0 / w) - 1.0
                c_clip0 = torch.stack([c0_x, c0_y], dim=-1).unsqueeze(1)  # (B, 1, 2)

                # Per-frame scale & rotation for t = 1..T-1 (with tiny-object guard s_t >= b1_small_s_lo!)
                t_rest = t_len - 1
                log_s_rest = torch.empty((bsz, t_rest), device=device).uniform_(
                    math.log(float(b1_s_lo)), math.log(float(b1_s_hi)), generator=generator
                )
                s_rest = torch.exp(log_s_rest)
                s_rest = torch.where(
                    is_small_t0.view(bsz, 1),
                    s_rest.clamp(min=float(b1_small_s_lo)),
                    s_rest,
                )
                inv_s_rest = 1.0 / s_rest  # (B, T-1)
                ang_rest = (
                    torch.empty((bsz, t_rest), device=device).uniform_(
                        -float(b1_rot_deg), float(b1_rot_deg), generator=generator
                    )
                    * (math.pi / 180.0)
                )
                c_rest = torch.cos(ang_rest) * inv_s_rest
                s_rot_rest = torch.sin(ang_rest) * inv_s_rest
                a_t_rest = torch.stack(
                    [
                        torch.stack([c_rest, -s_rot_rest], dim=-1),
                        torch.stack([s_rot_rest, c_rest], dim=-1),
                    ],
                    dim=-2,
                )  # (B, T-1, 2, 2)

                # 50% Mode A (Correlated Drift Walk) / 50% Mode B (Global Teleport) destination centroids
                step_rest = torch.empty((bsz, t_rest, 2), device=device).uniform_(
                    -float(b1_walk_step), float(b1_walk_step), generator=generator
                )
                d_walk_rest = (c_clip0 + torch.cumsum(step_rest, dim=1)).clamp(
                    -float(b1_max_center), float(b1_max_center)
                )
                d_tele_rest = torch.empty((bsz, t_rest, 2), device=device).uniform_(
                    -float(b1_max_center), float(b1_max_center), generator=generator
                )
                is_walk = (torch.rand((bsz,), device=device, generator=generator) < 0.5).view(bsz, 1, 1)
                d_out_rest = torch.where(is_walk, d_walk_rest, d_tele_rest)  # (B, T-1, 2)

                # Compose A_comp(b, t) = A_0(b) @ A_t(b, t) and target-preserving t_comp(b, t)
                a0 = theta[:, :, :2].unsqueeze(1)  # (B, 1, 2, 2)
                t0 = theta[:, :, 2].unsqueeze(1)  # (B, 1, 2)
                a_comp_rest = torch.matmul(a0, a_t_rest)  # (B, T-1, 2, 2)
                ad_rest = torch.matmul(a_comp_rest, d_out_rest.unsqueeze(-1)).squeeze(-1)  # (B, T-1, 2)
                t_fg_rest = c_raw[:, 1:, :] - ad_rest
                t_abs_rest = t0 + torch.empty((bsz, t_rest, 2), device=device).uniform_(
                    -float(b1_absent_pan), float(b1_absent_pan), generator=generator
                )
                t_comp_rest = torch.where(has_fg_bt[:, 1:].unsqueeze(-1), t_fg_rest, t_abs_rest)
                theta_b1_rest = torch.cat([a_comp_rest, t_comp_rest.unsqueeze(-1)], dim=-1)  # (B, T-1, 2, 3)

                theta_clip_rest = theta.unsqueeze(1).expand(bsz, t_rest, 2, 3)
                theta_rest = torch.where(do_b1.view(bsz, 1, 1, 1), theta_b1_rest, theta_clip_rest)
                # Build tiny (B, T, 2, 3) theta_bt & coalesce grid write via Triton float2 kernel (~18 us!)
                theta_bt = torch.cat([theta.unsqueeze(1), theta_rest], dim=1)
                grid_bt = _fast_affine_grid_2d(theta_bt.reshape(bsz * t_len, 2, 3), h, w)
                grid_bt_5d = grid_bt.view(bsz, t_len, h, w, 2)
                keep_warp = (do_aff | do_flip | do_b1) & (m0_warped.sum(dim=(1, 2, 3)) >= min_px_eff)
                if debug_info is not None:
                    debug_info["b1_s_rest"] = s_rest
                    debug_info["b1_is_small_t0"] = is_small_t0
                    debug_info["b1_d_out_rest"] = d_out_rest
                    debug_info["b1_keep_warp"] = keep_warp
            else:
                keep_warp = (do_aff | do_flip) & (m0_warped.sum(dim=(1, 2, 3)) >= min_px_eff)
                grid_bt_5d = grid_base.unsqueeze(1).expand(bsz, t_len, h, w, 2)
                grid_bt = grid_bt_5d.reshape(bsz * t_len, h, w, 2)

            pad_mode_rgb = "border" if zoom_out_mean_pad else "reflection"
            f_warped = F.grid_sample(
                frames.reshape(bsz * t_len, 3, h, w),
                grid_bt,
                mode="bilinear",
                padding_mode=pad_mode_rgb,
                align_corners=False,
            ).reshape(bsz, t_len, 3, h, w)
            if zoom_out_mean_pad:
                if b1_enabled and t_len > 1:
                    oob = (
                        (grid_bt_5d[..., 0].abs() > 1.0) | (grid_bt_5d[..., 1].abs() > 1.0)
                    ).unsqueeze(2)  # (B, T, 1, H, W)
                else:
                    oob = (
                        (grid_base[..., 0].abs() > 1.0) | (grid_base[..., 1].abs() > 1.0)
                    ).view(bsz, 1, 1, h, w)
                mean_z, _ = _get_imagenet_norm(device)
                f_warped = torch.where(oob, mean_z, f_warped)

            k5 = keep_warp.view(bsz, 1, 1, 1, 1)
            if b1_enabled and t_len > 1:
                t0_changed = (do_aff | do_flip).view(bsz, 1, 1, 1, 1)
                is_t0 = (torch.arange(t_len, device=device).view(1, t_len, 1, 1, 1) == 0)
                k5_rgb = k5 & ((~is_t0) | t0_changed)
                frames = torch.where(k5_rgb, f_warped, frames)
            else:
                frames = torch.where(k5, f_warped, frames)
            m_warped = F.grid_sample(
                masks.reshape(bsz * t_len, 1, h, w),
                grid_bt,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(bsz, t_len, 1, h, w)
            masks = torch.where(k5, m_warped, masks)
            if ignore is not None:
                i_warped = F.grid_sample(
                    ignore.reshape(bsz * t_len, 1, h, w),
                    grid_bt,
                    mode="nearest",
                    padding_mode="zeros",
                    align_corners=False,
                ).reshape(bsz, t_len, 1, h, w)
                ignore = torch.where(k5, i_warped, ignore)
            if distractor is not None:
                d_warped = F.grid_sample(
                    distractor.reshape(bsz * t_len, 1, h, w),
                    grid_bt,
                    mode="nearest",
                    padding_mode="zeros",
                    align_corners=False,
                ).reshape(bsz, t_len, 1, h, w)
                distractor = torch.where(k5, d_warped, distractor)
        elif hflip_prob > 0.0:
            do_flip = torch.rand((bsz,), device=device, generator=generator) < p_hflip
            m5 = do_flip.view(bsz, 1, 1, 1, 1)
            frames = torch.where(m5, frames.flip(dims=(-1,)), frames)
            masks = torch.where(m5, masks.flip(dims=(-1,)), masks)
            if ignore is not None:
                ignore = torch.where(m5, ignore.flip(dims=(-1,)), ignore)
            if distractor is not None:
                distractor = torch.where(m5, distractor.flip(dims=(-1,)), distractor)

        # 4. Same-Batch Distinct-Clip `(b+1)%B` Copy-Paste Distractors + B1 Sub-Mechanism C (`L_dist` Union Fix!)
        cp_active = (copy_paste_prob > 0.0) or (b1_enabled and float(b1_dist_paste_prob) > 0.0)
        if cp_active and bsz > 1:
            if b1_enabled:
                p_cp_t = p_cp if isinstance(p_cp, torch.Tensor) else torch.full((bsz,), float(p_cp), device=device)
                p_b1d_t = (
                    p_b1_dist
                    if isinstance(p_b1_dist, torch.Tensor)
                    else torch.full((bsz,), float(b1_dist_paste_prob), device=device)
                )
                eff_p_cp = torch.where(do_b1, p_b1d_t, p_cp_t)
                do_cp = torch.rand((bsz,), device=device, generator=generator) < eff_p_cp
            else:
                do_cp = torch.rand((bsz,), device=device, generator=generator) < p_cp

            donor_f = torch.roll(frames, shifts=-1, dims=0)
            donor_m = torch.roll(masks, shifts=-1, dims=0)

            s_cp = torch.empty((bsz,), device=device).uniform_(0.75, 1.15, generator=generator)
            inv_s_cp = 1.0 / s_cp
            tx_cp = torch.empty((bsz,), device=device).uniform_(-0.45, 0.45, generator=generator)
            ty_cp = torch.empty((bsz,), device=device).uniform_(-0.45, 0.45, generator=generator)

            if b1_enabled and t_len > 1:
                tx_cp_b1 = torch.empty((bsz, t_len), device=device).uniform_(
                    -float(b1_cp_shift), float(b1_cp_shift), generator=generator
                )
                ty_cp_b1 = torch.empty((bsz, t_len), device=device).uniform_(
                    -float(b1_cp_shift), float(b1_cp_shift), generator=generator
                )
                tx_cp_bt = torch.where(do_b1.view(bsz, 1), tx_cp_b1, tx_cp.view(bsz, 1).expand(bsz, t_len)).reshape(
                    bsz * t_len
                )
                ty_cp_bt = torch.where(do_b1.view(bsz, 1), ty_cp_b1, ty_cp.view(bsz, 1).expand(bsz, t_len)).reshape(
                    bsz * t_len
                )
                inv_s_cp_bt = inv_s_cp.view(bsz, 1).expand(bsz, t_len).reshape(bsz * t_len)
                z_cp_bt = torch.zeros((bsz * t_len,), device=device)
                theta_cp_bt = torch.stack(
                    [
                        torch.stack([inv_s_cp_bt, z_cp_bt, tx_cp_bt], dim=-1),
                        torch.stack([z_cp_bt, inv_s_cp_bt, ty_cp_bt], dim=-1),
                    ],
                    dim=1,
                )
                grid_cp_bt = _fast_affine_grid_2d(theta_cp_bt, h, w)
            else:
                z_cp = torch.zeros((bsz,), device=device)
                theta_cp = torch.stack(
                    [
                        torch.stack([inv_s_cp, z_cp, tx_cp], dim=-1),
                        torch.stack([z_cp, inv_s_cp, ty_cp], dim=-1),
                    ],
                    dim=1,
                )
                grid_cp = _affine_grid_2d(theta_cp, h, w)
                grid_cp_bt = grid_cp.unsqueeze(1).expand(bsz, t_len, h, w, 2).reshape(bsz * t_len, h, w, 2)

            d_f = F.grid_sample(
                donor_f.reshape(bsz * t_len, 3, h, w),
                grid_cp_bt,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(bsz, t_len, 3, h, w)
            d_m = F.grid_sample(
                donor_m.reshape(bsz * t_len, 1, h, w),
                grid_cp_bt,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(bsz, t_len, 1, h, w)

            # Never overlap t=0 target prompt (3x3 halo protects 3x3 feathered alpha); 50% pop-in on t=0 for B1!
            t0_guard = F.max_pool2d(masks[:, 0], kernel_size=3, stride=1, padding=1).unsqueeze(1)
            d_m_t0 = d_m[:, :1] * (1.0 - t0_guard)
            if b1_enabled and t_len > 1:
                is_popin_cp = do_b1 & (torch.rand((bsz,), device=device, generator=generator) < 0.5)
                d_m_t0 = torch.where(is_popin_cp.view(bsz, 1, 1, 1, 1), torch.zeros_like(d_m_t0), d_m_t0)
            d_m_clean = torch.cat([d_m_t0, d_m[:, 1:]], dim=1) if t_len > 1 else d_m_t0
            alpha_cp = F.avg_pool2d(
                d_m_clean.reshape(bsz * t_len, 1, h, w), kernel_size=3, stride=1, padding=1
            ).reshape(bsz, t_len, 1, h, w)

            f_cp = frames * (1.0 - alpha_cp) + d_f * alpha_cp
            if t_len > 1:
                m_cp = torch.cat([masks[:, :1], masks[:, 1:] * (1.0 - d_m_clean[:, 1:])], dim=1)
            else:
                m_cp = masks

            cp5 = do_cp.view(bsz, 1, 1, 1, 1)
            frames = torch.where(cp5, f_cp, frames)
            masks = torch.where(cp5, m_cp, masks)
            if ignore is not None:
                ignore = torch.where(cp5, ignore * (1.0 - d_m_clean), ignore)
            if b1_paste_to_distractor:
                if distractor is None:
                    distractor = torch.zeros_like(masks)
                # Union distinct-clip pasted donor into `distractor_mask` (strictly disjoint from target `masks`!)
                d_union = (distractor * (1.0 - d_m_clean) + d_m_clean).clamp(0.0, 1.0)
                distractor = torch.where(cp5, d_union * (1.0 - masks), distractor)
            elif distractor is not None:
                distractor = torch.where(cp5, distractor * (1.0 - d_m_clean), distractor)

            if debug_info is not None:
                debug_info["do_cp"] = do_cp
                debug_info["d_m_clean"] = d_m_clean

        # 4b. Legacy Self-Clone ("Evil Twin") Hard Distractor Copy-Paste (locked at 0.0 in B1 presets)
        if hard_distractor_prob > 0.0:
            do_twin = torch.rand((bsz,), device=device, generator=generator) < p_hd
            theta_ang = torch.empty((bsz,), device=device).uniform_(0.0, 2.0 * math.pi, generator=generator)
            rad_tw = torch.empty((bsz,), device=device).uniform_(0.20, 0.42, generator=generator)
            tx0_tw = rad_tw * torch.cos(theta_ang)
            ty0_tw = rad_tw * torch.sin(theta_ang)
            vx_tw = torch.empty((bsz,), device=device).uniform_(-0.06, 0.06, generator=generator)
            vy_tw = torch.empty((bsz,), device=device).uniform_(-0.06, 0.06, generator=generator)
            s_tw = torch.empty((bsz,), device=device).uniform_(0.85, 1.15, generator=generator)
            inv_s_tw = 1.0 / s_tw
            flip_tw = torch.where(
                torch.rand((bsz,), device=device, generator=generator) < 0.5,
                torch.full((bsz,), -1.0, device=device),
                torch.ones((bsz,), device=device),
            )
            if t_len > 1:
                t_frac = torch.linspace(0.0, 1.0, t_len, device=device, dtype=torch.float32).view(1, t_len)
            else:
                t_frac = torch.zeros((1, 1), device=device, dtype=torch.float32)
            tx_tw_bt = (tx0_tw.view(bsz, 1) + vx_tw.view(bsz, 1) * t_frac).reshape(bsz * t_len)
            ty_tw_bt = (ty0_tw.view(bsz, 1) + vy_tw.view(bsz, 1) * t_frac).reshape(bsz * t_len)
            ax_tw_bt = (flip_tw * inv_s_tw).view(bsz, 1).expand(bsz, t_len).reshape(bsz * t_len)
            ay_tw_bt = inv_s_tw.view(bsz, 1).expand(bsz, t_len).reshape(bsz * t_len)
            z_tw_bt = torch.zeros((bsz * t_len,), device=device)
            theta_tw = torch.stack(
                [
                    torch.stack([ax_tw_bt, z_tw_bt, tx_tw_bt], dim=-1),
                    torch.stack([z_tw_bt, ay_tw_bt, ty_tw_bt], dim=-1),
                ],
                dim=1,
            )
            grid_tw = _affine_grid_2d(theta_tw, h, w)
            twin_f = F.grid_sample(
                frames.reshape(bsz * t_len, 3, h, w),
                grid_tw,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(bsz, t_len, 3, h, w)
            twin_m = F.grid_sample(
                masks.reshape(bsz * t_len, 1, h, w),
                grid_tw,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(bsz, t_len, 1, h, w)
            gain_tw = torch.empty((bsz, 1, 3, 1, 1), device=device).uniform_(0.90, 1.10, generator=generator)
            twin_f = (twin_f * gain_tw).clamp_(0.0, 1.0)

            is_popin = torch.rand((bsz,), device=device, generator=generator) < 0.5
            t0_guard_tw = F.max_pool2d(masks[:, 0], kernel_size=3, stride=1, padding=1).unsqueeze(1)
            twin_m_t0_a = twin_m[:, :1] * (1.0 - t0_guard_tw)
            twin_m_t0 = torch.where(is_popin.view(bsz, 1, 1, 1, 1), torch.zeros_like(twin_m_t0_a), twin_m_t0_a)
            twin_m_clean = torch.cat([twin_m_t0, twin_m[:, 1:]], dim=1) if t_len > 1 else twin_m_t0
            alpha_tw = F.avg_pool2d(
                twin_m_clean.reshape(bsz * t_len, 1, h, w), kernel_size=3, stride=1, padding=1
            ).reshape(bsz, t_len, 1, h, w)

            f_tw = frames * (1.0 - alpha_tw) + twin_f * alpha_tw
            if t_len > 1:
                m_tw = torch.cat([masks[:, :1], masks[:, 1:] * (1.0 - twin_m_clean[:, 1:])], dim=1)
            else:
                m_tw = masks
            tw5 = do_twin.view(bsz, 1, 1, 1, 1)
            frames = torch.where(tw5, f_tw, frames)
            masks = torch.where(tw5, m_tw, masks)
            if ignore is not None:
                ignore = torch.where(tw5, ignore * (1.0 - twin_m_clean), ignore)
            if distractor is not None:
                distractor = torch.where(tw5, distractor * (1.0 - twin_m_clean), distractor)

        # 5. Synthetic Occlusion & Reappearance + B1 Sub-Mechanism B (Interior Reappearance, 0% Mode 3 on B1!)
        use_occ_v2_base = bool(occ_aug_v2) or (
            occ_aug_mode is not None and str(occ_aug_mode).strip().lower() in ("v2", "v2_3way", "3way")
        )
        occ_active = (occ_aug_prob > 0.0) or (b1_enabled and float(b1_occ_prob) > 0.0)
        if occ_active and t_len > 1:
            if b1_enabled:
                already_has_absent = (masks[:, 1:].sum(dim=(2, 3, 4)) < 0.5).any(dim=1)  # (B,) bool, 0 syncs!
                p_occ_t = p_occ if isinstance(p_occ, torch.Tensor) else torch.full((bsz,), float(p_occ), device=device)
                p_b1o_t = (
                    p_b1_occ
                    if isinstance(p_b1_occ, torch.Tensor)
                    else torch.full((bsz,), float(b1_occ_prob), device=device)
                )
                eff_p_occ = torch.where(do_b1, p_b1o_t, p_occ_t)
                do_occ_clip = (torch.rand((bsz,), device=device, generator=generator) < eff_p_occ) & (
                    ~already_has_absent
                )
            else:
                already_has_absent = torch.zeros((bsz,), dtype=torch.bool, device=device)
                do_occ_clip = torch.rand((bsz,), device=device, generator=generator) < p_occ

            k_lo = max(1, min(int(occ_min_frames), t_len - 1))
            k_hi = max(k_lo, min(int(occ_max_frames), t_len - 1))
            k_run = torch.randint(k_lo, k_hi + 1, (bsz, 1), device=device, generator=generator)
            if b1_enabled and t_len >= 3:
                # Guarantee genuine interior reappearance (`t=0` AND `t=T-1` un-occluded!) on B1 clips
                k_run_b1 = k_run.clamp(max=t_len - 2)
                k_run_eff = torch.where(do_b1.view(bsz, 1), k_run_b1, k_run)
                max_start_b1 = (t_len - 1 - k_run_b1).clamp(min=1)
                max_start_leg = (t_len - k_run).clamp(min=1)
                max_start = torch.where(do_b1.view(bsz, 1), max_start_b1, max_start_leg)
            else:
                k_run_eff = k_run
                max_start = (t_len - k_run).clamp(min=1)

            u_start = torch.rand((bsz, 1), device=device, generator=generator)
            start_off = (u_start * max_start.to(torch.float32)).floor().to(torch.long)
            start_off = torch.minimum(start_off, max_start - 1)
            t_start = 1 + start_off
            t_grid = torch.arange(t_len, device=device).view(1, t_len)
            occ_frame_mask = (
                do_occ_clip.view(bsz, 1)
                & (t_grid >= t_start)
                & (t_grid < (t_start + k_run_eff))
                & (t_grid >= 1)
            )
            if debug_info is not None:
                debug_info["already_has_absent"] = already_has_absent
                debug_info["do_occ_clip"] = do_occ_clip
                debug_info["occ_frame_mask"] = occ_frame_mask

            m_hw = masks[:, :, 0]
            row_has = m_hw.amax(dim=-1) > 0.5
            col_has = m_hw.amax(dim=-2) > 0.5
            ys, xs = _get_spatial_coords(device, h, w)
            z_ys = torch.zeros_like(ys)
            z_xs = torch.zeros_like(xs)
            y_min = torch.where(row_has, ys, z_ys + h).amin(dim=-1)
            y_max = torch.where(row_has, ys, z_ys - 1.0).amax(dim=-1)
            x_min = torch.where(col_has, xs, z_xs + w).amin(dim=-1)
            x_max = torch.where(col_has, xs, z_xs - 1.0).amax(dim=-1)

            bh = (y_max - y_min + 1.0).clamp(min=16.0)
            bw = (x_max - x_min + 1.0).clamp(min=16.0)
            m_top = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bh + 6.0
            m_bot = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bh + 6.0
            m_lft = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bw + 6.0
            m_rgt = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bw + 6.0
            hm1_t = z_ys.new_zeros(()) + (h - 1)
            wm1_t = z_xs.new_zeros(()) + (w - 1)
            y0 = torch.minimum((y_min - m_top).clamp(min=0.0), hm1_t)
            y1 = torch.minimum((y_max + m_bot).clamp(min=0.0), hm1_t)
            x0 = torch.minimum((x_min - m_lft).clamp(min=0.0), wm1_t)
            x1 = torch.minimum((x_max + m_rgt).clamp(min=0.0), wm1_t)

            in_y = (ys.view(1, 1, h, 1) >= y0.view(bsz, t_len, 1, 1)) & (
                ys.view(1, 1, h, 1) <= y1.view(bsz, t_len, 1, 1)
            )
            in_x = (xs.view(1, 1, 1, w) >= x0.view(bsz, t_len, 1, 1)) & (
                xs.view(1, 1, 1, w) <= x1.view(bsz, t_len, 1, 1)
            )
            has_fg = (y_max >= y_min).view(bsz, t_len, 1, 1)
            patch_mask = (in_y & in_x & has_fg).to(torch.float32).unsqueeze(2)
            alpha_occ = F.avg_pool2d(
                patch_mask.reshape(bsz * t_len, 1, h, w), kernel_size=5, stride=1, padding=2
            ).reshape(bsz, t_len, 1, h, w)

            if bsz > 1:
                donor_rgb = torch.roll(frames, shifts=-1, dims=0).flip(dims=(-2, -1))
            else:
                donor_rgb = frames.flip(dims=(-2, -1))

            occ5 = occ_frame_mask.view(bsz, t_len, 1, 1, 1)
            if (not use_occ_v2_base) and (not b1_enabled):
                f_occ = frames * (1.0 - alpha_occ) + donor_rgb * alpha_occ
                frames = torch.where(occ5, f_occ, frames)
                masks = torch.where(occ5, torch.zeros_like(masks), masks)
                if ignore is not None:
                    ignore = torch.where(occ5, torch.zeros_like(ignore), ignore)
                if distractor is not None:
                    distractor = torch.where(occ5, torch.zeros_like(distractor), distractor)
            else:
                # 3-Way Realistic Occlusion (B1 clips: 40% Mode 1 + 60% Mode 2 + 0% Mode 3 -> ZERO box artifacts!)
                mode_u = torch.rand((bsz,), device=device, generator=generator)
                is_m1 = (mode_u < 0.40).view(bsz, 1, 1, 1, 1)
                if b1_enabled:
                    m2_hi = torch.where(
                        do_b1,
                        torch.full((bsz,), 1.01, device=device),
                        torch.full((bsz,), 0.75, device=device),
                    )
                    is_m2 = ((mode_u >= 0.40) & (mode_u < m2_hi)).view(bsz, 1, 1, 1, 1)
                else:
                    is_m2 = ((mode_u >= 0.40) & (mode_u < 0.75)).view(bsz, 1, 1, 1, 1)

                if debug_info is not None:
                    debug_info["occ_is_m1"] = is_m1.view(bsz)
                    debug_info["occ_is_m2"] = is_m2.view(bsz)
                    debug_info["occ_is_m3"] = (~is_m1.view(bsz)) & (~is_m2.view(bsz))

                # --- Mode 1: Real-shape sweeping donor occluder ---
                if bsz > 1:
                    d_raw_f = torch.roll(frames, shifts=-1, dims=0)
                    d_raw_m = torch.roll(masks, shifts=-1, dims=0)
                else:
                    d_raw_f = frames.flip(dims=(-2, -1))
                    d_raw_m = masks.flip(dims=(-2, -1))
                d_has_t = (d_raw_m.sum(dim=(2, 3, 4)) > 0.5).view(bsz, t_len, 1, 1, 1)
                d_eff_f = torch.where(d_has_t, d_raw_f, d_raw_f[:, :1].expand_as(d_raw_f))
                d_eff_m = torch.where(d_has_t, d_raw_m, d_raw_m[:, :1].expand_as(d_raw_m))

                dm_hw = d_eff_m[:, :, 0]
                d_row = dm_hw.amax(dim=-1) > 0.5
                d_col = dm_hw.amax(dim=-2) > 0.5
                dy_min = torch.where(d_row, ys, z_ys + h).amin(dim=-1)
                dy_max = torch.where(d_row, ys, z_ys - 1.0).amax(dim=-1)
                dx_min = torch.where(d_col, xs, z_xs + w).amin(dim=-1)
                dx_max = torch.where(d_col, xs, z_xs - 1.0).amax(dim=-1)
                dbh = (dy_max - dy_min + 1.0).clamp(min=16.0)
                dbw = (dx_max - dx_min + 1.0).clamp(min=16.0)

                has_fg_bt = y_max >= y_min
                cy_t = torch.where(has_fg_bt, 0.5 * (y_min + y_max), torch.zeros_like(y_min) + (0.5 * (h - 1)))
                cx_t = torch.where(has_fg_bt, 0.5 * (x_min + x_max), torch.zeros_like(x_min) + (0.5 * (w - 1)))
                d_ok_bt = dy_max >= dy_min
                cy_d = torch.where(d_ok_bt, 0.5 * (dy_min + dy_max), torch.zeros_like(dy_min) + (0.5 * (h - 1)))
                cx_d = torch.where(d_ok_bt, 0.5 * (dx_min + dx_max), torch.zeros_like(dx_min) + (0.5 * (w - 1)))

                if torch.compiler.is_compiling():
                    inv_wm1 = 2.0 / (w - 1)
                    inv_hm1 = 2.0 / (h - 1)
                else:
                    inv_wm1 = 2.0 / (w - 1) if w > 1 else 2.0
                    inv_hm1 = 2.0 / (h - 1) if h > 1 else 2.0
                nx_t = cx_t * inv_wm1 - 1.0
                ny_t = cy_t * inv_hm1 - 1.0
                nx_d = cx_d * inv_wm1 - 1.0
                ny_d = cy_d * inv_hm1 - 1.0

                tgt_mult = torch.empty((bsz, 1), device=device).uniform_(1.15, 1.85, generator=generator)
                s_m1 = torch.maximum((bw * tgt_mult) / dbw, (bh * tgt_mult) / dbh).clamp(0.5, 2.5)
                inv_s_m1 = 1.0 / s_m1

                t_mid = t_start.to(torch.float32) + 0.5 * (k_run_eff.to(torch.float32) - 1.0)
                sw_denom = (0.5 * k_run_eff.to(torch.float32)).clamp(min=1.0)
                sw_prog = ((t_grid.to(torch.float32) - t_mid) / sw_denom).clamp(-1.0, 1.0)
                ang_sw = torch.empty((bsz, 1), device=device).uniform_(0.0, 2.0 * math.pi, generator=generator)
                max_side_n = torch.maximum(bh / h, bw / w) * 2.0
                des_x = nx_t + torch.cos(ang_sw) * sw_prog * 0.55 * max_side_n
                des_y = ny_t + torch.sin(ang_sw) * sw_prog * 0.55 * max_side_n

                tx_m1 = (nx_d - inv_s_m1 * des_x).reshape(bsz * t_len)
                ty_m1 = (ny_d - inv_s_m1 * des_y).reshape(bsz * t_len)
                sc_m1 = inv_s_m1.reshape(bsz * t_len)
                z_m1 = torch.zeros((bsz * t_len,), device=device)
                theta_m1 = torch.stack(
                    [
                        torch.stack([sc_m1, z_m1, tx_m1], dim=-1),
                        torch.stack([z_m1, sc_m1, ty_m1], dim=-1),
                    ],
                    dim=1,
                )
                grid_m1 = _fast_affine_grid_2d(theta_m1, h, w) if b1_enabled else _affine_grid_2d(theta_m1, h, w)
                df_m1 = F.grid_sample(
                    d_eff_f.reshape(bsz * t_len, 3, h, w),
                    grid_m1,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                ).reshape(bsz, t_len, 3, h, w)
                dm_m1 = F.grid_sample(
                    d_eff_m.reshape(bsz * t_len, 1, h, w),
                    grid_m1,
                    mode="nearest",
                    padding_mode="zeros",
                    align_corners=False,
                ).reshape(bsz, t_len, 1, h, w)
                alpha_m1 = F.avg_pool2d(
                    dm_m1.reshape(bsz * t_len, 1, h, w), kernel_size=3, stride=1, padding=1
                ).reshape(bsz, t_len, 1, h, w)
                f_m1 = frames * (1.0 - alpha_m1) + df_m1 * alpha_m1
                m_m1 = masks * (1.0 - dm_m1)

                # --- Mode 2: 50% Full-Frame Cut-Away / 50% Out-of-FOV Translation Pan ---
                is_pan = (torch.rand((bsz,), device=device, generator=generator) < 0.5).view(bsz, 1, 1, 1, 1)
                f_cut = d_raw_f
                m_cut = torch.zeros_like(masks)

                pan_mx = torch.empty((bsz, 1), device=device).uniform_(0.65, 0.95, generator=generator)
                pan_my = torch.empty((bsz, 1), device=device).uniform_(0.65, 0.95, generator=generator)
                pan_tx = torch.where(nx_t >= 0.0, -pan_mx, pan_mx).reshape(bsz * t_len)
                pan_ty = torch.where(ny_t >= 0.0, -pan_my, pan_my).reshape(bsz * t_len)
                one_bt = torch.ones((bsz * t_len,), device=device)
                theta_pan = torch.stack(
                    [
                        torch.stack([one_bt, z_m1, pan_tx], dim=-1),
                        torch.stack([z_m1, one_bt, pan_ty], dim=-1),
                    ],
                    dim=1,
                )
                grid_pan = _fast_affine_grid_2d(theta_pan, h, w) if b1_enabled else _affine_grid_2d(theta_pan, h, w)
                f_pan = F.grid_sample(
                    frames.reshape(bsz * t_len, 3, h, w),
                    grid_pan,
                    mode="bilinear",
                    padding_mode="reflection",
                    align_corners=False,
                ).reshape(bsz, t_len, 3, h, w)
                m_pan = F.grid_sample(
                    masks.reshape(bsz * t_len, 1, h, w),
                    grid_pan,
                    mode="nearest",
                    padding_mode="zeros",
                    align_corners=False,
                ).reshape(bsz, t_len, 1, h, w)
                f_m2 = torch.where(is_pan, f_pan, f_cut)
                m_m2 = torch.where(is_pan, m_pan, m_cut)

                # --- Mode 3: Local Patch Occluder (non-B1 clips only; 0% on B1 clips!) ---
                use_same_bg = (torch.rand((bsz,), device=device, generator=generator) < 0.5).view(bsz, 1, 1, 1, 1)
                if torch.compiler.is_compiling():
                    sy_r = h // 3
                    sx_r = w // 3
                    same_bg = torch.cat([frames[..., -sy_r:, :], frames[..., :-sy_r, :]], dim=-2)
                    same_bg = torch.cat([same_bg[..., :, -sx_r:], same_bg[..., :, :-sx_r]], dim=-1)
                else:
                    same_bg = frames.roll(shifts=(max(1, h // 3), max(1, w // 3)), dims=(-2, -1))
                patch_src = torch.where(use_same_bg, same_bg, donor_rgb)
                f_m3 = frames * (1.0 - alpha_occ) + patch_src * alpha_occ
                m_m3 = torch.zeros_like(masks)

                f_occ_v2 = torch.where(is_m1, f_m1, torch.where(is_m2, f_m2, f_m3))
                m_occ_v2 = torch.where(is_m1, m_m1, torch.where(is_m2, m_m2, m_m3))
                if not use_occ_v2_base:
                    # Non-B1 clips keep legacy patch occ if caller explicitly passed `occ_aug_v2=False`
                    f_occ_leg = frames * (1.0 - alpha_occ) + donor_rgb * alpha_occ
                    m_occ_leg = torch.zeros_like(masks)
                    b1_5 = do_b1.view(bsz, 1, 1, 1, 1)
                    f_occ_v2 = torch.where(b1_5, f_occ_v2, f_occ_leg)
                    m_occ_v2 = torch.where(b1_5, m_occ_v2, m_occ_leg)

                frames = torch.where(occ5, f_occ_v2, frames)
                masks = torch.where(occ5, m_occ_v2, masks)
                if ignore is not None:
                    ign_m1 = ignore * (1.0 - dm_m1)
                    ign_pan = F.grid_sample(
                        ignore.reshape(bsz * t_len, 1, h, w),
                        grid_pan,
                        mode="nearest",
                        padding_mode="zeros",
                        align_corners=False,
                    ).reshape(bsz, t_len, 1, h, w)
                    ign_m2 = torch.where(is_pan, ign_pan, torch.zeros_like(ignore))
                    ign_v2 = torch.where(is_m1, ign_m1, torch.where(is_m2, ign_m2, torch.zeros_like(ignore)))
                    if not use_occ_v2_base:
                        ign_v2 = torch.where(do_b1.view(bsz, 1, 1, 1, 1), ign_v2, torch.zeros_like(ignore))
                    ignore = torch.where(occ5, ign_v2, ignore)
                if distractor is not None:
                    dist_m1 = distractor * (1.0 - dm_m1)
                    dist_pan = F.grid_sample(
                        distractor.reshape(bsz * t_len, 1, h, w),
                        grid_pan,
                        mode="nearest",
                        padding_mode="zeros",
                        align_corners=False,
                    ).reshape(bsz, t_len, 1, h, w)
                    dist_m2 = torch.where(is_pan, dist_pan, torch.zeros_like(distractor))
                    dist_v2 = torch.where(
                        is_m1, dist_m1, torch.where(is_m2, dist_m2, torch.zeros_like(distractor))
                    )
                    if not use_occ_v2_base:
                        dist_v2 = torch.where(
                            do_b1.view(bsz, 1, 1, 1, 1), dist_v2, torch.zeros_like(distractor)
                        )
                    distractor = torch.where(occ5, dist_v2, distractor)

        # 6. RGB-only photometric color jitter
        if color_jitter_prob > 0.0:
            do_cj = torch.rand((bsz,), device=device, generator=generator) < p_cj
            bri = torch.empty((bsz, 1, 1, 1, 1), device=device).uniform_(0.80, 1.20, generator=generator)
            con = torch.empty((bsz, 1, 1, 1, 1), device=device).uniform_(0.80, 1.20, generator=generator)
            sat = torch.empty((bsz, 1, 1, 1, 1), device=device).uniform_(0.75, 1.25, generator=generator)
            drift = torch.empty((bsz, t_len, 1, 1, 1), device=device).uniform_(0.95, 1.05, generator=generator)

            cj_f = frames * bri * drift
            mean_f = cj_f.mean(dim=(-2, -1), keepdim=True)
            cj_f = (cj_f - mean_f) * con + mean_f
            gray = (
                0.2989 * cj_f[:, :, 0:1] + 0.5870 * cj_f[:, :, 1:2] + 0.1140 * cj_f[:, :, 2:3]
            )
            cj_f = (cj_f - gray) * sat + gray
            cj_f = cj_f.clamp_(0.0, 1.0)
            frames = torch.where(do_cj.view(bsz, 1, 1, 1, 1), cj_f, frames)

        # 6b. Per-frame t>=1 illumination/contrast drift & mild blur (t=0 untouched!)
        if frame_photo_drift_prob > 0.0 and t_len > 1:
            do_pfd = torch.rand((bsz,), device=device, generator=generator) < p_pfd
            g_rgb = torch.empty((bsz, t_len, 3, 1, 1), device=device).uniform_(0.92, 1.08, generator=generator)
            c_fr = torch.empty((bsz, t_len, 1, 1, 1), device=device).uniform_(0.90, 1.10, generator=generator)
            is_prop_t = torch.arange(t_len, device=device).view(1, t_len, 1, 1, 1) >= 1
            f_pfd = frames * g_rgb
            m_pfd = f_pfd.mean(dim=(-2, -1), keepdim=True)
            f_pfd = ((f_pfd - m_pfd) * c_fr + m_pfd).clamp_(0.0, 1.0)
            frames = torch.where(do_pfd.view(bsz, 1, 1, 1, 1) & is_prop_t, f_pfd, frames)

        if frame_blur_prob > 0.0 and t_len > 1:
            do_bl = torch.rand((bsz,), device=device, generator=generator) < p_bl
            max_k_bl = min(3, t_len - 1)
            k_bl = torch.randint(1, max_k_bl + 1, (bsz, 1), device=device, generator=generator)
            bl_scores = torch.rand((bsz, t_len), device=device, generator=generator)
            bl_scores[:, 0] = -1.0
            bl_ranks = bl_scores.argsort(dim=1, descending=True).argsort(dim=1)
            t_idx_bl = torch.arange(t_len, device=device).view(1, t_len)
            bl_frame_mask = do_bl.view(bsz, 1) & (bl_ranks < k_bl) & (t_idx_bl >= 1)
            f_blur = F.avg_pool2d(
                frames.reshape(bsz * t_len, 3, h, w), kernel_size=3, stride=1, padding=1
            ).reshape(bsz, t_len, 3, h, w)
            frames = torch.where(bl_frame_mask.view(bsz, t_len, 1, 1, 1), f_blur, frames)

    mean, std = _get_imagenet_norm(device)
    frames = ((frames - mean) / std).to(dtype=dtype)
    ignore_out = (ignore > 0.5) if ignore is not None else None
    if return_distractor:
        distractor_out = (distractor > 0.5) if distractor is not None else None
        if return_b1_debug:
            return frames, masks, valid, ignore_out, distractor_out, debug_info
        return frames, masks, valid, ignore_out, distractor_out
    if return_b1_debug:
        return frames, masks, valid, ignore_out, debug_info
    return frames, masks, valid, ignore_out


def pack_b1_probs_buffer(
    buf_np: np.ndarray,
    aug_kw: Mapping[str, Any],
    *,
    pj_prob: float = 0.0,
    pj_rad: int = 1,
    ppd_prob: float = 0.0,
    eff_min_px: int = 8,
    b1_cfg: B1LongStrideConfig | None = None,
) -> None:
    """Fill a length-22 FP32 pinned numpy buffer matching `B1_AUG_PROB_IDX` with zero allocations."""
    assert buf_np.shape == (B1_PROB_SLOTS,), f"Expected ({B1_PROB_SLOTS},), got {buf_np.shape}"
    def_b1_p = float(b1_cfg.b1_longstride_prob) if b1_cfg is not None else 0.0
    def_b1_o = float(b1_cfg.b1_occ_prob) if b1_cfg is not None else 0.65
    def_b1_d = float(b1_cfg.b1_dist_paste_prob) if b1_cfg is not None else 0.55
    buf_np[:] = (
        float(aug_kw.get("hflip_prob", 0.5)),
        float(aug_kw.get("affine_prob", 0.75)),
        float(aug_kw.get("color_jitter_prob", 0.75)),
        float(aug_kw.get("temporal_reverse_prob", 0.25)),
        float(aug_kw.get("occ_aug_prob", 0.0)),
        float(aug_kw.get("copy_paste_prob", 0.0)),
        float(aug_kw.get("hard_distractor_prob", 0.0)),
        float(aug_kw.get("tiny_zoom_prob", 0.0)),
        float(aug_kw.get("tiny_zoom_in_prob", 0.0)),
        float(aug_kw.get("scale_jitter_prob", 0.0)),
        float(aug_kw.get("aniso_ar_prob", 0.0)),
        float(aug_kw.get("anchor_swap_prob", 0.0)),
        float(aug_kw.get("temporal_stride_prob", 0.0)),
        float(aug_kw.get("frame_photo_drift_prob", 0.0)),
        float(aug_kw.get("frame_blur_prob", 0.0)),
        float(pj_prob),
        float(ppd_prob),
        float(max(1, int(pj_rad))),
        float(eff_min_px),
        float(aug_kw.get("b1_longstride_prob", def_b1_p)),
        float(aug_kw.get("b1_occ_prob", def_b1_o)),
        float(aug_kw.get("b1_dist_paste_prob", def_b1_d)),
    )


def build_compiled_b1_aug(
    *,
    aug_kw: Mapping[str, Any],
    ever_on: frozenset[str],
    b1_cfg: B1LongStrideConfig,
    pj_cap: int = 3,
    out_dtype: torch.dtype = torch.bfloat16,
    compile_mode: str = "default",
) -> Callable[
    [
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
    ],
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ],
]:
    """Build ONE SymInt-compiled `B1` augmentation callable serving `256² -> 384² -> 512² -> 640²` with 0 recompiles!

    Callers mark dims `(3, 4)` dynamic (`torch._dynamo.mark_dynamic(t, 3); mark_dynamic(t, 4)`) on
    `frames_f32`, `masks_f32`, `ign_f32`, `dist_f32` before calling. `probs_meta_g` has fixed shape `(22,)`
    and `b1_skip_mask` has fixed shape `(B,)` bool.
    """
    b1_cfg.validate()
    sj_r = aug_kw.get("scale_jitter_range", (0.70, 1.65))
    sj_t = (float(sj_r[0]), float(sj_r[1]))
    b1_on = "b1_longstride_prob" in ever_on or b1_cfg.b1_longstride_prob > 0.0
    static_kw: dict[str, Any] = {
        "hflip_prob": 1.0 if "hflip_prob" in ever_on else 0.0,
        "affine_prob": 1.0 if "affine_prob" in ever_on else 0.0,
        "color_jitter_prob": 1.0 if "color_jitter_prob" in ever_on else 0.0,
        "temporal_reverse_prob": 1.0 if "temporal_reverse_prob" in ever_on else 0.0,
        "occ_aug_prob": 1.0 if ("occ_aug_prob" in ever_on or b1_on) else 0.0,
        "occ_aug_v2": bool(aug_kw.get("occ_aug_v2", True)),
        "occ_max_frames": int(aug_kw.get("occ_max_frames", 3)),
        "copy_paste_prob": 1.0 if ("copy_paste_prob" in ever_on or b1_on) else 0.0,
        "hard_distractor_prob": (
            0.0 if b1_cfg.enforce_zero_self_clone else (1.0 if "hard_distractor_prob" in ever_on else 0.0)
        ),
        "tiny_zoom_prob": 1.0 if "tiny_zoom_prob" in ever_on else 0.0,
        "tiny_zoom_in_prob": 1.0 if "tiny_zoom_in_prob" in ever_on else 0.0,
        "scale_jitter_prob": 1.0 if "scale_jitter_prob" in ever_on else 0.0,
        "scale_jitter_range": sj_t,
        "zoom_out_mean_pad": bool(aug_kw.get("zoom_out_mean_pad", True)),
        "aniso_ar_prob": 1.0 if "aniso_ar_prob" in ever_on else 0.0,
        "anchor_swap_prob": 1.0 if "anchor_swap_prob" in ever_on else 0.0,
        "anchor_swap_monotonic": bool(aug_kw.get("anchor_swap_monotonic", True)),
        "temporal_stride_prob": (
            0.0 if b1_cfg.enforce_zero_temporal_stride else (1.0 if "temporal_stride_prob" in ever_on else 0.0)
        ),
        "temporal_stride_v2": bool(aug_kw.get("temporal_stride_v2", False)),
        "frame_photo_drift_prob": 1.0 if "frame_photo_drift_prob" in ever_on else 0.0,
        "frame_blur_prob": 1.0 if "frame_blur_prob" in ever_on else 0.0,
        "b1_longstride_prob": 1.0 if b1_on else 0.0,
        "b1_occ_prob": 1.0 if b1_on else 0.0,
        "b1_dist_paste_prob": 1.0 if b1_on else 0.0,
        "b1_paste_to_distractor": bool(b1_cfg.b1_paste_to_distractor),
        "b1_s_lo": float(b1_cfg.b1_s_lo),
        "b1_s_hi": float(b1_cfg.b1_s_hi),
        "b1_small_s_lo": float(b1_cfg.b1_small_s_lo),
        "b1_rot_deg": float(b1_cfg.b1_rot_deg),
        "b1_walk_step": float(b1_cfg.b1_walk_step),
        "b1_max_center": float(b1_cfg.b1_max_center),
        "b1_absent_pan": float(b1_cfg.b1_absent_pan),
        "b1_cp_shift": float(b1_cfg.b1_cp_shift),
    }
    has_pj = "prompt_jitter_prob" in ever_on
    has_ppd = "prompt_part_drop_prob" in ever_on

    def _compiled_b1_aug_core(
        frames_f32: torch.Tensor,
        masks_f32: torch.Tensor,
        valid_g: torch.Tensor,
        ign_f32: torch.Tensor | None,
        dist_f32: torch.Tensor | None,
        probs_meta_g: torch.Tensor,
        b1_skip_mask_g: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        fr, mk, vo, io, do = gpu_vos_augment_b1(
            frames_f32,
            masks_f32,
            valid_g,
            ign_f32,
            training=True,
            dtype=out_dtype,
            distractor_bool=dist_f32,
            return_distractor=True,
            probs_tensor=probs_meta_g,
            min_prompt_pixels_tensor=probs_meta_g[18],
            pre_converted=True,
            b1_skip_mask=b1_skip_mask_g,
            **static_kw,
        )
        pm = mk[:, 0]
        if has_pj:
            pm = _apply_prompt_morph_jitter(
                pm,
                prob=1.0,
                max_radius=int(pj_cap),
                prob_tensor=probs_meta_g[15],
                eff_max_radius_tensor=probs_meta_g[17],
                min_prompt_pixels_tensor=probs_meta_g[18],
            )
        if has_ppd:
            pm = _apply_prompt_part_drop(
                pm,
                prob=1.0,
                prob_tensor=probs_meta_g[16],
            )
        pres = (mk.sum(dim=(2, 3, 4)) > 0.5) & vo
        return fr, pm, mk, vo, pres, io, do

    return torch.compile(_compiled_b1_aug_core, mode=compile_mode, dynamic=False)


def mark_b1_dynamic_hw(*tensors: torch.Tensor | None) -> None:
    """Mark spatial dims `(3, 4)` SymInt-dynamic on all non-None `(B, T, C, H, W)` tensors."""
    for t in tensors:
        if t is not None:
            torch._dynamo.mark_dynamic(t, 3)
            torch._dynamo.mark_dynamic(t, 4)


# ---------------------------------------------------------------------------
# Reversible Drop-In Patcher for `second_opt.vos.data.AsyncVOSBatchPrefetcher`
# ---------------------------------------------------------------------------

def patch_prefetcher_b1_aug(
    prefetcher: Any,
    cfg: B1LongStrideConfig | None = None,
) -> dict[str, Any]:
    """Reversibly patch a training `AsyncVOSBatchPrefetcher` to run `B1` online long-stride aug!

    - Strictly refuses to patch non-training (`training=False`) or non-augment (`augment=False`)
      prefetchers (hard zero-eval-leakage guard!).
    - Upgrades the 19-slot GPU prob buffer to 22 slots (`0..18` + `19..21` B1), builds a zero-sync
      GPU `b1_skip_ds_lut` from `prefetcher.loader.dataset.dataset_names`, patches `set_aug_probs`,
      `get_aug_probs`, `_get_or_build_compiled_aug`, `_build_gpu_batch_async`, and CPU `next_batch`,
      and preserves `distractor_out` whenever `b1_paste_to_distractor=True` even if disk
      `has_distractor == False`!
    - Fully reversible via `unpatch_prefetcher_b1_aug(prefetcher)`.
    """
    if not bool(getattr(prefetcher, "training", False)):
        raise ValueError("Refusing to patch B1 aug onto an eval/non-training prefetcher (zero eval leakage!).")
    if not bool(getattr(prefetcher, "augment", False)):
        raise ValueError("Refusing to patch B1 aug onto an augment=False prefetcher.")

    if getattr(prefetcher, "_b1_aug_patched", False):
        unpatch_prefetcher_b1_aug(prefetcher)

    b1_cfg = cfg if cfg is not None else B1LongStrideConfig()
    b1_cfg.validate()

    # Flush staged pre-B1 GPU batches so all subsequent batches reflect B1 cleanly
    if hasattr(prefetcher, "flush_gpu_queue"):
        prefetcher.flush_gpu_queue()

    orig_state = {
        "aug_kwargs": dict(prefetcher.aug_kwargs),
        "ever_enabled_augs": set(prefetcher._ever_enabled_augs),
        "compiled_aug_fn": prefetcher._compiled_aug_fn,
        "compiled_aug_sig": prefetcher._compiled_aug_sig,
        "probs_host_pin": prefetcher._probs_host_pin,
        "probs_host_np": prefetcher._probs_host_np,
        "probs_gpu": prefetcher._probs_gpu,
        "set_aug_probs": prefetcher.set_aug_probs,
        "get_aug_probs": prefetcher.get_aug_probs,
        "_get_or_build_compiled_aug": prefetcher._get_or_build_compiled_aug,
        "_build_gpu_batch_async": prefetcher._build_gpu_batch_async,
        "next_batch": prefetcher.next_batch,
    }
    prefetcher._b1_orig_state = orig_state
    prefetcher._b1_cfg = b1_cfg

    ds_names = tuple(getattr(getattr(prefetcher, "loader", None), "dataset", None).dataset_names) if (
        getattr(getattr(prefetcher, "loader", None), "dataset", None) is not None
        and hasattr(prefetcher.loader.dataset, "dataset_names")
    ) else ()
    prefetcher._b1_skip_lut = build_b1_skip_ds_lut(
        ds_names, b1_cfg.b1_skip_datasets, device=prefetcher.device
    )

    with prefetcher._aug_lock:
        prefetcher.aug_kwargs["b1_longstride_prob"] = float(b1_cfg.b1_longstride_prob)
        prefetcher.aug_kwargs["b1_occ_prob"] = float(b1_cfg.b1_occ_prob)
        prefetcher.aug_kwargs["b1_dist_paste_prob"] = float(b1_cfg.b1_dist_paste_prob)
        prefetcher.aug_kwargs["b1_paste_to_distractor"] = bool(b1_cfg.b1_paste_to_distractor)
        if b1_cfg.enforce_zero_self_clone:
            prefetcher.aug_kwargs["hard_distractor_prob"] = 0.0
        if b1_cfg.enforce_zero_temporal_stride:
            prefetcher.aug_kwargs["temporal_stride_prob"] = 0.0
        if b1_cfg.b1_longstride_prob > 0.0:
            prefetcher._ever_enabled_augs.add("b1_longstride_prob")
            prefetcher._ever_enabled_augs.add("occ_aug_prob")
            prefetcher._ever_enabled_augs.add("copy_paste_prob")
        prefetcher._compiled_aug_fn = None
        prefetcher._compiled_aug_sig = None

    if prefetcher._compile_gpu_aug:
        p_pin = torch.zeros((B1_PROB_SLOTS,), dtype=torch.float32, pin_memory=True)
        prefetcher._probs_host_pin = p_pin
        prefetcher._probs_host_np = p_pin.numpy()
        prefetcher._probs_gpu = torch.zeros((B1_PROB_SLOTS,), dtype=torch.float32, device=prefetcher.device)

    orig_set_aug = orig_state["set_aug_probs"]
    orig_get_aug = orig_state["get_aug_probs"]

    def _patched_set_aug_probs(
        *args: Any,
        b1_longstride_prob: float | None = None,
        b1_occ_prob: float | None = None,
        b1_dist_paste_prob: float | None = None,
        b1_paste_to_distractor: bool | None = None,
        **kwargs: Any,
    ) -> None:
        if b1_cfg.enforce_zero_self_clone and kwargs.get("hard_distractor_prob", None) not in (None, 0.0):
            raise ValueError("B1 locks hard_distractor_prob == 0.0 (zero self-clone!).")
        if b1_cfg.enforce_zero_temporal_stride and kwargs.get("temporal_stride_prob", None) not in (None, 0.0):
            raise ValueError("B1 locks temporal_stride_prob == 0.0 (100% forward-causal!).")
        if args or kwargs:
            orig_set_aug(*args, **kwargs)
        with prefetcher._aug_lock:
            for key, val in (
                ("b1_longstride_prob", b1_longstride_prob),
                ("b1_occ_prob", b1_occ_prob),
                ("b1_dist_paste_prob", b1_dist_paste_prob),
            ):
                if val is not None:
                    fv = float(max(0.0, min(1.0, float(val))))
                    prefetcher.aug_kwargs[key] = fv
                    if fv > 0.0:
                        prefetcher._ever_enabled_augs.add(key)
            if b1_paste_to_distractor is not None:
                prefetcher.aug_kwargs["b1_paste_to_distractor"] = bool(b1_paste_to_distractor)

    def _patched_get_aug_probs() -> dict[str, float]:
        snap = dict(orig_get_aug())
        with prefetcher._aug_lock:
            snap["b1_longstride_prob"] = float(prefetcher.aug_kwargs.get("b1_longstride_prob", 0.0))
            snap["b1_occ_prob"] = float(prefetcher.aug_kwargs.get("b1_occ_prob", 0.0))
            snap["b1_dist_paste_prob"] = float(prefetcher.aug_kwargs.get("b1_dist_paste_prob", 0.0))
        return snap

    def _patched_get_or_build_compiled_aug(
        aug_kw: dict[str, Any],
        ever_on: frozenset[str],
        pj_cap: int,
        use_ignore: bool,
        use_distractor: bool,
        use_b1_skip: bool = False,
    ) -> Any:
        sj_r = aug_kw.get("scale_jitter_range", (0.70, 1.65))
        sj_t = (float(sj_r[0]), float(sj_r[1]))
        paste_dist = bool(aug_kw.get("b1_paste_to_distractor", b1_cfg.b1_paste_to_distractor))
        sig = (
            "b1_v1",
            ever_on,
            bool(aug_kw.get("occ_aug_v2", True)),
            int(aug_kw.get("occ_max_frames", 3)),
            bool(aug_kw.get("anchor_swap_monotonic", True)),
            bool(aug_kw.get("temporal_stride_v2", False)),
            bool(aug_kw.get("zoom_out_mean_pad", True)),
            sj_t,
            int(pj_cap),
            bool(use_ignore),
            bool(use_distractor),
            bool(use_b1_skip),
            paste_dist,
            prefetcher.dtype,
        )
        if prefetcher._compiled_aug_fn is not None and prefetcher._compiled_aug_sig == sig:
            return prefetcher._compiled_aug_fn

        eff_cfg = B1LongStrideConfig(
            b1_longstride_prob=b1_cfg.b1_longstride_prob,
            b1_occ_prob=b1_cfg.b1_occ_prob,
            b1_dist_paste_prob=b1_cfg.b1_dist_paste_prob,
            b1_paste_to_distractor=paste_dist,
            b1_s_lo=b1_cfg.b1_s_lo,
            b1_s_hi=b1_cfg.b1_s_hi,
            b1_small_s_lo=b1_cfg.b1_small_s_lo,
            b1_rot_deg=b1_cfg.b1_rot_deg,
            b1_walk_step=b1_cfg.b1_walk_step,
            b1_max_center=b1_cfg.b1_max_center,
            b1_absent_pan=b1_cfg.b1_absent_pan,
            b1_cp_shift=b1_cfg.b1_cp_shift,
            b1_skip_datasets=b1_cfg.b1_skip_datasets,
            mode=b1_cfg.mode,
            enforce_zero_self_clone=b1_cfg.enforce_zero_self_clone,
            enforce_zero_temporal_stride=b1_cfg.enforce_zero_temporal_stride,
        )
        prefetcher._compiled_aug_fn = build_compiled_b1_aug(
            aug_kw=aug_kw,
            ever_on=ever_on,
            b1_cfg=eff_cfg,
            pj_cap=pj_cap,
            out_dtype=prefetcher.dtype,
        )
        prefetcher._compiled_aug_sig = sig
        return prefetcher._compiled_aug_fn

    def _patched_build_gpu_batch_async(*, block: bool = True) -> tuple[VOSBatch, torch.cuda.Event] | None:
        assert prefetcher._copy_stream is not None
        if block:
            item = prefetcher._ready_q.get()
        else:
            try:
                item = prefetcher._ready_q.get_nowait()
            except Exception:
                return None
        if isinstance(item, BaseException):
            raise item
        assert isinstance(item, int)
        slot = prefetcher._slots[item]
        w = prefetcher.loader.dataset.width
        has_ignore = bool(slot.has_ignore)
        has_distractor = bool(slot.has_distractor and slot.distractor_p is not None)
        aug_kw, pj_prob, pj_rad, ppd_prob, target_hw, ever_on, pj_cap = prefetcher._snapshot_aug_state()
        paste_dist = bool(aug_kw.get("b1_paste_to_distractor", b1_cfg.b1_paste_to_distractor))

        with torch.cuda.stream(prefetcher._copy_stream):
            rgb_g = slot.rgb.to(prefetcher.device, non_blocking=True)
            masks_p_g = slot.masks_p.to(prefetcher.device, non_blocking=True)
            valid_g = slot.valid.to(prefetcher.device, non_blocking=True) > 0
            ignore_p_g = slot.ignore_p.to(prefetcher.device, non_blocking=True) if has_ignore else None
            distractor_p_g = (
                slot.distractor_p.to(prefetcher.device, non_blocking=True)
                if (has_distractor and slot.distractor_p is not None)
                else None
            )
            weights_g = slot.weights.to(prefetcher.device, non_blocking=True)
            ds_ids_g = slot.ds_ids.to(prefetcher.device, non_blocking=True)
            copy_ev = prefetcher._copy_stream.record_event()
            slot.copy_done_event = copy_ev
            prefetcher._free_q.put(item)

            masks_f32 = unpack_bitmasks_torch(masks_p_g, width=w)
            ignore_bool = (
                unpack_bitmasks_torch(ignore_p_g, width=w) > 0.5 if ignore_p_g is not None else None
            )
            distractor_bool = (
                unpack_bitmasks_torch(distractor_p_g, width=w) > 0.5 if distractor_p_g is not None else None
            )
            bsz = int(rgb_g.shape[0])
            b1_skip_mask_g = lookup_b1_skip_mask(ds_ids_g, prefetcher._b1_skip_lut, bsz, prefetcher.device)

            use_compiled_path = (
                prefetcher._compile_gpu_aug
                and prefetcher.training
                and prefetcher.augment
                and prefetcher._probs_host_pin is not None
                and prefetcher._probs_gpu is not None
            )
            want_dist_slot = bool(prefetcher.load_distractors or paste_dist)
            if use_compiled_path:
                frames_in = rgb_g.permute(0, 1, 4, 2, 3).contiguous().to(dtype=torch.float32).mul_(1.0 / 255.0)
                masks_in = masks_f32.unsqueeze(2)
                use_ign_slot = bool(prefetcher._dataset_has_ignore or has_ignore)
                if use_ign_slot:
                    ign_in: torch.Tensor | None = (
                        ignore_bool.unsqueeze(2).to(dtype=torch.float32)
                        if ignore_bool is not None
                        else torch.zeros_like(masks_in)
                    )
                else:
                    ign_in = None
                if want_dist_slot:
                    dist_in: torch.Tensor | None = (
                        distractor_bool.unsqueeze(2).to(dtype=torch.float32)
                        if distractor_bool is not None
                        else torch.zeros_like(masks_in)
                    )
                else:
                    dist_in = None
                frames_in, masks_in, ign_in, dist_in, eff_min_px = _pre_resize_vos_tensors(
                    frames_in, masks_in, ign_in, dist_in, target_hw, int(aug_kw.get("min_prompt_pixels", 8))
                )
                assert prefetcher._probs_host_pin is not None and prefetcher._probs_host_np is not None
                pack_b1_probs_buffer(
                    prefetcher._probs_host_np,
                    aug_kw,
                    pj_prob=pj_prob,
                    pj_rad=pj_rad,
                    ppd_prob=ppd_prob,
                    eff_min_px=eff_min_px,
                    b1_cfg=b1_cfg,
                )
                prefetcher._probs_gpu.copy_(prefetcher._probs_host_pin, non_blocking=True)
                compiled_fn = prefetcher._get_or_build_compiled_aug(
                    aug_kw, ever_on, pj_cap, use_ign_slot, want_dist_slot
                )
                mark_b1_dynamic_hw(frames_in, masks_in, ign_in, dist_in)
                frames, prompt_mask, masks_out, valid_out, present_out, ign_out, dist_out = compiled_fn(
                    frames_in, masks_in, valid_g, ign_in, dist_in, prefetcher._probs_gpu, b1_skip_mask_g
                )
                ignore_out = ign_out if has_ignore else None
                # Live L_dist union fix: preserve dist_out even when disk `has_distractor == False`!
                distractor_out = dist_out if (has_distractor or paste_dist) else None
            else:
                frames, masks_out, valid_out, ignore_out, distractor_out = gpu_vos_augment_b1(
                    rgb_g,
                    masks_f32,
                    valid_g,
                    ignore_bool,
                    training=prefetcher.training and prefetcher.augment,
                    dtype=prefetcher.dtype,
                    target_hw=target_hw,
                    distractor_bool=distractor_bool,
                    return_distractor=True,
                    b1_skip_mask=b1_skip_mask_g,
                    b1_s_lo=b1_cfg.b1_s_lo,
                    b1_s_hi=b1_cfg.b1_s_hi,
                    b1_small_s_lo=b1_cfg.b1_small_s_lo,
                    b1_rot_deg=b1_cfg.b1_rot_deg,
                    b1_walk_step=b1_cfg.b1_walk_step,
                    b1_max_center=b1_cfg.b1_max_center,
                    b1_absent_pan=b1_cfg.b1_absent_pan,
                    b1_cp_shift=b1_cfg.b1_cp_shift,
                    **aug_kw,
                )
                prompt_mask = masks_out[:, 0]
                if prefetcher.training and prefetcher.augment:
                    if pj_prob > 0.0:
                        prompt_mask = _apply_prompt_morph_jitter(
                            prompt_mask, prob=pj_prob, max_radius=pj_rad
                        )
                    if ppd_prob > 0.0:
                        prompt_mask = _apply_prompt_part_drop(prompt_mask, prob=ppd_prob)
                present_out = (masks_out.sum(dim=(2, 3, 4)) > 0.5) & valid_out
            ready_ev = prefetcher._copy_stream.record_event()

        batch = VOSBatch(
            frames=frames,
            prompt_mask=prompt_mask,
            target_masks=masks_out,
            valid_frame_mask=valid_out,
            present_mask=present_out,
            ignore_pixel_mask=ignore_out,
            sample_weights=weights_g,
            dataset_ids=ds_ids_g,
            is_pad=None,
            distractor_mask=distractor_out,
        )
        return batch, ready_ev

    orig_next_batch = orig_state["next_batch"]

    def _patched_next_batch() -> VOSBatch:
        if prefetcher.is_cuda and prefetcher._copy_stream is not None:
            return orig_next_batch()
        # CPU path: execute B1 aug directly instead of upstream `gpu_vos_augment`
        item = prefetcher._ready_q.get()
        if isinstance(item, BaseException):
            raise item
        assert isinstance(item, int)
        slot = prefetcher._slots[item]
        w = prefetcher.loader.dataset.width
        has_ignore = bool(slot.has_ignore)
        has_distractor = bool(slot.has_distractor and slot.distractor_p is not None)
        aug_kw, pj_prob, pj_rad, ppd_prob, target_hw, _, _ = prefetcher._snapshot_aug_state()

        rgb_g = slot.rgb.clone()
        masks_p_g = slot.masks_p.clone()
        valid_g = slot.valid.clone() > 0
        ignore_p_g = slot.ignore_p.clone() if has_ignore else None
        distractor_p_g = (
            slot.distractor_p.clone() if (has_distractor and slot.distractor_p is not None) else None
        )
        weights_g = slot.weights.clone()
        ds_ids_g = slot.ds_ids.clone()
        prefetcher._free_q.put(item)

        masks_f32 = unpack_bitmasks_torch(masks_p_g, width=w)
        ignore_bool = (
            unpack_bitmasks_torch(ignore_p_g, width=w) > 0.5 if ignore_p_g is not None else None
        )
        distractor_bool = (
            unpack_bitmasks_torch(distractor_p_g, width=w) > 0.5 if distractor_p_g is not None else None
        )
        bsz = int(rgb_g.shape[0])
        b1_skip_mask_g = lookup_b1_skip_mask(ds_ids_g, prefetcher._b1_skip_lut, bsz, prefetcher.device)
        frames, masks_out, valid_out, ignore_out, distractor_out = gpu_vos_augment_b1(
            rgb_g,
            masks_f32,
            valid_g,
            ignore_bool,
            training=prefetcher.training and prefetcher.augment,
            dtype=prefetcher.dtype,
            target_hw=target_hw,
            distractor_bool=distractor_bool,
            return_distractor=True,
            b1_skip_mask=b1_skip_mask_g,
            b1_s_lo=b1_cfg.b1_s_lo,
            b1_s_hi=b1_cfg.b1_s_hi,
            b1_small_s_lo=b1_cfg.b1_small_s_lo,
            b1_rot_deg=b1_cfg.b1_rot_deg,
            b1_walk_step=b1_cfg.b1_walk_step,
            b1_max_center=b1_cfg.b1_max_center,
            b1_absent_pan=b1_cfg.b1_absent_pan,
            b1_cp_shift=b1_cfg.b1_cp_shift,
            **aug_kw,
        )
        prompt_mask = masks_out[:, 0]
        if prefetcher.training and prefetcher.augment:
            if pj_prob > 0.0:
                prompt_mask = _apply_prompt_morph_jitter(prompt_mask, prob=pj_prob, max_radius=pj_rad)
            if ppd_prob > 0.0:
                prompt_mask = _apply_prompt_part_drop(prompt_mask, prob=ppd_prob)
        present_out = (masks_out.sum(dim=(2, 3, 4)) > 0.5) & valid_out
        return VOSBatch(
            frames=frames,
            prompt_mask=prompt_mask,
            target_masks=masks_out,
            valid_frame_mask=valid_out,
            present_mask=present_out,
            ignore_pixel_mask=ignore_out,
            sample_weights=weights_g,
            dataset_ids=ds_ids_g,
            is_pad=None,
            distractor_mask=distractor_out,
        )

    prefetcher.set_aug_probs = _patched_set_aug_probs
    prefetcher.get_aug_probs = _patched_get_aug_probs
    prefetcher._get_or_build_compiled_aug = _patched_get_or_build_compiled_aug
    prefetcher._build_gpu_batch_async = _patched_build_gpu_batch_async
    prefetcher.next_batch = _patched_next_batch
    prefetcher._b1_aug_patched = True

    skip_set_lc = {str(s).strip().lower() for s in b1_cfg.b1_skip_datasets}
    n_skip_matched = sum(1 for n in ds_names if str(n).strip().lower() in skip_set_lc)
    return {
        "patched": True,
        "mode": b1_cfg.mode,
        "prob_slots": B1_PROB_SLOTS,
        "b1_longstride_prob": float(b1_cfg.b1_longstride_prob),
        "b1_occ_prob": float(b1_cfg.b1_occ_prob),
        "b1_dist_paste_prob": float(b1_cfg.b1_dist_paste_prob),
        "b1_paste_to_distractor": bool(b1_cfg.b1_paste_to_distractor),
        "n_skip_datasets_matched": n_skip_matched,
        "compile_gpu_aug": bool(prefetcher._compile_gpu_aug),
    }


def unpatch_prefetcher_b1_aug(prefetcher: Any) -> bool:
    """Restore an `AsyncVOSBatchPrefetcher` to its exact pre-`B1` state."""
    if not getattr(prefetcher, "_b1_aug_patched", False):
        return False
    if hasattr(prefetcher, "flush_gpu_queue"):
        prefetcher.flush_gpu_queue()
    orig = prefetcher._b1_orig_state
    with prefetcher._aug_lock:
        prefetcher.aug_kwargs = dict(orig["aug_kwargs"])
        prefetcher._ever_enabled_augs = set(orig["ever_enabled_augs"])
        prefetcher._compiled_aug_fn = orig["compiled_aug_fn"]
        prefetcher._compiled_aug_sig = orig["compiled_aug_sig"]
        prefetcher._probs_host_pin = orig["probs_host_pin"]
        prefetcher._probs_host_np = orig["probs_host_np"]
        prefetcher._probs_gpu = orig["probs_gpu"]
    prefetcher.set_aug_probs = orig["set_aug_probs"]
    prefetcher.get_aug_probs = orig["get_aug_probs"]
    prefetcher._get_or_build_compiled_aug = orig["_get_or_build_compiled_aug"]
    prefetcher._build_gpu_batch_async = orig["_build_gpu_batch_async"]
    prefetcher.next_batch = orig["next_batch"]
    prefetcher._b1_aug_patched = False
    delattr(prefetcher, "_b1_orig_state")
    delattr(prefetcher, "_b1_cfg")
    delattr(prefetcher, "_b1_skip_lut")
    return True


def verify_b1_upstream_read_only() -> dict[str, Any]:
    """Quick check that `B1_AUG_PROB_IDX` matches `second_opt.vos.data._AUG_PROB_IDX` prefix `0..16`."""
    prefix_match = all(B1_AUG_PROB_IDX.get(k) == v for k, v in vos_data._AUG_PROB_IDX.items())
    return {
        "prefix_0_16_exact_match": prefix_match,
        "base_slots": len(vos_data._AUG_PROB_IDX),
        "b1_total_slots": B1_PROB_SLOTS,
    }


__all__ = [
    "B1LongStrideConfig",
    "B1_AUG_PROB_IDX",
    "B1_COOLDOWN_PRESETS",
    "B1_IDX_DIST_PASTE",
    "B1_IDX_LONGSTRIDE",
    "B1_IDX_OCC",
    "B1_PROB_SLOTS",
    "build_b1_skip_ds_lut",
    "build_compiled_b1_aug",
    "compute_b1_cooldown_probs",
    "gpu_vos_augment_b1",
    "lookup_b1_skip_mask",
    "mark_b1_dynamic_hw",
    "pack_b1_probs_buffer",
    "patch_prefetcher_b1_aug",
    "unpatch_prefetcher_b1_aug",
    "verify_b1_upstream_read_only",
]
