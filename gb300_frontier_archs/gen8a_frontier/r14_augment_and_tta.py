"""Gen 8B R14 Causal Scale-Jitter + Zoom-Out Mean-Pad, Strictly-Causal H-Flip TTA, & 6500-Step Horizon-Law Helpers.

Implements the exact blueprints from:
  - `b300_400m_scratch/docs/gen8b_r14_scale_jitter_and_tta_spec.md` (`a8378da`)
  - `b300_400m_scratch/docs/gen8b_6500st_horizon_law_spec.md` (`a8378da`)
  - `b300_400m_scratch/docs/gen8b_600s_matrix_plan.md` (`e5c9f6a`)

Zero modifications to `b300_400m_scratch/` — all helpers compose cleanly on top of upstream
`second_opt.vos.{data,metrics,train_vos}` with 0.0 ULP disabled parity, zero D2H syncs in
training augmentation, zero Dynamo recompiles, and zero retroactive mutation of legacy eval keys.
"""

from __future__ import annotations

import math
import queue
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    AsyncVOSBatchPrefetcher,
    DistributedVOSLoader,
    VOSBatch,
    _apply_prompt_morph_jitter,
    _apply_prompt_part_drop,
    gpu_vos_augment as _upstream_gpu_vos_augment,
    unpack_bitmasks_torch,
)

from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    dynamo_compile_count,
    snapshot_dynamic_caches,
)


# ---------------------------------------------------------------------------
# Device-local tensor caches (avoid per-step H2D allocs in gpu_vos_augment_r14)
# ---------------------------------------------------------------------------

_R14_NORM_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
_R14_COORD_CACHE: dict[tuple[torch.device, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_R14_PINGPONG_CACHE: dict[tuple[torch.device, int, bool], torch.Tensor] = {}


# ---------------------------------------------------------------------------
# 1. Gen 8B R14 Causal `scale_jitter=0.25` + `zoom_out_mean_pad` (`§2`)
# ---------------------------------------------------------------------------


def compute_r14_scale_jitter_prob(
    progress: float,
    base_prob: float,
    *,
    aug_cooldown_frac: float = 0.25,
) -> float:
    """Linearly decay `scale_jitter_prob` -> `0.0` during final `aug_cooldown_frac` (`§2.2`)."""
    p_base = float(max(0.0, min(1.0, float(base_prob))))
    if p_base <= 0.0:
        return 0.0
    p = min(1.0, max(0.0, float(progress)))
    if aug_cooldown_frac > 0.0 and p >= (1.0 - float(aug_cooldown_frac)):
        cd_u = min(1.0, max(0.0, (p - (1.0 - float(aug_cooldown_frac))) / max(1e-6, float(aug_cooldown_frac))))
        return float(p_base * (1.0 - cd_u))
    return p_base


def gpu_vos_augment_r14(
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
    frame_photo_drift_prob: float = 0.0,
    frame_blur_prob: float = 0.0,
    min_prompt_pixels: int = 8,
    target_hw: int | None = None,
    generator: torch.Generator | None = None,
    distractor_bool: torch.Tensor | None = None,
    return_distractor: bool = False,
) -> tuple[Any, ...]:
    """Gen 8B R14 GPU VOS augmentation (`gen8b_r14_scale_jitter_and_tta_spec.md` §2.3).

    - When `scale_jitter_prob <= 0.0` AND `not zoom_out_mean_pad`: delegates directly to
      upstream `second_opt.vos.data.gpu_vos_augment` -> guaranteed 0.0 ULP bit-exact parity
      and zero extra RNG draws (`§3` Test #4).
    - When enabled: single fused `affine_grid` + `grid_sample` (`0.00 ms` extra GPU step cost)
      with 4-way mutually exclusive priority cascade (`do_tiny -> do_zoom_in -> do_sj -> do_aff`),
      `is_small_t0` tiny-object zoom-out guard (`area_px < 256 | area_frac < 0.005`),
      causal `t=0` bbox-preserving close-up clamp on `do_sj_zoom_in` & `do_zoom_in`, and
      ghost-reflection-free ImageNet-mean constant border padding (`zoom_out_mean_pad=True`).
    - Strictly branchless with zero CUDA D2H synchronizations.
    """
    if (not training) or (float(scale_jitter_prob) <= 0.0 and not bool(zoom_out_mean_pad)):
        return _upstream_gpu_vos_augment(
            rgb_u8,
            masks_f32,
            valid_bool,
            ignore_bool,
            training=training,
            dtype=dtype,
            hflip_prob=hflip_prob,
            affine_prob=affine_prob,
            scale_range=scale_range,
            max_rotation_deg=max_rotation_deg,
            color_jitter_prob=color_jitter_prob,
            temporal_reverse_prob=temporal_reverse_prob,
            occ_aug_prob=occ_aug_prob,
            occ_aug_v2=occ_aug_v2,
            occ_aug_mode=occ_aug_mode,
            occ_min_frames=occ_min_frames,
            occ_max_frames=occ_max_frames,
            copy_paste_prob=copy_paste_prob,
            hard_distractor_prob=hard_distractor_prob,
            tiny_zoom_prob=tiny_zoom_prob,
            tiny_zoom_scale_range=tiny_zoom_scale_range,
            tiny_zoom_min_area_frac=tiny_zoom_min_area_frac,
            tiny_zoom_in_prob=tiny_zoom_in_prob,
            tiny_zoom_in_scale_range=tiny_zoom_in_scale_range,
            tiny_zoom_in_area_range=tiny_zoom_in_area_range,
            aniso_ar_prob=aniso_ar_prob,
            aniso_ar_range=aniso_ar_range,
            anchor_swap_prob=anchor_swap_prob,
            anchor_swap_monotonic=anchor_swap_monotonic,
            temporal_stride_prob=temporal_stride_prob,
            temporal_stride_v2=temporal_stride_v2,
            frame_photo_drift_prob=frame_photo_drift_prob,
            frame_blur_prob=frame_blur_prob,
            min_prompt_pixels=min_prompt_pixels,
            target_hw=target_hw,
            generator=generator,
            distractor_bool=distractor_bool,
            return_distractor=return_distractor,
        )

    if hard_distractor_prob > 0.0 or frame_photo_drift_prob > 0.0 or frame_blur_prob > 0.0:
        raise ValueError(
            "gpu_vos_augment_r14 targets Gen 8B defaults (hard_distractor_prob=0, "
            "frame_photo_drift_prob=0, frame_blur_prob=0)."
        )

    bsz, t_len, h, w, _ = rgb_u8.shape
    device = rgb_u8.device

    frames = rgb_u8.permute(0, 1, 4, 2, 3).contiguous().to(dtype=torch.float32).mul_(1.0 / 255.0)
    masks = masks_f32.unsqueeze(2)  # (B, T, 1, H, W)
    ignore: torch.Tensor | None = (
        ignore_bool.unsqueeze(2).to(dtype=torch.float32) if ignore_bool is not None else None
    )
    distractor: torch.Tensor | None = (
        distractor_bool.unsqueeze(2).to(dtype=torch.float32) if distractor_bool is not None else None
    )
    valid = valid_bool

    # Pre-augmentation tiny-preserving resize (identical to upstream data.py)
    if target_hw is not None and int(target_hw) > 0:
        th = int(target_hw)
        if th != h or th != w:
            orig_h = h
            frames = F.interpolate(
                frames.reshape(bsz * t_len, 3, h, w),
                size=(th, th),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).reshape(bsz, t_len, 3, th, th)
            m4 = masks.reshape(bsz * t_len, 1, h, w)
            if h % th == 0 and w % th == 0:
                k = h // th
                m_avg = F.avg_pool2d(m4, kernel_size=k, stride=k)
                m_mx = F.max_pool2d(m4, kernel_size=k, stride=k)
            else:
                m_avg = F.interpolate(m4, size=(th, th), mode="area")
                m_mx = F.adaptive_max_pool2d(m4, (th, th))
            keep_avg = m_avg >= 0.25
            lost_target = (m_mx.max(dim=-1, keepdim=True).values.max(dim=-2, keepdim=True).values > 0.5) & (
                keep_avg.sum(dim=(-2, -1), keepdim=True) < 0.5
            )
            masks = (
                torch.where(lost_target, m_mx > 0.5, keep_avg)
                .to(dtype=torch.float32)
                .reshape(bsz, t_len, 1, th, th)
            )
            if ignore is not None:
                i4 = ignore.reshape(bsz * t_len, 1, h, w)
                if h % th == 0 and w % th == 0:
                    k = h // th
                    ignore = (F.max_pool2d(i4, kernel_size=k, stride=k) > 0.5).to(dtype=torch.float32).reshape(
                        bsz, t_len, 1, th, th
                    )
                else:
                    ignore = (F.adaptive_max_pool2d(i4, (th, th)) > 0.5).to(dtype=torch.float32).reshape(
                        bsz, t_len, 1, th, th
                    )
            if distractor is not None:
                d4 = distractor.reshape(bsz * t_len, 1, h, w)
                if h % th == 0 and w % th == 0:
                    k = h // th
                    distractor = (F.max_pool2d(d4, kernel_size=k, stride=k) > 0.5).to(dtype=torch.float32).reshape(
                        bsz, t_len, 1, th, th
                    )
                else:
                    distractor = (F.adaptive_max_pool2d(d4, (th, th)) > 0.5).to(dtype=torch.float32).reshape(
                        bsz, t_len, 1, th, th
                    )
            h, w = th, th
            min_prompt_pixels = max(
                2, int(round(float(min_prompt_pixels) * (float(th) / max(1.0, float(orig_h))) ** 2))
            )

    # 1a. Optional temporal reversal
    if temporal_reverse_prob > 0.0 and t_len > 1:
        do_rev = torch.rand((bsz,), device=device, generator=generator) < temporal_reverse_prob
        last_ok = valid[:, -1] & (masks[:, -1].sum(dim=(1, 2, 3)) >= min_prompt_pixels)
        do_rev = do_rev & last_ok
        m5 = do_rev.view(bsz, 1, 1, 1, 1)
        m2 = do_rev.view(bsz, 1)
        frames = torch.where(m5, frames.flip(dims=(1,)), frames)
        masks = torch.where(m5, masks.flip(dims=(1,)), masks)
        valid = torch.where(m2, valid.flip(dims=(1,)), valid)
        if ignore is not None:
            ignore = torch.where(m5, ignore.flip(dims=(1,)), ignore)
        if distractor is not None:
            distractor = torch.where(m5, distractor.flip(dims=(1,)), distractor)

    # 1b. Optional mid-clip anchor swap
    if anchor_swap_prob > 0.0 and t_len > 2:
        do_swap = torch.rand((bsz,), device=device, generator=generator) < anchor_swap_prob
        per_t_ok = valid & (masks.sum(dim=(2, 3, 4)) >= min_prompt_pixels)
        cand_scores = torch.rand((bsz, t_len), device=device, generator=generator)
        cand_scores[:, 0] = -1.0
        cand_scores = torch.where(per_t_ok, cand_scores, torch.full_like(cand_scores, -1.0))
        best_val, best_idx = cand_scores.max(dim=1)
        do_swap = do_swap & (best_val >= 0.0)
        t_idx = torch.arange(t_len, device=device).view(1, t_len).expand(bsz, t_len)
        swap_idx = best_idx.view(bsz, 1)
        if anchor_swap_monotonic:
            k_roll = torch.where(do_swap, best_idx, torch.zeros_like(best_idx)).view(bsz, 1)
            fwd_perm = (t_idx + k_roll) % t_len
            bwd_perm = (k_roll - t_idx) % t_len
            use_bwd = (torch.rand((bsz, 1), device=device, generator=generator) < 0.5) & do_swap.view(bsz, 1)
            perm = torch.where(use_bwd, bwd_perm, fwd_perm)
        else:
            perm = torch.where(
                do_swap.view(bsz, 1),
                torch.where(
                    t_idx == 0,
                    swap_idx,
                    torch.where(t_idx == swap_idx, torch.zeros_like(t_idx), t_idx),
                ),
                t_idx,
            )
        p5_rgb = perm.view(bsz, t_len, 1, 1, 1).expand(bsz, t_len, 3, h, w)
        p5_m = perm.view(bsz, t_len, 1, 1, 1).expand(bsz, t_len, 1, h, w)
        frames = frames.gather(1, p5_rgb)
        masks = masks.gather(1, p5_m)
        valid = valid.gather(1, perm)
        if ignore is not None:
            ignore = ignore.gather(1, p5_m)
        if distractor is not None:
            distractor = distractor.gather(1, p5_m)

    # 1c. Optional temporal stride
    if temporal_stride_prob > 0.0 and t_len >= 4:
        do_stride = torch.rand((bsz,), device=device, generator=generator) < temporal_stride_prob
        pp_key = (device, t_len, bool(temporal_stride_v2))
        if temporal_stride_v2:
            s2_tbl = _R14_PINGPONG_CACHE.get(pp_key)
            if s2_tbl is None:
                evens = list(range(0, t_len, 2))
                last_odd = t_len - 1 if (t_len - 1) % 2 == 1 else t_len - 2
                odds_desc = list(range(last_odd, 0, -2))
                s2_pingpong = evens + odds_desc
                s2_saw = [0] + [i for i in range(2, t_len, 2)] + [i for i in range(1, t_len, 2)]
                s3_jump = [0]
                for rem in (0, 1, 2):
                    for i in range(rem, t_len, 3):
                        if i not in s3_jump:
                            s3_jump.append(i)
                s2_tbl = torch.tensor([s2_pingpong, s2_saw, s3_jump], dtype=torch.long, device=device)
                _R14_PINGPONG_CACHE[pp_key] = s2_tbl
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
            pp_base = _R14_PINGPONG_CACHE.get(pp_key)
            if pp_base is None:
                evens = list(range(0, t_len, 2))
                last_odd = t_len - 1 if (t_len - 1) % 2 == 1 else t_len - 2
                odds_desc = list(range(last_odd, 0, -2))
                pp_base = torch.tensor(evens + odds_desc, dtype=torch.long, device=device).view(1, t_len)
                _R14_PINGPONG_CACHE[pp_key] = pp_base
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

    # Device-cached ImageNet mean/std (reused for BOTH zoom_out_mean_pad & final normalization)
    norm = _R14_NORM_CACHE.get(device)
    if norm is None:
        mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)
        std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)
        norm = (mean_t, std_t)
        _R14_NORM_CACHE[device] = norm
    mean_rgb, std_rgb = norm

    # 2 & 3. Fused H-Flip + 4-Way Priority Cascade (do_tiny -> do_zoom_in -> do_sj -> do_aff) + Mean-Pad
    if (
        affine_prob > 0.0
        or tiny_zoom_prob > 0.0
        or tiny_zoom_in_prob > 0.0
        or scale_jitter_prob > 0.0
        or aniso_ar_prob > 0.0
    ):
        m0_hw = masks[:, 0, 0]  # (B, H, W) — strictly t=0 conditioned (100% causal!)
        m0_area_px = m0_hw.sum(dim=(-2, -1))  # (B,)
        m0_area_frac = m0_area_px / float(max(1, h * w))  # (B,)
        is_small_t0 = (m0_area_px < 256.0) | (m0_area_frac < 0.005)

        # Base affine (Priority 4 fallback, now tiny-t0 safe: never shrink <0.5% targets below 1.0!)
        if affine_prob > 0.0:
            do_aff = torch.rand((bsz,), device=device, generator=generator) < affine_prob
            s_lo, s_hi = float(scale_range[0]), float(scale_range[1])
            eff_aff_lo = torch.where(
                is_small_t0,
                torch.full((bsz,), max(1.0, s_lo), device=device),
                torch.full((bsz,), s_lo, device=device),
            )
            u_aff = torch.rand((bsz,), device=device, generator=generator)
            scales = eff_aff_lo + u_aff * (max(s_hi, 1.0) - eff_aff_lo).clamp(min=0.0)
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

        # Priority 1: Large-object synthetic zoom-out (tiny_zoom_prob)
        do_tiny = torch.zeros((bsz,), dtype=torch.bool, device=device)
        if tiny_zoom_prob > 0.0:
            m_area_frac = masks.mean(dim=(1, 2, 3, 4))
            do_tiny = (
                torch.rand((bsz,), device=device, generator=generator) < tiny_zoom_prob
            ) & (m_area_frac >= float(tiny_zoom_min_area_frac))
            tz_lo, tz_hi = float(tiny_zoom_scale_range[0]), float(tiny_zoom_scale_range[1])
            tiny_scales = torch.empty((bsz,), device=device).uniform_(tz_lo, tz_hi, generator=generator)
            scales = torch.where(do_tiny, tiny_scales, scales)
            do_aff = do_aff | do_tiny

        # Priority 2: Tiny-object zoom-in (tiny_zoom_in_prob, area <= 2.5%)
        do_zoom_in = torch.zeros((bsz,), dtype=torch.bool, device=device)
        if tiny_zoom_in_prob > 0.0:
            zi_a_lo, zi_a_hi = float(tiny_zoom_in_area_range[0]), float(tiny_zoom_in_area_range[1])
            do_zoom_in = (
                (torch.rand((bsz,), device=device, generator=generator) < float(tiny_zoom_in_prob))
                & (m0_area_frac >= zi_a_lo)
                & (m0_area_frac <= zi_a_hi)
                & (~do_tiny)
            )
            zi_lo, zi_hi = float(tiny_zoom_in_scale_range[0]), float(tiny_zoom_in_scale_range[1])
            zi_scales = torch.empty((bsz,), device=device).uniform_(zi_lo, zi_hi, generator=generator)
            scales = torch.where(do_zoom_in, zi_scales, scales)
            do_aff = do_aff | do_zoom_in

        # Priority 3 (NEW R14): Causal all-size ROI Scale-Jitter (`scale_jitter_prob=0.25`, (0.70, 1.65))
        do_sj = torch.zeros((bsz,), dtype=torch.bool, device=device)
        do_sj_zoom_in = torch.zeros((bsz,), dtype=torch.bool, device=device)
        if scale_jitter_prob > 0.0:
            do_sj = (
                (torch.rand((bsz,), device=device, generator=generator) < float(scale_jitter_prob))
                & (~do_tiny)
                & (~do_zoom_in)
            )
            sj_lo, sj_hi = float(scale_jitter_range[0]), float(scale_jitter_range[1])
            eff_sj_lo = torch.where(
                is_small_t0,
                torch.full((bsz,), max(1.0, sj_lo), device=device),
                torch.full((bsz,), sj_lo, device=device),
            )
            u_sj = torch.rand((bsz,), device=device, generator=generator)
            sj_scales = eff_sj_lo + u_sj * (max(sj_hi, 1.0) - eff_sj_lo).clamp(min=0.0)
            scales = torch.where(do_sj, sj_scales, scales)
            do_sj_zoom_in = do_sj & (sj_scales > 1.0)
            # Zero rotation on causal ROI-Zoom close-ups (matches hyena_attn_128m a0fd570 & spec §2.3)
            angles_rad = torch.where(do_sj_zoom_in, torch.zeros_like(angles_rad), angles_rad)
            do_aff = do_aff | do_sj

        if aniso_ar_prob > 0.0:
            do_ar = torch.rand((bsz,), device=device, generator=generator) < float(aniso_ar_prob)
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

        # Target-centered t=0 bbox-preserving translation for BOTH do_zoom_in & do_sj_zoom_in
        do_target_center = do_zoom_in | do_sj_zoom_in
        if tiny_zoom_in_prob > 0.0 or scale_jitter_prob > 0.0:
            coord_key = (device, h, w)
            coords = _R14_COORD_CACHE.get(coord_key)
            if coords is None:
                coords = (
                    torch.arange(h, device=device, dtype=torch.float32).view(1, 1, h),
                    torch.arange(w, device=device, dtype=torch.float32).view(1, 1, w),
                )
                _R14_COORD_CACHE[coord_key] = coords
            ys_zi, xs_zi = coords
            m0_mass = m0_area_px.clamp(min=1.0)
            cy_px = (m0_hw.sum(dim=-1) * ys_zi.view(1, h)).sum(dim=-1) / m0_mass
            cx_px = (m0_hw.sum(dim=-2) * xs_zi.view(1, w)).sum(dim=-1) / m0_mass
            cx_n = (cx_px + 0.5) * (2.0 / float(w)) - 1.0
            cy_n = (cy_px + 0.5) * (2.0 / float(h)) - 1.0

            row_has = m0_hw.max(dim=-1).values > 0.5
            col_has = m0_hw.max(dim=-2).values > 0.5
            y_min_n = (
                torch.where(row_has, ys_zi.view(1, h), torch.full((1, h), float(h - 1), device=device))
                .min(dim=-1)
                .values
                + 0.5
            ) * (2.0 / float(h)) - 1.0
            y_max_n = (
                torch.where(row_has, ys_zi.view(1, h), torch.zeros((1, h), device=device))
                .max(dim=-1)
                .values
                + 0.5
            ) * (2.0 / float(h)) - 1.0
            x_min_n = (
                torch.where(col_has, xs_zi.view(1, w), torch.full((1, w), float(w - 1), device=device))
                .min(dim=-1)
                .values
                + 0.5
            ) * (2.0 / float(w)) - 1.0
            x_max_n = (
                torch.where(col_has, xs_zi.view(1, w), torch.zeros((1, w), device=device))
                .max(dim=-1)
                .values
                + 0.5
            ) * (2.0 / float(w)) - 1.0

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

        eye_c = torch.ones((bsz,), device=device)
        eye_z = torch.zeros((bsz,), device=device)
        cos_ax = torch.where(do_aff, cos_ax, eye_c)
        sin_ax = torch.where(do_aff, sin_ax, eye_z)
        sin_ay = torch.where(do_aff, sin_ay, eye_z)
        cos_ay = torch.where(do_aff, cos_ay, eye_c)
        tx = torch.where(do_aff, tx, eye_z)
        ty = torch.where(do_aff, ty, eye_z)

        if hflip_prob > 0.0:
            do_flip = torch.rand((bsz,), device=device, generator=generator) < hflip_prob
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

        grid_base = F.affine_grid(theta, size=(bsz, 1, h, w), align_corners=False)  # (B, H, W, 2)
        m0_warped = F.grid_sample(
            masks[:, 0], grid_base, mode="nearest", padding_mode="zeros", align_corners=False
        )
        keep_warp = (do_aff | do_flip) & (m0_warped.sum(dim=(1, 2, 3)) >= min_prompt_pixels)
        grid_bt = grid_base.unsqueeze(1).expand(bsz, t_len, h, w, 2).reshape(bsz * t_len, h, w, 2)

        # Ghost-reflection-free zoom-out padding: border prevents 1px black bilinear rim inside valid FOV;
        # torch.where(oob, mean_rgb, f_warped) sets EVERY out-of-bounds pixel to exact IMAGENET_MEAN!
        pad_mode_rgb = "border" if zoom_out_mean_pad else "reflection"
        f_warped = F.grid_sample(
            frames.reshape(bsz * t_len, 3, h, w),
            grid_bt,
            mode="bilinear",
            padding_mode=pad_mode_rgb,
            align_corners=False,
        ).reshape(bsz, t_len, 3, h, w)
        oob: torch.Tensor | None = None
        if zoom_out_mean_pad:
            oob = ((grid_base[..., 0].abs() > 1.0) | (grid_base[..., 1].abs() > 1.0)).view(bsz, 1, 1, h, w)
            f_warped = torch.where(oob, mean_rgb, f_warped)

        m_warped = F.grid_sample(
            masks.reshape(bsz * t_len, 1, h, w),
            grid_bt,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        ).reshape(bsz, t_len, 1, h, w)
        k5 = keep_warp.view(bsz, 1, 1, 1, 1)
        frames = torch.where(k5, f_warped, frames)
        masks = torch.where(k5, m_warped, masks)
        if ignore is not None:
            i_warped = F.grid_sample(
                ignore.reshape(bsz * t_len, 1, h, w),
                grid_bt,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(bsz, t_len, 1, h, w)
            if oob is not None:
                i_warped = torch.maximum(i_warped, oob.to(dtype=torch.float32))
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
        do_flip = torch.rand((bsz,), device=device, generator=generator) < hflip_prob
        m5 = do_flip.view(bsz, 1, 1, 1, 1)
        frames = torch.where(m5, frames.flip(dims=(-1,)), frames)
        masks = torch.where(m5, masks.flip(dims=(-1,)), masks)
        if ignore is not None:
            ignore = torch.where(m5, ignore.flip(dims=(-1,)), ignore)
        if distractor is not None:
            distractor = torch.where(m5, distractor.flip(dims=(-1,)), distractor)

    # 4. Same-batch dynamic copy-paste distractors (t=0 strictly untouched)
    if copy_paste_prob > 0.0 and bsz > 1:
        do_cp = torch.rand((bsz,), device=device, generator=generator) < copy_paste_prob
        donor_f = torch.roll(frames, shifts=-1, dims=0)
        donor_m = torch.roll(masks, shifts=-1, dims=0)
        s_cp = torch.empty((bsz,), device=device).uniform_(0.75, 1.15, generator=generator)
        inv_s_cp = 1.0 / s_cp
        tx_cp = torch.empty((bsz,), device=device).uniform_(-0.45, 0.45, generator=generator)
        ty_cp = torch.empty((bsz,), device=device).uniform_(-0.45, 0.45, generator=generator)
        z_cp = torch.zeros((bsz,), device=device)
        theta_cp = torch.stack(
            [
                torch.stack([inv_s_cp, z_cp, tx_cp], dim=-1),
                torch.stack([z_cp, inv_s_cp, ty_cp], dim=-1),
            ],
            dim=1,
        )
        grid_cp = F.affine_grid(theta_cp, size=(bsz, 1, h, w), align_corners=False)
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
        t0_guard = F.max_pool2d(masks[:, 0], kernel_size=3, stride=1, padding=1).unsqueeze(1)
        d_m_t0 = d_m[:, :1] * (1.0 - t0_guard)
        d_m_clean = torch.cat([d_m_t0, d_m[:, 1:]], dim=1) if t_len > 1 else d_m_t0
        alpha = F.avg_pool2d(
            d_m_clean.reshape(bsz * t_len, 1, h, w), kernel_size=3, stride=1, padding=1
        ).reshape(bsz, t_len, 1, h, w)
        f_cp = frames * (1.0 - alpha) + d_f * alpha
        m_cp = torch.cat([masks[:, :1], masks[:, 1:] * (1.0 - d_m_clean[:, 1:])], dim=1) if t_len > 1 else masks
        cp5 = do_cp.view(bsz, 1, 1, 1, 1)
        frames = torch.where(cp5, f_cp, frames)
        masks = torch.where(cp5, m_cp, masks)
        if ignore is not None:
            ignore = torch.where(cp5, ignore * (1.0 - d_m_clean), ignore)
        if distractor is not None:
            distractor = torch.where(cp5, distractor * (1.0 - d_m_clean), distractor)

    # 5. Synthetic occlusion & reappearance (identical to upstream data.py)
    use_occ_v2 = bool(occ_aug_v2) or (
        occ_aug_mode is not None and str(occ_aug_mode).strip().lower() in ("v2", "v2_3way", "3way")
    )
    if occ_aug_prob > 0.0 and t_len > 1:
        do_occ_clip = torch.rand((bsz,), device=device, generator=generator) < occ_aug_prob
        k_lo = max(1, min(int(occ_min_frames), t_len - 1))
        k_hi = max(k_lo, min(int(occ_max_frames), t_len - 1))
        k_run = torch.randint(k_lo, k_hi + 1, (bsz, 1), device=device, generator=generator)
        max_start = (t_len - k_run).clamp(min=1)
        u_start = torch.rand((bsz, 1), device=device, generator=generator)
        t_start = 1 + (u_start * max_start.to(torch.float32)).floor().to(torch.long)
        t_grid = torch.arange(t_len, device=device).view(1, t_len)
        occ_frame_mask = (
            do_occ_clip.view(bsz, 1)
            & (t_grid >= t_start)
            & (t_grid < (t_start + k_run))
            & (t_grid >= 1)
        )
        m_hw = masks[:, :, 0]
        row_has = m_hw.max(dim=-1).values > 0.5
        col_has = m_hw.max(dim=-2).values > 0.5
        coord_key = (device, h, w)
        coords = _R14_COORD_CACHE.get(coord_key)
        if coords is None:
            coords = (
                torch.arange(h, device=device, dtype=torch.float32).view(1, 1, h),
                torch.arange(w, device=device, dtype=torch.float32).view(1, 1, w),
            )
            _R14_COORD_CACHE[coord_key] = coords
        ys, xs = coords
        y_min = torch.where(row_has, ys, torch.full_like(ys, float(h))).min(dim=-1).values
        y_max = torch.where(row_has, ys, torch.full_like(ys, -1.0)).max(dim=-1).values
        x_min = torch.where(col_has, xs, torch.full_like(xs, float(w))).min(dim=-1).values
        x_max = torch.where(col_has, xs, torch.full_like(xs, -1.0)).max(dim=-1).values

        bh = (y_max - y_min + 1.0).clamp(min=16.0)
        bw = (x_max - x_min + 1.0).clamp(min=16.0)
        m_top = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bh + 6.0
        m_bot = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bh + 6.0
        m_lft = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bw + 6.0
        m_rgt = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bw + 6.0
        y0 = (y_min - m_top).clamp(0.0, float(h - 1))
        y1 = (y_max + m_bot).clamp(0.0, float(h - 1))
        x0 = (x_min - m_lft).clamp(0.0, float(w - 1))
        x1 = (x_max + m_rgt).clamp(0.0, float(w - 1))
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
        donor_rgb = torch.roll(frames, shifts=-1, dims=0).flip(dims=(-2, -1)) if bsz > 1 else frames.flip(dims=(-2, -1))
        occ5 = occ_frame_mask.view(bsz, t_len, 1, 1, 1)

        if not use_occ_v2:
            f_occ = frames * (1.0 - alpha_occ) + donor_rgb * alpha_occ
            frames = torch.where(occ5, f_occ, frames)
            masks = torch.where(occ5, torch.zeros_like(masks), masks)
            if ignore is not None:
                ignore = torch.where(occ5, torch.zeros_like(ignore), ignore)
            if distractor is not None:
                distractor = torch.where(occ5, torch.zeros_like(distractor), distractor)
        else:
            u_mode = torch.rand((bsz,), device=device, generator=generator)
            is_m1 = (u_mode < 0.50).view(bsz, 1, 1, 1, 1)
            is_m2 = ((u_mode >= 0.50) & (u_mode < 0.75)).view(bsz, 1, 1, 1, 1)
            if bsz > 1:
                d_raw_f = torch.roll(frames, shifts=-1, dims=0)
                d_raw_m = torch.roll(masks, shifts=-1, dims=0)
            else:
                d_raw_f = frames.flip(dims=(-2, -1))
                d_raw_m = masks.flip(dims=(-2, -1))
            d_eff_f = d_raw_f
            d_eff_m = torch.where((d_raw_m.sum(dim=(2, 3, 4), keepdim=True) >= 16.0), d_raw_m, patch_mask)

            cy_t = 0.5 * (y_min + y_max)
            cx_t = 0.5 * (x_min + x_max)
            nx_t = (cx_t / float(max(1, w - 1))) * 2.0 - 1.0
            ny_t = (cy_t / float(max(1, h - 1))) * 2.0 - 1.0

            dm_hw = d_eff_m[:, :, 0]
            d_row = dm_hw.max(dim=-1).values > 0.5
            d_col = dm_hw.max(dim=-2).values > 0.5
            dy_min = torch.where(d_row, ys, torch.full_like(ys, float(h))).min(dim=-1).values
            dy_max = torch.where(d_row, ys, torch.full_like(ys, -1.0)).max(dim=-1).values
            dx_min = torch.where(d_col, xs, torch.full_like(xs, float(w))).min(dim=-1).values
            dx_max = torch.where(d_col, xs, torch.full_like(xs, -1.0)).max(dim=-1).values
            dbh = (dy_max - dy_min + 1.0).clamp(min=16.0)
            dbw = (dx_max - dx_min + 1.0).clamp(min=16.0)
            d_valid_c = (dy_max >= dy_min) & (dx_max >= dx_min)
            nx_d = torch.where(d_valid_c, ((0.5 * (dx_min + dx_max)) / float(max(1, w - 1))) * 2.0 - 1.0, torch.zeros_like(nx_t))
            ny_d = torch.where(d_valid_c, ((0.5 * (dy_min + dy_max)) / float(max(1, h - 1))) * 2.0 - 1.0, torch.zeros_like(ny_t))
            scale_mult = torch.empty((bsz, 1), device=device).uniform_(1.05, 1.45, generator=generator)
            s_m1 = (torch.maximum(bh / dbh, bw / dbw) * scale_mult).clamp(0.45, 2.2)
            inv_s_m1 = 1.0 / s_m1

            t_mid = t_start.to(torch.float32) + 0.5 * (k_run.to(torch.float32) - 1.0)
            sw_denom = (0.5 * k_run.to(torch.float32)).clamp(min=1.0)
            sw_prog = ((t_grid.to(torch.float32) - t_mid) / sw_denom).clamp(-1.0, 1.0)
            ang_sw = torch.empty((bsz, 1), device=device).uniform_(0.0, 2.0 * math.pi, generator=generator)
            max_side_n = torch.maximum(bh / float(h), bw / float(w)) * 2.0
            des_x = nx_t + torch.cos(ang_sw) * sw_prog * 0.55 * max_side_n
            des_y = ny_t + torch.sin(ang_sw) * sw_prog * 0.55 * max_side_n

            tx_m1 = (nx_d - inv_s_m1 * des_x).reshape(bsz * t_len)
            ty_m1 = (ny_d - inv_s_m1 * des_y).reshape(bsz * t_len)
            sc_m1 = inv_s_m1.reshape(bsz * t_len)
            z_m1 = torch.zeros((bsz * t_len,), device=device)
            theta_m1 = torch.stack(
                [torch.stack([sc_m1, z_m1, tx_m1], dim=-1), torch.stack([z_m1, sc_m1, ty_m1], dim=-1)],
                dim=1,
            )
            grid_m1 = F.affine_grid(theta_m1, size=(bsz * t_len, 1, h, w), align_corners=False)
            df_m1 = F.grid_sample(
                d_eff_f.reshape(bsz * t_len, 3, h, w), grid_m1, mode="bilinear", padding_mode="zeros", align_corners=False
            ).reshape(bsz, t_len, 3, h, w)
            dm_m1 = F.grid_sample(
                d_eff_m.reshape(bsz * t_len, 1, h, w), grid_m1, mode="nearest", padding_mode="zeros", align_corners=False
            ).reshape(bsz, t_len, 1, h, w)
            alpha_m1 = F.avg_pool2d(
                dm_m1.reshape(bsz * t_len, 1, h, w), kernel_size=3, stride=1, padding=1
            ).reshape(bsz, t_len, 1, h, w)
            f_m1 = frames * (1.0 - alpha_m1) + df_m1 * alpha_m1
            m_m1 = masks * (1.0 - dm_m1)

            is_pan = (torch.rand((bsz,), device=device, generator=generator) < 0.5).view(bsz, 1, 1, 1, 1)
            f_cut = d_raw_f
            m_cut = torch.zeros_like(masks)
            pan_mx = torch.empty((bsz, 1), device=device).uniform_(0.65, 0.95, generator=generator)
            pan_my = torch.empty((bsz, 1), device=device).uniform_(0.65, 0.95, generator=generator)
            pan_tx = torch.where(nx_t >= 0.0, -pan_mx, pan_mx).reshape(bsz * t_len)
            pan_ty = torch.where(ny_t >= 0.0, -pan_my, pan_my).reshape(bsz * t_len)
            one_bt = torch.ones((bsz * t_len,), device=device)
            theta_pan = torch.stack(
                [torch.stack([one_bt, z_m1, pan_tx], dim=-1), torch.stack([z_m1, one_bt, pan_ty], dim=-1)],
                dim=1,
            )
            grid_pan = F.affine_grid(theta_pan, size=(bsz * t_len, 1, h, w), align_corners=False)
            f_pan = F.grid_sample(
                frames.reshape(bsz * t_len, 3, h, w),
                grid_pan,
                mode="bilinear",
                padding_mode=("border" if zoom_out_mean_pad else "reflection"),
                align_corners=False,
            ).reshape(bsz, t_len, 3, h, w)
            m_pan = F.grid_sample(
                masks.reshape(bsz * t_len, 1, h, w), grid_pan, mode="nearest", padding_mode="zeros", align_corners=False
            ).reshape(bsz, t_len, 1, h, w)
            f_m2 = torch.where(is_pan, f_pan, f_cut)
            m_m2 = torch.where(is_pan, m_pan, m_cut)

            use_same_bg = (torch.rand((bsz,), device=device, generator=generator) < 0.5).view(bsz, 1, 1, 1, 1)
            same_bg = frames.roll(shifts=(max(1, h // 3), max(1, w // 3)), dims=(-2, -1))
            patch_src = torch.where(use_same_bg, same_bg, donor_rgb)
            f_m3 = frames * (1.0 - alpha_occ) + patch_src * alpha_occ
            m_m3 = torch.zeros_like(masks)

            f_occ_v2 = torch.where(is_m1, f_m1, torch.where(is_m2, f_m2, f_m3))
            m_occ_v2 = torch.where(is_m1, m_m1, torch.where(is_m2, m_m2, m_m3))
            frames = torch.where(occ5, f_occ_v2, frames)
            masks = torch.where(occ5, m_occ_v2, masks)
            if ignore is not None:
                ign_m1 = ignore * (1.0 - dm_m1)
                ign_pan = F.grid_sample(
                    ignore.reshape(bsz * t_len, 1, h, w), grid_pan, mode="nearest", padding_mode="zeros", align_corners=False
                ).reshape(bsz, t_len, 1, h, w)
                ign_m2 = torch.where(is_pan, ign_pan, torch.zeros_like(ignore))
                ign_v2 = torch.where(is_m1, ign_m1, torch.where(is_m2, ign_m2, torch.zeros_like(ignore)))
                ignore = torch.where(occ5, ign_v2, ignore)
            if distractor is not None:
                dist_m1 = distractor * (1.0 - dm_m1)
                dist_pan = F.grid_sample(
                    distractor.reshape(bsz * t_len, 1, h, w), grid_pan, mode="nearest", padding_mode="zeros", align_corners=False
                ).reshape(bsz, t_len, 1, h, w)
                dist_m2 = torch.where(is_pan, dist_pan, torch.zeros_like(distractor))
                dist_v2 = torch.where(is_m1, dist_m1, torch.where(is_m2, dist_m2, torch.zeros_like(distractor)))
                distractor = torch.where(occ5, dist_v2, distractor)

    # 6. RGB-only photometric color jitter
    if color_jitter_prob > 0.0:
        do_cj = torch.rand((bsz,), device=device, generator=generator) < color_jitter_prob
        bri = torch.empty((bsz, 1, 1, 1, 1), device=device).uniform_(0.80, 1.20, generator=generator)
        con = torch.empty((bsz, 1, 1, 1, 1), device=device).uniform_(0.80, 1.20, generator=generator)
        sat = torch.empty((bsz, 1, 1, 1, 1), device=device).uniform_(0.75, 1.25, generator=generator)
        drift = torch.empty((bsz, t_len, 1, 1, 1), device=device).uniform_(0.95, 1.05, generator=generator)
        cj_f = frames * bri * drift
        mean_f = cj_f.mean(dim=(-2, -1), keepdim=True)
        cj_f = (cj_f - mean_f) * con + mean_f
        gray = 0.2989 * cj_f[:, :, 0:1] + 0.5870 * cj_f[:, :, 1:2] + 0.1140 * cj_f[:, :, 2:3]
        cj_f = ((cj_f - gray) * sat + gray).clamp_(0.0, 1.0)
        frames = torch.where(do_cj.view(bsz, 1, 1, 1, 1), cj_f, frames)

    # ImageNet normalization & target dtype cast
    frames = ((frames - mean_rgb) / std_rgb).to(dtype=dtype)
    ignore_out = (ignore > 0.5) if ignore is not None else None
    if return_distractor:
        distractor_out = (distractor > 0.5) if distractor is not None else None
        return frames, masks, valid, ignore_out, distractor_out
    return frames, masks, valid, ignore_out


class R14VOSBatchPrefetcher(AsyncVOSBatchPrefetcher):
    """`AsyncVOSBatchPrefetcher` subclass adding Gen 8B R14 `scale_jitter` + `zoom_out_mean_pad`."""

    def __init__(
        self,
        loader: DistributedVOSLoader,
        device: torch.device | str,
        *,
        scale_jitter_prob: float = 0.0,
        scale_jitter_range: tuple[float, float] = (0.70, 1.65),
        zoom_out_mean_pad: bool = False,
        **kwargs: Any,
    ) -> None:
        aug_kw = dict(kwargs.pop("aug_kwargs", None) or {})
        aug_kw["scale_jitter_prob"] = float(max(0.0, min(1.0, float(scale_jitter_prob))))
        aug_kw["scale_jitter_range"] = (float(scale_jitter_range[0]), float(scale_jitter_range[1]))
        aug_kw["zoom_out_mean_pad"] = bool(zoom_out_mean_pad)
        super().__init__(loader, device, aug_kwargs=aug_kw, **kwargs)

    def set_aug_probs(
        self,
        occ_aug_prob: float | None = None,
        copy_paste_prob: float | None = None,
        tiny_zoom_prob: float | None = None,
        anchor_swap_prob: float | None = None,
        temporal_stride_prob: float | None = None,
        prompt_jitter_prob: float | None = None,
        *,
        scale_jitter_prob: float | None = None,
        scale_jitter_range: tuple[float, float] | None = None,
        zoom_out_mean_pad: bool | None = None,
        **kwargs: Any,
    ) -> None:
        super().set_aug_probs(
            occ_aug_prob=occ_aug_prob,
            copy_paste_prob=copy_paste_prob,
            tiny_zoom_prob=tiny_zoom_prob,
            anchor_swap_prob=anchor_swap_prob,
            temporal_stride_prob=temporal_stride_prob,
            prompt_jitter_prob=prompt_jitter_prob,
            **kwargs,
        )
        with self._aug_lock:
            if scale_jitter_prob is not None:
                self.aug_kwargs["scale_jitter_prob"] = float(max(0.0, min(1.0, float(scale_jitter_prob))))
            if scale_jitter_range is not None:
                self.aug_kwargs["scale_jitter_range"] = (
                    float(scale_jitter_range[0]),
                    float(scale_jitter_range[1]),
                )
            if zoom_out_mean_pad is not None:
                self.aug_kwargs["zoom_out_mean_pad"] = bool(zoom_out_mean_pad)

    def get_aug_probs(self) -> dict[str, float]:
        snap = super().get_aug_probs()
        with self._aug_lock:
            snap["scale_jitter_prob"] = float(self.aug_kwargs.get("scale_jitter_prob", 0.0))
            snap["zoom_out_mean_pad"] = float(1.0 if self.aug_kwargs.get("zoom_out_mean_pad", False) else 0.0)
        return snap

    def _build_gpu_batch_async(self, *, block: bool = True) -> tuple[VOSBatch, torch.cuda.Event] | None:
        assert self._copy_stream is not None
        if block:
            item = self._ready_q.get()
        else:
            try:
                item = self._ready_q.get_nowait()
            except queue.Empty:
                return None
        if isinstance(item, BaseException):
            raise item
        assert isinstance(item, int)
        slot = self._slots[item]
        w = self.loader.dataset.width
        has_ignore = bool(slot.has_ignore)
        has_distractor = bool(slot.has_distractor and slot.distractor_p is not None)
        aug_kw, pj_prob, pj_rad, ppd_prob, target_hw = self._snapshot_aug_state()[:5]

        with torch.cuda.stream(self._copy_stream):
            rgb_g = slot.rgb.to(self.device, non_blocking=True)
            masks_p_g = slot.masks_p.to(self.device, non_blocking=True)
            valid_g = slot.valid.to(self.device, non_blocking=True) > 0
            ignore_p_g = slot.ignore_p.to(self.device, non_blocking=True) if has_ignore else None
            distractor_p_g = (
                slot.distractor_p.to(self.device, non_blocking=True)
                if (has_distractor and slot.distractor_p is not None)
                else None
            )
            weights_g = slot.weights.to(self.device, non_blocking=True)
            ds_ids_g = slot.ds_ids.to(self.device, non_blocking=True)
            copy_ev = self._copy_stream.record_event()
            slot.copy_done_event = copy_ev
            self._free_q.put(item)

            masks_f32 = unpack_bitmasks_torch(masks_p_g, width=w)
            ignore_bool = unpack_bitmasks_torch(ignore_p_g, width=w) > 0.5 if ignore_p_g is not None else None
            distractor_bool = (
                unpack_bitmasks_torch(distractor_p_g, width=w) > 0.5 if distractor_p_g is not None else None
            )
            frames, masks_out, valid_out, ignore_out, distractor_out = gpu_vos_augment_r14(
                rgb_g,
                masks_f32,
                valid_g,
                ignore_bool,
                training=self.training and self.augment,
                dtype=self.dtype,
                target_hw=target_hw,
                distractor_bool=distractor_bool,
                return_distractor=True,
                **aug_kw,
            )
            prompt_mask = masks_out[:, 0]
            if self.training and self.augment:
                if pj_prob > 0.0:
                    prompt_mask = _apply_prompt_morph_jitter(prompt_mask, prob=pj_prob, max_radius=pj_rad)
                if ppd_prob > 0.0:
                    prompt_mask = _apply_prompt_part_drop(prompt_mask, prob=ppd_prob)
            present_out = (masks_out.sum(dim=(2, 3, 4)) > 0.5) & valid_out
            ready_ev = self._copy_stream.record_event()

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


# ---------------------------------------------------------------------------
# 2. Strictly-Causal Training-Free `--eval-tta-hflip` (`§1.1 - §1.3`)
# ---------------------------------------------------------------------------


def combine_binary_hflip_tta(
    logits_orig: torch.Tensor,
    logits_flip_raw: torch.Tensor,
    *,
    spatial_unflip: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Probability-space H-Flip TTA converted back to exact FP32 log-odds (`§1.1`).

    Computes `p_avg = 0.5 * (sigmoid(z_orig) + sigmoid(unflip(z_flip_raw)))` and returns
    `logit(clamp(p_avg, eps, 1 - eps))`. Strictly bounded against single-pass outlier logits
    and exact under `sigmoid(z_tta) == p_avg` for all downstream threshold / Knee-HMM /
    SAM2Long-v2 / ROI-Zoom-v2 consumers.
    """
    z1 = logits_orig.float()
    z2 = torch.flip(logits_flip_raw, dims=(-1,)).float() if spatial_unflip else logits_flip_raw.float()
    p_avg = 0.5 * (torch.sigmoid(z1) + torch.sigmoid(z2))
    p_clamped = p_avg.clamp(min=float(eps), max=1.0 - float(eps))
    return torch.log(p_clamped) - torch.log1p(-p_clamped)


@torch.inference_mode()
def eval_model_forward_tta(
    eval_model: nn.Module,
    frames: torch.Tensor,
    prompt: torch.Tensor,
    amp_ctx_factory: Callable[[], Any],
    *,
    tta_hflip: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    """Run `eval_model` forward optionally with probability-space H-Flip TTA (`§1.2`).

    Returns `(mask_logits_eff, occ_logits_eff, mask_logits_orig, occ_logits_orig)`.
    When `tta_hflip=False`, executes strictly 1 forward with 0 extra ops/allocs.
    """
    with amp_ctx_factory():
        out1 = eval_model(frames, prompt, return_aux=False)
    z1 = out1["mask_logits"]
    o1 = out1.get("occ_logits")
    if not tta_hflip:
        return z1, o1, z1, o1

    frames_f = torch.flip(frames, dims=(-1,)).contiguous()
    prompt_f = torch.flip(prompt, dims=(-1,)).contiguous()
    with amp_ctx_factory():
        out2 = eval_model(frames_f, prompt_f, return_aux=False)
    z2 = out2["mask_logits"]
    o2 = out2.get("occ_logits")
    del frames_f, prompt_f, out1, out2

    z_tta = combine_binary_hflip_tta(z1, z2, spatial_unflip=True).to(dtype=z1.dtype)
    o_tta = (
        combine_binary_hflip_tta(o1, o2, spatial_unflip=False).to(dtype=o1.dtype)
        if (o1 is not None and o2 is not None)
        else o1
    )
    return z_tta, o_tta, z1, o1


class HFlipTTAModelWrapper(nn.Module):
    """Lightweight strictly-causal H-Flip TTA wrapper composable into `SAM2Long-v2` & `ROI-Zoom-v2` (`§1.2`).

    Because `F.interpolate(..., mode='bilinear', align_corners=False)` is flip-equivariant to `<1e-7`,
    wrapping `eval_model` inside `_eval_sam2long_batch` & `_eval_roi_zoom_batch` requires ZERO
    bounding-box coordinate transformation and preserves strict causality on Chunk 1 & Chunk 2!
    """

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(
        self,
        frames: torch.Tensor,
        prompt: torch.Tensor,
        *,
        return_aux: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        out1 = self.inner(frames, prompt, return_aux=return_aux, **kwargs)
        z1 = out1["mask_logits"]
        o1 = out1.get("occ_logits")
        frames_f = torch.flip(frames, dims=(-1,)).contiguous()
        prompt_f = torch.flip(prompt, dims=(-1,)).contiguous()
        out2 = self.inner(frames_f, prompt_f, return_aux=False, **kwargs)
        z2 = out2["mask_logits"]
        o2 = out2.get("occ_logits")
        res: dict[str, Any] = {
            "mask_logits": combine_binary_hflip_tta(z1, z2, spatial_unflip=True).to(dtype=z1.dtype),
        }
        if o1 is not None and o2 is not None:
            res["occ_logits"] = combine_binary_hflip_tta(o1, o2, spatial_unflip=False).to(dtype=o1.dtype)
        elif o1 is not None:
            res["occ_logits"] = o1
        return res


def compute_custom_domain_aggregates(
    per_dataset: Mapping[str, Mapping[str, Any]],
    *,
    dataset_clip_counts: Mapping[str, int] | None = None,
) -> dict[str, float]:
    """Compute `macro_all`, `m24_no_aot_fred`, and `m23_multiclip` (`n_clips >= 2`) cleanly (`#770` §4.4)."""
    vals_all: list[float] = []
    vals_m24: list[float] = []
    vals_m23: list[float] = []
    for ds_name, rec in per_dataset.items():
        jf = float(rec.get("JF", 0.0))
        vals_all.append(jf)
        if ds_name not in ("aot", "fred"):
            vals_m24.append(jf)
        n_c = (
            int(dataset_clip_counts.get(ds_name, rec.get("n_clips", rec.get("clips", 2))))
            if dataset_clip_counts
            else int(rec.get("n_clips", rec.get("clips", 2)))
        )
        if n_c >= 2:
            vals_m23.append(jf)
    return {
        "macro_jf": round(sum(vals_all) / max(1, len(vals_all)), 6),
        "m24_no_aot_fred_jf": round(sum(vals_m24) / max(1, len(vals_m24)), 6),
        "m23_multiclip_jf": round(sum(vals_m23) / max(1, len(vals_m23)), 6),
        "n_domains_all": len(vals_all),
        "n_domains_m24": len(vals_m24),
        "n_domains_m23": len(vals_m23),
    }


def _best_gamma_summary(
    acc_map: Mapping[float, Any],
) -> tuple[float | None, dict[str, Any]]:
    best_g: float | None = None
    best_sum: dict[str, Any] = {}
    best_jf = -1.0
    for g_val, acc in acc_map.items():
        s = acc.summarize()
        jf = float(s.get("J_and_F", 0.0))
        if jf > best_jf:
            best_jf = jf
            best_g = float(g_val)
            best_sum = s
    return best_g, best_sum


def _run_composed_s2l_rz_on_batch(
    eval_model_step: nn.Module,
    frames: torch.Tensor,
    prompt: torch.Tensor,
    base_mask_logits: torch.Tensor,
    base_occ_logits: torch.Tensor | None,
    amp_ctx_factory: Callable[[], Any],
    *,
    roi_zoom_mode: str,
    roi_zoom_area_thresh: float,
    composed_rz_ultra_thresh: float,
    composed_s2l_min_area: float,
    rz_c1_cache: dict[tuple[int, tuple[int, int, int, int]], tuple[torch.Tensor, torch.Tensor | None]],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Execute exact upstream Composed `SAM2Long-v2 -> 3-Tier ROI-Zoom-v2` on one batch (`train_vos.py:2749-2783`)."""
    from second_opt.vos.train_vos import _eval_roi_zoom_batch, _eval_sam2long_batch

    s2l_out = _eval_sam2long_batch(
        eval_model_step, frames, base_mask_logits, base_occ_logits, amp_ctx_factory, return_occ=True
    )
    assert isinstance(s2l_out, tuple)
    s2l_logits, s2l_occ = s2l_out

    p0_comp = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
    p0_area_comp = (p0_comp[:, 0] > 0.5).sum(dim=(-2, -1)).float()
    use_s2l_b = p0_area_comp >= float(composed_s2l_min_area)
    comp_base_logits = torch.where(use_s2l_b.view(-1, 1, 1, 1, 1), s2l_logits, base_mask_logits)
    if base_occ_logits is not None and s2l_occ is not None:
        use_s2l_occ = use_s2l_b.view(-1, *([1] * (base_occ_logits.ndim - 1)))
        comp_base_occ = torch.where(use_s2l_occ, s2l_occ, base_occ_logits)
    else:
        comp_base_occ = s2l_occ if s2l_occ is not None else base_occ_logits

    comp_out = _eval_roi_zoom_batch(
        eval_model_step,
        frames,
        prompt,
        comp_base_logits,
        comp_base_occ,
        amp_ctx_factory,
        mode=str(roi_zoom_mode),
        area_thresh=float(roi_zoom_area_thresh),
        ultra_area_thresh=float(composed_rz_ultra_thresh),
        return_occ=True,
        use_v2_tiers=True,
        use_v2_chunk2_anchor=True,
        c1_cache=rz_c1_cache,
    )
    assert isinstance(comp_out, tuple)
    comp_logits, comp_occ = comp_out
    return comp_logits, (comp_occ if comp_occ is not None else comp_base_occ)


@torch.inference_mode()
def evaluate_composed_and_tta_batches(
    raw_model: nn.Module,
    val_loader: Any,
    *,
    dataset_names: list[str],
    dataset_clip_counts: Mapping[str, int] | None = None,
    device: torch.device,
    amp_dtype: torch.dtype | None = torch.bfloat16,
    threshold: float = 0.5,
    hmm_bayes_stay: float = 0.80,
    hmm_bayes_stay_vis: float = 0.85,
    hmm_bayes_stay_abs: float = 0.72,
    hmm_bayes_tau_vis: float = 0.70,
    hmm_bayes_gamma_sweep: Sequence[float] = (0.25, 0.35, 0.50, 0.75),
    roi_zoom_mode: str = "causal_chunked",
    roi_zoom_area_thresh: float = 0.005,
    composed_rz_ultra_thresh: float = 0.0020,
    composed_s2l_min_area: float = 256.0,
    eval_tta_hflip: bool = True,
    eval_tta_mode: str = "both",  # "none" | "base" | "full" | "both"
) -> dict[str, Any]:
    """Single-pass non-mutating evaluator emitting Legacy Composed + R14 H-Flip TTA (`base` & `full`).

    - Legacy baseline keys (`raw_jf`, `hmm_bayes_jf`, `composed_s2l_rz_jf`, `composed_s2l_rz_hmm_bayes_jf`,
      `val_loss`) are computed STRICTLY from Pass-1 unflipped `(z1, o1)` -> 0.0000 drift vs upstream!
    - R14 H-Flip TTA keys are emitted under dedicated `tta_hflip_*` keys with isolated `rz_c1_cache`s!
    - Measures exact `base` vs `full` extra eval wall-clock time on the exact same batches.
    """
    import second_opt.vos.metrics as _vos_metrics
    from second_opt.vos.metrics import (
        VOSLoss,
        VOSMetricAccumulator,
        build_gt_boundary_cache,
        compute_vos_frame_jf_packed_sweeps,
        compute_vos_frame_jf_torch,
    )
    from second_opt.vos.train_vos import _apply_hmm_bayesian_from_p_hmm

    if eval_tta_mode not in ("none", "base", "full", "both"):
        raise ValueError(f"eval_tta_mode must be 'none'|'base'|'full'|'both', got {eval_tta_mode!r}")

    do_tta = bool(eval_tta_hflip) and (eval_tta_mode != "none")
    do_tta_base = do_tta and (eval_tta_mode in ("base", "both"))
    do_tta_full = do_tta and (eval_tta_mode in ("full", "both"))

    was_training = raw_model.training
    raw_model.eval()
    tta_wrapper = HFlipTTAModelWrapper(raw_model)
    tta_wrapper.eval()

    crit_eval = VOSLoss(loss_version="v2")
    gammas = [float(g) for g in hmm_bayes_gamma_sweep if float(g) > 0.0]
    logit_th = math.log(threshold / max(1e-8, 1.0 - threshold))

    # Legacy non-TTA accumulators (100% non-mutating baseline)
    acc_raw = VOSMetricAccumulator(dataset_names, threshold=threshold)
    acc_hmm = {g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in gammas}
    acc_comp = VOSMetricAccumulator(dataset_names, threshold=threshold)
    acc_comp_hmm = {g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in gammas}

    # Dedicated R14 H-Flip TTA accumulators (separate keys, never mutate legacy!)
    acc_tta = VOSMetricAccumulator(dataset_names, threshold=threshold) if do_tta else None
    acc_tta_hmm = {g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in gammas} if do_tta else {}
    acc_tta_base_comp = VOSMetricAccumulator(dataset_names, threshold=threshold) if do_tta_base else None
    acc_tta_base_comp_hmm = (
        {g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in gammas} if do_tta_base else {}
    )
    acc_tta_full_comp = VOSMetricAccumulator(dataset_names, threshold=threshold) if do_tta_full else None
    acc_tta_full_comp_hmm = (
        {g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in gammas} if do_tta_full else {}
    )

    def _amp_ctx() -> Any:
        if amp_dtype is not None and device.type == "cuda":
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return nullcontext()

    def _sync_if_cuda() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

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
                stay_prob=float(hmm_bayes_stay),
                stay_vis=float(hmm_bayes_stay_vis),
                stay_abs=float(hmm_bayes_stay_abs),
                from_logits=True,
                pin_t0_visible=True,
            )
        out_items: list[tuple[VOSMetricAccumulator, torch.Tensor, torch.Tensor | None]] = []
        for g_val, acc_g in acc_map.items():
            if p_hmm is not None:
                ev_t, fl_t = _apply_hmm_bayesian_from_p_hmm(
                    z_logits, p_hmm, g_val, threshold=threshold, tau_vis=float(hmm_bayes_tau_vis)
                )
                pb = (
                    ev_t[:, 1:, 0]
                    if ev_t.dtype == torch.bool
                    else ((ev_t[:, 1:, 0] > logit_th) if fl_t else (ev_t[:, 1:, 0] > threshold))
                )
            else:
                pb = z_logits[:, 1:, 0] > logit_th
            out_items.append((acc_g, pb, occ_vis_loc))
        return out_items

    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    n_batches = 0
    n_clips = 0
    t_base_eval = 0.0
    t_tta_p1_extra = 0.0
    t_tta_base_comp_extra = 0.0
    t_tta_full_comp_extra = 0.0

    c_before = dynamo_compile_count()
    cache_before, _ = snapshot_dynamic_caches(raw_model)
    t_total0 = time.perf_counter()

    try:
        with eval_eager_guard(raw_model):
            for batch in val_loader:
                frames = batch.frames.to(device, non_blocking=True)
                prompt = batch.prompt_mask.to(device, non_blocking=True).contiguous()
                targets = batch.target_masks.to(device, non_blocking=True)
                valid = batch.valid_frame_mask.to(device, non_blocking=True)
                ignore = batch.ignore_pixel_mask.to(device, non_blocking=True) if batch.ignore_pixel_mask is not None else None
                weights = batch.sample_weights.to(device, non_blocking=True)
                is_pad_dev = batch.is_pad.to(device, non_blocking=True) if batch.is_pad is not None else None
                eff_weights = weights * (~is_pad_dev).to(weights.dtype) if is_pad_dev is not None else weights
                ds_ids_dev = (
                    batch.dataset_ids.to(device, non_blocking=True)
                    if isinstance(batch.dataset_ids, torch.Tensor)
                    else batch.dataset_ids
                )

                # --- Pass 1 (Legacy unflipped) ---
                _sync_if_cuda()
                tb0 = time.perf_counter()
                with _amp_ctx():
                    out1 = raw_model(frames, prompt, return_aux=False)
                z1 = out1["mask_logits"]
                o1 = out1.get("occ_logits")

                # val_loss strictly from unflipped Pass-1 (z1, o1) — zero TTA mutation!
                loss, _ = crit_eval(
                    z1,
                    targets,
                    occ_logits=o1,
                    valid_frame_mask=valid,
                    ignore_pixel_mask=ignore,
                    sample_weights=eff_weights,
                    return_metrics=False,
                )
                loss_sum += loss.detach().to(torch.float64)
                n_batches += 1
                n_clips += int((~is_pad_dev).sum().item()) if is_pad_dev is not None else int(frames.shape[0])

                if z1.shape[1] <= 1 or z1.shape[0] == 0:
                    continue

                # Legacy Composed S2L+RZ (dedicated legacy c1_cache!)
                rz_c1_cache_legacy: dict[tuple[int, tuple[int, int, int, int]], tuple[torch.Tensor, torch.Tensor | None]] = {}
                comp_z, comp_o = _run_composed_s2l_rz_on_batch(
                    raw_model,
                    frames,
                    prompt,
                    z1,
                    o1,
                    _amp_ctx,
                    roi_zoom_mode=roi_zoom_mode,
                    roi_zoom_area_thresh=roi_zoom_area_thresh,
                    composed_rz_ultra_thresh=composed_rz_ultra_thresh,
                    composed_s2l_min_area=composed_s2l_min_area,
                    rz_c1_cache=rz_c1_cache_legacy,
                )
                _sync_if_cuda()
                t_base_eval += time.perf_counter() - tb0

                # --- Pass 2 (Optional R14 H-Flip TTA) ---
                z_tta: torch.Tensor | None = None
                o_tta: torch.Tensor | None = None
                tta_base_comp_z: torch.Tensor | None = None
                tta_base_comp_o: torch.Tensor | None = None
                tta_full_comp_z: torch.Tensor | None = None
                tta_full_comp_o: torch.Tensor | None = None

                if do_tta:
                    _sync_if_cuda()
                    tt0 = time.perf_counter()
                    frames_f = torch.flip(frames, dims=(-1,)).contiguous()
                    prompt_f = torch.flip(prompt, dims=(-1,)).contiguous()
                    with _amp_ctx():
                        out2 = raw_model(frames_f, prompt_f, return_aux=False)
                    z2 = out2["mask_logits"]
                    o2 = out2.get("occ_logits")
                    del frames_f, prompt_f, out2
                    z_tta = combine_binary_hflip_tta(z1, z2, spatial_unflip=True).to(dtype=z1.dtype)
                    o_tta = (
                        combine_binary_hflip_tta(o1, o2, spatial_unflip=False).to(dtype=o1.dtype)
                        if (o1 is not None and o2 is not None)
                        else o1
                    )
                    _sync_if_cuda()
                    t_tta_p1_extra += time.perf_counter() - tt0

                    if do_tta_base:
                        _sync_if_cuda()
                        tbc0 = time.perf_counter()
                        # Isolated cache dict for mode="base"
                        rz_c1_cache_base: dict[
                            tuple[int, tuple[int, int, int, int]], tuple[torch.Tensor, torch.Tensor | None]
                        ] = {}
                        tta_base_comp_z, tta_base_comp_o = _run_composed_s2l_rz_on_batch(
                            raw_model,
                            frames,
                            prompt,
                            z_tta,
                            o_tta,
                            _amp_ctx,
                            roi_zoom_mode=roi_zoom_mode,
                            roi_zoom_area_thresh=roi_zoom_area_thresh,
                            composed_rz_ultra_thresh=composed_rz_ultra_thresh,
                            composed_s2l_min_area=composed_s2l_min_area,
                            rz_c1_cache=rz_c1_cache_base,
                        )
                        _sync_if_cuda()
                        t_tta_base_comp_extra += time.perf_counter() - tbc0

                    if do_tta_full:
                        _sync_if_cuda()
                        tfc0 = time.perf_counter()
                        # Strictly isolated c1_cache for mode="full" (never collides with non-TTA cache!)
                        rz_c1_cache_full: dict[
                            tuple[int, tuple[int, int, int, int]], tuple[torch.Tensor, torch.Tensor | None]
                        ] = {}
                        tta_full_comp_z, tta_full_comp_o = _run_composed_s2l_rz_on_batch(
                            tta_wrapper,
                            frames,
                            prompt,
                            z_tta,
                            o_tta,
                            _amp_ctx,
                            roi_zoom_mode=roi_zoom_mode,
                            roi_zoom_area_thresh=roi_zoom_area_thresh,
                            composed_rz_ultra_thresh=composed_rz_ultra_thresh,
                            composed_s2l_min_area=composed_s2l_min_area,
                            rz_c1_cache=rz_c1_cache_full,
                        )
                        _sync_if_cuda()
                        t_tta_full_comp_extra += time.perf_counter() - tfc0

                # --- Metric Accumulation (GPU single packed F.conv2d OR CPU exact fallback) ---
                if z1.is_cuda:
                    pred_raw_b = z1[:, 1:, 0] > logit_th
                    gt_eval_b = targets[:, 1:, 0] > 0.5
                    gt_cache = build_gt_boundary_cache(gt_eval_b, bound_th=acc_raw.bound_th)
                    j_raw, f_raw, pred_any_raw, gt_any_raw = compute_vos_frame_jf_torch(
                        pred_raw_b, gt_eval_b, bound_th=acc_raw.bound_th, gt_cache=gt_cache
                    )
                    occ_vis_raw = (
                        ((o1[:, :, 0] if o1.ndim == 3 else o1)[:, 1:] > 0.0) if o1 is not None else None
                    )
                    acc_raw.update_batch_from_jf(
                        j_raw,
                        f_raw,
                        gt_any_raw,
                        occ_vis_raw if occ_vis_raw is not None else pred_any_raw,
                        ds_ids_dev,
                        valid_frame_mask=valid,
                        is_pad=is_pad_dev,
                    )

                    packed: list[tuple[VOSMetricAccumulator, torch.Tensor, torch.Tensor | None]] = []
                    packed.extend(_hmm_preds_for(z1, o1, acc_hmm))

                    comp_ov = (
                        ((comp_o[:, :, 0] if comp_o.ndim == 3 else comp_o)[:, 1:] > 0.0)
                        if comp_o is not None
                        else occ_vis_raw
                    )
                    packed.append((acc_comp, comp_z[:, 1:, 0] > logit_th, comp_ov))
                    packed.extend(_hmm_preds_for(comp_z, comp_o, acc_comp_hmm))

                    if do_tta and z_tta is not None and acc_tta is not None:
                        tta_ov = (
                            ((o_tta[:, :, 0] if o_tta.ndim == 3 else o_tta)[:, 1:] > 0.0)
                            if o_tta is not None
                            else occ_vis_raw
                        )
                        packed.append((acc_tta, z_tta[:, 1:, 0] > logit_th, tta_ov))
                        packed.extend(_hmm_preds_for(z_tta, o_tta, acc_tta_hmm))

                    if do_tta_base and tta_base_comp_z is not None and acc_tta_base_comp is not None:
                        tb_ov = (
                            (
                                (tta_base_comp_o[:, :, 0] if tta_base_comp_o.ndim == 3 else tta_base_comp_o)[
                                    :, 1:
                                ]
                                > 0.0
                            )
                            if tta_base_comp_o is not None
                            else occ_vis_raw
                        )
                        packed.append((acc_tta_base_comp, tta_base_comp_z[:, 1:, 0] > logit_th, tb_ov))
                        packed.extend(_hmm_preds_for(tta_base_comp_z, tta_base_comp_o, acc_tta_base_comp_hmm))

                    if do_tta_full and tta_full_comp_z is not None and acc_tta_full_comp is not None:
                        tf_ov = (
                            (
                                (tta_full_comp_o[:, :, 0] if tta_full_comp_o.ndim == 3 else tta_full_comp_o)[
                                    :, 1:
                                ]
                                > 0.0
                            )
                            if tta_full_comp_o is not None
                            else occ_vis_raw
                        )
                        packed.append((acc_tta_full_comp, tta_full_comp_z[:, 1:, 0] > logit_th, tf_ov))
                        packed.extend(_hmm_preds_for(tta_full_comp_z, tta_full_comp_o, acc_tta_full_comp_hmm))

                    j_list, f_list, pany_list = compute_vos_frame_jf_packed_sweeps(
                        pred_raw_b, [p[1] for p in packed], gt_cache, j_raw, f_raw
                    )
                    for (acc_k, _pb_k, ov_k), j_k, f_k, pany_k in zip(packed, j_list, f_list, pany_list):
                        acc_k.update_batch_from_jf(
                            j_k,
                            f_k,
                            gt_any_raw,
                            ov_k if ov_k is not None else pany_k,
                            ds_ids_dev,
                            valid_frame_mask=valid,
                            is_pad=is_pad_dev,
                        )
                else:
                    # CPU exact path (fast unit tests)
                    def _upd_cpu(acc_c: VOSMetricAccumulator, z_c: torch.Tensor, o_c: torch.Tensor | None) -> None:
                        acc_c.update_batch(
                            z_c,
                            targets,
                            batch.dataset_ids,
                            valid_frame_mask=valid,
                            occ_logits=o_c,
                            is_pad=batch.is_pad,
                            from_logits=True,
                        )

                    def _upd_hmm_cpu(
                        acc_map: Mapping[float, VOSMetricAccumulator], z_c: torch.Tensor, o_c: torch.Tensor | None
                    ) -> None:
                        p_h = (
                            _vos_metrics.hmm_smooth_occ_posterior(
                                o_c,
                                stay_prob=float(hmm_bayes_stay),
                                stay_vis=float(hmm_bayes_stay_vis),
                                stay_abs=float(hmm_bayes_stay_abs),
                                from_logits=True,
                                pin_t0_visible=True,
                            )
                            if o_c is not None
                            else None
                        )
                        for g_val, acc_g in acc_map.items():
                            if p_h is not None:
                                ev_t, fl_t = _apply_hmm_bayesian_from_p_hmm(
                                    z_c, p_h, g_val, threshold=threshold, tau_vis=float(hmm_bayes_tau_vis)
                                )
                            else:
                                ev_t, fl_t = z_c, True
                            acc_g.update_batch(
                                ev_t,
                                targets,
                                batch.dataset_ids,
                                valid_frame_mask=valid,
                                occ_logits=o_c,
                                is_pad=batch.is_pad,
                                from_logits=fl_t,
                            )

                    _upd_cpu(acc_raw, z1, o1)
                    _upd_hmm_cpu(acc_hmm, z1, o1)
                    _upd_cpu(acc_comp, comp_z, comp_o)
                    _upd_hmm_cpu(acc_comp_hmm, comp_z, comp_o)
                    if do_tta and z_tta is not None and acc_tta is not None:
                        _upd_cpu(acc_tta, z_tta, o_tta)
                        _upd_hmm_cpu(acc_tta_hmm, z_tta, o_tta)
                    if do_tta_base and tta_base_comp_z is not None and acc_tta_base_comp is not None:
                        _upd_cpu(acc_tta_base_comp, tta_base_comp_z, tta_base_comp_o)
                        _upd_hmm_cpu(acc_tta_base_comp_hmm, tta_base_comp_z, tta_base_comp_o)
                    if do_tta_full and tta_full_comp_z is not None and acc_tta_full_comp is not None:
                        _upd_cpu(acc_tta_full_comp, tta_full_comp_z, tta_full_comp_o)
                        _upd_hmm_cpu(acc_tta_full_comp_hmm, tta_full_comp_z, tta_full_comp_o)
    finally:
        raw_model.train(was_training)

    total_eval_s = round(time.perf_counter() - t_total0, 3)
    eval_recompiles = int(dynamo_compile_count() - c_before)
    cache_after, _ = snapshot_dynamic_caches(raw_model)
    cache_delta = int(cache_after - cache_before)

    raw_sum = acc_raw.summarize()
    hmm_g, hmm_sum = _best_gamma_summary(acc_hmm)
    comp_sum = acc_comp.summarize()
    comp_hmm_g, comp_hmm_sum = _best_gamma_summary(acc_comp_hmm)

    def _pack_head(s: dict[str, Any], best_g: float | None = None) -> dict[str, Any]:
        per_ds = s.get("per_dataset", {})
        dom_agg = compute_custom_domain_aggregates(per_ds, dataset_clip_counts=dataset_clip_counts)
        out_h: dict[str, Any] = {
            "jf": round(float(s.get("J_and_F", 0.0)), 6),
            "micro_jf": round(float(s.get("micro_JF", 0.0)), 6),
            "m24_no_aot_fred_jf": dom_agg["m24_no_aot_fred_jf"],
            "m23_multiclip_jf": dom_agg["m23_multiclip_jf"],
            "per_dataset_jf": {k: round(float(v.get("JF", 0.0)), 6) for k, v in per_ds.items()},
        }
        if best_g is not None:
            out_h["best_gamma"] = best_g
        return out_h

    result: dict[str, Any] = {
        "n_clips": int(n_clips),
        "n_batches": int(n_batches),
        "val_loss": round(float(loss_sum.item()) / max(1, n_batches), 6),
        "eval_s": total_eval_s,
        "legacy_eval_s": round(t_base_eval, 3),
        "eval_recompiles": eval_recompiles,
        "cache_delta": cache_delta,
        "eval_tta_hflip": bool(do_tta),
        "eval_tta_mode": str(eval_tta_mode),
        # Legacy non-mutated keys (exact parity vs upstream evaluate_vos_validation!)
        "raw_jf": round(float(raw_sum.get("J_and_F", 0.0)), 6),
        "hmm_bayes_jf": round(float(hmm_sum.get("J_and_F", 0.0)), 6),
        "hmm_bayes_best_gamma": hmm_g,
        "composed_s2l_rz_jf": round(float(comp_sum.get("J_and_F", 0.0)), 6),
        "composed_s2l_rz_micro_jf": round(float(comp_sum.get("micro_JF", 0.0)), 6),
        "composed_s2l_rz_hmm_bayes_jf": round(float(comp_hmm_sum.get("J_and_F", 0.0)), 6),
        "composed_s2l_rz_hmm_bayes_micro_jf": round(float(comp_hmm_sum.get("micro_JF", 0.0)), 6),
        "composed_s2l_rz_hmm_bayes_best_gamma": comp_hmm_g,
        "legacy_heads": {
            "raw": _pack_head(raw_sum),
            "hmm_bayes": _pack_head(hmm_sum, hmm_g),
            "composed_s2l_rz": _pack_head(comp_sum),
            "composed_s2l_rz_hmm_bayes": _pack_head(comp_hmm_sum, comp_hmm_g),
        },
    }

    # Dedicated non-mutating TTA keys
    if do_tta and acc_tta is not None:
        tta_sum = acc_tta.summarize()
        tta_hmm_g, tta_hmm_sum = _best_gamma_summary(acc_tta_hmm)
        result["tta_hflip_p1_extra_s"] = round(t_tta_p1_extra, 3)
        result["tta_hflip_jf"] = round(float(tta_sum.get("J_and_F", 0.0)), 6)
        result["tta_hflip_hmm_bayes_jf"] = round(float(tta_hmm_sum.get("J_and_F", 0.0)), 6)
        result["tta_hflip_hmm_bayes_best_gamma"] = tta_hmm_g
        tta_heads: dict[str, Any] = {
            "tta_hflip": _pack_head(tta_sum),
            "tta_hflip_hmm_bayes": _pack_head(tta_hmm_sum, tta_hmm_g),
        }
        if do_tta_base and acc_tta_base_comp is not None:
            tbc_sum = acc_tta_base_comp.summarize()
            tbc_hmm_g, tbc_hmm_sum = _best_gamma_summary(acc_tta_base_comp_hmm)
            result["tta_hflip_base_comp_s"] = round(t_tta_base_comp_extra, 3)
            result["tta_hflip_base_prod_overhead_s"] = round(t_tta_p1_extra, 3)
            result["tta_hflip_base_composed_s2l_rz_jf"] = round(float(tbc_sum.get("J_and_F", 0.0)), 6)
            result["tta_hflip_base_composed_s2l_rz_hmm_bayes_jf"] = round(
                float(tbc_hmm_sum.get("J_and_F", 0.0)), 6
            )
            result["tta_hflip_base_composed_s2l_rz_hmm_bayes_best_gamma"] = tbc_hmm_g
            result["tta_hflip_base_delta_vs_composed_pp"] = round(
                100.0 * (float(tbc_hmm_sum.get("J_and_F", 0.0)) - float(comp_hmm_sum.get("J_and_F", 0.0))),
                4,
            )
            tta_heads["tta_hflip_base_composed_s2l_rz"] = _pack_head(tbc_sum)
            tta_heads["tta_hflip_base_composed_s2l_rz_hmm_bayes"] = _pack_head(tbc_hmm_sum, tbc_hmm_g)
        if do_tta_full and acc_tta_full_comp is not None:
            tfc_sum = acc_tta_full_comp.summarize()
            tfc_hmm_g, tfc_hmm_sum = _best_gamma_summary(acc_tta_full_comp_hmm)
            result["tta_hflip_full_comp_s"] = round(t_tta_full_comp_extra, 3)
            extra_s2l_rz_s = (
                max(0.0, t_tta_full_comp_extra - t_tta_base_comp_extra)
                if do_tta_base
                else max(0.0, t_tta_full_comp_extra - t_base_eval)
            )
            result["tta_hflip_full_prod_overhead_s"] = round(t_tta_p1_extra + extra_s2l_rz_s, 3)
            result["tta_hflip_composed_s2l_rz_jf"] = round(float(tfc_sum.get("J_and_F", 0.0)), 6)
            result["tta_hflip_composed_s2l_rz_hmm_bayes_jf"] = round(
                float(tfc_hmm_sum.get("J_and_F", 0.0)), 6
            )
            result["tta_hflip_composed_s2l_rz_hmm_bayes_best_gamma"] = tfc_hmm_g
            result["tta_hflip_full_delta_vs_composed_pp"] = round(
                100.0 * (float(tfc_hmm_sum.get("J_and_F", 0.0)) - float(comp_hmm_sum.get("J_and_F", 0.0))),
                4,
            )
            tta_heads["tta_hflip_full_composed_s2l_rz"] = _pack_head(tfc_sum)
            tta_heads["tta_hflip_full_composed_s2l_rz_hmm_bayes"] = _pack_head(tfc_hmm_sum, tfc_hmm_g)
        result["tta_heads"] = tta_heads

    return result


def evaluate_composed_and_tta_manifest(
    raw_model: nn.Module,
    manifest_path: str | Path,
    *,
    device: torch.device,
    batch_size: int = 16,
    max_batches: int | None = None,
    roi_zoom_area_thresh: float = 0.005,
    composed_rz_ultra_thresh: float = 0.0020,
    composed_s2l_min_area: float = 256.0,
    eval_tta_hflip: bool = True,
    eval_tta_mode: str = "both",
) -> dict[str, Any]:
    """Run `evaluate_composed_and_tta_batches` on one frozen VOS val manifest."""
    from second_opt.vos.data import FixedVOSValidationLoader, VOSMemmapDataset

    ds = VOSMemmapDataset(manifest_path, verify_sha256=False)
    ds_counts: dict[str, int] = {}
    for did in ds.dataset_ids:
        name = ds.dataset_names[int(did)]
        ds_counts[name] = ds_counts.get(name, 0) + 1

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

    return evaluate_composed_and_tta_batches(
        raw_model,
        loader,
        dataset_names=list(ds.dataset_names),
        dataset_clip_counts=ds_counts,
        device=device,
        amp_dtype=torch.bfloat16,
        roi_zoom_area_thresh=roi_zoom_area_thresh,
        composed_rz_ultra_thresh=composed_rz_ultra_thresh,
        composed_s2l_min_area=composed_s2l_min_area,
        eval_tta_hflip=eval_tta_hflip,
        eval_tta_mode=eval_tta_mode,
    )


# ---------------------------------------------------------------------------
# 3. Gen 8B `6500st` Horizon-Law WD Math & Parameter-Group RMS Norm Telemetry
# ---------------------------------------------------------------------------

COSWSD30_E_M: float = 0.8102
COSWSD30_E_M2: float = 0.7594
CAUTIOUS_WD_C: float = 0.50
HORIZON_F_OKLS: float = CAUTIOUS_WD_C * COSWSD30_E_M2  # 0.3797
HORIZON_F_MLP: float = CAUTIOUS_WD_C * COSWSD30_E_M2   # 0.3797
HORIZON_F_CONV: float = CAUTIOUS_WD_C * COSWSD30_E_M2  # 0.3797
HORIZON_F_EMB: float = CAUTIOUS_WD_C * COSWSD30_E_M    # 0.4051

LAMBDA_STAR_OKLS: float = 0.355
LAMBDA_STAR_MLP: float = 0.045
LAMBDA_STAR_CONV: float = 0.030


def compute_horizon_law_shrinkage(
    total_steps: int,
    *,
    lr: float = 0.030,
    mlp_lr: float = 1.05e-3,
    aux_conv_lr: float = 1.0e-3,
    aux_lr: float = 1.10e-3,
    attn_wd: float = 0.0052,
    mlp_wd: float = 0.019,
    aux_conv_wd: float = 0.0130,
    embed_wd: float = 0.026,
) -> dict[str, float]:
    """Compute exact `gen8b_6500st_horizon_law_spec.md` §1 Cautious-WD shrinkage integrals `Lambda_g`."""
    t_f = float(max(1, int(total_steps)))
    l_okls = HORIZON_F_OKLS * float(lr) * float(attn_wd) * t_f
    l_mlp = HORIZON_F_MLP * float(mlp_lr) * float(mlp_wd) * t_f
    l_conv = HORIZON_F_CONV * float(aux_conv_lr) * float(aux_conv_wd) * t_f
    l_emb = HORIZON_F_EMB * float(aux_lr) * float(embed_wd) * t_f
    return {
        "total_steps": int(total_steps),
        "Lambda_OKLS": round(l_okls, 6),
        "Lambda_MLP": round(l_mlp, 6),
        "Lambda_Conv": round(l_conv, 6),
        "Lambda_Emb": round(l_emb, 6),
        "shrink_pct_OKLS": round(100.0 * (1.0 - math.exp(-l_okls)), 3),
        "shrink_pct_MLP": round(100.0 * (1.0 - math.exp(-l_mlp)), 3),
        "shrink_pct_Conv": round(100.0 * (1.0 - math.exp(-l_conv)), 3),
        "shrink_pct_Emb": round(100.0 * (1.0 - math.exp(-l_emb)), 3),
    }


def compute_recommended_horizon_wds(
    target_steps: int,
    *,
    lr: float = 0.030,
    mlp_lr: float = 1.05e-3,
    aux_conv_lr: float = 1.0e-3,
) -> dict[str, float]:
    """Exact Gen 8B Horizon-Law WD inverse-T formula (`gen8b_6500st_horizon_law_spec.md` §1)."""
    t_f = float(max(1, int(target_steps)))
    return {
        "target_steps": int(target_steps),
        "attn_wd": round(0.935 / (float(lr) * t_f), 6),
        "mlp_wd": round(0.1185 / (float(mlp_lr) * t_f), 6),
        "aux_conv_wd": round(0.079 / (float(aux_conv_lr) * t_f), 6),
    }


@torch.no_grad()
def measure_optimizer_group_weight_rms(optimizer: Any) -> dict[str, float]:
    """Snapshot mean RMS weight norm across `hyb_norokls_normuon_v3` sub-optimizers (0 alloc bloat)."""

    def _mean_rms(params: list[torch.Tensor]) -> float:
        vals: list[float] = []
        for p in params:
            if p.numel() == 0 or p.is_meta:
                continue
            vals.append(float(p.detach().float().square().mean().sqrt().item()))
        return round(sum(vals) / max(1, len(vals)), 6) if vals else 0.0

    out: dict[str, float] = {}
    mat_opt = getattr(optimizer, "matrix_opt", None)
    if mat_opt is not None:
        attn_opt = getattr(mat_opt, "attn_opt", None)
        mlp_opt = getattr(mat_opt, "mlp_opt", None)
        if attn_opt is not None:
            ps = [p for g in attn_opt.param_groups for p in g["params"]]
            out["norokls_attn_rms"] = _mean_rms(ps)
        if mlp_opt is not None:
            ps = [p for g in mlp_opt.param_groups for p in g["params"]]
            out["normuon_mlp_rms"] = _mean_rms(ps)
    aux_opt = getattr(optimizer, "aux_opt", None)
    if aux_opt is not None:
        conv_opt = getattr(aux_opt, "aux_conv_opt", None)
        if conv_opt is not None:
            ps = [p for g in conv_opt.param_groups for p in g["params"]]
            out["aux_conv_normuon_rms"] = _mean_rms(ps)
        adam_opt = getattr(aux_opt, "adam_opt", aux_opt)
        wd_ps: list[torch.Tensor] = []
        nowd_ps: list[torch.Tensor] = []
        for g in getattr(adam_opt, "param_groups", []):
            if float(g.get("weight_decay", 0.0)) > 0.0:
                wd_ps.extend(g["params"])
            else:
                nowd_ps.extend(g["params"])
        out["cadamw_embed_wd_rms"] = _mean_rms(wd_ps)
        out["cadamw_no_wd_rms"] = _mean_rms(nowd_ps)
    return out
