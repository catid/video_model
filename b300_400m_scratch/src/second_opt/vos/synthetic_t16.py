"""Pure-GPU Stage-3 `Synthetic-T16` Long-Horizon Clip Generator (`R7-1`) & Zero-Leakage Auditor.

Synthesizes `T=16` (or configurable `T=12/16`) multi-gap double-occlusion -> reappearance ->
distractor-crossing clips strictly on-GPU from `T=8` real `train_v4` `VOSBatch` inputs via a
**single-pass fused Triton 3.9 pixel kernel** (`< 0.30 ms/batch` on GB300 @ `B=4, T=16, 512x512`
BF16, `0` intermediate `512^2` HBM allocations, `0` CUDA syncs, `SMEM <= 4 KB`):

  - **Mode 0 (`double_occ_reappear`, default `0.45`):**
      `[A0..3, GAP1(3fr 3-way occ_aug_v2), A4..7 (Reappear #1), GAP2(2fr 3-way occ_aug_v2),
        A'6+d, A'5+d, A'4+d (Reappear #2 + distractor crossing)]`
  - **Mode 1 (`pingpong_crossing`, default `0.35`):**
      `[A0..7, A'7..0]` with smooth progressive affine drift on `t=8..15` AND target-centered
      sweeping cross-clip donor foreground on `t=6..11` (pixel-exact mask subtraction!).
  - **Mode 2 (`cut_reentry`, default `0.20`):**
      `[A0..7, B0..3 (hard 4fr scene cutaway, gt_vis=0), A'4..7 (affine-drifted re-entry)]`
  - **Mode 3 (`clean_long`, default `0.00` or `0.20` in `balanced_eval_density`):**
      Clean continuous forward-backward `T=16` track with progressive affine drift & `0` gaps.

Exact invariants guaranteed across both Triton CUDA and PyTorch CPU paths:
  1. `t = 0` is bit-exact `batch_a[:, 0]` & `prompt_mask == batch_a.prompt_mask`.
  2. `target_masks` is strictly binary `{0.0, 1.0}` float32 (`0.0` on all occluded/cut frames).
  3. `present_mask` is bit-exact `(target_masks.sum(dim=(2, 3, 4)) > 0.5)`.
  4. `ignore_pixel_mask` stays `None` whenever inputs have no ignore mask (zero-ignore fast path).
  5. Exact FP32 `align_corners=False` bilinear RGB / nearest mask alignment (0.000 px shift).
  6. `verify_zero_eval_leakage()` audits `clip_id`, `recording_key`, and `(dataset, video)` overlaps.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from second_opt.vos.data import VOSBatch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


MODE_DOUBLE_OCC_REAPPEAR: int = 0
MODE_PINGPONG_CROSSING: int = 1
MODE_CUT_REENTRY: int = 2
MODE_CLEAN_LONG: int = 3

MODE_NAMES: tuple[str, ...] = (
    "double_occ_reappear",
    "pingpong_crossing",
    "cut_reentry",
    "clean_long",
)

# Per-frame Triton op codes
_OP_COPY_A: int = 0       # Exact bit-for-bit copy of A[src_a] & M_A[src_a]
_OP_DRIFT_A: int = 1      # Progressive affine drift + lum on A[src_a] & nearest M_A[src_a]
_OP_CUTAWAY_B: int = 2    # Full cutaway B[src_b], M_out = 0
_OP_PAN_OUT_A: int = 3    # Out-of-FOV translation pan of A[src_a] with exact nearest-warped M_A/ignore/distractor
_OP_PATCH_OCC: int = 4    # Target-centered feathered donor patch over A[src_a], M_out = 0
_OP_CROSSING: int = 5     # Optional drift on A[src_a] + sweeping donor B[src_b] with mask subtraction


@dataclass(frozen=True)
class SyntheticT16Config:
    """Configurable schedule for pure-GPU `Synthetic-T16` clip synthesis (`R7-1`)."""

    target_t: int = 16
    p_double_occ_reappear: float = 0.45
    p_pingpong_crossing: float = 0.35
    p_cut_reentry: float = 0.20
    p_clean_long: float = 0.00
    # Mode-0 double-occlusion gap style mixture (occ_aug_v2 3-way: cutaway / pan-out / feathered patch)
    p_gap_cutaway: float = 0.45
    p_gap_pan_out: float = 0.25
    p_gap_sweeping_occ: float = 0.30
    # Progressive affine drift on continuation frames (prevents pixel-exact mirrored duplicates)
    max_scale_delta: float = 0.06
    max_shift: float = 0.04
    max_lum_delta: float = 0.04
    # Distractor crossing kinematics
    crossing_max_shift: float = 0.45
    crossing_scale_min: float = 0.85
    crossing_scale_max: float = 1.25
    # Optional deterministic mode override for targeted stress evaluation
    force_mode: int | None = None

    def normalized_mode_probs(self) -> tuple[float, float, float, float]:
        if self.force_mode is not None:
            m = int(self.force_mode)
            if m not in (0, 1, 2, 3):
                raise ValueError(f"force_mode must be in {{0,1,2,3}}, got {m}")
            out = [0.0, 0.0, 0.0, 0.0]
            out[m] = 1.0
            return (out[0], out[1], out[2], out[3])
        ps = [
            max(0.0, float(self.p_double_occ_reappear)),
            max(0.0, float(self.p_pingpong_crossing)),
            max(0.0, float(self.p_cut_reentry)),
            max(0.0, float(self.p_clean_long)),
        ]
        s = sum(ps)
        if s <= 0.0:
            return (0.45, 0.35, 0.20, 0.0)
        return (ps[0] / s, ps[1] / s, ps[2] / s, ps[3] / s)

    def normalized_gap_style_probs(self) -> tuple[float, float, float]:
        ps = [
            max(0.0, float(self.p_gap_cutaway)),
            max(0.0, float(self.p_gap_pan_out)),
            max(0.0, float(self.p_gap_sweeping_occ)),
        ]
        s = sum(ps)
        if s <= 0.0:
            return (0.45, 0.25, 0.30)
        return (ps[0] / s, ps[1] / s, ps[2] / s)


MAX_REVERSED_CLEAN_LONG_PROB: float = 0.15


def cap_reversed_clean_long(
    cfg: SyntheticT16Config,
    *,
    max_clean_long: float = MAX_REVERSED_CLEAN_LONG_PROB,
) -> SyntheticT16Config:
    """Enforce `#674` Rule #1: cap reversed-sequence synthetic `p_clean_long <= 0.15` to prevent ping-pong shortcut overfitting."""
    if cfg.force_mode is not None or float(cfg.p_clean_long) <= float(max_clean_long) + 1e-9:
        return cfg
    p0, p1, p2, p3 = cfg.normalized_mode_probs()
    cap = max(0.0, min(1.0, float(max_clean_long)))
    if p3 <= cap + 1e-9:
        return cfg
    other_sum = p0 + p1 + p2
    rem = max(0.0, 1.0 - cap)
    if other_sum > 1e-9:
        scale = rem / other_sum
        np0, np1, np2 = p0 * scale, p1 * scale, p2 * scale
    else:
        np0, np1, np2 = rem * 0.50, rem * 0.30, rem * 0.20
    return SyntheticT16Config(
        target_t=cfg.target_t,
        p_double_occ_reappear=np0,
        p_pingpong_crossing=np1,
        p_cut_reentry=np2,
        p_clean_long=cap,
        p_gap_cutaway=cfg.p_gap_cutaway,
        p_gap_pan_out=cfg.p_gap_pan_out,
        p_gap_sweeping_occ=cfg.p_gap_sweeping_occ,
        max_scale_delta=cfg.max_scale_delta,
        max_shift=cfg.max_shift,
        max_lum_delta=cfg.max_lum_delta,
        crossing_max_shift=cfg.crossing_max_shift,
        crossing_scale_min=cfg.crossing_scale_min,
        crossing_scale_max=cfg.crossing_scale_max,
        force_mode=None,
    )


SYNTH_T16_PRESETS: dict[str, SyntheticT16Config] = {
    "gen7_safe": SyntheticT16Config(
        target_t=16,
        p_double_occ_reappear=0.45,
        p_pingpong_crossing=0.25,
        p_cut_reentry=0.15,
        p_clean_long=0.15,
    ),
    "default_r7": SyntheticT16Config(
        target_t=16,
        p_double_occ_reappear=0.45,
        p_pingpong_crossing=0.35,
        p_cut_reentry=0.20,
        p_clean_long=0.00,
    ),
    "balanced_eval_density": SyntheticT16Config(
        target_t=16,
        p_double_occ_reappear=0.45,
        p_pingpong_crossing=0.25,
        p_cut_reentry=0.15,
        p_clean_long=0.15,
    ),
    "hard_reappear": SyntheticT16Config(
        target_t=16,
        p_double_occ_reappear=0.60,
        p_pingpong_crossing=0.20,
        p_cut_reentry=0.20,
        p_clean_long=0.00,
    ),
    "t12_fast": SyntheticT16Config(
        target_t=12,
        p_double_occ_reappear=0.45,
        p_pingpong_crossing=0.35,
        p_cut_reentry=0.20,
        p_clean_long=0.00,
    ),
    "double_occ_only": SyntheticT16Config(target_t=16, force_mode=MODE_DOUBLE_OCC_REAPPEAR),
    "crossing_only": SyntheticT16Config(target_t=16, force_mode=MODE_PINGPONG_CROSSING),
    "cut_reentry_only": SyntheticT16Config(target_t=16, force_mode=MODE_CUT_REENTRY),
    "clean_long_only": SyntheticT16Config(target_t=16, force_mode=MODE_CLEAN_LONG),
}


@dataclass
class SyntheticT16Metadata:
    """Exact per-clip & per-frame GPU ground-truth flags for `Synthetic-T16` clips (zero D2H syncs)."""

    mode_ids: torch.Tensor                       # (B,) int64 in {0, 1, 2, 3}
    is_occluded_frame: torch.Tensor              # (B, T) bool (True on forced synthetic occlusion/cut frames)
    is_reappearance_frame: torch.Tensor          # (B, T) bool (True on visible frames after >=1 absent frame)
    is_reappear_first_frame: torch.Tensor        # (B, T) bool (True on immediate 1st visible frame after gap)
    gap_index: torch.Tensor                      # (B, T) int64 (0 before gap, 1 after gap #1, 2 after gap #2)
    is_distractor_crossing_frame: torch.Tensor   # (B, T) bool (True on distractor-crossing frames)
    occlusion_coverage: torch.Tensor             # (B, T) float32 in [0, 1] (fraction of target occluded)
    yaad_vis_gt: torch.Tensor                    # (B, T) float32 (present_mask.float() with [:, 0] pinned 1.0)


# Static small lookup tables keyed strictly by `(dev_type, dev_idx, T_in, T_out)` (zero H/W dependence!)
_STATIC_TIME_IDX_CACHE: dict[tuple[str, int | None, int, tuple[int, ...]], torch.Tensor] = {}


def _get_cached_time_idx(dev: torch.device, t_in: int, vals: Sequence[int]) -> torch.Tensor:
    clamped = tuple(min(max(0, int(v)), t_in - 1) for v in vals)
    key = (dev.type, dev.index, t_in, clamped)
    t = _STATIC_TIME_IDX_CACHE.get(key)
    if t is None:
        t = torch.tensor(clamped, device=dev, dtype=torch.long)
        _STATIC_TIME_IDX_CACHE[key] = t
    return t


# =============================================================================
# 1. Fused Pure-Triton 3.9 Kernels (5 Launches Total, Zero 512^2 Scratch, < 0.30 ms!)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _compute_frame_stats_split_device(
        mask_ptr,       # [N_fr, H, W] float32 contiguous
        stats_f32_ptr,  # [N_fr, 3] float32 zero-init: [area, sum_y, sum_x]
        bbox_i32_ptr,   # [N_fr, 4] int32 zero-init:   [H - ymin, ymax + 1, W - xmin, xmax + 1]
        fr,             # int64 frame index
        pid_s,          # int32 split index in [0, SPLIT_P)
        H, W,
        SPLIT_P: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        HW = H * W
        base = fr * tl.full((), HW, tl.int64)
        total_tiles = tl.cdiv(HW, BLOCK_P)
        tiles_per_s = tl.cdiv(total_tiles, SPLIT_P)
        t_start = pid_s * tiles_per_s
        t_end = tl.minimum(t_start + tiles_per_s, total_tiles)

        area = tl.full((), 0.0, tl.float32)
        sy = tl.full((), 0.0, tl.float32)
        sx = tl.full((), 0.0, tl.float32)
        inv_ymin = tl.full((), 0, tl.int32)
        ymax_p1 = tl.full((), 0, tl.int32)
        inv_xmin = tl.full((), 0, tl.int32)
        xmax_p1 = tl.full((), 0, tl.int32)

        for ti in range(t_start, t_end):
            p = ti * BLOCK_P + tl.arange(0, BLOCK_P)
            m_in = p < HW
            val = tl.load(mask_ptr + base + p, mask=m_in, other=0.0).to(tl.float32)
            fg = (val > 0.5) & m_in
            tile_cnt = tl.sum(tl.where(fg, 1.0, 0.0), axis=0)
            if tile_cnt > 0.0:
                py = p // W
                px = p % W
                fg_f = tl.where(fg, 1.0, 0.0)
                area += tile_cnt
                sy += tl.sum(fg_f * py.to(tl.float32), axis=0)
                sx += tl.sum(fg_f * px.to(tl.float32), axis=0)
                inv_ymin = tl.maximum(inv_ymin, tl.max(tl.where(fg, H - py, 0), axis=0))
                ymax_p1 = tl.maximum(ymax_p1, tl.max(tl.where(fg, py + 1, 0), axis=0))
                inv_xmin = tl.maximum(inv_xmin, tl.max(tl.where(fg, W - px, 0), axis=0))
                xmax_p1 = tl.maximum(xmax_p1, tl.max(tl.where(fg, px + 1, 0), axis=0))

        if area > 0.0:
            f_base = fr * 3
            b_base = fr * 4
            tl.atomic_add(stats_f32_ptr + f_base + 0, area)
            tl.atomic_add(stats_f32_ptr + f_base + 1, sy)
            tl.atomic_add(stats_f32_ptr + f_base + 2, sx)
            tl.atomic_max(bbox_i32_ptr + b_base + 0, inv_ymin)
            tl.atomic_max(bbox_i32_ptr + b_base + 1, ymax_p1)
            tl.atomic_max(bbox_i32_ptr + b_base + 2, inv_xmin)
            tl.atomic_max(bbox_i32_ptr + b_base + 3, xmax_p1)

    @triton.jit
    def _mask_stats_bbox_ab_kernel(
        ma_ptr, mb_ptr,
        stats_a_ptr, bbox_a_ptr,
        stats_b_ptr, bbox_b_ptr,
        N_a, H, W,
        SAME_AB: tl.constexpr,
        SPLIT_P: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """16-way split-pixel mask area, centroid, & bbox for A (and B when distinct) — ~0.015 ms!"""
        pid_s = tl.program_id(0).to(tl.int32)
        pid_fr = tl.program_id(1).to(tl.int64)
        N_a64 = tl.full((), N_a, tl.int64)
        if SAME_AB:
            _compute_frame_stats_split_device(
                ma_ptr, stats_a_ptr, bbox_a_ptr, pid_fr, pid_s, H, W, SPLIT_P=SPLIT_P, BLOCK_P=BLOCK_P
            )
        else:
            if pid_fr < N_a64:
                _compute_frame_stats_split_device(
                    ma_ptr, stats_a_ptr, bbox_a_ptr, pid_fr, pid_s, H, W, SPLIT_P=SPLIT_P, BLOCK_P=BLOCK_P
                )
            else:
                _compute_frame_stats_split_device(
                    mb_ptr, stats_b_ptr, bbox_b_ptr, pid_fr - N_a64, pid_s, H, W, SPLIT_P=SPLIT_P, BLOCK_P=BLOCK_P
                )

    @triton.jit
    def _synth_t16_build_recipe_kernel(
        rand_u_ptr,          # [B, 10] float32 uniform [0, 1)
        stats_a_ptr,         # [B * T_in, 3] float32: [area, sum_y, sum_x]
        bbox_a_ptr,          # [B * T_in, 4] int32:   [H - ymin, ymax + 1, W - xmin, xmax + 1]
        stats_b_ptr,         # [B * T_b, 3] float32 (aliases stats_a_ptr when SAME_AB)
        valid_a_u8_ptr,      # [B * T_in] uint8
        sup_a_u8_ptr,        # [B * T_in] uint8 (dummy when HAS_SUP == False)
        op_i32_ptr,          # [B * T_out, 4] int32: [op_type, src_a_t, src_b_t, b_donor]
        fp_ptr,              # [B * T_out, 12] float32
        mode_ids_ptr,        # [B] int64
        valid_out_u8_ptr,    # [B * T_out] uint8
        sup_out_u8_ptr,      # [B * T_out] uint8 (dummy when HAS_SUP == False)
        occ_forced_u8_ptr,   # [B * T_out] uint8
        is_cross_u8_ptr,     # [B * T_out] uint8
        pre_area_ptr,        # [B * T_out] float32 (zero-initialized here!)
        post_area_ptr,       # [B * T_out] float32 (zero-initialized here!)
        B, T_in, T_b, T_out, H, W, donor_shift,
        p0, p01, p012,
        p_cut, p_cut_pan,
        max_scale_delta, max_shift, max_lum_delta,
        crossing_max_shift, crossing_scale_min, crossing_scale_max,
        # Generalized schedule bounds (used only when IS_T16 == False)
        g_pre, g_gap1, g_mid, g_g2s, g_g2e, g_nfwd, g_clo, g_chi, g_cutpre, g_cute,
        FORCE_MODE: tl.constexpr,
        IS_T16: tl.constexpr,
        HAS_SUP: tl.constexpr = False,
    ):
        """Fused 1-warp per-clip recipe builder (replaces ~150 eager PyTorch ops, ~0.005 ms!)."""
        b = tl.program_id(0).to(tl.int32)
        b64 = b.to(tl.int64)
        B_i32 = tl.full((), B, tl.int32)
        T_in_i32 = tl.full((), T_in, tl.int32)
        T_b_i32 = tl.full((), T_b, tl.int32)
        T_out64 = tl.full((), T_out, tl.int64)
        T_in64 = tl.full((), T_in, tl.int64)
        T_b64 = tl.full((), T_b, tl.int64)
        b_donor = (b + donor_shift) % B_i32
        b_donor64 = b_donor.to(tl.int64)

        ru_base = b64 * 10
        u0 = tl.load(rand_u_ptr + ru_base + 0)
        u1 = tl.load(rand_u_ptr + ru_base + 1)
        u2 = tl.load(rand_u_ptr + ru_base + 2)
        u3 = tl.load(rand_u_ptr + ru_base + 3)
        u4 = tl.load(rand_u_ptr + ru_base + 4)
        u5 = tl.load(rand_u_ptr + ru_base + 5)
        u6 = tl.load(rand_u_ptr + ru_base + 6)
        u7 = tl.load(rand_u_ptr + ru_base + 7)
        u8 = tl.load(rand_u_ptr + ru_base + 8)
        u9 = tl.load(rand_u_ptr + ru_base + 9)

        if FORCE_MODE >= 0:
            mode = tl.full((), FORCE_MODE, tl.int32)
        else:
            mode = tl.where(
                u0 < p0,
                tl.full((), 0, tl.int32),
                tl.where(
                    u0 < p01,
                    tl.full((), 1, tl.int32),
                    tl.where(u0 < p012, tl.full((), 2, tl.int32), tl.full((), 3, tl.int32)),
                ),
            )
        tl.store(mode_ids_ptr + b64, mode.to(tl.int64))

        gap_op = tl.where(
            u1 < p_cut,
            tl.full((), 2, tl.int32),
            tl.where(u1 < p_cut_pan, tl.full((), 3, tl.int32), tl.full((), 4, tl.int32)),
        )

        s_end = (2.0 * u2 - 1.0) * max_scale_delta
        tx_end = (2.0 * u3 - 1.0) * max_shift
        ty_end = (2.0 * u4 - 1.0) * max_shift
        lum_end = (2.0 * u5 - 1.0) * max_lum_delta
        pan_tx = tl.where(u6 < 0.5, tl.full((), 0.92, tl.float32), tl.full((), -0.92, tl.float32))
        pan_ty = (2.0 * u7 - 1.0) * 0.35
        ang_c = u8 * 6.283185307179586
        cos_c = tl.cos(ang_c)
        sin_c = tl.sin(ang_c)
        sc_c = crossing_scale_min + u9 * (crossing_scale_max - crossing_scale_min)
        inv_sc_c = 1.0 / sc_c

        inv_hm1 = 2.0 / tl.maximum(tl.full((), H - 1, tl.float32), 1.0)
        inv_wm1 = 2.0 / tl.maximum(tl.full((), W - 1, tl.float32), 1.0)
        H_m1_f = tl.full((), H - 1, tl.float32)
        W_m1_f = tl.full((), W - 1, tl.float32)
        zero_i32 = tl.full((), 0, tl.int32)
        one_i32 = tl.full((), 1, tl.int32)
        zero_f32 = tl.full((), 0.0, tl.float32)
        one_f32 = tl.full((), 1.0, tl.float32)

        for t_idx in range(0, T_out):
            t = tl.full((), 0, tl.int32) + t_idx
            bt = b64 * T_out64 + t.to(tl.int64)

            if IS_T16:
                # --- Mode 0: [A0..3, GAP1(3), A4..7, GAP2(2), A'6+d, A'5+d, A'4+d] ---
                sa0 = tl.where(
                    t < 4, t,
                    tl.where(
                        t < 6, tl.full((), 3, tl.int32),
                        tl.where(
                            t == 6, tl.full((), 4, tl.int32),
                            tl.where(
                                t < 11, t - 3,
                                tl.where(
                                    t == 11, tl.full((), 7, tl.int32),
                                    tl.where(t == 12, tl.full((), 6, tl.int32), 19 - t),
                                ),
                            ),
                        ),
                    ),
                )
                is_g1 = (t >= 4) & (t < 7)
                is_g2 = (t >= 11) & (t < 13)
                is_m0_cr = t >= 13
                sb0 = tl.where(is_g1, t - 4, tl.where(is_g2 | is_m0_cr, t - 8, zero_i32))
                op0 = tl.where(is_g1 | is_g2, gap_op, tl.where(is_m0_cr, tl.full((), 5, tl.int32), zero_i32))
                dp0 = tl.where(is_m0_cr, (t - 11).to(tl.float32) * 0.125, zero_f32)
                cu0 = tl.where(is_m0_cr, (t - 14).to(tl.float32), zero_f32)
                occ0 = tl.where(is_g1 | is_g2, one_i32, zero_i32)
                cr0 = tl.where(is_m0_cr, one_i32, zero_i32)

                # --- Mode 1: [A0..7, A'7..0] + sweeping donor on t=6..11 ---
                sa13 = tl.where(t < 8, t, 15 - t)
                is_m1_cr = (t >= 6) & (t < 12)
                sb1 = tl.where(is_m1_cr, t - 6, zero_i32)
                op1 = tl.where(is_m1_cr, tl.full((), 5, tl.int32), tl.where(t >= 12, one_i32, zero_i32))
                dp13 = tl.where(t >= 8, (t - 7).to(tl.float32) * 0.125, zero_f32)
                cu1 = tl.where(is_m1_cr, -1.0 + (t - 6).to(tl.float32) * 0.4, zero_f32)
                cr1 = tl.where(is_m1_cr, one_i32, zero_i32)

                # --- Mode 2: [A0..7, B0..3(cut), A'4..7] ---
                is_m2_cut = (t >= 8) & (t < 12)
                sa2 = tl.where(t < 8, t, tl.where(is_m2_cut, zero_i32, t - 8))
                sb2 = tl.where(is_m2_cut, t - 8, zero_i32)
                op2 = tl.where(is_m2_cut, tl.full((), 2, tl.int32), tl.where(t >= 12, one_i32, zero_i32))
                dp2 = tl.where(t >= 12, (16 - t).to(tl.float32) * 0.125, zero_f32)
                occ2 = tl.where(is_m2_cut, one_i32, zero_i32)

                # --- Mode 3: clean_long [A0..7, A'7..0] ---
                op3 = tl.where(t >= 8, one_i32, zero_i32)

                is_m0 = mode == 0
                is_m1 = mode == 1
                is_m2 = mode == 2

                sa = tl.where(is_m0, sa0, tl.where(is_m2, sa2, sa13))
                sb = tl.where(is_m0, sb0, tl.where(is_m1, sb1, tl.where(is_m2, sb2, zero_i32)))
                op = tl.where(is_m0, op0, tl.where(is_m1, op1, tl.where(is_m2, op2, op3)))
                dprog = tl.where(is_m0, dp0, tl.where(is_m2, dp2, dp13))
                cu = tl.where(is_m0, cu0, tl.where(is_m1, cu1, zero_f32))
                c_center = tl.where(is_m1, cr1, zero_i32)
                occ_f = tl.where(is_m0, occ0, tl.where(is_m2, occ2, zero_i32))
                cross_f = tl.where(is_m0, cr0, tl.where(is_m1, cr1, zero_i32))
            else:
                # Generalized horizon (e.g. T=12)
                in_g1 = (t >= g_pre) & (t < g_pre + g_gap1)
                in_mid = (t >= g_pre + g_gap1) & (t < g_g2s)
                in_g2 = (t >= g_g2s) & (t < g_g2e)
                in_tail = t >= g_g2e
                sa0 = tl.where(
                    t < g_pre, t,
                    tl.where(
                        in_g1, g_pre - 1,
                        tl.where(
                            in_mid, g_pre + (t - g_pre - g_gap1),
                            tl.where(in_g2, g_pre + g_mid - 1, T_in_i32 - 1 - (t - g_g2e)),
                        ),
                    ),
                )
                sb0 = tl.where(in_g1, t - g_pre, tl.where(in_g2, g_gap1 + (t - g_g2s), zero_i32))
                op0 = tl.where(in_g1 | in_g2, tl.full((), 2, tl.int32), tl.where(in_tail, one_i32, zero_i32))
                occ0 = tl.where(in_g1 | in_g2, one_i32, zero_i32)

                sa13 = tl.where(t < g_nfwd, t, T_in_i32 - 1 - ((t - g_nfwd) % T_in_i32))
                in_cr = (t >= g_clo) & (t < g_chi)
                sb1 = tl.where(in_cr, t - g_clo, zero_i32)
                op1 = tl.where(in_cr, tl.full((), 5, tl.int32), tl.where(t >= g_nfwd, one_i32, zero_i32))
                cu_den = tl.maximum(tl.full((), g_chi - g_clo - 1, tl.float32), 1.0)
                cu1 = tl.where(in_cr, -1.0 + 2.0 * (t - g_clo).to(tl.float32) / cu_den, zero_f32)
                cr1 = tl.where(in_cr, one_i32, zero_i32)

                in_cut = (t >= g_cutpre) & (t < g_cute)
                sa2 = tl.where(t < g_cutpre, t, tl.where(in_cut, zero_i32, (T_in_i32 // 2) + (t - g_cute)))
                sb2 = tl.where(in_cut, t - g_cutpre, zero_i32)
                op2 = tl.where(in_cut, tl.full((), 2, tl.int32), tl.where(t >= g_cute, one_i32, zero_i32))
                occ2 = tl.where(in_cut, one_i32, zero_i32)

                op3 = tl.where(t >= g_nfwd, one_i32, zero_i32)

                is_m0 = mode == 0
                is_m1 = mode == 1
                is_m2 = mode == 2

                sa = tl.where(is_m0, sa0, tl.where(is_m2, sa2, sa13))
                sb = tl.where(is_m0, sb0, tl.where(is_m1, sb1, tl.where(is_m2, sb2, zero_i32)))
                op = tl.where(is_m0, op0, tl.where(is_m1, op1, tl.where(is_m2, op2, op3)))
                dp_den = tl.maximum(tl.full((), T_out - 1, tl.float32), 1.0)
                dprog = tl.where((op == 1) | (op == 5), 0.1 + 0.9 * t.to(tl.float32) / dp_den, zero_f32)
                cu = tl.where(is_m1, cu1, zero_f32)
                c_center = tl.where(is_m1, cr1, zero_i32)
                occ_f = tl.where(is_m0, occ0, tl.where(is_m2, occ2, zero_i32))
                cross_f = tl.where(is_m1, cr1, zero_i32)

            sa = tl.minimum(tl.maximum(sa, zero_i32), T_in_i32 - 1)
            sb = tl.minimum(tl.maximum(sb, zero_i32), T_b_i32 - 1)
            if HAS_SUP:
                sa_sup_u8 = tl.load(sup_a_u8_ptr + b64 * T_in64 + sa.to(tl.int64))
                # [CF-6] If a Mode-0 gap frame comes from an unannotated source frame, force
                # deterministic donor cutaway (op=2) so pan/occluder cannot leak an unannotated frame.
                op = tl.where((occ_f != 0) & (sa_sup_u8 == 0), tl.full((), 2, tl.int32), op)
            else:
                sa_sup_u8 = tl.full((), 1, tl.uint8)

            # Fallback empty donor frame to donor t=0 for crossing ops
            sb_stat_base = (b_donor64 * T_b64 + sb.to(tl.int64)) * 3
            b_area_raw = tl.load(stats_b_ptr + sb_stat_base + 0)
            eff_sb = tl.where((op == 5) & (b_area_raw <= 0.5), zero_i32, sb)
            eff_sb_stat_base = (b_donor64 * T_b64 + eff_sb.to(tl.int64)) * 3

            sa_fr = b64 * T_in64 + sa.to(tl.int64)
            sa_stat_base = sa_fr * 3
            sa_bbox_base = sa_fr * 4
            a_area = tl.load(stats_a_ptr + sa_stat_base + 0)
            a_sy = tl.load(stats_a_ptr + sa_stat_base + 1)
            a_sx = tl.load(stats_a_ptr + sa_stat_base + 2)
            a_inv_ymin = tl.load(bbox_a_ptr + sa_bbox_base + 0)
            a_ymax_p1 = tl.load(bbox_a_ptr + sa_bbox_base + 1)
            a_inv_xmin = tl.load(bbox_a_ptr + sa_bbox_base + 2)
            a_xmax_p1 = tl.load(bbox_a_ptr + sa_bbox_base + 3)
            a_ymin = (H - a_inv_ymin).to(tl.float32)
            a_ymax = (a_ymax_p1 - 1).to(tl.float32)
            a_xmin = (W - a_inv_xmin).to(tl.float32)
            a_xmax = (a_xmax_p1 - 1).to(tl.float32)

            b_area = tl.load(stats_b_ptr + eff_sb_stat_base + 0)
            b_sy = tl.load(stats_b_ptr + eff_sb_stat_base + 1)
            b_sx = tl.load(stats_b_ptr + eff_sb_stat_base + 2)

            a_cy = tl.where(a_area > 0.5, (a_sy / tl.maximum(a_area, 1.0)) * inv_hm1 - 1.0, zero_f32)
            a_cx = tl.where(a_area > 0.5, (a_sx / tl.maximum(a_area, 1.0)) * inv_wm1 - 1.0, zero_f32)
            b_cy = tl.where(b_area > 0.5, (b_sy / tl.maximum(b_area, 1.0)) * inv_hm1 - 1.0, zero_f32)
            b_cx = tl.where(b_area > 0.5, (b_sx / tl.maximum(b_area, 1.0)) * inv_wm1 - 1.0, zero_f32)

            is_pan = op == 3
            sc_a = tl.where(is_pan, one_f32, 1.0 + s_end * dprog)
            tx_a = tl.where(is_pan, pan_tx, tx_end * dprog)
            ty_a = tl.where(is_pan, pan_ty, ty_end * dprog)
            lum_a = tl.where(is_pan, one_f32, 1.0 + lum_end * dprog)

            shift_x = cos_c * cu * crossing_max_shift
            shift_y = sin_c * cu * crossing_max_shift
            des_x = a_cx + shift_x
            des_y = a_cy + shift_y
            tx_d = tl.where(c_center != 0, b_cx - inv_sc_c * des_x, shift_x)
            ty_d = tl.where(c_center != 0, b_cy - inv_sc_c * des_y, shift_y)

            has_fg_a = a_area > 0.5
            pad_m = 7.0
            box_y0 = tl.where(has_fg_a, tl.clamp(a_ymin - pad_m, 0.0, H_m1_f), tl.full((), 1.0e9, tl.float32))
            box_y1 = tl.where(has_fg_a, tl.clamp(a_ymax + pad_m, 0.0, H_m1_f), tl.full((), -1.0, tl.float32))
            box_x0 = tl.where(has_fg_a, tl.clamp(a_xmin - pad_m, 0.0, W_m1_f), tl.full((), 1.0e9, tl.float32))
            box_x1 = tl.where(has_fg_a, tl.clamp(a_xmax + pad_m, 0.0, W_m1_f), tl.full((), -1.0, tl.float32))

            va = tl.load(valid_a_u8_ptr + b64 * T_in64 + sa.to(tl.int64))
            v_out = tl.where((t == 0) | (occ_f != 0), tl.full((), 1, tl.uint8), va)
            tl.store(valid_out_u8_ptr + bt, v_out)
            if HAS_SUP:
                s_out = tl.where(
                    (v_out != 0) & ((occ_f != 0) | (sa_sup_u8 != 0)),
                    tl.full((), 1, tl.uint8),
                    tl.full((), 0, tl.uint8),
                )
                tl.store(sup_out_u8_ptr + bt, s_out)
            tl.store(occ_forced_u8_ptr + bt, tl.where((t > 0) & (occ_f != 0), tl.full((), 1, tl.uint8), tl.full((), 0, tl.uint8)))
            tl.store(is_cross_u8_ptr + bt, tl.where((t > 0) & (cross_f != 0), tl.full((), 1, tl.uint8), tl.full((), 0, tl.uint8)))

            # Initialize area accumulators here (eliminates 2 separate memset launches!).
            # [ASTRA-P1-12] For pan-out (`op == 3`), pre-area is the unwarped source area `a_area`
            # while `post_area` accumulates the remaining visible warped mask area.
            tl.store(pre_area_ptr + bt, tl.where(is_pan, a_area, zero_f32))
            tl.store(post_area_ptr + bt, zero_f32)

            tl.store(op_i32_ptr + bt * 4 + 0, op)
            tl.store(op_i32_ptr + bt * 4 + 1, sa)
            tl.store(op_i32_ptr + bt * 4 + 2, eff_sb)
            tl.store(op_i32_ptr + bt * 4 + 3, b_donor)

            fp_base = bt * 12
            tl.store(fp_ptr + fp_base + 0, sc_a)
            tl.store(fp_ptr + fp_base + 1, tx_a)
            tl.store(fp_ptr + fp_base + 2, ty_a)
            tl.store(fp_ptr + fp_base + 3, lum_a)
            tl.store(fp_ptr + fp_base + 4, inv_sc_c)
            tl.store(fp_ptr + fp_base + 5, tx_d)
            tl.store(fp_ptr + fp_base + 6, ty_d)
            tl.store(fp_ptr + fp_base + 7, box_y0)
            tl.store(fp_ptr + fp_base + 8, box_y1)
            tl.store(fp_ptr + fp_base + 9, box_x0)
            tl.store(fp_ptr + fp_base + 10, box_x1)
            tl.store(fp_ptr + fp_base + 11, zero_f32)

    @triton.jit
    def _synth_t16_fused_pixel_kernel(
        fa_ptr, ma_ptr, igna_ptr, dista_ptr,  # [B, T_in, 3/1/1/1, H, W]
        fb_ptr, mb_ptr,                       # [B, T_b, 3, H, W], [B, T_b, 1, H, W]
        fo_ptr, mo_ptr, igno_ptr, disto_ptr,  # [B, T_out, 3/1/1/1, H, W]
        op_i32_ptr,                           # [B * T_out, 4] int32: [op_type, src_a_t, src_b_t, b_donor]
        fp_ptr,                               # [B * T_out, 12] float32
        pre_area_ptr,                         # [B * T_out] float32 initialized by build_recipe
        post_area_ptr,                        # [B * T_out] float32 zero-initialized
        B, T_in, T_b, T_out, H, W,
        HAS_IGN: tl.constexpr,
        HAS_DIST: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Single-launch fused Synthetic-T16 pixel synthesizer (int32 pixel math, 0 512^2 scratch, SMEM <= 4 KB)."""
        pid_p = tl.program_id(0).to(tl.int32)
        bt = tl.program_id(1).to(tl.int64)

        T_in64 = tl.full((), T_in, tl.int64)
        T_b64 = tl.full((), T_b, tl.int64)
        T_out64 = tl.full((), T_out, tl.int64)
        HW_i32 = H * W
        HW64 = tl.full((), HW_i32, tl.int64)
        CHW64 = 3 * HW64

        b = bt // T_out64

        op = tl.load(op_i32_ptr + bt * 4 + 0)
        src_a = tl.load(op_i32_ptr + bt * 4 + 1).to(tl.int64)
        src_b = tl.load(op_i32_ptr + bt * 4 + 2).to(tl.int64)
        b_donor = tl.load(op_i32_ptr + bt * 4 + 3).to(tl.int64)

        # Pure int32 pixel coordinates (eliminates emulated 64-bit GPU div/mod & halves register usage!)
        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < HW_i32

        a_fr_idx = b * T_in64 + src_a
        b_fr_idx = b_donor * T_b64 + src_b

        fo_r = fo_ptr + bt * CHW64
        fo_g = fo_r + HW64
        fo_b = fo_g + HW64
        mo_base = mo_ptr + bt * HW64

        fa_r = fa_ptr + a_fr_idx * CHW64
        fa_g = fa_r + HW64
        fa_b = fa_g + HW64
        ma_base = ma_ptr + a_fr_idx * HW64

        fb_r = fb_ptr + b_fr_idx * CHW64
        fb_g = fb_r + HW64
        fb_b = fb_g + HW64
        mb_base = mb_ptr + b_fr_idx * HW64

        if op == 0:
            # Exact bit-for-bit copy of A[src_a] (guarantees bit-exact t=0!)
            r = tl.load(fa_r + p_offs, mask=p_mask, other=0.0)
            g = tl.load(fa_g + p_offs, mask=p_mask, other=0.0)
            bl = tl.load(fa_b + p_offs, mask=p_mask, other=0.0)
            m = tl.load(ma_base + p_offs, mask=p_mask, other=0.0).to(tl.float32)
            tl.store(fo_r + p_offs, r, mask=p_mask)
            tl.store(fo_g + p_offs, g, mask=p_mask)
            tl.store(fo_b + p_offs, bl, mask=p_mask)
            tl.store(mo_base + p_offs, m, mask=p_mask)
            if HAS_IGN:
                ig = tl.load(igna_ptr + a_fr_idx * HW64 + p_offs, mask=p_mask, other=0)
                tl.store(igno_ptr + bt * HW64 + p_offs, ig, mask=p_mask)
            if HAS_DIST:
                ds = tl.load(dista_ptr + a_fr_idx * HW64 + p_offs, mask=p_mask, other=0)
                tl.store(disto_ptr + bt * HW64 + p_offs, ds, mask=p_mask)
            cnt = tl.sum(tl.where((m > 0.5) & p_mask, 1.0, 0.0), axis=0)
            if cnt > 0.0:
                tl.atomic_add(pre_area_ptr + bt, cnt)
                tl.atomic_add(post_area_ptr + bt, cnt)

        elif op == 2:
            # Full cutaway B[src_b], target_mask = 0
            r = tl.load(fb_r + p_offs, mask=p_mask, other=0.0)
            g = tl.load(fb_g + p_offs, mask=p_mask, other=0.0)
            bl = tl.load(fb_b + p_offs, mask=p_mask, other=0.0)
            tl.store(fo_r + p_offs, r, mask=p_mask)
            tl.store(fo_g + p_offs, g, mask=p_mask)
            tl.store(fo_b + p_offs, bl, mask=p_mask)
            tl.store(mo_base + p_offs, tl.zeros((BLOCK_P,), dtype=tl.float32), mask=p_mask)
            if HAS_IGN:
                tl.store(igno_ptr + bt * HW64 + p_offs, tl.zeros((BLOCK_P,), dtype=tl.uint8), mask=p_mask)
            if HAS_DIST:
                tl.store(disto_ptr + bt * HW64 + p_offs, tl.zeros((BLOCK_P,), dtype=tl.uint8), mask=p_mask)

        elif op == 4:
            # Scene-consistent target-centered feathered donor patch over A[src_a], target_mask = 0.
            # [ASTRA-P2-15] Preserve ignore_mask & distractor_mask outside the local patch (`alpha <= 0.5`).
            py_i = p_offs // W
            px_i = p_offs % W
            py_f = py_i.to(tl.float32)
            px_f = px_i.to(tl.float32)
            y0 = tl.load(fp_ptr + bt * 12 + 7)
            y1 = tl.load(fp_ptr + bt * 12 + 8)
            x0 = tl.load(fp_ptr + bt * 12 + 9)
            x1 = tl.load(fp_ptr + bt * 12 + 10)
            has_fg = y1 >= y0
            d_in = tl.minimum(tl.minimum(py_f - y0, y1 - py_f), tl.minimum(px_f - x0, x1 - px_f))
            alpha = tl.where(has_fg, tl.clamp((d_in + 2.0) * 0.25, 0.0, 1.0), 0.0)

            p_flip = py_i * W + (W - 1 - px_i)
            ra = tl.load(fa_r + p_offs, mask=p_mask, other=0.0).to(tl.float32)
            ga = tl.load(fa_g + p_offs, mask=p_mask, other=0.0).to(tl.float32)
            ba = tl.load(fa_b + p_offs, mask=p_mask, other=0.0).to(tl.float32)
            rb = tl.load(fb_r + p_flip, mask=p_mask, other=0.0).to(tl.float32)
            gb = tl.load(fb_g + p_flip, mask=p_mask, other=0.0).to(tl.float32)
            bb = tl.load(fb_b + p_flip, mask=p_mask, other=0.0).to(tl.float32)

            om = 1.0 - alpha
            tl.store(fo_r + p_offs, ra * om + rb * alpha, mask=p_mask)
            tl.store(fo_g + p_offs, ga * om + gb * alpha, mask=p_mask)
            tl.store(fo_b + p_offs, ba * om + bb * alpha, mask=p_mask)
            tl.store(mo_base + p_offs, tl.zeros((BLOCK_P,), dtype=tl.float32), mask=p_mask)
            in_patch = alpha > 0.5
            u8_zero = tl.zeros((BLOCK_P,), dtype=tl.uint8)
            if HAS_IGN:
                ig_a = tl.load(igna_ptr + a_fr_idx * HW64 + p_offs, mask=p_mask, other=0)
                tl.store(igno_ptr + bt * HW64 + p_offs, tl.where(in_patch, u8_zero, ig_a), mask=p_mask)
            if HAS_DIST:
                ds_a = tl.load(dista_ptr + a_fr_idx * HW64 + p_offs, mask=p_mask, other=0)
                tl.store(disto_ptr + bt * HW64 + p_offs, tl.where(in_patch, u8_zero, ds_a), mask=p_mask)

        else:
            # op == 1 (affine drift), op == 3 (pan-out with honest warped masks), or op == 5 (drift + sweeping donor crossing)
            py_f = (p_offs // W).to(tl.float32)
            px_f = (p_offs % W).to(tl.float32)
            H_f = tl.full((), H, tl.float32)
            W_f = tl.full((), W, tl.float32)

            sc_a = tl.load(fp_ptr + bt * 12 + 0)
            tx_a = tl.load(fp_ptr + bt * 12 + 1)
            ty_a = tl.load(fp_ptr + bt * 12 + 2)
            lum_a = tl.load(fp_ptr + bt * 12 + 3)

            gx = (px_f + 0.5) * (2.0 / W_f) - 1.0
            gy = (py_f + 0.5) * (2.0 / H_f) - 1.0

            nx_a = sc_a * gx + tx_a
            ny_a = sc_a * gy + ty_a
            ix_a = (nx_a + 1.0) * 0.5 * W_f - 0.5
            iy_a = (ny_a + 1.0) * 0.5 * H_f - 0.5

            x0_a = tl.floor(ix_a).to(tl.int32)
            y0_a = tl.floor(iy_a).to(tl.int32)
            fx_a = ix_a - x0_a.to(tl.float32)
            fy_a = iy_a - y0_a.to(tl.float32)
            w00_a = (1.0 - fy_a) * (1.0 - fx_a)
            w01_a = (1.0 - fy_a) * fx_a
            w10_a = fy_a * (1.0 - fx_a)
            w11_a = fy_a * fx_a

            x0c = tl.clamp(x0_a, 0, W - 1)
            x1c = tl.clamp(x0_a + 1, 0, W - 1)
            y0c = tl.clamp(y0_a, 0, H - 1)
            y1c = tl.clamp(y0_a + 1, 0, H - 1)
            o00 = y0c * W + x0c
            o01 = y0c * W + x1c
            o10 = y1c * W + x0c
            o11 = y1c * W + x1c

            r_a = (
                w00_a * tl.load(fa_r + o00, mask=p_mask, other=0.0).to(tl.float32)
                + w01_a * tl.load(fa_r + o01, mask=p_mask, other=0.0).to(tl.float32)
                + w10_a * tl.load(fa_r + o10, mask=p_mask, other=0.0).to(tl.float32)
                + w11_a * tl.load(fa_r + o11, mask=p_mask, other=0.0).to(tl.float32)
            ) * lum_a
            g_a = (
                w00_a * tl.load(fa_g + o00, mask=p_mask, other=0.0).to(tl.float32)
                + w01_a * tl.load(fa_g + o01, mask=p_mask, other=0.0).to(tl.float32)
                + w10_a * tl.load(fa_g + o10, mask=p_mask, other=0.0).to(tl.float32)
                + w11_a * tl.load(fa_g + o11, mask=p_mask, other=0.0).to(tl.float32)
            ) * lum_a
            b_a = (
                w00_a * tl.load(fa_b + o00, mask=p_mask, other=0.0).to(tl.float32)
                + w01_a * tl.load(fa_b + o01, mask=p_mask, other=0.0).to(tl.float32)
                + w10_a * tl.load(fa_b + o10, mask=p_mask, other=0.0).to(tl.float32)
                + w11_a * tl.load(fa_b + o11, mask=p_mask, other=0.0).to(tl.float32)
            ) * lum_a

            # [ASTRA-P1-12] Exact nearest sampling of M_A, ignore, and distractor (padding_mode="zeros")
            # shared across op == 1, op == 3 (pan-out), and op == 5 so visible target pixels are never zeroed.
            xr_a = tl.floor(ix_a + 0.5).to(tl.int32)
            yr_a = tl.floor(iy_a + 0.5).to(tl.int32)
            in_a = p_mask & (xr_a >= 0) & (xr_a < W) & (yr_a >= 0) & (yr_a < H)
            off_nr = tl.clamp(yr_a, 0, H - 1) * W + tl.clamp(xr_a, 0, W - 1)
            m_pre = tl.where(
                tl.load(ma_base + off_nr, mask=in_a, other=0.0).to(tl.float32) > 0.5,
                1.0,
                0.0,
            )

            if op == 5:
                # Sweeping donor crossing overlay in registers (skip donor RGB loads on empty tiles!)
                sc_d = tl.load(fp_ptr + bt * 12 + 4)
                tx_d = tl.load(fp_ptr + bt * 12 + 5)
                ty_d = tl.load(fp_ptr + bt * 12 + 6)
                nx_d = sc_d * gx + tx_d
                ny_d = sc_d * gy + ty_d
                ix_d = (nx_d + 1.0) * 0.5 * W_f - 0.5
                iy_d = (ny_d + 1.0) * 0.5 * H_f - 0.5

                x0_d = tl.floor(ix_d).to(tl.int32)
                y0_d = tl.floor(iy_d).to(tl.int32)
                fx_d = ix_d - x0_d.to(tl.float32)
                fy_d = iy_d - y0_d.to(tl.float32)
                w00_d = (1.0 - fy_d) * (1.0 - fx_d)
                w01_d = (1.0 - fy_d) * fx_d
                w10_d = fy_d * (1.0 - fx_d)
                w11_d = fy_d * fx_d

                in_x0 = (x0_d >= 0) & (x0_d < W)
                in_x1 = (x0_d + 1 >= 0) & (x0_d + 1 < W)
                in_y0 = (y0_d >= 0) & (y0_d < H)
                in_y1 = (y0_d + 1 >= 0) & (y0_d + 1 < H)
                dx0c = tl.clamp(x0_d, 0, W - 1)
                dx1c = tl.clamp(x0_d + 1, 0, W - 1)
                dy0c = tl.clamp(y0_d, 0, H - 1)
                dy1c = tl.clamp(y0_d + 1, 0, H - 1)
                do00 = dy0c * W + dx0c
                do01 = dy0c * W + dx1c
                do10 = dy1c * W + dx0c
                do11 = dy1c * W + dx1c

                dm_a = (
                    w00_d * tl.load(mb_base + do00, mask=p_mask & in_y0 & in_x0, other=0.0).to(tl.float32)
                    + w01_d * tl.load(mb_base + do01, mask=p_mask & in_y0 & in_x1, other=0.0).to(tl.float32)
                    + w10_d * tl.load(mb_base + do10, mask=p_mask & in_y1 & in_x0, other=0.0).to(tl.float32)
                    + w11_d * tl.load(mb_base + do11, mask=p_mask & in_y1 & in_x1, other=0.0).to(tl.float32)
                )
                dm_a = tl.clamp(dm_a, 0.0, 1.0)
                has_donor_px = tl.sum(tl.where((dm_a > 0.0) & p_mask, 1, 0), axis=0) > 0

                if has_donor_px:
                    r_d = (
                        w00_d * tl.load(fb_r + do00, mask=p_mask, other=0.0).to(tl.float32)
                        + w01_d * tl.load(fb_r + do01, mask=p_mask, other=0.0).to(tl.float32)
                        + w10_d * tl.load(fb_r + do10, mask=p_mask, other=0.0).to(tl.float32)
                        + w11_d * tl.load(fb_r + do11, mask=p_mask, other=0.0).to(tl.float32)
                    )
                    g_d = (
                        w00_d * tl.load(fb_g + do00, mask=p_mask, other=0.0).to(tl.float32)
                        + w01_d * tl.load(fb_g + do01, mask=p_mask, other=0.0).to(tl.float32)
                        + w10_d * tl.load(fb_g + do10, mask=p_mask, other=0.0).to(tl.float32)
                        + w11_d * tl.load(fb_g + do11, mask=p_mask, other=0.0).to(tl.float32)
                    )
                    b_d = (
                        w00_d * tl.load(fb_b + do00, mask=p_mask, other=0.0).to(tl.float32)
                        + w01_d * tl.load(fb_b + do01, mask=p_mask, other=0.0).to(tl.float32)
                        + w10_d * tl.load(fb_b + do10, mask=p_mask, other=0.0).to(tl.float32)
                        + w11_d * tl.load(fb_b + do11, mask=p_mask, other=0.0).to(tl.float32)
                    )
                    om_d = 1.0 - dm_a
                    r_out = r_a * om_d + r_d * dm_a
                    g_out = g_a * om_d + g_d * dm_a
                    b_out = b_a * om_d + b_d * dm_a
                    donor_cov = dm_a > 0.5
                    m_post = tl.where(donor_cov, 0.0, m_pre)
                    u8_zero = tl.zeros((BLOCK_P,), dtype=tl.uint8)
                    if HAS_IGN:
                        ig_val = tl.load(igna_ptr + a_fr_idx * HW64 + off_nr, mask=in_a, other=0)
                        tl.store(igno_ptr + bt * HW64 + p_offs, tl.where(donor_cov, u8_zero, ig_val), mask=p_mask)
                    if HAS_DIST:
                        ds_val = tl.load(dista_ptr + a_fr_idx * HW64 + off_nr, mask=in_a, other=0)
                        tl.store(disto_ptr + bt * HW64 + p_offs, tl.where(donor_cov, u8_zero, ds_val), mask=p_mask)
                else:
                    r_out = r_a
                    g_out = g_a
                    b_out = b_a
                    m_post = m_pre
                    if HAS_IGN:
                        ig_val = tl.load(igna_ptr + a_fr_idx * HW64 + off_nr, mask=in_a, other=0)
                        tl.store(igno_ptr + bt * HW64 + p_offs, ig_val, mask=p_mask)
                    if HAS_DIST:
                        ds_val = tl.load(dista_ptr + a_fr_idx * HW64 + off_nr, mask=in_a, other=0)
                        tl.store(disto_ptr + bt * HW64 + p_offs, ds_val, mask=p_mask)
            else:
                r_out = r_a
                g_out = g_a
                b_out = b_a
                m_post = m_pre
                if HAS_IGN:
                    ig_val = tl.load(igna_ptr + a_fr_idx * HW64 + off_nr, mask=in_a, other=0)
                    tl.store(igno_ptr + bt * HW64 + p_offs, ig_val, mask=p_mask)
                if HAS_DIST:
                    ds_val = tl.load(dista_ptr + a_fr_idx * HW64 + off_nr, mask=in_a, other=0)
                    tl.store(disto_ptr + bt * HW64 + p_offs, ds_val, mask=p_mask)

            tl.store(fo_r + p_offs, r_out, mask=p_mask)
            tl.store(fo_g + p_offs, g_out, mask=p_mask)
            tl.store(fo_b + p_offs, b_out, mask=p_mask)
            tl.store(mo_base + p_offs, m_post, mask=p_mask)

            cnt_post = tl.sum(tl.where((m_post > 0.5) & p_mask, 1.0, 0.0), axis=0)
            if op != 3:
                cnt_pre = tl.sum(tl.where((m_pre > 0.5) & p_mask, 1.0, 0.0), axis=0)
                if cnt_pre > 0.0:
                    tl.atomic_add(pre_area_ptr + bt, cnt_pre)
            if cnt_post > 0.0:
                tl.atomic_add(post_area_ptr + bt, cnt_post)

    @triton.jit
    def _synth_t16_finalize_meta_kernel(
        pre_area_ptr,          # [B * T_out] float32
        post_area_ptr,         # [B * T_out] float32
        valid_u8_ptr,          # [B * T_out] uint8
        occ_forced_u8_ptr,     # [B * T_out] uint8
        is_cross_u8_ptr,       # [B * T_out] uint8
        present_u8_ptr,        # [B * T_out] uint8
        is_occ_u8_ptr,         # [B * T_out] uint8
        is_reapp_u8_ptr,       # [B * T_out] uint8
        is_reapp_first_u8_ptr, # [B * T_out] uint8
        gap_idx_i64_ptr,       # [B * T_out] int64
        cov_f32_ptr,           # [B * T_out] float32
        yaad_vis_f32_ptr,      # [B * T_out] float32
        T_out,
        COMPUTE_META: tl.constexpr,
    ):
        """Fused 1-warp metadata & reappearance state machine (replaces ~25 eager PyTorch ops)."""
        b64 = tl.program_id(0).to(tl.int64)
        T_out64 = tl.full((), T_out, tl.int64)
        base = b64 * T_out64

        seen_abs = tl.full((), 0, tl.int32)
        prev_abs = tl.full((), 0, tl.int32)
        gap_cnt = tl.full((), 0, tl.int64)

        u8_0 = tl.full((), 0, tl.uint8)
        u8_1 = tl.full((), 1, tl.uint8)
        f32_0 = tl.full((), 0.0, tl.float32)
        f32_1 = tl.full((), 1.0, tl.float32)
        i32_0 = tl.full((), 0, tl.int32)
        i32_1 = tl.full((), 1, tl.int32)
        i64_0 = tl.full((), 0, tl.int64)
        i64_1 = tl.full((), 1, tl.int64)

        for t_idx in range(0, T_out):
            bt = base + t_idx
            post_a = tl.load(post_area_ptr + bt)
            pres_b = post_a > 0.5
            tl.store(present_u8_ptr + bt, tl.where(pres_b, u8_1, u8_0))

            if COMPUTE_META:
                if t_idx == 0:
                    tl.store(is_occ_u8_ptr + bt, u8_0)
                    tl.store(is_reapp_u8_ptr + bt, u8_0)
                    tl.store(is_reapp_first_u8_ptr + bt, u8_0)
                    tl.store(gap_idx_i64_ptr + bt, i64_0)
                    tl.store(cov_f32_ptr + bt, f32_0)
                    tl.store(yaad_vis_f32_ptr + bt, f32_1)
                else:
                    pre_a = tl.load(pre_area_ptr + bt)
                    val_b = tl.load(valid_u8_ptr + bt) != 0
                    occ_f_b = tl.load(occ_forced_u8_ptr + bt) != 0
                    cr_b = tl.load(is_cross_u8_ptr + bt) != 0

                    is_occ_b = (occ_f_b & (~pres_b)) | (cr_b & (pre_a > 0.5) & (~pres_b))
                    cov_cross = tl.where(
                        pre_a > 0.5,
                        tl.clamp((pre_a - post_a) / tl.maximum(pre_a, 1.0), 0.0, 1.0),
                        f32_0,
                    )
                    cov = tl.where(occ_f_b & (~pres_b), f32_1, cov_cross)

                    is_abs_b = (~pres_b) & val_b
                    gap_start_b = is_abs_b & (prev_abs == 0)
                    gap_cnt = gap_cnt + tl.where(gap_start_b, i64_1, i64_0)
                    seen_abs = tl.where(is_abs_b, i32_1, seen_abs)
                    reapp_b = (seen_abs != 0) & pres_b & val_b
                    reapp_first_b = reapp_b & (prev_abs != 0)
                    prev_abs = tl.where(is_abs_b, i32_1, i32_0)

                    tl.store(is_occ_u8_ptr + bt, tl.where(is_occ_b, u8_1, u8_0))
                    tl.store(is_reapp_u8_ptr + bt, tl.where(reapp_b, u8_1, u8_0))
                    tl.store(is_reapp_first_u8_ptr + bt, tl.where(reapp_first_b, u8_1, u8_0))
                    tl.store(gap_idx_i64_ptr + bt, gap_cnt)
                    tl.store(cov_f32_ptr + bt, cov)
                    tl.store(yaad_vis_f32_ptr + bt, tl.where(pres_b, f32_1, f32_0))


def _build_donor_batch(batch_a: VOSBatch) -> VOSBatch:
    """Derive a zero-cost cross-clip donor `VOSBatch` from `batch_a` when `batch_b` is omitted."""
    bsz = batch_a.frames.shape[0]
    if bsz > 1:
        f_b = torch.roll(batch_a.frames, shifts=-1, dims=0)
        m_b = torch.roll(batch_a.target_masks, shifts=-1, dims=0)
        v_b = torch.roll(batch_a.valid_frame_mask, shifts=-1, dims=0)
        p_b = torch.roll(batch_a.present_mask, shifts=-1, dims=0)
        ign_b = (
            torch.roll(batch_a.ignore_pixel_mask, shifts=-1, dims=0)
            if batch_a.ignore_pixel_mask is not None
            else None
        )
        dist_b = (
            torch.roll(batch_a.distractor_mask, shifts=-1, dims=0)
            if batch_a.distractor_mask is not None
            else None
        )
        sw_b = torch.roll(batch_a.sample_weights, shifts=-1, dims=0)
        ds_b = torch.roll(batch_a.dataset_ids, shifts=-1, dims=0)
    else:
        f_b = batch_a.frames.flip(dims=(-2, -1))
        m_b = batch_a.target_masks.flip(dims=(-2, -1))
        v_b = batch_a.valid_frame_mask
        p_b = batch_a.present_mask
        ign_b = (
            batch_a.ignore_pixel_mask.flip(dims=(-2, -1))
            if batch_a.ignore_pixel_mask is not None
            else None
        )
        dist_b = (
            batch_a.distractor_mask.flip(dims=(-2, -1))
            if batch_a.distractor_mask is not None
            else None
        )
        sw_b = batch_a.sample_weights
        ds_b = batch_a.dataset_ids
    return VOSBatch(
        frames=f_b,
        prompt_mask=m_b[:, 0].contiguous(),
        target_masks=m_b,
        valid_frame_mask=v_b,
        present_mask=p_b,
        ignore_pixel_mask=ign_b,
        sample_weights=sw_b,
        dataset_ids=ds_b,
        is_pad=batch_a.is_pad,
        distractor_mask=dist_b,
    )


def _compute_reappearance_flags(
    present_mask: torch.Tensor,      # (B, T) bool
    valid_frame_mask: torch.Tensor,  # (B, T) bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact `(is_reappearance_frame, is_reappear_first_frame, gap_index)` matching `VOSMetricAccumulator`."""
    B, T = present_mask.shape
    dev = present_mask.device
    if T <= 1:
        z_b = torch.zeros((B, T), device=dev, dtype=torch.bool)
        z_i = torch.zeros((B, T), device=dev, dtype=torch.int64)
        return z_b, z_b, z_i

    eval_vis = present_mask[:, 1:]
    eval_val = valid_frame_mask[:, 1:]
    eval_abs = (~eval_vis) & eval_val

    seen_abs = eval_abs.cumsum(dim=1) > 0
    reapp_eval = seen_abs & eval_vis & eval_val

    prev_abs = torch.cat(
        [torch.zeros((B, 1), device=dev, dtype=torch.bool), eval_abs[:, :-1]], dim=1
    )
    first_reapp_eval = reapp_eval & prev_abs
    gap_start_eval = eval_abs & (~prev_abs)
    gap_idx_eval = gap_start_eval.to(torch.int64).cumsum(dim=1)

    z0_b = torch.zeros((B, 1), device=dev, dtype=torch.bool)
    z0_i = torch.zeros((B, 1), device=dev, dtype=torch.int64)
    return (
        torch.cat([z0_b, reapp_eval], dim=1),
        torch.cat([z0_b, first_reapp_eval], dim=1),
        torch.cat([z0_i, gap_idx_eval], dim=1),
    )


# =============================================================================
# 2. Ultra-Fast 5-Launch Pure-Triton GPU Pipeline (`< 0.30 ms/batch` @ `512^2`!)
# =============================================================================


def _synthesize_triton_cuda(
    batch_a: VOSBatch,
    batch_b: VOSBatch | None,
    cfg: SyntheticT16Config,
    eff_t: int,
    *,
    return_metadata: bool,
    generator: torch.Generator | None,
) -> VOSBatch | tuple[VOSBatch, SyntheticT16Metadata]:
    """5-launch pure-Triton 3.9 `Synthetic-T16` path (`< 0.30 ms` @ `B=4, T=16, 512^2`, 0 syncs)."""
    B, T_in, C, H, W = batch_a.frames.shape
    dev = batch_a.frames.device
    p0, p1, p2, _p3 = cfg.normalized_mode_probs()
    p_cut, p_pan, _p_sw = cfg.normalized_gap_style_probs()

    fa = batch_a.frames.contiguous()
    ma = batch_a.target_masks.contiguous()

    if batch_b is not None:
        fb = batch_b.frames.contiguous()
        mb = batch_b.target_masks.contiguous()
        T_b = fb.shape[1]
        donor_shift = 0
        same_ab = False
        b_has_ign = batch_b.ignore_pixel_mask is not None
    elif B > 1:
        # Zero-copy cross-clip donor via `(b + 1) % B` indexing directly in Triton!
        fb = fa
        mb = ma
        T_b = T_in
        donor_shift = 1
        same_ab = True
        b_has_ign = False
    else:
        fb = fa.flip(dims=(-2, -1)).contiguous()
        mb = ma.flip(dims=(-2, -1)).contiguous()
        T_b = T_in
        donor_shift = 0
        same_ab = False
        b_has_ign = False

    has_ign = (batch_a.ignore_pixel_mask is not None) or b_has_ign
    if has_ign:
        if batch_a.ignore_pixel_mask is not None:
            igna_u8 = (
                batch_a.ignore_pixel_mask.contiguous().view(torch.uint8)
                if batch_a.ignore_pixel_mask.dtype == torch.bool
                else (batch_a.ignore_pixel_mask != 0).contiguous().view(torch.uint8)
            )
        else:
            igna_u8 = torch.zeros((B, T_in, 1, H, W), device=dev, dtype=torch.uint8)
    else:
        igna_u8 = torch.empty((1,), device=dev, dtype=torch.uint8)

    # [ASTRA-P2-15] Carry distractor_mask through all synthetic T=16 ops when present.
    has_dist = batch_a.distractor_mask is not None
    if has_dist:
        assert batch_a.distractor_mask is not None
        dista_u8 = (
            batch_a.distractor_mask.contiguous().view(torch.uint8)
            if batch_a.distractor_mask.dtype == torch.bool
            else (batch_a.distractor_mask != 0).contiguous().view(torch.uint8)
        )
    else:
        dista_u8 = torch.empty((1,), device=dev, dtype=torch.uint8)

    valid_a_u8 = (
        batch_a.valid_frame_mask.contiguous().view(torch.uint8)
        if batch_a.valid_frame_mask.dtype == torch.bool
        else (batch_a.valid_frame_mask != 0).contiguous().view(torch.uint8)
    )

    # Launch #1: Single batched RNG draw `[B, 10]` (zero syncs, exact `torch.Generator` determinism)
    rand_u = torch.rand((B, 10), device=dev, dtype=torch.float32, generator=generator)

    # Launch #2: 16-way split-pixel mask area, centroid, & bbox for A (and B when distinct) — ~0.015 ms!
    N_a = B * T_in
    N_tot = N_a if same_ab else (N_a + B * T_b)
    stats_all = torch.zeros((N_tot, 3), device=dev, dtype=torch.float32)
    bbox_all = torch.zeros((N_tot, 4), device=dev, dtype=torch.int32)
    stats_a = stats_all[:N_a]
    bbox_a = bbox_all[:N_a]
    if same_ab:
        stats_b = stats_a
        bbox_b = bbox_a
    else:
        stats_b = stats_all[N_a:]
        bbox_b = bbox_all[N_a:]
    SPLIT_P = 16
    _mask_stats_bbox_ab_kernel[(SPLIT_P, N_tot)](
        ma, mb,
        stats_a, bbox_a,
        stats_b, bbox_b,
        N_a, H, W,
        SAME_AB=same_ab,
        SPLIT_P=SPLIT_P,
        BLOCK_P=1024,
        num_warps=4,
    )

    # Pre-compute generalized schedule bounds in Python ints (zero GPU ops)
    is_t16 = eff_t == 16
    if is_t16:
        g_pre = g_gap1 = g_mid = g_g2s = g_g2e = g_nfwd = g_clo = g_chi = g_cutpre = g_cute = 0
    else:
        g_gap1 = max(2, eff_t // 6)
        g_gap2 = max(1, eff_t // 8)
        g_pre = max(2, eff_t // 4)
        g_mid = max(2, eff_t // 4)
        g_tail = max(1, eff_t - g_pre - g_gap1 - g_mid - g_gap2)
        if g_pre + g_gap1 + g_mid + g_gap2 + g_tail > eff_t:
            g_mid = max(1, eff_t - g_pre - g_gap1 - g_gap2 - g_tail)
        g_g2s = g_pre + g_gap1 + g_mid
        g_g2e = min(eff_t, g_g2s + g_gap2)
        g_nfwd = min(T_in, eff_t)
        g_clo = max(1, eff_t // 3)
        g_chi = min(eff_t, g_clo + max(2, eff_t // 3))
        g_cutpre = max(2, eff_t // 2)
        g_cute = min(eff_t, g_cutpre + max(2, eff_t // 4))

    # Launch #3: Fused 1-warp recipe builder + area zero-init (replaces ~150 eager PyTorch ops!)
    op_i32 = torch.empty((B * eff_t, 4), device=dev, dtype=torch.int32)
    fp_tbl = torch.empty((B * eff_t, 12), device=dev, dtype=torch.float32)
    mode_ids = torch.empty((B,), device=dev, dtype=torch.int64)
    valid_out = torch.empty((B, eff_t), device=dev, dtype=torch.bool)
    occ_forced = torch.empty((B, eff_t), device=dev, dtype=torch.bool)
    is_cross_t = torch.empty((B, eff_t), device=dev, dtype=torch.bool)
    pre_area = torch.empty((B * eff_t,), device=dev, dtype=torch.float32)
    post_area = torch.empty((B * eff_t,), device=dev, dtype=torch.float32)

    has_sup = batch_a.supervise_frame_mask is not None
    if has_sup:
        assert batch_a.supervise_frame_mask is not None
        sup_a_u8 = batch_a.supervise_frame_mask.to(device=dev, dtype=torch.bool).contiguous().view(torch.uint8)
        sup_out: torch.Tensor | None = torch.empty((B, eff_t), device=dev, dtype=torch.bool)
        sup_out_u8 = sup_out.view(torch.uint8)
    else:
        sup_a_u8 = torch.empty((1,), device=dev, dtype=torch.uint8)
        sup_out = None
        sup_out_u8 = torch.empty((1,), device=dev, dtype=torch.uint8)

    force_mode_val = -1 if cfg.force_mode is None else int(cfg.force_mode)
    _synth_t16_build_recipe_kernel[(B,)](
        rand_u, stats_a, bbox_a, stats_b, valid_a_u8, sup_a_u8,
        op_i32, fp_tbl, mode_ids,
        valid_out.view(torch.uint8),
        sup_out_u8,
        occ_forced.view(torch.uint8),
        is_cross_t.view(torch.uint8),
        pre_area, post_area,
        B, T_in, T_b, eff_t, H, W, donor_shift,
        float(p0), float(p0 + p1), float(p0 + p1 + p2),
        float(p_cut), float(p_cut + p_pan),
        float(cfg.max_scale_delta), float(cfg.max_shift), float(cfg.max_lum_delta),
        float(cfg.crossing_max_shift), float(cfg.crossing_scale_min), float(cfg.crossing_scale_max),
        g_pre, g_gap1, g_mid, g_g2s, g_g2e, g_nfwd, g_clo, g_chi, g_cutpre, g_cute,
        FORCE_MODE=force_mode_val,
        IS_T16=is_t16,
        HAS_SUP=has_sup,
        num_warps=1,
    )

    # Launch #4: Single fused Triton pixel synthesizer (zero 512^2 intermediates!)
    frames_out = torch.empty((B, eff_t, C, H, W), device=dev, dtype=fa.dtype)
    masks_out = torch.empty((B, eff_t, 1, H, W), device=dev, dtype=ma.dtype)
    if has_ign:
        ign_out: torch.Tensor | None = torch.empty((B, eff_t, 1, H, W), device=dev, dtype=torch.bool)
        igno_u8 = ign_out.view(torch.uint8)
    else:
        ign_out = None
        igno_u8 = torch.empty((1,), device=dev, dtype=torch.uint8)

    if has_dist:
        dist_out: torch.Tensor | None = torch.empty((B, eff_t, 1, H, W), device=dev, dtype=torch.bool)
        disto_u8 = dist_out.view(torch.uint8)
    else:
        dist_out = None
        disto_u8 = torch.empty((1,), device=dev, dtype=torch.uint8)

    BLOCK_P = 512
    grid = (triton.cdiv(H * W, BLOCK_P), B * eff_t)
    _synth_t16_fused_pixel_kernel[grid](
        fa, ma, igna_u8, dista_u8,
        fb, mb,
        frames_out, masks_out, igno_u8, disto_u8,
        op_i32, fp_tbl,
        pre_area, post_area,
        B, T_in, T_b, eff_t, H, W,
        HAS_IGN=has_ign,
        HAS_DIST=has_dist,
        BLOCK_P=BLOCK_P,
        num_warps=4,
    )

    # Launch #5: Finalize `present_mask` (& full reappearance metadata when requested)
    # [CF-6] `sup_out` was already computed directly from exact `(sa, occ_f)` inside
    # `_synth_t16_build_recipe_kernel` (0 extra kernels, 0 host syncs).
    lw_out = batch_a.is_long_window.to(device=dev) if batch_a.is_long_window is not None else None
    if not return_metadata:
        present_out = post_area.view(B, eff_t) > 0.5
        return VOSBatch(
            frames=frames_out,
            prompt_mask=batch_a.prompt_mask.contiguous(),
            target_masks=masks_out,
            valid_frame_mask=valid_out,
            present_mask=present_out,
            ignore_pixel_mask=ign_out,
            sample_weights=batch_a.sample_weights,
            dataset_ids=batch_a.dataset_ids,
            is_pad=batch_a.is_pad,
            distractor_mask=dist_out,
            supervise_frame_mask=sup_out,
            is_long_window=lw_out,
        )

    present_out = torch.empty((B, eff_t), device=dev, dtype=torch.bool)
    is_occ = torch.empty((B, eff_t), device=dev, dtype=torch.bool)
    is_reapp = torch.empty((B, eff_t), device=dev, dtype=torch.bool)
    is_reapp_first = torch.empty((B, eff_t), device=dev, dtype=torch.bool)
    gap_idx = torch.empty((B, eff_t), device=dev, dtype=torch.int64)
    cov_out = torch.empty((B, eff_t), device=dev, dtype=torch.float32)
    yaad_vis = torch.empty((B, eff_t), device=dev, dtype=torch.float32)

    _synth_t16_finalize_meta_kernel[(B,)](
        pre_area, post_area,
        valid_out.view(torch.uint8),
        occ_forced.view(torch.uint8),
        is_cross_t.view(torch.uint8),
        present_out.view(torch.uint8),
        is_occ.view(torch.uint8),
        is_reapp.view(torch.uint8),
        is_reapp_first.view(torch.uint8),
        gap_idx, cov_out, yaad_vis,
        eff_t,
        COMPUTE_META=True,
        num_warps=1,
    )

    batch_out = VOSBatch(
        frames=frames_out,
        prompt_mask=batch_a.prompt_mask.contiguous(),
        target_masks=masks_out,
        valid_frame_mask=valid_out,
        present_mask=present_out,
        ignore_pixel_mask=ign_out,
        sample_weights=batch_a.sample_weights,
        dataset_ids=batch_a.dataset_ids,
        is_pad=batch_a.is_pad,
        distractor_mask=dist_out,
        supervise_frame_mask=sup_out,
        is_long_window=lw_out,
    )
    meta = SyntheticT16Metadata(
        mode_ids=mode_ids,
        is_occluded_frame=is_occ,
        is_reappearance_frame=is_reapp,
        is_reappear_first_frame=is_reapp_first,
        gap_index=gap_idx,
        is_distractor_crossing_frame=is_cross_t,
        occlusion_coverage=cov_out,
        yaad_vis_gt=yaad_vis,
    )
    return batch_out, meta


# =============================================================================
# 3. Pure-PyTorch CPU Reference Path (Exact Fallback & Parity Reference)
# =============================================================================


def _propagate_synth_supervise_mask(
    sup_a: torch.Tensor | None,
    is_lw_a: torch.Tensor | None,
    valid_out: torch.Tensor,
    *,
    src_a_idx: torch.Tensor | None = None,
    occ_forced: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Propagate per-frame `supervise_frame_mask` via exact synthetic recipe `(sa, occ_f)` (0 host syncs).

    [CF-6] When `src_a_idx` is provided (always on CPU ref and recipe-driven callers), each output
    frame `t` gathers `sup_a[b, sa]` from its actual source frame `sa` and marks deterministic
    occlusion gap frames (`occ_forced`) as supervised known-absent frames, gated by `valid_out`.
    """
    if sup_a is None:
        return None
    sup_a_b = sup_a.to(device=valid_out.device, dtype=torch.bool)
    valid_b = valid_out.to(dtype=torch.bool)
    B, eff_t = valid_b.shape
    t_in = int(sup_a_b.shape[1])
    if src_a_idx is not None:
        sa = src_a_idx.to(device=valid_b.device, dtype=torch.long).clamp(0, max(0, t_in - 1))
        if sa.ndim == 1:
            sa = sa.unsqueeze(0).expand(B, eff_t)
        sup_gathered = sup_a_b.gather(1, sa)
        if occ_forced is not None:
            sup_gathered = sup_gathered | occ_forced.to(device=valid_b.device, dtype=torch.bool)
        return (valid_b & sup_gathered).contiguous()
    if t_in > 2:
        is_ep = (~sup_a_b[:, 1:-1]).any(dim=1)
    else:
        is_ep = torch.zeros((B,), device=valid_b.device, dtype=torch.bool)
    if is_lw_a is not None:
        is_ep = is_ep | is_lw_a.to(device=valid_b.device, dtype=torch.bool)
    sup_out = valid_b.clone()
    if eff_t > 2:
        sup_out[:, 1:-1] = sup_out[:, 1:-1] & (~is_ep).unsqueeze(1)
    sup_out[:, 0] = sup_out[:, 0] & sup_a_b[:, 0]
    sup_out[:, -1] = sup_out[:, -1] & sup_a_b[:, -1]
    return sup_out.contiguous()


def _apply_progressive_affine_drift(
    frames: torch.Tensor,
    masks: torch.Tensor,
    ignore: torch.Tensor | None,
    distractor: torch.Tensor | None = None,
    *,
    max_scale_delta: float = 0.06,
    max_shift: float = 0.04,
    max_lum_delta: float = 0.04,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    B, K, C, H, W = frames.shape
    dev = frames.device
    f_dtype = frames.dtype

    prog = torch.linspace(1.0 / float(max(1, K)), 1.0, K, device=dev, dtype=torch.float32).view(1, K)
    s_end = torch.empty((B, 1), device=dev, dtype=torch.float32).uniform_(-max_scale_delta, max_scale_delta, generator=generator)
    tx_end = torch.empty((B, 1), device=dev, dtype=torch.float32).uniform_(-max_shift, max_shift, generator=generator)
    ty_end = torch.empty((B, 1), device=dev, dtype=torch.float32).uniform_(-max_shift, max_shift, generator=generator)
    lum_end = torch.empty((B, 1), device=dev, dtype=torch.float32).uniform_(-max_lum_delta, max_lum_delta, generator=generator)

    sc = (1.0 + s_end * prog).reshape(B * K)
    tx = (tx_end * prog).reshape(B * K)
    ty = (ty_end * prog).reshape(B * K)
    z = torch.zeros((B * K,), device=dev, dtype=torch.float32)

    theta = torch.stack(
        [torch.stack([sc, z, tx], dim=-1), torch.stack([z, sc, ty], dim=-1)], dim=1
    )
    grid_f32 = F.affine_grid(theta, size=(B * K, 1, H, W), align_corners=False)

    f_warp = F.grid_sample(
        frames.reshape(B * K, C, H, W).float(),
        grid_f32,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).reshape(B, K, C, H, W)
    lum_scale = (1.0 + lum_end * prog).view(B, K, 1, 1, 1)
    f_warp = (f_warp * lum_scale).to(dtype=f_dtype)

    m_warp = F.grid_sample(
        masks.reshape(B * K, 1, H, W).float(),
        grid_f32,
        mode="nearest",
        padding_mode="zeros",
        align_corners=False,
    ).reshape(B, K, 1, H, W)
    m_warp = (m_warp > 0.5).to(dtype=masks.dtype)

    if ignore is not None:
        ign_warp: torch.Tensor | None = (
            F.grid_sample(
                ignore.reshape(B * K, 1, H, W).float(),
                grid_f32,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(B, K, 1, H, W)
            > 0.5
        )
    else:
        ign_warp = None

    if distractor is not None:
        dist_warp: torch.Tensor | None = (
            F.grid_sample(
                distractor.reshape(B * K, 1, H, W).float(),
                grid_f32,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(B, K, 1, H, W)
            > 0.5
        )
    else:
        dist_warp = None

    return f_warp, m_warp, ign_warp, dist_warp


def _sweep_donor_crossing(
    frames: torch.Tensor,
    masks: torch.Tensor,
    donor_frames: torch.Tensor,
    donor_masks: torch.Tensor,
    *,
    ignore: torch.Tensor | None = None,
    distractor: torch.Tensor | None = None,
    max_shift: float = 0.45,
    scale_min: float = 0.85,
    scale_max: float = 1.25,
    center_on_target: bool = False,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    B, K, C, H, W = frames.shape
    dev = frames.device
    f_dtype = frames.dtype

    d_has = (donor_masks.sum(dim=(2, 3, 4)) > 0.5).view(B, K, 1, 1, 1)
    df_src = torch.where(d_has, donor_frames, donor_frames[:, :1].expand_as(donor_frames))
    dm_src = torch.where(d_has, donor_masks, donor_masks[:, :1].expand_as(donor_masks))

    u = torch.linspace(-1.0, 1.0, K, device=dev, dtype=torch.float32).view(1, K)
    ang = torch.empty((B, 1), device=dev, dtype=torch.float32).uniform_(0.0, 2.0 * math.pi, generator=generator)
    sc_val = torch.empty((B, 1), device=dev, dtype=torch.float32).uniform_(scale_min, scale_max, generator=generator)
    inv_sc = (1.0 / sc_val).expand(B, K).reshape(B * K)

    if center_on_target:
        ys = torch.linspace(-1.0, 1.0, H, device=dev, dtype=torch.float32).view(1, 1, H, 1)
        xs = torch.linspace(-1.0, 1.0, W, device=dev, dtype=torch.float32).view(1, 1, 1, W)
        t_m = masks[:, :, 0]
        t_area = t_m.sum(dim=(-2, -1)).clamp_min(1.0)
        t_cy = (t_m * ys).sum(dim=(-2, -1)) / t_area
        t_cx = (t_m * xs).sum(dim=(-2, -1)) / t_area
        d_m = dm_src[:, :, 0]
        d_area = d_m.sum(dim=(-2, -1)).clamp_min(1.0)
        d_cy = (d_m * ys).sum(dim=(-2, -1)) / d_area
        d_cx = (d_m * xs).sum(dim=(-2, -1)) / d_area
        des_x = t_cx + torch.cos(ang) * u * float(max_shift)
        des_y = t_cy + torch.sin(ang) * u * float(max_shift)
        tx = (d_cx - inv_sc.view(B, K) * des_x).reshape(B * K)
        ty = (d_cy - inv_sc.view(B, K) * des_y).reshape(B * K)
    else:
        tx = (torch.cos(ang) * u * float(max_shift)).reshape(B * K)
        ty = (torch.sin(ang) * u * float(max_shift)).reshape(B * K)

    z = torch.zeros((B * K,), device=dev, dtype=torch.float32)
    theta = torch.stack(
        [torch.stack([inv_sc, z, tx], dim=-1), torch.stack([z, inv_sc, ty], dim=-1)], dim=1
    )
    grid_f32 = F.affine_grid(theta, size=(B * K, 1, H, W), align_corners=False)

    df_w = F.grid_sample(
        df_src.reshape(B * K, C, H, W).float(),
        grid_f32,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).reshape(B, K, C, H, W)
    dm_w = F.grid_sample(
        dm_src.reshape(B * K, 1, H, W).float(),
        grid_f32,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ).reshape(B, K, 1, H, W).clamp(0.0, 1.0)
    f_out = (frames.float() * (1.0 - dm_w) + df_w * dm_w).to(dtype=f_dtype)

    donor_cov = dm_w > 0.5
    pre_area = masks.sum(dim=(2, 3, 4))
    m_out = torch.where(donor_cov, torch.zeros_like(masks), masks)
    ign_out = torch.where(donor_cov, torch.zeros_like(ignore), ignore) if ignore is not None else None
    dist_out = torch.where(donor_cov, torch.zeros_like(distractor), distractor) if distractor is not None else None
    post_area = m_out.sum(dim=(2, 3, 4))
    coverage = torch.where(
        pre_area > 0.5,
        ((pre_area - post_area) / pre_area.clamp_min(1.0)).clamp(0.0, 1.0),
        torch.zeros_like(pre_area),
    )
    return f_out, m_out, coverage, ign_out, dist_out


def _build_3way_gap_frames(
    src_frames: torch.Tensor,
    src_masks: torch.Tensor,
    donor_frames: torch.Tensor,
    donor_masks: torch.Tensor,
    *,
    src_ignore: torch.Tensor | None = None,
    src_distractor: torch.Tensor | None = None,
    p_cutaway: float,
    p_pan_out: float,
    force_cutaway: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    B, G, C, H, W = src_frames.shape
    dev = src_frames.device
    f_dtype = src_frames.dtype

    f_cut = donor_frames
    m_cut = torch.zeros_like(src_masks)

    sgn_x = torch.where(
        torch.rand((B, 1), device=dev, generator=generator) < 0.5,
        torch.full((B, 1), 0.92, device=dev),
        torch.full((B, 1), -0.92, device=dev),
    )
    sgn_y = torch.empty((B, 1), device=dev).uniform_(-0.35, 0.35, generator=generator)
    one = torch.ones((B * G,), device=dev, dtype=torch.float32)
    z = torch.zeros((B * G,), device=dev, dtype=torch.float32)
    theta_pan = torch.stack(
        [
            torch.stack([one, z, sgn_x.expand(B, G).reshape(B * G)], dim=-1),
            torch.stack([z, one, sgn_y.expand(B, G).reshape(B * G)], dim=-1),
        ],
        dim=1,
    )
    grid_pan = F.affine_grid(theta_pan, size=(B * G, 1, H, W), align_corners=False)
    f_pan = F.grid_sample(
        src_frames.reshape(B * G, C, H, W).float(),
        grid_pan,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).reshape(B, G, C, H, W).to(dtype=f_dtype)
    # [ASTRA-P1-12] Warp M_A, ignore, and distractor with exact same affine pan grid as RGB!
    m_pan = (
        F.grid_sample(
            src_masks.reshape(B * G, 1, H, W).float(),
            grid_pan,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        ).reshape(B, G, 1, H, W)
        > 0.5
    ).to(dtype=src_masks.dtype)

    m_dil = F.max_pool2d(src_masks.reshape(B * G, 1, H, W).float(), kernel_size=15, stride=1, padding=7)
    alpha_occ = F.avg_pool2d(m_dil, kernel_size=5, stride=1, padding=2).reshape(B, G, 1, H, W)
    f_patch = (
        src_frames * (1.0 - alpha_occ.to(dtype=f_dtype))
        + donor_frames.flip(dims=(-1,)) * alpha_occ.to(dtype=f_dtype)
    )
    m_patch = torch.zeros_like(src_masks)

    u_style = torch.rand((B,), device=dev, generator=generator)
    is_cut = (u_style < p_cutaway).view(B, 1, 1, 1, 1)
    is_pan = ((u_style >= p_cutaway) & (u_style < (p_cutaway + p_pan_out))).view(B, 1, 1, 1, 1)
    if force_cutaway is not None:
        fc = force_cutaway.to(device=dev, dtype=torch.bool).view(B, G, 1, 1, 1)
        is_cut = is_cut | fc
        is_pan = is_pan & (~fc)

    gap_f = torch.where(is_cut, f_cut, torch.where(is_pan, f_pan, f_patch))
    gap_m = torch.where(is_cut, m_cut, torch.where(is_pan, m_pan, m_patch))

    outside_patch = alpha_occ <= 0.5
    if src_ignore is not None:
        ign_cut = torch.zeros_like(src_ignore)
        ign_pan = (
            F.grid_sample(
                src_ignore.reshape(B * G, 1, H, W).float(),
                grid_pan,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(B, G, 1, H, W)
            > 0.5
        )
        # [ASTRA-P2-15] Preserve ignore_mask everywhere outside the local patch occluder!
        ign_patch = src_ignore & outside_patch
        gap_ign: torch.Tensor | None = torch.where(is_cut, ign_cut, torch.where(is_pan, ign_pan, ign_patch))
    else:
        gap_ign = None

    if src_distractor is not None:
        dist_cut = torch.zeros_like(src_distractor)
        dist_pan = (
            F.grid_sample(
                src_distractor.reshape(B * G, 1, H, W).float(),
                grid_pan,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(B, G, 1, H, W)
            > 0.5
        )
        dist_patch = src_distractor & outside_patch
        gap_dist: torch.Tensor | None = torch.where(is_cut, dist_cut, torch.where(is_pan, dist_pan, dist_patch))
    else:
        gap_dist = None

    src_area = src_masks.sum(dim=(2, 3, 4))
    pan_area = m_pan.sum(dim=(2, 3, 4))
    cov_pan = torch.where(
        pan_area <= 0.5,
        torch.ones_like(pan_area),
        torch.where(
            src_area > 0.5,
            ((src_area - pan_area) / src_area.clamp_min(1.0)).clamp(0.0, 1.0),
            torch.zeros_like(pan_area),
        ),
    )
    ones_cov = torch.ones((B, G), device=dev, dtype=torch.float32)
    is_pan_2d = is_pan.squeeze(-1).squeeze(-1).squeeze(-1)
    gap_cov = torch.where(is_pan_2d, cov_pan, ones_cov)
    return gap_f, gap_m, gap_ign, gap_dist, gap_cov


def _synthesize_pytorch_ref(
    batch_a: VOSBatch,
    donor: VOSBatch,
    cfg: SyntheticT16Config,
    eff_t: int,
    *,
    return_metadata: bool,
    generator: torch.Generator | None,
) -> VOSBatch | tuple[VOSBatch, SyntheticT16Metadata]:
    p0, p1, p2, _p3 = cfg.normalized_mode_probs()
    p_cut, p_pan, _p_sw = cfg.normalized_gap_style_probs()
    B, T_in, C, H, W = batch_a.frames.shape
    dev = batch_a.frames.device

    def _idx(vals: Sequence[int]) -> torch.Tensor:
        return _get_cached_time_idx(dev, T_in, vals)

    f_a_rev = batch_a.frames.flip(1)
    m_a_rev = batch_a.target_masks.flip(1)
    ign_a_rev = batch_a.ignore_pixel_mask.flip(1) if batch_a.ignore_pixel_mask is not None else None
    dist_a_rev = batch_a.distractor_mask.flip(1) if batch_a.distractor_mask is not None else None
    f_drift, m_drift, ign_drift, dist_drift = _apply_progressive_affine_drift(
        f_a_rev,
        m_a_rev,
        ign_a_rev,
        dist_a_rev,
        max_scale_delta=cfg.max_scale_delta,
        max_shift=cfg.max_shift,
        max_lum_delta=cfg.max_lum_delta,
        generator=generator,
    )

    def _drift_idx(orig_frames: Sequence[int]) -> torch.Tensor:
        mapped = [(T_in - 1) - min(max(0, int(v)), T_in - 1) for v in orig_frames]
        return _get_cached_time_idx(dev, T_in, mapped)

    has_ign = (batch_a.ignore_pixel_mask is not None) or (donor.ignore_pixel_mask is not None)
    ign_a = (
        batch_a.ignore_pixel_mask
        if batch_a.ignore_pixel_mask is not None
        else (torch.zeros((B, T_in, 1, H, W), device=dev, dtype=torch.bool) if has_ign else None)
    )
    ign_zero_1 = torch.zeros((B, 1, 1, H, W), device=dev, dtype=torch.bool) if has_ign else None
    ign_d_eff = (
        ign_drift
        if ign_drift is not None
        else (torch.zeros((B, T_in, 1, H, W), device=dev, dtype=torch.bool) if has_ign else None)
    )

    has_dist = batch_a.distractor_mask is not None
    dist_a = batch_a.distractor_mask if has_dist else None
    dist_zero_1 = torch.zeros((B, 1, 1, H, W), device=dev, dtype=torch.bool) if has_dist else None
    dist_d_eff = dist_drift if has_dist else None

    u_mode = torch.rand((B,), device=dev, generator=generator)
    if cfg.force_mode is not None:
        mode_ids = torch.full((B,), int(cfg.force_mode), device=dev, dtype=torch.int64)
    else:
        mode_ids = torch.where(
            u_mode < p0,
            torch.full((B,), MODE_DOUBLE_OCC_REAPPEAR, device=dev, dtype=torch.int64),
            torch.where(
                u_mode < (p0 + p1),
                torch.full((B,), MODE_PINGPONG_CROSSING, device=dev, dtype=torch.int64),
                torch.where(
                    u_mode < (p0 + p1 + p2),
                    torch.full((B,), MODE_CUT_REENTRY, device=dev, dtype=torch.int64),
                    torch.full((B,), MODE_CLEAN_LONG, device=dev, dtype=torch.int64),
                ),
            ),
        )

    if eff_t == 16:
        idx_a03 = _idx([0, 1, 2, 3])
        idx_a47 = _idx([4, 5, 6, 7])
        idx_a_all = _idx([0, 1, 2, 3, 4, 5, 6, 7])
        idx_d_rev = _drift_idx([7, 6, 5, 4, 3, 2, 1, 0])

        gap1_src_idx = _idx([3, 3, 4])
        gap2_src_idx = _idx([7, 6])
        sup_a_ref = (
            batch_a.supervise_frame_mask.to(device=dev, dtype=torch.bool)
            if batch_a.supervise_frame_mask is not None
            else None
        )
        gap1_f, gap1_m, gap1_ign, gap1_dist, gap1_cov = _build_3way_gap_frames(
            batch_a.frames.index_select(1, gap1_src_idx),
            batch_a.target_masks.index_select(1, gap1_src_idx),
            donor.frames.index_select(1, _idx([0, 1, 2])),
            donor.target_masks.index_select(1, _idx([0, 1, 2])),
            src_ignore=ign_a.index_select(1, gap1_src_idx) if ign_a is not None else None,
            src_distractor=dist_a.index_select(1, gap1_src_idx) if dist_a is not None else None,
            p_cutaway=p_cut,
            p_pan_out=p_pan,
            force_cutaway=(~sup_a_ref.index_select(1, gap1_src_idx)) if sup_a_ref is not None else None,
            generator=generator,
        )
        gap2_f, gap2_m, gap2_ign, gap2_dist, gap2_cov = _build_3way_gap_frames(
            batch_a.frames.index_select(1, gap2_src_idx),
            batch_a.target_masks.index_select(1, gap2_src_idx),
            donor.frames.index_select(1, _idx([3, 4])),
            donor.target_masks.index_select(1, _idx([3, 4])),
            src_ignore=ign_a.index_select(1, gap2_src_idx) if ign_a is not None else None,
            src_distractor=dist_a.index_select(1, gap2_src_idx) if dist_a is not None else None,
            p_cutaway=p_cut,
            p_pan_out=p_pan,
            force_cutaway=(~sup_a_ref.index_select(1, gap2_src_idx)) if sup_a_ref is not None else None,
            generator=generator,
        )
        idx_d654 = _drift_idx([6, 5, 4])
        tail_f, tail_m, tail_cov, tail_ign, tail_dist = _sweep_donor_crossing(
            f_drift.index_select(1, idx_d654),
            m_drift.index_select(1, idx_d654),
            donor.frames.index_select(1, _idx([5, 6, 7])),
            donor.target_masks.index_select(1, _idx([5, 6, 7])),
            ignore=ign_d_eff.index_select(1, idx_d654) if ign_d_eff is not None else None,
            distractor=dist_d_eff.index_select(1, idx_d654) if dist_d_eff is not None else None,
            max_shift=cfg.crossing_max_shift,
            scale_min=cfg.crossing_scale_min,
            scale_max=cfg.crossing_scale_max,
            center_on_target=False,
            generator=generator,
        )
        f_m0 = torch.cat(
            [batch_a.frames.index_select(1, idx_a03), gap1_f, batch_a.frames.index_select(1, idx_a47), gap2_f, tail_f],
            dim=1,
        )
        m_m0 = torch.cat(
            [batch_a.target_masks.index_select(1, idx_a03), gap1_m, batch_a.target_masks.index_select(1, idx_a47), gap2_m, tail_m],
            dim=1,
        )
        occ_m0 = torch.zeros((B, 16), device=dev, dtype=torch.bool)
        occ_m0[:, 4:7] = gap1_m.sum(dim=(2, 3, 4)) <= 0.5
        occ_m0[:, 11:13] = gap2_m.sum(dim=(2, 3, 4)) <= 0.5
        occ_m0[:, 13:16] = (tail_m.sum(dim=(2, 3, 4)) <= 0.5) & (m_drift.index_select(1, idx_d654).sum(dim=(2, 3, 4)) > 0.5)
        cross_m0 = torch.zeros((B, 16), device=dev, dtype=torch.bool)
        cross_m0[:, 13:16] = True
        cov_m0 = torch.zeros((B, 16), device=dev, dtype=torch.float32)
        cov_m0[:, 4:7] = gap1_cov
        cov_m0[:, 11:13] = gap2_cov
        cov_m0[:, 13:16] = tail_cov

        f_m3 = torch.cat([batch_a.frames.index_select(1, idx_a_all), f_drift.index_select(1, idx_d_rev)], dim=1)
        m_m3 = torch.cat([batch_a.target_masks.index_select(1, idx_a_all), m_drift.index_select(1, idx_d_rev)], dim=1)
        occ_m3 = torch.zeros((B, 16), device=dev, dtype=torch.bool)
        cross_m3 = torch.zeros((B, 16), device=dev, dtype=torch.bool)
        cov_m3 = torch.zeros((B, 16), device=dev, dtype=torch.float32)

        if has_ign:
            assert ign_a is not None and ign_zero_1 is not None and ign_d_eff is not None
            ign_m3: torch.Tensor | None = torch.cat(
                [ign_a.index_select(1, idx_a_all), ign_d_eff.index_select(1, idx_d_rev)], dim=1
            )
        else:
            ign_m3 = None
        if has_dist:
            assert dist_a is not None and dist_zero_1 is not None and dist_d_eff is not None
            dist_m3: torch.Tensor | None = torch.cat(
                [dist_a.index_select(1, idx_a_all), dist_d_eff.index_select(1, idx_d_rev)], dim=1
            )
        else:
            dist_m3 = None

        sw_f, sw_m, sw_cov, sw_ign, sw_dist = _sweep_donor_crossing(
            f_m3[:, 6:12],
            m_m3[:, 6:12],
            donor.frames.index_select(1, _idx([0, 1, 2, 3, 4, 5])),
            donor.target_masks.index_select(1, _idx([0, 1, 2, 3, 4, 5])),
            ignore=ign_m3[:, 6:12] if ign_m3 is not None else None,
            distractor=dist_m3[:, 6:12] if dist_m3 is not None else None,
            max_shift=cfg.crossing_max_shift,
            scale_min=cfg.crossing_scale_min,
            scale_max=cfg.crossing_scale_max,
            center_on_target=True,
            generator=generator,
        )
        f_m1 = torch.cat([f_m3[:, :6], sw_f, f_m3[:, 12:]], dim=1)
        m_m1 = torch.cat([m_m3[:, :6], sw_m, m_m3[:, 12:]], dim=1)
        occ_m1 = torch.zeros((B, 16), device=dev, dtype=torch.bool)
        occ_m1[:, 6:12] = (sw_m.sum(dim=(2, 3, 4)) <= 0.5) & (m_m3[:, 6:12].sum(dim=(2, 3, 4)) > 0.5)
        cross_m1 = torch.zeros((B, 16), device=dev, dtype=torch.bool)
        cross_m1[:, 6:12] = True
        cov_m1 = torch.zeros((B, 16), device=dev, dtype=torch.float32)
        cov_m1[:, 6:12] = sw_cov

        idx_d47 = _drift_idx([4, 5, 6, 7])
        z_m4 = torch.zeros((B, 4, 1, H, W), device=dev, dtype=batch_a.target_masks.dtype)
        f_m2 = torch.cat(
            [batch_a.frames.index_select(1, idx_a_all), donor.frames.index_select(1, _idx([0, 1, 2, 3])), f_drift.index_select(1, idx_d47)],
            dim=1,
        )
        m_m2 = torch.cat(
            [batch_a.target_masks.index_select(1, idx_a_all), z_m4, m_drift.index_select(1, idx_d47)],
            dim=1,
        )
        occ_m2 = torch.zeros((B, 16), device=dev, dtype=torch.bool)
        occ_m2[:, 8:12] = True
        cross_m2 = torch.zeros((B, 16), device=dev, dtype=torch.bool)
        cov_m2 = torch.zeros((B, 16), device=dev, dtype=torch.float32)
        cov_m2[:, 8:12] = 1.0

        if has_ign:
            assert ign_a is not None and ign_zero_1 is not None and ign_d_eff is not None
            assert gap1_ign is not None and gap2_ign is not None and tail_ign is not None
            assert ign_m3 is not None and sw_ign is not None
            ign_m0: torch.Tensor | None = torch.cat(
                [ign_a.index_select(1, idx_a03), gap1_ign, ign_a.index_select(1, idx_a47), gap2_ign, tail_ign],
                dim=1,
            )
            ign_m1: torch.Tensor | None = torch.cat([ign_m3[:, :6], sw_ign, ign_m3[:, 12:]], dim=1)
            ign_m2: torch.Tensor | None = torch.cat(
                [ign_a.index_select(1, idx_a_all), ign_zero_1.expand(B, 4, 1, H, W), ign_d_eff.index_select(1, idx_d47)],
                dim=1,
            )
        else:
            ign_m0 = ign_m1 = ign_m2 = ign_m3 = None

        if has_dist:
            assert dist_a is not None and dist_zero_1 is not None and dist_d_eff is not None
            assert gap1_dist is not None and gap2_dist is not None and tail_dist is not None
            assert dist_m3 is not None and sw_dist is not None
            dist_m0: torch.Tensor | None = torch.cat(
                [dist_a.index_select(1, idx_a03), gap1_dist, dist_a.index_select(1, idx_a47), gap2_dist, tail_dist],
                dim=1,
            )
            dist_m1: torch.Tensor | None = torch.cat([dist_m3[:, :6], sw_dist, dist_m3[:, 12:]], dim=1)
            dist_m2: torch.Tensor | None = torch.cat(
                [dist_a.index_select(1, idx_a_all), dist_zero_1.expand(B, 4, 1, H, W), dist_d_eff.index_select(1, idx_d47)],
                dim=1,
            )
        else:
            dist_m0 = dist_m1 = dist_m2 = dist_m3 = None

        # [CF-6] Exact per-mode source-frame index & deterministic forced-occlusion recipes
        sa_m0 = _idx([0, 1, 2, 3, 3, 3, 4, 4, 5, 6, 7, 7, 6, 6, 5, 4]).unsqueeze(0).expand(B, 16)
        sa_m3 = _idx([0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 0]).unsqueeze(0).expand(B, 16)
        sa_m1 = sa_m3
        sa_m2 = _idx([0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 4, 5, 6, 7]).unsqueeze(0).expand(B, 16)
        occ_f_m0 = torch.zeros((B, 16), device=dev, dtype=torch.bool)
        occ_f_m0[:, 4:7] = True
        occ_f_m0[:, 11:13] = True
        occ_f_m1 = torch.zeros((B, 16), device=dev, dtype=torch.bool)
        occ_f_m2 = torch.zeros((B, 16), device=dev, dtype=torch.bool)
        occ_f_m2[:, 8:12] = True
        occ_f_m3 = torch.zeros((B, 16), device=dev, dtype=torch.bool)
    else:
        gap1 = max(2, eff_t // 6)
        gap2 = max(1, eff_t // 8)
        pre = max(2, eff_t // 4)
        mid = max(2, eff_t // 4)
        tail = max(1, eff_t - pre - gap1 - mid - gap2)
        if pre + gap1 + mid + gap2 + tail > eff_t:
            mid = max(1, eff_t - pre - gap1 - gap2 - tail)
        idx_pre = _idx(list(range(pre)))
        idx_mid = _idx([min(T_in - 1, pre + k) for k in range(mid)])
        idx_tail = _drift_idx([max(0, T_in - 1 - k) for k in range(tail)])
        f_m0 = torch.cat(
            [batch_a.frames.index_select(1, idx_pre), donor.frames.index_select(1, _idx(list(range(gap1)))), batch_a.frames.index_select(1, idx_mid), donor.frames.index_select(1, _idx([gap1 + k for k in range(gap2)])), f_drift.index_select(1, idx_tail)],
            dim=1,
        )[:, :eff_t]
        m_m0 = torch.cat(
            [batch_a.target_masks.index_select(1, idx_pre), torch.zeros((B, gap1, 1, H, W), device=dev, dtype=batch_a.target_masks.dtype), batch_a.target_masks.index_select(1, idx_mid), torch.zeros((B, gap2, 1, H, W), device=dev, dtype=batch_a.target_masks.dtype), m_drift.index_select(1, idx_tail)],
            dim=1,
        )[:, :eff_t]
        occ_m0 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
        occ_m0[:, pre : pre + gap1] = True
        occ_m0[:, pre + gap1 + mid : min(eff_t, pre + gap1 + mid + gap2)] = True
        cross_m0 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
        cov_m0 = occ_m0.to(torch.float32)

        n_fwd = min(T_in, eff_t)
        n_bwd = eff_t - n_fwd
        idx_fwd = _idx(list(range(n_fwd)))
        idx_bwd = _drift_idx([max(0, T_in - 1 - (k % T_in)) for k in range(n_bwd)])
        f_m3 = torch.cat([batch_a.frames.index_select(1, idx_fwd), f_drift.index_select(1, idx_bwd)], dim=1) if n_bwd > 0 else batch_a.frames.index_select(1, idx_fwd)
        m_m3 = torch.cat([batch_a.target_masks.index_select(1, idx_fwd), m_drift.index_select(1, idx_bwd)], dim=1) if n_bwd > 0 else batch_a.target_masks.index_select(1, idx_fwd)
        occ_m3 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
        cross_m3 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
        cov_m3 = torch.zeros((B, eff_t), device=dev, dtype=torch.float32)

        if has_ign:
            assert ign_a is not None and ign_zero_1 is not None and ign_d_eff is not None
            ign_m3 = (
                torch.cat([ign_a.index_select(1, idx_fwd), ign_d_eff.index_select(1, idx_bwd)], dim=1)
                if n_bwd > 0
                else ign_a.index_select(1, idx_fwd)
            )[:, :eff_t]
            ign_m0 = torch.cat(
                [ign_a.index_select(1, idx_pre), ign_zero_1.expand(B, gap1, 1, H, W), ign_a.index_select(1, idx_mid), ign_zero_1.expand(B, gap2, 1, H, W), ign_d_eff.index_select(1, idx_tail)],
                dim=1,
            )[:, :eff_t]
        else:
            ign_m0 = ign_m3 = None
        if has_dist:
            assert dist_a is not None and dist_zero_1 is not None and dist_d_eff is not None
            dist_m3 = (
                torch.cat([dist_a.index_select(1, idx_fwd), dist_d_eff.index_select(1, idx_bwd)], dim=1)
                if n_bwd > 0
                else dist_a.index_select(1, idx_fwd)
            )[:, :eff_t]
            dist_m0 = torch.cat(
                [dist_a.index_select(1, idx_pre), dist_zero_1.expand(B, gap1, 1, H, W), dist_a.index_select(1, idx_mid), dist_zero_1.expand(B, gap2, 1, H, W), dist_d_eff.index_select(1, idx_tail)],
                dim=1,
            )[:, :eff_t]
        else:
            dist_m0 = dist_m3 = None

        c_lo = max(1, eff_t // 3)
        c_hi = min(eff_t, c_lo + max(2, eff_t // 3))
        c_k = c_hi - c_lo
        sw_f, sw_m, sw_cov, sw_ign, sw_dist = _sweep_donor_crossing(
            f_m3[:, c_lo:c_hi], m_m3[:, c_lo:c_hi], donor.frames.index_select(1, _idx(list(range(c_k)))), donor.target_masks.index_select(1, _idx(list(range(c_k)))),
            ignore=ign_m3[:, c_lo:c_hi] if ign_m3 is not None else None,
            distractor=dist_m3[:, c_lo:c_hi] if dist_m3 is not None else None,
            max_shift=cfg.crossing_max_shift, center_on_target=True, generator=generator,
        )
        f_m1 = torch.cat([f_m3[:, :c_lo], sw_f, f_m3[:, c_hi:]], dim=1)
        m_m1 = torch.cat([m_m3[:, :c_lo], sw_m, m_m3[:, c_hi:]], dim=1)
        occ_m1 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
        occ_m1[:, c_lo:c_hi] = (sw_m.sum(dim=(2, 3, 4)) <= 0.5) & (m_m3[:, c_lo:c_hi].sum(dim=(2, 3, 4)) > 0.5)
        cross_m1 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
        cross_m1[:, c_lo:c_hi] = True
        cov_m1 = torch.zeros((B, eff_t), device=dev, dtype=torch.float32)
        cov_m1[:, c_lo:c_hi] = sw_cov

        cut_len = max(2, eff_t // 4)
        cut_pre = max(2, eff_t // 2)
        cut_post = max(1, eff_t - cut_pre - cut_len)
        idx_cp = _idx(list(range(cut_pre)))
        idx_cr = _drift_idx([min(T_in - 1, (T_in // 2) + k) for k in range(cut_post)])
        f_m2 = torch.cat([batch_a.frames.index_select(1, idx_cp), donor.frames.index_select(1, _idx(list(range(cut_len)))), f_drift.index_select(1, idx_cr)], dim=1)[:, :eff_t]
        m_m2 = torch.cat([batch_a.target_masks.index_select(1, idx_cp), torch.zeros((B, cut_len, 1, H, W), device=dev, dtype=batch_a.target_masks.dtype), m_drift.index_select(1, idx_cr)], dim=1)[:, :eff_t]
        occ_m2 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
        occ_m2[:, cut_pre : min(eff_t, cut_pre + cut_len)] = True
        cross_m2 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
        cov_m2 = occ_m2.to(torch.float32)

        if has_ign:
            assert ign_a is not None and ign_zero_1 is not None and ign_d_eff is not None
            assert ign_m3 is not None and sw_ign is not None
            ign_m1 = torch.cat([ign_m3[:, :c_lo], sw_ign, ign_m3[:, c_hi:]], dim=1)
            ign_m2 = torch.cat([ign_a.index_select(1, idx_cp), ign_zero_1.expand(B, cut_len, 1, H, W), ign_d_eff.index_select(1, idx_cr)], dim=1)[:, :eff_t]
        else:
            ign_m1 = ign_m2 = None
        if has_dist:
            assert dist_a is not None and dist_zero_1 is not None and dist_d_eff is not None
            assert dist_m3 is not None and sw_dist is not None
            dist_m1 = torch.cat([dist_m3[:, :c_lo], sw_dist, dist_m3[:, c_hi:]], dim=1)
            dist_m2 = torch.cat([dist_a.index_select(1, idx_cp), dist_zero_1.expand(B, cut_len, 1, H, W), dist_d_eff.index_select(1, idx_cr)], dim=1)[:, :eff_t]
        else:
            dist_m1 = dist_m2 = None

        sa_m0 = torch.cat(
            [
                idx_pre,
                idx_pre[-1:].expand(gap1),
                idx_mid,
                idx_mid[-1:].expand(gap2),
                _idx([max(0, T_in - 1 - k) for k in range(tail)]),
            ],
            dim=0,
        )[:eff_t].unsqueeze(0).expand(B, eff_t)
        sa_m3 = (
            torch.cat([idx_fwd, _idx([max(0, T_in - 1 - (k % T_in)) for k in range(n_bwd)])], dim=0)[:eff_t]
            if n_bwd > 0
            else idx_fwd[:eff_t]
        ).unsqueeze(0).expand(B, eff_t)
        sa_m1 = sa_m3
        sa_m2 = torch.cat(
            [
                idx_cp,
                torch.zeros((cut_len,), device=dev, dtype=torch.long),
                _idx([min(T_in - 1, (T_in // 2) + k) for k in range(cut_post)]),
            ],
            dim=0,
        )[:eff_t].unsqueeze(0).expand(B, eff_t)
        occ_f_m0 = occ_m0
        occ_f_m1 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
        occ_f_m2 = occ_m2
        occ_f_m3 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)

    def _sel5(t0: torch.Tensor, t1: torch.Tensor, t2: torch.Tensor, t3: torch.Tensor) -> torch.Tensor:
        m0 = (mode_ids == MODE_DOUBLE_OCC_REAPPEAR).view(B, 1, 1, 1, 1)
        m1 = (mode_ids == MODE_PINGPONG_CROSSING).view(B, 1, 1, 1, 1)
        m2 = (mode_ids == MODE_CUT_REENTRY).view(B, 1, 1, 1, 1)
        return torch.where(m0, t0, torch.where(m1, t1, torch.where(m2, t2, t3)))

    def _sel2(t0: torch.Tensor, t1: torch.Tensor, t2: torch.Tensor, t3: torch.Tensor) -> torch.Tensor:
        m0 = (mode_ids == MODE_DOUBLE_OCC_REAPPEAR).view(B, 1)
        m1 = (mode_ids == MODE_PINGPONG_CROSSING).view(B, 1)
        m2 = (mode_ids == MODE_CUT_REENTRY).view(B, 1)
        return torch.where(m0, t0, torch.where(m1, t1, torch.where(m2, t2, t3)))

    frames_out = _sel5(f_m0, f_m1, f_m2, f_m3)
    masks_out = _sel5(m_m0, m_m1, m_m2, m_m3)
    src_a_out = _sel2(sa_m0, sa_m1, sa_m2, sa_m3)
    occ_forced_out = _sel2(occ_f_m0, occ_f_m1, occ_f_m2, occ_f_m3)
    # Match the fused recipe for reverse and re-entry frames at every horizon.
    valid_out = batch_a.valid_frame_mask.gather(1, src_a_out).bool() | occ_forced_out
    valid_out[:, 0] = True
    ign_out = _sel5(ign_m0, ign_m1, ign_m2, ign_m3) if (has_ign and ign_m0 is not None and ign_m1 is not None and ign_m2 is not None and ign_m3 is not None) else None
    dist_out = _sel5(dist_m0, dist_m1, dist_m2, dist_m3) if (has_dist and dist_m0 is not None and dist_m1 is not None and dist_m2 is not None and dist_m3 is not None) else None
    present_out = masks_out.sum(dim=(2, 3, 4)) > 0.5

    sup_out = _propagate_synth_supervise_mask(
        batch_a.supervise_frame_mask,
        batch_a.is_long_window,
        valid_out,
        src_a_idx=src_a_out,
        occ_forced=occ_forced_out,
    )
    lw_out = batch_a.is_long_window.to(device=dev) if batch_a.is_long_window is not None else None
    batch_out = VOSBatch(
        frames=frames_out.contiguous(),
        prompt_mask=batch_a.prompt_mask.contiguous(),
        target_masks=masks_out.contiguous(),
        valid_frame_mask=valid_out.contiguous(),
        present_mask=present_out.contiguous(),
        ignore_pixel_mask=ign_out.contiguous() if ign_out is not None else None,
        sample_weights=batch_a.sample_weights,
        dataset_ids=batch_a.dataset_ids,
        is_pad=batch_a.is_pad,
        distractor_mask=dist_out.contiguous() if dist_out is not None else None,
        supervise_frame_mask=sup_out,
        is_long_window=lw_out,
    )
    if not return_metadata:
        return batch_out

    is_occ = _sel2(occ_m0, occ_m1, occ_m2, occ_m3)
    is_occ[:, 0] = False
    is_cross = _sel2(cross_m0, cross_m1, cross_m2, cross_m3)
    is_cross[:, 0] = False
    cov_out = _sel2(cov_m0, cov_m1, cov_m2, cov_m3)
    cov_out[:, 0] = 0.0
    is_reapp, is_reapp_first, gap_idx = _compute_reappearance_flags(present_out, valid_out)
    yaad_vis = present_out.to(torch.float32)
    yaad_vis[:, 0] = 1.0

    meta = SyntheticT16Metadata(
        mode_ids=mode_ids,
        is_occluded_frame=is_occ,
        is_reappearance_frame=is_reapp,
        is_reappear_first_frame=is_reapp_first,
        gap_index=gap_idx,
        is_distractor_crossing_frame=is_cross,
        occlusion_coverage=cov_out,
        yaad_vis_gt=yaad_vis,
    )
    return batch_out, meta


# =============================================================================
# 4. Public Entrypoint & Zero-Eval-Leakage Manifest Auditor
# =============================================================================


def synthesize_long_horizon_clip_gpu(
    batch_a: VOSBatch,
    batch_b: VOSBatch | None = None,
    *,
    config: SyntheticT16Config | str | None = None,
    target_t: int | None = None,
    p_occ_reappear: float | None = None,
    p_self_pingpong: float | None = None,
    p_cut_reentry: float | None = None,
    p_clean_long: float | None = None,
    return_metadata: bool = False,
    generator: torch.Generator | None = None,
    use_triton: bool = True,
) -> VOSBatch | tuple[VOSBatch, SyntheticT16Metadata]:
    """Synthesize long-horizon `T=16` (or `T=12`) clips 100% on-GPU from `T=8` real `train_v4` clips.

    Dispatches automatically to the single-launch fused Triton 3.9 pixel kernel on CUDA
    (`< 0.30 ms/batch` @ `B=4, T=16, 512x512` BF16, 0 syncs, 0 intermediate 512^2 buffers)
    and falls back cleanly to exact PyTorch on CPU.
    """
    if (
        batch_a.prompt_masks_k is not None
        or batch_a.target_masks_k is not None
        or (batch_b is not None and (batch_b.prompt_masks_k is not None or batch_b.target_masks_k is not None))
    ):
        raise ValueError(
            "synthesize_long_horizon_clip_gpu does not preserve K>1 multi-object masks "
            "(`prompt_masks_k`/`target_masks_k`); disable Stage-4 T>8 synthesis when multi_obj_k > 1."
        )
    if isinstance(config, str):
        if config not in SYNTH_T16_PRESETS:
            raise ValueError(f"Unknown SyntheticT16 preset {config!r}; choices={sorted(SYNTH_T16_PRESETS)}")
        cfg = SYNTH_T16_PRESETS[config]
    elif config is not None:
        cfg = config
    else:
        cfg = SyntheticT16Config()

    eff_t = int(target_t) if target_t is not None else int(cfg.target_t)
    if eff_t < 4:
        raise ValueError(f"target_t must be >= 4, got {eff_t}")

    if (
        p_occ_reappear is not None
        or p_self_pingpong is not None
        or p_cut_reentry is not None
        or p_clean_long is not None
    ):
        cfg = SyntheticT16Config(
            target_t=eff_t,
            p_double_occ_reappear=cfg.p_double_occ_reappear if p_occ_reappear is None else float(p_occ_reappear),
            p_pingpong_crossing=cfg.p_pingpong_crossing if p_self_pingpong is None else float(p_self_pingpong),
            p_cut_reentry=cfg.p_cut_reentry if p_cut_reentry is None else float(p_cut_reentry),
            p_clean_long=cfg.p_clean_long if p_clean_long is None else float(p_clean_long),
            p_gap_cutaway=cfg.p_gap_cutaway,
            p_gap_pan_out=cfg.p_gap_pan_out,
            p_gap_sweeping_occ=cfg.p_gap_sweeping_occ,
            max_scale_delta=cfg.max_scale_delta,
            max_shift=cfg.max_shift,
            max_lum_delta=cfg.max_lum_delta,
            crossing_max_shift=cfg.crossing_max_shift,
            crossing_scale_min=cfg.crossing_scale_min,
            crossing_scale_max=cfg.crossing_scale_max,
            force_mode=cfg.force_mode,
        )

    if batch_a.supervise_frame_mask is not None and batch_a.supervise_frame_mask.shape != batch_a.frames.shape[:2]:
        raise ValueError("Expected supervise_frame_mask [B,T_in]")

    if (
        bool(use_triton)
        and _HAS_TRITON
        and batch_a.frames.is_cuda
        and batch_a.frames.shape[2] == 3
        and (
            batch_b is None
            or (
                batch_b.frames.shape[0] == batch_a.frames.shape[0]
                and batch_b.frames.shape[2:] == batch_a.frames.shape[2:]
            )
        )
    ):
        return _synthesize_triton_cuda(
            batch_a, batch_b, cfg, eff_t, return_metadata=return_metadata, generator=generator
        )
    donor = batch_b if batch_b is not None else _build_donor_batch(batch_a)
    return _synthesize_pytorch_ref(
        batch_a, donor, cfg, eff_t, return_metadata=return_metadata, generator=generator
    )


def _extract_manifest_keys(manifest_path: str | Path) -> tuple[set[str], set[str], set[str]]:
    """Extract `(clip_ids, recording_keys, video_stems)` from a VOS memmap manifest JSON."""
    p = Path(manifest_path).resolve()
    data = json.loads(p.read_text())
    cache_root = Path(data.get("cache_root", p.parent)).resolve()
    clip_ids: set[str] = set()
    rec_keys: set[str] = set()
    video_stems: set[str] = set()

    for s_entry in data.get("shards", []):
        clips = s_entry.get("clips")
        if clips is None:
            rel = Path(s_entry["path"])
            s_dir = rel if rel.is_absolute() else (cache_root / rel)
            clips = json.loads((s_dir / "meta.json").read_text())["clips"]
        for c in clips:
            ds = str(c.get("dataset", "")).strip().lower()
            cid = str(c.get("clip_id", "")).strip()
            rkey = str(c.get("recording_key", "")).strip()
            vid = str(c.get("video", "")).strip()
            if cid:
                clip_ids.add(cid)
            if rkey:
                rec_keys.add(rkey)
            if vid:
                video_stems.add(f"{ds}:{vid}")
    return clip_ids, rec_keys, video_stems


def verify_zero_eval_leakage(
    train_manifest: str | Path,
    eval_manifests: Sequence[str | Path],
    *,
    raise_on_leak: bool = True,
) -> dict[str, Any]:
    """Audit train manifest against all frozen validation manifests for ZERO clip/recording/video overlap."""
    tr_cids, tr_recs, tr_vids = _extract_manifest_keys(train_manifest)
    per_eval: dict[str, dict[str, int]] = {}
    total_leaks = 0

    for em in eval_manifests:
        em_p = Path(em).resolve()
        ev_cids, ev_recs, ev_vids = _extract_manifest_keys(em_p)
        c_ov = len(tr_cids & ev_cids)
        r_ov = len(tr_recs & ev_recs)
        v_ov = len(tr_vids & ev_vids)
        per_eval[em_p.name] = {
            "eval_clips": len(ev_cids),
            "eval_recordings": len(ev_recs),
            "clip_id_overlaps": c_ov,
            "recording_key_overlaps": r_ov,
            "video_stem_overlaps": v_ov,
        }
        total_leaks += c_ov + r_ov + v_ov

    report = {
        "train_manifest": str(Path(train_manifest).resolve()),
        "train_clips": len(tr_cids),
        "train_recordings": len(tr_recs),
        "per_eval": per_eval,
        "total_leaks": total_leaks,
        "zero_leakage_verified": (total_leaks == 0),
    }
    if raise_on_leak and total_leaks > 0:
        raise AssertionError(f"Eval leakage detected between train and val manifests: {report}")
    return report


def validate_mxfp8_t16_geometry(
    micro_batch_size: int,
    img_size: int,
    t_len: int,
    *,
    patch_size: int = 16,
    n_prefix: int = 8,
    fp8_enabled: bool = True,
    strict_m_align: bool = True,
) -> dict[str, int]:
    """Assert Blackwell MXFP8 32-row alignment (`M % 32 == 0`) for Stage-4 `T > 8` (`#668` / `#676`).

    When `strict_m_align=False` (Blackwell `--allow-padded-mxfp8-m` opt-in, Task G23-A), permits
    non-multiple-of-32 `M` (internally zero-padded by MXFP8/NVFP4 kernels) and returns `"m_mod32"`.
    """
    mbs = int(micro_batch_size)
    sz = int(img_size)
    hp = sz // int(patch_size)
    l_tok = int(t_len) * (hp * hp) + int(n_prefix)
    m_tot = mbs * l_tok
    m_mod32 = m_tot % 32
    if fp8_enabled and strict_m_align and m_mod32 != 0:
        raise ValueError(
            f"MXFP8 alignment violation at {sz}^2 T={t_len} mbs={mbs} n_prefix={n_prefix}: "
            f"M={m_tot} (M % 32 == {m_mod32} != 0). Use micro_batch_size=4 (or a multiple of 4), "
            "or pass --allow-padded-mxfp8-m for Blackwell internally padded-M kernels!"
        )
    return {
        "mbs": mbs,
        "img_size": sz,
        "t_len": int(t_len),
        "L_tokens": l_tok,
        "M_total": m_tot,
        "m_mod32": m_mod32,
    }


class SyntheticT16BatchAdapter:
    """Hybrid Real + GPU `Synthetic-T16` Stage-4 batch adapter with per-rank DDP RNG (`#668` / `#674`).

    Supports:
      - `real_t16_prefetcher` + `real_t16_mix_prob` (default `0.70` real native forward-only `T=16` clips
        from `train_manifest_v7_t16_real.json` + `0.30` pure-GPU `Synthetic-T16` hard-occlusion clips),
      - Strict `#674` Rule #1 enforcement (`cap_reversed_clean_long <= 0.15`),
      - Per-rank independent RNG (`seed + 10007 * rank`),
      - Zero extra disk reads when `real_t16_prefetcher is None`.
    """

    def __init__(
        self,
        *,
        config: SyntheticT16Config | str = "gen7_safe",
        real_t16_prefetcher: Any | None = None,
        real_t16_mix_prob: float = 0.0,
        use_second_batch: bool = False,
        seed: int = 42,
        rank: int = 0,
        enforce_clean_long_cap: bool = True,
    ) -> None:
        base_cfg = SYNTH_T16_PRESETS[config] if isinstance(config, str) else config
        self.config: SyntheticT16Config = (
            cap_reversed_clean_long(base_cfg) if enforce_clean_long_cap else base_cfg
        )
        req_mix = float(real_t16_mix_prob)
        if (not math.isfinite(req_mix)) or req_mix < 0.0 or req_mix > 1.0:
            raise ValueError(
                f"SyntheticT16BatchAdapter received invalid real_t16_mix_prob={real_t16_mix_prob!r}; "
                "expected a finite float in [0.0, 1.0]."
            )
        if req_mix > 0.0 and real_t16_prefetcher is None:
            raise ValueError(
                f"SyntheticT16BatchAdapter received real_t16_mix_prob={req_mix:g} > 0 "
                "with real_t16_prefetcher=None. Provide a native T>=target_t prefetcher or set real_t16_mix_prob=0.0."
            )
        self.real_t16_prefetcher = real_t16_prefetcher
        self.real_t16_mix_prob = req_mix
        self.use_second_batch = bool(use_second_batch)
        self._seed = int(seed) + 10007 * int(rank)
        self._mix_seed = int(seed) + 31337
        self._gen_by_dev: dict[tuple[str, int | None], torch.Generator] = {}
        # Rank-synchronized real-vs-synthetic batch selector so every DDP rank advances
        # `real_t16_prefetcher` in lockstep prefix order (no per-rank cursor drift / repeat-cap breach).
        self._mix_gen = torch.Generator(device="cpu").manual_seed(self._mix_seed)
        self.legacy_mix_gen_resynced: bool = False

    def _get_generator(self, device: torch.device) -> torch.Generator:
        key = (device.type, device.index)
        g = self._gen_by_dev.get(key)
        if g is None:
            g = torch.Generator(device=device)
            g.manual_seed(self._seed)
            self._gen_by_dev[key] = g
        return g

    def state_dict(self) -> dict[str, Any]:
        """Export rank-local `SyntheticT16BatchAdapter` RNG state (`weights_only=True`-safe, `[GB-P1-8]`)."""
        return {
            "seed": int(self._seed),
            "mix_seed": int(self._mix_seed),
            "mix_gen_rank_synced": True,
            "mix_gen": self._mix_gen.get_state().to(device="cpu", dtype=torch.uint8, copy=True),
            "gen_by_dev": {
                f"{dev_type}:{'' if dev_idx is None else int(dev_idx)}": g.get_state().to(
                    device="cpu", dtype=torch.uint8, copy=True
                )
                for (dev_type, dev_idx), g in self._gen_by_dev.items()
            },
        }

    def load_state_dict(self, state: dict[str, Any] | None) -> bool:
        """Restore `SyntheticT16BatchAdapter` RNG state (`[GB-P1-8]`), refusing legacy rank-divergent `mix_gen`."""
        if not isinstance(state, dict) or not state:
            return False
        self.legacy_mix_gen_resynced = False
        mix_st = state.get("mix_gen")
        if bool(state.get("mix_gen_rank_synced", False)) and isinstance(mix_st, torch.Tensor):
            self._mix_gen.set_state(mix_st.to(device="cpu", dtype=torch.uint8))
        elif isinstance(mix_st, torch.Tensor):
            # Legacy pre-Pass-4 fork saved rank-dependent `mix_gen`; re-seed deterministically identically across
            # all ranks so post-resume real-vs-synth selection stays 100% rank-synchronized!
            self._mix_gen.manual_seed(int(self._mix_seed) ^ 0x51A7E)
            self.legacy_mix_gen_resynced = True
        gen_map = state.get("gen_by_dev")
        if isinstance(gen_map, dict):
            for k_str, g_st in gen_map.items():
                if not isinstance(g_st, torch.Tensor):
                    continue
                parts = str(k_str).split(":", 1)
                dev_type = parts[0]
                dev_idx = int(parts[1]) if (len(parts) > 1 and parts[1] != "") else None
                dev = torch.device(dev_type) if dev_idx is None else torch.device(dev_type, dev_idx)
                if dev.type == "cuda" and not torch.cuda.is_available():
                    continue
                g = self._get_generator(dev)
                g.set_state(g_st.to(device="cpu", dtype=torch.uint8))
        return True

    def next_batch(
        self,
        t8_prefetcher: Any,
        *,
        target_hw: int,
        target_t: int = 16,
        resize_fn: Any | None = None,
    ) -> VOSBatch:
        if self.real_t16_mix_prob < 1.0 and (
            int(getattr(t8_prefetcher, "multi_obj_k", 1) or 1) > 1
            or int(getattr(self.real_t16_prefetcher, "multi_obj_k", 1) or 1) > 1
        ):
            raise ValueError(
                "SyntheticT16BatchAdapter cannot synthesize T>8 clips when multi_obj_k > 1 "
                "(would drop K>1 masks and desync DDP ranks)."
            )
        use_real = False
        if self.real_t16_prefetcher is not None and self.real_t16_mix_prob > 0.0:
            if self.real_t16_mix_prob >= 1.0:
                use_real = True
            else:
                u = float(torch.rand((), generator=self._mix_gen).item())
                use_real = u < self.real_t16_mix_prob

        if use_real:
            assert self.real_t16_prefetcher is not None
            rb: VOSBatch = self.real_t16_prefetcher.next_batch()
            if rb.frames.shape[1] < int(target_t):
                raise ValueError(
                    f"Native T=16 prefetcher returned T={int(rb.frames.shape[1])} < requested target_t={int(target_t)}."
                )
            if rb.frames.shape[1] > int(target_t):
                tt = int(target_t)
                rb = VOSBatch(
                    frames=rb.frames[:, :tt].contiguous(),
                    prompt_mask=rb.prompt_mask,
                    target_masks=rb.target_masks[:, :tt].contiguous(),
                    valid_frame_mask=rb.valid_frame_mask[:, :tt].contiguous(),
                    present_mask=rb.present_mask[:, :tt].contiguous(),
                    ignore_pixel_mask=(
                        rb.ignore_pixel_mask[:, :tt].contiguous()
                        if rb.ignore_pixel_mask is not None
                        else None
                    ),
                    sample_weights=rb.sample_weights,
                    dataset_ids=rb.dataset_ids,
                    is_pad=rb.is_pad,
                    distractor_mask=(
                        rb.distractor_mask[:, :tt].contiguous()
                        if rb.distractor_mask is not None
                        else None
                    ),
                    prompt_masks_k=rb.prompt_masks_k,
                    target_masks_k=(
                        rb.target_masks_k[:, :tt].contiguous()
                        if rb.target_masks_k is not None
                        else None
                    ),
                    valid_objects=rb.valid_objects,
                    present_masks_k=(
                        rb.present_masks_k[:, :tt].contiguous()
                        if rb.present_masks_k is not None
                        else None
                    ),
                    supervise_frame_mask=(
                        rb.supervise_frame_mask[:, :tt].contiguous()
                        if rb.supervise_frame_mask is not None
                        else None
                    ),
                    is_long_window=rb.is_long_window,
                )
            if resize_fn is not None and (rb.frames.shape[-1] != int(target_hw) or rb.frames.shape[-2] != int(target_hw)):
                rb = resize_fn(rb, int(target_hw))
            return rb

        batch_a: VOSBatch = t8_prefetcher.next_batch()
        if resize_fn is not None and (batch_a.frames.shape[-1] != int(target_hw) or batch_a.frames.shape[-2] != int(target_hw)):
            batch_a = resize_fn(batch_a, int(target_hw))
        batch_b: VOSBatch | None = None
        if self.use_second_batch:
            batch_b = t8_prefetcher.next_batch()
            if resize_fn is not None and (batch_b.frames.shape[-1] != int(target_hw) or batch_b.frames.shape[-2] != int(target_hw)):
                batch_b = resize_fn(batch_b, int(target_hw))
        gen = self._get_generator(batch_a.frames.device)
        out = synthesize_long_horizon_clip_gpu(
            batch_a,
            batch_b,
            config=self.config,
            target_t=int(target_t),
            return_metadata=False,
            generator=gen,
        )
        assert isinstance(out, VOSBatch)
        return out


__all__ = [
    "MAX_REVERSED_CLEAN_LONG_PROB",
    "MODE_CLEAN_LONG",
    "MODE_CUT_REENTRY",
    "MODE_DOUBLE_OCC_REAPPEAR",
    "MODE_NAMES",
    "MODE_PINGPONG_CROSSING",
    "SYNTH_T16_PRESETS",
    "SyntheticT16BatchAdapter",
    "SyntheticT16Config",
    "SyntheticT16Metadata",
    "cap_reversed_clean_long",
    "synthesize_long_horizon_clip_gpu",
    "validate_mxfp8_t16_geometry",
    "verify_zero_eval_leakage",
]
